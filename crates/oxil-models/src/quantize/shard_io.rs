//! Zero-gap Safetensors shard I/O and MXFP4/oQh v2 tensor packing helpers for Mistral 5 FITQ.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::fitq::{EncodedPackedMatrix, TrellisCode, f16_to_f32, repack_tile_words};
use crate::mistral5::{M5DType, Mistral5ShardSet};
use serde::Serialize;

const FP4_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub(crate) struct OutTensor {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

#[derive(Serialize)]
struct HeaderEntry<'a> {
    dtype: &'a str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

pub(crate) fn m5_dtype_str(dt: M5DType) -> &'static str {
    match dt {
        M5DType::Bf16 => "BF16",
        M5DType::F16 => "F16",
        M5DType::F32 => "F32",
        M5DType::U8 => "U8",
        M5DType::U32 => "U32",
        M5DType::F8E4M3 => "F8_E4M3",
    }
}

pub(crate) fn is_vision_key(key: &str) -> bool {
    key.starts_with("vision_encoder.")
        || key.starts_with("patch_merger.")
        || key.starts_with("vision_language_adapter.")
        || key.starts_with("pre_mm_projector_norm.")
        || key.starts_with("mm_embeddings.vision_encoder.")
        || key.starts_with("mm_embeddings.patch_merger.")
        || key.starts_with("mm_embeddings.pre_mm_projector_norm.")
        || key.starts_with("mm_embeddings.vision_language_projection.")
        || key.contains(".image_tokens_fake_quantizer")
}

pub(crate) fn choose_rot_in(cols: usize) -> usize {
    for &b in &[4096usize, 2048, 1024, 512, 256, 128] {
        if cols.is_multiple_of(b) {
            return b;
        }
    }
    128
}

/// Decodes a packed MXFP4 tensor + UE8M0 block scale pair into row-major `f32`.
#[must_use]
pub fn decode_mxfp4_pair(w_raw: &[u8], s_raw: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let n_blks = cols / 32;
    let row_b = cols / 2;
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let wr = &w_raw[r * row_b..(r + 1) * row_b];
        let sr = &s_raw[r * n_blks..(r + 1) * n_blks];
        for b in 0..n_blks {
            let e = sr[b];
            let sc = if e == 0 {
                0.0
            } else {
                f32::from_bits(u32::from(e) << 23)
            };
            for i in 0..16 {
                let byte = wr[b * 16 + i];
                out[r * cols + b * 32 + i * 2] = FP4_LUT[(byte & 15) as usize] * sc;
                out[r * cols + b * 32 + i * 2 + 1] = FP4_LUT[(byte >> 4) as usize] * sc;
            }
        }
    }
    out
}

pub(crate) fn decode_mxfp4_batch(
    shards: &Mistral5ShardSet,
    prefixes: &[String],
    rows: usize,
    cols: usize,
    n_threads: usize,
) -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
    std::thread::scope(|sc| {
        let mut hs = Vec::new();
        for ch in prefixes.chunks(prefixes.len().div_ceil(n_threads).max(1)) {
            hs.push(sc.spawn(move || -> Result<Vec<Vec<f32>>, String> {
                let mut v = Vec::with_capacity(ch.len());
                for p in ch {
                    let wb = shards
                        .tensor_bytes(&format!("{p}.weight"))
                        .map_err(|e| e.to_string())?;
                    let sb = shards
                        .tensor_bytes(&format!("{p}.weight_scale"))
                        .map_err(|e| e.to_string())?;
                    v.push(decode_mxfp4_pair(wb, sb, rows, cols));
                }
                Ok(v)
            }));
        }
        let mut all = Vec::with_capacity(prefixes.len());
        for h in hs {
            all.extend(h.join().map_err(|_| "decode panic")??);
        }
        Ok(all)
    })
}

/// Flushes a strictly contiguous, zero-gap, HF-Safetensors-spec-compliant shard where all
/// 16-byte-multiple tensors are placed first (guaranteeing 16-byte Metal alignment with 0 gaps).
pub(crate) fn flush_shard(
    out_dir: &Path,
    shard_idx: usize,
    shard_records: &mut Vec<(String, Vec<String>)>,
    tensors: &mut Vec<OutTensor>,
) -> Result<usize, Box<dyn Error>> {
    if tensors.is_empty() {
        return Ok(0);
    }
    tensors.sort_by_key(|t| !t.data.len().is_multiple_of(16));
    let tmp_name = format!("shard_{shard_idx:05}.safetensors.tmp");
    let path = out_dir.join(&tmp_name);
    let mut header = BTreeMap::<&str, HeaderEntry<'_>>::new();
    let mut off = 0usize;
    let mut names = Vec::with_capacity(tensors.len());
    for t in tensors.iter() {
        if header.contains_key(t.name.as_str()) {
            return Err(format!("duplicate tensor in shard: {}", t.name).into());
        }
        let end = off + t.data.len();
        header.insert(
            &t.name,
            HeaderEntry {
                dtype: t.dtype,
                shape: &t.shape,
                data_offsets: [off, end],
            },
        );
        names.push(t.name.clone());
        off = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&header)?;
    while (8 + hdr_bytes.len()) % 16 != 0 {
        hdr_bytes.push(b' ');
    }
    let f = File::create(&path)?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
    w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    w.write_all(&hdr_bytes)?;
    for t in tensors.iter() {
        w.write_all(&t.data)?;
    }
    w.flush()?;
    shard_records.push((tmp_name, names));
    let written = 8 + hdr_bytes.len() + off;
    tensors.clear();
    Ok(written)
}

pub(crate) fn pack_oqh_tensors(
    prefix: &str,
    code: TrellisCode,
    rows: usize,
    cols: usize,
    rot_in: usize,
    isign_words: &[u32],
    enc: &EncodedPackedMatrix,
) -> Result<[OutTensor; 4], Box<dyn Error>> {
    let repacked = repack_tile_words(&enc.streams, rows, cols, code)?;
    let wcols = (cols * code.tile_words()) / 256;
    let words_bytes: Vec<u8> = repacked.iter().flat_map(|w| w.to_le_bytes()).collect();
    let rscale_bytes: Vec<u8> = if enc.s_row_f32.is_empty() {
        enc.s_row_f16
            .iter()
            .flat_map(|&b| (f16_to_f32(b) * enc.unit).to_le_bytes())
            .collect()
    } else {
        if enc.s_row_f32.len() != rows
            || enc.s_row_f32.iter().any(|&s| {
                let prod = s * enc.unit;
                !prod.is_finite() || prod <= 0.0
            })
        {
            return Err(format!("{prefix}: invalid s_row_f32 len/values for N={rows}").into());
        }
        enc.s_row_f32
            .iter()
            .flat_map(|&s| (s * enc.unit).to_le_bytes())
            .collect()
    };
    let isign_bytes: Vec<u8> = isign_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let osign_words = enc
        .out_signs
        .as_deref()
        .ok_or_else(|| format!("{prefix}: missing rot_out=128 out_signs"))?;
    let osign_bytes: Vec<u8> = osign_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    Ok([
        OutTensor {
            name: format!("{prefix}.tq_words"),
            dtype: "U32",
            shape: vec![rows, wcols],
            data: words_bytes,
        },
        OutTensor {
            name: format!("{prefix}.tq_rscale"),
            dtype: "F32",
            shape: vec![rows],
            data: rscale_bytes,
        },
        OutTensor {
            name: format!("{prefix}.tq_isign"),
            dtype: "U32",
            shape: vec![cols / rot_in, rot_in / 32],
            data: isign_bytes,
        },
        OutTensor {
            name: format!("{prefix}.tq_osign"),
            dtype: "U32",
            shape: vec![rows / 128, 4],
            data: osign_bytes,
        },
    ])
}
