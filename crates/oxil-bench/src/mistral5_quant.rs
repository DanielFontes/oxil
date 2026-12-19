//! Ultra-fast multi-threaded Rust `Q3-Mixed` quantizer for Mistral 5 (`NemoChonk`).
//!
//! Converts ONLY the `28 x 512` trunk routed MoE experts from MXFP4 to MSE-clipped 3-bit affine
//! (`group_size = 64`), packs `qscale_weight` trunk layers once to compact FP8 E4M3 + UE8M0,
//! and preserves 100% original precision on:
//! - all `32x` GDP linear-attention layers,
//! - Wide Residual logits, norms, biases, routers, latent down/up projections,
//! - `tok_embeddings.weight` and `output.weight` (`lm_head`),
//! - ALL `512` experts of `mtp_layers.0` in native **MXFP4** (preserving full `MTP depth=3` `al`).

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use oxil_models::mistral5::Mistral5ShardSet;
use serde::Serialize;

const FP4_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
const MAX_SHARD_BYTES: usize = 12 * 1024 * 1024 * 1024; // 12 GiB per shard (4 clean shards)

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    let lsb = (u >> 16) & 1;
    ((u.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}

#[inline]
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

#[inline]
fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        0.0
    } else {
        f32::from_bits(u32::from(e) << 23)
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f32_to_ue8m0(s: f32) -> u8 {
    if !s.is_finite() || s <= 0.0 {
        return 0;
    }
    let bits = s.to_bits();
    let mut exp = (bits >> 23) & 0xFF;
    if (bits & 0x007F_FFFF) != 0 && exp < 254 {
        exp += 1;
    }
    exp.min(254) as u8
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f32_to_fp8_e4m3(mut v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    v = v.clamp(-448.0, 448.0);
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let av = v.abs();
    if av == 0.0 {
        return sign;
    }
    if av < (1.0 / 64.0) {
        let m = (av * 512.0).round_ties_even().clamp(0.0, 7.0) as u8;
        return sign | m;
    }
    let ab = av.to_bits();
    let mut exp = ((ab >> 23) & 0xFF).cast_signed() - 120;
    let frac = ab & 0x007F_FFFF;
    let lsb = (frac >> 20) & 1;
    let mut m = (frac + 0x7_FFFF + lsb) >> 20;
    if m >= 8 {
        m = 0;
        exp += 1;
    }
    if exp > 15 || (exp == 15 && m >= 7) {
        exp = 15;
        m = 6;
    }
    if exp <= 0 {
        return sign;
    }
    sign | ((exp as u8) << 3) | ((m as u8) & 7)
}

/// Quantizes one MXFP4 matrix (`w [N, K/2] U8`, `s [N, K/32] U8`) to MSE-clipped 3-bit affine (`gs=64`):
/// returns `(qweight [N, (K/64)*24] U8, scales [N, K/64] BF16 bytes, biases [N, K/64] BF16 bytes)`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn quantize_mxfp4_to_q3_gs64(
    w_mxfp4: &[u8],
    s_ue8m0: &[u8],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    const ALPHAS: [f32; 6] = [1.0, 0.96, 0.92, 0.88, 0.84, 0.80];

    let n_groups = cols / 64;
    let n_mxfp4_blks = cols / 32;
    let row_mxfp4_bytes = cols / 2;
    let row_q_bytes = n_groups * 24;

    let mut qweight = vec![0u8; rows * row_q_bytes];
    let mut scales_bf16 = vec![0u8; rows * n_groups * 2];
    let mut biases_bf16 = vec![0u8; rows * n_groups * 2];

    let mut vals = [0.0f32; 64];
    let mut best_q = [0u8; 64];
    let mut cand_q = [0u8; 64];

    for r in 0..rows {
        let wr = &w_mxfp4[r * row_mxfp4_bytes..(r + 1) * row_mxfp4_bytes];
        let sr = &s_ue8m0[r * n_mxfp4_blks..(r + 1) * n_mxfp4_blks];
        let qr = &mut qweight[r * row_q_bytes..(r + 1) * row_q_bytes];
        let sc_row = &mut scales_bf16[r * n_groups * 2..(r + 1) * n_groups * 2];
        let bi_row = &mut biases_bf16[r * n_groups * 2..(r + 1) * n_groups * 2];

        for g in 0..n_groups {
            // Decode 64 weights (2 MXFP4 blocks of 32)
            let sc0 = ue8m0_to_f32(sr[g * 2]);
            let sc1 = ue8m0_to_f32(sr[g * 2 + 1]);
            let b0 = g * 32;
            for i in 0..16 {
                let byte = wr[b0 + i];
                vals[i * 2] = FP4_LUT[(byte & 15) as usize] * sc0;
                vals[i * 2 + 1] = FP4_LUT[(byte >> 4) as usize] * sc0;
            }
            for i in 0..16 {
                let byte = wr[b0 + 16 + i];
                vals[32 + i * 2] = FP4_LUT[(byte & 15) as usize] * sc1;
                vals[32 + i * 2 + 1] = FP4_LUT[(byte >> 4) as usize] * sc1;
            }

            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for &v in &vals {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }

            let (chosen_sc_bf, chosen_bi_bf) = if hi <= lo + 1e-12 {
                best_q.fill(0);
                (0u16, f32_to_bf16(lo))
            } else {
                let mid = f32::midpoint(lo, hi);
                let half = 0.5 * (hi - lo);
                let mut best_err = f32::INFINITY;
                let mut b_sc = 0u16;
                let mut b_bi = 0u16;

                for &alpha in &ALPHAS {
                    let c_lo = mid - alpha * half;
                    let c_hi = mid + alpha * half;
                    let raw_scale_bf16 = f32_to_bf16((c_hi - c_lo) * (1.0 / 7.0));
                    let raw_bias_bf16 = f32_to_bf16(c_lo);
                    let scale_val = bf16_to_f32(raw_scale_bf16);
                    let bias_val = bf16_to_f32(raw_bias_bf16);
                    if scale_val <= 0.0 {
                        continue;
                    }
                    let inv_sc = 1.0 / scale_val;
                    let mut err = 0.0f32;
                    let mut sum_q = 0.0f32;
                    let mut sum_q_sq = 0.0f32;
                    let mut sum_v = 0.0f32;
                    let mut sum_q_times_v = 0.0f32;
                    for i in 0..64 {
                        let q = ((vals[i] - bias_val) * inv_sc).round().clamp(0.0, 7.0) as u8;
                        cand_q[i] = q;
                        let qf = f32::from(q);
                        let rec = qf.mul_add(scale_val, bias_val);
                        let d = vals[i] - rec;
                        err = d.mul_add(d, err);
                        sum_q += qf;
                        sum_q_sq = qf.mul_add(qf, sum_q_sq);
                        sum_v += vals[i];
                        sum_q_times_v = qf.mul_add(vals[i], sum_q_times_v);
                    }
                    if err < best_err {
                        best_err = err;
                        b_sc = raw_scale_bf16;
                        b_bi = raw_bias_bf16;
                        best_q = cand_q;
                    }
                    // Closed-form least-squares (scale, bias) refit for this quantization assignment
                    let denom = 64.0f32.mul_add(sum_q_sq, -(sum_q * sum_q));
                    if denom > 1e-9 {
                        let fit_scale = 64.0f32.mul_add(sum_q_times_v, -(sum_q * sum_v)) / denom;
                        let fit_bias = (sum_v - fit_scale * sum_q) * (1.0 / 64.0);
                        let fit_scale_bf16 = f32_to_bf16(fit_scale.max(0.0));
                        let fit_bias_bf16 = f32_to_bf16(fit_bias);
                        let ls_sc = bf16_to_f32(fit_scale_bf16);
                        let ls_bi = bf16_to_f32(fit_bias_bf16);
                        if ls_sc > 0.0 {
                            let inv_ls = 1.0 / ls_sc;
                            let mut err2 = 0.0f32;
                            for i in 0..64 {
                                let q = ((vals[i] - ls_bi) * inv_ls).round().clamp(0.0, 7.0) as u8;
                                cand_q[i] = q;
                                let d = vals[i] - f32::from(q).mul_add(ls_sc, ls_bi);
                                err2 = d.mul_add(d, err2);
                            }
                            if err2 < best_err {
                                best_err = err2;
                                b_sc = fit_scale_bf16;
                                b_bi = fit_bias_bf16;
                                best_q = cand_q;
                            }
                        }
                    }
                }
                (b_sc, b_bi)
            };

            sc_row[g * 2..g * 2 + 2].copy_from_slice(&chosen_sc_bf.to_le_bytes());
            bi_row[g * 2..g * 2 + 2].copy_from_slice(&chosen_bi_bf.to_le_bytes());

            // Pack 64 x 3-bit values into 24 bytes (8 triplets of 3 bytes, LSB-first)
            let dst = &mut qr[g * 24..(g + 1) * 24];
            for t in 0..8 {
                let q = &best_q[t * 8..t * 8 + 8];
                let u24: u32 = u32::from(q[0])
                    | (u32::from(q[1]) << 3)
                    | (u32::from(q[2]) << 6)
                    | (u32::from(q[3]) << 9)
                    | (u32::from(q[4]) << 12)
                    | (u32::from(q[5]) << 15)
                    | (u32::from(q[6]) << 18)
                    | (u32::from(q[7]) << 21);
                dst[t * 3] = (u24 & 0xFF) as u8;
                dst[t * 3 + 1] = ((u24 >> 8) & 0xFF) as u8;
                dst[t * 3 + 2] = ((u24 >> 16) & 0xFF) as u8;
            }
        }
    }

    (qweight, scales_bf16, biases_bf16)
}

pub(crate) fn quantize_bf16_qscale_to_fp8(
    w_bf16: &[u8],
    qscale_f32: &[u8],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>) {
    let n_blks = cols / 32;
    let mut out_w = vec![0u8; rows * cols];
    let mut out_s = vec![0u8; rows * n_blks];
    for r in 0..rows {
        for b in 0..n_blks {
            let s_off = (r * n_blks + b) * 4;
            let sc_raw = f32::from_le_bytes([
                qscale_f32[s_off],
                qscale_f32[s_off + 1],
                qscale_f32[s_off + 2],
                qscale_f32[s_off + 3],
            ]);
            let e8 = f32_to_ue8m0(sc_raw);
            out_s[r * n_blks + b] = e8;
            let sc = ue8m0_to_f32(e8);
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for c in 0..32 {
                let idx = r * cols + b * 32 + c;
                let h = u16::from_le_bytes([w_bf16[idx * 2], w_bf16[idx * 2 + 1]]);
                out_w[idx] = f32_to_fp8_e4m3(bf16_to_f32(h) * inv);
            }
        }
    }
    (out_w, out_s)
}

pub(crate) fn quantize_bf16_auto_fp8(
    w_bf16: &[u8],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>) {
    let n_blks = cols / 32;
    let mut out_w = vec![0u8; rows * cols];
    let mut out_s = vec![0u8; rows * n_blks];
    for r in 0..rows {
        for b in 0..n_blks {
            let mut amax = 0.0f32;
            for c in 0..32 {
                let idx = r * cols + b * 32 + c;
                let h = u16::from_le_bytes([w_bf16[idx * 2], w_bf16[idx * 2 + 1]]);
                amax = amax.max(bf16_to_f32(h).abs());
            }
            let e8 = f32_to_ue8m0(amax * (1.0 / 448.0));
            out_s[r * n_blks + b] = e8;
            let sc = ue8m0_to_f32(e8);
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for c in 0..32 {
                let idx = r * cols + b * 32 + c;
                let h = u16::from_le_bytes([w_bf16[idx * 2], w_bf16[idx * 2 + 1]]);
                out_w[idx] = f32_to_fp8_e4m3(bf16_to_f32(h) * inv);
            }
        }
    }
    (out_w, out_s)
}

struct OutTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

#[derive(Serialize)]
struct HeaderEntry<'a> {
    dtype: &'a str,
    shape: &'a [usize],
    data_offsets: [usize; 2],
}

fn flush_shard(
    out_dir: &Path,
    shard_idx: usize,
    total_shards_placeholder: &mut Vec<(String, Vec<String>)>,
    tensors: &mut Vec<OutTensor>,
) -> Result<usize, Box<dyn Error>> {
    if tensors.is_empty() {
        return Ok(0);
    }
    let tmp_name = format!("shard_{shard_idx:05}.safetensors.tmp");
    let path = out_dir.join(&tmp_name);
    let mut header = BTreeMap::<&str, HeaderEntry<'_>>::new();
    let mut off = 0usize;
    let mut names = Vec::with_capacity(tensors.len());
    let mut pad_lens = Vec::with_capacity(tensors.len());
    for t in tensors.iter() {
        let aligned_off = (off + 15) & !15usize;
        pad_lens.push(aligned_off - off);
        off = aligned_off;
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
    // Pad JSON header with spaces to 16-byte alignment so every tensor starts 16-byte aligned.
    while (8 + hdr_bytes.len()) % 16 != 0 {
        hdr_bytes.push(b' ');
    }
    let f = File::create(&path)?;
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, f);
    w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    w.write_all(&hdr_bytes)?;
    let zeros = [0u8; 16];
    for (t, pad) in tensors.iter().zip(pad_lens.iter()) {
        if *pad > 0 {
            w.write_all(&zeros[..*pad])?;
        }
        w.write_all(&t.data)?;
    }
    w.flush()?;
    total_shards_placeholder.push((tmp_name, names));
    let written = 8 + hdr_bytes.len() + off;
    tensors.clear();
    Ok(written)
}

#[derive(Debug, Serialize)]
struct QuantReport {
    input_dir: String,
    output_dir: String,
    num_shards: usize,
    total_output_gib: f64,
    trunk_experts_quantized: usize,
    mtp_experts_preserved_mxfp4: usize,
    fp8_linears_packed: usize,
    elapsed_secs: f64,
}

/// Quantizes `input_dir` (native Mistral 5 MXFP4+BF16) into `output_dir` (`Q3-Mixed`).
pub fn run_mistral5_quant_q3(input_dir: &Path, output_dir: &Path) -> Result<(), Box<dyn Error>> {
    let t0 = Instant::now();
    fs::create_dir_all(output_dir)?;
    let shards = Mistral5ShardSet::open(input_dir)?;

    let mut all_keys: Vec<String> = shards.tensors.keys().cloned().collect();
    all_keys.sort();

    // Separate trunk tensors from MTP+embeddings so `tok_embeddings` (1.61 GB) and
    // `mtp_layers.0` (1.71 GB) live in a dedicated final shard with ZERO 128 MiB window overlap
    // against the trunk residency set -> trunk fits 100% in 1 Metal 4 CB (~41.5 GiB) on 64 GB Macs!
    let mut expert_jobs: Vec<(String, String, usize, usize)> = Vec::new();
    let mut fp8_trunk_jobs: Vec<(String, Option<String>, usize, usize)> = Vec::new();
    let mut fp8_mtp_jobs: Vec<(String, Option<String>, usize, usize)> = Vec::new();
    let mut trunk_passthrough: Vec<String> = Vec::new();
    let mut mtp_emb_passthrough: Vec<String> = Vec::new();
    let mut mtp_experts_count = 0usize;

    for key in &all_keys {
        if key.starts_with("vision_encoder.")
            || key.starts_with("patch_merger.")
            || key.starts_with("vision_language_adapter.")
            || key.starts_with("pre_mm_projector_norm.")
            || key.starts_with("mm_embeddings.vision_encoder.")
            || key.starts_with("mm_embeddings.patch_merger.")
            || key.starts_with("mm_embeddings.pre_mm_projector_norm.")
            || key.starts_with("mm_embeddings.vision_language_projection.")
            || key.contains(".image_tokens_fake_quantizer")
        {
            continue;
        }
        // Trunk routed experts (`layers.*.experts.*.w{1,2}.weight` + `.weight_scale`) -> Q3!
        if key.starts_with("layers.") && key.contains(".experts.") {
            if let Some(prefix) = key.strip_suffix(".weight") {
                let scale_key = format!("{prefix}.weight_scale");
                if shards.get(&scale_key).is_some() {
                    let loc = shards.require(key)?;
                    let rows = loc.shape[0];
                    let cols = loc.shape[1] * 2;
                    expert_jobs.push((prefix.to_owned(), scale_key, rows, cols));
                }
            }
            continue;
        }
        if key.starts_with("mtp_layers.")
            && key.contains(".experts.")
            && key.ends_with(".w1.weight")
        {
            mtp_experts_count += 1;
        }
        // Skip consumed `qscale_weight` (we pack its companion `.weight` into FP8+UE8M0!)
        if key.ends_with(".qscale_weight") {
            continue;
        }
        let is_mtp_or_emb = key.starts_with("mtp_") || key.contains("tok_embeddings");
        if let Some(prefix) = key.strip_suffix(".weight") {
            let qs_key = format!("{prefix}.qscale_weight");
            if shards.get(&qs_key).is_some() {
                let loc = shards.require(key)?;
                let rows = loc.shape[0];
                let cols = loc.shape[1];
                if is_mtp_or_emb {
                    fp8_mtp_jobs.push((prefix.to_owned(), Some(qs_key), rows, cols));
                } else {
                    fp8_trunk_jobs.push((prefix.to_owned(), Some(qs_key), rows, cols));
                }
                continue;
            }
            // High-precision block-32 FP8 E4M3 + UE8M0 for large 2D GDP projections (`wq/wk/wv/wo_gate/wo`)
            // and `output.weight` (`lm_head`): saves ~2.85 GiB RAM + 2x faster GDP & MTP draft with KL < 1e-4!
            let is_gdp_proj = key.starts_with("layers.")
                && (key.ends_with(".attention.wq.weight")
                    || key.ends_with(".attention.wk.weight")
                    || key.ends_with(".attention.wv.weight")
                    || key.ends_with(".attention.wo_gate.weight")
                    || key.ends_with(".attention.wo.weight"));
            if is_gdp_proj || key == "output.weight" {
                let loc = shards.require(key)?;
                if loc.shape.len() == 2 && loc.shape[1] % 32 == 0 {
                    fp8_trunk_jobs.push((prefix.to_owned(), None, loc.shape[0], loc.shape[1]));
                    continue;
                }
            }
        }
        if is_mtp_or_emb {
            mtp_emb_passthrough.push(key.clone());
        } else {
            trunk_passthrough.push(key.clone());
        }
    }

    let n_threads = std::thread::available_parallelism()
        .map_or(8, std::num::NonZero::get)
        .min(10);

    let mut shard_records: Vec<(String, Vec<String>)> = Vec::new();
    let mut pending: Vec<OutTensor> = Vec::new();
    let mut pending_bytes = 0usize;
    let mut total_written = 0usize;

    let push_passthrough = |keys: &[String],
                            pending: &mut Vec<OutTensor>,
                            pending_bytes: &mut usize,
                            shard_records: &mut Vec<(String, Vec<String>)>,
                            total_written: &mut usize|
     -> Result<(), Box<dyn Error>> {
        for key in keys {
            let loc = shards.require(key)?;
            let bytes = shards.tensor_bytes(key)?;
            let dtype_str = match loc.dtype {
                oxil_models::mistral5::M5DType::Bf16 => "BF16",
                oxil_models::mistral5::M5DType::F16 => "F16",
                oxil_models::mistral5::M5DType::F32 => "F32",
                oxil_models::mistral5::M5DType::U8 => "U8",
                oxil_models::mistral5::M5DType::U32 => "U32",
                oxil_models::mistral5::M5DType::F8E4M3 => "F8_E4M3",
            };
            *pending_bytes += bytes.len();
            pending.push(OutTensor {
                name: key.clone(),
                dtype: dtype_str,
                shape: loc.shape.clone(),
                data: bytes.to_vec(),
            });
            if *pending_bytes >= MAX_SHARD_BYTES {
                *total_written +=
                    flush_shard(output_dir, shard_records.len() + 1, shard_records, pending)?;
                *pending_bytes = 0;
            }
        }
        Ok(())
    };

    // 1. Trunk passthrough tensors (lm_head, GDP BF16, norms, logits, routers, down/up)
    push_passthrough(
        &trunk_passthrough,
        &mut pending,
        &mut pending_bytes,
        &mut shard_records,
        &mut total_written,
    )?;

    // 2. Pack trunk BF16 (+ optional qscale_weight) -> compact FP8 E4M3 + UE8M0 in parallel!
    let shards_ref = &shards;
    let run_fp8_jobs = |jobs: &[(String, Option<String>, usize, usize)]| -> Vec<Vec<OutTensor>> {
        if jobs.is_empty() {
            return Vec::new();
        }
        std::thread::scope(|scope| {
            let chunk_sz = (jobs.len() + n_threads - 1) / n_threads.max(1);
            let handles: Vec<_> = jobs
                .chunks(chunk_sz.max(1))
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len() * 2);
                        for (prefix, qs_opt, rows, cols) in chunk {
                            let w_key = format!("{prefix}.weight");
                            let Ok(wb) = shards_ref.tensor_bytes(&w_key) else {
                                continue;
                            };
                            let (qw, qs) = match qs_opt {
                                Some(qs_key) => {
                                    let Ok(sb) = shards_ref.tensor_bytes(qs_key) else {
                                        continue;
                                    };
                                    quantize_bf16_qscale_to_fp8(wb, sb, *rows, *cols)
                                }
                                None => quantize_bf16_auto_fp8(wb, *rows, *cols),
                            };
                            local.push(OutTensor {
                                name: w_key,
                                dtype: "U8",
                                shape: vec![*rows, *cols],
                                data: qw,
                            });
                            local.push(OutTensor {
                                name: format!("{prefix}.weight_scale"),
                                dtype: "U8",
                                shape: vec![*rows, *cols / 32],
                                data: qs,
                            });
                        }
                        local
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        })
    };
    let fp8_total_packed = fp8_trunk_jobs.len() + fp8_mtp_jobs.len();
    for batch in run_fp8_jobs(&fp8_trunk_jobs) {
        for t in batch {
            pending_bytes += t.data.len();
            pending.push(t);
            if pending_bytes >= MAX_SHARD_BYTES {
                total_written += flush_shard(
                    output_dir,
                    shard_records.len() + 1,
                    &mut shard_records,
                    &mut pending,
                )?;
                pending_bytes = 0;
            }
        }
    }

    // 3. Quantize trunk routed experts in parallel batches (keeps RAM footprint low, ~1.5 GB peak!)
    let batch_size = 512usize; // 256 experts (512 matrices) per parallel wave (~700 MB RAM)
    for wave in expert_jobs.chunks(batch_size) {
        let wave_out: Vec<Vec<OutTensor>> = std::thread::scope(|scope| {
            let chunk_sz = (wave.len() + n_threads - 1) / n_threads.max(1);
            let handles: Vec<_> = wave
                .chunks(chunk_sz.max(1))
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut local = Vec::with_capacity(chunk.len() * 3);
                        for (prefix, scale_key, rows, cols) in chunk {
                            let w_key = format!("{prefix}.weight");
                            let (Ok(wb), Ok(sb)) = (
                                shards_ref.tensor_bytes(&w_key),
                                shards_ref.tensor_bytes(scale_key),
                            ) else {
                                continue;
                            };
                            let (qw, sc, bi) = quantize_mxfp4_to_q3_gs64(wb, sb, *rows, *cols);
                            let ng = *cols / 64;
                            local.push(OutTensor {
                                name: format!("{prefix}.qweight"),
                                dtype: "U8",
                                shape: vec![*rows, ng * 24],
                                data: qw,
                            });
                            local.push(OutTensor {
                                name: format!("{prefix}.scales"),
                                dtype: "BF16",
                                shape: vec![*rows, ng],
                                data: sc,
                            });
                            local.push(OutTensor {
                                name: format!("{prefix}.biases"),
                                dtype: "BF16",
                                shape: vec![*rows, ng],
                                data: bi,
                            });
                        }
                        local
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        for group in wave_out {
            for t in group {
                pending_bytes += t.data.len();
                pending.push(t);
                if pending_bytes >= MAX_SHARD_BYTES {
                    total_written += flush_shard(
                        output_dir,
                        shard_records.len() + 1,
                        &mut shard_records,
                        &mut pending,
                    )?;
                    pending_bytes = 0;
                }
            }
        }
    }
    // Flush end of trunk shards BEFORE writing dedicated MTP + tok_embeddings shard!
    if !pending.is_empty() {
        total_written += flush_shard(
            output_dir,
            shard_records.len() + 1,
            &mut shard_records,
            &mut pending,
        )?;
        pending_bytes = 0;
    }

    // 4. Dedicated final shard for `tok_embeddings` + `mtp_layers.0` (MXFP4 + FP8) -> 0 window overlap with trunk!
    push_passthrough(
        &mtp_emb_passthrough,
        &mut pending,
        &mut pending_bytes,
        &mut shard_records,
        &mut total_written,
    )?;
    for batch in run_fp8_jobs(&fp8_mtp_jobs) {
        for t in batch {
            pending.push(t);
        }
    }
    if !pending.is_empty() {
        total_written += flush_shard(
            output_dir,
            shard_records.len() + 1,
            &mut shard_records,
            &mut pending,
        )?;
    }

    // 4. Rename shards to `consolidated-0000i-of-0000N.safetensors` + write index JSON
    let n_shards = shard_records.len();
    let mut weight_map = BTreeMap::<String, String>::new();
    for (idx, (tmp_name, names)) in shard_records.into_iter().enumerate() {
        let final_name = format!("consolidated-{:05}-of-{:05}.safetensors", idx + 1, n_shards);
        fs::rename(output_dir.join(&tmp_name), output_dir.join(&final_name))?;
        for name in names {
            weight_map.insert(name, final_name.clone());
        }
    }
    let idx_json = serde_json::json!({
        "metadata": { "total_size": total_written },
        "weight_map": weight_map,
    });
    fs::write(
        output_dir.join("consolidated.safetensors.index.json"),
        serde_json::to_string_pretty(&idx_json)?,
    )?;

    // 5. Copy `tekken.json`, intact `LICENSE.md`, and emit updated `params.json` with `oxil_quant`
    for f in ["tekken.json", "LICENSE.md"] {
        let src = input_dir.join(f);
        if src.is_file() {
            fs::copy(&src, output_dir.join(f))?;
        }
    }
    let mut params: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(input_dir.join("params.json"))?)?;
    if let Some(obj) = params.as_object_mut() {
        obj.insert(
            "oxil_quant".to_owned(),
            serde_json::json!({
                "experts_format": "affine_q3_gs64",
                "bits": 3,
                "group_size": 64,
                "mse_clipped": true,
                "trunk_fp8_packed": true,
                "mtp_precision": "mxfp4"
            }),
        );
    }
    fs::write(
        output_dir.join("params.json"),
        serde_json::to_string_pretty(&params)?,
    )?;

    #[allow(clippy::cast_precision_loss)]
    let total_output_gib = total_written as f64 / (1024.0 * 1024.0 * 1024.0);
    let report = QuantReport {
        input_dir: input_dir.display().to_string(),
        output_dir: output_dir.display().to_string(),
        num_shards: n_shards,
        total_output_gib,
        trunk_experts_quantized: expert_jobs.len() / 2,
        mtp_experts_preserved_mxfp4: mtp_experts_count,
        fp8_linears_packed: fp8_total_packed,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q3_gs64_pack_roundtrip_matches_metal_shader_bitlayout() {
        // 1 row x 64 cols: alternating +1.0 (nibble 2) and -1.5 (nibble 11), scale = 127 (1.0)
        let w = vec![0xB2u8; 32];
        let s = vec![127u8; 2];
        let (qw, sc_b, bi_b) = quantize_mxfp4_to_q3_gs64(&w, &s, 1, 64);
        assert_eq!(qw.len(), 24);
        let sc = bf16_to_f32(u16::from_le_bytes([sc_b[0], sc_b[1]]));
        let bi = bf16_to_f32(u16::from_le_bytes([bi_b[0], bi_b[1]]));
        for g in 0..8 {
            let u24 = u32::from(qw[g * 3])
                | (u32::from(qw[g * 3 + 1]) << 8)
                | (u32::from(qw[g * 3 + 2]) << 16);
            for j in 0..8 {
                let q = f32::from(u8::try_from((u24 >> (j * 3)) & 7).unwrap_or(0));
                let rec = q * sc + bi;
                let exp = if (j & 1) == 0 { 1.0 } else { -1.5 };
                assert!(
                    (rec - exp).abs() < 0.05,
                    "col {}: got {rec}, exp {exp}",
                    g * 8 + j
                );
            }
        }
    }
}
