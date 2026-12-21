//! Vector-quantization (E8-256 & 4D-32) and 3D `oQh` v2 packing helpers for Qwen4 `< 11.0 GiB`.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

use crate::SafetensorsMmap;
use crate::fitq::{EncodedPackedMatrix, TrellisCode, f16_to_f32, repack_tile_words};

use super::shard_io::OutTensor;

pub(super) fn open_shard<'a>(
    cache: &'a mut HashMap<String, SafetensorsMmap>,
    dir: &Path,
    sf: &str,
) -> Result<&'a SafetensorsMmap, Box<dyn Error>> {
    if !cache.contains_key(sf) {
        cache.insert(sf.to_owned(), SafetensorsMmap::open(&dir.join(sf))?);
    }
    Ok(cache.get(sf).ok_or("shard cache miss")?)
}

#[inline]
fn load_sb16(raw: &[u8], idx: usize, is_f16: bool) -> f32 {
    let u = u16::from_le_bytes([raw[idx * 2], raw[idx * 2 + 1]]);
    if is_f16 {
        f16_to_f32(u)
    } else {
        f32::from_bits(u32::from(u) << 16)
    }
}

/// Dequantizes a row-major MLX 4-bit affine `gs=64` slice (`[rows, cols/8] U32`) into `f32`.
pub(super) fn dequant_mlx_q4_gs64(
    w_bytes: &[u8],
    s_bytes: &[u8],
    b_bytes: &[u8],
    rows: usize,
    cols: usize,
    sb_is_f16: bool,
) -> Vec<f32> {
    let u32_per_row = cols / 8;
    let g_per_row = cols / 64;
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let w_row = &w_bytes[r * u32_per_row * 4..(r + 1) * u32_per_row * 4];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        for g in 0..g_per_row {
            let sc = load_sb16(s_bytes, r * g_per_row + g, sb_is_f16);
            let bi = load_sb16(b_bytes, r * g_per_row + g, sb_is_f16);
            for wi in 0..8 {
                let off = (g * 8 + wi) * 4;
                let u = u32::from_le_bytes([
                    w_row[off],
                    w_row[off + 1],
                    w_row[off + 2],
                    w_row[off + 3],
                ]);
                let base = g * 64 + wi * 8;
                for k in 0..8 {
                    let q = u8::try_from((u >> (4 * k)) & 0xF).unwrap_or(0);
                    o_row[base + k] = f32::from(q).mul_add(sc, bi);
                }
            }
        }
    }
    out
}

/// Builds the algebraic 256-entry E8 root + signed-axes codebook (`[256, 8]`, norm^2 = 8.0 each).
fn build_e8_256_unit_codebook() -> [[f32; 8]; 256] {
    let mut cb = [[0.0_f32; 8]; 256];
    let mut idx = 0usize;
    for i in 0..8 {
        for j in (i + 1)..8 {
            for &si in &[-2.0_f32, 2.0] {
                for &sj in &[-2.0_f32, 2.0] {
                    cb[idx][i] = si;
                    cb[idx][j] = sj;
                    idx += 1;
                }
            }
        }
    }
    for mask in 0u32..256 {
        if mask.count_ones() % 2 == 0 {
            for (k, slot) in cb[idx].iter_mut().enumerate() {
                *slot = if ((mask >> k) & 1) != 0 { -1.0 } else { 1.0 };
            }
            idx += 1;
        }
    }
    let s8 = 8.0_f32.sqrt();
    #[allow(clippy::needless_range_loop)]
    for axis in 0..8 {
        cb[idx][axis] = -s8;
        idx += 1;
        cb[idx][axis] = s8;
        idx += 1;
    }
    debug_assert_eq!(idx, 256);
    cb
}

/// Trains a 32-centroid 4D LBG/K-means codebook on sampled PLE rows (~2s on CPU).
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn train_4d32_codebook(sample_rows: &[f32]) -> [[f32; 4]; 32] {
    let n_vecs = sample_rows.len() / 4;
    let mut centers = [[0.0_f32; 4]; 32];
    let step = (n_vecs / 32).max(1);
    for (k, c) in centers.iter_mut().enumerate() {
        let base = ((k * step + 17) % n_vecs.max(1)) * 4;
        c.copy_from_slice(&sample_rows[base..base + 4]);
    }
    for _iter in 0..24 {
        let mut sums = [[0.0_f64; 4]; 32];
        let mut cnts = [0u64; 32];
        for v in sample_rows.as_chunks::<4>().0 {
            let mut best_k = 0usize;
            let mut best_d = f32::INFINITY;
            for (k, c) in centers.iter().enumerate() {
                let d0 = v[0] - c[0];
                let d1 = v[1] - c[1];
                let d2 = v[2] - c[2];
                let d3 = v[3] - c[3];
                let d = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                if d < best_d {
                    best_d = d;
                    best_k = k;
                }
            }
            cnts[best_k] += 1;
            for j in 0..4 {
                sums[best_k][j] += f64::from(v[j]);
            }
        }
        for k in 0..32 {
            if cnts[k] > 0 {
                let inv = 1.0 / (cnts[k] as f64);
                for j in 0..4 {
                    centers[k][j] = (sums[k][j] * inv) as f32;
                }
            }
        }
    }
    centers
}

pub(super) struct CalibratedPleCodebook {
    pub(super) cb_e8: Option<[[f32; 8]; 256]>,
    pub(super) cb_4d: Option<[[f32; 4]; 32]>,
    pub(super) shape: Vec<usize>,
    pub(super) bytes: Vec<u8>,
}

/// Calibrates either a `4D-32` LBG codebook or an MSE-optimal global-scaled `E8-256` codebook.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub(super) fn calibrate_ple_codebook(sample_f32: &[f32], is_4d32: bool) -> CalibratedPleCodebook {
    if is_4d32 {
        let cb = train_4d32_codebook(sample_f32);
        let bytes: Vec<u8> = cb
            .iter()
            .flat_map(|r| r.iter())
            .flat_map(|v| v.to_le_bytes())
            .collect();
        return CalibratedPleCodebook {
            cb_e8: None,
            cb_4d: Some(cb),
            shape: vec![32, 4],
            bytes,
        };
    }
    let unit = build_e8_256_unit_codebook();
    let mut dot_sum = 0.0_f64;
    let mut cnt = 0usize;
    for blk in sample_f32.as_chunks::<8>().0.iter().take(16_000) {
        let mut best = f32::NEG_INFINITY;
        for c in &unit {
            let mut d = 0.0_f32;
            for j in 0..8 {
                d = blk[j].mul_add(c[j], d);
            }
            if d > best {
                best = d;
            }
        }
        dot_sum += f64::from(best);
        cnt += 1;
    }
    let g_scale = (dot_sum / (cnt as f64 * 8.0)) as f32;
    let mut scaled = unit;
    for c in &mut scaled {
        for v in c.iter_mut() {
            *v *= g_scale;
        }
    }
    let bytes: Vec<u8> = scaled
        .iter()
        .flat_map(|r| r.iter())
        .flat_map(|v| v.to_le_bytes())
        .collect();
    eprintln!("[qwen4-ultra11] E8-256 calibrated global scale = {g_scale:.6}");
    CalibratedPleCodebook {
        cb_e8: Some(scaled),
        cb_4d: None,
        shape: vec![256, 8],
        bytes,
    }
}

/// Encodes one PLE shard (`[N, 128]`) into E8-256 (`[N, 16] U8`) or 4D-32 (`[N, 20] U8`) on `n_threads`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::many_single_char_names
)]
pub(super) fn encode_ple_shard_vq(
    w_bytes: &[u8],
    s_bytes: &[u8],
    b_bytes: &[u8],
    rows: usize,
    sb_is_f16: bool,
    cb_e8: Option<&[[f32; 8]; 256]>,
    cb_4d: Option<&[[f32; 4]; 32]>,
    n_threads: usize,
) -> (Vec<u8>, f64, f64) {
    let row_out_b = if cb_4d.is_some() { 20usize } else { 16usize };
    let mut out = vec![0u8; rows * row_out_b];
    let chunk_rows = rows.div_ceil(n_threads.max(1));
    let mut sig_tot = 0.0_f64;
    let mut err_tot = 0.0_f64;

    std::thread::scope(|sc| {
        let mut hs = Vec::new();
        for (ci, out_ch) in out.chunks_mut(chunk_rows * row_out_b).enumerate() {
            let r0 = ci * chunk_rows;
            let r_cnt = out_ch.len() / row_out_b;
            hs.push(sc.spawn(move || -> (f64, f64) {
                let mut sig = 0.0_f64;
                let mut err = 0.0_f64;
                let mut vals = [0.0_f32; 128];
                for lr in 0..r_cnt {
                    let r = r0 + lr;
                    let wr = &w_bytes[r * 64..(r + 1) * 64];
                    for g in 0..2 {
                        let s = load_sb16(s_bytes, r * 2 + g, sb_is_f16);
                        let b = load_sb16(b_bytes, r * 2 + g, sb_is_f16);
                        for wi in 0..8 {
                            let off = (g * 8 + wi) * 4;
                            let u = u32::from_le_bytes([
                                wr[off],
                                wr[off + 1],
                                wr[off + 2],
                                wr[off + 3],
                            ]);
                            let base = g * 64 + wi * 8;
                            for k in 0..8 {
                                let q = u8::try_from((u >> (4 * k)) & 0xF).unwrap_or(0);
                                let v = f32::from(q).mul_add(s, b);
                                vals[base + k] = v;
                                sig += f64::from(v) * f64::from(v);
                            }
                        }
                    }
                    let dst = &mut out_ch[lr * row_out_b..(lr + 1) * row_out_b];
                    if let Some(cb) = cb_4d {
                        let mut idxs = [0u8; 32];
                        for blk in 0..32 {
                            let v = &vals[blk * 4..blk * 4 + 4];
                            let mut bk = 0usize;
                            let mut bd = f32::INFINITY;
                            for (k, c) in cb.iter().enumerate() {
                                let d0 = v[0] - c[0];
                                let d1 = v[1] - c[1];
                                let d2 = v[2] - c[2];
                                let d3 = v[3] - c[3];
                                let d = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                                if d < bd {
                                    bd = d;
                                    bk = k;
                                }
                            }
                            idxs[blk] = bk as u8;
                            err += f64::from(bd);
                        }
                        for g5 in 0..4 {
                            let mut bits = 0u64;
                            for j in 0..8 {
                                bits |= u64::from(idxs[g5 * 8 + j] & 31) << (j * 5);
                            }
                            for b_i in 0..5 {
                                dst[g5 * 5 + b_i] = ((bits >> (b_i * 8)) & 0xFF) as u8;
                            }
                        }
                    } else if let Some(cb) = cb_e8 {
                        for blk in 0..16 {
                            let v = &vals[blk * 8..blk * 8 + 8];
                            let mut bk = 0usize;
                            let mut bd = f32::INFINITY;
                            for (k, c) in cb.iter().enumerate() {
                                let mut d = 0.0_f32;
                                for j in 0..8 {
                                    let df = v[j] - c[j];
                                    d = df.mul_add(df, d);
                                }
                                if d < bd {
                                    bd = d;
                                    bk = k;
                                }
                            }
                            dst[blk] = bk as u8;
                            err += f64::from(bd);
                        }
                    }
                }
                (sig, err)
            }));
        }
        for h in hs {
            if let Ok((s, e)) = h.join() {
                sig_tot += s;
                err_tot += e;
            }
        }
    });
    (out, sig_tot, err_tot)
}

/// Packs 3D stacked `[E, rows, cols]` `oQh` v2 `TrellisSwitchLinear` tensors with shared `tq_isign`.
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_oqh_3d_switch(
    prefix: &str,
    code: TrellisCode,
    num_experts: usize,
    rows: usize,
    cols: usize,
    rot_in: usize,
    shared_isign_words: &[u32],
    encs: &[EncodedPackedMatrix],
) -> Result<[OutTensor; 4], Box<dyn Error>> {
    let wcols = (cols * code.tile_words()) / 256;
    let mut words_bytes = Vec::with_capacity(num_experts * rows * wcols * 4);
    let mut rscale_bytes = Vec::with_capacity(num_experts * rows * 4);
    let mut osign_bytes = Vec::with_capacity(num_experts * (rows / 128) * 16);
    for enc in encs {
        let repacked = repack_tile_words(&enc.streams, rows, cols, code)?;
        for w in repacked {
            words_bytes.extend_from_slice(&w.to_le_bytes());
        }
        if enc.s_row_f32.is_empty() {
            for &b in &enc.s_row_f16 {
                rscale_bytes.extend_from_slice(&(f16_to_f32(b) * enc.unit).to_le_bytes());
            }
        } else {
            for &s in &enc.s_row_f32 {
                rscale_bytes.extend_from_slice(&(s * enc.unit).to_le_bytes());
            }
        }
        let ow = enc
            .out_signs
            .as_deref()
            .ok_or_else(|| format!("{prefix}: missing out_signs"))?;
        for &w in ow {
            osign_bytes.extend_from_slice(&w.to_le_bytes());
        }
    }
    let isign_bytes: Vec<u8> = shared_isign_words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    Ok([
        OutTensor {
            name: format!("{prefix}.tq_words"),
            dtype: "U32",
            shape: vec![num_experts, rows, wcols],
            data: words_bytes,
        },
        OutTensor {
            name: format!("{prefix}.tq_rscale"),
            dtype: "F32",
            shape: vec![num_experts, rows],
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
            shape: vec![num_experts, rows / 128, 4],
            data: osign_bytes,
        },
    ])
}
