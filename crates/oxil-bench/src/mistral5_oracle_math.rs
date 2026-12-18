//! Pure-Rust FP32 math primitives for the independent Mistral 5 CPU reference oracle.

use std::error::Error;

use oxil_models::mistral5::{M5DType, Mistral5ShardSet};

const FP4_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
pub(crate) fn bf16_to_f32(b0: u8, b1: u8) -> f32 {
    let h = u16::from_le_bytes([b0, b1]);
    f32::from_bits(u32::from(h) << 16)
}

#[inline]
pub(crate) fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        0.0
    } else {
        f32::from_bits(u32::from(e) << 23)
    }
}

#[inline]
#[allow(clippy::many_single_char_names)]
pub(crate) fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let s = (b >> 7) & 1;
    let e = (b >> 3) & 0xF;
    let m = b & 0x7;
    if e == 0 {
        let v = f32::from(m) * (1.0 / 512.0);
        return if s != 0 { -v } else { v };
    }
    if e == 15 && m == 7 {
        return 0.0;
    }
    let bits = (u32::from(s) << 31) | ((u32::from(e) + 120) << 23) | (u32::from(m) << 20);
    f32::from_bits(bits)
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub(crate) fn clamped_relu2(x: f32, clamp_scale: f32) -> f32 {
    let c = clamp_scale * (x / clamp_scale).tanh();
    if c > 0.0 { c * c } else { 0.0 }
}

pub(crate) fn load_vec_f32(
    shards: &Mistral5ShardSet,
    name: &str,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let loc = shards.require(name)?;
    let raw = shards.tensor_bytes(name)?;
    match loc.dtype {
        M5DType::Bf16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_to_f32(c[0], c[1]))
            .collect()),
        M5DType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        other => Err(format!("oracle: unexpected dtype {other:?} for {name}").into()),
    }
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn rmsnorm_rows(x: &[f32], w: &[f32], t_len: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; t_len * dim];
    for t in 0..t_len {
        let xr = &x[t * dim..(t + 1) * dim];
        let ss: f32 = xr.iter().map(|&v| v * v).sum();
        let inv = (ss / dim as f32 + eps).sqrt().recip();
        let dst = &mut out[t * dim..(t + 1) * dim];
        for d in 0..dim {
            dst[d] = xr[d] * inv * w[d];
        }
    }
    out
}

pub(crate) fn linear_rows(
    shards: &Mistral5ShardSet,
    prefix: &str,
    x: &[f32],
    t_len: usize,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let w_name = format!("{prefix}.weight");
    let loc = shards.require(&w_name)?;
    let out_dim = loc.shape[0];
    let in_dim = loc.shape[1];
    let raw = shards.tensor_bytes(&w_name)?;
    let mut out = vec![0.0f32; t_len * out_dim];

    match loc.dtype {
        M5DType::Bf16 => {
            let n_threads = std::thread::available_parallelism()
                .map_or(8, std::num::NonZero::get)
                .min(10);
            let rows_per = out_dim.div_ceil(n_threads);
            let row_results: Vec<(usize, Vec<f32>)> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..n_threads)
                    .filter_map(|tid| {
                        let r0 = tid * rows_per;
                        let r1 = (r0 + rows_per).min(out_dim);
                        if r0 >= r1 {
                            return None;
                        }
                        Some(s.spawn(move || {
                            let mut local = vec![0.0f32; t_len * (r1 - r0)];
                            for r in r0..r1 {
                                let wr = &raw[r * in_dim * 2..(r + 1) * in_dim * 2];
                                for t in 0..t_len {
                                    let xr = &x[t * in_dim..(t + 1) * in_dim];
                                    let mut acc = 0.0f32;
                                    for c in 0..in_dim {
                                        acc = bf16_to_f32(wr[c * 2], wr[c * 2 + 1])
                                            .mul_add(xr[c], acc);
                                    }
                                    local[t * (r1 - r0) + (r - r0)] = acc;
                                }
                            }
                            (r0, local)
                        }))
                    })
                    .collect();
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });
            for (r0, local) in row_results {
                let nr = local.len() / t_len;
                for t in 0..t_len {
                    out[t * out_dim + r0..t * out_dim + r0 + nr]
                        .copy_from_slice(&local[t * nr..(t + 1) * nr]);
                }
            }
        }
        M5DType::U8 | M5DType::F8E4M3 => {
            let sc_raw = shards.tensor_bytes(&format!("{prefix}.weight_scale"))?;
            let n_blks = in_dim / 32;
            let n_threads = std::thread::available_parallelism()
                .map_or(8, std::num::NonZero::get)
                .min(10);
            let rows_per = out_dim.div_ceil(n_threads);
            let row_results: Vec<(usize, Vec<f32>)> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..n_threads)
                    .filter_map(|tid| {
                        let r0 = tid * rows_per;
                        let r1 = (r0 + rows_per).min(out_dim);
                        if r0 >= r1 {
                            return None;
                        }
                        Some(s.spawn(move || {
                            let mut local = vec![0.0f32; t_len * (r1 - r0)];
                            for r in r0..r1 {
                                let wr = &raw[r * in_dim..(r + 1) * in_dim];
                                let sr = &sc_raw[r * n_blks..(r + 1) * n_blks];
                                for t in 0..t_len {
                                    let xr = &x[t * in_dim..(t + 1) * in_dim];
                                    let mut acc = 0.0f32;
                                    for b in 0..n_blks {
                                        let sc = ue8m0_to_f32(sr[b]);
                                        let mut bsum = 0.0f32;
                                        for c in 0..32 {
                                            bsum = fp8_e4m3_to_f32(wr[b * 32 + c])
                                                .mul_add(xr[b * 32 + c], bsum);
                                        }
                                        acc = bsum.mul_add(sc, acc);
                                    }
                                    local[t * (r1 - r0) + (r - r0)] = acc;
                                }
                            }
                            (r0, local)
                        }))
                    })
                    .collect();
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            });
            for (r0, local) in row_results {
                let nr = local.len() / t_len;
                for t in 0..t_len {
                    out[t * out_dim + r0..t * out_dim + r0 + nr]
                        .copy_from_slice(&local[t * nr..(t + 1) * nr]);
                }
            }
        }
        other => {
            return Err(format!("oracle: unsupported weight dtype {other:?} for {w_name}").into());
        }
    }
    Ok(out)
}

pub(crate) fn expert_matvec_mxfp4(
    w_raw: &[u8],
    s_raw: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let n_blks = cols / 32;
    let row_b = cols / 2;
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let wr = &w_raw[r * row_b..(r + 1) * row_b];
        let sr = &s_raw[r * n_blks..(r + 1) * n_blks];
        let mut acc = 0.0f32;
        for b in 0..n_blks {
            let sc = ue8m0_to_f32(sr[b]);
            let mut bsum = 0.0f32;
            for i in 0..16 {
                let byte = wr[b * 16 + i];
                let w0 = FP4_LUT[(byte & 15) as usize];
                let w1 = FP4_LUT[(byte >> 4) as usize];
                bsum = w0.mul_add(x[b * 32 + i * 2], bsum);
                bsum = w1.mul_add(x[b * 32 + i * 2 + 1], bsum);
            }
            acc = bsum.mul_add(sc, acc);
        }
        out[r] = acc;
    }
    out
}

pub(crate) fn expert_matvec_q3(
    q_raw: &[u8],
    s_raw: &[u8],
    b_raw: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let n_groups = cols / 64;
    let row_b = n_groups * 24;
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let qr = &q_raw[r * row_b..(r + 1) * row_b];
        let sr = &s_raw[r * n_groups * 2..(r + 1) * n_groups * 2];
        let br = &b_raw[r * n_groups * 2..(r + 1) * n_groups * 2];
        let mut acc = 0.0f32;
        for g in 0..n_groups {
            let sc = bf16_to_f32(sr[g * 2], sr[g * 2 + 1]);
            let bi = bf16_to_f32(br[g * 2], br[g * 2 + 1]);
            let qg = &qr[g * 24..(g + 1) * 24];
            let xg = &x[g * 64..(g + 1) * 64];
            let mut sqx = 0.0f32;
            let mut sx = 0.0f32;
            for tr in 0..8 {
                let u24 = u32::from(qg[tr * 3])
                    | (u32::from(qg[tr * 3 + 1]) << 8)
                    | (u32::from(qg[tr * 3 + 2]) << 16);
                for j in 0..8 {
                    let xv = xg[tr * 8 + j];
                    let qv = u8::try_from((u24 >> (j * 3)) & 7).unwrap_or(0);
                    sqx = f32::from(qv).mul_add(xv, sqx);
                    sx += xv;
                }
            }
            acc += sqx.mul_add(sc, sx * bi);
        }
        out[r] = acc;
    }
    out
}

pub(crate) fn wide_read(
    streams: &[f32],
    read_logit: &[f32],
    t_len: usize,
    num_res: usize,
    dim: usize,
) -> Vec<f32> {
    let weights: Vec<f32> = read_logit.iter().map(|&l| sigmoid(l)).collect();
    let mut out = vec![0.0f32; t_len * dim];
    for t in 0..t_len {
        for d in 0..dim {
            let mut acc = 0.0f32;
            for s in 0..num_res {
                acc += weights[s] * streams[(t * num_res + s) * dim + d];
            }
            out[t * dim + d] = acc;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn wide_write(
    streams: &mut [f32],
    upd: &[f32],
    write_logit: &[f32],
    ret_logit: &[f32],
    max_forget: f32,
    t_len: usize,
    num_res: usize,
    dim: usize,
) {
    let ws: Vec<f32> = write_logit.iter().map(|&l| sigmoid(l) * 2.0).collect();
    let rs: Vec<f32> = ret_logit
        .iter()
        .map(|&l| 1.0 - max_forget * sigmoid(-l))
        .collect();
    for t in 0..t_len {
        for s in 0..num_res {
            for d in 0..dim {
                let idx = (t * num_res + s) * dim + d;
                streams[idx] = streams[idx] * rs[s] + upd[t * dim + d] * ws[s];
            }
        }
    }
}

pub(crate) fn conv1d_silu(x: &[f32], w: &[f32], t_len: usize, channels: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t_len * channels];
    for t in 0..t_len {
        for c in 0..channels {
            let mut acc = 0.0f32;
            for k in 0..4 {
                if t + k >= 3 {
                    let src_t = t + k - 3;
                    acc += x[src_t * channels + c] * w[c * 4 + k];
                }
            }
            out[t * channels + c] = silu(acc);
        }
    }
    out
}
