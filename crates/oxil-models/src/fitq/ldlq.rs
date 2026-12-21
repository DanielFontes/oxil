//! QTIP-style Block-16 LDLQ (Cholesky Hessian error feedback) + Hessian-optimal FP32 row scale
//! polish for FITQ v1.0 / `oQh` v2 trellis matrices (zero runtime overhead, 100% format-compatible).

use crate::ModelError;
use crate::fitq::code::{
    TRELLIS_TILE_STEPS, TRELLIS_TILE_VALUES, TrellisCode, decode_tile, f16_to_f32,
};
use crate::fitq::encode_bits::{FITQ_MIN_SCALE_F16, best_f16_ls_scale};
use crate::fitq::encode_matrix::{EncodedPackedMatrix, FitqTileBackend};
use crate::fitq::encode_trellis::FitqEffort;
use crate::fitq::rotation::{fwht_f64_in_place, pack_signs, rotate_f64_to_f32};

/// Precomputed Block-16 Cholesky LDLT factorization `H_rot + lambda*I = L_B D_B L_B^T`
/// aligned to FITQ's `16`-column trellis tiles (`dim % 16 == 0`).
#[derive(Debug, Clone)]
pub struct Block16LdlqPlan {
    /// Input column dimension (`K`, e.g. `768` for Mistral 5 `w1`).
    pub dim: usize,
    /// Number of `16`-column blocks (`dim / 16`).
    pub n_blocks: usize,
    /// Block unit lower-triangular feedback matrices `L_B[j, b]` (`16 x 16` row-major) for `j > b`,
    /// indexed by `block_offset(j, b) * 256` where `block_offset(j, b) = j * (j - 1) / 2 + b`.
    pub l_blocks_f32: Vec<f32>,
    /// Per-block `4`-step normalized importance weights (`[n_blocks][4]`) from `diag(D_B[b])`.
    pub diag_step_weights: Vec<[f32; 4]>,
    /// Exact damped rotated Hessian `H_damp [dim, dim]` (row-major `f64`) for Hessian-optimal LS polish.
    pub h_damp: Vec<f64>,
    /// Damping fraction `lambda / mean_diag` actually used for SPD stability.
    pub damp_used: f64,
    /// Ratio `max(diag(H_rot)) / min(diag(H_rot))` (diagnostic anisotropy indicator).
    pub diag_ratio: f64,
}

impl Block16LdlqPlan {
    #[inline]
    fn lb_slice(&self, j: usize, b: usize) -> &[f32] {
        debug_assert!(j > b && j < self.n_blocks);
        let idx = (j * (j - 1)) / 2 + b;
        &self.l_blocks_f32[idx * 256..(idx + 1) * 256]
    }
}

/// Rotates a symmetric `[dim, dim]` input Hessian `H` into FITQ's input Hadamard basis:
/// `H_rot = H_{rot_in} diag(sig_in) H diag(sig_in) H_{rot_in}^T`.
pub fn rotate_hessian_in(
    h_orig: &[f64],
    dim: usize,
    rot_in: usize,
    sig_in: &[u8],
) -> Result<Vec<f64>, ModelError> {
    if dim == 0 || !dim.is_multiple_of(16) || h_orig.len() != dim * dim || sig_in.len() != dim {
        return Err(ModelError::InvalidShape(format!(
            "rotate_hessian_in invalid dim={dim}, h={}, sig={}",
            h_orig.len(),
            sig_in.len()
        )));
    }
    let mut work = vec![0.0_f64; dim * dim];
    // Symmetrize input first.
    for r in 0..dim {
        for c in 0..dim {
            work[r * dim + c] = f64::midpoint(h_orig[r * dim + c], h_orig[c * dim + r]);
        }
    }
    if rot_in == 0 || !rot_in.is_power_of_two() || !dim.is_multiple_of(rot_in) {
        return Err(ModelError::InvalidShape(format!(
            "rotate_hessian_in invalid rot_in={rot_in} for dim={dim}"
        )));
    }
    if rot_in == 1 {
        return Ok(work);
    }
    // Right multiply: each row *= sig_in then FWHT.
    for row in work.chunks_exact_mut(dim) {
        for (v, &s) in row.iter_mut().zip(sig_in.iter()) {
            if s != 0 {
                *v = -*v;
            }
        }
        fwht_f64_in_place(row, rot_in)?;
    }
    // Left multiply: each col *= sig_in then FWHT.
    let mut col_buf = vec![0.0_f64; dim];
    for c in 0..dim {
        for r in 0..dim {
            let v = work[r * dim + c];
            col_buf[r] = if sig_in[r] != 0 { -v } else { v };
        }
        fwht_f64_in_place(&mut col_buf, rot_in)?;
        for r in 0..dim {
            work[r * dim + c] = col_buf[r];
        }
    }
    // Re-symmetrize to remove floating rounding asymmetry.
    for r in 0..dim {
        for c in (r + 1)..dim {
            let avg = f64::midpoint(work[r * dim + c], work[c * dim + r]);
            work[r * dim + c] = avg;
            work[c * dim + r] = avg;
        }
    }
    Ok(work)
}

/// Computes scalar lower Cholesky `A = R R^T` (`R` lower-triangular, row-major). Returns `None` if non-SPD.
fn cholesky_lower(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut r = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            let ri = &r[i * n..i * n + j];
            let rj = &r[j * n..j * n + j];
            for k in 0..j {
                sum -= ri[k] * rj[k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                r[i * n + i] = sum.sqrt();
            } else {
                r[i * n + j] = sum / r[j * n + j];
            }
        }
    }
    Some(r)
}

/// Inverts a `16 x 16` lower-triangular matrix `L` into `inv` (`inv * L = I`).
fn invert_lower_16(l_blk: &[f64; 256]) -> [f64; 256] {
    let mut inv = [0.0_f64; 256];
    for i in 0..16 {
        inv[i * 16 + i] = 1.0 / l_blk[i * 16 + i];
        for j in 0..i {
            let mut s = 0.0_f64;
            for k in j..i {
                s += l_blk[i * 16 + k] * inv[k * 16 + j];
            }
            inv[i * 16 + j] = -s / l_blk[i * 16 + i];
        }
    }
    inv
}

/// Computes the exact QTIP Block-16 LDLT plan `H_rot + lambda*I = L_B D_B L_B^T`.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn compute_block16_ldlt(
    h_rot: &[f64],
    dim: usize,
    damp_frac: f64,
) -> Result<Block16LdlqPlan, ModelError> {
    if dim == 0 || !dim.is_multiple_of(16) || h_rot.len() != dim * dim {
        return Err(ModelError::InvalidShape(format!(
            "compute_block16_ldlt invalid dim={dim}, len={}",
            h_rot.len()
        )));
    }
    let mut trace = 0.0_f64;
    let mut d_min = f64::INFINITY;
    let mut d_max = 0.0_f64;
    for i in 0..dim {
        let d = h_rot[i * dim + i].max(0.0);
        trace += d;
        d_min = d_min.min(d);
        d_max = d_max.max(d);
    }
    let mean_diag = if trace > 0.0 { trace / dim as f64 } else { 1.0 };
    let diag_ratio = if d_min > 1e-18 { d_max / d_min } else { 1e6 };

    let inv_scale = 1.0 / mean_diag;
    let mut h_damp = vec![0.0_f64; dim * dim];
    let mut r_lo = None;
    let mut damp_used = damp_frac.max(1e-4);
    for &mult in &[1.0_f64, 2.0, 5.0, 10.0, 25.0, 100.0] {
        let df = (damp_frac.max(1e-4) * mult).min(1.0);
        for r in 0..dim {
            for c in 0..dim {
                h_damp[r * dim + c] =
                    f64::midpoint(h_rot[r * dim + c], h_rot[c * dim + r]) * inv_scale;
            }
            h_damp[r * dim + r] += df;
        }
        if let Some(chol) = cholesky_lower(&h_damp, dim) {
            r_lo = Some(chol);
            damp_used = df;
            break;
        }
    }
    let r_lo = r_lo.ok_or_else(|| {
        ModelError::UnsupportedFormat("compute_block16_ldlt: Hessian failed Cholesky".into())
    })?;

    let n_blocks = dim / 16;
    let mut r_diag_inv = vec![[0.0_f64; 256]; n_blocks];
    let mut diag_step_weights = vec![[1.0_f32; 4]; n_blocks];
    for b in 0..n_blocks {
        let mut rbb = [0.0_f64; 256];
        for lr in 0..16 {
            for lc in 0..=lr {
                rbb[lr * 16 + lc] = r_lo[(b * 16 + lr) * dim + (b * 16 + lc)];
            }
        }
        r_diag_inv[b] = invert_lower_16(&rbb);
        // diag(D_B[b])[lr] = sum_{k<=lr} rbb[lr, k]^2
        let mut d_step = [0.0_f64; 4];
        for lr in 0..16 {
            let mut d_val = 0.0_f64;
            for k in 0..=lr {
                d_val += rbb[lr * 16 + k] * rbb[lr * 16 + k];
            }
            d_step[lr / 4] += d_val * 0.25;
        }
        let max_s = d_step.iter().copied().fold(0.0_f64, f64::max);
        for st in 0..4 {
            diag_step_weights[b][st] = if max_s > 0.0 {
                (d_step[st] / max_s).max(0.05) as f32
            } else {
                1.0
            };
        }
    }

    let n_pairs = (n_blocks * (n_blocks - 1)) / 2;
    let mut l_blocks_f32 = vec![0.0_f32; n_pairs * 256];
    for j in 1..n_blocks {
        for b in 0..j {
            let dst_idx = (j * (j - 1)) / 2 + b;
            let dst = &mut l_blocks_f32[dst_idx * 256..(dst_idx + 1) * 256];
            let inv_b = &r_diag_inv[b];
            // L_B[j, b] = R[j, b] * R[b, b]^{-1}
            for lr in 0..16 {
                let r_row = &r_lo[(j * 16 + lr) * dim + b * 16..(j * 16 + lr) * dim + b * 16 + 16];
                for lc in 0..16 {
                    let mut acc = 0.0_f64;
                    for k in lc..16 {
                        acc += r_row[k] * inv_b[k * 16 + lc];
                    }
                    dst[lr * 16 + lc] = acc as f32;
                }
            }
        }
    }

    Ok(Block16LdlqPlan {
        dim,
        n_blocks,
        l_blocks_f32,
        diag_step_weights,
        h_damp,
        damp_used,
        diag_ratio,
    })
}

const fn ldlq_overload_span_sigma(code: TrellisCode) -> f64 {
    match code {
        TrellisCode::T1p5 => 2.15 * 1.60,
        TrellisCode::T2 => 2.374 * 1.60,
        TrellisCode::T2p5 => 2.595 * 1.60,
        TrellisCode::T3 => 2.641 * 1.60,
        TrellisCode::T3p5 => 3.055 * 1.15,
        TrellisCode::T4 => 3.426 * 1.15,
        TrellisCode::T5 => 3.781 * 1.05,
        TrellisCode::T6 => 4.138 * 1.05,
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn init_scales_f32(vals: &[f32], rows: usize, cols: usize, code: TrellisCode) -> Vec<f32> {
    let max_span = ldlq_overload_span_sigma(code);
    let min_s = f16_to_f32(FITQ_MIN_SCALE_F16);
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        let mut ss = 0.0_f64;
        let mut max_abs = 0.0_f64;
        for &w in row {
            if w.is_finite() {
                let wf = f64::from(w);
                ss += wf * wf;
                max_abs = max_abs.max(wf.abs());
            }
        }
        if max_abs <= 0.0 {
            out.push(min_s);
        } else {
            let sigma = (ss / cols as f64).sqrt();
            let s_init = sigma.max(max_abs / max_span) as f32;
            out.push(s_init.max(min_s));
        }
    }
    out
}

/// Encodes a batch of `[rows, cols]` matrices sharing `sig_in` and `plan` using exact
/// QTIP Block-16 LDLQ on Metal GPU (`backend`) + Hessian-optimal FP32 `s_row_f32` polish.
///
/// Batches `B` matrices together across each of the `cols / 16` column blocks so Metal GPU stays
/// saturated (`B * (rows / 16)` tiles per dispatch) while CPU feedback runs in parallel across threads.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
pub fn encode_batch_packed_ldlq(
    weights_batch: &[&[f32]],
    rows: usize,
    cols: usize,
    code: TrellisCode,
    rot_in: usize,
    rot_out: usize,
    sig_in: &[u8],
    sig_outs: &[&[u8]],
    plan: &Block16LdlqPlan,
    effort: FitqEffort,
    backend: &dyn FitqTileBackend,
    hessian_ls_polish: bool,
) -> Result<Vec<EncodedPackedMatrix>, ModelError> {
    let batch_n = weights_batch.len();
    if batch_n == 0 {
        return Ok(Vec::new());
    }
    if sig_outs.len() != batch_n
        || plan.dim != cols
        || !rows.is_multiple_of(16)
        || !cols.is_multiple_of(16)
    {
        return Err(ModelError::InvalidShape(format!(
            "encode_batch_packed_ldlq mismatch: batch={batch_n}, sig_outs={}, [{rows},{cols}], plan.dim={}",
            sig_outs.len(),
            plan.dim
        )));
    }
    let r_tiles = rows / 16;
    let c_tiles = cols / 16;
    let w_tile = code.tile_words();
    let unit = code.default_unit();
    let centre = code.centre();
    let n_threads = std::thread::available_parallelism()
        .map_or(8, std::num::NonZero::get)
        .min(8)
        .min(batch_n.max(1));

    // Step 1: Rotate all B matrices in parallel & initialize row scales.
    let mut w_rot_all: Vec<Vec<f32>> = vec![Vec::new(); batch_n];
    let mut s_init_all: Vec<Vec<f32>> = vec![Vec::new(); batch_n];
    let mut osigns_all: Vec<Option<Vec<u32>>> = vec![None; batch_n];
    std::thread::scope(|scope| -> Result<(), ModelError> {
        let chunk = batch_n.div_ceil(n_threads);
        let mut handles = Vec::new();
        let mut rem_rot = w_rot_all.as_mut_slice();
        let mut rem_sc = s_init_all.as_mut_slice();
        let mut rem_os = osigns_all.as_mut_slice();
        let mut base = 0usize;
        while base < batch_n {
            let take = chunk.min(batch_n - base);
            let (r_ch, r_rest) = rem_rot.split_at_mut(take);
            let (s_ch, s_rest) = rem_sc.split_at_mut(take);
            let (o_ch, o_rest) = rem_os.split_at_mut(take);
            rem_rot = r_rest;
            rem_sc = s_rest;
            rem_os = o_rest;
            let w_ch = &weights_batch[base..base + take];
            let out_sig_ch = &sig_outs[base..base + take];
            handles.push(scope.spawn(move || -> Result<(), ModelError> {
                for i in 0..take {
                    let rot = rotate_f64_to_f32(
                        w_ch[i],
                        rows,
                        cols,
                        Some(sig_in),
                        rot_in,
                        Some(out_sig_ch[i]),
                        rot_out,
                    )?;
                    s_ch[i] = init_scales_f32(&rot, rows, cols, code);
                    o_ch[i] = if rot_out > 1 {
                        Some(pack_signs(out_sig_ch[i])?)
                    } else {
                        None
                    };
                    r_ch[i] = rot;
                }
                Ok(())
            }));
            base += take;
        }
        for h in handles {
            h.join().map_err(|_| {
                ModelError::UnsupportedFormat("ldlq rotate worker panicked".into())
            })??;
        }
        Ok(())
    })?;

    let mut w_work_all: Vec<Vec<f32>> = w_rot_all.clone();
    let mut streams_all: Vec<Vec<u32>> = vec![vec![0u32; r_tiles * c_tiles * w_tile]; batch_n];
    let mut decoded_q_all: Vec<Vec<u8>> = vec![vec![0u8; rows * cols]; batch_n];

    // Step 2: Block-16 LDLQ right-to-left (`j = c_tiles - 1` down to `0`).
    let tiles_per_col_step = batch_n * r_tiles;
    let mut col_targets = vec![[0.0_f32; TRELLIS_TILE_VALUES]; tiles_per_col_step];
    let mut col_weights = vec![[1.0_f32; TRELLIS_TILE_STEPS]; tiles_per_col_step];
    let mut col_out = vec![0u32; tiles_per_col_step * w_tile];

    for j in (0..c_tiles).rev() {
        let step_dw = plan.diag_step_weights[j];
        // Pack targets/weights for column-block `j` across all B matrices in parallel.
        std::thread::scope(|scope| {
            let chunk = batch_n.div_ceil(n_threads);
            let mut rem_t = col_targets.as_mut_slice();
            let mut rem_w = col_weights.as_mut_slice();
            let mut base = 0usize;
            while base < batch_n {
                let take = chunk.min(batch_n - base);
                let (t_ch, t_rest) = rem_t.split_at_mut(take * r_tiles);
                let (w_ch, w_rest) = rem_w.split_at_mut(take * r_tiles);
                rem_t = t_rest;
                rem_w = w_rest;
                let work_ref = &w_work_all[base..base + take];
                let sc_ref = &s_init_all[base..base + take];
                scope.spawn(move || {
                    for e in 0..take {
                        let work = &work_ref[e];
                        let s_row = &sc_ref[e];
                        for tr in 0..r_tiles {
                            let tidx = e * r_tiles + tr;
                            let mut max_s = 0.0_f32;
                            for lr in 0..16 {
                                max_s = max_s.max(s_row[tr * 16 + lr]);
                            }
                            let inv_max_s = if max_s > 0.0 && max_s.is_finite() {
                                1.0 / max_s
                            } else {
                                0.0
                            };
                            let mut max_w = 0.0_f32;
                            for lr in 0..16 {
                                let r = tr * 16 + lr;
                                let s_r = s_row[r];
                                let inv = 1.0 / (s_r * unit);
                                let rel_s = s_r * inv_max_s;
                                let row_w = rel_s * rel_s;
                                for (st, &dw) in step_dw.iter().enumerate() {
                                    let sw = row_w * dw;
                                    col_w_set(&mut w_ch[tidx], lr * 4 + st, sw);
                                    max_w = max_w.max(sw);
                                }
                                let src = r * cols + j * 16;
                                for lc in 0..16 {
                                    let wv = work[src + lc];
                                    let t = wv * inv + centre;
                                    t_ch[tidx][lr * 16 + lc] = if t.is_finite() {
                                        t.clamp(-1e6, 1e6)
                                    } else {
                                        centre
                                    };
                                }
                            }
                            if max_w > 0.0 && max_w.is_finite() {
                                for w in &mut w_ch[tidx] {
                                    *w /= max_w;
                                }
                            } else {
                                w_ch[tidx].fill(1.0);
                            }
                        }
                    }
                });
                base += take;
            }
        });

        backend.encode_tiles_batch(&col_targets, &col_weights, code, effort, &mut col_out)?;

        // Decode column-block `j`, store streams/q, and propagate `E_orig @ L_B[j, b]` into `b < j` via AMX SGEMM!
        let mut l_strip = Vec::new();
        if j > 0 {
            let strip_cols = j * 16;
            l_strip.resize(16 * strip_cols, 0.0_f32);
            for b in 0..j {
                let lb = plan.lb_slice(j, b);
                for k in 0..16 {
                    l_strip[k * strip_cols + b * 16..k * strip_cols + (b + 1) * 16]
                        .copy_from_slice(&lb[k * 16..(k + 1) * 16]);
                }
            }
        }
        let l_strip_ref = l_strip.as_slice();
        let col_out_ref = col_out.as_slice();
        let fb_threads = n_threads.min(4);
        std::thread::scope(|scope| -> Result<(), ModelError> {
            let chunk = batch_n.div_ceil(fb_threads);
            let mut handles = Vec::new();
            let mut rem_work = w_work_all.as_mut_slice();
            let mut rem_st = streams_all.as_mut_slice();
            let mut rem_dq = decoded_q_all.as_mut_slice();
            let mut base = 0usize;
            while base < batch_n {
                let take = chunk.min(batch_n - base);
                let (wk_ch, wk_rest) = rem_work.split_at_mut(take);
                let (st_ch, st_rest) = rem_st.split_at_mut(take);
                let (dq_ch, dq_rest) = rem_dq.split_at_mut(take);
                rem_work = wk_rest;
                rem_st = st_rest;
                rem_dq = dq_rest;
                let rot_ch = &w_rot_all[base..base + take];
                let scale_ch = &s_init_all[base..base + take];
                let out_base = base * r_tiles;
                handles.push(scope.spawn(move || -> Result<(), ModelError> {
                    let mut tile_buf = [0u8; TRELLIS_TILE_VALUES];
                    let mut err_j = vec![0.0_f32; rows * 16];
                    for e in 0..take {
                        let s_row = &scale_ch[e];
                        let w_rot = &rot_ch[e];
                        let w_work = &mut wk_ch[e];
                        let st_dst = &mut st_ch[e];
                        let dq_dst = &mut dq_ch[e];
                        for tr in 0..r_tiles {
                            let src_t = (out_base + e * r_tiles + tr) * w_tile;
                            let dst_t = (tr * c_tiles + j) * w_tile;
                            let tw = &col_out_ref[src_t..src_t + w_tile];
                            st_dst[dst_t..dst_t + w_tile].copy_from_slice(tw);
                            decode_tile(tw, code, &mut tile_buf)?;
                            for lr in 0..16 {
                                let r = tr * 16 + lr;
                                let scale = s_row[r] * unit;
                                let q_row = &tile_buf[lr * 16..lr * 16 + 16];
                                dq_dst[r * cols + j * 16..r * cols + j * 16 + 16]
                                    .copy_from_slice(q_row);
                                if j > 0 {
                                    let wr = &w_rot[r * cols + j * 16..r * cols + j * 16 + 16];
                                    let er = &mut err_j[r * 16..(r + 1) * 16];
                                    for lc in 0..16 {
                                        let w_hat = (f32::from(q_row[lc]) - centre) * scale;
                                        er[lc] = wr[lc] - w_hat;
                                    }
                                }
                            }
                        }
                        if j > 0 {
                            let strip_cols = j * 16;
                            oxil_metal::blas_sgemm_f32(
                                false,
                                false,
                                rows as u32,
                                strip_cols as u32,
                                16,
                                1.0,
                                &err_j,
                                16,
                                l_strip_ref,
                                strip_cols as u32,
                                1.0,
                                w_work,
                                cols as u32,
                            )
                            .map_err(|err| ModelError::UnsupportedFormat(err.to_string()))?;
                        }
                    }
                    Ok(())
                }));
                base += take;
            }
            for h in handles {
                h.join().map_err(|_| {
                    ModelError::UnsupportedFormat("ldlq feedback worker panicked".into())
                })??;
            }
            Ok(())
        })?;
    }

    // Step 3: Exact Hessian-weighted (or Euclidean) FP32 + f16 LS `s_row` polish via AMX SGEMM!
    let h_f32: Vec<f32> = if hessian_ls_polish {
        plan.h_damp.iter().map(|&v| v as f32).collect()
    } else {
        Vec::new()
    };
    let h_f32_ref = h_f32.as_slice();
    let mut results: Vec<Option<EncodedPackedMatrix>> = vec![None; batch_n];
    let pol_threads = n_threads.min(4);
    std::thread::scope(|scope| -> Result<(), ModelError> {
        let chunk = batch_n.div_ceil(pol_threads);
        let mut handles = Vec::new();
        let mut rem_res = results.as_mut_slice();
        let mut rem_st = streams_all.as_mut_slice();
        let mut rem_os = osigns_all.as_mut_slice();
        let mut base = 0usize;
        while base < batch_n {
            let take = chunk.min(batch_n - base);
            let (res_ch, res_rest) = rem_res.split_at_mut(take);
            let (st_ch, st_rest) = rem_st.split_at_mut(take);
            let (os_ch, os_rest) = rem_os.split_at_mut(take);
            rem_res = res_rest;
            rem_st = st_rest;
            rem_os = os_rest;
            let rot_ch = &w_rot_all[base..base + take];
            let dq_ch = &decoded_q_all[base..base + take];
            handles.push(scope.spawn(move || -> Result<(), ModelError> {
                let mut q_mat = vec![0.0_f32; rows * cols];
                let mut hq_mat = if hessian_ls_polish {
                    vec![0.0_f32; rows * cols]
                } else {
                    Vec::new()
                };
                let min_s = f16_to_f32(FITQ_MIN_SCALE_F16);
                for e in 0..take {
                    let w_rot = &rot_ch[e];
                    let dq = &dq_ch[e];
                    for (dst, &qv) in q_mat.iter_mut().zip(dq.iter()) {
                        *dst = (f32::from(qv) - centre) * unit;
                    }
                    if hessian_ls_polish {
                        oxil_metal::blas_sgemm_f32(
                            false,
                            false,
                            rows as u32,
                            cols as u32,
                            cols as u32,
                            1.0,
                            &q_mat,
                            cols as u32,
                            h_f32_ref,
                            cols as u32,
                            0.0,
                            &mut hq_mat,
                            cols as u32,
                        )
                        .map_err(|err| ModelError::UnsupportedFormat(err.to_string()))?;
                    }
                    let mut s_row_f16 = vec![FITQ_MIN_SCALE_F16; rows];
                    let mut s_row_f32 = vec![min_s; rows];
                    let mut sig_pow = 0.0_f64;
                    let mut err_pow = 0.0_f64;
                    for r in 0..rows {
                        let wr = &w_rot[r * cols..(r + 1) * cols];
                        let q_unit = &q_mat[r * cols..(r + 1) * cols];
                        let mut euc_num = 0.0_f64;
                        let mut euc_den = 0.0_f64;
                        for c in 0..cols {
                            euc_num += f64::from(wr[c]) * f64::from(q_unit[c]);
                            euc_den += f64::from(q_unit[c]) * f64::from(q_unit[c]);
                        }
                        let euc_s = if euc_den > 0.0 && euc_num > 0.0 {
                            euc_num / euc_den
                        } else {
                            f64::from(min_s)
                        };
                        let (best_num, best_den) = if hessian_ls_polish {
                            let hq = &hq_mat[r * cols..(r + 1) * cols];
                            let mut h_num = 0.0_f64;
                            let mut h_den = 0.0_f64;
                            for c in 0..cols {
                                h_num += f64::from(wr[c]) * f64::from(hq[c]);
                                h_den += f64::from(q_unit[c]) * f64::from(hq[c]);
                            }
                            if h_num.is_finite() && h_den.is_finite() && h_den > 0.0 && h_num > 0.0
                            {
                                let h_s = h_num / h_den;
                                if h_s > 0.5 * euc_s && h_s < 2.0 * euc_s {
                                    (h_num, h_den)
                                } else {
                                    (euc_num, euc_den)
                                }
                            } else {
                                (euc_num, euc_den)
                            }
                        } else {
                            (euc_num, euc_den)
                        };
                        s_row_f16[r] = best_f16_ls_scale(best_num, best_den);
                        let s_f32 = if best_num.is_finite()
                            && best_den.is_finite()
                            && best_den > 0.0
                            && best_num > 0.0
                        {
                            let raw = (best_num / best_den) as f32;
                            if raw.is_finite() {
                                raw.clamp(min_s, f32::MAX / 2.0)
                            } else {
                                min_s
                            }
                        } else {
                            min_s
                        };
                        s_row_f32[r] = s_f32;
                        let s_r = f64::from(s_f32);
                        for c in 0..cols {
                            let wf = f64::from(wr[c]);
                            let diff = wf - f64::from(q_unit[c]) * s_r;
                            sig_pow += wf * wf;
                            err_pow += diff * diff;
                        }
                    }
                    let sqnr_db = if sig_pow <= 0.0 {
                        f64::INFINITY
                    } else if err_pow <= 0.0 {
                        120.0
                    } else {
                        10.0 * (sig_pow / err_pow).log10()
                    };
                    res_ch[e] = Some(EncodedPackedMatrix {
                        streams: std::mem::take(&mut st_ch[e]),
                        s_row_f16,
                        s_row_f32,
                        out_signs: os_ch[e].take(),
                        unit,
                        sqnr_db,
                    });
                }
                Ok(())
            }));
            base += take;
        }
        for h in handles {
            h.join().map_err(|_| {
                ModelError::UnsupportedFormat("ldlq polish worker panicked".into())
            })??;
        }
        Ok(())
    })?;

    Ok(results.into_iter().flatten().collect())
}

#[inline]
fn col_w_set(arr: &mut [f32; TRELLIS_TILE_STEPS], idx: usize, val: f32) {
    arr[idx] = val;
}

/// Evaluates exact Hessian-weighted output SQNR `10 * log10(trace(W H W^T) / trace((W - Wh) H (W - Wh)^T))`
/// for an encoded matrix in its rotated basis (`H_rot`).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn eval_hessian_sqnr_db(
    w_rot: &[f32],
    w_hat_rot: &[f32],
    h_rot: &[f64],
    rows: usize,
    cols: usize,
) -> f64 {
    let mut sig = 0.0_f64;
    let mut err = 0.0_f64;
    let mut hw = vec![0.0_f64; cols];
    let mut he = vec![0.0_f64; cols];
    for r in 0..rows {
        let wr = &w_rot[r * cols..(r + 1) * cols];
        let wh = &w_hat_rot[r * cols..(r + 1) * cols];
        for c0 in 0..cols {
            let hr = &h_rot[c0 * cols..(c0 + 1) * cols];
            let mut sw = 0.0_f64;
            let mut se = 0.0_f64;
            for c1 in 0..cols {
                let wv = f64::from(wr[c1]);
                let dv = wv - f64::from(wh[c1]);
                sw += hr[c1] * wv;
                se += hr[c1] * dv;
            }
            hw[c0] = sw;
            he[c0] = se;
        }
        for c0 in 0..cols {
            let wv = f64::from(wr[c0]);
            let dv = wv - f64::from(wh[c0]);
            sig += wv * hw[c0];
            err += dv * he[c0];
        }
    }
    if sig <= 0.0 {
        f64::INFINITY
    } else if err <= 0.0 {
        120.0
    } else {
        10.0 * (sig / err).log10()
    }
}
