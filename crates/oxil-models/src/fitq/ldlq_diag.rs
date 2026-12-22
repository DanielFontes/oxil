//! Per-expert diagonal-Hessian Block-16 LDLQ encoder for wide `w2` MoE matrices (`cols = 4096`).
//!
//! Exploits the exact Walsh-Hadamard diagonal identity for block-diagonal `rot_in = 128` input
//! rotations: `H_s = W_128 diag(d_s) W_128^T` satisfies `(H_s)_{i,j} = (1 / sqrt(128)) (W_128 d_s)[i ^ j]`
//! independently of random input signs `sig_in` (`s_k^2 = 1`), and `H_s q = W_128 (d_s * (W_128 q))`.
//! Thus the `4096 x 4096` Block-16 LDLT decouples into `32` independent `128 x 128` (`8`-block) LDLTs
//! that run across all slices & experts in just `8` batched Metal GPU dispatches — zero extra bytes,
//! zero runtime overhead, and exact `O(N log N)` Hessian-weighted LS row-scale polish!

use crate::ModelError;
use crate::fitq::code::{
    TRELLIS_TILE_STEPS, TRELLIS_TILE_VALUES, TrellisCode, decode_tile, f16_to_f32,
};
use crate::fitq::encode_bits::{FITQ_MIN_SCALE_F16, best_f16_ls_scale};
use crate::fitq::encode_matrix::{EncodedPackedMatrix, FitqTileBackend};
use crate::fitq::encode_trellis::FitqEffort;
use crate::fitq::ldlq::{Block16LdlqPlan, compute_block16_ldlt};
use crate::fitq::rotation::{fwht_f64_in_place, pack_signs, rotate_f64_to_f32};

const fn diag_overload_span_sigma(code: TrellisCode) -> f64 {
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
    let max_span = diag_overload_span_sigma(code);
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

/// Builds the exact `rot_in x rot_in` Walsh-Hadamard rotated Hessian `H_s = W_R diag(d_s) W_R^T`
/// in `O(R log R + R^2)` using `(H_s)_{i,j} = (1 / sqrt(R)) * (W_R d_s)[i ^ j]`.
#[allow(clippy::cast_precision_loss)]
pub fn walsh_diag_hessian_block(d_slice: &[f64]) -> Result<Vec<f64>, ModelError> {
    let r = d_slice.len();
    if r == 0 || !r.is_power_of_two() {
        return Err(ModelError::InvalidShape(format!(
            "walsh_diag_hessian_block requires power-of-two len, got {r}"
        )));
    }
    let mut c = d_slice.to_vec();
    fwht_f64_in_place(&mut c, r)?;
    let inv_sqrt = (r as f64).sqrt().recip();
    for v in &mut c {
        *v *= inv_sqrt;
    }
    let mut h = vec![0.0_f64; r * r];
    for i in 0..r {
        let row = &mut h[i * r..(i + 1) * r];
        for (j, dst) in row.iter_mut().enumerate() {
            *dst = c[i ^ j];
        }
    }
    Ok(h)
}

#[inline]
fn lb_slice(plan: &Block16LdlqPlan, j: usize, b: usize) -> &[f32] {
    let idx = (j * (j - 1)) / 2 + b;
    &plan.l_blocks_f32[idx * 256..(idx + 1) * 256]
}

/// Encodes a batch of `[rows, cols]` matrices with per-matrix diagonal activation Hessians
/// `h_diag_batch[e][0..cols]` (`E[h_j^2]`), using block-diagonal `rot_in`-slice Block-16 LDLQ
/// (`rot_in / 16` batched GPU sweeps total) + exact `O(cols log rot_in)` FWHT Hessian-LS polish.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names
)]
pub fn encode_batch_packed_diag_ldlq(
    weights_batch: &[&[f32]],
    h_diag_batch: &[&[f32]],
    rows: usize,
    cols: usize,
    code: TrellisCode,
    rot_in: usize,
    rot_out: usize,
    sig_ins: &[&[u8]],
    sig_outs: &[&[u8]],
    damp_frac: f64,
    effort: FitqEffort,
    backend: &dyn FitqTileBackend,
) -> Result<Vec<EncodedPackedMatrix>, ModelError> {
    let batch_n = weights_batch.len();
    if batch_n == 0 {
        return Ok(Vec::new());
    }
    if h_diag_batch.len() != batch_n
        || sig_ins.len() != batch_n
        || sig_outs.len() != batch_n
        || !rows.is_multiple_of(16)
        || !cols.is_multiple_of(rot_in)
        || !(16..=512).contains(&rot_in)
        || !rot_in.is_power_of_two()
    {
        return Err(ModelError::InvalidShape(format!(
            "encode_batch_packed_diag_ldlq mismatch: batch={batch_n}, [{rows},{cols}], rot_in={rot_in}"
        )));
    }

    let r_tiles = rows / 16;
    let c_tiles = cols / 16;
    let n_slices = cols / rot_in;
    let b_per_slice = rot_in / 16;
    let w_tile = code.tile_words();
    let unit = code.default_unit();
    let centre = code.centre();
    let n_threads = std::thread::available_parallelism()
        .map_or(8, std::num::NonZero::get)
        .min(8)
        .min(batch_n.max(1));

    // Step 1: Rotate all matrices & precompute exact per-expert per-slice Block-16 LDLT plans in parallel!
    let mut w_rot_all: Vec<Vec<f32>> = vec![Vec::new(); batch_n];
    let mut s_init_all: Vec<Vec<f32>> = vec![Vec::new(); batch_n];
    let mut osigns_all: Vec<Option<Vec<u32>>> = vec![None; batch_n];
    let mut plans_all: Vec<Vec<Block16LdlqPlan>> = vec![Vec::new(); batch_n];
    let mut d_damped_all: Vec<Vec<f64>> = vec![Vec::new(); batch_n];

    std::thread::scope(|scope| -> Result<(), ModelError> {
        let chunk = batch_n.div_ceil(n_threads);
        let mut handles = Vec::new();
        let mut rem_rot = w_rot_all.as_mut_slice();
        let mut rem_sc = s_init_all.as_mut_slice();
        let mut rem_os = osigns_all.as_mut_slice();
        let mut rem_pl = plans_all.as_mut_slice();
        let mut rem_dd = d_damped_all.as_mut_slice();
        let mut base = 0usize;
        while base < batch_n {
            let take = chunk.min(batch_n - base);
            let (r_ch, r_rest) = rem_rot.split_at_mut(take);
            let (s_ch, s_rest) = rem_sc.split_at_mut(take);
            let (o_ch, o_rest) = rem_os.split_at_mut(take);
            let (p_ch, p_rest) = rem_pl.split_at_mut(take);
            let (d_ch, d_rest) = rem_dd.split_at_mut(take);
            rem_rot = r_rest;
            rem_sc = s_rest;
            rem_os = o_rest;
            rem_pl = p_rest;
            rem_dd = d_rest;
            let w_ch = &weights_batch[base..base + take];
            let h_ch = &h_diag_batch[base..base + take];
            let si_ch = &sig_ins[base..base + take];
            let so_ch = &sig_outs[base..base + take];
            handles.push(scope.spawn(move || -> Result<(), ModelError> {
                let mut d_buf = vec![0.0_f64; rot_in];
                for i in 0..take {
                    let rot = rotate_f64_to_f32(
                        w_ch[i],
                        rows,
                        cols,
                        Some(si_ch[i]),
                        rot_in,
                        Some(so_ch[i]),
                        rot_out,
                    )?;
                    s_ch[i] = init_scales_f32(&rot, rows, cols, code);
                    o_ch[i] = if rot_out > 1 {
                        Some(pack_signs(so_ch[i])?)
                    } else {
                        None
                    };
                    r_ch[i] = rot;

                    let hd = h_ch[i];
                    let mut sum_d = 0.0_f64;
                    for &v in hd {
                        if v.is_finite() && v > 0.0 {
                            sum_d += f64::from(v);
                        }
                    }
                    let mean_d = sum_d / cols as f64;
                    // Global floor guarantees stability even if an entire 128-slice has 0 active neurons.
                    let global_floor = if mean_d > 1e-12 {
                        mean_d * damp_frac.max(1e-3)
                    } else {
                        1.0
                    };
                    let mut dd = vec![0.0_f64; cols];
                    let mut slice_plans = Vec::with_capacity(n_slices);
                    for s in 0..n_slices {
                        for k in 0..rot_in {
                            let raw = hd[s * rot_in + k];
                            let v = if raw.is_finite() && raw > 0.0 {
                                f64::from(raw)
                            } else {
                                0.0
                            };
                            let dv = v + global_floor;
                            d_buf[k] = dv;
                            dd[s * rot_in + k] = dv;
                        }
                        let h_blk = walsh_diag_hessian_block(&d_buf)?;
                        let plan = compute_block16_ldlt(&h_blk, rot_in, damp_frac)?;
                        // Include any extra SPD boost from `compute_block16_ldlt` in `dd` for exact polish.
                        let extra_lam =
                            plan.damp_used * (d_buf.iter().sum::<f64>() / rot_in as f64);
                        for k in 0..rot_in {
                            dd[s * rot_in + k] += extra_lam;
                        }
                        slice_plans.push(plan);
                    }
                    p_ch[i] = slice_plans;
                    d_ch[i] = dd;
                }
                Ok(())
            }));
            base += take;
        }
        for h in handles {
            h.join().map_err(|_| {
                ModelError::UnsupportedFormat("diag-ldlq init worker panicked".into())
            })??;
        }
        Ok(())
    })?;

    // Step 2: Only `b_per_slice` (8 for rot_in=128) right-to-left batched GPU sweeps!
    let mut w_work_all = w_rot_all.clone();
    let mut streams_all: Vec<Vec<u32>> = vec![vec![0u32; r_tiles * c_tiles * w_tile]; batch_n];
    let mut decoded_q_all: Vec<Vec<u8>> = vec![vec![0u8; rows * cols]; batch_n];

    let step_tiles = batch_n * n_slices * r_tiles;
    let mut step_targets = vec![[0.0_f32; TRELLIS_TILE_VALUES]; step_tiles];
    let mut step_weights = vec![[1.0_f32; TRELLIS_TILE_STEPS]; step_tiles];
    let mut step_out = vec![0u32; step_tiles * w_tile];

    for j_loc in (0..b_per_slice).rev() {
        // Build targets & step weights across all (e, slice, tr).
        let mut rem_t = step_targets.as_mut_slice();
        let mut rem_w = step_weights.as_mut_slice();
        std::thread::scope(|scope| {
            let chunk = batch_n.div_ceil(n_threads);
            let mut base = 0usize;
            while base < batch_n {
                let take = chunk.min(batch_n - base);
                let (t_ch, t_rest) = rem_t.split_at_mut(take * n_slices * r_tiles);
                let (w_ch, w_rest) = rem_w.split_at_mut(take * n_slices * r_tiles);
                rem_t = t_rest;
                rem_w = w_rest;
                let work_ch = &w_work_all[base..base + take];
                let scale_ch = &s_init_all[base..base + take];
                let plan_ch = &plans_all[base..base + take];
                scope.spawn(move || {
                    for e in 0..take {
                        let work = &work_ch[e];
                        let s_row = &scale_ch[e];
                        let pls = &plan_ch[e];
                        for (s, plan_s) in pls.iter().enumerate().take(n_slices) {
                            let step_w = plan_s.diag_step_weights[j_loc];
                            let c_col = s * rot_in + j_loc * 16;
                            for tr in 0..r_tiles {
                                let tidx = (e * n_slices + s) * r_tiles + tr;
                                let mut max_w = 0.0_f32;
                                for lr in 0..16 {
                                    let r = tr * 16 + lr;
                                    let sr = s_row[r];
                                    let inv = 1.0_f32 / (sr * unit);
                                    let sr2 = sr * sr;
                                    for st in 0..4 {
                                        let wv = sr2 * step_w[st];
                                        w_ch[tidx][lr * 4 + st] = wv;
                                        if wv > max_w {
                                            max_w = wv;
                                        }
                                    }
                                    let src = r * cols + c_col;
                                    for lc in 0..16 {
                                        let t = work[src + lc] * inv + centre;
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
                    }
                });
                base += take;
            }
        });

        backend.encode_tiles_batch(&step_targets, &step_weights, code, effort, &mut step_out)?;

        // Decode + local within-128-slice LDLQ error feedback into `b_loc < j_loc` in parallel!
        let step_out_ref = step_out.as_slice();
        std::thread::scope(|scope| -> Result<(), ModelError> {
            let chunk = batch_n.div_ceil(n_threads);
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
                let plan_ch = &plans_all[base..base + take];
                let out_base = base * n_slices * r_tiles;
                handles.push(scope.spawn(move || -> Result<(), ModelError> {
                    let mut tile_buf = [0u8; TRELLIS_TILE_VALUES];
                    let mut err_r = [0.0_f32; 16];
                    for e in 0..take {
                        let s_row = &scale_ch[e];
                        let w_rot = &rot_ch[e];
                        let w_work = &mut wk_ch[e];
                        let st_dst = &mut st_ch[e];
                        let dq_dst = &mut dq_ch[e];
                        let pls = &plan_ch[e];
                        for s in 0..n_slices {
                            let c_tile = s * b_per_slice + j_loc;
                            let c_col = c_tile * 16;
                            let pl = &pls[s];
                            for tr in 0..r_tiles {
                                let src_t = (out_base + (e * n_slices + s) * r_tiles + tr) * w_tile;
                                let dst_t = (tr * c_tiles + c_tile) * w_tile;
                                let tw = &step_out_ref[src_t..src_t + w_tile];
                                st_dst[dst_t..dst_t + w_tile].copy_from_slice(tw);
                                decode_tile(tw, code, &mut tile_buf)?;
                                for lr in 0..16 {
                                    let r = tr * 16 + lr;
                                    let scale = s_row[r] * unit;
                                    let q_row = &tile_buf[lr * 16..lr * 16 + 16];
                                    dq_dst[r * cols + c_col..r * cols + c_col + 16]
                                        .copy_from_slice(q_row);
                                    if j_loc > 0 {
                                        let wr = &w_rot[r * cols + c_col..r * cols + c_col + 16];
                                        for lc in 0..16 {
                                            err_r[lc] =
                                                wr[lc] - (f32::from(q_row[lc]) - centre) * scale;
                                        }
                                        let row_work = &mut w_work[r * cols + s * rot_in
                                            ..r * cols + s * rot_in + j_loc * 16];
                                        for b_loc in 0..j_loc {
                                            let lb = lb_slice(pl, j_loc, b_loc);
                                            let dst_b = &mut row_work[b_loc * 16..(b_loc + 1) * 16];
                                            for k in 0..16 {
                                                let ek = err_r[k];
                                                let lb_row = &lb[k * 16..(k + 1) * 16];
                                                for c in 0..16 {
                                                    dst_b[c] = ek.mul_add(lb_row[c], dst_b[c]);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                }));
                base += take;
            }
            for h in handles {
                h.join().map_err(|_| {
                    ModelError::UnsupportedFormat("diag-ldlq feedback worker panicked".into())
                })??;
            }
            Ok(())
        })?;
    }

    // Step 3: Exact `O(cols log rot_in)` FWHT Hessian-weighted LS row-scale polish!
    let mut results: Vec<Option<EncodedPackedMatrix>> = vec![None; batch_n];
    std::thread::scope(|scope| -> Result<(), ModelError> {
        let chunk = batch_n.div_ceil(n_threads);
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
            let dd_ch = &d_damped_all[base..base + take];
            handles.push(scope.spawn(move || -> Result<(), ModelError> {
                let min_s = f16_to_f32(FITQ_MIN_SCALE_F16);
                let mut hq_buf = vec![0.0_f64; rot_in];
                for e in 0..take {
                    let w_rot = &rot_ch[e];
                    let dq = &dq_ch[e];
                    let dd = &dd_ch[e];
                    let mut s_row_f16 = vec![FITQ_MIN_SCALE_F16; rows];
                    let mut s_row_f32 = vec![min_s; rows];
                    let mut sig_pow = 0.0_f64;
                    let mut err_pow = 0.0_f64;

                    for r in 0..rows {
                        let wr = &w_rot[r * cols..(r + 1) * cols];
                        let qr = &dq[r * cols..(r + 1) * cols];
                        let mut euc_num = 0.0_f64;
                        let mut euc_den = 0.0_f64;
                        let mut h_num = 0.0_f64;
                        let mut h_den = 0.0_f64;
                        for s in 0..n_slices {
                            let off = s * rot_in;
                            for k in 0..rot_in {
                                let qv =
                                    (f64::from(qr[off + k]) - f64::from(centre)) * f64::from(unit);
                                let wf = f64::from(wr[off + k]);
                                euc_num += wf * qv;
                                euc_den += qv * qv;
                                hq_buf[k] = qv;
                            }
                            // H_s q = W_R (d_s * (W_R q))
                            fwht_f64_in_place(&mut hq_buf, rot_in)?;
                            for k in 0..rot_in {
                                hq_buf[k] *= dd[off + k];
                            }
                            fwht_f64_in_place(&mut hq_buf, rot_in)?;
                            for k in 0..rot_in {
                                let qv =
                                    (f64::from(qr[off + k]) - f64::from(centre)) * f64::from(unit);
                                h_num += f64::from(wr[off + k]) * hq_buf[k];
                                h_den += qv * hq_buf[k];
                            }
                        }
                        let euc_s = if euc_den > 0.0 && euc_num > 0.0 {
                            euc_num / euc_den
                        } else {
                            f64::from(min_s)
                        };
                        let (best_num, best_den) =
                            if h_num.is_finite() && h_den.is_finite() && h_den > 0.0 && h_num > 0.0
                            {
                                let hs = h_num / h_den;
                                if hs > 0.5 * euc_s && hs < 2.0 * euc_s {
                                    (h_num, h_den)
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
                            ((best_num / best_den) as f32).clamp(min_s, f32::MAX / 2.0)
                        } else {
                            min_s
                        };
                        s_row_f32[r] = s_f32;
                        let sr = f64::from(s_f32);
                        for c in 0..cols {
                            let wf = f64::from(wr[c]);
                            let qv = (f64::from(qr[c]) - f64::from(centre)) * f64::from(unit);
                            let d = wf - qv * sr;
                            sig_pow += wf * wf;
                            err_pow += d * d;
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
                ModelError::UnsupportedFormat("diag-ldlq polish worker panicked".into())
            })??;
        }
        Ok(())
    })?;

    let mut out = Vec::with_capacity(batch_n);
    for item in results {
        out.push(item.ok_or_else(|| {
            ModelError::UnsupportedFormat("diag-ldlq missing encoded matrix".into())
        })?);
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use super::*;
    use crate::fitq::encode_batch::encode_batch_packed_matrices;
    use crate::fitq::encode_matrix::CpuTrellisBackend;
    use crate::fitq::ldlq::rotate_hessian_in;
    use crate::fitq::rotation::generate_signs;

    #[test]
    fn walsh_diag_hessian_matches_dense_rotate_hessian_in_to_1e12() -> Result<(), ModelError> {
        let r = 64usize;
        let d: Vec<f64> = (0..r)
            .map(|i| if i % 4 == 0 { 10.0 + i as f64 } else { 0.05 })
            .collect();
        let mut h_dense = vec![0.0_f64; r * r];
        for i in 0..r {
            h_dense[i * r + i] = d[i];
        }
        let (sig, _) = generate_signs(r, 42, "walsh_test")?;
        let h_ref = rotate_hessian_in(&h_dense, r, r, &sig)?;
        let h_fast = walsh_diag_hessian_block(&d)?;
        let max_diff = h_ref
            .iter()
            .zip(h_fast.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-12, "walsh identity max_diff={max_diff}");
        Ok(())
    }

    #[test]
    fn diag_ldlq_strictly_reduces_weighted_mse_on_sparse_relu2_hessian() -> Result<(), ModelError> {
        let rows = 32usize;
        let cols = 128usize;
        let mut w = vec![0.0_f32; rows * cols];
        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        for v in &mut w {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            *v = (((state >> 40) as f32) / 16_777_216.0 - 0.5) * 0.2;
        }
        // Sparse ReLU^2-like activation energy: 20% hot neurons carry >95% energy.
        let mut h_diag = vec![0.01_f32; cols];
        for j in (0..cols).step_by(5) {
            h_diag[j] = 25.0;
        }
        let (sin, _) = generate_signs(cols, 2026, "diag_in")?;
        let (sout, _) = generate_signs(rows, 2026, "diag_out")?;
        let backend = CpuTrellisBackend { max_threads: 4 };

        let base_v = encode_batch_packed_matrices(
            &[w.as_slice()],
            rows,
            cols,
            TrellisCode::T2,
            128,
            32,
            &[sin.as_slice()],
            &[sout.as_slice()],
            FitqEffort::Fast,
            &backend,
        )?;
        let ldlq_v = encode_batch_packed_diag_ldlq(
            &[w.as_slice()],
            &[h_diag.as_slice()],
            rows,
            cols,
            TrellisCode::T2,
            128,
            32,
            &[sin.as_slice()],
            &[sout.as_slice()],
            0.01,
            FitqEffort::Fast,
            &backend,
        )?;

        let eval_wmse = |enc: &EncodedPackedMatrix| -> Result<f64, ModelError> {
            let mut w_rot_hat = vec![0.0_f32; rows * cols];
            let mut tile_q = [0u8; TRELLIS_TILE_VALUES];
            let c_tiles = cols / 16;
            let wt = TrellisCode::T2.tile_words();
            let centre = TrellisCode::T2.centre();
            for tr in 0..rows / 16 {
                for tc in 0..c_tiles {
                    let off = (tr * c_tiles + tc) * wt;
                    decode_tile(&enc.streams[off..off + wt], TrellisCode::T2, &mut tile_q)?;
                    for lr in 0..16 {
                        let r = tr * 16 + lr;
                        let s = enc.s_row_f32[r] * enc.unit;
                        for lc in 0..16 {
                            w_rot_hat[r * cols + tc * 16 + lc] =
                                (f32::from(tile_q[lr * 16 + lc]) - centre) * s;
                        }
                    }
                }
            }
            let w_hat = crate::fitq::rotation::unrotate_f64_to_f32(
                &w_rot_hat,
                rows,
                cols,
                Some(&sin),
                128,
                Some(&sout),
                32,
            )?;
            let mut acc = 0.0_f64;
            for r in 0..rows {
                for c in 0..cols {
                    let d = f64::from(w[r * cols + c]) - f64::from(w_hat[r * cols + c]);
                    acc += d * d * f64::from(h_diag[c]);
                }
            }
            Ok(acc)
        };
        let m_base = eval_wmse(&base_v[0])?;
        let m_ldlq = eval_wmse(&ldlq_v[0])?;
        eprintln!(
            "diag_ldlq sparse ReLU^2 wmse: base={m_base:.4} -> ldlq={m_ldlq:.4} ({:.1}% drop)",
            100.0 * (1.0 - m_ldlq / m_base)
        );
        assert!(
            m_ldlq < m_base * 0.90,
            "expected >=10% weighted MSE drop on sparse ReLU^2 Hessian: base={m_base:.4} ldlq={m_ldlq:.4}"
        );
        Ok(())
    }
}
