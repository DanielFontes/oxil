//! Worker kernels and tensor-packing helpers for `< 26.0 GiB` Mistral 5 Ultra pack conversion.

use std::collections::BTreeMap;
use std::error::Error;
use std::path::Path;

use crate::fitq::{
    Block16LdlqPlan, FitqEffort, FitqTileBackend, TrellisCode, encode_batch_packed_diag_ldlq,
    encode_batch_packed_ldlq, encode_batch_packed_matrices, generate_signs,
};
use crate::mistral5::Mistral5ShardSet;

use super::m5_q3::{quantize_bf16_auto_fp8, quantize_bf16_qscale_to_fp8};
use super::shard_io::{OutTensor, decode_mxfp4_batch, flush_shard, m5_dtype_str, pack_oqh_tensors};

pub(super) const MAX_SHARD_BYTES: usize = 12 * 1024 * 1024 * 1024;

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

/// MSE-clipped least-squares 4-bit affine quantization (`gs = 64`) of a BF16 `[rows, cols]` matrix.
/// Matches `oxil_mistral5_affine_linear` (`format = 4`) & `tok_embeddings` (`bits = 4`) bit-for-bit:
/// `weight` is `[rows, cols/2] U8` (low nibble = even col, high nibble = odd col),
/// `scales` & `biases` are `[rows, cols/64] BF16`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names
)]
pub(crate) fn quantize_bf16_to_q4_gs64(
    w_bf16: &[u8],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    const ALPHAS: [f32; 5] = [1.0, 0.96, 0.92, 0.88, 0.84];
    let n_groups = cols / 64;
    let row_q_bytes = cols / 2;
    let mut qweight = vec![0u8; rows * row_q_bytes];
    let mut scales_bf16 = vec![0u8; rows * n_groups * 2];
    let mut biases_bf16 = vec![0u8; rows * n_groups * 2];

    let mut vals = [0.0f32; 64];
    let mut best_q = [0u8; 64];
    let mut cand_q = [0u8; 64];

    for r in 0..rows {
        let wr = &w_bf16[r * cols * 2..(r + 1) * cols * 2];
        let qr = &mut qweight[r * row_q_bytes..(r + 1) * row_q_bytes];
        let sc_row = &mut scales_bf16[r * n_groups * 2..(r + 1) * n_groups * 2];
        let bi_row = &mut biases_bf16[r * n_groups * 2..(r + 1) * n_groups * 2];

        for g in 0..n_groups {
            let base = g * 64;
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for (i, slot) in vals.iter_mut().enumerate() {
                let off = (base + i) * 2;
                let v = bf16_to_f32(u16::from_le_bytes([wr[off], wr[off + 1]]));
                *slot = v;
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }

            let (chosen_sc, chosen_bi) = if hi <= lo + 1e-12 {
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
                    let raw_sc = f32_to_bf16((c_hi - c_lo) * (1.0 / 15.0));
                    let raw_bi = f32_to_bf16(c_lo);
                    let sv = bf16_to_f32(raw_sc);
                    let bv = bf16_to_f32(raw_bi);
                    if sv <= 0.0 {
                        continue;
                    }
                    let inv_s = 1.0 / sv;
                    let mut err = 0.0f32;
                    let mut sum_q = 0.0f32;
                    let mut sum_q2 = 0.0f32;
                    let mut sum_v = 0.0f32;
                    let mut sum_qv = 0.0f32;
                    for i in 0..64 {
                        let q = ((vals[i] - bv) * inv_s).round().clamp(0.0, 15.0) as u8;
                        cand_q[i] = q;
                        let qf = f32::from(q);
                        let d = vals[i] - qf.mul_add(sv, bv);
                        err = d.mul_add(d, err);
                        sum_q += qf;
                        sum_q2 = qf.mul_add(qf, sum_q2);
                        sum_v += vals[i];
                        sum_qv = qf.mul_add(vals[i], sum_qv);
                    }
                    if err < best_err {
                        best_err = err;
                        b_sc = raw_sc;
                        b_bi = raw_bi;
                        best_q = cand_q;
                    }
                    let denom = 64.0f32.mul_add(sum_q2, -(sum_q * sum_q));
                    if denom > 1e-9 {
                        let fit_s = 64.0f32.mul_add(sum_qv, -(sum_q * sum_v)) / denom;
                        let fit_b = (sum_v - fit_s * sum_q) * (1.0 / 64.0);
                        let fsc = f32_to_bf16(fit_s.max(0.0));
                        let fbi = f32_to_bf16(fit_b);
                        let lss = bf16_to_f32(fsc);
                        let lsb = bf16_to_f32(fbi);
                        if lss > 0.0 {
                            let inv_ls = 1.0 / lss;
                            let mut err2 = 0.0f32;
                            for i in 0..64 {
                                let q = ((vals[i] - lsb) * inv_ls).round().clamp(0.0, 15.0) as u8;
                                cand_q[i] = q;
                                let d = vals[i] - f32::from(q).mul_add(lss, lsb);
                                err2 = d.mul_add(d, err2);
                            }
                            if err2 < best_err {
                                best_err = err2;
                                b_sc = fsc;
                                b_bi = fbi;
                                best_q = cand_q;
                            }
                        }
                    }
                }
                (b_sc, b_bi)
            };

            sc_row[g * 2..g * 2 + 2].copy_from_slice(&chosen_sc.to_le_bytes());
            bi_row[g * 2..g * 2 + 2].copy_from_slice(&chosen_bi.to_le_bytes());

            let dst = &mut qr[g * 32..(g + 1) * 32];
            for i in 0..32 {
                dst[i] = (best_q[i * 2] & 0x0F) | ((best_q[i * 2 + 1] & 0x0F) << 4);
            }
        }
    }
    (qweight, scales_bf16, biases_bf16)
}

pub(super) fn run_fp8_jobs(
    shards: &Mistral5ShardSet,
    jobs: &[(String, Option<String>, usize, usize)],
    n_threads: usize,
) -> Result<Vec<OutTensor>, Box<dyn Error>> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    std::thread::scope(|scope| {
        let chunk_sz = jobs.len().div_ceil(n_threads).max(1);
        let handles: Vec<_> = jobs
            .chunks(chunk_sz)
            .map(|chunk| {
                scope.spawn(move || -> Result<Vec<OutTensor>, String> {
                    let mut out = Vec::with_capacity(chunk.len() * 2);
                    for (prefix, qs_opt, rows, cols) in chunk {
                        let w_key = format!("{prefix}.weight");
                        let wb = shards.tensor_bytes(&w_key).map_err(|e| e.to_string())?;
                        let (qw, qs) = match qs_opt {
                            Some(qs_key) => {
                                let sb = shards.tensor_bytes(qs_key).map_err(|e| e.to_string())?;
                                quantize_bf16_qscale_to_fp8(wb, sb, *rows, *cols)
                            }
                            None => quantize_bf16_auto_fp8(wb, *rows, *cols),
                        };
                        out.push(OutTensor {
                            name: w_key,
                            dtype: "U8",
                            shape: vec![*rows, *cols],
                            data: qw,
                        });
                        out.push(OutTensor {
                            name: format!("{prefix}.weight_scale"),
                            dtype: "U8",
                            shape: vec![*rows, *cols / 32],
                            data: qs,
                        });
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::new();
        for h in handles {
            all.extend(h.join().map_err(|_| "fp8 worker panic")??);
        }
        Ok(all)
    })
}

pub(super) fn run_q4_jobs(
    shards: &Mistral5ShardSet,
    jobs: &[(String, usize, usize)],
    n_threads: usize,
) -> Result<Vec<OutTensor>, Box<dyn Error>> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    std::thread::scope(|scope| {
        let chunk_sz = jobs.len().div_ceil(n_threads).max(1);
        let handles: Vec<_> = jobs
            .chunks(chunk_sz)
            .map(|chunk| {
                scope.spawn(move || -> Result<Vec<OutTensor>, String> {
                    let mut out = Vec::with_capacity(chunk.len() * 3);
                    for (prefix, rows, cols) in chunk {
                        let w_key = format!("{prefix}.weight");
                        let wb = shards.tensor_bytes(&w_key).map_err(|e| e.to_string())?;
                        let (qw, qs, qb) = quantize_bf16_to_q4_gs64(wb, *rows, *cols);
                        out.push(OutTensor {
                            name: w_key,
                            dtype: "U8",
                            shape: vec![*rows, *cols / 2],
                            data: qw,
                        });
                        out.push(OutTensor {
                            name: format!("{prefix}.scales"),
                            dtype: "BF16",
                            shape: vec![*rows, *cols / 64],
                            data: qs,
                        });
                        out.push(OutTensor {
                            name: format!("{prefix}.biases"),
                            dtype: "BF16",
                            shape: vec![*rows, *cols / 64],
                            data: qb,
                        });
                    }
                    Ok(out)
                })
            })
            .collect();
        let mut all = Vec::new();
        for h in handles {
            all.extend(h.join().map_err(|_| "q4 worker panic")??);
        }
        Ok(all)
    })
}

pub(super) struct ShardWriter<'a> {
    pub(super) out_dir: &'a Path,
    pub(super) pending: Vec<OutTensor>,
    pub(super) pending_bytes: usize,
    pub(super) shard_records: Vec<(String, Vec<String>)>,
    pub(super) total_written: usize,
}

impl ShardWriter<'_> {
    pub(super) fn push(&mut self, t: OutTensor, allow_flush: bool) -> Result<(), Box<dyn Error>> {
        self.pending_bytes += t.data.len();
        self.pending.push(t);
        if allow_flush && self.pending_bytes >= MAX_SHARD_BYTES {
            self.flush()?;
        }
        Ok(())
    }

    pub(super) fn flush(&mut self) -> Result<(), Box<dyn Error>> {
        if !self.pending.is_empty() {
            self.total_written += flush_shard(
                self.out_dir,
                self.shard_records.len() + 1,
                &mut self.shard_records,
                &mut self.pending,
            )?;
            self.pending_bytes = 0;
        }
        Ok(())
    }
}

pub(super) struct ExpertLayerCtx<'a> {
    pub(super) shards: &'a Mistral5ShardSet,
    pub(super) reuse_shards: Option<&'a Mistral5ShardSet>,
    pub(super) d_lat: usize,
    pub(super) d_int: usize,
    pub(super) rot_in_w1: usize,
    pub(super) rot_in_w2: usize,
    pub(super) num_experts: usize,
    pub(super) tiles_per_mat: usize,
    pub(super) n_threads: usize,
    pub(super) effort: FitqEffort,
    pub(super) backend: &'a dyn FitqTileBackend,
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn reuse_expert_side(
    rs: &Mistral5ShardSet,
    prefix_root: &str,
    side: &str,
    code: TrellisCode,
    num_experts: usize,
    tiles_per_mat: usize,
    oqh_tensors: &mut BTreeMap<String, TrellisCode>,
    writer: &mut ShardWriter<'_>,
    ctr: &mut EncodeCounters,
    allow_flush: bool,
) -> Result<f64, Box<dyn Error>> {
    let default_sqnr = if side == "w1" { 9.40 } else { 10.87 };
    for ei in 0..num_experts {
        let p = format!("{prefix_root}.experts.{ei}.{side}");
        for suffix in ["tq_words", "tq_rscale", "tq_isign", "tq_osign"] {
            let k = format!("{p}.{suffix}");
            let loc = rs.require(&k)?;
            writer.push(
                OutTensor {
                    name: k.clone(),
                    dtype: m5_dtype_str(loc.dtype),
                    shape: loc.shape.clone(),
                    data: rs.tensor_bytes(&k)?.to_vec(),
                },
                allow_flush,
            )?;
        }
        ctr.actual_bpw_sum += f64::from(code.bits_per_weight());
        ctr.sqnr_sum += default_sqnr;
        ctr.done_mats += 1;
        ctr.done_tiles += tiles_per_mat;
        oqh_tensors.insert(p, code);
    }
    Ok(default_sqnr)
}

pub(super) struct EncodeCounters {
    pub(super) done_mats: usize,
    pub(super) done_tiles: usize,
    pub(super) sqnr_sum: f64,
    pub(super) actual_bpw_sum: f64,
}

#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
pub(super) fn encode_m5_expert_layer(
    ctx: &ExpertLayerCtx<'_>,
    prefix_root: &str,
    c1: TrellisCode,
    c2: TrellisCode,
    ldlq_plan: Option<&Block16LdlqPlan>,
    w2_diag: Option<&[f32]>,
    ldlq_damp: f64,
    reuse_w1: bool,
    reuse_w2: bool,
    oqh_tensors: &mut BTreeMap<String, TrellisCode>,
    writer: &mut ShardWriter<'_>,
    ctr: &mut EncodeCounters,
    allow_flush: bool,
) -> Result<(f64, f64), Box<dyn Error>> {
    let expected_w1_bytes = ctx.tiles_per_mat * c1.tile_words() * 4;
    let can_reuse_w1 = reuse_w1
        && ctx.reuse_shards.is_some_and(|rs| {
            rs.get(&format!("{prefix_root}.experts.0.w1.tq_words"))
                .is_some_and(|loc| loc.byte_len == expected_w1_bytes)
        });
    let w1_sqnr_avg = if can_reuse_w1 && let Some(rs) = ctx.reuse_shards {
        reuse_expert_side(
            rs,
            prefix_root,
            "w1",
            c1,
            ctx.num_experts,
            ctx.tiles_per_mat,
            oqh_tensors,
            writer,
            ctr,
            allow_flush,
        )?
    } else {
        let (sin_w1_f, sin_w1_w) =
            generate_signs(ctx.d_lat, 2026, &format!("{prefix_root}.w1.shared.in"))?;
        let mut w1_sqnr = 0.0_f64;
        let w1_batch = if matches!(ctx.effort, FitqEffort::High) {
            16usize
        } else if ldlq_plan.is_some() {
            64usize
        } else {
            32usize
        };
        let mut e = 0usize;
        while e < ctx.num_experts {
            let end = (e + w1_batch).min(ctx.num_experts);
            let cnt = end - e;
            let prefixes: Vec<String> = (e..end)
                .map(|ei| format!("{prefix_root}.experts.{ei}.w1"))
                .collect();
            let weights =
                decode_mxfp4_batch(ctx.shards, &prefixes, ctx.d_int, ctx.d_lat, ctx.n_threads)?;
            let souts: Vec<Vec<u8>> = prefixes
                .iter()
                .map(|p| generate_signs(ctx.d_int, 2026, &format!("{p}.out")).map(|(f, _)| f))
                .collect::<Result<_, _>>()?;
            let w_refs: Vec<&[f32]> = weights.iter().map(Vec::as_slice).collect();
            let so_refs: Vec<&[u8]> = souts.iter().map(Vec::as_slice).collect();
            let encs = if let Some(plan) = ldlq_plan {
                encode_batch_packed_ldlq(
                    &w_refs,
                    ctx.d_int,
                    ctx.d_lat,
                    c1,
                    ctx.rot_in_w1,
                    128,
                    &sin_w1_f,
                    &so_refs,
                    plan,
                    ctx.effort,
                    ctx.backend,
                    true,
                )?
            } else {
                let in_refs = vec![sin_w1_f.as_slice(); cnt];
                encode_batch_packed_matrices(
                    &w_refs,
                    ctx.d_int,
                    ctx.d_lat,
                    c1,
                    ctx.rot_in_w1,
                    128,
                    &in_refs,
                    &so_refs,
                    ctx.effort,
                    ctx.backend,
                )?
            };
            for (p, enc) in prefixes.iter().zip(encs.iter()) {
                let arr =
                    pack_oqh_tensors(p, c1, ctx.d_int, ctx.d_lat, ctx.rot_in_w1, &sin_w1_w, enc)?;
                ctr.sqnr_sum += enc.sqnr_db;
                ctr.actual_bpw_sum += f64::from(c1.bits_per_weight());
                w1_sqnr += enc.sqnr_db;
                ctr.done_mats += 1;
                ctr.done_tiles += ctx.tiles_per_mat;
                oqh_tensors.insert(p.clone(), c1);
                for t in arr {
                    writer.push(t, allow_flush)?;
                }
            }
            e = end;
        }
        w1_sqnr / ctx.num_experts as f64
    };

    let expected_w2_bytes = ctx.tiles_per_mat * c2.tile_words() * 4;
    let can_reuse_w2 = reuse_w2
        && ctx.reuse_shards.is_some_and(|rs| {
            rs.get(&format!("{prefix_root}.experts.0.w2.tq_words"))
                .is_some_and(|loc| loc.byte_len == expected_w2_bytes)
        });
    let w2_sqnr_avg = if can_reuse_w2 && let Some(rs) = ctx.reuse_shards {
        reuse_expert_side(
            rs,
            prefix_root,
            "w2",
            c2,
            ctx.num_experts,
            ctx.tiles_per_mat,
            oqh_tensors,
            writer,
            ctr,
            allow_flush,
        )?
    } else {
        let mut w2_sqnr = 0.0_f64;
        let mut e2 = 0usize;
        while e2 < ctx.num_experts {
            let end = (e2 + 32).min(ctx.num_experts);
            let prefixes: Vec<String> = (e2..end)
                .map(|ei| format!("{prefix_root}.experts.{ei}.w2"))
                .collect();
            let weights =
                decode_mxfp4_batch(ctx.shards, &prefixes, ctx.d_lat, ctx.d_int, ctx.n_threads)?;
            let sins: Vec<(Vec<u8>, Vec<u32>)> = prefixes
                .iter()
                .map(|p| generate_signs(ctx.d_int, 2026, &format!("{p}.in")))
                .collect::<Result<_, _>>()?;
            let souts: Vec<Vec<u8>> = prefixes
                .iter()
                .map(|p| generate_signs(ctx.d_lat, 2026, &format!("{p}.out")).map(|(f, _)| f))
                .collect::<Result<_, _>>()?;
            let w_refs: Vec<&[f32]> = weights.iter().map(Vec::as_slice).collect();
            let in_sign_refs: Vec<&[u8]> = sins.iter().map(|(f, _)| f.as_slice()).collect();
            let out_sign_refs: Vec<&[u8]> = souts.iter().map(Vec::as_slice).collect();
            let encs = if let Some(wd) = w2_diag {
                let hd_refs: Vec<&[f32]> = (e2..end)
                    .map(|ei| &wd[ei * ctx.d_int..(ei + 1) * ctx.d_int])
                    .collect();
                encode_batch_packed_diag_ldlq(
                    &w_refs,
                    &hd_refs,
                    ctx.d_lat,
                    ctx.d_int,
                    c2,
                    ctx.rot_in_w2,
                    128,
                    &in_sign_refs,
                    &out_sign_refs,
                    ldlq_damp,
                    ctx.effort,
                    ctx.backend,
                )?
            } else {
                encode_batch_packed_matrices(
                    &w_refs,
                    ctx.d_lat,
                    ctx.d_int,
                    c2,
                    ctx.rot_in_w2,
                    128,
                    &in_sign_refs,
                    &out_sign_refs,
                    ctx.effort,
                    ctx.backend,
                )?
            };
            for ((p, enc), (_, iw)) in prefixes.iter().zip(encs.iter()).zip(sins.iter()) {
                let arr = pack_oqh_tensors(p, c2, ctx.d_lat, ctx.d_int, ctx.rot_in_w2, iw, enc)?;
                ctr.sqnr_sum += enc.sqnr_db;
                ctr.actual_bpw_sum += f64::from(c2.bits_per_weight());
                w2_sqnr += enc.sqnr_db;
                ctr.done_mats += 1;
                ctr.done_tiles += ctx.tiles_per_mat;
                oqh_tensors.insert(p.clone(), c2);
                for t in arr {
                    writer.push(t, allow_flush)?;
                }
            }
            e2 = end;
        }
        w2_sqnr / ctx.num_experts as f64
    };
    Ok((w1_sqnr_avg, w2_sqnr_avg))
}
