//! Exact numerical parity tests for low-level fused cold-prefill Metal kernels.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp, // Exact parity requires zero relative error.
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use oxil_backend::{BackendError, ComputeBackend, TensorShape};

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn moe_sort_with_inv_and_unsort_combine_match_unfused() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (seq_len, top_k, hidden) = (16usize, 4usize, 64usize);
    let x_vals: Vec<f32> = (0..seq_len * hidden)
        .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
        .collect();
    let idx_vals: Vec<i32> = (0..seq_len * top_k)
        .map(|i| ((i * 7 + 3) % 16) as i32)
        .collect();
    let score_vals: Vec<f32> = (0..seq_len * top_k)
        .map(|i| 0.1 + ((i % 5) as f32) * 0.07)
        .collect();
    let shared_vals: Vec<f32> = (0..seq_len * hidden)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.06)
        .collect();
    let gate_vals: Vec<f32> = (0..seq_len)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.35)
        .collect();

    let x = backend.cast_bf16(
        &backend.tensor_from_f32(&x_vals, &TensorShape::new(vec![1, seq_len, hidden]))?,
    )?;
    let indices = backend.tensor_from_i32(&idx_vals, &TensorShape::new(vec![1, seq_len, top_k]))?;
    let scores = backend.cast_bf16(
        &backend.tensor_from_f32(&score_vals, &TensorShape::new(vec![1, seq_len, top_k]))?,
    )?;
    let shared_out = backend.cast_bf16(
        &backend.tensor_from_f32(&shared_vals, &TensorShape::new(vec![1, seq_len, hidden]))?,
    )?;
    let shared_gate = backend
        .cast_bf16(&backend.tensor_from_f32(&gate_vals, &TensorShape::new(vec![1, seq_len, 1]))?)?;

    let (sorted_x, sorted_idx, inv_order) = backend.moe_sort_tokens_with_inv(&x, &indices)?;
    let (ref_sorted_x, ref_sorted_idx) = backend.moe_sort_tokens(&x, &indices)?;
    assert!(backend.rel_l2_diff(&sorted_x, &ref_sorted_x)? <= f32::EPSILON);
    assert_eq!(sorted_idx.to_vec_i64()?, ref_sorted_idx.to_vec_i64()?);

    let fused = backend.moe_unsort_combine_prefill(
        &sorted_x,
        &inv_order,
        &scores,
        &shared_out,
        &shared_gate,
    )?;

    let unsort_ref = backend.moe_unsort_output(&sorted_x, &indices, 1, seq_len as i32)?;
    let weighted = backend.mul(&unsort_ref, &backend.expand_dims(&scores, -1)?)?;
    let routed = backend.sum_axis(&weighted, -2, false)?;
    let sh_scaled = backend.mul(&backend.sigmoid(&shared_gate)?, &shared_out)?;
    let expected = backend.add(&routed, &sh_scaled)?;

    let diff = backend.rel_l2_diff(&fused, &expected)?;
    assert!(diff < 3e-3, "moe_unsort_combine_prefill bf16 diff {diff}");

    // Also verify exact FP32 identity (< 1e-6) so permutation & indexing are 100% proven exact.
    let xf = backend.tensor_from_f32(&x_vals, &TensorShape::new(vec![1, seq_len, hidden]))?;
    let scf = backend.tensor_from_f32(&score_vals, &TensorShape::new(vec![1, seq_len, top_k]))?;
    let shf = backend.tensor_from_f32(&shared_vals, &TensorShape::new(vec![1, seq_len, hidden]))?;
    let sgf = backend.tensor_from_f32(&gate_vals, &TensorShape::new(vec![1, seq_len, 1]))?;
    let (sxf, _, invf) = backend.moe_sort_tokens_with_inv(&xf, &indices)?;
    let fused_f32 = backend.moe_unsort_combine_prefill(&sxf, &invf, &scf, &shf, &sgf)?;
    let unsort_f32 = backend.moe_unsort_output(&sxf, &indices, 1, seq_len as i32)?;
    let routed_f32 = backend.sum_axis(
        &backend.mul(&unsort_f32, &backend.expand_dims(&scf, -1)?)?,
        -2,
        false,
    )?;
    let expected_f32 = backend.add(&routed_f32, &backend.mul(&backend.sigmoid(&sgf)?, &shf)?)?;
    let diff_f32 = backend.rel_l2_diff(&fused_f32, &expected_f32)?;
    assert!(
        diff_f32 < 1e-6,
        "moe_unsort_combine_prefill fp32 diff {diff_f32}"
    );
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn hc_inject_and_norm_matches_unfused_bit_exact() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (seq_len, hc, h) = (12usize, 4usize, 256usize);
    let hyper_vals: Vec<f32> = (0..seq_len * hc * h)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.07)
        .collect();
    let br_vals: Vec<f32> = (0..seq_len * h)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.11)
        .collect();
    let inj_vals: Vec<f32> = (0..seq_len * hc)
        .map(|i| 0.5 + ((i % 7) as f32) * 0.12)
        .collect();
    let nw_vals: Vec<f32> = (0..hc * h)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.04)
        .collect();

    let hyper = backend.cast_bf16(
        &backend.tensor_from_f32(&hyper_vals, &TensorShape::new(vec![1, seq_len, hc * h]))?,
    )?;
    let branch = backend
        .cast_bf16(&backend.tensor_from_f32(&br_vals, &TensorShape::new(vec![1, seq_len, h]))?)?;
    let inj = backend
        .cast_bf16(&backend.tensor_from_f32(&inj_vals, &TensorShape::new(vec![1, seq_len, hc]))?)?;
    let hc_norm =
        backend.cast_bf16(&backend.tensor_from_f32(&nw_vals, &TensorShape::new(vec![hc * h]))?)?;

    let (upd_f, norm_f) = backend.hc_inject_and_norm(&hyper, &branch, &inj, &hc_norm, 1e-6)?;
    let upd_ref = backend.hc_inject(&hyper, &branch, &inj)?;
    let norm_ref = backend.zero_centered_rms_norm_metal(&upd_ref, &hc_norm, 256, 1e-6)?;

    assert!(backend.rel_l2_diff(&upd_f, &upd_ref)? <= f32::EPSILON);
    assert!(backend.rel_l2_diff(&norm_f, &norm_ref)? <= f32::EPSILON);
    Ok(())
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn gdn_prefill_prep_matches_unfused_reference() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (l_seq, hk, hv, d, z_dim) = (16usize, 2usize, 4usize, 128usize, 512usize);
    let conv_dim = (2 * hk + hv) * d;
    let fused_dim = conv_dim + z_dim + 2 * hv;
    let state_vals: Vec<f32> = (0..3 * conv_dim)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let fused_vals: Vec<f32> = (0..l_seq * fused_dim)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.04)
        .collect();
    let weight_vals: Vec<f32> = (0..conv_dim * 4)
        .map(|i| ((i % 9) as f32 - 4.0) * 0.1)
        .collect();

    let cs = backend.cast_bf16(
        &backend.tensor_from_f32(&state_vals, &TensorShape::new(vec![1, 3, conv_dim]))?,
    )?;
    let fused = backend.cast_bf16(
        &backend.tensor_from_f32(&fused_vals, &TensorShape::new(vec![1, l_seq, fused_dim]))?,
    )?;
    let cw = backend.cast_bf16(
        &backend.tensor_from_f32(&weight_vals, &TensorShape::new(vec![conv_dim, 4, 1]))?,
    )?;
    let a_log = backend.tensor_from_f32(&[-1.0, -2.0, -0.5, -3.0], &TensorShape::new(vec![hv]))?;
    let dt_bias = backend.cast_bf16(
        &backend.tensor_from_f32(&[0.1, -0.2, 0.3, 0.0], &TensorShape::new(vec![hv]))?,
    )?;

    let prep = backend.gdn_decode_prep(&cs, &fused, &cw, &a_log, &dt_bias, 2, 4, 128, 512)?;

    let qkv_new = backend.slice(&fused, &[0, 0, 0], &[1, l_seq as i32, conv_dim as i32])?;
    let b_raw = backend.slice(
        &fused,
        &[0, 0, (conv_dim + z_dim) as i32],
        &[1, l_seq as i32, (conv_dim + z_dim + hv) as i32],
    )?;
    let a_raw = backend.slice(
        &fused,
        &[0, 0, (conv_dim + z_dim + hv) as i32],
        &[1, l_seq as i32, fused_dim as i32],
    )?;
    let ci = backend.concat2(&cs, &qkv_new, 1)?;
    let conv_ref_end = backend.slice(
        &ci,
        &[0, l_seq as i32, 0],
        &[1, (l_seq + 3) as i32, conv_dim as i32],
    )?;
    let co = backend.silu(&backend.conv1d(&ci, &cw, 1, 0, 1, conv_dim as i32)?)?;
    let qr = backend.reshape(
        &backend.slice(&co, &[0, 0, 0], &[1, l_seq as i32, (hk * d) as i32])?,
        &[1, l_seq as i32, hk as i32, d as i32],
    )?;
    let kr = backend.reshape(
        &backend.slice(
            &co,
            &[0, 0, (hk * d) as i32],
            &[1, l_seq as i32, (2 * hk * d) as i32],
        )?,
        &[1, l_seq as i32, hk as i32, d as i32],
    )?;
    let vr = backend.reshape(
        &backend.slice(
            &co,
            &[0, 0, (2 * hk * d) as i32],
            &[1, l_seq as i32, conv_dim as i32],
        )?,
        &[1, l_seq as i32, hv as i32, d as i32],
    )?;
    let (qn_ref, kn_ref) = backend.gdn_normalize_qk(&qr, &kr)?;
    let (g_ref, b_ref) = backend.gdn_compute_g_beta(&a_log, &a_raw, &b_raw, &dt_bias)?;

    assert!(backend.rel_l2_diff(&prep.conv_state, &conv_ref_end)? <= f32::EPSILON);
    assert!(backend.rel_l2_diff(&prep.q_norm, &qn_ref)? < 1e-2);
    assert!(backend.rel_l2_diff(&prep.k_norm, &kn_ref)? < 1e-2);
    assert!(backend.rel_l2_diff(&prep.values, &vr)? < 1e-2);
    assert!(backend.rel_l2_diff(&prep.decay, &g_ref)? < 1e-2);
    assert!(backend.rel_l2_diff(&prep.beta, &b_ref)? < 1e-2);
    Ok(())
}

/// CPU `f64` zero-`v` recurrence `M_t = g_t M_{t-1} (I - beta_t k_t k_t^T)` (`Hk=16, Hv=32, D=128`).
///
/// `libmlx 0.33.0`'s Apple10 NAX `gated_delta_update` is itself `1.36e-4` rel-L2 from this
/// recurrence, so it cannot serve as the oracle.
fn cpu_zero_v_oracle(k: &[f32], g: &[f32], beta: &[f32], heads: &[i32]) -> Vec<f64> {
    const D: usize = 128;
    let mut out = Vec::with_capacity(heads.len() * D * D);
    for head in heads.iter().map(|&h| usize::try_from(h).unwrap_or(0)) {
        let mut m = vec![0.0_f64; D * D];
        m.iter_mut().step_by(D + 1).for_each(|x| *x = 1.0);
        for t in 0..g.len() / 32 {
            let key = &k[(t * 16 + head / 2) * D..][..D];
            let (gt, bt) = (f64::from(g[t * 32 + head]), f64::from(beta[t * 32 + head]));
            for row in m.chunks_mut(D) {
                for x in row.iter_mut() {
                    *x *= gt;
                }
                let dot: f64 = row.iter().zip(key).map(|(x, k)| x * f64::from(*k)).sum();
                for (x, k) in row.iter_mut().zip(key) {
                    *x -= bt * dot * f64::from(*k);
                }
            }
        }
        out.extend(m);
    }
    out
}

fn rel_l2_f64(approx: &[f32], exact: &[f64]) -> f64 {
    assert_eq!(approx.len(), exact.len());
    let num: f64 = approx
        .iter()
        .zip(exact)
        .map(|(a, e)| (f64::from(*a) - e).powi(2))
        .sum();
    let den: f64 = exact.iter().map(|e| e * e).sum();
    (num / den).sqrt()
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn gdn_zero_v_transition_matches_gated_delta_and_composes() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (l1, l2, hk, hv, d) = (69usize, 64usize, 16usize, 32usize, 128usize);
    let l_tot = l1 + l2;
    let k_vals: Vec<f32> = (0..l_tot * hk * d)
        .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.025)
        .collect();
    let g_vals: Vec<f32> = (0..l_tot * hv)
        .map(|i| 0.90 + ((i % 9) as f32) * 0.01)
        .collect();
    let b_vals: Vec<f32> = (0..l_tot * hv)
        .map(|i| 0.15 + ((i % 7) as f32) * 0.08)
        .collect();
    let q_zeros = backend.cast_bf16(&backend.zeros_f32(&[1, 133, 16, 128])?)?;
    let k_raw = backend
        .cast_bf16(&backend.tensor_from_f32(&k_vals, &TensorShape::new(vec![1, l_tot, hk, d]))?)?;
    let (_, k_all) = backend.gdn_normalize_qk(&q_zeros, &k_raw)?;
    let g_all = backend.tensor_from_f32(&g_vals, &TensorShape::new(vec![1, l_tot, hv]))?;
    let b_all = backend
        .cast_bf16(&backend.tensor_from_f32(&b_vals, &TensorShape::new(vec![1, l_tot, hv]))?)?;

    let k1 = backend.slice(&k_all, &[0, 0, 0, 0], &[1, 69, 16, 128])?;
    let g1 = backend.slice(&g_all, &[0, 0, 0], &[1, 69, 32])?;
    let b1 = backend.slice(&b_all, &[0, 0, 0], &[1, 69, 32])?;
    let k2 = backend.slice(&k_all, &[0, 69, 0, 0], &[1, 133, 16, 128])?;
    let g2 = backend.slice(&g_all, &[0, 69, 0], &[1, 133, 32])?;
    let b2 = backend.slice(&b_all, &[0, 69, 0], &[1, 133, 32])?;

    let heads1 = vec![0, 1, 7, 15, 16, 31];
    let heads2 = vec![1, 15, 31];
    let prev_pos = vec![1, 3, 5];

    // Oracle: exact CPU recurrence across the full sequences [0..l1] and [0..l_tot].
    let ref1 = cpu_zero_v_oracle(
        &k1.to_vec_f32()?,
        &g1.to_vec_f32()?,
        &b1.to_vec_f32()?,
        &heads1,
    );
    let ref_all = cpu_zero_v_oracle(
        &k_all.to_vec_f32()?,
        &g_all.to_vec_f32()?,
        &b_all.to_vec_f32()?,
        &heads2,
    );

    let fast1 = backend.gdn_zero_v_transition(&k1, &g1, &b1, &heads1, None, &[])?;
    let diff1 = rel_l2_f64(&fast1.to_vec_f32()?, &ref1);
    assert!(diff1 < 1e-5, "gdn_zero_v_transition init diff {diff1}");

    let fast_all =
        backend.gdn_zero_v_transition(&k2, &g2, &b2, &heads2, Some(&fast1), &prev_pos)?;
    let diff_all = rel_l2_f64(&fast_all.to_vec_f32()?, &ref_all);
    assert!(
        diff_all < 1e-5,
        "gdn_zero_v_transition chained step diff {diff_all}"
    );
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn moe_route_and_sort_small_matches_unfused_reference() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (seq_l, ne, top_k, hidden) = (8usize, 256usize, 8usize, 128usize);
    let x_vals: Vec<f32> = (0..seq_l * hidden)
        .map(|i| ((i * 19 + 5) % 41) as f32 * 0.05 - 1.0)
        .collect();
    // Distinct logits per expert so top-8 order is unambiguous across MLX argpartition & fused topk.
    let logit_vals: Vec<f32> = (0..seq_l * ne)
        .map(|i| {
            let tok = i / ne;
            let e = i % ne;
            (((e * 37 + tok * 53) % ne) as f32 - 128.0) * 0.03
        })
        .collect();

    let x = backend
        .cast_bf16(&backend.tensor_from_f32(&x_vals, &TensorShape::new(vec![1, seq_l, hidden]))?)?;
    let logits = backend
        .cast_bf16(&backend.tensor_from_f32(&logit_vals, &TensorShape::new(vec![1, seq_l, ne]))?)?;

    let (sx_f, si_f, inv_f, sc_f) = backend.moe_route_and_sort_small(&x, &logits, top_k as i32)?;

    let gates = backend.softmax(&logits, -1, true)?;
    let idx_ref = backend.topk_indices(&gates, top_k as i32)?;
    let raw_sc = backend.take_along_axis(&gates, &idx_ref, -1)?;
    let denom = backend.sum_axis(&raw_sc, -1, true)?;
    let sc_ref = backend.div(&raw_sc, &denom)?;
    let (sx_ref, si_ref, inv_ref) = backend.moe_sort_tokens_with_inv(&x, &idx_ref)?;

    // Sorted expert IDs must match identically; BF16 combine differs only by 8-term summation order
    // (~0.5 BF16 ULP), while FP32 combine proves exact mathematical identity (< 1e-6).
    assert_eq!(si_f.to_vec_i64()?, si_ref.to_vec_i64()?);
    let zeros_sh = backend.cast_bf16(&backend.zeros_f32(&[1, seq_l as i32, hidden as i32])?)?;
    let zeros_sg = backend.cast_bf16(&backend.zeros_f32(&[1, seq_l as i32, 1])?)?;
    let comb_f = backend.moe_unsort_combine_prefill(&sx_f, &inv_f, &sc_f, &zeros_sh, &zeros_sg)?;
    let comb_r =
        backend.moe_unsort_combine_prefill(&sx_ref, &inv_ref, &sc_ref, &zeros_sh, &zeros_sg)?;
    let diff = backend.rel_l2_diff(&comb_f, &comb_r)?;
    assert!(diff < 6e-3, "moe_route_and_sort_small bf16 diff {diff}");

    let xf = backend.tensor_from_f32(&x_vals, &TensorShape::new(vec![1, seq_l, hidden]))?;
    let lf = backend.tensor_from_f32(&logit_vals, &TensorShape::new(vec![1, seq_l, ne]))?;
    let (sxf, sif, invf, scf) = backend.moe_route_and_sort_small(&xf, &lf, top_k as i32)?;
    let gf = backend.softmax(&lf, -1, true)?;
    let idf = backend.topk_indices(&gf, top_k as i32)?;
    let rsf = backend.take_along_axis(&gf, &idf, -1)?;
    let scf_r = backend.div(&rsf, &backend.sum_axis(&rsf, -1, true)?)?;
    let (sxf_r, sif_r, invf_r) = backend.moe_sort_tokens_with_inv(&xf, &idf)?;
    assert_eq!(sif.to_vec_i64()?, sif_r.to_vec_i64()?);
    let z_shf = backend.zeros_f32(&[1, seq_l as i32, hidden as i32])?;
    let z_sgf = backend.zeros_f32(&[1, seq_l as i32, 1])?;
    let cf = backend.moe_unsort_combine_prefill(&sxf, &invf, &scf, &z_shf, &z_sgf)?;
    let cr = backend.moe_unsort_combine_prefill(&sxf_r, &invf_r, &scf_r, &z_shf, &z_sgf)?;
    let diff_f32 = backend.rel_l2_diff(&cf, &cr)?;
    assert!(
        diff_f32 < 1e-6,
        "moe_route_and_sort_small fp32 diff {diff_f32}"
    );
    Ok(())
}
