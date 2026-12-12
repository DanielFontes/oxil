//! GPU numerical equivalence tests for Phase 3.2 sparse QSA and Phase 3.4 decode prep/gate kernels.

use oxil_backend::{
    BackendError, ComputeBackend, MlxBackend, QsaDecodePrepParams, Tensor, TensorShape,
};

fn make_f32(
    backend: &MlxBackend,
    len: usize,
    shape: Vec<usize>,
    seed: usize,
) -> Result<Tensor, BackendError> {
    #[allow(clippy::cast_precision_loss)]
    let vals: Vec<f32> = (0..len)
        .map(|i| {
            let mut h = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(seed as u64);
            h ^= h >> 30;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            (((h >> 24) % 257) as f32 - 128.0) * 0.005
        })
        .collect();
    backend.tensor_from_f32(&vals, &TensorShape::new(shape))
}

#[test]
fn qsa_sparse_decode_and_prefill_match_sdpa_masked_oracle() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (h_q, h_kv, d, h_idx, d_idx) = (16_usize, 2_usize, 256_usize, 4_usize, 128_usize);
    let scale = 256.0_f32.powf(-0.5);

    // Case 1: Decode (L_q = 1) at 5,123 tokens inside K_cap = 5,376 (strided buffer + PER=2).
    let (key_len, k_cap, n_blk, blk_cap) = (5_123_usize, 5_376_usize, 1_280_usize, 1_344_usize);
    let q_dec = make_f32(&backend, h_q * d, vec![1, h_q, 1, d], 1)?;
    let k_buf = make_f32(&backend, h_kv * k_cap * d, vec![1, h_kv, k_cap, d], 2)?;
    let v_buf = make_f32(&backend, h_kv * k_cap * d, vec![1, h_kv, k_cap, d], 3)?;
    let q_idx = make_f32(&backend, h_idx * d_idx, vec![1, h_idx, 1, d_idx], 4)?;
    let k_pool_buf = make_f32(&backend, blk_cap * d_idx, vec![1, 1, blk_cap, d_idx], 5)?;

    let top_blocks = backend.qsa_select_topk_blocks(
        &q_idx,
        &k_pool_buf,
        i32::try_from(n_blk).unwrap_or(0),
        5_122,
        4,
        512,
    )?;
    let sparse_dec =
        backend.qsa_sparse_attention(&q_dec, &k_buf, &v_buf, &top_blocks, 5_122, 4, scale)?;
    let k_active = backend.slice(&k_buf, &[0, 0, 0, 0], &[1, 2, 5_123, 256])?;
    let v_active = backend.slice(&v_buf, &[0, 0, 0, 0], &[1, 2, 5_123, 256])?;
    let pool_active = backend.slice(&k_pool_buf, &[0, 0, 0, 0], &[1, 1, 1_280, 128])?;
    let ref_mask = backend.qsa_build_mask(&q_idx, &pool_active, 5_122, 5_123, 4, 512)?;
    let ref_dec = backend.sdpa_masked(&q_dec, &k_active, &v_active, scale, &ref_mask)?;
    let diff_dec = backend.rel_l2_diff(&sparse_dec, &ref_dec)?;
    assert!(diff_dec < 1e-4, "decode qsa sparse rel_l2={diff_dec}");

    // Case 2: Prefill (L_q = 64) crossing the exact 2,048-token sparse threshold.
    let q_pref = make_f32(&backend, h_q * 64 * d, vec![1, h_q, 64, d], 6)?;
    let q_idx_pref = make_f32(&backend, h_idx * 64 * d_idx, vec![1, h_idx, 64, d_idx], 7)?;
    let top_pref = backend.qsa_select_topk_blocks(&q_idx_pref, &k_pool_buf, 520, 2_016, 4, 512)?;
    let sparse_pref =
        backend.qsa_sparse_attention(&q_pref, &k_buf, &v_buf, &top_pref, 2_016, 4, scale)?;
    let k_pref_act = backend.slice(&k_buf, &[0, 0, 0, 0], &[1, 2, 2_080, 256])?;
    let v_pref_act = backend.slice(&v_buf, &[0, 0, 0, 0], &[1, 2, 2_080, 256])?;
    let pool_pref_act = backend.slice(&k_pool_buf, &[0, 0, 0, 0], &[1, 1, 520, 128])?;
    let ref_mask_p = backend.qsa_build_mask(&q_idx_pref, &pool_pref_act, 2_016, 2_080, 4, 512)?;
    let ref_pref = backend.sdpa_masked(&q_pref, &k_pref_act, &v_pref_act, scale, &ref_mask_p)?;
    let diff_pref = backend.rel_l2_diff(&sparse_pref, &ref_pref)?;
    assert!(diff_pref < 1e-4, "prefill qsa sparse rel_l2={diff_pref}");

    // Case 3: Verify BF16 Metal template instantiation on decode.
    let q_bf16 = backend.cast_bf16(&q_dec)?;
    let k_bf16 = backend.cast_bf16(&k_buf)?;
    let v_bf16 = backend.cast_bf16(&v_buf)?;
    let idx_q_bf16 = backend.cast_bf16(&q_idx)?;
    let pooled_bf16 = backend.cast_bf16(&k_pool_buf)?;
    let tb_bf16 =
        backend.qsa_select_topk_blocks(&idx_q_bf16, &pooled_bf16, 1_280, 5_122, 4, 512)?;
    let out_bf16 =
        backend.qsa_sparse_attention(&q_bf16, &k_bf16, &v_bf16, &tb_bf16, 5_122, 4, scale)?;
    let ref_bf16 = backend.sdpa_masked(
        &q_bf16,
        &backend.cast_bf16(&k_active)?,
        &backend.cast_bf16(&v_active)?,
        scale,
        &backend.qsa_build_mask(
            &idx_q_bf16,
            &backend.cast_bf16(&pool_active)?,
            5_122,
            5_123,
            4,
            512,
        )?,
    )?;
    let diff_bf16 = backend.rel_l2_diff(&out_bf16, &ref_bf16)?;
    assert!(
        diff_bf16 < 2e-2,
        "decode bf16 qsa sparse rel_l2={diff_bf16}"
    );
    let _ = key_len;
    Ok(())
}

#[test]
fn qsa_sparse_per2_bf16_prefill_and_heavy_ties() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (h_q, h_kv, d, h_idx, d_idx) = (16_usize, 2_usize, 256_usize, 4_usize, 128_usize);
    let scale = 256.0_f32.powf(-0.5);
    let (past_len, l_q, key_len, n_blk, b_cap) = (
        5_000_usize,
        600_usize,
        5_600_usize,
        1_400_usize,
        1_472_usize,
    );

    let attn_q_raw = backend.cast_bf16(&make_f32(
        &backend,
        l_q * h_q * d,
        vec![1, l_q, h_q, d],
        11,
    )?)?;
    let attn_q = backend.rope(
        &backend.transpose(&attn_q_raw, &[0, 2, 1, 3])?,
        64,
        1e7,
        5_000,
    )?;
    let indexer_q_raw = backend.cast_bf16(&make_f32(
        &backend,
        l_q * h_idx * d_idx,
        vec![1, l_q, h_idx, d_idx],
        12,
    )?)?;
    let indexer_q = backend.rope(
        &backend.transpose(&indexer_q_raw, &[0, 2, 1, 3])?,
        64,
        1e7,
        5_000,
    )?;
    let keys_data = backend.cast_bf16(&make_f32(
        &backend,
        h_kv * key_len * d,
        vec![1, h_kv, key_len, d],
        13,
    )?)?;
    let vals_data = backend.cast_bf16(&make_f32(
        &backend,
        h_kv * key_len * d,
        vec![1, h_kv, key_len, d],
        14,
    )?)?;
    let keys_ring = backend.slice_update_inplace(
        backend.zeros_like_dtype(&[1, 2, 5_888, 256], &keys_data)?,
        &keys_data,
        &[0, 0, 0, 0],
        &[1, 2, 5_600, 256],
    )?;
    let vals_ring = backend.slice_update_inplace(
        backend.zeros_like_dtype(&[1, 2, 5_888, 256], &vals_data)?,
        &vals_data,
        &[0, 0, 0, 0],
        &[1, 2, 5_600, 256],
    )?;
    let pool_data = backend.cast_bf16(&make_f32(
        &backend,
        n_blk * d_idx,
        vec![1, 1, n_blk, d_idx],
        15,
    )?)?;
    let pool_ring = backend.slice_update_inplace(
        backend.zeros_like_dtype(&[1, 1, i32::try_from(b_cap).unwrap_or(0), 128], &pool_data)?,
        &pool_data,
        &[0, 0, 0, 0],
        &[1, 1, i32::try_from(n_blk).unwrap_or(0), 128],
    )?;
    let tb = backend.qsa_select_topk_blocks(
        &indexer_q,
        &pool_ring,
        i32::try_from(n_blk).unwrap_or(0),
        i32::try_from(past_len).unwrap_or(0),
        4,
        512,
    )?;
    let sparse_out =
        backend.qsa_sparse_attention(&attn_q, &keys_ring, &vals_ring, &tb, 5_000, 4, scale)?;
    let ref_mask = backend.qsa_build_mask(&indexer_q, &pool_data, 5_000, 5_600, 4, 512)?;
    let ref_out = backend.sdpa_masked(&attn_q, &keys_data, &vals_data, scale, &ref_mask)?;
    let diff = backend.rel_l2_diff(&sparse_out, &ref_out)?;
    assert!(diff < 2e-2, "prefill PER=2 bf16 qsa sparse rel_l2={diff}");
    Ok(())
}

#[test]
fn qsa_sparse_heavy_ties_at_per2_remain_strictly_ascending() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (h_idx, d_idx, n_blk) = (4_usize, 128_usize, 1_400_usize);
    let neg_q = backend.tensor_from_f32(
        &vec![-1.0_f32; h_idx * 4 * d_idx],
        &TensorShape::new(vec![1, h_idx, 4, d_idx]),
    )?;
    let pos_pool = backend.tensor_from_f32(
        &vec![1.0_f32; n_blk * d_idx],
        &TensorShape::new(vec![1, 1, n_blk, d_idx]),
    )?;
    let tie_tb = backend.qsa_select_topk_blocks(&neg_q, &pos_pool, 1_400, 5_596, 4, 512)?;
    let tie_vals = tie_tb.to_vec_i64()?;
    assert_eq!(tie_vals.len(), 4 * 512);
    for row in 0..4 {
        let slice = &tie_vals[row * 512..(row + 1) * 512];
        for i in 1..512 {
            assert!(
                slice[i] > slice[i - 1],
                "tie blocks not ascending at {row}:{i}"
            );
        }
    }
    Ok(())
}

#[test]
#[allow(clippy::too_many_lines)]
fn qsa_decode_prep_and_gate_match_unfused_reference() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (n_q, n_kv, d, n_idx, d_idx) = (16_i32, 2_i32, 256_i32, 4_i32, 128_i32);
    let total = usize::try_from(n_q * d * 2 + 2 * n_kv * d + (n_idx + 1) * d_idx).unwrap_or(0);
    let fused = backend.cast_bf16(&make_f32(&backend, total, vec![1, 1, total], 21)?)?;
    let q_norm = backend.cast_bf16(&make_f32(&backend, 256, vec![256], 22)?)?;
    let k_norm = backend.cast_bf16(&make_f32(&backend, 256, vec![256], 23)?)?;
    let q_idx_norm = backend.cast_bf16(&make_f32(&backend, 128, vec![128], 24)?)?;
    let attn = backend.cast_bf16(&make_f32(&backend, 16 * 256, vec![1, 16, 1, 256], 25)?)?;
    let (offset, theta, eps) = (3_457_i32, 1e7_f32, 1e-6_f32);

    let prep = backend.qsa_decode_prep(
        &fused,
        &q_norm,
        &k_norm,
        &q_idx_norm,
        QsaDecodePrepParams {
            num_heads: n_q,
            num_kv_heads: n_kv,
            head_dim: d,
            idx_heads: n_idx,
            idx_dim: d_idx,
            offset,
            rope_theta: theta,
            eps,
        },
    )?;
    let gated = backend.qsa_decode_gate(&attn, &fused, n_q, d)?;

    let (q_w, kv_w) = (n_q * d * 2, n_kv * d);
    let q_proj = backend.slice(&fused, &[0, 0, 0], &[1, 1, q_w])?;
    let k_proj = backend.slice(&fused, &[0, 0, q_w], &[1, 1, q_w + kv_w])?;
    let v_proj = backend.slice(&fused, &[0, 0, q_w + kv_w], &[1, 1, q_w + 2 * kv_w])?;
    let idx_proj = backend.slice(
        &fused,
        &[0, 0, q_w + 2 * kv_w],
        &[1, 1, i32::try_from(total).unwrap_or(0)],
    )?;

    let qg = backend.reshape(&q_proj, &[1, 1, n_q, d * 2])?;
    let q_raw = backend.slice(&qg, &[0, 0, 0, 0], &[1, 1, n_q, d])?;
    let gate_raw = backend.reshape(
        &backend.slice(&qg, &[0, 0, 0, d], &[1, 1, n_q, d * 2])?,
        &[1, 1, n_q * d],
    )?;
    let ref_q = backend.rope(
        &backend.transpose(
            &backend.zero_centered_rms_norm_metal(&q_raw, &q_norm, 0, eps)?,
            &[0, 2, 1, 3],
        )?,
        64,
        theta,
        offset,
    )?;
    let ref_pre_rope_k = backend.transpose(
        &backend.zero_centered_rms_norm_metal(
            &backend.reshape(&k_proj, &[1, 1, n_kv, d])?,
            &k_norm,
            0,
            eps,
        )?,
        &[0, 2, 1, 3],
    )?;
    let ref_k = backend.rope(&ref_pre_rope_k, 64, theta, offset)?;
    let (cap_prep, cap_pre_rope_k) = backend.qsa_capture_prep(
        &fused,
        &q_norm,
        &k_norm,
        &q_idx_norm,
        oxil_backend::QsaDecodePrepParams {
            num_heads: n_q,
            num_kv_heads: n_kv,
            head_dim: d,
            idx_heads: n_idx,
            idx_dim: d_idx,
            offset,
            rope_theta: theta,
            eps,
        },
    )?;
    let ref_v = backend.transpose(&backend.reshape(&v_proj, &[1, 1, n_kv, d])?, &[0, 2, 1, 3])?;
    let idx_4d = backend.reshape(&idx_proj, &[1, 1, n_idx + 1, d_idx])?;
    let ref_idx_q = backend.rope(
        &backend.transpose(
            &backend.zero_centered_rms_norm_metal(
                &backend.slice(&idx_4d, &[0, 0, 0, 0], &[1, 1, n_idx, d_idx])?,
                &q_idx_norm,
                0,
                eps,
            )?,
            &[0, 2, 1, 3],
        )?,
        64,
        theta,
        offset,
    )?;
    let ref_idx_k = backend.squeeze(
        &backend.slice(&idx_4d, &[0, 0, n_idx, 0], &[1, 1, n_idx + 1, d_idx])?,
        2,
    )?;
    let ref_gated = backend.mul(
        &backend.reshape(&backend.transpose(&attn, &[0, 2, 1, 3])?, &[1, 1, n_q * d])?,
        &backend.sigmoid(&gate_raw)?,
    )?;

    assert!(backend.rel_l2_diff(&prep.queries, &ref_q)? < 5e-3);
    assert!(backend.rel_l2_diff(&prep.keys, &ref_k)? < 5e-3);
    assert!(backend.rel_l2_diff(&prep.values, &ref_v)? < 1e-6);
    assert!(backend.rel_l2_diff(&prep.q_idx_rot, &ref_idx_q)? < 5e-3);
    assert!(backend.rel_l2_diff(&prep.raw_k_idx, &ref_idx_k)? < 1e-6);
    assert!(backend.rel_l2_diff(&gated, &ref_gated)? < 5e-3);
    assert!(backend.rel_l2_diff(&cap_pre_rope_k, &ref_pre_rope_k)? < 1e-5);
    assert!(backend.rel_l2_diff(&cap_prep.keys, &prep.keys)? < 1e-6);
    Ok(())
}
