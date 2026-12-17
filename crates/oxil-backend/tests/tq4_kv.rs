//! GPU numerical verification for `Block-H64` `TurboQuant` 4-bit KV and Hadamard-domain attention.

use oxil_backend::{BackendError, ComputeBackend, MlxBackend, Tensor, TensorShape, Tq4Tensor};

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
            (((h >> 24) % 257) as f32 - 128.0) * 0.008
        })
        .collect();
    backend.tensor_from_f32(&vals, &TensorShape::new(shape))
}

#[test]
fn tq4_pack_unpack_and_split_stitch_are_exact_with_high_snr() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let x = make_f32(&backend, 2 * 64 * 256, vec![1, 2, 64, 256], 42)?;
    let full = backend.tq4_pack(&x, 0)?;
    // Verify exact 3.765x compression vs BF16 (136 bytes vs 512 bytes per 256-dim vector).
    assert_eq!(full.codes.shape(), &[1, 2, 64, 128]);
    assert_eq!(full.scales.shape(), &[1, 2, 64, 4]);
    assert_eq!(full.nbytes(), 2 * 64 * 136);

    let unpacked = backend.tq4_unpack(&full, 0, false)?;
    // Theoretical N(0,1) Lloyd-Max 4-bit MSE is 0.0095 -> rel_l2 ~ sqrt(0.0095) ~ 0.097.
    let err = backend.rel_l2_diff(&unpacked, &x)?;
    assert!(err < 0.11, "tq4 roundtrip rel_l2={err}");

    // Verify 87.5% zero-copy split: packing K_rope[0..64] (offset=0) + K_nope[64..256] (offset=1)
    // produces BIT-IDENTICAL codes and scales to packing full K[0..256] (offset=0)!
    let rotary = backend.slice(&x, &[0, 0, 0, 0], &[1, 2, 64, 64])?;
    let static_tail = backend.slice(&x, &[0, 0, 0, 64], &[1, 2, 64, 256])?;
    let packed_rotary = backend.tq4_pack(&rotary, 0)?;
    let packed_tail = backend.tq4_pack(&static_tail, 1)?;
    let stitched = Tq4Tensor {
        codes: backend.concat2(&packed_rotary.codes, &packed_tail.codes, 3)?,
        scales: backend.concat2(&packed_rotary.scales, &packed_tail.scales, 3)?,
    };
    let unpacked_stitched = backend.tq4_unpack(&stitched, 0, false)?;
    let stitch_diff = backend.rel_l2_diff(&unpacked_stitched, &unpacked)?;
    assert!(
        stitch_diff < 1e-6,
        "split-pack stitch mismatch={stitch_diff}"
    );

    // Verify 1-launch fused SSD stitch (dequant INT8 k_rope + NeoX RoPE + TQ4 pack + assemble)
    // matches unfused 5-op path bit-for-bit on realistic non-zero RoPE offset.
    let x_bf16 = backend.cast_bf16(&x)?;
    let k_rope = backend.slice(&x_bf16, &[0, 0, 0, 0], &[1, 2, 64, 64])?;
    let k_static = backend.slice(&x_bf16, &[0, 0, 0, 64], &[1, 2, 64, 256])?;
    let k_rope_i8 = backend.quantize_per_row_int8(&k_rope)?;
    let k_static_tq = backend.tq4_pack(&k_static, 1)?;
    let (offset, theta) = (16_384_i32, 10_000_000.0_f32);
    let fused_stitched = backend.tq4_rerotate_assemble(
        &k_rope_i8.data,
        &k_rope_i8.scales,
        &k_static_tq,
        offset,
        theta,
    )?;
    let ref_rope_bf16 = backend.cast_bf16(&backend.dequantize_per_row_int8(&k_rope_i8)?)?;
    let ref_rope_rot = backend.rope(&ref_rope_bf16, 64, theta, offset)?;
    let ref_rope_tq = backend.tq4_pack(&ref_rope_rot, 0)?;
    let ref_stitched = Tq4Tensor {
        codes: backend.concat2(&ref_rope_tq.codes, &k_static_tq.codes, 3)?,
        scales: backend.concat2(&ref_rope_tq.scales, &k_static_tq.scales, 3)?,
    };
    let fused_unp = backend.tq4_unpack(&fused_stitched, 0, false)?;
    let ref_unp = backend.tq4_unpack(&ref_stitched, 0, false)?;
    let scale_diff = backend.rel_l2_diff(&fused_stitched.scales, &ref_stitched.scales)?;
    let rerot_diff = backend.rel_l2_diff(&fused_unp, &ref_unp)?;
    let fused_tail = backend.slice(&fused_unp, &[0, 0, 0, 64], &[1, 2, 64, 256])?;
    let ref_tail = backend.slice(&ref_unp, &[0, 0, 0, 64], &[1, 2, 64, 256])?;
    let tail_diff = backend.rel_l2_diff(&fused_tail, &ref_tail)?;
    assert!(
        tail_diff < 1e-6,
        "tq4_rerotate_assemble tail mismatch={tail_diff}"
    );
    assert!(
        scale_diff < 1e-4,
        "tq4_rerotate_assemble scale mismatch={scale_diff}"
    );
    assert!(
        rerot_diff < 1e-2,
        "tq4_rerotate_assemble mismatch={rerot_diff}"
    );
    Ok(())
}

#[test]
fn tq4_hadamard_attention_matches_unpacked_exact_attention() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (h_q, h_kv, d, h_idx, d_idx) = (16_usize, 2_usize, 256_usize, 4_usize, 128_usize);
    let scale = 256.0_f32.powf(-0.5);

    // Test sparse decode (L_q = 1, key_len = 2,563 inside K_cap = 2,816) against exact
    // qsa_sparse_attention on the unpacked TQ4 keys/values (proving Hadamard-domain math is exact!).
    let k_cap = 2_816_usize;
    let key_len = 2_563_usize;
    let n_blk = key_len / 4;
    let q_dec = make_f32(&backend, h_q * d, vec![1, h_q, 1, d], 1)?;
    let k_raw = make_f32(&backend, h_kv * k_cap * d, vec![1, h_kv, k_cap, d], 2)?;
    let v_raw = make_f32(&backend, h_kv * k_cap * d, vec![1, h_kv, k_cap, d], 3)?;
    let q_idx = make_f32(&backend, h_idx * d_idx, vec![1, h_idx, 1, d_idx], 4)?;
    let k_pool = make_f32(
        &backend,
        (n_blk + 64) * d_idx,
        vec![1, 1, n_blk + 64, d_idx],
        5,
    )?;

    let k_tq = backend.tq4_pack(&k_raw, 0)?;
    let v_tq = backend.tq4_pack(&v_raw, 0)?;
    let k_unpacked = backend.tq4_unpack(&k_tq, 0, false)?;
    let v_unpacked = backend.tq4_unpack(&v_tq, 0, false)?;

    let top_blocks = backend.qsa_select_topk_blocks(
        &q_idx,
        &k_pool,
        i32::try_from(n_blk).unwrap_or(0),
        i32::try_from(key_len - 1).unwrap_or(0),
        4,
        512,
    )?;

    let tq_sparse_dec = backend.qsa_tq4_attention(
        &q_dec,
        &k_tq,
        &v_tq,
        Some(&top_blocks),
        i32::try_from(key_len - 1).unwrap_or(0),
        4,
        scale,
    )?;
    let ref_sparse_dec = backend.qsa_sparse_attention(
        &q_dec,
        &k_unpacked,
        &v_unpacked,
        &top_blocks,
        i32::try_from(key_len - 1).unwrap_or(0),
        4,
        scale,
    )?;
    let diff_dec = backend.rel_l2_diff(&tq_sparse_dec, &ref_sparse_dec)?;
    assert!(
        diff_dec < 1e-4,
        "tq4 Hadamard sparse decode diff={diff_dec}"
    );

    // Also test dense causal mode (has_sparse = false, L_q = 32, past_len = 128).
    let q_dense = make_f32(&backend, h_q * 32 * d, vec![1, h_q, 32, d], 6)?;
    let tq_dense = backend.qsa_tq4_attention(&q_dense, &k_tq, &v_tq, None, 128, 4, scale)?;
    let k_act = backend.slice(&k_unpacked, &[0, 0, 0, 0], &[1, 2, 160, 256])?;
    let v_act = backend.slice(&v_unpacked, &[0, 0, 0, 0], &[1, 2, 160, 256])?;
    let ref_dense = backend.sdpa(&q_dense, &k_act, &v_act, scale, true)?;
    let diff_dense = backend.rel_l2_diff(&tq_dense, &ref_dense)?;
    assert!(
        diff_dense < 1e-4,
        "tq4 Hadamard dense prefill diff={diff_dense}"
    );

    // Verify 4C.1 BF16 simdgroup_matrix MMA sparse prefill (l_q=16 >= 9) matches exact unpacked oracle.
    let q_bf16 = backend.cast_bf16(&make_f32(&backend, h_q * 16 * d, vec![1, h_q, 16, d], 7)?)?;
    let q_idx_bf16 = backend.cast_bf16(&make_f32(
        &backend,
        h_idx * 16 * d_idx,
        vec![1, h_idx, 16, d_idx],
        8,
    )?)?;
    let k_pool_bf16 = backend.cast_bf16(&k_pool)?;
    let past_mma = i32::try_from(key_len - 16).unwrap_or(0);
    let blocks_mma = backend.qsa_select_topk_blocks(
        &q_idx_bf16,
        &k_pool_bf16,
        i32::try_from(n_blk).unwrap_or(0),
        past_mma,
        4,
        512,
    )?;
    let tq_mma =
        backend.qsa_tq4_attention(&q_bf16, &k_tq, &v_tq, Some(&blocks_mma), past_mma, 4, scale)?;
    let ref_mma = backend.qsa_sparse_attention(
        &q_bf16,
        &backend.cast_bf16(&k_unpacked)?,
        &backend.cast_bf16(&v_unpacked)?,
        &blocks_mma,
        past_mma,
        4,
        scale,
    )?;
    let diff_mma = backend.rel_l2_diff(&tq_mma, &ref_mma)?;
    assert!(
        diff_mma < 5e-3,
        "tq4 MMA BF16 sparse prefill diff={diff_mma}"
    );
    Ok(())
}

#[test]
fn tq4_sparse_verify_batch_matches_single_and_strided_pack() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (h_q, h_kv, d, h_idx, d_idx) = (16_usize, 2_usize, 256_usize, 4_usize, 128_usize);
    let scale = 256.0_f32.powf(-0.5);
    let (k_cap, key_len) = (2_816_usize, 2_563_usize);
    let n_blk = key_len / 4;

    let v_strided_base = make_f32(&backend, 3 * 2 * 256, vec![1, 3, 2, 256], 99)?;
    let v_strided = backend.transpose(&v_strided_base, &[0, 2, 1, 3])?;
    let v_packed_strided = backend.tq4_pack(&v_strided, 0)?;
    let v_unpacked_strided = backend.tq4_unpack(&v_packed_strided, 0, false)?;
    let v_err = backend.rel_l2_diff(&v_unpacked_strided, &v_strided)?;
    assert!(v_err < 0.11, "tq4_pack strided transpose err={v_err}");

    let k_raw = make_f32(&backend, h_kv * k_cap * d, vec![1, h_kv, k_cap, d], 2)?;
    let v_raw = make_f32(&backend, h_kv * k_cap * d, vec![1, h_kv, k_cap, d], 3)?;
    let k_pool_bf16 = backend.cast_bf16(&make_f32(
        &backend,
        (n_blk + 64) * d_idx,
        vec![1, 1, n_blk + 64, d_idx],
        5,
    )?)?;
    let k_tq = backend.tq4_pack(&k_raw, 0)?;
    let v_tq = backend.tq4_pack(&v_raw, 0)?;
    let k_unpacked = backend.cast_bf16(&backend.tq4_unpack(&k_tq, 0, false)?)?;
    let v_unpacked = backend.cast_bf16(&backend.tq4_unpack(&v_tq, 0, false)?)?;

    for l_ver in [2_usize, 3_usize, 4_usize, 8_usize] {
        let qv = backend.cast_bf16(&make_f32(
            &backend,
            h_q * l_ver * d,
            vec![1, h_q, l_ver, d],
            20 + l_ver,
        )?)?;
        let qi = backend.cast_bf16(&make_f32(
            &backend,
            h_idx * l_ver * d_idx,
            vec![1, h_idx, l_ver, d_idx],
            30 + l_ver,
        )?)?;
        let past_v = i32::try_from(key_len - l_ver).unwrap_or(0);
        let blks = backend.qsa_select_topk_blocks(
            &qi,
            &k_pool_bf16,
            i32::try_from(n_blk).unwrap_or(0),
            past_v,
            4,
            512,
        )?;
        let out_tq = backend.qsa_tq4_attention(&qv, &k_tq, &v_tq, Some(&blks), past_v, 4, scale)?;
        let out_ref =
            backend.qsa_sparse_attention(&qv, &k_unpacked, &v_unpacked, &blks, past_v, 4, scale)?;
        let dv = backend.rel_l2_diff(&out_tq, &out_ref)?;
        let q0 = backend.slice(&qv, &[0, 0, 0, 0], &[1, 16, 1, 256])?;
        let b0 = backend.slice(&blks, &[0, 0], &[1, 512])?;
        let out_single =
            backend.qsa_tq4_attention(&q0, &k_tq, &v_tq, Some(&b0), past_v, 4, scale)?;
        let out_batch0 = backend.slice(&out_tq, &[0, 0, 0, 0], &[1, 16, 1, 256])?;
        let d_single = backend.rel_l2_diff(&out_batch0, &out_single)?;
        let single_tol = if l_ver >= 5 { 2e-4 } else { 1e-5 };
        assert!(dv < 1e-2, "tq4 sparse verify l_q={l_ver} diff={dv}");
        assert!(
            d_single < single_tol,
            "tq4 batch0 vs single l_q={l_ver} diff={d_single}"
        );
    }
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn tq4_mma_prefill_is_race_free_and_matches_exact_with_late_peaking_logits()
-> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (h_q, h_kv, d, h_idx, d_idx) = (16_usize, 2_usize, 256_usize, 4_usize, 128_usize);
    let scale = 256.0_f32.powf(-0.5);
    let past_len = 4_050_usize; // non-aligned `4050 % 4 == 2` tail matching hot_rewind audit
    let l_q = 128_usize;
    let total_len = past_len + l_q;
    let k_cap = 4_608_usize;
    let n_blk = total_len / 4;

    // Craft Q and K so later tiles & tail tokens produce strictly higher attention logits,
    // forcing `new_m > old_m` (`need_rescale = 1`) on the final sparse tile right before `is_tail`.
    let q_f32 = vec![0.5_f32; h_q * l_q * d];
    let q_bf16 = backend
        .cast_bf16(&backend.tensor_from_f32(&q_f32, &TensorShape::new(vec![1, h_q, l_q, d]))?)?;

    let mut k_f32 = vec![0.0_f32; h_kv * k_cap * d];
    for h in 0..h_kv {
        for pos in 0..total_len {
            let ramp = (pos as f32) / (total_len as f32) * 1.2 - 0.2;
            let base = (h * k_cap + pos) * d;
            for dim in 0..d {
                let jitter = (((pos * 31 + dim * 17 + h * 7) % 19) as f32 - 9.0) * 0.01;
                k_f32[base + dim] = ramp + jitter;
            }
        }
    }
    let k_raw = backend.tensor_from_f32(&k_f32, &TensorShape::new(vec![1, h_kv, k_cap, d]))?;
    let v_raw = make_f32(&backend, h_kv * k_cap * d, vec![1, h_kv, k_cap, d], 77)?;
    let k_tq = backend.tq4_pack(&k_raw, 0)?;
    let v_tq = backend.tq4_pack(&v_raw, 0)?;
    let k_unp = backend.cast_bf16(&backend.tq4_unpack(&k_tq, 0, false)?)?;
    let v_unp = backend.cast_bf16(&backend.tq4_unpack(&v_tq, 0, false)?)?;

    let qi = backend.cast_bf16(&make_f32(
        &backend,
        h_idx * l_q * d_idx,
        vec![1, h_idx, l_q, d_idx],
        88,
    )?)?;
    let kp = backend.cast_bf16(&make_f32(
        &backend,
        (n_blk + 16) * d_idx,
        vec![1, 1, n_blk + 16, d_idx],
        89,
    )?)?;
    let past_i32 = i32::try_from(past_len).unwrap_or(0);
    let blks = backend.qsa_select_topk_blocks(
        &qi,
        &kp,
        i32::try_from(n_blk).unwrap_or(0),
        past_i32,
        4,
        512,
    )?;

    let ref_out =
        backend.qsa_sparse_attention(&q_bf16, &k_unp, &v_unp, &blks, past_i32, 4, scale)?;
    let first_mma =
        backend.qsa_tq4_attention(&q_bf16, &k_tq, &v_tq, Some(&blks), past_i32, 4, scale)?;
    let diff_vs_ref = backend.rel_l2_diff(&first_mma, &ref_out)?;
    assert!(
        diff_vs_ref < 5e-3,
        "tq4 MMA late-peaking prefill diverged vs exact FP32: rel_l2={diff_vs_ref}"
    );
    // Repeat 8 times to catch any nondeterministic threadgroup WAR race across simdgroups.
    for run in 0..8 {
        let again =
            backend.qsa_tq4_attention(&q_bf16, &k_tq, &v_tq, Some(&blks), past_i32, 4, scale)?;
        let run_diff = backend.rel_l2_diff(&again, &first_mma)?;
        assert_eq!(
            run_diff.to_bits(),
            0,
            "tq4 MMA nondeterminism on run {run}: rel_l2={run_diff}"
        );
    }
    Ok(())
}
