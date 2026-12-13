//! GPU numerical equivalence tests for fused Metal `MoE` and Hyper-Connection decode kernels.

use oxil_backend::{
    BackendError, ComputeBackend, HcDecodeWeights, HcPendingWrite, MlxBackend, MoeDecodeWeights,
    QuantArgs, Tensor, TensorShape,
};

fn qa(group_size: i32, bits: i32) -> QuantArgs<'static> {
    QuantArgs {
        group_size,
        bits,
        mode: "affine",
    }
}

fn make_tensor(
    backend: &MlxBackend,
    len: usize,
    shape: Vec<usize>,
    seed: usize,
    bf16: bool,
) -> Result<Tensor, BackendError> {
    #[allow(clippy::cast_precision_loss)]
    let vals: Vec<f32> = (0..len)
        .map(|i| {
            let mut h = (i as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(seed as u64);
            h ^= h >> 30;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            (((h >> 24) % 257) as f32 - 128.0) * 0.004
        })
        .collect();
    let f = backend.tensor_from_f32(&vals, &TensorShape::new(shape))?;
    if bf16 { backend.cast_bf16(&f) } else { Ok(f) }
}

fn unfused_moe_ref(
    backend: &MlxBackend,
    x: &Tensor,
    w: &MoeDecodeWeights<'_>,
) -> Result<Tensor, BackendError> {
    let gates = backend.softmax(&backend.linear_dense(x, w.router_w)?, -1, true)?;
    let indices = backend.topk_indices(&gates, w.top_k)?;
    let raw_scores = backend.take_along_axis(&gates, &indices, -1)?;
    let scores = backend.div(&raw_scores, &backend.sum_axis(&raw_scores, -1, true)?)?;
    let x_exp = backend.expand_dims(&backend.expand_dims(x, -2)?, -3)?;
    let (q4, q8s, q8g) = (qa(w.gs_routed, 4), qa(w.gs_shared, 8), qa(w.gs_gate, 8));
    let r_gu = backend.gather_qmm(
        &x_exp,
        w.routed_gate_up_w,
        w.routed_gate_up_s,
        Some(w.routed_gate_up_b),
        &indices,
        q4,
        false,
    )?;
    let r_act = backend.swiglu_split(&r_gu)?;
    let r_out = backend.squeeze(
        &backend.gather_qmm(
            &r_act,
            w.routed_down_w,
            w.routed_down_s,
            Some(w.routed_down_b),
            &indices,
            q4,
            false,
        )?,
        -2,
    )?;
    let routed = backend.sum_axis(
        &backend.mul(&r_out, &backend.expand_dims(&scores, -1)?)?,
        -2,
        false,
    )?;
    let sh_act = backend.swiglu_split(&backend.quantized_matmul(
        x,
        w.shared_gate_up_w,
        w.shared_gate_up_s,
        Some(w.shared_gate_up_b),
        q8s,
    )?)?;
    let sh_out = backend.quantized_matmul(
        &sh_act,
        w.shared_down_w,
        w.shared_down_s,
        Some(w.shared_down_b),
        q8s,
    )?;
    let sh_scale = backend.sigmoid(&backend.quantized_matmul(
        x,
        w.shared_gate_w,
        w.shared_gate_s,
        Some(w.shared_gate_b),
        q8g,
    )?)?;
    backend.add(&routed, &backend.mul(&sh_scale, &sh_out)?)
}

#[test]
fn metal_hc_decode_fused_matches_unfused_with_and_without_write() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (h, r, hc) = (512_usize, 256_usize, 4_usize);
    let k = hc * h;
    let x = make_tensor(&backend, k, vec![1, 1, k], 1, false)?;
    let prev_b = make_tensor(&backend, h, vec![1, 1, h], 2, false)?;
    let prev_i = make_tensor(&backend, hc, vec![1, 1, hc], 3, false)?;
    let norm_w = make_tensor(&backend, k, vec![k], 4, false)?;
    let down_q = backend.quantize_affine(
        &make_tensor(&backend, (r + hc) * k, vec![r + hc, k], 5, false)?,
        64,
        8,
    )?;
    let up_q =
        backend.quantize_affine(&make_tensor(&backend, k * r, vec![k, r], 6, false)?, 64, 8)?;

    let weights = HcDecodeWeights {
        hc_norm: &norm_w,
        down_w: &down_q.weight,
        down_s: &down_q.scales,
        down_b: &down_q.biases,
        up_w: &up_q.weight,
        up_s: &up_q.scales,
        up_b: &up_q.biases,
        hidden_size: 512,
        lowrank_dim: 256,
        has_inject: true,
        eps: 1e-6,
        bits_down: 8,
        gs_down: 64,
        bits_up: 8,
        gs_up: 64,
    };
    let pw = HcPendingWrite {
        branch: &prev_b,
        injection_weights: &prev_i,
        emit_updated_hyper: true,
    };
    let out = backend.hc_decode_fused(&x, Some(&pw), &weights)?;

    let ref_hyper = backend.hc_inject(&x, &prev_b, &prev_i)?;
    let ref_normed = backend.zero_centered_rms_norm(&ref_hyper, &norm_w, 512, 1e-6)?;
    let qargs = QuantArgs {
        group_size: 64,
        bits: 8,
        mode: "affine",
    };
    let ref_raw = backend.quantized_matmul(
        &ref_normed,
        &down_q.weight,
        &down_q.scales,
        Some(&down_q.biases),
        qargs,
    )?;
    let (ref_mix, ref_inj) = backend.hc_down_silu_inject(&ref_raw, 256, 4)?;
    let ref_up = backend.quantized_matmul(
        &ref_mix,
        &up_q.weight,
        &up_q.scales,
        Some(&up_q.biases),
        qargs,
    )?;
    let ref_mixed = backend.hc_mix_streams(&ref_up, &ref_normed, 4)?;
    assert!(backend.rel_l2_diff(&out.updated_hyper, &ref_hyper)? < 1e-5);
    assert!(backend.rel_l2_diff(&out.injection_weights, &ref_inj)? < 1e-5);
    assert!(backend.rel_l2_diff(&out.mixed_input, &ref_mixed)? < 1e-5);

    let down_only =
        backend.quantize_affine(&make_tensor(&backend, r * k, vec![r, k], 7, false)?, 64, 8)?;
    let w_mo = HcDecodeWeights {
        down_w: &down_only.weight,
        down_s: &down_only.scales,
        down_b: &down_only.biases,
        has_inject: false,
        ..weights
    };
    let pw_mo = HcPendingWrite {
        emit_updated_hyper: false,
        ..pw
    };
    let out_mo = backend.hc_decode_fused(&x, Some(&pw_mo), &w_mo)?;
    let ref_d = backend.quantized_matmul(
        &ref_normed,
        &down_only.weight,
        &down_only.scales,
        Some(&down_only.biases),
        qargs,
    )?;
    let ref_mo_up = backend.quantized_matmul(
        &backend.silu(&backend.scale(&ref_d, 0.25)?)?,
        &up_q.weight,
        &up_q.scales,
        Some(&up_q.biases),
        qargs,
    )?;
    let ref_mo = backend.hc_mix_streams(&ref_mo_up, &ref_normed, 4)?;
    assert!(backend.rel_l2_diff(&out_mo.mixed_input, &ref_mo)? < 1e-5);
    verify_hc_batch(&backend, 2, &weights, &norm_w, &down_q, &up_q, qargs)?;
    verify_hc_batch(&backend, 3, &weights, &norm_w, &down_q, &up_q, qargs)
}

#[allow(clippy::too_many_lines)]
fn verify_hc_batch(
    backend: &MlxBackend,
    seq_len: usize,
    weights: &HcDecodeWeights<'_>,
    norm_w: &Tensor,
    down_q: &oxil_backend::QuantizedAffine,
    up_q: &oxil_backend::QuantizedAffine,
    qargs: QuantArgs<'_>,
) -> Result<(), BackendError> {
    let (hidden, hc_streams) = (512_usize, 4_usize);
    let width = hc_streams * hidden;
    let hyper_in = make_tensor(backend, seq_len * width, vec![1, seq_len, width], 31, false)?;
    let branch_in = make_tensor(
        backend,
        seq_len * hidden,
        vec![1, seq_len, hidden],
        32,
        false,
    )?;
    let inj_in = make_tensor(
        backend,
        seq_len * hc_streams,
        vec![1, seq_len, hc_streams],
        33,
        false,
    )?;
    let pending = HcPendingWrite {
        branch: &branch_in,
        injection_weights: &inj_in,
        emit_updated_hyper: true,
    };
    let out = backend.hc_decode_fused(&hyper_in, Some(&pending), weights)?;
    let expected_hyper = backend.hc_inject(&hyper_in, &branch_in, &inj_in)?;
    let expected_norm = backend.zero_centered_rms_norm(&expected_hyper, norm_w, 512, 1e-6)?;
    let expected_down = backend.quantized_matmul(
        &expected_norm,
        &down_q.weight,
        &down_q.scales,
        Some(&down_q.biases),
        qargs,
    )?;
    let (expected_act, expected_inj) = backend.hc_down_silu_inject(&expected_down, 256, 4)?;
    let expected_up = backend.quantized_matmul(
        &expected_act,
        &up_q.weight,
        &up_q.scales,
        Some(&up_q.biases),
        qargs,
    )?;
    let expected_mixed = backend.hc_mix_streams(&expected_up, &expected_norm, 4)?;
    assert!(backend.rel_l2_diff(&out.updated_hyper, &expected_hyper)? < 1e-5);
    assert!(backend.rel_l2_diff(&out.injection_weights, &expected_inj)? < 1e-5);
    assert!(backend.rel_l2_diff(&out.mixed_input, &expected_mixed)? < 1e-5);
    // Also check real Qwen4 H=2048 BF16 at L=2!
    if seq_len == 2 {
        let (h2, r2, hc2) = (2048_usize, 256_usize, 4_usize);
        let k2 = hc2 * h2;
        let xb = make_tensor(backend, 2 * k2, vec![1, 2, k2], 51, true)?;
        let pb = make_tensor(backend, 2 * h2, vec![1, 2, h2], 52, true)?;
        let pi = make_tensor(backend, 2 * hc2, vec![1, 2, hc2], 53, true)?;
        let nw = make_tensor(backend, k2, vec![k2], 54, true)?;
        let dq = backend.quantize_affine(
            &make_tensor(backend, (r2 + hc2) * k2, vec![r2 + hc2, k2], 55, true)?,
            64,
            8,
        )?;
        let uq = backend.quantize_affine(
            &make_tensor(backend, k2 * r2, vec![k2, r2], 56, true)?,
            64,
            8,
        )?;
        let w2 = HcDecodeWeights {
            hc_norm: &nw,
            down_w: &dq.weight,
            down_s: &dq.scales,
            down_b: &dq.biases,
            up_w: &uq.weight,
            up_s: &uq.scales,
            up_b: &uq.biases,
            hidden_size: 2048,
            lowrank_dim: 256,
            has_inject: true,
            eps: 1e-6,
            bits_down: 8,
            gs_down: 64,
            bits_up: 8,
            gs_up: 64,
        };
        let pw2 = HcPendingWrite {
            branch: &pb,
            injection_weights: &pi,
            emit_updated_hyper: true,
        };
        let o2 = backend.hc_decode_fused(&xb, Some(&pw2), &w2)?;
        let eh = backend.hc_inject(&xb, &pb, &pi)?;
        let en = backend.zero_centered_rms_norm(&eh, &nw, 2048, 1e-6)?;
        let ed = backend.quantized_matmul(&en, &dq.weight, &dq.scales, Some(&dq.biases), qargs)?;
        let (ea, ei) = backend.hc_down_silu_inject(&ed, 256, 4)?;
        let eu = backend.quantized_matmul(&ea, &uq.weight, &uq.scales, Some(&uq.biases), qargs)?;
        let em = backend.hc_mix_streams(&eu, &en, 4)?;
        let (dh, di, dm) = (
            backend.rel_l2_diff(&o2.updated_hyper, &eh)?,
            backend.rel_l2_diff(&o2.injection_weights, &ei)?,
            backend.rel_l2_diff(&o2.mixed_input, &em)?,
        );
        assert!(
            dh < 1e-3 && di < 1e-2 && dm < 1e-2,
            "HC H=2048 L=2: {dh} {di} {dm}"
        );
    }
    Ok(())
}

#[test]
fn metal_moe_decode_fused_matches_unfused_reference() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (k, ne, ni, ns, n) = (512_usize, 256_usize, 512_usize, 512_usize, 128_usize);
    let x = make_tensor(&backend, k, vec![1, 1, k], 11, false)?;
    let router_w = make_tensor(&backend, ne * k, vec![ne, k], 12, false)?;
    let r_gu = backend.quantize_affine(
        &make_tensor(&backend, ne * 2 * ni * k, vec![ne, 2 * ni, k], 13, false)?,
        64,
        4,
    )?;
    let r_d = backend.quantize_affine(
        &make_tensor(&backend, ne * n * ni, vec![ne, n, ni], 14, false)?,
        64,
        4,
    )?;
    let sh_gu = backend.quantize_affine(
        &make_tensor(&backend, 2 * ns * k, vec![2 * ns, k], 15, false)?,
        128,
        8,
    )?;
    let sh_d = backend.quantize_affine(
        &make_tensor(&backend, n * ns, vec![n, ns], 16, false)?,
        128,
        8,
    )?;
    let sh_g = backend.quantize_affine(&make_tensor(&backend, k, vec![1, k], 17, false)?, 64, 8)?;

    let weights = MoeDecodeWeights {
        router_w: &router_w,
        router_quant: None,
        routed_gate_up_w: &r_gu.weight,
        routed_gate_up_s: &r_gu.scales,
        routed_gate_up_b: &r_gu.biases,
        routed_down_w: &r_d.weight,
        routed_down_s: &r_d.scales,
        routed_down_b: &r_d.biases,
        shared_gate_up_w: &sh_gu.weight,
        shared_gate_up_s: &sh_gu.scales,
        shared_gate_up_b: &sh_gu.biases,
        shared_down_w: &sh_d.weight,
        shared_down_s: &sh_d.scales,
        shared_down_b: &sh_d.biases,
        shared_gate_w: &sh_g.weight,
        shared_gate_s: &sh_g.scales,
        shared_gate_b: &sh_g.biases,
        top_k: 8,
        bits_routed: 4,
        gs_routed: 64,
        bits_routed_down: 4,
        gs_routed_down: 64,
        bits_shared: 8,
        gs_shared: 128,
        bits_shared_down: 8,
        gs_shared_down: 128,
        bits_gate: 8,
        gs_gate: 64,
    };
    let fused = backend.moe_decode_fused(&x, &weights)?;
    let ref_out = unfused_moe_ref(&backend, &x, &weights)?;
    assert!(backend.rel_l2_diff(&fused, &ref_out)? < 1e-5);
    let x2_distinct = make_tensor(&backend, 2 * k, vec![1, 2, k], 40, false)?;
    assert!(
        backend.rel_l2_diff(
            &backend.moe_decode_fused(&x2_distinct, &weights)?,
            &unfused_moe_ref(&backend, &x2_distinct, &weights)?,
        )? < 1e-5
    );
    let x2_overlap = backend.concat2(&x, &x, 1)?;
    assert!(
        backend.rel_l2_diff(
            &backend.moe_decode_fused(&x2_overlap, &weights)?,
            &unfused_moe_ref(&backend, &x2_overlap, &weights)?,
        )? < 1e-5
    );
    let x3 = make_tensor(&backend, 3 * k, vec![1, 3, k], 41, false)?;
    assert!(
        backend.rel_l2_diff(
            &backend.moe_decode_fused(&x3, &weights)?,
            &unfused_moe_ref(&backend, &x3, &weights)?,
        )? < 1e-5
    );
    Ok(())
}

#[test]
fn gather_mm_matches_dense_linear_for_unsorted_and_sorted() -> Result<(), BackendError> {
    let b = oxil_backend::require_metal_backend!();
    let (e, out_d, in_d) = (4usize, 16usize, 32usize);
    let w = make_tensor(&b, e * out_d * in_d, vec![e, out_d, in_d], 51, false)?;
    let x = make_tensor(&b, 2 * in_d, vec![1, 2, in_d], 52, false)?;
    let idx_u = b.tensor_from_i32(&[2, 0, 1, 3], &TensorShape::new(vec![1, 2, 2]))?;

    // Unsorted decode path: x_exp [B, L, 1, 1, H], indices [B, L, K] -> [B, L, K, 1, out_d]
    let x_exp = b.expand_dims(&b.expand_dims(&x, -2)?, -3)?;
    let y_unsorted = b.squeeze(&b.gather_mm(&x_exp, &w, &idx_u, false)?, -2)?;
    assert_eq!(y_unsorted.shape(), vec![1, 2, 2, out_d]);

    // Compare token 0, expert 2 against direct dense matmul on slice w[2]
    let x0 = b.slice(&x, &[0, 0, 0], &[1, 1, 32])?;
    let w2 = b.reshape(&b.slice(&w, &[2, 0, 0], &[3, 16, 32])?, &[16, 32])?;
    let ref0 = b.linear_dense(&x0, &w2)?;
    let got0 = b.reshape(
        &b.slice(&y_unsorted, &[0, 0, 0, 0], &[1, 1, 1, 16])?,
        &[1, 1, 16],
    )?;
    assert!(b.rel_l2_diff(&got0, &ref0)? < 1e-3);

    // Sorted prefill path: sorted_x [N, 1, H], sorted_idx [N] -> [N, 1, out_d]
    let (sorted_x, sorted_idx, _) = b.moe_sort_tokens_with_inv(&x, &idx_u)?;
    let y_sorted = b.gather_mm(&sorted_x, &w, &sorted_idx, true)?;
    assert_eq!(y_sorted.shape(), vec![4, 1, out_d]);
    Ok(())
}
