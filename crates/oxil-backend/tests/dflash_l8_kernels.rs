//! GPU numerical equivalence tests for Milestone 7 `DFlash2` `L = 4..=8` Metal kernels.

use oxil_backend::{
    BackendError, ComputeBackend, HcDecodeWeights, HcPendingWrite, MlxBackend, MoeDecodeWeights,
    QuantArgs, Tensor, TensorShape,
};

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
    let q4 = QuantArgs {
        group_size: w.gs_routed,
        bits: 4,
        mode: "affine",
    };
    let q8s = QuantArgs {
        group_size: w.gs_shared,
        bits: 8,
        mode: "affine",
    };
    let q8g = QuantArgs {
        group_size: w.gs_gate,
        bits: 8,
        mode: "affine",
    };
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
#[allow(clippy::too_many_lines)]
fn metal_moe_verify_l8_matches_unfused_distinct_and_overlap() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (k, ne, ni, ns, n) = (512_usize, 256_usize, 512_usize, 512_usize, 128_usize);
    let router_w = make_tensor(&backend, ne * k, vec![ne, k], 71, false)?;
    let r_gu = backend.quantize_affine(
        &make_tensor(&backend, ne * 2 * ni * k, vec![ne, 2 * ni, k], 72, false)?,
        64,
        4,
    )?;
    let r_d = backend.quantize_affine(
        &make_tensor(&backend, ne * n * ni, vec![ne, n, ni], 73, false)?,
        64,
        4,
    )?;
    let sh_gu = backend.quantize_affine(
        &make_tensor(&backend, 2 * ns * k, vec![2 * ns, k], 74, false)?,
        128,
        8,
    )?;
    let sh_d = backend.quantize_affine(
        &make_tensor(&backend, n * ns, vec![n, ns], 75, false)?,
        128,
        8,
    )?;
    let sh_g = backend.quantize_affine(&make_tensor(&backend, k, vec![1, k], 76, false)?, 64, 8)?;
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

    for &seq_len in &[3_usize, 4, 5, 7, 8] {
        let x_dist = make_tensor(
            &backend,
            seq_len * k,
            vec![1, seq_len, k],
            80 + seq_len,
            false,
        )?;
        let fused = backend.moe_decode_fused(&x_dist, &weights)?;
        let ref_out = unfused_moe_ref(&backend, &x_dist, &weights)?;
        let diff = backend.rel_l2_diff(&fused, &ref_out)?;
        assert!(diff < 1e-5, "moe_verify L={seq_len} distinct rel_l2={diff}");
    }

    // Repeated pairs in L=8 force multi-token collisions (m in {2, 4, 8}) AND identical U=8!
    let x1 = make_tensor(&backend, k, vec![1, 1, k], 91, false)?;
    let x2 = make_tensor(&backend, k, vec![1, 1, k], 92, false)?;
    let pair = backend.concat2(&x1, &x2, 1)?;
    let quad = backend.concat2(&pair, &pair, 1)?;
    let oct = backend.concat2(&quad, &quad, 1)?;
    let fused_ov = backend.moe_decode_fused(&oct, &weights)?;
    let ref_ov = unfused_moe_ref(&backend, &oct, &weights)?;
    let diff_ov = backend.rel_l2_diff(&fused_ov, &ref_ov)?;
    assert!(diff_ov < 1e-5, "moe_verify L=8 overlap rel_l2={diff_ov}");

    let oct_same = backend.tile(&x1, &[1, 8, 1])?;
    let fused_same = backend.moe_decode_fused(&oct_same, &weights)?;
    let ref_same = unfused_moe_ref(&backend, &oct_same, &weights)?;
    let diff_same = backend.rel_l2_diff(&fused_same, &ref_same)?;
    assert!(
        diff_same < 1e-5,
        "moe_verify L=8 U=8 same rel_l2={diff_same}"
    );

    // BF16 parity check matching real Qwen4-35B-A3B runtime dtype!
    let rt_bf = backend.cast_bf16(&router_w)?;
    let r_gu_bf = backend.quantize_affine(
        &make_tensor(&backend, ne * 2 * ni * k, vec![ne, 2 * ni, k], 72, true)?,
        64,
        4,
    )?;
    let r_d_bf = backend.quantize_affine(
        &make_tensor(&backend, ne * n * ni, vec![ne, n, ni], 73, true)?,
        64,
        4,
    )?;
    let sh_gu_bf = backend.quantize_affine(
        &make_tensor(&backend, 2 * ns * k, vec![2 * ns, k], 74, true)?,
        128,
        8,
    )?;
    let sh_d_bf = backend.quantize_affine(
        &make_tensor(&backend, n * ns, vec![n, ns], 75, true)?,
        128,
        8,
    )?;
    let gate_bf =
        backend.quantize_affine(&make_tensor(&backend, k, vec![1, k], 76, true)?, 64, 8)?;
    let w_bf = MoeDecodeWeights {
        router_w: &rt_bf,
        router_quant: None,
        routed_gate_up_w: &r_gu_bf.weight,
        routed_gate_up_s: &r_gu_bf.scales,
        routed_gate_up_b: &r_gu_bf.biases,
        routed_down_w: &r_d_bf.weight,
        routed_down_s: &r_d_bf.scales,
        routed_down_b: &r_d_bf.biases,
        shared_gate_up_w: &sh_gu_bf.weight,
        shared_gate_up_s: &sh_gu_bf.scales,
        shared_gate_up_b: &sh_gu_bf.biases,
        shared_down_w: &sh_d_bf.weight,
        shared_down_s: &sh_d_bf.scales,
        shared_down_b: &sh_d_bf.biases,
        shared_gate_w: &gate_bf.weight,
        shared_gate_s: &gate_bf.scales,
        shared_gate_b: &gate_bf.biases,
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
    let x_bf = make_tensor(&backend, 8 * k, vec![1, 8, k], 95, true)?;
    let fused_bf = backend.moe_decode_fused(&x_bf, &w_bf)?;
    let ref_bf = unfused_moe_ref(&backend, &x_bf, &w_bf)?;
    let diff_bf = backend.rel_l2_diff(&fused_bf, &ref_bf)?;
    assert!(diff_bf < 1e-2, "moe_verify L=8 BF16 rel_l2={diff_bf}");

    // Strict L=8 vs 8x L=1 parity check (verifies SH_SPLIT=2 vs SEQ_L=2 SPLIT_HALVES exactness).
    let mut singles = Vec::with_capacity(8);
    for t in 0..8_i32 {
        let xt = backend.slice(
            &x_bf,
            &[0, t, 0],
            &[1, t + 1, i32::try_from(k).unwrap_or(512)],
        )?;
        singles.push(backend.moe_decode_fused(&xt, &w_bf)?);
    }
    let cat_l1 = backend.concat_many(&singles, 1)?;
    let l8_vs_l1 = backend.rel_l2_diff(&fused_bf, &cat_l1)?;
    assert_eq!(
        l8_vs_l1.to_bits(),
        0,
        "moe_decode_fused L=8 vs 8x L=1 BF16 mismatch: rel_l2={l8_vs_l1}"
    );
    Ok(())
}

#[test]
fn metal_hc_decode_l8_matches_unfused_fp32_and_bf16() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    for &(seq_len, h, bits, bf16, tol) in &[
        (4_usize, 512_usize, 8_i32, false, 1e-5_f32),
        (8, 2048, 8, true, 1e-2),
        (4, 512, 4, false, 1e-5),
        (8, 2048, 4, true, 1e-2),
    ] {
        let qargs = QuantArgs {
            group_size: 64,
            bits,
            mode: "affine",
        };
        let (r, hc) = (256_usize, 4_usize);
        let k = hc * h;
        let x = make_tensor(
            &backend,
            seq_len * k,
            vec![1, seq_len, k],
            101 + seq_len,
            bf16,
        )?;
        let pb = make_tensor(
            &backend,
            seq_len * h,
            vec![1, seq_len, h],
            102 + seq_len,
            bf16,
        )?;
        let pi = make_tensor(
            &backend,
            seq_len * hc,
            vec![1, seq_len, hc],
            103 + seq_len,
            bf16,
        )?;
        let nw = make_tensor(&backend, k, vec![k], 104 + seq_len, bf16)?;
        let dq = backend.quantize_affine(
            &make_tensor(&backend, (r + hc) * k, vec![r + hc, k], 105 + seq_len, bf16)?,
            64,
            bits,
        )?;
        let uq = backend.quantize_affine(
            &make_tensor(&backend, k * r, vec![k, r], 106 + seq_len, bf16)?,
            64,
            bits,
        )?;
        let weights = HcDecodeWeights {
            hc_norm: &nw,
            down_w: &dq.weight,
            down_s: &dq.scales,
            down_b: &dq.biases,
            up_w: &uq.weight,
            up_s: &uq.scales,
            up_b: &uq.biases,
            hidden_size: i32::try_from(h).map_err(|_| BackendError::InvalidShape("h".into()))?,
            lowrank_dim: 256,
            has_inject: true,
            eps: 1e-6,
            bits_down: bits,
            gs_down: 64,
            bits_up: bits,
            gs_up: 64,
        };
        let pw = HcPendingWrite {
            branch: &pb,
            injection_weights: &pi,
            emit_updated_hyper: true,
        };
        let out = backend.hc_decode_fused(&x, Some(&pw), &weights)?;
        let eh = backend.hc_inject(&x, &pb, &pi)?;
        let en = backend.zero_centered_rms_norm(&eh, &nw, weights.hidden_size, 1e-6)?;
        let ed = backend.quantized_matmul(&en, &dq.weight, &dq.scales, Some(&dq.biases), qargs)?;
        let (ea, ei) = backend.hc_down_silu_inject(&ed, 256, 4)?;
        let eu = backend.quantized_matmul(&ea, &uq.weight, &uq.scales, Some(&uq.biases), qargs)?;
        let em = backend.hc_mix_streams(&eu, &en, 4)?;
        assert!(backend.rel_l2_diff(&out.updated_hyper, &eh)? < tol);
        assert!(backend.rel_l2_diff(&out.injection_weights, &ei)? < tol);
        assert!(backend.rel_l2_diff(&out.mixed_input, &em)? < tol);

        // Strict L=4/8 vs sequential L=1 bit-exact parity (`kernels_hc_l8` vs `kernels_hc`).
        let mut s_mixed = Vec::with_capacity(seq_len);
        let mut s_inj = Vec::with_capacity(seq_len);
        let k_i32 = i32::try_from(k).unwrap_or(0);
        let h_i32 = i32::try_from(h).unwrap_or(0);
        for t in 0..i32::try_from(seq_len).unwrap_or(0) {
            let xt = backend.slice(&x, &[0, t, 0], &[1, t + 1, k_i32])?;
            let pbt = backend.slice(&pb, &[0, t, 0], &[1, t + 1, h_i32])?;
            let pit = backend.slice(&pi, &[0, t, 0], &[1, t + 1, 4])?;
            let pwt = HcPendingWrite {
                branch: &pbt,
                injection_weights: &pit,
                emit_updated_hyper: true,
            };
            let o1 = backend.hc_decode_fused(&xt, Some(&pwt), &weights)?;
            s_mixed.push(o1.mixed_input);
            s_inj.push(o1.injection_weights);
        }
        let cat_m = backend.concat_many(&s_mixed, 1)?;
        let cat_i = backend.concat_many(&s_inj, 1)?;
        let dm = backend.rel_l2_diff(&out.mixed_input, &cat_m)?;
        let di = backend.rel_l2_diff(&out.injection_weights, &cat_i)?;
        if bf16 {
            assert_eq!(
                dm.to_bits(),
                0,
                "hc_decode_fused L={seq_len} vs L=1 BF16 mixed mismatch (bits={bits}): {dm}"
            );
            assert_eq!(
                di.to_bits(),
                0,
                "hc_decode_fused L={seq_len} vs L=1 BF16 inj mismatch (bits={bits}): {di}"
            );
        } else {
            assert!(
                dm < 1e-6 && di < 1e-6,
                "hc_decode_fused L={seq_len} vs L=1 FP32 mismatch (bits={bits}): dm={dm} di={di}"
            );
        }
    }
    Ok(())
}

#[test]
fn metal_qmv_small_batch_matches_m1_qmv_exact_across_bitwidths() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let cases = [
        (8_usize, 259_usize, 2048_usize, 8_i32, 64_i32, true),
        (8, 256, 2048, 6, 64, true),
        (8, 256, 4096, 4, 64, true),
        (7, 131, 1024, 3, 64, true),
        (5, 128, 512, 2, 32, true),
        (3, 129, 1024, 5, 128, true),
        (8, 256, 2048, 8, 64, false),
        (4, 128, 1024, 4, 32, false),
    ];
    for (seq_len, n, k, bits, gs, bf16) in cases {
        let x = make_tensor(
            &backend,
            seq_len * k,
            vec![1, seq_len, k],
            500 + seq_len,
            bf16,
        )?;
        let w = make_tensor(
            &backend,
            n * k,
            vec![n, k],
            600 + usize::try_from(bits).unwrap_or(0),
            bf16,
        )?;
        let q = backend.quantize_affine(&w, gs, bits)?;
        let fast = backend.qmv_small_batch(&x, &q.weight, &q.scales, &q.biases, gs, bits)?;

        let qargs = QuantArgs {
            group_size: gs,
            bits,
            mode: "affine",
        };
        let mut m1_rows = Vec::with_capacity(seq_len);
        let k_i32 = i32::try_from(k).unwrap_or(0);
        for t in 0..i32::try_from(seq_len).unwrap_or(0) {
            let xt = backend.slice(&x, &[0, t, 0], &[1, t + 1, k_i32])?;
            m1_rows.push(backend.quantized_matmul(
                &xt,
                &q.weight,
                &q.scales,
                Some(&q.biases),
                qargs,
            )?);
        }
        let ref_m1 = backend.concat_many(&m1_rows, 1)?;
        let diff = backend.rel_l2_diff(&fast, &ref_m1)?;
        let tol = if bf16 { 1e-4 } else { 1e-5 };
        assert!(
            diff < tol,
            "qmv_small_batch L={seq_len} N={n} K={k} b={bits} gs={gs} bf16={bf16}: rel_l2={diff}"
        );
    }
    Ok(())
}

#[test]
fn metal_gdn_verify_multi_matches_mlx_exact_for_l1_l5_l8_and_partial_steps()
-> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let (hk, hv, dim) = (16_usize, 32_usize, 128_usize);
    for &(seq_len, steps, bf16, tol) in &[
        (1_usize, 1_i32, false, 1e-5_f32),
        (5, 5, false, 1e-5),
        (8, 8, false, 1e-5),
        (8, 8, true, 1e-2),
        (8, 3, false, 1e-5),
    ] {
        let q_t = make_tensor(
            &backend,
            seq_len * hk * dim,
            vec![1, seq_len, hk, dim],
            401,
            bf16,
        )?;
        let k_t = make_tensor(
            &backend,
            seq_len * hk * dim,
            vec![1, seq_len, hk, dim],
            402,
            bf16,
        )?;
        let v_t = make_tensor(
            &backend,
            seq_len * hv * dim,
            vec![1, seq_len, hv, dim],
            403,
            bf16,
        )?;
        let g_t = make_tensor(&backend, seq_len * hv, vec![1, seq_len, hv], 404, false)?;
        let beta = make_tensor(&backend, seq_len * hv, vec![1, seq_len, hv], 405, bf16)?;
        let s0 = make_tensor(&backend, hv * dim * dim, vec![1, hv, dim, dim], 406, false)?;

        let (fast_out, fast_s) =
            backend.gdn_verify_multi(&q_t, &k_t, &v_t, &g_t, &beta, Some(&s0), steps)?;
        let q_ref = backend.slice(&q_t, &[0, 0, 0, 0], &[1, steps, 16, 128])?;
        let k_ref = backend.slice(&k_t, &[0, 0, 0, 0], &[1, steps, 16, 128])?;
        let v_ref = backend.slice(&v_t, &[0, 0, 0, 0], &[1, steps, 32, 128])?;
        let g_ref = backend.slice(&g_t, &[0, 0, 0], &[1, steps, 32])?;
        let b_ref = backend.slice(&beta, &[0, 0, 0], &[1, steps, 32])?;
        let ref_step =
            backend.gated_delta_update(&q_ref, &k_ref, &v_ref, &g_ref, &b_ref, Some(&s0))?;

        let do_out = backend.rel_l2_diff(&fast_out, &ref_step.output)?;
        let do_st = backend.rel_l2_diff(&fast_s, &ref_step.next_state)?;
        assert!(
            do_out < tol && do_st < tol,
            "gdn_verify_multi L={seq_len} steps={steps} bf16={bf16}: out={do_out} st={do_st}"
        );
    }
    Ok(())
}
