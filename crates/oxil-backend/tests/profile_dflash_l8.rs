//! Isolated GPU per-operator millisecond breakdown for `Qwen4-35B-A3B` `DFlash2` (`L = 8`).

use std::time::Instant;

use oxil_backend::{
    BackendError, ComputeBackend, HcDecodeWeights, HcPendingWrite, MlxBackend, MoeDecodeWeights,
    QuantArgs, QuantizedAffine, TensorShape,
};

fn quant_zeros(
    b: &MlxBackend,
    shape: &[i32],
    gs: i32,
    bits: i32,
) -> Result<QuantizedAffine, BackendError> {
    let w = b.cast_bf16(&b.zeros_f32(shape)?)?;
    let q = b.quantize_affine(&w, gs, bits)?;
    let mut e = b.eval_batch();
    e.push(&q.weight);
    e.push(&q.scales);
    e.push(&q.biases);
    e.eval()?;
    Ok(q)
}

fn qmm(
    b: &MlxBackend,
    x: &oxil_backend::Tensor,
    w: &QuantizedAffine,
    q: QuantArgs<'_>,
) -> Result<oxil_backend::Tensor, BackendError> {
    b.quantized_matmul(x, &w.weight, &w.scales, Some(&w.biases), q)
}

const fn qaf(group_size: i32, bits: i32) -> QuantArgs<'static> {
    QuantArgs {
        group_size,
        bits,
        mode: "affine",
    }
}

#[test]
#[ignore = "GPU per-operator breakdown for Qwen4-35B-A3B DFlash2 L=8 verify & draft"]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn profile_qwen4_dflash_l8_breakdown() -> Result<(), BackendError> {
    let b = oxil_backend::require_metal_backend!();
    let (q8, q6, q4) = (qaf(64, 8), qaf(64, 6), qaf(64, 4));

    // 1. lm_head Q6 [248320, 2048] at L=7 (draft) and L=8 (verify) + topk(16)
    let lm = quant_zeros(&b, &[248_320, 2048], 64, 6)?;
    let xw = b.cast_bf16(&b.zeros_f32(&[1, 8, 2048])?)?;
    for _ in 0..10 {
        b.eval(&qmm(&b, &xw, &lm, q6)?)?;
    }
    b.synchronize()?;
    for &l in &[7i32, 8] {
        let x = b.cast_bf16(&b.zeros_f32(&[1, l, 2048])?)?;
        let t0 = Instant::now();
        for _ in 0..10 {
            b.eval(&qmm(&b, &x, &lm, q6)?)?;
        }
        b.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 100.0;
        eprintln!(
            "1x lm_head Q6 (MLX) L={l}: {ms:6.2} ms  ({:.0} GB/s)",
            0.413 / (ms / 1000.0)
        );
        if l == 7 {
            let logits = qmm(&b, &x, &lm, q6)?;
            b.eval(&logits)?;
            b.synchronize()?;
            let tt = Instant::now();
            for _ in 0..10 {
                let idx = b.topk_indices(&logits, 16)?;
                let vals = b.take_along_axis(&logits, &idx, -1)?;
                let mut ev = b.eval_batch();
                ev.push(&idx);
                ev.push(&vals);
                ev.eval()?;
            }
            b.synchronize()?;
            eprintln!(
                "1x topk_indices(16) on [1,7,248320]: {:6.2} ms",
                tt.elapsed().as_secs_f64() * 100.0
            );
        }
    }
    drop(lm);
    b.clear_cache();

    // 2. 30x GDN in+out Q8 at L=8 + 30x gated_delta_update at L=8
    let mut g_in = Vec::new();
    let mut g_out = Vec::new();
    for _ in 0..6 {
        g_in.push(quant_zeros(&b, &[12_352, 2048], 64, 8)?);
        g_out.push(quant_zeros(&b, &[2048, 4096], 64, 8)?);
    }
    let xi = b.cast_bf16(&b.zeros_f32(&[1, 8, 2048])?)?;
    let xo = b.cast_bf16(&b.zeros_f32(&[1, 8, 4096])?)?;
    let w_in = qmm(&b, &xi, &g_in[0], q8)?;
    let w_out = qmm(&b, &xo, &g_out[0], q8)?;
    let mut wb = b.eval_batch();
    wb.push(&w_in);
    wb.push(&w_out);
    wb.eval()?;
    b.synchronize()?;
    let t0 = Instant::now();
    let mut batch = b.eval_batch();
    let mut keep = Vec::with_capacity(60);
    for i in 0..30 {
        let y1 = qmm(&b, &xi, &g_in[i % 6], q8)?;
        batch.push(&y1);
        keep.push(y1);
    }
    batch.eval()?;
    b.synchronize()?;
    let ms_in = t0.elapsed().as_secs_f64() * 1000.0;
    let t0o = Instant::now();
    let mut batch_o = b.eval_batch();
    for i in 0..30 {
        let y2 = qmm(&b, &xo, &g_out[i % 6], q8)?;
        batch_o.push(&y2);
        keep.push(y2);
    }
    batch_o.eval()?;
    b.synchronize()?;
    let ms_out = t0o.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "30x GDN Q8 L=8 (MLX): in={ms_in:5.2} ms ({:.0} GB/s), out={ms_out:5.2} ms ({:.0} GB/s), total={:5.2} ms",
        0.807 / (ms_in / 1000.0),
        0.268 / (ms_out / 1000.0),
        ms_in + ms_out
    );
    drop((keep, g_in, g_out));

    let q_g = b.cast_bf16(&b.zeros_f32(&[1, 8, 16, 128])?)?;
    let k_g = b.cast_bf16(&b.zeros_f32(&[1, 8, 16, 128])?)?;
    let v_g = b.cast_bf16(&b.zeros_f32(&[1, 8, 32, 128])?)?;
    let g_d = b.zeros_f32(&[1, 8, 32])?;
    let beta_g = b.cast_bf16(&b.zeros_f32(&[1, 8, 32])?)?;
    let st0 = b.zeros_f32(&[1, 32, 128, 128])?;
    let _ = b.gated_delta_update(&q_g, &k_g, &v_g, &g_d, &beta_g, Some(&st0))?;
    b.synchronize()?;
    let tg = Instant::now();
    let mut gkeep = Vec::with_capacity(30);
    let mut gb = b.eval_batch();
    for _ in 0..30 {
        let out = b.gated_delta_update(&q_g, &k_g, &v_g, &g_d, &beta_g, Some(&st0))?;
        gb.push(&out.output);
        gb.push(&out.next_state);
        gkeep.push(out);
    }
    gb.eval()?;
    b.synchronize()?;
    eprintln!(
        "30x GDN gated_delta_update L=8: {:6.2} ms",
        tg.elapsed().as_secs_f64() * 1000.0
    );
    drop(gkeep);
    let _ = b.gdn_verify_multi(&q_g, &k_g, &v_g, &g_d, &beta_g, Some(&st0), 8)?;
    b.synchronize()?;
    let tg2 = Instant::now();
    let mut gkeep2 = Vec::with_capacity(30);
    let mut gb2 = b.eval_batch();
    for _ in 0..30 {
        let (o, s) = b.gdn_verify_multi(&q_g, &k_g, &v_g, &g_d, &beta_g, Some(&st0), 8)?;
        gb2.push(&o);
        gb2.push(&s);
        gkeep2.push((o, s));
    }
    gb2.eval()?;
    b.synchronize()?;
    eprintln!(
        "30x GDN gdn_verify_multi (oxil) L=8: {:6.2} ms",
        tg2.elapsed().as_secs_f64() * 1000.0
    );
    drop(gkeep2);
    b.clear_cache();

    // 3. 10x QSA Q8 (qkv_idx + o_proj) L=8
    let (mut qa, mut qo) = (Vec::new(), Vec::new());
    for _ in 0..5 {
        qa.push(quant_zeros(&b, &[9_856, 2048], 64, 8)?);
        qo.push(quant_zeros(&b, &[2048, 4096], 64, 8)?);
    }
    let tq = Instant::now();
    let mut qb = b.eval_batch();
    let mut qk = Vec::with_capacity(20);
    for i in 0..10 {
        let y1 = qmm(&b, &xi, &qa[i % 5], q8)?;
        let y2 = qmm(&b, &xo, &qo[i % 5], q8)?;
        qb.push(&y1);
        qb.push(&y2);
        qk.push(y1);
        qk.push(y2);
    }
    qb.eval()?;
    b.synchronize()?;
    eprintln!(
        "10x QSA Q8 (qkv+o) L=8: {:6.2} ms",
        tq.elapsed().as_secs_f64() * 1000.0
    );
    drop((qk, qa, qo));
    b.clear_cache();

    // 4. 80x HC L=8: hc_decode_fused (grid_z=4) vs prepare_with_inject (L=8 GEMM)
    let (mut hd, mut hu) = (Vec::new(), Vec::new());
    for _ in 0..8 {
        hd.push(quant_zeros(&b, &[260, 8192], 64, 8)?);
        hu.push(quant_zeros(&b, &[8192, 256], 64, 8)?);
    }
    let hc_norm = b.cast_bf16(&b.zeros_f32(&[8192])?)?;
    let hy = b.cast_bf16(&b.zeros_f32(&[1, 8, 8192])?)?;
    let br = b.cast_bf16(&b.zeros_f32(&[1, 8, 2048])?)?;
    let ij = b.cast_bf16(&b.zeros_f32(&[1, 8, 4])?)?;
    let pw = HcPendingWrite {
        branch: &br,
        injection_weights: &ij,
        emit_updated_hyper: true,
    };
    let hcw = |i: usize| HcDecodeWeights {
        hc_norm: &hc_norm,
        down_w: &hd[i].weight,
        down_s: &hd[i].scales,
        down_b: &hd[i].biases,
        up_w: &hu[i].weight,
        up_s: &hu[i].scales,
        up_b: &hu[i].biases,
        hidden_size: 2048,
        lowrank_dim: 256,
        has_inject: true,
        eps: 1e-6,
        bits_down: 8,
        gs_down: 64,
        bits_up: 8,
        gs_up: 64,
    };
    let w_h = b.hc_decode_fused(&hy, Some(&pw), &hcw(0))?;
    b.eval(&w_h.mixed_input)?;
    b.synchronize()?;
    let th1 = Instant::now();
    let mut cur = hy.clone();
    let mut h1_batch = b.eval_batch();
    let mut h1_keep = Vec::with_capacity(80);
    for i in 0..80 {
        let out = b.hc_decode_fused(&cur, Some(&pw), &hcw(i % 8))?;
        h1_batch.push(&out.mixed_input);
        h1_batch.push(&out.injection_weights);
        h1_keep.push(out.mixed_input);
        h1_keep.push(out.injection_weights);
        cur = out.updated_hyper;
    }
    h1_batch.push(&cur);
    h1_batch.eval()?;
    b.synchronize()?;
    drop(h1_keep);
    eprintln!(
        "80x HC hc_decode_fused L=8 (full): {:6.2} ms",
        th1.elapsed().as_secs_f64() * 1e3
    );
    // Warm up prepare_with_inject shaders before timing and evaluate BOTH upd + mix!
    let (u0, n0) = b.hc_inject_and_norm(&hy, &br, &ij, &hc_norm, 1e-6)?;
    let r0 = qmm(&b, &n0, &hd[0], q8)?;
    let (m0, _) = b.hc_down_silu_inject(&r0, 256, 4)?;
    let up0 = qmm(&b, &m0, &hu[0], q8)?;
    let mx0 = b.hc_mix_streams(&up0, &n0, 4)?;
    let mut ew = b.eval_batch();
    ew.push(&u0);
    ew.push(&mx0);
    ew.eval()?;
    b.synchronize()?;
    let th2 = Instant::now();
    let mut cur2 = hy.clone();
    let mut ref_batch = b.eval_batch();
    let mut ref_keep = Vec::with_capacity(80);
    for i in 0..80 {
        let (upd, norm) = b.hc_inject_and_norm(&cur2, &br, &ij, &hc_norm, 1e-6)?;
        let raw_d = qmm(&b, &norm, &hd[i % 8], q8)?;
        let (mix, _) = b.hc_down_silu_inject(&raw_d, 256, 4)?;
        let up = qmm(&b, &mix, &hu[i % 8], q8)?;
        let mx = b.hc_mix_streams(&up, &norm, 4)?;
        ref_batch.push(&mx);
        ref_keep.push(mx);
        cur2 = upd;
    }
    ref_batch.push(&cur2);
    ref_batch.eval()?;
    b.synchronize()?;
    drop(ref_keep);
    eprintln!(
        "80x HC prepare_with_inject L=8 (warmed+full): {:6.2} ms",
        th2.elapsed().as_secs_f64() * 1e3
    );
    drop((hd, hu));
    b.clear_cache();

    // 5. 40x MoE L=8: moe_decode_fused vs grouped gather_qmm(sorted=true) vs unsorted gather_qmm
    // Varied non-zero router weights + xi produce ~44 unique experts across 8 tokens (realistic!).
    let rt_data: Vec<f32> = (0..(256 * 2048))
        .map(|i| (((i * 29 + 13) % 97) as f32 - 48.0) * 0.01)
        .collect();
    let rt = b.cast_bf16(&b.tensor_from_f32(&rt_data, &TensorShape::new(vec![256, 2048]))?)?;
    let xi_m_data: Vec<f32> = (0..(8 * 2048))
        .map(|i| (((i * 31 + (i / 2048) * 19 + 7) % 101) as f32 - 50.0) * 0.02)
        .collect();
    let xi_m = b.cast_bf16(&b.tensor_from_f32(&xi_m_data, &TensorShape::new(vec![1, 8, 2048]))?)?;
    let rgu = quant_zeros(&b, &[256, 1024, 2048], 64, 4)?;
    let rdn = quant_zeros(&b, &[256, 2048, 512], 64, 4)?;
    let sgu = quant_zeros(&b, &[1024, 2048], 128, 8)?;
    let sdn = quant_zeros(&b, &[2048, 512], 128, 8)?;
    let sg = quant_zeros(&b, &[1, 2048], 64, 8)?;
    let q8_128 = qaf(128, 8);
    let idx_data: Vec<i32> = (0_i32..64).map(|i| (i * 7 + (i / 8) * 3) % 48).collect();
    let indices = b.tensor_from_i32(&idx_data, &TensorShape::new(vec![1, 8, 8]))?;
    let scores =
        b.cast_bf16(&b.tensor_from_f32(&[0.125; 64], &TensorShape::new(vec![1, 8, 8]))?)?;
    let mw = MoeDecodeWeights {
        router_w: &rt,
        router_quant: None,
        routed_gate_up_w: &rgu.weight,
        routed_gate_up_s: &rgu.scales,
        routed_gate_up_b: &rgu.biases,
        routed_down_w: &rdn.weight,
        routed_down_s: &rdn.scales,
        routed_down_b: &rdn.biases,
        shared_gate_up_w: &sgu.weight,
        shared_gate_up_s: &sgu.scales,
        shared_gate_up_b: &sgu.biases,
        shared_down_w: &sdn.weight,
        shared_down_s: &sdn.scales,
        shared_down_b: &sdn.biases,
        shared_gate_w: &sg.weight,
        shared_gate_s: &sg.scales,
        shared_gate_b: &sg.biases,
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

    let wm = b.moe_decode_fused(&xi_m, &mw)?;
    b.eval(&wm)?;
    b.synchronize()?;
    let tm1 = Instant::now();
    let mut x1 = xi_m.clone();
    for _ in 0..40 {
        x1 = b.moe_decode_fused(&x1, &mw)?;
    }
    b.eval(&x1)?;
    b.synchronize()?;
    eprintln!(
        "40x MoE moe_decode_fused (L=8 dedup) L=8: {:6.2} ms",
        tm1.elapsed().as_secs_f64() * 1000.0
    );

    let tm2 = Instant::now();
    let mut x2 = xi;
    for _ in 0..40 {
        let sh_gu = qmm(&b, &x2, &sgu, q8_128)?;
        let sh_act = b.swiglu_split(&sh_gu)?;
        let sh_out = qmm(&b, &sh_act, &sdn, q8_128)?;
        let sh_gate = qmm(&b, &x2, &sg, q8)?;
        let (sx, si, inv) = b.moe_sort_tokens_with_inv(&x2, &indices)?;
        let rt_gu = b.gather_qmm(
            &sx,
            &rgu.weight,
            &rgu.scales,
            Some(&rgu.biases),
            &si,
            q4,
            true,
        )?;
        let rt_act = b.swiglu_split(&rt_gu)?;
        let rt_dn = b.gather_qmm(
            &rt_act,
            &rdn.weight,
            &rdn.scales,
            Some(&rdn.biases),
            &si,
            q4,
            true,
        )?;
        x2 = b.moe_unsort_combine_prefill(&rt_dn, &inv, &scores, &sh_out, &sh_gate)?;
    }
    b.eval(&x2)?;
    b.synchronize()?;
    eprintln!(
        "40x MoE grouped gather_qmm(sorted=true) L=8: {:6.2} ms",
        tm2.elapsed().as_secs_f64() * 1000.0
    );

    Ok(())
}
