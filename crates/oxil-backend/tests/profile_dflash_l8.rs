//! Isolated GPU per-operator millisecond breakdown for `Qwen4-35B-A3B` `DFlash2` (`L = 8`).
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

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
        let yw_qmv = b.qmv_small_batch(&x, &lm.weight, &lm.scales, &lm.biases, 64, 6)?;
        b.eval(&yw_qmv)?;
        b.synchronize()?;
        let t_qmv = Instant::now();
        for _ in 0..10 {
            b.eval(&b.qmv_small_batch(&x, &lm.weight, &lm.scales, &lm.biases, 64, 6)?)?;
        }
        b.synchronize()?;
        let ms_qmv = t_qmv.elapsed().as_secs_f64() * 100.0;
        eprintln!(
            "1x lm_head Q6 (qmv_small_batch) L={l}: {ms_qmv:6.2} ms  ({:.0} GB/s)",
            0.413 / (ms_qmv / 1000.0)
        );
        if l == 7 {
            let yn = b.qmv_small_batch_narrow_vocab(
                &x, &lm.weight, &lm.scales, &lm.biases, 64, 6, 95_744, 248_000, 320,
            )?;
            b.eval(&yn)?;
            b.synchronize()?;
            let tn = Instant::now();
            for _ in 0..10 {
                b.eval(&b.qmv_small_batch_narrow_vocab(
                    &x, &lm.weight, &lm.scales, &lm.biases, 64, 6, 95_744, 248_000, 320,
                )?)?;
            }
            b.synchronize()?;
            let ms_n = tn.elapsed().as_secs_f64() * 100.0;
            eprintln!(
                "1x lm_head Q6 (narrow 96K qmv) L=7: {ms_n:6.2} ms  ({:.0} GB/s)",
                0.160 / (ms_n / 1000.0)
            );
        }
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
    let yw1 = b.qmv_small_batch(
        &xi,
        &g_in[0].weight,
        &g_in[0].scales,
        &g_in[0].biases,
        64,
        8,
    )?;
    let yw2 = b.qmv_small_batch(
        &xo,
        &g_out[0].weight,
        &g_out[0].scales,
        &g_out[0].biases,
        64,
        8,
    )?;
    let mut wbq = b.eval_batch();
    wbq.push(&yw1);
    wbq.push(&yw2);
    wbq.eval()?;
    b.synchronize()?;
    let t0q = Instant::now();
    let mut bqi = b.eval_batch();
    let mut keepq = Vec::with_capacity(60);
    for i in 0..30 {
        let y1 = b.qmv_small_batch(
            &xi,
            &g_in[i % 6].weight,
            &g_in[i % 6].scales,
            &g_in[i % 6].biases,
            64,
            8,
        )?;
        bqi.push(&y1);
        keepq.push(y1);
    }
    bqi.eval()?;
    b.synchronize()?;
    let ms_qin = t0q.elapsed().as_secs_f64() * 1000.0;
    let t0qo = Instant::now();
    let mut bqo = b.eval_batch();
    for i in 0..30 {
        let y2 = b.qmv_small_batch(
            &xo,
            &g_out[i % 6].weight,
            &g_out[i % 6].scales,
            &g_out[i % 6].biases,
            64,
            8,
        )?;
        bqo.push(&y2);
        keepq.push(y2);
    }
    bqo.eval()?;
    b.synchronize()?;
    let ms_qout = t0qo.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "30x GDN Q8 L=8 (qmv_small_batch): in={ms_qin:5.2} ms ({:.0} GB/s), out={ms_qout:5.2} ms ({:.0} GB/s), total={:5.2} ms",
        0.807 / (ms_qin / 1000.0),
        0.268 / (ms_qout / 1000.0),
        ms_qin + ms_qout
    );
    drop((keep, keepq, g_in, g_out));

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
    let (wo_g, ws_g) = b.gdn_verify_multi(&q_g, &k_g, &v_g, &g_d, &beta_g, Some(&st0), 8)?;
    let mut wg = b.eval_batch();
    wg.push(&wo_g);
    wg.push(&ws_g);
    wg.eval()?;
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
    let mut m_batch = b.eval_batch();
    let mut m_keep = Vec::with_capacity(40);
    for _ in 0..40 {
        let out = b.moe_decode_fused(&xi_m, &mw)?;
        m_batch.push(&out);
        m_keep.push(out);
    }
    m_batch.eval()?;
    b.synchronize()?;
    drop(m_keep);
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

    // Breakdown of 40x MoE grouped gather_qmm(sorted=true) L=8:
    let (sx0, si0, inv0) = b.moe_sort_tokens_with_inv(&xi_m, &indices)?;
    let rgu0 = b.gather_qmm(
        &sx0,
        &rgu.weight,
        &rgu.scales,
        Some(&rgu.biases),
        &si0,
        q4,
        true,
    )?;
    let ract0 = b.swiglu_split(&rgu0)?;
    let rdn0 = b.gather_qmm(
        &ract0,
        &rdn.weight,
        &rdn.scales,
        Some(&rdn.biases),
        &si0,
        q4,
        true,
    )?;
    let mut ew_m = b.eval_batch();
    ew_m.push(&sx0);
    ew_m.push(&si0);
    ew_m.push(&inv0);
    ew_m.push(&rgu0);
    ew_m.push(&ract0);
    ew_m.push(&rdn0);
    ew_m.eval()?;
    b.synchronize()?;

    let ts = Instant::now();
    let mut bs = b.eval_batch();
    let mut ks = Vec::with_capacity(40);
    for _ in 0..40 {
        let (a, c, d) = b.moe_sort_tokens_with_inv(&xi_m, &indices)?;
        bs.push(&a);
        bs.push(&c);
        bs.push(&d);
        ks.push((a, c, d));
    }
    bs.eval()?;
    b.synchronize()?;
    eprintln!(
        "  -> 40x moe_sort_tokens_with_inv: {:6.2} ms",
        ts.elapsed().as_secs_f64() * 1e3
    );
    drop(ks);

    let tgu = Instant::now();
    let mut bgu = b.eval_batch();
    let mut kgu = Vec::with_capacity(40);
    for _ in 0..40 {
        let y = b.gather_qmm(
            &sx0,
            &rgu.weight,
            &rgu.scales,
            Some(&rgu.biases),
            &si0,
            q4,
            true,
        )?;
        bgu.push(&y);
        kgu.push(y);
    }
    bgu.eval()?;
    b.synchronize()?;
    eprintln!(
        "  -> 40x gather_qmm gate_up(sorted=true): {:6.2} ms",
        tgu.elapsed().as_secs_f64() * 1e3
    );
    drop(kgu);

    let tdn = Instant::now();
    let mut bdn = b.eval_batch();
    let mut kdn = Vec::with_capacity(40);
    for _ in 0..40 {
        let y = b.gather_qmm(
            &ract0,
            &rdn.weight,
            &rdn.scales,
            Some(&rdn.biases),
            &si0,
            q4,
            true,
        )?;
        bdn.push(&y);
        kdn.push(y);
    }
    bdn.eval()?;
    b.synchronize()?;
    eprintln!(
        "  -> 40x gather_qmm down(sorted=true): {:6.2} ms",
        tdn.elapsed().as_secs_f64() * 1e3
    );
    drop(kdn);

    let tgu_u = Instant::now();
    let mut bguu = b.eval_batch();
    let mut kguu = Vec::with_capacity(40);
    let x_exp = b.expand_dims(&b.expand_dims(&xi_m, -2)?, -3)?;
    for _ in 0..40 {
        let y = b.gather_qmm(
            &x_exp,
            &rgu.weight,
            &rgu.scales,
            Some(&rgu.biases),
            &indices,
            q4,
            false,
        )?;
        bguu.push(&y);
        kguu.push(y);
    }
    bguu.eval()?;
    b.synchronize()?;
    eprintln!(
        "  -> 40x gather_qmm gate_up(sorted=FALSE): {:6.2} ms",
        tgu_u.elapsed().as_secs_f64() * 1e3
    );
    drop(kguu);

    Ok(())
}

#[test]
#[ignore = "check MLX quantized_matmul L=2..8 vs L=1 parity on libmlx 0.32.5"]
fn check_mlx_qmm_l8_vs_l1_parity() -> Result<(), BackendError> {
    let b = oxil_backend::require_metal_backend!();
    let cases = [
        (8_usize, 259_usize, 2048_usize, 8_i32, 64_i32, true),
        (8, 256, 2048, 6, 64, true),
        (8, 256, 4096, 4, 64, true),
        (8, 12_352, 2048, 8, 64, true),
        (7, 131, 1024, 3, 64, true),
        (5, 128, 512, 2, 32, true),
        (3, 129, 1024, 5, 128, true),
        (8, 256, 2048, 8, 64, false),
        (9, 256, 2048, 8, 64, true),
    ];
    for (l, n, k, bits, gs, bf16) in cases {
        let x_v: Vec<f32> = (0..l * k)
            .map(|i| (((i * 31 + 7) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let w_v: Vec<f32> = (0..n * k)
            .map(|i| (((i * 29 + 13) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let x0 = b.tensor_from_f32(&x_v, &TensorShape::new(vec![1, l, k]))?;
        let w0 = b.tensor_from_f32(&w_v, &TensorShape::new(vec![n, k]))?;
        let x = if bf16 { b.cast_bf16(&x0)? } else { x0 };
        let w = if bf16 { b.cast_bf16(&w0)? } else { w0 };
        let q = b.quantize_affine(&w, gs, bits)?;
        let qargs = qaf(gs, bits);
        let fast = qmm(&b, &x, &q, qargs)?;
        let mut rows = Vec::with_capacity(l);
        for t in 0..l as i32 {
            let xt = b.slice(&x, &[0, t, 0], &[1, t + 1, k as i32])?;
            rows.push(qmm(&b, &xt, &q, qargs)?);
        }
        let ref_m1 = b.concat_many(&rows, 1)?;
        let diff = b.rel_l2_diff(&fast, &ref_m1)?;
        eprintln!(
            "MLX qmm L={l} N={n} K={k} b={bits} gs={gs} bf16={bf16} vs L=1: rel_l2={diff:.6e}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "profile 10x QSA score + topk + TQ4 sparse attn at 38.5K ctx L=8"]
fn profile_38k_qsa_tq4_l8() -> Result<(), BackendError> {
    let b = oxil_backend::require_metal_backend!();
    let (key_len, n_blk, l_q) = (38_560_usize, 9_640_usize, 8_usize);
    let q_idx = b.cast_bf16(&b.zeros_f32(&[1, 4, l_q as i32, 128])?)?;
    let k_pool = b.cast_bf16(&b.zeros_f32(&[1, 1, n_blk as i32, 128])?)?;
    let q_att = b.cast_bf16(&b.zeros_f32(&[1, 32, l_q as i32, 256])?)?;
    let k_raw = b.cast_bf16(&b.zeros_f32(&[1, 4, key_len as i32, 256])?)?;
    let k_tq = b.tq4_pack(&k_raw, 0)?;
    let v_tq = b.tq4_pack(&k_raw, 0)?;
    let past = (key_len - l_q) as i32;
    let scale = 1.0_f32 / 16.0_f32;
    // Warm up
    let blks0 = b.qsa_select_topk_blocks(&q_idx, &k_pool, n_blk as i32, past, 4, 512)?;
    let out0 = b.qsa_tq4_attention(&q_att, &k_tq, &v_tq, Some(&blks0), past, 4, scale)?;
    b.eval(&out0)?;
    b.synchronize()?;

    let t1 = Instant::now();
    let mut eb1 = b.eval_batch();
    let mut k1 = Vec::with_capacity(10);
    for _ in 0..10 {
        let bl = b.qsa_select_topk_blocks(&q_idx, &k_pool, n_blk as i32, past, 4, 512)?;
        eb1.push(&bl);
        k1.push(bl);
    }
    eb1.eval()?;
    b.synchronize()?;
    eprintln!(
        "10x QSA score+topk @ 38.5K L=8: {:6.2} ms",
        t1.elapsed().as_secs_f64() * 1e3
    );

    // Realistic 90%-overlap top-512 blocks (adjacent queries share ~460 of 512 blocks).
    let mut blk_v = Vec::with_capacity(l_q * 512);
    for q in 0..l_q {
        let mut row: Vec<i32> = (0..512)
            .map(|i| {
                if i < 460 {
                    ((i * 17) % (n_blk - 1)) as i32
                } else {
                    ((i * 17 + q * 3 + 1) % (n_blk - 1)) as i32
                }
            })
            .collect();
        row.sort_unstable();
        row.dedup();
        let mut next = 0_i32;
        while row.len() < 512 {
            if !row.contains(&next) {
                row.push(next);
            }
            next += 1;
        }
        row.sort_unstable();
        blk_v.extend_from_slice(&row);
    }
    let blks_real = b.tensor_from_i32(&blk_v, &TensorShape::new(vec![l_q, 512]))?;
    b.eval(&blks_real)?;
    let t2 = Instant::now();
    let mut eb2 = b.eval_batch();
    let mut k2 = Vec::with_capacity(10);
    for _ in 0..10 {
        let o = b.qsa_tq4_attention(&q_att, &k_tq, &v_tq, Some(&blks_real), past, 4, scale)?;
        eb2.push(&o);
        k2.push(o);
    }
    eb2.eval()?;
    b.synchronize()?;
    eprintln!(
        "10x TQ4 sparse attn @ 38.5K L=8 (90% overlap): {:6.2} ms",
        t2.elapsed().as_secs_f64() * 1e3
    );

    // Worst-case 0% overlap (disjoint top-512 blocks per query).
    let mut blk_d = Vec::with_capacity(l_q * 512);
    for q in 0..l_q {
        let mut row: Vec<i32> = (0..512)
            .map(|i| ((i * 17 + q * 4) % (n_blk - 1)) as i32)
            .collect();
        row.sort_unstable();
        blk_d.extend_from_slice(&row);
    }
    let blks_disj = b.tensor_from_i32(&blk_d, &TensorShape::new(vec![l_q, 512]))?;
    b.eval(&blks_disj)?;
    let t3 = Instant::now();
    let mut eb3 = b.eval_batch();
    let mut k3 = Vec::with_capacity(10);
    for _ in 0..10 {
        let o = b.qsa_tq4_attention(&q_att, &k_tq, &v_tq, Some(&blks_disj), past, 4, scale)?;
        eb3.push(&o);
        k3.push(o);
    }
    eb3.eval()?;
    b.synchronize()?;
    eprintln!(
        "10x TQ4 sparse attn @ 38.5K L=8 (0% overlap):  {:6.2} ms",
        t3.elapsed().as_secs_f64() * 1e3
    );

    // Also measure L=1 (kTq4AttnP1Src) and L=4 (kTq4AttnP1Src x4) for direct roofline comparison!
    let q_att4 = b.cast_bf16(&b.zeros_f32(&[1, 32, 4, 256])?)?;
    let blks4 = b.slice(&blks_real, &[0, 0], &[4, 512])?;
    let o4w = b.qsa_tq4_attention(&q_att4, &k_tq, &v_tq, Some(&blks4), past, 4, scale)?;
    b.eval(&o4w)?;
    b.synchronize()?;
    let t4 = Instant::now();
    let mut eb4 = b.eval_batch();
    let mut k4 = Vec::with_capacity(10);
    for _ in 0..10 {
        let o = b.qsa_tq4_attention(&q_att4, &k_tq, &v_tq, Some(&blks4), past, 4, scale)?;
        eb4.push(&o);
        k4.push(o);
    }
    eb4.eval()?;
    b.synchronize()?;
    eprintln!(
        "10x TQ4 sparse attn @ 38.5K L=4 (P1 non-union):{:6.2} ms",
        t4.elapsed().as_secs_f64() * 1e3
    );

    // Also measure existing MMA TQ4 kernel (triggered at L=9 -> 36 TGs!)
    let q_att9 = b.cast_bf16(&b.zeros_f32(&[1, 32, 9, 256])?)?;
    let blks9 = b.concat2(&blks_real, &b.slice(&blks_real, &[0, 0], &[1, 512])?, 0)?;
    let o9w = b.qsa_tq4_attention(&q_att9, &k_tq, &v_tq, Some(&blks9), past, 4, scale)?;
    b.eval(&o9w)?;
    b.synchronize()?;
    let t5 = Instant::now();
    let mut eb5 = b.eval_batch();
    let mut k5 = Vec::with_capacity(10);
    for _ in 0..10 {
        let o = b.qsa_tq4_attention(&q_att9, &k_tq, &v_tq, Some(&blks9), past, 4, scale)?;
        eb5.push(&o);
        k5.push(o);
    }
    eb5.eval()?;
    b.synchronize()?;
    eprintln!(
        "10x TQ4 sparse attn @ 38.5K L=9 (MMA BK=16):   {:6.2} ms",
        t5.elapsed().as_secs_f64() * 1e3
    );
    drop((k1, k2, k3, k4, k5));
    Ok(())
}

fn to_f16(b: &MlxBackend, t: &oxil_backend::Tensor) -> Result<oxil_backend::Tensor, BackendError> {
    let f16_ref = b.tensor_from_raw_bytes(
        &[0u8; 2],
        &TensorShape::new(vec![1]),
        oxil_backend::RawDType::F16,
    )?;
    b.cast_like(t, &f16_ref)
}

fn quant_zeros_f16(
    b: &MlxBackend,
    shape: &[i32],
    gs: i32,
    bits: i32,
) -> Result<QuantizedAffine, BackendError> {
    let w = to_f16(b, &b.zeros_f32(shape)?)?;
    let q = b.quantize_affine(&w, gs, bits)?;
    let mut e = b.eval_batch();
    e.push(&q.weight);
    e.push(&q.scales);
    e.push(&q.biases);
    e.eval()?;
    Ok(q)
}

#[test]
#[ignore = "Exact Swift-Qwen4-35B-A3B-MLX-4bit (F16 + Q4) L=8 component breakdown"]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn profile_swift_q4_f16_l8() -> Result<(), BackendError> {
    let b = oxil_backend::require_metal_backend!();
    let (q4, q8) = (qaf(64, 4), qaf(64, 8));

    // 1. lm_head Q4 F16 [248320, 2048] L=8 and narrow 96K L=7
    let lm = quant_zeros_f16(&b, &[248_320, 2048], 64, 4)?;
    let x8 = to_f16(&b, &b.zeros_f32(&[1, 8, 2048])?)?;
    let x7 = to_f16(&b, &b.zeros_f32(&[1, 7, 2048])?)?;
    let x1 = to_f16(&b, &b.zeros_f32(&[1, 1, 2048])?)?;
    b.eval(&qmm(&b, &x8, &lm, q4)?)?;
    b.eval(&qmm(&b, &x1, &lm, q4)?)?;
    b.synchronize()?;
    let t = Instant::now();
    for _ in 0..10 {
        b.eval(&qmm(&b, &x8, &lm, q4)?)?;
    }
    b.synchronize()?;
    let ms_lm8 = t.elapsed().as_secs_f64() * 100.0;
    let t = Instant::now();
    for _ in 0..10 {
        b.eval(&qmm(&b, &x1, &lm, q4)?)?;
    }
    b.synchronize()?;
    let ms_lm1 = t.elapsed().as_secs_f64() * 100.0;
    let wp = b.slice(&lm.weight, &[0, 0], &[95_744, 256])?;
    let sp = b.slice(&lm.scales, &[0, 0], &[95_744, 32])?;
    let bp = b.slice(&lm.biases, &[0, 0], &[95_744, 32])?;
    b.eval(&b.quantized_matmul(&x7, &wp, &sp, Some(&bp), q4)?)?;
    b.synchronize()?;
    let t = Instant::now();
    for _ in 0..10 {
        b.eval(&b.quantized_matmul(&x7, &wp, &sp, Some(&bp), q4)?)?;
    }
    b.synchronize()?;
    let ms_lm7n = t.elapsed().as_secs_f64() * 100.0;
    let lm_bf = quant_zeros(&b, &[248_320, 2048], 64, 4)?;
    let x8_bf = b.cast_bf16(&b.zeros_f32(&[1, 8, 2048])?)?;
    b.eval(&qmm(&b, &x8_bf, &lm_bf, q4)?)?;
    b.synchronize()?;
    let t = Instant::now();
    for _ in 0..10 {
        b.eval(&qmm(&b, &x8_bf, &lm_bf, q4)?)?;
    }
    b.synchronize()?;
    let ms_lm8_bf16 = t.elapsed().as_secs_f64() * 100.0;
    drop((lm_bf, x8_bf));
    eprintln!(
        "1x lm_head Q4 F16: L=1={ms_lm1:5.2} ms ({:.0} GB/s), L=8 MLX_F16={ms_lm8:5.2} ms ({:.0} GB/s) vs MLX_BF16={ms_lm8_bf16:5.2} ms ({:.0} GB/s), L=7(96K) MLX={ms_lm7n:5.2} ms",
        0.286 / (ms_lm1 / 1e3),
        0.286 / (ms_lm8 / 1e3),
        0.286 / (ms_lm8_bf16 / 1e3)
    );
    drop((lm, wp, sp, bp));
    b.clear_cache();

    // 2. 30x GDN Q4 F16 (in_proj [12352,2048], out_proj [2048,4096])
    let mut g_in = Vec::new();
    let mut g_out = Vec::new();
    for _ in 0..6 {
        g_in.push(quant_zeros_f16(&b, &[12_352, 2048], 64, 4)?);
        g_out.push(quant_zeros_f16(&b, &[2048, 4096], 64, 4)?);
    }
    let xo8 = to_f16(&b, &b.zeros_f32(&[1, 8, 4096])?)?;
    let xo1 = to_f16(&b, &b.zeros_f32(&[1, 1, 4096])?)?;
    b.eval(&qmm(&b, &x8, &g_in[0], q4)?)?;
    b.eval(&qmm(&b, &xo8, &g_out[0], q4)?)?;
    b.eval(&qmm(&b, &x1, &g_in[0], q4)?)?;
    b.eval(&qmm(&b, &xo1, &g_out[0], q4)?)?;
    b.synchronize()?;
    let t = Instant::now();
    let mut eb = b.eval_batch();
    let mut kp = Vec::new();
    for i in 0..30 {
        let y1 = qmm(&b, &x8, &g_in[i % 6], q4)?;
        let y2 = qmm(&b, &xo8, &g_out[i % 6], q4)?;
        eb.push(&y1);
        eb.push(&y2);
        kp.push(y1);
        kp.push(y2);
    }
    eb.eval()?;
    b.synchronize()?;
    let ms_gdn8 = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let mut eb = b.eval_batch();
    let mut kp1 = Vec::new();
    for i in 0..30 {
        let y1 = qmm(&b, &x1, &g_in[i % 6], q4)?;
        let y2 = qmm(&b, &xo1, &g_out[i % 6], q4)?;
        eb.push(&y1);
        eb.push(&y2);
        kp1.push(y1);
        kp1.push(y2);
    }
    eb.eval()?;
    b.synchronize()?;
    let ms_gdn1 = t.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "30x GDN Q4 F16 (in+out): L=1={ms_gdn1:5.2} ms ({:.0} GB/s), L=8 MLX={ms_gdn8:5.2} ms ({:.0} GB/s)",
        0.568 / (ms_gdn1 / 1e3),
        0.568 / (ms_gdn8 / 1e3)
    );
    drop((kp, kp1, g_in, g_out));

    // 3. 10x QSA Q4 F16 (qkv_idx [9856,2048], o_proj [2048,4096])
    let (mut qa, mut qo) = (Vec::new(), Vec::new());
    for _ in 0..5 {
        qa.push(quant_zeros_f16(&b, &[9_856, 2048], 64, 4)?);
        qo.push(quant_zeros_f16(&b, &[2048, 4096], 64, 4)?);
    }
    b.eval(&qmm(&b, &x8, &qa[0], q4)?)?;
    b.eval(&qmm(&b, &xo8, &qo[0], q4)?)?;
    b.synchronize()?;
    let t = Instant::now();
    let mut eb = b.eval_batch();
    let mut kp = Vec::new();
    for i in 0..10 {
        let y1 = qmm(&b, &x8, &qa[i % 5], q4)?;
        let y2 = qmm(&b, &xo8, &qo[i % 5], q4)?;
        eb.push(&y1);
        eb.push(&y2);
        kp.push(y1);
        kp.push(y2);
    }
    eb.eval()?;
    b.synchronize()?;
    let ms_qsa8 = t.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "10x QSA Q4 F16 (qkv+o) L=8: MLX={ms_qsa8:5.2} ms ({:.0} GB/s)",
        0.161 / (ms_qsa8 / 1e3)
    );
    drop((kp, qa, qo));

    // 4. 80x HC Q4 F16 (down [260,8192], up [8192,256]): hc_decode_fused vs prepare_with_inject
    let (mut hd, mut hu) = (Vec::new(), Vec::new());
    for _ in 0..8 {
        hd.push(quant_zeros_f16(&b, &[260, 8192], 64, 4)?);
        hu.push(quant_zeros_f16(&b, &[8192, 256], 64, 4)?);
    }
    let hc_norm = to_f16(&b, &b.zeros_f32(&[8192])?)?;
    let hy8 = to_f16(&b, &b.zeros_f32(&[1, 8, 8192])?)?;
    let br8 = to_f16(&b, &b.zeros_f32(&[1, 8, 2048])?)?;
    let ij8 = to_f16(&b, &b.zeros_f32(&[1, 8, 4])?)?;
    let pw8 = HcPendingWrite {
        branch: &br8,
        injection_weights: &ij8,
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
        bits_down: 4,
        gs_down: 64,
        bits_up: 4,
        gs_up: 64,
    };
    b.eval(&b.hc_decode_fused(&hy8, Some(&pw8), &hcw(0))?.mixed_input)?;
    let (u0, n0) = b.hc_inject_and_norm(&hy8, &br8, &ij8, &hc_norm, 1e-6)?;
    let r0 = qmm(&b, &n0, &hd[0], q4)?;
    let (m0, _) = b.hc_down_silu_inject(&r0, 256, 4)?;
    let up0 = qmm(&b, &m0, &hu[0], q4)?;
    let mx0 = b.hc_mix_streams(&up0, &n0, 4)?;
    let mut ew = b.eval_batch();
    ew.push(&u0);
    ew.push(&mx0);
    ew.eval()?;
    b.synchronize()?;

    let t = Instant::now();
    let mut cur = hy8.clone();
    let mut eb = b.eval_batch();
    let mut kp = Vec::new();
    for i in 0..80 {
        let o = b.hc_decode_fused(&cur, Some(&pw8), &hcw(i % 8))?;
        eb.push(&o.mixed_input);
        eb.push(&o.injection_weights);
        kp.push(o.mixed_input);
        kp.push(o.injection_weights);
        cur = o.updated_hyper;
    }
    let ms_hc_build = t.elapsed().as_secs_f64() * 1e3;
    eb.push(&cur);
    eb.eval()?;
    b.synchronize()?;
    let ms_hc_fused = t.elapsed().as_secs_f64() * 1e3;
    drop(kp);

    let t = Instant::now();
    let mut cur_n = hy8.clone();
    for _ in 0..80 {
        let (u, _) = b.hc_inject_and_norm(&cur_n, &br8, &ij8, &hc_norm, 1e-6)?;
        cur_n = u;
    }
    b.eval(&cur_n)?;
    b.synchronize()?;
    let ms_hc_inorm = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let mut eb_d2 = b.eval_batch();
    let mut kd2 = Vec::new();
    for i in 0..80 {
        let r = qmm(&b, &hy8, &hd[i % 8], q4)?;
        eb_d2.push(&r);
        kd2.push(r);
    }
    eb_d2.eval()?;
    b.synchronize()?;
    let ms_hc_down_mlx = t.elapsed().as_secs_f64() * 1e3;
    drop(kd2);

    let act8 = to_f16(&b, &b.zeros_f32(&[1, 8, 256])?)?;
    let t = Instant::now();
    let mut eb_u = b.eval_batch();
    let mut ku = Vec::new();
    for i in 0..80 {
        let r = qmm(&b, &act8, &hu[i % 8], q4)?;
        eb_u.push(&r);
        ku.push(r);
    }
    eb_u.eval()?;
    b.synchronize()?;
    let ms_hc_up_mlx = t.elapsed().as_secs_f64() * 1e3;
    drop(ku);

    let t = Instant::now();
    let mut cur = hy8.clone();
    let mut eb = b.eval_batch();
    let mut kp = Vec::new();
    for i in 0..80 {
        let (u, n) = b.hc_inject_and_norm(&cur, &br8, &ij8, &hc_norm, 1e-6)?;
        let r = qmm(&b, &n, &hd[i % 8], q4)?;
        let (m, j) = b.hc_down_silu_inject(&r, 256, 4)?;
        let up = qmm(&b, &m, &hu[i % 8], q4)?;
        let mx = b.hc_mix_streams(&up, &n, 4)?;
        eb.push(&mx);
        eb.push(&j);
        kp.push(mx);
        kp.push(j);
        cur = u;
    }
    let ms_hcref_build = t.elapsed().as_secs_f64() * 1e3;
    eb.push(&cur);
    eb.eval()?;
    b.synchronize()?;
    let ms_hc_ref = t.elapsed().as_secs_f64() * 1e3;
    drop((kp, hd, hu));
    eprintln!(
        "80x HC Q4 F16 L=8: hc_decode_fused={ms_hc_fused:5.2} ms (build={ms_hc_build:.2}), prepare_with_inject={ms_hc_ref:5.2} ms (build={ms_hcref_build:.2})"
    );
    eprintln!(
        "  -> 80x hc_inject_norm={ms_hc_inorm:5.2} ms, 80x down_MLX={ms_hc_down_mlx:5.2} ms, 80x up_MLX={ms_hc_up_mlx:5.2} ms"
    );

    // 5. 40x MoE Q4 F16: parity + speed of moe_grouped_l8 vs current gather_qmm(sorted=true)
    // First test exact parity with non-zero weights exercising count=1, count=2, and count>=3 experts!
    {
        let ne = 128usize;
        let h = 512usize;
        let ni = 512usize;
        let xv: Vec<f32> = (0..8 * h)
            .map(|i| (((i * 31 + 7) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let x_p = to_f16(
            &b,
            &b.tensor_from_f32(&xv, &TensorShape::new(vec![1, 8, h]))?,
        )?;
        // Craft router logits so experts 0,1 get count=4..8, experts 2..6 get count=2, rest count=1!
        let mut rlv = vec![-10.0f32; 8 * ne];
        for tok in 0..8 {
            rlv[tok * ne] = 5.0; // count = 8 (>= 3 MMA!)
            rlv[tok * ne + (tok / 2) + 1] = 4.5; // experts 1..4 get count = 2 (L2 QMV!)
            rlv[tok * ne + (tok / 3) + 6] = 4.2; // expert 6,7 get count = 3, expert 8 gets 2
            for k in 0..5 {
                rlv[tok * ne + 16 + tok * 5 + k] = 4.0 - 0.1 * (k as f32); // unique count = 1 (QMV!)
            }
        }
        let rl_p = to_f16(
            &b,
            &b.tensor_from_f32(&rlv, &TensorShape::new(vec![1, 8, ne]))?,
        )?;
        let sg_v: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * 0.4).collect();
        let sg_p = to_f16(
            &b,
            &b.tensor_from_f32(&sg_v, &TensorShape::new(vec![1, 8, 1]))?,
        )?;
        let mk_q =
            |shape: &[usize], seed: usize, bits: i32| -> Result<QuantizedAffine, BackendError> {
                let n_el: usize = shape.iter().product();
                let v: Vec<f32> = (0..n_el)
                    .map(|i| ((((i * 29 + seed * 13 + 7) % 89) as f32) - 44.0) * 0.015)
                    .collect();
                let t = to_f16(
                    &b,
                    &b.tensor_from_f32(&v, &TensorShape::new(shape.to_vec()))?,
                )?;
                b.quantize_affine(&t, 64, bits)
            };
        let rgu_p = mk_q(&[ne, 2 * ni, h], 1, 4)?;
        let rdn_p = mk_q(&[ne, h, ni], 2, 4)?;
        let sgu_p = mk_q(&[2 * ni, h], 3, 4)?;
        let sdn_p = mk_q(&[h, ni], 4, 4)?;
        let (sx, si, inv, sc) = b.moe_route_and_sort_small(&x_p, &rl_p, 8)?;
        let sh_gu = qmm(&b, &x_p, &sgu_p, q4)?;
        let sh_a = b.swiglu_split(&sh_gu)?;
        let sh_o = qmm(&b, &sh_a, &sdn_p, q4)?;
        let rt_gu = b.gather_qmm(
            &sx,
            &rgu_p.weight,
            &rgu_p.scales,
            Some(&rgu_p.biases),
            &si,
            q4,
            true,
        )?;
        let rt_a = b.swiglu_split(&rt_gu)?;
        let rt_d = b.gather_qmm(
            &rt_a,
            &rdn_p.weight,
            &rdn_p.scales,
            Some(&rdn_p.biases),
            &si,
            q4,
            true,
        )?;
        let y_ref = b.moe_unsort_combine_prefill(&rt_d, &inv, &sc, &sh_o, &sg_p)?;
        let y_slab = b.moe_grouped_l8(
            &x_p,
            &rl_p,
            &sg_p,
            &rgu_p.weight,
            &rgu_p.scales,
            &rgu_p.biases,
            &rdn_p.weight,
            &rdn_p.scales,
            &rdn_p.biases,
            &sgu_p.weight,
            &sgu_p.scales,
            &sgu_p.biases,
            &sdn_p.weight,
            &sdn_p.scales,
            &sdn_p.biases,
            8,
            &[4, 64, 4, 64, 4, 64, 4, 64],
        )?;
        let rel = b.rel_l2_diff(&y_ref, &y_slab)?;
        eprintln!("PARITY moe_grouped_l8 (count=1,2,3,8 + shared Q4 F16): rel_l2={rel:.3e}");
        assert!(rel < 2e-3, "moe_grouped_l8 parity failed: {rel}");

        // Also test HAS_PACKED_SG=1 (router_logits concatenated with shared_gate at index ne).
        let rl_packed = b.concat2(&rl_p, &sg_p, 2)?;
        let y_packed = b.moe_grouped_l8(
            &x_p,
            &rl_packed,
            &rl_packed,
            &rgu_p.weight,
            &rgu_p.scales,
            &rgu_p.biases,
            &rdn_p.weight,
            &rdn_p.scales,
            &rdn_p.biases,
            &sgu_p.weight,
            &sgu_p.scales,
            &sgu_p.biases,
            &sdn_p.weight,
            &sdn_p.scales,
            &sdn_p.biases,
            8,
            &[4, 64, 4, 64, 4, 64, 4, 64],
        )?;
        let rel_packed = b.rel_l2_diff(&y_ref, &y_packed)?;
        eprintln!("PARITY moe_grouped_l8 (HAS_PACKED_SG=1): rel_l2={rel_packed:.3e}");
        assert!(
            rel_packed < 2e-3,
            "moe_grouped_l8 packed sg parity failed: {rel_packed}"
        );
    }

    let rt = quant_zeros_f16(&b, &[256, 2048], 64, 8)?;
    let rgu = quant_zeros_f16(&b, &[256, 1024, 2048], 64, 4)?;
    let rdn = quant_zeros_f16(&b, &[256, 2048, 512], 64, 4)?;
    let sgu = quant_zeros_f16(&b, &[1024, 2048], 64, 4)?;
    let sdn = quant_zeros_f16(&b, &[2048, 512], 64, 4)?;
    let sg = quant_zeros_f16(&b, &[1, 2048], 64, 8)?;
    // Realistic ~42 unique experts distribution (32x count=1, 10x count=2, 3x count=4).
    let mut rl_data = vec![-10.0f32; 8 * 256];
    for tok in 0..8 {
        rl_data[tok * 256 + (tok / 4)] = 5.0; // 2 experts with count=4
        rl_data[tok * 256 + 2 + (tok / 2)] = 4.8; // 4 experts with count=2
        rl_data[tok * 256 + 6 + (tok / 2)] = 4.6; // 4 experts with count=2
        for k in 0..5 {
            rl_data[tok * 256 + 16 + tok * 5 + k] = 4.0 - 0.1 * (k as f32); // 40 experts with count=1!
        }
    }
    let rl = to_f16(
        &b,
        &b.tensor_from_f32(&rl_data, &TensorShape::new(vec![1, 8, 256]))?,
    )?;
    // Warmup both
    {
        let (sx, si, inv, sc) = b.moe_route_and_sort_small(&x8, &rl, 8)?;
        let sh_gu = qmm(&b, &x8, &sgu, q4)?;
        let sh_a = b.swiglu_split(&sh_gu)?;
        let sh_o = qmm(&b, &sh_a, &sdn, q4)?;
        let sh_g = qmm(&b, &x8, &sg, q8)?;
        let rt_gu = b.gather_qmm(
            &sx,
            &rgu.weight,
            &rgu.scales,
            Some(&rgu.biases),
            &si,
            q4,
            true,
        )?;
        let rt_a = b.swiglu_split(&rt_gu)?;
        let rt_d = b.gather_qmm(
            &rt_a,
            &rdn.weight,
            &rdn.scales,
            Some(&rdn.biases),
            &si,
            q4,
            true,
        )?;
        let y = b.moe_unsort_combine_prefill(&rt_d, &inv, &sc, &sh_o, &sh_g)?;
        let ys = b.moe_grouped_l8(
            &x8,
            &rl,
            &sh_g,
            &rgu.weight,
            &rgu.scales,
            &rgu.biases,
            &rdn.weight,
            &rdn.scales,
            &rdn.biases,
            &sgu.weight,
            &sgu.scales,
            &sgu.biases,
            &sdn.weight,
            &sdn.scales,
            &sdn.biases,
            8,
            &[4, 64, 4, 64, 4, 64, 4, 64],
        )?;
        let mut ew = b.eval_batch();
        ew.push(&y);
        ew.push(&ys);
        ew.eval()?;
        b.synchronize()?;
    }
    let t = Instant::now();
    let mut xcur = x8.clone();
    for _ in 0..40 {
        let rlog = qmm(&b, &xcur, &rt, q8)?;
        let (sx, si, inv, sc) = b.moe_route_and_sort_small(&xcur, &rl, 8)?;
        let sh_gu = qmm(&b, &xcur, &sgu, q4)?;
        let sh_a = b.swiglu_split(&sh_gu)?;
        let sh_o = qmm(&b, &sh_a, &sdn, q4)?;
        let sh_g = qmm(&b, &xcur, &sg, q8)?;
        let rt_gu = b.gather_qmm(
            &sx,
            &rgu.weight,
            &rgu.scales,
            Some(&rgu.biases),
            &si,
            q4,
            true,
        )?;
        let rt_a = b.swiglu_split(&rt_gu)?;
        let rt_d = b.gather_qmm(
            &rt_a,
            &rdn.weight,
            &rdn.scales,
            Some(&rdn.biases),
            &si,
            q4,
            true,
        )?;
        let _ = rlog;
        xcur = b.moe_unsort_combine_prefill(&rt_d, &inv, &sc, &sh_o, &sh_g)?;
    }
    b.eval(&xcur)?;
    b.synchronize()?;
    let ms_moe = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let mut xcur2 = x8.clone();
    for _ in 0..40 {
        let rlog = qmm(&b, &xcur2, &rt, q8)?;
        let sh_g = qmm(&b, &xcur2, &sg, q8)?;
        let _ = rlog;
        xcur2 = b.moe_grouped_l8(
            &xcur2,
            &rl,
            &sh_g,
            &rgu.weight,
            &rgu.scales,
            &rgu.biases,
            &rdn.weight,
            &rdn.scales,
            &rdn.biases,
            &sgu.weight,
            &sgu.scales,
            &sgu.biases,
            &sdn.weight,
            &sdn.scales,
            &sdn.biases,
            8,
            &[4, 64, 4, 64, 4, 64, 4, 64],
        )?;
    }
    b.eval(&xcur2)?;
    b.synchronize()?;
    let ms_moe_slab = t.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "40x MoE Q4 F16 L=8 (50 uniq experts): gather_qmm={ms_moe:5.2} ms vs moe_grouped_l8={ms_moe_slab:5.2} ms ({:.2}x!!)",
        ms_moe / ms_moe_slab
    );
    Ok(())
}
