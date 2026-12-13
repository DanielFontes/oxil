//! Isolated GPU per-operator millisecond breakdown matching `Qwen4-35B-A3B` `L=1` and `L=2` (MTP).

use std::time::Instant;

use oxil_backend::{
    BackendError, ComputeBackend, HcDecodeWeights, HcPendingWrite, MlxBackend, MoeDecodeWeights,
    QuantArgs, QuantizedAffine, Tensor, TensorShape,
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

fn hc_weights<'a>(
    hc_norm: &'a Tensor,
    dq: &'a QuantizedAffine,
    uq: &'a QuantizedAffine,
) -> HcDecodeWeights<'a> {
    HcDecodeWeights {
        hc_norm,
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
    }
}

fn moe_weights<'a>(
    rt: &'a Tensor,
    rgu: &'a QuantizedAffine,
    rdn: &'a QuantizedAffine,
    sgu: &'a QuantizedAffine,
    sdn: &'a QuantizedAffine,
    sg: &'a QuantizedAffine,
) -> MoeDecodeWeights<'a> {
    MoeDecodeWeights {
        router_w: rt,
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
    }
}

#[test]
#[ignore = "GPU per-operator roofline breakdown for Qwen4-35B-A3B L=1 and L=2 decode"]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn profile_qwen4_decode_breakdown() -> Result<(), BackendError> {
    let b = oxil_backend::require_metal_backend!();
    let q8 = QuantArgs {
        group_size: 64,
        bits: 8,
        mode: "affine",
    };
    let q6 = QuantArgs {
        group_size: 64,
        bits: 6,
        mode: "affine",
    };

    // 1. lm_head [248320, 2048] Q6 (with sustained 15-iter GPU clock ramp warmup!)
    let lm = quant_zeros(&b, &[248_320, 2048], 64, 6)?;
    b.synchronize()?;
    let xw = b.cast_bf16(&b.zeros_f32(&[1, 1, 2048])?)?;
    for _ in 0..15 {
        let w = b.quantized_matmul(&xw, &lm.weight, &lm.scales, Some(&lm.biases), q6)?;
        b.eval(&w)?;
    }
    b.synchronize()?;
    for &l in &[1i32, 2] {
        let x = b.cast_bf16(&b.zeros_f32(&[1, l, 2048])?)?;
        let w = b.quantized_matmul(&x, &lm.weight, &lm.scales, Some(&lm.biases), q6)?;
        b.eval(&w)?;
        b.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..10 {
            let y = b.quantized_matmul(&x, &lm.weight, &lm.scales, Some(&lm.biases), q6)?;
            b.eval(&y)?;
        }
        b.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 100.0;
        eprintln!(
            "1x lm_head Q6 [248320x2048] L={l}: {ms:6.2} ms  ({:.0} GB/s)",
            0.413 / (ms / 1000.0)
        );
        if l == 2 {
            let wf = b.qmv_q6_l2(&x, &lm.weight, &lm.scales, &lm.biases)?;
            b.eval(&wf)?;
            b.synchronize()?;
            let tf = Instant::now();
            for _ in 0..10 {
                let yf = b.qmv_q6_l2(&x, &lm.weight, &lm.scales, &lm.biases)?;
                b.eval(&yf)?;
            }
            b.synchronize()?;
            let msf = tf.elapsed().as_secs_f64() * 100.0;
            eprintln!(
                "1x lm_head OXIL Q6 L=2 [248320x2048]: {msf:6.2} ms  ({:.0} GB/s)",
                0.413 / (msf / 1000.0)
            );
        }
    }
    drop(lm);
    b.clear_cache();

    // 2. 30x GDN (in+out) Q8
    let mut g_in = Vec::new();
    let mut g_out = Vec::new();
    for _ in 0..6 {
        g_in.push(quant_zeros(&b, &[12_352, 2048], 64, 8)?);
        g_out.push(quant_zeros(&b, &[2048, 4096], 64, 8)?);
    }
    b.synchronize()?;
    for &l in &[1i32, 2] {
        let xi = b.cast_bf16(&b.zeros_f32(&[1, l, 2048])?)?;
        let xo = b.cast_bf16(&b.zeros_f32(&[1, l, 4096])?)?;
        let w1 = b.quantized_matmul(
            &xi,
            &g_in[0].weight,
            &g_in[0].scales,
            Some(&g_in[0].biases),
            q8,
        )?;
        let w2 = b.quantized_matmul(
            &xo,
            &g_out[0].weight,
            &g_out[0].scales,
            Some(&g_out[0].biases),
            q8,
        )?;
        b.eval(&w1)?;
        b.eval(&w2)?;
        b.synchronize()?;
        let t0 = Instant::now();
        let mut batch = b.eval_batch();
        let mut keep = Vec::with_capacity(60);
        for i in 0..30 {
            let (qi, qo) = (&g_in[i % 6], &g_out[i % 6]);
            let y1 = b.quantized_matmul(&xi, &qi.weight, &qi.scales, Some(&qi.biases), q8)?;
            let y2 = b.quantized_matmul(&xo, &qo.weight, &qo.scales, Some(&qo.biases), q8)?;
            batch.push(&y1);
            batch.push(&y2);
            keep.push(y1);
            keep.push(y2);
        }
        batch.eval()?;
        b.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "30x GDN (in+out) Q8 (1.08 GB) L={l}: {ms:6.2} ms  ({:.0} GB/s)",
            1.076 / (ms / 1000.0)
        );
        drop(keep);
    }
    drop((g_in, g_out));
    b.clear_cache();

    // 3. 80x Hyper-Connection fused decode
    let hc_norm = b.cast_bf16(&b.zeros_f32(&[8192])?)?;
    let mut hc_sets = Vec::new();
    for _ in 0..16 {
        hc_sets.push((
            quant_zeros(&b, &[260, 8192], 64, 8)?,
            quant_zeros(&b, &[8192, 256], 64, 8)?,
        ));
    }
    b.synchronize()?;
    for &l in &[1i32, 2] {
        let x = b.cast_bf16(&b.zeros_f32(&[1, l, 8192])?)?;
        let br = b.cast_bf16(&b.zeros_f32(&[1, l, 2048])?)?;
        let inj = b.cast_bf16(&b.zeros_f32(&[1, l, 4])?)?;
        let pw = HcPendingWrite {
            branch: &br,
            injection_weights: &inj,
            emit_updated_hyper: true,
        };
        let warm = b.hc_decode_fused(
            &x,
            Some(&pw),
            &hc_weights(&hc_norm, &hc_sets[0].0, &hc_sets[0].1),
        )?;
        b.eval(&warm.mixed_input)?;
        b.synchronize()?;
        let mut best_ms = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            let mut batch = b.eval_batch();
            let mut keep = Vec::with_capacity(80);
            for i in 0..80 {
                let (dq, uq) = &hc_sets[i % 16];
                let o = b.hc_decode_fused(&x, Some(&pw), &hc_weights(&hc_norm, dq, uq))?;
                batch.push(&o.mixed_input);
                keep.push(o);
            }
            batch.eval()?;
            b.synchronize()?;
            best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
            drop(keep);
        }
        eprintln!(
            "80x HC fused decode (0.37 GB) L={l}: {best_ms:6.2} ms  ({:.0} GB/s)",
            0.370 / (best_ms / 1000.0)
        );
    }
    drop(hc_sets);
    b.clear_cache();

    // 4. 40x MoE fused decode (distinct non-zero router + x0 != x1 for realistic routed routing!)
    let mut moe_sets = Vec::new();
    for s in 0..4usize {
        let rv: Vec<f32> = (0..(256 * 2048))
            .map(|i| (((i * 19 + s * 31) % 97) as f32 / 97.0 - 0.5) * 0.1)
            .collect();
        let router = b.cast_bf16(&b.tensor_from_f32(&rv, &TensorShape::new(vec![256, 2048]))?)?;
        b.eval(&router)?;
        moe_sets.push((
            router,
            quant_zeros(&b, &[256, 1024, 2048], 64, 4)?,
            quant_zeros(&b, &[256, 2048, 512], 64, 4)?,
            quant_zeros(&b, &[1024, 2048], 128, 8)?,
            quant_zeros(&b, &[2048, 512], 128, 8)?,
            quant_zeros(&b, &[1, 2048], 64, 8)?,
        ));
    }
    b.synchronize()?;
    for &l in &[1i32, 2] {
        let len = usize::try_from(l).unwrap_or(1) * 2048;
        let xv: Vec<f32> = (0..len)
            .map(|i| {
                let tok = i / 2048;
                (((i * (13 + tok * 17) + 5) % 89) as f32 / 89.0 - 0.5) * 0.2
            })
            .collect();
        let x = b.cast_bf16(&b.tensor_from_f32(
            &xv,
            &TensorShape::new(vec![1, usize::try_from(l).unwrap_or(1), 2048]),
        )?)?;
        let (rt, rgu, rdn, sgu, sdn, sg) = &moe_sets[0];
        let warm = b.moe_decode_fused(&x, &moe_weights(rt, rgu, rdn, sgu, sdn, sg))?;
        b.eval(&warm)?;
        b.synchronize()?;
        let mut best_ms = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            let mut batch = b.eval_batch();
            let mut keep = Vec::with_capacity(40);
            for i in 0..40 {
                let (rt, rgu, rdn, sgu, sdn, sg) = &moe_sets[i % 4];
                let o = b.moe_decode_fused(&x, &moe_weights(rt, rgu, rdn, sgu, sdn, sg))?;
                batch.push(&o);
                keep.push(o);
            }
            batch.eval()?;
            b.synchronize()?;
            best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
            drop(keep);
        }
        let gb = if l == 1 { 0.70 } else { 1.15 };
        eprintln!(
            "40x MoE fused decode ({gb:.2} GB) L={l}: {best_ms:6.2} ms  ({:.0} GB/s)",
            gb / (best_ms / 1000.0)
        );
    }
    drop(moe_sets);
    b.clear_cache();

    // 5. 30x GDN recurrence L=2 MLX vs OXIL L=2+S1
    let states: Vec<_> = (0..30)
        .map(|_| b.zeros_f32(&[1, 32, 128, 128]))
        .collect::<Result<Vec<_>, _>>()?;
    let conv_st = b.cast_bf16(&b.zeros_f32(&[1, 3, 8192])?)?;
    let conv_w = b.cast_bf16(&b.zeros_f32(&[8192, 4, 1])?)?;
    let a_log = b.zeros_f32(&[32])?;
    let dt_bias = b.cast_bf16(&b.zeros_f32(&[32])?)?;
    let nw = b.cast_bf16(&b.zeros_f32(&[128])?)?;
    let mut evs = b.eval_batch();
    for s in &states {
        evs.push(s);
    }
    evs.eval()?;
    b.synchronize()?;
    let fused = b.cast_bf16(&b.zeros_f32(&[1, 2, 12_352])?)?;
    let gate = b.cast_bf16(&b.zeros_f32(&[1, 2, 32, 128])?)?;
    for pass in 0..2 {
        let t0 = Instant::now();
        let mut batch = b.eval_batch();
        let mut keep = Vec::with_capacity(90);
        for st in &states {
            let p = b.gdn_decode_prep(
                &conv_st, &fused, &conv_w, &a_log, &dt_bias, 16, 32, 128, 4096,
            )?;
            let (o, s1, s2) = b.gdn_verify_l2_with_s1(
                &p.q_norm,
                &p.k_norm,
                &p.values,
                &p.decay,
                &p.beta,
                Some(st),
            )?;
            let n = b.rms_norm_gated_metal(&o, &nw, &gate, 1e-6, true)?;
            batch.push(&n);
            batch.push(&s1);
            batch.push(&s2);
            keep.push(n);
            keep.push(s1);
            keep.push(s2);
        }
        batch.eval()?;
        b.synchronize()?;
        if pass == 1 {
            eprintln!(
                "30x GDN OXIL L=2+S1 (warm, 0 rollback): {:6.2} ms  (shape={:?})",
                t0.elapsed().as_secs_f64() * 1000.0,
                TensorShape::new(vec![1, 32, 128, 128])
            );
        }
        drop(keep);
    }
    Ok(())
}
