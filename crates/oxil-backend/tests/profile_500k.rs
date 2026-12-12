//! GPU verification and ignored 131K..500K profiler for MMA exact QSA and `G=8` Quest-RoPE prefill.

use std::collections::HashSet;
use std::time::Instant;

use oxil_backend::{BackendError, ComputeBackend, QsaQuestSelectParams, TensorShape};

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = f32::from(u16::try_from((*state >> 40) & 0xFFFF).unwrap_or(0));
    (bits / 32_768.0) - 1.0
}

fn to_i32(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(0)
}

#[test]
fn mma_exact_and_grouped_quest_prefill_match_single_row_oracle() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let n_blk = 16_389usize;
    let valid_pages = n_blk / 16;
    let h_idx = 4usize;
    let d_idx = 128usize;
    let l_q = 64usize;
    let past_len = to_i32(n_blk * 4 - l_q);

    let mut seed = 0x500F_A11E_u64;
    let mut k_data = vec![0.0_f32; n_blk * d_idx];
    for p in 0..=valid_pages {
        let mut center = [0.0_f32; 128];
        for c in &mut center {
            *c = lcg(&mut seed) * 0.4;
        }
        let b_end = ((p + 1) * 16).min(n_blk);
        for b in (p * 16)..b_end {
            for d in 0..d_idx {
                k_data[b * d_idx + d] = center[d] + lcg(&mut seed) * 0.04;
            }
        }
    }

    // Diverse per-query vectors across all 64 prefill rows + planted hot needle blocks.
    let mut q_data = vec![0.0_f32; h_idx * l_q * d_idx];
    for qi in 0..l_q {
        for h in 0..h_idx {
            let base = (h * l_q + qi) * d_idx;
            for d in 0..d_idx {
                q_data[base + d] = lcg(&mut seed) * 0.35;
            }
        }
    }
    let needles = [17usize, 4_099, 10_241, 16_380];
    let probe_rows = [0usize, 7, 31, 63];
    for (&nb, &pr) in needles.iter().zip(probe_rows.iter()) {
        for d in 0..d_idx {
            k_data[nb * d_idx + d] = q_data[pr * d_idx + d] * 6.0;
        }
    }

    let k_pool = backend.cast_bf16(
        &backend.tensor_from_f32(&k_data, &TensorShape::new(vec![1, 1, n_blk, d_idx]))?,
    )?;
    let q_rot = backend.cast_bf16(
        &backend.tensor_from_f32(&q_data, &TensorShape::new(vec![1, h_idx, l_q, d_idx]))?,
    )?;
    let bounds = backend.qsa_build_quest_pages(&k_pool, 0, to_i32(valid_pages), 16)?;

    // 1. MMA exact prefill (l_q = 64) vs single-row exact oracle (l_q = 1).
    let exact_mma =
        backend.qsa_select_topk_blocks(&q_rot, &k_pool, to_i32(n_blk), past_len, 4, 512)?;
    let exact_mma_ids = exact_mma.to_vec_i64()?;

    // 2. G=8 MMA Quest prefill (l_q = 64, page_topk = 512) vs single-row exact oracle.
    let quest_g8 = backend.qsa_select_topk_quest(
        &q_rot,
        &k_pool,
        &bounds,
        QsaQuestSelectParams {
            valid_blocks: to_i32(n_blk),
            valid_pages: to_i32(valid_pages),
            past_len,
            compress_ratio: 4,
            block_topk: 512,
            page_blocks: 16,
            page_topk: 512,
        },
    )?;
    let quest_g8_ids = quest_g8.to_vec_i64()?;

    for (&nb, &pr) in needles.iter().zip(probe_rows.iter()) {
        let single_q =
            backend.slice(&q_rot, &[0, 0, to_i32(pr), 0], &[1, 4, to_i32(pr + 1), 128])?;
        let oracle = backend.qsa_select_topk_blocks(
            &single_q,
            &k_pool,
            to_i32(n_blk),
            past_len + to_i32(pr),
            4,
            512,
        )?;
        let oracle_set: HashSet<i64> = oracle.to_vec_i64()?.into_iter().collect();
        let mma_row = &exact_mma_ids[pr * 512..(pr + 1) * 512];
        let g8_row = &quest_g8_ids[pr * 512..(pr + 1) * 512];

        let mma_overlap = mma_row.iter().filter(|id| oracle_set.contains(id)).count();
        assert!(
            mma_overlap >= 510,
            "MMA exact row {pr} diverged from L=1 oracle: {mma_overlap}/512"
        );
        let g8_set: HashSet<i64> = g8_row.iter().copied().collect();
        let g8_overlap = g8_row.iter().filter(|id| oracle_set.contains(id)).count();
        assert!(
            g8_set.contains(&i64::try_from(nb).unwrap_or(0)),
            "G=8 Quest prefill missed needle block {nb} on row {pr}"
        );
        assert!(
            g8_overlap >= 450,
            "G=8 Quest prefill row {pr} low overlap vs exact oracle on i.i.d. adversarial queries: {g8_overlap}/512"
        );
    }
    Ok(())
}

#[test]
#[ignore = "GPU performance profiler for 131K..500K QSA/Quest prefill and decode"]
#[allow(clippy::too_many_lines)]
fn profile_500k_qsa_prefill_and_decode() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let h_idx = 4usize;
    let d_idx = 128usize;

    for &n_blk in &[32_768usize, 65_536, 125_000] {
        let total_tok = n_blk * 4;
        let valid_pages = n_blk / 16;
        let mut seed = 0x1234_5678_u64 ^ (n_blk as u64);
        let k_vals: Vec<f32> = (0..n_blk * d_idx).map(|_| lcg(&mut seed) * 0.3).collect();
        let k_pool = backend.cast_bf16(
            &backend.tensor_from_f32(&k_vals, &TensorShape::new(vec![1, 1, n_blk, d_idx]))?,
        )?;
        let bounds = backend.qsa_build_quest_pages(&k_pool, 0, to_i32(valid_pages), 16)?;
        backend.eval(&bounds)?;
        backend.synchronize()?;

        for &l_q in &[1usize, 2, 1024] {
            let q_vals: Vec<f32> = (0..h_idx * l_q * d_idx)
                .map(|_| lcg(&mut seed) * 0.3)
                .collect();
            let q_rot = backend.cast_bf16(
                &backend.tensor_from_f32(&q_vals, &TensorShape::new(vec![1, h_idx, l_q, d_idx]))?,
            )?;
            backend.eval(&q_rot)?;
            let past_len = to_i32(total_tok - l_q);

            // Exact 1-stage
            let w_ex =
                backend.qsa_select_topk_blocks(&q_rot, &k_pool, to_i32(n_blk), past_len, 4, 512)?;
            backend.eval(&w_ex)?;
            backend.synchronize()?;
            let t0 = Instant::now();
            let mut batch = backend.eval_batch();
            let mut outs = Vec::with_capacity(10);
            for _ in 0..10 {
                let o = backend.qsa_select_topk_blocks(
                    &q_rot,
                    &k_pool,
                    to_i32(n_blk),
                    past_len,
                    4,
                    512,
                )?;
                batch.push(&o);
                outs.push(o);
            }
            batch.eval()?;
            backend.synchronize()?;
            let exact_ms = t0.elapsed().as_secs_f64() * 1_000.0;
            drop(outs);

            // Quest P16 x K1024 and P16 x K512
            let mut q_ms = Vec::new();
            for &kp in &[1024usize, 512, 256] {
                let params = QsaQuestSelectParams {
                    valid_blocks: to_i32(n_blk),
                    valid_pages: to_i32(valid_pages),
                    past_len,
                    compress_ratio: 4,
                    block_topk: 512,
                    page_blocks: 16,
                    page_topk: to_i32(kp),
                };
                let w = backend.qsa_select_topk_quest(&q_rot, &k_pool, &bounds, params)?;
                backend.eval(&w)?;
                backend.synchronize()?;
                let tq = Instant::now();
                let mut qb = backend.eval_batch();
                let mut qouts = Vec::with_capacity(10);
                for _ in 0..10 {
                    let o = backend.qsa_select_topk_quest(&q_rot, &k_pool, &bounds, params)?;
                    qb.push(&o);
                    qouts.push(o);
                }
                qb.eval()?;
                backend.synchronize()?;
                q_ms.push((kp, tq.elapsed().as_secs_f64() * 1_000.0));
                drop(qouts);
            }

            eprintln!(
                "tok={total_tok:>6} (blk={n_blk:>6}) L_q={l_q:>4} | 10L exact={exact_ms:>8.2} ms | K1024={:>8.2} ms | K512={:>8.2} ms | K256={:>8.2} ms",
                q_ms[0].1, q_ms[1].1, q_ms[2].1
            );
        }
        backend.clear_cache();
    }

    // Also time 10x TQ4 sparse attention at 500K for L_q = 1 and L_q = 1024.
    let n_tok = 500_000usize;
    let n_blk = n_tok / 4;
    let k_bf16 = backend.cast_bf16(&backend.zeros_f32(&[1, 2, to_i32(n_tok), 256])?)?;
    let k_tq = backend.tq4_pack(&k_bf16, 0)?;
    let v_tq = backend.tq4_pack(&k_bf16, 0)?;
    drop(k_bf16);
    let mut b_eval = backend.eval_batch();
    b_eval.push(&k_tq.codes);
    b_eval.push(&k_tq.scales);
    b_eval.push(&v_tq.codes);
    b_eval.push(&v_tq.scales);
    b_eval.eval()?;
    backend.synchronize()?;

    for &l_q in &[1usize, 2, 1024] {
        let q = backend.cast_bf16(&backend.zeros_f32(&[1, 16, to_i32(l_q), 256])?)?;
        // Test BOTH coherent (same blocks) and scattered (different random blocks per query).
        for &(label, scatter) in &[("same", false), ("scattered", true)] {
            let mut ids = Vec::with_capacity(l_q * 512);
            for qi in 0..l_q {
                for b in 0..512 {
                    let raw = if scatter {
                        (b * 241 + qi * 97) % n_blk
                    } else {
                        (b * (n_blk / 512)).min(n_blk - 1)
                    };
                    ids.push(to_i32(raw));
                }
            }
            let tb = backend.tensor_from_i32(&ids, &TensorShape::new(vec![l_q, 512]))?;
            let past_len = to_i32(n_tok - l_q);
            let scale = 256.0_f32.powf(-0.5);
            let w = backend.qsa_tq4_attention(&q, &k_tq, &v_tq, Some(&tb), past_len, 4, scale)?;
            backend.eval(&w)?;
            backend.synchronize()?;
            let t0 = Instant::now();
            let mut ab = backend.eval_batch();
            let mut aouts = Vec::with_capacity(10);
            for _ in 0..10 {
                let o =
                    backend.qsa_tq4_attention(&q, &k_tq, &v_tq, Some(&tb), past_len, 4, scale)?;
                ab.push(&o);
                aouts.push(o);
            }
            ab.eval()?;
            backend.synchronize()?;
            let ms = t0.elapsed().as_secs_f64() * 1_000.0;
            eprintln!(
                "TQ4 sparse attn ({label:>9}) @ 500K L_q={l_q:>4}: 10L = {ms:.2} ms ({:.2} ms/L)",
                ms / 10.0
            );
            drop(aouts);
        }
    }

    // Measure 10x slice_update_inplace on 500K preallocated TQ4 buffers (does MLX donate or copy?).
    let upd_c = backend.zeros_u8(&[1, 2, 1024, 128])?;
    let upd_s = backend.zeros_f16(&[1, 2, 1024, 4])?;
    let mut k_bufs = Vec::with_capacity(10);
    for _ in 0..10 {
        let b = backend.zeros_u8(&[1, 2, 500_224, 128])?;
        backend.eval(&b)?;
        k_bufs.push(b);
    }
    backend.synchronize()?;
    let ts = Instant::now();
    let mut sb = backend.eval_batch();
    let mut next_bufs = Vec::with_capacity(10);
    for b in k_bufs {
        let n = backend.slice_update_inplace(b, &upd_c, &[0, 0, 4096, 0], &[1, 2, 5120, 128])?;
        sb.push(&n);
        next_bufs.push(n);
    }
    sb.eval()?;
    backend.synchronize()?;
    eprintln!(
        "10x slice_update_inplace (128MB each = 1.28GB, K only): {:.2} ms (upd_s={})",
        ts.elapsed().as_secs_f64() * 1_000.0,
        upd_s.nbytes().as_bytes()
    );
    drop(next_bufs);
    Ok(())
}

#[test]
#[ignore = "GPU profiler for L=1 vs L=2 Q8 linear (lm_head/GDN) in MTP verify"]
fn profile_mtp_l2_qmm() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let quant = oxil_backend::QuantArgs {
        group_size: 64,
        bits: 8,
        mode: "affine",
    };

    // 1. lm_head [248320, 2048] Q8
    let w_lm = backend.cast_bf16(&backend.zeros_f32(&[248_320, 2048])?)?;
    let q_lm = backend.quantize_affine(&w_lm, 64, 8)?;
    let (qw, qs, qb) = (q_lm.weight, q_lm.scales, q_lm.biases);
    drop(w_lm);
    let mut ev = backend.eval_batch();
    ev.push(&qw);
    ev.push(&qs);
    ev.push(&qb);
    ev.eval()?;
    backend.synchronize()?;

    for &m in &[1i32, 2, 3, 4] {
        let x = backend.cast_bf16(&backend.zeros_f32(&[1, m, 2048])?)?;
        let w = backend.quantized_matmul(&x, &qw, &qs, Some(&qb), quant)?;
        backend.eval(&w)?;
        backend.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..10 {
            let y = backend.quantized_matmul(&x, &qw, &qs, Some(&qb), quant)?;
            backend.eval(&y)?;
        }
        backend.synchronize()?;
        eprintln!(
            "lm_head [248320x2048 Q8] L={m}: {:.3} ms",
            t0.elapsed().as_secs_f64() * 100.0
        );
    }
    drop((qw, qs, qb));
    backend.clear_cache();

    // 2. 30x GDN in_proj_all [12352, 2048] Q8 (simulating 30 distinct layers ~ 800 MB)
    let w_gdn = backend.cast_bf16(&backend.zeros_f32(&[12_352, 2048])?)?;
    let q_gdn = backend.quantize_affine(&w_gdn, 64, 8)?;
    let (gw, gs, gb) = (q_gdn.weight, q_gdn.scales, q_gdn.biases);
    drop(w_gdn);
    let mut ev2 = backend.eval_batch();
    ev2.push(&gw);
    ev2.push(&gs);
    ev2.push(&gb);
    ev2.eval()?;
    backend.synchronize()?;
    for &m in &[1i32, 2, 4] {
        let x = backend.cast_bf16(&backend.zeros_f32(&[1, m, 2048])?)?;
        let w = backend.quantized_matmul(&x, &gw, &gs, Some(&gb), quant)?;
        backend.eval(&w)?;
        backend.synchronize()?;
        let t0 = Instant::now();
        let mut b = backend.eval_batch();
        let mut ys = Vec::with_capacity(30);
        for _ in 0..30 {
            let y = backend.quantized_matmul(&x, &gw, &gs, Some(&gb), quant)?;
            b.push(&y);
            ys.push(y);
        }
        b.eval()?;
        backend.synchronize()?;
        eprintln!(
            "30x GDN in_proj [12352x2048 Q8] L={m}: {:.3} ms",
            t0.elapsed().as_secs_f64() * 1_000.0
        );
        drop(ys);
    }
    Ok(())
}
