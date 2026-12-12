//! GPU verification tests for Milestone 4A: O(1) 4-token ring-buffer pooling and
//! 2-level RoPE-aware Cauchy-Schwarz admissible `Quest`-QSA top-512 selection up to 1M tokens.

use std::collections::HashSet;
use std::time::Instant;

use oxil_backend::{BackendError, ComputeBackend, QsaQuestSelectParams, Tensor, TensorShape};

fn lcg_val(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = f32::from(u16::try_from((*state >> 40) & 0xFFFF).unwrap_or(0));
    (bits / 32_768.0) - 1.0
}

fn to_i32(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(0)
}

fn to_i64(v: usize) -> i64 {
    i64::try_from(v).unwrap_or(0)
}

fn verify_strictly_ascending(ids: &[i64], limit: i64) -> Result<(), BackendError> {
    if ids.len() != 512 {
        return Err(BackendError::InvalidShape(format!(
            "expected 512 selected blocks, got {}",
            ids.len()
        )));
    }
    for (idx, &v) in ids.iter().enumerate() {
        if v < 0 || v >= limit {
            return Err(BackendError::InvalidShape(format!(
                "block id {v} at pos {idx} out of range [0, {limit})"
            )));
        }
        if idx > 0 && v <= ids[idx - 1] {
            return Err(BackendError::InvalidShape(format!(
                "non-ascending block ids at pos {idx}: {} <= {}",
                v,
                ids[idx - 1]
            )));
        }
    }
    Ok(())
}

fn verify_rope_page_admissibility(
    k_pool_f: &[f32],
    bounds_f: &[f32],
    q_f: &[f32],
    l_q: usize,
    pages: &[usize],
) {
    let page_blk = 16usize;
    let h_idx = 4usize;
    let d_idx = 128usize;
    let stride = 288usize;
    let inv_sqrt_d = 1.0_f32 / 128.0_f32.sqrt();
    for &p in pages {
        let bp = &bounds_f[p * stride..(p + 1) * stride];
        let mut u_bound = 0.0_f32;
        for h in 0..h_idx {
            let mut dot = 0.0_f32;
            for j in 0..32 {
                let q0 = q_f[h * l_q * d_idx + j];
                let q1 = q_f[h * l_q * d_idx + j + 32];
                let box_ub = (q0 * bp[j]).max(q0 * bp[128 + j])
                    + (q1 * bp[j + 32]).max(q1 * bp[128 + j + 32]);
                let cs_ub = (q0 * q0 + q1 * q1).sqrt() * bp[256 + j];
                dot += box_ub.min(cs_ub);
            }
            for d in 64..128 {
                let qv = q_f[h * l_q * d_idx + d];
                dot += (qv * bp[d]).max(qv * bp[128 + d]);
            }
            if dot > 0.0 {
                u_bound += dot;
            }
        }
        u_bound *= inv_sqrt_d;
        for b in (p * page_blk)..((p + 1) * page_blk) {
            let mut s_exact = 0.0_f32;
            for h in 0..h_idx {
                let mut dot = 0.0_f32;
                for d in 0..d_idx {
                    dot += q_f[h * l_q * d_idx + d] * k_pool_f[b * d_idx + d];
                }
                if dot > 0.0 {
                    s_exact += dot;
                }
            }
            s_exact *= inv_sqrt_d;
            assert!(
                u_bound + 1e-4 >= s_exact,
                "RoPE-Quest admissibility violated at page {p} block {b}: U={u_bound} < S={s_exact}"
            );
        }
    }
}

#[test]
fn ring_buffer_pool_aligned_matches_full_history_exact() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let total_toks = 517usize;
    let d_idx = 128usize;
    let compress = 4i32;

    let mut seed = 0xA11C_E4A1_u64;
    let raw_data: Vec<f32> = (0..total_toks * d_idx)
        .map(|_| lcg_val(&mut seed) * 0.5)
        .collect();
    let norm_data: Vec<f32> = (0..d_idx).map(|_| lcg_val(&mut seed) * 0.1).collect();

    let raw_all = backend.cast_bf16(
        &backend.tensor_from_f32(&raw_data, &TensorShape::new(vec![1, total_toks, d_idx]))?,
    )?;
    let k_norm =
        backend.cast_bf16(&backend.tensor_from_f32(&norm_data, &TensorShape::new(vec![d_idx]))?)?;

    let ref_pooled =
        backend.qsa_pool_keys(&raw_all, &k_norm, 0, compress, 64, 10_000_000.0, 1e-6)?;

    let splits = [1usize, 1, 1, 2, 3, 5, 17, 64, 129, 294];
    assert_eq!(splits.iter().sum::<usize>(), total_toks);

    let mut tail: Option<Tensor> = None;
    let mut tail_len = 0usize;
    let mut block_offset = 0i32;
    let mut pooled_parts: Vec<Tensor> = Vec::new();
    let mut pos = 0usize;

    for chunk_len in splits {
        let end = pos + chunk_len;
        let chunk = backend.slice(&raw_all, &[0, to_i32(pos), 0], &[1, to_i32(end), 128])?;
        let combined = match tail.take() {
            Some(t) if tail_len > 0 => backend.concat2(&t, &chunk, 1)?,
            _ => chunk,
        };
        let comb_len = tail_len + chunk_len;
        let n_blk = comb_len / 4;
        let aligned_len = n_blk * 4;
        let rem = comb_len - aligned_len;
        if n_blk > 0 {
            let aligned = if rem == 0 {
                combined
            } else {
                let a = backend.slice(&combined, &[0, 0, 0], &[1, to_i32(aligned_len), 128])?;
                let next_t = backend.slice(
                    &combined,
                    &[0, to_i32(aligned_len), 0],
                    &[1, to_i32(comb_len), 128],
                )?;
                tail = Some(next_t);
                a
            };
            let part = backend.qsa_pool_aligned_blocks(
                &aligned,
                &k_norm,
                block_offset,
                compress,
                64,
                10_000_000.0,
                1e-6,
            )?;
            block_offset += to_i32(n_blk);
            pooled_parts.push(part);
        } else {
            tail = Some(combined);
        }
        tail_len = rem;
        pos = end;
    }
    assert_eq!(tail_len, total_toks % 4);
    assert_eq!(block_offset, 129);

    let mut stitched = pooled_parts.remove(0);
    for p in pooled_parts {
        stitched = backend.concat2(&stitched, &p, 2)?;
    }
    let ref_v = ref_pooled.to_vec_f32()?;
    let got_v = stitched.to_vec_f32()?;
    let max_diff = ref_v
        .iter()
        .zip(got_v.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff == 0.0,
        "ring-buffer pooling must be bit-identical to full-history pooling, max_diff={max_diff}"
    );
    Ok(())
}

#[test]
fn quest_rope_pages_admissibility_and_65k_prefill_recall() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    let n_blk = 16_389usize; // 1,024 full P16 pages + 5 blocks in partial trailing page 1,024.
    let page_blk = 16usize;
    let valid_pages = n_blk / page_blk;
    let h_idx = 4usize;
    let d_idx = 128usize;
    let l_q = 4usize;
    let past_len = to_i32(n_blk * 4 - l_q);

    let mut seed = 0xC0DE_6553_u64;
    let mut k_data = vec![0.0_f32; n_blk * d_idx];
    for p in 0..=valid_pages {
        let mut center = [0.0_f32; 128];
        for c in &mut center {
            *c = lcg_val(&mut seed) * 0.4;
        }
        let b_end = ((p + 1) * page_blk).min(n_blk);
        for b in (p * page_blk)..b_end {
            for d in 0..d_idx {
                k_data[b * d_idx + d] = center[d] + lcg_val(&mut seed) * 0.04;
            }
        }
    }

    let mut q_vec = [0.0_f32; 128];
    for (d, slot) in q_vec.iter_mut().enumerate() {
        *slot = if d % 2 == 0 { 0.35 } else { -0.25 };
    }
    let planted_hot = [13usize, 2_048, 8_195, 12_345, 16_388];
    for &hot_b in &planted_hot {
        for d in 0..d_idx {
            k_data[hot_b * d_idx + d] = q_vec[d] * 3.0;
        }
    }

    let mut q_data = vec![0.0_f32; h_idx * l_q * d_idx];
    for h in 0..h_idx {
        for qi in 0..l_q {
            let base = (h * l_q + qi) * d_idx;
            q_data[base..base + d_idx].copy_from_slice(&q_vec);
        }
    }

    let k_pool = backend.cast_bf16(
        &backend.tensor_from_f32(&k_data, &TensorShape::new(vec![1, 1, n_blk, d_idx]))?,
    )?;
    let q_rot = backend.cast_bf16(
        &backend.tensor_from_f32(&q_data, &TensorShape::new(vec![1, h_idx, l_q, d_idx]))?,
    )?;

    let b0 = backend.qsa_build_quest_pages(&k_pool, 0, 512, 16)?;
    let b1 = backend.qsa_build_quest_pages(&k_pool, 512, 1024, 16)?;
    let bounds = backend.concat2(&b0, &b1, 2)?;

    verify_rope_page_admissibility(
        &k_pool.to_vec_f32()?,
        &bounds.to_vec_f32()?,
        &q_rot.to_vec_f32()?,
        l_q,
        &[0, 128, 512, 771, 1023],
    );

    let exact_top =
        backend.qsa_select_topk_blocks(&q_rot, &k_pool, to_i32(n_blk), past_len, 4, 512)?;
    // Use page_topk = 512 (50% pages) so 2-level Quest executes at 65K.
    let quest_top = backend.qsa_select_topk_quest(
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

    let exact_ids = exact_top.to_vec_i64()?;
    let quest_ids = quest_top.to_vec_i64()?;
    let last_row_exact = &exact_ids[(l_q - 1) * 512..l_q * 512];
    let last_row_quest = &quest_ids[(l_q - 1) * 512..l_q * 512];
    verify_strictly_ascending(last_row_quest, to_i64(n_blk))?;

    let q_set: HashSet<i64> = last_row_quest.iter().copied().collect();
    for &hot_b in &planted_hot {
        assert!(
            q_set.contains(&to_i64(hot_b)),
            "missed planted hot block {hot_b} at 65K tokens"
        );
    }
    let overlap = last_row_exact
        .iter()
        .filter(|id| q_set.contains(id))
        .count();
    assert!(
        overlap >= 500,
        "expected >= 500/512 exact overlap on clustered 65K keys, got {overlap}/512"
    );
    Ok(())
}

#[test]
fn quest_rope_1m_tokens_needle_recall_and_latency() -> Result<(), BackendError> {
    let backend = oxil_backend::require_metal_backend!();
    // 262,147 blocks = 1,048,588 tokens (16,384 full P16 pages + 3-block partial trailing page).
    let n_blk = 262_147usize;
    let valid_pages = n_blk / 16;
    let h_idx = 4usize;
    let d_idx = 128usize;

    let mut k_data = vec![0.0_f32; n_blk * d_idx];
    for b in 0..n_blk {
        let phase = f32::from(u8::try_from((b / 16) % 16).unwrap_or(0)) * 0.05 - 0.4;
        let base = b * d_idx;
        for d in 0..d_idx {
            k_data[base + d] = if d % 4 == 0 { phase } else { -phase * 0.5 };
        }
    }

    let q_vec: Vec<f32> = (0..d_idx)
        .map(|d| if d % 2 == 0 { 0.4 } else { -0.3 })
        .collect();
    let needles = [19usize, 131_075, 262_143, 262_146];
    for &nb in &needles {
        let base = nb * d_idx;
        for d in 0..d_idx {
            k_data[base + d] = q_vec[d] * 4.0;
        }
    }

    let mut q_data = Vec::with_capacity(h_idx * d_idx);
    for _ in 0..h_idx {
        q_data.extend_from_slice(&q_vec);
    }

    let k_pool = backend.cast_bf16(
        &backend.tensor_from_f32(&k_data, &TensorShape::new(vec![1, 1, n_blk, d_idx]))?,
    )?;
    let q_rot = backend.cast_bf16(
        &backend.tensor_from_f32(&q_data, &TensorShape::new(vec![1, h_idx, 1, d_idx]))?,
    )?;
    let bounds = backend.qsa_build_quest_pages(&k_pool, 0, to_i32(valid_pages), 16)?;
    backend.eval(&bounds)?;

    let params = QsaQuestSelectParams {
        valid_blocks: to_i32(n_blk),
        valid_pages: to_i32(valid_pages),
        past_len: to_i32(n_blk * 4 - 1),
        compress_ratio: 4,
        block_topk: 512,
        page_blocks: 16,
        page_topk: 1_024,
    };

    let top_blocks = backend.qsa_select_topk_quest(&q_rot, &k_pool, &bounds, params)?;
    let ids = top_blocks.to_vec_i64()?;
    verify_strictly_ascending(&ids, to_i64(n_blk))?;

    let selected: HashSet<i64> = ids.iter().copied().collect();
    for &nb in &needles {
        assert!(
            selected.contains(&to_i64(nb)),
            "1M-token Quest-RoPE selector missed planted needle block {nb}"
        );
    }

    let mut warm = backend.eval_batch();
    let warm_out = backend.qsa_select_topk_quest(&q_rot, &k_pool, &bounds, params)?;
    warm.push(&warm_out);
    warm.eval()?;
    backend.synchronize()?;

    let t0 = Instant::now();
    let mut batch = backend.eval_batch();
    let mut outs = Vec::with_capacity(10);
    for _ in 0..10 {
        let out = backend.qsa_select_topk_quest(&q_rot, &k_pool, &bounds, params)?;
        batch.push(&out);
        outs.push(out);
    }
    batch.eval()?;
    backend.synchronize()?;
    let total_10l_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    eprintln!(
        "Quest-RoPE P16xK1024 @ 1,048,588 tokens: 10 layers batched = {total_10l_ms:.3} ms ({:.3} ms/layer)",
        total_10l_ms / 10.0
    );
    assert!(
        total_10l_ms < 30.0,
        "1M-token 10-layer Quest-RoPE unexpectedly slow: {total_10l_ms:.3} ms"
    );
    Ok(())
}
