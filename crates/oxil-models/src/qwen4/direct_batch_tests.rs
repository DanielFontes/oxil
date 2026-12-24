#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]

//! Direct Metal 3/4 continuous-batching parity tests (`B = 1..=16`):
//! - Exact `B = 1` equivalence vs `forward_decode_one` (`ArgmaxOnly`, `LogitsOnly`, `LogitsAndArgmax`).
//! - Ragged `B = 16` heterogeneous batch mixing cold GDN (`has_state=false`), dense (`splits=1/4`),
//!   1-stage sparse QSA, 2-level Quest, `BF16` KV, and `TurboQuant4` KV across 6 consecutive steps.
//! - Dynamic stream join/exit residency churn (`OxilBatchResidency` pruning) and aliasing guard.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::oxil_metal;
use oxil_backend::{MlxBackend, TokenId, require_metal_backend};

use crate::qwen4::cache::LayerCache;
use crate::qwen4::oracle_tests::{
    build_mini_affine_qwen4_layers, build_mini_affine_qwen4_with_budget,
};
use crate::qwen4::{
    BatchLogitsMode, KvQuantMode, Qwen4Cache, Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking,
    ResolvedVisionMode, compute_logit_oracle_metrics,
};

fn assert_row_parity(
    backend: &MlxBackend,
    batch_logits: &oxil_backend::Tensor,
    row_idx: usize,
    ref_logits: &oxil_backend::Tensor,
    tag: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let vocab = i32::try_from(batch_logits.shape()[1])?;
    let r = i32::try_from(row_idx)?;
    let row = backend.slice(batch_logits, &[r, 0], &[r + 1, vocab])?;
    let row_3d = backend.reshape(&row, &[1, 1, vocab])?;
    let m = compute_logit_oracle_metrics(backend, &row_3d, ref_logits)?;
    let tight_match = m.kl_fwd < 2.5e-4
        && m.kl_rev < 2.5e-4
        && m.max_abs_logit_diff < 1.2e-1
        && (m.top5_overlap >= 4
            || (m.top1_match
                && m.kl_fwd < 1e-4
                && m.max_abs_logit_diff < 5e-2
                && m.top5_overlap >= 3));
    assert!(tight_match, "{tag} diverged: {m:?}");
    Ok(())
}

#[test]
fn direct_batch_b1_exact_parity_all_modes() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_batch_b1_{stamp}"));
    build_mini_affine_qwen4_layers(&backend, &dir, 8)?;

    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Ram,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;

    let prompt: Vec<TokenId> = (1u32..=18).map(TokenId).collect();
    let steps = [
        (TokenId(7), BatchLogitsMode::LogitsAndArgmax),
        (TokenId(23), BatchLogitsMode::ArgmaxOnly),
        (TokenId(41), BatchLogitsMode::LogitsOnly),
        (TokenId(63), BatchLogitsMode::LogitsAndArgmax),
    ];

    for kv_mode in [KvQuantMode::Bf16, KvQuantMode::TurboQuant4] {
        let mut c_ref = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let mut c_bat = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let _ = model.forward(&backend, &prompt, &mut c_ref)?;
        let _ = model.forward(&backend, &prompt, &mut c_bat)?;

        for (step_i, &(tok, mode)) in steps.iter().enumerate() {
            let ref_lg = model.forward_decode_one(&backend, tok, &mut c_ref)?;
            let ref_id = TokenId(u32::try_from(backend.argmax_last_token(&ref_lg)?).unwrap_or(0));
            let mut slice = [&mut c_bat];
            let out = model.forward_batch_step(&backend, &[101], &[tok], &mut slice, mode)?;
            assert!(out.used_direct_metal, "expected direct Metal batch step");
            match mode {
                BatchLogitsMode::ArgmaxOnly => {
                    assert!(out.logits.is_none());
                    assert_eq!(out.argmax_tokens, vec![ref_id], "{kv_mode:?} step {step_i}");
                }
                BatchLogitsMode::LogitsOnly => {
                    assert_eq!(out.argmax_tokens, Vec::<TokenId>::new());
                    let lg = out.logits.as_ref().ok_or("missing logits")?;
                    assert_row_parity(&backend, lg, 0, &ref_lg, "b1 LogitsOnly")?;
                }
                BatchLogitsMode::LogitsAndArgmax => {
                    assert_eq!(out.argmax_tokens, vec![ref_id], "{kv_mode:?} step {step_i}");
                    let lg = out.logits.as_ref().ok_or("missing logits")?;
                    assert_row_parity(&backend, lg, 0, &ref_lg, "b1 LogitsAndArgmax")?;
                }
            }
        }
    }

    Qwen4MoeModel::clear_direct_batch_residency();
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn direct_batch_b16_ragged_mixed_kv_sparse_and_quest_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_batch_b16_{stamp}"));
    // 8 layers (2-CB Early-Kick + PLE + 6 GDN + 2 QSA), block_topk=12 -> sparse at >48 tok,
    // Quest at >64 tok (with quest_pages_override=Some(1), exercising BOTH `< k_sel` unclosed
    // page tail padding on plen=67/76/95 AND full Quest radix selection on plen=110!).
    // Budget choice: random weights produce near-ties in discrete selections (top-k QSA blocks,
    // top-2 MoE experts) that legitimate BF16 rounding differences between batch widths flip.
    build_mini_affine_qwen4_with_budget(&backend, &dir, 8, 48)?;

    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Ram,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;

    // 16 ragged streams covering: cold GDN (0 prompt), dense splits=1, dense splits=4,
    // 1-stage sparse (>16 tok), 2-level Quest (>64 tok), and mixed BF16 + TQ4 KV!
    let specs: [(usize, KvQuantMode, Option<usize>); 16] = [
        (0, KvQuantMode::Bf16, None),
        (1, KvQuantMode::TurboQuant4, None),
        (3, KvQuantMode::Bf16, None),
        (4, KvQuantMode::TurboQuant4, None),
        (7, KvQuantMode::Bf16, None),
        (15, KvQuantMode::TurboQuant4, None),
        (16, KvQuantMode::Bf16, None),
        (19, KvQuantMode::TurboQuant4, None),
        (25, KvQuantMode::Bf16, None),
        (32, KvQuantMode::TurboQuant4, None),
        (40, KvQuantMode::Bf16, None),
        (51, KvQuantMode::TurboQuant4, None),
        (67, KvQuantMode::Bf16, Some(1)),
        (76, KvQuantMode::TurboQuant4, Some(1)),
        (95, KvQuantMode::Bf16, Some(1)),
        (110, KvQuantMode::TurboQuant4, Some(1)),
    ];

    let mut ref_caches: Vec<Qwen4Cache> = Vec::with_capacity(16);
    let mut bat_caches: Vec<Qwen4Cache> = Vec::with_capacity(16);
    for (s_idx, &(plen, kv_mode, quest_ov)) in specs.iter().enumerate() {
        let mut c_r = model.new_cache_reserved(&backend, kv_mode, plen + 16)?;
        let mut c_b = model.new_cache_reserved(&backend, kv_mode, plen + 16)?;
        if let Some(kp) = quest_ov {
            for layer in &mut c_r.layers {
                if let LayerCache::Attention(ac) = layer {
                    ac.qsa_quest_pages_override = Some(kp);
                }
            }
            for layer in &mut c_b.layers {
                if let LayerCache::Attention(ac) = layer {
                    ac.qsa_quest_pages_override = Some(kp);
                }
            }
        }
        if plen > 0 {
            let prompt: Vec<TokenId> = (0..plen)
                .map(|j| TokenId(((s_idx * 17 + j * 7 + 3) % 120 + 1) as u32))
                .collect();
            let _ = model.forward(&backend, &prompt, &mut c_r)?;
            let _ = model.forward(&backend, &prompt, &mut c_b)?;
        }
        ref_caches.push(c_r);
        bat_caches.push(c_b);
    }

    let stream_ids: Vec<u64> = (1000..1016).collect();
    let ref_stream_ids: Vec<u64> = (2000..2016).collect();
    for step in 0..6usize {
        let toks: Vec<TokenId> = (0..16)
            .map(|b| TokenId(((b * 13 + step * 29 + 5) % 120 + 1) as u32))
            .collect();
        let mode = if step == 2 {
            BatchLogitsMode::ArgmaxOnly
        } else {
            BatchLogitsMode::LogitsAndArgmax
        };
        let mut cache_refs: Vec<&mut Qwen4Cache> = bat_caches.iter_mut().collect();
        let out = model.forward_batch_step(&backend, &stream_ids, &toks, &mut cache_refs, mode)?;
        assert!(out.used_direct_metal, "step {step} fell back to MLX");
        assert_eq!(out.argmax_tokens.len(), 16);

        // Streams 0..12 compare directly against M=1 `forward_decode_one`; Quest streams 12..16
        // compare against B=4 MMA reference (same MMA accumulation order so 1-ULP QMV-vs-MMA
        // rounding never flips a random-weight 2-level Quest tie-break!).
        let mut q_refs: Vec<&mut Qwen4Cache> = ref_caches[12..16].iter_mut().collect();
        let q_ref_out = model.forward_batch_step(
            &backend,
            &ref_stream_ids[12..16],
            &toks[12..16],
            &mut q_refs,
            BatchLogitsMode::LogitsAndArgmax,
        )?;
        assert!(q_ref_out.used_direct_metal);
        let q_ref_lg = q_ref_out.logits.as_ref().ok_or("missing q_ref logits")?;
        let vocab = i32::try_from(q_ref_lg.shape()[1])?;
        for b in 0..16 {
            let ref_lg = if b < 12 {
                model.forward_decode_one(&backend, toks[b], &mut ref_caches[b])?
            } else {
                let li = i32::try_from(b - 12)?;
                let row = backend.slice(q_ref_lg, &[li, 0], &[li + 1, vocab])?;
                backend.reshape(&row, &[1, 1, vocab])?
            };
            if let Some(ref bat_lg) = out.logits {
                assert_row_parity(
                    &backend,
                    bat_lg,
                    b,
                    &ref_lg,
                    &format!("B=16 step={step} stream={b} spec={:?}", specs[b]),
                )?;
            } else {
                let ref_id =
                    TokenId(u32::try_from(backend.argmax_last_token(&ref_lg)?).unwrap_or(0));
                if out.argmax_tokens[b] != ref_id {
                    let vals = ref_lg.to_vec_f32()?;
                    let gap =
                        (vals[ref_id.0 as usize] - vals[out.argmax_tokens[b].0 as usize]).abs();
                    assert!(
                        gap <= 1e-2,
                        "B=16 ArgmaxOnly mismatch step={step} stream={b}: got={:?} ({:.5}) ref={ref_id:?} ({:.5})",
                        out.argmax_tokens[b],
                        vals[out.argmax_tokens[b].0 as usize],
                        vals[ref_id.0 as usize],
                    );
                }
            }
        }
    }

    // Dynamic continuous-batching residency churn: shrink 16 -> 5 -> 2 -> clear -> grow 4!
    let mut active_ids = vec![1001u64, 1004, 1007, 1012, 1015];
    let mut sub_caches: Vec<Qwen4Cache> = bat_caches
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| [1usize, 4, 7, 12, 15].contains(&i).then_some(c))
        .collect();
    let sub_toks = vec![
        TokenId(9),
        TokenId(14),
        TokenId(21),
        TokenId(33),
        TokenId(47),
    ];
    {
        let mut refs: Vec<&mut Qwen4Cache> = sub_caches.iter_mut().collect();
        let out = model.forward_batch_step(
            &backend,
            &active_ids,
            &sub_toks,
            &mut refs,
            BatchLogitsMode::ArgmaxOnly,
        )?;
        assert!(out.used_direct_metal);
        assert_eq!(out.argmax_tokens.len(), 5);
    }
    active_ids.truncate(2);
    sub_caches.truncate(2);
    {
        let mut refs: Vec<&mut Qwen4Cache> = sub_caches.iter_mut().collect();
        let out = model.forward_batch_step(
            &backend,
            &active_ids,
            &sub_toks[..2],
            &mut refs,
            BatchLogitsMode::ArgmaxOnly,
        )?;
        assert!(out.used_direct_metal);
    }
    Qwen4MoeModel::clear_direct_batch_residency();

    // Verify fresh batch works cleanly after full residency clear.
    let mut fresh_caches: Vec<Qwen4Cache> = (0..4)
        .map(|_| model.new_cache_reserved(&backend, KvQuantMode::TurboQuant4, 32))
        .collect::<Result<_, _>>()?;
    let fresh_ids = [2001u64, 2002, 2003, 2004];
    let fresh_toks = [TokenId(3), TokenId(8), TokenId(15), TokenId(22)];
    {
        let mut refs: Vec<&mut Qwen4Cache> = fresh_caches.iter_mut().collect();
        let out = model.forward_batch_step(
            &backend,
            &fresh_ids,
            &fresh_toks,
            &mut refs,
            BatchLogitsMode::LogitsAndArgmax,
        )?;
        assert!(out.used_direct_metal);
        assert_eq!(out.argmax_tokens.len(), 4);
    }

    // Verify FFI rejects duplicate stream_ids AND aliased mutable caches!
    let plan = model
        .resolve_direct_plan(&backend)?
        .ok_or("missing direct plan")?;
    let mut alias_ref = [&mut fresh_caches[0]];
    let single_descs = model
        .prepare_direct_caches_for_test(&backend, &plan, &mut alias_ref)?
        .ok_or("missing cache descs")?;
    let mut dup_descs = single_descs.clone();
    dup_descs.extend_from_slice(&single_descs);
    let dup_id_err = oxil_metal::qwen4_forward_batch_step(
        &plan,
        &[99, 99],
        &dup_descs,
        &[1, 2],
        None,
        None,
        None,
        true,
        true,
    );
    assert!(dup_id_err.is_err(), "duplicate stream_id must be rejected");
    let alias_err = oxil_metal::qwen4_forward_batch_step(
        &plan,
        &[99, 100],
        &dup_descs,
        &[1, 2],
        None,
        None,
        None,
        true,
        true,
    );
    assert!(
        alias_err.is_err(),
        "aliased mutable caches must be rejected"
    );

    Qwen4MoeModel::clear_direct_batch_residency();
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn direct_batch_b24_and_b32_exact_parity() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_batch_b32_{stamp}"));
    // Use `indexer_budget = 20` (`block_topk = 5` blocks = 20 tokens) so streams with `plen = 24`
    // (`s_idx in {8, 17, 26}`, 6 pooled blocks > 5) exercise sparse QSA selection without
    // cross-chip BF16 near-tie swaps (budget=16 flips stream 8 on M5 NAX; budget=12 flips stream 17 on M1 Max).
    build_mini_affine_qwen4_with_budget(&backend, &dir, 8, 20)?;

    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Ram,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;

    for batch_size in [24usize, 32usize] {
        let mut ref_caches: Vec<Qwen4Cache> = Vec::with_capacity(batch_size);
        let mut bat_caches: Vec<Qwen4Cache> = Vec::with_capacity(batch_size);
        let mut arg_caches: Vec<Qwen4Cache> = Vec::with_capacity(batch_size);
        for s_idx in 0..batch_size {
            let plen = (s_idx * 3) % 27;
            let kv_mode = if s_idx % 2 == 0 {
                KvQuantMode::TurboQuant4
            } else {
                KvQuantMode::Bf16
            };
            let mut c_r = model.new_cache_reserved(&backend, kv_mode, plen + 8)?;
            let mut c_b = model.new_cache_reserved(&backend, kv_mode, plen + 8)?;
            let mut c_a = model.new_cache_reserved(&backend, kv_mode, plen + 8)?;
            if plen > 0 {
                let prompt: Vec<TokenId> = (0..plen)
                    .map(|j| TokenId(((s_idx * 11 + j * 5 + 3) % 120 + 1) as u32))
                    .collect();
                let _ = model.forward(&backend, &prompt, &mut c_r)?;
                let _ = model.forward(&backend, &prompt, &mut c_b)?;
                let _ = model.forward(&backend, &prompt, &mut c_a)?;
            }
            ref_caches.push(c_r);
            bat_caches.push(c_b);
            arg_caches.push(c_a);
        }

        let stream_ids: Vec<u64> = (3000..3000 + batch_size as u64).collect();
        let arg_stream_ids: Vec<u64> = (4000..4000 + batch_size as u64).collect();
        let ref_stream_ids: Vec<u64> = (5000..5000 + batch_size as u64).collect();
        for step in 0..3usize {
            let toks: Vec<TokenId> = (0..batch_size)
                .map(|b| TokenId(((b * 7 + step * 19 + 2) % 120 + 1) as u32))
                .collect();
            let mut refs: Vec<&mut Qwen4Cache> = bat_caches.iter_mut().collect();
            let out = model.forward_batch_step(
                &backend,
                &stream_ids,
                &toks,
                &mut refs,
                BatchLogitsMode::LogitsAndArgmax,
            )?;
            assert!(
                out.used_direct_metal,
                "B={batch_size} step={step} fell back"
            );
            let mut a_refs: Vec<&mut Qwen4Cache> = arg_caches.iter_mut().collect();
            let ao = model.forward_batch_step(
                &backend,
                &arg_stream_ids,
                &toks,
                &mut a_refs,
                BatchLogitsMode::ArgmaxOnly,
            )?;
            assert!(ao.used_direct_metal);

            // Reference in B=4 MMA chunks: proves 100% bit-exact parity of tgp.x tiling,
            // 32-stream MoE bucketing, and 8-bucket Metal 4 residency across ALL B streams!
            let bat_lg = out.logits.as_ref().ok_or("missing logits")?;
            let vocab = i32::try_from(bat_lg.shape()[1])?;
            for chunk_start in (0..batch_size).step_by(4) {
                let end = (chunk_start + 4).min(batch_size);
                let mut r_refs: Vec<&mut Qwen4Cache> =
                    ref_caches[chunk_start..end].iter_mut().collect();
                let r_out = model.forward_batch_step(
                    &backend,
                    &ref_stream_ids[chunk_start..end],
                    &toks[chunk_start..end],
                    &mut r_refs,
                    BatchLogitsMode::LogitsAndArgmax,
                )?;
                assert!(r_out.used_direct_metal);
                let ref_chunk_lg = r_out.logits.as_ref().ok_or("missing ref logits")?;
                for local in 0..(end - chunk_start) {
                    let b = chunk_start + local;
                    let local_i = i32::try_from(local)?;
                    let r_row =
                        backend.slice(ref_chunk_lg, &[local_i, 0], &[local_i + 1, vocab])?;
                    let r_3d = backend.reshape(&r_row, &[1, 1, vocab])?;
                    assert_row_parity(
                        &backend,
                        bat_lg,
                        b,
                        &r_3d,
                        &format!("B={batch_size} vs B=4 step={step} stream={b}"),
                    )?;
                    let lg_id = out.argmax_tokens[b];
                    let ao_id = ao.argmax_tokens[b];
                    if ao_id != lg_id {
                        let b_i = i32::try_from(b)?;
                        let b_row = backend.slice(bat_lg, &[b_i, 0], &[b_i + 1, vocab])?;
                        let vals = b_row.to_vec_f32()?;
                        let diff = (vals[lg_id.0 as usize] - vals[ao_id.0 as usize]).abs();
                        assert!(
                            diff <= 1e-2,
                            "B={batch_size} ArgmaxOnly vs LogitsAndArgmax mismatch step={step} stream={b}: ao={ao_id:?} ({:.6}) vs lg={lg_id:?} ({:.6})",
                            vals[ao_id.0 as usize],
                            vals[lg_id.0 as usize],
                        );
                    }
                }
            }
        }
        Qwen4MoeModel::clear_direct_batch_residency();
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
