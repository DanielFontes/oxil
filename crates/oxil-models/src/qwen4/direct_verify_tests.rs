#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]

//! Extended Direct Metal verification tests: 8-layer 2-CB Early-Kick (`kick_end = 4`),
//! `need_logits = false` fused tile-argmax parity, mid-trunk `fork_idx = 2 > 0`, trunk-win
//! rollback, `need_hidden = true` MTP hidden parity, and caller-owned tap capture parity.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::{TokenId, require_metal_backend};

use crate::qwen4::oracle_tests::{
    build_mini_affine_qwen4_layers, build_mini_affine_qwen4_with_budget,
};
use crate::qwen4::spec_tree::{SpecTreePlan, linear_parents};
use crate::qwen4::{
    DFlashTapMode, KvQuantMode, Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking,
    ResolvedVisionMode, compare_layer_traces, compute_logit_oracle_metrics,
};

#[test]
fn direct_qwen4_early_kick_tile_argmax_mid_fork_hidden_and_owned_taps()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_dir_v018_{stamp}"));
    // 8 layers -> exercises 2-CB Early-Kick (`CB_0 = 0..4`, `CB_1 = 4..8`) + 2 QSA layers + PLE!
    build_mini_affine_qwen4_layers(&backend, &dir, 8)?;

    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Mmap,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;

    let prompt: Vec<TokenId> = (1u32..=20).map(TokenId).collect();
    let block: Vec<TokenId> = [7u32, 19, 31, 44, 58, 72, 85, 99]
        .into_iter()
        .map(TokenId)
        .collect();
    let tap_layers = [1usize, 3, 5];
    let tap_width = tap_layers.len() * model.config().hidden_size;

    for kv_mode in [KvQuantMode::Bf16, KvQuantMode::TurboQuant4] {
        // 1. 8-layer Early-Kick: `need_logits = false` (fused tile-argmax) + `need_hidden = true`
        //    + owned tap capture + trunk-win partial rollback (`keep = 3`) vs MLX reference!
        let mut c_mlx = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let mut c_dir = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let _ = model.forward(&backend, &prompt, &mut c_mlx)?;
        let _ = model.forward(&backend, &prompt, &mut c_dir)?;

        let (mlx_logits, mlx_hidden, mlx_state, mlx_taps) = model.forward_verify_batch_tapped(
            &backend,
            &block,
            &mut c_mlx,
            &tap_layers,
            DFlashTapMode::PostNextHcMix,
        )?;
        let mlx_argmax = backend.argmax_tokens(&mlx_logits)?;
        model.commit_verify_state(&backend, &mut c_mlx, mlx_state, 3)?;

        let lin_block = linear_parents(block.len());
        let dir_out = model
            .try_forward_verify_direct(
                &backend,
                &block,
                &lin_block,
                &mut c_dir,
                &tap_layers,
                DFlashTapMode::PostNextHcMix,
                false,
                true,
            )?
            .ok_or("expected direct metal plan for 8-layer model")?;
        assert!(dir_out.logits.is_none());
        let dir_argmax: Vec<i32> = dir_out
            .argmax_tokens
            .iter()
            .map(|&x| x.cast_signed())
            .collect();
        assert_eq!(
            dir_argmax, mlx_argmax,
            "8-layer Early-Kick fused tile-argmax diverged ({kv_mode:?})"
        );
        let dir_hidden = dir_out.target_hiddens.ok_or("missing direct hidden")?;
        let mut per_tok_l2 = Vec::with_capacity(block.len());
        let hyper_w = i32::try_from(model.config().hc_count * model.config().hidden_size)?;
        for t in 0..block.len() {
            let ti = i32::try_from(t)?;
            let dh = backend.slice(&dir_hidden, &[0, ti, 0], &[1, ti + 1, hyper_w])?;
            let mh = backend.slice(&mlx_hidden, &[0, ti, 0], &[1, ti + 1, hyper_w])?;
            per_tok_l2.push(compare_layer_traces(&[dh], &[mh])?[0].rel_l2);
        }
        per_tok_l2.sort_by(f32::total_cmp);
        let median_rel_l2 = per_tok_l2[per_tok_l2.len() / 2];
        let h_trace = compare_layer_traces(&[dir_hidden], &[mlx_hidden])?;
        let (max_med_l2, max_agg_l2, max_abs) = match kv_mode {
            KvQuantMode::Bf16 => (1.5e-2, 3.0e-2, 2.0e-2),
            KvQuantMode::TurboQuant4 => (2.5e-2, 3.5e-2, 5.0e-2),
        };
        assert!(
            median_rel_l2 < max_med_l2
                && h_trace[0].rel_l2 < max_agg_l2
                && h_trace[0].max_abs_diff < max_abs,
            "direct target_hiddens diverged ({kv_mode:?}): median={median_rel_l2:.5}, agg={:?}",
            h_trace[0]
        );

        let kept_tap = model
            .commit_verify_direct(
                &backend,
                &mut c_dir,
                &dir_out.state,
                &[0, 1, 2],
                tap_width,
                false,
            )?
            .ok_or("expected owned kept taps")?;
        let ref_taps = backend.slice(
            mlx_taps.as_ref().ok_or("missing mlx taps")?,
            &[0, 0, 0],
            &[1, 3, i32::try_from(tap_width)?],
        )?;
        let t_trace = compare_layer_traces(&[kept_tap.0], &[ref_taps])?;
        assert!(
            t_trace[0].rel_l2 < max_agg_l2,
            "owned kept taps diverged ({kv_mode:?}): {:?}",
            t_trace[0]
        );

        // Follow-up decode after trunk-win rollback (keep = 3) must match unfused reference!
        let (follow_ref, _) =
            model.forward_decode_reference_one(&backend, TokenId(23), &mut c_mlx, false)?;
        let (follow_dir, _) =
            model.forward_decode_one_audited(&backend, TokenId(23), &mut c_dir, false)?;
        let fm = compute_logit_oracle_metrics(&backend, &follow_dir, &follow_ref)?;
        assert!(
            fm.kl_fwd < 5e-4 && fm.top1_match,
            "post-trunk-rollback follow-up diverged ({kv_mode:?}): {fm:?}"
        );

        // 2. Mid-trunk fork (`fork_idx = 2 > 0`, `trunk_len = 5`): commit winning alt path
        //    `[0, 1, 2, 5, 6, 7]` and verify against sequential `[b0, b1, b2, b5, b6, b7]`!
        let mut c_tree = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let mut c_seq = model.new_cache_reserved(&backend, kv_mode, 64)?;
        let _ = model.forward(&backend, &prompt, &mut c_tree)?;
        let _ = model.forward(&backend, &prompt, &mut c_seq)?;

        let plan = SpecTreePlan::two_branch(block.clone(), 5, 2);
        let tree_out = model
            .try_forward_verify_direct(
                &backend,
                &plan.tokens,
                &plan.parents,
                &mut c_tree,
                &[],
                DFlashTapMode::LayerOutputMean,
                true,
                false,
            )?
            .ok_or("expected direct metal plan for mid-trunk fork")?;
        let tree_logits = tree_out.logits.ok_or("missing mid-fork tree logits")?;
        let alt_indices = [0usize, 1, 2, 5, 6, 7];
        let _ = model.commit_verify_direct(
            &backend,
            &mut c_tree,
            &tree_out.state,
            &alt_indices,
            0,
            false,
        )?;

        let alt_seq: Vec<TokenId> = alt_indices.iter().map(|&i| block[i]).collect();
        let vocab_i32 = i32::try_from(model.config().vocab_size)?;
        for (seq_pos, (&tree_pos, &tok)) in alt_indices.iter().zip(alt_seq.iter()).enumerate() {
            let (ref_l, _) =
                model.forward_decode_reference_one(&backend, tok, &mut c_seq, false)?;
            let tp = i32::try_from(tree_pos)?;
            let cand_l = backend.slice(&tree_logits, &[0, tp, 0], &[1, tp + 1, vocab_i32])?;
            let m = compute_logit_oracle_metrics(&backend, &cand_l, &ref_l)?;
            assert!(
                m.kl_fwd < 5e-4 && m.top1_match,
                "mid-fork fork_idx=2 pos {tree_pos} (seq {seq_pos}) diverged ({kv_mode:?}): {m:?}"
            );
        }
        let (f_ref, _) =
            model.forward_decode_reference_one(&backend, TokenId(37), &mut c_seq, false)?;
        let (f_tree, _) =
            model.forward_decode_one_audited(&backend, TokenId(37), &mut c_tree, false)?;
        let fm2 = compute_logit_oracle_metrics(&backend, &f_tree, &f_ref)?;
        assert!(
            fm2.kl_fwd < 5e-4 && fm2.top1_match,
            "mid-fork post-commit follow-up diverged ({kv_mode:?}): {fm2:?}"
        );

        // 3. Consecutive multi-step `fork_idx = 0` verify+commit (Step A trunk-win `keep = 2`,
        //    Step B alt-win `[0, 4, 5]`): verifies zero cross-step GDN/PLE/QSA/TQ4 state drift!
        let step_a = SpecTreePlan::two_branch(
            [11u32, 22, 33, 44, 55, 66, 77, 88]
                .into_iter()
                .map(TokenId)
                .collect(),
            4,
            0,
        );
        let out_a = model
            .try_forward_verify_direct(
                &backend,
                &step_a.tokens,
                &step_a.parents,
                &mut c_tree,
                &[],
                DFlashTapMode::LayerOutputMean,
                true,
                false,
            )?
            .ok_or("expected direct metal plan for step A")?;
        let _ =
            model.commit_verify_direct(&backend, &mut c_tree, &out_a.state, &[0, 1], 0, false)?;
        for &tok in &[TokenId(11), TokenId(22)] {
            let _ = model.forward_decode_reference_one(&backend, tok, &mut c_seq, false)?;
        }

        let step_b = SpecTreePlan::two_branch(
            [13u32, 24, 35, 46, 57, 68, 79, 90]
                .into_iter()
                .map(TokenId)
                .collect(),
            4,
            0,
        );
        let out_b = model
            .try_forward_verify_direct(
                &backend,
                &step_b.tokens,
                &step_b.parents,
                &mut c_tree,
                &[],
                DFlashTapMode::LayerOutputMean,
                true,
                false,
            )?
            .ok_or("expected direct metal plan for step B")?;
        let logits_b = out_b.logits.ok_or("missing step B logits")?;
        let alt_b = [0usize, 4, 5];
        let _ =
            model.commit_verify_direct(&backend, &mut c_tree, &out_b.state, &alt_b, 0, false)?;
        for &pos in &alt_b {
            let (ref_l, _) = model.forward_decode_reference_one(
                &backend,
                step_b.tokens[pos],
                &mut c_seq,
                false,
            )?;
            let tp = i32::try_from(pos)?;
            let cand_l = backend.slice(&logits_b, &[0, tp, 0], &[1, tp + 1, vocab_i32])?;
            let m = compute_logit_oracle_metrics(&backend, &cand_l, &ref_l)?;
            assert!(
                m.kl_fwd < 5e-4 && m.top1_match,
                "multi-step fork_idx=0 pos {pos} diverged ({kv_mode:?}): {m:?}"
            );
        }
        let (next_step_ref, _) =
            model.forward_decode_reference_one(&backend, TokenId(41), &mut c_seq, false)?;
        let (next_step_tree, _) =
            model.forward_decode_one_audited(&backend, TokenId(41), &mut c_tree, false)?;
        let fm3 = compute_logit_oracle_metrics(&backend, &next_step_tree, &next_step_ref)?;
        assert!(
            fm3.kl_fwd < 5e-4 && fm3.top1_match,
            "multi-step fork_idx=0 follow-up diverged ({kv_mode:?}): {fm3:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn direct_qwen4_l16_linear_and_l12_additive_tree_parity() -> Result<(), Box<dyn std::error::Error>>
{
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_dir_l16_{stamp}"));
    build_mini_affine_qwen4_layers(&backend, &dir, 8)?;

    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Mmap,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;
    let prompt: Vec<TokenId> = (1u32..=20).map(TokenId).collect();
    let block16: Vec<TokenId> = (10u32..26u32).map(TokenId).collect();
    let tap_layers = [1usize, 3, 5];
    let tap_width = tap_layers.len() * model.config().hidden_size;
    let vocab_i32 = i32::try_from(model.config().vocab_size)?;

    for kv_mode in [KvQuantMode::Bf16, KvQuantMode::TurboQuant4] {
        // 1. Full L=16 linear verify + commit (keep=16) + owned tap gather vs sequential L=1 oracle!
        let mut c_dir = model.new_cache_reserved(&backend, kv_mode, 96)?;
        let mut c_seq = model.new_cache_reserved(&backend, kv_mode, 96)?;
        let _ = model.forward(&backend, &prompt, &mut c_dir)?;
        let _ = model.forward(&backend, &prompt, &mut c_seq)?;

        let lin16 = linear_parents(16);
        let out16 = model
            .try_forward_verify_direct(
                &backend,
                &block16,
                &lin16,
                &mut c_dir,
                &tap_layers,
                DFlashTapMode::PostNextHcMix,
                true,
                true,
            )?
            .ok_or("expected direct metal plan for L=16")?;
        let logits16 = out16.logits.ok_or("missing L=16 logits")?;
        assert_eq!(out16.argmax_tokens.len(), 16);
        let commit16: Vec<usize> = (0..16).collect();
        let kept16 = model
            .commit_verify_direct(
                &backend,
                &mut c_dir,
                &out16.state,
                &commit16,
                tap_width,
                false,
            )?
            .ok_or("expected owned kept taps for L=16")?;
        assert_eq!(kept16.3, 16);

        for (pos, &tok) in block16.iter().enumerate() {
            let (ref_l, _) =
                model.forward_decode_reference_one(&backend, tok, &mut c_seq, false)?;
            let p_i = i32::try_from(pos)?;
            let cand_l = backend.slice(&logits16, &[0, p_i, 0], &[1, p_i + 1, vocab_i32])?;
            let m = compute_logit_oracle_metrics(&backend, &cand_l, &ref_l)?;
            let ref_vec = ref_l.to_vec_f32()?;
            let tie_ok = (ref_vec[m.ref_top1 as usize] - ref_vec[m.cand_top1 as usize]).abs()
                <= 2.0 * m.max_abs_logit_diff + 1e-4;
            assert!(
                m.kl_fwd < 5e-4 && (m.top1_match || tie_ok),
                "L=16 pos {pos} diverged ({kv_mode:?}): {m:?}"
            );
            assert_eq!(
                out16.argmax_tokens[pos], m.cand_top1,
                "L=16 argmax_tokens[{pos}] diverged from logits16 ({kv_mode:?})"
            );
        }
        let (f_ref, _) =
            model.forward_decode_reference_one(&backend, TokenId(77), &mut c_seq, false)?;
        let (f_dir, _) =
            model.forward_decode_one_audited(&backend, TokenId(77), &mut c_dir, false)?;
        let fm = compute_logit_oracle_metrics(&backend, &f_dir, &f_ref)?;
        let fref_vec = f_ref.to_vec_f32()?;
        let ftie_ok = (fref_vec[fm.ref_top1 as usize] - fref_vec[fm.cand_top1 as usize]).abs()
            <= 2.0 * fm.max_abs_logit_diff + 1e-4;
        assert!(
            fm.kl_fwd < 5e-4 && (fm.top1_match || ftie_ok),
            "L=16 post-commit follow-up diverged ({kv_mode:?}): {fm:?}"
        );

        // 2. Additive non-truncating L=12 tree (`trunk_len = 8`, `fork_idx = 3`, alt `[8..12]`):
        //    commit alt-win `[0, 1, 2, 3, 8, 9, 10, 11]` and verify vs sequential L=1!
        let mut c_tree = model.new_cache_reserved(&backend, kv_mode, 96)?;
        let mut cache_tree_ref = model.new_cache_reserved(&backend, kv_mode, 96)?;
        let _ = model.forward(&backend, &prompt, &mut c_tree)?;
        let _ = model.forward(&backend, &prompt, &mut cache_tree_ref)?;

        let plan12 = SpecTreePlan::two_branch(block16[..12].to_vec(), 8, 3);
        let block12 = plan12.tokens.clone();
        let out12 = model
            .try_forward_verify_direct(
                &backend,
                &plan12.tokens,
                &plan12.parents,
                &mut c_tree,
                &tap_layers,
                DFlashTapMode::PostNextHcMix,
                true,
                false,
            )?
            .ok_or("expected direct metal plan for L=12 additive tree")?;
        let logits12 = out12.logits.ok_or("missing L=12 logits")?;
        let alt_win = [0usize, 1, 2, 3, 8, 9, 10, 11];
        let _ = model.commit_verify_direct(
            &backend,
            &mut c_tree,
            &out12.state,
            &alt_win,
            tap_width,
            false,
        )?;
        for &pos in &alt_win {
            let (ref_l, _) = model.forward_decode_reference_one(
                &backend,
                block12[pos],
                &mut cache_tree_ref,
                false,
            )?;
            let p_i = i32::try_from(pos)?;
            let cand_l = backend.slice(&logits12, &[0, p_i, 0], &[1, p_i + 1, vocab_i32])?;
            let m = compute_logit_oracle_metrics(&backend, &cand_l, &ref_l)?;
            let rvec = ref_l.to_vec_f32()?;
            let tie_ok = (rvec[m.ref_top1 as usize] - rvec[m.cand_top1 as usize]).abs()
                <= 2.0 * m.max_abs_logit_diff + 1e-4;
            assert!(
                m.kl_fwd < 5e-4 && (m.top1_match || tie_ok),
                "L=12 additive tree pos {pos} diverged ({kv_mode:?}): {m:?}"
            );
        }
        let (tf_ref, _) = model.forward_decode_reference_one(
            &backend,
            TokenId(91),
            &mut cache_tree_ref,
            false,
        )?;
        let (tf_dir, _) =
            model.forward_decode_one_audited(&backend, TokenId(91), &mut c_tree, false)?;
        let tfm = compute_logit_oracle_metrics(&backend, &tf_dir, &tf_ref)?;
        let tfvec = tf_ref.to_vec_f32()?;
        let tftie = (tfvec[tfm.ref_top1 as usize] - tfvec[tfm.cand_top1 as usize]).abs()
            <= 2.0 * tfm.max_abs_logit_diff + 1e-4;
        assert!(
            tfm.kl_fwd < 5e-4 && (tfm.top1_match || tftie),
            "L=12 additive tree follow-up diverged ({kv_mode:?}): {tfm:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn direct_qwen4_greedy_l1_argmax_and_sparse_qsa_splits8_parity()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_dir_qsa8_{stamp}"));
    // `indexer_budget = 512` (`block_topk = 128`) + 640-token prompt -> `eff_blks = 160 > 128`
    // AND `eff_kv = 512 >= 512`, exercising BOTH sparse QSA (`score_blocks` + `select_topk` TG=512)
    // AND `splits = 8` (`tq4_p1` 4-block staging, `dense_gqa8_p1`, `p2` fused sigmoid gate)!
    build_mini_affine_qwen4_with_budget(&backend, &dir, 4, 512)?;

    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Mmap,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;

    let prompt: Vec<TokenId> = (0u32..640)
        .map(|i| TokenId((i * 17 + 3) % 127 + 1))
        .collect();
    let decode_toks: Vec<TokenId> = [5u32, 19, 41, 77, 13, 63, 92, 108]
        .into_iter()
        .map(TokenId)
        .collect();
    let vocab_i32 = i32::try_from(model.config().vocab_size)?;

    for kv_mode in [KvQuantMode::Bf16, KvQuantMode::TurboQuant4] {
        // 1. Greedy L=1 FP32 register argmax (`forward_greedy_token`, Bug #3 fix) across 4 steps
        //    under active sparse QSA + splits=8, followed by full logit parity on step 5.
        let mut c_ref = model.new_cache_reserved(&backend, kv_mode, 704)?;
        let mut c_grd = model.new_cache_reserved(&backend, kv_mode, 704)?;
        let _ = model.forward(&backend, &prompt, &mut c_ref)?;
        let _ = model.forward(&backend, &prompt, &mut c_grd)?;

        for &tok in &decode_toks[..4] {
            let (ref_l, _) =
                model.forward_decode_reference_one(&backend, tok, &mut c_ref, false)?;
            let ref_id = TokenId(u32::try_from(backend.argmax_tokens(&ref_l)?[0])?);
            let grd_id = model
                .forward_greedy_token(&backend, tok, &mut c_grd)?
                .ok_or("expected direct metal greedy token")?;
            if grd_id != ref_id {
                let rvec = ref_l.to_vec_f32()?;
                let gap = (rvec[ref_id.0 as usize] - rvec[grd_id.0 as usize]).abs();
                assert!(
                    gap <= 5e-3,
                    "forward_greedy_token mismatch ({kv_mode:?}, tok={}): got={} ref={} gap={gap}",
                    tok.0,
                    grd_id.0,
                    ref_id.0
                );
            }
        }
        let (f_ref, _) =
            model.forward_decode_reference_one(&backend, decode_toks[4], &mut c_ref, false)?;
        let (f_dir, _) =
            model.forward_decode_one_audited(&backend, decode_toks[4], &mut c_grd, false)?;
        let fm = compute_logit_oracle_metrics(&backend, &f_dir, &f_ref)?;
        let fvec = f_ref.to_vec_f32()?;
        let ftie = (fvec[fm.ref_top1 as usize] - fvec[fm.cand_top1 as usize]).abs()
            <= 2.0 * fm.max_abs_logit_diff + 1e-4;
        assert!(
            fm.kl_fwd < 5e-4 && (fm.top1_match || ftie),
            "post-greedy sparse QSA splits=8 follow-up diverged ({kv_mode:?}): {fm:?}"
        );

        // 2. L=8 batched verify under active sparse QSA + splits=8 vs MLX reference.
        let mut cache_mlx = model.new_cache_reserved(&backend, kv_mode, 704)?;
        let mut cache_dir = model.new_cache_reserved(&backend, kv_mode, 704)?;
        let _ = model.forward(&backend, &prompt, &mut cache_mlx)?;
        let _ = model.forward(&backend, &prompt, &mut cache_dir)?;
        let (mlx_l8, _, _, _) = model.forward_verify_batch_tapped(
            &backend,
            &decode_toks,
            &mut cache_mlx,
            &[],
            DFlashTapMode::PostNextHcMix,
        )?;
        let lin_dec = linear_parents(decode_toks.len());
        let dir_l8 = model
            .try_forward_verify_direct(
                &backend,
                &decode_toks,
                &lin_dec,
                &mut cache_dir,
                &[],
                DFlashTapMode::PostNextHcMix,
                true,
                false,
            )?
            .ok_or("expected direct metal plan for sparse QSA splits=8")?
            .logits
            .ok_or("missing L=8 sparse QSA logits")?;
        for pos in 0..decode_toks.len() {
            let p_i = i32::try_from(pos)?;
            let cand = backend.slice(&dir_l8, &[0, p_i, 0], &[1, p_i + 1, vocab_i32])?;
            let refr = backend.slice(&mlx_l8, &[0, p_i, 0], &[1, p_i + 1, vocab_i32])?;
            let m = compute_logit_oracle_metrics(&backend, &cand, &refr)?;
            let rvec = refr.to_vec_f32()?;
            let tie_ok = (rvec[m.ref_top1 as usize] - rvec[m.cand_top1 as usize]).abs()
                <= 2.0 * m.max_abs_logit_diff + 1e-4;
            let kl_lim = match kv_mode {
                KvQuantMode::Bf16 => 2e-4,
                KvQuantMode::TurboQuant4 => 5e-4,
            };
            assert!(
                m.kl_fwd < kl_lim && (m.top1_match || tie_ok),
                "L=8 sparse QSA splits=8 pos {pos} diverged ({kv_mode:?}): {m:?}"
            );
        }

        // 3. Active sparse QSA (`eff_blks = 160 > 128`, `splits = 8`) + arbitrary L=12 3-branch
        //    tree verify + multi-gap commit + follow-up decode parity against sequential MLX!
        let mut c_stree = model.new_cache_reserved(&backend, kv_mode, 704)?;
        let mut c_sseq = model.new_cache_reserved(&backend, kv_mode, 704)?;
        let _ = model.forward(&backend, &prompt, &mut c_stree)?;
        let _ = model.forward(&backend, &prompt, &mut c_sseq)?;
        let sp_parents: [i8; 12] = [-1, 0, 0, 2, 2, 4, 0, 6, 7, 6, 9, 10];
        let sp_toks: Vec<TokenId> = [7u32, 13, 19, 29, 37, 43, 53, 61, 71, 79, 89, 97]
            .into_iter()
            .map(TokenId)
            .collect();
        let sp_out = model
            .try_forward_verify_direct(
                &backend,
                &sp_toks,
                &sp_parents,
                &mut c_stree,
                &[],
                DFlashTapMode::PostNextHcMix,
                true,
                false,
            )?
            .ok_or("expected direct metal plan for sparse QSA arbitrary L=12 tree")?;
        let sp_logits = sp_out.logits.ok_or("missing sparse QSA tree logits")?;
        let sp_path = [0usize, 6, 9, 10, 11];
        let _ = model.commit_verify_direct(
            &backend,
            &mut c_stree,
            &sp_out.state,
            &sp_path,
            0,
            false,
        )?;
        for &pos in &sp_path {
            let (ref_l, _) =
                model.forward_decode_reference_one(&backend, sp_toks[pos], &mut c_sseq, false)?;
            let p_i = i32::try_from(pos)?;
            let cand_l = backend.slice(&sp_logits, &[0, p_i, 0], &[1, p_i + 1, vocab_i32])?;
            let m = compute_logit_oracle_metrics(&backend, &cand_l, &ref_l)?;
            let rvec = ref_l.to_vec_f32()?;
            let tie_ok = (rvec[m.ref_top1 as usize] - rvec[m.cand_top1 as usize]).abs()
                <= 2.0 * m.max_abs_logit_diff + 1e-4;
            assert!(
                m.kl_fwd < 1e-3 && (m.top1_match || tie_ok),
                "sparse QSA L=12 tree pos {pos} diverged ({kv_mode:?}): {m:?}"
            );
        }
        let (sf_ref, _) =
            model.forward_decode_reference_one(&backend, TokenId(103), &mut c_sseq, false)?;
        let (sf_dir, _) =
            model.forward_decode_one_audited(&backend, TokenId(103), &mut c_stree, false)?;
        let sfm = compute_logit_oracle_metrics(&backend, &sf_dir, &sf_ref)?;
        let sfvec = sf_ref.to_vec_f32()?;
        let sftie = (sfvec[sfm.ref_top1 as usize] - sfvec[sfm.cand_top1 as usize]).abs()
            <= 2.0 * sfm.max_abs_logit_diff + 1e-4;
        assert!(
            sfm.kl_fwd < 1e-3 && (sfm.top1_match || sftie),
            "sparse QSA L=12 tree follow-up diverged ({kv_mode:?}): {sfm:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn direct_qwen4_arbitrary_multibranch_l14_tree_parity() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let backend = require_metal_backend!();
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("oxil_dir_mtree14_{stamp}"));
    build_mini_affine_qwen4_layers(&backend, &dir, 8)?;

    let model = Qwen4MoeModel::load_with_options(
        &dir,
        Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Mmap,
            ple_row_cache_bytes: 1024 * 1024,
            vision_mode: ResolvedVisionMode::Off,
        },
    )?;

    let prompt: Vec<TokenId> = (1u32..=20).map(TokenId).collect();
    // 14-node arbitrary DFS tree exercising 3 simultaneously live fork slots (slots 0, 1, 2),
    // nested forks at depths 0, 1, 2, dilated PLE conv ancestry, QSA bitmask + multi-gap compact:
    //   0 -> { 1, 2 -> { 3, 4 -> { 5, 6 }, 7 -> 8 -> 9 }, 10 -> 11 -> 12 -> 13 }
    let parents: [i8; 14] = [-1, 0, 0, 2, 2, 4, 4, 2, 7, 8, 0, 10, 11, 12];
    let tree_toks: Vec<TokenId> = [
        15u32, 29, 31, 47, 53, 61, 71, 83, 89, 97, 101, 107, 113, 121,
    ]
    .into_iter()
    .map(TokenId)
    .collect();
    let plan = SpecTreePlan::from_tree(tree_toks.clone(), parents.to_vec());
    assert!(plan.has_fork());
    assert!(!plan.is_mlx_tree_compat());

    let tap_layers = [1usize, 3, 5];
    let tap_width = tap_layers.len() * model.config().hidden_size;
    let vocab_i32 = i32::try_from(model.config().vocab_size)?;

    // Verify 3 distinct multi-gap winning paths against exact sequential L=1 MLX execution!
    let paths: [&[usize]; 3] = [&[0, 2, 4, 6], &[0, 2, 7, 8, 9], &[0, 10, 11, 12, 13]];

    for kv_mode in [KvQuantMode::Bf16, KvQuantMode::TurboQuant4] {
        for &path in &paths {
            let mut c_tree = model.new_cache_reserved(&backend, kv_mode, 96)?;
            let mut c_seq = model.new_cache_reserved(&backend, kv_mode, 96)?;
            let _ = model.forward(&backend, &prompt, &mut c_tree)?;
            let _ = model.forward(&backend, &prompt, &mut c_seq)?;

            let out = model
                .try_forward_verify_direct(
                    &backend,
                    &plan.tokens,
                    &plan.parents,
                    &mut c_tree,
                    &tap_layers,
                    DFlashTapMode::PostNextHcMix,
                    true,
                    false,
                )?
                .ok_or("expected direct metal plan for arbitrary L=14 tree")?;
            let logits = out.logits.ok_or("missing L=14 tree logits")?;
            let kept = model
                .commit_verify_direct(&backend, &mut c_tree, &out.state, path, tap_width, false)?
                .ok_or("expected owned kept taps for L=14 tree")?;
            assert_eq!(kept.3, path.len());

            for &pos in path {
                let (ref_l, _) = model.forward_decode_reference_one(
                    &backend,
                    tree_toks[pos],
                    &mut c_seq,
                    false,
                )?;
                let p_i = i32::try_from(pos)?;
                let cand_l = backend.slice(&logits, &[0, p_i, 0], &[1, p_i + 1, vocab_i32])?;
                let m = compute_logit_oracle_metrics(&backend, &cand_l, &ref_l)?;
                let rvec = ref_l.to_vec_f32()?;
                let tie_ok = (rvec[m.ref_top1 as usize] - rvec[m.cand_top1 as usize]).abs()
                    <= 2.0 * m.max_abs_logit_diff + 1e-4;
                assert!(
                    m.kl_fwd < 5e-4 && (m.top1_match || tie_ok),
                    "L=14 multi-branch tree pos {pos} on path {path:?} diverged ({kv_mode:?}): {m:?}"
                );
                assert_eq!(
                    out.argmax_tokens[pos], m.cand_top1,
                    "L=14 argmax[{pos}] mismatch ({kv_mode:?})"
                );
            }

            // Follow-up decode after multi-gap commit must match exact sequential reference!
            let (f_ref, _) =
                model.forward_decode_reference_one(&backend, TokenId(55), &mut c_seq, false)?;
            let (f_dir, _) =
                model.forward_decode_one_audited(&backend, TokenId(55), &mut c_tree, false)?;
            let fm = compute_logit_oracle_metrics(&backend, &f_dir, &f_ref)?;
            let fvec = f_ref.to_vec_f32()?;
            let ftie = (fvec[fm.ref_top1 as usize] - fvec[fm.cand_top1 as usize]).abs()
                <= 2.0 * fm.max_abs_logit_diff + 1e-4;
            assert!(
                fm.kl_fwd < 5e-4 && (fm.top1_match || ftie),
                "L=14 multi-branch follow-up on path {path:?} diverged ({kv_mode:?}): {fm:?}"
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
