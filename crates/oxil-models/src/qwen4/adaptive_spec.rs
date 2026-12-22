//! Adaptive zero-overhead dual-drafter speculative decoding (`DFlash2 L=8` <-> `Lightning MTP k=1`).

use std::collections::HashSet;
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::adaptive_policy::{
    ActiveDrafter, AdaptivePolicy, DeferredSync, MAX_DEFERRED_DFLASH_TOKENS,
    MAX_DEFERRED_MTP_TOKENS, verify_mtp_k1_direct_or_mlx,
};
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::direct_scratch::DecodeScratchGuard;
use crate::qwen4::direct_spec_ops::{
    PendingTaps, VerifyBackendState, commit_block_direct_or_mlx, flush_pending_taps,
    propose_block_with_pending, sync_direct_qwen4, verify_block_direct_or_mlx,
    verify_single_direct_or_mlx,
};
use crate::qwen4::hot_mtp::HotMtpState;
use crate::qwen4::mtp::MtpDraftModel;
use crate::qwen4::mtp_decode::{MtpDecodeStats, SpecDecodeOutcome, build_mtp_stats};
use crate::qwen4::mtp_sampled::{MtpSampleConfig, SparseDist, SplitMixRng};
use crate::qwen4::prompt_lookup::{MAX_SEED_TOKENS, SuffixLookup};
use crate::qwen4::spec_calibrator::{StepCosts, VerifyBudget};
use crate::qwen4::spec_tree::{
    SpecTreePlan, gather_tree_seq_3d, spec_tree_enabled, truncating_spec_tree_enabled,
};
use crate::qwen4::spec_tree_builder::build_adaptive_spec_tree;

/// Streams 100% lossless adaptive dual-drafter speculative decoding (`DFlash2 L=8` <-> `MTP k=1`)
/// for both greedy (`sample_cfg = None`) and exact Leviathan stochastic (`Some`) decoding.
#[allow(clippy::too_many_arguments)]
pub fn decode_adaptive_dual_streaming<F>(
    model: &Qwen4MoeModel,
    dflash: &DFlash2DraftModel,
    mtp: &MtpDraftModel,
    backend: &MlxBackend,
    target_cache: &mut Qwen4Cache,
    ring: &mut DFlashKvRing,
    mtp_state: &mut HotMtpState,
    first_token: TokenId,
    first_hidden: Tensor,
    max_new_tokens: usize,
    sample_cfg: Option<MtpSampleConfig>,
    committed_tokens: &mut Vec<TokenId>,
    on_token: &mut F,
) -> Result<MtpDecodeStats, ModelError>
where
    F: FnMut(TokenId) -> bool,
{
    Ok(decode_adaptive_dual_streaming_yieldable(
        model,
        dflash,
        mtp,
        backend,
        target_cache,
        ring,
        mtp_state,
        first_token,
        first_hidden,
        max_new_tokens,
        sample_cfg,
        committed_tokens,
        on_token,
        &mut || false,
    )?
    .stats)
}

/// Yieldable variant of [`decode_adaptive_dual_streaming`] that checks `should_yield()` after
/// committing each verified block so `B == 1` can promote cleanly into continuous batching.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn decode_adaptive_dual_streaming_yieldable<F, Y>(
    model: &Qwen4MoeModel,
    dflash: &DFlash2DraftModel,
    mtp: &MtpDraftModel,
    backend: &MlxBackend,
    target_cache: &mut Qwen4Cache,
    ring: &mut DFlashKvRing,
    mtp_state: &mut HotMtpState,
    first_token: TokenId,
    first_hidden: Tensor,
    max_new_tokens: usize,
    sample_cfg: Option<MtpSampleConfig>,
    committed_tokens: &mut Vec<TokenId>,
    on_token: &mut F,
    should_yield: &mut Y,
) -> Result<SpecDecodeOutcome, ModelError>
where
    F: FnMut(TokenId) -> bool,
    Y: FnMut() -> bool,
{
    let mut scratch = DecodeScratchGuard::new();
    let num_props = dflash.config().num_proposals();
    let tap_layers = &dflash.config().target_layer_ids;
    let tap_width_usize = tap_layers.len() * dflash.config().hidden_size;
    let tap_width = to_i32(tap_width_usize)?;
    let hc_width_usize = mtp.hc_count * mtp.hidden_size;
    let hc_width = to_i32(hc_width_usize)?;
    let mtp_slab_cap = (max_new_tokens + 16).min(MAX_DEFERRED_MTP_TOKENS);
    let temp = sample_cfg.map_or(0.0, |c| c.temperature.max(0.0));
    let is_stochastic = sample_cfg.is_some_and(|c| !c.is_greedy());
    let mut prng = sample_cfg.map(|c| SplitMixRng::from_seed(c.seed));
    let mut seen_tokens: Option<HashSet<u32>> = sample_cfg
        .filter(|c| c.has_presence_penalty())
        .map(|_| HashSet::from([first_token.0]));

    let tail_start = committed_tokens.len().saturating_sub(64);
    let mut policy = AdaptivePolicy::new(first_token, committed_tokens.len(), is_stochastic);
    policy.seed_prompt_context(&committed_tokens[tail_start..], first_token);
    // Seed DFlash2's 64-token vocab-subset mask from the prompt tail + first token so CJK/rare
    // script prompts never drop draft recall on step 1.
    ring.observe_token_ids(&committed_tokens[tail_start..]);
    ring.observe_token_ids(&[first_token]);
    let mut deferred = DeferredSync::new();
    let mut pending_taps: Option<PendingTaps> = None;
    let mut lookup = {
        let seed_start = committed_tokens.len().saturating_sub(MAX_SEED_TOKENS);
        let seed_slice = &committed_tokens[seed_start..];
        let mut sam = SuffixLookup::with_capacity(seed_slice.len() + max_new_tokens.min(4_096));
        sam.extend_tokens(seed_slice);
        sam.extend(first_token.0);
        sam
    };
    let mut mtp_pending_h = Some(first_hidden);
    let mut mtp_pending_toks = vec![first_token];
    if max_new_tokens > 0 && policy.active == ActiveDrafter::Mtp {
        mtp_state.ensure_synced(mtp, model, backend)?;
        mtp_state.reserve(
            backend,
            model,
            mtp_state.cache.offset + max_new_tokens.min(4_096) + 16,
        )?;
        mtp_state.tail_hidden = None;
    }

    let direct_l16 = model.supports_direct_l16(backend, target_cache);
    let use_adaptive_tree = direct_l16 && spec_tree_enabled();
    let mut spec_budget = VerifyBudget::new(is_stochastic);
    let mut step_costs = StepCosts::for_context(target_cache.offset());
    let mut cur_tok = first_token;
    let (mut verify_steps, mut proposed_drafts, mut accepted_drafts, mut produced) = (0, 0, 0, 0);
    let (mut draft_secs, mut verify_secs, mut commit_secs) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut uniforms = vec![0.0_f32; num_props];
    let mut step_emitted = Vec::with_capacity(16);
    let mut yielded = false;
    let t_start = Instant::now();

    while produced < max_new_tokens {
        let remaining = max_new_tokens - produced;
        if remaining == 1 {
            let tv = Instant::now();
            let (next_tok, h_out_opt, kept_tap) = verify_single_direct_or_mlx(
                model,
                dflash,
                backend,
                cur_tok,
                target_cache,
                sample_cfg,
                prng.as_mut(),
                seen_tokens.as_ref(),
                tap_width_usize,
                true,
                &mut scratch,
            )?;
            let h_out = h_out_opt
                .ok_or_else(|| ModelError::InvalidShape("missing single-step hidden".into()))?;
            verify_secs += tv.elapsed().as_secs_f64();
            let tc = Instant::now();
            committed_tokens.push(cur_tok);
            ring.observe_token_ids(&[cur_tok]);
            if deferred.dflash_taps.is_empty() {
                flush_pending_taps(
                    dflash,
                    model,
                    backend,
                    ring,
                    pending_taps.take(),
                    tap_width,
                    false,
                    &mut scratch,
                )?;
                flush_pending_taps(
                    dflash,
                    model,
                    backend,
                    ring,
                    kept_tap,
                    tap_width,
                    false,
                    &mut scratch,
                )?;
            } else {
                if let Some(pt) = pending_taps.take() {
                    let n = pt.token_count();
                    deferred.dflash_taps.push(pt.into_exact_tensor(
                        backend,
                        tap_width,
                        &mut scratch,
                    )?);
                    deferred.dflash_tap_tokens += n;
                }
                if let Some(kt) = kept_tap {
                    deferred.dflash_taps.push(kt.into_exact_tensor(
                        backend,
                        tap_width,
                        &mut scratch,
                    )?);
                    deferred.dflash_tap_tokens += 1;
                }
                scratch.invalidate_dflash_ring();
                deferred.flush_dflash(dflash, backend, ring)?;
            }
            if policy.active == ActiveDrafter::DFlash {
                scratch.detach_mtp_slab_into(backend, &mut deferred.mtp_hiddens)?;
                deferred.mtp_hiddens.push(h_out);
                deferred.mtp_tokens.push(cur_tok);
                mtp_state.enqueue_pending_bounded(
                    mtp,
                    model,
                    backend,
                    std::mem::take(&mut deferred.mtp_hiddens),
                    std::mem::take(&mut deferred.mtp_tokens),
                    MAX_DEFERRED_MTP_TOKENS,
                )?;
            } else {
                if let Some(ph) = mtp_pending_h.as_ref() {
                    let out = mtp.forward_hidden_step(
                        backend,
                        ph,
                        &mtp_pending_toks,
                        &model.embed_tokens,
                        &mut mtp_state.cache,
                    )?;
                    backend.eval(&out)?;
                }
                backend.eval(&h_out)?;
                mtp_state.tail_hidden = Some(h_out);
                deferred.flush_mtp(mtp, model, backend, mtp_state)?;
            }
            commit_secs += tc.elapsed().as_secs_f64();
            verify_steps += 1;
            produced += 1;
            cur_tok = next_tok;
            let _ = on_token(next_tok);
            break;
        }

        let mut step_t0 = Instant::now();
        step_emitted.clear();

        if policy.active == ActiveDrafter::DFlash {
            let max_props = num_props.min(remaining - 1);
            let lookup_max = if direct_l16 {
                15usize.min(remaining - 1)
            } else {
                max_props
            };
            let mut td = Instant::now();
            let lookup_props = if is_stochastic {
                lookup.try_propose_stochastic_bounded(max_props, lookup_max)
            } else {
                lookup.try_propose_greedy_bounded(max_props, lookup_max)
            };
            let (draft_path, used_lookup, draft_tokens): (_, bool, Vec<TokenId>) =
                if let Some(props) = lookup_props {
                    if let Some(pt) = pending_taps.take() {
                        if deferred.dflash_taps.is_empty()
                            && matches!(pt, PendingTaps::ScratchDirect { .. })
                        {
                            flush_pending_taps(
                                dflash,
                                model,
                                backend,
                                ring,
                                Some(pt),
                                tap_width,
                                false,
                                &mut scratch,
                            )?;
                        } else {
                            let n = pt.token_count();
                            deferred.dflash_taps.push(pt.into_exact_tensor(
                                backend,
                                tap_width,
                                &mut scratch,
                            )?);
                            deferred.dflash_tap_tokens += n;
                        }
                    }
                    if deferred.dflash_tap_tokens >= MAX_DEFERRED_DFLASH_TOKENS {
                        scratch.invalidate_dflash_ring();
                        deferred.flush_dflash(dflash, backend, ring)?;
                        step_t0 = Instant::now();
                        td = step_t0;
                    }
                    (None, true, props)
                } else {
                    if !deferred.dflash_taps.is_empty() {
                        scratch.invalidate_dflash_ring();
                        deferred.flush_dflash(dflash, backend, ring)?;
                        // Exclude deferred SuffixLookup catch-up flush from this step's latency.
                        step_t0 = Instant::now();
                        td = step_t0;
                    }
                    if let Some(r) = prng.as_mut() {
                        for u in &mut uniforms {
                            #[allow(clippy::cast_possible_truncation)]
                            {
                                *u = r.next_unit() as f32;
                            }
                        }
                    }
                    let path = propose_block_with_pending(
                        dflash,
                        model,
                        backend,
                        cur_tok,
                        ring,
                        pending_taps.take(),
                        tap_width,
                        temp,
                        &uniforms,
                        &mut scratch,
                    )?;
                    let dyn_k = path
                        .dynamic_k
                        .min(num_props)
                        .max(2.min(num_props))
                        .min(max_props);
                    let toks = path.tokens[..dyn_k].to_vec();
                    (Some(path), false, toks)
                };
            let draft_step_secs = td.elapsed().as_secs_f64();
            draft_secs += draft_step_secs;

            let adaptive_tree = if use_adaptive_tree
                && !used_lookup
                && let Some(path) = draft_path.as_ref()
            {
                let sam_peek = lookup.peek_continuation(15usize.min(remaining - 1));
                let sam_arg = sam_peek.as_ref().map(|(m, v)| (*m, v.as_slice()));
                Some(build_adaptive_spec_tree(
                    cur_tok,
                    path,
                    sam_arg,
                    &spec_budget,
                    &step_costs,
                    temp,
                    16,
                    15usize.min(remaining - 1),
                    prng.as_mut(),
                ))
            } else {
                None
            };
            let fallback_plan;
            let tree_plan: &SpecTreePlan = if let Some(at) = adaptive_tree.as_ref() {
                &at.plan
            } else if sample_cfg.is_none()
                && !used_lookup
                && max_props == num_props
                && truncating_spec_tree_enabled()
                && model.can_verify_tree(target_cache)
                && let Some(tree) = draft_path
                    .as_ref()
                    .and_then(|p| p.greedy_tree.as_ref())
                    .filter(|t| t.has_fork() && t.tokens.len() == 1 + max_props)
            {
                fallback_plan = tree.clone();
                &fallback_plan
            } else {
                let mut verify_toks = Vec::with_capacity(1 + draft_tokens.len());
                verify_toks.push(cur_tok);
                verify_toks.extend_from_slice(&draft_tokens);
                fallback_plan = SpecTreePlan::linear(verify_toks);
                &fallback_plan
            };
            let active_props = tree_plan.max_depth();
            let active_draft_slice: &[TokenId] = if let Some(p) = draft_path.as_ref() {
                &p.tokens[..draft_tokens.len().min(p.tokens.len())]
            } else {
                &draft_tokens
            };

            let tv = Instant::now();
            let verified = verify_block_direct_or_mlx(
                model,
                dflash,
                backend,
                tree_plan,
                adaptive_tree.as_ref(),
                active_draft_slice,
                draft_path.as_ref(),
                target_cache,
                sample_cfg,
                prng.as_mut(),
                seen_tokens.as_ref(),
                false,
                true,
                &mut scratch,
            )?;
            let accepted = verified.accepted_toks.len();
            let verify_step_secs = tv.elapsed().as_secs_f64();
            verify_secs += verify_step_secs;
            if !used_lookup {
                step_costs.observe_draft(draft_step_secs * 1e3);
            }
            step_costs.observe_verify(verified.verified_len, verify_step_secs * 1e3);
            if !verified.edge_obs.is_empty() {
                spec_budget.observe_step(&verified.edge_obs);
            }
            if used_lookup {
                if is_stochastic {
                    lookup.observe_outcome_stochastic(accepted);
                } else {
                    lookup.observe_outcome(accepted);
                }
            }

            let (mut stop, mut emitted_drafts) = (false, 0usize);
            for &d in &verified.accepted_toks {
                produced += 1;
                step_emitted.push(d);
                if !on_token(d) {
                    stop = true;
                    break;
                }
                emitted_drafts += 1;
            }
            if !stop {
                produced += 1;
                step_emitted.push(verified.bonus_or_fix);
                if !on_token(verified.bonus_or_fix) {
                    stop = true;
                }
            }
            lookup.extend_tokens(&step_emitted);

            let tc = Instant::now();
            let keep = emitted_drafts + 1;
            let commit_indices = &verified.node_indices[..keep];
            let (next_taps, gathered_mtp) = commit_block_direct_or_mlx(
                model,
                backend,
                target_cache,
                tree_plan,
                verified.v_state,
                commit_indices,
                tap_width_usize,
                tap_width,
                true,
                !used_lookup,
                Some((hc_width_usize, mtp_slab_cap, &mut deferred.mtp_hiddens)),
                &mut scratch,
            )?;
            pending_taps = next_taps;
            let mut committed_step = Vec::with_capacity(keep);
            committed_step.push(cur_tok);
            committed_step.extend_from_slice(&verified.accepted_toks[..emitted_drafts]);
            committed_tokens.extend_from_slice(&committed_step);
            ring.observe_token_ids(&committed_step);
            if let Some(seen) = seen_tokens.as_mut() {
                for &tok in &step_emitted {
                    seen.insert(tok.0);
                }
            }
            if !gathered_mtp {
                let target_hiddens = verified.target_hiddens.ok_or_else(|| {
                    ModelError::InvalidShape("missing verify target_hiddens".into())
                })?;
                scratch.detach_mtp_slab_into(backend, &mut deferred.mtp_hiddens)?;
                let kh = gather_tree_seq_3d(backend, &target_hiddens, commit_indices, hc_width)?;
                deferred.mtp_hiddens.push(kh);
            }
            deferred.mtp_tokens.extend_from_slice(&committed_step);

            let done = stop || produced >= max_new_tokens;
            let want_yield = !done && should_yield();
            let switched = !done
                && !want_yield
                && if used_lookup {
                    policy.observe_lookup(&step_emitted)
                } else {
                    policy.observe_dflash(&step_emitted, step_t0.elapsed().as_secs_f64())
                };
            if want_yield {
                sync_direct_qwen4()?;
                pending_taps = None;
                commit_secs += tc.elapsed().as_secs_f64();
                verify_steps += 1;
                proposed_drafts += active_props;
                accepted_drafts += accepted;
                cur_tok = verified.bonus_or_fix;
                yielded = true;
                break;
            }
            if done || switched {
                sync_direct_qwen4()?;
                if !deferred.dflash_taps.is_empty() {
                    scratch.invalidate_dflash_ring();
                    deferred.flush_dflash(dflash, backend, ring)?;
                }
                flush_pending_taps(
                    dflash,
                    model,
                    backend,
                    ring,
                    pending_taps.take(),
                    tap_width,
                    false,
                    &mut scratch,
                )?;
                ring.materialize(backend)?;
            }
            if switched
                || (!done
                    && deferred.mtp_tokens.len() + mtp_state.pending_len()
                        >= MAX_DEFERRED_MTP_TOKENS)
            {
                scratch.detach_mtp_slab_into(backend, &mut deferred.mtp_hiddens)?;
                mtp_state.ensure_synced(mtp, model, backend)?;
                deferred.flush_mtp(mtp, model, backend, mtp_state)?;
            } else if done {
                scratch.detach_mtp_slab_into(backend, &mut deferred.mtp_hiddens)?;
                mtp_state.enqueue_pending_bounded(
                    mtp,
                    model,
                    backend,
                    std::mem::take(&mut deferred.mtp_hiddens),
                    std::mem::take(&mut deferred.mtp_tokens),
                    MAX_DEFERRED_MTP_TOKENS,
                )?;
            }
            if switched {
                mtp_state.reserve(
                    backend,
                    model,
                    mtp_state.cache.offset + (max_new_tokens - produced).min(4_096) + 16,
                )?;
                mtp_pending_h = mtp_state.tail_hidden.take();
                mtp_pending_toks.clear();
                mtp_pending_toks.push(verified.bonus_or_fix);
            }
            commit_secs += tc.elapsed().as_secs_f64();
            verify_steps += 1;
            proposed_drafts += active_props;
            accepted_drafts += accepted;
            if verify_steps % 32 == 0 && target_cache.has_quest_bounds() {
                sync_direct_qwen4()?;
                scratch.invalidate_all();
                target_cache.materialize_quest(backend)?;
            }
            cur_tok = verified.bonus_or_fix;
            if stop {
                break;
            }
        } else {
            let td = Instant::now();
            let ph = mtp_pending_h
                .as_ref()
                .ok_or_else(|| ModelError::InvalidShape("missing MTP pending hidden".into()))?;
            let (draft_tok, q_dist) = if let (Some(cfg), Some(r)) = (sample_cfg, prng.as_mut()) {
                let (dl, _) = mtp.draft_step_logits(
                    model,
                    backend,
                    ph,
                    &mtp_pending_toks,
                    &mut mtp_state.cache,
                    false,
                )?;
                let mut rows = SparseDist::from_tensor_rows_penalized(
                    backend,
                    &dl,
                    1,
                    cfg,
                    seen_tokens.as_ref(),
                    &[],
                )?;
                let q = rows.swap_remove(0);
                (TokenId(q.sample(r)), Some(q))
            } else {
                let (d, _) = mtp.draft_step(
                    model,
                    backend,
                    ph,
                    &mtp_pending_toks,
                    &mut mtp_state.cache,
                    false,
                )?;
                (d, None)
            };
            draft_secs += td.elapsed().as_secs_f64();

            let verify_toks = [cur_tok, draft_tok];
            let tv = Instant::now();
            let (accepted, bonus_or_fix, target_hiddens, v_state) = verify_mtp_k1_direct_or_mlx(
                model,
                dflash,
                backend,
                verify_toks,
                target_cache,
                sample_cfg,
                prng.as_mut(),
                q_dist.as_ref(),
                seen_tokens.as_ref(),
                &mut scratch,
            )?;
            verify_secs += tv.elapsed().as_secs_f64();

            let (mut stop, mut emitted_drafts) = (false, 0usize);
            if accepted == 1 {
                produced += 1;
                step_emitted.push(draft_tok);
                if on_token(draft_tok) {
                    emitted_drafts = 1;
                } else {
                    stop = true;
                }
            }
            if !stop {
                produced += 1;
                step_emitted.push(bonus_or_fix);
                if !on_token(bonus_or_fix) {
                    stop = true;
                }
            }
            lookup.extend_tokens(&step_emitted);

            let tc = Instant::now();
            let keep = emitted_drafts + 1;
            let commit_indices: &[usize] = if keep == 2 { &[0, 1] } else { &[0] };
            match v_state {
                VerifyBackendState::Direct(d_state) => {
                    if let Some((tap_t, _, _, _)) = model.commit_verify_direct(
                        backend,
                        target_cache,
                        &d_state,
                        commit_indices,
                        tap_width_usize,
                        false,
                    )? {
                        deferred.dflash_taps.push(tap_t);
                        deferred.dflash_tap_tokens += keep;
                    }
                }
                VerifyBackendState::Mlx {
                    state: verify_state,
                    taps: maybe_taps,
                    ..
                } => {
                    model.commit_verify_state(backend, target_cache, verify_state, keep)?;
                    if let Some(taps) = maybe_taps {
                        let kt =
                            backend.slice(&taps, &[0, 0, 0], &[1, to_i32(keep)?, tap_width])?;
                        deferred.dflash_taps.push(kt);
                        deferred.dflash_tap_tokens += keep;
                    }
                }
            }
            committed_tokens.extend_from_slice(&verify_toks[..keep]);
            ring.observe_token_ids(&verify_toks[..keep]);
            if let Some(seen) = seen_tokens.as_mut() {
                for &tok in &step_emitted {
                    seen.insert(tok.0);
                }
            }
            let done = stop || produced >= max_new_tokens;
            let want_yield = !done && should_yield();
            let switched = !done
                && !want_yield
                && policy.observe_mtp(&step_emitted, step_t0.elapsed().as_secs_f64());
            if want_yield {
                sync_direct_qwen4()?;
                commit_secs += tc.elapsed().as_secs_f64();
                verify_steps += 1;
                proposed_drafts += 1;
                accepted_drafts += accepted;
                cur_tok = bonus_or_fix;
                yielded = true;
                break;
            }
            if done || switched {
                mtp_state.finalize_after_verify(
                    mtp,
                    model,
                    backend,
                    &target_hiddens,
                    &verify_toks[1..keep],
                )?;
                if !deferred.dflash_taps.is_empty() {
                    scratch.invalidate_dflash_ring();
                    deferred.flush_dflash(dflash, backend, ring)?;
                }
                mtp_pending_h = None;
            } else {
                if deferred.dflash_tap_tokens >= MAX_DEFERRED_DFLASH_TOKENS {
                    scratch.invalidate_dflash_ring();
                    deferred.flush_dflash(dflash, backend, ring)?;
                }
                mtp_pending_h = Some(backend.slice(
                    &target_hiddens,
                    &[0, 0, 0],
                    &[1, to_i32(keep)?, hc_width],
                )?);
                mtp_pending_toks.clear();
                mtp_pending_toks.extend_from_slice(&verify_toks[1..keep]);
                mtp_pending_toks.push(bonus_or_fix);
            }
            commit_secs += tc.elapsed().as_secs_f64();
            verify_steps += 1;
            proposed_drafts += 1;
            accepted_drafts += accepted;
            if verify_steps % 64 == 0 {
                if target_cache.has_quest_bounds() {
                    scratch.invalidate_all();
                    target_cache.materialize_quest(backend)?;
                }
                mtp_state.materialize_quest(backend)?;
            }
            cur_tok = bonus_or_fix;
            if stop {
                break;
            }
        }
    }
    let loop_secs = t_start.elapsed().as_secs_f64();

    if yielded {
        sync_direct_qwen4()?;
    } else {
        if !deferred.dflash_taps.is_empty() {
            scratch.invalidate_dflash_ring();
            deferred.flush_dflash(dflash, backend, ring)?;
        }
        flush_pending_taps(
            dflash,
            model,
            backend,
            ring,
            pending_taps.take(),
            tap_width,
            false,
            &mut scratch,
        )?;
        ring.materialize(backend)?;
    }
    drop(scratch);
    backend.synchronize()?;
    Ok(SpecDecodeOutcome {
        stats: build_mtp_stats(
            num_props,
            verify_steps,
            produced,
            proposed_drafts,
            accepted_drafts,
            loop_secs,
            draft_secs,
            verify_secs,
            commit_secs,
        ),
        next_input_token: cur_tok,
        yielded,
        prng_state: prng.as_ref().map(SplitMixRng::state),
    })
}
