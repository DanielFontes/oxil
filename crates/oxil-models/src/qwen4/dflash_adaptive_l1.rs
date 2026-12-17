//! Adaptive lossless speculative decoding (`DFlash2 L=8` <-> `L=1` autoregressive fallback)
//! for checkpoints without a bundled `Lightning MTP` head (e.g. `Qwen4-35B-A3B-MLX-4bit`).
//!
//! When `DFlash2` acceptance length drops below the hardware-agnostic `L = 1` break-even ratio
//! (such as high-entropy `temp = 1.0` prose/`<think>` or `<tool_call>` XML bursts), decoding drops
//! cleanly to `L = 1` (`~60 tok/s` floor on M1 Max) while deferring `DFlashKvRing` tap updates
//! into a single batched flush when `DFlash2` re-engages on `</think>`, code fences, or backoff.

use std::collections::HashSet;
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::adaptive_policy::{
    ActiveDrafter, AdaptivePolicy, DeferredSync, MAX_DEFERRED_DFLASH_TOKENS,
};
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::direct_spec_ops::{
    DirectCommitSyncGuard, PendingTaps, commit_block_direct_or_mlx, flush_pending_taps,
    propose_block_with_pending, sync_direct_qwen4, verify_block_direct_or_mlx,
    verify_single_direct_or_mlx,
};
use crate::qwen4::mtp_decode::{MtpDecodeStats, build_mtp_stats};
use crate::qwen4::mtp_sampled::{MtpSampleConfig, SplitMixRng};
use crate::qwen4::prompt_lookup::{MAX_SEED_TOKENS, SuffixLookup};
use crate::qwen4::spec_tree::{
    SpecTreePlan, additive_spec_tree_enabled, truncating_spec_tree_enabled,
};

/// Streams 100% lossless adaptive `DFlash2` (`L = 8`) <-> `L = 1` autoregressive decoding for
/// greedy (`sample_cfg = None`) and exact Leviathan stochastic (`Some`) generation.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn decode_adaptive_dflash_l1_streaming<F>(
    model: &Qwen4MoeModel,
    dflash: &DFlash2DraftModel,
    backend: &MlxBackend,
    target_cache: &mut Qwen4Cache,
    ring: &mut DFlashKvRing,
    first_token: TokenId,
    max_new_tokens: usize,
    sample_cfg: Option<MtpSampleConfig>,
    committed_tokens: &mut Vec<TokenId>,
    on_token: &mut F,
) -> Result<MtpDecodeStats, ModelError>
where
    F: FnMut(TokenId) -> bool,
{
    let _commit_sync_guard = DirectCommitSyncGuard;
    let num_props = dflash.config().num_proposals();
    let tap_layers = &dflash.config().target_layer_ids;
    let tap_width_usize = tap_layers.len() * dflash.config().hidden_size;
    let tap_width = to_i32(tap_width_usize)?;
    let temp = sample_cfg.map_or(0.0, |c| c.temperature.max(0.0));
    let is_stochastic = sample_cfg.is_some_and(|c| !c.is_greedy());
    let mut prng = sample_cfg.map(|c| SplitMixRng::from_seed(c.seed));
    let mut seen_tokens: Option<HashSet<u32>> = sample_cfg
        .filter(|c| c.has_presence_penalty())
        .map(|_| HashSet::from([first_token.0]));

    let mut policy = AdaptivePolicy::new_l1_fallback(first_token, is_stochastic);
    let tail_start = committed_tokens.len().saturating_sub(64);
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
    let direct_l16 = model.supports_direct_l16(backend, target_cache);
    let mut cur_tok = first_token;
    let (mut verify_steps, mut proposed_drafts, mut accepted_drafts, mut produced) = (0, 0, 0, 0);
    let (mut draft_secs, mut verify_secs, mut commit_secs) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut uniforms = vec![0.0_f32; num_props];
    let mut step_emitted = Vec::with_capacity(16);
    let t_start = Instant::now();

    while produced < max_new_tokens {
        let remaining = max_new_tokens - produced;
        if remaining == 1 {
            let tv = Instant::now();
            let (next_tok, _, kept_tap) = verify_single_direct_or_mlx(
                model,
                dflash,
                backend,
                cur_tok,
                target_cache,
                sample_cfg,
                prng.as_mut(),
                seen_tokens.as_ref(),
                tap_width_usize,
                false,
            )?;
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
                )?;
                flush_pending_taps(dflash, model, backend, ring, kept_tap, tap_width, false)?;
            } else {
                if let Some(pt) = pending_taps.take() {
                    let n = pt.token_count();
                    deferred
                        .dflash_taps
                        .push(pt.into_exact_tensor(backend, tap_width)?);
                    deferred.dflash_tap_tokens += n;
                }
                if let Some(kt) = kept_tap {
                    deferred
                        .dflash_taps
                        .push(kt.into_exact_tensor(backend, tap_width)?);
                    deferred.dflash_tap_tokens += 1;
                }
                deferred.flush_dflash(dflash, backend, ring)?;
            }
            commit_secs += tc.elapsed().as_secs_f64();
            verify_steps += 1;
            produced += 1;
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
            let td = Instant::now();
            let lookup_props = if is_stochastic {
                lookup.try_propose_stochastic_bounded(max_props, lookup_max)
            } else {
                lookup.try_propose_greedy_bounded(max_props, lookup_max)
            };
            let (draft_path, used_lookup, draft_tokens): (_, bool, Vec<TokenId>) =
                if let Some(props) = lookup_props {
                    if let Some(pt) = pending_taps.take() {
                        let n = pt.token_count();
                        deferred
                            .dflash_taps
                            .push(pt.into_exact_tensor(backend, tap_width)?);
                        deferred.dflash_tap_tokens += n;
                    }
                    if deferred.dflash_tap_tokens >= MAX_DEFERRED_DFLASH_TOKENS {
                        deferred.flush_dflash(dflash, backend, ring)?;
                        step_t0 = Instant::now();
                    }
                    (None, true, props)
                } else {
                    if !deferred.dflash_taps.is_empty() {
                        deferred.flush_dflash(dflash, backend, ring)?;
                        step_t0 = Instant::now();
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
                    )?;
                    let dyn_k = path
                        .dynamic_k
                        .min(num_props)
                        .max(2.min(num_props))
                        .min(max_props);
                    let toks = path.tokens[..dyn_k].to_vec();
                    (Some(path), false, toks)
                };
            draft_secs += td.elapsed().as_secs_f64();

            let (tree_plan, active_props) = if sample_cfg.is_none()
                && !used_lookup
                && max_props == num_props
                && direct_l16
                && additive_spec_tree_enabled()
                && model.can_verify_tree(target_cache)
                && let Some(tree) = draft_path
                    .as_ref()
                    .and_then(|p| p.additive_tree.as_ref())
                    .filter(|t| t.has_fork() && t.tokens.len() <= 16)
            {
                (tree.clone(), max_props)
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
                (tree.clone(), max_props)
            } else {
                let mut verify_toks = Vec::with_capacity(1 + draft_tokens.len());
                verify_toks.push(cur_tok);
                verify_toks.extend_from_slice(&draft_tokens);
                (SpecTreePlan::linear(verify_toks), draft_tokens.len())
            };
            let active_draft_slice: &[TokenId] = if let Some(p) = draft_path.as_ref() {
                &p.tokens[..active_props]
            } else {
                &draft_tokens
            };

            let tv = Instant::now();
            let verified = verify_block_direct_or_mlx(
                model,
                dflash,
                backend,
                &tree_plan,
                active_draft_slice,
                draft_path.as_ref(),
                target_cache,
                sample_cfg,
                prng.as_mut(),
                seen_tokens.as_ref(),
                false,
            )?;
            let accepted = verified.accepted_toks.len();
            verify_secs += tv.elapsed().as_secs_f64();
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
            pending_taps = commit_block_direct_or_mlx(
                model,
                backend,
                target_cache,
                &tree_plan,
                verified.v_state,
                commit_indices,
                tap_width_usize,
                tap_width,
                true,
            )?;
            let committed_step: Vec<TokenId> = commit_indices
                .iter()
                .map(|&idx| tree_plan.tokens[idx])
                .collect();
            committed_tokens.extend_from_slice(&committed_step);
            ring.observe_token_ids(&committed_step);
            if let Some(seen) = seen_tokens.as_mut() {
                for &tok in &step_emitted {
                    seen.insert(tok.0);
                }
            }
            let done = stop || produced >= max_new_tokens;
            let switched = !done
                && if used_lookup {
                    policy.observe_lookup(&step_emitted)
                } else {
                    policy.observe_dflash(&step_emitted, step_t0.elapsed().as_secs_f64())
                };
            if done || switched {
                sync_direct_qwen4()?;
                deferred.flush_dflash(dflash, backend, ring)?;
                flush_pending_taps(
                    dflash,
                    model,
                    backend,
                    ring,
                    pending_taps.take(),
                    tap_width,
                    false,
                )?;
                ring.materialize(backend)?;
            }
            commit_secs += tc.elapsed().as_secs_f64();
            verify_steps += 1;
            proposed_drafts += active_props;
            accepted_drafts += accepted;
            if verify_steps % 32 == 0 {
                sync_direct_qwen4()?;
                target_cache.materialize_quest(backend)?;
            }
            cur_tok = verified.bonus_or_fix;
            if stop {
                break;
            }
        } else {
            let tv = Instant::now();
            let (next_tok, _, kept_tap) = verify_single_direct_or_mlx(
                model,
                dflash,
                backend,
                cur_tok,
                target_cache,
                sample_cfg,
                prng.as_mut(),
                seen_tokens.as_ref(),
                tap_width_usize,
                false,
            )?;
            verify_secs += tv.elapsed().as_secs_f64();

            produced += 1;
            step_emitted.push(next_tok);
            lookup.extend(next_tok.0);
            if let Some(seen) = seen_tokens.as_mut() {
                seen.insert(next_tok.0);
            }
            let stop = !on_token(next_tok);

            let tc = Instant::now();
            committed_tokens.push(cur_tok);
            ring.observe_token_ids(&[cur_tok]);
            if let Some(kt) = kept_tap {
                deferred
                    .dflash_taps
                    .push(kt.into_exact_tensor(backend, tap_width)?);
                deferred.dflash_tap_tokens += 1;
            }
            let done = stop || produced >= max_new_tokens;
            let switched =
                !done && policy.observe_mtp(&step_emitted, step_t0.elapsed().as_secs_f64());
            if done || switched || deferred.dflash_tap_tokens >= MAX_DEFERRED_DFLASH_TOKENS {
                deferred.flush_dflash(dflash, backend, ring)?;
            }
            commit_secs += tc.elapsed().as_secs_f64();
            verify_steps += 1;
            if verify_steps % 64 == 0 {
                target_cache.materialize_quest(backend)?;
            }
            cur_tok = next_tok;
            if stop {
                break;
            }
        }
    }

    deferred.flush_dflash(dflash, backend, ring)?;
    flush_pending_taps(
        dflash,
        model,
        backend,
        ring,
        pending_taps.take(),
        tap_width,
        false,
    )?;
    ring.materialize(backend)?;
    backend.synchronize()?;
    Ok(build_mtp_stats(
        num_props,
        verify_steps,
        produced,
        proposed_drafts,
        accepted_drafts,
        t_start.elapsed().as_secs_f64(),
        draft_secs,
        verify_secs,
        commit_secs,
    ))
}
