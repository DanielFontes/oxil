//! Adaptive zero-overhead dual-drafter speculative decoding (`DFlash2 L=8` <-> `Lightning MTP k=1`).

use std::collections::HashSet;
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::adaptive_policy::{
    ActiveDrafter, AdaptivePolicy, DeferredSync, MAX_DEFERRED_DFLASH_TOKENS,
    MAX_DEFERRED_MTP_TOKENS,
};
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::dflash_decode::{
    select_single_token, verify_greedy_chain, verify_stochastic_chain,
};
use crate::qwen4::hot_mtp::HotMtpState;
use crate::qwen4::mtp::MtpDraftModel;
use crate::qwen4::mtp_decode::{MtpDecodeStats, build_mtp_stats};
use crate::qwen4::mtp_sampled::{MtpSampleConfig, SparseDist, SplitMixRng};

/// Streams 100% lossless adaptive dual-drafter speculative decoding (`DFlash2 L=8` <-> `MTP k=1`)
/// for both greedy (`sample_cfg = None`) and exact Leviathan stochastic (`Some`) decoding.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
    let num_props = dflash.config().num_proposals();
    let tap_layers = &dflash.config().target_layer_ids;
    let tap_width = to_i32(tap_layers.len() * dflash.config().hidden_size)?;
    let hc_width = to_i32(mtp.hc_count * mtp.hidden_size)?;
    let temp = sample_cfg.map_or(0.0, |c| c.temperature);
    let mut prng = sample_cfg.map(|c| SplitMixRng::from_seed(c.seed));
    let mut seen_tokens: Option<HashSet<u32>> = sample_cfg
        .filter(|c| c.has_presence_penalty())
        .map(|_| HashSet::from([first_token.0]));

    mtp_state.reserve(
        backend,
        model,
        mtp_state.cache.offset + max_new_tokens.min(4_096) + 16,
    )?;

    let mut policy = AdaptivePolicy::new(first_token, committed_tokens.len(), sample_cfg.is_some());
    let mut deferred = DeferredSync::new();
    let mut mtp_pending_h = Some(first_hidden);
    let mut mtp_pending_toks = vec![first_token];
    if policy.active == ActiveDrafter::Mtp {
        mtp_state.tail_hidden = None;
    }

    let mut cur_tok = first_token;
    let (mut verify_steps, mut proposed_drafts, mut accepted_drafts, mut produced) = (0, 0, 0, 0);
    let (mut draft_secs, mut verify_secs, mut commit_secs) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut uniforms = vec![0.0_f32; num_props];
    let mut step_emitted = Vec::with_capacity(num_props + 1);
    let t_start = Instant::now();

    while produced < max_new_tokens {
        let remaining = max_new_tokens - produced;
        if remaining == 1 {
            let tv = Instant::now();
            let (logits, h_out, _, maybe_taps) = model.forward_verify_batch_tapped(
                backend,
                &[cur_tok],
                target_cache,
                tap_layers,
                dflash.tap_mode(),
            )?;
            let next_tok = select_single_token(
                backend,
                &logits,
                sample_cfg,
                prng.as_mut(),
                seen_tokens.as_ref(),
            )?;
            verify_secs += tv.elapsed().as_secs_f64();
            let tc = Instant::now();
            committed_tokens.push(cur_tok);
            if let Some(taps) = maybe_taps {
                deferred.dflash_taps.push(taps);
                deferred.dflash_tap_tokens += 1;
            }
            if policy.active == ActiveDrafter::DFlash {
                deferred.mtp_hiddens.push(h_out);
                deferred.mtp_tokens.push(cur_tok);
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
            }
            deferred.flush_dflash(dflash, backend, ring)?;
            deferred.flush_mtp(mtp, model, backend, mtp_state)?;
            commit_secs += tc.elapsed().as_secs_f64();
            verify_steps += 1;
            produced += 1;
            let _ = on_token(next_tok);
            break;
        }

        let step_t0 = Instant::now();
        step_emitted.clear();

        if policy.active == ActiveDrafter::DFlash {
            let td = Instant::now();
            if let Some(r) = prng.as_mut() {
                for u in &mut uniforms {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        *u = r.next_unit() as f32;
                    }
                }
            }
            let path = dflash.propose_block(model, backend, cur_tok, ring, temp, &uniforms)?;
            draft_secs += td.elapsed().as_secs_f64();

            let active_props = num_props.min(remaining - 1);
            let mut verify_toks = Vec::with_capacity(1 + active_props);
            verify_toks.push(cur_tok);
            verify_toks.extend_from_slice(&path.tokens[..active_props]);

            let tv = Instant::now();
            let (logits, target_hiddens, verify_state, maybe_taps) = model
                .forward_verify_batch_tapped(
                    backend,
                    &verify_toks,
                    target_cache,
                    tap_layers,
                    dflash.tap_mode(),
                )?;
            let (accepted, bonus_or_fix) = if let (Some(cfg), Some(r)) = (sample_cfg, prng.as_mut())
            {
                let dists = SparseDist::from_tensor_rows_penalized(
                    backend,
                    &logits,
                    verify_toks.len(),
                    cfg,
                    seen_tokens.as_ref(),
                    &path.tokens[..active_props],
                )?;
                verify_stochastic_chain(
                    &path.tokens[..active_props],
                    &path.candidate_ids[..active_props],
                    &path.q_rows[..active_props],
                    &dists,
                    r,
                )
            } else {
                let raw_ids = backend.argmax_tokens(&logits)?;
                verify_greedy_chain(&path.tokens[..active_props], &raw_ids)?
            };
            verify_secs += tv.elapsed().as_secs_f64();

            let (mut stop, mut emitted_drafts) = (false, 0usize);
            for &d in &path.tokens[..accepted] {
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
                step_emitted.push(bonus_or_fix);
                if !on_token(bonus_or_fix) {
                    stop = true;
                }
            }

            let tc = Instant::now();
            let keep = emitted_drafts + 1;
            model.commit_verify_state(backend, target_cache, verify_state, keep)?;
            committed_tokens.extend_from_slice(&verify_toks[..keep]);
            if let Some(seen) = seen_tokens.as_mut() {
                for &tok in &step_emitted {
                    seen.insert(tok.0);
                }
            }
            if let Some(taps) = maybe_taps {
                let kt = backend.slice(&taps, &[0, 0, 0], &[1, to_i32(keep)?, tap_width])?;
                dflash.append_context_hidden(backend, &kt, ring)?;
            }
            let kh = backend.slice(&target_hiddens, &[0, 0, 0], &[1, to_i32(keep)?, hc_width])?;
            deferred.mtp_hiddens.push(kh);
            deferred.mtp_tokens.extend_from_slice(&verify_toks[..keep]);

            let switched =
                !stop && policy.observe_dflash(&step_emitted, step_t0.elapsed().as_secs_f64());
            if stop || switched || deferred.mtp_tokens.len() >= MAX_DEFERRED_MTP_TOKENS {
                deferred.flush_mtp(mtp, model, backend, mtp_state)?;
            }
            if switched {
                mtp_pending_h = mtp_state.tail_hidden.take();
                mtp_pending_toks.clear();
                mtp_pending_toks.push(bonus_or_fix);
            }
            commit_secs += tc.elapsed().as_secs_f64();
            verify_steps += 1;
            proposed_drafts += active_props;
            accepted_drafts += accepted;
            if verify_steps % 32 == 0 {
                target_cache.materialize_quest(backend)?;
            }
            cur_tok = bonus_or_fix;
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
            let (logits, target_hiddens, verify_state, maybe_taps) = model
                .forward_verify_batch_tapped(
                    backend,
                    &verify_toks,
                    target_cache,
                    tap_layers,
                    dflash.tap_mode(),
                )?;
            let (accepted, bonus_or_fix) = if let (Some(cfg), Some(r), Some(q)) =
                (sample_cfg, prng.as_mut(), q_dist.as_ref())
            {
                let p = SparseDist::from_tensor_rows_penalized(
                    backend,
                    &logits,
                    2,
                    cfg,
                    seen_tokens.as_ref(),
                    &[draft_tok],
                )?;
                if r.next_unit() * q.prob(draft_tok.0).max(1e-12) <= p[0].prob(draft_tok.0) {
                    (1usize, TokenId(p[1].sample(r)))
                } else {
                    (0usize, TokenId(p[0].sample_residual(q, r)))
                }
            } else {
                let raw_ids = backend.argmax_tokens(&logits)?;
                verify_greedy_chain(&[draft_tok], &raw_ids)?
            };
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

            let tc = Instant::now();
            let keep = emitted_drafts + 1;
            model.commit_verify_state(backend, target_cache, verify_state, keep)?;
            committed_tokens.extend_from_slice(&verify_toks[..keep]);
            if let Some(seen) = seen_tokens.as_mut() {
                for &tok in &step_emitted {
                    seen.insert(tok.0);
                }
            }
            if let Some(taps) = maybe_taps {
                let kt = backend.slice(&taps, &[0, 0, 0], &[1, to_i32(keep)?, tap_width])?;
                deferred.dflash_taps.push(kt);
                deferred.dflash_tap_tokens += keep;
            }
            let switched =
                !stop && policy.observe_mtp(&step_emitted, step_t0.elapsed().as_secs_f64());
            if stop || switched {
                mtp_state.finalize_after_verify(
                    mtp,
                    model,
                    backend,
                    &target_hiddens,
                    &verify_toks[1..keep],
                )?;
                deferred.flush_dflash(dflash, backend, ring)?;
                mtp_pending_h = None;
            } else {
                if deferred.dflash_tap_tokens >= MAX_DEFERRED_DFLASH_TOKENS {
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
                target_cache.materialize_quest(backend)?;
                mtp_state.materialize_quest(backend)?;
            }
            cur_tok = bonus_or_fix;
            if stop {
                break;
            }
        }
    }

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
