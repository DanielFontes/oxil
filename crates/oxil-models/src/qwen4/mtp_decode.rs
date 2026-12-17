//! Lossless greedy speculative decoding loop driven by [`MtpDraftModel`].

use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};
use serde::Serialize;

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::{AttentionLayerCache, Qwen4Cache};
use crate::qwen4::decode::{AttnRollbackSnap, restore_attn_cache_exact, snapshot_attn_cache};
use crate::qwen4::hot_mtp::HotMtpState;
use crate::qwen4::mtp::{MtpDraftModel, to_i32};

/// Telemetry returned by lossless `Lightning MTP` speculative greedy decoding.
#[derive(Debug, Clone, Serialize)]
pub struct MtpDecodeStats {
    /// Draft depth `k` proposed per verification step (`1..=4`).
    pub draft_k: usize,
    /// Number of target-model verification passes executed.
    pub verify_steps: usize,
    /// Total tokens generated during the timed speculative decode loop.
    pub generated_tokens: usize,
    /// Total draft tokens proposed by `MtpDraftModel`.
    pub proposed_drafts: usize,
    /// Total draft tokens accepted verbatim by the target model.
    pub accepted_drafts: usize,
    /// Empirical per-draft acceptance rate (`accepted_drafts / proposed_drafts`).
    pub acceptance_rate: f64,
    /// Mean tokens emitted per target verification pass (`generated_tokens / verify_steps`).
    pub mean_tokens_per_step: f64,
    /// Total speculative decode wall time in milliseconds.
    pub decode_ms: f64,
    /// Cumulative time spent in `MtpDraftModel` drafting (ms).
    pub draft_ms: f64,
    /// Cumulative time spent in target-model batched verification (ms).
    pub verify_ms: f64,
    /// Cumulative time spent in exact `O(1)` rollback/commit (ms).
    pub commit_ms: f64,
    /// Sustained lossless speculative decode throughput in tokens/sec.
    pub decode_tok_s: f64,
}

impl MtpDraftModel {
    /// Runs 100% lossless greedy speculative decoding (`draft_k` in `1..=4`) and returns
    /// `(generated_tokens_including_first, stats)` matching standard greedy decode bit-for-bit.
    #[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
    pub fn decode_greedy_speculative(
        &self,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        target_cache: &mut Qwen4Cache,
        mtp_cache: &mut AttentionLayerCache,
        first_token: TokenId,
        first_hidden: Tensor,
        decode_steps: usize,
        draft_k: usize,
    ) -> Result<(Vec<u32>, MtpDecodeStats), ModelError> {
        let k_max = draft_k.clamp(1, 4);
        let width = to_i32(self.hc_count * self.hidden_size)?;
        let mut generated = Vec::with_capacity(1 + decode_steps);
        generated.push(first_token.0);

        let mut cur_tok = first_token;
        let mut pending_h = first_hidden;
        let mut pending_toks = vec![first_token];

        let mut verify_steps = 0usize;
        let mut proposed_drafts = 0usize;
        let mut accepted_drafts = 0usize;
        let mut produced = 0usize;
        let mut draft_secs = 0.0_f64;
        let mut verify_secs = 0.0_f64;
        let mut commit_secs = 0.0_f64;

        let t_start = Instant::now();
        while produced < decode_steps {
            let remaining = decode_steps - produced;
            if remaining == 1 {
                let tv = Instant::now();
                let logits = model.forward(backend, &[cur_tok], target_cache)?;
                let next_id = u32::try_from(backend.argmax_last_token(&logits)?)
                    .map_err(|_| ModelError::InvalidShape("negative argmax token id".into()))?;
                verify_secs += tv.elapsed().as_secs_f64();
                generated.push(next_id);
                verify_steps += 1;
                produced += 1;
                break;
            }
            let step_k = k_max.min(remaining - 1);
            let td = Instant::now();
            let (drafts, mtp_exact_snap) =
                self.propose_drafts(model, backend, &pending_h, &pending_toks, mtp_cache, step_k)?;
            draft_secs += td.elapsed().as_secs_f64();

            // 3. Batched lossless target verification of `[cur_tok, d_1, ..., d_k]`.
            let tv = Instant::now();
            let mut verify_toks = Vec::with_capacity(1 + step_k);
            verify_toks.push(cur_tok);
            verify_toks.extend_from_slice(&drafts);
            let (target_preds, target_hiddens, verify_state) =
                model.forward_verify_batch(backend, &verify_toks, target_cache)?;
            verify_secs += tv.elapsed().as_secs_f64();

            // 4. Lossless greedy acceptance: accept `d_i` iff `argmax(target_logits[i]) == d_i`.
            let tc = Instant::now();
            let mut accepted = 0usize;
            let mut bonus_or_fix = target_preds[0];
            for i in 0..step_k {
                if target_preds[i] == drafts[i] {
                    accepted += 1;
                    bonus_or_fix = target_preds[i + 1];
                } else {
                    bonus_or_fix = target_preds[i];
                    break;
                }
            }

            // 5. Exact O(1) rollback of target cache & MTP draft cache (zero recompute!).
            let keep = accepted + 1;
            model.commit_verify_state(backend, target_cache, verify_state, keep)?;
            if step_k > 1 {
                restore_attn_cache_exact(mtp_cache, mtp_exact_snap);
            }
            commit_secs += tc.elapsed().as_secs_f64();

            for &d in drafts.iter().take(accepted) {
                generated.push(d.0);
            }
            generated.push(bonus_or_fix.0);

            verify_steps += 1;
            proposed_drafts += step_k;
            accepted_drafts += accepted;
            produced += keep;

            if produced < decode_steps {
                pending_h =
                    backend.slice(&target_hiddens, &[0, 0, 0], &[1, to_i32(keep)?, width])?;
                pending_toks.clear();
                pending_toks.extend_from_slice(&drafts[..accepted]);
                pending_toks.push(bonus_or_fix);
                cur_tok = bonus_or_fix;
            }
        }
        backend.synchronize()?;
        let stats = build_mtp_stats(
            k_max,
            verify_steps,
            produced,
            proposed_drafts,
            accepted_drafts,
            t_start.elapsed().as_secs_f64(),
            draft_secs,
            verify_secs,
            commit_secs,
        );
        Ok((generated, stats))
    }

    pub(super) fn propose_drafts(
        &self,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        pending_h: &Tensor,
        pending_toks: &[TokenId],
        mtp_cache: &mut AttentionLayerCache,
        step_k: usize,
    ) -> Result<(Vec<TokenId>, AttnRollbackSnap), ModelError> {
        let (d1, mut draft_h) = self.draft_step(
            model,
            backend,
            pending_h,
            pending_toks,
            mtp_cache,
            step_k > 1,
        )?;
        let mtp_exact_snap = snapshot_attn_cache(mtp_cache);
        let mut drafts = Vec::with_capacity(step_k);
        drafts.push(d1);
        let mut prev_draft = d1;
        for step_idx in 1..step_k {
            let cur_h = draft_h
                .as_ref()
                .ok_or_else(|| ModelError::InvalidShape("missing MTP draft hidden".into()))?;
            let (di, next_h) = self.draft_step(
                model,
                backend,
                cur_h,
                &[prev_draft],
                mtp_cache,
                step_idx + 1 < step_k,
            )?;
            drafts.push(di);
            draft_h = next_h;
            prev_draft = di;
        }
        Ok((drafts, mtp_exact_snap))
    }

    /// Streams lossless greedy speculative decoding (`draft_k` in `1..=4`) token-by-token via
    /// `on_token`, stopping immediately when `on_token` returns `false` (EOS, stop seq, or cancel).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_greedy_streaming<F>(
        &self,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        target_cache: &mut Qwen4Cache,
        mtp_state: &mut HotMtpState,
        first_token: TokenId,
        first_hidden: Tensor,
        max_new_tokens: usize,
        draft_k: usize,
        committed_tokens: &mut Vec<TokenId>,
        mut on_token: F,
    ) -> Result<MtpDecodeStats, ModelError>
    where
        F: FnMut(TokenId) -> bool,
    {
        let k_max = draft_k.clamp(1, 4);
        let width = to_i32(self.hc_count * self.hidden_size)?;
        mtp_state.reserve(
            backend,
            model,
            mtp_state.cache.offset + max_new_tokens.min(4_096) + 16,
        )?;

        let mut cur_tok = first_token;
        let mut pending_h = first_hidden;
        let mut pending_toks = vec![first_token];
        let mut verify_steps = 0usize;
        let (mut proposed_drafts, mut accepted_drafts, mut produced) = (0usize, 0usize, 0usize);
        let (mut draft_secs, mut verify_secs, mut commit_secs) = (0.0_f64, 0.0_f64, 0.0_f64);
        let t_start = Instant::now();
        while produced < max_new_tokens {
            let remaining = max_new_tokens - produced;
            if remaining == 1 {
                let tv = Instant::now();
                let (logits, h_out, _) =
                    model.forward_verify_batch_logits(backend, &[cur_tok], target_cache)?;
                let next_id = u32::try_from(backend.argmax_last_token(&logits)?)
                    .map_err(|_| ModelError::InvalidShape("negative argmax token id".into()))?;
                verify_secs += tv.elapsed().as_secs_f64();
                let tc = Instant::now();
                let mtp_out = self.forward_hidden_step(
                    backend,
                    &pending_h,
                    &pending_toks,
                    &model.embed_tokens,
                    &mut mtp_state.cache,
                )?;
                backend.eval(&mtp_out)?;
                backend.eval(&h_out)?;
                mtp_state.tail_hidden = Some(h_out);
                committed_tokens.push(cur_tok);
                commit_secs += tc.elapsed().as_secs_f64();
                verify_steps += 1;
                produced += 1;
                let _ = on_token(TokenId(next_id));
                break;
            }
            let step_k = k_max.min(remaining - 1);
            let td = Instant::now();
            let (drafts, mtp_snap) = self.propose_drafts(
                model,
                backend,
                &pending_h,
                &pending_toks,
                &mut mtp_state.cache,
                step_k,
            )?;
            draft_secs += td.elapsed().as_secs_f64();

            let tv = Instant::now();
            let mut verify_toks = Vec::with_capacity(1 + step_k);
            verify_toks.push(cur_tok);
            verify_toks.extend_from_slice(&drafts);
            let (target_preds, target_hiddens, verify_state) =
                model.forward_verify_batch(backend, &verify_toks, target_cache)?;
            verify_secs += tv.elapsed().as_secs_f64();

            let mut accepted = 0usize;
            let mut bonus_or_fix = target_preds[0];
            for i in 0..step_k {
                if target_preds[i] == drafts[i] {
                    accepted += 1;
                    bonus_or_fix = target_preds[i + 1];
                } else {
                    bonus_or_fix = target_preds[i];
                    break;
                }
            }

            // Emit to `on_token` BEFORE committing so mid-block EOS/stop rolls back any post-EOS
            // draft tokens and keeps `HotSession` + `HotMtpState` aligned for Turn 2 `hot_live`.
            let mut keep_going = true;
            let mut emitted_drafts = 0usize;
            for &d in drafts.iter().take(accepted) {
                produced += 1;
                if !on_token(d) {
                    keep_going = false;
                    break;
                }
                emitted_drafts += 1;
            }
            if keep_going {
                produced += 1;
                keep_going = on_token(bonus_or_fix);
            }

            let tc = Instant::now();
            let keep = emitted_drafts + 1;
            model.commit_verify_state(backend, target_cache, verify_state, keep)?;
            committed_tokens.extend_from_slice(&verify_toks[..keep]);
            if step_k > 1 {
                restore_attn_cache_exact(&mut mtp_state.cache, mtp_snap);
            }

            verify_steps += 1;
            proposed_drafts += step_k;
            accepted_drafts += accepted;
            if verify_steps.is_multiple_of(64) {
                target_cache.materialize_quest(backend)?;
                mtp_state.materialize_quest(backend)?;
            }

            if !keep_going || produced >= max_new_tokens {
                mtp_state.finalize_after_verify(
                    self,
                    model,
                    backend,
                    &target_hiddens,
                    &drafts[..emitted_drafts],
                )?;
                commit_secs += tc.elapsed().as_secs_f64();
                break;
            }
            commit_secs += tc.elapsed().as_secs_f64();

            pending_h = backend.slice(&target_hiddens, &[0, 0, 0], &[1, to_i32(keep)?, width])?;
            pending_toks.clear();
            pending_toks.extend_from_slice(&drafts[..emitted_drafts]);
            pending_toks.push(bonus_or_fix);
            cur_tok = bonus_or_fix;
        }

        backend.synchronize()?;
        Ok(build_mtp_stats(
            k_max,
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
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
pub(super) fn build_mtp_stats(
    draft_k: usize,
    verify_steps: usize,
    generated_tokens: usize,
    proposed_drafts: usize,
    accepted_drafts: usize,
    decode_secs: f64,
    draft_secs: f64,
    verify_secs: f64,
    commit_secs: f64,
) -> MtpDecodeStats {
    MtpDecodeStats {
        draft_k,
        verify_steps,
        generated_tokens,
        proposed_drafts,
        accepted_drafts,
        acceptance_rate: if proposed_drafts > 0 {
            (accepted_drafts as f64) / (proposed_drafts as f64)
        } else {
            0.0
        },
        mean_tokens_per_step: if verify_steps > 0 {
            (generated_tokens as f64) / (verify_steps as f64)
        } else {
            0.0
        },
        decode_ms: decode_secs * 1_000.0,
        draft_ms: draft_secs * 1_000.0,
        verify_ms: verify_secs * 1_000.0,
        commit_ms: commit_secs * 1_000.0,
        decode_tok_s: if decode_secs > 0.0 {
            (generated_tokens as f64) / decode_secs
        } else {
            0.0
        },
    }
}
