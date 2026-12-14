//! Lossless greedy and stochastic `DFlash2` (`L = 8`) block-diffusion speculative decode loops.

use std::collections::HashSet;
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::mtp_decode::{MtpDecodeStats, build_mtp_stats};
use crate::qwen4::mtp_sampled::{MtpSampleConfig, SparseDist, SplitMixRng};

impl DFlash2DraftModel {
    /// Runs 100% lossless greedy `DFlash2` (`block_size = 8`) speculative decoding and returns
    /// `(generated_tokens_including_first, stats)` matching baseline greedy decode bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_greedy_speculative(
        &self,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        target_cache: &mut Qwen4Cache,
        ring: &mut DFlashKvRing,
        first_token: TokenId,
        decode_steps: usize,
    ) -> Result<(Vec<u32>, MtpDecodeStats), ModelError> {
        let mut generated = Vec::with_capacity(1 + decode_steps);
        generated.push(first_token.0);
        let mut committed = Vec::new();
        let stats = self.decode_streaming_speculative(
            model,
            backend,
            target_cache,
            ring,
            first_token,
            decode_steps,
            None,
            &mut committed,
            &mut |tok| {
                generated.push(tok.0);
                true
            },
        )?;
        Ok((generated, stats))
    }

    /// Streams 100% lossless `DFlash2` (`block_size = 8`) speculative decoding (greedy when
    /// `sample_cfg` is `None`, or exact Leviathan rejection sampling when `Some`), calling
    /// `on_token` for every committed token and halting cleanly if it returns `false`.
    ///
    /// Appends every token committed into `target_cache` and `ring` into `committed_tokens` so
    /// `HotSession` stays bit-exact even when EOS/stop fires mid-block.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_streaming_speculative<F>(
        &self,
        model: &Qwen4MoeModel,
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
        let num_props = self.config().num_proposals();
        let tap_layers = &self.config().target_layer_ids;
        let tap_width = to_i32(tap_layers.len() * self.config().hidden_size)?;
        let temp = sample_cfg.map_or(0.0, |c| c.temperature);
        let mut prng = sample_cfg.map(|c| SplitMixRng::from_seed(c.seed));
        let mut seen_tokens: Option<HashSet<u32>> = sample_cfg
            .filter(|c| c.has_presence_penalty())
            .map(|_| HashSet::from([first_token.0]));

        let mut cur_tok = first_token;
        let mut verify_steps = 0usize;
        let mut proposed_drafts = 0usize;
        let mut accepted_drafts = 0usize;
        let mut produced = 0usize;
        let mut draft_secs = 0.0_f64;
        let mut verify_secs = 0.0_f64;
        let mut commit_secs = 0.0_f64;
        let mut uniforms = vec![0.0_f32; num_props];

        let t_start = Instant::now();
        while produced < max_new_tokens {
            let remaining = max_new_tokens - produced;
            if remaining == 1 {
                let tv = Instant::now();
                let (logits, _, _, maybe_taps) = model.forward_verify_batch_tapped(
                    backend,
                    &[cur_tok],
                    target_cache,
                    tap_layers,
                    self.tap_mode(),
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
                    self.append_context_hidden(backend, &taps, ring)?;
                }
                commit_secs += tc.elapsed().as_secs_f64();
                verify_steps += 1;
                produced += 1;
                let _ = on_token(next_tok);
                break;
            }

            let td = Instant::now();
            if let Some(r) = prng.as_mut() {
                for u in &mut uniforms {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        *u = r.next_unit() as f32;
                    }
                }
            }
            let path = self.propose_block(model, backend, cur_tok, ring, temp, &uniforms)?;
            draft_secs += td.elapsed().as_secs_f64();

            let active_props = num_props.min(remaining - 1);
            let mut verify_toks = Vec::with_capacity(1 + active_props);
            verify_toks.push(cur_tok);
            verify_toks.extend_from_slice(&path.tokens[..active_props]);

            let tv = Instant::now();
            let (logits, _, verify_state, maybe_taps) = model.forward_verify_batch_tapped(
                backend,
                &verify_toks,
                target_cache,
                tap_layers,
                self.tap_mode(),
            )?;
            let (accepted, bonus_or_fix) = if let (Some(cfg), Some(r)) = (sample_cfg, prng.as_mut())
            {
                let target_dists = SparseDist::from_tensor_rows_penalized(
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
                    &target_dists,
                    r,
                )
            } else {
                let raw_ids = backend.argmax_tokens(&logits)?;
                verify_greedy_chain(&path.tokens[..active_props], &raw_ids)?
            };
            verify_secs += tv.elapsed().as_secs_f64();

            // Emit to `on_token` BEFORE committing so mid-block EOS/stop rolls back any
            // post-EOS draft tokens and keeps `HotSession` 100% aligned for Turn 2 `hot_live`!
            let mut stop = false;
            let mut emitted_drafts = 0usize;
            for &d in &path.tokens[..accepted] {
                produced += 1;
                if !on_token(d) {
                    stop = true;
                    break;
                }
                emitted_drafts += 1;
            }
            if !stop {
                produced += 1;
                if !on_token(bonus_or_fix) {
                    stop = true;
                }
            }

            let tc = Instant::now();
            let keep = emitted_drafts + 1;
            model.commit_verify_state(backend, target_cache, verify_state, keep)?;
            committed_tokens.extend_from_slice(&verify_toks[..keep]);
            if let Some(seen) = seen_tokens.as_mut() {
                for &d in &path.tokens[..emitted_drafts] {
                    seen.insert(d.0);
                }
                if !stop {
                    seen.insert(bonus_or_fix.0);
                }
            }
            if let Some(taps) = maybe_taps {
                let kept_taps = backend.slice(&taps, &[0, 0, 0], &[1, to_i32(keep)?, tap_width])?;
                self.append_context_hidden_lazy(backend, &kept_taps, ring)?;
            }
            commit_secs += tc.elapsed().as_secs_f64();

            verify_steps += 1;
            proposed_drafts += active_props;
            accepted_drafts += accepted;
            if verify_steps.is_multiple_of(32) {
                target_cache.materialize_quest(backend)?;
            }
            cur_tok = bonus_or_fix;
            if stop {
                break;
            }
        }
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
}

pub(super) fn select_single_token(
    backend: &MlxBackend,
    logits: &Tensor,
    sample_cfg: Option<MtpSampleConfig>,
    rng: Option<&mut SplitMixRng>,
    seen_tokens: Option<&HashSet<u32>>,
) -> Result<TokenId, ModelError> {
    if let (Some(cfg), Some(r)) = (sample_cfg, rng) {
        let dists =
            SparseDist::from_tensor_rows_penalized(backend, logits, 1, cfg, seen_tokens, &[])?;
        Ok(TokenId(dists[0].sample(r)))
    } else {
        let id = u32::try_from(backend.argmax_last_token(logits)?)
            .map_err(|_| ModelError::InvalidShape("negative argmax token id".into()))?;
        Ok(TokenId(id))
    }
}

pub(super) fn verify_greedy_chain(
    drafts: &[TokenId],
    target_argmax: &[i32],
) -> Result<(usize, TokenId), ModelError> {
    let mut accepted = 0usize;
    let first = u32::try_from(target_argmax[0])
        .map_err(|_| ModelError::InvalidShape("negative target argmax id".into()))?;
    let mut bonus_or_fix = TokenId(first);
    for (i, &draft) in drafts.iter().enumerate() {
        let pred = u32::try_from(target_argmax[i])
            .map_err(|_| ModelError::InvalidShape("negative target argmax id".into()))?;
        if TokenId(pred) == draft {
            accepted += 1;
            let next = u32::try_from(target_argmax[i + 1])
                .map_err(|_| ModelError::InvalidShape("negative target argmax id".into()))?;
            bonus_or_fix = TokenId(next);
        } else {
            bonus_or_fix = TokenId(pred);
            break;
        }
    }
    Ok((accepted, bonus_or_fix))
}

pub(super) fn verify_stochastic_chain(
    drafts: &[TokenId],
    candidate_ids: &[Vec<u32>],
    q_rows: &[Vec<f32>],
    target_dists: &[SparseDist],
    rng: &mut SplitMixRng,
) -> (usize, TokenId) {
    let mut accepted = 0usize;
    for s in 0..drafts.len() {
        let d = drafts[s].0;
        let q_dist = SparseDist::from_pairs(&candidate_ids[s], &q_rows[s]);
        let q_d = q_dist.prob(d);
        let p_d = target_dists[s].prob(d);
        if q_d > 0.0 && rng.next_unit() * q_d <= p_d {
            accepted += 1;
        } else {
            let fix = target_dists[s].sample_residual(&q_dist, rng);
            return (accepted, TokenId(fix));
        }
    }
    let bonus = target_dists[drafts.len()].sample(rng);
    (accepted, TokenId(bonus))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash_stochastic_rejection_preserves_exact_target_marginal() {
        let cand_ids = vec![vec![0u32, 1, 2, 3]];
        let q_rows = vec![vec![0.50_f32, 0.30, 0.15, 0.05]];
        let target_p = [0.20_f32, 0.45, 0.25, 0.10];
        let target_dists = vec![
            SparseDist::from_pairs(&[0, 1, 2, 3], &target_p),
            SparseDist::from_pairs(&[0], &[1.0]),
        ];
        let mut rng = SplitMixRng::from_seed(Some(42));
        let mut counts = [0u64; 4];
        let trials = 200_000u64;
        for _ in 0..trials {
            let q_dist = SparseDist::from_pairs(&cand_ids[0], &q_rows[0]);
            let d = TokenId(q_dist.sample(&mut rng));
            let (acc, tok) =
                verify_stochastic_chain(&[d], &cand_ids, &q_rows, &target_dists, &mut rng);
            let emitted = if acc == 1 { d.0 } else { tok.0 };
            counts[emitted as usize] += 1;
        }
        #[allow(clippy::cast_precision_loss)]
        for i in 0..4 {
            let emp = (counts[i] as f64) / (trials as f64);
            let err = (emp - f64::from(target_p[i])).abs();
            assert!(
                err < 0.005,
                "token {i}: empirical {emp} vs target {}",
                target_p[i]
            );
        }
    }
}
