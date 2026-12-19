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
use crate::qwen4::direct_scratch::DecodeScratchGuard;
use crate::qwen4::direct_spec_ops::{
    PendingTaps, commit_block_direct_or_mlx, flush_pending_taps, propose_block_with_pending,
    sync_direct_qwen4, verify_block_direct_or_mlx, verify_single_direct_or_mlx,
};
use crate::qwen4::mtp_decode::{MtpDecodeStats, build_mtp_stats};
use crate::qwen4::mtp_sampled::{MtpSampleConfig, SparseDist, SplitMixRng};
use crate::qwen4::spec_calibrator::{StepCosts, VerifyBudget};
use crate::qwen4::spec_tree::{SpecTreePlan, spec_tree_enabled, truncating_spec_tree_enabled};
use crate::qwen4::spec_tree_builder::build_adaptive_spec_tree;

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
        let mut scratch = DecodeScratchGuard::new();
        let num_props = self.config().num_proposals();
        let tap_layers = &self.config().target_layer_ids;
        let tap_width_usize = tap_layers.len() * self.config().hidden_size;
        let tap_width = to_i32(tap_width_usize)?;
        let temp = sample_cfg.map_or(0.0, |c| c.temperature);
        let mut prng = sample_cfg.map(|c| SplitMixRng::from_seed(c.seed));
        let mut seen_tokens: Option<HashSet<u32>> = sample_cfg
            .filter(|c| c.has_presence_penalty())
            .map(|_| HashSet::from([first_token.0]));

        let tail_start = committed_tokens.len().saturating_sub(64);
        ring.observe_token_ids(&committed_tokens[tail_start..]);
        ring.observe_token_ids(&[first_token]);

        let direct_l16 = model.supports_direct_l16(backend, target_cache);
        let is_stochastic = sample_cfg.is_some_and(|c| !c.is_greedy());
        let use_adaptive_tree = direct_l16 && spec_tree_enabled();
        let mut spec_budget = VerifyBudget::new(is_stochastic);
        let mut step_costs = StepCosts::new();
        let mut cur_tok = first_token;
        let mut verify_steps = 0usize;
        let mut proposed_drafts = 0usize;
        let mut accepted_drafts = 0usize;
        let mut produced = 0usize;
        let mut draft_secs = 0.0_f64;
        let mut verify_secs = 0.0_f64;
        let mut commit_secs = 0.0_f64;
        let mut uniforms = vec![0.0_f32; num_props];
        let mut pending_taps: Option<PendingTaps> = None;

        let t_start = Instant::now();
        while produced < max_new_tokens {
            let remaining = max_new_tokens - produced;
            if remaining == 1 {
                flush_pending_taps(
                    self,
                    model,
                    backend,
                    ring,
                    pending_taps.take(),
                    tap_width,
                    true,
                    &mut scratch,
                )?;
                let tv = Instant::now();
                let (next_tok, _, kept_tap) = verify_single_direct_or_mlx(
                    model,
                    self,
                    backend,
                    cur_tok,
                    target_cache,
                    sample_cfg,
                    prng.as_mut(),
                    seen_tokens.as_ref(),
                    tap_width_usize,
                    false,
                    &mut scratch,
                )?;
                verify_secs += tv.elapsed().as_secs_f64();
                let tc = Instant::now();
                committed_tokens.push(cur_tok);
                ring.observe_token_ids(&[cur_tok]);
                flush_pending_taps(
                    self,
                    model,
                    backend,
                    ring,
                    kept_tap,
                    tap_width,
                    false,
                    &mut scratch,
                )?;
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
            let path = propose_block_with_pending(
                self,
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
            let draft_step_secs = td.elapsed().as_secs_f64();
            draft_secs += draft_step_secs;

            let max_props = num_props.min(remaining - 1);
            let adaptive_tree = use_adaptive_tree.then(|| {
                build_adaptive_spec_tree(
                    cur_tok,
                    &path,
                    None,
                    &spec_budget,
                    &step_costs,
                    temp,
                    16,
                    15usize.min(remaining - 1),
                    prng.as_mut(),
                )
            });
            let dyn_k = path
                .dynamic_k
                .min(num_props)
                .max(2.min(num_props))
                .min(max_props);
            let fallback_plan;
            let tree_plan: &SpecTreePlan = if let Some(at) = adaptive_tree.as_ref() {
                &at.plan
            } else if sample_cfg.is_none()
                && max_props == num_props
                && truncating_spec_tree_enabled()
                && model.can_verify_tree(target_cache)
                && let Some(tree) = path
                    .greedy_tree
                    .as_ref()
                    .filter(|t| t.has_fork() && t.tokens.len() == 1 + max_props)
            {
                fallback_plan = tree.clone();
                &fallback_plan
            } else {
                let mut verify_toks = Vec::with_capacity(1 + dyn_k);
                verify_toks.push(cur_tok);
                verify_toks.extend_from_slice(&path.tokens[..dyn_k]);
                fallback_plan = SpecTreePlan::linear(verify_toks);
                &fallback_plan
            };
            let active_props = tree_plan.max_depth();

            let tv = Instant::now();
            let verified = verify_block_direct_or_mlx(
                model,
                self,
                backend,
                tree_plan,
                adaptive_tree.as_ref(),
                &path.tokens[..dyn_k],
                Some(&path),
                target_cache,
                sample_cfg,
                prng.as_mut(),
                seen_tokens.as_ref(),
                false,
                false,
                &mut scratch,
            )?;
            let accepted = verified.accepted_toks.len();
            let verify_step_secs = tv.elapsed().as_secs_f64();
            verify_secs += verify_step_secs;
            step_costs.observe_draft(draft_step_secs * 1e3);
            step_costs.observe_verify(verified.verified_len, verify_step_secs * 1e3);
            if !verified.edge_obs.is_empty() {
                spec_budget.observe_step(&verified.edge_obs);
            }

            // Emit to `on_token` BEFORE committing so mid-block EOS/stop rolls back any
            // post-EOS draft tokens and keeps `HotSession` 100% aligned for Turn 2 `hot_live`!
            let mut stop = false;
            let mut emitted_drafts = 0usize;
            for &d in &verified.accepted_toks {
                produced += 1;
                if !on_token(d) {
                    stop = true;
                    break;
                }
                emitted_drafts += 1;
            }
            if !stop {
                produced += 1;
                if !on_token(verified.bonus_or_fix) {
                    stop = true;
                }
            }

            let tc = Instant::now();
            let keep = emitted_drafts + 1;
            let commit_indices = &verified.node_indices[..keep];
            let (next_taps, _) = commit_block_direct_or_mlx(
                model,
                backend,
                target_cache,
                tree_plan,
                verified.v_state,
                commit_indices,
                tap_width_usize,
                tap_width,
                true,
                true,
                None,
                &mut scratch,
            )?;
            pending_taps = next_taps;
            let mut committed_step = Vec::with_capacity(keep);
            committed_step.push(cur_tok);
            committed_step.extend_from_slice(&verified.accepted_toks[..emitted_drafts]);
            committed_tokens.extend_from_slice(&committed_step);
            ring.observe_token_ids(&committed_step);
            if let Some(seen) = seen_tokens.as_mut() {
                for &d in &verified.accepted_toks[..emitted_drafts] {
                    seen.insert(d.0);
                }
                if !stop {
                    seen.insert(verified.bonus_or_fix.0);
                }
            }
            commit_secs += tc.elapsed().as_secs_f64();

            verify_steps += 1;
            proposed_drafts += active_props;
            accepted_drafts += accepted;
            if verify_steps.is_multiple_of(32) && target_cache.has_quest_bounds() {
                sync_direct_qwen4()?;
                scratch.invalidate_all();
                target_cache.materialize_quest(backend)?;
            }
            cur_tok = verified.bonus_or_fix;
            if stop {
                break;
            }
        }
        sync_direct_qwen4()?;
        flush_pending_taps(
            self,
            model,
            backend,
            ring,
            pending_taps.take(),
            tap_width,
            false,
            &mut scratch,
        )?;
        ring.materialize(backend)?;
        drop(scratch);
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
    if target_argmax.len() < drafts.len() + 1 {
        return Err(ModelError::InvalidShape(format!(
            "verify_greedy_chain: expected at least {} target argmax ids, got {}",
            drafts.len() + 1,
            target_argmax.len()
        )));
    }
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
        if q_d > 0.0 && p_d > 0.0 && (p_d >= q_d || rng.next_unit() * q_d < p_d) {
            accepted += 1;
        } else {
            let fix = target_dists[s].sample_residual(&q_dist, rng);
            return (accepted, TokenId(fix));
        }
    }
    let bonus = target_dists[drafts.len()].sample(rng);
    (accepted, TokenId(bonus))
}

/// Exact Leviathan et al. (2023) speculative verification for a deterministic point-mass draft
/// chain (`q_s(d_s) = 1.0`, `q_s(v) = 0.0` for `v != d_s`), e.g. `SuffixLookup` (`SAM`) under
/// stochastic sampling (`temperature > 0.0`).
///
/// Exact marginal proof at every step `s`:
/// - Accept `d_s` with probability `min(1, p_s(d_s) / 1) = p_s(d_s)`.
/// - Otherwise (probability `1 - p_s(d_s)`), draw from `p_s(v) / (1 - p_s(d_s))` over `v != d_s`.
/// - Marginals: `P(d_s) = p_s(d_s)` and `P(v) = (1 - p_s(d_s)) * p_s(v) / (1 - p_s(d_s)) = p_s(v)`.
pub(super) fn verify_stochastic_deterministic_chain(
    drafts: &[TokenId],
    target_dists: &[SparseDist],
    rng: &mut SplitMixRng,
) -> (usize, TokenId) {
    let mut accepted = 0usize;
    for (s, &draft) in drafts.iter().enumerate() {
        let d = draft.0;
        let p_d = target_dists[s].prob(d);
        if p_d >= 1.0 || (p_d > 0.0 && rng.next_unit() < p_d) {
            accepted += 1;
        } else {
            let fix = target_dists[s].sample_excluding(d, rng);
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

    #[test]
    fn sam_deterministic_stochastic_verification_preserves_exact_joint_distribution() {
        // 1. Single-step exact marginal across in-support (d=0, d=1) AND out-of-support (d=99) drafts.
        let target_p = [0.20_f32, 0.45, 0.25, 0.10];
        let target_dists = vec![
            SparseDist::from_pairs(&[0, 1, 2, 3], &target_p),
            SparseDist::from_pairs(&[0], &[1.0]),
        ];
        let trials = 200_000u64;
        for &draft_id in &[0u32, 1u32, 99u32] {
            let mut rng = SplitMixRng::from_seed(Some(77 + u64::from(draft_id)));
            let mut counts = [0u64; 4];
            let mut acc_count = 0u64;
            for _ in 0..trials {
                let (acc, tok) = verify_stochastic_deterministic_chain(
                    &[TokenId(draft_id)],
                    &target_dists,
                    &mut rng,
                );
                let emitted = if acc == 1 {
                    acc_count += 1;
                    draft_id
                } else {
                    tok.0
                };
                assert!(emitted < 4, "out-of-support token {emitted} was emitted!");
                counts[emitted as usize] += 1;
            }
            if draft_id == 99 {
                assert_eq!(
                    acc_count, 0,
                    "zero-probability draft must NEVER be accepted"
                );
            }
            #[allow(clippy::cast_precision_loss)]
            for i in 0..4 {
                let emp = (counts[i] as f64) / (trials as f64);
                let err = (emp - f64::from(target_p[i])).abs();
                assert!(
                    err < 0.005,
                    "draft={draft_id} token={i}: empirical {emp} vs target {}",
                    target_p[i]
                );
            }
        }

        // 2. Multi-step chain (2 drafts + bonus): verify exact 2-token joint distribution P(t0, t1).
        let p0 = [0.60_f32, 0.40];
        let p1_given_0 = [0.75_f32, 0.25];
        let p1_given_1 = [0.30_f32, 0.70];
        let d0 = SparseDist::from_pairs(&[0, 1], &p0);
        let d1_0 = SparseDist::from_pairs(&[0, 1], &p1_given_0);
        let d1_1 = SparseDist::from_pairs(&[0, 1], &p1_given_1);
        let chain_dists = vec![d0, d1_0, SparseDist::from_pairs(&[0], &[1.0])];
        let mut rng = SplitMixRng::from_seed(Some(1337));
        let mut joint = [[0u64; 2]; 2];
        for _ in 0..trials {
            // Draft proposes [0, 0]; if t0 rejects (emits 1), draw t1 from true p1(. | t0=1).
            let (acc, fix_or_bonus) = verify_stochastic_deterministic_chain(
                &[TokenId(0), TokenId(0)],
                &chain_dists,
                &mut rng,
            );
            let (t0, t1) = match acc {
                0 => (fix_or_bonus.0, d1_1.sample(&mut rng)),
                1 => (0, fix_or_bonus.0),
                _ => (0, 0),
            };
            joint[t0 as usize][t1 as usize] += 1;
        }
        let expected = [
            [
                f64::from(p0[0]) * f64::from(p1_given_0[0]),
                f64::from(p0[0]) * f64::from(p1_given_0[1]),
            ],
            [
                f64::from(p0[1]) * f64::from(p1_given_1[0]),
                f64::from(p0[1]) * f64::from(p1_given_1[1]),
            ],
        ];
        #[allow(clippy::cast_precision_loss)]
        for a in 0..2 {
            for b in 0..2 {
                let emp = (joint[a][b] as f64) / (trials as f64);
                let err = (emp - expected[a][b]).abs();
                assert!(
                    err < 0.005,
                    "joint ({a},{b}): empirical {emp} vs expected {}",
                    expected[a][b]
                );
            }
        }
    }
}
