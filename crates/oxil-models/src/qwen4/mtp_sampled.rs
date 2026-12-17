//! Exact lossless stochastic speculative decoding (`Lightning MTP k = 1`, Leviathan et al. 2023)
//! preserving the exact target `temperature / top_k / top_p` marginal distribution.

use std::collections::HashSet;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::hot_mtp::HotMtpState;
use crate::qwen4::mtp::{MtpDraftModel, to_i32};
use crate::qwen4::mtp_decode::{MtpDecodeStats, build_mtp_stats};

/// Stochastic sampling controls for lossless speculative `Lightning MTP` decoding.
#[derive(Debug, Clone, Copy)]
pub struct MtpSampleConfig {
    /// Positive temperature (`> 0.0`).
    pub temperature: f32,
    /// Nucleus probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Top-K truncation limit (`0` disables truncation).
    pub top_k: usize,
    /// Optional deterministic PRNG seed.
    pub seed: Option<u64>,
    /// OpenAI-style presence penalty subtracted once from logits of tokens already generated (`0.0` disables).
    pub presence_penalty: f32,
}

impl MtpSampleConfig {
    /// Returns `true` when greedy (`temperature <= 0.0`) penalized argmax selection is requested.
    #[must_use]
    pub const fn is_greedy(self) -> bool {
        self.temperature <= 0.0
    }

    /// Returns `true` when a non-zero finite `presence_penalty` is active.
    #[must_use]
    pub const fn has_presence_penalty(self) -> bool {
        self.presence_penalty.is_finite() && self.presence_penalty != 0.0
    }
}

pub(super) struct SplitMixRng(u64);

impl SplitMixRng {
    pub(super) fn from_seed(seed: Option<u64>) -> Self {
        let s = seed.unwrap_or_else(|| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0x9E37_79B9_7F4A_7C15, |d| d.as_nanos());
            #[allow(clippy::cast_possible_truncation)]
            let low = nanos as u64;
            low ^ 0xA076_1D64_78BD_642F
        });
        Self(s)
    }

    #[allow(clippy::cast_precision_loss)]
    pub(super) fn next_unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Sparse filtered probability distribution (`(token_id, prob)` sorted descending by prob).
pub(super) struct SparseDist {
    entries: Vec<(u32, f64)>,
}

impl SparseDist {
    pub(super) fn from_pairs(ids: &[u32], probs: &[f32]) -> Self {
        let entries = ids
            .iter()
            .zip(probs.iter())
            .map(|(&id, &p)| (id, f64::from(p.max(0.0))))
            .collect();
        Self { entries }
    }

    fn from_candidates(mut kept: Vec<(u32, f32)>, cfg: MtpSampleConfig) -> Self {
        if kept.is_empty() {
            return Self {
                entries: vec![(0, 1.0)],
            };
        }
        if cfg.is_greedy() {
            let best = kept
                .into_iter()
                .filter(|(_, v)| v.is_finite())
                .min_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)))
                .map_or(0, |(id, _)| id);
            return Self {
                entries: vec![(best, 1.0)],
            };
        }
        let inv_temp = 1.0 / cfg.temperature.max(1e-5);
        let top_p = f64::from(cfg.top_p.clamp(1e-4, 1.0));
        if cfg.top_k > 0 && cfg.top_k < kept.len() {
            kept.select_nth_unstable_by(cfg.top_k, |a, b| b.1.total_cmp(&a.1));
            kept.truncate(cfg.top_k);
        }
        kept.sort_by(|a, b| b.1.total_cmp(&a.1));
        let raw_max = kept[0].1;
        let mut sum = 0.0_f64;
        let mut probs: Vec<(u32, f64)> = Vec::with_capacity(kept.len());
        for &(id, raw) in &kept {
            let p = f64::from(((raw - raw_max) * inv_temp).exp());
            sum += p;
            probs.push((id, p));
        }
        if sum <= 0.0 {
            return Self {
                entries: vec![(probs[0].0, 1.0)],
            };
        }
        Self::truncate_top_p(probs, sum, top_p)
    }

    pub(super) fn from_tensor_rows_penalized(
        backend: &MlxBackend,
        logits: &Tensor,
        expected_rows: usize,
        cfg: MtpSampleConfig,
        base_seen: Option<&HashSet<u32>>,
        row_drafts: &[TokenId],
    ) -> Result<Vec<Self>, ModelError> {
        let penalty = if cfg.has_presence_penalty() {
            cfg.presence_penalty
        } else {
            0.0
        };
        let max_seen_len = base_seen.map_or(0, HashSet::len) + row_drafts.len();
        if penalty == 0.0 || max_seen_len == 0 {
            let cutoff = 14.0 * cfg.temperature.max(1e-5);
            let pruned = backend.logits_tail_pruned(logits, cutoff, cfg.top_k)?;
            // Any token excluded by `max_v - 14 * T` has relative weight `< exp(-14) = 8.3e-7`
            // (far below bf16 quantization noise), so `r.len() < cfg.top_k` simply means fewer than
            // `top_k` tokens carry non-negligible probability mass; only overflow (`pruned.is_empty()`)
            // or an empty row falls back to full-vocab CPU transfer.
            let usable = pruned.len() == expected_rows && pruned.iter().all(|r| !r.is_empty());
            if usable {
                return Ok(pruned
                    .into_iter()
                    .map(|r| Self::from_candidates(r, cfg))
                    .collect());
            }
            let flat = logits.to_vec_f32()?;
            let vocab = flat.len() / expected_rows.max(1);
            return Ok((0..expected_rows)
                .map(|r| Self::from_logits(&flat[r * vocab..(r + 1) * vocab], cfg))
                .collect());
        }

        let eff_top_k = if cfg.is_greedy() { 1 } else { cfg.top_k };
        if penalty > 0.0 && eff_top_k > 0 {
            // Subtracting `penalty > 0` from seen tokens lowers `max_logit` by at most `penalty`,
            // so `v >= max_raw - (14*T + penalty)` retains every post-penalty candidate within
            // `14*T` of `max_penalized`, and `eff_top_k + max_seen_len` guarantees post-penalty top-K.
            // Skip GPU pruning when `eff_top_k == 0` or `padded > 4096`, because `logits_tail_pruned`
            // tightens its histogram threshold at 4096 when `gpu_top_k == 0`, which could drop
            // unseen tokens whose post-penalty logits beat penalized bin-0 tokens.
            let padded = eff_top_k.saturating_add(max_seen_len);
            if padded <= 4096 {
                let cutoff = if cfg.is_greedy() {
                    penalty + 1e-3
                } else {
                    14.0 * cfg.temperature.max(1e-5) + penalty
                };
                let pruned = backend.logits_tail_pruned(logits, cutoff, padded)?;
                let usable = pruned.len() == expected_rows && pruned.iter().all(|r| !r.is_empty());
                if usable {
                    return Ok(pruned
                        .into_iter()
                        .enumerate()
                        .map(|(r, mut row)| {
                            let extra = &row_drafts[..r.min(row_drafts.len())];
                            for (id, v) in &mut row {
                                if token_seen(*id, base_seen, extra) {
                                    *v -= penalty;
                                }
                            }
                            Self::from_candidates(row, cfg)
                        })
                        .collect());
                }
            }
        }

        let flat = logits.to_vec_f32()?;
        let vocab = flat.len() / expected_rows.max(1);
        Ok((0..expected_rows)
            .map(|r| {
                let extra = &row_drafts[..r.min(row_drafts.len())];
                Self::from_logits_penalized(
                    &flat[r * vocab..(r + 1) * vocab],
                    cfg,
                    penalty,
                    base_seen,
                    extra,
                )
            })
            .collect())
    }

    fn from_logits(logits: &[f32], cfg: MtpSampleConfig) -> Self {
        Self::from_logits_penalized(logits, cfg, 0.0, None, &[])
    }

    fn from_logits_penalized(
        logits: &[f32],
        cfg: MtpSampleConfig,
        penalty: f32,
        base_seen: Option<&HashSet<u32>>,
        extra_seen: &[TokenId],
    ) -> Self {
        if logits.is_empty() {
            return Self {
                entries: vec![(0, 1.0)],
            };
        }
        let kept: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| {
                let id = u32::try_from(i).unwrap_or(0);
                let adj = if penalty != 0.0 && token_seen(id, base_seen, extra_seen) {
                    v - penalty
                } else {
                    v
                };
                (id, adj)
            })
            .collect();
        Self::from_candidates(kept, cfg)
    }

    fn truncate_top_p(mut probs: Vec<(u32, f64)>, sum: f64, top_p: f64) -> Self {
        let mut cum = 0.0_f64;
        let mut keep = probs.len();
        for (i, (_, p)) in probs.iter_mut().enumerate() {
            *p /= sum;
            cum += *p;
            if cum >= top_p {
                keep = i + 1;
                break;
            }
        }
        probs.truncate(keep.max(1));
        let norm: f64 = probs.iter().map(|(_, p)| *p).sum();
        if norm > 0.0 {
            for (_, p) in &mut probs {
                *p /= norm;
            }
        }
        Self { entries: probs }
    }

    pub(super) fn prob(&self, id: u32) -> f64 {
        self.entries
            .iter()
            .find_map(|&(t, p)| (t == id).then_some(p))
            .unwrap_or(0.0)
    }

    pub(super) fn sample(&self, rng: &mut SplitMixRng) -> u32 {
        let draw = rng.next_unit();
        let mut acc = 0.0_f64;
        for &(id, p) in &self.entries {
            acc += p;
            if draw <= acc {
                return id;
            }
        }
        self.entries.first().map_or(0, |&(id, _)| id)
    }

    /// Samples from `normalize(max(0, target - draft))` for exact Leviathan rejection recovery.
    pub(super) fn sample_residual(&self, draft: &Self, rng: &mut SplitMixRng) -> u32 {
        let mut residuals: Vec<(u32, f64)> = Vec::with_capacity(self.entries.len());
        let mut total = 0.0_f64;
        for &(id, p_t) in &self.entries {
            let diff = (p_t - draft.prob(id)).max(0.0);
            if diff > 0.0 {
                total += diff;
                residuals.push((id, diff));
            }
        }
        if total <= 0.0 {
            return self.sample(rng);
        }
        let draw = rng.next_unit() * total;
        let mut acc = 0.0_f64;
        for &(id, w) in &residuals {
            acc += w;
            if draw <= acc {
                return id;
            }
        }
        residuals.first().map_or(0, |&(id, _)| id)
    }

    /// Samples from `normalize(p(v) * 1_{v != excluded_id})` with zero heap allocation for exact
    /// Leviathan rejection recovery against a deterministic point-mass draft (`q(excluded_id)=1`).
    pub(super) fn sample_excluding(&self, excluded_id: u32, rng: &mut SplitMixRng) -> u32 {
        let total: f64 = self
            .entries
            .iter()
            .filter_map(|&(id, p)| (id != excluded_id && p > 0.0).then_some(p))
            .sum();
        if total <= 0.0 {
            return self.sample(rng);
        }
        let draw = rng.next_unit() * total;
        let mut acc = 0.0_f64;
        let mut last_valid = excluded_id;
        for &(id, p) in &self.entries {
            if id == excluded_id || p <= 0.0 {
                continue;
            }
            last_valid = id;
            acc += p;
            if draw <= acc {
                return id;
            }
        }
        last_valid
    }
}

impl MtpDraftModel {
    /// Streams lossless stochastic speculative decoding (`k = 1`, exact Leviathan rejection sampling)
    /// token-by-token via `on_token`, recording exact tokens committed into `target_cache`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_sampled_streaming<F>(
        &self,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        target_cache: &mut Qwen4Cache,
        mtp_state: &mut HotMtpState,
        first_token: TokenId,
        first_hidden: Tensor,
        max_new_tokens: usize,
        cfg: MtpSampleConfig,
        committed_tokens: &mut Vec<TokenId>,
        mut on_token: F,
    ) -> Result<MtpDecodeStats, ModelError>
    where
        F: FnMut(TokenId) -> bool,
    {
        let width = to_i32(self.hc_count * self.hidden_size)?;
        mtp_state.reserve(
            backend,
            model,
            mtp_state.cache.offset + max_new_tokens.min(4_096) + 16,
        )?;
        let mut rng = SplitMixRng::from_seed(cfg.seed);
        let mut seen_tokens: Option<HashSet<u32>> = cfg
            .has_presence_penalty()
            .then(|| HashSet::from([first_token.0]));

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

        while produced < max_new_tokens {
            let remaining = max_new_tokens - produced;
            if remaining == 1 {
                let tv = Instant::now();
                let (logits, h_out, _) =
                    model.forward_verify_batch_logits(backend, &[cur_tok], target_cache)?;
                let dists = SparseDist::from_tensor_rows_penalized(
                    backend,
                    &logits,
                    1,
                    cfg,
                    seen_tokens.as_ref(),
                    &[],
                )?;
                let next_tok = TokenId(dists[0].sample(&mut rng));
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
                let _ = on_token(next_tok);
                break;
            }

            let td = Instant::now();
            let (draft_logits, _) = self.draft_step_logits(
                model,
                backend,
                &pending_h,
                &pending_toks,
                &mut mtp_state.cache,
                false,
            )?;
            let mut q_rows = SparseDist::from_tensor_rows_penalized(
                backend,
                &draft_logits,
                1,
                cfg,
                seen_tokens.as_ref(),
                &[],
            )?;
            let q_dist = q_rows.swap_remove(0);
            let draft_tok = TokenId(q_dist.sample(&mut rng));
            draft_secs += td.elapsed().as_secs_f64();

            let tv = Instant::now();
            let verify_toks = [cur_tok, draft_tok];
            let (target_logits, target_hiddens, verify_state) =
                model.forward_verify_batch_logits(backend, &verify_toks, target_cache)?;
            let p_rows = SparseDist::from_tensor_rows_penalized(
                backend,
                &target_logits,
                2,
                cfg,
                seen_tokens.as_ref(),
                &[draft_tok],
            )?;
            let (p0, p1) = (&p_rows[0], &p_rows[1]);
            verify_secs += tv.elapsed().as_secs_f64();

            let q_d = q_dist.prob(draft_tok.0).max(1e-12);
            let p_d = p0.prob(draft_tok.0);
            let accepted = p_d > 0.0 && (p_d >= q_d || rng.next_unit() * q_d < p_d);
            let bonus_or_fix = if accepted {
                TokenId(p1.sample(&mut rng))
            } else {
                TokenId(p0.sample_residual(&q_dist, &mut rng))
            };

            // Emit to `on_token` BEFORE committing so mid-block EOS/stop rolls back any post-EOS
            // draft token and keeps `HotSession` + `HotMtpState` aligned for Turn 2 `hot_live`.
            let mut keep_going = true;
            let mut emitted_draft = false;
            if accepted {
                produced += 1;
                if on_token(draft_tok) {
                    emitted_draft = true;
                } else {
                    keep_going = false;
                }
            }
            if keep_going {
                produced += 1;
                keep_going = on_token(bonus_or_fix);
            }

            let tc = Instant::now();
            let keep = if emitted_draft { 2usize } else { 1usize };
            model.commit_verify_state(backend, target_cache, verify_state, keep)?;
            committed_tokens.push(cur_tok);
            if emitted_draft {
                committed_tokens.push(draft_tok);
            }
            if let Some(seen) = seen_tokens.as_mut() {
                if emitted_draft {
                    seen.insert(draft_tok.0);
                }
                if keep_going {
                    seen.insert(bonus_or_fix.0);
                }
            }

            verify_steps += 1;
            proposed_drafts += 1;
            if accepted {
                accepted_drafts += 1;
            }
            if verify_steps.is_multiple_of(64) {
                target_cache.materialize_quest(backend)?;
                mtp_state.materialize_quest(backend)?;
            }

            if !keep_going || produced >= max_new_tokens {
                let acc = if emitted_draft { &[draft_tok][..] } else { &[] };
                mtp_state.finalize_after_verify(self, model, backend, &target_hiddens, acc)?;
                commit_secs += tc.elapsed().as_secs_f64();
                break;
            }
            commit_secs += tc.elapsed().as_secs_f64();

            pending_h = backend.slice(&target_hiddens, &[0, 0, 0], &[1, to_i32(keep)?, width])?;
            pending_toks.clear();
            if emitted_draft {
                pending_toks.push(draft_tok);
            }
            pending_toks.push(bonus_or_fix);
            cur_tok = bonus_or_fix;
        }

        backend.synchronize()?;
        Ok(build_mtp_stats(
            1,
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

fn token_seen(id: u32, base_seen: Option<&HashSet<u32>>, extra_seen: &[TokenId]) -> bool {
    base_seen.is_some_and(|s| s.contains(&id)) || extra_seen.iter().any(|t| t.0 == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn leviathan_rejection_sampling_preserves_exact_target_distribution() {
        let cfg = MtpSampleConfig {
            temperature: 0.7,
            top_p: 1.0,
            top_k: 0,
            seed: Some(12345),
            presence_penalty: 0.0,
        };
        let target_logits = [2.2_f32, 1.5, 0.4, -0.3, 1.1];
        let draft_logits = [1.4_f32, 2.3, 0.9, 0.2, 0.1];
        let p = SparseDist::from_logits(&target_logits, cfg);
        let q = SparseDist::from_logits(&draft_logits, cfg);

        let mut rng = SplitMixRng::from_seed(cfg.seed);
        let mut counts = [0u64; 5];
        let draws = 200_000u64;
        for _ in 0..draws {
            let d = q.sample(&mut rng);
            let out = if rng.next_unit() * q.prob(d).max(1e-12) <= p.prob(d) {
                d
            } else {
                p.sample_residual(&q, &mut rng)
            };
            counts[usize::try_from(out).unwrap_or(0)] += 1;
        }
        let mut tvd = 0.0_f64;
        for (i, &c) in counts.iter().enumerate() {
            let emp = (c as f64) / (draws as f64);
            tvd += (emp - p.prob(u32::try_from(i).unwrap_or(0))).abs();
        }
        tvd *= 0.5;
        assert!(
            tvd < 0.005,
            "stochastic MTP marginal diverged from exact target: TVD={tvd:.5}"
        );
    }

    #[test]
    fn presence_penalty_subtracts_once_for_base_and_speculative_prefix_tokens() {
        let cfg = MtpSampleConfig {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            seed: Some(7),
            presence_penalty: 1.5,
        };
        let logits = [3.0_f32, 2.5, 2.0];
        let seen = HashSet::from([0u32]);
        // Row 0 sees {0}: penalized logits = [1.5, 2.5, 2.0] -> token 1 is strictly highest.
        let r0 = SparseDist::from_logits_penalized(&logits, cfg, 1.5, Some(&seen), &[]);
        assert!(r0.prob(1) > r0.prob(2) && r0.prob(2) > r0.prob(0));
        // Row 1 also sees draft token 1 (extra_seen = [1]): penalized logits = [1.5, 1.0, 2.0] -> token 2 wins.
        let r1 = SparseDist::from_logits_penalized(&logits, cfg, 1.5, Some(&seen), &[TokenId(1)]);
        assert!(r1.prob(2) > r1.prob(0) && r1.prob(0) > r1.prob(1));
        // Duplicate token in both base_seen and extra_seen is penalized only ONCE (presence, not frequency).
        let dup = SparseDist::from_logits_penalized(&logits, cfg, 1.5, Some(&seen), &[TokenId(0)]);
        assert!((dup.prob(0) - r0.prob(0)).abs() < 1e-12);
    }

    #[test]
    fn greedy_presence_penalty_produces_exact_point_mass_penalized_argmax() {
        let cfg = MtpSampleConfig {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: Some(1),
            presence_penalty: 1.5,
        };
        assert!(cfg.is_greedy());
        let logits = [3.0_f32, 2.5, 2.5];
        let seen = HashSet::from([0u32]);
        // After subtracting 1.5 from token 0 -> [1.5, 2.5, 2.5]; lowest-id tie-break picks token 1!
        let r0 = SparseDist::from_logits_penalized(&logits, cfg, 1.5, Some(&seen), &[]);
        assert!((r0.prob(1) - 1.0).abs() < 1e-12);
        assert_eq!(r0.prob(0), 0.0);
        assert_eq!(r0.prob(2), 0.0);
        // After speculative draft token 1 is seen -> [1.5, 1.0, 2.5]; token 2 wins deterministically!
        let r1 = SparseDist::from_logits_penalized(&logits, cfg, 1.5, Some(&seen), &[TokenId(1)]);
        assert!((r1.prob(2) - 1.0).abs() < 1e-12);
    }
}
