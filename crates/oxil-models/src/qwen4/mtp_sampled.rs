//! Exact lossless stochastic speculative decoding (`Lightning MTP k = 1`, Leviathan et al. 2023)
//! preserving the exact target `temperature / top_k / top_p` marginal distribution.

use std::collections::HashSet;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::dflash_config::DFlashTapMode;
use crate::qwen4::direct_scratch::DecodeScratchGuard;
use crate::qwen4::direct_spec_ops::{VerifyBackendState, sync_direct_qwen4};
use crate::qwen4::hot_mtp::HotMtpState;
use crate::qwen4::mtp::{MtpDraftModel, to_i32};
use crate::qwen4::mtp_decode::{MtpDecodeStats, SpecDecodeOutcome, build_mtp_stats};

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

    pub(super) const fn state(&self) -> u64 {
        self.0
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
#[derive(Debug, Clone)]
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

    /// Builds an exact `f64`-normalized [`SparseDist`] from `(ids, weights)`, dropping non-positive
    /// or non-finite weights and summing duplicate token IDs so `prob()` and `sample()` match 1:1.
    pub(super) fn from_f64_pairs(ids: &[u32], weights: &[f64]) -> Option<Self> {
        let mut entries: Vec<(u32, f64)> = Vec::with_capacity(ids.len().min(weights.len()));
        let mut total = 0.0_f64;
        for (&id, &w) in ids.iter().zip(weights.iter()) {
            if !w.is_finite() || w <= 0.0 {
                continue;
            }
            total += w;
            if let Some(existing) = entries.iter_mut().find(|(eid, _)| *eid == id) {
                existing.1 += w;
            } else {
                entries.push((id, w));
            }
        }
        if !total.is_finite() || total <= 1e-15 || entries.is_empty() {
            return None;
        }
        for (_, p) in &mut entries {
            *p /= total;
        }
        Some(Self { entries })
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

    /// Arbitrary-tree variant of [`Self::from_tensor_rows_penalized`] where row `u`'s
    /// `presence_penalty` depends ONLY on `base_seen` plus `u`'s own tree ancestors (`v != 0` on
    /// path `0 -> ... -> u`), never leaking tokens across unrelated sibling branches.
    pub(super) fn from_tensor_rows_tree_penalized(
        backend: &MlxBackend,
        logits: &Tensor,
        tokens: &[TokenId],
        parents: &[i8],
        cfg: MtpSampleConfig,
        base_seen: Option<&HashSet<u32>>,
    ) -> Result<Vec<Self>, ModelError> {
        let n = tokens.len();
        let penalty = if cfg.has_presence_penalty() {
            cfg.presence_penalty
        } else {
            0.0
        };
        if penalty == 0.0 || (base_seen.map_or(0, HashSet::len) == 0 && n <= 1) {
            return Self::from_tensor_rows_penalized(backend, logits, n, cfg, None, &[]);
        }
        let mut row_ancestors: Vec<Vec<TokenId>> = Vec::with_capacity(n);
        let mut max_depth = 0usize;
        for u in 0..n {
            let mut anc = Vec::new();
            let mut cur = u;
            while cur > 0 {
                anc.push(tokens[cur]);
                let p = parents.get(cur).copied().unwrap_or(0);
                let Ok(pu) = usize::try_from(p) else {
                    break;
                };
                if pu >= cur {
                    break;
                }
                cur = pu;
            }
            max_depth = max_depth.max(anc.len());
            row_ancestors.push(anc);
        }
        let max_seen_len = base_seen.map_or(0, HashSet::len) + max_depth;
        let eff_top_k = if cfg.is_greedy() { 1 } else { cfg.top_k };
        if penalty > 0.0 && eff_top_k > 0 {
            let padded = eff_top_k.saturating_add(max_seen_len);
            if padded <= 4096 {
                let cutoff = if cfg.is_greedy() {
                    penalty + 1e-3
                } else {
                    14.0 * cfg.temperature.max(1e-5) + penalty
                };
                let pruned = backend.logits_tail_pruned(logits, cutoff, padded)?;
                if pruned.len() == n && pruned.iter().all(|r| !r.is_empty()) {
                    return Ok(pruned
                        .into_iter()
                        .zip(row_ancestors.iter())
                        .map(|(mut row, extra)| {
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
        let vocab = flat.len() / n.max(1);
        Ok((0..n)
            .map(|r| {
                Self::from_logits_penalized(
                    &flat[r * vocab..(r + 1) * vocab],
                    cfg,
                    penalty,
                    base_seen,
                    &row_ancestors[r],
                )
            })
            .collect())
    }

    pub(super) fn from_logits(logits: &[f32], cfg: MtpSampleConfig) -> Self {
        Self::from_logits_penalized(logits, cfg, 0.0, None, &[])
    }

    pub(super) fn from_logits_penalized(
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

    /// Returns the normalized residual distribution `normalize(max(0, self - draft))`, or `None`
    /// when `self` has zero residual mass outside `draft` (exact multi-draft Leviathan update).
    pub(super) fn residual_against(&self, draft: &Self) -> Option<Self> {
        let mut entries = Vec::with_capacity(self.entries.len());
        let mut total = 0.0_f64;
        for &(id, p_t) in &self.entries {
            let diff = (p_t - draft.prob(id)).max(0.0);
            if diff > 0.0 {
                total += diff;
                entries.push((id, diff));
            }
        }
        if total <= 1e-15 {
            return None;
        }
        for (_, w) in &mut entries {
            *w /= total;
        }
        Some(Self { entries })
    }

    /// Returns `normalize(p(v) * 1_{v != excluded_id})`, or `None` when `excluded_id` carries all
    /// probability mass (exact multi-draft update after rejecting a deterministic point-mass draft).
    pub(super) fn excluding_token(&self, excluded_id: u32) -> Option<Self> {
        let mut entries = Vec::with_capacity(self.entries.len());
        let mut total = 0.0_f64;
        for &(id, p) in &self.entries {
            if id != excluded_id && p > 0.0 {
                total += p;
                entries.push((id, p));
            }
        }
        if total <= 1e-15 {
            return None;
        }
        for (_, w) in &mut entries {
            *w /= total;
        }
        Some(Self { entries })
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
    #[allow(clippy::too_many_arguments)]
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
        on_token: F,
    ) -> Result<MtpDecodeStats, ModelError>
    where
        F: FnMut(TokenId) -> bool,
    {
        Ok(self
            .decode_sampled_streaming_yieldable(
                model,
                backend,
                target_cache,
                mtp_state,
                first_token,
                first_hidden,
                max_new_tokens,
                cfg,
                committed_tokens,
                on_token,
                || false,
            )?
            .stats)
    }

    /// Yieldable variant of [`Self::decode_sampled_streaming`] that checks `should_yield()` after
    /// committing each verified step so `B == 1` can promote cleanly into continuous batching.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_sampled_streaming_yieldable<F, Y>(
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
        mut should_yield: Y,
    ) -> Result<SpecDecodeOutcome, ModelError>
    where
        F: FnMut(TokenId) -> bool,
        Y: FnMut() -> bool,
    {
        let width = to_i32(self.hc_count * self.hidden_size)?;
        mtp_state.ensure_synced(self, model, backend)?;
        mtp_state.reserve(
            backend,
            model,
            mtp_state.cache.offset + max_new_tokens.min(4_096) + 16,
        )?;
        let mut rng = SplitMixRng::from_seed(cfg.seed);
        let mut seen_tokens: Option<HashSet<u32>> = cfg
            .has_presence_penalty()
            .then(|| HashSet::from([first_token.0]));

        let mut scratch = DecodeScratchGuard::new();
        let mut cur_tok = first_token;
        let mut pending_h = first_hidden;
        let mut pending_toks = vec![first_token];
        let (mut verify_steps, mut proposed_drafts, mut accepted_drafts, mut produced) =
            (0usize, 0usize, 0usize, 0usize);
        let (mut draft_secs, mut verify_secs, mut commit_secs) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut yielded = false;
        let t_start = Instant::now();

        while produced < max_new_tokens {
            let remaining = max_new_tokens - produced;
            if remaining == 1 {
                let tv = Instant::now();
                sync_direct_qwen4()?;
                scratch.invalidate_qwen4();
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
                cur_tok = next_tok;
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
            let (target_logits, target_hiddens, v_state) = if let Some(dir) = model
                .try_forward_verify_direct_cached(
                    backend,
                    &verify_toks,
                    &[-1, 0],
                    target_cache,
                    &[],
                    DFlashTapMode::PostNextHcMix,
                    true,
                    true,
                    Some(&mut scratch.qwen4_caches),
                )? {
                let logits = dir
                    .logits
                    .ok_or_else(|| ModelError::InvalidShape("missing direct MTP logits".into()))?;
                let h = dir.target_hiddens.ok_or_else(|| {
                    ModelError::InvalidShape("missing direct MTP target_hiddens".into())
                })?;
                (logits, h, VerifyBackendState::Direct(Box::new(dir.state)))
            } else {
                sync_direct_qwen4()?;
                scratch.invalidate_qwen4();
                let (logits, h, state) =
                    model.forward_verify_batch_logits(backend, &verify_toks, target_cache)?;
                (
                    logits,
                    h,
                    VerifyBackendState::Mlx {
                        state,
                        taps: None,
                        used_tree: false,
                    },
                )
            };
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
            match v_state {
                VerifyBackendState::Direct(d_state) => {
                    let ci: &[usize] = if keep == 2 { &[0, 1] } else { &[0] };
                    let _ = model.commit_verify_direct(
                        backend,
                        target_cache,
                        &d_state,
                        ci,
                        0,
                        false,
                    )?;
                }
                VerifyBackendState::Mlx { state, .. } => {
                    model.commit_verify_state(backend, target_cache, state, keep)?;
                }
            }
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
                if target_cache.has_quest_bounds() {
                    sync_direct_qwen4()?;
                    scratch.invalidate_all();
                    target_cache.materialize_quest(backend)?;
                }
                mtp_state.materialize_quest(backend)?;
            }

            cur_tok = bonus_or_fix;
            if !keep_going || produced >= max_new_tokens {
                let acc = if emitted_draft { &[draft_tok][..] } else { &[] };
                mtp_state.finalize_after_verify(self, model, backend, &target_hiddens, acc)?;
                commit_secs += tc.elapsed().as_secs_f64();
                break;
            }
            if should_yield() {
                sync_direct_qwen4()?;
                yielded = true;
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
        }
        let loop_secs = t_start.elapsed().as_secs_f64();
        drop(scratch);
        sync_direct_qwen4()?;
        backend.synchronize()?;
        Ok(SpecDecodeOutcome {
            stats: build_mtp_stats(
                1,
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
            prng_state: Some(rng.state()),
        })
    }
}

fn token_seen(id: u32, base_seen: Option<&HashSet<u32>>, extra_seen: &[TokenId]) -> bool {
    base_seen.is_some_and(|s| s.contains(&id)) || extra_seen.iter().any(|t| t.0 == id)
}
