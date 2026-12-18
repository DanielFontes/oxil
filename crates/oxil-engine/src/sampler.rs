//! Token sampling (`greedy`, `top_k`, `top_p`, `temperature`), incremental `<think>` splitting,
//! and streaming stop-sequence hold-back filtering.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::{MlxBackend, Tensor, TokenId};
use oxil_models::ReasoningEffort;

use crate::EngineError;

/// Sampling and stopping configuration for one generation request.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    /// Sampling temperature (`<= 0.0` selects lossless greedy decoding and enables `Lightning MTP`).
    pub temperature: f32,
    /// Nucleus probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Top-K truncation limit (`0` disables top-K truncation).
    pub top_k: usize,
    /// Optional deterministic PRNG seed.
    pub seed: Option<u64>,
    /// OpenAI-style presence penalty subtracted once from logits of tokens already generated (`0.0` disables).
    pub presence_penalty: f32,
    /// Literal stop strings that terminate generation without emitting the matched string.
    pub stop_sequences: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.95,
            top_k: 20,
            seed: None,
            presence_penalty: 0.0,
            stop_sequences: Vec::new(),
        }
    }
}

impl SamplingParams {
    /// Returns `true` when sampling is strictly greedy (`temperature <= 0.0`).
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Returns `true` when a non-zero finite `presence_penalty` is active.
    #[must_use]
    pub const fn has_presence_penalty(&self) -> bool {
        self.presence_penalty.is_finite() && self.presence_penalty != 0.0
    }
}

/// Per-row GPU sampling strategy chosen for one stream in a heterogeneous continuous batch.
#[derive(Debug, Clone, Copy)]
pub(crate) enum BatchPrunePlan {
    /// Fast greedy (`temp <= 0`, no `presence_penalty`): read GPU `argmax_tokens[b]` directly.
    UseGpuArgmax,
    /// Run per-row GPU tail pruner with `(cutoff, top_k)` and sample on CPU from pruned candidates.
    GpuPrune { cutoff: f32, top_k: usize },
    /// Skip GPU pruner (`cutoff = -1.0`) and fall back directly to Tier 2 full-row CPU slice.
    FullRowFallback,
}

/// Stateful `SplitMix64` sampler supporting GPU argmax fast path, presence penalty, and CPU top-k/top-p nucleus sampling.
pub struct TokenSampler {
    params: SamplingParams,
    rng_state: u64,
    seen_tokens: HashSet<u32>,
}

impl TokenSampler {
    /// Initializes a sampler from `params`, seeding from system time when `seed` is `None`.
    #[must_use]
    pub fn new(params: SamplingParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0x9E37_79B9_7F4A_7C15, |d| d.as_nanos());
            #[allow(clippy::cast_possible_truncation)]
            let low = nanos as u64;
            low ^ 0xA076_1D64_78BD_642F
        });
        Self {
            params,
            rng_state: seed,
            seen_tokens: HashSet::new(),
        }
    }

    fn record_emitted(&mut self, tok: TokenId) -> TokenId {
        if self.params.has_presence_penalty() {
            self.seen_tokens.insert(tok.0);
        }
        tok
    }

    fn active_penalty(&self) -> f32 {
        if self.params.has_presence_penalty() && !self.seen_tokens.is_empty() {
            self.params.presence_penalty
        } else {
            0.0
        }
    }

    /// Returns the sampler's immutable sampling parameters.
    #[must_use]
    pub(crate) const fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// Returns the active presence penalty (`0.0` when disabled or no tokens emitted yet).
    #[must_use]
    pub(crate) fn current_penalty(&self) -> f32 {
        self.active_penalty()
    }

    /// Returns `raw_logit` adjusted by `penalty` if `id` was already generated.
    #[must_use]
    pub(crate) fn adjusted_logit(&self, id: u32, raw_logit: f32, penalty: f32) -> f32 {
        if penalty != 0.0 && self.seen_tokens.contains(&id) {
            raw_logit - penalty
        } else {
            raw_logit
        }
    }

    /// Records a token emitted externally (e.g. during speculative Phase A `<think>`).
    pub(crate) fn record_external_token(&mut self, tok: TokenId) {
        let _ = self.record_emitted(tok);
    }

    /// Reverses a speculative `seen_tokens` insertion when a sampled premature EOS is suppressed.
    pub(crate) fn unrecord_token(&mut self, tok: TokenId) {
        self.seen_tokens.remove(&tok.0);
    }

    /// Returns the internal `SplitMix64` PRNG state for lossless promotion/demotion handoff.
    #[must_use]
    pub(crate) const fn rng_state(&self) -> u64 {
        self.rng_state
    }

    /// Restores the internal `SplitMix64` PRNG state after yielding from `B == 1` speculative decode.
    pub(crate) const fn set_rng_state(&mut self, state: u64) {
        self.rng_state = state;
    }

    /// Returns `true` when pure GPU argmax is exact (`temperature <= 0` and `presence_penalty == 0`).
    #[must_use]
    pub(crate) fn is_fast_greedy(&self) -> bool {
        self.params.is_greedy() && !self.params.has_presence_penalty()
    }

    /// Chooses the zero-copy batch sampling plan for this stream's row in `[B, V]` logits.
    #[must_use]
    pub(crate) fn batch_prune_plan(&self) -> BatchPrunePlan {
        if self.is_fast_greedy() {
            return BatchPrunePlan::UseGpuArgmax;
        }
        let penalty = self.active_penalty();
        if self.params.is_greedy() {
            if penalty == 0.0 {
                return BatchPrunePlan::UseGpuArgmax;
            }
            if penalty > 0.0 {
                let padded = 1usize.saturating_add(self.seen_tokens.len());
                if padded <= 4096 {
                    return BatchPrunePlan::GpuPrune {
                        cutoff: penalty + 1e-3,
                        top_k: padded,
                    };
                }
            }
            return BatchPrunePlan::FullRowFallback;
        }
        let gpu_top_k = if penalty == 0.0 {
            Some(self.params.top_k)
        } else if penalty > 0.0 && self.params.top_k > 0 {
            let padded = self.params.top_k.saturating_add(self.seen_tokens.len());
            (padded <= 4096).then_some(padded)
        } else {
            None
        };
        match gpu_top_k {
            Some(top_k) => BatchPrunePlan::GpuPrune {
                cutoff: 14.0 * self.params.temperature.max(1e-5) + penalty,
                top_k,
            },
            None => BatchPrunePlan::FullRowFallback,
        }
    }

    /// Samples one token from GPU-pruned `(token_id, logit)` pairs, returning `None` if empty.
    /// Allows callers (e.g. grammar Phase A preview) to defer `seen_tokens` insertion until
    /// the sampled token is accepted.
    pub(crate) fn sample_from_pruned_row_opt_record(
        &mut self,
        row: Vec<(u32, f32)>,
        record: bool,
    ) -> Option<TokenId> {
        if row.is_empty() {
            return None;
        }
        let penalty = self.active_penalty();
        let tok = if self.params.is_greedy() {
            self.argmax_penalized_candidates(&row, penalty)?
        } else {
            self.sample_from_candidates(row, penalty)
        };
        Some(if record {
            self.record_emitted(tok)
        } else {
            tok
        })
    }

    /// Samples one token from a pre-filtered non-empty set of grammar-valid `(token_id, logit)` pairs,
    /// applying exact `presence_penalty`, greedy tie-breaking, `temperature`, `top_k`, and `top_p`.
    pub(crate) fn sample_from_valid_candidates(&mut self, valid: Vec<(u32, f32)>) -> TokenId {
        let penalty = self.active_penalty();
        let tok = if self.params.is_greedy() {
            self.argmax_penalized_candidates(&valid, penalty)
                .unwrap_or(TokenId(0))
        } else {
            self.sample_from_candidates(valid, penalty)
        };
        self.record_emitted(tok)
    }

    /// Selects the next [`TokenId`] from `[1, 1, vocab_size]` `logits`.
    pub fn sample_logits(
        &mut self,
        backend: &MlxBackend,
        logits: &Tensor,
    ) -> Result<TokenId, EngineError> {
        let penalty = self.active_penalty();
        if self.params.is_greedy() {
            if penalty == 0.0 {
                let id = u32::try_from(backend.argmax_last_token(logits)?).map_err(|_| {
                    EngineError::Model(oxil_models::ModelError::InvalidShape(
                        "negative argmax token id".into(),
                    ))
                })?;
                return Ok(self.record_emitted(TokenId(id)));
            }
            if penalty > 0.0 {
                let padded = 1usize.saturating_add(self.seen_tokens.len());
                if padded <= 4096 {
                    let mut pruned = backend.logits_tail_pruned(logits, penalty + 1e-3, padded)?;
                    if let Some(row) = pruned.pop()
                        && let Some(tok) = self.argmax_penalized_candidates(&row, penalty)
                    {
                        return Ok(self.record_emitted(tok));
                    }
                }
            }
            let values = logits.to_vec_f32()?;
            return Ok(self.sample_from_slice(&values));
        }

        let gpu_fast_ok = if penalty == 0.0 {
            Some(self.params.top_k)
        } else if penalty > 0.0 && self.params.top_k > 0 {
            let padded = self.params.top_k.saturating_add(self.seen_tokens.len());
            (padded <= 4096).then_some(padded)
        } else {
            None
        };
        if let Some(gpu_top_k) = gpu_fast_ok {
            let cutoff = 14.0 * self.params.temperature.max(1e-5) + penalty;
            let mut pruned = backend.logits_tail_pruned(logits, cutoff, gpu_top_k)?;
            if let Some(row) = pruned.pop()
                && !row.is_empty()
            {
                let tok = self.sample_from_candidates(row, penalty);
                return Ok(self.record_emitted(tok));
            }
        }
        let values = logits.to_vec_f32()?;
        Ok(self.sample_from_slice(&values))
    }

    fn argmax_penalized_candidates(&self, raw: &[(u32, f32)], penalty: f32) -> Option<TokenId> {
        let mut best: Option<(u32, f32)> = None;
        for &(id, v) in raw {
            if !v.is_finite() {
                continue;
            }
            let adj = if self.seen_tokens.contains(&id) {
                v - penalty
            } else {
                v
            };
            match best {
                None => best = Some((id, adj)),
                Some((best_id, best_val)) => match adj.total_cmp(&best_val) {
                    Ordering::Greater => best = Some((id, adj)),
                    Ordering::Equal if id < best_id => best = Some((id, adj)),
                    Ordering::Equal | Ordering::Less => {}
                },
            }
        }
        best.map(|(id, _)| TokenId(id))
    }

    fn sample_from_candidates(&mut self, raw: Vec<(u32, f32)>, penalty: f32) -> TokenId {
        let inv_temp = 1.0 / self.params.temperature.max(1e-5);
        let candidates: Vec<(usize, f32)> = raw
            .into_iter()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, v)| {
                let adj = if penalty != 0.0 && self.seen_tokens.contains(&i) {
                    v - penalty
                } else {
                    v
                };
                (i as usize, adj * inv_temp)
            })
            .collect();
        self.sample_scaled_candidates(candidates)
    }

    /// Samples one token ID from a flat logit slice using temperature, presence penalty, top-k, and top-p.
    #[must_use]
    pub fn sample_from_slice(&mut self, logits: &[f32]) -> TokenId {
        self.sample_from_slice_opt_record(logits, true)
    }

    /// Samples one token from `logits` while masking out all EOS token IDs (`eos_ids`), used only
    /// for one-shot recovery when a tool-enabled turn attempts a premature empty EOS.
    pub(crate) fn sample_logits_excluding_eos(
        &mut self,
        logits: &Tensor,
        tokenizer: &oxil_models::Qwen4Tokenizer,
    ) -> Result<TokenId, EngineError> {
        let mut values = logits.to_vec_f32()?;
        for &eos in tokenizer.eos_ids() {
            if let Some(slot) = values.get_mut(eos.0 as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
        Ok(self.sample_from_slice(&values))
    }

    /// Variant of [`Self::sample_from_slice`] allowing callers to defer `seen_tokens` insertion.
    #[must_use]
    pub(crate) fn sample_from_slice_opt_record(&mut self, logits: &[f32], record: bool) -> TokenId {
        if logits.is_empty() {
            return TokenId(0);
        }
        let penalty = self.active_penalty();
        if self.params.is_greedy() {
            let tok = if penalty == 0.0 {
                argmax_slice(logits)
            } else {
                argmax_slice_penalized(logits, penalty, &self.seen_tokens)
            };
            return if record {
                self.record_emitted(tok)
            } else {
                tok
            };
        }
        let inv_temp = 1.0 / self.params.temperature.max(1e-5);
        let candidates: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| {
                let id = u32::try_from(i).unwrap_or(0);
                let adj = if penalty != 0.0 && self.seen_tokens.contains(&id) {
                    v - penalty
                } else {
                    v
                };
                (i, adj * inv_temp)
            })
            .collect();
        let tok = self.sample_scaled_candidates(candidates);
        if record {
            self.record_emitted(tok)
        } else {
            tok
        }
    }

    fn sample_scaled_candidates(&mut self, mut candidates: Vec<(usize, f32)>) -> TokenId {
        if candidates.is_empty() {
            return TokenId(0);
        }

        let k = if self.params.top_k > 0 && self.params.top_k < candidates.len() {
            self.params.top_k
        } else {
            candidates.len()
        };
        if k < candidates.len() {
            candidates.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            candidates.truncate(k);
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

        let max_v = candidates[0].1;
        let mut sum_exp = 0.0_f64;
        let mut probs: Vec<(usize, f64)> = Vec::with_capacity(candidates.len());
        for &(idx, v) in &candidates {
            let p = f64::from((v - max_v).exp());
            sum_exp += p;
            probs.push((idx, p));
        }
        if sum_exp <= 0.0 {
            return TokenId(u32::try_from(candidates[0].0).unwrap_or(0));
        }

        let top_p = f64::from(self.params.top_p.clamp(1e-4, 1.0));
        let mut cum = 0.0_f64;
        let mut keep_n = probs.len();
        for (i, (_, p)) in probs.iter_mut().enumerate() {
            *p /= sum_exp;
            cum += *p;
            if cum >= top_p {
                keep_n = i + 1;
                break;
            }
        }
        probs.truncate(keep_n.max(1));
        let norm: f64 = probs.iter().map(|(_, p)| *p).sum();
        let draw = self.next_unit_f64() * norm;
        let mut acc = 0.0_f64;
        for &(idx, p) in &probs {
            acc += p;
            if draw <= acc {
                return TokenId(u32::try_from(idx).unwrap_or(0));
            }
        }
        TokenId(u32::try_from(probs[0].0).unwrap_or(0))
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_unit_f64(&mut self) -> f64 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // 53-bit uniform mantissa in [0, 1).
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn argmax_slice(logits: &[f32]) -> TokenId {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    TokenId(u32::try_from(best_idx).unwrap_or(0))
}

fn argmax_slice_penalized(logits: &[f32], penalty: f32, seen: &HashSet<u32>) -> TokenId {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        let id = u32::try_from(i).unwrap_or(0);
        let adj = if seen.contains(&id) { v - penalty } else { v };
        if adj > best_val {
            best_val = adj;
            best_idx = i;
        }
    }
    TokenId(u32::try_from(best_idx).unwrap_or(0))
}

/// Incremental `<think>...</think>` splitter separating reasoning tokens from final content.
#[derive(Debug)]
pub struct ThinkStreamSplitter {
    in_think: bool,
    pending: String,
}

impl ThinkStreamSplitter {
    /// Creates a splitter matching the `Qwen4` generation prefix (`<think>` open unless `Off`).
    #[must_use]
    pub fn for_effort(effort: ReasoningEffort) -> Self {
        Self {
            in_think: effort != ReasoningEffort::Off,
            pending: String::new(),
        }
    }

    /// Returns `true` while still inside the `<think>...</think>` reasoning block.
    #[must_use]
    pub(crate) const fn is_in_think(&self) -> bool {
        self.in_think
    }

    /// Consumes a streamed text chunk and returns `(reasoning_delta, content_delta)`.
    pub fn push(&mut self, chunk: &str) -> (String, String) {
        if !self.in_think {
            return (String::new(), chunk.to_owned());
        }
        self.pending.push_str(chunk);
        if let Some(pos) = self.pending.find("</think>") {
            let reasoning = self.pending[..pos].to_owned();
            let rest = self.pending[pos + "</think>".len()..].to_owned();
            self.pending.clear();
            self.in_think = false;
            return (reasoning, rest);
        }
        // Hold back any suffix that could be the prefix of `</think>` (at most 7 bytes).
        let hold = partial_tag_suffix_len(&self.pending, "</think>");
        let emit_len = self.pending.len() - hold;
        if emit_len == 0 {
            return (String::new(), String::new());
        }
        let reasoning = self.pending[..emit_len].to_owned();
        self.pending.drain(..emit_len);
        (reasoning, String::new())
    }

    /// Flushes any buffered tail bytes at end-of-stream.
    pub fn finish(&mut self) -> (String, String) {
        if self.pending.is_empty() {
            return (String::new(), String::new());
        }
        let tail = std::mem::take(&mut self.pending);
        if self.in_think {
            (tail, String::new())
        } else {
            (String::new(), tail)
        }
    }
}

/// Hold-back filter ensuring literal stop sequences are never emitted to streaming clients.
#[derive(Debug)]
pub struct StopSequenceFilter {
    stops: Vec<String>,
    max_hold: usize,
    pending: String,
}

impl StopSequenceFilter {
    /// Creates a stop-sequence filter from non-empty stop strings.
    #[must_use]
    pub fn new(stop_sequences: &[String]) -> Self {
        let stops: Vec<String> = stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let max_hold = stops
            .iter()
            .map(String::len)
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        Self {
            stops,
            max_hold,
            pending: String::new(),
        }
    }

    /// Appends `chunk` and returns `(safe_to_emit, matched_stop_sequence)`.
    pub fn push(&mut self, chunk: &str) -> (String, Option<String>) {
        if self.stops.is_empty() {
            return (chunk.to_owned(), None);
        }
        self.pending.push_str(chunk);
        let mut earliest: Option<(usize, &str)> = None;
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s.as_str())
                && earliest.is_none_or(|(best_pos, _)| pos < best_pos)
            {
                earliest = Some((pos, s.as_str()));
            }
        }
        if let Some((pos, matched)) = earliest {
            let emit = self.pending[..pos].to_owned();
            let stop_owned = matched.to_owned();
            self.pending.clear();
            return (emit, Some(stop_owned));
        }
        if self.pending.len() <= self.max_hold {
            return (String::new(), None);
        }
        let mut cut = self.pending.len() - self.max_hold;
        while cut > 0 && !self.pending.is_char_boundary(cut) {
            cut -= 1;
        }
        let emit = self.pending[..cut].to_owned();
        self.pending.drain(..cut);
        (emit, None)
    }

    /// Returns `true` when held-back stop-sequence bytes contain non-whitespace visible content.
    #[must_use]
    pub(crate) fn has_non_ws_pending(&self) -> bool {
        self.pending.chars().any(|c| !c.is_whitespace())
    }

    /// Flushes remaining buffered text when generation ends without matching a stop sequence.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

fn partial_tag_suffix_len(text: &str, tag: &str) -> usize {
    let max_k = (tag.len() - 1).min(text.len());
    for k in (1..=max_k).rev() {
        if text.ends_with(&tag[..k]) {
            return k;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_respects_greedy_and_seeded_nucleus_sampling() {
        let logits = [0.1_f32, 3.5, 0.2, 3.4, -10.0];
        let mut greedy = TokenSampler::new(SamplingParams::default());
        assert_eq!(greedy.sample_from_slice(&logits), TokenId(1));

        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 2,
            seed: Some(42),
            presence_penalty: 0.0,
            stop_sequences: Vec::new(),
        };
        let mut s1 = TokenSampler::new(params.clone());
        let mut s2 = TokenSampler::new(params);
        for _ in 0..16 {
            let a = s1.sample_from_slice(&logits);
            let b = s2.sample_from_slice(&logits);
            assert_eq!(a, b);
            assert!(a == TokenId(1) || a == TokenId(3));
        }
    }

    #[test]
    fn presence_penalty_penalizes_each_generated_token_once() {
        let logits = [0.0_f32, 4.0, 3.0, 2.0];
        let mut greedy = TokenSampler::new(SamplingParams {
            temperature: 0.0,
            presence_penalty: 1.5,
            ..SamplingParams::default()
        });
        // Step 0: nothing seen -> token 1 (4.0) wins.
        assert_eq!(greedy.sample_from_slice(&logits), TokenId(1));
        // Step 1: {1} seen -> [0.0, 2.5, 3.0, 2.0] -> token 2 (3.0) wins.
        assert_eq!(greedy.sample_from_slice(&logits), TokenId(2));
        // Step 2: {1, 2} seen -> [0.0, 2.5, 1.5, 2.0] -> token 1 (2.5) wins again (penalized once, not twice).
        assert_eq!(greedy.sample_from_slice(&logits), TokenId(1));
        // Step 3: still {1, 2} seen -> token 1 (2.5) stays highest.
        assert_eq!(greedy.sample_from_slice(&logits), TokenId(1));

        // Negative presence_penalty rewards repeating the previously emitted token.
        let mut repeat = TokenSampler::new(SamplingParams {
            temperature: 0.0,
            presence_penalty: -2.0,
            ..SamplingParams::default()
        });
        assert_eq!(repeat.sample_from_slice(&[0.0, 3.0, 2.5]), TokenId(1));
        assert_eq!(repeat.sample_from_slice(&[0.0, 1.0, 2.5]), TokenId(1));
    }

    #[test]
    fn think_splitter_handles_tag_split_across_tokens() {
        let mut sp = ThinkStreamSplitter::for_effort(ReasoningEffort::High);
        let mut reasoning = String::new();
        let mut content = String::new();
        for piece in ["Step 1", " </thi", "nk>Answer: ", "42"] {
            let (r, c) = sp.push(piece);
            reasoning.push_str(&r);
            content.push_str(&c);
        }
        let (r, c) = sp.finish();
        reasoning.push_str(&r);
        content.push_str(&c);
        assert_eq!(reasoning, "Step 1 ");
        assert_eq!(content, "Answer: 42");
    }

    #[test]
    fn stop_sequence_filter_withholds_partial_and_strips_match() {
        let mut f = StopSequenceFilter::new(&["END_TAG".to_owned()]);
        let mut emitted = String::new();
        let mut stopped = None;
        for piece in ["hello ", "END_", "TAG world"] {
            let (e, st) = f.push(piece);
            emitted.push_str(&e);
            if st.is_some() {
                stopped = st;
                break;
            }
        }
        assert_eq!(emitted, "hello ");
        assert_eq!(stopped.as_deref(), Some("END_TAG"));
    }
}
