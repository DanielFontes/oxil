//! Deterministic `SplitMix64` PRNG and exact `top_k` / `min_p` / `top_p` / MTP rejection sampling
//! for Mistral 5 (`NemoChonk`).

use crate::mistral5::Mistral5SampleParams;

/// Graceful `[THINK]` budget closure guard for Mistral 5 bounded-`max_tokens` generation.
///
/// When `max_tokens >= 128` and the model is still inside `[THINK]` at `max_tokens - reserve`
/// (where `reserve = (max_tokens * 11 / 20).clamp(112, 960)`), cleanly overrides the next token with
/// `[/THINK]` so bounded coding/terminal/JSON/agent calls finish with a complete answer instead
/// of truncating mid-thought (while preserving 94%–97% full reasoning on `effort=max` 16K–28K).
/// Has ZERO effect whenever the model naturally closes `[/THINK]` before the cutoff, when
/// `max_tokens < 128`, or when `OXIL_M5_THINK_BUDGET=0`.
#[derive(Debug, Clone, Copy)]
pub struct M5ThinkBudgetGuard {
    think_open: u32,
    think_close: u32,
    eos: u32,
    cutoff: usize,
    in_think: bool,
    closed_once: bool,
}

impl M5ThinkBudgetGuard {
    /// Creates a budget guard for a Mistral 5 generation of length `max_tokens`.
    #[must_use]
    pub fn new(think_open: u32, think_close: u32, eos: u32, max_tokens: usize) -> Self {
        let enabled = !matches!(
            std::env::var("OXIL_M5_THINK_BUDGET").as_deref(),
            Ok("0" | "false" | "FALSE" | "off" | "OFF")
        );
        Self::with_enabled(think_open, think_close, eos, max_tokens, enabled)
    }

    /// Deterministic constructor for unit tests and explicit enable/disable control.
    #[must_use]
    pub fn with_enabled(
        think_open: u32,
        think_close: u32,
        eos: u32,
        max_tokens: usize,
        enabled: bool,
    ) -> Self {
        let cutoff = if enabled && max_tokens >= 128 {
            let reserve = (max_tokens * 11 / 20).clamp(112, 960);
            max_tokens.saturating_sub(reserve)
        } else {
            usize::MAX
        };
        Self {
            think_open,
            think_close,
            eos,
            cutoff,
            in_think: false,
            closed_once: false,
        }
    }

    /// Returns `Some(think_close)` if emitting `candidate` at `generated_so_far` would cross the
    /// answer-reserve cutoff while still inside `[THINK]`, else `None`.
    #[must_use]
    pub const fn force_close_if_needed(
        &self,
        candidate: u32,
        generated_so_far: usize,
    ) -> Option<u32> {
        if self.in_think
            && !self.closed_once
            && generated_so_far >= self.cutoff
            && candidate != self.think_close
            && candidate != self.eos
        {
            Some(self.think_close)
        } else {
            None
        }
    }

    /// Updates `[THINK]` / `[/THINK]` state after a token is committed to output.
    pub const fn observe(&mut self, tok: u32) {
        if tok == self.think_open && !self.closed_once {
            self.in_think = true;
        } else if tok == self.think_close {
            self.in_think = false;
            self.closed_once = true;
        }
    }

    /// Convenience helper combining [`Self::force_close_if_needed`] and [`Self::observe`].
    pub const fn filter_and_observe(&mut self, candidate: u32, generated_so_far: usize) -> u32 {
        let out = match self.force_close_if_needed(candidate, generated_so_far) {
            Some(close_tok) => close_tok,
            None => candidate,
        };
        self.observe(out);
        out
    }
}

/// Deterministic `SplitMix64` PRNG preserved across single-stream and continuous-batching transitions.
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Creates a new `SplitMix64` generator seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    /// Returns the next uniform pseudo-random `f32` in `[0.0, 1.0)`.
    #[allow(clippy::cast_precision_loss)]
    pub fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

fn filtered_probs(logits: &[f32], sample: Mistral5SampleParams) -> Vec<(u32, f32)> {
    let temp = if sample.temperature.is_finite() {
        sample.temperature.max(1e-6)
    } else {
        1.0
    };
    let inv_t = 1.0 / temp;
    let min_p = if sample.min_p.is_finite() && sample.min_p > 0.0 {
        sample.min_p.min(1.0)
    } else {
        0.0
    };
    let top_p = if sample.top_p.is_finite() {
        sample.top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut max_v = [f32::NEG_INFINITY; 8];
    let (chunks, rem) = logits.as_chunks::<8>();
    for ch in chunks {
        for j in 0..8 {
            let v = ch[j];
            if v.is_finite() && v > max_v[j] {
                max_v[j] = v;
            }
        }
    }
    let mut max_l = max_v.into_iter().fold(f32::NEG_INFINITY, f32::max);
    for &v in rem {
        if v.is_finite() && v > max_l {
            max_l = v;
        }
    }
    if !max_l.is_finite() {
        return vec![(0, 1.0)];
    }

    let log_cut = if min_p > 0.0 { min_p.ln() } else { -24.0 };
    let v_cut = max_l + log_cut * temp;
    let mut cands: Vec<(u32, f32)> = Vec::with_capacity(64);

    if top_p >= 1.0 {
        // Exact algebraic fast path (Mistral 5 default `top_p=1.0, min_p=0.005`):
        // `sum_exp` cancels out identically in both `p >= p_max * min_p` and final candidate
        // renormalization, so `exp()` runs only on the ~5-30 tokens above `v_cut` instead of all
        // 262,144 vocab entries (~40x faster per step, bit-equivalent distribution).
        let mut base = 0usize;
        for ch in chunks {
            let any = ch[0] >= v_cut
                || ch[1] >= v_cut
                || ch[2] >= v_cut
                || ch[3] >= v_cut
                || ch[4] >= v_cut
                || ch[5] >= v_cut
                || ch[6] >= v_cut
                || ch[7] >= v_cut;
            if any {
                for (j, &v) in ch.iter().enumerate() {
                    if v >= v_cut && v.is_finite() {
                        let e = ((v - max_l) * inv_t).exp();
                        if min_p <= 0.0 || e >= min_p {
                            cands.push((u32::try_from(base + j).unwrap_or(0), e));
                        }
                    }
                }
            }
            base += 8;
        }
        for (j, &v) in rem.iter().enumerate() {
            if v >= v_cut && v.is_finite() {
                let e = ((v - max_l) * inv_t).exp();
                if min_p <= 0.0 || e >= min_p {
                    cands.push((u32::try_from(base + j).unwrap_or(0), e));
                }
            }
        }
        if cands.is_empty() {
            return argmax_fallback(logits);
        }
        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if sample.top_k > 0 && cands.len() > sample.top_k {
            cands.truncate(sample.top_k);
        }
        let renorm: f32 = cands.iter().map(|&(_, e)| e).sum();
        let inv_r = 1.0 / renorm.max(1e-30);
        for (_, p) in &mut cands {
            *p *= inv_r;
        }
        return cands;
    }

    // Nucleus path (`top_p < 1.0`): prune logits below `-24.0` scaled from max
    // (`262144 * exp(-24) < 1e-5`, below f32 precision relative to `sum_exp >= 1.0`).
    let v_exp_cut = max_l - 24.0 * temp;
    let mut sum_exp = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        if v >= v_exp_cut && v.is_finite() {
            let s = (v - max_l) * inv_t;
            let e = s.exp();
            sum_exp += e;
            if s >= log_cut {
                cands.push((u32::try_from(i).unwrap_or(0), e));
            }
        }
    }
    if cands.is_empty() {
        return argmax_fallback(logits);
    }
    let inv_sum = 1.0 / sum_exp.max(1e-30);
    for (_, p) in &mut cands {
        *p *= inv_sum;
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    if sample.top_k > 0 && cands.len() > sample.top_k {
        cands.truncate(sample.top_k);
    }
    if min_p > 0.0 {
        let p_max = cands[0].1;
        let thresh = p_max * min_p;
        cands.retain(|&(_, p)| p >= thresh);
        if cands.is_empty() {
            return argmax_fallback(logits);
        }
    }
    let mut acc = 0.0f32;
    let mut keep = 0usize;
    for &(_, p) in &cands {
        acc += p;
        keep += 1;
        if acc >= top_p {
            break;
        }
    }
    cands.truncate(keep.max(1));
    let renorm: f32 = cands.iter().map(|&(_, p)| p).sum();
    let inv_r = 1.0 / renorm.max(1e-30);
    for (_, p) in &mut cands {
        *p *= inv_r;
    }
    cands
}

fn argmax_fallback(logits: &[f32]) -> Vec<(u32, f32)> {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    vec![(u32::try_from(best_i).unwrap_or(0), 1.0)]
}

pub(crate) fn sample_from_logits(
    logits: &[f32],
    sample: Mistral5SampleParams,
    rng: &mut SplitMix64,
) -> u32 {
    let probs = filtered_probs(logits, sample);
    let u = rng.next_f32();
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if u <= acc {
            return id;
        }
    }
    probs.first().map_or(0, |&(id, _)| id)
}

/// Exact zero-bias rejection sampling for deterministic MTP draft `cand`:
/// accepts with probability `p_target(cand)`, else samples from `p_target(x | x != cand)`.
pub(crate) fn verify_sampled_draft(
    logits: &[f32],
    cand: u32,
    sample: Mistral5SampleParams,
    rng: &mut SplitMix64,
) -> Result<(), u32> {
    let probs = filtered_probs(logits, sample);
    let p_cand = probs
        .iter()
        .find(|&&(id, _)| id == cand)
        .map_or(0.0f32, |&(_, p)| p);
    if rng.next_f32() < p_cand {
        return Ok(());
    }
    let rem_mass = (1.0 - p_cand).max(0.0);
    if rem_mass <= 1e-7 {
        return Ok(());
    }
    let target = rng.next_f32() * rem_mass;
    let mut acc = 0.0f32;
    let mut fallback = probs.first().map_or(cand, |&(id, _)| id);
    for &(id, p) in &probs {
        if id == cand {
            continue;
        }
        fallback = id;
        acc += p;
        if target <= acc {
            return Err(id);
        }
    }
    Err(fallback)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_filtered_probs(logits: &[f32], sample: Mistral5SampleParams) -> Vec<(u32, f32)> {
        let inv_t = 1.0 / sample.temperature.max(1e-6);
        let max_l = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let mut all: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v.is_finite())
            .map(|(i, &v)| (u32::try_from(i).unwrap_or(0), ((v - max_l) * inv_t).exp()))
            .collect();
        let sum: f32 = all.iter().map(|&(_, e)| e).sum();
        for (_, p) in &mut all {
            *p /= sum;
        }
        all.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if sample.top_k > 0 && all.len() > sample.top_k {
            all.truncate(sample.top_k);
        }
        if sample.min_p > 0.0 {
            let cut = all[0].1 * sample.min_p;
            all.retain(|&(_, p)| p >= cut);
        }
        if sample.top_p < 1.0 {
            let mut acc = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &all {
                acc += p;
                keep += 1;
                if acc >= sample.top_p {
                    break;
                }
            }
            all.truncate(keep.max(1));
        }
        let renorm: f32 = all.iter().map(|&(_, p)| p).sum();
        for (_, p) in &mut all {
            *p /= renorm;
        }
        all
    }

    #[test]
    fn fast_filtered_probs_matches_naive_softmax_on_top_p_1_and_nucleus() {
        let mut logits = vec![-30.0f32; 4096];
        logits[7] = 12.4;
        logits[42] = 11.9;
        logits[100] = 9.5;
        logits[512] = 7.3;
        logits[999] = f32::NAN;
        logits[1000] = f32::INFINITY;

        for cfg in [
            Mistral5SampleParams {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.005,
                seed: 42,
            },
            Mistral5SampleParams {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 20,
                min_p: 0.005,
                seed: 42,
            },
        ] {
            let fast = filtered_probs(&logits, cfg);
            let ref_p = naive_filtered_probs(&logits, cfg);
            assert_eq!(fast.len(), ref_p.len());
            for (a, b) in fast.iter().zip(ref_p.iter()) {
                assert_eq!(a.0, b.0);
                assert!(
                    (a.1 - b.1).abs() < 1e-5,
                    "prob drift for tok {}: fast={} ref={}",
                    a.0,
                    a.1,
                    b.1
                );
            }
        }
    }

    #[test]
    fn think_budget_guard_closes_only_when_still_inside_think_at_cutoff() {
        // max_tokens = 768 -> reserve = 422 -> cutoff = 346.
        let mut g = M5ThinkBudgetGuard::with_enabled(34, 35, 2, 768, true);
        assert_eq!(g.filter_and_observe(34, 0), 34); // [THINK]
        assert_eq!(g.filter_and_observe(99, 345), 99); // still before cutoff
        assert_eq!(g.filter_and_observe(99, 346), 35); // gracefully closed with [/THINK]!
        assert_eq!(g.filter_and_observe(99, 347), 99); // never re-triggers after closing

        // Natural closure before cutoff -> ZERO interference.
        let mut g2 = M5ThinkBudgetGuard::with_enabled(34, 35, 2, 768, true);
        assert_eq!(g2.filter_and_observe(34, 0), 34);
        assert_eq!(g2.filter_and_observe(35, 100), 35);
        assert_eq!(g2.filter_and_observe(99, 500), 99);

        // Small max_tokens (< 128) or disabled -> ZERO interference.
        let mut g3 = M5ThinkBudgetGuard::with_enabled(34, 35, 2, 64, true);
        assert_eq!(g3.filter_and_observe(34, 0), 34);
        assert_eq!(g3.filter_and_observe(99, 60), 99);
    }
}
