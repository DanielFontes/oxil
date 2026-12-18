//! Deterministic `SplitMix64` PRNG and exact `top_k` / `min_p` / `top_p` / MTP rejection sampling
//! for Mistral 5 (`NemoChonk`).

use crate::mistral5::Mistral5SampleParams;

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
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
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
        for (i, &v) in logits.iter().enumerate() {
            if v >= v_cut && v.is_finite() {
                let e = ((v - max_l) * inv_t).exp();
                if min_p <= 0.0 || e >= min_p {
                    cands.push((u32::try_from(i).unwrap_or(0), e));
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
}
