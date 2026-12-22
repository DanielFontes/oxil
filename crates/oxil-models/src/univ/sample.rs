//! Lossless sampling, `presence_penalty`, and Leviathan speculative verification for `UniversalModel`.

use std::collections::HashSet;

use crate::SplitMix64;

#[inline]
fn is_seen(id: u32, seen: Option<&HashSet<u32>>, extra_seen: &[u32]) -> bool {
    seen.is_some_and(|s| s.contains(&id)) || extra_seen.contains(&id)
}

/// Exact argmax over `logits` with optional OpenAI-style `presence_penalty` subtracted once per seen token.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn argmax_penalized(
    logits: &[f32],
    presence_penalty: f32,
    seen: Option<&HashSet<u32>>,
    extra_seen: &[u32],
) -> u32 {
    let pen = if presence_penalty.is_finite() && presence_penalty != 0.0 {
        presence_penalty
    } else {
        0.0
    };
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &raw) in logits.iter().enumerate() {
        let id = idx as u32;
        let v = if pen != 0.0 && is_seen(id, seen, extra_seen) {
            raw - pen
        } else {
            raw
        };
        if v > best_val {
            best_val = v;
            best_id = id;
        }
    }
    best_id
}

/// Builds a normalized target probability distribution after applying exact `presence_penalty`,
/// temperature scaling, `top_k`, `min_p`, and `top_p` nucleus truncation.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_arguments
)]
pub(crate) fn build_filtered_probs(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    presence_penalty: f32,
    seen: Option<&HashSet<u32>>,
    extra_seen: &[u32],
) -> Vec<(u32, f32)> {
    if logits.is_empty() {
        return Vec::new();
    }
    let pen = if presence_penalty.is_finite() && presence_penalty != 0.0 {
        presence_penalty
    } else {
        0.0
    };
    let apply_pen = pen != 0.0 && (seen.is_some_and(|s| !s.is_empty()) || !extra_seen.is_empty());
    let temp = temperature.max(1e-5);
    let inv_t = 1.0 / temp;

    let max_adj = if apply_pen {
        let mut m = f32::NEG_INFINITY;
        for (idx, &raw) in logits.iter().enumerate() {
            let v = if is_seen(idx as u32, seen, extra_seen) {
                raw - pen
            } else {
                raw
            };
            if v > m {
                m = v;
            }
        }
        m
    } else {
        // 8-wide unrolled chunked max-scan compiles to NEON `fmaxnm.4s` over 202K vocab.
        let mut lanes = [f32::NEG_INFINITY; 8];
        let (chunks, rem) = logits.as_chunks::<8>();
        for c in chunks {
            for j in 0..8 {
                if c[j].is_finite() && c[j] > lanes[j] {
                    lanes[j] = c[j];
                }
            }
        }
        let mut m = lanes.into_iter().fold(f32::NEG_INFINITY, f32::max);
        for &v in rem {
            if v.is_finite() && v > m {
                m = v;
            }
        }
        m
    };
    let thresh = max_adj - 18.0 * temp;
    let mut cands: Vec<(u32, f32)> =
        Vec::with_capacity(if top_k > 0 { top_k.min(256) } else { 256 });
    if apply_pen {
        for (idx, &raw) in logits.iter().enumerate() {
            let id = idx as u32;
            let v = if is_seen(id, seen, extra_seen) {
                raw - pen
            } else {
                raw
            };
            if v >= thresh {
                cands.push((id, ((v - max_adj) * inv_t).exp()));
            }
        }
    } else {
        let (chunks, rem) = logits.as_chunks::<8>();
        for (ci, c) in chunks.iter().enumerate() {
            let base = ci * 8;
            if c[0] < thresh
                && c[1] < thresh
                && c[2] < thresh
                && c[3] < thresh
                && c[4] < thresh
                && c[5] < thresh
                && c[6] < thresh
                && c[7] < thresh
            {
                continue;
            }
            for (j, &v) in c.iter().enumerate() {
                if v >= thresh {
                    cands.push(((base + j) as u32, ((v - max_adj) * inv_t).exp()));
                }
            }
        }
        let rem_base = chunks.len() * 8;
        for (j, &v) in rem.iter().enumerate() {
            if v >= thresh {
                cands.push(((rem_base + j) as u32, ((v - max_adj) * inv_t).exp()));
            }
        }
    }
    if cands.is_empty() {
        return vec![(0, 1.0)];
    }
    // O(V) partial selection before sorting prevents O(V log V) CPU stalls on flat distributions.
    let cap_k = if top_k > 0 { top_k } else { 4096 };
    if cands.len() > cap_k {
        cands.select_nth_unstable_by(cap_k, |a, b| b.1.total_cmp(&a.1));
        cands.truncate(cap_k);
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
    if min_p > 0.0 && !cands.is_empty() {
        let cutoff = cands[0].1 * min_p;
        cands.retain(|&(_, p)| p >= cutoff);
    }
    let sum_all: f32 = cands.iter().map(|&(_, p)| p).sum();
    if top_p > 0.0 && top_p < 1.0 && sum_all > 0.0 {
        let mut cum = 0.0_f32;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            cum += p / sum_all;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        cands.truncate(keep.max(1));
    }
    let total: f32 = cands.iter().map(|&(_, p)| p).sum();
    if total > 0.0 {
        let inv_tot = 1.0 / total;
        for (_, p) in &mut cands {
            *p *= inv_tot;
        }
    }
    cands
}

/// Samples a single token ID from a normalized probability slice.
pub(crate) fn sample_from_probs(probs: &[(u32, f32)], rng: &mut SplitMix64) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let target = rng.next_f32();
    let mut acc = 0.0_f32;
    for &(id, p) in probs {
        acc += p;
        if acc >= target {
            return id;
        }
    }
    probs.last().map_or(0, |&(id, _)| id)
}

/// Exact Leviathan et al. lossless speculative acceptance for a deterministic proposal
/// `q(x) = 1[x == draft_tok]` against normalized target distribution `probs` (`KL = 0.0`).
pub(crate) fn leviathan_spec_accept(
    probs: &[(u32, f32)],
    draft_tok: u32,
    rng: &mut SplitMix64,
) -> (bool, u32) {
    let p_d = probs
        .iter()
        .find(|&&(id, _)| id == draft_tok)
        .map_or(0.0_f32, |&(_, p)| p);
    if p_d >= 1.0 - 1e-7 || rng.next_f32() < p_d {
        return (true, draft_tok);
    }
    let rem_total: f32 = probs
        .iter()
        .filter(|&&(id, _)| id != draft_tok)
        .map(|&(_, p)| p)
        .sum();
    if rem_total <= 0.0 {
        return (true, draft_tok);
    }
    let target = rng.next_f32() * rem_total;
    let mut acc = 0.0_f32;
    let mut last_other = draft_tok;
    for &(id, p) in probs {
        if id == draft_tok {
            continue;
        }
        last_other = id;
        acc += p;
        if acc >= target {
            return (false, id);
        }
    }
    (false, last_other)
}

/// Samples one token from `logits` (exact penalized argmax when greedy, filtered softmax otherwise).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_logits(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    presence_penalty: f32,
    seen: Option<&HashSet<u32>>,
    extra_seen: &[u32],
    rng: &mut SplitMix64,
) -> u32 {
    if temperature <= 1e-5 {
        return argmax_penalized(logits, presence_penalty, seen, extra_seen);
    }
    let probs = build_filtered_probs(
        logits,
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        seen,
        extra_seen,
    );
    sample_from_probs(&probs, rng)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::univ::UniversalConfig;

    #[test]
    fn leviathan_sampled_spec_is_exact_zero_kl() {
        let probs = vec![(0u32, 0.55_f32), (1u32, 0.30_f32), (2u32, 0.15_f32)];
        for draft_tok in [0u32, 2u32, 99u32] {
            let mut rng = SplitMix64::new(12345 + u64::from(draft_tok));
            let mut counts = [0u32; 3];
            let n = 120_000u32;
            for _ in 0..n {
                let (_, tok) = leviathan_spec_accept(&probs, draft_tok, &mut rng);
                counts[tok as usize] += 1;
            }
            for &(id, expected) in &probs {
                let observed = f64::from(counts[id as usize]) / f64::from(n);
                assert!(
                    (observed - f64::from(expected)).abs() < 0.006,
                    "draft={draft_tok} id={id}: expected={expected} observed={observed}"
                );
            }
        }
    }

    #[test]
    fn presence_penalty_applies_once_to_base_and_speculative_prefix() {
        let logits = [5.0_f32, 4.2, 4.0];
        let mut seen = HashSet::new();
        seen.insert(0u32);

        // Penalizing token 0 by 1.5 drops it from 5.0 to 3.5 -> token 1 (4.2) wins.
        assert_eq!(argmax_penalized(&logits, 1.5, Some(&seen), &[]), 1);
        // Speculative prefix also penalizes token 1 (4.2 -> 2.7) -> token 2 (4.0) wins.
        assert_eq!(argmax_penalized(&logits, 1.5, Some(&seen), &[1]), 2);
        // Repeated appearance in both base and extra_seen subtracts penalty ONLY once!
        assert_eq!(argmax_penalized(&[6.0, 4.2], 1.5, Some(&seen), &[0]), 0);

        // Filtered probability distribution reflects penalized ordering (token 2 > token 0 > token 1).
        let probs = build_filtered_probs(&logits, 1.0, 1.0, 3, 0.0, 1.5, Some(&seen), &[1]);
        assert_eq!(probs[0].0, 2);
        assert_eq!(probs[1].0, 0);
        assert_eq!(probs[2].0, 1);
    }

    #[test]
    fn generation_config_file_and_family_creator_defaults_match_specs() {
        let root = std::env::temp_dir().join(format!("oxil_univ_gencfg_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);

        let write_cfg = |name: &str, model_type: &str, gen_json: Option<&str>| {
            let dir = root.join(name);
            assert!(std::fs::create_dir_all(&dir).is_ok());
            let body = format!(
                r#"{{"model_type":"{model_type}","hidden_size":256,"intermediate_size":512,"vocab_size":1024,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2}}"#
            );
            assert!(std::fs::write(dir.join("config.json"), body).is_ok());
            if let Some(g) = gen_json {
                assert!(std::fs::write(dir.join("generation_config.json"), g).is_ok());
            }
            UniversalConfig::from_dir(&dir)
        };

        // 1. Separate `generation_config.json` takes precedence over family fallbacks.
        let q3_custom = write_cfg(
            "Qwen3-Custom",
            "qwen3",
            Some(
                r#"{"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0.01,"eos_token_id":[151645]}"#,
            ),
        );
        assert!(q3_custom.is_ok());
        if let Ok(cfg) = q3_custom {
            assert_eq!(cfg.resolve_mode_defaults(true), (0.6, 0.95, 20, 0.01));
            assert_eq!(cfg.resolve_mode_defaults(false), (0.7, 0.8, 20, 0.0));
            assert!(cfg.eos_token_ids.contains(&151_645));
        }

        // 2. Creator fallbacks when `generation_config.json` is absent.
        let cases = [
            ("Muse-Glimmer-1.5", "muse_glimmer", (1.0, 0.95, 64, 0.0)),
            ("Qwen3-4B", "qwen3", (0.6, 0.95, 20, 0.0)),
            ("Qwen2.5-7B", "qwen2", (0.7, 0.8, 20, 0.0)),
            ("Gemma-3-27B", "gemma3", (1.0, 0.95, 64, 0.0)),
            ("Llama-3.3-70B", "llama", (0.6, 0.9, 0, 0.0)),
            ("Mistral-Small", "mistral", (0.7, 1.0, 0, 0.0)),
            ("Devstral-Small-2-24B", "mistral", (0.15, 1.0, 0, 0.0)),
        ];
        for (name, mt, want) in cases {
            let loaded = write_cfg(name, mt, None);
            assert!(loaded.is_ok(), "failed loading {name}");
            if let Ok(cfg) = loaded {
                assert_eq!(cfg.resolve_mode_defaults(true), want, "mismatch for {name}");
            }
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
