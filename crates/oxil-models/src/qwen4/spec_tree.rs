//! 100% lossless adaptive 2-branch speculative verification tree (`L <= 8`) for `DFlash2`.
//!
//! Uses `DFlash2`'s `16 x 16` bilinear `CandidateSelector` lattice (already computed on GPU at
//! zero extra draft cost!) to decide whether to verify a pure linear `7`-proposal chain or
//! allocate `1..=3` of the `7` proposal slots to the highest-expected-value alternate branch
//! forked at depth `f in 0..3`. Stays strictly inside `L <= 8` so MoE, HC, GDN, QSA, and `lm_head`
//! pay zero extra weight reads or kernel launches.

use std::sync::OnceLock;

use oxil_backend::{MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::dflash_conv::to_i32;

/// Returns `true` when trunk-truncating `L <= 8` 2-branch tree verification is explicitly opted in
/// via `OXIL_TRUNCATE_SPEC_TREE=1`.
///
/// Disabled by default: stealing `2..=3` tail slots from a `7`-proposal `DFlash2` trunk inside
/// `L <= 8` empirically drops greedy AL by `33%..45%` on real coding prompts. Non-truncating
/// additive trees (`L = 9..=16`) keep all `7` trunk proposals intact.
#[must_use]
pub(super) fn truncating_spec_tree_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        spec_tree_enabled()
            && matches!(
                std::env::var("OXIL_TRUNCATE_SPEC_TREE").as_deref(),
                Ok("1" | "true" | "TRUE")
            )
    })
}

/// Returns `true` unless the user disables adaptive speculative tree verification via `OXIL_NO_SPEC_TREE=1`.
#[must_use]
pub(super) fn spec_tree_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("OXIL_NO_SPEC_TREE").as_deref(),
            Ok("1" | "true" | "TRUE")
        )
    })
}

/// Extracts `[1, commit_indices.len(), width]` rows in strictly-ascending chronological winning
/// path order from `t` (fast single slice when contiguous `0..keep`, else minimal run concats).
pub(super) fn gather_tree_seq_3d(
    backend: &MlxBackend,
    t: &Tensor,
    commit_indices: &[usize],
    width: i32,
) -> Result<Tensor, ModelError> {
    let keep = commit_indices.len();
    if keep == 0 {
        return Ok(backend.slice(t, &[0, 0, 0], &[1, 0, width])?);
    }
    if commit_indices.iter().enumerate().all(|(i, &idx)| idx == i) {
        return Ok(backend.slice(t, &[0, 0, 0], &[1, to_i32(keep)?, width])?);
    }
    let mut acc: Option<Tensor> = None;
    let mut run_start = commit_indices[0];
    let mut run_end = run_start + 1;
    for &idx in &commit_indices[1..] {
        if idx == run_end {
            run_end += 1;
        } else {
            let seg = backend.slice(
                t,
                &[0, to_i32(run_start)?, 0],
                &[1, to_i32(run_end)?, width],
            )?;
            acc = Some(match acc {
                Some(prev) => backend.concat2(&prev, &seg, 1)?,
                None => seg,
            });
            run_start = idx;
            run_end = idx + 1;
        }
    }
    let last = backend.slice(
        t,
        &[0, to_i32(run_start)?, 0],
        &[1, to_i32(run_end)?, width],
    )?;
    Ok(match acc {
        Some(prev) => backend.concat2(&prev, &last, 1)?,
        None => last,
    })
}

/// Returns `true` only when the user explicitly opts into MoE-aware draft-depth throttling via
/// `OXIL_DYNAMIC_K=1`.
///
/// Disabled by default: `DFlash2`'s uncalibrated `CandidateSelector` top-16 softmax underestimates
/// true acceptance (throttling `k = 7 -> 2..3` and cutting greedy/stochastic throughput by 35%..50%),
/// while Direct Metal's `BM = 8` MMA runs `L = 3..=8` in a single M-tile.
#[must_use]
pub(super) fn dynamic_k_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("OXIL_DYNAMIC_K").as_deref(),
            Ok("1" | "true" | "TRUE")
        )
    })
}

/// Chooses the lossless MoE-aware draft depth `k* in 2..=max_props` maximizing expected
/// committed tokens per unit step cost `E(k) / C(1 + k)`, where `C(L)` models Qwen4-35B-A3B's
/// expected unique routed experts `U(L) = 256 * (1 - (248/256)^L)` plus fixed draft/dense work.
#[must_use]
pub(super) fn choose_dynamic_k(trunk_cum: &[f32], max_props: usize) -> usize {
    if !dynamic_k_enabled() {
        return max_props;
    }
    choose_dynamic_k_core(trunk_cum, max_props)
}

#[must_use]
fn choose_dynamic_k_core(trunk_cum: &[f32], max_props: usize) -> usize {
    if max_props <= 2 || trunk_cum.is_empty() {
        return max_props;
    }
    let u_experts = |l: usize| -> f32 {
        let miss = (248.0_f32 / 256.0_f32).powi(i32::try_from(l).unwrap_or(8));
        256.0_f32 * (1.0_f32 - miss)
    };
    let u_max = u_experts(1 + max_props).max(1.0);
    let mut best_k = max_props;
    let mut best_rate = -1.0_f32;
    let mut exp_toks = 1.0_f32;
    let limit = max_props.min(trunk_cum.len());
    for (i, &p) in trunk_cum.iter().enumerate().take(limit) {
        let k = i + 1;
        exp_toks += p;
        if k < 2 {
            continue;
        }
        // Direct Metal `BM=8` MMA tiles `L = 3..=8` identically, so ~68% of step latency is fixed
        // (DFlash2 + dense/HC/GDN/QSA/lm_head) and only ~32% scales with unique routed experts.
        let cost = 0.68_f32 + 0.32_f32 * (u_experts(1 + k) / u_max);
        let rate = exp_toks / cost;
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
    }
    best_k
}

/// Depth-decay factor calibrating DFlash2's raw softmax confidence against empirical acceptance.
pub(super) const DEPTH_DISCOUNT: f32 = 0.90;
/// Minimum conditional probability of the #2 candidate at fork depth `f` to consider branching.
const MIN_ALT_ROOT_PROB: f32 = 0.14;
/// Minimum conditional probability of the #2 candidate for an additive `L = 9..=12` branch.
#[cfg(test)]
const MIN_ADDITIVE_ALT_PROB: f32 = 0.18;
/// Minimum expected extra accepted tokens required before paying the `M = 9..=12` second MMA pass.
#[cfg(test)]
const MIN_ADDITIVE_ALT_GAIN: f32 = 0.28;
/// Minimum expected-token gain (`E[tree] - E[linear]`) required before replacing linear tail slots.
const MIN_EXPECTED_GAIN: f32 = 0.06;

/// Flat speculative verification tree plan (`1 <= tokens.len() <= 16`, arbitrary DFS topology).
///
/// - `parents[0] == -1` (root = verified anchor `cur_tok`), `0 <= parents[i] < i` for `i >= 1`.
/// - When the tree is pure linear or a single-fork 2-branch tree (`tokens.len() <= 8`),
///   `trunk_len` and `fork_idx` remain populated for `libmlx` fallback compatibility.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SpecTreePlan {
    pub(super) tokens: Vec<TokenId>,
    pub(super) parents: Vec<i8>,
    pub(super) trunk_len: usize,
    pub(super) fork_idx: usize,
}

/// Builds linear parent pointers `[-1, 0, 1, ..., len - 2]`.
#[must_use]
pub(super) fn linear_parents(len: usize) -> Vec<i8> {
    (0..len)
        .map(|i| {
            if i == 0 {
                -1
            } else {
                i8::try_from(i - 1).unwrap_or(0)
            }
        })
        .collect()
}

impl SpecTreePlan {
    /// Creates a standard pure-linear verification batch (`has_fork() == false`).
    #[must_use]
    pub(super) fn linear(tokens: Vec<TokenId>) -> Self {
        let trunk_len = tokens.len();
        let parents = linear_parents(trunk_len);
        Self {
            tokens,
            parents,
            trunk_len,
            fork_idx: 0,
        }
    }

    /// Creates a 2-branch speculative tree (`trunk = 0..trunk_len`, `alt = trunk_len..L` forked
    /// after `fork_idx`).
    #[must_use]
    pub(super) fn two_branch(tokens: Vec<TokenId>, trunk_len: usize, fork_idx: usize) -> Self {
        let mut parents = linear_parents(tokens.len());
        if trunk_len < tokens.len() {
            parents[trunk_len] = i8::try_from(fork_idx).unwrap_or(0);
        }
        Self {
            tokens,
            parents,
            trunk_len,
            fork_idx,
        }
    }

    /// Creates a speculative tree from arbitrary valid topological parent pointers (`L <= 16`).
    #[must_use]
    pub(super) fn from_tree(tokens: Vec<TokenId>, parents: Vec<i8>) -> Self {
        let mut non_seq = Vec::new();
        for (i, &p) in parents.iter().enumerate().skip(1) {
            if usize::try_from(p).ok() != Some(i - 1) {
                non_seq.push((i, usize::try_from(p).unwrap_or(0)));
            }
        }
        let (trunk_len, fork_idx) = match non_seq.as_slice() {
            [] => (tokens.len(), 0),
            [(tl, fi)] => (*tl, *fi),
            _ => (0, 0),
        };
        Self {
            tokens,
            parents,
            trunk_len,
            fork_idx,
        }
    }

    /// Returns `true` when at least one branch fork exists (`!is_pure_linear`).
    #[must_use]
    pub(super) fn has_fork(&self) -> bool {
        self.parents
            .iter()
            .enumerate()
            .skip(1)
            .any(|(i, &p)| usize::try_from(p).ok() != Some(i - 1))
    }

    /// Returns `true` when the `libmlx` 2-branch tree fallback (`L <= 8`) can execute this plan.
    #[must_use]
    pub(super) fn is_mlx_tree_compat(&self) -> bool {
        self.has_fork()
            && self.trunk_len > 0
            && self.trunk_len < self.tokens.len()
            && self.tokens.len() <= 8
    }

    /// Returns the maximum path depth (`>= 0`, i.e., max draft tokens acceptable along any branch).
    #[must_use]
    pub(super) fn max_depth(&self) -> usize {
        let n = self.tokens.len();
        if n <= 1 || self.parents.len() != n {
            return 0;
        }
        let mut depth = vec![0usize; n];
        let mut best = 0usize;
        for i in 1..n {
            let p = usize::try_from(self.parents[i]).unwrap_or(0);
            depth[i] = depth[p] + 1;
            best = best.max(depth[i]);
        }
        best
    }
}

/// Outcome of 100% lossless greedy verification over a [`SpecTreePlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TreeVerifyOutcome {
    /// Winning node indices in chronological order (`node_indices[0] == 0`, len `keep >= 1`).
    pub(super) node_indices: Vec<usize>,
    /// Accepted draft tokens (`node_indices.len() - 1`), excluding anchor `tokens[0]`.
    pub(super) accepted_tokens: Vec<TokenId>,
    /// Final bonus or correction token predicted from the last accepted node.
    pub(super) bonus_or_fix: TokenId,
    /// `true` iff at least one node from `trunk_len..` was accepted.
    pub(super) used_alt: bool,
}

/// Evaluates `DFlash2`'s `CandidateSelector` unary + pairwise transition matrix and selects the
/// `L <= 1 + max_props` (`<= 8`) 2-branch greedy tree maximizing expected accepted tokens.
#[must_use]
pub(super) fn build_best_greedy_tree(
    anchor: TokenId,
    cand_ids: &[Vec<u32>],
    unary_logits: &[Vec<f32>],
    pair_scores: &[f32],
    max_props: usize,
) -> SpecTreePlan {
    let slots = cand_ids.len().min(max_props);
    let k = cand_ids.first().map_or(0, Vec::len);
    if slots == 0 || k == 0 {
        return SpecTreePlan::linear(vec![anchor]);
    }

    // 1. Walk primary greedy trunk and record per-slot row probabilities & #2 fork candidates.
    let mut trunk_toks = Vec::with_capacity(slots);
    let mut trunk_cum = Vec::with_capacity(slots);
    let mut alt_seeds: Vec<Option<(usize, f32)>> = Vec::with_capacity(slots);
    let mut prev_idx = 0usize;
    let mut cum = 1.0_f32;
    let mut row_scores = vec![0.0_f32; k];
    let mut row_probs = vec![0.0_f32; k];

    for s in 0..slots {
        let row_base = (s * k + prev_idx) * k;
        let mut best = 0usize;
        for c in 0..k {
            let sc = unary_logits[s][c] + pair_scores[row_base + c];
            row_scores[c] = sc;
            if sc > row_scores[best] {
                best = c;
            }
        }
        softmax_into(&row_scores, &mut row_probs);
        let second = (0..k)
            .filter(|&c| c != best)
            .max_by(|&a, &b| row_scores[a].total_cmp(&row_scores[b]));
        let seed = second
            .filter(|&c| row_probs[c] >= MIN_ALT_ROOT_PROB)
            .map(|c| (c, cum * DEPTH_DISCOUNT * row_probs[c]));
        alt_seeds.push(seed);

        cum *= DEPTH_DISCOUNT * row_probs[best];
        trunk_toks.push(TokenId(cand_ids[s][best]));
        trunk_cum.push(cum);
        prev_idx = best;
    }

    let e_linear: f32 = trunk_cum.iter().sum();
    let mut best_gain = MIN_EXPECTED_GAIN;
    let mut best_fork: Option<(usize, usize, Vec<TokenId>)> = None;

    // 2. Evaluate candidate forks at depths `f in 0..min(3, slots - 1)`.
    let max_fork_depth = slots.saturating_sub(1).min(3);
    for (f, seed_opt) in alt_seeds.iter().enumerate().take(max_fork_depth) {
        let Some(&(alt_c0, alt_cum0)) = seed_opt.as_ref() else {
            continue;
        };
        let max_alt = slots - (f + 1);
        if max_alt == 0 {
            continue;
        }
        let mut alt_toks = Vec::with_capacity(max_alt);
        let mut alt_cum = Vec::with_capacity(max_alt);
        alt_toks.push(TokenId(cand_ids[f][alt_c0]));
        alt_cum.push(alt_cum0);

        let mut alt_prev = alt_c0;
        let mut a_cum = alt_cum0;
        for step in 1..max_alt {
            let s = f + step;
            let row_base = (s * k + alt_prev) * k;
            let mut best = 0usize;
            for c in 0..k {
                let sc = unary_logits[s][c] + pair_scores[row_base + c];
                row_scores[c] = sc;
                if sc > row_scores[best] {
                    best = c;
                }
            }
            softmax_into(&row_scores, &mut row_probs);
            a_cum *= DEPTH_DISCOUNT * row_probs[best];
            alt_toks.push(TokenId(cand_ids[s][best]));
            alt_cum.push(a_cum);
            alt_prev = best;
        }

        // Sweep how many tail trunk slots to reallocate to this alt branch (`total = slots`).
        for alt_n in 1..=max_alt {
            let trunk_n = slots - alt_n;
            if trunk_n <= f {
                break;
            }
            let e_trunk: f32 = trunk_cum[..trunk_n].iter().sum();
            let e_alt: f32 = alt_cum[..alt_n].iter().sum();
            let gain = (e_trunk + e_alt) - e_linear;
            if gain > best_gain {
                best_gain = gain;
                best_fork = Some((f, trunk_n, alt_toks[..alt_n].to_vec()));
            }
        }
    }

    if let Some((fork_idx, trunk_props, alt_toks)) = best_fork {
        let mut tokens = Vec::with_capacity(1 + trunk_props + alt_toks.len());
        tokens.push(anchor);
        tokens.extend_from_slice(&trunk_toks[..trunk_props]);
        tokens.extend_from_slice(&alt_toks);
        SpecTreePlan::two_branch(tokens, 1 + trunk_props, fork_idx)
    } else {
        let mut tokens = Vec::with_capacity(1 + slots);
        tokens.push(anchor);
        tokens.extend_from_slice(&trunk_toks);
        SpecTreePlan::linear(tokens)
    }
}

/// Builds a non-truncating additive 2-branch greedy verification tree (`L = 9..=12`) keeping ALL
/// `slots` (`7`) primary trunk proposals intact (`trunk_len = 1 + slots`) and appending
/// `1..=max_extra` alternate branch tokens from the highest-expected-value fork point
/// `f in 0..min(5, slots)`.
///
/// Returns `None` when the trunk is confident and no alternate branch exceeds
/// [`MIN_ADDITIVE_ALT_GAIN`]. Max path depth along either branch is always `<= slots`.
#[cfg(test)]
#[must_use]
pub(super) fn build_additive_greedy_tree(
    anchor: TokenId,
    cand_ids: &[Vec<u32>],
    unary_logits: &[Vec<f32>],
    pair_scores: &[f32],
    max_props: usize,
    max_extra: usize,
) -> Option<SpecTreePlan> {
    let slots = cand_ids.len().min(max_props);
    let k = cand_ids.first().map_or(0, Vec::len);
    let extra_cap = max_extra.min(16usize.saturating_sub(1 + slots));
    if slots == 0 || k < 2 || extra_cap == 0 {
        return None;
    }

    let mut trunk_toks = Vec::with_capacity(slots);
    let mut alt_seeds: Vec<Option<(usize, f32)>> = Vec::with_capacity(slots);
    let mut prev_idx = 0usize;
    let mut cum = 1.0_f32;
    let mut row_scores = vec![0.0_f32; k];
    let mut row_probs = vec![0.0_f32; k];

    for s in 0..slots {
        let row_base = (s * k + prev_idx) * k;
        let mut best = 0usize;
        for c in 0..k {
            let sc = unary_logits[s][c] + pair_scores[row_base + c];
            row_scores[c] = sc;
            if sc > row_scores[best] {
                best = c;
            }
        }
        softmax_into(&row_scores, &mut row_probs);
        let second = (0..k)
            .filter(|&c| c != best)
            .max_by(|&a, &b| row_scores[a].total_cmp(&row_scores[b]));
        let seed = second
            .filter(|&c| row_probs[c] >= MIN_ADDITIVE_ALT_PROB)
            .map(|c| (c, cum * DEPTH_DISCOUNT * row_probs[c]));
        alt_seeds.push(seed);
        cum *= DEPTH_DISCOUNT * row_probs[best];
        trunk_toks.push(TokenId(cand_ids[s][best]));
        prev_idx = best;
    }

    let mut best_gain = MIN_ADDITIVE_ALT_GAIN;
    let mut best_branch: Option<(usize, Vec<TokenId>)> = None;
    for (f, seed_opt) in alt_seeds.iter().enumerate().take(slots.min(5)) {
        let Some(&(alt_c0, alt_cum0)) = seed_opt.as_ref() else {
            continue;
        };
        let max_alt = extra_cap.min(slots - f);
        if max_alt == 0 {
            continue;
        }
        let mut alt_toks = Vec::with_capacity(max_alt);
        alt_toks.push(TokenId(cand_ids[f][alt_c0]));
        let mut alt_prev = alt_c0;
        let mut a_cum = alt_cum0;
        let mut total_gain = alt_cum0;
        for step in 1..max_alt {
            let s = f + step;
            let row_base = (s * k + alt_prev) * k;
            let mut best = 0usize;
            for c in 0..k {
                let sc = unary_logits[s][c] + pair_scores[row_base + c];
                row_scores[c] = sc;
                if sc > row_scores[best] {
                    best = c;
                }
            }
            softmax_into(&row_scores, &mut row_probs);
            a_cum *= DEPTH_DISCOUNT * row_probs[best];
            if a_cum < 0.04 {
                break;
            }
            total_gain += a_cum;
            alt_toks.push(TokenId(cand_ids[s][best]));
            alt_prev = best;
        }
        if total_gain > best_gain {
            best_gain = total_gain;
            best_branch = Some((f, alt_toks));
        }
    }

    let (fork_idx, alt_toks) = best_branch?;
    let mut tokens = Vec::with_capacity(1 + slots + alt_toks.len());
    tokens.push(anchor);
    tokens.extend_from_slice(&trunk_toks);
    tokens.extend_from_slice(&alt_toks);
    Some(SpecTreePlan::two_branch(tokens, 1 + slots, fork_idx))
}

/// Losslessly verifies any arbitrary `plan` (`parents[0] == -1`, `0 <= parents[i] < i`) against
/// target greedy `argmax` predictions at each tree node.
pub(super) fn verify_greedy_tree(
    plan: &SpecTreePlan,
    target_argmax: &[i32],
) -> Result<TreeVerifyOutcome, ModelError> {
    if plan.tokens.is_empty()
        || plan.parents.len() != plan.tokens.len()
        || target_argmax.len() < plan.tokens.len()
    {
        return Err(ModelError::InvalidShape(format!(
            "tree verify length mismatch: tokens={}, parents={}, argmax={}",
            plan.tokens.len(),
            plan.parents.len(),
            target_argmax.len()
        )));
    }
    let to_tok = |raw: i32| -> Result<TokenId, ModelError> {
        u32::try_from(raw)
            .map(TokenId)
            .map_err(|_| ModelError::InvalidShape("negative target argmax id".into()))
    };

    let mut node_indices = Vec::with_capacity(plan.tokens.len());
    let mut accepted_tokens = Vec::with_capacity(plan.tokens.len().saturating_sub(1));
    node_indices.push(0);

    let mut u = 0usize;
    let mut used_alt = false;
    loop {
        let pred = to_tok(target_argmax[u])?;
        let u_i8 = i8::try_from(u).unwrap_or(-1);
        let matched = ((u + 1)..plan.tokens.len())
            .find(|&c| plan.parents[c] == u_i8 && plan.tokens[c] == pred);
        if let Some(c) = matched {
            if c != u + 1 {
                used_alt = true;
            }
            u = c;
            node_indices.push(u);
            accepted_tokens.push(pred);
            continue;
        }
        return Ok(TreeVerifyOutcome {
            node_indices,
            accepted_tokens,
            bonus_or_fix: pred,
            used_alt,
        });
    }
}

fn softmax_into(scores: &[f32], probs: &mut [f32]) {
    let max_v = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for (p, &s) in probs.iter_mut().zip(scores) {
        let e = (s - max_v).exp();
        *p = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 };
    for p in probs.iter_mut() {
        *p *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confident_lattice_stays_pure_linear_and_split_root_forks_cleanly() {
        let k = 2;
        let slots = 7;
        let cand_ids: Vec<Vec<u32>> = (0_u32..7_u32)
            .map(|s| vec![10 + s * 2, 11 + s * 2])
            .collect();
        let pair = vec![0.0_f32; slots * k * k];

        // Confident chain: #1 beats #2 by +5 logits at every slot -> pure linear (8 tokens).
        let confident_unary = vec![vec![5.0_f32, 0.0]; slots];
        let plan_lin = build_best_greedy_tree(TokenId(1), &cand_ids, &confident_unary, &pair, 7);
        assert!(!plan_lin.has_fork());
        assert_eq!(plan_lin.tokens.len(), 8);
        assert_eq!(plan_lin.trunk_len, 8);

        // Split root: slot 0 is 50/50 while downstream slots are confident -> forks at root 0!
        let mut split_unary = vec![vec![4.0_f32, 0.0]; slots];
        split_unary[0] = vec![2.0, 1.9];
        let plan_tree = build_best_greedy_tree(TokenId(1), &cand_ids, &split_unary, &pair, 7);
        assert!(plan_tree.has_fork());
        assert_eq!(plan_tree.tokens.len(), 8);
        assert_eq!(plan_tree.fork_idx, 0);
        assert!(plan_tree.trunk_len >= 4 && plan_tree.trunk_len <= 6);
        assert_eq!(plan_tree.tokens[plan_tree.trunk_len], TokenId(11));
    }

    #[test]
    fn verify_greedy_tree_rescues_alt_branch_and_handles_trunk_match() {
        // Trunk: [1, 10, 12, 14, 16] (len 5), Alt forked at 0: [11, 20, 22] (indices 5, 6, 7).
        let plan = SpecTreePlan::two_branch(
            [1, 10, 12, 14, 16, 11, 20, 22]
                .into_iter()
                .map(TokenId)
                .collect(),
            5,
            0,
        );
        // Case 1: Target rejects trunk[1]=10 and picks alt[0]=11, then 20, then bonus 99!
        let out_alt = verify_greedy_tree(&plan, &[11, 0, 0, 0, 0, 20, 99, 0]);
        assert!(out_alt.is_ok());
        if let Ok(out_alt) = out_alt {
            assert!(out_alt.used_alt);
            assert_eq!(out_alt.node_indices, vec![0, 5, 6]);
            assert_eq!(out_alt.accepted_tokens, vec![TokenId(11), TokenId(20)]);
            assert_eq!(out_alt.bonus_or_fix, TokenId(99));
        }

        // Case 2: Target accepts trunk[1]=10, trunk[2]=12, then diverges to 77.
        let out_trunk = verify_greedy_tree(&plan, &[10, 12, 77, 0, 0, 0, 0, 0]);
        assert!(out_trunk.is_ok());
        if let Ok(out_trunk) = out_trunk {
            assert!(!out_trunk.used_alt);
            assert_eq!(out_trunk.node_indices, vec![0, 1, 2]);
            assert_eq!(out_trunk.accepted_tokens, vec![TokenId(10), TokenId(12)]);
            assert_eq!(out_trunk.bonus_or_fix, TokenId(77));
        }
    }

    #[test]
    fn choose_dynamic_k_adapts_depth_to_confidence() {
        let high = [0.90_f32, 0.81, 0.73, 0.65, 0.59, 0.53, 0.47];
        assert_eq!(choose_dynamic_k_core(&high, 7), 7);
        let low = [0.18_f32, 0.04, 0.01, 0.002, 0.0005, 0.0001, 0.00002];
        assert_eq!(choose_dynamic_k_core(&low, 7), 2);
        let mid = [0.85_f32, 0.72, 0.60, 0.12, 0.03, 0.01, 0.002];
        let k_mid = choose_dynamic_k_core(&mid, 7);
        assert!((3..=4).contains(&k_mid), "unexpected k_mid={k_mid}");
        // Default policy keeps full `max_props` unless `OXIL_DYNAMIC_K=1` is explicitly set.
        assert_eq!(choose_dynamic_k(&low, 7), 7);
    }

    #[test]
    fn additive_tree_preserves_full_trunk_and_rescues_alt_branch() {
        let k = 2;
        let slots = 7;
        let cand_ids: Vec<Vec<u32>> = (0_u32..7_u32)
            .map(|s| vec![10 + s * 2, 11 + s * 2])
            .collect();
        let pair = vec![0.0_f32; slots * k * k];

        let confident = vec![vec![5.0_f32, 0.0]; slots];
        assert!(
            build_additive_greedy_tree(TokenId(1), &cand_ids, &confident, &pair, 7, 4).is_none()
        );

        let mut split = vec![vec![4.0_f32, 0.0]; slots];
        split[2] = vec![2.0, 1.9];
        let tree = build_additive_greedy_tree(TokenId(1), &cand_ids, &split, &pair, 7, 4);
        assert!(tree.is_some());
        if let Some(tree) = tree {
            assert_eq!(tree.trunk_len, 8);
            assert_eq!(tree.fork_idx, 2);
            assert_eq!(tree.tokens.len(), 12);
            assert_eq!(tree.tokens[8], TokenId(15));
            let full_trunk_argmax = [10, 12, 14, 16, 18, 20, 22, 99, 0, 0, 0, 0];
            let out_t = verify_greedy_tree(&tree, &full_trunk_argmax);
            assert!(out_t.is_ok());
            if let Ok(out_t) = out_t {
                assert!(!out_t.used_alt);
                assert_eq!(out_t.accepted_tokens.len(), 7);
                assert_eq!(out_t.bonus_or_fix, TokenId(99));
            }
            let mut alt_argmax = [10, 12, 15, 0, 0, 0, 0, 0, 16, 18, 88, 0];
            alt_argmax[8] = i32::try_from(tree.tokens[9].0).unwrap_or(0);
            alt_argmax[9] = i32::try_from(tree.tokens[10].0).unwrap_or(0);
            let out_a = verify_greedy_tree(&tree, &alt_argmax);
            assert!(out_a.is_ok());
            if let Ok(out_a) = out_a {
                assert!(out_a.used_alt);
                assert_eq!(out_a.node_indices, vec![0, 1, 2, 8, 9, 10]);
                assert_eq!(out_a.bonus_or_fix, TokenId(88));
            }
        }
    }
}
