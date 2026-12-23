//! Adaptive arbitrary-topology speculative tree builder (`L <= 16`) and light-first DFS slot
//! scheduler fusing `DFlash2` and `SAM`.
//!
//! Stochastic mode (`temperature > 0.0`) delegates Pass 2 to
//! [`crate::qwen4::spec_tree_stochastic::build_stochastic_tree_unbiased`] so every slot inclusion
//! decision is strictly `F_{j-1}`-measurable with zero post-hoc truncation (`KL = 0`).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use oxil_backend::TokenId;

use crate::qwen4::dflash_selector::SelectedDraftPath;
use crate::qwen4::mtp_sampled::{SparseDist, SplitMixRng};
use crate::qwen4::spec_calibrator::{EdgeSource, StepCosts, VerifyBudget, prob_to_logit};
use crate::qwen4::spec_tree::SpecTreePlan;
use crate::qwen4::spec_tree_stochastic::build_stochastic_tree_unbiased;

const MAX_TREE_NODES: usize = 16;
pub(super) const MAX_CHILDREN: usize = 4;
pub(super) const MIN_SLOT_SCORE: f32 = 0.008;
const WIDE_SWITCH_HYSTERESIS: f64 = 1.02;
const NARROW_SHRINK_HYSTERESIS: f64 = 1.05;

/// Per-node verification and calibration metadata aligned with [`SpecTreePlan::tokens`].
#[derive(Debug, Clone)]
pub(super) struct TreeNodeMeta {
    /// Sibling drafting order under parent (`0..4`), preserved across light-first DFS permutation.
    pub(super) draft_rank: u8,
    /// Optional draft proposal distribution (`Some` for stochastic `DFlash2`, `None` for point-mass).
    pub(super) draft_dist: Option<SparseDist>,
    /// Edge source for online [`VerifyBudget`] calibration (`None` for root `0`).
    pub(super) source: Option<EdgeSource>,
}

/// Built adaptive speculative verification tree (`L <= 16`) plus aligned per-node metadata.
#[derive(Debug, Clone)]
pub(super) struct AdaptiveSpecTree {
    pub(super) plan: SpecTreePlan,
    pub(super) meta: Vec<TreeNodeMeta>,
}

#[derive(Clone)]
pub(super) struct PendingChild {
    token: TokenId,
    dflash_cand: Option<usize>,
    sam_idx: Option<usize>,
    cond_prob: f32,
    draft_rank: u8,
    source: EdgeSource,
}

pub(super) struct GrowNode {
    pub(super) token: TokenId,
    pub(super) parent: Option<usize>,
    pub(super) depth: usize,
    pub(super) reach_prob: f32,
    pub(super) draft_rank: u8,
    pub(super) draft_dist: Option<SparseDist>,
    pub(super) source: Option<EdgeSource>,
    pub(super) pending: Vec<PendingChild>,
    pub(super) next_pending: usize,
}

pub(super) struct FrontierItem {
    pub(super) score: f32,
    pub(super) parent_idx: usize,
    pub(super) child_slot: usize,
}

impl PartialEq for FrontierItem {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits()
            && self.parent_idx == other.parent_idx
            && self.child_slot == other.child_slot
    }
}

impl Eq for FrontierItem {}

impl PartialOrd for FrontierItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FrontierItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.parent_idx.cmp(&self.parent_idx))
            .then_with(|| other.child_slot.cmp(&self.child_slot))
    }
}

/// Builds an online-calibrated best-first speculative tree (`L <= max_nodes <= 16`) fusing
/// `DFlash2`'s `7 x 16 x 16` bilinear lattice with optional `SAM` continuation (`min_match >= 3`),
/// picks `T* = argmax E[accepted(T)] / cost_ms(T)`, and reorders into light-first DFS order.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(super) fn build_adaptive_spec_tree(
    anchor: TokenId,
    draft: &SelectedDraftPath,
    sam_peek: Option<(usize, &[TokenId])>,
    budget: &VerifyBudget,
    costs: &StepCosts,
    temperature: f32,
    max_nodes: usize,
    max_depth: usize,
    rng: Option<&mut SplitMixRng>,
) -> AdaptiveSpecTree {
    let cap = max_nodes.min(MAX_TREE_NODES);
    let depth_cap = max_depth.min(MAX_TREE_NODES - 1);
    if cap <= 1 || depth_cap == 0 {
        return single_root_tree(anchor);
    }

    let mut det_nodes = build_deterministic_nodes(
        anchor,
        draft,
        sam_peek,
        budget,
        temperature.max(0.0),
        cap,
        depth_cap,
    );
    if det_nodes.len() <= 1 {
        return single_root_tree(anchor);
    }
    let target_t = select_optimal_tree_size(&det_nodes, costs);

    if temperature > 0.0
        && let Some(r) = rng
    {
        return build_stochastic_tree_unbiased(
            anchor,
            draft,
            sam_peek,
            budget,
            temperature,
            target_t.min(cap),
            depth_cap,
            r,
        );
    }

    det_nodes.truncate(target_t);
    reorder_light_first_dfs(&det_nodes)
}

pub(super) fn single_root_tree(anchor: TokenId) -> AdaptiveSpecTree {
    AdaptiveSpecTree {
        plan: SpecTreePlan::linear(vec![anchor]),
        meta: vec![TreeNodeMeta {
            draft_rank: 0,
            draft_dist: None,
            source: None,
        }],
    }
}

fn build_deterministic_nodes(
    anchor: TokenId,
    draft: &SelectedDraftPath,
    sam_peek: Option<(usize, &[TokenId])>,
    budget: &VerifyBudget,
    temperature: f32,
    cap: usize,
    depth_cap: usize,
) -> Vec<GrowNode> {
    let mut nodes = Vec::with_capacity(cap);
    let root_pending = generate_greedy_children_for_node(
        0,
        None,
        None,
        draft,
        sam_peek,
        budget,
        temperature,
        depth_cap,
    );
    nodes.push(GrowNode {
        token: anchor,
        parent: None,
        depth: 0,
        reach_prob: 1.0,
        draft_rank: 0,
        draft_dist: None,
        source: None,
        pending: root_pending,
        next_pending: 0,
    });

    let mut heap = BinaryHeap::with_capacity(cap * 2);
    push_next_pending(&nodes, 0, &mut heap);

    while nodes.len() < cap {
        let Some(top) = heap.pop() else {
            break;
        };
        if !top.score.is_finite() || top.score < MIN_SLOT_SCORE {
            break;
        }
        let parent_depth = nodes[top.parent_idx].depth;
        let child = nodes[top.parent_idx].pending[top.child_slot].clone();
        nodes[top.parent_idx].next_pending = top.child_slot + 1;
        push_next_pending(&nodes, top.parent_idx, &mut heap);

        let new_depth = parent_depth + 1;
        let child_pending = generate_greedy_children_for_node(
            new_depth,
            child.dflash_cand,
            child.sam_idx,
            draft,
            sam_peek,
            budget,
            temperature,
            depth_cap,
        );
        let new_idx = nodes.len();
        nodes.push(GrowNode {
            token: child.token,
            parent: Some(top.parent_idx),
            depth: new_depth,
            reach_prob: top.score,
            draft_rank: child.draft_rank,
            draft_dist: None,
            source: Some(child.source),
            pending: child_pending,
            next_pending: 0,
        });
        push_next_pending(&nodes, new_idx, &mut heap);
    }
    nodes
}

fn push_next_pending(nodes: &[GrowNode], idx: usize, heap: &mut BinaryHeap<FrontierItem>) {
    let n = &nodes[idx];
    if n.next_pending < n.pending.len() {
        let slot = n.next_pending;
        let score = n.reach_prob * n.pending[slot].cond_prob;
        if score.is_finite() && score >= MIN_SLOT_SCORE {
            heap.push(FrontierItem {
                score,
                parent_idx: idx,
                child_slot: slot,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_greedy_children_for_node(
    parent_depth: usize,
    parent_dflash_cand: Option<usize>,
    parent_sam_idx: Option<usize>,
    draft: &SelectedDraftPath,
    sam_peek: Option<(usize, &[TokenId])>,
    budget: &VerifyBudget,
    temperature: f32,
    depth_cap: usize,
) -> Vec<PendingChild> {
    if parent_depth >= depth_cap {
        return Vec::new();
    }
    let slots = draft.candidate_ids.len().min(draft.unary_logits.len());
    let k = draft.candidate_ids.first().map_or(0, Vec::len);
    let can_dflash =
        k > 0 && parent_depth < slots && (parent_depth == 0 || parent_dflash_cand.is_some());
    let sam_next = sam_peek.and_then(|(mlen, toks)| {
        let nsi = if parent_depth == 0 {
            0
        } else {
            parent_sam_idx? + 1
        };
        toks.get(nsi).map(|&tok| (mlen, nsi, tok))
    });

    if !can_dflash {
        return match sam_next {
            Some((mlen, nsi, tok)) => {
                let mb = sam_match_bucket(mlen);
                vec![PendingChild {
                    token: tok,
                    dflash_cand: None,
                    sam_idx: Some(nsi),
                    cond_prob: budget.predict_sam(mb),
                    draft_rank: 0,
                    source: EdgeSource::Sam { match_bucket: mb },
                }]
            }
            None => Vec::new(),
        };
    }

    let slot = parent_depth;
    let prev_c = parent_dflash_cand.unwrap_or(0);
    let row_base = (slot * k + prev_c) * k;
    let mut row_scores = vec![0.0_f32; k];
    for (c, score) in row_scores.iter_mut().enumerate() {
        *score = draft.unary_logits[slot][c] + draft.pair_scores[row_base + c];
    }
    let inv_t = if temperature > 0.0 {
        1.0 / f64::from(temperature.max(1e-5))
    } else {
        1.0
    };
    #[allow(clippy::cast_possible_truncation)]
    let probs: Vec<f32> = softmax_scaled_f64(&row_scores, inv_t)
        .into_iter()
        .map(|p| p as f32)
        .collect();
    generate_greedy_children(
        &draft.candidate_ids[slot],
        &probs,
        dflash_depth_bucket(slot),
        sam_next,
        budget,
    )
}

fn generate_greedy_children(
    cand_ids: &[u32],
    probs: &[f32],
    db: u8,
    sam_next: Option<(usize, usize, TokenId)>,
    budget: &VerifyBudget,
) -> Vec<PendingChild> {
    let mut order: Vec<usize> = (0..cand_ids.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    let mut out = Vec::with_capacity(MAX_CHILDREN);
    let mut rem_mass = 0.995_f32;
    for &c in order.iter().take(MAX_CHILDREN) {
        if !probs[c].is_finite() || probs[c] < 0.015 || rem_mass < 0.015 {
            break;
        }
        let tok = TokenId(cand_ids[c]);
        if out.iter().any(|ch: &PendingChild| ch.token == tok) {
            continue;
        }
        let p_cal = budget.predict_dflash(db, probs[c]).min(rem_mass);
        rem_mass = (rem_mass - p_cal).max(0.0);
        let rank = u8::try_from(out.len()).unwrap_or(0);
        out.push(PendingChild {
            token: tok,
            dflash_cand: Some(c),
            sam_idx: None,
            cond_prob: p_cal,
            draft_rank: rank,
            source: EdgeSource::DFlash {
                depth_bucket: db,
                raw_logit: prob_to_logit(probs[c]),
            },
        });
    }
    if let Some((mlen, nsi, sam_tok)) = sam_next {
        let mb = sam_match_bucket(mlen);
        let p_sam = budget.predict_sam(mb);
        if let Some(existing) = out.iter_mut().find(|ch| ch.token == sam_tok) {
            existing.sam_idx = Some(nsi);
            if p_sam > existing.cond_prob {
                existing.cond_prob += (p_sam - existing.cond_prob).min(rem_mass);
            }
        } else if out.len() < MAX_CHILDREN && rem_mass >= 0.015 {
            let eff = p_sam.min(rem_mass);
            let rank = u8::try_from(out.len()).unwrap_or(0);
            out.push(PendingChild {
                token: sam_tok,
                dflash_cand: None,
                sam_idx: Some(nsi),
                cond_prob: eff,
                draft_rank: rank,
                source: EdgeSource::Sam { match_bucket: mb },
            });
        } else if let Some(last) = out.last_mut()
            && p_sam > last.cond_prob * 1.15
        {
            *last = PendingChild {
                token: sam_tok,
                dflash_cand: None,
                sam_idx: Some(nsi),
                cond_prob: p_sam.min(rem_mass + last.cond_prob),
                draft_rank: last.draft_rank,
                source: EdgeSource::Sam { match_bucket: mb },
            };
        }
    }
    out.sort_by(|a, b| b.cond_prob.total_cmp(&a.cond_prob));
    for (i, ch) in out.iter_mut().enumerate() {
        ch.draft_rank = u8::try_from(i).unwrap_or(0);
    }
    out
}

fn select_optimal_tree_size(nodes: &[GrowNode], costs: &StepCosts) -> usize {
    let n = nodes.len();
    if n <= 2 {
        return n;
    }
    let narrow_max = n.min(8);
    let mut exp_toks = 1.0_f64;
    let mut best_narrow_t = narrow_max;
    let mut best_narrow_rate = -1.0_f64;
    let mut narrow_full_rate = 0.0_f64;
    let mut best_wide_t = 0usize;
    let mut best_wide_rate = -1.0_f64;

    for (i, node) in nodes.iter().enumerate().skip(1) {
        let t = i + 1;
        if node.reach_prob.is_finite() {
            exp_toks += f64::from(node.reach_prob.max(0.0));
        }
        let rate = exp_toks / costs.cost_ms(t);
        if t <= 8 {
            if rate > best_narrow_rate {
                best_narrow_rate = rate;
                best_narrow_t = t;
            }
            if t == narrow_max {
                narrow_full_rate = rate;
            }
        } else if rate > best_wide_rate {
            best_wide_rate = rate;
            best_wide_t = t;
        }
    }
    let chosen_narrow = if best_narrow_rate <= narrow_full_rate * NARROW_SHRINK_HYSTERESIS {
        narrow_max
    } else {
        best_narrow_t
    };
    let chosen_narrow_rate = if chosen_narrow == narrow_max {
        narrow_full_rate
    } else {
        best_narrow_rate
    };
    if best_wide_t > 8 && best_wide_rate > chosen_narrow_rate * WIDE_SWITCH_HYSTERESIS {
        best_wide_t
    } else {
        chosen_narrow
    }
}

/// Reorders a rooted tree into light-first DFS order (smallest subtrees first, heaviest child
/// last), mathematically bounding simultaneous live GDN fork slots to `<= floor(log2(T - 1)) <= 3`
/// for every tree with `T <= 16`.
pub(super) fn reorder_light_first_dfs(nodes: &[GrowNode]) -> AdaptiveSpecTree {
    let n = nodes.len();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in nodes.iter().enumerate().skip(1) {
        if let Some(p) = node.parent {
            children[p].push(i);
        }
    }
    let mut sub_size = vec![1usize; n];
    for i in (1..n).rev() {
        if let Some(p) = nodes[i].parent {
            sub_size[p] += sub_size[i];
        }
    }
    for ch in &mut children {
        ch.sort_by(|&a, &b| sub_size[a].cmp(&sub_size[b]).then_with(|| a.cmp(&b)));
    }

    let mut order = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(n);
    stack.push(0usize);
    while let Some(u) = stack.pop() {
        order.push(u);
        for &c in children[u].iter().rev() {
            stack.push(c);
        }
    }

    let mut old_to_new = vec![0usize; n];
    for (new_i, &old_i) in order.iter().enumerate() {
        old_to_new[old_i] = new_i;
    }

    let mut tokens = Vec::with_capacity(n);
    let mut parents = Vec::with_capacity(n);
    let mut meta = Vec::with_capacity(n);
    for &old_i in &order {
        let gn = &nodes[old_i];
        tokens.push(gn.token);
        let p_i8 = match gn.parent {
            None => -1i8,
            Some(old_p) => i8::try_from(old_to_new[old_p]).unwrap_or(0),
        };
        parents.push(p_i8);
        meta.push(TreeNodeMeta {
            draft_rank: gn.draft_rank,
            draft_dist: gn.draft_dist.clone(),
            source: gn.source,
        });
    }
    AdaptiveSpecTree {
        plan: SpecTreePlan::from_tree(tokens, parents),
        meta,
    }
}

#[inline]
pub(super) fn dflash_depth_bucket(slot: usize) -> u8 {
    match slot {
        0 => 0,
        1 => 1,
        2 | 3 => 2,
        _ => 3,
    }
}

#[inline]
pub(super) fn sam_match_bucket(match_len: usize) -> u8 {
    match match_len {
        0..=4 => 0,
        5..=7 => 1,
        8..=11 => 2,
        _ => 3,
    }
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn softmax_scaled_f64(scores: &[f32], inv_t: f64) -> Vec<f64> {
    let k = scores.len();
    if k == 0 {
        return Vec::new();
    }
    let max_v = scores
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return vec![1.0 / (k as f64); k];
    }
    let mut probs = vec![0.0_f64; k];
    let mut sum = 0.0_f64;
    for (p, &s) in probs.iter_mut().zip(scores) {
        if s.is_finite() {
            let e = (f64::from(s - max_v) * inv_t).exp();
            if e.is_finite() {
                *p = e;
                sum += e;
            }
        }
    }
    if sum > 0.0 && sum.is_finite() {
        for p in &mut probs {
            *p /= sum;
        }
    } else {
        probs.fill(1.0 / (k as f64));
    }
    probs
}

#[cfg(test)]
#[path = "spec_calibrator_tests.rs"]
mod tests;
