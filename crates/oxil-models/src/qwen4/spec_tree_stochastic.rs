//! Strictly `F_{j-1}`-measurable Pass-2 stochastic tree builder (`KL = 0`) and observed greedy /
//! exact Multi-Draft Leviathan tree verifiers for [`AdaptiveSpecTree`].

use std::collections::BinaryHeap;

use oxil_backend::TokenId;

use crate::ModelError;
use crate::qwen4::dflash_selector::SelectedDraftPath;
use crate::qwen4::mtp_sampled::{SparseDist, SplitMixRng};
use crate::qwen4::spec_calibrator::{EdgeObs, EdgeSource, VerifyBudget, prob_to_logit};
use crate::qwen4::spec_tree::TreeVerifyOutcome;
use crate::qwen4::spec_tree_builder::{
    AdaptiveSpecTree, FrontierItem, GrowNode, MAX_CHILDREN, MIN_SLOT_SCORE, dflash_depth_bucket,
    reorder_light_first_dfs, sam_match_bucket, single_root_tree, softmax_scaled_f64,
};

const STOCHASTIC_RESIDUAL_DISCOUNT: f64 = 0.70;

enum NextStochSlot {
    DFlash {
        q_dist: SparseDist,
        e_acc: f64,
        marginal: f64,
    },
    Sam {
        mb: u8,
        nsi: usize,
        tok: TokenId,
        p_sam: f64,
        marginal: f64,
    },
}

struct StochNodeState {
    depth: usize,
    db: u8,
    cand_ids: Vec<u32>,
    base_probs: Vec<f64>,
    rem_probs: Vec<f64>,
    df_drawn: usize,
    max_df: usize,
    sam_next: Option<(usize, usize, TokenId)>,
    sam_emitted: bool,
    cond_fail: f64,
    draft_count: usize,
    next_slot: Option<NextStochSlot>,
}

/// Strictly `F_{j-1}`-measurable Pass 2 stochastic builder: commits each popped slot BEFORE
/// drawing its token from exact `f64` [`SparseDist`], with zero retroactive truncation (`KL = 0`).
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
pub(super) fn build_stochastic_tree_unbiased(
    anchor: TokenId,
    draft: &SelectedDraftPath,
    sam_peek: Option<(usize, &[TokenId])>,
    budget: &VerifyBudget,
    temperature: f32,
    target_t: usize,
    depth_cap: usize,
    rng: &mut SplitMixRng,
) -> AdaptiveSpecTree {
    if target_t <= 1 {
        return single_root_tree(anchor);
    }
    let mut nodes = Vec::with_capacity(target_t);
    let mut states = Vec::with_capacity(target_t);

    nodes.push(GrowNode {
        token: anchor,
        parent: None,
        depth: 0,
        reach_prob: 1.0,
        draft_rank: 0,
        draft_dist: None,
        source: None,
        pending: Vec::new(),
        next_pending: 0,
    });
    let mut root_st = init_stoch_state(0, None, None, draft, sam_peek, temperature, depth_cap);
    prepare_next_stoch_slot(&mut root_st, budget);
    states.push(root_st);

    let mut heap = BinaryHeap::with_capacity(target_t * 2);
    push_stoch_frontier(&nodes, &states, 0, &mut heap);

    while nodes.len() < target_t {
        let Some(top) = heap.pop() else {
            break;
        };
        if !top.score.is_finite() || top.score < MIN_SLOT_SCORE {
            break;
        }
        let u = top.parent_idx;
        let Some(slot) = states[u].next_slot.take() else {
            continue;
        };
        let parent_reach = f64::from(nodes[u].reach_prob);
        let new_depth = states[u].depth + 1;
        let rank = u8::try_from(states[u].draft_count).unwrap_or(0);

        let (tok, child_df_cand, child_sam_idx, reach_f64, draft_dist, source) = match slot {
            NextStochSlot::DFlash {
                q_dist,
                e_acc,
                marginal,
            } => {
                let drawn_id = q_dist.sample(rng);
                let st = &mut states[u];
                let mut best_c: Option<usize> = None;
                let mut raw_q = 0.0_f64;
                for (c, &cid) in st.cand_ids.iter().enumerate() {
                    if cid == drawn_id {
                        if best_c.is_none() || st.base_probs[c] > raw_q {
                            best_c = Some(c);
                            raw_q = st.base_probs[c];
                        }
                        st.rem_probs[c] = 0.0;
                    }
                }
                let sam_hit = st
                    .sam_next
                    .filter(|&(_, _, s_tok)| s_tok.0 == drawn_id)
                    .map(|(_, nsi, _)| nsi);
                if sam_hit.is_some() {
                    st.sam_emitted = true;
                }
                st.df_drawn += 1;
                st.draft_count += 1;
                st.cond_fail = (st.cond_fail * (1.0 - e_acc)).max(0.0);
                let db = st.db;
                (
                    TokenId(drawn_id),
                    best_c,
                    sam_hit,
                    parent_reach * marginal,
                    Some(q_dist),
                    EdgeSource::DFlash {
                        depth_bucket: db,
                        raw_logit: prob_to_logit(raw_q as f32),
                    },
                )
            }
            NextStochSlot::Sam {
                mb,
                nsi,
                tok,
                p_sam,
                marginal,
            } => {
                let st = &mut states[u];
                st.sam_emitted = true;
                st.draft_count += 1;
                st.cond_fail = (st.cond_fail * (1.0 - p_sam)).max(0.0);
                (
                    tok,
                    None,
                    Some(nsi),
                    parent_reach * marginal,
                    None,
                    EdgeSource::Sam { match_bucket: mb },
                )
            }
        };

        let new_idx = nodes.len();
        nodes.push(GrowNode {
            token: tok,
            parent: Some(u),
            depth: new_depth,
            reach_prob: reach_f64 as f32,
            draft_rank: rank,
            draft_dist,
            source: Some(source),
            pending: Vec::new(),
            next_pending: 0,
        });

        prepare_next_stoch_slot(&mut states[u], budget);
        push_stoch_frontier(&nodes, &states, u, &mut heap);

        let mut child_st = init_stoch_state(
            new_depth,
            child_df_cand,
            child_sam_idx,
            draft,
            sam_peek,
            temperature,
            depth_cap,
        );
        prepare_next_stoch_slot(&mut child_st, budget);
        states.push(child_st);
        push_stoch_frontier(&nodes, &states, new_idx, &mut heap);
    }

    reorder_light_first_dfs(&nodes)
}

fn init_stoch_state(
    depth: usize,
    dflash_cand: Option<usize>,
    sam_idx: Option<usize>,
    draft: &SelectedDraftPath,
    sam_peek: Option<(usize, &[TokenId])>,
    temperature: f32,
    depth_cap: usize,
) -> StochNodeState {
    let sam_next = if depth < depth_cap {
        sam_peek.and_then(|(mlen, toks)| {
            let nsi = if depth == 0 { 0 } else { sam_idx? + 1 };
            toks.get(nsi).map(|&tok| (mlen, nsi, tok))
        })
    } else {
        None
    };
    let slots = draft.candidate_ids.len().min(draft.unary_logits.len());
    let k = draft.candidate_ids.first().map_or(0, Vec::len);
    let can_dflash =
        depth < depth_cap && k > 0 && depth < slots && (depth == 0 || dflash_cand.is_some());
    let (cand_ids, base_probs, rem_probs, max_df) = if can_dflash {
        let prev_c = dflash_cand.unwrap_or(0);
        let row_base = (depth * k + prev_c) * k;
        let mut row_scores = vec![0.0_f32; k];
        for (c, score) in row_scores.iter_mut().enumerate() {
            *score = draft.unary_logits[depth][c] + draft.pair_scores[row_base + c];
        }
        let probs_f64 = softmax_scaled_f64(&row_scores, 1.0 / f64::from(temperature.max(1e-5)));
        let mdf = if sam_next.is_some() { 3 } else { MAX_CHILDREN };
        (
            draft.candidate_ids[depth].clone(),
            probs_f64.clone(),
            probs_f64,
            mdf,
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new(), 0)
    };
    StochNodeState {
        depth,
        db: dflash_depth_bucket(depth),
        cand_ids,
        base_probs,
        rem_probs,
        df_drawn: 0,
        max_df,
        sam_next,
        sam_emitted: false,
        cond_fail: 1.0,
        draft_count: 0,
        next_slot: None,
    }
}

#[allow(clippy::cast_possible_truncation)]
fn prepare_next_stoch_slot(st: &mut StochNodeState, budget: &VerifyBudget) {
    st.next_slot = None;
    if st.draft_count >= MAX_CHILDREN || st.cond_fail < 0.02 {
        return;
    }
    if st.df_drawn < st.max_df && !st.rem_probs.is_empty() {
        let rem_sum: f64 = st
            .rem_probs
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .sum();
        if rem_sum >= 0.02
            && let Some(q_dist) = SparseDist::from_f64_pairs(&st.cand_ids, &st.rem_probs)
        {
            let mut e_acc = 0.0_f64;
            for (c, &rp) in st.rem_probs.iter().enumerate() {
                if !rp.is_finite() || rp <= 0.0 {
                    continue;
                }
                let q_c = rp / rem_sum;
                let base_acc = f64::from(budget.predict_dflash(st.db, st.base_probs[c] as f32));
                let step_acc = if st.df_drawn == 0 {
                    base_acc
                } else {
                    (base_acc * STOCHASTIC_RESIDUAL_DISCOUNT).clamp(0.01, 0.90)
                };
                e_acc += q_c * step_acc;
            }
            let e_acc = e_acc.clamp(0.005, 0.995);
            st.next_slot = Some(NextStochSlot::DFlash {
                q_dist,
                e_acc,
                marginal: st.cond_fail * e_acc,
            });
            return;
        }
    }
    if let Some((mlen, nsi, sam_tok)) = st.sam_next
        && !st.sam_emitted
    {
        let mb = sam_match_bucket(mlen);
        let p_sam = f64::from(budget.predict_sam(mb));
        let marginal = st.cond_fail * p_sam;
        if marginal >= 0.015 {
            st.next_slot = Some(NextStochSlot::Sam {
                mb,
                nsi,
                tok: sam_tok,
                p_sam,
                marginal,
            });
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
fn push_stoch_frontier(
    nodes: &[GrowNode],
    states: &[StochNodeState],
    idx: usize,
    heap: &mut BinaryHeap<FrontierItem>,
) {
    if let Some(ref slot) = states[idx].next_slot {
        let marginal = match slot {
            NextStochSlot::DFlash { marginal, .. } | NextStochSlot::Sam { marginal, .. } => {
                *marginal
            }
        };
        let score = (f64::from(nodes[idx].reach_prob) * marginal) as f32;
        if score.is_finite() && score >= MIN_SLOT_SCORE {
            heap.push(FrontierItem {
                score,
                parent_idx: idx,
                child_slot: states[idx].draft_count,
            });
        }
    }
}

/// Verifies an arbitrary speculative tree in greedy mode AND records exact Bernoulli edge labels
/// for every child of every reached node to feed [`VerifyBudget::observe_step`].
pub(super) fn verify_greedy_tree_observed(
    tree: &AdaptiveSpecTree,
    target_argmax: &[i32],
) -> Result<(TreeVerifyOutcome, Vec<EdgeObs>), ModelError> {
    let plan = &tree.plan;
    if plan.tokens.is_empty()
        || plan.parents.len() != plan.tokens.len()
        || tree.meta.len() != plan.tokens.len()
        || target_argmax.len() < plan.tokens.len()
    {
        return Err(ModelError::InvalidShape(
            "adaptive greedy tree length mismatch".into(),
        ));
    }
    let to_tok = |raw: i32| -> Result<TokenId, ModelError> {
        u32::try_from(raw)
            .map(TokenId)
            .map_err(|_| ModelError::InvalidShape("negative target argmax id".into()))
    };

    let mut node_indices = Vec::with_capacity(plan.tokens.len());
    let mut accepted_tokens = Vec::with_capacity(plan.tokens.len().saturating_sub(1));
    let mut obs = Vec::with_capacity(plan.tokens.len());
    node_indices.push(0);

    let mut u = 0usize;
    let mut used_alt = false;
    loop {
        let pred = to_tok(target_argmax[u])?;
        let u_i8 = i8::try_from(u).unwrap_or(-1);
        let mut matched: Option<usize> = None;
        for c in (u + 1)..plan.tokens.len() {
            if plan.parents[c] != u_i8 {
                continue;
            }
            let hit = plan.tokens[c] == pred;
            if let Some(src) = tree.meta[c].source {
                obs.push(EdgeObs {
                    source: src,
                    prob_y: if hit { 1.0 } else { 0.0 },
                });
            }
            if hit && matched.is_none() {
                matched = Some(c);
            }
        }
        if let Some(c) = matched {
            if c != u + 1 {
                used_alt = true;
            }
            u = c;
            node_indices.push(u);
            accepted_tokens.push(pred);
            continue;
        }
        return Ok((
            TreeVerifyOutcome {
                node_indices,
                accepted_tokens,
                bonus_or_fix: pred,
                used_alt,
            },
            obs,
        ));
    }
}

/// Exact zero-bias Multi-Draft Leviathan verification over an arbitrary speculative tree (`KL = 0`).
pub(super) fn verify_stochastic_tree(
    tree: &AdaptiveSpecTree,
    target_dists: &[SparseDist],
    rng: &mut SplitMixRng,
) -> Result<(TreeVerifyOutcome, Vec<EdgeObs>), ModelError> {
    let plan = &tree.plan;
    if plan.tokens.is_empty()
        || plan.parents.len() != plan.tokens.len()
        || tree.meta.len() != plan.tokens.len()
        || target_dists.len() < plan.tokens.len()
    {
        return Err(ModelError::InvalidShape(
            "adaptive stochastic tree length mismatch".into(),
        ));
    }

    let mut node_indices = Vec::with_capacity(plan.tokens.len());
    let mut accepted_tokens = Vec::with_capacity(plan.tokens.len().saturating_sub(1));
    let mut obs = Vec::with_capacity(plan.tokens.len());
    node_indices.push(0);

    let mut u = 0usize;
    let mut used_alt = false;
    let mut child_buf = Vec::with_capacity(MAX_CHILDREN);

    loop {
        child_buf.clear();
        let u_i8 = i8::try_from(u).unwrap_or(-1);
        for (c, &p) in plan.parents.iter().enumerate().skip(u + 1) {
            if p == u_i8 {
                child_buf.push(c);
            }
        }
        if child_buf.is_empty() {
            let bonus = TokenId(target_dists[u].sample(rng));
            return Ok((
                TreeVerifyOutcome {
                    node_indices,
                    accepted_tokens,
                    bonus_or_fix: bonus,
                    used_alt,
                },
                obs,
            ));
        }
        child_buf.sort_by_key(|&c| tree.meta[c].draft_rank);

        let mut cur_r = target_dists[u].clone();
        let mut accepted_child: Option<usize> = None;

        for (step_j, &c) in child_buf.iter().enumerate() {
            let tok = plan.tokens[c];
            let p_t = cur_r.prob(tok.0);
            let meta = &tree.meta[c];

            let (accepted, rb_y) = if let Some(ref q) = meta.draft_dist {
                let q_t = q.prob(tok.0);
                if q_t <= 0.0 {
                    (false, 0.0_f32)
                } else {
                    #[allow(clippy::cast_possible_truncation)]
                    let y = (p_t / q_t).clamp(0.0, 1.0) as f32;
                    let hit = p_t > 0.0 && (p_t >= q_t || rng.next_unit() * q_t < p_t);
                    (hit, y)
                }
            } else {
                #[allow(clippy::cast_possible_truncation)]
                let y = p_t.clamp(0.0, 1.0) as f32;
                let hit = p_t > 0.0 && (p_t >= 1.0 - 1e-12 || rng.next_unit() < p_t);
                (hit, y)
            };

            if let Some(src) = meta.source
                && (step_j == 0 || matches!(src, EdgeSource::Sam { .. }))
            {
                obs.push(EdgeObs {
                    source: src,
                    prob_y: rb_y,
                });
            }

            if accepted {
                accepted_child = Some(c);
                break;
            }

            let next_r = if let Some(ref q) = meta.draft_dist {
                cur_r.residual_against(q)
            } else {
                cur_r.excluding_token(tok.0)
            };
            if let Some(nr) = next_r {
                cur_r = nr;
            } else {
                if p_t > 0.0 {
                    accepted_child = Some(c);
                }
                break;
            }
        }

        if let Some(c) = accepted_child {
            if c != u + 1 {
                used_alt = true;
            }
            u = c;
            node_indices.push(u);
            accepted_tokens.push(plan.tokens[u]);
        } else {
            let fix = TokenId(cur_r.sample(rng));
            return Ok((
                TreeVerifyOutcome {
                    node_indices,
                    accepted_tokens,
                    bonus_or_fix: fix,
                    used_alt,
                },
                obs,
            ));
        }
    }
}
