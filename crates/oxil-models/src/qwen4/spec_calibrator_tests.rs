#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::collections::HashSet;

use oxil_backend::{ComputeBackend, TensorShape, TokenId, require_metal_backend};

use super::*;
use crate::qwen4::dflash_selector::walk_lattice;
use crate::qwen4::mtp_sampled::MtpSampleConfig;
use crate::qwen4::spec_calibrator::{
    EdgeObs, EdgeSource, StepCosts, VerifyBudget, prob_to_logit, sigmoid_f64,
};
use crate::qwen4::spec_tree_stochastic::verify_stochastic_tree;

/// Exact replica of `build_qwen4_tree_meta`'s GDN fork-slot allocator in `oxil_qwen4.mm`.
/// Returns the peak number of simultaneously occupied `tg_saved` slots.
fn measure_peak_gdn_slots(parents: &[i8]) -> Result<usize, String> {
    let l = parents.len();
    if !(1..=16).contains(&l) || parents[0] != -1 {
        return Err(format!("invalid tree len={l}"));
    }
    let mut rem_ch = vec![0usize; l];
    for (i, &p_raw) in parents.iter().enumerate().skip(1) {
        let pu = usize::try_from(p_raw).map_err(|_| format!("negative parent at {i}"))?;
        if pu >= i {
            return Err(format!("parent {pu} >= {i}"));
        }
        rem_ch[pu] += 1;
    }
    let mut slot_of = vec![-1i8; l];
    let mut slot_busy = [false; 8];
    let mut peak = 0usize;
    for i in 0..l {
        if i > 0 {
            let pu = usize::try_from(parents[i]).map_err(|_| format!("negative parent at {i}"))?;
            if pu != i - 1 && slot_of[pu] < 0 {
                return Err(format!("missing saved slot for parent {pu} at {i}"));
            }
            rem_ch[pu] -= 1;
            if rem_ch[pu] == 0 && slot_of[pu] >= 0 {
                slot_busy[slot_of[pu] as usize] = false;
                slot_of[pu] = -1;
            }
        }
        let next_not_child = i + 1 >= l || usize::try_from(parents[i + 1]).ok() != Some(i);
        let need_save = rem_ch[i] >= 2 || (rem_ch[i] == 1 && next_not_child);
        if need_save {
            let chosen = slot_busy
                .iter()
                .position(|&b| !b)
                .ok_or_else(|| "no free GDN slot".to_string())?;
            slot_busy[chosen] = true;
            slot_of[i] = chosen as i8;
            let live = slot_busy.iter().filter(|&&b| b).count();
            peak = peak.max(live);
        }
    }
    Ok(peak)
}

fn make_grow_nodes(parents: &[Option<usize>]) -> Vec<GrowNode> {
    parents
        .iter()
        .enumerate()
        .map(|(i, &p)| GrowNode {
            token: TokenId(100 + i as u32),
            parent: p,
            depth: 0,
            reach_prob: 0.5,
            draft_rank: 0,
            draft_dist: None,
            source: None,
            pending: Vec::new(),
            next_pending: 0,
        })
        .collect()
}

#[test]
fn light_first_dfs_guarantees_at_most_3_gdn_slots_on_all_l16_trees() -> Result<(), String> {
    // 1. Worst-case complete binary tree of 15 nodes and 16 nodes.
    let bin16: Vec<Option<usize>> = (0..16)
        .map(|i| if i == 0 { None } else { Some((i - 1) / 2) })
        .collect();
    let reordered = reorder_light_first_dfs(&make_grow_nodes(&bin16));
    let peak = measure_peak_gdn_slots(&reordered.plan.parents)?;
    assert!(
        peak <= 3,
        "complete binary L=16 tree exceeded 3 slots: {peak}"
    );

    // 2. 500 randomized arbitrary trees of size L in 2..=16.
    let mut rng = SplitMixRng::from_seed(Some(0xDEAD_BEEF_1234_5678));
    for _ in 0..500 {
        let n = 2 + ((rng.next_unit() * 15.0) as usize).min(14);
        let mut parents = Vec::with_capacity(n);
        parents.push(None);
        for i in 1..n {
            let p = ((rng.next_unit() * (i as f64)) as usize).min(i - 1);
            parents.push(Some(p));
        }
        let tree = reorder_light_first_dfs(&make_grow_nodes(&parents));
        assert_eq!(tree.plan.tokens.len(), n);
        let p = measure_peak_gdn_slots(&tree.plan.parents)?;
        assert!(p <= 3, "random tree size={n} needed {p} > 3 live GDN slots");
    }
    Ok(())
}

#[test]
fn verify_budget_newton_calibrates_and_is_nan_safe() {
    let mut budget = VerifyBudget::new(false);
    // Feed 160 observations from a strongly overconfident drafter (true p = sigmoid(0.5*x - 1.2)).
    let mut rng = SplitMixRng::from_seed(Some(77));
    for _ in 0..20 {
        let mut batch = Vec::new();
        for _ in 0..8 {
            let raw_p = 0.05 + 0.90 * (rng.next_unit() as f32);
            let x = prob_to_logit(raw_p);
            let true_p = sigmoid_f64(0.5 * f64::from(x) - 1.2) as f32;
            batch.push(EdgeObs {
                source: EdgeSource::DFlash {
                    depth_bucket: 0,
                    raw_logit: x,
                },
                prob_y: true_p,
            });
        }
        budget.observe_step(&batch);
    }
    let pred_mid = budget.predict_dflash(0, 0.5);
    let true_mid = sigmoid_f64(-1.2) as f32;
    assert!(
        (pred_mid - true_mid).abs() < 0.08,
        "expected calibrated pred near {true_mid:.3}, got {pred_mid:.3}"
    );

    // Extreme all-zero labels + extreme logits must remain finite and clamped.
    let mut extreme = VerifyBudget::new(true);
    let zeros = vec![
        EdgeObs {
            source: EdgeSource::DFlash {
                depth_bucket: 3,
                raw_logit: 1e6,
            },
            prob_y: 0.0,
        };
        20
    ];
    for _ in 0..10 {
        extreme.observe_step(&zeros);
    }
    let p_ext = extreme.predict_dflash(3, 0.9999);
    assert!(p_ext.is_finite() && (0.005..=0.995).contains(&p_ext));
}

#[test]
fn adaptive_tree_stays_linear_on_confident_code_and_expands_on_branch_or_sam() {
    let k = 4;
    let slots = 7;
    let cand_ids: Vec<Vec<u32>> = (0..slots)
        .map(|s| (0..k).map(|c| 100 + (s * 10 + c) as u32).collect())
        .collect();
    let pair = vec![0.0_f32; slots * k * k];
    let budget = VerifyBudget::new(false);
    let costs = StepCosts::new();

    // 1. Confident linear lattice -> stays pure linear L=8 (0 forks, zero overhead).
    let confident_u = vec![vec![6.0, 0.0, -2.0, -4.0]; slots];
    let draft_conf = walk_lattice(TokenId(1), &cand_ids, &confident_u, &pair, 0.0, &[]);
    let t_conf = build_adaptive_spec_tree(
        TokenId(1),
        &draft_conf,
        None,
        &budget,
        &costs,
        0.0,
        16,
        15,
        None,
    );
    assert!(
        !t_conf.plan.has_fork(),
        "confident chain should stay linear"
    );
    assert_eq!(t_conf.plan.tokens.len(), 8);

    // 2. Uncertain split at root (45/40/10) with confident continuations -> forks & expands > 8!
    let mut split_u = vec![vec![5.5, 0.0, -2.0, -4.0]; slots];
    split_u[0] = vec![2.2, 2.1, 0.2, -3.0];
    let draft_split = walk_lattice(TokenId(1), &cand_ids, &split_u, &pair, 0.0, &[]);
    let t_split = build_adaptive_spec_tree(
        TokenId(1),
        &draft_split,
        None,
        &budget,
        &costs,
        0.0,
        16,
        15,
        None,
    );
    assert!(t_split.plan.has_fork(), "split root should branch");
    assert!(
        t_split.plan.tokens.len() > 8,
        "split root with strong continuations should expand past 8, got {}",
        t_split.plan.tokens.len()
    );
    assert!(measure_peak_gdn_slots(&t_split.plan.parents).is_ok_and(|p| p <= 3));

    // 3. Confident DFlash2 + agreeing 12-token SAM continuation -> chains past depth 7 up to L=16!
    let mut sam_chain: Vec<TokenId> = draft_conf.tokens.clone();
    for extra in 0..8u32 {
        sam_chain.push(TokenId(500 + extra));
    }
    let t_sam = build_adaptive_spec_tree(
        TokenId(1),
        &draft_conf,
        Some((12, &sam_chain)),
        &budget,
        &costs,
        0.0,
        16,
        15,
        None,
    );
    assert!(
        t_sam.plan.tokens.len() >= 12,
        "agreeing SAM chain should extend past DFlash2 depth 7, got {}",
        t_sam.plan.tokens.len()
    );
    assert!(t_sam.plan.tokens.contains(&TokenId(500)));

    // 4. Disagreeing SAM sibling merges with strictly distinct sibling IDs!
    let sam_alt: Vec<TokenId> = (700u32..710).map(TokenId).collect();
    let t_alt = build_adaptive_spec_tree(
        TokenId(1),
        &draft_split,
        Some((10, &sam_alt)),
        &budget,
        &costs,
        0.0,
        16,
        15,
        None,
    );
    let root_children: Vec<u32> = (1..t_alt.plan.tokens.len())
        .filter(|&i| t_alt.plan.parents[i] == 0)
        .map(|i| t_alt.plan.tokens[i].0)
        .collect();
    let unique: HashSet<u32> = root_children.iter().copied().collect();
    assert_eq!(
        root_children.len(),
        unique.len(),
        "duplicate siblings at root!"
    );
}

#[test]
fn stochastic_multi_child_tree_verification_is_exact_zero_bias()
-> Result<(), Box<dyn std::error::Error>> {
    // Target P over vocab {0..6} deliberately mismatched from draft Q!
    let ids = [0u32, 1, 2, 3, 4, 5];
    let target_p = [0.28_f32, 0.22, 0.19, 0.14, 0.10, 0.07];
    let draft_q = [0.12_f32, 0.36, 0.08, 0.26, 0.12, 0.06];
    let target_dist = SparseDist::from_pairs(&ids, &target_p);
    let leaf_dist = SparseDist::from_pairs(&[99u32], &[1.0]);
    let target_dists = vec![
        target_dist,
        leaf_dist.clone(),
        leaf_dist.clone(),
        leaf_dist.clone(),
        leaf_dist,
    ];

    let mut rng = SplitMixRng::from_seed(Some(20_261_217));
    let trials = 200_000usize;
    let mut counts = [0usize; 6];
    let mut accepted_any = 0usize;
    let mut accepted_single_leviathan = 0usize;

    for _ in 0..trials {
        // Draft 3 without-replacement DFlash2 children + 1 deterministic SAM sibling (token 5 if unseen).
        let mut rem = draft_q;
        let mut rem_sum = 1.0_f32;
        let mut tree_tokens = vec![TokenId(999)];
        let mut tree_parents = vec![-1i8];
        let mut tree_meta = vec![TreeNodeMeta {
            draft_rank: 0,
            draft_dist: None,
            source: None,
        }];
        let mut seen = [false; 6];

        for rank in 0..3u8 {
            let inv = 1.0 / rem_sum;
            let q_vec: Vec<f32> = rem.iter().map(|&p| p * inv).collect();
            let u = rng.next_unit();
            let mut cdf = 0.0_f64;
            let mut chosen = 5usize;
            for (c, &p) in q_vec.iter().enumerate() {
                cdf += f64::from(p);
                if u <= cdf && p > 0.0 {
                    chosen = c;
                    break;
                }
            }
            seen[chosen] = true;
            rem_sum -= rem[chosen];
            rem[chosen] = 0.0;
            tree_tokens.push(TokenId(ids[chosen]));
            tree_parents.push(0);
            tree_meta.push(TreeNodeMeta {
                draft_rank: rank,
                draft_dist: Some(SparseDist::from_pairs(&ids, &q_vec)),
                source: None,
            });
        }
        // Add a deterministic SAM sibling (first unpicked token, point-mass `draft_dist = None`).
        if let Some(sam_c) = (0..6).find(|&c| !seen[c]) {
            tree_tokens.push(TokenId(ids[sam_c]));
            tree_parents.push(0);
            tree_meta.push(TreeNodeMeta {
                draft_rank: 3,
                draft_dist: None,
                source: None,
            });
        }

        // Permute sibling order (simulating light-first DFS reversing child indices!) to verify
        // `draft_rank` restores exact SpecInfer testing order!
        if tree_tokens.len() == 5 {
            tree_tokens.swap(1, 4);
            tree_meta.swap(1, 4);
            tree_tokens.swap(2, 3);
            tree_meta.swap(2, 3);
        }

        let tree = AdaptiveSpecTree {
            plan: SpecTreePlan::from_tree(tree_tokens, tree_parents),
            meta: tree_meta,
        };
        let (out, _) = verify_stochastic_tree(&tree, &target_dists, &mut rng)?;
        let emitted = if let Some(&tok) = out.accepted_tokens.first() {
            accepted_any += 1;
            if out.node_indices.get(1).copied() == Some(4) {
                accepted_single_leviathan += 1;
            }
            tok.0 as usize
        } else {
            out.bonus_or_fix.0 as usize
        };
        counts[emitted] += 1;
    }

    let mut max_err = 0.0_f64;
    for (i, &expected) in target_p.iter().enumerate() {
        let emp = (counts[i] as f64) / (trials as f64);
        let err = (emp - f64::from(expected)).abs();
        max_err = max_err.max(err);
    }
    assert!(
        max_err < 0.005,
        "stochastic multi-child tree biased! max_err={max_err:.5}, counts={counts:?}"
    );
    let multi_acc = (accepted_any as f64) / (trials as f64);
    let single_acc = (accepted_single_leviathan as f64) / (trials as f64);
    assert!(
        multi_acc > single_acc + 0.15,
        "multi-child should strictly boost acceptance over single-draft Leviathan: {multi_acc:.3} vs {single_acc:.3}"
    );
    Ok(())
}

#[test]
#[allow(clippy::float_cmp, reason = "Greedy probabilities are exactly 0 or 1")]
fn presence_penalty_in_tree_never_leaks_across_sibling_branches()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = require_metal_backend!();
    // Tree: 0 (anchor=10) -> 1 (tok=2) -> 2 (tok=3); and sibling 3 (tok=4, parent=0).
    // Logits identical at every row: token 2 has logit 10.0, token 5 has logit 9.0.
    // With presence_penalty = 2.0:
    //   - Row 1 (path 0->1, seen={10, 2}): tok 2 becomes 8.0 < tok 5 (9.0) -> argmax = 5!
    //   - Row 3 (path 0->3, seen={10, 4}): tok 2 is NOT an ancestor of 3 -> argmax MUST stay 2!
    let tokens = [TokenId(10), TokenId(2), TokenId(3), TokenId(4)];
    let parents = [-1i8, 0, 1, 0];
    let mut flat = vec![0.0_f32; 4 * 8];
    for r in 0..4 {
        flat[r * 8 + 2] = 10.0;
        flat[r * 8 + 5] = 9.0;
    }
    let logits = backend.tensor_from_f32(&flat, &TensorShape::new(vec![1, 4, 8]))?;
    let cfg = MtpSampleConfig {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        seed: Some(1),
        presence_penalty: 2.0,
    };
    let base_seen = HashSet::from([10u32]);
    let dists = SparseDist::from_tensor_rows_tree_penalized(
        &backend,
        &logits,
        &tokens,
        &parents,
        cfg,
        Some(&base_seen),
    )?;
    assert_eq!(dists[0].prob(2), 1.0, "root should pick 2");
    assert_eq!(dists[1].prob(5), 1.0, "branch 1 should penalize ancestor 2");
    assert_eq!(
        dists[2].prob(5),
        1.0,
        "branch 1 child should penalize ancestor 2"
    );
    assert_eq!(
        dists[3].prob(2),
        1.0,
        "sibling branch 3 must NOT penalize unrelated branch-1 token 2!"
    );
    Ok(())
}

#[test]
fn end_to_end_adaptive_stochastic_tree_builder_is_exact_zero_bias()
-> Result<(), Box<dyn std::error::Error>> {
    // Mismatched 2-slot lattice where slot 0 has Q = [0.55, 0.25, 0.15, 0.05] vs target
    // P = [0.20, 0.45, 0.25, 0.10], plus SAM token 2 -> exercises Pass-1 target_t, Pass-2 heap
    // competition across depths 1 & 2, `< 0.008` cutoff, and light-first DFS permutation!
    let k = 4;
    let slots = 3;
    let cand_ids = vec![vec![0u32, 1, 2, 3]; slots];
    let unary = vec![
        vec![0.55_f32.ln(), 0.25_f32.ln(), 0.15_f32.ln(), 0.05_f32.ln()],
        vec![0.40_f32.ln(), 0.30_f32.ln(), 0.20_f32.ln(), 0.10_f32.ln()],
        vec![0.50_f32.ln(), 0.25_f32.ln(), 0.15_f32.ln(), 0.10_f32.ln()],
    ];
    // Asymmetric pair_scores so child 0's realized draw strongly changes descendant continuations!
    let mut pair = vec![0.0_f32; slots * k * k];
    pair[k * k] = 3.0; // slot 1 favored after prev=0
    pair[(k + 1) * k + 1] = -2.0; // slot 1 weak after prev=1
    let draft = walk_lattice(TokenId(99), &cand_ids, &unary, &pair, 1.0, &[0.1, 0.2, 0.3]);

    let target_p0 = [0.20_f32, 0.45, 0.25, 0.10];
    let dist0 = SparseDist::from_pairs(&[0, 1, 2, 3], &target_p0);
    let dist_leaf = SparseDist::from_pairs(&[77], &[1.0]);
    let sam_toks = [TokenId(2), TokenId(1), TokenId(0)];
    let budget = VerifyBudget::new(true);
    let costs = StepCosts::new();

    let mut rng = SplitMixRng::from_seed(Some(98_765_432));
    let trials = 120_000usize;
    let mut counts = [0usize; 4];

    for _ in 0..trials {
        let tree = build_adaptive_spec_tree(
            TokenId(99),
            &draft,
            Some((6, &sam_toks)),
            &budget,
            &costs,
            1.0,
            10,
            3,
            Some(&mut rng),
        );
        let mut target_dists = vec![dist_leaf.clone(); tree.plan.tokens.len()];
        target_dists[0] = dist0.clone();
        let (out, _) = verify_stochastic_tree(&tree, &target_dists, &mut rng)?;
        let tok0 = out
            .accepted_tokens
            .first()
            .copied()
            .unwrap_or(out.bonus_or_fix);
        counts[tok0.0 as usize] += 1;
    }

    let mut max_err = 0.0_f64;
    for (i, &exp_p) in target_p0.iter().enumerate() {
        let emp = (counts[i] as f64) / (trials as f64);
        max_err = max_err.max((emp - f64::from(exp_p)).abs());
    }
    assert!(
        max_err < 0.005,
        "end-to-end build_adaptive_spec_tree + verify_stochastic_tree biased! max_err={max_err:.5}, counts={counts:?}"
    );
    Ok(())
}

#[test]
fn step_costs_fast_gpu_and_nan_guards_hold() {
    // Step 1 runs a wide L=12 tree on M4 Max in 18 ms: narrow must immediately scale below wide!
    let mut costs = StepCosts::new();
    costs.observe_verify(12, 18.0);
    assert!(
        costs.cost_ms(8) < costs.cost_ms(12),
        "wide-first on fast GPU locked out narrow: c8={:.2} vs c12={:.2}",
        costs.cost_ms(8),
        costs.cost_ms(12)
    );
    // Growing KV context raises narrow to 28 ms while wide had old 18 ms: floor keeps wide > narrow!
    for _ in 0..10 {
        costs.observe_verify(8, 28.0);
    }
    assert!(costs.cost_ms(12) > costs.cost_ms(8));

    // NaN observations and NaN/-Inf draft logits must never poison VerifyBudget or tree builder.
    let mut budget = VerifyBudget::new(true);
    budget.observe_step(&[
        EdgeObs {
            source: EdgeSource::DFlash {
                depth_bucket: 0,
                raw_logit: f32::NAN,
            },
            prob_y: f32::NAN,
        },
        EdgeObs {
            source: EdgeSource::Sam { match_bucket: 1 },
            prob_y: f32::NAN,
        },
    ]);
    assert!(budget.predict_dflash(0, f32::NAN).is_finite());
    assert!(budget.predict_sam(1).is_finite());

    let cand_ids = vec![vec![10, 20]; 2];
    let bad_unary = vec![vec![f32::NEG_INFINITY, f32::NAN]; 2];
    let pair = vec![0.0_f32; 8];
    let bad_draft = walk_lattice(TokenId(1), &cand_ids, &bad_unary, &pair, 1.0, &[0.5, 0.5]);
    let mut rng = SplitMixRng::from_seed(Some(42));
    let t = build_adaptive_spec_tree(
        TokenId(1),
        &bad_draft,
        None,
        &budget,
        &costs,
        1.0,
        12,
        4,
        Some(&mut rng),
    );
    assert_eq!(t.plan.tokens.first().copied(), Some(TokenId(1)));
}
