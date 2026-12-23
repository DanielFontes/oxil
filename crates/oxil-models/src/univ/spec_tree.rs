//! Universal Direct Metal 4 adaptive `L <= 16` speculative tree (`DFlash2` + `SAM`),
//! heaviest-first preorder layout (zero KV compaction on trunk hits), and exact greedy +
//! zero-bias (`KL = 0.0`) lazy Multi-Draft Leviathan verifiers.

use std::collections::HashSet;

use crate::qwen4::prompt_lookup::{MAX_SEED_TOKENS, SuffixLookup};
use crate::univ::sample::{argmax_penalized, build_filtered_probs};
use crate::univ::spec_calibrator::UnivEdgeSource::{self, DFlash, Sam};
use crate::univ::spec_calibrator::{
    UnivEdgeObs, UnivStepCosts, UnivVerifyBudget, prob_to_logit, sigmoid_f64,
    univ_dflash_depth_bucket, univ_sam_match_bucket,
};
use crate::{ModelError, SplitMix64};

/// Maximum nodes in one Universal speculative tree (root + `<= 15` drafts).
pub const MAX_TREE_NODES: usize = 16;
/// Maximum direct children per tree node (`DFlash2` + optional `SAM` sibling).
pub const MAX_CHILDREN: usize = 4;
/// Minimum expected reach probability required to admit a speculative tree slot.
pub const MIN_SLOT_SCORE: f32 = 0.008;

type SparseDist = Vec<(u32, f64)>;
type RawNode = (u32, i8, f32, u8, Option<SparseDist>, Option<UnivEdgeSource>);

/// Rust mirror of GPU `S x K x K` (`S <= 15`, `K <= 16`) bilinear `DFlash2` candidate lattice.
#[derive(Debug, Clone)]
pub struct UnivDraftLattice {
    /// Flattened `[n_slots * k_cand]` candidate token IDs per proposal slot.
    pub cand_ids: Vec<u32>,
    /// Flattened `[n_slots * k_cand]` unary scores (raw logits from GPU `univ_df_topk16_s2`).
    pub cand_probs: Vec<f32>,
    /// Flattened `[n_slots * k_cand * k_cand]` bilinear transition scores (empty if `k_cand <= 1`).
    pub pair_scores: Vec<f32>,
    /// Number of proposal slots `S` (`<= 15`).
    pub n_slots: usize,
    /// Candidates per slot `K` (`<= 16`, or `1` without a bilinear selector).
    pub k_cand: usize,
}

impl UnivDraftLattice {
    /// Wraps a top-1 linear draft sequence (`k_cand = 1`, or empty when `tokens` is empty).
    #[must_use]
    pub fn linear_fallback(tokens: &[u32]) -> Self {
        let n = tokens.len().min(MAX_TREE_NODES - 1);
        Self {
            cand_ids: tokens[..n].to_vec(),
            cand_probs: vec![1.0986; n],
            pair_scores: Vec::new(),
            n_slots: n,
            k_cand: usize::from(n > 0),
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn slot_row(&self, slot: usize, prev_c: usize, temp: f32) -> Option<(&[u32], Vec<f64>)> {
        let k = self.k_cand;
        if k == 0 || slot >= self.n_slots {
            return None;
        }
        let (st, en) = (slot * k, (slot + 1) * k);
        let (ids, u) = (self.cand_ids.get(st..en)?, self.cand_probs.get(st..en)?);
        if k == 1 {
            let z = f64::from(if u[0].is_finite() { u[0] } else { 0.0 });
            return Some((ids, vec![sigmoid_f64(z)]));
        }
        let pairs = self.pair_scores.get((st + prev_c.min(k - 1)) * k..);
        let inv_t = f64::from(if temp > 0.0 { temp.max(1e-5) } else { 1.0 }).recip();
        let (mut probs, mut mv, mut sum) = (vec![0.0_f64; k], f64::NEG_INFINITY, 0.0_f64);
        for (c, dst) in probs.iter_mut().enumerate() {
            let pv = pairs.and_then(|r| r.get(c)).copied().unwrap_or(0.0);
            *dst = f64::from(u[c] + if pv.is_finite() { pv } else { 0.0 });
            mv = if dst.is_finite() && *dst > mv {
                *dst
            } else {
                mv
            };
        }
        for p in &mut probs {
            let ok = p.is_finite() && mv.is_finite();
            let e = if ok { ((*p - mv) * inv_t).exp() } else { 0.0 };
            *p = if e.is_finite() { e } else { 0.0 };
            sum += *p;
        }
        let (ok, unif) = (sum > 0.0 && sum.is_finite(), 1.0 / (k as f64));
        for p in &mut probs {
            *p = if ok { *p / sum } else { unif };
        }
        Some((ids, probs))
    }
}

/// Flat speculative tree plan (`1 <= L <= 16`) in **heaviest-first preorder** layout so
/// likeliest-trunk hits satisfy `commit_indices[i] == i` (zero GPU KV compaction).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnivSpecTreePlan {
    /// Tree node token IDs (`tokens[0]` = verified anchor token).
    pub tokens: Vec<u32>,
    /// Topological parent indices (`parents[0] == -1`, `0 <= parents[i] < i` for `i >= 1`).
    pub parents: Vec<i8>,
}

impl UnivSpecTreePlan {
    /// Creates a linear chain plan (`parents = [-1, 0, 1, ..., len - 2]`).
    #[must_use]
    pub fn linear(tokens: Vec<u32>) -> Self {
        let parents = (0..tokens.len())
            .map(|i| i8::try_from(i).map_or(127, |v| v - 1))
            .collect();
        Self { tokens, parents }
    }

    /// Length of the contiguous heaviest trunk starting at root `0` (`parents[i] == i - 1`).
    #[must_use]
    pub fn trunk_len(&self) -> usize {
        let mut len = usize::from(!self.tokens.is_empty());
        while len > 0 && self.parents.get(len).copied() == i8::try_from(len - 1).ok() {
            len += 1;
        }
        len
    }

    /// Returns `true` iff at least one branch fork exists.
    #[must_use]
    pub fn has_fork(&self) -> bool {
        self.trunk_len() < self.tokens.len()
    }
}

/// Per-node verification and calibration metadata aligned 1:1 with [`UnivSpecTreePlan::tokens`].
#[derive(Debug, Clone)]
pub(crate) struct UnivTreeNodeMeta {
    pub(crate) draft_rank: u8,
    pub(crate) draft_dist: Option<SparseDist>,
    pub(crate) source: Option<UnivEdgeSource>,
}

/// Built adaptive speculative tree (`L <= 16`) plus aligned per-node metadata.
#[derive(Debug, Clone)]
pub(crate) struct UnivAdaptiveTree {
    pub(crate) plan: UnivSpecTreePlan,
    pub(crate) meta: Vec<UnivTreeNodeMeta>,
}

/// Outcome of verifying a [`UnivAdaptiveTree`] (`greedy` or `stochastic`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnivTreeVerifyOutcome {
    /// Chronological winning node indices (`commit_indices[0] == 0`, len `>= 1`).
    pub commit_indices: Vec<usize>,
    /// Accepted draft tokens (`commit_indices.len() - 1`), excluding anchor `plan.tokens[0]`.
    pub accepted_tokens: Vec<u32>,
    /// Bonus or correction token predicted from the last accepted node (next anchor).
    pub next_anchor: u32,
    /// `true` iff any accepted node stepped off the contiguous `0..k` trunk.
    pub used_alt: bool,
}

impl UnivTreeVerifyOutcome {
    /// Returns `true` when `commit_indices == [0, 1, ..., k]` (zero GPU KV compaction required).
    #[must_use]
    pub fn is_contiguous_trunk(&self) -> bool {
        self.commit_indices.iter().enumerate().all(|(i, &c)| c == i)
    }
}

/// Sampling parameters for lazy per-node target filtering in [`verify_stochastic_tree`].
#[derive(Debug, Clone, Copy)]
pub struct UnivTreeSampleParams {
    /// Positive sampling temperature (`> 0.0`).
    pub temperature: f32,
    /// Nucleus `top_p` in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Top-K truncation (`0` = disabled).
    pub top_k: usize,
    /// Min-P threshold (`0.0` = disabled).
    pub min_p: f32,
    /// OpenAI-style presence penalty (`0.0` = disabled; strict ancestor-only isolation).
    pub presence_penalty: f32,
}

/// Seeds a [`SuffixLookup`] from the trailing `<= MAX_SEED_TOKENS` prompt tokens.
pub(crate) fn seed_univ_suffix_lookup(prompt_ids: &[u32]) -> SuffixLookup {
    let tail = &prompt_ids[prompt_ids.len().saturating_sub(MAX_SEED_TOKENS)..];
    let mut sam = SuffixLookup::with_capacity(tail.len().saturating_add(256));
    for &id in tail {
        sam.extend(id);
    }
    sam
}

enum Slot {
    Pt(u32, Option<usize>, Option<usize>, f64, f64, UnivEdgeSource),
    St(SparseDist, f64, f64),
}

const fn slot_m(slot: Option<&Slot>) -> f64 {
    match slot {
        Some(Slot::Pt(_, _, _, _, m, _) | Slot::St(_, _, m)) => *m,
        None => -1.0,
    }
}

#[derive(Default)]
struct NodeState {
    depth: usize,
    cands: Vec<(u32, f64, f64)>,
    df_drawn: usize,
    sam_next: Option<(u8, usize, u32)>,
    sam_done: bool,
    rem: f64,
    count: usize,
    next: Option<Slot>,
}

/// Builds an online-calibrated best-first speculative tree (`L <= max_nodes <= 16`) fusing
/// [`UnivDraftLattice`] + [`SuffixLookup::peek_continuation`]`(15)`, sized by
/// `T* = argmax E[accepted(T)] / cost_ms(T)` in heaviest-first preorder (`KL = 0.0` stochastic).
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
pub(crate) fn build_univ_adaptive_tree(
    anchor: u32,
    draft: &UnivDraftLattice,
    sam: Option<&SuffixLookup>,
    budget: &UnivVerifyBudget,
    costs: &UnivStepCosts,
    temperature: f32,
    max_nodes: usize,
    max_depth: usize,
    rng: Option<&mut SplitMix64>,
) -> UnivAdaptiveTree {
    let (cap, dcap) = (
        max_nodes.min(MAX_TREE_NODES),
        max_depth.min(MAX_TREE_NODES - 1),
    );
    if cap <= 1 || dcap == 0 {
        return reorder_heaviest_first(&[(anchor, -1, 1.0, 0, None, None)]);
    }
    let sam_owned = sam.and_then(|s| s.peek_continuation(MAX_TREE_NODES - 1));
    let sp = sam_owned
        .as_ref()
        .map(|(m, t)| (univ_sam_match_bucket(*m), t.as_slice()));
    let temp = temperature.max(0.0);
    let grow = |lim: usize, mut rg: Option<&mut SplitMix64>| {
        let st = rg.is_some();
        let mk = |depth: usize, df_c: Option<usize>, sam_i: Option<usize>| {
            let mut ns = NodeState::default();
            (ns.depth, ns.rem) = (depth, if st { 1.0 } else { 0.995 });
            if depth < dcap {
                let nsi = sam_i.map(|x| x + 1).or((depth == 0).then_some(0));
                ns.sam_next = sp
                    .zip(nsi)
                    .and_then(|((mb, ts), i)| ts.get(i).map(|t| (mb, i, t.0)));
                if (depth == 0 || df_c.is_some())
                    && let Some((ids, ps)) = draft.slot_row(depth, df_c.unwrap_or(0), temp)
                {
                    ns.cands = ids.iter().zip(ps).map(|(&id, p)| (id, p, p)).collect();
                }
            }
            ns.prep(budget, st);
            ns
        };
        let (mut nodes, mut states) = (
            vec![(anchor, -1i8, 1.0_f32, 0u8, None, None)],
            vec![mk(0, None, None)],
        );
        while nodes.len() < lim {
            let (mut best_u, mut best_sc) = (None, MIN_SLOT_SCORE);
            for (i, s) in states.iter().enumerate() {
                let sc = (f64::from(nodes[i].2) * slot_m(s.next.as_ref())) as f32;
                if sc.is_finite() && sc >= best_sc && (best_u.is_none() || sc > best_sc) {
                    (best_u, best_sc) = (Some(i), sc);
                }
            }
            let Some(u) = best_u else { break };
            let Some(slot) = states[u].next.take() else {
                break;
            };
            let (nd, pr) = (states[u].depth + 1, f64::from(nodes[u].2));
            let (c_df, c_sam) = states[u].commit(slot, u, pr, &mut nodes, rg.as_deref_mut());
            states[u].prep(budget, st);
            states.push(mk(nd, c_df, c_sam));
        }
        nodes
    };
    let mut det = grow(cap, None);
    let t_opt = costs.select_optimal_tree_size(&det.iter().map(|n| n.2).collect::<Vec<_>>());
    if let Some(r) = rng.filter(|_| temperature > 0.0) {
        return reorder_heaviest_first(&grow(t_opt.min(cap), Some(r)));
    }
    det.truncate(t_opt);
    reorder_heaviest_first(&det)
}

impl NodeState {
    #[allow(clippy::cast_possible_truncation)]
    fn commit(
        &mut self,
        slot: Slot,
        u: usize,
        pr: f64,
        nodes: &mut Vec<RawNode>,
        rng: Option<&mut SplitMix64>,
    ) -> (Option<usize>, Option<usize>) {
        let (rank, par) = (
            u8::try_from(self.count).unwrap_or(0),
            i8::try_from(u).unwrap_or(0),
        );
        let (st, db) = (rng.is_some(), univ_dflash_depth_bucket(self.depth));
        self.count += 1;
        let (tok, df_c, sam_i, pf, marg, dist, src) = match slot {
            Slot::Pt(tok, dc, si, pf, m, src) => (tok, dc, si, pf, m, None, Some(src)),
            Slot::St(q, ea, m) => {
                let tok = rng.map_or(0, |r| dist_sample(&q, r));
                let sh = self.sam_next.and_then(|(_, i, t)| (t == tok).then_some(i));
                (tok, None, sh, ea, m, Some(q), None)
            }
        };
        let (mut bc, mut rq) = (None, 0.0_f64);
        for (c, &mut (cid, bp, ref mut rp)) in self.cands.iter_mut().enumerate() {
            if cid == tok {
                if bc.is_none() || bp > rq {
                    (bc, rq) = (Some(c), bp);
                }
                *rp = 0.0;
            }
        }
        self.sam_done |= sam_i.is_some();
        self.df_drawn += usize::from(df_c.is_some() || dist.is_some());
        let rm = self.rem;
        self.rem = (if st { rm * (1.0 - pf) } else { rm - marg }).max(0.0);
        let src = src.unwrap_or_else(|| DFlash(db, prob_to_logit(rq as f32)));
        nodes.push((tok, par, (pr * marg) as f32, rank, dist, Some(src)));
        (df_c.or(bc), sam_i)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn prep(&mut self, budget: &UnivVerifyBudget, stoch: bool) {
        self.next = None;
        if self.count >= MAX_CHILDREN || self.rem < 0.015 {
            return;
        }
        let (db, mut sam, mut df) = (univ_dflash_depth_bucket(self.depth), None, None);
        if !self.sam_done
            && let Some((mb, nsi, tok)) = self.sam_next
        {
            let p = f64::from(budget.predict_sam(mb));
            let m = if stoch { self.rem * p } else { p.min(self.rem) };
            if m >= 0.015 {
                sam = Some(Slot::Pt(tok, None, Some(nsi), p, m, Sam(mb)));
            }
        }
        if stoch {
            let lim = MAX_CHILDREN - usize::from(self.sam_next.is_some());
            if self.df_drawn < lim
                && let Some((q, rsum)) = dist_from_cands(&self.cands)
                && rsum >= 0.02
            {
                let mut ea = 0.0_f64;
                for &(_, bp, rp) in &self.cands {
                    if rp.is_finite() && rp > 0.0 {
                        let b = f64::from(budget.predict_dflash(db, bp as f32));
                        let b2 = (b * 0.70).clamp(0.01, 0.90);
                        ea += (rp / rsum) * if self.df_drawn == 0 { b } else { b2 };
                    }
                }
                let ea = ea.clamp(0.005, 0.995);
                df = Some(Slot::St(q, ea, self.rem * ea));
            }
        } else {
            let mut best: Option<(usize, u32, f64)> = None;
            for (c, &(tok, bp, rp)) in self.cands.iter().enumerate() {
                if rp.is_finite() && rp >= 0.015 && best.is_none_or(|b| rp > b.2) {
                    best = Some((c, tok, bp));
                }
            }
            if let Some((c, tok, bp)) = best {
                let mut cp = f64::from(budget.predict_dflash(db, bp as f32)).min(self.rem);
                let mut si = None;
                if !self.sam_done
                    && let Some((mb, nsi, st)) = self.sam_next
                    && st == tok
                {
                    si = Some(nsi);
                    cp = cp.max(f64::from(budget.predict_sam(mb)).min(self.rem));
                }
                df = Some(Slot::Pt(
                    tok,
                    Some(c),
                    si,
                    cp,
                    cp,
                    DFlash(db, prob_to_logit(bp as f32)),
                ));
            }
        }
        let pick_sam = slot_m(sam.as_ref()) > slot_m(df.as_ref());
        self.next = if pick_sam { sam } else { df.or(sam) };
    }
}

fn reorder_heaviest_first(nodes: &[RawNode]) -> UnivAdaptiveTree {
    let n = nodes.len();
    let (mut ch, mut mass, mut size) = (vec![Vec::new(); n], vec![0.0_f64; n], vec![1usize; n]);
    mass[0] = 1.0;
    for (i, g) in nodes.iter().enumerate().skip(1) {
        mass[i] = f64::from(if g.2.is_finite() { g.2.max(0.0) } else { 0.0 });
        if let Ok(p) = usize::try_from(g.1) {
            ch[p].push(i);
        }
    }
    for i in (1..n).rev() {
        if let Ok(p) = usize::try_from(nodes[i].1) {
            (mass[p], size[p]) = (mass[p] + mass[i], size[p] + size[i]);
        }
    }
    for kids in &mut ch {
        kids.sort_by(|&a, &b| {
            let c1 = mass[b].total_cmp(&mass[a]).then(size[b].cmp(&size[a]));
            c1.then(nodes[b].2.total_cmp(&nodes[a].2))
                .then(nodes[a].3.cmp(&nodes[b].3))
        });
    }
    let (mut tokens, mut parents, mut meta) = (Vec::new(), Vec::new(), Vec::new());
    let (mut stack, mut map) = (vec![0usize], vec![0usize; n]);
    while let Some(u) = stack.pop() {
        map[u] = tokens.len();
        let g = &nodes[u];
        tokens.push(g.0);
        parents.push(usize::try_from(g.1).map_or(-1, |p| i8::try_from(map[p]).unwrap_or(0)));
        meta.push(UnivTreeNodeMeta {
            draft_rank: g.3,
            draft_dist: g.4.clone(),
            source: g.5,
        });
        stack.extend(ch[u].iter().rev().copied());
    }
    let plan = UnivSpecTreePlan { tokens, parents };
    UnivAdaptiveTree { plan, meta }
}

fn err_shape() -> ModelError {
    ModelError::InvalidShape("univ tree/logits shape mismatch".into())
}

fn walk_tree(
    tree: &UnivAdaptiveTree,
    mut step: impl FnMut(usize, &[u32], &mut Vec<UnivEdgeObs>) -> Result<usize, u32>,
) -> Result<(UnivTreeVerifyOutcome, Vec<UnivEdgeObs>), ModelError> {
    let (plan, n) = (&tree.plan, tree.plan.tokens.len());
    if n == 0 || plan.parents.len() != n || tree.meta.len() != n {
        return Err(err_shape());
    }
    let (mut commit_indices, mut accepted_tokens) = (vec![0usize], Vec::with_capacity(n));
    let (mut obs, mut u, mut used_alt) = (Vec::with_capacity(n), 0usize, false);
    loop {
        match step(u, &accepted_tokens, &mut obs) {
            Ok(c) => {
                (used_alt, u) = (used_alt || c != u + 1, c);
                commit_indices.push(u);
                accepted_tokens.push(plan.tokens[u]);
            }
            Err(next_anchor) => {
                let out = UnivTreeVerifyOutcome {
                    commit_indices,
                    accepted_tokens,
                    next_anchor,
                    used_alt,
                };
                return Ok((out, obs));
            }
        }
    }
}

/// Verifies [`UnivAdaptiveTree`] in greedy mode with exact ancestor-only `presence_penalty`
/// (`extra_seen` along path `0..u`, never sibling branches) and returns calibrator observations.
#[allow(clippy::implicit_hasher)]
pub(crate) fn verify_greedy_tree_observed(
    tree: &UnivAdaptiveTree,
    target_argmax: &[u32],
    block_logits: Option<&[f32]>,
    vocab_size: usize,
    presence_penalty: f32,
    seen: Option<&HashSet<u32>>,
) -> Result<(UnivTreeVerifyOutcome, Vec<UnivEdgeObs>), ModelError> {
    let (plan, n, pp) = (&tree.plan, tree.plan.tokens.len(), presence_penalty);
    let need = (pp.is_finite() && pp != 0.0) || target_argmax.len() < n;
    let logits = if need {
        let b = block_logits.filter(|b| vocab_size > 0 && b.len() >= n * vocab_size);
        Some(b.ok_or_else(err_shape)?)
    } else {
        None
    };
    walk_tree(tree, |u, acc, obs| {
        let pred = match logits {
            Some(b) => argmax_penalized(&b[u * vocab_size..(u + 1) * vocab_size], pp, seen, acc),
            None => target_argmax[u],
        };
        let (u_i8, mut matched) = (i8::try_from(u).unwrap_or(-1), None);
        for c in (u + 1)..n {
            if plan.parents[c] == u_i8 {
                let hit = plan.tokens[c] == pred;
                if let Some(source) = tree.meta[c].source {
                    let prob_y = if hit { 1.0 } else { 0.0 };
                    obs.push(UnivEdgeObs { source, prob_y });
                }
                if hit {
                    matched.get_or_insert(c);
                }
            }
        }
        matched.ok_or(pred)
    })
}

/// Exact zero-bias Multi-Draft Leviathan verification (`KL = 0.0`) lazily filtering logits ONLY
/// along reached nodes `u` via [`build_filtered_probs`] with strict ancestor-only `presence_penalty`.
#[allow(clippy::implicit_hasher)]
pub(crate) fn verify_stochastic_tree(
    tree: &UnivAdaptiveTree,
    block_logits: &[f32],
    vocab_size: usize,
    sp: UnivTreeSampleParams,
    seen: Option<&HashSet<u32>>,
    rng: &mut SplitMix64,
) -> Result<(UnivTreeVerifyOutcome, Vec<UnivEdgeObs>), ModelError> {
    let (plan, n) = (&tree.plan, tree.plan.tokens.len());
    if vocab_size == 0 || block_logits.len() < n * vocab_size {
        return Err(err_shape());
    }
    let mut kids = Vec::with_capacity(MAX_CHILDREN);
    let (temp, tp, tk) = (sp.temperature, sp.top_p, sp.top_k);
    let (mp, pp) = (sp.min_p, sp.presence_penalty);
    walk_tree(tree, |u, acc, obs| {
        let row = &block_logits[u * vocab_size..(u + 1) * vocab_size];
        let pf = build_filtered_probs(row, temp, tp, tk, mp, pp, seen, acc);
        let fb = pf.first().map_or(0, |&(id, _)| id);
        let raw = pf.iter().map(|&(id, p)| (id, f64::from(p))).collect();
        let mut cur_r = norm_dist(raw).unwrap_or_else(|| vec![(fb, 1.0)]);
        let u_i8 = i8::try_from(u).unwrap_or(-1);
        kids.clear();
        kids.extend((u + 1..n).filter(|&c| plan.parents[c] == u_i8));
        kids.sort_by_key(|&c| tree.meta[c].draft_rank);
        for (j, &c) in kids.iter().enumerate() {
            let q = tree.meta[c].draft_dist.as_deref();
            let (hit, prob_y, done) = leviathan_step(&mut cur_r, plan.tokens[c], q, rng);
            if let Some(source) = tree.meta[c].source
                && (j == 0 || matches!(source, Sam(_)))
            {
                obs.push(UnivEdgeObs { source, prob_y });
            }
            if hit {
                return Ok(c);
            }
            if done {
                break;
            }
        }
        Err(dist_sample(&cur_r, rng))
    })
}

#[allow(clippy::cast_possible_truncation)]
fn leviathan_step(
    cur_r: &mut SparseDist,
    tok: u32,
    q_opt: Option<&[(u32, f64)]>,
    rng: &mut SplitMix64,
) -> (bool, f32, bool) {
    let p_t = dist_prob(cur_r, tok);
    let q_t = q_opt.map_or(1.0, |q| dist_prob(q, tok));
    let lim = if q_opt.is_some() { q_t } else { 1.0 - 1e-12 };
    let ok = p_t > 0.0 && q_t > 0.0 && (p_t >= lim || next_unit_f64(rng) * q_t < p_t);
    let r = (p_t / q_t.max(1e-30)).clamp(0.0, 1.0) as f32;
    let rb_y = if q_t > 0.0 { r } else { 0.0 };
    if ok {
        return (true, rb_y, false);
    }
    let mut rem = Vec::with_capacity(cur_r.len());
    for &(id, p) in cur_r.iter() {
        let base = if id == tok { 0.0 } else { p };
        let w = q_opt.map_or(base, |q| (p - dist_prob(q, id)).max(0.0));
        if w > 0.0 {
            rem.push((id, w));
        }
    }
    if let Some(nr) = norm_dist(rem) {
        *cur_r = nr;
        (false, rb_y, false)
    } else {
        (p_t > 0.0, rb_y, true)
    }
}

fn norm_dist(mut d: SparseDist) -> Option<SparseDist> {
    d.retain(|&(_, w)| w.is_finite() && w > 0.0);
    let total: f64 = d.iter().map(|&(_, w)| w).sum();
    if !total.is_finite() || total <= 1e-15 || d.is_empty() {
        return None;
    }
    for (_, w) in &mut d {
        *w /= total;
    }
    Some(d)
}

fn dist_from_cands(cands: &[(u32, f64, f64)]) -> Option<(SparseDist, f64)> {
    let (mut out, mut rsum): (SparseDist, f64) = (Vec::with_capacity(cands.len()), 0.0);
    for &(id, _, w) in cands.iter().filter(|c| c.2.is_finite() && c.2 > 0.0) {
        rsum += w;
        if let Some(e) = out.iter_mut().find(|(eid, _)| *eid == id) {
            e.1 += w;
        } else {
            out.push((id, w));
        }
    }
    norm_dist(out).map(|d| (d, rsum))
}

fn dist_prob(d: &[(u32, f64)], id: u32) -> f64 {
    d.iter().find(|&&(t, _)| t == id).map_or(0.0, |&(_, p)| p)
}

fn dist_sample(d: &[(u32, f64)], rng: &mut SplitMix64) -> u32 {
    let (draw, mut acc) = (next_unit_f64(rng), 0.0_f64);
    for &(id, p) in d {
        acc += p;
        if draw < acc {
            return id;
        }
    }
    d.last().map_or(0, |&(id, _)| id)
}

fn next_unit_f64(rng: &mut SplitMix64) -> f64 {
    f64::from(rng.next_f32()) + f64::from(rng.next_f32()) * (1.0 / 16_777_216.0)
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
mod tests {
    use super::*;
    use crate::univ::sample::sample_from_probs;

    #[test]
    fn heaviest_first_preorder_and_apple78_vs_apple9_sizing() -> Result<(), ModelError> {
        let (mut cand_ids, mut cand_probs) = (Vec::with_capacity(60), Vec::with_capacity(60));
        for s in 0..15u32 {
            for c in 0..4u32 {
                cand_ids.push(100 + s * 10 + c);
            }
            let (r0, r1) = ([2.2_f32, 1.8, 0.2, -3.0], [2.2, 0.6, -0.5, -2.0]);
            cand_probs.extend_from_slice(if s == 0 { &r0 } else { &r1 });
        }
        let pair_scores = vec![0.0; 240];
        let lat = UnivDraftLattice {
            cand_ids,
            cand_probs,
            pair_scores,
            n_slots: 15,
            k_cand: 4,
        };
        let bud = UnivVerifyBudget::new(false);
        let c9 = UnivStepCosts::with_hardware(true, 0);
        let c78 = UnivStepCosts::with_hardware(false, 0);
        let t9 = build_univ_adaptive_tree(1, &lat, None, &bud, &c9, 0.0, 16, 15, None);
        let t78 = build_univ_adaptive_tree(1, &lat, None, &bud, &c78, 0.0, 16, 15, None);
        assert!(t9.plan.tokens.len() == 16 && t78.plan.tokens.len() <= 8 && t9.plan.has_fork());
        assert!(t9.plan.parents[0] == -1 && t9.plan.tokens[1] == 100);
        for (i, &p) in t9.plan.parents.iter().enumerate().skip(1) {
            assert!(usize::try_from(p).is_ok_and(|u| u < i));
        }
        let tl = t9.plan.trunk_len();
        let mut argmax = vec![999u32; t9.plan.tokens.len()];
        argmax[..(tl - 1)].copy_from_slice(&t9.plan.tokens[1..tl]);
        let (o, _) = verify_greedy_tree_observed(&t9, &argmax, None, 0, 0.0, None)?;
        assert!(
            tl >= 5 && o.is_contiguous_trunk() && !o.used_alt && o.accepted_tokens.len() == tl - 1
        );
        Ok(())
    }

    #[test]
    fn greedy_multi_branch_rescue_and_ancestor_only_presence_penalty() -> Result<(), ModelError> {
        let srcs = [
            (0, None),
            (0, Some(DFlash(0, 1.0))),
            (0, Some(DFlash(1, 1.0))),
            (1, Some(Sam(2))),
            (0, Some(Sam(2))),
        ];
        let meta = srcs
            .into_iter()
            .map(|(r, s)| UnivTreeNodeMeta {
                draft_rank: r,
                draft_dist: None,
                source: s,
            })
            .collect();
        let (tokens, parents) = (vec![0, 2, 3, 4, 5], vec![-1, 0, 1, 0, 3]);
        let plan = UnivSpecTreePlan { tokens, parents };
        let (tree, v, seen) = (
            UnivAdaptiveTree { plan, meta },
            8usize,
            HashSet::from([0u32]),
        );
        let (mut lg1, mut lg2) = (vec![0.0_f32; 5 * v], vec![0.0_f32; 5 * v]);
        (lg1[4], lg1[3 * v + 4], lg1[3 * v + 2], lg1[3 * v + 5]) = (8.0, 10.5, 10.0, 9.0);
        let (o1, obs) = verify_greedy_tree_observed(&tree, &[], Some(&lg1), v, 2.0, Some(&seen))?;
        assert!(
            o1.used_alt && o1.commit_indices == [0, 3] && o1.next_anchor == 2 && !obs.is_empty()
        );
        (lg2[2], lg2[v + 2], lg2[v + 3], lg2[2 * v + 6]) = (8.0, 10.0, 9.0, 7.0);
        let (o2, _) = verify_greedy_tree_observed(&tree, &[], Some(&lg2), v, 2.0, Some(&seen))?;
        assert!(o2.is_contiguous_trunk() && o2.accepted_tokens == [2, 3] && o2.next_anchor == 6);
        Ok(())
    }

    #[test]
    fn monte_carlo_200k_stochastic_dflash_sam_tree_is_exact_zero_kl() -> Result<(), ModelError> {
        let up: [f32; 12] = [
            0.52, 0.28, 0.14, 0.06, 0.40, 0.30, 0.20, 0.10, 0.45, 0.25, 0.20, 0.10,
        ];
        let mut pair_scores = vec![0.0_f32; 48];
        (pair_scores[16], pair_scores[22]) = (1.5, 1.2);
        let (cand_ids, cand_probs) = ((0..12).map(|i| i % 4).collect(), up.map(f32::ln).to_vec());
        let lat = UnivDraftLattice {
            cand_ids,
            cand_probs,
            pair_scores,
            n_slots: 3,
            k_cand: 4,
        };
        let mut hist: Vec<u32> = (10..19).chain([3, 2, 1, 0, 99]).collect();
        hist.extend((10..19).chain([3]));
        let sam = seed_univ_suffix_lookup(&hist);
        let p1 = [0.22_f64, 0.41, 0.25, 0.12];
        let p2 = [
            [0.15, 0.45, 0.25, 0.15],
            [0.35, 0.15, 0.35, 0.15],
            [0.20, 0.30, 0.10, 0.40],
            [0.40, 0.25, 0.20, 0.15],
        ];
        let r1 = p1.map(|x| x.ln() as f32);
        let r2 = p2.map(|rw| rw.map(|x: f64| x.ln() as f32));
        let p2f = r2.map(|r| build_filtered_probs(&r, 1.0, 1.0, 0, 0.0, 0.0, None, &[]));
        let sp = UnivTreeSampleParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
        };
        let bud = UnivVerifyBudget::new(true);
        let costs = UnivStepCosts::with_hardware(true, 0);
        let mut rng = SplitMix64::new(0x2026_1223_CAFE_BABE);
        let mut bl = Vec::with_capacity(64);
        let (mut c1, mut c12, mut d2, mut sh) = ([0usize; 4], [[0usize; 4]; 4], 0usize, 0usize);
        let (sm, b, c) = (Some(&sam), &bud, &costs);
        for _ in 0..200_000usize {
            let tree = build_univ_adaptive_tree(3, &lat, sm, b, c, 1.0, 10, 3, Some(&mut rng));
            sh += usize::from(tree.meta.iter().any(|m| matches!(m.source, Some(Sam(_)))));
            bl.clear();
            for (ri, &tok) in tree.plan.tokens.iter().enumerate() {
                let d1 = ri > 0 && tree.plan.parents[ri] == 0;
                bl.extend_from_slice(if d1 { &r2[(tok as usize).min(3)] } else { &r1 });
            }
            let (out, _) = verify_stochastic_tree(&tree, &bl, 4, sp, None, &mut rng)?;
            let na = out.next_anchor as usize;
            let (y1, y2) = match out.accepted_tokens.as_slice() {
                [first, second, ..] => {
                    d2 += 1;
                    (*first as usize, *second as usize)
                }
                [first] => (*first as usize, na),
                [] => (na, sample_from_probs(&p2f[na], &mut rng) as usize),
            };
            (c1[y1], c12[y1][y2]) = (c1[y1] + 1, c12[y1][y2] + 1);
        }
        assert!(sh > 100_000 && d2 > 20_000, "sam={sh} d2={d2}");
        for row_a in 0..4 {
            assert!(((c1[row_a] as f64) / 200_000.0 - p1[row_a]).abs() < 0.006);
            for col_b in 0..4 {
                let diff = (c12[row_a][col_b] as f64) / 200_000.0 - p1[row_a] * p2[row_a][col_b];
                assert!(diff.abs() < 0.006, "joint ({row_a},{col_b}) diff={diff:.5}");
            }
        }
        Ok(())
    }
}
