//! Yieldable solo (`B = 1`) `DFlash2` adaptive `L <= 16` tree speculative decode loop:
//! `SuffixLookup` (`SAM`) fusion + standalone bypass (`match_len >= 8`), online `UnivVerifyBudget`
//! & `UnivStepCosts`, 3-stage pipelined `draft_ahead` greedy path, and exact `KL = 0.0` Leviathan.

use std::sync::OnceLock;
use std::time::Instant;

use oxil_backend::TokenId;
use oxil_metal::ffi_sampling::{
    GpuSampleRowDescFfi, NO_INDEX, ROW_FLAG_HAS_ANCESTORS, ROW_FLAG_HAS_PENALTY,
    ROW_FLAG_SPEC_VERIFY,
};
use oxil_metal::univ::{DirectUnivEngine, UnivDraftLatticeOut};

use crate::qwen4::prompt_lookup::SuffixLookup;
use crate::univ::hot_pool::metal_err;
use crate::univ::solo::{SoloLoopStop, UnivDecodeState};
use crate::univ::spec_calibrator::{
    UnivEdgeObs, UnivEdgeSource, UnivStepCosts, UnivVerifyBudget, univ_dflash_depth_bucket,
    univ_sam_match_bucket,
};
use crate::univ::spec_tree::{
    MAX_TREE_NODES, UnivAdaptiveTree, UnivDraftLattice, UnivSpecTreePlan, UnivTreeNodeMeta,
    UnivTreeSampleParams, build_univ_adaptive_tree, seed_univ_suffix_lookup,
    verify_greedy_tree_observed, verify_stochastic_tree,
};
use crate::univ::{UnivStreamEvent, UniversalConfig, UniversalGenParams};
use crate::{ModelError, Qwen4Tokenizer};

fn env_flags() -> (bool, bool) {
    static F: OnceLock<(bool, bool)> = OnceLock::new();
    *F.get_or_init(|| {
        let no_ah = std::env::var("OXIL_UNIV_NO_DRAFT_AHEAD")
            .is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"));
        let blk = std::env::var("OXIL_UNIV_DFLASH_BLOCK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .is_some_and(|n| (2..=MAX_TREE_NODES).contains(&n));
        (no_ah, blk)
    })
}

fn u32_sat(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

fn to_lattice(o: UnivDraftLatticeOut) -> UnivDraftLattice {
    let (cand_ids, cand_probs, pair_scores) = (o.cand_ids, o.cand_probs, o.pair_scores);
    UnivDraftLattice {
        cand_ids,
        cand_probs,
        pair_scores,
        n_slots: o.n_slots as usize,
        k_cand: o.k_cand as usize,
    }
}

fn linear_tree(anchor: u32, props: &[TokenId], ml: usize) -> UnivAdaptiveTree {
    let n = 1 + props.len().min(MAX_TREE_NODES - 1);
    let tokens = std::iter::once(anchor)
        .chain(props.iter().take(n - 1).map(|t| t.0))
        .collect();
    let src = UnivEdgeSource::Sam(univ_sam_match_bucket(ml));
    let meta = (0..n)
        .map(|i| UnivTreeNodeMeta {
            draft_rank: 0,
            draft_dist: None,
            source: (i > 0).then_some(src),
        })
        .collect();
    let plan = UnivSpecTreePlan::linear(tokens);
    UnivAdaptiveTree { plan, meta }
}

fn linear_chain_from_lattice(
    anchor: u32,
    lat: &UnivDraftLattice,
    sam: &SuffixLookup,
    budget: &UnivVerifyBudget,
    costs: &UnivStepCosts,
    cap: usize,
    max_depth: usize,
) -> UnivAdaptiveTree {
    let lim = cap.min(max_depth + 1).clamp(1, MAX_TREE_NODES);
    let mut tokens = Vec::with_capacity(lim);
    let mut meta = Vec::with_capacity(lim);
    let mut cum_probs = Vec::with_capacity(lim);
    tokens.push(anchor);
    meta.push(UnivTreeNodeMeta {
        draft_rank: 0,
        draft_dist: None,
        source: None,
    });
    cum_probs.push(1.0_f32);

    let sam_cont = sam.peek_continuation(lim.saturating_sub(1));
    let mut cur_prob = 1.0_f64;
    for depth in 0..lim.saturating_sub(1) {
        let sam_cand = sam_cont
            .as_ref()
            .and_then(|(ml, toks)| toks.get(depth).map(|t| (*ml, t.0)));
        let df_cand = if depth < lat.n_slots && lat.k_cand > 0 {
            let off = depth * lat.k_cand;
            let id = lat.cand_ids.get(off).copied();
            let p = lat.cand_probs.get(off).copied().unwrap_or(0.0);
            id.map(|cid| (cid, p))
        } else {
            None
        };
        let picked = match (sam_cand, df_cand) {
            (Some((ml, sid)), Some((did, dp))) => {
                let sp = f64::from(budget.predict_sam(univ_sam_match_bucket(ml)));
                let db = univ_dflash_depth_bucket(depth);
                let df_p = f64::from(budget.predict_dflash(db, dp));
                if sp >= df_p && sp >= 0.04 {
                    Some((sid, sp, UnivEdgeSource::Sam(univ_sam_match_bucket(ml))))
                } else if df_p >= 0.04 {
                    Some((did, df_p, UnivEdgeSource::DFlash(db, 0.0)))
                } else {
                    None
                }
            }
            (Some((ml, sid)), None) => {
                let sp = f64::from(budget.predict_sam(univ_sam_match_bucket(ml)));
                (sp >= 0.04).then_some((sid, sp, UnivEdgeSource::Sam(univ_sam_match_bucket(ml))))
            }
            (None, Some((did, dp))) => {
                let db = univ_dflash_depth_bucket(depth);
                let df_p = f64::from(budget.predict_dflash(db, dp));
                (df_p >= 0.04).then_some((did, df_p, UnivEdgeSource::DFlash(db, 0.0)))
            }
            (None, None) => None,
        };
        let Some((cid, edge_p, src)) = picked else {
            break;
        };
        cur_prob *= edge_p.clamp(0.0, 1.0);
        if cur_prob < 0.025 {
            break;
        }
        tokens.push(cid);
        meta.push(UnivTreeNodeMeta {
            draft_rank: 0,
            draft_dist: None,
            source: Some(src),
        });
        #[allow(clippy::cast_possible_truncation)]
        cum_probs.push(cur_prob as f32);
    }

    let opt = costs
        .select_optimal_tree_size(&cum_probs)
        .clamp(1, tokens.len());
    tokens.truncate(opt);
    meta.truncate(opt);
    let plan = UnivSpecTreePlan::linear(tokens);
    UnivAdaptiveTree { plan, meta }
}

fn ancestor_bitmask(parents: &[i8], node: usize) -> u32 {
    let mut mask = 0u32;
    let mut cur = node;
    while cur > 0 && cur < parents.len() {
        mask |= 1u32 << cur;
        let par = parents[cur];
        if par < 0 {
            break;
        }
        cur = usize::try_from(par).unwrap_or(0);
    }
    mask
}

fn build_solo_sample_rows(
    p: &UniversalGenParams,
    plan: &UnivSpecTreePlan,
    stoch: bool,
    has_pen: bool,
    rng: &mut crate::SplitMix64,
) -> Vec<GpuSampleRowDescFfi> {
    let m = plan.tokens.len();
    let temp = if stoch { p.temperature } else { 0.0 };
    let top_p = if p.top_p.is_finite() && p.top_p > 0.0 {
        p.top_p.min(1.0)
    } else {
        1.0
    };
    let min_p = if p.min_p.is_finite() && p.min_p > 0.0 {
        p.min_p
    } else {
        0.0
    };
    let top_k = u32::try_from(p.top_k).unwrap_or(0);
    let pres_pen = if has_pen { p.presence_penalty } else { 0.0 };
    let mut rows = Vec::with_capacity(m);
    for r in 0..m {
        let u_draw = if stoch { rng.next_f32() } else { 0.0 };
        let (u_accept, draft_child_id, mut row_flags) = if stoch && r + 1 < m {
            (rng.next_f32(), plan.tokens[r + 1], ROW_FLAG_SPEC_VERIFY)
        } else {
            (0.0, NO_INDEX, 0u32)
        };
        let ancestors_mask = if has_pen {
            row_flags |= ROW_FLAG_HAS_PENALTY;
            let am = ancestor_bitmask(&plan.parents, r);
            if am != 0 {
                row_flags |= ROW_FLAG_HAS_ANCESTORS;
            }
            am
        } else {
            0u32
        };
        rows.push(GpuSampleRowDescFfi {
            temperature: temp,
            top_p,
            min_p,
            top_k,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: pres_pen,
            u_draw,
            u_accept,
            draft_child_id,
            row_flags,
            lane_id: if has_pen { 0 } else { NO_INDEX },
            lane_row_first: 0,
            ancestors_mask,
            mask_row_idx: NO_INDEX,
            exclude_eos: [NO_INDEX; 4],
        });
    }
    rows
}

fn observe_kick_edges(tree: &UnivAdaptiveTree, cidx: &[u32], na: u32, obs: &mut Vec<UnivEdgeObs>) {
    obs.clear();
    let (plan, n) = (&tree.plan, tree.plan.tokens.len());
    for (step, &u32_id) in cidx.iter().enumerate() {
        let u = u32_id as usize;
        if u >= n {
            break;
        }
        let next = cidx
            .get(step + 1)
            .and_then(|&c| plan.tokens.get(c as usize));
        let (pred, u_i8) = (next.copied().unwrap_or(na), i8::try_from(u).unwrap_or(-1));
        for c in (u + 1)..n {
            if plan.parents[c] == u_i8
                && let Some(source) = tree.meta[c].source
            {
                let prob_y = if plan.tokens[c] == pred { 1.0 } else { 0.0 };
                obs.push(UnivEdgeObs { source, prob_y });
            }
        }
    }
}

fn commit_only(e: &DirectUnivEngine, cs: &[u32], contig: bool, tok: u32) -> Result<(), ModelError> {
    if contig {
        return e.dflash_commit(u32_sat(cs.len().max(1))).map_err(metal_err);
    }
    e.dflash_commit_tree_and_draft_lattice(cs, tok, 2)
        .map_err(metal_err)?;
    Ok(())
}

fn cancel_ahead(e: &DirectUnivEngine, p: &mut NextDraft) -> Result<(), ModelError> {
    if matches!(std::mem::replace(p, NextDraft::None), NextDraft::Ahead(_)) {
        e.dflash_cancel_ahead().map_err(metal_err)?;
    }
    Ok(())
}

enum NextDraft {
    None,
    Ahead(u32),
    Lattice(UnivDraftLattice),
    SamTree(UnivAdaptiveTree),
}

struct LoopCtx {
    caps: (usize, usize),
    stoch: bool,
    budget: UnivVerifyBudget,
    costs: UnivStepCosts,
    sam: SuffixLookup,
}

impl LoopCtx {
    fn try_sam(&mut self, anchor: u32, rem: usize) -> Option<UnivAdaptiveTree> {
        let mp = rem.saturating_sub(1).min(self.caps.1 - 1);
        let (ml, _) = self
            .sam
            .peek_continuation(1)
            .filter(|&(m, _)| mp > 0 && m >= 8)?;
        let b = (self.caps.0 - 1).min(mp);
        let props = if self.stoch {
            self.sam.try_propose_stochastic_bounded(b, mp)?
        } else {
            self.sam.try_propose_greedy_bounded(b, mp)?
        };
        (!props.is_empty()).then(|| linear_tree(anchor, &props, ml))
    }

    fn obs_sam(&mut self, acc: usize) {
        if self.stoch {
            self.sam.observe_outcome_stochastic(acc);
        } else {
            self.sam.observe_outcome(acc);
        }
    }

    fn rec_draft(&mut self, st: &mut UnivDecodeState, td: Instant) {
        let ms = td.elapsed().as_secs_f64() * 1000.0;
        st.draft_ms += ms;
        self.costs.observe_draft(ms);
    }

    fn rec_verify(&mut self, st: &mut UnivDecodeState, tlen: usize, tv: Instant) {
        let ms = tv.elapsed().as_secs_f64() * 1000.0;
        st.verify_ms += ms;
        st.verify_steps += 1;
        self.costs.observe_verify(tlen, ms);
    }

    fn next_tree(
        &mut self,
        eng: &DirectUnivEngine,
        st: &mut UnivDecodeState,
        rem: usize,
        temp: f32,
        use_ahead: bool,
        pending: &mut NextDraft,
    ) -> Result<(UnivAdaptiveTree, bool), ModelError> {
        let prev = std::mem::replace(pending, NextDraft::None);
        if rem == 1 {
            if matches!(prev, NextDraft::Ahead(_)) {
                eng.dflash_cancel_ahead().map_err(metal_err)?;
            }
            return Ok((linear_tree(st.next_tok, &[], 0), false));
        }
        let lat = match prev {
            NextDraft::SamTree(t) => return Ok((t, true)),
            NextDraft::Lattice(lat) => lat,
            NextDraft::Ahead(ab) => {
                let td = Instant::now();
                let o = eng
                    .dflash_finish_ahead_lattice(st.next_tok, ab)
                    .map_err(metal_err)?;
                self.rec_draft(st, td);
                to_lattice(o)
            }
            NextDraft::None => {
                if let Some(t) = self.try_sam(st.next_tok, rem) {
                    return Ok((t, true));
                }
                let (b, td) = (u32_sat(self.caps.0.min(rem).max(2)), Instant::now());
                let o = eng
                    .dflash_draft_lattice(st.next_tok, b)
                    .map_err(metal_err)?;
                self.rec_draft(st, td);
                to_lattice(o)
            }
        };
        let (anchor, max_depth) = (st.next_tok, (rem - 1).min(MAX_TREE_NODES - 1));
        if self.stoch && use_ahead {
            return Ok((
                linear_chain_from_lattice(
                    anchor,
                    &lat,
                    &self.sam,
                    &self.budget,
                    &self.costs,
                    self.caps.1,
                    max_depth,
                ),
                false,
            ));
        }
        let rng = self.stoch.then_some(&mut st.rng);
        Ok((
            build_univ_adaptive_tree(
                anchor,
                &lat,
                Some(&self.sam),
                &self.budget,
                &self.costs,
                temp,
                self.caps.1,
                max_depth,
                rng,
            ),
            false,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit<F: FnMut(UnivStreamEvent)>(
        &mut self,
        cfg: &UniversalConfig,
        tok: &Qwen4Tokenizer,
        p: &UniversalGenParams,
        st: &mut UnivDecodeState,
        tree: &UnivAdaptiveTree,
        cidx: &[u32],
        na: u32,
        on_ev: &mut F,
    ) -> (usize, bool, [u32; MAX_TREE_NODES]) {
        let (keep, mut em, mut stop, mut n) = (cidx.len(), [0u32; MAX_TREE_NODES], false, 0usize);
        for i in 0..keep {
            if st.comp_ids.len() >= p.max_tokens {
                break;
            }
            let next = cidx
                .get(i + 1)
                .and_then(|&c| tree.plan.tokens.get(c as usize));
            let t = next.copied().unwrap_or(na);
            (em[n], n) = (t, n + 1);
            if st.push_token(t, cfg, tok, &p.stop, on_ev) {
                (st.finish_reason, st.stopped, stop) = ("stop", true, true);
                break;
            }
        }
        let cn = n.clamp(1, keep);
        st.accepted_total += cn;
        for &idx in &cidx[..cn] {
            if let Some(&t) = tree.plan.tokens.get(idx as usize) {
                st.slot_tokens.push(t);
            }
        }
        if let Some(seen) = st.seen_tokens.as_mut() {
            seen.extend(&em[..cn]);
        }
        for &t in &em[..cn] {
            self.sam.extend(t);
        }
        st.next_tok = em[cn - 1];
        (cn, stop, em)
    }
}

/// Runs the yieldable solo (`B = 1`) adaptive-tree `DFlash2` + `SAM` decode loop on the active slot.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_solo_dflash_loop<F, C, Y>(
    eng: &DirectUnivEngine,
    cfg: &UniversalConfig,
    tok: &Qwen4Tokenizer,
    p: &UniversalGenParams,
    st: &mut UnivDecodeState,
    on_ev: &mut F,
    is_cancelled: &C,
    should_yield: &Y,
) -> Result<SoloLoopStop, ModelError>
where
    F: FnMut(UnivStreamEvent),
    C: Fn() -> bool,
    Y: Fn() -> bool,
{
    let (no_ahead, blk_env) = env_flags();
    let draft_b = eng.optimal_dflash_block().clamp(2, MAX_TREE_NODES);
    let max_b = eng.dflash_block_size().clamp(2, MAX_TREE_NODES);
    let tree_cap = if blk_env { draft_b } else { max_b };
    st.effective_block = draft_b;
    if should_yield() {
        return Ok(SoloLoopStop::Yielded);
    }

    let has_pen = p.presence_penalty.is_finite() && p.presence_penalty != 0.0;
    let stoch = p.temperature > 1e-5;
    let (fast_greedy, vocab) = (!stoch && !has_pen, cfg.vocab_size);
    let use_ahead = !no_ahead;
    let need_l = !use_ahead && !fast_greedy;
    if no_ahead {
        static WARNED: OnceLock<()> = OnceLock::new();
        WARNED.get_or_init(|| {
            eprintln!(
                "[oxil-univ] DFlash2 async draft-ahead disabled via OXIL_UNIV_NO_DRAFT_AHEAD=1; using sync verify path"
            );
        });
    }
    let temp = if stoch { p.temperature } else { 0.0 };

    let mut pen_words = if use_ahead && has_pen {
        let mut w = vec![0u32; vocab];
        if let Some(seen) = st.seen_tokens.as_ref() {
            for &tid in seen {
                if let Some(slot) = w.get_mut(tid as usize) {
                    *slot = 1;
                }
            }
        }
        w
    } else {
        Vec::new()
    };
    let pen_stride = if pen_words.is_empty() {
        0u32
    } else {
        u32_sat(vocab)
    };

    let mut sam = seed_univ_suffix_lookup(&st.slot_tokens);
    sam.extend(st.next_tok);
    let _ = eng.vocab_observe(&[st.next_tok]);

    let mut ctx = LoopCtx {
        caps: (draft_b, tree_cap),
        stoch,
        budget: UnivVerifyBudget::new(stoch),
        costs: UnivStepCosts::for_context(st.slot_tokens.len()),
        sam,
    };
    let mut logits = vec![0.0_f32; usize::from(need_l) * tree_cap * vocab];
    let (mut obs_buf, mut pending) = (Vec::with_capacity(MAX_TREE_NODES), NextDraft::None);
    let stop_of = |d| [SoloLoopStop::Yielded, SoloLoopStop::Finished][usize::from(d)];

    while st.comp_ids.len() < p.max_tokens {
        if is_cancelled() {
            cancel_ahead(eng, &mut pending)?;
            return Ok(SoloLoopStop::Finished);
        }
        let rem = p.max_tokens - st.comp_ids.len();
        let (tree, used_sam) = ctx.next_tree(eng, st, rem, temp, use_ahead, &mut pending)?;
        let tlen = tree.plan.tokens.len();

        if use_ahead {
            let (pos_base, kb) = (st.slot_tokens.len(), u32_sat(ctx.caps.0.min(rem).max(2)));
            let (pt, pp, eos) = (&tree.plan.tokens, &tree.plan.parents, &cfg.eos_token_ids);
            let tv = Instant::now();
            let k = if fast_greedy {
                eng.decode_tree_step_and_kick_ahead(pt, pp, u32_sat(rem), eos, kb)
                    .map_err(metal_err)?
            } else {
                let rows = build_solo_sample_rows(p, &tree.plan, stoch, has_pen, &mut st.rng);
                eng.decode_tree_step_sampled_and_kick_ahead(
                    pt,
                    pp,
                    &rows,
                    &pen_words,
                    pen_stride,
                    &[],
                    0,
                    u32_sat(rem),
                    eos,
                    kb,
                    stoch,
                )
                .map_err(metal_err)?
            };
            ctx.rec_verify(st, tlen, tv);
            pending = if k.kicked_ahead {
                NextDraft::Ahead(kb)
            } else {
                NextDraft::None
            };

            let keep = (k.keep as usize).min(k.commit_idx.len()).min(tlen);
            if keep == 0 {
                cancel_ahead(eng, &mut pending)?;
                return Err(ModelError::UnsupportedFormat(
                    "universal DFlash2 verify returned keep=0 (Metal GPU fault or working-set \
                     residency overflow; retry with OXIL_NO_METAL4=1)"
                        .to_owned(),
                ));
            }
            let cidx = &k.commit_idx[..keep];
            observe_kick_edges(&tree, cidx, k.next_anchor_id, &mut obs_buf);
            ctx.budget.observe_step(&obs_buf);
            if used_sam {
                ctx.obs_sam(k.accepted as usize);
            }
            let (cn, stop, em) = ctx.emit(cfg, tok, p, st, &tree, cidx, k.next_anchor_id, on_ev);
            if !pen_words.is_empty() {
                for &tid in &em[..cn] {
                    if let Some(slot) = pen_words.get_mut(tid as usize) {
                        *slot = 1;
                    }
                }
            }
            if cn < keep {
                cancel_ahead(eng, &mut pending)?;
                eng.truncate(u32_sat(pos_base + cn)).map_err(metal_err)?;
            }
            let done =
                stop || (k.hit_eos & 1) != 0 || st.comp_ids.len() >= p.max_tokens || is_cancelled();
            if done || should_yield() {
                cancel_ahead(eng, &mut pending)?;
                return Ok(stop_of(done));
            }
            continue;
        }

        let tv = Instant::now();
        let ls = need_l.then(|| &mut logits[..tlen * vocab]);
        let am = eng
            .decode_tree_step(&tree.plan.tokens, &tree.plan.parents, ls)
            .map_err(metal_err)?;
        ctx.rec_verify(st, tlen, tv);

        let row_l = need_l.then(|| &logits[..tlen * vocab]);
        let (seen, pp) = (st.seen_tokens.as_ref(), p.presence_penalty);
        let (out, obs) = if stoch {
            let sp = UnivTreeSampleParams {
                temperature: p.temperature,
                top_p: p.top_p,
                top_k: p.top_k,
                min_p: p.min_p,
                presence_penalty: pp,
            };
            let lg = row_l.unwrap_or(&[]);
            verify_stochastic_tree(&tree, lg, vocab, sp, seen, &mut st.rng)?
        } else {
            verify_greedy_tree_observed(&tree, &am, row_l, vocab, pp, seen)?
        };
        ctx.budget.observe_step(&obs);
        if used_sam {
            ctx.obs_sam(out.accepted_tokens.len());
        }
        let keep = out.commit_indices.len().min(MAX_TREE_NODES);
        let mut cu32 = [0u32; MAX_TREE_NODES];
        for (d, &ci) in out.commit_indices[..keep].iter().enumerate() {
            cu32[d] = u32_sat(ci);
        }
        let (c_in, na) = (&cu32[..keep], out.next_anchor);
        let (cn, stop, em) = ctx.emit(cfg, tok, p, st, &tree, c_in, na, on_ev);
        let _ = eng.vocab_observe(&em[..cn]);
        let cs = &cu32[..cn];
        let contig = cs.iter().enumerate().all(|(i, &c)| c as usize == i);

        let done = stop || st.comp_ids.len() >= p.max_tokens || is_cancelled();
        if done || should_yield() {
            commit_only(eng, cs, contig, st.next_tok)?;
            return Ok(stop_of(done));
        }
        let rem2 = p.max_tokens - st.comp_ids.len();
        if rem2 == 1 {
            commit_only(eng, cs, contig, st.next_tok)?;
        } else if contig && let Some(stree) = ctx.try_sam(st.next_tok, rem2) {
            eng.dflash_commit(u32_sat(cn)).map_err(metal_err)?;
            pending = NextDraft::SamTree(stree);
        } else {
            let (nb, td) = (u32_sat(ctx.caps.0.min(rem2).max(2)), Instant::now());
            let lo = eng
                .dflash_commit_tree_and_draft_lattice(cs, st.next_tok, nb)
                .map_err(metal_err)?;
            ctx.rec_draft(st, td);
            pending = NextDraft::Lattice(to_lattice(lo));
        }
    }
    cancel_ahead(eng, &mut pending)?;
    Ok(SoloLoopStop::Finished)
}

#[cfg(test)]
mod tests {
    use super::UnivEdgeSource::{DFlash, Sam};
    use super::*;

    #[test]
    fn greedy_kick_edges_match_sync_verifier() -> Result<(), ModelError> {
        let mk = |source| UnivTreeNodeMeta {
            draft_rank: 0,
            draft_dist: None,
            source,
        };
        let srcs = [
            None,
            Some(DFlash(0, 1.2)),
            Some(DFlash(1, 0.8)),
            Some(Sam(2)),
            Some(Sam(2)),
        ];
        let plan = UnivSpecTreePlan {
            tokens: vec![10, 20, 30, 40, 50],
            parents: vec![-1, 0, 1, 0, 3],
        };
        let tree = UnivAdaptiveTree {
            plan,
            meta: srcs.into_iter().map(mk).collect(),
        };
        let (out, ro) =
            verify_greedy_tree_observed(&tree, &[40, 99, 99, 50, 99], None, 0, 0.0, None)?;
        let cidx: Vec<u32> = out.commit_indices.iter().copied().map(u32_sat).collect();
        let mut ko = Vec::new();
        observe_kick_edges(&tree, &cidx, out.next_anchor, &mut ko);
        assert_eq!(ko.len(), ro.len());
        assert!(
            ko.iter()
                .zip(&ro)
                .all(|(a, b)| a.source == b.source && (a.prob_y - b.prob_y).abs() < 1e-6)
        );
        Ok(())
    }
}
