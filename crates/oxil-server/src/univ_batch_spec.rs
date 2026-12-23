//! Universal Direct Metal 4 batched multi-lane speculative decode (`B = 2..32`, `sum(L_b) <= 64`)
//! and zero-readback GPU exact sampling (`0 B` logits readback), plus re-exported interleaved
//! chunked prefill & `WaitingPrefix` coalescing.

#[path = "univ_batch_prefill.rs"]
mod prefill;

pub(crate) use prefill::{
    InflightUnivPrefill, UnivWaitingPrefixQueue, prune_inflight_and_waiting,
    tick_univ_prefill_and_coalesce,
};

use std::collections::HashMap;
use std::time::Instant;

use oxil_backend::oxil_metal::ffi_sampling::{
    GpuSampleRowDescFfi, NO_INDEX, ROW_FLAG_HAS_ANCESTORS, ROW_FLAG_HAS_PENALTY,
    ROW_FLAG_SPEC_VERIFY,
};
use oxil_backend::oxil_metal::univ::{UnivBatchDFlashLaneDesc, UnivBatchSpecLaneDesc};
use oxil_models::{
    ModelError, SplitMix64, UnivBatchSlotGuard, UnivSessionManager, UniversalConfig,
    UniversalGenParams,
};

use crate::univ_batch::{ActiveUnivStream, UnivBatchEvent, finish_active_stream};

/// Hard packed verify row budget for Universal batched speculative decode (`sum(L_b) <= 64`).
pub(crate) const UNIV_BATCH_SPEC_MAX_ROWS: usize = 64;
/// Minimum accepted-token EMA before throttling a Universal lane back to `L_b = 1`.
pub(crate) const UNIV_BATCH_SPEC_MIN_ACCEPT_EMA: f32 = 1.25;
const EMA_ALPHA: f32 = 0.25;

/// Per-lane adaptive budget input for [`plan_univ_batch_spec_lens`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct UnivSpecLaneBudget {
    pub(crate) eligible: bool,
    pub(crate) accept_ema: f32,
    pub(crate) remaining_tokens: usize,
}

/// Adaptive per-lane verification width planner for Universal batched speculative decode (`sum(L_b) <= 64`).
#[must_use]
pub(crate) fn plan_univ_batch_spec_lens(
    lanes: &[UnivSpecLaneBudget],
    max_dflash_block: usize,
) -> Vec<usize> {
    let b = lanes.len();
    if b == 0 {
        return Vec::new();
    }
    let max_blk = max_dflash_block.clamp(1, 16);
    if max_blk <= 1 || b > 32 {
        return vec![1; b];
    }
    let base_cap = match b {
        1..=4 => 16.min(max_blk),
        5..=8 => 8.min(max_blk),
        9..=16 => 4.min(max_blk),
        17..=32 => 2.min(max_blk),
        _ => 1,
    };
    let mut lens = vec![1usize; b];
    for (i, ln) in lanes.iter().enumerate() {
        if ln.eligible && ln.remaining_tokens > 1 && ln.accept_ema >= UNIV_BATCH_SPEC_MIN_ACCEPT_EMA
        {
            lens[i] = base_cap.min(ln.remaining_tokens).max(1);
        }
    }
    let mut total: usize = lens.iter().sum();
    if total > UNIV_BATCH_SPEC_MAX_ROWS {
        let mut order: Vec<usize> = (0..b).collect();
        order.sort_by(|&a, &b| {
            lanes[a]
                .accept_ema
                .total_cmp(&lanes[b].accept_ema)
                .then_with(|| b.cmp(&a))
        });
        for idx in order {
            if total <= UNIV_BATCH_SPEC_MAX_ROWS {
                break;
            }
            let cut = lens[idx]
                .saturating_sub(1)
                .min(total - UNIV_BATCH_SPEC_MAX_ROWS);
            lens[idx] -= cut;
            total -= cut;
        }
    }
    lens
}

/// Per-slot speculative decode state tracked alongside `ActiveUnivStream` by `slot_id`.
#[derive(Debug, Clone)]
pub(crate) struct UnivSpecLaneMeta {
    pub(crate) has_dflash_ring: bool,
    pub(crate) accept_ema: f32,
    pub(crate) pending_draft: Vec<u32>,
}

impl UnivSpecLaneMeta {
    pub(crate) const fn new(has_dflash_ring: bool) -> Self {
        Self {
            has_dflash_ring,
            accept_ema: 3.0,
            pending_draft: Vec::new(),
        }
    }

    pub(crate) fn update_ema(&mut self, accepted_plus_one: usize) {
        #[allow(clippy::cast_precision_loss)]
        let obs = accepted_plus_one as f32;
        self.accept_ema = (1.0 - EMA_ALPHA) * self.accept_ema + EMA_ALPHA * obs;
    }
}

fn build_univ_penalty_table(
    active: &[ActiveUnivStream],
    vocab: usize,
) -> (Vec<u32>, u32, Vec<u32>) {
    let mut lane_map = vec![NO_INDEX; active.len()];
    let mut num_pen = 0usize;
    for (b, st) in active.iter().enumerate() {
        let p = st.job.params.presence_penalty;
        if p.is_finite() && p != 0.0 {
            lane_map[b] = u32::try_from(num_pen).unwrap_or(NO_INDEX);
            num_pen += 1;
        }
    }
    if num_pen == 0 || vocab == 0 {
        return (Vec::new(), 0, lane_map);
    }
    let mut words = vec![0u32; num_pen * vocab];
    for (b, st) in active.iter().enumerate() {
        let lid = lane_map[b];
        if lid == NO_INDEX {
            continue;
        }
        let base = (lid as usize) * vocab;
        if let Some(seen) = st.state.seen_tokens.as_ref() {
            for &tok in seen {
                let tid = tok as usize;
                if tid < vocab {
                    words[base + tid] = 1;
                }
            }
        }
    }
    (words, u32::try_from(vocab).unwrap_or(0), lane_map)
}

fn build_univ_sample_row(
    params: &UniversalGenParams,
    rng: &mut SplitMix64,
    lane_pen_id: u32,
    lane_row_first: u32,
    row_in_lane: usize,
    draft_child: Option<u32>,
) -> GpuSampleRowDescFfi {
    let temp = if params.temperature.is_finite() && params.temperature > 1e-5 {
        params.temperature
    } else {
        0.0
    };
    let top_p = if params.top_p.is_finite() && params.top_p > 0.0 {
        params.top_p.min(1.0)
    } else {
        1.0
    };
    let min_p = if params.min_p.is_finite() && params.min_p > 0.0 {
        params.min_p
    } else {
        0.0
    };
    let top_k = u32::try_from(params.top_k).unwrap_or(0);
    let has_pen = params.presence_penalty.is_finite() && params.presence_penalty != 0.0;
    let pres_pen = if has_pen {
        params.presence_penalty
    } else {
        0.0
    };

    let u_draw = if temp > 1e-5 { rng.next_f32() } else { 0.0 };
    let (u_accept, draft_child_id, mut row_flags) = match draft_child {
        Some(child) => (
            if temp > 1e-5 { rng.next_f32() } else { 0.0 },
            child,
            ROW_FLAG_SPEC_VERIFY,
        ),
        None => (0.0, NO_INDEX, 0u32),
    };
    if has_pen {
        row_flags |= ROW_FLAG_HAS_PENALTY;
    }
    let ancestors_mask = if has_pen && row_in_lane > 0 {
        row_flags |= ROW_FLAG_HAS_ANCESTORS;
        ((1u32 << row_in_lane) - 1) << 1
    } else {
        0u32
    };

    GpuSampleRowDescFfi {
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
        lane_id: lane_pen_id,
        lane_row_first,
        ancestors_mask,
        mask_row_idx: NO_INDEX,
        exclude_eos: [NO_INDEX; 4],
    }
}

/// Runs ONE lockstep Universal batch decode step with **zero-readback GPU exact sampling**
/// (`0 B` logits readback across both greedy and stochastic/penalized streams).
pub(crate) fn step_univ_batch_sampled<F>(
    sessions: &UnivSessionManager,
    active: &mut Vec<ActiveUnivStream>,
    spec_meta: &mut HashMap<u32, UnivSpecLaneMeta>,
    on_commit: &mut F,
) -> Result<(), ModelError>
where
    F: FnMut(UnivBatchSlotGuard, Vec<u32>, bool),
{
    let (config, tokenizer, eng) = (
        sessions.config(),
        sessions.tokenizer(),
        sessions.model().engine(),
    );
    let (pen_words, pen_stride, pen_map) = build_univ_penalty_table(active, config.vocab_size);
    let (mut slot_ids, mut in_toks, mut rows) = (
        Vec::with_capacity(active.len()),
        Vec::with_capacity(active.len()),
        Vec::with_capacity(active.len()),
    );
    for (b, st) in active.iter_mut().enumerate() {
        let sid = st.slot.slot_id();
        if let Some(m) = spec_meta.get_mut(&sid) {
            m.pending_draft.clear();
        }
        slot_ids.push(sid);
        in_toks.push(st.state.next_tok);
        rows.push(build_univ_sample_row(
            &st.job.params,
            &mut st.state.rng,
            pen_map[b],
            u32::try_from(b).unwrap_or(0),
            0,
            None,
        ));
    }

    let t_step = Instant::now();
    let out = eng
        .decode_batch_sampled(&slot_ids, &in_toks, &rows, &pen_words, pen_stride, &[], 0)
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let step_ms = t_step.elapsed().as_secs_f64() * 1_000.0;
    let kv_after = sessions.pool_stats().total_kv_bytes;
    let fallback_eos = config.eos_token_ids.first().copied().unwrap_or(0);

    let (mut i, mut row) = (0usize, 0usize);
    while i < active.len() {
        let next_tok = out.tokens.get(row).copied().unwrap_or(fallback_eos);
        row += 1;
        let fed = active[i].state.next_tok;
        active[i].state.slot_tokens.push(fed);
        active[i].state.verify_steps += 1;
        active[i].state.accepted_total += 1;
        active[i].state.verify_ms += step_ms;
        if let Some(seen) = active[i].state.seen_tokens.as_mut() {
            seen.insert(next_tok);
        }
        let mut send_ok = true;
        let hit_stop = {
            let entry = &mut active[i];
            let tx_ref = &entry.job.event_tx;
            entry.state.push_token(
                next_tok,
                config,
                tokenizer,
                &entry.job.params.stop,
                &mut |ev| {
                    if tx_ref.send(UnivBatchEvent::Delta(ev)).is_err() {
                        send_ok = false;
                    }
                },
            )
        };
        if hit_stop {
            active[i].state.finish_reason = "stop";
            active[i].state.stopped = true;
        }
        let done = !send_ok
            || hit_stop
            || active[i].state.comp_ids.len() >= active[i].job.params.max_tokens
            || active[i].job.cancel.is_cancelled()
            || active[i].job.event_tx.is_closed();
        if done {
            let finished = active.remove(i);
            spec_meta.remove(&finished.slot.slot_id());
            finish_active_stream(finished, config, kv_after, on_commit);
        } else {
            active[i].state.next_tok = next_tok;
            i += 1;
        }
    }
    Ok(())
}

/// Result of walking one Universal lane's lossless Leviathan verification chain `[0..L_b)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UnivChainWalk {
    pub(crate) commit_indices: Vec<u32>,
    pub(crate) accepted_drafts: usize,
    pub(crate) emitted_count: usize,
    pub(crate) last_emitted: u32,
    pub(crate) done: bool,
}

/// Walks one Universal lane's verified draft chain `[draft_0, ..., draft_{L-1}]`, clamping `keep`
/// cleanly on EOS, stop sequence, or `max_tokens` budget so no token is ever over-committed.
pub(crate) fn walk_univ_verified_chain<F>(
    draft_tokens: &[u32],
    row_tokens: &[u32],
    row_accepted: &[u32],
    mut on_token: F,
) -> UnivChainWalk
where
    F: FnMut(u32) -> bool,
{
    if draft_tokens.is_empty() {
        return UnivChainWalk {
            commit_indices: Vec::new(),
            accepted_drafts: 0,
            emitted_count: 0,
            last_emitted: 0,
            done: true,
        };
    }
    let l = draft_tokens.len();
    let mut commit_indices = Vec::with_capacity(l);
    commit_indices.push(0u32);
    let (mut accepted_drafts, mut emitted_count, mut last_emitted, mut done) =
        (0usize, 0usize, draft_tokens[0], false);
    for j in 0..l {
        let is_accepted_edge = j + 1 < l && row_accepted.get(j).copied().unwrap_or(0) != 0;
        let emitted = if is_accepted_edge {
            draft_tokens[j + 1]
        } else {
            row_tokens.get(j).copied().unwrap_or(draft_tokens[0])
        };
        last_emitted = emitted;
        emitted_count += 1;
        if on_token(emitted) {
            done = true;
            break;
        }
        if is_accepted_edge {
            accepted_drafts += 1;
            commit_indices.push(u32::try_from(j + 1).unwrap_or(0));
        } else {
            break;
        }
    }
    UnivChainWalk {
        commit_indices,
        accepted_drafts,
        emitted_count,
        last_emitted,
        done,
    }
}

/// Runs ONE Universal batched multi-lane speculative step (`B = 2..32`, `sum(L_b) <= 64`)
/// with fused zero-readback GPU exact sampling + 1-CB batched KV commit & `DFlash2` draft.
#[allow(clippy::too_many_lines)]
pub(crate) fn step_univ_batch_speculative<F>(
    sessions: &UnivSessionManager,
    active: &mut Vec<ActiveUnivStream>,
    spec_meta: &mut HashMap<u32, UnivSpecLaneMeta>,
    on_commit: &mut F,
) -> Result<(), ModelError>
where
    F: FnMut(UnivBatchSlotGuard, Vec<u32>, bool),
{
    let eng = sessions.model().engine();
    if !eng.has_dflash() || active.len() < 2 {
        return step_univ_batch_sampled(sessions, active, spec_meta, on_commit);
    }
    let max_blk = eng.optimal_dflash_block().clamp(1, 16);
    let budgets: Vec<UnivSpecLaneBudget> = active
        .iter()
        .map(|st| {
            let meta = spec_meta.get(&st.slot.slot_id());
            UnivSpecLaneBudget {
                eligible: meta.is_some_and(|m| m.has_dflash_ring),
                accept_ema: meta.map_or(3.0, |m| m.accept_ema),
                remaining_tokens: st
                    .job
                    .params
                    .max_tokens
                    .saturating_sub(st.state.comp_ids.len()),
            }
        })
        .collect();
    let planned = plan_univ_batch_spec_lens(&budgets, max_blk);
    if planned.iter().all(|&l| l <= 1) {
        return step_univ_batch_sampled(sessions, active, spec_meta, on_commit);
    }

    let (config, tokenizer, b): (&UniversalConfig, _, usize) =
        (sessions.config(), sessions.tokenizer(), active.len());
    let (mut lane_tokens, mut lane_descs, mut row_offsets) = (
        Vec::with_capacity(b),
        Vec::with_capacity(b),
        Vec::with_capacity(b),
    );
    let (mut flat_toks, mut flat_parents, mut row_cur) = (Vec::new(), Vec::new(), 0u32);
    for (i, st) in active.iter().enumerate() {
        let (sid, cap) = (st.slot.slot_id(), planned[i]);
        let toks = if cap > 1
            && let Some(m) = spec_meta.get(&sid)
            && m.pending_draft.len() >= 2
            && m.pending_draft[0] == st.state.next_tok
        {
            m.pending_draft[..m.pending_draft.len().min(cap)].to_vec()
        } else {
            vec![st.state.next_tok]
        };
        let l = toks.len();
        row_offsets.push(row_cur as usize);
        lane_descs.push(UnivBatchSpecLaneDesc {
            slot_id: sid,
            row_off: row_cur,
            len: u32::try_from(l).unwrap_or(1),
        });
        for (j, &t) in toks.iter().enumerate() {
            flat_toks.push(t);
            flat_parents.push(if j == 0 {
                -1
            } else {
                i8::try_from(j - 1).unwrap_or(0)
            });
        }
        row_cur += u32::try_from(l).unwrap_or(1);
        lane_tokens.push(toks);
    }

    let (pen_words, pen_stride, pen_map) = build_univ_penalty_table(active, config.vocab_size);
    let mut sample_rows = Vec::with_capacity(flat_toks.len());
    for (i, st) in active.iter_mut().enumerate() {
        let (l, r0) = (
            lane_tokens[i].len(),
            u32::try_from(row_offsets[i]).unwrap_or(0),
        );
        for j in 0..l {
            let child = lane_tokens[i].get(j + 1).copied();
            sample_rows.push(build_univ_sample_row(
                &st.job.params,
                &mut st.state.rng,
                pen_map[i],
                r0,
                j,
                child,
            ));
        }
    }

    let t_verify = Instant::now();
    let verify_out = eng
        .forward_batch_spec(
            &lane_descs,
            &flat_toks,
            &flat_parents,
            &sample_rows,
            &pen_words,
            pen_stride,
            &[],
            0,
            true,
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let verify_ms = t_verify.elapsed().as_secs_f64() * 1_000.0;

    let mut walks = Vec::with_capacity(b);
    for (i, st) in active.iter_mut().enumerate() {
        let (off, l) = (row_offsets[i], lane_tokens[i].len());
        let mut send_ok = true;
        let walk = walk_univ_verified_chain(
            &lane_tokens[i],
            &verify_out.tokens[off..off + l],
            &verify_out.accepted[off..off + l],
            |tok| {
                if let Some(seen) = st.state.seen_tokens.as_mut() {
                    seen.insert(tok);
                }
                let tx_ref = &st.job.event_tx;
                let hit_stop =
                    st.state
                        .push_token(tok, config, tokenizer, &st.job.params.stop, &mut |ev| {
                            if tx_ref.send(UnivBatchEvent::Delta(ev)).is_err() {
                                send_ok = false;
                            }
                        });
                if hit_stop {
                    st.state.finish_reason = "stop";
                    st.state.stopped = true;
                }
                !send_ok
                    || hit_stop
                    || st.state.comp_ids.len() >= st.job.params.max_tokens
                    || st.job.cancel.is_cancelled()
                    || st.job.event_tx.is_closed()
            },
        );
        for &ci in &walk.commit_indices {
            st.state.slot_tokens.push(lane_tokens[i][ci as usize]);
        }
        st.state.next_tok = walk.last_emitted;
        st.state.verify_steps += 1;
        st.state.accepted_total += walk.emitted_count;
        st.state.verify_ms += verify_ms;
        st.state.effective_block = st.state.effective_block.max(l);
        if let Some(m) = spec_meta.get_mut(&st.slot.slot_id()) {
            if l > 1 {
                m.update_ema(walk.accepted_drafts + 1);
            }
            m.pending_draft.clear();
        }
        walks.push(walk);
    }

    let next_budgets: Vec<UnivSpecLaneBudget> = active
        .iter()
        .enumerate()
        .map(|(i, st)| {
            let meta = spec_meta.get(&st.slot.slot_id());
            UnivSpecLaneBudget {
                eligible: !walks[i].done && meta.is_some_and(|m| m.has_dflash_ring),
                accept_ema: meta.map_or(3.0, |m| m.accept_ema),
                remaining_tokens: st
                    .job
                    .params
                    .max_tokens
                    .saturating_sub(st.state.comp_ids.len()),
            }
        })
        .collect();
    let next_lens = plan_univ_batch_spec_lens(&next_budgets, max_blk);
    let mut commit_lanes = Vec::with_capacity(b);
    for (i, st) in active.iter().enumerate() {
        let sid = st.slot.slot_id();
        let has_ring = spec_meta.get(&sid).is_some_and(|m| m.has_dflash_ring);
        let mut cidx = [0u32; 16];
        for (k, &ci) in walks[i].commit_indices.iter().take(16).enumerate() {
            cidx[k] = ci;
        }
        let next_k = if !walks[i].done && has_ring && next_lens[i] >= 2 {
            u32::try_from(next_lens[i]).unwrap_or(0)
        } else {
            0
        };
        commit_lanes.push(UnivBatchDFlashLaneDesc {
            slot_id: sid,
            keep: u32::try_from(walks[i].commit_indices.len()).unwrap_or(1),
            commit_idx: cidx,
            anchor_id: st.state.next_tok,
            draft_block_size: next_k,
            scatter_taps: !walks[i].done && has_ring,
        });
    }

    let t_draft = Instant::now();
    let df_out = eng
        .dflash_batch_commit_draft(&commit_lanes)
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let draft_ms = t_draft.elapsed().as_secs_f64() * 1_000.0;
    for (i, st) in active.iter_mut().enumerate() {
        st.state.draft_ms += draft_ms;
        let (off, len) = (
            df_out.lane_off.get(i).copied().unwrap_or(0) as usize,
            df_out.lane_len.get(i).copied().unwrap_or(0) as usize,
        );
        if len >= 2
            && let Some(slice) = df_out.draft_ids.get(off..off + len)
            && let Some(m) = spec_meta.get_mut(&st.slot.slot_id())
        {
            m.pending_draft = slice.to_vec();
        }
    }

    let kv_after = sessions.pool_stats().total_kv_bytes;
    for idx in (0..active.len()).rev() {
        if walks[idx].done {
            let finished = active.remove(idx);
            spec_meta.remove(&finished.slot.slot_id());
            finish_active_stream(finished, config, kv_after, on_commit);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn univ_budget_planner_respects_64_row_cap_and_ema_throttle() {
        let mk = |eligible, accept_ema, remaining_tokens| UnivSpecLaneBudget {
            eligible,
            accept_ema,
            remaining_tokens,
        };
        assert_eq!(
            plan_univ_batch_spec_lens(&[mk(true, 4.0, 64); 4], 16),
            vec![16; 4]
        );
        assert_eq!(
            plan_univ_batch_spec_lens(&[mk(true, 4.0, 64); 8], 16),
            vec![8; 8]
        );
        assert_eq!(
            plan_univ_batch_spec_lens(&[mk(true, 4.0, 64); 16], 16),
            vec![4; 16]
        );
        assert_eq!(
            plan_univ_batch_spec_lens(&[mk(true, 4.0, 64); 32], 16),
            vec![2; 32]
        );
        assert_eq!(
            plan_univ_batch_spec_lens(
                &[
                    mk(true, 4.0, 64),
                    mk(true, 1.1, 64),
                    mk(false, 4.0, 64),
                    mk(true, 4.0, 1)
                ],
                16
            ),
            vec![16, 1, 1, 1]
        );
        for b in 1..=32 {
            let plan = plan_univ_batch_spec_lens(&vec![mk(true, 3.0, 128); b], 16);
            assert_eq!(plan.len(), b);
            assert!(plan.iter().sum::<usize>() <= UNIV_BATCH_SPEC_MAX_ROWS);
        }
    }

    #[test]
    fn univ_chain_walk_handles_full_accept_mid_reject_and_budget_stop() {
        let draft = [10u32, 11, 12, 13];
        let full = walk_univ_verified_chain(&draft, &[11, 12, 13, 99], &[1, 1, 1, 0], |_| false);
        assert_eq!(full.commit_indices, vec![0, 1, 2, 3]);
        assert_eq!(full.accepted_drafts, 3);
        assert_eq!(full.emitted_count, 4);
        assert_eq!(full.last_emitted, 99);
        assert!(!full.done);

        let mid = walk_univ_verified_chain(&draft, &[11, 77, 88, 99], &[1, 0, 1, 0], |_| false);
        assert_eq!(mid.commit_indices, vec![0, 1]);
        assert_eq!(mid.last_emitted, 77);

        let mut seen = 0usize;
        let stop = walk_univ_verified_chain(&draft, &[11, 12, 13, 99], &[1, 1, 1, 0], |_| {
            seen += 1;
            seen >= 2
        });
        assert_eq!(stop.commit_indices, vec![0, 1]);
        assert_eq!(stop.emitted_count, 2);
        assert!(stop.done);
    }
}
