//! Continuous batching scheduler (`BatchScheduler`) for multi-stream Direct Metal 3/4 decode.
//!
//! Orchestrates:
//! - Non-blocking request arrival draining + cooperative cancellation across all queues.
//! - Dynamic RAM admission backpressure (`est_stream_cache_bytes` vs `soft_ceiling_bytes`).
//! - Interleaved chunked prefill with per-tick token budgets and `HYPIC` shared-prefix reuse.
//! - Zero-copy heterogeneous `B`-stream decode (`ArgmaxOnly` / `LogitsOnly` / `LogitsAndArgmax`).
//! - Seamless demotion back to `B == 1` `DFlash2` speculative decode when concurrency drains to 1.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;

use oxil_backend::{ComputeBackend, TokenId};
use oxil_models::{BatchLogitsMode, Qwen4Cache, Qwen4MoeModel};
use tokio::sync::mpsc;

use crate::batch_slot::{
    ActiveSlot, InflightPrefill, apply_sampled_token, finalize_slot, finish_prefill_to_slot,
    prepare_inflight_prefill, sample_batch_rows, step_inflight_prefill,
    step_inflight_prefill_packed_batch,
};
use crate::decode_dispatch::run_decode_loop_yieldable;
use crate::memory::{MemoryPressureLevel, est_stream_cache_bytes};
use crate::reclaim::{
    effective_soft_ceiling_bytes, evaluate_reclaim_pressure, finish_turn_housekeeping,
    measure_and_publish, reclaim_memory,
};
use crate::runtime::WorkerRuntime;
use crate::sampler::BatchPrunePlan;
use crate::types::{EngineError, GenerationEvent};
use crate::worker::{ActiveGuard, InflightGuard, PendingGuard, WorkerCmd, WorkerJob};

const TIGHT_CEILING_BYTES: u64 = 28 * 1024 * 1024 * 1024;
const PREFILL_BUDGET_TIGHT: usize = 512;
const PREFILL_BUDGET_NORMAL: usize = 1_024;
const PREFILL_BUDGET_IDLE: usize = 2_048;
const DEMOTE_MIN_REMAINING_TOKENS: usize = 16;

/// Queued chat job awaiting admission into continuous batching.
pub(crate) struct PendingJob {
    pub(crate) job: Box<WorkerJob>,
    pub(crate) inflight_guard: InflightGuard,
    pub(crate) pending_guard: PendingGuard,
}

/// Runs continuous batching until `active`, `prefilling`, and `pending` are completely drained.
#[allow(clippy::too_many_lines)]
pub(crate) fn run_batch_until_drained(
    rt: &mut WorkerRuntime,
    cmd_rx: &mut mpsc::UnboundedReceiver<WorkerCmd>,
    mut active: Vec<ActiveSlot>,
    mut pending: VecDeque<PendingJob>,
) {
    let mut prefilling: Option<InflightPrefill> = None;
    let mut had_any_media = active.iter().any(|s| s.turn_had_media);

    while !active.is_empty() || prefilling.is_some() || !pending.is_empty() {
        // 1. Drain any newly arrived commands without blocking active GPU decode.
        drain_incoming_cmds(rt, cmd_rx, &mut pending);

        // 2. Evict cancelled requests immediately from pending, prefilling, and active sets.
        prune_cancelled(rt, &mut pending, &mut prefilling, &mut active);

        if active.is_empty() && prefilling.is_none() && pending.is_empty() {
            break;
        }

        // 3. Demote back to `B == 1` speculative `DFlash2` when concurrency drains to 1 with
        //    enough tokens left to amortize the transition.
        if active.len() == 1
            && prefilling.is_none()
            && pending.is_empty()
            && rt.pending_chats.load(Ordering::Acquire) == 0
            && can_demote_to_dflash(rt, &active[0])
        {
            Qwen4MoeModel::clear_direct_batch_residency();
            let slot = active.remove(0);
            if let Some(repromoted) = run_demoted_dflash_slot(rt, slot) {
                active.push(repromoted);
            }
            continue;
        }

        // 4. Admit + interleave chunked or ragged packed prefill up to this tick's token budget.
        let mut prefill_budget = choose_prefill_tick_budget(rt, active.is_empty());
        while prefill_budget > 0 {
            if prefilling.is_none() {
                let slots_left = rt.max_batch_size.saturating_sub(active.len());
                if slots_left == 0 || pending.is_empty() {
                    break;
                }
                if pending.len() >= 2 && slots_left >= 2 {
                    let pack_cap = rt.model.prefill_pack_token_cap(&rt.backend);
                    let token_limit = if active.len() <= 1 {
                        pack_cap
                    } else {
                        prefill_budget.min(pack_cap)
                    };
                    let max_pack = slots_left.min(oxil_models::DIRECT_BATCH_MAX_STREAMS);
                    let (mut pack_group, packed_tokens, parked) = gather_packable_prefills(
                        rt,
                        &mut pending,
                        !active.is_empty(),
                        max_pack,
                        token_limit,
                        &mut had_any_media,
                    );
                    if let Some(next_ip) = parked {
                        prefilling = Some(next_ip);
                    }
                    if pack_group.len() >= 2 {
                        match step_inflight_prefill_packed_batch(rt, &mut pack_group) {
                            Ok(dones) => {
                                prefill_budget =
                                    prefill_budget.saturating_sub(packed_tokens.max(16));
                                for (ip, done) in pack_group.into_iter().zip(dones) {
                                    if let Some(slot) = finish_prefill_to_slot(rt, ip, done) {
                                        active.push(slot);
                                    }
                                }
                                drain_incoming_cmds(rt, cmd_rx, &mut pending);
                            }
                            Err(err) => {
                                let msg = err.to_string();
                                for ip in pack_group {
                                    let tx = ip.job.events_tx;
                                    drop(ip.active_guard);
                                    drop(ip.inflight_guard);
                                    let _ = tx.send(GenerationEvent::Error(EngineError::Model(
                                        oxil_models::ModelError::InvalidShape(msg.clone()),
                                    )));
                                }
                            }
                        }
                        if prefilling.is_none() {
                            continue;
                        }
                        break;
                    }
                    if let Some(solo_ip) = pack_group.pop() {
                        if prefilling.is_none() {
                            prefilling = Some(solo_ip);
                        } else if solo_ip.job.req.cancel.is_cancelled() {
                            cancel_inflight_prefill(solo_ip);
                            continue;
                        } else {
                            // Keep FIFO order: finish `solo_ip` in ONE pass via `step_inflight_prefill_packed_batch`
                            // (avoiding multi-chunk splits on `[sys, user, asst]`) while `prefilling` stays parked.
                            let mut single = [solo_ip];
                            match step_inflight_prefill_packed_batch(rt, &mut single) {
                                Ok(mut dones) => {
                                    let [solo_ip] = single;
                                    if let Some(done) = dones.pop() {
                                        let spent = done.report.recomputed_tokens.max(16);
                                        prefill_budget = prefill_budget.saturating_sub(spent);
                                        if let Some(slot) =
                                            finish_prefill_to_slot(rt, solo_ip, done)
                                        {
                                            active.push(slot);
                                        }
                                        drain_incoming_cmds(rt, cmd_rx, &mut pending);
                                    }
                                }
                                Err(err) => {
                                    let [solo_ip] = single;
                                    let tx = solo_ip.job.events_tx;
                                    drop(solo_ip.active_guard);
                                    drop(solo_ip.inflight_guard);
                                    let _ = tx.send(GenerationEvent::Error(err));
                                }
                            }
                            continue;
                        }
                    } else if prefilling.is_none() {
                        break;
                    }
                } else {
                    if !can_admit_next_pending(rt, &pending[0].job, !active.is_empty(), 0) {
                        break;
                    }
                    let Some(next_pending) = pending.pop_front() else {
                        break;
                    };
                    drop(next_pending.pending_guard);
                    let active_guard =
                        ActiveGuard::acquire(std::sync::Arc::clone(&rt.active_requests));
                    match prepare_inflight_prefill(
                        rt,
                        next_pending.job,
                        next_pending.inflight_guard,
                        active_guard,
                    ) {
                        Ok(ip) => {
                            had_any_media |= ip.turn_had_media;
                            prefilling = Some(ip);
                        }
                        Err((err, job, inflight_guard, active_guard, media)) => {
                            had_any_media |= media;
                            drop(active_guard);
                            drop(inflight_guard);
                            let _ = job.events_tx.send(GenerationEvent::Error(err));
                            continue;
                        }
                    }
                }
            }

            let Some(mut ip) = prefilling.take() else {
                break;
            };
            if ip.job.req.cancel.is_cancelled() {
                cancel_inflight_prefill(ip);
                continue;
            }
            match step_inflight_prefill(rt, &mut ip, prefill_budget) {
                Ok(None) => {
                    // Long prompt still has sub-chunks left: yield immediately to 1 decode step.
                    prefilling = Some(ip);
                    break;
                }
                Ok(Some(done)) => {
                    let spent = done.report.recomputed_tokens.max(16);
                    prefill_budget = prefill_budget.saturating_sub(spent);
                    if let Some(slot) = finish_prefill_to_slot(rt, ip, done) {
                        active.push(slot);
                    }
                    // Drain again so newly arrived requests join immediately if slots remain.
                    drain_incoming_cmds(rt, cmd_rx, &mut pending);
                }
                Err(err) => {
                    let tx = ip.job.events_tx;
                    drop(ip.active_guard);
                    drop(ip.inflight_guard);
                    let _ = tx.send(GenerationEvent::Error(err));
                }
            }
        }

        // 5. Execute ONE fused Direct Metal 3/4 continuous-batch decode step across all `active`.
        if active.is_empty() {
            continue;
        }
        if let Err(err) = step_active_batch(rt, &mut active) {
            tracing::error!(
                batch_size = active.len(),
                error = %err,
                "batched decode step failed; failing active batch cleanly"
            );
            // Clear per-stream Metal 4 residency sets BEFORE dropping active caches so MLX never
            // frees or recycles buffers while still committed in a residency set.
            Qwen4MoeModel::clear_direct_batch_residency();
            let msg = err.to_string();
            for slot in active.drain(..) {
                let tx = slot.job.events_tx;
                drop(slot.cache);
                drop(slot.active_guard);
                drop(slot.inflight_guard);
                let _ = tx.send(GenerationEvent::Error(EngineError::Model(
                    oxil_models::ModelError::InvalidShape(msg.clone()),
                )));
            }
            rt.backend.clear_cache();
        }
    }

    // Drain cleanup: release cached Metal 4 residency sets and run idle housekeeping.
    oxil_backend::oxil_metal::clear_transient_residency();
    Qwen4MoeModel::clear_direct_batch_residency();
    rt.backend.clear_cache();
    finish_turn_housekeeping(rt, had_any_media, true);
}

fn drain_incoming_cmds(
    rt: &mut WorkerRuntime,
    cmd_rx: &mut mpsc::UnboundedReceiver<WorkerCmd>,
    pending: &mut VecDeque<PendingJob>,
) {
    while let Ok(cmd) = cmd_rx.try_recv() {
        match cmd {
            WorkerCmd::Reclaim { hard, reply } => {
                if reply.is_closed() {
                    let (gpu, phys) = measure_and_publish(rt);
                    if evaluate_reclaim_pressure(rt, gpu, phys, 0) == MemoryPressureLevel::Ok {
                        continue;
                    }
                }
                let stats = reclaim_memory(rt, hard, false, 0);
                let _ = reply.send((stats.gpu_after, stats.phys_after));
            }
            WorkerCmd::Chat(job) => {
                pending.push_back(PendingJob {
                    job,
                    inflight_guard: InflightGuard::adopt(std::sync::Arc::clone(&rt.inflight_chats)),
                    pending_guard: PendingGuard::adopt(std::sync::Arc::clone(&rt.pending_chats)),
                });
            }
        }
    }
}

fn prune_cancelled(
    rt: &mut WorkerRuntime,
    pending: &mut VecDeque<PendingJob>,
    prefilling: &mut Option<InflightPrefill>,
    active: &mut Vec<ActiveSlot>,
) {
    let mut kept_pending = VecDeque::with_capacity(pending.len());
    while let Some(p) = pending.pop_front() {
        if p.job.req.cancel.is_cancelled() {
            let id = p.job.req.id;
            let tx = p.job.events_tx;
            drop(p.pending_guard);
            drop(p.inflight_guard);
            let _ = tx.send(GenerationEvent::Error(EngineError::Cancelled(id)));
        } else {
            kept_pending.push_back(p);
        }
    }
    *pending = kept_pending;

    if let Some(ip) = prefilling.take() {
        if ip.job.req.cancel.is_cancelled() {
            cancel_inflight_prefill(ip);
        } else {
            *prefilling = Some(ip);
        }
    }

    let mut idx = 0usize;
    while idx < active.len() {
        if active[idx].is_cancelled() {
            let slot = active.remove(idx);
            finalize_slot(rt, slot, true);
        } else {
            idx += 1;
        }
    }
}

fn cancel_inflight_prefill(ip: InflightPrefill) {
    let id = ip.job.req.id;
    let tx = ip.job.events_tx;
    drop(ip.active_guard);
    drop(ip.inflight_guard);
    let _ = tx.send(GenerationEvent::Error(EngineError::Cancelled(id)));
}

fn choose_prefill_tick_budget(rt: &WorkerRuntime, active_empty: bool) -> usize {
    if active_empty {
        return PREFILL_BUDGET_IDLE;
    }
    let ceiling = rt.memory_guard.ceiling().as_bytes();
    let (gpu, phys) = measure_and_publish(rt);
    let pressure = evaluate_reclaim_pressure(rt, gpu, phys, 0);
    if (ceiling > 0 && ceiling <= TIGHT_CEILING_BYTES) || pressure != MemoryPressureLevel::Ok {
        PREFILL_BUDGET_TIGHT
    } else {
        PREFILL_BUDGET_NORMAL
    }
}

fn rough_prompt_tokens_estimate(job: &WorkerJob, max_ctx: usize) -> usize {
    let chars: usize = job
        .req
        .messages
        .iter()
        .map(|m| m.content.len() + m.reasoning_content.as_deref().map_or(0, str::len))
        .sum();
    (chars / 3).saturating_add(64).min(max_ctx)
}

fn gather_packable_prefills(
    rt: &mut WorkerRuntime,
    pending: &mut VecDeque<PendingJob>,
    has_active_streams: bool,
    max_streams: usize,
    token_limit: usize,
    had_any_media: &mut bool,
) -> (Vec<InflightPrefill>, usize, Option<InflightPrefill>) {
    let mut group: Vec<InflightPrefill> = Vec::with_capacity(max_streams.min(pending.len()));
    let mut packed_tokens = 0usize;
    let mut reserved_bytes = 0u64;
    let mut parked: Option<InflightPrefill> = None;

    while group.len() < max_streams && !pending.is_empty() {
        let est_prompt = rough_prompt_tokens_estimate(&pending[0].job, rt.max_context_tokens);
        let est_bytes =
            est_stream_cache_bytes(est_prompt, pending[0].job.req.max_tokens.max(1), rt.kv_mode);
        let has_live = has_active_streams || !group.is_empty();
        if !can_admit_next_pending(rt, &pending[0].job, has_live, reserved_bytes) {
            break;
        }
        let Some(next_pending) = pending.pop_front() else {
            break;
        };
        drop(next_pending.pending_guard);
        let active_guard = ActiveGuard::acquire(std::sync::Arc::clone(&rt.active_requests));
        let ip = match prepare_inflight_prefill(
            rt,
            next_pending.job,
            next_pending.inflight_guard,
            active_guard,
        ) {
            Ok(ip) => ip,
            Err((err, job, inflight_guard, active_guard, media)) => {
                *had_any_media |= media;
                drop(active_guard);
                drop(inflight_guard);
                let _ = job.events_tx.send(GenerationEvent::Error(err));
                continue;
            }
        };
        *had_any_media |= ip.turn_had_media;
        if ip.job.req.cancel.is_cancelled() {
            cancel_inflight_prefill(ip);
            continue;
        }
        let Some(rem_len) = ip.packable_remaining_len() else {
            // Stop immediately on non-packable requests (e.g. swarm stream 0 populating HYPIC,
            // long prompt >= 2K, multimodal, or SuffixStitch) so downstream requests reuse HYPIC.
            parked = Some(ip);
            break;
        };
        if rem_len > token_limit || (!group.is_empty() && packed_tokens + rem_len > token_limit) {
            parked = Some(ip);
            break;
        }
        packed_tokens += rem_len;
        reserved_bytes = reserved_bytes.saturating_add(est_bytes);
        group.push(ip);
        if packed_tokens >= token_limit {
            break;
        }
    }
    (group, packed_tokens, parked)
}

fn can_admit_next_pending(
    rt: &mut WorkerRuntime,
    job: &WorkerJob,
    has_active_streams: bool,
    extra_reserved_bytes: u64,
) -> bool {
    if !has_active_streams {
        return true;
    }
    let soft_limit = effective_soft_ceiling_bytes(rt);
    if soft_limit == u64::MAX {
        return true;
    }
    let est_prompt = rough_prompt_tokens_estimate(job, rt.max_context_tokens);
    let est_bytes = est_stream_cache_bytes(est_prompt, job.req.max_tokens.max(1), rt.kv_mode)
        .saturating_add(extra_reserved_bytes);
    let (gpu, phys) = measure_and_publish(rt);
    if gpu
        .as_bytes()
        .max(phys.as_bytes())
        .saturating_add(est_bytes)
        <= soft_limit
    {
        return true;
    }
    let stats = reclaim_memory(rt, false, false, est_bytes);
    if stats
        .gpu_after
        .as_bytes()
        .max(stats.phys_after.as_bytes())
        .saturating_add(est_bytes)
        <= soft_limit
    {
        return true;
    }
    // Batch text streams do not use `HotSessionPool`: release Metal 4 transient residency before
    // evicting an idle solo MRU hot session so freed KV buffers are never left committed.
    oxil_backend::oxil_metal::clear_transient_residency();
    if rt.hot_pool.evict_all() > 0 {
        rt.backend.clear_cache();
        let (gpu2, phys2) = measure_and_publish(rt);
        return gpu2
            .as_bytes()
            .max(phys2.as_bytes())
            .saturating_add(est_bytes)
            <= soft_limit;
    }
    false
}

fn can_demote_to_dflash(rt: &WorkerRuntime, slot: &ActiveSlot) -> bool {
    rt.dflash.is_some()
        && slot.constrained.is_none()
        && !slot.sampler.params().has_presence_penalty()
        && slot.remaining_tokens() >= DEMOTE_MIN_REMAINING_TOKENS
}

fn run_demoted_dflash_slot(rt: &mut WorkerRuntime, mut slot: ActiveSlot) -> Option<ActiveSlot> {
    let df = rt.dflash.as_ref()?;
    let mut ring = df.new_ring();
    ring.advance_skipped_prefix(slot.committed_tokens.len());
    let mut sampling = slot.job.req.sampling.clone();
    sampling.seed = Some(slot.sampler.rng_state());

    let remaining = slot.remaining_tokens();
    let can_batch = rt.max_batch_size > 1;
    let cancel = slot.job.req.cancel.clone();
    let res = run_decode_loop_yieldable(
        &rt.backend,
        &rt.model,
        Some(df),
        Some(&mut ring),
        None,
        None,
        &mut slot.cache,
        &sampling,
        &mut slot.sampler,
        slot.next_input_token,
        None,
        remaining,
        &mut slot.committed_tokens,
        |tok| slot.emitter.push_token(&rt.tokenizer, tok),
        || cancel.is_cancelled(),
        || can_batch && rt.pending_chats.load(Ordering::Acquire) > 0,
    );
    // Clear Metal 4 transient residency (both DFlash2 ring + Qwen4 cache) BEFORE dropping `ring`,
    // finalizing/dropping `slot.cache`, or returning `slot` to continuous batching.
    oxil_backend::oxil_metal::clear_transient_residency();
    drop(ring);
    match res {
        Ok(outcome) => {
            if let Some(s) = outcome.prng_state {
                slot.sampler.set_rng_state(s);
            }
            if let Some(stats) = outcome.stats {
                slot.mtp_stats = Some(stats);
            }
            if outcome.yielded
                && slot.remaining_tokens() > 0
                && !slot.is_cancelled()
                && slot.emitter.finish_reason.is_none()
            {
                slot.next_input_token = outcome.next_input_token;
                return Some(slot);
            }
            finalize_slot(rt, slot, false);
            None
        }
        Err(err) => {
            let tx = slot.job.events_tx;
            drop(slot.cache);
            drop(slot.active_guard);
            drop(slot.inflight_guard);
            let _ = tx.send(GenerationEvent::Error(err));
            None
        }
    }
}

fn step_active_batch(
    rt: &mut WorkerRuntime,
    active: &mut Vec<ActiveSlot>,
) -> Result<(), EngineError> {
    let vocab_len = rt.tokenizer.vocab_size();
    let mut any_argmax = false;
    let mut any_logits = false;
    for slot in active.iter() {
        match slot.batch_prune_plan(vocab_len) {
            BatchPrunePlan::UseGpuArgmax => any_argmax = true,
            BatchPrunePlan::GpuPrune { .. } | BatchPrunePlan::FullRowFallback => any_logits = true,
        }
    }
    let mode = match (any_logits, any_argmax) {
        (false, _) => BatchLogitsMode::ArgmaxOnly,
        (true, true) => BatchLogitsMode::LogitsAndArgmax,
        (true, false) => BatchLogitsMode::LogitsOnly,
    };

    let stream_ids: Vec<u64> = active.iter().map(|s| s.stream_id).collect();
    let tokens: Vec<TokenId> = active.iter().map(|s| s.next_input_token).collect();
    let out = {
        let mut caches: Vec<&mut Qwen4Cache> = active.iter_mut().map(|s| &mut s.cache).collect();
        rt.model
            .forward_batch_step(&rt.backend, &stream_ids, &tokens, &mut caches, mode)?
    };

    for (slot, &fed_tok) in active.iter_mut().zip(tokens.iter()) {
        slot.committed_tokens.push(fed_tok);
        slot.batch_steps += 1;
        if slot.batch_steps.is_multiple_of(64) {
            slot.cache.materialize_quest(&rt.backend)?;
        }
    }

    let sampled = sample_batch_rows(&rt.backend, &rt.tokenizer, active, &out)?;
    drop(out);

    let mut finished_indices = Vec::new();
    for (idx, (slot, &tok)) in active.iter_mut().zip(sampled.iter()).enumerate() {
        if !apply_sampled_token(&rt.tokenizer, slot, tok) {
            finished_indices.push(idx);
        }
    }
    // Remove finished slots in reverse order so earlier indices stay valid.
    for idx in finished_indices.into_iter().rev() {
        let slot = active.remove(idx);
        finalize_slot(rt, slot, false);
    }
    Ok(())
}
