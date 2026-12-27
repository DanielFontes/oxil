//! Continuous batching scheduler (`BatchScheduler`) for multi-stream Direct Metal 3/4 decode.
//!
//! Orchestrates request draining, cancellation, `WaitingPrefix` cold swarm coalescing with
//! unrelated short-job bypass, RAM admission backpressure, interleaved chunked/packed prefill,
//! heterogeneous `B`-stream decode, and `B == 1` `DFlash2` demotion.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;

use oxil_backend::{ComputeBackend, TokenId};
use oxil_kv::ChunkReuseMode;
use oxil_models::{
    BatchLogitsMode, Qwen4Cache, Qwen4MoeModel, apply_preserve_thinking, collect_message_media,
};
use tokio::sync::mpsc;

use crate::batch_hot::{DECODE_BURST_WHILE_PREFILLING, decode_first_prefill_budget};
use crate::batch_slot::{
    ActiveSlot, InflightPrefill, PrefillDriverKind, apply_sampled_token, finalize_slot,
    finish_prefill_to_slot, prepare_inflight_prefill, sample_batch_rows, step_inflight_prefill,
    step_inflight_prefill_packed_batch,
};
use crate::batch_waiting_prefix::{MIN_COALESCE_PREFIX_TOKENS, WaitingPrefixQueue};
use crate::decode_dispatch::run_decode_loop_yieldable;
use crate::memory::{MemoryPressureLevel, est_stream_cache_bytes};
use crate::reclaim::{
    effective_soft_ceiling_bytes, evaluate_reclaim_pressure, finish_turn_housekeeping,
    measure_and_publish, reclaim_memory,
};
use crate::runtime::WorkerRuntime;
use crate::sampler::BatchPrunePlan;
use crate::types::{EngineError, GenerationEvent, RequestId};
use crate::worker::{ActiveGuard, InflightGuard, PendingGuard, WorkerCmd, WorkerJob};

const TIGHT_CEILING_BYTES: u64 = 28 * 1024 * 1024 * 1024;
const PREFILL_BUDGET_TIGHT: usize = 512;
const PREFILL_BUDGET_NORMAL: usize = 1_024;
const PREFILL_BUDGET_IDLE: usize = 2_048;
const DEMOTE_MIN_REMAINING_TOKENS: usize = 16;
const BYPASS_MAX_EST_TOKENS: usize = 1_024;

/// Queued chat job awaiting admission into continuous batching.
pub(crate) struct PendingJob {
    pub(crate) job: Box<WorkerJob>,
    pub(crate) inflight_guard: InflightGuard,
    pub(crate) pending_guard: PendingGuard,
}

struct ActiveProducer {
    req_id: RequestId,
    tokens: Vec<TokenId>,
    chunks: Vec<Vec<TokenId>>,
    published_tokens: usize,
}

/// Runs continuous batching until `active`, `prefilling`, `pending`, and `waiting_prefix` drain.
#[allow(clippy::too_many_lines)]
pub(crate) fn run_batch_until_drained(
    rt: &mut WorkerRuntime,
    cmd_rx: &mut mpsc::UnboundedReceiver<WorkerCmd>,
    mut active: Vec<ActiveSlot>,
    mut pending: VecDeque<PendingJob>,
) {
    let (mut prefilling, mut producer): (Option<InflightPrefill>, Option<ActiveProducer>) =
        (None, None);
    let mut waiting_prefix: WaitingPrefixQueue<PendingJob> = WaitingPrefixQueue::new();
    let mut had_any_media = active.iter().any(|s| s.turn_had_media);

    while !active.is_empty()
        || prefilling.is_some()
        || !pending.is_empty()
        || !waiting_prefix.is_empty()
    {
        drain_incoming_cmds(rt, cmd_rx, &mut pending);
        prune_cancelled(
            rt,
            &mut pending,
            &mut waiting_prefix,
            &mut prefilling,
            &mut producer,
            &mut active,
        );
        if prefilling.is_none() && !waiting_prefix.is_empty() {
            producer = None;
            prepend_pending(&mut pending, waiting_prefix.wake_all());
        }
        if active.is_empty() && prefilling.is_none() && pending.is_empty() {
            break;
        }
        if active.len() == 1
            && prefilling.is_none()
            && pending.is_empty()
            && waiting_prefix.is_empty()
            && rt.pending_chats.load(Ordering::Acquire) == 0
            && can_demote_to_dflash(rt, &active[0])
        {
            Qwen4MoeModel::clear_direct_batch_residency();
            if let Some(repromoted) = run_demoted_dflash_slot(rt, active.remove(0)) {
                active.push(repromoted);
            }
            continue;
        }

        let mut prefill_budget = choose_prefill_tick_budget(rt, active.is_empty());
        while prefill_budget > 0 {
            if prefilling.is_none() {
                if !waiting_prefix.is_empty() {
                    producer = None;
                    prepend_pending(&mut pending, waiting_prefix.wake_all());
                }
                let slots_left = rt.max_batch_size.saturating_sub(active.len());
                if slots_left == 0 || pending.is_empty() {
                    break;
                }
                if pending.len() >= 2 && slots_left >= 2 {
                    let pack_cap = rt.model.prefill_pack_token_cap(&rt.backend);
                    let tok_lim = if active.len() <= 1 {
                        pack_cap
                    } else {
                        prefill_budget.min(pack_cap)
                    };
                    let max_pack = slots_left.min(oxil_models::DIRECT_BATCH_MAX_STREAMS);
                    let (mut group, packed_toks, parked) = gather_packable_prefills(
                        rt,
                        &mut pending,
                        !active.is_empty(),
                        max_pack,
                        tok_lim,
                        &mut had_any_media,
                    );
                    if let Some(next_ip) = parked {
                        producer = make_active_producer(rt, &next_ip);
                        prefilling = Some(next_ip);
                    }
                    if group.len() >= 2 {
                        run_packed_group(rt, group, packed_toks, &mut prefill_budget, &mut active);
                        drain_incoming_cmds(rt, cmd_rx, &mut pending);
                        if prefilling.is_none() {
                            continue;
                        }
                        break;
                    }
                    if let Some(solo) = group.pop() {
                        if prefilling.is_none() {
                            producer = make_active_producer(rt, &solo);
                            prefilling = Some(solo);
                        } else if solo.job.req.cancel.is_cancelled() {
                            let id = solo.job.req.id;
                            fail_prefill_one(solo, EngineError::Cancelled(id));
                            continue;
                        } else {
                            run_packed_group(rt, vec![solo], 0, &mut prefill_budget, &mut active);
                            drain_incoming_cmds(rt, cmd_rx, &mut pending);
                            continue;
                        }
                    } else if prefilling.is_none() {
                        break;
                    }
                } else {
                    if !can_admit_next_pending(rt, &pending[0].job, !active.is_empty(), 0) {
                        break;
                    }
                    let Some(next_p) = pending.pop_front() else {
                        break;
                    };
                    drop(next_p.pending_guard);
                    let ag = ActiveGuard::acquire(std::sync::Arc::clone(&rt.active_requests));
                    match prepare_inflight_prefill(rt, next_p.job, next_p.inflight_guard, ag) {
                        Ok(ip) => {
                            had_any_media |= ip.turn_had_media;
                            producer = make_active_producer(rt, &ip);
                            prefilling = Some(ip);
                        }
                        Err((err, job, ig, ag, media)) => {
                            had_any_media |= media;
                            drop(ag);
                            drop(ig);
                            let _ = job.events_tx.send(GenerationEvent::Error(err));
                            continue;
                        }
                    }
                }
            }

            if let Some(ref prod) = producer
                && !pending.is_empty()
            {
                coalesce_and_bypass(
                    rt,
                    &mut pending,
                    &mut waiting_prefix,
                    prod,
                    &mut active,
                    &mut prefill_budget,
                    &mut had_any_media,
                );
            }

            let Some(mut ip) = prefilling.take() else {
                break;
            };
            if ip.job.req.cancel.is_cancelled() {
                let id = ip.job.req.id;
                wake_producer(id, &mut producer, &mut waiting_prefix, &mut pending);
                fail_prefill_one(ip, EngineError::Cancelled(id));
                continue;
            }
            let step_budget = decode_first_prefill_budget(
                prefill_budget,
                active.len(),
                ip.current_context_tokens(),
            );
            match step_inflight_prefill(rt, &mut ip, step_budget) {
                Ok(None) => {
                    if let Some(ref mut prod) = producer {
                        let published = exact_cached_prefix(rt, &prod.chunks);
                        if published > prod.published_tokens {
                            prod.published_tokens = published;
                            let woken =
                                waiting_prefix.wake_ready_for_producer(prod.req_id, published);
                            prepend_pending(&mut pending, woken);
                        }
                    }
                    prefilling = Some(ip);
                    break;
                }
                Ok(Some(done)) => {
                    let req_id = ip.job.req.id;
                    prefill_budget =
                        prefill_budget.saturating_sub(done.report.recomputed_tokens.max(16));
                    if let Some(slot) = finish_prefill_to_slot(rt, ip, done) {
                        active.push(slot);
                    }
                    wake_producer(req_id, &mut producer, &mut waiting_prefix, &mut pending);
                    drain_incoming_cmds(rt, cmd_rx, &mut pending);
                }
                Err(err) => {
                    let req_id = ip.job.req.id;
                    fail_prefill_one(ip, err);
                    wake_producer(req_id, &mut producer, &mut waiting_prefix, &mut pending);
                }
            }
        }

        if active.is_empty() {
            continue;
        }
        let burst = if prefilling.is_some() {
            DECODE_BURST_WHILE_PREFILLING
        } else {
            1
        };
        for burst_step in 0..burst {
            if active.is_empty() {
                break;
            }
            if burst_step > 0 {
                drain_incoming_cmds(rt, cmd_rx, &mut pending);
                prune_cancelled(
                    rt,
                    &mut pending,
                    &mut waiting_prefix,
                    &mut prefilling,
                    &mut producer,
                    &mut active,
                );
                if active.is_empty() {
                    break;
                }
            }
            let step_res = if rt.dflash.is_some() && active.len() >= 2 {
                match crate::batch_spec::try_step_batch_speculative(rt, &mut active) {
                    Ok(true) => Ok(()),
                    Ok(false) => step_active_batch(rt, &mut active),
                    Err(err) => Err(err),
                }
            } else {
                match crate::batch_spec::try_step_batch_sampled_zero_readback(rt, &mut active) {
                    Ok(true) => Ok(()),
                    Ok(false) => step_active_batch(rt, &mut active),
                    Err(err) => Err(err),
                }
            };
            if let Err(err) = step_res {
                tracing::error!(batch_size = active.len(), error = %err, "batched decode failed");
                let _ = oxil_backend::oxil_metal::qwen4_sync();
                Qwen4MoeModel::clear_direct_batch_residency();
                let msg = err.to_string();
                for slot in active.drain(..) {
                    let tx = slot.job.events_tx;
                    drop((slot.cache, slot.dflash_ring));
                    drop(slot.active_guard);
                    drop(slot.inflight_guard);
                    let _ = tx.send(GenerationEvent::Error(EngineError::Model(
                        oxil_models::ModelError::InvalidShape(msg.clone()),
                    )));
                }
                rt.backend.clear_cache();
                break;
            }
        }
    }

    oxil_backend::oxil_metal::clear_transient_residency();
    Qwen4MoeModel::clear_direct_batch_residency();
    rt.backend.clear_cache();
    finish_turn_housekeeping(rt, had_any_media, true);
}

fn run_packed_group(
    rt: &mut WorkerRuntime,
    mut group: Vec<InflightPrefill>,
    packed_tokens: usize,
    prefill_budget: &mut usize,
    active: &mut Vec<ActiveSlot>,
) {
    match step_inflight_prefill_packed_batch(rt, &mut group) {
        Ok(dones) => {
            let spent = if packed_tokens > 0 {
                packed_tokens.max(16)
            } else {
                dones
                    .iter()
                    .map(|d| d.report.recomputed_tokens)
                    .sum::<usize>()
                    .max(16)
            };
            *prefill_budget = prefill_budget.saturating_sub(spent);
            for (ip, done) in group.into_iter().zip(dones) {
                if let Some(slot) = finish_prefill_to_slot(rt, ip, done) {
                    active.push(slot);
                }
            }
        }
        Err(err) => {
            let msg = err.to_string();
            for ip in group {
                fail_prefill_one(
                    ip,
                    EngineError::Model(oxil_models::ModelError::InvalidShape(msg.clone())),
                );
            }
        }
    }
}

fn fail_prefill_one(ip: InflightPrefill, err: EngineError) {
    let tx = ip.job.events_tx;
    drop(ip.active_guard);
    drop(ip.inflight_guard);
    let _ = tx.send(GenerationEvent::Error(err));
}

fn drain_incoming_cmds(
    rt: &mut WorkerRuntime,
    cmd_rx: &mut mpsc::UnboundedReceiver<WorkerCmd>,
    pending: &mut VecDeque<PendingJob>,
) {
    while let Ok(cmd) = cmd_rx.try_recv() {
        match cmd {
            WorkerCmd::Reclaim { hard, reply } => {
                let (gpu, phys) = measure_and_publish(rt);
                if reply.is_closed()
                    && evaluate_reclaim_pressure(rt, gpu, phys, 0) == MemoryPressureLevel::Ok
                {
                    continue;
                }
                let s = reclaim_memory(rt, hard, false, 0);
                let _ = reply.send((s.gpu_after, s.phys_after));
            }
            WorkerCmd::Chat(job) => pending.push_back(PendingJob {
                job,
                inflight_guard: InflightGuard::adopt(std::sync::Arc::clone(&rt.inflight_chats)),
                pending_guard: PendingGuard::adopt(std::sync::Arc::clone(&rt.pending_chats)),
            }),
        }
    }
}

fn prune_cancelled(
    rt: &mut WorkerRuntime,
    pending: &mut VecDeque<PendingJob>,
    waiting_prefix: &mut WaitingPrefixQueue<PendingJob>,
    prefilling: &mut Option<InflightPrefill>,
    producer: &mut Option<ActiveProducer>,
    active: &mut Vec<ActiveSlot>,
) {
    let cancel_p = |p: PendingJob| {
        let (id, tx) = (p.job.req.id, p.job.events_tx);
        drop(p.pending_guard);
        drop(p.inflight_guard);
        let _ = tx.send(GenerationEvent::Error(EngineError::Cancelled(id)));
    };
    let mut kept = VecDeque::with_capacity(pending.len());
    while let Some(p) = pending.pop_front() {
        if p.job.req.cancel.is_cancelled() {
            cancel_p(p);
        } else {
            kept.push_back(p);
        }
    }
    *pending = kept;
    for p in waiting_prefix.drain_matching(|p| p.job.req.cancel.is_cancelled()) {
        cancel_p(p);
    }
    if let Some(ip) = prefilling.take() {
        if ip.job.req.cancel.is_cancelled() {
            let id = ip.job.req.id;
            wake_producer(id, producer, waiting_prefix, pending);
            fail_prefill_one(ip, EngineError::Cancelled(id));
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

fn prepend_pending(pending: &mut VecDeque<PendingJob>, woken: Vec<PendingJob>) {
    for p in woken.into_iter().rev() {
        pending.push_front(p);
    }
}

fn wake_producer(
    req_id: RequestId,
    producer: &mut Option<ActiveProducer>,
    waiting_prefix: &mut WaitingPrefixQueue<PendingJob>,
    pending: &mut VecDeque<PendingJob>,
) {
    if producer.as_ref().is_some_and(|p| p.req_id == req_id) {
        *producer = None;
    }
    prepend_pending(pending, waiting_prefix.wake_all_for_producer(req_id));
}

fn job_chunks_and_prefix(rt: &mut WorkerRuntime, job: &WorkerJob) -> (Vec<Vec<TokenId>>, usize) {
    let stripped =
        (!job.req.preserve_thinking).then(|| apply_preserve_thinking(&job.req.messages, false));
    let effective = stripped.as_deref().unwrap_or(&job.req.messages);
    let chunks = rt.token_cache.chunk_chat_with_tools(
        &rt.tokenizer,
        effective,
        &job.req.tools,
        job.req.reasoning_effort,
        rt.chunk_tokens,
    );
    let cached = exact_cached_prefix(rt, &chunks);
    (chunks, cached)
}

fn exact_cached_prefix(rt: &WorkerRuntime, chunks: &[Vec<TokenId>]) -> usize {
    if chunks.is_empty() {
        return 0;
    }
    let refs: Vec<&[TokenId]> = chunks.iter().map(Vec::as_slice).collect();
    rt.store
        .plan(&rt.cache_namespace, &refs)
        .iter()
        .take_while(|p| p.mode == ChunkReuseMode::ExactPrefixBoundary)
        .map(|p| p.token_len)
        .sum()
}

fn make_active_producer(rt: &mut WorkerRuntime, ip: &InflightPrefill) -> Option<ActiveProducer> {
    if !matches!(ip.driver, PrefillDriverKind::Text(_))
        || ip.flat_tokens.len() < MIN_COALESCE_PREFIX_TOKENS
    {
        return None;
    }
    let (chunks, published) = job_chunks_and_prefix(rt, &ip.job);
    (ip.flat_tokens.len().saturating_sub(published) >= MIN_COALESCE_PREFIX_TOKENS).then(|| {
        ActiveProducer {
            req_id: ip.job.req.id,
            tokens: ip.flat_tokens.clone(),
            chunks,
            published_tokens: published,
        }
    })
}

fn coalesce_and_bypass(
    rt: &mut WorkerRuntime,
    pending: &mut VecDeque<PendingJob>,
    waiting_prefix: &mut WaitingPrefixQueue<PendingJob>,
    producer: &ActiveProducer,
    active: &mut Vec<ActiveSlot>,
    prefill_budget: &mut usize,
    had_any_media: &mut bool,
) {
    let spare = rt
        .max_batch_size
        .saturating_sub(active.len() + 1)
        .min(oxil_models::DIRECT_BATCH_MAX_STREAMS);
    let (mut short_q, mut kept) = (VecDeque::new(), VecDeque::with_capacity(pending.len()));
    while let Some(p) = pending.pop_front() {
        if !collect_message_media(&p.job.req.messages).is_empty() {
            kept.push_back(p);
            continue;
        }
        let (chunks, pfx) = job_chunks_and_prefix(rt, &p.job);
        let flat: Vec<TokenId> = chunks.iter().flatten().copied().collect();
        let Err(p) = waiting_prefix.try_park(
            producer.req_id,
            &producer.tokens,
            producer.published_tokens,
            &flat,
            p,
        ) else {
            continue;
        };
        let rem = flat.len().saturating_sub(pfx);
        let cacheable = (chunks.len() >= 3 && chunks[0].len() >= 128)
            || (chunks.len() == 2 && pfx == 0 && chunks[0].len() >= 128 && chunks[1].len() > 32);
        if *prefill_budget > 0
            && short_q.len() < spare
            && (1..=BYPASS_MAX_EST_TOKENS).contains(&rem)
            && !cacheable
        {
            short_q.push_back(p);
        } else {
            kept.push_back(p);
        }
    }
    *pending = kept;
    if short_q.is_empty() {
        return;
    }
    let lim = (*prefill_budget).min(rt.model.prefill_pack_token_cap(&rt.backend));
    let short_n = short_q.len();
    let (group, packed_toks, parked) =
        gather_packable_prefills(rt, &mut short_q, true, short_n, lim, had_any_media);
    while let Some(rem) = short_q.pop_back() {
        pending.push_front(rem);
    }
    if !group.is_empty() {
        run_packed_group(rt, group, packed_toks, prefill_budget, active);
    }
    if let Some(mut ip) = parked {
        loop {
            match step_inflight_prefill(rt, &mut ip, BYPASS_MAX_EST_TOKENS) {
                Ok(None) => {}
                Ok(Some(done)) => {
                    if let Some(slot) = finish_prefill_to_slot(rt, ip, done) {
                        active.push(slot);
                    }
                    break;
                }
                Err(err) => {
                    fail_prefill_one(ip, err);
                    break;
                }
            }
        }
    }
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
    let (mut packed_tokens, mut reserved_bytes, mut parked) = (0usize, 0u64, None);
    while group.len() < max_streams && !pending.is_empty() {
        let est_prompt = rough_prompt_tokens_estimate(&pending[0].job, rt.max_context_tokens);
        let est_bytes =
            est_stream_cache_bytes(est_prompt, pending[0].job.req.max_tokens.max(1), rt.kv_mode);
        let has_live = has_active_streams || !group.is_empty();
        if !can_admit_next_pending(rt, &pending[0].job, has_live, reserved_bytes) {
            break;
        }
        let Some(next_p) = pending.pop_front() else {
            break;
        };
        drop(next_p.pending_guard);
        let ag = ActiveGuard::acquire(std::sync::Arc::clone(&rt.active_requests));
        let ip = match prepare_inflight_prefill(rt, next_p.job, next_p.inflight_guard, ag) {
            Ok(ip) => ip,
            Err((err, job, ig, ag, media)) => {
                *had_any_media |= media;
                drop(ag);
                drop(ig);
                let _ = job.events_tx.send(GenerationEvent::Error(err));
                continue;
            }
        };
        *had_any_media |= ip.turn_had_media;
        if ip.job.req.cancel.is_cancelled() {
            let id = ip.job.req.id;
            fail_prefill_one(ip, EngineError::Cancelled(id));
            continue;
        }
        let Some(rem_len) = ip.packable_remaining_len() else {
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
    let after = stats.gpu_after.as_bytes().max(stats.phys_after.as_bytes());
    if after.saturating_add(est_bytes) <= soft_limit {
        return true;
    }
    oxil_backend::oxil_metal::clear_transient_residency();
    if rt.hot_pool.evict_all() > 0 {
        rt.backend.clear_cache();
        let (g2, p2) = measure_and_publish(rt);
        return g2.as_bytes().max(p2.as_bytes()).saturating_add(est_bytes) <= soft_limit;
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
    let mut ring = crate::batch_spec::take_synced_dflash_ring(
        df,
        slot.dflash_ring.take(),
        slot.committed_tokens.len(),
    );
    slot.pending_draft.clear();
    let mut sampling = slot.job.req.sampling.clone();
    sampling.seed = Some(slot.sampler.rng_state());
    let (rem, can_batch, cancel) = (
        slot.remaining_tokens(),
        rt.max_batch_size > 1,
        slot.job.req.cancel.clone(),
    );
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
        rem,
        &mut slot.committed_tokens,
        |tok| slot.emitter.push_token(&rt.tokenizer, tok),
        || cancel.is_cancelled(),
        || can_batch && rt.pending_chats.load(Ordering::Acquire) > 0,
    );
    oxil_backend::oxil_metal::clear_transient_residency();
    match res {
        Ok(out) => {
            if let Some(s) = out.prng_state {
                slot.sampler.set_rng_state(s);
            }
            if let Some(stats) = out.stats {
                slot.mtp_stats = Some(stats);
            }
            if out.yielded
                && slot.remaining_tokens() > 0
                && !slot.is_cancelled()
                && slot.emitter.finish_reason.is_none()
            {
                slot.next_input_token = out.next_input_token;
                slot.dflash_ring = Some(ring);
                return Some(slot);
            }
            drop(ring);
            finalize_slot(rt, slot, false);
            None
        }
        Err(err) => {
            drop(ring);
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
    let (mut any_argmax, mut any_logits) = (false, false);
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
    let sids: Vec<u64> = active.iter().map(|s| s.stream_id).collect();
    let toks: Vec<TokenId> = active.iter().map(|s| s.next_input_token).collect();
    let mut caches: Vec<&mut Qwen4Cache> = active.iter_mut().map(|s| &mut s.cache).collect();
    let out = rt
        .model
        .forward_batch_step(&rt.backend, &sids, &toks, &mut caches, mode)?;
    drop(caches);
    for (slot, &fed) in active.iter_mut().zip(&toks) {
        slot.committed_tokens.push(fed);
        slot.batch_steps += 1;
        if slot.batch_steps.is_multiple_of(64) {
            slot.cache.materialize_quest(&rt.backend)?;
        }
    }
    let sampled = sample_batch_rows(&rt.backend, &rt.tokenizer, active, &out)?;
    drop(out);
    for idx in (0..active.len()).rev() {
        if !apply_sampled_token(&rt.tokenizer, &mut active[idx], sampled[idx]) {
            let slot = active.remove(idx);
            finalize_slot(rt, slot, false);
        }
    }
    Ok(())
}
