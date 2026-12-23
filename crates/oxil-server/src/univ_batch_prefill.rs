//! Universal interleaved chunked prefill (`1024` tok/tick) & `WaitingPrefix` cold-swarm coalescing.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use oxil_models::{
    ModelError, SplitMix64, UnivBatchSlotGuard, UnivDecodeState, UnivSessionManager,
    UnivStreamEvent, sample_univ_batch_row,
};

use crate::univ_batch::{
    ActiveUnivStream, QueueCounters, UnivBatchEvent, UnivBatchJob, finish_active_stream,
    needs_logits, seed_from_clock,
};
use crate::univ_batch_spec::UnivSpecLaneMeta;

/// Interleaved chunked prefill stride (`1024` tokens/tick) keeping active decode latency low.
pub(crate) const UNIV_PREFILL_CHUNK_TOKENS: usize = 1_024;
/// Minimum uncached shared prefix length to coalesce behind an in-flight cold prefill producer.
pub(crate) const UNIV_COALESCE_MIN_SHARED: usize = 256;
const MIN_FORK_PREFIX: usize = 64;
const MIN_RAM_RESERVE_BYTES: u64 = 2u64 << 30;

/// One queued Universal job parked behind an active [`InflightUnivPrefill`] producer.
pub(crate) struct UnivWaitingPrefixEntry<T> {
    pub(crate) producer_slot_id: u32,
    pub(crate) target_lcp: usize,
    pub(crate) item: T,
}

/// In-prefill shared-prefix coalescing queue for cold Universal swarm bursts.
///
/// Parks incoming jobs sharing `>= 256` uncached prefix tokens with the active chunked-prefill
/// producer while letting unrelated short jobs bypass immediately (zero HoL blocking).
pub(crate) struct UnivWaitingPrefixQueue<T> {
    entries: Vec<UnivWaitingPrefixEntry<T>>,
}

impl<T> Default for UnivWaitingPrefixQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> UnivWaitingPrefixQueue<T> {
    pub(crate) const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Computes reusable prefix length (`< incoming.len()`) when `>= 256` tokens beyond
    /// `already_reusable` are shared with `producer_prompt`.
    pub(crate) fn shared_uncached_prefix(
        producer_prompt: &[u32],
        incoming_prompt: &[u32],
        already_reusable: usize,
    ) -> Option<usize> {
        let lcp = producer_prompt
            .iter()
            .zip(incoming_prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let target = lcp.min(incoming_prompt.len().saturating_sub(1));
        (target.saturating_sub(already_reusable) >= UNIV_COALESCE_MIN_SHARED).then_some(target)
    }

    /// Parks `item` behind `producer_slot_id` at a precomputed `target_lcp` (zero prompt clone).
    pub(crate) fn park_at(&mut self, producer_slot_id: u32, target_lcp: usize, item: T) {
        self.entries.push(UnivWaitingPrefixEntry {
            producer_slot_id,
            target_lcp,
            item,
        });
    }

    /// Parks `item` behind `producer_slot_id` when sharing `>= 256` uncached tokens; otherwise
    /// returns `Err(item)` so unrelated jobs bypass immediately.
    #[cfg(test)]
    pub(crate) fn try_park(
        &mut self,
        producer_slot_id: u32,
        producer_prompt: &[u32],
        already_reusable: usize,
        incoming_prompt: &[u32],
        item: T,
    ) -> Result<(), T> {
        let Some(target_lcp) =
            Self::shared_uncached_prefix(producer_prompt, incoming_prompt, already_reusable)
        else {
            return Err(item);
        };
        self.entries.push(UnivWaitingPrefixEntry {
            producer_slot_id,
            target_lcp,
            item,
        });
        Ok(())
    }

    /// Wakes waiters for `producer_slot_id` whose `target_lcp <= producer_kv_pos` (mid-prefill!).
    pub(crate) fn wake_ready(&mut self, producer_slot_id: u32, producer_kv_pos: usize) -> Vec<T> {
        self.drain_entries(|e| {
            e.producer_slot_id == producer_slot_id && producer_kv_pos >= e.target_lcp
        })
    }

    /// Wakes every waiter bound to `producer_slot_id` (on finish, cancel, or error).
    pub(crate) fn wake_all_for_producer(&mut self, producer_slot_id: u32) -> Vec<T> {
        self.drain_entries(|e| e.producer_slot_id == producer_slot_id)
    }

    /// Safety valve waking every waiter unconditionally when no active producer exists.
    pub(crate) fn wake_all(&mut self) -> Vec<T> {
        self.entries.drain(..).map(|e| e.item).collect()
    }

    /// Removes and returns waiters satisfying `pred` (e.g. client cancellations).
    pub(crate) fn drain_matching<F: FnMut(&T) -> bool>(&mut self, mut pred: F) -> Vec<T> {
        self.drain_entries(|e| pred(&e.item))
    }

    fn drain_entries<F: FnMut(&UnivWaitingPrefixEntry<T>) -> bool>(
        &mut self,
        mut pred: F,
    ) -> Vec<T> {
        let (mut woken, mut kept) = (Vec::new(), Vec::with_capacity(self.entries.len()));
        for entry in self.entries.drain(..) {
            if pred(&entry) {
                woken.push(entry.item);
            } else {
                kept.push(entry);
            }
        }
        self.entries = kept;
        woken
    }
}

/// Active chunked Universal prefill (`1024` tok/tick) interleaved with active batch decode.
pub(crate) struct InflightUnivPrefill {
    pub(crate) slot: UnivBatchSlotGuard,
    pub(crate) job: UnivBatchJob,
    pub(crate) cur_pos: usize,
    pub(crate) reused_tokens: usize,
    pub(crate) has_dflash_ring: bool,
    pub(crate) is_parked_side: bool,
    pub(crate) need_logits: bool,
    pub(crate) t_start: Instant,
}

fn prepend_pending(pending: &mut VecDeque<UnivBatchJob>, woken: Vec<UnivBatchJob>) {
    for job in woken.into_iter().rev() {
        pending.push_front(job);
    }
}

fn has_ram_headroom_for_job(
    sessions: &UnivSessionManager,
    job: &UnivBatchJob,
    has_active: bool,
) -> bool {
    if !has_active {
        return true;
    }
    let est_cap = job
        .prompt_ids
        .len()
        .saturating_add(job.params.max_tokens.min(4_096))
        .saturating_add(256);
    let est_kv = sessions.est_slot_kv_bytes(est_cap);
    let headroom = oxil_backend::oxil_metal::free_ram_headroom_bytes();
    if headroom > 0 && est_kv.saturating_add(MIN_RAM_RESERVE_BYTES) > headroom {
        sessions.evict_idle_for_headroom(est_kv);
        let headroom2 = oxil_backend::oxil_metal::free_ram_headroom_bytes();
        if headroom2 > 0 && est_kv.saturating_add(MIN_RAM_RESERVE_BYTES) > headroom2 {
            return false;
        }
    }
    true
}

fn build_active_prefixes<'a>(
    active: &'a [ActiveUnivStream],
    inflight: Option<&'a InflightUnivPrefill>,
) -> Vec<(u32, &'a [u32])> {
    let mut out: Vec<(u32, &'a [u32])> = active
        .iter()
        .map(|st| (st.slot.slot_id(), st.state.slot_tokens.as_slice()))
        .collect();
    if let Some(ip) = inflight
        && ip.cur_pos >= MIN_FORK_PREFIX
    {
        out.push((ip.slot.slot_id(), &ip.job.prompt_ids[..ip.cur_pos]));
    }
    out
}

#[allow(clippy::result_large_err)]
fn start_inflight_prefill(
    sessions: &Arc<UnivSessionManager>,
    job: UnivBatchJob,
    active_prefixes: &[(u32, &[u32])],
    active_count: usize,
) -> Result<InflightUnivPrefill, (ModelError, UnivBatchJob)> {
    if job.prompt_ids.is_empty() {
        return Err((ModelError::InvalidShape("empty prompt_ids".into()), job));
    }
    let t_start = Instant::now();
    let eng = sessions.model().engine();
    let with_dflash = eng.has_dflash() && active_count < 16;
    let init_cap = u32::try_from(job.prompt_ids.len() + 256)
        .unwrap_or(1_048_576)
        .clamp(512, 1_048_576);
    let slot = match UnivBatchSlotGuard::create(Arc::clone(sessions.model()), init_cap, with_dflash)
    {
        Ok(s) => s,
        Err(e) => return Err((e, job)),
    };
    let (fork_candidate, is_parked_side) =
        match sessions.find_best_fork_prefix(&job.prompt_ids, active_prefixes) {
            Ok(v) => v,
            Err(e) => return Err((e, job)),
        };
    let mut reused_tokens = 0usize;
    if let Some((src_slot, lcp)) = fork_candidate
        && lcp >= MIN_FORK_PREFIX
        && eng
            .slot_clone_prefix(
                src_slot,
                slot.slot_id(),
                u32::try_from(lcp).unwrap_or(u32::MAX),
            )
            .unwrap_or(false)
    {
        reused_tokens = lcp;
    }
    let _ = eng.slot_reserve_kv(slot.slot_id(), init_cap);
    let need_logits = needs_logits(&job.params);
    Ok(InflightUnivPrefill {
        slot,
        job,
        cur_pos: reused_tokens,
        reused_tokens,
        has_dflash_ring: with_dflash,
        is_parked_side,
        need_logits,
        t_start,
    })
}

fn step_inflight_chunk(
    sessions: &UnivSessionManager,
    ip: &mut InflightUnivPrefill,
    logits_buf: &mut Vec<f32>,
) -> Result<Option<(u32, bool)>, ModelError> {
    let eng = sessions.model().engine();
    eng.slot_bind(ip.slot.slot_id())
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let total = ip.job.prompt_ids.len();
    let end = (ip.cur_pos + UNIV_PREFILL_CHUNK_TOKENS).min(total);
    let is_last = end == total;
    let capture_taps = ip.has_dflash_ring && total.saturating_sub(end) <= 2_048;
    let chunk = &ip.job.prompt_ids[ip.cur_pos..end];
    let argmax = if is_last && ip.need_logits {
        logits_buf.resize(sessions.config().vocab_size, 0.0);
        eng.prefill_chunk(chunk, capture_taps, Some(logits_buf.as_mut_slice()))
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?
    } else {
        eng.prefill_chunk(chunk, capture_taps, None)
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?
    };
    ip.cur_pos = end;
    Ok(is_last.then_some((argmax, ip.need_logits)))
}

fn finalize_inflight_to_active<F>(
    sessions: &UnivSessionManager,
    ip: InflightUnivPrefill,
    first_argmax: u32,
    first_logits: Option<&[f32]>,
    active: &mut Vec<ActiveUnivStream>,
    spec_meta: &mut HashMap<u32, UnivSpecLaneMeta>,
    on_commit: &mut F,
) where
    F: FnMut(UnivBatchSlotGuard, Vec<u32>, bool),
{
    let (config, tokenizer) = (sessions.config(), sessions.tokenizer());
    let prefill_ms = ip.t_start.elapsed().as_secs_f64() * 1_000.0;
    let mut rng = SplitMix64::new(ip.job.params.seed.unwrap_or_else(seed_from_clock));
    let first_tok =
        sample_univ_batch_row(first_argmax, first_logits, &ip.job.params, None, &mut rng);
    let mut emit = |ev: UnivStreamEvent| {
        let _ = ip.job.event_tx.send(UnivBatchEvent::Delta(ev));
    };
    let state = UnivDecodeState::new_after_prefill(
        config,
        tokenizer,
        &ip.job.prompt_ids,
        ip.reused_tokens,
        ip.job.prefilled_user,
        first_tok,
        rng,
        &ip.job.params,
        prefill_ms,
        &mut emit,
    );
    let done = state.stopped
        || state.comp_ids.len() >= ip.job.params.max_tokens
        || ip.job.cancel.is_cancelled()
        || ip.job.event_tx.is_closed();
    let (sid, has_ring) = (ip.slot.slot_id(), ip.has_dflash_ring);
    let stream_obj = ActiveUnivStream {
        slot: ip.slot,
        job: ip.job,
        state,
        is_parked_side: ip.is_parked_side,
    };
    if done {
        finish_active_stream(
            stream_obj,
            config,
            sessions.pool_stats().total_kv_bytes,
            on_commit,
        );
    } else {
        spec_meta.insert(sid, UnivSpecLaneMeta::new(has_ring));
        active.push(stream_obj);
    }
}

/// Prunes cancelled waiters from `waiting_prefix` and cancels an aborted `inflight` producer
/// while immediately waking all parked siblings (zero orphaned waiters).
pub(crate) fn prune_inflight_and_waiting(
    inflight: &mut Option<InflightUnivPrefill>,
    waiting_prefix: &mut UnivWaitingPrefixQueue<UnivBatchJob>,
    pending: &mut VecDeque<UnivBatchJob>,
    queued: &QueueCounters,
) {
    for dead in waiting_prefix.drain_matching(|j| j.cancel.is_cancelled() || j.event_tx.is_closed())
    {
        queued.dec(&dead);
    }
    if let Some(ip) = inflight.as_ref()
        && (ip.job.cancel.is_cancelled() || ip.job.event_tx.is_closed())
        && let Some(dead_ip) = inflight.take()
    {
        prepend_pending(
            pending,
            waiting_prefix.wake_all_for_producer(dead_ip.slot.slot_id()),
        );
    }
    if inflight.is_none() && !waiting_prefix.is_empty() {
        prepend_pending(pending, waiting_prefix.wake_all());
    }
}

/// Executes ONE interleaved chunked-prefill tick (`<= 1024` tokens) with `WaitingPrefix`
/// coalescing and zero-HoL short-job bypass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tick_univ_prefill_and_coalesce<F>(
    sessions: &Arc<UnivSessionManager>,
    pending: &mut VecDeque<UnivBatchJob>,
    waiting_prefix: &mut UnivWaitingPrefixQueue<UnivBatchJob>,
    inflight: &mut Option<InflightUnivPrefill>,
    active: &mut Vec<ActiveUnivStream>,
    spec_meta: &mut HashMap<u32, UnivSpecLaneMeta>,
    logits_buf: &mut Vec<f32>,
    queued: &QueueCounters,
    max_batch_size: usize,
    on_commit: &mut F,
) where
    F: FnMut(UnivBatchSlotGuard, Vec<u32>, bool),
{
    if inflight.is_none() && active.len() < max_batch_size && !pending.is_empty() {
        let can_admit = pending
            .front()
            .is_some_and(|j| has_ram_headroom_for_job(sessions, j, !active.is_empty()));
        if can_admit && let Some(job) = pending.pop_front() {
            queued.dec(&job);
            if !job.cancel.is_cancelled() && !job.event_tx.is_closed() {
                let prefixes = build_active_prefixes(active, None);
                match start_inflight_prefill(sessions, job, &prefixes, active.len()) {
                    Ok(ip) => *inflight = Some(ip),
                    Err((err, bad)) => {
                        let _ = bad.event_tx.send(UnivBatchEvent::Error(err));
                    }
                }
            }
        }
    }

    if let Some(prod) = inflight.as_ref()
        && !pending.is_empty()
    {
        let (prod_sid, prod_prompt) = (prod.slot.slot_id(), prod.job.prompt_ids.clone());
        let prefixes = build_active_prefixes(active, Some(prod));
        let (mut short_bypass, mut kept) = (Vec::new(), VecDeque::with_capacity(pending.len()));
        let spare = max_batch_size.saturating_sub(active.len() + 1);
        while let Some(job) = pending.pop_front() {
            let existing_lcp = sessions
                .find_best_fork_prefix(&job.prompt_ids, &prefixes)
                .ok()
                .and_then(|(b, _)| b.map(|(_, l)| l))
                .unwrap_or(0);
            if let Some(target_lcp) = UnivWaitingPrefixQueue::<UnivBatchJob>::shared_uncached_prefix(
                &prod_prompt,
                &job.prompt_ids,
                existing_lcp,
            ) {
                waiting_prefix.park_at(prod_sid, target_lcp, job);
            } else {
                let rem = job.prompt_ids.len().saturating_sub(existing_lcp);
                if short_bypass.len() < spare
                    && rem <= UNIV_PREFILL_CHUNK_TOKENS
                    && has_ram_headroom_for_job(sessions, &job, true)
                {
                    short_bypass.push(job);
                } else {
                    kept.push_back(job);
                }
            }
        }
        *pending = kept;
        for bypass_job in short_bypass {
            queued.dec(&bypass_job);
            let bp_prefixes = build_active_prefixes(active, inflight.as_ref());
            match start_inflight_prefill(sessions, bypass_job, &bp_prefixes, active.len()) {
                Ok(mut bip) => loop {
                    if bip.job.cancel.is_cancelled() || bip.job.event_tx.is_closed() {
                        break;
                    }
                    match step_inflight_chunk(sessions, &mut bip, logits_buf) {
                        Ok(None) => {}
                        Ok(Some((argmax, has_l))) => {
                            finalize_inflight_to_active(
                                sessions,
                                bip,
                                argmax,
                                has_l.then_some(logits_buf.as_slice()),
                                active,
                                spec_meta,
                                on_commit,
                            );
                            break;
                        }
                        Err(err) => {
                            let _ = bip.job.event_tx.send(UnivBatchEvent::Error(err));
                            break;
                        }
                    }
                },
                Err((err, bad)) => {
                    let _ = bad.event_tx.send(UnivBatchEvent::Error(err));
                }
            }
        }
    }

    let Some(mut ip) = inflight.take() else {
        return;
    };
    let prod_sid = ip.slot.slot_id();
    match step_inflight_chunk(sessions, &mut ip, logits_buf) {
        Ok(None) => {
            prepend_pending(pending, waiting_prefix.wake_ready(prod_sid, ip.cur_pos));
            *inflight = Some(ip);
        }
        Ok(Some((argmax, has_l))) => {
            finalize_inflight_to_active(
                sessions,
                ip,
                argmax,
                has_l.then_some(logits_buf.as_slice()),
                active,
                spec_meta,
                on_commit,
            );
            prepend_pending(pending, waiting_prefix.wake_all_for_producer(prod_sid));
        }
        Err(err) => {
            prepend_pending(pending, waiting_prefix.wake_all_for_producer(prod_sid));
            let _ = ip.job.event_tx.send(UnivBatchEvent::Error(err));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_prompt(prefix_len: usize, suffix_base: u32, suffix_len: usize) -> Vec<u32> {
        (0..prefix_len)
            .map(|i| u32::try_from(i + 1).unwrap_or(1))
            .chain((0..suffix_len).map(|j| suffix_base + u32::try_from(j).unwrap_or(0)))
            .collect()
    }

    #[test]
    fn waiting_prefix_coalesces_four_cold_swarm_requests_and_unrelated_job_bypasses() {
        let mut q: UnivWaitingPrefixQueue<u64> = UnivWaitingPrefixQueue::new();
        let (prod_slot, prod_prompt) = (7u32, mk_prompt(4_096, 100_000, 64));
        for (req_id, base) in [(2u64, 200_000u32), (3, 300_000), (4, 400_000)] {
            assert!(
                q.try_park(
                    prod_slot,
                    &prod_prompt,
                    0,
                    &mk_prompt(4_096, base, 64),
                    req_id
                )
                .is_ok()
            );
        }
        assert_eq!(q.len(), 3);
        assert_eq!(
            q.try_park(prod_slot, &prod_prompt, 0, &mk_prompt(0, 900_000, 128), 99),
            Err(99)
        );
        assert_eq!(q.wake_ready(prod_slot, 2_048), Vec::<u64>::new());
        assert_eq!(q.wake_ready(prod_slot, 4_096), vec![2, 3, 4]);
        assert!(q.is_empty());
    }

    #[test]
    fn waiting_prefix_producer_cancel_wakes_all_waiters_with_zero_orphans() {
        let mut q: UnivWaitingPrefixQueue<u64> = UnivWaitingPrefixQueue::new();
        let prod = mk_prompt(2_048, 10_000, 32);
        assert!(
            q.try_park(11, &prod, 0, &mk_prompt(2_048, 20_000, 32), 1)
                .is_ok()
        );
        assert!(
            q.try_park(11, &prod, 0, &mk_prompt(1_024, 30_000, 32), 2)
                .is_ok()
        );
        assert_eq!(q.wake_ready(11, 1_024), vec![2]);
        assert_eq!(q.wake_all_for_producer(11), vec![1]);
        assert!(q.is_empty());
    }
}
