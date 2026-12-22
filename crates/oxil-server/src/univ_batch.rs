//! Continuous batching worker (`UnivBatchWorker`) for Universal Direct Metal 4 HTTP serving
//! (`Muse Glimmer`, `Qwen3`, `Llama`, `Gemma`, `Qwen2`, `Mistral`).
//!
//! Serves BOTH `OpenAI` (`/v1/chat/completions`) and Anthropic (`/v1/messages`) requests:
//! - Solo `B = 1`: zero-regression `HotSessionPool` + `DFlash2` (`L = 8/16`) + `HotEscRewind` +
//!   `HotFork` + `ParkedSide`, yielding cleanly at the next committed boundary when a peer arrives.
//! - Multi-stream `B = 2..32`: isolates each sub-agent in an RAII [`UnivBatchSlotGuard`], clones
//!   shared prefixes (`HotFork`) from BOTH persistent hot slots AND active batch streams in `<1 ms`,
//!   and runs lockstep Direct Metal 4 `forward_batch_step` decoding with heterogeneous per-row
//!   sampling, exact `presence_penalty`, live `GlimmerStreamRouter` deltas, instant cancellation,
//!   and seamless demotion back to `DFlash2` when concurrency drains to `1`.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use oxil_models::{
    ModelError, Qwen4Tokenizer, SplitMix64, UNIV_MAX_BATCH_STREAMS, UnivBatchSlotGuard,
    UnivDecodeState, UnivSessionManager, UnivStreamEvent, UnivYieldOutcome, UniversalConfig,
    UniversalGenOutcome, UniversalGenParams, sample_univ_batch_row,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const SHORT_SIDE_CALL_MAX_TOKENS: usize = 1_024;
const SHORT_QUEUED_MAX_TOKENS: usize = 2_048;
const SHORT_SIDE_FINISH_GRACE_TOKENS: usize = 128;
const DEMOTE_MIN_REMAINING_TOKENS: usize = 16;

/// Incremental delta or completion event emitted by [`UnivBatchWorker`].
pub(crate) enum UnivBatchEvent {
    /// Incremental visible content or reasoning text delta.
    Delta(UnivStreamEvent),
    /// Completed (or cancelled) request with parsed tool calls and full telemetry.
    Done(UniversalGenOutcome),
    /// Model or Metal execution error.
    Error(ModelError),
}

/// Live concurrency snapshot exposed on `/health`.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnivBatchStats {
    /// Streams currently prefilling or decoding on GPU.
    pub active_requests: usize,
    /// Requests queued awaiting admission.
    pub queued_requests: usize,
    /// Configured continuous-batching concurrency cap (`1..=32`).
    pub max_batch_size: usize,
}

pub(crate) struct UnivBatchJob {
    pub(crate) prompt_ids: Vec<u32>,
    pub(crate) prefilled_user: bool,
    pub(crate) params: UniversalGenParams,
    pub(crate) cancel: CancellationToken,
    pub(crate) event_tx: mpsc::UnboundedSender<UnivBatchEvent>,
}

struct ActiveUnivStream<S = UnivBatchSlotGuard> {
    slot: S,
    job: UnivBatchJob,
    state: UnivDecodeState,
    is_parked_side: bool,
}

struct QueueCounters {
    total: AtomicUsize,
    short: AtomicUsize,
}

impl QueueCounters {
    fn new() -> Self {
        Self {
            total: AtomicUsize::new(0),
            short: AtomicUsize::new(0),
        }
    }

    fn inc(&self, prompt_len: usize) {
        self.total.fetch_add(1, Ordering::AcqRel);
        if prompt_len <= SHORT_QUEUED_MAX_TOKENS {
            self.short.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn dec(&self, job: &UnivBatchJob) {
        self.total.fetch_sub(1, Ordering::AcqRel);
        if job.prompt_ids.len() <= SHORT_QUEUED_MAX_TOKENS {
            self.short.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Handle to the dedicated Universal Direct Metal 4 continuous-batching worker (`Send + Sync`).
pub struct UnivBatchWorker {
    tx: mpsc::UnboundedSender<UnivBatchJob>,
    active: Arc<AtomicUsize>,
    queued: Arc<QueueCounters>,
    max_batch_size: usize,
}

impl UnivBatchWorker {
    /// Spawns the dedicated Universal continuous-batching worker OS thread.
    pub fn spawn(
        sessions: Arc<UnivSessionManager>,
        max_batch_size: usize,
    ) -> Result<Self, ModelError> {
        let cap = max_batch_size.clamp(1, UNIV_MAX_BATCH_STREAMS);
        let (tx, rx) = mpsc::unbounded_channel();
        let active = Arc::new(AtomicUsize::new(0));
        let queued = Arc::new(QueueCounters::new());
        let active_bg = Arc::clone(&active);
        let queued_bg = Arc::clone(&queued);
        thread::Builder::new()
            .name("oxil-univ-batch".to_owned())
            .spawn(move || {
                run_worker_loop(&sessions, rx, &active_bg, &queued_bg, cap);
            })
            .map_err(|e| {
                ModelError::UnsupportedFormat(format!(
                    "failed to spawn Universal batch worker: {e}"
                ))
            })?;
        Ok(Self {
            tx,
            active,
            queued,
            max_batch_size: cap,
        })
    }

    /// Returns lock-free live concurrency counters for `/health`.
    #[must_use]
    pub fn stats(&self) -> UnivBatchStats {
        UnivBatchStats {
            active_requests: self.active.load(Ordering::Acquire),
            queued_requests: self.queued.total.load(Ordering::Acquire),
            max_batch_size: self.max_batch_size,
        }
    }

    /// Submits a pre-tokenized Universal request and returns its live streaming event channel.
    pub(crate) fn submit(
        &self,
        prompt_ids: Vec<u32>,
        prefilled_user: bool,
        params: UniversalGenParams,
        cancel: CancellationToken,
    ) -> mpsc::UnboundedReceiver<UnivBatchEvent> {
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        self.queued.inc(prompt_ids.len());
        let job = UnivBatchJob {
            prompt_ids,
            prefilled_user,
            params,
            cancel,
            event_tx,
        };
        if let Err(send_err) = self.tx.send(job) {
            self.queued.dec(&send_err.0);
            let _ = send_err
                .0
                .event_tx
                .send(UnivBatchEvent::Error(ModelError::UnsupportedFormat(
                    "Universal batch worker stopped".into(),
                )));
        }
        event_rx
    }
}

#[inline]
fn needs_logits(p: &UniversalGenParams) -> bool {
    p.temperature > 1e-5 || (p.presence_penalty.is_finite() && p.presence_penalty != 0.0)
}

fn drain_and_prune_queue(
    rx: &mut mpsc::UnboundedReceiver<UnivBatchJob>,
    pending: &mut VecDeque<UnivBatchJob>,
    queued: &QueueCounters,
) {
    while let Ok(job) = rx.try_recv() {
        if job.cancel.is_cancelled() || job.event_tx.is_closed() {
            queued.dec(&job);
            continue;
        }
        pending.push_back(job);
    }
    let mut i = 0usize;
    while i < pending.len() {
        if pending[i].cancel.is_cancelled() || pending[i].event_tx.is_closed() {
            if let Some(dead) = pending.remove(i) {
                queued.dec(&dead);
            }
        } else {
            i += 1;
        }
    }
}

/// Picks a solo fast-lane job when `active` is empty:
/// - `max_batch_size <= 1` or `pending.len() == 1` -> pop front.
/// - Exactly one tiny side-call (`<= 1K`) alongside only huge cold prefills (`> 2K`) -> runs the
///   tiny side-call first so it never stalls behind a multi-second cold prefill.
fn pop_solo_fast_lane(
    pending: &mut VecDeque<UnivBatchJob>,
    max_batch_size: usize,
) -> Option<UnivBatchJob> {
    if pending.is_empty() {
        return None;
    }
    if max_batch_size <= 1 || pending.len() == 1 {
        return pending.pop_front();
    }
    let mut short_idx: Option<usize> = None;
    for (idx, job) in pending.iter().enumerate() {
        let len = job.prompt_ids.len();
        if len <= SHORT_SIDE_CALL_MAX_TOKENS {
            if short_idx.is_some() {
                return None;
            }
            short_idx = Some(idx);
        } else if len <= SHORT_QUEUED_MAX_TOKENS {
            return None;
        }
    }
    short_idx.and_then(|idx| pending.remove(idx))
}

fn finish_active_stream<S, F>(
    finished: ActiveUnivStream<S>,
    config: &UniversalConfig,
    kv_bytes: u64,
    on_commit: &mut F,
) where
    F: FnMut(S, Vec<u32>, bool),
{
    let tx = finished.job.event_tx;
    let mut emit = |ev: UnivStreamEvent| {
        let _ = tx.send(UnivBatchEvent::Delta(ev));
    };
    let (outcome, final_tokens) = finished.state.finalize(config, kv_bytes, &mut emit);
    let _ = tx.send(UnivBatchEvent::Done(outcome));
    on_commit(finished.slot, final_tokens, finished.is_parked_side);
}

fn prune_cancelled_active<S, F>(
    active: &mut Vec<ActiveUnivStream<S>>,
    config: &UniversalConfig,
    kv_bytes: u64,
    on_commit: &mut F,
) where
    F: FnMut(S, Vec<u32>, bool),
{
    let mut i = 0usize;
    while i < active.len() {
        if active[i].job.cancel.is_cancelled() || active[i].job.event_tx.is_closed() {
            let dead = active.remove(i);
            finish_active_stream(dead, config, kv_bytes, on_commit);
        } else {
            i += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_batch_step_outputs<S, F>(
    active: &mut Vec<ActiveUnivStream<S>>,
    argmax_toks: &[u32],
    logits_buf: &[f32],
    any_logits: bool,
    config: &UniversalConfig,
    tokenizer: &Qwen4Tokenizer,
    step_ms: f64,
    kv_bytes: u64,
    on_commit: &mut F,
) where
    F: FnMut(S, Vec<u32>, bool),
{
    let vocab = config.vocab_size;
    let fallback_eos = config.eos_token_ids.first().copied().unwrap_or(0);
    let mut i = 0usize;
    let mut row = 0usize;
    while i < active.len() {
        let argmax = argmax_toks.get(row).copied().unwrap_or(fallback_eos);
        let row_needs_logits = any_logits && needs_logits(&active[i].job.params);
        let logits_row = if row_needs_logits {
            logits_buf.get(row * vocab..(row + 1) * vocab)
        } else {
            None
        };
        row += 1;

        let fed_tok = active[i].state.next_tok;
        active[i].state.slot_tokens.push(fed_tok);
        let next_tok = {
            let entry = &mut active[i];
            let st = &mut entry.state;
            sample_univ_batch_row(
                argmax,
                logits_row,
                &entry.job.params,
                st.seen_tokens.as_ref(),
                &mut st.rng,
            )
        };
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
            finish_active_stream(finished, config, kv_bytes, on_commit);
        } else {
            active[i].state.next_tok = next_tok;
            i += 1;
        }
    }
}

#[allow(clippy::too_many_lines)]
fn run_worker_loop(
    sessions: &Arc<UnivSessionManager>,
    mut rx: mpsc::UnboundedReceiver<UnivBatchJob>,
    active_ctr: &AtomicUsize,
    queued: &QueueCounters,
    max_batch_size: usize,
) {
    let mut pending: VecDeque<UnivBatchJob> = VecDeque::new();
    let mut active: Vec<ActiveUnivStream> = Vec::new();
    let mut logits_buf: Vec<f32> = Vec::new();
    let config = sessions.config();
    let tokenizer = sessions.tokenizer();
    let has_dflash = sessions.model().dflash_loaded();

    let mut commit_finished = |slot: UnivBatchSlotGuard, tokens: Vec<u32>, is_parked: bool| {
        sessions.commit_batch_slot(slot, tokens, is_parked);
    };

    loop {
        if active.is_empty() && pending.is_empty() {
            let Some(first) = rx.blocking_recv() else {
                break;
            };
            if first.cancel.is_cancelled() || first.event_tx.is_closed() {
                queued.dec(&first);
            } else {
                pending.push_back(first);
            }
        }
        drain_and_prune_queue(&mut rx, &mut pending, queued);

        // 1. Solo `B = 1` fast path (`HotSessionPool` + `DFlash2` + `HotEscRewind` + `HotFork`
        // + `ParkedSide`), yielding cleanly at the next committed boundary when a peer arrives!
        if active.is_empty()
            && let Some(job) = pop_solo_fast_lane(&mut pending, max_batch_size)
        {
            queued.dec(&job);
            if job.cancel.is_cancelled() || job.event_tx.is_closed() {
                continue;
            }
            active_ctr.store(1, Ordering::Release);
            let cancel_ref = &job.cancel;
            let tx_ref = &job.event_tx;
            let yield_ok = max_batch_size > 1;
            let is_short_side = job.prompt_ids.len() <= SHORT_SIDE_CALL_MAX_TOKENS;
            let emitted = AtomicUsize::new(0);
            let res = sessions.generate_solo_yieldable(
                &job.prompt_ids,
                job.prefilled_user,
                &job.params,
                |ev| {
                    emitted.fetch_add(1, Ordering::Relaxed);
                    let _ = tx_ref.send(UnivBatchEvent::Delta(ev));
                },
                || cancel_ref.is_cancelled() || tx_ref.is_closed(),
                || {
                    if !yield_ok || queued.total.load(Ordering::Acquire) == 0 {
                        return false;
                    }
                    if is_short_side
                        && emitted.load(Ordering::Relaxed) < SHORT_SIDE_FINISH_GRACE_TOKENS
                        && queued.short.load(Ordering::Acquire) == 0
                    {
                        return false;
                    }
                    true
                },
            );
            match res {
                Ok(UnivYieldOutcome::Completed { outcome, .. }) => {
                    let _ = job.event_tx.send(UnivBatchEvent::Done(outcome));
                    active_ctr.store(0, Ordering::Release);
                }
                Ok(UnivYieldOutcome::Yielded {
                    batch_slot,
                    state,
                    is_parked_side,
                }) => {
                    active.push(ActiveUnivStream {
                        slot: batch_slot,
                        job,
                        state,
                        is_parked_side,
                    });
                }
                Err(err) => {
                    let _ = job.event_tx.send(UnivBatchEvent::Error(err));
                    active_ctr.store(0, Ordering::Release);
                }
            }
            continue;
        }

        // 2. Prune cancelled streams before prefilling newly arriving sub-agents.
        let kv_now = sessions.pool_stats().total_kv_bytes;
        prune_cancelled_active(&mut active, config, kv_now, &mut commit_finished);

        // 3. Admit queued streams up to `max_batch_size` with live RAM headroom gating (prevents
        //    multi-stream 256K-500K Jetsam kills on 24-48 GB Macs!).
        while active.len() < max_batch_size {
            drain_and_prune_queue(&mut rx, &mut pending, queued);
            if !active.is_empty()
                && let Some(front) = pending.front()
            {
                let est_cap = front
                    .prompt_ids
                    .len()
                    .saturating_add(front.params.max_tokens.min(4_096))
                    .saturating_add(256);
                let est_kv = sessions.est_slot_kv_bytes(est_cap);
                let min_reserve = 2u64 << 30;
                let headroom = oxil_backend::oxil_metal::free_ram_headroom_bytes();
                if headroom > 0 && est_kv.saturating_add(min_reserve) > headroom {
                    sessions.evict_idle_for_headroom(est_kv);
                    let headroom2 = oxil_backend::oxil_metal::free_ram_headroom_bytes();
                    if headroom2 > 0 && est_kv.saturating_add(min_reserve) > headroom2 {
                        break;
                    }
                }
            }
            let Some(job) = pending.pop_front() else {
                break;
            };
            queued.dec(&job);
            if job.cancel.is_cancelled() || job.event_tx.is_closed() {
                continue;
            }
            active_ctr.store(active.len() + 1, Ordering::Release);
            let row_logits = needs_logits(&job.params);
            let cancel_ref = &job.cancel;
            let tx_ref = &job.event_tx;
            let active_prefixes: Vec<(u32, &[u32])> = active
                .iter()
                .map(|st| (st.slot.slot_id(), st.state.slot_tokens.as_slice()))
                .collect();
            let prep_res =
                sessions.prepare_batch_slot(&job.prompt_ids, &active_prefixes, row_logits, || {
                    cancel_ref.is_cancelled() || tx_ref.is_closed()
                });
            match prep_res {
                Ok(Some(prep)) => {
                    let mut rng = SplitMix64::new(job.params.seed.unwrap_or_else(seed_from_clock));
                    let first_tok = sample_univ_batch_row(
                        prep.first_argmax,
                        row_logits.then_some(prep.first_logits.as_slice()),
                        &job.params,
                        None,
                        &mut rng,
                    );
                    let mut emit = |ev: UnivStreamEvent| {
                        let _ = job.event_tx.send(UnivBatchEvent::Delta(ev));
                    };
                    let state = UnivDecodeState::new_after_prefill(
                        config,
                        tokenizer,
                        &job.prompt_ids,
                        prep.reused_tokens,
                        job.prefilled_user,
                        first_tok,
                        rng,
                        &job.params,
                        prep.prefill_ms,
                        &mut emit,
                    );
                    let done = state.stopped
                        || state.comp_ids.len() >= job.params.max_tokens
                        || job.cancel.is_cancelled()
                        || job.event_tx.is_closed();
                    let stream_obj = ActiveUnivStream {
                        slot: prep.slot,
                        job,
                        state,
                        is_parked_side: prep.is_parked_side,
                    };
                    if done {
                        let kv_b = sessions.pool_stats().total_kv_bytes;
                        finish_active_stream(stream_obj, config, kv_b, &mut commit_finished);
                    } else {
                        active.push(stream_obj);
                    }
                }
                Ok(None) => {
                    let empty = UniversalGenOutcome {
                        parsed: oxil_models::UnivParsedCompletion::default(),
                        completion_token_ids: Vec::new(),
                        prompt_tokens: job.prompt_ids.len(),
                        cached_tokens: 0,
                        completion_tokens: 0,
                        ttft_ms: 0.0,
                        decode_tok_s: 0.0,
                        mean_accept_len: 1.0,
                        draft_ms: 0.0,
                        verify_ms: 0.0,
                        verify_steps: 0,
                        block_size: 1,
                        finish_reason: "stop",
                        kv_cache_bytes: sessions.pool_stats().total_kv_bytes,
                    };
                    let _ = job.event_tx.send(UnivBatchEvent::Done(empty));
                }
                Err(err) => {
                    let _ = job.event_tx.send(UnivBatchEvent::Error(err));
                }
            }
            drain_and_prune_queue(&mut rx, &mut pending, queued);
        }

        // 4. Prune cancelled active streams before GPU dispatch.
        let kv_now = sessions.pool_stats().total_kv_bytes;
        prune_cancelled_active(&mut active, config, kv_now, &mut commit_finished);
        active_ctr.store(active.len(), Ordering::Release);
        if active.is_empty() {
            continue;
        }

        // 5. Seamless demotion `B >= 2 -> B = 1` back into `DFlash2` speculative decoding!
        if has_dflash
            && active.len() == 1
            && pending.is_empty()
            && queued.total.load(Ordering::Acquire) == 0
            && active[0]
                .job
                .params
                .max_tokens
                .saturating_sub(active[0].state.comp_ids.len())
                >= DEMOTE_MIN_REMAINING_TOKENS
        {
            let st = active.remove(0);
            let cancel_ref = &st.job.cancel;
            let tx_ref = &st.job.event_tx;
            let yield_ok = max_batch_size > 1;
            let res = sessions.resume_batch_slot_solo(
                st.slot,
                st.state,
                st.is_parked_side,
                &st.job.params,
                |ev| {
                    let _ = tx_ref.send(UnivBatchEvent::Delta(ev));
                },
                || cancel_ref.is_cancelled() || tx_ref.is_closed(),
                || yield_ok && queued.total.load(Ordering::Acquire) > 0,
            );
            match res {
                Ok(UnivYieldOutcome::Completed { outcome, .. }) => {
                    let _ = st.job.event_tx.send(UnivBatchEvent::Done(outcome));
                    active_ctr.store(0, Ordering::Release);
                }
                Ok(UnivYieldOutcome::Yielded {
                    batch_slot,
                    state,
                    is_parked_side,
                }) => {
                    active.push(ActiveUnivStream {
                        slot: batch_slot,
                        job: st.job,
                        state,
                        is_parked_side,
                    });
                }
                Err(err) => {
                    let _ = st.job.event_tx.send(UnivBatchEvent::Error(err));
                    active_ctr.store(0, Ordering::Release);
                }
            }
            continue;
        }

        // 6. Execute ONE lockstep Direct Metal 4 batched decode step across all `B` active streams!
        let slot_ids: Vec<u32> = active.iter().map(|st| st.slot.slot_id()).collect();
        let in_toks: Vec<u32> = active.iter().map(|st| st.state.next_tok).collect();
        let any_logits = active.iter().any(|st| needs_logits(&st.job.params));

        let t_step = Instant::now();
        let step_res =
            sessions.forward_batch_step(&slot_ids, &in_toks, any_logits, &mut logits_buf);
        let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;

        match step_res {
            Ok(argmax_toks) => {
                let kv_after = sessions.pool_stats().total_kv_bytes;
                apply_batch_step_outputs(
                    &mut active,
                    &argmax_toks,
                    &logits_buf,
                    any_logits,
                    config,
                    tokenizer,
                    step_ms,
                    kv_after,
                    &mut commit_finished,
                );
            }
            Err(err) => {
                let msg = err.to_string();
                for st in active.drain(..) {
                    let _ =
                        st.job
                            .event_tx
                            .send(UnivBatchEvent::Error(ModelError::UnsupportedFormat(
                                msg.clone(),
                            )));
                }
            }
        }
        active_ctr.store(active.len(), Ordering::Release);
    }
}

fn seed_from_clock() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(42, |d| d.as_secs() ^ u64::from(d.subsec_nanos()))
}

#[cfg(test)]
#[path = "univ_batch_tests.rs"]
mod tests;
