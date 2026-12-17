//! Dedicated single-thread Metal inference worker bridging async HTTP handlers to `libmlx`,
//! multi-checkpoint hot-session RAM cache, tiered `NVMe` `HYPIC-Qwen4`, `TurboQuant4`,
//! active Soft/Hard memory reclamation, lazy vision lifecycle, and structured telemetry.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use oxil_backend::{ByteBudget, ComputeBackend};
use oxil_models::{
    MediaConfig, ProcessedMedia, VisionConfig, apply_preserve_thinking, collect_message_media,
};
use tokio::sync::{Semaphore, mpsc, oneshot};

use crate::decode_dispatch::run_decode_loop;
use crate::emitter::StreamEmitter;
use crate::hot_prefill::{run_adaptive_prefill, save_hot_session};
use crate::media_cache::{prepare_multimodal_inputs, run_multimodal_prefill};
use crate::media_predecode::predecode_uncached_media;
use crate::memory::{MemoryGuard, MemoryPressureLevel, current_phys_footprint};
use crate::reclaim::{
    evict_vision_if_tight_after_encode, finish_turn_housekeeping, measure_and_publish,
    reclaim_memory,
};
use crate::runtime::{InitResult, WorkerJoinGuard, WorkerRuntime, WorkerShared, init_runtime};
use crate::sampler::TokenSampler;
use crate::telemetry::{CacheSummary, MemorySnapshot, OutputSummary, PhaseTimings, TelemetrySink};
use crate::types::{
    ChatInferenceRequest, EngineConfig, EngineError, FinishReason, GenerationEvent,
    LoadedModelInfo, RequestId,
};

const MAX_CONCURRENT_MEDIA_DECODES: usize = 2;
const HARD_RECLAIM_TIMEOUT: Duration = Duration::from_millis(500);

struct WorkerJob {
    req: ChatInferenceRequest,
    submitted_at: Instant,
    predecoded_media: HashMap<[u8; 32], ProcessedMedia>,
    events_tx: mpsc::UnboundedSender<GenerationEvent>,
}

enum WorkerCmd {
    Chat(Box<WorkerJob>),
    Reclaim {
        hard: bool,
        reply: oneshot::Sender<(ByteBudget, ByteBudget)>,
    },
}

struct QueueGuard {
    queued_chats: Arc<AtomicUsize>,
    released: bool,
}

impl QueueGuard {
    fn release(&mut self) {
        if !self.released {
            self.released = true;
            self.queued_chats.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for QueueGuard {
    fn drop(&mut self) {
        self.release();
    }
}

/// Thread-safe handle to the single-threaded Metal inference worker.
#[derive(Clone)]
pub struct InferenceEngine {
    tx: mpsc::UnboundedSender<WorkerCmd>,
    info: LoadedModelInfo,
    vision_cfg: Option<VisionConfig>,
    media_cfg: MediaConfig,
    cached_visual_keys: Arc<Mutex<HashSet<[u8; 32]>>>,
    media_sem: Arc<Semaphore>,
    memory_guard: MemoryGuard,
    gpu_active_bytes: Arc<AtomicU64>,
    vision_resident: Arc<AtomicBool>,
    queued_chats: Arc<AtomicUsize>,
    reclaim_pending: Arc<AtomicBool>,
    _worker: Arc<WorkerJoinGuard>,
}

impl InferenceEngine {
    /// Spawns the dedicated `oxil-mlx-worker` thread, loads weights + tokenizer + optional MTP,
    /// pre-warms `Quest` Metal shaders, and returns once ready to serve traffic.
    pub fn start(cfg: EngineConfig) -> Result<Self, EngineError> {
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<WorkerCmd>();
        let (init_tx, init_rx) =
            std::sync::mpsc::sync_channel::<Result<InitResult, EngineError>>(1);
        let gpu_active_bytes = Arc::new(AtomicU64::new(0));
        let vision_resident = Arc::new(AtomicBool::new(false));
        let queued_chats = Arc::new(AtomicUsize::new(0));
        let reclaim_pending = Arc::new(AtomicBool::new(false));
        let cached_visual_keys = Arc::new(Mutex::new(HashSet::new()));
        let shared = WorkerShared {
            gpu_active_bytes: Arc::clone(&gpu_active_bytes),
            vision_resident: Arc::clone(&vision_resident),
            queued_chats: Arc::clone(&queued_chats),
            reclaim_pending: Arc::clone(&reclaim_pending),
            cached_visual_keys: Arc::clone(&cached_visual_keys),
        };
        let guard_clone = cfg.memory_guard;
        let allow_local_media = cfg.allow_local_media;

        let handle = thread::Builder::new()
            .name("oxil-mlx-worker".into())
            .spawn(move || worker_main(&cfg, cmd_rx, &init_tx, shared))
            .map_err(|e| {
                EngineError::Model(oxil_models::ModelError::InvalidShape(e.to_string()))
            })?;

        let init = init_rx.recv().map_err(|_| {
            EngineError::Model(oxil_models::ModelError::InvalidShape(
                "Metal worker terminated during startup".into(),
            ))
        })??;

        Ok(Self {
            tx: cmd_tx,
            info: init.info,
            vision_cfg: init.vision_cfg,
            media_cfg: MediaConfig {
                allow_local_paths: allow_local_media,
                ..MediaConfig::default()
            },
            cached_visual_keys,
            media_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_MEDIA_DECODES)),
            memory_guard: guard_clone,
            gpu_active_bytes,
            vision_resident,
            queued_chats,
            reclaim_pending,
            _worker: Arc::new(WorkerJoinGuard {
                handle: Some(handle),
            }),
        })
    }

    /// Returns static metadata about the loaded model and runtime.
    #[must_use]
    pub const fn model_info(&self) -> &LoadedModelInfo {
        &self.info
    }

    /// Returns the most recently observed active GPU memory footprint.
    #[must_use]
    pub fn gpu_active_bytes(&self) -> ByteBudget {
        ByteBudget(self.gpu_active_bytes.load(Ordering::Relaxed))
    }

    /// Returns `true` when `Qwen4VisionTower` weights (`~893 MB` BF16) are currently in GPU RAM.
    #[must_use]
    pub fn vision_resident(&self) -> bool {
        self.vision_resident.load(Ordering::Acquire)
    }

    /// Admits and queues a streaming chat generation request onto the Metal worker.
    pub fn submit_chat(
        &self,
        req: ChatInferenceRequest,
    ) -> Result<mpsc::UnboundedReceiver<GenerationEvent>, EngineError> {
        self.enqueue_chat(req, Instant::now(), HashMap::new())
    }

    /// Admits a chat request (actively reclaiming stale caches when idle at `Hard` pressure),
    /// offloads any cache-miss CPU media decode (`PNG`/`JPEG`/`ffmpeg`) onto Tokio's blocking
    /// pool without stalling Metal decode, then queues onto the worker.
    pub async fn submit_chat_async(
        &self,
        req: ChatInferenceRequest,
    ) -> Result<mpsc::UnboundedReceiver<GenerationEvent>, EngineError> {
        let submitted_at = Instant::now();
        self.admit_or_reclaim_async(req.id).await?;
        let predecoded = predecode_uncached_media(
            req.id,
            &req.messages,
            self.vision_cfg.as_ref(),
            &self.media_cfg,
            &self.cached_visual_keys,
            &self.media_sem,
            &req.cancel,
        )
        .await?;
        self.enqueue_chat(req, submitted_at, predecoded)
    }

    async fn admit_or_reclaim_async(&self, req_id: RequestId) -> Result<(), EngineError> {
        let (gpu, phys) = (self.gpu_active_bytes(), current_phys_footprint());
        match self.memory_guard.evaluate(gpu, phys) {
            MemoryPressureLevel::Ok => Ok(()),
            MemoryPressureLevel::Soft => {
                self.reclaim_pending.store(true, Ordering::Release);
                Ok(())
            }
            MemoryPressureLevel::Hard => {
                if self.queued_chats.load(Ordering::Acquire) > 0 {
                    self.reclaim_pending.store(true, Ordering::Release);
                    return self.memory_guard.check_admission(gpu, phys);
                }
                let (reply_tx, reply_rx) = oneshot::channel();
                self.tx
                    .send(WorkerCmd::Reclaim {
                        hard: true,
                        reply: reply_tx,
                    })
                    .map_err(|_| EngineError::Cancelled(req_id))?;
                match tokio::time::timeout(HARD_RECLAIM_TIMEOUT, reply_rx).await {
                    Ok(Ok((gpu_after, phys_after))) => {
                        if self.memory_guard.evaluate(gpu_after, phys_after)
                            == MemoryPressureLevel::Soft
                        {
                            self.reclaim_pending.store(true, Ordering::Release);
                        }
                        self.memory_guard.check_admission(gpu_after, phys_after)
                    }
                    Ok(Err(_)) => Err(EngineError::Cancelled(req_id)),
                    Err(_) => {
                        self.reclaim_pending.store(true, Ordering::Release);
                        self.memory_guard.check_admission(gpu, phys)
                    }
                }
            }
        }
    }

    fn enqueue_chat(
        &self,
        req: ChatInferenceRequest,
        submitted_at: Instant,
        predecoded_media: HashMap<[u8; 32], ProcessedMedia>,
    ) -> Result<mpsc::UnboundedReceiver<GenerationEvent>, EngineError> {
        let (gpu, phys) = (self.gpu_active_bytes(), current_phys_footprint());
        if self.memory_guard.evaluate(gpu, phys) == MemoryPressureLevel::Soft {
            self.reclaim_pending.store(true, Ordering::Release);
        }
        self.memory_guard.check_admission(gpu, phys)?;

        let (events_tx, events_rx) = mpsc::unbounded_channel();
        self.queued_chats.fetch_add(1, Ordering::AcqRel);
        if self
            .tx
            .send(WorkerCmd::Chat(Box::new(WorkerJob {
                req,
                submitted_at,
                predecoded_media,
                events_tx,
            })))
            .is_err()
        {
            self.queued_chats.fetch_sub(1, Ordering::AcqRel);
            return Err(EngineError::Cancelled(RequestId(0)));
        }
        Ok(events_rx)
    }
}

fn worker_main(
    cfg: &EngineConfig,
    mut cmd_rx: mpsc::UnboundedReceiver<WorkerCmd>,
    init_tx: &std::sync::mpsc::SyncSender<Result<InitResult, EngineError>>,
    shared: WorkerShared,
) {
    let init_res = init_runtime(cfg, shared);
    let mut rt = match init_res {
        Ok((runtime, init)) => {
            let _ = init_tx.send(Ok(init));
            runtime
        }
        Err(err) => {
            let _ = init_tx.send(Err(err));
            return;
        }
    };

    while let Some(cmd) = cmd_rx.blocking_recv() {
        match cmd {
            WorkerCmd::Reclaim { hard, reply } => {
                if reply.is_closed() {
                    let (gpu, phys) = measure_and_publish(&rt);
                    if rt.memory_guard.evaluate(gpu, phys) == MemoryPressureLevel::Ok {
                        continue;
                    }
                }
                let stats = reclaim_memory(&mut rt, hard, false, 0);
                let _ = reply.send((stats.gpu_after, stats.phys_after));
            }
            WorkerCmd::Chat(mut job) => {
                let mut queue_guard = QueueGuard {
                    queued_chats: Arc::clone(&rt.queued_chats),
                    released: false,
                };
                let mut turn_had_media = false;
                let mut housekeeping_done = false;
                if let Err(err) = execute_chat_job(
                    &mut rt,
                    &mut job,
                    &mut turn_had_media,
                    &mut housekeeping_done,
                    &mut queue_guard,
                ) {
                    if !housekeeping_done {
                        finish_turn_housekeeping(&mut rt, turn_had_media, false);
                    }
                    queue_guard.release();
                    let _ = job.events_tx.send(GenerationEvent::Error(err));
                }
            }
        }
    }
    let _ = rt.store.flush_ssd();
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn execute_chat_job(
    rt: &mut WorkerRuntime,
    job: &mut WorkerJob,
    turn_had_media: &mut bool,
    housekeeping_done: &mut bool,
    queue_guard: &mut QueueGuard,
) -> Result<(), EngineError> {
    let (req, tx) = (&job.req, &job.events_tx);
    if req.cancel.is_cancelled() {
        return Err(EngineError::Cancelled(req.id));
    }
    let t_start = Instant::now();
    let queue_wait_ms = t_start.duration_since(job.submitted_at).as_secs_f64() * 1_000.0;

    let has_req_media = !collect_message_media(&req.messages).is_empty();
    let (gpu_now, phys_now) = (rt.backend.memory_stats().active, current_phys_footprint());
    let pre_level = rt.memory_guard.evaluate(gpu_now, phys_now);
    let pending = rt.reclaim_pending.swap(false, Ordering::AcqRel);
    if pending || pre_level != MemoryPressureLevel::Ok {
        let _ = reclaim_memory(rt, pre_level == MemoryPressureLevel::Hard, has_req_media, 0);
    }

    rt.backend.reset_peak_memory();
    let (phys_before, gpu_before) = (
        current_phys_footprint().as_bytes(),
        rt.backend.memory_stats().active.as_bytes(),
    );

    let t_tok = Instant::now();
    let stripped_messages =
        (!req.preserve_thinking).then(|| apply_preserve_thinking(&req.messages, false));
    let effective_messages = stripped_messages.as_deref().unwrap_or(&req.messages);
    let mm_prep = prepare_multimodal_inputs(
        rt,
        &mut job.predecoded_media,
        effective_messages,
        &req.tools,
        req.reasoning_effort,
    )?;
    if mm_prep.is_some() {
        *turn_had_media = true;
        evict_vision_if_tight_after_encode(rt);
    }
    let (chunks, flat_tokens) = if let Some(p) = mm_prep.as_ref() {
        (Vec::new(), p.flat_tokens.clone())
    } else {
        let chunks = rt.token_cache.chunk_chat_with_tools(
            &rt.tokenizer,
            effective_messages,
            &req.tools,
            req.reasoning_effort,
            rt.chunk_tokens,
        );
        let flat = chunks.iter().flatten().copied().collect();
        (chunks, flat)
    };
    let tokenize_ms = t_tok.elapsed().as_secs_f64() * 1_000.0;
    let (prompt_tokens, max_tokens) = (flat_tokens.len(), req.max_tokens.max(1));
    if prompt_tokens + max_tokens > rt.max_context_tokens {
        return Err(EngineError::ContextOverflow {
            requested: prompt_tokens + max_tokens,
            limit: rt.max_context_tokens,
        });
    }

    let t_pre = Instant::now();
    let mut prefill = match mm_prep.as_ref() {
        Some(prep) => run_multimodal_prefill(
            &rt.backend,
            &rt.model,
            rt.mtp.as_ref(),
            rt.dflash.as_ref(),
            &rt.cache_namespace,
            rt.kv_mode,
            &mut rt.store,
            &mut rt.hot_pool,
            prep,
            max_tokens,
        )?,
        None => run_adaptive_prefill(
            &rt.backend,
            &rt.model,
            rt.mtp.as_ref(),
            rt.dflash.as_ref(),
            &rt.cache_namespace,
            rt.kv_mode,
            &mut rt.store,
            &mut rt.hot_pool,
            &chunks,
            &flat_tokens,
            max_tokens,
        )?,
    };
    let (prefill_ms, ssd_hydrate_ms) = (
        t_pre.elapsed().as_secs_f64() * 1_000.0,
        prefill.ssd_hydrate_ms,
    );
    let mut cache_summary = CacheSummary::from_prefill(&prefill, prompt_tokens, 0, 0);
    let prefill_snap = prefill.snapshot();
    let mut committed_tokens = flat_tokens.clone();

    let t_first = Instant::now();
    let mut sampler = TokenSampler::new(req.sampling.clone());
    let first_tok = sampler.sample_logits(&rt.backend, &prefill.logits)?;
    let (first_tok_ms, ttft_ms) = (
        t_first.elapsed().as_secs_f64() * 1_000.0,
        t_start.elapsed().as_secs_f64() * 1_000.0,
    );

    let mut emitter = StreamEmitter::new(
        req.id,
        &rt.tokenizer,
        &req.tools,
        req.reasoning_effort,
        &req.sampling.stop_sequences,
        &req.cancel,
        tx,
    );
    let keep_going = emitter.push_token(first_tok);
    let remaining = max_tokens.saturating_sub(1);
    let t_dec = Instant::now();
    let mtp_stats = if keep_going && remaining > 0 {
        run_decode_loop(
            &rt.backend,
            &rt.model,
            rt.dflash.as_ref(),
            prefill.dflash_ring.as_mut(),
            rt.mtp.as_ref(),
            prefill.mtp_state.as_mut(),
            &mut prefill.cache,
            &req.sampling,
            &mut sampler,
            first_tok,
            prefill.last_hidden,
            remaining,
            &mut committed_tokens,
            &mut emitter,
            || req.cancel.is_cancelled(),
        )?
    } else {
        None
    };
    let (decode_secs, cancelled) = (t_dec.elapsed().as_secs_f64(), req.cancel.is_cancelled());
    if !cancelled {
        emitter.flush();
    }

    let (live_kv_bytes, live_indexer_bytes) =
        (prefill.cache.kv_nbytes(), prefill.cache.indexer_nbytes());
    cache_summary.ssd_total_bytes = rt.store.ssd_bytes_approx();

    let t_mat = Instant::now();
    let draft_desynced = mtp_stats.is_none()
        && (prefill.mtp_state.is_some() || prefill.dflash_ring.is_some())
        && committed_tokens.len() > flat_tokens.len();
    save_hot_session(
        &rt.backend,
        &mut rt.hot_pool,
        prefill.preserve_existing_hot,
        prefill.cache,
        prefill.mtp_state,
        prefill.dflash_ring,
        prefill.prior_checkpoints,
        committed_tokens,
        flat_tokens,
        prefill_snap,
        cancelled || draft_desynced,
    )?;
    rt.backend.clear_cache();
    let materialize_ms = t_mat.elapsed().as_secs_f64() * 1_000.0;
    cache_summary.hot_checkpoints = rt.hot_pool.last_active_checkpoints();

    let finish_reason = emitter.finish_reason.unwrap_or(FinishReason::Length);
    let (mem_after, phys_after) = (
        rt.backend.memory_stats(),
        current_phys_footprint().as_bytes(),
    );
    let timings = PhaseTimings {
        queue_wait_ms,
        tokenize_ms,
        ssd_hydrate_ms,
        prefill_ms,
        first_tok_ms,
        ttft_ms,
        materialize_ms,
        decode_secs,
        total_ms: t_start.elapsed().as_secs_f64() * 1_000.0,
    };
    let mem = MemorySnapshot {
        phys_before,
        phys_after,
        gpu_active_before: gpu_before,
        gpu_active_after: mem_after.active.as_bytes(),
        gpu_peak: mem_after.peak.as_bytes(),
        live_kv_bytes,
        live_indexer_bytes,
        hypic_ram_bytes: rt.store.total_bytes(),
    };
    let out = OutputSummary {
        completion_tokens: emitter.completion_tokens,
        think_chars: emitter.think_chars,
        content_chars: emitter.content_chars,
        tool_calls_out: &emitter.tool_names,
        mtp_stats: mtp_stats.as_ref(),
        finish_reason: &finish_reason,
        cancelled,
    };
    rt.telemetry
        .record(req, max_tokens, cache_summary, timings, mem, &out);
    if cancelled {
        return Err(EngineError::Cancelled(req.id));
    }

    let finished_ev = TelemetrySink::build_finished_event(
        cache_summary,
        ttft_ms,
        decode_secs,
        emitter.completion_tokens,
        mtp_stats.as_ref(),
        finish_reason,
    );

    // Complete post-turn housekeeping (SSD drain, idle vision eviction, pressure reclaim, and
    // `gpu_active_bytes` publish) BEFORE signalling stream completion so back-to-back clients
    // and immediate `/health` probes never observe stale residency or race against `queued_chats`.
    finish_turn_housekeeping(rt, *turn_had_media, true);
    *housekeeping_done = true;
    queue_guard.release();

    let _ = tx.send(finished_ev);
    Ok(())
}
