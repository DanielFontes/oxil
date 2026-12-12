//! Dedicated single-thread Metal inference worker bridging async HTTP handlers to `libmlx`,
//! multi-checkpoint hot-session RAM cache, tiered `NVMe` `HYPIC-Qwen4`, `TurboQuant4`,
//! lossless `Lightning MTP`, and exhaustive structured telemetry.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use oxil_backend::{ByteBudget, ComputeBackend};
use oxil_models::{MediaConfig, ProcessedMedia, VisionConfig};
use tokio::sync::{Semaphore, mpsc};

use crate::decode_dispatch::run_decode_loop;
use crate::emitter::StreamEmitter;
use crate::hot_prefill::{run_adaptive_prefill, save_hot_session};
use crate::media_cache::{prepare_multimodal_inputs, run_multimodal_prefill};
use crate::media_predecode::predecode_uncached_media;
use crate::memory::{MemoryGuard, current_phys_footprint};
use crate::runtime::{InitResult, WorkerJoinGuard, WorkerRuntime, init_runtime};
use crate::sampler::TokenSampler;
use crate::telemetry::{CacheSummary, MemorySnapshot, OutputSummary, PhaseTimings, TelemetrySink};
use crate::types::{
    ChatInferenceRequest, EngineConfig, EngineError, FinishReason, GenerationEvent,
    LoadedModelInfo, RequestId,
};

const MAX_CONCURRENT_MEDIA_DECODES: usize = 2;

struct WorkerJob {
    req: ChatInferenceRequest,
    submitted_at: Instant,
    predecoded_media: HashMap<[u8; 32], ProcessedMedia>,
    events_tx: mpsc::UnboundedSender<GenerationEvent>,
}

/// Thread-safe handle to the single-threaded Metal inference worker.
#[derive(Clone)]
pub struct InferenceEngine {
    tx: mpsc::UnboundedSender<WorkerJob>,
    info: LoadedModelInfo,
    vision_cfg: Option<VisionConfig>,
    media_cfg: MediaConfig,
    cached_visual_keys: Arc<Mutex<HashSet<[u8; 32]>>>,
    media_sem: Arc<Semaphore>,
    memory_guard: MemoryGuard,
    gpu_active_bytes: Arc<AtomicU64>,
    _worker: Arc<WorkerJoinGuard>,
}

impl InferenceEngine {
    /// Spawns the dedicated `oxil-mlx-worker` thread, loads weights + tokenizer + optional MTP,
    /// pre-warms `Quest` Metal shaders, and returns once ready to serve traffic.
    pub fn start(cfg: EngineConfig) -> Result<Self, EngineError> {
        let (job_tx, job_rx) = mpsc::unbounded_channel::<WorkerJob>();
        let (init_tx, init_rx) =
            std::sync::mpsc::sync_channel::<Result<InitResult, EngineError>>(1);
        let gpu_active_bytes = Arc::new(AtomicU64::new(0));
        let cached_visual_keys = Arc::new(Mutex::new(HashSet::new()));
        let gpu_ref = Arc::clone(&gpu_active_bytes);
        let keys_ref = Arc::clone(&cached_visual_keys);
        let guard_clone = cfg.memory_guard;
        let allow_local_media = cfg.allow_local_media;

        let handle = thread::Builder::new()
            .name("oxil-mlx-worker".into())
            .spawn(move || worker_main(&cfg, job_rx, &init_tx, &gpu_ref, keys_ref))
            .map_err(|e| {
                EngineError::Model(oxil_models::ModelError::InvalidShape(e.to_string()))
            })?;

        let init = init_rx.recv().map_err(|_| {
            EngineError::Model(oxil_models::ModelError::InvalidShape(
                "Metal worker terminated during startup".into(),
            ))
        })??;

        Ok(Self {
            tx: job_tx,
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

    /// Admits and queues a streaming chat generation request onto the Metal worker.
    pub fn submit_chat(
        &self,
        req: ChatInferenceRequest,
    ) -> Result<mpsc::UnboundedReceiver<GenerationEvent>, EngineError> {
        self.enqueue_chat(req, Instant::now(), HashMap::new())
    }

    /// Admits a chat request, offloads any cache-miss CPU media decode (`PNG`/`JPEG`/`ffmpeg`)
    /// onto Tokio's blocking pool without stalling Metal decode, then queues onto the worker.
    pub async fn submit_chat_async(
        &self,
        req: ChatInferenceRequest,
    ) -> Result<mpsc::UnboundedReceiver<GenerationEvent>, EngineError> {
        let submitted_at = Instant::now();
        self.memory_guard
            .check_admission(self.gpu_active_bytes(), current_phys_footprint())?;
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

    fn enqueue_chat(
        &self,
        req: ChatInferenceRequest,
        submitted_at: Instant,
        predecoded_media: HashMap<[u8; 32], ProcessedMedia>,
    ) -> Result<mpsc::UnboundedReceiver<GenerationEvent>, EngineError> {
        self.memory_guard
            .check_admission(self.gpu_active_bytes(), current_phys_footprint())?;

        let (events_tx, events_rx) = mpsc::unbounded_channel();
        self.tx
            .send(WorkerJob {
                req,
                submitted_at,
                predecoded_media,
                events_tx,
            })
            .map_err(|_| EngineError::Cancelled(RequestId(0)))?;
        Ok(events_rx)
    }
}

fn worker_main(
    cfg: &EngineConfig,
    mut job_rx: mpsc::UnboundedReceiver<WorkerJob>,
    init_tx: &std::sync::mpsc::SyncSender<Result<InitResult, EngineError>>,
    gpu_active_bytes: &Arc<AtomicU64>,
    cached_visual_keys: Arc<Mutex<HashSet<[u8; 32]>>>,
) {
    let init_res = init_runtime(cfg, Arc::clone(gpu_active_bytes), cached_visual_keys);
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

    while let Some(mut job) = job_rx.blocking_recv() {
        if let Err(err) = execute_chat_job(&mut rt, &mut job) {
            let _ = job.events_tx.send(GenerationEvent::Error(err));
        }
        rt.backend.clear_cache();
        rt.gpu_active_bytes.store(
            rt.backend.memory_stats().active.as_bytes(),
            Ordering::Relaxed,
        );
    }
    let _ = rt.store.flush_ssd();
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn execute_chat_job(rt: &mut WorkerRuntime, job: &mut WorkerJob) -> Result<(), EngineError> {
    let (req, tx) = (&job.req, &job.events_tx);
    if req.cancel.is_cancelled() {
        return Err(EngineError::Cancelled(req.id));
    }
    let t_start = Instant::now();
    let queue_wait_ms = t_start.duration_since(job.submitted_at).as_secs_f64() * 1_000.0;
    let (phys_before, gpu_before) = (
        current_phys_footprint().as_bytes(),
        rt.backend.memory_stats().active.as_bytes(),
    );

    let t_tok = Instant::now();
    let mm_prep = prepare_multimodal_inputs(
        &rt.backend,
        &rt.model,
        &rt.tokenizer,
        &mut rt.media_cache,
        &rt.media_cfg,
        &mut job.predecoded_media,
        &req.messages,
        &req.tools,
        req.reasoning_effort,
        rt.chunk_tokens,
    )?;
    let (chunks, flat_tokens) = if let Some(p) = mm_prep.as_ref() {
        (Vec::new(), p.flat_tokens.clone())
    } else {
        let chunks = rt.token_cache.chunk_chat_with_tools(
            &rt.tokenizer,
            &req.messages,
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
            &rt.model_id,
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
            &rt.model_id,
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
        cancelled,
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

    let _ = tx.send(TelemetrySink::build_finished_event(
        cache_summary,
        ttft_ms,
        decode_secs,
        emitter.completion_tokens,
        mtp_stats.as_ref(),
        finish_reason,
    ));
    Ok(())
}
