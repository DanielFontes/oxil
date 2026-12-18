//! Dedicated single-thread Metal inference worker bridging async HTTP handlers to `libmlx`,
//! Direct Metal 3/4 continuous batching, multi-checkpoint hot-session RAM cache, tiered `NVMe`
//! `HYPIC-Qwen4`, `TurboQuant4`, active Soft/Hard memory reclamation, and structured telemetry.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use oxil_backend::ByteBudget;
use oxil_models::{MediaConfig, ProcessedMedia, VisionConfig};
use tokio::sync::{Semaphore, mpsc, oneshot};

use crate::batch_scheduler::{PendingJob, run_batch_until_drained};
use crate::media_predecode::predecode_uncached_media;
use crate::memory::{MemoryGuard, MemoryPressureLevel, current_phys_footprint};
use crate::reclaim::{
    evaluate_reclaim_pressure, finish_turn_housekeeping, measure_and_publish, reclaim_memory,
};
use crate::runtime::{InitResult, WorkerJoinGuard, WorkerShared, init_runtime};
use crate::single_turn::{SingleTurnResult, run_single_turn};
use crate::types::{
    ChatInferenceRequest, EngineConfig, EngineError, GenerationEvent, LoadedModelInfo, RequestId,
};

const MAX_CONCURRENT_MEDIA_DECODES: usize = 2;
const HARD_RECLAIM_TIMEOUT: Duration = Duration::from_millis(500);

pub(crate) struct WorkerJob {
    pub(crate) req: ChatInferenceRequest,
    pub(crate) submitted_at: Instant,
    pub(crate) predecoded_media: HashMap<[u8; 32], ProcessedMedia>,
    pub(crate) events_tx: mpsc::UnboundedSender<GenerationEvent>,
}

pub(crate) enum WorkerCmd {
    Chat(Box<WorkerJob>),
    Reclaim {
        hard: bool,
        reply: oneshot::Sender<(ByteBudget, ByteBudget)>,
    },
}

/// RAII guard tracking one admitted chat job until terminal completion/error/cancellation.
pub(crate) struct InflightGuard {
    counter: Arc<AtomicUsize>,
}

impl InflightGuard {
    pub(crate) const fn adopt(counter: Arc<AtomicUsize>) -> Self {
        Self { counter }
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII guard tracking one queued chat job waiting to begin prefill/execution.
pub(crate) struct PendingGuard {
    counter: Arc<AtomicUsize>,
}

impl PendingGuard {
    pub(crate) const fn adopt(counter: Arc<AtomicUsize>) -> Self {
        Self { counter }
    }
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII guard tracking one actively executing (prefilling or decoding) stream.
pub(crate) struct ActiveGuard {
    counter: Arc<AtomicUsize>,
}

impl ActiveGuard {
    pub(crate) fn acquire(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self { counter }
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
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
    inflight_chats: Arc<AtomicUsize>,
    pending_chats: Arc<AtomicUsize>,
    active_requests: Arc<AtomicUsize>,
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
        let inflight_chats = Arc::new(AtomicUsize::new(0));
        let pending_chats = Arc::new(AtomicUsize::new(0));
        let active_requests = Arc::new(AtomicUsize::new(0));
        let reclaim_pending = Arc::new(AtomicBool::new(false));
        let cached_visual_keys = Arc::new(Mutex::new(HashSet::new()));
        let shared = WorkerShared {
            gpu_active_bytes: Arc::clone(&gpu_active_bytes),
            vision_resident: Arc::clone(&vision_resident),
            inflight_chats: Arc::clone(&inflight_chats),
            pending_chats: Arc::clone(&pending_chats),
            active_requests: Arc::clone(&active_requests),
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
            inflight_chats,
            pending_chats,
            active_requests,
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

    /// Returns the live active GPU memory footprint from `libmlx` (falling back to the last
    /// published worker watermark when `libmlx` reports zero).
    #[must_use]
    pub fn gpu_active_bytes(&self) -> ByteBudget {
        let live = oxil_backend::MlxBackend::live_active_memory_bytes();
        if live.as_bytes() > 0 {
            live
        } else {
            ByteBudget(self.gpu_active_bytes.load(Ordering::Relaxed))
        }
    }

    /// Returns `true` when `Qwen4VisionTower` weights (`~893 MB` BF16) are currently in GPU RAM.
    #[must_use]
    pub fn vision_resident(&self) -> bool {
        self.vision_resident.load(Ordering::Acquire)
    }

    /// Returns the number of requests currently prefilling or actively decoding.
    #[must_use]
    pub fn active_requests(&self) -> usize {
        self.active_requests.load(Ordering::Acquire)
    }

    /// Returns the number of admitted requests queued waiting for an available batch slot.
    #[must_use]
    pub fn queued_requests(&self) -> usize {
        self.pending_chats.load(Ordering::Acquire)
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
                if self.inflight_chats.load(Ordering::Acquire) > 0 {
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
        self.inflight_chats.fetch_add(1, Ordering::AcqRel);
        self.pending_chats.fetch_add(1, Ordering::AcqRel);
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
            self.pending_chats.fetch_sub(1, Ordering::AcqRel);
            self.inflight_chats.fetch_sub(1, Ordering::AcqRel);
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
                    if evaluate_reclaim_pressure(&rt, gpu, phys, 0) == MemoryPressureLevel::Ok {
                        continue;
                    }
                }
                let stats = reclaim_memory(&mut rt, hard, false, 0);
                let _ = reply.send((stats.gpu_after, stats.phys_after));
            }
            WorkerCmd::Chat(job) => {
                let inflight_guard = InflightGuard::adopt(Arc::clone(&rt.inflight_chats));
                let pending_guard = PendingGuard::adopt(Arc::clone(&rt.pending_chats));
                // If another request is already queued behind this one and continuous batching is
                // enabled, jump straight into `BatchScheduler` (skipping `B == 1` speculative setup).
                if rt.max_batch_size > 1 && rt.pending_chats.load(Ordering::Acquire) > 1 {
                    let mut initial = VecDeque::new();
                    initial.push_back(PendingJob {
                        job,
                        inflight_guard,
                        pending_guard,
                    });
                    run_batch_until_drained(&mut rt, &mut cmd_rx, Vec::new(), initial);
                    continue;
                }
                drop(pending_guard);
                let active_guard = ActiveGuard::acquire(Arc::clone(&rt.active_requests));
                match run_single_turn(&mut rt, job, inflight_guard, active_guard) {
                    Ok(SingleTurnResult::Completed) => {}
                    Ok(SingleTurnResult::Promoted(slot)) => {
                        run_batch_until_drained(&mut rt, &mut cmd_rx, vec![*slot], VecDeque::new());
                    }
                    Err((err, job, inflight_guard, active_guard, turn_had_media)) => {
                        finish_turn_housekeeping(&mut rt, turn_had_media, false);
                        drop(active_guard);
                        drop(inflight_guard);
                        let _ = job.events_tx.send(GenerationEvent::Error(err));
                    }
                }
            }
        }
    }
    let _ = rt.store.flush_ssd();
}
