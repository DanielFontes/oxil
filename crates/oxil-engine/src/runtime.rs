//! Dedicated Metal worker state initialization (model, tokenizer, `DFlash2`/`MTP`, `HYPIC` SSD).

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend};
use oxil_kv::{DriftGuardConfig, HypicStore, PlannerConfig};
use oxil_models::{
    DFlash2DraftModel, DFlashTapMode, KvQuantMode, MediaConfig, ModelConfig, MtpDraftModel,
    Qwen4LoadOptions, Qwen4MoeModel, Qwen4Tokenizer, ResolvedPleBacking, TurnTokenCache,
    VisionConfig,
};

use crate::hot_pool::HotSessionPool;
use crate::media_cache::MediaCache;
use crate::memory::physical_memory_bytes;
use crate::telemetry::TelemetrySink;
use crate::types::{EngineConfig, EngineError, LoadedModelInfo};

pub(crate) struct WorkerRuntime {
    pub(crate) backend: MlxBackend,
    pub(crate) model: Qwen4MoeModel,
    pub(crate) tokenizer: Qwen4Tokenizer,
    pub(crate) token_cache: TurnTokenCache,
    pub(crate) mtp: Option<MtpDraftModel>,
    pub(crate) dflash: Option<DFlash2DraftModel>,
    pub(crate) store: HypicStore,
    pub(crate) hot_pool: HotSessionPool,
    pub(crate) media_cache: MediaCache,
    pub(crate) media_cfg: MediaConfig,
    pub(crate) telemetry: TelemetrySink,
    pub(crate) model_id: String,
    pub(crate) max_context_tokens: usize,
    pub(crate) kv_mode: KvQuantMode,
    pub(crate) chunk_tokens: usize,
    pub(crate) gpu_active_bytes: Arc<AtomicU64>,
}

pub(crate) struct WorkerJoinGuard {
    pub(crate) handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for WorkerJoinGuard {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub(crate) struct InitResult {
    pub(crate) info: LoadedModelInfo,
    pub(crate) vision_cfg: Option<VisionConfig>,
}

pub(crate) fn init_runtime(
    cfg: &EngineConfig,
    gpu_active_bytes: Arc<AtomicU64>,
    cached_visual_keys: Arc<Mutex<HashSet<[u8; 32]>>>,
) -> Result<(WorkerRuntime, InitResult), EngineError> {
    let t0 = Instant::now();
    let backend = MlxBackend::new()?;
    let mlx_version = backend.version();
    let model_cfg = ModelConfig::from_dir(&cfg.model_dir)?;
    let model_id = model_cfg.model_id;

    let ple_backing = cfg.ple_offload.resolve(physical_memory_bytes());
    let model = Qwen4MoeModel::load_with_options(
        &cfg.model_dir,
        Qwen4LoadOptions {
            ple_backing,
            ple_row_cache_bytes: cfg.ple_row_cache_bytes,
        },
    )?;
    let max_context_tokens = model.config().max_position_embeddings;
    let vision_cfg = model.vision_tower().map(|vt| vt.config().clone());
    let tokenizer = Qwen4Tokenizer::load(&cfg.model_dir)?;
    let dflash = cfg
        .dflash_dir
        .as_deref()
        .map(|d| DFlash2DraftModel::load(d, cfg.dflash_q8, DFlashTapMode::PostNextHcMix))
        .transpose()?;
    let mtp = if cfg.enable_mtp {
        MtpDraftModel::load_optional(&cfg.model_dir)?
    } else {
        None
    };

    let warmup_secs =
        model.warmup_serving_shaders(&backend, cfg.kv_mode, mtp.as_ref(), dflash.as_ref())?;
    tracing::info!(
        model_id = %model_id,
        warmup_ms = format_args!("{:.1}", warmup_secs * 1_000.0),
        "boot Metal shader warmup complete"
    );

    let (planner, drift) = (PlannerConfig::default(), DriftGuardConfig::default());
    let store = match cfg.ssd_cache_dir.as_ref() {
        Some(dir) => HypicStore::open_tiered_with_budget(planner, drift, dir, cfg.ssd_max_bytes)?,
        None => HypicStore::new(planner, drift),
    };
    let telemetry = TelemetrySink::new(cfg.ssd_cache_dir.as_deref());
    gpu_active_bytes.store(backend.memory_stats().active.as_bytes(), Ordering::Relaxed);

    let info = LoadedModelInfo {
        model_id: model_id.clone(),
        architecture: "qwen4_moe".to_owned(),
        max_context_tokens,
        mlx_version,
        mtp_loaded: mtp.is_some(),
        dflash_loaded: dflash.is_some(),
        vision_loaded: model.has_vision(),
        kv_mode: cfg.kv_mode,
        ple_backing: if model.ple_is_mmap() {
            ResolvedPleBacking::Mmap
        } else {
            ResolvedPleBacking::Ram
        },
        load_secs: t0.elapsed().as_secs_f64(),
    };
    let runtime = WorkerRuntime {
        backend,
        model,
        tokenizer,
        token_cache: TurnTokenCache::new(),
        mtp,
        dflash,
        store,
        hot_pool: HotSessionPool::with_budget(cfg.hot_pool_bytes),
        media_cache: MediaCache::new(cached_visual_keys),
        media_cfg: MediaConfig {
            allow_local_paths: cfg.allow_local_media,
            ..MediaConfig::default()
        },
        telemetry,
        model_id,
        max_context_tokens,
        kv_mode: cfg.kv_mode,
        chunk_tokens: cfg.chunk_tokens.max(512),
        gpu_active_bytes,
    };
    Ok((runtime, InitResult { info, vision_cfg }))
}
