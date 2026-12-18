//! Dedicated Metal worker state initialization (model, tokenizer, `DFlash2`/`MTP`, `HYPIC` SSD).

use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend};
use oxil_kv::{DriftGuardConfig, HypicStore, PlannerConfig};
use oxil_models::{
    DFlash2DraftModel, DFlashTapMode, DIRECT_BATCH_MAX_STREAMS, KvQuantMode, MediaConfig,
    ModelConfig, MtpDraftModel, Qwen4LoadOptions, Qwen4MoeModel, Qwen4Tokenizer,
    ResolvedPleBacking, ResolvedVisionMode, TurnTokenCache, VisionConfig,
};

use crate::hot_pool::HotSessionPool;
use crate::media_cache::MediaCache;
use crate::memory::{MemoryGuard, default_max_batch_size, physical_memory_bytes};
use crate::reclaim::COMPACT_CEILING_IDLE_THRESHOLD_BYTES;
use crate::telemetry::TelemetrySink;
use crate::types::{EngineConfig, EngineError, LoadedModelInfo};

pub(crate) struct WorkerShared {
    pub(crate) gpu_active_bytes: Arc<AtomicU64>,
    pub(crate) vision_resident: Arc<AtomicBool>,
    pub(crate) inflight_chats: Arc<AtomicUsize>,
    pub(crate) pending_chats: Arc<AtomicUsize>,
    pub(crate) active_requests: Arc<AtomicUsize>,
    pub(crate) reclaim_pending: Arc<AtomicBool>,
    pub(crate) cached_visual_keys: Arc<Mutex<HashSet<[u8; 32]>>>,
}

pub(crate) struct WorkerRuntime {
    pub(crate) backend: MlxBackend,
    pub(crate) model: Qwen4MoeModel,
    pub(crate) model_dir: PathBuf,
    pub(crate) tokenizer: Qwen4Tokenizer,
    pub(crate) token_cache: TurnTokenCache,
    pub(crate) mtp: Option<MtpDraftModel>,
    pub(crate) dflash: Option<DFlash2DraftModel>,
    pub(crate) store: HypicStore,
    pub(crate) hot_pool: HotSessionPool,
    pub(crate) media_cache: MediaCache,
    pub(crate) media_cfg: MediaConfig,
    pub(crate) telemetry: TelemetrySink,
    /// Checkpoint-digest-qualified namespace key for `HypicStore` so in-place weight updates
    /// (e.g. swapping `oQ3e` -> `oQ3h` in the same directory) never poison cached KV/GDN prefixes.
    pub(crate) cache_namespace: String,
    pub(crate) max_context_tokens: usize,
    pub(crate) kv_mode: KvQuantMode,
    pub(crate) chunk_tokens: usize,
    pub(crate) max_batch_size: usize,
    pub(crate) next_stream_id: u64,
    pub(crate) base_gpu_bytes: u64,
    pub(crate) memory_guard: MemoryGuard,
    pub(crate) vision_mode: Option<ResolvedVisionMode>,
    pub(crate) vision_idle_turns: Option<usize>,
    pub(crate) text_turns_since_vision: usize,
    pub(crate) gpu_active_bytes: Arc<AtomicU64>,
    pub(crate) vision_resident: Arc<AtomicBool>,
    pub(crate) inflight_chats: Arc<AtomicUsize>,
    pub(crate) pending_chats: Arc<AtomicUsize>,
    pub(crate) active_requests: Arc<AtomicUsize>,
    pub(crate) reclaim_pending: Arc<AtomicBool>,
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

/// Unified RAM threshold (`<= 28 GiB`) at or below which loading `MTP` alongside `DFlash2`
/// is skipped by default to save ~530 MiB of wired GPU memory on 24 GB Macs.
const COMPACT_SKIP_REDUNDANT_MTP_RAM_BYTES: u64 = 28 * 1024 * 1024 * 1024;

#[must_use]
const fn should_skip_redundant_mtp(phys_ram: u64, has_dflash: bool, force_mtp: bool) -> bool {
    phys_ram > 0 && phys_ram <= COMPACT_SKIP_REDUNDANT_MTP_RAM_BYTES && has_dflash && !force_mtp
}

pub(crate) fn init_runtime(
    cfg: &EngineConfig,
    shared: WorkerShared,
) -> Result<(WorkerRuntime, InitResult), EngineError> {
    let t0 = Instant::now();
    let backend = MlxBackend::new()?;
    let mlx_version = backend.version();
    let model_cfg = ModelConfig::from_dir(&cfg.model_dir)?;
    let is_fitq = oxil_models::split_fitq_file_path(&cfg.model_dir).1
        || has_fitq_file(oxil_models::split_fitq_file_path(&cfg.model_dir).0);
    let default_bits = model_cfg.effective_bulk_bits(is_fitq);
    let model_id = model_cfg.model_id;
    let weight_digest = checkpoint_weight_digest(&cfg.model_dir);
    let cache_namespace = format!("{model_id}@w:{weight_digest}");

    let phys_ram = physical_memory_bytes();
    let ple_backing = cfg.ple_offload.resolve_for_model(phys_ram, default_bits);
    let requested_vision = cfg.vision_mode.resolve();
    let dflash = match cfg.dflash_dir.as_deref() {
        Some(d) => match DFlash2DraftModel::load(d, cfg.dflash_q8, DFlashTapMode::PostNextHcMix) {
            Ok(df) => Some(df),
            Err(err) if cfg.dflash_auto_discovered => {
                tracing::warn!(
                    path = %d.display(),
                    error = %err,
                    "auto-discovered DFlash2 checkpoint failed to load; continuing without DFlash2"
                );
                None
            }
            Err(err) => return Err(err.into()),
        },
        None => None,
    };
    let force_mtp = std::env::var("OXIL_FORCE_MTP")
        .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
    let skip_mtp =
        cfg.enable_mtp && should_skip_redundant_mtp(phys_ram, dflash.is_some(), force_mtp);
    if skip_mtp {
        tracing::info!(
            system_ram_gib = phys_ram / (1024 * 1024 * 1024),
            "skipping redundant MTP head on <=28 GiB Mac while DFlash2 is active (~530 MiB wired RAM saved; set OXIL_FORCE_MTP=1 to keep both)"
        );
    }
    let effective_enable_mtp = cfg.enable_mtp && !skip_mtp;
    let (model, mtp) = Qwen4MoeModel::load_with_options_and_mtp(
        &cfg.model_dir,
        Qwen4LoadOptions {
            ple_backing,
            ple_row_cache_bytes: cfg.ple_row_cache_bytes,
            vision_mode: requested_vision,
        },
        effective_enable_mtp,
    )?;
    let max_context_tokens = model.config().max_position_embeddings;
    // Populate `vision_cfg` from parsed config (not resident tower) so async CPU predecode works
    // even before lazy on-demand `Qwen4VisionTower` loading.
    let vision_cfg = model.vision_config().cloned();
    let vision_mode = model.vision_mode();
    let tokenizer = Qwen4Tokenizer::load(&cfg.model_dir)?;

    let warmup_secs =
        model.warmup_serving_shaders(&backend, cfg.kv_mode, mtp.as_ref(), dflash.as_ref())?;
    let direct_qwen4_ready = model.direct_metal_ready();
    let direct_qwen4_decline = model.direct_metal_decline_reason();
    let direct_dflash_ready = dflash
        .as_ref()
        .is_some_and(DFlash2DraftModel::direct_metal_ready);
    let direct_dflash_decline = dflash
        .as_ref()
        .and_then(DFlash2DraftModel::direct_metal_decline_reason);
    tracing::info!(
        model_id = %model_id,
        warmup_ms = format_args!("{:.1}", warmup_secs * 1_000.0),
        gpu_working_set_gib = backend.recommended_working_set_bytes().as_bytes() / (1024 * 1024 * 1024),
        direct_qwen4 = direct_qwen4_ready,
        direct_qwen4_fallback = direct_qwen4_decline.unwrap_or("none"),
        direct_dflash = direct_dflash_ready,
        direct_dflash_fallback = direct_dflash_decline.unwrap_or("none"),
        "boot Metal shader warmup complete"
    );

    let (planner, drift) = (PlannerConfig::default(), DriftGuardConfig::default());
    let store = match cfg.ssd_cache_dir.as_ref() {
        Some(dir) => HypicStore::open_tiered_with_budget(planner, drift, dir, cfg.ssd_max_bytes)?,
        None => HypicStore::new(planner, drift),
    };
    let telemetry = TelemetrySink::new(cfg.ssd_cache_dir.as_deref());
    let base_gpu_bytes = backend.memory_stats().active.as_bytes();
    shared
        .gpu_active_bytes
        .store(base_gpu_bytes, Ordering::Relaxed);
    shared
        .vision_resident
        .store(model.vision_resident(), Ordering::Release);

    let ceiling_bytes = cfg.memory_guard.ceiling().as_bytes();
    let vision_idle_turns = if vision_mode == Some(ResolvedVisionMode::Lazy) {
        let effective_ram =
            if ceiling_bytes > 0 && ceiling_bytes <= COMPACT_CEILING_IDLE_THRESHOLD_BYTES {
                ceiling_bytes
            } else {
                phys_ram
            };
        cfg.vision_mode.idle_evict_text_turns(effective_ram)
    } else {
        None
    };

    let direct_tag = oxil_models::active_direct_metal_tag();
    let decode_backend = match (direct_qwen4_ready, dflash.is_some(), direct_dflash_ready) {
        (true, true, true) | (true, false, _) => direct_tag.to_owned(),
        (true, true, false) => format!("{direct_tag} (dflash:libmlx)"),
        (false, true, true) => format!("libmlx (dflash:{direct_tag})"),
        (false, _, _) => "libmlx".to_owned(),
    };

    let requested_batch = if cfg.max_batch_size == 0 {
        default_max_batch_size(phys_ram)
    } else {
        cfg.max_batch_size
    };
    let max_batch_size = requested_batch.clamp(1, DIRECT_BATCH_MAX_STREAMS);
    if cfg.max_batch_size > DIRECT_BATCH_MAX_STREAMS {
        tracing::warn!(
            requested = cfg.max_batch_size,
            clamped = max_batch_size,
            "requested max_batch_size exceeds Direct Metal batch limit; clamped"
        );
    }

    let info = LoadedModelInfo {
        model_id: model_id.clone(),
        architecture: "qwen4_moe".to_owned(),
        max_context_tokens,
        mlx_version,
        mtp_loaded: mtp.is_some(),
        dflash_loaded: dflash.is_some(),
        vision_loaded: model.has_vision(),
        vision_mode,
        kv_mode: cfg.kv_mode,
        ple_backing: if model.ple_is_mmap() {
            ResolvedPleBacking::Mmap
        } else {
            ResolvedPleBacking::Ram
        },
        decode_backend,
        max_batch_size,
        load_secs: t0.elapsed().as_secs_f64(),
    };
    let runtime = WorkerRuntime {
        backend,
        model,
        model_dir: cfg.model_dir.clone(),
        tokenizer,
        token_cache: TurnTokenCache::new(),
        mtp,
        dflash,
        store,
        hot_pool: HotSessionPool::with_limits(
            cfg.hot_pool_bytes,
            cfg.hot_pool_max_slots,
            cfg.hot_pool_max_checkpoints,
        ),
        media_cache: MediaCache::new(shared.cached_visual_keys),
        media_cfg: MediaConfig {
            allow_local_paths: cfg.allow_local_media,
            ..MediaConfig::default()
        },
        telemetry,
        cache_namespace,
        max_context_tokens,
        kv_mode: cfg.kv_mode,
        chunk_tokens: if phys_ram > 0 && phys_ram <= COMPACT_SKIP_REDUNDANT_MTP_RAM_BYTES {
            let clamped = cfg.chunk_tokens.clamp(512, 2_048);
            if clamped != cfg.chunk_tokens {
                tracing::info!(
                    requested = cfg.chunk_tokens,
                    clamped,
                    system_ram_gib = phys_ram / (1024 * 1024 * 1024),
                    "clamped prefill chunk_tokens on <=28 GiB Mac to bound peak transient RAM"
                );
            }
            clamped
        } else {
            cfg.chunk_tokens.max(512)
        },
        max_batch_size,
        next_stream_id: 1,
        base_gpu_bytes,
        memory_guard: cfg.memory_guard,
        vision_mode,
        vision_idle_turns,
        text_turns_since_vision: 0,
        gpu_active_bytes: shared.gpu_active_bytes,
        vision_resident: shared.vision_resident,
        inflight_chats: shared.inflight_chats,
        pending_chats: shared.pending_chats,
        active_requests: shared.active_requests,
        reclaim_pending: shared.reclaim_pending,
    };
    Ok((runtime, InitResult { info, vision_cfg }))
}

/// Computes a fast, deterministic 16-hex-char `blake3` fingerprint over the checkpoint's config
/// and weight manifest/header bytes so `HYPIC` SSD cache prefixes are scoped to exact weights.
fn checkpoint_weight_digest(model_dir: &Path) -> String {
    let mut hasher = blake3::Hasher::new();
    let (dir, is_direct_fitq) = oxil_models::split_fitq_file_path(model_dir);
    let cfg_path = dir.join("config.json");
    if let Ok(bytes) = fs::read(&cfg_path) {
        hasher.update(b"config.json\0");
        hasher.update(&bytes);
    }
    if is_direct_fitq {
        hash_fitq_header(&mut hasher, model_dir);
        let hex = hasher.finalize().to_hex();
        return hex.as_str()[..16].to_owned();
    }
    let index_path = dir.join("model.safetensors.index.json");
    let single_st_path = dir.join("model.safetensors");
    if let Ok(bytes) = fs::read(&index_path) {
        hasher.update(b"index.json\0");
        hasher.update(&bytes);
        if let Ok(root) = serde_json::from_slice::<serde_json::Value>(&bytes)
            && let Some(map) = root
                .get("weight_map")
                .and_then(serde_json::Value::as_object)
        {
            let mut shards: Vec<&str> =
                map.values().filter_map(serde_json::Value::as_str).collect();
            shards.sort_unstable();
            shards.dedup();
            for shard in shards {
                hasher.update(shard.as_bytes());
                let shard_path = dir.join(shard);
                hash_safetensors_head(&mut hasher, &shard_path);
            }
        }
    } else if single_st_path.is_file() {
        hasher.update(b"model.safetensors\0");
        hash_safetensors_head(&mut hasher, &single_st_path);
    } else if let Some(fitq_path) = find_first_fitq_file(dir) {
        hash_fitq_header(&mut hasher, &fitq_path);
    }
    let hex = hasher.finalize().to_hex();
    hex.as_str()[..16].to_owned()
}

fn hash_up_to(file: &mut fs::File, hasher: &mut blake3::Hasher, max_bytes: usize) {
    let mut rem = max_bytes;
    let mut buf = [0u8; 4096];
    while rem > 0 {
        let want = rem.min(buf.len());
        match file.read(&mut buf[..want]) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                hasher.update(&buf[..n]);
                rem -= n;
            }
        }
    }
}

fn hash_safetensors_head(hasher: &mut blake3::Hasher, path: &Path) {
    let Ok(mut file) = fs::File::open(path) else {
        return;
    };
    if let Ok(meta) = file.metadata() {
        hasher.update(&meta.len().to_le_bytes());
    }
    let mut len_buf = [0u8; 8];
    if file.read_exact(&mut len_buf).is_err() {
        return;
    }
    hasher.update(&len_buf);
    let hlen = usize::try_from(u64::from_le_bytes(len_buf))
        .unwrap_or(0)
        .min(1_048_576);
    hash_up_to(&mut file, hasher, hlen.saturating_add(4096));
}

fn find_first_fitq_file(model_dir: &Path) -> Option<PathBuf> {
    let default_path = model_dir.join("model.fitq");
    if default_path.is_file() {
        return Some(default_path);
    }
    let mut found: Vec<PathBuf> = fs::read_dir(model_dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "fitq"))
        .collect();
    found.sort();
    found.into_iter().next()
}

fn hash_fitq_header(hasher: &mut blake3::Hasher, path: &Path) {
    hasher.update(b"fitq\0");
    let Ok(mut file) = fs::File::open(path) else {
        return;
    };
    if let Ok(meta) = file.metadata() {
        hasher.update(&meta.len().to_le_bytes());
    }
    let mut preamble = [0u8; 16];
    if file.read_exact(&mut preamble).is_err() {
        return;
    }
    hasher.update(&preamble);
    let hdr_len_u64 = u64::from_le_bytes([
        preamble[8],
        preamble[9],
        preamble[10],
        preamble[11],
        preamble[12],
        preamble[13],
        preamble[14],
        preamble[15],
    ]);
    let hdr_len = usize::try_from(hdr_len_u64)
        .unwrap_or(0)
        .min(32 * 1024 * 1024);
    hash_up_to(&mut file, hasher, hdr_len);
}

fn has_fitq_file(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let p = entry.path();
        p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("fitq"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_weight_digest_detects_in_place_updates() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir =
            std::env::temp_dir().join(format!("oxil_weight_digest_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;

        fs::write(dir.join("config.json"), r#"{"model_type":"qwen4_moe"}"#)?;
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"shard-0.safetensors","b":"shard-1.safetensors"}}"#,
        )?;
        fs::write(
            dir.join("shard-0.safetensors"),
            b"\x08\x00\x00\x00\x00\x00\x00\x00{}old_w0",
        )?;
        fs::write(
            dir.join("shard-1.safetensors"),
            b"\x08\x00\x00\x00\x00\x00\x00\x00{}old_w1",
        )?;
        let d1 = checkpoint_weight_digest(&dir);
        assert_eq!(d1.len(), 16);
        assert_eq!(d1, checkpoint_weight_digest(&dir));

        // Same size, modified shard 1 bytes -> must change digest!
        fs::write(
            dir.join("shard-1.safetensors"),
            b"\x08\x00\x00\x00\x00\x00\x00\x00{}new_w1",
        )?;
        let d2 = checkpoint_weight_digest(&dir);
        assert_ne!(d1, d2);

        // Config change (e.g., oQ3e -> oQ3h) -> must change digest!
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen4_moe","omlx_oqh":{"version":2}}"#,
        )?;
        let d3 = checkpoint_weight_digest(&dir);
        assert_ne!(d2, d3);

        // Auxiliary .fitq next to model.safetensors must NOT mask model.safetensors edits.
        let single_dir = std::env::temp_dir().join(format!(
            "oxil_weight_digest_fitq_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&single_dir);
        fs::create_dir_all(&single_dir)?;
        fs::write(single_dir.join("aux.fitq"), b"FITQ\x01\x00\x00\x00\x00")?;
        fs::write(single_dir.join("model.safetensors"), b"safetensors_a")?;
        let s1 = checkpoint_weight_digest(&single_dir);
        fs::write(single_dir.join("model.safetensors"), b"safetensors_b")?;
        assert_ne!(s1, checkpoint_weight_digest(&single_dir));

        // Pure .fitq directory hashes the full header beyond the 16-byte preamble.
        fs::remove_file(single_dir.join("model.safetensors"))?;
        let mut fitq_blob = Vec::new();
        fitq_blob.extend_from_slice(b"FITQ");
        fitq_blob.extend_from_slice(&1u32.to_le_bytes());
        let hdr_a = vec![b' '; 48];
        fitq_blob.extend_from_slice(&(hdr_a.len() as u64).to_le_bytes());
        fitq_blob.extend_from_slice(&hdr_a);
        fs::write(single_dir.join("model.fitq"), &fitq_blob)?;
        let f1 = checkpoint_weight_digest(&single_dir);
        fitq_blob[16 + 20] = b'X';
        fs::write(single_dir.join("model.fitq"), &fitq_blob)?;
        assert_ne!(f1, checkpoint_weight_digest(&single_dir));

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&single_dir);
        Ok(())
    }

    #[test]
    fn compact_mac_skips_redundant_mtp_only_when_dflash_is_loaded() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert!(should_skip_redundant_mtp(24 * GIB, true, false));
        assert!(!should_skip_redundant_mtp(24 * GIB, false, false));
        assert!(!should_skip_redundant_mtp(24 * GIB, true, true));
        assert!(!should_skip_redundant_mtp(32 * GIB, true, false));
        assert!(!should_skip_redundant_mtp(64 * GIB, true, false));
    }
}
