//! Additive `/health.diag` performance flight recorder shared across all three inference engines.
//!
//! Zero cost on the decode hot path: atomic per-request counters are updated once at request end,
//! and macOS thermal / Low Power Mode / active `OXIL_*` env names are queried only on `GET /health`.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

const UNSET_U64: u64 = u64::MAX;

static LAST_SPEC_ACCEPT_X1000: AtomicU64 = AtomicU64::new(UNSET_U64);
static LAST_PROMPT_REUSE_X1000: AtomicU64 = AtomicU64::new(UNSET_U64);

/// Records speculative acceptance length and prompt KV cache reuse ratio for the last request.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn record_request_diag(
    spec_mean_accept_len: Option<f64>,
    prompt_tokens: usize,
    cached_tokens: usize,
) {
    if let Some(al) = spec_mean_accept_len
        && al.is_finite()
        && al > 0.0
    {
        LAST_SPEC_ACCEPT_X1000.store((al * 1000.0).round() as u64, Ordering::Relaxed);
    }
    if prompt_tokens > 0 {
        let ratio = (cached_tokens.min(prompt_tokens) as f64) / (prompt_tokens as f64);
        LAST_PROMPT_REUSE_X1000.store((ratio * 1000.0).round() as u64, Ordering::Relaxed);
    }
}

/// Lists sorted `OXIL_*` environment variable *names* currently set (never values, zero leakage).
#[must_use]
pub fn active_oxil_env_names() -> Vec<String> {
    let mut names: Vec<String> = std::env::vars_os()
        .filter_map(|(k, v)| {
            let ks = k.to_str()?;
            if ks.starts_with("OXIL_") && !v.is_empty() {
                Some(ks.to_owned())
            } else {
                None
            }
        })
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Additive performance flight-recorder payload exposed under `GET /health` -> `"diag"`.
#[derive(Debug, Clone, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct PerfDiagJson {
    /// Apple GPU family (`7`=M1, `8`=M2, `9`=M3/M4, `10`=M5).
    pub apple_family: u32,
    /// Hardware GPU core count.
    pub gpu_cores: u32,
    /// Effective working set in bytes (reflects `OXIL_MAX_WORKING_SET_MB` if active).
    pub working_set_bytes: u64,
    /// Native hardware `recommendedMaxWorkingSetSize` in bytes.
    pub hw_working_set_bytes: u64,
    /// Bytes currently registered in static weight `MTLResidencySet`s.
    pub weight_residency_bytes: u64,
    /// Enforced hard residency ceiling in bytes.
    pub max_residency_bytes: u64,
    /// Whether static weight residency hit its ceiling (triggering Metal 3 fallback).
    pub residency_capped: bool,
    /// Whether `OxilResidencyHeartbeat` currently holds wired `requestResidency`.
    pub residency_pinned: bool,
    /// Active zero-copy mmap alignment (`8` on tight RAM, `16` otherwise), when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_nocopy_align: Option<u32>,
    /// Reason Metal 4 fell back to Metal 3 (`"none"` when running on Metal 4).
    pub metal4_fallback_reason: String,
    /// Active prefill backend (`"libmlx"`, `"direct-metal4"`, `"direct-metal3"`).
    pub prefill_backend: String,
    /// Whether `MTL4CommitOptions` feedback handler is enabled (`--gpu-timing` or `OXIL_M4_FEEDBACK=1`).
    pub m4_feedback_enabled: bool,
    /// Live macOS thermal state (`"nominal"`, `"fair"`, `"serious"`, `"critical"`).
    pub thermal_state: String,
    /// Whether macOS Low Power Mode is enabled.
    pub low_power_mode: bool,
    /// Total completed Metal command buffers recorded since startup.
    pub cb_commits: u64,
    /// Subset of completed CBs with valid Metal `GPUStartTime`/`GPUEndTime` timestamps.
    pub cb_gpu_timed_commits: u64,
    /// Mean wall-clock wait duration per command buffer (`ms`).
    pub cb_mean_wait_ms: f64,
    /// Mean GPU execution duration per command buffer (`ms`).
    pub cb_mean_gpu_ms: f64,
    /// Estimated driver/commit overhead per command buffer (`max(0, wait - gpu)` in `ms`).
    pub cb_overhead_ms: f64,
    /// Peak observed wall-clock command buffer wait (`ms`).
    pub cb_max_wait_ms: f64,
    /// Last observed speculative mean acceptance length (`DFlash2` / `MTP`), when active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_mean_accept_len: Option<f64>,
    /// Prompt KV prefix cache reuse ratio (`0.0..=1.0`) on the last completed request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_prompt_cache_reuse: Option<f64>,
    /// Active `OXIL_*` environment variable names (sorted, values omitted).
    pub active_oxil_envs: Vec<String>,
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Captures a live performance flight-recorder snapshot for `/health`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn snapshot(
    prefill_backend: &str,
    metal4_fallback_reason: &str,
    min_nocopy_align: Option<u32>,
) -> PerfDiagJson {
    let m = oxil_backend::oxil_metal::perf_diag_snapshot();
    let spec_raw = LAST_SPEC_ACCEPT_X1000.load(Ordering::Relaxed);
    let reuse_raw = LAST_PROMPT_REUSE_X1000.load(Ordering::Relaxed);
    PerfDiagJson {
        apple_family: m.apple_family,
        gpu_cores: m.gpu_cores,
        working_set_bytes: m.working_set_bytes,
        hw_working_set_bytes: m.hw_working_set_bytes,
        weight_residency_bytes: m.weight_residency_bytes,
        max_residency_bytes: m.max_residency_bytes,
        residency_capped: m.residency_capped,
        residency_pinned: m.residency_pinned,
        min_nocopy_align,
        metal4_fallback_reason: metal4_fallback_reason.to_owned(),
        prefill_backend: prefill_backend.to_owned(),
        m4_feedback_enabled: m.m4_feedback_enabled,
        thermal_state: m.thermal_state,
        low_power_mode: m.low_power_mode,
        cb_commits: m.cb_commits,
        cb_gpu_timed_commits: m.cb_gpu_timed_commits,
        cb_mean_wait_ms: round3(m.cb_mean_wait_ms),
        cb_mean_gpu_ms: round3(m.cb_mean_gpu_ms),
        cb_overhead_ms: round3(m.cb_overhead_ms),
        cb_max_wait_ms: round2(m.cb_max_wait_ms),
        spec_mean_accept_len: (spec_raw != UNSET_U64).then(|| round2(spec_raw as f64 / 1000.0)),
        last_prompt_cache_reuse: (reuse_raw != UNSET_U64)
            .then(|| round2(reuse_raw as f64 / 1000.0)),
        active_oxil_envs: active_oxil_env_names(),
    }
}

/// Additive Metal 4 GPU queue-wait / stall fields merged into untyped `/health` JSON objects.
#[must_use]
pub fn gpu_queue_fields() -> serde_json::Map<String, serde_json::Value> {
    let g = oxil_backend::oxil_metal::gpu_queue_stats();
    let v = serde_json::json!({
        "gpu_wait_last_secs": g.last_wait_secs,
        "gpu_wait_max_secs": g.max_wait_secs,
        "gpu_wait_timeout_secs": g.timeout_cap_secs,
        "gpu_wait_stalled": g.stall_active,
        "gpu_stall_secs": g.stall_secs,
        "gpu_stalls_total": g.stalls_total,
        "gpu_stalls_survived": g.stalls_survived,
        "gpu_wait_timeouts": g.wait_timeouts,
        "gpu_recoveries": g.recoveries,
        "gpu_inflight_commits": g.inflight_commits,
    });
    match v {
        serde_json::Value::Object(map) => map,
        _ => serde_json::Map::new(),
    }
}

/// Builds the Mistral 5 `/health` JSON payload including additive `diag` telemetry.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
#[must_use]
pub fn m5_health_payload(
    vm_pressure: &str,
    model_id: &str,
    model: &oxil_models::Mistral5Model,
    phys_footprint_bytes: u64,
    disk_read_bytes: u64,
    pool: &oxil_models::M5PoolStats,
    batch: &crate::mistral5_batch::M5BatchStats,
) -> serde_json::Value {
    let backend = if model.used_metal4() {
        "direct-metal4"
    } else {
        "direct-metal3"
    };
    let vmode = match model.vision_mode() {
        Some(oxil_models::ResolvedVisionMode::Eager) => "eager",
        Some(oxil_models::ResolvedVisionMode::Lazy) => "lazy",
        _ => "off",
    };
    let kv_mode = match model.kv_mode() {
        oxil_models::Mistral5KvMode::Fp8 => "fp8",
        oxil_models::Mistral5KvMode::Tq4 => "tq4",
    };
    let model_format = match model.config.expert_format {
        oxil_models::Mistral5ExpertFormat::Gguf => "gguf",
        oxil_models::Mistral5ExpertFormat::FitqOqhV2 => "fitq",
        oxil_models::Mistral5ExpertFormat::AffineQ3Gs64 => "mlx",
        oxil_models::Mistral5ExpertFormat::Mxfp4 => {
            let low = model_id.to_ascii_lowercase();
            if low.contains("mlx")
                || low.contains("4bit")
                || low.contains("6bit")
                || low.contains("8bit")
                || low.contains("oq3")
            {
                "mlx"
            } else {
                "native"
            }
        }
    };
    let fb = if model.used_metal4() {
        "none"
    } else {
        "metal3_active"
    };
    let mut diag = snapshot(backend, fb, None);
    if diag.weight_residency_bytes == 0 {
        diag.weight_residency_bytes = model
            .mapped_weight_bytes()
            .saturating_add(model.owned_weight_bytes());
    }
    let mut body = serde_json::json!({
        "status": if vm_pressure == "critical" { "degraded" } else { "ok" },
        "version": env!("CARGO_PKG_VERSION"),
        "loaded_model": model_id,
        "architecture": "mistral5_nemochonk",
        "model_format": model_format,
        "decode_backend": backend,
        "mtp_loaded": model.mtp_enabled(),
        "vision_loaded": model.vision_loaded(),
        "vision_mode": vmode,
        "vision_resident": model.vision_resident(),
        "kv_mode": kv_mode,
        "max_context_tokens": model.config.max_position_embeddings,
        "phys_footprint_bytes": phys_footprint_bytes,
        "disk_read_bytes": disk_read_bytes,
        "mapped_weight_bytes": model.mapped_weight_bytes(),
        "owned_weight_bytes": model.owned_weight_bytes(),
        "kv_cache_bytes": pool.hot_pool_bytes,
        "hot_slots_active": pool.hot_slots_active,
        "hot_slots_max": pool.hot_slots_max,
        "hot_pool_bytes": pool.hot_pool_bytes,
        "parked_side_active": pool.parked_side_active,
        "ssd_cache_enabled": pool.ssd_enabled,
        "ssd_cached_chunks": pool.ssd_chunk_count,
        "ssd_total_bytes": pool.ssd_total_bytes,
        "max_batch_size": batch.max_batch_size,
        "active_requests": batch.active_requests,
        "queued_requests": batch.queued_requests,
        "prefill_tokens_done": pool.prefill_tokens_done,
        "prefill_tokens_total": pool.prefill_tokens_total,
        "memory_pressure": vm_pressure,
        "diag": diag,
    });
    if let Some(obj) = body.as_object_mut() {
        obj.extend(gpu_queue_fields());
    }
    body
}
