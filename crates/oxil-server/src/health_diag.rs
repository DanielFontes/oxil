//! Additive `/health.diag` performance flight recorder shared across all three inference engines.
//!
//! Zero cost on the decode hot path: atomic per-request counters are updated once at request end,
//! and macOS thermal / Low Power Mode / active `OXIL_*` env names are queried only on `GET /health`.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use oxil_backend::ByteBudget;
use oxil_engine::{
    EngineError, MemoryGuard, MemoryPressureLevel, current_disk_read_bytes, current_phys_footprint,
};
use serde::Serialize;

const UNSET_U64: u64 = u64::MAX;

static LAST_SPEC_ACCEPT_X1000: AtomicU64 = AtomicU64::new(UNSET_U64);
static LAST_PROMPT_REUSE_X1000: AtomicU64 = AtomicU64::new(UNSET_U64);
static LAST_TTFT_MS_X10: AtomicU64 = AtomicU64::new(UNSET_U64);
static LAST_DECODE_TS_X10: AtomicU64 = AtomicU64::new(UNSET_U64);
static LAST_PREFILL_TS_X10: AtomicU64 = AtomicU64::new(UNSET_U64);
static LAST_CACHE_MODE_ID: AtomicU64 = AtomicU64::new(0);
static LAST_PROMPT_TOKENS: AtomicU64 = AtomicU64::new(UNSET_U64);
static LIVE_TOK_TOTAL: AtomicU64 = AtomicU64::new(0);
static LIVE_TOK_LAST_MS: AtomicU64 = AtomicU64::new(0);
static LIVE_SAMPLE_PREV_TOK: AtomicU64 = AtomicU64::new(0);
static LIVE_SAMPLE_PREV_MS: AtomicU64 = AtomicU64::new(0);
static LIVE_SAMPLE_RATE_X10: AtomicU64 = AtomicU64::new(UNSET_U64);

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Records `n` freshly decoded tokens on the streaming hot path (2 relaxed atomics, zero locks).
pub fn record_live_token(n: u64) {
    if n == 0 {
        return;
    }
    LIVE_TOK_TOTAL.fetch_add(n, Ordering::Relaxed);
    LIVE_TOK_LAST_MS.store(now_epoch_ms(), Ordering::Relaxed);
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn sample_live_decode_tok_s() -> Option<f64> {
    let now = now_epoch_ms();
    let last_tok_ms = LIVE_TOK_LAST_MS.load(Ordering::Relaxed);
    if last_tok_ms == 0 || now.saturating_sub(last_tok_ms) > 1500 {
        LIVE_SAMPLE_RATE_X10.store(UNSET_U64, Ordering::Relaxed);
        LIVE_SAMPLE_PREV_TOK.store(LIVE_TOK_TOTAL.load(Ordering::Relaxed), Ordering::Relaxed);
        LIVE_SAMPLE_PREV_MS.store(now, Ordering::Relaxed);
        return None;
    }
    let cur_tok = LIVE_TOK_TOTAL.load(Ordering::Relaxed);
    let prev_ms = LIVE_SAMPLE_PREV_MS.load(Ordering::Relaxed);
    let prev_tok = LIVE_SAMPLE_PREV_TOK.load(Ordering::Relaxed);
    let dt_ms = now.saturating_sub(prev_ms);
    if prev_ms == 0 {
        LIVE_SAMPLE_PREV_TOK.store(cur_tok, Ordering::Relaxed);
        LIVE_SAMPLE_PREV_MS.store(now, Ordering::Relaxed);
    } else if dt_ms >= 200 {
        let dtok = cur_tok.saturating_sub(prev_tok);
        if dtok > 0 {
            let rate = (dtok as f64) * 1000.0 / (dt_ms as f64);
            LIVE_SAMPLE_RATE_X10.store((rate * 10.0).round() as u64, Ordering::Relaxed);
        }
        LIVE_SAMPLE_PREV_TOK.store(cur_tok, Ordering::Relaxed);
        LIVE_SAMPLE_PREV_MS.store(now, Ordering::Relaxed);
    }
    let raw = LIVE_SAMPLE_RATE_X10.load(Ordering::Relaxed);
    (raw != UNSET_U64).then(|| round2(raw as f64 / 10.0))
}

fn encode_cache_mode(mode: &str) -> u64 {
    match mode {
        "hot_live" => 1,
        "hot_rewind" => 2,
        "cold" => 3,
        "stitch" | "ssd_stitch" | "ssd_prefix" => 4,
        "parked_side" => 5,
        _ => 0,
    }
}

const fn decode_cache_mode(id: u64) -> Option<&'static str> {
    match id {
        1 => Some("hot_live"),
        2 => Some("hot_rewind"),
        3 => Some("cold"),
        4 => Some("stitch"),
        5 => Some("parked_side"),
        _ => None,
    }
}

/// Records full end-of-request telemetry (TTFT, decode/prefill throughput, cache mode, AL)
/// for `/health.diag` and lightweight HUD clients (`oxil notch`).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn record_request_summary(
    spec_mean_accept_len: Option<f64>,
    prompt_tokens: usize,
    cached_tokens: usize,
    ttft_ms: f64,
    decode_tok_s: f64,
    recomputed_tokens: usize,
    cache_mode: &str,
) {
    record_request_diag(spec_mean_accept_len, prompt_tokens, cached_tokens);
    if prompt_tokens > 0 {
        LAST_PROMPT_TOKENS.store(prompt_tokens as u64, Ordering::Relaxed);
    }
    if ttft_ms.is_finite() && ttft_ms > 0.0 {
        LAST_TTFT_MS_X10.store((ttft_ms * 10.0).round() as u64, Ordering::Relaxed);
        if recomputed_tokens >= 32 {
            let pre_ts = (recomputed_tokens as f64) * 1000.0 / ttft_ms;
            if pre_ts.is_finite() && pre_ts > 0.0 {
                LAST_PREFILL_TS_X10.store((pre_ts * 10.0).round() as u64, Ordering::Relaxed);
            }
        }
    }
    if decode_tok_s.is_finite() && decode_tok_s > 0.0 {
        LAST_DECODE_TS_X10.store((decode_tok_s * 10.0).round() as u64, Ordering::Relaxed);
    }
    let cm = encode_cache_mode(cache_mode);
    if cm != 0 {
        LAST_CACHE_MODE_ID.store(cm, Ordering::Relaxed);
    }
}

/// Convenience helper recording end-of-request telemetry from a [`oxil_models::UniversalGenOutcome`].
pub fn record_univ_outcome(out: &oxil_models::UniversalGenOutcome) {
    let mode = if out.cached_tokens > 0 {
        "hot_live"
    } else {
        "cold"
    };
    record_request_summary(
        (out.block_size > 1).then_some(out.mean_accept_len),
        out.prompt_tokens,
        out.cached_tokens,
        out.ttft_ms,
        out.decode_tok_s,
        out.prompt_tokens.saturating_sub(out.cached_tokens),
        mode,
    );
}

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
    /// Live rolling decode throughput (`tok/s`) while at least one request is actively streaming.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_decode_tok_s: Option<f64>,
    /// Decode throughput (`tok/s`) of the most recent completed request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_decode_tok_s: Option<f64>,
    /// Time to first token (`ms`) of the most recent completed request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_ttft_ms: Option<f64>,
    /// Prefill throughput (`tok/s`) of the most recent request with `>= 32` recomputed tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_prefill_tok_s: Option<f64>,
    /// Cache reuse mode (`"hot_live"`, `"hot_rewind"`, `"cold"`, `"stitch"`, `"parked_side"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_cache_mode: Option<&'static str>,
    /// Total prompt tokens of the most recent completed request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_prompt_tokens: Option<usize>,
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
    let ttft_raw = LAST_TTFT_MS_X10.load(Ordering::Relaxed);
    let dec_raw = LAST_DECODE_TS_X10.load(Ordering::Relaxed);
    let pre_raw = LAST_PREFILL_TS_X10.load(Ordering::Relaxed);
    let prompt_raw = LAST_PROMPT_TOKENS.load(Ordering::Relaxed);
    let cache_mode = decode_cache_mode(LAST_CACHE_MODE_ID.load(Ordering::Relaxed));
    let live_decode_tok_s = sample_live_decode_tok_s();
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
        live_decode_tok_s,
        last_decode_tok_s: (dec_raw != UNSET_U64).then(|| round2(dec_raw as f64 / 10.0)),
        last_ttft_ms: (ttft_raw != UNSET_U64).then(|| round2(ttft_raw as f64 / 10.0)),
        last_prefill_tok_s: (pre_raw != UNSET_U64).then(|| round2(pre_raw as f64 / 10.0)),
        last_cache_mode: cache_mode,
        last_prompt_tokens: (prompt_raw != UNSET_U64)
            .then(|| usize::try_from(prompt_raw).unwrap_or(usize::MAX)),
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
        if oxil_metal::probe_caps().has_metal4_nax {
            "direct-metal4-nax"
        } else {
            "direct-metal4"
        }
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
        "status": if matches!(vm_pressure, "critical" | "hard") { "degraded" } else { "ok" },
        "version": env!("CARGO_PKG_VERSION"),
        "loaded_model": model_id,
        "architecture": "mistral5_nemochonk",
        "model_format": model_format,
        "decode_backend": backend,
        "nax_active": backend == "direct-metal4-nax",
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

/// Appends one `TelemetryRow`-compatible JSONL record for a completed Mistral 5 request.
#[allow(clippy::too_many_arguments)]
pub fn append_m5_telemetry_jsonl(
    path: &Path,
    req_id: u64,
    endpoint: &str,
    mode: &str,
    dec: &oxil_models::Mistral5DecodeStats,
    pre: &oxil_models::M5PrefillReport,
    completion_tokens: usize,
    dec_ts: f64,
    mtp_acc: f64,
    al: f64,
    tools_in: usize,
    tools_out: &[String],
    effort_lbl: &str,
    temp: f32,
    phys_gb: f64,
    live_kv_mb: f64,
    finish_reason: &str,
) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let ts_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0u64, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
    let row = serde_json::json!({
        "ts_unix_ms": ts_ms, "id": req_id, "endpoint": endpoint,
        "architecture": "mistral5_nemochonk", "cache_mode": mode,
        "hot_hit": pre.hot_session_hit, "parked_hot": pre.parked_side,
        "prompt_tokens": dec.prompt_tokens, "cached_tokens": pre.cached_tokens,
        "prefix_reused_tokens": pre.prefix_reused_tokens, "stitched_tokens": pre.stitched_tokens,
        "recomputed_tokens": pre.recomputed_tokens, "ssd_hydrated_chunks": pre.ssd_hydrated_chunks,
        "ssd_recorded_chunks": pre.ssd_recorded_chunks, "ssd_hydrate_ms": pre.ssd_hydrate_ms,
        "ttft_ms": dec.prefill_ms, "prefill_ms": dec.prefill_ms, "decode_ms": dec.decode_ms,
        "completion_tokens": completion_tokens, "decode_tok_s": dec_ts,
        "mtp_enabled": dec.mtp_used, "mtp_acceptance_rate": mtp_acc, "spec_al": al,
        "tools_in": tools_in, "tool_calls_out": tools_out, "reasoning_effort": effort_lbl,
        "temp": temp, "gpu_active_gb_after": phys_gb, "live_kv_mb": live_kv_mb,
        "finish_reason": finish_reason,
    });
    if let Ok(line) = serde_json::to_string(&row)
        && let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path)
    {
        let _ = writeln!(f, "{line}");
    }
}

/// Resolves combined `/health` `memory_pressure` label from [`MemoryGuard`] and macOS VM pressure.
#[must_use]
pub fn direct_pressure_label(guard: &MemoryGuard, phys_bytes: u64, vm_level: u32) -> &'static str {
    let phys = ByteBudget(phys_bytes);
    match (guard.evaluate(phys, phys), vm_level) {
        (_, 4) => "critical",
        (MemoryPressureLevel::Hard, _) => "hard",
        (MemoryPressureLevel::Soft, _) => "soft",
        (MemoryPressureLevel::Ok, 2) => "warn",
        (MemoryPressureLevel::Ok, _) => "ok",
    }
}

/// Enforces `--memory-ceiling-gib` admission on Direct Metal 4 routers (`Mistral 5` & `Universal`).
///
/// Reclaims idle hot slots (and lazy vision) before rejecting when idle (`active_requests == 0`),
/// and returns [`EngineError::MemoryPressure`] (HTTP `503` + `Retry-After`) if footprint stays at
/// or above the hard ceiling.
pub fn admit_direct_request<R: FnOnce(bool)>(
    guard: &MemoryGuard,
    active_requests: usize,
    reclaim_idle: R,
) -> Result<(), EngineError> {
    admit_direct_request_with(guard, active_requests, current_phys_footprint, reclaim_idle)
}

fn admit_direct_request_with<M: Fn() -> ByteBudget, R: FnOnce(bool)>(
    guard: &MemoryGuard,
    active_requests: usize,
    measure: M,
    reclaim_idle: R,
) -> Result<(), EngineError> {
    let phys = measure();
    match guard.evaluate(phys, phys) {
        MemoryPressureLevel::Ok => Ok(()),
        MemoryPressureLevel::Soft => {
            if active_requests == 0 {
                reclaim_idle(false);
            }
            Ok(())
        }
        MemoryPressureLevel::Hard => {
            if active_requests > 0 {
                return guard.check_admission(phys, phys);
            }
            reclaim_idle(true);
            let phys_after = measure();
            guard.check_admission(phys_after, phys_after)
        }
    }
}

/// Builds the Universal Direct Metal 4 `/health` JSON payload including additive `diag` telemetry.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn univ_health_payload(
    pressure_label: &str,
    state: &crate::univ_routes::UniversalAppState,
    phys: u64,
    pool: oxil_models::UnivPoolStats,
    batch: crate::univ_batch::UnivBatchStats,
) -> serde_json::Value {
    let splash = state.sessions.model().splash_status();
    let mut body = serde_json::json!({
        "splash_m1": splash.map(|(channels, layers)| serde_json::json!({
            "status": match channels {
                -1 => "off",
                0 => "fallback",
                _ => "active",
            },
            "ane_channels": channels.max(0),
            "hybrid_layers": layers,
        })),
        "status": if matches!(pressure_label, "critical" | "hard") { "degraded" } else { "ok" },
        "version": env!("CARGO_PKG_VERSION"),
        "loaded_model": state.model_id,
        "architecture": state.architecture,
        "model_format": state.sessions.model_format(),
        "decode_backend": state.decode_backend,
        "nax_active": state.decode_backend.contains("nax"),
        "kv_mode": state.kv_mode,
        "dflash_loaded": state.dflash_loaded,
        "mtp_loaded": false,
        "vision_loaded": false,
        "max_context_tokens": state.max_context_tokens,
        "phys_footprint_bytes": phys,
        "gpu_active_bytes": phys,
        "disk_read_bytes": current_disk_read_bytes(),
        "kv_cache_bytes": pool.total_kv_bytes,
        "hot_pool_slots": pool.hot_slots,
        "hot_pool_max_slots": pool.max_slots,
        "parked_side_active": pool.parked_side_active,
        "max_batch_size": batch.max_batch_size,
        "active_requests": batch.active_requests,
        "queued_requests": batch.queued_requests,
        "memory_pressure": pressure_label,
        "diag": snapshot(&state.decode_backend, &state.metal4_fallback_reason, Some(state.min_nocopy_align)),
    });
    if let Some(obj) = body.as_object_mut() {
        obj.extend(gpu_queue_fields());
    }
    body
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use oxil_engine::MemoryGuardConfig;

    use super::*;

    #[test]
    fn direct_admission_enforces_memory_ceiling_and_reclaims_when_idle() {
        let guard = MemoryGuard::with_physical_ram(
            MemoryGuardConfig::with_ceiling(ByteBudget::from_gib(1)),
            64 * 1024 * 1024 * 1024,
        );
        // Hard pressure when idle and reclaim does not drop below ceiling -> 503 MemoryPressure.
        let reclaimed = Cell::new(false);
        let res = admit_direct_request_with(
            &guard,
            0,
            || ByteBudget(1_223_282_528),
            |hard| {
                assert!(hard);
                reclaimed.set(true);
            },
        );
        assert!(reclaimed.get());
        assert!(matches!(res, Err(EngineError::MemoryPressure { .. })));

        // Hard pressure when idle and reclaim frees enough RAM -> admitted.
        let footprint = Cell::new(ByteBudget(1_223_282_528));
        let res_ok = admit_direct_request_with(
            &guard,
            0,
            || footprint.get(),
            |hard| {
                assert!(hard);
                footprint.set(ByteBudget(512 * 1024 * 1024));
            },
        );
        assert!(res_ok.is_ok());

        // Hard pressure with active GPU work -> immediate 503 without invoking reclaim.
        let busy_reclaimed = Cell::new(false);
        let res_busy = admit_direct_request_with(
            &guard,
            1,
            || ByteBudget(1_223_282_528),
            |_| busy_reclaimed.set(true),
        );
        assert!(!busy_reclaimed.get());
        assert!(matches!(res_busy, Err(EngineError::MemoryPressure { .. })));
    }
}
