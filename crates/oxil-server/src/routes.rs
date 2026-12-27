//! HTTP route handlers and deterministic `OpenAI`/Anthropic error responses.

use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use oxil_backend::ByteBudget;
use oxil_engine::{
    EngineError, InferenceEngine, MemoryGuard, MemoryPressureLevel, current_disk_read_bytes,
    current_phys_footprint,
};
use oxil_models::{
    KvQuantMode, ModelArchitecture, ModelConfig, ReasoningEffort, ResolvedVisionMode,
    discover_model_dirs,
};
use serde::Serialize;

use crate::anthropic::{count_tokens_handler, messages_handler};
use crate::compat::cors_middleware;
use crate::health_diag::{self, PerfDiagJson};
use crate::openai::chat_completions_handler;
use crate::sse::unix_timestamp_secs;

/// Default sampling and reasoning presets applied when a client omits optional fields.
///
/// When left unset (`None`), `oxil-server` applies the official provider presets:
/// - `reasoning_effort = High` (matching `Qwen4` `encoding_qwen4.py` and `Mistral 5` defaults)
/// - `Qwen4` Thinking (`effort != Off`): `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`
/// - `Qwen4` Non-Thinking (`effort == Off`, `temp > 0`): `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`
///   (official `Qwen4` setting preventing repetition loops in direct/agentic mode), while still
///   honoring explicit client `temperature: 0.0` (greedy) and explicit `presence_penalty: 0.0`.
#[derive(Debug, Clone, Default)]
pub struct ServerDefaults {
    /// Optional default sampling temperature override.
    pub temperature: Option<f32>,
    /// Optional default nucleus `top_p` override.
    pub top_p: Option<f32>,
    /// Optional default `top_k` override.
    pub top_k: Option<usize>,
    /// Optional default `presence_penalty` override (`0.0` thinking / `1.5` non-thinking when unset).
    pub presence_penalty: Option<f32>,
    /// Optional default reasoning effort when client sends neither `enable_thinking` nor `reasoning_effort` (`High` when unset).
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl ServerDefaults {
    /// Resolves effective reasoning effort from request parameters and server defaults.
    #[must_use]
    pub fn resolve_effort(
        &self,
        enable_thinking: Option<bool>,
        req_effort: Option<ReasoningEffort>,
    ) -> ReasoningEffort {
        match (enable_thinking, req_effort) {
            (None, None) => self.reasoning_effort.unwrap_or(ReasoningEffort::High),
            (Some(true), None) => self
                .reasoning_effort
                .filter(|&e| e != ReasoningEffort::Off)
                .unwrap_or(ReasoningEffort::High),
            _ => ReasoningEffort::resolve(enable_thinking, req_effort),
        }
    }

    /// Resolves `SamplingParams` using client overrides -> server defaults -> `Qwen4` official presets.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_sampling(
        &self,
        effort: ReasoningEffort,
        temperature: Option<f32>,
        top_p: Option<f32>,
        top_k: Option<usize>,
        seed: Option<u64>,
        presence_penalty: Option<f32>,
        stop_sequences: Vec<String>,
    ) -> oxil_engine::SamplingParams {
        let thinking = effort != ReasoningEffort::Off;
        let qwen_temp = if thinking { 1.0 } else { 0.7 };
        let qwen_top_p = if thinking { 0.95 } else { 0.8 };
        let resolved_temp = temperature.or(self.temperature).unwrap_or(qwen_temp);
        let qwen_penalty = if !thinking && resolved_temp > 0.0 {
            1.5
        } else {
            0.0
        };
        let penalty = presence_penalty
            .filter(|v| v.is_finite())
            .or_else(|| self.presence_penalty.filter(|v| v.is_finite()))
            .unwrap_or(qwen_penalty);
        oxil_engine::SamplingParams {
            temperature: resolved_temp,
            top_p: top_p.or(self.top_p).unwrap_or(qwen_top_p),
            top_k: top_k.or(self.top_k).unwrap_or(20),
            seed,
            presence_penalty: penalty,
            stop_sequences,
        }
    }
}

/// Shared immutable server state passed to Axum handlers.
pub struct AppState {
    /// Directory scanned for local MLX checkpoints (or the loaded model directory).
    pub model_dir: PathBuf,
    /// Process memory guard evaluating Jetsam footprint.
    pub memory_guard: MemoryGuard,
    /// MLX runtime version string captured at startup.
    pub mlx_version: String,
    /// Optional live single-thread Metal inference engine (`None` in discovery-only mode).
    pub engine: Option<InferenceEngine>,
    /// Default sampling & reasoning settings applied when requests omit fields.
    pub defaults: ServerDefaults,
    /// Whether local filesystem / `file://` media paths are permitted for image/video/audio inputs.
    pub allow_local_media: bool,
}

/// JSON payload returned by `GET /health`.
#[derive(Debug, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct HealthResponse {
    /// Fixed status label (`"ok"` or `"degraded"`).
    pub status: &'static str,
    /// Version of `oxil-server`.
    pub version: &'static str,
    /// Underlying `libmlx` version string.
    pub mlx_version: String,
    /// Active loaded model identifier when serving inference.
    pub loaded_model: Option<String>,
    /// Storage/quantization format of the active model (`"mlx"`, `"gguf"`, `"fitq"`, `"native"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_format: Option<&'static str>,
    /// Whether native `Lightning MTP` speculative decode is active.
    pub mtp_loaded: bool,
    /// Whether `DFlash2` (`L = 8`) block-diffusion speculative decode is active.
    pub dflash_loaded: bool,
    /// Whether native `Qwen4VisionTower` (photos + videos) capability is enabled (eager or lazy).
    pub vision_loaded: bool,
    /// Resolved `Qwen4VisionTower` residency policy (`"eager"`, `"lazy"`, `"off"`, or omitted for text-only checkpoints).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision_mode: Option<&'static str>,
    /// Whether `Qwen4VisionTower` BF16 weights (`~893 MB`) are currently resident in GPU RAM.
    pub vision_resident: bool,
    /// Active live KV quantization mode (`"tq4"` or `"bf16"`).
    pub kv_mode: Option<&'static str>,
    /// Active PLE n-gram table backing (`"ram"` or `"mmap"`).
    pub ple_offload: Option<&'static str>,
    /// Active decode execution backend (`"direct-metal4-nax"`, `"direct-metal3"`, or `"libmlx"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_backend: Option<String>,
    /// Whether Apple10+ Metal 4 Neural Accelerators (NAX) are active on this engine.
    pub nax_active: bool,
    /// Maximum continuous-batching stream concurrency (`1..=DIRECT_BATCH_MAX_STREAMS`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_batch_size: Option<usize>,
    /// Requests currently prefilling or actively decoding.
    pub active_requests: usize,
    /// Admitted requests currently queued waiting for an available batch slot.
    pub queued_requests: usize,
    /// Maximum native context window of the active loaded model.
    pub max_context_tokens: Option<usize>,
    /// Current Darwin `phys_footprint` in bytes.
    pub phys_footprint_bytes: u64,
    /// Active Metal GPU memory in bytes.
    pub gpu_active_bytes: u64,
    /// Cumulative process disk read bytes (`ri_diskio_bytesread`, detects silent `mmap` thrashing).
    pub disk_read_bytes: u64,
    /// Current memory pressure state.
    pub memory_pressure: &'static str,
    /// Additive performance flight recorder (`cb_overhead_ms`, thermal/LPM, working-set cap, env overrides).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diag: Option<PerfDiagJson>,
    /// Duration in whole seconds of the most recent Metal 4 GPU completion wait.
    pub gpu_wait_last_secs: u64,
    /// Longest Metal 4 GPU completion wait observed since process start, in whole seconds.
    pub gpu_wait_max_secs: u64,
    /// Configured Metal 4 wait cap in seconds (`OXIL_M4_WAIT_TIMEOUT_SECS`; `0` before the first wait).
    pub gpu_wait_timeout_secs: u64,
    /// Whether a Metal 4 GPU wait is currently blocked past the 30 s warning threshold.
    pub gpu_wait_stalled: bool,
    /// Seconds the active stall has lasted (`0` while `gpu_wait_stalled` is `false`).
    pub gpu_stall_secs: u64,
    /// Metal 4 GPU waits that crossed the 30 s warning threshold since process start.
    pub gpu_stalls_total: u64,
    /// Stalls that eventually signalled within the configured wait cap.
    pub gpu_stalls_survived: u64,
    /// Metal 4 GPU waits that hit the configured cap and errored.
    pub gpu_wait_timeouts: u64,
    /// Successful re-initialisations of a poisoned Metal 4 stream.
    pub gpu_recoveries: u64,
    /// Metal 4 command buffers committed to the queue whose completion is not yet observed.
    pub gpu_inflight_commits: u64,
}

/// Single entry inside `GET /v1/models` and `GET /v1/models/{id}`.
#[derive(Debug, Serialize)]
pub struct ModelSummary {
    /// Model identifier.
    pub id: String,
    /// `OpenAI` object tag (`"model"`).
    pub object: &'static str,
    /// UNIX epoch timestamp (`OpenAI` `Model.created` compatibility).
    pub created: u64,
    /// Owner label (`"oxil"`, `OpenAI` `Model.owned_by` compatibility).
    pub owned_by: &'static str,
    /// Detected architecture name.
    pub architecture: String,
    /// Whether the model uses hybrid `GatedDeltaNet` + Full Attention layers.
    pub hybrid_gdn: bool,
    /// Maximum supported context window in tokens (Ollama / LM Studio / LocalAI convention).
    pub context_length: usize,
    /// Maximum supported context window in tokens (vLLM / LiteLLM convention).
    pub max_model_len: usize,
    /// Maximum supported context window in tokens (generic gateway / IDE convention).
    pub context_window: usize,
}

/// `OpenAI`-compatible list response for `GET /v1/models`.
#[derive(Debug, Serialize)]
pub struct ModelsListResponse {
    /// `OpenAI` object tag (`"list"`).
    pub object: &'static str,
    /// Discovered local models.
    pub data: Vec<ModelSummary>,
}

/// Maps typed [`EngineError`] values onto standard HTTP status codes and headers.
pub struct ApiError(pub EngineError);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, error_type, error_code, retry_after) = match &self.0 {
            EngineError::ContextOverflow { .. } => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "context_length_exceeded",
                None,
            ),
            EngineError::InvalidRequest(_) => (
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                None,
            ),
            EngineError::ModelNotFound(_) => (
                StatusCode::NOT_FOUND,
                "not_found_error",
                "model_not_found",
                None,
            ),
            EngineError::Cancelled(_) => {
                (StatusCode::CONFLICT, "request_cancelled", "cancelled", None)
            }
            EngineError::MemoryPressure {
                retry_after_secs, ..
            } => (
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                "overloaded",
                Some(*retry_after_secs),
            ),
            EngineError::Kv(_) | EngineError::Model(_) | EngineError::Backend(_) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "internal_error",
                None,
            ),
        };

        let body = serde_json::json!({
            "type": "error",
            "error": {
                "type": error_type,
                "message": self.0.to_string(),
                "param": serde_json::Value::Null,
                "code": error_code,
            }
        });
        let mut resp = (status, Json(body)).into_response();
        if let Some(secs) = retry_after
            && let Ok(val) = HeaderValue::from_str(&secs.to_string())
        {
            resp.headers_mut().insert(header::RETRY_AFTER, val);
        }
        resp
    }
}

/// Builds the Axum HTTP router for `oxil-server` (64 MiB JSON cap for base64 images/videos + CORS).
pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/models/{*id}", get(get_model_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route(
            "/v1/responses",
            post(crate::responses::qwen4_responses_handler),
        )
        .route("/v1/messages", post(messages_handler))
        .route("/v1/messages/count_tokens", post(count_tokens_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn(cors_middleware))
        .with_state(state)
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let phys = current_phys_footprint();
    let gpu = state
        .engine
        .as_ref()
        .map_or(ByteBudget(0), InferenceEngine::gpu_active_bytes);
    let gpu_queue = oxil_metal::gpu_queue_stats();
    let pressure = state.memory_guard.evaluate(gpu, phys);
    let pressure_label = match pressure {
        MemoryPressureLevel::Ok => "ok",
        MemoryPressureLevel::Soft => "soft",
        MemoryPressureLevel::Hard => "hard",
    };
    let (
        loaded_model,
        mtp_loaded,
        dflash_loaded,
        vision_loaded,
        vision_mode,
        vision_resident,
        kv_mode,
        ple_offload,
        decode_backend,
        max_batch_size,
        active_requests,
        queued_requests,
        max_context_tokens,
    ) = match state.engine.as_ref() {
        Some(eng) => {
            let info = eng.model_info();
            let kv = match info.kv_mode {
                KvQuantMode::TurboQuant4 => "tq4",
                KvQuantMode::Bf16 => "bf16",
            };
            let ple = info.ple_backing.as_label();
            (
                Some(info.model_id.clone()),
                info.mtp_loaded,
                info.dflash_loaded,
                info.vision_loaded,
                info.vision_mode.map(ResolvedVisionMode::as_label),
                eng.vision_resident(),
                Some(kv),
                Some(ple),
                Some(info.decode_backend.clone()),
                Some(info.max_batch_size),
                eng.active_requests(),
                eng.queued_requests(),
                Some(info.max_context_tokens),
            )
        }
        None => (
            None, false, false, false, None, false, None, None, None, None, 0, 0, None,
        ),
    };

    let diag = Some(health_diag::snapshot(
        qwen4_prefill_backend_label(decode_backend.as_deref()),
        qwen4_m4_fallback_reason(decode_backend.as_deref()),
        None,
    ));

    let nax_active = decode_backend.as_deref().is_some_and(|b| b.contains("nax"));
    Json(HealthResponse {
        status: if pressure == MemoryPressureLevel::Hard {
            "degraded"
        } else {
            "ok"
        },
        version: env!("CARGO_PKG_VERSION"),
        mlx_version: state.mlx_version.clone(),
        model_format: loaded_model.as_ref().map(|_| "mlx"),
        loaded_model,
        mtp_loaded,
        dflash_loaded,
        vision_loaded,
        vision_mode,
        vision_resident,
        kv_mode,
        ple_offload,
        decode_backend,
        nax_active,
        max_batch_size,
        active_requests,
        queued_requests,
        max_context_tokens,
        phys_footprint_bytes: phys.as_bytes(),
        gpu_active_bytes: gpu.as_bytes(),
        disk_read_bytes: current_disk_read_bytes(),
        memory_pressure: pressure_label,
        diag,
        gpu_wait_last_secs: gpu_queue.last_wait_secs,
        gpu_wait_max_secs: gpu_queue.max_wait_secs,
        gpu_wait_timeout_secs: gpu_queue.timeout_cap_secs,
        gpu_wait_stalled: gpu_queue.stall_active,
        gpu_stall_secs: gpu_queue.stall_secs,
        gpu_stalls_total: gpu_queue.stalls_total,
        gpu_stalls_survived: gpu_queue.stalls_survived,
        gpu_wait_timeouts: gpu_queue.wait_timeouts,
        gpu_recoveries: gpu_queue.recoveries,
        gpu_inflight_commits: gpu_queue.inflight_commits,
    })
}

fn qwen4_prefill_backend_label(decode_backend: Option<&str>) -> &'static str {
    match std::env::var("OXIL_QWEN4_PREFILL_BACKEND").ok().as_deref() {
        Some("direct" | "DIRECT" | "metal" | "METAL" | "1") => {
            if decode_backend.is_some_and(|b| b.contains("metal4")) {
                "direct-metal4"
            } else {
                "direct-metal3"
            }
        }
        Some("mlx" | "MLX" | "0" | "off" | "OFF") => "libmlx",
        _ => {
            let ws = oxil_backend::oxil_metal::probe_caps().recommended_working_set_bytes;
            if ws > 0 && ws < (20u64 << 30) {
                "direct-metal-auto"
            } else {
                "libmlx"
            }
        }
    }
}

fn qwen4_m4_fallback_reason(decode_backend: Option<&str>) -> &'static str {
    if decode_backend.is_some_and(|b| b.contains("metal4")) {
        "none"
    } else if oxil_backend::oxil_metal::perf_diag_snapshot().residency_capped {
        "working_set_cap"
    } else if !oxil_backend::oxil_metal::probe_caps().has_metal4_queue {
        "no_metal4_queue"
    } else {
        "metal3_active"
    }
}

fn collect_model_summaries(state: &AppState) -> Vec<ModelSummary> {
    let created = unix_timestamp_secs();
    if let Some(eng) = state.engine.as_ref() {
        let info = eng.model_info();
        return vec![ModelSummary {
            id: info.model_id.clone(),
            object: "model",
            created,
            owned_by: "oxil",
            architecture: info.architecture.clone(),
            hybrid_gdn: true,
            context_length: info.max_context_tokens,
            max_model_len: info.max_context_tokens,
            context_window: info.max_context_tokens,
        }];
    }

    let dirs = discover_model_dirs(&state.model_dir);
    dirs.into_iter()
        .filter_map(|dir| ModelConfig::from_dir(&dir).ok())
        .map(|cfg| {
            let hybrid_gdn = cfg.is_hybrid_gdn();
            let (architecture, context_length) = match cfg.architecture {
                ModelArchitecture::Qwen4Moe(q) => {
                    ("qwen4_moe".to_owned(), q.max_position_embeddings)
                }
                ModelArchitecture::Unsupported { model_type } => (model_type, 0),
            };
            ModelSummary {
                id: cfg.model_id,
                object: "model",
                created,
                owned_by: "oxil",
                architecture,
                hybrid_gdn,
                context_length,
                max_model_len: context_length,
                context_window: context_length,
            }
        })
        .collect()
}

async fn list_models_handler(State(state): State<Arc<AppState>>) -> Json<ModelsListResponse> {
    Json(ModelsListResponse {
        object: "list",
        data: collect_model_summaries(&state),
    })
}

async fn get_model_handler(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<ModelSummary>, ApiError> {
    let requested = id.trim_matches('/');
    if requested.is_empty() {
        return Err(ApiError(EngineError::ModelNotFound(String::new())));
    }
    let mut models = collect_model_summaries(&state);
    if let Some(exact) = models.iter().position(|m| m.id == requested) {
        return Ok(Json(models.swap_remove(exact)));
    }
    if let Some((org, name)) = requested.split_once('/')
        && !org.is_empty()
        && !name.is_empty()
        && !name.contains('/')
        && let Some(found) = models.into_iter().find(|m| m.id == name)
    {
        return Ok(Json(found));
    }
    Err(ApiError(EngineError::ModelNotFound(requested.to_owned())))
}

#[cfg(test)]
mod tests {
    use super::HealthResponse;

    #[test]
    fn health_response_serializes_ple_offload_variants() -> Result<(), serde_json::Error> {
        for expected in [Some("mmap"), Some("ram"), None] {
            let resp = HealthResponse {
                status: "ok",
                version: "0.1.1",
                mlx_version: "0.31.1".to_owned(),
                loaded_model: expected.map(|_| "Swift-Qwen4".to_owned()),
                model_format: expected.map(|_| "mlx"),
                mtp_loaded: false,
                dflash_loaded: true,
                vision_loaded: true,
                vision_mode: expected.map(|_| "lazy"),
                vision_resident: false,
                kv_mode: expected.map(|_| "tq4"),
                ple_offload: expected,
                decode_backend: expected.map(|_| "direct-metal3".to_owned()),
                nax_active: false,
                max_batch_size: expected.map(|_| 16),
                active_requests: 0,
                queued_requests: 0,
                max_context_tokens: expected.map(|_| 262_144),
                phys_footprint_bytes: 0,
                gpu_active_bytes: 0,
                disk_read_bytes: 0,
                memory_pressure: "normal",
                diag: None,
                gpu_wait_last_secs: 0,
                gpu_wait_max_secs: 0,
                gpu_wait_timeout_secs: 0,
                gpu_wait_stalled: false,
                gpu_stall_secs: 0,
                gpu_stalls_total: 0,
                gpu_stalls_survived: 0,
                gpu_wait_timeouts: 0,
                gpu_recoveries: 0,
                gpu_inflight_commits: 0,
            };
            let v = serde_json::to_value(&resp)?;
            assert_eq!(
                v.get("gpu_wait_stalled")
                    .and_then(serde_json::Value::as_bool),
                Some(false)
            );
            assert_eq!(
                v.get("gpu_inflight_commits")
                    .and_then(serde_json::Value::as_u64),
                Some(0)
            );
            assert_eq!(v.get("ple_offload").and_then(|x| x.as_str()), expected);
            assert_eq!(
                v.get("vision_mode").and_then(|x| x.as_str()),
                expected.map(|_| "lazy")
            );
            assert_eq!(
                v.get("vision_resident")
                    .and_then(serde_json::Value::as_bool),
                Some(false)
            );
        }
        Ok(())
    }
}
