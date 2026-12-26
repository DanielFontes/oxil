//! Pure Direct Metal 4 HTTP router for Universal Transformer models (`Muse Glimmer`, `Llama`,
//! `Qwen2/3`, `Gemma2/3`, `Mistral`) + companion `DFlash2`, multi-slot `HotSessionPool`, and
//! `B = 1..32` continuous batching.
//!
//! Serves `/health`, `/v1/models`, `POST /v1/chat/completions` (OpenAI JSON + SSE + tools),
//! `POST /v1/messages` (Anthropic Claude Code JSON + SSE + thinking + tools), and
//! `POST /v1/messages/count_tokens` with zero coupling to Qwen4 or Mistral 5 internals.

use std::convert::Infallible;
use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use oxil_engine::{
    EngineError, FinishReason, GenerationEvent, InferenceMetrics, UsageStats,
    current_disk_read_bytes, current_phys_footprint, macos_vm_pressure_level,
};
use oxil_models::{
    AudioEnrichOptions, ReasoningEffort, UnivHotPoolConfig, UnivSessionManager, UnivStreamEvent,
    UniversalGenOutcome, UniversalGenParams, UniversalModel,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::info;

use crate::anthropic::{
    collect_anthropic_json, convert_anthropic_messages_with_tools, count_tokens_handler,
    resolve_anthropic_effort, split_anthropic_tools,
};
use crate::anthropic_sse::build_anthropic_sse;
use crate::compat::{CompatJson, cors_middleware};
use crate::constraints::{resolve_anthropic_constraint, resolve_openai_constraint};
use crate::openai::{convert_messages, enrich_messages_async, reject_unsupported_visual_media};
use crate::routes::{ApiError, ModelSummary, ModelsListResponse, ServerDefaults};
use crate::schema::{
    AnthropicMessagesRequest, AssistantMessageOut, ChatChoice, ChatChunkChoice, ChatChunkResponse,
    ChatCompletionRequest, ChatCompletionResponse, ChatDelta, OpenAiFunctionCallOut,
    OpenAiToolCallDelta, OpenAiToolCallOut, OpenAiUsage, PromptTokensDetails, StopParam,
};
use crate::sse::{CancelOnDropSseStream, OxilMetricsJson, next_request_id, unix_timestamp_secs};
use crate::univ_batch::{UnivBatchEvent, UnivBatchWorker};

/// Shared runtime state for a Universal Direct Metal 4 HTTP server with multi-slot
/// `HotSessionPool` and `B = 1..32` continuous batching.
pub struct UniversalAppState {
    /// Model display ID (checkpoint directory basename).
    pub model_id: String,
    /// Architecture label (`"muse_glimmer"`, `"llama"`, `"qwen3"`, `"gemma3"`, ...).
    pub architecture: String,
    /// Maximum context window.
    pub max_context_tokens: usize,
    /// Active Metal backend label (`"direct-metal4"` or `"direct-metal3"`).
    pub decode_backend: String,
    /// Why Metal 4 fell back to Metal 3 (`"none"` when running on Metal 4).
    pub metal4_fallback_reason: String,
    /// Active zero-copy mmap alignment (`8` on tight RAM, `16` otherwise).
    pub min_nocopy_align: u32,
    /// Active KV mode (`"tq4"` or `"bf16"`).
    pub kv_mode: String,
    /// Whether companion `DFlash2` drafter is loaded.
    pub dflash_loaded: bool,
    /// Multi-slot `HotSessionPool` (`1..4` RAM slots + `Esc` rewind + `HotFork` + `parked_side`).
    pub sessions: Arc<UnivSessionManager>,
    /// Dedicated continuous-batching worker (`B = 1` DFlash2 fast path + `B = 2..32` lockstep).
    pub batch: UnivBatchWorker,
    /// Server-level sampling and reasoning defaults.
    pub defaults: ServerDefaults,
    /// Whether local filesystem / `file://` media paths are permitted.
    pub allow_local_media: bool,
}

/// Builds the Axum router serving OpenAI + Anthropic endpoints for a Universal Direct Metal 4 model.
pub fn build_universal_router(state: Arc<UniversalAppState>) -> Router {
    Router::new()
        .route("/health", get(univ_health))
        .route("/v1/models", get(univ_list_models))
        .route("/v1/models/{*id}", get(univ_get_model))
        .route("/v1/chat/completions", post(univ_chat_completions))
        .route(
            "/v1/responses",
            post(crate::responses::univ_responses_handler),
        )
        .route("/v1/messages", post(univ_anthropic_messages))
        .route("/v1/messages/count_tokens", post(count_tokens_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn(cors_middleware))
        .with_state(state)
}

/// Loads a Universal Direct Metal 4 checkpoint (+ optional `DFlash2` drafter) and serves HTTP
/// with multi-slot `HotSessionPool` and `B = 1..32` continuous batching.
#[allow(clippy::too_many_arguments)]
pub async fn serve_universal(
    model_dir: &Path,
    dflash_dir: Option<&Path>,
    host: &str,
    port: u16,
    kv_tq4: bool,
    allow_local_media: bool,
    max_batch_size: usize,
    pool_cfg: UnivHotPoolConfig,
    defaults: ServerDefaults,
) -> Result<(), Box<dyn Error>> {
    let model_dir_owned = model_dir.to_path_buf();
    let dflash_dir_owned = dflash_dir.map(Path::to_path_buf);
    let model = Arc::new(
        tokio::task::spawn_blocking(move || {
            UniversalModel::load(&model_dir_owned, dflash_dir_owned.as_deref(), kv_tq4)
        })
        .await??,
    );
    let model_id = model.config.model_id.clone();
    let architecture = model.config.family.as_str().to_owned();
    let max_context_tokens = model.config.max_position_embeddings;
    let decode_backend = model.decode_backend_tag().to_owned();
    let metal4_fallback_reason = model.metal4_fallback_reason();
    let min_nocopy_align = model.min_nocopy_align();
    let kv_mode = model.kv_mode_label().to_owned();
    let dflash_loaded = model.dflash_loaded();
    let load_secs = model.load_secs();

    let sessions = Arc::new(UnivSessionManager::new(model, pool_cfg));
    let batch = UnivBatchWorker::spawn(Arc::clone(&sessions), max_batch_size)?;
    let eff_batch = batch.stats().max_batch_size;

    info!(
        model = %model_id,
        arch = %architecture,
        backend = %decode_backend,
        kv = %kv_mode,
        dflash = dflash_loaded,
        max_batch_size = eff_batch,
        hot_slots = pool_cfg.max_slots,
        load_secs = format!("{load_secs:.2}"),
        "Universal Direct Metal 4 model loaded (zero libmlx, continuous batching enabled)"
    );

    let state = Arc::new(UniversalAppState {
        model_id,
        architecture,
        max_context_tokens,
        decode_backend,
        metal4_fallback_reason,
        min_nocopy_align,
        kv_mode,
        dflash_loaded,
        sessions,
        batch,
        defaults,
        allow_local_media,
    });
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = TcpListener::bind(addr).await?;
    info!(%addr, "oxil-server (Universal Metal 4) listening on OpenAI + Anthropic endpoints");
    axum::serve(listener, build_universal_router(state))
        .with_graceful_shutdown(crate::shutdown_signal())
        .await?;
    Ok(())
}

const fn effort_label(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Off => "off",
        ReasoningEffort::Low => "low",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "xhigh",
    }
}

#[allow(clippy::cast_precision_loss)]
fn log_univ_telemetry(
    endpoint: &str,
    arch: &str,
    effort: ReasoningEffort,
    out: &UniversalGenOutcome,
) {
    let kv_mib = out.kv_cache_bytes as f64 / 1_048_576.0;
    let phys_gb = current_phys_footprint().as_bytes() as f64 / 1_073_741_824.0;
    crate::health_diag::record_request_diag(
        (out.block_size > 1).then_some(out.mean_accept_len),
        out.prompt_tokens,
        out.cached_tokens,
    );
    info!(
        endpoint,
        arch,
        effort = effort_label(effort),
        prompt = out.prompt_tokens,
        cached = out.cached_tokens,
        comp = out.completion_tokens,
        ttft_ms = format!("{:.1}", out.ttft_ms),
        dec_ts = format!("{:.1}", out.decode_tok_s),
        al = format!("{:.2}", out.mean_accept_len),
        block = out.block_size,
        steps = out.verify_steps,
        draft_ms = format!("{:.1}", out.draft_ms),
        verify_ms = format!("{:.1}", out.verify_ms),
        kv_mib = format!("{:.1}", kv_mib),
        phys_gb = format!("{:.2}", phys_gb),
        finish = out.finish_reason,
        "universal request telemetry"
    );
}

async fn univ_health(State(state): State<Arc<UniversalAppState>>) -> Json<Value> {
    let pool = state.sessions.pool_stats();
    let batch = state.batch.stats();
    let phys = current_phys_footprint().as_bytes();
    let vm_pressure = match macos_vm_pressure_level() {
        4 => "critical",
        2 => "warn",
        _ => "ok",
    };
    let mut body = json!({
        "status": if vm_pressure == "critical" { "degraded" } else { "ok" },
        "version": env!("CARGO_PKG_VERSION"),
        "loaded_model": state.model_id,
        "architecture": state.architecture,
        "decode_backend": state.decode_backend,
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
        "memory_pressure": vm_pressure,
        "diag": crate::health_diag::snapshot(
            &state.decode_backend,
            &state.metal4_fallback_reason,
            Some(state.min_nocopy_align),
        ),
    });
    if let Some(obj) = body.as_object_mut() {
        obj.extend(crate::health_diag::gpu_queue_fields());
    }
    Json(body)
}

fn univ_model_summary(state: &UniversalAppState) -> ModelSummary {
    ModelSummary {
        id: state.model_id.clone(),
        object: "model",
        created: unix_timestamp_secs(),
        owned_by: "oxil",
        architecture: state.architecture.clone(),
        hybrid_gdn: false,
        context_length: state.max_context_tokens,
        max_model_len: state.max_context_tokens,
        context_window: state.max_context_tokens,
    }
}

async fn univ_list_models(State(state): State<Arc<UniversalAppState>>) -> Json<ModelsListResponse> {
    Json(ModelsListResponse {
        object: "list",
        data: vec![univ_model_summary(&state)],
    })
}

async fn univ_get_model(
    State(state): State<Arc<UniversalAppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<ModelSummary>, ApiError> {
    let requested = id.trim_matches('/');
    if requested.is_empty() {
        return Err(ApiError(EngineError::ModelNotFound(String::new())));
    }
    if requested == state.model_id || requested == "default" {
        return Ok(Json(univ_model_summary(&state)));
    }
    if let Some((org, name)) = requested.split_once('/')
        && !org.is_empty()
        && !name.is_empty()
        && !name.contains('/')
        && name == state.model_id
    {
        return Ok(Json(univ_model_summary(&state)));
    }
    Err(ApiError(EngineError::ModelNotFound(requested.to_owned())))
}

fn build_openai_chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: ChatDelta,
    finish_reason: Option<&'static str>,
    usage: Option<OpenAiUsage>,
    x_oxil: Option<OxilMetricsJson>,
) -> Option<Event> {
    let chunk = ChatChunkResponse {
        id: id.to_owned(),
        object: "chat.completion.chunk",
        created,
        model: model.to_owned(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta,
            finish_reason,
        }],
        usage,
        x_oxil,
    };
    serde_json::to_string(&chunk)
        .ok()
        .map(|j| Event::default().data(j))
}

fn build_oxil_metrics(out: &UniversalGenOutcome) -> OxilMetricsJson {
    OxilMetricsJson {
        ttft_ms: (out.ttft_ms * 100.0).round() / 100.0,
        decode_tok_s: (out.decode_tok_s * 100.0).round() / 100.0,
        hypic_prefix_reused_tokens: out.cached_tokens,
        hypic_stitched_tokens: 0,
        hypic_recomputed_tokens: out.prompt_tokens.saturating_sub(out.cached_tokens),
        ssd_hydrated_chunks: 0,
        mtp_enabled: false,
        mtp_acceptance_rate: 0.0,
        hot_session_hit: out.cached_tokens > 0,
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) async fn univ_chat_completions(
    State(state): State<Arc<UniversalAppState>>,
    CompatJson(mut req): CompatJson<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError(EngineError::InvalidRequest(
            "`messages` must contain at least one message".into(),
        )));
    }
    let messages = convert_messages(&req.messages)?;
    reject_unsupported_visual_media(&messages, &state.model_id, &state.architecture)?;
    let messages = enrich_messages_async(
        messages,
        AudioEnrichOptions::text_only(state.allow_local_media),
    )
    .await?;
    let (tools, _constraint) = resolve_openai_constraint(
        std::mem::take(&mut req.tools),
        req.tool_choice.as_ref(),
        req.parallel_tool_calls,
        req.response_format.as_ref(),
    )
    .map_err(ApiError)?;

    let (req_thinking, req_effort) = req.resolve_reasoning_controls();
    let req_presence_penalty = req.resolve_presence_penalty();
    let effort = state.defaults.resolve_effort(req_thinking, req_effort);
    let enable_thinking = req_thinking.unwrap_or(effort != ReasoningEffort::Off);
    let max_tokens = req.effective_max_tokens();
    let stop = match req.stop {
        Some(StopParam::Single(s)) => vec![s],
        Some(StopParam::List(v)) => v,
        None => Vec::new(),
    };
    let model_name = if req.model.is_empty() {
        state.model_id.clone()
    } else {
        req.model.clone()
    };
    let completion_id = format!("chatcmpl-oxil-{}", next_request_id().0);
    let created = unix_timestamp_secs();

    let (default_t, default_p, default_k, default_min_p) = state
        .sessions
        .config()
        .resolve_mode_defaults(enable_thinking);
    let resolved_temp = req
        .temperature
        .or(state.defaults.temperature)
        .unwrap_or(default_t);
    let resolved_min_p = if resolved_temp > 0.0 {
        req.min_p
            .filter(|v| v.is_finite())
            .unwrap_or(default_min_p)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    let presence_penalty = req_presence_penalty
        .filter(|v| v.is_finite())
        .or_else(|| state.defaults.presence_penalty.filter(|v| v.is_finite()))
        .unwrap_or(0.0);
    let params = UniversalGenParams {
        max_tokens,
        temperature: resolved_temp,
        top_p: req.top_p.or(state.defaults.top_p).unwrap_or(default_p),
        top_k: req.top_k.or(state.defaults.top_k).unwrap_or(default_k),
        min_p: resolved_min_p,
        presence_penalty,
        seed: req.seed,
        reasoning_effort: effort,
        enable_thinking,
        stop,
    };

    // Lock-free prompt tokenization off the GPU worker thread.
    let sessions_tok = Arc::clone(&state.sessions);
    let (ids, prefilled_user) = tokio::task::spawn_blocking(move || {
        let tools_opt = (!tools.is_empty()).then_some(tools.as_slice());
        sessions_tok.encode_chat(&messages, tools_opt, effort, enable_thinking)
    })
    .await
    .map_err(|e| ApiError(EngineError::InvalidRequest(e.to_string())))?;

    if ids.len() >= state.max_context_tokens {
        return Err(ApiError(EngineError::ContextOverflow {
            requested: ids.len(),
            limit: state.max_context_tokens,
        }));
    }
    let mut params = params;
    let max_gen = state.max_context_tokens.saturating_sub(ids.len());
    if params.max_tokens > max_gen {
        params.max_tokens = max_gen;
    }

    let cancel = CancellationToken::new();
    let mut batch_rx = state
        .batch
        .submit(ids, prefilled_user, params, cancel.clone());

    if req.stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let arch_clone = state.architecture.clone();
        tokio::spawn(async move {
            if let Some(ev) = build_openai_chunk(
                &completion_id,
                created,
                &model_name,
                ChatDelta {
                    role: Some("assistant"),
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                None,
                None,
                None,
            ) {
                let _ = sse_tx.send(Ok(ev));
            }
            while let Some(item) = batch_rx.recv().await {
                match item {
                    UnivBatchEvent::Delta(ev) => {
                        let delta = match ev {
                            UnivStreamEvent::Content(s) => ChatDelta {
                                role: None,
                                content: Some(s),
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            UnivStreamEvent::Reasoning(r) => ChatDelta {
                                role: None,
                                content: None,
                                reasoning_content: Some(r),
                                tool_calls: None,
                            },
                        };
                        if let Some(chunk) = build_openai_chunk(
                            &completion_id,
                            created,
                            &model_name,
                            delta,
                            None,
                            None,
                            None,
                        ) && sse_tx.send(Ok(chunk)).is_err()
                        {
                            break;
                        }
                    }
                    UnivBatchEvent::Done(out) => {
                        log_univ_telemetry("openai_sse", &arch_clone, effort, &out);
                        if !out.parsed.tool_calls.is_empty() {
                            let deltas: Vec<OpenAiToolCallDelta> = out
                                .parsed
                                .tool_calls
                                .iter()
                                .enumerate()
                                .map(|(idx, tc)| OpenAiToolCallDelta {
                                    index: idx,
                                    id: format!("call_oxil_{}_{idx}", next_request_id().0),
                                    kind: "function",
                                    function: OpenAiFunctionCallOut {
                                        name: tc.name.clone(),
                                        arguments: tc.arguments_json.clone(),
                                    },
                                })
                                .collect();
                            if let Some(tc_ev) = build_openai_chunk(
                                &completion_id,
                                created,
                                &model_name,
                                ChatDelta {
                                    role: None,
                                    content: None,
                                    reasoning_content: None,
                                    tool_calls: Some(deltas),
                                },
                                None,
                                None,
                                None,
                            ) {
                                let _ = sse_tx.send(Ok(tc_ev));
                            }
                        }
                        if let Some(fin) = build_openai_chunk(
                            &completion_id,
                            created,
                            &model_name,
                            ChatDelta {
                                role: None,
                                content: None,
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            Some(out.finish_reason),
                            Some(OpenAiUsage {
                                prompt_tokens: out.prompt_tokens,
                                completion_tokens: out.completion_tokens,
                                total_tokens: out.prompt_tokens + out.completion_tokens,
                                prompt_tokens_details: PromptTokensDetails {
                                    cached_tokens: out.cached_tokens,
                                },
                            }),
                            Some(build_oxil_metrics(&out)),
                        ) {
                            let _ = sse_tx.send(Ok(fin));
                        }
                        break;
                    }
                    UnivBatchEvent::Error(e) => {
                        eprintln!("[oxil-server] universal openai_sse error: {e}");
                        let err_json = serde_json::json!({
                            "error": {
                                "message": e.to_string(),
                                "type": "server_error",
                                "code": "internal_error"
                            }
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(err_json.to_string())));
                        break;
                    }
                }
            }
            let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
        });
        let stream = CancelOnDropSseStream::new(sse_rx, cancel);
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let mut outcome: Option<UniversalGenOutcome> = None;
    while let Some(item) = batch_rx.recv().await {
        match item {
            UnivBatchEvent::Delta(_) => {}
            UnivBatchEvent::Done(out) => {
                outcome = Some(out);
                break;
            }
            UnivBatchEvent::Error(e) => {
                return Err(ApiError(EngineError::InvalidRequest(e.to_string())));
            }
        }
    }
    let out = outcome.ok_or_else(|| {
        ApiError(EngineError::InvalidRequest(
            "Universal worker closed before completion".into(),
        ))
    })?;
    log_univ_telemetry("openai_json", &state.architecture, effort, &out);

    let tool_calls: Vec<OpenAiToolCallOut> = out
        .parsed
        .tool_calls
        .iter()
        .enumerate()
        .map(|(i, tc)| OpenAiToolCallOut {
            id: format!("call_oxil_{}_{i}", next_request_id().0),
            kind: "function",
            function: OpenAiFunctionCallOut {
                name: tc.name.clone(),
                arguments: tc.arguments_json.clone(),
            },
        })
        .collect();
    let resp = ChatCompletionResponse {
        id: completion_id,
        object: "chat.completion",
        created,
        model: model_name,
        choices: vec![ChatChoice {
            index: 0,
            message: AssistantMessageOut {
                role: "assistant",
                content: (!out.parsed.content.is_empty()).then_some(out.parsed.content.clone()),
                reasoning_content: (!out.parsed.reasoning.is_empty())
                    .then_some(out.parsed.reasoning.clone()),
                tool_calls,
            },
            finish_reason: out.finish_reason,
        }],
        usage: OpenAiUsage {
            prompt_tokens: out.prompt_tokens,
            completion_tokens: out.completion_tokens,
            total_tokens: out.prompt_tokens + out.completion_tokens,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: out.cached_tokens,
            },
        },
        x_oxil: build_oxil_metrics(&out),
    };
    Ok(Json(resp).into_response())
}

async fn univ_anthropic_messages(
    State(state): State<Arc<UniversalAppState>>,
    CompatJson(mut req): CompatJson<AnthropicMessagesRequest>,
) -> Result<Response, ApiError> {
    let (all_tools, _constraint) = resolve_anthropic_constraint(
        std::mem::take(&mut req.tools),
        req.tool_choice.as_ref(),
        req.output_config.as_ref().and_then(|c| c.format.as_ref()),
    )
    .map_err(ApiError)?;
    let tool_split = split_anthropic_tools(all_tools, req.tool_choice.as_ref());
    let messages = convert_anthropic_messages_with_tools(
        req.system.as_ref(),
        &req.messages,
        &tool_split.deferred_schemas,
    )?;
    reject_unsupported_visual_media(&messages, &state.model_id, &state.architecture)?;
    let messages = enrich_messages_async(
        messages,
        AudioEnrichOptions::text_only(state.allow_local_media),
    )
    .await?;
    let tools = tool_split.prompt_tools;
    let effort = resolve_anthropic_effort(
        req.thinking.as_ref(),
        req.output_config.as_ref(),
        state.defaults.reasoning_effort,
    );
    let enable_thinking = effort != ReasoningEffort::Off;
    let model_name = if req.model.is_empty() {
        state.model_id.clone()
    } else {
        req.model.clone()
    };
    let msg_id = format!("msg_oxil_{}", next_request_id().0);
    let (default_t, default_p, default_k, default_min_p) = state
        .sessions
        .config()
        .resolve_mode_defaults(enable_thinking);
    let resolved_temp = req
        .temperature
        .or(state.defaults.temperature)
        .unwrap_or(default_t);
    let presence_penalty = state
        .defaults
        .presence_penalty
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    let params = UniversalGenParams {
        max_tokens: req.max_tokens.max(1),
        temperature: resolved_temp,
        top_p: req.top_p.or(state.defaults.top_p).unwrap_or(default_p),
        top_k: req.top_k.or(state.defaults.top_k).unwrap_or(default_k),
        min_p: if resolved_temp > 0.0 {
            default_min_p.clamp(0.0, 1.0)
        } else {
            0.0
        },
        presence_penalty,
        seed: None,
        reasoning_effort: effort,
        enable_thinking,
        stop: req.stop_sequences,
    };

    let sessions_tok = Arc::clone(&state.sessions);
    let (ids, prefilled_user) = tokio::task::spawn_blocking(move || {
        let tools_opt = (!tools.is_empty()).then_some(tools.as_slice());
        sessions_tok.encode_chat(&messages, tools_opt, effort, enable_thinking)
    })
    .await
    .map_err(|e| ApiError(EngineError::InvalidRequest(e.to_string())))?;

    if ids.len() >= state.max_context_tokens {
        return Err(ApiError(EngineError::ContextOverflow {
            requested: ids.len(),
            limit: state.max_context_tokens,
        }));
    }
    let mut params = params;
    let max_gen = state.max_context_tokens.saturating_sub(ids.len());
    if params.max_tokens > max_gen {
        params.max_tokens = max_gen;
    }

    let (ev_tx, ev_rx) = mpsc::unbounded_channel::<GenerationEvent>();
    let cancel = CancellationToken::new();
    let mut batch_rx = state
        .batch
        .submit(ids, prefilled_user, params, cancel.clone());
    let arch_clone = state.architecture.clone();

    tokio::spawn(async move {
        while let Some(item) = batch_rx.recv().await {
            match item {
                UnivBatchEvent::Delta(UnivStreamEvent::Content(s)) => {
                    if ev_tx
                        .send(GenerationEvent::Delta {
                            content: s,
                            reasoning: String::new(),
                        })
                        .is_err()
                    {
                        break;
                    }
                }
                UnivBatchEvent::Delta(UnivStreamEvent::Reasoning(r)) => {
                    if ev_tx
                        .send(GenerationEvent::Delta {
                            content: String::new(),
                            reasoning: r,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
                UnivBatchEvent::Done(out) => {
                    log_univ_telemetry("anthropic", &arch_clone, effort, &out);
                    for tc in out.parsed.tool_calls {
                        let _ = ev_tx.send(GenerationEvent::ToolCall(tc));
                    }
                    let reason = match out.finish_reason {
                        "tool_calls" => FinishReason::ToolCalls,
                        "length" => FinishReason::Length,
                        _ => FinishReason::Stop,
                    };
                    let _ = ev_tx.send(GenerationEvent::Finished {
                        finish_reason: reason,
                        usage: UsageStats {
                            prompt_tokens: out.prompt_tokens,
                            cached_tokens: out.cached_tokens,
                            completion_tokens: out.completion_tokens,
                        },
                        metrics: InferenceMetrics {
                            ttft_ms: out.ttft_ms,
                            decode_tok_s: out.decode_tok_s,
                            hypic_prefix_reused_tokens: out.cached_tokens,
                            hypic_recomputed_tokens: out
                                .prompt_tokens
                                .saturating_sub(out.cached_tokens),
                            hot_session_hit: out.cached_tokens > 0,
                            ..InferenceMetrics::default()
                        },
                    });
                    break;
                }
                UnivBatchEvent::Error(e) => {
                    let _ = ev_tx.send(GenerationEvent::Error(EngineError::InvalidRequest(
                        e.to_string(),
                    )));
                    break;
                }
            }
        }
    });

    if req.stream {
        Ok(build_anthropic_sse(ev_rx, cancel, msg_id, model_name))
    } else {
        collect_anthropic_json(ev_rx, msg_id, model_name).await
    }
}
