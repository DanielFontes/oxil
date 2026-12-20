//! Pure Direct Metal 4 HTTP router for Universal Transformer models (`Muse Glimmer`, `Llama`,
//! `Qwen2/3`, `Gemma2/3`, `Mistral`) + companion `DFlash2`.
//!
//! Serves `/health`, `/v1/models`, `POST /v1/chat/completions` (OpenAI JSON + SSE + tools),
//! `POST /v1/messages` (Anthropic Claude Code JSON + SSE + thinking + tools), and
//! `POST /v1/messages/count_tokens` with zero coupling to Qwen4 or Mistral 5 internals.

use std::convert::Infallible;
use std::error::Error;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Mutex};

use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::middleware;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use oxil_engine::{
    EngineError, FinishReason, GenerationEvent, InferenceMetrics, UsageStats,
    current_phys_footprint,
};
use oxil_models::{
    AudioEnrichOptions, ReasoningEffort, UnivStreamEvent, UniversalGenOutcome, UniversalGenParams,
    UniversalModel,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::info;

use crate::anthropic::{
    collect_anthropic_json, convert_anthropic_messages, count_tokens_handler,
    resolve_anthropic_effort,
};
use crate::anthropic_sse::build_anthropic_sse;
use crate::compat::{CompatJson, cors_middleware};
use crate::constraints::{resolve_anthropic_constraint, resolve_openai_constraint};
use crate::openai::{convert_messages, enrich_messages_async};
use crate::routes::{ApiError, ModelSummary, ModelsListResponse, ServerDefaults};
use crate::schema::{
    AnthropicMessagesRequest, AssistantMessageOut, ChatChoice, ChatChunkChoice, ChatChunkResponse,
    ChatCompletionRequest, ChatCompletionResponse, ChatDelta, OpenAiFunctionCallOut,
    OpenAiToolCallDelta, OpenAiToolCallOut, OpenAiUsage, PromptTokensDetails, StopParam,
};
use crate::sse::{CancelOnDropSseStream, OxilMetricsJson, next_request_id, unix_timestamp_secs};

/// Shared runtime state for a Universal Direct Metal 4 HTTP server.
pub struct UniversalAppState {
    /// Model display ID (checkpoint directory basename).
    pub model_id: String,
    /// Architecture label (`"muse_glimmer"`, `"llama"`, `"qwen3"`, `"gemma3"`, ...).
    pub architecture: String,
    /// Maximum context window.
    pub max_context_tokens: usize,
    /// Active Metal backend label (`"direct-metal4"` or `"direct-metal3"`).
    pub decode_backend: String,
    /// Active KV mode (`"tq4"` or `"bf16"`).
    pub kv_mode: String,
    /// Whether companion `DFlash2` drafter is loaded.
    pub dflash_loaded: bool,
    /// Protected GPU model instance (serialized per-request on a dedicated blocking pool).
    pub model: Arc<Mutex<UniversalModel>>,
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
        .route("/v1/models/{id}", get(univ_get_model))
        .route("/v1/chat/completions", post(univ_chat_completions))
        .route("/v1/messages", post(univ_anthropic_messages))
        .route("/v1/messages/count_tokens", post(count_tokens_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn(cors_middleware))
        .with_state(state)
}

/// Loads a Universal Direct Metal 4 checkpoint (+ optional `DFlash2` drafter) and serves HTTP.
#[allow(clippy::too_many_arguments)]
pub async fn serve_universal(
    model_dir: &Path,
    dflash_dir: Option<&Path>,
    host: &str,
    port: u16,
    kv_tq4: bool,
    allow_local_media: bool,
    defaults: ServerDefaults,
) -> Result<(), Box<dyn Error>> {
    let model = UniversalModel::load(model_dir, dflash_dir, kv_tq4)?;
    let model_id = model.config.model_id.clone();
    let architecture = model.config.family.as_str().to_owned();
    let max_context_tokens = model.config.max_position_embeddings;
    let decode_backend = UniversalModel::decode_backend_tag().to_owned();
    let kv_mode = model.kv_mode_label().to_owned();
    let dflash_loaded = model.dflash_loaded();

    info!(
        model = %model_id,
        arch = %architecture,
        backend = %decode_backend,
        kv = %kv_mode,
        dflash = dflash_loaded,
        load_secs = format!("{:.2}", model.load_secs()),
        "Universal Direct Metal 4 model loaded (zero libmlx)"
    );

    let state = Arc::new(UniversalAppState {
        model_id,
        architecture,
        max_context_tokens,
        decode_backend,
        kv_mode,
        dflash_loaded,
        model: Arc::new(Mutex::new(model)),
        defaults,
        allow_local_media,
    });
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = TcpListener::bind(addr).await?;
    info!(%addr, "oxil-server (Universal Metal 4) listening on OpenAI + Anthropic endpoints");
    axum::serve(listener, build_universal_router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn log_univ_telemetry(endpoint: &str, arch: &str, out: &UniversalGenOutcome) {
    let kv_mib = out.kv_cache_bytes as f64 / 1_048_576.0;
    let phys_gb = current_phys_footprint().as_bytes() as f64 / 1_073_741_824.0;
    info!(
        endpoint,
        arch,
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
    let kv_bytes = state.model.try_lock().map_or(0, |m| m.kv_cache_bytes());
    let phys = current_phys_footprint().as_bytes();
    Json(json!({
        "status": "ok",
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
        "kv_cache_bytes": kv_bytes,
        "memory_pressure": "ok",
    }))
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
    if id == state.model_id || id == "default" {
        Ok(Json(univ_model_summary(&state)))
    } else {
        Err(ApiError(EngineError::ModelNotFound(id)))
    }
}

#[allow(clippy::too_many_lines)]
async fn univ_chat_completions(
    State(state): State<Arc<UniversalAppState>>,
    CompatJson(mut req): CompatJson<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError(EngineError::InvalidRequest(
            "`messages` must contain at least one message".into(),
        )));
    }
    let messages = convert_messages(&req.messages)?;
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

    let (default_t, default_p, default_k, default_min_p) = {
        let guard = state
            .model
            .lock()
            .map_err(|_| ApiError(EngineError::InvalidRequest("model lock poisoned".into())))?;
        guard.config.resolve_mode_defaults(enable_thinking)
    };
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

    if req.stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        let cancel = CancellationToken::new();
        let model_arc = Arc::clone(&state.model);
        let id_clone = completion_id.clone();
        let m_clone = model_name.clone();
        let arch_clone = state.architecture.clone();

        tokio::task::spawn_blocking(move || {
            let role_chunk = ChatChunkResponse {
                id: id_clone.clone(),
                object: "chat.completion.chunk",
                created,
                model: m_clone.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: Some("assistant"),
                        content: None,
                        reasoning_content: None,
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
                usage: None,
                x_oxil: None,
            };
            if let Ok(j) = serde_json::to_string(&role_chunk) {
                let _ = sse_tx.send(Ok(Event::default().data(j)));
            }

            let res = {
                let Ok(mut m) = model_arc.lock() else {
                    return;
                };
                let tools_opt = (!tools.is_empty()).then_some(tools.as_slice());
                let (ids, prefilled_user) = m.encode_chat(
                    &messages,
                    tools_opt,
                    params.reasoning_effort,
                    params.enable_thinking,
                );
                m.generate_streaming(&ids, prefilled_user, &params, |ev| {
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
                    let chunk = ChatChunkResponse {
                        id: id_clone.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: m_clone.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta,
                            finish_reason: None,
                        }],
                        usage: None,
                        x_oxil: None,
                    };
                    if let Ok(j) = serde_json::to_string(&chunk) {
                        let _ = sse_tx.send(Ok(Event::default().data(j)));
                    }
                })
            };

            if let Ok(out) = res {
                log_univ_telemetry("openai_sse", &arch_clone, &out);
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
                    let tc_chunk = ChatChunkResponse {
                        id: id_clone.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: m_clone.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: None,
                                content: None,
                                reasoning_content: None,
                                tool_calls: Some(deltas),
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                        x_oxil: None,
                    };
                    if let Ok(j) = serde_json::to_string(&tc_chunk) {
                        let _ = sse_tx.send(Ok(Event::default().data(j)));
                    }
                }
                let metrics = OxilMetricsJson {
                    ttft_ms: (out.ttft_ms * 100.0).round() / 100.0,
                    decode_tok_s: (out.decode_tok_s * 100.0).round() / 100.0,
                    hypic_prefix_reused_tokens: out.cached_tokens,
                    hypic_stitched_tokens: 0,
                    hypic_recomputed_tokens: out.prompt_tokens.saturating_sub(out.cached_tokens),
                    ssd_hydrated_chunks: 0,
                    mtp_enabled: false,
                    mtp_acceptance_rate: 0.0,
                    hot_session_hit: out.cached_tokens > 0,
                };
                let fin = ChatChunkResponse {
                    id: id_clone,
                    object: "chat.completion.chunk",
                    created,
                    model: m_clone,
                    choices: vec![ChatChunkChoice {
                        index: 0,
                        delta: ChatDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        finish_reason: Some(out.finish_reason),
                    }],
                    usage: Some(OpenAiUsage {
                        prompt_tokens: out.prompt_tokens,
                        completion_tokens: out.completion_tokens,
                        total_tokens: out.prompt_tokens + out.completion_tokens,
                        prompt_tokens_details: PromptTokensDetails {
                            cached_tokens: out.cached_tokens,
                        },
                    }),
                    x_oxil: Some(metrics),
                };
                if let Ok(j) = serde_json::to_string(&fin) {
                    let _ = sse_tx.send(Ok(Event::default().data(j)));
                }
            }
            let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
        });

        let stream = CancelOnDropSseStream::new(sse_rx, cancel);
        return Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response());
    }

    let model_arc = Arc::clone(&state.model);
    let out = tokio::task::spawn_blocking(move || {
        let mut m = model_arc
            .lock()
            .map_err(|_| EngineError::InvalidRequest("model lock poisoned".into()))?;
        let tools_opt = (!tools.is_empty()).then_some(tools.as_slice());
        let (ids, prefilled_user) = m.encode_chat(
            &messages,
            tools_opt,
            params.reasoning_effort,
            params.enable_thinking,
        );
        m.generate_streaming(&ids, prefilled_user, &params, |_| {})
            .map_err(|e| EngineError::InvalidRequest(e.to_string()))
    })
    .await
    .map_err(|e| ApiError(EngineError::InvalidRequest(e.to_string())))?
    .map_err(ApiError)?;
    log_univ_telemetry("openai_json", &state.architecture, &out);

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
                content: (!out.parsed.content.is_empty()).then_some(out.parsed.content),
                reasoning_content: (!out.parsed.reasoning.is_empty())
                    .then_some(out.parsed.reasoning),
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
        x_oxil: OxilMetricsJson {
            ttft_ms: (out.ttft_ms * 100.0).round() / 100.0,
            decode_tok_s: (out.decode_tok_s * 100.0).round() / 100.0,
            hypic_prefix_reused_tokens: out.cached_tokens,
            hypic_stitched_tokens: 0,
            hypic_recomputed_tokens: out.prompt_tokens.saturating_sub(out.cached_tokens),
            ssd_hydrated_chunks: 0,
            mtp_enabled: false,
            mtp_acceptance_rate: 0.0,
            hot_session_hit: out.cached_tokens > 0,
        },
    };
    Ok(Json(resp).into_response())
}

async fn univ_anthropic_messages(
    State(state): State<Arc<UniversalAppState>>,
    CompatJson(mut req): CompatJson<AnthropicMessagesRequest>,
) -> Result<Response, ApiError> {
    let messages = convert_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let messages = enrich_messages_async(
        messages,
        AudioEnrichOptions::text_only(state.allow_local_media),
    )
    .await?;
    let (tools, _constraint) = resolve_anthropic_constraint(
        std::mem::take(&mut req.tools),
        req.tool_choice.as_ref(),
        req.output_config.as_ref().and_then(|c| c.format.as_ref()),
    )
    .map_err(ApiError)?;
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
    let (default_t, default_p, default_k, default_min_p) = {
        let guard = state
            .model
            .lock()
            .map_err(|_| ApiError(EngineError::InvalidRequest("model lock poisoned".into())))?;
        guard.config.resolve_mode_defaults(enable_thinking)
    };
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

    let (ev_tx, ev_rx) = mpsc::unbounded_channel::<GenerationEvent>();
    let cancel = CancellationToken::new();
    let model_arc = Arc::clone(&state.model);
    let arch_clone = state.architecture.clone();
    tokio::task::spawn_blocking(move || {
        let Ok(mut m) = model_arc.lock() else {
            return;
        };
        let tools_opt = (!tools.is_empty()).then_some(tools.as_slice());
        let (ids, prefilled_user) = m.encode_chat(
            &messages,
            tools_opt,
            params.reasoning_effort,
            params.enable_thinking,
        );
        match m.generate_streaming(&ids, prefilled_user, &params, |ev| match ev {
            UnivStreamEvent::Content(s) => {
                let _ = ev_tx.send(GenerationEvent::Delta {
                    content: s,
                    reasoning: String::new(),
                });
            }
            UnivStreamEvent::Reasoning(r) => {
                let _ = ev_tx.send(GenerationEvent::Delta {
                    content: String::new(),
                    reasoning: r,
                });
            }
        }) {
            Ok(out) => {
                log_univ_telemetry("anthropic", &arch_clone, &out);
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
            }
            Err(e) => {
                let _ = ev_tx.send(GenerationEvent::Error(EngineError::InvalidRequest(
                    e.to_string(),
                )));
            }
        }
    });

    if req.stream {
        Ok(build_anthropic_sse(ev_rx, cancel, msg_id, model_name))
    } else {
        collect_anthropic_json(ev_rx, msg_id, model_name).await
    }
}
