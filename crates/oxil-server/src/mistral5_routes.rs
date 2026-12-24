//! Pure Direct Metal 4 HTTP router for Mistral 5 (`NemoChonk`) checkpoints.
//!
//! Serves `/health`, `/v1/models`, and `/v1/chat/completions` (JSON + SSE + `[THINK]` +
//! `[TOOL_CALLS]` + live prefix-continuation) with zero coupling to the Qwen4 `libmlx` path.

use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use oxil_backend::TokenId;
use oxil_engine::{current_disk_read_bytes, current_phys_footprint, macos_vm_pressure_level};
use oxil_models::{
    AudioEnrichOptions, ChatMessage, M5HotPoolConfig, M5ImageGrid, M5MultimodalPrompt,
    Mistral5KvMode, Mistral5LoadOptions, Mistral5Model, Mistral5SampleParams,
    Mistral5SessionManager, ReasoningEffort, ResolvedVisionMode, Utf8StreamDecoder, VisionMode,
    collect_message_media, encode_mistral5_chat, encode_mistral5_chat_multimodal,
    has_audio_or_video, parse_mistral5_completion,
};
use serde_json::json;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tracing::info;

use crate::anthropic::count_tokens_handler;
use crate::compat::{CompatJson, cors_middleware};
use crate::constraints::resolve_openai_constraint;
use crate::mistral5_anthropic::{StopSequenceFilter, m5_anthropic_messages_handler};
use crate::mistral5_batch::{M5StreamEvent, Mistral5BatchWorker};
use crate::mistral5_sse::{Mistral5SseParser, build_m5_openai_sse};
use crate::openai::{convert_messages, enrich_messages_async};
use crate::routes::{ApiError, ModelSummary, ModelsListResponse, ServerDefaults};
use crate::schema::{
    AssistantMessageOut, ChatChoice, ChatCompletionRequest, ChatCompletionResponse,
    OpenAiFunctionCallOut, OpenAiToolCallOut, OpenAiUsage, PromptTokensDetails, StopParam,
};
use crate::sse::{OxilMetricsJson, next_request_id, unix_timestamp_secs};

/// Shared runtime state for a Mistral 5 Direct Metal 4 HTTP server.
pub struct Mistral5AppState {
    /// Model display ID (checkpoint directory basename).
    pub model_id: String,
    /// Pure Direct Metal 4 Mistral 5 model.
    pub model: Arc<Mistral5Model>,
    /// Multi-slot `HotSessionPool` (`4` slots + `Esc` rewind + `parked_side` + `M5S1` NVMe store).
    pub sessions: Arc<Mistral5SessionManager>,
    /// Dedicated continuous-batching worker (`B = 1` MTP fast path + `B = 2..32` lockstep decode).
    pub batch: Mistral5BatchWorker,
    /// Server-level sampling and reasoning defaults.
    pub defaults: ServerDefaults,
    /// Whether local filesystem / `file://` media paths are permitted for image inputs.
    pub allow_local_media: bool,
    /// Optional `telemetry.jsonl` sink for `oxil stats` and `oxil status --watch`.
    pub telemetry_path: Option<PathBuf>,
}

const fn m5_effort_label(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Off => "off",
        ReasoningEffort::Low => "low",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "xhigh",
    }
}

impl Mistral5AppState {
    /// Creates a new shared Mistral 5 server state with `HotSessionPool`, continuous batching,
    /// and optional persistent `M5S1` NVMe store.
    pub fn new(
        model_id: String,
        model: Mistral5Model,
        pool_cfg: M5HotPoolConfig,
        defaults: ServerDefaults,
        allow_local_media: bool,
        max_batch_size: usize,
    ) -> Result<Self, oxil_models::ModelError> {
        let telemetry_path = pool_cfg
            .ssd_cache_dir
            .as_ref()
            .map(|d| d.join("telemetry.jsonl"));
        let model = Arc::new(model);
        let sessions = Arc::new(Mistral5SessionManager::new(Arc::clone(&model), pool_cfg)?);
        let batch = Mistral5BatchWorker::spawn(Arc::clone(&sessions), max_batch_size)?;
        Ok(Self {
            model_id,
            model,
            sessions,
            batch,
            defaults,
            allow_local_media,
            telemetry_path,
        })
    }

    /// Logs one Mistral 5 request to `server.log` and appends a `TelemetryRow`-compatible JSONL record.
    #[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
    pub(crate) fn log_request_telemetry(
        &self,
        req_id: u64,
        endpoint: &str,
        dec: &oxil_models::Mistral5DecodeStats,
        pre: &oxil_models::M5PrefillReport,
        completion_tokens: usize,
        tools_in: usize,
        tools_out: &[String],
        effort: ReasoningEffort,
        temp: f32,
        finish_reason: &str,
    ) {
        let effort_lbl = m5_effort_label(effort);
        let mtp_acc = if dec.draft_proposed > 0 {
            dec.draft_accepted as f64 / dec.draft_proposed as f64
        } else {
            0.0
        };
        let al = dec.avg_accept_len();
        let dec_ts = dec.decode_tok_s();
        let mode = pre.cache_mode.as_str();
        let phys_gb = current_phys_footprint().as_bytes() as f64 / 1e9;
        let tools_label = if tools_out.is_empty() {
            "-".to_owned()
        } else {
            tools_out.join(",")
        };
        info!(
            id = req_id,
            endpoint,
            mode,
            prompt = dec.prompt_tokens,
            cached = pre.cached_tokens,
            recomp = pre.recomputed_tokens,
            stitch = pre.stitched_tokens,
            hot = pre.hot_session_hit,
            ssd_r = pre.ssd_hydrated_chunks,
            ssd_w = pre.ssd_recorded_chunks,
            pre_ms = format!("{:.1}", dec.prefill_ms),
            comp = completion_tokens,
            dec_ts = format!("{dec_ts:.2}"),
            mtp_acc = format!("{mtp_acc:.3}"),
            al = format!("{al:.2}"),
            tools_in,
            tools_out = %tools_label,
            effort = effort_lbl,
            temp = format!("{temp:.2}"),
            finish = finish_reason,
            phys_gb = format!("{phys_gb:.2}"),
            "mistral5 request telemetry"
        );
        if let Some(ref path) = self.telemetry_path {
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let ts_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0u64, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
            let live_kv_mb = self.sessions.pool_stats().hot_pool_bytes as f64 / 1e6;
            let row = json!({
                "ts_unix_ms": ts_ms,
                "id": req_id,
                "endpoint": endpoint,
                "architecture": "mistral5_nemochonk",
                "cache_mode": mode,
                "hot_hit": pre.hot_session_hit,
                "parked_hot": pre.parked_side,
                "prompt_tokens": dec.prompt_tokens,
                "cached_tokens": pre.cached_tokens,
                "prefix_reused_tokens": pre.prefix_reused_tokens,
                "stitched_tokens": pre.stitched_tokens,
                "recomputed_tokens": pre.recomputed_tokens,
                "ssd_hydrated_chunks": pre.ssd_hydrated_chunks,
                "ssd_recorded_chunks": pre.ssd_recorded_chunks,
                "ssd_hydrate_ms": pre.ssd_hydrate_ms,
                "ttft_ms": dec.prefill_ms,
                "prefill_ms": dec.prefill_ms,
                "decode_ms": dec.decode_ms,
                "completion_tokens": completion_tokens,
                "decode_tok_s": dec_ts,
                "mtp_enabled": dec.mtp_used,
                "mtp_acceptance_rate": mtp_acc,
                "spec_al": al,
                "tools_in": tools_in,
                "tool_calls_out": tools_out,
                "reasoning_effort": effort_lbl,
                "temp": temp,
                "gpu_active_gb_after": phys_gb,
                "live_kv_mb": live_kv_mb,
                "finish_reason": finish_reason,
            });
            if let Ok(line) = serde_json::to_string(&row)
                && let Ok(mut f) = OpenOptions::new().create(true).append(true).open(path)
            {
                let _ = writeln!(f, "{line}");
            }
        }
    }
}

/// Prepared prompt tokens plus optional encoded BF16 visual embeddings for Mistral 5 routes.
pub(crate) struct M5PreparedPrompt {
    pub(crate) prompt_ids: Vec<u32>,
    pub(crate) img_token_id: u32,
    pub(crate) mm_embeds_bf16: Vec<u16>,
    pub(crate) media_spans: Vec<(usize, [u8; 32])>,
}

impl M5PreparedPrompt {
    pub(crate) fn as_multimodal(&self) -> Option<M5MultimodalPrompt<'_>> {
        if self.media_spans.is_empty() {
            None
        } else {
            Some(M5MultimodalPrompt {
                img_token_id: self.img_token_id,
                mm_embeds_bf16: &self.mm_embeds_bf16,
                media_spans: &self.media_spans,
            })
        }
    }
}

/// Tokenizes `messages` and, when images are attached, runs the lazy Direct Metal 4 Vision ViT
/// on a blocking thread (with `M5MediaCache` reuse and automatic post-encode eviction).
pub(crate) async fn prepare_m5_prompt(
    state: &Arc<Mistral5AppState>,
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
    effort: ReasoningEffort,
) -> Result<M5PreparedPrompt, ApiError> {
    let enriched;
    let effective_msgs: &[ChatMessage] = if has_audio_or_video(messages) {
        let opts = AudioEnrichOptions::mistral5(
            state.allow_local_media,
            state.model.vision_mode().is_some(),
        );
        enriched = enrich_messages_async(messages.to_vec(), opts).await?;
        &enriched
    } else {
        messages
    };
    let tools_opt = (!tools.is_empty()).then_some(tools);
    let media_inputs = collect_message_media(effective_msgs);
    let (prompt_ids, img_token_id, mm_embeds_bf16, media_spans) = if media_inputs.is_empty() {
        let model = Arc::clone(&state.model);
        let msgs_owned = effective_msgs.to_vec();
        let tools_owned = tools_opt.map(<[_]>::to_vec);
        let ids: Vec<u32> = tokio::task::spawn_blocking(move || {
            encode_mistral5_chat(
                &model.tokenizer,
                &msgs_owned,
                tools_owned.as_deref(),
                effort,
            )
            .into_iter()
            .map(|t| t.0)
            .collect()
        })
        .await
        .map_err(|e| {
            ApiError(oxil_engine::EngineError::Model(
                oxil_models::ModelError::UnsupportedFormat(e.to_string()),
            ))
        })?;
        (ids, 10u32, Vec::new(), Vec::new())
    } else {
        let model = Arc::clone(&state.model);
        let allow_local = state.allow_local_media;
        let (encoded, _vstats) =
            tokio::task::spawn_blocking(move || model.encode_images(&media_inputs, allow_local))
                .await
                .map_err(|e| {
                    ApiError(oxil_engine::EngineError::Model(
                        oxil_models::ModelError::UnsupportedFormat(e.to_string()),
                    ))
                })?
                .map_err(|e| match e {
                    oxil_models::ModelError::InvalidShape(msg) => {
                        ApiError(oxil_engine::EngineError::InvalidRequest(msg))
                    }
                    other => ApiError(oxil_engine::EngineError::Model(other)),
                })?;

        let total_elems: usize = encoded.iter().map(|e| e.embeds_bf16.len()).sum();
        let mut mm_embeds_bf16 = Vec::with_capacity(total_elems);
        let mut grids = Vec::with_capacity(encoded.len());
        for img in &encoded {
            mm_embeds_bf16.extend_from_slice(&img.embeds_bf16);
            grids.push(M5ImageGrid {
                mh: img.mh,
                mw: img.mw,
                media_hash: img.media_hash,
            });
        }
        let vcfg = state.model.config.vision.as_ref();
        let img_tok = vcfg.map_or(10u32, |v| v.image_token_id);
        let (tids, spans) = encode_mistral5_chat_multimodal(
            &state.model.tokenizer,
            effective_msgs,
            tools_opt,
            effort,
            vcfg,
            &grids,
        );
        let ids: Vec<u32> = tids.into_iter().map(|t| t.0).collect();
        let img_tok_count = ids.iter().filter(|&&t| t == img_tok).count();
        let expected_rows = mm_embeds_bf16
            .len()
            .checked_div(state.model.config.dim)
            .unwrap_or(0);
        if img_tok_count != expected_rows
            || mm_embeds_bf16.len() != expected_rows * state.model.config.dim
        {
            return Err(ApiError(oxil_engine::EngineError::InvalidRequest(format!(
                "multimodal [IMG] token count ({img_tok_count}) does not match encoded image rows ({expected_rows})"
            ))));
        }
        (ids, img_tok, mm_embeds_bf16, spans)
    };
    if prompt_ids.len() >= state.model.config.max_position_embeddings {
        return Err(ApiError(oxil_engine::EngineError::ContextOverflow {
            requested: prompt_ids.len(),
            limit: state.model.config.max_position_embeddings,
        }));
    }
    Ok(M5PreparedPrompt {
        prompt_ids,
        img_token_id,
        mm_embeds_bf16,
        media_spans,
    })
}

/// Loads a Mistral 5 checkpoint and serves it over HTTP until Ctrl-C.
#[allow(clippy::too_many_arguments)]
pub async fn serve_mistral5(
    model_root: &Path,
    host: &str,
    port: u16,
    kv_mode: Mistral5KvMode,
    enable_mtp: bool,
    vision_mode: VisionMode,
    allow_local_media: bool,
    max_batch_size: usize,
    pool_cfg: M5HotPoolConfig,
    defaults: ServerDefaults,
) -> Result<(), Box<dyn Error>> {
    let model_id = model_root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mistral5")
        .to_owned();
    info!(
        checkpoint = %model_root.display(),
        ?kv_mode,
        mtp = enable_mtp,
        ?vision_mode,
        max_batch_size,
        hot_slots = pool_cfg.max_slots,
        hot_checkpoints = pool_cfg.max_checkpoints,
        ssd_cache_dir = ?pool_cfg.ssd_cache_dir,
        "loading Mistral 5 (NemoChonk) on pure Direct Metal 4"
    );
    let model = Mistral5Model::load(
        model_root,
        Mistral5LoadOptions {
            kv_mode,
            enable_mtp,
            quantize_trunk_fp8: true,
            vision_mode,
        },
    )?;
    let t_warm = std::time::Instant::now();
    let bos = model.tokenizer.bos_id().0;
    let mtp_active = model.mtp_enabled();
    // Warm T=16 chunked MMA prefill + MTP verify/commit pipelines so request #1 hits <300 ms TTFT.
    let warm_toks = [bos; 16];
    let _ = model.prefill(&warm_toks, 16, false, mtp_active)?;
    if mtp_active {
        let _ = model.engine().mtp_draft(bos, 3);
        let _ = model
            .engine()
            .forward(&[bos, bos, bos, bos], false, false, true, false, &mut []);
        let _ = model.engine().commit_spec(&[bos]);
    } else {
        let _ = model
            .engine()
            .forward(&[bos], false, false, false, false, &mut []);
    }
    model.reset_cache()?;
    info!(
        warmup_ms = format!("{:.1}", t_warm.elapsed().as_secs_f64() * 1000.0),
        metal4 = model.used_metal4(),
        mtp = model.mtp_enabled(),
        "Mistral 5 boot Metal 4 residency warmup complete"
    );
    let state = Arc::new(Mistral5AppState::new(
        model_id.clone(),
        model,
        pool_cfg,
        defaults,
        allow_local_media,
        max_batch_size,
    )?);
    let listener = TcpListener::bind((host, port)).await?;
    let addr = listener.local_addr()?;
    let pool_st = state.sessions.pool_stats();
    info!(
        %addr,
        model = %model_id,
        ssd_enabled = pool_st.ssd_enabled,
        ssd_chunks = pool_st.ssd_chunk_count,
        "oxil-server listening (Mistral 5 Direct Metal 4)"
    );
    let state_shutdown = Arc::clone(&state);
    axum::serve(listener, build_mistral5_router(state))
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            state_shutdown.sessions.flush_ssd();
        })
        .await?;
    Ok(())
}

/// Builds the Axum router serving Mistral 5 over Direct Metal 4 (`OpenAI` + Anthropic + CORS).
pub fn build_mistral5_router(state: Arc<Mistral5AppState>) -> Router {
    Router::new()
        .route("/health", get(m5_health_handler))
        .route("/stats", get(m5_health_handler))
        .route("/v1/models", get(m5_models_handler))
        .route("/v1/models/{*id}", get(m5_get_model_handler))
        .route("/v1/chat/completions", post(m5_chat_handler))
        .route("/v1/messages", post(m5_anthropic_messages_handler))
        .route("/v1/messages/count_tokens", post(count_tokens_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn(cors_middleware))
        .with_state(state)
}

async fn m5_health_handler(State(state): State<Arc<Mistral5AppState>>) -> Json<serde_json::Value> {
    let pool = state.sessions.pool_stats();
    let batch = state.batch.stats();
    let backend = if state.model.used_metal4() {
        "direct-metal4"
    } else {
        "direct-metal3"
    };
    let vm_pressure = match macos_vm_pressure_level() {
        4 => "critical",
        2 => "warn",
        _ => "ok",
    };
    Json(json!({
        "status": if vm_pressure == "critical" { "degraded" } else { "ok" },
        "version": env!("CARGO_PKG_VERSION"),
        "loaded_model": state.model_id,
        "architecture": "mistral5_nemochonk",
        "decode_backend": backend,
        "mtp_loaded": state.model.mtp_enabled(),
        "vision_loaded": state.model.vision_loaded(),
        "vision_mode": match state.model.vision_mode() {
            Some(ResolvedVisionMode::Eager) => "eager",
            Some(ResolvedVisionMode::Lazy) => "lazy",
            Some(ResolvedVisionMode::Off) | None => "off",
        },
        "vision_resident": state.model.vision_resident(),
        "kv_mode": match state.model.kv_mode() {
            oxil_models::Mistral5KvMode::Fp8 => "fp8",
            oxil_models::Mistral5KvMode::Tq4 => "tq4",
        },
        "max_context_tokens": state.model.config.max_position_embeddings,
        "phys_footprint_bytes": current_phys_footprint().as_bytes(),
        "disk_read_bytes": current_disk_read_bytes(),
        "mapped_weight_bytes": state.model.mapped_weight_bytes(),
        "owned_weight_bytes": state.model.owned_weight_bytes(),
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
    }))
}

fn m5_model_summary(state: &Mistral5AppState) -> ModelSummary {
    let ctx = state.model.config.max_position_embeddings;
    ModelSummary {
        id: state.model_id.clone(),
        object: "model",
        created: unix_timestamp_secs(),
        owned_by: "oxil",
        architecture: "mistral5_nemochonk".to_owned(),
        hybrid_gdn: true,
        context_length: ctx,
        max_model_len: ctx,
        context_window: ctx,
    }
}

async fn m5_models_handler(State(state): State<Arc<Mistral5AppState>>) -> Json<ModelsListResponse> {
    Json(ModelsListResponse {
        object: "list",
        data: vec![m5_model_summary(&state)],
    })
}

async fn m5_get_model_handler(
    State(state): State<Arc<Mistral5AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<ModelSummary>, ApiError> {
    let requested = id.trim_matches('/');
    if requested.is_empty() {
        return Err(ApiError(oxil_engine::EngineError::ModelNotFound(
            String::new(),
        )));
    }
    if requested == state.model_id {
        return Ok(Json(m5_model_summary(&state)));
    }
    if let Some((org, name)) = requested.split_once('/')
        && !org.is_empty()
        && !name.is_empty()
        && !name.contains('/')
        && name == state.model_id
    {
        return Ok(Json(m5_model_summary(&state)));
    }
    Err(ApiError(oxil_engine::EngineError::ModelNotFound(
        requested.to_owned(),
    )))
}

async fn m5_chat_handler(
    State(state): State<Arc<Mistral5AppState>>,
    CompatJson(req): CompatJson<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError(oxil_engine::EngineError::InvalidRequest(
            "`messages` must contain at least one message".into(),
        )));
    }
    let messages = convert_messages(&req.messages)?;
    let (tools, constraint) = resolve_openai_constraint(
        req.tools.clone(),
        req.tool_choice.as_ref(),
        req.parallel_tool_calls,
        req.response_format.as_ref(),
    )
    .map_err(ApiError)?;
    let (enable_thinking, req_effort) = req.resolve_reasoning_controls();
    // Mistral 5 official default is `reasoning_effort="high"` (`low`/`high`/`max`), while
    // explicit `enable_thinking: false` or `reasoning_effort: "low"|"off"` still selects `"low"`.
    let effort = if enable_thinking.is_none()
        && req_effort.is_none()
        && state.defaults.reasoning_effort.is_none()
    {
        ReasoningEffort::High
    } else {
        state.defaults.resolve_effort(enable_thinking, req_effort)
    };
    let max_tokens = req.effective_max_tokens().clamp(1, 32_768);
    let temp = req
        .temperature
        .or(state.defaults.temperature)
        .unwrap_or(1.0);
    let min_p = if temp > 0.0 {
        req.min_p
            .filter(|v| v.is_finite())
            .map_or(0.005, |v| v.clamp(0.0, 1.0))
    } else {
        0.0
    };
    let sample = Mistral5SampleParams {
        temperature: temp,
        top_p: req.top_p.or(state.defaults.top_p).unwrap_or(1.0),
        top_k: req.top_k.or(state.defaults.top_k).unwrap_or(0),
        min_p,
        seed: req.seed.unwrap_or(42),
    };
    let stop_sequences = match req.stop {
        Some(StopParam::Single(s)) => vec![s],
        Some(StopParam::List(list)) => list,
        None => Vec::new(),
    };
    let model_name = if req.model.is_empty() {
        state.model_id.clone()
    } else {
        req.model.clone()
    };
    let req_id = next_request_id();
    let completion_id = format!("chatcmpl-oxil-m5-{}", req_id.0);
    let created = unix_timestamp_secs();
    let prepared = prepare_m5_prompt(&state, &messages, &tools, effort).await?;
    let max_tokens = max_tokens.min(
        state
            .model
            .config
            .max_position_embeddings
            .saturating_sub(prepared.prompt_ids.len())
            .max(1),
    );

    if req.stream {
        let cancel = CancellationToken::new();
        let ev_rx = state
            .batch
            .submit(prepared, max_tokens, sample, constraint, cancel.clone());
        return Ok(build_m5_openai_sse(
            Arc::clone(&state),
            ev_rx,
            cancel,
            req_id.0,
            completion_id,
            created,
            model_name,
            max_tokens,
            tools,
            stop_sequences,
            effort,
            temp,
        ));
    }

    let cancel = CancellationToken::new();
    let _cancel_guard = cancel.clone().drop_guard();
    let mut ev_rx = state
        .batch
        .submit(prepared, max_tokens, sample, constraint, cancel.clone());
    let eos_id = state.model.tokenizer.eos_id().0;
    let mut toks = Vec::with_capacity(max_tokens.min(1024));
    let mut stop_checker = (!stop_sequences.is_empty()).then(|| {
        (
            Mistral5SseParser::new(!tools.is_empty()),
            StopSequenceFilter::new(stop_sequences.clone()),
            Utf8StreamDecoder::new(),
        )
    });
    let mut dec_metrics = oxil_models::Mistral5DecodeStats::default();
    let mut prefill_rep = oxil_models::M5PrefillReport::default();
    let mut saw_done = false;
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            M5StreamEvent::Token(tok) => {
                if cancel.is_cancelled() {
                    continue;
                }
                toks.push(tok);
                if tok != eos_id
                    && let Some((parser, stop_f, utf8_dec)) = stop_checker.as_mut()
                {
                    let piece =
                        utf8_dec.push_bytes(state.model.tokenizer.token_bytes(TokenId(tok)));
                    for (c, _) in parser.push_text(&piece) {
                        if let Some(cs) = c
                            && stop_f.push(&cs).1.is_some()
                        {
                            cancel.cancel();
                            break;
                        }
                    }
                }
            }
            M5StreamEvent::Done { stats, prefill } => {
                dec_metrics = stats;
                prefill_rep = prefill;
                saw_done = true;
                break;
            }
            M5StreamEvent::Error(err) => {
                return Err(ApiError(oxil_engine::EngineError::Model(err)));
            }
        }
    }
    if !saw_done && !cancel.is_cancelled() {
        return Err(ApiError(oxil_engine::EngineError::Model(
            oxil_models::ModelError::UnsupportedFormat(
                "Mistral 5 worker closed unexpectedly".into(),
            ),
        )));
    }

    let eos = state.model.tokenizer.eos_id().0;
    let tids: Vec<TokenId> = toks
        .iter()
        .copied()
        .filter(|&t| t != eos)
        .map(TokenId)
        .collect();
    let raw_text = state.model.tokenizer.decode(&tids, false);
    let (reasoning, mut content, parsed_calls) = parse_mistral5_completion(&raw_text, &tools);
    let mut hit_stop_seq = false;
    if !stop_sequences.is_empty() {
        let mut f = StopSequenceFilter::new(stop_sequences);
        let (safe, hit) = f.push(&content);
        let mut trimmed = safe.unwrap_or_default();
        if hit.is_some() {
            hit_stop_seq = true;
        } else if let (Some(tail), _) = f.finish() {
            trimmed.push_str(&tail);
        }
        content = trimmed;
    }
    let tool_calls_out: Vec<OpenAiToolCallOut> = if hit_stop_seq {
        Vec::new()
    } else {
        parsed_calls
            .into_iter()
            .enumerate()
            .map(|(index, tc)| OpenAiToolCallOut {
                id: format!("call_oxil_m5_{}_{index}", req_id.0),
                kind: "function",
                function: OpenAiFunctionCallOut {
                    name: tc.name,
                    arguments: tc.arguments_json,
                },
            })
            .collect()
    };
    let hit_eos = toks.last().copied() == Some(eos);
    let finish_reason = if hit_stop_seq {
        "stop"
    } else if !tool_calls_out.is_empty() {
        "tool_calls"
    } else if !hit_eos && tids.len() >= max_tokens {
        "length"
    } else {
        "stop"
    };
    let content_out = if content.is_empty() && !tool_calls_out.is_empty() {
        None
    } else {
        Some(content)
    };
    #[allow(clippy::cast_precision_loss)]
    let mtp_acc = if dec_metrics.draft_proposed > 0 {
        dec_metrics.draft_accepted as f64 / dec_metrics.draft_proposed as f64
    } else {
        0.0
    };
    let tool_names: Vec<String> = tool_calls_out
        .iter()
        .map(|tc| tc.function.name.clone())
        .collect();
    state.log_request_telemetry(
        req_id.0,
        "openai_json",
        &dec_metrics,
        &prefill_rep,
        tids.len(),
        tools.len(),
        &tool_names,
        effort,
        temp,
        finish_reason,
    );
    let resp = ChatCompletionResponse {
        id: completion_id,
        object: "chat.completion",
        created,
        model: model_name,
        choices: vec![ChatChoice {
            index: 0,
            message: AssistantMessageOut {
                role: "assistant",
                content: content_out,
                reasoning_content: reasoning,
                tool_calls: tool_calls_out,
            },
            finish_reason,
        }],
        usage: OpenAiUsage {
            prompt_tokens: dec_metrics.prompt_tokens,
            completion_tokens: tids.len(),
            total_tokens: dec_metrics.prompt_tokens + tids.len(),
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: prefill_rep.cached_tokens,
            },
        },
        x_oxil: OxilMetricsJson {
            ttft_ms: dec_metrics.prefill_ms,
            decode_tok_s: dec_metrics.decode_tok_s(),
            hypic_prefix_reused_tokens: prefill_rep.prefix_reused_tokens,
            hypic_stitched_tokens: prefill_rep.stitched_tokens,
            hypic_recomputed_tokens: prefill_rep.recomputed_tokens,
            ssd_hydrated_chunks: prefill_rep.ssd_hydrated_chunks,
            mtp_enabled: dec_metrics.mtp_used,
            mtp_acceptance_rate: mtp_acc,
            hot_session_hit: prefill_rep.hot_session_hit,
        },
    };
    Ok(Json(resp).into_response())
}
