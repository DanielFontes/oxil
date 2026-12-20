//! Anthropic Messages API-compatible `POST /v1/messages` handler (JSON + SSE + `tool_use`).

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use oxil_engine::{ChatInferenceRequest, EngineError, FinishReason, GenerationEvent, UsageStats};
use oxil_models::{
    AudioEnrichOptions, ChatMessage, ChatRole, ChatToolCall, ContentPart, MediaInput, MediaKind,
    ReasoningEffort,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::anthropic_sse::{anthropic_stop_reason, build_anthropic_sse};
use crate::compat::CompatJson;
use crate::constraints::resolve_anthropic_constraint;
use crate::routes::{ApiError, AppState};
use crate::schema::{
    AnthropicContent, AnthropicMessage, AnthropicMessageResponse, AnthropicMessagesRequest,
    AnthropicOutBlock, AnthropicSystem, AnthropicToolResultBody, AnthropicUsage,
};
use crate::sse::{OxilMetricsJson, next_request_id};

/// Handles `POST /v1/messages` in JSON or Anthropic SSE streaming mode.
pub(crate) async fn messages_handler(
    State(state): State<Arc<AppState>>,
    CompatJson(req): CompatJson<AnthropicMessagesRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError(EngineError::InvalidRequest(
            "`messages` must contain at least one message".into(),
        )));
    }
    let messages = convert_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let messages = crate::openai::enrich_messages_async(
        messages,
        AudioEnrichOptions::qwen4(state.allow_local_media),
    )
    .await?;
    let (tools, constraint) = resolve_anthropic_constraint(
        req.tools,
        req.tool_choice.as_ref(),
        req.output_config.as_ref().and_then(|c| c.format.as_ref()),
    )
    .map_err(ApiError)?;
    let engine = state
        .engine
        .as_ref()
        .ok_or_else(|| ApiError(EngineError::ModelNotFound("no model loaded".into())))?;

    let model_name = if req.model.is_empty() {
        engine.model_info().model_id.clone()
    } else {
        req.model.clone()
    };
    let req_id = next_request_id();
    let msg_id = format!("msg_oxil_{}", req_id.0);
    let cancel = CancellationToken::new();

    let effort = resolve_anthropic_effort(
        req.thinking.as_ref(),
        req.output_config.as_ref(),
        state.defaults.reasoning_effort,
    );
    let sampling = state.defaults.resolve_sampling(
        effort,
        req.temperature,
        req.top_p,
        req.top_k,
        None,
        None,
        req.stop_sequences,
    );
    let rx = engine
        .submit_chat_async(ChatInferenceRequest {
            id: req_id,
            messages,
            tools,
            reasoning_effort: effort,
            preserve_thinking: true,
            max_tokens: req.max_tokens,
            sampling,
            constraint,
            cancel: cancel.clone(),
        })
        .await
        .map_err(ApiError)?;

    if req.stream {
        Ok(build_anthropic_sse(rx, cancel, msg_id, model_name))
    } else {
        collect_anthropic_json(rx, msg_id, model_name).await
    }
}

/// Handles `POST /v1/messages/count_tokens` for Claude Code and Anthropic SDK clients.
///
/// Uses a fast lock-free character estimate so concurrent token-count probes never block
/// active Metal generation on the single-threaded inference worker.
pub(crate) async fn count_tokens_handler(
    CompatJson(req): CompatJson<AnthropicMessagesRequest>,
) -> Result<Response, ApiError> {
    let messages = convert_anthropic_messages(req.system.as_ref(), &req.messages)?;
    let mut bytes = 0usize;
    for msg in &messages {
        bytes = bytes.saturating_add(msg.content.len() + 16);
        for part in &msg.parts {
            match part {
                ContentPart::Text(t) => bytes = bytes.saturating_add(t.len()),
                ContentPart::Media(_) => bytes = bytes.saturating_add(2_048),
            }
        }
        for tc in &msg.tool_calls {
            bytes = bytes.saturating_add(tc.name.len() + tc.arguments.len() + 16);
        }
    }
    for tool in &req.tools {
        if let Ok(s) = serde_json::to_string(tool) {
            bytes = bytes.saturating_add(s.len());
        }
    }
    let input_tokens = (bytes / 4).max(1);
    Ok(Json(serde_json::json!({ "input_tokens": input_tokens })).into_response())
}

pub(crate) fn convert_anthropic_messages(
    system: Option<&AnthropicSystem>,
    messages: &[AnthropicMessage],
) -> Result<Vec<ChatMessage>, ApiError> {
    let mut out = Vec::with_capacity(messages.len() + 2);
    if let Some(sys) = system {
        match sys {
            AnthropicSystem::Text(s) if !s.is_empty() => {
                out.push(ChatMessage::text(ChatRole::System, s.clone()));
            }
            AnthropicSystem::Blocks(blocks) => {
                for b in blocks {
                    if let Some(t) = b.text.as_deref()
                        && !t.is_empty()
                    {
                        out.push(ChatMessage::text(ChatRole::System, t));
                    }
                }
            }
            AnthropicSystem::Text(_) => {}
        }
    }

    for m in messages {
        match m.role.as_str() {
            "user" => push_anthropic_user(&mut out, &m.content),
            "assistant" => push_anthropic_assistant(&mut out, &m.content),
            "system" | "developer" => push_anthropic_system_msg(&mut out, &m.content),
            other => {
                return Err(ApiError(EngineError::InvalidRequest(format!(
                    "unsupported Anthropic role: {other}"
                ))));
            }
        }
    }
    Ok(out)
}

pub(crate) fn resolve_anthropic_effort(
    thinking: Option<&crate::schema_anthropic::AnthropicThinking>,
    output_config: Option<&crate::schema_anthropic::AnthropicOutputConfig>,
    default_effort: Option<ReasoningEffort>,
) -> ReasoningEffort {
    let explicit_effort = output_config
        .and_then(|c| c.effort.as_deref())
        .and_then(ReasoningEffort::from_label);
    let Some(th) = thinking else {
        return explicit_effort
            .or(default_effort)
            .unwrap_or(ReasoningEffort::High);
    };
    if th.budget_tokens == Some(0)
        || !matches!(
            th.kind.trim().to_ascii_lowercase().as_str(),
            "enabled" | "adaptive"
        )
    {
        return ReasoningEffort::Off;
    }
    if let Some(explicit) = explicit_effort {
        return explicit;
    }
    match th.budget_tokens {
        Some(1..=2_048) => ReasoningEffort::Low,
        Some(b) if b > 16_384 => ReasoningEffort::XHigh,
        _ => ReasoningEffort::High,
    }
}

fn push_anthropic_system_msg(out: &mut Vec<ChatMessage>, content: &AnthropicContent) {
    match content {
        AnthropicContent::Text(s) if !s.is_empty() => {
            out.push(ChatMessage::text(ChatRole::System, s.clone()));
        }
        AnthropicContent::Blocks(blocks) => {
            let joined = blocks
                .iter()
                .filter_map(|b| b.text.as_deref())
                .filter(|t| !t.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            if !joined.is_empty() {
                out.push(ChatMessage::text(ChatRole::System, joined));
            }
        }
        AnthropicContent::Text(_) => {}
    }
}

fn extract_anthropic_media(
    kind: &str,
    src: &crate::schema_anthropic::AnthropicMediaSource,
) -> Option<MediaInput> {
    if kind != "image" && kind != "video" && kind != "audio" {
        return None;
    }
    let raw = if src.kind == "base64" {
        src.data.as_deref().map(|d| {
            let default_mime = match kind {
                "video" => "video/mp4",
                "audio" => "audio/wav",
                _ => "image/png",
            };
            let mime = src.media_type.as_deref().unwrap_or(default_mime);
            format!("data:{mime};base64,{d}")
        })
    } else {
        src.url.clone().or_else(|| src.data.clone())
    }?;
    let media_kind = match kind {
        "video" => MediaKind::Video,
        "audio" => MediaKind::Audio,
        _ => MediaKind::Image,
    };
    Some(MediaInput {
        kind: media_kind,
        source: raw,
    })
}

fn push_anthropic_user(out: &mut Vec<ChatMessage>, content: &AnthropicContent) {
    match content {
        AnthropicContent::Text(s) => out.push(ChatMessage::text(ChatRole::User, s.clone())),
        AnthropicContent::Blocks(blocks) => {
            let mut structured = Vec::new();
            let mut text_parts = Vec::new();
            let mut has_media = false;
            for b in blocks {
                if b.kind == "tool_result" {
                    let (body, tool_parts) = match b.content.as_ref() {
                        Some(AnthropicToolResultBody::Text(s)) => (s.clone(), Vec::new()),
                        Some(AnthropicToolResultBody::Blocks(parts)) => {
                            let mut tr_structured = Vec::new();
                            let mut tr_texts = Vec::new();
                            let mut tr_has_media = false;
                            for p in parts {
                                if let Some(src) = p.source.as_ref()
                                    && let Some(media) = extract_anthropic_media(&p.kind, src)
                                {
                                    tr_has_media = true;
                                    tr_structured.push(ContentPart::Media(media));
                                } else if let Some(tx) = p.text.as_deref() {
                                    tr_texts.push(tx.to_owned());
                                    tr_structured.push(ContentPart::Text(tx.to_owned()));
                                } else if let Some(name) = p.tool_name.as_deref() {
                                    let line = format!("Loaded tool: {name}");
                                    tr_texts.push(line.clone());
                                    tr_structured.push(ContentPart::Text(line));
                                }
                            }
                            if tr_has_media {
                                (String::new(), tr_structured)
                            } else {
                                (tr_texts.join("\n"), Vec::new())
                            }
                        }
                        None => (String::new(), Vec::new()),
                    };
                    out.push(ChatMessage {
                        role: ChatRole::Tool,
                        content: body,
                        parts: tool_parts,
                        reasoning_content: None,
                        tool_calls: Vec::new(),
                        tool_call_id: b.tool_use_id.clone(),
                    });
                } else if let Some(src) = b.source.as_ref()
                    && let Some(media) = extract_anthropic_media(&b.kind, src)
                {
                    has_media = true;
                    structured.push(ContentPart::Media(media));
                } else if let Some(tx) = b.text.as_deref() {
                    text_parts.push(tx);
                    structured.push(ContentPart::Text(tx.to_owned()));
                }
            }
            if has_media {
                out.push(ChatMessage::multimodal(ChatRole::User, structured));
            } else if !text_parts.is_empty() {
                out.push(ChatMessage::text(ChatRole::User, text_parts.join("")));
            }
        }
    }
}

fn push_anthropic_assistant(out: &mut Vec<ChatMessage>, content: &AnthropicContent) {
    match content {
        AnthropicContent::Text(s) => out.push(ChatMessage::text(ChatRole::Assistant, s.clone())),
        AnthropicContent::Blocks(blocks) => {
            let mut text_parts = Vec::new();
            let mut think_parts = Vec::new();
            let mut tool_calls = Vec::new();
            for b in blocks {
                match b.kind.as_str() {
                    "thinking" => {
                        if let Some(th) = b.thinking.as_deref() {
                            think_parts.push(th);
                        }
                    }
                    "tool_use" => {
                        let args = b
                            .input
                            .as_ref()
                            .and_then(|v| serde_json::to_string(v).ok())
                            .unwrap_or_else(|| "{}".to_owned());
                        tool_calls.push(ChatToolCall {
                            id: b.id.clone().unwrap_or_default(),
                            name: b.name.clone().unwrap_or_default(),
                            arguments: args,
                        });
                    }
                    _ => {
                        if let Some(tx) = b.text.as_deref() {
                            text_parts.push(tx);
                        }
                    }
                }
            }
            out.push(ChatMessage {
                role: ChatRole::Assistant,
                content: text_parts.join(""),
                parts: Vec::new(),
                reasoning_content: (!think_parts.is_empty()).then(|| think_parts.join("")),
                tool_calls,
                tool_call_id: None,
            });
        }
    }
}

pub(crate) async fn collect_anthropic_json(
    mut rx: mpsc::UnboundedReceiver<GenerationEvent>,
    id: String,
    model: String,
) -> Result<Response, ApiError> {
    let mut content_text = String::new();
    let mut thinking_text = String::new();
    let mut tool_uses = Vec::new();
    let mut finish_reason = FinishReason::Length;
    let mut usage = UsageStats::default();
    let mut metrics = oxil_engine::InferenceMetrics::default();

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Delta { content, reasoning } => {
                content_text.push_str(&content);
                thinking_text.push_str(&reasoning);
            }
            GenerationEvent::ToolCall(tc) => {
                tool_uses.push(AnthropicOutBlock::ToolUse {
                    id: tc.id,
                    name: tc.name,
                    input: tc.arguments,
                });
            }
            GenerationEvent::Finished {
                finish_reason: fr,
                usage: u,
                metrics: m,
            } => {
                finish_reason = fr;
                usage = u;
                metrics = m;
                break;
            }
            GenerationEvent::Error(err) => return Err(ApiError(err)),
        }
    }

    let mut blocks = Vec::new();
    if !thinking_text.is_empty() {
        blocks.push(AnthropicOutBlock::Thinking {
            thinking: thinking_text,
            signature: String::new(),
        });
    }
    if !content_text.is_empty() || tool_uses.is_empty() {
        blocks.push(AnthropicOutBlock::Text { text: content_text });
    }
    blocks.extend(tool_uses);
    let (stop_reason, stop_sequence) = anthropic_stop_reason(&finish_reason);
    let cached_input = usage.cached_tokens.min(usage.prompt_tokens);
    let body = AnthropicMessageResponse {
        id,
        kind: "message",
        role: "assistant",
        model,
        content: blocks,
        stop_reason,
        stop_sequence,
        usage: AnthropicUsage {
            input_tokens: usage.prompt_tokens.saturating_sub(cached_input),
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: cached_input,
            output_tokens: usage.completion_tokens,
        },
        x_oxil: OxilMetricsJson::from(metrics),
    };
    Ok(Json(body).into_response())
}
