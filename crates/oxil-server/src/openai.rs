//! `OpenAI`-compatible `POST /v1/chat/completions` handler (JSON + SSE + `tool_calls`).

use std::convert::Infallible;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use oxil_engine::{ChatInferenceRequest, EngineError, FinishReason, GenerationEvent, UsageStats};
use oxil_models::{
    AudioEnrichOptions, ChatMessage, ChatRole, ChatToolCall, ContentPart, MediaInput, MediaKind,
    enrich_media_messages, has_audio_or_video,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::compat::CompatJson;
use crate::constraints::resolve_openai_constraint;
use crate::routes::{ApiError, AppState};
use crate::schema::{
    AssistantMessageOut, ChatChoice, ChatChunkChoice, ChatChunkResponse, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, OpenAiContent, OpenAiFunctionCallOut, OpenAiMessage,
    OpenAiToolCallDelta, OpenAiToolCallOut, OpenAiUsage, PromptTokensDetails, StopParam,
};
use crate::sse::{CancelOnDropSseStream, OxilMetricsJson, next_request_id, unix_timestamp_secs};

/// Handles `POST /v1/chat/completions` in JSON or SSE streaming mode.
pub(crate) async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    CompatJson(mut req): CompatJson<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError(EngineError::InvalidRequest(
            "`messages` must contain at least one message".into(),
        )));
    }
    let messages = convert_messages(&req.messages)?;
    let messages =
        enrich_messages_async(messages, AudioEnrichOptions::qwen4(state.allow_local_media)).await?;
    let (tools, constraint) = resolve_openai_constraint(
        std::mem::take(&mut req.tools),
        req.tool_choice.as_ref(),
        req.parallel_tool_calls,
        req.response_format.as_ref(),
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
    let completion_id = format!("chatcmpl-oxil-{}", req_id.0);
    let created = unix_timestamp_secs();
    let cancel = CancellationToken::new();

    let (enable_thinking, req_effort) = req.resolve_reasoning_controls();
    let effort = state.defaults.resolve_effort(enable_thinking, req_effort);
    let preserve_thinking = req.resolve_preserve_thinking();
    let presence_penalty = req.resolve_presence_penalty();
    let max_tokens = req.effective_max_tokens();
    let stop_sequences = match req.stop {
        Some(StopParam::Single(s)) => vec![s],
        Some(StopParam::List(v)) => v,
        None => Vec::new(),
    };
    let sampling = state.defaults.resolve_sampling(
        effort,
        req.temperature,
        req.top_p,
        req.top_k,
        req.seed,
        presence_penalty,
        stop_sequences,
    );
    let rx = engine
        .submit_chat_async(ChatInferenceRequest {
            id: req_id,
            messages,
            tools,
            reasoning_effort: effort,
            preserve_thinking,
            max_tokens,
            sampling,
            constraint,
            cancel: cancel.clone(),
        })
        .await
        .map_err(ApiError)?;

    if req.stream {
        Ok(build_sse_response(
            rx,
            cancel,
            completion_id,
            created,
            model_name,
        ))
    } else {
        collect_json_response(rx, completion_id, created, model_name).await
    }
}

pub(crate) fn convert_messages(msgs: &[OpenAiMessage]) -> Result<Vec<ChatMessage>, ApiError> {
    let mut out = Vec::with_capacity(msgs.len());
    for m in msgs {
        let role = match m.role.as_str() {
            "system" => ChatRole::System,
            "developer" => ChatRole::Developer,
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            "tool" | "function" => ChatRole::Tool,
            other => {
                return Err(ApiError(EngineError::InvalidRequest(format!(
                    "unsupported chat role: {other}"
                ))));
            }
        };
        let mut thinking_acc = String::new();
        let (content, parts) = match m.content.as_ref() {
            Some(OpenAiContent::Text(s)) => (s.clone(), Vec::new()),
            Some(OpenAiContent::Parts(raw_parts)) => {
                let mut structured = Vec::with_capacity(raw_parts.len());
                let mut has_media = false;
                let mut text_acc = String::new();
                for p in raw_parts {
                    if p.kind == "thinking" || p.thinking.is_some() {
                        if let Some(th) = p.thinking.as_ref() {
                            extract_mistral_thinking_value(th, &mut thinking_acc);
                        } else if let Some(tx) = p.text.as_deref() {
                            thinking_acc.push_str(tx);
                        }
                    } else if let Some(url) = p
                        .image_url
                        .as_ref()
                        .map(super::schema::OpenAiMediaUrl::as_str)
                        .or(p.image.as_deref())
                    {
                        has_media = true;
                        structured.push(ContentPart::Media(MediaInput {
                            kind: MediaKind::Image,
                            source: url.to_owned(),
                        }));
                    } else if let Some(url) = p
                        .video_url
                        .as_ref()
                        .map(super::schema::OpenAiMediaUrl::as_str)
                        .or(p.video.as_deref())
                    {
                        has_media = true;
                        structured.push(ContentPart::Media(MediaInput {
                            kind: MediaKind::Video,
                            source: url.to_owned(),
                        }));
                    } else if let Some(aud) = p.input_audio.as_ref() {
                        has_media = true;
                        let src = if aud.data.trim().starts_with("data:") {
                            aud.data.clone()
                        } else {
                            let fmt = aud.format.trim().to_ascii_lowercase();
                            let mime = match fmt.as_str() {
                                "mp3" | "mpeg" => "audio/mpeg",
                                "m4a" | "mp4" | "aac" => "audio/mp4",
                                "flac" => "audio/flac",
                                "ogg" | "opus" => "audio/ogg",
                                _ => "audio/wav",
                            };
                            format!("data:{mime};base64,{}", aud.data)
                        };
                        structured.push(ContentPart::Media(MediaInput {
                            kind: MediaKind::Audio,
                            source: src,
                        }));
                    } else if let Some(url) = p
                        .audio_url
                        .as_ref()
                        .map(super::schema::OpenAiMediaUrl::as_str)
                        .or(p.audio.as_deref())
                    {
                        has_media = true;
                        structured.push(ContentPart::Media(MediaInput {
                            kind: MediaKind::Audio,
                            source: url.to_owned(),
                        }));
                    } else if let Some(tx) = p.text.as_deref() {
                        text_acc.push_str(tx);
                        structured.push(ContentPart::Text(tx.to_owned()));
                    }
                }
                if has_media {
                    (String::new(), structured)
                } else {
                    (text_acc, Vec::new())
                }
            }
            None => (String::new(), Vec::new()),
        };
        let mut tool_calls: Vec<ChatToolCall> = m
            .tool_calls
            .iter()
            .map(|tc| ChatToolCall {
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                arguments: tc.function.arguments.clone(),
            })
            .collect();
        if tool_calls.is_empty()
            && let Some(fc) = m.function_call.as_ref()
        {
            tool_calls.push(ChatToolCall {
                id: String::new(),
                name: fc.name.clone(),
                arguments: fc.arguments.clone(),
            });
        }
        out.push(ChatMessage {
            role,
            content,
            parts,
            reasoning_content: m
                .reasoning_content
                .clone()
                .or_else(|| m.reasoning.clone())
                .or_else(|| (!thinking_acc.is_empty()).then_some(thinking_acc)),
            tool_calls,
            tool_call_id: m.tool_call_id.clone(),
        });
    }
    Ok(out)
}

/// Extracts plain reasoning text from Mistral SDK / Mistral Vibe `{"type":"thinking","thinking":...}`
/// blocks (supporting both nested `[{"type":"text","text":"..."}]` arrays and flat strings).
fn extract_mistral_thinking_value(val: &serde_json::Value, out: &mut String) {
    match val {
        serde_json::Value::String(s) => out.push_str(s),
        serde_json::Value::Array(items) => {
            for item in items {
                match item {
                    serde_json::Value::String(s) => out.push_str(s),
                    serde_json::Value::Object(obj) => {
                        if let Some(t) = obj.get("text").and_then(serde_json::Value::as_str) {
                            out.push_str(t);
                        }
                    }
                    _ => {}
                }
            }
        }
        serde_json::Value::Object(obj) => {
            if let Some(t) = obj.get("text").and_then(serde_json::Value::as_str) {
                out.push_str(t);
            }
        }
        _ => {}
    }
}

/// Rejects image/video attachments with a clear HTTP 400 when the active model has no vision tower
/// (`vision_loaded: false`), instead of silently omitting frames (Issue #72).
pub(crate) fn reject_unsupported_visual_media(
    messages: &[ChatMessage],
    model_id: &str,
    arch: &str,
) -> Result<(), ApiError> {
    let has_visual = messages.iter().any(|m| {
        m.parts.iter().any(|p| {
            matches!(
                p,
                ContentPart::Media(media)
                    if matches!(media.kind, MediaKind::Image | MediaKind::Video)
            )
        })
    });
    if has_visual {
        return Err(ApiError(EngineError::InvalidRequest(format!(
            "Model `{model_id}` (architecture `{arch}`) does not have a vision encoder loaded \
             (`vision_loaded: false`) and cannot process image/video inputs yet. Text and tool \
             calling are supported; for vision on Apple Silicon use Mistral 5 (with \
             `Mistral5-Vision-FP8`) or Qwen4."
        ))));
    }
    Ok(())
}

/// Runs local video audio-demux/ASR and optional keyframe expansion on a blocking worker when any
/// message contains `Video` or `Audio` attachments (zero overhead for text/image-only turns).
pub(crate) async fn enrich_messages_async(
    messages: Vec<ChatMessage>,
    opts: AudioEnrichOptions,
) -> Result<Vec<ChatMessage>, ApiError> {
    if !has_audio_or_video(&messages) {
        return Ok(messages);
    }
    tokio::task::spawn_blocking(move || enrich_media_messages(messages, opts))
        .await
        .map_err(|e| {
            ApiError(EngineError::Model(
                oxil_models::ModelError::UnsupportedFormat(e.to_string()),
            ))
        })?
        .map_err(|e| match e {
            oxil_models::ModelError::InvalidShape(msg) => {
                ApiError(EngineError::InvalidRequest(msg))
            }
            other => ApiError(EngineError::Model(other)),
        })
}

const fn openai_finish_reason(reason: &FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop | FinishReason::StopSequence(_) => "stop",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Length => "length",
    }
}

const fn build_usage(u: UsageStats) -> OpenAiUsage {
    OpenAiUsage {
        prompt_tokens: u.prompt_tokens,
        completion_tokens: u.completion_tokens,
        total_tokens: u.prompt_tokens + u.completion_tokens,
        prompt_tokens_details: PromptTokensDetails {
            cached_tokens: u.cached_tokens,
        },
    }
}

async fn collect_json_response(
    mut rx: mpsc::UnboundedReceiver<GenerationEvent>,
    id: String,
    created: u64,
    model: String,
) -> Result<Response, ApiError> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls = Vec::new();
    let mut finish_reason = FinishReason::Length;
    let mut usage = UsageStats::default();
    let mut metrics = oxil_engine::InferenceMetrics::default();

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerationEvent::Delta {
                content: c,
                reasoning: r,
            } => {
                crate::health_diag::record_live_token(1);
                content.push_str(&c);
                reasoning.push_str(&r);
            }
            GenerationEvent::ToolCall(tc) => {
                tool_calls.push(OpenAiToolCallOut {
                    id: tc.id,
                    kind: "function",
                    function: OpenAiFunctionCallOut {
                        name: tc.name,
                        arguments: tc.arguments_json,
                    },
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

    let content_opt = if content.is_empty() && !tool_calls.is_empty() {
        None
    } else {
        Some(content)
    };
    let body = ChatCompletionResponse {
        id,
        object: "chat.completion",
        created,
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: AssistantMessageOut {
                role: "assistant",
                content: content_opt,
                reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                tool_calls,
            },
            finish_reason: openai_finish_reason(&finish_reason),
        }],
        usage: build_usage(usage),
        x_oxil: OxilMetricsJson::from(metrics),
    };
    Ok(Json(body).into_response())
}

#[allow(clippy::too_many_lines)]
fn build_sse_response(
    mut rx: mpsc::UnboundedReceiver<GenerationEvent>,
    cancel: CancellationToken,
    id: String,
    created: u64,
    model: String,
) -> Response {
    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();

    tokio::spawn(async move {
        let mut sent_role = false;
        let mut tc_index = 0usize;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Delta { content, reasoning } => {
                    crate::health_diag::record_live_token(1);
                    let role = if sent_role {
                        None
                    } else {
                        sent_role = true;
                        Some("assistant")
                    };
                    let chunk = ChatChunkResponse {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role,
                                content: (!content.is_empty()).then_some(content),
                                reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                        x_oxil: None,
                    };
                    if let Ok(json) = serde_json::to_string(&chunk)
                        && sse_tx.send(Ok(Event::default().data(json))).is_err()
                    {
                        break;
                    }
                }
                GenerationEvent::ToolCall(tc) => {
                    let role = if sent_role {
                        None
                    } else {
                        sent_role = true;
                        Some("assistant")
                    };
                    let chunk = ChatChunkResponse {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role,
                                content: None,
                                reasoning_content: None,
                                tool_calls: Some(vec![OpenAiToolCallDelta {
                                    index: tc_index,
                                    id: tc.id,
                                    kind: "function",
                                    function: OpenAiFunctionCallOut {
                                        name: tc.name,
                                        arguments: tc.arguments_json,
                                    },
                                }]),
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                        x_oxil: None,
                    };
                    tc_index += 1;
                    if let Ok(json) = serde_json::to_string(&chunk)
                        && sse_tx.send(Ok(Event::default().data(json))).is_err()
                    {
                        break;
                    }
                }
                GenerationEvent::Finished {
                    finish_reason,
                    usage,
                    metrics,
                } => {
                    let final_chunk = ChatChunkResponse {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model.clone(),
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatDelta {
                                role: (!sent_role).then_some("assistant"),
                                content: None,
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: Some(openai_finish_reason(&finish_reason)),
                        }],
                        usage: Some(build_usage(usage)),
                        x_oxil: Some(OxilMetricsJson::from(metrics)),
                    };
                    if let Ok(json) = serde_json::to_string(&final_chunk) {
                        let _ = sse_tx.send(Ok(Event::default().data(json)));
                    }
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    break;
                }
                GenerationEvent::Error(err) => {
                    let payload = serde_json::json!({ "error": { "message": err.to_string() } });
                    let _ = sse_tx.send(Ok(Event::default().data(payload.to_string())));
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                    break;
                }
            }
        }
    });

    Sse::new(CancelOnDropSseStream::new(sse_rx, cancel))
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::convert_messages;
    use crate::schema::OpenAiMessage;

    #[test]
    fn converts_mistral_vibe_thinking_content_blocks_to_reasoning_content() {
        let raw = json!([
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": [
                            {"type": "text", "text": "Inspect Cargo.toml first."}
                        ]
                    },
                    {
                        "type": "text",
                        "text": "Checking workspace manifest."
                    }
                ]
            }
        ]);
        let msgs: Vec<OpenAiMessage> = serde_json::from_value(raw).unwrap_or_default();
        let converted = convert_messages(&msgs).unwrap_or_default();
        assert_eq!(converted.len(), 1);
        assert_eq!(
            converted[0].reasoning_content.as_deref(),
            Some("Inspect Cargo.toml first.")
        );
        assert_eq!(converted[0].content, "Checking workspace manifest.");
    }

    #[test]
    fn rejects_image_and_video_when_model_has_no_vision_encoder() {
        let raw = json!([
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]
            }
        ]);
        let msgs: Vec<OpenAiMessage> = serde_json::from_value(raw).unwrap_or_default();
        let converted = convert_messages(&msgs).unwrap_or_default();
        let err = super::reject_unsupported_visual_media(
            &converted,
            "Muse-Glimmer-1.5-30B-MLX-4bit",
            "muse_glimmer",
        );
        assert!(err.is_err());

        let text_raw = json!([{"role": "user", "content": "hello"}]);
        let text_msgs: Vec<OpenAiMessage> = serde_json::from_value(text_raw).unwrap_or_default();
        let text_conv = convert_messages(&text_msgs).unwrap_or_default();
        assert!(
            super::reject_unsupported_visual_media(
                &text_conv,
                "Muse-Glimmer-1.5-30B-MLX-4bit",
                "muse_glimmer",
            )
            .is_ok()
        );
    }
}
