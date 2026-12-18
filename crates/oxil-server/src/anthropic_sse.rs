//! Anthropic Messages API Server-Sent Events (`SSE`) streaming encoder (`thinking`, `text`,
//! `tool_use` + `input_json_delta`, `message_delta`, and `message_stop`).

use std::convert::Infallible;

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use oxil_engine::{FinishReason, GenerationEvent};
use oxil_models::ParsedToolCall;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::sse::{CancelOnDropSseStream, OxilMetricsJson};

pub(crate) fn anthropic_stop_reason(reason: &FinishReason) -> (&'static str, Option<String>) {
    match reason {
        FinishReason::Stop => ("end_turn", None),
        FinishReason::ToolCalls => ("tool_use", None),
        FinishReason::Length => ("max_tokens", None),
        FinishReason::StopSequence(seq) => ("stop_sequence", Some(seq.clone())),
    }
}

#[allow(clippy::too_many_lines)]
pub(crate) fn build_anthropic_sse(
    mut rx: mpsc::UnboundedReceiver<GenerationEvent>,
    cancel: CancellationToken,
    id: String,
    model: String,
) -> Response {
    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();

    tokio::spawn(async move {
        let start = serde_json::json!({
            "type": "message_start",
            "message": {
                "id": id, "type": "message", "role": "assistant", "model": model,
                "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {
                    "input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 0
                }
            }
        });
        if !send_evt(&sse_tx, "message_start", &start) {
            return;
        }
        let mut active: Option<(usize, &'static str)> = None;
        let mut next_idx = 0usize;

        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Delta { content, reasoning } => {
                    if !reasoning.is_empty()
                        && !emit_text_delta(
                            &sse_tx,
                            &mut active,
                            &mut next_idx,
                            "thinking",
                            "thinking_delta",
                            "thinking",
                            &reasoning,
                        )
                    {
                        break;
                    }
                    if !content.is_empty()
                        && !emit_text_delta(
                            &sse_tx,
                            &mut active,
                            &mut next_idx,
                            "text",
                            "text_delta",
                            "text",
                            &content,
                        )
                    {
                        break;
                    }
                }
                GenerationEvent::ToolCall(tc) => {
                    if !emit_tool_use_block(&sse_tx, &mut active, &mut next_idx, &tc) {
                        break;
                    }
                }
                GenerationEvent::Finished {
                    finish_reason,
                    usage,
                    metrics,
                } => {
                    close_active_block(&sse_tx, &mut active);
                    let (stop_reason, stop_sequence) = anthropic_stop_reason(&finish_reason);
                    let cached_input = usage.cached_tokens.min(usage.prompt_tokens);
                    let uncached_input = usage.prompt_tokens.saturating_sub(cached_input);
                    let _ = send_evt(
                        &sse_tx,
                        "message_delta",
                        &serde_json::json!({
                            "type": "message_delta",
                            "delta": { "stop_reason": stop_reason, "stop_sequence": stop_sequence },
                            "usage": {
                                "input_tokens": uncached_input,
                                "cache_creation_input_tokens": 0,
                                "cache_read_input_tokens": cached_input,
                                "output_tokens": usage.completion_tokens
                            },
                            "x_oxil": OxilMetricsJson::from(metrics)
                        }),
                    );
                    let _ = send_evt(
                        &sse_tx,
                        "message_stop",
                        &serde_json::json!({ "type": "message_stop" }),
                    );
                    break;
                }
                GenerationEvent::Error(err) => {
                    let _ = send_evt(
                        &sse_tx,
                        "error",
                        &serde_json::json!({
                            "type": "error",
                            "error": { "type": "api_error", "message": err.to_string() }
                        }),
                    );
                    break;
                }
            }
        }
    });

    Sse::new(CancelOnDropSseStream::new(sse_rx, cancel))
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn send_evt(
    tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    name: &str,
    payload: &serde_json::Value,
) -> bool {
    tx.send(Ok(Event::default().event(name).data(payload.to_string())))
        .is_ok()
}

fn close_active_block(
    tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    active: &mut Option<(usize, &'static str)>,
) -> bool {
    if let Some((prev_i, kind)) = active.take() {
        if kind == "thinking"
            && !send_evt(
                tx,
                "content_block_delta",
                &serde_json::json!({
                    "type": "content_block_delta",
                    "index": prev_i,
                    "delta": { "type": "signature_delta", "signature": "" }
                }),
            )
        {
            return false;
        }
        return send_evt(
            tx,
            "content_block_stop",
            &serde_json::json!({ "type": "content_block_stop", "index": prev_i }),
        );
    }
    true
}

fn emit_tool_use_block(
    tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    active: &mut Option<(usize, &'static str)>,
    next_idx: &mut usize,
    tc: &ParsedToolCall,
) -> bool {
    if !close_active_block(tx, active) {
        return false;
    }
    let idx = *next_idx;
    *next_idx += 1;
    let start = serde_json::json!({
        "type": "content_block_start",
        "index": idx,
        "content_block": { "type": "tool_use", "id": tc.id, "name": tc.name, "input": {} }
    });
    let delta = serde_json::json!({
        "type": "content_block_delta",
        "index": idx,
        "delta": { "type": "input_json_delta", "partial_json": tc.arguments_json }
    });
    let stop = serde_json::json!({ "type": "content_block_stop", "index": idx });
    send_evt(tx, "content_block_start", &start)
        && send_evt(tx, "content_block_delta", &delta)
        && send_evt(tx, "content_block_stop", &stop)
}

fn emit_text_delta(
    tx: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    active: &mut Option<(usize, &'static str)>,
    next_idx: &mut usize,
    block_type: &'static str,
    delta_type: &'static str,
    field: &'static str,
    text: &str,
) -> bool {
    let idx = match *active {
        Some((i, kind)) if kind == block_type => i,
        _ => {
            if !close_active_block(tx, active) {
                return false;
            }
            let i = *next_idx;
            *next_idx += 1;
            let start = if block_type == "thinking" {
                serde_json::json!({
                    "type": "content_block_start", "index": i,
                    "content_block": { "type": "thinking", "thinking": "", "signature": "" }
                })
            } else {
                serde_json::json!({
                    "type": "content_block_start", "index": i,
                    "content_block": { "type": "text", "text": "" }
                })
            };
            if !send_evt(tx, "content_block_start", &start) {
                return false;
            }
            *active = Some((i, block_type));
            i
        }
    };
    send_evt(
        tx,
        "content_block_delta",
        &serde_json::json!({
            "type": "content_block_delta", "index": idx,
            "delta": { "type": delta_type, field: text }
        }),
    )
}

#[cfg(test)]
mod tests {
    use oxil_engine::{FinishReason, GenerationEvent, InferenceMetrics, UsageStats};
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    use super::build_anthropic_sse;

    #[tokio::test]
    async fn anthropic_sse_emits_thinking_signature_delta_before_text() {
        let (tx, rx) = mpsc::unbounded_channel();
        let _ = tx.send(GenerationEvent::Delta {
            content: String::new(),
            reasoning: "step 1".to_owned(),
        });
        let _ = tx.send(GenerationEvent::Delta {
            content: "answer".to_owned(),
            reasoning: String::new(),
        });
        let _ = tx.send(GenerationEvent::Finished {
            finish_reason: FinishReason::Stop,
            usage: UsageStats {
                prompt_tokens: 10,
                cached_tokens: 0,
                completion_tokens: 4,
            },
            metrics: InferenceMetrics::default(),
        });
        drop(tx);

        let resp = build_anthropic_sse(
            rx,
            CancellationToken::new(),
            "msg_1".to_owned(),
            "qwen4".to_owned(),
        );
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 64)
            .await
            .unwrap_or_default();
        let body = String::from_utf8_lossy(&bytes);
        let events: Vec<serde_json::Value> = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|raw| serde_json::from_str(raw).ok())
            .collect();
        let pos = |pred: &dyn Fn(&serde_json::Value) -> bool| events.iter().position(pred);
        let p_start = pos(&|e| {
            e["type"] == "content_block_start"
                && e["content_block"]["type"] == "thinking"
                && e["content_block"]["signature"] == ""
        });
        let p_think = pos(&|e| {
            e["type"] == "content_block_delta"
                && e["delta"]["type"] == "thinking_delta"
                && e["delta"]["thinking"] == "step 1"
        });
        let p_sig = pos(&|e| {
            e["type"] == "content_block_delta"
                && e["delta"]["type"] == "signature_delta"
                && e["delta"]["signature"] == ""
        });
        let p_stop = pos(&|e| e["type"] == "content_block_stop" && e["index"] == 0);
        let p_text = pos(&|e| {
            e["type"] == "content_block_delta"
                && e["delta"]["type"] == "text_delta"
                && e["delta"]["text"] == "answer"
        });
        assert!(p_start.is_some());
        assert!(p_think > p_start);
        assert!(p_sig > p_think);
        assert!(p_stop > p_sig);
        assert!(p_text > p_stop);
    }
}
