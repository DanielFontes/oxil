//! Streaming SSE adapter translating `OpenAI` `/v1/chat/completions` chunks into
//! `OpenAI` Responses API (`POST /v1/responses`) Server-Sent Events with monotonic
//! `sequence_number`s, reasoning items, text deltas, tool calls, and drop-cancellation.

use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};

use axum::body::Body;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_core::Stream;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::responses::build_responses_usage;
use crate::sse::{CancelOnDropSseStream, next_request_id, unix_timestamp_secs};

struct PendingToolCall {
    item_id: String,
    call_id: String,
    name: String,
    arguments: String,
    output_index: usize,
    opened: bool,
}

#[allow(clippy::struct_excessive_bools)]
struct ResponsesSseState {
    resp_id: String,
    created_at: u64,
    model: String,
    seq: u64,
    started: bool,
    reasoning_id: String,
    reasoning_opened: bool,
    reasoning_closed: bool,
    reasoning_idx: usize,
    reasoning_acc: String,
    msg_id: String,
    msg_opened: bool,
    msg_closed: bool,
    msg_idx: usize,
    text_acc: String,
    next_output_index: usize,
    tool_calls: Vec<PendingToolCall>,
    finish_reason: Option<String>,
    usage: Option<Value>,
    x_oxil: Option<Value>,
    tx: mpsc::UnboundedSender<Result<Event, Infallible>>,
}

impl ResponsesSseState {
    fn new(tx: mpsc::UnboundedSender<Result<Event, Infallible>>) -> Self {
        let id_num = next_request_id().0;
        Self {
            resp_id: format!("resp_oxil_{id_num}"),
            created_at: unix_timestamp_secs(),
            model: String::new(),
            seq: 0,
            started: false,
            reasoning_id: format!("rs_oxil_{id_num}"),
            reasoning_opened: false,
            reasoning_closed: false,
            reasoning_idx: 0,
            reasoning_acc: String::new(),
            msg_id: format!("msg_oxil_{id_num}"),
            msg_opened: false,
            msg_closed: false,
            msg_idx: 0,
            text_acc: String::new(),
            next_output_index: 0,
            tool_calls: Vec::new(),
            finish_reason: None,
            usage: None,
            x_oxil: None,
            tx,
        }
    }

    fn emit(&mut self, event_name: &str, mut payload: Value) -> bool {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("type".to_owned(), Value::String(event_name.to_owned()));
            obj.insert("sequence_number".to_owned(), json!(self.seq));
            self.seq += 1;
        }
        let Ok(data) = serde_json::to_string(&payload) else {
            return true;
        };
        self.tx
            .send(Ok(Event::default().event(event_name).data(data)))
            .is_ok()
    }

    fn ensure_started(&mut self) -> bool {
        if self.started {
            return true;
        }
        self.started = true;
        let base = json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "in_progress",
            "model": self.model,
            "output": [],
            "error": null,
            "incomplete_details": null,
        });
        self.emit("response.created", json!({ "response": base }))
            && self.emit("response.in_progress", json!({ "response": base }))
    }

    fn push_reasoning(&mut self, delta: &str) -> bool {
        if delta.is_empty() {
            return true;
        }
        if !self.ensure_started() {
            return false;
        }
        if !self.reasoning_opened {
            self.reasoning_opened = true;
            self.reasoning_idx = self.next_output_index;
            self.next_output_index += 1;
            let item = json!({
                "id": self.reasoning_id,
                "type": "reasoning",
                "status": "in_progress",
                "summary": [],
                "content": [],
            });
            if !self.emit(
                "response.output_item.added",
                json!({ "output_index": self.reasoning_idx, "item": item }),
            ) {
                return false;
            }
        }
        self.reasoning_acc.push_str(delta);
        self.emit(
            "response.reasoning_text.delta",
            json!({
                "item_id": self.reasoning_id,
                "output_index": self.reasoning_idx,
                "content_index": 0,
                "delta": delta,
            }),
        )
    }

    fn close_reasoning(&mut self) -> bool {
        if !self.reasoning_opened || self.reasoning_closed {
            return true;
        }
        self.reasoning_closed = true;
        let item = json!({
            "id": self.reasoning_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{ "type": "summary_text", "text": self.reasoning_acc }],
            "content": [{ "type": "reasoning_text", "text": self.reasoning_acc }],
        });
        self.emit(
            "response.reasoning_text.done",
            json!({
                "item_id": self.reasoning_id,
                "output_index": self.reasoning_idx,
                "content_index": 0,
                "text": self.reasoning_acc,
            }),
        ) && self.emit(
            "response.output_item.done",
            json!({ "output_index": self.reasoning_idx, "item": item }),
        )
    }

    fn push_text(&mut self, delta: &str) -> bool {
        if delta.is_empty() {
            return true;
        }
        if !self.ensure_started() || !self.close_reasoning() {
            return false;
        }
        if !self.msg_opened {
            self.msg_opened = true;
            self.msg_idx = self.next_output_index;
            self.next_output_index += 1;
            let item = json!({
                "id": self.msg_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            });
            let part = json!({ "type": "output_text", "text": "", "annotations": [] });
            if !self.emit(
                "response.output_item.added",
                json!({ "output_index": self.msg_idx, "item": item }),
            ) || !self.emit(
                "response.content_part.added",
                json!({
                    "item_id": self.msg_id,
                    "output_index": self.msg_idx,
                    "content_index": 0,
                    "part": part,
                }),
            ) {
                return false;
            }
        }
        self.text_acc.push_str(delta);
        self.emit(
            "response.output_text.delta",
            json!({
                "item_id": self.msg_id,
                "output_index": self.msg_idx,
                "content_index": 0,
                "delta": delta,
            }),
        )
    }

    fn close_message(&mut self) -> bool {
        if !self.msg_opened || self.msg_closed {
            return true;
        }
        self.msg_closed = true;
        let part = json!({ "type": "output_text", "text": self.text_acc, "annotations": [] });
        let item = json!({
            "id": self.msg_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [part.clone()],
        });
        self.emit(
            "response.output_text.done",
            json!({
                "item_id": self.msg_id,
                "output_index": self.msg_idx,
                "content_index": 0,
                "text": self.text_acc,
            }),
        ) && self.emit(
            "response.content_part.done",
            json!({
                "item_id": self.msg_id,
                "output_index": self.msg_idx,
                "content_index": 0,
                "part": part,
            }),
        ) && self.emit(
            "response.output_item.done",
            json!({ "output_index": self.msg_idx, "item": item }),
        )
    }

    fn push_tool_delta(&mut self, tc: &Value) -> bool {
        if !self.ensure_started() || !self.close_reasoning() || !self.close_message() {
            return false;
        }
        let idx = tc
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(self.tool_calls.len());
        while self.tool_calls.len() <= idx {
            let n = self.tool_calls.len();
            let oi = self.next_output_index;
            self.next_output_index += 1;
            self.tool_calls.push(PendingToolCall {
                item_id: format!("fc_{}_{n}", self.resp_id),
                call_id: format!("call_{}_{n}", self.resp_id),
                name: String::new(),
                arguments: String::new(),
                output_index: oi,
                opened: false,
            });
        }
        if let Some(id) = tc.get("id").and_then(Value::as_str)
            && !id.is_empty()
        {
            id.clone_into(&mut self.tool_calls[idx].call_id);
        }
        if let Some(name) = tc.pointer("/function/name").and_then(Value::as_str)
            && !name.is_empty()
        {
            self.tool_calls[idx].name.push_str(name);
        }
        let arg_delta = tc
            .pointer("/function/arguments")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        if !self.tool_calls[idx].opened {
            self.tool_calls[idx].opened = true;
            let item = json!({
                "id": self.tool_calls[idx].item_id,
                "type": "function_call",
                "status": "in_progress",
                "call_id": self.tool_calls[idx].call_id,
                "name": self.tool_calls[idx].name,
                "arguments": "",
            });
            let oi = self.tool_calls[idx].output_index;
            if !self.emit(
                "response.output_item.added",
                json!({ "output_index": oi, "item": item }),
            ) {
                return false;
            }
        }
        if !arg_delta.is_empty() {
            self.tool_calls[idx].arguments.push_str(&arg_delta);
            let item_id = self.tool_calls[idx].item_id.clone();
            let oi = self.tool_calls[idx].output_index;
            return self.emit(
                "response.function_call_arguments.delta",
                json!({ "item_id": item_id, "output_index": oi, "delta": arg_delta }),
            );
        }
        true
    }

    fn ingest_chunk(&mut self, chunk: &Value) -> bool {
        if self.model.is_empty()
            && let Some(m) = chunk.get("model").and_then(Value::as_str)
        {
            m.clone_into(&mut self.model);
        }
        if let Some(c) = chunk.get("created").and_then(Value::as_u64)
            && !self.started
        {
            self.created_at = c;
        }
        if let Some(u) = chunk.get("usage")
            && !u.is_null()
        {
            self.usage = Some(build_responses_usage(u));
        }
        if let Some(xo) = chunk.get("x_oxil")
            && !xo.is_null()
        {
            self.x_oxil = Some(xo.clone());
        }
        if let Some(err) = chunk.get("error")
            && !err.is_null()
        {
            self.emit_failed(err);
            return false;
        }
        if let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish_reason = Some(fr.to_owned());
            }
            if let Some(delta) = choice.get("delta") {
                if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str)
                    && !self.push_reasoning(r)
                {
                    return false;
                }
                if let Some(c) = delta.get("content").and_then(Value::as_str)
                    && !self.push_text(c)
                {
                    return false;
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        if !self.push_tool_delta(tc) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    fn finish(mut self) {
        if !self.ensure_started() || !self.close_reasoning() || !self.close_message() {
            return;
        }
        let mut output_items = Vec::new();
        if self.reasoning_opened {
            output_items.push(json!({
                "id": self.reasoning_id,
                "type": "reasoning",
                "status": "completed",
                "summary": [{ "type": "summary_text", "text": self.reasoning_acc }],
                "content": [{ "type": "reasoning_text", "text": self.reasoning_acc }],
            }));
        }
        if self.msg_opened {
            output_items.push(json!({
                "id": self.msg_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": self.text_acc, "annotations": [] }],
            }));
        }
        let calls = std::mem::take(&mut self.tool_calls);
        for tc in calls {
            let item = json!({
                "id": tc.item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": tc.call_id,
                "name": tc.name,
                "arguments": tc.arguments,
            });
            let _ = self.emit(
                "response.function_call_arguments.done",
                json!({
                    "item_id": tc.item_id,
                    "output_index": tc.output_index,
                    "name": tc.name,
                    "arguments": tc.arguments,
                }),
            );
            let _ = self.emit(
                "response.output_item.done",
                json!({ "output_index": tc.output_index, "item": item }),
            );
            output_items.push(item);
        }
        let is_incomplete = self.finish_reason.as_deref() == Some("length");
        let status = if is_incomplete {
            "incomplete"
        } else {
            "completed"
        };
        let mut resp = json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "model": self.model,
            "output": output_items,
            "output_text": self.text_acc,
            "error": null,
            "incomplete_details": if is_incomplete {
                json!({ "reason": "max_output_tokens" })
            } else {
                Value::Null
            },
            "usage": self.usage.take().unwrap_or_else(|| json!({
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_tokens_details": { "cached_tokens": 0 },
                "output_tokens_details": { "reasoning_tokens": 0 },
            })),
        });
        if let (Some(xo), Some(obj)) = (self.x_oxil.take(), resp.as_object_mut()) {
            obj.insert("x_oxil".to_owned(), xo);
        }
        let terminal = if is_incomplete {
            "response.incomplete"
        } else {
            "response.completed"
        };
        let _ = self.emit(terminal, json!({ "response": resp }));
    }

    fn emit_failed(&mut self, err: &Value) {
        if !self.ensure_started() {
            return;
        }
        let code = err
            .get("code")
            .and_then(Value::as_str)
            .or_else(|| err.get("type").and_then(Value::as_str))
            .unwrap_or("server_error");
        let message = err
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| err.as_str())
            .unwrap_or("upstream stream error");
        let mut output_items = Vec::new();
        if self.reasoning_opened {
            output_items.push(json!({
                "id": self.reasoning_id,
                "type": "reasoning",
                "status": if self.reasoning_closed { "completed" } else { "incomplete" },
                "summary": [{ "type": "summary_text", "text": self.reasoning_acc }],
                "content": [{ "type": "reasoning_text", "text": self.reasoning_acc }],
            }));
        }
        if self.msg_opened {
            output_items.push(json!({
                "id": self.msg_id,
                "type": "message",
                "status": if self.msg_closed { "completed" } else { "incomplete" },
                "role": "assistant",
                "content": [{ "type": "output_text", "text": self.text_acc, "annotations": [] }],
            }));
        }
        for tc in &self.tool_calls {
            if !tc.opened {
                continue;
            }
            output_items.push(json!({
                "id": tc.item_id,
                "type": "function_call",
                "status": "incomplete",
                "call_id": tc.call_id,
                "name": tc.name,
                "arguments": tc.arguments,
            }));
        }
        let mut resp = json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "failed",
            "model": self.model,
            "output": output_items,
            "output_text": self.text_acc,
            "error": { "code": code, "message": message },
            "incomplete_details": null,
            "usage": self.usage.take().unwrap_or_else(|| json!({
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_tokens_details": { "cached_tokens": 0 },
                "output_tokens_details": { "reasoning_tokens": 0 },
            })),
        });
        if let (Some(xo), Some(obj)) = (self.x_oxil.take(), resp.as_object_mut()) {
            obj.insert("x_oxil".to_owned(), xo);
        }
        let _ = self.emit("response.failed", json!({ "response": resp }));
    }
}

/// Adapts a streaming `/v1/chat/completions` SSE body into an `OpenAI` Responses API SSE response.
pub(crate) fn adapt_chat_sse_to_responses_sse(body: Body) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let cancel = CancellationToken::new();
    let cancel_bg = cancel.clone();

    tokio::spawn(async move {
        let mut state = ResponsesSseState::new(tx);
        let mut stream = body.into_data_stream();
        let mut buf = String::new();
        while let Some(chunk_res) = tokio::select! {
            () = cancel_bg.cancelled() => None,
            next = next_body_chunk(&mut stream) => next,
        } {
            let bytes = match chunk_res {
                Ok(b) => b,
                Err(e) => {
                    state.emit_failed(&json!({
                        "type": "server_error",
                        "message": format!("upstream stream read failed: {e}"),
                    }));
                    return;
                }
            };
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim_end_matches('\r').to_owned();
                buf.drain(..=nl);
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let trimmed = data.trim();
                if trimmed.is_empty() || trimmed == "[DONE]" {
                    continue;
                }
                if let Ok(val) = serde_json::from_str::<Value>(trimmed)
                    && !state.ingest_chunk(&val)
                {
                    return;
                }
            }
        }
        if !cancel_bg.is_cancelled() {
            state.finish();
        }
    });

    Sse::new(CancelOnDropSseStream::new(rx, cancel))
        .keep_alive(KeepAlive::default())
        .into_response()
}

struct NextChunk<'a, S>(&'a mut S);

impl<S: Stream + Unpin> std::future::Future for NextChunk<'_, S> {
    type Output = Option<S::Item>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut *self.0).poll_next(cx)
    }
}

fn next_body_chunk<S: Stream + Unpin>(stream: &mut S) -> NextChunk<'_, S> {
    NextChunk(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn adapts_chat_sse_stream_to_responses_sse_events() -> Result<(), String> {
        let chunks = concat!(
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"Mistral-5-OXIL-Lite\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"17*23\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"Mistral-5-OXIL-Lite\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"391\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"Mistral-5-OXIL-Lite\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"submit\",\"arguments\":\"{\\\"x\\\":391}\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"Mistral-5-OXIL-Lite\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15,\"prompt_tokens_details\":{\"cached_tokens\":4}}}\n\n",
            "data: [DONE]\n\n"
        );
        let resp = adapt_chat_sse_to_responses_sse(Body::from(chunks));
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .map_err(|e| e.to_string())?;
        let text = String::from_utf8(bytes.to_vec()).map_err(|e| e.to_string())?;
        assert!(text.contains("event: response.created"));
        assert!(text.contains("event: response.in_progress"));
        assert!(text.contains("event: response.reasoning_text.delta"));
        assert!(text.contains("event: response.output_text.delta"));
        assert!(text.contains("event: response.function_call_arguments.delta"));
        assert!(text.contains("event: response.completed"));
        assert!(text.contains("\"output_text\":\"391\""));
        assert!(text.contains("\"cached_tokens\":4"));
        Ok(())
    }

    #[tokio::test]
    async fn chat_error_after_text_emits_response_failed_not_completed() -> Result<(), String> {
        let input = concat!(
            "data: {\"model\":\"Mistral-5-OXIL-Lite\",\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
            "data: {\"error\":{\"type\":\"server_error\",\"message\":\"test failure\"}}\n\n",
            "data: [DONE]\n\n"
        );
        let resp = adapt_chat_sse_to_responses_sse(Body::from(input));
        let bytes = axum::body::to_bytes(resp.into_body(), 65_536)
            .await
            .map_err(|e| e.to_string())?;
        let text = std::str::from_utf8(&bytes).map_err(|e| e.to_string())?;
        assert!(text.contains("event: response.failed\n"), "{text}");
        assert!(!text.contains("event: response.completed\n"), "{text}");
        assert!(
            !text.contains("event: response.output_text.done\n"),
            "{text}"
        );
        assert!(text.contains("\"status\":\"failed\""), "{text}");
        assert!(text.contains("\"code\":\"server_error\""), "{text}");
        assert!(text.contains("\"message\":\"test failure\""), "{text}");
        Ok(())
    }

    #[tokio::test]
    async fn chat_error_mid_tool_call_does_not_emit_arguments_done() -> Result<(), String> {
        let input = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"query\",\"arguments\":\"{\\\"row\\\":\"}}]}}]}\n\n",
            "data: {\"error\":{\"code\":\"gpu_stall\",\"message\":\"metal 4 timeout\"}}\n\n",
            "data: [DONE]\n\n"
        );
        let resp = adapt_chat_sse_to_responses_sse(Body::from(input));
        let bytes = axum::body::to_bytes(resp.into_body(), 65_536)
            .await
            .map_err(|e| e.to_string())?;
        let text = std::str::from_utf8(&bytes).map_err(|e| e.to_string())?;
        assert!(text.contains("event: response.failed\n"), "{text}");
        assert!(
            !text.contains("event: response.function_call_arguments.done\n"),
            "{text}"
        );
        assert!(
            !text.contains("event: response.output_item.done\n"),
            "{text}"
        );
        assert!(!text.contains("event: response.completed\n"), "{text}");
        assert!(text.contains("\"code\":\"gpu_stall\""), "{text}");
        assert!(text.contains("\"status\":\"incomplete\""), "{text}");
        Ok(())
    }

    #[tokio::test]
    async fn chat_error_before_any_delta_emits_created_in_progress_then_failed()
    -> Result<(), String> {
        let input = concat!(
            "data: {\"error\":{\"type\":\"server_error\",\"message\":\"prefill aborted\"}}\n\n",
            "data: [DONE]\n\n"
        );
        let resp = adapt_chat_sse_to_responses_sse(Body::from(input));
        let bytes = axum::body::to_bytes(resp.into_body(), 65_536)
            .await
            .map_err(|e| e.to_string())?;
        let text = std::str::from_utf8(&bytes).map_err(|e| e.to_string())?;
        assert!(text.contains("event: response.created\n"), "{text}");
        assert!(text.contains("event: response.in_progress\n"), "{text}");
        assert!(text.contains("event: response.failed\n"), "{text}");
        assert!(!text.contains("event: response.completed\n"), "{text}");
        assert!(text.contains("\"sequence_number\":0"), "{text}");
        assert!(text.contains("\"sequence_number\":1"), "{text}");
        assert!(text.contains("\"sequence_number\":2"), "{text}");
        Ok(())
    }
}
