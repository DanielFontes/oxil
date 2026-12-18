//! Token-to-event stream emitter combining UTF-8 decoding, control-token-exact `<think>` and
//! `<tool_call>` parsing, stop-sequence hold-back filtering, and cooperative cancellation.

use oxil_backend::TokenId;
use oxil_models::{
    Qwen4Tokenizer, ReasoningEffort, Utf8StreamDecoder, has_declared_tool,
    parse_qwen4_tool_call_body_with_tools,
};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::sampler::{StopSequenceFilter, ThinkStreamSplitter};
use crate::types::{FinishReason, GenerationEvent, RequestId};

pub(crate) struct StreamEmitter {
    req_id: RequestId,
    tools: Vec<Value>,
    utf8: Utf8StreamDecoder,
    think: ThinkStreamSplitter,
    stops: StopSequenceFilter,
    cancel: CancellationToken,
    tx: mpsc::UnboundedSender<GenerationEvent>,
    in_tool_call: bool,
    tool_utf8: Utf8StreamDecoder,
    tool_buf: String,
    shadow_in_tool: bool,
    shadow_tool_utf8: Utf8StreamDecoder,
    shadow_tool_buf: String,
    shadow_tool_bodies: Vec<String>,
    has_non_ws_content: bool,
    emitted_tool_calls: usize,
    pub(crate) completion_tokens: usize,
    pub(crate) think_chars: usize,
    pub(crate) content_chars: usize,
    pub(crate) tool_names: Vec<String>,
    pub(crate) finish_reason: Option<FinishReason>,
}

impl StreamEmitter {
    pub(crate) fn new(
        req_id: RequestId,
        tools: Vec<Value>,
        effort: ReasoningEffort,
        stop_sequences: &[String],
        cancel: CancellationToken,
        tx: mpsc::UnboundedSender<GenerationEvent>,
    ) -> Self {
        Self {
            req_id,
            tools,
            utf8: Utf8StreamDecoder::new(),
            think: ThinkStreamSplitter::for_effort(effort),
            stops: StopSequenceFilter::new(stop_sequences),
            cancel,
            tx,
            in_tool_call: false,
            tool_utf8: Utf8StreamDecoder::new(),
            tool_buf: String::new(),
            shadow_in_tool: false,
            shadow_tool_utf8: Utf8StreamDecoder::new(),
            shadow_tool_buf: String::new(),
            shadow_tool_bodies: Vec::new(),
            has_non_ws_content: false,
            emitted_tool_calls: 0,
            completion_tokens: 0,
            think_chars: 0,
            content_chars: 0,
            tool_names: Vec::new(),
            finish_reason: None,
        }
    }

    /// Returns `true` while still inside `<think>` (before `</think>` has been observed).
    #[must_use]
    pub(crate) const fn is_in_think(&self) -> bool {
        self.think.is_in_think()
    }

    /// Returns `true` if the stream has already emitted (or is capturing / can recover) visible
    /// non-whitespace content or a tool call.
    #[must_use]
    pub(crate) fn has_visible_output_or_tool(&self) -> bool {
        self.emitted_tool_calls > 0
            || (self.in_tool_call && !self.tool_buf.trim().is_empty())
            || self.has_non_ws_content
            || self.stops.has_non_ws_pending()
            || self.has_recoverable_shadow_tool()
    }

    pub(crate) fn push_token(&mut self, tokenizer: &Qwen4Tokenizer, tok: TokenId) -> bool {
        if self.cancel.is_cancelled() {
            return false;
        }
        if tokenizer.is_eos(tok) {
            self.finish_reason = Some(if self.emitted_tool_calls > 0 {
                FinishReason::ToolCalls
            } else {
                FinishReason::Stop
            });
            return false;
        }
        self.completion_tokens += 1;

        if tokenizer.tool_call_open_id() == Some(tok) && !self.in_tool_call {
            if !self.think.is_in_think() {
                self.flush_text_buffers();
                if self.finish_reason.is_some() {
                    return false;
                }
                self.in_tool_call = true;
                self.tool_buf.clear();
                return true;
            }
            if !self.tools.is_empty() {
                self.shadow_in_tool = true;
                self.shadow_tool_buf.clear();
                let _ = self.shadow_tool_utf8.finish();
            }
        }
        if tokenizer.tool_call_close_id() == Some(tok) && self.in_tool_call {
            self.tool_buf.push_str(&self.tool_utf8.finish());
            self.in_tool_call = false;
            let raw = std::mem::take(&mut self.tool_buf);
            if !self.try_emit_parsed_tool(&raw, false) {
                self.emit_delta(format!("<tool_call>{raw}</tool_call>"), String::new());
            }
            return true;
        }
        if self.in_tool_call {
            let piece = self.tool_utf8.push_bytes(tokenizer.token_bytes(tok));
            self.tool_buf.push_str(&piece);
            return true;
        }
        if self.shadow_in_tool {
            if tokenizer.tool_call_close_id() == Some(tok) {
                self.shadow_tool_buf
                    .push_str(&self.shadow_tool_utf8.finish());
                self.shadow_in_tool = false;
                let raw = std::mem::take(&mut self.shadow_tool_buf);
                if !raw.is_empty() {
                    self.shadow_tool_bodies.push(raw);
                }
            } else if tokenizer.tool_call_open_id() != Some(tok) {
                let piece = self.shadow_tool_utf8.push_bytes(tokenizer.token_bytes(tok));
                self.shadow_tool_buf.push_str(&piece);
            }
        }

        let text = self.utf8.push_bytes(tokenizer.token_bytes(tok));
        if text.is_empty() {
            return true;
        }
        self.push_text_through_think_and_stops(&text)
    }

    pub(crate) fn flush(&mut self) {
        // Only recover unclosed `<tool_call>` / unclosed-`<think>` shadow calls on voluntary EOS
        // (`FinishReason::Stop`), NEVER on `max_tokens` truncation (`None` -> `Length`) so agents
        // never execute truncated arguments reported as `tool_calls`.
        let voluntary_stop = matches!(self.finish_reason, Some(FinishReason::Stop));
        if self.in_tool_call {
            self.tool_buf.push_str(&self.tool_utf8.finish());
            self.in_tool_call = false;
            let raw = std::mem::take(&mut self.tool_buf);
            if !raw.is_empty() {
                let recovered = voluntary_stop && self.try_emit_parsed_tool(&raw, false);
                if !recovered {
                    self.emit_delta(format!("<tool_call>{raw}"), String::new());
                }
            }
        }
        self.flush_text_buffers();
        if voluntary_stop
            && self.emitted_tool_calls == 0
            && !self.has_non_ws_content
            && !self.tools.is_empty()
        {
            if self.shadow_in_tool {
                self.shadow_tool_buf
                    .push_str(&self.shadow_tool_utf8.finish());
                self.shadow_in_tool = false;
                let raw = std::mem::take(&mut self.shadow_tool_buf);
                if !raw.is_empty() {
                    self.shadow_tool_bodies.push(raw);
                }
            }
            let bodies = std::mem::take(&mut self.shadow_tool_bodies);
            for raw in bodies {
                let _ = self.try_emit_parsed_tool(&raw, true);
            }
        }
        if self.emitted_tool_calls > 0 && voluntary_stop {
            self.finish_reason = Some(FinishReason::ToolCalls);
        }
    }

    fn push_text_through_think_and_stops(&mut self, text: &str) -> bool {
        let was_in_think = self.think.is_in_think();
        let (reasoning, content) = self.think.push(text);
        if was_in_think && !self.think.is_in_think() {
            self.clear_shadow_tools();
        }
        if !reasoning.is_empty() {
            self.emit_delta(String::new(), reasoning);
        }
        if !content.is_empty() {
            let (safe, matched_stop) = self.stops.push(&content);
            if !safe.is_empty() {
                self.emit_delta(safe, String::new());
            }
            if let Some(stop_seq) = matched_stop {
                self.finish_reason = Some(FinishReason::StopSequence(stop_seq));
                return false;
            }
        }
        true
    }

    fn flush_text_buffers(&mut self) {
        let tail_utf8 = self.utf8.finish();
        if !tail_utf8.is_empty() && self.finish_reason.is_none() {
            let _ = self.push_text_through_think_and_stops(&tail_utf8);
        }
        let (r, c) = self.think.finish();
        if !r.is_empty() {
            self.emit_delta(String::new(), r);
        }
        if !c.is_empty() && !matches!(self.finish_reason, Some(FinishReason::StopSequence(_))) {
            let (safe, matched) = self.stops.push(&c);
            if !safe.is_empty() {
                self.emit_delta(safe, String::new());
            }
            if let Some(s) = matched {
                self.finish_reason = Some(FinishReason::StopSequence(s));
            }
        }
        if !matches!(self.finish_reason, Some(FinishReason::StopSequence(_))) {
            let rem = self.stops.finish();
            if !rem.is_empty() {
                self.emit_delta(rem, String::new());
            }
        }
    }

    fn try_emit_parsed_tool(&mut self, raw: &str, require_declared: bool) -> bool {
        let call_id = format!("call_oxil_{}_{}", self.req_id.0, self.emitted_tool_calls);
        let Some(parsed) = parse_qwen4_tool_call_body_with_tools(raw, call_id, &self.tools) else {
            return false;
        };
        if require_declared && !has_declared_tool(&self.tools, &parsed.name) {
            return false;
        }
        self.emitted_tool_calls += 1;
        self.tool_names.push(parsed.name.clone());
        let _ = self.tx.send(GenerationEvent::ToolCall(parsed));
        true
    }

    fn has_recoverable_shadow_tool(&self) -> bool {
        if self.tools.is_empty() {
            return false;
        }
        let check = |raw: &str| {
            parse_qwen4_tool_call_body_with_tools(raw, String::new(), &self.tools)
                .is_some_and(|p| has_declared_tool(&self.tools, &p.name))
        };
        self.shadow_tool_bodies.iter().any(|b| check(b))
            || (self.shadow_in_tool
                && !self.shadow_tool_buf.is_empty()
                && check(&self.shadow_tool_buf))
    }

    fn clear_shadow_tools(&mut self) {
        self.shadow_in_tool = false;
        self.shadow_tool_buf.clear();
        let _ = self.shadow_tool_utf8.finish();
        self.shadow_tool_bodies.clear();
    }

    fn emit_delta(&mut self, content: String, reasoning: String) {
        self.content_chars += content.len();
        if !self.has_non_ws_content && content.chars().any(|c| !c.is_whitespace()) {
            self.has_non_ws_content = true;
        }
        self.think_chars += reasoning.len();
        if !content.is_empty() || !reasoning.is_empty() {
            let _ = self.tx.send(GenerationEvent::Delta { content, reasoning });
        }
    }
}
