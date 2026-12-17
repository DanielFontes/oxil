//! Token-to-event stream emitter combining UTF-8 decoding, control-token-exact `<think>` and
//! `<tool_call>` parsing, stop-sequence hold-back filtering, and cooperative cancellation.

use oxil_backend::TokenId;
use oxil_models::{
    Qwen4Tokenizer, ReasoningEffort, Utf8StreamDecoder, parse_qwen4_tool_call_body_with_tools,
};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::sampler::{StopSequenceFilter, ThinkStreamSplitter};
use crate::types::{FinishReason, GenerationEvent, RequestId};

pub(crate) struct StreamEmitter<'a> {
    req_id: RequestId,
    tokenizer: &'a Qwen4Tokenizer,
    tools: &'a [Value],
    utf8: Utf8StreamDecoder,
    think: ThinkStreamSplitter,
    stops: StopSequenceFilter,
    cancel: &'a CancellationToken,
    tx: &'a mpsc::UnboundedSender<GenerationEvent>,
    in_tool_call: bool,
    tool_utf8: Utf8StreamDecoder,
    tool_buf: String,
    emitted_tool_calls: usize,
    pub(crate) completion_tokens: usize,
    pub(crate) think_chars: usize,
    pub(crate) content_chars: usize,
    pub(crate) tool_names: Vec<String>,
    pub(crate) finish_reason: Option<FinishReason>,
}

impl<'a> StreamEmitter<'a> {
    pub(crate) fn new(
        req_id: RequestId,
        tokenizer: &'a Qwen4Tokenizer,
        tools: &'a [Value],
        effort: ReasoningEffort,
        stop_sequences: &[String],
        cancel: &'a CancellationToken,
        tx: &'a mpsc::UnboundedSender<GenerationEvent>,
    ) -> Self {
        Self {
            req_id,
            tokenizer,
            tools,
            utf8: Utf8StreamDecoder::new(),
            think: ThinkStreamSplitter::for_effort(effort),
            stops: StopSequenceFilter::new(stop_sequences),
            cancel,
            tx,
            in_tool_call: false,
            tool_utf8: Utf8StreamDecoder::new(),
            tool_buf: String::new(),
            emitted_tool_calls: 0,
            completion_tokens: 0,
            think_chars: 0,
            content_chars: 0,
            tool_names: Vec::new(),
            finish_reason: None,
        }
    }

    pub(crate) fn push_token(&mut self, tok: TokenId) -> bool {
        if self.cancel.is_cancelled() {
            return false;
        }
        if self.tokenizer.is_eos(tok) {
            self.finish_reason = Some(if self.emitted_tool_calls > 0 {
                FinishReason::ToolCalls
            } else {
                FinishReason::Stop
            });
            return false;
        }
        self.completion_tokens += 1;

        if self.tokenizer.tool_call_open_id() == Some(tok) && !self.in_tool_call {
            self.flush_text_buffers();
            self.in_tool_call = true;
            self.tool_buf.clear();
            return true;
        }
        if self.tokenizer.tool_call_close_id() == Some(tok) && self.in_tool_call {
            self.tool_buf.push_str(&self.tool_utf8.finish());
            self.in_tool_call = false;
            let raw = std::mem::take(&mut self.tool_buf);
            let call_id = format!("call_oxil_{}_{}", self.req_id.0, self.emitted_tool_calls);
            if let Some(parsed) = parse_qwen4_tool_call_body_with_tools(&raw, call_id, self.tools) {
                self.emitted_tool_calls += 1;
                self.tool_names.push(parsed.name.clone());
                let _ = self.tx.send(GenerationEvent::ToolCall(parsed));
            } else {
                self.emit_delta(format!("<tool_call>{raw}</tool_call>"), String::new());
            }
            return true;
        }
        if self.in_tool_call {
            let piece = self.tool_utf8.push_bytes(self.tokenizer.token_bytes(tok));
            self.tool_buf.push_str(&piece);
            return true;
        }

        let text = self.utf8.push_bytes(self.tokenizer.token_bytes(tok));
        if text.is_empty() {
            return true;
        }
        let (safe, matched_stop) = self.stops.push(&text);
        if !safe.is_empty() {
            let (reasoning, content) = self.think.push(&safe);
            self.emit_delta(content, reasoning);
        }
        if let Some(stop_seq) = matched_stop {
            self.finish_reason = Some(FinishReason::StopSequence(stop_seq));
            return false;
        }
        true
    }

    pub(crate) fn flush(&mut self) {
        if self.in_tool_call {
            self.tool_buf.push_str(&self.tool_utf8.finish());
            self.in_tool_call = false;
            let raw = std::mem::take(&mut self.tool_buf);
            if !raw.is_empty() {
                self.emit_delta(format!("<tool_call>{raw}"), String::new());
            }
        }
        self.flush_text_buffers();
    }

    fn flush_text_buffers(&mut self) {
        let tail_utf8 = self.utf8.finish();
        if !tail_utf8.is_empty() && self.finish_reason.is_none() {
            let (safe, matched) = self.stops.push(&tail_utf8);
            if !safe.is_empty() {
                let (r, c) = self.think.push(&safe);
                self.emit_delta(c, r);
            }
            if let Some(s) = matched {
                self.finish_reason = Some(FinishReason::StopSequence(s));
            }
        }
        if !matches!(self.finish_reason, Some(FinishReason::StopSequence(_))) {
            let rem = self.stops.finish();
            if !rem.is_empty() {
                let (r, c) = self.think.push(&rem);
                self.emit_delta(c, r);
            }
        }
        let (r, c) = self.think.finish();
        self.emit_delta(c, r);
    }

    fn emit_delta(&mut self, content: String, reasoning: String) {
        self.content_chars += content.len();
        self.think_chars += reasoning.len();
        if !content.is_empty() || !reasoning.is_empty() {
            let _ = self.tx.send(GenerationEvent::Delta { content, reasoning });
        }
    }
}
