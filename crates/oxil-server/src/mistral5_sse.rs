//! Incremental `O(1)`-per-token SSE tag parser (`[THINK]`/`[/THINK]`/`[TOOL_CALLS]`),
//! partial-suffix boundary helper, and `OpenAI` SSE response builder for Mistral 5 (`NemoChonk`).

use std::convert::Infallible;
use std::sync::Arc;

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use oxil_backend::TokenId;
use oxil_models::{Utf8StreamDecoder, parse_mistral5_completion};
use serde_json::json;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::mistral5_anthropic::StopSequenceFilter;
use crate::mistral5_batch::M5StreamEvent;
use crate::mistral5_routes::Mistral5AppState;
use crate::schema::{
    ChatChunkChoice, ChatChunkResponse, ChatDelta, OpenAiFunctionCallOut, OpenAiToolCallDelta,
    OpenAiUsage, PromptTokensDetails,
};
use crate::sse::{CancelOnDropSseStream, OxilMetricsJson};

/// Returns the byte length of `s` guaranteed not to cut a trailing prefix of `tag`.
pub(crate) fn safe_prefix_before_tag(s: &str, tag: &str) -> usize {
    let max_k = s.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        let start = s.len() - k;
        if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
            return start;
        }
    }
    s.len()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum M5SsePhase {
    Start,
    InThink,
    Content,
    BufferingTools,
}

pub(crate) type SseTextDelta = (Option<String>, Option<String>);

/// Incremental `O(1)`-per-token SSE parser for `[THINK]`/`[/THINK]` and `[TOOL_CALLS]`.
pub(crate) struct Mistral5SseParser {
    phase: M5SsePhase,
    has_tools: bool,
    buf: String,
}

impl Mistral5SseParser {
    pub(crate) const fn new(has_tools: bool) -> Self {
        Self {
            phase: M5SsePhase::Start,
            has_tools,
            buf: String::new(),
        }
    }

    pub(crate) fn push_text(&mut self, piece: &str) -> Vec<SseTextDelta> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        loop {
            match self.phase {
                M5SsePhase::Start => {
                    if self.buf.starts_with("[THINK]") {
                        self.buf.drain(.."[THINK]".len());
                        self.phase = M5SsePhase::InThink;
                    } else if !"[THINK]".starts_with(&self.buf) {
                        self.phase = M5SsePhase::Content;
                    } else {
                        break;
                    }
                }
                M5SsePhase::InThink => {
                    if let Some(close_idx) = self.buf.find("[/THINK]") {
                        if close_idx > 0 {
                            out.push((None, Some(self.buf[..close_idx].to_owned())));
                        }
                        self.buf.drain(..close_idx + "[/THINK]".len());
                        self.phase = M5SsePhase::Content;
                    } else {
                        let safe = safe_prefix_before_tag(&self.buf, "[/THINK]");
                        if safe > 0 {
                            let chunk = self.buf[..safe].to_owned();
                            self.buf.drain(..safe);
                            out.push((None, Some(chunk)));
                        }
                        break;
                    }
                }
                M5SsePhase::Content => {
                    if self.has_tools {
                        if let Some(tc_idx) = self.buf.find("[TOOL_CALLS]") {
                            if tc_idx > 0 {
                                out.push((Some(self.buf[..tc_idx].to_owned()), None));
                                self.buf.drain(..tc_idx);
                            }
                            self.phase = M5SsePhase::BufferingTools;
                            break;
                        }
                        let safe = safe_prefix_before_tag(&self.buf, "[TOOL_CALLS]");
                        if safe > 0 {
                            let chunk = self.buf[..safe].to_owned();
                            self.buf.drain(..safe);
                            out.push((Some(chunk), None));
                        }
                    } else if !self.buf.is_empty() {
                        out.push((Some(std::mem::take(&mut self.buf)), None));
                    }
                    break;
                }
                M5SsePhase::BufferingTools => break,
            }
        }
        out
    }

    pub(crate) fn finish(mut self) -> (Vec<SseTextDelta>, Option<String>) {
        let mut out = Vec::new();
        match self.phase {
            M5SsePhase::Start | M5SsePhase::Content => {
                if !self.buf.is_empty() {
                    out.push((Some(std::mem::take(&mut self.buf)), None));
                }
                (out, None)
            }
            M5SsePhase::InThink => {
                if !self.buf.is_empty() {
                    out.push((None, Some(std::mem::take(&mut self.buf))));
                }
                (out, None)
            }
            M5SsePhase::BufferingTools => (out, Some(self.buf)),
        }
    }
}

/// Spawns the `OpenAI`-compatible SSE bridge task over a Mistral 5 batch worker event stream.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_m5_openai_sse(
    state: Arc<Mistral5AppState>,
    mut ev_rx: mpsc::UnboundedReceiver<M5StreamEvent>,
    cancel: CancellationToken,
    req_id: u64,
    completion_id: String,
    created: u64,
    model_name: String,
    max_tokens: usize,
    tools: Vec<serde_json::Value>,
    stop_sequences: Vec<String>,
    effort: oxil_models::ReasoningEffort,
    temp: f32,
) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let cancel_bg = cancel.clone();
    tokio::spawn(async move {
        let mut stream_state = Mistral5SseParser::new(!tools.is_empty());
        let mut stop_filter = StopSequenceFilter::new(stop_sequences);
        let mut utf8_dec = Utf8StreamDecoder::new();
        let mut sent_role = false;
        let mut send_delta = |content: Option<String>,
                              reasoning: Option<String>,
                              tool_calls: Option<Vec<OpenAiToolCallDelta>>|
         -> bool {
            let role = if sent_role {
                None
            } else {
                sent_role = true;
                Some("assistant")
            };
            let chunk = ChatChunkResponse {
                id: completion_id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_name.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role,
                        content,
                        reasoning_content: reasoning,
                        tool_calls,
                    },
                    finish_reason: None,
                }],
                usage: None,
                x_oxil: None,
            };
            match serde_json::to_string(&chunk) {
                Ok(line) => tx.send(Ok(Event::default().data(line))).is_ok(),
                Err(_) => true,
            }
        };
        let eos = state.model.tokenizer.eos_id().0;
        let mut non_eos_tokens = 0usize;
        let mut done_res: Option<
            Result<
                (
                    oxil_models::Mistral5DecodeStats,
                    oxil_models::M5PrefillReport,
                ),
                oxil_models::ModelError,
            >,
        > = None;
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                M5StreamEvent::Token(tok) => {
                    if cancel_bg.is_cancelled() || tok == eos {
                        continue;
                    }
                    non_eos_tokens += 1;
                    let piece =
                        utf8_dec.push_bytes(state.model.tokenizer.token_bytes(TokenId(tok)));
                    if piece.is_empty() {
                        continue;
                    }
                    for (c, r) in stream_state.push_text(&piece) {
                        if let Some(rs) = r
                            && !send_delta(None, Some(rs), None)
                        {
                            cancel_bg.cancel();
                            break;
                        }
                        if let Some(cs) = c {
                            let (safe, hit) = stop_filter.push(&cs);
                            if let Some(prefix) = safe
                                && !send_delta(Some(prefix), None, None)
                            {
                                cancel_bg.cancel();
                                break;
                            }
                            if hit.is_some() {
                                cancel_bg.cancel();
                                break;
                            }
                        }
                    }
                }
                M5StreamEvent::Done { stats, prefill } => {
                    done_res = Some(Ok((stats, prefill)));
                    break;
                }
                M5StreamEvent::Error(err) => {
                    done_res = Some(Err(err));
                    break;
                }
            }
        }
        let (dec_metrics, prefill_rep) = match done_res {
            Some(Ok(v)) => v,
            Some(Err(err)) => {
                let err_payload = json!({
                    "error": {"message": err.to_string(), "type": "server_error"}
                });
                if let Ok(line) = serde_json::to_string(&err_payload) {
                    let _ = tx.send(Ok(Event::default().data(line)));
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]")));
                return;
            }
            None if cancel_bg.is_cancelled() => (
                oxil_models::Mistral5DecodeStats::default(),
                oxil_models::M5PrefillReport::default(),
            ),
            None => {
                let err_payload = json!({
                    "error": {"message": "Mistral 5 worker closed unexpectedly", "type": "server_error"}
                });
                if let Ok(line) = serde_json::to_string(&err_payload) {
                    let _ = tx.send(Ok(Event::default().data(line)));
                }
                let _ = tx.send(Ok(Event::default().data("[DONE]")));
                return;
            }
        };
        let tail_utf8 = utf8_dec.finish();
        if !tail_utf8.is_empty() {
            for (c, r) in stream_state.push_text(&tail_utf8) {
                if let Some(rs) = r {
                    let _ = send_delta(None, Some(rs), None);
                }
                if let Some(cs) = c
                    && stop_filter.matched().is_none()
                {
                    let (safe, _) = stop_filter.push(&cs);
                    if let Some(prefix) = safe {
                        let _ = send_delta(Some(prefix), None, None);
                    }
                }
            }
        }
        let (flushed, buffered_tools_raw) = stream_state.finish();
        for (c, r) in flushed {
            if let Some(rs) = r {
                let _ = send_delta(None, Some(rs), None);
            }
            if let Some(cs) = c
                && stop_filter.matched().is_none()
            {
                let (safe, _) = stop_filter.push(&cs);
                if let Some(prefix) = safe {
                    let _ = send_delta(Some(prefix), None, None);
                }
            }
        }
        let mut pending_calls = Vec::new();
        if stop_filter.matched().is_none()
            && let Some(raw_tc) = buffered_tools_raw
        {
            let (_r, extra_text, parsed_calls) = parse_mistral5_completion(&raw_tc, &tools);
            if !extra_text.is_empty() {
                let (safe, _) = stop_filter.push(&extra_text);
                if let Some(prefix) = safe {
                    let _ = send_delta(Some(prefix), None, None);
                }
            }
            if stop_filter.matched().is_none() {
                pending_calls = parsed_calls;
            }
        }
        let (tail_opt, hit_stop) = stop_filter.finish();
        let hit_stop_seq = hit_stop.is_some();
        if let Some(tail) = tail_opt {
            let _ = send_delta(Some(tail), None, None);
        }
        let mut emitted_tool_calls = false;
        let mut tool_names_out = Vec::new();
        if !hit_stop_seq && !pending_calls.is_empty() {
            emitted_tool_calls = true;
            tool_names_out = pending_calls.iter().map(|tc| tc.name.clone()).collect();
            let deltas: Vec<OpenAiToolCallDelta> = pending_calls
                .into_iter()
                .enumerate()
                .map(|(index, tc)| OpenAiToolCallDelta {
                    index,
                    id: format!("call_oxil_m5_{req_id}_{index}"),
                    kind: "function",
                    function: OpenAiFunctionCallOut {
                        name: tc.name,
                        arguments: tc.arguments_json,
                    },
                })
                .collect();
            let _ = send_delta(None, None, Some(deltas));
        }
        let finish = if hit_stop_seq {
            "stop"
        } else if emitted_tool_calls {
            "tool_calls"
        } else if non_eos_tokens >= max_tokens {
            "length"
        } else {
            "stop"
        };
        #[allow(clippy::cast_precision_loss)]
        let mtp_acc = if dec_metrics.draft_proposed > 0 {
            dec_metrics.draft_accepted as f64 / dec_metrics.draft_proposed as f64
        } else {
            0.0
        };
        state.log_request_telemetry(
            req_id,
            "openai_sse",
            &dec_metrics,
            &prefill_rep,
            non_eos_tokens,
            tools.len(),
            &tool_names_out,
            effort,
            temp,
            finish,
        );
        let fin = ChatChunkResponse {
            id: completion_id,
            object: "chat.completion.chunk",
            created,
            model: model_name,
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: None,
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: Some(finish),
            }],
            usage: Some(OpenAiUsage {
                prompt_tokens: dec_metrics.prompt_tokens,
                completion_tokens: non_eos_tokens,
                total_tokens: dec_metrics.prompt_tokens + non_eos_tokens,
                prompt_tokens_details: PromptTokensDetails {
                    cached_tokens: prefill_rep.cached_tokens,
                },
            }),
            x_oxil: Some(OxilMetricsJson {
                ttft_ms: dec_metrics.prefill_ms,
                decode_tok_s: dec_metrics.decode_tok_s(),
                hypic_prefix_reused_tokens: prefill_rep.prefix_reused_tokens,
                hypic_stitched_tokens: prefill_rep.stitched_tokens,
                hypic_recomputed_tokens: prefill_rep.recomputed_tokens,
                ssd_hydrated_chunks: prefill_rep.ssd_hydrated_chunks,
                mtp_enabled: dec_metrics.mtp_used,
                mtp_acceptance_rate: mtp_acc,
                hot_session_hit: prefill_rep.hot_session_hit,
            }),
        };
        if let Ok(line) = serde_json::to_string(&fin) {
            let _ = tx.send(Ok(Event::default().data(line)));
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    });
    Sse::new(CancelOnDropSseStream::new(rx, cancel))
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxil_models::{Utf8StreamDecoder, parse_mistral5_completion};
    use serde_json::json;

    #[test]
    fn sse_parser_handles_split_utf8_emoji_think_tags_and_tool_calls() {
        let mut dec = Utf8StreamDecoder::new();
        let mut parser = Mistral5SseParser::new(true);
        let raw = "[THI\
                   NK]Check 🚀 café[/THI\
                   NK]Done 🎉[TOOL_CA\
                   LLS]read_file[ARGS]{\"path\":\"a.rs\"}";
        let bytes = raw.as_bytes();
        let mut think = String::new();
        let mut content = String::new();
        for &b in bytes {
            let s = dec.push_bytes(&[b]);
            for (c, r) in parser.push_text(&s) {
                if let Some(cs) = c {
                    content.push_str(&cs);
                }
                if let Some(rs) = r {
                    think.push_str(&rs);
                }
            }
        }
        let rem = dec.finish();
        for (c, r) in parser.push_text(&rem) {
            if let Some(cs) = c {
                content.push_str(&cs);
            }
            if let Some(rs) = r {
                think.push_str(&rs);
            }
        }
        let (flushed, raw_tc) = parser.finish();
        for (c, r) in flushed {
            if let Some(cs) = c {
                content.push_str(&cs);
            }
            if let Some(rs) = r {
                think.push_str(&rs);
            }
        }
        assert_eq!(think, "Check 🚀 café");
        assert_eq!(content, "Done 🎉");
        let tools = vec![json!({"type":"function","function":{"name":"read_file"}})];
        let (_, extra, calls) = parse_mistral5_completion(&raw_tc.unwrap_or_default(), &tools);
        assert_eq!(extra, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments_json, r#"{"path":"a.rs"}"#);
    }

    #[test]
    fn sse_parser_flushes_partial_tag_prefix_at_eof() {
        let mut parser = Mistral5SseParser::new(false);
        let emitted = parser.push_text("[THI");
        assert_eq!(emitted, Vec::<SseTextDelta>::new());
        let (flushed, raw_tc) = parser.finish();
        assert!(raw_tc.is_none());
        assert_eq!(flushed, vec![(Some("[THI".to_owned()), None)]);
    }
}
