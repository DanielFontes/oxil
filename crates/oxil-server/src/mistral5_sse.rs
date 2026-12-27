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

/// Incremental `O(1)`-per-token SSE parser for `[THINK]`/`[/THINK]`, `[TOOL_CALLS]`,
/// and bare `<DeclaredTool>[ARGS]{...}` recovery.
pub(crate) struct Mistral5SseParser {
    phase: M5SsePhase,
    has_tools: bool,
    tool_names: Vec<String>,
    buf: String,
}

fn extract_tool_names(tools: &[serde_json::Value]) -> Vec<String> {
    tools
        .iter()
        .filter_map(|t| {
            t.get("name")
                .and_then(serde_json::Value::as_str)
                .or_else(|| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(serde_json::Value::as_str)
                })
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        })
        .collect()
}

fn is_tool_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':')
}

impl Mistral5SseParser {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const fn new(has_tools: bool) -> Self {
        Self {
            phase: M5SsePhase::Start,
            has_tools,
            tool_names: Vec::new(),
            buf: String::new(),
        }
    }

    pub(crate) fn with_tools(tools: &[serde_json::Value]) -> Self {
        Self {
            phase: M5SsePhase::Start,
            has_tools: !tools.is_empty(),
            tool_names: extract_tool_names(tools),
            buf: String::new(),
        }
    }

    fn matches_declared_tool(&self, cand: &str) -> bool {
        !cand.is_empty() && self.tool_names.iter().any(|n| n == cand)
    }

    /// Finds the earliest `<DeclaredTool>[ARGS]` occurrence in `self.buf` (if `tool_names` is non-empty).
    fn find_bare_args_call(&self) -> Option<usize> {
        if self.tool_names.is_empty() {
            return None;
        }
        let mut off = 0usize;
        while off < self.buf.len() {
            let rel = self.buf[off..].find("[ARGS]")?;
            let args_pos = off + rel;
            let bytes = self.buf.as_bytes();
            let mut start = args_pos;
            while start > 0 && is_tool_name_byte(bytes[start - 1]) {
                start -= 1;
            }
            if self.matches_declared_tool(&self.buf[start..args_pos]) {
                return Some(start);
            }
            off = args_pos + "[ARGS]".len();
        }
        None
    }

    /// Safe flush prefix in `Content` that never splits `[THINK]`, `[TOOL_CALLS]`, `[ARGS]`,
    /// or a trailing `<DeclaredTool>` (or `<DeclaredTool>` + partial `[ARGS]`) waiting for `[ARGS]`.
    fn safe_content_prefix(&self) -> usize {
        let mut safe = safe_prefix_before_tag(&self.buf, "[THINK]");
        if !self.has_tools {
            return safe;
        }
        safe = safe
            .min(safe_prefix_before_tag(&self.buf, "[TOOL_CALLS]"))
            .min(safe_prefix_before_tag(&self.buf, "[ARGS]"));
        if self.tool_names.is_empty() {
            return safe;
        }
        // Check whether the suffix immediately before a trailing partial `[ARGS]` (or end-of-buf)
        // is a declared tool name or prefix thereof so bare `Read[ARGS]` never leaks `Read`.
        let args_safe = safe_prefix_before_tag(&self.buf, "[ARGS]");
        let check_end = if args_safe < self.buf.len() {
            args_safe
        } else {
            self.buf.len()
        };
        let bytes = self.buf.as_bytes();
        let mut ident_start = check_end;
        while ident_start > 0 && is_tool_name_byte(bytes[ident_start - 1]) {
            ident_start -= 1;
        }
        let tail_ident = &self.buf[ident_start..check_end];
        if !tail_ident.is_empty() {
            let hold = if args_safe < self.buf.len() {
                self.matches_declared_tool(tail_ident)
            } else {
                self.tool_names.iter().any(|n| n.starts_with(tail_ident))
            };
            if hold {
                safe = safe.min(ident_start);
            }
        }
        safe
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
                    let think_idx = self.buf.find("[THINK]");
                    let tool_idx = if self.has_tools {
                        let explicit = self.buf.find("[TOOL_CALLS]");
                        let bare = self.find_bare_args_call();
                        match (explicit, bare) {
                            (Some(e), Some(b)) => Some(e.min(b)),
                            (Some(e), None) => Some(e),
                            (None, Some(b)) => Some(b),
                            (None, None) => None,
                        }
                    } else {
                        None
                    };
                    match (think_idx, tool_idx) {
                        (Some(th), Some(tc)) if th < tc => {
                            if th > 0 {
                                out.push((Some(self.buf[..th].to_owned()), None));
                            }
                            self.buf.drain(..th + "[THINK]".len());
                            self.phase = M5SsePhase::InThink;
                        }
                        (Some(th), None) => {
                            if th > 0 {
                                out.push((Some(self.buf[..th].to_owned()), None));
                            }
                            self.buf.drain(..th + "[THINK]".len());
                            self.phase = M5SsePhase::InThink;
                        }
                        (_, Some(tc)) => {
                            if tc > 0 {
                                out.push((Some(self.buf[..tc].to_owned()), None));
                                self.buf.drain(..tc);
                            }
                            self.phase = M5SsePhase::BufferingTools;
                            break;
                        }
                        (None, None) => {
                            let safe = self.safe_content_prefix();
                            if safe > 0 {
                                let chunk = self.buf[..safe].to_owned();
                                self.buf.drain(..safe);
                                out.push((Some(chunk), None));
                            }
                            break;
                        }
                    }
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
        let mut stream_state = Mistral5SseParser::with_tools(&tools);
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
                    crate::health_diag::record_live_token(1);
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
        } else if cancel_bg.is_cancelled() || prefill_rep.cancelled_in_prefill {
            "cancelled"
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

    #[test]
    fn sse_parser_recovers_bare_tool_args_and_mid_turn_think() {
        let tools = vec![
            json!({"name": "Read", "input_schema": {"type": "object"}}),
            json!({"name": "Skill", "input_schema": {"type": "object"}}),
        ];

        // Case 1: bare `Read[ARGS]{...}` followed by `[TOOL_CALLS]Read[ARGS]{...}` (2-byte chunks).
        let mut p1 = Mistral5SseParser::with_tools(&tools);
        let mut c1 = String::new();
        let mut t1 = String::new();
        let raw1 = r#"[THINK]Check files[/THINK]Read[ARGS]{"file_path":"/tmp/rails.md"}[TOOL_CALLS]Read[ARGS]{"file_path":"/tmp/general.md"}"#;
        for chunk in raw1.as_bytes().chunks(2) {
            for (c, r) in p1.push_text(std::str::from_utf8(chunk).unwrap_or("")) {
                if let Some(cs) = c {
                    c1.push_str(&cs);
                }
                if let Some(rs) = r {
                    t1.push_str(&rs);
                }
            }
        }
        let (flushed1, raw_tc1) = p1.finish();
        for (c, r) in flushed1 {
            if let Some(cs) = c {
                c1.push_str(&cs);
            }
            if let Some(rs) = r {
                t1.push_str(&rs);
            }
        }
        assert_eq!(t1, "Check files");
        assert_eq!(c1, "");
        let (_, extra1, calls1) = parse_mistral5_completion(&raw_tc1.unwrap_or_default(), &tools);
        assert_eq!(extra1, "");
        assert_eq!(calls1.len(), 2);
        assert_eq!(calls1[0].name, "Read");
        assert_eq!(calls1[1].name, "Read");

        // Case 2: mid-turn `[THINK]` routes to reasoning instead of leaking into visible content.
        let mut p2 = Mistral5SseParser::with_tools(&tools);
        let mut c2 = String::new();
        let mut t2 = String::new();
        let raw2 = r#"Note.[THINK]Fix call[/THINK][TOOL_CALLS]Skill[ARGS]{"skill":"use-railway"}"#;
        for chunk in raw2.as_bytes().chunks(3) {
            for (c, r) in p2.push_text(std::str::from_utf8(chunk).unwrap_or("")) {
                if let Some(cs) = c {
                    c2.push_str(&cs);
                }
                if let Some(rs) = r {
                    t2.push_str(&rs);
                }
            }
        }
        let (flushed2, raw_tc2) = p2.finish();
        for (c, r) in flushed2 {
            if let Some(cs) = c {
                c2.push_str(&cs);
            }
            if let Some(rs) = r {
                t2.push_str(&rs);
            }
        }
        assert_eq!(c2, "Note.");
        assert_eq!(t2, "Fix call");
        let (_, extra2, calls2) = parse_mistral5_completion(&raw_tc2.unwrap_or_default(), &tools);
        assert_eq!(extra2, "");
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "Skill");

        // Case 3: normal prose starting with a declared tool name flushes cleanly.
        let mut p3 = Mistral5SseParser::with_tools(&tools);
        let mut c3 = String::new();
        for tok in ["Read", " the", " Skill", " docs."] {
            for (c, _) in p3.push_text(tok) {
                if let Some(cs) = c {
                    c3.push_str(&cs);
                }
            }
        }
        let (flushed3, raw_tc3) = p3.finish();
        for (c, _) in flushed3 {
            if let Some(cs) = c {
                c3.push_str(&cs);
            }
        }
        assert!(raw_tc3.is_none());
        assert_eq!(c3, "Read the Skill docs.");
    }
}
