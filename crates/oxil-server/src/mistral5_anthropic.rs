//! Anthropic Messages API (`POST /v1/messages`) handler and streaming event bridge
//! for pure Direct Metal 4 Mistral 5 (`NemoChonk`) checkpoints.
//!
//! Reuses `oxil-server`'s canonical Anthropic SSE encoder (`build_anthropic_sse`) and JSON
//! collector (`collect_anthropic_json`) so Claude Code receives native `thinking_delta`,
//! `signature_delta`, `text_delta`, `tool_use` + `input_json_delta`, `stop_sequence`, and
//! `cache_read_input_tokens` semantics with zero code duplication.

use std::sync::Arc;

use axum::extract::State;
use axum::response::Response;
use oxil_backend::TokenId;
use oxil_engine::{EngineError, FinishReason, GenerationEvent, InferenceMetrics, UsageStats};
use oxil_models::{
    M5PrefillReport, Mistral5DecodeStats, Mistral5SampleParams, Utf8StreamDecoder,
    parse_mistral5_completion,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::anthropic::{
    collect_anthropic_json, convert_anthropic_messages_with_tools, resolve_anthropic_effort,
    split_anthropic_tools,
};
use crate::anthropic_sse::build_anthropic_sse;
use crate::compat::CompatJson;
use crate::constraints::resolve_anthropic_constraint;
use crate::mistral5_batch::M5StreamEvent;
use crate::mistral5_routes::{Mistral5AppState, prepare_m5_prompt};
use crate::mistral5_sse::{Mistral5SseParser, safe_prefix_before_tag};
use crate::routes::ApiError;
use crate::schema::AnthropicMessagesRequest;
use crate::sse::next_request_id;

/// Incremental literal stop-sequence detector for streaming text generation.
///
/// Buffers at most `max(stop.len()) - 1` trailing bytes so stop strings split across arbitrary
/// UTF-8 token boundaries are caught cleanly without leaking partial suffixes downstream.
pub(crate) struct StopSequenceFilter {
    stops: Vec<String>,
    buf: String,
    matched: Option<String>,
}

impl StopSequenceFilter {
    /// Creates a new filter from candidate stop strings (empty entries are ignored).
    pub(crate) fn new(stop_sequences: Vec<String>) -> Self {
        let stops = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        Self {
            stops,
            buf: String::new(),
            matched: None,
        }
    }

    /// Returns the matched stop sequence if generation was halted by a stop trigger.
    pub(crate) fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// Feeds newly decoded visible text and returns `(safe_prefix, matched_stop)`.
    pub(crate) fn push(&mut self, piece: &str) -> (Option<String>, Option<String>) {
        if let Some(ref hit) = self.matched {
            return (None, Some(hit.clone()));
        }
        if self.stops.is_empty() {
            return if piece.is_empty() {
                (None, None)
            } else {
                (Some(piece.to_owned()), None)
            };
        }
        self.buf.push_str(piece);
        let mut earliest: Option<(usize, &str)> = None;
        for stop in &self.stops {
            if let Some(idx) = self.buf.find(stop.as_str()) {
                let replace = match earliest {
                    None => true,
                    Some((best_idx, best_s)) => {
                        idx < best_idx || (idx == best_idx && stop.len() > best_s.len())
                    }
                };
                if replace {
                    earliest = Some((idx, stop.as_str()));
                }
            }
        }
        if let Some((idx, stop)) = earliest {
            let prefix = (idx > 0).then(|| self.buf[..idx].to_owned());
            let hit = stop.to_owned();
            self.buf.clear();
            self.matched = Some(hit.clone());
            return (prefix, Some(hit));
        }
        let safe = self
            .stops
            .iter()
            .map(|s| safe_prefix_before_tag(&self.buf, s))
            .min()
            .unwrap_or(self.buf.len());
        if safe > 0 {
            let emitted = self.buf[..safe].to_owned();
            self.buf.drain(..safe);
            (Some(emitted), None)
        } else {
            (None, None)
        }
    }

    /// Flushes any buffered trailing text and returns `(remaining_tail, matched_stop)`.
    pub(crate) fn finish(mut self) -> (Option<String>, Option<String>) {
        if let Some(hit) = self.matched.take() {
            (None, Some(hit))
        } else if self.buf.is_empty() {
            (None, None)
        } else {
            (Some(std::mem::take(&mut self.buf)), None)
        }
    }
}

/// Bridges incremental Mistral 5 token text chunks into `oxil-engine` [`GenerationEvent`]s.
pub(crate) struct Mistral5EventDriver {
    parser: Mistral5SseParser,
    stops: StopSequenceFilter,
    tools: Vec<serde_json::Value>,
    req_id: u64,
    emitted_tools: bool,
    tx: mpsc::UnboundedSender<GenerationEvent>,
}

impl Mistral5EventDriver {
    pub(crate) fn new(
        tools: Vec<serde_json::Value>,
        stop_sequences: Vec<String>,
        req_id: u64,
        tx: mpsc::UnboundedSender<GenerationEvent>,
    ) -> Self {
        Self {
            parser: Mistral5SseParser::with_tools(&tools),
            stops: StopSequenceFilter::new(stop_sequences),
            tools,
            req_id,
            emitted_tools: false,
            tx,
        }
    }

    /// Feeds decoded UTF-8 text; returns `false` if a stop sequence matched or receiver closed.
    pub(crate) fn push_text(&mut self, piece: &str) -> bool {
        if piece.is_empty() {
            return true;
        }
        for (content, reasoning) in self.parser.push_text(piece) {
            if let Some(r) = reasoning
                && !r.is_empty()
                && self
                    .tx
                    .send(GenerationEvent::Delta {
                        content: String::new(),
                        reasoning: r,
                    })
                    .is_err()
            {
                return false;
            }
            if let Some(c) = content
                && !self.emit_visible_content(&c)
            {
                return false;
            }
        }
        true
    }

    fn emit_visible_content(&mut self, text: &str) -> bool {
        let (safe, matched) = self.stops.push(text);
        if let Some(prefix) = safe
            && !prefix.is_empty()
            && self
                .tx
                .send(GenerationEvent::Delta {
                    content: prefix,
                    reasoning: String::new(),
                })
                .is_err()
        {
            return false;
        }
        matched.is_none()
    }

    /// Flushes remaining parser/stop buffers, emits parsed `[TOOL_CALLS]`, sends `Finished`,
    /// and returns `(finish_label, emitted_tool_names)` for accurate telemetry logging.
    pub(crate) fn finish(
        self,
        hit_max_tokens: bool,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        metrics: InferenceMetrics,
    ) -> (&'static str, Vec<String>) {
        let Self {
            parser,
            mut stops,
            tools,
            req_id,
            mut emitted_tools,
            tx,
        } = self;
        let (flushed, raw_tools) = parser.finish();
        for (content, reasoning) in flushed {
            if let Some(r) = reasoning
                && !r.is_empty()
            {
                let _ = tx.send(GenerationEvent::Delta {
                    content: String::new(),
                    reasoning: r,
                });
            }
            if let Some(c) = content
                && stops.matched().is_none()
            {
                let (safe, _) = stops.push(&c);
                if let Some(prefix) = safe
                    && !prefix.is_empty()
                {
                    let _ = tx.send(GenerationEvent::Delta {
                        content: prefix,
                        reasoning: String::new(),
                    });
                }
            }
        }
        let mut pending_calls = Vec::new();
        if stops.matched().is_none()
            && let Some(raw_tc) = raw_tools
        {
            let (_r, extra_text, parsed_calls) = parse_mistral5_completion(&raw_tc, &tools);
            if !extra_text.is_empty() {
                let (safe, _) = stops.push(&extra_text);
                if let Some(prefix) = safe
                    && !prefix.is_empty()
                {
                    let _ = tx.send(GenerationEvent::Delta {
                        content: prefix,
                        reasoning: String::new(),
                    });
                }
            }
            if stops.matched().is_none() {
                pending_calls = parsed_calls;
            }
        }
        let (tail_opt, matched_stop) = stops.finish();
        if let Some(tail) = tail_opt
            && !tail.is_empty()
        {
            let _ = tx.send(GenerationEvent::Delta {
                content: tail,
                reasoning: String::new(),
            });
        }
        let mut tool_names = Vec::new();
        if matched_stop.is_none() {
            for (idx, mut tc) in pending_calls.into_iter().enumerate() {
                emitted_tools = true;
                tool_names.push(tc.name.clone());
                tc.id = format!("toolu_oxil_m5_{req_id}_{idx}");
                let _ = tx.send(GenerationEvent::ToolCall(tc));
            }
        }
        let (finish_reason, finish_lbl) = if let Some(seq) = matched_stop {
            (FinishReason::StopSequence(seq), "stop_sequence")
        } else if emitted_tools {
            (FinishReason::ToolCalls, "tool_use")
        } else if hit_max_tokens {
            (FinishReason::Length, "max_tokens")
        } else {
            (FinishReason::Stop, "end_turn")
        };
        let _ = tx.send(GenerationEvent::Finished {
            finish_reason,
            usage: UsageStats {
                prompt_tokens,
                cached_tokens,
                completion_tokens,
            },
            metrics,
        });
        (finish_lbl, tool_names)
    }
}

fn metrics_from_m5(stats: &Mistral5DecodeStats, prefill: &M5PrefillReport) -> InferenceMetrics {
    #[allow(clippy::cast_precision_loss)]
    let mtp_acc = if stats.draft_proposed > 0 {
        stats.draft_accepted as f64 / stats.draft_proposed as f64
    } else {
        0.0
    };
    InferenceMetrics {
        ttft_ms: stats.prefill_ms,
        decode_tok_s: stats.decode_tok_s(),
        hypic_prefix_reused_tokens: prefill.prefix_reused_tokens,
        hypic_stitched_tokens: prefill.stitched_tokens,
        hypic_recomputed_tokens: prefill.recomputed_tokens,
        ssd_hydrated_chunks: prefill.ssd_hydrated_chunks,
        mtp_enabled: stats.mtp_used,
        mtp_acceptance_rate: mtp_acc,
        hot_session_hit: prefill.hot_session_hit,
    }
}

/// Handles `POST /v1/messages` on Mistral 5 in JSON or Anthropic SSE streaming mode.
pub(crate) async fn m5_anthropic_messages_handler(
    State(state): State<Arc<Mistral5AppState>>,
    CompatJson(req): CompatJson<AnthropicMessagesRequest>,
) -> Result<Response, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError(EngineError::InvalidRequest(
            "`messages` must contain at least one message".into(),
        )));
    }
    let (all_tools, constraint) = resolve_anthropic_constraint(
        req.tools,
        req.tool_choice.as_ref(),
        req.output_config.as_ref().and_then(|c| c.format.as_ref()),
    )
    .map_err(ApiError)?;
    let tool_split = split_anthropic_tools(all_tools, req.tool_choice.as_ref());
    let messages = convert_anthropic_messages_with_tools(
        req.system.as_ref(),
        &req.messages,
        &tool_split.deferred_schemas,
    )?;
    let effort = resolve_anthropic_effort(
        req.thinking.as_ref(),
        req.output_config.as_ref(),
        Some(
            state
                .defaults
                .reasoning_effort
                .unwrap_or(oxil_models::ReasoningEffort::High),
        ),
    );
    let max_tokens = req.max_tokens.clamp(1, 32_768);
    let temp = req
        .temperature
        .or(state.defaults.temperature)
        .unwrap_or(1.0);
    let sample = Mistral5SampleParams {
        temperature: temp,
        top_p: req.top_p.or(state.defaults.top_p).unwrap_or(1.0),
        top_k: req.top_k.or(state.defaults.top_k).unwrap_or(0),
        min_p: if temp > 0.0 { 0.005 } else { 0.0 },
        seed: 42,
    };
    let model_name = if req.model.is_empty() {
        state.model_id.clone()
    } else {
        req.model.clone()
    };
    let req_id = next_request_id();
    let msg_id = format!("msg_oxil_m5_{}", req_id.0);
    let prepared = prepare_m5_prompt(&state, &messages, &tool_split.prompt_tools, effort).await?;
    let max_tokens = max_tokens.min(
        state
            .model
            .config
            .max_position_embeddings
            .saturating_sub(prepared.prompt_ids.len())
            .max(1),
    );

    let (tx, rx) = mpsc::unbounded_channel::<GenerationEvent>();
    let cancel = CancellationToken::new();
    let mut ev_rx = state
        .batch
        .submit(prepared, max_tokens, sample, constraint, cancel.clone());
    let cancel_bg = cancel.clone();
    let st = Arc::clone(&state);
    let stop_sequences = req.stop_sequences;
    let is_stream = req.stream;
    let tools_count = tool_split.prompt_tools.len();
    let parser_tools = tool_split.parser_tools;

    tokio::spawn(async move {
        let tx_err = tx.clone();
        let mut driver = Mistral5EventDriver::new(parser_tools, stop_sequences, req_id.0, tx);
        let mut utf8_dec = Utf8StreamDecoder::new();
        let eos = st.model.tokenizer.eos_id().0;
        let mut non_eos_tokens = 0usize;
        let mut hit_eos = false;
        let mut done_res: Option<
            Result<(Mistral5DecodeStats, M5PrefillReport), oxil_models::ModelError>,
        > = None;

        while let Some(ev) = ev_rx.recv().await {
            match ev {
                M5StreamEvent::Token(tok) => {
                    if cancel_bg.is_cancelled() {
                        continue;
                    }
                    if tok == eos {
                        hit_eos = true;
                        continue;
                    }
                    non_eos_tokens += 1;
                    let piece = utf8_dec.push_bytes(st.model.tokenizer.token_bytes(TokenId(tok)));
                    if !driver.push_text(&piece) {
                        cancel_bg.cancel();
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

        let resolved = match done_res {
            Some(r) => r,
            None if cancel_bg.is_cancelled() => {
                Ok((Mistral5DecodeStats::default(), M5PrefillReport::default()))
            }
            None => Err(oxil_models::ModelError::UnsupportedFormat(
                "Mistral 5 worker closed unexpectedly".into(),
            )),
        };
        match resolved {
            Ok((dec_metrics, prefill_rep)) => {
                let tail_utf8 = utf8_dec.finish();
                if !tail_utf8.is_empty() {
                    let _ = driver.push_text(&tail_utf8);
                }
                let hit_max = !hit_eos && non_eos_tokens >= max_tokens;
                let metrics = metrics_from_m5(&dec_metrics, &prefill_rep);
                let (finish_lbl, tool_names) = driver.finish(
                    hit_max,
                    dec_metrics.prompt_tokens,
                    prefill_rep.cached_tokens,
                    non_eos_tokens,
                    metrics,
                );
                let finish_lbl = if finish_lbl == "stop_sequence" {
                    finish_lbl
                } else if cancel_bg.is_cancelled() || prefill_rep.cancelled_in_prefill {
                    "cancelled"
                } else {
                    finish_lbl
                };
                st.log_request_telemetry(
                    req_id.0,
                    if is_stream {
                        "anthropic_sse"
                    } else {
                        "anthropic_json"
                    },
                    &dec_metrics,
                    &prefill_rep,
                    non_eos_tokens,
                    tools_count,
                    &tool_names,
                    effort,
                    temp,
                    finish_lbl,
                );
            }
            Err(err) => {
                let _ = tx_err.send(GenerationEvent::Error(EngineError::Model(err)));
            }
        }
    });

    if req.stream {
        Ok(build_anthropic_sse(rx, cancel, msg_id, model_name))
    } else {
        let _cancel_guard = cancel.drop_guard();
        collect_anthropic_json(rx, msg_id, model_name).await
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    use super::{Mistral5EventDriver, StopSequenceFilter};
    use crate::anthropic::collect_anthropic_json;
    use crate::anthropic_sse::build_anthropic_sse;
    use oxil_engine::InferenceMetrics;

    #[test]
    fn stop_sequence_filter_handles_split_boundaries_and_earliest_match() {
        let mut f = StopSequenceFilter::new(vec!["</END>".to_owned(), "STOP".to_owned()]);
        let mut out = String::new();
        for ch in ["Hel", "lo </E", "ND> trailing"] {
            let (emitted, hit) = f.push(ch);
            if let Some(s) = emitted {
                out.push_str(&s);
            }
            if hit.is_some() {
                break;
            }
        }
        assert_eq!(out, "Hello ");
        assert_eq!(f.matched(), Some("</END>"));
        assert_eq!(f.finish(), (None, Some("</END>".to_owned())));
    }

    #[tokio::test]
    async fn m5_anthropic_sse_streams_thinking_signature_text_and_tool_use() {
        let (tx, rx) = mpsc::unbounded_channel();
        let tools = vec![json!({
            "name": "read_file",
            "description": "Read a local file",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }
        })];
        let mut driver = Mistral5EventDriver::new(tools, Vec::new(), 7, tx);
        let raw = r#"[THINK]Inspect src/lib.rs[/THINK]Checking file.[TOOL_CALLS]read_file[ARGS]{"path":"src/lib.rs"}"#;
        // Feed 2 bytes at a time across every UTF-8 / tag boundary.
        for chunk in raw.as_bytes().chunks(2) {
            let piece = std::str::from_utf8(chunk).unwrap_or("");
            assert!(driver.push_text(piece));
        }
        driver.finish(false, 128, 64, 32, InferenceMetrics::default());

        let resp = build_anthropic_sse(
            rx,
            CancellationToken::new(),
            "msg_oxil_m5_7".to_owned(),
            "NemoChonk-Nano-95B".to_owned(),
        );
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 64)
            .await
            .unwrap_or_default();
        let body = String::from_utf8_lossy(&bytes);
        let events: Vec<serde_json::Value> = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|raw_ev| serde_json::from_str(raw_ev).ok())
            .collect();

        assert!(events.iter().any(|e| {
            e["type"] == "content_block_delta" && e["delta"]["type"] == "thinking_delta"
        }));
        assert!(events.iter().any(|e| {
            e["type"] == "content_block_delta" && e["delta"]["type"] == "signature_delta"
        }));
        assert!(events.iter().any(|e| {
            e["type"] == "content_block_start"
                && e["content_block"]["type"] == "tool_use"
                && e["content_block"]["id"] == "toolu_oxil_m5_7_0"
                && e["content_block"]["name"] == "read_file"
        }));
        assert!(events.iter().any(|e| {
            e["type"] == "content_block_delta"
                && e["delta"]["type"] == "input_json_delta"
                && e["delta"]["partial_json"] == r#"{"path":"src/lib.rs"}"#
        }));
        assert!(events.iter().any(|e| {
            e["type"] == "message_delta"
                && e["delta"]["stop_reason"] == "tool_use"
                && e["usage"]["input_tokens"] == 64
                && e["usage"]["cache_creation_input_tokens"] == 0
                && e["usage"]["cache_read_input_tokens"] == 64
                && e["usage"]["output_tokens"] == 32
        }));
        assert!(events.iter().any(|e| e["type"] == "message_stop"));
    }

    #[tokio::test]
    async fn m5_anthropic_json_handles_stop_sequence_and_thinking() {
        let (tx, rx) = mpsc::unbounded_channel();
        let mut driver = Mistral5EventDriver::new(Vec::new(), vec!["DONE!".to_owned()], 9, tx);
        assert!(driver.push_text("[THINK]plan[/THINK]Answer is 42 "));
        assert!(!driver.push_text("DONE! ignored"));
        driver.finish(false, 20, 10, 6, InferenceMetrics::default());

        let resp = collect_anthropic_json(
            rx,
            "msg_oxil_m5_9".to_owned(),
            "NemoChonk-Nano-95B".to_owned(),
        )
        .await;
        assert!(resp.is_ok());
        if let Ok(resp) = resp {
            let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 64)
                .await
                .unwrap_or_default();
            let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
            assert_eq!(v["stop_reason"], "stop_sequence");
            assert_eq!(v["stop_sequence"], "DONE!");
            assert_eq!(v["usage"]["input_tokens"], 10);
            assert_eq!(v["usage"]["cache_creation_input_tokens"], 0);
            assert_eq!(v["usage"]["cache_read_input_tokens"], 10);
            assert_eq!(v["content"][0]["type"], "thinking");
            assert_eq!(v["content"][0]["thinking"], "plan");
            assert_eq!(v["content"][1]["type"], "text");
            assert_eq!(v["content"][1]["text"], "Answer is 42 ");
        }
    }
}
