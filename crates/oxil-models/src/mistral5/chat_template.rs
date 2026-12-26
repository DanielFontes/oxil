//! Mistral v15 chat template (`[MODEL_SETTINGS]`, `[INST]`, `[THINK]`, `[TOOL_CALLS]`, `[ARGS]`)
//! and response parsers for Mistral 5 (`NemoChonk`).

use oxil_backend::TokenId;

use crate::chat_template::{ChatMessage, ChatRole, ReasoningEffort};
use crate::media::ContentPart;
use crate::mistral5::config::Mistral5VisionConfig;
use crate::mistral5::span_cache::M5ExactSpanCache;
use crate::mistral5::tekken::TekkenTokenizer;
use crate::tool_call::{ParsedToolCall, has_declared_tool, reorder_tool_results};

/// Post-merge visual grid recipe for one image in [`encode_mistral5_chat_multimodal`].
#[derive(Debug, Clone, Copy)]
pub struct M5ImageGrid {
    /// Post-merge rows (`gh / 2`).
    pub mh: usize,
    /// Post-merge columns (`gw / 2`).
    pub mw: usize,
    /// Deterministic BLAKE3 identity hash of the image input.
    pub media_hash: [u8; 32],
}

/// Normalizes OpenAI (`{"type":"function","function":{...}}`) and Anthropic
/// (`{"name":...,"description":...,"input_schema":{...}}`) tool schemas into Mistral v15's
/// canonical `[AVAILABLE_TOOLS]` function declaration format.
fn normalize_mistral5_tools(tools: &[serde_json::Value]) -> Vec<serde_json::Value> {
    tools
        .iter()
        .map(|tool| {
            let Some(obj) = tool.as_object() else {
                return tool.clone();
            };
            if obj
                .get("function")
                .is_some_and(serde_json::Value::is_object)
            {
                return tool.clone();
            }
            let Some(name) = obj.get("name").and_then(serde_json::Value::as_str) else {
                return tool.clone();
            };
            let mut func = serde_json::Map::new();
            func.insert(
                "name".to_owned(),
                serde_json::Value::String(name.to_owned()),
            );
            if let Some(desc) = obj.get("description") {
                func.insert("description".to_owned(), desc.clone());
            }
            if let Some(params) = obj.get("parameters").or_else(|| obj.get("input_schema")) {
                func.insert("parameters".to_owned(), params.clone());
            } else {
                func.insert(
                    "parameters".to_owned(),
                    serde_json::json!({"type": "object", "properties": {}}),
                );
            }
            serde_json::json!({
                "type": "function",
                "function": serde_json::Value::Object(func),
            })
        })
        .collect()
}

/// Encodes a chat conversation into Mistral v15 Tekken token IDs matching `InstructTokenizerV15`.
#[must_use]
pub fn encode_mistral5_chat(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    tools_json: Option<&[serde_json::Value]>,
    effort: ReasoningEffort,
) -> Vec<TokenId> {
    encode_mistral5_chat_with_span_cache(tok, messages, tools_json, effort, None)
}

/// Encodes a Mistral v15 chat conversation, replaying exact sampled [`TokenId`]s from
/// `span_cache` for previously generated assistant spans to avoid `temp > 0` BPE drift.
#[must_use]
pub fn encode_mistral5_chat_with_span_cache(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    tools_json: Option<&[serde_json::Value]>,
    effort: ReasoningEffort,
    span_cache: Option<&M5ExactSpanCache>,
) -> Vec<TokenId> {
    encode_mistral5_chat_multimodal_with_span_cache(
        tok,
        messages,
        tools_json,
        effort,
        None,
        &[],
        span_cache,
    )
    .0
}

/// Encodes a multimodal Mistral v15 chat conversation, expanding each image part into
/// `([IMG] * mw + [IMG_BREAK]) * (mh - 1) + [IMG] * mw + [IMG_END]` and returning
/// `(tokens, media_spans)` where `media_spans` records `(first_img_tok_pos, media_hash)`.
#[must_use]
pub fn encode_mistral5_chat_multimodal(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    tools_json: Option<&[serde_json::Value]>,
    effort: ReasoningEffort,
    vcfg: Option<&Mistral5VisionConfig>,
    image_grids: &[M5ImageGrid],
) -> (Vec<TokenId>, Vec<(usize, [u8; 32])>) {
    encode_mistral5_chat_multimodal_with_span_cache(
        tok,
        messages,
        tools_json,
        effort,
        vcfg,
        image_grids,
        None,
    )
}

/// Multimodal Mistral v15 chat encoder with optional [`M5ExactSpanCache`] exact-token replay.
#[must_use]
pub fn encode_mistral5_chat_multimodal_with_span_cache(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    tools_json: Option<&[serde_json::Value]>,
    effort: ReasoningEffort,
    vcfg: Option<&Mistral5VisionConfig>,
    image_grids: &[M5ImageGrid],
    span_cache: Option<&M5ExactSpanCache>,
) -> (Vec<TokenId>, Vec<(usize, [u8; 32])>) {
    let bos = tok.bos_id();
    let eos = tok.eos_id();
    let inst_open = tok.special_id("[INST]").unwrap_or(TokenId(3));
    let inst_close = tok.special_id("[/INST]").unwrap_or(TokenId(4));
    let tools_open = tok.special_id("[AVAILABLE_TOOLS]").unwrap_or(TokenId(5));
    let tools_close = tok.special_id("[/AVAILABLE_TOOLS]").unwrap_or(TokenId(6));
    let tool_res_open = tok.special_id("[TOOL_RESULTS]").unwrap_or(TokenId(7));
    let tool_res_close = tok.special_id("[/TOOL_RESULTS]").unwrap_or(TokenId(8));
    let tool_calls_tok = tok.special_id("[TOOL_CALLS]").unwrap_or(TokenId(9));
    let img_tok = TokenId(vcfg.map_or(10, |v| v.image_token_id));
    let img_break_tok = TokenId(vcfg.map_or(12, |v| v.image_break_token_id));
    let img_end_tok = TokenId(vcfg.map_or(13, |v| v.image_end_token_id));
    let sys_open = tok.special_id("[SYSTEM_PROMPT]").unwrap_or(TokenId(17));
    let sys_close = tok.special_id("[/SYSTEM_PROMPT]").unwrap_or(TokenId(18));
    let args_tok = tok.special_id("[ARGS]").unwrap_or(TokenId(32));
    let think_open = tok.special_id("[THINK]").unwrap_or(TokenId(34));
    let think_close = tok.special_id("[/THINK]").unwrap_or(TokenId(35));
    let settings_open = tok.special_id("[MODEL_SETTINGS]").unwrap_or(TokenId(36));
    let settings_close = tok.special_id("[/MODEL_SETTINGS]").unwrap_or(TokenId(37));

    let mut ids = Vec::with_capacity(256);
    let mut media_spans: Vec<(usize, [u8; 32])> = Vec::new();
    let mut grid_cursor = 0usize;
    ids.push(bos);

    let effort_str = match effort {
        ReasoningEffort::Off | ReasoningEffort::Low => "low",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "max",
    };

    let push_msg_parts = |ids: &mut Vec<TokenId>,
                          media_spans: &mut Vec<(usize, [u8; 32])>,
                          grid_cursor: &mut usize,
                          msg: &ChatMessage| {
        if msg.parts.is_empty() {
            ids.extend(tok.encode_ordinary(&msg.content));
            return;
        }
        for part in &msg.parts {
            match part {
                ContentPart::Text(t) if !t.is_empty() => ids.extend(tok.encode_ordinary(t)),
                ContentPart::Text(_) => {}
                ContentPart::Media(_) => {
                    if let Some(g) = image_grids.get(*grid_cursor) {
                        *grid_cursor += 1;
                        media_spans.push((ids.len(), g.media_hash));
                        for r in 0..g.mh {
                            for _ in 0..g.mw {
                                ids.push(img_tok);
                            }
                            if r + 1 < g.mh {
                                ids.push(img_break_tok);
                            }
                        }
                        ids.push(img_end_tok);
                    }
                }
            }
        }
    };

    let emit_preamble = |ids: &mut Vec<TokenId>, emitted: &mut bool| {
        if *emitted {
            return;
        }
        *emitted = true;
        if let Some(tools) = tools_json
            && !tools.is_empty()
            && let Ok(s) = serde_json::to_string(&normalize_mistral5_tools(tools))
        {
            ids.push(tools_open);
            ids.extend(tok.encode_ordinary(&s));
            ids.push(tools_close);
        }
        // Exact `InstructTokenizerV15._encode_settings` format (Python json.dumps spacing).
        let settings = format!(r#"{{"reasoning_effort": "{effort_str}"}}"#);
        ids.push(settings_open);
        ids.extend(tok.encode_ordinary(&settings));
        ids.push(settings_close);
    };

    let ordered = reorder_tool_results(messages);
    let last_idx = ordered.len().saturating_sub(1);
    let mut emitted_first_user_preamble = false;
    let mut idx = 0usize;
    while idx < ordered.len() {
        let msg = &ordered[idx];
        match msg.role {
            ChatRole::System | ChatRole::Developer => {
                // Coalesce consecutive system/developer blocks (e.g. Claude Code multi-block
                // `system: [...]` with `CLAUDE.md` and cache breakpoints) into one canonical
                // `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` block matching `InstructTokenizerV15`.
                ids.push(sys_open);
                let mut wrote_any = !msg.content.is_empty() || !msg.parts.is_empty();
                push_msg_parts(&mut ids, &mut media_spans, &mut grid_cursor, msg);
                while idx + 1 < ordered.len()
                    && matches!(
                        ordered[idx + 1].role,
                        ChatRole::System | ChatRole::Developer
                    )
                {
                    idx += 1;
                    let next_non_empty =
                        !ordered[idx].content.is_empty() || !ordered[idx].parts.is_empty();
                    if wrote_any && next_non_empty {
                        ids.extend(tok.encode_ordinary("\n\n"));
                    }
                    if next_non_empty {
                        push_msg_parts(&mut ids, &mut media_spans, &mut grid_cursor, &ordered[idx]);
                        wrote_any = true;
                    }
                }
                ids.push(sys_close);
            }
            ChatRole::User => {
                emit_preamble(&mut ids, &mut emitted_first_user_preamble);
                ids.push(inst_open);
                push_msg_parts(&mut ids, &mut media_spans, &mut grid_cursor, msg);
                ids.push(inst_close);
            }
            ChatRole::Assistant => {
                let push_cached = |ids: &mut Vec<TokenId>, text: &str| {
                    if let Some(exact) = span_cache.and_then(|c| c.lookup(text)) {
                        ids.extend(exact);
                    } else {
                        ids.extend(tok.encode_ordinary(text));
                    }
                };
                if let Some(ref think) = msg.reasoning_content
                    && !think.is_empty()
                {
                    ids.push(think_open);
                    push_cached(&mut ids, think);
                    ids.push(think_close);
                } else if effort == ReasoningEffort::Off {
                    ids.push(think_open);
                    ids.push(think_close);
                }
                if !msg.parts.is_empty() {
                    push_msg_parts(&mut ids, &mut media_spans, &mut grid_cursor, msg);
                } else if !msg.content.is_empty() {
                    push_cached(&mut ids, &msg.content);
                }
                for tc in &msg.tool_calls {
                    ids.push(tool_calls_tok);
                    ids.extend(tok.encode_ordinary(&tc.name));
                    ids.push(args_tok);
                    push_cached(&mut ids, &tc.arguments);
                }
                let is_trailing_prefill = idx == last_idx && msg.tool_calls.is_empty();
                if !is_trailing_prefill {
                    ids.push(eos);
                }
            }
            ChatRole::Tool => {
                ids.push(tool_res_open);
                push_msg_parts(&mut ids, &mut media_spans, &mut grid_cursor, msg);
                ids.push(tool_res_close);
            }
        }
        idx += 1;
    }
    if !emitted_first_user_preamble {
        emit_preamble(&mut ids, &mut emitted_first_user_preamble);
    }
    let ends_with_assistant = ordered
        .last()
        .is_some_and(|m| m.role == ChatRole::Assistant);
    if effort == ReasoningEffort::Off && !ends_with_assistant {
        ids.push(think_open);
        ids.push(think_close);
    }
    (ids, media_spans)
}

/// Splits a decoded Mistral 5 completion (including `[THINK]`/`[/THINK]`/`[TOOL_CALLS]`/`[ARGS]`)
/// into `(reasoning, visible_content, parsed_tool_calls)`.
#[must_use]
pub fn parse_mistral5_completion(
    raw: &str,
    declared_tools: &[serde_json::Value],
) -> (Option<String>, String, Vec<ParsedToolCall>) {
    let mut reasoning_parts: Vec<String> = Vec::new();
    let trimmed_eos = raw.trim_end_matches("</s>");
    let mut rest = trimmed_eos;

    // Extract ONLY leading `[THINK]...[/THINK]` blocks so literal `[THINK]` inside prose or tool
    // JSON payloads is never stripped or corrupted.
    while let Some(after) = rest.trim_start().strip_prefix("[THINK]") {
        if let Some(end) = after.find("[/THINK]") {
            reasoning_parts.push(after[..end].to_owned());
            rest = &after[end + "[/THINK]".len()..];
        } else {
            reasoning_parts.push(after.to_owned());
            rest = "";
            break;
        }
    }
    let visible = rest;

    // Parse `[TOOL_CALLS]name[ARGS]{json}` segments ONLY when tools were declared.
    if declared_tools.is_empty() {
        let reasoning = (!reasoning_parts.is_empty()).then(|| reasoning_parts.join("\n"));
        return (reasoning, visible.to_owned(), Vec::new());
    }
    let mut text_out = String::new();
    let mut calls = Vec::new();
    let mut cursor = visible;
    while let Some((call_start, name_start, explicit_tc)) =
        find_next_m5_tool_call(cursor, declared_tools)
    {
        text_out.push_str(&cursor[..call_start]);
        let after_marker = &cursor[name_start..];
        let Some(args_pos) = after_marker.find("[ARGS]") else {
            text_out.push_str(&cursor[call_start..]);
            cursor = "";
            break;
        };
        if explicit_tc && let Some(earlier_tc) = after_marker[..args_pos].find("[TOOL_CALLS]") {
            let cut = name_start + earlier_tc;
            text_out.push_str(&cursor[call_start..cut]);
            cursor = &cursor[cut..];
            continue;
        }
        let raw_name = after_marker[..args_pos].trim();
        let name = raw_name
            .split("[CALL_ID]")
            .next()
            .unwrap_or(raw_name)
            .trim();
        let after_args = &after_marker[args_pos + "[ARGS]".len()..];
        let trimmed_lead = after_args.len() - after_args.trim_start().len();
        let json_slice = &after_args[trimmed_lead..];
        let valid_name = !name.is_empty() && has_declared_tool(declared_tools, name);
        let mut stream =
            serde_json::Deserializer::from_str(json_slice).into_iter::<serde_json::Value>();
        if valid_name
            && let Some(Ok(val)) = stream.next()
            && val.is_object()
        {
            let json_end = stream.byte_offset();
            let consumed = trimmed_lead + json_end;
            let raw_json = json_slice[..json_end].trim_end();
            let arguments_json = if raw_json.is_empty() {
                serde_json::to_string(&val).unwrap_or_else(|_| "{}".to_owned())
            } else {
                raw_json.to_owned()
            };
            let call_idx = calls.len();
            calls.push(ParsedToolCall {
                id: format!("call_oxil_m5_{call_idx}"),
                name: name.to_owned(),
                arguments: val,
                arguments_json,
            });
            cursor = &after_args[consumed..];
        } else {
            let next_tc = after_args.find("[TOOL_CALLS]").unwrap_or(after_args.len());
            text_out
                .push_str(&cursor[call_start..name_start + args_pos + "[ARGS]".len() + next_tc]);
            cursor = &after_args[next_tc..];
        }
    }
    text_out.push_str(cursor);

    let reasoning = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join("\n"))
    };
    (reasoning, text_out, calls)
}

fn is_m5_tool_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':')
}

/// Finds the earliest canonical `[TOOL_CALLS]name[ARGS]{...}` OR bare `DeclaredTool[ARGS]{json}`
/// invocation in `cursor`. Bare `[ARGS]` recovery requires BOTH an exact declared tool name at a
/// word boundary AND a valid JSON object immediately following `[ARGS]` so prose is never mangled.
fn find_next_m5_tool_call(
    cursor: &str,
    declared_tools: &[serde_json::Value],
) -> Option<(usize, usize, bool)> {
    let explicit = cursor
        .find("[TOOL_CALLS]")
        .map(|pos| (pos, pos + "[TOOL_CALLS]".len(), true));

    let mut bare: Option<(usize, usize, bool)> = None;
    let search_limit = explicit.map_or(cursor.len(), |(p, _, _)| p);
    let mut off = 0usize;
    while off < search_limit {
        let Some(rel_args) = cursor[off..search_limit].find("[ARGS]") else {
            break;
        };
        let args_pos = off + rel_args;
        let bytes = cursor.as_bytes();
        let mut name_start = args_pos;
        while name_start > 0 && is_m5_tool_name_byte(bytes[name_start - 1]) {
            name_start -= 1;
        }
        let cand_name = &cursor[name_start..args_pos];
        if !cand_name.is_empty() && has_declared_tool(declared_tools, cand_name) {
            let after_args = cursor[args_pos + "[ARGS]".len()..].trim_start();
            let mut stream =
                serde_json::Deserializer::from_str(after_args).into_iter::<serde_json::Value>();
            if let Some(Ok(val)) = stream.next()
                && val.is_object()
            {
                bare = Some((name_start, name_start, false));
                break;
            }
        }
        off = args_pos + "[ARGS]".len();
    }

    match (explicit, bare) {
        (Some(e), Some(b)) => Some(if b.0 < e.0 { b } else { e }),
        (Some(e), None) => Some(e),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mistral5_think_and_tool_calls() {
        let raw = r#"[THINK]Need weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}"#;
        let tools = vec![serde_json::json!({"type":"function","function":{"name":"get_weather"}})];
        let (think, text, calls) = parse_mistral5_completion(raw, &tools);
        assert_eq!(think.as_deref(), Some("Need weather."));
        assert_eq!(text, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments_json, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn parses_tool_calls_with_literal_tag_in_args_prose_and_trailing_text() {
        let raw = r#"Mentioning [TOOL_CALLS] in prose before [TOOL_CALLS]write_file[ARGS]{"body":"contains [TOOL_CALLS] and [THINK]</s> literal"} trailing note.</s>"#;
        let tools = vec![serde_json::json!({"type":"function","function":{"name":"write_file"}})];
        let (think, text, calls) = parse_mistral5_completion(raw, &tools);
        assert_eq!(think, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        assert_eq!(
            calls[0].arguments_json,
            r#"{"body":"contains [TOOL_CALLS] and [THINK]</s> literal"}"#
        );
        assert_eq!(
            text,
            "Mentioning [TOOL_CALLS] in prose before  trailing note."
        );
        // Empty declared_tools must never fabricate tool_calls; non-object JSON args must be rejected.
        let (_, plain, no_calls) = parse_mistral5_completion(raw, &[]);
        assert_eq!(no_calls.len(), 0);
        assert!(plain.contains("[TOOL_CALLS]write_file"));
        let (_, _, bad_args) =
            parse_mistral5_completion("[TOOL_CALLS]write_file[ARGS][1,2,3]", &tools);
        assert_eq!(bad_args.len(), 0);
    }

    #[test]
    fn normalizes_anthropic_input_schema_tools_for_mistral_v15() {
        let an_tools = vec![
            serde_json::json!({
                "name": "read_file",
                "description": "Read file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "write_file",
                    "parameters": {"type": "object", "properties": {}}
                }
            }),
        ];
        let norm = normalize_mistral5_tools(&an_tools);
        assert_eq!(norm.len(), 2);
        assert_eq!(norm[0]["type"], "function");
        assert_eq!(norm[0]["function"]["name"], "read_file");
        assert_eq!(norm[0]["function"]["description"], "Read file");
        assert_eq!(norm[0]["function"]["parameters"]["required"][0], "path");
        assert_eq!(norm[1]["function"]["name"], "write_file");
    }

    #[test]
    fn coalesces_consecutive_system_blocks_into_single_system_prompt()
    -> Result<(), Box<dyn std::error::Error>> {
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let dir = std::env::temp_dir().join(format!(
            "oxil_m5_sys_coalesce_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir)?;
        let specials: Vec<serde_json::Value> = (0u32..40u32)
            .map(|rank| {
                let s = match rank {
                    1 => "<s>",
                    2 => "</s>",
                    3 => "[INST]",
                    4 => "[/INST]",
                    17 => "[SYSTEM_PROMPT]",
                    18 => "[/SYSTEM_PROMPT]",
                    34 => "[THINK]",
                    35 => "[/THINK]",
                    36 => "[MODEL_SETTINGS]",
                    37 => "[/MODEL_SETTINGS]",
                    _ => "<ctrl>",
                };
                serde_json::json!({"rank": rank, "token_str": s, "is_control": true})
            })
            .collect();
        let vocab: Vec<serde_json::Value> = (0u8..128u8)
            .map(|b| {
                let enc = format!(
                    "{}{}==",
                    B64[usize::from(b >> 2)] as char,
                    B64[usize::from((b & 0x03) << 4)] as char
                );
                serde_json::json!({"rank": u32::from(b), "token_bytes": enc})
            })
            .collect();
        let path = dir.join("tekken.json");
        std::fs::write(
            &path,
            serde_json::json!({
                "config": {
                    "pattern": ".*",
                    "default_vocab_size": 168,
                    "default_num_special_tokens": 40
                },
                "special_tokens": specials,
                "vocab": vocab
            })
            .to_string(),
        )?;
        let tok = TekkenTokenizer::load(&dir)?;
        let _ = std::fs::remove_dir_all(&dir);

        let msgs = vec![
            ChatMessage::text(ChatRole::System, "Block A"),
            ChatMessage::text(ChatRole::System, "Block B"),
            ChatMessage::text(ChatRole::User, "Hi"),
        ];
        let ids = encode_mistral5_chat(&tok, &msgs, None, ReasoningEffort::High);
        let sys_open_count = ids.iter().filter(|&&id| id == TokenId(17)).count();
        let sys_close_count = ids.iter().filter(|&&id| id == TokenId(18)).count();
        assert_eq!(sys_open_count, 1);
        assert_eq!(sys_close_count, 1);
        let decoded = tok.decode(&ids, false);
        assert!(decoded.contains("[SYSTEM_PROMPT]Block A\n\nBlock B[/SYSTEM_PROMPT]"));

        // `ReasoningEffort::Off` appends `[THINK][/THINK]` and preserves exact Turn-2 prefix match.
        let turn1 = encode_mistral5_chat(
            &tok,
            &[ChatMessage::text(ChatRole::User, "Ping")],
            None,
            ReasoningEffort::Off,
        );
        assert!(turn1.ends_with(&[TokenId(34), TokenId(35)]));
        let turn2 = encode_mistral5_chat(
            &tok,
            &[
                ChatMessage::text(ChatRole::User, "Ping"),
                ChatMessage::text(ChatRole::Assistant, "Pong"),
                ChatMessage::text(ChatRole::User, "Next"),
            ],
            None,
            ReasoningEffort::Off,
        );
        assert!(turn2.starts_with(&turn1));
        assert!(turn2.ends_with(&[TokenId(34), TokenId(35)]));
        Ok(())
    }

    #[test]
    fn recovers_bare_declared_tool_args_without_affecting_prose() {
        let tools = vec![serde_json::json!({
            "name": "Read",
            "description": "Read file",
            "input_schema": {"type": "object"}
        })];
        let raw = r#"[THINK]Inspect both files[/THINK]Read[ARGS]{"file_path":"/tmp/rails.md"}[TOOL_CALLS]Read[ARGS]{"file_path":"/tmp/general.md"}"#;
        let (think, text, calls) = parse_mistral5_completion(raw, &tools);
        assert_eq!(think.as_deref(), Some("Inspect both files"));
        assert_eq!(text, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "Read");
        assert_eq!(calls[0].arguments["file_path"], "/tmp/rails.md");
        assert_eq!(calls[1].name, "Read");
        assert_eq!(calls[1].arguments["file_path"], "/tmp/general.md");

        // Prose with undeclared tool or invalid JSON after `[ARGS]` remains untouched text.
        let prose = r#"UnknownTool[ARGS]{"a":1} and Read[ARGS]not-json stays text."#;
        let (_, prose_text, prose_calls) = parse_mistral5_completion(prose, &tools);
        assert_eq!(prose_calls.len(), 0);
        assert_eq!(prose_text, prose);
    }

    #[test]
    fn preserves_raw_tool_json_key_order_and_spacing_for_hot_live() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "write_file"}
        })];
        let raw_args = r#"{"z_key": 1, "a_key": "hello world"}"#;
        let raw = format!("[THINK]Check[/THINK][TOOL_CALLS]write_file[ARGS]{raw_args}</s>");
        let (_, _, calls) = parse_mistral5_completion(&raw, &tools);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments_json, raw_args);
        assert_eq!(calls[0].arguments["z_key"], 1);
        assert_eq!(calls[0].arguments["a_key"], "hello world");
    }

    #[test]
    fn span_cache_replays_non_canonical_assistant_tokens_across_turns()
    -> Result<(), Box<dyn std::error::Error>> {
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let dir = std::env::temp_dir().join(format!(
            "oxil_m5_span_cache_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir)?;
        let specials: Vec<serde_json::Value> = (0u32..40u32)
            .map(|rank| {
                let s = match rank {
                    1 => "<s>",
                    2 => "</s>",
                    3 => "[INST]",
                    4 => "[/INST]",
                    9 => "[TOOL_CALLS]",
                    32 => "[ARGS]",
                    34 => "[THINK]",
                    35 => "[/THINK]",
                    36 => "[MODEL_SETTINGS]",
                    37 => "[/MODEL_SETTINGS]",
                    _ => "<ctrl>",
                };
                serde_json::json!({"rank": rank, "token_str": s, "is_control": true})
            })
            .collect();
        let mut vocab: Vec<serde_json::Value> = (0u8..128u8)
            .map(|b| {
                let enc = format!(
                    "{}{}==",
                    B64[usize::from(b >> 2)] as char,
                    B64[usize::from((b & 0x03) << 4)] as char
                );
                serde_json::json!({"rank": u32::from(b), "token_bytes": enc})
            })
            .collect();
        // Add merged token "ab" (rank 128 => TokenId(168)) so greedy BPE merges "ab", while
        // temp>0 sampling can emit split tokens ['a' (40+97=137), 'b' (40+98=138)].
        vocab.push(serde_json::json!({"rank": 128u32, "token_bytes": "YWI="}));
        std::fs::write(
            dir.join("tekken.json"),
            serde_json::json!({
                "config": {
                    "pattern": ".*",
                    "default_vocab_size": 169,
                    "default_num_special_tokens": 40
                },
                "special_tokens": specials,
                "vocab": vocab
            })
            .to_string(),
        )?;
        let tok = TekkenTokenizer::load(&dir)?;
        let _ = std::fs::remove_dir_all(&dir);

        // Greedy BPE produces merged TokenId(168) for "ab".
        assert_eq!(tok.encode_ordinary("ab"), vec![TokenId(168)]);
        // Simulated temp>0 completion emitted split [137, 138] inside [THINK] and [ARGS].
        let raw_completion: Vec<u32> = vec![
            34,
            137,
            138,
            35, // [THINK]ab[/THINK]
            9,
            137,
            32, // [TOOL_CALLS]a[ARGS]
            40 + u32::from(b'{'),
            40 + u32::from(b'"'),
            137,
            138,
            40 + u32::from(b'"'),
            40 + u32::from(b':'),
            40 + u32::from(b'1'),
            40 + u32::from(b'}'),
            2, // </s>
        ];
        let cache = M5ExactSpanCache::new();
        cache.record_completion(&tok, &raw_completion);

        let mut asst = ChatMessage::text(ChatRole::Assistant, "");
        asst.reasoning_content = Some("ab".to_owned());
        asst.tool_calls = vec![crate::ChatToolCall {
            id: "c0".to_owned(),
            name: "a".to_owned(),
            arguments: r#"{"ab":1}"#.to_owned(),
        }];
        let msgs = vec![
            ChatMessage::text(ChatRole::User, "hi"),
            asst,
            ChatMessage::text(ChatRole::Tool, "ok"),
        ];
        let without_cache = encode_mistral5_chat(&tok, &msgs, None, ReasoningEffort::High);
        let with_cache = encode_mistral5_chat_with_span_cache(
            &tok,
            &msgs,
            None,
            ReasoningEffort::High,
            Some(&cache),
        );
        assert!(without_cache.contains(&TokenId(168)));
        assert!(!with_cache.contains(&TokenId(168)));
        assert!(
            with_cache
                .windows(4)
                .any(|w| w == [TokenId(34), TokenId(137), TokenId(138), TokenId(35)])
        );
        Ok(())
    }
}
