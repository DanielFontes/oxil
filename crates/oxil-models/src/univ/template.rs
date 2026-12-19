//! Chat template rendering and `<atem:function_calls>` / recipient completion parsing for
//! Meta `Muse Glimmer` (`1.0` & `1.5`) and Universal Transformer families (`Llama`, `Qwen2/3`, `Gemma`, `Mistral`).

use std::fmt::Write as _;

use serde_json::{Map, Value};

use crate::univ::spec::UnivFamily;
use crate::{ChatMessage, ChatRole, ParsedToolCall, ReasoningEffort};

/// Parsed visible text, reasoning trace, and structured tool calls from a Universal completion.
#[derive(Debug, Clone, Default)]
pub struct UnivParsedCompletion {
    /// Visible assistant response (`to=user` + `to=commentary` on Muse Glimmer).
    pub content: String,
    /// Private reasoning trace (`to=self` on Muse Glimmer, or `<think>...</think>`).
    pub reasoning: String,
    /// Structured tool calls parsed from `<atem:function_calls>` (Muse Glimmer) or `<tool_call>`.
    pub tool_calls: Vec<ParsedToolCall>,
}

fn esc_glimmer(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_attr(s: &str) -> String {
    esc_glimmer(s)
        .replace(['\r', '\n'], " ")
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn glimmer_strength(effort: ReasoningEffort) -> u32 {
    match effort {
        ReasoningEffort::Off | ReasoningEffort::Low => 8,
        ReasoningEffort::High => 256,
        ReasoningEffort::XHigh => 512,
    }
}

/// Renders a multi-turn chat prompt string for the target `UnivFamily`.
#[must_use]
pub fn render_universal_prompt(
    family: UnivFamily,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    effort: ReasoningEffort,
    enable_thinking: bool,
) -> String {
    match family {
        UnivFamily::MuseGlimmer => {
            render_muse_glimmer_prompt(messages, tools, effort, enable_thinking)
        }
        UnivFamily::Llama => render_llama3_prompt(messages),
        UnivFamily::Gemma2 | UnivFamily::Gemma3 => render_gemma_prompt(messages),
        UnivFamily::Mistral => render_mistral_inst_prompt(messages),
        UnivFamily::Qwen2 | UnivFamily::Qwen3 => render_chatml_prompt(messages, enable_thinking),
    }
}

fn render_glimmer_tool_defs(tools: &[Value]) -> String {
    let mut out = String::from(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
         You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
         <atem:function_calls>\n\
         <atem:invoke name=\"$FUNCTION_NAME\">\n\
         <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n\
         ...\n\
         </atem:invoke>\n\
         </atem:function_calls>\n\n\
         String and scalar parameters should be specified as is, while lists and objects should use JSON format. \
         Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
         Here are the functions available in JSONSchema format:\n\
         // Tool metadata\n\
         {\"name\": \"\", \"description\": \"\"}\n\
         // Function schemas",
    );
    for tool in tools {
        let f = tool.get("function").unwrap_or(tool);
        let name = f.get("name").and_then(Value::as_str).unwrap_or("");
        let desc = f.get("description").and_then(Value::as_str).unwrap_or("");
        let params = f.get("parameters").cloned().unwrap_or_else(|| {
            serde_json::json!({"type": "object", "properties": {}, "additionalProperties": false})
        });
        let name_j = serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_owned());
        let desc_j = serde_json::to_string(desc).unwrap_or_else(|_| "\"\"".to_owned());
        let params_j = serde_json::to_string(&params).unwrap_or_else(|_| "{}".to_owned());
        let _ = write!(
            out,
            "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
            esc_glimmer(&name_j),
            esc_glimmer(&desc_j),
            esc_glimmer(&params_j)
        );
    }
    out.push_str(
        "\n\nTool Use Constraints:\n\
         You can only invoke one tool call in a single message. To invoke multiple tools in parallel, \
         emit them across separate messages in the same assistant turn, one per message.",
    );
    out
}

fn render_glimmer_recipients(tools: Option<&[Value]>) -> String {
    let mut recips = vec!["\"self\"".to_owned(), "\"commentary\"".to_owned()];
    let mut out = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    if let Some(ts) = tools
        && !ts.is_empty()
    {
        let first = ts
            .first()
            .and_then(|t| t.get("function").unwrap_or(t).get("name"))
            .and_then(Value::as_str)
            .unwrap_or("tool");
        recips.push(format!("\"[func_name] (e.g., {})\"", esc_glimmer(first)));
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recips.push("\"user\"".to_owned());
    out.push_str(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
         # Valid recipients: ",
    );
    out.push_str(&recips.join(", "));
    out.push('.');
    out
}

fn render_muse_glimmer_prompt(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    effort: ReasoningEffort,
    enable_thinking: bool,
) -> String {
    let mut out = String::from("<|begin_of_text|>");
    let (sys_inst, rest) = match messages.first() {
        Some(m) if m.role == ChatRole::System => (Some(esc_glimmer(&m.content)), &messages[1..]),
        _ => (None, messages),
    };
    let mut sys_parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_owned(),
        "Knowledge cutoff: 2026-02-28.".to_owned(),
    ];
    if let Some(ref inst) = sys_inst
        && !inst.trim().is_empty()
    {
        sys_parts.push(inst.clone());
    }
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    if let Some(ts) = tools
        && !ts.is_empty()
    {
        sys_parts.push(render_glimmer_tool_defs(ts));
    }
    let strength = glimmer_strength(effort);
    if !sys_inst
        .as_deref()
        .is_some_and(|s| s.to_ascii_lowercase().contains("reasoning strength:"))
    {
        sys_parts.push(format!("Reasoning strength: {strength}."));
    }
    sys_parts.push(render_glimmer_recipients(tools));
    let _ = write!(
        out,
        "<|start|>system<|message|>{}<|eot|>",
        sys_parts.join("\n\n")
    );

    for m in rest {
        match m.role {
            ChatRole::System | ChatRole::Developer => {
                let _ = write!(
                    out,
                    "<|start|>system<|message|>{}<|eot|>",
                    esc_glimmer(&m.content)
                );
            }
            ChatRole::User => {
                let _ = write!(
                    out,
                    "<|start|>user<|message|>{}<|eot|>",
                    esc_glimmer(&m.content)
                );
            }
            ChatRole::Tool => {
                let raw_id = m.tool_call_id.as_deref().unwrap_or("");
                let resolved_name = messages
                    .iter()
                    .flat_map(|prev| prev.tool_calls.iter())
                    .find(|tc| !raw_id.is_empty() && tc.id == raw_id)
                    .map(|tc| tc.name.as_str());
                let tname = resolved_name
                    .or_else(|| (!raw_id.is_empty()).then_some(raw_id))
                    .unwrap_or("tool");
                let _ = write!(
                    out,
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>",
                    esc_glimmer(tname),
                    esc_attr(tname),
                    esc_glimmer(&m.content)
                );
            }
            ChatRole::Assistant => {
                if let Some(ref r) = m.reasoning_content
                    && !r.is_empty()
                {
                    let _ = write!(
                        out,
                        "<|start|>assistant to=self<|message|>{}<|eom|>",
                        esc_glimmer(r)
                    );
                }
                if m.tool_calls.is_empty() {
                    let _ = write!(
                        out,
                        "<|start|>assistant to=user<|message|>{}<|eot|>",
                        esc_glimmer(&m.content)
                    );
                } else {
                    if !m.content.is_empty() {
                        let _ = write!(
                            out,
                            "<|start|>assistant to=commentary<|message|>{}<|eom|>",
                            esc_glimmer(&m.content)
                        );
                    }
                    for (idx, tc) in m.tool_calls.iter().enumerate() {
                        let end = if idx + 1 == m.tool_calls.len() {
                            "<|eot|>"
                        } else {
                            "<|eom|>"
                        };
                        let _ = write!(
                            out,
                            "<|start|>assistant to={}<|message|>{}{end}",
                            esc_glimmer(&tc.name),
                            render_atem_call(&tc.name, &tc.arguments)
                        );
                    }
                }
            }
        }
    }

    // Direct zero-thinking prefix when explicitly disabled with no tools (e.g. `oxil bench`).
    if !enable_thinking && !has_tools {
        out.push_str("<|start|>assistant to=user<|message|>");
    } else {
        out.push_str("<|start|>assistant");
    }
    out
}

fn render_atem_call(name: &str, raw_args: &str) -> String {
    let mut out = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        esc_attr(name)
    );
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw_args) {
        for (k, v) in map {
            let _ = write!(out, "<atem:parameter name=\"{}\">", esc_attr(&k));
            match v {
                Value::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                Value::Null => out.push_str("null"),
                Value::String(s) => out.push_str(&esc_glimmer(&s)),
                other => out.push_str(&esc_glimmer(&other.to_string())),
            }
            out.push_str("</atem:parameter>\n");
        }
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

fn render_llama3_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<|begin_of_text|>");
    for m in messages {
        let role = match m.role {
            ChatRole::System | ChatRole::Developer => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::Tool => "ipython",
        };
        let _ = write!(
            out,
            "<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>",
            m.content
        );
    }
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    out
}

fn render_gemma_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<bos>");
    for m in messages {
        let role = match m.role {
            ChatRole::Assistant => "model",
            _ => "user",
        };
        let _ = write!(out, "<start_of_turn>{role}\n{}<end_of_turn>\n", m.content);
    }
    out.push_str("<start_of_turn>model\n");
    out
}

fn render_mistral_inst_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<s>");
    for m in messages {
        match m.role {
            ChatRole::Assistant => {
                let _ = write!(out, "{}</s>", m.content);
            }
            _ => {
                let _ = write!(out, "[INST] {} [/INST]", m.content);
            }
        }
    }
    out
}

fn render_chatml_prompt(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let mut out = String::new();
    for m in messages {
        let role = match m.role {
            ChatRole::System | ChatRole::Developer => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::Tool => "tool",
        };
        let _ = write!(out, "<|im_start|>{role}\n{}<|im_end|>\n", m.content);
    }
    out.push_str("<|im_start|>assistant\n");
    if !enable_thinking {
        out.push_str("<think>\n\n</think>\n\n");
    }
    out
}

/// Parses a raw Muse Glimmer assistant completion into `(reasoning, content, tool_calls)`.
#[must_use]
pub fn parse_glimmer_completion(raw: &str, prefilled_user: bool) -> UnivParsedCompletion {
    let mut res = UnivParsedCompletion::default();
    let full =
        if prefilled_user && !raw.trim_start().starts_with("to=") && !raw.contains("<|message|>") {
            format!(" to=user<|message|>{raw}")
        } else {
            raw.to_owned()
        };

    for seg in full.split("<|eom|>") {
        let seg = seg
            .trim_end_matches("<|eot|>")
            .trim_end_matches("<|end_of_text|>");
        if seg.trim().is_empty() {
            continue;
        }
        let cleaned = seg.strip_prefix("<|start|>assistant").unwrap_or(seg);
        let (header, body) = match cleaned.split_once("<|message|>") {
            Some((h, b)) => (h.trim(), b),
            None => ("to=user", cleaned),
        };
        let recipient = header.strip_prefix("to=").unwrap_or(header).trim();
        if recipient == "self" {
            if !res.reasoning.is_empty() {
                res.reasoning.push('\n');
            }
            res.reasoning.push_str(body);
        } else if body.contains("<atem:function_calls>") {
            res.tool_calls.extend(parse_atem_blocks(body));
        } else {
            res.content.push_str(body);
        }
    }
    res
}

/// Parses `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`.
#[must_use]
pub fn parse_atem_blocks(body: &str) -> Vec<ParsedToolCall> {
    let mut out = Vec::new();
    let mut rest = body;
    while let Some(inv_idx) = rest.find("<atem:invoke ") {
        rest = &rest[inv_idx + 13..];
        let Some(gt) = rest.find('>') else {
            break;
        };
        let attrs = &rest[..gt];
        let name = extract_xml_attr(attrs, "name").unwrap_or_default();
        rest = &rest[gt + 1..];
        let Some(end_inv) = rest.find("</atem:invoke>") else {
            break;
        };
        let inv_body = &rest[..end_inv];
        rest = &rest[end_inv + 14..];

        let mut args = Map::new();
        let mut p_rest = inv_body;
        while let Some(p_idx) = p_rest.find("<atem:parameter ") {
            p_rest = &p_rest[p_idx + 16..];
            let Some(pgt) = p_rest.find('>') else {
                break;
            };
            let pname = extract_xml_attr(&p_rest[..pgt], "name").unwrap_or_default();
            p_rest = &p_rest[pgt + 1..];
            let Some(pend) = p_rest.find("</atem:parameter>") else {
                break;
            };
            let raw_val = &p_rest[..pend];
            p_rest = &p_rest[pend + 17..];
            let val = parse_atem_param_value(raw_val);
            if !pname.is_empty() {
                args.insert(pname, val);
            }
        }
        if !name.is_empty() {
            let arguments = Value::Object(args);
            let arguments_json =
                serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_owned());
            out.push(ParsedToolCall {
                id: format!("call_oxil_univ_{}", out.len()),
                name,
                arguments,
                arguments_json,
            });
        }
    }
    out
}

fn extract_xml_attr(attrs: &str, key: &str) -> Option<String> {
    let pat = format!("{key}=\"");
    let start = attrs.find(&pat)? + pat.len();
    let end = attrs[start..].find('"')?;
    Some(
        attrs[start..start + end]
            .replace("&quot;", "\"")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&#39;", "'")
            .replace("&amp;", "&"),
    )
}

fn parse_atem_param_value(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed == "true" {
        return Value::Bool(true);
    }
    if trimmed == "false" {
        return Value::Bool(false);
    }
    if trimmed == "null" {
        return Value::Null;
    }
    let looks_json = (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'));
    if looks_json && let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return v;
    }
    if !trimmed.is_empty()
        && trimmed == raw
        && let Ok(n) = trimmed.parse::<i64>()
    {
        return Value::from(n);
    }
    Value::String(raw.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_muse_glimmer_reasoning_user_and_atem_tool_calls() {
        let raw = " to=self<|message|>Need to run tests.<|eom|>\
                   <|start|>assistant to=run_tests<|message|><atem:function_calls>\n\
                   <atem:invoke name=\"run_tests\">\n\
                   <atem:parameter name=\"crate\">oxil-models</atem:parameter>\n\
                   <atem:parameter name=\"verbose\">true</atem:parameter>\n\
                   <atem:parameter name=\"release\">false</atem:parameter>\n\
                   </atem:invoke>\n</atem:function_calls><|eot|>";
        let p = parse_glimmer_completion(raw, false);
        assert_eq!(p.reasoning, "Need to run tests.");
        assert_eq!(p.tool_calls.len(), 1);
        assert_eq!(p.tool_calls[0].name, "run_tests");
        assert_eq!(p.tool_calls[0].arguments["crate"], "oxil-models");
        assert_eq!(p.tool_calls[0].arguments["verbose"], true);
        assert_eq!(p.tool_calls[0].arguments["release"], false);
    }
}
