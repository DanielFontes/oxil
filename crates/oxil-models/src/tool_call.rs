//! Official `Qwen4` tool-calling protocol encoder (`encoding_qwen4.py`) and XML-ish response parser.

use std::collections::HashMap;
use std::io;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::chat_template::{ChatMessage, ChatRole, EncodeSegment};

/// Compact JSON formatter matching Python's default `json.dumps(..., ensure_ascii=False)`
/// separators (`", "` and `": "`). Combined with `serde_json`'s `preserve_order` feature,
/// serialized tool schemas and nested parameter values match `encoding_qwen4.py` byte-for-byte.
struct PythonJsonFormatter;

impl serde_json::ser::Formatter for PythonJsonFormatter {
    fn begin_array_value<W: io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: io::Write + ?Sized>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: io::Write + ?Sized>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}

/// Serializes `value` identically to Python's `json.dumps(value, ensure_ascii=False)`
/// (insertion key order preserved, `", "` and `": "` separators, UTF-8 verbatim).
#[must_use]
pub(crate) fn to_python_json(value: &Value) -> String {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PythonJsonFormatter);
    if value.serialize(&mut ser).is_ok()
        && let Ok(s) = String::from_utf8(buf)
    {
        return s;
    }
    serde_json::to_string(value).unwrap_or_default()
}

const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// Historical or outgoing assistant function call stored on a [`ChatMessage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatToolCall {
    /// Call identifier linking assistant invocation to subsequent `tool` result messages.
    pub id: String,
    /// Invoked function name.
    pub name: String,
    /// JSON-encoded argument object string (e.g. `{"path":"src/main.rs"}`).
    pub arguments: String,
}

/// Parsed tool invocation extracted from a `<tool_call>...</tool_call>` model emission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    /// Generated call ID (`call_oxil_<req>_<idx>`).
    pub id: String,
    /// Invoked function name.
    pub name: String,
    /// Parsed JSON object of typed arguments (`Anthropic` `input`).
    pub arguments: Value,
    /// Canonical JSON string of arguments (`OpenAI` `function.arguments`).
    pub arguments_json: String,
}

/// Normalizes a raw `OpenAI` or Anthropic tool schema JSON into `Qwen4`'s canonical
/// `{"type":"function","function":{...}}` form matching `Qwen4ChatEncoder._normalize_tools`.
#[must_use]
pub fn normalize_tool_schema(raw: &Value) -> Option<Value> {
    let obj = raw.as_object()?;
    if obj.get("type").and_then(Value::as_str) == Some("function") && obj.contains_key("function") {
        return Some(raw.clone());
    }
    if let Some(func) = obj.get("function") {
        return Some(serde_json::json!({ "type": "function", "function": func }));
    }
    // Anthropic tool definition: `{ name, description, input_schema }` -> OpenAI function schema.
    if obj.contains_key("name") && obj.contains_key("input_schema") {
        let mut func = Map::new();
        if let Some(n) = obj.get("name") {
            func.insert("name".to_owned(), n.clone());
        }
        if let Some(d) = obj.get("description") {
            func.insert("description".to_owned(), d.clone());
        }
        if let Some(p) = obj.get("input_schema") {
            func.insert("parameters".to_owned(), p.clone());
        }
        return Some(serde_json::json!({ "type": "function", "function": Value::Object(func) }));
    }
    Some(serde_json::json!({ "type": "function", "function": raw }))
}

/// Renders the `# Tools` system instruction block matching `Qwen4ChatEncoder._render_tools_block`.
pub(crate) fn append_tools_block_segments(segs: &mut Vec<EncodeSegment>, tools: &[Value]) {
    if tools.is_empty() {
        return;
    }
    segs.push(EncodeSegment::special(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    ));
    for tool in tools {
        let rendered = to_python_json(tool);
        segs.push(EncodeSegment::data(rendered));
        segs.push(EncodeSegment::special("\n"));
    }
    segs.push(EncodeSegment::special(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    ));
    segs.push(EncodeSegment::special(format!("{TOOL_CALL_OPEN}\n")));
    segs.push(EncodeSegment::data(
        "<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n",
    ));
    segs.push(EncodeSegment::special(TOOL_CALL_CLOSE));
}

/// Renders one historical assistant [`ChatToolCall`] matching `Qwen4ChatEncoder._tool_call_segments`.
pub(crate) fn append_tool_call_segments(segs: &mut Vec<EncodeSegment>, tc: &ChatToolCall) {
    let mut body = String::with_capacity(tc.name.len() + tc.arguments.len() + 64);
    body.push_str("<function=");
    body.push_str(&tc.name);
    body.push_str(">\n");

    let pairs = normalize_arguments(&tc.arguments);
    for (k, v) in pairs {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        body.push_str(&value_as_text(&v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");

    segs.push(EncodeSegment::special(format!("{TOOL_CALL_OPEN}\n")));
    segs.push(EncodeSegment::data(body));
    segs.push(EncodeSegment::special(TOOL_CALL_CLOSE));
}

fn normalize_arguments(raw: &str) -> Vec<(String, Value)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(map)) => map.into_iter().collect(),
        Ok(Value::Array(items)) => {
            let mut pairs = Vec::new();
            for item in items {
                if let Value::Object(map) = item {
                    pairs.extend(map);
                }
            }
            pairs
        }
        Ok(other) => vec![(String::new(), other)],
        Err(_) => vec![(String::new(), Value::String(raw.to_owned()))],
    }
}

fn value_as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => to_python_json(other),
    }
}

/// Reorders consecutive `tool` turns to match the preceding assistant's `tool_calls` order by
/// `tool_call_id` (matching `Qwen4ChatEncoder._reorder_tool_results`).
#[must_use]
pub(crate) fn reorder_tool_results(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_pos: HashMap<String, usize> = HashMap::new();
    let mut i = 0usize;

    while i < messages.len() {
        let msg = &messages[i];
        if msg.role == ChatRole::Assistant {
            id_pos.clear();
            for (pos, tc) in msg.tool_calls.iter().enumerate() {
                if !tc.id.is_empty() {
                    id_pos.entry(tc.id.clone()).or_insert(pos);
                }
            }
            out.push(msg.clone());
            i += 1;
            continue;
        }
        if msg.role != ChatRole::Tool {
            out.push(msg.clone());
            i += 1;
            continue;
        }

        let start = i;
        while i < messages.len() && messages[i].role == ChatRole::Tool {
            i += 1;
        }
        let run = &messages[start..i];
        let mut keyed: Vec<(usize, usize, &ChatMessage)> = Vec::with_capacity(run.len());
        let mut all_resolved = true;
        for (off, tm) in run.iter().enumerate() {
            if let Some(cid) = tm.tool_call_id.as_deref()
                && let Some(&pos) = id_pos.get(cid)
            {
                keyed.push((pos, off, tm));
            } else {
                all_resolved = false;
                break;
            }
        }
        if all_resolved {
            keyed.sort_by_key(|&(pos, off, _)| (pos, off));
            for (_, _, tm) in keyed {
                out.push(tm.clone());
            }
        } else {
            out.extend(run.iter().cloned());
        }
    }
    out
}

/// Parses the inner text between `<tool_call>` and `</tool_call>` control tokens matching
/// `encoding_qwen4.py::_TOOLCALL_RE` and `_parse_parameters`.
#[must_use]
pub fn parse_qwen4_tool_call_body(inner: &str, call_id: String) -> Option<ParsedToolCall> {
    parse_qwen4_tool_call_body_with_tools(inner, call_id, &[])
}

/// Schema-aware variant of [`parse_qwen4_tool_call_body`]: consults `tools` so parameters
/// declared as `"type": "string"` preserve literal `"True"`/`"False"` text verbatim while
/// `"boolean"` or untyped parameters coerce Python `True`/`False` literals to JSON booleans.
#[must_use]
pub fn parse_qwen4_tool_call_body_with_tools(
    inner: &str,
    call_id: String,
    tools: &[Value],
) -> Option<ParsedToolCall> {
    let trimmed = strip_optional_code_fence(inner.trim());
    if trimmed.starts_with('{') {
        return parse_json_tool_call_fallback(trimmed, call_id, tools);
    }
    let after_open = trimmed.strip_prefix("<function=")?;
    let name_end = after_open.find('>')?;
    let name = after_open[..name_end].trim().to_owned();
    if name.is_empty() {
        return None;
    }
    let after_name = &after_open[name_end + 1..];
    let body_raw = after_name.trim_start_matches(['\r', '\n']);
    // Only strip a true outer closing `</function>` tag (never match literal `"</function>"`
    // inside a parameter value editing XML/code files).
    let params_body = if let Some(prefix) = body_raw.trim_end().strip_suffix("</function>") {
        prefix
    } else if !tools.is_empty() {
        if has_declared_tool(tools, &name) {
            body_raw
        } else {
            return None;
        }
    } else if body_raw.contains("<parameter=") || body_raw.trim().is_empty() {
        body_raw
    } else {
        return None;
    };

    let param_props = find_tool_properties(tools, &name);
    let args_map = parse_parameters(params_body, param_props);
    let arguments = Value::Object(args_map);
    let arguments_json = serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_owned());
    Some(ParsedToolCall {
        id: call_id,
        name,
        arguments,
        arguments_json,
    })
}

/// Returns `true` if `fn_name` matches a tool declared in OpenAI or Anthropic `tools` schemas.
#[must_use]
pub fn has_declared_tool(tools: &[Value], fn_name: &str) -> bool {
    tools.iter().any(|tool| {
        let Some(obj) = tool.as_object() else {
            return false;
        };
        let func = obj
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        func.get("name").and_then(Value::as_str) == Some(fn_name)
    })
}

fn strip_optional_code_fence(s: &str) -> &str {
    let Some(rest) = s.strip_prefix("```") else {
        return s;
    };
    let Some(nl) = rest.find('\n') else {
        return s;
    };
    let body = &rest[nl + 1..];
    body.strip_suffix("```").map_or(s, str::trim)
}

fn parse_json_tool_call_fallback(
    trimmed: &str,
    call_id: String,
    tools: &[Value],
) -> Option<ParsedToolCall> {
    let parsed: Value = serde_json::from_str(trimmed).ok()?;
    let obj = parsed.as_object()?;
    let name = obj.get("name").and_then(Value::as_str)?.trim().to_owned();
    if name.is_empty() || (!tools.is_empty() && !has_declared_tool(tools, &name)) {
        return None;
    }
    let raw_args = obj
        .get("arguments")
        .or_else(|| obj.get("parameters"))
        .or_else(|| obj.get("input"));
    let args_val = match raw_args {
        Some(Value::Object(m)) => Value::Object(m.clone()),
        Some(Value::String(s)) if s.trim().is_empty() => Value::Object(Map::new()),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s).ok() {
            Some(Value::Object(m)) => Value::Object(m),
            _ => return None,
        },
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(_) => return None,
    };
    let arguments_json = serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_owned());
    Some(ParsedToolCall {
        id: call_id,
        name,
        arguments: args_val,
        arguments_json,
    })
}

fn find_tool_properties<'a>(tools: &'a [Value], fn_name: &str) -> Option<&'a Map<String, Value>> {
    for tool in tools {
        let obj = tool.as_object()?;
        let func = obj
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        if func.get("name").and_then(Value::as_str) != Some(fn_name) {
            continue;
        }
        let schema = func
            .get("parameters")
            .or_else(|| func.get("input_schema"))
            .and_then(Value::as_object)?;
        return schema.get("properties").and_then(Value::as_object);
    }
    None
}

fn param_is_strict_string(props: Option<&Map<String, Value>>, key: &str) -> bool {
    props
        .and_then(|p| p.get(key))
        .and_then(Value::as_object)
        .and_then(|s| s.get("type"))
        .and_then(Value::as_str)
        == Some("string")
}

fn parse_parameters(body: &str, props: Option<&Map<String, Value>>) -> Map<String, Value> {
    let mut args = Map::new();
    let mut cursor = body;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_tag = &cursor[p_start + "<parameter=".len()..];
        let Some(gt) = after_tag.find('>') else {
            break;
        };
        let key = after_tag[..gt].trim().to_owned();
        if !is_valid_param_key(&key) {
            cursor = &after_tag[gt + 1..];
            continue;
        }
        let mut val_start = &after_tag[gt + 1..];
        if let Some(rest) = val_start.strip_prefix("\r\n") {
            val_start = rest;
        } else if let Some(rest) = val_start.strip_prefix('\n') {
            val_start = rest;
        }

        let (mut raw_val, next_cursor) = if let Some(close_idx) = val_start.find("</parameter>") {
            (
                &val_start[..close_idx],
                &val_start[close_idx + "</parameter>".len()..],
            )
        } else if let Some(next_p) = find_line_anchored_param(val_start, props) {
            (&val_start[..next_p], &val_start[next_p..])
        } else {
            (val_start, "")
        };
        if let Some(stripped) = raw_val.strip_suffix("\r\n") {
            raw_val = stripped;
        } else if let Some(stripped) = raw_val.strip_suffix('\n') {
            raw_val = stripped;
        }
        let parsed = parse_parameter_value(raw_val, param_is_strict_string(props, &key));
        args.insert(key, parsed);
        cursor = next_cursor;
    }
    args
}

fn is_valid_param_key(key: &str) -> bool {
    !key.is_empty()
        && !key
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '{' | '}'))
}

fn find_line_anchored_param(val: &str, props: Option<&Map<String, Value>>) -> Option<usize> {
    let mut scan = 0usize;
    while let Some(rel) = val[scan..].find("\n<parameter=") {
        let tag_pos = scan + rel + 1;
        let after = &val[tag_pos + "<parameter=".len()..];
        if let Some(gt) = after.find('>') {
            let cand_key = after[..gt].trim();
            if is_valid_param_key(cand_key) && props.is_none_or(|p| p.contains_key(cand_key)) {
                return Some(tag_pos);
            }
        }
        scan = tag_pos + 1;
    }
    None
}

fn parse_parameter_value(raw_val: &str, force_string: bool) -> Value {
    if force_string {
        return Value::String(raw_val.to_owned());
    }
    if let Ok(v) = serde_json::from_str::<Value>(raw_val) {
        return v;
    }
    match raw_val.trim() {
        "True" => Value::Bool(true),
        "False" => Value::Bool(false),
        _ => Value::String(raw_val.to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multi_param_typed_and_zero_param_qwen4_tool_calls() {
        let body = "\n<function=edit_file>\n\
                    <parameter=path>\nsrc/main.rs\n</parameter>\n\
                    <parameter=line>\n42\n</parameter>\n\
                    <parameter=dry_run>\nfalse\n</parameter>\n\
                    <parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n\
                    </function>\n";
        let parsed = parse_qwen4_tool_call_body(body, "call_1".to_owned());
        assert!(parsed.is_some(), "expected valid parsed tool call");
        if let Some(tc) = parsed {
            assert_eq!(tc.id, "call_1");
            assert_eq!(tc.name, "edit_file");
            assert_eq!(tc.arguments["path"], "src/main.rs");
            assert_eq!(tc.arguments["line"], 42);
            assert_eq!(tc.arguments["dry_run"], false);
            assert_eq!(tc.arguments["tags"], serde_json::json!(["a", "b"]));
            // Key insertion order must be preserved (never alphabetically scrambled).
            assert_eq!(
                tc.arguments_json,
                r#"{"path":"src/main.rs","line":42,"dry_run":false,"tags":["a","b"]}"#
            );
        }

        let empty = parse_qwen4_tool_call_body("\n<function=ping>\n</function>\n", "call_2".into());
        assert_eq!(
            empty.map(|t| (t.name, t.arguments_json)),
            Some(("ping".to_owned(), "{}".to_owned()))
        );
    }

    #[test]
    fn normalizes_anthropic_tool_schema_to_qwen4_function_format() {
        let anthropic = serde_json::json!({
            "name": "read_file",
            "description": "Reads a file",
            "input_schema": {
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }
        });
        let norm = normalize_tool_schema(&anthropic);
        assert_eq!(
            norm,
            Some(serde_json::json!({
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Reads a file",
                    "parameters": {
                        "type": "object",
                        "properties": { "path": { "type": "string" } },
                        "required": ["path"]
                    }
                }
            }))
        );
    }

    #[test]
    fn python_json_formatter_preserves_insertion_order_and_python_separators() {
        let raw = r#"{"type":"function","function":{"name":"write","description":"Write file (café)","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"],"extra":{},"empty":[]}}}"#;
        let val: Value = serde_json::from_str(raw).unwrap_or(Value::Null);
        let rendered = to_python_json(&val);
        assert_eq!(
            rendered,
            r#"{"type": "function", "function": {"name": "write", "description": "Write file (café)", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"], "extra": {}, "empty": []}}}"#
        );

        // Turn-2 replay of multi-param tool call preserves `path` before `content` and Python spacing for nested objects.
        let body = "\n<function=edit>\n\
                    <parameter=path>\na.ts\n</parameter>\n\
                    <parameter=edits>\n[{\"old\": \"x\", \"new\": \"y\"}]\n</parameter>\n\
                    </function>\n";
        let parsed = parse_qwen4_tool_call_body(body, "call_9".to_owned());
        assert!(parsed.is_some());
        if let Some(tc) = parsed {
            let mut segs = Vec::new();
            append_tool_call_segments(
                &mut segs,
                &ChatToolCall {
                    id: tc.id,
                    name: tc.name,
                    arguments: tc.arguments_json,
                },
            );
            let combined: String = segs.into_iter().map(|s| s.text).collect();
            assert_eq!(
                combined,
                "<tool_call>\n<function=edit>\n\
                 <parameter=path>\na.ts\n</parameter>\n\
                 <parameter=edits>\n[{\"old\": \"x\", \"new\": \"y\"}]\n</parameter>\n\
                 </function>\n</tool_call>"
            );
        }
    }

    #[test]
    fn parses_python_capitalized_booleans_without_corrupting_quoted_strings() {
        let body = "\n<function=set_flag>\n\
                    <parameter=enabled>\nTrue\n</parameter>\n\
                    <parameter=disabled>\nFalse\n</parameter>\n\
                    <parameter=literal_str>\n\"True\"\n</parameter>\n\
                    <parameter=retries>\n3\n</parameter>\n\
                    </function>\n";
        let tc = parse_qwen4_tool_call_body(body, "call_bool".to_owned());
        assert!(tc.is_some());
        if let Some(tc) = tc {
            assert_eq!(tc.arguments["enabled"], Value::Bool(true));
            assert_eq!(tc.arguments["disabled"], Value::Bool(false));
            assert_eq!(
                tc.arguments["literal_str"],
                Value::String("True".to_owned())
            );
            assert_eq!(tc.arguments["retries"], serde_json::json!(3));
            assert_eq!(
                tc.arguments_json,
                r#"{"enabled":true,"disabled":false,"literal_str":"True","retries":3}"#
            );
        }
    }

    #[test]
    fn schema_aware_parser_preserves_string_true_and_coerces_bool_true() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "edit_flag",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "old_string": { "type": "string" },
                        "enabled": { "type": "boolean" },
                        "count": { "type": "integer" }
                    }
                }
            }
        })];
        let body = "\n<function=edit_flag>\n\
                    <parameter=old_string>\nTrue\n</parameter>\n\
                    <parameter=enabled>\nTrue\n</parameter>\n\
                    <parameter=count>\n5\n</parameter>\n\
                    </function>\n";
        let tc = parse_qwen4_tool_call_body_with_tools(body, "call_schema".to_owned(), &tools);
        assert!(tc.is_some());
        if let Some(tc) = tc {
            assert_eq!(tc.arguments["old_string"], Value::String("True".to_owned()));
            assert_eq!(tc.arguments["enabled"], Value::Bool(true));
            assert_eq!(tc.arguments["count"], serde_json::json!(5));
        }
    }

    #[test]
    fn tolerant_parser_handles_whitespace_missing_closes_and_json_fallback() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" }, "limit": { "type": "integer" } }
                }
            }
        })];
        // Leading spaces/tabs + missing `</function>` + missing final `</parameter>`.
        let messy = "  \t<function=read_file>\n\
                     <parameter=path>\nsrc/lib.rs\n</parameter>\n\
                     <parameter= limit >\n42\n";
        let tc = parse_qwen4_tool_call_body_with_tools(messy, "call_messy".into(), &tools);
        assert!(tc.is_some(), "messy XML tool call should recover");
        if let Some(tc) = tc {
            assert_eq!(tc.name, "read_file");
            assert_eq!(tc.arguments["path"], "src/lib.rs");
            assert_eq!(tc.arguments["limit"], 42);
        }

        // JSON object fallback (object and stringified arguments).
        let json_obj = r#"  {"name": "read_file", "arguments": {"path": "a.rs"}}  "#;
        let tc2 = parse_qwen4_tool_call_body_with_tools(json_obj, "call_j1".into(), &tools);
        assert!(tc2.is_some(), "JSON object fallback should parse");
        if let Some(tc2) = tc2 {
            assert_eq!(tc2.name, "read_file");
            assert_eq!(tc2.arguments["path"], "a.rs");
        }

        let json_str = r#"{"name": "read_file", "arguments": "{\"path\":\"b.rs\"}"}"#;
        let tc3 = parse_qwen4_tool_call_body_with_tools(json_str, "call_j2".into(), &tools);
        assert!(tc3.is_some(), "stringified JSON arguments should parse");
        if let Some(tc3) = tc3 {
            assert_eq!(tc3.name, "read_file");
            assert_eq!(tc3.arguments["path"], "b.rs");
        }

        // Unknown tool in JSON fallback must be rejected when declared tools exist.
        let bad = r#"{"name": "undeclared_fn", "arguments": {}}"#;
        assert!(parse_qwen4_tool_call_body_with_tools(bad, "call_bad".into(), &tools).is_none());

        // Code payload containing literal `</function>` and `<parameter=` must NOT be truncated.
        let code_body = "\n<function=read_file>\n<parameter=path>\n\
                         let x = s.find(\"<parameter=\"); // </function>\n</parameter>\n";
        let tc4 = parse_qwen4_tool_call_body_with_tools(code_body, "call_code".into(), &tools);
        assert!(tc4.is_some());
        if let Some(tc4) = tc4 {
            assert_eq!(
                tc4.arguments["path"],
                "let x = s.find(\"<parameter=\"); // </function>"
            );
        }

        // JSON fallback with markdown fence and `"input"` / `"parameters"` key.
        let fenced = "```json\n{\"name\":\"read_file\",\"input\":{\"path\":\"c.rs\"}}\n```";
        let tc5 = parse_qwen4_tool_call_body_with_tools(fenced, "call_fence".into(), &tools);
        assert!(tc5.is_some());
        if let Some(tc5) = tc5 {
            assert_eq!(tc5.arguments["path"], "c.rs");
        }
    }
}
