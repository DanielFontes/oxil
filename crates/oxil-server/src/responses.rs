//! `OpenAI` Responses API (`POST /v1/responses`) compatibility shim shared across all three
//! inference routers (`Qwen4`, `Universal Direct Metal 4`, and `Mistral 5`).
//!
//! Translates `POST /v1/responses` payloads (`instructions`, `input` string/items, flat function
//! `tools`, `tool_choice`, `text.format`, `reasoning`, `max_output_tokens`, JSON & SSE streaming)
//! onto the existing `/v1/chat/completions` engines, making `oxil-server` drop-in for UK AISI
//! `Inspect AI` (`0.3.298+`), `Codex CLI`, and modern `OpenAI` SDK clients (Issue #73).

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use oxil_engine::EngineError;
use serde_json::{Map, Value, json};

use crate::compat::CompatJson;
use crate::mistral5_routes::{Mistral5AppState, m5_chat_handler};
use crate::openai::chat_completions_handler;
use crate::responses_sse::adapt_chat_sse_to_responses_sse;
use crate::routes::{ApiError, AppState};
use crate::schema::ChatCompletionRequest;
use crate::sse::{next_request_id, unix_timestamp_secs};
use crate::univ_routes::{TelemetryPath, UniversalAppState, univ_chat_completions};

const MAX_RESPONSE_JSON_BYTES: usize = 64 * 1024 * 1024;

/// Handles `POST /v1/responses` on the `Qwen4` router.
pub(crate) async fn qwen4_responses_handler(
    State(state): State<Arc<AppState>>,
    CompatJson(raw): CompatJson<Value>,
) -> Result<Response, ApiError> {
    let (chat_req, want_stream) = translate_responses_request(&raw)?;
    let chat_resp = chat_completions_handler(State(state), CompatJson(chat_req)).await?;
    adapt_chat_http_response(chat_resp, want_stream).await
}

/// Handles `POST /v1/responses` on the `Universal Direct Metal 4` router.
pub(crate) async fn univ_responses_handler(
    State(state): State<Arc<UniversalAppState>>,
    telemetry: Option<axum::Extension<TelemetryPath>>,
    CompatJson(raw): CompatJson<Value>,
) -> Result<Response, ApiError> {
    let (chat_req, want_stream) = translate_responses_request(&raw)?;
    let chat_resp = univ_chat_completions(State(state), telemetry, CompatJson(chat_req)).await?;
    adapt_chat_http_response(chat_resp, want_stream).await
}

/// Handles `POST /v1/responses` on the `Mistral 5` router.
pub(crate) async fn m5_responses_handler(
    State(state): State<Arc<Mistral5AppState>>,
    CompatJson(raw): CompatJson<Value>,
) -> Result<Response, ApiError> {
    let (chat_req, want_stream) = translate_responses_request(&raw)?;
    let chat_resp = m5_chat_handler(State(state), CompatJson(chat_req)).await?;
    adapt_chat_http_response(chat_resp, want_stream).await
}

async fn adapt_chat_http_response(resp: Response, want_stream: bool) -> Result<Response, ApiError> {
    if !resp.status().is_success() {
        return Ok(resp);
    }
    if want_stream {
        return Ok(adapt_chat_sse_to_responses_sse(resp.into_body()));
    }
    let bytes = axum::body::to_bytes(resp.into_body(), MAX_RESPONSE_JSON_BYTES)
        .await
        .map_err(|e| {
            ApiError(EngineError::InvalidRequest(format!(
                "failed to read chat response body: {e}"
            )))
        })?;
    let chat_json: Value = serde_json::from_slice(&bytes).map_err(|e| {
        ApiError(EngineError::InvalidRequest(format!(
            "invalid chat completion JSON: {e}"
        )))
    })?;
    let resp_id = format!("resp_oxil_{}", next_request_id().0);
    Ok(Json(convert_chat_json_to_response(&chat_json, &resp_id)).into_response())
}

/// Translates an `OpenAI` Responses API request object into a [`ChatCompletionRequest`].
pub(crate) fn translate_responses_request(
    raw: &Value,
) -> Result<(ChatCompletionRequest, bool), ApiError> {
    let obj = raw.as_object().ok_or_else(|| {
        ApiError(EngineError::InvalidRequest(
            "`/v1/responses` request body must be a JSON object".into(),
        ))
    })?;

    if obj
        .get("previous_response_id")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Err(ApiError(EngineError::InvalidRequest(
            "`previous_response_id` is not supported on stateless local `oxil-server`; \
             send the full conversation in `input` (or set `store: false`)"
                .into(),
        )));
    }

    let mut messages = Vec::new();
    if let Some(instr) = obj.get("instructions").and_then(Value::as_str)
        && !instr.is_empty()
    {
        messages.push(json!({ "role": "system", "content": instr }));
    }

    let input = obj.get("input").ok_or_else(|| {
        ApiError(EngineError::InvalidRequest(
            "`/v1/responses` request requires an `input` field".into(),
        ))
    })?;
    append_input_messages(input, &mut messages)?;
    if messages.is_empty() {
        return Err(ApiError(EngineError::InvalidRequest(
            "`input` must produce at least one message".into(),
        )));
    }

    let want_stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut chat_obj = Map::new();
    if let Some(model) = obj.get("model") {
        chat_obj.insert("model".to_owned(), model.clone());
    }
    chat_obj.insert("messages".to_owned(), Value::Array(messages));
    chat_obj.insert("stream".to_owned(), Value::Bool(want_stream));

    if let Some(max_out) = obj
        .get("max_output_tokens")
        .or_else(|| obj.get("max_completion_tokens"))
        .or_else(|| obj.get("max_tokens"))
        && !max_out.is_null()
    {
        chat_obj.insert("max_completion_tokens".to_owned(), max_out.clone());
    }

    if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
        let normalized: Vec<Value> = tools.iter().filter_map(normalize_responses_tool).collect();
        if !normalized.is_empty() {
            chat_obj.insert("tools".to_owned(), Value::Array(normalized));
        }
    }
    if let Some(tc) = obj.get("tool_choice")
        && !tc.is_null()
    {
        chat_obj.insert(
            "tool_choice".to_owned(),
            normalize_responses_tool_choice(tc),
        );
    }
    if let Some(fmt) = raw.pointer("/text/format")
        && !fmt.is_null()
    {
        chat_obj.insert("response_format".to_owned(), normalize_text_format(fmt));
    }

    for key in [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "seed",
        "stop",
        "parallel_tool_calls",
        "reasoning",
        "reasoning_effort",
        "enable_thinking",
        "preserve_thinking",
        "chat_template_kwargs",
        "extra_body",
    ] {
        if let Some(val) = obj.get(key)
            && !val.is_null()
        {
            chat_obj.insert(key.to_owned(), val.clone());
        }
    }

    let req: ChatCompletionRequest =
        serde_json::from_value(Value::Object(chat_obj)).map_err(|e| {
            ApiError(EngineError::InvalidRequest(format!(
                "invalid `/v1/responses` parameters: {e}"
            )))
        })?;
    Ok((req, want_stream))
}

fn append_input_messages(input: &Value, out: &mut Vec<Value>) -> Result<(), ApiError> {
    match input {
        Value::String(text) => {
            out.push(json!({ "role": "user", "content": text }));
            Ok(())
        }
        Value::Array(items) => {
            let mut pending_reasoning: Option<String> = None;
            for item in items {
                let Some(obj) = item.as_object() else {
                    if let Some(s) = item.as_str() {
                        out.push(json!({ "role": "user", "content": s }));
                    }
                    continue;
                };
                let kind = obj.get("type").and_then(Value::as_str).unwrap_or("message");
                match kind {
                    "reasoning" => {
                        let txt = extract_reasoning_item_text(obj);
                        if !txt.is_empty() {
                            pending_reasoning = Some(txt);
                        }
                    }
                    "function_call" => {
                        let call_id = obj
                            .get("call_id")
                            .or_else(|| obj.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let name = obj
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let arguments = match obj.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => serde_json::to_string(v).unwrap_or_default(),
                            None => "{}".to_owned(),
                        };
                        let tc = json!({
                            "id": call_id,
                            "type": "function",
                            "function": { "name": name, "arguments": arguments }
                        });
                        let merged = out.last_mut().is_some_and(|prev| {
                            if prev.get("role").and_then(Value::as_str) == Some("assistant")
                                && let Some(arr) =
                                    prev.get_mut("tool_calls").and_then(Value::as_array_mut)
                            {
                                arr.push(tc.clone());
                                return true;
                            }
                            false
                        });
                        if !merged {
                            let mut msg = json!({
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [tc]
                            });
                            if let (Some(r), Some(m)) =
                                (pending_reasoning.take(), msg.as_object_mut())
                            {
                                m.insert("reasoning_content".to_owned(), Value::String(r));
                            }
                            out.push(msg);
                        }
                    }
                    "function_call_output" => {
                        let call_id = obj
                            .get("call_id")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let content = match obj.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(Value::Array(parts)) => parts
                                .iter()
                                .filter_map(|p| {
                                    p.as_str().or_else(|| p.get("text").and_then(Value::as_str))
                                })
                                .collect::<Vec<_>>()
                                .join("\n"),
                            Some(other) => serde_json::to_string(other).unwrap_or_default(),
                            None => String::new(),
                        };
                        out.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": content,
                        }));
                    }
                    _ => {
                        let role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
                        let content = convert_responses_content(obj.get("content"));
                        let mut msg = json!({ "role": role, "content": content });
                        if role == "assistant"
                            && let (Some(r), Some(m)) =
                                (pending_reasoning.take(), msg.as_object_mut())
                        {
                            m.insert("reasoning_content".to_owned(), Value::String(r));
                        }
                        out.push(msg);
                    }
                }
            }
            Ok(())
        }
        _ => Err(ApiError(EngineError::InvalidRequest(
            "`input` must be a string or an array of input items".into(),
        ))),
    }
}

fn extract_reasoning_item_text(obj: &Map<String, Value>) -> String {
    let mut acc = String::new();
    for key in ["content", "summary"] {
        if let Some(arr) = obj.get(key).and_then(Value::as_array) {
            for part in arr {
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    if !acc.is_empty() {
                        acc.push('\n');
                    }
                    acc.push_str(t);
                }
            }
            if !acc.is_empty() {
                break;
            }
        }
    }
    acc
}

fn convert_responses_content(raw: Option<&Value>) -> Value {
    match raw {
        None | Some(Value::Null) => Value::String(String::new()),
        Some(Value::String(s)) => Value::String(s.clone()),
        Some(Value::Array(parts)) => {
            let mut mapped = Vec::with_capacity(parts.len());
            for p in parts {
                let Some(obj) = p.as_object() else {
                    if let Some(s) = p.as_str() {
                        mapped.push(json!({ "type": "text", "text": s }));
                    }
                    continue;
                };
                let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "input_text" | "output_text" | "text" => {
                        let text = obj.get("text").and_then(Value::as_str).unwrap_or("");
                        mapped.push(json!({ "type": "text", "text": text }));
                    }
                    "refusal" => {
                        let text = obj.get("refusal").and_then(Value::as_str).unwrap_or("");
                        mapped.push(json!({ "type": "text", "text": text }));
                    }
                    "input_image" | "image_url" => {
                        if let Some(url) = obj.get("image_url") {
                            mapped.push(json!({ "type": "image_url", "image_url": url }));
                        }
                    }
                    "input_audio" => {
                        if let Some(aud) = obj.get("input_audio") {
                            mapped.push(json!({ "type": "input_audio", "input_audio": aud }));
                        } else if let Some(data) = obj.get("data").and_then(Value::as_str) {
                            let fmt = obj.get("format").and_then(Value::as_str).unwrap_or("wav");
                            mapped.push(json!({
                                "type": "input_audio",
                                "input_audio": { "data": data, "format": fmt }
                            }));
                        }
                    }
                    _ => {
                        if let Some(text) = obj.get("text").and_then(Value::as_str) {
                            mapped.push(json!({ "type": "text", "text": text }));
                        }
                    }
                }
            }
            Value::Array(mapped)
        }
        Some(other) => Value::String(other.to_string()),
    }
}

fn normalize_responses_tool(tool: &Value) -> Option<Value> {
    let obj = tool.as_object()?;
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("function");
    if kind != "function" {
        return None;
    }
    if obj.get("function").is_some() {
        return Some(tool.clone());
    }
    let name = obj.get("name")?.as_str()?;
    let mut func = Map::new();
    func.insert("name".to_owned(), Value::String(name.to_owned()));
    if let Some(desc) = obj.get("description") {
        func.insert("description".to_owned(), desc.clone());
    }
    if let Some(params) = obj.get("parameters") {
        func.insert("parameters".to_owned(), params.clone());
    }
    if let Some(strict) = obj.get("strict") {
        func.insert("strict".to_owned(), strict.clone());
    }
    Some(json!({ "type": "function", "function": Value::Object(func) }))
}

fn normalize_responses_tool_choice(tc: &Value) -> Value {
    if let Some(obj) = tc.as_object()
        && obj.get("type").and_then(Value::as_str) == Some("function")
        && obj.get("function").is_none()
        && let Some(name) = obj.get("name").and_then(Value::as_str)
    {
        return json!({ "type": "function", "function": { "name": name } });
    }
    tc.clone()
}

fn normalize_text_format(fmt: &Value) -> Value {
    let Some(obj) = fmt.as_object() else {
        return fmt.clone();
    };
    if obj.get("type").and_then(Value::as_str) == Some("json_schema")
        && obj.get("json_schema").is_none()
    {
        let mut inner = Map::new();
        for k in ["name", "schema", "strict", "description"] {
            if let Some(v) = obj.get(k) {
                inner.insert(k.to_owned(), v.clone());
            }
        }
        return json!({ "type": "json_schema", "json_schema": Value::Object(inner) });
    }
    fmt.clone()
}

/// Converts Chat Completions `usage` into Responses API `usage` (`input_tokens` / `output_tokens`).
pub(crate) fn build_responses_usage(u: &Value) -> Value {
    let prompt = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
    let comp = u
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total = u
        .get("total_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(prompt + comp);
    let cached = u
        .pointer("/prompt_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    json!({
        "input_tokens": prompt,
        "output_tokens": comp,
        "total_tokens": total,
        "input_tokens_details": { "cached_tokens": cached },
        "output_tokens_details": { "reasoning_tokens": 0 },
    })
}

/// Converts a non-streaming `ChatCompletionResponse` JSON into an `OpenAI` Responses API object.
pub(crate) fn convert_chat_json_to_response(chat: &Value, resp_id: &str) -> Value {
    let created_at = chat
        .get("created")
        .and_then(Value::as_u64)
        .unwrap_or_else(unix_timestamp_secs);
    let model = chat
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let choice = chat
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first());
    let finish_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str)
        .unwrap_or("stop");
    let msg = choice.and_then(|c| c.get("message"));
    let content = msg
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let reasoning = msg
        .and_then(|m| m.get("reasoning_content"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let tool_calls = msg
        .and_then(|m| m.get("tool_calls"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(json!({
            "id": format!("rs_{resp_id}"),
            "type": "reasoning",
            "status": "completed",
            "summary": [{ "type": "summary_text", "text": reasoning }],
            "content": [{ "type": "reasoning_text", "text": reasoning }],
        }));
    }
    if !content.is_empty() || tool_calls.is_empty() {
        output.push(json!({
            "id": format!("msg_{resp_id}"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": content, "annotations": [] }],
        }));
    }
    for (idx, tc) in tool_calls.iter().enumerate() {
        let call_id = tc
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("call_{resp_id}_{idx}"), ToOwned::to_owned);
        let name = tc
            .pointer("/function/name")
            .and_then(Value::as_str)
            .unwrap_or("");
        let arguments = tc
            .pointer("/function/arguments")
            .and_then(Value::as_str)
            .unwrap_or("{}");
        output.push(json!({
            "id": format!("fc_{resp_id}_{idx}"),
            "type": "function_call",
            "status": "completed",
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
        }));
    }

    let is_incomplete = finish_reason == "length";
    let mut resp = json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": if is_incomplete { "incomplete" } else { "completed" },
        "model": model,
        "output": output,
        "output_text": content,
        "error": null,
        "incomplete_details": if is_incomplete {
            json!({ "reason": "max_output_tokens" })
        } else {
            Value::Null
        },
        "usage": chat
            .get("usage")
            .map_or_else(|| build_responses_usage(&Value::Null), build_responses_usage),
    });
    if let (Some(xo), Some(obj)) = (chat.get("x_oxil"), resp.as_object_mut())
        && !xo.is_null()
    {
        obj.insert("x_oxil".to_owned(), xo.clone());
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_inspect_ai_responses_request_with_tools_and_reasoning() -> Result<(), String> {
        let raw = json!({
            "model": "Mistral-5-OXIL-Lite",
            "instructions": "Answer concisely.",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{ "type": "input_text", "text": "Compute 17*23" }]
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "calc",
                    "arguments": "{\"expr\":\"17*23\"}"
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "391"
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "calc",
                    "description": "Evaluate math",
                    "parameters": { "type": "object", "properties": {} }
                }
            ],
            "tool_choice": { "type": "function", "name": "calc" },
            "reasoning": { "effort": "high" },
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "answer",
                    "schema": { "type": "object" },
                    "strict": true
                }
            },
            "max_output_tokens": 2048,
            "temperature": 0.0
        });
        let (chat, stream) = translate_responses_request(&raw).map_err(|e| e.0.to_string())?;
        assert!(!stream);
        assert_eq!(chat.model, "Mistral-5-OXIL-Lite");
        assert_eq!(chat.messages.len(), 4);
        assert_eq!(chat.messages[0].role, "system");
        assert_eq!(chat.messages[1].role, "user");
        assert_eq!(chat.messages[2].role, "assistant");
        assert_eq!(chat.messages[2].tool_calls.len(), 1);
        assert_eq!(chat.messages[2].tool_calls[0].function.name, "calc");
        assert_eq!(chat.messages[3].role, "tool");
        assert_eq!(chat.messages[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(chat.effective_max_tokens(), 2048);
        assert_eq!(chat.tools.len(), 1);
        assert_eq!(
            chat.tools[0]
                .pointer("/function/name")
                .and_then(Value::as_str),
            Some("calc")
        );
        assert_eq!(
            chat.tool_choice
                .as_ref()
                .and_then(|v| v.pointer("/function/name"))
                .and_then(Value::as_str),
            Some("calc")
        );
        assert_eq!(
            chat.response_format.as_ref().map(|r| r.kind.as_str()),
            Some("json_schema")
        );
        Ok(())
    }

    #[test]
    fn converts_chat_json_with_reasoning_and_tool_calls_to_responses_object() {
        let chat = json!({
            "id": "chatcmpl-oxil-1",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "Mistral-5-OXIL-Lite",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "The answer is 391.",
                    "reasoning_content": "17*23 = 391",
                    "tool_calls": [{
                        "id": "call_abc",
                        "type": "function",
                        "function": { "name": "submit", "arguments": "{\"val\":391}" }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 25,
                "total_tokens": 145,
                "prompt_tokens_details": { "cached_tokens": 100 }
            }
        });
        let resp = convert_chat_json_to_response(&chat, "resp_test_1");
        assert_eq!(resp.get("object").and_then(Value::as_str), Some("response"));
        assert_eq!(
            resp.get("status").and_then(Value::as_str),
            Some("completed")
        );
        assert_eq!(
            resp.get("output_text").and_then(Value::as_str),
            Some("The answer is 391.")
        );
        let out = resp.get("output").and_then(Value::as_array);
        assert_eq!(out.map(Vec::len), Some(3));
        assert_eq!(
            resp.pointer("/output/0/type").and_then(Value::as_str),
            Some("reasoning")
        );
        assert_eq!(
            resp.pointer("/output/1/type").and_then(Value::as_str),
            Some("message")
        );
        assert_eq!(
            resp.pointer("/output/2/type").and_then(Value::as_str),
            Some("function_call")
        );
        assert_eq!(
            resp.pointer("/usage/input_tokens_details/cached_tokens")
                .and_then(Value::as_u64),
            Some(100)
        );
    }

    #[test]
    fn rejects_previous_response_id_cleanly() {
        let err = translate_responses_request(&json!({
            "input": "hello",
            "previous_response_id": "resp_123"
        }));
        assert!(err.is_err());
    }
}
