//! Headless `OpenAI`- and Anthropic-compatible HTTP server for `oxil`.

mod anthropic;
mod anthropic_sse;
mod openai;
mod routes;
mod schema;
mod schema_anthropic;
mod sse;

pub use routes::{
    ApiError, AppState, HealthResponse, ModelSummary, ModelsListResponse, ServerDefaults,
    build_router,
};
pub use schema::{AnthropicMessagesRequest, ChatCompletionRequest};

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use oxil_backend::ByteBudget;
    use oxil_engine::EngineError;

    #[test]
    fn memory_pressure_maps_to_503_with_retry_after() {
        let resp = ApiError(EngineError::MemoryPressure {
            observed: ByteBudget::from_gib(58),
            ceiling: ByteBudget::from_gib(56),
            retry_after_secs: 2,
        })
        .into_response();

        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            resp.headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok()),
            Some("2")
        );
    }

    #[test]
    fn context_overflow_maps_to_400_and_model_not_found_to_404() {
        let bad = ApiError(EngineError::ContextOverflow {
            requested: 2_000_000,
            limit: 1_048_576,
        })
        .into_response();
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

        let nf = ApiError(EngineError::ModelNotFound("missing".into())).into_response();
        assert_eq!(nf.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn multimodal_openai_and_anthropic_requests_parse_cleanly() -> Result<(), serde_json::Error> {
        let oa_json = r#"{
            "model": "qwen4",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "video_url", "video_url": {"url": "/tmp/demo.mp4"}}
                ]
            }]
        }"#;
        let oa: ChatCompletionRequest = serde_json::from_str(oa_json)?;
        assert_eq!(oa.messages.len(), 1);

        let an_json = r#"{
            "model": "qwen4",
            "max_tokens": 128,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    {"type": "text", "text": "Describe"}
                ]
            }]
        }"#;
        let an: AnthropicMessagesRequest = serde_json::from_str(an_json)?;
        assert_eq!(an.messages.len(), 1);
        Ok(())
    }

    #[test]
    fn claude_code_adaptive_thinking_and_inline_system_messages_parse()
    -> Result<(), serde_json::Error> {
        let json = r#"{
            "model": "Qwen4-35B-A3B-MLX-4bit",
            "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hello"}]},
                {"role": "system", "content": [{"type": "text", "text": "reminder", "cache_control": {"type": "ephemeral"}}]}
            ],
            "thinking": {"type": "adaptive", "display": "omitted"},
            "output_config": {"effort": "medium"},
            "max_tokens": 32000,
            "stream": true
        }"#;
        let req: AnthropicMessagesRequest = serde_json::from_str(json)?;
        assert_eq!(req.messages.len(), 2);
        assert_eq!(
            req.thinking.as_ref().map(|t| t.kind.as_str()),
            Some("adaptive")
        );
        assert_eq!(
            req.output_config.as_ref().and_then(|c| c.effort.as_deref()),
            Some("medium")
        );
        Ok(())
    }

    #[test]
    fn qwen4_default_sampling_prevents_implicit_greedy_and_honors_explicit_zero() {
        use oxil_models::ReasoningEffort;
        let defs = ServerDefaults::default();
        let think =
            defs.resolve_sampling(ReasoningEffort::High, None, None, None, None, Vec::new());
        assert!((think.temperature - 1.0).abs() < 1e-6);
        assert!((think.top_p - 0.95).abs() < 1e-6);
        assert_eq!(think.top_k, 20);

        let direct =
            defs.resolve_sampling(ReasoningEffort::Off, None, None, None, None, Vec::new());
        assert!((direct.temperature - 0.7).abs() < 1e-6);
        assert!((direct.top_p - 0.8).abs() < 1e-6);
        assert_eq!(direct.top_k, 20);

        let greedy = defs.resolve_sampling(
            ReasoningEffort::High,
            Some(0.0),
            None,
            None,
            None,
            Vec::new(),
        );
        assert!((greedy.temperature - 0.0).abs() < 1e-6);
    }

    #[test]
    fn openai_reasoning_supports_chat_template_kwargs_and_reasoning_object()
    -> Result<(), serde_json::Error> {
        use oxil_models::ReasoningEffort;

        let defs = ServerDefaults::default();
        let resolve = |json: &str| -> Result<ReasoningEffort, serde_json::Error> {
            let req: ChatCompletionRequest = serde_json::from_str(json)?;
            let (toggle, effort) = req.resolve_reasoning_controls();
            Ok(defs.resolve_effort(toggle, effort))
        };

        // `pi-ai` / vLLM / SGLang style: chat_template_kwargs.reasoning_effort
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"reasoning_effort":"high","extra_ignored":true}}"#
            )?,
            ReasoningEffort::High
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true}}"#
            )?,
            ReasoningEffort::High
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"high"}}"#
            )?,
            ReasoningEffort::Off
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"thinking":{"type":"enabled"}}}"#
            )?,
            ReasoningEffort::High
        );
        // Strict tier precedence: higher tier wins and cannot be inverted by a lower tier!
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"high"}}"#
            )?,
            ReasoningEffort::Low
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false}}"#
            )?,
            ReasoningEffort::High
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"enable_thinking":true,"chat_template_kwargs":{"reasoning_effort":"off"}}"#
            )?,
            ReasoningEffort::High
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"","chat_template_kwargs":{"reasoning_effort":"high"}}"#
            )?,
            ReasoningEffort::High
        );
        // OpenRouter / Responses-style `reasoning` object (effort, enabled, max_tokens) and boolean.
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"minimal"}}"#
            )?,
            ReasoningEffort::Low
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"max"}}"#
            )?,
            ReasoningEffort::XHigh
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"reasoning":{"max_tokens":4096}}"#
            )?,
            ReasoningEffort::High
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"reasoning":{"max_tokens":0}}"#
            )?,
            ReasoningEffort::Off
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"reasoning":true}"#
            )?,
            ReasoningEffort::High
        );
        // Anthropic-style `thinking` (including null `type`) + unflattened `extra_body` fallback.
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled","budget_tokens":4096}}"#
            )?,
            ReasoningEffort::High
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"thinking":{"type":null,"budget_tokens":0}}"#
            )?,
            ReasoningEffort::Off
        );
        assert_eq!(
            resolve(
                r#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}],"extra_body":{"chat_template_kwargs":{"reasoning_effort":"high"}}}"#
            )?,
            ReasoningEffort::High
        );
        // Boolean-only `enable_thinking: true` preserves non-Off server default effort (e.g. XHigh).
        let xhigh_defs = ServerDefaults {
            reasoning_effort: Some(ReasoningEffort::XHigh),
            ..ServerDefaults::default()
        };
        assert_eq!(
            xhigh_defs.resolve_effort(Some(true), None),
            ReasoningEffort::XHigh
        );
        Ok(())
    }

    #[test]
    fn openai_and_anthropic_accept_null_fields_and_dual_token_or_reasoning_keys()
    -> Result<(), serde_json::Error> {
        use oxil_models::ReasoningEffort;

        // Python SDK / LiteLLM / router payloads with explicit `null` fields and both
        // `max_tokens` + `max_completion_tokens` and `reasoning` + `reasoning_content`.
        let oa_json = r#"{
            "model": null,
            "stream": null,
            "tools": null,
            "max_tokens": 512,
            "max_completion_tokens": 1024,
            "messages": [
                {"role": "user", "content": "hi", "tool_calls": null},
                {
                    "role": "assistant",
                    "content": "hello",
                    "reasoning": "old",
                    "reasoning_content": "primary",
                    "tool_calls": [{"id": null, "function": {"name": "ping", "arguments": null}}]
                }
            ]
        }"#;
        let oa: ChatCompletionRequest = serde_json::from_str(oa_json)?;
        assert_eq!(oa.effective_max_tokens(), 1024);
        assert!(!oa.stream);
        assert_eq!(oa.tools.len(), 0);
        assert_eq!(oa.messages[1].reasoning_content.as_deref(), Some("primary"));
        assert_eq!(oa.messages[1].reasoning.as_deref(), Some("old"));
        assert_eq!(oa.messages[1].tool_calls[0].id, "");
        assert_eq!(oa.messages[1].tool_calls[0].function.arguments, "");

        let an_json = r#"{
            "model": null,
            "stream": null,
            "tools": null,
            "stop_sequences": null,
            "max_tokens": null,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"effort": "high"}
        }"#;
        let an: AnthropicMessagesRequest = serde_json::from_str(an_json)?;
        assert_eq!(an.max_tokens, 1024);
        assert!(!an.stream);
        assert_eq!(
            crate::anthropic::resolve_anthropic_effort(
                an.thinking.as_ref(),
                an.output_config.as_ref(),
                None
            ),
            ReasoningEffort::High
        );
        let an_zero: AnthropicMessagesRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled","budget_tokens":0}}"#,
        )?;
        assert_eq!(
            crate::anthropic::resolve_anthropic_effort(
                an_zero.thinking.as_ref(),
                an_zero.output_config.as_ref(),
                Some(ReasoningEffort::High)
            ),
            ReasoningEffort::Off
        );
        Ok(())
    }
}
