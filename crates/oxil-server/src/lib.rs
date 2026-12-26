//! Headless `OpenAI`- and Anthropic-compatible HTTP server for `oxil`.

mod anthropic;
mod anthropic_sse;
mod compat;
mod constraints;
pub mod discovery;
pub mod health_diag;
mod mistral5_anthropic;
mod mistral5_batch;
mod mistral5_batch_mtp;
mod mistral5_constrained;
mod mistral5_routes;
mod mistral5_sse;
mod openai;
pub mod quantize;
mod responses;
mod responses_sse;
mod routes;
mod schema;
mod schema_anthropic;
mod sse;
mod univ_batch;
mod univ_batch_spec;
mod univ_routes;

pub use mistral5_routes::{Mistral5AppState, build_mistral5_router, serve_mistral5};
pub use routes::{
    ApiError, AppState, HealthResponse, ModelSummary, ModelsListResponse, ServerDefaults,
    build_router,
};
pub use schema::{AnthropicMessagesRequest, ChatCompletionRequest};
pub use univ_routes::{
    UniversalAppState, build_universal_router, serve_universal, serve_universal_with_cache_dir,
};

/// Resolves on either `SIGINT` (Ctrl-C) or `SIGTERM` (`oxil stop` / `kill`) so all three server
/// engines flush SSD caches and join background batch worker threads cleanly before process exit.
pub async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {}
        () = terminate => {}
    }
}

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

        let inv = ApiError(EngineError::InvalidRequest("empty messages".into())).into_response();
        assert_eq!(inv.status(), StatusCode::BAD_REQUEST);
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
        // Official Qwen4 default when client omits thinking controls is `High`.
        assert_eq!(defs.resolve_effort(None, None), ReasoningEffort::High);
        assert_eq!(
            crate::anthropic::resolve_anthropic_effort(None, None, None),
            ReasoningEffort::High
        );

        let think = defs.resolve_sampling(
            ReasoningEffort::High,
            None,
            None,
            None,
            None,
            None,
            Vec::new(),
        );
        assert!((think.temperature - 1.0).abs() < 1e-6);
        assert!((think.top_p - 0.95).abs() < 1e-6);
        assert_eq!(think.top_k, 20);
        assert!((think.presence_penalty - 0.0).abs() < 1e-6);

        // Non-Thinking mode automatically applies official Qwen4 `presence_penalty = 1.5`
        // when sampling (`temp > 0`) and caller omits `presence_penalty`.
        let direct_auto = defs.resolve_sampling(
            ReasoningEffort::Off,
            None,
            None,
            None,
            None,
            None,
            Vec::new(),
        );
        assert!((direct_auto.temperature - 0.7).abs() < 1e-6);
        assert!((direct_auto.top_p - 0.8).abs() < 1e-6);
        assert_eq!(direct_auto.top_k, 20);
        assert!((direct_auto.presence_penalty - 1.5).abs() < 1e-6);

        // Explicit `presence_penalty: 0.0` in non-thinking mode is honored verbatim.
        let direct_zero_pen = defs.resolve_sampling(
            ReasoningEffort::Off,
            None,
            None,
            None,
            None,
            Some(0.0),
            Vec::new(),
        );
        assert!((direct_zero_pen.presence_penalty - 0.0).abs() < 1e-6);

        // Greedy (`temperature: 0.0`) with omitted `presence_penalty` stays `0.0` even when `Off`.
        let direct_greedy = defs.resolve_sampling(
            ReasoningEffort::Off,
            Some(0.0),
            None,
            None,
            None,
            None,
            Vec::new(),
        );
        assert!((direct_greedy.temperature - 0.0).abs() < 1e-6);
        assert!((direct_greedy.presence_penalty - 0.0).abs() < 1e-6);

        // Explicit `presence_penalty` with greedy `temperature: 0.0` is still honored.
        let direct_greedy_pen = defs.resolve_sampling(
            ReasoningEffort::Off,
            Some(0.0),
            None,
            None,
            None,
            Some(1.5),
            Vec::new(),
        );
        assert!((direct_greedy_pen.temperature - 0.0).abs() < 1e-6);
        assert!((direct_greedy_pen.presence_penalty - 1.5).abs() < 1e-6);

        // Explicit server overrides beat built-in Qwen4 presets.
        let custom_defs = ServerDefaults {
            reasoning_effort: Some(ReasoningEffort::Off),
            presence_penalty: Some(0.5),
            ..ServerDefaults::default()
        };
        assert_eq!(custom_defs.resolve_effort(None, None), ReasoningEffort::Off);
        let custom_samp = custom_defs.resolve_sampling(
            ReasoningEffort::Off,
            None,
            None,
            None,
            None,
            None,
            Vec::new(),
        );
        assert!((custom_samp.presence_penalty - 0.5).abs() < 1e-6);

        let greedy = defs.resolve_sampling(
            ReasoningEffort::High,
            Some(0.0),
            None,
            None,
            None,
            Some(f32::NAN),
            Vec::new(),
        );
        assert!((greedy.temperature - 0.0).abs() < 1e-6);
        assert!((greedy.presence_penalty - 0.0).abs() < 1e-6);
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
        let oa_default: ChatCompletionRequest =
            serde_json::from_str(r#"{"messages":[{"role":"user","content":"hi"}]}"#)?;
        assert_eq!(oa_default.effective_max_tokens(), 32_768);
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
        for (budget, want) in [
            (1024usize, ReasoningEffort::Low),
            (8192, ReasoningEffort::High),
            (32_000, ReasoningEffort::XHigh),
        ] {
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":"hi"}}],"thinking":{{"type":"enabled","budget_tokens":{budget}}}}}"#
            );
            let req_b: AnthropicMessagesRequest = serde_json::from_str(&body)?;
            assert_eq!(
                crate::anthropic::resolve_anthropic_effort(
                    req_b.thinking.as_ref(),
                    req_b.output_config.as_ref(),
                    None
                ),
                want
            );
        }
        Ok(())
    }

    #[test]
    fn negative_sampling_sentinels_object_tool_args_function_role_and_anthropic_media_tool_result()
    -> Result<(), serde_json::Error> {
        use oxil_models::{ChatRole, ContentPart, MediaKind};

        // 1. Negative top_k / seed sentinels + object tool arguments + legacy `function_call` & `function` role.
        let oa: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "top_k": -1,
                "seed": -1,
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": {"path": "a.rs"}}}]
                    },
                    {"role": "assistant", "function_call": {"name": "legacy_fn", "arguments": {"x": 1}}},
                    {"role": "function", "tool_call_id": "c1", "content": "ok"}
                ]
            }"#,
        )?;
        assert_eq!(oa.top_k, Some(0));
        assert_eq!(oa.seed, None);
        assert_eq!(
            oa.messages[0].tool_calls[0].function.arguments,
            r#"{"path":"a.rs"}"#
        );
        let converted = crate::openai::convert_messages(&oa.messages);
        assert!(converted.is_ok());
        if let Ok(msgs) = converted {
            assert_eq!(msgs[1].tool_calls.len(), 1);
            assert_eq!(msgs[1].tool_calls[0].name, "legacy_fn");
            assert_eq!(msgs[1].tool_calls[0].arguments, r#"{"x":1}"#);
            assert_eq!(msgs[2].role, ChatRole::Tool);
            assert_eq!(msgs[2].content, "ok");
        }

        // Large u64 seed (> i64::MAX) and positive top_k stay exact.
        let big: ChatCompletionRequest = serde_json::from_str(
            r#"{"top_k": 40, "seed": 18446744073709551615, "messages": [{"role": "user", "content": "hi"}]}"#,
        )?;
        assert_eq!(big.top_k, Some(40));
        assert_eq!(big.seed, Some(u64::MAX));

        // 2. Anthropic top_k: -1 + image inside `tool_result` + `thinking.signature` serialization.
        let an: AnthropicMessagesRequest = serde_json::from_str(
            r#"{
                "top_k": -1,
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "tu_1",
                        "content": [
                            {"type": "text", "text": "Screenshot:"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
                        ]
                    }]
                }]
            }"#,
        )?;
        assert_eq!(an.top_k, Some(0));
        let an_msgs =
            crate::anthropic::convert_anthropic_messages(an.system.as_ref(), &an.messages);
        assert!(an_msgs.is_ok());
        if let Ok(msgs) = an_msgs {
            assert_eq!(msgs.len(), 1);
            assert_eq!(msgs[0].role, ChatRole::Tool);
            assert_eq!(msgs[0].parts.len(), 2);
            assert!(matches!(
                &msgs[0].parts[1],
                ContentPart::Media(m) if m.kind == MediaKind::Image && m.source == "data:image/png;base64,AAAA"
            ));
        }

        let block = crate::schema::AnthropicOutBlock::Thinking {
            thinking: "step".to_owned(),
            signature: String::new(),
        };
        let block_json = serde_json::to_value(&block)?;
        assert_eq!(block_json["type"], "thinking");
        assert_eq!(block_json["signature"], "");
        Ok(())
    }

    #[test]
    fn preserve_thinking_and_presence_penalty_resolution_precedence()
    -> Result<(), serde_json::Error> {
        let base: ChatCompletionRequest =
            serde_json::from_str(r#"{"messages":[{"role":"user","content":"hi"}]}"#)?;
        assert!(base.resolve_preserve_thinking());
        assert_eq!(base.resolve_presence_penalty(), None);

        let kwargs: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"preserve_thinking": false},
                "extra_body": {"presence_penalty": 1.5, "preserve_thinking": true}
            }"#,
        )?;
        assert!(!kwargs.resolve_preserve_thinking());
        assert_eq!(kwargs.resolve_presence_penalty(), Some(1.5));

        let top_wins: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "preserve_thinking": true,
                "presence_penalty": 0.5,
                "chat_template_kwargs": {"preserve_thinking": false},
                "extra_body": {"presence_penalty": 1.5}
            }"#,
        )?;
        assert!(top_wins.resolve_preserve_thinking());
        assert_eq!(top_wins.resolve_presence_penalty(), Some(0.5));

        let nested_extra: ChatCompletionRequest = serde_json::from_str(
            r#"{
                "messages": [{"role": "user", "content": "hi"}],
                "extra_body": {"chat_template_kwargs": {"preserve_thinking": false}}
            }"#,
        )?;
        assert!(!nested_extra.resolve_preserve_thinking());
        Ok(())
    }
}
