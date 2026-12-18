//! Parsing and validation of `OpenAI` (`response_format`, `tool_choice`, `parallel_tool_calls`)
//! and Anthropic (`output_config.format`, `tool_choice`) structured-output constraints.

use std::collections::HashSet;

use oxil_engine::{
    EngineError, StructuredOutputConstraint, ToolConstraintSpec, validate_constraint,
};
use serde_json::Value;

use crate::schema::ResponseFormat;
use crate::schema_anthropic::AnthropicOutputFormat;

/// Resolves `OpenAI` `response_format` + `tool_choice` into `(effective_tools, constraint)`.
pub(crate) fn resolve_openai_constraint(
    tools: Vec<Value>,
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
    response_format: Option<&ResponseFormat>,
) -> Result<(Vec<Value>, Option<StructuredOutputConstraint>), EngineError> {
    let json_constraint = parse_openai_response_format(response_format)?;
    let (tools_disabled, tool_constraint) =
        parse_openai_tool_choice(&tools, tool_choice, parallel_tool_calls)?;
    let constraint = combine_constraints(json_constraint.clone(), tool_constraint)?;
    // Strip `<tools>` prompt block when `tool_choice: "none"` OR when JSON mode is active so
    // prompt instructions never conflict with the strict JSON grammar.
    let effective_tools = if tools_disabled || json_constraint.is_some() {
        Vec::new()
    } else {
        tools
    };
    if let Some(ref c) = constraint {
        validate_constraint(c)?;
    }
    Ok((effective_tools, constraint))
}

/// Resolves Anthropic `output_config.format` + `tool_choice` into `(effective_tools, constraint)`.
pub(crate) fn resolve_anthropic_constraint(
    tools: Vec<Value>,
    tool_choice: Option<&Value>,
    output_format: Option<&AnthropicOutputFormat>,
) -> Result<(Vec<Value>, Option<StructuredOutputConstraint>), EngineError> {
    let json_constraint = parse_anthropic_output_format(output_format)?;
    let (tools_disabled, tool_constraint) = parse_anthropic_tool_choice(&tools, tool_choice)?;
    let constraint = combine_constraints(json_constraint.clone(), tool_constraint)?;
    let effective_tools = if tools_disabled || json_constraint.is_some() {
        Vec::new()
    } else {
        tools
    };
    if let Some(ref c) = constraint {
        validate_constraint(c)?;
    }
    Ok((effective_tools, constraint))
}

fn combine_constraints(
    json_c: Option<StructuredOutputConstraint>,
    tool_c: Option<StructuredOutputConstraint>,
) -> Result<Option<StructuredOutputConstraint>, EngineError> {
    match (json_c, tool_c) {
        (Some(_), Some(_)) => Err(EngineError::InvalidRequest(
            "cannot combine forced `tool_choice` with JSON `response_format` / `output_config.format`"
                .to_owned(),
        )),
        (Some(j), None) => Ok(Some(j)),
        (None, Some(t)) => Ok(Some(t)),
        (None, None) => Ok(None),
    }
}

fn parse_openai_response_format(
    rf: Option<&ResponseFormat>,
) -> Result<Option<StructuredOutputConstraint>, EngineError> {
    let Some(rf) = rf else {
        return Ok(None);
    };
    match rf.kind.trim().to_ascii_lowercase().as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(StructuredOutputConstraint::JsonObject)),
        "json_schema" => {
            let schema = rf
                .json_schema
                .as_ref()
                .and_then(|js| js.schema.as_ref())
                .or(rf.schema.as_ref())
                .ok_or_else(|| {
                    EngineError::InvalidRequest(
                        "`response_format` with `type: \"json_schema\"` requires `json_schema.schema`"
                            .to_owned(),
                    )
                })?;
            Ok(Some(StructuredOutputConstraint::JsonSchema(schema.clone())))
        }
        other => Err(EngineError::InvalidRequest(format!(
            "unsupported or missing `response_format.type`: `{other}`"
        ))),
    }
}

fn parse_anthropic_output_format(
    fmt: Option<&AnthropicOutputFormat>,
) -> Result<Option<StructuredOutputConstraint>, EngineError> {
    let Some(fmt) = fmt else {
        return Ok(None);
    };
    match fmt.kind.trim().to_ascii_lowercase().as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(StructuredOutputConstraint::JsonObject)),
        "json_schema" => {
            let schema = fmt.schema.as_ref().ok_or_else(|| {
                EngineError::InvalidRequest(
                    "`output_config.format` with `type: \"json_schema\"` requires `schema`"
                        .to_owned(),
                )
            })?;
            Ok(Some(StructuredOutputConstraint::JsonSchema(schema.clone())))
        }
        other => Err(EngineError::InvalidRequest(format!(
            "unsupported or missing `output_config.format.type`: `{other}`"
        ))),
    }
}

fn parse_openai_tool_choice(
    tools: &[Value],
    tc: Option<&Value>,
    parallel_tool_calls: Option<bool>,
) -> Result<(bool, Option<StructuredOutputConstraint>), EngineError> {
    let Some(tc) = tc else {
        return Ok((false, None));
    };
    if tc.is_null() {
        return Ok((false, None));
    }
    let allow_parallel = parallel_tool_calls.unwrap_or(true);
    if let Some(mode) = tc.as_str() {
        return match mode.trim().to_ascii_lowercase().as_str() {
            "none" => Ok((true, None)),
            "auto" => Ok((false, None)),
            "required" => {
                let specs = extract_all_tool_specs(tools)?;
                Ok((
                    false,
                    Some(StructuredOutputConstraint::ToolCall {
                        allowed_tools: specs,
                        allow_multiple: allow_parallel,
                    }),
                ))
            }
            other => Err(EngineError::InvalidRequest(format!(
                "unsupported `tool_choice`: `{other}`"
            ))),
        };
    }
    if let Some(obj) = tc.as_object() {
        let kind_str = match obj.get("type") {
            Some(v) => v.as_str().ok_or_else(|| {
                EngineError::InvalidRequest("`tool_choice.type` must be a string".to_owned())
            })?,
            None => {
                if obj.contains_key("function") || obj.contains_key("name") {
                    "function"
                } else {
                    return Err(EngineError::InvalidRequest(
                        "`tool_choice` object requires a `type` field".to_owned(),
                    ));
                }
            }
        };
        let kind = kind_str.trim().to_ascii_lowercase();
        match kind.as_str() {
            "none" => return Ok((true, None)),
            "auto" => return Ok((false, None)),
            "required" | "any" => {
                let specs = extract_all_tool_specs(tools)?;
                return Ok((
                    false,
                    Some(StructuredOutputConstraint::ToolCall {
                        allowed_tools: specs,
                        allow_multiple: allow_parallel,
                    }),
                ));
            }
            "function" | "tool" => {
                let name = obj
                    .get("function")
                    .and_then(Value::as_object)
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .or_else(|| obj.get("name").and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        EngineError::InvalidRequest(
                            "`tool_choice` function object requires non-empty `function.name`"
                                .to_owned(),
                        )
                    })?;
                let spec = find_tool_spec(tools, name)?;
                return Ok((
                    false,
                    Some(StructuredOutputConstraint::ToolCall {
                        allowed_tools: vec![spec],
                        allow_multiple: false,
                    }),
                ));
            }
            other => {
                return Err(EngineError::InvalidRequest(format!(
                    "unsupported `tool_choice.type`: `{other}`"
                )));
            }
        }
    }
    Err(EngineError::InvalidRequest(
        "`tool_choice` must be a string or object".to_owned(),
    ))
}

fn parse_anthropic_tool_choice(
    tools: &[Value],
    tc: Option<&Value>,
) -> Result<(bool, Option<StructuredOutputConstraint>), EngineError> {
    let Some(tc) = tc else {
        return Ok((false, None));
    };
    if tc.is_null() {
        return Ok((false, None));
    }
    let Some(obj) = tc.as_object() else {
        return Err(EngineError::InvalidRequest(
            "Anthropic `tool_choice` must be an object".to_owned(),
        ));
    };
    let kind_raw = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        EngineError::InvalidRequest(
            "Anthropic `tool_choice` requires a string `type` field".to_owned(),
        )
    })?;
    let kind = kind_raw.trim().to_ascii_lowercase();
    let disable_parallel = obj
        .get("disable_parallel_tool_use")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    match kind.as_str() {
        "none" => Ok((true, None)),
        "auto" => Ok((false, None)),
        "any" => {
            let specs = extract_all_tool_specs(tools)?;
            Ok((
                false,
                Some(StructuredOutputConstraint::ToolCall {
                    allowed_tools: specs,
                    allow_multiple: !disable_parallel,
                }),
            ))
        }
        "tool" => {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    EngineError::InvalidRequest(
                        "Anthropic `tool_choice` with `type: \"tool\"` requires non-empty `name`"
                            .to_owned(),
                    )
                })?;
            let spec = find_tool_spec(tools, name)?;
            Ok((
                false,
                Some(StructuredOutputConstraint::ToolCall {
                    allowed_tools: vec![spec],
                    allow_multiple: false,
                }),
            ))
        }
        other => Err(EngineError::InvalidRequest(format!(
            "unsupported Anthropic `tool_choice.type`: `{other}`"
        ))),
    }
}

fn extract_all_tool_specs(tools: &[Value]) -> Result<Vec<ToolConstraintSpec>, EngineError> {
    if tools.is_empty() {
        return Err(EngineError::InvalidRequest(
            "`tool_choice` requires at least one tool in `tools`".to_owned(),
        ));
    }
    let mut specs = Vec::with_capacity(tools.len());
    let mut seen = HashSet::with_capacity(tools.len());
    for tool in tools {
        let spec = extract_tool_spec(tool)?;
        if !seen.insert(spec.name.clone()) {
            return Err(EngineError::InvalidRequest(format!(
                "duplicate tool declaration `{}` in `tools`",
                spec.name
            )));
        }
        specs.push(spec);
    }
    Ok(specs)
}

fn find_tool_spec(tools: &[Value], target: &str) -> Result<ToolConstraintSpec, EngineError> {
    let specs = extract_all_tool_specs(tools)?;
    specs.into_iter().find(|s| s.name == target).ok_or_else(|| {
        EngineError::InvalidRequest(format!(
            "`tool_choice` references undeclared tool `{target}`"
        ))
    })
}

fn extract_tool_spec(raw: &Value) -> Result<ToolConstraintSpec, EngineError> {
    let obj = raw
        .as_object()
        .ok_or_else(|| EngineError::InvalidRequest("tool declaration must be an object".into()))?;
    let func = obj
        .get("function")
        .and_then(Value::as_object)
        .unwrap_or(obj);
    let name = func
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            EngineError::InvalidRequest("tool declaration requires a non-empty `name`".into())
        })?
        .to_owned();
    let schema_val = func.get("parameters").or_else(|| func.get("input_schema"));
    let schema = match schema_val {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => Some(map),
        Some(_) => {
            return Err(EngineError::InvalidRequest(format!(
                "tool `{name}` schema (`parameters`/`input_schema`) must be a JSON object"
            )));
        }
    };

    let mut required_params = Vec::new();
    if let Some(reqs) = schema
        .and_then(|s| s.get("required"))
        .and_then(Value::as_array)
    {
        for r in reqs {
            if let Some(p) = r.as_str()
                && !required_params.iter().any(|x| x == p)
            {
                required_params.push(p.to_owned());
            }
        }
    }

    let additional_disallowed = schema
        .and_then(|s| s.get("additionalProperties"))
        .and_then(Value::as_bool)
        == Some(false);
    let allowed_params = if additional_disallowed {
        let keys = schema
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object)
            .map(|props| props.keys().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        Some(keys)
    } else {
        None
    };

    Ok(ToolConstraintSpec {
        name,
        required_params,
        allowed_params,
    })
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;
    use crate::schema::{ChatCompletionRequest, JsonSchemaFormat};
    use crate::schema_anthropic::AnthropicMessagesRequest;
    use serde_json::json;

    type TestResult = Result<(), Box<dyn Error>>;

    fn sample_openai_tools() -> Vec<Value> {
        vec![
            json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string"}
                        },
                        "required": ["city"],
                        "additionalProperties": false
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "search_docs",
                    "parameters": {
                        "type": "object",
                        "properties": { "q": {"type": "string"} },
                        "required": ["q"]
                    }
                }
            }),
        ]
    }

    #[test]
    fn openai_response_format_and_tool_choice_resolve_and_validate() -> TestResult {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": sample_openai_tools(),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"]
                    }
                }
            }
        }))?;
        let (eff_tools, c) = resolve_openai_constraint(
            req.tools,
            req.tool_choice.as_ref(),
            req.parallel_tool_calls,
            req.response_format.as_ref(),
        )?;
        assert!(matches!(c, Some(StructuredOutputConstraint::JsonSchema(_))));
        assert_eq!(eff_tools.len(), 0);

        // `tool_choice: "required"` + `parallel_tool_calls: false` -> `allow_multiple = false`.
        let (eff_tools, tc_req) = resolve_openai_constraint(
            sample_openai_tools(),
            Some(&json!("required")),
            Some(false),
            None,
        )?;
        assert_eq!(eff_tools.len(), 2);
        let Some(StructuredOutputConstraint::ToolCall {
            allowed_tools,
            allow_multiple,
        }) = tc_req
        else {
            return Err("expected ToolCall constraint".into());
        };
        assert!(!allow_multiple);
        assert_eq!(allowed_tools.len(), 2);
        assert_eq!(allowed_tools[0].name, "get_weather");
        assert_eq!(allowed_tools[0].required_params, vec!["city"]);
        assert!(allowed_tools[0].allowed_params.is_some());
        assert!(allowed_tools[1].allowed_params.is_none());

        // Zero-arg tool with `additionalProperties: false` and omitted `properties` -> `Some([])`.
        let zero_arg = vec![json!({
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {"type": "object", "additionalProperties": false}
            }
        })];
        let (_, tc_zero) =
            resolve_openai_constraint(zero_arg, Some(&json!("required")), None, None)?;
        assert!(matches!(
            tc_zero,
            Some(StructuredOutputConstraint::ToolCall { ref allowed_tools, .. })
                if allowed_tools[0].allowed_params.as_deref() == Some(&[])
        ));

        // Forced named function -> single allowed tool, `allow_multiple = false`.
        let forced = json!({"type": "function", "function": {"name": "get_weather"}});
        let (_, tc_named) =
            resolve_openai_constraint(sample_openai_tools(), Some(&forced), None, None)?;
        assert!(matches!(
            tc_named,
            Some(StructuredOutputConstraint::ToolCall {
                ref allowed_tools,
                allow_multiple: false
            }) if allowed_tools.len() == 1 && allowed_tools[0].name == "get_weather"
        ));

        // Error cases -> HTTP 400 InvalidRequest.
        let unknown = json!({"type": "function", "function": {"name": "missing_fn"}});
        assert!(
            resolve_openai_constraint(sample_openai_tools(), Some(&unknown), None, None).is_err()
        );
        assert!(
            resolve_openai_constraint(Vec::new(), Some(&json!("required")), None, None).is_err()
        );
        let dup_tools = vec![
            sample_openai_tools()[0].clone(),
            sample_openai_tools()[0].clone(),
        ];
        assert!(
            resolve_openai_constraint(dup_tools, Some(&json!("required")), None, None).is_err()
        );
        let empty_rf = ResponseFormat::default();
        assert!(resolve_openai_constraint(Vec::new(), None, None, Some(&empty_rf)).is_err());
        assert!(resolve_openai_constraint(Vec::new(), Some(&json!("")), None, None).is_err());
        assert!(
            resolve_openai_constraint(Vec::new(), Some(&json!({"type": 123})), None, None).is_err()
        );
        let bad_schema_tool =
            vec![json!({"type": "function", "function": {"name": "x", "parameters": false}})];
        assert!(
            resolve_openai_constraint(bad_schema_tool, Some(&json!("required")), None, None)
                .is_err()
        );
        let rf_obj = ResponseFormat {
            kind: "json_object".into(),
            json_schema: None,
            schema: None,
        };
        assert!(
            resolve_openai_constraint(
                sample_openai_tools(),
                Some(&json!("required")),
                None,
                Some(&rf_obj),
            )
            .is_err()
        );
        let bad_rf = ResponseFormat {
            kind: "json_schema".into(),
            json_schema: Some(JsonSchemaFormat {
                name: "bad".into(),
                strict: Some(true),
                schema: Some(json!({"type": "array", "minItems": 5, "maxItems": 2})),
            }),
            schema: None,
        };
        assert!(resolve_openai_constraint(Vec::new(), None, None, Some(&bad_rf)).is_err());
        Ok(())
    }

    #[test]
    fn anthropic_tool_choice_and_output_config_format_resolve() -> TestResult {
        let req: AnthropicMessagesRequest = serde_json::from_value(json!({
            "model": "qwen4",
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {
                "effort": "high",
                "format": {
                    "type": "json_schema",
                    "schema": {"type": "object", "properties": {"x": {"type": "integer"}}}
                }
            }
        }))?;
        let (_, c) = resolve_anthropic_constraint(
            req.tools,
            req.tool_choice.as_ref(),
            req.output_config.as_ref().and_then(|o| o.format.as_ref()),
        )?;
        assert!(matches!(c, Some(StructuredOutputConstraint::JsonSchema(_))));

        let an_tools = vec![json!({
            "name": "read_file",
            "description": "Read a file",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": false
            }
        })];
        let tc_any = json!({"type": "any", "disable_parallel_tool_use": true});
        let (_, c_any) = resolve_anthropic_constraint(an_tools.clone(), Some(&tc_any), None)?;
        assert!(matches!(
            c_any,
            Some(StructuredOutputConstraint::ToolCall {
                allow_multiple: false,
                ..
            })
        ));

        let tc_tool = json!({"type": "tool", "name": "read_file"});
        let (_, c_tool) = resolve_anthropic_constraint(an_tools.clone(), Some(&tc_tool), None)?;
        assert!(matches!(
            c_tool,
            Some(StructuredOutputConstraint::ToolCall {
                ref allowed_tools,
                allow_multiple: false
            }) if allowed_tools.len() == 1 && allowed_tools[0].name == "read_file"
        ));

        let (none_tools, c_none) =
            resolve_anthropic_constraint(an_tools.clone(), Some(&json!({"type": "none"})), None)?;
        assert_eq!(none_tools.len(), 0);
        assert!(c_none.is_none());

        // Missing/empty type on Anthropic tool_choice or output_config.format -> HTTP 400.
        assert!(resolve_anthropic_constraint(an_tools, Some(&json!({})), None).is_err());
        let empty_fmt = AnthropicOutputFormat::default();
        assert!(resolve_anthropic_constraint(Vec::new(), None, Some(&empty_fmt)).is_err());
        Ok(())
    }
}
