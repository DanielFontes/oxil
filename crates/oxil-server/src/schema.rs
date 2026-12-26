//! Wire DTO schemas for `OpenAI` `/v1/chat/completions` and Anthropic `/v1/messages`
//! including full function / tool calling (`tools`, `tool_calls`, `tool_use`, `tool_result`).

use oxil_models::ReasoningEffort;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use crate::sse::OxilMetricsJson;

/// Deserializes `null` or missing JSON fields as `T::default()` so Python/OpenAI SDK clients
/// sending `"tools": null`, `"stream": null`, or `"tool_calls": null` never hit HTTP 422.
pub(crate) fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Deserializes `top_k`, mapping negative sentinels (`-1` used by vLLM/llama.cpp clients) to `Some(0)` (disabled).
pub(crate) fn deserialize_optional_top_k<'de, D>(deserializer: D) -> Result<Option<usize>, D::Error>
where
    D: Deserializer<'de>,
{
    struct TopKVisitor;

    impl<'de> serde::de::Visitor<'de> for TopKVisitor {
        type Value = Option<usize>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an integer or null")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
            d.deserialize_any(self)
        }

        fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
            if v <= 0 {
                Ok(Some(0))
            } else {
                usize::try_from(v).map(Some).map_err(E::custom)
            }
        }

        fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
            usize::try_from(v).map(Some).map_err(E::custom)
        }
    }

    deserializer.deserialize_option(TopKVisitor)
}

/// Deserializes `seed`, treating negative sentinels (`-1` = random) as `None`.
pub(crate) fn deserialize_optional_seed<'de, D>(deserializer: D) -> Result<Option<u64>, D::Error>
where
    D: Deserializer<'de>,
{
    struct SeedVisitor;

    impl<'de> serde::de::Visitor<'de> for SeedVisitor {
        type Value = Option<u64>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an integer or null")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
            d.deserialize_any(self)
        }

        fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
            if v < 0 {
                Ok(None)
            } else {
                u64::try_from(v).map(Some).map_err(E::custom)
            }
        }

        fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
            Ok(Some(v))
        }
    }

    deserializer.deserialize_option(SeedVisitor)
}

/// Deserializes `tool_calls[].function.arguments` accepting string, JSON object/array, or `null`.
fn deserialize_tool_arguments<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<Value>::deserialize(deserializer)? {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s),
        Some(other) => Ok(serde_json::to_string(&other).unwrap_or_default()),
    }
}

/// `OpenAI` `/v1/chat/completions` request payload.
#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    /// Target model identifier.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub model: String,
    /// Ordered conversation turns.
    pub messages: Vec<OpenAiMessage>,
    /// Optional function/tool JSON schemas exposed to the model.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub tools: Vec<Value>,
    /// Optional tool choice control (`"none"`, `"auto"`, `"required"`, or object).
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Optional toggle allowing or forbidding parallel `<tool_call>` emissions (`true` by default).
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    /// Optional structured output constraint (`text`, `json_object`, or `json_schema`).
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    /// Maximum tokens to generate (`max_tokens`).
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Maximum completion tokens (`max_completion_tokens`; kept separate from `max_tokens` so
    /// routers sending both fields simultaneously never fail with duplicate-field 422).
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    /// Sampling temperature (`0.0` enables greedy `MTP`; `> 0.0` enables stochastic `MTP`).
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling threshold.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-K truncation count (`-1` or `0` disables top-K truncation).
    #[serde(default, deserialize_with = "deserialize_optional_top_k")]
    pub top_k: Option<usize>,
    /// Optional `min_p` probability floor (`0.005` is Mistral 5's official recommendation).
    #[serde(default)]
    pub min_p: Option<f32>,
    /// Optional literal stop string(s).
    #[serde(default)]
    pub stop: Option<StopParam>,
    /// Enable Server-Sent Events streaming.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub stream: bool,
    /// Optional PRNG seed (`-1` treated as random / unset).
    #[serde(default, deserialize_with = "deserialize_optional_seed")]
    pub seed: Option<u64>,
    /// Optional OpenAI-style presence penalty (`0.0` disables; Qwen4 `effort=off` preset uses `1.5`).
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// Optional `Qwen4` reasoning effort (`"off"`, `"low"`, `"high"`, `"xhigh"`).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Optional boolean thinking toggle.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// Optional toggle controlling whether historical assistant reasoning prior to the last user
    /// turn is kept (`true` by default, matching `encoding_qwen4.py`).
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
    /// Optional vLLM / SGLang / `pi-ai` template kwargs (`enable_thinking`, `reasoning_effort`).
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// Optional OpenRouter / Responses-style `reasoning` control (`{"effort": "high"}`, string, or bool).
    #[serde(default)]
    pub reasoning: Option<OpenAiReasoning>,
    /// Optional Anthropic-style `thinking` control forwarded by proxy routers (`{"type": "enabled"}` or bool).
    #[serde(default)]
    pub thinking: Option<OpenAiThinking>,
    /// Optional unflattened `extra_body` wrapper sent by clients that do not hoist extra fields.
    #[serde(default)]
    pub extra_body: Option<ChatExtraBody>,
}

impl ChatCompletionRequest {
    /// Resolves effective max completion tokens (`max_completion_tokens` -> `max_tokens` -> `32_768`).
    ///
    /// Reasoning models (Mistral 5, Qwen4, Muse Glimmer) count internal thinking tokens against
    /// `max_tokens`; a `16_384` default truncates `reasoning_effort = "max"` / `"high"` agent turns
    /// mid-`write_file` when clients omit `max_tokens`.
    #[must_use]
    pub fn effective_max_tokens(&self) -> usize {
        self.max_completion_tokens
            .or(self.max_tokens)
            .unwrap_or(32_768)
    }

    /// Resolves `(enable_thinking, reasoning_effort)` using strict tier precedence:
    /// top-level > `chat_template_kwargs` > `reasoning` > `thinking` > `extra_body`.
    ///
    /// Resolving both controls within the first matching tier guarantees a lower-priority field
    /// can never invert or override a higher-priority setting, and empty/unrecognized labels
    /// never shadow a valid lower-priority control.
    #[must_use]
    pub fn resolve_reasoning_controls(&self) -> (Option<bool>, Option<ReasoningEffort>) {
        tier_controls(self.enable_thinking, self.reasoning_effort.as_deref())
            .or_else(|| {
                self.chat_template_kwargs
                    .as_ref()
                    .and_then(ChatTemplateKwargs::controls)
            })
            .or_else(|| self.reasoning.as_ref().and_then(OpenAiReasoning::controls))
            .or_else(|| {
                self.thinking
                    .as_ref()
                    .and_then(OpenAiThinking::enabled)
                    .map(|b| (Some(b), None))
            })
            .or_else(|| {
                self.extra_body
                    .as_ref()
                    .and_then(ChatExtraBody::resolve_reasoning_controls)
            })
            .unwrap_or((None, None))
    }
    /// Resolves `preserve_thinking` using strict tier precedence:
    /// top-level > `chat_template_kwargs` > `extra_body.preserve_thinking` > `extra_body.chat_template_kwargs` > `true`.
    #[must_use]
    pub fn resolve_preserve_thinking(&self) -> bool {
        self.preserve_thinking
            .or_else(|| {
                self.chat_template_kwargs
                    .as_ref()
                    .and_then(|k| k.preserve_thinking)
            })
            .or_else(|| {
                self.extra_body
                    .as_ref()
                    .and_then(ChatExtraBody::resolve_preserve_thinking)
            })
            .unwrap_or(true)
    }

    /// Resolves `presence_penalty` using top-level > `extra_body`.
    #[must_use]
    pub fn resolve_presence_penalty(&self) -> Option<f32> {
        self.presence_penalty
            .or_else(|| self.extra_body.as_ref().and_then(|e| e.presence_penalty))
    }
}

fn tier_controls(
    toggle: Option<bool>,
    raw_effort: Option<&str>,
) -> Option<(Option<bool>, Option<ReasoningEffort>)> {
    let effort = raw_effort.and_then(ReasoningEffort::from_label);
    if toggle.is_some() || effort.is_some() {
        Some((toggle, effort))
    } else {
        None
    }
}

/// `OpenAI` `response_format` structured output control (`text`, `json_object`, `json_schema`).
#[derive(Debug, Default, Deserialize)]
pub struct ResponseFormat {
    /// Format mode (`"text"`, `"json_object"`, or `"json_schema"`).
    #[serde(
        rename = "type",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub kind: String,
    /// Nested `json_schema` specification when `type == "json_schema"`.
    #[serde(default)]
    pub json_schema: Option<JsonSchemaFormat>,
    /// Optional direct `schema` fallback accepted by some OpenAI-compatible SDKs.
    #[serde(default)]
    pub schema: Option<Value>,
}

/// Nested `response_format.json_schema` object (`{ name, strict, schema }`).
#[derive(Debug, Default, Deserialize)]
pub struct JsonSchemaFormat {
    /// Optional schema name label.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub name: String,
    /// Optional strict enforcement flag (`oxil` always enforces schema grammar strictly).
    #[serde(default)]
    pub strict: Option<bool>,
    /// JSON Schema document enforced on the assistant output.
    #[serde(default)]
    pub schema: Option<Value>,
}

/// Optional `chat_template_kwargs` object used by vLLM / SGLang / `pi-ai` / Qwen clients.
#[derive(Debug, Default, Deserialize)]
pub struct ChatTemplateKwargs {
    /// Optional boolean thinking toggle (`chat_template_kwargs.enable_thinking`).
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// Optional alternate thinking control (`chat_template_kwargs.thinking`: bool or object).
    #[serde(default)]
    pub thinking: Option<OpenAiThinking>,
    /// Optional reasoning effort (`chat_template_kwargs.reasoning_effort`).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Optional toggle to preserve or strip historical assistant reasoning (`chat_template_kwargs.preserve_thinking`).
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
}

impl ChatTemplateKwargs {
    fn controls(&self) -> Option<(Option<bool>, Option<ReasoningEffort>)> {
        let toggle = self
            .enable_thinking
            .or_else(|| self.thinking.as_ref().and_then(OpenAiThinking::enabled));
        tier_controls(toggle, self.reasoning_effort.as_deref())
    }
}

/// Optional Anthropic-style `thinking` field forwarded on `/v1/chat/completions`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum OpenAiThinking {
    /// Boolean toggle (`"thinking": true | false`).
    Enabled(bool),
    /// Structured object (`"thinking": {"type": "enabled" | "adaptive" | "disabled", "budget_tokens": ...}`).
    Obj {
        /// Mode label (`"enabled"`, `"adaptive"`, `"disabled"`).
        #[serde(
            rename = "type",
            default,
            deserialize_with = "deserialize_null_default"
        )]
        kind: String,
        /// Optional token budget (`Some(0)` disables thinking).
        #[serde(default)]
        budget_tokens: Option<usize>,
    },
}

impl OpenAiThinking {
    fn enabled(&self) -> Option<bool> {
        match self {
            Self::Enabled(b) => Some(*b),
            Self::Obj {
                kind,
                budget_tokens,
            } => {
                if *budget_tokens == Some(0) {
                    return Some(false);
                }
                match kind.trim().to_ascii_lowercase().as_str() {
                    "enabled" | "adaptive" => Some(true),
                    "disabled" | "off" | "none" => Some(false),
                    _ => None,
                }
            }
        }
    }
}

/// Optional unflattened `extra_body` fallback for SDK clients that wrap extension keys.
#[derive(Debug, Default, Deserialize)]
pub struct ChatExtraBody {
    /// Nested `chat_template_kwargs`.
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// Nested `enable_thinking`.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// Nested `reasoning_effort`.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Nested `reasoning`.
    #[serde(default)]
    pub reasoning: Option<OpenAiReasoning>,
    /// Nested `thinking`.
    #[serde(default)]
    pub thinking: Option<OpenAiThinking>,
    /// Nested `preserve_thinking`.
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
    /// Nested `presence_penalty`.
    #[serde(default)]
    pub presence_penalty: Option<f32>,
}

impl ChatExtraBody {
    fn resolve_preserve_thinking(&self) -> Option<bool> {
        self.preserve_thinking.or_else(|| {
            self.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.preserve_thinking)
        })
    }

    fn resolve_reasoning_controls(&self) -> Option<(Option<bool>, Option<ReasoningEffort>)> {
        tier_controls(self.enable_thinking, self.reasoning_effort.as_deref())
            .or_else(|| {
                self.chat_template_kwargs
                    .as_ref()
                    .and_then(ChatTemplateKwargs::controls)
            })
            .or_else(|| self.reasoning.as_ref().and_then(OpenAiReasoning::controls))
            .or_else(|| {
                self.thinking
                    .as_ref()
                    .and_then(OpenAiThinking::enabled)
                    .map(|b| (Some(b), None))
            })
    }
}

/// Optional OpenRouter / Responses-style `reasoning` parameter on `/v1/chat/completions`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum OpenAiReasoning {
    /// Boolean toggle (`"reasoning": true | false`).
    Enabled(bool),
    /// Effort label (`"reasoning": "high"`).
    Effort(String),
    /// Structured object (`"reasoning": {"effort": "high", "enabled": true, "max_tokens": 4096}`).
    Obj {
        /// Optional effort label (`"off"`, `"low"`, `"minimal"`, `"medium"`, `"high"`, `"xhigh"`).
        #[serde(default)]
        effort: Option<String>,
        /// Optional boolean thinking toggle.
        #[serde(default)]
        enabled: Option<bool>,
        /// Optional OpenRouter reasoning token budget (`0` disables, `> 0` enables).
        #[serde(default)]
        max_tokens: Option<usize>,
    },
}

impl OpenAiReasoning {
    fn controls(&self) -> Option<(Option<bool>, Option<ReasoningEffort>)> {
        match self {
            Self::Enabled(b) => Some((Some(*b), None)),
            Self::Effort(s) => tier_controls(None, Some(s.as_str())),
            Self::Obj {
                effort,
                enabled,
                max_tokens,
            } => {
                let toggle = (*enabled).or_else(|| max_tokens.map(|n| n > 0));
                tier_controls(toggle, effort.as_deref())
            }
        }
    }
}

/// Single `OpenAI` chat message supporting string, multi-part content, and tool calls/results.
#[derive(Debug, Deserialize)]
pub struct OpenAiMessage {
    /// Speaker role (`"system"`, `"developer"`, `"user"`, `"assistant"`, `"tool"`, `"function"`).
    pub role: String,
    /// Text string or content-part array.
    #[serde(default)]
    pub content: Option<OpenAiContent>,
    /// Optional historical reasoning block (`reasoning_content`).
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// Optional alternate historical reasoning field (`reasoning`; separate from `reasoning_content`
    /// so routers echoing both keys never trigger duplicate-field 422).
    #[serde(default)]
    pub reasoning: Option<String>,
    /// Optional historical tool invocations on an assistant turn.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub tool_calls: Vec<OpenAiToolCallIn>,
    /// Optional legacy `OpenAI` single `function_call` on an assistant turn.
    #[serde(default)]
    pub function_call: Option<OpenAiFunctionCallIn>,
    /// Optional tool call ID on a `role: "tool"` turn.
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

/// Incoming historical `OpenAI` assistant tool call.
#[derive(Debug, Deserialize)]
pub struct OpenAiToolCallIn {
    /// Call identifier.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub id: String,
    /// Function call descriptor.
    pub function: OpenAiFunctionCallIn,
}

/// Incoming `OpenAI` function call name + JSON arguments string (or JSON object normalized to string).
#[derive(Debug, Deserialize)]
pub struct OpenAiFunctionCallIn {
    /// Function name.
    pub name: String,
    /// JSON-encoded argument string (accepts raw JSON objects from router/Ollama bridges too).
    #[serde(default, deserialize_with = "deserialize_tool_arguments")]
    pub arguments: String,
}

/// `OpenAI` message content field (plain string or typed content-part array).
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum OpenAiContent {
    /// Plain text content.
    Text(String),
    /// Content parts array (text parts concatenated).
    Parts(Vec<OpenAiContentPart>),
}

/// Single entry inside an `OpenAI` content-parts array (`text`, `image_url`, `video_url`, `input_audio`, `audio_url`, `image`, `video`, `audio`).
#[derive(Debug, Deserialize)]
pub struct OpenAiContentPart {
    /// Part type (`"text"`, `"thinking"`, `"image_url"`, `"video_url"`, `"input_audio"`, `"audio_url"`, `"image"`, `"video"`, `"audio"`).
    #[serde(rename = "type", default)]
    pub kind: String,
    /// Part text body.
    #[serde(default)]
    pub text: Option<String>,
    /// Optional Mistral / Vibe native thinking payload (`{"type":"thinking","thinking":[{"type":"text","text":"..."}]}` or string).
    #[serde(default)]
    pub thinking: Option<serde_json::Value>,
    /// `OpenAI` image URL descriptor (`{"url": "data:image/...;base64,..."}` or bare string).
    #[serde(default)]
    pub image_url: Option<OpenAiMediaUrl>,
    /// `OpenAI`-style video URL descriptor (`{"url": "data:video/...;base64,..."}` or path).
    #[serde(default)]
    pub video_url: Option<OpenAiMediaUrl>,
    /// Official `OpenAI` `input_audio` descriptor (`{"data": "<base64>", "format": "wav" | "mp3"}`).
    #[serde(default)]
    pub input_audio: Option<OpenAiInputAudio>,
    /// `OpenAI`-compatible audio URL descriptor (`{"url": "data:audio/...;base64,..."}` or local path).
    #[serde(default)]
    pub audio_url: Option<OpenAiMediaUrl>,
    /// Flat HF-style image reference (`"image": "..."`).
    #[serde(default)]
    pub image: Option<String>,
    /// Flat HF-style video reference (`"video": "..."`).
    #[serde(default)]
    pub video: Option<String>,
    /// Flat audio reference (`"audio": "..."`).
    #[serde(default)]
    pub audio: Option<String>,
}

/// Official `OpenAI` `input_audio` content part (`{"data": "<base64>", "format": "wav"}`).
#[derive(Debug, Deserialize)]
pub struct OpenAiInputAudio {
    /// Base64-encoded raw audio payload (or data URI).
    pub data: String,
    /// Container format hint (`"wav"`, `"mp3"`, `"m4a"`, `"flac"`, `"ogg"`).
    #[serde(default = "default_audio_format")]
    pub format: String,
}

fn default_audio_format() -> String {
    "wav".to_owned()
}

/// `OpenAI` `image_url` / `video_url` value (nested `{ "url": ... }` object or bare string).
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum OpenAiMediaUrl {
    /// Bare URL / data URI string.
    Url(String),
    /// Standard `{ "url": "..." }` object.
    Obj {
        /// Data URI or local file path.
        url: String,
    },
}

impl OpenAiMediaUrl {
    /// Extracts the underlying URL / data URI string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Url(s) | Self::Obj { url: s } => s.as_str(),
        }
    }
}

/// `OpenAI` `stop` parameter accepting either a single string or a list of strings.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum StopParam {
    /// Single stop string.
    Single(String),
    /// Multiple stop strings.
    List(Vec<String>),
}

#[derive(Serialize)]
pub(crate) struct OpenAiUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: PromptTokensDetails,
}

#[derive(Serialize)]
pub(crate) struct PromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Serialize)]
pub(crate) struct OpenAiToolCallOut {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: OpenAiFunctionCallOut,
}

#[derive(Serialize)]
pub(crate) struct OpenAiFunctionCallOut {
    pub name: String,
    pub arguments: String,
}

#[derive(Serialize)]
pub(crate) struct OpenAiToolCallDelta {
    pub index: usize,
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: OpenAiFunctionCallOut,
}

#[derive(Serialize)]
pub(crate) struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: OpenAiUsage,
    pub x_oxil: OxilMetricsJson,
}

#[derive(Serialize)]
pub(crate) struct ChatChoice {
    pub index: usize,
    pub message: AssistantMessageOut,
    pub finish_reason: &'static str,
}

#[derive(Serialize)]
pub(crate) struct AssistantMessageOut {
    pub role: &'static str,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<OpenAiToolCallOut>,
}

#[derive(Serialize)]
pub(crate) struct ChatChunkResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<OpenAiUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x_oxil: Option<OxilMetricsJson>,
}

#[derive(Serialize)]
pub(crate) struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatDelta,
    pub finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
pub(crate) struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiToolCallDelta>>,
}

pub use crate::schema_anthropic::AnthropicMessagesRequest;
pub(crate) use crate::schema_anthropic::{
    AnthropicContent, AnthropicMessage, AnthropicMessageResponse, AnthropicOutBlock,
    AnthropicSystem, AnthropicToolResultBody, AnthropicUsage,
};
