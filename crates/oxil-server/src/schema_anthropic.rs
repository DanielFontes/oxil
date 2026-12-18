//! Anthropic `/v1/messages` request and response DTOs (text, thinking, `tool_use`, images, videos).

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use crate::schema::{deserialize_null_default, deserialize_optional_top_k};
use crate::sse::OxilMetricsJson;

fn deserialize_null_default_max_tokens<'de, D>(deserializer: D) -> Result<usize, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<usize>::deserialize(deserializer)?.unwrap_or_else(default_max_tokens))
}

/// Anthropic `/v1/messages` request payload.
#[derive(Debug, Deserialize)]
pub struct AnthropicMessagesRequest {
    /// Target model identifier.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub model: String,
    /// Optional top-level system prompt (plain string or content blocks).
    #[serde(default)]
    pub system: Option<AnthropicSystem>,
    /// Ordered conversation turns (`user` / `assistant`).
    pub messages: Vec<AnthropicMessage>,
    /// Optional Anthropic tool schemas (`{ name, description, input_schema }`).
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub tools: Vec<Value>,
    /// Optional tool choice control (`{ "type": "auto" | "any" | "none" | "tool" }`).
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Maximum tokens to generate.
    #[serde(
        default = "default_max_tokens",
        deserialize_with = "deserialize_null_default_max_tokens"
    )]
    pub max_tokens: usize,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling threshold.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-K truncation count (`-1` or `0` disables top-K truncation).
    #[serde(default, deserialize_with = "deserialize_optional_top_k")]
    pub top_k: Option<usize>,
    /// Literal stop sequences.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub stop_sequences: Vec<String>,
    /// Enable Anthropic Server-Sent Events streaming.
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub stream: bool,
    /// Optional extended thinking control (`{ "type": "enabled" | "adaptive" | "disabled" }`).
    #[serde(default)]
    pub thinking: Option<AnthropicThinking>,
    /// Optional output configuration (`{ "effort": "low" | "medium" | "high" | "max" }`).
    #[serde(default)]
    pub output_config: Option<AnthropicOutputConfig>,
}

/// Anthropic `output_config` block controlling adaptive reasoning effort and structured output format.
#[derive(Debug, Deserialize)]
pub struct AnthropicOutputConfig {
    /// Effort level (`"low"`, `"medium"`, `"high"`, `"max"`).
    #[serde(default)]
    pub effort: Option<String>,
    /// Optional structured output format (`{ "type": "json_schema", "schema": { ... } }`).
    #[serde(default)]
    pub format: Option<AnthropicOutputFormat>,
}

/// Anthropic `output_config.format` structured output constraint.
#[derive(Debug, Default, Deserialize)]
pub struct AnthropicOutputFormat {
    /// Format kind (`"json_schema"`, `"json_object"`, or `"text"`).
    #[serde(
        rename = "type",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub kind: String,
    /// JSON Schema document when `type == "json_schema"`.
    #[serde(default)]
    pub schema: Option<Value>,
}

const fn default_max_tokens() -> usize {
    1024
}

/// Anthropic `system` field (plain string or array of text blocks).
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum AnthropicSystem {
    /// Plain system string.
    Text(String),
    /// Content block array (e.g. with `cache_control`).
    Blocks(Vec<AnthropicContentBlock>),
}

/// Anthropic `thinking` configuration block.
#[derive(Debug, Deserialize)]
pub struct AnthropicThinking {
    /// `"enabled"`, `"adaptive"`, or `"disabled"`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Optional thinking token budget (`Some(0)` disables thinking).
    #[serde(default)]
    pub budget_tokens: Option<usize>,
}

/// Single Anthropic conversation message.
#[derive(Debug, Deserialize)]
pub struct AnthropicMessage {
    /// `"user"` or `"assistant"`.
    pub role: String,
    /// String or array of content blocks.
    pub content: AnthropicContent,
}

/// Anthropic message content field.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum AnthropicContent {
    /// Plain text body.
    Text(String),
    /// Structured content block array.
    Blocks(Vec<AnthropicContentBlock>),
}

/// Single Anthropic input content block (`text`, `thinking`, `image`, `video`, `tool_use`, `tool_result`).
#[derive(Debug, Deserialize)]
pub struct AnthropicContentBlock {
    /// Block kind (`"text"`, `"thinking"`, `"image"`, `"video"`, `"tool_use"`, `"tool_result"`).
    #[serde(rename = "type", default)]
    pub kind: String,
    /// Text payload when `kind == "text"`.
    #[serde(default)]
    pub text: Option<String>,
    /// Thinking payload when `kind == "thinking"`.
    #[serde(default)]
    pub thinking: Option<String>,
    /// Media payload when `kind == "image"` or `"video"`.
    #[serde(default)]
    pub source: Option<AnthropicMediaSource>,
    /// Tool use call ID when `kind == "tool_use"`.
    #[serde(default)]
    pub id: Option<String>,
    /// Tool name when `kind == "tool_use"`.
    #[serde(default)]
    pub name: Option<String>,
    /// Tool JSON input object when `kind == "tool_use"`.
    #[serde(default)]
    pub input: Option<Value>,
    /// Referenced tool call ID when `kind == "tool_result"`.
    #[serde(default)]
    pub tool_use_id: Option<String>,
    /// Tool result body when `kind == "tool_result"` (string or nested text blocks).
    #[serde(default)]
    pub content: Option<AnthropicToolResultBody>,
}

/// Anthropic `image` / `video` block `source` payload (`base64` or `url`).
#[derive(Debug, Deserialize)]
pub struct AnthropicMediaSource {
    /// Source encoding kind (`"base64"` or `"url"`).
    #[serde(
        rename = "type",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub kind: String,
    /// MIME type such as `"image/png"`, `"image/jpeg"`, `"video/mp4"`.
    #[serde(default)]
    pub media_type: Option<String>,
    /// Base64 payload when `kind == "base64"`.
    #[serde(default)]
    pub data: Option<String>,
    /// Local path or `file://` URL when `kind == "url"`.
    #[serde(default)]
    pub url: Option<String>,
}

/// Anthropic `tool_result.content` payload (plain string or nested text blocks).
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum AnthropicToolResultBody {
    /// Plain string result.
    Text(String),
    /// Nested content blocks array.
    Blocks(Vec<AnthropicToolTextPart>),
}

/// Single text, media (`image`/`video`), or `tool_reference` part inside an Anthropic `tool_result` block array.
#[derive(Debug, Deserialize)]
pub struct AnthropicToolTextPart {
    /// Block kind (`"text"`, `"image"`, `"video"`, `"tool_reference"`).
    #[serde(
        rename = "type",
        default,
        deserialize_with = "deserialize_null_default"
    )]
    pub kind: String,
    /// Text payload.
    #[serde(default)]
    pub text: Option<String>,
    /// Media payload when `kind == "image"` or `"video"` inside a `tool_result` (e.g. Claude Code `Read`).
    #[serde(default)]
    pub source: Option<AnthropicMediaSource>,
    /// Tool name payload emitted by Claude Code `ToolSearch` (`type: "tool_reference"`).
    #[serde(default)]
    pub tool_name: Option<String>,
}

#[derive(Serialize)]
#[serde(tag = "type")]
pub(crate) enum AnthropicOutBlock {
    #[serde(rename = "thinking")]
    Thinking { thinking: String, signature: String },
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

#[derive(Serialize)]
#[allow(clippy::struct_field_names)]
pub(crate) struct AnthropicUsage {
    pub input_tokens: usize,
    pub cache_creation_input_tokens: usize,
    pub cache_read_input_tokens: usize,
    pub output_tokens: usize,
}

#[derive(Serialize)]
pub(crate) struct AnthropicMessageResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub role: &'static str,
    pub model: String,
    pub content: Vec<AnthropicOutBlock>,
    pub stop_reason: &'static str,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
    pub x_oxil: OxilMetricsJson,
}
