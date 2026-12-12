//! Wire DTO schemas for `OpenAI` `/v1/chat/completions` and Anthropic `/v1/messages`
//! including full function / tool calling (`tools`, `tool_calls`, `tool_use`, `tool_result`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::sse::OxilMetricsJson;

/// `OpenAI` `/v1/chat/completions` request payload.
#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    /// Target model identifier.
    #[serde(default)]
    pub model: String,
    /// Ordered conversation turns.
    pub messages: Vec<OpenAiMessage>,
    /// Optional function/tool JSON schemas exposed to the model.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Optional tool choice control (`"none"`, `"auto"`, `"required"`, or object).
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// Maximum tokens to generate (`max_tokens` or `max_completion_tokens`).
    #[serde(default, alias = "max_completion_tokens")]
    pub max_tokens: Option<usize>,
    /// Sampling temperature (`0.0` enables greedy `MTP`; `> 0.0` enables stochastic `MTP`).
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling threshold.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-K truncation count.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Optional literal stop string(s).
    #[serde(default)]
    pub stop: Option<StopParam>,
    /// Enable Server-Sent Events streaming.
    #[serde(default)]
    pub stream: bool,
    /// Optional PRNG seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Optional `Qwen4` reasoning effort (`"off"`, `"low"`, `"high"`, `"xhigh"`).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Optional boolean thinking toggle.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
}

/// Single `OpenAI` chat message supporting string, multi-part content, and tool calls/results.
#[derive(Debug, Deserialize)]
pub struct OpenAiMessage {
    /// Speaker role (`"system"`, `"developer"`, `"user"`, `"assistant"`, `"tool"`).
    pub role: String,
    /// Text string or content-part array.
    #[serde(default)]
    pub content: Option<OpenAiContent>,
    /// Optional historical reasoning block.
    #[serde(default, alias = "reasoning")]
    pub reasoning_content: Option<String>,
    /// Optional historical tool invocations on an assistant turn.
    #[serde(default)]
    pub tool_calls: Vec<OpenAiToolCallIn>,
    /// Optional tool call ID on a `role: "tool"` turn.
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

/// Incoming historical `OpenAI` assistant tool call.
#[derive(Debug, Deserialize)]
pub struct OpenAiToolCallIn {
    /// Call identifier.
    #[serde(default)]
    pub id: String,
    /// Function call descriptor.
    pub function: OpenAiFunctionCallIn,
}

/// Incoming `OpenAI` function call name + JSON arguments string.
#[derive(Debug, Deserialize)]
pub struct OpenAiFunctionCallIn {
    /// Function name.
    pub name: String,
    /// JSON-encoded argument string.
    #[serde(default)]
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

/// Single entry inside an `OpenAI` content-parts array (`text`, `image_url`, `video_url`, `image`, `video`).
#[derive(Debug, Deserialize)]
pub struct OpenAiContentPart {
    /// Part type (`"text"`, `"image_url"`, `"video_url"`, `"image"`, `"video"`).
    #[serde(rename = "type", default)]
    pub kind: String,
    /// Part text body.
    #[serde(default)]
    pub text: Option<String>,
    /// `OpenAI` image URL descriptor (`{"url": "data:image/...;base64,..."}` or bare string).
    #[serde(default)]
    pub image_url: Option<OpenAiMediaUrl>,
    /// `OpenAI`-style video URL descriptor (`{"url": "data:video/...;base64,..."}` or path).
    #[serde(default)]
    pub video_url: Option<OpenAiMediaUrl>,
    /// Flat HF-style image reference (`"image": "..."`).
    #[serde(default)]
    pub image: Option<String>,
    /// Flat HF-style video reference (`"video": "..."`).
    #[serde(default)]
    pub video: Option<String>,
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
