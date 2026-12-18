//! Official `Qwen4` `ChatML` protocol encoder (`encoding_qwen4.py`) and deterministic
//! semantic chunker for `HYPIC-Qwen4` prefix reuse and mid-context stitching.

use oxil_backend::TokenId;
use serde_json::Value;

use crate::media::{ContentPart, MediaInput};
use crate::media_video::{MediaExpansion, append_msg_body};
use crate::tokenizer::Qwen4Tokenizer;
use crate::tool_call::{
    ChatToolCall, append_tool_call_segments, append_tools_block_segments, normalize_tool_schema,
    reorder_tool_results,
};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Supported chat turn roles in `Qwen4` conversations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    /// System instruction turn.
    System,
    /// `OpenAI` `developer` role (normalized to `System` per `encoding_qwen4.py`).
    Developer,
    /// User message turn.
    User,
    /// Assistant response turn.
    Assistant,
    /// Tool response turn.
    Tool,
}

/// Reasoning effort mode matching `Qwen4ChatEncoder::SUPPORTED_REASONING_EFFORTS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReasoningEffort {
    /// Disable reasoning (`<think></think>` prefill).
    #[default]
    Off,
    /// Low reasoning effort (`<think>` open).
    Low,
    /// High reasoning effort (`<think>` open).
    High,
    /// Extra-high reasoning effort (`<think>` open).
    XHigh,
}

impl ReasoningEffort {
    /// Parses a reasoning effort label (`"off"`, `"low"`, `"high"`, `"xhigh"`).
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        match label.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Some(Self::Off),
            "low" | "minimal" => Some(Self::Low),
            "high" | "medium" => Some(Self::High),
            "xhigh" | "max" => Some(Self::XHigh),
            _ => None,
        }
    }

    /// Resolves `(enable_thinking, reasoning_effort)` controls per `Qwen4ChatEncoder`.
    #[must_use]
    pub fn resolve(enable_thinking: Option<bool>, effort: Option<Self>) -> Self {
        match (enable_thinking, effort) {
            (Some(false), _) | (None, Some(Self::Off) | None) => Self::Off,
            (_, Some(e)) => e,
            (Some(true), None) => Self::High,
        }
    }

    const fn system_instruction(self) -> &'static str {
        match self {
            Self::Off => "Reasoning effort is set to off.",
            Self::Low => "Reasoning effort is set to low.",
            Self::High => "Reasoning effort is set to high.",
            Self::XHigh => "Reasoning effort is set to xhigh.",
        }
    }
}

/// Normalized chat message input shared by `OpenAI` and Anthropic HTTP handlers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// Speaker role.
    pub role: ChatRole,
    /// Plain text message body (used when `parts` is empty).
    pub content: String,
    /// Optional ordered multimodal content parts (text + images/videos).
    pub parts: Vec<ContentPart>,
    /// Optional historical reasoning block (for assistant turns).
    pub reasoning_content: Option<String>,
    /// Historical function invocations emitted on an assistant turn.
    pub tool_calls: Vec<ChatToolCall>,
    /// Tool call identifier associated with a `ChatRole::Tool` response turn.
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    /// Constructs a plain text chat message with no tool calls or reasoning content.
    #[must_use]
    pub fn text(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            parts: Vec::new(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// Constructs a multimodal chat message carrying ordered text and media parts.
    #[must_use]
    pub fn multimodal(role: ChatRole, parts: Vec<ContentPart>) -> Self {
        Self {
            role,
            content: String::new(),
            parts,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

/// Collects all [`MediaInput`] references in exact prompt reading order (matching tool reordering).
#[must_use]
pub fn collect_message_media(messages: &[ChatMessage]) -> Vec<MediaInput> {
    let ordered = reorder_tool_results(messages);
    let mut out = Vec::new();
    for msg in &ordered {
        for part in &msg.parts {
            if let ContentPart::Media(m) = part {
                out.push(m.clone());
            }
        }
    }
    out
}

/// Contiguous chat prompt segment tagged with control-token permission (anti-injection).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeSegment {
    /// Raw text slice.
    pub text: String,
    /// `true` only for protocol scaffolding (`<|im_start|>`, `<|im_end|>`, `<think>`).
    pub allow_special: bool,
}

impl EncodeSegment {
    pub(crate) fn special(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            allow_special: true,
        }
    }

    pub(crate) fn data(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            allow_special: false,
        }
    }
}

/// Strips historical assistant `reasoning_content` strictly before the last `ChatRole::User`
/// turn when `preserve_thinking == false`, matching `encoding_qwen4.py::normalize_messages`.
///
/// When `preserve_thinking == true` or no `User` turn exists, messages are returned unchanged.
#[must_use]
pub fn apply_preserve_thinking(
    messages: &[ChatMessage],
    preserve_thinking: bool,
) -> Vec<ChatMessage> {
    if preserve_thinking {
        return messages.to_vec();
    }
    let Some(last_user) = messages.iter().rposition(|m| m.role == ChatRole::User) else {
        return messages.to_vec();
    };
    messages
        .iter()
        .enumerate()
        .map(|(i, m)| {
            if i < last_user && m.role == ChatRole::Assistant && m.reasoning_content.is_some() {
                let mut stripped = m.clone();
                stripped.reasoning_content = None;
                stripped
            } else {
                m.clone()
            }
        })
        .collect()
}

/// Renders `messages` into per-turn segment groups matching `encoding_qwen4.py`.
#[must_use]
pub fn render_qwen4_turn_segments(
    messages: &[ChatMessage],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<Vec<EncodeSegment>> {
    render_qwen4_turn_segments_with_tools(messages, &[], effort, add_generation_prompt)
}

/// Renders `messages` and normalized `tools` into per-turn segment groups matching `encoding_qwen4.py`.
///
/// The `# Tools` XML block is embedded inside the leading system turn (`tools_target = 0`),
/// consecutive `tool` turns are reordered to match preceding assistant `tool_calls` IDs,
/// and the final entry (when `add_generation_prompt` is `true`) is the assistant generation prefix.
#[must_use]
pub fn render_qwen4_turn_segments_with_tools(
    messages: &[ChatMessage],
    tools: &[Value],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<Vec<EncodeSegment>> {
    render_turns_inner(messages, tools, effort, add_generation_prompt, None)
}

fn render_turns_inner(
    messages: &[ChatMessage],
    tools: &[Value],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
    expansions: Option<&[MediaExpansion]>,
) -> Vec<Vec<EncodeSegment>> {
    let tools_norm: Vec<Value> = tools.iter().filter_map(normalize_tool_schema).collect();
    let ordered = reorder_tool_results(messages);
    let mut turns: Vec<Vec<EncodeSegment>> = Vec::with_capacity(ordered.len() + 2);
    let mut exp_idx = 0usize;

    let mut lead = vec![
        EncodeSegment::special(format!("{IM_START}system\n")),
        EncodeSegment::data(effort.system_instruction()),
    ];
    if !tools_norm.is_empty() {
        lead.push(EncodeSegment::special("\n\n"));
        append_tools_block_segments(&mut lead, &tools_norm);
    }
    lead.push(EncodeSegment::special(format!("{IM_END}\n")));
    turns.push(lead);

    for msg in &ordered {
        let mut segs = Vec::new();
        match msg.role {
            ChatRole::System | ChatRole::Developer => {
                segs.push(EncodeSegment::special(format!("{IM_START}system\n")));
                append_msg_body(&mut segs, msg, expansions, &mut exp_idx);
                segs.push(EncodeSegment::special(format!("{IM_END}\n")));
            }
            ChatRole::User => {
                segs.push(EncodeSegment::special(format!("{IM_START}user\n")));
                append_msg_body(&mut segs, msg, expansions, &mut exp_idx);
                segs.push(EncodeSegment::special(format!("{IM_END}\n")));
            }
            ChatRole::Tool => {
                segs.push(EncodeSegment::special(format!("{IM_START}tool\n")));
                append_msg_body(&mut segs, msg, expansions, &mut exp_idx);
                segs.push(EncodeSegment::special(format!("\n{IM_END}\n")));
            }
            ChatRole::Assistant => {
                segs.push(EncodeSegment::special(format!("{IM_START}assistant\n")));
                let reasoning = msg.reasoning_content.as_deref().unwrap_or("").trim();
                segs.push(EncodeSegment::special(THINK_OPEN));
                if !reasoning.is_empty() {
                    segs.push(EncodeSegment::data(reasoning));
                }
                segs.push(EncodeSegment::special(THINK_CLOSE));
                let body = msg.content.trim();
                if !body.is_empty() {
                    segs.push(EncodeSegment::data(body));
                }
                for tc in &msg.tool_calls {
                    append_tool_call_segments(&mut segs, tc);
                }
                segs.push(EncodeSegment::special(format!("{IM_END}\n")));
            }
        }
        turns.push(segs);
    }

    if add_generation_prompt {
        let mut gen_segs = vec![
            EncodeSegment::special(format!("{IM_START}assistant\n")),
            EncodeSegment::special(THINK_OPEN),
        ];
        if effort == ReasoningEffort::Off {
            gen_segs.push(EncodeSegment::special(THINK_CLOSE));
        }
        turns.push(gen_segs);
    }
    turns
}

/// Encodes `messages` into a flat `Qwen4` token sequence.
#[must_use]
pub fn encode_qwen4_chat(
    tokenizer: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<TokenId> {
    encode_qwen4_chat_with_tools(tokenizer, messages, &[], effort, add_generation_prompt)
}

/// Encodes `messages` and optional `tools` into a flat `Qwen4` token sequence.
#[must_use]
pub fn encode_qwen4_chat_with_tools(
    tokenizer: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    tools: &[Value],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> Vec<TokenId> {
    let turns =
        render_qwen4_turn_segments_with_tools(messages, tools, effort, add_generation_prompt);
    let mut ids = Vec::new();
    for segs in &turns {
        for seg in segs {
            tokenizer.encode_segment_into(&seg.text, seg.allow_special, &mut ids);
        }
    }
    ids
}

/// Encodes `messages` into deterministic semantic chunks for `HYPIC-Qwen4` prefix caching.
#[must_use]
pub fn chunk_qwen4_chat(
    tokenizer: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    effort: ReasoningEffort,
    max_chunk_tokens: usize,
) -> Vec<Vec<TokenId>> {
    chunk_qwen4_chat_with_tools(tokenizer, messages, &[], effort, max_chunk_tokens)
}

/// Encodes `messages` and optional `tools` into deterministic semantic chunks for `HYPIC-Qwen4`
/// prefix caching and mid-context algebraic stitching.
#[must_use]
pub fn chunk_qwen4_chat_with_tools(
    tokenizer: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    tools: &[Value],
    effort: ReasoningEffort,
    max_chunk_tokens: usize,
) -> Vec<Vec<TokenId>> {
    chunk_turns(
        tokenizer,
        &render_qwen4_turn_segments_with_tools(messages, tools, effort, true),
        max_chunk_tokens,
    )
}

/// Encodes multimodal `messages`, `tools`, and expanded image/video pads into deterministic chunks.
#[must_use]
pub fn chunk_qwen4_chat_multimodal(
    tokenizer: &Qwen4Tokenizer,
    messages: &[ChatMessage],
    tools: &[Value],
    effort: ReasoningEffort,
    expansions: &[MediaExpansion],
    max_chunk_tokens: usize,
) -> Vec<Vec<TokenId>> {
    chunk_turns(
        tokenizer,
        &render_turns_inner(messages, tools, effort, true, Some(expansions)),
        max_chunk_tokens,
    )
}

fn chunk_turns(
    tokenizer: &Qwen4Tokenizer,
    turns: &[Vec<EncodeSegment>],
    max_chunk_tokens: usize,
) -> Vec<Vec<TokenId>> {
    let chunk_cap = max_chunk_tokens.max(512);
    let mut chunks: Vec<Vec<TokenId>> = Vec::with_capacity(turns.len());
    for segs in turns {
        let mut turn_ids = Vec::new();
        for seg in segs {
            tokenizer.encode_segment_into(&seg.text, seg.allow_special, &mut turn_ids);
        }
        if !turn_ids.is_empty() {
            push_turn_chunks(&turn_ids, chunk_cap, &mut chunks);
        }
    }
    chunks
}

pub(crate) fn push_turn_chunks(
    turn_ids: &[TokenId],
    chunk_cap: usize,
    chunks: &mut Vec<Vec<TokenId>>,
) {
    // Scale chunk width on oversized messages (`>= 16K` -> `8K`, `>= 64K` -> `16K`) ONLY when the
    // caller uses the standard `>= 4096` chunk cap (48+ GB Macs). Explicit smaller caps (e.g.
    // `--chunk-tokens 512` or the 24 GB Mac `<= 2048` tier cap) are strictly respected.
    let eff_cap = if chunk_cap < 4_096 {
        chunk_cap
    } else if turn_ids.len() >= 65_536 {
        chunk_cap.max(16_384)
    } else if turn_ids.len() >= 16_384 {
        chunk_cap.max(8_192)
    } else {
        chunk_cap
    };
    if turn_ids.len() <= eff_cap + eff_cap / 4 {
        chunks.push(turn_ids.to_vec());
        return;
    }
    let mut offset = 0usize;
    while offset < turn_ids.len() {
        let rem = turn_ids.len() - offset;
        if rem <= eff_cap + eff_cap / 4 {
            // Keep trailing chunk granularity at `chunk_cap` so tail edits inside large turns
            // never force recomputing an oversized 6K-10K final chunk.
            if eff_cap > chunk_cap && rem > chunk_cap + chunk_cap / 4 {
                chunks.push(turn_ids[offset..offset + chunk_cap].to_vec());
                offset += chunk_cap;
                continue;
            }
            chunks.push(turn_ids[offset..].to_vec());
            break;
        }
        chunks.push(turn_ids[offset..offset + eff_cap].to_vec());
        offset += eff_cap;
    }
}

/// Splits a raw pre-tokenized prompt into fixed-size chunks for `HYPIC-Qwen4`.
#[must_use]
pub fn chunk_raw_tokens(tokens: &[TokenId], max_chunk_tokens: usize) -> Vec<Vec<TokenId>> {
    let chunk_cap = max_chunk_tokens.max(512);
    if tokens.is_empty() {
        return Vec::new();
    }
    tokens.chunks(chunk_cap).map(<[TokenId]>::to_vec).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_turn_chunks_honors_explicit_small_caps_on_32k_and_64k() {
        let toks_32k = vec![TokenId(42); 32_600];
        let mut chunks_512 = Vec::new();
        push_turn_chunks(&toks_32k, 512, &mut chunks_512);
        assert!(chunks_512.iter().all(|c| c.len() <= 640));
        assert!(chunks_512.len() >= 60);

        let toks_68k = vec![TokenId(42); 68_000];
        let mut chunks_2k = Vec::new();
        push_turn_chunks(&toks_68k, 2_048, &mut chunks_2k);
        assert!(chunks_2k.iter().all(|c| c.len() <= 2_560));

        // Standard >= 4096 cap keeps 8K/16K mega-context scaling on 48-512 GB Macs.
        let mut chunks_4k = Vec::new();
        push_turn_chunks(&toks_68k, 4_096, &mut chunks_4k);
        assert_eq!(chunks_4k[0].len(), 16_384);
    }
}
