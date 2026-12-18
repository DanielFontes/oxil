//! Deterministic byte + control-token automaton enforcing native `Qwen4` `<tool_call>` syntax
//! for `tool_choice: "required"` / `"any"` and forced named tool calls.
//!
//! Enforces the exact XML protocol parsed by [`oxil_models::parse_qwen4_tool_call_body_with_tools`]:
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```

use oxil_backend::TokenId;
use oxil_models::Qwen4Tokenizer;

use crate::grammar_lex::{Utf8State, is_ws, mark_utf8_cont_bytes, step_utf8_byte};
use crate::grammar_types::ToolConstraintSpec;

const FN_OPEN_PREFIX: &[u8] = b"<function=";
const PARAM_OPEN_PREFIX: &[u8] = b"<parameter=";
const PARAM_CLOSE_TAG: &[u8] = b"</parameter>";
const FN_CLOSE_TAG: &[u8] = b"</function>";
const LITERAL_TOOL_OPEN: &[u8] = b"<tool_call>";
const LITERAL_TOOL_CLOSE: &[u8] = b"</tool_call>";
const MAX_LEADING_WS: u8 = 4;
const MAX_OPEN_PARAM_NAME_LEN: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolState {
    /// Expecting `<tool_call>` control token (or literal fallback if checkpoint lacks special ID).
    BeforeOpen { ws: u8, lit_pos: usize },
    /// After `<tool_call>`: optional `\n`, then `<function=`.
    ExpectFnPrefix { allow_nl: bool, pos: usize },
    /// Reading function name bytes up to `>` (prefix-constrained to `allowed_tools`).
    FnName { buf: Vec<u8> },
    /// Expecting `\n` immediately after `<function=NAME>`.
    ExpectFnNl { tool_idx: usize },
    /// Ready for `<parameter=...>` or `</function>` (optional `\n` allowed after `</parameter>`).
    BetweenParams {
        tool_idx: usize,
        seen_params: Vec<String>,
        allow_nl: bool,
    },
    /// Saw `<` while between params: next byte must be `p` (`<parameter=`) or `/` (`</function>`).
    TagDispatch {
        tool_idx: usize,
        seen_params: Vec<String>,
    },
    /// Matching remaining bytes of `<parameter=` (`pos >= 2`).
    ExpectParamPrefix {
        tool_idx: usize,
        seen_params: Vec<String>,
        pos: usize,
    },
    /// Reading parameter key bytes up to `>`.
    ParamName {
        tool_idx: usize,
        seen_params: Vec<String>,
        buf: Vec<u8>,
    },
    /// Expecting `\n` after `<parameter=KEY>`.
    ExpectParamNl {
        tool_idx: usize,
        seen_params: Vec<String>,
    },
    /// Reading arbitrary valid UTF-8 parameter value until `</parameter>` (forbids `</function>`).
    ParamValue {
        tool_idx: usize,
        seen_params: Vec<String>,
        utf8: Utf8State,
        close_match: u8,
        fn_close_guard: u8,
    },
    /// Matching remaining bytes of `</function>` (`pos >= 2`).
    ExpectFnClose { pos: usize },
    /// After `</function>`: optional `\n`, then `</tool_call>` control token (or literal fallback).
    BeforeClose { allow_nl: bool, lit_pos: usize },
    /// Completed at least one tool call (`EOS` allowed; optional extra `<tool_call>` if `allow_multiple`).
    AfterClose { ws: u8, lit_pos: usize },
}

/// Deterministic automaton enforcing one or more valid `Qwen4` `<tool_call>` blocks.
#[derive(Debug, Clone)]
pub struct Qwen4ToolAutomaton {
    allowed_tools: Vec<ToolConstraintSpec>,
    allow_multiple: bool,
    open_tok_id: Option<TokenId>,
    close_tok_id: Option<TokenId>,
    state: ToolState,
}

impl Qwen4ToolAutomaton {
    /// Builds a tool-call automaton from normalized tool specs and tokenizer control IDs.
    pub fn new(
        allowed_tools: Vec<ToolConstraintSpec>,
        allow_multiple: bool,
        open_tok_id: Option<TokenId>,
        close_tok_id: Option<TokenId>,
    ) -> Result<Self, String> {
        if allowed_tools.is_empty() {
            return Err("tool constraint requires at least one declared tool".to_owned());
        }
        let mut seen_names: Vec<&str> = Vec::with_capacity(allowed_tools.len());
        for spec in &allowed_tools {
            if spec.name.is_empty()
                || spec.name.trim() != spec.name
                || contains_forbidden_tag_char(&spec.name)
            {
                return Err(format!(
                    "tool constraint has invalid tool name `{}`",
                    spec.name
                ));
            }
            if seen_names.contains(&spec.name.as_str()) {
                return Err(format!(
                    "tool constraint contains duplicate tool name `{}`",
                    spec.name
                ));
            }
            seen_names.push(spec.name.as_str());
            for req in &spec.required_params {
                if req.is_empty() || contains_forbidden_tag_char(req) {
                    return Err(format!(
                        "tool `{}` has invalid required parameter name `{req}`",
                        spec.name
                    ));
                }
            }
            if let Some(allowed) = spec.allowed_params.as_ref() {
                for p in allowed {
                    if p.is_empty() || contains_forbidden_tag_char(p) {
                        return Err(format!(
                            "tool `{}` has invalid parameter name `{p}`",
                            spec.name
                        ));
                    }
                }
                for req in &spec.required_params {
                    if !allowed.iter().any(|a| a == req) {
                        return Err(format!(
                            "tool `{}` requires undeclared parameter `{req}`",
                            spec.name
                        ));
                    }
                }
            }
        }
        Ok(Self {
            allowed_tools,
            allow_multiple,
            open_tok_id,
            close_tok_id,
            state: ToolState::BeforeOpen { ws: 0, lit_pos: 0 },
        })
    }

    /// Returns `true` when a complete tool call has been closed and `EOS` is permitted.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        matches!(self.state, ToolState::AfterClose { lit_pos: 0, .. })
    }

    /// Returns `true` if `tok` is accepted in the current automaton state.
    #[must_use]
    pub fn accepts_token(&self, tokenizer: &Qwen4Tokenizer, tok: TokenId) -> bool {
        self.step_token(tokenizer, tok).is_some()
    }

    /// Advances the automaton by `tok`, returning `false` without mutating if rejected.
    pub fn advance_token(&mut self, tokenizer: &Qwen4Tokenizer, tok: TokenId) -> bool {
        if let Some(next) = self.step_token(tokenizer, tok) {
            self.state = next;
            true
        } else {
            false
        }
    }

    /// Returns a 256-entry first-byte acceptance mask for fast vocabulary pruning.
    #[must_use]
    pub fn allowed_first_bytes(&self) -> [bool; 256] {
        let mut mask = [false; 256];
        match &self.state {
            ToolState::BeforeOpen { ws, lit_pos } => {
                if *lit_pos == 0 {
                    if *ws < MAX_LEADING_WS {
                        mask[usize::from(b'\n')] = true;
                        mask[usize::from(b' ')] = true;
                    }
                    if self.open_tok_id.is_none() {
                        mask[usize::from(LITERAL_TOOL_OPEN[0])] = true;
                    }
                } else if let Some(&b) = LITERAL_TOOL_OPEN.get(*lit_pos) {
                    mask[usize::from(b)] = true;
                }
            }
            ToolState::ExpectFnPrefix { allow_nl, pos } => {
                if *pos == 0 && *allow_nl {
                    mask[usize::from(b'\n')] = true;
                }
                if let Some(&b) = FN_OPEN_PREFIX.get(*pos) {
                    mask[usize::from(b)] = true;
                }
            }
            ToolState::FnName { buf } => {
                for t in &self.allowed_tools {
                    let tb = t.name.as_bytes();
                    if tb.starts_with(buf) {
                        if tb.len() == buf.len() {
                            mask[usize::from(b'>')] = true;
                        } else {
                            mask[usize::from(tb[buf.len()])] = true;
                        }
                    }
                }
            }
            ToolState::ExpectFnNl { .. } | ToolState::ExpectParamNl { .. } => {
                mask[usize::from(b'\n')] = true;
            }
            ToolState::BetweenParams { allow_nl, .. } => {
                if *allow_nl {
                    mask[usize::from(b'\n')] = true;
                }
                mask[usize::from(b'<')] = true;
            }
            ToolState::TagDispatch {
                tool_idx,
                seen_params,
            } => {
                if self.tool_can_add_param(*tool_idx, seen_params) {
                    mask[usize::from(b'p')] = true;
                }
                if self.tool_can_close(*tool_idx, seen_params) {
                    mask[usize::from(b'/')] = true;
                }
            }
            ToolState::ExpectParamPrefix { pos, .. } => {
                if let Some(&b) = PARAM_OPEN_PREFIX.get(*pos) {
                    mask[usize::from(b)] = true;
                }
            }
            ToolState::ParamName {
                tool_idx,
                seen_params,
                buf,
            } => {
                if let Some(allowed) = self.allowed_tools[*tool_idx].allowed_params.as_ref() {
                    for p in allowed {
                        if seen_params.iter().any(|s| s == p) {
                            continue;
                        }
                        let pb = p.as_bytes();
                        if pb.starts_with(buf) {
                            if pb.len() == buf.len() {
                                mask[usize::from(b'>')] = true;
                            } else {
                                mask[usize::from(pb[buf.len()])] = true;
                            }
                        }
                    }
                } else {
                    if !buf.is_empty() {
                        mask[usize::from(b'>')] = true;
                    }
                    if buf.len() < MAX_OPEN_PARAM_NAME_LEN {
                        for b in 0x20u8..=0x7Eu8 {
                            if is_open_param_name_byte(b) {
                                mask[usize::from(b)] = true;
                            }
                        }
                    }
                    for req in &self.allowed_tools[*tool_idx].required_params {
                        if seen_params.iter().any(|s| s == req) {
                            continue;
                        }
                        let rb = req.as_bytes();
                        if rb.starts_with(buf) {
                            if rb.len() == buf.len() {
                                mask[usize::from(b'>')] = true;
                            } else {
                                mask[usize::from(rb[buf.len()])] = true;
                            }
                        }
                    }
                }
            }
            ToolState::ParamValue { utf8, .. } => {
                if matches!(utf8, Utf8State::Ready) {
                    for b in *b"\t\n\r" {
                        mask[usize::from(b)] = true;
                    }
                    for b in 0x20u8..=0x7Eu8 {
                        mask[usize::from(b)] = true;
                    }
                    for b in 0xC2u8..=0xF4u8 {
                        mask[usize::from(b)] = true;
                    }
                } else {
                    mark_utf8_cont_bytes(*utf8, &mut mask);
                }
            }
            ToolState::ExpectFnClose { pos } => {
                if let Some(&b) = FN_CLOSE_TAG.get(*pos) {
                    mask[usize::from(b)] = true;
                }
            }
            ToolState::BeforeClose { allow_nl, lit_pos } => {
                if *lit_pos == 0 {
                    if *allow_nl {
                        mask[usize::from(b'\n')] = true;
                    }
                    if self.close_tok_id.is_none() {
                        mask[usize::from(LITERAL_TOOL_CLOSE[0])] = true;
                    }
                } else if let Some(&b) = LITERAL_TOOL_CLOSE.get(*lit_pos) {
                    mask[usize::from(b)] = true;
                }
            }
            ToolState::AfterClose { ws, lit_pos } => {
                if self.allow_multiple {
                    if *lit_pos == 0 {
                        if *ws < MAX_LEADING_WS {
                            mask[usize::from(b'\n')] = true;
                            mask[usize::from(b' ')] = true;
                        }
                        if self.open_tok_id.is_none() {
                            mask[usize::from(LITERAL_TOOL_OPEN[0])] = true;
                        }
                    } else if let Some(&b) = LITERAL_TOOL_OPEN.get(*lit_pos) {
                        mask[usize::from(b)] = true;
                    }
                }
            }
        }
        mask
    }

    fn step_token(&self, tokenizer: &Qwen4Tokenizer, tok: TokenId) -> Option<ToolState> {
        if (tok.0 as usize) >= tokenizer.vocab_size() {
            return None;
        }
        if tokenizer.is_eos(tok) {
            return self.is_complete().then(|| self.state.clone());
        }
        if self.open_tok_id == Some(tok) {
            return match self.state {
                ToolState::BeforeOpen { lit_pos: 0, .. } => Some(ToolState::ExpectFnPrefix {
                    allow_nl: true,
                    pos: 0,
                }),
                ToolState::AfterClose { lit_pos: 0, .. } if self.allow_multiple => {
                    Some(ToolState::ExpectFnPrefix {
                        allow_nl: true,
                        pos: 0,
                    })
                }
                _ => None,
            };
        }
        if self.close_tok_id == Some(tok) {
            return match self.state {
                ToolState::BeforeClose { lit_pos: 0, .. } => {
                    Some(ToolState::AfterClose { ws: 0, lit_pos: 0 })
                }
                _ => None,
            };
        }
        // Reject all other special/reserved control tokens (`<|im_start|>`, `<think>`, etc.).
        if tokenizer.is_special(tok) {
            return None;
        }
        let bytes = tokenizer.token_bytes(tok);
        if bytes.is_empty() {
            return None;
        }
        let mut cur = self.state.clone();
        for &b in bytes {
            cur = self.step_byte(cur, b)?;
        }
        Some(cur)
    }

    #[allow(clippy::too_many_lines)]
    fn step_byte(&self, state: ToolState, b: u8) -> Option<ToolState> {
        match state {
            ToolState::BeforeOpen { ws, lit_pos } => {
                if lit_pos == 0 && (b == b'\n' || b == b' ') && ws < MAX_LEADING_WS {
                    return Some(ToolState::BeforeOpen {
                        ws: ws + 1,
                        lit_pos: 0,
                    });
                }
                if self.open_tok_id.is_none() && LITERAL_TOOL_OPEN.get(lit_pos) == Some(&b) {
                    if lit_pos + 1 == LITERAL_TOOL_OPEN.len() {
                        return Some(ToolState::ExpectFnPrefix {
                            allow_nl: true,
                            pos: 0,
                        });
                    }
                    return Some(ToolState::BeforeOpen {
                        ws,
                        lit_pos: lit_pos + 1,
                    });
                }
                None
            }
            ToolState::ExpectFnPrefix { allow_nl, pos } => {
                if pos == 0 && allow_nl && b == b'\n' {
                    return Some(ToolState::ExpectFnPrefix {
                        allow_nl: false,
                        pos: 0,
                    });
                }
                if FN_OPEN_PREFIX.get(pos) == Some(&b) {
                    if pos + 1 == FN_OPEN_PREFIX.len() {
                        return Some(ToolState::FnName { buf: Vec::new() });
                    }
                    return Some(ToolState::ExpectFnPrefix {
                        allow_nl: false,
                        pos: pos + 1,
                    });
                }
                None
            }
            ToolState::FnName { mut buf } => {
                if b == b'>' {
                    let idx = self
                        .allowed_tools
                        .iter()
                        .position(|t| t.name.as_bytes() == buf.as_slice())?;
                    return Some(ToolState::ExpectFnNl { tool_idx: idx });
                }
                buf.push(b);
                if self
                    .allowed_tools
                    .iter()
                    .any(|t| t.name.as_bytes().starts_with(&buf))
                {
                    Some(ToolState::FnName { buf })
                } else {
                    None
                }
            }
            ToolState::ExpectFnNl { tool_idx } => (b == b'\n').then(|| ToolState::BetweenParams {
                tool_idx,
                seen_params: Vec::new(),
                allow_nl: false,
            }),
            ToolState::BetweenParams {
                tool_idx,
                seen_params,
                allow_nl,
            } => {
                if allow_nl && b == b'\n' {
                    return Some(ToolState::BetweenParams {
                        tool_idx,
                        seen_params,
                        allow_nl: false,
                    });
                }
                if b == b'<' {
                    return Some(ToolState::TagDispatch {
                        tool_idx,
                        seen_params,
                    });
                }
                None
            }
            ToolState::TagDispatch {
                tool_idx,
                seen_params,
            } => {
                if b == b'p' && self.tool_can_add_param(tool_idx, &seen_params) {
                    Some(ToolState::ExpectParamPrefix {
                        tool_idx,
                        seen_params,
                        pos: 2,
                    })
                } else if b == b'/' && self.tool_can_close(tool_idx, &seen_params) {
                    Some(ToolState::ExpectFnClose { pos: 2 })
                } else {
                    None
                }
            }
            ToolState::ExpectParamPrefix {
                tool_idx,
                seen_params,
                pos,
            } => {
                if PARAM_OPEN_PREFIX.get(pos) == Some(&b) {
                    if pos + 1 == PARAM_OPEN_PREFIX.len() {
                        Some(ToolState::ParamName {
                            tool_idx,
                            seen_params,
                            buf: Vec::new(),
                        })
                    } else {
                        Some(ToolState::ExpectParamPrefix {
                            tool_idx,
                            seen_params,
                            pos: pos + 1,
                        })
                    }
                } else {
                    None
                }
            }
            ToolState::ParamName {
                tool_idx,
                mut seen_params,
                mut buf,
            } => {
                if b == b'>' {
                    let key = std::str::from_utf8(&buf).ok()?;
                    if key.is_empty() || seen_params.iter().any(|s| s == key) {
                        return None;
                    }
                    if let Some(allowed) = self.allowed_tools[tool_idx].allowed_params.as_ref()
                        && !allowed.iter().any(|a| a == key)
                    {
                        return None;
                    }
                    seen_params.push(key.to_owned());
                    return Some(ToolState::ExpectParamNl {
                        tool_idx,
                        seen_params,
                    });
                }
                buf.push(b);
                if let Some(allowed) = self.allowed_tools[tool_idx].allowed_params.as_ref() {
                    let ok = allowed.iter().any(|p| {
                        !seen_params.iter().any(|s| s == p) && p.as_bytes().starts_with(&buf)
                    });
                    ok.then_some(ToolState::ParamName {
                        tool_idx,
                        seen_params,
                        buf,
                    })
                } else {
                    let matches_req =
                        self.allowed_tools[tool_idx]
                            .required_params
                            .iter()
                            .any(|r| {
                                !seen_params.iter().any(|s| s == r)
                                    && r.as_bytes().starts_with(&buf)
                            });
                    let open_ok = buf.len() <= MAX_OPEN_PARAM_NAME_LEN
                        && buf.iter().all(|&c| is_open_param_name_byte(c));
                    if open_ok || matches_req {
                        Some(ToolState::ParamName {
                            tool_idx,
                            seen_params,
                            buf,
                        })
                    } else {
                        None
                    }
                }
            }
            ToolState::ExpectParamNl {
                tool_idx,
                seen_params,
            } => (b == b'\n').then_some(ToolState::ParamValue {
                tool_idx,
                seen_params,
                utf8: Utf8State::Ready,
                close_match: 0,
                fn_close_guard: 0,
            }),
            ToolState::ParamValue {
                tool_idx,
                seen_params,
                utf8,
                close_match,
                fn_close_guard,
            } => {
                // Reject raw ASCII control chars other than \t, \n, \r, plus DEL (0x7F).
                if matches!(utf8, Utf8State::Ready) && ((b < 0x20 && !is_ws(b)) || b == 0x7F) {
                    return None;
                }
                let next_u8 = step_utf8_byte(utf8, b)?;
                let next_close = advance_tag_match(PARAM_CLOSE_TAG, usize::from(close_match), b);
                if next_close == PARAM_CLOSE_TAG.len() {
                    return Some(ToolState::BetweenParams {
                        tool_idx,
                        seen_params,
                        allow_nl: true,
                    });
                }
                let next_fn_close = advance_tag_match(FN_CLOSE_TAG, usize::from(fn_close_guard), b);
                if next_fn_close == FN_CLOSE_TAG.len() {
                    return None;
                }
                Some(ToolState::ParamValue {
                    tool_idx,
                    seen_params,
                    utf8: next_u8,
                    close_match: u8::try_from(next_close).unwrap_or(0),
                    fn_close_guard: u8::try_from(next_fn_close).unwrap_or(0),
                })
            }
            ToolState::ExpectFnClose { pos } => {
                if FN_CLOSE_TAG.get(pos) == Some(&b) {
                    if pos + 1 == FN_CLOSE_TAG.len() {
                        Some(ToolState::BeforeClose {
                            allow_nl: true,
                            lit_pos: 0,
                        })
                    } else {
                        Some(ToolState::ExpectFnClose { pos: pos + 1 })
                    }
                } else {
                    None
                }
            }
            ToolState::BeforeClose { allow_nl, lit_pos } => {
                if lit_pos == 0 && allow_nl && b == b'\n' {
                    return Some(ToolState::BeforeClose {
                        allow_nl: false,
                        lit_pos: 0,
                    });
                }
                if self.close_tok_id.is_none() && LITERAL_TOOL_CLOSE.get(lit_pos) == Some(&b) {
                    if lit_pos + 1 == LITERAL_TOOL_CLOSE.len() {
                        return Some(ToolState::AfterClose { ws: 0, lit_pos: 0 });
                    }
                    return Some(ToolState::BeforeClose {
                        allow_nl: false,
                        lit_pos: lit_pos + 1,
                    });
                }
                None
            }
            ToolState::AfterClose { ws, lit_pos } => {
                if !self.allow_multiple {
                    return None;
                }
                if lit_pos == 0 && (b == b'\n' || b == b' ') && ws < MAX_LEADING_WS {
                    return Some(ToolState::AfterClose {
                        ws: ws + 1,
                        lit_pos: 0,
                    });
                }
                if self.open_tok_id.is_none() && LITERAL_TOOL_OPEN.get(lit_pos) == Some(&b) {
                    if lit_pos + 1 == LITERAL_TOOL_OPEN.len() {
                        return Some(ToolState::ExpectFnPrefix {
                            allow_nl: true,
                            pos: 0,
                        });
                    }
                    return Some(ToolState::AfterClose {
                        ws,
                        lit_pos: lit_pos + 1,
                    });
                }
                None
            }
        }
    }

    fn tool_can_close(&self, tool_idx: usize, seen_params: &[String]) -> bool {
        self.allowed_tools[tool_idx]
            .required_params
            .iter()
            .all(|req| seen_params.iter().any(|s| s == req))
    }

    fn tool_can_add_param(&self, tool_idx: usize, seen_params: &[String]) -> bool {
        match self.allowed_tools[tool_idx].allowed_params.as_ref() {
            None => true,
            Some(allowed) => allowed.iter().any(|p| !seen_params.iter().any(|s| s == p)),
        }
    }
}

#[inline]
const fn is_open_param_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'$')
}

fn contains_forbidden_tag_char(s: &str) -> bool {
    s.bytes()
        .any(|b| matches!(b, b'>' | b'<' | b'\n' | b'\r' | 0x00..=0x1F | 0x7F))
}

/// Exact single-start tag prefix matcher (tags start with unique `<`).
#[inline]
fn advance_tag_match(tag: &[u8], matched: usize, b: u8) -> usize {
    if tag.get(matched) == Some(&b) {
        matched + 1
    } else {
        usize::from(b == tag[0])
    }
}
