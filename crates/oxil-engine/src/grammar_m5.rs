//! Think-aware constrained decoder for Mistral 5 (`NemoChonk` / Tekken v15).
//!
//! Enforces RFC-8259 JSON / JSON Schema (`response_format` / `output_config.format`) and
//! forced Mistral v15 `[TOOL_CALLS]name[ARGS]{json}` invocations (`tool_choice: "any" |
//! "required" | {"type":"tool","name":"..."}`) while allowing optional leading
//! `[THINK]...[/THINK]` reasoning blocks.

use oxil_backend::TokenId;
use oxil_models::{Mistral5SampleParams, SplitMix64, TekkenTokenizer};
use serde_json::{Map, Value, json};

use crate::grammar_schema::JsonSchemaAutomaton;
use crate::grammar_types::{StructuredOutputConstraint, ToolConstraintSpec};
use crate::types::EngineError;

const MAX_WS_BEFORE_TOOL_CALLS: u8 = 4;
/// Force-close an open `[THINK]` block when fewer than this many decode tokens remain so
/// the constrained JSON / `[TOOL_CALLS]` payload still has room to complete before `max_tokens`.
const FORCE_CLOSE_THINK_MARGIN: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum M5Phase {
    /// Before first emitted token: accepts `[THINK]` OR immediate constrained grammar start.
    Start,
    /// Inside `[THINK]...[/THINK]`: arbitrary non-control tokens allowed until `[/THINK]`.
    InThink,
    /// Post-`[/THINK]` (or skipped thinking): strict byte/control grammar enforced.
    Active,
}

#[derive(Debug, Clone)]
enum M5ToolState {
    ExpectToolCalls { ws_left: u8 },
    ToolName { buf: Vec<u8> },
    ToolArgs { json: JsonSchemaAutomaton },
}

#[derive(Debug, Clone)]
struct M5ToolAutomaton {
    allowed_tools: Vec<ToolConstraintSpec>,
    allow_multiple: bool,
    tool_calls_id: TokenId,
    args_id: TokenId,
    state: M5ToolState,
}

impl M5ToolAutomaton {
    fn new(
        allowed_tools: Vec<ToolConstraintSpec>,
        allow_multiple: bool,
        tool_calls_id: TokenId,
        args_id: TokenId,
    ) -> Result<Self, EngineError> {
        if allowed_tools.is_empty() {
            return Err(EngineError::InvalidRequest(
                "forced tool_choice requires at least one tool".into(),
            ));
        }
        Ok(Self {
            allowed_tools,
            allow_multiple,
            tool_calls_id,
            args_id,
            state: M5ToolState::ExpectToolCalls {
                ws_left: MAX_WS_BEFORE_TOOL_CALLS,
            },
        })
    }

    fn is_complete(&self) -> bool {
        matches!(&self.state, M5ToolState::ToolArgs { json } if json.is_complete())
    }

    fn allowed_first_bytes(&self) -> [bool; 256] {
        let mut mask = [false; 256];
        match &self.state {
            M5ToolState::ExpectToolCalls { ws_left } => {
                if *ws_left > 0 {
                    for &b in b" \t\r\n" {
                        mask[usize::from(b)] = true;
                    }
                }
            }
            M5ToolState::ToolName { buf } => {
                for spec in &self.allowed_tools {
                    let nb = spec.name.as_bytes();
                    if nb.len() > buf.len() && nb.starts_with(buf) {
                        mask[usize::from(nb[buf.len()])] = true;
                    }
                }
            }
            M5ToolState::ToolArgs { json } => return json.allowed_first_bytes(),
        }
        mask
    }

    fn accepts_token(&self, tok: &TekkenTokenizer, id: TokenId, eos_id: TokenId) -> bool {
        if id == eos_id {
            return self.is_complete();
        }
        if id == self.tool_calls_id {
            return match &self.state {
                M5ToolState::ExpectToolCalls { .. } => true,
                M5ToolState::ToolArgs { json } => self.allow_multiple && json.is_complete(),
                M5ToolState::ToolName { .. } => false,
            };
        }
        if id == self.args_id {
            return match &self.state {
                M5ToolState::ToolName { buf } => self
                    .allowed_tools
                    .iter()
                    .any(|s| s.name.as_bytes() == buf.as_slice()),
                _ => false,
            };
        }
        if tok.is_control_token(id) {
            return false;
        }
        let bytes = tok.token_bytes(id);
        if bytes.is_empty() {
            return false;
        }
        match &self.state {
            M5ToolState::ExpectToolCalls { ws_left } => {
                bytes.len() <= usize::from(*ws_left)
                    && bytes
                        .iter()
                        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            }
            M5ToolState::ToolName { buf } => self.allowed_tools.iter().any(|s| {
                let nb = s.name.as_bytes();
                nb.len() >= buf.len() + bytes.len()
                    && nb.starts_with(buf)
                    && nb[buf.len()..].starts_with(bytes)
            }),
            M5ToolState::ToolArgs { json } => json.accepts_bytes(bytes),
        }
    }

    fn advance(&mut self, tok: &TekkenTokenizer, id: TokenId) {
        if id == self.tool_calls_id {
            self.state = M5ToolState::ToolName { buf: Vec::new() };
            return;
        }
        if id == self.args_id {
            if let M5ToolState::ToolName { ref buf } = self.state
                && let Some(spec) = self
                    .allowed_tools
                    .iter()
                    .find(|s| s.name.as_bytes() == buf.as_slice())
            {
                self.state = M5ToolState::ToolArgs {
                    json: build_tool_args_automaton(spec),
                };
            }
            return;
        }
        let bytes = tok.token_bytes(id);
        match &mut self.state {
            M5ToolState::ExpectToolCalls { ws_left } => {
                let used = u8::try_from(bytes.len()).unwrap_or(*ws_left);
                *ws_left = ws_left.saturating_sub(used);
            }
            M5ToolState::ToolName { buf } => buf.extend_from_slice(bytes),
            M5ToolState::ToolArgs { json } => {
                let _ = json.advance_bytes(bytes);
            }
        }
    }
}

fn build_tool_args_automaton(spec: &ToolConstraintSpec) -> JsonSchemaAutomaton {
    let mut obj = Map::new();
    obj.insert("type".to_owned(), json!("object"));
    if !spec.required_params.is_empty() {
        obj.insert("required".to_owned(), json!(spec.required_params));
    }
    if let Some(ref allowed) = spec.allowed_params {
        let mut props = Map::new();
        for key in allowed {
            props.insert(key.clone(), json!({}));
        }
        obj.insert("properties".to_owned(), Value::Object(props));
        obj.insert("additionalProperties".to_owned(), json!(false));
    }
    JsonSchemaAutomaton::from_schema(&Value::Object(obj))
        .unwrap_or_else(|_| JsonSchemaAutomaton::json_object())
}

#[derive(Debug, Clone)]
enum M5Grammar {
    Json(JsonSchemaAutomaton),
    Tool(M5ToolAutomaton),
}

/// Stateful think-aware constrained decoder for Mistral 5 Tekken v15 checkpoints.
#[derive(Debug, Clone)]
pub struct Mistral5ConstrainedDecoder {
    phase: M5Phase,
    think_tail: String,
    grammar: M5Grammar,
    eos_id: TokenId,
    think_open_id: TokenId,
    think_close_id: TokenId,
}

impl Mistral5ConstrainedDecoder {
    /// Compiles and validates a [`StructuredOutputConstraint`] for a Mistral 5 tokenizer.
    pub fn new(
        tok: &TekkenTokenizer,
        constraint: &StructuredOutputConstraint,
    ) -> Result<Self, EngineError> {
        let eos_id = tok.eos_id();
        let think_open_id = tok.special_id("[THINK]").unwrap_or(TokenId(34));
        let think_close_id = tok.special_id("[/THINK]").unwrap_or(TokenId(35));
        let tool_calls_id = tok.special_id("[TOOL_CALLS]").unwrap_or(TokenId(9));
        let args_id = tok.special_id("[ARGS]").unwrap_or(TokenId(32));

        let grammar = match constraint {
            StructuredOutputConstraint::JsonObject => {
                M5Grammar::Json(JsonSchemaAutomaton::json_object())
            }
            StructuredOutputConstraint::JsonSchema(schema) => M5Grammar::Json(
                JsonSchemaAutomaton::from_schema(schema).map_err(EngineError::InvalidRequest)?,
            ),
            StructuredOutputConstraint::ToolCall {
                allowed_tools,
                allow_multiple,
            } => M5Grammar::Tool(M5ToolAutomaton::new(
                allowed_tools.clone(),
                *allow_multiple,
                tool_calls_id,
                args_id,
            )?),
        };
        Ok(Self {
            phase: M5Phase::Start,
            think_tail: String::new(),
            grammar,
            eos_id,
            think_open_id,
            think_close_id,
        })
    }

    fn grammar_allowed_first_bytes(&self) -> [bool; 256] {
        match &self.grammar {
            M5Grammar::Json(j) => j.allowed_first_bytes(),
            M5Grammar::Tool(t) => t.allowed_first_bytes(),
        }
    }

    fn grammar_accepts(&self, tok: &TekkenTokenizer, id: TokenId) -> bool {
        match &self.grammar {
            M5Grammar::Json(j) => {
                if id == self.eos_id {
                    return j.is_complete();
                }
                if tok.is_control_token(id) {
                    return false;
                }
                let bytes = tok.token_bytes(id);
                !bytes.is_empty() && j.accepts_bytes(bytes)
            }
            M5Grammar::Tool(t) => t.accepts_token(tok, id, self.eos_id),
        }
    }

    fn accepts_in_phase(
        &self,
        tok: &TekkenTokenizer,
        id: TokenId,
        first_mask: &[bool; 256],
        force_close_think: bool,
    ) -> bool {
        match self.phase {
            M5Phase::InThink => {
                if force_close_think {
                    return id == self.think_close_id;
                }
                if id == self.think_close_id {
                    return true;
                }
                if tok.is_control_token(id) {
                    return false;
                }
                // Reject ordinary BPE tokens that would spell literal `"[/THINK]"` inside
                // `InThink` and trick downstream string parsers into exiting thinking early.
                let bytes = tok.token_bytes(id);
                if bytes.contains(&b']') || bytes.contains(&b'[') {
                    let s = String::from_utf8_lossy(bytes);
                    let mut combined = String::with_capacity(self.think_tail.len() + s.len());
                    combined.push_str(&self.think_tail);
                    combined.push_str(&s);
                    if combined.contains("[/THINK]") {
                        return false;
                    }
                }
                true
            }
            M5Phase::Start => {
                if id == self.think_open_id {
                    return !force_close_think;
                }
                if !tok.is_control_token(id) {
                    let bytes = tok.token_bytes(id);
                    if bytes.is_empty() || !first_mask[usize::from(bytes[0])] {
                        return false;
                    }
                }
                self.grammar_accepts(tok, id)
            }
            M5Phase::Active => {
                if !tok.is_control_token(id) {
                    let bytes = tok.token_bytes(id);
                    if bytes.is_empty() || !first_mask[usize::from(bytes[0])] {
                        return false;
                    }
                }
                self.grammar_accepts(tok, id)
            }
        }
    }

    fn advance(&mut self, tok: &TekkenTokenizer, id: TokenId) {
        if id == self.eos_id {
            return;
        }
        match self.phase {
            M5Phase::Start => {
                if id == self.think_open_id {
                    self.phase = M5Phase::InThink;
                } else {
                    self.phase = M5Phase::Active;
                    self.advance_grammar(tok, id);
                }
            }
            M5Phase::InThink => {
                if id == self.think_close_id {
                    self.phase = M5Phase::Active;
                    self.think_tail.clear();
                } else {
                    let piece = String::from_utf8_lossy(tok.token_bytes(id));
                    self.think_tail.push_str(&piece);
                    if self.think_tail.len() > 16 {
                        let mut cut = self.think_tail.len() - 16;
                        while cut < self.think_tail.len() && !self.think_tail.is_char_boundary(cut)
                        {
                            cut += 1;
                        }
                        self.think_tail.drain(..cut);
                    }
                }
            }
            M5Phase::Active => self.advance_grammar(tok, id),
        }
    }

    fn advance_grammar(&mut self, tok: &TekkenTokenizer, id: TokenId) {
        match &mut self.grammar {
            M5Grammar::Json(j) => {
                let _ = j.advance_bytes(tok.token_bytes(id));
            }
            M5Grammar::Tool(t) => t.advance(tok, id),
        }
    }

    /// Selects the exact next valid token (greedy or zero-bias masked `temp`/`top_k`/`min_p`/`top_p`)
    /// over the full Tekken vocabulary and advances the internal grammar state.
    pub fn select_next_token(
        &mut self,
        tok: &TekkenTokenizer,
        logits: &[f32],
        sample: Mistral5SampleParams,
        rng: &mut SplitMix64,
        remaining_tokens: usize,
    ) -> u32 {
        let low_budget = remaining_tokens <= FORCE_CLOSE_THINK_MARGIN;
        let force_close_think = self.phase == M5Phase::InThink && low_budget;
        if force_close_think {
            let id = self.think_close_id;
            self.advance(tok, id);
            return id.0;
        }
        let first_mask = if self.phase == M5Phase::InThink {
            [true; 256]
        } else {
            self.grammar_allowed_first_bytes()
        };

        // Pass 1: exact global maximum over all grammar-valid tokens (`O(ln V)` grammar checks!).
        let vocab_n = logits.len().min(tok.vocab_size());
        let mut max_l = f32::NEG_INFINITY;
        let mut max_id: Option<TokenId> = None;
        for (i, &v) in logits[..vocab_n].iter().enumerate() {
            if v > max_l && v.is_finite() {
                let id = TokenId(u32::try_from(i).unwrap_or(0));
                if self.accepts_in_phase(tok, id, &first_mask, low_budget) {
                    max_l = v;
                    max_id = Some(id);
                }
            }
        }
        let Some(best_id) = max_id else {
            return self.eos_id.0;
        };
        if !(sample.temperature > 0.0 && sample.temperature.is_finite()) {
            self.advance(tok, best_id);
            return best_id.0;
        }

        // Pass 2: exact masked sampling over valid tokens within cutoff of `max_l`.
        let temp = sample.temperature.max(1e-6);
        let inv_t = 1.0 / temp;
        let min_p = if sample.min_p.is_finite() && sample.min_p > 0.0 {
            sample.min_p.min(1.0)
        } else {
            0.0
        };
        let top_p = if sample.top_p.is_finite() {
            sample.top_p.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let log_cut = if min_p > 0.0 { min_p.ln() } else { -24.0 };
        let v_scan_cut = if top_p < 1.0 {
            max_l - 24.0 * temp
        } else {
            max_l + log_cut * temp
        };

        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(64);
        let mut sum_exp = 0.0f32;
        for (i, &v) in logits[..vocab_n].iter().enumerate() {
            if v >= v_scan_cut && v.is_finite() {
                let id = TokenId(u32::try_from(i).unwrap_or(0));
                if !self.accepts_in_phase(tok, id, &first_mask, low_budget) {
                    continue;
                }
                let s = (v - max_l) * inv_t;
                let e = s.exp();
                sum_exp += e;
                if s >= log_cut && (min_p <= 0.0 || top_p < 1.0 || e >= min_p) {
                    cands.push((id.0, e));
                }
            }
        }
        if cands.is_empty() {
            self.advance(tok, best_id);
            return best_id.0;
        }

        cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if sample.top_k > 0 && cands.len() > sample.top_k {
            cands.truncate(sample.top_k);
        }
        if top_p < 1.0 {
            let inv_sum = 1.0 / sum_exp.max(1e-30);
            for (_, p) in &mut cands {
                *p *= inv_sum;
            }
            if min_p > 0.0 {
                let cut = cands[0].1 * min_p;
                cands.retain(|&(_, p)| p >= cut);
                if cands.is_empty() {
                    self.advance(tok, best_id);
                    return best_id.0;
                }
            }
            let mut acc = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &cands {
                acc += p;
                keep += 1;
                if acc >= top_p {
                    break;
                }
            }
            cands.truncate(keep.max(1));
        }
        let renorm: f32 = cands.iter().map(|&(_, p)| p).sum();
        let inv_r = 1.0 / renorm.max(1e-30);
        let u = rng.next_f32();
        let mut acc = 0.0f32;
        let mut chosen = best_id.0;
        for &(id, p) in &cands {
            acc += p * inv_r;
            if u <= acc {
                chosen = id;
                break;
            }
        }
        self.advance(tok, TokenId(chosen));
        chosen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b64_one_byte(b: u8) -> String {
        const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let c0 = TBL[usize::from(b >> 2)] as char;
        let c1 = TBL[usize::from((b & 0x03) << 4)] as char;
        format!("{c0}{c1}==")
    }

    fn mini_tekken() -> Result<TekkenTokenizer, Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!(
            "oxil_m5_grammar_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir)?;
        let specials: Vec<Value> = (0u32..40u32)
            .map(|rank| {
                let s = match rank {
                    1 => "<s>",
                    2 => "</s>",
                    9 => "[TOOL_CALLS]",
                    32 => "[ARGS]",
                    34 => "[THINK]",
                    35 => "[/THINK]",
                    _ => "<ctrl>",
                };
                json!({"rank": rank, "token_str": s, "is_control": true})
            })
            .collect();
        // Single-byte tokens for ASCII 0..128 so every JSON / tool-name byte is directly encodable.
        let vocab: Vec<Value> = (0u8..128u8)
            .map(|b| json!({"rank": u32::from(b), "token_bytes": b64_one_byte(b)}))
            .collect();
        let tekken_json = json!({
            "config": {
                "pattern": ".*",
                "default_vocab_size": 168,
                "default_num_special_tokens": 40
            },
            "special_tokens": specials,
            "vocab": vocab
        });
        let path = dir.join("tekken.json");
        std::fs::write(&path, tekken_json.to_string())?;
        let tok = TekkenTokenizer::load(&dir)?;
        let _ = std::fs::remove_dir_all(&dir);
        Ok(tok)
    }

    fn tok_for_byte(b: u8) -> usize {
        40 + usize::from(b)
    }

    #[test]
    fn enforces_think_then_json_schema_and_blocks_invalid_tokens()
    -> Result<(), Box<dyn std::error::Error>> {
        let tok = mini_tekken()?;
        let schema = json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        });
        let mut dec =
            Mistral5ConstrainedDecoder::new(&tok, &StructuredOutputConstraint::JsonSchema(schema))?;
        let greedy = Mistral5SampleParams::default();
        let mut rng = SplitMix64::new(1);

        // Emit `[THINK]a[/THINK]{"ok":true}</s>` while trying to inject forbidden EOS/garbage.
        let plan: &[usize] = &[
            34,
            tok_for_byte(b'a'),
            35,
            tok_for_byte(b'{'),
            tok_for_byte(b'"'),
            tok_for_byte(b'o'),
            tok_for_byte(b'k'),
            tok_for_byte(b'"'),
            tok_for_byte(b':'),
            tok_for_byte(b't'),
            tok_for_byte(b'r'),
            tok_for_byte(b'u'),
            tok_for_byte(b'e'),
            tok_for_byte(b'}'),
            2,
        ];
        let mut out = Vec::new();
        for &target in plan {
            let mut logits = vec![-10.0f32; tok.vocab_size()];
            // Always try to tempt the model with EOS=2 (must be blocked until JSON is complete!)
            // and invalid character 'Z' (must be blocked during JSON!).
            if target != 2 {
                logits[2] = 99.0;
                logits[tok_for_byte(b'Z')] = if target == tok_for_byte(b'a') || target == 35 {
                    -5.0
                } else {
                    88.0
                };
            }
            logits[target] = 10.0;
            let picked = dec.select_next_token(&tok, &logits, greedy, &mut rng, 100);
            assert_eq!(picked as usize, target);
            out.push(TokenId(picked));
        }
        assert_eq!(tok.decode(&out, true), r#"a{"ok":true}"#);
        Ok(())
    }

    #[test]
    fn enforces_forced_tool_choice_syntax_and_required_args()
    -> Result<(), Box<dyn std::error::Error>> {
        let tok = mini_tekken()?;
        let constraint = StructuredOutputConstraint::ToolCall {
            allowed_tools: vec![ToolConstraintSpec {
                name: "read".to_owned(),
                required_params: vec!["p".to_owned()],
                allowed_params: Some(vec!["p".to_owned()]),
            }],
            allow_multiple: false,
        };
        let mut dec = Mistral5ConstrainedDecoder::new(&tok, &constraint)?;
        let greedy = Mistral5SampleParams::default();
        let mut rng = SplitMix64::new(7);

        let plan: &[usize] = &[
            9, // [TOOL_CALLS]
            tok_for_byte(b'r'),
            tok_for_byte(b'e'),
            tok_for_byte(b'a'),
            tok_for_byte(b'd'),
            32, // [ARGS]
            tok_for_byte(b'{'),
            tok_for_byte(b'"'),
            tok_for_byte(b'p'),
            tok_for_byte(b'"'),
            tok_for_byte(b':'),
            tok_for_byte(b'1'),
            tok_for_byte(b'}'),
            2, // </s>
        ];
        let mut out = Vec::new();
        for &target in plan {
            let mut logits = vec![-10.0f32; tok.vocab_size()];
            if target != 2 {
                logits[2] = 100.0; // EOS must be blocked until complete tool call!
            }
            // Wrong tool name / undeclared key must be blocked.
            logits[tok_for_byte(b'x')] = 95.0;
            logits[target] = 10.0;
            let picked = dec.select_next_token(&tok, &logits, greedy, &mut rng, 100);
            assert_eq!(picked as usize, target);
            out.push(TokenId(picked));
        }
        assert_eq!(
            tok.decode(&out, false),
            r#"[TOOL_CALLS]read[ARGS]{"p":1}</s>"#
        );
        Ok(())
    }

    #[test]
    fn low_budget_skips_think_and_literal_bpe_close_tag_is_blocked()
    -> Result<(), Box<dyn std::error::Error>> {
        let tok = mini_tekken()?;
        let mut dec =
            Mistral5ConstrainedDecoder::new(&tok, &StructuredOutputConstraint::JsonObject)?;
        let greedy = Mistral5SampleParams::default();
        let mut rng = SplitMix64::new(3);

        // With remaining_tokens <= 24, Start MUST NOT open [THINK] (34) even with huge logit!
        let mut logits = vec![-10.0f32; tok.vocab_size()];
        logits[34] = 99.0;
        logits[tok_for_byte(b'{')] = 5.0;
        let first = dec.select_next_token(&tok, &logits, greedy, &mut rng, 16);
        assert_eq!(first as usize, tok_for_byte(b'{'));

        // Inside InThink, spelling literal `[/THINK]` with ordinary BPE bytes must be blocked!
        let mut dec2 =
            Mistral5ConstrainedDecoder::new(&tok, &StructuredOutputConstraint::JsonObject)?;
        let mut lg = vec![-10.0f32; tok.vocab_size()];
        lg[34] = 50.0;
        assert_eq!(dec2.select_next_token(&tok, &lg, greedy, &mut rng, 100), 34);
        for &b in b"[/THINK" {
            let mut l = vec![-10.0f32; tok.vocab_size()];
            l[tok_for_byte(b)] = 50.0;
            assert_eq!(
                dec2.select_next_token(&tok, &l, greedy, &mut rng, 100) as usize,
                tok_for_byte(b)
            );
        }
        // Now ordinary byte `]` would complete literal `[/THINK]` -> MUST be rejected in favor of control `[/THINK]` (35)!
        let mut l_close = vec![-10.0f32; tok.vocab_size()];
        l_close[tok_for_byte(b']')] = 100.0;
        l_close[35] = 10.0;
        assert_eq!(
            dec2.select_next_token(&tok, &l_close, greedy, &mut rng, 100),
            35
        );
        Ok(())
    }
}
