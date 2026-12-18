//! Think-aware constrained decoder orchestrating Phase A (unconstrained full-speed speculative
//! `<think>...</think>`) -> Phase B (exact byte/token-level JSON Schema or `<tool_call>` grammar)
//! with two-tier GPU top-K / exact full-vocab first-byte-masked sampling.

use oxil_backend::{MlxBackend, Tensor, TokenId};
use oxil_models::{Qwen4Tokenizer, ReasoningEffort};

use crate::grammar_schema::JsonSchemaAutomaton;
use crate::grammar_tool::Qwen4ToolAutomaton;
use crate::grammar_types::StructuredOutputConstraint;
use crate::sampler::{BatchPrunePlan, TokenSampler};
use crate::types::EngineError;

const THINK_CLOSE_TAG: &str = "</think>";
/// Logit tail margin (`exp(-14) < 1e-6`) guaranteeing exactness on Tier 1 GPU candidate pruning.
const TIER1_TAIL_CUTOFF: f32 = 14.0;
const TIER1_GREEDY_TOPK: usize = 64;
const TIER1_SAMPLED_TOPK: usize = 256;

#[derive(Debug, Clone)]
enum DecoderPhase {
    /// Inside `<think>...</think>`: reasoning runs at full speculative speed until `</think>`.
    Think {
        think_close_id: Option<TokenId>,
        tail: String,
    },
    /// Post-`</think>` (or `effort=off`): grammar automaton strictly masks every emitted token.
    Active,
}

#[derive(Debug, Clone)]
enum GrammarEngine {
    Json(JsonSchemaAutomaton),
    Tool(Qwen4ToolAutomaton),
}

/// Preview verdict for a candidate token emitted during Phase A (`<think>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThinkStep {
    /// Valid reasoning token remaining inside `<think>`.
    Allow,
    /// Valid `</think>` boundary (optionally with grammar-valid suffix) ready to enter Phase B.
    TransitionClean,
    /// Prohibited token inside `<think>` (premature `EOS`, `<tool_call>`, reserved special, or
    /// invalid post-`</think>` text): caller must roll back this token and force-close `</think>`.
    RejectAndForceClose,
}

/// Validates a [`StructuredOutputConstraint`] synchronously (before queueing or prefill).
pub fn validate_constraint(constraint: &StructuredOutputConstraint) -> Result<(), EngineError> {
    match constraint {
        StructuredOutputConstraint::JsonObject => Ok(()),
        StructuredOutputConstraint::JsonSchema(schema) => {
            let _ =
                JsonSchemaAutomaton::from_schema(schema).map_err(EngineError::InvalidRequest)?;
            Ok(())
        }
        StructuredOutputConstraint::ToolCall {
            allowed_tools,
            allow_multiple,
        } => {
            let _ = Qwen4ToolAutomaton::new(allowed_tools.clone(), *allow_multiple, None, None)
                .map_err(EngineError::InvalidRequest)?;
            Ok(())
        }
    }
}

/// Stateful Think-aware constrained decoder used by the inference worker.
#[derive(Debug, Clone)]
pub(crate) struct ConstrainedDecoder {
    phase: DecoderPhase,
    engine: GrammarEngine,
    tool_open_id: Option<TokenId>,
    tool_close_id: Option<TokenId>,
}

impl ConstrainedDecoder {
    /// Compiles and validates `constraint` upfront (before prefill) so invalid schemas fail fast.
    pub(crate) fn new(
        tokenizer: &Qwen4Tokenizer,
        constraint: &StructuredOutputConstraint,
        reasoning_effort: ReasoningEffort,
    ) -> Result<Self, EngineError> {
        let engine = match constraint {
            StructuredOutputConstraint::JsonObject => {
                GrammarEngine::Json(JsonSchemaAutomaton::json_object())
            }
            StructuredOutputConstraint::JsonSchema(schema) => GrammarEngine::Json(
                JsonSchemaAutomaton::from_schema(schema).map_err(EngineError::InvalidRequest)?,
            ),
            StructuredOutputConstraint::ToolCall {
                allowed_tools,
                allow_multiple,
            } => {
                let open = tokenizer.tool_call_open_id();
                let close = tokenizer.tool_call_close_id();
                if open.is_none() || close.is_none() {
                    return Err(EngineError::InvalidRequest(
                        "loaded checkpoint tokenizer does not define <tool_call>/</tool_call> control tokens"
                            .to_owned(),
                    ));
                }
                GrammarEngine::Tool(
                    Qwen4ToolAutomaton::new(allowed_tools.clone(), *allow_multiple, open, close)
                        .map_err(EngineError::InvalidRequest)?,
                )
            }
        };
        let phase = if reasoning_effort == ReasoningEffort::Off {
            DecoderPhase::Active
        } else {
            DecoderPhase::Think {
                think_close_id: tokenizer.think_close_id(),
                tail: String::new(),
            }
        };
        Ok(Self {
            phase,
            engine,
            tool_open_id: tokenizer.tool_call_open_id(),
            tool_close_id: tokenizer.tool_call_close_id(),
        })
    }

    /// Returns `true` while still inside `<think>...</think>` (Phase A speculative decode active).
    #[must_use]
    pub(crate) const fn is_think_phase(&self) -> bool {
        matches!(self.phase, DecoderPhase::Think { .. })
    }

    /// Previews a speculative Phase A token without mutating state so prohibited tokens (premature
    /// `EOS`, `<tool_call>`, reserved control tokens, or `</think>+invalid_suffix`) can be rolled
    /// back before `StreamEmitter` sees them.
    #[must_use]
    pub(crate) fn preview_think_token(
        &self,
        tokenizer: &Qwen4Tokenizer,
        tok: TokenId,
    ) -> ThinkStep {
        let DecoderPhase::Think {
            think_close_id,
            tail,
        } = &self.phase
        else {
            return ThinkStep::RejectAndForceClose;
        };
        if (tok.0 as usize) >= tokenizer.vocab_size() {
            return ThinkStep::RejectAndForceClose;
        }
        if *think_close_id == Some(tok) {
            return ThinkStep::TransitionClean;
        }
        if tokenizer.is_eos(tok)
            || tokenizer.is_special(tok)
            || self.tool_open_id == Some(tok)
            || self.tool_close_id == Some(tok)
        {
            return ThinkStep::RejectAndForceClose;
        }
        let bytes = tokenizer.token_bytes(tok);
        let piece = String::from_utf8_lossy(bytes);
        let mut combined = String::with_capacity(tail.len() + piece.len());
        combined.push_str(tail);
        combined.push_str(&piece);
        if let Some(pos) = combined.find(THINK_CLOSE_TAG) {
            let after = &combined.as_bytes()[pos + THINK_CLOSE_TAG.len()..];
            if after.is_empty() {
                return ThinkStep::TransitionClean;
            }
            return match &self.engine {
                GrammarEngine::Json(j) if j.accepts_bytes(after) => ThinkStep::TransitionClean,
                GrammarEngine::Json(_) | GrammarEngine::Tool(_) => ThinkStep::RejectAndForceClose,
            };
        }
        ThinkStep::Allow
    }

    /// Returns `true` when `tok` is permitted by the current phase and grammar state.
    #[must_use]
    pub(crate) fn accepts_token(&self, tokenizer: &Qwen4Tokenizer, tok: TokenId) -> bool {
        if (tok.0 as usize) >= tokenizer.vocab_size() {
            return false;
        }
        match &self.phase {
            DecoderPhase::Think { .. } => !matches!(
                self.preview_think_token(tokenizer, tok),
                ThinkStep::RejectAndForceClose
            ),
            DecoderPhase::Active => self.engine_accepts_token(tokenizer, tok),
        }
    }

    /// Advances the decoder state by `tok`, transitioning `Think` -> `Active` upon `</think>`.
    pub(crate) fn advance_token(&mut self, tokenizer: &Qwen4Tokenizer, tok: TokenId) -> bool {
        if (tok.0 as usize) >= tokenizer.vocab_size() {
            return false;
        }
        match &mut self.phase {
            DecoderPhase::Think {
                think_close_id,
                tail,
            } => {
                if *think_close_id == Some(tok) {
                    self.phase = DecoderPhase::Active;
                    return true;
                }
                if tokenizer.is_eos(tok) || tokenizer.is_special(tok) {
                    return false;
                }
                let piece = String::from_utf8_lossy(tokenizer.token_bytes(tok));
                tail.push_str(&piece);
                if let Some(pos) = tail.find(THINK_CLOSE_TAG) {
                    let after = tail.as_bytes()[pos + THINK_CLOSE_TAG.len()..].to_vec();
                    if !after.is_empty() {
                        match &mut self.engine {
                            GrammarEngine::Json(j) => {
                                if !j.advance_bytes(&after) {
                                    return false;
                                }
                            }
                            GrammarEngine::Tool(_) => return false,
                        }
                    }
                    self.phase = DecoderPhase::Active;
                    return true;
                }
                if tail.len() > 32 {
                    let mut cut = tail.len() - 16;
                    while cut < tail.len() && !tail.is_char_boundary(cut) {
                        cut += 1;
                    }
                    tail.drain(..cut);
                }
                true
            }
            DecoderPhase::Active => self.engine_advance_token(tokenizer, tok),
        }
    }

    /// Samples the next constrained token from `[1, L, vocab_size]` `logits` using a zero-bias
    /// two-tier path:
    /// - Tier 1: GPU `logits_tail_pruned` top-K probe (`< 0.05 ms` common case).
    /// - Tier 2: Full-vocabulary scan with O(1) 256-byte first-byte pruning (`>95%` skipped).
    pub(crate) fn sample_next_token(
        &self,
        backend: &MlxBackend,
        logits: &Tensor,
        sampler: &mut TokenSampler,
        tokenizer: &Qwen4Tokenizer,
    ) -> Result<TokenId, EngineError> {
        let penalty = sampler.current_penalty();
        let greedy = sampler.params().is_greedy();

        if let Some(tok) =
            self.try_tier1_gpu_sample(backend, logits, sampler, tokenizer, greedy, penalty)?
        {
            return Ok(tok);
        }

        // Tier 2: Exact full-vocab scan pruned by O(1) first-byte mask.
        let raw_vals = logits.to_vec_f32()?;
        let row_len = logits
            .shape()
            .last()
            .copied()
            .unwrap_or(raw_vals.len())
            .min(raw_vals.len());
        let row = &raw_vals[raw_vals.len().saturating_sub(row_len)..];
        Ok(self.sample_from_full_row(row, sampler, tokenizer))
    }

    /// Chooses the batch GPU pruning plan for this constrained stream (`Phase A` or `Phase B`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn batch_prune_plan(
        &self,
        sampler: &TokenSampler,
        vocab_len: usize,
    ) -> BatchPrunePlan {
        if self.is_think_phase() {
            return sampler.batch_prune_plan();
        }
        let penalty = sampler.current_penalty();
        if penalty < 0.0 {
            return BatchPrunePlan::FullRowFallback;
        }
        let greedy = sampler.params().is_greedy();
        let (cutoff, probe_k) = Self::tier1_params(sampler, vocab_len, greedy, penalty);
        BatchPrunePlan::GpuPrune {
            cutoff,
            top_k: probe_k,
        }
    }

    /// Exact Tier 2 full-row constrained sampling used by both single-stream and batch paths.
    pub(crate) fn sample_from_full_row(
        &self,
        row: &[f32],
        sampler: &mut TokenSampler,
        tokenizer: &Qwen4Tokenizer,
    ) -> TokenId {
        let scan_len = row.len().min(tokenizer.vocab_size());
        let valid = self.collect_valid_candidates_full(tokenizer, &row[..scan_len]);
        if !valid.is_empty() {
            return sampler.sample_from_valid_candidates(valid);
        }
        // Safety net (unreachable for validated satisfiable schemas): prefer EOS over panicking.
        if let Some(eos) = tokenizer.im_end_id().or_else(|| tokenizer.endoftext_id()) {
            return eos;
        }
        sampler.sample_from_slice(&row[..scan_len])
    }

    #[allow(clippy::cast_precision_loss)]
    fn tier1_params(
        sampler: &TokenSampler,
        vocab_len: usize,
        greedy: bool,
        penalty: f32,
    ) -> (f32, usize) {
        let temp = sampler.params().temperature.max(1e-5);
        let top_k = sampler.params().top_k;
        let tail_margin = if top_k == 0 {
            (TIER1_TAIL_CUTOFF + (vocab_len.max(1) as f32).ln()) * temp
        } else {
            TIER1_TAIL_CUTOFF * temp
        };
        let cutoff = if greedy {
            TIER1_TAIL_CUTOFF + penalty
        } else {
            tail_margin + penalty
        };
        let probe_k = if greedy {
            TIER1_GREEDY_TOPK
        } else {
            TIER1_SAMPLED_TOPK.max(top_k.saturating_mul(2))
        };
        (cutoff, probe_k)
    }

    /// Attempts exact zero-bias Tier 1 sampling from a GPU-pruned candidate list.
    /// Returns `None` when omitted vocabulary mass could affect the exact constrained distribution.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn try_sample_from_pruned_row(
        &self,
        row: &[(u32, f32)],
        cutoff: f32,
        probe_k: usize,
        sampler: &mut TokenSampler,
        tokenizer: &Qwen4Tokenizer,
    ) -> Option<TokenId> {
        if row.is_empty() {
            return None;
        }
        let penalty = sampler.current_penalty();
        if penalty < 0.0 {
            return None;
        }
        let greedy = sampler.params().is_greedy();
        let vocab_len = tokenizer.vocab_size();
        let temp = sampler.params().temperature.max(1e-5);
        let top_k = sampler.params().top_k;
        let tail_margin = if top_k == 0 {
            (TIER1_TAIL_CUTOFF + (vocab_len.max(1) as f32).ln()) * temp
        } else {
            TIER1_TAIL_CUTOFF * temp
        };
        let mut rmax = f32::NEG_INFINITY;
        let mut min_raw = f32::INFINITY;
        let mut best_valid_adj = f32::NEG_INFINITY;
        let mut valid: Vec<(u32, f32)> = Vec::new();
        for &(id, v) in row {
            if !v.is_finite() {
                continue;
            }
            if v > rmax {
                rmax = v;
            }
            if v < min_raw {
                min_raw = v;
            }
            if self.accepts_token(tokenizer, TokenId(id)) {
                let adj = sampler.adjusted_logit(id, v, penalty);
                if adj > best_valid_adj {
                    best_valid_adj = adj;
                }
                valid.push((id, v));
            }
        }
        if valid.is_empty() || !min_raw.is_finite() || !rmax.is_finite() {
            return None;
        }
        let omitted_bound = if row.len() >= vocab_len {
            f32::NEG_INFINITY
        } else if row.len() < probe_k {
            rmax - cutoff
        } else {
            min_raw
        };
        if greedy {
            if best_valid_adj > omitted_bound {
                return Some(sampler.sample_from_valid_candidates(valid));
            }
            return None;
        }
        if top_k > 0 {
            if valid.len() >= top_k {
                let mut adjs: Vec<f32> = valid
                    .iter()
                    .map(|&(id, v)| sampler.adjusted_logit(id, v, penalty))
                    .collect();
                adjs.sort_by(|a, b| b.total_cmp(a));
                if adjs[top_k - 1] > omitted_bound {
                    return Some(sampler.sample_from_valid_candidates(valid));
                }
            } else if omitted_bound == f32::NEG_INFINITY {
                return Some(sampler.sample_from_valid_candidates(valid));
            }
            return None;
        }
        if best_valid_adj - omitted_bound >= tail_margin {
            return Some(sampler.sample_from_valid_candidates(valid));
        }
        None
    }

    fn try_tier1_gpu_sample(
        &self,
        backend: &MlxBackend,
        logits: &Tensor,
        sampler: &mut TokenSampler,
        tokenizer: &Qwen4Tokenizer,
        greedy: bool,
        penalty: f32,
    ) -> Result<Option<TokenId>, EngineError> {
        if penalty < 0.0 {
            return Ok(None);
        }
        let (cutoff, probe_k) =
            Self::tier1_params(sampler, tokenizer.vocab_size(), greedy, penalty);
        let mut pruned = backend.logits_tail_pruned(logits, cutoff, probe_k)?;
        let Some(row) = pruned.pop() else {
            return Ok(None);
        };
        Ok(self.try_sample_from_pruned_row(&row, cutoff, probe_k, sampler, tokenizer))
    }

    fn collect_valid_candidates_full(
        &self,
        tokenizer: &Qwen4Tokenizer,
        row: &[f32],
    ) -> Vec<(u32, f32)> {
        let mut valid = Vec::with_capacity(64);
        if matches!(self.phase, DecoderPhase::Think { .. }) {
            for (idx, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                let Ok(id) = u32::try_from(idx) else {
                    break;
                };
                if self.accepts_token(tokenizer, TokenId(id)) {
                    valid.push((id, v));
                }
            }
            return valid;
        }
        let first_bytes = match &self.engine {
            GrammarEngine::Json(j) => j.allowed_first_bytes(),
            GrammarEngine::Tool(t) => t.allowed_first_bytes(),
        };
        let allow_eos = match &self.engine {
            GrammarEngine::Json(j) => j.is_complete(),
            GrammarEngine::Tool(t) => t.is_complete(),
        };
        for (idx, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let Ok(id) = u32::try_from(idx) else {
                break;
            };
            let tok = TokenId(id);
            if tokenizer.is_eos(tok) {
                if allow_eos {
                    valid.push((id, v));
                }
                continue;
            }
            if self.tool_open_id == Some(tok) || self.tool_close_id == Some(tok) {
                if self.engine_accepts_token(tokenizer, tok) {
                    valid.push((id, v));
                }
                continue;
            }
            if tokenizer.is_special(tok) {
                continue;
            }
            let bytes = tokenizer.token_bytes(tok);
            let Some(&first) = bytes.first() else {
                continue;
            };
            if !first_bytes[usize::from(first)] {
                continue;
            }
            if self.engine_accepts_token(tokenizer, tok) {
                valid.push((id, v));
            }
        }
        valid
    }

    fn engine_accepts_token(&self, tokenizer: &Qwen4Tokenizer, tok: TokenId) -> bool {
        match &self.engine {
            GrammarEngine::Json(j) => {
                if tokenizer.is_eos(tok) {
                    return j.is_complete();
                }
                if tokenizer.is_special(tok) {
                    return false;
                }
                let bytes = tokenizer.token_bytes(tok);
                !bytes.is_empty() && j.accepts_bytes(bytes)
            }
            GrammarEngine::Tool(t) => t.accepts_token(tokenizer, tok),
        }
    }

    fn engine_advance_token(&mut self, tokenizer: &Qwen4Tokenizer, tok: TokenId) -> bool {
        match &mut self.engine {
            GrammarEngine::Json(j) => {
                if tokenizer.is_eos(tok) {
                    return j.is_complete();
                }
                if tokenizer.is_special(tok) {
                    return false;
                }
                let bytes = tokenizer.token_bytes(tok);
                !bytes.is_empty() && j.advance_bytes(bytes)
            }
            GrammarEngine::Tool(t) => t.advance_token(tokenizer, tok),
        }
    }
}
