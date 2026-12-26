//! Speculative and autoregressive decode dispatch (`DFlash2 L=8` -> `Lightning MTP` -> baseline).

use std::collections::VecDeque;

use oxil_backend::{MlxBackend, Tensor, TokenId};
use oxil_models::{
    DFlash2DraftModel, DFlashKvRing, HotMtpState, MtpDecodeStats, MtpDraftModel, MtpSampleConfig,
    Qwen4Cache, Qwen4MoeModel, Qwen4Tokenizer, decode_adaptive_dflash_l1_streaming_yieldable,
    decode_adaptive_dual_streaming_yieldable,
};

use crate::emitter::StreamEmitter;
use crate::grammar::ConstrainedDecoder;
use crate::sampler::{SamplingParams, TokenSampler};
use crate::types::EngineError;

/// Result of a yieldable `B == 1` decode loop (either completed normally or yielded for batching).
pub(crate) struct DecodeLoopOutcome {
    pub(crate) stats: Option<MtpDecodeStats>,
    pub(crate) next_input_token: TokenId,
    pub(crate) yielded: bool,
    pub(crate) prng_state: Option<u64>,
}

/// Opt-in strict greedy parity mode (`OXIL_GREEDY_PARITY=1`, default OFF).
///
/// Routes greedy (`temperature == 0`) requests through plain single-token autoregressive decode so
/// outputs are bit-identical to `--no-mtp --no-dflash` under `TQ4` KV quantization by construction.
fn greedy_parity_mode() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        matches!(
            std::env::var("OXIL_GREEDY_PARITY").as_deref(),
            Ok("1" | "true" | "TRUE" | "yes")
        )
    })
}

/// Deterministic, model-agnostic sustained verbatim-lock detector (`OXIL_LOOP_BREAKER`, default ON).
///
/// Cuts degenerate short-cycle locks (`period = 2..=max_period` repeated `>= min_repeats` times,
/// or `period = 1` repeated `>= max(min_repeats * 3, 48)` times so normal Markdown rules and ASCII
/// dividers never false-trigger). Pure function of committed tokens (zero nondeterminism, zero
/// speed overhead). Set `OXIL_LOOP_BREAKER=0` to disable or `OXIL_LOOP_PROBE=1` to log without
/// cutting.
struct LoopBreaker {
    enabled: bool,
    probe: bool,
    window: VecDeque<u32>,
    max_period: usize,
    min_repeats: usize,
    fired: bool,
    fired_at: i64,
    seen: i64,
}

impl LoopBreaker {
    fn from_env() -> Self {
        let enabled = !matches!(
            std::env::var("OXIL_LOOP_BREAKER").as_deref(),
            Ok("0" | "false" | "FALSE" | "off" | "OFF")
        );
        let probe = matches!(
            std::env::var("OXIL_LOOP_PROBE").as_deref(),
            Ok("1" | "true" | "TRUE")
        );
        let max_period = std::env::var("OXIL_LOOP_MAX_PERIOD")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16usize);
        let min_repeats = std::env::var("OXIL_LOOP_MIN_REPEATS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20usize);
        Self::with_config(enabled, probe, max_period, min_repeats)
    }

    fn with_config(enabled: bool, probe: bool, max_period: usize, min_repeats: usize) -> Self {
        let max_period = max_period.max(1);
        let min_repeats = min_repeats.max(2);
        let cap = (max_period * min_repeats).max(Self::single_token_threshold(min_repeats));
        Self {
            enabled,
            probe,
            window: VecDeque::with_capacity(cap),
            max_period,
            min_repeats,
            fired: false,
            fired_at: -1,
            seen: 0,
        }
    }

    #[inline]
    fn single_token_threshold(min_repeats: usize) -> usize {
        min_repeats.saturating_mul(3).max(48)
    }

    fn observe(&mut self, tok: TokenId) -> bool {
        if !self.enabled {
            return true;
        }
        let cap = (self.max_period * self.min_repeats)
            .max(Self::single_token_threshold(self.min_repeats));
        if self.window.len() == cap {
            self.window.pop_front();
        }
        self.window.push_back(tok.0);
        self.seen += 1;
        let lock = self.lock_present();
        if lock && !self.fired {
            self.fired = true;
            self.fired_at = self.seen - 1;
            tracing::warn!(
                max_period = self.max_period,
                min_repeats = self.min_repeats,
                fired_at_token = self.fired_at,
                probe = self.probe,
                "loop-breaker detected sustained verbatim token cycle"
            );
        }
        !lock || self.probe
    }

    fn lock_present(&self) -> bool {
        let n = self.window.len();
        let single_need = Self::single_token_threshold(self.min_repeats);
        if n >= single_need {
            let last = self.window[n - 1];
            if ((n - single_need)..(n - 1)).all(|i| self.window[i] == last) {
                return true;
            }
        }
        let need = self.min_repeats;
        let pmax = self.max_period.min(n / need);
        for p in 2..=pmax {
            let span = need * p;
            let start = n - span;
            if (start..(n - p)).all(|i| self.window[i] == self.window[i + p]) {
                return true;
            }
        }
        false
    }
}

/// Runs streaming token generation using the highest-throughput lossless drafter available:
/// 1. Adaptive dual-drafter (`DFlash2 L=8` <-> `Lightning MTP k=1`, zero-overhead deferred sync).
/// 2. Standalone `DFlash2` block-diffusion (`L = 8`, greedy and stochastic).
/// 3. Standalone `Lightning MTP` (`k = 1`, greedy and stochastic).
/// 4. Standard single-token autoregressive decode.
///
/// Checks `should_yield()` after committing each verified step so `B == 1` can promote cleanly
/// into continuous batching without dropping tokens or re-running prefill.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_decode_loop_yieldable(
    backend: &MlxBackend,
    model: &Qwen4MoeModel,
    dflash: Option<&DFlash2DraftModel>,
    dflash_ring: Option<&mut DFlashKvRing>,
    mtp: Option<&MtpDraftModel>,
    mtp_state: Option<&mut HotMtpState>,
    cache: &mut Qwen4Cache,
    sampling: &SamplingParams,
    sampler: &mut TokenSampler,
    first_tok: TokenId,
    last_hidden: Option<Tensor>,
    remaining: usize,
    committed_tokens: &mut Vec<TokenId>,
    mut on_token: impl FnMut(TokenId) -> bool,
    is_cancelled: impl Fn() -> bool,
    mut should_yield: impl FnMut() -> bool,
) -> Result<DecodeLoopOutcome, EngineError> {
    let need_penalized_or_sampled = !sampling.is_greedy() || sampling.has_presence_penalty();
    let sample_cfg = need_penalized_or_sampled.then_some(MtpSampleConfig {
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        seed: sampling.seed,
        presence_penalty: sampling.presence_penalty,
    });
    let (dflash, mtp) = if greedy_parity_mode() && sampling.is_greedy() {
        (None, None)
    } else {
        (dflash, mtp)
    };
    let mut breaker = LoopBreaker::from_env();
    let mut on_token = move |tok: TokenId| -> bool {
        if !breaker.observe(tok) {
            return false;
        }
        on_token(tok)
    };
    match (dflash, dflash_ring, mtp, mtp_state, last_hidden) {
        (Some(df), Some(ring), Some(mtp_m), Some(ms), Some(lh)) => {
            let out = decode_adaptive_dual_streaming_yieldable(
                model,
                df,
                mtp_m,
                backend,
                cache,
                ring,
                ms,
                first_tok,
                lh,
                remaining,
                sample_cfg,
                committed_tokens,
                &mut on_token,
                &mut should_yield,
            )?;
            return Ok(DecodeLoopOutcome {
                stats: Some(out.stats),
                next_input_token: out.next_input_token,
                yielded: out.yielded,
                prng_state: out.prng_state,
            });
        }
        (Some(df), Some(ring), _, _, _) => {
            let out = decode_adaptive_dflash_l1_streaming_yieldable(
                model,
                df,
                backend,
                cache,
                ring,
                first_tok,
                remaining,
                sample_cfg,
                committed_tokens,
                &mut on_token,
                &mut should_yield,
            )?;
            return Ok(DecodeLoopOutcome {
                stats: Some(out.stats),
                next_input_token: out.next_input_token,
                yielded: out.yielded,
                prng_state: out.prng_state,
            });
        }
        (_, _, Some(mtp_model), Some(ms), Some(lh)) => {
            let out = if let Some(cfg) = sample_cfg {
                mtp_model.decode_sampled_streaming_yieldable(
                    model,
                    backend,
                    cache,
                    ms,
                    first_tok,
                    lh,
                    remaining,
                    cfg,
                    committed_tokens,
                    on_token,
                    should_yield,
                )?
            } else {
                mtp_model.decode_greedy_streaming_yieldable(
                    model,
                    backend,
                    cache,
                    ms,
                    first_tok,
                    lh,
                    remaining,
                    1,
                    committed_tokens,
                    on_token,
                    should_yield,
                )?
            };
            return Ok(DecodeLoopOutcome {
                stats: Some(out.stats),
                next_input_token: out.next_input_token,
                yielded: out.yielded,
                prng_state: out.prng_state,
            });
        }
        _ => {}
    }
    let fast_greedy = sampling.is_greedy() && !sampling.has_presence_penalty();
    let mut cur_tok = first_tok;
    let mut yielded = false;
    for step_idx in 0..remaining {
        if is_cancelled() {
            break;
        }
        let next_tok = if fast_greedy
            && let Some(tok) = model.forward_greedy_token(backend, cur_tok, cache)?
        {
            committed_tokens.push(cur_tok);
            tok
        } else {
            let logits = model.forward(backend, &[cur_tok], cache)?;
            committed_tokens.push(cur_tok);
            sampler.sample_logits(backend, &logits)?
        };
        cur_tok = next_tok;
        if !on_token(next_tok) {
            break;
        }
        if step_idx + 1 < remaining && should_yield() {
            yielded = true;
            break;
        }
    }
    Ok(DecodeLoopOutcome {
        stats: None,
        next_input_token: cur_tok,
        yielded,
        prng_state: Some(sampler.rng_state()),
    })
}

/// Runs exact Direct Metal 3/4 single-token constrained decode (Phase B post-`</think>` or
/// `effort=off`) with cooperative `should_yield()` check for continuous-batching promotion.
///
/// Returns `(steps_executed, next_input_token, yielded)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_constrained_decode_loop_yieldable(
    backend: &MlxBackend,
    model: &Qwen4MoeModel,
    tokenizer: &Qwen4Tokenizer,
    cache: &mut Qwen4Cache,
    sampler: &mut TokenSampler,
    constrained: &mut ConstrainedDecoder,
    start_tok: TokenId,
    remaining: usize,
    committed_tokens: &mut Vec<TokenId>,
    emitter: &mut StreamEmitter,
    is_cancelled: impl Fn() -> bool,
    mut should_yield: impl FnMut() -> bool,
) -> Result<(usize, TokenId, bool), EngineError> {
    let mut cur_tok = start_tok;
    let mut steps = 0usize;
    let mut yielded = false;
    for step_idx in 0..remaining {
        if is_cancelled() {
            break;
        }
        let logits = model.forward(backend, &[cur_tok], cache)?;
        committed_tokens.push(cur_tok);
        steps += 1;
        let next_tok = constrained.sample_next_token(backend, &logits, sampler, tokenizer)?;
        let _ = constrained.advance_token(tokenizer, next_tok);
        cur_tok = next_tok;
        if !emitter.push_token(tokenizer, next_tok) {
            break;
        }
        if step_idx + 1 < remaining && should_yield() {
            yielded = true;
            break;
        }
    }
    Ok((steps, cur_tok, yielded))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_breaker_cuts_period2_cycle_deterministically() {
        let mut b = LoopBreaker::with_config(true, false, 16, 20);
        let mut cut_at = None;
        for i in 0..100u32 {
            let tok = TokenId(if i % 2 == 0 { 10 } else { 20 });
            if !b.observe(tok) {
                cut_at = Some(i);
                break;
            }
        }
        assert_eq!(cut_at, Some(39));
        assert!(b.fired);
        assert_eq!(b.fired_at, 39);
    }

    #[test]
    fn loop_breaker_spares_short_single_token_runs_but_cuts_sustained_lock() {
        let mut b = LoopBreaker::with_config(true, false, 16, 20);
        // 30 dashes / spaces (Markdown horizontal rule / ASCII box) must NOT cut.
        for _ in 0..30 {
            assert!(b.observe(TokenId(45)));
        }
        assert!(!b.fired);
        // Sustained 60-token single-token lock DOES cut cleanly.
        let mut cut = false;
        for _ in 0..35 {
            if !b.observe(TokenId(45)) {
                cut = true;
                break;
            }
        }
        assert!(cut);
        assert!(b.fired);
    }

    #[test]
    fn loop_breaker_probe_mode_observes_without_cutting() {
        let mut b = LoopBreaker::with_config(true, true, 16, 5);
        for i in 0..20u32 {
            assert!(b.observe(TokenId(i % 2)));
        }
        assert!(b.fired);
        assert_eq!(b.fired_at, 9);
    }
}
