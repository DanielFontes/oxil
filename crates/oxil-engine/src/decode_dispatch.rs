//! Speculative and autoregressive decode dispatch (`DFlash2 L=8` -> `Lightning MTP` -> baseline).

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
