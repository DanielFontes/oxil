//! Speculative and autoregressive decode dispatch (`DFlash2 L=8` -> `Lightning MTP` -> baseline).

use oxil_backend::{MlxBackend, Tensor, TokenId};
use oxil_models::{
    DFlash2DraftModel, DFlashKvRing, HotMtpState, MtpDecodeStats, MtpDraftModel, MtpSampleConfig,
    Qwen4Cache, Qwen4MoeModel, decode_adaptive_dflash_l1_streaming, decode_adaptive_dual_streaming,
};

use crate::emitter::StreamEmitter;
use crate::sampler::{SamplingParams, TokenSampler};
use crate::types::EngineError;

/// Runs streaming token generation using the highest-throughput lossless drafter available:
/// 1. Adaptive dual-drafter (`DFlash2 L=8` <-> `Lightning MTP k=1`, zero-overhead deferred sync).
/// 2. Standalone `DFlash2` block-diffusion (`L = 8`, greedy and stochastic).
/// 3. Standalone `Lightning MTP` (`k = 1`, greedy and stochastic).
/// 4. Standard single-token autoregressive decode.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_decode_loop(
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
    last_hidden: Tensor,
    remaining: usize,
    committed_tokens: &mut Vec<TokenId>,
    emitter: &mut StreamEmitter<'_>,
    is_cancelled: impl Fn() -> bool,
) -> Result<Option<MtpDecodeStats>, EngineError> {
    let sample_cfg = (!sampling.is_greedy()).then_some(MtpSampleConfig {
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        seed: sampling.seed,
        presence_penalty: sampling.presence_penalty,
    });
    // Greedy speculative loops use raw GPU `argmax_tokens` without presence penalty;
    // fall back cleanly to single-token `TokenSampler` only when `temp == 0` AND `presence_penalty != 0`.
    let can_speculate = !(sampling.is_greedy() && sampling.has_presence_penalty());
    if can_speculate {
        match (dflash, dflash_ring, mtp, mtp_state) {
            (Some(df), Some(ring), Some(mtp_m), Some(ms)) => {
                let stats = decode_adaptive_dual_streaming(
                    model,
                    df,
                    mtp_m,
                    backend,
                    cache,
                    ring,
                    ms,
                    first_tok,
                    last_hidden,
                    remaining,
                    sample_cfg,
                    committed_tokens,
                    &mut |tok| emitter.push_token(tok),
                )?;
                return Ok(Some(stats));
            }
            (Some(df), Some(ring), _, _) => {
                let stats = decode_adaptive_dflash_l1_streaming(
                    model,
                    df,
                    backend,
                    cache,
                    ring,
                    first_tok,
                    remaining,
                    sample_cfg,
                    committed_tokens,
                    &mut |tok| emitter.push_token(tok),
                )?;
                return Ok(Some(stats));
            }
            (_, _, Some(mtp_model), Some(ms)) => {
                let stats = if sampling.is_greedy() {
                    mtp_model.decode_greedy_streaming(
                        model,
                        backend,
                        cache,
                        ms,
                        first_tok,
                        last_hidden,
                        remaining,
                        1,
                        committed_tokens,
                        |tok| emitter.push_token(tok),
                    )?
                } else {
                    mtp_model.decode_sampled_streaming(
                        model,
                        backend,
                        cache,
                        ms,
                        first_tok,
                        last_hidden,
                        remaining,
                        MtpSampleConfig {
                            temperature: sampling.temperature,
                            top_p: sampling.top_p,
                            top_k: sampling.top_k,
                            seed: sampling.seed,
                            presence_penalty: sampling.presence_penalty,
                        },
                        committed_tokens,
                        |tok| emitter.push_token(tok),
                    )?
                };
                return Ok(Some(stats));
            }
            _ => {}
        }
    }
    let mut cur_tok = first_tok;
    for _ in 0..remaining {
        if is_cancelled() {
            break;
        }
        let logits = model.forward(backend, &[cur_tok], cache)?;
        committed_tokens.push(cur_tok);
        let next_tok = sampler.sample_logits(backend, &logits)?;
        if !emitter.push_token(next_tok) {
            break;
        }
        cur_tok = next_tok;
    }
    Ok(None)
}
