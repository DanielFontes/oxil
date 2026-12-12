//! `DFlash2` (`L = 8`) lossless parity and throughput comparison helper for `oxil-bench qwen4`.

use std::error::Error;
use std::path::Path;

use oxil_backend::{ComputeBackend, MlxBackend, TokenId};
use oxil_models::{
    DFlash2DraftModel, DFlashTapMode, KvQuantMode, MtpDecodeStats, MtpDraftModel, Qwen4MoeModel,
};

/// Output of a `Lightning MTP` comparison pass against baseline 1-token greedy decode.
pub type MtpCompareOut = (Option<MtpDecodeStats>, Option<usize>, Option<f64>, Vec<u32>);

/// Runs optional warmup + `MtpDraftModel` greedy speculative decode vs baseline.
#[allow(clippy::too_many_arguments)]
pub fn run_mtp_compare(
    model_dir: &Path,
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    prompt_ids: &[TokenId],
    baseline_ids: &[u32],
    baseline_decode_ms: &[f64],
    prefill_chunk: usize,
    decode_steps: usize,
    kv_mode: KvQuantMode,
    qsa_quest_pages: Option<usize>,
    mtp_draft_k: usize,
    warmup: bool,
) -> Result<MtpCompareOut, Box<dyn Error>> {
    let mtp = MtpDraftModel::load_optional(model_dir)?
        .ok_or("model directory does not contain bundled mtp.* draft weights")?;
    let chunk = if prefill_chunk == 0 {
        prompt_ids.len()
    } else {
        prefill_chunk
    };
    if warmup {
        let mut tc = model.new_cache_with_kv_mode(kv_mode);
        let mut mc = mtp.new_cache(kv_mode);
        mc.qsa_quest_pages_override = qsa_quest_pages;
        let (ft, fh) = mtp.prefill_prompt(model, backend, prompt_ids, &mut tc, &mut mc, chunk)?;
        let _ = mtp.decode_greedy_speculative(
            model,
            backend,
            &mut tc,
            &mut mc,
            ft,
            fh,
            4,
            mtp_draft_k,
        )?;
        backend.clear_cache();
    }
    let mut tc = model.new_cache_with_kv_mode(kv_mode);
    tc.configure_quest_audit(qsa_quest_pages, false);
    let mut mc = mtp.new_cache(kv_mode);
    mc.qsa_quest_pages_override = qsa_quest_pages;
    let (first_tok, first_h) =
        mtp.prefill_prompt(model, backend, prompt_ids, &mut tc, &mut mc, chunk)?;
    if prompt_ids.len() >= 2048 {
        backend.clear_cache();
    }
    let (mtp_ids, stats) = mtp.decode_greedy_speculative(
        model,
        backend,
        &mut tc,
        &mut mc,
        first_tok,
        first_h,
        decode_steps,
        mtp_draft_k,
    )?;
    let matches = baseline_ids
        .iter()
        .zip(mtp_ids.iter())
        .filter(|(a, b)| a == b)
        .count();
    let base_ms: f64 = baseline_decode_ms.iter().sum();
    let speedup = if stats.decode_ms > 0.0 {
        base_ms / stats.decode_ms
    } else {
        0.0
    };
    Ok((Some(stats), Some(matches), Some(speedup), mtp_ids))
}

/// Output of a `DFlash2` comparison pass against baseline 1-token greedy decode.
pub struct DFlashCompareOut {
    /// Speculative decode statistics (`draft_k = 7`, `mean_tokens_per_step` = `AL`, timings).
    pub stats: MtpDecodeStats,
    /// Exact token-for-token match count vs baseline greedy decode.
    pub exact_match_count: usize,
    /// Decode speedup relative to baseline 1-token greedy decode.
    pub speedup: f64,
    /// Generated token IDs (including first token from prefill).
    pub generated_token_ids: Vec<u32>,
    /// Live `DFlashKvRing` bytes at the end of generation.
    pub kv_ring_bytes: u64,
}

/// Runs optional warmup + `prefill_for_dflash` + lossless greedy `DFlash2` decode.
#[allow(clippy::too_many_arguments)]
pub fn run_dflash_compare(
    dflash_dir: &Path,
    dflash_q8: bool,
    tap_mode: DFlashTapMode,
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    prompt_ids: &[TokenId],
    baseline_ids: &[u32],
    baseline_decode_ms: &[f64],
    prefill_chunk: usize,
    decode_steps: usize,
    kv_mode: KvQuantMode,
    qsa_quest_pages: Option<usize>,
    warmup: bool,
) -> Result<DFlashCompareOut, Box<dyn Error>> {
    let dflash = DFlash2DraftModel::load(dflash_dir, dflash_q8, tap_mode)?;
    let chunk = if prefill_chunk == 0 {
        prompt_ids.len()
    } else {
        prefill_chunk
    };

    if warmup {
        let warm_ids = &prompt_ids[..prompt_ids.len().min(32)];
        let mut tc = model.new_cache_reserved(backend, kv_mode, warm_ids.len() + 16)?;
        tc.configure_quest_audit(qsa_quest_pages, false);
        let mut ring = dflash.new_ring();
        let logits = model.prefill_for_dflash(
            backend,
            warm_ids,
            warm_ids.len(),
            &mut tc,
            &dflash,
            &mut ring,
        )?;
        let ft = TokenId(u32::try_from(backend.argmax_last_token(&logits)?)?);
        let _ = dflash.decode_greedy_speculative(model, backend, &mut tc, &mut ring, ft, 8)?;
        backend.clear_cache();
    }

    let mut tc =
        model.new_cache_reserved(backend, kv_mode, prompt_ids.len() + decode_steps + 16)?;
    tc.configure_quest_audit(qsa_quest_pages, false);
    let mut ring = dflash.new_ring();
    let logits =
        model.prefill_for_dflash(backend, prompt_ids, chunk, &mut tc, &dflash, &mut ring)?;
    let first_tok = TokenId(u32::try_from(backend.argmax_last_token(&logits)?)?);
    if prompt_ids.len() >= 2048 {
        backend.clear_cache();
    }

    let (dflash_ids, stats) = dflash.decode_greedy_speculative(
        model,
        backend,
        &mut tc,
        &mut ring,
        first_tok,
        decode_steps,
    )?;
    let matches = baseline_ids
        .iter()
        .zip(dflash_ids.iter())
        .filter(|(a, b)| a == b)
        .count();
    let base_ms: f64 = baseline_decode_ms.iter().sum();
    let speedup = if stats.decode_ms > 0.0 {
        base_ms / stats.decode_ms
    } else {
        0.0
    };
    Ok(DFlashCompareOut {
        stats,
        exact_match_count: matches,
        speedup,
        generated_token_ids: dflash_ids,
        kv_ring_bytes: ring.nbytes(),
    })
}
