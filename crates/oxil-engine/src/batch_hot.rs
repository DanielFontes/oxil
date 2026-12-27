//! Multi-agent continuous batching helpers:
//! 1. `HotSessionPool` Checkout/Return inside `BatchScheduler` (eliminates `100% miss="batch"`
//!    multi-minute recomputes when `B >= 2` concurrent agents share the server).
//! 2. Decode-First context-aware prefill micro-chunk budgets & decode-burst interleaving (prevents
//!    long-context prefill chunks from starving active decoding streams down to `< 1 tok/s`).
//! 3. Warm `DFlashKvRing` handoff & conservative cold-batch `accept_ema` seeding.

use oxil_backend::{ComputeBackend, TokenId};
use oxil_models::{ChunkedPrefillDone, ChunkedPrefillDriver, DFlashKvRing};

use crate::batch_spec::sync_or_init_dflash_ring;
use crate::hot_pool::PoolDecision;
use crate::hot_prefill::planned_ssd_prefix_tokens;
use crate::runtime::WorkerRuntime;
use crate::telemetry::CacheSummary;
use crate::types::EngineError;

/// Number of decode steps executed per prefill micro-chunk while at least one stream is decoding
/// and another stream is still prefilling (keeps multi-agent ITL smooth at 10-25 tok/s).
pub(crate) const DECODE_BURST_WHILE_PREFILLING: usize = 4;

/// Metadata carried on [`crate::batch_slot::InflightPrefill`] from `HotSessionPool` checkout.
pub(crate) struct BatchHotMeta {
    pub(crate) dflash_ring: Option<DFlashKvRing>,
    pub(crate) hot_hit: bool,
    pub(crate) parked_hot: bool,
    pub(crate) hot_rewind_tokens: usize,
    pub(crate) hot_miss_reason: &'static str,
    pub(crate) diverged_at: Option<usize>,
}

impl Default for BatchHotMeta {
    fn default() -> Self {
        Self {
            dflash_ring: None,
            hot_hit: false,
            parked_hot: false,
            hot_rewind_tokens: 0,
            hot_miss_reason: "batch",
            diverged_at: None,
        }
    }
}

/// Attempts to check out a live or checkpoint-rewound `HotSession` from `rt.hot_pool` for a
/// batched text request, returning a resumable [`ChunkedPrefillDriver`] positioned at `matched`
/// plus preserved [`DFlashKvRing`] and telemetry metadata. Falls back cleanly to standard
/// `ChunkedPrefillDriver::start` on a miss.
pub(crate) fn start_batched_text_driver(
    rt: &mut WorkerRuntime,
    chunks: Vec<Vec<TokenId>>,
    flat_tokens: &[TokenId],
    max_tokens: usize,
) -> Result<(ChunkedPrefillDriver, BatchHotMeta), EngineError> {
    let chunk_refs: Vec<&[TokenId]> = chunks.iter().map(Vec::as_slice).collect();
    let ssd_prefix_tokens = planned_ssd_prefix_tokens(&rt.store, &rt.cache_namespace, &chunk_refs);

    match rt.hot_pool.decide(flat_tokens, ssd_prefix_tokens) {
        PoolDecision::HotLive { slot_idx } => {
            let hot = rt.hot_pool.take_slot(slot_idx);
            let matched = hot.live_tokens.len();
            if matched > 0 && matched < flat_tokens.len() && hot.cache.offset() == matched {
                let driver = ChunkedPrefillDriver::start_from_hot_cache(
                    &rt.model,
                    &rt.backend,
                    &rt.cache_namespace,
                    chunks,
                    matched,
                    hot.cache,
                    &mut rt.store,
                    rt.kv_mode,
                    max_tokens,
                    "hot_live",
                )?;
                return Ok((
                    driver,
                    BatchHotMeta {
                        dflash_ring: hot.dflash_ring,
                        hot_hit: true,
                        parked_hot: false,
                        hot_rewind_tokens: 0,
                        hot_miss_reason: "none",
                        diverged_at: None,
                    },
                ));
            }
            // Defensively re-insert if boundary invariants changed unexpectedly.
            rt.hot_pool.push_mru(hot);
        }
        PoolDecision::HotRewind {
            slot_idx,
            cp_idx,
            diverged_at: lcp,
        } => {
            let mut hot = rt.hot_pool.take_slot(slot_idx);
            let matched = hot.checkpoints[cp_idx].token_len;
            let rewind_tokens = hot.live_tokens.len().saturating_sub(matched);
            hot.cache.restore_hot(&hot.checkpoints[cp_idx].snap);
            if let (Some(ring), Some(df_snap)) = (
                hot.dflash_ring.as_mut(),
                hot.checkpoints[cp_idx].dflash_snap.as_ref(),
            ) {
                ring.restore(df_snap);
            }
            if matched > 0 && matched < flat_tokens.len() && hot.cache.offset() == matched {
                let driver = ChunkedPrefillDriver::start_from_hot_cache(
                    &rt.model,
                    &rt.backend,
                    &rt.cache_namespace,
                    chunks,
                    matched,
                    hot.cache,
                    &mut rt.store,
                    rt.kv_mode,
                    max_tokens,
                    "hot_rewind",
                )?;
                return Ok((
                    driver,
                    BatchHotMeta {
                        dflash_ring: hot.dflash_ring,
                        hot_hit: true,
                        parked_hot: false,
                        hot_rewind_tokens: rewind_tokens,
                        hot_miss_reason: "none",
                        diverged_at: Some(lcp),
                    },
                ));
            }
            rt.hot_pool.push_mru(hot);
        }
        PoolDecision::Miss {
            diverged_at,
            parked_side,
            reason,
        } => {
            // Only shed cold slots when this isn't an ephemeral parked side-call.
            if !parked_side {
                oxil_backend::oxil_metal::clear_transient_residency();
                if rt
                    .hot_pool
                    .evict_for_new_slot(flat_tokens.len(), rt.kv_mode)
                {
                    rt.backend.clear_cache();
                }
            }
            rt.store.set_ssd_record_allowed(!parked_side);
            let driver = ChunkedPrefillDriver::start(
                &rt.model,
                &rt.backend,
                &rt.cache_namespace,
                chunks,
                &mut rt.store,
                rt.kv_mode,
                max_tokens,
            )?;
            return Ok((
                driver,
                BatchHotMeta {
                    dflash_ring: None,
                    hot_hit: false,
                    parked_hot: parked_side,
                    hot_rewind_tokens: 0,
                    hot_miss_reason: reason,
                    diverged_at,
                },
            ));
        }
    }

    let driver = ChunkedPrefillDriver::start(
        &rt.model,
        &rt.backend,
        &rt.cache_namespace,
        chunks,
        &mut rt.store,
        rt.kv_mode,
        max_tokens,
    )?;
    Ok((driver, BatchHotMeta::default()))
}

/// Builds accurate [`CacheSummary`] and synchronized warm [`DFlashKvRing`] + initial `accept_ema`
/// when a batched prefill graduates to an active decode slot.
pub(crate) fn build_batched_slot_cache_state(
    rt: &WorkerRuntime,
    meta: BatchHotMeta,
    done: &ChunkedPrefillDone,
    prompt_tokens: usize,
    temperature: f32,
) -> (CacheSummary, Option<DFlashKvRing>, f32) {
    let summary = CacheSummary {
        prompt_tokens,
        prefix_reused: done.report.prefix_reused_tokens,
        stitched: done.report.stitched_tokens,
        recomputed: done.report.recomputed_tokens,
        ssd_hydrated: done.ssd_hydrated_chunks,
        ssd_recorded: done.ssd_recorded_chunks,
        ssd_total_bytes: rt.store.ssd_bytes_approx(),
        hot_hit: meta.hot_hit,
        parked_hot: meta.parked_hot,
        hot_rewind_tokens: meta.hot_rewind_tokens,
        hot_checkpoints: 0,
        cache_mode: done.cache_mode,
        hot_miss_reason: meta.hot_miss_reason,
        diverged_at: meta.diverged_at,
    };
    let ring = sync_or_init_dflash_ring(rt.dflash.as_ref(), meta.dflash_ring, prompt_tokens);
    // Cold unprimed DFlash rings under high temperature start near the B>=3 cutoff so low-acceptance
    // multi-agent turns throttle back to pure L=1 batched decode within 1-2 steps instead of burning
    // 10+ steps of 120ms speculative verify overhead.
    let init_ema = if meta.hot_hit || temperature <= 0.5 {
        3.0
    } else {
        1.9
    };
    (summary, ring, init_ema)
}

/// Scales the per-tick prefill sub-chunk budget when active decoding streams are running so
/// 64K-100K+ context prefills never stall active peer agents for multiple seconds per token.
#[must_use]
pub(crate) const fn decode_first_prefill_budget(
    base_budget: usize,
    active_count: usize,
    prefill_ctx_tokens: usize,
) -> usize {
    if active_count == 0 {
        return base_budget;
    }
    let ctx_cap = if prefill_ctx_tokens >= 64_000 {
        128
    } else if prefill_ctx_tokens >= 24_000 {
        256
    } else if prefill_ctx_tokens >= 8_000 {
        512
    } else {
        base_budget
    };
    if ctx_cap < base_budget {
        ctx_cap
    } else {
        base_budget
    }
}

#[cfg(test)]
mod tests {
    use super::decode_first_prefill_budget;

    #[test]
    fn decode_first_budget_tapers_with_context_only_when_peers_are_decoding() {
        // Idle batch (no active decode peers): full prefill throughput preserved.
        assert_eq!(decode_first_prefill_budget(2_048, 0, 100_000), 2_048);
        assert_eq!(decode_first_prefill_budget(1_024, 0, 100_000), 1_024);

        // Active decode peers present: progressively taper chunk size with context length.
        assert_eq!(decode_first_prefill_budget(1_024, 3, 2_000), 1_024);
        assert_eq!(decode_first_prefill_budget(1_024, 3, 12_000), 512);
        assert_eq!(decode_first_prefill_budget(1_024, 3, 40_000), 256);
        assert_eq!(decode_first_prefill_budget(1_024, 3, 100_000), 128);
        // Never exceeds tight-memory base budget.
        assert_eq!(decode_first_prefill_budget(512, 2, 2_000), 512);
    }
}
