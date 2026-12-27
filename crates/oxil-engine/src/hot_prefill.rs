//! Multi-checkpoint in-RAM hot session cache bridging consecutive agentic turns, cancellations,
//! and last-message edits at zero re-stitch cost, with on-the-fly `NVMe` SSD chunk recording and
//! automatic fallback to tiered `HYPIC-Qwen4` stitching.

use std::sync::atomic::{AtomicU64, Ordering};

use oxil_backend::{ByteBudget, ComputeBackend, MlxBackend, Tensor, TokenId};
use oxil_kv::{ChunkReuseMode, HypicStore};
use oxil_models::{
    DFlash2DraftModel, DFlashKvRing, DFlashKvSnap, HotMtpSnap, HotMtpState, HotSessionSnapshot,
    KvQuantMode, MtpDraftModel, Qwen4Cache, Qwen4MoeModel,
};

use crate::hot_pool::{HotSessionPool, PoolDecision};
use crate::memory::{
    MemoryGuard, MemoryPressureLevel, current_phys_footprint, macos_vm_pressure_level,
};
use crate::types::EngineError;

/// Extra KV tokens pre-reserved on hot sessions to avoid reallocations across consecutive turns.
pub(crate) const HOT_SESSION_HEADROOM: usize = 2_048;
/// Cap on per-turn output pre-reservation (`max_tokens` can be 131K in `OpenCode`; buffers auto-grow).
pub(crate) const PRE_RESERVE_OUTPUT_CAP: usize = 4_096;
/// Minimum reply token delta required to capture a separate post-reply checkpoint under a tight
/// pool budget (prevents short replies from pushing earlier prompt recovery checkpoints out of
/// `max_checkpoints` and retaining an extra ~72 MiB unshared snapshot on the next turn).
const MIN_REPLY_CHECKPOINT_DELTA: usize = 512;

pub(crate) struct HotCheckpoint {
    pub(crate) token_len: usize,
    pub(crate) snap: HotSessionSnapshot,
    pub(crate) mtp_snap: Option<HotMtpSnap>,
    pub(crate) dflash_snap: Option<DFlashKvSnap>,
}

pub(crate) struct PrefillSnap {
    pub(crate) cache: HotSessionSnapshot,
    pub(crate) mtp: Option<HotMtpSnap>,
    pub(crate) dflash: Option<DFlashKvSnap>,
}

pub(crate) struct HotSession {
    pub(crate) cache: Qwen4Cache,
    pub(crate) mtp_state: Option<HotMtpState>,
    pub(crate) dflash_ring: Option<DFlashKvRing>,
    pub(crate) live_tokens: Vec<TokenId>,
    pub(crate) checkpoints: Vec<HotCheckpoint>,
}

pub(crate) struct PrefillRun {
    pub(crate) logits: Tensor,
    pub(crate) last_hidden: Tensor,
    pub(crate) cache: Qwen4Cache,
    pub(crate) mtp_state: Option<HotMtpState>,
    pub(crate) dflash_ring: Option<DFlashKvRing>,
    pub(crate) prefix_reused: usize,
    pub(crate) stitched: usize,
    pub(crate) recomputed: usize,
    pub(crate) ssd_hydrated: usize,
    pub(crate) ssd_recorded: usize,
    pub(crate) ssd_hydrate_ms: f64,
    pub(crate) hot_hit: bool,
    pub(crate) preserve_existing_hot: bool,
    pub(crate) hot_rewind_tokens: usize,
    pub(crate) cache_mode: &'static str,
    pub(crate) hot_miss_reason: &'static str,
    pub(crate) diverged_at: Option<usize>,
    pub(crate) prior_checkpoints: Vec<HotCheckpoint>,
}

impl PrefillRun {
    pub(crate) fn snapshot(&self) -> PrefillSnap {
        PrefillSnap {
            cache: self.cache.snapshot_hot(),
            mtp: self.mtp_state.as_ref().map(HotMtpState::snapshot),
            dflash: self.dflash_ring.as_ref().map(DFlashKvRing::snapshot),
        }
    }
}

fn pure_ram_hypic_cap_bytes(ws_bytes: u64) -> u64 {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let headroom = oxil_backend::oxil_metal::free_ram_headroom_bytes();
    if (ws_bytes > 0 && ws_bytes < 48 * GIB) || (headroom > 0 && headroom < 12 * GIB) {
        512 * MIB
    } else if headroom > 0 && headroom < 24 * GIB {
        GIB
    } else {
        2 * GIB
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_adaptive_prefill(
    backend: &MlxBackend,
    model: &Qwen4MoeModel,
    mtp: Option<&MtpDraftModel>,
    dflash: Option<&DFlash2DraftModel>,
    model_id: &str,
    kv_mode: KvQuantMode,
    store: &mut HypicStore,
    hot_pool: &mut HotSessionPool,
    chunks: &[Vec<TokenId>],
    flat_tokens: &[TokenId],
    max_tokens: usize,
    memory_guard: &MemoryGuard,
    gpu_active_bytes: &AtomicU64,
    base_gpu_bytes: u64,
) -> Result<PrefillRun, EngineError> {
    let chunk_refs: Vec<&[TokenId]> = chunks.iter().map(Vec::as_slice).collect();
    let reserve_total =
        flat_tokens.len() + max_tokens.min(PRE_RESERVE_OUTPUT_CAP) + HOT_SESSION_HEADROOM;
    let ssd_prefix_tokens = planned_ssd_prefix_tokens(store, model_id, &chunk_refs);

    let (preserve_existing_hot, hot_miss_reason, diverged_at) =
        match hot_pool.decide(flat_tokens, ssd_prefix_tokens) {
            PoolDecision::HotLive { slot_idx } => {
                let hot = hot_pool.take_slot(slot_idx);
                let matched = hot.live_tokens.len();
                return finish_hot_delta(
                    backend,
                    model,
                    mtp,
                    dflash,
                    model_id,
                    kv_mode,
                    store,
                    hot,
                    &chunk_refs,
                    flat_tokens.len(),
                    matched,
                    reserve_total,
                    0,
                    "hot_live",
                    None,
                );
            }
            PoolDecision::HotRewind {
                slot_idx,
                cp_idx,
                diverged_at: lcp,
            } => {
                let mut hot = hot_pool.take_slot(slot_idx);
                let matched = hot.checkpoints[cp_idx].token_len;
                let rewind_tokens = hot.live_tokens.len().saturating_sub(matched);
                hot.cache.restore_hot(&hot.checkpoints[cp_idx].snap);
                if let (Some(ms), Some(ms_snap)) = (
                    hot.mtp_state.as_mut(),
                    hot.checkpoints[cp_idx].mtp_snap.as_ref(),
                ) {
                    ms.restore(ms_snap);
                }
                if let (Some(ring), Some(df_snap)) = (
                    hot.dflash_ring.as_mut(),
                    hot.checkpoints[cp_idx].dflash_snap.as_ref(),
                ) {
                    ring.restore(df_snap);
                }
                hot.checkpoints.truncate(cp_idx + 1);
                return finish_hot_delta(
                    backend,
                    model,
                    mtp,
                    dflash,
                    model_id,
                    kv_mode,
                    store,
                    hot,
                    &chunk_refs,
                    flat_tokens.len(),
                    matched,
                    reserve_total,
                    rewind_tokens,
                    "hot_rewind",
                    Some(lcp),
                );
            }
            PoolDecision::Miss {
                diverged_at,
                parked_side,
                reason,
            } => {
                // Release Metal 4 transient residency before evicting cached KV/ring buffers into MLX.
                oxil_backend::oxil_metal::clear_transient_residency();
                let evicted = if parked_side {
                    hot_pool.evict_lru_for_parked_side(flat_tokens.len(), kv_mode)
                } else {
                    hot_pool.evict_for_new_slot(flat_tokens.len(), kv_mode)
                };
                if evicted {
                    backend.clear_cache();
                }
                (parked_side, reason, diverged_at)
            }
        };

    // Ephemeral side calls never reach the SSD.
    store.set_ssd_record_allowed(!preserve_existing_hot);
    let prefill = model
        .prefill_for_serving_checked(
            backend,
            model_id,
            &chunk_refs,
            store,
            kv_mode,
            mtp,
            dflash,
            |st| {
                let ws = backend.recommended_working_set_bytes().as_bytes();
                let pure_cap = pure_ram_hypic_cap_bytes(ws);
                if !st.has_ssd_tier() && st.total_bytes() > pure_cap {
                    let _ = st.evict_pure_ram_to_budget(pure_cap);
                    backend.clear_cache();
                }
                let gpu = backend.memory_stats().active;
                gpu_active_bytes.store(gpu.as_bytes(), Ordering::Relaxed);
                let phys = current_phys_footprint();
                let res_soft = (ws / 100)
                    .saturating_mul(85)
                    .max(base_gpu_bytes.saturating_add(2 * 1024 * 1024 * 1024));
                let over_ws_soft =
                    ws >= 4 * 1024 * 1024 * 1024 && gpu.as_bytes() > res_soft;
                if memory_guard.evaluate(gpu, phys) != MemoryPressureLevel::Ok || over_ws_soft {
                    if st.has_ssd_tier() {
                        let _ = st.evict_ram_to_budget(0);
                    } else {
                        let _ = st.evict_ram_for_pressure();
                    }
                    backend.clear_cache();
                    let mut gpu2 = backend.memory_stats().active;
                    gpu_active_bytes.store(gpu2.as_bytes(), Ordering::Relaxed);
                    let mut phys2 = current_phys_footprint();
                    if memory_guard.evaluate(gpu2, phys2) == MemoryPressureLevel::Hard {
                        if st.has_ssd_tier() {
                            let _ = st.flush_ssd();
                            let _ = st.evict_ram_to_budget(0);
                            backend.clear_cache();
                            gpu2 = backend.memory_stats().active;
                            gpu_active_bytes.store(gpu2.as_bytes(), Ordering::Relaxed);
                            phys2 = current_phys_footprint();
                        }
                        if memory_guard.evaluate(gpu2, phys2) == MemoryPressureLevel::Hard {
                            return Err(oxil_models::ModelError::MemoryPressure(format!(
                                "prefill aborted under hard memory pressure (phys={phys2} gpu={gpu2} vm_level={})",
                                macos_vm_pressure_level(),
                            )));
                        }
                    }
                }
                Ok(())
            },
        );
    store.set_ssd_record_allowed(true);
    let prefill = prefill.map_err(|err| match err {
        oxil_models::ModelError::MemoryPressure(_) => {
            let gpu = backend.memory_stats().active;
            let phys = current_phys_footprint();
            EngineError::MemoryPressure {
                observed: ByteBudget(gpu.as_bytes().max(phys.as_bytes())),
                ceiling: memory_guard.ceiling(),
                retry_after_secs: memory_guard.retry_after_secs(),
            }
        }
        other => EngineError::Model(other),
    })?;
    if !store.has_ssd_tier() {
        let pure_cap = pure_ram_hypic_cap_bytes(backend.recommended_working_set_bytes().as_bytes());
        if store.total_bytes() > pure_cap {
            let _ = store.evict_pure_ram_to_budget(pure_cap);
            backend.clear_cache();
        }
    }
    let cache_mode = if preserve_existing_hot {
        "parked_side"
    } else if prefill.report.stitched_tokens > 0 {
        "hypic_stitch"
    } else if prefill.report.prefix_reused_tokens > 0 {
        "prefix_restore"
    } else {
        "cold"
    };
    Ok(PrefillRun {
        logits: prefill.logits,
        last_hidden: prefill.last_hidden,
        cache: prefill.cache,
        mtp_state: prefill.mtp_state,
        dflash_ring: prefill.dflash_ring,
        prefix_reused: prefill.report.prefix_reused_tokens,
        stitched: prefill.report.stitched_tokens,
        recomputed: prefill.report.recomputed_tokens,
        ssd_hydrated: prefill.ssd_hydrated_chunks,
        ssd_recorded: prefill.ssd_recorded_chunks,
        ssd_hydrate_ms: prefill.ssd_hydrate_ms,
        hot_hit: false,
        preserve_existing_hot,
        hot_rewind_tokens: 0,
        cache_mode,
        hot_miss_reason,
        diverged_at,
        prior_checkpoints: prefill
            .mid_checkpoints
            .into_iter()
            .map(|c| HotCheckpoint {
                token_len: c.token_len,
                snap: c.snap,
                mtp_snap: c.mtp_snap,
                dflash_snap: c.dflash_snap,
            })
            .collect(),
    })
}

fn push_checkpoint(
    checkpoints: &mut Vec<HotCheckpoint>,
    token_len: usize,
    snap: HotSessionSnapshot,
    mtp_snap: Option<HotMtpSnap>,
    dflash_snap: Option<DFlashKvSnap>,
    max_checkpoints: usize,
) {
    if token_len == 0 {
        return;
    }
    if let Some(existing) = checkpoints.iter_mut().find(|c| c.token_len == token_len) {
        existing.snap = snap;
        existing.mtp_snap = mtp_snap;
        existing.dflash_snap = dflash_snap;
        return;
    }
    checkpoints.push(HotCheckpoint {
        token_len,
        snap,
        mtp_snap,
        dflash_snap,
    });
    checkpoints.sort_by_key(|c| c.token_len);
    let cap = max_checkpoints.max(1);
    if checkpoints.len() > cap {
        let drop_n = checkpoints.len() - cap;
        checkpoints.drain(..drop_n);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn save_hot_session(
    backend: &MlxBackend,
    hot_pool: &mut HotSessionPool,
    preserve_existing_hot: bool,
    mut cache: Qwen4Cache,
    mut mtp_state: Option<HotMtpState>,
    mut dflash_ring: Option<DFlashKvRing>,
    mut checkpoints: Vec<HotCheckpoint>,
    live_tokens: Vec<TokenId>,
    prefill_tokens: Vec<TokenId>,
    prefill_snap: PrefillSnap,
    rewind_to_prefill: bool,
) -> Result<(), EngineError> {
    if preserve_existing_hot {
        return Ok(());
    }
    let PrefillSnap {
        cache: cache_snap,
        mtp: mtp_snap,
        dflash: dflash_snap,
    } = prefill_snap;
    if rewind_to_prefill {
        cache.restore_hot(&cache_snap);
        if let (Some(ms), Some(snap)) = (mtp_state.as_mut(), mtp_snap.as_ref()) {
            ms.restore(snap);
        }
        if let (Some(ring), Some(snap)) = (dflash_ring.as_mut(), dflash_snap.as_ref()) {
            ring.restore(snap);
        }
    }
    cache.materialize(backend)?;
    if let Some(ms) = mtp_state.as_ref() {
        ms.materialize(backend)?;
    }
    if let Some(ring) = dflash_ring.as_ref() {
        ring.materialize(backend)?;
    }
    let prefill_len = prefill_tokens.len();
    let final_tokens = if rewind_to_prefill {
        prefill_tokens
    } else {
        live_tokens
    };
    let max_checkpoints = hot_pool.max_checkpoints();
    checkpoints.retain(|c| c.token_len <= final_tokens.len());
    push_checkpoint(
        &mut checkpoints,
        prefill_len,
        cache_snap,
        mtp_snap,
        dflash_snap,
        max_checkpoints,
    );
    if should_capture_reply_checkpoint(
        rewind_to_prefill,
        final_tokens.len(),
        prefill_len,
        hot_pool.is_tight_budget(),
    ) {
        let end_snap = cache.snapshot_hot();
        let end_mtp = mtp_state.as_ref().map(HotMtpState::snapshot);
        let end_dflash = dflash_ring.as_ref().map(DFlashKvRing::snapshot);
        push_checkpoint(
            &mut checkpoints,
            final_tokens.len(),
            end_snap,
            end_mtp,
            end_dflash,
            max_checkpoints,
        );
    }
    hot_pool.push_mru(HotSession {
        cache,
        mtp_state,
        dflash_ring,
        live_tokens: final_tokens,
        checkpoints,
    });
    Ok(())
}

/// Persists a completed batched or mid-decode-promoted [`Qwen4Cache`] back into [`HotSessionPool`]
/// so the next turn hits `hot_live` instead of falling back to cold/`prefix_restore` recompute.
///
/// Drops `cache` safely if cancelled, desynced (`cache.offset() != live_tokens.len()`), or under
/// memory pressure. Drops `dflash_ring` whenever lockstep batching or constrained recovery ran so
/// a stale speculative ring is never carried across turns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn save_batched_hot_session(
    rt: &mut crate::runtime::WorkerRuntime,
    cache: Qwen4Cache,
    dflash_ring: Option<DFlashKvRing>,
    live_tokens: Vec<TokenId>,
    cancelled: bool,
    dflash_synced: bool,
) -> bool {
    if cancelled || live_tokens.is_empty() || cache.offset() != live_tokens.len() {
        drop((cache, dflash_ring));
        return false;
    }
    let (gpu_now, phys_now) = (rt.backend.memory_stats().active, current_phys_footprint());
    if rt.memory_guard.evaluate(gpu_now, phys_now) != MemoryPressureLevel::Ok {
        drop((cache, dflash_ring));
        return false;
    }
    oxil_backend::oxil_metal::clear_transient_residency();
    if cache.materialize(&rt.backend).is_err() {
        drop((cache, dflash_ring));
        return false;
    }
    let kept_ring = if dflash_synced {
        match dflash_ring {
            Some(mut ring) if ring.seq_pos() <= live_tokens.len() => {
                if ring.seq_pos() < live_tokens.len() {
                    ring.advance_skipped_prefix(live_tokens.len() - ring.seq_pos());
                }
                if ring.materialize(&rt.backend).is_ok() {
                    Some(ring)
                } else {
                    None
                }
            }
            _ => None,
        }
    } else {
        drop(dflash_ring);
        None
    };
    let mut checkpoints = Vec::with_capacity(1);
    let end_snap = cache.snapshot_hot();
    let end_dflash = kept_ring.as_ref().map(DFlashKvRing::snapshot);
    push_checkpoint(
        &mut checkpoints,
        live_tokens.len(),
        end_snap,
        None,
        end_dflash,
        rt.hot_pool.max_checkpoints(),
    );
    let admitted = rt.hot_pool.admit_batched_session(HotSession {
        cache,
        mtp_state: None,
        dflash_ring: kept_ring,
        live_tokens,
        checkpoints,
    });
    rt.backend.clear_cache();
    admitted
}

const fn should_capture_reply_checkpoint(
    rewind_to_prefill: bool,
    final_len: usize,
    prefill_len: usize,
    tight_pool: bool,
) -> bool {
    if rewind_to_prefill || final_len <= prefill_len {
        return false;
    }
    !tight_pool || final_len.saturating_sub(prefill_len) >= MIN_REPLY_CHECKPOINT_DELTA
}

pub(crate) fn planned_ssd_prefix_tokens(
    store: &HypicStore,
    model_id: &str,
    chunks: &[&[TokenId]],
) -> usize {
    if chunks.len() <= 1 {
        return 0;
    }
    let plan = store.plan(model_id, chunks);
    plan[..plan.len() - 1]
        .iter()
        .zip(chunks.iter())
        .take_while(|(p, _)| p.mode == ChunkReuseMode::ExactPrefixBoundary)
        .map(|(_, c)| c.len())
        .sum()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_hot_delta(
    backend: &MlxBackend,
    model: &Qwen4MoeModel,
    mtp: Option<&MtpDraftModel>,
    dflash: Option<&DFlash2DraftModel>,
    model_id: &str,
    kv_mode: KvQuantMode,
    store: &mut HypicStore,
    mut hot: HotSession,
    chunk_refs: &[&[TokenId]],
    total_tokens: usize,
    matched: usize,
    reserve_total: usize,
    hot_rewind_tokens: usize,
    cache_mode: &'static str,
    diverged_at: Option<usize>,
) -> Result<PrefillRun, EngineError> {
    if hot.dflash_ring.is_none()
        && let Some(df) = dflash
    {
        let mut ring = df.new_ring();
        ring.advance_skipped_prefix(matched);
        hot.dflash_ring = Some(ring);
    }
    let (logits, last_hidden, recorded) = model.prefill_hot_delta_recording(
        backend,
        model_id,
        chunk_refs,
        matched,
        &mut hot.cache,
        mtp.zip(hot.mtp_state.as_mut()),
        dflash.zip(hot.dflash_ring.as_mut()),
        store,
        kv_mode,
        reserve_total,
    )?;
    Ok(PrefillRun {
        logits,
        last_hidden,
        cache: hot.cache,
        mtp_state: hot.mtp_state,
        dflash_ring: hot.dflash_ring,
        prefix_reused: matched,
        stitched: 0,
        recomputed: total_tokens - matched,
        ssd_hydrated: 0,
        ssd_recorded: recorded,
        ssd_hydrate_ms: 0.0,
        hot_hit: true,
        preserve_existing_hot: false,
        hot_rewind_tokens,
        cache_mode,
        hot_miss_reason: "none",
        diverged_at,
        prior_checkpoints: hot.checkpoints,
    })
}

#[cfg(test)]
mod tests {
    use super::{MIN_REPLY_CHECKPOINT_DELTA, should_capture_reply_checkpoint};

    #[test]
    fn reply_capture_guard_skips_short_reply_under_tight_budget() {
        assert!(!should_capture_reply_checkpoint(
            true, 25_000, 24_747, false
        ));
        assert!(!should_capture_reply_checkpoint(
            false, 24_747, 24_747, false
        ));
        // Short reply (< 512 tokens) under tight pool budget is skipped to protect earlier recovery checkpoints.
        assert!(!should_capture_reply_checkpoint(
            false,
            24_747 + MIN_REPLY_CHECKPOINT_DELTA - 1,
            24_747,
            true
        ));
        // Long reply (>= 512 tokens) or generous pool budget still captures post-reply checkpoint.
        assert!(should_capture_reply_checkpoint(
            false,
            24_747 + MIN_REPLY_CHECKPOINT_DELTA,
            24_747,
            true
        ));
        assert!(should_capture_reply_checkpoint(
            false, 24_800, 24_747, false
        ));
    }
}
