//! Active tiered Soft/Hard memory reclamation and lazy `VisionTower` OOM / idle lifecycle.

use std::sync::atomic::Ordering;

use oxil_backend::{ByteBudget, ComputeBackend};
use oxil_models::{ResolvedVisionMode, VISION_TOWER_EST_BYTES};

use crate::memory::{
    MemoryPressureLevel, current_phys_footprint, live_headroom_bytes, macos_vm_pressure_level,
    projected_headroom_bytes,
};
use crate::runtime::WorkerRuntime;
use crate::types::EngineError;

/// Compact ceiling threshold (`<= 44 GiB`, ~85% of `52 GiB`, matching `<= 48 GiB` Macs) enabling 4-turn idle ViT eviction.
pub(crate) const COMPACT_CEILING_IDLE_THRESHOLD_BYTES: u64 = 44 * 1024 * 1024 * 1024;

/// Summary of resources released by a single [`reclaim_memory`] pass.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ReclaimStats {
    pub(crate) hypic_ram_freed_bytes: u64,
    pub(crate) hypic_entries_dropped: usize,
    pub(crate) media_entries_cleared: usize,
    pub(crate) vision_evicted: bool,
    pub(crate) checkpoints_trimmed: usize,
    pub(crate) lru_slots_evicted: usize,
    pub(crate) all_slots_evicted: usize,
    pub(crate) gpu_after: ByteBudget,
    pub(crate) phys_after: ByteBudget,
}

impl ReclaimStats {
    fn freed_anything(&self) -> bool {
        self.hypic_ram_freed_bytes > 0
            || self.hypic_entries_dropped > 0
            || self.media_entries_cleared > 0
            || self.vision_evicted
            || self.checkpoints_trimmed > 0
            || self.lru_slots_evicted > 0
            || self.all_slots_evicted > 0
    }
}

pub(crate) fn measure_and_publish(rt: &WorkerRuntime) -> (ByteBudget, ByteBudget) {
    let gpu = rt.backend.memory_stats().active;
    let phys = current_phys_footprint();
    rt.gpu_active_bytes.store(gpu.as_bytes(), Ordering::Relaxed);
    (gpu, phys)
}

/// Minimum GPU working set (`4 GiB`, covering 8+ GB Macs) above which Soft reclamation also
/// enforces Metal's 85% working-set residency ceiling (`14.45 GiB` on 24 GB, `40.8 GiB` on 64 GB)
/// so wired GPU usage cannot sit in the dead zone between Metal's residency cap and `MemoryGuard`.
const RESIDENCY_SOFT_MIN_WS_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Minimum cache headroom preserved above post-boot resident weights so a 48 GB Mac running a
/// 34+ GB 6-bit model never thrashes HYPIC/checkpoints on every turn when weights exceed `85% ws`.
const RESIDENCY_MIN_CACHE_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Pure effective Soft ceiling calculation clamping BOTH `guard_soft` and `residency_soft` to at
/// least `base_floor = min(base_gpu_bytes + 2 GiB, hard_ceiling)` so `--memory-ceiling-gib 40` on
/// a `34+ GiB` model preserves >= 2 GiB cache headroom instead of reclaiming on every turn.
#[must_use]
fn compute_effective_soft_ceiling_bytes(
    ceiling_bytes: u64,
    guard_soft: u64,
    base_gpu_bytes: u64,
    ws_bytes: u64,
) -> u64 {
    if ceiling_bytes == 0 {
        return u64::MAX;
    }
    let hard_ceiling =
        u64::try_from((u128::from(ceiling_bytes) * 95) / 100).unwrap_or(ceiling_bytes);
    let base_floor = base_gpu_bytes
        .saturating_add(RESIDENCY_MIN_CACHE_HEADROOM_BYTES)
        .min(hard_ceiling);
    let eff_guard_soft = guard_soft.max(base_floor);
    if ws_bytes >= RESIDENCY_SOFT_MIN_WS_BYTES {
        let residency_soft = (ws_bytes / 100).saturating_mul(85);
        eff_guard_soft.min(residency_soft.max(base_floor))
    } else {
        eff_guard_soft
    }
}

/// Returns the effective Soft memory ceiling in bytes (`u64::MAX` when memory guard is disabled).
#[must_use]
pub(crate) fn effective_soft_ceiling_bytes(rt: &WorkerRuntime) -> u64 {
    compute_effective_soft_ceiling_bytes(
        rt.memory_guard.ceiling().as_bytes(),
        rt.memory_guard.soft_ceiling_bytes(),
        rt.base_gpu_bytes,
        rt.backend.recommended_working_set_bytes().as_bytes(),
    )
}

pub(crate) fn evaluate_reclaim_pressure(
    rt: &WorkerRuntime,
    gpu: ByteBudget,
    phys: ByteBudget,
    headroom_bytes: u64,
) -> MemoryPressureLevel {
    if rt.memory_guard.ceiling().as_bytes() == 0 {
        return MemoryPressureLevel::Ok;
    }
    let base = eval_with_headroom(rt, gpu, phys, headroom_bytes);
    if base == MemoryPressureLevel::Hard {
        return MemoryPressureLevel::Hard;
    }
    let eff_soft = effective_soft_ceiling_bytes(rt);
    let projected = gpu
        .as_bytes()
        .max(phys.as_bytes())
        .saturating_add(headroom_bytes);
    if projected > eff_soft {
        return MemoryPressureLevel::Soft;
    }
    // Preserve macOS kernel VM warning escalation (`level >= 2`) and live peer-VM RAM headroom
    // exhaustion without false-triggering Soft inside the clamped `[guard_soft .. base_floor]`
    // cache headroom band on 34+ GiB models.
    let live_headroom = rt.memory_guard.headroom_pressure(projected_headroom_bytes(
        live_headroom_bytes(),
        headroom_bytes,
    ));
    if base == MemoryPressureLevel::Soft
        && (macos_vm_pressure_level() >= 2 || live_headroom != MemoryPressureLevel::Ok)
    {
        return MemoryPressureLevel::Soft;
    }
    MemoryPressureLevel::Ok
}

/// Guard evaluation as if `headroom_bytes` were already allocated, both from OXIL's footprint
/// and from live free RAM, so reclamation runs before macOS has to swap.
fn eval_with_headroom(
    rt: &WorkerRuntime,
    gpu: ByteBudget,
    phys: ByteBudget,
    headroom_bytes: u64,
) -> MemoryPressureLevel {
    let (gpu, phys) = if headroom_bytes == 0 {
        (gpu, phys)
    } else {
        let projected = ByteBudget(
            gpu.as_bytes()
                .max(phys.as_bytes())
                .saturating_add(headroom_bytes),
        );
        (projected, projected)
    };
    rt.memory_guard.evaluate_with_headroom(
        gpu,
        phys,
        macos_vm_pressure_level(),
        projected_headroom_bytes(live_headroom_bytes(), headroom_bytes),
    )
}

fn finish_reclaim(rt: &WorkerRuntime, hard: bool, mut stats: ReclaimStats) -> ReclaimStats {
    let (gpu, phys) = measure_and_publish(rt);
    stats.gpu_after = gpu;
    stats.phys_after = phys;
    if stats.freed_anything() {
        tracing::info!(
            hard,
            hypic_ram_mib = stats.hypic_ram_freed_bytes / (1024 * 1024),
            media_cleared = stats.media_entries_cleared,
            vision_evicted = stats.vision_evicted,
            checkpoints_trimmed = stats.checkpoints_trimmed,
            slots_evicted = stats.lru_slots_evicted + stats.all_slots_evicted,
            gpu_active_mib = gpu.as_bytes() / (1024 * 1024),
            phys_footprint_mib = phys.as_bytes() / (1024 * 1024),
            "memory reclamation released cached GPU state"
        );
    }
    stats
}

/// Runs tiered memory reclamation in ascending disruption order, stopping as soon as
/// `max(gpu_active, phys_footprint) + headroom_bytes` drops below the soft watermark (`< 85%`).
///
/// Order:
/// 0. Drain completed `NVMe` write handles + flush MLX Metal allocator cache (`0` eviction loss);
///    exit immediately if already `Ok` so warm caches are never wiped unnecessarily.
/// 1. Evict RAM-resident `HYPIC` chunks (`preserve SSD matcher` when tiered).
/// 2. Clear cached `ViT` visual spans (`MediaCache`) when `!preserve_vision`.
/// 3. Evict lazily loaded `Qwen4VisionTower` (`~893 MB`) when `!preserve_vision` and not `Eager`.
/// 4. Evict idle LRU `HotSession` slots (and older intermediate checkpoints) BEFORE trimming
///    MRU checkpoints while protecting the active MRU conversation.
/// 5. Trim excess checkpoints while preserving the active MRU slot's latest rewind checkpoint
///    (`c.token_len < live_len`) under `Soft` pressure.
/// 6. (`hard` only) Drop MRU's protected rewind checkpoint first, then last-resort eviction of
///    the final MRU slot if projected usage is still `Hard`.
pub(crate) fn reclaim_memory(
    rt: &mut WorkerRuntime,
    hard: bool,
    preserve_vision: bool,
    headroom_bytes: u64,
) -> ReclaimStats {
    let mut stats = ReclaimStats::default();
    let is_ok = |rt: &WorkerRuntime| {
        let (gpu, phys) = measure_and_publish(rt);
        evaluate_reclaim_pressure(rt, gpu, phys, headroom_bytes) == MemoryPressureLevel::Ok
    };

    // Steps 0 & 1 always run non-destructively under kernel Warn/Critical; for destructive
    // Steps 2..5 (VisionTower / HotSession / HotRewind), stop as soon as OXIL's own footprint
    // drops below its effective soft watermark so macOS Yellow hysteresis never wipes caches twice.
    let is_footprint_ok = |rt: &WorkerRuntime| {
        let (gpu, phys) = measure_and_publish(rt);
        let projected = gpu
            .as_bytes()
            .max(phys.as_bytes())
            .saturating_add(headroom_bytes);
        let eff_soft = effective_soft_ceiling_bytes(rt);
        rt.memory_guard
            .evaluate_footprint_only(ByteBudget(projected), ByteBudget(projected))
            != MemoryPressureLevel::Hard
            && projected <= eff_soft
            && rt.memory_guard.headroom_pressure(projected_headroom_bytes(
                live_headroom_bytes(),
                headroom_bytes,
            )) == MemoryPressureLevel::Ok
    };

    // Step 0: drain completed SSD handles, release transient Metal 4 residency sets so evicted or
    // recycled MLX buffers are never left dangling in a committed residency set, and flush cache.
    oxil_backend::oxil_metal::clear_transient_residency();
    let drained_ssd = rt.store.drain_completed_ssd_writes();
    stats.hypic_entries_dropped = drained_ssd;
    rt.backend.clear_cache();
    if is_ok(rt) {
        return finish_reclaim(rt, hard, stats);
    }

    // Step 1: evict RAM-tier HYPIC chunks (retaining SSD matcher index when tiered).
    let hypic_before = rt.store.total_bytes();
    let dropped_hypic = rt.store.evict_ram_for_pressure();
    stats.hypic_entries_dropped += dropped_hypic;
    stats.hypic_ram_freed_bytes = hypic_before.saturating_sub(rt.store.total_bytes());
    if dropped_hypic > 0 || stats.hypic_ram_freed_bytes > 0 {
        rt.backend.clear_cache();
    }
    if is_footprint_ok(rt) {
        return finish_reclaim(rt, hard, stats);
    }

    // Step 2: drop encoded visual embeddings unless an active multimodal request needs them.
    if !preserve_vision {
        stats.media_entries_cleared = rt.media_cache.clear();
        if stats.media_entries_cleared > 0 {
            rt.backend.clear_cache();
            if is_footprint_ok(rt) {
                return finish_reclaim(rt, hard, stats);
            }
        }
    }

    // Step 3: evict lazy VisionTower (~893 MB BF16) unless pinned Eager or needed right now.
    if !preserve_vision
        && rt.vision_mode != Some(ResolvedVisionMode::Eager)
        && rt.model.evict_vision_tower(&rt.backend)
    {
        rt.vision_resident.store(false, Ordering::Release);
        rt.text_turns_since_vision = 0;
        stats.vision_evicted = true;
        if is_footprint_ok(rt) {
            return finish_reclaim(rt, hard, stats);
        }
    }

    // Step 4: evict idle LRU hot sessions BEFORE trimming MRU rewind checkpoints.
    while rt.hot_pool.slot_count_live() > 1 {
        let (evicted, trimmed) = rt.hot_pool.evict_cheaper_idle_or_trim(false);
        if evicted == 0 && trimmed == 0 {
            break;
        }
        stats.lru_slots_evicted += evicted;
        stats.checkpoints_trimmed += trimmed;
        rt.backend.clear_cache();
        if is_footprint_ok(rt) {
            return finish_reclaim(rt, hard, stats);
        }
    }

    // Step 5: trim excess checkpoints while preserving the active MRU slot's latest rewind
    // checkpoint (`c.token_len < live_len`) unless at `Hard` / `Critical` pressure.
    let soft_trimmed = rt.hot_pool.trim_checkpoints(false);
    stats.checkpoints_trimmed += soft_trimmed;
    if soft_trimmed > 0 {
        rt.backend.clear_cache();
        if is_footprint_ok(rt) {
            return finish_reclaim(rt, hard, stats);
        }
    }

    // Step 6: Hard-only last resort — drop MRU's protected rewind checkpoint first, then evict
    // the final hot slot if projected usage is still >= Hard.
    let (gpu, phys) = measure_and_publish(rt);
    if hard && eval_with_headroom(rt, gpu, phys, headroom_bytes) == MemoryPressureLevel::Hard {
        if !preserve_vision
            && rt.vision_mode != Some(ResolvedVisionMode::Eager)
            && rt.model.evict_vision_tower(&rt.backend)
        {
            rt.vision_resident.store(false, Ordering::Release);
            rt.text_turns_since_vision = 0;
            stats.vision_evicted = true;
            let (gpu2, phys2) = measure_and_publish(rt);
            if eval_with_headroom(rt, gpu2, phys2, headroom_bytes) != MemoryPressureLevel::Hard {
                return finish_reclaim(rt, hard, stats);
            }
        }
        let hard_trimmed = rt.hot_pool.trim_checkpoints(true);
        if hard_trimmed > 0 {
            stats.checkpoints_trimmed += hard_trimmed;
            rt.backend.clear_cache();
            let (gpu2, phys2) = measure_and_publish(rt);
            if eval_with_headroom(rt, gpu2, phys2, headroom_bytes) != MemoryPressureLevel::Hard {
                return finish_reclaim(rt, hard, stats);
            }
        }
        stats.all_slots_evicted = rt.hot_pool.evict_all();
        if stats.all_slots_evicted > 0 {
            rt.backend.clear_cache();
        }
    }

    finish_reclaim(rt, hard, stats)
}

/// Ensures there is enough unified-memory headroom to load `Qwen4VisionTower` (`~940 MiB`)
/// without tripping macOS Jetsam; reclaims caches against projected (`observed + ViT`) memory.
pub(crate) fn guard_before_vision_load(rt: &mut WorkerRuntime) -> Result<(), EngineError> {
    let ceiling = rt.memory_guard.ceiling().as_bytes();
    if ceiling == 0 {
        return Ok(());
    }
    let (gpu, phys) = measure_and_publish(rt);
    if evaluate_reclaim_pressure(rt, gpu, phys, VISION_TOWER_EST_BYTES) == MemoryPressureLevel::Ok {
        return Ok(());
    }
    let stats = reclaim_memory(rt, true, false, VISION_TOWER_EST_BYTES);
    let observed_after = stats.gpu_after.as_bytes().max(stats.phys_after.as_bytes());
    let projected_after = observed_after.saturating_add(VISION_TOWER_EST_BYTES);
    if projected_after > ceiling {
        return Err(EngineError::MemoryPressure {
            observed: ByteBudget(projected_after),
            ceiling: ByteBudget(ceiling),
            retry_after_secs: rt.memory_guard.retry_after_secs(),
        });
    }
    Ok(())
}

/// Immediately evicts a lazily loaded `VisionTower` right after encoding visual embeddings if
/// memory is already under pressure, preventing `ViT + LLM prefill activations` overlap on tight Macs.
pub(crate) fn evict_vision_if_tight_after_encode(rt: &mut WorkerRuntime) {
    if rt.vision_mode == Some(ResolvedVisionMode::Eager) || !rt.model.vision_resident() {
        return;
    }
    let (gpu, phys) = measure_and_publish(rt);
    if evaluate_reclaim_pressure(rt, gpu, phys, 0) != MemoryPressureLevel::Ok
        && rt.model.evict_vision_tower(&rt.backend)
    {
        rt.vision_resident.store(false, Ordering::Release);
        rt.text_turns_since_vision = 0;
        let _ = measure_and_publish(rt);
        tracing::info!(
            "evicted lazy VisionTower right after media encode to preserve prefill headroom"
        );
    }
}

/// Updates post-turn idle vision eviction counter and releases stale GPU memory / NVMe handles.
pub(crate) fn finish_turn_housekeeping(
    rt: &mut WorkerRuntime,
    turn_had_media: bool,
    turn_completed: bool,
) {
    let _ = rt.store.drain_completed_ssd_writes();

    if turn_had_media {
        rt.text_turns_since_vision = 0;
    } else if turn_completed
        && rt.model.vision_resident()
        && rt.vision_mode != Some(ResolvedVisionMode::Eager)
        && let Some(limit) = rt.vision_idle_turns
    {
        rt.text_turns_since_vision = rt.text_turns_since_vision.saturating_add(1);
        if rt.text_turns_since_vision >= limit && rt.model.evict_vision_tower(&rt.backend) {
            rt.vision_resident.store(false, Ordering::Release);
            rt.text_turns_since_vision = 0;
            tracing::info!(
                idle_turns = limit,
                "evicted idle lazy VisionTower (~893 MB freed)"
            );
        }
    }

    rt.backend.clear_cache();
    let (gpu, phys) = measure_and_publish(rt);
    let level = evaluate_reclaim_pressure(rt, gpu, phys, 0);
    let _ = rt.reclaim_pending.swap(false, Ordering::AcqRel);
    if level != MemoryPressureLevel::Ok {
        let _ = reclaim_memory(rt, level == MemoryPressureLevel::Hard, false, 0);
    }
}

/// Checks unified memory pressure mid-prefill: evicts HYPIC RAM and flushes MLX cache on `Soft`,
/// and aborts cleanly with [`EngineError::MemoryPressure`] if `Hard` persists after SSD drain.
pub(crate) fn check_mid_prefill_pressure(rt: &mut WorkerRuntime) -> Result<(), EngineError> {
    let (gpu, phys) = measure_and_publish(rt);
    if rt.memory_guard.evaluate(gpu, phys) == MemoryPressureLevel::Ok {
        return Ok(());
    }
    if rt.store.has_ssd_tier() {
        let _ = rt.store.evict_ram_to_budget(0);
    } else {
        let _ = rt.store.evict_ram_for_pressure();
    }
    rt.backend.clear_cache();
    let (mut gpu2, mut phys2) = measure_and_publish(rt);
    if rt.memory_guard.evaluate(gpu2, phys2) == MemoryPressureLevel::Hard && rt.store.has_ssd_tier()
    {
        let _ = rt.store.flush_ssd();
        let _ = rt.store.evict_ram_to_budget(0);
        rt.backend.clear_cache();
        (gpu2, phys2) = measure_and_publish(rt);
    }
    if rt.memory_guard.evaluate(gpu2, phys2) == MemoryPressureLevel::Hard {
        return Err(EngineError::MemoryPressure {
            observed: ByteBudget(gpu2.as_bytes().max(phys2.as_bytes())),
            ceiling: rt.memory_guard.ceiling(),
            retry_after_secs: rt.memory_guard.retry_after_secs(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};

    use oxil_models::{MediaExpansion, MediaKind};

    use super::compute_effective_soft_ceiling_bytes;
    use crate::media_cache::MediaCache;

    #[test]
    fn guard_soft_clamps_to_base_floor_capped_at_hard_ceiling() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        // `--memory-ceiling-gib 40` on a 48 GB Mac (ws=36 GiB) running a 34.5 GiB model:
        // guard_soft = 34.0 GiB, hard_ceiling = 38.0 GiB, base_floor = 36.5 GiB -> eff_soft = 36.5 GiB.
        let eff = compute_effective_soft_ceiling_bytes(
            40 * GIB,
            34 * GIB,
            34 * GIB + 512 * MIB,
            36 * GIB,
        );
        assert_eq!(eff, 36 * GIB + 512 * MIB);

        // When base_gpu_bytes + 2 GiB exceeds hard_ceiling (38 GiB), clamp at hard_ceiling.
        let capped = compute_effective_soft_ceiling_bytes(40 * GIB, 34 * GIB, 37 * GIB, 36 * GIB);
        assert_eq!(capped, 38 * GIB);

        // When weights are small (20 GiB), residency_soft (30.6 GiB) still governs.
        let small = compute_effective_soft_ceiling_bytes(40 * GIB, 34 * GIB, 20 * GIB, 36 * GIB);
        assert_eq!(small, (36 * GIB / 100) * 85);
    }

    #[test]
    fn media_cache_clear_releases_entries_and_shared_predecode_keys() {
        let shared_keys = Arc::new(Mutex::new(HashSet::new()));
        let mut cache = MediaCache::new(Arc::clone(&shared_keys));
        let key = [7u8; 32];
        cache.insert_for_test(
            key,
            MediaExpansion {
                kind: MediaKind::Image,
                frame_tokens: 4,
                frame_timestamps: Vec::new(),
            },
        );
        assert!(
            shared_keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains(&key)
        );
        assert_eq!(cache.clear(), 1);
        assert!(
            shared_keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
        );
        assert_eq!(cache.clear(), 0);
    }
}
