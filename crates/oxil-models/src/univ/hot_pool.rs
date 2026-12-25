//! Universal `HotSessionPool` types, RAM-scaled defaults, RAII Metal slot guard, and pure
//! prefix routing planner (`HotLive`, `HotEscRewind`, `HotFork`, `ParkedSide`, `Cold`).

use std::sync::Arc;

use crate::ModelError;
use crate::univ::solo::UnivDecodeState;
use crate::univ::{UniversalGenOutcome, UniversalModel};

/// Hard maximum concurrent streams supported by `oxil_metal_univ_forward_batch`.
pub const UNIV_MAX_BATCH_STREAMS: usize = 32;

pub(crate) const EPHEMERAL_SIDE_MAX_TOKENS: usize = 2_048;
pub(crate) const PROTECTED_HOT_MIN_TOKENS: usize = 2_048;
pub(crate) const FORK_MIN_DISCARDED_TOKENS: usize = 4_096;
pub(crate) const FORK_MIN_SHARED_PREFIX: usize = 64;

/// Computes the default RAM-safe continuous batch concurrency (`1..=32`) for Universal models.
#[must_use]
pub const fn default_univ_max_batch_size(phys_ram_bytes: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    if phys_ram_bytes >= 96 * GIB {
        32
    } else if phys_ram_bytes >= 60 * GIB {
        16
    } else if phys_ram_bytes >= 44 * GIB {
        12
    } else if phys_ram_bytes >= 29 * GIB {
        8
    } else {
        4
    }
}

/// Computes the default number of persistent `HotSessionPool` RAM slots (`2..=4`).
#[must_use]
pub const fn default_univ_hot_slots(phys_ram_bytes: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    if phys_ram_bytes > 40 * GIB {
        4
    } else if phys_ram_bytes > 28 * GIB {
        3
    } else {
        2
    }
}

/// Computes the default unified RAM budget for persistent Universal `HotSessionPool` KV caches
/// (`15%` of physical RAM, clamped to `[2 GiB .. 32 GiB]`).
#[must_use]
pub const fn default_univ_hot_pool_bytes(phys_ram_bytes: u64) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    let pct = (phys_ram_bytes / 100).saturating_mul(15);
    if pct < 2 * GIB {
        2 * GIB
    } else if pct > 32 * GIB {
        32 * GIB
    } else {
        pct
    }
}

/// Configuration for [`crate::univ::UnivSessionManager`]'s multi-slot `HotSessionPool`.
#[derive(Debug, Clone, Copy)]
pub struct UnivHotPoolConfig {
    /// Maximum persistent hot session slots kept in RAM (`1..=4`).
    pub max_slots: usize,
    /// Soft KV byte budget across persistent slots (always retains at least 1 active slot).
    pub max_pool_bytes: u64,
}

impl UnivHotPoolConfig {
    /// Builds RAM-scaled defaults from physical unified memory bytes.
    #[must_use]
    pub const fn for_ram(phys_ram_bytes: u64) -> Self {
        Self {
            max_slots: default_univ_hot_slots(phys_ram_bytes),
            max_pool_bytes: default_univ_hot_pool_bytes(phys_ram_bytes),
        }
    }
}

/// Cache routing outcome recorded per Universal turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnivCacheMode {
    /// Exact live prefix continuation (`Turn 2+` in same session).
    HotLive,
    /// In-place `Esc` rewind to a matching prefix (`discarded <= 4K`).
    HotEscRewind,
    /// Cloned shared prefix (`< 1 ms`) into an isolated slot for a branching sub-agent.
    HotFork,
    /// Short ephemeral side-call routed to dedicated parked slot so main sessions stay hot.
    ParkedSide,
    /// Cold prefill on a fresh or LRU-evicted slot.
    Cold,
}

/// Lock-free `HotSessionPool` snapshot exposed on `/health`.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnivPoolStats {
    /// Live persistent hot session slots currently held in RAM.
    pub hot_slots: usize,
    /// Maximum configured persistent hot slots.
    pub max_slots: usize,
    /// Whether the dedicated ephemeral `parked_side` slot is allocated.
    pub parked_side_active: bool,
    /// Total live KV + DFlash ring bytes across all Metal slots.
    pub total_kv_bytes: u64,
}

/// Owned RAII guard for an isolated Universal Metal 4 slot (`slot_id >= 1`).
///
/// Automatically invokes `slot_destroy(slot_id)` on `Drop`, immediately freeing Metal KV buffers
/// back to unified memory unless ownership is transferred to [`crate::univ::UnivSessionManager`]
/// via [`Self::into_raw_slot_id`].
pub struct UnivBatchSlotGuard {
    model: Arc<UniversalModel>,
    slot_id: u32,
    released: bool,
}

impl UnivBatchSlotGuard {
    /// Allocates a new isolated Metal 4 slot (`slot_id >= 1`).
    pub fn create(
        model: Arc<UniversalModel>,
        initial_kv_cap: u32,
        with_dflash: bool,
    ) -> Result<Self, ModelError> {
        let cap = initial_kv_cap.clamp(256, 1_048_576);
        let slot_id = model
            .engine()
            .slot_create(cap, with_dflash)
            .map_err(metal_err)?;
        Ok(Self {
            model,
            slot_id,
            released: false,
        })
    }

    /// Wraps an already-allocated non-zero `slot_id` into an RAII guard.
    #[must_use]
    pub const fn from_raw(model: Arc<UniversalModel>, slot_id: u32) -> Self {
        Self {
            model,
            slot_id,
            released: false,
        }
    }

    /// Transfers ownership of the underlying `slot_id` without destroying it on `Drop`.
    #[must_use]
    pub fn into_raw_slot_id(mut self) -> u32 {
        self.released = true;
        self.slot_id
    }

    /// Underlying Metal 4 `slot_id`.
    #[must_use]
    pub const fn slot_id(&self) -> u32 {
        self.slot_id
    }

    /// Current committed KV position in this slot.
    pub fn kv_pos(&self) -> Result<u32, ModelError> {
        self.model
            .engine()
            .slot_kv_pos(self.slot_id)
            .map_err(metal_err)
    }

    /// Current live unified RAM bytes owned by this slot.
    #[must_use]
    pub fn mem_bytes(&self) -> u64 {
        self.model
            .engine()
            .slot_mem_bytes(self.slot_id)
            .unwrap_or(0)
    }
}

impl Drop for UnivBatchSlotGuard {
    fn drop(&mut self) {
        if !self.released && self.slot_id != 0 {
            let _ = self.model.engine().slot_destroy(self.slot_id);
        }
    }
}

/// Prepared isolated batch slot ready to join lockstep `forward_batch_step`.
pub struct UnivPreparedBatchSlot {
    /// Owned RAII slot guard holding exact prefilled KV state.
    pub slot: UnivBatchSlotGuard,
    /// Greedy argmax next token produced at prompt end.
    pub first_argmax: u32,
    /// Optional FP32 logits (`vocab_size`) when `need_logits == true`.
    pub first_logits: Vec<f32>,
    /// Prompt tokens reused via `HotFork`.
    pub reused_tokens: usize,
    /// Prefill wall latency in milliseconds.
    pub prefill_ms: f64,
    /// Whether this request was classified as an ephemeral side-call.
    pub is_parked_side: bool,
}

/// Result of a yieldable solo (`B = 1`) generation on [`crate::univ::UnivSessionManager`].
pub enum UnivYieldOutcome {
    /// Request completed cleanly inside the zero-regression `B = 1` `HotSessionPool` + `DFlash2` loop.
    Completed {
        /// Final completion outcome & telemetry.
        outcome: UniversalGenOutcome,
        /// Cache route taken.
        cache_mode: UnivCacheMode,
    },
    /// Request yielded cleanly at a committed step boundary and transferred its live Metal slot +
    /// exact decode state so `B >= 2` continuous batching can continue with zero dropped tokens.
    Yielded {
        /// Owned Metal slot containing exact `[prompt_ids, committed_tokens]` KV state.
        batch_slot: UnivBatchSlotGuard,
        /// Live UTF-8, `GlimmerStreamRouter`, RNG, `seen_tokens`, and token state.
        state: UnivDecodeState,
        /// Whether this stream originated as an ephemeral side-call.
        is_parked_side: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnivRoutePlan {
    HotLive {
        slot_idx: usize,
        matched_len: usize,
    },
    HotEscRewind {
        slot_idx: usize,
        matched_len: usize,
        discarded: usize,
    },
    HotFork {
        src_slot_idx: usize,
        matched_len: usize,
    },
    ParkedSide,
    Cold,
}

/// Checks whether rewinding/cloning a slot from `src_len` back to `keep_len` stays within
/// sliding-window ring slack (so zero wrapped entries are read).
#[must_use]
pub(crate) const fn is_sliding_rewind_safe(
    src_len: usize,
    keep_len: usize,
    sliding_rewind_limit: Option<(usize, usize)>,
) -> bool {
    let Some((slide_cap, slide_margin)) = sliding_rewind_limit else {
        return true;
    };
    let discarded = src_len.saturating_sub(keep_len);
    !(src_len > slide_cap && discarded > slide_margin)
}

/// Pure routing decision function over live `HotSessionPool` slot token histories.
pub(crate) fn decide_univ_route(
    prompt: &[u32],
    slot_tokens: &[&[u32]],
    max_slots: usize,
    sliding_rewind_limit: Option<(usize, usize)>,
) -> UnivRoutePlan {
    let plen = prompt.len();
    if plen == 0 {
        return UnivRoutePlan::Cold;
    }

    // 1. Exact HotLive continuation (`slen < plen`, longest match wins).
    let mut best_live: Option<(usize, usize)> = None;
    for (idx, toks) in slot_tokens.iter().enumerate() {
        let slen = toks.len();
        if slen > 0
            && slen < plen
            && prompt[..slen] == **toks
            && best_live.is_none_or(|(_, b)| slen > b)
        {
            best_live = Some((idx, slen));
        }
    }
    if let Some((slot_idx, matched_len)) = best_live {
        return UnivRoutePlan::HotLive {
            slot_idx,
            matched_len,
        };
    }

    // 2. Longest common prefix for in-place Esc rewind or non-destructive sub-agent HotFork.
    let mut best_lcp: Option<(usize, usize, usize)> = None;
    for (idx, toks) in slot_tokens.iter().enumerate() {
        let slen = toks.len();
        let lcp = longest_common_prefix(toks, prompt).min(plen.saturating_sub(1));
        if lcp < FORK_MIN_SHARED_PREFIX {
            continue;
        }
        if !is_sliding_rewind_safe(slen, lcp, sliding_rewind_limit) {
            continue;
        }
        let discarded = slen.saturating_sub(lcp);
        let better = match best_lcp {
            None => true,
            Some((_, blcp, bdisc)) => lcp > blcp || (lcp == blcp && discarded < bdisc),
        };
        if better {
            best_lcp = Some((idx, lcp, discarded));
        }
    }
    if let Some((slot_idx, matched_len, discarded)) = best_lcp {
        if discarded > FORK_MIN_DISCARDED_TOKENS && slot_tokens.len() < max_slots {
            return UnivRoutePlan::HotFork {
                src_slot_idx: slot_idx,
                matched_len,
            };
        }
        return UnivRoutePlan::HotEscRewind {
            slot_idx,
            matched_len,
            discarded,
        };
    }

    // 3. Protect long coding sessions (`>= 2K`) from short ephemeral side-calls (`<= 2K`).
    let has_protected = slot_tokens
        .iter()
        .any(|t| t.len() >= PROTECTED_HOT_MIN_TOKENS);
    if has_protected && plen <= EPHEMERAL_SIDE_MAX_TOKENS {
        return UnivRoutePlan::ParkedSide;
    }

    UnivRoutePlan::Cold
}

/// Eviction victim choice for Universal `HotSessionPool` under RAM or slot pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnivEvictChoice {
    /// Always release the ephemeral `parked_side_slot` before touching persistent `hot_slots`.
    ParkedSide,
    /// Evict persistent `hot_slots[idx]`.
    HotSlot(usize),
}

/// Selects the lowest-cost Universal eviction victim:
/// 1. Always drops `parked_side_slot` FIRST before evicting any persistent `hot_slots` entry.
/// 2. Otherwise delegates to [`select_cost_aware_hot_victim`].
#[must_use]
pub(crate) fn select_univ_eviction_victim(
    has_parked_side: bool,
    slots: &[(u32, usize, u64)],
    protected_slot_id: Option<u32>,
) -> Option<UnivEvictChoice> {
    if has_parked_side {
        return Some(UnivEvictChoice::ParkedSide);
    }
    select_cost_aware_hot_victim(slots, protected_slot_id).map(UnivEvictChoice::HotSlot)
}

/// Cost-aware persistent slot victim picker: if the oldest LRU slot is a large protected session
/// (`>= PROTECTED_HOT_MIN_TOKENS`), prefers evicting any strictly cheaper idle slot
/// (`slot.tokens * 2 <= oldest.tokens`) before discarding the large session.
#[must_use]
pub(crate) fn select_cost_aware_hot_victim(
    slots: &[(u32, usize, u64)],
    protected_slot_id: Option<u32>,
) -> Option<usize> {
    let (oldest_idx, &(_, oldest_len, _)) = slots
        .iter()
        .enumerate()
        .filter(|(_, (sid, _, _))| Some(*sid) != protected_slot_id)
        .min_by_key(|(_, (_, _, tick))| *tick)?;
    if oldest_len >= PROTECTED_HOT_MIN_TOKENS
        && let Some((cheaper_idx, _)) = slots
            .iter()
            .enumerate()
            .filter(|&(i, &(sid, len, _))| {
                i != oldest_idx
                    && Some(sid) != protected_slot_id
                    && len.saturating_mul(2) <= oldest_len
            })
            .min_by_key(|(_, (_, len, tick))| (*len, *tick))
    {
        return Some(cheaper_idx);
    }
    Some(oldest_idx)
}

#[must_use]
pub(crate) fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[allow(clippy::needless_pass_by_value)]
pub(crate) fn metal_err(e: oxil_metal::MetalError) -> ModelError {
    ModelError::InvalidShape(e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glimmer_edit_must_retain_the_whole_attention_window() {
        let ring = Some((4096, 2048));
        assert!(!is_sliding_rewind_safe(7872, 138, ring));
        assert!(is_sliding_rewind_safe(7872, 5824, ring));
        assert!(!is_sliding_rewind_safe(7872, 5823, ring));
        assert!(is_sliding_rewind_safe(4096, 138, ring));
    }

    #[test]
    fn route_planner_covers_live_rewind_fork_parked_and_cold() {
        let base: Vec<u32> = (0..10_000).collect();
        let views = vec![base.as_slice()];

        let mut turn2 = base.clone();
        turn2.extend(10_000..10_050);
        assert_eq!(
            decide_univ_route(&turn2, &views, 4, None),
            UnivRoutePlan::HotLive {
                slot_idx: 0,
                matched_len: 10_000,
            }
        );

        let mut esc_edit = base[..9_500].to_vec();
        esc_edit.extend(99_000..99_050);
        assert_eq!(
            decide_univ_route(&esc_edit, &views, 4, None),
            UnivRoutePlan::HotEscRewind {
                slot_idx: 0,
                matched_len: 9_500,
                discarded: 500,
            }
        );

        let mut forked = base[..4_096].to_vec();
        forked.extend(88_000..88_100);
        assert_eq!(
            decide_univ_route(&forked, &views, 4, None),
            UnivRoutePlan::HotFork {
                src_slot_idx: 0,
                matched_len: 4_096,
            }
        );

        assert_eq!(
            decide_univ_route(&forked, &views, 4, Some((8_192, 4_096))),
            UnivRoutePlan::Cold
        );

        let title_call: Vec<u32> = (50_000..50_300).collect();
        assert_eq!(
            decide_univ_route(&title_call, &views, 4, None),
            UnivRoutePlan::ParkedSide
        );

        let new_repo: Vec<u32> = (70_000..74_000).collect();
        assert_eq!(
            decide_univ_route(&new_repo, &views, 4, None),
            UnivRoutePlan::Cold
        );
    }

    #[test]
    fn ram_scaled_univ_batch_and_pool_defaults_cover_all_tiers() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(default_univ_max_batch_size(16 * GIB), 4);
        assert_eq!(default_univ_max_batch_size(24 * GIB), 4);
        assert_eq!(default_univ_max_batch_size(36 * GIB), 8);
        assert_eq!(default_univ_max_batch_size(48 * GIB), 12);
        assert_eq!(default_univ_max_batch_size(64 * GIB), 16);
        assert_eq!(default_univ_max_batch_size(128 * GIB), 32);
        assert_eq!(default_univ_hot_slots(16 * GIB), 2);
        assert_eq!(default_univ_hot_slots(36 * GIB), 3);
        assert_eq!(default_univ_hot_slots(64 * GIB), 4);
    }

    #[test]
    fn eviction_drops_parked_side_first_and_cheaper_idle_before_large_session() {
        // Slot 10: 40K large protected session (oldest tick=1).
        // Slot 11: 4K idle session (newer tick=2, 4K * 2 <= 40K).
        // Slot 12: 30K active protected session (tick=3).
        let slots = [(10u32, 40_000usize, 1u64), (11, 4_000, 2), (12, 30_000, 3)];

        // 1. When `parked_side_slot` exists, it ALWAYS drops first before any `hot_slots` entry.
        assert_eq!(
            select_univ_eviction_victim(true, &slots, Some(12)),
            Some(UnivEvictChoice::ParkedSide)
        );

        // 2. Once `parked_side_slot` is gone, strictly cheaper 4K idle slot (idx 1) drops
        //    BEFORE discarding the 40K large session (idx 0)!
        assert_eq!(
            select_univ_eviction_victim(false, &slots, Some(12)),
            Some(UnivEvictChoice::HotSlot(1))
        );

        // 3. Without a 2x-cheaper idle alternative, falls back to oldest LRU (idx 0).
        let similar = [(10u32, 40_000usize, 1u64), (11, 25_000, 2)];
        assert_eq!(
            select_univ_eviction_victim(false, &similar, None),
            Some(UnivEvictChoice::HotSlot(0))
        );
    }
}
