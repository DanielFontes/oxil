//! Multi-session LRU [`HotSessionPool`] keeping concurrent `OpenCode` sessions or
//! sub-agents hot in RAM simultaneously without cross-session eviction or rewind ping-pong.

use oxil_backend::TokenId;
use oxil_models::KvQuantMode;

use crate::hot_prefill::HotSession;

/// Default maximum concurrent live sessions / sub-agents retained hot in RAM.
pub(crate) const MAX_HOT_SESSIONS: usize = 4;
/// Default maximum rewind checkpoints retained inside each [`HotSession`].
pub(crate) const DEFAULT_HOT_CHECKPOINTS: usize = 4;
/// Default total live KV + indexer + GDN RAM budget across all pooled hot sessions (`6 GiB`).
pub(crate) const MAX_POOL_BYTES: u64 = 6 * 1024 * 1024 * 1024;
/// Side requests at or below this prompt length (e.g., `OpenCode` title calls) stay `parked_side`.
const EPHEMERAL_SIDE_MAX_TOKENS: usize = 2_048;
/// Minimum active hot session length protected from eviction by ephemeral side requests.
const PROTECTED_HOT_MIN_TOKENS: usize = 2_048;
/// Fallback per-session GDN recurrent state footprint when cache tensors are not yet populated.
const GDN_STATE_EST_BYTES: u64 = 72 * 1024 * 1024;
/// Approximate live KV + QSA indexer bytes per token by KV quantization mode.
const fn est_kv_bytes_per_token(kv_mode: KvQuantMode) -> u64 {
    match kv_mode {
        KvQuantMode::TurboQuant4 => 6_400,
        KvQuantMode::Bf16 => 22_528,
    }
}
/// Maximum discarded tokens for an in-place `hot_rewind` when SSD can fork into a free slot.
const MAX_INPLACE_REWIND_FOR_FORK: usize = 4_096;

/// Routing decision made by [`HotSessionPool`] for an incoming prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PoolDecision {
    /// Exact prefix continuation on an existing live slot (`0` rewind).
    HotLive { slot_idx: usize },
    /// In-place rewind to an earlier checkpoint on an existing slot.
    HotRewind {
        slot_idx: usize,
        cp_idx: usize,
        diverged_at: usize,
    },
    /// Miss: run cold / SSD `prefix_restore` / `hypic_stitch` (either `parked_side` or new slot).
    Miss {
        diverged_at: Option<usize>,
        parked_side: bool,
        reason: &'static str,
    },
}

#[derive(Debug, Clone)]
struct SlotSummary<'a> {
    live_len: usize,
    lcp: usize,
    cp_lens: &'a [usize],
}

/// Bounded LRU pool of concurrent [`HotSession`] slots (index `0` = LRU, last = MRU).
pub(crate) struct HotSessionPool {
    slots: Vec<HotSession>,
    max_pool_bytes: u64,
    max_slots: usize,
    max_checkpoints: usize,
    last_active_checkpoints: usize,
}

impl HotSessionPool {
    #[allow(dead_code)]
    pub(crate) const fn new() -> Self {
        Self::with_limits(MAX_POOL_BYTES, MAX_HOT_SESSIONS, DEFAULT_HOT_CHECKPOINTS)
    }

    pub(crate) const fn with_limits(
        max_pool_bytes: u64,
        max_slots: usize,
        max_checkpoints: usize,
    ) -> Self {
        Self {
            slots: Vec::new(),
            max_pool_bytes: if max_pool_bytes == 0 {
                MAX_POOL_BYTES
            } else {
                max_pool_bytes
            },
            max_slots: if max_slots == 0 {
                MAX_HOT_SESSIONS
            } else {
                max_slots
            },
            max_checkpoints: if max_checkpoints == 0 {
                DEFAULT_HOT_CHECKPOINTS
            } else {
                max_checkpoints
            },
            last_active_checkpoints: 0,
        }
    }

    pub(crate) const fn max_checkpoints(&self) -> usize {
        self.max_checkpoints
    }

    #[cfg(test)]
    pub(crate) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn last_active_checkpoints(&self) -> usize {
        self.last_active_checkpoints
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        self.slots.iter().map(HotSession::approx_bytes).sum()
    }

    pub(crate) fn has_free_slot(&self) -> bool {
        self.slots.len() < self.max_slots
    }

    /// Evaluates all live slots against `incoming` and `ssd_prefix_tokens`.
    pub(crate) fn decide(&self, incoming: &[TokenId], ssd_prefix_tokens: usize) -> PoolDecision {
        let cp_vecs: Vec<Vec<usize>> = self
            .slots
            .iter()
            .map(|s| s.checkpoints.iter().map(|c| c.token_len).collect())
            .collect();
        let summaries: Vec<SlotSummary<'_>> = self
            .slots
            .iter()
            .zip(&cp_vecs)
            .map(|(s, cps)| SlotSummary {
                live_len: s.live_tokens.len(),
                lcp: common_prefix_len(&s.live_tokens, incoming),
                cp_lens: cps.as_slice(),
            })
            .collect();
        decide_pool_match(
            &summaries,
            incoming.len(),
            ssd_prefix_tokens,
            self.max_slots,
        )
    }

    /// Removes and returns slot `idx` for active execution.
    pub(crate) fn take_slot(&mut self, idx: usize) -> HotSession {
        self.slots.remove(idx)
    }

    /// Evicts oldest LRU slots before allocating a new session if slot count or RAM budget is full.
    /// Returns `true` if at least one slot was dropped (caller should flush Metal cache).
    pub(crate) fn evict_for_new_slot(
        &mut self,
        incoming_tokens: usize,
        kv_mode: KvQuantMode,
    ) -> bool {
        let incoming_est = (incoming_tokens as u64).saturating_mul(est_kv_bytes_per_token(kv_mode))
            + GDN_STATE_EST_BYTES;
        let mut evicted = false;
        while !self.slots.is_empty()
            && (self.slots.len() >= self.max_slots
                || self.total_bytes().saturating_add(incoming_est) > self.max_pool_bytes)
        {
            self.slots.remove(0);
            evicted = true;
        }
        evicted
    }

    /// Protects the active MRU hot session during a `parked_side` request while still shedding
    /// older LRU slots (or unshared rewind checkpoints) if the pool + ephemeral side request
    /// would exceed `max_pool_bytes`.
    pub(crate) fn evict_lru_for_parked_side(
        &mut self,
        incoming_tokens: usize,
        kv_mode: KvQuantMode,
    ) -> bool {
        let incoming_est = (incoming_tokens as u64).saturating_mul(est_kv_bytes_per_token(kv_mode))
            + GDN_STATE_EST_BYTES;
        let mut freed = false;
        while self.slots.len() > 1
            && self.total_bytes().saturating_add(incoming_est) > self.max_pool_bytes
        {
            self.slots.remove(0);
            freed = true;
        }
        if self.total_bytes().saturating_add(incoming_est) > self.max_pool_bytes
            && self.trim_checkpoints_all() > 0
        {
            freed = true;
        }
        freed
    }

    /// Inserts `session` at the MRU end and enforces slot count + total RAM budget.
    pub(crate) fn push_mru(&mut self, session: HotSession) {
        self.last_active_checkpoints = session.checkpoints.len();
        self.slots.push(session);
        while self.slots.len() > self.max_slots
            || (self.slots.len() > 1 && self.total_bytes() > self.max_pool_bytes)
        {
            self.slots.remove(0);
        }
    }

    /// Drops all unshared rewind checkpoints across every slot, keeping only the zero-copy
    /// trailing checkpoint whose `token_len == live_tokens.len()`.
    ///
    /// Preserves `HotLive` continuity on every slot while immediately releasing `~72 MiB` per
    /// dropped GDN checkpoint under `Soft` / `Hard` memory pressure.
    pub(crate) fn trim_checkpoints_all(&mut self) -> usize {
        let mut dropped = 0usize;
        for slot in &mut self.slots {
            let live_len = slot.live_tokens.len();
            let before = slot.checkpoints.len();
            slot.checkpoints.retain(|c| c.token_len == live_len);
            dropped += before.saturating_sub(slot.checkpoints.len());
        }
        if let Some(mru) = self.slots.last() {
            self.last_active_checkpoints = mru.checkpoints.len();
        }
        dropped
    }

    /// Evicts all older LRU slots while keeping the single MRU active session warm.
    pub(crate) fn evict_lru_keeping_mru(&mut self) -> usize {
        let mut dropped = 0usize;
        while self.slots.len() > 1 {
            self.slots.remove(0);
            dropped += 1;
        }
        dropped
    }

    /// Evicts every resident hot session slot (last-resort `Hard` pressure reclamation).
    pub(crate) fn evict_all(&mut self) -> usize {
        let dropped = self.slots.len();
        self.slots.clear();
        self.last_active_checkpoints = 0;
        dropped
    }
}

impl HotSession {
    pub(crate) fn approx_bytes(&self) -> u64 {
        let gdn_live = self.cache.gdn_nbytes();
        let live_gdn = if gdn_live > 0 {
            gdn_live
        } else {
            GDN_STATE_EST_BYTES
        };
        let mtp_bytes = self
            .mtp_state
            .as_ref()
            .map_or(0, oxil_models::HotMtpState::approx_bytes);
        let df_bytes = self
            .dflash_ring
            .as_ref()
            .map_or(0, oxil_models::DFlashKvRing::nbytes);
        // Trailing checkpoint with `token_len == live_tokens.len()` aliases live tensors (`0` extra
        // GPU bytes); earlier checkpoints hold distinct GDN + DFlash2 state snapshots.
        let unshared_cp_bytes: u64 = self
            .checkpoints
            .iter()
            .filter(|c| c.token_len < self.live_tokens.len())
            .map(|c| {
                c.snap.approx_bytes()
                    + c.mtp_snap
                        .as_ref()
                        .map_or(0, oxil_models::HotMtpSnap::approx_bytes)
                    + c.dflash_snap
                        .as_ref()
                        .map_or(0, oxil_models::DFlashKvSnap::approx_bytes)
            })
            .sum();
        self.cache.kv_nbytes()
            + self.cache.indexer_nbytes()
            + live_gdn
            + mtp_bytes
            + df_bytes
            + unshared_cp_bytes
    }
}

fn decide_pool_match(
    slots: &[SlotSummary<'_>],
    incoming_len: usize,
    ssd_prefix_tokens: usize,
    max_slots: usize,
) -> PoolDecision {
    if slots.is_empty() {
        return PoolDecision::Miss {
            diverged_at: None,
            parked_side: false,
            reason: "no_hot",
        };
    }

    // 1. Exact `hot_live` match: prefer longest live prefix, breaking ties by MRU (highest index).
    let mut best_live: Option<(usize, usize)> = None;
    for (idx, s) in slots.iter().enumerate() {
        if incoming_len > s.live_len
            && s.lcp == s.live_len
            && best_live.is_none_or(|(_, best_len)| s.live_len >= best_len)
        {
            best_live = Some((idx, s.live_len));
        }
    }
    if let Some((slot_idx, _)) = best_live {
        return PoolDecision::HotLive { slot_idx };
    }

    // 2. Best `hot_rewind` checkpoint across all slots.
    let mut best_rewind: Option<(usize, usize, usize, usize, usize)> = None;
    for (idx, s) in slots.iter().enumerate() {
        if let Some(cp_idx) = select_rewind_checkpoint_idx(s.cp_lens, s.lcp, incoming_len) {
            let matched = s.cp_lens[cp_idx];
            let rewind = s.live_len.saturating_sub(matched);
            let better = match best_rewind {
                None => true,
                Some((_, _, b_match, b_rew, _)) => {
                    matched > b_match || (matched == b_match && rewind <= b_rew)
                }
            };
            if better {
                best_rewind = Some((idx, cp_idx, matched, rewind, s.lcp));
            }
        }
    }
    if let Some((slot_idx, cp_idx, matched, rewind, lcp)) = best_rewind {
        if ssd_prefix_tokens > matched.saturating_add(1_024) {
            return PoolDecision::Miss {
                diverged_at: Some(lcp),
                parked_side: false,
                reason: "ssd_longer",
            };
        }
        // Sub-agent fork guard: if rewinding would discard > 4K tokens from an active parent
        // session while SSD already holds the shared prefix and a free/older slot can hold the
        // fork, allocate a new slot so both parent and sub-agent stay 100% `hot_live`!
        if rewind > MAX_INPLACE_REWIND_FOR_FORK
            && ssd_prefix_tokens.saturating_add(256) >= matched
            && (slots.len() < max_slots || slot_idx > 0)
        {
            return PoolDecision::Miss {
                diverged_at: Some(lcp),
                parked_side: false,
                reason: "fork_new_slot",
            };
        }
        return PoolDecision::HotRewind {
            slot_idx,
            cp_idx,
            diverged_at: lcp,
        };
    }

    let best_lcp = slots.iter().map(|s| s.lcp).max();
    let max_live = slots.iter().map(|s| s.live_len).max().unwrap_or(0);
    if should_preserve_hot_session(incoming_len, max_live) {
        return PoolDecision::Miss {
            diverged_at: best_lcp,
            parked_side: true,
            reason: "parked_side",
        };
    }

    PoolDecision::Miss {
        diverged_at: best_lcp,
        parked_side: false,
        reason: if slots.len() < max_slots {
            "new_slot"
        } else {
            "diverged"
        },
    }
}

const fn should_preserve_hot_session(incoming_len: usize, hot_len: usize) -> bool {
    incoming_len <= EPHEMERAL_SIDE_MAX_TOKENS
        && hot_len >= PROTECTED_HOT_MIN_TOKENS
        && incoming_len.saturating_mul(2) <= hot_len
}

fn common_prefix_len(a: &[TokenId], b: &[TokenId]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn select_rewind_checkpoint_idx(
    checkpoint_lens: &[usize],
    lcp: usize,
    incoming_len: usize,
) -> Option<usize> {
    checkpoint_lens
        .iter()
        .enumerate()
        .rev()
        .find_map(|(idx, &len)| (len > 0 && len <= lcp && len < incoming_len).then_some(idx))
}

#[cfg(test)]
#[path = "hot_pool_tests.rs"]
mod tests;
