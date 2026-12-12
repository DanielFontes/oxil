//! Multi-session LRU [`HotSessionPool`] keeping up to 4 concurrent `OpenCode` sessions or
//! sub-agents hot in RAM simultaneously without cross-session eviction or rewind ping-pong.

use oxil_backend::TokenId;

use crate::hot_prefill::HotSession;

/// Maximum concurrent live sessions / sub-agents retained hot in RAM.
pub(crate) const MAX_HOT_SESSIONS: usize = 4;
/// Total live KV + indexer + GDN RAM budget across all pooled hot sessions (`6 GiB`).
pub(crate) const MAX_POOL_BYTES: u64 = 6 * 1024 * 1024 * 1024;
/// Side requests at or below this prompt length (e.g., `OpenCode` title calls) stay `parked_side`.
const EPHEMERAL_SIDE_MAX_TOKENS: usize = 2_048;
/// Minimum active hot session length protected from eviction by ephemeral side requests.
const PROTECTED_HOT_MIN_TOKENS: usize = 2_048;
/// Approximate fixed per-session GDN recurrent state footprint (`~64 MiB`).
const GDN_STATE_EST_BYTES: u64 = 64 * 1024 * 1024;
/// Approximate TQ4 KV + QSA indexer bytes per live token (`~6.25 KB/tok`).
const EST_BYTES_PER_TOKEN: u64 = 6_400;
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
    last_active_checkpoints: usize,
}

impl HotSessionPool {
    #[allow(dead_code)]
    pub(crate) const fn new() -> Self {
        Self::with_budget(MAX_POOL_BYTES)
    }

    pub(crate) const fn with_budget(max_pool_bytes: u64) -> Self {
        Self {
            slots: Vec::new(),
            max_pool_bytes: if max_pool_bytes == 0 {
                MAX_POOL_BYTES
            } else {
                max_pool_bytes
            },
            last_active_checkpoints: 0,
        }
    }

    pub(crate) fn last_active_checkpoints(&self) -> usize {
        self.last_active_checkpoints
    }

    pub(crate) fn total_bytes(&self) -> u64 {
        self.slots.iter().map(HotSession::approx_bytes).sum()
    }

    pub(crate) fn has_free_slot(&self) -> bool {
        self.slots.len() < MAX_HOT_SESSIONS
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
        decide_pool_match(&summaries, incoming.len(), ssd_prefix_tokens)
    }

    /// Removes and returns slot `idx` for active execution.
    pub(crate) fn take_slot(&mut self, idx: usize) -> HotSession {
        self.slots.remove(idx)
    }

    /// Evicts oldest LRU slots before allocating a new session if slot count or RAM budget is full.
    /// Returns `true` if at least one slot was dropped (caller should flush Metal cache).
    pub(crate) fn evict_for_new_slot(&mut self, incoming_tokens: usize) -> bool {
        let incoming_est =
            (incoming_tokens as u64).saturating_mul(EST_BYTES_PER_TOKEN) + GDN_STATE_EST_BYTES;
        let mut evicted = false;
        while !self.slots.is_empty()
            && (self.slots.len() >= MAX_HOT_SESSIONS
                || self.total_bytes().saturating_add(incoming_est) > self.max_pool_bytes)
        {
            self.slots.remove(0);
            evicted = true;
        }
        evicted
    }

    /// Inserts `session` at the MRU end and enforces slot count + total RAM budget.
    pub(crate) fn push_mru(&mut self, session: HotSession) {
        self.last_active_checkpoints = session.checkpoints.len();
        self.slots.push(session);
        while self.slots.len() > MAX_HOT_SESSIONS
            || (self.slots.len() > 1 && self.total_bytes() > self.max_pool_bytes)
        {
            self.slots.remove(0);
        }
    }
}

impl HotSession {
    pub(crate) fn approx_bytes(&self) -> u64 {
        let mtp_kv = self
            .mtp_state
            .as_ref()
            .map_or(0, |m| (m.cache.offset as u64).saturating_mul(600));
        let df_bytes = self
            .dflash_ring
            .as_ref()
            .map_or(0, oxil_models::DFlashKvRing::nbytes);
        self.cache.kv_nbytes()
            + self.cache.indexer_nbytes()
            + mtp_kv
            + df_bytes
            + GDN_STATE_EST_BYTES
    }
}

fn decide_pool_match(
    slots: &[SlotSummary<'_>],
    incoming_len: usize,
    ssd_prefix_tokens: usize,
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
            && (slots.len() < MAX_HOT_SESSIONS || slot_idx > 0)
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
        reason: if slots.len() < MAX_HOT_SESSIONS {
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
mod tests {
    use oxil_backend::TokenId;

    use super::{
        PoolDecision, SlotSummary, common_prefix_len, decide_pool_match,
        select_rewind_checkpoint_idx, should_preserve_hot_session,
    };

    #[test]
    fn protects_large_hot_session_from_ephemeral_side_calls() {
        assert!(should_preserve_hot_session(320, 15_000));
        assert!(should_preserve_hot_session(2_048, 4_096));
        assert!(!should_preserve_hot_session(3_000, 15_000));
        assert!(!should_preserve_hot_session(1_500, 2_500));
        assert!(!should_preserve_hot_session(200, 1_000));
    }

    #[test]
    fn rewind_checkpoint_recovers_after_cancel_and_shorter_edited_prompt() {
        let checkpoints = [50_370, 51_949, 51_980, 53_065];
        assert_eq!(
            select_rewind_checkpoint_idx(&checkpoints, 53_043, 53_063),
            Some(2)
        );
        assert_eq!(
            select_rewind_checkpoint_idx(&checkpoints, 17_733, 53_063),
            None
        );
        let a = [TokenId(1), TokenId(2), TokenId(3), TokenId(4)];
        let b = [TokenId(1), TokenId(2), TokenId(9)];
        assert_eq!(common_prefix_len(&a, &b), 2);
    }

    #[test]
    fn routes_two_concurrent_opencode_sessions_and_subagent_fork_without_eviction() {
        // Parent A at 58,787 with checkpoint at 17,747; Sub-agent B arrives branching at 17,747
        // while SSD already holds 17,743 tokens -> must fork into a new slot, NOT destroy Parent A!
        let parent_cps = [17_747_usize, 58_368, 58_787];
        let s0 = [SlotSummary {
            live_len: 58_787,
            lcp: 17_754,
            cp_lens: &parent_cps,
        }];
        assert_eq!(
            decide_pool_match(&s0, 19_713, 17_743),
            PoolDecision::Miss {
                diverged_at: Some(17_754),
                parked_side: false,
                reason: "fork_new_slot",
            }
        );

        // Once both Parent A (58,787) and Sub-agent B (19,768) live in the pool, each hits hot_live!
        let child_cps = [17_747_usize, 19_713, 19_768];
        let both_for_a = [
            SlotSummary {
                live_len: 58_787,
                lcp: 58_787,
                cp_lens: &parent_cps,
            },
            SlotSummary {
                live_len: 19_768,
                lcp: 17_754,
                cp_lens: &child_cps,
            },
        ];
        assert_eq!(
            decide_pool_match(&both_for_a, 59_100, 17_743),
            PoolDecision::HotLive { slot_idx: 0 }
        );
        let both_for_b = [
            SlotSummary {
                live_len: 58_787,
                lcp: 17_754,
                cp_lens: &parent_cps,
            },
            SlotSummary {
                live_len: 19_768,
                lcp: 19_768,
                cp_lens: &child_cps,
            },
        ];
        assert_eq!(
            decide_pool_match(&both_for_b, 20_050, 17_743),
            PoolDecision::HotLive { slot_idx: 1 }
        );

        // Cancel + edited last message on Parent A (rewind = 419 <= 4096) rewinds slot 0 in-place!
        let cancel_a = [SlotSummary {
            live_len: 58_787,
            lcp: 58_400,
            cp_lens: &parent_cps,
        }];
        assert_eq!(
            decide_pool_match(&cancel_a, 58_600, 17_743),
            PoolDecision::HotRewind {
                slot_idx: 0,
                cp_idx: 1,
                diverged_at: 58_400,
            }
        );

        // Ephemeral 486-token title side-call stays parked_side without touching any pool slot!
        let title_side = [SlotSummary {
            live_len: 58_787,
            lcp: 9,
            cp_lens: &parent_cps,
        }];
        assert_eq!(
            decide_pool_match(&title_side, 486, 482),
            PoolDecision::Miss {
                diverged_at: Some(9),
                parked_side: true,
                reason: "parked_side",
            }
        );
    }
}
