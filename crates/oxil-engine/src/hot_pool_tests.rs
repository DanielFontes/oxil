use oxil_backend::TokenId;
use oxil_models::Qwen4Cache;

use super::{
    HotSessionPool, MAX_HOT_SESSIONS, PoolDecision, SlotSummary, common_prefix_len,
    decide_pool_match, select_rewind_checkpoint_idx, should_preserve_hot_session,
};
use crate::hot_prefill::{HotCheckpoint, HotSession};

fn empty_session(live_len: usize, cp_lens: &[usize]) -> HotSession {
    let cache = Qwen4Cache { layers: Vec::new() };
    let checkpoints = cp_lens
        .iter()
        .map(|&token_len| HotCheckpoint {
            token_len,
            snap: cache.snapshot_hot(),
            mtp_snap: None,
            dflash_snap: None,
        })
        .collect();
    HotSession {
        cache,
        mtp_state: None,
        dflash_ring: None,
        live_tokens: (0..live_len)
            .map(|i| TokenId(u32::try_from(i).unwrap_or(0)))
            .collect(),
        checkpoints,
    }
}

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
    let parent_cps = [17_747_usize, 58_368, 58_787];
    let s0 = [SlotSummary {
        live_len: 58_787,
        lcp: 17_754,
        cp_lens: &parent_cps,
    }];
    assert_eq!(
        decide_pool_match(&s0, 19_713, 17_743, MAX_HOT_SESSIONS),
        PoolDecision::Miss {
            diverged_at: Some(17_754),
            parked_side: false,
            reason: "fork_new_slot",
        }
    );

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
        decide_pool_match(&both_for_a, 59_100, 17_743, MAX_HOT_SESSIONS),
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
        decide_pool_match(&both_for_b, 20_050, 17_743, MAX_HOT_SESSIONS),
        PoolDecision::HotLive { slot_idx: 1 }
    );

    let cancel_a = [SlotSummary {
        live_len: 58_787,
        lcp: 58_400,
        cp_lens: &parent_cps,
    }];
    assert_eq!(
        decide_pool_match(&cancel_a, 58_600, 17_743, MAX_HOT_SESSIONS),
        PoolDecision::HotRewind {
            slot_idx: 0,
            cp_idx: 1,
            diverged_at: 58_400,
        }
    );

    let title_side = [SlotSummary {
        live_len: 58_787,
        lcp: 9,
        cp_lens: &parent_cps,
    }];
    assert_eq!(
        decide_pool_match(&title_side, 486, 482, MAX_HOT_SESSIONS),
        PoolDecision::Miss {
            diverged_at: Some(9),
            parked_side: true,
            reason: "parked_side",
        }
    );
}

#[test]
fn single_slot_pool_degrades_fork_to_inplace_rewind_and_keeps_parked_side() {
    let parent_cps = [17_747_usize, 58_368, 58_787];
    let s0 = [SlotSummary {
        live_len: 58_787,
        lcp: 17_754,
        cp_lens: &parent_cps,
    }];
    // With `max_slots = 1` (24 GB Mac), there is no second slot to fork into, so rewind in-place.
    assert_eq!(
        decide_pool_match(&s0, 19_713, 17_743, 1),
        PoolDecision::HotRewind {
            slot_idx: 0,
            cp_idx: 0,
            diverged_at: 17_754,
        }
    );
    // Ephemeral title call still stays `parked_side` on a 1-slot pool.
    let title_side = [SlotSummary {
        live_len: 58_787,
        lcp: 9,
        cp_lens: &parent_cps,
    }];
    assert_eq!(
        decide_pool_match(&title_side, 486, 482, 1),
        PoolDecision::Miss {
            diverged_at: Some(9),
            parked_side: true,
            reason: "parked_side",
        }
    );
    // Diverged full request reports `"diverged"`, not `"new_slot"`, when `max_slots = 1`.
    let diverged = [SlotSummary {
        live_len: 58_787,
        lcp: 100,
        cp_lens: &parent_cps,
    }];
    assert_eq!(
        decide_pool_match(&diverged, 5_000, 0, 1),
        PoolDecision::Miss {
            diverged_at: Some(100),
            parked_side: false,
            reason: "diverged",
        }
    );
}

#[test]
fn pool_enforces_max_slots_trim_checkpoints_and_lru_eviction() {
    let mut pool = HotSessionPool::with_limits(2 * 1024 * 1024 * 1024, 2, 3);
    assert_eq!(pool.max_checkpoints(), 3);
    assert!(pool.has_free_slot());

    pool.push_mru(empty_session(1_000, &[400, 800, 1_000]));
    assert!(pool.has_free_slot());
    assert_eq!(pool.slot_count(), 1);

    pool.push_mru(empty_session(2_000, &[900, 1_500, 2_000]));
    assert!(!pool.has_free_slot());
    assert_eq!(pool.slot_count(), 2);

    // Pushing a 3rd slot evicts the oldest LRU slot so count stays capped at `max_slots = 2`.
    pool.push_mru(empty_session(3_000, &[1_200, 2_500, 3_000]));
    assert_eq!(pool.slot_count(), 2);

    // Trimming checkpoints drops unshared snapshots while keeping the trailing live alias (`0` bytes).
    let dropped_cps = pool.trim_checkpoints_all();
    assert_eq!(dropped_cps, 4);
    assert_eq!(pool.last_active_checkpoints(), 1);

    // LRU eviction preserves the MRU slot (live_len = 3_000).
    assert_eq!(pool.evict_lru_keeping_mru(), 1);
    assert_eq!(pool.slot_count(), 1);
    assert_eq!(pool.evict_lru_keeping_mru(), 0);

    // Last-resort hard eviction clears the final slot.
    assert_eq!(pool.evict_all(), 1);
    assert_eq!(pool.slot_count(), 0);
}

#[test]
fn bf16_budget_and_parked_side_shed_lru_without_dropping_mru() {
    use oxil_models::KvQuantMode;

    // 250 MiB pool: 2 empty sessions hold ~144 MiB (72 MiB GDN each).
    let mut pool = HotSessionPool::with_limits(250 * 1024 * 1024, 4, 3);
    pool.push_mru(empty_session(8_000, &[4_000, 8_000]));
    pool.push_mru(empty_session(10_000, &[5_000, 10_000]));
    assert_eq!(pool.slot_count(), 2);

    // Incoming 2_000-token parked_side request in BF16 (~45 MiB KV + 72 MiB GDN = ~117 MiB):
    // 144 + 117 > 250 MiB -> sheds the older LRU slot (8_000) while preserving MRU (10_000)!
    assert!(pool.evict_lru_for_parked_side(2_000, KvQuantMode::Bf16));
    assert_eq!(pool.slot_count(), 1);

    // Re-add a second slot and verify TQ4 vs BF16 accounting difference on `evict_for_new_slot`:
    // 2_000 tok in TQ4 = ~12.8 MiB + 72 MiB = ~84.8 MiB -> 144 + 84.8 = 228.8 MiB <= 250 MiB (no evict).
    // 2_000 tok in BF16 = ~45.1 MiB + 72 MiB = ~117.1 MiB -> 144 + 117.1 = 261.1 MiB > 250 MiB (evicts!).
    pool.push_mru(empty_session(10_500, &[10_500]));
    assert_eq!(pool.slot_count(), 2);
    assert!(!pool.evict_for_new_slot(2_000, KvQuantMode::TurboQuant4));
    assert_eq!(pool.slot_count(), 2);
    assert!(pool.evict_for_new_slot(2_000, KvQuantMode::Bf16));
    assert_eq!(pool.slot_count(), 1);
}
