//! Pure slot-routing planner, prefill progress guard, and multimodal collision guard
//! for [`crate::mistral5::Mistral5SessionManager`].

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const EPHEMERAL_SIDE_MAX_TOKENS: usize = 2_048;
const PROTECTED_HOT_MIN_TOKENS: usize = 2_048;
const FORK_MIN_DISCARDED_TOKENS: usize = 4_096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum M5RoutePlan {
    HotLive {
        slot_idx: usize,
        matched_len: usize,
    },
    HotEscRewind {
        slot_idx: usize,
        cp_idx: usize,
        matched_len: usize,
        discarded: usize,
    },
    HotFork {
        src_slot_idx: usize,
        cp_idx: usize,
        matched_len: usize,
    },
    ParkedSide,
    ColdOrSsd,
}

pub(crate) struct SlotRouteView<'a> {
    pub tokens: &'a [u32],
    pub media_spans: &'a [(usize, [u8; 32])],
    pub cp_lens: &'a [usize],
}

pub(crate) fn media_spans_match(
    prompt_spans: &[(usize, [u8; 32])],
    slot_spans: &[(usize, [u8; 32])],
    prefix_len: usize,
) -> bool {
    let mut a = prompt_spans.iter().filter(|&&(p, _)| p < prefix_len);
    let mut b = slot_spans.iter().filter(|&&(p, _)| p < prefix_len);
    loop {
        match (a.next(), b.next()) {
            (None, None) => return true,
            (Some(x), Some(y)) if x == y => {}
            _ => return false,
        }
    }
}

pub(crate) fn decide_m5_route(
    prompt: &[u32],
    prompt_media_spans: &[(usize, [u8; 32])],
    slots: &[SlotRouteView<'_>],
    max_slots: usize,
) -> M5RoutePlan {
    let plen = prompt.len();
    if plen == 0 {
        return M5RoutePlan::ColdOrSsd;
    }

    let mut best_live: Option<(usize, usize)> = None;
    for (idx, s) in slots.iter().enumerate() {
        let slen = s.tokens.len();
        if slen > 0
            && slen < plen
            && prompt[..slen] == *s.tokens
            && media_spans_match(prompt_media_spans, s.media_spans, slen)
            && best_live.is_none_or(|(_, best)| slen > best)
        {
            best_live = Some((idx, slen));
        }
    }
    if let Some((slot_idx, matched_len)) = best_live {
        return M5RoutePlan::HotLive {
            slot_idx,
            matched_len,
        };
    }

    let mut best_cp: Option<(usize, usize, usize, usize)> = None;
    for (idx, s) in slots.iter().enumerate() {
        let slen = s.tokens.len();
        for (ci, &clen) in s.cp_lens.iter().enumerate() {
            if clen == 0 || clen >= plen || clen > slen {
                continue;
            }
            if prompt[..clen] == s.tokens[..clen]
                && media_spans_match(prompt_media_spans, s.media_spans, clen)
            {
                let discarded = slen - clen;
                let better = match best_cp {
                    None => true,
                    Some((_, _, blen, bdisc)) => clen > blen || (clen == blen && discarded < bdisc),
                };
                if better {
                    best_cp = Some((idx, ci, clen, discarded));
                }
            }
        }
    }
    if let Some((slot_idx, cp_idx, matched_len, discarded)) = best_cp {
        if discarded > FORK_MIN_DISCARDED_TOKENS && slots.len() < max_slots {
            return M5RoutePlan::HotFork {
                src_slot_idx: slot_idx,
                cp_idx,
                matched_len,
            };
        }
        return M5RoutePlan::HotEscRewind {
            slot_idx,
            cp_idx,
            matched_len,
            discarded,
        };
    }

    let has_protected = slots
        .iter()
        .any(|s| s.tokens.len() >= PROTECTED_HOT_MIN_TOKENS);
    if has_protected && plen <= EPHEMERAL_SIDE_MAX_TOKENS {
        return M5RoutePlan::ParkedSide;
    }

    M5RoutePlan::ColdOrSsd
}

/// RAII tracker publishing live prefill progress to `/health` and emitting periodic `stderr`
/// progress lines (`>= 5 s`) during long (`>= 8K`) prefills; resets counters to `0` on drop.
pub(crate) struct PrefillProgressGuard<'a> {
    done: &'a AtomicUsize,
    total_atom: &'a AtomicUsize,
    start_pos: usize,
    total: usize,
    started_at: Instant,
    last_log: Instant,
}

impl<'a> PrefillProgressGuard<'a> {
    pub(crate) fn start(
        done: &'a AtomicUsize,
        total_atom: &'a AtomicUsize,
        start_pos: usize,
        total: usize,
    ) -> Self {
        let now = Instant::now();
        done.store(start_pos, Ordering::Relaxed);
        total_atom.store(total, Ordering::Relaxed);
        Self {
            done,
            total_atom,
            start_pos,
            total,
            started_at: now,
            last_log: now,
        }
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn advance(&mut self, pos: usize) {
        self.done.store(pos, Ordering::Relaxed);
        let remaining_at_start = self.total.saturating_sub(self.start_pos);
        if remaining_at_start < 8_192 || pos >= self.total {
            return;
        }
        if self.last_log.elapsed().as_secs_f64() < 5.0 {
            return;
        }
        self.last_log = Instant::now();
        let elapsed = self.started_at.elapsed().as_secs_f64().max(1e-3);
        let computed = pos.saturating_sub(self.start_pos);
        let tok_s = computed as f64 / elapsed;
        let rem = self.total.saturating_sub(pos);
        let eta_s = if tok_s > 0.1 { rem as f64 / tok_s } else { 0.0 };
        let pct = (pos as f64 / self.total.max(1) as f64) * 100.0;
        eprintln!(
            "[oxil-m5] prefill progress done={pos} total={} pct={pct:.1}% tok_s={tok_s:.1} eta_s={eta_s:.1}",
            self.total
        );
    }
}

impl Drop for PrefillProgressGuard<'_> {
    fn drop(&mut self) {
        self.done.store(0, Ordering::Relaxed);
        self.total_atom.store(0, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_planner_covers_live_rewind_fork_parked_and_cold() {
        let base: Vec<u32> = (0..10_000).collect();
        let cps = vec![4_096usize, 9_500usize];
        let views = vec![SlotRouteView {
            tokens: &base,
            media_spans: &[],
            cp_lens: &cps,
        }];

        let mut turn2 = base.clone();
        turn2.extend(10_000..10_050);
        assert_eq!(
            decide_m5_route(&turn2, &[], &views, 4),
            M5RoutePlan::HotLive {
                slot_idx: 0,
                matched_len: 10_000
            }
        );

        let mut esc_edit = base[..9_500].to_vec();
        esc_edit.extend(99_000..99_050);
        assert_eq!(
            decide_m5_route(&esc_edit, &[], &views, 4),
            M5RoutePlan::HotEscRewind {
                slot_idx: 0,
                cp_idx: 1,
                matched_len: 9_500,
                discarded: 500
            }
        );

        let mut forked = base[..4_096].to_vec();
        forked.extend(88_000..88_100);
        assert_eq!(
            decide_m5_route(&forked, &[], &views, 4),
            M5RoutePlan::HotFork {
                src_slot_idx: 0,
                cp_idx: 0,
                matched_len: 4_096
            }
        );

        let title_call: Vec<u32> = (50_000..50_300).collect();
        assert_eq!(
            decide_m5_route(&title_call, &[], &views, 4),
            M5RoutePlan::ParkedSide
        );

        let new_repo: Vec<u32> = (70_000..74_000).collect();
        assert_eq!(
            decide_m5_route(&new_repo, &[], &views, 4),
            M5RoutePlan::ColdOrSsd
        );

        // Multimodal guard: identical `[IMG]` tokens with different image hashes MUST NOT collide!
        let hash_a = [0xAAu8; 32];
        let hash_b = [0xBBu8; 32];
        let mm_spans_a = [(12usize, hash_a)];
        let mm_spans_b = [(12usize, hash_b)];
        let mm_views = vec![SlotRouteView {
            tokens: &base[..3_000],
            media_spans: &mm_spans_a,
            cp_lens: &[],
        }];
        let mut mm_t2 = base[..3_000].to_vec();
        mm_t2.extend(3_000..3_020);
        assert_eq!(
            decide_m5_route(&mm_t2, &mm_spans_a, &mm_views, 4),
            M5RoutePlan::HotLive {
                slot_idx: 0,
                matched_len: 3_000
            }
        );
        assert_eq!(
            decide_m5_route(&mm_t2, &mm_spans_b, &mm_views, 4),
            M5RoutePlan::ColdOrSsd
        );
    }
}
