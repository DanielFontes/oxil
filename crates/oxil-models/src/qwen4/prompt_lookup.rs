//! Clean-room O(N) online Suffix Automaton (`SAM`) lossless prompt/output lookup drafter.
//!
//! Indexes all prompt and committed decode tokens in amortized O(1) per token (`< 2 ms` for a
//! 38.5K-token prompt) with a flat open-addressed transition table (zero per-state heap
//! allocations). When the trailing token suffix matches a prior occurrence in the context or
//! generated stream (code edits, identifiers, docstrings, JSON schemas, long-context needles),
//! proposes exact continuation tokens at `0.0 ms` GPU draft cost while still verifying 100%
//! losslessly through the target model's `L = 8` forward pass.

use oxil_backend::TokenId;

const NONE: u32 = u32::MAX;
const INITIAL_SLOTS: usize = 1024;
const MIN_MATCH: usize = 3;
const MAX_MATCH: usize = 32;
/// Maximum trailing prompt tokens seeded into `SuffixLookup` (`131K` ≈ ~10 MB transient RAM,
/// `< 4 ms` build time, covering files read earlier in long Claude Code / OpenCode sessions).
pub(crate) const MAX_SEED_TOKENS: usize = 131_072;

#[derive(Clone, Copy)]
struct SamState {
    len: u32,
    link: u32,
    first_edge: u32,
    recent_end: u32,
}

#[derive(Clone, Copy)]
struct SamEdge {
    from: u32,
    token: u32,
    to: u32,
    next_edge: u32,
}

#[inline]
const fn hash_edge(from: u32, token: u32) -> u64 {
    let mut k = ((from as u64) << 32) | (token as u64);
    k = (k ^ (k >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    k = (k ^ (k >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    k ^ (k >> 31)
}

/// Online Suffix Automaton tracking the most recent prior occurrence of every repeated suffix.
pub(crate) struct SuffixLookup {
    tokens: Vec<u32>,
    states: Vec<SamState>,
    edges: Vec<SamEdge>,
    slots: Vec<u32>,
    last: u32,
    capped: u32,
    match_len: usize,
    match_end: usize,
    cooldown: usize,
    ewma_accept: f64,
    attempts: usize,
}

impl SuffixLookup {
    /// Creates an empty automaton pre-sized for `capacity_hint` tokens.
    #[must_use]
    pub(crate) fn with_capacity(capacity_hint: usize) -> Self {
        let slot_cap = (capacity_hint.saturating_mul(4))
            .next_power_of_two()
            .max(INITIAL_SLOTS);
        let mut states = Vec::with_capacity(capacity_hint.saturating_mul(2).max(64));
        states.push(SamState {
            len: 0,
            link: NONE,
            first_edge: NONE,
            recent_end: 0,
        });
        Self {
            tokens: Vec::with_capacity(capacity_hint.max(64)),
            states,
            edges: Vec::with_capacity(capacity_hint.saturating_mul(2).max(64)),
            slots: vec![0; slot_cap],
            last: 0,
            capped: 0,
            match_len: 0,
            match_end: 0,
            cooldown: 0,
            ewma_accept: 4.5,
            attempts: 0,
        }
    }

    /// Indexes a slice of [`TokenId`]s online in amortized O(N) time.
    pub(crate) fn extend_tokens(&mut self, tokens: &[TokenId]) {
        for &tok in tokens {
            self.extend(tok.0);
        }
    }

    /// Appends one token and updates the longest repeated suffix ending at this position.
    pub(crate) fn extend(&mut self, token: u32) {
        let pos = u32::try_from(self.tokens.len()).unwrap_or(u32::MAX - 1);
        self.tokens.push(token);

        let cur = u32::try_from(self.states.len()).unwrap_or(u32::MAX - 1);
        let next_len = self.states[self.last as usize].len + 1;
        self.states.push(SamState {
            len: next_len,
            link: 0,
            first_edge: NONE,
            recent_end: pos,
        });

        let mut p = self.last;
        while p != NONE && self.find_edge(p, token) == NONE {
            self.add_edge(p, token, cur);
            p = self.states[p as usize].link;
        }

        if p != NONE {
            let edge_idx = self.find_edge(p, token);
            let q = self.edges[edge_idx as usize].to;
            if self.states[p as usize].len + 1 == self.states[q as usize].len {
                self.states[cur as usize].link = q;
            } else {
                let clone = u32::try_from(self.states.len()).unwrap_or(u32::MAX - 1);
                let q_state = self.states[q as usize];
                self.states.push(SamState {
                    len: self.states[p as usize].len + 1,
                    link: q_state.link,
                    first_edge: NONE,
                    recent_end: q_state.recent_end,
                });
                let mut e = q_state.first_edge;
                while e != NONE {
                    let edge = self.edges[e as usize];
                    self.add_edge(clone, edge.token, edge.to);
                    e = edge.next_edge;
                }
                while p != NONE {
                    let ei = self.find_edge(p, token);
                    if ei == NONE || self.edges[ei as usize].to != q {
                        break;
                    }
                    self.edges[ei as usize].to = clone;
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone;
                self.states[cur as usize].link = clone;
            }
        }
        self.last = cur;

        let max_m = u32::try_from(MAX_MATCH).unwrap_or(32);
        let min_m = u32::try_from(MIN_MATCH).unwrap_or(3);
        if (pos as usize) < MAX_MATCH {
            self.capped = cur;
        } else {
            let mut held = self.capped;
            while self.states[held as usize].link != NONE
                && self.states[self.states[held as usize].link as usize].len >= max_m
            {
                held = self.states[held as usize].link;
            }
            if self.states[held as usize].link != NONE
                && self.states[self.states[held as usize].link as usize].len == max_m - 1
            {
                held = self.states[held as usize].link;
            }
            let ei = self.find_edge(held, token);
            self.capped = if ei == NONE {
                0
            } else {
                self.edges[ei as usize].to
            };
        }

        let rep = self.states[cur as usize].link;
        let rep_len = if rep == NONE {
            0
        } else {
            self.states[rep as usize].len as usize
        };
        if rep_len < MIN_MATCH {
            self.match_len = 0;
            self.match_end = 0;
        } else {
            let src_state = if rep_len > MAX_MATCH {
                self.capped
            } else {
                rep
            };
            self.match_len = rep_len.min(MAX_MATCH);
            self.match_end = self.states[src_state as usize].recent_end as usize;
        }

        let mut s = self.capped;
        while s != NONE && self.states[s as usize].len >= min_m {
            self.states[s as usize].recent_end = pos;
            s = self.states[s as usize].link;
        }
    }

    /// Returns a zero-GPU-cost continuation proposal when the current suffix has a strong prior
    /// match and the adaptive acceptance gate permits bypassing the neural draft model.
    ///
    /// Proposes up to `base_props` (`7`, i.e., `L = 8`) on standard matches (`match_len >= 6`),
    /// and scales up to `max_props` (`15`, i.e., `L = 16` under Direct Metal) when a strong
    /// `>= 8`-token exact match has enough continuation tokens available.
    #[must_use]
    pub(crate) fn try_propose_greedy_bounded(
        &mut self,
        base_props: usize,
        max_props: usize,
    ) -> Option<Vec<TokenId>> {
        let base = base_props.min(max_props);
        if base == 0 {
            return None;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        let min_req = if self.attempts >= 2 && self.ewma_accept < 4.5 {
            8
        } else {
            6
        };
        if self.match_len < min_req {
            return None;
        }
        let begin = self.match_end + 1;
        if begin >= self.tokens.len() {
            return None;
        }
        let avail = self.tokens.len() - begin;
        // Require either a full base block or a >=8-token exact match with >=4 tokens.
        if avail < base && !(self.match_len >= 8 && avail >= 4) {
            return None;
        }
        let cap = if self.match_len >= 8 { max_props } else { base };
        let take = avail.min(cap);
        let mut out = Vec::with_capacity(take);
        for &tok in &self.tokens[begin..begin + take] {
            out.push(TokenId(tok));
        }
        Some(out)
    }

    /// Stricter proposal rule for exact lossless stochastic verification (`temperature > 0.0`):
    /// requires a strong `>= 8`-token exact suffix match (or `>= 10` if recent acceptance drops
    /// below `5.0`), stays at `base_props` (`L = 8`, 1 MMA tile) for `8..=11`-token matches,
    /// and scales to `max_props` (`L = 16`) only on verbatim `>= 12`-token matches or proven
    /// high acceptance (`ewma_accept >= 6.5`).
    #[must_use]
    pub(crate) fn try_propose_stochastic_bounded(
        &mut self,
        base_props: usize,
        max_props: usize,
    ) -> Option<Vec<TokenId>> {
        let base = base_props.min(max_props);
        if base == 0 {
            return None;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        let min_req = if self.attempts >= 2 && self.ewma_accept < 5.0 {
            10
        } else {
            8
        };
        if self.match_len < min_req {
            return None;
        }
        let begin = self.match_end + 1;
        if begin >= self.tokens.len() {
            return None;
        }
        let avail = self.tokens.len() - begin;
        if avail < 4 {
            return None;
        }
        let cap = if self.match_len >= 12 || (self.attempts >= 2 && self.ewma_accept >= 6.5) {
            max_props
        } else {
            base
        };
        let take = avail.min(cap);
        let mut out = Vec::with_capacity(take);
        for &tok in &self.tokens[begin..begin + take] {
            out.push(TokenId(tok));
        }
        Some(out)
    }

    /// Read-only peek of any suffix continuation (`match_len >= 3`, up to `max_len` tokens) for
    /// merging into the unified adaptive speculative tree alongside `DFlash2`, without mutating
    /// standalone bypass cooldown or attempt counters.
    #[must_use]
    pub(crate) fn peek_continuation(&self, max_len: usize) -> Option<(usize, Vec<TokenId>)> {
        if max_len == 0 || self.match_len < MIN_MATCH {
            return None;
        }
        let begin = self.match_end + 1;
        if begin >= self.tokens.len() {
            return None;
        }
        let take = (self.tokens.len() - begin).min(max_len);
        let mut out = Vec::with_capacity(take);
        for &tok in &self.tokens[begin..begin + take] {
            out.push(TokenId(tok));
        }
        Some((self.match_len, out))
    }

    /// Convenience wrapper capping proposals at `active_props`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn try_propose_greedy(&mut self, active_props: usize) -> Option<Vec<TokenId>> {
        self.try_propose_greedy_bounded(active_props, active_props)
    }

    /// Short-window lossless prompt-copy proposal tuned for Mistral 5's `L <= 4` (`1..=3` drafts)
    /// verification window: triggers on verbatim `>= 6` suffix matches at `0.0 ms` GPU draft cost,
    /// tightening to `>= 8` if recent acceptance drops.
    #[must_use]
    pub(crate) fn try_propose_short(&mut self, max_props: usize) -> Option<Vec<u32>> {
        if max_props == 0 {
            return None;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        let min_req = if self.attempts >= 2 && self.ewma_accept < 1.8 {
            8
        } else {
            6
        };
        if self.match_len < min_req {
            return None;
        }
        let begin = self.match_end + 1;
        if begin >= self.tokens.len() {
            return None;
        }
        let avail = self.tokens.len() - begin;
        let min_avail = max_props.min(2);
        if avail < min_avail {
            return None;
        }
        let take = avail.min(max_props);
        Some(self.tokens[begin..begin + take].to_vec())
    }

    /// Updates short-window (`1..=3` drafts) SAM acceptance statistics and backoff cooldown.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn observe_outcome_short(
        &mut self,
        accepted: usize,
        proposed: usize,
        stochastic: bool,
    ) {
        self.attempts += 1;
        let acc_f = accepted as f64;
        self.ewma_accept = if self.attempts == 1 {
            acc_f
        } else {
            0.7 * self.ewma_accept + 0.3 * acc_f
        };
        if proposed >= 2 && accepted == 0 {
            self.cooldown = if stochastic { 4 } else { 2 };
        } else if stochastic && proposed >= 3 && accepted < 2 {
            self.cooldown = 2;
        }
    }

    /// Updates adaptive lookup confidence after verifying a lookup-proposed block.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn observe_outcome(&mut self, accepted: usize) {
        self.attempts += 1;
        self.ewma_accept = 0.7 * self.ewma_accept + 0.3 * (accepted as f64);
        if accepted < 2 {
            self.cooldown = 2;
        }
    }

    /// Updates stochastic lookup confidence with a slightly wider cooldown on low acceptance
    /// so `DFlash2` takes over immediately on high-entropy novel passages.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn observe_outcome_stochastic(&mut self, accepted: usize) {
        self.attempts += 1;
        self.ewma_accept = 0.7 * self.ewma_accept + 0.3 * (accepted as f64);
        if accepted < 3 {
            self.cooldown = 4;
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn find_edge(&self, from: u32, token: u32) -> u32 {
        let mask = self.slots.len() - 1;
        let mut slot = (hash_edge(from, token) as usize) & mask;
        loop {
            let entry = self.slots[slot];
            if entry == 0 {
                return NONE;
            }
            let idx = (entry - 1) as usize;
            let e = self.edges[idx];
            if e.from == from && e.token == token {
                return entry - 1;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn place_slot(&mut self, edge_idx: u32) {
        let e = self.edges[edge_idx as usize];
        let mask = self.slots.len() - 1;
        let mut slot = (hash_edge(e.from, e.token) as usize) & mask;
        while self.slots[slot] != 0 {
            slot = (slot + 1) & mask;
        }
        self.slots[slot] = edge_idx + 1;
    }

    fn add_edge(&mut self, from: u32, token: u32, to: u32) {
        let edge_idx = u32::try_from(self.edges.len()).unwrap_or(u32::MAX - 1);
        let next_edge = self.states[from as usize].first_edge;
        self.edges.push(SamEdge {
            from,
            token,
            to,
            next_edge,
        });
        self.states[from as usize].first_edge = edge_idx;
        if self.edges.len().saturating_mul(2) > self.slots.len() {
            let new_len = self.slots.len().saturating_mul(2);
            self.slots.clear();
            self.slots.resize(new_len, 0);
            for idx in 0..self.edges.len() {
                let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX - 1);
                self.place_slot(idx_u32);
            }
        } else {
            self.place_slot(edge_idx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_lookup_finds_most_recent_match_and_proposes_exact_continuation() {
        let prompt: Vec<TokenId> = [
            10, 20, 30, 40, 50, 60, 100, 101, 102, 103, 104, 105, 106, // older copy
            99, 98, 97, // separator
            10, 20, 30, 40, 50, 60, 200, 201, 202, 203, 204, 205, 206, // most recent copy
            55, 56, 57, // tail
            10, 20, 30, 40, 50, 60, // query suffix (length 6)
        ]
        .into_iter()
        .map(TokenId)
        .collect();

        let mut sam = SuffixLookup::with_capacity(prompt.len());
        sam.extend_tokens(&prompt);
        let prop = sam.try_propose_greedy(7);
        assert!(prop.is_some(), "should match 6-token suffix");
        if let Some(prop) = prop {
            let ids: Vec<u32> = prop.into_iter().map(|t| t.0).collect();
            assert_eq!(ids, vec![200, 201, 202, 203, 204, 205, 206]);
        }
    }

    #[test]
    fn suffix_lookup_respects_min_match_and_cooldown() {
        let prompt: Vec<TokenId> = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 2, 3, 4, 5, 6]
            .into_iter()
            .map(TokenId)
            .collect();
        let mut sam = SuffixLookup::with_capacity(32);
        sam.extend_tokens(&prompt);
        // Only length-5 match `[2, 3, 4, 5, 6]` -> below default threshold 6.
        assert!(sam.try_propose_greedy(7).is_none());

        // Extend to length-6 match `[2, 3, 4, 5, 6, 7]`: proposes `[8..=13]` (6 tokens).
        sam.extend(7);
        assert!(sam.try_propose_greedy(6).is_some());

        // False match triggers 2-step cooldown.
        sam.observe_outcome(0);
        assert!(sam.try_propose_greedy(6).is_none());
        assert!(sam.try_propose_greedy(6).is_none());
        assert!(sam.try_propose_greedy(6).is_some());
    }

    #[test]
    fn suffix_lookup_scales_to_15_proposals_on_strong_match() {
        let mut prompt: Vec<TokenId> = Vec::new();
        // 8-token prefix `[1..=8]` followed by 15 continuation tokens `[101..=115]`.
        for t in 1u32..=8 {
            prompt.push(TokenId(t));
        }
        for t in 101u32..=115 {
            prompt.push(TokenId(t));
        }
        prompt.extend([999u32, 998].into_iter().map(TokenId));
        // Query suffix of length 6 (`[3..=8]`) -> stays at base 7 proposals.
        for t in 3u32..=8 {
            prompt.push(TokenId(t));
        }
        let mut sam = SuffixLookup::with_capacity(64);
        sam.extend_tokens(&prompt);
        let p6 = sam.try_propose_greedy_bounded(7, 15);
        assert_eq!(p6.as_ref().map(Vec::len), Some(7));

        // Now feed full 8-token match `[1..=8]` -> scales up to 15 proposals (`L = 16`)!
        sam.extend(997);
        for t in 1u32..=8 {
            sam.extend(t);
        }
        let p8 = sam.try_propose_greedy_bounded(7, 15);
        assert_eq!(p8.as_ref().map(Vec::len), Some(15));
        if let Some(p8) = p8 {
            assert_eq!(p8[0], TokenId(101));
            assert_eq!(p8[14], TokenId(115));
        }
    }

    #[test]
    fn suffix_lookup_stochastic_requires_strong_match_and_cools_down() {
        let mut prompt: Vec<TokenId> = Vec::new();
        for t in 1u32..=12 {
            prompt.push(TokenId(t));
        }
        for t in 101u32..=115 {
            prompt.push(TokenId(t));
        }
        prompt.extend([999u32, 998].into_iter().map(TokenId));
        // Length-6 suffix (`[7..=12]`): greedy matches, but stochastic stays silent (< 8 tokens).
        for t in 7u32..=12 {
            prompt.push(TokenId(t));
        }
        let mut sam = SuffixLookup::with_capacity(64);
        sam.extend_tokens(&prompt);
        assert!(sam.try_propose_stochastic_bounded(7, 15).is_none());

        // Length-8 suffix (`[5..=12]`): stochastic stays at `L = 8` (7 proposals, 1 MMA tile).
        sam.extend(997);
        for t in 5u32..=12 {
            sam.extend(t);
        }
        assert_eq!(
            sam.try_propose_stochastic_bounded(7, 15)
                .as_ref()
                .map(Vec::len),
            Some(7)
        );

        // Length-12 verbatim suffix (`[1..=12]`): stochastic scales to `L = 16` (15 proposals).
        sam.extend(996);
        for t in 1u32..=12 {
            sam.extend(t);
        }
        let prop = sam.try_propose_stochastic_bounded(7, 15);
        assert_eq!(prop.as_ref().map(Vec::len), Some(15));

        // Low acceptance (< 3) triggers 4-step cooldown so DFlash2 takes over immediately.
        sam.observe_outcome_stochastic(1);
        for _ in 0..4 {
            assert!(sam.try_propose_stochastic_bounded(7, 15).is_none());
        }
        assert!(sam.try_propose_stochastic_bounded(7, 15).is_some());
    }

    #[test]
    fn suffix_lookup_short_window_supports_mistral5_l4_and_cooldown() {
        let mut sam = SuffixLookup::with_capacity(64);
        for t in [
            10u32, 20, 30, 40, 50, 60, 201, 202, 203, 999, 10, 20, 30, 40, 50,
        ] {
            sam.extend(t);
        }
        // 5-token match: below 6-token threshold -> stays silent.
        assert!(sam.try_propose_short(3).is_none());

        // Extend to 6-token match: proposes `[201, 202, 203]`.
        sam.extend(60);
        assert_eq!(sam.try_propose_short(3), Some(vec![201, 202, 203]));

        // 0/3 accepted in stochastic mode triggers 4-step cooldown.
        sam.observe_outcome_short(0, 3, true);
        for _ in 0..4 {
            assert!(sam.try_propose_short(3).is_none());
        }
        assert_eq!(sam.try_propose_short(3), Some(vec![201, 202, 203]));
    }
}
