//! In-prefill shared-prefix coalescing queue (`WaitingPrefixQueue`) for cold swarm bursts.
//!
//! Holds incoming requests sharing `>= MIN_COALESCE_PREFIX_TOKENS` uncached prefix tokens with an
//! active cold prefill producer while allowing unrelated short jobs to bypass immediately.

use oxil_backend::TokenId;

use crate::types::RequestId;

/// Minimum uncached shared prefix tokens required to coalesce behind an active cold prefill producer.
pub(crate) const MIN_COALESCE_PREFIX_TOKENS: usize = 256;

/// One incoming job parked behind an active cold prefill producer until its shared prefix publishes.
pub(crate) struct WaitingPrefixEntry<T> {
    pub(crate) producer_req_id: RequestId,
    pub(crate) shared_tokens: usize,
    pub(crate) item: T,
}

/// Queue of incoming jobs waiting on an active in-flight prefill producer to publish a shared prefix.
pub(crate) struct WaitingPrefixQueue<T> {
    entries: Vec<WaitingPrefixEntry<T>>,
}

impl<T> Default for WaitingPrefixQueue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> WaitingPrefixQueue<T> {
    pub(crate) const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `Some(shared_lcp)` when `incoming_tokens` shares `>= MIN_COALESCE_PREFIX_TOKENS`
    /// uncached prefix tokens with `producer_tokens`.
    pub(crate) fn shared_uncached_prefix(
        producer_tokens: &[TokenId],
        incoming_tokens: &[TokenId],
        already_cached_tokens: usize,
    ) -> Option<usize> {
        let lcp = producer_tokens
            .iter()
            .zip(incoming_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        (lcp.saturating_sub(already_cached_tokens) >= MIN_COALESCE_PREFIX_TOKENS).then_some(lcp)
    }

    /// Parks `item` behind `producer_req_id` when sharing `>= 256` uncached prefix tokens;
    /// otherwise returns `Err(item)` so unrelated jobs bypass immediately (zero HoL blocking).
    pub(crate) fn try_park(
        &mut self,
        producer_req_id: RequestId,
        producer_tokens: &[TokenId],
        already_cached_tokens: usize,
        incoming_tokens: &[TokenId],
        item: T,
    ) -> Result<(), T> {
        let Some(shared_tokens) =
            Self::shared_uncached_prefix(producer_tokens, incoming_tokens, already_cached_tokens)
        else {
            return Err(item);
        };
        self.entries.push(WaitingPrefixEntry {
            producer_req_id,
            shared_tokens,
            item,
        });
        Ok(())
    }

    /// Wakes waiters for `producer_req_id` whose shared prefix is published (`<= published_tokens`).
    pub(crate) fn wake_ready_for_producer(
        &mut self,
        producer_req_id: RequestId,
        published_tokens: usize,
    ) -> Vec<T> {
        self.drain_entries(|e| {
            e.producer_req_id == producer_req_id && published_tokens >= e.shared_tokens
        })
    }

    /// Wakes every waiter bound to `producer_req_id` (on prefill finish, cancel, or error).
    pub(crate) fn wake_all_for_producer(&mut self, producer_req_id: RequestId) -> Vec<T> {
        self.drain_entries(|e| e.producer_req_id == producer_req_id)
    }

    /// Safety valve waking every parked waiter unconditionally when no active producer remains.
    pub(crate) fn wake_all(&mut self) -> Vec<T> {
        self.entries.drain(..).map(|e| e.item).collect()
    }

    /// Removes and returns any parked waiters whose item satisfies `pred` (e.g. cancellations).
    pub(crate) fn drain_matching<F: FnMut(&T) -> bool>(&mut self, mut pred: F) -> Vec<T> {
        self.drain_entries(|e| pred(&e.item))
    }

    fn drain_entries<F: FnMut(&WaitingPrefixEntry<T>) -> bool>(&mut self, mut pred: F) -> Vec<T> {
        let (mut woken, mut kept) = (Vec::new(), Vec::with_capacity(self.entries.len()));
        for entry in self.entries.drain(..) {
            if pred(&entry) {
                woken.push(entry.item);
            } else {
                kept.push(entry);
            }
        }
        self.entries = kept;
        woken
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_prompt(prefix_len: usize, suffix_base: u32, suffix_len: usize) -> Vec<TokenId> {
        (0..prefix_len)
            .map(|i| TokenId(u32::try_from(i + 1).unwrap_or(1)))
            .chain((0..suffix_len).map(|j| TokenId(suffix_base + u32::try_from(j).unwrap_or(0))))
            .collect()
    }

    #[test]
    fn four_cold_swarm_requests_coalesce_and_unrelated_short_job_bypasses() {
        let mut q: WaitingPrefixQueue<u64> = WaitingPrefixQueue::new();
        let producer = RequestId(1);
        let prod_toks = make_prompt(4_096, 100_000, 64);

        // Swarm peers 2, 3, 4 share the 4K cold prefix -> all coalesce into WaitingPrefixQueue.
        for (req, base) in [(2u64, 200_000u32), (3, 300_000), (4, 400_000)] {
            let toks = make_prompt(4_096, base, 64);
            assert!(q.try_park(producer, &prod_toks, 0, &toks, req).is_ok());
        }
        assert_eq!(q.len(), 3);

        // Unrelated 128-token job bypasses immediately (zero HoL blocking!).
        let unrelated = make_prompt(0, 900_000, 128);
        assert_eq!(q.try_park(producer, &prod_toks, 0, &unrelated, 5), Err(5));
        assert_eq!(q.len(), 3);

        // Partial chunk publish (2K < 4K) keeps swarm waiters parked; 4K publish wakes all 3 FIFO.
        assert_eq!(
            q.wake_ready_for_producer(producer, 2_048),
            Vec::<u64>::new()
        );
        assert_eq!(q.wake_ready_for_producer(producer, 4_096), vec![2, 3, 4]);
        assert!(q.is_empty());
    }

    #[test]
    fn producer_cancel_wakes_all_waiters_cleanly_without_deadlock() {
        let mut q: WaitingPrefixQueue<u64> = WaitingPrefixQueue::new();
        let producer = RequestId(10);
        let prod_toks = make_prompt(4_096, 10_000, 32);

        for req in [11u64, 12, 13] {
            let toks = make_prompt(4_096, 50_000 + u32::try_from(req).unwrap_or(0) * 100, 32);
            assert!(q.try_park(producer, &prod_toks, 0, &toks, req).is_ok());
        }
        assert_eq!(q.drain_matching(|&id| id == 12), vec![12]);
        assert_eq!(q.len(), 2);
        assert_eq!(q.wake_all_for_producer(producer), vec![11, 13]);
        assert!(q.is_empty());
    }
}
