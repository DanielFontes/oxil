//! Zero-overhead `<think>` repetition-loop detector for Class-A degenerate attractors.
//!
//! Catches exact periodic token loops inside `<think>` (such as repeated `A B` patterns or
//! stuck reasoning sentences) before they consume the entire `max_tokens` budget with empty
//! `content`, allowing the caller to inject `</think>` cleanly and resume answering in `content`.
//!
//! Disabled via `OXIL_THINK_LOOP_GUARD=0` (or `"false"` / `"off"`). Never triggers outside
//! `<think>` and never fires on normal coding or mathematical reasoning.

use oxil_backend::TokenId;

/// Maximum sliding window of recent `<think>` tokens retained for exact period checks.
const MAX_WINDOW_TOKENS: usize = 320;
/// Maximum cycle length checked (`1..=48` tokens covers short `A B` locks and full sentences).
const MAX_PERIOD: usize = 48;

/// Lightweight tail-repetition detector scoped strictly to `<think>` reasoning tokens.
#[derive(Debug, Clone)]
pub(crate) struct ThinkLoopGuard {
    enabled: bool,
    closed_once: bool,
    recent: Vec<u32>,
}

impl ThinkLoopGuard {
    /// Creates a guard honoring `OXIL_THINK_LOOP_GUARD` (enabled by default).
    #[must_use]
    pub(crate) fn new() -> Self {
        let enabled = !matches!(
            std::env::var("OXIL_THINK_LOOP_GUARD").as_deref(),
            Ok("0" | "false" | "FALSE" | "off" | "OFF")
        );
        Self::with_enabled(enabled)
    }

    /// Deterministic constructor for unit tests and explicit enable/disable control.
    #[must_use]
    pub(crate) fn with_enabled(enabled: bool) -> Self {
        Self {
            enabled,
            closed_once: false,
            recent: Vec::new(),
        }
    }

    /// Observes a token emitted during generation.
    ///
    /// Returns `true` iff `in_think` is true and the tail of `<think>` has entered a strict
    /// consecutive periodic repetition loop. Once `in_think` becomes `false` after observing
    /// `<think>` tokens (or once triggered), the guard disarms permanently for the rest of the turn.
    pub(crate) fn observe(&mut self, tok: TokenId, in_think: bool) -> bool {
        if !self.enabled || self.closed_once {
            return false;
        }
        if !in_think {
            if !self.recent.is_empty() {
                self.closed_once = true;
                self.recent.clear();
            }
            return false;
        }
        if self.recent.len() == MAX_WINDOW_TOKENS {
            self.recent.drain(..MAX_WINDOW_TOKENS / 4);
        }
        self.recent.push(tok.0);
        if self.is_periodic_tail_loop() {
            self.closed_once = true;
            self.recent.clear();
            return true;
        }
        false
    }

    fn is_periodic_tail_loop(&self) -> bool {
        let n = self.recent.len();
        if n < 16 {
            return false;
        }
        let max_p = MAX_PERIOD.min(n / 6);
        for p in 1..=max_p {
            let min_reps = min_reps_for_period(p);
            let need = p * min_reps;
            if n < need {
                continue;
            }
            // Fast pre-check on last token before scanning full slice.
            if self.recent[n - 1] != self.recent[n - 1 - p] {
                continue;
            }
            let start = n - need;
            let mut matched = true;
            for i in (start + p)..n {
                if self.recent[i] != self.recent[i - p] {
                    matched = false;
                    break;
                }
            }
            if matched {
                return true;
            }
        }
        false
    }
}

#[inline]
const fn min_reps_for_period(period: usize) -> usize {
    if period <= 4 {
        16
    } else if period <= 12 {
        10
    } else {
        6
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_short_ab_lock_inside_think() {
        let mut g = ThinkLoopGuard::with_enabled(true);
        let mut fired_at = None;
        for step in 0..40 {
            let tok = TokenId(if step % 2 == 0 { 10 } else { 20 });
            if g.observe(tok, true) {
                fired_at = Some(step + 1);
                break;
            }
        }
        // Period 2 needs 16 consecutive repetitions = 32 tokens.
        assert_eq!(fired_at, Some(32));
        // Disarmed after triggering.
        assert!(!g.observe(TokenId(10), true));
    }

    #[test]
    fn detects_sentence_loop_inside_think() {
        let mut g = ThinkLoopGuard::with_enabled(true);
        let phrase: Vec<u32> = (100..118).collect(); // period 18 -> needs 6 reps = 108 tokens
        let mut fired_at = None;
        let mut total = 0usize;
        for _ in 0..8 {
            for &id in &phrase {
                total += 1;
                if g.observe(TokenId(id), true) {
                    fired_at = Some(total);
                    break;
                }
            }
            if fired_at.is_some() {
                break;
            }
        }
        assert_eq!(fired_at, Some(18 * 6));
    }

    #[test]
    fn ignores_normal_reasoning_and_post_think_content() {
        let mut g = ThinkLoopGuard::with_enabled(true);
        // Normal reasoning with occasional repeated spaces/numbers (up to 10 reps < 16)
        for i in 0..200u32 {
            let tok = if i % 25 < 6 {
                TokenId(32)
            } else {
                TokenId(1000 + i)
            };
            assert!(!g.observe(tok, true));
        }
        // Exits think -> guard permanently disarms
        assert!(!g.observe(TokenId(99), false));
        // Even 100 identical tokens in visible content never trigger
        for _ in 0..100 {
            assert!(!g.observe(TokenId(10), false));
        }
    }

    #[test]
    fn kill_switch_disables_guard() {
        let mut g = ThinkLoopGuard::with_enabled(false);
        for _ in 0..100 {
            assert!(!g.observe(TokenId(42), true));
        }
    }
}
