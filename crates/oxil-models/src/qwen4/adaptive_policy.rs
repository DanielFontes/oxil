//! Switching policy and zero-overhead deferred state sync for dual-drafter decoding
//! (`DFlash2 L=8` <-> `Lightning MTP k=1`).

use oxil_backend::{MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::hot_mtp::HotMtpState;
use crate::qwen4::mtp::MtpDraftModel;

/// Qwen4 `<tool_call>` opening token (`RadixArk DFlash2` low-AL zone vs `100%` MTP).
pub(super) const TOOL_CALL_OPEN_ID: u32 = 248_058;
/// Qwen4 `</tool_call>` closing token.
pub(super) const TOOL_CALL_CLOSE_ID: u32 = 248_059;
/// Qwen4 `</think>` closing token (often immediately followed by high-AL code output).
pub(super) const THINK_CLOSE_ID: u32 = 248_069;
/// Qwen4 triple-backtick code-fence tokens (`"```"` and `" ```"` in `tiktoken.model`).
const CODE_FENCE_ID: u32 = 71_093;
const SPACE_CODE_FENCE_ID: u32 = 52_451;
/// Consecutive `DFlash2` steps evaluated outside code blocks before dropping down to `MTP`.
const DFLASH_EVAL_WINDOW: usize = 4;
/// Wider evaluation window inside fenced code blocks so one hard line never ejects `DFlash2`.
const DFLASH_CODE_EVAL_WINDOW: usize = 8;
/// Initial `MTP` steps outside `<tool_call>` before re-probing `DFlash2`.
const MTP_REPROBE_MIN_INTERVAL: usize = 24;
/// Maximum exponential-backoff interval (`24 -> 48 -> 96 -> 192`) during long low-AL prose/`<think>`.
const MTP_REPROBE_MAX_INTERVAL: usize = 192;
/// Max deferred tokens queued before a single batched 1-layer `HotMtpState` catch-up flush.
pub(super) const MAX_DEFERRED_MTP_TOKENS: usize = 1_024;
/// Max deferred tap tokens queued before a single batched `DFlashKvRing` catch-up flush.
pub(super) const MAX_DEFERRED_DFLASH_TOKENS: usize = 512;
/// Default `DFlash2 / MTP` step-latency ratio before `MTP` has been observed (`~52ms / ~26ms`).
const DEFAULT_STEP_TIME_RATIO: f64 = 2.0;
/// Relative margin below `MTP` expected tok/s before switching `DFlash2 -> MTP` (prose / code).
const SWITCH_TO_MTP_RATIO: f64 = 0.90;
const SWITCH_TO_MTP_CODE_RATIO: f64 = 0.80;

#[inline]
const fn is_code_fence(id: u32) -> bool {
    id == CODE_FENCE_ID || id == SPACE_CODE_FENCE_ID
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ActiveDrafter {
    DFlash,
    Mtp,
}

#[derive(Debug, Clone)]
pub(super) struct AdaptivePolicy {
    pub(super) active: ActiveDrafter,
    in_tool_call: bool,
    in_code_fence: bool,
    df_win_steps: usize,
    df_win_toks: usize,
    df_win_secs: f64,
    df_windows_passed: usize,
    mtp_steps_since_probe: usize,
    mtp_reprobe_interval: usize,
    mtp_ema_al: f64,
    mtp_ema_secs: Option<f64>,
    default_step_ratio: f64,
    ratio_bounds: (f64, f64),
}

impl AdaptivePolicy {
    pub(super) fn new(first_tok: TokenId, _prompt_len: usize, stochastic: bool) -> Self {
        let mtp_ema_al = if stochastic { 1.70 } else { 1.85 };
        Self::with_fallback(first_tok, mtp_ema_al, DEFAULT_STEP_TIME_RATIO, (1.4, 2.6))
    }

    pub(super) fn new_l1_fallback(first_tok: TokenId) -> Self {
        Self::with_fallback(first_tok, 1.0, 2.75, (1.8, 4.0))
    }

    fn with_fallback(
        first_tok: TokenId,
        fallback_al: f64,
        default_step_ratio: f64,
        ratio_bounds: (f64, f64),
    ) -> Self {
        let in_tool_call = first_tok.0 == TOOL_CALL_OPEN_ID;
        let in_code_fence = !in_tool_call && is_code_fence(first_tok.0);
        // Hardware-agnostic prior: expected fallback accepted tokens/step (`1 + acc` or `1.0`).
        // Throughput comparison uses dimensionless `(df_al / df_secs)` vs `(fb_al / fb_secs)`
        // so switching works identically on M1 Pro, loaded M1 Max, and M3 Ultra.
        Self {
            active: if in_tool_call {
                ActiveDrafter::Mtp
            } else {
                ActiveDrafter::DFlash
            },
            in_tool_call,
            in_code_fence,
            df_win_steps: 0,
            df_win_toks: 0,
            df_win_secs: 0.0,
            df_windows_passed: 0,
            mtp_steps_since_probe: 0,
            mtp_reprobe_interval: MTP_REPROBE_MIN_INTERVAL,
            mtp_ema_al: fallback_al,
            mtp_ema_secs: None,
            default_step_ratio,
            ratio_bounds,
        }
    }

    pub(super) fn observe_dflash(&mut self, emitted: &[TokenId], step_secs: f64) -> bool {
        let mut saw_tool_open = false;
        for &tok in emitted {
            if tok.0 == TOOL_CALL_OPEN_ID {
                self.in_tool_call = true;
                saw_tool_open = true;
            } else if tok.0 == TOOL_CALL_CLOSE_ID {
                self.in_tool_call = false;
            } else if !self.in_tool_call && is_code_fence(tok.0) {
                self.in_code_fence = !self.in_code_fence;
            }
        }
        if saw_tool_open {
            self.switch_to_mtp(false);
            return true;
        }
        self.df_win_steps += 1;
        self.df_win_toks += emitted.len();
        self.df_win_secs += step_secs;
        let (eval_win, ratio) = if self.in_code_fence {
            (DFLASH_CODE_EVAL_WINDOW, SWITCH_TO_MTP_CODE_RATIO)
        } else {
            (DFLASH_EVAL_WINDOW, SWITCH_TO_MTP_RATIO)
        };
        if self.df_win_steps >= eval_win {
            #[allow(clippy::cast_precision_loss)]
            let df_al = (self.df_win_toks as f64) / (self.df_win_steps as f64);
            #[allow(clippy::cast_precision_loss)]
            let df_step_secs = (self.df_win_secs / (self.df_win_steps as f64)).max(1e-6);
            let time_ratio = self.mtp_ema_secs.map_or(self.default_step_ratio, |m| {
                (df_step_secs / m).clamp(self.ratio_bounds.0, self.ratio_bounds.1)
            });
            let min_df_al = self.mtp_ema_al * time_ratio * ratio;
            self.reset_dflash_window();
            if df_al < min_df_al {
                // Back off exponentially if DFlash2 failed immediately on its first probe window.
                let backoff = self.df_windows_passed == 0;
                self.switch_to_mtp(backoff);
                return true;
            }
            self.df_windows_passed += 1;
            self.mtp_reprobe_interval = MTP_REPROBE_MIN_INTERVAL;
        }
        false
    }

    pub(super) fn observe_mtp(&mut self, emitted: &[TokenId], step_secs: f64) -> bool {
        let (mut saw_think_close, mut saw_tool_open, mut saw_tool_close, mut saw_code_open) =
            (false, false, false, false);
        for &tok in emitted {
            if tok.0 == TOOL_CALL_OPEN_ID {
                self.in_tool_call = true;
                saw_tool_open = true;
            } else if tok.0 == TOOL_CALL_CLOSE_ID {
                self.in_tool_call = false;
                saw_tool_close = true;
            } else if tok.0 == THINK_CLOSE_ID {
                saw_think_close = true;
            } else if !self.in_tool_call && is_code_fence(tok.0) {
                self.in_code_fence = !self.in_code_fence;
                if self.in_code_fence {
                    saw_code_open = true;
                }
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let step_al = (emitted.len() as f64).clamp(1.0, 2.0);
        let s = step_secs.max(1e-6);
        self.mtp_ema_al = 0.85 * self.mtp_ema_al + 0.15 * step_al;
        self.mtp_ema_secs = Some(self.mtp_ema_secs.map_or(s, |prev| 0.85 * prev + 0.15 * s));
        if self.in_tool_call || saw_tool_open || saw_tool_close {
            // Reset probe timer inside/across parallel `<tool_call>...</tool_call>\n<tool_call>`
            // bursts so consecutive tool calls never trigger a spurious mid-burst `DFlash2` probe.
            self.mtp_steps_since_probe = 0;
        } else {
            self.mtp_steps_since_probe += 1;
        }
        if saw_think_close || saw_code_open {
            self.mtp_reprobe_interval = MTP_REPROBE_MIN_INTERVAL;
        }
        if !self.in_tool_call
            && !saw_tool_open
            && !saw_tool_close
            && (saw_think_close
                || saw_code_open
                || self.mtp_steps_since_probe >= self.mtp_reprobe_interval)
        {
            self.active = ActiveDrafter::DFlash;
            self.reset_dflash_window();
            self.df_windows_passed = 0;
            self.mtp_steps_since_probe = 0;
            return true;
        }
        false
    }

    fn reset_dflash_window(&mut self) {
        self.df_win_steps = 0;
        self.df_win_toks = 0;
        self.df_win_secs = 0.0;
    }

    fn switch_to_mtp(&mut self, backoff_probe: bool) {
        self.active = ActiveDrafter::Mtp;
        self.reset_dflash_window();
        self.df_windows_passed = 0;
        self.mtp_steps_since_probe = 0;
        if backoff_probe {
            self.mtp_reprobe_interval =
                (self.mtp_reprobe_interval.saturating_mul(2)).min(MTP_REPROBE_MAX_INTERVAL);
        } else {
            self.mtp_reprobe_interval = MTP_REPROBE_MIN_INTERVAL;
        }
    }
}

pub(super) struct DeferredSync {
    pub(super) mtp_hiddens: Vec<Tensor>,
    pub(super) mtp_tokens: Vec<TokenId>,
    pub(super) dflash_taps: Vec<Tensor>,
    pub(super) dflash_tap_tokens: usize,
}

impl DeferredSync {
    pub(super) const fn new() -> Self {
        Self {
            mtp_hiddens: Vec::new(),
            mtp_tokens: Vec::new(),
            dflash_taps: Vec::new(),
            dflash_tap_tokens: 0,
        }
    }

    pub(super) fn flush_mtp(
        &mut self,
        mtp: &MtpDraftModel,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        mtp_state: &mut HotMtpState,
    ) -> Result<(), ModelError> {
        if self.mtp_tokens.is_empty() {
            return Ok(());
        }
        let cat = concat_seq_axis1(backend, &self.mtp_hiddens)?;
        mtp_state.ingest_prefill_substep(mtp, model, backend, &cat, &self.mtp_tokens)?;
        self.mtp_hiddens.clear();
        self.mtp_tokens.clear();
        Ok(())
    }

    pub(super) fn flush_dflash(
        &mut self,
        dflash: &DFlash2DraftModel,
        backend: &MlxBackend,
        ring: &mut DFlashKvRing,
    ) -> Result<(), ModelError> {
        if self.dflash_taps.is_empty() {
            return Ok(());
        }
        let cat = concat_seq_axis1(backend, &self.dflash_taps)?;
        dflash.append_context_hidden(backend, &cat, ring)?;
        self.dflash_taps.clear();
        self.dflash_tap_tokens = 0;
        Ok(())
    }
}

fn concat_seq_axis1(backend: &MlxBackend, parts: &[Tensor]) -> Result<Tensor, ModelError> {
    if parts.is_empty() {
        return Err(ModelError::InvalidShape("empty concat sequence".into()));
    }
    // Balanced binary-tree reduction avoids O(N^2) copies when flushing 100+ deferred steps.
    let mut level: Vec<Tensor> = parts.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut iter = level.into_iter();
        while let Some(a) = iter.next() {
            if let Some(b) = iter.next() {
                next.push(backend.concat2(&a, &b, 1)?);
            } else {
                next.push(a);
            }
        }
        level = next;
    }
    level
        .into_iter()
        .next()
        .ok_or_else(|| ModelError::InvalidShape("empty concat level".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_policy_routes_tool_calls_to_mtp_and_reprobes_on_think_close() {
        let mut p = AdaptivePolicy::new(TokenId(TOOL_CALL_OPEN_ID), 18_000, false);
        assert_eq!(p.active, ActiveDrafter::Mtp);
        for _ in 0..30 {
            assert!(!p.observe_mtp(&[TokenId(100), TokenId(101)], 0.026));
        }
        // Closing a tool call resets the probe timer so parallel tool calls never flap to DFlash2.
        assert!(!p.observe_mtp(&[TokenId(TOOL_CALL_CLOSE_ID), TokenId(198)], 0.026));
        assert_eq!(p.active, ActiveDrafter::Mtp);
        assert!(p.observe_mtp(&[TokenId(THINK_CLOSE_ID), TokenId(42)], 0.026));
        assert_eq!(p.active, ActiveDrafter::DFlash);
        for _ in 0..(DFLASH_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1), TokenId(2)], 0.055));
        }
        assert!(p.observe_dflash(&[TokenId(5), TokenId(6)], 0.055));
        assert_eq!(p.active, ActiveDrafter::Mtp);
    }

    #[test]
    fn adaptive_policy_backs_off_on_prose_and_triggers_on_open_code_fence() {
        let mut p = AdaptivePolicy::new(TokenId(42), 60_000, false);
        assert_eq!(p.active, ActiveDrafter::DFlash);
        // Fail initial DFlash2 window (prose) -> switch to MTP and back off interval 24 -> 48.
        for _ in 0..(DFLASH_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1), TokenId(2)], 0.055));
        }
        assert!(p.observe_dflash(&[TokenId(3), TokenId(4)], 0.055));
        assert_eq!(p.active, ActiveDrafter::Mtp);
        assert_eq!(p.mtp_reprobe_interval, 48);

        // Stay in MTP for 47 steps; step 48 re-probes DFlash2.
        for _ in 0..47 {
            assert!(!p.observe_mtp(&[TokenId(10), TokenId(11)], 0.028));
        }
        assert!(p.observe_mtp(&[TokenId(10), TokenId(11)], 0.028));
        assert_eq!(p.active, ActiveDrafter::DFlash);

        // Fail probe immediately -> backs off 48 -> 96.
        for _ in 0..(DFLASH_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1), TokenId(2)], 0.055));
        }
        assert!(p.observe_dflash(&[TokenId(3), TokenId(4)], 0.055));
        assert_eq!(p.mtp_reprobe_interval, 96);

        // Opening triple-backtick code fence immediately resets backoff and enters DFlash2.
        assert!(p.observe_mtp(&[TokenId(CODE_FENCE_ID), TokenId(99)], 0.028));
        assert_eq!(p.active, ActiveDrafter::DFlash);
        assert!(p.in_code_fence);
        assert_eq!(p.mtp_reprobe_interval, MTP_REPROBE_MIN_INTERVAL);

        // Closing code fence while in MTP must NOT spuriously re-probe DFlash2.
        p.switch_to_mtp(false);
        assert!(!p.observe_mtp(&[TokenId(CODE_FENCE_ID), TokenId(198)], 0.028));
        assert_eq!(p.active, ActiveDrafter::Mtp);
        assert!(!p.in_code_fence);
    }

    #[test]
    fn adaptive_policy_is_hardware_bandwidth_invariant() {
        // 2x slower chip (e.g. M1 Pro / loaded Mac): DFlash2 AL=4.5 stays active despite ~41 tok/s.
        let mut slow = AdaptivePolicy::new(TokenId(42), 16_000, false);
        let five = [TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5)];
        for _ in 0..DFLASH_EVAL_WINDOW {
            assert!(!slow.observe_dflash(&five, 0.110));
        }
        assert_eq!(slow.active, ActiveDrafter::DFlash);

        // 2x faster chip (e.g. M3 Ultra): low-AL prose (2.0 tok/step) still drops to MTP despite 77 tok/s.
        let mut fast = AdaptivePolicy::new(TokenId(42), 16_000, false);
        for _ in 0..(DFLASH_EVAL_WINDOW - 1) {
            assert!(!fast.observe_dflash(&[TokenId(1), TokenId(2)], 0.026));
        }
        assert!(fast.observe_dflash(&[TokenId(1), TokenId(2)], 0.026));
        assert_eq!(fast.active, ActiveDrafter::Mtp);
    }
}
