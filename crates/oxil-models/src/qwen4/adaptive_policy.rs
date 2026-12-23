//! Switching policy and zero-overhead deferred state sync for dual-drafter decoding
//! (`DFlash2 L=8` <-> `Lightning MTP k=1`).

use std::collections::HashSet;

use oxil_backend::{MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::dflash_decode::verify_greedy_chain;
use crate::qwen4::direct_scratch::DecodeScratchGuard;
use crate::qwen4::direct_spec_ops::{VerifyBackendState, sync_direct_qwen4};
use crate::qwen4::hot_mtp::HotMtpState;
use crate::qwen4::mtp::MtpDraftModel;
use crate::qwen4::mtp_sampled::{MtpSampleConfig, SparseDist, SplitMixRng};

/// Qwen4 `<tool_call>` opening token (`RadixArk DFlash2` low-AL zone vs `100%` MTP).
pub(super) const TOOL_CALL_OPEN_ID: u32 = 248_058;
/// Qwen4 `</tool_call>` closing token.
pub(super) const TOOL_CALL_CLOSE_ID: u32 = 248_059;
/// Qwen4 `<think>` opening token (reasoning traces oscillate between hard steps and structured derivations).
pub(super) const THINK_OPEN_ID: u32 = 248_068;
/// Qwen4 `</think>` closing token (often immediately followed by high-AL code output).
pub(super) const THINK_CLOSE_ID: u32 = 248_069;
/// Qwen4 triple-backtick code-fence tokens (`"```"` and `" ```"` in `tiktoken.model`).
const CODE_FENCE_ID: u32 = 71_093;
const SPACE_CODE_FENCE_ID: u32 = 52_451;
/// Consecutive `DFlash2` steps evaluated outside code blocks before dropping down to `MTP`.
const DFLASH_EVAL_WINDOW: usize = 6;
/// Evaluation window for long-context (`> 2048` tok) non-code prose: kept at 6 steps so
/// transient 1-2 step variance never ejects DFlash2 into a slow fallback on 16K-500K prompts.
const DFLASH_LONG_CTX_EVAL_WINDOW: usize = 6;
/// Wider evaluation window inside fenced code blocks so one hard line never ejects `DFlash2`.
const DFLASH_CODE_EVAL_WINDOW: usize = 8;
/// Wider evaluation window under stochastic sampling (`temperature > 0.0`) or `<think>` traces.
const DFLASH_STOCHASTIC_EVAL_WINDOW: usize = 10;
/// Initial `MTP` steps inside fenced complex code blocks before re-probing `DFlash2` (`12 -> 24`).
const MTP_CODE_REPROBE_INTERVAL: usize = 12;
/// Initial `MTP` steps outside fenced code (prose / `<tool_call>` header) before re-probing `DFlash2`.
const MTP_REPROBE_MIN_INTERVAL: usize = 24;
/// Maximum exponential-backoff interval (`24 -> 48`) so recovery after low-AL prose is fast.
const MTP_REPROBE_MAX_INTERVAL: usize = 48;
/// Max deferred tokens queued before a single batched 1-layer `HotMtpState` catch-up flush.
pub(super) const MAX_DEFERRED_MTP_TOKENS: usize = 1_024;
/// Max deferred tap tokens queued before a single batched `DFlashKvRing` catch-up flush.
pub(super) const MAX_DEFERRED_DFLASH_TOKENS: usize = 512;
/// Calibrated short-context `DFlash2 / MTP` step-cost ratio (Direct Metal `~27ms / ~20ms`).
const DEFAULT_STEP_TIME_RATIO: f64 = 1.35;
/// Calibrated short-context `DFlash2 / L=1` step-cost ratio.
const DEFAULT_L1_STEP_TIME_RATIO: f64 = 1.85;
/// Chip-aware long-context (`> 2048` tok sparse QSA) priors for `(DFlash2/MTP, DFlash2/L1)` step
/// latency so Apple9/Apple10+ NAX never over-penalizes DFlash2 at 18K+ context!
fn long_ctx_step_ratios() -> (f64, f64) {
    let caps = oxil_backend::oxil_metal::probe_caps();
    if caps.has_metal4_nax {
        (1.18, 1.48)
    } else if caps.has_metal32_bfloat {
        (1.25, 1.58)
    } else {
        (1.35, 1.75)
    }
}
/// Relative margin below `MTP` expected tok/s before switching `DFlash2 -> MTP` (prose / code).
const SWITCH_TO_MTP_RATIO: f64 = 0.88;
const SWITCH_TO_MTP_CODE_RATIO: f64 = 0.78;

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
#[allow(clippy::struct_excessive_bools)]
pub(super) struct AdaptivePolicy {
    pub(super) active: ActiveDrafter,
    stochastic: bool,
    long_ctx: bool,
    in_tool_call: bool,
    in_code_fence: bool,
    in_think: bool,
    df_win_steps: usize,
    df_win_toks: usize,
    df_windows_passed: usize,
    df_low_streak: usize,
    mtp_steps_since_probe: usize,
    mtp_reprobe_interval: usize,
    mtp_ema_al: f64,
    mtp_observed: bool,
    step_ratio: f64,
}

impl AdaptivePolicy {
    pub(super) fn new(first_tok: TokenId, prompt_len: usize, stochastic: bool) -> Self {
        let ratio = if prompt_len > 2_048 {
            long_ctx_step_ratios().0
        } else {
            DEFAULT_STEP_TIME_RATIO
        };
        Self::with_step_ratio(first_tok, prompt_len, stochastic, ratio)
    }

    /// `DFlash2 <-> MTP` policy with an explicit `DFlash2 / MTP` step-cost ratio. Decisions depend
    /// only on this ratio and the token stream, so lockstep ranks given the same value stay in sync.
    pub(super) fn with_step_ratio(
        first_tok: TokenId,
        prompt_len: usize,
        stochastic: bool,
        step_ratio: f64,
    ) -> Self {
        let mtp_ema_al = if stochastic { 1.70 } else { 1.85 };
        let long_ctx = prompt_len > 2_048;
        Self::with_fallback(first_tok, stochastic, long_ctx, mtp_ema_al, step_ratio)
    }

    pub(super) fn new_l1_fallback(first_tok: TokenId, prompt_len: usize, stochastic: bool) -> Self {
        let long_ctx = prompt_len > 2_048;
        let ratio = if long_ctx {
            long_ctx_step_ratios().1
        } else {
            DEFAULT_L1_STEP_TIME_RATIO
        };
        Self::with_fallback(first_tok, stochastic, long_ctx, 1.0, ratio)
    }

    fn with_fallback(
        first_tok: TokenId,
        stochastic: bool,
        long_ctx: bool,
        fallback_al: f64,
        step_ratio: f64,
    ) -> Self {
        let in_tool_call = first_tok.0 == TOOL_CALL_OPEN_ID;
        let in_code_fence = !in_tool_call && is_code_fence(first_tok.0);
        let in_think = first_tok.0 == THINK_OPEN_ID;
        // Hardware-agnostic prior: expected fallback accepted tokens/step (`1 + acc` or `1.0`).
        // Throughput comparison is `df_al` vs `fb_al * step_ratio` (dimensionless, no wall clock).
        Self {
            active: if in_tool_call {
                ActiveDrafter::Mtp
            } else {
                ActiveDrafter::DFlash
            },
            stochastic,
            long_ctx,
            in_tool_call,
            in_code_fence,
            in_think,
            df_win_steps: 0,
            df_win_toks: 0,
            df_windows_passed: 0,
            df_low_streak: 0,
            mtp_steps_since_probe: 0,
            mtp_reprobe_interval: MTP_REPROBE_MIN_INTERVAL,
            mtp_ema_al: fallback_al,
            mtp_observed: false,
            step_ratio,
        }
    }

    /// Seeds initial `<think>` state from the prompt tail (e.g. `<|im_start|>assistant\n<think>\n`)
    /// so algorithmic reasoning blocks do not prematurely eject `DFlash2` on a single hard window.
    pub(super) fn seed_prompt_context(&mut self, prompt_tail: &[TokenId], first_tok: TokenId) {
        let mut thinking = false;
        for &tok in prompt_tail {
            if tok.0 == THINK_OPEN_ID {
                thinking = true;
            } else if tok.0 == THINK_CLOSE_ID {
                thinking = false;
            }
        }
        if first_tok.0 == THINK_OPEN_ID {
            thinking = true;
        } else if first_tok.0 == THINK_CLOSE_ID {
            thinking = false;
        }
        self.in_think = thinking;
    }

    /// Observes tokens emitted by `SuffixLookup` (`SAM`) without blaming `DFlash2`'s EMA window
    /// for a lookup miss, while keeping `<tool_call>`, `<think>`, and code-fence state synchronized.
    pub(super) fn observe_lookup(&mut self, emitted: &[TokenId]) -> bool {
        let mut saw_tool_open = false;
        for &tok in emitted {
            if tok.0 == TOOL_CALL_OPEN_ID {
                self.in_tool_call = true;
                saw_tool_open = true;
            } else if tok.0 == TOOL_CALL_CLOSE_ID {
                self.in_tool_call = false;
            } else if tok.0 == THINK_OPEN_ID {
                self.in_think = true;
            } else if tok.0 == THINK_CLOSE_ID {
                self.in_think = false;
            } else if !self.in_tool_call && is_code_fence(tok.0) {
                self.in_code_fence = !self.in_code_fence;
            }
        }
        if saw_tool_open {
            self.switch_to_mtp(false);
            return true;
        }
        false
    }

    /// `_step_secs` is deliberately ignored: wall-clock latency must never steer the policy.
    pub(super) fn observe_dflash(&mut self, emitted: &[TokenId], _step_secs: f64) -> bool {
        let mut saw_tool_open = false;
        for &tok in emitted {
            if tok.0 == TOOL_CALL_OPEN_ID {
                self.in_tool_call = true;
                saw_tool_open = true;
            } else if tok.0 == TOOL_CALL_CLOSE_ID {
                self.in_tool_call = false;
            } else if tok.0 == THINK_OPEN_ID {
                self.in_think = true;
            } else if tok.0 == THINK_CLOSE_ID {
                self.in_think = false;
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
        // Treat fenced code, long `<tool_call>` bodies, and `<think>` reasoning traces with wider
        // tolerance so brief high-entropy steps never prematurely eject `DFlash2` to `MTP` (`k=1`).
        // Also require a 2-window streak at long context (`> 2048` tok) so short 20-token hot turns
        // never pay the 28 ms `mtp_state.ensure_synced()` cliff mid-sentence.
        let code_like = self.in_code_fence || self.in_tool_call || self.in_think;
        let wide_win = self.stochastic || (self.in_think && !self.in_tool_call);
        let require_streak = wide_win || self.long_ctx;
        let (eval_win, ratio) = if wide_win {
            (
                DFLASH_STOCHASTIC_EVAL_WINDOW,
                if code_like {
                    SWITCH_TO_MTP_CODE_RATIO
                } else {
                    SWITCH_TO_MTP_RATIO
                },
            )
        } else if code_like {
            (DFLASH_CODE_EVAL_WINDOW, SWITCH_TO_MTP_CODE_RATIO)
        } else if self.long_ctx {
            (DFLASH_LONG_CTX_EVAL_WINDOW, SWITCH_TO_MTP_RATIO)
        } else {
            (DFLASH_EVAL_WINDOW, SWITCH_TO_MTP_RATIO)
        };
        if self.df_win_steps >= eval_win {
            #[allow(clippy::cast_precision_loss)]
            let df_al = (self.df_win_toks as f64) / (self.df_win_steps as f64);
            let min_df_al = self.mtp_ema_al * self.step_ratio * ratio;
            self.reset_dflash_window();
            if df_al < min_df_al {
                if require_streak {
                    self.df_low_streak += 1;
                    if self.df_low_streak < 2 {
                        return false;
                    }
                }
                // Only back off on a failed re-probe once MTP has actually run.
                let backoff = self.df_windows_passed == 0 && self.mtp_observed;
                self.switch_to_mtp(backoff);
                return true;
            }
            self.df_low_streak = 0;
            self.df_windows_passed += 1;
            self.mtp_reprobe_interval =
                if (self.in_code_fence || self.in_think) && !self.in_tool_call {
                    MTP_CODE_REPROBE_INTERVAL
                } else {
                    MTP_REPROBE_MIN_INTERVAL
                };
        }
        false
    }

    pub(super) fn observe_mtp(&mut self, emitted: &[TokenId], _step_secs: f64) -> bool {
        let (mut saw_think_close, mut saw_tool_open, mut saw_tool_close, mut saw_code_open) =
            (false, false, false, false);
        for &tok in emitted {
            if tok.0 == TOOL_CALL_OPEN_ID {
                self.in_tool_call = true;
                saw_tool_open = true;
            } else if tok.0 == TOOL_CALL_CLOSE_ID {
                self.in_tool_call = false;
                saw_tool_close = true;
            } else if tok.0 == THINK_OPEN_ID {
                self.in_think = true;
            } else if tok.0 == THINK_CLOSE_ID {
                self.in_think = false;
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
        self.mtp_ema_al = 0.85 * self.mtp_ema_al + 0.15 * step_al;
        self.mtp_observed = true;
        if saw_tool_open || saw_tool_close {
            // Reset probe timer on `<tool_call>` / `</tool_call>` boundaries so short tool calls
            // and consecutive parallel tool-call bursts stay in MTP, while long `write`/`edit`
            // code-body tool calls (> `MTP_REPROBE_MIN_INTERVAL` steps) re-probe `DFlash2`!
            self.mtp_steps_since_probe = 0;
        } else {
            self.mtp_steps_since_probe += 1;
        }
        if saw_think_close || saw_code_open {
            self.mtp_reprobe_interval = MTP_REPROBE_MIN_INTERVAL;
        }
        if !saw_tool_open
            && !saw_tool_close
            && (saw_think_close
                || saw_code_open
                || self.mtp_steps_since_probe >= self.mtp_reprobe_interval)
        {
            self.active = ActiveDrafter::DFlash;
            self.reset_dflash_window();
            self.df_windows_passed = 0;
            self.df_low_streak = 0;
            self.mtp_steps_since_probe = 0;
            return true;
        }
        false
    }

    fn reset_dflash_window(&mut self) {
        self.df_win_steps = 0;
        self.df_win_toks = 0;
    }

    fn switch_to_mtp(&mut self, backoff_probe: bool) {
        self.active = ActiveDrafter::Mtp;
        self.reset_dflash_window();
        self.df_windows_passed = 0;
        self.df_low_streak = 0;
        self.mtp_steps_since_probe = 0;
        let min_iv = if (self.in_code_fence || self.in_think) && !self.in_tool_call {
            MTP_CODE_REPROBE_INTERVAL
        } else {
            MTP_REPROBE_MIN_INTERVAL
        };
        if backoff_probe {
            self.mtp_reprobe_interval = (self.mtp_reprobe_interval.saturating_mul(2))
                .clamp(min_iv, MTP_REPROBE_MAX_INTERVAL);
        } else {
            self.mtp_reprobe_interval = min_iv;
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

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_mtp_k1_direct_or_mlx(
    model: &Qwen4MoeModel,
    dflash: &DFlash2DraftModel,
    backend: &MlxBackend,
    verify_toks: [TokenId; 2],
    target_cache: &mut Qwen4Cache,
    sample_cfg: Option<MtpSampleConfig>,
    prng: Option<&mut SplitMixRng>,
    q_dist: Option<&SparseDist>,
    seen_tokens: Option<&HashSet<u32>>,
    scratch: &mut DecodeScratchGuard,
) -> Result<(usize, TokenId, Tensor, VerifyBackendState), ModelError> {
    let tap_layers = &dflash.config().target_layer_ids;
    let draft_tok = verify_toks[1];
    let accept_stochastic = |logits: &Tensor,
                             cfg: MtpSampleConfig,
                             r: &mut SplitMixRng,
                             q: &SparseDist|
     -> Result<(usize, TokenId), ModelError> {
        let p = SparseDist::from_tensor_rows_penalized(
            backend,
            logits,
            2,
            cfg,
            seen_tokens,
            &[draft_tok],
        )?;
        let (q_d, p_d) = (q.prob(draft_tok.0).max(1e-12), p[0].prob(draft_tok.0));
        if p_d > 0.0 && (p_d >= q_d || r.next_unit() * q_d < p_d) {
            Ok((1, TokenId(p[1].sample(r))))
        } else {
            Ok((0, TokenId(p[0].sample_residual(q, r))))
        }
    };
    if let Some(dir) = model.try_forward_verify_direct_cached(
        backend,
        &verify_toks,
        &[-1, 0],
        target_cache,
        tap_layers,
        dflash.tap_mode(),
        sample_cfg.is_some(),
        true,
        Some(&mut scratch.qwen4_caches),
    )? {
        let (acc, fix) = if let (Some(cfg), Some(r), Some(q), Some(logits)) =
            (sample_cfg, prng, q_dist, dir.logits.as_ref())
        {
            accept_stochastic(logits, cfg, r, q)?
        } else {
            let ids: Vec<i32> = dir
                .argmax_tokens
                .iter()
                .map(|&id| i32::try_from(id).unwrap_or(0))
                .collect();
            verify_greedy_chain(&[draft_tok], &ids)?
        };
        let h = dir
            .target_hiddens
            .ok_or_else(|| ModelError::InvalidShape("missing direct MTP target_hiddens".into()))?;
        return Ok((acc, fix, h, VerifyBackendState::Direct(Box::new(dir.state))));
    }
    sync_direct_qwen4()?;
    scratch.invalidate_qwen4();
    let (logits, target_hiddens, verify_state, maybe_taps) = model.forward_verify_batch_tapped(
        backend,
        &verify_toks,
        target_cache,
        tap_layers,
        dflash.tap_mode(),
    )?;
    let (acc, fix) = if let (Some(cfg), Some(r), Some(q)) = (sample_cfg, prng, q_dist) {
        accept_stochastic(&logits, cfg, r, q)?
    } else {
        verify_greedy_chain(&[draft_tok], &backend.argmax_tokens(&logits)?)?
    };
    Ok((
        acc,
        fix,
        target_hiddens,
        VerifyBackendState::Mlx {
            state: verify_state,
            taps: maybe_taps,
            used_tree: false,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Host-independent policy: chip priors never leak into the assertions.
    fn policy(first_tok: TokenId, prompt_len: usize, stochastic: bool) -> AdaptivePolicy {
        AdaptivePolicy::with_step_ratio(first_tok, prompt_len, stochastic, DEFAULT_STEP_TIME_RATIO)
    }

    #[test]
    fn adaptive_policy_decisions_ignore_wall_clock() {
        let mut a = policy(TokenId(42), 16_000, false);
        let mut b = policy(TokenId(42), 16_000, false);
        for i in 0..200_u32 {
            let toks = [TokenId(i % 7), TokenId(i % 5)];
            let (x, y) = if a.active == ActiveDrafter::DFlash {
                (a.observe_dflash(&toks, 1e-4), b.observe_dflash(&toks, 9.0))
            } else {
                (a.observe_mtp(&toks, 9.0), b.observe_mtp(&toks, 1e-4))
            };
            assert_eq!((x, a.active), (y, b.active), "diverged at step {i}");
        }
    }

    #[test]
    fn adaptive_policy_routes_tool_calls_to_mtp_and_reprobes_on_think_close() {
        let mut p = policy(TokenId(TOOL_CALL_OPEN_ID), 18_000, false);
        assert_eq!(p.active, ActiveDrafter::Mtp);
        // Short tool-call header (< 24 MTP steps) stays cleanly in MTP.
        for _ in 0..(MTP_REPROBE_MIN_INTERVAL - 1) {
            assert!(!p.observe_mtp(&[TokenId(100), TokenId(101)], 0.026));
        }
        // Long `write`/`edit` tool-call body (>= 24 MTP steps) re-probes DFlash2!
        assert!(p.observe_mtp(&[TokenId(100), TokenId(101)], 0.026));
        assert_eq!(p.active, ActiveDrafter::DFlash);
        // Closing a tool call resets the probe timer so parallel short tool calls stay in MTP.
        p.switch_to_mtp(false);
        assert!(!p.observe_mtp(&[TokenId(TOOL_CALL_CLOSE_ID), TokenId(198)], 0.026));
        assert_eq!(p.active, ActiveDrafter::Mtp);
        assert!(p.observe_mtp(&[TokenId(THINK_CLOSE_ID), TokenId(42)], 0.026));
        assert_eq!(p.active, ActiveDrafter::DFlash);
        for _ in 0..(2 * DFLASH_LONG_CTX_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1), TokenId(2)], 0.055));
        }
        assert!(p.observe_dflash(&[TokenId(5), TokenId(6)], 0.055));
        assert_eq!(p.active, ActiveDrafter::Mtp);
    }

    #[test]
    fn adaptive_policy_backs_off_on_prose_and_triggers_on_open_code_fence() {
        let mut p = policy(TokenId(42), 60_000, false);
        assert_eq!(p.active, ActiveDrafter::DFlash);
        // Fail initial cold DFlash2 2-window streak (before MTP latency measured): stay at min interval 24.
        for _ in 0..(2 * DFLASH_LONG_CTX_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1), TokenId(2)], 0.055));
        }
        assert!(p.observe_dflash(&[TokenId(3), TokenId(4)], 0.055));
        assert_eq!(p.active, ActiveDrafter::Mtp);
        assert_eq!(p.mtp_reprobe_interval, MTP_REPROBE_MIN_INTERVAL);

        // Stay in MTP for 23 steps; step 24 re-probes DFlash2.
        for _ in 0..(MTP_REPROBE_MIN_INTERVAL - 1) {
            assert!(!p.observe_mtp(&[TokenId(10), TokenId(11)], 0.028));
        }
        assert!(p.observe_mtp(&[TokenId(10), TokenId(11)], 0.028));
        assert_eq!(p.active, ActiveDrafter::DFlash);

        // Fail re-probe (2 consecutive windows) once MTP has been measured -> backs off 24 -> 48 (capped).
        for _ in 0..(2 * DFLASH_LONG_CTX_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1), TokenId(2)], 0.055));
        }
        assert!(p.observe_dflash(&[TokenId(3), TokenId(4)], 0.055));
        assert_eq!(p.mtp_reprobe_interval, MTP_REPROBE_MAX_INTERVAL);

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
    fn adaptive_policy_resists_stochastic_temp1_variance_hysteresis() {
        let mut p = policy(TokenId(42), 51_000, true);
        assert_eq!(p.active, ActiveDrafter::DFlash);
        // One unlucky 10-step window at AL=1.8 (temp=1.0 variance) must NOT eject DFlash2!
        for _ in 0..DFLASH_STOCHASTIC_EVAL_WINDOW {
            assert!(!p.observe_dflash(&[TokenId(1), TokenId(2)], 0.070));
        }
        assert_eq!(p.active, ActiveDrafter::DFlash);
        // Recovery window (AL=4.0) clears the streak completely.
        let four = [TokenId(1), TokenId(2), TokenId(3), TokenId(4)];
        for _ in 0..DFLASH_STOCHASTIC_EVAL_WINDOW {
            assert!(!p.observe_dflash(&four, 0.070));
        }
        assert_eq!(p.active, ActiveDrafter::DFlash);
        assert_eq!(p.df_low_streak, 0);
        // Two consecutive low windows (20 steps) cleanly drop down to MTP.
        for _ in 0..(2 * DFLASH_STOCHASTIC_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1), TokenId(2)], 0.070));
        }
        assert!(p.observe_dflash(&[TokenId(1), TokenId(2)], 0.070));
        assert_eq!(p.active, ActiveDrafter::Mtp);
    }

    #[test]
    fn adaptive_policy_is_hardware_bandwidth_invariant() {
        // 2x slower chip (e.g. M1 Pro / loaded Mac): DFlash2 AL=4.5 stays active despite ~41 tok/s.
        let mut slow = policy(TokenId(42), 16_000, false);
        let five = [TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5)];
        for _ in 0..DFLASH_EVAL_WINDOW {
            assert!(!slow.observe_dflash(&five, 0.110));
        }
        assert_eq!(slow.active, ActiveDrafter::DFlash);

        // 2x faster chip (e.g. M3 Ultra): low-AL prose (2.0 tok/step) drops cleanly after 2 windows at 16K context.
        let mut fast = policy(TokenId(42), 16_000, false);
        for _ in 0..(2 * DFLASH_LONG_CTX_EVAL_WINDOW - 1) {
            assert!(!fast.observe_dflash(&[TokenId(1), TokenId(2)], 0.026));
        }
        assert!(fast.observe_dflash(&[TokenId(1), TokenId(2)], 0.026));
        assert_eq!(fast.active, ActiveDrafter::Mtp);

        // Long-context L=1 fallback (no MTP) ejects AL=1.17 prose cleanly after 2 long-ctx windows.
        let mut l1_long = AdaptivePolicy::new_l1_fallback(TokenId(42), 18_000, false);
        for _ in 0..(2 * DFLASH_LONG_CTX_EVAL_WINDOW - 1) {
            assert!(!l1_long.observe_dflash(&[TokenId(1)], 0.040));
        }
        assert!(l1_long.observe_dflash(&[TokenId(1)], 0.040));
        assert_eq!(l1_long.active, ActiveDrafter::Mtp);
    }

    #[test]
    fn adaptive_policy_uses_code_thresholds_inside_long_tool_call_body() {
        let mut p = policy(TokenId(TOOL_CALL_OPEN_ID), 24_000, false);
        for _ in 0..MTP_REPROBE_MIN_INTERVAL {
            let _ = p.observe_mtp(&[TokenId(100), TokenId(101)], 0.026);
        }
        assert_eq!(p.active, ActiveDrafter::DFlash);
        assert!(p.in_tool_call);
        // Inside a long `write()`/`edit()` tool-call body at 24K, DFlash2 uses the wider code window
        // (8 steps, 2-window long-ctx streak) rather than ejecting prematurely.
        for _ in 0..(2 * DFLASH_CODE_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1), TokenId(2)], 0.055));
        }
        assert_eq!(p.active, ActiveDrafter::DFlash);
        assert!(p.observe_dflash(&[TokenId(1), TokenId(2)], 0.055));
        assert_eq!(p.active, ActiveDrafter::Mtp);
    }

    #[test]
    fn adaptive_policy_recovers_faster_inside_complex_code_fence() {
        let mut p = policy(TokenId(CODE_FENCE_ID), 12_000, false);
        assert_eq!(p.active, ActiveDrafter::DFlash);
        assert!(p.in_code_fence);
        // Cold code-fence threshold is `1.85 * 1.35 * 0.78 = 1.948`, so AL=1.0 drops after 2
        // consecutive 8-step long-ctx windows and schedules a fast 12-step MTP re-probe.
        for _ in 0..(2 * DFLASH_CODE_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1)], 0.055));
        }
        assert!(p.observe_dflash(&[TokenId(1)], 0.055));
        assert_eq!(p.active, ActiveDrafter::Mtp);
        assert_eq!(p.mtp_reprobe_interval, MTP_CODE_REPROBE_INTERVAL);
        for _ in 0..(MTP_CODE_REPROBE_INTERVAL - 1) {
            assert!(!p.observe_mtp(&[TokenId(10), TokenId(11)], 0.026));
        }
        assert!(p.observe_mtp(&[TokenId(10), TokenId(11)], 0.026));
        assert_eq!(p.active, ActiveDrafter::DFlash);
        // Failed re-probe inside fenced code backs off `12 -> 24 -> 48` so truly random fenced
        // payloads (e.g. base64/keys) stop thrashing while hard code recovers fast on first drop.
        for _ in 0..(2 * DFLASH_CODE_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1)], 0.055));
        }
        assert!(p.observe_dflash(&[TokenId(1)], 0.055));
        assert_eq!(p.mtp_reprobe_interval, MTP_REPROBE_MIN_INTERVAL);
        for _ in 0..MTP_REPROBE_MIN_INTERVAL {
            let _ = p.observe_mtp(&[TokenId(10), TokenId(11)], 0.026);
        }
        assert_eq!(p.active, ActiveDrafter::DFlash);
        for _ in 0..(2 * DFLASH_CODE_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1)], 0.055));
        }
        assert!(p.observe_dflash(&[TokenId(1)], 0.055));
        assert_eq!(p.mtp_reprobe_interval, MTP_REPROBE_MAX_INTERVAL);
    }

    #[test]
    fn adaptive_policy_lookup_misses_never_eject_dflash() {
        let mut p = policy(TokenId(42), 16_000, false);
        // Even 10 poor SAM steps must never eject DFlash2, while still tracking `<tool_call>`.
        for _ in 0..10 {
            assert!(!p.observe_lookup(&[TokenId(1)]));
        }
        assert_eq!(p.active, ActiveDrafter::DFlash);
        assert!(p.observe_lookup(&[TokenId(TOOL_CALL_OPEN_ID)]));
        assert_eq!(p.active, ActiveDrafter::Mtp);
    }

    #[test]
    fn adaptive_policy_protects_thinking_from_premature_mtp_drop() {
        let mut p = policy(TokenId(42), 2_048, false);
        p.seed_prompt_context(&[TokenId(10), TokenId(THINK_OPEN_ID)], TokenId(42));
        // A single low 10-step window during algorithmic `<think>` must NOT eject `DFlash2`.
        for _ in 0..DFLASH_STOCHASTIC_EVAL_WINDOW {
            assert!(!p.observe_dflash(&[TokenId(1)], 0.036));
        }
        assert_eq!(p.active, ActiveDrafter::DFlash);
        // Only a second consecutive low window drops down to `MTP`, with fast 12-step re-probe.
        for _ in 0..(DFLASH_STOCHASTIC_EVAL_WINDOW - 1) {
            assert!(!p.observe_dflash(&[TokenId(1)], 0.036));
        }
        assert!(p.observe_dflash(&[TokenId(1)], 0.036));
        assert_eq!(p.active, ActiveDrafter::Mtp);
        assert_eq!(p.mtp_reprobe_interval, MTP_CODE_REPROBE_INTERVAL);
        // Closing `</think>` immediately restores `DFlash2` for final code output.
        assert!(p.observe_mtp(&[TokenId(THINK_CLOSE_ID)], 0.024));
        assert_eq!(p.active, ActiveDrafter::DFlash);
        assert!(!p.in_think);
    }
}
