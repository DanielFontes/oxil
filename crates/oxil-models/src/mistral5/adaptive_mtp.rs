//! Self-calibrating, 100% lossless multi-depth adaptive MTP governor (`d in 0..=max_depth`).
//!
//! Directly compares measured (or interpolated-until-measured) wall-clock throughput across every
//! candidate depth `d in 0..=max_depth` (`E[tok(d)] / est_ms(d)`) on the exact host Mac and model:
//! - On bandwidth-bound models (native MXFP4 / MLX / OXIL-Lite, `t3/t0 ~ 1.4x`), stays at `d = 3`.
//! - On ALU-heavy sparse MoE quants (e.g. GGUF `IQ3_S` / `IQ2_XXS`, `t3/t0 ~ 2.4x`), selects the
//!   exact throughput-optimal intermediate depth `d = 1` or `d = 2` in moderate-acceptance coding
//!   (`p ~ 0.60..0.82`) instead of collapsing all the way to `d = 0`, drops to `d = 0` (`L = 1`
//!   with zero-replay `sync_mtp_prefill`) on low-acceptance prose, and ramps up to `d = 3` on
//!   high-acceptance repetitive code.
//! - Periodically probes `d = max_depth` while at `d = 0` (backing off `28 -> 44 -> 60` steps) so
//!   mid-reply prose->code transitions re-engage speculation automatically.
//! - Zero quality impact: every `d in 0..=3` preserves exact target distributions.
//!
//! Env overrides:
//! - `OXIL_MTP_ADAPTIVE=0`: disable adaptation (fixed `max_depth`).
//! - `OXIL_MTP_FIXED_DEPTH=0..=3`: force an exact fixed depth (`<= max_depth`).

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy)]
enum EnvPolicy {
    Adaptive,
    FixedMax,
    FixedDepth(u32),
}

fn env_policy() -> EnvPolicy {
    static POLICY: OnceLock<EnvPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        if let Ok(raw) = std::env::var("OXIL_MTP_FIXED_DEPTH")
            && let Ok(d) = raw.trim().parse::<u32>()
        {
            return EnvPolicy::FixedDepth(d.min(3));
        }
        if let Ok(raw) = std::env::var("OXIL_MTP_ADAPTIVE") {
            let s = raw.trim();
            if s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off") {
                return EnvPolicy::FixedMax;
            }
        }
        EnvPolicy::Adaptive
    })
}

/// Per-request lossless adaptive MTP depth controller.
#[derive(Debug, Clone)]
pub struct M5AdaptiveMtp {
    max_depth: u32,
    fixed_override: Option<u32>,
    current_depth: u32,
    p_ema: f64,
    p_trials: u32,
    ms_ema: [f64; 4],
    ms_samples: [u32; 4],
    calibrating_l1: u8,
    steps_at_zero: u32,
    probe_interval: u32,
    probing_steps: u8,
    steps_since_switch: u32,
}

impl M5AdaptiveMtp {
    /// Creates a new governor honoring `OXIL_MTP_ADAPTIVE` and `OXIL_MTP_FIXED_DEPTH`.
    #[must_use]
    pub fn new(max_depth: usize) -> Self {
        let cap = u32::try_from(max_depth.min(3)).unwrap_or(3);
        let fixed_override = match env_policy() {
            EnvPolicy::Adaptive => None,
            EnvPolicy::FixedMax => Some(cap),
            EnvPolicy::FixedDepth(d) => Some(d.min(cap)),
        };
        Self::with_config(cap, fixed_override)
    }

    /// Creates a governor with an explicit override (used by unit tests).
    #[must_use]
    pub const fn with_config(max_depth: u32, fixed_override: Option<u32>) -> Self {
        let cap = if max_depth > 3 { 3 } else { max_depth };
        let initial = match fixed_override {
            Some(d) => {
                if d > cap {
                    cap
                } else {
                    d
                }
            }
            None => cap,
        };
        Self {
            max_depth: cap,
            fixed_override,
            current_depth: initial,
            p_ema: 0.75,
            p_trials: 0,
            ms_ema: [0.0; 4],
            ms_samples: [0; 4],
            calibrating_l1: 0,
            steps_at_zero: 0,
            probe_interval: 28,
            probing_steps: 0,
            steps_since_switch: 0,
        }
    }

    /// Returns the active steady-state depth (`0..=max_depth`).
    #[must_use]
    pub const fn current_depth(&self) -> u32 {
        self.current_depth
    }

    /// Returns the live geometric per-token acceptance probability estimate (`0..=1`).
    #[must_use]
    pub const fn p_ema(&self) -> f64 {
        self.p_ema
    }

    /// Chooses the draft depth (`0..=3`) for the next decode step given `remaining_tokens`.
    #[must_use]
    pub fn next_depth(&self, remaining_tokens: usize) -> u32 {
        let rem_cap = u32::try_from(remaining_tokens.saturating_sub(1)).unwrap_or(self.max_depth);
        let cap = self.max_depth.min(rem_cap);
        if cap == 0 {
            return 0;
        }
        if let Some(fd) = self.fixed_override {
            return fd.min(cap);
        }
        if self.calibrating_l1 > 0 {
            return 0;
        }
        if self.probing_steps > 0 {
            return cap;
        }
        self.current_depth.min(cap)
    }

    /// Updates step timing and unbiased geometric acceptance statistics, then adapts depth.
    pub fn observe(&mut self, depth: u32, proposed: usize, accepted_drafts: usize, step_ms: f64) {
        let d = usize::try_from(depth.min(3)).unwrap_or(0);
        if step_ms.is_finite() && step_ms > 0.05 && step_ms < 5_000.0 {
            let n = self.ms_samples[d];
            self.ms_ema[d] = if n == 0 {
                step_ms
            } else if n == 1 {
                // Drop a cold-SSD page-fault outlier on sample 0 if sample 1 is much faster.
                if step_ms < 0.65 * self.ms_ema[d] {
                    step_ms
                } else {
                    0.5 * self.ms_ema[d] + 0.5 * step_ms
                }
            } else {
                0.75 * self.ms_ema[d] + 0.25 * step_ms
            };
            self.ms_samples[d] = n.saturating_add(1);
        }

        if proposed > 0 {
            // Exact unbiased Bernoulli observation for geometric acceptance probability `p`:
            // only the `accepted_drafts` accepted drafts plus the single rejecting draft (if any)
            // were actually tested against the target distribution.
            let rejected = u32::from(accepted_drafts < proposed);
            let acc_u32 = u32::try_from(accepted_drafts.min(3)).unwrap_or(3);
            let trials = f64::from(acc_u32.saturating_add(rejected).max(1));
            let p_step = f64::from(acc_u32) / trials;
            let alpha = if self.probing_steps > 0 {
                0.55
            } else if self.p_trials < 3 {
                0.45
            } else {
                0.22
            };
            self.p_ema = (1.0 - alpha) * self.p_ema + alpha * p_step;
            self.p_trials = self.p_trials.saturating_add(1);
        }

        if self.fixed_override.is_some() || self.max_depth == 0 {
            return;
        }

        if self.calibrating_l1 > 0 {
            if depth == 0 {
                self.calibrating_l1 -= 1;
                if self.calibrating_l1 == 0 {
                    self.reselect_depth(0.0);
                }
            }
            return;
        }

        if self.probing_steps > 0 {
            if depth > 0 {
                self.probing_steps -= 1;
                if self.probing_steps == 0 {
                    self.reselect_depth(0.03);
                    if self.current_depth > 0 {
                        self.probe_interval = 28;
                    } else {
                        self.probe_interval = (self.probe_interval + 16).min(60);
                    }
                    self.steps_at_zero = 0;
                }
            }
            return;
        }

        if depth == 0 {
            self.steps_at_zero = self.steps_at_zero.saturating_add(1);
            if self.steps_at_zero >= self.probe_interval {
                self.probing_steps = 2;
                self.steps_at_zero = 0;
            }
            return;
        }

        self.steps_since_switch = self.steps_since_switch.saturating_add(1);

        // One-shot 2-step `L=1` calibration whenever acceptance is below the unconditional-win
        // regime (`p < 0.85` -> `E[tok(3)] < 3.19`) and `ms_ema[0]` is not yet measured.
        if self.p_trials >= 3 && self.p_ema < 0.85 && self.ms_samples[0] < 2 {
            self.calibrating_l1 = 2;
            return;
        }

        if self.steps_since_switch >= 4 && self.ms_samples[0] >= 1 {
            self.reselect_depth(0.03);
        }
    }

    fn expected_tokens(&self, d: usize) -> f64 {
        let p = self.p_ema.clamp(0.05, 0.98);
        let mut total = 1.0;
        let mut pow = p;
        for _ in 0..d {
            total += pow;
            pow *= p;
        }
        total
    }

    #[allow(clippy::cast_precision_loss)]
    fn est_ms(&self, d: usize, max_d: usize) -> f64 {
        if self.ms_samples[d] > 0 {
            return self.ms_ema[d].max(0.1);
        }
        let t0 = self.ms_ema[0];
        let t_max = self.ms_ema[max_d];
        if d == 0 || max_d == 0 {
            return t0.max(0.1);
        }
        if d >= max_d {
            return t_max.max(0.1);
        }
        let frac = (d as f64) / (max_d as f64);
        (t0 + (t_max - t0) * frac).max(0.1)
    }

    fn reselect_depth(&mut self, hysteresis: f64) {
        let max_d = usize::try_from(self.max_depth).unwrap_or(0);
        if max_d == 0 || self.ms_samples[0] == 0 || self.ms_samples[max_d] == 0 {
            return;
        }
        let t0 = self.ms_ema[0];
        let t_max = self.ms_ema[max_d];
        // Safety net: `L = 1` (`d = 0`) does strictly less work than `d = max_d`. If `ms_ema[0]`
        // exceeds `ms_ema[max_d]` (e.g. cold SSD page fault during calibration), discard `t0` so
        // it recalibrates warm.
        if t0 > t_max * 1.05 {
            self.ms_samples[0] = 0;
            self.ms_ema[0] = 0.0;
            return;
        }
        for d in 1..max_d {
            if self.ms_samples[d] > 0 && self.ms_ema[d] < t0 * 0.90 {
                self.ms_samples[0] = 0;
                self.ms_ema[0] = 0.0;
                return;
            }
        }
        let cur_d = usize::try_from(self.current_depth.min(self.max_depth)).unwrap_or(0);
        let cur_tps = self.expected_tokens(cur_d) / self.est_ms(cur_d, max_d);
        let mut best_d = cur_d;
        let mut best_tps = cur_tps * (1.0 + hysteresis);
        for d in 0..=max_d {
            if d == cur_d {
                continue;
            }
            let tps = self.expected_tokens(d) / self.est_ms(d, max_d);
            if tps > best_tps {
                best_tps = tps;
                best_d = d;
            }
        }
        let next_d = u32::try_from(best_d).unwrap_or(0);
        if next_d != self.current_depth {
            self.current_depth = next_d;
            self.steps_since_switch = 0;
            self.steps_at_zero = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prose_on_heavy_moe_drops_to_l1_and_probes_back_up_for_code() {
        let mut gov = M5AdaptiveMtp::with_config(3, None);
        assert_eq!(gov.next_depth(100), 3);

        // 3 prose steps at d=3 with low acceptance (~0.45) and heavy MoE verify (73 ms).
        gov.observe(3, 3, 1, 73.0);
        gov.observe(3, 3, 0, 74.0);
        gov.observe(3, 3, 1, 72.0);
        // Triggers 2-step L=1 calibration (26 ms each).
        assert_eq!(gov.next_depth(100), 0);
        gov.observe(0, 0, 0, 26.0);
        assert_eq!(gov.next_depth(100), 0);
        gov.observe(0, 0, 0, 26.0);
        // L=1 (38.5 tok/s) crushes d=3 (~24 tok/s) -> stays at d=0!
        assert_eq!(gov.current_depth(), 0);
        assert_eq!(gov.next_depth(100), 0);

        // Run 28 steps at d=0 until periodic probe triggers.
        for _ in 0..28 {
            assert_eq!(gov.next_depth(100), 0);
            gov.observe(0, 0, 0, 26.0);
        }
        // Now generation enters a repetitive code block -> both probe steps accept 3/3 drafts!
        assert_eq!(gov.next_depth(100), 3);
        gov.observe(3, 3, 3, 73.0);
        assert_eq!(gov.next_depth(100), 3);
        gov.observe(3, 3, 3, 73.0);
        assert!(
            gov.current_depth() >= 2,
            "expected probe to re-enable speculation (d>=2), got d={} (p={:.2})",
            gov.current_depth(),
            gov.p_ema()
        );
    }

    #[test]
    fn bandwidth_bound_mxfp4_or_oxil_lite_stays_at_depth_3() {
        let mut gov = M5AdaptiveMtp::with_config(3, None);
        // Typical OXIL-Lite / MXFP4 timings: t0=20ms, t3=29ms (1.45x ratio), p ~ 0.67.
        gov.observe(3, 3, 2, 29.0);
        gov.observe(3, 3, 1, 29.0);
        gov.observe(3, 3, 2, 29.0);
        // 2-step calibration measures t0=20ms.
        assert_eq!(gov.next_depth(100), 0);
        gov.observe(0, 0, 0, 20.0);
        gov.observe(0, 0, 0, 20.0);
        // d=3 gives ~2.35 tok / 29 ms = 81 tok/s vs L=1 50 tok/s -> stays at d=3!
        assert_eq!(gov.current_depth(), 3);
    }

    #[test]
    fn high_acceptance_skips_calibration_completely() {
        let mut gov = M5AdaptiveMtp::with_config(3, None);
        for _ in 0..10 {
            assert_eq!(gov.next_depth(100), 3);
            gov.observe(3, 3, 3, 73.0);
        }
        assert_eq!(gov.current_depth(), 3);
    }

    #[test]
    fn structured_code_on_heavy_moe_stays_speculative_while_moderate_drops_to_l1() {
        let mut gov = M5AdaptiveMtp::with_config(3, None);
        // p ~ 0.83 on heavy MoE (t0=26ms, t3=73ms): speculative d=2/3 beats L=1 (38.5 tok/s)!
        gov.observe(3, 3, 2, 73.0);
        gov.observe(3, 3, 2, 73.0);
        gov.observe(3, 3, 3, 73.0);
        assert_eq!(gov.next_depth(100), 0);
        gov.observe(0, 0, 0, 26.0);
        gov.observe(0, 0, 0, 26.0);
        assert!(gov.current_depth() >= 2);

        // If acceptance later drops to p ~ 0.45 (prose), drops back to d=0!
        let cur = gov.current_depth();
        for _ in 0..8 {
            gov.observe(cur, cur as usize, 0, 58.0);
        }
        assert_eq!(gov.current_depth(), 0);
    }

    #[test]
    fn intermediate_depth_wins_on_heavy_moe_coding_regime() {
        let mut gov = M5AdaptiveMtp::with_config(3, None);
        // Heavy MoE GGUF (t0=26ms, t1=37ms, t3=68ms) at p ~ 0.68:
        // d=0 -> 38.5 tok/s, d=3 -> 36.2 tok/s (would collapse to d=0 under binary {0,3}),
        // while d=1 -> 1.68 / 37ms = 45.4 tok/s (+18% faster than d=0)!
        gov.observe(3, 3, 2, 68.0);
        gov.observe(3, 3, 1, 68.0);
        gov.observe(3, 3, 2, 68.0);
        assert_eq!(gov.next_depth(100), 0);
        gov.observe(0, 0, 0, 26.0);
        gov.observe(0, 0, 0, 26.0);
        assert_eq!(gov.current_depth(), 1);

        // Real d=1 timings (37 ms) keep d=1 locked in cleanly!
        for _ in 0..5 {
            gov.observe(1, 1, 1, 37.0);
            gov.observe(1, 1, 0, 37.0);
        }
        assert_eq!(gov.current_depth(), 1);
    }

    #[test]
    fn fixed_override_and_remaining_cap_are_respected() {
        let mut gov = M5AdaptiveMtp::with_config(3, Some(2));
        assert_eq!(gov.next_depth(100), 2);
        assert_eq!(gov.next_depth(2), 1);
        assert_eq!(gov.next_depth(1), 0);
        gov.observe(2, 2, 0, 90.0);
        assert_eq!(gov.next_depth(100), 2);
    }

    #[test]
    fn cold_ssd_page_fault_outlier_during_calibration_recovers() {
        let mut gov = M5AdaptiveMtp::with_config(3, None);
        gov.observe(3, 3, 1, 73.0);
        gov.observe(3, 3, 0, 73.0);
        gov.observe(3, 3, 1, 73.0);
        // Step 1 of L=1 calibration hits a cold SSD page fault (220ms), step 2 is warm (26ms).
        assert_eq!(gov.next_depth(100), 0);
        gov.observe(0, 0, 0, 220.0);
        gov.observe(0, 0, 0, 26.0);
        // Outlier dropped -> recognizes L=1 is 26ms and switches to d=0!
        assert_eq!(gov.current_depth(), 0);

        // Even if BOTH calibration steps hit OS stalls (> t3), it invalidates t0 and recovers!
        let mut gov2 = M5AdaptiveMtp::with_config(3, None);
        gov2.observe(3, 3, 1, 73.0);
        gov2.observe(3, 3, 0, 73.0);
        gov2.observe(3, 3, 1, 73.0);
        gov2.observe(0, 0, 0, 180.0);
        gov2.observe(0, 0, 0, 160.0);
        // Poisoned t0 invalidated -> next speculative step triggers fresh calibration!
        gov2.observe(3, 3, 0, 73.0);
        assert_eq!(gov2.next_depth(100), 0);
        gov2.observe(0, 0, 0, 26.0);
        gov2.observe(0, 0, 0, 26.0);
        assert_eq!(gov2.current_depth(), 0);
    }
}
