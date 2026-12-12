//! Fail-closed quality drift guard combining early QSA Seam KV L2 and `DeltaS` GDN probes.
//!
//! Scientific grounding & empirical M1 Max calibration (`Qwen4-35B-A3B`):
//! - `DeltaS` (`arXiv:2609.27470`): normalized recurrent-state shift on linear GDN layers.
//! - Early QSA Seam KV (Layer 3): cleanly separates local mid-context edits (`0.05-0.08`,
//!   `KL 0.03-0.23`) from adversarial cross-file rewrites (`0.155`, `KL 0.36`), whereas deep
//!   Layer 39 fluctuates (`0.40-0.56`) even on zero-edit runs (`KL 0.028`).

/// Threshold configuration for fail-closed `HYPIC-Qwen4` quality protection.
#[derive(Debug, Clone, Copy)]
pub struct DriftGuardConfig {
    /// Maximum tolerated relative L2 drift on early QSA seam KV (Layer 3, `F4[seam/2..seam]`).
    /// Calibrated on `Qwen4-35B-A3B`: clean edits observe `0.05-0.08`; adversarial rewrites `>= 0.15`.
    pub max_seam_kv_early_drift: f32,
    /// Optional upper bound on mean normalized `DeltaS` GDN state shift across probe layers.
    /// Calibrated on `Qwen4-35B-A3B`: clean edits observe `0.11-0.19`; adversarial rewrites `>= 0.28`.
    pub max_gdn_state_drift: Option<f32>,
}

impl Default for DriftGuardConfig {
    fn default() -> Self {
        Self {
            max_seam_kv_early_drift: 0.12,
            max_gdn_state_drift: Some(0.25),
        }
    }
}

/// Measured activation and recurrent-state drift collected on the live post-edit seam.
#[derive(Debug, Clone, Copy, Default)]
pub struct DriftObservation {
    /// Relative L2 drift on the first QSA layer's seam KV (Layer 3 on Qwen4-35B).
    pub seam_kv_drift_early: f32,
    /// Relative L2 drift on the deepest QSA layer's seam KV (Layer 39 on Qwen4-35B).
    pub seam_kv_drift_deep: f32,
    /// Maximum relative L2 seam KV drift across all probed QSA layers.
    pub seam_kv_drift_max: f32,
    /// Mean normalized `DeltaS` GDN recurrent-state drift across sampled GDN probe layers.
    pub gdn_state_drift_mean: f32,
    /// Maximum normalized `DeltaS` GDN recurrent-state drift across sampled GDN probe layers.
    pub gdn_state_drift_max: f32,
}

/// Decision returned by [`DriftGuard::evaluate`].
#[derive(Debug, Clone, PartialEq)]
pub enum DriftVerdict {
    /// Observed drift is within safe bounds; algebraic suffix stitching may proceed.
    Accept,
    /// Observed drift exceeded fail-closed bounds; fall back to exact suffix prefill.
    FallbackToExact {
        /// Observed metric that triggered the fallback.
        observed: f32,
        /// Threshold that was violated.
        threshold: f32,
    },
}

/// Evaluates [`DriftObservation`] against [`DriftGuardConfig`] using fail-closed rules.
#[derive(Debug, Clone, Copy, Default)]
pub struct DriftGuard {
    config: DriftGuardConfig,
}

impl DriftGuard {
    /// Creates a new fail-closed drift guard with explicit thresholds.
    #[must_use]
    pub const fn new(config: DriftGuardConfig) -> Self {
        Self { config }
    }

    /// Returns the active threshold configuration.
    #[must_use]
    pub const fn config(&self) -> DriftGuardConfig {
        self.config
    }

    /// Evaluates whether algebraic suffix stitching is safe (`NaN`/infinite values fail closed).
    #[must_use]
    pub fn evaluate(&self, obs: &DriftObservation) -> DriftVerdict {
        if !obs.seam_kv_drift_early.is_finite()
            || obs.seam_kv_drift_early > self.config.max_seam_kv_early_drift
        {
            return DriftVerdict::FallbackToExact {
                observed: obs.seam_kv_drift_early,
                threshold: self.config.max_seam_kv_early_drift,
            };
        }
        if let Some(max_gdn) = self.config.max_gdn_state_drift
            && (!obs.gdn_state_drift_mean.is_finite() || obs.gdn_state_drift_mean > max_gdn)
        {
            return DriftVerdict::FallbackToExact {
                observed: obs.gdn_state_drift_mean,
                threshold: max_gdn,
            };
        }
        DriftVerdict::Accept
    }
}
