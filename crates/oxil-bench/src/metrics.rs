//! Benchmark metrics and statistical quality gates for scientific validation.

use serde::Serialize;

/// Percentile latency summary in milliseconds.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct LatencySummary {
    /// Median latency (p50) in milliseconds.
    pub p50_ms: f64,
    /// Tail latency (p95) in milliseconds.
    pub p95_ms: f64,
}

impl LatencySummary {
    /// Computes p50 and p95 percentiles from a non-empty slice of samples in milliseconds.
    #[must_use]
    pub fn from_samples(samples: &[f64]) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        Some(Self {
            p50_ms: percentile(&sorted, 0.50),
            p95_ms: percentile(&sorted, 0.95),
        })
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Quality integrity gate preventing silent accuracy regression.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct QualityGate {
    /// Maximum allowed KL divergence against exact reference logits.
    pub max_kl_divergence: f64,
}

impl QualityGate {
    /// Returns `true` iff the observed KL divergence is finite and within budget.
    #[must_use]
    pub fn passes(self, observed_kl: f64) -> bool {
        observed_kl.is_finite() && observed_kl >= 0.0 && observed_kl <= self.max_kl_divergence
    }
}

/// Structured summary printed by `oxil-bench`.
#[derive(Debug, Serialize)]
pub struct SmokeBenchReport {
    /// Underlying `libmlx` version string.
    pub mlx_version: String,
    /// Matrix dimension tested on the Metal GPU.
    pub matmul_dim: usize,
    /// Latency summary over measured iterations.
    pub matmul_latency: LatencySummary,
    /// Maximum absolute error against the analytical matmul result.
    pub max_abs_error: f64,
    /// Whether numerical accuracy passed the configured [`QualityGate`].
    pub quality_gate_passed: bool,
    /// Process `phys_footprint` in bytes after evaluation.
    pub phys_footprint_bytes: u64,
}
