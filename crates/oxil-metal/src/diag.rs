//! Lock-free Metal command-buffer flight recorder and offset-alignment parity probes.

use crate::{MetalError, ffi};

/// Lock-free Metal command-buffer timing + working-set + macOS thermal/LPM flight recorder.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct PerfDiagSnapshot {
    /// Apple GPU family (`7`=M1, `8`=M2, `9`=M3/M4, `10`=M5).
    pub apple_family: u32,
    /// GPU core count.
    pub gpu_cores: u32,
    /// Effective GPU working set (reflecting any `OXIL_MAX_WORKING_SET_MB` cap).
    pub working_set_bytes: u64,
    /// Native hardware `recommendedMaxWorkingSetSize` in bytes.
    pub hw_working_set_bytes: u64,
    /// Total bytes registered in static weight `MTLResidencySet`s.
    pub weight_residency_bytes: u64,
    /// Hard residency ceiling enforced by `OxilContext`.
    pub max_residency_bytes: u64,
    /// Whether weight residency hit the ceiling (triggering Metal 3 fallback).
    pub residency_capped: bool,
    /// Whether `OxilResidencyHeartbeat` currently holds wired `requestResidency`.
    pub residency_pinned: bool,
    /// Whether `MTL4CommitOptions` feedback handler is enabled (`--gpu-timing` or `OXIL_M4_FEEDBACK=1`).
    pub m4_feedback_enabled: bool,
    /// Live macOS thermal state (`"nominal"`, `"fair"`, `"serious"`, `"critical"`).
    pub thermal_state: String,
    /// Whether macOS Low Power Mode is enabled.
    pub low_power_mode: bool,
    /// Total completed Metal command buffers recorded since startup.
    pub cb_commits: u64,
    /// Subset of completed CBs with valid Metal `GPUStartTime`/`GPUEndTime` timestamps.
    pub cb_gpu_timed_commits: u64,
    /// Mean wall-clock wait duration per CB (`ms`).
    pub cb_mean_wait_ms: f64,
    /// Mean GPU execution duration per CB (`ms`, when timed).
    pub cb_mean_gpu_ms: f64,
    /// Estimated driver/commit overhead per CB (`max(0, wait - gpu)` in `ms`).
    pub cb_overhead_ms: f64,
    /// Peak observed wall-clock CB wait (`ms`).
    pub cb_max_wait_ms: f64,
}

/// Reads the live Metal performance flight recorder (0 ns overhead on the decode hot path).
#[must_use]
pub fn perf_diag_snapshot() -> PerfDiagSnapshot {
    let r = ffi::raw::oxil_metal_perf_diag_snapshot();
    PerfDiagSnapshot {
        apple_family: r.apple_family,
        gpu_cores: r.gpu_cores,
        working_set_bytes: r.working_set_bytes,
        hw_working_set_bytes: r.hw_working_set_bytes,
        weight_residency_bytes: r.weight_residency_bytes,
        max_residency_bytes: r.max_residency_bytes,
        residency_capped: r.residency_capped,
        residency_pinned: r.residency_pinned,
        m4_feedback_enabled: r.m4_feedback_enabled,
        thermal_state: r.thermal_state,
        low_power_mode: r.low_power_mode,
        cb_commits: r.cb_commits,
        cb_gpu_timed_commits: r.cb_gpu_timed_commits,
        cb_mean_wait_ms: r.cb_mean_wait_ms,
        cb_mean_gpu_ms: r.cb_mean_gpu_ms,
        cb_overhead_ms: r.cb_overhead_ms,
        cb_max_wait_ms: r.cb_max_wait_ms,
    }
}

/// Explicitly enables or disables per-commit Metal 4 GPU timing feedback (`--gpu-timing`).
///
/// Defaults to `false` (Issue #73) to avoid 29–70% M5 Pro macOS 26.6 decode regression.
pub fn set_m4_feedback_enabled(enabled: bool) {
    crate::ffi_gpu::raw_gpu::oxil_metal_set_m4_feedback(enabled);
}

/// Verifies exact Metal 4 vs Metal 3 parity when weight/scale/bias offsets satisfy `offset % 16 == 8`.
pub fn verify_offset8_parity(
    m: u32,
    n: u32,
    k: u32,
    bits: u32,
    gs: u32,
) -> Result<f64, MetalError> {
    ffi::raw::oxil_metal_verify_offset8_parity(m, n, k, bits, gs).map_err(MetalError::from)
}
