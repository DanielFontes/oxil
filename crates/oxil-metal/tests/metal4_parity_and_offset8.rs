//! Regression tests for Metal 4 vs Metal 3 parity under 8-byte-aligned (`offset % 16 == 8`)
//! weight/scale/bias bindings (exact condition on constrained 24 GB Macs, Issue #67) and
//! live Metal performance flight-recorder invariants.

use oxil_metal::{MetalError, perf_diag_snapshot, probe_caps, verify_offset8_parity};

#[test]
fn metal4_vs_metal3_parity_with_offset_mod16_eq_8() -> Result<(), MetalError> {
    let caps = probe_caps();
    if caps.apple_family == 0 {
        return Ok(());
    }
    // On M5/M6 (Apple10+), Metal 4 routes affine QGEMM through NAX `bfloat x bfloat -> float`
    // kernels (BF16 weight dequant RMS noise ~2.7e-3 vs Metal 3 FP32 dequant, exact argmax match);
    // M1-M4 execute identical SIMD/MMA kernels (`< 1e-3`).
    let max_rel_l2 = if caps.has_metal4_nax { 5e-3 } else { 1e-3 };
    for &(m, n, k, bits, gs) in &[
        (1u32, 256u32, 256u32, 4u32, 64u32),
        (2, 512, 256, 4, 64),
        (4, 1024, 256, 4, 64),
        (8, 1024, 512, 4, 64),
        (16, 1024, 512, 4, 64),
        (1, 512, 256, 8, 64),
        (8, 512, 256, 4, 128),
    ] {
        let rel_l2 = verify_offset8_parity(m, n, k, bits, gs)?;
        assert!(
            rel_l2 < max_rel_l2,
            "Metal 4 vs Metal 3 offset%16==8 mismatch (m={m}, n={n}, k={k}, bits={bits}, gs={gs}): rel_l2={rel_l2:.3e} >= {max_rel_l2:.1e}"
        );
    }

    let diag = perf_diag_snapshot();
    assert!(diag.apple_family >= 7);
    assert!(diag.working_set_bytes > 0);
    assert!(diag.working_set_bytes <= diag.hw_working_set_bytes);
    assert!(
        diag.cb_commits >= 14,
        "expected >= 14 recorded CBs, got {}",
        diag.cb_commits
    );
    assert!(diag.cb_mean_wait_ms >= 0.0 && diag.cb_overhead_ms >= 0.0);
    assert!(
        matches!(
            diag.thermal_state.as_str(),
            "nominal" | "fair" | "serious" | "critical" | "unknown"
        ),
        "unexpected thermal_state: {}",
        diag.thermal_state
    );
    Ok(())
}
