//! Direct packed-weight NAX QGEMM: availability, parity and benchmark hooks.

use crate::MetalError;

/// Whether the direct packed-weight route passed its startup probe on this host.
///
/// `false` below Apple10 / macOS 26.2 or if the probe kernel fails to compile or verify;
/// callers then keep the shipping route.
#[must_use]
pub fn direct_supported() -> bool {
    crate::ffi_qgemm::raw_qgemm::oxil_metal_qgemm_direct_supported()
}

/// Which kernel a [`Case`] runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Route {
    /// The production router without a row-sum handle.
    #[default]
    Auto = 0,
    /// The production router with a row-sum handle.
    AutoSums = 1,
    /// The router as it was before the direct kernels (benchmark baseline).
    Legacy = 2,
    /// The direct kernel with a row-sum handle.
    DirectSums = 3,
    /// The direct kernel summing activations in place.
    DirectInKernel = 4,
    /// The SIMD skinny kernel (`M` in `3..=8`).
    Skinny = 5,
}

/// One QGEMM (or fused `lm_head` argmax) configuration over synthetic buffers.
#[derive(Debug, Clone, Copy, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct Case {
    /// Activation rows.
    pub m: u32,
    /// Output columns.
    pub n: u32,
    /// Activation width.
    pub k: u32,
    /// Weight bit width.
    pub bits: u32,
    /// Quantization group size.
    pub group_size: u32,
    /// Activations are F16 rather than BF16.
    pub x_f16: bool,
    /// Scales and biases are F16 rather than BF16.
    pub w_f16: bool,
    /// Outputs are F16 rather than BF16.
    pub y_f16: bool,
    /// Run the fused argmax instead of the matrix product.
    pub argmax: bool,
    /// Allocate no readable activation rows past `m`.
    pub tight_x: bool,
    /// Corrupt the row-sum handle before dispatch (the run must fail).
    pub stale_handle: bool,
    /// Split-vocabulary prefix length (`0` = no split).
    pub prefix_rows: u32,
    /// First weight row of the split tail.
    pub tail_start: u32,
    /// Output row stride in elements (`0` = `n`).
    pub y_stride: u32,
    /// Output column offset.
    pub y_col_off: u32,
    /// Byte offset of the activations.
    pub x_off: u32,
    /// Byte offset of the weights.
    pub w_off: u32,
    /// Kernel selection.
    pub route: Route,
    /// Forced direct-kernel tile width (`0` = automatic).
    pub tile_n: u32,
    /// Encode on the legacy Metal 3 queue (the M1-M4 kernel paths).
    pub metal3: bool,
    /// Output column forced to be every row's argmax.
    pub peak_column: Option<u32>,
}

impl Case {
    fn raw(&self) -> crate::ffi_qgemm::raw_qgemm::QgemmCase {
        let flags = u32::from(self.x_f16)
            | (u32::from(self.w_f16) << 1)
            | (u32::from(self.y_f16) << 2)
            | (u32::from(self.argmax) << 3)
            | (u32::from(self.tight_x) << 4)
            | (u32::from(self.stale_handle) << 5)
            | (u32::from(self.metal3) << 6);
        crate::ffi_qgemm::raw_qgemm::QgemmCase {
            m: self.m,
            n: self.n,
            k: self.k,
            bits: self.bits,
            gs: self.group_size,
            flags,
            prefix_rows: self.prefix_rows,
            tail_start: self.tail_start,
            y_stride: self.y_stride,
            y_col_off: self.y_col_off,
            x_off: self.x_off,
            w_off: self.w_off,
            route: self.route as u32,
            tn: self.tile_n,
            peak: self.peak_column.map_or(0, |col| col.saturating_add(1)),
        }
    }
}

/// Runs one case against an FP64 CPU reference: `rel_l2`, or the wrong-row count for argmax.
///
/// # Errors
/// Fails on invalid shapes, GPU errors, or writes outside the requested output window.
pub fn case_parity(case: &Case) -> Result<f64, MetalError> {
    Ok(crate::ffi_qgemm::raw_qgemm::oxil_metal_qgemm_case_parity(
        &case.raw(),
    )?)
}

/// Token ids the fused argmax returns for `case` (real vocabulary ids, also for split tails).
///
/// # Errors
/// Fails on invalid shapes, non-argmax cases, or GPU errors.
pub fn case_argmax_ids(case: &Case) -> Result<Vec<u32>, MetalError> {
    Ok(crate::ffi_qgemm::raw_qgemm::oxil_metal_qgemm_case_argmax_ids(&case.raw())?)
}

/// Lower-quartile microseconds per dispatch over a rotating weight pool of at least 128 MiB, with
/// `concurrency` dispatches between barriers.
///
/// # Errors
/// Fails on invalid shapes or GPU errors.
pub fn case_bench_us(case: &Case, concurrency: u32, iters: u32) -> Result<f64, MetalError> {
    Ok(crate::ffi_qgemm::raw_qgemm::oxil_metal_qgemm_case_bench(
        &case.raw(),
        concurrency,
        iters,
    )?)
}
