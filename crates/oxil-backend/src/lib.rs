//! Compute abstraction and C++20 `libmlx` backend for Apple Silicon.
//!
//! Higher-level crates depend strictly on [`ComputeBackend`], [`MlxBackend`],
//! and [`Tensor`], never on `libmlx` FFI internals.

mod error;
mod ffi;
mod ffi_direct;
mod ffi_extra;
mod ffi_fitq;
mod mlx_abi;
mod ops_decode_fused;
mod ops_direct;
mod ops_fitq;
mod ops_gdn_int8;
mod ops_hypic;
mod ops_kernels;
mod ops_nn;
mod ops_qsa_decode;
mod ops_qsa_quest;
mod ops_tensor;
mod ops_tq4;
mod ops_vision;
mod tensor;
mod types;

pub use error::BackendError;
pub use mlx_abi::{MlxAbiStatus, MlxVersion, check_mlx_abi};
pub use ops_decode_fused::{
    HcDecodeOutput, HcDecodeWeights, HcPendingWrite, MoeDecodeWeights, QuantizedAffine,
};
pub use ops_direct::{GpuCapabilities, GpuExecTier, MetalBufInfo};
pub use ops_fitq::{
    FitqMoeDecodeParams, FitqPlain8LinearParams, FitqSwitchProj, FitqTrellisLinearParams,
};
pub use ops_gdn_int8::{GdnAffineInt8, QuantizedInt8};
pub use ops_hypic::{EvalBatch, GdnAffineChunk, filter_active_heads};
pub use ops_kernels::GdnDecodePrep;
pub use ops_qsa_decode::{QsaDecodePrep, QsaDecodePrepParams};
pub use ops_qsa_quest::QsaQuestSelectParams;
pub use ops_tq4::Tq4Tensor;
pub use oxil_metal;
pub use tensor::{GdnStepOutput, PreparedSafetensorsShard, QuantArgs, SafetensorsShard, Tensor};
pub use types::{ByteBudget, HeadIdx, LayerIdx, MemoryStats, RawDType, TensorShape, TokenId};

/// Initializes [`MlxBackend`] inside a test or returns `Ok(())` cleanly when Metal GPU is
/// unavailable (for example on virtualized CI runners without Metal passthrough).
#[macro_export]
macro_rules! require_metal_backend {
    () => {
        match $crate::MlxBackend::new() {
            Ok(backend) => backend,
            Err($crate::BackendError::GpuUnavailable) => return Ok(()),
            Err(err) => return Err(err.into()),
        }
    };
}

/// Core hardware compute contract implemented by Apple Silicon backends.
pub trait ComputeBackend {
    /// Backend implementation version string (e.g., `"0.32.5"`).
    fn version(&self) -> String;

    /// Returns current active and peak GPU memory statistics.
    fn memory_stats(&self) -> MemoryStats;

    /// Synchronizes pending GPU work and releases cached allocator buffers.
    fn clear_cache(&self);

    /// Allocates a `f32` tensor on the device from host data and shape.
    fn tensor_from_f32(&self, data: &[f32], shape: &TensorShape) -> Result<Tensor, BackendError>;

    /// Element-wise addition (`lhs + rhs`).
    fn add(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, BackendError>;

    /// Matrix multiplication (`lhs @ rhs`).
    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, BackendError>;

    /// Fused RMS normalization (`mlx::core::fast::rms_norm`).
    fn rms_norm(&self, input: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor, BackendError>;

    /// Forces evaluation of a lazy tensor graph.
    fn eval(&self, tensor: &Tensor) -> Result<(), BackendError>;

    /// Blocks until all work submitted on the default GPU stream finishes.
    fn synchronize(&self) -> Result<(), BackendError>;
}

/// Apple Silicon backend directly bridging to `libmlx` over C++20 `cxx`.
#[derive(Debug, Default, Clone)]
pub struct MlxBackend {
    _private: (),
}

impl MlxBackend {
    /// Returns the runtime `libmlx.dylib` version string (`mlx::core::version()`).
    #[must_use]
    pub fn runtime_version() -> String {
        ffi::raw::mlx_version()
    }

    /// Returns the compile-time `libmlx` header version string (`MLX_VERSION_*`).
    #[must_use]
    pub fn compiled_version() -> String {
        ffi::raw::mlx_compiled_version()
    }

    /// Checks runtime vs compile-time `libmlx` C++ ABI compatibility without initializing Metal GPU.
    #[must_use]
    pub fn check_abi() -> MlxAbiStatus {
        mlx_abi::probe_current_mlx_abi()
    }

    /// Resets MLX's peak GPU memory high-water mark so per-request `gpu_peak_gb` telemetry
    /// measures the current request instead of the process-lifetime maximum.
    pub fn reset_peak_memory(&self) {
        ffi::raw::reset_peak_memory();
    }

    /// Thread-safe live read of `libmlx`'s active GPU allocation bytes (callable from `/health`
    /// while the Metal worker is mid-prefill or mid-decode).
    #[must_use]
    pub fn live_active_memory_bytes() -> ByteBudget {
        ByteBudget(ffi::raw::active_memory_bytes())
    }

    /// Initializes the Metal `libmlx` backend after verifying C++ ABI compatibility and GPU availability.
    pub fn new() -> Result<Self, BackendError> {
        let _ = mlx_abi::enforce_mlx_abi()?;
        if !ffi::raw::gpu_is_available() {
            return Err(BackendError::GpuUnavailable);
        }
        Ok(Self { _private: () })
    }

    /// Returns Apple Silicon's `MTLDevice.recommendedMaxWorkingSetSize` (`0` if unavailable).
    #[must_use]
    pub fn recommended_working_set_bytes(&self) -> ByteBudget {
        ByteBudget(ffi::raw::recommended_working_set_bytes())
    }
}

pub(crate) fn shape_to_i32(shape: &TensorShape) -> Result<Vec<i32>, BackendError> {
    shape
        .dims()
        .iter()
        .map(|&d| {
            i32::try_from(d)
                .map_err(|_| BackendError::InvalidShape(format!("dimension {d} overflows i32")))
        })
        .collect()
}

impl ComputeBackend for MlxBackend {
    fn version(&self) -> String {
        ffi::raw::mlx_version()
    }

    fn memory_stats(&self) -> MemoryStats {
        MemoryStats {
            active: ByteBudget(ffi::raw::active_memory_bytes()),
            peak: ByteBudget(ffi::raw::peak_memory_bytes()),
        }
    }

    fn clear_cache(&self) {
        ffi::raw::clear_gpu_cache();
    }

    fn tensor_from_f32(&self, data: &[f32], shape: &TensorShape) -> Result<Tensor, BackendError> {
        let dims = shape_to_i32(shape)?;
        let expected = shape
            .elem_count()
            .ok_or_else(|| BackendError::InvalidShape("shape element count overflow".into()))?;
        if expected != data.len() {
            return Err(BackendError::InvalidShape(format!(
                "expected {expected} elements for shape {:?}, got {}",
                shape.dims(),
                data.len()
            )));
        }
        let inner = ffi::raw::array_from_f32(data, &dims)?;
        Ok(Tensor::from_raw(inner))
    }

    fn add(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(ffi::raw::op_add(&lhs.inner, &rhs.inner)?))
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(ffi::raw::op_matmul(
            &lhs.inner, &rhs.inner,
        )?))
    }

    fn rms_norm(&self, input: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(ffi::raw::op_rms_norm(
            &input.inner,
            &weight.inner,
            eps,
        )?))
    }

    fn eval(&self, tensor: &Tensor) -> Result<(), BackendError> {
        Ok(ffi::raw::eval_array(&tensor.inner)?)
    }

    fn synchronize(&self) -> Result<(), BackendError> {
        Ok(ffi::raw::synchronize_default_stream()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_gpu_add_matmul_and_rms_norm() -> Result<(), BackendError> {
        let backend = crate::require_metal_backend!();
        assert_ne!(backend.version(), "");

        let a = backend.tensor_from_f32(&[1.0, 2.0, 3.0, 4.0], &TensorShape::new(vec![2, 2]))?;
        let b = backend.tensor_from_f32(&[5.0, 6.0, 7.0, 8.0], &TensorShape::new(vec![2, 2]))?;

        let sum = backend.add(&a, &b)?;
        assert_eq!(sum.to_vec_f32()?, vec![6.0, 8.0, 10.0, 12.0]);

        let prod = backend.matmul(&a, &b)?;
        assert_eq!(prod.shape(), vec![2, 2]);
        assert_eq!(prod.to_vec_f32()?, vec![19.0, 22.0, 43.0, 50.0]);

        let x = backend.tensor_from_f32(&[3.0, 4.0], &TensorShape::new(vec![1, 2]))?;
        let w = backend.tensor_from_f32(&[1.0, 1.0], &TensorShape::new(vec![2]))?;
        let normed = backend.rms_norm(&x, &w, 1e-6)?;
        let values = normed.to_vec_f32()?;
        let expected_rms = (12.5_f32 + 1e-6).sqrt();
        assert!((values[0] - 3.0 / expected_rms).abs() < 1e-4);
        assert!((values[1] - 4.0 / expected_rms).abs() < 1e-4);

        backend.synchronize()?;
        backend.clear_cache();
        Ok(())
    }

    #[test]
    fn rejects_mismatched_shape() -> Result<(), BackendError> {
        let backend = crate::require_metal_backend!();
        let err = backend.tensor_from_f32(&[1.0, 2.0, 3.0], &TensorShape::new(vec![2, 2]));
        assert!(matches!(err, Err(BackendError::InvalidShape(_))));
        Ok(())
    }

    #[test]
    fn gdn_decay_sparse_affine_compose_matches_exact_recurrence() -> Result<(), BackendError> {
        let backend = crate::require_metal_backend!();
        let q =
            backend.tensor_from_f32(&[0.25_f32; 8 * 2 * 4], &TensorShape::new(vec![1, 8, 2, 4]))?;
        let k_vals: Vec<f32> = (0u8..64).map(|i| (f32::from(i % 7) - 3.0) * 0.2).collect();
        let k_raw = backend.tensor_from_f32(&k_vals, &TensorShape::new(vec![1, 8, 2, 4]))?;
        let (q_norm, k_norm) = backend.gdn_normalize_qk(&q, &k_raw)?;
        let v_vals: Vec<f32> = (0u8..128).map(|i| (f32::from(i % 5) - 2.0) * 0.3).collect();
        let v = backend.tensor_from_f32(&v_vals, &TensorShape::new(vec![1, 8, 4, 4]))?;
        let mut g_data = Vec::with_capacity(8 * 4);
        for _ in 0..8 {
            g_data.extend_from_slice(&[0.95_f32, 0.05, 0.05, 0.90]);
        }
        let g = backend.tensor_from_f32(&g_data, &TensorShape::new(vec![1, 8, 4]))?;
        let beta = backend.tensor_from_f32(&[0.4_f32; 8 * 4], &TensorShape::new(vec![1, 8, 4]))?;

        let s_start =
            backend.tensor_from_f32(&[0.5_f32; 4 * 4 * 4], &TensorShape::new(vec![1, 4, 4, 4]))?;
        let cold = backend.gated_delta_update(&q_norm, &k_norm, &v, &g, &beta, Some(&s_start))?;
        let affine =
            backend.gdn_extract_affine(&k_norm, &g, &beta, &s_start, &cold.next_state, 1e-3)?;
        assert_eq!(affine.active_v_heads, vec![0, 3]);

        let s_new_vals: Vec<f32> = (0u8..64).map(|i| f32::from(i) * 0.1 - 3.0).collect();
        let s_new = backend.tensor_from_f32(&s_new_vals, &TensorShape::new(vec![1, 4, 4, 4]))?;
        let exact = backend.gated_delta_update(&q_norm, &k_norm, &v, &g, &beta, Some(&s_new))?;
        let composed = backend.gdn_compose_affine(&s_new, &affine)?;
        let drift = backend.rel_l2_diff(&composed, &exact.next_state)?;
        assert!(
            drift < 1e-4,
            "expected relative L2 drift < 1e-4, got {drift}"
        );
        Ok(())
    }

    #[test]
    fn moe_sort_and_unsort_roundtrip() -> Result<(), BackendError> {
        let backend = crate::require_metal_backend!();
        let x_data: Vec<f32> = (0u8..24).map(f32::from).collect();
        let x = backend.tensor_from_f32(&x_data, &TensorShape::new(vec![1, 6, 4]))?;
        let idx = backend.tensor_from_i32(
            &[3, 1, 2, 0, 1, 3, 0, 2, 3, 2, 1, 0],
            &TensorShape::new(vec![1, 6, 2]),
        )?;
        let (sorted_x, sorted_idx) = backend.moe_sort_tokens(&x, &idx)?;
        assert_eq!(sorted_x.shape(), vec![12, 1, 4]);
        assert_eq!(sorted_idx.shape(), vec![12]);
        let restored = backend.moe_unsort_output(&sorted_x, &idx, 1, 6)?;
        assert_eq!(restored.shape(), vec![1, 6, 2, 4]);
        let values = restored.to_vec_f32()?;
        // Token 0 appears twice (k=2) with features [0,1,2,3].
        assert_eq!(&values[0..4], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(&values[4..8], &[0.0, 1.0, 2.0, 3.0]);
        // Token 5 appears twice with features [20,21,22,23].
        assert_eq!(&values[40..44], &[20.0, 21.0, 22.0, 23.0]);
        Ok(())
    }

    #[test]
    fn qsa_pool_and_mask_shapes() -> Result<(), BackendError> {
        let backend = crate::require_metal_backend!();
        let raw_k =
            backend.tensor_from_f32(&[0.25_f32; 32 * 8], &TensorShape::new(vec![1, 32, 8]))?;
        let norm_w = backend.tensor_from_f32(&[0.0_f32; 8], &TensorShape::new(vec![8]))?;
        let pooled = backend.qsa_pool_keys(&raw_k, &norm_w, 0, 4, 4, 10_000.0, 1e-6)?;
        assert_eq!(pooled.shape(), vec![1, 1, 8, 8]);
        let q = backend
            .tensor_from_f32(&[0.5_f32; 2 * 32 * 8], &TensorShape::new(vec![1, 2, 32, 8]))?;
        let mask = backend.qsa_build_mask(&q, &pooled, 0, 32, 4, 3)?;
        assert_eq!(mask.shape(), vec![1, 1, 32, 32]);
        Ok(())
    }

    #[test]
    fn gdn_algebraic_full_from_body_and_eval_batch_match_exact() -> Result<(), BackendError> {
        let backend = crate::require_metal_backend!();
        let q = backend.tensor_from_f32(
            &[0.25_f32; 12 * 2 * 4],
            &TensorShape::new(vec![1, 12, 2, 4]),
        )?;
        let k_vals: Vec<f32> = (0u8..96).map(|i| (f32::from(i % 7) - 3.0) * 0.2).collect();
        let k_raw = backend.tensor_from_f32(&k_vals, &TensorShape::new(vec![1, 12, 2, 4]))?;
        let (q_norm, k_norm) = backend.gdn_normalize_qk(&q, &k_raw)?;
        let v_vals: Vec<f32> = (0u8..192).map(|i| (f32::from(i % 5) - 2.0) * 0.3).collect();
        let v = backend.tensor_from_f32(&v_vals, &TensorShape::new(vec![1, 12, 4, 4]))?;
        let mut g_data = Vec::with_capacity(12 * 4);
        for _ in 0..12 {
            g_data.extend_from_slice(&[0.95_f32, 0.05, 0.05, 0.90]);
        }
        let g = backend.tensor_from_f32(&g_data, &TensorShape::new(vec![1, 12, 4]))?;
        let beta =
            backend.tensor_from_f32(&[0.4_f32; 12 * 4], &TensorShape::new(vec![1, 12, 4]))?;
        let s_start =
            backend.tensor_from_f32(&[0.5_f32; 4 * 4 * 4], &TensorShape::new(vec![1, 4, 4, 4]))?;

        let q0 = backend.slice(&q_norm, &[0, 0, 0, 0], &[1, 4, 2, 4])?;
        let k0 = backend.slice(&k_norm, &[0, 0, 0, 0], &[1, 4, 2, 4])?;
        let v0 = backend.slice(&v, &[0, 0, 0, 0], &[1, 4, 4, 4])?;
        let g0 = backend.slice(&g, &[0, 0, 0], &[1, 4, 4])?;
        let b0 = backend.slice(&beta, &[0, 0, 0], &[1, 4, 4])?;
        let step0 = backend.gated_delta_update(&q0, &k0, &v0, &g0, &b0, Some(&s_start))?;

        let q1 = backend.slice(&q_norm, &[0, 4, 0, 0], &[1, 12, 2, 4])?;
        let k1 = backend.slice(&k_norm, &[0, 4, 0, 0], &[1, 12, 2, 4])?;
        let v1 = backend.slice(&v, &[0, 4, 0, 0], &[1, 12, 4, 4])?;
        let g1 = backend.slice(&g, &[0, 4, 0], &[1, 12, 4])?;
        let b1 = backend.slice(&beta, &[0, 4, 0], &[1, 12, 4])?;
        let step1 = backend.gated_delta_update(&q1, &k1, &v1, &g1, &b1, Some(&step0.next_state))?;

        let g_full_t = backend.gdn_gamma_tensor(&g)?;
        let g_body_t = backend.gdn_gamma_tensor(&g1)?;
        let mut batch = backend.eval_batch();
        batch.push(&g_full_t);
        batch.push(&g_body_t);
        batch.eval()?;

        let active_body = filter_active_heads(&g_body_t.to_vec_f32()?, 1e-3);
        let active_full = filter_active_heads(&g_full_t.to_vec_f32()?, 1e-3);
        let body = backend.gdn_extract_affine_for_heads(
            &k1,
            &g1,
            &b1,
            &step0.next_state,
            &step1.next_state,
            active_body,
            true,
        )?;
        let full = backend.gdn_extract_full_from_body(
            &k0,
            &g0,
            &b0,
            &body,
            &s_start,
            &step1.next_state,
            active_full,
            true,
        )?;

        let s_new_vals: Vec<f32> = (0u8..64).map(|i| f32::from(i) * 0.1 - 3.0).collect();
        let s_new = backend.tensor_from_f32(&s_new_vals, &TensorShape::new(vec![1, 4, 4, 4]))?;
        let exact = backend.gated_delta_update(&q_norm, &k_norm, &v, &g, &beta, Some(&s_new))?;
        let composed = backend.gdn_compose_affine(&s_new, &full)?;
        let drift_t = backend.rel_l2_diff_tensor(&composed, &exact.next_state)?;
        let mut b2 = backend.eval_batch();
        b2.push(&drift_t);
        b2.eval()?;
        let drift = drift_t.to_vec_f32()?[0];
        assert!(
            drift < 5e-3,
            "expected BF16 algebraic drift < 5e-3, got {drift}"
        );
        Ok(())
    }
}
