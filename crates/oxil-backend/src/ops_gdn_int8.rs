//! Group-32 symmetric INT8 tensors (`8.5 bits/elem`, `bf16` scales) and deduplicated `HYPIC` GDN ops.

use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi_extra::raw_extra;
use crate::tensor::{Tensor, unpack_pair};

/// Group-32 symmetric INT8 tensor (`int8` payload + `bf16` group-32 scales = `8.5 bits/elem`).
#[derive(Clone)]
pub struct QuantizedInt8 {
    /// Quantized `int8` data `[..., D]`.
    pub data: Tensor,
    /// Per-group-32 `bfloat16` scale factors `[..., D / 32]` (full FP32 exponent range).
    pub scales: Tensor,
}

impl QuantizedInt8 {
    /// Total device memory bytes occupied by quantized weights and row scales.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        self.data.nbytes().as_bytes() + self.scales.nbytes().as_bytes()
    }
}

/// Active-head-only deduplicated BF16 affine GDN chunk operator (`HYPIC-Qwen4` Pillar C).
///
/// Inactive heads are NOT duplicated here; they live once in the owning chunk's BF16 `s_end`.
/// Keeping active-head `(m_active, u_active)` in BF16 preserves near-lossless multi-chunk
/// composition (`KL <= 0.05`) while cutting `HypicStore` by ~1.8x–2.0x via triple-`s_end`
/// deduplication and `K8V8` Pre-`RoPE` compression.
pub struct GdnAffineInt8 {
    /// Active long-memory value head indices (`gamma_h >= threshold`).
    pub active_v_heads: Vec<i32>,
    /// Transition matrices `[1, n_active, Dk, Dk]` in BF16 for active heads only.
    pub m_active: Tensor,
    /// Zero-initial-state contributions `[1, n_active, Dv, Dk]` in BF16 for active heads only.
    pub u_active: Tensor,
}

impl GdnAffineInt8 {
    /// Total device memory bytes of this active-head affine operator.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        self.m_active.nbytes().as_bytes() + self.u_active.nbytes().as_bytes()
    }
}

impl MlxBackend {
    /// Quantizes `x` along its last axis into group-32 symmetric INT8 (`int8` + `bf16` scales).
    pub fn quantize_per_row_int8(&self, x: &Tensor) -> Result<QuantizedInt8, BackendError> {
        let (data, scales) = unpack_pair(raw_extra::op_quantize_per_row_int8(&x.inner)?)?;
        Ok(QuantizedInt8 { data, scales })
    }

    /// Dequantizes a group-32 symmetric INT8 tensor back to `float32`.
    pub fn dequantize_per_row_int8(&self, q: &QuantizedInt8) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_dequantize_per_row_int8(
            &q.data.inner,
            &q.scales.inner,
        )?))
    }

    /// Gathers `active_v_heads` along axis 1 of a `[1, Hv, Dv, Dk]` tensor and casts to BF16.
    pub fn gdn_slice_heads_bf16(
        &self,
        tensor_4d: &Tensor,
        active_v_heads: &[i32],
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_gdn_slice_heads_bf16(
            &tensor_4d.inner,
            active_v_heads,
        )?))
    }

    /// Composes `s_in` through a deduplicated active-head BF16 affine operator, starting from
    /// the chunk's shared BF16 `s_end` and overwriting only `active_v_heads`.
    pub fn gdn_compose_affine_hybrid(
        &self,
        s_in: &Tensor,
        s_end_bf16: &Tensor,
        affine: &GdnAffineInt8,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_gdn_compose_affine_dedup(
            &s_in.inner,
            &s_end_bf16.inner,
            &affine.m_active.inner,
            &affine.u_active.inner,
            &affine.active_v_heads,
        )?))
    }

    /// Single-pass register-resident Metal GDN recurrence for `1 <= steps <= min(8, L)` (`D = 128`).
    /// Reads/writes the recurrent state ONCE per layer (`~0.8 ms` vs `5.8 ms` MLX at `L = 8`) and
    /// supports partial rollback replay (`steps < L`) with zero intermediate tensor slices.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_verify_multi(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        initial_state: Option<&Tensor>,
        steps: i32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let state_ref = initial_state.unwrap_or(q);
        unpack_pair(raw_extra::op_gdn_verify_multi(
            &q.inner,
            &k.inner,
            &v.inner,
            &g.inner,
            &beta.inner,
            &state_ref.inner,
            initial_state.is_some(),
            steps,
        )?)
    }

    /// 2-branch speculative tree variant of [`Self::gdn_verify_multi`] (`trunk = 0..trunk_len`,
    /// `alt = trunk_len..steps` forked from `fork_idx`) in ONE zero-overhead register-resident pass.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_verify_multi_tree(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        initial_state: Option<&Tensor>,
        steps: i32,
        trunk_len: i32,
        fork_idx: i32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let state_ref = initial_state.unwrap_or(q);
        unpack_pair(raw_extra::op_gdn_verify_multi_tree(
            &q.inner,
            &k.inner,
            &v.inner,
            &g.inner,
            &beta.inner,
            &state_ref.inner,
            initial_state.is_some(),
            steps,
            trunk_len,
            fork_idx,
        )?)
    }

    /// State-only partial-acceptance GDN rollback replay (`1 <= steps <= min(8, L)`): skips
    /// loading `q` and computing/writing discarded output rows.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_verify_rollback(
        &self,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        initial_state: Option<&Tensor>,
        steps: i32,
    ) -> Result<Tensor, BackendError> {
        let state_ref = initial_state.unwrap_or(k);
        Ok(Tensor::from_raw(raw_extra::op_gdn_verify_rollback(
            &k.inner,
            &v.inner,
            &g.inner,
            &beta.inner,
            &state_ref.inner,
            initial_state.is_some(),
            steps,
        )?))
    }
}
