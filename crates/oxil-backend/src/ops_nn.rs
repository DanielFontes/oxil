//! Quantized linear, `MoE`, normalization, attention, `RoPE`, `conv1d`, and `GatedDeltaNet` ops.

use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi::raw;
use crate::tensor::{GdnStepOutput, QuantArgs, Tensor, unpack_pair};

impl MlxBackend {
    /// Dense linear projection `x @ weight.T`.
    pub fn linear_dense(&self, x: &Tensor, weight: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_linear_dense(
            &x.inner,
            &weight.inner,
        )?))
    }

    /// Quantized linear projection (`mlx::core::quantized_matmul`).
    pub fn quantized_matmul(
        &self,
        x: &Tensor,
        w: &Tensor,
        scales: &Tensor,
        biases: Option<&Tensor>,
        quant: QuantArgs<'_>,
    ) -> Result<Tensor, BackendError> {
        let bias_ref = biases.unwrap_or(scales);
        Ok(Tensor::from_raw(raw::op_quantized_matmul(
            &x.inner,
            &w.inner,
            &scales.inner,
            &bias_ref.inner,
            biases.is_some(),
            quant.group_size,
            quant.bits,
            quant.mode,
        )?))
    }

    /// Quantized embedding lookup (`take` + `dequantize`).
    pub fn quantized_embedding(
        &self,
        indices: &Tensor,
        w: &Tensor,
        scales: &Tensor,
        biases: Option<&Tensor>,
        quant: QuantArgs<'_>,
    ) -> Result<Tensor, BackendError> {
        let bias_ref = biases.unwrap_or(scales);
        Ok(Tensor::from_raw(raw::op_quantized_embedding(
            &indices.inner,
            &w.inner,
            &scales.inner,
            &bias_ref.inner,
            biases.is_some(),
            quant.group_size,
            quant.bits,
            quant.mode,
        )?))
    }

    /// Indexed `MoE` quantized matmul (`mlx::core::gather_qmm`).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmm(
        &self,
        x: &Tensor,
        w: &Tensor,
        scales: &Tensor,
        biases: Option<&Tensor>,
        rhs_indices: &Tensor,
        quant: QuantArgs<'_>,
        sorted_indices: bool,
    ) -> Result<Tensor, BackendError> {
        let bias_ref = biases.unwrap_or(scales);
        Ok(Tensor::from_raw(raw::op_gather_qmm(
            &x.inner,
            &w.inner,
            &scales.inner,
            &bias_ref.inner,
            biases.is_some(),
            &rhs_indices.inner,
            quant.group_size,
            quant.bits,
            quant.mode,
            sorted_indices,
        )?))
    }

    /// Indexed `MoE` dense matmul (`mlx::core::gather_mm` with transposed `[E, out, in]` weights).
    pub fn gather_mm(
        &self,
        x: &Tensor,
        w: &Tensor,
        rhs_indices: &Tensor,
        sorted_indices: bool,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_gather_mm(
            &x.inner,
            &w.inner,
            &rhs_indices.inner,
            sorted_indices,
        )?))
    }

    /// Zero-centered `RMSNorm` (`y * (1 + weight)`), optionally grouped (`group_size > 0`).
    pub fn zero_centered_rms_norm(
        &self,
        input: &Tensor,
        weight: &Tensor,
        group_size: i32,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_zero_centered_rms_norm(
            &input.inner,
            &weight.inner,
            group_size,
            eps,
        )?))
    }

    /// Gated `RMSNorm` used at the output of `GatedDeltaNet`.
    pub fn rms_norm_gated(
        &self,
        input: &Tensor,
        weight: &Tensor,
        gate: &Tensor,
        eps: f32,
        use_sigmoid: bool,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_rms_norm_gated(
            &input.inner,
            &weight.inner,
            &gate.inner,
            eps,
            use_sigmoid,
        )?))
    }

    /// 1D convolution (`mlx::core::conv1d`).
    pub fn conv1d(
        &self,
        input: &Tensor,
        weight: &Tensor,
        stride: i32,
        padding: i32,
        dilation: i32,
        groups: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_conv1d(
            &input.inner,
            &weight.inner,
            stride,
            padding,
            dilation,
            groups,
        )?))
    }

    /// Rotary position embeddings (`mlx::core::fast::rope`, non-traditional layout).
    pub fn rope(
        &self,
        input: &Tensor,
        dims: i32,
        base: f32,
        offset: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_rope(
            &input.inner,
            dims,
            base,
            offset,
        )?))
    }

    /// Fused scaled dot-product attention (`mlx::core::fast::scaled_dot_product_attention`).
    pub fn sdpa(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        causal: bool,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_sdpa(
            &q.inner, &k.inner, &v.inner, scale, causal,
        )?))
    }

    /// Masked fused scaled dot-product attention with an explicit boolean mask.
    pub fn sdpa_masked(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
        bool_mask: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_sdpa_masked(
            &q.inner,
            &k.inner,
            &v.inner,
            scale,
            &bool_mask.inner,
        )?))
    }

    /// Qwen4 L2 Q/K normalization with `1 / sqrt(head_dim)` query scaling.
    pub fn gdn_normalize_qk(
        &self,
        q: &Tensor,
        k: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        unpack_pair(raw::op_gdn_normalize_qk(&q.inner, &k.inner)?)
    }

    /// Computes Gated `DeltaNet` decay `g` and learning rate `beta`.
    pub fn gdn_compute_g_beta(
        &self,
        a_log: &Tensor,
        a: &Tensor,
        b: &Tensor,
        dt_bias: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        unpack_pair(raw::op_gdn_compute_g_beta(
            &a_log.inner,
            &a.inner,
            &b.inner,
            &dt_bias.inner,
        )?)
    }

    /// Runs the fused Metal `mlx::core::fast::gated_delta_update` recurrence.
    pub fn gated_delta_update(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        initial_state: Option<&Tensor>,
    ) -> Result<GdnStepOutput, BackendError> {
        let state_ref = initial_state.unwrap_or(q);
        let (output, next_state) = unpack_pair(raw::op_gated_delta_update(
            &q.inner,
            &k.inner,
            &v.inner,
            &g.inner,
            &beta.inner,
            &state_ref.inner,
            initial_state.is_some(),
        )?)?;
        Ok(GdnStepOutput { output, next_state })
    }

    /// Fused `L = 2` Metal GDN verification recurrence returning `(output, state_after_1, state_after_2)`
    /// so `MTP k = 1` rejections (`keep == 1`) commit `state_after_1` in `O(1)` (`0` GPU replay).
    pub fn gdn_verify_l2_with_s1(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        initial_state: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor), BackendError> {
        let state_ref = initial_state.unwrap_or(q);
        let mut raw_out = crate::ffi_extra::raw_extra::op_gdn_verify_l2_with_s1(
            &q.inner,
            &k.inner,
            &v.inner,
            &g.inner,
            &beta.inner,
            &state_ref.inner,
            initial_state.is_some(),
        )?;
        let out = Tensor {
            inner: crate::ffi_extra::raw_extra::gdn_l2_take_output(raw_out.pin_mut()),
        };
        let s1 = Tensor {
            inner: crate::ffi_extra::raw_extra::gdn_l2_take_s1(raw_out.pin_mut()),
        };
        let s2 = Tensor {
            inner: crate::ffi_extra::raw_extra::gdn_l2_take_s2(raw_out.pin_mut()),
        };
        Ok((out, s1, s2))
    }

    /// Evaluates `[..., L, V]` logits in native `bf16`/`f32` unified memory (zero GPU `astype`),
    /// returning per-row `(token_id, logit)` pairs within `row_max - cutoff_delta` tightened to
    /// enclose at least `top_k` candidates when `top_k > 0`.
    pub fn logits_tail_pruned(
        &self,
        logits: &Tensor,
        cutoff_delta: f32,
        top_k: usize,
    ) -> Result<Vec<Vec<(u32, f32)>>, BackendError> {
        let k_i32 = i32::try_from(top_k).unwrap_or(i32::MAX);
        let packed = crate::ffi_extra::raw_extra::op_logits_tail_pruned(
            &logits.inner,
            cutoff_delta.max(0.0),
            k_i32,
        )?;
        let mut rows = Vec::new();
        let mut idx = 0usize;
        while idx < packed.len() {
            let count = usize::try_from(packed[idx])
                .map_err(|_| BackendError::InvalidShape("row candidate count overflow".into()))?;
            idx += 1;
            let end = idx.saturating_add(count).min(packed.len());
            let mut row = Vec::with_capacity(end - idx);
            for &word in &packed[idx..end] {
                #[allow(clippy::cast_possible_truncation)]
                let id = (word >> 32) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let val = f32::from_bits(word as u32);
                row.push((id, val));
            }
            rows.push(row);
            idx = end;
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use crate::{ComputeBackend, TensorShape};

    #[test]
    fn metal_logits_tail_pruned_matches_cpu_exact_at_248k_vocab() -> Result<(), crate::BackendError>
    {
        let backend = crate::require_metal_backend!();
        let vocab = 248_320usize;
        let mut data = vec![-25.0_f32; 2 * vocab];
        data[42] = 12.0;
        data[133_700] = 10.5;
        data[248_319] = 9.0;
        data[vocab + 7] = 8.0;
        data[vocab + 200_000] = 6.25;
        let logits_f32 = backend.tensor_from_f32(&data, &TensorShape::new(vec![1, 2, vocab]))?;
        let logits_bf16 = backend.cast_bf16(&logits_f32)?;
        let rows = backend.logits_tail_pruned(&logits_bf16, 4.0, 0)?;
        assert_eq!(rows.len(), 2);
        let mut r0 = rows[0].clone();
        r0.sort_by_key(|&(id, _)| id);
        assert_eq!(r0, vec![(42, 12.0), (133_700, 10.5), (248_319, 9.0)]);
        let mut r1 = rows[1].clone();
        r1.sort_by_key(|&(id, _)| id);
        assert_eq!(r1, vec![(7, 8.0), (200_000, 6.25)]);
        Ok(())
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
    fn metal_gdn_verify_l2_matches_mlx_exact_for_out_s1_and_s2() -> Result<(), crate::BackendError>
    {
        let b = crate::require_metal_backend!();
        let (hk, hv, d) = (16usize, 32usize, 128usize);
        let mk = |n: usize, mul: f32, off: f32| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 37 + 13) % 97) as f32 / 97.0 - 0.5) * mul + off)
                .collect()
        };
        let q = b.cast_bf16(&b.tensor_from_f32(
            &mk(2 * hk * d, 0.2, 0.0),
            &TensorShape::new(vec![1, 2, hk, d]),
        )?)?;
        let k = b.cast_bf16(&b.tensor_from_f32(
            &mk(2 * hk * d, 0.15, 0.0),
            &TensorShape::new(vec![1, 2, hk, d]),
        )?)?;
        let v = b.cast_bf16(&b.tensor_from_f32(
            &mk(2 * hv * d, 0.5, 0.0),
            &TensorShape::new(vec![1, 2, hv, d]),
        )?)?;
        let g = b.tensor_from_f32(&mk(2 * hv, 0.4, 0.75), &TensorShape::new(vec![1, 2, hv]))?;
        let beta = b.cast_bf16(
            &b.tensor_from_f32(&mk(2 * hv, 0.4, 0.5), &TensorShape::new(vec![1, 2, hv]))?,
        )?;
        let s0 = b.tensor_from_f32(
            &mk(hv * d * d, 0.3, 0.0),
            &TensorShape::new(vec![1, hv, d, d]),
        )?;

        let (out, s1, s2) = b.gdn_verify_l2_with_s1(&q, &k, &v, &g, &beta, Some(&s0))?;
        let ref_l2 = b.gated_delta_update(&q, &k, &v, &g, &beta, Some(&s0))?;
        let q0 = b.slice(&q, &[0, 0, 0, 0], &[1, 1, 16, 128])?;
        let k0 = b.slice(&k, &[0, 0, 0, 0], &[1, 1, 16, 128])?;
        let v0 = b.slice(&v, &[0, 0, 0, 0], &[1, 1, 32, 128])?;
        let g0 = b.slice(&g, &[0, 0, 0], &[1, 1, 32])?;
        let b0 = b.slice(&beta, &[0, 0, 0], &[1, 1, 32])?;
        let ref_l1 = b.gated_delta_update(&q0, &k0, &v0, &g0, &b0, Some(&s0))?;

        let d_out = b.rel_l2_diff(&out, &ref_l2.output)?;
        let d_s1 = b.rel_l2_diff(&s1, &ref_l1.next_state)?;
        let d_s2 = b.rel_l2_diff(&s2, &ref_l2.next_state)?;
        assert!(d_out < 5e-3, "out mismatch: {d_out}");
        assert!(d_s1 < 1e-4, "s1 mismatch: {d_s1}");
        assert!(d_s2 < 1e-4, "s2 mismatch: {d_s2}");
        Ok(())
    }
}
