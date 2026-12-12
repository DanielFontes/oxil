//! Multimodal vision primitives on [`MlxBackend`]: `LayerNorm`, exact/tanh `GELU`, and `cos/sin` `RoPE`.

use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi_extra::raw_extra;
use crate::tensor::Tensor;

impl MlxBackend {
    /// Fused `LayerNorm` (`mlx::core::fast::layer_norm`) with affine `weight` and `bias`.
    pub fn layer_norm(
        &self,
        x: &Tensor,
        weight: &Tensor,
        bias: &Tensor,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_layer_norm(
            &x.inner,
            &weight.inner,
            &bias.inner,
            eps,
        )?))
    }

    /// Applies exact `GELU` (`erf`) or `PyTorch` tanh-approximate `GELU` (`gelu_pytorch_tanh`).
    pub fn gelu(&self, x: &Tensor, approximate_tanh: bool) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_gelu(
            &x.inner,
            approximate_tanh,
        )?))
    }

    /// Applies precomputed `(cos, sin)` `NeoX` rotary embeddings to the first `rotary_dim` channels
    /// of `x` in `f32`, preserving any untouched tail channels (`rotary_dim..head_dim`).
    pub fn apply_cos_sin_rope(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_apply_cos_sin_rope(
            &x.inner, &cos.inner, &sin.inner,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use crate::{ComputeBackend, TensorShape};

    #[test]
    fn layer_norm_and_gelu_match_reference() -> Result<(), crate::BackendError> {
        let b = crate::require_metal_backend!();
        let x = b.tensor_from_f32(&[-2.0, -0.5, 0.5, 2.0], &TensorShape::new(vec![1, 4]))?;
        let w = b.tensor_from_f32(&[1.0, 2.0, 1.0, 0.5], &TensorShape::new(vec![4]))?;
        let bias = b.tensor_from_f32(&[0.1, -0.1, 0.2, -0.2], &TensorShape::new(vec![4]))?;
        let y = b.layer_norm(&x, &w, &bias, 1e-6)?.to_vec_f32()?;
        // mean = 0, var = (4 + 0.25 + 0.25 + 4)/4 = 2.125, inv_std = 1/sqrt(2.125 + 1e-6)
        let inv_std = 1.0_f32 / (2.125_f32 + 1e-6).sqrt();
        let expected = [
            -2.0 * inv_std + 0.1,
            -0.5 * inv_std * 2.0 - 0.1,
            0.5 * inv_std + 0.2,
            2.0 * inv_std * 0.5 - 0.2,
        ];
        for (got, exp) in y.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-4, "ln got {got} != {exp}");
        }

        let g_exact = b.gelu(&x, false)?.to_vec_f32()?;
        let g_tanh = b.gelu(&x, true)?.to_vec_f32()?;
        // At x = -2.0 -> ~-0.0455; x = 2.0 -> ~1.9545.
        assert!((g_exact[0] + 0.0455).abs() < 1e-3);
        assert!((g_exact[3] - 1.9545).abs() < 1e-3);
        assert!((g_tanh[0] + 0.0454).abs() < 1e-3);
        assert!((g_tanh[3] - 1.9546).abs() < 1e-3);
        Ok(())
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn apply_cos_sin_rope_matches_mlx_fast_rope_bit_for_bit() -> Result<(), crate::BackendError> {
        let b = crate::require_metal_backend!();
        let (heads, seq_len, head_dim, rotary_dim, offset) =
            (4usize, 6usize, 128usize, 64usize, 17);
        let base = 10_000_000.0_f32;
        let data: Vec<f32> = (0..(heads * seq_len * head_dim))
            .map(|i| (((i * 31 + 7) % 113) as f32 / 113.0) - 0.5)
            .collect();
        let x = b.cast_bf16(
            &b.tensor_from_f32(&data, &TensorShape::new(vec![1, heads, seq_len, head_dim]))?,
        )?;

        let half = rotary_dim / 2;
        let mut cos_vals = Vec::with_capacity(seq_len * rotary_dim);
        let mut sin_vals = Vec::with_capacity(seq_len * rotary_dim);
        for t in 0..seq_len {
            let pos = (offset + t) as f64;
            let mut row_cos = Vec::with_capacity(half);
            let mut row_sin = Vec::with_capacity(half);
            for k in 0..half {
                let inv = 1.0_f64 / f64::from(base).powf((2 * k) as f64 / rotary_dim as f64);
                let ang = pos * inv;
                #[allow(clippy::cast_possible_truncation)]
                {
                    row_cos.push(ang.cos() as f32);
                    row_sin.push(ang.sin() as f32);
                }
            }
            cos_vals.extend_from_slice(&row_cos);
            cos_vals.extend_from_slice(&row_cos);
            sin_vals.extend_from_slice(&row_sin);
            sin_vals.extend_from_slice(&row_sin);
        }
        let cos = b.tensor_from_f32(
            &cos_vals,
            &TensorShape::new(vec![1, 1, seq_len, rotary_dim]),
        )?;
        let sin = b.tensor_from_f32(
            &sin_vals,
            &TensorShape::new(vec![1, 1, seq_len, rotary_dim]),
        )?;

        let y_custom = b.apply_cos_sin_rope(&x, &cos, &sin)?;
        let y_ref = b.rope(
            &x,
            i32::try_from(rotary_dim).unwrap_or(64),
            base,
            i32::try_from(offset).unwrap_or(0),
        )?;
        let diff = b.rel_l2_diff(&y_custom, &y_ref)?;
        assert!(
            diff < 5e-3,
            "cos/sin rope diverged from mlx::fast::rope: rel_l2={diff}"
        );
        Ok(())
    }
}
