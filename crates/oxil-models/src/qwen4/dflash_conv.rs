//! `DFlash2` wrapped sublayer dynamic grouped causal convolution.

use oxil_backend::{MlxBackend, Tensor};

use crate::ModelError;
use crate::qwen4::dflash_config::DFlashConfig;
use crate::qwen4::dflash_layer::maybe_quantize_linear;
use crate::weights::{LinearWeights, WeightStore};

/// Wrapped sublayer K-tap grouped causal dynamic convolution (`DFlash2`).
///
/// For each block position `t`, channel group `g`, and tap `j`:
/// `out[t] = sum_{j=0..taps, t >= j} (base[side, j] + delta[t, side, j, g]) * x[t - j]`.
pub(super) struct DFlashGroupedConv {
    pub(super) taps: usize,
    pub(super) num_groups: usize,
    pub(super) group_size: usize,
    pub(super) base_side0_f32: Tensor,
    pub(super) base_side1_f32: Tensor,
    pub(super) kernel_projection: LinearWeights,
}

impl DFlashGroupedConv {
    pub(super) fn load(
        backend: &MlxBackend,
        store: &mut WeightStore,
        prefix: &str,
        cfg: &DFlashConfig,
        quantize: bool,
    ) -> Result<Self, ModelError> {
        let base_raw = store.take_tensor(&format!("{prefix}.base_kernel"))?;
        let taps = cfg.conv_kernel_size;
        let num_groups = cfg.hidden_size / cfg.conv_group_size;
        let group_size = cfg.conv_group_size;
        let (ti, gi, gsi, hi) = (
            to_i32(taps)?,
            to_i32(num_groups)?,
            to_i32(group_size)?,
            to_i32(cfg.hidden_size)?,
        );
        let base_f32 = backend.cast_f32(&base_raw)?;
        let s0 = backend.slice(&base_f32, &[0, 0, 0], &[1, ti, hi])?;
        let s1 = backend.slice(&base_f32, &[1, 0, 0], &[2, ti, hi])?;
        let base_side0_f32 = backend.reshape(&s0, &[1, ti, gi, gsi])?;
        let base_side1_f32 = backend.reshape(&s1, &[1, ti, gi, gsi])?;
        let proj_w = store.take_tensor(&format!("{prefix}.kernel_projection.weight"))?;
        let kernel_projection = maybe_quantize_linear(backend, proj_w, quantize)?;
        let mut ev = backend.eval_batch();
        ev.push(&base_side0_f32);
        ev.push(&base_side1_f32);
        kernel_projection.push_eval(&mut ev);
        ev.eval()?;
        Ok(Self {
            taps,
            num_groups,
            group_size,
            base_side0_f32,
            base_side1_f32,
            kernel_projection,
        })
    }

    /// Computes `(convolved_input, raw_proj)` from sublayer input `[1, L, H]` using 1-launch
    /// packed Metal conv (zero `cast_f32`, `slice`, `squeeze`, or contiguous copy launches).
    pub(super) fn prepare(
        &self,
        backend: &MlxBackend,
        x: &Tensor,
    ) -> Result<(Tensor, Tensor), ModelError> {
        let proj = self.kernel_projection.forward(backend, x)?;
        let y = backend.dflash_grouped_conv_packed(
            x,
            &proj,
            &self.base_side0_f32,
            None,
            0,
            to_i32(self.taps)?,
            to_i32(self.num_groups)?,
            to_i32(self.group_size)?,
        )?;
        Ok((y, proj))
    }

    /// Applies the deferred side-1 convolution to sublayer output `[1, L, H]` with optional
    /// fused residual add (`conv(x) + residual`).
    pub(super) fn finish(
        &self,
        backend: &MlxBackend,
        x: &Tensor,
        proj: &Tensor,
        residual: Option<&Tensor>,
    ) -> Result<Tensor, ModelError> {
        Ok(backend.dflash_grouped_conv_packed(
            x,
            proj,
            &self.base_side1_f32,
            residual,
            1,
            to_i32(self.taps)?,
            to_i32(self.num_groups)?,
            to_i32(self.group_size)?,
        )?)
    }
}

pub(super) fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}

#[cfg(test)]
mod tests {
    use oxil_backend::{ComputeBackend, TensorShape};

    use super::*;

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn dflash_grouped_conv_causal_two_tap_matches_manual_reference() -> Result<(), ModelError> {
        let backend = oxil_backend::require_metal_backend!();
        let x_data: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let x = backend.tensor_from_f32(&x_data, &TensorShape::new(vec![1, 4, 4]))?;
        let base_s0 = backend.tensor_from_f32(
            &[1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5],
            &TensorShape::new(vec![1, 2, 2, 2]),
        )?;
        let conv = DFlashGroupedConv {
            taps: 2,
            num_groups: 2,
            group_size: 2,
            base_side0_f32: base_s0.clone(),
            base_side1_f32: base_s0,
            kernel_projection: LinearWeights::Dense(backend.zeros_f32(&[8, 4])?),
        };
        let (y, d1) = conv.prepare(&backend, &x)?;
        let y_vec = y.to_vec_f32()?;
        for t in 0..4 {
            for c in 0..4 {
                let prev = if t == 0 { 0.0 } else { x_data[(t - 1) * 4 + c] };
                let expected = x_data[t * 4 + c] + 0.5 * prev;
                assert!(
                    (y_vec[t * 4 + c] - expected).abs() < 1e-5,
                    "mismatch at t={t}, c={c}: {} vs {expected}",
                    y_vec[t * 4 + c]
                );
            }
        }
        assert_eq!(conv.finish(&backend, &x, &d1, None)?.to_vec_f32()?, y_vec);
        Ok(())
    }
}
