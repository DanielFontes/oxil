//! Fused Metal pointwise/decode kernels and zero-copy in-place KV buffer updates.

use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi::raw;
use crate::tensor::{Tensor, unpack_pair};

/// Output tensors produced by the 1-launch Metal GDN decode prep kernel.
pub struct GdnDecodePrep {
    /// Updated trailing `conv1d` frame state `[1, 3, conv_dim]`.
    pub conv_state: Tensor,
    /// L2-normalized scaled queries `[1, 1, num_k_heads, head_dim]`.
    pub q_norm: Tensor,
    /// L2-normalized keys `[1, 1, num_k_heads, head_dim]`.
    pub k_norm: Tensor,
    /// Post-`SiLU` values `[1, 1, num_v_heads, head_dim]`.
    pub values: Tensor,
    /// FP32 exponential decay factors `[1, 1, num_v_heads]`.
    pub decay: Tensor,
    /// Sigmoid learning rates `[1, 1, num_v_heads]`.
    pub beta: Tensor,
}

impl MlxBackend {
    /// Fused Metal zero-centered `RMSNorm` (`y * (1 + weight)`), optional `group_size > 0`.
    pub fn zero_centered_rms_norm_metal(
        &self,
        input: &Tensor,
        weight: &Tensor,
        group_size: i32,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_zero_centered_rms_norm_metal(
            &input.inner,
            &weight.inner,
            group_size,
            eps,
        )?))
    }

    /// Fused Metal gated `RMSNorm` (`rms_norm(x) * act(gate)`).
    pub fn rms_norm_gated_metal(
        &self,
        input: &Tensor,
        weight: &Tensor,
        gate: &Tensor,
        eps: f32,
        use_sigmoid: bool,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_rms_norm_gated_metal(
            &input.inner,
            &weight.inner,
            &gate.inner,
            eps,
            use_sigmoid,
        )?))
    }

    /// Zero-copy strided-gate Metal `RMSNorm` reading `out_gate` directly from contiguous
    /// `fused [1, L, stride]` at `z_offset`, avoiding non-contiguous slice copies on `L > 1`.
    pub fn rms_norm_gated_fused_metal(
        &self,
        input: &Tensor,
        weight: &Tensor,
        fused: &Tensor,
        z_offset: i32,
        eps: f32,
        use_sigmoid: bool,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_rms_norm_gated_fused_metal(
            &input.inner,
            &weight.inner,
            &fused.inner,
            z_offset,
            eps,
            use_sigmoid,
        )?))
    }

    /// Fused Metal Hyper-Connection stream mixer: `mean(sigmoid(up) * normed, axis=-2)`.
    pub fn hc_mix_streams(
        &self,
        up: &Tensor,
        normed: &Tensor,
        hc_count: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_hc_mix_streams(
            &up.inner,
            &normed.inner,
            hc_count,
        )?))
    }

    /// Fused Metal Hyper-Connection residual injection: `hyper_input + branch * inj_weights`.
    pub fn hc_inject(
        &self,
        hyper_input: &Tensor,
        branch: &Tensor,
        injection_weights: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_hc_inject(
            &hyper_input.inner,
            &branch.inner,
            &injection_weights.inner,
        )?))
    }

    /// Fused Metal split + activation for concatenated `[down | inject]` HC output:
    /// returns `(silu(down / hc_count), 2 * sigmoid(inject / hc_count))`.
    pub fn hc_down_silu_inject(
        &self,
        raw_down_inj: &Tensor,
        down_dim: i32,
        hc_count: i32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        unpack_pair(raw::op_hc_down_silu_inject(
            &raw_down_inj.inner,
            down_dim,
            hc_count,
        )?)
    }

    /// Fused Metal `SwiGLU` over concatenated `[gate | up]` last dimension.
    pub fn swiglu_split(&self, gate_up: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_swiglu_split(&gate_up.inner)?))
    }

    /// Consumes `src` by value and writes `update` into `[start..stop]` in-place when refcount is 1.
    pub fn slice_update_inplace(
        &self,
        mut src: Tensor,
        update: &Tensor,
        start: &[i32],
        stop: &[i32],
    ) -> Result<Tensor, BackendError> {
        let pin = src
            .inner
            .as_mut()
            .ok_or_else(|| BackendError::InvalidShape("null tensor in slice_update".into()))?;
        Ok(Tensor::from_raw(raw::op_slice_update_inplace(
            pin,
            &update.inner,
            start,
            stop,
        )?))
    }

    /// Runs the 1-launch fused Metal GDN decode prep (`T = 1`, `conv_kernel_size = 4`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_decode_prep(
        &self,
        conv_state: &Tensor,
        fused_qkvzba: &Tensor,
        conv_weight: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        key_heads: i32,
        value_heads: i32,
        head_dim: i32,
        z_dim: i32,
    ) -> Result<GdnDecodePrep, BackendError> {
        let mut raw_out = raw::op_gdn_decode_prep(
            &conv_state.inner,
            &fused_qkvzba.inner,
            &conv_weight.inner,
            &a_log.inner,
            &dt_bias.inner,
            key_heads,
            value_heads,
            head_dim,
            z_dim,
        )?;
        Self::unpack_gdn_prep(raw_out.as_mut())
    }

    /// 2-branch speculative tree variant of [`Self::gdn_decode_prep`] (`trunk = 0..trunk_len`,
    /// `alt = trunk_len..L` forked from `fork_idx`), reusing the same 1-launch Metal kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_decode_prep_tree(
        &self,
        conv_state: &Tensor,
        fused_qkvzba: &Tensor,
        conv_weight: &Tensor,
        a_log: &Tensor,
        dt_bias: &Tensor,
        key_heads: i32,
        value_heads: i32,
        head_dim: i32,
        z_dim: i32,
        trunk_len: i32,
        fork_idx: i32,
    ) -> Result<GdnDecodePrep, BackendError> {
        let mut raw_out = raw::op_gdn_decode_prep_tree(
            &conv_state.inner,
            &fused_qkvzba.inner,
            &conv_weight.inner,
            &a_log.inner,
            &dt_bias.inner,
            key_heads,
            value_heads,
            head_dim,
            z_dim,
            trunk_len,
            fork_idx,
        )?;
        Self::unpack_gdn_prep(raw_out.as_mut())
    }

    fn unpack_gdn_prep(
        raw_out: Option<std::pin::Pin<&mut raw::GdnDecodePrepOut>>,
    ) -> Result<GdnDecodePrep, BackendError> {
        let mut pin =
            raw_out.ok_or_else(|| BackendError::InvalidShape("null GdnDecodePrepOut".into()))?;
        let conv_state = Tensor::from_raw(raw::gdn_prep_take_conv(pin.as_mut())?);
        let q_norm = Tensor::from_raw(raw::gdn_prep_take_q(pin.as_mut())?);
        let k_norm = Tensor::from_raw(raw::gdn_prep_take_k(pin.as_mut())?);
        let values = Tensor::from_raw(raw::gdn_prep_take_v(pin.as_mut())?);
        let decay = Tensor::from_raw(raw::gdn_prep_take_g(pin.as_mut())?);
        let beta = Tensor::from_raw(raw::gdn_prep_take_beta(pin.as_mut())?);
        Ok(GdnDecodePrep {
            conv_state,
            q_norm,
            k_norm,
            values,
            decay,
            beta,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::{BackendError, ComputeBackend, TensorShape};

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap
    )]
    fn metal_pointwise_and_gdn_decode_prep_match_unfused_reference() -> Result<(), BackendError> {
        let backend = crate::require_metal_backend!();

        let x_vals: Vec<f32> = (0..1024).map(|i| ((i % 19) as f32 - 9.0) * 0.15).collect();
        let w_vals: Vec<f32> = (0..512).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let x = backend.tensor_from_f32(&x_vals, &TensorShape::new(vec![1, 2, 512]))?;
        let w = backend.tensor_from_f32(&w_vals, &TensorShape::new(vec![512]))?;
        let ref_norm = backend.zero_centered_rms_norm(&x, &w, 128, 1e-6)?;
        let met_norm = backend.zero_centered_rms_norm_metal(&x, &w, 128, 1e-6)?;
        assert!(backend.rel_l2_diff(&met_norm, &ref_norm)? < 1e-5);
        // Broadcast single-group weight `[D]` across `G` groups (PLE norm_key/query/conv layout).
        let w_bcast = backend.tensor_from_f32(&w_vals[..128], &TensorShape::new(vec![128]))?;
        let ref_bcast = backend.zero_centered_rms_norm(&x, &w_bcast, 128, 1e-6)?;
        let met_bcast = backend.zero_centered_rms_norm_metal(&x, &w_bcast, 128, 1e-6)?;
        assert!(backend.rel_l2_diff(&met_bcast, &ref_bcast)? < 1e-5);

        let g_vals: Vec<f32> = (0..256).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();
        let x2 = backend.tensor_from_f32(&x_vals[..256], &TensorShape::new(vec![1, 2, 128]))?;
        let g2 = backend.tensor_from_f32(&g_vals, &TensorShape::new(vec![1, 2, 128]))?;
        let w2 = backend.tensor_from_f32(&w_vals[..128], &TensorShape::new(vec![128]))?;
        let ref_rg = backend.rms_norm_gated(&x2, &w2, &g2, 1e-6, true)?;
        let met_rg = backend.rms_norm_gated_metal(&x2, &w2, &g2, 1e-6, true)?;
        assert!(backend.rel_l2_diff(&met_rg, &ref_rg)? < 1e-5);

        let up = backend.tensor_from_f32(&x_vals, &TensorShape::new(vec![1, 2, 512]))?;
        let mixed = backend.hc_mix_streams(&up, &met_norm, 4)?;
        let gate_ref = backend.reshape(&backend.sigmoid(&up)?, &[1, 2, 4, 128])?;
        let str_ref = backend.reshape(&met_norm, &[1, 2, 4, 128])?;
        let mixed_ref = backend.mean_axis(&backend.mul(&gate_ref, &str_ref)?, -2, false)?;
        assert!(backend.rel_l2_diff(&mixed, &mixed_ref)? < 1e-5);

        let raw_di = backend.tensor_from_f32(&x_vals[..136], &TensorShape::new(vec![1, 2, 68]))?;
        let (mix_m, inj_m) = backend.hc_down_silu_inject(&raw_di, 64, 4)?;
        let d_ref = backend
            .silu(&backend.scale(&backend.slice(&raw_di, &[0, 0, 0], &[1, 2, 64])?, 0.25)?)?;
        let i_ref = backend.scale(
            &backend.sigmoid(
                &backend.scale(&backend.slice(&raw_di, &[0, 0, 64], &[1, 2, 68])?, 0.25)?,
            )?,
            2.0,
        )?;
        assert!(backend.rel_l2_diff(&mix_m, &d_ref)? < 1e-5);
        assert!(backend.rel_l2_diff(&inj_m, &i_ref)? < 1e-5);

        let inj_out = backend.hc_inject(&x, &mixed, &inj_m)?;
        let inj_ref = backend.add(
            &x,
            &backend.reshape(
                &backend.mul(
                    &backend.expand_dims(&mixed, -2)?,
                    &backend.expand_dims(&inj_m, -1)?,
                )?,
                &[1, 2, 512],
            )?,
        )?;
        assert!(backend.rel_l2_diff(&inj_out, &inj_ref)? < 1e-5);

        let sw = backend.swiglu_split(&x2)?;
        let sw_ref = backend.mul(
            &backend.silu(&backend.slice(&x2, &[0, 0, 0], &[1, 2, 64])?)?,
            &backend.slice(&x2, &[0, 0, 64], &[1, 2, 128])?,
        )?;
        assert!(backend.rel_l2_diff(&sw, &sw_ref)? < 1e-5);

        let buf = backend.zeros_f32(&[1, 2, 8, 4])?;
        let upd = backend.tensor_from_f32(&[7.0_f32; 8], &TensorShape::new(vec![1, 2, 1, 4]))?;
        let buf = backend.slice_update_inplace(buf, &upd, &[0, 0, 3, 0], &[1, 2, 4, 4])?;
        let check = backend.slice(&buf, &[0, 0, 3, 0], &[1, 2, 4, 4])?;
        assert_eq!(check.to_vec_f32()?, vec![7.0_f32; 8]);
        Ok(())
    }

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap
    )]
    fn metal_gdn_decode_prep_matches_unfused_reference() -> Result<(), BackendError> {
        let backend = crate::require_metal_backend!();
        let (hk, hv, d, z_dim) = (2usize, 4usize, 128usize, 512usize);
        let conv_dim = (2 * hk + hv) * d;
        let fused_dim = conv_dim + z_dim + 2 * hv;
        let state_vals: Vec<f32> = (0..3 * conv_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let fused_vals: Vec<f32> = (0..fused_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let weight_vals: Vec<f32> = (0..conv_dim * 4)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.1)
            .collect();
        let cs = backend.cast_bf16(
            &backend.tensor_from_f32(&state_vals, &TensorShape::new(vec![1, 3, conv_dim]))?,
        )?;
        let fused = backend.cast_bf16(
            &backend.tensor_from_f32(&fused_vals, &TensorShape::new(vec![1, 1, fused_dim]))?,
        )?;
        let cw = backend.cast_bf16(
            &backend.tensor_from_f32(&weight_vals, &TensorShape::new(vec![conv_dim, 4, 1]))?,
        )?;
        let a_log =
            backend.tensor_from_f32(&[-1.0, -2.0, -0.5, -3.0], &TensorShape::new(vec![hv]))?;
        let dt_bias = backend.cast_bf16(
            &backend.tensor_from_f32(&[0.1, -0.2, 0.3, 0.0], &TensorShape::new(vec![hv]))?,
        )?;

        let prep = backend.gdn_decode_prep(&cs, &fused, &cw, &a_log, &dt_bias, 2, 4, 128, 512)?;

        let qkv_new = backend.slice(&fused, &[0, 0, 0], &[1, 1, conv_dim as i32])?;
        let b_raw = backend.slice(
            &fused,
            &[0, 0, (conv_dim + z_dim) as i32],
            &[1, 1, (conv_dim + z_dim + hv) as i32],
        )?;
        let a_raw = backend.slice(
            &fused,
            &[0, 0, (conv_dim + z_dim + hv) as i32],
            &[1, 1, fused_dim as i32],
        )?;
        let ci = backend.concat2(&cs, &qkv_new, 1)?;
        let co = backend.silu(&backend.conv1d(&ci, &cw, 1, 0, 1, conv_dim as i32)?)?;
        let qr = backend.reshape(
            &backend.slice(&co, &[0, 0, 0], &[1, 1, (hk * d) as i32])?,
            &[1, 1, hk as i32, d as i32],
        )?;
        let kr = backend.reshape(
            &backend.slice(&co, &[0, 0, (hk * d) as i32], &[1, 1, (2 * hk * d) as i32])?,
            &[1, 1, hk as i32, d as i32],
        )?;
        let vr = backend.reshape(
            &backend.slice(&co, &[0, 0, (2 * hk * d) as i32], &[1, 1, conv_dim as i32])?,
            &[1, 1, hv as i32, d as i32],
        )?;
        let (qn_ref, kn_ref) = backend.gdn_normalize_qk(&qr, &kr)?;
        let (g_ref, b_ref) = backend.gdn_compute_g_beta(&a_log, &a_raw, &b_raw, &dt_bias)?;
        let dq = backend.rel_l2_diff(&prep.q_norm, &qn_ref)?;
        let dk = backend.rel_l2_diff(&prep.k_norm, &kn_ref)?;
        let dv = backend.rel_l2_diff(&prep.values, &vr)?;
        let dg = backend.rel_l2_diff(&prep.decay, &g_ref)?;
        let db = backend.rel_l2_diff(&prep.beta, &b_ref)?;
        assert!(dq < 1e-2, "q_norm diff {dq}");
        assert!(dk < 1e-2, "k_norm diff {dk}");
        assert!(dv < 1e-2, "values diff {dv}");
        assert!(dg < 1e-2, "decay diff {dg}");
        assert!(db < 1e-2, "beta diff {db}");
        Ok(())
    }
}
