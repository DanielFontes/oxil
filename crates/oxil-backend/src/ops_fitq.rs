//! Safe Rust wrappers for clean-room FITQ v1.0 / `oQh` v2 native Metal kernels.

use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi::raw;
use crate::ffi_fitq::raw_fitq;
use crate::tensor::Tensor;

/// Borrowed descriptor for a dense FITQ trellis linear projection (`t2`..`t6`).
#[derive(Clone, Copy)]
pub struct FitqTrellisLinearParams<'a> {
    /// Kernel-repacked `U32` trellis words.
    pub words: &'a Tensor,
    /// `F32` `[out_features]` effective row scales (`s_row * unit`).
    pub rscale: &'a Tensor,
    /// Optional `U32` LSB-first input sign words (`None` when `rot_in == 1`).
    pub isign: Option<&'a Tensor>,
    /// Optional `U32` LSB-first output sign words (`None` when `rot_out == 1`).
    pub osign: Option<&'a Tensor>,
    /// Output feature dimension `N` (`N % 16 == 0`).
    pub out_features: usize,
    /// Input feature dimension `K` (`K % 16 == 0`).
    pub in_features: usize,
    /// Canonical FITQ code ID (`0=t2`, `1=t2p5`, `2=t3`, `3=t3p5`, `4=t4`, `5=t5`, `6=t6`).
    pub code_id: i32,
    /// Input Hadamard block size (`1`, `16`..`4096`).
    pub rot_in: i32,
    /// Output Hadamard block size (`1`, `16`..`128`).
    pub rot_out: i32,
}

/// Borrowed descriptor for a dense FITQ `plain8` linear projection (`(u8 - 128) * rscale`).
#[derive(Clone, Copy)]
pub struct FitqPlain8LinearParams<'a> {
    /// `U8` `[out_features, in_features]` rotated quantized weights.
    pub q: &'a Tensor,
    /// `F32` `[out_features]` row scales.
    pub rscale: &'a Tensor,
    /// Optional `U32` LSB-first input sign words (`None` when `rot_in == 1`).
    pub isign: Option<&'a Tensor>,
    /// Optional `U32` LSB-first output sign words (`None` when `rot_out == 1`).
    pub osign: Option<&'a Tensor>,
    /// Input Hadamard block size (`1`, `16`..`4096`).
    pub rot_in: i32,
    /// Output Hadamard block size (`1`, `16`..`128`).
    pub rot_out: i32,
}

/// Borrowed descriptor for a stacked `MoE` FITQ trellis expert projection (homogeneous or mixed).
#[derive(Clone, Copy)]
pub struct FitqSwitchProj<'a> {
    /// Stacked 3D `[E, ...]` (`oQh` v2) or flat 1D slab (`.fitq` mixed) `U32` trellis words.
    pub words: &'a Tensor,
    /// `F32` `[E, out_features]` effective per-expert row scales.
    pub rscale: &'a Tensor,
    /// Optional `U32` input sign words (shared 2D or per-expert 3D).
    pub isign: Option<&'a Tensor>,
    /// Optional `U32` per-expert output sign words.
    pub osign: Option<&'a Tensor>,
    /// Per-expert output rows `N` (`2 * NI` for fused `gate_up`, `N` for `down`).
    pub out_features: usize,
    /// Per-expert input columns `K`.
    pub in_features: usize,
    /// Input Hadamard block size (`1`, `16`..`4096`).
    pub rot_in: i32,
    /// Output Hadamard block size (`1`, `16`..`128`).
    pub rot_out: i32,
    /// `true` when one `isign` buffer is shared across all experts.
    pub shared_isign: bool,
    /// Homogeneous FITQ code ID (`0..=6`, ignored when `mixed` is `Some`).
    pub code_id: i32,
    /// Per-expert `(expert_codes_u8 [E], word_offsets_i64 [E+1])` for heterogeneous `.fitq` layers.
    pub mixed: Option<(&'a Tensor, &'a Tensor)>,
}

/// Borrowed descriptor for deduplicated `L = 1..=8` routed `MoE` FITQ trellis decode.
pub struct FitqMoeDecodeParams<'a> {
    /// Number of routed experts `E`.
    pub num_experts: usize,
    /// Top-k routed experts selected per token (`1..=16`).
    pub top_k: usize,
    /// Whether top-k softmax weights are re-normalized to sum to `1.0`.
    pub norm_topk_prob: bool,
    /// Pre-computed router logits `[1, L, E]` or `[L, E]`.
    pub router_logits: &'a Tensor,
    /// Pre-computed shared expert branch output `[1, L, N]` or `[L, N]`.
    pub shared_out: &'a Tensor,
    /// Pre-computed shared expert gate logit `[1, L, 1]` or `[L]`.
    pub shared_gate_logit: &'a Tensor,
    /// Fused routed `[gate ; up]` projection (`out_features = 2 * NI`).
    pub gate_up: FitqSwitchProj<'a>,
    /// Routed `down` projection (`in_features = NI, out_features = N`).
    pub down: FitqSwitchProj<'a>,
}

fn to_i32(val: usize, label: &str) -> Result<i32, BackendError> {
    i32::try_from(val).map_err(|_| BackendError::InvalidShape(format!("{label} overflows i32")))
}

impl MlxBackend {
    /// Repacks canonical FITQ tile-major words (`[N/16, K/16, W]`) into Metal column-group order.
    pub fn fitq_repack_tiles(
        &self,
        canonical_words: &Tensor,
        n_rows: usize,
        k_cols: usize,
        code_id: i32,
    ) -> Result<Tensor, BackendError> {
        let n = to_i32(n_rows, "n_rows")?;
        let k = to_i32(k_cols, "k_cols")?;
        Ok(Tensor::from_raw(raw_fitq::op_fitq_repack_tiles(
            &canonical_words.inner,
            n,
            k,
            code_id,
        )?))
    }

    /// Applies `diag(isign) * H_{rot_in}` to 2D input `x [M, K]`, returning `(x_rot [M, K] f16, x_sum [M] f32)`.
    pub fn fitq_rotate_in(
        &self,
        x: &Tensor,
        isign: Option<&Tensor>,
        rot_in: i32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (sig, has_sig) = match isign {
            Some(s) => (s, true),
            None => (x, false),
        };
        let mut pair = raw_fitq::op_fitq_rotate_in(&x.inner, &sig.inner, has_sig, rot_in)?;
        let mut pin = pair
            .as_mut()
            .ok_or_else(|| BackendError::InvalidShape("null fitq_rotate_in pair".into()))?;
        let first = Tensor::from_raw(raw::pair_take_first(pin.as_mut())?);
        let second = Tensor::from_raw(raw::pair_take_second(pin)?);
        Ok((first, second))
    }

    /// Decodes FITQ `int8row` embedding lookup rows (`BF16`) for integer `indices`.
    pub fn fitq_decode_int8row(
        &self,
        q: &Tensor,
        rscale: &Tensor,
        indices: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_fitq::op_fitq_decode_int8row(
            &q.inner,
            &rscale.inner,
            &indices.inner,
        )?))
    }

    /// Decodes FITQ `packedrow` trellis embedding lookup rows (`BF16`) for integer `indices`.
    pub fn fitq_decode_packedrow(
        &self,
        words: &Tensor,
        rscale: &Tensor,
        indices: &Tensor,
        cols: usize,
        code_id: i32,
    ) -> Result<Tensor, BackendError> {
        let cols_i32 = to_i32(cols, "packedrow cols")?;
        Ok(Tensor::from_raw(raw_fitq::op_fitq_decode_packedrow(
            &words.inner,
            &rscale.inner,
            &indices.inner,
            cols_i32,
            code_id,
        )?))
    }

    /// Single-pass Weight-Outer FITQ trellis QMV for 2D `x [1..=8, K]` (0-ULP `L=8 == L=1`).
    pub fn fitq_trellis_qmv(
        &self,
        x_2d: &Tensor,
        p: &FitqTrellisLinearParams<'_>,
    ) -> Result<Tensor, BackendError> {
        let (in_sign, use_in_sign) = match p.isign {
            Some(s) => (s, true),
            None => (p.words, false),
        };
        let (out_sign, use_out_sign) = match p.osign {
            Some(s) => (s, true),
            None => (p.words, false),
        };
        Ok(Tensor::from_raw(raw_fitq::op_trellis_qmv(
            &x_2d.inner,
            &p.words.inner,
            &p.rscale.inner,
            &in_sign.inner,
            use_in_sign,
            &out_sign.inner,
            use_out_sign,
            to_i32(p.out_features, "out_features")?,
            to_i32(p.in_features, "in_features")?,
            p.code_id,
            p.rot_in,
            p.rot_out,
        )?))
    }

    /// Exact 16.0 KB TG SRAM prefill FITQ trellis GEMM for 2D `x [M, K]`.
    pub fn fitq_trellis_gemm(
        &self,
        x_2d: &Tensor,
        p: &FitqTrellisLinearParams<'_>,
    ) -> Result<Tensor, BackendError> {
        let (in_sign, use_in_sign) = match p.isign {
            Some(s) => (s, true),
            None => (p.words, false),
        };
        let (out_sign, use_out_sign) = match p.osign {
            Some(s) => (s, true),
            None => (p.words, false),
        };
        Ok(Tensor::from_raw(raw_fitq::op_trellis_gemm(
            &x_2d.inner,
            &p.words.inner,
            &p.rscale.inner,
            &in_sign.inner,
            use_in_sign,
            &out_sign.inner,
            use_out_sign,
            to_i32(p.out_features, "out_features")?,
            to_i32(p.in_features, "in_features")?,
            p.code_id,
            p.rot_in,
            p.rot_out,
        )?))
    }

    /// Applies a FITQ trellis linear projection to arbitrary-rank `x [..., K]`, dispatching
    /// `M <= 8` to single-pass 0-ULP `fitq_trellis_qmv` and `M > 8` to 16.0 KB `fitq_trellis_gemm`.
    pub fn fitq_trellis_linear(
        &self,
        x: &Tensor,
        p: &FitqTrellisLinearParams<'_>,
    ) -> Result<Tensor, BackendError> {
        let shape = x.shape();
        let Some(&last_k) = shape.last() else {
            return Err(BackendError::InvalidShape(
                "fitq_trellis_linear requires rank >= 1".into(),
            ));
        };
        if last_k != p.in_features {
            return Err(BackendError::InvalidShape(format!(
                "fitq_trellis_linear: input last dim {last_k} != K {}",
                p.in_features
            )));
        }
        let m: usize = shape[..shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                BackendError::InvalidShape("fitq_trellis_linear batch overflow".into())
            })?;
        let mut out_dims: Vec<i32> = Vec::with_capacity(shape.len());
        for &d in &shape[..shape.len() - 1] {
            out_dims.push(to_i32(d, "batch dim")?);
        }
        out_dims.push(to_i32(p.out_features, "out_features")?);
        if m == 0 {
            return self.zeros_like_dtype(&out_dims, x);
        }
        let x_2d = if shape.len() == 2 {
            x.clone()
        } else {
            self.reshape(x, &[to_i32(m, "M")?, to_i32(last_k, "K")?])?
        };
        let y_2d = if m <= 8 {
            self.fitq_trellis_qmv(&x_2d, p)?
        } else {
            self.fitq_trellis_gemm(&x_2d, p)?
        };
        if shape.len() == 2 {
            Ok(y_2d)
        } else {
            self.reshape(&y_2d, &out_dims)
        }
    }

    /// Single-pass Weight-Outer FITQ `plain8` QMV for 2D `x [1..=8, K]` (0-ULP `L=8 == L=1`).
    pub fn fitq_plain8_qmv(
        &self,
        x_2d: &Tensor,
        p: &FitqPlain8LinearParams<'_>,
    ) -> Result<Tensor, BackendError> {
        let (in_sign, use_in_sign) = match p.isign {
            Some(s) => (s, true),
            None => (p.q, false),
        };
        let (out_sign, use_out_sign) = match p.osign {
            Some(s) => (s, true),
            None => (p.q, false),
        };
        Ok(Tensor::from_raw(raw_fitq::op_fitq_plain8_qmv(
            &x_2d.inner,
            &p.q.inner,
            &p.rscale.inner,
            &in_sign.inner,
            use_in_sign,
            &out_sign.inner,
            use_out_sign,
            p.rot_in,
            p.rot_out,
        )?))
    }

    /// Exact 16.0 KB TG SRAM prefill FITQ `plain8` GEMM for 2D `x [M, K]`.
    pub fn fitq_plain8_gemm(
        &self,
        x_2d: &Tensor,
        p: &FitqPlain8LinearParams<'_>,
    ) -> Result<Tensor, BackendError> {
        let (in_sign, use_in_sign) = match p.isign {
            Some(s) => (s, true),
            None => (p.q, false),
        };
        let (out_sign, use_out_sign) = match p.osign {
            Some(s) => (s, true),
            None => (p.q, false),
        };
        Ok(Tensor::from_raw(raw_fitq::op_fitq_plain8_gemm(
            &x_2d.inner,
            &p.q.inner,
            &p.rscale.inner,
            &in_sign.inner,
            use_in_sign,
            &out_sign.inner,
            use_out_sign,
            p.rot_in,
            p.rot_out,
        )?))
    }

    /// Applies a FITQ `plain8` linear projection to arbitrary-rank `x [..., K]`.
    pub fn fitq_plain8_linear(
        &self,
        x: &Tensor,
        p: &FitqPlain8LinearParams<'_>,
    ) -> Result<Tensor, BackendError> {
        let shape = x.shape();
        let q_shape = p.q.shape();
        let (Some(&last_k), [out_features, in_features]) = (shape.last(), q_shape.as_slice())
        else {
            return Err(BackendError::InvalidShape(
                "fitq_plain8_linear requires rank >= 1 input and 2D q weight".into(),
            ));
        };
        if last_k != *in_features {
            return Err(BackendError::InvalidShape(format!(
                "fitq_plain8_linear: input last dim {last_k} != K {in_features}"
            )));
        }
        let m: usize = shape[..shape.len() - 1]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                BackendError::InvalidShape("fitq_plain8_linear batch overflow".into())
            })?;
        let mut out_dims: Vec<i32> = Vec::with_capacity(shape.len());
        for &d in &shape[..shape.len() - 1] {
            out_dims.push(to_i32(d, "batch dim")?);
        }
        out_dims.push(to_i32(*out_features, "out_features")?);
        if m == 0 {
            return self.zeros_like_dtype(&out_dims, x);
        }
        let x_2d = if shape.len() == 2 {
            x.clone()
        } else {
            self.reshape(x, &[to_i32(m, "M")?, to_i32(last_k, "K")?])?
        };
        let y_2d = if m <= 8 {
            self.fitq_plain8_qmv(&x_2d, p)?
        } else {
            self.fitq_plain8_gemm(&x_2d, p)?
        };
        if shape.len() == 2 {
            Ok(y_2d)
        } else {
            self.reshape(&y_2d, &out_dims)
        }
    }

    /// Runs deduplicated `L = 1..=8` FITQ trellis routed `MoE` decode with 0-ULP `L=8 == L=1` parity.
    pub fn fitq_trellis_moe_routed_decode(
        &self,
        x: &Tensor,
        p: &FitqMoeDecodeParams<'_>,
    ) -> Result<Tensor, BackendError> {
        let gu = &p.gate_up;
        let dn = &p.down;
        if !gu.out_features.is_multiple_of(2) || gu.out_features / 2 != dn.in_features {
            return Err(BackendError::InvalidShape(format!(
                "fitq_trellis_moe_routed_decode: gate_up out {} != 2 * down in {}",
                gu.out_features, dn.in_features
            )));
        }
        let (gu_in_sign, gu_use_in) = match gu.isign {
            Some(s) => (s, 1),
            None => (gu.words, 0),
        };
        let (gu_out_sign, gu_use_out) = match gu.osign {
            Some(s) => (s, 1),
            None => (gu.words, 0),
        };
        let (gu_ec, gu_wo, gu_mixed) = match gu.mixed {
            Some((ec, wo)) => (ec, wo, 1),
            None => (gu.words, gu.words, 0),
        };
        let (dn_in_sign, dn_use_in) = match dn.isign {
            Some(s) => (s, 1),
            None => (dn.words, 0),
        };
        let (dn_out_sign, dn_use_out) = match dn.osign {
            Some(s) => (s, 1),
            None => (dn.words, 0),
        };
        let (dn_ec, dn_wo, dn_mixed) = match dn.mixed {
            Some((ec, wo)) => (ec, wo, 1),
            None => (dn.words, dn.words, 0),
        };
        let spec = [
            to_i32(p.num_experts, "num_experts")?,
            to_i32(p.top_k, "top_k")?,
            i32::from(p.norm_topk_prob),
            to_i32(gu.in_features, "k_dim")?,
            to_i32(dn.in_features, "ni_dim")?,
            to_i32(dn.out_features, "n_dim")?,
            gu.code_id,
            gu.rot_in,
            gu.rot_out,
            gu_use_in,
            i32::from(gu.shared_isign),
            gu_use_out,
            dn.code_id,
            dn.rot_in,
            dn.rot_out,
            dn_use_in,
            i32::from(dn.shared_isign),
            dn_use_out,
            gu_mixed,
            dn_mixed,
        ];
        Ok(Tensor::from_raw(raw_fitq::op_trellis_moe_routed_decode(
            &x.inner,
            &p.router_logits.inner,
            &p.shared_out.inner,
            &p.shared_gate_logit.inner,
            &gu.words.inner,
            &gu.rscale.inner,
            &gu_in_sign.inner,
            &gu_out_sign.inner,
            &gu_ec.inner,
            &gu_wo.inner,
            &dn.words.inner,
            &dn.rscale.inner,
            &dn_in_sign.inner,
            &dn_out_sign.inner,
            &dn_ec.inner,
            &dn_wo.inner,
            &spec,
        )?))
    }

    /// Runs grouped 16.0 KB TG SRAM prefill FITQ trellis `MoE` projection on sorted tokens.
    pub fn fitq_trellis_moe_prefill(
        &self,
        sorted_x_2d: &Tensor,
        sorted_idx_1d: &Tensor,
        num_experts: usize,
        proj: &FitqSwitchProj<'_>,
    ) -> Result<Tensor, BackendError> {
        let (in_sign, use_in_sign) = match proj.isign {
            Some(s) => (s, 1),
            None => (proj.words, 0),
        };
        let (out_sign, use_out_sign) = match proj.osign {
            Some(s) => (s, 1),
            None => (proj.words, 0),
        };
        let (ec, wo, is_mixed) = match proj.mixed {
            Some((c, o)) => (c, o, 1),
            None => (proj.words, proj.words, 0),
        };
        let spec = [
            to_i32(num_experts, "num_experts")?,
            to_i32(proj.out_features, "out_features")?,
            to_i32(proj.in_features, "in_features")?,
            proj.code_id,
            proj.rot_in,
            proj.rot_out,
            use_in_sign,
            i32::from(proj.shared_isign),
            use_out_sign,
            is_mixed,
        ];
        Ok(Tensor::from_raw(raw_fitq::op_trellis_moe_prefill(
            &sorted_x_2d.inner,
            &sorted_idx_1d.inner,
            &proj.words.inner,
            &proj.rscale.inner,
            &in_sign.inner,
            &out_sign.inner,
            &ec.inner,
            &wo.inner,
            &spec,
        )?))
    }
}
