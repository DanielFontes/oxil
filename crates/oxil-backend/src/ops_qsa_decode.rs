//! Phase 3.4 single-row embedding slice ops and fused QSA 1-token decode prep/gate Metal kernels.

use crate::error::BackendError;
use crate::ffi_extra::raw_extra;
use crate::tensor::Tensor;
use crate::{MlxBackend, QuantArgs};

/// Pre-rotated, normalized outputs produced by the 1-launch `oxil_qsa_decode_prep` kernel.
pub struct QsaDecodePrep {
    /// Rotated, normalized attention queries `[1, num_heads, 1, head_dim]`.
    pub queries: Tensor,
    /// Rotated, normalized attention keys `[1, num_kv_heads, 1, head_dim]`.
    pub keys: Tensor,
    /// Contiguous attention values `[1, num_kv_heads, 1, head_dim]`.
    pub values: Tensor,
    /// Rotated, normalized QSA indexer queries `[1, idx_heads, 1, idx_dim]`.
    pub q_idx_rot: Tensor,
    /// Unpooled pre-`RoPE` QSA indexer key `[1, 1, idx_dim]`.
    pub raw_k_idx: Tensor,
}

/// Geometry and `RoPE` parameters for `MlxBackend::qsa_decode_prep`.
#[derive(Debug, Clone, Copy)]
pub struct QsaDecodePrepParams {
    /// Number of query heads (`16`).
    pub num_heads: i32,
    /// Number of KV heads (`2`).
    pub num_kv_heads: i32,
    /// Head dimension (`256`).
    pub head_dim: i32,
    /// Number of QSA indexer query heads (`4`).
    pub idx_heads: i32,
    /// QSA indexer head dimension (`128`).
    pub idx_dim: i32,
    /// Current token global position offset.
    pub offset: i32,
    /// `RoPE` base frequency (`1e7`).
    pub rope_theta: f32,
    /// `RMSNorm` epsilon (`1e-6`).
    pub eps: f32,
}

impl MlxBackend {
    /// Dequantizes a single row `[row_idx..row_idx+1]` via zero-copy `mx::slice`, avoiding
    /// MLX's 50 MB command-buffer flush on large embedding tables (`embed_tokens`, PLE shards).
    pub fn quantized_embedding_single_row(
        &self,
        row_idx: i32,
        weight: &Tensor,
        scales: &Tensor,
        biases: Option<&Tensor>,
        args: QuantArgs<'_>,
    ) -> Result<Tensor, BackendError> {
        let (b_ref, has_b) = match biases {
            Some(b) => (&b.inner, true),
            None => (&scales.inner, false),
        };
        Ok(Tensor::from_raw(
            raw_extra::op_quantized_embedding_single_row(
                row_idx,
                &weight.inner,
                &scales.inner,
                b_ref,
                has_b,
                args.group_size,
                args.bits,
                args.mode,
            )?,
        ))
    }

    /// Dequantizes already-gathered packed `(weight, scales, biases)` rows in one Metal launch.
    pub fn dequantize_affine(
        &self,
        weight: &Tensor,
        scales: &Tensor,
        biases: Option<&Tensor>,
        args: QuantArgs<'_>,
    ) -> Result<Tensor, BackendError> {
        let (b_ref, has_b) = match biases {
            Some(b) => (&b.inner, true),
            None => (&scales.inner, false),
        };
        Ok(Tensor::from_raw(raw_extra::op_dequantize_affine(
            &weight.inner,
            &scales.inner,
            b_ref,
            has_b,
            args.group_size,
            args.bits,
            args.mode,
        )?))
    }

    /// Fuses 21 MLX ops (`slice` + `reshape` + 3x `RMSNorm` + 3x `transpose` + 3x `RoPE`)
    /// into ONE Metal launch for QSA decode/prefill (`B=1, L>=1, D=256, D_idx=128, rot=64`).
    pub fn qsa_decode_prep(
        &self,
        fused: &Tensor,
        q_norm: &Tensor,
        k_norm: &Tensor,
        q_idx_norm: &Tensor,
        params: QsaDecodePrepParams,
    ) -> Result<QsaDecodePrep, BackendError> {
        let (prep, _) = Self::qsa_prep_impl(fused, q_norm, k_norm, q_idx_norm, params, false)?;
        Ok(prep)
    }

    /// 2-branch speculative tree variant of [`Self::qsa_decode_prep`] applying tree-depth `RoPE`
    /// positions (`trunk = 0..trunk_len`, `alt = trunk_len..L` at depths `fork_idx + 1 + r`).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_decode_prep_tree(
        &self,
        fused: &Tensor,
        q_norm: &Tensor,
        k_norm: &Tensor,
        q_idx_norm: &Tensor,
        params: QsaDecodePrepParams,
        trunk_len: i32,
        fork_idx: i32,
    ) -> Result<QsaDecodePrep, BackendError> {
        let mut raw = raw_extra::op_qsa_decode_prep_tree(
            &fused.inner,
            &q_norm.inner,
            &k_norm.inner,
            &q_idx_norm.inner,
            params.num_heads,
            params.num_kv_heads,
            params.head_dim,
            params.idx_heads,
            params.idx_dim,
            params.offset,
            params.rope_theta,
            params.eps,
            false,
            trunk_len,
            fork_idx,
        )?;
        let mut pin = raw
            .as_mut()
            .ok_or_else(|| BackendError::InvalidShape("null QsaDecodePrepOut".into()))?;
        Ok(QsaDecodePrep {
            queries: Tensor::from_raw(raw_extra::qsa_prep_take_q(pin.as_mut())),
            keys: Tensor::from_raw(raw_extra::qsa_prep_take_k(pin.as_mut())),
            values: Tensor::from_raw(raw_extra::qsa_prep_take_v(pin.as_mut())),
            q_idx_rot: Tensor::from_raw(raw_extra::qsa_prep_take_q_idx(pin.as_mut())),
            raw_k_idx: Tensor::from_raw(raw_extra::qsa_prep_take_k_idx(pin)),
        })
    }

    /// Same 1-launch fused QSA prep, additionally returning post-`k_norm` pre-`RoPE` keys
    /// `[1, num_kv_heads, L, head_dim]` for zero-overhead `HYPIC-Qwen4` chunk capture.
    pub fn qsa_capture_prep(
        &self,
        fused: &Tensor,
        q_norm: &Tensor,
        k_norm: &Tensor,
        q_idx_norm: &Tensor,
        params: QsaDecodePrepParams,
    ) -> Result<(QsaDecodePrep, Tensor), BackendError> {
        Self::qsa_prep_impl(fused, q_norm, k_norm, q_idx_norm, params, true)
    }

    fn qsa_prep_impl(
        fused: &Tensor,
        q_norm: &Tensor,
        k_norm: &Tensor,
        q_idx_norm: &Tensor,
        params: QsaDecodePrepParams,
        emit_pre_rope: bool,
    ) -> Result<(QsaDecodePrep, Tensor), BackendError> {
        let mut raw = raw_extra::op_qsa_decode_prep(
            &fused.inner,
            &q_norm.inner,
            &k_norm.inner,
            &q_idx_norm.inner,
            params.num_heads,
            params.num_kv_heads,
            params.head_dim,
            params.idx_heads,
            params.idx_dim,
            params.offset,
            params.rope_theta,
            params.eps,
            emit_pre_rope,
        )?;
        let mut pin = raw
            .as_mut()
            .ok_or_else(|| BackendError::InvalidShape("null QsaDecodePrepOut".into()))?;
        let prep = QsaDecodePrep {
            queries: Tensor::from_raw(raw_extra::qsa_prep_take_q(pin.as_mut())),
            keys: Tensor::from_raw(raw_extra::qsa_prep_take_k(pin.as_mut())),
            values: Tensor::from_raw(raw_extra::qsa_prep_take_v(pin.as_mut())),
            q_idx_rot: Tensor::from_raw(raw_extra::qsa_prep_take_q_idx(pin.as_mut())),
            raw_k_idx: Tensor::from_raw(raw_extra::qsa_prep_take_k_idx(pin.as_mut())),
        };
        let pre_rope_k = Tensor::from_raw(raw_extra::qsa_prep_take_pre_rope_k(pin));
        Ok((prep, pre_rope_k))
    }

    /// Fuses `transpose + reshape + sigmoid(gate) * attn` into ONE Metal launch, reading
    /// interleaved output gates directly from `fused` (`[1, 1, 9856]`).
    pub fn qsa_decode_gate(
        &self,
        attn: &Tensor,
        fused: &Tensor,
        num_heads: i32,
        head_dim: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_qsa_decode_gate(
            &attn.inner,
            &fused.inner,
            num_heads,
            head_dim,
        )?))
    }
}
