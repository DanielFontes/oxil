//! Safe Rust wrappers for `Block-H64` `TurboQuant` 4-bit KV (`4.25 bits/dim`, `arXiv:2504.19874`).

use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi_extra::raw_extra;
use crate::tensor::{Tensor, unpack_pair};

/// Packed `Block-H64` `TurboQuant` 4-bit tensor (`uint8` nibble codes + `fp16` 64-dim RMS scales).
#[derive(Clone)]
pub struct Tq4Tensor {
    /// Packed 4-bit Gaussian Lloyd-Max codes `[..., D / 2]` (`uint8`).
    pub codes: Tensor,
    /// Per-64-dim-block RMS scales `[..., D / 64]` (`float16`).
    pub scales: Tensor,
}

impl Tq4Tensor {
    /// Total device memory bytes occupied by packed codes and block scales.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        self.codes.nbytes().as_bytes() + self.scales.nbytes().as_bytes()
    }
}

impl MlxBackend {
    /// Packs `x` (`[..., D]` with `D % 64 == 0`) into `Block-H64` `TurboQuant` 4-bit codes + scales.
    ///
    /// Pass `block_offset = 0` for full `[0..256]` or `K_rope [0..64]`, and `block_offset = 1`
    /// for `K_nope [64..256]` so split packing matches full-vector Rademacher signs bit-for-bit.
    pub fn tq4_pack(&self, x: &Tensor, block_offset: i32) -> Result<Tq4Tensor, BackendError> {
        let (codes, scales) = unpack_pair(raw_extra::op_tq4_pack(&x.inner, block_offset)?)?;
        Ok(Tq4Tensor { codes, scales })
    }

    /// Fused 1-launch SSD stitch: dequantizes group-32 INT8 `k_rope[0..64]`, applies `NeoX` `RoPE`
    /// at `offset`, packs into `Block-H64` TQ4, and assembles with static `k_nope_tq4[64..256]`.
    pub fn tq4_rerotate_assemble(
        &self,
        k_rope_i8: &Tensor,
        k_rope_scales: &Tensor,
        k_nope_tq4: &Tq4Tensor,
        offset: i32,
        rope_theta: f32,
    ) -> Result<Tq4Tensor, BackendError> {
        let (codes, scales) = unpack_pair(raw_extra::op_tq4_rerotate_assemble(
            &k_rope_i8.inner,
            &k_rope_scales.inner,
            &k_nope_tq4.codes.inner,
            &k_nope_tq4.scales.inner,
            offset,
            rope_theta,
        )?)?;
        Ok(Tq4Tensor { codes, scales })
    }

    /// Unpacks `Block-H64` `TurboQuant` 4-bit codes + scales back to `BF16` (`out_bf16 = true`)
    /// or `FP32` (`out_bf16 = false`).
    pub fn tq4_unpack(
        &self,
        tq: &Tq4Tensor,
        block_offset: i32,
        out_bf16: bool,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_tq4_unpack(
            &tq.codes.inner,
            &tq.scales.inner,
            block_offset,
            out_bf16,
        )?))
    }

    /// Runs fused Hadamard-domain GQA-shared `TurboQuant` 4-bit attention directly over raw
    /// preallocated TQ4 buffers (both dense causal when `top_blocks` is `None` and QSA sparse
    /// when `top_blocks` is `Some`).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_tq4_attention(
        &self,
        queries: &Tensor,
        k_buf: &Tq4Tensor,
        v_buf: &Tq4Tensor,
        top_blocks: Option<&Tensor>,
        past_len: i32,
        compress_ratio: i32,
        scale: f32,
    ) -> Result<Tensor, BackendError> {
        let (tb_ref, has_sparse) = match top_blocks {
            Some(tb) => (tb, true),
            None => (queries, false),
        };
        Ok(Tensor::from_raw(raw_extra::op_qsa_tq4_attention(
            &queries.inner,
            &k_buf.codes.inner,
            &k_buf.scales.inner,
            &v_buf.codes.inner,
            &v_buf.scales.inner,
            &tb_ref.inner,
            has_sparse,
            past_len,
            compress_ratio,
            scale,
        )?))
    }

    /// 2-branch speculative tree variant of [`Self::qsa_tq4_attention`] (`trunk = 0..trunk_len`,
    /// `alt = trunk_len..L` forked from `fork_idx`), masking out non-ancestor trunk positions in
    /// both short-context scalar (`< 256`) and MMA split-K (`>= 256` / sparse `1M`) paths.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_tq4_attention_tree(
        &self,
        queries: &Tensor,
        k_buf: &Tq4Tensor,
        v_buf: &Tq4Tensor,
        top_blocks: Option<&Tensor>,
        past_len: i32,
        compress_ratio: i32,
        scale: f32,
        trunk_len: i32,
        fork_idx: i32,
    ) -> Result<Tensor, BackendError> {
        let (tb_ref, has_sparse) = match top_blocks {
            Some(tb) => (tb, true),
            None => (queries, false),
        };
        Ok(Tensor::from_raw(raw_extra::op_qsa_tq4_attention_tree(
            &queries.inner,
            &k_buf.codes.inner,
            &k_buf.scales.inner,
            &v_buf.codes.inner,
            &v_buf.scales.inner,
            &tb_ref.inner,
            has_sparse,
            past_len,
            compress_ratio,
            scale,
            trunk_len,
            fork_idx,
        )?))
    }
}
