//! Safe Rust wrappers for fused Metal `MoE` (4-launch) and Hyper-Connection (2/3-launch) decode.

use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi::raw;
use crate::tensor::Tensor;

/// Borrowed quantized weight views for 4-launch fused Metal `MoE` decode (`B = 1`, `L >= 1`).
pub struct MoeDecodeWeights<'a> {
    /// Dense `BF16` or affine `{2,3,4,5,6,8}`-bit router matrix `[num_experts, K_or_packed]`.
    pub router_w: &'a Tensor,
    /// Optional router affine `(scales, biases, bits, group_size)` when router is quantized.
    pub router_quant: Option<(&'a Tensor, &'a Tensor, i32, i32)>,
    /// Fused routed `[gate ; up]` affine packed weight.
    pub routed_gate_up_w: &'a Tensor,
    /// Fused routed `[gate ; up]` scales.
    pub routed_gate_up_s: &'a Tensor,
    /// Fused routed `[gate ; up]` biases.
    pub routed_gate_up_b: &'a Tensor,
    /// Routed `down` affine packed weight.
    pub routed_down_w: &'a Tensor,
    /// Routed `down` scales.
    pub routed_down_s: &'a Tensor,
    /// Routed `down` biases.
    pub routed_down_b: &'a Tensor,
    /// Fused shared `[gate ; up]` affine packed weight.
    pub shared_gate_up_w: &'a Tensor,
    /// Fused shared `[gate ; up]` scales.
    pub shared_gate_up_s: &'a Tensor,
    /// Fused shared `[gate ; up]` biases.
    pub shared_gate_up_b: &'a Tensor,
    /// Shared `down` affine packed weight.
    pub shared_down_w: &'a Tensor,
    /// Shared `down` scales.
    pub shared_down_s: &'a Tensor,
    /// Shared `down` biases.
    pub shared_down_b: &'a Tensor,
    /// Shared expert gate affine packed weight.
    pub shared_gate_w: &'a Tensor,
    /// Shared expert gate scales.
    pub shared_gate_s: &'a Tensor,
    /// Shared expert gate biases.
    pub shared_gate_b: &'a Tensor,
    /// Number of routed experts selected per token (`8`).
    pub top_k: i32,
    /// Bit-width of routed `[gate ; up]` projections (`2`, `3`, `4`, `5`, `6`, or `8`).
    pub bits_routed: i32,
    /// Quantization group size of routed `[gate ; up]` projections (`32`, `64`, or `128`).
    pub gs_routed: i32,
    /// Bit-width of routed `down` projections (`2`, `3`, `4`, `5`, `6`, or `8`).
    pub bits_routed_down: i32,
    /// Quantization group size of routed `down` projections (`32`, `64`, or `128`).
    pub gs_routed_down: i32,
    /// Bit-width of shared `[gate ; up]` projections (`2`, `3`, `4`, `5`, `6`, or `8`).
    pub bits_shared: i32,
    /// Quantization group size of shared `[gate ; up]` projections (`32`, `64`, or `128`).
    pub gs_shared: i32,
    /// Bit-width of shared `down` projections (`2`, `3`, `4`, `5`, `6`, or `8`).
    pub bits_shared_down: i32,
    /// Quantization group size of shared `down` projections (`32`, `64`, or `128`).
    pub gs_shared_down: i32,
    /// Bit-width of shared expert gate (`2`, `3`, `4`, `5`, `6`, or `8`).
    pub bits_gate: i32,
    /// Quantization group size of shared expert gate (`32`, `64`, or `128`).
    pub gs_gate: i32,
}

/// Optional deferred residual write folded into the next Hyper-Connection norm+down launch.
pub struct HcPendingWrite<'a> {
    /// Previous sub-block output `[1, L, hidden_size]`.
    pub branch: &'a Tensor,
    /// Previous per-stream injection weights `[1, L, 4]`.
    pub injection_weights: &'a Tensor,
    /// Whether the updated `hyper` tensor `[1, L, 4 * hidden_size]` is needed by later blocks.
    pub emit_updated_hyper: bool,
}

/// Borrowed quantized weight views for fused Metal Hyper-Connection decode (`B = 1, L >= 1`).
pub struct HcDecodeWeights<'a> {
    /// Zero-centered RMS norm weight `[4 * hidden_size]`.
    pub hc_norm: &'a Tensor,
    /// Fused `[down ; inject]` (or standalone `down`) affine packed weight.
    pub down_w: &'a Tensor,
    /// Scales for `down_w`.
    pub down_s: &'a Tensor,
    /// Biases for `down_w`.
    pub down_b: &'a Tensor,
    /// `input_mix_weight_up` affine packed weight `[4 * hidden_size, lowrank * bits / 32]`.
    pub up_w: &'a Tensor,
    /// Scales for `up_w`.
    pub up_s: &'a Tensor,
    /// Biases for `up_w`.
    pub up_b: &'a Tensor,
    /// Per-stream hidden dimension (`2048`).
    pub hidden_size: i32,
    /// Low-rank bottleneck dimension (`256`).
    pub lowrank_dim: i32,
    /// Whether `down_w` includes the 4 appended `block_inject_weight` rows.
    pub has_inject: bool,
    /// RMS norm epsilon.
    pub eps: f32,
    /// Bit-width of `down_w` (`2`, `3`, `4`, `5`, `6`, or `8`).
    pub bits_down: i32,
    /// Quantization group size of `down_w` (`32`, `64`, or `128`).
    pub gs_down: i32,
    /// Bit-width of `up_w` (`2`, `3`, `4`, `5`, `6`, or `8`).
    pub bits_up: i32,
    /// Quantization group size of `up_w` (`32`, `64`, or `128`).
    pub gs_up: i32,
}

/// Outputs produced by [`MlxBackend::hc_decode_fused`].
pub struct HcDecodeOutput {
    /// Mixed single-stream input `[1, L, hidden_size]`.
    pub mixed_input: Tensor,
    /// Per-stream injection gates `[1, L, 4]` (valid when `has_inject = true`).
    pub injection_weights: Tensor,
    /// Updated `hyper` streams `[1, L, 4 * hidden_size]` (or `hyper_in` when no write emitted).
    pub updated_hyper: Tensor,
}

/// Affine quantized `(weight, scales, biases)` triple produced by [`MlxBackend::quantize_affine`].
pub struct QuantizedAffine {
    /// Packed `uint32` quantized weights.
    pub weight: Tensor,
    /// Per-group affine scales.
    pub scales: Tensor,
    /// Per-group affine biases.
    pub biases: Tensor,
}

impl MlxBackend {
    /// Runs the 4-launch fused Metal `MoE` decode (`router_gemv` -> `topk` -> `gate_up_swiglu` ->
    /// `down_combine`) supporting dense or affine `{2,3,4,5,6,8}`-bit routers and experts,
    /// including independent `gate_up` vs `down` bit-widths / group sizes.
    pub fn moe_decode_fused(
        &self,
        x: &Tensor,
        w: &MoeDecodeWeights<'_>,
    ) -> Result<Tensor, BackendError> {
        let (router_s, router_b, bits_router, gs_router) = match w.router_quant {
            Some((s, b, bits, gs)) => (s, b, bits, gs),
            None => (w.router_w, w.router_w, 0, 64),
        };
        let qspec = [
            w.top_k,
            bits_router,
            gs_router,
            w.bits_routed,
            w.gs_routed,
            w.bits_routed_down,
            w.gs_routed_down,
            w.bits_shared,
            w.gs_shared,
            w.bits_shared_down,
            w.gs_shared_down,
            w.bits_gate,
            w.gs_gate,
        ];
        Ok(Tensor::from_raw(raw::op_moe_decode_fused(
            &x.inner,
            &w.router_w.inner,
            &router_s.inner,
            &router_b.inner,
            &w.routed_gate_up_w.inner,
            &w.routed_gate_up_s.inner,
            &w.routed_gate_up_b.inner,
            &w.routed_down_w.inner,
            &w.routed_down_s.inner,
            &w.routed_down_b.inner,
            &w.shared_gate_up_w.inner,
            &w.shared_gate_up_s.inner,
            &w.shared_gate_up_b.inner,
            &w.shared_down_w.inner,
            &w.shared_down_s.inner,
            &w.shared_down_b.inner,
            &w.shared_gate_w.inner,
            &w.shared_gate_s.inner,
            &w.shared_gate_b.inner,
            &qspec,
        )?))
    }

    /// Runs the 2-launch (or 3-launch `L = 3..=8`) fused Metal Hyper-Connection decode
    /// supporting affine `{2,3,4,5,6,8}`-bit projections and optional folded residual write.
    pub fn hc_decode_fused(
        &self,
        hyper_in: &Tensor,
        pending_write: Option<&HcPendingWrite<'_>>,
        w: &HcDecodeWeights<'_>,
    ) -> Result<HcDecodeOutput, BackendError> {
        let (prev_branch, prev_inj, has_write, emit_y) = match pending_write {
            Some(pw) => (pw.branch, pw.injection_weights, true, pw.emit_updated_hyper),
            None => (hyper_in, hyper_in, false, false),
        };
        let qspec = [w.bits_down, w.gs_down, w.bits_up, w.gs_up];
        let mut raw_out = raw::op_hc_decode_fused(
            &hyper_in.inner,
            &prev_branch.inner,
            &prev_inj.inner,
            has_write,
            emit_y,
            &w.hc_norm.inner,
            &w.down_w.inner,
            &w.down_s.inner,
            &w.down_b.inner,
            &w.up_w.inner,
            &w.up_s.inner,
            &w.up_b.inner,
            w.hidden_size,
            w.lowrank_dim,
            w.has_inject,
            w.eps,
            &qspec,
        )?;
        let mut pin = raw_out
            .as_mut()
            .ok_or_else(|| BackendError::InvalidShape("null HcDecodeOut".into()))?;
        Ok(HcDecodeOutput {
            mixed_input: Tensor::from_raw(raw::hc_decode_take_mixed(pin.as_mut())?),
            injection_weights: Tensor::from_raw(raw::hc_decode_take_inj(pin.as_mut())?),
            updated_hyper: Tensor::from_raw(raw::hc_decode_take_hyper(pin)?),
        })
    }

    /// Quantizes `w` using MLX affine group quantization (`bits` in `{2,3,4,5,6,8}`).
    pub fn quantize_affine(
        &self,
        w: &Tensor,
        group_size: i32,
        bits: i32,
    ) -> Result<QuantizedAffine, BackendError> {
        let mut raw_q = raw::op_quantize_affine(&w.inner, group_size, bits)?;
        let mut pin = raw_q
            .as_mut()
            .ok_or_else(|| BackendError::InvalidShape("null QuantizedTriple".into()))?;
        Ok(QuantizedAffine {
            weight: Tensor::from_raw(raw::qtriple_take_weight(pin.as_mut())?),
            scales: Tensor::from_raw(raw::qtriple_take_scales(pin.as_mut())?),
            biases: Tensor::from_raw(raw::qtriple_take_biases(pin)?),
        })
    }

    /// Selects strictly ascending top-`block_topk` QSA block indices `[L_q, block_topk]` directly
    /// from the raw preallocated `pooled_keys_buf` without materializing a dense bool mask.
    pub fn qsa_select_topk_blocks(
        &self,
        q_rot: &Tensor,
        pooled_keys_buf: &Tensor,
        valid_blocks: i32,
        past_len: i32,
        compress_ratio: i32,
        block_topk: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_qsa_select_topk_blocks(
            &q_rot.inner,
            &pooled_keys_buf.inner,
            valid_blocks,
            past_len,
            compress_ratio,
            block_topk,
        )?))
    }

    /// Runs GQA-shared direct-indexed sparse QSA attention reading directly from the raw
    /// preallocated `[1, H_kv, K_cap, D]` KV buffers (`SPLITS = 32` for decode, `1` for prefill).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_sparse_attention(
        &self,
        queries: &Tensor,
        keys_buf: &Tensor,
        values_buf: &Tensor,
        top_blocks: &Tensor,
        past_len: i32,
        compress_ratio: i32,
        scale: f32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_qsa_sparse_attention(
            &queries.inner,
            &keys_buf.inner,
            &values_buf.inner,
            &top_blocks.inner,
            past_len,
            compress_ratio,
            scale,
        )?))
    }

    /// Evaluates argmax token IDs along the last axis (`[1, L, vocab]` -> `Vec<i32>` of length `L`)
    /// in a single GPU synchronization (used by batched speculative verification).
    pub fn argmax_tokens(&self, logits: &Tensor) -> Result<Vec<i32>, BackendError> {
        Ok(crate::ffi_extra::raw_extra::op_argmax_tokens(
            &logits.inner,
        )?)
    }

    /// Dedicated shared-weight 6-bit affine QMV for `[1, L, K]` (`2 <= L <= 8`, `K % 512 == 0`,
    /// `N % 8 == 0`, `group_size = 64`), avoiding MLX's tiled QMM bandwidth drop on `lm_head`.
    pub fn qmv_q6_l2(
        &self,
        x: &Tensor,
        w: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(crate::ffi_extra::raw_extra::op_qmv_q6_l2(
            &x.inner,
            &w.inner,
            &scales.inner,
            &biases.inner,
        )?))
    }

    /// Exact FP32-accumulating Weight-Outer affine QMV for small batches (`1 <= L <= 8`,
    /// `K % 256 == 0`, `bits in {2,3,4,5,6,8}`, `group_size in {32,64,128}`), preserving exact
    /// parity with `M = 1` `qmv_fast` while reading weights once across all `L` tokens.
    pub fn qmv_small_batch(
        &self,
        x: &Tensor,
        w: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        group_size: i32,
        bits: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(
            crate::ffi_extra::raw_extra::op_qmv_small_batch(
                &x.inner,
                &w.inner,
                &scales.inner,
                &biases.inner,
                group_size,
                bits,
            )?,
        ))
    }

    /// 1-launch Metal `DFlash2` K-tap grouped causal dynamic convolution (exact FP32 accumulation).
    pub fn dflash_grouped_conv(
        &self,
        x: &Tensor,
        delta_f32: &Tensor,
        base_f32: &Tensor,
        taps: i32,
        num_groups: i32,
        group_size: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(
            crate::ffi_extra::raw_extra::op_dflash_grouped_conv(
                &x.inner,
                &delta_f32.inner,
                &base_f32.inner,
                taps,
                num_groups,
                group_size,
            )?,
        ))
    }

    /// 1-launch packed `DFlash2` grouped causal conv reading native `proj[1, L, 2*TAPS*G]` directly
    /// with optional fused residual add (`side in {0, 1}`).
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_grouped_conv_packed(
        &self,
        x: &Tensor,
        proj: &Tensor,
        base_f32: &Tensor,
        residual: Option<&Tensor>,
        side: i32,
        taps: i32,
        num_groups: i32,
        group_size: i32,
    ) -> Result<Tensor, BackendError> {
        let res_ref = residual.unwrap_or(x);
        Ok(Tensor::from_raw(
            crate::ffi_extra::raw_extra::op_dflash_grouped_conv_packed(
                &x.inner,
                &proj.inner,
                &base_f32.inner,
                &res_ref.inner,
                residual.is_some(),
                side,
                taps,
                num_groups,
                group_size,
            )?,
        ))
    }

    /// 3-launch zero-flush GPU `DFlash2` exact Top-16 + bilinear `CandidateSelector` scorer.
    /// When `vocab_prefix > 0`, remaps compressed logit row indices `>= vocab_prefix` to
    /// `vocab_tail_start + (idx - vocab_prefix)` directly on GPU before codebook pair scoring.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_select_gpu(
        &self,
        logits: &Tensor,
        h_proj: &Tensor,
        pred_cb: &Tensor,
        succ_cb: &Tensor,
        anchor_id: i32,
        out_mult: f32,
        softcap: f32,
        vocab_prefix: i32,
        vocab_tail_start: i32,
    ) -> Result<(Tensor, Tensor, Tensor), BackendError> {
        let mut raw = crate::ffi_extra::raw_extra::op_dflash_select_gpu(
            &logits.inner,
            &h_proj.inner,
            &pred_cb.inner,
            &succ_cb.inner,
            anchor_id,
            out_mult,
            softcap,
            vocab_prefix,
            vocab_tail_start,
        )?;
        let mut pin = raw
            .as_mut()
            .ok_or_else(|| BackendError::InvalidShape("null DFlashSelectOut".into()))?;
        let ids = Tensor::from_raw(crate::ffi_extra::raw_extra::dflash_sel_take_ids(
            pin.as_mut(),
        ));
        let unary = Tensor::from_raw(crate::ffi_extra::raw_extra::dflash_sel_take_unary(
            pin.as_mut(),
        ));
        let pair = Tensor::from_raw(crate::ffi_extra::raw_extra::dflash_sel_take_pair(pin));
        Ok((ids, unary, pair))
    }

    /// Zero-copy narrow-vocabulary affine QMV for `DFlash2` draft `lm_head`, projecting only
    /// `[0..prefix_rows) U [tail_start..tail_start+tail_rows)` with zero weight copy.
    #[allow(clippy::too_many_arguments)]
    pub fn qmv_small_batch_narrow_vocab(
        &self,
        x: &Tensor,
        w: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        group_size: i32,
        bits: i32,
        prefix_rows: i32,
        tail_start: i32,
        tail_rows: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(
            crate::ffi_extra::raw_extra::op_qmv_small_batch_narrow_vocab(
                &x.inner,
                &w.inner,
                &scales.inner,
                &biases.inner,
                group_size,
                bits,
                prefix_rows,
                tail_start,
                tail_rows,
            )?,
        ))
    }

    /// 4-launch hybrid grouped-slab MoE kernel (`L = 2..=8`, `L * top_k <= 64`) combining
    /// zero-SRAM QMV for 1- and 2-token experts with `BM = 8` `simdgroup_half8x8`/`bfloat8x8`
    /// MMA for `3..=8`-token and folded shared experts, fusing `gate_up + SwiGLU` in registers.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_l8(
        &self,
        x: &Tensor,
        router_logits: &Tensor,
        shared_gate_logit: &Tensor,
        rgu_w: &Tensor,
        rgu_s: &Tensor,
        rgu_b: &Tensor,
        rdn_w: &Tensor,
        rdn_s: &Tensor,
        rdn_b: &Tensor,
        sgu_w: &Tensor,
        sgu_s: &Tensor,
        sgu_b: &Tensor,
        sdn_w: &Tensor,
        sdn_s: &Tensor,
        sdn_b: &Tensor,
        top_k: i32,
        qspec: &[i32; 8],
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(
            crate::ffi_extra::raw_extra::op_moe_grouped_l8(
                &x.inner,
                &router_logits.inner,
                &shared_gate_logit.inner,
                &rgu_w.inner,
                &rgu_s.inner,
                &rgu_b.inner,
                &rdn_w.inner,
                &rdn_s.inner,
                &rdn_b.inner,
                &sgu_w.inner,
                &sgu_s.inner,
                &sgu_b.inner,
                &sdn_w.inner,
                &sdn_s.inner,
                &sdn_b.inner,
                top_k,
                qspec,
            )?,
        ))
    }

    /// Zero-copy circular-ring GQA=8 attention for `DFlash2` (`D = 128`, `B <= 16`), attending
    /// directly over preallocated `ring_k/v[0..ctx_len]` plus causal `blk_k/v[0..B]`.
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_ring_attn(
        &self,
        q: &Tensor,
        ring_k: &Tensor,
        ring_v: &Tensor,
        blk_k: &Tensor,
        blk_v: &Tensor,
        ctx_len: i32,
        scale: f32,
        is_causal: bool,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(
            crate::ffi_extra::raw_extra::op_dflash_ring_attn(
                &q.inner,
                &ring_k.inner,
                &ring_v.inner,
                &blk_k.inner,
                &blk_v.inner,
                ctx_len,
                scale,
                is_causal,
            )?,
        ))
    }

    /// 1-launch fused `DFlash2` QKV split + RMSNorm + NeoX RoPE + transpose (`D = 128`).
    #[allow(clippy::too_many_arguments)]
    pub fn dflash_qkv_prep(
        &self,
        qkv: &Tensor,
        q_norm: &Tensor,
        k_norm: &Tensor,
        num_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        offset: i32,
        rope_theta: f32,
        eps: f32,
    ) -> Result<(Tensor, Tensor, Tensor), BackendError> {
        let mut raw = crate::ffi_extra::raw_extra::op_dflash_qkv_prep(
            &qkv.inner,
            &q_norm.inner,
            &k_norm.inner,
            num_heads,
            num_kv_heads,
            head_dim,
            offset,
            rope_theta,
            eps,
        )?;
        let mut pin = raw
            .as_mut()
            .ok_or_else(|| BackendError::InvalidShape("null DFlashSelectOut".into()))?;
        let q = Tensor::from_raw(crate::ffi_extra::raw_extra::dflash_sel_take_ids(
            pin.as_mut(),
        ));
        let k = Tensor::from_raw(crate::ffi_extra::raw_extra::dflash_sel_take_unary(
            pin.as_mut(),
        ));
        let v = Tensor::from_raw(crate::ffi_extra::raw_extra::dflash_sel_take_pair(pin));
        Ok((q, k, v))
    }
}
