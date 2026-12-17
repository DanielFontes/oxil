//! QSA sparse indexer, sorted `MoE`, batched evaluation, and `HYPIC-Qwen4` affine GDN ops.

use cxx::UniquePtr;

use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi::raw;
use crate::ffi_extra::raw_extra;
use crate::tensor::{Tensor, unpack_pair};

/// Extracted decay-sparse affine GDN chunk parameters (`HYPIC` + `Spool`).
pub struct GdnAffineChunk {
    /// Active long-memory value head indices (`gamma_h >= threshold`).
    pub active_v_heads: Vec<i32>,
    /// Transition matrices `[1, n_active, Dk, Dk]` (BF16 or FP32) for active heads only.
    pub m_active: Tensor,
    /// Zero-initial-state contributions `[1, Hv, Dv, Dk]` (BF16 or FP32) for all heads.
    pub u_all: Tensor,
}

/// Accumulates lazy MLX tensors to evaluate them in a single Metal GPU command buffer.
pub struct EvalBatch {
    inner: UniquePtr<raw::MlxEvalList>,
}

impl EvalBatch {
    /// Appends a tensor to this batch without triggering GPU synchronization.
    pub fn push(&mut self, tensor: &Tensor) {
        if let Some(pin) = self.inner.as_mut() {
            raw::eval_list_push(pin, &tensor.inner);
        }
    }

    /// Evaluates every queued tensor in one batched `mx::eval` submission and clears the list.
    pub fn eval(&mut self) -> Result<(), BackendError> {
        if let Some(pin) = self.inner.as_mut() {
            raw::eval_list_run(pin)?;
        }
        Ok(())
    }
}

impl MlxBackend {
    /// Creates an empty [`EvalBatch`] for single-submission GPU evaluation.
    #[must_use]
    pub fn eval_batch(&self) -> EvalBatch {
        EvalBatch {
            inner: raw::eval_list_new(),
        }
    }

    /// Casts a tensor to `bfloat16` for compact unified-memory cache storage.
    pub fn cast_bf16(&self, tensor: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_cast_bf16(&tensor.inner)?))
    }

    /// Pools complete `compress_ratio`-token QSA index key blocks, applies `k_layernorm`,
    /// and applies partial `RoPE` at global block start offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_pool_keys(
        &self,
        raw_keys: &Tensor,
        k_layernorm: &Tensor,
        start_block: i32,
        compress_ratio: i32,
        rope_dims: i32,
        rope_theta: f32,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_qsa_pool_keys(
            &raw_keys.inner,
            &k_layernorm.inner,
            start_block,
            compress_ratio,
            rope_dims,
            rope_theta,
            eps,
        )?))
    }

    /// Pools an already-aligned `[B, n_blocks * compress_ratio, D]` tensor at `block_offset`,
    /// avoiding any full-history `raw_index_keys` buffer (`O(1)` ring-buffer pooling).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_pool_aligned_blocks(
        &self,
        aligned_raw_keys: &Tensor,
        k_layernorm: &Tensor,
        block_offset: i32,
        compress_ratio: i32,
        rope_dims: i32,
        rope_theta: f32,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_qsa_pool_aligned_blocks(
            &aligned_raw_keys.inner,
            &k_layernorm.inner,
            block_offset,
            compress_ratio,
            rope_dims,
            rope_theta,
            eps,
        )?))
    }

    /// Scores compressed QSA blocks in FP32 and builds the causal/sparse boolean attention mask.
    pub fn qsa_build_mask(
        &self,
        query: &Tensor,
        pooled_keys: &Tensor,
        past_len: i32,
        key_len: i32,
        compress_ratio: i32,
        block_topk: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_qsa_build_mask(
            &query.inner,
            &pooled_keys.inner,
            past_len,
            key_len,
            compress_ratio,
            block_topk,
        )?))
    }

    /// Sorts tokens by routed expert ID to unlock `gather_qmm(..., sorted_indices = true)`,
    /// returning `(sorted_x, sorted_idx, inv_order)` with a single GPU sort + O(N) inverse kernel.
    pub fn moe_sort_tokens_with_inv(
        &self,
        x: &Tensor,
        indices: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor), BackendError> {
        let mut raw_out = raw_extra::op_moe_sort_tokens_with_inv(&x.inner, &indices.inner)?;
        let sorted_x = Tensor::from_raw(raw_extra::moe_sort_take_x(
            raw_out
                .as_mut()
                .ok_or_else(|| BackendError::InvalidShape("null MoeSortOut".into()))?,
        ));
        let sorted_idx = Tensor::from_raw(raw_extra::moe_sort_take_idx(
            raw_out
                .as_mut()
                .ok_or_else(|| BackendError::InvalidShape("null MoeSortOut".into()))?,
        ));
        let inv_order = Tensor::from_raw(raw_extra::moe_sort_take_inv(
            raw_out
                .as_mut()
                .ok_or_else(|| BackendError::InvalidShape("null MoeSortOut".into()))?,
        ));
        Ok((sorted_x, sorted_idx, inv_order))
    }

    /// 1-launch small-batch (`B = 1, L <= 8, L * top_k <= 64`) fused `MoE` router softmax,
    /// normalized top-K selection (bit-exact with `L = 1` decode tie-breaking), stable expert
    /// rank-sort, inverse permutation, and vectorized `x` gather.
    pub fn moe_route_and_sort_small(
        &self,
        x: &Tensor,
        router_logits: &Tensor,
        top_k: i32,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), BackendError> {
        let mut raw_out =
            raw_extra::op_moe_route_and_sort_small(&x.inner, &router_logits.inner, top_k)?;
        let sorted_x = Tensor::from_raw(raw_extra::moe_sort_take_x(
            raw_out
                .as_mut()
                .ok_or_else(|| BackendError::InvalidShape("null MoeSortOut".into()))?,
        ));
        let sorted_idx = Tensor::from_raw(raw_extra::moe_sort_take_idx(
            raw_out
                .as_mut()
                .ok_or_else(|| BackendError::InvalidShape("null MoeSortOut".into()))?,
        ));
        let inv_order = Tensor::from_raw(raw_extra::moe_sort_take_inv(
            raw_out
                .as_mut()
                .ok_or_else(|| BackendError::InvalidShape("null MoeSortOut".into()))?,
        ));
        let scores = Tensor::from_raw(raw_extra::moe_sort_take_scores(
            raw_out
                .as_mut()
                .ok_or_else(|| BackendError::InvalidShape("null MoeSortOut".into()))?,
        ));
        Ok((sorted_x, sorted_idx, inv_order, scores))
    }

    /// Fused prefill `MoE` unsort + top-k weighted sum + sigmoid-gated shared expert addition.
    pub fn moe_unsort_combine_prefill(
        &self,
        sorted_y: &Tensor,
        inv_order: &Tensor,
        scores: &Tensor,
        shared_out: &Tensor,
        shared_gate_logit: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_moe_unsort_combine_prefill(
            &sorted_y.inner,
            &inv_order.inner,
            &scores.inner,
            &shared_out.inner,
            &shared_gate_logit.inner,
        )?))
    }

    /// Fused Hyper-Connection residual inject + zero-centered per-stream `RMSNorm` for prefill.
    pub fn hc_inject_and_norm(
        &self,
        hyper_in: &Tensor,
        branch: &Tensor,
        inj: &Tensor,
        hc_norm: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        unpack_pair(raw_extra::op_hc_inject_and_norm(
            &hyper_in.inner,
            &branch.inner,
            &inj.inner,
            &hc_norm.inner,
            eps,
        )?)
    }

    /// Sorts tokens by routed expert ID to unlock `gather_qmm(..., sorted_indices = true)`.
    pub fn moe_sort_tokens(
        &self,
        x: &Tensor,
        indices: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        unpack_pair(raw::op_moe_sort_tokens(&x.inner, &indices.inner)?)
    }

    /// Restores sorted `MoE` outputs back to `[batch, seq_len, top_k, hidden]` order.
    pub fn moe_unsort_output(
        &self,
        sorted_y: &Tensor,
        original_indices: &Tensor,
        batch: i32,
        seq_len: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_moe_unsort_output(
            &sorted_y.inner,
            &original_indices.inner,
            batch,
            seq_len,
        )?))
    }

    /// Builds a lazy `[Hv]` FP32 cumulative-decay tensor `gamma_h = prod_t g_{t, h}` with no sync.
    pub fn gdn_gamma_tensor(&self, g: &Tensor) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_gdn_gamma_tensor(&g.inner)?))
    }

    /// Computes and evaluates cumulative decay `gamma_h = prod_t g_{t, h}` for every GDN head.
    pub fn gdn_chunk_gamma(&self, g: &Tensor) -> Result<Vec<f32>, BackendError> {
        Ok(raw::op_gdn_chunk_gamma(&g.inner)?)
    }

    /// Active-head-only fused Metal GDN zero-V transition: computes `M_init @ M_sub` in FP32
    /// registers for `active_v_heads` only (from identity when `m_prev` is `None`, or directly
    /// pruning/composing `m_prev` via `prev_pos` in one GPU launch with zero `q_zero`/`v_zero`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_zero_v_transition(
        &self,
        k: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        active_v_heads: &[i32],
        m_prev: Option<&Tensor>,
        prev_pos: &[i32],
    ) -> Result<Tensor, BackendError> {
        let (prev_ref, has_prev) = match m_prev {
            Some(p) => (&p.inner, true),
            None => (&k.inner, false),
        };
        Ok(Tensor::from_raw(raw_extra::op_gdn_zero_v_transition(
            &k.inner,
            &g.inner,
            &beta.inner,
            active_v_heads,
            prev_ref,
            has_prev,
            prev_pos,
        )?))
    }

    /// Extracts decay-sparse affine `(M_active, U_all)` for pre-selected `active_v_heads`.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_extract_affine_for_heads(
        &self,
        k: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        s_start: &Tensor,
        s_end: &Tensor,
        active_v_heads: Vec<i32>,
        store_bf16: bool,
    ) -> Result<GdnAffineChunk, BackendError> {
        let (m_active, u_all) = unpack_pair(raw::op_gdn_extract_affine_active(
            &k.inner,
            &g.inner,
            &beta.inner,
            &s_start.inner,
            &s_end.inner,
            &active_v_heads,
            store_bf16,
        )?)?;
        Ok(GdnAffineChunk {
            active_v_heads,
            m_active,
            u_all,
        })
    }

    /// Extracts `full` affine `(M_full, U_full)` from an already-computed `body` transition via
    /// the exact identity `M_full = M_seam @ M_body_sub` (running recurrence only on `[0..seam]`).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_extract_full_from_body(
        &self,
        k_seam: &Tensor,
        g_seam: &Tensor,
        beta_seam: &Tensor,
        body: &GdnAffineChunk,
        s_start: &Tensor,
        s_end: &Tensor,
        active_full_heads: Vec<i32>,
        store_bf16: bool,
    ) -> Result<GdnAffineChunk, BackendError> {
        let (m_active, u_all) = unpack_pair(raw::op_gdn_extract_full_from_body(
            &k_seam.inner,
            &g_seam.inner,
            &beta_seam.inner,
            &body.m_active.inner,
            &s_start.inner,
            &s_end.inner,
            &body.active_v_heads,
            &active_full_heads,
            store_bf16,
        )?)?;
        Ok(GdnAffineChunk {
            active_v_heads: active_full_heads,
            m_active,
            u_all,
        })
    }

    /// Extracts decay-sparse affine `(M_active, U_all)` synchronously over a chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_extract_affine(
        &self,
        k: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        s_start: &Tensor,
        s_end: &Tensor,
        decay_threshold: f32,
    ) -> Result<GdnAffineChunk, BackendError> {
        let gammas = self.gdn_chunk_gamma(g)?;
        let active_v_heads = filter_active_heads(&gammas, decay_threshold);
        self.gdn_extract_affine_for_heads(k, g, beta, s_start, s_end, active_v_heads, false)
    }

    /// Composes `S_out = S_in @ M_active + U_all` in FP32 across all value heads in `O(1)`.
    pub fn gdn_compose_affine(
        &self,
        s_in: &Tensor,
        chunk: &GdnAffineChunk,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_gdn_compose_affine_active(
            &s_in.inner,
            &chunk.m_active.inner,
            &chunk.u_all.inner,
            &chunk.active_v_heads,
        )?))
    }

    /// Builds a lazy `[1]` FP32 relative L2 drift tensor (for batched evaluation without stalls).
    pub fn rel_l2_diff_tensor(
        &self,
        approx: &Tensor,
        reference: &Tensor,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw::op_rel_l2_diff_tensor(
            &approx.inner,
            &reference.inner,
        )?))
    }

    /// Computes relative L2 drift `||approx - reference||_2 / (||reference||_2 + 1e-8)`.
    pub fn rel_l2_diff(&self, approx: &Tensor, reference: &Tensor) -> Result<f32, BackendError> {
        Ok(raw::op_rel_l2_diff(&approx.inner, &reference.inner)?)
    }

    /// Computes exact FP32 KL divergence `KL(P_ref || P_approx)` on the final token logits.
    pub fn kl_divergence_last_token(
        &self,
        approx_logits: &Tensor,
        ref_logits: &Tensor,
    ) -> Result<f64, BackendError> {
        Ok(raw::op_kl_divergence_last_token(
            &approx_logits.inner,
            &ref_logits.inner,
        )?)
    }
}

/// Filters value head indices whose cumulative decay `gamma_h >= threshold`.
#[must_use]
pub fn filter_active_heads(gammas: &[f32], threshold: f32) -> Vec<i32> {
    gammas
        .iter()
        .enumerate()
        .filter_map(|(idx, &gamma)| {
            if gamma >= threshold {
                i32::try_from(idx).ok()
            } else {
                None
            }
        })
        .collect()
}
