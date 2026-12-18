//! Qwen4 full-attention layer (fused 4-in-1 QKV+indexer QMV, preallocated KV, Metal `RMSNorm`).

use oxil_backend::{
    ComputeBackend, MlxBackend, QsaDecodePrepParams, Tensor, TensorShape, Tq4Tensor,
};

use crate::ModelError;
use crate::config::{QuantizationMap, Qwen4MoeTextConfig};
use crate::fitq::TrellisWarmupSig;
use crate::qwen4::cache::AttentionLayerCache;
use crate::qwen4::cache_tq4::{KvQuantMode, slice_tq4_prefix, to_i32};
use crate::qwen4::hypic_probe::concat_axis;
pub use crate::qwen4::qsa_indexer::QsaStepCapture;
use crate::qwen4::qsa_indexer::{QsaIndexer, QsaSelection};
use crate::weights::{LinearWeights, WeightStore};
use crate::weights_fuse::fuse_linears_along_rows;

/// Softmax full-attention layer with fused QKV+indexer projection, QSA indexer, and partial `RoPE`.
pub struct FullAttentionLayer {
    pub(super) num_heads: usize,
    pub(super) num_kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) rotary_dim: usize,
    pub(super) rope_theta: f32,
    eps: f32,
    pub(super) scale: f32,
    /// Fused `[q_proj ; k_proj ; v_proj ; indexer.index_qk_proj]` (`[9856, 2048]` Q8).
    pub(super) qkv_idx_proj: LinearWeights,
    pub(super) o_proj: LinearWeights,
    pub(super) q_norm: Tensor,
    pub(super) k_norm: Tensor,
    pub(super) indexer: QsaIndexer,
}

impl FullAttentionLayer {
    /// Loads `self_attn.*` weights and fuses `q/k/v/indexer` into one quantized projection.
    #[allow(clippy::cast_precision_loss)]
    pub fn load(
        backend: &MlxBackend,
        store: &mut WeightStore,
        prefix: &str,
        config: &Qwen4MoeTextConfig,
        quant: &QuantizationMap,
    ) -> Result<Self, ModelError> {
        let q_proj = store.take_linear(&format!("{prefix}.q_proj"), quant)?;
        let k_proj = store.take_linear(&format!("{prefix}.k_proj"), quant)?;
        let v_proj = store.take_linear(&format!("{prefix}.v_proj"), quant)?;
        let (indexer, index_qk_proj) =
            QsaIndexer::load_for_fusion(store, &format!("{prefix}.indexer"), config, quant)?;
        let qkv_idx_proj =
            fuse_linears_along_rows(backend, vec![q_proj, k_proj, v_proj, index_qk_proj])?;

        let o_proj = store.take_linear(&format!("{prefix}.o_proj"), quant)?;
        let q_norm = store.take_zero_centered_norm(&format!("{prefix}.q_norm.weight"))?;
        let k_norm = store.take_zero_centered_norm(&format!("{prefix}.k_norm.weight"))?;
        let mut ev = backend.eval_batch();
        o_proj.push_eval(&mut ev);
        ev.push(&q_norm);
        ev.push(&k_norm);
        ev.eval()?;

        Ok(Self {
            num_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            rotary_dim: config.rotary_dim(),
            rope_theta: config.rope_parameters.rope_theta,
            eps: config.rms_norm_eps,
            scale: (config.head_dim as f32).powf(-0.5),
            qkv_idx_proj,
            o_proj,
            q_norm,
            k_norm,
            indexer,
        })
    }

    /// Runs `QSA` softmax attention across `B` ragged streams packed into `input` (`[1, sum(T_b), H]`).
    ///
    /// Shares ONE `qkv_idx_proj`, ONE batched `qsa_decode_gate`, and ONE `o_proj` across all packed
    /// tokens while updating each stream's KV cache, RoPE offset, and QSA indexer independently.
    pub(super) fn forward_packed_batch(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        lengths: &[usize],
        caches: &mut [&mut AttentionLayerCache],
    ) -> Result<Tensor, ModelError> {
        if lengths.is_empty() || lengths.len() != caches.len() {
            return Err(ModelError::InvalidShape(format!(
                "QSA packed batch mismatch: lengths={}, caches={}",
                lengths.len(),
                caches.len()
            )));
        }
        if !self.can_use_fused(1) {
            let h = to_i32(input.shape().last().copied().unwrap_or(0))?;
            let mut outs = Vec::with_capacity(lengths.len());
            let mut off = 0usize;
            for (&len_b, cache) in lengths.iter().zip(caches.iter_mut()) {
                let inp_b =
                    backend.slice(input, &[0, to_i32(off)?, 0], &[1, to_i32(off + len_b)?, h])?;
                outs.push(self.forward(backend, &inp_b, cache)?);
                off += len_b;
            }
            return concat_axis(backend, &outs, 1);
        }
        let n_q = to_i32(self.num_heads)?;
        let n_kv = to_i32(self.num_kv_heads)?;
        let d = to_i32(self.head_dim)?;
        let idx_h = to_i32(self.indexer.n_heads())?;
        let idx_d = to_i32(self.indexer.head_dim())?;
        let q_idx_ln = self.indexer.q_layernorm();

        let fused = self.qkv_idx_proj.forward(backend, input)?;
        let fused_w = to_i32(fused.shape().last().copied().unwrap_or(0))?;
        let mut attn_outs = Vec::with_capacity(lengths.len());
        let mut off = 0usize;
        for (&len_b, cache) in lengths.iter().zip(caches.iter_mut()) {
            let s0 = to_i32(off)?;
            let s1 = to_i32(off + len_b)?;
            let l_b = to_i32(len_b)?;
            let fused_b = backend.slice(&fused, &[0, s0, 0], &[1, s1, fused_w])?;
            let offset = to_i32(cache.offset)?;
            let rope_offset = (offset + cache.mrope_position_delta).max(0);
            let params = QsaDecodePrepParams {
                num_heads: n_q,
                num_kv_heads: n_kv,
                head_dim: d,
                idx_heads: idx_h,
                idx_dim: idx_d,
                offset: rope_offset,
                rope_theta: self.rope_theta,
                eps: self.eps,
            };
            let prep =
                backend.qsa_decode_prep(&fused_b, &self.q_norm, &self.k_norm, q_idx_ln, params)?;
            let qsa_selection = self.indexer.update_and_select_prepped_decode(
                backend,
                &prep.q_idx_rot,
                &prep.raw_k_idx,
                cache,
            )?;
            let (attn_b, _) = self.compute_attention(
                backend,
                (&prep.queries, &prep.keys, &prep.values),
                cache,
                qsa_selection.as_ref(),
                (offset, 1, l_b, false),
            )?;
            attn_outs.push(attn_b);
            off += len_b;
        }
        let attn_all = concat_axis(backend, &attn_outs, 2)?;
        let gated = backend.qsa_decode_gate(&attn_all, &fused, n_q, d)?;
        self.o_proj.forward(backend, &gated)
    }

    /// Runs causal/QSA-sparse attention and appends new keys, values, and indexer state.
    pub fn forward(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        cache: &mut AttentionLayerCache,
    ) -> Result<Tensor, ModelError> {
        Ok(self.forward_impl(backend, input, cache, false, None)?.0)
    }

    /// Runs causal/QSA-sparse attention with explicit 3D `M-RoPE` `(cos, sin)` tables.
    pub fn forward_with_mrope(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        cache: &mut AttentionLayerCache,
        mrope: Option<&(Tensor, Tensor)>,
    ) -> Result<Tensor, ModelError> {
        Ok(self.forward_impl(backend, input, cache, false, mrope)?.0)
    }

    /// Runs attention and additionally returns pre-`RoPE` keys/values/indexer keys for `HYPIC`.
    pub fn forward_capturing(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        cache: &mut AttentionLayerCache,
    ) -> Result<(Tensor, QsaStepCapture), ModelError> {
        let (out, capture) = self.forward_impl(backend, input, cache, true, None)?;
        Ok((
            out,
            capture.ok_or_else(|| ModelError::InvalidShape("missing QSA capture".into()))?,
        ))
    }

    /// Runs fused 2-launch Metal prep/gate for batched speculative verification (`L = 1..=8`),
    /// returning `(attn_out, raw_index_keys)` for `O(1)` rollback if drafts are rejected.
    pub(super) fn forward_verify_fused(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        cache: &mut AttentionLayerCache,
    ) -> Result<(Tensor, Tensor), ModelError> {
        let shape = input.shape();
        let b = to_i32(shape.first().copied().unwrap_or(1))?;
        let l = to_i32(shape.get(1).copied().unwrap_or(1))?;
        if self.can_use_fused(b) && (1..=8).contains(&l) {
            let (out, raw_k_idx, _) = self.forward_decode_fused(backend, input, cache, l, false)?;
            return Ok((out, raw_k_idx));
        }
        let (out, cap) = self.forward_capturing(backend, input, cache)?;
        Ok((out, cap.raw_index_keys))
    }

    /// Returns `true` when this layer supports lossless 2-branch speculative tree verify.
    /// Gated strictly below the sparse-attention threshold so no tree node crosses into QSA
    /// block-selection or Quest page boundaries, guaranteeing bit-exact `L = 1` losslessness.
    #[must_use]
    pub(super) fn can_verify_tree(&self, cache: &AttentionLayerCache) -> bool {
        let sparse_start = (self.indexer.block_topk() + 1) * self.indexer.compress_ratio();
        self.can_use_fused(1)
            && self.num_heads == self.num_kv_heads * 8
            && cache.raw_index_len + 8 < sparse_start
    }

    /// Runs 2-branch speculative tree verification (`trunk = 0..trunk_len`, `alt = trunk_len..L`
    /// forked after `fork_idx`), deferring QSA key pooling until commit so branches never mix.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_verify_fused_tree(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        cache: &mut AttentionLayerCache,
        trunk_len: usize,
        fork_idx: usize,
    ) -> Result<(Tensor, Tensor), ModelError> {
        let shape = input.shape();
        let l_usize = shape.get(1).copied().unwrap_or(1);
        if trunk_len >= l_usize || !self.can_use_fused(1) {
            return self.forward_verify_fused(backend, input, cache);
        }
        let tl = to_i32(trunk_len)?;
        let fi = to_i32(fork_idx)?;
        let n_q = to_i32(self.num_heads)?;
        let d = to_i32(self.head_dim)?;
        let fused = self.qkv_idx_proj.forward(backend, input)?;
        let offset = to_i32(cache.offset)?;
        let rope_offset = (offset + cache.mrope_position_delta).max(0);
        let params = QsaDecodePrepParams {
            num_heads: n_q,
            num_kv_heads: to_i32(self.num_kv_heads)?,
            head_dim: d,
            idx_heads: to_i32(self.indexer.n_heads())?,
            idx_dim: to_i32(self.indexer.head_dim())?,
            offset: rope_offset,
            rope_theta: self.rope_theta,
            eps: self.eps,
        };
        let prep = backend.qsa_decode_prep_tree(
            &fused,
            &self.q_norm,
            &self.k_norm,
            self.indexer.q_layernorm(),
            params,
            tl,
            fi,
        )?;
        let qsa_selection =
            self.indexer
                .select_sparse_blocks_only(backend, &prep.q_idx_rot, cache)?;
        let attn = if cache.kv_mode == KvQuantMode::TurboQuant4 {
            let k_tq = backend.tq4_pack(&prep.keys, 0)?;
            let v_tq = backend.tq4_pack(&prep.values, 0)?;
            cache.append_kv_tq4(backend, &k_tq, &v_tq)?;
            let k_buf = req_ref(cache.k_tq4.as_ref(), "preallocated TQ4 keys")?;
            let v_buf = req_ref(cache.v_tq4.as_ref(), "preallocated TQ4 values")?;
            let top_blocks = match qsa_selection.as_ref() {
                Some(QsaSelection::TopBlocks(tb)) => Some(tb),
                _ => None,
            };
            backend.qsa_tq4_attention_tree(
                &prep.queries,
                k_buf,
                v_buf,
                top_blocks,
                offset,
                to_i32(self.indexer.compress_ratio())?,
                self.scale,
                tl,
                fi,
            )?
        } else {
            let (full_k, full_v) = cache.append_kv(backend, &prep.keys, &prep.values)?;
            let past = cache.offset - l_usize;
            let total_k = cache.offset;
            let mut mask_data = vec![0.0_f32; l_usize * total_k];
            for q_i in 0..l_usize {
                let row = &mut mask_data[q_i * total_k..(q_i + 1) * total_k];
                for k_rel in 0..l_usize {
                    let allowed = if q_i < trunk_len {
                        k_rel <= q_i
                    } else {
                        k_rel <= fork_idx || (k_rel >= trunk_len && k_rel <= q_i)
                    };
                    if !allowed {
                        row[past + k_rel] = f32::NEG_INFINITY;
                    }
                }
            }
            let mask_f32 = backend
                .tensor_from_f32(&mask_data, &TensorShape::new(vec![1, 1, l_usize, total_k]))?;
            let mask = backend.cast_like(&mask_f32, &prep.queries)?;
            backend.sdpa_masked(&prep.queries, &full_k, &full_v, self.scale, &mask)?
        };
        let gated = backend.qsa_decode_gate(&attn, &fused, n_q, d)?;
        let out = self.o_proj.forward(backend, &gated)?;
        Ok((out, prep.raw_k_idx))
    }

    /// Compacts accepted alt-branch KV slots `[past + trunk_len .. +alt_keep)` into
    /// `[past + fork_idx + 1 .. +alt_keep)` inside `cache` (`0.05 ms` total when alt wins).
    pub(super) fn compact_alt_kv_slots(
        &self,
        backend: &MlxBackend,
        cache: &mut AttentionLayerCache,
        past_len: usize,
        trunk_len: usize,
        fork_idx: usize,
        alt_keep: usize,
    ) -> Result<(), ModelError> {
        let n_kv = to_i32(self.num_kv_heads)?;
        let d = to_i32(self.head_dim)?;
        let src0 = to_i32(past_len + trunk_len)?;
        let src1 = to_i32(past_len + trunk_len + alt_keep)?;
        let dst0 = to_i32(past_len + fork_idx + 1)?;
        let dst1 = to_i32(past_len + fork_idx + 1 + alt_keep)?;

        if cache.kv_mode == KvQuantMode::TurboQuant4 {
            let (cd, sd) = (d / 2, d / 64);
            if let Some(mut k) = cache.k_tq4.take() {
                let k_codes_alt =
                    backend.slice(&k.codes, &[0, 0, src0, 0], &[1, n_kv, src1, cd])?;
                let k_scales_alt =
                    backend.slice(&k.scales, &[0, 0, src0, 0], &[1, n_kv, src1, sd])?;
                k.codes = backend.slice_update_inplace(
                    k.codes,
                    &k_codes_alt,
                    &[0, 0, dst0, 0],
                    &[1, n_kv, dst1, cd],
                )?;
                k.scales = backend.slice_update_inplace(
                    k.scales,
                    &k_scales_alt,
                    &[0, 0, dst0, 0],
                    &[1, n_kv, dst1, sd],
                )?;
                cache.k_tq4 = Some(k);
            }
            if let Some(mut v) = cache.v_tq4.take() {
                let v_codes_alt =
                    backend.slice(&v.codes, &[0, 0, src0, 0], &[1, n_kv, src1, cd])?;
                let v_scales_alt =
                    backend.slice(&v.scales, &[0, 0, src0, 0], &[1, n_kv, src1, sd])?;
                v.codes = backend.slice_update_inplace(
                    v.codes,
                    &v_codes_alt,
                    &[0, 0, dst0, 0],
                    &[1, n_kv, dst1, cd],
                )?;
                v.scales = backend.slice_update_inplace(
                    v.scales,
                    &v_scales_alt,
                    &[0, 0, dst0, 0],
                    &[1, n_kv, dst1, sd],
                )?;
                cache.v_tq4 = Some(v);
            }
        } else {
            if let Some(keys) = cache.keys.take() {
                let k_alt = backend.slice(&keys, &[0, 0, src0, 0], &[1, n_kv, src1, d])?;
                cache.keys = Some(backend.slice_update_inplace(
                    keys,
                    &k_alt,
                    &[0, 0, dst0, 0],
                    &[1, n_kv, dst1, d],
                )?);
            }
            if let Some(vals) = cache.values.take() {
                let v_alt = backend.slice(&vals, &[0, 0, src0, 0], &[1, n_kv, src1, d])?;
                cache.values = Some(backend.slice_update_inplace(
                    vals,
                    &v_alt,
                    &[0, 0, dst0, 0],
                    &[1, n_kv, dst1, d],
                )?);
            }
        }
        Ok(())
    }

    const fn can_use_fused(&self, b: i32) -> bool {
        b == 1 && self.head_dim == 256 && self.rotary_dim == 64 && self.indexer.head_dim() == 128
    }

    /// Applies this layer's partial `RoPE` to cached pre-`RoPE` keys at a new global `offset`.
    pub fn apply_key_rope(
        &self,
        backend: &MlxBackend,
        pre_rope_k: &Tensor,
        offset: usize,
    ) -> Result<Tensor, ModelError> {
        Ok(backend.rope(
            pre_rope_k,
            to_i32(self.rotary_dim)?,
            self.rope_theta,
            to_i32(offset)?,
        )?)
    }

    /// Incrementally pools stitched pre-`RoPE` QSA indexer keys through the O(1) ring buffer.
    pub fn pool_raw_index_keys(
        &self,
        backend: &MlxBackend,
        raw_new_keys: &Tensor,
        cache: &mut AttentionLayerCache,
    ) -> Result<(), ModelError> {
        self.indexer.pool_raw_keys(backend, raw_new_keys, cache)
    }

    pub(crate) const fn indexer(&self) -> &QsaIndexer {
        &self.indexer
    }

    fn forward_impl(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        cache: &mut AttentionLayerCache,
        capture: bool,
        mrope: Option<&(Tensor, Tensor)>,
    ) -> Result<(Tensor, Option<QsaStepCapture>), ModelError> {
        let shape = input.shape();
        let (b, l) = (
            to_i32(shape.first().copied().unwrap_or(1))?,
            to_i32(shape.get(1).copied().unwrap_or(1))?,
        );
        let (n_q, n_kv, d) = (
            to_i32(self.num_heads)?,
            to_i32(self.num_kv_heads)?,
            to_i32(self.head_dim)?,
        );

        // Fused decode/verify/prefill/capture fast path (`L >= 1`, 1D RoPE only).
        if mrope.is_none() && self.can_use_fused(b) && l >= 1 {
            let (out, _, cap) = self.forward_decode_fused(backend, input, cache, l, capture)?;
            return Ok((out, cap));
        }

        let q_w = n_q * d * 2;
        let kv_w = n_kv * d;
        let idx_w = to_i32(self.indexer.proj_dim())?;

        let fused = self.qkv_idx_proj.forward(backend, input)?;
        let q_proj_out = backend.slice(&fused, &[0, 0, 0], &[b, l, q_w])?;
        let k_proj_out = backend.slice(&fused, &[0, 0, q_w], &[b, l, q_w + kv_w])?;
        let v_proj_out = backend.slice(&fused, &[0, 0, q_w + kv_w], &[b, l, q_w + 2 * kv_w])?;
        let idx_proj_out = backend.slice(
            &fused,
            &[0, 0, q_w + 2 * kv_w],
            &[b, l, q_w + 2 * kv_w + idx_w],
        )?;
        let (raw_index_keys, qsa_selection) =
            self.indexer
                .update_and_select_from_projected(backend, &idx_proj_out, cache, mrope)?;
        let q_and_gate = backend.reshape(&q_proj_out, &[b, l, n_q, d * 2])?;
        let q_raw = backend.slice(&q_and_gate, &[0, 0, 0, 0], &[b, l, n_q, d])?;
        let gate_raw = backend.slice(&q_and_gate, &[0, 0, 0, d], &[b, l, n_q, d * 2])?;
        let gate = backend.reshape(&gate_raw, &[b, l, n_q * d])?;
        let k_raw = backend.reshape(&k_proj_out, &[b, l, n_kv, d])?;
        let v_raw = backend.reshape(&v_proj_out, &[b, l, n_kv, d])?;
        let q_normed = backend.zero_centered_rms_norm_metal(&q_raw, &self.q_norm, 0, self.eps)?;
        let k_normed = backend.zero_centered_rms_norm_metal(&k_raw, &self.k_norm, 0, self.eps)?;
        let queries_t = backend.transpose(&q_normed, &[0, 2, 1, 3])?;
        let keys_t = backend.transpose(&k_normed, &[0, 2, 1, 3])?;
        let values_t = backend.transpose(&v_raw, &[0, 2, 1, 3])?;

        let offset = to_i32(cache.offset)?;
        let (queries, keys) = if let Some((cos, sin)) = mrope {
            (
                backend.apply_cos_sin_rope(&queries_t, cos, sin)?,
                backend.apply_cos_sin_rope(&keys_t, cos, sin)?,
            )
        } else {
            let rot_dim = to_i32(self.rotary_dim)?;
            let rope_off = (offset + cache.mrope_position_delta).max(0);
            (
                backend.rope(&queries_t, rot_dim, self.rope_theta, rope_off)?,
                backend.rope(&keys_t, rot_dim, self.rope_theta, rope_off)?,
            )
        };

        let (attn, values_tq4) = self.compute_attention(
            backend,
            (&queries, &keys, &values_t),
            cache,
            qsa_selection.as_ref(),
            (offset, b, l, capture),
        )?;
        let step_capture = capture.then_some(QsaStepCapture {
            pre_rope_k: keys_t,
            values: values_t,
            raw_index_keys,
            values_tq4,
        });

        let merged =
            backend.reshape(&backend.transpose(&attn, &[0, 2, 1, 3])?, &[b, l, n_q * d])?;
        let gated = backend.mul(&merged, &backend.sigmoid(&gate)?)?;
        let out = self.o_proj.forward(backend, &gated)?;
        Ok((out, step_capture))
    }

    fn forward_decode_fused(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        cache: &mut AttentionLayerCache,
        l: i32,
        capture: bool,
    ) -> Result<(Tensor, Tensor, Option<QsaStepCapture>), ModelError> {
        let n_q = to_i32(self.num_heads)?;
        let d = to_i32(self.head_dim)?;
        let fused = self.qkv_idx_proj.forward(backend, input)?;
        let offset = to_i32(cache.offset)?;
        let rope_offset = (offset + cache.mrope_position_delta).max(0);
        let params = QsaDecodePrepParams {
            num_heads: n_q,
            num_kv_heads: to_i32(self.num_kv_heads)?,
            head_dim: d,
            idx_heads: to_i32(self.indexer.n_heads())?,
            idx_dim: to_i32(self.indexer.head_dim())?,
            offset: rope_offset,
            rope_theta: self.rope_theta,
            eps: self.eps,
        };
        let q_idx_ln = self.indexer.q_layernorm();
        let (prep, pre_rope_k) = if capture {
            let (p, pk) =
                backend.qsa_capture_prep(&fused, &self.q_norm, &self.k_norm, q_idx_ln, params)?;
            (p, Some(pk))
        } else {
            let p =
                backend.qsa_decode_prep(&fused, &self.q_norm, &self.k_norm, q_idx_ln, params)?;
            (p, None)
        };
        let qsa_selection = self.indexer.update_and_select_prepped_decode(
            backend,
            &prep.q_idx_rot,
            &prep.raw_k_idx,
            cache,
        )?;
        let (attn, values_tq4) = self.compute_attention(
            backend,
            (&prep.queries, &prep.keys, &prep.values),
            cache,
            qsa_selection.as_ref(),
            (offset, 1, l, capture),
        )?;
        let gated = backend.qsa_decode_gate(&attn, &fused, n_q, d)?;
        let out = self.o_proj.forward(backend, &gated)?;
        let step_cap = pre_rope_k.map(|pk| QsaStepCapture {
            pre_rope_k: pk,
            values: prep.values,
            raw_index_keys: prep.raw_k_idx.clone(),
            values_tq4,
        });
        Ok((out, prep.raw_k_idx, step_cap))
    }

    fn compute_attention(
        &self,
        backend: &MlxBackend,
        (queries, keys, values): (&Tensor, &Tensor, &Tensor),
        cache: &mut AttentionLayerCache,
        qsa_selection: Option<&QsaSelection>,
        (offset, b, l, capture): (i32, i32, i32, bool),
    ) -> Result<(Tensor, Option<Tq4Tensor>), ModelError> {
        if cache.kv_mode == KvQuantMode::TurboQuant4
            && b == 1
            && self.num_heads == self.num_kv_heads * 8
            && self.head_dim == 256
        {
            let k_tq = backend.tq4_pack(keys, 0)?;
            let v_tq = backend.tq4_pack(values, 0)?;
            cache.append_kv_tq4(backend, &k_tq, &v_tq)?;
            let cap_v = capture.then_some(v_tq);
            let k_buf = req_ref(cache.k_tq4.as_ref(), "preallocated TQ4 keys")?;
            let v_buf = req_ref(cache.v_tq4.as_ref(), "preallocated TQ4 values")?;
            let top_blocks = match qsa_selection {
                Some(QsaSelection::TopBlocks(tb)) => Some(tb),
                _ => None,
            };
            if l > 8 && top_blocks.is_none() {
                // For large prefill chunks (`l > 8`, `< 2,052` tok), dense Flash `sdpa` over
                // unpacked TQ4 matches TQ4 decode (`l <= 8`) while saturating tensor cores.
                // Speculative decode (`l = 2..=8`) runs directly on packed TQ4 (`HAS_SPARSE = 0`)
                // avoiding up to 84 MB/step of full-cache FWHT-64 unpacking.
                let end = cache.offset;
                let fk = backend.tq4_unpack(&slice_tq4_prefix(backend, k_buf, end)?, 0, true)?;
                let fv = backend.tq4_unpack(&slice_tq4_prefix(backend, v_buf, end)?, 0, true)?;
                return Ok((backend.sdpa(queries, &fk, &fv, self.scale, true)?, cap_v));
            }
            let out = backend.qsa_tq4_attention(
                queries,
                k_buf,
                v_buf,
                top_blocks,
                offset,
                to_i32(self.indexer.compress_ratio())?,
                self.scale,
            )?;
            return Ok((out, cap_v));
        }

        let (full_k, full_v) = cache.append_kv(backend, keys, values)?;
        let out = match qsa_selection {
            Some(QsaSelection::TopBlocks(tb))
                if b == 1
                    && self.num_heads == self.num_kv_heads * 8
                    && self.head_dim.is_multiple_of(32) =>
            {
                let keys_buf = req_ref(cache.keys.as_ref(), "preallocated keys")?;
                let vals_buf = req_ref(cache.values.as_ref(), "preallocated values")?;
                backend.qsa_sparse_attention(
                    queries,
                    keys_buf,
                    vals_buf,
                    tb,
                    offset,
                    to_i32(self.indexer.compress_ratio())?,
                    self.scale,
                )?
            }
            Some(QsaSelection::DenseMask(mask)) => {
                backend.sdpa_masked(queries, &full_k, &full_v, self.scale, mask)?
            }
            _ => backend.sdpa(queries, &full_k, &full_v, self.scale, l > 1)?,
        };
        Ok((out, None))
    }

    pub(super) fn register_resident(&self, backend: &MlxBackend) {
        self.qkv_idx_proj.register_resident(backend);
        self.o_proj.register_resident(backend);
    }

    pub(super) fn collect_trellis_signatures(&self, out: &mut Vec<TrellisWarmupSig>) {
        self.qkv_idx_proj.collect_trellis_signatures(out);
        self.o_proj.collect_trellis_signatures(out);
    }
}

fn req_ref<'a, T>(opt: Option<&'a T>, label: &str) -> Result<&'a T, ModelError> {
    opt.ok_or_else(|| ModelError::InvalidShape(format!("missing {label}")))
}
