//! Continuous-batching Direct Metal 3/4 decode executor (`1 <= B <= 32`) for [`Qwen4MoeModel`].
//!
//! Runs all `B` independent decode streams through shared weight projections (`Embed`, `PLE`,
//! `HC`, `GDN in/out`, `QSA qkv/o`, `MoE`, `lm_head`) and concurrent per-stream stateful waves
//! (`PLE conv`, `GDN`, ragged `QSA`/Quest) inside TWO Early-Kick Metal 3/4 Command Buffers.

use oxil_backend::oxil_metal::{self, Qwen4LayerCacheDesc, Qwen4PlanDesc, RawBuf};
use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::cache::{GdnLayerCache, LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::{KvQuantMode, reserve_attention_cache_typed, to_i32};
use crate::qwen4::dflash_direct::prefer_metal4_queue;
use crate::qwen4::direct_target::alloc_zeros_act;
use crate::qwen4::hypic_probe::concat_axis;
use crate::qwen4::qsa_indexer::{
    QUEST_EXACT_DIRECT_LIMIT, QUEST_LARGE_PAGE_TOPK, QUEST_MID_BLOCKS_LIMIT, QUEST_MID_PAGE_TOPK,
    QUEST_PAGE_BLOCKS, QsaIndexer,
};
use crate::qwen4::{AttentionBranch, Qwen4MoeModel};

/// Maximum batch size handled natively by the Direct Metal 3/4 batched executor.
pub const DIRECT_BATCH_MAX_STREAMS: usize = 32;

fn batch_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OXIL_PROFILE_BATCH").is_ok_and(|v| v != "0" && !v.is_empty())
    })
}

/// Output mode requested for a batched decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchLogitsMode {
    /// Greedy-only batch: uses fused `lm_head + tile-argmax` (zero `[B, V]` logits write).
    ArgmaxOnly,
    /// Full `[B, vocab_size]` logits only (e.g. every active stream is sampled or grammar-masked).
    LogitsOnly,
    /// Full `[B, vocab_size]` logits AND GPU argmax IDs (hybrid greedy + sampled batches).
    LogitsAndArgmax,
}

enum BatchPleUpfront {
    None,
    Inline(Vec<u16>, bool),
    Tensor {
        _owner: Tensor,
        raw: RawBuf,
        is_f16: bool,
    },
}

impl BatchPleUpfront {
    #[allow(clippy::type_complexity)]
    fn as_args(&self) -> (Option<(RawBuf, bool)>, Option<(&[u16], bool)>) {
        match self {
            Self::None => (None, None),
            Self::Inline(v, f16) => (None, Some((v.as_slice(), *f16))),
            Self::Tensor { raw, is_f16, .. } => (Some((*raw, *is_f16)), None),
        }
    }
}

/// Output of [`Qwen4MoeModel::forward_batch_step`].
pub struct BatchDecodeOut {
    /// Per-stream greedy argmax token IDs (`len == B` when `ArgmaxOnly` or `LogitsAndArgmax`).
    pub argmax_tokens: Vec<TokenId>,
    /// Optional `[B, vocab_size]` logits tensor (`Some` when `LogitsOnly` or `LogitsAndArgmax`).
    pub logits: Option<Tensor>,
    /// `true` when executed via the fused Direct Metal 3/4 batched kernel path.
    pub used_direct_metal: bool,
}

impl Qwen4MoeModel {
    /// Releases cached per-stream Metal 4 residency sets once a continuous batch drains to `B = 0`.
    pub fn clear_direct_batch_residency() {
        oxil_metal::qwen4_clear_batch_residency();
    }

    /// Runs ONE decode step across `B` independent streams (`tokens[b]` advances `caches[b]`).
    ///
    /// Uses Direct Metal 3/4 continuous batching (`2-CB Early-Kick`) when `1 <= B <= 32` and the
    /// model/caches satisfy Direct Metal invariants, and falls back seamlessly to sequential decode
    /// otherwise.
    pub fn forward_batch_step(
        &self,
        backend: &MlxBackend,
        stream_ids: &[u64],
        tokens: &[TokenId],
        caches: &mut [&mut Qwen4Cache],
        mode: BatchLogitsMode,
    ) -> Result<BatchDecodeOut, ModelError> {
        let batch_size = tokens.len();
        if batch_size == 0 || stream_ids.len() != batch_size || caches.len() != batch_size {
            return Err(ModelError::InvalidShape(format!(
                "forward_batch_step shape mismatch: B={batch_size}, stream_ids={}, caches={}",
                stream_ids.len(),
                caches.len()
            )));
        }
        if batch_size <= DIRECT_BATCH_MAX_STREAMS
            && let Some(out) =
                self.try_forward_batch_direct(backend, stream_ids, tokens, caches, mode)?
        {
            return Ok(out);
        }
        self.forward_batch_sequential_fallback(backend, tokens, caches, mode)
    }

    fn try_forward_batch_direct(
        &self,
        backend: &MlxBackend,
        stream_ids: &[u64],
        tokens: &[TokenId],
        caches: &mut [&mut Qwen4Cache],
        mode: BatchLogitsMode,
    ) -> Result<Option<BatchDecodeOut>, ModelError> {
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };
        if tokens.iter().any(|t| t.0 >= plan.embed_tokens.out_features) {
            return Ok(None);
        }
        let prof = batch_profile_enabled();
        let t0 = prof.then(std::time::Instant::now);
        let Some(ple_holder) = self.lookup_ple_upfront_batch(backend, tokens, caches)? else {
            return Ok(None);
        };
        let t1 = prof.then(std::time::Instant::now);
        let Some(caches_flat) = self.prepare_direct_caches_batch(backend, &plan, caches)? else {
            return Ok(None);
        };
        let t2 = prof.then(std::time::Instant::now);

        let batch_size = tokens.len();
        let need_logits = mode != BatchLogitsMode::ArgmaxOnly;
        let compute_argmax = mode != BatchLogitsMode::LogitsOnly;
        let (logits_tensor, logits_raw) = if need_logits {
            let t = backend.alloc_uninit_act(
                &[to_i32(batch_size)?, to_i32(self.config.vocab_size)?],
                plan.act_is_f16,
            )?;
            let raw = backend.inspect_metal_buf(&t)?.raw;
            (Some(t), Some(raw))
        } else {
            (None, None)
        };
        let tok_u32: Vec<u32> = tokens.iter().map(|t| t.0).collect();
        let (ple_arg, ple_inline_arg) = ple_holder.as_args();

        backend.sync_for_metal();
        let t3 = prof.then(std::time::Instant::now);
        let step_out = oxil_metal::qwen4_forward_batch_step(
            &plan,
            stream_ids,
            &caches_flat,
            &tok_u32,
            ple_arg,
            ple_inline_arg,
            logits_raw,
            compute_argmax,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        let t4 = prof.then(std::time::Instant::now);
        drop(ple_holder);

        for (b, cache) in caches.iter_mut().enumerate() {
            self.commit_direct_metadata(cache, &[tokens[b]], &[0]);
        }
        if let (Some(t0), Some(t1), Some(t2), Some(t3), Some(t4)) = (t0, t1, t2, t3, t4) {
            static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 8 == 7 {
                eprintln!(
                    "[batch-prof] B={batch_size} ple={:.2}ms prep={:.2}ms sync={:.2}ms metal={:.2}ms total={:.2}ms",
                    t1.duration_since(t0).as_secs_f64() * 1e3,
                    t2.duration_since(t1).as_secs_f64() * 1e3,
                    t3.duration_since(t2).as_secs_f64() * 1e3,
                    t4.duration_since(t3).as_secs_f64() * 1e3,
                    t0.elapsed().as_secs_f64() * 1e3,
                );
            }
        }

        let argmax_tokens = step_out.argmax_tokens.into_iter().map(TokenId).collect();
        Ok(Some(BatchDecodeOut {
            argmax_tokens,
            logits: logits_tensor,
            used_direct_metal: true,
        }))
    }

    fn lookup_ple_upfront_batch(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        caches: &[&mut Qwen4Cache],
    ) -> Result<Option<BatchPleUpfront>, ModelError> {
        let Some((ple_li, ple)) = self
            .layers
            .iter()
            .enumerate()
            .find_map(|(li, l)| l.ple.as_ref().map(|p| (li, p)))
        else {
            return Ok(Some(BatchPleUpfront::None));
        };
        let mut gdn_caches: Vec<&GdnLayerCache> = Vec::with_capacity(caches.len());
        for c in caches {
            let Some(LayerCache::Gdn(gc)) = c.layers.get(ple_li) else {
                return Ok(None);
            };
            gdn_caches.push(gc);
        }
        if let Some((inline, is_f16)) =
            ple.lookup_embeddings_inline_batch_direct(backend, tokens, &gdn_caches)?
        {
            return Ok(Some(BatchPleUpfront::Inline(inline, is_f16)));
        }
        let emb = ple.lookup_embeddings_for_batch_direct(backend, tokens, &gdn_caches)?;
        let info = backend.inspect_metal_buf(&emb)?;
        if !info.is_contiguous
            || !info.raw.offset.is_multiple_of(16)
            || (info.dtype != 0 && info.dtype != 1)
        {
            return Ok(None);
        }
        Ok(Some(BatchPleUpfront::Tensor {
            _owner: emb,
            raw: info.raw,
            is_f16: info.dtype == 1,
        }))
    }

    #[cfg(test)]
    pub(super) fn prepare_direct_caches_for_test(
        &self,
        backend: &MlxBackend,
        plan: &Qwen4PlanDesc,
        caches: &mut [&mut Qwen4Cache],
    ) -> Result<Option<Vec<Qwen4LayerCacheDesc>>, ModelError> {
        self.prepare_direct_caches_batch(backend, plan, caches)
    }

    #[allow(clippy::too_many_lines)]
    fn prepare_direct_caches_batch(
        &self,
        backend: &MlxBackend,
        plan: &Qwen4PlanDesc,
        caches: &mut [&mut Qwen4Cache],
    ) -> Result<Option<Vec<Qwen4LayerCacheDesc>>, ModelError> {
        oxil_metal::qwen4_sync().map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        let act_f16 = plan.act_is_f16;
        let act_dt = u32::from(act_f16);
        for cache in caches.iter() {
            if !self.validate_caches_readonly(backend, cache, act_dt)? {
                return Ok(None);
            }
        }

        let batch_size = caches.len();
        let n_layers = self.layers.len();
        let total = batch_size * n_layers;
        let h = self.config.hidden_size;
        let hc = self.config.hc_count;
        let mut gdn_had_state = vec![false; total];
        let mut qsa_quest_meta = vec![(0u64, 0u64, 0u32, 0u32); total];
        let mut ev = backend.eval_batch();
        let mut need_eval = false;

        // Pass 1: allocate missing/undersized slots across ALL B streams (1 batched MLX eval).
        for (b, cache) in caches.iter_mut().enumerate() {
            for (li, (layer, slot)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
                let idx = b * n_layers + li;
                match (&layer.attn_branch, slot) {
                    (AttentionBranch::Gdn(g), LayerCache::Gdn(c)) => {
                        gdn_had_state[idx] = c.recurrent_state.is_some();
                        if c.recurrent_state.is_none() {
                            let z = backend.zeros_f32(&[1, to_i32(g.num_v_heads)?, 128, 128])?;
                            ev.push(&z);
                            need_eval = true;
                            c.recurrent_state = Some(z);
                        }
                        let conv_dim = (2 * g.num_k_heads + g.num_v_heads) * g.head_k_dim;
                        if c.conv_state.is_none() {
                            let z = alloc_zeros_act(backend, &[1, 3, to_i32(conv_dim)?], act_f16)?;
                            ev.push(&z);
                            need_eval = true;
                            c.conv_state = Some(z);
                        }
                        if let Some(ple) = layer.ple.as_ref()
                            && c.ple_conv_state.is_none()
                        {
                            let z = alloc_zeros_act(
                                backend,
                                &[1, to_i32(ple.short_conv_state_len)?, to_i32(hc * h)?],
                                act_f16,
                            )?;
                            ev.push(&z);
                            need_eval = true;
                            c.ple_conv_state = Some(z);
                        }
                    }
                    (AttentionBranch::Full(fa), LayerCache::Attention(c)) => {
                        let is_tq4 = c.kv_mode == KvQuantMode::TurboQuant4;
                        if is_tq4 && (fa.head_dim != 256 || fa.num_heads != fa.num_kv_heads * 8) {
                            return Ok(None);
                        }
                        let needed = c.offset + 1;
                        let cur_cap = if is_tq4 {
                            c.k_tq4
                                .as_ref()
                                .and_then(|t| t.codes.shape().get(2).copied())
                                .unwrap_or(0)
                        } else {
                            c.keys
                                .as_ref()
                                .and_then(|t| t.shape().get(2).copied())
                                .unwrap_or(0)
                        };
                        let dtype_mismatch = if is_tq4 {
                            false
                        } else if let (Some(k), Some(v)) = (c.keys.as_ref(), c.values.as_ref()) {
                            c.offset == 0
                                && (backend.inspect_metal_buf(k)?.dtype != act_dt
                                    || backend.inspect_metal_buf(v)?.dtype != act_dt)
                        } else {
                            false
                        };
                        if cur_cap < needed || dtype_mismatch {
                            oxil_metal::qwen4_clear_batch_residency();
                            let grew = reserve_attention_cache_typed(
                                backend,
                                c,
                                &self.config,
                                needed,
                                act_f16,
                            )?;
                            if is_tq4 {
                                if let Some(kt) = c.k_tq4.as_ref() {
                                    ev.push(&kt.codes);
                                    ev.push(&kt.scales);
                                }
                                if let Some(vt) = c.v_tq4.as_ref() {
                                    ev.push(&vt.codes);
                                    ev.push(&vt.scales);
                                }
                            } else {
                                if let Some(k) = c.keys.as_ref() {
                                    ev.push(k);
                                }
                                if let Some(v) = c.values.as_ref() {
                                    ev.push(v);
                                }
                            }
                            if grew && c.offset >= 65_536 {
                                ev.eval()?;
                                ev = backend.eval_batch();
                                backend.clear_cache();
                            } else {
                                need_eval = true;
                            }
                        }
                        let cr = fa.indexer.compress_ratio;
                        let idx_dim = fa.indexer.head_dim;
                        let min_blks = c.pooled_blocks + ((c.raw_index_tail_len + 1) / cr).max(4);
                        let pooled_wrong_dt = c.pooled_blocks == 0
                            && c.pooled_index_keys.as_ref().is_some_and(|t| {
                                backend
                                    .inspect_metal_buf(t)
                                    .is_ok_and(|info| info.dtype != act_dt)
                            });
                        if pooled_wrong_dt
                            || c.pooled_index_keys
                                .as_ref()
                                .and_then(|t| t.shape().get(2).copied())
                                .unwrap_or(0)
                                < min_blks
                        {
                            oxil_metal::qwen4_clear_batch_residency();
                            let cap_b = min_blks.next_multiple_of(64);
                            let fresh = alloc_zeros_act(
                                backend,
                                &[1, 1, to_i32(cap_b)?, to_i32(idx_dim)?],
                                act_f16,
                            )?;
                            let next = if let Some(old) = c.pooled_index_keys.take()
                                && c.pooled_blocks > 0
                            {
                                let pb = to_i32(c.pooled_blocks)?;
                                let prev = backend.slice(
                                    &old,
                                    &[0, 0, 0, 0],
                                    &[1, 1, pb, to_i32(idx_dim)?],
                                )?;
                                backend.slice_update_inplace(
                                    fresh,
                                    &prev,
                                    &[0, 0, 0, 0],
                                    &[1, 1, pb, to_i32(idx_dim)?],
                                )?
                            } else {
                                fresh
                            };
                            ev.push(&next);
                            need_eval = true;
                            c.pooled_index_keys = Some(next);
                        }
                        let tail_wrong_dt = c.raw_index_tail_len == 0
                            && c.raw_index_tail.as_ref().is_some_and(|t| {
                                backend
                                    .inspect_metal_buf(t)
                                    .is_ok_and(|info| info.dtype != act_dt)
                            });
                        if tail_wrong_dt
                            || c.raw_index_tail
                                .as_ref()
                                .and_then(|t| t.shape().get(1).copied())
                                .unwrap_or(0)
                                < cr
                        {
                            oxil_metal::qwen4_clear_batch_residency();
                            let fresh = alloc_zeros_act(
                                backend,
                                &[1, to_i32(cr)?, to_i32(idx_dim)?],
                                act_f16,
                            )?;
                            let next = if let Some(old) = c.raw_index_tail.take()
                                && c.raw_index_tail_len > 0
                            {
                                let tl = to_i32(c.raw_index_tail_len)?;
                                let id = to_i32(idx_dim)?;
                                let prev = backend.slice(&old, &[0, 0, 0], &[1, tl, id])?;
                                backend.slice_update_inplace(
                                    fresh,
                                    &prev,
                                    &[0, 0, 0],
                                    &[1, tl, id],
                                )?
                            } else {
                                fresh
                            };
                            ev.push(&next);
                            need_eval = true;
                            c.raw_index_tail = Some(next);
                        }
                        let eff_blks = c.pooled_blocks + (c.raw_index_tail_len + 1) / cr;
                        let force_exact = c.qsa_quest_pages_override == Some(0);
                        let (page_topk, direct_limit) = match c.qsa_quest_pages_override {
                            Some(k) if k > 0 => (k, k.saturating_mul(QUEST_PAGE_BLOCKS)),
                            _ if eff_blks <= QUEST_MID_BLOCKS_LIMIT => {
                                (QUEST_MID_PAGE_TOPK, QUEST_EXACT_DIRECT_LIMIT)
                            }
                            _ => (QUEST_LARGE_PAGE_TOPK, QUEST_MID_BLOCKS_LIMIT),
                        };
                        let use_quest = !force_exact
                            && eff_blks > direct_limit
                            && fa.indexer.block_topk <= page_topk.saturating_mul(QUEST_PAGE_BLOCKS);
                        if use_quest && c.pooled_blocks / QUEST_PAGE_BLOCKS > c.quest_pages {
                            oxil_metal::qwen4_clear_batch_residency();
                            QsaIndexer::flush_quest_pages(backend, c)?;
                        }
                        if use_quest
                            && page_topk <= 1024
                            && let Some(qb) = c.quest_bounds.as_ref()
                        {
                            let qi = backend.inspect_metal_buf(qb)?;
                            if qi.is_contiguous && qi.dtype == act_dt {
                                qsa_quest_meta[idx] = (
                                    qi.raw.mtl_buf,
                                    qi.raw.offset,
                                    u32::try_from(c.quest_pages).unwrap_or(0),
                                    u32::try_from(page_topk).unwrap_or(0),
                                );
                            }
                        }
                    }
                    _ => return Ok(None),
                }
            }
        }
        if need_eval {
            ev.eval()?;
        }

        // Pass 2: ONE CoW detach blit across ALL B * 40 layer caches.
        let mut mut_refs: Vec<&mut Tensor> = Vec::with_capacity(total * 4);
        for cache in caches.iter_mut() {
            for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
                match (&layer.attn_branch, slot) {
                    (AttentionBranch::Gdn(_), LayerCache::Gdn(c)) => {
                        mut_refs.push(
                            c.recurrent_state.as_mut().ok_or_else(|| {
                                ModelError::InvalidShape("missing gdn state".into())
                            })?,
                        );
                        mut_refs.push(
                            c.conv_state.as_mut().ok_or_else(|| {
                                ModelError::InvalidShape("missing gdn conv".into())
                            })?,
                        );
                        if layer.ple.is_some() {
                            mut_refs.push(c.ple_conv_state.as_mut().ok_or_else(|| {
                                ModelError::InvalidShape("missing ple conv".into())
                            })?);
                        }
                    }
                    (AttentionBranch::Full(_), LayerCache::Attention(c)) => {
                        if c.kv_mode == KvQuantMode::TurboQuant4 {
                            let (Some(kt), Some(vt)) = (c.k_tq4.as_mut(), c.v_tq4.as_mut()) else {
                                return Ok(None);
                            };
                            mut_refs.push(&mut kt.codes);
                            mut_refs.push(&mut kt.scales);
                            mut_refs.push(&mut vt.codes);
                            mut_refs.push(&mut vt.scales);
                        } else {
                            let (Some(k), Some(v)) = (c.keys.as_mut(), c.values.as_mut()) else {
                                return Ok(None);
                            };
                            mut_refs.push(k);
                            mut_refs.push(v);
                        }
                        mut_refs.push(
                            c.raw_index_tail.as_mut().ok_or_else(|| {
                                ModelError::InvalidShape("missing raw_tail".into())
                            })?,
                        );
                        mut_refs.push(
                            c.pooled_index_keys
                                .as_mut()
                                .ok_or_else(|| ModelError::InvalidShape("missing pooled".into()))?,
                        );
                    }
                    _ => return Ok(None),
                }
            }
        }
        let infos = backend.ensure_mutable_metal_buf_batch(&mut mut_refs)?;

        // Pass 3: materialize flat descriptors `[b * n_layers + li]`.
        let mut out = Vec::with_capacity(total);
        let mut ci = 0usize;
        for (b, cache) in caches.iter().enumerate() {
            for (li, (layer, slot)) in self.layers.iter().zip(cache.layers.iter()).enumerate() {
                let idx = b * n_layers + li;
                match (&layer.attn_branch, slot) {
                    (AttentionBranch::Gdn(_), LayerCache::Gdn(_)) => {
                        let st_info = infos[ci];
                        let cv_info = infos[ci + 1];
                        ci += 2;
                        if st_info.dtype != 2 || cv_info.dtype != act_dt {
                            return Ok(None);
                        }
                        let (ple_buf, ple_off) = if layer.ple.is_some() {
                            let pi = infos[ci];
                            ci += 1;
                            if pi.dtype != act_dt {
                                return Ok(None);
                            }
                            (pi.raw.mtl_buf, pi.raw.offset)
                        } else {
                            (0, 0)
                        };
                        out.push(Qwen4LayerCacheDesc {
                            gdn_state_buf: st_info.raw.mtl_buf,
                            gdn_state_off: st_info.raw.offset,
                            gdn_conv_buf: cv_info.raw.mtl_buf,
                            gdn_conv_off: cv_info.raw.offset,
                            gdn_has_state: gdn_had_state[idx],
                            ple_conv_buf: ple_buf,
                            ple_conv_off: ple_off,
                            kv_is_tq4: false,
                            kv_cap: 0,
                            kv_offset: 0,
                            rope_offset: 0,
                            k_main_buf: 0,
                            k_main_off: 0,
                            k_sc_buf: 0,
                            k_sc_off: 0,
                            v_main_buf: 0,
                            v_main_off: 0,
                            v_sc_buf: 0,
                            v_sc_off: 0,
                            raw_tail_buf: 0,
                            raw_tail_off: 0,
                            raw_tail_len: 0,
                            pooled_buf: 0,
                            pooled_off: 0,
                            pooled_blocks: 0,
                            quest_buf: 0,
                            quest_off: 0,
                            quest_pages: 0,
                            quest_page_blocks: 16,
                            quest_page_topk: 0,
                        });
                    }
                    (AttentionBranch::Full(_), LayerCache::Attention(c)) => {
                        let is_tq4 = c.kv_mode == KvQuantMode::TurboQuant4;
                        let (kv_cap, km, ks, vm, vs) = if is_tq4 {
                            let kc = infos[ci];
                            let ksc = infos[ci + 1];
                            let vc = infos[ci + 2];
                            let vsc = infos[ci + 3];
                            ci += 4;
                            if kc.dtype != 4 || vc.dtype != 4 || ksc.dtype != 1 || vsc.dtype != 1 {
                                return Ok(None);
                            }
                            let cap = c
                                .k_tq4
                                .as_ref()
                                .and_then(|t| t.codes.shape().get(2).copied())
                                .unwrap_or(0);
                            (cap, kc.raw, ksc.raw, vc.raw, vsc.raw)
                        } else {
                            let ki = infos[ci];
                            let vi = infos[ci + 1];
                            ci += 2;
                            if ki.dtype != act_dt || vi.dtype != act_dt {
                                return Ok(None);
                            }
                            let cap = c
                                .keys
                                .as_ref()
                                .and_then(|t| t.shape().get(2).copied())
                                .unwrap_or(0);
                            (cap, ki.raw, ki.raw, vi.raw, vi.raw)
                        };
                        let tail_info = infos[ci];
                        let pool_info = infos[ci + 1];
                        ci += 2;
                        if tail_info.dtype != act_dt || pool_info.dtype != act_dt {
                            return Ok(None);
                        }
                        let (q_buf, q_off, q_pages, q_topk) = qsa_quest_meta[idx];
                        let rope_off = (to_i32(c.offset)? + c.mrope_position_delta).max(0);
                        out.push(Qwen4LayerCacheDesc {
                            gdn_state_buf: 0,
                            gdn_state_off: 0,
                            gdn_conv_buf: 0,
                            gdn_conv_off: 0,
                            gdn_has_state: false,
                            ple_conv_buf: 0,
                            ple_conv_off: 0,
                            kv_is_tq4: is_tq4,
                            kv_cap: u32::try_from(kv_cap).unwrap_or(0),
                            kv_offset: u32::try_from(c.offset).unwrap_or(0),
                            rope_offset: rope_off,
                            k_main_buf: km.mtl_buf,
                            k_main_off: km.offset,
                            k_sc_buf: ks.mtl_buf,
                            k_sc_off: ks.offset,
                            v_main_buf: vm.mtl_buf,
                            v_main_off: vm.offset,
                            v_sc_buf: vs.mtl_buf,
                            v_sc_off: vs.offset,
                            raw_tail_buf: tail_info.raw.mtl_buf,
                            raw_tail_off: tail_info.raw.offset,
                            raw_tail_len: u32::try_from(c.raw_index_tail_len).unwrap_or(0),
                            pooled_buf: pool_info.raw.mtl_buf,
                            pooled_off: pool_info.raw.offset,
                            pooled_blocks: u32::try_from(c.pooled_blocks).unwrap_or(0),
                            quest_buf: q_buf,
                            quest_off: q_off,
                            quest_pages: q_pages,
                            quest_page_blocks: u32::try_from(QUEST_PAGE_BLOCKS).unwrap_or(16),
                            quest_page_topk: q_topk,
                        });
                    }
                    _ => return Ok(None),
                }
            }
        }
        Ok(Some(out))
    }

    fn forward_batch_sequential_fallback(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        caches: &mut [&mut Qwen4Cache],
        mode: BatchLogitsMode,
    ) -> Result<BatchDecodeOut, ModelError> {
        let vocab = to_i32(self.config.vocab_size)?;
        let mut rows = Vec::with_capacity(tokens.len());
        let mut argmax_tokens = Vec::new();
        if mode != BatchLogitsMode::LogitsOnly {
            argmax_tokens.reserve(tokens.len());
        }
        for (&tok, cache) in tokens.iter().zip(caches.iter_mut()) {
            let lg = self.forward_decode_one(backend, tok, cache)?;
            let row = backend.reshape(&lg, &[1, vocab])?;
            if mode != BatchLogitsMode::LogitsOnly {
                let id_i32 = backend.argmax_last_token(&lg)?;
                let id = u32::try_from(id_i32).unwrap_or(0);
                argmax_tokens.push(TokenId(id));
            }
            if mode != BatchLogitsMode::ArgmaxOnly {
                rows.push(row);
            }
        }
        let logits = if mode == BatchLogitsMode::ArgmaxOnly {
            None
        } else {
            let stacked = concat_axis(backend, &rows, 0)?;
            backend.eval(&stacked)?;
            Some(stacked)
        };
        Ok(BatchDecodeOut {
            argmax_tokens,
            logits,
            used_direct_metal: false,
        })
    }
}
