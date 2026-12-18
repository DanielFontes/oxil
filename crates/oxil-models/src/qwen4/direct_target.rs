//! Zero-MLX 2-Command-Buffer direct Metal 3/4 execution for [`Qwen4MoeModel`].
//!
//! Executes Embed + all 40 hybrid GDN/QSA/PLE/MoE layers + Final HC + fused `lm_head + tile-argmax`
//! inside TWO early-kicked Metal 3/4 Command Buffers (`CB_0` = Layers `0..3`, `CB_1` = Layers
//! `4..39` + `lm_head`), plus 1-CB GPU commit/rollback across all layers.
//!
//! Supports `Dense`, `MLX Affine`, and `FITQ` (`Trellis`/`Plain8`/`Int8Row`/`PackedRow`,
//! homogeneous and mixed-code MoE) checkpoints natively; falls back to `libmlx` when
//! `OXIL_NO_DIRECT_QWEN4=1` is set.

#[cfg(test)]
pub(crate) static DIRECT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

use oxil_backend::oxil_metal::{self, Qwen4LayerCacheDesc, Qwen4PlanDesc, RawBuf};
use oxil_backend::{MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::{KvQuantMode, reserve_attention_cache_typed, to_i32};
use crate::qwen4::dflash_config::DFlashTapMode;
use crate::qwen4::dflash_direct::prefer_metal4_queue;
pub(crate) use crate::qwen4::direct_plan::DirectQwen4Cache;
use crate::qwen4::qsa_indexer::{
    QUEST_EXACT_DIRECT_LIMIT, QUEST_LARGE_PAGE_TOPK, QUEST_MID_BLOCKS_LIMIT, QUEST_MID_PAGE_TOPK,
    QUEST_PAGE_BLOCKS, QsaIndexer,
};
use crate::qwen4::{AttentionBranch, Qwen4MoeModel};

/// Captured snapshot state for committing a direct Metal speculative verify step.
pub(super) struct DirectVerifyState {
    plan: Qwen4PlanDesc,
    caches: Vec<Qwen4LayerCacheDesc>,
    tokens: Vec<TokenId>,
    snap_gen: u64,
}

/// Result of a direct Metal speculative verify step (`1 <= L <= 16`, linear or arbitrary tree).
pub(super) struct DirectVerifyOut {
    pub(super) argmax_tokens: Vec<u32>,
    pub(super) logits: Option<Tensor>,
    pub(super) target_hiddens: Option<Tensor>,
    pub(super) state: DirectVerifyState,
}

pub(super) fn alloc_zeros_act(
    backend: &MlxBackend,
    shape: &[i32],
    act_is_f16: bool,
) -> Result<Tensor, ModelError> {
    if act_is_f16 {
        Ok(backend.zeros_f16(shape)?)
    } else {
        Ok(backend.zeros_bf16(shape)?)
    }
}

impl Qwen4MoeModel {
    #[allow(clippy::too_many_lines)]
    fn prepare_direct_caches(
        &self,
        backend: &MlxBackend,
        plan: &Qwen4PlanDesc,
        cache: &mut Qwen4Cache,
        seq_len: usize,
        has_fork: bool,
    ) -> Result<Option<Vec<Qwen4LayerCacheDesc>>, ModelError> {
        // Drain any pending async Metal 3 commit CB before MLX inspects or grows target caches.
        oxil_metal::qwen4_sync().map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        let act_f16 = plan.act_is_f16;
        let act_dt = u32::from(act_f16);
        if !self.validate_caches_readonly(backend, cache, act_dt)? {
            return Ok(None);
        }
        let h = self.config.hidden_size;
        let hc = self.config.hc_count;
        let n_layers = self.layers.len();
        let mut gdn_had_state = vec![false; n_layers];
        let mut qsa_quest_meta = vec![(0u64, 0u64, 0u32, 0u32); n_layers];
        let mut ev = backend.eval_batch();
        let mut need_eval = false;

        // Pass 1: allocate any missing/undersized/wrong-dtype cache slots (batched eval).
        for (li, (layer, slot)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            match (&layer.attn_branch, slot) {
                (AttentionBranch::Gdn(g), LayerCache::Gdn(c)) => {
                    gdn_had_state[li] = c.recurrent_state.is_some();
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
                    let needed = c.offset + seq_len;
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
                        oxil_metal::clear_transient_residency();
                        reserve_attention_cache_typed(backend, c, &self.config, needed, act_f16)?;
                    }
                    let cr = fa.indexer.compress_ratio;
                    let idx_dim = fa.indexer.head_dim;
                    let min_blks = c.pooled_blocks + ((c.raw_index_tail_len + seq_len) / cr).max(4);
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
                        oxil_metal::clear_transient_residency();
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
                        oxil_metal::clear_transient_residency();
                        let fresh =
                            alloc_zeros_act(backend, &[1, to_i32(cr)?, to_i32(idx_dim)?], act_f16)?;
                        let next = if let Some(old) = c.raw_index_tail.take()
                            && c.raw_index_tail_len > 0
                        {
                            let tl = to_i32(c.raw_index_tail_len)?;
                            let id = to_i32(idx_dim)?;
                            let prev = backend.slice(&old, &[0, 0, 0], &[1, tl, id])?;
                            backend.slice_update_inplace(fresh, &prev, &[0, 0, 0], &[1, tl, id])?
                        } else {
                            fresh
                        };
                        ev.push(&next);
                        need_eval = true;
                        c.raw_index_tail = Some(next);
                    }
                    let eff_blks = if has_fork {
                        c.pooled_blocks
                    } else {
                        c.pooled_blocks + (c.raw_index_tail_len + seq_len) / cr
                    };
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
                        oxil_metal::clear_transient_residency();
                        QsaIndexer::flush_quest_pages(backend, c)?;
                    }
                    if use_quest
                        && page_topk <= 1024
                        && let Some(qb) = c.quest_bounds.as_ref()
                    {
                        let qi = backend.inspect_metal_buf(qb)?;
                        if qi.is_contiguous && qi.dtype == act_dt {
                            qsa_quest_meta[li] = (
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
        if need_eval {
            ev.eval()?;
        }

        // Pass 2: batch CoW detach across ALL 40 layers in ONE Metal blit CB (< 0.8 ms on Turn 2!).
        let mut mut_refs: Vec<&mut Tensor> = Vec::with_capacity(n_layers * 4);
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            match (&layer.attn_branch, slot) {
                (AttentionBranch::Gdn(_), LayerCache::Gdn(c)) => {
                    mut_refs.push(
                        c.recurrent_state
                            .as_mut()
                            .ok_or_else(|| ModelError::InvalidShape("missing gdn state".into()))?,
                    );
                    mut_refs.push(
                        c.conv_state
                            .as_mut()
                            .ok_or_else(|| ModelError::InvalidShape("missing gdn conv".into()))?,
                    );
                    if layer.ple.is_some() {
                        mut_refs.push(
                            c.ple_conv_state.as_mut().ok_or_else(|| {
                                ModelError::InvalidShape("missing ple conv".into())
                            })?,
                        );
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
                        c.raw_index_tail
                            .as_mut()
                            .ok_or_else(|| ModelError::InvalidShape("missing raw_tail".into()))?,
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
        let infos = backend.ensure_mutable_metal_buf_batch(&mut mut_refs)?;

        // Pass 3: validate dtypes and materialize descriptors.
        let mut out = Vec::with_capacity(n_layers);
        let mut ci = 0usize;
        for (li, (layer, slot)) in self.layers.iter().zip(cache.layers.iter()).enumerate() {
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
                        gdn_has_state: gdn_had_state[li],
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
                    let (q_buf, q_off, q_pages, q_topk) = qsa_quest_meta[li];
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
        Ok(Some(out))
    }

    #[allow(clippy::type_complexity)]
    fn lookup_ple_upfront(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        parents: &[i8],
        cache: &Qwen4Cache,
    ) -> Result<Option<Option<(Tensor, RawBuf, bool)>>, ModelError> {
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter()) {
            if let (Some(ple), LayerCache::Gdn(gc)) = (&layer.ple, slot) {
                let emb = ple.lookup_embeddings_for_direct(backend, tokens, parents, gc)?;
                let info = backend.inspect_metal_buf(&emb)?;
                if !info.is_contiguous
                    || !info.raw.offset.is_multiple_of(16)
                    || (info.dtype != 0 && info.dtype != 1)
                {
                    return Ok(None);
                }
                return Ok(Some(Some((emb, info.raw, info.dtype == 1))));
            }
        }
        Ok(Some(None))
    }

    pub(super) fn commit_direct_metadata(
        &self,
        cache: &mut Qwen4Cache,
        tokens: &[TokenId],
        commit_indices: &[usize],
    ) {
        let keep = commit_indices.len();
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            match (&layer.attn_branch, slot) {
                (AttentionBranch::Gdn(_), LayerCache::Gdn(gc)) => {
                    if let Some(ple) = layer.ple.as_ref() {
                        ple.advance_history_on_commit(gc, tokens, commit_indices);
                    }
                }
                (AttentionBranch::Full(fa), LayerCache::Attention(ac)) => {
                    let cr = fa.indexer.compress_ratio;
                    let total = ac.raw_index_tail_len + keep;
                    ac.offset += keep;
                    ac.raw_index_len += keep;
                    ac.pooled_blocks += total / cr;
                    ac.raw_index_tail_len = total % cr;
                }
                _ => {}
            }
        }
    }

    /// Runs 1-token direct Metal 3/4 decode (`in_place_commit = true`), optionally capturing
    /// all 40 post-layer materialized `[1, 1, HC*H]` hidden states for the KL/layer oracle.
    pub(super) fn try_forward_decode_one_direct(
        &self,
        backend: &MlxBackend,
        token: TokenId,
        cache: &mut Qwen4Cache,
        capture_layers: bool,
    ) -> Result<Option<(Tensor, Vec<Tensor>)>, ModelError> {
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };
        if token.0 >= plan.embed_tokens.out_features {
            return Ok(None);
        }
        let Some(ple_holder) = self.lookup_ple_upfront(backend, &[token], &[-1], cache)? else {
            return Ok(None);
        };
        let Some(layer_caches) = self.prepare_direct_caches(backend, &plan, cache, 1, false)?
        else {
            return Ok(None);
        };
        let logits =
            backend.alloc_uninit_act(&[1, 1, to_i32(self.config.vocab_size)?], plan.act_is_f16)?;
        let lg_info = backend.inspect_metal_buf(&logits)?;
        let (oracle_tensor, oracle_raw) = if capture_layers {
            let t = backend.alloc_uninit_typed(
                &[
                    to_i32(self.layers.len())?,
                    to_i32(self.config.hc_count * self.config.hidden_size)?,
                ],
                2,
            )?;
            let raw = backend.inspect_metal_buf(&t)?.raw;
            (Some(t), Some(raw))
        } else {
            (None, None)
        };
        let ple_arg = ple_holder.as_ref().map(|(_, r, f)| (*r, *f));

        backend.sync_for_metal();
        let _ = oxil_metal::qwen4_forward_step(
            &plan,
            &layer_caches,
            &[token.0],
            &[-1],
            ple_arg,
            &[],
            0,
            Some(lg_info.raw),
            oracle_raw,
            None,
            true,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        drop(ple_holder);

        self.commit_direct_metadata(cache, &[token], &[0]);

        let mut traces = Vec::new();
        if let Some(ot) = oracle_tensor {
            let width = to_i32(self.config.hc_count * self.config.hidden_size)?;
            traces.reserve(self.layers.len());
            for li in 0..self.layers.len() {
                let li_i = to_i32(li)?;
                let row = backend.slice(&ot, &[li_i, 0], &[li_i + 1, width])?;
                traces.push(backend.reshape(&row, &[1, 1, width])?);
            }
        }
        Ok(Some((logits, traces)))
    }

    /// Runs 1-token direct Metal 3/4 greedy decode using fused FP32 register tile-argmax
    /// (`zero [1, V] BF16 logit truncation`, exact parity with speculative `DFlash2`/`MTP` greedy).
    pub(super) fn try_forward_decode_greedy_direct(
        &self,
        backend: &MlxBackend,
        token: TokenId,
        cache: &mut Qwen4Cache,
    ) -> Result<Option<TokenId>, ModelError> {
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };
        if token.0 >= plan.embed_tokens.out_features {
            return Ok(None);
        }
        let Some(ple_holder) = self.lookup_ple_upfront(backend, &[token], &[-1], cache)? else {
            return Ok(None);
        };
        let Some(layer_caches) = self.prepare_direct_caches(backend, &plan, cache, 1, false)?
        else {
            return Ok(None);
        };
        let ple_arg = ple_holder.as_ref().map(|(_, r, f)| (*r, *f));

        backend.sync_for_metal();
        let step = oxil_metal::qwen4_forward_step(
            &plan,
            &layer_caches,
            &[token.0],
            &[-1],
            ple_arg,
            &[],
            0,
            None,
            None,
            None,
            true,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        drop(ple_holder);

        let Some(&next_id) = step.argmax_tokens.first() else {
            return Err(ModelError::InvalidShape(
                "direct Metal L=1 greedy returned empty argmax_tokens".into(),
            ));
        };
        self.commit_direct_metadata(cache, &[token], &[0]);
        Ok(Some(TokenId(next_id)))
    }

    /// Returns `true` when Direct Metal 3/4 is active for this model and cache, enabling `L <= 16`.
    pub(super) fn supports_direct_l16(&self, backend: &MlxBackend, cache: &Qwen4Cache) -> bool {
        let Ok(Some(plan)) = self.resolve_direct_plan(backend) else {
            return false;
        };
        self.validate_caches_readonly(backend, cache, u32::from(plan.act_is_f16))
            .unwrap_or(false)
    }

    /// Runs 2-CB Early-Kick direct Metal 3/4 speculative verify (`1 <= L <= 16`, linear or arbitrary
    /// tree). When `need_logits == false` (greedy), skips full logits write via tile-argmax.
    /// When `need_hidden == true`, writes final materialized `[1, L, HC*H]` hidden states directly
    /// into an owned MLX `Tensor` (zero extra kernels, for `Lightning MTP` sync).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_forward_verify_direct(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        parents: &[i8],
        cache: &mut Qwen4Cache,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
        need_logits: bool,
        need_hidden: bool,
    ) -> Result<Option<DirectVerifyOut>, ModelError> {
        let l = tokens.len();
        if l == 0 || l > 16 || parents.len() != l {
            return Ok(None);
        }
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };
        if tokens.iter().any(|t| t.0 >= plan.embed_tokens.out_features) {
            return Ok(None);
        }
        let has_fork = parents
            .iter()
            .enumerate()
            .skip(1)
            .any(|(i, &p)| usize::try_from(p).ok() != Some(i - 1));
        let Some(ple_holder) = self.lookup_ple_upfront(backend, tokens, parents, cache)? else {
            return Ok(None);
        };
        let Some(layer_caches) = self.prepare_direct_caches(backend, &plan, cache, l, has_fork)?
        else {
            return Ok(None);
        };

        let (logits_tensor, logits_raw) = if need_logits {
            let t = backend.alloc_uninit_act(
                &[1, to_i32(l)?, to_i32(self.config.vocab_size)?],
                plan.act_is_f16,
            )?;
            let raw = backend.inspect_metal_buf(&t)?.raw;
            (Some(t), Some(raw))
        } else {
            (None, None)
        };
        let (hidden_tensor, hidden_raw) = if need_hidden {
            let hc_w = self.config.hc_count * self.config.hidden_size;
            let t = backend.alloc_uninit_act(&[1, to_i32(l)?, to_i32(hc_w)?], plan.act_is_f16)?;
            let raw = backend.inspect_metal_buf(&t)?.raw;
            (Some(t), Some(raw))
        } else {
            (None, None)
        };
        let tok_u32: Vec<u32> = tokens.iter().map(|t| t.0).collect();
        let tap_u32: Vec<u32> = tap_layers
            .iter()
            .map(|&i| u32::try_from(i).unwrap_or(0))
            .collect();
        let tap_mode_u32 = match tap_mode {
            DFlashTapMode::PostNextHcMix => 0u32,
            DFlashTapMode::LayerOutputMean => 1u32,
        };
        let ple_arg = ple_holder.as_ref().map(|(_, r, f)| (*r, *f));

        backend.sync_for_metal();
        let step_out = oxil_metal::qwen4_forward_step(
            &plan,
            &layer_caches,
            &tok_u32,
            parents,
            ple_arg,
            &tap_u32,
            tap_mode_u32,
            logits_raw,
            None,
            hidden_raw,
            false,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        drop(ple_holder);

        Ok(Some(DirectVerifyOut {
            argmax_tokens: step_out.argmax_tokens,
            logits: logits_tensor,
            target_hiddens: hidden_tensor,
            state: DirectVerifyState {
                plan,
                caches: layer_caches,
                tokens: tokens.to_vec(),
                snap_gen: step_out.snap_gen,
            },
        }))
    }

    /// Commits `commit_indices` across all 30 GDN + 1 PLE + 10 QSA layers in ONE Metal 3/4 CB
    /// and gathers kept taps (if `tap_width > 0`) directly into a caller-owned MLX [`Tensor`],
    /// eliminating any unowned arena-pointer lifetime dependency.
    pub(super) fn commit_verify_direct(
        &self,
        backend: &MlxBackend,
        cache: &mut Qwen4Cache,
        state: &DirectVerifyState,
        commit_indices: &[usize],
        tap_width: usize,
        reuse_taps: bool,
    ) -> Result<Option<(Tensor, RawBuf, bool, usize)>, ModelError> {
        let keep = commit_indices.len();
        let (taps_tensor, taps_raw) = if tap_width > 0 && keep > 0 {
            let t = backend.alloc_uninit_act(
                &[1, to_i32(keep)?, to_i32(tap_width)?],
                state.plan.act_is_f16,
            )?;
            let raw = backend.inspect_metal_buf(&t)?.raw;
            (Some(t), Some(raw))
        } else {
            (None, None)
        };
        let idx_u32: Vec<u32> = commit_indices
            .iter()
            .map(|&i| u32::try_from(i).unwrap_or(0))
            .collect();
        let out = oxil_metal::qwen4_commit_step(
            &state.plan,
            &state.caches,
            &idx_u32,
            state.snap_gen,
            taps_raw,
            prefer_metal4_queue(),
            !reuse_taps,
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        self.commit_direct_metadata(cache, &state.tokens, commit_indices);
        let kept = match (taps_tensor, taps_raw) {
            (Some(t), Some(raw)) if out.taps_mtl_buf != 0 => Some((t, raw, out.taps_is_f16, keep)),
            _ => None,
        };
        Ok(kept)
    }
}
