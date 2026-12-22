//! Scoped reusable scratch slabs and cached Direct Metal handle tables for `Qwen4` decode loops.
//!
//! Keeps persistent `taps_buf` (`[1, 16, tap_width]`) and `mtp_slab` (`[1, cap, HC*H]`) buffers
//! alive across speculative steps so Metal 4's `stable` residency set hits `0` `[MTLResidencySet commit]`
//! syscalls per step, while guaranteeing strict drop ordering (`qwen4_sync + clear_transient_residency`
//! runs BEFORE any owned `Tensor` returns its `MTLBuffer` to MLX's allocator pool).

use oxil_backend::oxil_metal::{self, Qwen4LayerCacheDesc, Qwen4PlanDesc, RawBuf};
use oxil_backend::{MlxBackend, Tensor};

use crate::ModelError;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::{KvQuantMode, reserve_attention_cache_typed, to_i32};
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::direct_target::alloc_zeros_act;
use crate::qwen4::qsa_indexer::{
    QUEST_EXACT_DIRECT_LIMIT, QUEST_LARGE_PAGE_TOPK, QUEST_MID_BLOCKS_LIMIT, QUEST_MID_PAGE_TOPK,
    QUEST_PAGE_BLOCKS, QsaIndexer,
};
use crate::qwen4::{AttentionBranch, Qwen4DecoderLayer, Qwen4MoeModel};

/// RAII drop guard placed FIRST in [`DecodeScratchGuard`] so any in-flight async Metal 3/4
/// commit CB drains and all Metal 4 transient/pinned residency sets clear BEFORE owned scratch
/// `Tensor`s drop back into MLX's allocator pool.
struct ClearResidencyOnDrop;

impl Drop for ClearResidencyOnDrop {
    fn drop(&mut self) {
        let _ = oxil_metal::qwen4_sync();
        oxil_metal::clear_transient_residency();
    }
}

/// Constructs a [`Qwen4LayerCacheDesc`] for a `GatedDeltaNet` (+ optional `PLE`) layer.
pub(super) const fn gdn_cache_desc(
    state: RawBuf,
    conv: RawBuf,
    has_state: bool,
    ple_buf: u64,
    ple_off: u64,
) -> Qwen4LayerCacheDesc {
    Qwen4LayerCacheDesc {
        gdn_state_buf: state.mtl_buf,
        gdn_state_off: state.offset,
        gdn_conv_buf: conv.mtl_buf,
        gdn_conv_off: conv.offset,
        gdn_has_state: has_state,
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
    }
}

/// Cached per-layer detached Direct Metal descriptors valid for the lifetime of one decode loop.
pub(super) struct CachedDirectQwen4 {
    pub(super) model_uid: u64,
    pub(super) act_is_f16: bool,
    pub(super) descs: Vec<Qwen4LayerCacheDesc>,
    pub(super) pooled_caps: Vec<usize>,
    pub(super) quest_active: Vec<bool>,
}

impl CachedDirectQwen4 {
    /// Refreshes scalar offset metadata in `O(n_layers)` pure Rust integer checks (`< 1 us`).
    /// Returns `false` if any KV/pooled/Quest capacity or mode boundary requires full re-preparation.
    pub(super) fn try_refresh(
        &mut self,
        model_uid: u64,
        act_is_f16: bool,
        layers: &[Qwen4DecoderLayer],
        cache: &Qwen4Cache,
        seq_len: usize,
        has_fork: bool,
    ) -> bool {
        if self.model_uid != model_uid
            || self.act_is_f16 != act_is_f16
            || self.descs.len() != layers.len()
            || cache.layers.len() != layers.len()
        {
            return false;
        }
        for (li, ((layer, slot), desc)) in layers
            .iter()
            .zip(cache.layers.iter())
            .zip(self.descs.iter_mut())
            .enumerate()
        {
            match (&layer.attn_branch, slot) {
                (AttentionBranch::Gdn(_), LayerCache::Gdn(gc)) => {
                    desc.gdn_has_state = gc.recurrent_state.is_some();
                }
                (AttentionBranch::Full(fa), LayerCache::Attention(ac)) => {
                    let is_tq4 = ac.kv_mode == KvQuantMode::TurboQuant4;
                    if desc.kv_is_tq4 != is_tq4 {
                        return false;
                    }
                    let kv_cap = usize::try_from(desc.kv_cap).unwrap_or(0);
                    if ac.offset + seq_len > kv_cap {
                        return false;
                    }
                    let cr = fa.indexer.compress_ratio;
                    let min_blks =
                        ac.pooled_blocks + ((ac.raw_index_tail_len + seq_len) / cr).max(4);
                    if min_blks > self.pooled_caps[li] {
                        return false;
                    }
                    let eff_blks = if has_fork {
                        ac.pooled_blocks
                    } else {
                        ac.pooled_blocks + (ac.raw_index_tail_len + seq_len) / cr
                    };
                    let force_exact = ac.qsa_quest_pages_override == Some(0);
                    let (page_topk, direct_limit) = match ac.qsa_quest_pages_override {
                        Some(k) if k > 0 => (k, k.saturating_mul(QUEST_PAGE_BLOCKS)),
                        _ if eff_blks <= QUEST_MID_BLOCKS_LIMIT => {
                            (QUEST_MID_PAGE_TOPK, QUEST_EXACT_DIRECT_LIMIT)
                        }
                        _ => (QUEST_LARGE_PAGE_TOPK, QUEST_MID_BLOCKS_LIMIT),
                    };
                    let use_quest = !force_exact
                        && eff_blks > direct_limit
                        && fa.indexer.block_topk <= page_topk.saturating_mul(QUEST_PAGE_BLOCKS);
                    if use_quest != self.quest_active[li] {
                        return false;
                    }
                    if use_quest && ac.pooled_blocks / QUEST_PAGE_BLOCKS > ac.quest_pages {
                        return false;
                    }
                    let Ok(off_i32) = i32::try_from(ac.offset) else {
                        return false;
                    };
                    desc.kv_offset = u32::try_from(ac.offset).unwrap_or(0);
                    desc.rope_offset = (off_i32 + ac.mrope_position_delta).max(0);
                    desc.raw_tail_len = u32::try_from(ac.raw_index_tail_len).unwrap_or(0);
                    desc.pooled_blocks = u32::try_from(ac.pooled_blocks).unwrap_or(0);
                    if use_quest && desc.quest_buf != 0 {
                        desc.quest_pages = u32::try_from(ac.quest_pages).unwrap_or(0);
                        desc.quest_page_topk = u32::try_from(page_topk.min(1024)).unwrap_or(0);
                    }
                }
                _ => return false,
            }
        }
        true
    }
}

/// Cached detached `DFlashKvRing` Metal handles valid for the lifetime of one decode loop.
#[derive(Clone)]
pub(super) struct CachedDirectRing {
    pub(super) k_bufs: Vec<u64>,
    pub(super) k_offs: Vec<u64>,
    pub(super) v_bufs: Vec<u64>,
    pub(super) v_offs: Vec<u64>,
    pub(super) ring_is_f16: bool,
    pub(super) max_ctx: usize,
    pub(super) writable: bool,
}

impl CachedDirectRing {
    pub(super) fn matches(&self, ring: &DFlashKvRing, n_layers: usize, n_ctx: usize) -> bool {
        self.k_bufs.len() == n_layers
            && ring.layers.len() == n_layers
            && self.max_ctx == ring.max_ctx_tokens
            && (n_ctx == 0
                || (self.writable
                    && ring.max_ctx_tokens > 0
                    && ring.write_head < ring.max_ctx_tokens))
    }
}

/// Reusable contiguous `[1, cap, HC*H]` slab receiving kept MTP hiddens straight from GPU commit.
struct MtpHiddenSlab {
    tensor: Tensor,
    raw: RawBuf,
    is_f16: bool,
    len: usize,
    cap: usize,
    hc_width: usize,
}

impl MtpHiddenSlab {
    fn next_slot_raw(&self) -> RawBuf {
        let byte_off = (self.len as u64) * (self.hc_width as u64) * 2u64;
        RawBuf {
            mtl_buf: self.raw.mtl_buf,
            offset: self.raw.offset + byte_off,
        }
    }
}

/// Loop-scoped owner of reusable Direct Metal scratch slabs and cached handle descriptors.
pub(super) struct DecodeScratchGuard {
    /// MUST stay FIRST: Rust drops fields in declaration order, so Metal 4 residency sets clear
    /// and any in-flight commit CB drains BEFORE `taps_buf` / `mtp_slab` return to MLX's pool.
    _residency_guard: ClearResidencyOnDrop,
    taps_buf: Option<(Tensor, RawBuf, bool, usize)>,
    mtp_slab: Option<MtpHiddenSlab>,
    pub(super) qwen4_caches: Option<CachedDirectQwen4>,
    pub(super) dflash_ring: Option<CachedDirectRing>,
}

impl DecodeScratchGuard {
    pub(super) const fn new() -> Self {
        Self {
            _residency_guard: ClearResidencyOnDrop,
            taps_buf: None,
            mtp_slab: None,
            qwen4_caches: None,
            dflash_ring: None,
        }
    }

    pub(super) fn invalidate_qwen4(&mut self) {
        if self.qwen4_caches.take().is_some() {
            let _ = oxil_metal::qwen4_sync();
            oxil_metal::clear_transient_residency();
        }
    }

    pub(super) fn invalidate_dflash_ring(&mut self) {
        if self.dflash_ring.take().is_some() {
            let _ = oxil_metal::qwen4_sync();
            oxil_metal::clear_transient_residency();
        }
    }

    pub(super) fn invalidate_all(&mut self) {
        let had_q4 = self.qwen4_caches.take().is_some();
        let had_df = self.dflash_ring.take().is_some();
        if had_q4 || had_df {
            let _ = oxil_metal::qwen4_sync();
            oxil_metal::clear_transient_residency();
        }
    }

    /// Ensures a persistent `[1, 16, tap_width]` scratch tensor exists for zero-alloc commit taps.
    pub(super) fn ensure_taps_buf(
        &mut self,
        backend: &MlxBackend,
        tap_width: usize,
        act_is_f16: bool,
    ) -> Result<(RawBuf, bool), ModelError> {
        if let Some((_, raw, is_f16, w)) = self.taps_buf.as_ref()
            && *is_f16 == act_is_f16
            && *w == tap_width
        {
            return Ok((*raw, *is_f16));
        }
        if self.taps_buf.is_some() {
            oxil_metal::qwen4_sync().map_err(|e| ModelError::InvalidShape(e.to_string()))?;
            oxil_metal::clear_transient_residency();
            self.taps_buf = None;
        }
        let t = backend.alloc_uninit_act(&[1, 16, to_i32(tap_width)?], act_is_f16)?;
        let info = backend.inspect_metal_buf(&t)?;
        let raw = info.raw;
        self.taps_buf = Some((t, raw, act_is_f16, tap_width));
        Ok((raw, act_is_f16))
    }

    /// Moves ownership of the persistent taps scratch out as an exact `[1, n_ctx, tap_width]`
    /// tensor (clearing residency first so MLX slicing NEVER aliases a future direct write!).
    pub(super) fn take_taps_exact_tensor(
        &mut self,
        backend: &MlxBackend,
        n_ctx: usize,
        tap_width_i32: i32,
    ) -> Result<Option<Tensor>, ModelError> {
        oxil_metal::qwen4_sync().map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        oxil_metal::clear_transient_residency();
        let Some((tensor, _, _, _)) = self.taps_buf.take() else {
            return Ok(None);
        };
        if tensor.shape().get(1).copied().unwrap_or(0) == n_ctx {
            Ok(Some(tensor))
        } else {
            Ok(Some(backend.slice(
                &tensor,
                &[0, 0, 0],
                &[1, to_i32(n_ctx)?, tap_width_i32],
            )?))
        }
    }

    /// Ensures the persistent `mtp_slab` has room for `keep` rows, detaching any filled slab into
    /// `flushed_hiddens` first (zero MLX slice aliasing!), and returns the raw destination slot.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_mtp_slot(
        &mut self,
        backend: &MlxBackend,
        keep: usize,
        max_cap: usize,
        hc_width: usize,
        act_is_f16: bool,
        flushed_hiddens: &mut Vec<Tensor>,
    ) -> Result<Option<RawBuf>, ModelError> {
        if keep == 0 || hc_width == 0 || !(hc_width * 2).is_multiple_of(16) {
            return Ok(None);
        }
        let needs_rotate = self.mtp_slab.as_ref().is_some_and(|s| {
            s.len + keep > s.cap || s.is_f16 != act_is_f16 || s.hc_width != hc_width
        });
        if needs_rotate {
            self.detach_mtp_slab_into(backend, flushed_hiddens)?;
        }
        if self.mtp_slab.is_none() {
            let cap = max_cap.max(keep).min(1_024);
            let t = backend.alloc_uninit_act(&[1, to_i32(cap)?, to_i32(hc_width)?], act_is_f16)?;
            let info = backend.inspect_metal_buf(&t)?;
            if !info.is_contiguous || !info.raw.offset.is_multiple_of(16) {
                return Ok(None);
            }
            self.mtp_slab = Some(MtpHiddenSlab {
                tensor: t,
                raw: info.raw,
                is_f16: act_is_f16,
                len: 0,
                cap,
                hc_width,
            });
        }
        Ok(self.mtp_slab.as_ref().map(MtpHiddenSlab::next_slot_raw))
    }

    pub(super) fn advance_mtp_slab(&mut self, keep: usize) {
        if let Some(slab) = self.mtp_slab.as_mut() {
            slab.len += keep;
        }
    }

    /// Detaches the active `mtp_slab` (draining async commit & clearing residency first) and pushes
    /// its populated `[1, len, HC*H]` prefix into `out_hiddens`.
    pub(super) fn detach_mtp_slab_into(
        &mut self,
        backend: &MlxBackend,
        out_hiddens: &mut Vec<Tensor>,
    ) -> Result<(), ModelError> {
        if self.mtp_slab.is_none() {
            return Ok(());
        }
        oxil_metal::qwen4_sync().map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        oxil_metal::clear_transient_residency();
        if let Some(slab) = self.mtp_slab.take()
            && slab.len > 0
        {
            let t = if slab.len == slab.cap {
                slab.tensor
            } else {
                let mut sliced = backend.slice(
                    &slab.tensor,
                    &[0, 0, 0],
                    &[1, to_i32(slab.len)?, to_i32(slab.hc_width)?],
                )?;
                // Detach into an exact `[1, slab.len, hc_width]` buffer while `slab.tensor`
                // still holds a ref so short turns never pin a 16 MiB slab inside `HotMtpState`.
                let _ = backend.ensure_mutable_metal_buf(&mut sliced)?;
                sliced
            };
            out_hiddens.push(t);
        }
        Ok(())
    }
}

impl Qwen4MoeModel {
    #[allow(clippy::too_many_lines)]
    pub(super) fn prepare_direct_caches(
        &self,
        backend: &MlxBackend,
        plan: &Qwen4PlanDesc,
        cache: &mut Qwen4Cache,
        seq_len: usize,
        has_fork: bool,
        mut cached_slot: Option<&mut Option<CachedDirectQwen4>>,
    ) -> Result<Option<(Vec<Qwen4LayerCacheDesc>, bool)>, ModelError> {
        if let Some(slot) = cached_slot.as_deref_mut()
            && let Some(cached) = slot.as_mut()
            && cached.try_refresh(
                self.model_uid,
                plan.act_is_f16,
                &self.layers,
                cache,
                seq_len,
                has_fork,
            )
        {
            return Ok(Some((cached.descs.clone(), true)));
        }
        // Drain any pending async Metal 3/4 commit CB before MLX inspects or grows target caches.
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
        let mut pooled_caps = vec![0usize; n_layers];
        let mut quest_active = vec![false; n_layers];
        let mut ev = backend.eval_batch();
        let mut need_eval = false;
        let mut cleared_res = false;
        let mut clear_res_once = || {
            if !cleared_res {
                oxil_metal::clear_transient_residency();
                cleared_res = true;
            }
        };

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
                        clear_res_once();
                        let grew = reserve_attention_cache_typed(
                            backend,
                            c,
                            &self.config,
                            needed,
                            act_f16,
                        )?;
                        if grew && c.offset > 0 {
                            c.eval_kv_buffers(backend)?;
                        }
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
                    let cur_pool_cap = c
                        .pooled_index_keys
                        .as_ref()
                        .and_then(|t| t.shape().get(2).copied())
                        .unwrap_or(0);
                    if pooled_wrong_dt || cur_pool_cap < min_blks {
                        clear_res_once();
                        let cap_b = crate::qwen4::cache::AttentionLayerCache::next_pooled_block_cap(
                            cur_pool_cap,
                            min_blks,
                        );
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
                        pooled_caps[li] = cap_b;
                    } else {
                        pooled_caps[li] = cur_pool_cap;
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
                        clear_res_once();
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
                    quest_active[li] = use_quest;
                    if use_quest && c.pooled_blocks / QUEST_PAGE_BLOCKS > c.quest_pages {
                        clear_res_once();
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
                    out.push(gdn_cache_desc(
                        st_info.raw,
                        cv_info.raw,
                        gdn_had_state[li],
                        ple_buf,
                        ple_off,
                    ));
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
        if let Some(slot) = cached_slot {
            *slot = Some(CachedDirectQwen4 {
                model_uid: self.model_uid,
                act_is_f16: act_f16,
                descs: out.clone(),
                pooled_caps,
                quest_active,
            });
        }
        Ok(Some((out, false)))
    }
}
