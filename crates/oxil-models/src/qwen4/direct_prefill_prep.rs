//! Cache preparation, batched CoW detach, PLE lookup, and zero-copy HYPIC capture allocation
//! for Pure Direct Metal 3/4 `Qwen4-35B-A3B` chunked prefill.

use oxil_backend::oxil_metal::{
    self, Qwen4LayerCacheDesc, Qwen4PlanDesc, Qwen4PrefillCapDesc, RawBuf,
};
use oxil_backend::{MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::cache::{AttentionLayerCache, LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::{KvQuantMode, reserve_attention_cache_typed, to_i32};
use crate::qwen4::direct_scratch::gdn_cache_desc;
use crate::qwen4::direct_target::alloc_zeros_act;
use crate::qwen4::qsa_indexer::{
    QUEST_EXACT_DIRECT_LIMIT, QUEST_LARGE_PAGE_TOPK, QUEST_MID_BLOCKS_LIMIT, QUEST_MID_PAGE_TOPK,
    QUEST_PAGE_BLOCKS,
};
use crate::qwen4::{AttentionBranch, CaptureOptions, Qwen4MoeModel};

pub(super) enum PlePrefillInput {
    None,
    Inline(Vec<u16>, bool),
    Tensor {
        _owner: Tensor,
        raw: RawBuf,
        is_f16: bool,
    },
}

impl PlePrefillInput {
    #[allow(clippy::type_complexity)]
    pub(super) fn as_args(&self) -> (Option<(RawBuf, bool)>, Option<(&[u16], bool)>) {
        match self {
            Self::None => (None, None),
            Self::Inline(v, f16) => (None, Some((v.as_slice(), *f16))),
            Self::Tensor { raw, is_f16, .. } => (Some((*raw, *is_f16)), None),
        }
    }
}

pub(super) struct PreparedPrefillCaches {
    pub(super) descs: Vec<Qwen4LayerCacheDesc>,
    pub(super) quest_written: Vec<bool>,
    pub(super) gdn_s_starts: Vec<Option<Tensor>>,
}

pub(super) type GdnCapTensors = (Tensor, Tensor, Tensor, Option<Tensor>);

pub(super) struct AllocCaptureBufs {
    pub(super) descs: Vec<Qwen4PrefillCapDesc>,
    pub(super) qsa_raw: Vec<Option<(Tensor, Tensor, Tensor)>>,
    pub(super) gdn_raw: Vec<Option<GdnCapTensors>>,
}

fn grow_axis_act(
    backend: &MlxBackend,
    old: Option<Tensor>,
    valid_len: usize,
    shape: &[i32],
    copy_end: &[i32],
    act_f16: bool,
) -> Result<Tensor, ModelError> {
    let fresh = alloc_zeros_act(backend, shape, act_f16)?;
    if let Some(prev_buf) = old
        && valid_len > 0
    {
        let start = vec![0i32; shape.len()];
        let prev = backend.slice(&prev_buf, &start, copy_end)?;
        return Ok(backend.slice_update_inplace(fresh, &prev, &start, copy_end)?);
    }
    Ok(fresh)
}

fn dtype_mismatch(backend: &MlxBackend, t: Option<&Tensor>, act_dt: u32) -> bool {
    t.is_some_and(|x| {
        backend
            .inspect_metal_buf(x)
            .is_ok_and(|i| i.dtype != act_dt)
    })
}

#[allow(clippy::too_many_arguments)]
const fn qsa_cache_desc(
    kv_is_tq4: bool,
    kv_cap: u32,
    kv_offset: u32,
    rope_offset: i32,
    km: RawBuf,
    ks: RawBuf,
    vm: RawBuf,
    vs: RawBuf,
    tail: RawBuf,
    raw_tail_len: u32,
    pool: RawBuf,
    pooled_blocks: u32,
    quest_buf: u64,
    quest_off: u64,
    quest_pages: u32,
    quest_page_topk: u32,
) -> Qwen4LayerCacheDesc {
    Qwen4LayerCacheDesc {
        gdn_state_buf: 0,
        gdn_state_off: 0,
        gdn_conv_buf: 0,
        gdn_conv_off: 0,
        gdn_has_state: false,
        ple_conv_buf: 0,
        ple_conv_off: 0,
        kv_is_tq4,
        kv_cap,
        kv_offset,
        rope_offset,
        k_main_buf: km.mtl_buf,
        k_main_off: km.offset,
        k_sc_buf: ks.mtl_buf,
        k_sc_off: ks.offset,
        v_main_buf: vm.mtl_buf,
        v_main_off: vm.offset,
        v_sc_buf: vs.mtl_buf,
        v_sc_off: vs.offset,
        raw_tail_buf: tail.mtl_buf,
        raw_tail_off: tail.offset,
        raw_tail_len,
        pooled_buf: pool.mtl_buf,
        pooled_off: pool.offset,
        pooled_blocks,
        quest_buf,
        quest_off,
        quest_pages,
        quest_page_blocks: 16,
        quest_page_topk,
    }
}

fn quest_topk_for(c: &AttentionLayerCache, eff_blks: usize, block_topk: usize) -> u32 {
    if c.qsa_quest_pages_override == Some(0) {
        return 0;
    }
    let (page_topk, direct_limit) = match c.qsa_quest_pages_override {
        Some(k) if k > 0 => (k, k.saturating_mul(QUEST_PAGE_BLOCKS)),
        _ if eff_blks <= QUEST_MID_BLOCKS_LIMIT => (QUEST_MID_PAGE_TOPK, QUEST_EXACT_DIRECT_LIMIT),
        _ => (QUEST_LARGE_PAGE_TOPK, QUEST_MID_BLOCKS_LIMIT),
    };
    if eff_blks > direct_limit
        && block_topk <= page_topk.saturating_mul(QUEST_PAGE_BLOCKS)
        && page_topk <= 1024
    {
        u32::try_from(page_topk).unwrap_or(0)
    } else {
        0
    }
}

pub(super) fn alloc_opt_act(
    backend: &MlxBackend,
    enabled: bool,
    shape: &[i32],
    act_is_f16: bool,
) -> Result<(Option<Tensor>, Option<RawBuf>), ModelError> {
    if !enabled {
        return Ok((None, None));
    }
    let t = backend.alloc_uninit_act(shape, act_is_f16)?;
    let r = backend.inspect_metal_buf(&t)?.raw;
    Ok((Some(t), Some(r)))
}

impl Qwen4MoeModel {
    pub(super) fn lookup_ple_prefill(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &Qwen4Cache,
    ) -> Result<Option<PlePrefillInput>, ModelError> {
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter()) {
            if let (Some(ple), LayerCache::Gdn(gc)) = (&layer.ple, slot) {
                // Empty `parents = &[]` selects unbounded linear chain `0 -> 1 -> ... -> M-1`.
                if let Some((inline, is_f16)) =
                    ple.lookup_embeddings_inline_direct(backend, tokens, &[], gc)?
                {
                    return Ok(Some(PlePrefillInput::Inline(inline, is_f16)));
                }
                let emb = ple.lookup_embeddings_for_direct(backend, tokens, &[], gc)?;
                let info = backend.inspect_metal_buf(&emb)?;
                if !info.is_contiguous
                    || !info.raw.offset.is_multiple_of(16)
                    || (info.dtype != 0 && info.dtype != 1)
                {
                    return Ok(None);
                }
                return Ok(Some(PlePrefillInput::Tensor {
                    _owner: emb,
                    raw: info.raw,
                    is_f16: info.dtype == 1,
                }));
            }
        }
        Ok(Some(PlePrefillInput::None))
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn prepare_direct_prefill_caches(
        &self,
        backend: &MlxBackend,
        plan: &Qwen4PlanDesc,
        cache: &mut Qwen4Cache,
        add_len: usize,
        capture_gdn: bool,
    ) -> Result<Option<PreparedPrefillCaches>, ModelError> {
        oxil_metal::qwen4_sync().map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        let act_f16 = plan.act_is_f16;
        let act_dt = u32::from(act_f16);
        if !self.validate_caches_readonly(backend, cache, act_dt)? {
            return Ok(None);
        }
        let n_layers = self.layers.len();
        let (mut gdn_had_state, mut quest_want_write) =
            (vec![false; n_layers], vec![false; n_layers]);
        let (mut gdn_s_starts, mut quest_page_topks) = (vec![None; n_layers], vec![0u32; n_layers]);
        let (mut ev, mut need_eval, mut cleared_res) = (backend.eval_batch(), false, false);
        let mut clear_res_once = || {
            if !cleared_res {
                oxil_metal::clear_transient_residency();
                cleared_res = true;
            }
        };

        // Pass 1: allocate/grow KV, pooled QSA, raw tail, Quest bounds; clone `s_start` before CoW detach.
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
                    if capture_gdn {
                        gdn_s_starts[li].clone_from(&c.recurrent_state);
                    }
                    if c.conv_state.is_none() {
                        let cdim = (2 * g.num_k_heads + g.num_v_heads) * g.head_k_dim;
                        let z = alloc_zeros_act(backend, &[1, 3, to_i32(cdim)?], act_f16)?;
                        ev.push(&z);
                        need_eval = true;
                        c.conv_state = Some(z);
                    }
                    if let Some(ple) = layer.ple.as_ref()
                        && c.ple_conv_state.is_none()
                    {
                        let hc_h = self.config.hc_count * self.config.hidden_size;
                        let z = alloc_zeros_act(
                            backend,
                            &[1, to_i32(ple.short_conv_state_len)?, to_i32(hc_h)?],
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
                    let needed = c.offset + add_len;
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
                    if cur_cap < needed
                        || (!is_tq4
                            && c.offset == 0
                            && dtype_mismatch(backend, c.keys.as_ref(), act_dt))
                    {
                        clear_res_once();
                        if reserve_attention_cache_typed(backend, c, &self.config, needed, act_f16)?
                            && c.offset > 0
                        {
                            c.eval_kv_buffers(backend)?;
                        }
                    }
                    let (cr, idx_dim) = (fa.indexer.compress_ratio, fa.indexer.head_dim);
                    let eff_blks = c.pooled_blocks + (c.raw_index_tail_len + add_len) / cr;
                    let min_blks = eff_blks.max(c.pooled_blocks + 4);
                    let cur_p = c
                        .pooled_index_keys
                        .as_ref()
                        .and_then(|t| t.shape().get(2).copied())
                        .unwrap_or(0);
                    if cur_p < min_blks
                        || (c.pooled_blocks == 0
                            && dtype_mismatch(backend, c.pooled_index_keys.as_ref(), act_dt))
                    {
                        clear_res_once();
                        let cap_b = AttentionLayerCache::next_pooled_block_cap(cur_p, min_blks);
                        let (d_i, pb_i) = (to_i32(idx_dim)?, to_i32(c.pooled_blocks)?);
                        let next = grow_axis_act(
                            backend,
                            c.pooled_index_keys.take(),
                            c.pooled_blocks,
                            &[1, 1, to_i32(cap_b)?, d_i],
                            &[1, 1, pb_i, d_i],
                            act_f16,
                        )?;
                        ev.push(&next);
                        need_eval = true;
                        c.pooled_index_keys = Some(next);
                    }
                    let cur_t = c
                        .raw_index_tail
                        .as_ref()
                        .and_then(|t| t.shape().get(1).copied())
                        .unwrap_or(0);
                    if cur_t < cr
                        || (c.raw_index_tail_len == 0
                            && dtype_mismatch(backend, c.raw_index_tail.as_ref(), act_dt))
                    {
                        clear_res_once();
                        let (d_i, tl_i) = (to_i32(idx_dim)?, to_i32(c.raw_index_tail_len)?);
                        let next = grow_axis_act(
                            backend,
                            c.raw_index_tail.take(),
                            c.raw_index_tail_len,
                            &[1, to_i32(cr)?, d_i],
                            &[1, tl_i, d_i],
                            act_f16,
                        )?;
                        ev.push(&next);
                        need_eval = true;
                        c.raw_index_tail = Some(next);
                    }
                    let need_pages = eff_blks / QUEST_PAGE_BLOCKS;
                    if need_pages > 0 {
                        let bdim = to_i32(idx_dim * 2 + 32)?;
                        let cur_quest_cap = c
                            .quest_bounds
                            .as_ref()
                            .and_then(|t| t.shape().get(2).copied())
                            .unwrap_or(0);
                        if cur_quest_cap < need_pages
                            || (c.quest_pages == 0
                                && dtype_mismatch(backend, c.quest_bounds.as_ref(), act_dt))
                        {
                            clear_res_once();
                            let cap_p = need_pages
                                .max(cur_quest_cap.saturating_add(64))
                                .next_multiple_of(64);
                            let next = grow_axis_act(
                                backend,
                                c.quest_bounds.take(),
                                c.quest_pages,
                                &[1, 1, to_i32(cap_p)?, bdim],
                                &[1, 1, to_i32(c.quest_pages)?, bdim],
                                act_f16,
                            )?;
                            ev.push(&next);
                            need_eval = true;
                            c.quest_bounds = Some(next);
                        }
                        quest_want_write[li] = c.quest_bounds.is_some();
                        quest_page_topks[li] = quest_topk_for(c, eff_blks, fa.indexer.block_topk);
                    }
                }
                _ => return Ok(None),
            }
        }
        if need_eval {
            ev.eval()?;
        }

        // Pass 2: batched CoW detach across ALL mutable cache slabs in ONE Metal blit CB.
        let mut mut_refs: Vec<&mut Tensor> = Vec::with_capacity(n_layers * 5);
        for (li, (layer, slot)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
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
                        mut_refs.extend([
                            &mut kt.codes,
                            &mut kt.scales,
                            &mut vt.codes,
                            &mut vt.scales,
                        ]);
                    } else {
                        let (Some(k), Some(v)) = (c.keys.as_mut(), c.values.as_mut()) else {
                            return Ok(None);
                        };
                        mut_refs.extend([k, v]);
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
                    if quest_want_write[li]
                        && let Some(qb) = c.quest_bounds.as_mut()
                    {
                        mut_refs.push(qb);
                    }
                }
                _ => return Ok(None),
            }
        }
        let infos = backend.ensure_mutable_metal_buf_batch(&mut mut_refs)?;

        // Pass 3: assemble per-layer descriptors.
        let (mut descs, mut ci) = (Vec::with_capacity(n_layers), 0usize);
        for (li, (layer, slot)) in self.layers.iter().zip(cache.layers.iter()).enumerate() {
            match (&layer.attn_branch, slot) {
                (AttentionBranch::Gdn(_), LayerCache::Gdn(_)) => {
                    let (st_i, cv_i) = (infos[ci], infos[ci + 1]);
                    ci += 2;
                    if st_i.dtype != 2 || cv_i.dtype != act_dt {
                        return Ok(None);
                    }
                    let (pb, po) = if layer.ple.is_some() {
                        let pi = infos[ci];
                        ci += 1;
                        if pi.dtype != act_dt {
                            return Ok(None);
                        }
                        (pi.raw.mtl_buf, pi.raw.offset)
                    } else {
                        (0, 0)
                    };
                    descs.push(gdn_cache_desc(
                        st_i.raw,
                        cv_i.raw,
                        gdn_had_state[li],
                        pb,
                        po,
                    ));
                }
                (AttentionBranch::Full(_), LayerCache::Attention(c)) => {
                    let is_tq4 = c.kv_mode == KvQuantMode::TurboQuant4;
                    let (kv_cap, km, ks, vm, vs) = if is_tq4 {
                        let (kc, ksc, vc, vsc) =
                            (infos[ci], infos[ci + 1], infos[ci + 2], infos[ci + 3]);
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
                        let (ki, vi) = (infos[ci], infos[ci + 1]);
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
                    let (ti, pi) = (infos[ci], infos[ci + 1]);
                    ci += 2;
                    if ti.dtype != act_dt || pi.dtype != act_dt {
                        return Ok(None);
                    }
                    let (qb, qo) = if quest_want_write[li] && c.quest_bounds.is_some() {
                        let qi = infos[ci];
                        ci += 1;
                        if qi.is_contiguous && qi.dtype == act_dt {
                            (qi.raw.mtl_buf, qi.raw.offset)
                        } else {
                            quest_want_write[li] = false;
                            (0, 0)
                        }
                    } else {
                        (0, 0)
                    };
                    descs.push(qsa_cache_desc(
                        is_tq4,
                        u32::try_from(kv_cap).unwrap_or(0),
                        u32::try_from(c.offset).unwrap_or(0),
                        (to_i32(c.offset)? + c.mrope_position_delta).max(0),
                        km,
                        ks,
                        vm,
                        vs,
                        ti.raw,
                        u32::try_from(c.raw_index_tail_len).unwrap_or(0),
                        pi.raw,
                        u32::try_from(c.pooled_blocks).unwrap_or(0),
                        qb,
                        qo,
                        u32::try_from(c.quest_pages).unwrap_or(0),
                        quest_page_topks[li],
                    ));
                }
                _ => return Ok(None),
            }
        }
        Ok(Some(PreparedPrefillCaches {
            descs,
            quest_written: quest_want_write,
            gdn_s_starts,
        }))
    }

    pub(super) fn commit_direct_prefill_metadata(
        &self,
        cache: &mut Qwen4Cache,
        tokens: &[TokenId],
        quest_written: &[bool],
    ) {
        let keep = tokens.len();
        let lin_idx: Vec<usize> = (0..keep).collect();
        for (li, (layer, slot)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            match (&layer.attn_branch, slot) {
                (AttentionBranch::Gdn(_), LayerCache::Gdn(gc)) => {
                    if let Some(ple) = layer.ple.as_ref() {
                        ple.advance_history_on_commit(gc, tokens, &lin_idx);
                    }
                }
                (AttentionBranch::Full(fa), LayerCache::Attention(ac)) => {
                    let cr = fa.indexer.compress_ratio;
                    let total = ac.raw_index_tail_len + keep;
                    ac.offset += keep;
                    ac.raw_index_len += keep;
                    ac.pooled_blocks += total / cr;
                    ac.raw_index_tail_len = total % cr;
                    if quest_written.get(li).copied().unwrap_or(false) {
                        ac.quest_pages = ac.quest_pages.max(ac.pooled_blocks / QUEST_PAGE_BLOCKS);
                    }
                }
                _ => {}
            }
        }
    }

    pub(super) fn alloc_capture_buffers(
        &self,
        backend: &MlxBackend,
        m: usize,
        act_is_f16: bool,
        capture_qsa: bool,
        cap_opts: CaptureOptions,
    ) -> Result<AllocCaptureBufs, ModelError> {
        let n = self.layers.len();
        let (mut descs, mut qsa_raw, mut gdn_raw) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let m_i = to_i32(m)?;
        let want_seam =
            cap_opts.capture_gdn && cap_opts.seam_tokens > 0 && m > cap_opts.seam_tokens;
        for layer in &self.layers {
            match &layer.attn_branch {
                AttentionBranch::Full(fa) if capture_qsa => {
                    let (nkv, d, didx) = (
                        to_i32(fa.num_kv_heads)?,
                        to_i32(fa.head_dim)?,
                        to_i32(fa.indexer.head_dim)?,
                    );
                    let (k_pre, v_cap, rk) = (
                        backend.alloc_uninit_act(&[1, nkv, m_i, d], act_is_f16)?,
                        backend.alloc_uninit_act(&[1, nkv, m_i, d], act_is_f16)?,
                        backend.alloc_uninit_act(&[1, m_i, didx], act_is_f16)?,
                    );
                    let (ki, vi, ri) = (
                        backend.inspect_metal_buf(&k_pre)?.raw,
                        backend.inspect_metal_buf(&v_cap)?.raw,
                        backend.inspect_metal_buf(&rk)?.raw,
                    );
                    descs.push(Qwen4PrefillCapDesc {
                        pre_rope_k_buf: ki.mtl_buf,
                        pre_rope_k_off: ki.offset,
                        v_buf: vi.mtl_buf,
                        v_off: vi.offset,
                        raw_k_idx_buf: ri.mtl_buf,
                        raw_k_idx_off: ri.offset,
                        ..Qwen4PrefillCapDesc::default()
                    });
                    qsa_raw.push(Some((k_pre, v_cap, rk)));
                    gdn_raw.push(None);
                }
                AttentionBranch::Gdn(g) if cap_opts.capture_gdn => {
                    let (hk, hv, dk) = (
                        to_i32(g.num_k_heads)?,
                        to_i32(g.num_v_heads)?,
                        to_i32(g.head_k_dim)?,
                    );
                    let (k_norm, g_dec, beta) = (
                        backend.alloc_uninit_act(&[1, m_i, hk, dk], act_is_f16)?,
                        backend.alloc_uninit_typed(&[1, m_i, hv], 2)?,
                        backend.alloc_uninit_act(&[1, m_i, hv], act_is_f16)?,
                    );
                    let s_seam = want_seam
                        .then(|| backend.alloc_uninit_typed(&[1, hv, dk, dk], 2))
                        .transpose()?;
                    let (ki, gi, bi) = (
                        backend.inspect_metal_buf(&k_norm)?.raw,
                        backend.inspect_metal_buf(&g_dec)?.raw,
                        backend.inspect_metal_buf(&beta)?.raw,
                    );
                    let (sb, so) = s_seam.as_ref().map_or(Ok((0, 0)), |t| {
                        backend
                            .inspect_metal_buf(t)
                            .map(|i| (i.raw.mtl_buf, i.raw.offset))
                    })?;
                    descs.push(Qwen4PrefillCapDesc {
                        k_norm_buf: ki.mtl_buf,
                        k_norm_off: ki.offset,
                        g_decay_buf: gi.mtl_buf,
                        g_decay_off: gi.offset,
                        beta_buf: bi.mtl_buf,
                        beta_off: bi.offset,
                        s_seam_buf: sb,
                        s_seam_off: so,
                        ..Qwen4PrefillCapDesc::default()
                    });
                    qsa_raw.push(None);
                    gdn_raw.push(Some((k_norm, g_dec, beta, s_seam)));
                }
                _ => {
                    descs.push(Qwen4PrefillCapDesc::default());
                    qsa_raw.push(None);
                    gdn_raw.push(None);
                }
            }
        }
        Ok(AllocCaptureBufs {
            descs,
            qsa_raw,
            gdn_raw,
        })
    }
}
