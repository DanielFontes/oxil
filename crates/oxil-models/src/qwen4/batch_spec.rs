//! Batched multi-lane speculative decode (`B = 2..32`, `sum(L_b) <= 32`) & zero-readback GPU
//! exact sampling wrappers for [`Qwen4MoeModel`] + [`DFlash2DraftModel`].

use oxil_backend::oxil_metal::ffi_sampling::{
    self, DFlashBatchLaneDesc, GpuSampleEvalOut, GpuSampleRowDescFfi, Qwen4BatchCommitLaneDesc,
    Qwen4BatchSpecLaneDesc,
};
use oxil_backend::oxil_metal::{Qwen4LayerCacheDesc, Qwen4PlanDesc, RawBuf};
use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::to_i32;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::{DFlashKvRing, DFlashTapMode};
use crate::qwen4::dflash_direct::prefer_metal4_queue;
use crate::qwen4::dflash_selector::walk_lattice;
use crate::qwen4::hypic_probe::concat_axis;

/// Packed verify row ceiling respecting `qwen4_moe_common.hpp` 256-slot MoE invariant.
pub const QWEN4_BATCH_SPEC_MAX_ROWS: usize = 32;
/// Minimum EMA accepted tokens per step before throttling a lane back to `L_b = 1`.
pub const BATCH_SPEC_MIN_ACCEPT_EMA: f32 = 1.25;

/// Per-lane input to [`plan_qwen4_batch_spec_lens`].
#[derive(Debug, Clone, Copy)]
pub struct BatchSpecLaneBudgetInput {
    /// Whether this lane is eligible for speculative verification.
    pub eligible: bool,
    /// Exponential moving average of accepted tokens per step.
    pub accept_ema: f32,
    /// Remaining output token budget (`max_tokens - completion_tokens`).
    pub remaining_tokens: usize,
}

/// Adaptive per-lane verification width planner for Qwen4 batched speculative decode (`sum(L_b) <= 32`).
#[must_use]
pub fn plan_qwen4_batch_spec_lens(
    lanes: &[BatchSpecLaneBudgetInput],
    max_dflash_block: usize,
) -> Vec<usize> {
    let b = lanes.len();
    if b == 0 {
        return Vec::new();
    }
    let max_blk = max_dflash_block.clamp(1, 16);
    if max_blk <= 1 || b > QWEN4_BATCH_SPEC_MAX_ROWS {
        return vec![1; b];
    }
    let base_cap = match b {
        1..=2 => 16.min(max_blk),
        3..=4 => 8.min(max_blk),
        5..=8 => 4.min(max_blk),
        9..=16 => 2.min(max_blk),
        _ => 1,
    };
    let min_ema = match b {
        1..=2 => BATCH_SPEC_MIN_ACCEPT_EMA,
        3..=4 => 1.85,
        _ => 2.20,
    };
    let mut lens = vec![1usize; b];
    if b <= 16 {
        for (i, ln) in lanes.iter().enumerate() {
            if ln.eligible && ln.remaining_tokens > 1 && ln.accept_ema >= min_ema {
                let eff_cap = if (3..=4).contains(&b) && ln.accept_ema < 2.6 {
                    base_cap.min(4)
                } else {
                    base_cap
                };
                lens[i] = eff_cap.min(ln.remaining_tokens).max(1);
            }
        }
    } else {
        let extra = QWEN4_BATCH_SPEC_MAX_ROWS.saturating_sub(b);
        let mut ranked: Vec<(usize, f32)> = lanes
            .iter()
            .enumerate()
            .filter(|(_, ln)| ln.eligible && ln.remaining_tokens > 1 && ln.accept_ema >= min_ema)
            .map(|(i, ln)| (i, ln.accept_ema))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (idx, _) in ranked.into_iter().take(extra) {
            lens[idx] = 2.min(max_blk).min(lanes[idx].remaining_tokens).max(1);
        }
    }
    let mut total: usize = lens.iter().sum();
    if total > QWEN4_BATCH_SPEC_MAX_ROWS {
        let mut order: Vec<usize> = (0..b).collect();
        order.sort_by(|&a, &b| {
            lanes[a]
                .accept_ema
                .total_cmp(&lanes[b].accept_ema)
                .then_with(|| b.cmp(&a))
        });
        for idx in order {
            if total <= QWEN4_BATCH_SPEC_MAX_ROWS {
                break;
            }
            let cut = lens[idx]
                .saturating_sub(1)
                .min(total - QWEN4_BATCH_SPEC_MAX_ROWS);
            lens[idx] -= cut;
            total -= cut;
        }
    }
    lens
}

/// Per-lane input for [`Qwen4MoeModel::forward_batch_spec_direct`].
pub struct Qwen4BatchSpecLaneInput<'a> {
    /// Stable monotonic stream ID for Metal 4 `OxilBatchResidency` caching.
    pub stream_id: u64,
    /// Draft tokens `[anchor, d_1, ...]` (`1 <= len <= 16`).
    pub tokens: &'a [TokenId],
    /// Topological tree parents (`parents[0] == -1`, `0 <= parents[i] < i`).
    pub parents: &'a [i8],
    /// Mutable KV/GDN/PLE cache for this lane.
    pub cache: &'a mut Qwen4Cache,
}

/// Live verify snapshot returned by [`Qwen4MoeModel::forward_batch_spec_direct`].
pub struct Qwen4BatchSpecVerifyState {
    plan: Qwen4PlanDesc,
    caches_flat: Vec<Qwen4LayerCacheDesc>,
    stream_ids: Vec<u64>,
    lane_tokens: Vec<Vec<TokenId>>,
    lane_in_place: Vec<bool>,
    snap_gen: u64,
    /// GPU-sampled next tokens across all packed rows (`len == sum(L_b)`).
    pub tokens: Vec<TokenId>,
    /// Leviathan acceptance flags (`len == sum(L_b)`).
    pub accepted: Vec<bool>,
    /// Optional raw DFlash2 taps buffer (`(raw, is_f16)`) captured during verify.
    pub taps_raw: Option<(RawBuf, bool)>,
    /// Whether verify ran on native Metal 4 command queues.
    pub used_metal4: bool,
}

/// Per-lane commit specification for [`Qwen4MoeModel::commit_batch_spec_direct`].
pub struct Qwen4BatchCommitLaneInput<'a> {
    /// Stream ID matching the corresponding verify lane.
    pub stream_id: u64,
    /// Accepted lane-local token indices (`commit_indices[0] == 0`, strictly ascending).
    pub commit_indices: &'a [usize],
    /// Whether to gather this lane's kept DFlash2 taps into the packed output buffer.
    pub gather_taps: bool,
}

/// Output of [`Qwen4MoeModel::commit_batch_spec_direct`].
#[derive(Debug, Clone)]
pub struct Qwen4BatchCommitResult {
    /// Packed kept DFlash2 taps across all gathering lanes (`(raw, is_f16)`).
    pub taps_raw: Option<(RawBuf, bool)>,
    /// Starting row offset in `taps_raw` for each lane `b`.
    pub lane_taps_row_off: Vec<u32>,
    /// Total packed tap rows gathered across all lanes.
    pub total_taps_rows: u32,
}

/// Per-lane request for [`DFlash2DraftModel::propose_batch_direct`].
pub struct DFlashBatchLaneRequest<'a> {
    /// Stable stream ID matching `OxilBatchResidency`.
    pub stream_id: u64,
    /// Starting row offset of this lane's context taps inside `ctx_raw`.
    pub ctx_row_off: u32,
    /// Number of context tap rows to scatter into this lane's ring (`0..=16`).
    pub n_ctx: usize,
    /// Anchor token to draft from (`None` => scatter-only, no draft).
    pub anchor: Option<TokenId>,
    /// Desired draft block width (`2..=8` including anchor; `0` => scatter-only).
    pub block_size: usize,
    /// Sampling temperature for lattice walk (`0.0` => greedy).
    pub temperature: f32,
    /// Per-slot uniform draws (`len >= block_size.saturating_sub(1)` when `temperature > 0`).
    pub uniforms: &'a [f32],
}

/// Proposed linear speculative block for one active lane (`tokens[0] == anchor`).
#[derive(Debug, Clone)]
pub struct Qwen4BatchDraftBlock {
    /// Draft tokens `[anchor, d_1, ..., d_{K-1}]`.
    pub tokens: Vec<TokenId>,
    /// Linear chain parents `[-1, 0, 1, ..., K-2]`.
    pub parents: Vec<i8>,
}

enum PlePackUpfront {
    None,
    Inline(Vec<u16>, bool),
    Tensor {
        _owner: Tensor,
        raw: RawBuf,
        is_f16: bool,
    },
}

impl PlePackUpfront {
    fn raw_args(&self) -> (u64, u64, bool, &[u16]) {
        match self {
            Self::None => (0, 0, false, &[]),
            Self::Inline(v, f16) => (0, 0, *f16, v.as_slice()),
            Self::Tensor { raw, is_f16, .. } => (raw.mtl_buf, raw.offset, *is_f16, &[]),
        }
    }
}

impl Qwen4MoeModel {
    /// Executes lockstep `B=1..32` batch decode with zero-readback GPU exact sampling (`0 B` logits).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_sampled_direct(
        &self,
        backend: &MlxBackend,
        stream_ids: &[u64],
        tokens: &[TokenId],
        caches: &mut [&mut Qwen4Cache],
        sample_rows: &[GpuSampleRowDescFfi],
        penalty_words: &[u32],
        penalty_stride: u32,
        constraint_mask: &[u32],
        mask_words_per_row: u32,
    ) -> Result<Option<GpuSampleEvalOut>, ModelError> {
        let b = tokens.len();
        if b == 0
            || b > QWEN4_BATCH_SPEC_MAX_ROWS
            || stream_ids.len() != b
            || caches.len() != b
            || sample_rows.len() != b
        {
            return Ok(None);
        }
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };
        if tokens.iter().any(|t| t.0 >= plan.embed_tokens.out_features) {
            return Ok(None);
        }
        let lane_toks: Vec<Vec<TokenId>> = tokens.iter().map(|&t| vec![t]).collect();
        let lane_pars = vec![vec![-1i8]; b];
        let Some(ple_holder) =
            self.lookup_ple_packed_spec(backend, &lane_toks, &lane_pars, caches)?
        else {
            return Ok(None);
        };
        let Some(caches_flat) =
            self.prepare_direct_caches_spec(backend, &plan, caches, &vec![1; b])?
        else {
            return Ok(None);
        };
        let tok_u32: Vec<u32> = tokens.iter().map(|t| t.0).collect();
        let (ple_buf, ple_off, ple_f16, ple_inline) = ple_holder.raw_args();

        backend.sync_for_metal();
        let out = ffi_sampling::qwen4_forward_batch_sampled(
            &plan,
            stream_ids,
            &caches_flat,
            &tok_u32,
            ple_buf,
            ple_off,
            ple_f16,
            ple_inline,
            sample_rows,
            penalty_words,
            penalty_stride,
            constraint_mask,
            mask_words_per_row,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        drop(ple_holder);
        for (i, cache) in caches.iter_mut().enumerate() {
            self.commit_direct_metadata(cache, &[tokens[i]], &[0]);
        }
        Ok(Some(out))
    }

    /// Executes ragged `B=1..32` packed speculative verify (`sum(L_b) <= 32`) with fused GPU exact
    /// sampling + Leviathan acceptance and optional packed `DFlash2` taps capture.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_spec_direct(
        &self,
        backend: &MlxBackend,
        lanes: &mut [Qwen4BatchSpecLaneInput<'_>],
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
        sample_rows: &[GpuSampleRowDescFfi],
        penalty_words: &[u32],
        penalty_stride: u32,
        constraint_mask: &[u32],
        mask_words_per_row: u32,
    ) -> Result<Option<Qwen4BatchSpecVerifyState>, ModelError> {
        let b = lanes.len();
        let m_tot: usize = lanes.iter().map(|l| l.tokens.len()).sum();
        if b == 0
            || b > QWEN4_BATCH_SPEC_MAX_ROWS
            || m_tot == 0
            || m_tot > QWEN4_BATCH_SPEC_MAX_ROWS
            || sample_rows.len() != m_tot
        {
            return Ok(None);
        }
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };

        let (mut lane_descs, mut flat_toks, mut flat_parents) = (
            Vec::with_capacity(b),
            Vec::with_capacity(m_tot),
            Vec::with_capacity(m_tot),
        );
        let (mut lane_tokens_copy, mut lane_parents_copy) =
            (Vec::with_capacity(b), Vec::with_capacity(b));
        let (mut lane_lens, mut lane_in_place, mut stream_ids) = (
            Vec::with_capacity(b),
            Vec::with_capacity(b),
            Vec::with_capacity(b),
        );
        let mut row_off = 0u32;
        for ln in lanes.iter() {
            let l = ln.tokens.len();
            if l == 0
                || l > 16
                || ln.parents.len() != l
                || ln
                    .tokens
                    .iter()
                    .any(|t| t.0 >= plan.embed_tokens.out_features)
            {
                return Ok(None);
            }
            let l_u32 = u32::try_from(l).unwrap_or(1);
            lane_descs.push(Qwen4BatchSpecLaneDesc {
                stream_id: ln.stream_id,
                row_off,
                len: l_u32,
            });
            row_off += l_u32;
            flat_toks.extend(ln.tokens.iter().map(|t| t.0));
            flat_parents.extend_from_slice(ln.parents);
            lane_tokens_copy.push(ln.tokens.to_vec());
            lane_parents_copy.push(ln.parents.to_vec());
            lane_lens.push(l);
            lane_in_place.push(l == 1);
            stream_ids.push(ln.stream_id);
        }

        let mut cache_refs: Vec<&mut Qwen4Cache> =
            lanes.iter_mut().map(|l| &mut *l.cache).collect();
        let Some(ple_holder) = self.lookup_ple_packed_spec(
            backend,
            &lane_tokens_copy,
            &lane_parents_copy,
            &cache_refs,
        )?
        else {
            return Ok(None);
        };
        let Some(caches_flat) =
            self.prepare_direct_caches_spec(backend, &plan, &mut cache_refs, &lane_lens)?
        else {
            return Ok(None);
        };
        let tap_u32: Vec<u32> = tap_layers
            .iter()
            .map(|&l| u32::try_from(l).unwrap_or(0))
            .collect();
        let tap_mode_u32 = u32::from(matches!(tap_mode, DFlashTapMode::LayerOutputMean));
        let (ple_buf, ple_off, ple_f16, ple_inline) = ple_holder.raw_args();

        backend.sync_for_metal();
        let out = ffi_sampling::qwen4_forward_batch_spec(
            &plan,
            &lane_descs,
            &caches_flat,
            &flat_toks,
            &flat_parents,
            ple_buf,
            ple_off,
            ple_f16,
            ple_inline,
            &tap_u32,
            tap_mode_u32,
            sample_rows,
            penalty_words,
            penalty_stride,
            constraint_mask,
            mask_words_per_row,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        drop(ple_holder);

        for (i, cache) in cache_refs.iter_mut().enumerate() {
            if lane_in_place[i] {
                self.commit_direct_metadata(cache, &lane_tokens_copy[i], &[0]);
            }
        }
        let taps_raw = (out.taps_mtl_buf != 0).then_some((
            RawBuf {
                mtl_buf: out.taps_mtl_buf,
                offset: out.taps_offset,
            },
            out.taps_is_f16,
        ));
        Ok(Some(Qwen4BatchSpecVerifyState {
            plan,
            caches_flat,
            stream_ids,
            lane_tokens: lane_tokens_copy,
            lane_in_place,
            snap_gen: out.snap_gen,
            tokens: out.tokens.into_iter().map(TokenId).collect(),
            accepted: out.accepted.into_iter().map(|v| v != 0).collect(),
            taps_raw,
            used_metal4: out.used_metal4,
        }))
    }

    /// Commits accepted paths across all `B` lanes (`taps_m4` gathers kept taps first; `commit_m4`
    /// runs all GDN/QSA/PLE state commits concurrently in the background when `sync_wait == false`).
    #[allow(clippy::needless_pass_by_value)]
    pub fn commit_batch_spec_direct(
        &self,
        state: Qwen4BatchSpecVerifyState,
        caches: &mut [&mut Qwen4Cache],
        lanes: &[Qwen4BatchCommitLaneInput<'_>],
        sync_wait: bool,
    ) -> Result<Qwen4BatchCommitResult, ModelError> {
        let b = state.stream_ids.len();
        if caches.len() != b || lanes.len() != b {
            return Err(ModelError::InvalidShape(
                "commit_batch_spec_direct lane count mismatch".into(),
            ));
        }
        let mut commit_descs = Vec::with_capacity(b);
        for (i, ln) in lanes.iter().enumerate() {
            let keep = ln.commit_indices.len();
            if keep == 0 || keep > 16 {
                return Err(ModelError::InvalidShape(
                    "commit_batch_spec_direct keep out of range".into(),
                ));
            }
            let mut idx_arr = [0u32; 16];
            for (k, &ci) in ln.commit_indices.iter().enumerate() {
                idx_arr[k] = u32::try_from(ci).unwrap_or(0);
            }
            commit_descs.push(Qwen4BatchCommitLaneDesc {
                stream_id: ln.stream_id,
                keep: u32::try_from(keep).unwrap_or(1),
                in_place_already_committed: state.lane_in_place[i],
                gather_taps: ln.gather_taps,
                commit_idx: idx_arr,
            });
        }
        let out = ffi_sampling::qwen4_commit_batch_step(
            &state.plan,
            &commit_descs,
            &state.caches_flat,
            state.snap_gen,
            0,
            0,
            prefer_metal4_queue(),
            sync_wait,
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;

        for (i, cache) in caches.iter_mut().enumerate() {
            if !state.lane_in_place[i] {
                self.commit_direct_metadata(cache, &state.lane_tokens[i], lanes[i].commit_indices);
            }
        }
        let taps_raw = (out.taps_mtl_buf != 0).then_some((
            RawBuf {
                mtl_buf: out.taps_mtl_buf,
                offset: out.taps_offset,
            },
            out.taps_is_f16,
        ));
        Ok(Qwen4BatchCommitResult {
            taps_raw,
            lane_taps_row_off: out.lane_taps_row_off,
            total_taps_rows: out.total_taps_rows,
        })
    }

    fn lookup_ple_packed_spec(
        &self,
        backend: &MlxBackend,
        lane_tokens: &[Vec<TokenId>],
        lane_parents: &[Vec<i8>],
        caches: &[&mut Qwen4Cache],
    ) -> Result<Option<PlePackUpfront>, ModelError> {
        let Some((ple_li, ple)) = self
            .layers
            .iter()
            .enumerate()
            .find_map(|(li, l)| l.ple.as_ref().map(|p| (li, p)))
        else {
            return Ok(Some(PlePackUpfront::None));
        };
        let (mut inline_all, mut inline_f16, mut use_inline) = (Vec::new(), None, true);
        for (b, c) in caches.iter().enumerate() {
            let Some(LayerCache::Gdn(gc)) = c.layers.get(ple_li) else {
                return Ok(None);
            };
            if use_inline {
                if let Some((v, f16)) = ple.lookup_embeddings_inline_direct(
                    backend,
                    &lane_tokens[b],
                    &lane_parents[b],
                    gc,
                )? {
                    if inline_f16.is_some_and(|prev| prev != f16) {
                        use_inline = false;
                    } else {
                        inline_f16 = Some(f16);
                        inline_all.extend_from_slice(&v);
                    }
                } else {
                    use_inline = false;
                }
            }
        }
        if use_inline && let Some(f16) = inline_f16 {
            return Ok(Some(PlePackUpfront::Inline(inline_all, f16)));
        }
        let mut tensors = Vec::with_capacity(caches.len());
        for (b, c) in caches.iter().enumerate() {
            let Some(LayerCache::Gdn(gc)) = c.layers.get(ple_li) else {
                return Ok(None);
            };
            tensors.push(ple.lookup_embeddings_for_direct(
                backend,
                &lane_tokens[b],
                &lane_parents[b],
                gc,
            )?);
        }
        let cat = concat_axis(backend, &tensors, 0)?;
        backend.eval(&cat)?;
        let info = backend.inspect_metal_buf(&cat)?;
        if !info.is_contiguous
            || !info.raw.offset.is_multiple_of(16)
            || (info.dtype != 0 && info.dtype != 1)
        {
            return Ok(None);
        }
        Ok(Some(PlePackUpfront::Tensor {
            _owner: cat,
            raw: info.raw,
            is_f16: info.dtype == 1,
        }))
    }

    fn prepare_direct_caches_spec(
        &self,
        backend: &MlxBackend,
        plan: &Qwen4PlanDesc,
        caches: &mut [&mut Qwen4Cache],
        lane_lens: &[usize],
    ) -> Result<Option<Vec<Qwen4LayerCacheDesc>>, ModelError> {
        let mut out = Vec::with_capacity(caches.len() * self.layers.len());
        for (b, cache) in caches.iter_mut().enumerate() {
            let Some((descs, _)) =
                self.prepare_direct_caches(backend, plan, cache, lane_lens[b], false, None)?
            else {
                return Ok(None);
            };
            out.extend(descs);
        }
        Ok(Some(out))
    }
}

impl DFlash2DraftModel {
    /// Batched 5-layer `DFlash2` draft across `B` active lanes (`sum(K_b) <= 64`, `sum(n_ctx) <= 64`).
    pub fn propose_batch_direct(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
        ctx_raw: Option<(RawBuf, bool)>,
        lanes: &[DFlashBatchLaneRequest<'_>],
        rings: &mut [&mut DFlashKvRing],
    ) -> Result<Option<Vec<Option<Qwen4BatchDraftBlock>>>, ModelError> {
        let b = lanes.len();
        if b == 0 || b > QWEN4_BATCH_SPEC_MAX_ROWS || rings.len() != b {
            return Ok(None);
        }
        let Some(plan) = self.resolve_direct_plan(target, backend)? else {
            return Ok(None);
        };
        if plan.selector_top_k != 16 {
            return Ok(None);
        }
        let (n_layers, n_kv, max_blk) = (
            self.layers.len(),
            self.config.num_key_value_heads,
            self.config.block_size.min(8),
        );

        let mut lane_descs = Vec::with_capacity(b);
        let (mut key_ring_bufs, mut key_ring_offs, mut val_ring_bufs, mut val_ring_offs) = (
            Vec::with_capacity(b * n_layers),
            Vec::with_capacity(b * n_layers),
            Vec::with_capacity(b * n_layers),
            Vec::with_capacity(b * n_layers),
        );
        let (mut ring_is_f16, mut ring_max_ctxs, mut ring_new_lens) =
            (None, Vec::with_capacity(b), Vec::with_capacity(b));

        for (i, ln) in lanes.iter().enumerate() {
            let ring = &mut *rings[i];
            let Some((rb, _)) =
                ring.prepare_direct_buffers(backend, n_layers, n_kv, ln.n_ctx, None)?
            else {
                return Ok(None);
            };
            if ring_is_f16.is_some_and(|prev| prev != rb.ring_is_f16) {
                return Ok(None);
            }
            ring_is_f16 = Some(rb.ring_is_f16);
            let new_ctx_len = (ring.ctx_len + ln.n_ctx).min(rb.max_ctx);
            let eff_blk = ln
                .anchor
                .filter(|_| ln.block_size >= 2)
                .map_or(0, |_| ln.block_size.min(max_blk));
            lane_descs.push(DFlashBatchLaneDesc {
                stream_id: ln.stream_id,
                ctx_row_off: ln.ctx_row_off,
                n_ctx: u32::try_from(ln.n_ctx).unwrap_or(0),
                write_head: u32::try_from(ring.write_head).unwrap_or(0),
                start_pos: to_i32(ring.seq_pos)?,
                max_ctx: u32::try_from(rb.max_ctx).unwrap_or(1),
                new_ctx_len: u32::try_from(new_ctx_len).unwrap_or(0),
                anchor_id: ln.anchor.map_or(u32::MAX, |t| t.0),
                pos_offset: to_i32(ring.seq_pos + ln.n_ctx)?,
                block_size: u32::try_from(eff_blk).unwrap_or(0),
            });
            key_ring_bufs.extend_from_slice(&rb.k_bufs);
            key_ring_offs.extend_from_slice(&rb.k_offs);
            val_ring_bufs.extend_from_slice(&rb.v_bufs);
            val_ring_offs.extend_from_slice(&rb.v_offs);
            ring_max_ctxs.push(rb.max_ctx);
            ring_new_lens.push(new_ctx_len);
        }

        let (ctx_buf, ctx_off, ctx_f16) =
            ctx_raw.map_or((0, 0, false), |(r, f)| (r.mtl_buf, r.offset, f));
        backend.sync_for_metal();
        let step_out = ffi_sampling::dflash_batch_step(
            &plan,
            &lane_descs,
            ctx_buf,
            ctx_off,
            ctx_f16,
            &key_ring_bufs,
            &key_ring_offs,
            &val_ring_bufs,
            &val_ring_offs,
            ring_is_f16.unwrap_or(false),
            0,
            0,
            plan.vocab_size,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;

        let mut out = Vec::with_capacity(b);
        for (i, ln) in lanes.iter().enumerate() {
            if ln.n_ctx > 0 {
                let ring = &mut *rings[i];
                ring.seq_pos += ln.n_ctx;
                ring.ctx_len = ring_new_lens[i];
                ring.write_head = (ring.write_head + ln.n_ctx) % ring_max_ctxs[i];
            }
            let cnt =
                usize::try_from(step_out.lane_slot_cnt.get(i).copied().unwrap_or(0)).unwrap_or(0);
            let off =
                usize::try_from(step_out.lane_slot_off.get(i).copied().unwrap_or(0)).unwrap_or(0);
            let Some(anchor) = ln.anchor.filter(|_| cnt > 0) else {
                out.push(None);
                continue;
            };
            let Some(end) = off.checked_add(cnt) else {
                return Ok(None);
            };
            let (Some(end16), Some(end256)) = (end.checked_mul(16), end.checked_mul(256)) else {
                return Ok(None);
            };
            if end16 > step_out.cand_ids.len()
                || end16 > step_out.unary_logits.len()
                || end256 > step_out.pair_scores.len()
            {
                return Ok(None);
            }
            let (mut cand_ids, mut unary_logits) =
                (Vec::with_capacity(cnt), Vec::with_capacity(cnt));
            for s in 0..cnt {
                let base = (off + s) * 16;
                cand_ids.push(step_out.cand_ids[base..base + 16].to_vec());
                unary_logits.push(step_out.unary_logits[base..base + 16].to_vec());
            }
            let path = walk_lattice(
                anchor,
                &cand_ids,
                &unary_logits,
                &step_out.pair_scores[off * 256..end256],
                ln.temperature,
                ln.uniforms,
            );
            let mut tokens = Vec::with_capacity(1 + path.tokens.len());
            tokens.push(anchor);
            tokens.extend_from_slice(&path.tokens);
            let parents: Vec<i8> = (0..tokens.len())
                .map(|j| {
                    if j == 0 {
                        -1
                    } else {
                        i8::try_from(j - 1).unwrap_or(0)
                    }
                })
                .collect();
            out.push(Some(Qwen4BatchDraftBlock { tokens, parents }));
        }
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(eligible: bool, accept_ema: f32, remaining_tokens: usize) -> BatchSpecLaneBudgetInput {
        BatchSpecLaneBudgetInput {
            eligible,
            accept_ema,
            remaining_tokens,
        }
    }

    #[test]
    fn budget_planner_respects_all_tiers_and_hard_32_row_cap() {
        assert_eq!(
            plan_qwen4_batch_spec_lens(&[mk(true, 4.0, 64); 2], 16),
            vec![16, 16]
        );
        assert_eq!(
            plan_qwen4_batch_spec_lens(&[mk(true, 4.0, 64); 2], 8),
            vec![8, 8]
        );
        assert_eq!(
            plan_qwen4_batch_spec_lens(&[mk(true, 3.5, 64); 4], 8),
            vec![8; 4]
        );
        assert_eq!(
            plan_qwen4_batch_spec_lens(&[mk(true, 3.0, 64); 8], 8),
            vec![4; 8]
        );
        assert_eq!(
            plan_qwen4_batch_spec_lens(&[mk(true, 2.5, 64); 16], 8),
            vec![2; 16]
        );
        let lanes20: Vec<_> = (0u16..20)
            .map(|i| mk(true, 1.5 + f32::from(i) * 0.1, 64))
            .collect();
        let p20 = plan_qwen4_batch_spec_lens(&lanes20, 8);
        assert_eq!(p20.iter().sum::<usize>(), 32);
        assert_eq!(p20.iter().filter(|&&l| l == 2).count(), 12);
        assert!(p20[8..].iter().all(|&l| l == 2));
        assert_eq!(
            plan_qwen4_batch_spec_lens(&[mk(true, 5.0, 64); 32], 8),
            vec![1; 32]
        );
    }

    #[test]
    fn budget_planner_throttles_low_ema_ineligible_and_last_token_lanes() {
        let lanes = [
            mk(true, 4.0, 64),
            mk(true, 1.1, 64),
            mk(false, 4.0, 64),
            mk(true, 4.0, 1),
        ];
        assert_eq!(plan_qwen4_batch_spec_lens(&lanes, 8), vec![8, 1, 1, 1]);
    }

    #[test]
    fn budget_planner_invariant_holds_for_every_batch_size_1_to_32() {
        for b in 1..=32 {
            let plan = plan_qwen4_batch_spec_lens(&vec![mk(true, 3.0, 128); b], 16);
            assert_eq!(plan.len(), b);
            assert!(plan.iter().sum::<usize>() <= QWEN4_BATCH_SPEC_MAX_ROWS);
            assert!(plan.iter().all(|&l| (1..=16).contains(&l)));
        }
    }
}
