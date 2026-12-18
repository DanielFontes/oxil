//! Zero-MLX 1-Command-Buffer direct Metal 3/4 execution for [`DFlash2DraftModel`].
//!
//! Executes optional context KV scatter (`n_ctx <= 8`) + anchor/MASK embedding + all 5 causal
//! sliding-window layers + single-pass narrow-vocab `lm_head` + GPU Top-16 + bilinear selector
//! inside ONE Metal Command Buffer, emitting only 8 KB to shared memory.

use std::sync::OnceLock;

use oxil_backend::oxil_metal::{self, DFlashConvDesc, DFlashLayerDesc, DFlashPlanDesc, RawBuf};
use oxil_backend::{MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::dflash_conv::{DFlashGroupedConv, to_i32};
use crate::qwen4::dflash_selector::{SelectedDraftPath, walk_lattice};
use crate::qwen4::direct_inspect::{
    empty_linear_desc, inspect_embedding, inspect_linear, inspect_tensor_aligned,
};

#[must_use]
pub(super) fn direct_dflash_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("OXIL_NO_DIRECT_DFLASH").as_deref(),
            Ok("1" | "true" | "TRUE")
        )
    })
}

#[must_use]
pub(super) fn prefer_metal4_queue() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        if matches!(
            std::env::var("OXIL_NO_METAL4").as_deref(),
            Ok("1" | "true" | "TRUE")
        ) {
            return false;
        }
        if matches!(
            std::env::var("OXIL_FORCE_METAL4").as_deref(),
            Ok("1" | "true" | "TRUE")
        ) {
            return true;
        }
        // Enable native Metal 4 queues + cached residency sets on all Apple Silicon Macs (M1..M6)
        // running macOS 26+, falling back cleanly to Metal 3 on macOS 15 or when `OXIL_NO_METAL4=1`.
        let caps = oxil_metal::probe_caps();
        caps.has_metal4_queue && caps.has_residency_set
    })
}

/// Returns the active Direct Metal queue/tier tag matching [`prefer_metal4_queue`].
#[must_use]
pub fn active_direct_metal_tag() -> &'static str {
    let caps = oxil_metal::probe_caps();
    if prefer_metal4_queue() {
        if caps.has_metal4_nax {
            "direct-metal4-nax"
        } else if caps.has_metal4_queue {
            "direct-metal4"
        } else {
            "direct-metal3"
        }
    } else {
        "direct-metal3"
    }
}

/// Cached pinned `MTLBuffer` descriptor plan (or negative cache) for a `(DFlash2, target)` pair.
pub(super) enum DFlashDirectCache {
    Ready {
        target_uid: u64,
        plan: Box<DFlashPlanDesc>,
    },
    Unsupported {
        target_uid: u64,
        reason: &'static str,
    },
}

fn inspect_conv(
    backend: &MlxBackend,
    conv_opt: Option<&DFlashGroupedConv>,
    hidden_size: usize,
) -> Result<Option<DFlashConvDesc>, ModelError> {
    let Some(conv) = conv_opt else {
        return Ok(Some(DFlashConvDesc {
            present: false,
            taps: 0,
            num_groups: 0,
            group_size: 0,
            base_s0_buf: 0,
            base_s0_off: 0,
            base_s1_buf: 0,
            base_s1_off: 0,
            kernel_proj: empty_linear_desc(),
        }));
    };
    let (Some((b0, b0_dt)), Some((b1, b1_dt)), Some(kp)) = (
        inspect_tensor_aligned(backend, &conv.base_side0_f32)?,
        inspect_tensor_aligned(backend, &conv.base_side1_f32)?,
        inspect_linear(backend, &conv.kernel_projection)?,
    ) else {
        return Ok(None);
    };
    if b0_dt != 2
        || b1_dt != 2
        || usize::try_from(kp.out_features).unwrap_or(usize::MAX) > hidden_size
    {
        return Ok(None);
    }
    Ok(Some(DFlashConvDesc {
        present: true,
        taps: u32::try_from(conv.taps).unwrap_or(0),
        num_groups: u32::try_from(conv.num_groups).unwrap_or(0),
        group_size: u32::try_from(conv.group_size).unwrap_or(0),
        base_s0_buf: b0.mtl_buf,
        base_s0_off: b0.offset,
        base_s1_buf: b1.mtl_buf,
        base_s1_off: b1.offset,
        kernel_proj: kp,
    }))
}

enum DirectDFlashOutcome {
    Fallback,
    ScatteredOnly,
    Proposed(SelectedDraftPath),
}

impl DFlash2DraftModel {
    fn cache_dflash_unsupported(
        &self,
        target_uid: u64,
        reason: &'static str,
    ) -> Option<DFlashPlanDesc> {
        if let Ok(mut guard) = self.direct_plan.lock() {
            *guard = Some(DFlashDirectCache::Unsupported { target_uid, reason });
        }
        None
    }

    /// Returns `true` iff direct Metal `DFlash2` draft resolved to an active `Ready` execution plan.
    #[must_use]
    pub fn direct_metal_ready(&self) -> bool {
        self.direct_plan
            .lock()
            .is_ok_and(|guard| matches!(guard.as_ref(), Some(DFlashDirectCache::Ready { .. })))
    }

    /// Returns `Some(reason)` if direct Metal `DFlash2` draft was declined during plan resolution.
    #[must_use]
    pub fn direct_metal_decline_reason(&self) -> Option<&'static str> {
        let guard = self.direct_plan.lock().ok()?;
        match guard.as_ref() {
            Some(DFlashDirectCache::Unsupported { reason, .. }) => Some(reason),
            _ => None,
        }
    }

    pub(super) fn resolve_direct_plan(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
    ) -> Result<Option<DFlashPlanDesc>, ModelError> {
        let cfg = &self.config;
        let target_uid = target.model_uid;
        if !direct_dflash_enabled() {
            return Ok(self.cache_dflash_unsupported(target_uid, "disabled_by_env"));
        }
        if let Ok(guard) = self.direct_plan.lock() {
            match guard.as_ref() {
                Some(DFlashDirectCache::Ready {
                    target_uid: k,
                    plan,
                }) if *k == target_uid => {
                    return Ok(Some((**plan).clone()));
                }
                Some(DFlashDirectCache::Unsupported { target_uid: k, .. }) if *k == target_uid => {
                    return Ok(None);
                }
                _ => {}
            }
        }
        if self.layers.is_empty()
            || cfg.hidden_size == 0
            || cfg.vocab_size == 0
            || cfg.num_key_value_heads == 0
            || cfg.head_dim != 128
            || cfg.num_attention_heads != cfg.num_key_value_heads * 8
            || cfg.selector_top_k != 16
            || !(2..=8).contains(&cfg.block_size)
            || cfg.vocab_size > 262_144
        {
            return Ok(self.cache_dflash_unsupported(target_uid, "unsupported_dflash_geometry"));
        }
        let Some(embed_tokens) = inspect_embedding(backend, &target.embed_tokens, cfg.hidden_size)?
        else {
            return Ok(self.cache_dflash_unsupported(target_uid, "unsupported_target_embed"));
        };
        let Some(lm_head) = inspect_linear(backend, &target.lm_head)? else {
            return Ok(self.cache_dflash_unsupported(target_uid, "unsupported_target_lm_head"));
        };

        let (
            Some(fc),
            Some((h_norm, hn_dt)),
            Some((norm, n_dt)),
            Some(sel_hp),
            Some((pred_cb, p_dt)),
            Some((succ_cb, s_dt)),
        ) = (
            inspect_linear(backend, &self.fc)?,
            inspect_tensor_aligned(backend, &self.hidden_norm)?,
            inspect_tensor_aligned(backend, &self.norm)?,
            inspect_linear(backend, &self.selector.hidden_projection)?,
            inspect_tensor_aligned(backend, &self.selector.predecessor_codebook)?,
            inspect_tensor_aligned(backend, &self.selector.successor_codebook)?,
        )
        else {
            return Ok(self.cache_dflash_unsupported(target_uid, "unsupported_dflash_head_weights"));
        };
        if (hn_dt != 0 && hn_dt != 1) || n_dt != hn_dt || p_dt != hn_dt || s_dt != hn_dt {
            return Ok(self.cache_dflash_unsupported(target_uid, "unsupported_dflash_norm_dtype"));
        }
        let norm_dt = hn_dt;

        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (
                Some((iln, iln_dt)),
                Some((pln, pln_dt)),
                Some((qn, qn_dt)),
                Some((kn, kn_dt)),
                Some(ac),
                Some(mc),
                Some(qkv),
                Some(kv),
                Some(op),
                Some(gu),
                Some(dn),
            ) = (
                inspect_tensor_aligned(backend, &layer.input_layernorm)?,
                inspect_tensor_aligned(backend, &layer.post_attention_layernorm)?,
                inspect_tensor_aligned(backend, &layer.q_norm)?,
                inspect_tensor_aligned(backend, &layer.k_norm)?,
                inspect_conv(backend, layer.attention_conv.as_ref(), cfg.hidden_size)?,
                inspect_conv(backend, layer.mlp_conv.as_ref(), cfg.hidden_size)?,
                inspect_linear(backend, &layer.qkv_proj)?,
                inspect_linear(backend, &layer.kv_proj)?,
                inspect_linear(backend, &layer.o_proj)?,
                inspect_linear(backend, &layer.gate_up_proj)?,
                inspect_linear(backend, &layer.down_proj)?,
            )
            else {
                return Ok(
                    self.cache_dflash_unsupported(target_uid, "unsupported_dflash_layer_weights")
                );
            };
            if iln_dt != norm_dt || pln_dt != norm_dt || qn_dt != norm_dt || kn_dt != norm_dt {
                return Ok(
                    self.cache_dflash_unsupported(target_uid, "dflash_layer_norm_dtype_mismatch")
                );
            }
            layers.push(DFlashLayerDesc {
                input_ln_buf: iln.mtl_buf,
                input_ln_off: iln.offset,
                post_attn_ln_buf: pln.mtl_buf,
                post_attn_ln_off: pln.offset,
                q_norm_buf: qn.mtl_buf,
                q_norm_off: qn.offset,
                k_norm_buf: kn.mtl_buf,
                k_norm_off: kn.offset,
                attn_conv: ac,
                mlp_conv: mc,
                qkv_proj: qkv,
                kv_proj: kv,
                o_proj: op,
                gate_up_proj: gu,
                down_proj: dn,
            });
        }

        let plan = DFlashPlanDesc {
            hidden_size: u32::try_from(cfg.hidden_size).unwrap_or(0),
            vocab_size: u32::try_from(cfg.vocab_size).unwrap_or(0),
            intermediate_size: u32::try_from(cfg.intermediate_size).unwrap_or(0),
            num_heads: u32::try_from(cfg.num_attention_heads).unwrap_or(0),
            num_kv_heads: u32::try_from(cfg.num_key_value_heads).unwrap_or(0),
            head_dim: u32::try_from(cfg.head_dim).unwrap_or(0),
            block_size: u32::try_from(cfg.block_size).unwrap_or(0),
            mask_token_id: cfg.mask_token_id,
            selector_rank: u32::try_from(cfg.selector_rank).unwrap_or(0),
            selector_top_k: u32::try_from(cfg.selector_top_k).unwrap_or(0),
            rope_theta: cfg.rope_theta,
            rms_norm_eps: cfg.rms_norm_eps,
            output_multiplier: cfg.output_multiplier,
            softcap: cfg.final_logit_softcapping.unwrap_or(0.0),
            is_causal: cfg.is_causal,
            norms_is_f16: norm_dt == 1,
            embed_tokens,
            lm_head,
            fc,
            hidden_norm_buf: h_norm.mtl_buf,
            hidden_norm_off: h_norm.offset,
            norm_buf: norm.mtl_buf,
            norm_off: norm.offset,
            sel_hidden_proj: sel_hp,
            sel_pred_cb_buf: pred_cb.mtl_buf,
            sel_pred_cb_off: pred_cb.offset,
            sel_succ_cb_buf: succ_cb.mtl_buf,
            sel_succ_cb_off: succ_cb.offset,
            layers,
        };
        if let Ok(mut guard) = self.direct_plan.lock() {
            *guard = Some(DFlashDirectCache::Ready {
                target_uid,
                plan: Box::new(plan.clone()),
            });
        }
        Ok(Some(plan))
    }

    /// Runs optional context KV scatter + full 5-layer `DFlash2` draft + single-pass narrow
    /// `lm_head` + selector inside ONE Metal 3/4 CB, falling back cleanly to MLX when needed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn propose_block_fused(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
        anchor: TokenId,
        ring: &mut DFlashKvRing,
        pending_ctx_hidden: Option<&Tensor>,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<SelectedDraftPath, ModelError> {
        if let Some(path) = self.try_propose_block_direct(
            target,
            backend,
            anchor,
            ring,
            pending_ctx_hidden,
            temperature,
            uniforms,
        )? {
            return Ok(path);
        }
        if let Some(taps) = pending_ctx_hidden {
            self.append_context_hidden_lazy(backend, taps, ring)?;
        }
        self.propose_block(target, backend, anchor, ring, temperature, uniforms)
    }

    fn validate_ring_readonly(
        &self,
        backend: &MlxBackend,
        ring: &DFlashKvRing,
        n_ctx: usize,
    ) -> Result<bool, ModelError> {
        if ring.layers.len() != self.layers.len() {
            return Ok(false);
        }
        if n_ctx > 0 && (ring.max_ctx_tokens == 0 || ring.write_head >= ring.max_ctx_tokens) {
            return Ok(false);
        }
        let mut ring_dt: Option<u32> = None;
        let mut saw_none = false;
        for slot in &ring.layers {
            match (slot.keys.as_ref(), slot.values.as_ref()) {
                (Some(k), Some(v)) => {
                    let ki = backend.inspect_metal_buf(k)?;
                    let vi = backend.inspect_metal_buf(v)?;
                    if !ki.is_contiguous
                        || !vi.is_contiguous
                        || ki.dtype != vi.dtype
                        || (ki.dtype != 0 && ki.dtype != 1)
                        || ring_dt.is_some_and(|d| d != ki.dtype)
                    {
                        return Ok(false);
                    }
                    ring_dt = Some(ki.dtype);
                }
                (None, None) => saw_none = true,
                _ => return Ok(false),
            }
        }
        Ok(!(n_ctx > 0 && saw_none && ring_dt == Some(1)))
    }

    fn raw_ctx_valid(&self, plan: &DFlashPlanDesc, raw: RawBuf) -> Option<u64> {
        let tap_w = self.config.target_layer_ids.len() * self.config.hidden_size;
        let row_bytes = (tap_w as u64).checked_mul(2)?;
        if raw.mtl_buf == 0
            || !raw.offset.is_multiple_of(16)
            || row_bytes == 0
            || !row_bytes.is_multiple_of(16)
            || usize::try_from(plan.fc.in_features).unwrap_or(0) != tap_w
        {
            return None;
        }
        Some(row_bytes)
    }

    /// Runs optional raw-buffer context KV scatter + full 5-layer `DFlash2` draft inside ONE Metal
    /// 3/4 CB (`0` MLX ops when consuming taps straight from direct `Qwen4`).
    /// Returns `(proposed_path, scattered_ctx_rows)` so fallback never double-appends.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_propose_block_direct_raw(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
        anchor: TokenId,
        ring: &mut DFlashKvRing,
        pending_raw: Option<(RawBuf, bool, usize)>,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<(Option<SelectedDraftPath>, usize), ModelError> {
        let Some(plan) = self.resolve_direct_plan(target, backend)? else {
            return Ok((None, 0));
        };
        let mut scattered = 0usize;
        let (ctx_raw, ctx_is_f16, n_ctx) = match pending_raw {
            Some((buf, f16, n)) if n > 0 && n <= 16 => {
                let Some(row_bytes) = self.raw_ctx_valid(&plan, buf) else {
                    return Ok((None, 0));
                };
                if !self.validate_ring_readonly(backend, ring, n)? {
                    return Ok((None, 0));
                }
                if n <= 8 {
                    (Some(buf), f16, n)
                } else {
                    let pre = n - 8;
                    let pre_done =
                        self.append_context_raw_direct(target, backend, buf, f16, pre, ring)?;
                    if pre_done < pre {
                        return Ok((None, pre_done));
                    }
                    scattered = pre_done;
                    let tail_raw = RawBuf {
                        mtl_buf: buf.mtl_buf,
                        offset: buf.offset + (pre as u64) * row_bytes,
                    };
                    (Some(tail_raw), f16, 8)
                }
            }
            Some((_, _, 0)) | None => (None, false, 0),
            Some(_) => return Ok((None, 0)),
        };
        match self.exec_direct_dflash_core(
            &plan,
            backend,
            anchor,
            ring,
            ctx_raw,
            ctx_is_f16,
            n_ctx,
            temperature,
            uniforms,
        )? {
            DirectDFlashOutcome::Proposed(p) => Ok((Some(p), scattered + n_ctx)),
            DirectDFlashOutcome::Fallback | DirectDFlashOutcome::ScatteredOnly => {
                Ok((None, scattered))
            }
        }
    }

    /// Scatters `n_ctx <= 16` raw direct-Metal taps into `ring` (`anchor_id = u32::MAX` early exit)
    /// in `<= 8`-token chunks and returns the exact number of rows scattered (`0..=n_ctx`).
    pub(super) fn append_context_raw_direct(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
        raw: RawBuf,
        is_f16: bool,
        n_ctx: usize,
        ring: &mut DFlashKvRing,
    ) -> Result<usize, ModelError> {
        if n_ctx == 0 || n_ctx > 16 {
            return Ok(0);
        }
        let Some(plan) = self.resolve_direct_plan(target, backend)? else {
            return Ok(0);
        };
        let Some(row_bytes) = self.raw_ctx_valid(&plan, raw) else {
            return Ok(0);
        };
        if !self.validate_ring_readonly(backend, ring, n_ctx)? {
            return Ok(0);
        }
        let mut done = 0usize;
        while done < n_ctx {
            let chunk = (n_ctx - done).min(8);
            let chunk_raw = RawBuf {
                mtl_buf: raw.mtl_buf,
                offset: raw.offset + (done as u64) * row_bytes,
            };
            if !matches!(
                self.exec_direct_dflash_core(
                    &plan,
                    backend,
                    TokenId(u32::MAX),
                    ring,
                    Some(chunk_raw),
                    is_f16,
                    chunk,
                    0.0,
                    &[],
                )?,
                DirectDFlashOutcome::ScatteredOnly
            ) {
                break;
            }
            done += chunk;
        }
        Ok(done)
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names
    )]
    fn try_propose_block_direct(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
        anchor: TokenId,
        ring: &mut DFlashKvRing,
        pending_ctx_hidden: Option<&Tensor>,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<Option<SelectedDraftPath>, ModelError> {
        let Some(plan) = self.resolve_direct_plan(target, backend)? else {
            return Ok(None);
        };

        // Validate optional context hidden `[1, n_ctx, K * H]` (`n_ctx <= 8`).
        let mut owned_ctx: Option<Tensor> = None;
        let (ctx_raw, ctx_is_f16, n_ctx) = if let Some(taps) = pending_ctx_hidden {
            let shape = taps.shape();
            let n = shape.get(1).copied().unwrap_or(0);
            let width = shape.get(2).copied().unwrap_or(0);
            let expected_w = self.config.target_layer_ids.len() * self.config.hidden_size;
            if n == 0 {
                (None, false, 0usize)
            } else if n > 8 || width != expected_w {
                return Ok(None);
            } else {
                let info = backend.inspect_metal_buf(taps)?;
                if info.dtype != 0 && info.dtype != 1 {
                    return Ok(None);
                }
                if info.is_contiguous && info.raw.offset.is_multiple_of(16) {
                    (Some(info.raw), info.dtype == 1, n)
                } else {
                    let mut c = taps.clone();
                    let ci = backend.ensure_mutable_metal_buf(&mut c)?;
                    if !ci.is_contiguous || !ci.raw.offset.is_multiple_of(16) {
                        return Ok(None);
                    }
                    owned_ctx = Some(c);
                    (Some(ci.raw), ci.dtype == 1, n)
                }
            }
        } else {
            (None, false, 0usize)
        };
        let out = match self.exec_direct_dflash_core(
            &plan,
            backend,
            anchor,
            ring,
            ctx_raw,
            ctx_is_f16,
            n_ctx,
            temperature,
            uniforms,
        )? {
            DirectDFlashOutcome::Proposed(p) => Some(p),
            DirectDFlashOutcome::Fallback | DirectDFlashOutcome::ScatteredOnly => None,
        };
        drop(owned_ctx);
        Ok(out)
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names
    )]
    fn exec_direct_dflash_core(
        &self,
        plan: &DFlashPlanDesc,
        backend: &MlxBackend,
        anchor: TokenId,
        ring: &mut DFlashKvRing,
        ctx_raw: Option<RawBuf>,
        ctx_is_f16: bool,
        n_ctx: usize,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<DirectDFlashOutcome, ModelError> {
        if !self.validate_ring_readonly(backend, ring, n_ctx)? {
            return Ok(DirectDFlashOutcome::Fallback);
        }
        let max_ctx = ring.max_ctx_tokens;
        let n_kv = to_i32(self.config.num_key_value_heads)?;
        let max_ctx_i32 = to_i32(max_ctx)?;
        let n_layers = self.layers.len();
        let mut ring_k_bufs = Vec::with_capacity(n_layers);
        let mut ring_k_offs = Vec::with_capacity(n_layers);
        let mut ring_v_bufs = Vec::with_capacity(n_layers);
        let mut ring_v_offs = Vec::with_capacity(n_layers);
        let mut ring_dtype: Option<u32> = None;

        if n_ctx > 0 {
            let mut ev = backend.eval_batch();
            let mut need_eval = false;
            for slot in &mut ring.layers {
                if slot.keys.is_none() {
                    let z = backend.zeros_bf16(&[1, n_kv, max_ctx_i32, 128])?;
                    ev.push(&z);
                    need_eval = true;
                    slot.keys = Some(z);
                }
                if slot.values.is_none() {
                    let z = backend.zeros_bf16(&[1, n_kv, max_ctx_i32, 128])?;
                    ev.push(&z);
                    need_eval = true;
                    slot.values = Some(z);
                }
            }
            if need_eval {
                ev.eval()?;
            }
            // Mandatory batch CoW detach gate: protects `DFlashKvSnap` in ONE Metal blit CB!
            let mut mut_refs: Vec<&mut Tensor> = Vec::with_capacity(n_layers * 2);
            for slot in &mut ring.layers {
                mut_refs.push(
                    slot.keys
                        .as_mut()
                        .ok_or_else(|| ModelError::InvalidShape("missing ring key slot".into()))?,
                );
                mut_refs.push(
                    slot.values
                        .as_mut()
                        .ok_or_else(|| ModelError::InvalidShape("missing ring val slot".into()))?,
                );
            }
            let infos = backend.ensure_mutable_metal_buf_batch(&mut mut_refs)?;
            for pair in infos.as_chunks::<2>().0 {
                let (k_info, v_info) = (pair[0], pair[1]);
                if k_info.dtype != v_info.dtype || (k_info.dtype != 0 && k_info.dtype != 1) {
                    return Ok(DirectDFlashOutcome::Fallback);
                }
                if ring_dtype.is_some_and(|d| d != k_info.dtype) {
                    return Ok(DirectDFlashOutcome::Fallback);
                }
                ring_dtype = Some(k_info.dtype);
                ring_k_bufs.push(k_info.raw.mtl_buf);
                ring_k_offs.push(k_info.raw.offset);
                ring_v_bufs.push(v_info.raw.mtl_buf);
                ring_v_offs.push(v_info.raw.offset);
            }
        } else {
            for slot in &ring.layers {
                if let (Some(k), Some(v)) = (slot.keys.as_ref(), slot.values.as_ref()) {
                    let ki = backend.inspect_metal_buf(k)?;
                    let vi = backend.inspect_metal_buf(v)?;
                    if !ki.is_contiguous
                        || !vi.is_contiguous
                        || ki.dtype != vi.dtype
                        || (ki.dtype != 0 && ki.dtype != 1)
                    {
                        return Ok(DirectDFlashOutcome::Fallback);
                    }
                    if ring_dtype.is_some_and(|d| d != ki.dtype) {
                        return Ok(DirectDFlashOutcome::Fallback);
                    }
                    ring_dtype = Some(ki.dtype);
                    ring_k_bufs.push(ki.raw.mtl_buf);
                    ring_k_offs.push(ki.raw.offset);
                    ring_v_bufs.push(vi.raw.mtl_buf);
                    ring_v_offs.push(vi.raw.offset);
                } else {
                    ring_k_bufs.push(0);
                    ring_k_offs.push(0);
                    ring_v_bufs.push(0);
                    ring_v_offs.push(0);
                }
            }
        }
        let ring_is_f16 = ring_dtype == Some(1);

        let start_pos = to_i32(ring.seq_pos)?;
        let write_head = u32::try_from(ring.write_head).unwrap_or(0);
        let new_ctx_len = (ring.ctx_len + n_ctx).min(max_ctx);
        let pos_offset = to_i32(ring.seq_pos + n_ctx)?;

        let lm_supports_narrow =
            plan.lm_head.kind == 1 || plan.lm_head.kind == 2 || plan.lm_head.kind == 3;
        let (vocab_prefix, vocab_tail_start, vocab_sub_n) = if lm_supports_narrow
            && let Some((pre, tail_start, tail_rows)) =
                ring.draft_vocab_subset(self.config.vocab_size, anchor)
            && usize::try_from(tail_start + tail_rows)
                .is_ok_and(|end| usize::try_from(plan.lm_head.out_features).unwrap_or(0) >= end)
            && {
                let align = if plan.lm_head.kind == 2 {
                    i32::try_from(plan.lm_head.rot_out.max(16)).unwrap_or(16)
                } else if plan.lm_head.kind == 3 {
                    i32::try_from(plan.lm_head.rot_out.max(1)).unwrap_or(1)
                } else {
                    1
                };
                pre % align == 0 && tail_start % align == 0 && tail_rows % align == 0
            } {
            (
                u32::try_from(pre).unwrap_or(0),
                u32::try_from(tail_start).unwrap_or(0),
                u32::try_from(pre + tail_rows).unwrap_or(0),
            )
        } else {
            (0, 0, plan.vocab_size)
        };

        // Synchronize pending MLX writes (e.g. `pending_ctx_hidden`) and commit residency once.
        backend.sync_for_metal();

        let step_out = oxil_metal::dflash_step(
            plan,
            ctx_raw,
            ctx_is_f16,
            u32::try_from(n_ctx).unwrap_or(0),
            write_head,
            start_pos,
            &ring_k_bufs,
            &ring_k_offs,
            &ring_v_bufs,
            &ring_v_offs,
            ring_is_f16,
            u32::try_from(max_ctx).unwrap_or(1),
            u32::try_from(new_ctx_len).unwrap_or(0),
            anchor.0,
            pos_offset,
            vocab_prefix,
            vocab_tail_start,
            vocab_sub_n,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;

        if n_ctx > 0 {
            ring.seq_pos += n_ctx;
            ring.ctx_len = new_ctx_len;
            ring.write_head = (ring.write_head + n_ctx) % max_ctx;
        }
        if anchor.0 == u32::MAX {
            return Ok(DirectDFlashOutcome::ScatteredOnly);
        }

        let slots = self.config.num_proposals();
        let mut cand_ids = Vec::with_capacity(slots);
        let mut unary_logits = Vec::with_capacity(slots);
        for s in 0..slots {
            let base = s * 16;
            cand_ids.push(step_out.cand_ids[base..base + 16].to_vec());
            unary_logits.push(step_out.unary_logits[base..base + 16].to_vec());
        }
        Ok(DirectDFlashOutcome::Proposed(walk_lattice(
            anchor,
            &cand_ids,
            &unary_logits,
            &step_out.pair_scores,
            temperature,
            uniforms,
        )))
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::unwrap_used
)]
#[path = "dflash_direct_tests.rs"]
mod tests;
