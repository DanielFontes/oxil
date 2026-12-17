//! `DFlash2` 5-layer causal sliding-window block-diffusion draft model.

use std::path::Path;
use std::sync::{Mutex, OnceLock};

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::dflash_config::{DFlashConfig, DFlashKvRing, DFlashTapMode};
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::dflash_direct::DFlashDirectCache;
use crate::qwen4::dflash_layer::{DFlashDecoderLayer, maybe_quantize_linear};
use crate::qwen4::dflash_selector::{CandidateSelector, SelectedDraftPath};
use crate::weights::{LinearWeights, WeightStore};

/// Complete `DFlash2` block-diffusion speculative drafter sharing the target's `embed_tokens`
/// and `lm_head`.
pub struct DFlash2DraftModel {
    pub(super) config: DFlashConfig,
    pub(super) tap_mode: DFlashTapMode,
    pub(super) quantized_q8: bool,
    pub(super) fc: LinearWeights,
    pub(super) hidden_norm: Tensor,
    pub(super) layers: Vec<DFlashDecoderLayer>,
    pub(super) norm: Tensor,
    pub(super) selector: CandidateSelector,
    pub(super) attn_scale: f32,
    pub(super) mask_tiled_cache: OnceLock<Tensor>,
    pub(super) direct_plan: Mutex<Option<DFlashDirectCache>>,
}

impl DFlash2DraftModel {
    /// Loads a `DFlash2DraftModel` checkpoint directory (e.g. `RadixArk/Qwen4-35B-A3B-Dflash2`).
    ///
    /// When `quantize_q8` is true, 2D projection matrices (`fc`, `q/kv/o`, `gate_up/down`) are
    /// affine-quantized (`bits = 8, group_size = 64`) on the fly at load time (`500 MB -> 250 MB`).
    #[allow(clippy::cast_precision_loss)]
    pub fn load(
        dflash_dir: &Path,
        quantize_q8: bool,
        tap_mode: DFlashTapMode,
    ) -> Result<Self, ModelError> {
        let config = DFlashConfig::from_dir(dflash_dir)?;
        let backend = MlxBackend::new()?;
        let mut store = WeightStore::open(dflash_dir)?;

        let fc = maybe_quantize_linear(&backend, store.take_tensor("fc.weight")?, quantize_q8)?;
        let hidden_norm = store.take_tensor("hidden_norm.weight")?;
        let norm = store.take_tensor("norm.weight")?;
        let selector = CandidateSelector::load(&backend, &mut store, &config)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for idx in 0..config.num_hidden_layers {
            layers.push(DFlashDecoderLayer::load(
                &backend,
                &mut store,
                idx,
                &config,
                quantize_q8,
            )?);
            backend.clear_cache();
        }
        let mut ev = backend.eval_batch();
        fc.push_eval(&mut ev);
        ev.push(&hidden_norm);
        ev.push(&norm);
        ev.eval()?;
        backend.clear_cache();

        Ok(Self {
            attn_scale: (config.head_dim as f32).powf(-0.5),
            config,
            tap_mode,
            quantized_q8: quantize_q8,
            fc,
            hidden_norm,
            layers,
            norm,
            selector,
            mask_tiled_cache: OnceLock::new(),
            direct_plan: Mutex::new(None),
        })
    }

    /// Returns the parsed [`DFlashConfig`].
    #[must_use]
    pub const fn config(&self) -> &DFlashConfig {
        &self.config
    }

    /// Returns which target HC tap reduction mode this draft expects.
    #[must_use]
    pub const fn tap_mode(&self) -> DFlashTapMode {
        self.tap_mode
    }

    /// Returns whether 2D draft linear projections were quantized to affine Q8 at load time.
    #[must_use]
    pub const fn is_quantized_q8(&self) -> bool {
        self.quantized_q8
    }

    /// Allocates a fresh constant-size sliding-window [`DFlashKvRing`].
    #[must_use]
    pub fn new_ring(&self) -> DFlashKvRing {
        DFlashKvRing::new(&self.config)
    }

    /// Projects concatenated target tap features `[1, N, K * H]` and appends their K/V rows
    /// into `ring` at global positions `[ring.seq_pos .. ring.seq_pos + N)`, trimming to the
    /// sliding window (`<= 2,040` tokens), and eagerly materializes `ring`.
    pub fn append_context_hidden(
        &self,
        backend: &MlxBackend,
        target_hidden: &Tensor,
        ring: &mut DFlashKvRing,
    ) -> Result<(), ModelError> {
        self.append_context_hidden_lazy(backend, target_hidden, ring)?;
        ring.materialize(backend)
    }

    /// Appends target tap K/V rows into `ring` without a synchronous GPU barrier so the next
    /// `propose_block` evaluates the updated ring inside the same Metal command buffer.
    pub(super) fn append_context_hidden_lazy(
        &self,
        backend: &MlxBackend,
        target_hidden: &Tensor,
        ring: &mut DFlashKvRing,
    ) -> Result<(), ModelError> {
        let shape = target_hidden.shape();
        let n_total = shape.get(1).copied().unwrap_or(0);
        if n_total == 0 {
            return Ok(());
        }
        let expected_w = self.config.target_layer_ids.len() * self.config.hidden_size;
        let width = shape.get(2).copied().unwrap_or(0);
        if width != expected_w {
            return Err(ModelError::InvalidShape(format!(
                "DFlash2 target_hidden width {width} != expected {expected_w}"
            )));
        }

        let skip = n_total.saturating_sub(ring.max_ctx_tokens);
        let n = n_total - skip;
        let start_pos = ring.seq_pos + skip;
        let trimmed = if skip > 0 {
            backend.slice(
                target_hidden,
                &[0, to_i32(skip)?, 0],
                &[1, to_i32(n_total)?, to_i32(width)?],
            )?
        } else {
            target_hidden.clone()
        };

        let projected = self.fc.forward_qmm(backend, &trimmed)?;
        let ctx_h = backend.rms_norm(&projected, &self.hidden_norm, self.config.rms_norm_eps)?;

        let n_kv = to_i32(self.config.num_key_value_heads)?;
        let d = to_i32(self.config.head_dim)?;
        let pos_i32 = to_i32(start_pos)?;
        let max_ctx = ring.max_ctx_tokens;
        let max_ctx_i32 = to_i32(max_ctx)?;
        let write_pos = ring.write_head;
        let first = n.min(max_ctx - write_pos);
        let new_ctx_len = (ring.ctx_len + n).min(max_ctx);

        for (layer, slot) in self.layers.iter().zip(ring.layers.iter_mut()) {
            let (k_rot, v_t) =
                layer.project_context_kv(backend, &ctx_h, &self.config, n, pos_i32)?;
            let mut k_buf = match slot.keys.take() {
                Some(b) => b,
                None => backend.zeros_like_dtype(&[1, n_kv, max_ctx_i32, d], &k_rot)?,
            };
            let mut v_buf = match slot.values.take() {
                Some(b) => b,
                None => backend.zeros_like_dtype(&[1, n_kv, max_ctx_i32, d], &v_t)?,
            };
            if first == n {
                let wp = to_i32(write_pos)?;
                let we = to_i32(write_pos + n)?;
                k_buf = backend.slice_update_inplace(
                    k_buf,
                    &k_rot,
                    &[0, 0, wp, 0],
                    &[1, n_kv, we, d],
                )?;
                v_buf =
                    backend.slice_update_inplace(v_buf, &v_t, &[0, 0, wp, 0], &[1, n_kv, we, d])?;
            } else {
                let f_i32 = to_i32(first)?;
                let n_i32 = to_i32(n)?;
                let rem_i32 = to_i32(n - first)?;
                let wp = to_i32(write_pos)?;
                let k1 = backend.slice(&k_rot, &[0, 0, 0, 0], &[1, n_kv, f_i32, d])?;
                let v1 = backend.slice(&v_t, &[0, 0, 0, 0], &[1, n_kv, f_i32, d])?;
                let k2 = backend.slice(&k_rot, &[0, 0, f_i32, 0], &[1, n_kv, n_i32, d])?;
                let v2 = backend.slice(&v_t, &[0, 0, f_i32, 0], &[1, n_kv, n_i32, d])?;
                k_buf = backend.slice_update_inplace(
                    k_buf,
                    &k1,
                    &[0, 0, wp, 0],
                    &[1, n_kv, max_ctx_i32, d],
                )?;
                v_buf = backend.slice_update_inplace(
                    v_buf,
                    &v1,
                    &[0, 0, wp, 0],
                    &[1, n_kv, max_ctx_i32, d],
                )?;
                k_buf = backend.slice_update_inplace(
                    k_buf,
                    &k2,
                    &[0, 0, 0, 0],
                    &[1, n_kv, rem_i32, d],
                )?;
                v_buf = backend.slice_update_inplace(
                    v_buf,
                    &v2,
                    &[0, 0, 0, 0],
                    &[1, n_kv, rem_i32, d],
                )?;
            }
            slot.keys = Some(k_buf);
            slot.values = Some(v_buf);
        }
        ring.seq_pos = start_pos + n;
        ring.ctx_len = new_ctx_len;
        ring.write_head = (write_pos + n) % max_ctx;
        Ok(())
    }

    /// Runs one parallel `DFlash2` draft pass on `[anchor, MASK * (block_size - 1)]` and
    /// selects a coherent continuation via `CandidateSelector` without mutating `ring`.
    pub(super) fn propose_block(
        &self,
        target: &Qwen4MoeModel,
        backend: &MlxBackend,
        anchor: TokenId,
        ring: &DFlashKvRing,
        temperature: f32,
        uniforms: &[f32],
    ) -> Result<SelectedDraftPath, ModelError> {
        let block = self.config.block_size;
        let bi = to_i32(block)?;
        let hi = to_i32(self.config.hidden_size)?;
        let pos_offset = to_i32(ring.seq_pos)?;

        // Zero-flush anchor lookup + cached constant tiled MASK embedding `[1, B-1, H]`.
        let anchor_id = i32::try_from(anchor.0)
            .map_err(|_| ModelError::InvalidShape("anchor token id overflows i32".into()))?;
        let anchor_row = backend.reshape(
            &target.embed_tokens.forward_single(backend, anchor_id)?,
            &[1, 1, hi],
        )?;
        let mask_tiled = if let Some(cached) = self.mask_tiled_cache.get() {
            cached.clone()
        } else {
            let mask_id = i32::try_from(self.config.mask_token_id)
                .map_err(|_| ModelError::InvalidShape("mask_token_id overflows i32".into()))?;
            let mask_row = backend.reshape(
                &target.embed_tokens.forward_single(backend, mask_id)?,
                &[1, 1, hi],
            )?;
            let tiled = backend.tile(&mask_row, &[1, bi - 1, 1])?;
            backend.eval(&tiled)?;
            let _ = self.mask_tiled_cache.set(tiled.clone());
            tiled
        };
        let mut hidden = backend.concat2(&anchor_row, &mask_tiled, 1)?;

        for (layer, slot) in self.layers.iter().zip(ring.layers.iter()) {
            hidden = layer.forward_block(
                backend,
                &hidden,
                slot,
                ring.ctx_len,
                &self.config,
                self.attn_scale,
                pos_offset,
            )?;
        }

        let normed = backend.rms_norm(&hidden, &self.norm, self.config.rms_norm_eps)?;
        let proposal_hs = backend.slice(&normed, &[0, 1, 0], &[1, bi, hi])?;
        let subset = ring.draft_vocab_subset(self.config.vocab_size, anchor);
        let (logits, vocab_prefix, vocab_tail_start) =
            if let (Some((pre, tail_start, tail_rows)), Some((w, s, b, bits, gs))) =
                (subset, target.lm_head.as_quantized_affine())
                && let [w_rows, w_cols] = w.shape().as_slice()
                && let [_, s_cols] = s.shape().as_slice()
                && usize::try_from(tail_start + tail_rows).is_ok_and(|end| *w_rows >= end)
            {
                let q = oxil_backend::QuantArgs {
                    group_size: gs,
                    bits,
                    mode: "affine",
                };
                let (wc, sc) = (to_i32(*w_cols)?, to_i32(*s_cols)?);
                let tail_end = tail_start + tail_rows;
                let wp = backend.slice(w, &[0, 0], &[pre, wc])?;
                let sp = backend.slice(s, &[0, 0], &[pre, sc])?;
                let bp = backend.slice(b, &[0, 0], &[pre, sc])?;
                let lp = backend.quantized_matmul(&proposal_hs, &wp, &sp, Some(&bp), q)?;
                let wt = backend.slice(w, &[tail_start, 0], &[tail_end, wc])?;
                let st = backend.slice(s, &[tail_start, 0], &[tail_end, sc])?;
                let bt = backend.slice(b, &[tail_start, 0], &[tail_end, sc])?;
                let lt = backend.quantized_matmul(&proposal_hs, &wt, &st, Some(&bt), q)?;
                (backend.concat2(&lp, &lt, -1)?, pre, tail_start)
            } else {
                (target.lm_head.forward_qmm(backend, &proposal_hs)?, 0, 0)
            };
        self.selector.select_path(
            backend,
            &logits,
            &proposal_hs,
            anchor,
            temperature,
            uniforms,
            vocab_prefix,
            vocab_tail_start,
        )
    }
}
