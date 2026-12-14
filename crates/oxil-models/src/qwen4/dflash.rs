//! `DFlash2` 5-layer causal sliding-window block-diffusion draft model.

use std::path::Path;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::dflash_config::{DFlashConfig, DFlashKvRing, DFlashTapMode};
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::dflash_layer::{DFlashDecoderLayer, maybe_quantize_linear};
use crate::qwen4::dflash_selector::{CandidateSelector, SelectedDraftPath};
use crate::weights::{LinearWeights, WeightStore};

/// Complete `DFlash2` block-diffusion speculative drafter sharing the target's `embed_tokens`
/// and `lm_head`.
pub struct DFlash2DraftModel {
    config: DFlashConfig,
    tap_mode: DFlashTapMode,
    quantized_q8: bool,
    fc: LinearWeights,
    hidden_norm: Tensor,
    layers: Vec<DFlashDecoderLayer>,
    norm: Tensor,
    selector: CandidateSelector,
    attn_scale: f32,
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
        let new_ctx_len = (ring.ctx_len + n).min(max_ctx);
        let keep_start = to_i32((ring.ctx_len + n).saturating_sub(max_ctx))?;
        let keep_end = to_i32(ring.ctx_len + n)?;

        for (layer, slot) in self.layers.iter().zip(ring.layers.iter_mut()) {
            let (k_rot, v_t) =
                layer.project_context_kv(backend, &ctx_h, &self.config, n, pos_i32)?;
            let (mut k_all, mut v_all) = match (slot.keys.take(), slot.values.take()) {
                (Some(prev_k), Some(prev_v)) => (
                    backend.concat2(&prev_k, &k_rot, 2)?,
                    backend.concat2(&prev_v, &v_t, 2)?,
                ),
                _ => (k_rot, v_t),
            };
            if ring.ctx_len + n > max_ctx {
                k_all = backend.slice(&k_all, &[0, 0, keep_start, 0], &[1, n_kv, keep_end, d])?;
                v_all = backend.slice(&v_all, &[0, 0, keep_start, 0], &[1, n_kv, keep_end, d])?;
            }
            slot.keys = Some(k_all);
            slot.values = Some(v_all);
        }
        ring.seq_pos = start_pos + n;
        ring.ctx_len = new_ctx_len;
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

        // Zero-flush 2-row embedding lookup (anchor + tiled MASK) avoiding 254 MB embed CB flush.
        let anchor_id = i32::try_from(anchor.0)
            .map_err(|_| ModelError::InvalidShape("anchor token id overflows i32".into()))?;
        let mask_id = i32::try_from(self.config.mask_token_id)
            .map_err(|_| ModelError::InvalidShape("mask_token_id overflows i32".into()))?;
        let anchor_row = backend.reshape(
            &target.embed_tokens.forward_single(backend, anchor_id)?,
            &[1, 1, hi],
        )?;
        let mask_row = backend.reshape(
            &target.embed_tokens.forward_single(backend, mask_id)?,
            &[1, 1, hi],
        )?;
        let mask_tiled = backend.tile(&mask_row, &[1, bi - 1, 1])?;
        let mut hidden = backend.concat2(&anchor_row, &mask_tiled, 1)?;

        for (layer, slot) in self.layers.iter().zip(ring.layers.iter()) {
            hidden = layer.forward_block(
                backend,
                &hidden,
                slot,
                &self.config,
                self.attn_scale,
                pos_offset,
            )?;
        }

        let normed = backend.rms_norm(&hidden, &self.norm, self.config.rms_norm_eps)?;
        let proposal_hs = backend.slice(&normed, &[0, 1, 0], &[1, bi, hi])?;
        let logits = target.lm_head.forward_qmm(backend, &proposal_hs)?;
        self.selector.select_path(
            backend,
            &logits,
            &proposal_hs,
            anchor,
            temperature,
            uniforms,
        )
    }
}
