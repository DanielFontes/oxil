//! Qwen4 target layer tap extraction and trailing-window prefill for `DFlash2`.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape, TokenId};

use crate::ModelError;
use crate::qwen4::attention::QsaStepCapture;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::{DFlashKvRing, DFlashTapMode};
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::hyper_conn::GatedResidual;
use crate::qwen4::hypic_probe::PendingGdnCapture;
use crate::qwen4::spec_verify::VerifyState;
use crate::qwen4::{CaptureOptions, Qwen4MoeModel};

/// Extracts one `[1, L, H]` target feature tap from a 4-stream HC boundary.
pub(super) fn extract_hc_tap(
    backend: &MlxBackend,
    mode: DFlashTapMode,
    hyper_after_prev: &Tensor,
    mixed_input: &Tensor,
    hc_count: usize,
    hidden_size: usize,
) -> Result<Tensor, ModelError> {
    match mode {
        DFlashTapMode::PostNextHcMix => Ok(mixed_input.clone()),
        DFlashTapMode::LayerOutputMean => {
            let l = hyper_after_prev.shape().get(1).copied().unwrap_or(1);
            let reshaped = backend.reshape(
                hyper_after_prev,
                &[1, to_i32(l)?, to_i32(hc_count)?, to_i32(hidden_size)?],
            )?;
            Ok(backend.mean_axis(&reshaped, 2, false)?)
        }
    }
}

/// Concatenates captured `[1, L, H]` target taps along axis 2 into `[1, L, K * H]`.
pub(super) fn concat_taps(backend: &MlxBackend, taps: &[Tensor]) -> Result<Tensor, ModelError> {
    if taps.is_empty() {
        return Err(ModelError::InvalidShape("empty tap list".into()));
    }
    Ok(backend.concat_many(taps, 2)?)
}

impl Qwen4MoeModel {
    /// Runs embedding and all 40 decoder layers, optionally capturing concatenated `DFlash2` taps.
    #[allow(clippy::type_complexity)]
    pub(super) fn forward_hidden_tapped(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        probe_layers: usize,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
    ) -> Result<(Tensor, Vec<Vec<f32>>, Option<Tensor>), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidShape(
                "tokens slice must not be empty".into(),
            ));
        }
        if tokens.len() > 1
            && probe_layers == 0
            && self.direct_prefill_active(backend)
            && let Some((h, t)) = self.try_forward_prefill_direct(
                backend,
                tokens,
                cache,
                tap_layers,
                tap_mode,
                crate::qwen4::direct_prefill::DirectPrefillHints::for_serving(
                    tap_layers.is_empty(),
                    true,
                ),
            )?
        {
            return Ok((h, Vec::new(), t));
        }
        self.forward_hidden_tapped_mlx(backend, tokens, cache, probe_layers, tap_layers, tap_mode)
    }

    /// Runs the legacy `libmlx` prefill/hidden path directly (used as fallback & parity oracle).
    #[allow(clippy::type_complexity)]
    pub(super) fn forward_hidden_tapped_mlx(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        probe_layers: usize,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
    ) -> Result<(Tensor, Vec<Vec<f32>>, Option<Tensor>), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidShape(
                "tokens slice must not be empty".into(),
            ));
        }
        let ids: Vec<i32> = tokens
            .iter()
            .map(|t| {
                i32::try_from(t.0)
                    .map_err(|_| ModelError::InvalidShape("token id overflows i32".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let id_tensor = backend.tensor_from_i32(&ids, &TensorShape::new(vec![1, tokens.len()]))?;
        let embedded = self.embed_tokens.forward(backend, &id_tensor)?;
        let mut probes = Vec::new();
        if probe_layers > 0 {
            probes.push(
                backend
                    .slice(&embedded, &[0, 0, 0], &[1, 1, 4])?
                    .to_vec_f32()?,
            );
        }
        let hc = to_i32(self.config.hc_count)?;
        let mut hidden = backend.tile(&embedded, &[1, 1, hc])?;
        let seq_len = to_i32(tokens.len())?;

        let mut pending: Option<(Tensor, Tensor)> = None;
        let mut taps = Vec::with_capacity(tap_layers.len());
        for (idx, (layer, slot)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            let tap_arg = (idx > 0 && tap_layers.contains(&(idx - 1))).then_some((
                tap_mode,
                self.config.hc_count,
                self.config.hidden_size,
            ));
            let (next_h, next_p, maybe_tap) = layer
                .forward_prefill_step_tapped(backend, &hidden, pending, tokens, slot, tap_arg)?;
            hidden = next_h;
            pending = next_p;
            if let Some(t) = maybe_tap {
                taps.push(t);
            }
            if idx < probe_layers {
                let materialized = match pending.take() {
                    Some((branch, inj)) => GatedResidual::inject(backend, &hidden, &branch, &inj)?,
                    None => hidden.clone(),
                };
                hidden = materialized;
                probes.push(
                    backend
                        .slice(&hidden, &[0, seq_len - 1, 0], &[1, seq_len, 4])?
                        .to_vec_f32()?,
                );
            }
        }
        if let Some((branch, inj)) = pending {
            hidden = GatedResidual::inject(backend, &hidden, &branch, &inj)?;
        }
        if tap_layers.contains(&(self.layers.len().saturating_sub(1))) {
            let mixed = self.hyper_connection_mixer.mix_only(backend, &hidden)?;
            taps.push(extract_hc_tap(
                backend,
                tap_mode,
                &hidden,
                &mixed,
                self.config.hc_count,
                self.config.hidden_size,
            )?);
        }
        let tapped = (!taps.is_empty())
            .then(|| concat_taps(backend, &taps))
            .transpose()?;
        Ok((hidden, probes, tapped))
    }

    /// Runs capturing prefill substep while also tapping `tap_layers` for `DFlash2` context KV
    /// (zero extra GPU compute since `PostNextHcMix` clones `attn_prep.mixed_input` directly).
    #[allow(clippy::type_complexity)]
    pub(super) fn forward_hidden_capturing_tapped(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        opts: CaptureOptions,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
    ) -> Result<
        (
            Tensor,
            Vec<QsaStepCapture>,
            Vec<PendingGdnCapture>,
            Option<Tensor>,
        ),
        ModelError,
    > {
        let mut hidden = self.embed_and_tile(backend, tokens)?;
        let mut pending: Option<(Tensor, Tensor)> = None;
        let mut qsa_layers = Vec::with_capacity(self.config.full_attention_layer_count());
        let mut gdn_layers = Vec::with_capacity(if opts.capture_gdn {
            self.config.linear_layer_count()
        } else {
            0
        });
        let mut taps = Vec::with_capacity(tap_layers.len());
        for (idx, (layer, slot)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            let tap_arg = (idx > 0 && tap_layers.contains(&(idx - 1))).then_some((
                tap_mode,
                self.config.hc_count,
                self.config.hidden_size,
            ));
            let step =
                layer.forward_capturing(backend, &hidden, pending, tokens, slot, opts, tap_arg)?;
            hidden = step.hidden;
            pending = step.pending;
            if let Some(q) = step.qsa_cap {
                qsa_layers.push(q);
            }
            if let Some(g) = step.gdn_cap {
                gdn_layers.push(g);
            }
            if let Some(t) = step.tap {
                taps.push(t);
            }
        }
        if let Some((branch, inj)) = pending {
            hidden = GatedResidual::inject(backend, &hidden, &branch, &inj)?;
        }
        if tap_layers.contains(&(self.layers.len().saturating_sub(1))) {
            let mixed = self.hyper_connection_mixer.mix_only(backend, &hidden)?;
            taps.push(extract_hc_tap(
                backend,
                tap_mode,
                &hidden,
                &mixed,
                self.config.hc_count,
                self.config.hidden_size,
            )?);
        }
        let tapped = (!taps.is_empty())
            .then(|| concat_taps(backend, &taps))
            .transpose()?;
        Ok((hidden, qsa_layers, gdn_layers, tapped))
    }

    /// Prefills `tokens` in `chunk_size` steps, capturing `DFlash2` target taps ONLY for the
    /// trailing `<= sliding_window - block_size` tokens so long prefills stay `O(1)` in draft RAM.
    pub fn prefill_for_dflash(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        chunk_size: usize,
        cache: &mut Qwen4Cache,
        dflash: &DFlash2DraftModel,
        ring: &mut DFlashKvRing,
    ) -> Result<Tensor, ModelError> {
        let total = tokens.len();
        let step_len = if chunk_size == 0 { total } else { chunk_size };
        let tap_start_global = total.saturating_sub(ring.max_ctx_tokens());
        let mut last_hidden: Option<Tensor> = None;
        let mut offset = 0usize;
        while offset < total {
            let end = (offset + step_len).min(total);
            let need_taps = end > tap_start_global;
            let tap_ids: &[usize] = if need_taps {
                &dflash.config().target_layer_ids
            } else {
                &[]
            };
            let (h, _, maybe_taps) = self.forward_hidden_tapped(
                backend,
                &tokens[offset..end],
                cache,
                0,
                tap_ids,
                dflash.tap_mode(),
            )?;
            if let Some(taps) = maybe_taps {
                dflash.append_context_hidden(backend, &taps, ring)?;
            } else {
                ring.advance_skipped_prefix(end - offset);
            }
            cache.materialize(backend)?;
            if end < total {
                backend.clear_cache();
            }
            last_hidden = Some(h);
            offset = end;
        }
        let h = last_hidden
            .ok_or_else(|| ModelError::InvalidShape("empty prompt in prefill_for_dflash".into()))?;
        self.logits_for_last_token(backend, &h)
    }

    /// Runs batched speculative verification returning raw `[1, L, vocab_size]` logits,
    /// `final_hidden` `[1, L, HC*H]`, and rollback state.
    pub(super) fn forward_verify_batch_logits(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
    ) -> Result<(Tensor, Tensor, VerifyState), ModelError> {
        let (l, h, s, _) = self.forward_verify_batch_tapped(
            backend,
            tokens,
            cache,
            &[],
            DFlashTapMode::LayerOutputMean,
        )?;
        Ok((l, h, s))
    }

    /// Runs batched speculative verification (`1 <= tokens.len() <= 8`).
    pub(super) fn forward_verify_batch(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
    ) -> Result<(Vec<TokenId>, Tensor, VerifyState), ModelError> {
        let (logits, hidden, state) = self.forward_verify_batch_logits(backend, tokens, cache)?;
        let mut argmax = Vec::with_capacity(tokens.len());
        for id in backend.argmax_tokens(&logits)? {
            argmax.push(TokenId(u32::try_from(id).map_err(|_| {
                ModelError::InvalidShape("negative argmax token id".into())
            })?));
        }
        Ok((argmax, hidden, state))
    }
}
