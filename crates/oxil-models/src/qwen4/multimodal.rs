//! Multimodal (`image` + `video`) embedding splice and 3D `M-RoPE` chunked prefill for `Qwen4`.

use std::path::Path;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape, TokenId};

use crate::ModelError;
use crate::config::ModelConfig;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::{DFlashKvRing, DFlashTapMode};
use crate::qwen4::dflash_taps::{concat_taps, extract_hc_tap};
use crate::qwen4::hot_mtp::HotMtpState;
use crate::qwen4::hot_snap::materialize_hot_states;
use crate::qwen4::hyper_conn::GatedResidual;
use crate::qwen4::mrope::{VisualGrid, build_mrope_positions, compute_interleaved_mrope_cos_sin};
use crate::qwen4::mtp::MtpDraftModel;
use crate::qwen4::vision::Qwen4VisionTower;
use crate::qwen4::vision_mode::ResolvedVisionMode;
use crate::qwen4::{AttentionBranch, Qwen4DecoderLayer, Qwen4MoeModel};
use crate::vision_config::{VisionConfig, VisionSpecialTokens};
use crate::weights::WeightStore;

/// Encoded visual span ready to be spliced into a `Qwen4` prompt token stream.
#[derive(Clone)]
pub struct VisualSpan {
    /// Post-merger BF16 visual embeddings `[t * h * w, hidden_size]`.
    pub embeddings: Tensor,
    /// Post-merger 3D grid `(t, h_merged, w_merged)`.
    pub grid: VisualGrid,
}

impl Qwen4DecoderLayer {
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn forward_prefill_step_mrope(
        &self,
        backend: &MlxBackend,
        hyper: &Tensor,
        mut pending: Option<(Tensor, Tensor)>,
        tokens: &[TokenId],
        layer_cache: &mut LayerCache,
        tap: Option<(DFlashTapMode, usize, usize)>,
        mrope: Option<&(Tensor, Tensor)>,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>, Option<Tensor>), ModelError> {
        let base = if let (Some(ple), LayerCache::Gdn(gdn_cache)) = (&self.ple, &mut *layer_cache) {
            let materialized = match pending.take() {
                Some((branch, inj)) => GatedResidual::inject(backend, hyper, &branch, &inj)?,
                None => hyper.clone(),
            };
            let delta = ple.forward(backend, &materialized, tokens, gdn_cache)?;
            backend.add(&materialized, &delta)?
        } else {
            hyper.clone()
        };

        let (h_after_prev, attn_prep) = match pending {
            Some((branch, inj)) => self
                .attn_hc
                .prepare_with_inject(backend, &base, &branch, &inj)?,
            None => (base.clone(), self.attn_hc.prepare(backend, &base)?),
        };
        let captured = tap
            .map(|(m, hc, h)| {
                extract_hc_tap(backend, m, &h_after_prev, &attn_prep.mixed_input, hc, h)
            })
            .transpose()?;
        let attn_out = match (&self.attn_branch, layer_cache) {
            (AttentionBranch::Gdn(gdn), LayerCache::Gdn(c)) => {
                gdn.forward(backend, &attn_prep.mixed_input, c)?
            }
            (AttentionBranch::Full(fa), LayerCache::Attention(c)) => {
                fa.forward_with_mrope(backend, &attn_prep.mixed_input, c, mrope)?
            }
            _ => {
                return Err(ModelError::InvalidShape(
                    "cache slot kind does not match decoder layer kind".into(),
                ));
            }
        };

        let (after_attn, mlp_prep) = self.mlp_hc.prepare_with_inject(
            backend,
            &h_after_prev,
            &attn_out,
            &attn_prep.injection_weights,
        )?;
        let mlp_out = self.mlp.forward(backend, &mlp_prep.mixed_input)?;
        Ok((
            after_attn,
            Some((mlp_out, mlp_prep.injection_weights)),
            captured,
        ))
    }
}

impl Qwen4MoeModel {
    /// Returns `true` when this model supports multimodal image/video inputs (eager or lazy).
    #[must_use]
    pub const fn has_vision(&self) -> bool {
        self.vision_config.is_some()
    }

    /// Returns `true` when `vision_tower.*` BF16 weights (`~893 MB`) are currently resident in GPU RAM.
    #[must_use]
    pub const fn vision_resident(&self) -> bool {
        self.vision_tower.is_some()
    }

    /// Returns the resolved vision residency mode (`None` for text-only checkpoints without ViT).
    #[must_use]
    pub const fn vision_mode(&self) -> Option<ResolvedVisionMode> {
        self.vision_mode
    }

    /// Returns the parsed `ViT` configuration when vision is enabled (even before lazy load).
    #[must_use]
    pub const fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision_config.as_ref()
    }

    /// Returns a reference to the resident [`Qwen4VisionTower`], if currently loaded in GPU RAM.
    #[must_use]
    pub const fn vision_tower(&self) -> Option<&Qwen4VisionTower> {
        self.vision_tower.as_ref()
    }

    /// Lazily loads `vision_tower.*` BF16 weights from `model_dir` on first use and returns a reference.
    pub fn ensure_vision_loaded(
        &mut self,
        backend: &MlxBackend,
        model_dir: &Path,
    ) -> Result<&Qwen4VisionTower, ModelError> {
        if self.vision_tower.is_none() {
            let Some(cfg) = self.vision_config.as_ref() else {
                return Err(ModelError::InvalidShape(
                    "vision is disabled (--vision off) or this checkpoint has no vision_tower weights"
                        .into(),
                ));
            };
            let quant = ModelConfig::from_dir(model_dir)
                .map(|c| c.quantization)
                .unwrap_or_default();
            let mut store = WeightStore::open(model_dir)?;
            let loaded =
                Qwen4VisionTower::load_optional_with_quant(backend, &mut store, Some(cfg), &quant)?
                    .ok_or_else(|| {
                        ModelError::MissingWeight(
                            "vision_tower.patch_embed.proj.weight (or model.visual.patch_embed.proj.weight)"
                                .into(),
                        )
                    })?;
            drop(store);
            backend.clear_cache();
            self.vision_tower = Some(loaded);
        }
        self.vision_tower
            .as_ref()
            .ok_or_else(|| ModelError::InvalidShape("vision_tower missing after lazy load".into()))
    }

    /// Evicts resident `vision_tower.*` BF16 weights (`~893 MB`) from GPU RAM and clears MLX cache.
    /// Returns `true` if weights were resident and released.
    pub fn evict_vision_tower(&mut self, backend: &MlxBackend) -> bool {
        if self.vision_tower.take().is_some() {
            backend.clear_cache();
            true
        } else {
            false
        }
    }

    /// Returns this model's special multimodal token IDs (`<|vision_start|>`, `<|image_pad|>`, ...).
    #[must_use]
    pub const fn vision_tokens(&self) -> VisionSpecialTokens {
        self.vision_tokens
    }

    /// Prefills a multimodal prompt (text + images/videos) with exact 3D interleaved `M-RoPE`,
    /// populating `cache`, optional `HotMtpState`, and optional `DFlashKvRing` so decoding and
    /// follow-up `HotSession` text turns run at full `DFlash2`/`MTP` speed.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_multimodal(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        visual_spans: &[VisualSpan],
        cache: &mut Qwen4Cache,
        mut mtp_ctx: Option<(&MtpDraftModel, &mut HotMtpState)>,
        mut dflash_ctx: Option<(&DFlash2DraftModel, &mut DFlashKvRing)>,
        reserve_total_tokens: usize,
    ) -> Result<(Tensor, Tensor), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidShape(
                "multimodal prompt tokens must not be empty".into(),
            ));
        }
        let start_kv = cache.offset();
        let start_rope = (to_i32(start_kv)? + cache.mrope_position_delta()).max(0);
        let grids: Vec<VisualGrid> = visual_spans.iter().map(|s| s.grid).collect();
        let mrope_pos =
            build_mrope_positions(tokens, &grids, self.vision_tokens, start_rope, start_kv)?;

        let total_after = start_kv + tokens.len();
        let reserve = reserve_total_tokens.max(total_after);
        cache.reserve_tokens(backend, &self.config, reserve)?;
        if let Some((_, ms)) = mtp_ctx.as_mut() {
            ms.reserve(backend, self, reserve)?;
        }

        let embedded = self.splice_visual_embeddings(backend, tokens, visual_spans)?;
        let dflash_tap_start = dflash_ctx.as_ref().map_or(usize::MAX, |(_, r)| {
            tokens.len().saturating_sub(r.max_ctx_tokens())
        });
        let h_dim = to_i32(self.config.hidden_size)?;
        let rotary_dim = self.config.rotary_dim();
        let mrope_section = self.config.rope_parameters.mrope_section;
        let rope_theta = self.config.rope_parameters.rope_theta;

        let step_cap = self.live_prefill_step_tokens(backend);
        let mut offset = 0usize;
        let mut last_chunk_hidden: Option<Tensor> = None;
        while offset < tokens.len() {
            let end = (offset + step_cap).min(tokens.len());
            let sub_toks = &tokens[offset..end];
            let sub_emb = backend.slice(
                &embedded,
                &[0, to_i32(offset)?, 0],
                &[1, to_i32(end)?, h_dim],
            )?;
            let (cos, sin) = compute_interleaved_mrope_cos_sin(
                backend,
                &mrope_pos.pos_t[offset..end],
                &mrope_pos.pos_h[offset..end],
                &mrope_pos.pos_w[offset..end],
                rotary_dim,
                mrope_section,
                rope_theta,
            )?;
            let tap_ids: &[usize] = match dflash_ctx.as_ref() {
                Some((df, _)) if end > dflash_tap_start => &df.config().target_layer_ids,
                _ => &[],
            };
            let tap_mode = dflash_ctx
                .as_ref()
                .map_or(DFlashTapMode::LayerOutputMean, |(df, _)| df.tap_mode());
            let (h, maybe_taps) = self.forward_embedded_mrope(
                backend,
                &sub_emb,
                sub_toks,
                cache,
                &(cos, sin),
                tap_ids,
                tap_mode,
            )?;
            if let Some((mtp, ms)) = mtp_ctx.as_mut() {
                ms.ingest_prefill_substep(mtp, self, backend, &h, sub_toks)?;
            }
            if let Some((df, ring)) = dflash_ctx.as_mut() {
                if let Some(taps) = maybe_taps.as_ref() {
                    df.append_context_hidden(backend, taps, ring)?;
                } else {
                    ring.advance_skipped_prefix(sub_toks.len());
                }
            }
            if end < tokens.len() {
                backend.eval(&h)?;
                cache.materialize(backend)?;
                if let Some((_, ms)) = mtp_ctx.as_ref() {
                    ms.materialize(backend)?;
                }
                backend.clear_cache();
            }
            last_chunk_hidden = Some(h);
            offset = end;
        }

        cache.set_mrope_position_delta(mrope_pos.position_delta);
        let final_h = last_chunk_hidden
            .ok_or_else(|| ModelError::InvalidShape("missing multimodal hidden".into()))?;
        let shape = final_h.shape();
        let seq_len = to_i32(shape.get(1).copied().unwrap_or(1))?;
        let width = to_i32(shape.get(2).copied().unwrap_or(1))?;
        let last_hidden = if seq_len > 1 {
            backend.slice(&final_h, &[0, seq_len - 1, 0], &[1, seq_len, width])?
        } else {
            final_h
        };
        let logits = self.logits_for_last_token(backend, &last_hidden)?;
        materialize_hot_states(
            backend,
            cache,
            mtp_ctx.as_ref().map(|(_, s)| &**s),
            dflash_ctx.as_ref().map(|(_, r)| &**r),
        )?;
        Ok((logits, last_hidden))
    }

    fn splice_visual_embeddings(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        visual_spans: &[VisualSpan],
    ) -> Result<Tensor, ModelError> {
        let ids: Vec<i32> = tokens
            .iter()
            .map(|t| to_i32(t.0 as usize))
            .collect::<Result<_, _>>()?;
        let id_t = backend.tensor_from_i32(&ids, &TensorShape::new(vec![1, tokens.len()]))?;
        let text_emb = self.embed_tokens.forward(backend, &id_t)?;
        if visual_spans.is_empty() {
            return Ok(text_emb);
        }

        let sp = self.vision_tokens;
        let h_dim = to_i32(self.config.hidden_size)?;
        let mut parts: Vec<Tensor> = Vec::new();
        let mut cursor = 0usize;
        let mut span_idx = 0usize;
        let mut i = 0usize;
        while i < tokens.len() {
            let tid = tokens[i].0;
            if tid == sp.image_token_id || tid == sp.video_token_id {
                if i > cursor {
                    parts.push(backend.slice(
                        &text_emb,
                        &[0, to_i32(cursor)?, 0],
                        &[1, to_i32(i)?, h_dim],
                    )?);
                }
                let mut run_end = i + 1;
                while run_end < tokens.len() && tokens[run_end].0 == tid {
                    run_end += 1;
                }
                let span = visual_spans.get(span_idx).ok_or_else(|| {
                    ModelError::InvalidShape(format!("missing VisualSpan #{span_idx}"))
                })?;
                span_idx += 1;
                let run_len = run_end - i;
                let emb_rows = span.embeddings.shape().first().copied().unwrap_or(0);
                if emb_rows != run_len {
                    return Err(ModelError::InvalidShape(format!(
                        "visual span #{span_idx} rows {emb_rows} != pad run {run_len}"
                    )));
                }
                let vis_3d = backend.reshape(
                    &backend.cast_like(&span.embeddings, &text_emb)?,
                    &[1, to_i32(run_len)?, h_dim],
                )?;
                parts.push(vis_3d);
                cursor = run_end;
                i = run_end;
            } else {
                i += 1;
            }
        }
        if cursor < tokens.len() {
            parts.push(backend.slice(
                &text_emb,
                &[0, to_i32(cursor)?, 0],
                &[1, to_i32(tokens.len())?, h_dim],
            )?);
        }
        concat_axis1_tree(backend, &parts)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_embedded_mrope(
        &self,
        backend: &MlxBackend,
        embedded: &Tensor,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        mrope: &(Tensor, Tensor),
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
    ) -> Result<(Tensor, Option<Tensor>), ModelError> {
        let hc = to_i32(self.config.hc_count)?;
        let mut hidden = backend.tile(embedded, &[1, 1, hc])?;
        let mut pending: Option<(Tensor, Tensor)> = None;
        let mut taps = Vec::with_capacity(tap_layers.len());
        for (idx, (layer, slot)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            let tap_arg = (idx > 0 && tap_layers.contains(&(idx - 1))).then_some((
                tap_mode,
                self.config.hc_count,
                self.config.hidden_size,
            ));
            let (next_h, next_p, maybe_tap) = layer.forward_prefill_step_mrope(
                backend,
                &hidden,
                pending,
                tokens,
                slot,
                tap_arg,
                Some(mrope),
            )?;
            hidden = next_h;
            pending = next_p;
            if let Some(t) = maybe_tap {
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
        Ok((hidden, tapped))
    }
}

fn concat_axis1_tree(backend: &MlxBackend, items: &[Tensor]) -> Result<Tensor, ModelError> {
    if items.is_empty() {
        return Err(ModelError::InvalidShape("empty embedding parts".into()));
    }
    Ok(backend.concat_many(items, 1)?)
}

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}
