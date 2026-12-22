//! Native Rust + Metal `Qwen4` Multi-Token Prediction (`Lightning MTP`) draft head model.

use std::path::Path;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape, TokenId};

use crate::ModelError;
use crate::config::{ModelArchitecture, ModelConfig, QuantizationMap, Qwen4MoeTextConfig};
use crate::qwen4::attention::FullAttentionLayer;
use crate::qwen4::cache::{AttentionLayerCache, LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::{KvQuantMode, reserve_attention_cache_typed};
use crate::qwen4::hyper_conn::GatedResidual;
use crate::qwen4::moe::SparseMoeLayer;
use crate::qwen4::{AttentionBranch, Qwen4DecoderLayer, Qwen4MoeModel};
use crate::weights::{EmbeddingWeights, LinearWeights, WeightStore};

/// Bundled 1-layer `Qwen4` Multi-Token Prediction draft head (`mtp.*`, 76 tensors).
///
/// Shares `embed_tokens` and `lm_head` with [`Qwen4MoeModel`] (`0` duplicate vocab memory) and
/// runs the exact same fused Metal `HC` / `QSA` / `TQ4` / `MoE` kernels as the target backbone.
pub struct MtpDraftModel {
    pub(super) hidden_size: usize,
    pub(super) hc_count: usize,
    eps: f32,
    pre_fc_norm_embedding: Tensor,
    pre_fc_norm_hidden: Tensor,
    fc_embedding: LinearWeights,
    fc_hidden: LinearWeights,
    layer: Qwen4DecoderLayer,
    hyper_connection_mixer: GatedResidual,
}

impl MtpDraftModel {
    /// Loads bundled `mtp.*` or `language_model.model.mtp.*` weights from `model_dir`, returning `Ok(None)` if absent.
    pub fn load_optional(model_dir: &Path) -> Result<Option<Self>, ModelError> {
        let model_cfg = ModelConfig::from_dir(model_dir)?;
        let ModelArchitecture::Qwen4Moe(text_cfg) = model_cfg.architecture else {
            return Ok(None);
        };
        let backend = MlxBackend::new()?;
        let mut store = WeightStore::open(model_dir)?;
        Self::load_optional_from_store(&backend, &mut store, &text_cfg, &model_cfg.quantization)
    }

    /// Loads bundled `mtp.*` weights from an already-open [`WeightStore`] without re-opening
    /// `.fitq` or `.safetensors` files.
    pub(crate) fn load_optional_from_store(
        backend: &MlxBackend,
        store: &mut WeightStore,
        text_cfg: &Qwen4MoeTextConfig,
        quant: &QuantizationMap,
    ) -> Result<Option<Self>, ModelError> {
        let mtp_prefix = if store.has_linear("mtp.fc_embedding") {
            "mtp"
        } else if store.has_linear("language_model.model.mtp.fc_embedding") {
            "language_model.model.mtp"
        } else if store.has_linear("model.language_model.mtp.fc_embedding") {
            "model.language_model.mtp"
        } else {
            return Ok(None);
        };

        let pre_fc_norm_embedding =
            store.take_tensor(&format!("{mtp_prefix}.pre_fc_norm_embedding.weight"))?;
        let pre_fc_norm_hidden =
            store.take_tensor(&format!("{mtp_prefix}.pre_fc_norm_hidden.weight"))?;
        let fc_embedding = store.take_linear(&format!("{mtp_prefix}.fc_embedding"), quant)?;
        let fc_hidden = store.take_linear(&format!("{mtp_prefix}.fc_hidden"), quant)?;

        let l0 = format!("{mtp_prefix}.layers.0");
        let attn_hc = GatedResidual::load(
            backend,
            store,
            &format!("{l0}.attn_hyper_connection"),
            text_cfg,
            quant,
            true,
        )?;
        let attn_branch = AttentionBranch::Full(FullAttentionLayer::load(
            backend,
            store,
            &format!("{l0}.self_attn"),
            text_cfg,
            quant,
        )?);
        let mlp_hc = GatedResidual::load(
            backend,
            store,
            &format!("{l0}.mlp_hyper_connection"),
            text_cfg,
            quant,
            true,
        )?;
        let mlp = SparseMoeLayer::load(backend, store, &format!("{l0}.mlp"), text_cfg, quant)?;
        let hyper_connection_mixer = GatedResidual::load(
            backend,
            store,
            &format!("{mtp_prefix}.hyper_connection_mixer"),
            text_cfg,
            quant,
            false,
        )?;
        let mut ev = backend.eval_batch();
        ev.push(&pre_fc_norm_embedding);
        ev.push(&pre_fc_norm_hidden);
        fc_embedding.push_eval(&mut ev);
        fc_hidden.push_eval(&mut ev);
        ev.eval()?;
        backend.clear_cache();

        Ok(Some(Self::from_parts(
            text_cfg,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            Qwen4DecoderLayer {
                ple: None,
                attn_hc,
                attn_branch,
                mlp_hc,
                mlp,
            },
            hyper_connection_mixer,
        )))
    }

    fn from_parts(
        cfg: &Qwen4MoeTextConfig,
        pre_fc_norm_embedding: Tensor,
        pre_fc_norm_hidden: Tensor,
        fc_embedding: LinearWeights,
        fc_hidden: LinearWeights,
        layer: Qwen4DecoderLayer,
        hyper_connection_mixer: GatedResidual,
    ) -> Self {
        Self {
            hidden_size: cfg.hidden_size,
            hc_count: cfg.hc_count,
            eps: cfg.rms_norm_eps,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            layer,
            hyper_connection_mixer,
        }
    }

    /// Allocates an empty 1-layer [`AttentionLayerCache`] for the MTP draft head.
    #[must_use]
    pub fn new_cache(&self, kv_mode: KvQuantMode) -> AttentionLayerCache {
        AttentionLayerCache {
            kv_mode,
            ..AttentionLayerCache::default()
        }
    }

    /// Prefills both the target model and MTP cache across `prompt_tokens` in bounded chunks,
    /// returning `(first_target_token, last_target_4stream_hidden)` ready for speculative decode.
    pub fn prefill_prompt(
        &self,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        prompt_tokens: &[TokenId],
        target_cache: &mut Qwen4Cache,
        mtp_cache: &mut AttentionLayerCache,
        chunk_size: usize,
    ) -> Result<(TokenId, Tensor), ModelError> {
        if prompt_tokens.is_empty() {
            return Err(ModelError::InvalidShape("prompt must not be empty".into()));
        }
        let act_f16 = model.act_is_f16(backend);
        target_cache.reserve_tokens_typed(backend, &model.config, prompt_tokens.len(), act_f16)?;
        let _ = reserve_attention_cache_typed(
            backend,
            mtp_cache,
            &model.config,
            prompt_tokens.len(),
            act_f16,
        )?;
        let step = chunk_size.max(1);
        let width = to_i32(self.hc_count * self.hidden_size)?;
        let mut prev_last_hidden: Option<Tensor> = None;
        let mut last_target_hidden: Option<Tensor> = None;
        let mut offset = 0usize;

        while offset < prompt_tokens.len() {
            let end = (offset + step).min(prompt_tokens.len());
            let chunk = &prompt_tokens[offset..end];
            let chunk_len = to_i32(chunk.len())?;
            let (hidden, _) = model.forward_hidden(backend, chunk, target_cache, 0)?;

            let mtp_pair = match prev_last_hidden.take() {
                None if chunk.len() >= 2 => {
                    let h_prefix =
                        backend.slice(&hidden, &[0, 0, 0], &[1, chunk_len - 1, width])?;
                    Some((h_prefix, &chunk[1..]))
                }
                None => None,
                Some(h_prev) => {
                    let h_in = if chunk.len() > 1 {
                        let h_prefix =
                            backend.slice(&hidden, &[0, 0, 0], &[1, chunk_len - 1, width])?;
                        backend.concat2(&h_prev, &h_prefix, 1)?
                    } else {
                        h_prev
                    };
                    Some((h_in, chunk))
                }
            };
            if let Some((mtp_h_in, mtp_toks)) = mtp_pair {
                let mtp_out = self.forward_hidden_step(
                    backend,
                    &mtp_h_in,
                    mtp_toks,
                    &model.embed_tokens,
                    mtp_cache,
                )?;
                backend.eval(&mtp_out)?;
            }

            let tail_h = backend.slice(&hidden, &[0, chunk_len - 1, 0], &[1, chunk_len, width])?;
            if end < prompt_tokens.len() {
                backend.eval(&tail_h)?;
                if end % 4096 < step {
                    backend.clear_cache();
                }
                prev_last_hidden = Some(tail_h);
            } else {
                last_target_hidden = Some(tail_h);
            }
            offset = end;
        }

        let last_h = last_target_hidden
            .ok_or_else(|| ModelError::InvalidShape("missing final target hidden".into()))?;
        let first_logits = model.logits_for_last_token(backend, &last_h)?;
        let first_id = u32::try_from(backend.argmax_last_token(&first_logits)?)
            .map_err(|_| ModelError::InvalidShape("negative argmax token id".into()))?;
        Ok((TokenId(first_id), last_h))
    }

    pub(super) fn draft_step_logits(
        &self,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        hidden_4s: &Tensor,
        tokens: &[TokenId],
        mtp_cache: &mut AttentionLayerCache,
        need_next_hidden: bool,
    ) -> Result<(Tensor, Option<Tensor>), ModelError> {
        let embed = &model.embed_tokens;
        let lm_head = &model.lm_head;
        let seq_len = tokens.len();
        let width = to_i32(self.hc_count * self.hidden_size)?;
        let (mixed, next_h) = if !need_next_hidden && seq_len <= 8 {
            let (after_attn, pending) =
                self.forward_decode_pending(backend, hidden_4s, tokens, embed, mtp_cache)?;
            let (last_a, last_p) = if seq_len > 1 {
                let l = to_i32(seq_len)?;
                let h = to_i32(self.hidden_size)?;
                let hc = to_i32(self.hc_count)?;
                let a = backend.slice(&after_attn, &[0, l - 1, 0], &[1, l, width])?;
                let p = match pending {
                    Some((b, inj)) => Some((
                        backend.slice(&b, &[0, l - 1, 0], &[1, l, h])?,
                        backend.slice(&inj, &[0, l - 1, 0], &[1, l, hc])?,
                    )),
                    None => None,
                };
                (a, p)
            } else {
                (after_attn, pending)
            };
            let mixed =
                self.hyper_connection_mixer
                    .mix_only_decode(backend, &last_a, last_p.as_ref())?;
            (mixed, None)
        } else {
            let out_h = self.forward_hidden_step(backend, hidden_4s, tokens, embed, mtp_cache)?;
            let last_h = if seq_len > 1 {
                let l = to_i32(seq_len)?;
                backend.slice(&out_h, &[0, l - 1, 0], &[1, l, width])?
            } else {
                out_h
            };
            let mixed = self
                .hyper_connection_mixer
                .mix_only_decode(backend, &last_h, None)?;
            (mixed, need_next_hidden.then_some(last_h))
        };
        let logits = lm_head.forward(backend, &mixed)?;
        Ok((logits, next_h))
    }

    pub(super) fn draft_step(
        &self,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        hidden_4s: &Tensor,
        tokens: &[TokenId],
        mtp_cache: &mut AttentionLayerCache,
        need_next_hidden: bool,
    ) -> Result<(TokenId, Option<Tensor>), ModelError> {
        let (logits, next_h) = self.draft_step_logits(
            model,
            backend,
            hidden_4s,
            tokens,
            mtp_cache,
            need_next_hidden,
        )?;
        let next_id = u32::try_from(backend.argmax_last_token(&logits)?)
            .map_err(|_| ModelError::InvalidShape("negative MTP argmax token id".into()))?;
        Ok((TokenId(next_id), next_h))
    }

    fn forward_decode_pending(
        &self,
        backend: &MlxBackend,
        hidden_4s: &Tensor,
        tokens: &[TokenId],
        embed: &EmbeddingWeights,
        mtp_cache: &mut AttentionLayerCache,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>), ModelError> {
        let fused_in = self.fuse_mtp_inputs(backend, hidden_4s, tokens, embed)?;
        let mut slot = LayerCache::Attention(std::mem::take(mtp_cache));
        let res = self
            .layer
            .forward_decode_step(backend, &fused_in, None, tokens, &mut slot);
        if let LayerCache::Attention(updated) = slot {
            *mtp_cache = updated;
        }
        res
    }

    fn fuse_mtp_inputs(
        &self,
        backend: &MlxBackend,
        hidden_4s: &Tensor,
        tokens: &[TokenId],
        embed: &EmbeddingWeights,
    ) -> Result<Tensor, ModelError> {
        let seq_len = tokens.len();
        let l = to_i32(seq_len)?;
        let h = to_i32(self.hidden_size)?;
        let hc = to_i32(self.hc_count)?;
        let ids: Vec<i32> = tokens
            .iter()
            .map(|t| {
                i32::try_from(t.0)
                    .map_err(|_| ModelError::InvalidShape("token id overflows i32".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let emb = if seq_len <= 8 {
            embed.forward_small_batch(backend, &ids)?
        } else {
            let id_t = backend.tensor_from_i32(&ids, &TensorShape::new(vec![1, seq_len]))?;
            embed.forward(backend, &id_t)?
        };
        let norm_e =
            backend.zero_centered_rms_norm_metal(&emb, &self.pre_fc_norm_embedding, 0, self.eps)?;
        let norm_h = backend.zero_centered_rms_norm_metal(
            hidden_4s,
            &self.pre_fc_norm_hidden,
            h,
            self.eps,
        )?;
        let e_proj = self.fc_embedding.forward(backend, &norm_e)?;
        let h_in = backend.reshape(&norm_h, &[1, l * hc, h])?;
        let h_proj = backend.reshape(&self.fc_hidden.forward(backend, &h_in)?, &[1, l, hc, h])?;
        let e_exp = backend.expand_dims(&e_proj, 2)?;
        Ok(backend.reshape(&backend.add(&h_proj, &e_exp)?, &[1, l, hc * h])?)
    }

    pub(super) fn forward_hidden_step(
        &self,
        backend: &MlxBackend,
        hidden_4s: &Tensor,
        tokens: &[TokenId],
        embed: &EmbeddingWeights,
        mtp_cache: &mut AttentionLayerCache,
    ) -> Result<Tensor, ModelError> {
        let fused_in = self.fuse_mtp_inputs(backend, hidden_4s, tokens, embed)?;
        let mut slot = LayerCache::Attention(std::mem::take(mtp_cache));
        let out_res = if tokens.len() <= 8 {
            self.layer
                .forward_decode_step(backend, &fused_in, None, tokens, &mut slot)
                .and_then(|(after_attn, pending)| match pending {
                    Some((branch, inj)) => {
                        GatedResidual::inject(backend, &after_attn, &branch, &inj)
                    }
                    None => Ok(after_attn),
                })
        } else {
            self.layer.forward(backend, &fused_in, tokens, &mut slot)
        };
        if let LayerCache::Attention(updated) = slot {
            *mtp_cache = updated;
        }
        out_res
    }
}

pub(super) fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}
