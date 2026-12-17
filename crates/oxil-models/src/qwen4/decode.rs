//! Fused 1-token decode loop threading deferred Hyper-Connection residual writes across layers.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::attention::FullAttentionLayer;
use crate::qwen4::attention::QsaStepCapture;
use crate::qwen4::cache::{AttentionLayerCache, GdnLayerCache, LayerCache, Qwen4Cache};
use crate::qwen4::dflash_config::DFlashTapMode;
use crate::qwen4::dflash_taps::extract_hc_tap;
use crate::qwen4::gdn::GatedDeltaNetLayer;
use crate::qwen4::hyper_conn::GatedResidual;
use crate::qwen4::hypic_probe::PendingGdnCapture;
use crate::qwen4::{AttentionBranch, CaptureOptions, Qwen4DecoderLayer, Qwen4MoeModel};

/// Exact `O(1)` rollback snapshot for a single [`AttentionLayerCache`].
#[derive(Clone)]
pub(super) struct AttnRollbackSnap {
    pub(super) offset: usize,
    mrope_position_delta: i32,
    raw_index_len: usize,
    raw_index_tail_len: usize,
    raw_index_tail: Option<Tensor>,
    pooled_blocks: usize,
    quest_pages: usize,
}

impl AttnRollbackSnap {
    /// Returns device bytes retained by the trailing unpooled QSA indexer slice.
    #[must_use]
    pub(super) fn nbytes(&self) -> u64 {
        self.raw_index_tail
            .as_ref()
            .map_or(0, |t| t.nbytes().as_bytes())
    }
}

/// Captures an `O(1)` metadata + tail snapshot before speculative writes to `cache`.
pub(super) fn snapshot_attn_cache(cache: &AttentionLayerCache) -> AttnRollbackSnap {
    AttnRollbackSnap {
        offset: cache.offset,
        mrope_position_delta: cache.mrope_position_delta,
        raw_index_len: cache.raw_index_len,
        raw_index_tail_len: cache.raw_index_tail_len,
        raw_index_tail: cache.raw_index_tail.clone(),
        pooled_blocks: cache.pooled_blocks,
        quest_pages: cache.quest_pages,
    }
}

/// Restores `cache` back to `snap` in `O(1)` (`0` GPU ops, used for MTP draft rollback).
pub(super) fn restore_attn_cache_exact(cache: &mut AttentionLayerCache, snap: AttnRollbackSnap) {
    cache.offset = snap.offset;
    cache.mrope_position_delta = snap.mrope_position_delta;
    cache.raw_index_len = snap.raw_index_len;
    cache.raw_index_tail_len = snap.raw_index_tail_len;
    cache.raw_index_tail = snap.raw_index_tail;
    cache.pooled_blocks = snap.pooled_blocks;
    cache.quest_pages = snap.quest_pages;
}

/// Zero-replay fast path for `keep >= 1` QSA rollback (avoids re-running `qsa_pool_aligned`
/// and `slice_update_inplace` on `pooled_index_keys` / `quest_bounds`).
///
/// Every complete block in `[snap.raw_index_len .. snap.raw_index_len + keep)` was already
/// pooled in exact chronological order during `forward_verify_fused`, so rollback only trims
/// metadata counters and slices the trailing `< compress_ratio` unpooled keys.
pub(super) fn try_rollback_attn_fast(
    backend: &MlxBackend,
    cache: &mut AttentionLayerCache,
    snap: &AttnRollbackSnap,
    new_raw_index_keys: &Tensor,
    keep: usize,
    compress_ratio: usize,
) -> Result<bool, ModelError> {
    if compress_ratio <= 1 || keep == 0 {
        return Ok(false);
    }
    let total_tail = snap.raw_index_tail_len + keep;
    let kept_new_blocks = total_tail / compress_ratio;
    let target_pooled = snap.pooled_blocks + kept_new_blocks;
    if cache.pooled_blocks < target_pooled {
        return Ok(false);
    }
    let rem = total_tail % compress_ratio;
    let idx_dim = i32::try_from(new_raw_index_keys.shape().get(2).copied().unwrap_or(128))
        .map_err(|_| ModelError::InvalidShape("idx_dim overflows i32".into()))?;
    let next_tail = if rem == 0 {
        None
    } else if kept_new_blocks == 0 {
        let kept = backend.slice(
            new_raw_index_keys,
            &[0, 0, 0],
            &[1, to_i32_dec(keep)?, idx_dim],
        )?;
        Some(match snap.raw_index_tail.as_ref() {
            Some(tail) if snap.raw_index_tail_len > 0 => {
                let tail_cap = tail.shape().get(1).copied().unwrap_or(0);
                let active_tail = if tail_cap > snap.raw_index_tail_len {
                    backend.slice(
                        tail,
                        &[0, 0, 0],
                        &[1, to_i32_dec(snap.raw_index_tail_len)?, idx_dim],
                    )?
                } else {
                    tail.clone()
                };
                backend.concat2(&active_tail, &kept, 1)?
            }
            _ => kept,
        })
    } else {
        let start = to_i32_dec(keep - rem)?;
        let end = to_i32_dec(keep)?;
        Some(backend.slice(new_raw_index_keys, &[0, start, 0], &[1, end, idx_dim])?)
    };
    cache.offset = snap.offset + keep;
    cache.mrope_position_delta = snap.mrope_position_delta;
    cache.raw_index_len = snap.raw_index_len + keep;
    cache.pooled_blocks = target_pooled;
    cache.quest_pages = cache.quest_pages.min(target_pooled / 16);
    cache.raw_index_tail_len = rem;
    cache.raw_index_tail = next_tail;
    Ok(true)
}

pub(super) struct GdnReplayInputs {
    pub(super) prev_state: Option<Tensor>,
    pub(super) q_norm: Tensor,
    pub(super) k_norm: Tensor,
    pub(super) values: Tensor,
    pub(super) decay: Tensor,
    pub(super) beta: Tensor,
}

/// Lazy rollback snapshot for one `GatedDeltaNet` layer (`0` GPU work on full acceptance).
pub(super) struct GdnVerifySnap {
    pub(super) prev_conv: Tensor,
    pub(super) fused_qkv: Tensor,
    pub(super) state_after_1: Option<Tensor>,
    pub(super) replay: Option<GdnReplayInputs>,
}

pub(super) fn rollback_gdn_to_keep(
    backend: &MlxBackend,
    gdn: &GatedDeltaNetLayer,
    cache: &mut GdnLayerCache,
    snap: &GdnVerifySnap,
    keep: usize,
) -> Result<(), ModelError> {
    let k = to_i32_dec(keep)?;
    let sl = to_i32_dec(gdn.conv_kernel_size - 1)?;
    let cd = to_i32_dec((2 * gdn.num_k_heads + gdn.num_v_heads) * gdn.head_k_dim)?;

    if keep == 1
        && let Some(s1) = snap.state_after_1.as_ref()
    {
        cache.recurrent_state = Some(s1.clone());
    } else if let Some(r) = snap.replay.as_ref() {
        if (1..=8).contains(&keep) && gdn.head_k_dim == 128 && gdn.head_v_dim == 128 {
            let next_s = backend.gdn_verify_rollback(
                &r.k_norm,
                &r.values,
                &r.decay,
                &r.beta,
                r.prev_state.as_ref(),
                k,
            )?;
            cache.recurrent_state = Some(next_s);
        } else {
            let (hk, hv, d) = (
                to_i32_dec(gdn.num_k_heads)?,
                to_i32_dec(gdn.num_v_heads)?,
                to_i32_dec(gdn.head_k_dim)?,
            );
            let q_k = backend.slice(&r.q_norm, &[0, 0, 0, 0], &[1, k, hk, d])?;
            let k_k = backend.slice(&r.k_norm, &[0, 0, 0, 0], &[1, k, hk, d])?;
            let v_k = backend.slice(&r.values, &[0, 0, 0, 0], &[1, k, hv, d])?;
            let g_k = backend.slice(&r.decay, &[0, 0, 0], &[1, k, hv])?;
            let b_k = backend.slice(&r.beta, &[0, 0, 0], &[1, k, hv])?;
            let step =
                backend.gated_delta_update(&q_k, &k_k, &v_k, &g_k, &b_k, r.prev_state.as_ref())?;
            cache.recurrent_state = Some(step.next_state);
        }
    }

    let kept_qkv = backend.slice(&snap.fused_qkv, &[0, 0, 0], &[1, k, cd])?;
    cache.conv_state = Some(if k < sl {
        let prev_tail = backend.slice(&snap.prev_conv, &[0, k, 0], &[1, sl, cd])?;
        backend.concat2(&prev_tail, &kept_qkv, 1)?
    } else {
        let conv_cat = backend.concat2(&snap.prev_conv, &kept_qkv, 1)?;
        backend.slice(&conv_cat, &[0, k, 0], &[1, k + sl, cd])?
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rollback_gdn_to_tree_indices(
    backend: &MlxBackend,
    gdn: &GatedDeltaNetLayer,
    cache: &mut GdnLayerCache,
    snap: &GdnVerifySnap,
    trunk_len: usize,
    fork_idx: usize,
    node_indices: &[usize],
) -> Result<(), ModelError> {
    let keep = node_indices.len();
    let used_alt = keep > fork_idx + 1 && node_indices[fork_idx + 1] == trunk_len;
    if !used_alt {
        if keep == trunk_len {
            return Ok(());
        }
        return rollback_gdn_to_keep(backend, gdn, cache, snap, keep);
    }
    let alt_keep = keep - (fork_idx + 1);
    let fi1 = to_i32_dec(fork_idx + 1)?;
    let tl = to_i32_dec(trunk_len)?;
    let ae = to_i32_dec(trunk_len + alt_keep)?;
    let k = to_i32_dec(keep)?;
    let sl = to_i32_dec(gdn.conv_kernel_size - 1)?;
    let cd = to_i32_dec((2 * gdn.num_k_heads + gdn.num_v_heads) * gdn.head_k_dim)?;

    let gather_3d = |t: &Tensor, d2: i32| -> Result<Tensor, ModelError> {
        let a = backend.slice(t, &[0, 0, 0], &[1, fi1, d2])?;
        let b = backend.slice(t, &[0, tl, 0], &[1, ae, d2])?;
        Ok(backend.concat2(&a, &b, 1)?)
    };
    let gather_4d = |t: &Tensor, d2: i32, d3: i32| -> Result<Tensor, ModelError> {
        let a = backend.slice(t, &[0, 0, 0, 0], &[1, fi1, d2, d3])?;
        let b = backend.slice(t, &[0, tl, 0, 0], &[1, ae, d2, d3])?;
        Ok(backend.concat2(&a, &b, 1)?)
    };

    if let Some(r) = snap.replay.as_ref() {
        let (hk, hv, d) = (
            to_i32_dec(gdn.num_k_heads)?,
            to_i32_dec(gdn.num_v_heads)?,
            to_i32_dec(gdn.head_k_dim)?,
        );
        let k_sel = gather_4d(&r.k_norm, hk, d)?;
        let v_sel = gather_4d(&r.values, hv, d)?;
        let g_sel = gather_3d(&r.decay, hv)?;
        let b_sel = gather_3d(&r.beta, hv)?;
        if (1..=8).contains(&keep) && gdn.head_k_dim == 128 && gdn.head_v_dim == 128 {
            let next_s = backend.gdn_verify_rollback(
                &k_sel,
                &v_sel,
                &g_sel,
                &b_sel,
                r.prev_state.as_ref(),
                k,
            )?;
            cache.recurrent_state = Some(next_s);
        } else {
            let q_sel = gather_4d(&r.q_norm, hk, d)?;
            let step = backend.gated_delta_update(
                &q_sel,
                &k_sel,
                &v_sel,
                &g_sel,
                &b_sel,
                r.prev_state.as_ref(),
            )?;
            cache.recurrent_state = Some(step.next_state);
        }
    }

    let kept_qkv = gather_3d(&snap.fused_qkv, cd)?;
    cache.conv_state = Some(if k < sl {
        let prev_tail = backend.slice(&snap.prev_conv, &[0, k, 0], &[1, sl, cd])?;
        backend.concat2(&prev_tail, &kept_qkv, 1)?
    } else {
        let conv_cat = backend.concat2(&snap.prev_conv, &kept_qkv, 1)?;
        backend.slice(&conv_cat, &[0, k, 0], &[1, k + sl, cd])?
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn commit_attention_tree(
    backend: &MlxBackend,
    fa: &FullAttentionLayer,
    cache: &mut AttentionLayerCache,
    snap: AttnRollbackSnap,
    new_raw_index_keys: &Tensor,
    trunk_len: usize,
    fork_idx: usize,
    node_indices: &[usize],
) -> Result<(), ModelError> {
    let keep = node_indices.len();
    let used_alt = keep > fork_idx + 1 && node_indices[fork_idx + 1] == trunk_len;
    let idx_dim = to_i32_dec(new_raw_index_keys.shape().get(2).copied().unwrap_or(128))?;
    let kept_raw = if used_alt {
        let alt_keep = keep - (fork_idx + 1);
        fa.compact_alt_kv_slots(backend, cache, snap.offset, trunk_len, fork_idx, alt_keep)?;
        let a = backend.slice(
            new_raw_index_keys,
            &[0, 0, 0],
            &[1, to_i32_dec(fork_idx + 1)?, idx_dim],
        )?;
        let b = backend.slice(
            new_raw_index_keys,
            &[0, to_i32_dec(trunk_len)?, 0],
            &[1, to_i32_dec(trunk_len + alt_keep)?, idx_dim],
        )?;
        backend.concat2(&a, &b, 1)?
    } else {
        backend.slice(
            new_raw_index_keys,
            &[0, 0, 0],
            &[1, to_i32_dec(keep)?, idx_dim],
        )?
    };
    let target_offset = snap.offset + keep;
    restore_attn_cache_exact(cache, snap);
    cache.offset = target_offset;
    fa.pool_raw_index_keys(backend, &kept_raw, cache)
}

pub(super) fn rollback_attention_to_keep(
    backend: &MlxBackend,
    fa: &FullAttentionLayer,
    cache: &mut AttentionLayerCache,
    snap: AttnRollbackSnap,
    new_raw_index_keys: &Tensor,
    keep: usize,
) -> Result<(), ModelError> {
    let cr = fa.indexer().compress_ratio();
    if try_rollback_attn_fast(backend, cache, &snap, new_raw_index_keys, keep, cr)? {
        return Ok(());
    }
    let target_offset = snap.offset + keep;
    restore_attn_cache_exact(cache, snap);
    cache.offset = target_offset;
    let idx_dim = to_i32_dec(new_raw_index_keys.shape().get(2).copied().unwrap_or(128))?;
    let kept_raw = backend.slice(
        new_raw_index_keys,
        &[0, 0, 0],
        &[1, to_i32_dec(keep)?, idx_dim],
    )?;
    fa.pool_raw_index_keys(backend, &kept_raw, cache)
}

fn to_i32_dec(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}

/// Outputs of one capturing decoder layer step with chained pending Hyper-Connection write.
pub(super) struct CaptureLayerOut {
    pub(super) hidden: Tensor,
    pub(super) pending: Option<(Tensor, Tensor)>,
    pub(super) qsa_cap: Option<QsaStepCapture>,
    pub(super) gdn_cap: Option<PendingGdnCapture>,
    pub(super) tap: Option<Tensor>,
}

impl Qwen4DecoderLayer {
    pub(super) fn forward_decode_step(
        &self,
        backend: &MlxBackend,
        hyper: &Tensor,
        mut pending: Option<(Tensor, Tensor)>,
        tokens: &[TokenId],
        layer_cache: &mut LayerCache,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>), ModelError> {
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

        let (hyper_after_prev, attn_prep) =
            self.attn_hc
                .prepare_decode(backend, &base, pending.as_ref())?;
        let attn_out = match (&self.attn_branch, layer_cache) {
            (AttentionBranch::Gdn(gdn), LayerCache::Gdn(c)) => {
                gdn.forward(backend, &attn_prep.mixed_input, c)?
            }
            (AttentionBranch::Full(fa), LayerCache::Attention(c)) => {
                fa.forward(backend, &attn_prep.mixed_input, c)?
            }
            _ => {
                return Err(ModelError::InvalidShape(
                    "cache slot kind does not match decoder layer kind".into(),
                ));
            }
        };

        let attn_pending = (attn_out, attn_prep.injection_weights);
        let (after_attn, mlp_prep) =
            self.mlp_hc
                .prepare_decode(backend, &hyper_after_prev, Some(&attn_pending))?;
        let mlp_out = self.mlp.forward(backend, &mlp_prep.mixed_input)?;
        Ok((after_attn, Some((mlp_out, mlp_prep.injection_weights))))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_capturing(
        &self,
        backend: &MlxBackend,
        hidden_states: &Tensor,
        mut pending: Option<(Tensor, Tensor)>,
        tokens: &[TokenId],
        layer_cache: &mut LayerCache,
        opts: CaptureOptions,
        tap: Option<(DFlashTapMode, usize, usize)>,
    ) -> Result<CaptureLayerOut, ModelError> {
        let base = if let (Some(ple), LayerCache::Gdn(gdn_cache)) = (&self.ple, &mut *layer_cache) {
            let materialized = match pending.take() {
                Some((branch, inj)) => {
                    GatedResidual::inject(backend, hidden_states, &branch, &inj)?
                }
                None => hidden_states.clone(),
            };
            let delta = ple.forward(backend, &materialized, tokens, gdn_cache)?;
            backend.add(&materialized, &delta)?
        } else {
            hidden_states.clone()
        };

        let (h_after_prev, attn_prep) = match pending {
            Some((branch, inj)) => self
                .attn_hc
                .prepare_with_inject(backend, &base, &branch, &inj)?,
            None => (base.clone(), self.attn_hc.prepare(backend, &base)?),
        };
        let captured_tap = tap
            .map(|(mode, hc, h)| {
                extract_hc_tap(backend, mode, &h_after_prev, &attn_prep.mixed_input, hc, h)
            })
            .transpose()?;
        let mut qsa_cap = None;
        let mut gdn_cap = None;
        let attn_out = match (&self.attn_branch, layer_cache) {
            (AttentionBranch::Gdn(gdn), LayerCache::Gdn(c)) if opts.capture_gdn => {
                let (out, gdn_pending) =
                    gdn.forward_capturing(backend, &attn_prep.mixed_input, c, opts.seam_tokens)?;
                gdn_cap = Some(gdn_pending);
                out
            }
            (AttentionBranch::Gdn(gdn), LayerCache::Gdn(c)) => {
                gdn.forward(backend, &attn_prep.mixed_input, c)?
            }
            (AttentionBranch::Full(fa), LayerCache::Attention(c)) => {
                let (out, cap) = fa.forward_capturing(backend, &attn_prep.mixed_input, c)?;
                qsa_cap = Some(cap);
                out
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
        Ok(CaptureLayerOut {
            hidden: after_attn,
            pending: Some((mlp_out, mlp_prep.injection_weights)),
            qsa_cap,
            gdn_cap,
            tap: captured_tap,
        })
    }
}

impl Qwen4MoeModel {
    /// Runs the 1-token fused decode path (`B = 1, L = 1`) returning `[1, 1, vocab_size]` logits.
    pub(super) fn forward_decode_one(
        &self,
        backend: &MlxBackend,
        token: TokenId,
        cache: &mut Qwen4Cache,
    ) -> Result<Tensor, ModelError> {
        if let Some((logits, _)) =
            self.try_forward_decode_one_direct(backend, token, cache, false)?
        {
            return Ok(logits);
        }
        let id = i32::try_from(token.0)
            .map_err(|_| ModelError::InvalidShape("token id overflows i32".into()))?;
        let h = i32::try_from(self.config.hidden_size)
            .map_err(|_| ModelError::InvalidShape("hidden_size overflows i32".into()))?;
        let emb_2d = self.embed_tokens.forward_single(backend, id)?;
        let embedded = backend.reshape(&emb_2d, &[1, 1, h])?;
        let hc = i32::try_from(self.config.hc_count)
            .map_err(|_| ModelError::InvalidShape("hc_count overflows i32".into()))?;
        let mut hidden = backend.tile(&embedded, &[1, 1, hc])?;
        let mut pending: Option<(Tensor, Tensor)> = None;
        let tok_slice = [token];

        for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            let (next_hidden, next_pending) =
                layer.forward_decode_step(backend, &hidden, pending, &tok_slice, slot)?;
            hidden = next_hidden;
            pending = next_pending;
        }

        let mixed =
            self.hyper_connection_mixer
                .mix_only_decode(backend, &hidden, pending.as_ref())?;
        self.lm_head.forward(backend, &mixed)
    }

    /// Pre-compiles 1-stage and 2-level `Quest` Metal shaders for this model's QSA geometry
    /// so crossing `131,076` tokens during live decode incurs zero JIT pause.
    pub fn warmup_quest_shaders(&self, backend: &MlxBackend) -> Result<(), ModelError> {
        let idx_heads = i32::try_from(self.config.indexer_n_heads)
            .map_err(|_| ModelError::InvalidShape("indexer_n_heads overflows i32".into()))?;
        let idx_dim = i32::try_from(self.config.indexer_head_dim)
            .map_err(|_| ModelError::InvalidShape("indexer_head_dim overflows i32".into()))?;
        backend.warmup_quest_shaders(idx_heads, idx_dim)?;
        Ok(())
    }

    /// Returns this model's text configuration.
    #[must_use]
    pub const fn config(&self) -> &crate::config::Qwen4MoeTextConfig {
        &self.config
    }
}
