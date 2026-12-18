//! Batched speculative verification (`L = 2..=8`) with fused Metal kernels and exact lazy rollback.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::cache::{GdnLayerCache, LayerCache, Qwen4Cache};
use crate::qwen4::decode::{
    AttnRollbackSnap, GdnReplayInputs, GdnVerifySnap, commit_attention_tree,
    rollback_attention_to_keep, rollback_gdn_to_keep, rollback_gdn_to_tree_indices,
    snapshot_attn_cache,
};
use crate::qwen4::dflash_config::DFlashTapMode;
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::dflash_taps::{concat_taps, extract_hc_tap};
use crate::qwen4::gdn::GatedDeltaNetLayer;
use crate::qwen4::hyper_conn::GatedResidual;
use crate::qwen4::ple::PleVerifySnap;
use crate::qwen4::spec_tree::SpecTreePlan;
use crate::qwen4::{AttentionBranch, Qwen4DecoderLayer, Qwen4MoeModel};

enum LayerVerifySnap {
    Gdn {
        gdn: GdnVerifySnap,
        ple: Option<PleVerifySnap>,
    },
    Attention {
        snap: AttnRollbackSnap,
        new_raw_index_keys: Tensor,
    },
}

/// Per-layer intermediate state captured during [`Qwen4MoeModel::forward_verify_batch`]
/// so accepted steps (`keep == L`) pay zero rollback cost and rejected steps roll back cleanly.
pub(super) struct VerifyState {
    total_tokens: usize,
    trunk_len: usize,
    fork_idx: usize,
    layers: Vec<LayerVerifySnap>,
}

type PendingWrite = Option<(Tensor, Tensor)>;

impl GatedDeltaNetLayer {
    /// Runs 1-launch Metal `gdn_decode_prep(L)` + 1 batched `gated_delta_update(L)` + fused gate,
    /// eliminating ~25 MLX ops per GDN layer (~750 launches per verify step across 30 layers).
    #[allow(clippy::too_many_lines)]
    fn forward_verify(
        &self,
        backend: &MlxBackend,
        input: &Tensor,
        cache: &mut GdnLayerCache,
        trunk_len: usize,
        fork_idx: usize,
    ) -> Result<(Tensor, GdnVerifySnap), ModelError> {
        let shape = input.shape();
        let l_usize = shape.get(1).copied().unwrap_or(1);
        let has_fork = trunk_len < l_usize;
        let l = to_i32(l_usize)?;
        let tl = to_i32(trunk_len)?;
        let fi = to_i32(fork_idx)?;
        let (hk, hv, d) = (
            to_i32(self.num_k_heads)?,
            to_i32(self.num_v_heads)?,
            to_i32(self.head_k_dim)?,
        );
        let conv_dim_usize = (2 * self.num_k_heads + self.num_v_heads) * self.head_k_dim;
        let (conv_dim, z_dim) = (
            to_i32(conv_dim_usize)?,
            to_i32(self.num_v_heads * self.head_v_dim)?,
        );
        let prev_state = cache.recurrent_state.clone();

        let (prev_conv, fused_qkv, q_norm, k_norm, values, decay, beta, out_gate_opt) =
            if self.conv_kernel_size == 4
                && self.head_k_dim == self.head_v_dim
                && matches!(self.head_k_dim, 32 | 64 | 96 | 128)
                && let Some(prev_conv) = cache.conv_state.clone()
            {
                let fused = self.in_proj_all.forward(backend, input)?;
                let prep = if has_fork {
                    backend.gdn_decode_prep_tree(
                        &prev_conv,
                        &fused,
                        &self.conv1d_weight,
                        &self.a_log,
                        &self.dt_bias,
                        hk,
                        hv,
                        d,
                        z_dim,
                        tl,
                        fi,
                    )?
                } else {
                    backend.gdn_decode_prep(
                        &prev_conv,
                        &fused,
                        &self.conv1d_weight,
                        &self.a_log,
                        &self.dt_bias,
                        hk,
                        hv,
                        d,
                        z_dim,
                    )?
                };
                cache.conv_state = Some(prep.conv_state);
                (
                    prev_conv,
                    fused,
                    prep.q_norm,
                    prep.k_norm,
                    prep.values,
                    prep.decay,
                    prep.beta,
                    None,
                )
            } else {
                let sl = to_i32(self.conv_kernel_size - 1)?;
                let prev_conv = match cache.conv_state.as_ref() {
                    Some(c) => c.clone(),
                    None => backend.zeros_like_dtype(&[1, sl, conv_dim], input)?,
                };
                let prep = self.prepare_inputs(backend, input, cache)?;
                (
                    prev_conv,
                    prep.fused_qkv,
                    prep.q_norm,
                    prep.k_norm,
                    prep.values,
                    prep.decay,
                    prep.beta,
                    Some(prep.out_gate),
                )
            };
        let (step_out, state_after_1, next_state, replay) =
            if !has_fork && l_usize == 2 && self.head_k_dim == 128 && self.head_v_dim == 128 {
                let (out, s1, s2) = backend.gdn_verify_l2_with_s1(
                    &q_norm,
                    &k_norm,
                    &values,
                    &decay,
                    &beta,
                    prev_state.as_ref(),
                )?;
                (out, Some(s1), s2, None)
            } else {
                let (out, next_s) = if (1..=8).contains(&l_usize)
                    && self.head_k_dim == 128
                    && self.head_v_dim == 128
                {
                    if has_fork {
                        backend.gdn_verify_multi_tree(
                            &q_norm,
                            &k_norm,
                            &values,
                            &decay,
                            &beta,
                            prev_state.as_ref(),
                            l,
                            tl,
                            fi,
                        )?
                    } else {
                        backend.gdn_verify_multi(
                            &q_norm,
                            &k_norm,
                            &values,
                            &decay,
                            &beta,
                            prev_state.as_ref(),
                            l,
                        )?
                    }
                } else {
                    let s = backend.gated_delta_update(
                        &q_norm,
                        &k_norm,
                        &values,
                        &decay,
                        &beta,
                        prev_state.as_ref(),
                    )?;
                    (s.output, s.next_state)
                };
                let r = GdnReplayInputs {
                    prev_state,
                    q_norm,
                    k_norm,
                    values,
                    decay,
                    beta,
                };
                (out, None, next_s, Some(r))
            };
        cache.recurrent_state = Some(next_state);
        let projected = match out_gate_opt.as_ref() {
            Some(og) => self.finalize_output(backend, &step_out, og, 1, l)?,
            None => self.finalize_output_fused(backend, &step_out, &fused_qkv, conv_dim, 1, l)?,
        };
        Ok((
            projected,
            GdnVerifySnap {
                prev_conv,
                fused_qkv,
                state_after_1,
                replay,
            },
        ))
    }
}

impl Qwen4DecoderLayer {
    #[allow(clippy::type_complexity)]
    pub(super) fn warmup_verify_step(
        &self,
        backend: &MlxBackend,
        hyper: &Tensor,
        pending: Option<(Tensor, Tensor)>,
        tokens: &[TokenId],
        layer_cache: &mut LayerCache,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>), ModelError> {
        let (h, p, _, _) = self.forward_verify_step(
            backend,
            hyper,
            pending,
            tokens,
            tokens.len(),
            0,
            layer_cache,
            None,
        )?;
        Ok((h, p))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_verify_step(
        &self,
        backend: &MlxBackend,
        hyper: &Tensor,
        mut pending: PendingWrite,
        tokens: &[TokenId],
        trunk_len: usize,
        fork_idx: usize,
        layer_cache: &mut LayerCache,
        tap: Option<(DFlashTapMode, usize, usize)>,
    ) -> Result<(Tensor, PendingWrite, LayerVerifySnap, Option<Tensor>), ModelError> {
        let has_fork = trunk_len < tokens.len();
        let mut ple_snap = None;
        let base = if let (Some(ple), LayerCache::Gdn(gdn_cache)) = (&self.ple, &mut *layer_cache) {
            let materialized = match pending.take() {
                Some((branch, inj)) => GatedResidual::inject(backend, hyper, &branch, &inj)?,
                None => hyper.clone(),
            };
            let (delta, snap) = if has_fork {
                ple.forward_with_snap_tree(
                    backend,
                    &materialized,
                    tokens,
                    trunk_len,
                    fork_idx,
                    gdn_cache,
                )?
            } else {
                ple.forward_with_snap(backend, &materialized, tokens, gdn_cache)?
            };
            ple_snap = Some(snap);
            backend.add(&materialized, &delta)?
        } else {
            hyper.clone()
        };

        let (hyper_after_prev, attn_prep) =
            self.attn_hc
                .prepare_decode(backend, &base, pending.as_ref())?;
        let captured_tap = tap
            .map(|(mode, hc, h)| {
                extract_hc_tap(
                    backend,
                    mode,
                    &hyper_after_prev,
                    &attn_prep.mixed_input,
                    hc,
                    h,
                )
            })
            .transpose()?;
        let (attn_out, layer_snap) = match (&self.attn_branch, layer_cache) {
            (AttentionBranch::Gdn(gdn), LayerCache::Gdn(c)) => {
                let (out, gsnap) =
                    gdn.forward_verify(backend, &attn_prep.mixed_input, c, trunk_len, fork_idx)?;
                (
                    out,
                    LayerVerifySnap::Gdn {
                        gdn: gsnap,
                        ple: ple_snap,
                    },
                )
            }
            (AttentionBranch::Full(fa), LayerCache::Attention(c)) => {
                let snap = snapshot_attn_cache(c);
                let (out, raw_k_idx) = if has_fork {
                    fa.forward_verify_fused_tree(
                        backend,
                        &attn_prep.mixed_input,
                        c,
                        trunk_len,
                        fork_idx,
                    )?
                } else {
                    fa.forward_verify_fused(backend, &attn_prep.mixed_input, c)?
                };
                (
                    out,
                    LayerVerifySnap::Attention {
                        snap,
                        new_raw_index_keys: raw_k_idx,
                    },
                )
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
        Ok((
            after_attn,
            Some((mlp_out, mlp_prep.injection_weights)),
            layer_snap,
            captured_tap,
        ))
    }
}

impl Qwen4MoeModel {
    /// Returns `true` when every GDN and Full-Attention layer supports zero-overhead 2-branch
    /// speculative tree verification (`L <= 8`).
    #[must_use]
    pub(super) fn can_verify_tree(&self, cache: &Qwen4Cache) -> bool {
        self.layers
            .iter()
            .zip(cache.layers.iter())
            .all(|(layer, slot)| match (&layer.attn_branch, slot) {
                (AttentionBranch::Gdn(gdn), LayerCache::Gdn(c)) => {
                    gdn.conv_kernel_size == 4
                        && gdn.head_k_dim == 128
                        && gdn.head_v_dim == 128
                        && c.conv_state.is_some()
                }
                (AttentionBranch::Full(fa), LayerCache::Attention(c)) => fa.can_verify_tree(c),
                _ => false,
            })
    }

    /// Runs batched linear speculative verification (`L = 1..=8`).
    #[allow(clippy::type_complexity)]
    pub(super) fn forward_verify_batch_tapped(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
    ) -> Result<(Tensor, Tensor, VerifyState, Option<Tensor>), ModelError> {
        self.forward_verify_tree_impl(
            backend,
            tokens,
            tokens.len(),
            0,
            cache,
            tap_layers,
            tap_mode,
        )
    }

    /// Runs 100% lossless 2-branch speculative tree verification (`L <= 8`) with zero extra
    /// weight reads or kernel launches.
    #[allow(clippy::type_complexity)]
    pub(super) fn forward_verify_tree_tapped(
        &self,
        backend: &MlxBackend,
        plan: &SpecTreePlan,
        cache: &mut Qwen4Cache,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
    ) -> Result<(Tensor, Tensor, VerifyState, Option<Tensor>), ModelError> {
        self.forward_verify_tree_impl(
            backend,
            &plan.tokens,
            plan.trunk_len,
            plan.fork_idx,
            cache,
            tap_layers,
            tap_mode,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_verify_tree_impl(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        trunk_len: usize,
        fork_idx: usize,
        cache: &mut Qwen4Cache,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
    ) -> Result<(Tensor, Tensor, VerifyState, Option<Tensor>), ModelError> {
        if tokens.is_empty() || tokens.len() > 8 {
            return Err(ModelError::InvalidShape(format!(
                "verify batch length {} must be in 1..=8",
                tokens.len()
            )));
        }
        if !self.direct_metal_ready() {
            backend.touch_residency();
        }
        let mut hidden = self.embed_and_tile(backend, tokens)?;
        let mut pending: PendingWrite = None;
        let mut snaps = Vec::with_capacity(self.layers.len());
        let mut taps = Vec::with_capacity(tap_layers.len());

        for (idx, (layer, slot)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            let tap_arg = (idx > 0 && tap_layers.contains(&(idx - 1))).then_some((
                tap_mode,
                self.config.hc_count,
                self.config.hidden_size,
            ));
            let (next_h, next_p, snap, maybe_tap) = layer.forward_verify_step(
                backend, &hidden, pending, tokens, trunk_len, fork_idx, slot, tap_arg,
            )?;
            hidden = next_h;
            pending = next_p;
            snaps.push(snap);
            taps.extend(maybe_tap);
        }

        let final_hidden = match pending {
            Some((branch, inj)) => GatedResidual::inject(backend, &hidden, &branch, &inj)?,
            None => hidden,
        };
        let mixed = self
            .hyper_connection_mixer
            .mix_only_decode(backend, &final_hidden, None)?;
        if tap_layers.contains(&(self.layers.len().saturating_sub(1))) {
            taps.push(extract_hc_tap(
                backend,
                tap_mode,
                &final_hidden,
                &mixed,
                self.config.hc_count,
                self.config.hidden_size,
            )?);
        }
        let logits = self.lm_head.forward(backend, &mixed)?;
        let tapped = (!taps.is_empty())
            .then(|| concat_taps(backend, &taps))
            .transpose()?;
        Ok((
            logits,
            final_hidden,
            VerifyState {
                total_tokens: tokens.len(),
                trunk_len,
                fork_idx,
                layers: snaps,
            },
            tapped,
        ))
    }

    /// Commits a winning path `node_indices` from [`Self::forward_verify_tree_tapped`] into `cache`.
    pub(super) fn commit_verify_tree_state(
        &self,
        backend: &MlxBackend,
        cache: &mut Qwen4Cache,
        state: VerifyState,
        node_indices: &[usize],
    ) -> Result<(), ModelError> {
        let keep = node_indices.len();
        if keep == 0 || keep > state.total_tokens {
            return Err(ModelError::InvalidShape(format!(
                "tree verify keep {keep} out of range 1..={}",
                state.total_tokens
            )));
        }
        if state.trunk_len == state.total_tokens {
            return self.commit_verify_state(backend, cache, state, keep);
        }

        for ((layer, slot), snap) in self
            .layers
            .iter()
            .zip(cache.layers.iter_mut())
            .zip(state.layers)
        {
            match (snap, &layer.attn_branch, slot) {
                (
                    LayerVerifySnap::Gdn { gdn, ple },
                    AttentionBranch::Gdn(gdn_l),
                    LayerCache::Gdn(c),
                ) => {
                    rollback_gdn_to_tree_indices(
                        backend,
                        gdn_l,
                        c,
                        &gdn,
                        state.trunk_len,
                        state.fork_idx,
                        node_indices,
                    )?;
                    if let (Some(ple_layer), Some(ple_s)) = (&layer.ple, ple.as_ref()) {
                        ple_layer.rollback_to_tree_indices(backend, c, ple_s, node_indices)?;
                    }
                }
                (
                    LayerVerifySnap::Attention {
                        snap,
                        new_raw_index_keys,
                    },
                    AttentionBranch::Full(fa),
                    LayerCache::Attention(c),
                ) => {
                    commit_attention_tree(
                        backend,
                        fa,
                        c,
                        snap,
                        &new_raw_index_keys,
                        state.trunk_len,
                        state.fork_idx,
                        node_indices,
                    )?;
                }
                _ => {
                    return Err(ModelError::InvalidShape(
                        "verify snapshot does not match cache slot kind".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Commits the first `keep` (`1 <= keep <= total_tokens`) verified tokens in `cache`
    /// with zero GPU work on full acceptance and exact lazy rollback on partial rejection.
    pub(super) fn commit_verify_state(
        &self,
        backend: &MlxBackend,
        cache: &mut Qwen4Cache,
        state: VerifyState,
        keep: usize,
    ) -> Result<(), ModelError> {
        if keep == 0 || keep > state.total_tokens {
            return Err(ModelError::InvalidShape(format!(
                "verify keep {keep} out of range 1..={}",
                state.total_tokens
            )));
        }
        if keep == state.total_tokens {
            return Ok(());
        }

        for ((layer, slot), snap) in self
            .layers
            .iter()
            .zip(cache.layers.iter_mut())
            .zip(state.layers)
        {
            match (snap, &layer.attn_branch, slot) {
                (
                    LayerVerifySnap::Gdn { gdn, ple },
                    AttentionBranch::Gdn(gdn_l),
                    LayerCache::Gdn(c),
                ) => {
                    rollback_gdn_to_keep(backend, gdn_l, c, &gdn, keep)?;
                    if let (Some(ple_layer), Some(ple_s)) = (&layer.ple, ple.as_ref()) {
                        ple_layer.rollback_to_keep(backend, c, ple_s, keep)?;
                    }
                }
                (
                    LayerVerifySnap::Attention {
                        snap,
                        new_raw_index_keys,
                    },
                    AttentionBranch::Full(fa),
                    LayerCache::Attention(c),
                ) => {
                    rollback_attention_to_keep(backend, fa, c, snap, &new_raw_index_keys, keep)?;
                }
                _ => {
                    return Err(ModelError::InvalidShape(
                        "verify snapshot does not match cache slot kind".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}
