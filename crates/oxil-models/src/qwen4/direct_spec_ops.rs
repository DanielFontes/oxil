//! Shared Direct Metal + MLX fallback helpers for `DFlash2` speculative decoding loops
//! (`dflash_decode`, `adaptive_spec`, and `dflash_adaptive_l1`).

use std::collections::HashSet;

use oxil_backend::oxil_metal::{self, RawBuf};
use oxil_backend::{MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::dflash_decode::{
    select_single_token, verify_greedy_chain, verify_stochastic_chain,
    verify_stochastic_deterministic_chain,
};
use crate::qwen4::dflash_selector::SelectedDraftPath;
use crate::qwen4::direct_scratch::DecodeScratchGuard;
use crate::qwen4::direct_target::{DirectCommitTaps, DirectVerifyState};
use crate::qwen4::mtp_sampled::{MtpSampleConfig, SparseDist, SplitMixRng};
use crate::qwen4::spec_calibrator::EdgeObs;
use crate::qwen4::spec_tree::{SpecTreePlan, gather_tree_seq_3d, verify_greedy_tree};
use crate::qwen4::spec_tree_builder::AdaptiveSpecTree;
use crate::qwen4::spec_tree_stochastic::{verify_greedy_tree_observed, verify_stochastic_tree};
use crate::qwen4::spec_verify::VerifyState;

/// Owned or scratch-backed tap buffer carried between verify/commit and the next `DFlash2` step.
pub(super) enum PendingTaps {
    Tensor(Tensor),
    ScratchDirect {
        raw: RawBuf,
        is_f16: bool,
        n_ctx: usize,
    },
    OwnedDirect {
        /// Dropped FIRST (declaration order) so any async Metal 3/4 commit CB drains BEFORE
        /// `tensor` returns its backing `MTLBuffer` to MLX's pool on early `Err` / unwind!
        sync_guard: DirectCommitSyncGuard,
        tensor: Tensor,
        raw: RawBuf,
        is_f16: bool,
        n_ctx: usize,
    },
}

/// Drains any pending asynchronous Direct Metal commit CB before MLX accesses caches or taps.
pub(super) fn sync_direct_qwen4() -> Result<(), ModelError> {
    oxil_metal::qwen4_sync().map_err(|e| ModelError::InvalidShape(e.to_string()))
}

/// RAII guard ensuring any in-flight async Direct Metal commit CB drains on early error exit.
pub(super) struct DirectCommitSyncGuard;

impl Drop for DirectCommitSyncGuard {
    fn drop(&mut self) {
        let _ = oxil_metal::qwen4_sync();
    }
}

impl PendingTaps {
    pub(super) fn into_exact_tensor(
        self,
        backend: &MlxBackend,
        tap_width: i32,
        scratch: &mut DecodeScratchGuard,
    ) -> Result<Tensor, ModelError> {
        match self {
            Self::Tensor(t) => Ok(t),
            Self::ScratchDirect { n_ctx, .. } => scratch
                .take_taps_exact_tensor(backend, n_ctx, tap_width)?
                .ok_or_else(|| ModelError::InvalidShape("missing scratch taps tensor".into())),
            Self::OwnedDirect { tensor, n_ctx, .. } => {
                sync_direct_qwen4()?;
                if tensor.shape().get(1).copied().unwrap_or(0) == n_ctx {
                    Ok(tensor)
                } else {
                    Ok(backend.slice(&tensor, &[0, 0, 0], &[1, to_i32(n_ctx)?, tap_width])?)
                }
            }
        }
    }

    pub(super) fn token_count(&self) -> usize {
        match self {
            Self::Tensor(t) => t.shape().get(1).copied().unwrap_or(0),
            Self::ScratchDirect { n_ctx, .. } | Self::OwnedDirect { n_ctx, .. } => *n_ctx,
        }
    }
}

pub(super) enum VerifyBackendState {
    Direct(Box<DirectVerifyState>),
    Mlx {
        state: VerifyState,
        taps: Option<Tensor>,
        used_tree: bool,
    },
}

pub(super) struct VerifiedBlock {
    pub(super) accepted_toks: Vec<TokenId>,
    pub(super) node_indices: Vec<usize>,
    pub(super) bonus_or_fix: TokenId,
    pub(super) target_hiddens: Option<Tensor>,
    pub(super) v_state: VerifyBackendState,
    pub(super) edge_obs: Vec<EdgeObs>,
    pub(super) verified_len: usize,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn flush_pending_taps(
    dflash: &DFlash2DraftModel,
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    ring: &mut DFlashKvRing,
    pending: Option<PendingTaps>,
    tap_width: i32,
    lazy: bool,
    scratch: &mut DecodeScratchGuard,
) -> Result<(), ModelError> {
    match pending {
        Some(PendingTaps::Tensor(taps)) => {
            scratch.invalidate_dflash_ring();
            if lazy {
                dflash.append_context_hidden_lazy(backend, &taps, ring)?;
            } else {
                dflash.append_context_hidden(backend, &taps, ring)?;
            }
        }
        Some(PendingTaps::ScratchDirect { raw, is_f16, n_ctx }) => {
            let scattered = dflash.append_context_raw_direct(
                model,
                backend,
                raw,
                is_f16,
                n_ctx,
                true,
                ring,
                Some(&mut scratch.dflash_ring),
            )?;
            if scattered < n_ctx {
                let exact = PendingTaps::ScratchDirect { raw, is_f16, n_ctx }
                    .into_exact_tensor(backend, tap_width, scratch)?;
                scratch.invalidate_dflash_ring();
                let rem = if scattered > 0 {
                    backend.slice(
                        &exact,
                        &[0, to_i32(scattered)?, 0],
                        &[1, to_i32(n_ctx)?, tap_width],
                    )?
                } else {
                    exact
                };
                if lazy {
                    dflash.append_context_hidden_lazy(backend, &rem, ring)?;
                } else {
                    dflash.append_context_hidden(backend, &rem, ring)?;
                }
            }
        }
        Some(PendingTaps::OwnedDirect {
            sync_guard,
            tensor,
            raw,
            is_f16,
            n_ctx,
        }) => {
            // Keep `drop_sync` declared AFTER `tensor` so LIFO drop drains commit_m3 before `tensor`!
            let drop_sync = sync_guard;
            let scattered = dflash.append_context_raw_direct(
                model,
                backend,
                raw,
                is_f16,
                n_ctx,
                false,
                ring,
                Some(&mut scratch.dflash_ring),
            )?;
            if scattered < n_ctx {
                let exact = PendingTaps::OwnedDirect {
                    sync_guard: drop_sync,
                    tensor,
                    raw,
                    is_f16,
                    n_ctx,
                }
                .into_exact_tensor(backend, tap_width, scratch)?;
                scratch.invalidate_dflash_ring();
                let rem = if scattered > 0 {
                    backend.slice(
                        &exact,
                        &[0, to_i32(scattered)?, 0],
                        &[1, to_i32(n_ctx)?, tap_width],
                    )?
                } else {
                    exact
                };
                if lazy {
                    dflash.append_context_hidden_lazy(backend, &rem, ring)?;
                } else {
                    dflash.append_context_hidden(backend, &rem, ring)?;
                }
            }
        }
        None => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn propose_block_with_pending(
    dflash: &DFlash2DraftModel,
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    anchor: TokenId,
    ring: &mut DFlashKvRing,
    pending: Option<PendingTaps>,
    tap_width: i32,
    temp: f32,
    uniforms: &[f32],
    scratch: &mut DecodeScratchGuard,
) -> Result<SelectedDraftPath, ModelError> {
    match pending {
        Some(PendingTaps::ScratchDirect { raw, is_f16, n_ctx }) => {
            let (maybe_path, scattered) = dflash.try_propose_block_direct_raw(
                model,
                backend,
                anchor,
                ring,
                Some((raw, is_f16, n_ctx)),
                true,
                Some(&mut scratch.dflash_ring),
                temp,
                uniforms,
            )?;
            if let Some(p) = maybe_path {
                Ok(p)
            } else {
                let rem = if scattered < n_ctx {
                    let exact = PendingTaps::ScratchDirect { raw, is_f16, n_ctx }
                        .into_exact_tensor(backend, tap_width, scratch)?;
                    Some(if scattered > 0 {
                        backend.slice(
                            &exact,
                            &[0, to_i32(scattered)?, 0],
                            &[1, to_i32(n_ctx)?, tap_width],
                        )?
                    } else {
                        exact
                    })
                } else {
                    None
                };
                scratch.invalidate_dflash_ring();
                dflash.propose_block_fused(
                    model,
                    backend,
                    anchor,
                    ring,
                    rem.as_ref(),
                    temp,
                    uniforms,
                )
            }
        }
        Some(PendingTaps::OwnedDirect {
            sync_guard,
            tensor,
            raw,
            is_f16,
            n_ctx,
        }) => {
            // Keep `drop_sync` declared AFTER `tensor` so LIFO drop drains commit_m3 before `tensor`!
            let drop_sync = sync_guard;
            let (maybe_path, scattered) = dflash.try_propose_block_direct_raw(
                model,
                backend,
                anchor,
                ring,
                Some((raw, is_f16, n_ctx)),
                false,
                Some(&mut scratch.dflash_ring),
                temp,
                uniforms,
            )?;
            if let Some(p) = maybe_path {
                Ok(p)
            } else {
                let rem = if scattered < n_ctx {
                    let exact = PendingTaps::OwnedDirect {
                        sync_guard: drop_sync,
                        tensor,
                        raw,
                        is_f16,
                        n_ctx,
                    }
                    .into_exact_tensor(backend, tap_width, scratch)?;
                    Some(if scattered > 0 {
                        backend.slice(
                            &exact,
                            &[0, to_i32(scattered)?, 0],
                            &[1, to_i32(n_ctx)?, tap_width],
                        )?
                    } else {
                        exact
                    })
                } else {
                    None
                };
                scratch.invalidate_dflash_ring();
                dflash.propose_block_fused(
                    model,
                    backend,
                    anchor,
                    ring,
                    rem.as_ref(),
                    temp,
                    uniforms,
                )
            }
        }
        Some(PendingTaps::Tensor(taps)) => {
            scratch.invalidate_dflash_ring();
            dflash.propose_block_fused(model, backend, anchor, ring, Some(&taps), temp, uniforms)
        }
        None => {
            let (maybe_path, _) = dflash.try_propose_block_direct_raw(
                model,
                backend,
                anchor,
                ring,
                None,
                false,
                Some(&mut scratch.dflash_ring),
                temp,
                uniforms,
            )?;
            if let Some(p) = maybe_path {
                Ok(p)
            } else {
                scratch.invalidate_dflash_ring();
                dflash.propose_block_fused(model, backend, anchor, ring, None, temp, uniforms)
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn verify_block_direct_or_mlx(
    model: &Qwen4MoeModel,
    dflash: &DFlash2DraftModel,
    backend: &MlxBackend,
    tree_plan: &SpecTreePlan,
    adaptive_tree: Option<&AdaptiveSpecTree>,
    draft_tokens: &[TokenId],
    draft_path: Option<&SelectedDraftPath>,
    target_cache: &mut Qwen4Cache,
    sample_cfg: Option<MtpSampleConfig>,
    prng: Option<&mut SplitMixRng>,
    seen_tokens: Option<&HashSet<u32>>,
    need_direct_hidden: bool,
    need_mlx_hidden: bool,
    scratch: &mut DecodeScratchGuard,
) -> Result<VerifiedBlock, ModelError> {
    let tap_layers = &dflash.config().target_layer_ids;
    let active_props = draft_tokens.len();
    let need_logits = sample_cfg.is_some();
    if let Some(dir) = model.try_forward_verify_direct_cached(
        backend,
        &tree_plan.tokens,
        &tree_plan.parents,
        target_cache,
        tap_layers,
        dflash.tap_mode(),
        need_logits,
        need_direct_hidden,
        Some(&mut scratch.qwen4_caches),
    )? {
        let (acc_t, n_idx, b_fix, edge_obs) = if let Some(at) = adaptive_tree {
            if let (Some(cfg), Some(r), Some(logits)) = (sample_cfg, prng, dir.logits.as_ref()) {
                let target_dists = SparseDist::from_tensor_rows_tree_penalized(
                    backend,
                    logits,
                    &at.plan.tokens,
                    &at.plan.parents,
                    cfg,
                    seen_tokens,
                )?;
                let (out, obs) = verify_stochastic_tree(at, &target_dists, r)?;
                (out.accepted_tokens, out.node_indices, out.bonus_or_fix, obs)
            } else {
                let raw_ids: Vec<i32> = dir
                    .argmax_tokens
                    .iter()
                    .map(|&id| i32::try_from(id).unwrap_or(0))
                    .collect();
                let (out, obs) = verify_greedy_tree_observed(at, &raw_ids)?;
                (out.accepted_tokens, out.node_indices, out.bonus_or_fix, obs)
            }
        } else if let (Some(cfg), Some(r), Some(logits)) = (sample_cfg, prng, dir.logits.as_ref()) {
            let target_dists = SparseDist::from_tensor_rows_penalized(
                backend,
                logits,
                tree_plan.tokens.len(),
                cfg,
                seen_tokens,
                draft_tokens,
            )?;
            let (acc, fix) = if !cfg.is_greedy()
                && let Some(path) = draft_path
            {
                verify_stochastic_chain(
                    draft_tokens,
                    &path.candidate_ids[..active_props],
                    &path.q_rows[..active_props],
                    &target_dists,
                    r,
                )
            } else {
                verify_stochastic_deterministic_chain(draft_tokens, &target_dists, r)
            };
            (
                draft_tokens[..acc].to_vec(),
                (0..=acc).collect::<Vec<usize>>(),
                fix,
                Vec::new(),
            )
        } else {
            let raw_ids: Vec<i32> = dir
                .argmax_tokens
                .iter()
                .map(|&id| i32::try_from(id).unwrap_or(0))
                .collect();
            if tree_plan.has_fork() {
                let out = verify_greedy_tree(tree_plan, &raw_ids)?;
                (
                    out.accepted_tokens,
                    out.node_indices,
                    out.bonus_or_fix,
                    Vec::new(),
                )
            } else {
                let (acc, fix) = verify_greedy_chain(draft_tokens, &raw_ids)?;
                (
                    draft_tokens[..acc].to_vec(),
                    (0..=acc).collect::<Vec<usize>>(),
                    fix,
                    Vec::new(),
                )
            }
        };
        return Ok(VerifiedBlock {
            accepted_toks: acc_t,
            node_indices: n_idx,
            bonus_or_fix: b_fix,
            target_hiddens: dir.target_hiddens,
            v_state: VerifyBackendState::Direct(Box::new(dir.state)),
            edge_obs,
            verified_len: tree_plan.tokens.len(),
        });
    }
    scratch.invalidate_qwen4();
    sync_direct_qwen4()?;
    let use_tree = tree_plan.is_mlx_tree_compat() && model.can_verify_tree(target_cache);
    let linear_fallback;
    let mlx_props = active_props.min(7);
    let mlx_drafts = &draft_tokens[..mlx_props];
    let mlx_tokens: &[TokenId] = if use_tree {
        &tree_plan.tokens
    } else {
        let mut buf = Vec::with_capacity(1 + mlx_props);
        buf.push(tree_plan.tokens[0]);
        buf.extend_from_slice(mlx_drafts);
        linear_fallback = buf;
        &linear_fallback
    };
    let (logits, target_hiddens, verify_state, maybe_taps) = if use_tree {
        model.forward_verify_tree_tapped(
            backend,
            tree_plan,
            target_cache,
            tap_layers,
            dflash.tap_mode(),
        )?
    } else {
        model.forward_verify_batch_tapped(
            backend,
            mlx_tokens,
            target_cache,
            tap_layers,
            dflash.tap_mode(),
        )?
    };
    let (acc_t, n_idx, b_fix, edge_obs) = if use_tree && let Some(at) = adaptive_tree {
        if let (Some(cfg), Some(r)) = (sample_cfg, prng) {
            let target_dists = SparseDist::from_tensor_rows_tree_penalized(
                backend,
                &logits,
                &at.plan.tokens,
                &at.plan.parents,
                cfg,
                seen_tokens,
            )?;
            let (out, obs) = verify_stochastic_tree(at, &target_dists, r)?;
            (out.accepted_tokens, out.node_indices, out.bonus_or_fix, obs)
        } else {
            let raw_ids = backend.argmax_tokens(&logits)?;
            let (out, obs) = verify_greedy_tree_observed(at, &raw_ids)?;
            (out.accepted_tokens, out.node_indices, out.bonus_or_fix, obs)
        }
    } else if let (Some(cfg), Some(r)) = (sample_cfg, prng) {
        let target_dists = SparseDist::from_tensor_rows_penalized(
            backend,
            &logits,
            mlx_tokens.len(),
            cfg,
            seen_tokens,
            mlx_drafts,
        )?;
        let (acc, fix) = if !cfg.is_greedy()
            && let Some(path) = draft_path
        {
            verify_stochastic_chain(
                mlx_drafts,
                &path.candidate_ids[..mlx_props],
                &path.q_rows[..mlx_props],
                &target_dists,
                r,
            )
        } else {
            verify_stochastic_deterministic_chain(mlx_drafts, &target_dists, r)
        };
        (
            mlx_drafts[..acc].to_vec(),
            (0..=acc).collect::<Vec<usize>>(),
            fix,
            Vec::new(),
        )
    } else if use_tree {
        let raw_ids = backend.argmax_tokens(&logits)?;
        let out = verify_greedy_tree(tree_plan, &raw_ids)?;
        (
            out.accepted_tokens,
            out.node_indices,
            out.bonus_or_fix,
            Vec::new(),
        )
    } else {
        let raw_ids = backend.argmax_tokens(&logits)?;
        let (acc, fix) = verify_greedy_chain(mlx_drafts, &raw_ids)?;
        (
            mlx_drafts[..acc].to_vec(),
            (0..=acc).collect::<Vec<usize>>(),
            fix,
            Vec::new(),
        )
    };
    Ok(VerifiedBlock {
        accepted_toks: acc_t,
        node_indices: n_idx,
        bonus_or_fix: b_fix,
        target_hiddens: need_mlx_hidden.then_some(target_hiddens),
        v_state: VerifyBackendState::Mlx {
            state: verify_state,
            taps: maybe_taps,
            used_tree: use_tree,
        },
        edge_obs,
        verified_len: mlx_tokens.len(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn commit_block_direct_or_mlx(
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    target_cache: &mut Qwen4Cache,
    _tree_plan: &SpecTreePlan,
    v_state: VerifyBackendState,
    commit_indices: &[usize],
    tap_width_usize: usize,
    tap_width_i32: i32,
    reuse_taps: bool,
    use_scratch_taps: bool,
    mut mtp_slab_target: Option<(usize, usize, &mut Vec<Tensor>)>,
    scratch: &mut DecodeScratchGuard,
) -> Result<(Option<PendingTaps>, bool), ModelError> {
    match v_state {
        VerifyBackendState::Direct(d_state) => {
            let keep = commit_indices.len();
            let scratch_taps = if use_scratch_taps && tap_width_usize > 0 && keep > 0 {
                Some(
                    scratch
                        .ensure_taps_buf(backend, tap_width_usize, d_state.plan.act_is_f16)?
                        .0,
                )
            } else {
                None
            };
            let scratch_hidden = if let Some((hc_w, cap, flushed)) = mtp_slab_target.as_mut() {
                scratch.prepare_mtp_slot(
                    backend,
                    keep,
                    *cap,
                    *hc_w,
                    d_state.plan.act_is_f16,
                    flushed,
                )?
            } else {
                None
            };
            let scratch_stable =
                use_scratch_taps && (tap_width_usize == 0 || scratch_taps.is_some());
            let kept = model
                .commit_verify_direct_cached(
                    backend,
                    target_cache,
                    &d_state,
                    commit_indices,
                    tap_width_usize,
                    reuse_taps,
                    scratch_taps,
                    scratch_hidden,
                    scratch_stable,
                )?
                .map(|taps| match taps {
                    DirectCommitTaps::Scratch { raw, is_f16, n_ctx } => {
                        PendingTaps::ScratchDirect { raw, is_f16, n_ctx }
                    }
                    DirectCommitTaps::Owned {
                        tensor,
                        raw,
                        is_f16,
                        n_ctx,
                    } => PendingTaps::OwnedDirect {
                        sync_guard: DirectCommitSyncGuard,
                        tensor,
                        raw,
                        is_f16,
                        n_ctx,
                    },
                });
            let gathered_mtp = scratch_hidden.is_some();
            if gathered_mtp {
                scratch.advance_mtp_slab(keep);
            }
            Ok((kept, gathered_mtp))
        }
        VerifyBackendState::Mlx {
            state: verify_state,
            taps: maybe_taps,
            used_tree,
        } => {
            scratch.invalidate_qwen4();
            if used_tree {
                model.commit_verify_tree_state(
                    backend,
                    target_cache,
                    verify_state,
                    commit_indices,
                )?;
            } else {
                model.commit_verify_state(
                    backend,
                    target_cache,
                    verify_state,
                    commit_indices.len(),
                )?;
            }
            if let Some(taps) = maybe_taps {
                let kept_taps = gather_tree_seq_3d(backend, &taps, commit_indices, tap_width_i32)?;
                Ok((Some(PendingTaps::Tensor(kept_taps)), false))
            } else {
                Ok((None, false))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_single_direct_or_mlx(
    model: &Qwen4MoeModel,
    dflash: &DFlash2DraftModel,
    backend: &MlxBackend,
    cur_tok: TokenId,
    target_cache: &mut Qwen4Cache,
    sample_cfg: Option<MtpSampleConfig>,
    prng: Option<&mut SplitMixRng>,
    seen_tokens: Option<&HashSet<u32>>,
    tap_width_usize: usize,
    need_hidden: bool,
    scratch: &mut DecodeScratchGuard,
) -> Result<(TokenId, Option<Tensor>, Option<PendingTaps>), ModelError> {
    let tap_layers = &dflash.config().target_layer_ids;
    let need_logits = sample_cfg.is_some();
    if let Some(dir) = model.try_forward_verify_direct_cached(
        backend,
        &[cur_tok],
        &[-1],
        target_cache,
        tap_layers,
        dflash.tap_mode(),
        need_logits,
        need_hidden,
        Some(&mut scratch.qwen4_caches),
    )? {
        let next_tok = if let Some(logits) = dir.logits.as_ref() {
            select_single_token(backend, logits, sample_cfg, prng, seen_tokens)?
        } else {
            TokenId(dir.argmax_tokens.first().copied().ok_or_else(|| {
                ModelError::InvalidShape("missing single-step argmax token".into())
            })?)
        };
        let kept = model
            .commit_verify_direct(
                backend,
                target_cache,
                &dir.state,
                &[0],
                tap_width_usize,
                false,
            )?
            .map(|(tensor, raw, is_f16, n_ctx)| PendingTaps::OwnedDirect {
                sync_guard: DirectCommitSyncGuard,
                tensor,
                raw,
                is_f16,
                n_ctx,
            });
        return Ok((next_tok, dir.target_hiddens, kept));
    }
    scratch.invalidate_qwen4();
    sync_direct_qwen4()?;
    let (logits, h_out, _, maybe_taps) = model.forward_verify_batch_tapped(
        backend,
        &[cur_tok],
        target_cache,
        tap_layers,
        dflash.tap_mode(),
    )?;
    let next_tok = select_single_token(backend, &logits, sample_cfg, prng, seen_tokens)?;
    Ok((
        next_tok,
        need_hidden.then_some(h_out),
        maybe_taps.map(PendingTaps::Tensor),
    ))
}
