//! Zero-MLX 2-Command-Buffer direct Metal 3/4 execution for [`Qwen4MoeModel`].
//!
//! Executes Embed + all 40 hybrid GDN/QSA/PLE/MoE layers + Final HC + fused `lm_head + tile-argmax`
//! inside TWO early-kicked Metal 3/4 Command Buffers (`CB_0` = Layers `0..3`, `CB_1` = Layers
//! `4..39` + `lm_head`), plus 1-CB GPU commit/rollback across all layers.
//!
//! Supports `Dense`, `MLX Affine`, and `FITQ` (`Trellis`/`Plain8`/`Int8Row`/`PackedRow`,
//! homogeneous and mixed-code MoE) checkpoints natively; falls back to `libmlx` when
//! `OXIL_NO_DIRECT_QWEN4=1` is set.

#[cfg(test)]
pub(crate) static DIRECT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

use oxil_backend::oxil_metal::{self, Qwen4LayerCacheDesc, Qwen4PlanDesc, RawBuf};
use oxil_backend::{MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::to_i32;
use crate::qwen4::dflash_config::DFlashTapMode;
use crate::qwen4::dflash_direct::prefer_metal4_queue;
pub(crate) use crate::qwen4::direct_plan::DirectQwen4Cache;
use crate::qwen4::direct_scratch::CachedDirectQwen4;
use crate::qwen4::{AttentionBranch, Qwen4MoeModel};

/// Captured snapshot state for committing a direct Metal speculative verify step.
pub(super) struct DirectVerifyState {
    pub(super) plan: Qwen4PlanDesc,
    caches: Vec<Qwen4LayerCacheDesc>,
    tokens: Vec<TokenId>,
    snap_gen: u64,
}

/// Result of a direct Metal speculative verify step (`1 <= L <= 16`, linear or arbitrary tree).
pub(super) struct DirectVerifyOut {
    pub(super) argmax_tokens: Vec<u32>,
    pub(super) logits: Option<Tensor>,
    pub(super) target_hiddens: Option<Tensor>,
    pub(super) state: DirectVerifyState,
}

/// Kept taps returned by [`Qwen4MoeModel::commit_verify_direct_cached`].
pub(super) enum DirectCommitTaps {
    Scratch {
        raw: RawBuf,
        is_f16: bool,
        n_ctx: usize,
    },
    Owned {
        tensor: Tensor,
        raw: RawBuf,
        is_f16: bool,
        n_ctx: usize,
    },
}

enum PleUpfront {
    None,
    Inline(Vec<u16>, bool),
    Tensor {
        _owner: Tensor,
        raw: RawBuf,
        is_f16: bool,
    },
}

impl PleUpfront {
    #[allow(clippy::type_complexity)]
    fn as_args(&self) -> (Option<(RawBuf, bool)>, Option<(&[u16], bool)>) {
        match self {
            Self::None => (None, None),
            Self::Inline(v, f16) => (None, Some((v.as_slice(), *f16))),
            Self::Tensor { raw, is_f16, .. } => (Some((*raw, *is_f16)), None),
        }
    }

    const fn needs_mlx_sync(&self) -> bool {
        matches!(self, Self::Tensor { .. })
    }
}

pub(super) fn alloc_zeros_act(
    backend: &MlxBackend,
    shape: &[i32],
    act_is_f16: bool,
) -> Result<Tensor, ModelError> {
    if act_is_f16 {
        Ok(backend.zeros_f16(shape)?)
    } else {
        Ok(backend.zeros_bf16(shape)?)
    }
}

impl Qwen4MoeModel {
    fn lookup_ple_upfront(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        parents: &[i8],
        cache: &Qwen4Cache,
    ) -> Result<Option<PleUpfront>, ModelError> {
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter()) {
            if let (Some(ple), LayerCache::Gdn(gc)) = (&layer.ple, slot) {
                if let Some((inline, is_f16)) =
                    ple.lookup_embeddings_inline_direct(backend, tokens, parents, gc)?
                {
                    return Ok(Some(PleUpfront::Inline(inline, is_f16)));
                }
                let emb = ple.lookup_embeddings_for_direct(backend, tokens, parents, gc)?;
                let info = backend.inspect_metal_buf(&emb)?;
                if !info.is_contiguous
                    || !info.raw.offset.is_multiple_of(16)
                    || (info.dtype != 0 && info.dtype != 1)
                {
                    return Ok(None);
                }
                return Ok(Some(PleUpfront::Tensor {
                    _owner: emb,
                    raw: info.raw,
                    is_f16: info.dtype == 1,
                }));
            }
        }
        Ok(Some(PleUpfront::None))
    }

    pub(super) fn commit_direct_metadata(
        &self,
        cache: &mut Qwen4Cache,
        tokens: &[TokenId],
        commit_indices: &[usize],
    ) {
        let keep = commit_indices.len();
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            match (&layer.attn_branch, slot) {
                (AttentionBranch::Gdn(_), LayerCache::Gdn(gc)) => {
                    if let Some(ple) = layer.ple.as_ref() {
                        ple.advance_history_on_commit(gc, tokens, commit_indices);
                    }
                }
                (AttentionBranch::Full(fa), LayerCache::Attention(ac)) => {
                    let cr = fa.indexer.compress_ratio;
                    let total = ac.raw_index_tail_len + keep;
                    ac.offset += keep;
                    ac.raw_index_len += keep;
                    ac.pooled_blocks += total / cr;
                    ac.raw_index_tail_len = total % cr;
                }
                _ => {}
            }
        }
    }

    /// Runs 1-token direct Metal 3/4 decode (`in_place_commit = true`), optionally capturing
    /// all 40 post-layer materialized `[1, 1, HC*H]` hidden states for the KL/layer oracle.
    pub(super) fn try_forward_decode_one_direct(
        &self,
        backend: &MlxBackend,
        token: TokenId,
        cache: &mut Qwen4Cache,
        capture_layers: bool,
    ) -> Result<Option<(Tensor, Vec<Tensor>)>, ModelError> {
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };
        if token.0 >= plan.embed_tokens.out_features {
            return Ok(None);
        }
        let Some(ple_holder) = self.lookup_ple_upfront(backend, &[token], &[-1], cache)? else {
            return Ok(None);
        };
        let Some((layer_caches, _)) =
            self.prepare_direct_caches(backend, &plan, cache, 1, false, None)?
        else {
            return Ok(None);
        };
        let logits =
            backend.alloc_uninit_act(&[1, 1, to_i32(self.config.vocab_size)?], plan.act_is_f16)?;
        let lg_info = backend.inspect_metal_buf(&logits)?;
        let (oracle_tensor, oracle_raw) = if capture_layers {
            let t = backend.alloc_uninit_typed(
                &[
                    to_i32(self.layers.len())?,
                    to_i32(self.config.hc_count * self.config.hidden_size)?,
                ],
                2,
            )?;
            let raw = backend.inspect_metal_buf(&t)?.raw;
            (Some(t), Some(raw))
        } else {
            (None, None)
        };
        let (ple_arg, ple_inline) = ple_holder.as_args();

        backend.sync_for_metal();
        let _ = oxil_metal::qwen4_forward_step(
            &plan,
            &layer_caches,
            &[token.0],
            &[-1],
            ple_arg,
            ple_inline,
            &[],
            0,
            Some(lg_info.raw),
            oracle_raw,
            None,
            true,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        drop(ple_holder);

        self.commit_direct_metadata(cache, &[token], &[0]);

        let mut traces = Vec::new();
        if let Some(ot) = oracle_tensor {
            let width = to_i32(self.config.hc_count * self.config.hidden_size)?;
            traces.reserve(self.layers.len());
            for li in 0..self.layers.len() {
                let li_i = to_i32(li)?;
                let row = backend.slice(&ot, &[li_i, 0], &[li_i + 1, width])?;
                traces.push(backend.reshape(&row, &[1, 1, width])?);
            }
        }
        Ok(Some((logits, traces)))
    }

    /// Runs 1-token direct Metal 3/4 greedy decode using fused FP32 register tile-argmax
    /// (`zero [1, V] BF16 logit truncation`, exact parity with speculative `DFlash2`/`MTP` greedy).
    pub(super) fn try_forward_decode_greedy_direct(
        &self,
        backend: &MlxBackend,
        token: TokenId,
        cache: &mut Qwen4Cache,
    ) -> Result<Option<TokenId>, ModelError> {
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };
        if token.0 >= plan.embed_tokens.out_features {
            return Ok(None);
        }
        let Some(ple_holder) = self.lookup_ple_upfront(backend, &[token], &[-1], cache)? else {
            return Ok(None);
        };
        let Some((layer_caches, _)) =
            self.prepare_direct_caches(backend, &plan, cache, 1, false, None)?
        else {
            return Ok(None);
        };
        let (ple_arg, ple_inline) = ple_holder.as_args();

        backend.sync_for_metal();
        let step = oxil_metal::qwen4_forward_step(
            &plan,
            &layer_caches,
            &[token.0],
            &[-1],
            ple_arg,
            ple_inline,
            &[],
            0,
            None,
            None,
            None,
            true,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        drop(ple_holder);

        let Some(&next_id) = step.argmax_tokens.first() else {
            return Err(ModelError::InvalidShape(
                "direct Metal L=1 greedy returned empty argmax_tokens".into(),
            ));
        };
        self.commit_direct_metadata(cache, &[token], &[0]);
        Ok(Some(TokenId(next_id)))
    }

    /// Returns `true` when Direct Metal 3/4 is active for this model and cache, enabling `L <= 16`.
    pub(super) fn supports_direct_l16(&self, backend: &MlxBackend, cache: &Qwen4Cache) -> bool {
        let Ok(Some(plan)) = self.resolve_direct_plan(backend) else {
            return false;
        };
        self.validate_caches_readonly(backend, cache, u32::from(plan.act_is_f16))
            .unwrap_or(false)
    }

    /// Runs 2-CB Early-Kick direct Metal 3/4 speculative verify (`1 <= L <= 16`, linear or arbitrary
    /// tree). When `need_logits == false` (greedy), skips full logits write via tile-argmax.
    /// When `need_hidden == true`, writes final materialized `[1, L, HC*H]` hidden states directly
    /// into an owned MLX `Tensor` (zero extra kernels, for `Lightning MTP` sync).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_forward_verify_direct(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        parents: &[i8],
        cache: &mut Qwen4Cache,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
        need_logits: bool,
        need_hidden: bool,
    ) -> Result<Option<DirectVerifyOut>, ModelError> {
        self.try_forward_verify_direct_cached(
            backend,
            tokens,
            parents,
            cache,
            tap_layers,
            tap_mode,
            need_logits,
            need_hidden,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_forward_verify_direct_cached(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        parents: &[i8],
        cache: &mut Qwen4Cache,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
        need_logits: bool,
        need_hidden: bool,
        cached_slot: Option<&mut Option<CachedDirectQwen4>>,
    ) -> Result<Option<DirectVerifyOut>, ModelError> {
        let l = tokens.len();
        if l == 0 || l > 16 || parents.len() != l {
            return Ok(None);
        }
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };
        if tokens.iter().any(|t| t.0 >= plan.embed_tokens.out_features) {
            return Ok(None);
        }
        let has_fork = parents
            .iter()
            .enumerate()
            .skip(1)
            .any(|(i, &p)| usize::try_from(p).ok() != Some(i - 1));
        let Some(ple_holder) = self.lookup_ple_upfront(backend, tokens, parents, cache)? else {
            return Ok(None);
        };
        let Some((layer_caches, cache_hit)) =
            self.prepare_direct_caches(backend, &plan, cache, l, has_fork, cached_slot)?
        else {
            return Ok(None);
        };

        let (logits_tensor, logits_raw) = if need_logits {
            let t = backend.alloc_uninit_act(
                &[1, to_i32(l)?, to_i32(self.config.vocab_size)?],
                plan.act_is_f16,
            )?;
            let raw = backend.inspect_metal_buf(&t)?.raw;
            (Some(t), Some(raw))
        } else {
            (None, None)
        };
        let (hidden_tensor, hidden_raw) = if need_hidden {
            let hc_w = self.config.hc_count * self.config.hidden_size;
            let t = backend.alloc_uninit_act(&[1, to_i32(l)?, to_i32(hc_w)?], plan.act_is_f16)?;
            let raw = backend.inspect_metal_buf(&t)?.raw;
            (Some(t), Some(raw))
        } else {
            (None, None)
        };
        let tok_u32: Vec<u32> = tokens.iter().map(|t| t.0).collect();
        let tap_u32: Vec<u32> = tap_layers
            .iter()
            .map(|&i| u32::try_from(i).unwrap_or(0))
            .collect();
        let tap_mode_u32 = match tap_mode {
            DFlashTapMode::PostNextHcMix => 0u32,
            DFlashTapMode::LayerOutputMean => 1u32,
        };
        let (ple_arg, ple_inline) = ple_holder.as_args();

        if !cache_hit || ple_holder.needs_mlx_sync() || need_logits || need_hidden {
            backend.sync_for_metal();
        }
        let step_out = oxil_metal::qwen4_forward_step(
            &plan,
            &layer_caches,
            &tok_u32,
            parents,
            ple_arg,
            ple_inline,
            &tap_u32,
            tap_mode_u32,
            logits_raw,
            None,
            hidden_raw,
            false,
            prefer_metal4_queue(),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        drop(ple_holder);

        Ok(Some(DirectVerifyOut {
            argmax_tokens: step_out.argmax_tokens,
            logits: logits_tensor,
            target_hiddens: hidden_tensor,
            state: DirectVerifyState {
                plan,
                caches: layer_caches,
                tokens: tokens.to_vec(),
                snap_gen: step_out.snap_gen,
            },
        }))
    }

    /// Commits `commit_indices` across all 30 GDN + 1 PLE + 10 QSA layers in ONE Metal 3/4 CB
    /// and gathers kept taps (if `tap_width > 0`) directly into a caller-owned MLX [`Tensor`].
    pub(super) fn commit_verify_direct(
        &self,
        backend: &MlxBackend,
        cache: &mut Qwen4Cache,
        state: &DirectVerifyState,
        commit_indices: &[usize],
        tap_width: usize,
        reuse_taps: bool,
    ) -> Result<Option<(Tensor, RawBuf, bool, usize)>, ModelError> {
        match self.commit_verify_direct_cached(
            backend,
            cache,
            state,
            commit_indices,
            tap_width,
            reuse_taps,
            None,
            None,
            false,
        )? {
            Some(DirectCommitTaps::Owned {
                tensor,
                raw,
                is_f16,
                n_ctx,
            }) => Ok(Some((tensor, raw, is_f16, n_ctx))),
            _ => Ok(None),
        }
    }

    /// Scratch-aware variant of [`Self::commit_verify_direct`] that writes kept taps and/or kept
    /// MTP hiddens straight into persistent [`DecodeScratchGuard`] slabs with `0` MLX allocs and
    /// `0` Metal 4 residency commits per step.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_verify_direct_cached(
        &self,
        backend: &MlxBackend,
        cache: &mut Qwen4Cache,
        state: &DirectVerifyState,
        commit_indices: &[usize],
        tap_width: usize,
        reuse_taps: bool,
        scratch_taps: Option<RawBuf>,
        scratch_hidden: Option<RawBuf>,
        scratch_stable: bool,
    ) -> Result<Option<DirectCommitTaps>, ModelError> {
        let keep = commit_indices.len();
        let (taps_tensor, taps_raw, used_scratch_taps) = if tap_width > 0 && keep > 0 {
            if let Some(raw) = scratch_taps {
                (None, Some(raw), true)
            } else {
                let t = backend.alloc_uninit_act(
                    &[1, to_i32(keep)?, to_i32(tap_width)?],
                    state.plan.act_is_f16,
                )?;
                let raw = backend.inspect_metal_buf(&t)?.raw;
                (Some(t), Some(raw), false)
            }
        } else {
            (None, None, false)
        };
        let idx_u32: Vec<u32> = commit_indices
            .iter()
            .map(|&i| u32::try_from(i).unwrap_or(0))
            .collect();
        let out = oxil_metal::qwen4_commit_step(
            &state.plan,
            &state.caches,
            &idx_u32,
            state.snap_gen,
            taps_raw,
            scratch_hidden,
            scratch_stable,
            prefer_metal4_queue(),
            !reuse_taps,
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        self.commit_direct_metadata(cache, &state.tokens, commit_indices);
        let kept = match (taps_tensor, taps_raw, used_scratch_taps) {
            (None, Some(raw), true) if out.taps_mtl_buf != 0 => Some(DirectCommitTaps::Scratch {
                raw,
                is_f16: out.taps_is_f16,
                n_ctx: keep,
            }),
            (Some(tensor), Some(raw), false) if out.taps_mtl_buf != 0 => {
                Some(DirectCommitTaps::Owned {
                    tensor,
                    raw,
                    is_f16: out.taps_is_f16,
                    n_ctx: keep,
                })
            }
            _ => None,
        };
        Ok(kept)
    }
}
