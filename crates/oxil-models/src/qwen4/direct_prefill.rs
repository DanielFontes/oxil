//! Pure Direct Metal 3/4 `Qwen4-35B-A3B` chunked prefill (`M = 1..512`) with Final-Layer
//! Last-Token MoE Skip, 74 MiB aliased scratch slab, `DFlash2` taps, and zero-copy `HYPIC` capture.

#[path = "direct_prefill_prep.rs"]
mod prep;

use oxil_backend::oxil_metal::{
    self, DFlashLinearDesc, Qwen4PlanDesc, Qwen4PrefillCapDesc, Qwen4PrefillOpts,
};
use oxil_backend::{MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::attention::QsaStepCapture;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::to_i32;
use crate::qwen4::dflash_config::DFlashTapMode;
use crate::qwen4::dflash_direct::prefer_metal4_queue;
use crate::qwen4::direct_plan::direct_qwen4_enabled;
use crate::qwen4::direct_target::alloc_zeros_act;
use crate::qwen4::hypic_probe::{PendingGdnCapture, PendingGdnSeam, concat_axis};
use crate::qwen4::{AttentionBranch, CaptureOptions, Qwen4MoeModel};

use self::prep::alloc_opt_act;

/// Maximum micro-chunk size executed inside one 74 MiB Direct Metal prefill slab.
pub(super) const DIRECT_PREFILL_MAX_CHUNK: usize = 512;

/// Selected backend mode for `Qwen4` prefill (`OXIL_QWEN4_PREFILL_BACKEND=mlx|direct|auto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillBackendMode {
    /// Use Pure Direct Metal 3/4 when plan & weights are eligible, falling back to `libmlx`.
    Auto,
    /// Explicitly prefer Pure Direct Metal 3/4 (still falls back safely if weights are unsupported).
    Direct,
    /// Force legacy `libmlx` prefill (`OXIL_QWEN4_PREFILL_BACKEND=mlx` or `OXIL_NO_DIRECT_QWEN4=1`).
    Mlx,
}

/// Resolves the active `Qwen4` prefill backend policy from environment variables.
#[must_use]
pub(crate) fn prefill_backend_mode() -> PrefillBackendMode {
    if !direct_qwen4_enabled() {
        return PrefillBackendMode::Mlx;
    }
    match std::env::var("OXIL_QWEN4_PREFILL_BACKEND")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("mlx" | "MLX" | "0" | "off" | "OFF") => PrefillBackendMode::Mlx,
        Some("direct" | "DIRECT" | "metal" | "METAL" | "1") => PrefillBackendMode::Direct,
        _ => PrefillBackendMode::Auto,
    }
}

/// Diagnostic kill-switch (`OXIL_QWEN4_DISABLE_FINAL_SKIP=1`) disabling Final-Layer MoE Skip.
#[must_use]
pub(crate) fn final_skip_disabled() -> bool {
    matches!(
        std::env::var("OXIL_QWEN4_DISABLE_FINAL_SKIP").as_deref(),
        Ok("1" | "true" | "TRUE")
    )
}

/// Caller-supplied hints enabling bit-identical Final-Layer Last-Token MoE Skip on prefill.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DirectPrefillHints {
    /// `true` when only the final prompt token's head/hidden is needed (`effective_mtp.is_none()`).
    pub(crate) only_last_head: bool,
    /// `true` on the final chunk/sub-step of the prompt; `false` skips final-layer MLP + head.
    pub(crate) is_final_chunk: bool,
    /// Override disabling the final-layer skip (`OXIL_QWEN4_DISABLE_FINAL_SKIP=1`).
    pub(crate) disable_final_skip: bool,
}

impl DirectPrefillHints {
    /// Constructs hints honoring `OXIL_QWEN4_DISABLE_FINAL_SKIP`.
    #[must_use]
    pub(crate) fn for_serving(only_last_head: bool, is_final_chunk: bool) -> Self {
        Self {
            only_last_head,
            is_final_chunk,
            disable_final_skip: final_skip_disabled(),
        }
    }
}

fn plan_supports_direct_prefill(plan: &Qwen4PlanDesc) -> bool {
    let ok = |l: &DFlashLinearDesc| l.kind < 2;
    let ok_p = |ps: &[DFlashLinearDesc]| ps.iter().all(ok);
    if !ok(&plan.embed_tokens)
        || !ok(&plan.lm_head)
        || !ok_p(&plan.final_hc.down_proj)
        || !ok(&plan.final_hc.up_proj)
    {
        return false;
    }
    plan.layers.iter().all(|ly| {
        ok_p(&ly.attn_hc.down_proj)
            && ok(&ly.attn_hc.up_proj)
            && ok_p(&ly.mlp_hc.down_proj)
            && ok(&ly.mlp_hc.up_proj)
            && ok(&ly.moe.router)
            && (ly.moe.has_packed_sg || ok(&ly.moe.sh_gate))
            && ok(&ly.moe.rt_gate_up)
            && ok(&ly.moe.rt_down)
            && ok(&ly.moe.sh_gate_up)
            && ok(&ly.moe.sh_down)
            && (!ly.ple.present || ok_p(&ly.ple.kv_proj))
            && if ly.is_full_attn {
                ok_p(&ly.qsa.qkv_idx_proj) && ok(&ly.qsa.o_proj)
            } else {
                ok_p(&ly.gdn.in_proj_all) && ok(&ly.gdn.out_proj)
            }
    })
}

#[allow(clippy::fn_params_excessive_bools)]
fn prefill_opts(
    only_last_head: bool,
    is_final_chunk: bool,
    disable_final_skip: bool,
    seam_tokens: u32,
    capture_qsa: bool,
    capture_gdn: bool,
) -> Qwen4PrefillOpts {
    Qwen4PrefillOpts {
        only_last_head,
        is_final_chunk,
        disable_final_skip,
        compute_argmax: false,
        prefer_metal4: prefer_metal4_queue(),
        tap_mode: 0,
        seam_tokens,
        capture_qsa,
        capture_gdn,
    }
}

/// Minimum recommended GPU working set (20 GiB -> 32 GB+ Macs) above which `PrefillBackendMode::Auto`
/// selects `libmlx` prefill (`1024..=2048`-token chunks with `mlx::gather_qmm` + NAX Flash Attention)
/// over 512-token Direct Metal prefill. On `< 20 GiB` working sets (24 GB Macs), MLX is already
/// clamped to 256-token steps and risks swap spikes, so Direct Metal's bounded 74 MiB scratch wins.
const AUTO_DIRECT_PREFILL_MAX_WORKING_SET: u64 = 20 * 1024 * 1024 * 1024;

/// Returns `true` when `PrefillBackendMode::Auto` should prefer Direct Metal prefill for the given
/// `recommended_working_set_bytes` (`0` = unknown working set -> stay on `libmlx`).
#[must_use]
pub(super) const fn direct_prefill_auto_eligible_for_ws(working_set_bytes: u64) -> bool {
    working_set_bytes > 0 && working_set_bytes < AUTO_DIRECT_PREFILL_MAX_WORKING_SET
}

impl Qwen4MoeModel {
    /// Returns the preferred Direct Metal micro-chunk cap (`512`, or `256` on `< 20 GiB` Macs,
    /// honoring `OXIL_PREFILL_STEP_TOKENS` clamped to `1..=512`).
    #[must_use]
    #[allow(clippy::unused_self)]
    pub(super) fn direct_prefill_chunk_cap(&self, backend: &MlxBackend) -> usize {
        if let Ok(raw) = std::env::var("OXIL_PREFILL_STEP_TOKENS")
            && let Ok(v) = raw.trim().parse::<usize>()
            && v > 0
        {
            return v.clamp(1, DIRECT_PREFILL_MAX_CHUNK);
        }
        let ws = backend.recommended_working_set_bytes().as_bytes();
        if ws > 0 && ws < AUTO_DIRECT_PREFILL_MAX_WORKING_SET {
            256
        } else {
            DIRECT_PREFILL_MAX_CHUNK
        }
    }

    /// Returns `true` when Direct Metal prefill is selected by policy (`OXIL_QWEN4_PREFILL_BACKEND`)
    /// and this model's weights are eligible.
    ///
    /// In `Auto` mode, only `< 20 GiB` working-set Macs (24 GB) use Direct Metal prefill; 32 GB+
    /// Macs stay on `libmlx` (`1024..=2048`-token steps) to avoid 4x MoE DRAM re-reads on `M <= 512`.
    pub(super) fn direct_prefill_active(&self, backend: &MlxBackend) -> bool {
        let mode = prefill_backend_mode();
        let allowed = match mode {
            PrefillBackendMode::Mlx => false,
            PrefillBackendMode::Direct => true,
            PrefillBackendMode::Auto => direct_prefill_auto_eligible_for_ws(
                backend.recommended_working_set_bytes().as_bytes(),
            ),
        };
        allowed
            && self
                .resolve_direct_prefill_plan(backend)
                .ok()
                .flatten()
                .is_some()
    }

    fn resolve_direct_prefill_plan(
        &self,
        backend: &MlxBackend,
    ) -> Result<Option<Qwen4PlanDesc>, ModelError> {
        if prefill_backend_mode() == PrefillBackendMode::Mlx {
            return Ok(None);
        }
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            return Ok(None);
        };
        Ok(plan_supports_direct_prefill(&plan).then_some(plan))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_prefill_micro(
        &self,
        backend: &MlxBackend,
        plan: &Qwen4PlanDesc,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        caps: &[Qwen4PrefillCapDesc],
        capture_gdn: bool,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
        emit_hidden: bool,
        emit_logits: bool,
        opts: &Qwen4PrefillOpts,
    ) -> Result<
        Option<(
            Option<Tensor>,
            Option<Tensor>,
            Option<Tensor>,
            Vec<Option<Tensor>>,
        )>,
        ModelError,
    > {
        let Some(ple_holder) = self.lookup_ple_prefill(backend, tokens, cache)? else {
            return Ok(None);
        };
        let Some(prep) =
            self.prepare_direct_prefill_caches(backend, plan, cache, tokens.len(), capture_gdn)?
        else {
            return Ok(None);
        };
        let m = tokens.len();
        let out_rows = to_i32(if opts.only_last_head { 1 } else { m })?;
        let hc_w = to_i32(self.config.hc_count * self.config.hidden_size)?;
        let (hidden_t, hidden_raw) =
            alloc_opt_act(backend, emit_hidden, &[1, out_rows, hc_w], plan.act_is_f16)?;
        let (logits_t, logits_raw) = alloc_opt_act(
            backend,
            emit_logits,
            &[1, out_rows, to_i32(self.config.vocab_size)?],
            plan.act_is_f16,
        )?;
        let tap_w = to_i32(tap_layers.len() * self.config.hidden_size)?;
        let (taps_t, taps_raw) = alloc_opt_act(
            backend,
            !tap_layers.is_empty(),
            &[1, to_i32(m)?, tap_w],
            plan.act_is_f16,
        )?;
        let tok_u32: Vec<u32> = tokens.iter().map(|t| t.0).collect();
        let tap_u32: Vec<u32> = tap_layers
            .iter()
            .map(|&i| u32::try_from(i).unwrap_or(0))
            .collect();
        let (ple_arg, ple_inline) = ple_holder.as_args();
        let mut eff_opts = *opts;
        eff_opts.tap_mode = match tap_mode {
            DFlashTapMode::PostNextHcMix => 0,
            DFlashTapMode::LayerOutputMean => 1,
        };
        backend.sync_for_metal();
        let _ = oxil_metal::qwen4_prefill_chunk(
            plan,
            &prep.descs,
            caps,
            &tok_u32,
            ple_arg,
            ple_inline,
            &tap_u32,
            taps_raw,
            logits_raw,
            hidden_raw,
            &eff_opts,
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        drop(ple_holder);
        self.commit_direct_prefill_metadata(cache, tokens, &prep.quest_written);
        Ok(Some((hidden_t, logits_t, taps_t, prep.gdn_s_starts)))
    }

    /// Runs Pure Direct Metal 3/4 chunked prefill over arbitrary-length `tokens` (`<= 512`-token micro-chunks).
    pub(super) fn try_forward_prefill_direct(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
        hints: DirectPrefillHints,
    ) -> Result<Option<(Tensor, Option<Tensor>)>, ModelError> {
        let Some(plan) = (!tokens.is_empty())
            .then(|| self.resolve_direct_prefill_plan(backend))
            .transpose()?
            .flatten()
        else {
            return Ok(None);
        };
        if tokens.iter().any(|t| t.0 >= plan.embed_tokens.out_features) {
            return Ok(None);
        }
        let cap = self.direct_prefill_chunk_cap(backend);
        let (mut hidden_parts, mut tap_parts, mut last_hidden, mut offset) =
            (Vec::new(), Vec::new(), None, 0usize);
        while offset < tokens.len() {
            let end = (offset + cap).min(tokens.len());
            let sub_is_final = hints.is_final_chunk && end >= tokens.len();
            let opts = prefill_opts(
                hints.only_last_head,
                sub_is_final,
                hints.disable_final_skip,
                0,
                false,
                false,
            );
            let res = self.run_prefill_micro(
                backend,
                &plan,
                &tokens[offset..end],
                cache,
                &[],
                false,
                tap_layers,
                tap_mode,
                !hints.only_last_head || sub_is_final,
                false,
                &opts,
            )?;
            let Some((h_opt, _, t_opt, _)) = res else {
                if offset == 0 {
                    return Ok(None);
                }
                return Err(ModelError::InvalidShape(
                    "direct prefill cache mismatch mid-chunk".into(),
                ));
            };
            if let Some(t) = t_opt {
                tap_parts.push(t);
            }
            if let Some(h) = h_opt {
                if hints.only_last_head {
                    last_hidden = Some(h);
                } else {
                    hidden_parts.push(h);
                }
            }
            offset = end;
        }
        let merged_taps = match tap_parts.len() {
            0 => None,
            1 => tap_parts.pop(),
            _ => Some(concat_axis(backend, &tap_parts, 1)?),
        };
        let final_hidden = if hints.only_last_head {
            match last_hidden {
                Some(h) => h,
                None => alloc_zeros_act(backend, &[1, 1, 1], plan.act_is_f16)?,
            }
        } else if hidden_parts.len() == 1 {
            hidden_parts
                .pop()
                .ok_or_else(|| ModelError::InvalidShape("missing direct prefill hidden".into()))?
        } else {
            concat_axis(backend, &hidden_parts, 1)?
        };
        Ok(Some((final_hidden, merged_taps)))
    }

    /// Runs Pure Direct Metal 3/4 prefill directly returning final-token `[1, 1, vocab_size]` logits.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn try_forward_prefill_logits_direct(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        disable_final_skip: bool,
    ) -> Result<Option<Tensor>, ModelError> {
        let Some(plan) = (!tokens.is_empty())
            .then(|| self.resolve_direct_prefill_plan(backend))
            .transpose()?
            .flatten()
        else {
            return Ok(None);
        };
        if tokens.iter().any(|t| t.0 >= plan.embed_tokens.out_features) {
            return Ok(None);
        }
        let cap = self.direct_prefill_chunk_cap(backend);
        let (mut final_logits, mut offset) = (None, 0usize);
        while offset < tokens.len() {
            let end = (offset + cap).min(tokens.len());
            let sub_is_final = end >= tokens.len();
            let opts = prefill_opts(true, sub_is_final, disable_final_skip, 0, false, false);
            let res = self.run_prefill_micro(
                backend,
                &plan,
                &tokens[offset..end],
                cache,
                &[],
                false,
                &[],
                DFlashTapMode::LayerOutputMean,
                false,
                sub_is_final,
                &opts,
            )?;
            let Some((_, lg_opt, _, _)) = res else {
                if offset == 0 {
                    return Ok(None);
                }
                return Err(ModelError::InvalidShape(
                    "direct prefill logits cache mismatch mid-chunk".into(),
                ));
            };
            if let Some(lg) = lg_opt {
                final_logits = Some(lg);
            }
            offset = end;
        }
        Ok(final_logits)
    }

    /// Runs one bounded (`1 <= M <= 512`) Direct Metal 3/4 prefill sub-step with optional zero-copy
    /// `HYPIC` QSA/GDN capture and optional `DFlash2` taps.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn try_forward_prefill_direct_capturing(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        cap_opts: CaptureOptions,
        capture_qsa: bool,
        tap_layers: &[usize],
        tap_mode: DFlashTapMode,
        hints: DirectPrefillHints,
    ) -> Result<
        Option<(
            Tensor,
            Vec<QsaStepCapture>,
            Vec<PendingGdnCapture>,
            Option<Tensor>,
        )>,
        ModelError,
    > {
        let m = tokens.len();
        let Some(plan) = (m > 0 && m <= DIRECT_PREFILL_MAX_CHUNK)
            .then(|| self.resolve_direct_prefill_plan(backend))
            .transpose()?
            .flatten()
        else {
            return Ok(None);
        };
        if tokens.iter().any(|t| t.0 >= plan.embed_tokens.out_features) {
            return Ok(None);
        }
        let caps_alloc =
            self.alloc_capture_buffers(backend, m, plan.act_is_f16, capture_qsa, cap_opts)?;
        let want_seam =
            cap_opts.capture_gdn && cap_opts.seam_tokens > 0 && m > cap_opts.seam_tokens;
        let seam_u32 = if want_seam {
            u32::try_from(cap_opts.seam_tokens).unwrap_or(0)
        } else {
            0
        };
        let opts = prefill_opts(
            hints.only_last_head,
            hints.is_final_chunk,
            hints.disable_final_skip,
            seam_u32,
            capture_qsa,
            cap_opts.capture_gdn,
        );
        let Some((h_opt, _, taps_t, mut s_starts)) = self.run_prefill_micro(
            backend,
            &plan,
            tokens,
            cache,
            &caps_alloc.descs,
            cap_opts.capture_gdn,
            tap_layers,
            tap_mode,
            !hints.only_last_head || hints.is_final_chunk,
            false,
            &opts,
        )?
        else {
            return Ok(None);
        };
        let (mut qsa_captures, mut gdn_captures) = (Vec::new(), Vec::new());
        let (m_i, sw_i) = (to_i32(m)?, to_i32(cap_opts.seam_tokens)?);
        for (li, ((layer, slot), (q_raw, g_raw))) in self
            .layers
            .iter()
            .zip(cache.layers.iter())
            .zip(caps_alloc.qsa_raw.into_iter().zip(caps_alloc.gdn_raw))
            .enumerate()
        {
            if let Some((pre_rope_k, values, raw_index_keys)) = q_raw {
                qsa_captures.push(QsaStepCapture {
                    pre_rope_k,
                    values,
                    raw_index_keys,
                    values_tq4: None,
                });
            }
            if let (
                AttentionBranch::Gdn(g),
                LayerCache::Gdn(gc),
                Some((k_full, g_full, beta_full, s_seam_opt)),
            ) = (&layer.attn_branch, slot, g_raw)
            {
                let s_start = s_starts[li]
                    .take()
                    .ok_or_else(|| ModelError::InvalidShape("missing GDN s_start".into()))?;
                let s_end = gc
                    .recurrent_state
                    .clone()
                    .ok_or_else(|| ModelError::InvalidShape("missing GDN s_end".into()))?;
                let conv_state_end = gc
                    .conv_state
                    .clone()
                    .ok_or_else(|| ModelError::InvalidShape("missing GDN conv_state".into()))?;
                let gamma_full = backend.gdn_gamma_tensor(&g_full)?;
                let seam = if let Some(s_seam) = s_seam_opt {
                    let (hk, hv, dk) = (
                        to_i32(g.num_k_heads)?,
                        to_i32(g.num_v_heads)?,
                        to_i32(g.head_k_dim)?,
                    );
                    let k_seam = backend.slice(&k_full, &[0, 0, 0, 0], &[1, sw_i, hk, dk])?;
                    let g_seam = backend.slice(&g_full, &[0, 0, 0], &[1, sw_i, hv])?;
                    let beta_seam = backend.slice(&beta_full, &[0, 0, 0], &[1, sw_i, hv])?;
                    let k_body = backend.slice(&k_full, &[0, sw_i, 0, 0], &[1, m_i, hk, dk])?;
                    let g_body = backend.slice(&g_full, &[0, sw_i, 0], &[1, m_i, hv])?;
                    let beta_body = backend.slice(&beta_full, &[0, sw_i, 0], &[1, m_i, hv])?;
                    let gamma_body = backend.gdn_gamma_tensor(&g_body)?;
                    Some(PendingGdnSeam {
                        k_seam,
                        g_seam,
                        beta_seam,
                        k_body,
                        g_body,
                        beta_body,
                        s_seam,
                        gamma_body,
                        seam_tokens: cap_opts.seam_tokens,
                    })
                } else {
                    None
                };
                gdn_captures.push(PendingGdnCapture {
                    seam,
                    k_full,
                    g_full,
                    beta_full,
                    s_start,
                    s_end,
                    conv_state_end,
                    gamma_full,
                });
            }
        }
        let hidden = match h_opt {
            Some(h) => h,
            None => alloc_zeros_act(backend, &[1, 1, 1], plan.act_is_f16)?,
        };
        Ok(Some((hidden, qsa_captures, gdn_captures, taps_t)))
    }
}

#[cfg(test)]
mod policy_tests {
    use super::direct_prefill_auto_eligible_for_ws;

    #[test]
    fn auto_direct_prefill_targets_only_tight_working_sets() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert!(!direct_prefill_auto_eligible_for_ws(0));
        assert!(direct_prefill_auto_eligible_for_ws(16 * GIB));
        assert!(direct_prefill_auto_eligible_for_ws(18 * GIB));
        assert!(!direct_prefill_auto_eligible_for_ws(20 * GIB));
        assert!(!direct_prefill_auto_eligible_for_ws(48 * GIB));
        assert!(!direct_prefill_auto_eligible_for_ws(96 * GIB));
    }
}
