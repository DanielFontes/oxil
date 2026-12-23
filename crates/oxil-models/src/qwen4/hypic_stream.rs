//! Bounded-RAM streaming `HYPIC-Qwen4` chunk recorder supporting `16K+` semantic chunks.
//!
//! Splits any chunk longer than `MAX_LIVE_STEP_TOKENS` into GPU sub-steps, compressing each
//! QSA sub-capture immediately into `RoPE-split TQ4` (or `K8V8` INT8) and incrementally
//! composing `GatedDeltaNet` affine transition matrices via active-head Metal transitions.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};
use oxil_kv::{GdnLayerTransition, QsaLayerChunk};

use crate::ModelError;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::cache_tq4::KvQuantMode;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::{DFlashKvRing, DFlashTapMode};
use crate::qwen4::direct_prefill::DirectPrefillHints;
use crate::qwen4::hot_mtp::HotMtpState;
use crate::qwen4::hypic_gdn_stream::{
    RecordProfiler, StreamGdnLayerAcc, finish_stream_gdn, init_stream_gdn, step_stream_gdn,
};
use crate::qwen4::hypic_probe::{compress_qsa_layers, finalize_prefix_only_gdn, push_qsa_eval};
use crate::qwen4::mtp::MtpDraftModel;
use crate::qwen4::{CaptureOptions, Qwen4MoeModel};

/// Configuration for streaming one semantic chunk through bounded GPU sub-steps.
#[derive(Clone, Copy)]
pub(super) struct StreamRecordOpts {
    pub(super) seam_tokens: usize,
    pub(super) is_prefix_only: bool,
    pub(super) capture_qsa: bool,
    pub(super) decay_threshold: f32,
    pub(super) kv_mode: KvQuantMode,
    pub(super) chunk_start_global: usize,
}

impl Qwen4MoeModel {
    /// Streams `chunk_tokens` through GPU sub-steps, returning `(final_hidden, compressed_qsa, gdn_layers)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_chunk_streamed(
        &self,
        backend: &MlxBackend,
        chunk_tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        opts: StreamRecordOpts,
        mtp_ctx: Option<(&MtpDraftModel, &mut HotMtpState)>,
        dflash_ctx: Option<(&DFlash2DraftModel, &mut DFlashKvRing, usize)>,
        prof: &mut RecordProfiler,
    ) -> Result<(Tensor, Vec<QsaLayerChunk>, Vec<GdnLayerTransition>), ModelError> {
        let only_last_head = mtp_ctx.is_none();
        self.record_chunk_streamed_with_hints(
            backend,
            chunk_tokens,
            cache,
            opts,
            mtp_ctx,
            dflash_ctx,
            prof,
            only_last_head,
            true,
        )
    }

    /// Streams `chunk_tokens` through GPU sub-steps (preferring Pure Direct Metal 3/4 when
    /// eligible) with explicit Final-Layer Last-Token MoE Skip hints (`only_last_head`, `is_final_chunk`).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn record_chunk_streamed_with_hints(
        &self,
        backend: &MlxBackend,
        chunk_tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        opts: StreamRecordOpts,
        mut mtp_ctx: Option<(&MtpDraftModel, &mut HotMtpState)>,
        mut dflash_ctx: Option<(&DFlash2DraftModel, &mut DFlashKvRing, usize)>,
        prof: &mut RecordProfiler,
        only_last_head: bool,
        is_final_chunk: bool,
    ) -> Result<(Tensor, Vec<QsaLayerChunk>, Vec<GdnLayerTransition>), ModelError> {
        let StreamRecordOpts {
            seam_tokens,
            is_prefix_only,
            capture_qsa,
            decay_threshold,
            kv_mode,
            chunk_start_global,
        } = opts;
        let n_qsa = self.config.full_attention_layer_count();
        let rotary_dim = self.config.rotary_dim();
        let mut qsa_parts: Vec<Vec<QsaLayerChunk>> = (0..n_qsa).map(|_| Vec::new()).collect();
        let mut gdn_acc: Option<Vec<StreamGdnLayerAcc>> = None;
        let mut last_hidden: Option<Tensor> = None;

        let use_direct = self.direct_prefill_active(backend);
        let step_cap = if use_direct {
            self.live_prefill_step_tokens(backend)
                .min(self.direct_prefill_chunk_cap(backend))
        } else {
            self.live_prefill_step_tokens(backend)
        };
        let mut offset = 0usize;
        let mut sub_idx = 0usize;
        while offset < chunk_tokens.len() {
            let end = (offset + step_cap).min(chunk_tokens.len());
            let sub_toks = &chunk_tokens[offset..end];
            let sub_is_final = is_final_chunk && end >= chunk_tokens.len();
            let sub_opts = CaptureOptions {
                seam_tokens: if !is_prefix_only && sub_idx == 0 {
                    seam_tokens
                } else {
                    0
                },
                capture_gdn: !is_prefix_only,
            };
            prof.sub_steps += 1;
            let t_fwd = prof.tick();
            let sub_end_global = chunk_start_global + end;
            let (tap_layers, tap_mode): (&[usize], DFlashTapMode) = if let Some((df, _, tap_start)) =
                dflash_ctx.as_ref()
                && sub_end_global > *tap_start
            {
                (&df.config().target_layer_ids, df.tap_mode())
            } else {
                (&[], DFlashTapMode::LayerOutputMean)
            };
            let direct_res = if use_direct {
                self.try_forward_prefill_direct_capturing(
                    backend,
                    sub_toks,
                    cache,
                    sub_opts,
                    capture_qsa,
                    tap_layers,
                    tap_mode,
                    DirectPrefillHints::for_serving(only_last_head, sub_is_final),
                )?
            } else {
                None
            };
            let (hidden, raw_qsa, pending_gdn, maybe_taps) = if let Some(res) = direct_res {
                res
            } else if !tap_layers.is_empty() {
                self.forward_hidden_capturing_tapped(
                    backend, sub_toks, cache, sub_opts, tap_layers, tap_mode,
                )?
            } else {
                let (h, rq, pg) =
                    self.forward_hidden_capturing(backend, sub_toks, cache, sub_opts)?;
                (h, rq, pg, None)
            };
            let comp_qsa = if !capture_qsa {
                let mut fb = backend.eval_batch();
                fb.push(&hidden);
                if let Some(taps) = maybe_taps.as_ref() {
                    fb.push(taps);
                }
                fb.eval()?;
                Vec::new()
            } else if prof.enabled {
                let mut fb = backend.eval_batch();
                fb.push(&hidden);
                if let Some(taps) = maybe_taps.as_ref() {
                    fb.push(taps);
                }
                for q in &raw_qsa {
                    fb.push(&q.pre_rope_k);
                    fb.push(&q.values);
                    fb.push(&q.raw_index_keys);
                    if let Some(vt) = q.values_tq4.as_ref() {
                        fb.push(&vt.codes);
                        fb.push(&vt.scales);
                    }
                }
                for p in &pending_gdn {
                    fb.push(&p.gamma_full);
                    fb.push(&p.s_end);
                    fb.push(&p.conv_state_end);
                    if let Some(s) = p.seam.as_ref() {
                        fb.push(&s.gamma_body);
                        fb.push(&s.s_seam);
                    }
                }
                fb.eval()?;
                RecordProfiler::add(&mut prof.fwd_cap_ms, t_fwd);
                let t_qc = prof.tick();
                let comp = compress_qsa_layers(backend, &raw_qsa, rotary_dim, kv_mode)?;
                let mut qb = backend.eval_batch();
                for q in &comp {
                    push_qsa_eval(&mut qb, q);
                }
                qb.eval()?;
                RecordProfiler::add(&mut prof.qsa_comp_ms, t_qc);
                comp
            } else {
                let comp = compress_qsa_layers(backend, &raw_qsa, rotary_dim, kv_mode)?;
                let mut fb = backend.eval_batch();
                fb.push(&hidden);
                if let Some(taps) = maybe_taps.as_ref() {
                    fb.push(taps);
                }
                for q in &comp {
                    push_qsa_eval(&mut fb, q);
                }
                for p in &pending_gdn {
                    fb.push(&p.gamma_full);
                    fb.push(&p.s_end);
                    fb.push(&p.conv_state_end);
                    if let Some(s) = p.seam.as_ref() {
                        fb.push(&s.gamma_body);
                        fb.push(&s.s_seam);
                    }
                }
                fb.eval()?;
                comp
            };
            drop(raw_qsa);
            if let Some((mtp, ms)) = mtp_ctx.as_mut() {
                let t_m = prof.tick();
                ms.ingest_prefill_substep(mtp, self, backend, &hidden, sub_toks)?;
                RecordProfiler::add(&mut prof.mtp_ms, t_m);
            }
            if let Some((df, ring, _)) = dflash_ctx.as_mut() {
                let t_d = prof.tick();
                if let Some(taps) = maybe_taps.as_ref() {
                    df.append_context_hidden(backend, taps, ring)?;
                } else {
                    ring.advance_skipped_prefix(sub_toks.len());
                }
                RecordProfiler::add(&mut prof.dflash_ms, t_d);
            }

            if capture_qsa {
                for (layer_slot, q_part) in qsa_parts.iter_mut().zip(comp_qsa) {
                    layer_slot.push(q_part);
                }
            }

            if !is_prefix_only {
                let t_gdn = prof.tick();
                match gdn_acc.as_mut() {
                    None => {
                        gdn_acc = Some(init_stream_gdn(
                            backend,
                            pending_gdn,
                            decay_threshold,
                            prof,
                        )?);
                        RecordProfiler::add(&mut prof.gdn_init_ms, t_gdn);
                    }
                    Some(acc) => {
                        step_stream_gdn(backend, acc, pending_gdn, decay_threshold, prof)?;
                        RecordProfiler::add(&mut prof.gdn_step_ms, t_gdn);
                    }
                }
            }

            last_hidden = Some(hidden);
            offset = end;
            sub_idx += 1;
            if step_cap <= 1_024 || (sub_idx.is_multiple_of(2) && offset < chunk_tokens.len()) {
                let t_c = prof.tick();
                backend.clear_cache();
                RecordProfiler::add(&mut prof.clear_ms, t_c);
            }
        }

        let final_hidden =
            last_hidden.ok_or_else(|| ModelError::InvalidShape("empty recorded chunk".into()))?;
        if !capture_qsa {
            return Ok((final_hidden, Vec::new(), Vec::new()));
        }
        let t_cat = prof.tick();
        let mut merged_qsa = Vec::with_capacity(n_qsa);
        let mut qsa_batch = backend.eval_batch();
        for parts in qsa_parts {
            let merged = QsaLayerChunk::concat_seq(backend, &parts)?;
            push_qsa_eval(&mut qsa_batch, &merged);
            merged_qsa.push(merged);
        }
        qsa_batch.eval()?;
        RecordProfiler::add(&mut prof.qsa_concat_ms, t_cat);

        let t_fin = prof.tick();
        let gdn_layers = match gdn_acc {
            Some(acc) => finish_stream_gdn(backend, acc)?,
            None => finalize_prefix_only_gdn(backend, &final_hidden, &[], cache)?,
        };
        RecordProfiler::add(&mut prof.gdn_finish_ms, t_fin);
        Ok((final_hidden, merged_qsa, gdn_layers))
    }
}
