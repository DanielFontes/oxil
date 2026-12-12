//! Low-level `HYPIC-Qwen4` stitching, seam drift probing, and boundary snapshot helpers.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape, TokenId};
use oxil_kv::{CachedChunkEntry, DriftObservation, PlannedChunk};
use serde::Serialize;

use crate::ModelError;
use crate::qwen4::attention::QsaStepCapture;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::KvQuantMode;
use crate::qwen4::hyper_conn::GatedResidual;
use crate::qwen4::hypic_probe::{PendingGdnCapture, concat_axis, probe_seam_drift};
use crate::qwen4::{AttentionBranch, CaptureOptions, Qwen4MoeModel};

/// Summary statistics produced when recording a cold prompt into [`oxil_kv::HypicStore`].
#[derive(Debug, Clone, Serialize)]
pub struct HypicRecordStats {
    /// Number of semantic chunks recorded.
    pub chunk_count: usize,
    /// Total tokens prefilled across all chunks.
    pub total_tokens: usize,
    /// Total active GDN heads (`gamma_h >= threshold`) summed across chunks (`full` operators).
    pub active_heads_full: usize,
    /// Total active GDN heads summed across chunks with `body` operators.
    pub active_heads_body: usize,
    /// Total GDN head slots (`chunks * 30 * 32`) evaluated.
    pub total_head_slots: usize,
    /// Total unified memory bytes retained in the [`oxil_kv::HypicStore`].
    pub store_bytes: u64,
}

/// Execution telemetry returned by [`Qwen4MoeModel::prefill_with_hypic`].
#[derive(Debug, Clone, Serialize)]
pub struct HypicPrefillReport {
    /// Total prompt tokens processed.
    pub total_tokens: usize,
    /// Tokens restored at zero compute from exact prefix snapshots.
    pub prefix_reused_tokens: usize,
    /// Tokens stitched algebraically via decay-sparse GDN compose + Pre-`RoPE` QSA shift.
    pub stitched_tokens: usize,
    /// Tokens executed live on GPU (edited chunks, coalesced seam, and trailing query).
    pub recomputed_tokens: usize,
    /// Contiguous post-edit seam tokens executed for live calibration.
    pub seam_tokens_executed: usize,
    /// Whether fail-closed [`oxil_kv::DriftGuard`] triggered an exact suffix fallback.
    pub fallback_triggered: bool,
    /// Observed relative L2 seam KV drift at the first QSA layer (Layer 3).
    pub drift_seam_kv_early: f32,
    /// Observed relative L2 seam KV drift at the deepest QSA layer (Layer 39).
    pub drift_seam_kv_deep: f32,
    /// Maximum relative L2 seam KV drift across all 10 QSA layers.
    pub drift_seam_kv_max: f32,
    /// Mean normalized `DeltaS` GDN recurrent-state drift across all 30 GDN layers.
    pub drift_gdn_mean: f32,
    /// Maximum normalized `DeltaS` GDN recurrent-state drift across all 30 GDN layers.
    pub drift_gdn_max: f32,
}

pub(super) const MAX_LIVE_STEP_TOKENS: usize = 2048;

pub(super) fn empty_report(total_tokens: usize) -> HypicPrefillReport {
    HypicPrefillReport {
        total_tokens,
        prefix_reused_tokens: 0,
        stitched_tokens: 0,
        recomputed_tokens: 0,
        seam_tokens_executed: 0,
        fallback_triggered: false,
        drift_seam_kv_early: 0.0,
        drift_seam_kv_deep: 0.0,
        drift_seam_kv_max: 0.0,
        drift_gdn_mean: 0.0,
        drift_gdn_max: 0.0,
    }
}

pub(super) fn record_drift(report: &mut HypicPrefillReport, obs: &DriftObservation) {
    report.drift_seam_kv_early = report.drift_seam_kv_early.max(obs.seam_kv_drift_early);
    report.drift_seam_kv_deep = report.drift_seam_kv_deep.max(obs.seam_kv_drift_deep);
    report.drift_seam_kv_max = report.drift_seam_kv_max.max(obs.seam_kv_drift_max);
    report.drift_gdn_mean = report.drift_gdn_mean.max(obs.gdn_state_drift_mean);
    report.drift_gdn_max = report.drift_gdn_max.max(obs.gdn_state_drift_max);
}

impl Qwen4MoeModel {
    pub(super) fn forward_hidden_capturing(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        opts: CaptureOptions,
    ) -> Result<(Tensor, Vec<QsaStepCapture>, Vec<PendingGdnCapture>), ModelError> {
        let mut hidden = self.embed_and_tile(backend, tokens)?;
        let mut pending: Option<(Tensor, Tensor)> = None;
        let mut qsa_layers = Vec::with_capacity(self.config.full_attention_layer_count());
        let mut gdn_layers = Vec::with_capacity(if opts.capture_gdn {
            self.config.linear_layer_count()
        } else {
            0
        });
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            let step =
                layer.forward_capturing(backend, &hidden, pending, tokens, slot, opts, None)?;
            hidden = step.hidden;
            pending = step.pending;
            if let Some(q) = step.qsa_cap {
                qsa_layers.push(q);
            }
            if let Some(g) = step.gdn_cap {
                gdn_layers.push(g);
            }
        }
        if let Some((branch, inj)) = pending {
            hidden = GatedResidual::inject(backend, &hidden, &branch, &inj)?;
        }
        Ok((hidden, qsa_layers, gdn_layers))
    }

    pub(super) fn embed_and_tile(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
    ) -> Result<Tensor, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidShape("tokens must not be empty".into()));
        }
        let ids: Vec<i32> = tokens
            .iter()
            .map(|t| {
                i32::try_from(t.0)
                    .map_err(|_| ModelError::InvalidShape("token id overflows i32".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let embedded = if tokens.len() <= 8 {
            self.embed_tokens.forward_small_batch(backend, &ids)?
        } else {
            let id_tensor =
                backend.tensor_from_i32(&ids, &TensorShape::new(vec![1, tokens.len()]))?;
            self.embed_tokens.forward(backend, &id_tensor)?
        };
        let hc = i32::try_from(self.config.hc_count)
            .map_err(|_| ModelError::InvalidShape("hc_count overflows i32".into()))?;
        Ok(backend.tile(&embedded, &[1, 1, hc])?)
    }

    pub(super) fn ple_layer_index(&self) -> Option<usize> {
        self.layers.iter().position(|layer| layer.ple.is_some())
    }

    pub(super) fn restore_exact_prefix(
        &self,
        backend: &MlxBackend,
        plan: &[PlannedChunk],
        store: &oxil_kv::HypicStore,
        cache: &mut Qwen4Cache,
    ) -> Result<usize, ModelError> {
        let mut prefix_end = 0usize;
        while prefix_end < plan.len()
            && plan[prefix_end].mode == oxil_kv::ChunkReuseMode::ExactPrefixBoundary
            && store.get_chunk(&plan[prefix_end].hash).is_some()
            && store.get_boundary(&plan[prefix_end].chain_hash).is_some()
        {
            prefix_end += 1;
        }
        if prefix_end == 0 {
            return Ok(0);
        }

        let entries: Vec<(&CachedChunkEntry, Option<usize>)> = plan[..prefix_end]
            .iter()
            .filter_map(|p| store.get_chunk(&p.hash).map(|e| (e, None)))
            .collect();
        self.stitch_qsa_entries(backend, cache, &entries)?;

        if let Some(snap) = store.get_boundary(&plan[prefix_end - 1].chain_hash) {
            let term_entry = store.get_chunk(&snap.terminal_chunk_hash);
            let ple_idx = self.ple_layer_index();
            let mut g_idx = 0usize;
            for (layer_idx, slot) in cache.layers.iter_mut().enumerate() {
                if let LayerCache::Gdn(gdn) = slot {
                    if let Some(ov_states) = snap.override_gdn_states.as_ref() {
                        gdn.recurrent_state = Some(ov_states[g_idx].clone());
                    } else if let Some(entry) = term_entry {
                        gdn.recurrent_state = Some(entry.gdn.layers[g_idx].restore_s_end());
                    }
                    if let Some(ov_conv) = snap.override_conv_states.as_ref() {
                        gdn.conv_state = Some(ov_conv[g_idx].clone());
                    } else if let Some(entry) = term_entry {
                        gdn.conv_state = Some(entry.gdn.layers[g_idx].conv_state_end.clone());
                    }
                    if ple_idx == Some(layer_idx) {
                        if snap.override_ple_history.is_some() {
                            gdn.ple_conv_state.clone_from(&snap.override_ple_conv);
                            if let Some(h) = snap.override_ple_history.as_ref() {
                                gdn.ple_token_history.clone_from(h);
                            }
                        } else if let Some(entry) = term_entry {
                            gdn.ple_conv_state.clone_from(&entry.gdn.ple_conv_state_end);
                            gdn.ple_token_history
                                .clone_from(&entry.gdn.ple_token_history_end);
                        }
                    }
                    g_idx += 1;
                }
            }
        }
        Ok(prefix_end)
    }

    pub(super) fn run_coalesced_seam(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        seam_tokens: usize,
        cached_next: &CachedChunkEntry,
        cache: &mut Qwen4Cache,
    ) -> Result<(Tensor, DriftObservation), ModelError> {
        let split_at = tokens.len().saturating_sub(MAX_LIVE_STEP_TOKENS);
        if split_at > 0 {
            let _ = self.run_live_chunked(backend, &tokens[..split_at], cache)?;
        }
        let tail = &tokens[split_at..];
        let (hidden, live_qsa, _) = self.forward_hidden_capturing(
            backend,
            tail,
            cache,
            CaptureOptions {
                seam_tokens: 0,
                capture_gdn: false,
            },
        )?;
        let obs = probe_seam_drift(
            backend,
            &live_qsa,
            tail.len(),
            seam_tokens,
            cached_next,
            cache,
        )?;
        Ok((hidden, obs))
    }

    pub(super) fn stitch_chunk_range(
        &self,
        backend: &MlxBackend,
        cache: &mut Qwen4Cache,
        entries: &[(&CachedChunkEntry, Option<usize>)],
    ) -> Result<(), ModelError> {
        self.stitch_qsa_entries(backend, cache, entries)?;
        let ple_idx = self.ple_layer_index();
        for &(entry, body_seam) in entries {
            let use_body = body_seam.is_some();
            let mut g_idx = 0usize;
            for (layer_idx, slot) in cache.layers.iter_mut().enumerate() {
                if let LayerCache::Gdn(gdn) = slot {
                    let trans = &entry.gdn.layers[g_idx];
                    let s_in = match gdn.recurrent_state.as_ref() {
                        Some(st) => st.clone(),
                        None => backend.zeros_f32(&[
                            1,
                            i32::try_from(self.config.linear_num_value_heads).unwrap_or(32),
                            i32::try_from(self.config.linear_value_head_dim).unwrap_or(128),
                            i32::try_from(self.config.linear_key_head_dim).unwrap_or(128),
                        ])?,
                    };
                    gdn.recurrent_state = Some(trans.compose(backend, &s_in, use_body)?);
                    gdn.conv_state = Some(trans.conv_state_end.clone());
                    if ple_idx == Some(layer_idx) {
                        gdn.ple_conv_state.clone_from(&entry.gdn.ple_conv_state_end);
                        gdn.ple_token_history
                            .clone_from(&entry.gdn.ple_token_history_end);
                    }
                    g_idx += 1;
                }
            }
        }
        Ok(())
    }

    pub(super) fn stitch_qsa_entries(
        &self,
        backend: &MlxBackend,
        cache: &mut Qwen4Cache,
        entries: &[(&CachedChunkEntry, Option<usize>)],
    ) -> Result<(), ModelError> {
        let mut q_idx = 0usize;
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter_mut()) {
            if let (AttentionBranch::Full(fa), LayerCache::Attention(attn)) =
                (&layer.attn_branch, slot)
            {
                if attn.kv_mode == KvQuantMode::TurboQuant4 {
                    let rope_theta = self.config.rope_parameters.rope_theta;
                    for &(entry, body_seam) in entries {
                        let layer_chunk = &entry.qsa.layers[q_idx];
                        let sliced = match body_seam {
                            Some(seam) => {
                                layer_chunk.slice_tokens(backend, seam, entry.token_len)?
                            }
                            None => layer_chunk.clone(),
                        };
                        let (k_tq, v_tq, raw_idx) =
                            sliced.stitch_to_tq4(backend, attn.offset, rope_theta)?;
                        attn.append_kv_tq4(backend, &k_tq, &v_tq)?;
                        fa.indexer().pool_raw_keys_only(backend, &raw_idx, attn)?;
                    }
                    crate::qwen4::qsa_indexer::QsaIndexer::flush_quest_pages(backend, attn)?;
                    // Pipeline-eval each stitched layer at large context (>= 8 chunks) to bound
                    // transient mmap/RoPE buffers and overlap CPU graph building with GPU work.
                    if entries.len() >= 8 {
                        let mut ev = backend.eval_batch();
                        if let Some(k) = attn.k_tq4.as_ref() {
                            ev.push(&k.codes);
                            ev.push(&k.scales);
                        }
                        if let Some(v) = attn.v_tq4.as_ref() {
                            ev.push(&v.codes);
                            ev.push(&v.scales);
                        }
                        if let Some(p) = attn.pooled_index_keys.as_ref() {
                            ev.push(p);
                        }
                        if let Some(b) = attn.quest_bounds.as_ref() {
                            ev.push(b);
                        }
                        ev.eval()?;
                        backend.clear_cache();
                    }
                    q_idx += 1;
                    continue;
                }

                let mut k_parts = Vec::with_capacity(entries.len());
                let mut v_parts = Vec::with_capacity(entries.len());
                let mut idx_parts = Vec::with_capacity(entries.len());

                for &(entry, body_seam) in entries {
                    let layer_chunk = &entry.qsa.layers[q_idx];
                    let sliced = match body_seam {
                        Some(seam) => layer_chunk.slice_tokens(backend, seam, entry.token_len)?,
                        None => layer_chunk.clone(),
                    };
                    let (k_bf16, v_bf16, idx_bf16) = sliced.materialize_bf16(backend)?;
                    k_parts.push(k_bf16);
                    v_parts.push(v_bf16);
                    idx_parts.push(idx_bf16);
                }

                let k_cat = concat_axis(backend, &k_parts, 2)?;
                let v_cat = concat_axis(backend, &v_parts, 2)?;
                let idx_cat = concat_axis(backend, &idx_parts, 1)?;
                let k_rot = fa.apply_key_rope(backend, &k_cat, attn.offset)?;

                let _ = attn.append_kv(backend, &k_rot, &v_cat)?;
                fa.pool_raw_index_keys(backend, &idx_cat, attn)?;
                q_idx += 1;
            }
        }
        Ok(())
    }

    pub(super) fn run_live_chunked(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
    ) -> Result<Tensor, ModelError> {
        let mut offset = 0usize;
        let mut last = None;
        while offset < tokens.len() {
            let end = (offset + MAX_LIVE_STEP_TOKENS).min(tokens.len());
            let (h, _) = self.forward_hidden(backend, &tokens[offset..end], cache, 0)?;
            if end < tokens.len() {
                backend.eval(&h)?;
            }
            last = Some(h);
            offset = end;
        }
        last.ok_or_else(|| ModelError::InvalidShape("empty live chunk".into()))
    }

    pub(super) fn run_exact_suffix(
        &self,
        backend: &MlxBackend,
        remainder_first: &[TokenId],
        remaining_chunks: &[&[TokenId]],
        cache: &mut Qwen4Cache,
        recomputed_tokens: &mut usize,
    ) -> Result<Tensor, ModelError> {
        let mut last = None;
        if !remainder_first.is_empty() {
            last = Some(self.run_live_chunked(backend, remainder_first, cache)?);
            *recomputed_tokens += remainder_first.len();
        }
        for &chunk in remaining_chunks {
            last = Some(self.run_live_chunked(backend, chunk, cache)?);
            *recomputed_tokens += chunk.len();
        }
        last.ok_or_else(|| ModelError::InvalidShape("empty exact suffix fallback".into()))
    }
}
