//! Incremental hot-session delta prefill with coalesced trailing chunks and on-the-fly
//! `HYPIC-Qwen4` + `NVMe` SSD chunk persistence.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};
use oxil_kv::{
    CachedChunkEntry, ChunkMatcher, GdnFileTransition, HypicStore, PreRopeChunk,
    PrefixBoundarySnapshot,
};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::cache_tq4::KvQuantMode;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::hot_mtp::HotMtpState;
use crate::qwen4::hot_snap::materialize_hot_states;
use crate::qwen4::hypic_gdn_stream::RecordProfiler;
use crate::qwen4::hypic_ops::pure_ram_hypic_cap_bytes;
use crate::qwen4::hypic_probe::extract_ple_state;
use crate::qwen4::hypic_stream::StreamRecordOpts;
use crate::qwen4::mtp::MtpDraftModel;

/// Minimum delta chunk length persisted on-the-fly into `HypicStore` SSD during hot turns.
const MIN_HOT_RECORD_CHUNK_TOKENS: usize = 1_024;
/// Minimum delta chunk length worth computing GDN affine transition matrices when prefix-chained.
const MIN_HOT_AFFINE_CHUNK_TOKENS: usize = 2_048;
const HOT_SSD_RAM_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

impl Qwen4MoeModel {
    /// Runs ONLY `delta_tokens` directly on an already-warm [`Qwen4Cache`].
    pub fn prefill_hot_delta(
        &self,
        backend: &MlxBackend,
        delta_tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        reserve_total_tokens: usize,
    ) -> Result<(Tensor, Tensor), ModelError> {
        if delta_tokens.is_empty() {
            return Err(ModelError::InvalidShape(
                "hot delta_tokens must not be empty".into(),
            ));
        }
        cache.reserve_tokens_typed(
            backend,
            &self.config,
            reserve_total_tokens,
            self.act_is_f16(backend),
        )?;
        let h = self.forward_delta_slice(backend, delta_tokens, 0, cache, None, None)?;
        self.finalize_hot_hidden(backend, &h, cache, None, None)
    }

    /// Runs `chunks` beyond `matched_tokens` directly on a warm [`Qwen4Cache`], recording any
    /// newly appended `>= 1,024`-token chunks into `store` (`HYPIC-Qwen4` + async `NVMe` SSD)
    /// on the fly with zero extra forward pass, and materializing all cache tensors per step.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn prefill_hot_delta_recording(
        &self,
        backend: &MlxBackend,
        model_id: &str,
        chunks: &[&[TokenId]],
        matched_tokens: usize,
        cache: &mut Qwen4Cache,
        mut mtp_ctx: Option<(&MtpDraftModel, &mut HotMtpState)>,
        mut dflash_ctx: Option<(&DFlash2DraftModel, &mut DFlashKvRing)>,
        store: &mut HypicStore,
        kv_mode: KvQuantMode,
        reserve_total_tokens: usize,
    ) -> Result<(Tensor, Tensor, usize), ModelError> {
        let total_tokens: usize = chunks.iter().map(|c| c.len()).sum();
        if matched_tokens >= total_tokens {
            return Err(ModelError::InvalidShape(
                "hot delta_tokens must not be empty".into(),
            ));
        }
        cache.reserve_tokens_typed(
            backend,
            &self.config,
            reserve_total_tokens,
            self.act_is_f16(backend),
        )?;
        if let Some((_, ms)) = mtp_ctx.as_mut() {
            ms.reserve(backend, self, reserve_total_tokens)?;
        }
        let dflash_tap_start = dflash_ctx.as_ref().map_or(usize::MAX, |(_, r)| {
            total_tokens.saturating_sub(r.max_ctx_tokens())
        });

        let hashes = ChunkMatcher::compute_hashes(model_id, chunks);
        let cfg = store.planner_config();
        let mut prof = RecordProfiler::from_env();
        store.begin_request(total_tokens);
        let writes_before = store.ssd_chunk_writes();
        let mut cursor = 0usize;
        let mut last_hidden: Option<Tensor> = None;
        let mut pending_toks: Vec<TokenId> = Vec::new();
        let mut pending_start = 0usize;

        for (idx, chunk) in chunks.iter().enumerate() {
            let chunk_start = cursor;
            let chunk_end = cursor + chunk.len();
            cursor = chunk_end;
            if chunk_end <= matched_tokens {
                continue;
            }
            let is_last = idx + 1 == chunks.len();
            let (content_hash, chain_hash) = hashes[idx];

            let ws_bytes = backend.recommended_working_set_bytes().as_bytes();
            let tight_ws = ws_bytes > 0 && ws_bytes < 20 * 1024 * 1024 * 1024;
            let allow_ram_only = store.records_to_ssd() || !tight_ws || chunk_end <= 4_096;
            // Complete large chunk starting inside the delta: flush pending slice first, then record.
            if allow_ram_only
                && chunk_start >= matched_tokens
                && !is_last
                && chunk.len() >= MIN_HOT_RECORD_CHUNK_TOKENS
                && !store.has_chunk(content_hash)
            {
                if !pending_toks.is_empty() {
                    let _ = self.flush_pending_delta(
                        backend,
                        &mut pending_toks,
                        pending_start,
                        cache,
                        &mut mtp_ctx,
                        &mut dflash_ctx,
                        dflash_tap_start,
                    )?;
                }
                let can_chain = idx == 0 || store.has_chain(hashes[idx - 1].1);
                let is_prefix_only =
                    idx == 0 || (can_chain && chunk.len() < MIN_HOT_AFFINE_CHUNK_TOKENS);
                let (hidden, qsa_layers, gdn_layers) = self.record_chunk_streamed(
                    backend,
                    chunk,
                    cache,
                    StreamRecordOpts {
                        seam_tokens: cfg.seam_tokens,
                        is_prefix_only,
                        capture_qsa: true,
                        decay_threshold: cfg.decay_threshold,
                        kv_mode,
                        chunk_start_global: chunk_start,
                    },
                    mtp_ctx.as_mut().map(|(m, s)| (*m, &mut **s)),
                    dflash_ctx
                        .as_mut()
                        .map(|(d, r)| (*d, &mut **r, dflash_tap_start)),
                    &mut prof,
                )?;
                let (ple_conv_state_end, ple_token_history_end) =
                    extract_ple_state(cache, self.ple_layer_index());
                let n = chunk.len();
                let entry = CachedChunkEntry {
                    hash: content_hash,
                    token_len: n,
                    qsa: PreRopeChunk {
                        token_len: n,
                        layers: qsa_layers,
                    },
                    gdn: GdnFileTransition {
                        token_len: n,
                        layers: gdn_layers,
                        ple_conv_state_end,
                        ple_token_history_end,
                    },
                };
                let boundary = can_chain.then(|| {
                    PrefixBoundarySnapshot::referencing_chunk(chain_hash, chunk_end, content_hash)
                });
                store.insert_chunk_checked(entry, boundary)?;
                if store.has_ssd_tier() {
                    let budget = if tight_ws {
                        64 * 1024 * 1024
                    } else {
                        store.ram_budget(
                            HOT_SSD_RAM_BUDGET_BYTES,
                            pure_ram_hypic_cap_bytes(ws_bytes),
                        )
                    };
                    let _ = store.evict_ram_to_budget(budget);
                } else {
                    let _ = store.evict_pure_ram_to_budget(pure_ram_hypic_cap_bytes(ws_bytes));
                }
                materialize_hot_states(
                    backend,
                    cache,
                    mtp_ctx.as_ref().map(|(_, s)| &**s),
                    dflash_ctx.as_ref().map(|(_, r)| &**r),
                )?;
                backend.clear_cache();
                last_hidden = Some(hidden);
            } else {
                // Keep the trailing `1..=8`-token generation prompt chunk (e.g. `<|im_start|>assistant\n<think>`)
                // on its own `L <= 8` pass (matching cold `serving.rs`), so char-0 logits always run
                // exact FP32 TQ4 attention + FP32 QSA indexer + `moe_decode_fused` on both cold and warm paths.
                let slice_start = matched_tokens.saturating_sub(chunk_start);
                if is_last
                    && slice_start == 0
                    && (1..=8).contains(&chunk.len())
                    && !pending_toks.is_empty()
                {
                    last_hidden = Some(self.flush_pending_delta(
                        backend,
                        &mut pending_toks,
                        pending_start,
                        cache,
                        &mut mtp_ctx,
                        &mut dflash_ctx,
                        dflash_tap_start,
                    )?);
                }
                // Coalesce consecutive unrecorded delta chunks into a contiguous forward pass.
                if pending_toks.is_empty() {
                    pending_start = chunk_start + slice_start;
                }
                pending_toks.extend_from_slice(&chunk[slice_start..]);
            }
        }
        if !pending_toks.is_empty() {
            last_hidden = Some(self.flush_pending_delta(
                backend,
                &mut pending_toks,
                pending_start,
                cache,
                &mut mtp_ctx,
                &mut dflash_ctx,
                dflash_tap_start,
            )?);
        }

        let final_hidden = last_hidden
            .ok_or_else(|| ModelError::InvalidShape("missing hot delta hidden".into()))?;
        let mtp_ref = mtp_ctx.as_ref().map(|(_, s)| &**s);
        let dflash_ref = dflash_ctx.as_ref().map(|(_, r)| &**r);
        let (logits, last_h) =
            self.finalize_hot_hidden(backend, &final_hidden, cache, mtp_ref, dflash_ref)?;
        let written = usize::try_from(store.ssd_chunk_writes() - writes_before).unwrap_or(0);
        Ok((logits, last_h, written))
    }

    #[allow(clippy::too_many_arguments)]
    fn flush_pending_delta(
        &self,
        backend: &MlxBackend,
        pending: &mut Vec<TokenId>,
        pending_start: usize,
        cache: &mut Qwen4Cache,
        mtp_ctx: &mut Option<(&MtpDraftModel, &mut HotMtpState)>,
        dflash_ctx: &mut Option<(&DFlash2DraftModel, &mut DFlashKvRing)>,
        dflash_tap_start: usize,
    ) -> Result<Tensor, ModelError> {
        let h = self.forward_delta_slice(
            backend,
            pending,
            pending_start,
            cache,
            mtp_ctx.as_mut().map(|(m, s)| (*m, &mut **s)),
            dflash_ctx
                .as_mut()
                .map(|(d, r)| (*d, &mut **r, dflash_tap_start)),
        )?;
        pending.clear();
        Ok(h)
    }

    fn forward_delta_slice(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        slice_start_global: usize,
        cache: &mut Qwen4Cache,
        mut mtp_ctx: Option<(&MtpDraftModel, &mut HotMtpState)>,
        mut dflash_ctx: Option<(&DFlash2DraftModel, &mut DFlashKvRing, usize)>,
    ) -> Result<Tensor, ModelError> {
        let step_cap = self.live_prefill_step_tokens(backend);
        let mut offset = 0usize;
        let mut last_chunk_hidden: Option<Tensor> = None;
        while offset < tokens.len() {
            let end = (offset + step_cap).min(tokens.len());
            let sub_toks = &tokens[offset..end];
            let sub_end_global = slice_start_global + end;
            let (h, maybe_taps) = if let Some((df, _, tap_start)) = dflash_ctx.as_ref()
                && sub_end_global > *tap_start
            {
                let (h, _, taps) = self.forward_hidden_tapped(
                    backend,
                    sub_toks,
                    cache,
                    0,
                    &df.config().target_layer_ids,
                    df.tap_mode(),
                )?;
                (h, taps)
            } else {
                let (h, _) = self.forward_hidden(backend, sub_toks, cache, 0)?;
                (h, None)
            };
            if let Some((mtp, ms)) = mtp_ctx.as_mut() {
                ms.ingest_prefill_substep(mtp, self, backend, &h, sub_toks)?;
            }
            if let Some((df, ring, _)) = dflash_ctx.as_mut() {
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
                if step_cap <= 1_024 || end % 4096 < step_cap {
                    backend.clear_cache();
                }
            }
            last_chunk_hidden = Some(h);
            offset = end;
        }
        last_chunk_hidden
            .ok_or_else(|| ModelError::InvalidShape("missing hot delta slice hidden".into()))
    }

    fn finalize_hot_hidden(
        &self,
        backend: &MlxBackend,
        final_hidden: &Tensor,
        cache: &Qwen4Cache,
        mtp_state: Option<&HotMtpState>,
        dflash_ring: Option<&DFlashKvRing>,
    ) -> Result<(Tensor, Tensor), ModelError> {
        let shape = final_hidden.shape();
        let seq_len = i32::try_from(shape.get(1).copied().unwrap_or(1))
            .map_err(|_| ModelError::InvalidShape("seq_len overflows i32".into()))?;
        let width = i32::try_from(shape.get(2).copied().unwrap_or(1))
            .map_err(|_| ModelError::InvalidShape("width overflows i32".into()))?;
        let last_hidden = if seq_len > 1 {
            backend.slice(final_hidden, &[0, seq_len - 1, 0], &[1, seq_len, width])?
        } else {
            final_hidden.clone()
        };
        let logits = self.logits_for_last_token(backend, &last_hidden)?;
        materialize_hot_states(backend, cache, mtp_state, dflash_ring)?;
        Ok((logits, last_hidden))
    }
}
