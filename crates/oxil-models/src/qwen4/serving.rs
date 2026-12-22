//! Serving-oriented `HYPIC-Qwen4` adaptive prefill (cold record, multi-turn prefix extension,
//! mid-context stitching) seeding `Lightning MTP` or `DFlash2` speculative decoding.

use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};
use oxil_kv::{
    CachedChunkEntry, ChunkMatcher, ChunkReuseMode, GdnFileTransition, HypicStore, PreRopeChunk,
    PrefixBoundarySnapshot,
};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::cache_tq4::KvQuantMode;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::{DFlashKvRing, DFlashKvSnap};
use crate::qwen4::hot_mtp::{HotMtpSnap, HotMtpState};
use crate::qwen4::hot_snap::HotSessionSnapshot;
use crate::qwen4::hypic_gdn_stream::RecordProfiler;
use crate::qwen4::hypic_ops::{HypicPrefillReport, empty_report, pure_ram_hypic_cap_bytes};
use crate::qwen4::hypic_probe::extract_ple_state;
use crate::qwen4::hypic_stream::StreamRecordOpts;
use crate::qwen4::mtp::{MtpDraftModel, to_i32};

/// Minimum chunk length worth computing GDN affine transition matrices for mid-context stitching.
/// Smaller chat turns still save exact `s_end` + `PreRopeChunk` for zero-compute prefix reuse.
const MIN_AFFINE_CHUNK_TOKENS: usize = 512;

/// Intermediate chunk-boundary snapshot captured during cold serving prefill so exact prompt
/// repeats or trailing-question edits hit `HotRewind` instead of falling back to full chunk recompute.
pub struct ServingMidCheckpoint {
    /// Total prefix token length covered by this checkpoint.
    pub token_len: usize,
    /// Shallow `O(1)` live cache snapshot at `token_len`.
    pub snap: HotSessionSnapshot,
    /// Optional `MTP` cache snapshot at `token_len`.
    pub mtp_snap: Option<HotMtpSnap>,
    /// Optional `DFlash2` ring snapshot at `token_len`.
    pub dflash_snap: Option<DFlashKvSnap>,
}

/// Output of [`Qwen4MoeModel::prefill_for_serving`] ready for standard or `Lightning MTP` decode.
pub struct ServingPrefillOutput {
    /// Final-token `[1, 1, vocab_size]` logits.
    pub logits: Tensor,
    /// Final-token `[1, 1, HC*H]` 4-stream hidden state for seeding `MtpDraftModel`.
    pub last_hidden: Tensor,
    /// Live sequence KV + GDN + PLE cache positioned at the end of the prompt.
    pub cache: Qwen4Cache,
    /// Persistent 1-layer `MTP` cache warmed during prefill (when `MtpDraftModel` is loaded).
    pub mtp_state: Option<HotMtpState>,
    /// Constant-size (`<= 10.5 MB`) sliding-window `DFlash2` KV ring warmed on trailing tokens.
    pub dflash_ring: Option<DFlashKvRing>,
    /// Intermediate chunk-boundary checkpoints captured before the trailing prompt chunks.
    pub mid_checkpoints: Vec<ServingMidCheckpoint>,
    /// `HYPIC` reuse/stitch/recompute telemetry for usage reporting.
    pub report: HypicPrefillReport,
    /// Number of chunks hydrated from the tiered `NVMe` SSD store (when enabled).
    pub ssd_hydrated_chunks: usize,
    /// Number of newly recorded chunks persisted to `HypicStore` / `NVMe` SSD during this prefill.
    pub ssd_recorded_chunks: usize,
    /// Wall time spent hydrating chunks from `NVMe` SSD in milliseconds.
    pub ssd_hydrate_ms: f64,
}

impl Qwen4MoeModel {
    /// Adaptive serving prefill wired to tiered `HypicStore`:
    /// - Cold prompts: streams and records all chunks (incl. async `NVMe` write when enabled).
    /// - Multi-turn prefix extensions: restores cached prefix in `O(1)` and incrementally records
    ///   newly appended chunks so subsequent turns hit prefix cache immediately.
    /// - Mid-context edits: hydrates SSD chunks and runs `HYPIC-Qwen4` algebraic suffix stitching.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn prefill_for_serving(
        &self,
        backend: &MlxBackend,
        model_id: &str,
        chunks: &[&[TokenId]],
        store: &mut HypicStore,
        kv_mode: KvQuantMode,
        mtp: Option<&MtpDraftModel>,
        dflash: Option<&DFlash2DraftModel>,
    ) -> Result<ServingPrefillOutput, ModelError> {
        self.prefill_for_serving_checked(
            backend,
            model_id,
            chunks,
            store,
            kv_mode,
            mtp,
            dflash,
            |_| Ok(()),
        )
    }

    /// Adaptive serving prefill with an optional per-chunk memory-pressure callback invoked after
    /// each recorded chunk (allowing the engine to evict RAM or cleanly abort prefill before
    /// crossing Metal's working-set ceiling on compact 24 GB Macs).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn prefill_for_serving_checked<F>(
        &self,
        backend: &MlxBackend,
        model_id: &str,
        chunks: &[&[TokenId]],
        store: &mut HypicStore,
        kv_mode: KvQuantMode,
        mtp: Option<&MtpDraftModel>,
        dflash: Option<&DFlash2DraftModel>,
        mut on_chunk_done: F,
    ) -> Result<ServingPrefillOutput, ModelError>
    where
        F: FnMut(&mut HypicStore) -> Result<(), ModelError>,
    {
        if chunks.is_empty() {
            return Err(ModelError::InvalidShape("chunks must not be empty".into()));
        }
        let ws_bytes = backend.recommended_working_set_bytes().as_bytes();
        let tight_ws = ws_bytes > 0 && ws_bytes < 20 * 1024 * 1024 * 1024;
        let hypic_ram_budget = if tight_ws {
            64 * 1024 * 1024
        } else {
            256 * 1024 * 1024
        };
        let mut plan = store.plan(model_id, chunks);
        if let Some(last) = plan.last_mut()
            && last.mode != ChunkReuseMode::FullPrefill
        {
            last.mode = ChunkReuseMode::FullPrefill;
        }
        let prefix_count = plan
            .iter()
            .take_while(|p| p.mode == ChunkReuseMode::ExactPrefixBoundary)
            .count();
        let has_suffix_stitch = plan[prefix_count..]
            .iter()
            .any(|p| p.mode != ChunkReuseMode::FullPrefill);

        if has_suffix_stitch {
            let t_hyd = Instant::now();
            let hydrated = store.hydrate_for_plan(backend, &plan)?;
            let hydrate_ms = t_hyd.elapsed().as_secs_f64() * 1_000.0;
            let mut dflash_ring = dflash.map(DFlash2DraftModel::new_ring);
            let (final_hidden, cache, report) = self.prefill_with_hypic_hidden(
                backend,
                model_id,
                chunks,
                store,
                kv_mode,
                dflash.zip(dflash_ring.as_mut()),
            )?;
            cache.materialize(backend)?;
            if let Some(ring) = dflash_ring.as_ref() {
                ring.materialize(backend)?;
            }
            if store.has_ssd_tier() {
                let _ = store.evict_ram_to_budget(hypic_ram_budget);
            }
            backend.clear_cache();
            on_chunk_done(store)?;
            let mtp_state = mtp.map(|_| HotMtpState::new(kv_mode));
            return self.finish_serving_prefill(
                backend,
                &final_hidden,
                cache,
                mtp_state,
                dflash_ring,
                Vec::new(),
                report,
                hydrated,
                0,
                hydrate_ms,
            );
        }

        // Pure cold prompt or growing prefix extension: stream-hydrate `[0..prefix_end]` in
        // 4-chunk windows (~350 MB peak vs 8-18 GB at 500K!) and record new tail.
        let planned_tokens: usize = chunks.iter().map(|c| c.len()).sum();
        let mut cache = self.new_cache_reserved(backend, kv_mode, planned_tokens)?;
        // When DFlash2 is active on >=64K prompts, skip eager MTP KV reserve & prefill (saves
        // +335 MB..1.12 GB RAM and ~35s wasted prefill at 500K while DFlash2 serves decode).
        let effective_mtp = if dflash.is_some() && planned_tokens >= 65_536 {
            None
        } else {
            mtp
        };
        let mut mtp_state = effective_mtp.map(|_| HotMtpState::new(kv_mode));
        if let Some(ms) = mtp_state.as_mut() {
            ms.reserve(backend, self, planned_tokens)?;
        }
        let mut dflash_ring = dflash.map(DFlash2DraftModel::new_ring);
        let dflash_tap_start = dflash_ring.as_ref().map_or(usize::MAX, |r| {
            planned_tokens.saturating_sub(r.max_ctx_tokens())
        });
        let mut report = empty_report(planned_tokens);
        let t_hyd = Instant::now();
        let (prefix_end, hydrated) = if prefix_count > 0 {
            self.restore_exact_prefix_streamed(
                backend,
                &plan[..prefix_count],
                store,
                &mut cache,
                hypic_ram_budget,
            )?
        } else {
            (0, 0)
        };
        let hydrate_ms = t_hyd.elapsed().as_secs_f64() * 1_000.0;
        let reused_tokens: usize = chunks[..prefix_end].iter().map(|c| c.len()).sum();
        if let Some(ring) = dflash_ring.as_mut() {
            ring.advance_skipped_prefix(reused_tokens);
        }
        report.prefix_reused_tokens = reused_tokens;

        let hashes = ChunkMatcher::compute_hashes(model_id, chunks);
        let cfg = store.planner_config();
        let mut prof = RecordProfiler::from_env();
        let mut running_tokens = reused_tokens;
        let mut recorded_chunks = 0usize;
        let mut last_hidden: Option<Tensor> = None;
        let mut mid_checkpoints: Vec<ServingMidCheckpoint> = Vec::new();

        for idx in prefix_end..chunks.len() {
            let chunk_tokens = chunks[idx];
            let (content_hash, chain_hash) = hashes[idx];
            let is_last = idx + 1 == chunks.len();
            // Decide BEFORE running `record_chunk_streamed` whether this chunk will be persisted
            // so tight 24 GB Macs running `--no-ssd-cache` beyond 4K skip QSA/GDN capture entirely.
            let allow_ram_only = store.has_ssd_tier()
                || !tight_ws
                || running_tokens.saturating_add(chunk_tokens.len()) <= 4_096;
            // In pure-RAM `--no-ssd-cache` mode, skip spending ~33 MiB of GDN state per tiny
            // unique mid-turn chunk (< 128 tok); `HotSessionPool` already preserves exact turn
            // state in O(1), while `idx == 0` system prompts and >= 128-tok chunks still cache.
            let worth_hypic_ram = store.has_ssd_tier() || idx == 0 || chunk_tokens.len() >= 128;
            let should_cache = allow_ram_only
                && worth_hypic_ram
                && (!is_last || chunk_tokens.len() >= MIN_AFFINE_CHUNK_TOKENS);
            let is_prefix_only = !should_cache
                || idx == 0
                || chunk_tokens.len() < MIN_AFFINE_CHUNK_TOKENS
                || (is_last && chunk_tokens.len() <= cfg.seam_tokens * 2);

            let (hidden, qsa_layers, gdn_layers) = self.record_chunk_streamed(
                backend,
                chunk_tokens,
                &mut cache,
                StreamRecordOpts {
                    seam_tokens: cfg.seam_tokens,
                    is_prefix_only,
                    capture_qsa: should_cache,
                    decay_threshold: cfg.decay_threshold,
                    kv_mode,
                    chunk_start_global: running_tokens,
                },
                mtp.zip(mtp_state.as_mut()),
                dflash
                    .zip(dflash_ring.as_mut())
                    .map(|(df, ring)| (df, ring, dflash_tap_start)),
                &mut prof,
            )?;
            running_tokens += chunk_tokens.len();
            report.recomputed_tokens += chunk_tokens.len();

            if should_cache {
                let (ple_conv_state_end, ple_token_history_end) =
                    extract_ple_state(&cache, self.ple_layer_index());
                let n = chunk_tokens.len();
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
                let boundary = PrefixBoundarySnapshot::referencing_chunk(
                    chain_hash,
                    running_tokens,
                    content_hash,
                );
                store.insert_chunk_checked(entry, Some(boundary))?;
                recorded_chunks += 1;
                if store.has_ssd_tier() {
                    let _ = store.evict_ram_to_budget(hypic_ram_budget);
                } else {
                    let _ = store.evict_pure_ram_to_budget(pure_ram_hypic_cap_bytes(ws_bytes));
                }
            }
            if is_last {
                last_hidden = Some(hidden);
            } else if !tight_ws
                && running_tokens > 0
                && (idx + 2 == chunks.len() || (idx + 3 == chunks.len() && running_tokens >= 4_096))
            {
                cache.materialize(backend)?;
                if let Some(ms) = mtp_state.as_ref() {
                    ms.materialize(backend)?;
                }
                if let Some(ring) = dflash_ring.as_ref() {
                    ring.materialize(backend)?;
                }
                mid_checkpoints.push(ServingMidCheckpoint {
                    token_len: running_tokens,
                    snap: cache.snapshot_hot(),
                    mtp_snap: mtp_state.as_ref().map(HotMtpState::snapshot),
                    dflash_snap: dflash_ring.as_ref().map(DFlashKvRing::snapshot),
                });
            }
            if tight_ws {
                backend.clear_cache();
            }
            if !is_last {
                on_chunk_done(store)?;
            }
        }
        cache.materialize(backend)?;
        if let Some(ms) = mtp_state.as_ref() {
            ms.materialize(backend)?;
        }
        if let Some(ring) = dflash_ring.as_ref() {
            ring.materialize(backend)?;
        }
        if store.has_ssd_tier() {
            let _ = store.evict_ram_to_budget(hypic_ram_budget);
        } else {
            let _ = store.evict_pure_ram_to_budget(pure_ram_hypic_cap_bytes(ws_bytes));
        }
        backend.clear_cache();
        prof.dump(running_tokens);

        let final_hidden =
            last_hidden.ok_or_else(|| ModelError::InvalidShape("missing final hidden".into()))?;
        self.finish_serving_prefill(
            backend,
            &final_hidden,
            cache,
            mtp_state,
            dflash_ring,
            mid_checkpoints,
            report,
            hydrated,
            recorded_chunks,
            hydrate_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_serving_prefill(
        &self,
        backend: &MlxBackend,
        final_hidden: &Tensor,
        cache: Qwen4Cache,
        mut mtp_state: Option<HotMtpState>,
        dflash_ring: Option<DFlashKvRing>,
        mid_checkpoints: Vec<ServingMidCheckpoint>,
        report: HypicPrefillReport,
        ssd_hydrated_chunks: usize,
        ssd_recorded_chunks: usize,
        ssd_hydrate_ms: f64,
    ) -> Result<ServingPrefillOutput, ModelError> {
        let shape = final_hidden.shape();
        let seq_len = to_i32(shape.get(1).copied().unwrap_or(1))?;
        let width = to_i32(shape.get(2).copied().unwrap_or(1))?;
        let last_hidden = if seq_len > 1 {
            backend.slice(final_hidden, &[0, seq_len - 1, 0], &[1, seq_len, width])?
        } else {
            final_hidden.clone()
        };
        let logits = self.logits_for_last_token(backend, &last_hidden)?;
        if let Some(ms) = mtp_state.as_mut()
            && !ms.has_tail_or_pending()
        {
            backend.eval(&last_hidden)?;
            ms.tail_hidden = Some(last_hidden.clone());
        }
        Ok(ServingPrefillOutput {
            logits,
            last_hidden,
            cache,
            mtp_state,
            dflash_ring,
            mid_checkpoints,
            report,
            ssd_hydrated_chunks,
            ssd_recorded_chunks,
            ssd_hydrate_ms,
        })
    }
}
