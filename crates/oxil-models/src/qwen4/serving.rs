//! Serving-oriented `HYPIC-Qwen4` adaptive prefill (cold record, multi-turn prefix extension,
//! mid-context stitching) seeding `Lightning MTP` or `DFlash2` speculative decoding.

use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};
use oxil_kv::{
    CachedChunkEntry, ChunkMatcher, ChunkReuseMode, GdnFileTransition, HypicStore, PlannedChunk,
    PreRopeChunk, PrefixBoundarySnapshot,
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
    /// Number of chunk writes queued to the `NVMe` SSD tier during this prefill.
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
        store.begin_request(chunks.iter().map(|c| c.len()).sum());
        let writes_before = store.ssd_chunk_writes();
        // Under `eviction`, keep the larger pure-RAM cap so entries are not spilled early.
        let hypic_ram_budget = hypic_ram_budget_for_ws(store, tight_ws, ws_bytes);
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
            return self.prefill_suffix_stitch_for_serving(
                backend,
                model_id,
                chunks,
                store,
                kv_mode,
                mtp,
                dflash,
                &plan,
                prefix_count,
                tight_ws,
                hypic_ram_budget,
                &mut on_chunk_done,
            );
        }

        // Pure cold prompt or growing prefix extension: stream-hydrate `[0..prefix_end]` in
        // 4-chunk windows (~350 MB peak vs 8-18 GB at 500K!) and record new tail.
        let planned_tokens: usize = chunks.iter().map(|c| c.len()).sum();
        let mut cache = self.new_cache_reserved(backend, kv_mode, planned_tokens)?;
        // When DFlash2 is active, skip eager MTP KV reserve & prefill at ALL lengths (saves
        // 2 sync eval()s + 1 transformer layer per prefill substep; lazy HotMtpState still handles fallback).
        let effective_mtp = if dflash.is_some() { None } else { mtp };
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
        let mut last_hidden: Option<Tensor> = None;
        let mut mid_checkpoints: Vec<ServingMidCheckpoint> = Vec::new();

        for idx in prefix_end..chunks.len() {
            let chunk_tokens = chunks[idx];
            let (content_hash, chain_hash) = hashes[idx];
            let is_last = idx + 1 == chunks.len();
            // Decide BEFORE running `record_chunk_streamed` whether this chunk will be persisted
            // so tight 24 GB Macs keep <=16K prompts cacheable when SSD tier is active while
            // `--no-ssd-cache` stays bounded to <=4K.
            let allow_ram_only = allow_hypic_cache_chunk(
                store.records_to_ssd(),
                store.has_ssd_tier(),
                tight_ws,
                running_tokens.saturating_add(chunk_tokens.len()),
            );
            // In pure-RAM `--no-ssd-cache` mode, skip spending ~33 MiB of GDN state per tiny
            // unique mid-turn chunk (< 128 tok); `HotSessionPool` already preserves exact turn
            // state in O(1), while `idx == 0` system prompts and >= 128-tok chunks still cache.
            let worth_hypic_ram = store.records_to_ssd() || idx == 0 || chunk_tokens.len() >= 128;
            let should_cache = allow_ram_only
                && worth_hypic_ram
                && (!is_last || chunk_tokens.len() >= MIN_AFFINE_CHUNK_TOKENS);
            let is_prefix_only = !should_cache
                || idx == 0
                || chunk_tokens.len() < MIN_AFFINE_CHUNK_TOKENS
                || (is_last && chunk_tokens.len() <= cfg.seam_tokens * 2);

            let (hidden, qsa_layers, gdn_layers) = self.record_chunk_streamed_with_hints(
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
                effective_mtp.zip(mtp_state.as_mut()),
                dflash
                    .zip(dflash_ring.as_mut())
                    .map(|(df, ring)| (df, ring, dflash_tap_start)),
                &mut prof,
                effective_mtp.is_none(),
                is_last,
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
            usize::try_from(store.ssd_chunk_writes() - writes_before).unwrap_or(0),
            hydrate_ms,
        )
    }

    /// Handles `HYPIC` suffix-stitching serving prefill:
    /// 1. Persists recomputed leading prefix chunks (especially Chunk 0) + their
    ///    `PrefixBoundarySnapshot` back into `HypicStore` so identical repeats at 24.7K+ hit
    ///    100% cache on subsequent turns instead of staying stuck at 66.6%.
    /// 2. Splits off the trailing `<= 5` tokens of the final chunk to capture an exact
    ///    `ServingMidCheckpoint` (`<= prefill_len - 1`, at `prefill_len - 5` when available)
    ///    so `HotSessionPool` hits `HotRewind` on identical repeats.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn prefill_suffix_stitch_for_serving<F>(
        &self,
        backend: &MlxBackend,
        model_id: &str,
        chunks: &[&[TokenId]],
        store: &mut HypicStore,
        kv_mode: KvQuantMode,
        mtp: Option<&MtpDraftModel>,
        dflash: Option<&DFlash2DraftModel>,
        initial_plan: &[PlannedChunk],
        prefix_count: usize,
        tight_ws: bool,
        hypic_ram_budget: u64,
        on_chunk_done: &mut F,
    ) -> Result<ServingPrefillOutput, ModelError>
    where
        F: FnMut(&mut HypicStore) -> Result<(), ModelError>,
    {
        let ws_bytes = backend.recommended_working_set_bytes().as_bytes();
        let total_tokens: usize = chunks.iter().map(|c| c.len()).sum();
        let writes_before = store.ssd_chunk_writes();
        let t_hyd = Instant::now();
        let mut hydrated = 0usize;
        let mut pre_recorded_tokens = 0usize;

        // 1. Persist any recomputed leading prefix chunks (incl. Chunk 0 when `prefix_count == 0`)
        //    so their `PrefixBoundarySnapshot` is indexed in `HypicStore` for subsequent turns.
        let first_stitched = prefix_count
            + initial_plan[prefix_count..]
                .iter()
                .position(|p| p.mode != ChunkReuseMode::FullPrefill)
                .unwrap_or(0);
        let lead_total: usize = chunks[..first_stitched].iter().map(|c| c.len()).sum();
        let allow_record_lead = first_stitched > prefix_count
            && (store.records_to_ssd() || !tight_ws || lead_total <= 4_096);
        if allow_record_lead {
            let mut lead_cache = self.new_cache_reserved(backend, kv_mode, lead_total)?;
            let mut running = 0usize;
            let mut prefix_ok = true;
            if prefix_count > 0 {
                let (restored, hyd) = self.restore_exact_prefix_streamed(
                    backend,
                    &initial_plan[..prefix_count],
                    store,
                    &mut lead_cache,
                    hypic_ram_budget,
                )?;
                hydrated += hyd;
                running = chunks[..restored].iter().map(|c| c.len()).sum();
                prefix_ok = restored == prefix_count;
            }
            if prefix_ok {
                let cfg = store.planner_config();
                let mut prof = RecordProfiler::from_env();
                for idx in prefix_count..first_stitched {
                    let c_toks = chunks[idx];
                    let is_prefix_only = idx == 0 || c_toks.len() < MIN_AFFINE_CHUNK_TOKENS;
                    let (_h, qsa_layers, gdn_layers) = self.record_chunk_streamed_with_hints(
                        backend,
                        c_toks,
                        &mut lead_cache,
                        StreamRecordOpts {
                            seam_tokens: cfg.seam_tokens,
                            is_prefix_only,
                            capture_qsa: true,
                            decay_threshold: cfg.decay_threshold,
                            kv_mode,
                            chunk_start_global: running,
                        },
                        None,
                        None,
                        &mut prof,
                        true,
                        false,
                    )?;
                    running += c_toks.len();
                    let (ple_conv_state_end, ple_token_history_end) =
                        extract_ple_state(&lead_cache, self.ple_layer_index());
                    let n = c_toks.len();
                    let content_hash = initial_plan[idx].hash;
                    let chain_hash = initial_plan[idx].chain_hash;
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
                        running,
                        content_hash,
                    );
                    store.insert_chunk_checked(entry, Some(boundary))?;
                    pre_recorded_tokens += n;
                }
            }
            drop(lead_cache);
            backend.clear_cache();
        }

        // 2. Re-plan & hydrate required chunks (including any newly recorded prefix chunks).
        let mut active_plan = store.plan(model_id, chunks);
        if let Some(last) = active_plan.last_mut()
            && last.mode != ChunkReuseMode::FullPrefill
        {
            last.mode = ChunkReuseMode::FullPrefill;
        }
        hydrated += store.hydrate_for_plan(backend, &active_plan)?;
        let hydrate_ms = t_hyd.elapsed().as_secs_f64() * 1_000.0;

        // 3. Split off trailing `<= 5` tokens of the final chunk to populate `mid_checkpoints`
        //    (at `prefill_len.saturating_sub(5)` when the final chunk has `> 5` tokens, or
        //    `prefill_len - (last.len() - 1)` for short 2..=5 token generation primers).
        let last_chunk = chunks[chunks.len() - 1];
        let tail_len = if !tight_ws && last_chunk.len() >= 2 {
            if last_chunk.len() > 5 {
                5
            } else {
                last_chunk.len() - 1
            }
        } else {
            0
        };
        let mut head_chunks: Vec<&[TokenId]> = chunks.to_vec();
        let tail_tokens: &[TokenId] = if tail_len > 0 {
            let split = last_chunk.len() - tail_len;
            head_chunks[chunks.len() - 1] = &last_chunk[..split];
            &last_chunk[split..]
        } else {
            &[]
        };

        let mut dflash_ring = dflash.map(DFlash2DraftModel::new_ring);
        let (mut final_hidden, mut cache, mut report) = self.prefill_with_hypic_hidden(
            backend,
            model_id,
            &head_chunks,
            store,
            kv_mode,
            dflash.zip(dflash_ring.as_mut()),
        )?;

        let mut mid_checkpoints = Vec::new();
        if !tail_tokens.is_empty() {
            cache.materialize(backend)?;
            if let Some(ring) = dflash_ring.as_ref() {
                ring.materialize(backend)?;
            }
            let cp_len = total_tokens.saturating_sub(tail_tokens.len());
            if cp_len > 0 {
                mid_checkpoints.push(ServingMidCheckpoint {
                    token_len: cp_len,
                    snap: cache.snapshot_hot(),
                    mtp_snap: None,
                    dflash_snap: dflash_ring.as_ref().map(DFlashKvRing::snapshot),
                });
            }
            final_hidden = if let Some((df, ring)) = dflash.zip(dflash_ring.as_mut()) {
                let (h, _, maybe_taps) = self.forward_hidden_tapped(
                    backend,
                    tail_tokens,
                    &mut cache,
                    0,
                    &df.config().target_layer_ids,
                    df.tap_mode(),
                )?;
                if let Some(taps) = maybe_taps {
                    df.append_context_hidden(backend, &taps, ring)?;
                    ring.observe_token_ids(tail_tokens);
                } else {
                    ring.advance_skipped_prefix(tail_tokens.len());
                }
                h
            } else {
                self.forward_hidden(backend, tail_tokens, &mut cache, 0)?.0
            };
            report.total_tokens = total_tokens;
            report.recomputed_tokens += tail_tokens.len();
        }
        if pre_recorded_tokens > 0 {
            report.prefix_reused_tokens = report
                .prefix_reused_tokens
                .saturating_sub(pre_recorded_tokens);
            report.recomputed_tokens += pre_recorded_tokens;
        }

        cache.materialize(backend)?;
        if let Some(ring) = dflash_ring.as_ref() {
            ring.materialize(backend)?;
        }
        if store.has_ssd_tier() {
            let _ = store.evict_ram_to_budget(hypic_ram_budget);
        } else {
            let _ = store.evict_pure_ram_to_budget(pure_ram_hypic_cap_bytes(ws_bytes));
        }
        backend.clear_cache();
        on_chunk_done(store)?;
        let mtp_state = mtp.map(|_| HotMtpState::new(kv_mode));
        self.finish_serving_prefill(
            backend,
            &final_hidden,
            cache,
            mtp_state,
            dflash_ring,
            mid_checkpoints,
            report,
            hydrated,
            usize::try_from(store.ssd_chunk_writes() - writes_before).unwrap_or(0),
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

/// Tight-working-set (24 GB Mac) HYPIC RAM budget: holds a root prefix plus 2-3 chunks (`128 MiB`)
/// while staying pressure-evictable to `0` under `Soft`/`Hard` memory pressure.
const TIGHT_WS_HYPIC_RAM_BUDGET_BYTES: u64 = 128 * 1024 * 1024;
/// Bridges the `4_097..16_383` gap below `SsdWriteConfig::default().min_prompt_tokens` (`16_384`)
/// on 24 GB Macs when the SSD tier is active, while keeping `--no-ssd-cache` capped at `4_096`.
const TIGHT_WS_TIERED_RAM_MAX_TOKENS: usize = 16_384;
const TIGHT_WS_NO_SSD_MAX_TOKENS: usize = 4_096;

pub(super) fn hypic_ram_budget_for_ws(store: &HypicStore, tight_ws: bool, ws_bytes: u64) -> u64 {
    if tight_ws {
        TIGHT_WS_HYPIC_RAM_BUDGET_BYTES
    } else {
        store.ram_budget(256 * 1024 * 1024, pure_ram_hypic_cap_bytes(ws_bytes))
    }
}

pub(super) const fn allow_hypic_cache_chunk(
    records_to_ssd: bool,
    has_ssd_tier: bool,
    tight_ws: bool,
    end_tokens: usize,
) -> bool {
    if records_to_ssd || !tight_ws {
        return true;
    }
    let cap = if has_ssd_tier {
        TIGHT_WS_TIERED_RAM_MAX_TOKENS
    } else {
        TIGHT_WS_NO_SSD_MAX_TOKENS
    };
    end_tokens <= cap
}

#[cfg(test)]
mod tight_ws_cache_tests {
    use super::{
        TIGHT_WS_HYPIC_RAM_BUDGET_BYTES, allow_hypic_cache_chunk, hypic_ram_budget_for_ws,
    };
    use oxil_kv::{DriftGuardConfig, HypicStore, PlannerConfig};

    #[test]
    fn tight_ws_24gb_caches_16k_prompts_below_ssd_threshold() {
        // 24 GB Mac with SSD tier enabled: prompts up to 16,384 tokens still cache in RAM HYPIC
        // even when `records_to_ssd()` is false (`< min_prompt_tokens=16,384`).
        assert!(allow_hypic_cache_chunk(false, true, true, 4_096));
        assert!(allow_hypic_cache_chunk(false, true, true, 16_000));
        assert!(allow_hypic_cache_chunk(false, true, true, 16_384));
        // Prompts >= 16,384 have `records_to_ssd == true`, so 44K caches seamlessly too.
        assert!(allow_hypic_cache_chunk(true, true, true, 44_000));
        // `--no-ssd-cache` on 24 GB preserves the 4K RAM-only cap.
        assert!(allow_hypic_cache_chunk(false, false, true, 4_096));
        assert!(!allow_hypic_cache_chunk(false, false, true, 16_000));
        // >= 32 GB Macs (`!tight_ws`) always allow HYPIC caching.
        assert!(allow_hypic_cache_chunk(false, false, false, 44_000));

        let store = HypicStore::new(PlannerConfig::default(), DriftGuardConfig::default());
        assert_eq!(
            hypic_ram_budget_for_ws(&store, true, 16 * 1024 * 1024 * 1024),
            TIGHT_WS_HYPIC_RAM_BUDGET_BYTES
        );
    }
}
