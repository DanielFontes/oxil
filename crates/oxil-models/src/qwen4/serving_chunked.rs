//! Interleaved chunked prefill driver for continuous batching with `HYPIC` shared-prefix reuse.
//!
//! Executes one bounded GPU sub-chunk (`<= sub_chunk_budget` tokens) per [`ChunkedPrefillDriver::step`]
//! so active batched decode streams stay low-ITL while new requests prefill incrementally.

use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};
use oxil_kv::{
    CachedChunkEntry, ChunkHash, ChunkMatcher, ChunkReuseMode, GdnFileTransition, HypicStore,
    PlannedChunk, PreRopeChunk, PrefixBoundarySnapshot, QsaLayerChunk,
};

use crate::ModelError;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::cache_tq4::KvQuantMode;
use crate::qwen4::dflash_config::DFlashTapMode;
use crate::qwen4::direct_prefill::DirectPrefillHints;
use crate::qwen4::hypic_gdn_stream::{
    RecordProfiler, StreamGdnLayerAcc, finish_stream_gdn, init_stream_gdn, step_stream_gdn,
};
use crate::qwen4::hypic_ops::{HypicPrefillReport, empty_report, pure_ram_hypic_cap_bytes};
use crate::qwen4::hypic_probe::{
    compress_qsa_layers, extract_ple_state, finalize_prefix_only_gdn, push_qsa_eval,
};
use crate::qwen4::mtp::to_i32;
use crate::qwen4::serving::{allow_hypic_cache_chunk, hypic_ram_budget_for_ws};
use crate::qwen4::{CaptureOptions, Qwen4MoeModel};

/// Minimum chunk length worth computing GDN affine transition matrices for mid-context stitching.
const MIN_AFFINE_CHUNK_TOKENS: usize = 512;
/// Minimum single-chunk prompt length worth capturing into `HYPIC` during continuous batching.
/// Multi-chunk prefixes (`!is_last`, e.g. shared agent system prompts) are always cached regardless.
const MIN_SINGLE_CHUNK_CACHE_TOKENS: usize = 2_048;
/// Minimum leading chunk length worth caching as a reusable shared prefix in `HypicStore` before
/// letting concurrent sibling streams pack their trailing unique user + assistant turns together.
const MIN_SHARED_PREFIX_CACHE_TOKENS: usize = 128;
/// Maximum remaining uncached tail tokens per stream eligible for ragged packed batch prefill.
const MAX_PACKABLE_REMAINING_TOKENS: usize = 1_024;
/// Cap on batch-stream pre-reserved decode headroom (`<= 1024`; caches auto-grow seamlessly).
const BATCH_PRE_RESERVE_OUTPUT_CAP: usize = 1_024;

/// Completed prefill state handed off to the continuous batching decode loop.
pub struct ChunkedPrefillDone {
    /// Final-token `[1, 1, vocab_size]` logits ready for first-token sampling.
    pub logits: Tensor,
    /// Live sequence KV + GDN + PLE cache positioned at the end of the prompt.
    pub cache: Qwen4Cache,
    /// `HYPIC` prefix reuse, stitch, and recompute telemetry.
    pub report: HypicPrefillReport,
    /// Number of chunks hydrated from the tiered `NVMe` SSD store.
    pub ssd_hydrated_chunks: usize,
    /// Number of newly recorded chunks inserted into `HypicStore`.
    pub ssd_recorded_chunks: usize,
    /// Wall time spent hydrating chunks from `NVMe` SSD in milliseconds.
    pub ssd_hydrate_ms: f64,
    /// Diagnostic cache mode label (`"cold"`, `"prefix_restore"`, or `"hypic_stitch"`).
    pub cache_mode: &'static str,
}

#[allow(clippy::large_enum_variant)]
enum DriverState {
    /// Suffix-stitching prompt delegated in one atomic step to `prefill_with_hypic_hidden`.
    SuffixStitch { plan: Vec<PlannedChunk> },
    /// Incremental cold or prefix-restored prompt executing one sub-chunk per `step()`.
    Streaming {
        cache: Qwen4Cache,
        hashes: Vec<(ChunkHash, ChunkHash)>,
        chunk_idx: usize,
        sub_offset: usize,
        sub_idx: usize,
        qsa_parts: Vec<Vec<QsaLayerChunk>>,
        gdn_acc: Option<Vec<StreamGdnLayerAcc>>,
        running_tokens: usize,
        report: HypicPrefillReport,
        ssd_hydrated_chunks: usize,
        ssd_recorded_chunks: usize,
        ssd_hydrate_ms: f64,
        seam_tokens: usize,
        decay_threshold: f32,
        prof: RecordProfiler,
        skip_cache_chunk: Option<usize>,
        hot_mode: Option<&'static str>,
    },
    /// Sentinel state after completion.
    Finished,
}

struct PackedExtracted {
    cache: Qwen4Cache,
    chunk_idx: usize,
    report: HypicPrefillReport,
    ssd_hydrated_chunks: usize,
    ssd_recorded_chunks: usize,
    ssd_hydrate_ms: f64,
    hot_mode: Option<&'static str>,
}

/// Resumable, sub-chunk-interleaved prefill driver for continuous batching.
pub struct ChunkedPrefillDriver {
    model_id: String,
    kv_mode: KvQuantMode,
    chunks: Vec<Vec<TokenId>>,
    state: DriverState,
}

impl ChunkedPrefillDriver {
    /// Plans `chunks` against `store`, restores any exact prefix in `< 5 ms`, and pre-reserves a
    /// tight per-stream `Qwen4Cache` (`prompt + min(max_tokens, 1024)`) with zero draft overhead.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        model_id: &str,
        chunks: Vec<Vec<TokenId>>,
        store: &mut HypicStore,
        kv_mode: KvQuantMode,
        max_tokens: usize,
    ) -> Result<Self, ModelError> {
        if chunks.is_empty() || chunks.iter().any(Vec::is_empty) {
            return Err(ModelError::InvalidShape(
                "chunks must be non-empty with non-empty inner slices".into(),
            ));
        }
        let planned_tokens: usize = chunks.iter().map(Vec::len).sum();
        let ws_bytes = backend.recommended_working_set_bytes().as_bytes();
        let tight_ws = ws_bytes > 0 && ws_bytes < 20 * 1024 * 1024 * 1024;
        store.begin_request(planned_tokens);
        let hypic_ram_budget = hypic_ram_budget_for_ws(store, tight_ws, ws_bytes);
        let chunk_refs: Vec<&[TokenId]> = chunks.iter().map(Vec::as_slice).collect();
        let mut plan = store.plan(model_id, &chunk_refs);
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
            return Ok(Self {
                model_id: model_id.to_owned(),
                kv_mode,
                chunks,
                state: DriverState::SuffixStitch { plan },
            });
        }

        let reserve_tokens = planned_tokens + max_tokens.min(BATCH_PRE_RESERVE_OUTPUT_CAP);
        let mut cache = model.new_cache_reserved(backend, kv_mode, reserve_tokens)?;
        let t_hyd = Instant::now();
        let (prefix_end, ssd_hydrated_chunks) = if prefix_count > 0 {
            model.restore_exact_prefix_streamed(
                backend,
                &plan[..prefix_count],
                store,
                &mut cache,
                hypic_ram_budget,
            )?
        } else {
            (0, 0)
        };
        let ssd_hydrate_ms = t_hyd.elapsed().as_secs_f64() * 1_000.0;
        let reused_tokens: usize = chunks[..prefix_end].iter().map(Vec::len).sum();
        let mut report = empty_report(planned_tokens);
        report.prefix_reused_tokens = reused_tokens;

        let hashes = ChunkMatcher::compute_hashes(model_id, &chunk_refs);
        let cfg = store.planner_config();
        let n_qsa = model.config().full_attention_layer_count();
        Ok(Self {
            model_id: model_id.to_owned(),
            kv_mode,
            chunks,
            state: DriverState::Streaming {
                cache,
                hashes,
                chunk_idx: prefix_end,
                sub_offset: 0,
                sub_idx: 0,
                qsa_parts: (0..n_qsa).map(|_| Vec::new()).collect(),
                gdn_acc: None,
                running_tokens: reused_tokens,
                report,
                ssd_hydrated_chunks,
                ssd_recorded_chunks: 0,
                ssd_hydrate_ms,
                seam_tokens: cfg.seam_tokens,
                decay_threshold: cfg.decay_threshold,
                prof: RecordProfiler::from_env(),
                skip_cache_chunk: None,
                hot_mode: None,
            },
        })
    }

    /// Starts an incremental delta prefill from a checked-out live/rewound [`Qwen4Cache`] so
    /// multi-agent continuous batching reuses in-RAM `HotSessionPool` state instead of recomputing.
    #[allow(clippy::too_many_arguments)]
    pub fn start_from_hot_cache(
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        model_id: &str,
        chunks: Vec<Vec<TokenId>>,
        matched_tokens: usize,
        mut cache: Qwen4Cache,
        store: &mut HypicStore,
        kv_mode: KvQuantMode,
        max_tokens: usize,
        hot_mode: &'static str,
    ) -> Result<Self, ModelError> {
        let planned_tokens: usize = chunks.iter().map(Vec::len).sum();
        if chunks.is_empty()
            || matched_tokens == 0
            || matched_tokens >= planned_tokens
            || cache.offset() != matched_tokens
        {
            return Err(ModelError::InvalidShape(
                "invalid hot cache resume boundary for ChunkedPrefillDriver".into(),
            ));
        }
        store.begin_request(planned_tokens);
        let reserve_tokens = planned_tokens + max_tokens.min(BATCH_PRE_RESERVE_OUTPUT_CAP);
        cache.reserve_tokens(backend, model.config(), reserve_tokens)?;

        let (mut chunk_idx, mut sub_offset, mut acc) = (0usize, 0usize, 0usize);
        for (i, ch) in chunks.iter().enumerate() {
            if acc + ch.len() > matched_tokens {
                chunk_idx = i;
                sub_offset = matched_tokens - acc;
                break;
            }
            acc += ch.len();
        }
        let chunk_refs: Vec<&[TokenId]> = chunks.iter().map(Vec::as_slice).collect();
        let hashes = ChunkMatcher::compute_hashes(model_id, &chunk_refs);
        let cfg = store.planner_config();
        let n_qsa = model.config().full_attention_layer_count();
        let mut report = empty_report(planned_tokens);
        report.prefix_reused_tokens = matched_tokens;
        Ok(Self {
            model_id: model_id.to_owned(),
            kv_mode,
            chunks,
            state: DriverState::Streaming {
                cache,
                hashes,
                chunk_idx,
                sub_offset,
                sub_idx: 0,
                qsa_parts: (0..n_qsa).map(|_| Vec::new()).collect(),
                gdn_acc: None,
                running_tokens: matched_tokens,
                report,
                ssd_hydrated_chunks: 0,
                ssd_recorded_chunks: 0,
                ssd_hydrate_ms: 0.0,
                seam_tokens: cfg.seam_tokens,
                decay_threshold: cfg.decay_threshold,
                prof: RecordProfiler::from_env(),
                skip_cache_chunk: (sub_offset > 0).then_some(chunk_idx),
                hot_mode: Some(hot_mode),
            },
        })
    }

    /// Returns the total prompt context tokens currently materialized (or planned) in this driver,
    /// used by `BatchScheduler` to scale Decode-First prefill micro-chunk budgets cleanly.
    #[must_use]
    pub fn current_context_tokens(&self) -> usize {
        match &self.state {
            DriverState::Streaming { running_tokens, .. } => *running_tokens,
            DriverState::SuffixStitch { .. } | DriverState::Finished => {
                self.chunks.iter().map(Vec::len).sum()
            }
        }
    }

    /// Returns `Some(remaining_tokens)` when this driver's remaining tail (`chunks[chunk_idx..]`)
    /// is eligible for zero-padding ragged packed batch prefill (cold short chat prompts OR
    /// post-`HYPIC` unique user + assistant suffixes, while preserving `>= 128`-token shared
    /// prefix capture on Stream 0).
    #[must_use]
    pub fn packable_remaining_len(&self) -> Option<usize> {
        let DriverState::Streaming {
            chunk_idx,
            sub_offset,
            ..
        } = &self.state
        else {
            return None;
        };
        if *sub_offset != 0 {
            return None;
        }
        let rem_chunks = self.chunks.get(*chunk_idx..)?;
        if rem_chunks.is_empty() {
            return None;
        }
        let rem_tokens: usize = rem_chunks.iter().map(Vec::len).sum();
        if rem_tokens == 0 || rem_tokens > MAX_PACKABLE_REMAINING_TOKENS {
            return None;
        }
        // Preserve `HYPIC` shared-prefix caching when the leading uncached chunk is a real
        // `>= 128`-token prefix followed by substantive downstream turns (not just a <=32-tok
        // assistant generation primer).
        let has_cacheable_prefix = (rem_chunks.len() >= 3
            && rem_chunks[0].len() >= MIN_SHARED_PREFIX_CACHE_TOKENS)
            || (rem_chunks.len() == 2
                && *chunk_idx == 0
                && rem_chunks[0].len() >= MIN_SHARED_PREFIX_CACHE_TOKENS
                && rem_chunks[1].len() > 32);
        if has_cacheable_prefix {
            return None;
        }
        Some(rem_tokens)
    }

    /// Completes `B >= 2` packable drivers in ONE shared [`Qwen4MoeModel::forward_prefill_packed_batch`]
    /// pass (amortizing all 35B weight reads across all `B` cold or suffix-restored prompts).
    pub fn step_packed_batch(
        drivers: &mut [&mut Self],
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        store: &mut HypicStore,
    ) -> Result<Vec<ChunkedPrefillDone>, ModelError> {
        let n = drivers.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        for (i, d) in drivers.iter().enumerate() {
            if d.packable_remaining_len().is_none() {
                return Err(ModelError::InvalidShape(format!(
                    "ChunkedPrefillDriver::step_packed_batch: driver {i} is not packable"
                )));
            }
        }

        let mut extracted = Vec::with_capacity(n);
        for d in drivers.iter_mut() {
            let state = std::mem::replace(&mut d.state, DriverState::Finished);
            let DriverState::Streaming {
                cache,
                chunk_idx,
                report,
                ssd_hydrated_chunks,
                ssd_recorded_chunks,
                ssd_hydrate_ms,
                hot_mode,
                ..
            } = state
            else {
                return Err(ModelError::InvalidShape(
                    "ChunkedPrefillDriver::step_packed_batch: non-streaming state".into(),
                ));
            };
            extracted.push(PackedExtracted {
                cache,
                chunk_idx,
                report,
                ssd_hydrated_chunks,
                ssd_recorded_chunks,
                ssd_hydrate_ms,
                hot_mode,
            });
        }

        let flat_tails: Vec<Vec<TokenId>> = drivers
            .iter()
            .zip(extracted.iter())
            .map(|(d, ex)| {
                let rem = &d.chunks[ex.chunk_idx..];
                let mut v = Vec::with_capacity(rem.iter().map(Vec::len).sum());
                for c in rem {
                    v.extend_from_slice(c);
                }
                v
            })
            .collect();
        let slices: Vec<&[TokenId]> = flat_tails.iter().map(Vec::as_slice).collect();
        let total_tokens: usize = slices.iter().map(|s| s.len()).sum();
        let mut cache_refs: Vec<&mut Qwen4Cache> =
            extracted.iter_mut().map(|ex| &mut ex.cache).collect();
        let logits_2d = model.forward_prefill_packed_batch(backend, &slices, &mut cache_refs)?;

        let vocab = to_i32(model.config().vocab_size)?;
        let mut per_stream_logits = Vec::with_capacity(n);
        let mut row_ev = backend.eval_batch();
        for b in 0..n {
            let r = to_i32(b)?;
            let row = backend.slice(&logits_2d, &[r, 0], &[r + 1, vocab])?;
            let row_3d = backend.reshape(&row, &[1, 1, vocab])?;
            row_ev.push(&row_3d);
            per_stream_logits.push(row_3d);
        }
        row_ev.eval()?;

        let ws_bytes = backend.recommended_working_set_bytes().as_bytes();
        let tight_ws = ws_bytes > 0 && ws_bytes < 20 * 1024 * 1024 * 1024;
        let hypic_ram_budget = hypic_ram_budget_for_ws(store, tight_ws, ws_bytes);
        if store.has_ssd_tier() {
            let _ = store.evict_ram_to_budget(hypic_ram_budget);
        }
        if total_tokens >= 1_024 {
            backend.clear_cache();
        }

        let mut out = Vec::with_capacity(n);
        for (b, (mut ex, logits)) in extracted.into_iter().zip(per_stream_logits).enumerate() {
            let added = slices[b].len();
            ex.report.recomputed_tokens += added;
            let cache_mode = ex
                .hot_mode
                .unwrap_or(if ex.report.prefix_reused_tokens > 0 {
                    "prefix_restore"
                } else {
                    "cold"
                });
            out.push(ChunkedPrefillDone {
                logits,
                cache: ex.cache,
                report: ex.report,
                ssd_hydrated_chunks: ex.ssd_hydrated_chunks,
                ssd_recorded_chunks: ex.ssd_recorded_chunks,
                ssd_hydrate_ms: ex.ssd_hydrate_ms,
                cache_mode,
            });
        }
        Ok(out)
    }

    /// Executes at most one GPU prefill sub-chunk (`<= sub_chunk_budget` tokens).
    ///
    /// Returns `Ok(None)` when more prefill sub-chunks remain (yielding control so active batch
    /// decode streams run interleaved), or `Ok(Some(done))` once final-token logits are ready.
    #[allow(clippy::too_many_lines)]
    pub fn step(
        &mut self,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        store: &mut HypicStore,
        sub_chunk_budget: usize,
    ) -> Result<Option<ChunkedPrefillDone>, ModelError> {
        let state = std::mem::replace(&mut self.state, DriverState::Finished);
        match state {
            DriverState::Finished => Err(ModelError::InvalidShape(
                "ChunkedPrefillDriver::step called after completion".into(),
            )),
            DriverState::SuffixStitch { plan } => {
                let t_hyd = Instant::now();
                let ssd_hydrated_chunks = store.hydrate_for_plan(backend, &plan)?;
                let ssd_hydrate_ms = t_hyd.elapsed().as_secs_f64() * 1_000.0;
                let chunk_refs: Vec<&[TokenId]> = self.chunks.iter().map(Vec::as_slice).collect();
                let (final_hidden, cache, report) = model.prefill_with_hypic_hidden(
                    backend,
                    &self.model_id,
                    &chunk_refs,
                    store,
                    self.kv_mode,
                    None,
                )?;
                cache.materialize(backend)?;
                let ws_bytes = backend.recommended_working_set_bytes().as_bytes();
                let tight_ws = ws_bytes > 0 && ws_bytes < 20 * 1024 * 1024 * 1024;
                let hypic_ram_budget = hypic_ram_budget_for_ws(store, tight_ws, ws_bytes);
                if store.has_ssd_tier() {
                    let _ = store.evict_ram_to_budget(hypic_ram_budget);
                }
                backend.clear_cache();
                let logits = finish_last_logits(model, backend, &final_hidden)?;
                let cache_mode = if report.stitched_tokens > 0 {
                    "hypic_stitch"
                } else if report.prefix_reused_tokens > 0 {
                    "prefix_restore"
                } else {
                    "cold"
                };
                Ok(Some(ChunkedPrefillDone {
                    logits,
                    cache,
                    report,
                    ssd_hydrated_chunks,
                    ssd_recorded_chunks: 0,
                    ssd_hydrate_ms,
                    cache_mode,
                }))
            }
            DriverState::Streaming {
                mut cache,
                hashes,
                mut chunk_idx,
                mut sub_offset,
                mut sub_idx,
                mut qsa_parts,
                mut gdn_acc,
                mut running_tokens,
                mut report,
                ssd_hydrated_chunks,
                mut ssd_recorded_chunks,
                ssd_hydrate_ms,
                seam_tokens,
                decay_threshold,
                mut prof,
                skip_cache_chunk,
                hot_mode,
            } => {
                let ws_bytes = backend.recommended_working_set_bytes().as_bytes();
                let tight_ws = ws_bytes > 0 && ws_bytes < 20 * 1024 * 1024 * 1024;
                let hypic_ram_budget = hypic_ram_budget_for_ws(store, tight_ws, ws_bytes);
                let chunk_tokens = &self.chunks[chunk_idx];
                let is_last = chunk_idx + 1 == self.chunks.len();
                let allow_ram_only = allow_hypic_cache_chunk(
                    store.records_to_ssd(),
                    store.has_ssd_tier(),
                    tight_ws,
                    running_tokens.saturating_add(chunk_tokens.len() - sub_offset),
                );
                let worth_hypic_ram =
                    store.records_to_ssd() || chunk_idx == 0 || chunk_tokens.len() >= 128;
                let should_cache = skip_cache_chunk != Some(chunk_idx)
                    && allow_ram_only
                    && worth_hypic_ram
                    && (!is_last
                        || (self.chunks.len() > 1
                            && chunk_tokens.len() >= MIN_AFFINE_CHUNK_TOKENS)
                        || chunk_tokens.len() >= MIN_SINGLE_CHUNK_CACHE_TOKENS);
                let is_prefix_only = chunk_idx == 0
                    || chunk_tokens.len() < MIN_AFFINE_CHUNK_TOKENS
                    || (is_last && chunk_tokens.len() <= seam_tokens * 2);

                let use_direct = model.direct_prefill_active(backend);
                let base_cap = if use_direct {
                    model
                        .live_prefill_step_tokens(backend)
                        .min(model.direct_prefill_chunk_cap(backend))
                } else {
                    model.live_prefill_step_tokens(backend)
                };
                let step_cap = base_cap.min(sub_chunk_budget.max(128));
                let end = (sub_offset + step_cap).min(chunk_tokens.len());
                let sub_toks = &chunk_tokens[sub_offset..end];
                let sub_is_final = is_last && end >= chunk_tokens.len();
                let hints = DirectPrefillHints::for_serving(true, sub_is_final);

                let hidden = if should_cache {
                    let sub_opts = CaptureOptions {
                        seam_tokens: if !is_prefix_only && sub_idx == 0 {
                            seam_tokens
                        } else {
                            0
                        },
                        capture_gdn: !is_prefix_only,
                    };
                    let direct_res = if use_direct {
                        model.try_forward_prefill_direct_capturing(
                            backend,
                            sub_toks,
                            &mut cache,
                            sub_opts,
                            true,
                            &[],
                            DFlashTapMode::LayerOutputMean,
                            hints,
                        )?
                    } else {
                        None
                    };
                    let (h, raw_qsa, pending_gdn) = if let Some((h, rq, pg, _)) = direct_res {
                        (h, rq, pg)
                    } else {
                        model.forward_hidden_capturing(backend, sub_toks, &mut cache, sub_opts)?
                    };
                    let rotary_dim = model.config().rotary_dim();
                    let comp_qsa =
                        compress_qsa_layers(backend, &raw_qsa, rotary_dim, self.kv_mode)?;
                    let mut fb = backend.eval_batch();
                    fb.push(&h);
                    for q in &comp_qsa {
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
                    drop(raw_qsa);
                    for (slot, q_part) in qsa_parts.iter_mut().zip(comp_qsa) {
                        slot.push(q_part);
                    }
                    if !is_prefix_only {
                        match gdn_acc.as_mut() {
                            None => {
                                gdn_acc = Some(init_stream_gdn(
                                    backend,
                                    pending_gdn,
                                    decay_threshold,
                                    &mut prof,
                                )?);
                            }
                            Some(acc) => {
                                step_stream_gdn(
                                    backend,
                                    acc,
                                    pending_gdn,
                                    decay_threshold,
                                    &mut prof,
                                )?;
                            }
                        }
                    }
                    h
                } else if use_direct
                    && let Some((h, _)) = model.try_forward_prefill_direct(
                        backend,
                        sub_toks,
                        &mut cache,
                        &[],
                        DFlashTapMode::LayerOutputMean,
                        hints,
                    )?
                {
                    h
                } else {
                    let (h, _) = model.forward_hidden(backend, sub_toks, &mut cache, 0)?;
                    backend.eval(&h)?;
                    h
                };

                running_tokens += sub_toks.len();
                report.recomputed_tokens += sub_toks.len();
                sub_offset = end;
                sub_idx += 1;

                if sub_offset >= chunk_tokens.len() {
                    if should_cache {
                        let mut merged_qsa = Vec::with_capacity(qsa_parts.len());
                        let mut qsa_batch = backend.eval_batch();
                        for parts in &mut qsa_parts {
                            let merged = QsaLayerChunk::concat_seq(backend, parts)?;
                            push_qsa_eval(&mut qsa_batch, &merged);
                            merged_qsa.push(merged);
                            parts.clear();
                        }
                        qsa_batch.eval()?;
                        let gdn_layers = match gdn_acc.take() {
                            Some(acc) => finish_stream_gdn(backend, acc)?,
                            None => finalize_prefix_only_gdn(backend, &hidden, &[], &cache)?,
                        };
                        let (ple_conv_state_end, ple_token_history_end) =
                            extract_ple_state(&cache, model.ple_layer_index());
                        let (content_hash, chain_hash) = hashes[chunk_idx];
                        let n = chunk_tokens.len();
                        let entry = CachedChunkEntry {
                            hash: content_hash,
                            token_len: n,
                            qsa: PreRopeChunk {
                                token_len: n,
                                layers: merged_qsa,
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
                        ssd_recorded_chunks += 1;
                        if store.has_ssd_tier() {
                            let _ = store.evict_ram_to_budget(hypic_ram_budget);
                        } else {
                            let _ =
                                store.evict_pure_ram_to_budget(pure_ram_hypic_cap_bytes(ws_bytes));
                        }
                    }
                    if tight_ws || step_cap <= 1_024 {
                        backend.clear_cache();
                    }
                    chunk_idx += 1;
                    sub_offset = 0;
                    sub_idx = 0;
                }

                if chunk_idx >= self.chunks.len() {
                    cache.materialize(backend)?;
                    if store.has_ssd_tier() {
                        let _ = store.evict_ram_to_budget(hypic_ram_budget);
                    } else {
                        let _ = store.evict_pure_ram_to_budget(pure_ram_hypic_cap_bytes(ws_bytes));
                    }
                    if report.recomputed_tokens >= 1_024 || step_cap <= 1_024 {
                        backend.clear_cache();
                    }
                    let logits = finish_last_logits(model, backend, &hidden)?;
                    let cache_mode = hot_mode.unwrap_or(if report.prefix_reused_tokens > 0 {
                        "prefix_restore"
                    } else {
                        "cold"
                    });
                    return Ok(Some(ChunkedPrefillDone {
                        logits,
                        cache,
                        report,
                        ssd_hydrated_chunks,
                        ssd_recorded_chunks,
                        ssd_hydrate_ms,
                        cache_mode,
                    }));
                }

                if tight_ws || step_cap <= 1_024 || (sub_idx > 0 && sub_idx.is_multiple_of(4)) {
                    backend.clear_cache();
                }
                self.state = DriverState::Streaming {
                    cache,
                    hashes,
                    chunk_idx,
                    sub_offset,
                    sub_idx,
                    qsa_parts,
                    gdn_acc,
                    running_tokens,
                    report,
                    ssd_hydrated_chunks,
                    ssd_recorded_chunks,
                    ssd_hydrate_ms,
                    seam_tokens,
                    decay_threshold,
                    prof,
                    skip_cache_chunk,
                    hot_mode,
                };
                Ok(None)
            }
        }
    }
}

fn finish_last_logits(
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    final_hidden: &Tensor,
) -> Result<Tensor, ModelError> {
    let shape = final_hidden.shape();
    let seq_len = to_i32(shape.get(1).copied().unwrap_or(1))?;
    let width = to_i32(shape.get(2).copied().unwrap_or(1))?;
    let last_hidden = if seq_len > 1 {
        backend.slice(final_hidden, &[0, seq_len - 1, 0], &[1, seq_len, width])?
    } else {
        final_hidden.clone()
    };
    let logits = model.logits_for_last_token(backend, &last_hidden)?;
    backend.eval(&logits)?;
    Ok(logits)
}
