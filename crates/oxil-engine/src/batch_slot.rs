//! Per-stream state (`ActiveSlot`, `InflightPrefill`), 3-tier zero-copy heterogeneous batch
//! sampling, grammar Phase A/B handling, and slot finalization for continuous batching.

use std::sync::atomic::Ordering;
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, TokenId};
use oxil_models::{
    BatchDecodeOut, ChunkedPrefillDone, ChunkedPrefillDriver, DFlashKvRing, MtpDecodeStats,
    Qwen4Cache, Qwen4Tokenizer, apply_preserve_thinking, collect_message_media,
};

use crate::batch_hot::{BatchHotMeta, build_batched_slot_cache_state, start_batched_text_driver};
use crate::emitter::StreamEmitter;
use crate::grammar::{ConstrainedDecoder, ThinkStep};
use crate::media_cache::{PreparedMultimodal, prepare_multimodal_inputs, run_multimodal_prefill};
use crate::memory::{MemoryPressureLevel, current_phys_footprint};
use crate::reclaim::{
    check_mid_prefill_pressure, evaluate_reclaim_pressure, evict_vision_if_tight_after_encode,
    reclaim_memory,
};
use crate::runtime::WorkerRuntime;
use crate::sampler::{BatchPrunePlan, TokenSampler};
use crate::telemetry::{CacheSummary, MemorySnapshot, OutputSummary, PhaseTimings, TelemetrySink};
use crate::types::{EngineError, FinishReason, GenerationEvent};
use crate::worker::{ActiveGuard, InflightGuard, WorkerJob};

/// Actively decoding stream inside `BatchScheduler`.
pub(crate) struct ActiveSlot {
    pub(crate) stream_id: u64,
    pub(crate) job: Box<WorkerJob>,
    pub(crate) inflight_guard: InflightGuard,
    pub(crate) active_guard: ActiveGuard,
    pub(crate) turn_had_media: bool,
    pub(crate) t_start: Instant,
    pub(crate) t_dec: Instant,
    pub(crate) queue_wait_ms: f64,
    pub(crate) tokenize_ms: f64,
    pub(crate) ssd_hydrate_ms: f64,
    pub(crate) prefill_ms: f64,
    pub(crate) first_tok_ms: f64,
    pub(crate) ttft_ms: f64,
    pub(crate) phys_before: u64,
    pub(crate) gpu_before: u64,
    pub(crate) cache_summary: CacheSummary,
    pub(crate) cache: Qwen4Cache,
    pub(crate) sampler: TokenSampler,
    pub(crate) constrained: Option<ConstrainedDecoder>,
    pub(crate) emitter: StreamEmitter,
    pub(crate) committed_tokens: Vec<TokenId>,
    /// Last emitted token (NOT yet inserted into `cache`), fed into the next `forward_batch_step`.
    pub(crate) next_input_token: TokenId,
    pub(crate) max_tokens: usize,
    pub(crate) mtp_stats: Option<MtpDecodeStats>,
    pub(crate) constrained_steps: usize,
    pub(crate) batch_steps: usize,
    pub(crate) did_empty_eos_recovery: bool,
    pub(crate) exclude_eos_next_step: bool,
    pub(crate) dflash_ring: Option<DFlashKvRing>,
    pub(crate) accept_ema: f32,
    pub(crate) pending_draft: Vec<TokenId>,
}

impl ActiveSlot {
    pub(crate) fn batch_prune_plan(&self, vocab_len: usize) -> BatchPrunePlan {
        if self.exclude_eos_next_step {
            return BatchPrunePlan::FullRowFallback;
        }
        match self.constrained.as_ref() {
            Some(dec) => dec.batch_prune_plan(&self.sampler, vocab_len),
            None => self.sampler.batch_prune_plan(),
        }
    }

    pub(crate) fn remaining_tokens(&self) -> usize {
        self.max_tokens
            .saturating_sub(self.emitter.completion_tokens)
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.job.req.cancel.is_cancelled()
    }
}

pub(crate) enum PrefillDriverKind {
    Text(Box<ChunkedPrefillDriver>),
    Multimodal(Box<PreparedMultimodal>),
}

/// Admitted request currently executing interleaved chunked prefill inside `BatchScheduler`.
pub(crate) struct InflightPrefill {
    pub(crate) job: Box<WorkerJob>,
    pub(crate) inflight_guard: InflightGuard,
    pub(crate) active_guard: ActiveGuard,
    pub(crate) turn_had_media: bool,
    pub(crate) t_start: Instant,
    pub(crate) queue_wait_ms: f64,
    pub(crate) tokenize_ms: f64,
    pub(crate) prefill_secs: f64,
    pub(crate) phys_before: u64,
    pub(crate) gpu_before: u64,
    pub(crate) flat_tokens: Vec<TokenId>,
    pub(crate) max_tokens: usize,
    pub(crate) constrained: Option<ConstrainedDecoder>,
    pub(crate) driver: PrefillDriverKind,
    pub(crate) hot_meta: BatchHotMeta,
}

impl InflightPrefill {
    /// Returns `Some(remaining_tokens)` when this prefill can be packed with sibling requests
    /// into ONE ragged `forward_prefill_packed_batch` pass (zero padding, 1x weight read).
    pub(crate) fn packable_remaining_len(&self) -> Option<usize> {
        match &self.driver {
            PrefillDriverKind::Text(driver) => driver.packable_remaining_len(),
            PrefillDriverKind::Multimodal(_) => None,
        }
    }

    /// Returns the live/planned context depth of this prefill for Decode-First micro-chunking.
    pub(crate) fn current_context_tokens(&self) -> usize {
        match &self.driver {
            PrefillDriverKind::Text(driver) => driver.current_context_tokens(),
            PrefillDriverKind::Multimodal(_) => self.flat_tokens.len(),
        }
    }
}

/// Validates, tokenizes, and initializes an interleaved [`InflightPrefill`] for `job`.
#[allow(clippy::too_many_lines)]
pub(crate) fn prepare_inflight_prefill(
    rt: &mut WorkerRuntime,
    mut job: Box<WorkerJob>,
    inflight_guard: InflightGuard,
    active_guard: ActiveGuard,
) -> Result<
    InflightPrefill,
    (
        EngineError,
        Box<WorkerJob>,
        InflightGuard,
        ActiveGuard,
        bool,
    ),
> {
    let mut turn_had_media = false;
    if job.req.cancel.is_cancelled() {
        let id = job.req.id;
        return Err((
            EngineError::Cancelled(id),
            job,
            inflight_guard,
            active_guard,
            turn_had_media,
        ));
    }
    let t_start = Instant::now();
    let queue_wait_ms = t_start.duration_since(job.submitted_at).as_secs_f64() * 1_000.0;

    let constrained = match job
        .req
        .constraint
        .as_ref()
        .map(|spec| ConstrainedDecoder::new(&rt.tokenizer, spec, job.req.reasoning_effort))
        .transpose()
    {
        Ok(c) => c,
        Err(e) => return Err((e, job, inflight_guard, active_guard, turn_had_media)),
    };

    let has_req_media = !collect_message_media(&job.req.messages).is_empty();
    let (gpu_now, phys_now) = (rt.backend.memory_stats().active, current_phys_footprint());
    let pre_level = evaluate_reclaim_pressure(rt, gpu_now, phys_now, 0);
    let pending = rt.reclaim_pending.swap(false, Ordering::AcqRel);
    if pending || pre_level != MemoryPressureLevel::Ok {
        let _ = reclaim_memory(rt, pre_level == MemoryPressureLevel::Hard, has_req_media, 0);
    }

    let (phys_before, gpu_before) = (
        current_phys_footprint().as_bytes(),
        rt.backend.memory_stats().active.as_bytes(),
    );

    let t_tok = Instant::now();
    let stripped =
        (!job.req.preserve_thinking).then(|| apply_preserve_thinking(&job.req.messages, false));
    let effective_messages = stripped.as_deref().unwrap_or(&job.req.messages);
    let mm_prep = match prepare_multimodal_inputs(
        rt,
        &mut job.predecoded_media,
        effective_messages,
        &job.req.tools,
        job.req.reasoning_effort,
    ) {
        Ok(p) => p,
        Err(e) => return Err((e, job, inflight_guard, active_guard, turn_had_media)),
    };
    if mm_prep.is_some() {
        turn_had_media = true;
        evict_vision_if_tight_after_encode(rt);
    }
    let (chunks, flat_tokens) = if let Some(p) = mm_prep.as_ref() {
        (Vec::new(), p.flat_tokens.clone())
    } else {
        let chunks = rt.token_cache.chunk_chat_with_tools(
            &rt.tokenizer,
            effective_messages,
            &job.req.tools,
            job.req.reasoning_effort,
            rt.chunk_tokens,
        );
        let flat = chunks.iter().flatten().copied().collect();
        (chunks, flat)
    };
    let tokenize_ms = t_tok.elapsed().as_secs_f64() * 1_000.0;
    let (prompt_tokens, max_tokens) = (flat_tokens.len(), job.req.max_tokens.max(1));
    if prompt_tokens + max_tokens > rt.max_context_tokens {
        return Err((
            EngineError::ContextOverflow {
                requested: prompt_tokens + max_tokens,
                limit: rt.max_context_tokens,
            },
            job,
            inflight_guard,
            active_guard,
            turn_had_media,
        ));
    }

    let t_plan = Instant::now();
    let (driver, hot_meta) = if let Some(prep) = mm_prep {
        (
            PrefillDriverKind::Multimodal(Box::new(prep)),
            BatchHotMeta::default(),
        )
    } else {
        match start_batched_text_driver(rt, chunks, &flat_tokens, max_tokens) {
            Ok((d, meta)) => (PrefillDriverKind::Text(Box::new(d)), meta),
            Err(e) => return Err((e, job, inflight_guard, active_guard, turn_had_media)),
        }
    };
    let prefill_secs = t_plan.elapsed().as_secs_f64();

    Ok(InflightPrefill {
        job,
        inflight_guard,
        active_guard,
        turn_had_media,
        t_start,
        queue_wait_ms,
        tokenize_ms,
        prefill_secs,
        phys_before,
        gpu_before,
        flat_tokens,
        max_tokens,
        constrained,
        driver,
        hot_meta,
    })
}

/// Steps an [`InflightPrefill`] by at most one sub-chunk (`<= sub_chunk_budget` tokens).
pub(crate) fn step_inflight_prefill(
    rt: &mut WorkerRuntime,
    prefill: &mut InflightPrefill,
    sub_chunk_budget: usize,
) -> Result<Option<ChunkedPrefillDone>, EngineError> {
    let t_step = Instant::now();
    let done = match &mut prefill.driver {
        PrefillDriverKind::Text(driver) => {
            let step = driver.step(&rt.model, &rt.backend, &mut rt.store, sub_chunk_budget)?;
            if step.is_none() {
                check_mid_prefill_pressure(rt)?;
            }
            step
        }
        PrefillDriverKind::Multimodal(prep) => {
            let run = run_multimodal_prefill(
                &rt.backend,
                &rt.model,
                None,
                None,
                &rt.cache_namespace,
                rt.kv_mode,
                &mut rt.store,
                &mut rt.hot_pool,
                prep,
                prefill.max_tokens,
            )?;
            Some(ChunkedPrefillDone {
                logits: run.logits,
                cache: run.cache,
                report: oxil_models::HypicPrefillReport {
                    total_tokens: prefill.flat_tokens.len(),
                    prefix_reused_tokens: run.prefix_reused,
                    stitched_tokens: run.stitched,
                    recomputed_tokens: run.recomputed,
                    seam_tokens_executed: 0,
                    fallback_triggered: false,
                    drift_seam_kv_early: 0.0,
                    drift_seam_kv_deep: 0.0,
                    drift_seam_kv_max: 0.0,
                    drift_gdn_mean: 0.0,
                    drift_gdn_max: 0.0,
                },
                ssd_hydrated_chunks: run.ssd_hydrated,
                ssd_recorded_chunks: run.ssd_recorded,
                ssd_hydrate_ms: run.ssd_hydrate_ms,
                cache_mode: run.cache_mode,
            })
        }
    };
    prefill.prefill_secs += t_step.elapsed().as_secs_f64();
    Ok(done)
}

/// Executes `B >= 2` packable text prefills in ONE shared [`ChunkedPrefillDriver::step_packed_batch`]
/// pass so cold short prompts and post-`HYPIC` swarm suffixes read 35B weights ONCE.
pub(crate) fn step_inflight_prefill_packed_batch(
    rt: &mut WorkerRuntime,
    prefills: &mut [InflightPrefill],
) -> Result<Vec<ChunkedPrefillDone>, EngineError> {
    let t_step = Instant::now();
    let mut drivers: Vec<&mut ChunkedPrefillDriver> = Vec::with_capacity(prefills.len());
    for ip in prefills.iter_mut() {
        match &mut ip.driver {
            PrefillDriverKind::Text(d) => drivers.push(d.as_mut()),
            PrefillDriverKind::Multimodal(_) => {
                return Err(EngineError::Model(oxil_models::ModelError::InvalidShape(
                    "multimodal prefill passed to packed batch".into(),
                )));
            }
        }
    }
    let dones = ChunkedPrefillDriver::step_packed_batch(
        &mut drivers,
        &rt.model,
        &rt.backend,
        &mut rt.store,
    )?;
    let elapsed = t_step.elapsed().as_secs_f64();
    for ip in prefills.iter_mut() {
        ip.prefill_secs += elapsed;
    }
    Ok(dones)
}

/// Samples the first token after prefill finishes and either finalizes immediately (EOS / `max_tokens == 1`),
/// sends an error event on sampling failure, or promotes the stream into an [`ActiveSlot`].
pub(crate) fn finish_prefill_to_slot(
    rt: &mut WorkerRuntime,
    mut prefill: InflightPrefill,
    done: ChunkedPrefillDone,
) -> Option<ActiveSlot> {
    let prompt_tokens = prefill.flat_tokens.len();
    let prefill_ms = prefill.prefill_secs * 1_000.0;
    let temp = if prefill.job.req.sampling.is_greedy() {
        0.0
    } else {
        prefill.job.req.sampling.temperature
    };
    let (cache_summary, dflash_ring, accept_ema) =
        build_batched_slot_cache_state(rt, prefill.hot_meta, &done, prompt_tokens, temp);

    let t_first = Instant::now();
    let mut sampler = TokenSampler::new(prefill.job.req.sampling.clone());
    let first_tok_res = if let Some(ref mut dec) = prefill.constrained {
        dec.sample_next_token(&rt.backend, &done.logits, &mut sampler, &rt.tokenizer)
            .inspect(|&tok| {
                let _ = dec.advance_token(&rt.tokenizer, tok);
            })
    } else {
        let cand_tok = sampler.sample_logits(&rt.backend, &done.logits);
        match cand_tok {
            Ok(tok) if !prefill.job.req.tools.is_empty() && rt.tokenizer.is_eos(tok) => {
                sampler.unrecord_token(tok);
                tracing::warn!(
                    req_id = prefill.job.req.id.0,
                    "suppressed premature bare EOS on token 1 of batched tool-enabled turn"
                );
                sampler.sample_logits_excluding_eos(&done.logits, &rt.tokenizer)
            }
            other => other,
        }
    };
    let first_tok = match first_tok_res {
        Ok(tok) => tok,
        Err(err) => {
            let tx = prefill.job.events_tx;
            drop(done.cache);
            drop(prefill.active_guard);
            drop(prefill.inflight_guard);
            let _ = tx.send(GenerationEvent::Error(err));
            return None;
        }
    };
    let first_tok_ms = t_first.elapsed().as_secs_f64() * 1_000.0;
    let ttft_ms = prefill.t_start.elapsed().as_secs_f64() * 1_000.0;

    let mut emitter = StreamEmitter::new(
        prefill.job.req.id,
        prefill.job.req.tools.clone(),
        prefill.job.req.reasoning_effort,
        &prefill.job.req.sampling.stop_sequences,
        prefill.job.req.cancel.clone(),
        prefill.job.events_tx.clone(),
    );
    let keep_going = emitter.push_token(&rt.tokenizer, first_tok);
    let stream_id = rt.next_stream_id;
    rt.next_stream_id = rt.next_stream_id.wrapping_add(1).max(1);
    let slot = ActiveSlot {
        stream_id,
        job: prefill.job,
        inflight_guard: prefill.inflight_guard,
        active_guard: prefill.active_guard,
        turn_had_media: prefill.turn_had_media,
        t_start: prefill.t_start,
        t_dec: Instant::now(),
        queue_wait_ms: prefill.queue_wait_ms,
        tokenize_ms: prefill.tokenize_ms,
        ssd_hydrate_ms: done.ssd_hydrate_ms,
        prefill_ms,
        first_tok_ms,
        ttft_ms,
        phys_before: prefill.phys_before,
        gpu_before: prefill.gpu_before,
        cache_summary,
        cache: done.cache,
        sampler,
        constrained: prefill.constrained,
        emitter,
        committed_tokens: prefill.flat_tokens,
        next_input_token: first_tok,
        max_tokens: prefill.max_tokens,
        mtp_stats: None,
        constrained_steps: 0,
        batch_steps: 0,
        did_empty_eos_recovery: false,
        exclude_eos_next_step: false,
        dflash_ring,
        accept_ema,
        pending_draft: Vec::new(),
    };

    if !keep_going || slot.remaining_tokens() == 0 {
        finalize_slot(rt, slot, false);
        return None;
    }
    Some(slot)
}

/// Samples one next token per active stream using a 3-tier zero-copy pipeline:
/// - Tier 0: Pure GPU `argmax_tokens[b]` for fast-greedy rows (`0` GPU pruner work).
/// - Tier 1: Single batched `logits_tail_pruned_per_row` call for all sampled/grammar rows.
/// - Tier 2: Single-row `backend.slice` fallback only for rows that overflow Tier 1 or fail
///   grammar exactness proof (never penalizing sibling rows).
pub(crate) fn sample_batch_rows(
    backend: &MlxBackend,
    tokenizer: &Qwen4Tokenizer,
    slots: &mut [ActiveSlot],
    out: &BatchDecodeOut,
) -> Result<Vec<TokenId>, EngineError> {
    let batch_size = slots.len();
    let vocab_len = tokenizer.vocab_size();
    let mut plans = Vec::with_capacity(batch_size);
    let mut cutoffs = Vec::with_capacity(batch_size);
    let mut top_ks = Vec::with_capacity(batch_size);
    let mut any_gpu_prune = false;

    for slot in slots.iter() {
        let plan = slot.batch_prune_plan(vocab_len);
        match plan {
            BatchPrunePlan::GpuPrune { cutoff, top_k } => {
                any_gpu_prune = true;
                cutoffs.push(cutoff);
                top_ks.push(top_k);
            }
            BatchPrunePlan::UseGpuArgmax | BatchPrunePlan::FullRowFallback => {
                cutoffs.push(-1.0);
                top_ks.push(0);
            }
        }
        plans.push(plan);
    }

    let mut pruned_rows = if any_gpu_prune {
        let logits = out.logits.as_ref().ok_or_else(|| {
            EngineError::Model(oxil_models::ModelError::InvalidShape(
                "missing batch logits for GPU tail pruning".into(),
            ))
        })?;
        Some(backend.logits_tail_pruned_per_row(logits, &cutoffs, &top_ks)?)
    } else {
        None
    };

    let mut results = Vec::with_capacity(batch_size);
    for (b, slot) in slots.iter_mut().enumerate() {
        // Defer `seen_tokens` recording for Phase A constrained slots until `preview_think_token`
        // accepts the token (preventing `RejectAndForceClose` from poisoning `presence_penalty`).
        let is_phase_a = slot
            .constrained
            .as_ref()
            .is_some_and(ConstrainedDecoder::is_think_phase);
        let is_phase_b = slot
            .constrained
            .as_ref()
            .is_some_and(|d| !d.is_think_phase());
        let tok = match plans[b] {
            BatchPrunePlan::UseGpuArgmax => {
                let t = *out.argmax_tokens.get(b).ok_or_else(|| {
                    EngineError::Model(oxil_models::ModelError::InvalidShape(
                        "missing GPU argmax token for batch row".into(),
                    ))
                })?;
                if !is_phase_a && slot.sampler.params().has_presence_penalty() {
                    slot.sampler.record_external_token(t);
                }
                t
            }
            BatchPrunePlan::GpuPrune { cutoff, top_k } => {
                let row_opt = pruned_rows
                    .as_mut()
                    .and_then(|v| v.get_mut(b))
                    .and_then(Option::take);
                let tier1 = match (row_opt, is_phase_b) {
                    (Some(row), true) => slot.constrained.as_ref().and_then(|dec| {
                        dec.try_sample_from_pruned_row(
                            &row,
                            cutoff,
                            top_k,
                            &mut slot.sampler,
                            tokenizer,
                        )
                    }),
                    (Some(row), false) => slot
                        .sampler
                        .sample_from_pruned_row_opt_record(row, !is_phase_a),
                    (None, _) => None,
                };
                match tier1 {
                    Some(t) => t,
                    None => sample_single_row_tier2(
                        backend,
                        tokenizer,
                        slot,
                        out,
                        b,
                        is_phase_b,
                        !is_phase_a,
                    )?,
                }
            }
            BatchPrunePlan::FullRowFallback => {
                sample_single_row_tier2(backend, tokenizer, slot, out, b, is_phase_b, !is_phase_a)?
            }
        };
        results.push(tok);
    }
    Ok(results)
}

#[allow(clippy::too_many_arguments)]
fn sample_single_row_tier2(
    backend: &MlxBackend,
    tokenizer: &Qwen4Tokenizer,
    slot: &mut ActiveSlot,
    out: &BatchDecodeOut,
    row_idx: usize,
    is_phase_b: bool,
    record_seen: bool,
) -> Result<TokenId, EngineError> {
    let logits = out.logits.as_ref().ok_or_else(|| {
        EngineError::Model(oxil_models::ModelError::InvalidShape(
            "missing batch logits for Tier 2 row fallback".into(),
        ))
    })?;
    let shape = logits.shape();
    let row_i32 = i32::try_from(row_idx).map_err(|_| {
        EngineError::Model(oxil_models::ModelError::InvalidShape(
            "batch row index overflows i32".into(),
        ))
    })?;
    let vocab_i32 = i32::try_from(*shape.last().unwrap_or(&0)).map_err(|_| {
        EngineError::Model(oxil_models::ModelError::InvalidShape(
            "vocab overflows i32".into(),
        ))
    })?;
    let row_slice = if shape.len() == 2 {
        backend.slice(logits, &[row_i32, 0], &[row_i32 + 1, vocab_i32])?
    } else {
        backend.slice(logits, &[0, row_i32, 0], &[1, row_i32 + 1, vocab_i32])?
    };
    let mut vals = row_slice.to_vec_f32()?;
    if slot.exclude_eos_next_step {
        slot.exclude_eos_next_step = false;
        for &eos in tokenizer.eos_ids() {
            if let Some(v) = vals.get_mut(eos.0 as usize) {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    if is_phase_b && let Some(dec) = slot.constrained.as_ref() {
        return Ok(dec.sample_from_full_row(&vals, &mut slot.sampler, tokenizer));
    }
    Ok(slot
        .sampler
        .sample_from_slice_opt_record(&vals, record_seen))
}

/// Applies `sampled` to `slot` (including grammar Phase A/B transition without KV rollback) and
/// returns `true` if `slot` should remain active for the next decode step.
pub(crate) fn apply_sampled_token(
    tokenizer: &Qwen4Tokenizer,
    slot: &mut ActiveSlot,
    sampled: TokenId,
) -> bool {
    if let Some(ref mut dec) = slot.constrained {
        if dec.is_think_phase() {
            let emit_tok = match dec.preview_think_token(tokenizer, sampled) {
                ThinkStep::Allow | ThinkStep::TransitionClean => {
                    let _ = dec.advance_token(tokenizer, sampled);
                    sampled
                }
                ThinkStep::RejectAndForceClose => {
                    // `sampled` has NOT been fed into `slot.cache` yet, so substituting `</think>`
                    // requires zero KV/GDN rollback!
                    if let Some(close_tok) = tokenizer.think_close_id() {
                        let _ = dec.advance_token(tokenizer, close_tok);
                        close_tok
                    } else {
                        let _ = dec.advance_token(tokenizer, sampled);
                        sampled
                    }
                }
            };
            slot.sampler.record_external_token(emit_tok);
            slot.next_input_token = emit_tok;
            let keep = slot.emitter.push_token(tokenizer, emit_tok);
            return keep && slot.remaining_tokens() > 0;
        }
        slot.constrained_steps += 1;
        let _ = dec.advance_token(tokenizer, sampled);
        slot.next_input_token = sampled;
        let keep = slot.emitter.push_token(tokenizer, sampled);
        return keep && slot.remaining_tokens() > 0;
    }

    if !slot.job.req.tools.is_empty()
        && tokenizer.is_eos(sampled)
        && !slot.emitter.has_visible_output_or_tool()
        && !slot.did_empty_eos_recovery
        && slot.remaining_tokens() > 1
    {
        slot.did_empty_eos_recovery = true;
        slot.sampler.unrecord_token(sampled);
        let bridge = if slot.emitter.is_in_think() {
            tokenizer.think_close_id()
        } else {
            tokenizer.encode_segment("\n", false).first().copied()
        };
        if let Some(emit_tok) = bridge {
            slot.exclude_eos_next_step = true;
            tracing::warn!(
                req_id = slot.job.req.id.0,
                was_in_think = slot.emitter.is_in_think(),
                "recovered from premature empty EOS on batched tool-enabled turn"
            );
            slot.sampler.record_external_token(emit_tok);
            slot.next_input_token = emit_tok;
            let keep = slot.emitter.push_token(tokenizer, emit_tok);
            return keep && slot.remaining_tokens() > 0;
        }
    }

    slot.next_input_token = sampled;
    let keep = slot.emitter.push_token(tokenizer, sampled);
    keep && slot.remaining_tokens() > 0
}

/// Flushes `slot`, records structured telemetry, releases its active/inflight guards, and emits the
/// terminal `Finished` or `Error(Cancelled)` event.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn finalize_slot(rt: &mut WorkerRuntime, mut slot: ActiveSlot, force_cancel: bool) {
    let decode_secs = slot.t_dec.elapsed().as_secs_f64();
    let cancelled = force_cancel || slot.job.req.cancel.is_cancelled();
    if !cancelled {
        slot.emitter.flush();
    }
    let live_kv_bytes = slot.cache.kv_nbytes();
    let live_indexer_bytes = slot.cache.indexer_nbytes();
    oxil_models::Qwen4MoeModel::clear_direct_batch_residency();
    let df_ok = slot.constrained_steps == 0 && !slot.did_empty_eos_recovery;
    if !slot.cache_summary.parked_hot
        && crate::hot_prefill::save_batched_hot_session(
            rt,
            slot.cache,
            slot.dflash_ring,
            slot.committed_tokens,
            cancelled,
            df_ok,
        )
    {
        slot.cache_summary.hot_checkpoints = rt.hot_pool.last_active_checkpoints();
    }

    let finish_reason = slot
        .emitter
        .finish_reason
        .take()
        .unwrap_or(FinishReason::Length);
    if !cancelled
        && !slot.job.req.tools.is_empty()
        && slot.emitter.completion_tokens > 0
        && !slot.emitter.has_visible_output_or_tool()
    {
        tracing::warn!(
            req_id = slot.job.req.id.0,
            completion_tokens = slot.emitter.completion_tokens,
            think_chars = slot.emitter.think_chars,
            finish_reason = ?finish_reason,
            "batched tool-enabled turn finished with empty visible content and zero tool calls"
        );
    }
    let (mem_after, phys_after) = (
        rt.backend.memory_stats(),
        current_phys_footprint().as_bytes(),
    );
    rt.gpu_active_bytes
        .store(mem_after.active.as_bytes(), Ordering::Relaxed);
    slot.cache_summary.ssd_total_bytes = rt.store.ssd_bytes_approx();

    let timings = PhaseTimings {
        queue_wait_ms: slot.queue_wait_ms,
        tokenize_ms: slot.tokenize_ms,
        ssd_hydrate_ms: slot.ssd_hydrate_ms,
        prefill_ms: slot.prefill_ms,
        first_tok_ms: slot.first_tok_ms,
        ttft_ms: slot.ttft_ms,
        materialize_ms: 0.0,
        decode_secs,
        total_ms: slot.t_start.elapsed().as_secs_f64() * 1_000.0,
    };
    let mem = MemorySnapshot {
        phys_before: slot.phys_before,
        phys_after,
        gpu_active_before: slot.gpu_before,
        gpu_active_after: mem_after.active.as_bytes(),
        gpu_peak: mem_after.peak.as_bytes(),
        live_kv_bytes,
        live_indexer_bytes,
        hypic_ram_bytes: rt.store.total_bytes(),
    };
    let out = OutputSummary {
        completion_tokens: slot.emitter.completion_tokens,
        think_chars: slot.emitter.think_chars,
        content_chars: slot.emitter.content_chars,
        tool_calls_out: &slot.emitter.tool_names,
        mtp_stats: slot.mtp_stats.as_ref(),
        constrained_steps: slot.constrained_steps,
        finish_reason: &finish_reason,
        cancelled,
    };
    rt.telemetry.record(
        &slot.job.req,
        slot.max_tokens,
        slot.cache_summary,
        timings,
        mem,
        &out,
    );

    let req_id = slot.job.req.id;
    let tx = slot.job.events_tx;
    let finished_ev = TelemetrySink::build_finished_event(
        slot.cache_summary,
        slot.ttft_ms,
        decode_secs,
        slot.emitter.completion_tokens,
        slot.mtp_stats.as_ref(),
        finish_reason,
    );
    drop(slot.active_guard);
    drop(slot.inflight_guard);

    if cancelled {
        let _ = tx.send(GenerationEvent::Error(EngineError::Cancelled(req_id)));
    } else {
        let _ = tx.send(finished_ev);
    }
}
