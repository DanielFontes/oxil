//! Zero-regression `B == 1` speculative fast path (`HotSession`, `DFlash2 L=8/16`, `SAM`, `MTP`,
//! `HYPIC`) with cooperative mid-decode promotion into continuous batching when a second request
//! arrives.

use std::sync::atomic::Ordering;
use std::time::Instant;

use oxil_backend::ComputeBackend;
use oxil_models::{apply_preserve_thinking, collect_message_media};

use crate::batch_slot::ActiveSlot;
use crate::decode_dispatch::{run_constrained_decode_loop_yieldable, run_decode_loop_yieldable};
use crate::emitter::StreamEmitter;
use crate::grammar::{ConstrainedDecoder, ThinkStep};
use crate::hot_prefill::{run_adaptive_prefill, save_hot_session};
use crate::media_cache::{prepare_multimodal_inputs, run_multimodal_prefill};
use crate::memory::{MemoryPressureLevel, current_phys_footprint};
use crate::reclaim::{
    evaluate_reclaim_pressure, evict_vision_if_tight_after_encode, finish_turn_housekeeping,
    reclaim_memory,
};
use crate::runtime::WorkerRuntime;
use crate::sampler::TokenSampler;
use crate::telemetry::{CacheSummary, MemorySnapshot, OutputSummary, PhaseTimings, TelemetrySink};
use crate::types::{EngineError, FinishReason};
use crate::worker::{ActiveGuard, InflightGuard, WorkerJob};

/// Outcome of executing a solo `B == 1` turn.
pub(crate) enum SingleTurnResult {
    /// Request completed normally on the `B == 1` speculative + `HotSession` path.
    Completed,
    /// A concurrent request arrived while tokens remained; promote this live stream into batching.
    Promoted(Box<ActiveSlot>),
}

struct TransientResidencyGuard;

impl Drop for TransientResidencyGuard {
    fn drop(&mut self) {
        oxil_backend::oxil_metal::clear_transient_residency();
    }
}

/// Runs a solo `B == 1` turn with full `HotSession` + `DFlash2`/`SAM`/`MTP` acceleration.
///
/// If a second request arrives while tokens remain and `rt.max_batch_size > 1`, yields cleanly
/// after committing the current verified step and returns [`SingleTurnResult::Promoted`].
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(crate) fn run_single_turn(
    rt: &mut WorkerRuntime,
    mut job: Box<WorkerJob>,
    inflight_guard: InflightGuard,
    active_guard: ActiveGuard,
) -> Result<
    SingleTurnResult,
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

    let mut constrained = match job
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

    rt.backend.reset_peak_memory();
    let (phys_before, gpu_before) = (
        current_phys_footprint().as_bytes(),
        rt.backend.memory_stats().active.as_bytes(),
    );

    let t_tok = Instant::now();
    let stripped_messages =
        (!job.req.preserve_thinking).then(|| apply_preserve_thinking(&job.req.messages, false));
    let effective_messages = stripped_messages.as_deref().unwrap_or(&job.req.messages);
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

    let t_pre = Instant::now();
    let prefill_res = match mm_prep.as_ref() {
        Some(prep) => run_multimodal_prefill(
            &rt.backend,
            &rt.model,
            rt.mtp.as_ref(),
            rt.dflash.as_ref(),
            &rt.cache_namespace,
            rt.kv_mode,
            &mut rt.store,
            &mut rt.hot_pool,
            prep,
            max_tokens,
        ),
        None => run_adaptive_prefill(
            &rt.backend,
            &rt.model,
            rt.mtp.as_ref(),
            rt.dflash.as_ref(),
            &rt.cache_namespace,
            rt.kv_mode,
            &mut rt.store,
            &mut rt.hot_pool,
            &chunks,
            &flat_tokens,
            max_tokens,
            &rt.memory_guard,
            &rt.gpu_active_bytes,
            rt.base_gpu_bytes,
        ),
    };
    let mut prefill = match prefill_res {
        Ok(p) => p,
        Err(e) => return Err((e, job, inflight_guard, active_guard, turn_had_media)),
    };
    let _transient_res_guard = TransientResidencyGuard;
    let (prefill_ms, ssd_hydrate_ms) = (
        t_pre.elapsed().as_secs_f64() * 1_000.0,
        prefill.ssd_hydrate_ms,
    );
    let mut cache_summary = CacheSummary::from_prefill(&prefill, prompt_tokens, 0, 0);
    let prefill_snap = prefill.snapshot();
    let mut committed_tokens = flat_tokens.clone();

    let t_first = Instant::now();
    let mut sampler = TokenSampler::new(job.req.sampling.clone());
    let first_tok_res = if let Some(ref mut dec) = constrained {
        dec.sample_next_token(&rt.backend, &prefill.logits, &mut sampler, &rt.tokenizer)
            .inspect(|&tok| {
                let _ = dec.advance_token(&rt.tokenizer, tok);
            })
    } else {
        let cand_tok = sampler.sample_logits(&rt.backend, &prefill.logits);
        match cand_tok {
            Ok(tok) if !job.req.tools.is_empty() && rt.tokenizer.is_eos(tok) => {
                sampler.unrecord_token(tok);
                tracing::warn!(
                    req_id = job.req.id.0,
                    "suppressed premature bare EOS on token 1 of tool-enabled turn"
                );
                sampler.sample_logits_excluding_eos(&prefill.logits, &rt.tokenizer)
            }
            other => other,
        }
    };
    let first_tok = match first_tok_res {
        Ok(tok) => tok,
        Err(e) => return Err((e, job, inflight_guard, active_guard, turn_had_media)),
    };
    let (first_tok_ms, ttft_ms) = (
        t_first.elapsed().as_secs_f64() * 1_000.0,
        t_start.elapsed().as_secs_f64() * 1_000.0,
    );

    let mut emitter = StreamEmitter::new(
        job.req.id,
        job.req.tools.clone(),
        job.req.reasoning_effort,
        &job.req.sampling.stop_sequences,
        job.req.cancel.clone(),
        job.events_tx.clone(),
    );
    let keep_going = emitter.push_token(&rt.tokenizer, first_tok);
    let remaining = max_tokens.saturating_sub(1);
    let t_dec = Instant::now();
    let can_batch = rt.max_batch_size > 1;
    let has_pending_now = || can_batch && rt.pending_chats.load(Ordering::Acquire) > 0;

    // Immediate promotion if concurrent arrivals queued while this request was prefilling.
    if keep_going && remaining > 0 && has_pending_now() {
        oxil_backend::oxil_metal::clear_transient_residency();
        drop(prefill.mtp_state);
        let dflash_ring = crate::batch_spec::sync_or_init_dflash_ring(
            rt.dflash.as_ref(),
            prefill.dflash_ring,
            committed_tokens.len(),
        );
        drop(prefill_snap);
        drop(prefill.prior_checkpoints);
        let stream_id = rt.next_stream_id;
        rt.next_stream_id = rt.next_stream_id.wrapping_add(1).max(1);
        return Ok(SingleTurnResult::Promoted(Box::new(ActiveSlot {
            stream_id,
            job,
            inflight_guard,
            active_guard,
            turn_had_media,
            t_start,
            t_dec,
            queue_wait_ms,
            tokenize_ms,
            ssd_hydrate_ms,
            prefill_ms,
            first_tok_ms,
            ttft_ms,
            phys_before,
            gpu_before,
            cache_summary,
            cache: prefill.cache,
            sampler,
            constrained,
            emitter,
            committed_tokens,
            next_input_token: first_tok,
            max_tokens,
            mtp_stats: None,
            constrained_steps: 0,
            batch_steps: 0,
            did_empty_eos_recovery: false,
            exclude_eos_next_step: false,
            dflash_ring,
            accept_ema: 3.0,
            pending_draft: Vec::new(),
        })));
    }

    let mut constrained_steps = 0usize;
    let mut recovery_desynced = false;
    let mut promoted_next_tok: Option<oxil_backend::TokenId> = None;
    let mtp_stats = if let Some(ref mut dec) = constrained {
        let mut handoff_tok = first_tok;
        let mut force_close_think = false;
        let mut phase_a_yielded = false;
        let phase_a_stats = if keep_going && remaining > 0 && dec.is_think_phase() {
            let mut phase_a_emitted = Vec::new();
            let outcome = match run_decode_loop_yieldable(
                &rt.backend,
                &rt.model,
                rt.dflash.as_ref(),
                prefill.dflash_ring.as_mut(),
                rt.mtp.as_ref(),
                prefill.mtp_state.as_mut(),
                &mut prefill.cache,
                &job.req.sampling,
                &mut sampler,
                first_tok,
                Some(prefill.last_hidden),
                remaining,
                &mut committed_tokens,
                |tok| match dec.preview_think_token(&rt.tokenizer, tok) {
                    ThinkStep::Allow => {
                        let keep = emitter.push_token(&rt.tokenizer, tok);
                        if !keep {
                            return false;
                        }
                        phase_a_emitted.push(tok);
                        let _ = dec.advance_token(&rt.tokenizer, tok);
                        true
                    }
                    ThinkStep::TransitionClean => {
                        let keep = emitter.push_token(&rt.tokenizer, tok);
                        if !keep {
                            return false;
                        }
                        phase_a_emitted.push(tok);
                        let _ = dec.advance_token(&rt.tokenizer, tok);
                        handoff_tok = tok;
                        false
                    }
                    ThinkStep::RejectAndForceClose => {
                        force_close_think = true;
                        false
                    }
                },
                || job.req.cancel.is_cancelled(),
                has_pending_now,
            ) {
                Ok(o) => o,
                Err(e) => return Err((e, job, inflight_guard, active_guard, turn_had_media)),
            };
            for tok in phase_a_emitted {
                sampler.record_external_token(tok);
            }
            if let Some(s) = outcome.prng_state {
                sampler.set_rng_state(s);
            }
            if outcome.yielded && max_tokens > emitter.completion_tokens {
                phase_a_yielded = true;
                promoted_next_tok = Some(outcome.next_input_token);
            }
            outcome.stats
        } else {
            None
        };
        if !phase_a_yielded {
            if force_close_think
                && keep_going
                && !job.req.cancel.is_cancelled()
                && emitter.finish_reason.is_none()
                && dec.is_think_phase()
                && max_tokens > emitter.completion_tokens
                && let Some(close_tok) = rt.tokenizer.think_close_id()
                && emitter.push_token(&rt.tokenizer, close_tok)
            {
                let _ = dec.advance_token(&rt.tokenizer, close_tok);
                sampler.record_external_token(close_tok);
                handoff_tok = close_tok;
            }
            let remaining_b = max_tokens.saturating_sub(emitter.completion_tokens);
            if keep_going
                && !job.req.cancel.is_cancelled()
                && emitter.finish_reason.is_none()
                && !dec.is_think_phase()
                && remaining_b > 0
            {
                let (steps, next_tok, yielded_b) = match run_constrained_decode_loop_yieldable(
                    &rt.backend,
                    &rt.model,
                    &rt.tokenizer,
                    &mut prefill.cache,
                    &mut sampler,
                    dec,
                    handoff_tok,
                    remaining_b,
                    &mut committed_tokens,
                    &mut emitter,
                    || job.req.cancel.is_cancelled(),
                    has_pending_now,
                ) {
                    Ok(v) => v,
                    Err(e) => return Err((e, job, inflight_guard, active_guard, turn_had_media)),
                };
                constrained_steps = steps;
                if yielded_b && max_tokens > emitter.completion_tokens {
                    promoted_next_tok = Some(next_tok);
                }
            }
        }
        phase_a_stats
    } else if keep_going && remaining > 0 {
        let track_seen = job.req.sampling.has_presence_penalty();
        let has_tools = !job.req.tools.is_empty();
        let mut spec_emitted = Vec::new();
        let mut empty_eos_triggered = false;
        let mut think_loop_guard = crate::think_loop_guard::ThinkLoopGuard::new();
        let mut think_loop_triggered = false;
        let outcome = match run_decode_loop_yieldable(
            &rt.backend,
            &rt.model,
            rt.dflash.as_ref(),
            prefill.dflash_ring.as_mut(),
            rt.mtp.as_ref(),
            prefill.mtp_state.as_mut(),
            &mut prefill.cache,
            &job.req.sampling,
            &mut sampler,
            first_tok,
            Some(prefill.last_hidden),
            remaining,
            &mut committed_tokens,
            |tok| {
                if has_tools && rt.tokenizer.is_eos(tok) && !emitter.has_visible_output_or_tool() {
                    empty_eos_triggered = true;
                    return false;
                }
                let keep = emitter.push_token(&rt.tokenizer, tok);
                if keep && track_seen {
                    spec_emitted.push(tok);
                }
                if keep && think_loop_guard.observe(tok, emitter.is_in_think()) {
                    think_loop_triggered = true;
                    return false;
                }
                keep
            },
            || job.req.cancel.is_cancelled(),
            has_pending_now,
        ) {
            Ok(o) => o,
            Err(e) => return Err((e, job, inflight_guard, active_guard, turn_had_media)),
        };
        for tok in spec_emitted {
            sampler.record_external_token(tok);
        }
        if let Some(s) = outcome.prng_state {
            sampler.set_rng_state(s);
        }
        if outcome.yielded && max_tokens > emitter.completion_tokens {
            promoted_next_tok = Some(outcome.next_input_token);
        } else if (empty_eos_triggered || think_loop_triggered)
            && !job.req.cancel.is_cancelled()
            && emitter.finish_reason.is_none()
            && max_tokens > emitter.completion_tokens + 1
        {
            let was_in_think = emitter.is_in_think();
            let bridge_tok = if was_in_think {
                rt.tokenizer.think_close_id()
            } else {
                rt.tokenizer.encode_segment("\n", false).first().copied()
            };
            if let Some(bridge) = bridge_tok
                && emitter.push_token(&rt.tokenizer, bridge)
            {
                recovery_desynced = true;
                sampler.record_external_token(bridge);
                tracing::warn!(
                    req_id = job.req.id.0,
                    was_in_think,
                    think_loop_triggered,
                    completion_tokens = emitter.completion_tokens,
                    "recovered from premature empty EOS or <think> repetition loop"
                );
                if max_tokens > emitter.completion_tokens {
                    let bridge_seq = if think_loop_triggered
                        && committed_tokens.last() != Some(&outcome.next_input_token)
                    {
                        vec![outcome.next_input_token, bridge]
                    } else {
                        vec![bridge]
                    };
                    let rec_logits =
                        match rt
                            .model
                            .forward(&rt.backend, &bridge_seq, &mut prefill.cache)
                        {
                            Ok(l) => l,
                            Err(e) => {
                                return Err((
                                    e.into(),
                                    job,
                                    inflight_guard,
                                    active_guard,
                                    turn_had_media,
                                ));
                            }
                        };
                    committed_tokens.extend_from_slice(&bridge_seq);
                    let rec_tok =
                        match sampler.sample_logits_excluding_eos(&rec_logits, &rt.tokenizer) {
                            Ok(t) => t,
                            Err(e) => {
                                return Err((e, job, inflight_guard, active_guard, turn_had_media));
                            }
                        };
                    let rec_keep = emitter.push_token(&rt.tokenizer, rec_tok);
                    let rem_after = max_tokens.saturating_sub(emitter.completion_tokens);
                    if rec_keep && rem_after > 0 {
                        let rec_out = match run_decode_loop_yieldable(
                            &rt.backend,
                            &rt.model,
                            None,
                            None,
                            None,
                            None,
                            &mut prefill.cache,
                            &job.req.sampling,
                            &mut sampler,
                            rec_tok,
                            None,
                            rem_after,
                            &mut committed_tokens,
                            |tok| emitter.push_token(&rt.tokenizer, tok),
                            || job.req.cancel.is_cancelled(),
                            has_pending_now,
                        ) {
                            Ok(o) => o,
                            Err(e) => {
                                return Err((e, job, inflight_guard, active_guard, turn_had_media));
                            }
                        };
                        if rec_out.yielded && max_tokens > emitter.completion_tokens {
                            promoted_next_tok = Some(rec_out.next_input_token);
                        }
                    }
                }
            } else if emitter.finish_reason.is_none() {
                emitter.finish_reason = Some(FinishReason::Stop);
            }
        } else if empty_eos_triggered && emitter.finish_reason.is_none() {
            emitter.finish_reason = Some(FinishReason::Stop);
        }
        outcome.stats
    } else {
        None
    };

    if let Some(next_tok) = promoted_next_tok {
        oxil_backend::oxil_metal::clear_transient_residency();
        drop(prefill.mtp_state);
        let keep_ring = if constrained_steps == 0 && !recovery_desynced {
            prefill.dflash_ring
        } else {
            drop(prefill.dflash_ring);
            None
        };
        let dflash_ring = crate::batch_spec::sync_or_init_dflash_ring(
            rt.dflash.as_ref(),
            keep_ring,
            committed_tokens.len(),
        );
        drop(prefill_snap);
        drop(prefill.prior_checkpoints);
        let stream_id = rt.next_stream_id;
        rt.next_stream_id = rt.next_stream_id.wrapping_add(1).max(1);
        return Ok(SingleTurnResult::Promoted(Box::new(ActiveSlot {
            stream_id,
            job,
            inflight_guard,
            active_guard,
            turn_had_media,
            t_start,
            t_dec,
            queue_wait_ms,
            tokenize_ms,
            ssd_hydrate_ms,
            prefill_ms,
            first_tok_ms,
            ttft_ms,
            phys_before,
            gpu_before,
            cache_summary,
            cache: prefill.cache,
            sampler,
            constrained,
            emitter,
            committed_tokens,
            next_input_token: next_tok,
            max_tokens,
            mtp_stats,
            constrained_steps,
            batch_steps: 0,
            did_empty_eos_recovery: recovery_desynced,
            exclude_eos_next_step: false,
            dflash_ring,
            accept_ema: 3.0,
            pending_draft: Vec::new(),
        })));
    }

    let (decode_secs, cancelled) = (t_dec.elapsed().as_secs_f64(), job.req.cancel.is_cancelled());
    if !cancelled {
        emitter.flush();
    }
    let (live_kv_bytes, live_indexer_bytes) =
        (prefill.cache.kv_nbytes(), prefill.cache.indexer_nbytes());
    cache_summary.ssd_total_bytes = rt.store.ssd_bytes_approx();

    let t_mat = Instant::now();
    // Clear Metal 4 transient residency sets BEFORE `save_hot_session` moves or drops KV/ring
    // buffers so MLX never frees or recycles allocations while still committed in a residency set.
    oxil_backend::oxil_metal::clear_transient_residency();
    let draft_desynced = (constrained_steps > 0 || recovery_desynced || mtp_stats.is_none())
        && (prefill.mtp_state.is_some() || prefill.dflash_ring.is_some())
        && committed_tokens.len() > flat_tokens.len();
    if let Err(e) = save_hot_session(
        &rt.backend,
        &mut rt.hot_pool,
        prefill.preserve_existing_hot,
        prefill.cache,
        prefill.mtp_state,
        prefill.dflash_ring,
        prefill.prior_checkpoints,
        committed_tokens,
        flat_tokens,
        prefill_snap,
        cancelled || draft_desynced,
    ) {
        return Err((e, job, inflight_guard, active_guard, turn_had_media));
    }
    rt.backend.clear_cache();
    let materialize_ms = t_mat.elapsed().as_secs_f64() * 1_000.0;
    cache_summary.hot_checkpoints = rt.hot_pool.last_active_checkpoints();

    let finish_reason = emitter.finish_reason.take().unwrap_or(FinishReason::Length);
    if !cancelled
        && !job.req.tools.is_empty()
        && emitter.completion_tokens > 0
        && !emitter.has_visible_output_or_tool()
    {
        tracing::warn!(
            req_id = job.req.id.0,
            completion_tokens = emitter.completion_tokens,
            think_chars = emitter.think_chars,
            finish_reason = ?finish_reason,
            "tool-enabled turn finished with empty visible content and zero tool calls"
        );
    }
    let (mem_after, phys_after) = (
        rt.backend.memory_stats(),
        current_phys_footprint().as_bytes(),
    );
    let timings = PhaseTimings {
        queue_wait_ms,
        tokenize_ms,
        ssd_hydrate_ms,
        prefill_ms,
        first_tok_ms,
        ttft_ms,
        materialize_ms,
        decode_secs,
        total_ms: t_start.elapsed().as_secs_f64() * 1_000.0,
    };
    let mem = MemorySnapshot {
        phys_before,
        phys_after,
        gpu_active_before: gpu_before,
        gpu_active_after: mem_after.active.as_bytes(),
        gpu_peak: mem_after.peak.as_bytes(),
        live_kv_bytes,
        live_indexer_bytes,
        hypic_ram_bytes: rt.store.total_bytes(),
    };
    let out = OutputSummary {
        completion_tokens: emitter.completion_tokens,
        think_chars: emitter.think_chars,
        content_chars: emitter.content_chars,
        tool_calls_out: &emitter.tool_names,
        mtp_stats: mtp_stats.as_ref(),
        constrained_steps,
        finish_reason: &finish_reason,
        cancelled,
    };
    rt.telemetry
        .record(&job.req, max_tokens, cache_summary, timings, mem, &out);
    if cancelled {
        let id = job.req.id;
        return Err((
            EngineError::Cancelled(id),
            job,
            inflight_guard,
            active_guard,
            turn_had_media,
        ));
    }

    let finished_ev = TelemetrySink::build_finished_event(
        cache_summary,
        ttft_ms,
        decode_secs,
        emitter.completion_tokens,
        mtp_stats.as_ref(),
        finish_reason,
    );
    finish_turn_housekeeping(rt, turn_had_media, true);
    drop(active_guard);
    drop(inflight_guard);
    let _ = job.events_tx.send(finished_ev);
    Ok(SingleTurnResult::Completed)
}
