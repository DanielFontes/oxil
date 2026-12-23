//! Batched multi-lane speculative decode (`B = 2..32`, `sum(L_b) <= 32`) and zero-readback GPU
//! exact sampling orchestration for `Qwen4` inside `BatchScheduler`.

use std::time::Instant;

use oxil_backend::TokenId;
use oxil_backend::oxil_metal::ffi_sampling::{
    GpuSampleRowDescFfi, NO_INDEX, ROW_FLAG_HAS_ANCESTORS, ROW_FLAG_HAS_PENALTY,
    ROW_FLAG_SPEC_VERIFY,
};
use oxil_models::{
    BatchSpecLaneBudgetInput, DFlash2DraftModel, DFlashBatchLaneRequest, DFlashKvRing,
    MtpDecodeStats, Qwen4BatchCommitLaneInput, Qwen4BatchSpecLaneInput, Qwen4Cache, Qwen4Tokenizer,
    plan_qwen4_batch_spec_lens,
};

use crate::batch_slot::{ActiveSlot, apply_sampled_token, finalize_slot};
use crate::grammar::{ConstrainedDecoder, ThinkStep};
use crate::runtime::WorkerRuntime;
use crate::types::EngineError;

const EMA_ALPHA: f32 = 0.25;

/// Deterministic `SplitMix64` uniform step matching `oxil_models::SplitMix64::next_f32`.
#[inline]
pub(crate) fn splitmix_next_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    #[allow(clippy::cast_precision_loss)]
    {
        ((z >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

/// Preserves a live [`DFlashKvRing`] across Solo `<->` Batch transitions, synchronizing `seq_pos`
/// cleanly with `committed_len` without dropping warm context when already aligned.
pub(crate) fn sync_or_init_dflash_ring(
    dflash: Option<&DFlash2DraftModel>,
    ring: Option<DFlashKvRing>,
    committed_len: usize,
) -> Option<DFlashKvRing> {
    Some(take_synced_dflash_ring(dflash?, ring, committed_len))
}

/// Returns a `DFlashKvRing` aligned to `committed_len`, reusing `ring` when `seq_pos <= committed_len`.
pub(crate) fn take_synced_dflash_ring(
    df: &DFlash2DraftModel,
    ring: Option<DFlashKvRing>,
    committed_len: usize,
) -> DFlashKvRing {
    match ring {
        Some(r) if r.seq_pos() == committed_len => r,
        Some(mut r) if r.seq_pos() < committed_len => {
            r.advance_skipped_prefix(committed_len - r.seq_pos());
            r
        }
        _ => {
            let mut r = df.new_ring();
            r.advance_skipped_prefix(committed_len);
            r
        }
    }
}

impl ActiveSlot {
    /// Returns `true` when this slot is in Phase B grammar decoding (requires full-vocab mask).
    pub(crate) fn is_phase_b_constrained(&self) -> bool {
        self.constrained
            .as_ref()
            .is_some_and(|d| !d.is_think_phase())
    }

    /// Returns `true` when this slot can participate in `L_b > 1` batched speculative verify.
    pub(crate) fn is_batch_spec_eligible(&self) -> bool {
        self.dflash_ring.is_some()
            && !self.is_phase_b_constrained()
            && !self.exclude_eos_next_step
            && self.remaining_tokens() > 1
    }

    /// Updates exponential moving average of accepted draft tokens (`alpha = 0.25`).
    pub(crate) fn update_accept_ema(&mut self, accepted_plus_one: usize) {
        #[allow(clippy::cast_precision_loss)]
        let obs = accepted_plus_one as f32;
        self.accept_ema = (1.0 - EMA_ALPHA) * self.accept_ema + EMA_ALPHA * obs;
    }

    /// Accumulates per-slot batched speculative telemetry for `/health` and `Finished` events.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_batch_spec_stats(
        &mut self,
        proposed_drafts: usize,
        accepted_drafts: usize,
        emitted_tokens: usize,
        verify_ms: f64,
        draft_ms: f64,
        commit_ms: f64,
        block_size: usize,
    ) {
        let s = self.mtp_stats.get_or_insert_with(|| MtpDecodeStats {
            draft_k: block_size.saturating_sub(1),
            verify_steps: 0,
            generated_tokens: 0,
            proposed_drafts: 0,
            accepted_drafts: 0,
            acceptance_rate: 0.0,
            mean_tokens_per_step: 1.0,
            decode_ms: 0.0,
            draft_ms: 0.0,
            verify_ms: 0.0,
            commit_ms: 0.0,
            decode_tok_s: 0.0,
        });
        s.draft_k = s.draft_k.max(block_size.saturating_sub(1));
        s.verify_steps += 1;
        s.generated_tokens += emitted_tokens;
        s.proposed_drafts += proposed_drafts;
        s.accepted_drafts += accepted_drafts;
        s.verify_ms += verify_ms;
        s.draft_ms += draft_ms;
        s.commit_ms += commit_ms;
        s.decode_ms = self.t_dec.elapsed().as_secs_f64() * 1_000.0;
        #[allow(clippy::cast_precision_loss)]
        {
            s.acceptance_rate = if s.proposed_drafts > 0 {
                s.accepted_drafts as f64 / s.proposed_drafts as f64
            } else {
                0.0
            };
            s.mean_tokens_per_step = if s.verify_steps > 0 {
                s.generated_tokens as f64 / s.verify_steps as f64
            } else {
                1.0
            };
            s.decode_tok_s = if s.decode_ms > 0.1 {
                s.generated_tokens as f64 / (s.decode_ms / 1_000.0)
            } else {
                0.0
            };
        }
    }
}

/// Builds packed GPU `penalty_words` (`[num_pen_lanes * vocab]`) for lanes with `presence_penalty`.
fn build_penalty_table(slots: &[ActiveSlot], vocab: usize) -> (Vec<u32>, u32, Vec<u32>) {
    let mut lane_map = vec![NO_INDEX; slots.len()];
    let mut num_pen = 0usize;
    for (b, slot) in slots.iter().enumerate() {
        if slot.sampler.params().has_presence_penalty() {
            lane_map[b] = u32::try_from(num_pen).unwrap_or(NO_INDEX);
            num_pen += 1;
        }
    }
    if num_pen == 0 || vocab == 0 {
        return (Vec::new(), 0, lane_map);
    }
    let mut words = vec![0u32; num_pen * vocab];
    for (b, slot) in slots.iter().enumerate() {
        let lid = lane_map[b];
        if lid == NO_INDEX || slot.sampler.current_penalty() == 0.0 {
            continue;
        }
        let base = (lid as usize) * vocab;
        let gen_start = slot
            .cache_summary
            .prompt_tokens
            .min(slot.committed_tokens.len());
        for &tok in slot.committed_tokens[gen_start..]
            .iter()
            .chain(std::iter::once(&slot.next_input_token))
        {
            let tid = tok.0 as usize;
            if tid < vocab && slot.sampler.adjusted_logit(tok.0, 0.0, 1.0) != 0.0 {
                words[base + tid] = 1;
            }
        }
    }
    (words, u32::try_from(vocab).unwrap_or(0), lane_map)
}

fn build_exclude_eos(slot: &mut ActiveSlot, tokenizer: &Qwen4Tokenizer) -> [u32; 4] {
    let mut out = [NO_INDEX; 4];
    if slot.exclude_eos_next_step {
        slot.exclude_eos_next_step = false;
        for (dst, &eos) in out.iter_mut().zip(tokenizer.eos_ids().iter()) {
            *dst = eos.0;
        }
    }
    out
}

fn build_gpu_sample_row(
    slot: &mut ActiveSlot,
    lane_pen_id: u32,
    lane_row_first: u32,
    row_in_lane: usize,
    draft_child: Option<TokenId>,
    exclude_eos: [u32; 4],
) -> GpuSampleRowDescFfi {
    let p = slot.sampler.params();
    let temp = if p.is_greedy() { 0.0 } else { p.temperature };
    let top_p = if p.top_p.is_finite() && p.top_p > 0.0 {
        p.top_p.min(1.0)
    } else {
        1.0
    };
    let top_k = u32::try_from(p.top_k).unwrap_or(0);
    let has_pen = p.has_presence_penalty();
    let pres_pen = if has_pen { p.presence_penalty } else { 0.0 };

    let mut rng = slot.sampler.rng_state();
    let u_draw = if temp > 1e-5 {
        splitmix_next_f32(&mut rng)
    } else {
        0.0
    };
    let (u_accept, draft_child_id, mut row_flags) = match draft_child {
        Some(child) => (
            if temp > 1e-5 {
                splitmix_next_f32(&mut rng)
            } else {
                0.0
            },
            child.0,
            ROW_FLAG_SPEC_VERIFY,
        ),
        None => (0.0, NO_INDEX, 0u32),
    };
    slot.sampler.set_rng_state(rng);

    if has_pen {
        row_flags |= ROW_FLAG_HAS_PENALTY;
    }
    let ancestors_mask = if has_pen && row_in_lane > 0 {
        row_flags |= ROW_FLAG_HAS_ANCESTORS;
        ((1u32 << row_in_lane) - 1) << 1
    } else {
        0u32
    };

    GpuSampleRowDescFfi {
        temperature: temp,
        top_p,
        min_p: 0.0,
        top_k,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: pres_pen,
        u_draw,
        u_accept,
        draft_child_id,
        row_flags,
        lane_id: lane_pen_id,
        lane_row_first,
        ancestors_mask,
        mask_row_idx: NO_INDEX,
        exclude_eos,
    }
}

/// Runs lockstep `B = 1..32` Direct Metal decode with zero-readback GPU exact sampling (`0 B` logits).
/// Returns `Ok(false)` to gracefully fall back to `step_active_batch` for Phase B grammar slots.
pub(crate) fn try_step_batch_sampled_zero_readback(
    rt: &mut WorkerRuntime,
    active: &mut Vec<ActiveSlot>,
) -> Result<bool, EngineError> {
    if active.is_empty() || active.iter().any(ActiveSlot::is_phase_b_constrained) {
        let _ = oxil_backend::oxil_metal::qwen4_sync();
        return Ok(false);
    }
    let (pen_words, pen_stride, pen_map) = build_penalty_table(active, rt.tokenizer.vocab_size());
    let (mut sids, mut toks, mut rows) = (
        Vec::with_capacity(active.len()),
        Vec::with_capacity(active.len()),
        Vec::with_capacity(active.len()),
    );
    for (b, slot) in active.iter_mut().enumerate() {
        slot.pending_draft.clear();
        sids.push(slot.stream_id);
        toks.push(slot.next_input_token);
        let excl = build_exclude_eos(slot, &rt.tokenizer);
        rows.push(build_gpu_sample_row(
            slot,
            pen_map[b],
            u32::try_from(b).unwrap_or(0),
            0,
            None,
            excl,
        ));
    }
    let mut caches: Vec<&mut Qwen4Cache> = active.iter_mut().map(|s| &mut s.cache).collect();
    let Some(out) = rt.model.forward_batch_sampled_direct(
        &rt.backend,
        &sids,
        &toks,
        &mut caches,
        &rows,
        &pen_words,
        pen_stride,
        &[],
        0,
    )?
    else {
        return Ok(false);
    };
    drop(caches);

    for (b, (slot, &fed)) in active.iter_mut().zip(&toks).enumerate() {
        slot.committed_tokens.push(fed);
        slot.batch_steps += 1;
        if slot.batch_steps.is_multiple_of(64) {
            slot.cache.materialize_quest(&rt.backend)?;
        }
        let sampled = TokenId(out.tokens.get(b).copied().unwrap_or(0));
        let is_phase_a = slot
            .constrained
            .as_ref()
            .is_some_and(ConstrainedDecoder::is_think_phase);
        if !is_phase_a && slot.sampler.params().has_presence_penalty() {
            slot.sampler.record_external_token(sampled);
        }
    }
    for idx in (0..active.len()).rev() {
        let sampled = TokenId(out.tokens.get(idx).copied().unwrap_or(0));
        if !apply_sampled_token(&rt.tokenizer, &mut active[idx], sampled) {
            let slot = active.remove(idx);
            finalize_slot(rt, slot, false);
        }
    }
    Ok(true)
}

/// Per-token emission verdict returned by [`walk_lane_verified_chain`]'s callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EmitVerdict {
    Continue(TokenId),
    StopHere(TokenId, bool),
    RejectAndSubstitute(TokenId, bool),
}

/// Result of walking one lane's lossless Leviathan verification chain `[0..L_b)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChainWalkOutcome {
    pub(crate) commit_indices: Vec<usize>,
    pub(crate) emitted_tokens: Vec<TokenId>,
    pub(crate) accepted_drafts: usize,
    pub(crate) keep_going: bool,
    pub(crate) force_closed_think: bool,
}

/// Walks the verified linear chain `[draft_0, ..., draft_{L-1}]`, enforcing lossless Leviathan
/// acceptance, Phase A `<think>` guardrails, EOS, stop sequences, and `max_tokens` budget.
pub(crate) fn walk_lane_verified_chain<F>(
    draft_tokens: &[TokenId],
    row_tokens: &[TokenId],
    row_accepted: &[bool],
    mut on_emit: F,
) -> ChainWalkOutcome
where
    F: FnMut(TokenId) -> EmitVerdict,
{
    if draft_tokens.is_empty() {
        return ChainWalkOutcome {
            commit_indices: Vec::new(),
            emitted_tokens: Vec::new(),
            accepted_drafts: 0,
            keep_going: false,
            force_closed_think: false,
        };
    }
    let l = draft_tokens.len();
    let (mut commit_indices, mut emitted_tokens) = (Vec::with_capacity(l), Vec::with_capacity(l));
    commit_indices.push(0);
    let (mut accepted_drafts, mut keep_going, mut force_closed_think) = (0usize, true, false);
    for j in 0..l {
        let is_draft_edge = j + 1 < l && row_accepted.get(j).copied().unwrap_or(false);
        let cand = if is_draft_edge {
            draft_tokens[j + 1]
        } else {
            row_tokens.get(j).copied().unwrap_or(draft_tokens[0])
        };
        match on_emit(cand) {
            EmitVerdict::Continue(emitted) => {
                emitted_tokens.push(emitted);
                if is_draft_edge && emitted == draft_tokens[j + 1] {
                    accepted_drafts += 1;
                    commit_indices.push(j + 1);
                } else {
                    break;
                }
            }
            EmitVerdict::StopHere(emitted, alive) => {
                emitted_tokens.push(emitted);
                keep_going = alive;
                break;
            }
            EmitVerdict::RejectAndSubstitute(sub, alive) => {
                emitted_tokens.push(sub);
                keep_going = alive;
                force_closed_think = true;
                break;
            }
        }
    }
    ChainWalkOutcome {
        commit_indices,
        emitted_tokens,
        accepted_drafts,
        keep_going,
        force_closed_think,
    }
}

fn apply_chain_token(
    tokenizer: &Qwen4Tokenizer,
    slot: &mut ActiveSlot,
    cand: TokenId,
    is_draft_edge: bool,
) -> EmitVerdict {
    if let Some(ref mut dec) = slot.constrained
        && dec.is_think_phase()
    {
        return match dec.preview_think_token(tokenizer, cand) {
            ThinkStep::Allow => {
                let _ = dec.advance_token(tokenizer, cand);
                slot.sampler.record_external_token(cand);
                let keep = slot.emitter.push_token(tokenizer, cand);
                if keep && slot.remaining_tokens() > 0 {
                    EmitVerdict::Continue(cand)
                } else {
                    EmitVerdict::StopHere(cand, false)
                }
            }
            ThinkStep::TransitionClean => {
                let _ = dec.advance_token(tokenizer, cand);
                slot.sampler.record_external_token(cand);
                let keep = slot.emitter.push_token(tokenizer, cand);
                EmitVerdict::StopHere(cand, keep && slot.remaining_tokens() > 0)
            }
            ThinkStep::RejectAndForceClose => {
                let sub = tokenizer.think_close_id().unwrap_or(cand);
                let _ = dec.advance_token(tokenizer, sub);
                slot.sampler.record_external_token(sub);
                let keep = slot.emitter.push_token(tokenizer, sub);
                EmitVerdict::RejectAndSubstitute(sub, keep && slot.remaining_tokens() > 0)
            }
        };
    }
    if !slot.job.req.tools.is_empty()
        && tokenizer.is_eos(cand)
        && !slot.emitter.has_visible_output_or_tool()
        && !slot.did_empty_eos_recovery
        && slot.remaining_tokens() > 1
    {
        slot.did_empty_eos_recovery = true;
        let bridge = if slot.emitter.is_in_think() {
            tokenizer.think_close_id()
        } else {
            tokenizer.encode_segment("\n", false).first().copied()
        };
        if let Some(sub) = bridge {
            slot.exclude_eos_next_step = true;
            slot.sampler.record_external_token(sub);
            let keep = slot.emitter.push_token(tokenizer, sub);
            return EmitVerdict::RejectAndSubstitute(sub, keep && slot.remaining_tokens() > 0);
        }
    }
    if slot.sampler.params().has_presence_penalty() {
        slot.sampler.record_external_token(cand);
    }
    let keep = slot.emitter.push_token(tokenizer, cand);
    let alive = keep && slot.remaining_tokens() > 0;
    if alive && is_draft_edge {
        EmitVerdict::Continue(cand)
    } else {
        EmitVerdict::StopHere(cand, alive)
    }
}

/// Runs one batched multi-lane speculative step (`B = 2..32`, `sum(L_b) <= 32`) on Qwen4:
/// ragged target verify -> Leviathan walk -> async split commit -> batched `DFlash2` draft.
#[allow(clippy::too_many_lines)]
pub(crate) fn try_step_batch_speculative(
    rt: &mut WorkerRuntime,
    active: &mut Vec<ActiveSlot>,
) -> Result<bool, EngineError> {
    let Some(df) = rt.dflash.as_ref() else {
        return try_step_batch_sampled_zero_readback(rt, active);
    };
    if active.len() < 2 || active.iter().any(ActiveSlot::is_phase_b_constrained) {
        return try_step_batch_sampled_zero_readback(rt, active);
    }

    let budgets: Vec<BatchSpecLaneBudgetInput> = active
        .iter()
        .map(|s| BatchSpecLaneBudgetInput {
            eligible: s.is_batch_spec_eligible(),
            accept_ema: s.accept_ema,
            remaining_tokens: s.remaining_tokens(),
        })
        .collect();
    let planned_lens = plan_qwen4_batch_spec_lens(&budgets, df.config().block_size);
    if planned_lens.iter().all(|&l| l <= 1) {
        return try_step_batch_sampled_zero_readback(rt, active);
    }

    let b = active.len();
    let (mut lane_tokens, mut lane_parents) = (Vec::with_capacity(b), Vec::with_capacity(b));
    for (i, slot) in active.iter().enumerate() {
        let cap = planned_lens[i];
        let toks = if cap > 1
            && slot.pending_draft.len() >= 2
            && slot.pending_draft[0] == slot.next_input_token
        {
            slot.pending_draft[..slot.pending_draft.len().min(cap)].to_vec()
        } else {
            vec![slot.next_input_token]
        };
        let pars: Vec<i8> = (0..toks.len())
            .map(|j| {
                if j == 0 {
                    -1
                } else {
                    i8::try_from(j - 1).unwrap_or(0)
                }
            })
            .collect();
        lane_tokens.push(toks);
        lane_parents.push(pars);
    }

    let (pen_words, pen_stride, pen_map) = build_penalty_table(active, rt.tokenizer.vocab_size());
    let mut sample_rows = Vec::with_capacity(lane_tokens.iter().map(Vec::len).sum());
    let (mut row_offsets, mut row_cur) = (Vec::with_capacity(b), 0u32);
    for (i, slot) in active.iter_mut().enumerate() {
        row_offsets.push(row_cur as usize);
        let excl = build_exclude_eos(slot, &rt.tokenizer);
        let l = lane_tokens[i].len();
        for j in 0..l {
            let child = lane_tokens[i].get(j + 1).copied();
            sample_rows.push(build_gpu_sample_row(
                slot, pen_map[i], row_cur, j, child, excl,
            ));
        }
        row_cur += u32::try_from(l).unwrap_or(1);
    }

    let t_verify = Instant::now();
    let verify_state = {
        let mut lane_inputs: Vec<Qwen4BatchSpecLaneInput<'_>> = active
            .iter_mut()
            .enumerate()
            .map(|(i, slot)| Qwen4BatchSpecLaneInput {
                stream_id: slot.stream_id,
                tokens: &lane_tokens[i],
                parents: &lane_parents[i],
                cache: &mut slot.cache,
            })
            .collect();
        rt.model.forward_batch_spec_direct(
            &rt.backend,
            &mut lane_inputs,
            &df.config().target_layer_ids,
            df.tap_mode(),
            &sample_rows,
            &pen_words,
            pen_stride,
            &[],
            0,
        )?
    };
    let verify_ms = t_verify.elapsed().as_secs_f64() * 1_000.0;
    let Some(verify_state) = verify_state else {
        return try_step_batch_sampled_zero_readback(rt, active);
    };

    let (mut outcomes, mut committed_before, mut any_finished) =
        (Vec::with_capacity(b), Vec::with_capacity(b), false);
    for (i, slot) in active.iter_mut().enumerate() {
        committed_before.push(slot.committed_tokens.len());
        let (off, l) = (row_offsets[i], lane_tokens[i].len());
        let (row_toks, row_acc) = (
            &verify_state.tokens[off..off + l],
            &verify_state.accepted[off..off + l],
        );
        let mut step_idx = 0usize;
        let walk = walk_lane_verified_chain(&lane_tokens[i], row_toks, row_acc, |cand| {
            let is_edge = step_idx + 1 < l && row_acc[step_idx];
            step_idx += 1;
            apply_chain_token(&rt.tokenizer, slot, cand, is_edge)
        });
        for &ci in &walk.commit_indices {
            slot.committed_tokens.push(lane_tokens[i][ci]);
        }
        if let Some(&last_emitted) = walk.emitted_tokens.last() {
            slot.next_input_token = last_emitted;
        }
        if l > 1 {
            slot.update_accept_ema(walk.accepted_drafts + 1);
        }
        slot.pending_draft.clear();
        slot.batch_steps += 1;
        any_finished |= !walk.keep_going;
        outcomes.push(walk);
    }

    let next_budgets: Vec<BatchSpecLaneBudgetInput> = active
        .iter()
        .enumerate()
        .map(|(i, s)| BatchSpecLaneBudgetInput {
            eligible: outcomes[i].keep_going && s.is_batch_spec_eligible(),
            accept_ema: s.accept_ema,
            remaining_tokens: s.remaining_tokens(),
        })
        .collect();
    let next_lens = plan_qwen4_batch_spec_lens(&next_budgets, df.config().block_size);
    let want_dflash: Vec<bool> = active
        .iter()
        .enumerate()
        .map(|(i, s)| outcomes[i].keep_going && s.dflash_ring.is_some())
        .collect();
    let any_dflash = want_dflash.iter().any(|&w| w);

    let t_commit = Instant::now();
    let commit_res = {
        let commit_lanes: Vec<Qwen4BatchCommitLaneInput<'_>> = active
            .iter()
            .enumerate()
            .map(|(i, s)| Qwen4BatchCommitLaneInput {
                stream_id: s.stream_id,
                commit_indices: &outcomes[i].commit_indices,
                gather_taps: want_dflash[i],
            })
            .collect();
        let mut caches: Vec<&mut Qwen4Cache> = active.iter_mut().map(|s| &mut s.cache).collect();
        rt.model
            .commit_batch_spec_direct(verify_state, &mut caches, &commit_lanes, !any_dflash)?
    };
    let commit_ms = t_commit.elapsed().as_secs_f64() * 1_000.0;

    let mut draft_ms = 0.0;
    if any_dflash {
        let t_draft = Instant::now();
        let (mut df_indices, mut df_uniforms): (Vec<usize>, Vec<Vec<f32>>) =
            (Vec::new(), Vec::new());
        for (i, slot) in active.iter_mut().enumerate() {
            if !want_dflash[i] {
                continue;
            }
            let next_k = next_lens[i];
            let temp = if slot.sampler.params().is_greedy() {
                0.0
            } else {
                slot.sampler.params().temperature
            };
            let mut u = Vec::new();
            if next_k >= 2 && temp > 1e-5 {
                let mut rng = slot.sampler.rng_state();
                for _ in 0..(next_k - 1) {
                    u.push(splitmix_next_f32(&mut rng));
                }
                slot.sampler.set_rng_state(rng);
            }
            if let Some(ring) = slot.dflash_ring.as_mut() {
                let before = committed_before[i];
                if ring.seq_pos() < before {
                    ring.advance_skipped_prefix(before - ring.seq_pos());
                } else if ring.seq_pos() > before {
                    *ring = df.new_ring();
                    ring.advance_skipped_prefix(before);
                }
                let kept: Vec<TokenId> = outcomes[i]
                    .commit_indices
                    .iter()
                    .map(|&ci| lane_tokens[i][ci])
                    .collect();
                ring.observe_token_ids(&kept);
            }
            df_indices.push(i);
            df_uniforms.push(u);
        }
        let reqs: Vec<DFlashBatchLaneRequest<'_>> = df_indices
            .iter()
            .enumerate()
            .map(|(pos, &i)| {
                let s = &active[i];
                let next_k = next_lens[i];
                DFlashBatchLaneRequest {
                    stream_id: s.stream_id,
                    ctx_row_off: commit_res.lane_taps_row_off.get(i).copied().unwrap_or(0),
                    n_ctx: outcomes[i].commit_indices.len(),
                    anchor: (next_k >= 2).then_some(s.next_input_token),
                    block_size: if next_k >= 2 { next_k } else { 0 },
                    temperature: if s.sampler.params().is_greedy() {
                        0.0
                    } else {
                        s.sampler.params().temperature
                    },
                    uniforms: &df_uniforms[pos],
                }
            })
            .collect();
        let draft_res = {
            let mut rings: Vec<&mut DFlashKvRing> = active
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| want_dflash[*i])
                .filter_map(|(_, s)| s.dflash_ring.as_mut())
                .collect();
            if rings.len() == reqs.len() {
                df.propose_batch_direct(
                    &rt.model,
                    &rt.backend,
                    commit_res.taps_raw,
                    &reqs,
                    &mut rings,
                )
            } else {
                Ok(None)
            }
        };
        match draft_res {
            Ok(Some(blocks)) => {
                for (pos, blk_opt) in blocks.into_iter().enumerate() {
                    if let Some(blk) = blk_opt {
                        active[df_indices[pos]].pending_draft = blk.tokens;
                    }
                }
            }
            Ok(None) => {
                let _ = oxil_backend::oxil_metal::qwen4_sync();
            }
            Err(err) => {
                let _ = oxil_backend::oxil_metal::qwen4_sync();
                return Err(err.into());
            }
        }
        draft_ms = t_draft.elapsed().as_secs_f64() * 1_000.0;
    }

    let need_quest_sync = active
        .iter()
        .enumerate()
        .any(|(i, s)| outcomes[i].keep_going && s.batch_steps.is_multiple_of(64));
    if any_finished || need_quest_sync {
        let _ = oxil_backend::oxil_metal::qwen4_sync();
    }
    for (i, slot) in active.iter_mut().enumerate() {
        slot.record_batch_spec_stats(
            lane_tokens[i].len().saturating_sub(1),
            outcomes[i].accepted_drafts,
            outcomes[i].emitted_tokens.len(),
            verify_ms,
            draft_ms,
            commit_ms,
            lane_tokens[i].len(),
        );
        if outcomes[i].keep_going && slot.batch_steps.is_multiple_of(64) {
            slot.cache.materialize_quest(&rt.backend)?;
        }
    }
    for idx in (0..active.len()).rev() {
        if !outcomes[idx].keep_going {
            let slot = active.remove(idx);
            finalize_slot(rt, slot, false);
        }
    }
    Ok(true)
}

#[cfg(test)]
#[path = "batch_spec_tests.rs"]
mod tests;
