//! Prefill, NVMe `M5S1` hydration/recording, and lossless `MTP depth=3` / `L=1` decode
//! execution methods for [`Mistral5SessionManager`].

use std::time::Instant;

use oxil_kv::{
    M5ChunkMeta, M5ChunkRecord, M5S1_FLAG_HAS_GDP, M5S1_FLAG_HAS_HYPIC, M5S1_FLAG_HAS_MTP,
    SsdWriteConfig, SsdWritePolicy,
};

use crate::ModelError;
use crate::mistral5::batch::M5YieldableOutcome;
use crate::mistral5::chunking::{M5PromptChunk, split_m5_prompt_chunks};
use crate::mistral5::hot_pool::{
    M5CacheMode, M5GdpCheckpoint, M5HotSlot, M5PrefillReport, Mistral5SessionManager, get_slot_mut,
    metal_err,
};
use crate::mistral5::hypic::{
    HYPIC_M5_SEAM_TOKENS, HypicSpanOutcome, capture_gdp_probe_bytes, compute_anchor32_hash,
    execute_hypic_m5_span, plan_hypic_m5_stitches,
};

struct HypicRecordGuard<'a> {
    eng: &'a oxil_metal::mistral5::Mistral5MetalEngine,
    active: bool,
}

impl HypicRecordGuard<'_> {
    fn abort(&mut self) {
        if self.active {
            let _ = self.eng.hypic_abort_chunk();
            self.active = false;
        }
    }
}

impl Drop for HypicRecordGuard<'_> {
    fn drop(&mut self) {
        self.abort();
    }
}
use crate::mistral5::session_decode::DecodeSlotResult;
use crate::mistral5::vision::M5MultimodalPrompt;
use crate::mistral5::{Mistral5DecodeStats, Mistral5SampleParams};

struct PrefillOutcome {
    last_tok: u32,
    logits: Vec<f32>,
    recorded_chunks: usize,
    stitched_tokens: usize,
    drift_fallbacks: usize,
    last_seam_kv_early: f32,
    last_gdp_delta_s: f32,
    prefill_ms: f64,
    cancelled: bool,
}

impl Mistral5SessionManager {
    /// Executes a complete session-aware turn (`HotLive` / `HotEscRewind` / `HotFork` /
    /// `ParkedSide` / `SsdPrefixRestore` / `Cold`) with chunk-aligned NVMe recording and
    /// lossless `MTP depth=3` (or `L=1`) speculative decode.
    pub fn generate_session<F, C>(
        &self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        sample: Mistral5SampleParams,
        on_token: F,
        is_cancelled: C,
    ) -> Result<(Vec<u32>, Mistral5DecodeStats, M5PrefillReport), ModelError>
    where
        F: FnMut(u32) -> bool,
        C: Fn() -> bool,
    {
        self.generate_session_multimodal(
            prompt_tokens,
            None,
            max_tokens,
            sample,
            on_token,
            is_cancelled,
        )
    }

    /// Executes a multimodal or text-only session turn, injecting visual BF16 embeddings via
    /// `forward_mm` for any `[IMG]` spans while keeping `HotLive` Turn-2 cache hits collision-free.
    pub fn generate_session_multimodal<F, C>(
        &self,
        prompt_tokens: &[u32],
        mm: Option<M5MultimodalPrompt<'_>>,
        max_tokens: usize,
        sample: Mistral5SampleParams,
        on_token: F,
        is_cancelled: C,
    ) -> Result<(Vec<u32>, Mistral5DecodeStats, M5PrefillReport), ModelError>
    where
        F: FnMut(u32) -> bool,
        C: Fn() -> bool,
    {
        match self.generate_session_yieldable(
            prompt_tokens,
            mm,
            max_tokens,
            sample,
            on_token,
            is_cancelled,
            || false,
        )? {
            M5YieldableOutcome::Completed {
                tokens,
                stats,
                prefill,
            } => Ok((tokens, stats, prefill)),
            M5YieldableOutcome::Yielded { stats, prefill, .. } => Ok((Vec::new(), stats, prefill)),
        }
    }

    /// Executes a session turn in the `B = 1` `HotSessionPool` + `MTP depth=3` fast path, yielding
    /// cleanly at the next committed MTP boundary if `should_yield()` becomes `true` (cloning exact
    /// KV + GDP state into an isolated [`Mistral5BatchSlotGuard`] for lockstep `B >= 2` decode).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_session_yieldable<F, C, Y>(
        &self,
        prompt_tokens: &[u32],
        mm: Option<M5MultimodalPrompt<'_>>,
        max_tokens: usize,
        sample: Mistral5SampleParams,
        mut on_token: F,
        is_cancelled: C,
        should_yield: Y,
    ) -> Result<M5YieldableOutcome, ModelError>
    where
        F: FnMut(u32) -> bool,
        C: Fn() -> bool,
        Y: Fn() -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(ModelError::InvalidShape("empty prompt".to_owned()));
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let prompt_media_spans = mm.map_or(&[][..], |m| m.media_spans);
        let chunks = split_m5_prompt_chunks(prompt_tokens, self.cfg.chunk_tokens);
        let (target_is_parked, slot_idx, mut report) =
            self.resolve_slot_locked(&mut guard, prompt_tokens, prompt_media_spans, &chunks)?;

        let slot = get_slot_mut(&mut guard, target_is_parked, slot_idx)?;
        let slot_id = slot.slot_id;
        self.model.engine().slot_bind(slot_id).map_err(metal_err)?;

        let need_logits = sample.temperature > 0.0;
        let sync_mtp = self.model.mtp_enabled();
        let pf = match self.prefill_slot_locked(
            slot,
            prompt_tokens,
            mm,
            &chunks,
            need_logits,
            sync_mtp,
            target_is_parked,
            &is_cancelled,
        ) {
            Ok(v) => v,
            Err(err) => {
                self.reset_failed_slot(slot);
                self.publish_stats_locked(&guard);
                return Err(err);
            }
        };

        report.slot_id = slot_id;
        report.prefill_ms = pf.prefill_ms;
        report.ssd_recorded_chunks = pf.recorded_chunks;
        report.stitched_tokens = pf.stitched_tokens;
        report.cached_tokens = report.prefix_reused_tokens + pf.stitched_tokens;
        if pf.stitched_tokens > 0 {
            report.cache_mode = M5CacheMode::HypicStitch;
        }
        report.hypic_drift_fallbacks = pf.drift_fallbacks;
        report.hypic_seam_kv_early = pf.last_seam_kv_early;
        report.hypic_gdp_delta_s = pf.last_gdp_delta_s;
        report.recomputed_tokens = prompt_tokens.len().saturating_sub(report.cached_tokens);
        report.cancelled_in_prefill = pf.cancelled;

        if pf.cancelled {
            slot.gpu_mem_bytes = self.model.engine().slot_mem_bytes(slot_id).unwrap_or(0);
            self.publish_stats_locked(&guard);
            let stats = Mistral5DecodeStats {
                prompt_tokens: prompt_tokens.len(),
                prefill_ms: pf.prefill_ms + report.ssd_hydrate_ms,
                mtp_used: sync_mtp,
                ..Mistral5DecodeStats::default()
            };
            return Ok(M5YieldableOutcome::Completed {
                tokens: Vec::new(),
                stats,
                prefill: report,
            });
        }

        // Capture pre-decode Esc checkpoint at `kv_pos == prompt_tokens.len()` (< 0.4 ms).
        if !target_is_parked
            && self.cfg.max_checkpoints > 0
            && let Ok(gdp_bytes) = self.capture_gdp_snapshot(slot_id)
        {
            self.push_live_checkpoint(slot, slot.tokens.len(), gdp_bytes);
        }

        let dec_res = match self.decode_slot_locked(
            slot,
            prompt_tokens.len(),
            max_tokens,
            sample,
            pf.last_tok,
            &pf.logits,
            pf.prefill_ms + report.ssd_hydrate_ms,
            &mut on_token,
            &should_yield,
        ) {
            Ok(v) => v,
            Err(err) => {
                self.reset_failed_slot(slot);
                self.publish_stats_locked(&guard);
                return Err(err);
            }
        };

        slot.gpu_mem_bytes = self.model.engine().slot_mem_bytes(slot_id).unwrap_or(0);
        let tick = guard.next_tick();
        if let Ok(s) = get_slot_mut(&mut guard, target_is_parked, slot_idx) {
            s.last_used = tick;
        }
        self.evict_over_ram_budget_locked(&mut guard, slot_id);
        self.publish_stats_locked(&guard);

        match dec_res {
            DecodeSlotResult::Finished { tokens, stats } => Ok(M5YieldableOutcome::Completed {
                tokens,
                stats,
                prefill: report,
            }),
            DecodeSlotResult::Yielded {
                next_input_token,
                rng,
                think_guard,
                generated_count,
                stats,
            } => {
                let eng = self.model.engine();
                let kv_pos = eng.slot_kv_pos(slot_id).map_err(metal_err)?;
                let mtp_pos = eng.slot_mtp_kv_pos(slot_id).unwrap_or(0);
                let gdp_snap = self.capture_gdp_snapshot(slot_id)?;
                let cap = kv_pos.saturating_add(u32::try_from(max_tokens).unwrap_or(512));
                let batch_slot = self.model.create_batch_slot(cap)?;
                eng.slot_clone_prefix(slot_id, batch_slot.slot_id(), kv_pos)
                    .map_err(metal_err)?;
                eng.restore_gdp(batch_slot.slot_id(), &gdp_snap, kv_pos, mtp_pos)
                    .map_err(metal_err)?;
                Ok(M5YieldableOutcome::Yielded {
                    batch_slot,
                    next_input_token,
                    rng,
                    think_guard,
                    generated_count,
                    stats,
                    prefill: report,
                })
            }
        }
    }

    fn push_live_checkpoint(&self, slot: &mut M5HotSlot, len: usize, gdp_bytes: Vec<u8>) {
        let eng = self.model.engine();
        let checkpoint = M5GdpCheckpoint {
            len,
            mtp_kv_pos: eng.slot_mtp_kv_pos(slot.slot_id).unwrap_or(0),
            gdp_bytes,
        };
        slot.push_checkpoint(checkpoint, self.cfg.max_checkpoints);
    }

    fn reset_failed_slot(&self, slot: &mut M5HotSlot) {
        let eng = self.model.engine();
        let _ = eng.slot_reset(slot.slot_id);
        slot.tokens.clear();
        slot.media_spans.clear();
        slot.checkpoints.clear();
        slot.gpu_mem_bytes = eng.slot_mem_bytes(slot.slot_id).unwrap_or(0);
    }

    pub(crate) fn try_hydrate_from_ssd(
        &self,
        slot: &mut M5HotSlot,
        prompt: &[u32],
        chunks: &[M5PromptChunk],
        record_checkpoint: bool,
    ) -> (usize, usize, f64) {
        let Some(ssd) = &self.ssd else {
            return (0, 0, 0.0);
        };
        if chunks.is_empty() {
            return (0, 0, 0.0);
        }
        let mtp_active = self.model.mtp_enabled();
        let mut usable_k = 0usize;
        for (i, ch) in chunks.iter().enumerate() {
            if ch.end() >= prompt.len() {
                break;
            }
            let Some(meta) = ssd.lookup_prefix(&ch.prefix_hash) else {
                break;
            };
            if meta.tok_start as usize != ch.start || meta.tok_len as usize != ch.len {
                break;
            }
            if mtp_active && !meta.has_mtp() {
                break;
            }
            if meta.has_gdp() {
                usable_k = i + 1;
            }
        }
        if usable_k == 0 {
            return (0, 0, 0.0);
        }

        let hashes: Vec<[u8; 32]> = chunks[..usable_k].iter().map(|c| c.prefix_hash).collect();
        let t0 = Instant::now();
        let eng = self.model.engine();
        let reset_fail = || {
            let _ = eng.slot_reset(slot.slot_id);
            (0usize, 0usize, 0.0f64)
        };
        let (mut last_gdp_bytes, mut last_has_mtp) = (None, false);
        // Reverse 8-chunk batches: terminal chunk allocates exact KV ONCE; ~190 MB peak at 500K.
        for (bi, batch) in hashes.chunks(8).rev().enumerate() {
            let is_term = bi == 0;
            let Ok(records) = ssd.hydrate_prefix_chain(batch, is_term) else {
                return reset_fail();
            };
            if mtp_active && !records.iter().all(|r| r.meta.has_mtp()) {
                return reset_fail();
            }
            if is_term {
                let Some(last) = records.last() else {
                    return (0, 0, 0.0);
                };
                if last.gdp_bytes.len() as u64 != self.layout.gdp_snapshot_bytes {
                    return (0, 0, 0.0);
                }
                last_has_mtp = last.meta.has_mtp();
                last_gdp_bytes = Some(last.gdp_bytes.clone());
            }
            for rec in records.iter().rev() {
                let m = &rec.meta;
                if eng
                    .slice_kv_load(
                        slot.slot_id,
                        m.tok_start,
                        m.tok_len,
                        mtp_active && m.has_mtp(),
                        &rec.kv_bytes,
                        &rec.idx_bytes,
                    )
                    .is_err()
                {
                    return reset_fail();
                }
            }
        }
        let Some(gdp_bytes) = last_gdp_bytes else {
            return (0, 0, 0.0);
        };
        let restored_tokens = chunks[usable_k - 1].end();
        let Ok(kv_u32) = u32::try_from(restored_tokens) else {
            return reset_fail();
        };
        let mtp_u32 = if mtp_active && last_has_mtp {
            kv_u32.saturating_sub(1)
        } else {
            0
        };
        if eng
            .restore_gdp(slot.slot_id, &gdp_bytes, kv_u32, mtp_u32)
            .is_err()
        {
            return reset_fail();
        }

        slot.tokens.clear();
        slot.tokens.extend_from_slice(&prompt[..restored_tokens]);
        if record_checkpoint {
            slot.push_checkpoint(
                M5GdpCheckpoint {
                    len: restored_tokens,
                    mtp_kv_pos: mtp_u32,
                    gdp_bytes,
                },
                self.cfg.max_checkpoints,
            );
        }
        let hyd_ms = t0.elapsed().as_secs_f64() * 1000.0;
        (usable_k, restored_tokens, hyd_ms)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn prefill_slot_locked<C>(
        &self,
        slot: &mut M5HotSlot,
        prompt_tokens: &[u32],
        mm: Option<M5MultimodalPrompt<'_>>,
        chunks: &[M5PromptChunk],
        need_logits: bool,
        sync_mtp: bool,
        parked: bool,
        is_cancelled: &C,
    ) -> Result<PrefillOutcome, ModelError>
    where
        C: Fn() -> bool,
    {
        let start_pos = slot.tokens.len();
        let total = prompt_tokens.len();
        if start_pos >= total {
            return Err(ModelError::InvalidShape(
                "prefill_slot_locked requires at least 1 uncached suffix token".into(),
            ));
        }

        // Parked side calls and short prompts stay RAM-only (`0` bytes written).
        let ssd_admit = !parked && SsdWriteConfig::from_env().admits_prompt(total);
        let write_hypic =
            ssd_admit && std::env::var_os("OXIL_M5_WRITE_HYPIC").is_some_and(|v| v == "1");
        let t0 = Instant::now();
        let mut last_tok = 0u32;
        let mut logits = if need_logits {
            vec![0.0f32; self.model.config.vocab_size]
        } else {
            Vec::new()
        };

        let is_multimodal = mm.is_some();
        let mut mm_row_cursor = mm.map_or(0usize, |m| {
            prompt_tokens[..start_pos]
                .iter()
                .filter(|&&t| t == m.img_token_id)
                .count()
        });
        let stitch_spans = if is_multimodal {
            Vec::new()
        } else {
            self.ssd
                .as_ref()
                .map(|ssd| plan_hypic_m5_stitches(prompt_tokens, start_pos, ssd))
                .unwrap_or_default()
        };
        let mut next_span_idx = 0usize;

        let mut next_chunk_idx = chunks
            .iter()
            .position(|c| c.end() > start_pos)
            .unwrap_or(chunks.len());
        let mut pos = start_pos;
        let mut recorded_chunks = 0usize;
        let mut stitched_tokens = 0usize;
        let mut drift_fallbacks = 0usize;
        let mut last_seam_kv_early = 0.0f32;
        let mut last_gdp_delta_s = 0.0f32;
        let mut recording_chunk: Option<usize> = None;
        let mut seam_probe_bytes: Vec<u8> = Vec::new();
        let eng = self.model.engine();
        let mut hypic_guard = HypicRecordGuard { eng, active: false };
        let gdp_heads = self.model.config.gdp_n_qk_heads;
        let mut progress = self.begin_prefill_progress(pos, total);
        let mut cancelled = false;

        while pos < total {
            if is_cancelled() {
                cancelled = true;
                break;
            }

            while stitch_spans
                .get(next_span_idx)
                .is_some_and(|sp| sp.dst_start < pos)
            {
                next_span_idx += 1;
            }

            match (
                &mut recording_chunk,
                self.ssd.as_ref(),
                stitch_spans.get(next_span_idx),
            ) {
                (None, Some(ssd), Some(span)) if span.dst_start == pos && pos > 0 => {
                    let outcome = execute_hypic_m5_span(
                        eng,
                        &self.layout,
                        gdp_heads,
                        ssd,
                        slot.slot_id,
                        &mut slot.tokens,
                        prompt_tokens,
                        span,
                        sync_mtp,
                    )?;
                    next_span_idx += 1;
                    let observed = match outcome {
                        HypicSpanOutcome::Stitched {
                            skipped_tokens,
                            obs,
                        } => {
                            stitched_tokens += skipped_tokens;
                            Some(obs)
                        }
                        HypicSpanOutcome::FallbackToExact {
                            obs,
                            drift_triggered,
                        } => drift_triggered.then(|| {
                            drift_fallbacks += 1;
                            obs
                        }),
                    };
                    if let Some(obs) = observed {
                        last_seam_kv_early = obs.seam_kv_drift_early;
                        last_gdp_delta_s = obs.gdn_state_drift_mean;
                    }
                    pos = slot.tokens.len();
                    while chunks.get(next_chunk_idx).is_some_and(|c| c.end() <= pos) {
                        next_chunk_idx += 1;
                    }
                    continue;
                }
                _ => {}
            }

            if write_hypic
                && !is_multimodal
                && recording_chunk.is_none()
                && let Some(ssd) = self.ssd.as_ref()
                && let Some(ch) = chunks.get(next_chunk_idx)
                && ch.start == pos
                && ch.end() <= total
                && ch.len > HYPIC_M5_SEAM_TOKENS
                && ssd.lookup_prefix(&ch.prefix_hash).is_none()
                && stitch_spans
                    .get(next_span_idx)
                    .is_none_or(|sp| sp.dst_start >= ch.end())
                && let Ok(skip_u32) = u32::try_from(HYPIC_M5_SEAM_TOKENS)
                && eng.hypic_begin_chunk(skip_u32).is_ok()
            {
                recording_chunk = Some(next_chunk_idx);
                hypic_guard.active = true;
                seam_probe_bytes.clear();
            }

            // Progressive step tapering above 64K keeps single-CB latency below macOS 5s watchdog!
            let base_step = match oxil_metal::probe_caps().recommended_working_set_bytes {
                ws if ws >= (44u64 << 30) => 2048,
                ws if ws >= (34u64 << 30) => 1024,
                _ => 512,
            };
            let max_step = match pos {
                524_288.. => 128,
                262_144.. => 256,
                131_072.. => 512,
                65_536.. => base_step.min(1024),
                _ => base_step,
            };
            let mut end = (pos + max_step).min(total);
            if let Some(span) = stitch_spans.get(next_span_idx)
                && span.dst_start > pos
            {
                end = end.min(span.dst_start);
            }
            if let Some(ch) = recording_chunk.and_then(|ci| chunks.get(ci)) {
                // Only force a split at `seam_b` if the chunk isn't eligible for inline WY probe capture.
                if !HYPIC_M5_SEAM_TOKENS.is_multiple_of(8) || ch.len < 16 {
                    let seam_b = ch.start + HYPIC_M5_SEAM_TOKENS;
                    if seam_b > pos {
                        end = end.min(seam_b);
                    }
                }
                if ch.end() > pos {
                    end = end.min(ch.end());
                }
            } else if let Some(ch) = chunks.get(next_chunk_idx) {
                if ch.start > pos {
                    end = end.min(ch.start);
                } else if ch.end() <= total && ch.end() > pos {
                    end = end.min(ch.end());
                }
            }

            let is_last = end == total;
            let slice = &prompt_tokens[pos..end];
            let slice_imgs = mm.map_or(0usize, |m| {
                slice.iter().filter(|&&t| t == m.img_token_id).count()
            });
            let out_tok_res: Result<u32, ModelError> = if slice_imgs > 0
                && let Some(m) = mm
            {
                let dim = self.model.config.dim;
                let row_end = mm_row_cursor.saturating_add(slice_imgs);
                let mm_slice = m
                    .mm_embeds_bf16
                    .get(mm_row_cursor * dim..row_end * dim)
                    .ok_or_else(|| {
                        ModelError::InvalidShape(
                            "multimodal embedding buffer shorter than [IMG] token count".into(),
                        )
                    })?;
                mm_row_cursor = row_end;
                eng.forward_mm(
                    slice,
                    m.img_token_id,
                    mm_slice,
                    is_last && need_logits,
                    sync_mtp,
                    if is_last && need_logits {
                        &mut logits
                    } else {
                        &mut []
                    },
                )
                .map_err(metal_err)
            } else if !is_last {
                eng.forward_no_head(slice, sync_mtp)
                    .map(|()| last_tok)
                    .map_err(metal_err)
            } else {
                eng.forward(
                    slice,
                    need_logits,
                    false,
                    false,
                    sync_mtp,
                    if need_logits { &mut logits } else { &mut [] },
                )
                .map(|o| o.argmax_tokens.last().copied().unwrap_or(last_tok))
                .map_err(metal_err)
            };
            let step_last = out_tok_res?;
            slot.tokens.extend_from_slice(slice);
            if let Some(m) = mm {
                for &(span_pos, hash) in m.media_spans {
                    if span_pos >= pos && span_pos < end {
                        slot.media_spans.push((span_pos, hash));
                    }
                }
            }
            last_tok = step_last;
            pos = end;
            progress.advance(pos);

            if let Some(ci) = recording_chunk
                && let Some(ch) = chunks.get(ci)
                && pos == ch.start + HYPIC_M5_SEAM_TOKENS
                && let Ok(pb) = capture_gdp_probe_bytes(
                    eng,
                    slot.slot_id,
                    self.layout.num_gdp_layers,
                    gdp_heads,
                )
            {
                seam_probe_bytes = pb;
            }

            while let Some(ch) = chunks.get(next_chunk_idx) {
                if ch.end() > pos {
                    break;
                }
                if ch.end() == pos && !is_multimodal {
                    let hypic_blob = if recording_chunk == Some(next_chunk_idx) {
                        recording_chunk = None;
                        hypic_guard.active = false;
                        let blob = eng
                            .hypic_finish_chunk(slot.slot_id, &seam_probe_bytes)
                            .unwrap_or_default();
                        seam_probe_bytes.clear();
                        blob
                    } else {
                        Vec::new()
                    };
                    let anchor = compute_anchor32_hash(&prompt_tokens[ch.start..ch.end()]);
                    let written = ssd_admit
                        .then(|| self.record_chunk_to_ssd(slot.slot_id, ch, hypic_blob, anchor))
                        .flatten();
                    recorded_chunks += usize::from(written.as_ref().is_some_and(|w| w.1));
                    // Mid-prefill rewind checkpoints live in RAM whether or not SSD took the chunk.
                    if !parked
                        && self.ssd.is_some()
                        && pos < total
                        && self.cfg.max_checkpoints > 0
                        && let Some(gdp_bytes) = written
                            .map(|w| w.0)
                            .or_else(|| self.capture_gdp_snapshot(slot.slot_id).ok())
                    {
                        self.push_live_checkpoint(slot, pos, gdp_bytes);
                    }
                }
                next_chunk_idx += 1;
            }
        }

        hypic_guard.abort();
        Ok(PrefillOutcome {
            last_tok,
            logits,
            recorded_chunks,
            stitched_tokens,
            drift_fallbacks,
            last_seam_kv_early,
            last_gdp_delta_s,
            prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
            cancelled,
        })
    }

    /// Entry point for the batch prefill path: only writes when `OXIL_SSD_POLICY=always` AND the
    /// full prompt meets the configured `OXIL_SSD_MIN_TOKENS` threshold.
    pub(crate) fn maybe_record_chunk_to_ssd(
        &self,
        slot_id: u32,
        chunk: &M5PromptChunk,
        prompt_tokens: usize,
        hypic_bytes: Vec<u8>,
        anchor32_hash: u64,
    ) -> Option<(Vec<u8>, bool)> {
        batch_prefill_admits_ssd(SsdWriteConfig::from_env(), prompt_tokens)
            .then(|| self.record_chunk_to_ssd(slot_id, chunk, hypic_bytes, anchor32_hash))
            .flatten()
    }

    /// Stages one chunk for the SSD, skipping the KV copy when its content is already stored.
    fn record_chunk_to_ssd(
        &self,
        slot_id: u32,
        chunk: &M5PromptChunk,
        hypic_bytes: Vec<u8>,
        anchor32_hash: u64,
    ) -> Option<(Vec<u8>, bool)> {
        let ssd = self.ssd.as_ref()?;
        let has_hypic = !hypic_bytes.is_empty();
        let eng = self.model.engine();
        let include_mtp = self.model.mtp_enabled();
        let layers = usize::try_from(self.layout.num_dsa_layers).ok()? + usize::from(include_mtp);
        let rows = layers * chunk.len;
        let tok_start = u32::try_from(chunk.start).ok()?;
        let tok_len = u32::try_from(chunk.len).ok()?;

        // Lengths and digests are filled in by `put_async` / the encoder.
        let meta = M5ChunkMeta {
            flags: M5S1_FLAG_HAS_GDP
                | if include_mtp { M5S1_FLAG_HAS_MTP } else { 0 }
                | if has_hypic { M5S1_FLAG_HAS_HYPIC } else { 0 },
            kv_mode: self.layout.kv_mode,
            tok_start,
            tok_len,
            num_dsa_layers: self.layout.num_dsa_layers,
            num_gdp_layers: self.layout.num_gdp_layers,
            dsa_kv_row_bytes: self.layout.dsa_kv_row_bytes,
            dsa_idx_row_bytes: self.layout.dsa_idx_row_bytes,
            model_fingerprint: *self.model.model_fingerprint(),
            prefix_hash: chunk.prefix_hash,
            content_hash: chunk.content_hash,
            kv_len: 0,
            idx_len: 0,
            gdp_len: 0,
            hypic_len: 0,
            kv_idx_blake3: [0u8; 32],
            gdp_blake3: [0u8; 32],
            hypic_blake3: [0u8; 32],
            anchor32_hash: if has_hypic { anchor32_hash } else { 0 },
        };
        if ssd.covers_content(&meta) {
            return None;
        }
        let mut kv_bytes = vec![0u8; rows * usize::try_from(self.layout.dsa_kv_row_bytes).ok()?];
        let mut idx_bytes = vec![0u8; rows * usize::try_from(self.layout.dsa_idx_row_bytes).ok()?];
        eng.slice_kv_copy(
            slot_id,
            tok_start,
            tok_len,
            include_mtp,
            &mut kv_bytes,
            &mut idx_bytes,
        )
        .ok()?;
        let gdp_bytes = self.capture_gdp_snapshot(slot_id).ok()?;
        let rec = M5ChunkRecord {
            meta,
            kv_bytes,
            idx_bytes,
            gdp_bytes: gdp_bytes.clone(),
            hypic_bytes,
        };
        let queued = ssd.put_async(rec).unwrap_or(false);
        Some((gdp_bytes, queued))
    }
}

pub(crate) fn batch_prefill_admits_ssd(cfg: SsdWriteConfig, prompt_tokens: usize) -> bool {
    matches!(cfg.policy, SsdWritePolicy::Always) && cfg.admits_prompt(prompt_tokens)
}

#[cfg(test)]
mod batch_ssd_tests {
    use super::batch_prefill_admits_ssd;
    use oxil_kv::{SsdWriteConfig, SsdWritePolicy};

    #[test]
    fn batch_prefill_respects_min_prompt_tokens_under_always_policy() {
        let always = SsdWriteConfig {
            policy: SsdWritePolicy::Always,
            min_prompt_tokens: 16_384,
            min_chunk_tokens: 512,
        };
        assert!(!batch_prefill_admits_ssd(always, 0));
        assert!(!batch_prefill_admits_ssd(always, 4_096));
        assert!(!batch_prefill_admits_ssd(always, 16_383));
        assert!(batch_prefill_admits_ssd(always, 16_384));
        assert!(batch_prefill_admits_ssd(always, 32_768));

        let eviction = SsdWriteConfig {
            policy: SsdWritePolicy::Eviction,
            ..always
        };
        assert!(!batch_prefill_admits_ssd(eviction, 32_768));

        let off = SsdWriteConfig {
            policy: SsdWritePolicy::Off,
            ..always
        };
        assert!(!batch_prefill_admits_ssd(off, 32_768));
    }
}
