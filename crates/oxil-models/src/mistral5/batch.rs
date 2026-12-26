//! Continuous batching (`B = 1..32`) primitives, RAII isolated `M5SessionSlot` guards,
//! RAM-aware concurrency sizing, and heterogeneous per-row sampling for Mistral 5.

use std::sync::Arc;
use std::time::Instant;

use crate::ModelError;
use crate::mistral5::chunking::split_m5_prompt_chunks;
use crate::mistral5::hot_pool::{
    M5CacheMode, M5GdpCheckpoint, M5HotSlot, M5PrefillReport, Mistral5SessionManager,
    media_spans_match, metal_err,
};
use crate::mistral5::vision::M5MultimodalPrompt;
use crate::mistral5::{
    Mistral5DecodeStats, Mistral5Model, Mistral5SampleParams, SplitMix64, sample_from_logits,
};

/// Hard maximum concurrent streams supported by `oxil_metal_m5_forward_batch`.
pub const M5_MAX_BATCH_STREAMS: usize = 32;

/// Computes the default RAM-safe continuous batch size for Mistral 5 (`NemoChonk`).
///
/// Each active batch stream holds ~27.1 MiB GDP state plus compact MQA KV cache (~0.3–0.5 MiB/1K
/// tokens), so 64 GB Macs comfortably host `8` concurrent streams with `0 MB` swap while
/// 96–128 GB Macs host `16` and 192+ GB Mac Studios host `32`.
#[must_use]
pub const fn default_m5_max_batch_size(phys_ram_bytes: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    if phys_ram_bytes >= 192 * GIB {
        32
    } else if phys_ram_bytes >= 96 * GIB {
        16
    } else if phys_ram_bytes >= 48 * GIB {
        8
    } else {
        4
    }
}

/// Opaque pre-decode GDP checkpoint captured at prompt end for lossless batch-slot commit.
#[derive(Clone)]
pub struct M5SlotCheckpoint(pub(crate) M5GdpCheckpoint);

/// Owned RAII guard for an isolated batch `M5SessionSlot` (`slot_id != 0`).
///
/// Automatically calls `slot_destroy(slot_id)` on `Drop`, immediately freeing all Metal
/// GDP/DSA buffers back to the unified memory allocator unless ownership is transferred to
/// [`Mistral5SessionManager`] via [`Self::into_raw_slot_id`].
pub struct Mistral5BatchSlotGuard {
    model: Arc<Mistral5Model>,
    slot_id: u32,
    released: bool,
}

impl Mistral5BatchSlotGuard {
    /// Allocates a new isolated Metal 4 session slot with `initial_kv_cap` KV rows.
    pub fn create(model: Arc<Mistral5Model>, initial_kv_cap: u32) -> Result<Self, ModelError> {
        let cap = initial_kv_cap.clamp(256, 1_048_576);
        let slot_id = model.engine().slot_create(cap).map_err(metal_err)?;
        Ok(Self {
            model,
            slot_id,
            released: false,
        })
    }

    /// Transfers ownership of the underlying `slot_id` without destroying it on `Drop`.
    #[must_use]
    pub fn into_raw_slot_id(mut self) -> u32 {
        self.released = true;
        self.slot_id
    }

    /// Underlying Metal 4 `slot_id`.
    #[must_use]
    pub const fn slot_id(&self) -> u32 {
        self.slot_id
    }

    /// Current committed KV position in this slot.
    pub fn kv_pos(&self) -> Result<u32, ModelError> {
        self.model
            .engine()
            .slot_kv_pos(self.slot_id)
            .map_err(metal_err)
    }

    /// Current committed MTP KV position in this slot.
    pub fn mtp_kv_pos(&self) -> Result<u32, ModelError> {
        self.model
            .engine()
            .slot_mtp_kv_pos(self.slot_id)
            .map_err(metal_err)
    }

    /// Current live unified RAM bytes owned by this slot.
    #[must_use]
    pub fn mem_bytes(&self) -> u64 {
        self.model
            .engine()
            .slot_mem_bytes(self.slot_id)
            .unwrap_or(0)
    }
}

impl Drop for Mistral5BatchSlotGuard {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.model.engine().slot_destroy(self.slot_id);
        }
    }
}

/// Outcome of a yieldable single-stream `B = 1` generation (`Completed` or mid-stream `Yielded`
/// into an isolated batch slot so an arriving 2nd request joins lockstep `B >= 2` decode).
pub enum M5YieldableOutcome {
    /// Request finished cleanly inside the `B = 1` `HotSessionPool` + `MTP depth=3` fast path.
    Completed {
        /// Generated tokens.
        tokens: Vec<u32>,
        /// Decode & speculative telemetry.
        stats: Mistral5DecodeStats,
        /// Prefill & cache telemetry.
        prefill: M5PrefillReport,
    },
    /// Request yielded cleanly at a committed MTP boundary and cloned its exact live state into
    /// `batch_slot` so continuous batching (`B >= 2`) can continue seamlessly without losing state.
    Yielded {
        /// Isolated Metal 4 slot containing the exact prefix + generated state so far.
        batch_slot: Mistral5BatchSlotGuard,
        /// Next token to feed into `forward_batch_step` on the very first batched step.
        next_input_token: u32,
        /// Deterministic PRNG state preserved across the `B=1 -> B>=2` transition.
        rng: SplitMix64,
        /// Graceful `[THINK]` budget state preserved across the `B=1 -> B>=2` transition.
        think_guard: crate::mistral5::M5ThinkBudgetGuard,
        /// Tokens already emitted to the caller before yielding.
        generated_count: usize,
        /// Cumulative decode telemetry up to the yield point.
        stats: Mistral5DecodeStats,
        /// Prefill telemetry for the turn.
        prefill: M5PrefillReport,
    },
}

impl Mistral5Model {
    /// Allocates an isolated RAII batch slot (`slot_id != 0`) for continuous batching (`B = 1..32`).
    pub fn create_batch_slot(
        self: &Arc<Self>,
        initial_kv_cap: u32,
    ) -> Result<Mistral5BatchSlotGuard, ModelError> {
        Mistral5BatchSlotGuard::create(Arc::clone(self), initial_kv_cap)
    }

    /// Executes one lockstep continuous-batching decode step across `slot_ids` (`1..=32` unique
    /// slots), returning `[B]` argmax tokens and optionally populating `logits_buf` (`[B * vocab]`).
    pub fn forward_batch_step(
        &self,
        slot_ids: &[u32],
        tokens: &[u32],
        need_logits: bool,
        logits_buf: &mut Vec<f32>,
    ) -> Result<Vec<u32>, ModelError> {
        let batch_n = slot_ids.len();
        if batch_n == 0 || batch_n > M5_MAX_BATCH_STREAMS || tokens.len() != batch_n {
            return Err(ModelError::InvalidShape(format!(
                "invalid Mistral 5 batch size {batch_n} (expected 1..={M5_MAX_BATCH_STREAMS})"
            )));
        }
        let need_len = if need_logits {
            batch_n.saturating_mul(self.config.vocab_size)
        } else {
            0
        };
        if logits_buf.len() < need_len {
            logits_buf.resize(need_len, 0.0);
        }
        let out_slice = if need_logits {
            &mut logits_buf[..need_len]
        } else {
            &mut []
        };
        self.engine
            .forward_batch(slot_ids, tokens, need_logits, out_slice)
            .map_err(metal_err)
    }

    /// Prefills `tokens[start_pos..]` into `slot_id` (supporting both text and multimodal `[IMG]`
    /// spans) with cooperative cancellation, returning `Ok(None)` if cancelled mid-prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_slot_suffix<C>(
        &self,
        slot_id: u32,
        prompt_tokens: &[u32],
        start_pos: usize,
        mm: Option<M5MultimodalPrompt<'_>>,
        need_logits: bool,
        sync_mtp: bool,
        is_cancelled: C,
    ) -> Result<Option<(u32, Vec<f32>, f64)>, ModelError>
    where
        C: Fn() -> bool,
    {
        let total = prompt_tokens.len();
        if start_pos >= total {
            return Err(ModelError::InvalidShape(
                "prefill_slot_suffix requires at least 1 uncached token".into(),
            ));
        }
        self.engine.slot_bind(slot_id).map_err(metal_err)?;
        let t0 = Instant::now();
        let mut last_tok = 0u32;
        let mut logits = if need_logits {
            vec![0.0f32; self.config.vocab_size]
        } else {
            Vec::new()
        };
        let mut mm_row_cursor = mm.map_or(0usize, |m| {
            prompt_tokens[..start_pos]
                .iter()
                .filter(|&&t| t == m.img_token_id)
                .count()
        });
        let dim = self.config.dim;
        let mut pos = start_pos;
        while pos < total {
            if is_cancelled() {
                return Ok(None);
            }
            let max_step = if pos >= 524_288 {
                128
            } else if pos >= 262_144 {
                256
            } else {
                512
            };
            let end = (pos + max_step).min(total);
            let is_last = end == total;
            let slice = &prompt_tokens[pos..end];
            let slice_imgs = mm.map_or(0usize, |m| {
                slice.iter().filter(|&&t| t == m.img_token_id).count()
            });
            last_tok = if slice_imgs > 0
                && let Some(m) = mm
            {
                let row_end = mm_row_cursor.saturating_add(slice_imgs);
                let mm_slice = m
                    .mm_embeds_bf16
                    .get(mm_row_cursor * dim..row_end * dim)
                    .ok_or_else(|| {
                        ModelError::InvalidShape(
                            "multimodal embedding slice shorter than [IMG] count".into(),
                        )
                    })?;
                mm_row_cursor = row_end;
                self.engine
                    .forward_mm(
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
                    .map_err(metal_err)?
            } else if !is_last {
                self.engine
                    .forward_no_head(slice, sync_mtp)
                    .map_err(metal_err)?;
                last_tok
            } else {
                let out = self
                    .engine
                    .forward(
                        slice,
                        need_logits,
                        false,
                        false,
                        sync_mtp,
                        if need_logits { &mut logits } else { &mut [] },
                    )
                    .map_err(metal_err)?;
                out.argmax_tokens.last().copied().unwrap_or(last_tok)
            };
            pos = end;
        }
        Ok(Some((
            last_tok,
            logits,
            t0.elapsed().as_secs_f64() * 1000.0,
        )))
    }

    /// Samples one next token for a batch row using heterogeneous per-row sampling parameters.
    #[must_use]
    pub fn sample_batch_row(
        argmax_tok: u32,
        logits_row: Option<&[f32]>,
        sample: Mistral5SampleParams,
        rng: &mut SplitMix64,
    ) -> u32 {
        if sample.temperature > 0.0
            && let Some(row) = logits_row
        {
            sample_from_logits(row, sample, rng)
        } else {
            argmax_tok
        }
    }
}

/// Prefilled batch slot ready for lockstep continuous batching plus its pre-decode checkpoint.
pub struct M5PreparedBatchSlot {
    /// Owned isolated Metal 4 slot.
    pub slot: Mistral5BatchSlotGuard,
    /// Greedy argmax first token produced by prefill.
    pub first_argmax: u32,
    /// Optional first-token full-vocab logits when `need_logits` was requested.
    pub first_logits: Vec<f32>,
    /// Prefill & cache-hit telemetry.
    pub prefill: M5PrefillReport,
    /// Pre-decode GDP+MTP checkpoint captured at `kv_pos == prompt.len()` for hot-pool commit.
    pub prefill_checkpoint: Option<M5SlotCheckpoint>,
}

/// Minimum prompt length for persisting a completed batch slot into `HotSessionPool` / `M5S1`.
pub const M5_BATCH_PERSIST_MIN_TOKENS: usize = 1_024;

impl Mistral5SessionManager {
    /// Allocates and prefills an isolated [`Mistral5BatchSlotGuard`] for continuous batching
    /// (`B >= 2`), reusing matching live `HotSessionPool` prefixes (`HotFork` clone `< 1 ms`)
    /// or `M5S1` NVMe SSD prefix chunks whenever available, and recording `M5S1` chunks + a
    /// pre-decode checkpoint for long prompts (`>= 1024` tokens) so Turn 2 hits `HotLive`.
    pub fn prepare_batch_slot<C>(
        &self,
        prompt_tokens: &[u32],
        mm: Option<M5MultimodalPrompt<'_>>,
        max_tokens: usize,
        need_logits: bool,
        is_cancelled: C,
    ) -> Result<Option<M5PreparedBatchSlot>, ModelError>
    where
        C: Fn() -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(ModelError::InvalidShape("empty prompt".into()));
        }
        let cap = u32::try_from(
            prompt_tokens
                .len()
                .saturating_add(max_tokens)
                .saturating_add(32),
        )
        .unwrap_or(65_536);
        let batch_slot = self.model.create_batch_slot(cap)?;
        let slot_id = batch_slot.slot_id();
        let mut report = M5PrefillReport {
            slot_id,
            prompt_tokens: prompt_tokens.len(),
            cache_mode: M5CacheMode::Cold,
            ..M5PrefillReport::default()
        };

        let mut start_pos = 0usize;
        let media_spans = mm.map_or(&[][..], |m| m.media_spans);
        let should_persist = prompt_tokens.len() >= M5_BATCH_PERSIST_MIN_TOKENS;
        let chunks = if media_spans.is_empty() && self.ssd.is_some() {
            split_m5_prompt_chunks(prompt_tokens, self.cfg.chunk_tokens)
        } else {
            Vec::new()
        };

        {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut best: Option<(u32, usize, Option<M5GdpCheckpoint>)> = None;
            for hs in &guard.hot_slots {
                let slen = hs.tokens.len();
                if slen > 0
                    && slen < prompt_tokens.len()
                    && prompt_tokens[..slen] == hs.tokens[..]
                    && media_spans_match(media_spans, &hs.media_spans, slen)
                    && best.as_ref().is_none_or(|b| slen > b.1)
                {
                    best = Some((hs.slot_id, slen, None));
                }
                for cp in &hs.checkpoints {
                    if cp.len > 0
                        && cp.len < prompt_tokens.len()
                        && cp.len <= slen
                        && prompt_tokens[..cp.len] == hs.tokens[..cp.len]
                        && media_spans_match(media_spans, &hs.media_spans, cp.len)
                        && best.as_ref().is_none_or(|b| cp.len > b.1)
                    {
                        best = Some((hs.slot_id, cp.len, Some(cp.clone())));
                    }
                }
            }
            if let Some((src_id, mlen, cp_opt)) = best
                && let Ok(mlen_u32) = u32::try_from(mlen)
            {
                let gdp_bytes = match cp_opt {
                    Some(cp) => Ok((cp.gdp_bytes, cp.mtp_kv_pos)),
                    None => self.capture_gdp_snapshot(src_id).map(|g| {
                        let mpos = self.model.engine().slot_mtp_kv_pos(src_id).unwrap_or(0);
                        (g, mpos)
                    }),
                };
                if let Ok((gdp, mpos)) = gdp_bytes {
                    if self
                        .model
                        .engine()
                        .slot_clone_prefix(src_id, slot_id, mlen_u32)
                        .and_then(|()| {
                            self.model
                                .engine()
                                .restore_gdp(slot_id, &gdp, mlen_u32, mpos)
                        })
                        .is_ok()
                    {
                        start_pos = mlen;
                        report.cache_mode = M5CacheMode::HotFork;
                        report.cached_tokens = mlen;
                        report.prefix_reused_tokens = mlen;
                        report.hot_session_hit = true;
                    } else {
                        let _ = self.model.engine().slot_reset(slot_id);
                    }
                }
            }

            // Shed stale idle hot slots if this incoming batch slot would push pooled RAM over budget,
            // sparing the sole hot slot when this request is an ephemeral `< 1K` side-call.
            let incoming_est = self.est_slot_bytes(prompt_tokens.len());
            self.evict_for_incoming_locked(&mut guard, incoming_est, usize::from(!should_persist));
            self.publish_stats_locked(&guard);

            if start_pos == 0 && media_spans.is_empty() && self.ssd.is_some() {
                let mut tmp_slot = M5HotSlot {
                    slot_id,
                    tokens: Vec::new(),
                    media_spans: Vec::new(),
                    checkpoints: Vec::new(),
                    last_used: 0,
                    gpu_mem_bytes: 0,
                };
                let (hyd_c, hyd_tok, hyd_ms) =
                    self.try_hydrate_from_ssd(&mut tmp_slot, prompt_tokens, &chunks, false);
                if hyd_tok > 0 {
                    start_pos = hyd_tok;
                    report.cache_mode = M5CacheMode::SsdPrefixRestore;
                    report.cached_tokens = hyd_tok;
                    report.prefix_reused_tokens = hyd_tok;
                    report.ssd_hydrated_chunks = hyd_c;
                    report.ssd_hydrate_ms = hyd_ms;
                }
            }
        }

        // Sync MTP KV during prefill for EVERY batch slot whenever the prefix itself has synced
        // MTP state so concurrent `B = 2..4` Shared-MTP and `HotSessionPool` Turn 2 stay live!
        let mtp_prefix_synced = start_pos == 0
            || self
                .model
                .engine()
                .slot_mtp_kv_pos(slot_id)
                .is_ok_and(|mp| mp.saturating_add(1) as usize == start_pos);
        let sync_mtp = self.model.mtp_enabled() && mtp_prefix_synced;
        let (first_tok, logits, pre_ms, ssd_recorded) =
            if should_persist && media_spans.is_empty() && self.ssd.is_some() && !chunks.is_empty()
            {
                let Some(res) = self.prefill_batch_with_ssd(
                    slot_id,
                    prompt_tokens,
                    start_pos,
                    &chunks,
                    need_logits,
                    sync_mtp,
                    &is_cancelled,
                )?
                else {
                    return Ok(None);
                };
                res
            } else {
                let Some((ft, lg, ms)) = self.model.prefill_slot_suffix(
                    slot_id,
                    prompt_tokens,
                    start_pos,
                    mm,
                    need_logits,
                    sync_mtp,
                    is_cancelled,
                )?
                else {
                    return Ok(None);
                };
                (ft, lg, ms, 0)
            };

        let prefill_checkpoint = if should_persist
            && self.cfg.max_checkpoints > 0
            && let Ok(gdp_bytes) = self.capture_gdp_snapshot(slot_id)
            && let Ok(mtp_kv_pos) = self.model.engine().slot_mtp_kv_pos(slot_id)
        {
            Some(M5SlotCheckpoint(M5GdpCheckpoint {
                len: prompt_tokens.len(),
                mtp_kv_pos,
                gdp_bytes,
            }))
        } else {
            None
        };

        report.prefill_ms = pre_ms;
        report.ssd_recorded_chunks = ssd_recorded;
        report.recomputed_tokens = prompt_tokens.len().saturating_sub(report.cached_tokens);
        Ok(Some(M5PreparedBatchSlot {
            slot: batch_slot,
            first_argmax: first_tok,
            first_logits: logits,
            prefill: report,
            prefill_checkpoint,
        }))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn prefill_batch_with_ssd<C>(
        &self,
        slot_id: u32,
        prompt_tokens: &[u32],
        start_pos: usize,
        chunks: &[crate::mistral5::chunking::M5PromptChunk],
        need_logits: bool,
        sync_mtp: bool,
        is_cancelled: &C,
    ) -> Result<Option<(u32, Vec<f32>, f64, usize)>, ModelError>
    where
        C: Fn() -> bool,
    {
        let total = prompt_tokens.len();
        let eng = self.model.engine();
        eng.slot_bind(slot_id).map_err(metal_err)?;
        let t0 = Instant::now();
        let mut last_tok = 0u32;
        let mut logits = if need_logits {
            vec![0.0f32; self.model.config.vocab_size]
        } else {
            Vec::new()
        };
        let mut next_chunk_idx = chunks
            .iter()
            .position(|c| c.end() > start_pos)
            .unwrap_or(chunks.len());
        let mut pos = start_pos;
        let mut recorded = 0usize;
        let mut progress = self.begin_prefill_progress(pos, total);

        while pos < total {
            if is_cancelled() {
                return Ok(None);
            }
            let max_step = if pos >= 524_288 {
                128
            } else if pos >= 262_144 {
                256
            } else {
                512
            };
            let mut end = (pos + max_step).min(total);
            if let Some(ch) = chunks.get(next_chunk_idx) {
                if ch.start > pos {
                    end = end.min(ch.start);
                } else if ch.end() <= total && ch.end() > pos {
                    end = end.min(ch.end());
                }
            }
            let is_last = end == total;
            if is_last {
                let out = eng
                    .forward(
                        &prompt_tokens[pos..end],
                        need_logits,
                        false,
                        false,
                        sync_mtp,
                        if need_logits { &mut logits } else { &mut [] },
                    )
                    .map_err(metal_err)?;
                last_tok = out.argmax_tokens.last().copied().unwrap_or(last_tok);
            } else {
                eng.forward_no_head(&prompt_tokens[pos..end], sync_mtp)
                    .map_err(metal_err)?;
            }
            pos = end;
            progress.advance(pos);

            while let Some(ch) = chunks.get(next_chunk_idx) {
                if ch.end() > pos {
                    break;
                }
                if ch.end() == pos
                    && let Some((_, queued)) =
                        self.maybe_record_chunk_to_ssd(slot_id, ch, total, Vec::new(), 0)
                    && queued
                {
                    recorded += 1;
                }
                next_chunk_idx += 1;
            }
        }

        Ok(Some((
            last_tok,
            logits,
            t0.elapsed().as_secs_f64() * 1000.0,
            recorded,
        )))
    }

    /// Commits a finished batch-prepared slot (`prompt >= 1024`) into `HotSessionPool` so
    /// subsequent turns reuse its full prefilled KV + GDP + MTP state in `< 1 ms` instead of
    /// cold-recomputing after a concurrent side-call triggered `B >= 2`.
    pub fn commit_batch_slot(
        &self,
        slot: Mistral5BatchSlotGuard,
        prompt_tokens: Vec<u32>,
        media_spans: Vec<(usize, [u8; 32])>,
        prefill_checkpoint: Option<M5SlotCheckpoint>,
    ) {
        if prompt_tokens.len() < M5_BATCH_PERSIST_MIN_TOKENS {
            return;
        }
        let Some(M5SlotCheckpoint(cp)) = prefill_checkpoint else {
            return;
        };
        let Ok(kv_u32) = u32::try_from(cp.len) else {
            return;
        };
        if cp.len != prompt_tokens.len() {
            return;
        }
        let slot_id = slot.slot_id();
        // Rewind to the exact pre-decode checkpoint (`kv_pos == prompt_len`, `mtp_kv_pos` exact)
        // in `< 0.3 ms` so batched `L=1` decode steps never leave `mtp_kv_pos` out of sync.
        if self
            .model
            .engine()
            .restore_gdp(slot_id, &cp.gdp_bytes, kv_u32, cp.mtp_kv_pos)
            .is_err()
        {
            return;
        }

        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let duplicate = guard.hot_slots.iter().any(|hs| {
            hs.tokens.len() >= prompt_tokens.len()
                && hs.tokens[..prompt_tokens.len()] == prompt_tokens[..]
                && media_spans_match(&media_spans, &hs.media_spans, prompt_tokens.len())
        });
        if duplicate {
            return;
        }

        let raw_id = slot.into_raw_slot_id();
        let tick = guard.next_tick();
        let gpu_mem_bytes = self.model.engine().slot_mem_bytes(raw_id).unwrap_or(0);
        let mut new_slot = M5HotSlot {
            slot_id: raw_id,
            tokens: prompt_tokens,
            media_spans,
            checkpoints: Vec::new(),
            last_used: tick,
            gpu_mem_bytes,
        };
        new_slot.push_checkpoint(cp, self.cfg.max_checkpoints);
        guard.hot_slots.push(new_slot);

        while guard.hot_slots.len() > self.cfg.max_slots {
            let victim = guard
                .hot_slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.slot_id != raw_id)
                .min_by_key(|(_, s)| s.last_used)
                .map(|(i, _)| i);
            let Some(idx) = victim else {
                break;
            };
            let removed = guard.hot_slots.remove(idx);
            if removed.slot_id == 0 {
                let _ = self.model.engine().slot_reset(0);
                guard.slot0_claimed = false;
            } else {
                let _ = self.model.engine().slot_destroy(removed.slot_id);
            }
        }
        self.evict_over_ram_budget_locked(&mut guard, raw_id);
        self.publish_stats_locked(&guard);
    }

    /// Batch prefill SSD entry point: writes only when `OXIL_SSD_POLICY=always` and `prompt_tokens`
    /// meets `OXIL_SSD_MIN_TOKENS`.
    pub(crate) fn maybe_record_chunk_to_ssd(
        &self,
        slot_id: u32,
        chunk: &crate::mistral5::M5PromptChunk,
        prompt_tokens: usize,
        hypic_bytes: Vec<u8>,
        anchor32_hash: u64,
    ) -> Option<(Vec<u8>, bool)> {
        batch_prefill_admits_ssd(oxil_kv::SsdWriteConfig::from_env(), prompt_tokens)
            .then(|| self.record_chunk_to_ssd(slot_id, chunk, hypic_bytes, anchor32_hash))
            .flatten()
    }
}

pub(crate) fn batch_prefill_admits_ssd(cfg: oxil_kv::SsdWriteConfig, prompt_tokens: usize) -> bool {
    matches!(cfg.policy, oxil_kv::SsdWritePolicy::Always) && cfg.admits_prompt(prompt_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_m5_batch_size_scales_with_unified_ram() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(default_m5_max_batch_size(32 * GIB), 4);
        assert_eq!(default_m5_max_batch_size(64 * GIB), 8);
        assert_eq!(default_m5_max_batch_size(128 * GIB), 16);
        assert_eq!(default_m5_max_batch_size(256 * GIB), 32);
    }

    #[test]
    fn batch_prefill_respects_min_prompt_tokens_under_always_policy() {
        use oxil_kv::{SsdWriteConfig, SsdWritePolicy};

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
