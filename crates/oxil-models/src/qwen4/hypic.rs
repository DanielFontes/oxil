//! `HYPIC-Qwen4` public chunk recording and hybrid non-prefix prefill orchestration.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};
use oxil_kv::{
    CachedChunkEntry, ChunkMatcher, ChunkReuseMode, DriftVerdict, GdnFileTransition, HypicStore,
    PlannedChunk, PreRopeChunk, PrefixBoundarySnapshot,
};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::Qwen4Cache;
use crate::qwen4::cache_tq4::KvQuantMode;
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashKvRing;
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::hypic_gdn_stream::RecordProfiler;
pub use crate::qwen4::hypic_ops::{HypicPrefillReport, HypicRecordStats};
use crate::qwen4::hypic_ops::{empty_report, record_drift};
use crate::qwen4::hypic_probe::extract_ple_state;
use crate::qwen4::hypic_stream::StreamRecordOpts;

enum SeamOutcome {
    Stitched { hidden: Tensor, next_idx: usize },
    ExactFallback { hidden: Tensor },
}

struct HypicExecCtx<'a> {
    backend: &'a MlxBackend,
    plan: &'a [PlannedChunk],
    chunks: &'a [&'a [TokenId]],
    store: &'a HypicStore,
    cache: &'a mut Qwen4Cache,
    report: &'a mut HypicPrefillReport,
    dflash: Option<(&'a DFlash2DraftModel, &'a mut DFlashKvRing, usize)>,
    global_pos: usize,
}

impl Qwen4MoeModel {
    /// Runs chunked cold prefill (`Bf16` live KV) and records Pre-`RoPE` QSA chunks + GDN transitions.
    pub fn prefill_and_record_chunks(
        &self,
        backend: &MlxBackend,
        model_id: &str,
        chunks: &[&[TokenId]],
        store: &mut HypicStore,
    ) -> Result<(Tensor, Qwen4Cache, HypicRecordStats), ModelError> {
        self.prefill_and_record_chunks_kv_mode(backend, model_id, chunks, store, KvQuantMode::Bf16)
    }

    /// Runs bounded-RAM streamed chunked cold prefill in `kv_mode` (`TurboQuant4` archives
    /// `RoPE-split TQ4` for `87.5%` zero-copy SSD resume; `Bf16` archives `K8V8` INT8).
    pub fn prefill_and_record_chunks_kv_mode(
        &self,
        backend: &MlxBackend,
        model_id: &str,
        chunks: &[&[TokenId]],
        store: &mut HypicStore,
        kv_mode: KvQuantMode,
    ) -> Result<(Tensor, Qwen4Cache, HypicRecordStats), ModelError> {
        if chunks.is_empty() {
            return Err(ModelError::InvalidShape("chunks must not be empty".into()));
        }
        let cfg = store.planner_config();
        let hashes = ChunkMatcher::compute_hashes(model_id, chunks);
        let planned_tokens: usize = chunks.iter().map(|c| c.len()).sum();
        let mut cache = self.new_cache_reserved(backend, kv_mode, planned_tokens)?;
        let mut last_hidden = None;
        let (mut total_tokens, mut active_heads_full, mut active_heads_body) =
            (0usize, 0usize, 0usize);
        let gdn_slots_per_chunk =
            self.config.linear_layer_count() * self.config.linear_num_value_heads;
        let mut prof = RecordProfiler::from_env();

        for (idx, (&chunk_tokens, &(content_hash, chain_hash))) in
            chunks.iter().zip(hashes.iter()).enumerate()
        {
            let is_prefix_only =
                idx == 0 || (idx + 1 == chunks.len() && chunk_tokens.len() <= cfg.seam_tokens * 2);
            let opts = StreamRecordOpts {
                seam_tokens: cfg.seam_tokens,
                is_prefix_only,
                capture_qsa: true,
                decay_threshold: cfg.decay_threshold,
                kv_mode,
                chunk_start_global: total_tokens,
            };
            let (hidden, qsa_layers, gdn_layers) = self.record_chunk_streamed(
                backend,
                chunk_tokens,
                &mut cache,
                opts,
                None,
                None,
                &mut prof,
            )?;
            total_tokens += chunk_tokens.len();

            let (ple_conv_state_end, ple_token_history_end) =
                extract_ple_state(&cache, self.ple_layer_index());
            let gdn_transition = GdnFileTransition {
                token_len: chunk_tokens.len(),
                layers: gdn_layers,
                ple_conv_state_end,
                ple_token_history_end,
            };
            active_heads_full += gdn_transition.active_heads_full();
            active_heads_body += gdn_transition.active_heads_body();

            let entry = CachedChunkEntry {
                hash: content_hash,
                token_len: chunk_tokens.len(),
                qsa: PreRopeChunk {
                    token_len: chunk_tokens.len(),
                    layers: qsa_layers,
                },
                gdn: gdn_transition,
            };
            let t_ssd = prof.tick();
            let boundary =
                PrefixBoundarySnapshot::referencing_chunk(chain_hash, total_tokens, content_hash);
            store.insert_chunk_checked(entry, Some(boundary))?;
            RecordProfiler::add(&mut prof.ssd_persist_ms, t_ssd);
            let t_clr = prof.tick();
            if store.has_ssd_tier() {
                let _ = store.evict_ram_to_budget(256 * 1024 * 1024);
            }
            backend.clear_cache();
            RecordProfiler::add(&mut prof.clear_ms, t_clr);
            last_hidden = Some(hidden);
        }
        let t_flush = prof.tick();
        store.flush_ssd()?;
        RecordProfiler::add(&mut prof.ssd_persist_ms, t_flush);
        prof.dump(total_tokens);
        let final_hidden =
            last_hidden.ok_or_else(|| ModelError::InvalidShape("missing final hidden".into()))?;
        let logits = self.logits_for_last_token(backend, &final_hidden)?;
        let stats = HypicRecordStats {
            chunk_count: chunks.len(),
            total_tokens,
            active_heads_full,
            active_heads_body,
            total_head_slots: chunks.len() * gdn_slots_per_chunk,
            store_bytes: store.total_bytes().max(store.ssd_bytes()),
        };
        Ok((logits, cache, stats))
    }

    /// Hydrates required chunks from `NVMe` SSD (when tiered) and runs `HYPIC-Qwen4` prefill.
    pub fn prefill_with_hypic_tiered(
        &self,
        backend: &MlxBackend,
        model_id: &str,
        chunks: &[&[TokenId]],
        store: &mut HypicStore,
        kv_mode: KvQuantMode,
    ) -> Result<(Tensor, Qwen4Cache, HypicPrefillReport, usize), ModelError> {
        let mut plan = store.plan(model_id, chunks);
        if let Some(last) = plan.last_mut()
            && last.mode != ChunkReuseMode::FullPrefill
        {
            last.mode = ChunkReuseMode::FullPrefill;
        }
        let hydrated = store.hydrate_for_plan(backend, &plan)?;
        let (logits, cache, report) =
            self.prefill_with_hypic_kv_mode(backend, model_id, chunks, store, kv_mode)?;
        Ok((logits, cache, report, hydrated))
    }

    /// Executes `HYPIC-Qwen4` hybrid prefill using the default `Bf16` live KV cache mode.
    pub fn prefill_with_hypic(
        &self,
        backend: &MlxBackend,
        model_id: &str,
        chunks: &[&[TokenId]],
        store: &HypicStore,
    ) -> Result<(Tensor, Qwen4Cache, HypicPrefillReport), ModelError> {
        self.prefill_with_hypic_kv_mode(backend, model_id, chunks, store, KvQuantMode::Bf16)
    }

    /// Executes `HYPIC-Qwen4` hybrid prefill with the requested live [`KvQuantMode`]
    /// (`Bf16` or `TurboQuant4` with 87.5% zero-copy `Block-H64` stitching).
    pub fn prefill_with_hypic_kv_mode(
        &self,
        backend: &MlxBackend,
        model_id: &str,
        chunks: &[&[TokenId]],
        store: &HypicStore,
        kv_mode: KvQuantMode,
    ) -> Result<(Tensor, Qwen4Cache, HypicPrefillReport), ModelError> {
        let (final_hidden, cache, report) =
            self.prefill_with_hypic_hidden(backend, model_id, chunks, store, kv_mode, None)?;
        let logits = self.logits_for_last_token(backend, &final_hidden)?;
        Ok((logits, cache, report))
    }

    pub(super) fn prefill_with_hypic_hidden(
        &self,
        backend: &MlxBackend,
        model_id: &str,
        chunks: &[&[TokenId]],
        store: &HypicStore,
        kv_mode: KvQuantMode,
        dflash: Option<(&DFlash2DraftModel, &mut DFlashKvRing)>,
    ) -> Result<(Tensor, Qwen4Cache, HypicPrefillReport), ModelError> {
        if chunks.is_empty() {
            return Err(ModelError::InvalidShape("chunks must not be empty".into()));
        }
        let mut plan = store.plan(model_id, chunks);
        if let Some(last) = plan.last_mut()
            && last.mode != ChunkReuseMode::FullPrefill
        {
            last.mode = ChunkReuseMode::FullPrefill;
        }

        let total_prompt_tokens: usize = chunks.iter().map(|c| c.len()).sum();
        let mut cache = self.new_cache_reserved(backend, kv_mode, total_prompt_tokens)?;
        let mut report = empty_report(total_prompt_tokens);
        let prefix_end = self.restore_exact_prefix(backend, &plan, store, &mut cache)?;
        report.prefix_reused_tokens = plan[..prefix_end].iter().map(|p| p.token_len).sum();

        let prefix_reused = report.prefix_reused_tokens;
        let dflash_ctx = dflash.map(|(df, ring)| {
            let tap_start = total_prompt_tokens.saturating_sub(ring.max_ctx_tokens());
            ring.advance_skipped_prefix(prefix_reused);
            (df, ring, tap_start)
        });
        let mut ctx = HypicExecCtx {
            backend,
            plan: &plan,
            chunks,
            store,
            cache: &mut cache,
            report: &mut report,
            dflash: dflash_ctx,
            global_pos: prefix_reused,
        };
        let mut idx = prefix_end;
        let mut last_hidden: Option<Tensor> = None;

        while idx < plan.len() {
            match plan[idx].mode {
                ChunkReuseMode::FullPrefill => {
                    let (mut live_tokens, full_end) = collect_full_run(&plan, chunks, idx);
                    if let Some((next_entry, seam)) = match_seam_chunk(&plan, full_end, store) {
                        live_tokens.extend_from_slice(&chunks[full_end][..seam]);
                        match self.execute_seam_and_stitch(
                            &mut ctx,
                            &live_tokens,
                            full_end,
                            seam,
                            next_entry,
                        )? {
                            SeamOutcome::Stitched { hidden, next_idx } => {
                                last_hidden = Some(hidden);
                                idx = next_idx;
                            }
                            SeamOutcome::ExactFallback { hidden } => {
                                last_hidden = Some(hidden);
                                break;
                            }
                        }
                    } else {
                        last_hidden = Some(self.run_live_and_count(&mut ctx, &live_tokens)?);
                        idx = full_end;
                    }
                }
                ChunkReuseMode::SeamThenCompose { seam_tokens } => {
                    if let Some((entry, seam)) = match_seam_chunk(&plan, idx, store)
                        && seam == seam_tokens
                    {
                        match self.execute_seam_and_stitch(
                            &mut ctx,
                            &chunks[idx][..seam],
                            idx,
                            seam,
                            entry,
                        )? {
                            SeamOutcome::Stitched { hidden, next_idx } => {
                                last_hidden = Some(hidden);
                                idx = next_idx;
                            }
                            SeamOutcome::ExactFallback { hidden } => {
                                last_hidden = Some(hidden);
                                break;
                            }
                        }
                    } else {
                        last_hidden = Some(self.run_live_and_count(&mut ctx, chunks[idx])?);
                        idx += 1;
                    }
                }
                ChunkReuseMode::AffineComposeOnly => {
                    let (batch, next_idx, added) = collect_affine_run(&plan, idx, store);
                    if batch.is_empty() {
                        last_hidden = Some(self.run_live_and_count(&mut ctx, chunks[idx])?);
                        idx += 1;
                    } else {
                        self.stitch_chunk_range(ctx.backend, ctx.cache, &batch)?;
                        ctx.report.stitched_tokens += added;
                        ctx.global_pos += added;
                        if let Some((_, ring, _)) = ctx.dflash.as_mut() {
                            ring.advance_skipped_prefix(added);
                        }
                        idx = next_idx;
                    }
                }
                ChunkReuseMode::ExactPrefixBoundary | ChunkReuseMode::TailReplaySuffix { .. } => {
                    last_hidden = Some(self.run_live_and_count(&mut ctx, chunks[idx])?);
                    idx += 1;
                }
            }
        }

        let final_hidden =
            last_hidden.ok_or_else(|| ModelError::InvalidShape("missing final hidden".into()))?;
        Ok((final_hidden, cache, report))
    }

    fn run_live_and_count(
        &self,
        ctx: &mut HypicExecCtx<'_>,
        tokens: &[TokenId],
    ) -> Result<Tensor, ModelError> {
        let end_pos = ctx.global_pos + tokens.len();
        let hidden = if let Some((df, ring, tap_start)) = ctx.dflash.as_mut()
            && end_pos > *tap_start
        {
            let tap_layers = &df.config().target_layer_ids;
            let tap_mode = df.tap_mode();
            let tap_w = to_i32(tap_layers.len() * df.config().hidden_size)?;
            let step_cap = self.live_prefill_step_tokens(ctx.backend);
            let mut offset = 0usize;
            let mut last = None;
            while offset < tokens.len() {
                let end = (offset + step_cap).min(tokens.len());
                let sub = &tokens[offset..end];
                let sub_start = ctx.global_pos + offset;
                let sub_end = ctx.global_pos + end;
                if sub_end <= *tap_start {
                    let (h, _) = self.forward_hidden(ctx.backend, sub, ctx.cache, 0)?;
                    ring.advance_skipped_prefix(sub.len());
                    if end < tokens.len() {
                        ctx.backend.eval(&h)?;
                        if step_cap <= 512 {
                            ctx.cache.materialize(ctx.backend)?;
                            ctx.backend.clear_cache();
                        }
                    }
                    last = Some(h);
                } else {
                    let (h, _, maybe_taps) = self.forward_hidden_tapped(
                        ctx.backend,
                        sub,
                        ctx.cache,
                        0,
                        tap_layers,
                        tap_mode,
                    )?;
                    if let Some(taps) = maybe_taps {
                        let skip = tap_start.saturating_sub(sub_start);
                        if skip > 0 {
                            ring.advance_skipped_prefix(skip);
                            let sliced = ctx.backend.slice(
                                &taps,
                                &[0, to_i32(skip)?, 0],
                                &[1, to_i32(sub.len())?, tap_w],
                            )?;
                            df.append_context_hidden(ctx.backend, &sliced, ring)?;
                            ring.observe_token_ids(&sub[skip..]);
                        } else {
                            df.append_context_hidden(ctx.backend, &taps, ring)?;
                            ring.observe_token_ids(sub);
                        }
                    } else {
                        ring.advance_skipped_prefix(sub.len());
                    }
                    if end < tokens.len() {
                        ctx.backend.eval(&h)?;
                        if step_cap <= 512 {
                            ctx.cache.materialize(ctx.backend)?;
                            ctx.backend.clear_cache();
                        }
                    }
                    last = Some(h);
                }
                offset = end;
            }
            last.ok_or_else(|| ModelError::InvalidShape("empty live chunk".into()))?
        } else {
            let h = self.run_live_chunked(ctx.backend, tokens, ctx.cache)?;
            if let Some((_, ring, _)) = ctx.dflash.as_mut() {
                ring.advance_skipped_prefix(tokens.len());
            }
            h
        };
        ctx.global_pos = end_pos;
        ctx.report.recomputed_tokens += tokens.len();
        Ok(hidden)
    }

    fn execute_seam_and_stitch(
        &self,
        ctx: &mut HypicExecCtx<'_>,
        live_tokens: &[TokenId],
        seam_chunk_idx: usize,
        seam_tokens: usize,
        seam_entry: &CachedChunkEntry,
    ) -> Result<SeamOutcome, ModelError> {
        let (hidden, obs) =
            self.run_coalesced_seam(ctx.backend, live_tokens, seam_tokens, seam_entry, ctx.cache)?;
        ctx.report.recomputed_tokens += live_tokens.len();
        ctx.report.seam_tokens_executed += seam_tokens;
        ctx.global_pos += live_tokens.len();
        if let Some((_, ring, _)) = ctx.dflash.as_mut() {
            ring.advance_skipped_prefix(live_tokens.len());
        }
        record_drift(ctx.report, &obs);

        if matches!(ctx.store.drift_guard().evaluate(&obs), DriftVerdict::Accept) {
            let (mut batch, next_idx, added) =
                collect_affine_run(ctx.plan, seam_chunk_idx + 1, ctx.store);
            batch.insert(0, (seam_entry, Some(seam_tokens)));
            self.stitch_chunk_range(ctx.backend, ctx.cache, &batch)?;
            let stitched = (seam_entry.token_len - seam_tokens) + added;
            ctx.report.stitched_tokens += stitched;
            ctx.global_pos += stitched;
            if let Some((_, ring, _)) = ctx.dflash.as_mut() {
                ring.advance_skipped_prefix(stitched);
            }
            Ok(SeamOutcome::Stitched { hidden, next_idx })
        } else {
            ctx.report.fallback_triggered = true;
            let mut last = None;
            let rem_first = &ctx.chunks[seam_chunk_idx][seam_tokens..];
            if !rem_first.is_empty() {
                last = Some(self.run_live_and_count(ctx, rem_first)?);
            }
            for &chunk in &ctx.chunks[seam_chunk_idx + 1..] {
                last = Some(self.run_live_and_count(ctx, chunk)?);
            }
            let hidden =
                last.ok_or_else(|| ModelError::InvalidShape("empty exact suffix fallback".into()))?;
            Ok(SeamOutcome::ExactFallback { hidden })
        }
    }
}

fn collect_full_run(
    plan: &[PlannedChunk],
    chunks: &[&[TokenId]],
    start: usize,
) -> (Vec<TokenId>, usize) {
    let mut end = start;
    let mut tokens = Vec::new();
    while end < plan.len() && plan[end].mode == ChunkReuseMode::FullPrefill {
        tokens.extend_from_slice(chunks[end]);
        end += 1;
    }
    (tokens, end)
}

fn match_seam_chunk<'a>(
    plan: &[PlannedChunk],
    idx: usize,
    store: &'a HypicStore,
) -> Option<(&'a CachedChunkEntry, usize)> {
    let planned = plan.get(idx)?;
    let ChunkReuseMode::SeamThenCompose { seam_tokens } = planned.mode else {
        return None;
    };
    let entry = store.get_chunk(&planned.hash)?;
    entry
        .gdn
        .layers
        .first()
        .is_some_and(|l| l.body.is_some() && l.seam_tokens == seam_tokens)
        .then_some((entry, seam_tokens))
}

fn collect_affine_run<'a>(
    plan: &[PlannedChunk],
    start: usize,
    store: &'a HypicStore,
) -> (Vec<(&'a CachedChunkEntry, Option<usize>)>, usize, usize) {
    let mut batch = Vec::new();
    let mut added = 0usize;
    let mut idx = start;
    while idx < plan.len() && plan[idx].mode == ChunkReuseMode::AffineComposeOnly {
        if let Some(entry) = store.get_chunk(&plan[idx].hash)
            && entry.gdn.layers.first().is_some_and(|l| l.full.is_some())
        {
            batch.push((entry, None));
            added += entry.token_len;
            idx += 1;
        } else {
            break;
        }
    }
    (batch, idx, added)
}
