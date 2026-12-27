//! Multi-slot `HotSessionPool` + `B = 1..32` continuous-batching session manager for Universal
//! Direct Metal 4 models (`Muse Glimmer`, `Qwen3`, `Llama`, `Gemma`, `Qwen2`, `Mistral`).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::Value;

use crate::token_cache::PromptTokenCache;
use crate::univ::hot_pool::{
    EPHEMERAL_SIDE_MAX_TOKENS, FORK_MIN_SHARED_PREFIX, PROTECTED_HOT_MIN_TOKENS,
    UNIV_MAX_BATCH_STREAMS, UnivBatchSlotGuard, UnivCacheMode, UnivEvictChoice, UnivHotPoolConfig,
    UnivPoolStats, UnivPreparedBatchSlot, UnivRoutePlan, UnivYieldOutcome, decide_univ_route,
    is_sliding_rewind_safe, longest_common_prefix, metal_err, select_cost_aware_hot_victim,
    select_univ_eviction_victim,
};
use crate::univ::sample::sample_logits;
use crate::univ::solo::{SoloLoopStop, UnivDecodeState, run_solo_decode_loop};
use crate::univ::{
    UnivFamily, UnivStreamEvent, UniversalConfig, UniversalGenOutcome, UniversalGenParams,
    UniversalModel, render_universal_prompt,
};
use crate::{ChatMessage, ModelError, Qwen4Tokenizer, ReasoningEffort, SplitMix64};

const PREFILL_CHUNK_TOKENS: usize = 1024;

struct UnivHotSlot {
    slot_id: u32,
    tokens: Vec<u32>,
    last_used_tick: u64,
}

struct UnivPoolState {
    hot_slots: Vec<UnivHotSlot>,
    parked_side_slot: Option<u32>,
    tick: u64,
}

/// Multi-slot `HotSessionPool` + `B = 1..32` continuous-batching session manager for Universal
/// Direct Metal 4 models (`Muse Glimmer`, `Qwen3`, `Llama`, `Gemma`, `Qwen2`, `Mistral`).
///
/// Immutable metadata (`config`, `tokenizer`) is accessible lock-free so HTTP handlers tokenize
/// prompts concurrently while the GPU worker executes batch steps.
pub struct UnivSessionManager {
    model: Arc<UniversalModel>,
    cfg: UnivHotPoolConfig,
    sliding_rewind_limit: Option<(usize, usize)>,
    pool: Mutex<UnivPoolState>,
    prompt_tok_cache: Mutex<PromptTokenCache>,
    hot_slot_count: AtomicUsize,
    parked_active: AtomicBool,
    cached_kv_bytes: AtomicU64,
}

impl UnivSessionManager {
    /// Creates a new multi-slot session manager wrapping a loaded [`UniversalModel`].
    #[must_use]
    pub fn new(model: Arc<UniversalModel>, cfg: UnivHotPoolConfig) -> Self {
        let cfg = UnivHotPoolConfig {
            max_slots: cfg.max_slots.clamp(1, 4),
            max_pool_bytes: cfg.max_pool_bytes.max(512 * 1024 * 1024),
        };
        let sliding_rewind_limit = model
            .config
            .layer_schedule
            .iter()
            .filter(|s| s.is_sliding && s.sliding_window > 0)
            .map(|s| {
                let w = s.sliding_window as usize;
                let req = w.saturating_add(1024);
                let mut cap = 1024usize;
                while cap < req {
                    cap <<= 1;
                }
                (cap, cap.saturating_sub(w))
            })
            .min_by_key(|&(_, margin)| margin);
        let init_kv = model.kv_cache_bytes();
        Self {
            model,
            cfg,
            sliding_rewind_limit,
            pool: Mutex::new(UnivPoolState {
                hot_slots: Vec::with_capacity(cfg.max_slots),
                parked_side_slot: None,
                tick: 0,
            }),
            prompt_tok_cache: Mutex::new(PromptTokenCache::new()),
            hot_slot_count: AtomicUsize::new(0),
            parked_active: AtomicBool::new(false),
            cached_kv_bytes: AtomicU64::new(init_kv),
        }
    }

    /// Underlying shared [`UniversalModel`].
    #[must_use]
    pub const fn model(&self) -> &Arc<UniversalModel> {
        &self.model
    }

    /// Lock-free model configuration reference.
    #[must_use]
    pub fn config(&self) -> &UniversalConfig {
        &self.model.config
    }

    /// Detected checkpoint weight format (`"gguf"`, `"fp8"`, or `"mlx"`).
    #[must_use]
    pub fn model_format(&self) -> &'static str {
        self.model.model_format()
    }

    /// Lock-free tokenizer reference.
    #[must_use]
    pub fn tokenizer(&self) -> &Qwen4Tokenizer {
        &self.model.tokenizer
    }

    /// Chat prompt tokenization using the model's exact family chat template, accelerated by
    /// safe-boundary [`PromptTokenCache`] prefix reuse across multi-turn 64K+ sessions.
    #[must_use]
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Value]>,
        effort: ReasoningEffort,
        enable_thinking: bool,
    ) -> (Vec<u32>, bool) {
        let has_tools = tools.is_some_and(|t| !t.is_empty());
        let prefilled_user =
            self.model.config.family == UnivFamily::MuseGlimmer && !enable_thinking && !has_tools;
        let prompt = render_universal_prompt(
            self.model.config.family,
            messages,
            tools,
            effort,
            enable_thinking,
        );
        let toks = match self.prompt_tok_cache.lock() {
            Ok(mut cache) => cache.encode_segment(&self.model.tokenizer, &prompt, true),
            Err(_) => self.model.tokenizer.encode_segment(&prompt, true),
        };
        (toks.into_iter().map(|t| t.0).collect(), prefilled_user)
    }

    /// Lock-free live `HotSessionPool` snapshot for `/health`.
    #[must_use]
    pub fn pool_stats(&self) -> UnivPoolStats {
        UnivPoolStats {
            hot_slots: self.hot_slot_count.load(Ordering::Acquire),
            max_slots: self.cfg.max_slots,
            parked_side_active: self.parked_active.load(Ordering::Acquire),
            total_kv_bytes: self.cached_kv_bytes.load(Ordering::Acquire),
        }
    }

    /// Estimates exact Metal KV bytes needed for one Universal slot at capacity `cap` tokens.
    #[must_use]
    pub fn est_slot_kv_bytes(&self, cap: usize) -> u64 {
        let cfg = &self.model.config;
        let bf16_row_b = (cfg.head_dim * cfg.num_kv_heads * 4) as u64;
        let head_b = match self.model.engine().kv_mode_name() {
            "bf16" => cfg.head_dim * 2,
            "tq4" => cfg.head_dim / 2 + (cfg.head_dim / 32) * 2,
            _ => ((cfg.head_dim / 2 + (cfg.head_dim / 32) * 4) + 15) & !15,
        };
        let full_row_b = (head_b * cfg.num_kv_heads * 2) as u64;
        let swa_bf16 = oxil_metal::probe_caps().recommended_working_set_bytes >= (26u64 << 30);
        cfg.layer_schedule
            .iter()
            .map(|s| {
                if s.is_sliding && s.sliding_window > 0 {
                    // Sliding-window layers stay in lossless BF16 on >=36 GB Macs, compact 4-bit KV on <=32 GB Macs,
                    // matching Metal's upfront `next_pow2(sliding_window + 1024)` ring allocation.
                    let row_b = if swa_bf16 { bf16_row_b } else { full_row_b };
                    let ring_cap = (s.sliding_window as usize)
                        .saturating_add(1024)
                        .next_power_of_two() as u64;
                    ring_cap.saturating_mul(row_b)
                } else {
                    (cap as u64).saturating_mul(full_row_b)
                }
            })
            .sum()
    }

    /// Evicts idle pooled slots to free RAM, dropping `parked_side_slot` FIRST and cheaper idle slots before large sessions.
    pub fn evict_idle_for_headroom(&self, need_bytes: u64) {
        let Ok(mut st) = self.pool.lock() else {
            return;
        };
        let (eng, mut freed) = (self.model.engine(), 0u64);
        while freed < need_bytes {
            let meta = slot_meta(&st.hot_slots);
            let id = match select_univ_eviction_victim(st.parked_side_slot.is_some(), &meta, None) {
                Some(UnivEvictChoice::ParkedSide) => st.parked_side_slot.take(),
                Some(UnivEvictChoice::HotSlot(idx)) => Some(st.hot_slots.remove(idx).slot_id),
                None => None,
            };
            let Some(sid) = id else {
                break;
            };
            freed = freed.saturating_add(eng.slot_mem_bytes(sid).unwrap_or(0));
            let _ = eng.slot_destroy(sid);
        }
        self.refresh_stats(&st);
    }

    fn refresh_stats(&self, st: &UnivPoolState) {
        self.hot_slot_count
            .store(st.hot_slots.len(), Ordering::Release);
        self.parked_active
            .store(st.parked_side_slot.is_some(), Ordering::Release);
        self.cached_kv_bytes
            .store(self.model.kv_cache_bytes(), Ordering::Release);
    }

    fn evict_if_over_budget(&self, st: &mut UnivPoolState, protected_slot_id: Option<u32>) {
        let eng = self.model.engine();
        loop {
            let over_count = st.hot_slots.len() > self.cfg.max_slots;
            let parked_bytes = st
                .parked_side_slot
                .map_or(0, |id| eng.slot_mem_bytes(id).unwrap_or(0));
            let hot_bytes: u64 = st
                .hot_slots
                .iter()
                .map(|s| eng.slot_mem_bytes(s.slot_id).unwrap_or(0))
                .sum();
            let over_bytes = st.hot_slots.len() > 1
                && hot_bytes.saturating_add(parked_bytes) > self.cfg.max_pool_bytes;
            if !over_count && !over_bytes {
                break;
            }
            if over_bytes && let Some(id) = st.parked_side_slot.take() {
                let _ = eng.slot_destroy(id);
                continue;
            }
            let meta = slot_meta(&st.hot_slots);
            let Some(v_idx) = select_cost_aware_hot_victim(&meta, protected_slot_id) else {
                break;
            };
            let evicted = st.hot_slots.remove(v_idx);
            let _ = eng.slot_destroy(evicted.slot_id);
        }
    }

    /// Executes one lockstep Direct Metal 4 continuous-batching decode step across `slot_ids`.
    pub fn forward_batch_step(
        &self,
        slot_ids: &[u32],
        tokens: &[u32],
        need_logits: bool,
        logits_buf: &mut Vec<f32>,
    ) -> Result<Vec<u32>, ModelError> {
        let batch_n = slot_ids.len();
        if batch_n == 0 || batch_n > UNIV_MAX_BATCH_STREAMS || tokens.len() != batch_n {
            return Err(ModelError::InvalidShape(format!(
                "invalid Universal batch size {batch_n} (expected 1..={UNIV_MAX_BATCH_STREAMS})"
            )));
        }
        let need_len = if need_logits {
            batch_n.saturating_mul(self.model.config.vocab_size)
        } else {
            0
        };
        if logits_buf.len() < need_len {
            logits_buf.resize(need_len, 0.0);
        }
        let out_slice = need_logits.then(|| &mut logits_buf[..need_len]);
        let res = self
            .model
            .engine()
            .forward_batch(slot_ids, tokens, out_slice)
            .map_err(metal_err)?;
        self.cached_kv_bytes
            .store(self.model.kv_cache_bytes(), Ordering::Release);
        Ok(res)
    }

    fn prefill_slot_suffix<C: Fn() -> bool>(
        &self,
        slot_id: u32,
        prompt_ids: &[u32],
        start_pos: usize,
        capture_dflash_taps: bool,
        need_logits: bool,
        is_cancelled: &C,
    ) -> Result<Option<(u32, Vec<f32>)>, ModelError> {
        let total = prompt_ids.len();
        if start_pos >= total {
            return Err(ModelError::InvalidShape(
                "prefill_slot_suffix requires >= 1 uncached token".into(),
            ));
        }
        let eng = self.model.engine();
        eng.slot_bind(slot_id).map_err(metal_err)?;
        let reserve_cap = u32::try_from(total.saturating_add(512)).unwrap_or(u32::MAX);
        eng.slot_reserve_kv(slot_id, reserve_cap)
            .map_err(metal_err)?;
        let mut logits = if need_logits {
            vec![0.0_f32; self.model.config.vocab_size]
        } else {
            Vec::new()
        };
        let dflash_tail = if capture_dflash_taps && eng.has_dflash() {
            2048 + PREFILL_CHUNK_TOKENS
        } else {
            0
        };
        let mut pos = start_pos;
        let mut next_tok = 0u32;
        while pos < total {
            if is_cancelled() {
                return Ok(None);
            }
            let end = (pos + PREFILL_CHUNK_TOKENS).min(total);
            let is_last = end == total;
            let capture = dflash_tail > 0 && (total - pos <= dflash_tail);
            let out_opt = (is_last && need_logits).then_some(logits.as_mut_slice());
            next_tok = eng
                .prefill_chunk(&prompt_ids[pos..end], capture, out_opt)
                .map_err(metal_err)?;
            pos = end;
        }
        self.cached_kv_bytes
            .store(self.model.kv_cache_bytes(), Ordering::Release);
        Ok(Some((next_tok, logits)))
    }

    fn acquire_solo_slot(
        &self,
        prompt_ids: &[u32],
        has_dflash: bool,
    ) -> Result<(u32, usize, UnivCacheMode, bool), ModelError> {
        let eng = self.model.engine();
        let mut st = self.pool.lock().map_err(|_| lock_err())?;
        let views: Vec<&[u32]> = st.hot_slots.iter().map(|s| s.tokens.as_slice()).collect();
        let plan = decide_univ_route(
            prompt_ids,
            &views,
            self.cfg.max_slots,
            self.sliding_rewind_limit,
        );
        match plan {
            UnivRoutePlan::HotLive {
                slot_idx,
                matched_len,
            } => {
                let s = st.hot_slots.remove(slot_idx);
                Ok((s.slot_id, matched_len, UnivCacheMode::HotLive, false))
            }
            UnivRoutePlan::HotEscRewind {
                slot_idx,
                matched_len,
                ..
            } => {
                let s = st.hot_slots.remove(slot_idx);
                eng.slot_truncate(s.slot_id, u32::try_from(matched_len).unwrap_or(u32::MAX))
                    .map_err(metal_err)?;
                let actual = eng.slot_kv_pos(s.slot_id).unwrap_or(0) as usize;
                let mode = if actual > 0 {
                    UnivCacheMode::HotEscRewind
                } else {
                    UnivCacheMode::Cold
                };
                Ok((s.slot_id, actual, mode, false))
            }
            UnivRoutePlan::HotFork {
                src_slot_idx,
                matched_len,
            } => {
                let src_id = st.hot_slots[src_slot_idx].slot_id;
                self.evict_if_over_budget(&mut st, Some(src_id));
                let init_cap = u32::try_from(prompt_ids.len() + 512)
                    .unwrap_or(1_048_576)
                    .clamp(512, 1_048_576);
                let dst_id = eng.slot_create(init_cap, has_dflash).map_err(metal_err)?;
                let cloned = eng
                    .slot_clone_prefix(
                        src_id,
                        dst_id,
                        u32::try_from(matched_len).unwrap_or(u32::MAX),
                    )
                    .unwrap_or(false);
                let (reused, mode) = if cloned {
                    (matched_len, UnivCacheMode::HotFork)
                } else {
                    (0, UnivCacheMode::Cold)
                };
                Ok((dst_id, reused, mode, false))
            }
            UnivRoutePlan::ParkedSide => {
                let sid = if let Some(id) = st.parked_side_slot.take() {
                    eng.slot_reset(id).map_err(metal_err)?;
                    id
                } else {
                    eng.slot_create(2048, has_dflash).map_err(metal_err)?
                };
                Ok((sid, 0, UnivCacheMode::ParkedSide, true))
            }
            UnivRoutePlan::Cold => {
                self.evict_if_over_budget(&mut st, None);
                let init_cap = u32::try_from(prompt_ids.len() + 512)
                    .unwrap_or(1_048_576)
                    .clamp(512, 1_048_576);
                let sid = if st.hot_slots.len() >= self.cfg.max_slots {
                    let meta = slot_meta(&st.hot_slots);
                    let victim = select_cost_aware_hot_victim(&meta, None).unwrap_or(0);
                    let recycled = st.hot_slots.remove(victim).slot_id;
                    eng.slot_reset(recycled).map_err(metal_err)?;
                    recycled
                } else {
                    eng.slot_create(init_cap, has_dflash).map_err(metal_err)?
                };
                Ok((sid, 0, UnivCacheMode::Cold, false))
            }
        }
    }

    /// Runs the zero-regression `B = 1` `HotSessionPool` + `DFlash2` solo fast path.
    ///
    /// Yields cleanly at the next committed step boundary if `should_yield()` returns `true`,
    /// transferring the live slot and full [`UnivDecodeState`] into `B >= 2` batching with zero
    /// dropped tokens or re-prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_solo_yieldable<F, C, Y>(
        &self,
        prompt_ids: &[u32],
        prefilled_user: bool,
        params: &UniversalGenParams,
        mut on_event: F,
        is_cancelled: C,
        should_yield: Y,
    ) -> Result<UnivYieldOutcome, ModelError>
    where
        F: FnMut(UnivStreamEvent),
        C: Fn() -> bool,
        Y: Fn() -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(ModelError::InvalidShape("empty prompt_ids".into()));
        }
        let t_start = Instant::now();
        let eng = self.model.engine();
        let has_dflash = eng.has_dflash();
        let (slot_id, reused_len, cache_mode, is_parked_side) =
            self.acquire_solo_slot(prompt_ids, has_dflash)?;

        let guard = UnivBatchSlotGuard::from_raw(Arc::clone(&self.model), slot_id);
        let has_penalty = params.presence_penalty.is_finite() && params.presence_penalty != 0.0;
        let fast_greedy = params.temperature <= 1e-5 && !has_penalty;

        let Some((first_greedy, first_logits)) = self.prefill_slot_suffix(
            guard.slot_id(),
            prompt_ids,
            reused_len,
            has_dflash,
            !fast_greedy,
            &is_cancelled,
        )?
        else {
            drop(guard);
            let st = self.pool.lock().map_err(|_| lock_err())?;
            self.refresh_stats(&st);
            drop(st);
            let empty = UniversalGenOutcome {
                parsed: crate::univ::UnivParsedCompletion::default(),
                completion_token_ids: Vec::new(),
                prompt_tokens: prompt_ids.len(),
                cached_tokens: reused_len,
                completion_tokens: 0,
                ttft_ms: t_start.elapsed().as_secs_f64() * 1000.0,
                decode_tok_s: 0.0,
                mean_accept_len: 1.0,
                draft_ms: 0.0,
                verify_ms: 0.0,
                verify_steps: 0,
                block_size: 1,
                finish_reason: "stop",
                kv_cache_bytes: self.model.kv_cache_bytes(),
            };
            return Ok(UnivYieldOutcome::Completed {
                outcome: empty,
                cache_mode,
            });
        };

        let mut rng = SplitMix64::new(params.seed.unwrap_or_else(seed_from_clock));
        let first_tok = if fast_greedy {
            first_greedy
        } else {
            sample_logits(
                &first_logits,
                params.temperature,
                params.top_p,
                params.top_k,
                params.min_p,
                params.presence_penalty,
                None,
                &[],
                &mut rng,
            )
        };
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let mut decode_state = UnivDecodeState::new_after_prefill(
            &self.model.config,
            &self.model.tokenizer,
            prompt_ids,
            reused_len,
            prefilled_user,
            first_tok,
            rng,
            params,
            ttft_ms,
            &mut on_event,
        );

        let stop = run_solo_decode_loop(
            eng,
            &self.model.config,
            &self.model.tokenizer,
            params,
            &mut decode_state,
            &mut on_event,
            &is_cancelled,
            &should_yield,
        )?;

        match stop {
            SoloLoopStop::Yielded => Ok(UnivYieldOutcome::Yielded {
                batch_slot: guard,
                state: decode_state,
                is_parked_side,
            }),
            SoloLoopStop::Finished => {
                let kv_bytes = self.model.kv_cache_bytes();
                let (outcome, final_tokens) =
                    decode_state.finalize(&self.model.config, kv_bytes, &mut on_event);
                self.return_slot_to_pool(guard, final_tokens, is_parked_side);
                Ok(UnivYieldOutcome::Completed {
                    outcome,
                    cache_mode,
                })
            }
        }
    }

    /// Resumes an active batch slot (`B >= 2 -> B = 1` demotion) back inside the `DFlash2` solo
    /// fast path when all peer streams have finished.
    #[allow(clippy::too_many_arguments)]
    pub fn resume_batch_slot_solo<F, C, Y>(
        &self,
        batch_slot: UnivBatchSlotGuard,
        mut state: UnivDecodeState,
        is_parked_side: bool,
        params: &UniversalGenParams,
        mut on_event: F,
        is_cancelled: C,
        should_yield: Y,
    ) -> Result<UnivYieldOutcome, ModelError>
    where
        F: FnMut(UnivStreamEvent),
        C: Fn() -> bool,
        Y: Fn() -> bool,
    {
        let eng = self.model.engine();
        eng.slot_bind(batch_slot.slot_id()).map_err(metal_err)?;
        let stop = run_solo_decode_loop(
            eng,
            &self.model.config,
            &self.model.tokenizer,
            params,
            &mut state,
            &mut on_event,
            &is_cancelled,
            &should_yield,
        )?;
        match stop {
            SoloLoopStop::Yielded => Ok(UnivYieldOutcome::Yielded {
                batch_slot,
                state,
                is_parked_side,
            }),
            SoloLoopStop::Finished => {
                let kv_bytes = self.model.kv_cache_bytes();
                let (outcome, final_tokens) =
                    state.finalize(&self.model.config, kv_bytes, &mut on_event);
                self.return_slot_to_pool(batch_slot, final_tokens, is_parked_side);
                Ok(UnivYieldOutcome::Completed {
                    outcome,
                    cache_mode: UnivCacheMode::HotLive,
                })
            }
        }
    }

    /// Allocates an isolated RAII batch slot, clones the longest matching prefix (`HotFork`) from
    /// any persistent `HotSlot` OR active batch slot (`active_prefixes`), and prefills the
    /// remaining suffix with cooperative cancellation.
    pub fn prepare_batch_slot<C: Fn() -> bool>(
        &self,
        prompt_ids: &[u32],
        active_prefixes: &[(u32, &[u32])],
        need_logits: bool,
        is_cancelled: C,
    ) -> Result<Option<UnivPreparedBatchSlot>, ModelError> {
        if prompt_ids.is_empty() {
            return Err(ModelError::InvalidShape("empty prompt_ids".into()));
        }
        let t0 = Instant::now();
        {
            let mut st = self.pool.lock().map_err(|_| lock_err())?;
            self.evict_if_over_budget(&mut st, None);
        }
        let init_cap = u32::try_from(prompt_ids.len() + 256)
            .unwrap_or(1_048_576)
            .clamp(512, 1_048_576);
        let with_dflash = self.model.engine().has_dflash() && active_prefixes.len() < 16;
        let guard = UnivBatchSlotGuard::create(Arc::clone(&self.model), init_cap, with_dflash)?;
        let (fork_candidate, is_parked_side) =
            self.find_best_fork_prefix(prompt_ids, active_prefixes)?;

        let mut reused_tokens = 0usize;
        if let Some((src_slot_id, matched_len)) = fork_candidate {
            let cloned = self
                .model
                .engine()
                .slot_clone_prefix(
                    src_slot_id,
                    guard.slot_id(),
                    u32::try_from(matched_len).unwrap_or(u32::MAX),
                )
                .unwrap_or(false);
            if cloned {
                reused_tokens = matched_len;
            }
        }

        let Some((first_argmax, first_logits)) = self.prefill_slot_suffix(
            guard.slot_id(),
            prompt_ids,
            reused_tokens,
            with_dflash,
            need_logits,
            &is_cancelled,
        )?
        else {
            drop(guard);
            self.cached_kv_bytes
                .store(self.model.kv_cache_bytes(), Ordering::Release);
            return Ok(None);
        };

        Ok(Some(UnivPreparedBatchSlot {
            slot: guard,
            first_argmax,
            first_logits,
            reused_tokens,
            prefill_ms: t0.elapsed().as_secs_f64() * 1000.0,
            is_parked_side,
        }))
    }

    /// Searches persistent `HotSlot`s and `active_prefixes` for the longest safe `HotFork` prefix.
    pub fn find_best_fork_prefix(
        &self,
        prompt_ids: &[u32],
        active_prefixes: &[(u32, &[u32])],
    ) -> Result<(Option<(u32, usize)>, bool), ModelError> {
        let st = self.pool.lock().map_err(|_| lock_err())?;
        let has_protected = st
            .hot_slots
            .iter()
            .any(|s| s.tokens.len() >= PROTECTED_HOT_MIN_TOKENS)
            || active_prefixes
                .iter()
                .any(|(_, t)| t.len() >= PROTECTED_HOT_MIN_TOKENS);
        let parked = has_protected && prompt_ids.len() <= EPHEMERAL_SIDE_MAX_TOKENS;
        let mut best: Option<(u32, usize)> = None;
        for (sid, toks) in st
            .hot_slots
            .iter()
            .map(|s| (s.slot_id, s.tokens.as_slice()))
            .chain(active_prefixes.iter().copied())
        {
            let lcp =
                longest_common_prefix(toks, prompt_ids).min(prompt_ids.len().saturating_sub(1));
            if lcp >= FORK_MIN_SHARED_PREFIX
                && is_sliding_rewind_safe(toks.len(), lcp, self.sliding_rewind_limit)
                && best.is_none_or(|(_, b)| lcp > b)
            {
                best = Some((sid, lcp));
            }
        }
        Ok((best, parked))
    }

    /// Commits a finished batch slot back into `HotSessionPool` if valuable (so Turn 2 of every
    /// parallel sub-agent hits `HotLive`), or drops it to immediately reclaim unified RAM.
    pub fn commit_batch_slot(
        &self,
        slot: UnivBatchSlotGuard,
        tokens: Vec<u32>,
        is_parked_side: bool,
    ) {
        self.return_slot_to_pool(slot, tokens, is_parked_side);
    }

    fn return_slot_to_pool(
        &self,
        slot: UnivBatchSlotGuard,
        tokens: Vec<u32>,
        is_parked_side: bool,
    ) {
        let Ok(mut st) = self.pool.lock() else {
            return;
        };
        let eng = self.model.engine();
        if is_parked_side {
            if st.parked_side_slot.is_none() {
                let raw = slot.into_raw_slot_id();
                let _ = eng.slot_reset(raw);
                st.parked_side_slot = Some(raw);
            } else {
                drop(slot);
            }
            self.refresh_stats(&st);
            return;
        }
        if tokens.len() < 16 {
            drop(slot);
            self.refresh_stats(&st);
            return;
        }
        if st.hot_slots.len() >= self.cfg.max_slots
            && tokens.len() < PROTECTED_HOT_MIN_TOKENS
            && st
                .hot_slots
                .iter()
                .all(|s| s.tokens.len() >= PROTECTED_HOT_MIN_TOKENS)
        {
            drop(slot);
            self.refresh_stats(&st);
            return;
        }
        if let Some(dup_idx) = st
            .hot_slots
            .iter()
            .position(|s| s.tokens.len() <= tokens.len() && tokens.starts_with(&s.tokens))
        {
            let old = st.hot_slots.remove(dup_idx);
            let _ = eng.slot_destroy(old.slot_id);
        }
        st.tick = st.tick.saturating_add(1);
        let tick = st.tick;
        let raw_id = slot.into_raw_slot_id();
        st.hot_slots.push(UnivHotSlot {
            slot_id: raw_id,
            tokens,
            last_used_tick: tick,
        });
        self.evict_if_over_budget(&mut st, Some(raw_id));
        self.refresh_stats(&st);
    }
}

impl Drop for UnivSessionManager {
    fn drop(&mut self) {
        if let Ok(mut st) = self.pool.lock() {
            let eng = self.model.engine();
            for s in st.hot_slots.drain(..) {
                let _ = eng.slot_destroy(s.slot_id);
            }
            if let Some(id) = st.parked_side_slot.take() {
                let _ = eng.slot_destroy(id);
            }
        }
    }
}

fn slot_meta(slots: &[UnivHotSlot]) -> Vec<(u32, usize, u64)> {
    slots
        .iter()
        .map(|s| (s.slot_id, s.tokens.len(), s.last_used_tick))
        .collect()
}

fn lock_err() -> ModelError {
    ModelError::InvalidShape("Universal HotSessionPool lock poisoned".into())
}

fn seed_from_clock() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(42, |d| d.as_secs() ^ u64::from(d.subsec_nanos()))
}
