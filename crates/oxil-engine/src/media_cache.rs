//! LRU cache for encoded `ViT` visual spans and hot-session-aware multimodal prefill dispatch.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use oxil_backend::{ComputeBackend, MlxBackend, TokenId};
use oxil_kv::HypicStore;
use oxil_models::{
    ChatMessage, DFlash2DraftModel, HotMtpState, KvQuantMode, MediaExpansion, ModelError,
    MtpDraftModel, ProcessedMedia, Qwen4MoeModel, ReasoningEffort, VisionSpecialTokens, VisualSpan,
    chunk_qwen4_chat_multimodal, collect_message_media, media_input_key, preprocess_media,
};
use serde_json::Value;

use crate::hot_pool::{HotSessionPool, PoolDecision};
use crate::hot_prefill::{
    HOT_SESSION_HEADROOM, PRE_RESERVE_OUTPUT_CAP, PrefillRun, finish_hot_delta,
};
use crate::reclaim::guard_before_vision_load;
use crate::runtime::WorkerRuntime;
use crate::types::EngineError;

const MAX_CACHED_VISUALS: usize = 16;

#[derive(Clone)]
struct CachedVisual {
    key: [u8; 32],
    expansion: MediaExpansion,
    spans: Vec<VisualSpan>,
}

/// Bounded LRU cache of encoded `Qwen4VisionTower` visual spans (`0 ms` re-encode on follow-up turns).
pub(crate) struct MediaCache {
    entries: VecDeque<CachedVisual>,
    cached_keys: Arc<Mutex<HashSet<[u8; 32]>>>,
}

impl MediaCache {
    pub(crate) fn new(cached_keys: Arc<Mutex<HashSet<[u8; 32]>>>) -> Self {
        Self {
            entries: VecDeque::new(),
            cached_keys,
        }
    }

    fn get(&mut self, key: &[u8; 32]) -> Option<(MediaExpansion, Vec<VisualSpan>)> {
        let idx = self.entries.iter().position(|e| &e.key == key)?;
        let entry = self.entries.remove(idx)?;
        let out = (entry.expansion.clone(), entry.spans.clone());
        self.entries.push_front(entry);
        Some(out)
    }

    fn insert(&mut self, key: [u8; 32], expansion: MediaExpansion, spans: Vec<VisualSpan>) {
        if let Some(idx) = self.entries.iter().position(|e| e.key == key) {
            self.entries.remove(idx);
        }
        self.entries.push_front(CachedVisual {
            key,
            expansion,
            spans,
        });
        let mut evicted = Vec::new();
        while self.entries.len() > MAX_CACHED_VISUALS {
            if let Some(old) = self.entries.pop_back() {
                evicted.push(old.key);
            }
        }
        let mut guard = self
            .cached_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(key);
        for old_key in evicted {
            guard.remove(&old_key);
        }
    }

    /// Evicts every cached visual span and clears the shared predecode key index atomically.
    pub(crate) fn clear(&mut self) -> usize {
        let count = self.entries.len();
        self.entries.clear();
        let mut guard = self
            .cached_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
        count
    }

    #[cfg(test)]
    pub(crate) fn insert_for_test(&mut self, key: [u8; 32], expansion: MediaExpansion) {
        self.insert(key, expansion, Vec::new());
    }
}

pub(crate) struct PreparedMultimodal {
    pub(crate) chunks: Vec<Vec<TokenId>>,
    pub(crate) flat_tokens: Vec<TokenId>,
    pub(crate) visual_spans: Vec<VisualSpan>,
}

/// Preprocesses & encodes any images/videos referenced in `messages`, returning `Ok(None)` when
/// the conversation is purely textual.
///
/// Checks [`MediaCache`] *before* lazily loading `Qwen4VisionTower` so follow-up turns about an
/// already-cached image never reload `893 MB` of ViT weights from disk.
pub(crate) fn prepare_multimodal_inputs(
    rt: &mut WorkerRuntime,
    predecoded: &mut HashMap<[u8; 32], ProcessedMedia>,
    messages: &[ChatMessage],
    tools: &[Value],
    effort: ReasoningEffort,
) -> Result<Option<PreparedMultimodal>, EngineError> {
    let media_list = collect_message_media(messages);
    if media_list.is_empty() {
        return Ok(None);
    }
    let vision_cfg = rt.model.vision_config().cloned().ok_or_else(|| {
        EngineError::InvalidRequest(
            "vision is disabled (--vision off) or this checkpoint has no vision_tower weights"
                .into(),
        )
    })?;

    // Pass 1: gather every `MediaCache` hit before any miss can invoke `guard_before_vision_load`
    // (which may clear stale cache entries to make room for lazy `VisionTower` loading).
    let mut resolved: Vec<Option<(MediaExpansion, Vec<VisualSpan>)>> = vec![None; media_list.len()];
    let mut misses: Vec<(usize, [u8; 32], ProcessedMedia)> = Vec::new();
    for (idx, item) in media_list.iter().enumerate() {
        let key = media_input_key(item);
        if let Some(hit) = rt.media_cache.get(&key) {
            resolved[idx] = Some(hit);
        } else {
            let proc_media = match predecoded.remove(&key) {
                Some(p) => p,
                None => preprocess_media(item, &vision_cfg, &rt.media_cfg)?,
            };
            misses.push((idx, key, proc_media));
        }
    }

    // Pass 2: lazily load `Qwen4VisionTower` once (with projected OOM guard) and encode misses.
    if !misses.is_empty() && !rt.model.vision_resident() {
        guard_before_vision_load(rt)?;
    }
    for (idx, key, proc_media) in misses {
        let vt = rt.model.ensure_vision_loaded(&rt.backend, &rt.model_dir)?;
        rt.vision_resident.store(true, Ordering::Release);
        rt.gpu_active_bytes.store(
            rt.backend.memory_stats().active.as_bytes(),
            Ordering::Relaxed,
        );
        let encoded =
            vt.encode_patches(&rt.backend, &proc_media.patches_f32, proc_media.grid_thw)?;
        let frame_toks = proc_media.frame_tokens();
        let grid_t = proc_media.temporal_blocks();
        let out_h = i32::try_from(vision_cfg.out_hidden_size)
            .map_err(|_| ModelError::InvalidShape("out_hidden_size overflow".into()))?;
        let mut item_spans = Vec::with_capacity(grid_t);
        if grid_t == 1 {
            item_spans.push(VisualSpan {
                embeddings: encoded,
                grid: proc_media.merged_frame_grid,
            });
        } else {
            let mut ev = rt.backend.eval_batch();
            for t in 0..grid_t {
                let s0 = i32::try_from(t * frame_toks)
                    .map_err(|_| ModelError::InvalidShape("frame start overflow".into()))?;
                let s1 = i32::try_from((t + 1) * frame_toks)
                    .map_err(|_| ModelError::InvalidShape("frame end overflow".into()))?;
                let slice = rt.backend.slice(&encoded, &[s0, 0], &[s1, out_h])?;
                ev.push(&slice);
                item_spans.push(VisualSpan {
                    embeddings: slice,
                    grid: proc_media.merged_frame_grid,
                });
            }
            ev.eval()?;
        }
        let exp = MediaExpansion {
            kind: proc_media.kind,
            frame_tokens: frame_toks,
            frame_timestamps: proc_media.frame_timestamps,
        };
        rt.media_cache.insert(key, exp.clone(), item_spans.clone());
        resolved[idx] = Some((exp, item_spans));
    }

    let mut expansions = Vec::with_capacity(media_list.len());
    let mut visual_spans = Vec::new();
    for (exp, spans) in resolved.into_iter().flatten() {
        expansions.push(exp);
        visual_spans.extend(spans);
    }

    let chunks = chunk_qwen4_chat_multimodal(
        &rt.tokenizer,
        messages,
        tools,
        effort,
        &expansions,
        rt.chunk_tokens,
    );
    let flat_tokens: Vec<TokenId> = chunks.iter().flatten().copied().collect();
    Ok(Some(PreparedMultimodal {
        chunks,
        flat_tokens,
        visual_spans,
    }))
}

/// Runs hot-session-aware multimodal prefill: follow-up text turns about an already-prefilled
/// photo/video hit `hot_live` (`~110 ms`, zero `ViT` re-run), and new visuals splice incrementally.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_multimodal_prefill(
    backend: &MlxBackend,
    model: &Qwen4MoeModel,
    mtp: Option<&MtpDraftModel>,
    dflash: Option<&DFlash2DraftModel>,
    model_id: &str,
    kv_mode: KvQuantMode,
    store: &mut HypicStore,
    hot_pool: &mut HotSessionPool,
    prep: &PreparedMultimodal,
    max_tokens: usize,
) -> Result<PrefillRun, EngineError> {
    let chunk_refs: Vec<&[TokenId]> = prep.chunks.iter().map(Vec::as_slice).collect();
    let reserve_total =
        prep.flat_tokens.len() + max_tokens.min(PRE_RESERVE_OUTPUT_CAP) + HOT_SESSION_HEADROOM;
    let sp = model.vision_tokens();

    let (preserve_existing_hot, hot_miss_reason, diverged_at) =
        match hot_pool.decide(&prep.flat_tokens, 0) {
            PoolDecision::HotLive { slot_idx } => {
                let mut hot = hot_pool.take_slot(slot_idx);
                let matched = hot.live_tokens.len();
                let before_spans = count_visual_spans(&prep.flat_tokens[..matched], sp);
                let delta_spans = &prep.visual_spans[before_spans..];
                if delta_spans.is_empty() {
                    return finish_hot_delta(
                        backend,
                        model,
                        mtp,
                        dflash,
                        model_id,
                        kv_mode,
                        store,
                        hot,
                        &chunk_refs,
                        prep.flat_tokens.len(),
                        matched,
                        reserve_total,
                        0,
                        "hot_live",
                        None,
                    );
                }
                let (logits, last_hidden) = model.prefill_multimodal(
                    backend,
                    &prep.flat_tokens[matched..],
                    delta_spans,
                    &mut hot.cache,
                    mtp.zip(hot.mtp_state.as_mut()),
                    dflash.zip(hot.dflash_ring.as_mut()),
                    reserve_total,
                )?;
                return Ok(PrefillRun {
                    logits,
                    last_hidden,
                    cache: hot.cache,
                    mtp_state: hot.mtp_state,
                    dflash_ring: hot.dflash_ring,
                    prefix_reused: matched,
                    stitched: 0,
                    recomputed: prep.flat_tokens.len() - matched,
                    ssd_hydrated: 0,
                    ssd_recorded: 0,
                    ssd_hydrate_ms: 0.0,
                    hot_hit: true,
                    preserve_existing_hot: false,
                    hot_rewind_tokens: 0,
                    cache_mode: "hot_live_mm",
                    hot_miss_reason: "none",
                    diverged_at: None,
                    prior_checkpoints: hot.checkpoints,
                });
            }
            PoolDecision::HotRewind {
                slot_idx,
                cp_idx,
                diverged_at: lcp,
            } => {
                let mut hot = hot_pool.take_slot(slot_idx);
                let matched = hot.checkpoints[cp_idx].token_len;
                let rewind_tokens = hot.live_tokens.len().saturating_sub(matched);
                hot.cache.restore_hot(&hot.checkpoints[cp_idx].snap);
                if let (Some(ms), Some(ms_snap)) = (
                    hot.mtp_state.as_mut(),
                    hot.checkpoints[cp_idx].mtp_snap.as_ref(),
                ) {
                    ms.restore(ms_snap);
                }
                if let (Some(ring), Some(df_snap)) = (
                    hot.dflash_ring.as_mut(),
                    hot.checkpoints[cp_idx].dflash_snap.as_ref(),
                ) {
                    ring.restore(df_snap);
                }
                hot.checkpoints.truncate(cp_idx + 1);
                let before_spans = count_visual_spans(&prep.flat_tokens[..matched], sp);
                let delta_spans = &prep.visual_spans[before_spans..];
                if delta_spans.is_empty() {
                    return finish_hot_delta(
                        backend,
                        model,
                        mtp,
                        dflash,
                        model_id,
                        kv_mode,
                        store,
                        hot,
                        &chunk_refs,
                        prep.flat_tokens.len(),
                        matched,
                        reserve_total,
                        rewind_tokens,
                        "hot_rewind",
                        Some(lcp),
                    );
                }
                let (logits, last_hidden) = model.prefill_multimodal(
                    backend,
                    &prep.flat_tokens[matched..],
                    delta_spans,
                    &mut hot.cache,
                    mtp.zip(hot.mtp_state.as_mut()),
                    dflash.zip(hot.dflash_ring.as_mut()),
                    reserve_total,
                )?;
                return Ok(PrefillRun {
                    logits,
                    last_hidden,
                    cache: hot.cache,
                    mtp_state: hot.mtp_state,
                    dflash_ring: hot.dflash_ring,
                    prefix_reused: matched,
                    stitched: 0,
                    recomputed: prep.flat_tokens.len() - matched,
                    ssd_hydrated: 0,
                    ssd_recorded: 0,
                    ssd_hydrate_ms: 0.0,
                    hot_hit: true,
                    preserve_existing_hot: false,
                    hot_rewind_tokens: rewind_tokens,
                    cache_mode: "hot_rewind_mm",
                    hot_miss_reason: "none",
                    diverged_at: Some(lcp),
                    prior_checkpoints: hot.checkpoints,
                });
            }
            PoolDecision::Miss {
                diverged_at,
                parked_side,
                reason,
            } => {
                // Interactive image/video sessions should occupy a free pool slot so Turn 2+
                // follow-ups about the same visual hit `hot_live` without evicting large text slots.
                // Clear Metal 4 transient residency before evicting cached KV/ring buffers.
                oxil_backend::oxil_metal::clear_transient_residency();
                let keep_parked = parked_side && !hot_pool.has_free_slot();
                let evicted = if keep_parked {
                    hot_pool.evict_lru_for_parked_side(prep.flat_tokens.len(), kv_mode)
                } else {
                    hot_pool.evict_for_new_slot(prep.flat_tokens.len(), kv_mode)
                };
                if evicted {
                    backend.clear_cache();
                }
                (keep_parked, reason, diverged_at)
            }
        };

    let mut cache = model.new_cache_reserved(backend, kv_mode, reserve_total)?;
    let mut mtp_state = mtp.map(|_| HotMtpState::new(kv_mode));
    if let Some(ms) = mtp_state.as_mut() {
        ms.reserve(backend, model, reserve_total)?;
    }
    let mut dflash_ring = dflash.map(DFlash2DraftModel::new_ring);
    let (logits, last_hidden) = model.prefill_multimodal(
        backend,
        &prep.flat_tokens,
        &prep.visual_spans,
        &mut cache,
        mtp.zip(mtp_state.as_mut()),
        dflash.zip(dflash_ring.as_mut()),
        reserve_total,
    )?;

    Ok(PrefillRun {
        logits,
        last_hidden,
        cache,
        mtp_state,
        dflash_ring,
        prefix_reused: 0,
        stitched: 0,
        recomputed: prep.flat_tokens.len(),
        ssd_hydrated: 0,
        ssd_recorded: 0,
        ssd_hydrate_ms: 0.0,
        hot_hit: false,
        preserve_existing_hot,
        hot_rewind_tokens: 0,
        cache_mode: "multimodal",
        hot_miss_reason,
        diverged_at,
        prior_checkpoints: Vec::new(),
    })
}

fn count_visual_spans(tokens: &[TokenId], sp: VisionSpecialTokens) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        let tid = tokens[i].0;
        if tid == sp.image_token_id || tid == sp.video_token_id {
            count += 1;
            while i < tokens.len() && tokens[i].0 == tid {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    count
}
