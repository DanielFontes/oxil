//! Multi-session `HotSessionPool` (`4` live slots + `parked_side` + `< 0.5 ms` `Esc` rewind
//! + `HotFork`) and persistent `NVMe` SSD prefix cache (`M5S1`) for Mistral 5 (`NemoChonk`).
//!
//! All slots share the immutable Stage 0..N weight residency sets (`Tier 1`) and isolated
//! 8-bucket KV/GDP residency sets (`Tier 3`), eliminating IOGPU re-wiring stalls on slot switch.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use oxil_kv::M5NvmeStore;
use oxil_metal::mistral5::M5StateLayout;

use crate::ModelError;
use crate::mistral5::Mistral5Model;
use crate::mistral5::chunking::{M5PromptChunk, MIN_M5_CHUNK_TOKENS};
pub(crate) use crate::mistral5::hot_pool_route::{
    M5RoutePlan, SlotRouteView, decide_m5_route, media_spans_match,
};

const DEFAULT_MAX_SLOTS: usize = 4;
const DEFAULT_MAX_CHECKPOINTS: usize = 3;
const DEFAULT_MAX_POOL_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const DEFAULT_SSD_MAX_BYTES: u64 = 12 * 1024 * 1024 * 1024;
const M5_GDP_SLOT_BASE_BYTES: u64 = 32 * 1024 * 1024;

/// Computes a RAM-aware unified-memory budget for Mistral 5's `HotSessionPool`.
///
/// Mistral 5 (`95B-A7B`) weights occupy `~44 GiB` (`Q3-MTP`) to `~55 GiB` (`MXFP4`), so on
/// 64 GB Macs capping pooled hot KV at `1.6 GiB` holds a full `268K` slot (`1.28 GiB`) or
/// multiple `64K` slots while evicting stale `128K-268K` slots before they stack into swap.
#[must_use]
pub const fn default_m5_hot_pool_bytes(phys_ram_bytes: u64) -> u64 {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    if phys_ram_bytes == 0 {
        2 * GIB
    } else if phys_ram_bytes >= 192 * GIB {
        12 * GIB
    } else if phys_ram_bytes >= 96 * GIB {
        4 * GIB
    } else if phys_ram_bytes >= 60 * GIB {
        1_600 * MIB
    } else {
        GIB
    }
}

/// Cache resolution path taken for a Mistral 5 request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum M5CacheMode {
    /// Exact prefix continuation on an existing live Metal slot (`0` rewind).
    HotLive,
    /// Instant `< 0.5 ms` in-place rewind to an earlier GDP checkpoint (`Esc` / retry).
    HotEscRewind,
    /// Cloned prefix from a live slot/checkpoint into a new slot (parent untouched).
    HotFork,
    /// Short ephemeral side call isolated in a dedicated slot (long hot sessions protected).
    ParkedSide,
    /// Cold or evicted prompt hydrated in parallel from `M5S1` NVMe SSD store.
    SsdPrefixRestore,
    /// Mid-context edit stitched via HYPIC-M5 (Step 4).
    HypicStitch,
    /// Full prefill from position `0`.
    #[default]
    Cold,
}

impl M5CacheMode {
    /// Canonical lowercase label for telemetry and `/health` JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HotLive => "hot_live",
            Self::HotEscRewind => "hot_rewind",
            Self::HotFork => "hot_fork",
            Self::ParkedSide => "parked_side",
            Self::SsdPrefixRestore => "prefix_restore",
            Self::HypicStitch => "hypic_stitch",
            Self::Cold => "cold",
        }
    }
}

/// Configuration for [`Mistral5SessionManager`].
#[derive(Debug, Clone)]
pub struct M5HotPoolConfig {
    /// Maximum concurrent hot session slots retained in unified RAM (default `4`).
    pub max_slots: usize,
    /// Maximum pre-decode GDP checkpoints per hot slot (`27.10 MiB` each, default `3`).
    pub max_checkpoints: usize,
    /// Soft unified RAM budget across all pooled hot slots in bytes (default `4 GiB`).
    pub max_pool_bytes: u64,
    /// Deterministic chunk size in tokens for NVMe `M5S1` prefix persistence (`>= 512`).
    pub chunk_tokens: usize,
    /// Optional NVMe cache root directory (stores chunks under `<dir>/m5s1/`).
    pub ssd_cache_dir: Option<PathBuf>,
    /// Maximum NVMe SSD disk usage in bytes (`0` = unlimited, default `12 GiB`).
    pub ssd_max_bytes: u64,
}

impl Default for M5HotPoolConfig {
    fn default() -> Self {
        Self {
            max_slots: DEFAULT_MAX_SLOTS,
            max_checkpoints: DEFAULT_MAX_CHECKPOINTS,
            max_pool_bytes: DEFAULT_MAX_POOL_BYTES,
            chunk_tokens: 4096,
            ssd_cache_dir: None,
            ssd_max_bytes: DEFAULT_SSD_MAX_BYTES,
        }
    }
}

/// Prefill & cache telemetry returned for every request executed by [`Mistral5SessionManager`].
#[derive(Debug, Clone, Default)]
pub struct M5PrefillReport {
    /// Active Metal `slot_id` that executed the request.
    pub slot_id: u32,
    /// Cache resolution mode used for this turn.
    pub cache_mode: M5CacheMode,
    /// Total prompt token count.
    pub prompt_tokens: usize,
    /// Total prompt tokens satisfied without recomputation (hot + SSD + stitched).
    pub cached_tokens: usize,
    /// Prompt tokens reused as an exact contiguous prefix.
    pub prefix_reused_tokens: usize,
    /// Prompt tokens reused via HYPIC-M5 stitching (Step 4).
    pub stitched_tokens: usize,
    /// Prompt tokens freshly prefilled on GPU.
    pub recomputed_tokens: usize,
    /// Number of `M5S1` chunks hydrated from NVMe SSD.
    pub ssd_hydrated_chunks: usize,
    /// Number of new `M5S1` chunks queued to NVMe SSD during this turn.
    pub ssd_recorded_chunks: usize,
    /// Wall-clock milliseconds spent hydrating from NVMe SSD.
    pub ssd_hydrate_ms: f64,
    /// Wall-clock milliseconds spent in GPU prefill (excluding SSD hydration).
    pub prefill_ms: f64,
    /// Whether an in-RAM hot session slot was hit (`HotLive`, `HotEscRewind`, or `HotFork`).
    pub hot_session_hit: bool,
    /// Whether this request ran in the isolated ephemeral `parked_side` slot.
    pub parked_side: bool,
    /// Number of tokens discarded by `HotEscRewind` (`0` otherwise).
    pub hot_rewind_tokens: usize,
    /// Number of candidate HYPIC-M5 suffix chunks rejected fail-closed by `DriftGuard`.
    pub hypic_drift_fallbacks: usize,
    /// Observed early DSA seam KV drift on the last HYPIC-M5 probe (`0.0` if no probe ran).
    pub hypic_seam_kv_early: f32,
    /// Observed mean 4-layer GDP `DeltaS` drift on the last HYPIC-M5 probe (`0.0` if no probe ran).
    pub hypic_gdp_delta_s: f32,
    /// Whether the request was cancelled before finishing prefill.
    pub cancelled_in_prefill: bool,
}

/// Live pool and SSD status snapshot for `/health` and diagnostics.
#[derive(Debug, Clone, Copy, Default)]
pub struct M5PoolStats {
    /// Active hot slots currently populated.
    pub hot_slots_active: usize,
    /// Configured maximum hot slots.
    pub hot_slots_max: usize,
    /// Total unified RAM bytes held by hot + parked slots (KV + GDP + checkpoints).
    pub hot_pool_bytes: u64,
    /// Whether the isolated `parked_side` slot is allocated.
    pub parked_side_active: bool,
    /// Whether the persistent `M5S1` NVMe SSD store is enabled.
    pub ssd_enabled: bool,
    /// Number of `M5S1` chunks indexed on NVMe SSD for the current model.
    pub ssd_chunk_count: usize,
    /// Total bytes stored on NVMe SSD for the current model.
    pub ssd_total_bytes: u64,
    /// Tokens processed so far during an active GPU prefill (`0` when idle).
    pub prefill_tokens_done: usize,
    /// Total prompt tokens for the active GPU prefill (`0` when idle).
    pub prefill_tokens_total: usize,
}

#[derive(Clone)]
pub(crate) struct M5GdpCheckpoint {
    pub(crate) len: usize,
    pub(crate) mtp_kv_pos: u32,
    pub(crate) gdp_bytes: Vec<u8>,
}

pub(crate) struct M5HotSlot {
    pub(crate) slot_id: u32,
    pub(crate) tokens: Vec<u32>,
    /// `(first_img_tok_pos, media_hash)` for every image in `tokens` (prevents same-grid collisions).
    pub(crate) media_spans: Vec<(usize, [u8; 32])>,
    pub(crate) checkpoints: Vec<M5GdpCheckpoint>,
    pub(crate) last_used: u64,
    pub(crate) gpu_mem_bytes: u64,
}

impl M5HotSlot {
    pub(crate) fn total_bytes(&self) -> u64 {
        let cp_bytes: u64 = self
            .checkpoints
            .iter()
            .map(|c| u64::try_from(c.gdp_bytes.len()).unwrap_or(0))
            .sum();
        self.gpu_mem_bytes.saturating_add(cp_bytes)
    }

    pub(crate) fn push_checkpoint(&mut self, cp: M5GdpCheckpoint, max_checkpoints: usize) {
        if max_checkpoints == 0 || cp.len == 0 {
            return;
        }
        if let Some(existing) = self.checkpoints.iter_mut().find(|c| c.len == cp.len) {
            *existing = cp;
            return;
        }
        self.checkpoints.push(cp);
        self.checkpoints.sort_by_key(|c| c.len);
        while self.checkpoints.len() > max_checkpoints {
            if self.checkpoints.len() > 2 {
                self.checkpoints.remove(1);
            } else {
                self.checkpoints.remove(0);
            }
        }
    }
}

pub(crate) struct PoolInner {
    pub(crate) hot_slots: Vec<M5HotSlot>,
    pub(crate) parked_slot: Option<M5HotSlot>,
    pub(crate) clock: u64,
    pub(crate) slot0_claimed: bool,
}

impl PoolInner {
    pub(crate) fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    pub(crate) fn total_pool_bytes(&self) -> u64 {
        let hot: u64 = self.hot_slots.iter().map(M5HotSlot::total_bytes).sum();
        let parked = self.parked_slot.as_ref().map_or(0, M5HotSlot::total_bytes);
        hot.saturating_add(parked)
    }
}

/// Thread-safe multi-session + NVMe SSD prefix manager for [`Mistral5Model`].
pub struct Mistral5SessionManager {
    pub(crate) model: Arc<Mistral5Model>,
    pub(crate) cfg: M5HotPoolConfig,
    pub(crate) layout: M5StateLayout,
    pub(crate) ssd: Option<Arc<M5NvmeStore>>,
    pub(crate) inner: Mutex<PoolInner>,
    stats_cache: Mutex<M5PoolStats>,
    pub(crate) prefill_done: AtomicUsize,
    pub(crate) prefill_total: AtomicUsize,
}

/// RAII tracker publishing live prefill progress to `/health` and emitting periodic `stderr`
/// progress lines (`>= 5 s`) during long (`>= 8K`) prefills; resets counters to `0` on drop.
pub(crate) struct PrefillProgressGuard<'a> {
    done: &'a AtomicUsize,
    total_atom: &'a AtomicUsize,
    start_pos: usize,
    total: usize,
    started_at: Instant,
    last_log: Instant,
}

impl<'a> PrefillProgressGuard<'a> {
    pub(crate) fn start(
        done: &'a AtomicUsize,
        total_atom: &'a AtomicUsize,
        start_pos: usize,
        total: usize,
    ) -> Self {
        let now = Instant::now();
        done.store(start_pos, Ordering::Relaxed);
        total_atom.store(total, Ordering::Relaxed);
        Self {
            done,
            total_atom,
            start_pos,
            total,
            started_at: now,
            last_log: now,
        }
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn advance(&mut self, pos: usize) {
        self.done.store(pos, Ordering::Relaxed);
        let remaining_at_start = self.total.saturating_sub(self.start_pos);
        if remaining_at_start < 8_192 || pos >= self.total {
            return;
        }
        if self.last_log.elapsed().as_secs_f64() < 5.0 {
            return;
        }
        self.last_log = Instant::now();
        let elapsed = self.started_at.elapsed().as_secs_f64().max(1e-3);
        let computed = pos.saturating_sub(self.start_pos);
        let tok_s = computed as f64 / elapsed;
        let rem = self.total.saturating_sub(pos);
        let eta_s = if tok_s > 0.1 { rem as f64 / tok_s } else { 0.0 };
        let pct = (pos as f64 / self.total.max(1) as f64) * 100.0;
        eprintln!(
            "[oxil-m5] prefill progress done={pos} total={} pct={pct:.1}% tok_s={tok_s:.1} eta_s={eta_s:.1}",
            self.total
        );
    }
}

impl Drop for PrefillProgressGuard<'_> {
    fn drop(&mut self) {
        self.done.store(0, Ordering::Relaxed);
        self.total_atom.store(0, Ordering::Relaxed);
    }
}

impl Drop for Mistral5SessionManager {
    fn drop(&mut self) {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for slot in &guard.hot_slots {
            if slot.slot_id != 0 {
                let _ = self.model.engine().slot_destroy(slot.slot_id);
            }
        }
        if let Some(ref p) = guard.parked_slot
            && p.slot_id != 0
        {
            let _ = self.model.engine().slot_destroy(p.slot_id);
        }
        if guard.slot0_claimed {
            let _ = self.model.engine().slot_reset(0);
        }
    }
}

impl Mistral5SessionManager {
    /// Creates a new session manager wrapping `model` with optional persistent `M5S1` NVMe store.
    pub fn new(model: Arc<Mistral5Model>, mut cfg: M5HotPoolConfig) -> Result<Self, ModelError> {
        cfg.max_slots = cfg.max_slots.clamp(1, 32);
        cfg.chunk_tokens = cfg.chunk_tokens.max(MIN_M5_CHUNK_TOKENS);
        let layout = model.engine().state_layout().map_err(metal_err)?;
        let ssd = match &cfg.ssd_cache_dir {
            Some(dir) => {
                let store = M5NvmeStore::open(dir, cfg.ssd_max_bytes, *model.model_fingerprint())?;
                Some(Arc::new(store))
            }
            None => None,
        };
        let init_stats = M5PoolStats {
            hot_slots_max: cfg.max_slots,
            ssd_enabled: ssd.is_some(),
            ..M5PoolStats::default()
        };
        Ok(Self {
            model,
            cfg,
            layout,
            ssd,
            inner: Mutex::new(PoolInner {
                hot_slots: Vec::new(),
                parked_slot: None,
                clock: 0,
                slot0_claimed: false,
            }),
            stats_cache: Mutex::new(init_stats),
            prefill_done: AtomicUsize::new(0),
            prefill_total: AtomicUsize::new(0),
        })
    }

    pub(crate) fn begin_prefill_progress(
        &self,
        start_pos: usize,
        total: usize,
    ) -> PrefillProgressGuard<'_> {
        PrefillProgressGuard::start(&self.prefill_done, &self.prefill_total, start_pos, total)
    }

    pub(crate) fn publish_stats_locked(&self, guard: &PoolInner) {
        let mut snap = self
            .stats_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        snap.hot_slots_active = guard.hot_slots.len();
        snap.hot_slots_max = self.cfg.max_slots;
        snap.hot_pool_bytes = guard.total_pool_bytes();
        snap.parked_side_active = guard.parked_slot.is_some();
        snap.ssd_enabled = self.ssd.is_some();
    }

    /// Underlying [`Mistral5Model`] handle.
    #[must_use]
    pub const fn model(&self) -> &Arc<Mistral5Model> {
        &self.model
    }

    /// Active configuration.
    #[must_use]
    pub const fn config(&self) -> &M5HotPoolConfig {
        &self.cfg
    }

    /// Flushes any queued asynchronous NVMe `M5S1` chunk writes to disk.
    pub fn flush_ssd(&self) {
        if let Some(ssd) = &self.ssd {
            ssd.flush();
        }
    }

    /// Returns live pool and NVMe SSD statistics for `/health` without blocking on GPU locks.
    #[must_use]
    pub fn pool_stats(&self) -> M5PoolStats {
        let mut st = *self
            .stats_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ssd_st = self.ssd.as_ref().map(|s| s.stats());
        st.ssd_chunk_count = ssd_st.map_or(0, |s| s.chunk_count);
        st.ssd_total_bytes = ssd_st.map_or(0, |s| s.total_bytes);
        st.prefill_tokens_done = self.prefill_done.load(Ordering::Relaxed);
        st.prefill_tokens_total = self.prefill_total.load(Ordering::Relaxed);
        st
    }

    pub(crate) fn resolve_slot_locked(
        &self,
        guard: &mut PoolInner,
        prompt: &[u32],
        prompt_media_spans: &[(usize, [u8; 32])],
        chunks: &[M5PromptChunk],
    ) -> Result<(bool, usize, M5PrefillReport), ModelError> {
        let cp_vecs: Vec<Vec<usize>> = guard
            .hot_slots
            .iter()
            .map(|s| s.checkpoints.iter().map(|c| c.len).collect())
            .collect();
        let views: Vec<SlotRouteView<'_>> = guard
            .hot_slots
            .iter()
            .zip(cp_vecs.iter())
            .map(|(s, cps)| SlotRouteView {
                tokens: &s.tokens,
                media_spans: &s.media_spans,
                cp_lens: cps,
            })
            .collect();

        let route = decide_m5_route(prompt, prompt_media_spans, &views, self.cfg.max_slots);
        let mut report = M5PrefillReport {
            prompt_tokens: prompt.len(),
            ..M5PrefillReport::default()
        };

        match route {
            M5RoutePlan::HotLive {
                slot_idx,
                matched_len,
            } => {
                report.cache_mode = M5CacheMode::HotLive;
                report.cached_tokens = matched_len;
                report.prefix_reused_tokens = matched_len;
                report.hot_session_hit = true;
                Ok((false, slot_idx, report))
            }
            M5RoutePlan::HotEscRewind {
                slot_idx,
                cp_idx,
                matched_len,
                discarded,
            } => {
                let slot = &mut guard.hot_slots[slot_idx];
                let cp = slot.checkpoints[cp_idx].clone();
                let kv_u32 = u32::try_from(cp.len)
                    .map_err(|_| ModelError::InvalidShape("checkpoint len overflow".into()))?;
                self.model
                    .engine()
                    .restore_gdp(slot.slot_id, &cp.gdp_bytes, kv_u32, cp.mtp_kv_pos)
                    .map_err(metal_err)?;
                slot.tokens.truncate(cp.len);
                slot.media_spans.retain(|&(pos, _)| pos < cp.len);
                slot.checkpoints.retain(|c| c.len <= cp.len);
                report.cache_mode = M5CacheMode::HotEscRewind;
                report.cached_tokens = matched_len;
                report.prefix_reused_tokens = matched_len;
                report.hot_session_hit = true;
                report.hot_rewind_tokens = discarded;
                Ok((false, slot_idx, report))
            }
            M5RoutePlan::HotFork {
                src_slot_idx,
                cp_idx,
                matched_len,
            } => {
                let src_slot_id = guard.hot_slots[src_slot_idx].slot_id;
                let cp = guard.hot_slots[src_slot_idx].checkpoints[cp_idx].clone();
                let prefix_toks = guard.hot_slots[src_slot_idx].tokens[..cp.len].to_vec();
                let prefix_media: Vec<(usize, [u8; 32])> = guard.hot_slots[src_slot_idx]
                    .media_spans
                    .iter()
                    .copied()
                    .filter(|&(pos, _)| pos < cp.len)
                    .collect();
                let kv_u32 = u32::try_from(cp.len)
                    .map_err(|_| ModelError::InvalidShape("fork len overflow".into()))?;
                // Shed stale unrelated hot slots (preserving `src_slot_id`) before cloning.
                let incoming_est = self.est_slot_bytes(prompt.len());
                self.evict_for_incoming_except_locked(guard, incoming_est, 1, Some(src_slot_id));
                let dst_slot_id = self.alloc_new_slot_id(guard, prompt.len())?;
                if let Err(err) = self
                    .model
                    .engine()
                    .slot_clone_prefix(src_slot_id, dst_slot_id, kv_u32)
                    .and_then(|()| {
                        self.model.engine().restore_gdp(
                            dst_slot_id,
                            &cp.gdp_bytes,
                            kv_u32,
                            cp.mtp_kv_pos,
                        )
                    })
                {
                    if dst_slot_id != 0 {
                        let _ = self.model.engine().slot_destroy(dst_slot_id);
                    } else {
                        let _ = self.model.engine().slot_reset(0);
                        guard.slot0_claimed = false;
                    }
                    return Err(metal_err(err));
                }
                let tick = guard.next_tick();
                let mem_b = self.model.engine().slot_mem_bytes(dst_slot_id).unwrap_or(0);
                let mut new_slot = M5HotSlot {
                    slot_id: dst_slot_id,
                    tokens: prefix_toks,
                    media_spans: prefix_media,
                    checkpoints: Vec::new(),
                    last_used: tick,
                    gpu_mem_bytes: mem_b,
                };
                new_slot.push_checkpoint(cp, self.cfg.max_checkpoints);
                guard.hot_slots.push(new_slot);
                let new_idx = guard.hot_slots.len() - 1;
                report.cache_mode = M5CacheMode::HotFork;
                report.cached_tokens = matched_len;
                report.prefix_reused_tokens = matched_len;
                report.hot_session_hit = true;
                Ok((false, new_idx, report))
            }
            M5RoutePlan::ParkedSide => {
                let slot_id = if let Some(p) = guard.parked_slot.as_ref() {
                    p.slot_id
                } else {
                    let id = self.alloc_new_slot_id(guard, prompt.len())?;
                    let tick = guard.next_tick();
                    guard.parked_slot = Some(M5HotSlot {
                        slot_id: id,
                        tokens: Vec::new(),
                        media_spans: Vec::new(),
                        checkpoints: Vec::new(),
                        last_used: tick,
                        gpu_mem_bytes: 0,
                    });
                    id
                };
                let parked = guard
                    .parked_slot
                    .as_mut()
                    .ok_or_else(|| ModelError::InvalidShape("missing parked slot".into()))?;
                let slen = parked.tokens.len();
                if slen > 0
                    && slen < prompt.len()
                    && prompt[..slen] == parked.tokens[..]
                    && media_spans_match(prompt_media_spans, &parked.media_spans, slen)
                {
                    report.cache_mode = M5CacheMode::ParkedSide;
                    report.cached_tokens = slen;
                    report.prefix_reused_tokens = slen;
                    report.parked_side = true;
                    return Ok((true, 0, report));
                }
                self.model.engine().slot_reset(slot_id).map_err(metal_err)?;
                parked.tokens.clear();
                parked.media_spans.clear();
                parked.checkpoints.clear();
                let (hydrated, tok_restored, hyd_ms) = if prompt_media_spans.is_empty() {
                    self.try_hydrate_from_ssd(parked, prompt, chunks, false)
                } else {
                    (0, 0, 0.0)
                };
                report.cache_mode = M5CacheMode::ParkedSide;
                report.cached_tokens = tok_restored;
                report.prefix_reused_tokens = tok_restored;
                report.ssd_hydrated_chunks = hydrated;
                report.ssd_hydrate_ms = hyd_ms;
                report.parked_side = true;
                Ok((true, 0, report))
            }
            M5RoutePlan::ColdOrSsd => {
                let slot_idx = self.acquire_hot_slot_for_cold(guard, prompt.len())?;
                let slot = &mut guard.hot_slots[slot_idx];
                self.model
                    .engine()
                    .slot_reset(slot.slot_id)
                    .map_err(metal_err)?;
                slot.tokens.clear();
                slot.media_spans.clear();
                slot.checkpoints.clear();
                let (hydrated, tok_restored, hyd_ms) = if prompt_media_spans.is_empty() {
                    self.try_hydrate_from_ssd(slot, prompt, chunks, true)
                } else {
                    (0, 0, 0.0)
                };
                if tok_restored > 0 {
                    report.cache_mode = M5CacheMode::SsdPrefixRestore;
                    report.cached_tokens = tok_restored;
                    report.prefix_reused_tokens = tok_restored;
                    report.ssd_hydrated_chunks = hydrated;
                    report.ssd_hydrate_ms = hyd_ms;
                } else {
                    report.cache_mode = M5CacheMode::Cold;
                }
                Ok((false, slot_idx, report))
            }
        }
    }

    pub(crate) fn alloc_new_slot_id(
        &self,
        guard: &mut PoolInner,
        hint_tokens: usize,
    ) -> Result<u32, ModelError> {
        if !guard.slot0_claimed {
            guard.slot0_claimed = true;
            return Ok(0);
        }
        let init_cap =
            u32::try_from(hint_tokens.saturating_add(64).clamp(256, 65_536)).unwrap_or(4096);
        self.model.engine().slot_create(init_cap).map_err(metal_err)
    }

    pub(crate) fn est_slot_bytes(&self, tokens: usize) -> u64 {
        let bpt: u64 = match self.model.kv_mode() {
            crate::mistral5::Mistral5KvMode::Tq4 => 4_800,
            crate::mistral5::Mistral5KvMode::Fp8 => 6_800,
        };
        (tokens as u64)
            .saturating_mul(bpt)
            .saturating_add(M5_GDP_SLOT_BASE_BYTES)
    }

    /// Evicts oldest LRU hot slots until `total_pool_bytes + incoming_bytes <= max_pool_bytes`
    /// (retaining at least `min_keep` hot slots).
    pub(crate) fn evict_for_incoming_locked(
        &self,
        guard: &mut PoolInner,
        incoming_bytes: u64,
        min_keep: usize,
    ) {
        self.evict_for_incoming_except_locked(guard, incoming_bytes, min_keep, None);
    }

    fn evict_for_incoming_except_locked(
        &self,
        guard: &mut PoolInner,
        incoming_bytes: u64,
        min_keep: usize,
        keep_slot_id: Option<u32>,
    ) {
        if self.cfg.max_pool_bytes == 0 {
            return;
        }
        while guard.hot_slots.len() > min_keep
            && guard.total_pool_bytes().saturating_add(incoming_bytes) > self.cfg.max_pool_bytes
        {
            let Some(idx) = guard
                .hot_slots
                .iter()
                .enumerate()
                .filter(|(_, s)| keep_slot_id != Some(s.slot_id))
                .min_by_key(|(_, s)| s.last_used)
                .map(|(i, _)| i)
            else {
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
    }

    fn acquire_hot_slot_for_cold(
        &self,
        guard: &mut PoolInner,
        hint_tokens: usize,
    ) -> Result<usize, ModelError> {
        let incoming_est = self.est_slot_bytes(hint_tokens);
        self.evict_for_incoming_locked(guard, incoming_est, 1);
        if guard.hot_slots.len() < self.cfg.max_slots
            && (guard.hot_slots.is_empty()
                || self.cfg.max_pool_bytes == 0
                || guard.total_pool_bytes().saturating_add(incoming_est) <= self.cfg.max_pool_bytes)
        {
            let id = self.alloc_new_slot_id(guard, hint_tokens)?;
            let tick = guard.next_tick();
            guard.hot_slots.push(M5HotSlot {
                slot_id: id,
                tokens: Vec::new(),
                media_spans: Vec::new(),
                checkpoints: Vec::new(),
                last_used: tick,
                gpu_mem_bytes: 0,
            });
            return Ok(guard.hot_slots.len() - 1);
        }
        let victim_idx = guard
            .hot_slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.last_used)
            .map_or(0, |(i, _)| i);
        Ok(victim_idx)
    }

    pub(crate) fn evict_over_ram_budget_locked(&self, guard: &mut PoolInner, keep_slot_id: u32) {
        if self.cfg.max_pool_bytes == 0 {
            return;
        }
        while guard.total_pool_bytes() > self.cfg.max_pool_bytes && guard.hot_slots.len() > 1 {
            let victim = guard
                .hot_slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.slot_id != keep_slot_id)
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
    }
}

pub(crate) fn get_slot_mut(
    guard: &mut PoolInner,
    is_parked: bool,
    idx: usize,
) -> Result<&mut M5HotSlot, ModelError> {
    if is_parked {
        guard
            .parked_slot
            .as_mut()
            .ok_or_else(|| ModelError::InvalidShape("parked slot missing".into()))
    } else {
        guard
            .hot_slots
            .get_mut(idx)
            .ok_or_else(|| ModelError::InvalidShape("hot slot index out of bounds".into()))
    }
}

#[allow(clippy::needless_pass_by_value)]
pub(crate) fn metal_err(e: oxil_metal::MetalError) -> ModelError {
    ModelError::UnsupportedFormat(e.to_string())
}

#[cfg(test)]
mod tests {
    use super::default_m5_hot_pool_bytes;

    #[test]
    fn m5_hot_pool_budget_scales_with_unified_ram() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        assert_eq!(default_m5_hot_pool_bytes(0), 2 * GIB);
        assert_eq!(default_m5_hot_pool_bytes(48 * GIB), GIB);
        assert_eq!(default_m5_hot_pool_bytes(64 * GIB), 1_600 * MIB);
        assert_eq!(default_m5_hot_pool_bytes(128 * GIB), 4 * GIB);
        assert_eq!(default_m5_hot_pool_bytes(256 * GIB), 12 * GIB);
    }
}
