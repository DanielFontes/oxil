//! Unified tiered RAM + `NVMe` SSD `HYPIC-Qwen4` context cache store with deduplicated GDN boundaries.

use std::collections::HashMap;
use std::path::Path;

use oxil_backend::{MlxBackend, Tensor, TokenId};

use crate::KvError;
use crate::drift_guard::{DriftGuard, DriftGuardConfig};
use crate::gdn_transition::GdnFileTransition;
use crate::matcher::{ChunkMatcher, PlannerConfig};
use crate::nvme_store::NvmeTier;
use crate::pre_rope_store::PreRopeChunk;
use crate::types::{ChunkHash, ChunkReuseMode, PlannedChunk};

/// Cached position-independent payload for one semantic file/prompt chunk.
pub struct CachedChunkEntry {
    /// Content-addressed chunk hash.
    pub hash: ChunkHash,
    /// Number of tokens in this chunk.
    pub token_len: usize,
    /// Pre-`RoPE` QSA KV + unpooled indexer keys across all full-attention layers.
    pub qsa: PreRopeChunk,
    /// Deduplicated active-head BF16 affine transitions and boundary states across GDN layers.
    pub gdn: GdnFileTransition,
}

impl CachedChunkEntry {
    /// Total device memory footprint of this chunk entry in bytes.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        self.qsa.nbytes() + self.gdn.nbytes()
    }
}

/// Prefix-chain boundary index referencing the terminal chunk's deduplicated `s_end` state.
pub struct PrefixBoundarySnapshot {
    /// Cumulative prefix-chain hash from chunk 0 through this boundary chunk.
    pub chain_hash: ChunkHash,
    /// Total prompt tokens covered from start of prompt through this boundary.
    pub total_tokens: usize,
    /// Content hash of the terminal chunk whose `gdn.layers[i].s_end` holds the boundary state.
    pub terminal_chunk_hash: ChunkHash,
    /// Optional BF16 override populated ONLY when `terminal_chunk_hash` already existed
    /// under a different prefix chain.
    pub override_gdn_states: Option<Vec<Tensor>>,
    /// Optional conv1d state override (populated alongside `override_gdn_states`).
    pub override_conv_states: Option<Vec<Tensor>>,
    /// Optional Layer-1 PLE state override.
    pub override_ple_conv: Option<Tensor>,
    /// Optional Layer-1 PLE token history override.
    pub override_ple_history: Option<Vec<i64>>,
}

impl PrefixBoundarySnapshot {
    /// Creates a zero-copy boundary reference pointing at `terminal_chunk_hash`.
    #[must_use]
    pub const fn referencing_chunk(
        chain_hash: ChunkHash,
        total_tokens: usize,
        terminal_chunk_hash: ChunkHash,
    ) -> Self {
        Self {
            chain_hash,
            total_tokens,
            terminal_chunk_hash,
            override_gdn_states: None,
            override_conv_states: None,
            override_ple_conv: None,
            override_ple_history: None,
        }
    }

    /// Extra device bytes owned exclusively by this boundary snapshot (0 for unique chunks).
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        let sum = |v: &Option<Vec<Tensor>>| -> u64 {
            v.as_ref()
                .map_or(0, |xs| xs.iter().map(|t| t.nbytes().as_bytes()).sum())
        };
        let ple = self
            .override_ple_conv
            .as_ref()
            .map_or(0, |t| t.nbytes().as_bytes());
        sum(&self.override_gdn_states) + sum(&self.override_conv_states) + ple
    }
}

/// Tiered RAM + optional `NVMe` SSD `HYPIC-Qwen4` context cache store.
pub struct HypicStore {
    matcher: ChunkMatcher,
    drift_guard: DriftGuard,
    chunks: HashMap<ChunkHash, CachedChunkEntry>,
    prefix_snapshots: HashMap<ChunkHash, PrefixBoundarySnapshot>,
    lru_clock: u64,
    lru_stamp: HashMap<ChunkHash, u64>,
    nvme: Option<NvmeTier>,
}

impl HypicStore {
    /// Creates an empty in-memory `HYPIC-Qwen4` store with explicit planner and drift-guard policies.
    #[must_use]
    pub fn new(planner_cfg: PlannerConfig, drift_cfg: DriftGuardConfig) -> Self {
        Self {
            matcher: ChunkMatcher::new(planner_cfg),
            drift_guard: DriftGuard::new(drift_cfg),
            chunks: HashMap::new(),
            prefix_snapshots: HashMap::new(),
            lru_clock: 0,
            lru_stamp: HashMap::new(),
            nvme: None,
        }
    }

    /// Opens a tiered RAM + `NVMe` SSD `HYPIC-Qwen4` store, indexing existing manifests at `0` GPU RAM.
    pub fn open_tiered(
        planner_cfg: PlannerConfig,
        drift_cfg: DriftGuardConfig,
        ssd_dir: impl AsRef<Path>,
    ) -> Result<Self, KvError> {
        Self::open_tiered_with_budget(planner_cfg, drift_cfg, ssd_dir, 0)
    }

    /// Opens a tiered store with an optional `NVMe` SSD LRU disk quota (`0` = unlimited).
    pub fn open_tiered_with_budget(
        planner_cfg: PlannerConfig,
        drift_cfg: DriftGuardConfig,
        ssd_dir: impl AsRef<Path>,
        max_ssd_bytes: u64,
    ) -> Result<Self, KvError> {
        let mut tier = NvmeTier::open_with_budget(ssd_dir, max_ssd_bytes)?;
        let _ = tier.enforce_disk_budget(None, 0)?;
        let scanned = tier.scan_manifests()?;
        let mut store = Self::new(planner_cfg, drift_cfg);
        for (chunk_hash, _len) in scanned.chunks {
            store.matcher.register_chunk_and_chain(chunk_hash, None);
        }
        for (chain_hash, term_hash, total_tokens) in scanned.boundaries {
            store
                .matcher
                .register_chunk_and_chain(term_hash, Some((chain_hash, total_tokens, true)));
        }
        store.nvme = Some(tier);
        Ok(store)
    }

    /// Returns the active planner configuration.
    #[must_use]
    pub const fn planner_config(&self) -> PlannerConfig {
        self.matcher.config()
    }

    /// Returns the active fail-closed [`DriftGuard`].
    #[must_use]
    pub const fn drift_guard(&self) -> DriftGuard {
        self.drift_guard
    }

    /// Plans chunk-by-chunk reuse for an incoming prompt sequence (covering both RAM and `NVMe` SSD).
    #[must_use]
    pub fn plan(&self, model_id: &str, chunks: &[&[TokenId]]) -> Vec<PlannedChunk> {
        self.matcher.plan(model_id, chunks, true)
    }

    /// Registers one recorded chunk entry and its deduplicated prefix-chain boundary snapshot,
    /// persisting atomically to `NVMe` SSD when a disk tier is attached.
    pub fn insert_chunk(
        &mut self,
        entry: CachedChunkEntry,
        boundary: Option<PrefixBoundarySnapshot>,
    ) {
        let _ = self.insert_chunk_checked(entry, boundary);
    }

    /// Registers and persists a chunk entry + optional boundary snapshot, surfacing `NVMe` I/O errors.
    pub fn insert_chunk_checked(
        &mut self,
        entry: CachedChunkEntry,
        boundary: Option<PrefixBoundarySnapshot>,
    ) -> Result<(), KvError> {
        let content_hash = entry.hash;
        let token_len = entry.token_len;
        let entry_bytes = entry.nbytes().saturating_add(4096);
        let already_exists =
            self.chunks.contains_key(&content_hash) || self.matcher.contains_chunk(content_hash);

        if !already_exists || boundary.is_none() {
            if let Some(tier) = self.nvme.as_mut() {
                tier.persist_chunk(&entry)?;
            }
            self.touch_lru(content_hash);
            if boundary.is_none() {
                self.chunks.insert(content_hash, entry);
                self.matcher.register_chunk_and_chain(content_hash, None);
                self.enforce_ssd_budget(Some(content_hash), entry_bytes)?;
                return Ok(());
            }
        }
        if let Some(mut snap) = boundary {
            let chain_hash = snap.chain_hash;
            if already_exists && snap.override_gdn_states.is_none() {
                let ls = &entry.gdn.layers;
                snap.override_gdn_states = Some(ls.iter().map(|l| l.s_end.clone()).collect());
                snap.override_conv_states =
                    Some(ls.iter().map(|l| l.conv_state_end.clone()).collect());
                snap.override_ple_conv
                    .clone_from(&entry.gdn.ple_conv_state_end);
                snap.override_ple_history = Some(entry.gdn.ple_token_history_end.clone());
            }
            if !already_exists {
                self.chunks.insert(content_hash, entry);
            }
            if let Some(tier) = self.nvme.as_mut() {
                tier.persist_boundary(&snap)?;
            }
            self.prefix_snapshots.insert(chain_hash, snap);
            self.matcher
                .register_chunk_and_chain(content_hash, Some((chain_hash, token_len, true)));
        }
        self.enforce_ssd_budget(Some(content_hash), entry_bytes)?;
        Ok(())
    }

    fn enforce_ssd_budget(
        &mut self,
        protected: Option<ChunkHash>,
        incoming_bytes: u64,
    ) -> Result<(), KvError> {
        let Some(tier) = self.nvme.as_ref() else {
            return Ok(());
        };
        let evicted = tier.enforce_disk_budget(protected, incoming_bytes)?;
        for h in &evicted.chunks {
            self.chunks.remove(h);
            self.lru_stamp.remove(h);
        }
        for c in &evicted.boundaries {
            self.prefix_snapshots.remove(c);
        }
        self.matcher
            .unregister_chunks(&evicted.chunks, &evicted.boundaries);
        Ok(())
    }

    /// Hydrates from `NVMe` SSD ONLY the chunks and terminal prefix boundary required by `plan`,
    /// verifying all missing chunk Blake3 digests in parallel across CPU cores before `mmap` load.
    pub fn hydrate_for_plan(
        &mut self,
        backend: &MlxBackend,
        plan: &[PlannedChunk],
    ) -> Result<usize, KvError> {
        if self.nvme.is_none() {
            return Ok(0);
        }
        let mut missing_chunks = Vec::new();
        for step in plan {
            let needs_chunk = matches!(
                step.mode,
                ChunkReuseMode::ExactPrefixBoundary
                    | ChunkReuseMode::SeamThenCompose { .. }
                    | ChunkReuseMode::AffineComposeOnly
            );
            if needs_chunk
                && !self.chunks.contains_key(&step.hash)
                && !missing_chunks.contains(&step.hash)
            {
                missing_chunks.push(step.hash);
            }
        }
        if let Some(tier) = self.nvme.as_ref() {
            tier.verify_chunks_parallel(&missing_chunks)?;
        }

        let mut loaded = 0usize;
        for hash in missing_chunks {
            if let Some(tier) = self.nvme.as_ref() {
                let entry = tier.load_chunk_preverified(backend, hash)?;
                self.chunks.insert(hash, entry);
                self.touch_lru(hash);
                loaded += 1;
            }
        }
        for step in plan {
            if step.mode == ChunkReuseMode::ExactPrefixBoundary
                && !self.prefix_snapshots.contains_key(&step.chain_hash)
                && let Some(tier) = self.nvme.as_ref()
            {
                let snap = tier.load_boundary(step.chain_hash)?;
                self.prefix_snapshots.insert(step.chain_hash, snap);
            }
        }
        Ok(loaded)
    }

    /// Drops all in-memory GPU tensors while keeping the `NVMe` SSD tier and matcher index intact.
    pub fn evict_all_ram(&mut self) {
        self.drain_completed_ssd_writes();
        self.chunks.clear();
        self.prefix_snapshots.clear();
        self.lru_stamp.clear();
    }

    /// Reclaims all in-RAM `HYPIC` tensors and completed async SSD write handles under pressure.
    ///
    /// Preserves the matcher index when an `NVMe` SSD tier is attached; clears the matcher when
    /// running pure in-memory so evicted chunks never produce phantom plan hits.
    pub fn evict_ram_for_pressure(&mut self) -> usize {
        let drained = self.drain_completed_ssd_writes();
        let dropped = self.chunks.len() + self.prefix_snapshots.len();
        self.chunks.clear();
        self.prefix_snapshots.clear();
        self.lru_stamp.clear();
        if self.nvme.is_none() {
            self.matcher.clear();
        }
        drained + dropped
    }

    /// Releases completed background `NVMe` write tensor handles without blocking I/O.
    /// Returns the number of completed shard handles drained.
    pub fn drain_completed_ssd_writes(&self) -> usize {
        self.nvme
            .as_ref()
            .and_then(|tier| tier.drain_completed_writes().ok())
            .unwrap_or(0)
    }

    /// Evicts least-recently-used RAM chunks (and associated prefix overrides) until in-memory
    /// footprint `<= max_ram_bytes`. All evicted entries remain indexed on the `NVMe` SSD tier.
    pub fn evict_ram_to_budget(&mut self, max_ram_bytes: u64) -> usize {
        if self.nvme.is_none() {
            return 0;
        }
        // Release completed background NVMe shard tensors immediately so in-flight writer buffers
        // never hide hundreds of MiB outside `self.total_bytes()`.
        let _ = self.drain_completed_ssd_writes();
        let mut evicted = 0usize;
        while self.total_bytes() > max_ram_bytes {
            let Some((&oldest_hash, _)) = self.lru_stamp.iter().min_by_key(|&(_, &ts)| ts) else {
                // Only prefix boundary overrides remain; clear them (reloadable from SSD in < 2 ms).
                if self.prefix_snapshots.is_empty() {
                    break;
                }
                self.prefix_snapshots.clear();
                break;
            };
            self.chunks.remove(&oldest_hash);
            self.lru_stamp.remove(&oldest_hash);
            self.prefix_snapshots
                .retain(|_, snap| snap.terminal_chunk_hash != oldest_hash);
            evicted += 1;
        }
        evicted
    }

    /// Evicts least-recently-used RAM chunks (and unregisters them from the matcher) when running
    /// pure in-memory (`--no-ssd-cache`), keeping pure-RAM `HYPIC` footprint `<= max_ram_bytes`
    /// during 256K–500K+ chunked prefill so macOS never balloons swap.
    pub fn evict_pure_ram_to_budget(&mut self, max_ram_bytes: u64) -> usize {
        if self.nvme.is_some() {
            return self.evict_ram_to_budget(max_ram_bytes);
        }
        let mut evicted_chunks = Vec::new();
        let mut evicted_bounds = Vec::new();
        while self.total_bytes() > max_ram_bytes {
            let Some((&oldest_hash, _)) = self.lru_stamp.iter().min_by_key(|&(_, &ts)| ts) else {
                for &ch in self.prefix_snapshots.keys() {
                    evicted_bounds.push(ch);
                }
                self.prefix_snapshots.clear();
                break;
            };
            self.chunks.remove(&oldest_hash);
            self.lru_stamp.remove(&oldest_hash);
            evicted_chunks.push(oldest_hash);
            self.prefix_snapshots.retain(|&ch, snap| {
                let keep = snap.terminal_chunk_hash != oldest_hash;
                if !keep {
                    evicted_bounds.push(ch);
                }
                keep
            });
        }
        if !evicted_chunks.is_empty() || !evicted_bounds.is_empty() {
            self.matcher
                .unregister_chunks(&evicted_chunks, &evicted_bounds);
        }
        evicted_chunks.len()
    }

    /// Returns `true` if `hash` is already indexed in RAM or on the `NVMe` SSD tier.
    #[must_use]
    pub fn has_chunk(&self, hash: ChunkHash) -> bool {
        self.matcher.contains_chunk(hash)
    }

    /// Returns `true` if `chain_hash` is already indexed as an exact prefix boundary.
    #[must_use]
    pub fn has_chain(&self, chain_hash: ChunkHash) -> bool {
        self.matcher.contains_chain(chain_hash)
    }

    /// Retrieves a cached chunk from RAM by position-independent content hash.
    #[must_use]
    pub fn get_chunk(&self, hash: &ChunkHash) -> Option<&CachedChunkEntry> {
        self.chunks.get(hash)
    }

    /// Retrieves an exact prefix-chain boundary snapshot from RAM by cumulative chain hash.
    #[must_use]
    pub fn get_boundary(&self, chain_hash: &ChunkHash) -> Option<&PrefixBoundarySnapshot> {
        self.prefix_snapshots.get(chain_hash)
    }

    /// Total device RAM bytes held across cached chunks and prefix snapshots.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        let chunk_bytes: u64 = self.chunks.values().map(CachedChunkEntry::nbytes).sum();
        let snap_bytes: u64 = self
            .prefix_snapshots
            .values()
            .map(PrefixBoundarySnapshot::nbytes)
            .sum();
        chunk_bytes + snap_bytes
    }

    /// Returns `true` when an `NVMe` SSD tier is attached to this store.
    #[must_use]
    pub const fn has_ssd_tier(&self) -> bool {
        self.nvme.is_some()
    }

    /// Waits for all in-flight asynchronous `NVMe` SSD writes to commit atomically.
    pub fn flush_ssd(&self) -> Result<(), KvError> {
        match self.nvme.as_ref() {
            Some(tier) => tier.flush(),
            None => Ok(()),
        }
    }

    /// Total bytes persisted on the `NVMe` SSD tier (`0` if running pure in-memory).
    #[must_use]
    pub fn ssd_bytes(&self) -> u64 {
        self.nvme.as_ref().map_or(0, NvmeTier::disk_bytes)
    }

    /// Non-blocking snapshot of persisted `NVMe` SSD bytes (`0` wait for background I/O).
    #[must_use]
    pub fn ssd_bytes_approx(&self) -> u64 {
        self.nvme
            .as_ref()
            .map_or(0, NvmeTier::disk_bytes_nonblocking)
    }

    /// Number of unique position-independent chunks currently resident in GPU RAM.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    fn touch_lru(&mut self, hash: ChunkHash) {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.lru_stamp.insert(hash, self.lru_clock);
    }
}
