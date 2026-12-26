//! SSD admission and RAM eviction for [`HypicStore`]: which entries may be written, when they
//! are written (write-through or on eviction), and keeping the matcher free of phantom hits.
//!
//! Direct library inserts write through (subject to the byte budget). Serving code calls
//! [`HypicStore::begin_request`], which applies the configured [`SsdWriteConfig`] thresholds.

use std::collections::HashSet;
use std::sync::Arc;

use crate::KvError;
use crate::hypic_store::{CachedChunkEntry, HypicStore, PrefixBoundarySnapshot};
use crate::types::ChunkHash;
use crate::write_budget::{SsdWriteConfig, SsdWritePolicy, WriteBudgetGuard};

pub(crate) struct SsdGate {
    config: SsdWriteConfig,
    /// Prompt length of the serving request in flight (`None` = direct library use).
    prompt_tokens: Option<usize>,
    record_allowed: bool,
    /// RAM entries owed to the SSD when evicted.
    pub(crate) dirty_chunks: HashSet<ChunkHash>,
    pub(crate) dirty_chains: HashSet<ChunkHash>,
}

impl SsdGate {
    pub(crate) fn from_env() -> Self {
        Self {
            config: SsdWriteConfig::from_env(),
            prompt_tokens: None,
            record_allowed: true,
            dirty_chunks: HashSet::new(),
            dirty_chains: HashSet::new(),
        }
    }

    fn policy(&self) -> SsdWritePolicy {
        if self.prompt_tokens.is_some() {
            self.config.policy
        } else {
            SsdWritePolicy::Always
        }
    }

    fn admits_request(&self) -> bool {
        self.record_allowed
            && self
                .prompt_tokens
                .is_none_or(|n| self.config.admits_prompt(n))
    }
}

impl HypicStore {
    /// Declares the prompt length of the serving request about to record chunks.
    pub fn begin_request(&mut self, prompt_tokens: usize) {
        self.gate.prompt_tokens = Some(prompt_tokens);
    }

    /// Forbids SSD writes for entries recorded while `false` (ephemeral side calls).
    pub fn set_ssd_record_allowed(&mut self, allowed: bool) {
        self.gate.record_allowed = allowed;
    }

    /// Overrides the environment-derived write thresholds.
    pub fn set_write_config(&mut self, config: SsdWriteConfig) {
        self.gate.config = config;
    }

    /// Replaces the process-wide write budget of the SSD tier.
    pub fn set_write_budget(&mut self, budget: Arc<WriteBudgetGuard>) {
        if let Some(tier) = self.nvme.as_mut() {
            tier.set_budget(budget);
        }
    }

    /// Whether the current request may persist anything to the SSD tier.
    #[must_use]
    pub fn records_to_ssd(&self) -> bool {
        self.nvme.is_some() && self.gate.admits_request()
    }

    /// RAM budget between evictions: `write_through` under `always`, otherwise the larger
    /// `ram_only` cap so entries are not spilled (or dropped) early.
    #[must_use]
    pub fn ram_budget(&self, write_through: u64, ram_only: u64) -> u64 {
        if self.records_to_ssd() && self.gate.policy() == SsdWritePolicy::Always {
            write_through
        } else {
            ram_only.max(write_through)
        }
    }

    /// Chunk write jobs queued on the SSD tier since it was opened.
    #[must_use]
    pub fn ssd_chunk_writes(&self) -> u64 {
        self.nvme.as_ref().map_or(0, crate::NvmeTier::chunk_writes)
    }

    pub(crate) fn admits(&self, chunk_tokens: usize) -> bool {
        self.records_to_ssd()
            && (self.gate.prompt_tokens.is_none()
                || chunk_tokens >= self.gate.config.min_chunk_tokens)
    }

    pub(crate) fn record_chunk_write(
        &mut self,
        entry: &CachedChunkEntry,
        admitted: bool,
    ) -> Result<(), KvError> {
        let policy = self.gate.policy();
        let Some(tier) = self.nvme.as_mut().filter(|_| admitted) else {
            return Ok(());
        };
        if policy == SsdWritePolicy::Always {
            tier.persist_chunk(entry)?;
        } else if !tier.has_chunk(entry.hash) {
            self.gate.dirty_chunks.insert(entry.hash);
        }
        Ok(())
    }

    pub(crate) fn record_boundary_write(
        &mut self,
        snap: &PrefixBoundarySnapshot,
        admitted: bool,
    ) -> Result<(), KvError> {
        let policy = self.gate.policy();
        let Some(tier) = self.nvme.as_mut().filter(|_| admitted) else {
            return Ok(());
        };
        if policy == SsdWritePolicy::Always {
            tier.persist_boundary(snap)?;
        } else if !tier.has_boundary(snap.chain_hash) {
            self.gate.dirty_chains.insert(snap.chain_hash);
        }
        Ok(())
    }

    /// Drops one chunk and its boundaries from RAM, writing them first if owed. Anything that
    /// did not reach the SSD is unregistered from the matcher.
    fn retire_chunk(&mut self, hash: ChunkHash) {
        self.lru_stamp.remove(&hash);
        let entry = self.chunks.remove(&hash);
        if self.gate.dirty_chunks.remove(&hash)
            && let (Some(tier), Some(entry)) = (self.nvme.as_mut(), entry.as_ref())
        {
            // A failed or over-budget write leaves the chunk unstored, unregistered below.
            let _ = tier.persist_chunk(entry);
        }
        let chains: Vec<ChunkHash> = self
            .prefix_snapshots
            .iter()
            .filter(|(_, s)| s.terminal_chunk_hash == hash)
            .map(|(&c, _)| c)
            .collect();
        let stored = self.nvme.as_ref().is_some_and(|t| t.has_chunk(hash));
        let lost: Vec<ChunkHash> = chains
            .into_iter()
            .filter(|&c| !self.retire_boundary(c, stored))
            .collect();
        let gone: &[ChunkHash] = if stored { &[] } else { &[hash] };
        self.matcher.unregister_chunks(gone, &lost);
    }

    /// Drops one boundary snapshot; returns whether it survives on the SSD.
    fn retire_boundary(&mut self, chain: ChunkHash, chunk_stored: bool) -> bool {
        let Some(snap) = self.prefix_snapshots.remove(&chain) else {
            return false;
        };
        let owed = self.gate.dirty_chains.remove(&chain);
        let Some(tier) = self.nvme.as_mut() else {
            return false;
        };
        if owed && chunk_stored {
            let _ = tier.persist_boundary(&snap);
        }
        tier.has_boundary(chain)
    }

    fn retire_orphan_boundaries(&mut self) {
        let orphans: Vec<(ChunkHash, ChunkHash)> = self
            .prefix_snapshots
            .iter()
            .map(|(&c, s)| (c, s.terminal_chunk_hash))
            .collect();
        for (chain, term) in orphans {
            let stored = self.nvme.as_ref().is_some_and(|t| t.has_chunk(term));
            if !self.retire_boundary(chain, stored) {
                self.matcher.unregister_chunks(&[], &[chain]);
            }
        }
    }

    fn pick_lru_eviction_victim(&self) -> Option<ChunkHash> {
        // When an SSD tier is attached, spill SSD-backed/dirty chunks before dropping RAM-only
        // chunks (such as a `< min_chunk_tokens` system-prompt root prefix) whose eviction would
        // break subsequent ExactPrefixBoundary matching.
        if let Some(tier) = self.nvme.as_ref()
            && let Some((&spillable, _)) = self
                .lru_stamp
                .iter()
                .filter(|(h, _)| self.gate.dirty_chunks.contains(*h) || tier.has_chunk(**h))
                .min_by_key(|&(_, &ts)| ts)
        {
            return Some(spillable);
        }
        self.lru_stamp
            .iter()
            .min_by_key(|&(_, &ts)| ts)
            .map(|(&h, _)| h)
    }

    fn evict_lru_until(&mut self, max_ram_bytes: u64) -> usize {
        let mut evicted = 0;
        while self.total_bytes() > max_ram_bytes {
            let Some(oldest) = self.pick_lru_eviction_victim() else {
                self.retire_orphan_boundaries();
                break;
            };
            self.retire_chunk(oldest);
            evicted += 1;
        }
        evicted
    }

    /// Drops all in-memory GPU tensors (writing owed entries) while keeping the `NVMe` index.
    pub fn evict_all_ram(&mut self) {
        let resident: Vec<ChunkHash> = self.chunks.keys().copied().collect();
        for hash in resident {
            self.retire_chunk(hash);
        }
        self.retire_orphan_boundaries();
        self.lru_stamp.clear();
        self.drain_completed_ssd_writes();
    }

    /// Reclaims all in-RAM `HYPIC` tensors and completed async SSD write handles under pressure.
    pub fn evict_ram_for_pressure(&mut self) -> usize {
        let drained = self.drain_completed_ssd_writes();
        let dropped = self.chunks.len() + self.prefix_snapshots.len();
        self.evict_all_ram();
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

    /// Evicts least-recently-used RAM chunks until the footprint is `<= max_ram_bytes`
    /// (tiered stores only).
    pub fn evict_ram_to_budget(&mut self, max_ram_bytes: u64) -> usize {
        if self.nvme.is_none() {
            return 0;
        }
        // Release completed background shard tensors so writer buffers never hide memory.
        self.drain_completed_ssd_writes();
        self.evict_lru_until(max_ram_bytes)
    }

    /// Like [`Self::evict_ram_to_budget`], also covering pure in-memory stores.
    pub fn evict_pure_ram_to_budget(&mut self, max_ram_bytes: u64) -> usize {
        self.drain_completed_ssd_writes();
        self.evict_lru_until(max_ram_bytes)
    }
}
