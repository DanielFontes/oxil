//! Content-addressed `NVMe` SSD persistence tier for `HYPIC-Qwen4` (Blake3-verified zero-copy `mmap`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use oxil_backend::{MlxBackend, PreparedSafetensorsShard};

use crate::KvError;
use crate::disk::{
    BackgroundWriter, dir_bytes, io_err, lru_victims, next_stamp, par_map, stamp_of, walk_files,
};
use crate::hypic_store::{CachedChunkEntry, PrefixBoundarySnapshot};
use crate::nvme_boundary::{load_boundary_files, prepare_boundary_write_job};
use crate::nvme_codec::{
    BoundaryDiskManifest, ChunkDiskManifest, WriteJob, load_chunk_files, prepare_chunk_write_job,
    run_write_job, verify_chunk_file,
};
use crate::types::ChunkHash;
use crate::write_budget::WriteBudgetGuard;

/// Chunk and boundary hashes removed from disk during LRU budget enforcement.
#[derive(Default)]
pub(crate) struct EvictedDiskEntries {
    pub chunks: Vec<ChunkHash>,
    pub boundaries: Vec<ChunkHash>,
}

/// Indexed metadata discovered during a zero-RAM cold manifest scan of an `NVMe` cache directory.
pub(crate) struct ScannedNvmeIndex {
    /// `(chunk_hash, token_len)` pairs available on SSD.
    pub chunks: Vec<(ChunkHash, usize)>,
    /// `(chain_hash, terminal_chunk_hash, total_tokens)` boundary records available on SSD.
    pub boundaries: Vec<(ChunkHash, ChunkHash, usize)>,
}

/// Content-addressed `NVMe` SSD storage tier backed by zero-copy `libmlx` `.safetensors` files
/// and an overlapped single-pass streaming Blake3 background writer.
pub struct NvmeTier {
    root: PathBuf,
    chunks_dir: PathBuf,
    boundaries_dir: PathBuf,
    max_disk_bytes: u64,
    disk_bytes: Arc<AtomicU64>,
    writer: Mutex<BackgroundWriter<WriteJob, Option<PreparedSafetensorsShard>>>,
    budget: Arc<WriteBudgetGuard>,
    /// In-memory LRU stamps, seeded from manifest `mtime` at open.
    stamps: Mutex<HashMap<ChunkHash, u64>>,
    chunk_writes: AtomicU64,
    pending_chunks: Mutex<HashSet<ChunkHash>>,
    pending_boundaries: Mutex<HashSet<ChunkHash>>,
}

impl NvmeTier {
    /// Opens or creates an `NVMe` cache directory layout (`chunks/`, `boundaries/`).
    pub fn open(root: impl AsRef<Path>) -> Result<Self, KvError> {
        Self::open_with_budget(root, 0)
    }

    /// Opens an `NVMe` cache directory with an optional on-disk LRU byte cap (`0` = unlimited).
    pub fn open_with_budget(root: impl AsRef<Path>, max_disk_bytes: u64) -> Result<Self, KvError> {
        let root = root.as_ref().to_path_buf();
        let chunks_dir = root.join("chunks");
        let boundaries_dir = root.join("boundaries");
        fs::create_dir_all(&chunks_dir).map_err(io_err)?;
        fs::create_dir_all(&boundaries_dir).map_err(io_err)?;
        let budget = WriteBudgetGuard::global();
        // Seed only this store's directories: `<root>/m5s1/` is charged by `M5NvmeStore`.
        let mut files = Vec::new();
        for dir in [&chunks_dir, &boundaries_dir] {
            let found = walk_files(dir);
            budget.seed_from_dir(dir, &found);
            files.extend(found);
        }
        let stamps = files
            .iter()
            .filter(|(p, _)| p.extension().is_some_and(|e| e == "json"))
            .filter_map(|(p, m)| {
                let hash = ChunkHash::from_hex(p.file_stem()?.to_str()?)?;
                Some((hash, stamp_of(m.modified().ok()?)))
            })
            .collect();
        let disk_bytes = Arc::new(AtomicU64::new(
            dir_bytes(&chunks_dir) + dir_bytes(&boundaries_dir),
        ));
        let counter = Arc::clone(&disk_bytes);
        let writer = BackgroundWriter::spawn("oxil-nvme-writer", 2, move |job| {
            let (bytes, shard) = run_write_job(job)?;
            counter.fetch_add(bytes, Ordering::AcqRel);
            Ok(shard)
        });
        Ok(Self {
            root,
            chunks_dir,
            boundaries_dir,
            max_disk_bytes,
            writer: Mutex::new(writer),
            disk_bytes,
            budget,
            stamps: Mutex::new(stamps),
            chunk_writes: AtomicU64::new(0),
            pending_chunks: Mutex::new(HashSet::new()),
            pending_boundaries: Mutex::new(HashSet::new()),
        })
    }

    /// Replaces the write budget (tests / embedders).
    pub(crate) fn set_budget(&mut self, budget: Arc<WriteBudgetGuard>) {
        self.budget = budget;
    }

    /// Chunk write jobs queued since open.
    pub(crate) fn chunk_writes(&self) -> u64 {
        self.chunk_writes.load(Ordering::Acquire)
    }

    /// Whether `hash` is persisted or queued.
    pub(crate) fn has_chunk(&self, hash: ChunkHash) -> bool {
        lock(&self.pending_chunks).contains(&hash)
            || self
                .chunks_dir
                .join(format!("{}.json", hash.to_hex()))
                .is_file()
    }

    /// Whether the boundary for `chain_hash` is persisted or queued.
    pub(crate) fn has_boundary(&self, chain_hash: ChunkHash) -> bool {
        lock(&self.pending_boundaries).contains(&chain_hash)
            || self
                .boundaries_dir
                .join(format!("{}.json", chain_hash.to_hex()))
                .is_file()
    }

    /// Root directory of this `NVMe` tier.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Drops completed background `PreparedSafetensorsShard` GPU handles without blocking I/O.
    pub fn drain_completed_writes(&self) -> Result<usize, KvError> {
        lock(&self.writer).drain_nonblocking()
    }

    /// Waits for every in-flight background SSD write to finish and drops recycled tensor handles.
    pub fn flush(&self) -> Result<(), KvError> {
        let res = lock(&self.writer).flush();
        lock(&self.pending_chunks).clear();
        lock(&self.pending_boundaries).clear();
        res
    }

    /// Total bytes persisted on SSD across chunks and boundary manifests (flushes pending writes).
    #[must_use]
    pub fn disk_bytes(&self) -> u64 {
        let _ = self.flush();
        self.disk_bytes.load(Ordering::Acquire)
    }

    /// Non-blocking live snapshot of persisted SSD bytes (zero `flush()` stall on hot paths).
    #[must_use]
    pub fn disk_bytes_nonblocking(&self) -> u64 {
        self.disk_bytes.load(Ordering::Acquire)
    }

    /// Scans only tiny JSON manifests on cold start (`0` bytes GPU RAM allocated).
    pub(crate) fn scan_manifests(&mut self) -> Result<ScannedNvmeIndex, KvError> {
        self.flush()?;
        let mut chunks = Vec::new();
        for entry in fs::read_dir(&self.chunks_dir).map_err(io_err)? {
            let path = entry.map_err(io_err)?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let raw = fs::read(&path).map_err(io_err)?;
            let manifest: ChunkDiskManifest =
                serde_json::from_slice(&raw).map_err(|e| KvError::Io(e.to_string()))?;
            if let Some(hash) = ChunkHash::from_hex(&manifest.hash_hex) {
                chunks.push((hash, manifest.token_len));
            }
        }

        let mut boundaries = Vec::new();
        for entry in fs::read_dir(&self.boundaries_dir).map_err(io_err)? {
            let path = entry.map_err(io_err)?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let raw = fs::read(&path).map_err(io_err)?;
            let m: BoundaryDiskManifest =
                serde_json::from_slice(&raw).map_err(|e| KvError::Io(e.to_string()))?;
            if let (Some(chain), Some(term)) = (
                ChunkHash::from_hex(&m.chain_hash_hex),
                ChunkHash::from_hex(&m.terminal_chunk_hash_hex),
            ) {
                boundaries.push((chain, term, m.total_tokens));
            }
        }

        let total = dir_bytes(&self.chunks_dir) + dir_bytes(&self.boundaries_dir);
        self.disk_bytes.store(total, Ordering::Release);
        Ok(ScannedNvmeIndex { chunks, boundaries })
    }

    /// Queues an atomic single-pass `.safetensors` + Blake3 write on the background I/O thread.
    /// Returns `false` when already stored or the write budget is exhausted.
    pub fn persist_chunk(&mut self, entry: &CachedChunkEntry) -> Result<bool, KvError> {
        if self.has_chunk(entry.hash) || !self.budget.try_reserve(entry.nbytes() + 4096) {
            return Ok(false);
        }
        let job = prepare_chunk_write_job(&self.chunks_dir, entry)?;
        lock(&self.writer).submit(job)?;
        lock(&self.pending_chunks).insert(entry.hash);
        lock(&self.stamps).insert(entry.hash, next_stamp());
        self.chunk_writes.fetch_add(1, Ordering::AcqRel);
        Ok(true)
    }

    /// Queues an atomic prefix boundary snapshot manifest (and optional overrides).
    pub fn persist_boundary(&mut self, snap: &PrefixBoundarySnapshot) -> Result<bool, KvError> {
        if self.has_boundary(snap.chain_hash) || !self.budget.try_reserve(snap.nbytes() + 512) {
            return Ok(false);
        }
        let job = prepare_boundary_write_job(&self.boundaries_dir, snap)?;
        lock(&self.writer).submit(job)?;
        lock(&self.pending_boundaries).insert(snap.chain_hash);
        Ok(true)
    }

    /// Verifies Blake3 digests of multiple chunks in parallel across CPU cores (`~10 GB/s`).
    pub fn verify_chunks_parallel(&self, hashes: &[ChunkHash]) -> Result<(), KvError> {
        self.flush()?;
        par_map(hashes, 8, |_, &h| verify_chunk_file(&self.chunks_dir, h))
            .into_iter()
            .collect()
    }

    /// Enforces `max_disk_bytes` by evicting least-recently-used chunks (and the boundaries that
    /// reference them) after flushing writes.
    pub(crate) fn enforce_disk_budget(
        &self,
        protected: Option<ChunkHash>,
        incoming_bytes: u64,
    ) -> Result<EvictedDiskEntries, KvError> {
        let est_bytes = self
            .disk_bytes
            .load(Ordering::Acquire)
            .saturating_add(incoming_bytes);
        let mut out = EvictedDiskEntries::default();
        if self.max_disk_bytes == 0 || est_bytes <= self.max_disk_bytes {
            return Ok(out);
        }
        self.flush()?;
        let total = dir_bytes(&self.chunks_dir) + dir_bytes(&self.boundaries_dir);
        let entries: Vec<(ChunkHash, u64, u64)> = {
            let stamps = lock(&self.stamps);
            walk_files(&self.chunks_dir)
                .into_iter()
                .filter(|(p, _)| p.extension().is_some_and(|e| e == "json"))
                .filter_map(|(p, meta)| {
                    let hash = ChunkHash::from_hex(p.file_stem()?.to_str()?)?;
                    let st = fs::metadata(p.with_extension("safetensors")).map_or(0, |m| m.len());
                    let stamp = stamps.get(&hash).copied().unwrap_or(0);
                    (protected != Some(hash)).then_some((hash, stamp, meta.len() + st))
                })
                .collect()
        };
        out.chunks = lru_victims(entries, total, self.max_disk_bytes);
        for &hash in &out.chunks {
            remove_pair(&self.chunks_dir, hash);
            lock(&self.stamps).remove(&hash);
        }
        if !out.chunks.is_empty() {
            for (path, _) in walk_files(&self.boundaries_dir) {
                if path.extension().is_none_or(|e| e != "json") {
                    continue;
                }
                let Some(m) = fs::read(&path)
                    .ok()
                    .and_then(|raw| serde_json::from_slice::<BoundaryDiskManifest>(&raw).ok())
                else {
                    continue;
                };
                let term = ChunkHash::from_hex(&m.terminal_chunk_hash_hex);
                if term.is_some_and(|t| out.chunks.contains(&t))
                    && let Some(chain) = ChunkHash::from_hex(&m.chain_hash_hex)
                {
                    remove_pair(&self.boundaries_dir, chain);
                    out.boundaries.push(chain);
                }
            }
        }
        self.disk_bytes.store(
            dir_bytes(&self.chunks_dir) + dir_bytes(&self.boundaries_dir),
            Ordering::Release,
        );
        Ok(out)
    }

    fn touch(&self, hash: ChunkHash) {
        lock(&self.stamps).insert(hash, next_stamp());
    }

    /// Verifies Blake3 digest and loads a chunk from `NVMe` SSD via zero-copy `mmap` safetensors.
    pub fn load_chunk(
        &self,
        backend: &MlxBackend,
        hash: ChunkHash,
    ) -> Result<CachedChunkEntry, KvError> {
        self.flush()?;
        self.touch(hash);
        load_chunk_files(&self.chunks_dir, backend, hash, false)
    }

    /// Loads a chunk whose Blake3 digest was already verified via [`Self::verify_chunks_parallel`].
    pub(crate) fn load_chunk_preverified(
        &self,
        backend: &MlxBackend,
        hash: ChunkHash,
    ) -> Result<CachedChunkEntry, KvError> {
        self.flush()?;
        self.touch(hash);
        load_chunk_files(&self.chunks_dir, backend, hash, true)
    }

    /// Loads a prefix boundary snapshot (verifying Blake3 digest if overrides exist).
    pub fn load_boundary(&self, chain_hash: ChunkHash) -> Result<PrefixBoundarySnapshot, KvError> {
        self.flush()?;
        load_boundary_files(&self.boundaries_dir, chain_hash)
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn remove_pair(dir: &Path, hash: ChunkHash) {
    let hex = hash.to_hex();
    let _ = fs::remove_file(dir.join(format!("{hex}.safetensors")));
    let _ = fs::remove_file(dir.join(format!("{hex}.json")));
}
