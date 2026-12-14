//! Content-addressed `NVMe` SSD persistence tier for `HYPIC-Qwen4` (Blake3-verified zero-copy `mmap`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use oxil_backend::{MlxBackend, SafetensorsShard};

use crate::KvError;
use crate::hypic_store::{CachedChunkEntry, PrefixBoundarySnapshot};
use crate::nvme_codec::{
    BoundaryDiskManifest, ChunkDiskManifest, FORMAT_VERSION, load_chunk_files,
    prepare_chunk_write_job, verify_chunk_file,
};
use crate::nvme_lru::{EvictedDiskEntries, dir_bytes, evict_lru_to_budget, touch_chunk_mtime};
pub(crate) use crate::nvme_lru::{io_err, verify_file_digest};
use crate::nvme_writer::{AsyncNvmeWriter, ManifestDraft, WriteJob};
use crate::types::ChunkHash;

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
    writer: Mutex<AsyncNvmeWriter>,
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
        fs::create_dir_all(&chunks_dir).map_err(|e| KvError::Io(e.to_string()))?;
        fs::create_dir_all(&boundaries_dir).map_err(|e| KvError::Io(e.to_string()))?;
        let disk_bytes = Arc::new(AtomicU64::new(
            dir_bytes(&chunks_dir)? + dir_bytes(&boundaries_dir)?,
        ));
        Ok(Self {
            root,
            chunks_dir,
            boundaries_dir,
            max_disk_bytes,
            writer: Mutex::new(AsyncNvmeWriter::spawn(Arc::clone(&disk_bytes))),
            disk_bytes,
            pending_chunks: Mutex::new(HashSet::new()),
            pending_boundaries: Mutex::new(HashSet::new()),
        })
    }

    /// Root directory of this `NVMe` tier.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Drops completed background `PreparedSafetensorsShard` GPU handles without blocking I/O.
    pub fn drain_completed_writes(&self) -> Result<usize, KvError> {
        let mut writer = self
            .writer
            .lock()
            .map_err(|_| KvError::Io("NVMe writer lock poisoned".into()))?;
        let (_, drained) = writer.drain_nonblocking()?;
        Ok(drained)
    }

    /// Waits for every in-flight background SSD write to finish and drops recycled tensor handles.
    pub fn flush(&self) -> Result<(), KvError> {
        let mut writer = self
            .writer
            .lock()
            .map_err(|_| KvError::Io("NVMe writer lock poisoned".into()))?;
        let _ = writer.flush()?;
        if let Ok(mut pending) = self.pending_chunks.lock() {
            pending.clear();
        }
        if let Ok(mut pending) = self.pending_boundaries.lock() {
            pending.clear();
        }
        Ok(())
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
        for entry in fs::read_dir(&self.chunks_dir).map_err(|e| KvError::Io(e.to_string()))? {
            let path = entry.map_err(|e| KvError::Io(e.to_string()))?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let raw = fs::read(&path).map_err(|e| KvError::Io(e.to_string()))?;
            let manifest: ChunkDiskManifest =
                serde_json::from_slice(&raw).map_err(|e| KvError::Io(e.to_string()))?;
            if let Some(hash) = ChunkHash::from_hex(&manifest.hash_hex) {
                chunks.push((hash, manifest.token_len));
            }
        }

        let mut boundaries = Vec::new();
        for entry in fs::read_dir(&self.boundaries_dir).map_err(|e| KvError::Io(e.to_string()))? {
            let path = entry.map_err(|e| KvError::Io(e.to_string()))?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let raw = fs::read(&path).map_err(|e| KvError::Io(e.to_string()))?;
            let m: BoundaryDiskManifest =
                serde_json::from_slice(&raw).map_err(|e| KvError::Io(e.to_string()))?;
            if let (Some(chain), Some(term)) = (
                ChunkHash::from_hex(&m.chain_hash_hex),
                ChunkHash::from_hex(&m.terminal_chunk_hash_hex),
            ) {
                boundaries.push((chain, term, m.total_tokens));
            }
        }

        let total = dir_bytes(&self.chunks_dir)? + dir_bytes(&self.boundaries_dir)?;
        self.disk_bytes.store(total, Ordering::Release);
        Ok(ScannedNvmeIndex { chunks, boundaries })
    }

    /// Queues an atomic single-pass `.safetensors` + Blake3 write on the background I/O thread.
    pub fn persist_chunk(&mut self, entry: &CachedChunkEntry) -> Result<u64, KvError> {
        let hex = entry.hash.to_hex();
        if self.chunks_dir.join(format!("{hex}.json")).is_file()
            || !mark_pending(&self.pending_chunks, entry.hash)?
        {
            return Ok(0);
        }
        let job = prepare_chunk_write_job(&self.chunks_dir, entry)?;
        self.submit_job(job)
    }

    /// Queues an atomic prefix boundary snapshot manifest (and optional overrides) on the background thread.
    pub fn persist_boundary(&mut self, snap: &PrefixBoundarySnapshot) -> Result<u64, KvError> {
        let hex = snap.chain_hash.to_hex();
        if self.boundaries_dir.join(format!("{hex}.json")).is_file()
            || !mark_pending(&self.pending_boundaries, snap.chain_hash)?
        {
            return Ok(0);
        }
        let job = prepare_boundary_write_job(&self.boundaries_dir, snap)?;
        self.submit_job(job)
    }

    fn submit_job(&self, job: WriteJob) -> Result<u64, KvError> {
        let mut writer = self
            .writer
            .lock()
            .map_err(|_| KvError::Io("NVMe writer lock poisoned".into()))?;
        writer.submit(job)
    }

    /// Verifies Blake3 digests of multiple chunks in parallel across CPU cores (`~10 GB/s`).
    pub fn verify_chunks_parallel(&self, hashes: &[ChunkHash]) -> Result<(), KvError> {
        self.flush()?;
        if hashes.len() <= 1 {
            for &h in hashes {
                verify_chunk_file(&self.chunks_dir, h)?;
            }
            return Ok(());
        }
        let chunks_dir = &self.chunks_dir;
        let workers = std::thread::available_parallelism()
            .map_or(4, usize::from)
            .min(hashes.len())
            .min(8);
        let stride = hashes.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = hashes
                .chunks(stride)
                .map(|slice| {
                    scope.spawn(move || -> Result<(), KvError> {
                        for &h in slice {
                            verify_chunk_file(chunks_dir, h)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            for handle in handles {
                handle.join().map_err(|_| {
                    KvError::Io("parallel Blake3 verification thread panicked".into())
                })??;
            }
            Ok(())
        })
    }

    /// Enforces `max_disk_bytes` by evicting oldest-used chunks/boundaries after flushing writes.
    pub(crate) fn enforce_disk_budget(
        &self,
        protected: Option<ChunkHash>,
        incoming_bytes: u64,
    ) -> Result<EvictedDiskEntries, KvError> {
        let est_bytes = self
            .disk_bytes
            .load(Ordering::Acquire)
            .saturating_add(incoming_bytes);
        if self.max_disk_bytes == 0 || est_bytes <= self.max_disk_bytes {
            return Ok(EvictedDiskEntries::default());
        }
        self.flush()?;
        let (evicted, new_total) = evict_lru_to_budget(
            &self.chunks_dir,
            &self.boundaries_dir,
            self.max_disk_bytes,
            protected,
        )?;
        self.disk_bytes.store(new_total, Ordering::Release);
        Ok(evicted)
    }

    /// Verifies Blake3 digest and loads a chunk from `NVMe` SSD via zero-copy `mmap` safetensors.
    pub fn load_chunk(
        &self,
        backend: &MlxBackend,
        hash: ChunkHash,
    ) -> Result<CachedChunkEntry, KvError> {
        self.flush()?;
        touch_chunk_mtime(&self.chunks_dir, hash);
        load_chunk_files(&self.chunks_dir, backend, hash, false)
    }

    /// Loads a chunk whose Blake3 digest was already verified via [`Self::verify_chunks_parallel`].
    pub(crate) fn load_chunk_preverified(
        &self,
        backend: &MlxBackend,
        hash: ChunkHash,
    ) -> Result<CachedChunkEntry, KvError> {
        self.flush()?;
        touch_chunk_mtime(&self.chunks_dir, hash);
        load_chunk_files(&self.chunks_dir, backend, hash, true)
    }

    /// Loads a prefix boundary snapshot (verifying Blake3 digest if overrides exist).
    pub fn load_boundary(&self, chain_hash: ChunkHash) -> Result<PrefixBoundarySnapshot, KvError> {
        self.flush()?;
        load_boundary_files(&self.boundaries_dir, chain_hash)
    }
}

fn mark_pending(set: &Mutex<HashSet<ChunkHash>>, hash: ChunkHash) -> Result<bool, KvError> {
    let mut guard = set
        .lock()
        .map_err(|_| KvError::Io("NVMe pending lock poisoned".into()))?;
    Ok(guard.insert(hash))
}

fn prepare_boundary_write_job(
    bounds_dir: &Path,
    snap: &PrefixBoundarySnapshot,
) -> Result<WriteJob, KvError> {
    let hex = snap.chain_hash.to_hex();
    let st_path = bounds_dir.join(format!("{hex}.safetensors"));
    let st_tmp = bounds_dir.join(format!(".{hex}.tmp.safetensors"));
    let json_path = bounds_dir.join(format!("{hex}.json"));
    let json_tmp = bounds_dir.join(format!("{hex}.json.tmp"));

    let mut override_gdn_count = 0usize;
    let mut has_override_ple_conv = false;
    let prepared = if snap.override_gdn_states.is_some()
        || snap.override_conv_states.is_some()
        || snap.override_ple_conv.is_some()
    {
        let mut shard = SafetensorsShard::new_empty();
        if let Some(states) = snap.override_gdn_states.as_ref() {
            override_gdn_count = states.len();
            for (i, t) in states.iter().enumerate() {
                shard.insert(&format!("ov.gdn.{i}"), t);
            }
        }
        if let Some(convs) = snap.override_conv_states.as_ref() {
            for (i, t) in convs.iter().enumerate() {
                shard.insert(&format!("ov.conv.{i}"), t);
            }
        }
        if let Some(ple) = snap.override_ple_conv.as_ref() {
            shard.insert("ov.ple.conv", ple);
            has_override_ple_conv = true;
        }
        Some(shard.prepare_streaming_export()?)
    } else {
        None
    };

    let manifest = BoundaryDiskManifest {
        format_version: FORMAT_VERSION,
        chain_hash_hex: hex,
        total_tokens: snap.total_tokens,
        terminal_chunk_hash_hex: snap.terminal_chunk_hash.to_hex(),
        override_gdn_count,
        has_override_ple_conv,
        override_ple_history: snap.override_ple_history.clone(),
        safetensors_blake3: None,
    };
    Ok(WriteJob {
        shard: prepared,
        st_tmp,
        st_path,
        json_tmp,
        json_path,
        manifest: ManifestDraft::Boundary(manifest),
    })
}

fn load_boundary_files(
    bounds_dir: &Path,
    chain_hash: ChunkHash,
) -> Result<PrefixBoundarySnapshot, KvError> {
    let hex = chain_hash.to_hex();
    let json_path = bounds_dir.join(format!("{hex}.json"));
    let raw_json = fs::read(&json_path).map_err(io_err)?;
    let m: BoundaryDiskManifest =
        serde_json::from_slice(&raw_json).map_err(|e| KvError::Io(e.to_string()))?;
    let terminal_chunk_hash = ChunkHash::from_hex(&m.terminal_chunk_hash_hex).ok_or_else(|| {
        KvError::Io("invalid terminal_chunk_hash_hex in boundary manifest".into())
    })?;

    let (override_gdn_states, override_conv_states, override_ple_conv) =
        if let Some(expected_digest) = m.safetensors_blake3.as_deref() {
            let st_path = bounds_dir.join(format!("{hex}.safetensors"));
            verify_file_digest(&st_path, expected_digest, chain_hash)?;
            let mut shard = SafetensorsShard::load(&st_path)?;
            let mut gdn = Vec::with_capacity(m.override_gdn_count);
            let mut conv = Vec::with_capacity(m.override_gdn_count);
            for i in 0..m.override_gdn_count {
                gdn.push(shard.take(&format!("ov.gdn.{i}"))?);
                conv.push(shard.take(&format!("ov.conv.{i}"))?);
            }
            let ple = if m.has_override_ple_conv {
                Some(shard.take("ov.ple.conv")?)
            } else {
                None
            };
            (Some(gdn), Some(conv), ple)
        } else {
            (None, None, None)
        };

    Ok(PrefixBoundarySnapshot {
        chain_hash,
        total_tokens: m.total_tokens,
        terminal_chunk_hash,
        override_gdn_states,
        override_conv_states,
        override_ple_conv,
        override_ple_history: m.override_ple_history,
    })
}
