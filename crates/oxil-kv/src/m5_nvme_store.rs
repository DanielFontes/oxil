//! Tiered `NVMe` SSD prefix & HYPIC chunk store (`M5S1`) for Mistral 5 (`NemoChonk`).
//!
//! Features:
//! - Model-fingerprinted sharded directory `<root>/m5s1/<hh>/<prefix_hex>.m5s1` (coexists safely
//!   inside `~/.cache/oxil-hypic` alongside Qwen4 chunks without collisions).
//! - Fast boot indexing reading ONLY the 512-byte verified headers.
//! - Bounded background writer with atomic `.tmp` + `rename` so GPU inference never stalls on SSD.
//! - Up to 8-thread parallel cold hydration verifying per-section BLAKE3.
//! - Dual lookup by `prefix_hash` (exact prefix restore) and `content_hash` (Step 4 HYPIC-M5);
//!   unchanged content at the same position is never rewritten.
//! - Strict in-memory LRU eviction enforcing `max_bytes`, under the shared 24h write budget.

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::KvError;
use crate::disk::{BackgroundWriter, io_err, next_stamp, par_map, walk_files, write_atomic};
use crate::m5_format::{
    M5ChunkMeta, M5ChunkRecord, M5S1_FLAG_HAS_GDP, M5S1_FLAG_HAS_HYPIC, M5S1_FLAG_HAS_MTP,
    M5SectionMask, encode_m5s1_to_writer, hash32_to_hex, read_m5s1_file,
};
use crate::m5_index::{IndexState, M5StoreStats, scan_existing_chunks};
use crate::write_budget::WriteBudgetGuard;

const M5_WRITER_QUEUE_CAP: usize = 4;
const MAX_HYDRATE_THREADS: usize = 8;

struct WriteJob {
    record: M5ChunkRecord,
    final_path: PathBuf,
    tmp_path: PathBuf,
}

/// Persistent `NVMe` SSD prefix & HYPIC chunk store for Mistral 5.
pub struct M5NvmeStore {
    root_dir: PathBuf,
    model_fingerprint: [u8; 32],
    index: Arc<Mutex<IndexState>>,
    max_bytes: u64,
    budget: Arc<WriteBudgetGuard>,
    writer: Mutex<BackgroundWriter<WriteJob, ()>>,
    tmp_seq: AtomicU64,
}

impl M5NvmeStore {
    /// Opens or initializes an `M5S1` store under `<root>/m5s1/<fp16>` for `model_fingerprint`.
    pub fn open(root: &Path, max_bytes: u64, model_fingerprint: [u8; 32]) -> Result<Self, KvError> {
        let fp_hex = hash32_to_hex(&model_fingerprint);
        let m5_dir = root.join("m5s1").join(&fp_hex[..16]);
        fs::create_dir_all(&m5_dir).map_err(io_err)?;

        let budget = WriteBudgetGuard::global();
        budget.seed_from_dir(&m5_dir, &walk_files(&m5_dir));
        let mut initial = IndexState::default();
        scan_existing_chunks(&m5_dir, &model_fingerprint, &mut initial);
        for p in initial.evict_if_over(max_bytes) {
            let _ = fs::remove_file(p);
        }

        let index = Arc::new(Mutex::new(initial));
        let shared = Arc::clone(&index);
        let writer = BackgroundWriter::spawn("oxil-m5-nvme", M5_WRITER_QUEUE_CAP, move |job| {
            execute_write_job(job, &shared, max_bytes);
            Ok(())
        });

        Ok(Self {
            root_dir: m5_dir,
            model_fingerprint,
            index,
            max_bytes,
            budget,
            writer: Mutex::new(writer),
            tmp_seq: AtomicU64::new(1),
        })
    }

    /// Replaces the process-wide write budget (tests / embedders).
    #[must_use]
    pub fn with_write_budget(mut self, budget: Arc<WriteBudgetGuard>) -> Self {
        self.budget = budget;
        self
    }

    /// Whether unchanged content at this position is already stored with the wanted sections.
    #[must_use]
    pub fn covers_content(&self, want: &M5ChunkMeta) -> bool {
        self.lock_index().covers_content(want)
    }

    /// Returns the `m5s1` storage root directory.
    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Returns the active model fingerprint enforced on every read/write.
    #[must_use]
    pub const fn model_fingerprint(&self) -> &[u8; 32] {
        &self.model_fingerprint
    }

    fn lock_index(&self) -> MutexGuard<'_, IndexState> {
        lock(&self.index)
    }

    /// Returns current store statistics.
    #[must_use]
    pub fn stats(&self) -> M5StoreStats {
        let guard = self.lock_index();
        M5StoreStats {
            chunk_count: guard.by_prefix.len(),
            total_bytes: guard.total_bytes,
            max_bytes: self.max_bytes,
            pending_writes: guard.pending_meta.len(),
        }
    }

    /// Looks up chunk metadata by `prefix_hash` (checking both committed and in-flight writes).
    #[must_use]
    pub fn lookup_prefix(&self, prefix_hash: &[u8; 32]) -> Option<M5ChunkMeta> {
        let guard = self.lock_index();
        if let Some(m) = guard.pending_meta.get(prefix_hash) {
            return Some(m.clone());
        }
        guard.by_prefix.get(prefix_hash).map(|e| e.meta.clone())
    }

    /// Looks up the most recently touched chunk metadata matching `content_hash` (for HYPIC-M5).
    #[must_use]
    pub fn lookup_content(&self, content_hash: &[u8; 32]) -> Option<M5ChunkMeta> {
        let guard = self.lock_index();
        let prefixes = guard.by_content.get(content_hash)?;
        prefixes
            .iter()
            .filter_map(|p| guard.by_prefix.get(p))
            .max_by_key(|e| e.last_touch)
            .map(|e| e.meta.clone())
    }

    /// Returns all cached chunk metadata with HYPIC transitions whose first 32 tokens match `anchor32`.
    #[must_use]
    pub fn lookup_hypic_anchor(&self, anchor32: u64) -> Vec<M5ChunkMeta> {
        if anchor32 == 0 {
            return Vec::new();
        }
        let guard = self.lock_index();
        let mut out = Vec::new();
        if let Some(prefixes) = guard.by_anchor.get(&anchor32) {
            for p in prefixes {
                if let Some(e) = guard.by_prefix.get(p)
                    && e.meta.has_hypic()
                {
                    out.push(e.meta.clone());
                }
            }
        }
        for m in guard.pending_meta.values() {
            if m.anchor32_hash == anchor32 && m.has_hypic() {
                out.push(m.clone());
            }
        }
        out
    }

    /// Returns whether any HYPIC-stitched chunks are currently indexed or pending in the store.
    #[must_use]
    pub fn has_any_hypic_anchors(&self) -> bool {
        let guard = self.lock_index();
        !guard.by_anchor.is_empty()
            || guard
                .pending_meta
                .values()
                .any(|m| m.anchor32_hash != 0 && m.has_hypic())
    }

    /// Queues an `M5ChunkRecord` for atomic background persistence on NVMe.
    ///
    /// Skips writes whose content is already stored at the same position with equal or richer
    /// sections, section downgrades, and writes over the 24h budget.
    pub fn put_async(&self, mut record: M5ChunkRecord) -> Result<bool, KvError> {
        record.meta.model_fingerprint = self.model_fingerprint;
        let wants_gdp = !record.gdp_bytes.is_empty();
        let wants_hypic = !record.hypic_bytes.is_empty();
        record.meta.flags = (record.meta.flags & M5S1_FLAG_HAS_MTP)
            | if wants_gdp { M5S1_FLAG_HAS_GDP } else { 0 }
            | if wants_hypic { M5S1_FLAG_HAS_HYPIC } else { 0 };
        record.meta.kv_len = u64::try_from(record.kv_bytes.len()).unwrap_or(0);
        record.meta.idx_len = u64::try_from(record.idx_bytes.len()).unwrap_or(0);
        record.meta.gdp_len = u64::try_from(record.gdp_bytes.len()).unwrap_or(0);
        record.meta.hypic_len = u64::try_from(record.hypic_bytes.len()).unwrap_or(0);
        if !wants_hypic {
            record.meta.anchor32_hash = 0;
        }
        let prefix = record.meta.prefix_hash;
        // Held until the job is queued, so a concurrent `flush` cannot miss a pending entry.
        let mut writer = lock(&self.writer);
        {
            let mut guard = self.lock_index();
            let downgrade = guard.by_prefix.get_mut(&prefix).is_some_and(|existing| {
                existing.last_touch = next_stamp();
                (existing.meta.has_gdp() && !wants_gdp)
                    || (existing.meta.has_hypic() && !wants_hypic)
            });
            if downgrade || guard.pending_meta.contains_key(&prefix) {
                return Ok(false);
            }
            if guard.covers_content(&record.meta) {
                return Ok(false);
            }
            let m = &record.meta;
            let bytes = 4096 + m.kv_len + m.idx_len + m.gdp_len + m.hypic_len;
            if !self.budget.try_reserve(bytes) {
                return Ok(false);
            }
            guard.pending_meta.insert(prefix, record.meta.clone());
        }

        let final_path = self.chunk_path(&prefix);
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            ".{}.tmp.{}.{seq}",
            hash32_to_hex(&prefix),
            std::process::id()
        );
        let tmp_path = final_path.parent().unwrap_or(&self.root_dir).join(tmp_name);

        let job = WriteJob {
            record,
            final_path,
            tmp_path,
        };
        if let Err(err) = writer.submit(job) {
            self.lock_index().pending_meta.remove(&prefix);
            return Err(err);
        }
        Ok(true)
    }

    /// Blocks until all queued asynchronous writes have been atomically committed to disk.
    pub fn flush(&self) {
        // Jobs report failures through the index, so there is no error to surface here.
        let _ = lock(&self.writer).flush();
    }

    /// Loads and verifies a single chunk by `prefix_hash` with the requested [`M5SectionMask`].
    pub fn load_by_prefix(
        &self,
        prefix_hash: &[u8; 32],
        mask: M5SectionMask,
    ) -> Result<Option<M5ChunkRecord>, KvError> {
        self.flush_if_pending(&[*prefix_hash]);
        let path = {
            let mut guard = self.lock_index();
            match guard.by_prefix.get_mut(prefix_hash) {
                Some(entry) => {
                    entry.last_touch = next_stamp();
                    entry.path.clone()
                }
                None => return Ok(None),
            }
        };
        match read_m5s1_file(&path, &self.model_fingerprint, mask) {
            Ok(rec) => Ok(Some(rec)),
            Err(err) => {
                if matches!(err, KvError::CorruptedPage { .. }) {
                    self.invalidate_corrupt(prefix_hash, &path);
                }
                Err(err)
            }
        }
    }

    /// Loads and verifies the newest chunk matching `content_hash` (used by Step 4 HYPIC-M5).
    pub fn load_by_content(
        &self,
        content_hash: &[u8; 32],
        mask: M5SectionMask,
    ) -> Result<Option<M5ChunkRecord>, KvError> {
        let Some(meta) = self.lookup_content(content_hash) else {
            return Ok(None);
        };
        self.load_by_prefix(&meta.prefix_hash, mask)
    }

    /// Hydrates an ordered prefix chain in parallel (up to 8 NVMe reader threads).
    ///
    /// Intermediate chunks load ONLY `kv + idx` (skipping intermediate 27.1 MiB GDP snapshots);
    /// the final chunk also loads `gdp_bytes` when `load_last_gdp` is `true`.
    pub fn hydrate_prefix_chain(
        &self,
        prefix_hashes: &[[u8; 32]],
        load_last_gdp: bool,
    ) -> Result<Vec<M5ChunkRecord>, KvError> {
        if prefix_hashes.is_empty() {
            return Ok(Vec::new());
        }
        self.flush_if_pending(prefix_hashes);

        let mut paths = Vec::with_capacity(prefix_hashes.len());
        {
            let mut guard = self.lock_index();
            for h in prefix_hashes {
                let Some(entry) = guard.by_prefix.get_mut(h) else {
                    return Err(KvError::Io(format!(
                        "missing M5S1 prefix chunk {}",
                        hash32_to_hex(h)
                    )));
                };
                entry.last_touch = next_stamp();
                paths.push(entry.path.clone());
            }
        }

        let last_idx = prefix_hashes.len() - 1;
        let fp = self.model_fingerprint;
        let results = par_map(&paths, MAX_HYDRATE_THREADS, |i, path| {
            let mask = if i == last_idx && load_last_gdp {
                M5SectionMask::KV_AND_GDP
            } else {
                M5SectionMask::KV_ONLY
            };
            read_m5s1_file(path, &fp, mask)
        });

        let mut out = Vec::with_capacity(prefix_hashes.len());
        for (i, result) in results.into_iter().enumerate() {
            match result {
                Ok(rec) => out.push(rec),
                Err(err) => {
                    if matches!(err, KvError::CorruptedPage { .. }) {
                        self.invalidate_corrupt(&prefix_hashes[i], &paths[i]);
                    }
                    return Err(err);
                }
            }
        }
        Ok(out)
    }

    fn flush_if_pending(&self, hashes: &[[u8; 32]]) {
        let needs_flush = {
            let guard = self.lock_index();
            hashes.iter().any(|h| guard.pending_meta.contains_key(h))
        };
        if needs_flush {
            self.flush();
        }
    }

    fn invalidate_corrupt(&self, prefix_hash: &[u8; 32], path: &Path) {
        let mut guard = self.lock_index();
        let _ = guard.remove_prefix(prefix_hash);
        drop(guard);
        let _ = fs::remove_file(path);
    }

    fn chunk_path(&self, prefix_hash: &[u8; 32]) -> PathBuf {
        let hex = hash32_to_hex(prefix_hash);
        self.root_dir.join(&hex[..2]).join(format!("{hex}.m5s1"))
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn execute_write_job(job: WriteJob, index: &Mutex<IndexState>, max_bytes: u64) {
    let prefix = job.record.meta.prefix_hash;
    let res = write_chunk(&job);
    let evicted = {
        let mut guard = lock(index);
        guard.pending_meta.remove(&prefix);
        if let Ok(bytes) = res {
            guard.insert_disk(job.record.meta, job.final_path, bytes, next_stamp());
        }
        guard.evict_if_over(max_bytes)
    };
    for p in evicted {
        let _ = fs::remove_file(p);
    }
}

fn write_chunk(job: &WriteJob) -> Result<u64, KvError> {
    if let Some(parent) = job.final_path.parent() {
        fs::create_dir_all(parent).map_err(io_err)?;
    }
    write_atomic(&job.tmp_path, &job.final_path, |tmp| {
        let file = File::create(tmp).map_err(io_err)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        let written = encode_m5s1_to_writer(&job.record, &mut writer)?;
        writer.into_inner().map_err(|e| io_err(e.into_error()))?;
        Ok(written)
    })
}
