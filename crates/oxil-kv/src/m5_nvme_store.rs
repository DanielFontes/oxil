//! Tiered `NVMe` SSD prefix & HYPIC chunk store (`M5S1`) for Mistral 5 (`NemoChonk`).
//!
//! Features:
//! - Model-fingerprinted sharded directory `<root>/m5s1/<hh>/<prefix_hex>.m5s1` (coexists safely
//!   inside `~/.cache/oxil-hypic` alongside Qwen4 chunks without collisions).
//! - Fast boot indexing reading ONLY the 512-byte verified headers.
//! - Bounded background writer with atomic `.tmp` + `rename` so GPU inference never stalls on SSD.
//! - Up to 8-thread parallel cold hydration (`std::thread::scope`) verifying per-section BLAKE3.
//! - Dual lookup by `prefix_hash` (exact prefix restore) and `content_hash` (Step 4 HYPIC-M5).
//! - Strict LRU eviction enforcing `max_bytes`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use std::time::{Duration, SystemTime};

use crate::KvError;
use crate::m5_format::{
    M5ChunkMeta, M5ChunkRecord, M5S1_FLAG_HAS_GDP, M5S1_FLAG_HAS_HYPIC, M5S1_FLAG_HAS_MTP,
    M5SectionMask, encode_m5s1_to_writer, hash32_to_hex, read_m5s1_file, read_m5s1_header,
};

const M5_WRITER_QUEUE_CAP: usize = 4;
const MAX_HYDRATE_THREADS: usize = 8;

/// Runtime statistics for [`M5NvmeStore`].
#[derive(Debug, Clone, Copy, Default)]
pub struct M5StoreStats {
    /// Number of verified chunks indexed on disk for the active model fingerprint.
    pub chunk_count: usize,
    /// Total bytes on disk across indexed chunks.
    pub total_bytes: u64,
    /// Configured maximum disk cap in bytes (`0` = unlimited).
    pub max_bytes: u64,
    /// Number of background writes still in flight.
    pub pending_writes: usize,
}

#[derive(Debug, Clone)]
struct DiskEntry {
    meta: M5ChunkMeta,
    path: PathBuf,
    disk_bytes: u64,
    last_touch: u64,
}

#[derive(Default)]
struct IndexState {
    by_prefix: HashMap<[u8; 32], DiskEntry>,
    by_content: HashMap<[u8; 32], Vec<[u8; 32]>>,
    by_anchor: HashMap<u64, Vec<[u8; 32]>>,
    pending_meta: HashMap<[u8; 32], M5ChunkMeta>,
    total_bytes: u64,
    clock: u64,
    in_flight: usize,
}

impl IndexState {
    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn insert_disk(&mut self, meta: M5ChunkMeta, path: PathBuf, disk_bytes: u64) {
        let prefix = meta.prefix_hash;
        let _ = self.remove_prefix(&prefix);
        let tick = self.next_tick();
        let content = meta.content_hash;
        let anchor = meta.anchor32_hash;
        self.by_prefix.insert(
            prefix,
            DiskEntry {
                meta,
                path,
                disk_bytes,
                last_touch: tick,
            },
        );
        self.total_bytes = self.total_bytes.saturating_add(disk_bytes);
        let list = self.by_content.entry(content).or_default();
        if !list.contains(&prefix) {
            list.push(prefix);
        }
        if anchor != 0 {
            let alist = self.by_anchor.entry(anchor).or_default();
            if !alist.contains(&prefix) {
                alist.push(prefix);
            }
        }
    }

    fn remove_prefix(&mut self, prefix: &[u8; 32]) -> Option<DiskEntry> {
        let entry = self.by_prefix.remove(prefix)?;
        self.total_bytes = self.total_bytes.saturating_sub(entry.disk_bytes);
        if let Some(list) = self.by_content.get_mut(&entry.meta.content_hash) {
            list.retain(|h| h != prefix);
            if list.is_empty() {
                self.by_content.remove(&entry.meta.content_hash);
            }
        }
        if entry.meta.anchor32_hash != 0
            && let Some(alist) = self.by_anchor.get_mut(&entry.meta.anchor32_hash)
        {
            alist.retain(|h| h != prefix);
            if alist.is_empty() {
                self.by_anchor.remove(&entry.meta.anchor32_hash);
            }
        }
        Some(entry)
    }

    fn evict_if_over(&mut self, max_bytes: u64) -> Vec<PathBuf> {
        if max_bytes == 0 || self.total_bytes <= max_bytes {
            return Vec::new();
        }
        let mut victims: Vec<([u8; 32], u64)> = self
            .by_prefix
            .iter()
            .map(|(&h, e)| (h, e.last_touch))
            .collect();
        victims.sort_unstable_by_key(|&(_, tick)| tick);
        let mut to_delete = Vec::new();
        for (h, _) in victims {
            if self.total_bytes <= max_bytes {
                break;
            }
            if let Some(entry) = self.remove_prefix(&h) {
                to_delete.push(entry.path);
            }
        }
        to_delete
    }
}

struct WriteJob {
    record: M5ChunkRecord,
    final_path: PathBuf,
    tmp_path: PathBuf,
}

struct SharedState {
    index: Mutex<IndexState>,
    flushed_cv: Condvar,
    max_bytes: u64,
}

/// Persistent `NVMe` SSD prefix & HYPIC chunk store for Mistral 5.
pub struct M5NvmeStore {
    root_dir: PathBuf,
    model_fingerprint: [u8; 32],
    shared: Arc<SharedState>,
    tx: Mutex<Option<SyncSender<WriteJob>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    tmp_seq: AtomicU64,
}

impl M5NvmeStore {
    /// Opens or initializes an `M5S1` store under `<root>/m5s1/<fp16>` for `model_fingerprint`.
    pub fn open(root: &Path, max_bytes: u64, model_fingerprint: [u8; 32]) -> Result<Self, KvError> {
        let fp_hex = hash32_to_hex(&model_fingerprint);
        let m5_dir = root.join("m5s1").join(&fp_hex[..16]);
        fs::create_dir_all(&m5_dir).map_err(|e| KvError::Io(e.to_string()))?;

        let mut initial = IndexState::default();
        scan_existing_chunks(&m5_dir, &model_fingerprint, &mut initial);
        let stale = initial.evict_if_over(max_bytes);
        for p in stale {
            let _ = fs::remove_file(p);
        }

        let shared = Arc::new(SharedState {
            index: Mutex::new(initial),
            flushed_cv: Condvar::new(),
            max_bytes,
        });
        let (tx, rx) = mpsc::sync_channel::<WriteJob>(M5_WRITER_QUEUE_CAP);
        let shared_bg = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("oxil-m5-nvme".into())
            .spawn(move || writer_loop(&rx, &shared_bg))
            .ok();
        let tx_opt = worker.as_ref().map(|_| tx);

        Ok(Self {
            root_dir: m5_dir,
            model_fingerprint,
            shared,
            tx: Mutex::new(tx_opt),
            worker: Mutex::new(worker),
            tmp_seq: AtomicU64::new(1),
        })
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

    fn lock_index(&self) -> std::sync::MutexGuard<'_, IndexState> {
        self.shared
            .index
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Returns current store statistics.
    #[must_use]
    pub fn stats(&self) -> M5StoreStats {
        let guard = self.lock_index();
        M5StoreStats {
            chunk_count: guard.by_prefix.len(),
            total_bytes: guard.total_bytes,
            max_bytes: self.shared.max_bytes,
            pending_writes: guard.in_flight,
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
    /// Skips redundant disk writes if `prefix_hash` is already persisted with equal or richer
    /// sections (for example, already containing GDP/HYPIC sections).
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

        {
            let mut guard = self.lock_index();
            let skip = guard.by_prefix.get(&prefix).is_some_and(|existing| {
                let covers_gdp = !wants_gdp || existing.meta.has_gdp();
                let covers_hypic = !wants_hypic || existing.meta.has_hypic();
                let would_downgrade = (existing.meta.has_gdp() && !wants_gdp)
                    || (existing.meta.has_hypic() && !wants_hypic);
                (covers_gdp && covers_hypic) || would_downgrade
            });
            if skip {
                let tick = guard.next_tick();
                if let Some(existing) = guard.by_prefix.get_mut(&prefix) {
                    existing.last_touch = tick;
                }
                return Ok(false);
            }
            if guard.pending_meta.contains_key(&prefix) {
                return Ok(false);
            }
            guard.pending_meta.insert(prefix, record.meta.clone());
            guard.in_flight += 1;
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

        let tx_clone = self
            .tx
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(tx) = tx_clone {
            if tx.send(job).is_err() {
                let mut guard = self.lock_index();
                guard.pending_meta.remove(&prefix);
                guard.in_flight = guard.in_flight.saturating_sub(1);
                self.shared.flushed_cv.notify_all();
                return Err(KvError::Io("M5 NVMe writer channel closed".into()));
            }
            Ok(true)
        } else {
            execute_write_job(job, &self.shared);
            Ok(true)
        }
    }

    /// Blocks until all queued asynchronous writes have been atomically committed to disk.
    pub fn flush(&self) {
        let mut guard = self.lock_index();
        while guard.in_flight > 0 {
            guard = self
                .shared
                .flushed_cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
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
            let tick = guard.next_tick();
            match guard.by_prefix.get_mut(prefix_hash) {
                Some(entry) => {
                    entry.last_touch = tick;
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
                let tick = guard.next_tick();
                let Some(entry) = guard.by_prefix.get_mut(h) else {
                    return Err(KvError::Io(format!(
                        "missing M5S1 prefix chunk {}",
                        hash32_to_hex(h)
                    )));
                };
                entry.last_touch = tick;
                paths.push(entry.path.clone());
            }
        }

        let last_idx = prefix_hashes.len() - 1;
        let fp = self.model_fingerprint;
        let num_workers = paths.len().min(MAX_HYDRATE_THREADS);
        let mut results: Vec<Option<Result<M5ChunkRecord, KvError>>> =
            (0..paths.len()).map(|_| None).collect();

        if num_workers <= 1 {
            for (i, path) in paths.iter().enumerate() {
                let mask = if i == last_idx && load_last_gdp {
                    M5SectionMask::KV_AND_GDP
                } else {
                    M5SectionMask::KV_ONLY
                };
                results[i] = Some(read_m5s1_file(path, &fp, mask));
            }
        } else {
            let next_idx = AtomicU64::new(0);
            let total = paths.len();
            let slots: Vec<Mutex<Option<Result<M5ChunkRecord, KvError>>>> =
                (0..total).map(|_| Mutex::new(None)).collect();
            thread::scope(|scope| {
                for _ in 0..num_workers {
                    let paths_ref = &paths;
                    let next_ref = &next_idx;
                    let slots_ref = &slots;
                    scope.spawn(move || {
                        loop {
                            let i = usize::try_from(next_ref.fetch_add(1, Ordering::Relaxed))
                                .unwrap_or(total);
                            if i >= total {
                                break;
                            }
                            let mask = if i == last_idx && load_last_gdp {
                                M5SectionMask::KV_AND_GDP
                            } else {
                                M5SectionMask::KV_ONLY
                            };
                            let res = read_m5s1_file(&paths_ref[i], &fp, mask);
                            *slots_ref[i]
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(res);
                        }
                    });
                }
            });
            for (i, slot) in slots.into_iter().enumerate() {
                results[i] = slot.into_inner().ok().flatten();
            }
        }

        let mut out = Vec::with_capacity(prefix_hashes.len());
        for (i, slot) in results.into_iter().enumerate() {
            match slot {
                Some(Ok(rec)) => out.push(rec),
                Some(Err(err)) => {
                    if matches!(err, KvError::CorruptedPage { .. }) {
                        self.invalidate_corrupt(&prefix_hashes[i], &paths[i]);
                    }
                    return Err(err);
                }
                None => {
                    return Err(KvError::Io("parallel M5S1 hydration missed a slot".into()));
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

impl Drop for M5NvmeStore {
    fn drop(&mut self) {
        self.flush();
        if let Ok(mut tx) = self.tx.lock() {
            tx.take();
        }
        if let Ok(mut w) = self.worker.lock()
            && let Some(handle) = w.take()
        {
            let _ = handle.join();
        }
    }
}

fn writer_loop(rx: &Receiver<WriteJob>, shared: &Arc<SharedState>) {
    while let Ok(job) = rx.recv() {
        execute_write_job(job, shared);
    }
}

fn execute_write_job(job: WriteJob, shared: &Arc<SharedState>) {
    let prefix = job.record.meta.prefix_hash;
    let res = write_chunk_atomic(&job.record, &job.tmp_path, &job.final_path);
    let evicted = {
        let mut guard = shared
            .index
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.pending_meta.remove(&prefix);
        if let Ok(bytes) = res {
            guard.insert_disk(job.record.meta, job.final_path, bytes);
        }
        guard.in_flight = guard.in_flight.saturating_sub(1);
        let victims = guard.evict_if_over(shared.max_bytes);
        shared.flushed_cv.notify_all();
        victims
    };
    for p in evicted {
        let _ = fs::remove_file(p);
    }
}

fn write_chunk_atomic(
    record: &M5ChunkRecord,
    tmp_path: &Path,
    final_path: &Path,
) -> Result<u64, KvError> {
    if let Some(parent) = final_path.parent() {
        fs::create_dir_all(parent).map_err(|e| KvError::Io(e.to_string()))?;
    }
    let file = File::create(tmp_path).map_err(|e| KvError::Io(e.to_string()))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    let written = match encode_m5s1_to_writer(record, &mut writer) {
        Ok(n) => n,
        Err(e) => {
            drop(writer);
            let _ = fs::remove_file(tmp_path);
            return Err(e);
        }
    };
    let file = match writer.into_inner() {
        Ok(f) => f,
        Err(e) => {
            let _ = fs::remove_file(tmp_path);
            return Err(KvError::Io(e.to_string()));
        }
    };
    if let Err(e) = file.sync_data() {
        drop(file);
        let _ = fs::remove_file(tmp_path);
        return Err(KvError::Io(e.to_string()));
    }
    drop(file);
    if let Err(e) = fs::rename(tmp_path, final_path) {
        let _ = fs::remove_file(tmp_path);
        return Err(KvError::Io(e.to_string()));
    }
    Ok(written)
}

fn scan_existing_chunks(dir: &Path, expected_fp: &[u8; 32], state: &mut IndexState) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let own_pid_tag = format!(".tmp.{}.", std::process::id());
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_existing_chunks(&path, expected_fp, state);
            continue;
        }
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.contains(".tmp.") {
            let is_stale = name.contains(&own_pid_tag)
                || fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|t| SystemTime::now().duration_since(t).ok())
                    .is_some_and(|age| age > Duration::from_secs(300));
            if is_stale {
                let _ = fs::remove_file(&path);
            }
            continue;
        }
        if !path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("m5s1"))
        {
            continue;
        }
        let Ok(meta) = read_m5s1_header(&path) else {
            let _ = fs::remove_file(&path);
            continue;
        };
        if &meta.model_fingerprint != expected_fp {
            continue;
        }
        let disk_bytes = fs::metadata(&path).map_or(0, |m| m.len());
        state.insert_disk(meta, path, disk_bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m5_format::{M5S1_FLAG_HAS_GDP, M5S1_FLAG_HAS_MTP};

    fn make_record(
        id: u8,
        tok_start: u32,
        tok_len: u32,
        fp: [u8; 32],
        with_gdp: bool,
    ) -> M5ChunkRecord {
        let kv_bytes = vec![id.wrapping_add(1); 6000];
        let idx_bytes = vec![id.wrapping_add(2); 2048];
        let gdp_bytes = if with_gdp {
            vec![id.wrapping_add(3); 8192]
        } else {
            Vec::new()
        };
        M5ChunkRecord {
            meta: M5ChunkMeta {
                flags: M5S1_FLAG_HAS_MTP | if with_gdp { M5S1_FLAG_HAS_GDP } else { 0 },
                kv_mode: 1,
                tok_start,
                tok_len,
                num_dsa_layers: 8,
                num_gdp_layers: 32,
                dsa_kv_row_bytes: 288,
                dsa_idx_row_bytes: 132,
                model_fingerprint: fp,
                prefix_hash: *blake3::hash(&[b'p', id]).as_bytes(),
                content_hash: *blake3::hash(&[b'c', id]).as_bytes(),
                kv_len: u64::try_from(kv_bytes.len()).unwrap_or(0),
                idx_len: u64::try_from(idx_bytes.len()).unwrap_or(0),
                gdp_len: u64::try_from(gdp_bytes.len()).unwrap_or(0),
                hypic_len: 0,
                kv_idx_blake3: [0u8; 32],
                gdp_blake3: [0u8; 32],
                hypic_blake3: [0u8; 32],
                anchor32_hash: 0xDEAD_BEEF_0000_0000u64 | u64::from(id),
            },
            kv_bytes,
            idx_bytes,
            gdp_bytes,
            hypic_bytes: Vec::new(),
        }
    }

    #[test]
    fn m5s1_roundtrip_parallel_hydration_and_corruption_detection() {
        let root = std::env::temp_dir().join(format!("oxil_m5s1_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let fp = *blake3::hash(b"mistral5-test-fp").as_bytes();

        let store = M5NvmeStore::open(&root, 1024 * 1024 * 10, fp);
        assert!(store.is_ok());
        let Ok(store) = store else { return };

        let mut hashes = Vec::new();
        for i in 0..6u8 {
            let rec = make_record(i, u32::from(i) * 512, 512, fp, true);
            hashes.push(rec.meta.prefix_hash);
            let queued = store.put_async(rec);
            assert!(queued.is_ok());
        }
        store.flush();
        assert_eq!(store.stats().chunk_count, 6);

        // Cold reopen from disk — must rebuild index from 512-byte headers only.
        drop(store);
        let reopened = M5NvmeStore::open(&root, 1024 * 1024 * 10, fp);
        assert!(reopened.is_ok());
        let Ok(reopened) = reopened else { return };
        assert_eq!(reopened.stats().chunk_count, 6);

        // Parallel hydrate chain: intermediate chunks skip GDP, last chunk loads GDP.
        let hydrated = reopened.hydrate_prefix_chain(&hashes, true);
        assert!(hydrated.is_ok());
        let Ok(chain) = hydrated else { return };
        assert_eq!(chain.len(), 6);
        for (i, rec) in chain.iter().enumerate() {
            assert_eq!(rec.kv_bytes.len(), 6000);
            assert_eq!(rec.idx_bytes.len(), 2048);
            if i + 1 == chain.len() {
                assert_eq!(rec.gdp_bytes.len(), 8192);
            } else {
                assert_eq!(rec.gdp_bytes.len(), 0);
            }
        }

        // Flip 1 byte in chunk 2 KV payload -> BLAKE3 verification must catch and invalidate.
        let hex = hash32_to_hex(&hashes[2]);
        let path2 = reopened
            .root_dir()
            .join(&hex[..2])
            .join(format!("{hex}.m5s1"));
        let Ok(mut raw) = fs::read(&path2) else {
            return;
        };
        raw[4100] ^= 0xFF;
        assert!(fs::write(&path2, &raw).is_ok());
        let err = reopened.load_by_prefix(&hashes[2], M5SectionMask::KV_ONLY);
        assert!(matches!(err, Err(KvError::CorruptedPage { .. })));
        assert!(reopened.lookup_prefix(&hashes[2]).is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn m5s1_lru_eviction_enforces_max_bytes() {
        let root = std::env::temp_dir().join(format!("oxil_m5s1_lru_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let fp = *blake3::hash(b"mistral5-lru-fp").as_bytes();

        // Each record is 4096 (hdr) + 8192 (kv) + 4096 (idx) + 8192 (gdp) = 24576 B.
        // Cap at 60_000 B -> at most 2 chunks survive.
        let Ok(store) = M5NvmeStore::open(&root, 60_000, fp) else {
            return;
        };
        let mut hashes = Vec::new();
        for i in 0..4u8 {
            let rec = make_record(i, u32::from(i) * 512, 512, fp, true);
            hashes.push(rec.meta.prefix_hash);
            let _ = store.put_async(rec);
            store.flush();
        }
        let st = store.stats();
        assert!(st.total_bytes <= 60_000);
        assert_eq!(st.chunk_count, 2);
        assert!(store.lookup_prefix(&hashes[0]).is_none());
        assert!(store.lookup_prefix(&hashes[1]).is_none());
        assert!(store.lookup_prefix(&hashes[2]).is_some());
        assert!(store.lookup_prefix(&hashes[3]).is_some());

        let _ = fs::remove_dir_all(&root);
    }
}
