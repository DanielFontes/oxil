//! In-memory `M5S1` index (prefix / content / anchor lookups, LRU) and cold-boot header scan.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::disk::{lru_victims, stamp_of, walk_files};
use crate::m5_format::{M5ChunkMeta, read_m5s1_header};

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
pub(crate) struct DiskEntry {
    pub(crate) meta: M5ChunkMeta,
    pub(crate) path: PathBuf,
    pub(crate) disk_bytes: u64,
    pub(crate) last_touch: u64,
}

#[derive(Default)]
pub(crate) struct IndexState {
    pub(crate) by_prefix: HashMap<[u8; 32], DiskEntry>,
    pub(crate) by_content: HashMap<[u8; 32], Vec<[u8; 32]>>,
    pub(crate) by_anchor: HashMap<u64, Vec<[u8; 32]>>,
    pub(crate) pending_meta: HashMap<[u8; 32], M5ChunkMeta>,
    pub(crate) total_bytes: u64,
}

impl IndexState {
    pub(crate) fn insert_disk(
        &mut self,
        meta: M5ChunkMeta,
        path: PathBuf,
        disk_bytes: u64,
        last_touch: u64,
    ) {
        let prefix = meta.prefix_hash;
        let _ = self.remove_prefix(&prefix);
        let content = meta.content_hash;
        let anchor = meta.anchor32_hash;
        self.by_prefix.insert(
            prefix,
            DiskEntry {
                meta,
                path,
                disk_bytes,
                last_touch,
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

    pub(crate) fn remove_prefix(&mut self, prefix: &[u8; 32]) -> Option<DiskEntry> {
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

    pub(crate) fn evict_if_over(&mut self, max_bytes: u64) -> Vec<PathBuf> {
        let entries = self
            .by_prefix
            .iter()
            .map(|(&h, e)| (h, e.last_touch, e.disk_bytes))
            .collect();
        lru_victims(entries, self.total_bytes, max_bytes)
            .into_iter()
            .filter_map(|h| self.remove_prefix(&h).map(|e| e.path))
            .collect()
    }

    /// Whether a committed or in-flight chunk already holds this content at this position with
    /// at least the requested sections.
    pub(crate) fn covers_content(&self, want: &M5ChunkMeta) -> bool {
        let covers = |m: &M5ChunkMeta| {
            m.content_hash == want.content_hash
                && (m.tok_start, m.tok_len) == (want.tok_start, want.tok_len)
                && (!want.has_mtp() || m.has_mtp())
                && (!want.has_gdp() || m.has_gdp())
                && (!want.has_hypic() || m.has_hypic())
        };
        self.pending_meta.values().any(covers)
            || self.by_content.get(&want.content_hash).is_some_and(|list| {
                list.iter()
                    .filter_map(|p| self.by_prefix.get(p))
                    .any(|e| covers(&e.meta))
            })
    }
}

/// Indexes every chunk for `expected_fp` under `dir`, deleting stale temp and unreadable files.
pub(crate) fn scan_existing_chunks(dir: &Path, expected_fp: &[u8; 32], state: &mut IndexState) {
    let own_pid_tag = format!(".tmp.{}.", std::process::id());
    for (path, fs_meta) in walk_files(dir) {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.contains(".tmp.") {
            let age = fs_meta.modified().ok().and_then(|t| t.elapsed().ok());
            if name.contains(&own_pid_tag) || age.is_some_and(|a| a > Duration::from_secs(300)) {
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
        if &meta.model_fingerprint == expected_fp {
            let stamp = fs_meta.modified().map_or(0, stamp_of);
            state.insert_disk(meta, path, fs_meta.len(), stamp);
        }
    }
}
