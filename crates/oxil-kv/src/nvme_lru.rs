//! On-disk LRU eviction and touch helpers keeping `NVMe` SSD cache within `--ssd-max-gb`.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::KvError;
use crate::nvme_codec::BoundaryDiskManifest;
use crate::types::{ChunkHash, PageId};

/// Chunk and boundary hashes removed from disk during LRU budget enforcement.
#[derive(Default)]
pub(crate) struct EvictedDiskEntries {
    pub chunks: Vec<ChunkHash>,
    pub boundaries: Vec<ChunkHash>,
}

/// Sums regular file sizes directly inside `dir`.
pub(crate) fn dir_bytes(dir: &Path) -> Result<u64, KvError> {
    let mut sum = 0u64;
    for entry in fs::read_dir(dir).map_err(io_err)? {
        let meta = entry.map_err(io_err)?.metadata().map_err(io_err)?;
        if meta.is_file() {
            sum += meta.len();
        }
    }
    Ok(sum)
}

/// Updates chunk manifest `mtime` on reuse so hot system/file chunks stay at the MRU end.
pub(crate) fn touch_chunk_mtime(chunks_dir: &Path, hash: ChunkHash) {
    let path = chunks_dir.join(format!("{}.json", hash.to_hex()));
    if let Ok(file) = OpenOptions::new().write(true).open(&path) {
        let _ = file.set_modified(SystemTime::now());
    }
}

/// Evicts oldest-used `.safetensors`/`.json` chunks (and any boundary referencing them) until
/// total disk usage `<= max_bytes`, skipping `protected` if provided.
pub(crate) fn evict_lru_to_budget(
    chunks_dir: &Path,
    boundaries_dir: &Path,
    max_bytes: u64,
    protected: Option<ChunkHash>,
) -> Result<(EvictedDiskEntries, u64), KvError> {
    let mut total = dir_bytes(chunks_dir)? + dir_bytes(boundaries_dir)?;
    if max_bytes == 0 || total <= max_bytes {
        return Ok((EvictedDiskEntries::default(), total));
    }

    let mut entries: Vec<(u128, String, ChunkHash, u64)> = Vec::new();
    for entry in fs::read_dir(chunks_dir).map_err(io_err)? {
        let path = entry.map_err(io_err)?.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(hash) = ChunkHash::from_hex(stem) else {
            continue;
        };
        let meta = fs::metadata(&path).map_err(io_err)?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        let st_path = chunks_dir.join(format!("{stem}.safetensors"));
        let st_len = fs::metadata(&st_path).map_or(0, |m| m.len());
        entries.push((mtime, stem.to_owned(), hash, meta.len() + st_len));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut evicted_set = HashSet::new();
    let mut evicted_chunks = Vec::new();
    for (_, hex, hash, bytes) in entries {
        if total <= max_bytes {
            break;
        }
        if protected == Some(hash) {
            continue;
        }
        remove_if_exists(&chunks_dir.join(format!("{hex}.safetensors")));
        remove_if_exists(&chunks_dir.join(format!("{hex}.json")));
        total = total.saturating_sub(bytes);
        evicted_set.insert(hash);
        evicted_chunks.push(hash);
    }

    let mut evicted_boundaries = Vec::new();
    if !evicted_set.is_empty() {
        for entry in fs::read_dir(boundaries_dir).map_err(io_err)? {
            let path = entry.map_err(io_err)?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let Ok(raw) = fs::read(&path) else { continue };
            let Ok(m) = serde_json::from_slice::<BoundaryDiskManifest>(&raw) else {
                continue;
            };
            let Some(term) = ChunkHash::from_hex(&m.terminal_chunk_hash_hex) else {
                continue;
            };
            if evicted_set.contains(&term) {
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if let Some(chain) = ChunkHash::from_hex(stem) {
                    evicted_boundaries.push(chain);
                }
                remove_if_exists(&boundaries_dir.join(format!("{stem}.safetensors")));
                remove_if_exists(&path);
            }
        }
        total = dir_bytes(chunks_dir)? + dir_bytes(boundaries_dir)?;
    }

    Ok((
        EvictedDiskEntries {
            chunks: evicted_chunks,
            boundaries: evicted_boundaries,
        },
        total,
    ))
}

fn remove_if_exists(path: &Path) {
    let _ = fs::remove_file(path);
}

pub(crate) fn blake3_file(path: &Path) -> Result<(String, u64), KvError> {
    let mut file = File::open(path).map_err(io_err)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf).map_err(io_err)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += u64::try_from(n).unwrap_or(0);
    }
    Ok((hasher.finalize().to_hex().to_string(), total))
}

pub(crate) fn verify_file_digest(
    path: &Path,
    expected: &str,
    hash: ChunkHash,
) -> Result<(), KvError> {
    let (actual, _) = blake3_file(path)?;
    if actual != expected {
        let mut id_bytes = [0u8; 8];
        id_bytes.copy_from_slice(&hash.as_bytes()[..8]);
        return Err(KvError::CorruptedPage {
            page: PageId(u64::from_le_bytes(id_bytes)),
            reason: format!(
                "blake3 mismatch for {}: expected {expected}, got {actual}",
                path.display()
            ),
        });
    }
    Ok(())
}

#[allow(clippy::needless_pass_by_value)]
pub(crate) fn io_err(err: std::io::Error) -> KvError {
    KvError::Io(err.to_string())
}
