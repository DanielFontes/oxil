//! The one `.safetensors` header parser, shard discovery and multi-shard tensor catalog.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Component, Path, PathBuf};

use oxil_backend::RawDType;
use serde::Deserialize;

use crate::ModelError;
use crate::mmap_file::SafetensorsMmap;

/// Upper bound on `.safetensors` JSON header size (100 MiB, matching the format spec).
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Validated metadata for one tensor entry inside a `.safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    /// Raw dtype string from the safetensors header (e.g. `"U32"`, `"BF16"`, `"F16"`).
    pub dtype_name: String,
    /// Parsed [`RawDType`] when supported for direct GPU byte construction.
    pub dtype: Option<RawDType>,
    /// Logical tensor dimensions.
    pub shape: Vec<usize>,
    /// Absolute starting byte offset in the `.safetensors` file.
    pub file_start: usize,
    /// Absolute exclusive ending byte offset in the `.safetensors` file.
    pub file_end: usize,
}

#[derive(Deserialize)]
struct RawTensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Parses the length-prefixed JSON header of a whole-file byte slice, validating every
/// tensor's byte range against the file length.
pub(crate) fn parse_header(
    bytes: &[u8],
    path: &Path,
) -> Result<HashMap<String, TensorMeta>, ModelError> {
    let Some((prefix, _)) = bytes.split_first_chunk::<8>() else {
        return Err(ModelError::InvalidShape(format!(
            "safetensors file too short (< 8 bytes): {}",
            path.display()
        )));
    };
    let declared = u64::from_le_bytes(*prefix);
    if declared == 0 || declared > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(ModelError::InvalidShape(format!(
            "invalid safetensors header length {declared}: {}",
            path.display()
        )));
    }
    let data_base = usize::try_from(declared)
        .ok()
        .and_then(|len| len.checked_add(8))
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| {
            ModelError::InvalidShape(format!(
                "safetensors header extends past end of file: {}",
                path.display()
            ))
        })?;

    let raw: HashMap<String, serde_json::Value> = serde_json::from_slice(&bytes[8..data_base])?;
    let mut tensors = HashMap::with_capacity(raw.len());
    for (name, value) in raw {
        if name == "__metadata__" {
            continue;
        }
        let entry: RawTensorHeader = serde_json::from_value(value)?;
        let meta = validate_tensor_meta(&name, entry, data_base, bytes.len())?;
        tensors.insert(name, meta);
    }
    Ok(tensors)
}

fn validate_tensor_meta(
    name: &str,
    entry: RawTensorHeader,
    data_base: usize,
    file_len: usize,
) -> Result<TensorMeta, ModelError> {
    let [rel_start, rel_end] = entry.data_offsets;
    if rel_start > rel_end {
        return Err(ModelError::InvalidShape(format!(
            "tensor '{name}' has inverted offsets [{rel_start}, {rel_end}]"
        )));
    }
    let absolute = |rel: usize, which: &str| {
        data_base
            .checked_add(rel)
            .filter(|&off| off <= file_len)
            .ok_or_else(|| {
                ModelError::InvalidShape(format!("tensor '{name}' {which} offset out of bounds"))
            })
    };
    let file_start = absolute(rel_start, "start")?;
    let file_end = absolute(rel_end, "end")?;

    let dtype = RawDType::from_safetensors_name(&entry.dtype);
    if let Some(dt) = dtype {
        let expected = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .and_then(|n| n.checked_mul(dt.byte_size()))
            .ok_or_else(|| {
                ModelError::InvalidShape(format!("tensor '{name}' byte length overflow"))
            })?;
        if file_end - file_start != expected {
            return Err(ModelError::InvalidShape(format!(
                "tensor '{name}' byte size mismatch: header has {} bytes, shape {:?} ({}) requires {expected}",
                file_end - file_start,
                entry.shape,
                entry.dtype
            )));
        }
    }
    Ok(TensorMeta {
        dtype_name: entry.dtype,
        dtype,
        shape: entry.shape,
        file_start,
        file_end,
    })
}

/// Reads the `weight_map` (tensor name -> shard file name) of a `*.safetensors.index.json`.
pub(crate) fn read_weight_map(index_path: &Path) -> Result<HashMap<String, String>, ModelError> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: HashMap<String, String>,
    }
    let raw = fs::read_to_string(index_path).map_err(|source| ModelError::ConfigIo {
        path: index_path.to_path_buf(),
        source,
    })?;
    let map = serde_json::from_str::<Index>(&raw)?.weight_map;
    let plain = |n: &String| {
        let first = Path::new(n).components().next();
        !n.contains(['/', '\\']) && matches!(first, Some(Component::Normal(_)))
    };
    if map.is_empty() || !map.values().all(plain) {
        let msg = format!("empty or unsafe weight_map: {}", index_path.display());
        return Err(ModelError::InvalidShape(msg));
    }
    Ok(map)
}

/// How a checkpoint family lays out its shards on disk.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShardLayout {
    /// Index file names, in priority order.
    pub index_names: &'static [&'static str],
    /// Without an index, open only `model.safetensors` (when present) instead of every shard.
    pub prefer_single: bool,
}

type Discovered = (Vec<PathBuf>, Option<HashMap<String, String>>);

fn discover_shards(dir: &Path, layout: ShardLayout) -> Result<Discovered, ModelError> {
    for name in layout.index_names {
        let index_path = dir.join(name);
        if index_path.is_file() {
            let weight_map = read_weight_map(&index_path)?;
            let names: BTreeSet<&String> = weight_map.values().collect();
            let paths = names.into_iter().map(|n| dir.join(n)).collect();
            return Ok((paths, Some(weight_map)));
        }
    }
    let single = dir.join("model.safetensors");
    if layout.prefer_single && single.is_file() {
        return Ok((vec![single], None));
    }
    let mut found: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|source| ModelError::ConfigIo {
            path: dir.to_path_buf(),
            source,
        })?
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        })
        .collect();
    found.sort();
    if found.is_empty() {
        return Err(ModelError::MissingWeight(format!(
            "no .safetensors files in {}",
            dir.display()
        )));
    }
    Ok((found, None))
}

/// Zero-copy, memory-mapped view over every shard of one checkpoint directory.
pub(crate) struct SafetensorsCatalog {
    /// Shard paths in deterministic sorted order.
    pub shard_paths: Vec<PathBuf>,
    /// Mapped shards, parallel to `shard_paths`.
    pub shards: Vec<SafetensorsMmap>,
    owners: HashMap<String, usize>,
}

impl SafetensorsCatalog {
    /// Discovers, maps and validates all shards. With an index file, a tensor is listed only
    /// for the shard its `weight_map` entry names; without one, later shards win duplicates.
    pub fn open(dir: &Path, layout: ShardLayout) -> Result<Self, ModelError> {
        let (shard_paths, weight_map) = discover_shards(dir, layout)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut owners = HashMap::new();
        for (idx, path) in shard_paths.iter().enumerate() {
            let shard = SafetensorsMmap::open(path)?;
            let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            for name in shard.keys() {
                if weight_map
                    .as_ref()
                    .is_none_or(|map| map.get(name).is_some_and(|f| f == file_name))
                {
                    owners.insert(name.to_owned(), idx);
                }
            }
            shards.push(shard);
        }
        Ok(Self {
            shard_paths,
            shards,
            owners,
        })
    }

    /// Returns `(shard index, metadata)` for `name`.
    pub fn get(&self, name: &str) -> Option<(usize, &TensorMeta)> {
        let &idx = self.owners.get(name)?;
        Some((idx, self.shards[idx].meta(name)?))
    }

    /// Iterates over every listed tensor as `(name, shard index, metadata)`.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, usize, &TensorMeta)> {
        self.owners
            .iter()
            .filter_map(|(name, &idx)| Some((name.as_str(), idx, self.shards[idx].meta(name)?)))
    }
}

/// Drops every shard path for which `keep(old_index)` is false (e.g. vision-only shards) and
/// returns the `old index -> new index` table (dropped shards map to `0`).
pub(crate) fn filter_shards<T>(paths: &mut Vec<T>, keep: impl Fn(usize) -> bool) -> Vec<u32> {
    let mut remap = vec![0u32; paths.len()];
    let mut kept = Vec::with_capacity(paths.len());
    for (old, path) in paths.drain(..).enumerate() {
        if keep(old) {
            remap[old] = u32::try_from(kept.len()).unwrap_or(u32::MAX);
            kept.push(path);
        }
    }
    *paths = kept;
    remap
}

#[cfg(test)]
mod tests;
