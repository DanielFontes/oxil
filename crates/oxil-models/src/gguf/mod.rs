//! Shared zero-copy GGUF v2/v3 loader, multi-shard catalog, fast header audit, and
//! bit-exact GGML reference dequantization for OXIL.

pub mod dequant_ref;
pub mod ggml_tables_iq2;
pub mod ggml_tables_iq3_iq1;
pub mod ggml_types;
pub mod reader;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use crate::ModelError;

pub use dequant_ref::{bf16_bits_to_f32, dequantize_row, e8m0_to_f32_half, f16_bits_to_f32};
pub use ggml_types::GgmlType;
pub use reader::{GgufFile, GgufTensorInfo, GgufValue, GgufValueType};

/// Summary of tensor quantization types & memory footprint computed in `< 5 ms` from GGUF headers.
#[derive(Debug, Clone)]
pub struct GgufAuditReport {
    /// Declared `general.architecture` (e.g. `"nemochonk"`, `"llama"`, `"qwen3"`).
    pub architecture: String,
    /// Total tensor count across all shards.
    pub tensor_count: usize,
    /// Total weight bytes on disk across all tensors.
    pub total_weight_bytes: u64,
    /// Bytes held by `token_embd.weight` (kept in CPU mmap, excluded from GPU working set).
    pub token_embd_bytes: u64,
    /// Estimated GPU working set bytes (`total_weight_bytes - token_embd_bytes`).
    pub gpu_weight_bytes: u64,
    /// Counts per GGML type name (`"IQ3_S" -> 67`, ...).
    pub type_counts: BTreeMap<String, usize>,
    /// Unsupported GGML types with sample tensor names (empty when 100% supported).
    pub unsupported: BTreeMap<String, Vec<String>>,
}

impl GgufAuditReport {
    /// Returns `Ok(())` when every tensor type in the checkpoint is natively supported by OXIL.
    pub fn ensure_supported(&self) -> Result<(), ModelError> {
        if self.unsupported.is_empty() {
            return Ok(());
        }
        let details = self
            .unsupported
            .iter()
            .map(|(ty, names)| {
                let sample = names.iter().take(3).cloned().collect::<Vec<_>>().join(", ");
                format!("{ty} ({} tensors, e.g. {sample})", names.len())
            })
            .collect::<Vec<_>>()
            .join("; ");
        Err(ModelError::UnsupportedFormat(format!(
            "GGUF checkpoint ({}) contains unsupported GGML tensor types: {details}. \
             Supported quantized types: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, \
             IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M, MXFP4 (plus F32, F16, BF16).",
            self.architecture
        )))
    }
}

/// Zero-copy location of one tensor across a single-file or multi-shard GGUF checkpoint.
#[derive(Debug, Clone)]
pub struct GgufTensorLoc {
    /// Shard index into [`GgufCatalog::shards`].
    pub shard_idx: usize,
    /// Parsed tensor metadata & absolute byte offset inside `shards[shard_idx]`.
    pub info: GgufTensorInfo,
}

/// Unified single-file or multi-shard GGUF v2/v3 checkpoint catalog.
pub struct GgufCatalog {
    /// Deterministic sorted paths of all `.gguf` shard files.
    pub shard_paths: Vec<PathBuf>,
    /// Mapped GGUF shards (`shards[0]` carries global model/tokenizer metadata).
    pub shards: Vec<GgufFile>,
    /// All tensors across all shards indexed by exact GGUF name.
    pub tensors: HashMap<String, GgufTensorLoc>,
}

impl GgufCatalog {
    /// Opens a single `.gguf` file, a multi-shard `.gguf` set (`-00001-of-0000N.gguf`),
    /// or a directory containing a primary model `.gguf` (skipping `mmproj-*` and `mtp-*`).
    pub fn open(path: &Path) -> Result<Self, ModelError> {
        let shard_paths = resolve_gguf_shards(path)?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensors = HashMap::new();
        for (shard_idx, sp) in shard_paths.iter().enumerate() {
            let gf = GgufFile::open(sp)?;
            for name in &gf.tensor_order {
                if let Some(info) = gf.tensors.get(name) {
                    tensors.insert(
                        name.clone(),
                        GgufTensorLoc {
                            shard_idx,
                            info: info.clone(),
                        },
                    );
                }
            }
            shards.push(gf);
        }
        Ok(Self {
            shard_paths,
            shards,
            tensors,
        })
    }

    /// Primary shard (`shards[0]`) holding model & tokenizer metadata.
    #[must_use]
    pub fn primary(&self) -> &GgufFile {
        &self.shards[0]
    }

    /// Returns `general.architecture` string (e.g. `"nemochonk"`).
    #[must_use]
    pub fn architecture(&self) -> Option<&str> {
        self.primary()
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
    }

    /// Looks up a required tensor across all shards.
    pub fn require(&self, name: &str) -> Result<&GgufTensorLoc, ModelError> {
        self.tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight(name.to_owned()))
    }

    /// Looks up an optional tensor across all shards.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&GgufTensorLoc> {
        self.tensors.get(name)
    }

    /// Returns the zero-copy byte slice backing `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], ModelError> {
        let loc = self.require(name)?;
        self.shards[loc.shard_idx].tensor_bytes(name)
    }

    /// Audits all tensor types and GPU weight residency in `< 5 ms` before GPU allocation.
    #[must_use]
    pub fn audit(&self) -> GgufAuditReport {
        let architecture = self.architecture().unwrap_or("unknown").to_owned();
        let mut total_weight_bytes = 0u64;
        let mut token_embd_bytes = 0u64;
        let mut type_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut unsupported: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for loc in self.tensors.values() {
            let blen = loc.info.byte_len as u64;
            total_weight_bytes = total_weight_bytes.saturating_add(blen);
            if loc.info.name == "token_embd.weight" {
                token_embd_bytes = token_embd_bytes.saturating_add(blen);
            }
            let tname = loc.info.ggml_type.name().to_owned();
            *type_counts.entry(tname.clone()).or_insert(0) += 1;
            if !loc.info.ggml_type.is_oxil_supported() {
                unsupported
                    .entry(tname)
                    .or_default()
                    .push(loc.info.name.clone());
            }
        }
        for v in unsupported.values_mut() {
            v.sort();
        }
        GgufAuditReport {
            architecture,
            tensor_count: self.tensors.len(),
            total_weight_bytes,
            token_embd_bytes,
            gpu_weight_bytes: total_weight_bytes.saturating_sub(token_embd_bytes),
            type_counts,
            unsupported,
        }
    }
}

/// Returns `true` when `path` is a `.gguf` file or a directory containing a primary model `.gguf`.
#[must_use]
pub fn is_gguf_checkpoint(path: &Path) -> bool {
    if path.is_file() {
        return is_gguf_ext(path);
    }
    if path.is_dir() {
        return resolve_gguf_shards(path).is_ok();
    }
    false
}

/// Resolves a `.gguf` file (including multi-shard `-00001-of-0000N.gguf` siblings) or directory.
pub fn resolve_gguf_shards(path: &Path) -> Result<Vec<PathBuf>, ModelError> {
    if path.is_file() {
        if !is_gguf_ext(path) {
            return Err(ModelError::UnsupportedFormat(format!(
                "not a .gguf file: {}",
                path.display()
            )));
        }
        if let Some(siblings) = collect_split_gguf_siblings(path) {
            return Ok(siblings);
        }
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(ModelError::InvalidShape(format!(
            "GGUF path does not exist: {}",
            path.display()
        )));
    }
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(path)
        .map_err(|source| ModelError::ConfigIo {
            path: path.to_path_buf(),
            source,
        })?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_gguf_ext(p) && !is_companion_gguf(p))
        .collect();
    candidates.sort();
    if candidates.is_empty() {
        return Err(ModelError::InvalidShape(format!(
            "no primary model .gguf found in {}",
            path.display()
        )));
    }
    if let Some(siblings) = collect_split_gguf_siblings(&candidates[0]) {
        return Ok(siblings);
    }
    Ok(vec![candidates.remove(0)])
}

/// Discovers an optional sibling `mmproj-*.gguf` vision projector in the same directory.
#[must_use]
pub fn discover_companion_mmproj(model_path: &Path) -> Option<PathBuf> {
    discover_companion_prefix(model_path, "mmproj")
}

/// Discovers an optional sibling `mtp-*.gguf` draft model in the same directory.
#[must_use]
pub fn discover_companion_mtp(model_path: &Path) -> Option<PathBuf> {
    discover_companion_prefix(model_path, "mtp")
}

fn discover_companion_prefix(model_path: &Path, prefix: &str) -> Option<PathBuf> {
    let dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent()?
    };
    let mut matches: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && is_gguf_ext(p)
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().starts_with(prefix))
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

fn is_gguf_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

fn is_companion_gguf(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
        let lower = n.to_ascii_lowercase();
        lower.starts_with("mmproj") || lower.starts_with("mtp-") || lower.starts_with("mtp_")
    })
}

fn collect_split_gguf_siblings(path: &Path) -> Option<Vec<PathBuf>> {
    let fname = path.file_name()?.to_str()?;
    let stem = fname.strip_suffix(".gguf")?;
    let (prefix_with_idx, total_str) = stem.rsplit_once("-of-")?;
    let total: usize = total_str.parse().ok()?;
    if total <= 1 || total_str.len() != 5 {
        return None;
    }
    let (base, idx_str) = prefix_with_idx.rsplit_once('-')?;
    if idx_str.len() != 5 || idx_str.parse::<usize>().is_err() {
        return None;
    }
    let dir = path.parent()?;
    let mut out = Vec::with_capacity(total);
    for i in 1..=total {
        let p = dir.join(format!("{base}-{i:05}-of-{total:05}.gguf"));
        if !p.is_file() {
            return None;
        }
        out.push(p);
    }
    Some(out)
}
