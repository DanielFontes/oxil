//! Zero-copy safetensors shard indexer for Mistral 5 (`NemoChonk`) checkpoints.
//!
//! Opens all `.safetensors` shards once (`mmap` + header parse in `< 0.2 s`), mapping every
//! weight tensor to `(shard_idx, byte_offset, byte_len, dtype, shape)` without copying any
//! weights on CPU.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::ModelError;
use crate::mmap_file::SafetensorsMmap;
use crate::safetensors_catalog::{SafetensorsCatalog, ShardLayout};

const LAYOUT: ShardLayout = ShardLayout {
    index_names: &[
        "consolidated.safetensors.index.json",
        "model.safetensors.index.json",
    ],
    prefer_single: false,
};

/// Tensor storage dtype inside a Mistral 5 safetensors shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum M5DType {
    /// IEEE bfloat16 (`BF16`).
    Bf16,
    /// IEEE float16 (`F16`).
    F16,
    /// IEEE float32 (`F32`).
    F32,
    /// Unsigned 8-bit (`U8`: packed MXFP4 nibbles, UE8M0 scales, or FP8 E4M3 bytes).
    U8,
    /// Unsigned 32-bit (`U32`: packed 3-bit affine words in `Q3-Mixed`).
    U32,
    /// Explicit FP8 E4M3 (`F8_E4M3`).
    F8E4M3,
}

/// Zero-copy location of one tensor inside a mapped safetensors shard.
#[derive(Debug, Clone)]
pub struct M5TensorLoc {
    /// Shard index into [`Mistral5ShardSet::shards`].
    pub shard_idx: usize,
    /// Byte offset from the start of the shard file (includes header + 8-byte length prefix).
    pub file_offset: usize,
    /// Byte length of the tensor payload.
    pub byte_len: usize,
    /// Raw storage dtype.
    pub dtype: M5DType,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
}

/// Memory-mapped collection of all safetensors shards for a Mistral 5 checkpoint.
pub struct Mistral5ShardSet {
    /// Paths to each shard in deterministic sorted order.
    pub shard_paths: Vec<PathBuf>,
    /// Memory-mapped shard files (zero-copy `MAP_PRIVATE`).
    pub shards: Vec<SafetensorsMmap>,
    /// Full map of tensor name -> exact location inside [`Self::shards`].
    pub tensors: HashMap<String, M5TensorLoc>,
}

impl Mistral5ShardSet {
    /// Opens all safetensors shards in `model_dir` and indexes all tensor offsets.
    pub fn open(model_dir: &Path) -> Result<Self, ModelError> {
        let catalog = SafetensorsCatalog::open(model_dir, LAYOUT)?;
        let mut tensors = HashMap::with_capacity(64_000);
        for (name, shard_idx, meta) in catalog.tensors() {
            tensors.insert(
                name.to_owned(),
                M5TensorLoc {
                    shard_idx,
                    file_offset: meta.file_start,
                    byte_len: meta.file_end - meta.file_start,
                    dtype: parse_m5_dtype(&meta.dtype_name)?,
                    shape: meta.shape.clone(),
                },
            );
        }
        Ok(Self {
            shard_paths: catalog.shard_paths,
            shards: catalog.shards,
            tensors,
        })
    }

    /// Looks up a required tensor by exact safetensors key.
    pub fn require(&self, name: &str) -> Result<&M5TensorLoc, ModelError> {
        self.tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight(name.to_owned()))
    }

    /// Looks up an optional tensor by exact safetensors key.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&M5TensorLoc> {
        self.tensors.get(name)
    }

    /// Returns the zero-copy byte slice of `name` from its memory-mapped shard.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], ModelError> {
        let loc = self.require(name)?;
        self.shards[loc.shard_idx].tensor_bytes(name)
    }
}

fn parse_m5_dtype(dt: &str) -> Result<M5DType, ModelError> {
    match dt {
        "BF16" => Ok(M5DType::Bf16),
        "F16" => Ok(M5DType::F16),
        "F32" => Ok(M5DType::F32),
        "U8" => Ok(M5DType::U8),
        "U32" => Ok(M5DType::U32),
        "F8_E4M3" => Ok(M5DType::F8E4M3),
        other => Err(ModelError::UnsupportedFormat(format!(
            "unsupported Mistral 5 tensor dtype {other}"
        ))),
    }
}
