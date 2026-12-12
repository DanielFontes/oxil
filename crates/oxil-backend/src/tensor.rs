//! Owned RAII handles for MLX tensors and memory-mapped safetensors shards.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use cxx::UniquePtr;

use crate::error::BackendError;
use crate::ffi::raw;
use crate::ffi_extra::raw_extra;
use crate::types::ByteBudget;

/// Owned GPU tensor handle backed by `mlx::core::array`.
pub struct Tensor {
    pub(crate) inner: UniquePtr<raw::MlxArray>,
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        Self {
            inner: raw::array_clone(&self.inner),
        }
    }
}

impl Tensor {
    pub(crate) fn from_raw(inner: UniquePtr<raw::MlxArray>) -> Self {
        Self { inner }
    }

    /// Returns the logical shape of the tensor.
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        raw::array_shape(&self.inner)
            .into_iter()
            .filter_map(|d| usize::try_from(d).ok())
            .collect()
    }

    /// Returns the size of the tensor payload in bytes.
    #[must_use]
    pub fn nbytes(&self) -> ByteBudget {
        ByteBudget(raw::array_nbytes(&self.inner))
    }

    /// Materializes the tensor to host `f32` values (evaluating lazily if needed).
    pub fn to_vec_f32(&self) -> Result<Vec<f32>, BackendError> {
        Ok(raw::array_to_f32(&self.inner)?)
    }

    /// Materializes the tensor to host `i64` values (evaluating lazily if needed).
    pub fn to_vec_i64(&self) -> Result<Vec<i64>, BackendError> {
        Ok(raw::array_to_i64(&self.inner)?)
    }
}

/// Output of a single `GatedDeltaNet` recurrent update step.
pub struct GdnStepOutput {
    /// Layer attention output `[B, T, Hv, Dv]`.
    pub output: Tensor,
    /// Updated recurrent state `[B, Hv, Dv, Dk]`.
    pub next_state: Tensor,
}

/// Quantization parameters passed to `quantized_matmul`, `gather_qmm`, and quantized embeddings.
#[derive(Debug, Clone, Copy)]
pub struct QuantArgs<'a> {
    /// Quantization group size (e.g., 32 or 64).
    pub group_size: i32,
    /// Bit-width per weight (e.g., 4, 6, or 8).
    pub bits: i32,
    /// Quantization mode (e.g., `"affine"`, `"mxfp4"`, `"mxfp8"`).
    pub mode: &'a str,
}

/// Memory-mapped `.safetensors` shard loaded lazily through `libmlx`.
pub struct SafetensorsShard {
    inner: UniquePtr<raw::SafetensorsMap>,
}

impl SafetensorsShard {
    /// Creates an empty mutable tensor map for zero-copy `.safetensors` serialization.
    #[must_use]
    pub fn new_empty() -> Self {
        Self {
            inner: raw_extra::safetensors_map_new(),
        }
    }

    /// Inserts or replaces a named tensor in this shard before calling [`Self::save`].
    pub fn insert(&mut self, key: &str, tensor: &Tensor) {
        raw_extra::safetensors_map_insert(self.inner.pin_mut(), key, &tensor.inner);
    }

    /// Evaluates and freezes all tensors in this shard into contiguous unified-memory spans
    /// ready for single-pass streaming disk write + hashing on a background I/O thread.
    pub fn prepare_streaming_export(mut self) -> Result<PreparedSafetensorsShard, BackendError> {
        let inner = raw_extra::safetensors_prepare_export(self.inner.pin_mut())?;
        Ok(PreparedSafetensorsShard { inner })
    }

    /// Evaluates pending tensors and writes this shard to `path` via `mlx::core::save_safetensors`.
    pub fn save(&self, path: &Path) -> Result<(), BackendError> {
        let path_str = path
            .to_str()
            .ok_or_else(|| BackendError::InvalidShape("non-UTF-8 safetensors path".into()))?;
        raw_extra::save_safetensors_file(path_str, &self.inner)?;
        Ok(())
    }

    /// Opens a `.safetensors` file lazily using `mlx::core::load_safetensors`.
    pub fn load(path: &Path) -> Result<Self, BackendError> {
        let path_str = path
            .to_str()
            .ok_or_else(|| BackendError::InvalidShape("non-UTF-8 safetensors path".into()))?;
        let inner = raw::load_safetensors_file(path_str)?;
        Ok(Self { inner })
    }

    /// Returns all tensor names currently stored in this shard.
    #[must_use]
    pub fn keys(&self) -> Vec<String> {
        raw::safetensors_keys(&self.inner)
    }

    /// Returns `true` if `key` is still present in this shard.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        raw::safetensors_contains(&self.inner, key)
    }

    /// Moves ownership of `key` out of the shard map (zero copy).
    pub fn take(&mut self, key: &str) -> Result<Tensor, BackendError> {
        let inner = raw::safetensors_take(self.inner.pin_mut(), key)?;
        Ok(Tensor::from_raw(inner))
    }
}

/// Evaluated, contiguous `.safetensors` payload pinned in unified memory for zero-copy
/// single-pass streaming file write + hashing (zero `libmlx` calls during [`Self::write_and_hash`]).
pub struct PreparedSafetensorsShard {
    inner: UniquePtr<raw_extra::SafetensorsExport>,
}

// SAFETY: `PreparedSafetensorsShard` holds already-evaluated, immutable, row-contiguous Apple
// Silicon unified-memory tensor spans. Its `write_and_hash` method only reads raw bytes through
// immutable pointers and invokes zero `libmlx` APIs; callers return the handle to the main thread
// for deterministic `Drop`.
#[allow(unsafe_code)]
unsafe impl Send for PreparedSafetensorsShard {}

impl PreparedSafetensorsShard {
    /// Streams this shard to `path` in standard `.safetensors` format while feeding every written
    /// byte to `on_bytes` (e.g., streaming Blake3) in ONE pass with zero read-back.
    #[allow(unsafe_code)]
    pub fn write_and_hash(
        &self,
        path: &Path,
        mut on_bytes: impl FnMut(&[u8]),
    ) -> Result<u64, BackendError> {
        let header = raw_extra::safetensors_export_header(&self.inner);
        let header_bytes = header.as_bytes();
        let header_len = u64::try_from(header_bytes.len())
            .map_err(|_| BackendError::InvalidShape("safetensors header overflows u64".into()))?;
        let len_prefix = header_len.to_le_bytes();

        let file = File::create(path).map_err(|e| BackendError::MlxFault(e.to_string()))?;
        let mut writer = BufWriter::with_capacity(1024 * 1024, file);
        writer
            .write_all(&len_prefix)
            .map_err(|e| BackendError::MlxFault(e.to_string()))?;
        on_bytes(&len_prefix);
        writer
            .write_all(header_bytes)
            .map_err(|e| BackendError::MlxFault(e.to_string()))?;
        on_bytes(header_bytes);

        let mut total = 8u64 + header_len;
        let count = raw_extra::safetensors_export_count(&self.inner);
        for i in 0..count {
            let nbytes = raw_extra::safetensors_export_nbytes(&self.inner, i);
            if nbytes == 0 {
                continue;
            }
            let ptr = raw_extra::safetensors_export_ptr(&self.inner, i);
            let len = usize::try_from(nbytes)
                .map_err(|_| BackendError::InvalidShape("tensor nbytes overflows usize".into()))?;
            // SAFETY: `safetensors_prepare_export` evaluated and retained ownership of the
            // contiguous backing `mx::array` inside `self.inner` for the lifetime of `&self`.
            let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
            writer
                .write_all(bytes)
                .map_err(|e| BackendError::MlxFault(e.to_string()))?;
            on_bytes(bytes);
            total += nbytes;
        }
        writer
            .flush()
            .map_err(|e| BackendError::MlxFault(e.to_string()))?;
        Ok(total)
    }
}

pub(crate) fn unpack_pair(
    mut pair: UniquePtr<raw::MlxArrayPair>,
) -> Result<(Tensor, Tensor), BackendError> {
    let first = raw::pair_take_first(pair.pin_mut())?;
    let second = raw::pair_take_second(pair.pin_mut())?;
    Ok((Tensor::from_raw(first), Tensor::from_raw(second)))
}
