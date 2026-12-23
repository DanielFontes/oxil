//! Read-only POSIX `mmap` handle and zero-copy `.safetensors` header/slice reader.

use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;

use oxil_backend::RawDType;

use crate::ModelError;
pub use crate::safetensors_catalog::TensorMeta;
use crate::safetensors_catalog::parse_header;

/// Read-only POSIX `mmap` handle (with retained `File` fd for lock-free concurrent `pread`).
pub struct MmapFile {
    path: PathBuf,
    file: File,
    ptr: *const u8,
    len: usize,
}

// SAFETY: `MmapFile` holds an immutable `PROT_READ | MAP_SHARED` virtual memory mapping.
// Bytes behind `ptr` are never mutated by this process, and `munmap` only runs once when
// the owning `MmapFile` (or last `Arc<MmapFile>`) is dropped.
#[allow(unsafe_code)]
unsafe impl Send for MmapFile {}
#[allow(unsafe_code)]
unsafe impl Sync for MmapFile {}

impl MmapFile {
    /// Maps `path` read-only into virtual memory and hints random access (`MADV_RANDOM`).
    #[allow(unsafe_code)]
    pub fn open_random_access(path: &Path) -> Result<Self, ModelError> {
        let file = File::open(path).map_err(|source| ModelError::ConfigIo {
            path: path.to_path_buf(),
            source,
        })?;
        let len_u64 = file
            .metadata()
            .map_err(|source| ModelError::ConfigIo {
                path: path.to_path_buf(),
                source,
            })?
            .len();
        let len = usize::try_from(len_u64).map_err(|_| {
            ModelError::InvalidShape(format!("mmap file size {len_u64} overflows usize"))
        })?;
        if len == 0 {
            return Err(ModelError::InvalidShape(format!(
                "cannot mmap empty safetensors file: {}",
                path.display()
            )));
        }

        // SAFETY: `file` is an open, readable file descriptor with positive length `len`.
        let mapped = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            return Err(ModelError::ConfigIo {
                path: path.to_path_buf(),
                source: io::Error::last_os_error(),
            });
        }

        // Best-effort hint: disable sequential page readahead for sparse hash lookups.
        // SAFETY: `[mapped, mapped + len)` is a valid mapping just created by `mmap`.
        let _ = unsafe { libc::madvise(mapped, len, libc::MADV_RANDOM) };
        #[cfg(target_os = "macos")]
        {
            // SAFETY: `file.as_raw_fd()` is a valid open descriptor; `F_RDAHEAD = 0` disables
            // XNU VFS sequential readahead on the `pread` fast path.
            let _ = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0) };
        }

        Ok(Self {
            path: path.to_path_buf(),
            file,
            ptr: mapped.cast::<u8>().cast_const(),
            len,
        })
    }

    /// Returns the total length in bytes of the memory-mapped file.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the mapping is empty (always `false` for valid mappings).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Exposes the entire read-only mapping as a byte slice.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `[self.ptr, self.ptr + self.len)` remains valid until `Drop::drop`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Reads `dst.len()` bytes at `offset` via lock-free POSIX `pread` (`FileExt::read_exact_at`),
    /// avoiding macOS `vm_map` page-fault lock serialization under concurrent random reads.
    pub fn read_exact_at(&self, offset: usize, dst: &mut [u8]) -> Result<(), ModelError> {
        pread_checked(&self.file, &self.path, self.len, offset, dst)
    }

    /// Clones a `pread`-only file descriptor handle with zero virtual memory mapping so long-lived
    /// streaming tables (e.g., 20 GB FITQ PLE shards) do not pin the load-time `mmap` in `vm_map`.
    pub fn clone_pread_handle(&self) -> Result<PreadFile, ModelError> {
        let file = self
            .file
            .try_clone()
            .map_err(|source| ModelError::ConfigIo {
                path: self.path.clone(),
                source,
            })?;
        Ok(PreadFile {
            path: self.path.clone(),
            file,
            len: self.len,
        })
    }
}

/// Read-only POSIX `pread` file handle with zero `mmap` virtual memory footprint (`Send + Sync`).
pub struct PreadFile {
    path: PathBuf,
    file: File,
    len: usize,
}

impl PreadFile {
    /// Returns the total length in bytes of the backing file.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the backing file is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reads `dst.len()` bytes at `offset` via lock-free POSIX `pread` (`FileExt::read_exact_at`).
    pub fn read_exact_at(&self, offset: usize, dst: &mut [u8]) -> Result<(), ModelError> {
        pread_checked(&self.file, &self.path, self.len, offset, dst)
    }
}

fn pread_checked(
    file: &File,
    path: &Path,
    file_len: usize,
    offset: usize,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    if offset.checked_add(dst.len()).is_none_or(|e| e > file_len) {
        return Err(ModelError::InvalidShape(format!(
            "pread range [{offset}..+{len}] out of bounds for {file_len}-byte file",
            len = dst.len()
        )));
    }
    let off_u64 = u64::try_from(offset)
        .map_err(|_| ModelError::InvalidShape("pread offset overflows u64".into()))?;
    file.read_exact_at(dst, off_u64)
        .map_err(|source| ModelError::ConfigIo {
            path: path.to_path_buf(),
            source,
        })
}

impl Drop for MmapFile {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` came directly from a successful `libc::mmap`.
        let _ = unsafe { libc::munmap(self.ptr.cast_mut().cast(), self.len) };
    }
}

/// Parsed, memory-mapped `.safetensors` shard offering zero-copy byte and 2D row slices.
pub struct SafetensorsMmap {
    file: Arc<MmapFile>,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsMmap {
    /// Maps a `.safetensors` file and validates its header and byte bounds.
    pub fn open(path: &Path) -> Result<Self, ModelError> {
        let file = Arc::new(MmapFile::open_random_access(path)?);
        let tensors = parse_header(file.as_bytes(), path)?;
        Ok(Self { file, tensors })
    }

    /// Returns `true` if `key` exists in this shard.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    /// Returns parsed metadata for `key`, if present.
    #[must_use]
    pub fn meta(&self, key: &str) -> Option<&TensorMeta> {
        self.tensors.get(key)
    }

    /// Iterates over all tensor keys in this shard.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Returns the raw zero-copy byte slice backing `key`.
    pub fn tensor_bytes(&self, key: &str) -> Result<&[u8], ModelError> {
        let meta = self.require(key)?;
        Ok(&self.file.as_bytes()[meta.file_start..meta.file_end])
    }

    fn require(&self, key: &str) -> Result<&TensorMeta, ModelError> {
        self.meta(key)
            .ok_or_else(|| ModelError::MissingWeight(key.to_owned()))
    }

    /// Builds a direct O(1) 2D row view for `key`.
    pub fn view_2d(&self, key: &str) -> Result<MmapTensor2D, ModelError> {
        let meta = self.require(key)?;
        let [num_rows, cols] = meta.shape.as_slice() else {
            return Err(ModelError::InvalidShape(format!(
                "expected 2D tensor for '{key}', got shape {:?}",
                meta.shape
            )));
        };
        let dtype = meta.dtype.ok_or_else(|| {
            ModelError::InvalidShape(format!(
                "unsupported safetensors dtype '{}' for '{key}'",
                meta.dtype_name
            ))
        })?;
        let row_bytes = cols.checked_mul(dtype.byte_size()).ok_or_else(|| {
            ModelError::InvalidShape(format!("row byte size overflow for '{key}'"))
        })?;
        Ok(MmapTensor2D {
            file: Arc::clone(&self.file),
            file_start: meta.file_start,
            num_rows: *num_rows,
            cols: *cols,
            row_bytes,
            dtype,
        })
    }
}

/// Zero-copy 2D row-major tensor view over an [`MmapFile`].
#[derive(Clone)]
pub struct MmapTensor2D {
    file: Arc<MmapFile>,
    file_start: usize,
    num_rows: usize,
    cols: usize,
    row_bytes: usize,
    dtype: RawDType,
}

impl MmapTensor2D {
    /// Number of rows (`shape[0]`).
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Number of scalar columns (`shape[1]`).
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Number of bytes per row (`cols * dtype.byte_size()`).
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Element dtype on disk.
    #[must_use]
    pub const fn dtype(&self) -> RawDType {
        self.dtype
    }

    /// Returns the raw zero-copy bytes of `row`.
    pub fn row_slice(&self, row: usize) -> Result<&[u8], ModelError> {
        if row >= self.num_rows {
            return Err(ModelError::InvalidShape(format!(
                "row index {row} out of bounds for table with {} rows",
                self.num_rows
            )));
        }
        let start = self.file_start + row * self.row_bytes;
        let end = start + self.row_bytes;
        Ok(&self.file.as_bytes()[start..end])
    }

    /// Reads `row` into `dst` (`dst.len() == self.row_bytes()`) via concurrent-friendly `pread`.
    pub fn read_row_into(&self, row: usize, dst: &mut [u8]) -> Result<(), ModelError> {
        if row >= self.num_rows {
            return Err(ModelError::InvalidShape(format!(
                "row index {row} out of bounds for table with {} rows",
                self.num_rows
            )));
        }
        if dst.len() != self.row_bytes {
            return Err(ModelError::InvalidShape(format!(
                "row destination length {} does not match row_bytes {}",
                dst.len(),
                self.row_bytes
            )));
        }
        self.file
            .read_exact_at(self.file_start + row * self.row_bytes, dst)
    }
}
