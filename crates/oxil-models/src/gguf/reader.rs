//! Zero-copy GGUF v2/v3 binary header, KV metadata, and tensor directory parser.
//!
//! Designed for sub-5ms header auditing on 35+ GB checkpoints: scalar metadata and small arrays
//! are parsed eagerly while multi-megabyte string arrays (e.g. `tokenizer.ggml.tokens` and
//! `tokenizer.ggml.merges` with 500k+ entries) are recorded as lazy byte ranges inside the `mmap`
//! and decoded only when requested by the tokenizer builder.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::ModelError;
use crate::mmap_file::MmapFile;

use super::ggml_types::GgmlType;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: usize = 32;
/// Arrays larger than this element count are stored lazily as raw byte slices in the mmap.
const LAZY_ARRAY_THRESHOLD: usize = 512;

/// GGUF metadata value type tags (upstream `enum gguf_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufValueType {
    /// Unsigned 8-bit integer.
    U8 = 0,
    /// Signed 8-bit integer.
    I8 = 1,
    /// Unsigned 16-bit integer.
    U16 = 2,
    /// Signed 16-bit integer.
    I16 = 3,
    /// Unsigned 32-bit integer.
    U32 = 4,
    /// Signed 32-bit integer.
    I32 = 5,
    /// 32-bit IEEE float.
    F32 = 6,
    /// Boolean flag.
    Bool = 7,
    /// UTF-8 string.
    String = 8,
    /// Homogeneous array.
    Array = 9,
    /// Unsigned 64-bit integer.
    U64 = 10,
    /// Signed 64-bit integer.
    I64 = 11,
    /// 64-bit IEEE float.
    F64 = 12,
}

impl GgufValueType {
    fn from_u32(raw: u32) -> Result<Self, ModelError> {
        match raw {
            0 => Ok(Self::U8),
            1 => Ok(Self::I8),
            2 => Ok(Self::U16),
            3 => Ok(Self::I16),
            4 => Ok(Self::U32),
            5 => Ok(Self::I32),
            6 => Ok(Self::F32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::U64),
            11 => Ok(Self::I64),
            12 => Ok(Self::F64),
            other => Err(ModelError::UnsupportedFormat(format!(
                "unsupported GGUF metadata value type {other}"
            ))),
        }
    }

    const fn fixed_scalar_bytes(self) -> Option<usize> {
        match self {
            Self::U8 | Self::I8 | Self::Bool => Some(1),
            Self::U16 | Self::I16 => Some(2),
            Self::U32 | Self::I32 | Self::F32 => Some(4),
            Self::U64 | Self::I64 | Self::F64 => Some(8),
            Self::String | Self::Array => None,
        }
    }
}

/// Parsed GGUF metadata entry (eager for scalars/small arrays, lazy byte span for huge arrays).
#[derive(Debug, Clone)]
pub enum GgufValue {
    /// Unsigned 8-bit integer value.
    U8(u8),
    /// Signed 8-bit integer value.
    I8(i8),
    /// Unsigned 16-bit integer value.
    U16(u16),
    /// Signed 16-bit integer value.
    I16(i16),
    /// Unsigned 32-bit integer value.
    U32(u32),
    /// Signed 32-bit integer value.
    I32(i32),
    /// 32-bit IEEE float value.
    F32(f32),
    /// Boolean value.
    Bool(bool),
    /// UTF-8 string value.
    String(String),
    /// Unsigned 64-bit integer value.
    U64(u64),
    /// Signed 64-bit integer value.
    I64(i64),
    /// 64-bit IEEE float value.
    F64(f64),
    /// Eagerly parsed small array.
    Array(Vec<Self>),
    /// Large array kept as an unparsed byte range `[byte_start..byte_end)` inside the mmap.
    LazyArray {
        /// Element tag of the homogeneous array.
        elem_type: GgufValueType,
        /// Number of elements in the array.
        count: usize,
        /// Inclusive start byte offset in the `.gguf` mmap.
        byte_start: usize,
        /// Exclusive end byte offset in the `.gguf` mmap.
        byte_end: usize,
    },
}

impl GgufValue {
    /// Extracts an unsigned integer (`u8`/`u16`/`u32`/`u64` or non-negative signed int).
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Extracts an `f32` (`f32`/`f64` or exact small integer).
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    /// Extracts a `bool` (`bool` or `0`/`1` integer).
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => self.as_u64().map(|v| v != 0),
        }
    }

    /// Extracts a string slice.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extracts an integer array (either eager `Array` or scalar broadcast if `broadcast_len` given).
    #[must_use]
    pub fn as_u32_vec(&self) -> Option<Vec<u32>> {
        match self {
            Self::Array(items) => items
                .iter()
                .map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
                .collect(),
            _ => None,
        }
    }
}

/// Zero-copy tensor descriptor located inside one mapped `.gguf` file.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    /// Tensor name (e.g. `blk.3.ffn_down_exps.weight`).
    pub name: String,
    /// GGML dimensions in GGML order (`ne[0]` = inner `K`, `ne[1]` = outer `N`, ...).
    pub ggml_dims: Vec<u64>,
    /// GGML storage/quantization type.
    pub ggml_type: GgmlType,
    /// Absolute byte offset from the start of the `.gguf` file (`data_offset + rel_offset`).
    pub file_offset: usize,
    /// Exact payload length in bytes.
    pub byte_len: usize,
}

impl GgufTensorInfo {
    /// Returns PyTorch/safetensors row-major shape (reversed GGML dimensions `[N, K]` or
    /// `[E, N, K]`), trimming GGML's trailing singleton padding (`[K, N, 1, 1]` -> `[N, K]`)
    /// to match `llama.cpp`'s `ggml_n_dims()` semantics.
    #[must_use]
    pub fn row_major_shape(&self) -> Vec<usize> {
        let mut dims: Vec<usize> = self
            .ggml_dims
            .iter()
            .filter_map(|&d| usize::try_from(d).ok())
            .collect();
        while dims.len() > 1 && dims.last() == Some(&1) {
            dims.pop();
        }
        dims.reverse();
        dims
    }
}

/// Memory-mapped single `.gguf` shard with parsed KV metadata and tensor directory.
pub struct GgufFile {
    /// Path on disk.
    pub path: PathBuf,
    /// Underlying read-only POSIX `mmap`.
    pub mmap: Arc<MmapFile>,
    /// GGUF format version (`2` or `3`).
    pub version: u32,
    /// Tensor payload alignment in bytes (default `32`).
    pub alignment: usize,
    /// Byte offset where tensor payloads begin.
    pub data_offset: usize,
    /// Key-value metadata table.
    pub metadata: HashMap<String, GgufValue>,
    /// Tensor descriptors indexed by exact GGUF name.
    pub tensors: HashMap<String, GgufTensorInfo>,
    /// Deterministic insertion-order list of tensor names.
    pub tensor_order: Vec<String>,
}

impl GgufFile {
    /// Maps `path` read-only and parses its GGUF v2/v3 header in `< 5 ms`.
    pub fn open(path: &Path) -> Result<Self, ModelError> {
        let mmap = Arc::new(MmapFile::open_random_access(path)?);
        let bytes = mmap.as_bytes();
        let mut cur = Cursor::new(bytes, path);

        let magic = cur.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(ModelError::UnsupportedFormat(format!(
                "invalid GGUF magic at {}",
                path.display()
            )));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(ModelError::UnsupportedFormat(format!(
                "unsupported GGUF version {version} at {} (expected v2 or v3)",
                path.display()
            )));
        }
        let n_tensors = usize::try_from(cur.read_u64()?)
            .map_err(|_| ModelError::InvalidShape("GGUF tensor count overflows usize".into()))?;
        let n_kv = usize::try_from(cur.read_u64()?)
            .map_err(|_| ModelError::InvalidShape("GGUF metadata count overflows usize".into()))?;

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.read_string()?;
            let vtype = GgufValueType::from_u32(cur.read_u32()?)?;
            let val = read_value(&mut cur, vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&v| v > 0 && v.is_power_of_two())
            .unwrap_or(DEFAULT_ALIGNMENT);

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_string()?;
            let n_dims = usize::try_from(cur.read_u32()?)
                .map_err(|_| ModelError::InvalidShape("GGUF n_dims overflows usize".into()))?;
            if n_dims > 8 {
                return Err(ModelError::InvalidShape(format!(
                    "GGUF tensor '{name}' has invalid n_dims={n_dims}"
                )));
            }
            let mut ggml_dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                ggml_dims.push(cur.read_u64()?);
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?)?;
            let rel_offset = cur.read_u64()?;
            raw_tensors.push((name, ggml_dims, ggml_type, rel_offset));
        }

        let data_offset = align_up(cur.pos, alignment)?;
        let file_len = bytes.len();
        let mut tensors = HashMap::with_capacity(n_tensors);
        let mut tensor_order = Vec::with_capacity(n_tensors);

        for (name, ggml_dims, ggml_type, rel_offset) in raw_tensors {
            let rel = usize::try_from(rel_offset).map_err(|_| {
                ModelError::InvalidShape(format!("GGUF tensor '{name}' offset overflows usize"))
            })?;
            let file_offset = data_offset.checked_add(rel).ok_or_else(|| {
                ModelError::InvalidShape(format!("GGUF tensor '{name}' file_offset overflow"))
            })?;
            let byte_len_u64 = ggml_type.tensor_bytes(&ggml_dims)?;
            let byte_len = usize::try_from(byte_len_u64).map_err(|_| {
                ModelError::InvalidShape(format!(
                    "GGUF tensor '{name}' byte length {byte_len_u64} overflows usize"
                ))
            })?;
            let end = file_offset.checked_add(byte_len).ok_or_else(|| {
                ModelError::InvalidShape(format!("GGUF tensor '{name}' end offset overflow"))
            })?;
            if end > file_len {
                return Err(ModelError::InvalidShape(format!(
                    "GGUF tensor '{name}' [{file_offset}..{end}) exceeds file length {file_len}"
                )));
            }
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    ggml_dims,
                    ggml_type,
                    file_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_order,
        })
    }

    /// Returns the GGUF `general.architecture` string if present.
    #[must_use]
    pub fn architecture(&self) -> Option<&str> {
        self.metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
    }

    /// Returns the zero-copy byte slice backing `name`.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], ModelError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight(name.to_owned()))?;
        Ok(&self.mmap.as_bytes()[info.file_offset..info.file_offset + info.byte_len])
    }

    /// Decodes an `i32`/`u32` array metadata entry (handling both eager `Array` and `LazyArray`).
    pub fn get_i32_array(&self, key: &str) -> Result<Option<Vec<i32>>, ModelError> {
        let Some(val) = self.metadata.get(key) else {
            return Ok(None);
        };
        match val {
            GgufValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let v = match item {
                        GgufValue::I32(x) => *x,
                        GgufValue::U32(x) => i32::try_from(*x).map_err(|_| {
                            ModelError::InvalidShape(format!("GGUF i32 array '{key}' overflow"))
                        })?,
                        _ => {
                            return Err(ModelError::InvalidShape(format!(
                                "GGUF key '{key}' is not an i32 array"
                            )));
                        }
                    };
                    out.push(v);
                }
                Ok(Some(out))
            }
            GgufValue::LazyArray {
                elem_type,
                count,
                byte_start,
                byte_end,
            } => {
                let slice = &self.mmap.as_bytes()[*byte_start..*byte_end];
                let mut cur = Cursor::new(slice, &self.path);
                let mut out = Vec::with_capacity(*count);
                for _ in 0..*count {
                    let v = match elem_type {
                        GgufValueType::I32 => cur.read_i32()?,
                        GgufValueType::U32 => i32::try_from(cur.read_u32()?).map_err(|_| {
                            ModelError::InvalidShape(format!("GGUF i32 array '{key}' overflow"))
                        })?,
                        other => {
                            return Err(ModelError::InvalidShape(format!(
                                "GGUF key '{key}' has element type {other:?}, expected i32/u32"
                            )));
                        }
                    };
                    out.push(v);
                }
                Ok(Some(out))
            }
            _ => Err(ModelError::InvalidShape(format!(
                "GGUF key '{key}' is not an i32 array"
            ))),
        }
    }

    /// Decodes a string array metadata entry (handling both eager `Array` and `LazyArray`).
    pub fn get_string_array(&self, key: &str) -> Result<Option<Vec<String>>, ModelError> {
        let Some(val) = self.metadata.get(key) else {
            return Ok(None);
        };
        match val {
            GgufValue::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let s = item.as_str().ok_or_else(|| {
                        ModelError::InvalidShape(format!("GGUF key '{key}' is not a string array"))
                    })?;
                    out.push(s.to_owned());
                }
                Ok(Some(out))
            }
            GgufValue::LazyArray {
                elem_type: GgufValueType::String,
                count,
                byte_start,
                byte_end,
            } => {
                let slice = &self.mmap.as_bytes()[*byte_start..*byte_end];
                let mut cur = Cursor::new(slice, &self.path);
                let mut out = Vec::with_capacity(*count);
                for _ in 0..*count {
                    out.push(cur.read_string()?);
                }
                Ok(Some(out))
            }
            _ => Err(ModelError::InvalidShape(format!(
                "GGUF key '{key}' is not a string array"
            ))),
        }
    }

    /// Decodes a `u32`/`i32` array metadata entry (handling both eager `Array` and `LazyArray`).
    pub fn get_u32_array(&self, key: &str) -> Result<Option<Vec<u32>>, ModelError> {
        let Some(val) = self.metadata.get(key) else {
            return Ok(None);
        };
        match val {
            GgufValue::Array(_) => val.as_u32_vec().map(Some).ok_or_else(|| {
                ModelError::InvalidShape(format!("GGUF key '{key}' is not a u32 array"))
            }),
            GgufValue::LazyArray {
                elem_type,
                count,
                byte_start,
                byte_end,
            } => {
                let slice = &self.mmap.as_bytes()[*byte_start..*byte_end];
                let mut cur = Cursor::new(slice, &self.path);
                let mut out = Vec::with_capacity(*count);
                for _ in 0..*count {
                    let v = match elem_type {
                        GgufValueType::U32 => cur.read_u32()?,
                        GgufValueType::I32 => u32::try_from(cur.read_i32()?).map_err(|_| {
                            ModelError::InvalidShape(format!(
                                "negative value in GGUF u32 array '{key}'"
                            ))
                        })?,
                        other => {
                            return Err(ModelError::InvalidShape(format!(
                                "GGUF key '{key}' has element type {other:?}, expected u32/i32"
                            )));
                        }
                    };
                    out.push(v);
                }
                Ok(Some(out))
            }
            _ => Err(ModelError::InvalidShape(format!(
                "GGUF key '{key}' is not an integer array"
            ))),
        }
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    path: &'a Path,
}

impl<'a> Cursor<'a> {
    const fn new(data: &'a [u8], path: &'a Path) -> Self {
        Self { data, pos: 0, path }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], ModelError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            ModelError::InvalidShape(format!("GGUF offset overflow in {}", self.path.display()))
        })?;
        if end > self.data.len() {
            return Err(ModelError::InvalidShape(format!(
                "truncated GGUF file {} at offset {} (needed {n} bytes, len {})",
                self.path.display(),
                self.pos,
                self.data.len()
            )));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, ModelError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, ModelError> {
        Ok(i8::from_le_bytes([self.read_u8()?]))
    }

    fn read_u16(&mut self) -> Result<u16, ModelError> {
        let b: [u8; 2] = self.read_bytes(2)?.try_into().unwrap_or([0; 2]);
        Ok(u16::from_le_bytes(b))
    }

    fn read_i16(&mut self) -> Result<i16, ModelError> {
        let b: [u8; 2] = self.read_bytes(2)?.try_into().unwrap_or([0; 2]);
        Ok(i16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, ModelError> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().unwrap_or([0; 4]);
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Result<i32, ModelError> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().unwrap_or([0; 4]);
        Ok(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, ModelError> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().unwrap_or([0; 8]);
        Ok(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Result<i64, ModelError> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().unwrap_or([0; 8]);
        Ok(i64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32, ModelError> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().unwrap_or([0; 4]);
        Ok(f32::from_le_bytes(b))
    }

    fn read_f64(&mut self) -> Result<f64, ModelError> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().unwrap_or([0; 8]);
        Ok(f64::from_le_bytes(b))
    }

    fn read_string(&mut self) -> Result<String, ModelError> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| ModelError::InvalidShape("GGUF string length overflows usize".into()))?;
        let raw = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }

    fn skip_string(&mut self) -> Result<(), ModelError> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| ModelError::InvalidShape("GGUF string length overflows usize".into()))?;
        let _ = self.read_bytes(len)?;
        Ok(())
    }
}

fn read_value(cur: &mut Cursor<'_>, vtype: GgufValueType) -> Result<GgufValue, ModelError> {
    match vtype {
        GgufValueType::U8 => Ok(GgufValue::U8(cur.read_u8()?)),
        GgufValueType::I8 => Ok(GgufValue::I8(cur.read_i8()?)),
        GgufValueType::U16 => Ok(GgufValue::U16(cur.read_u16()?)),
        GgufValueType::I16 => Ok(GgufValue::I16(cur.read_i16()?)),
        GgufValueType::U32 => Ok(GgufValue::U32(cur.read_u32()?)),
        GgufValueType::I32 => Ok(GgufValue::I32(cur.read_i32()?)),
        GgufValueType::F32 => Ok(GgufValue::F32(cur.read_f32()?)),
        GgufValueType::Bool => Ok(GgufValue::Bool(cur.read_u8()? != 0)),
        GgufValueType::String => Ok(GgufValue::String(cur.read_string()?)),
        GgufValueType::U64 => Ok(GgufValue::U64(cur.read_u64()?)),
        GgufValueType::I64 => Ok(GgufValue::I64(cur.read_i64()?)),
        GgufValueType::F64 => Ok(GgufValue::F64(cur.read_f64()?)),
        GgufValueType::Array => {
            let elem_type = GgufValueType::from_u32(cur.read_u32()?)?;
            let count = usize::try_from(cur.read_u64()?)
                .map_err(|_| ModelError::InvalidShape("GGUF array count overflows usize".into()))?;
            if count > LAZY_ARRAY_THRESHOLD {
                let byte_start = cur.pos;
                if let Some(sz) = elem_type.fixed_scalar_bytes() {
                    let skip = count.checked_mul(sz).ok_or_else(|| {
                        ModelError::InvalidShape("GGUF lazy array byte length overflow".into())
                    })?;
                    let _ = cur.read_bytes(skip)?;
                } else if elem_type == GgufValueType::String {
                    for _ in 0..count {
                        cur.skip_string()?;
                    }
                } else {
                    for _ in 0..count {
                        let _ = read_value(cur, elem_type)?;
                    }
                }
                let byte_end = cur.pos;
                return Ok(GgufValue::LazyArray {
                    elem_type,
                    count,
                    byte_start,
                    byte_end,
                });
            }
            let mut items = Vec::with_capacity(count);
            for _ in 0..count {
                items.push(read_value(cur, elem_type)?);
            }
            Ok(GgufValue::Array(items))
        }
    }
}

fn align_up(pos: usize, align: usize) -> Result<usize, ModelError> {
    let rem = pos % align;
    if rem == 0 {
        Ok(pos)
    } else {
        pos.checked_add(align - rem)
            .ok_or_else(|| ModelError::InvalidShape("GGUF alignment offset overflow".into()))
    }
}
