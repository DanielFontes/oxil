//! Strict FITQ v1.0 single-file binary container reader backed by zero-copy [`MmapFile`].
//!
//! Enforces every structural, alignment, integrity, and value invariant in FITQ Specification
//! v1.0 §3-§5 & §11.1 (`FORMAT.md`, Copyright 2026 Morrowmake, CC BY 4.0).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Map, Value};

use crate::ModelError;
use crate::fitq::code::{
    TRELLIS_TILE_VALUES, TrellisCode, decode_packed_rows, decode_tile, f16_to_f32,
    q_to_rotated_weight,
};
use crate::fitq::container_checks::{check_integrity, check_source_files, check_values};
use crate::fitq::container_validate::{align64, check_layout, json_exact_u64, parse_record};
use crate::fitq::json_scan::validate_no_dup_keys_and_top_spans;
use crate::fitq::rotation::{FitqExactDType, unpack_signs, unrotate_f64_to_f32};
use crate::mmap_file::{MmapFile, PreadFile};

/// 4-byte ASCII container magic (`"FITQ"`, FITQ §3.1).
pub const FITQ_MAGIC: &[u8; 4] = b"FITQ";

/// Supported FITQ container binary version (`1`, FITQ §3.1).
pub const FITQ_CONTAINER_VERSION: u32 = 1;

/// Byte offset and byte length of one binary part inside the payload section (`16 + H + offset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitqPartSpan {
    /// Byte offset relative to the start of the payload section (`16 + header_len`).
    pub offset: usize,
    /// Exact byte length of this part.
    pub nbytes: usize,
}

/// Explicit 4-key tensor naming map mandatory in every FITQ v1.0 header (`meta.names`, §4.2.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitqNames {
    /// Token embedding tensor name.
    pub embedding: String,
    /// Routed experts subpath inside each layer.
    pub experts: String,
    /// Output LM head tensor name.
    pub head: String,
    /// Layer prefix immediately preceding `<layer_idx>.`.
    pub layers: String,
}

/// Verified companion source file entry under `meta.source_files` (§2, §4.2.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitqSourceFile {
    /// Expected exact file size in bytes.
    pub bytes: u64,
    /// Expected lowercase 64-hex-char SHA-256 digest.
    pub sha256: String,
}

/// Speculative drafter pairing metadata from `meta.drafter` (§4.2.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitqDrafterMeta {
    /// Optional pinned target `weights_sha256` from `meta.drafter.target.weights_sha256`.
    pub target_weights_sha256: Option<String>,
    /// Optional target `model_type` from `meta.drafter.target.model_type`.
    pub target_model_type: Option<String>,
    /// Optional target `config_sha256` from `meta.drafter.target.config_sha256`.
    pub target_config_sha256: Option<String>,
    /// Raw JSON object preserved for downstream drafter inspection.
    pub raw: Value,
}

/// Kind-specific metadata for one FITQ tensor record (§5.1-§5.6).
#[derive(Debug, Clone, PartialEq)]
pub enum FitqTensorKind {
    /// Trellis-coded rotated matrix (`[N, K]`, `N, K % 16 == 0`, §5.1).
    Packed {
        /// FITQ trellis code type (`t2`..`t6`).
        code: TrellisCode,
        /// Quantizer effort label.
        effort: String,
        /// Exact `f32` per-tensor unit scalar.
        unit: f32,
        /// Input Hadamard block size (`1..=4096`, power of two dividing `K`).
        rot_in: usize,
        /// Output Hadamard block size (`1..=128`, power of two dividing `N`).
        rot_out: usize,
        /// Shared `signs` record name when `rot_in > 1`, else `None`.
        sign_in: Option<String>,
    },
    /// Rotated 8-bit unsigned matrix (`[N, K]`, `s_row * (u8 - 128)`, §5.2).
    Plain8 {
        /// Input Hadamard block size.
        rot_in: usize,
        /// Output Hadamard block size.
        rot_out: usize,
        /// Shared `signs` record name when `rot_in > 1`, else `None`.
        sign_in: Option<String>,
    },
    /// Lookup table with per-row `f16` scale and `u8` values (`scale * (u8 - 128)`, §5.3).
    Int8Row,
    /// Lookup table with per-row `f16` scale and trellis-coded rows (`d % 32 == 0`, §5.6).
    PackedRow {
        /// FITQ trellis code type (`t2`..`t6`).
        code: TrellisCode,
        /// Quantizer effort label.
        effort: String,
        /// Exact `f32` unit scalar.
        unit: f32,
    },
    /// Unquantized raw tensor in one of the 15 §5.4 data types.
    Exact {
        /// Element data type.
        dtype: FitqExactDType,
    },
    /// Shared input sign vector (`1` bit = `-1.0`, `0` bit = `+1.0`, §5.5).
    Signs {
        /// Number of sign bits (equals `shape[0]`).
        n: usize,
        /// Associated Hadamard block size (power of two dividing `n`).
        block: usize,
    },
}

/// Validated metadata for a single record inside `header.tensors` (§4.3).
#[derive(Debug, Clone)]
pub struct FitqTensorRecord {
    /// Layer index (`-1` for non-layer tensors).
    pub layer: i64,
    /// Architectural role tag (§8.1).
    pub role: String,
    /// Logical tensor dimensions.
    pub shape: Vec<usize>,
    /// Named binary parts in sorted order.
    pub parts: BTreeMap<String, FitqPartSpan>,
    /// Kind-specific parameters.
    pub kind: FitqTensorKind,
}

/// Validated top-level FITQ container header (§4.1-§4.2).
#[derive(Debug, Clone)]
pub struct FitqHeader {
    /// Byte length `H` of the padded header region (`(16 + H) % 64 == 0`).
    pub header_len: usize,
    /// Snapshot version string (defaults to `"1.0"`).
    pub snapshot: String,
    /// Mandatory 4-key tensor naming map.
    pub names: FitqNames,
    /// Verified `meta.signature` SHA-256 hex digest.
    pub signature: String,
    /// Verified `meta.weights_sha256` SHA-256 hex digest.
    pub weights_sha256: String,
    /// Optional `meta.drafter` pairing block.
    pub drafter: Option<FitqDrafterMeta>,
    /// Verified companion `meta.source_files` entries (empty if absent).
    pub source_files: BTreeMap<String, FitqSourceFile>,
    /// All validated tensor records sorted by canonical name.
    pub tensors: BTreeMap<String, FitqTensorRecord>,
}

/// CPU-decoded representation of any FITQ record (for golden conformance & GPU parity oracles).
#[derive(Debug, Clone)]
pub enum DecodedFitqTensor {
    /// Decoded rotated & original-basis `f32` matrices for `packed` and `plain8`.
    Matrix {
        /// `[rows, cols]` dimensions.
        shape: [usize; 2],
        /// Rotated-basis weights `W_tilde` in row-major `f32` (bit-exact to §6.7 / §5.2).
        rotated: Vec<f32>,
        /// Original-basis weights `W` in row-major `f32` (computed in `f64`, §7.4).
        orig: Vec<f32>,
    },
    /// Decoded row-major `f32` table for `int8row` and `packedrow`.
    Table {
        /// `[rows, cols]` dimensions.
        shape: [usize; 2],
        /// Optional trellis code (`None` for `int8row`).
        code: Option<TrellisCode>,
        /// Row-major `f32` values.
        values: Vec<f32>,
    },
    /// Raw bytes and `f32`-converted values for `exact`.
    Exact {
        /// Tensor dimensions.
        shape: Vec<usize>,
        /// Element dtype.
        dtype: FitqExactDType,
        /// Exact raw payload bytes.
        raw: Vec<u8>,
        /// Decoded `f32` values.
        values: Vec<f32>,
    },
    /// Unpacked `0/1` sign vector (`1` = `-1.0`) for `signs`.
    Signs {
        /// Sign count.
        n: usize,
        /// Hadamard block size.
        block: usize,
        /// One byte per sign (`0` or `1`).
        neg: Vec<u8>,
    },
}

/// Read-only memory-mapped FITQ v1.0 container (`Send + Sync`, zero-copy slice access).
pub struct FitqFile {
    path: PathBuf,
    folder: PathBuf,
    mmap: Arc<MmapFile>,
    payload_offset: usize,
    header: FitqHeader,
}

impl FitqFile {
    /// Opens a `.fitq` file or a model folder containing exactly one `*.fitq` file, running every
    /// §11.1 structural, integrity, and value validation check before returning.
    pub fn open(path: &Path, verify_hashes: bool) -> Result<Self, ModelError> {
        Self::open_inner(path, verify_hashes, true)
    }

    /// Opens a `.fitq` container for low-RAM serving boot: enforces full preamble, JSON
    /// duplicate-key, schema, layout, `signature`, `weights_sha256`, and `source_files` checks
    /// while deferring full-table `scale`/`packedrow` payload scans until each tensor/row is read.
    pub fn open_lazy(path: &Path) -> Result<Self, ModelError> {
        Self::open_inner(path, false, false)
    }

    fn open_inner(
        path: &Path,
        verify_hashes: bool,
        check_all_values: bool,
    ) -> Result<Self, ModelError> {
        let (folder, file_path) = resolve_fitq_path(path)?;
        let file_len = fs::metadata(&file_path)
            .map_err(|source| ModelError::ConfigIo {
                path: file_path.clone(),
                source,
            })?
            .len();
        if file_len < 16 {
            return Err(refuse("prefix", "file shorter than 16 bytes"));
        }
        let mmap = Arc::new(MmapFile::open_random_access(&file_path)?);
        let bytes = mmap.as_bytes();
        let (header_len, text_bytes) = parse_prefix_and_header_bytes(bytes)?;
        let top_spans = validate_no_dup_keys_and_top_spans(text_bytes)?;
        let root: Value = serde_json::from_slice(text_bytes)?;
        let root_obj = root
            .as_object()
            .ok_or_else(|| refuse("header", "not a JSON object"))?;
        validate_top_level_keys(root_obj)?;

        let meta_obj = root_obj
            .get("meta")
            .and_then(Value::as_object)
            .ok_or_else(|| refuse("meta", "not an object"))?;
        let tensors_obj = root_obj
            .get("tensors")
            .and_then(Value::as_object)
            .filter(|m| !m.is_empty())
            .ok_or_else(|| refuse("tensors", "missing, not an object, or empty"))?;

        let names = parse_names(meta_obj)?;
        let snapshot = meta_obj
            .get("snapshot")
            .and_then(Value::as_str)
            .unwrap_or("1.0")
            .to_owned();
        let drafter = parse_drafter(meta_obj);

        let mut tensors = BTreeMap::new();
        for (name, val) in tensors_obj {
            let rec = parse_record(name, val, tensors_obj)?;
            tensors.insert(name.clone(), rec);
        }

        let payload_offset = 16usize
            .checked_add(header_len)
            .ok_or_else(|| refuse("header length", "16 + H overflow"))?;
        let payload = bytes
            .get(payload_offset..)
            .ok_or_else(|| refuse("header length", "payload start out of bounds"))?;
        check_layout(&tensors, payload)?;
        let (signature, weights_sha256) = check_integrity(
            meta_obj,
            &tensors,
            text_bytes,
            &top_spans,
            payload,
            verify_hashes,
        )?;
        let source_files = check_source_files(meta_obj, &folder)?;
        if check_all_values {
            check_values(&tensors, payload)?;
        }

        Ok(Self {
            path: file_path,
            folder,
            mmap,
            payload_offset,
            header: FitqHeader {
                header_len,
                snapshot,
                names,
                signature,
                weights_sha256,
                drafter,
                source_files,
                tensors,
            },
        })
    }

    /// Returns the resolved `.fitq` file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the owning model folder path.
    #[must_use]
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// Returns the total `.fitq` file size in bytes.
    #[must_use]
    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }

    /// Opens a `pread`-only descriptor handle with zero `mmap` retention (so dropping `FitqFile`
    /// immediately unmaps the load-time mapping while PLE streaming stays live).
    pub fn open_pread_handle(&self) -> Result<Arc<PreadFile>, ModelError> {
        Ok(Arc::new(self.mmap.clone_pread_handle()?))
    }

    /// Returns the validated [`FitqHeader`].
    #[must_use]
    pub const fn header(&self) -> &FitqHeader {
        &self.header
    }

    /// Returns the absolute byte offset and length of a tensor part inside the `.fitq` file.
    pub fn absolute_part_offset(
        &self,
        tensor: &str,
        part: &str,
    ) -> Result<(usize, usize), ModelError> {
        let rec = self
            .header
            .tensors
            .get(tensor)
            .ok_or_else(|| ModelError::MissingWeight(tensor.to_owned()))?;
        let span = rec
            .parts
            .get(part)
            .ok_or_else(|| ModelError::MissingWeight(format!("{tensor}.{part}")))?;
        Ok((self.payload_offset + span.offset, span.nbytes))
    }

    /// Returns a zero-copy byte slice into the memory-mapped payload for `(tensor, part)`.
    pub fn part_bytes(&self, tensor: &str, part: &str) -> Result<&[u8], ModelError> {
        let (abs_off, nbytes) = self.absolute_part_offset(tensor, part)?;
        self.mmap
            .as_bytes()
            .get(abs_off..abs_off + nbytes)
            .ok_or_else(|| refuse("part slice", "part bounds exceed mapped file"))
    }

    /// Decodes a tensor record on the CPU according to FITQ §5-§7 (golden & GPU-parity oracle).
    pub fn decode_tensor_cpu(&self, name: &str) -> Result<DecodedFitqTensor, ModelError> {
        let rec = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| ModelError::MissingWeight(name.to_owned()))?;
        match &rec.kind {
            FitqTensorKind::Exact { dtype } => {
                let raw = self.part_bytes(name, "data")?.to_vec();
                let values = dtype.decode_to_f32(&raw)?;
                Ok(DecodedFitqTensor::Exact {
                    shape: rec.shape.clone(),
                    dtype: *dtype,
                    raw,
                    values,
                })
            }
            FitqTensorKind::Signs { n, block } => {
                let words = bytes_to_u32_vec(self.part_bytes(name, "bits")?)?;
                let neg = unpack_signs(&words, *n)?;
                Ok(DecodedFitqTensor::Signs {
                    n: *n,
                    block: *block,
                    neg,
                })
            }
            FitqTensorKind::Packed {
                code,
                unit,
                rot_in,
                rot_out,
                sign_in,
                ..
            } => {
                let (rows, cols) = (rec.shape[0], rec.shape[1]);
                let s_row = bytes_to_f16_f32_vec(self.part_bytes(name, "s_row")?)?;
                let streams = bytes_to_u32_vec(self.part_bytes(name, "streams")?)?;
                let rotated =
                    decode_packed_matrix_rotated(&streams, &s_row, rows, cols, *code, *unit)?;
                let sig_in = match sign_in {
                    Some(sn) => Some(self.read_signs_vec(sn)?),
                    None => None,
                };
                let sig_out = if *rot_out > 1 {
                    let words = bytes_to_u32_vec(self.part_bytes(name, "out_signs")?)?;
                    Some(unpack_signs(&words, rows)?)
                } else {
                    None
                };
                let orig = unrotate_f64_to_f32(
                    &rotated,
                    rows,
                    cols,
                    sig_in.as_deref(),
                    *rot_in,
                    sig_out.as_deref(),
                    *rot_out,
                )?;
                Ok(DecodedFitqTensor::Matrix {
                    shape: [rows, cols],
                    rotated,
                    orig,
                })
            }
            FitqTensorKind::Plain8 {
                rot_in,
                rot_out,
                sign_in,
            } => {
                let (rows, cols) = (rec.shape[0], rec.shape[1]);
                let s_row = bytes_to_f16_f32_vec(self.part_bytes(name, "s_row")?)?;
                let u8_data = self.part_bytes(name, "u8")?;
                let mut rotated = Vec::with_capacity(rows * cols);
                for r in 0..rows {
                    let sr = s_row[r];
                    for &q in &u8_data[r * cols..(r + 1) * cols] {
                        rotated.push(sr * (f32::from(q) - 128.0_f32));
                    }
                }
                let sig_in = match sign_in {
                    Some(sn) => Some(self.read_signs_vec(sn)?),
                    None => None,
                };
                let sig_out = if *rot_out > 1 {
                    let words = bytes_to_u32_vec(self.part_bytes(name, "out_signs")?)?;
                    Some(unpack_signs(&words, rows)?)
                } else {
                    None
                };
                let orig = unrotate_f64_to_f32(
                    &rotated,
                    rows,
                    cols,
                    sig_in.as_deref(),
                    *rot_in,
                    sig_out.as_deref(),
                    *rot_out,
                )?;
                Ok(DecodedFitqTensor::Matrix {
                    shape: [rows, cols],
                    rotated,
                    orig,
                })
            }
            FitqTensorKind::Int8Row => {
                let (rows, cols) = (rec.shape[0], rec.shape[1]);
                let scale = bytes_to_f16_f32_vec(self.part_bytes(name, "scale")?)?;
                let u8_data = self.part_bytes(name, "u8")?;
                let mut values = Vec::with_capacity(rows * cols);
                for r in 0..rows {
                    let sr = scale[r];
                    for &q in &u8_data[r * cols..(r + 1) * cols] {
                        values.push(sr * (f32::from(q) - 128.0_f32));
                    }
                }
                Ok(DecodedFitqTensor::Table {
                    shape: [rows, cols],
                    code: None,
                    values,
                })
            }
            FitqTensorKind::PackedRow { code, unit, .. } => {
                let (rows, cols) = (rec.shape[0], rec.shape[1]);
                let scale = bytes_to_f16_f32_vec(self.part_bytes(name, "scale")?)?;
                let streams = bytes_to_u32_vec(self.part_bytes(name, "streams")?)?;
                let q_mat = decode_packed_rows(&streams, rows, cols, *code)?;
                let mut values = Vec::with_capacity(rows * cols);
                for r in 0..rows {
                    let sr = scale[r];
                    for &q in &q_mat[r * cols..(r + 1) * cols] {
                        values.push(q_to_rotated_weight(q, *code, *unit, sr));
                    }
                }
                Ok(DecodedFitqTensor::Table {
                    shape: [rows, cols],
                    code: Some(*code),
                    values,
                })
            }
        }
    }

    fn read_signs_vec(&self, sign_name: &str) -> Result<Vec<u8>, ModelError> {
        let rec = self
            .header
            .tensors
            .get(sign_name)
            .ok_or_else(|| refuse("sign_in", &format!("{sign_name:?} not found")))?;
        let FitqTensorKind::Signs { n, .. } = rec.kind else {
            return Err(refuse(
                "sign_in",
                &format!("{sign_name:?} is not a signs record"),
            ));
        };
        let words = bytes_to_u32_vec(self.part_bytes(sign_name, "bits")?)?;
        unpack_signs(&words, n)
    }
}

pub(super) fn refuse(field: &str, why: &str) -> ModelError {
    ModelError::UnsupportedFormat(format!("FITQ {field}: {why}"))
}

fn resolve_fitq_path(path: &Path) -> Result<(PathBuf, PathBuf), ModelError> {
    if path.is_dir() {
        let mut fitqs = Vec::new();
        let entries = fs::read_dir(path).map_err(|source| ModelError::ConfigIo {
            path: path.to_path_buf(),
            source,
        })?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("fitq") {
                fitqs.push(p);
            }
        }
        fitqs.sort();
        return match fitqs.len() {
            0 => Err(refuse(
                "folder",
                &format!("no .fitq file in {}", path.display()),
            )),
            1 => Ok((path.to_path_buf(), fitqs.remove(0))),
            _ => Err(refuse(
                "folder",
                &format!(
                    "ambiguous FITQ folder: multiple .fitq files in {}",
                    path.display()
                ),
            )),
        };
    }
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    Ok((folder, path.to_path_buf()))
}

fn parse_prefix_and_header_bytes(bytes: &[u8]) -> Result<(usize, &[u8]), ModelError> {
    if bytes.len() < 16 {
        return Err(refuse("prefix", "file shorter than 16 bytes"));
    }
    if &bytes[0..4] != FITQ_MAGIC {
        return Err(refuse("magic", "expected ASCII 'FITQ'"));
    }
    let cver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if cver != FITQ_CONTAINER_VERSION {
        return Err(refuse("container version", &format!("{cver} != 1")));
    }
    let h_u64 = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let h = usize::try_from(h_u64).map_err(|_| refuse("header length", "H overflows usize"))?;
    let total_hdr = 16usize
        .checked_add(h)
        .ok_or_else(|| refuse("header length", "16 + H overflow"))?;
    if !total_hdr.is_multiple_of(64) {
        return Err(refuse(
            "header length",
            &format!("16 + {h} is not a multiple of 64"),
        ));
    }
    if total_hdr > bytes.len() {
        return Err(refuse(
            "header length",
            &format!("16 + {h} exceeds file size {}", bytes.len()),
        ));
    }
    let raw = &bytes[16..total_hdr];
    let mut trimmed_len = raw.len();
    while trimmed_len > 0 && raw[trimmed_len - 1] == b' ' {
        trimmed_len -= 1;
    }
    if align64(16 + trimmed_len)? - 16 != h {
        return Err(refuse(
            "header padding",
            &format!("H={h} is not minimal 64-byte space padding for {trimmed_len}-byte JSON"),
        ));
    }
    Ok((h, &raw[..trimmed_len]))
}

fn validate_top_level_keys(obj: &Map<String, Value>) -> Result<(), ModelError> {
    let expected: HashSet<&str> = ["format", "meta", "tensors", "version"]
        .into_iter()
        .collect();
    let got: HashSet<&str> = obj.keys().map(String::as_str).collect();
    if got != expected {
        return Err(refuse(
            "header keys",
            "expected exactly format, meta, tensors, version",
        ));
    }
    if obj.get("format").and_then(Value::as_str) != Some("FITQ") {
        return Err(refuse("format", "expected \"FITQ\""));
    }
    if json_exact_u64(obj.get("version")) != Some(1) {
        return Err(refuse("version", "expected integer 1"));
    }
    Ok(())
}

fn parse_names(meta: &Map<String, Value>) -> Result<FitqNames, ModelError> {
    let mn = meta
        .get("names")
        .and_then(Value::as_object)
        .ok_or_else(|| refuse("meta.names", "missing or not an object (§4.2.3)"))?;
    let expected: HashSet<&str> = ["embedding", "experts", "head", "layers"]
        .into_iter()
        .collect();
    let got: HashSet<&str> = mn.keys().map(String::as_str).collect();
    if got != expected {
        return Err(refuse(
            "meta.names",
            "expected exactly embedding, experts, head, layers",
        ));
    }
    let req = |k: &str| -> Result<String, ModelError> {
        mn.get(k)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .ok_or_else(|| refuse(&format!("meta.names.{k}"), "must be non-empty string"))
    };
    Ok(FitqNames {
        embedding: req("embedding")?,
        experts: req("experts")?,
        head: req("head")?,
        layers: req("layers")?,
    })
}

fn parse_drafter(meta: &Map<String, Value>) -> Option<FitqDrafterMeta> {
    let raw = meta.get("drafter")?.clone();
    let obj = raw.as_object()?;
    let target = obj.get("target").and_then(Value::as_object);
    let target_weights_sha256 = target
        .and_then(|t| t.get("weights_sha256"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let target_model_type = target
        .and_then(|t| t.get("model_type"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let target_config_sha256 = target
        .and_then(|t| t.get("config_sha256"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    Some(FitqDrafterMeta {
        target_weights_sha256,
        target_model_type,
        target_config_sha256,
        raw,
    })
}

fn decode_packed_matrix_rotated(
    streams: &[u32],
    s_row: &[f32],
    rows: usize,
    cols: usize,
    code: TrellisCode,
    unit: f32,
) -> Result<Vec<f32>, ModelError> {
    let w = code.tile_words();
    let tile_rows = rows / 16;
    let tile_cols = cols / 16;
    let mut rotated = vec![0.0_f32; rows * cols];
    let mut tile_q = [0u8; TRELLIS_TILE_VALUES];
    for tr in 0..tile_rows {
        for tc in 0..tile_cols {
            let tile_idx = tr * tile_cols + tc;
            decode_tile(
                &streams[tile_idx * w..(tile_idx + 1) * w],
                code,
                &mut tile_q,
            )?;
            for lr in 0..16 {
                let r = tr * 16 + lr;
                let sr = s_row[r];
                let dst_off = r * cols + tc * 16;
                for lc in 0..16 {
                    let q = tile_q[lr * 16 + lc];
                    rotated[dst_off + lc] = q_to_rotated_weight(q, code, unit, sr);
                }
            }
        }
    }
    Ok(rotated)
}

pub(super) fn bytes_to_u32_vec(raw: &[u8]) -> Result<Vec<u32>, ModelError> {
    let (chunks, rem) = raw.as_chunks::<4>();
    if !rem.is_empty() {
        return Err(refuse("u32 slice", "byte length not divisible by 4"));
    }
    Ok(chunks.iter().copied().map(u32::from_le_bytes).collect())
}

fn bytes_to_f16_f32_vec(raw: &[u8]) -> Result<Vec<f32>, ModelError> {
    let (chunks, rem) = raw.as_chunks::<2>();
    if !rem.is_empty() {
        return Err(refuse("f16 slice", "byte length not divisible by 2"));
    }
    Ok(chunks
        .iter()
        .copied()
        .map(|c| f16_to_f32(u16::from_le_bytes(c)))
        .collect())
}
