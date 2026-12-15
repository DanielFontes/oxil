//! Native single-file FITQ v1.0 weight loader feeding OXIL's Metal trellis, `plain8`, and `mmap` kernels.
//!
//! Translates validated [`FitqFile`] records (`packed`, `plain8`, `int8row`, `packedrow`, `exact`,
//! `signs`) directly into resident MLX GPU tensors and zero-copy `pread` [`MmapFitqTable`] handles
//! without duplicating large weight slabs in memory.

use std::borrow::Cow;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use oxil_backend::{ComputeBackend, MlxBackend, RawDType, Tensor, TensorShape};

use crate::ModelError;
use crate::fitq::code::{
    TrellisCode, f16_is_finite, f16_is_zero, f16_to_f32, repack_tile_row, row_words,
};
use crate::fitq::container::{FitqFile, FitqNames, FitqTensorKind};
use crate::fitq::mmap_table::MmapFitqTable;
use crate::fitq::rotation::FitqExactDType;
use crate::fitq::weights::{Plain8Linear, TrellisLinear, hash_sign_bytes_blake3};
use crate::mmap_file::PreadFile;
use crate::weights::{EmbeddingWeights, LinearWeights, SwitchLinearWeights};

/// Read-only single-file FITQ v1.0 tensor source bound to an [`MlxBackend`].
pub struct FitqWeightSource {
    pub(super) file: Arc<FitqFile>,
    pread: Arc<PreadFile>,
    pub(super) backend: MlxBackend,
}

impl FitqWeightSource {
    /// Opens a `.fitq` file or folder containing exactly one `*.fitq` file.
    ///
    /// When `verify_hashes` is `false` (serving boot), full-table `scale`/`packedrow` payload
    /// scans are deferred to per-tensor / per-row loads via [`FitqFile::open_lazy`] so huge PLE
    /// tables never fault into unified RAM during startup.
    pub fn open(path: &Path, backend: MlxBackend, verify_hashes: bool) -> Result<Self, ModelError> {
        let file = if verify_hashes {
            Arc::new(FitqFile::open(path, true)?)
        } else {
            Arc::new(FitqFile::open_lazy(path)?)
        };
        let pread = file.open_pread_handle()?;
        Ok(Self {
            file,
            pread,
            backend,
        })
    }

    /// Returns the validated `meta.names` tensor naming map (§4.2.3).
    #[must_use]
    pub fn names(&self) -> &FitqNames {
        &self.file.header().names
    }

    /// Returns `true` if an exact tensor record named `key` exists in `header.tensors`.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.file.header().tensors.contains_key(key)
    }

    /// Returns `true` if `prefix` resolves to a linear projection (`packed`, `plain8`, `int8row`, or `exact`).
    #[must_use]
    pub fn has_linear(&self, prefix: &str) -> bool {
        let Some(name) = self.resolve_record_name(prefix) else {
            return false;
        };
        let Some(rec) = self.file.header().tensors.get(name.as_ref()) else {
            return false;
        };
        matches!(
            rec.kind,
            FitqTensorKind::Packed { .. }
                | FitqTensorKind::Plain8 { .. }
                | FitqTensorKind::Int8Row
                | FitqTensorKind::Exact { .. }
        )
    }

    /// Returns `true` if `prefix` resolves to a FITQ `int8row` or `packedrow` lookup table.
    #[must_use]
    pub fn is_mmap_table(&self, prefix: &str) -> bool {
        let Some(name) = self.resolve_record_name(prefix) else {
            return false;
        };
        let Some(rec) = self.file.header().tensors.get(name.as_ref()) else {
            return false;
        };
        matches!(
            rec.kind,
            FitqTensorKind::Int8Row | FitqTensorKind::PackedRow { .. }
        )
    }

    /// Returns `true` if FITQ §8.2 per-expert records `{experts_prefix}.0.{gate_up,down}` exist.
    #[must_use]
    pub fn has_routed_experts(&self, experts_prefix: &str) -> bool {
        self.contains(&format!("{experts_prefix}.0.gate_up"))
            && self.contains(&format!("{experts_prefix}.0.down"))
    }

    /// Loads an unquantized `exact` tensor record by full key preserving native MLX dtypes.
    pub fn take_tensor(&self, key: &str) -> Result<Tensor, ModelError> {
        let rec = self
            .file
            .header()
            .tensors
            .get(key)
            .ok_or_else(|| ModelError::MissingWeight(key.to_owned()))?;
        let FitqTensorKind::Exact { dtype } = rec.kind else {
            return Err(ModelError::UnsupportedFormat(format!(
                "FITQ tensor '{key}' has kind `{}` instead of `exact`",
                fitq_kind_label(&rec.kind)
            )));
        };
        let raw = self.file.part_bytes(key, "data")?;
        let shape = TensorShape::new(rec.shape.clone());
        match dtype {
            FitqExactDType::Bf16 => {
                Ok(self
                    .backend
                    .tensor_from_raw_bytes(raw, &shape, RawDType::Bf16)?)
            }
            FitqExactDType::F16 => {
                Ok(self
                    .backend
                    .tensor_from_raw_bytes(raw, &shape, RawDType::F16)?)
            }
            FitqExactDType::F32 => {
                Ok(self
                    .backend
                    .tensor_from_raw_bytes(raw, &shape, RawDType::F32)?)
            }
            FitqExactDType::U8 => {
                Ok(self
                    .backend
                    .tensor_from_raw_bytes(raw, &shape, RawDType::U8)?)
            }
            FitqExactDType::U32 => {
                Ok(self
                    .backend
                    .tensor_from_raw_bytes(raw, &shape, RawDType::U32)?)
            }
            FitqExactDType::I64 => {
                let (chunks, rem) = raw.as_chunks::<8>();
                if !rem.is_empty() {
                    return Err(ModelError::InvalidShape(format!(
                        "FITQ exact I64 tensor '{key}' byte length {} not divisible by 8",
                        raw.len()
                    )));
                }
                let vals: Vec<i64> = chunks.iter().copied().map(i64::from_le_bytes).collect();
                Ok(self.backend.tensor_from_i64(&vals, &shape)?)
            }
            FitqExactDType::I32 => {
                let (chunks, rem) = raw.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(ModelError::InvalidShape(format!(
                        "FITQ exact I32 tensor '{key}' byte length {} not divisible by 4",
                        raw.len()
                    )));
                }
                let vals: Vec<i32> = chunks.iter().copied().map(i32::from_le_bytes).collect();
                Ok(self.backend.tensor_from_i32(&vals, &shape)?)
            }
            FitqExactDType::U64 => {
                let (chunks, rem) = raw.as_chunks::<8>();
                if !rem.is_empty() {
                    return Err(ModelError::InvalidShape(format!(
                        "FITQ exact U64 tensor '{key}' byte length {} not divisible by 8",
                        raw.len()
                    )));
                }
                let mut vals = Vec::with_capacity(chunks.len());
                for &c in chunks {
                    let v = u64::from_le_bytes(c);
                    let signed = i64::try_from(v).map_err(|_| {
                        ModelError::InvalidShape(format!(
                            "FITQ exact U64 tensor '{key}' element {v} exceeds i64::MAX"
                        ))
                    })?;
                    vals.push(signed);
                }
                Ok(self.backend.tensor_from_i64(&vals, &shape)?)
            }
            FitqExactDType::Bool
            | FitqExactDType::I8
            | FitqExactDType::U16
            | FitqExactDType::I16
            | FitqExactDType::F64
            | FitqExactDType::F8E4m3
            | FitqExactDType::F8E5m2 => {
                let vals = dtype.decode_to_f32(raw)?;
                Ok(self.backend.tensor_from_f32(&vals, &shape)?)
            }
        }
    }

    /// Loads a `packed`, `plain8`, `int8row`, or `exact` linear projection under `prefix`.
    pub fn take_linear(&self, prefix: &str) -> Result<LinearWeights, ModelError> {
        let key = self
            .resolve_record_name(prefix)
            .ok_or_else(|| ModelError::MissingWeight(format!("{prefix}.weight")))?
            .into_owned();
        let rec = self
            .file
            .header()
            .tensors
            .get(&key)
            .ok_or_else(|| ModelError::MissingWeight(key.clone()))?;
        match &rec.kind {
            FitqTensorKind::Exact { .. } => Ok(LinearWeights::Dense(self.take_tensor(&key)?)),
            FitqTensorKind::Packed {
                code,
                unit,
                rot_in,
                rot_out,
                sign_in,
                ..
            } => self.load_packed_linear(
                &key,
                &rec.shape,
                *code,
                *unit,
                *rot_in,
                *rot_out,
                sign_in.as_deref(),
            ),
            FitqTensorKind::Plain8 {
                rot_in,
                rot_out,
                sign_in,
            } => self.load_plain8_linear(&key, &rec.shape, *rot_in, *rot_out, sign_in.as_deref()),
            FitqTensorKind::Int8Row => self.load_int8row_as_plain8_linear(&key, &rec.shape),
            FitqTensorKind::PackedRow { .. } | FitqTensorKind::Signs { .. } => {
                Err(ModelError::UnsupportedFormat(format!(
                    "FITQ record '{key}' (kind `{}`) cannot be loaded as a linear projection",
                    fitq_kind_label(&rec.kind)
                )))
            }
        }
    }

    /// Loads an `int8row`, `packedrow`, or `exact` embedding table under `prefix`.
    pub fn take_embedding(&self, prefix: &str) -> Result<EmbeddingWeights, ModelError> {
        let key = self
            .resolve_record_name(prefix)
            .ok_or_else(|| ModelError::MissingWeight(format!("{prefix}.weight")))?
            .into_owned();
        let rec = self
            .file
            .header()
            .tensors
            .get(&key)
            .ok_or_else(|| ModelError::MissingWeight(key.clone()))?;
        match &rec.kind {
            FitqTensorKind::Exact { .. } => Ok(EmbeddingWeights::Dense(self.take_tensor(&key)?)),
            FitqTensorKind::Int8Row => {
                let [rows, cols] = rec.shape.as_slice() else {
                    return Err(ModelError::InvalidShape(format!(
                        "FITQ int8row '{key}' must be 2D, got {:?}",
                        rec.shape
                    )));
                };
                let u8_bytes = self.file.part_bytes(&key, "u8")?;
                let scale_bytes = self.file.part_bytes(&key, "scale")?;
                let rscale_vals = decode_f16_scales(scale_bytes, *rows, 1.0_f32, &key)?;
                let q = self.backend.tensor_from_raw_bytes(
                    u8_bytes,
                    &TensorShape::new(vec![*rows, *cols]),
                    RawDType::U8,
                )?;
                let rscale = self
                    .backend
                    .tensor_from_f32(&rscale_vals, &TensorShape::new(vec![*rows]))?;
                Ok(EmbeddingWeights::Int8Row { q, rscale })
            }
            FitqTensorKind::PackedRow { code, unit, .. } => {
                let [rows, cols] = rec.shape.as_slice() else {
                    return Err(ModelError::InvalidShape(format!(
                        "FITQ packedrow '{key}' must be 2D, got {:?}",
                        rec.shape
                    )));
                };
                let rw = row_words(*cols, *code)?;
                let streams_bytes = self.file.part_bytes(&key, "streams")?;
                let scale_bytes = self.file.part_bytes(&key, "scale")?;
                let rscale_vals = decode_f16_scales(scale_bytes, *rows, *unit, &key)?;
                let words = self.backend.tensor_from_raw_bytes(
                    streams_bytes,
                    &TensorShape::new(vec![*rows, rw]),
                    RawDType::U32,
                )?;
                let rscale = self
                    .backend
                    .tensor_from_f32(&rscale_vals, &TensorShape::new(vec![*rows]))?;
                Ok(EmbeddingWeights::PackedRow {
                    code: *code,
                    rows: *rows,
                    cols: *cols,
                    words,
                    rscale,
                })
            }
            _ => Err(ModelError::UnsupportedFormat(format!(
                "FITQ record '{key}' cannot be loaded as an embedding table"
            ))),
        }
    }

    /// Opens a zero-copy `pread` [`MmapFitqTable`] directly inside the `.fitq` file without
    /// faulting table payload pages into unified RAM.
    pub fn open_mmap_table(&self, prefix: &str) -> Result<MmapFitqTable, ModelError> {
        let key = self
            .resolve_record_name(prefix)
            .ok_or_else(|| ModelError::MissingWeight(format!("{prefix}.weight")))?
            .into_owned();
        let rec = self
            .file
            .header()
            .tensors
            .get(&key)
            .ok_or_else(|| ModelError::MissingWeight(key.clone()))?;
        let [rows, cols] = rec.shape.as_slice() else {
            return Err(ModelError::InvalidShape(format!(
                "FITQ mmap table '{key}' must be 2D, got {:?}",
                rec.shape
            )));
        };
        let (scale_off, _) = self.file.absolute_part_offset(&key, "scale")?;
        match rec.kind {
            FitqTensorKind::Int8Row => {
                let (u8_off, _) = self.file.absolute_part_offset(&key, "u8")?;
                MmapFitqTable::new_int8row(Arc::clone(&self.pread), u8_off, scale_off, *rows, *cols)
            }
            FitqTensorKind::PackedRow { code, unit, .. } => {
                let (streams_off, _) = self.file.absolute_part_offset(&key, "streams")?;
                MmapFitqTable::new_packedrow(
                    Arc::clone(&self.pread),
                    streams_off,
                    scale_off,
                    *rows,
                    *cols,
                    code,
                    unit,
                )
            }
            _ => Err(ModelError::UnsupportedFormat(format!(
                "FITQ record '{key}' (kind `{}`) is not an `int8row` or `packedrow` table",
                fitq_kind_label(&rec.kind)
            ))),
        }
    }

    /// Loads per-expert FITQ §8.2 routed projections (`{experts_prefix}.<e>.{gate_up,down}`),
    /// returning homogeneous [`SwitchLinearWeights::Trellis`] or heterogeneous
    /// [`SwitchLinearWeights::TrellisMixed`] with zero per-expert GPU temporary slabs.
    pub fn take_routed_experts(
        &self,
        experts_prefix: &str,
        num_experts: usize,
    ) -> Result<(SwitchLinearWeights, SwitchLinearWeights), ModelError> {
        let gate_up = self.load_expert_group(experts_prefix, "gate_up", num_experts)?;
        let down = self.load_expert_group(experts_prefix, "down", num_experts)?;
        Ok((gate_up, down))
    }

    #[allow(clippy::too_many_arguments)]
    fn load_packed_linear(
        &self,
        key: &str,
        shape: &[usize],
        code: TrellisCode,
        unit: f32,
        rot_in: usize,
        rot_out: usize,
        sign_in: Option<&str>,
    ) -> Result<LinearWeights, ModelError> {
        let [n_rows, k_cols] = shape else {
            return Err(ModelError::InvalidShape(format!(
                "FITQ packed '{key}' must be 2D, got {shape:?}"
            )));
        };
        validate_metal_rotations(rot_in, rot_out, key)?;
        let rot_in_u16 = to_u16(rot_in, "rot_in")?;
        let rot_out_u16 = to_u16(rot_out, "rot_out")?;
        let streams = self.file.part_bytes(key, "streams")?;
        let total_words = (*n_rows / 16)
            .checked_mul(*k_cols / 16)
            .and_then(|t| t.checked_mul(code.tile_words()))
            .ok_or_else(|| ModelError::InvalidShape(format!("FITQ '{key}' word count overflow")))?;
        let total_bytes = total_words
            .checked_mul(4)
            .ok_or_else(|| ModelError::InvalidShape(format!("FITQ '{key}' byte count overflow")))?;
        let mut repacked_bytes = vec![0u8; total_bytes];
        repack_streams_into_le_bytes(streams, *n_rows, *k_cols, code, &mut repacked_bytes, key)?;
        let words_shape = if (*k_cols * code.tile_words()).is_multiple_of(256) {
            TensorShape::new(vec![*n_rows, (*k_cols * code.tile_words()) / 256])
        } else {
            TensorShape::new(vec![total_words])
        };
        let words =
            self.backend
                .tensor_from_raw_bytes(&repacked_bytes, &words_shape, RawDType::U32)?;
        drop(repacked_bytes);
        let s_row = self.file.part_bytes(key, "s_row")?;
        let rscale_vals = decode_f16_scales(s_row, *n_rows, unit, key)?;
        let rscale = self
            .backend
            .tensor_from_f32(&rscale_vals, &TensorShape::new(vec![*n_rows]))?;
        let (isign, isign_digest) = self.load_optional_sign_in(sign_in, rot_in, *k_cols, key)?;
        let osign = self.load_optional_out_signs(key, rot_out, *n_rows)?;
        Ok(LinearWeights::Trellis(Box::new(TrellisLinear {
            code,
            out_features: *n_rows,
            in_features: *k_cols,
            rot_in: rot_in_u16,
            rot_out: rot_out_u16,
            words,
            rscale,
            isign,
            osign,
            isign_digest,
        })))
    }

    fn load_plain8_linear(
        &self,
        key: &str,
        shape: &[usize],
        rot_in: usize,
        rot_out: usize,
        sign_in: Option<&str>,
    ) -> Result<LinearWeights, ModelError> {
        let [n_rows, k_cols] = shape else {
            return Err(ModelError::InvalidShape(format!(
                "FITQ plain8 '{key}' must be 2D, got {shape:?}"
            )));
        };
        validate_metal_rotations(rot_in, rot_out, key)?;
        let rot_in_u16 = to_u16(rot_in, "rot_in")?;
        let rot_out_u16 = to_u16(rot_out, "rot_out")?;
        let u8_bytes = self.file.part_bytes(key, "u8")?;
        let q = self.backend.tensor_from_raw_bytes(
            u8_bytes,
            &TensorShape::new(vec![*n_rows, *k_cols]),
            RawDType::U8,
        )?;
        let s_row = self.file.part_bytes(key, "s_row")?;
        let rscale_vals = decode_f16_scales(s_row, *n_rows, 1.0_f32, key)?;
        let rscale = self
            .backend
            .tensor_from_f32(&rscale_vals, &TensorShape::new(vec![*n_rows]))?;
        let (isign, isign_digest) = self.load_optional_sign_in(sign_in, rot_in, *k_cols, key)?;
        let osign = self.load_optional_out_signs(key, rot_out, *n_rows)?;
        Ok(LinearWeights::Plain8(Box::new(Plain8Linear {
            out_features: *n_rows,
            in_features: *k_cols,
            rot_in: rot_in_u16,
            rot_out: rot_out_u16,
            q,
            rscale,
            isign,
            osign,
            isign_digest,
        })))
    }

    /// Loads an unrotated FITQ `int8row` matrix (`scale[r] * (u8 - 128)`) directly as a
    /// [`Plain8Linear`] with `rot_in = 1, rot_out = 1` (used by `model.visual.*` ViT projections).
    fn load_int8row_as_plain8_linear(
        &self,
        key: &str,
        shape: &[usize],
    ) -> Result<LinearWeights, ModelError> {
        let [n_rows, k_cols] = shape else {
            return Err(ModelError::InvalidShape(format!(
                "FITQ int8row linear '{key}' must be 2D, got {shape:?}"
            )));
        };
        let u8_bytes = self.file.part_bytes(key, "u8")?;
        let q = self.backend.tensor_from_raw_bytes(
            u8_bytes,
            &TensorShape::new(vec![*n_rows, *k_cols]),
            RawDType::U8,
        )?;
        let scale_bytes = self.file.part_bytes(key, "scale")?;
        let rscale_vals = decode_f16_scales(scale_bytes, *n_rows, 1.0_f32, key)?;
        let rscale = self
            .backend
            .tensor_from_f32(&rscale_vals, &TensorShape::new(vec![*n_rows]))?;
        Ok(LinearWeights::Plain8(Box::new(Plain8Linear {
            out_features: *n_rows,
            in_features: *k_cols,
            rot_in: 1,
            rot_out: 1,
            q,
            rscale,
            isign: None,
            osign: None,
            isign_digest: [0u8; 32],
        })))
    }

    fn resolve_record_name<'a>(&'a self, prefix_or_key: &'a str) -> Option<Cow<'a, str>> {
        let with_weight = format!("{prefix_or_key}.weight");
        if self.file.header().tensors.contains_key(&with_weight) {
            return Some(Cow::Owned(with_weight));
        }
        if self.file.header().tensors.contains_key(prefix_or_key) {
            return Some(Cow::Borrowed(prefix_or_key));
        }
        None
    }

    pub(super) fn load_optional_sign_in(
        &self,
        sign_in: Option<&str>,
        rot_in: usize,
        k_cols: usize,
        owner_key: &str,
    ) -> Result<(Option<Tensor>, [u8; 32]), ModelError> {
        if rot_in <= 1 {
            return Ok((None, [0u8; 32]));
        }
        let sn = sign_in.ok_or_else(|| {
            ModelError::InvalidShape(format!(
                "FITQ '{owner_key}' missing sign_in for rot_in={rot_in}"
            ))
        })?;
        let bits = self.file.part_bytes(sn, "bits")?;
        let k_words = k_cols.div_ceil(32);
        let expected_bytes = k_words
            .checked_mul(4)
            .ok_or_else(|| ModelError::InvalidShape(format!("FITQ sign '{sn}' size overflow")))?;
        if bits.len() != expected_bytes {
            return Err(ModelError::InvalidShape(format!(
                "FITQ sign '{sn}' byte length {} != expected {expected_bytes}",
                bits.len()
            )));
        }
        let digest = hash_sign_bytes_blake3(bits);
        let tensor = self.backend.tensor_from_raw_bytes(
            bits,
            &TensorShape::new(vec![k_words]),
            RawDType::U32,
        )?;
        Ok((Some(tensor), digest))
    }

    fn load_optional_out_signs(
        &self,
        key: &str,
        rot_out: usize,
        n_rows: usize,
    ) -> Result<Option<Tensor>, ModelError> {
        if rot_out <= 1 {
            return Ok(None);
        }
        let bits = self.file.part_bytes(key, "out_signs")?;
        let n_words = n_rows.div_ceil(32);
        let expected_bytes = n_words
            .checked_mul(4)
            .ok_or_else(|| ModelError::InvalidShape(format!("FITQ '{key}' out_signs overflow")))?;
        if bits.len() != expected_bytes {
            return Err(ModelError::InvalidShape(format!(
                "FITQ '{key}' out_signs byte length {} != expected {expected_bytes}",
                bits.len()
            )));
        }
        Ok(Some(self.backend.tensor_from_raw_bytes(
            bits,
            &TensorShape::new(vec![n_words]),
            RawDType::U32,
        )?))
    }
}

/// Returns `true` if `dir` contains at least one regular `*.fitq` file.
pub(crate) fn dir_has_fitq_file(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let p = entry.path();
        p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("fitq")
    })
}

pub(super) fn validate_metal_rotations(
    rot_in: usize,
    rot_out: usize,
    key: &str,
) -> Result<(), ModelError> {
    let valid_in = matches!(
        rot_in,
        1 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096
    );
    let valid_out = matches!(rot_out, 1 | 16 | 32 | 64 | 128);
    if !valid_in || !valid_out {
        return Err(ModelError::UnsupportedFormat(format!(
            "FITQ '{key}' rotation (rot_in={rot_in}, rot_out={rot_out}) outside Metal kernel bounds (rot_in in {{1, 16..=4096}}, rot_out in {{1, 16..=128}})"
        )));
    }
    Ok(())
}

fn fitq_kind_label(kind: &FitqTensorKind) -> &'static str {
    match kind {
        FitqTensorKind::Packed { .. } => "packed",
        FitqTensorKind::Plain8 { .. } => "plain8",
        FitqTensorKind::Int8Row => "int8row",
        FitqTensorKind::PackedRow { .. } => "packedrow",
        FitqTensorKind::Exact { .. } => "exact",
        FitqTensorKind::Signs { .. } => "signs",
    }
}

pub(super) fn to_u16(val: usize, label: &str) -> Result<u16, ModelError> {
    u16::try_from(val)
        .map_err(|_| ModelError::InvalidShape(format!("FITQ {label}={val} overflows u16")))
}

pub(super) fn decode_f16_scales(
    raw: &[u8],
    expected_rows: usize,
    mul: f32,
    key: &str,
) -> Result<Vec<f32>, ModelError> {
    let (chunks, rem) = raw.as_chunks::<2>();
    if !rem.is_empty() || chunks.len() != expected_rows {
        return Err(ModelError::InvalidShape(format!(
            "FITQ '{key}' f16 scales length {} != expected {} bytes",
            raw.len(),
            expected_rows.saturating_mul(2)
        )));
    }
    let mut out = Vec::with_capacity(expected_rows);
    for (row_idx, &c) in chunks.iter().enumerate() {
        let bits = u16::from_le_bytes(c);
        if !f16_is_finite(bits) || f16_is_zero(bits) {
            return Err(ModelError::UnsupportedFormat(format!(
                "FITQ '{key}' row {row_idx} has invalid f16 scale bits 0x{bits:04x} (must be finite and non-zero)"
            )));
        }
        out.push(f16_to_f32(bits) * mul);
    }
    Ok(out)
}

/// Repacks canonical tile-major FITQ `streams` bytes into Metal column-group little-endian bytes
/// using a single 16-row scratch buffer (~24 KB peak transient memory).
pub(super) fn repack_streams_into_le_bytes(
    streams: &[u8],
    n_rows: usize,
    k_cols: usize,
    code: TrellisCode,
    dst_bytes: &mut [u8],
    key: &str,
) -> Result<(), ModelError> {
    if n_rows == 0 || k_cols == 0 || !n_rows.is_multiple_of(16) || !k_cols.is_multiple_of(16) {
        return Err(ModelError::InvalidShape(format!(
            "FITQ packed '{key}' shape [{n_rows}, {k_cols}] must be multiples of 16"
        )));
    }
    let n_tile_rows = n_rows / 16;
    let k_tiles = k_cols / 16;
    let row_words_cnt = k_tiles
        .checked_mul(code.tile_words())
        .ok_or_else(|| ModelError::InvalidShape(format!("FITQ '{key}' row word count overflow")))?;
    let row_bytes = row_words_cnt
        .checked_mul(4)
        .ok_or_else(|| ModelError::InvalidShape(format!("FITQ '{key}' row byte size overflow")))?;
    let expected_bytes = n_tile_rows
        .checked_mul(row_bytes)
        .ok_or_else(|| ModelError::InvalidShape(format!("FITQ '{key}' total bytes overflow")))?;
    if streams.len() != expected_bytes || dst_bytes.len() != expected_bytes {
        return Err(ModelError::InvalidShape(format!(
            "FITQ '{key}' streams length {} / dst {} != expected {expected_bytes}",
            streams.len(),
            dst_bytes.len()
        )));
    }

    let mut canon_row = vec![0u32; row_words_cnt];
    let mut repacked_row = vec![0u32; row_words_cnt];
    for tr in 0..n_tile_rows {
        let base = tr * row_bytes;
        let src_slice = &streams[base..base + row_bytes];
        for (dst_w, chunk) in canon_row.iter_mut().zip(src_slice.as_chunks::<4>().0) {
            *dst_w = u32::from_le_bytes(*chunk);
        }
        repack_tile_row(&canon_row, k_tiles, code, &mut repacked_row)?;
        let dst_slice = &mut dst_bytes[base..base + row_bytes];
        for (chunk, &w) in dst_slice
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&repacked_row)
        {
            *chunk = w.to_le_bytes();
        }
    }
    Ok(())
}
