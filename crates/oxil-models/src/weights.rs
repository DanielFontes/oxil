//! Sharded `.safetensors` loader and quantized / dense projection primitives.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use oxil_backend::{ComputeBackend, MlxBackend, QuantArgs, SafetensorsShard, Tensor, TensorShape};
use serde::Deserialize;

use crate::ModelError;
use crate::config::{QuantizationMap, QuantizationSpec};
use crate::fitq::weights::hash_sign_bytes_blake3;
use crate::fitq::{
    OqhConfig, Plain8Linear, TrellisCode, TrellisLinear, TrellisSwitchLinear, TrellisWarmupSig,
    deduce_oqh_v2_spec, validate_no_oqh_v1_keys,
};
use crate::mmap_file::{MmapTensor2D, SafetensorsMmap};
use crate::mmap_weights::MmapQuantizedTable;
pub use crate::weights_fuse::SwitchLinearWeights;

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Lazy sharded `.safetensors` repository moving tensors directly into model layers.
pub struct WeightStore {
    model_dir: PathBuf,
    weight_map: HashMap<String, String>,
    shards: HashMap<String, SafetensorsShard>,
    mmap_shards: HashMap<String, SafetensorsMmap>,
    backend: MlxBackend,
    norms_are_pre_folded: bool,
    oqh: Option<OqhConfig>,
}

impl WeightStore {
    /// Opens a checkpoint directory containing either `model.safetensors.index.json`
    /// or a single `model.safetensors` file.
    pub fn open(model_dir: &Path) -> Result<Self, ModelError> {
        let backend = MlxBackend::new()?;
        let oqh = load_optional_oqh_config(model_dir)?;
        let index_path = model_dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let raw = fs::read_to_string(&index_path).map_err(|source| ModelError::ConfigIo {
                path: index_path.clone(),
                source,
            })?;
            let index: SafetensorsIndex = serde_json::from_str(&raw)?;
            validate_no_oqh_v1_keys(index.weight_map.keys().map(String::as_str))?;
            let norms_are_pre_folded = detect_pre_folded_norms(&index.weight_map);
            return Ok(Self {
                model_dir: model_dir.to_path_buf(),
                weight_map: index.weight_map,
                shards: HashMap::new(),
                mmap_shards: HashMap::new(),
                backend,
                norms_are_pre_folded,
                oqh,
            });
        }

        let single_name = "model.safetensors".to_owned();
        let single_path = model_dir.join(&single_name);
        let shard = SafetensorsShard::load(&single_path)?;
        let mut weight_map = HashMap::new();
        for key in shard.keys() {
            weight_map.insert(key, single_name.clone());
        }
        validate_no_oqh_v1_keys(weight_map.keys().map(String::as_str))?;
        let norms_are_pre_folded = detect_pre_folded_norms(&weight_map);
        let mut shards = HashMap::new();
        shards.insert(single_name, shard);
        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            weight_map,
            shards,
            mmap_shards: HashMap::new(),
            backend,
            norms_are_pre_folded,
            oqh,
        })
    }

    /// Returns `true` if `key` exists in the checkpoint index.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.weight_map.contains_key(key)
    }

    /// Returns `true` if a linear or switch-linear projection exists under `prefix`
    /// (standard `.weight` or `oQh` v2 `.tq_words`).
    #[must_use]
    pub fn has_linear(&self, prefix: &str) -> bool {
        self.contains(&format!("{prefix}.weight")) || self.contains(&format!("{prefix}.tq_words"))
    }

    /// Loads the owning shard on demand and moves `key` out (zero copy).
    pub fn take_tensor(&mut self, key: &str) -> Result<Tensor, ModelError> {
        let shard_name = self
            .weight_map
            .get(key)
            .ok_or_else(|| ModelError::MissingWeight(key.to_owned()))?
            .clone();
        if !self.shards.contains_key(&shard_name) {
            let shard_path = self.model_dir.join(&shard_name);
            let loaded = SafetensorsShard::load(&shard_path)?;
            self.shards.insert(shard_name.clone(), loaded);
        }
        let shard = self
            .shards
            .get_mut(&shard_name)
            .ok_or_else(|| ModelError::MissingWeight(key.to_owned()))?;
        Ok(shard.take(key)?)
    }

    /// Loads a zero-centered `RMSNorm` weight (`(1 + w) * rms_norm(x)`).
    ///
    /// Checkpoints pre-sanitized by `mlx-lm` (e.g. `mlx-community/Qwen4-35B-A3B-3bit-text`,
    /// `4bit-text`, `3bit`) already folded `+1.0` into the 8 Qwen4 zero-centered norm tensors;
    /// on those layouts this subtracts `1.0` once at load time so every fused Metal kernel stays
    /// exact without branching on the hot path.
    pub fn take_zero_centered_norm(&mut self, key: &str) -> Result<Tensor, ModelError> {
        let raw = self.take_tensor(key)?;
        if !self.norms_are_pre_folded {
            return Ok(raw);
        }
        let one_f32 = self
            .backend
            .tensor_from_f32(&[1.0_f32], &TensorShape::new(vec![1]))?;
        let one = self.backend.cast_like(&one_f32, &raw)?;
        Ok(self.backend.sub(&raw, &one)?)
    }

    #[allow(clippy::type_complexity)]
    fn take_optional_quant(
        &mut self,
        prefix: &str,
        quant_map: &QuantizationMap,
    ) -> Result<(Tensor, Option<(Tensor, Option<Tensor>, QuantizationSpec)>), ModelError> {
        let weight = self.take_tensor(&format!("{prefix}.weight"))?;
        let scales_key = format!("{prefix}.scales");
        if !self.contains(&scales_key) {
            return Ok((weight, None));
        }
        let spec = resolve_or_default(quant_map, prefix);
        let raw_scales = self.take_tensor(&scales_key)?;
        let scales = if spec.mode == "affine" {
            self.backend.cast_bf16(&raw_scales)?
        } else {
            raw_scales
        };
        let biases_key = format!("{prefix}.biases");
        let biases = if self.contains(&biases_key) {
            let raw_b = self.take_tensor(&biases_key)?;
            Some(if spec.mode == "affine" {
                self.backend.cast_bf16(&raw_b)?
            } else {
                raw_b
            })
        } else {
            None
        };
        Ok((weight, Some((scales, biases, spec))))
    }

    /// Loads either a trellis (`oQh` v2), quantized, or dense linear projection under `prefix`.
    pub fn take_linear(
        &mut self,
        prefix: &str,
        quant_map: &QuantizationMap,
    ) -> Result<LinearWeights, ModelError> {
        if self.contains(&format!("{prefix}.tq_words")) {
            return self.take_oqh_v2_linear(prefix);
        }
        let (weight, q) = self.take_optional_quant(prefix, quant_map)?;
        Ok(match q {
            Some((scales, biases, spec)) => LinearWeights::Quantized {
                weight,
                scales,
                biases,
                bits: i32::from(spec.bits),
                group_size: i32::from(spec.group_size),
                mode: spec.mode,
            },
            None => LinearWeights::Dense(weight),
        })
    }

    fn take_oqh_v2_linear(&mut self, prefix: &str) -> Result<LinearWeights, ModelError> {
        let words_key = format!("{prefix}.tq_words");
        let rscale_key = format!("{prefix}.tq_rscale");
        let isign_key = format!("{prefix}.tq_isign");
        let osign_key = format!("{prefix}.tq_osign");
        self.require_safetensors_dtype(&words_key, "U32")?;
        self.require_safetensors_dtype(&rscale_key, "F32")?;
        self.require_safetensors_dtype(&isign_key, "U32")?;
        self.require_safetensors_dtype(&osign_key, "U32")?;
        let isign_digest = self.hash_safetensors_bytes(&isign_key)?;
        let words = self.take_tensor(&words_key)?;
        let rscale = self.take_tensor(&rscale_key)?;
        let isign = self.take_tensor(&isign_key)?;
        let osign = self.take_tensor(&osign_key)?;
        let declared = self.oqh.as_ref().and_then(|c| c.resolve(prefix));
        let spec = deduce_oqh_v2_spec(
            prefix,
            &words.shape(),
            &rscale.shape(),
            &isign.shape(),
            &osign.shape(),
            declared,
        )?;
        if spec.num_experts.is_some() {
            return Err(ModelError::InvalidShape(format!(
                "{prefix}: expected 2D dense oQh v2 tensor, got 3D MoE tensor"
            )));
        }
        Ok(LinearWeights::Trellis(Box::new(TrellisLinear {
            code: spec.code,
            out_features: spec.out_features,
            in_features: spec.in_features,
            rot_in: spec.rot_in,
            rot_out: spec.rot_out,
            words,
            rscale,
            isign: Some(isign),
            osign: Some(osign),
            isign_digest,
        })))
    }

    /// Loads a quantized or dense embedding table under `prefix`.
    pub fn take_embedding(
        &mut self,
        prefix: &str,
        quant_map: &QuantizationMap,
    ) -> Result<EmbeddingWeights, ModelError> {
        let (weight, q) = self.take_optional_quant(prefix, quant_map)?;
        Ok(match q {
            Some((scales, biases, spec)) => EmbeddingWeights::Quantized {
                weight,
                scales,
                biases,
                bits: i32::from(spec.bits),
                group_size: i32::from(spec.group_size),
                mode: spec.mode,
            },
            None => EmbeddingWeights::Dense(weight),
        })
    }

    /// Loads a stacked `MoE` expert projection (`SwitchLinear`, trellis `oQh` v2, quantized, or dense).
    pub fn take_switch_linear(
        &mut self,
        prefix: &str,
        quant_map: &QuantizationMap,
    ) -> Result<SwitchLinearWeights, ModelError> {
        if self.contains(&format!("{prefix}.tq_words")) {
            return self.take_oqh_v2_switch_linear(prefix);
        }
        let (weight, q) = self.take_optional_quant(prefix, quant_map)?;
        Ok(match q {
            Some((scales, biases, spec)) => SwitchLinearWeights::Quantized {
                weight,
                scales,
                biases,
                bits: i32::from(spec.bits),
                group_size: i32::from(spec.group_size),
                mode: spec.mode,
            },
            None => SwitchLinearWeights::Dense(weight),
        })
    }

    fn take_oqh_v2_switch_linear(
        &mut self,
        prefix: &str,
    ) -> Result<SwitchLinearWeights, ModelError> {
        let words_key = format!("{prefix}.tq_words");
        let rscale_key = format!("{prefix}.tq_rscale");
        let isign_key = format!("{prefix}.tq_isign");
        let osign_key = format!("{prefix}.tq_osign");
        self.require_safetensors_dtype(&words_key, "U32")?;
        self.require_safetensors_dtype(&rscale_key, "F32")?;
        self.require_safetensors_dtype(&isign_key, "U32")?;
        self.require_safetensors_dtype(&osign_key, "U32")?;
        let isign_digest = self.hash_safetensors_bytes(&isign_key)?;
        let words = self.take_tensor(&words_key)?;
        let rscale = self.take_tensor(&rscale_key)?;
        let isign = self.take_tensor(&isign_key)?;
        let osign = self.take_tensor(&osign_key)?;
        let declared = self.oqh.as_ref().and_then(|c| c.resolve(prefix));
        let spec = deduce_oqh_v2_spec(
            prefix,
            &words.shape(),
            &rscale.shape(),
            &isign.shape(),
            &osign.shape(),
            declared,
        )?;
        let num_experts = spec.num_experts.ok_or_else(|| {
            ModelError::InvalidShape(format!(
                "{prefix}: expected 3D MoE oQh v2 tensor, got 2D dense tensor"
            ))
        })?;
        Ok(SwitchLinearWeights::Trellis(Box::new(
            TrellisSwitchLinear {
                code: spec.code,
                num_experts,
                out_features: spec.out_features,
                in_features: spec.in_features,
                rot_in: spec.rot_in,
                rot_out: spec.rot_out,
                words,
                rscale,
                isign: Some(isign),
                osign: Some(osign),
                shared_isign: spec.shared_isign,
                isign_digest,
            },
        )))
    }

    /// Loads an unquantized stacked `MoE` expert tensor by exact key (e.g., `*.experts.gate_up_proj`).
    pub fn take_switch_linear_dense(
        &mut self,
        key: &str,
    ) -> Result<SwitchLinearWeights, ModelError> {
        Ok(SwitchLinearWeights::Dense(self.take_tensor(key)?))
    }

    /// Opens a quantized 2D table directly via zero-copy `mmap` without loading its weights
    /// into Metal GPU memory.
    pub fn open_mmap_quantized_table(
        &mut self,
        prefix: &str,
        quant_map: &QuantizationMap,
    ) -> Result<MmapQuantizedTable, ModelError> {
        let weight = self.open_mmap_view_2d(&format!("{prefix}.weight"))?;
        let scales = self.open_mmap_view_2d(&format!("{prefix}.scales"))?;
        let biases_key = format!("{prefix}.biases");
        let biases = if self.contains(&biases_key) {
            Some(self.open_mmap_view_2d(&biases_key)?)
        } else {
            None
        };
        let spec = resolve_or_default(quant_map, prefix);
        MmapQuantizedTable::new(weight, scales, biases, &spec)
    }

    fn open_mmap_shard_for_key(&mut self, key: &str) -> Result<&SafetensorsMmap, ModelError> {
        let shard_name = self
            .weight_map
            .get(key)
            .ok_or_else(|| ModelError::MissingWeight(key.to_owned()))?
            .clone();
        if !self.mmap_shards.contains_key(&shard_name) {
            let shard_path = self.model_dir.join(&shard_name);
            let mapped = SafetensorsMmap::open(&shard_path)?;
            self.mmap_shards.insert(shard_name.clone(), mapped);
        }
        self.mmap_shards
            .get(&shard_name)
            .ok_or_else(|| ModelError::MissingWeight(key.to_owned()))
    }

    fn require_safetensors_dtype(&mut self, key: &str, expected: &str) -> Result<(), ModelError> {
        let shard = self.open_mmap_shard_for_key(key)?;
        let meta = shard
            .meta(key)
            .ok_or_else(|| ModelError::MissingWeight(key.to_owned()))?;
        if meta.dtype_name != expected {
            return Err(ModelError::UnsupportedFormat(format!(
                "{key}: expected safetensors dtype {expected}, got {}",
                meta.dtype_name
            )));
        }
        Ok(())
    }

    fn hash_safetensors_bytes(&mut self, key: &str) -> Result<[u8; 32], ModelError> {
        let shard = self.open_mmap_shard_for_key(key)?;
        Ok(hash_sign_bytes_blake3(shard.tensor_bytes(key)?))
    }

    fn open_mmap_view_2d(&mut self, key: &str) -> Result<MmapTensor2D, ModelError> {
        self.open_mmap_shard_for_key(key)?.view_2d(key)
    }
}

fn load_optional_oqh_config(model_dir: &Path) -> Result<Option<OqhConfig>, ModelError> {
    let cfg_path = model_dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::ConfigIo {
        path: cfg_path,
        source,
    })?;
    let root: serde_json::Value = serde_json::from_str(&raw)?;
    OqhConfig::parse_from_root(&root)
}

fn resolve_or_default(quant_map: &QuantizationMap, prefix: &str) -> QuantizationSpec {
    quant_map
        .resolve(prefix)
        .cloned()
        .unwrap_or(QuantizationSpec {
            bits: 4,
            group_size: 64,
            mode: "affine".to_owned(),
        })
}

/// Linear projection supporting both full-precision and MLX quantized weights.
pub enum LinearWeights {
    /// Unquantized weight matrix `[out_features, in_features]`.
    Dense(Tensor),
    /// Quantized weight matrix with per-group `scales` and optional affine `biases`.
    Quantized {
        /// Packed quantized weights.
        weight: Tensor,
        /// Per-group scale factors.
        scales: Tensor,
        /// Optional affine zero-point biases.
        biases: Option<Tensor>,
        /// Bit-width per element.
        bits: i32,
        /// Quantization group size.
        group_size: i32,
        /// Quantization mode string.
        mode: String,
    },
    /// FITQ / `oQh` v2 trellis-coded projection.
    Trellis(Box<TrellisLinear>),
    /// FITQ `plain8` rotated unsigned-8-bit projection.
    Plain8(Box<Plain8Linear>),
    /// Heterogeneous row-concatenated linear projections (e.g. mixed-bit or mixed-group-size
    /// `oQ3e` / `oQ8e` / `oQh` layers where contiguous compatible groups are still fused).
    ConcatRows(Vec<Self>),
}

impl LinearWeights {
    /// Returns the number of output rows (`out_features`) of this linear projection.
    #[must_use]
    pub fn out_rows(&self) -> usize {
        match self {
            Self::Dense(w) | Self::Quantized { weight: w, .. } => {
                w.shape().first().copied().unwrap_or(0)
            }
            Self::Trellis(t) => t.out_features,
            Self::Plain8(p) => p.out_features,
            Self::ConcatRows(parts) => parts.iter().map(Self::out_rows).sum(),
        }
    }

    /// Returns the dense weight tensor if this linear layer is unquantized.
    #[must_use]
    pub const fn as_dense(&self) -> Option<&Tensor> {
        match self {
            Self::Dense(w) => Some(w),
            Self::Quantized { .. } | Self::Trellis(_) | Self::Plain8(_) | Self::ConcatRows(_) => {
                None
            }
        }
    }

    /// Returns `(weight, scales, biases, bits, group_size)` if affine-quantized with biases.
    #[must_use]
    pub fn as_quantized_affine(&self) -> Option<(&Tensor, &Tensor, &Tensor, i32, i32)> {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases: Some(b),
                bits,
                group_size,
                mode,
            } if mode == "affine" => Some((weight, scales, b, *bits, *group_size)),
            _ => None,
        }
    }

    /// Applies the linear projection to `x`.
    pub fn forward(&self, backend: &MlxBackend, x: &Tensor) -> Result<Tensor, ModelError> {
        match self {
            Self::Dense(w) => Ok(backend.linear_dense(x, w)?),
            Self::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                mode,
            } => {
                if let Some(b) = biases.as_ref()
                    && mode == "affine"
                    && let [1, seq_len, k] = x.shape().as_slice()
                    && *k > 0
                {
                    if *seq_len == 2
                        && k % 512 == 0
                        && *group_size == 64
                        && *bits == 6
                        && self.out_rows().is_multiple_of(8)
                    {
                        return Ok(backend.qmv_q6_l2(x, weight, scales, b)?);
                    }
                    if (3..=8).contains(seq_len)
                        && k % 256 == 0
                        && matches!(*bits, 2 | 3 | 4 | 5 | 6 | 8)
                        && matches!(*group_size, 32 | 64 | 128)
                    {
                        return Ok(backend.qmv_small_batch(
                            x,
                            weight,
                            scales,
                            b,
                            *group_size,
                            *bits,
                        )?);
                    }
                }
                let q = QuantArgs {
                    group_size: *group_size,
                    bits: *bits,
                    mode,
                };
                Ok(backend.quantized_matmul(x, weight, scales, biases.as_ref(), q)?)
            }
            Self::Trellis(t) => Ok(backend.fitq_trellis_linear(x, &t.as_backend_params())?),
            Self::Plain8(p) => Ok(backend.fitq_plain8_linear(x, &p.as_backend_params())?),
            Self::ConcatRows(parts) => {
                let mut outs = Vec::with_capacity(parts.len());
                for part in parts {
                    outs.push(part.forward(backend, x)?);
                }
                Ok(backend.concat_many(&outs, -1)?)
            }
        }
    }

    /// Applies the linear projection directly via MLX `quantized_matmul` (skipping the FP32
    /// `qmv_small_batch` parity path). Used by speculative draft proposals (`DFlash2`), whose
    /// output is always verified losslessly by the target model.
    pub fn forward_qmm(&self, backend: &MlxBackend, x: &Tensor) -> Result<Tensor, ModelError> {
        match self {
            Self::Dense(w) => Ok(backend.linear_dense(x, w)?),
            Self::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                mode,
            } => {
                let q = QuantArgs {
                    group_size: *group_size,
                    bits: *bits,
                    mode,
                };
                Ok(backend.quantized_matmul(x, weight, scales, biases.as_ref(), q)?)
            }
            Self::Trellis(t) => Ok(backend.fitq_trellis_linear(x, &t.as_backend_params())?),
            Self::Plain8(p) => Ok(backend.fitq_plain8_linear(x, &p.as_backend_params())?),
            Self::ConcatRows(parts) => {
                let mut outs = Vec::with_capacity(parts.len());
                for part in parts {
                    outs.push(part.forward_qmm(backend, x)?);
                }
                Ok(backend.concat_many(&outs, -1)?)
            }
        }
    }

    /// Collects distinct `(Linear/Plain8, code, rot_in, rot_out)` signatures for boot shader warmup.
    pub(crate) fn collect_trellis_signatures(&self, out: &mut Vec<TrellisWarmupSig>) {
        match self {
            Self::Trellis(t) => out.push(TrellisWarmupSig::Linear {
                code: t.code,
                rot_in: t.rot_in,
                rot_out: t.rot_out,
            }),
            Self::Plain8(p) => out.push(TrellisWarmupSig::Plain8 {
                rot_in: p.rot_in,
                rot_out: p.rot_out,
            }),
            Self::ConcatRows(parts) => {
                for part in parts {
                    part.collect_trellis_signatures(out);
                }
            }
            Self::Dense(_) | Self::Quantized { .. } => {}
        }
    }
}

/// Detects `mlx-lm` pre-sanitized Qwen4 checkpoints (`model.layers.*`, per-head PLE tables,
/// pre-fused `input_mix_weight_down`) where `1.0 + w` is already folded into the 8 zero-centered
/// RMSNorm tensors.
pub(crate) fn detect_pre_folded_norms(weight_map: &HashMap<String, String>) -> bool {
    let has_qwen4_hc = weight_map
        .keys()
        .any(|k| k.ends_with(".attn_hyper_connection.hc_norm.weight"));
    if !has_qwen4_hc {
        return false;
    }
    !weight_map.keys().any(|k| {
        k.starts_with("language_model.")
            || k.starts_with("model.language_model.")
            || k.contains(".ngram_embedding.shards.")
            || k.ends_with(".block_inject_weight.weight")
    })
}

/// Embedding table supporting both dense and MLX quantized checkpoints.
pub enum EmbeddingWeights {
    /// Unquantized embedding matrix `[vocab, dims]`.
    Dense(Tensor),
    /// Quantized embedding matrix dequantized row-wise on lookup.
    Quantized {
        /// Packed quantized rows.
        weight: Tensor,
        /// Per-group scales.
        scales: Tensor,
        /// Optional affine biases.
        biases: Option<Tensor>,
        /// Bit-width per element.
        bits: i32,
        /// Quantization group size.
        group_size: i32,
        /// Quantization mode string.
        mode: String,
    },
    /// FITQ `int8row` lookup table (`rscale[r] * (u8[r, c] - 128)`, §5.3).
    Int8Row {
        /// `U8` `[rows, cols]` table entries.
        q: Tensor,
        /// `F32` `[rows]` per-row scales.
        rscale: Tensor,
    },
    /// FITQ `packedrow` trellis lookup table (§5.6).
    PackedRow {
        /// FITQ trellis code type (`t2`..`t6`).
        code: TrellisCode,
        /// Number of rows.
        rows: usize,
        /// Embedding width (`cols % 32 == 0`).
        cols: usize,
        /// `U32` `[rows, row_words(cols, code)]` trellis stream words.
        words: Tensor,
        /// `F32` `[rows]` effective per-row scales (`scale * unit`).
        rscale: Tensor,
    },
}

impl EmbeddingWeights {
    /// Number of rows stored in this embedding table.
    #[must_use]
    pub fn row_count(&self) -> usize {
        match self {
            Self::Dense(w) | Self::Quantized { weight: w, .. } => {
                w.shape().first().copied().unwrap_or(0)
            }
            Self::Int8Row { q, .. } => q.shape().first().copied().unwrap_or(0),
            Self::PackedRow { rows, .. } => *rows,
        }
    }

    /// Looks up rows specified by integer `indices`.
    pub fn forward(&self, backend: &MlxBackend, indices: &Tensor) -> Result<Tensor, ModelError> {
        match self {
            Self::Dense(w) => Ok(backend.take_axis(w, indices, 0)?),
            Self::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                mode,
            } => Ok(backend.quantized_embedding(
                indices,
                weight,
                scales,
                biases.as_ref(),
                QuantArgs {
                    group_size: *group_size,
                    bits: *bits,
                    mode,
                },
            )?),
            Self::Int8Row { q, rscale } => Ok(backend.fitq_decode_int8row(q, rscale, indices)?),
            Self::PackedRow {
                code,
                cols,
                words,
                rscale,
                ..
            } => {
                Ok(backend.fitq_decode_packedrow(words, rscale, indices, *cols, code.code_id())?)
            }
        }
    }

    /// Looks up a single row via zero-copy `mx::slice` + `dequantize`, avoiding MLX's 50 MB
    /// command-buffer flush on large embedding tables during 1-token decode.
    pub fn forward_single(&self, backend: &MlxBackend, row_idx: i32) -> Result<Tensor, ModelError> {
        match self {
            Self::Dense(w) => {
                let cols = i32::try_from(w.shape().get(1).copied().unwrap_or(0))
                    .map_err(|_| ModelError::InvalidShape("embedding dim overflows i32".into()))?;
                Ok(backend.slice(w, &[row_idx, 0], &[row_idx + 1, cols])?)
            }
            Self::Quantized {
                weight,
                scales,
                biases,
                bits,
                group_size,
                mode,
            } => {
                let args = QuantArgs {
                    group_size: *group_size,
                    bits: *bits,
                    mode,
                };
                Ok(backend.quantized_embedding_single_row(
                    row_idx,
                    weight,
                    scales,
                    biases.as_ref(),
                    args,
                )?)
            }
            Self::Int8Row { q, rscale } => {
                let cols = i32::try_from(q.shape().get(1).copied().unwrap_or(0))
                    .map_err(|_| ModelError::InvalidShape("int8row cols overflow i32".into()))?;
                let q_row = backend.slice(q, &[row_idx, 0], &[row_idx + 1, cols])?;
                let rs_row = backend.slice(rscale, &[row_idx], &[row_idx + 1])?;
                let zero = backend.tensor_from_i32(&[0], &TensorShape::new(vec![1]))?;
                Ok(backend.fitq_decode_int8row(&q_row, &rs_row, &zero)?)
            }
            Self::PackedRow {
                code,
                cols,
                words,
                rscale,
                ..
            } => {
                let row_w = i32::try_from(words.shape().get(1).copied().unwrap_or(0))
                    .map_err(|_| ModelError::InvalidShape("packedrow words overflow i32".into()))?;
                let w_row = backend.slice(words, &[row_idx, 0], &[row_idx + 1, row_w])?;
                let rs_row = backend.slice(rscale, &[row_idx], &[row_idx + 1])?;
                let zero = backend.tensor_from_i32(&[0], &TensorShape::new(vec![1]))?;
                Ok(backend.fitq_decode_packedrow(&w_row, &rs_row, &zero, *cols, code.code_id())?)
            }
        }
    }

    /// Slices one quantized row `(w_row, s_row, b_row, group_size, bits, mode)` without
    /// dequantizing so multi-shard PLE lookups can batch all 16 rows into one `dequantize`.
    #[allow(clippy::type_complexity)]
    pub fn slice_quantized_row(
        &self,
        backend: &MlxBackend,
        row_idx: i32,
    ) -> Result<Option<(Tensor, Tensor, Option<Tensor>, i32, i32, &str)>, ModelError> {
        let Self::Quantized {
            weight,
            scales,
            biases,
            bits,
            group_size,
            mode,
        } = self
        else {
            return Ok(None);
        };
        let wc = i32::try_from(weight.shape().get(1).copied().unwrap_or(0))
            .map_err(|_| ModelError::InvalidShape("weight cols overflow i32".into()))?;
        let sc = i32::try_from(scales.shape().get(1).copied().unwrap_or(0))
            .map_err(|_| ModelError::InvalidShape("scales cols overflow i32".into()))?;
        let w_row = backend.slice(weight, &[row_idx, 0], &[row_idx + 1, wc])?;
        let s_row = backend.slice(scales, &[row_idx, 0], &[row_idx + 1, sc])?;
        let b_row = match biases {
            Some(b) => Some(backend.slice(b, &[row_idx, 0], &[row_idx + 1, sc])?),
            None => None,
        };
        Ok(Some((
            w_row,
            s_row,
            b_row,
            *group_size,
            *bits,
            mode.as_str(),
        )))
    }
}
