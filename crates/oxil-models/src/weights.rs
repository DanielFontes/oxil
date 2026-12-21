//! Sharded `.safetensors` loader and quantized / dense projection primitives.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use oxil_backend::{ComputeBackend, MlxBackend, QuantArgs, SafetensorsShard, Tensor, TensorShape};
use serde::Deserialize;

use crate::ModelError;
use crate::config::{QuantizationMap, QuantizationSpec};
use crate::fitq::loader::dir_has_fitq_file;
use crate::fitq::weights::hash_sign_bytes_blake3;
use crate::fitq::{
    FitqNames, FitqWeightSource, MmapFitqTable, OqhConfig, Plain8Linear, TrellisLinear,
    TrellisSwitchLinear, TrellisWarmupSig, deduce_oqh_v2_spec, validate_no_oqh_v1_keys,
};
use crate::mmap_file::{MmapTensor2D, SafetensorsMmap};
use crate::mmap_vq::MmapVqTable;
use crate::mmap_weights::MmapQuantizedTable;
pub use crate::weights_embed::EmbeddingWeights;
pub use crate::weights_fuse::SwitchLinearWeights;

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Lazy sharded `.safetensors` or single-file `.fitq` repository moving tensors into model layers.
pub struct WeightStore {
    model_dir: PathBuf,
    weight_map: HashMap<String, String>,
    shards: HashMap<String, SafetensorsShard>,
    mmap_shards: HashMap<String, SafetensorsMmap>,
    fitq: Option<FitqWeightSource>,
    backend: MlxBackend,
    norms_are_pre_folded: bool,
    native_f16: bool,
    oqh: Option<OqhConfig>,
}

impl WeightStore {
    /// Opens a checkpoint directory containing `model.safetensors.index.json`,
    /// a single `model.safetensors` file, or a single FITQ v1.0 `*.fitq` file.
    pub fn open(model_dir: &Path) -> Result<Self, ModelError> {
        let backend = MlxBackend::new()?;
        let (folder, is_fitq_file) = crate::split_fitq_file_path(model_dir);
        if is_fitq_file {
            return Self::open_fitq_inner(model_dir, folder, backend, false);
        }

        let index_path = model_dir.join("model.safetensors.index.json");
        let single_name = "model.safetensors".to_owned();
        let single_path = model_dir.join(&single_name);
        let has_safetensors = index_path.is_file() || single_path.is_file();
        let has_fitq = dir_has_fitq_file(model_dir);

        if has_safetensors && has_fitq {
            return Err(ModelError::UnsupportedFormat(format!(
                "hybrid checkpoint directory {} contains both .safetensors and .fitq weight files; remove one format",
                model_dir.display()
            )));
        }
        if !has_safetensors && has_fitq {
            return Self::open_fitq_inner(model_dir, model_dir, backend, false);
        }

        let oqh = load_optional_oqh_config(model_dir)?;
        if index_path.is_file() {
            let raw = fs::read_to_string(&index_path).map_err(|source| ModelError::ConfigIo {
                path: index_path.clone(),
                source,
            })?;
            let index: SafetensorsIndex = serde_json::from_str(&raw)?;
            validate_no_oqh_v1_keys(index.weight_map.keys().map(String::as_str))?;
            let norms_are_pre_folded = detect_pre_folded_norms(&index.weight_map);
            let mut store = Self {
                model_dir: model_dir.to_path_buf(),
                weight_map: index.weight_map,
                shards: HashMap::new(),
                mmap_shards: HashMap::new(),
                fitq: None,
                backend,
                norms_are_pre_folded,
                native_f16: false,
                oqh,
            };
            store.native_f16 = store.detect_native_f16();
            return Ok(store);
        }

        let shard = SafetensorsShard::load(&single_path)?;
        let mut weight_map = HashMap::new();
        for key in shard.keys() {
            weight_map.insert(key, single_name.clone());
        }
        validate_no_oqh_v1_keys(weight_map.keys().map(String::as_str))?;
        let norms_are_pre_folded = detect_pre_folded_norms(&weight_map);
        let mut shards = HashMap::new();
        shards.insert(single_name, shard);
        let mut store = Self {
            model_dir: model_dir.to_path_buf(),
            weight_map,
            shards,
            mmap_shards: HashMap::new(),
            fitq: None,
            backend,
            norms_are_pre_folded,
            native_f16: false,
            oqh,
        };
        store.native_f16 = store.detect_native_f16();
        Ok(store)
    }

    fn open_fitq_inner(
        path: &Path,
        folder: &Path,
        backend: MlxBackend,
        verify_hashes: bool,
    ) -> Result<Self, ModelError> {
        let fitq = FitqWeightSource::open(path, backend.clone(), verify_hashes)?;
        Ok(Self {
            model_dir: folder.to_path_buf(),
            weight_map: HashMap::new(),
            shards: HashMap::new(),
            mmap_shards: HashMap::new(),
            fitq: Some(fitq),
            backend,
            norms_are_pre_folded: false,
            native_f16: false,
            oqh: None,
        })
    }

    fn detect_native_f16(&mut self) -> bool {
        let probe_key = self
            .weight_map
            .keys()
            .find(|k| {
                k.ends_with(".hc_norm.weight")
                    || k.as_str() == "model.norm.weight"
                    || k.as_str() == "norm.weight"
                    || k.as_str() == "hidden_norm.weight"
            })
            .cloned();
        let Some(key) = probe_key else {
            return false;
        };
        self.open_mmap_shard_for_key(&key)
            .ok()
            .and_then(|s| s.meta(&key))
            .is_some_and(|m| m.dtype_name == "F16")
    }

    /// Returns `true` when backed by a native single-file FITQ v1.0 container.
    #[must_use]
    pub const fn is_fitq(&self) -> bool {
        self.fitq.is_some()
    }

    /// Returns the FITQ §4.2.3 `meta.names` map when backed by a native `.fitq` container.
    #[must_use]
    pub fn fitq_names(&self) -> Option<&FitqNames> {
        self.fitq.as_ref().map(FitqWeightSource::names)
    }

    /// Returns `true` if `key` exists in the checkpoint index.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        if let Some(ref fitq) = self.fitq {
            return fitq.contains(key);
        }
        self.weight_map.contains_key(key)
    }

    /// Returns `true` if a linear or switch-linear projection exists under `prefix`
    /// (standard `.weight`, `oQh` v2 `.tq_words`, or FITQ v1.0 `packed`/`plain8`/`exact`).
    #[must_use]
    pub fn has_linear(&self, prefix: &str) -> bool {
        if let Some(ref fitq) = self.fitq {
            return fitq.has_linear(prefix);
        }
        self.contains(&format!("{prefix}.weight")) || self.contains(&format!("{prefix}.tq_words"))
    }

    /// Returns `true` if `prefix` resolves to a FITQ `int8row` or `packedrow` table.
    #[must_use]
    pub fn is_fitq_mmap_table(&self, prefix: &str) -> bool {
        self.fitq
            .as_ref()
            .is_some_and(|fitq| fitq.is_mmap_table(prefix))
    }

    /// Returns `true` if FITQ §8.2 per-expert records `{experts_prefix}.0.{gate_up,down}` exist.
    #[must_use]
    pub fn has_fitq_routed_experts(&self, experts_prefix: &str) -> bool {
        self.fitq
            .as_ref()
            .is_some_and(|fitq| fitq.has_routed_experts(experts_prefix))
    }

    /// Loads per-expert FITQ §8.2 routed projections (`gate_up`, `down`).
    pub fn take_fitq_routed_experts(
        &mut self,
        experts_prefix: &str,
        num_experts: usize,
    ) -> Result<(SwitchLinearWeights, SwitchLinearWeights), ModelError> {
        let fitq = self
            .fitq
            .as_ref()
            .ok_or_else(|| ModelError::UnsupportedFormat("not a native FITQ checkpoint".into()))?;
        fitq.take_routed_experts(experts_prefix, num_experts)
    }

    /// Opens a zero-copy `pread` [`MmapFitqTable`] inside a native `.fitq` container.
    pub fn open_mmap_fitq_table(&mut self, prefix: &str) -> Result<MmapFitqTable, ModelError> {
        let fitq = self
            .fitq
            .as_ref()
            .ok_or_else(|| ModelError::UnsupportedFormat("not a native FITQ checkpoint".into()))?;
        fitq.open_mmap_table(prefix)
    }

    /// Loads the owning shard on demand and moves `key` out (zero copy).
    pub fn take_tensor(&mut self, key: &str) -> Result<Tensor, ModelError> {
        if let Some(ref fitq) = self.fitq {
            return fitq.take_tensor(key);
        }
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
        let scales = if spec.mode == "affine" && !self.native_f16 {
            self.backend.cast_bf16(&raw_scales)?
        } else {
            raw_scales
        };
        let biases_key = format!("{prefix}.biases");
        let biases = if self.contains(&biases_key) {
            let raw_b = self.take_tensor(&biases_key)?;
            Some(if spec.mode == "affine" && !self.native_f16 {
                self.backend.cast_bf16(&raw_b)?
            } else {
                raw_b
            })
        } else {
            None
        };
        Ok((weight, Some((scales, biases, spec))))
    }

    /// Loads either a FITQ v1.0, trellis (`oQh` v2), quantized, or dense linear projection under `prefix`.
    pub fn take_linear(
        &mut self,
        prefix: &str,
        quant_map: &QuantizationMap,
    ) -> Result<LinearWeights, ModelError> {
        if let Some(ref fitq) = self.fitq {
            return fitq.take_linear(prefix);
        }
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

    /// Loads a FITQ (`int8row`/`packedrow`), quantized, or dense embedding table under `prefix`.
    pub fn take_embedding(
        &mut self,
        prefix: &str,
        quant_map: &QuantizationMap,
    ) -> Result<EmbeddingWeights, ModelError> {
        if let Some(ref fitq) = self.fitq {
            return fitq.take_embedding(prefix);
        }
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
        if self.fitq.is_some() {
            return Err(ModelError::UnsupportedFormat(format!(
                "take_switch_linear('{prefix}') is not supported on native .fitq checkpoints; use take_fitq_routed_experts"
            )));
        }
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
        if self.fitq.is_some() {
            return Err(ModelError::UnsupportedFormat(format!(
                "take_switch_linear_dense('{key}') is not supported on native .fitq checkpoints; use take_fitq_routed_experts"
            )));
        }
        Ok(SwitchLinearWeights::Dense(self.take_tensor(key)?))
    }

    /// Opens a quantized 2D table directly via zero-copy `mmap` without loading its weights
    /// into Metal GPU memory.
    pub fn open_mmap_quantized_table(
        &mut self,
        prefix: &str,
        quant_map: &QuantizationMap,
    ) -> Result<MmapQuantizedTable, ModelError> {
        if self.fitq.is_some() {
            return Err(ModelError::UnsupportedFormat(format!(
                "open_mmap_quantized_table('{prefix}') is for .safetensors checkpoints; use open_mmap_fitq_table on .fitq"
            )));
        }
        let weight = self.open_mmap_view_2d(&format!("{prefix}.weight"))?;
        let scales = self.open_mmap_view_2d(&format!("{prefix}.scales"))?;
        let biases_key = format!("{prefix}.biases");
        let biases = if self.contains(&biases_key) {
            Some(self.open_mmap_view_2d(&biases_key)?)
        } else {
            None
        };
        let spec = resolve_or_default(quant_map, prefix);
        Ok(MmapQuantizedTable::new(weight, scales, biases, &spec)?
            .with_preserve_f16(self.native_f16))
    }

    /// Opens a zero-copy mmap Vector-Quantized (`VQ`) 2D embedding shard (`vq_codes`, `vq_codebook`).
    pub fn open_mmap_vq_table(&mut self, prefix: &str) -> Result<MmapVqTable, ModelError> {
        let codes = self.open_mmap_view_2d(&format!("{prefix}.vq_codes"))?;
        let sc_key = format!("{prefix}.vq_scales");
        let scales = self
            .contains(&sc_key)
            .then(|| self.open_mmap_view_2d(&sc_key))
            .transpose()?;
        let cb_key = format!("{prefix}.vq_codebook");
        let f16 = self.native_f16;
        let shard = self.open_mmap_shard_for_key(&cb_key)?;
        let shape = shard
            .meta(&cb_key)
            .ok_or_else(|| ModelError::MissingWeight(cb_key.clone()))?
            .shape
            .clone();
        MmapVqTable::from_raw_codebook(codes, scales, shard.tensor_bytes(&cb_key)?, &shape, f16)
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
                    && *seq_len == 2
                    && k % 512 == 0
                    && *group_size == 64
                    && *bits == 6
                    && self.out_rows().is_multiple_of(8)
                {
                    return Ok(backend.qmv_q6_l2(x, weight, scales, b)?);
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

    /// Registers backing GPU weight tensors into OXIL's detached `MTLResidencySet` heartbeat.
    pub(crate) fn register_resident(&self, backend: &MlxBackend) {
        match self {
            Self::Dense(w) => backend.register_resident_weight(w),
            Self::Quantized {
                weight,
                scales,
                biases,
                ..
            } => {
                backend.register_resident_weight(weight);
                backend.register_resident_weight(scales);
                if let Some(b) = biases.as_ref() {
                    backend.register_resident_weight(b);
                }
            }
            Self::Trellis(t) => {
                backend.register_resident_weight(&t.words);
                backend.register_resident_weight(&t.rscale);
            }
            Self::Plain8(p) => {
                backend.register_resident_weight(&p.q);
                backend.register_resident_weight(&p.rscale);
            }
            Self::ConcatRows(parts) => {
                for part in parts {
                    part.register_resident(backend);
                }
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

/// Detects `mlx-lm` pre-sanitized Qwen4 checkpoints (`model.layers.*`) with pre-folded RMSNorms.
pub(crate) fn detect_pre_folded_norms(weight_map: &HashMap<String, String>) -> bool {
    weight_map
        .keys()
        .any(|k| k.ends_with(".attn_hyper_connection.hc_norm.weight"))
        && !weight_map.keys().any(|k| {
            k.starts_with("language_model.")
                || k.starts_with("model.language_model.")
                || k.contains(".ngram_embedding.shards.")
                || k.ends_with(".block_inject_weight.weight")
        })
}
