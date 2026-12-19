//! Streaming sharded `oQh` format v2 `.safetensors` exporter (compatible with OXIL Direct Metal 4).
//!
//! Emits strictly contiguous, spec-compliant `.safetensors` shards (placing 16B-aligned tensors
//! first with 16B header padding so all trellis buffers stay 16B-aligned with zero inter-tensor gaps),
//! plus `model.safetensors.index.json` and the `config.json["omlx_oqh"]` v2 metadata block.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::ModelError;
use crate::fitq::code::{TrellisCode, f16_is_finite, f16_is_zero, f16_to_f32, repack_tile_words};
use crate::fitq::encode_matrix::EncodedPackedMatrix;

struct PendingTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn safetensors_dtype_size(dtype: &str) -> Option<usize> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Some(1),
        "U16" | "I16" | "F16" | "BF16" => Some(2),
        "U32" | "I32" | "F32" => Some(4),
        "U64" | "I64" | "F64" => Some(8),
        _ => None,
    }
}

/// Streaming sharded writer for `oQh` v2 `.safetensors` checkpoints (`Qwen4` & `Mistral 5`).
pub struct OqhV2ShardWriter {
    output_dir: PathBuf,
    max_shard_bytes: usize,
    pending: Vec<PendingTensor>,
    pending_bytes: usize,
    shard_records: Vec<(String, Vec<String>)>,
    seen_names: HashSet<String>,
    total_bytes: usize,
    oqh_tensors: BTreeMap<String, TrellisCode>,
}

impl OqhV2ShardWriter {
    /// Creates a new sharded `oQh` v2 writer targeting `output_dir`.
    pub fn new(output_dir: &Path, max_shard_bytes: usize) -> Result<Self, ModelError> {
        fs::create_dir_all(output_dir).map_err(|source| ModelError::ConfigIo {
            path: output_dir.to_path_buf(),
            source,
        })?;
        Ok(Self {
            output_dir: output_dir.to_path_buf(),
            max_shard_bytes: max_shard_bytes.max(64 * 1024 * 1024),
            pending: Vec::new(),
            pending_bytes: 0,
            shard_records: Vec::new(),
            seen_names: HashSet::new(),
            total_bytes: 0,
            oqh_tensors: BTreeMap::new(),
        })
    }

    /// Appends an arbitrary raw tensor (validating unique name and exact shape/dtype byte length).
    pub fn push_raw(
        &mut self,
        name: impl Into<String>,
        dtype: &'static str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) -> Result<(), ModelError> {
        let name = name.into();
        if self.seen_names.contains(&name) {
            return Err(ModelError::UnsupportedFormat(format!(
                "duplicate safetensors tensor {name:?}"
            )));
        }
        let elem_sz = safetensors_dtype_size(dtype).ok_or_else(|| {
            ModelError::UnsupportedFormat(format!(
                "{name}: unsupported safetensors dtype {dtype:?}"
            ))
        })?;
        let expected_bytes = shape
            .iter()
            .try_fold(elem_sz, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ModelError::InvalidShape(format!("{name}: shape byte overflow")))?;
        if bytes.len() != expected_bytes {
            return Err(ModelError::InvalidShape(format!(
                "{name}: expected {expected_bytes} bytes for {dtype} {shape:?}, got {}",
                bytes.len()
            )));
        }
        self.seen_names.insert(name.clone());
        self.pending_bytes = self
            .pending_bytes
            .checked_add(bytes.len())
            .ok_or_else(|| ModelError::InvalidShape("pending shard bytes overflow".into()))?;
        self.pending.push(PendingTensor {
            name,
            dtype,
            shape,
            bytes,
        });
        if self.pending_bytes >= self.max_shard_bytes {
            self.flush_shard()?;
        }
        Ok(())
    }

    /// Appends a 2D `oQh` v2 trellis linear projection (`N % 128 == 0`, `K % 128 == 0`, `rot_out = 128`).
    ///
    /// Automatically pre-repacks `streams` into Metal kernel tile-group layout (`repack_tile_words`)
    /// and converts `s_row_f16` into `F32` `tq_rscale = f16_to_f32(s_row) * unit`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_oqh_dense_2d(
        &mut self,
        prefix: &str,
        code: TrellisCode,
        n_rows: usize,
        k_cols: usize,
        rot_in: usize,
        isign_words: &[u32],
        encoded: &EncodedPackedMatrix,
    ) -> Result<(), ModelError> {
        if n_rows == 0 || k_cols == 0 || !n_rows.is_multiple_of(128) || !k_cols.is_multiple_of(128)
        {
            return Err(ModelError::InvalidShape(format!(
                "{prefix}: oQh v2 requires positive N={n_rows}, K={k_cols} divisible by 128"
            )));
        }
        if !matches!(rot_in, 128 | 256 | 512 | 1024 | 2048 | 4096) || !k_cols.is_multiple_of(rot_in)
        {
            return Err(ModelError::InvalidShape(format!(
                "{prefix}: invalid oQh v2 rot_in={rot_in} for K={k_cols}"
            )));
        }
        if !encoded.unit.is_finite() || encoded.unit <= 0.0 {
            return Err(ModelError::InvalidShape(format!(
                "{prefix}: invalid non-finite/non-positive unit"
            )));
        }
        if encoded.s_row_f16.len() != n_rows
            || encoded
                .s_row_f16
                .iter()
                .any(|&b| !f16_is_finite(b) || f16_is_zero(b))
        {
            return Err(ModelError::InvalidShape(format!(
                "{prefix}: s_row_f16 length/value mismatch for N={n_rows}"
            )));
        }
        if isign_words.len() != k_cols / 32 {
            return Err(ModelError::InvalidShape(format!(
                "{prefix}: isign_words len {} != K/32 ({})",
                isign_words.len(),
                k_cols / 32
            )));
        }
        let osign_words = encoded.out_signs.as_deref().ok_or_else(|| {
            ModelError::InvalidShape(format!("{prefix}: oQh v2 requires rot_out=128 out_signs"))
        })?;
        if osign_words.len() != n_rows / 32 {
            return Err(ModelError::InvalidShape(format!(
                "{prefix}: osign_words len {} != N/32 ({})",
                osign_words.len(),
                n_rows / 32
            )));
        }
        let repacked = repack_tile_words(&encoded.streams, n_rows, k_cols, code)?;
        let wcols = k_cols
            .checked_mul(code.tile_words())
            .map(|v| v / 256)
            .ok_or_else(|| ModelError::InvalidShape(format!("{prefix}: wcols overflow")))?;
        let words_bytes: Vec<u8> = repacked.iter().flat_map(|w| w.to_le_bytes()).collect();
        let rscale_bytes: Vec<u8> = if encoded.s_row_f32.is_empty() {
            encoded
                .s_row_f16
                .iter()
                .flat_map(|&bits| (f16_to_f32(bits) * encoded.unit).to_le_bytes())
                .collect()
        } else {
            if encoded.s_row_f32.len() != n_rows
                || encoded.s_row_f32.iter().any(|&s| {
                    let prod = s * encoded.unit;
                    !prod.is_finite() || prod <= 0.0
                })
            {
                return Err(ModelError::InvalidShape(format!(
                    "{prefix}: invalid s_row_f32 len/values for N={n_rows}"
                )));
            }
            encoded
                .s_row_f32
                .iter()
                .flat_map(|&s| (s * encoded.unit).to_le_bytes())
                .collect()
        };
        let isign_bytes: Vec<u8> = isign_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let osign_bytes: Vec<u8> = osign_words.iter().flat_map(|w| w.to_le_bytes()).collect();

        self.push_raw(
            format!("{prefix}.tq_words"),
            "U32",
            vec![n_rows, wcols],
            words_bytes,
        )?;
        self.push_raw(
            format!("{prefix}.tq_rscale"),
            "F32",
            vec![n_rows],
            rscale_bytes,
        )?;
        self.push_raw(
            format!("{prefix}.tq_isign"),
            "U32",
            vec![k_cols / rot_in, rot_in / 32],
            isign_bytes,
        )?;
        self.push_raw(
            format!("{prefix}.tq_osign"),
            "U32",
            vec![n_rows / 128, 4],
            osign_bytes,
        )?;
        self.oqh_tensors.insert(prefix.to_owned(), code);
        Ok(())
    }

    /// Appends a 3D stacked `oQh` v2 MoE tensor (`[E, N, K]` with `E >= 1`, `N, K % 128 == 0`,
    /// shared 2D `tq_isign`, and per-expert `tq_osign`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_oqh_moe_3d(
        &mut self,
        prefix: &str,
        code: TrellisCode,
        n_rows: usize,
        k_cols: usize,
        rot_in: usize,
        isign_words: &[u32],
        experts: &[EncodedPackedMatrix],
    ) -> Result<(), ModelError> {
        let num_experts = experts.len();
        if num_experts == 0
            || n_rows == 0
            || k_cols == 0
            || !n_rows.is_multiple_of(128)
            || !k_cols.is_multiple_of(128)
        {
            return Err(ModelError::InvalidShape(format!(
                "{prefix}: oQh v2 3D MoE requires E>=1 and positive N,K divisible by 128"
            )));
        }
        if !matches!(rot_in, 128 | 256 | 512 | 1024 | 2048 | 4096) || !k_cols.is_multiple_of(rot_in)
        {
            return Err(ModelError::InvalidShape(format!(
                "{prefix}: invalid oQh v2 rot_in={rot_in} for K={k_cols}"
            )));
        }
        if isign_words.len() != k_cols / 32 {
            return Err(ModelError::InvalidShape(format!(
                "{prefix}: isign_words len {} != K/32",
                isign_words.len()
            )));
        }
        let wcols = k_cols
            .checked_mul(code.tile_words())
            .map(|v| v / 256)
            .ok_or_else(|| ModelError::InvalidShape(format!("{prefix}: wcols overflow")))?;
        let mut words_bytes = Vec::with_capacity(num_experts * n_rows * wcols * 4);
        let mut rscale_bytes = Vec::with_capacity(num_experts * n_rows * 4);
        let mut osign_bytes = Vec::with_capacity(num_experts * (n_rows / 32) * 4);
        for (e, enc) in experts.iter().enumerate() {
            if !enc.unit.is_finite() || enc.unit <= 0.0 || enc.s_row_f16.len() != n_rows {
                return Err(ModelError::InvalidShape(format!(
                    "{prefix}[{e}]: invalid unit or s_row_f16 length"
                )));
            }
            if enc
                .s_row_f16
                .iter()
                .any(|&b| !f16_is_finite(b) || f16_is_zero(b))
            {
                return Err(ModelError::InvalidShape(format!(
                    "{prefix}[{e}]: non-finite or zero s_row_f16"
                )));
            }
            let osign = enc.out_signs.as_deref().ok_or_else(|| {
                ModelError::InvalidShape(format!("{prefix}[{e}]: missing rot_out=128 out_signs"))
            })?;
            if osign.len() != n_rows / 32 {
                return Err(ModelError::InvalidShape(format!(
                    "{prefix}[{e}]: osign length mismatch"
                )));
            }
            let repacked = repack_tile_words(&enc.streams, n_rows, k_cols, code)?;
            for w in repacked {
                words_bytes.extend_from_slice(&w.to_le_bytes());
            }
            if enc.s_row_f32.is_empty() {
                for &bits in &enc.s_row_f16 {
                    rscale_bytes.extend_from_slice(&(f16_to_f32(bits) * enc.unit).to_le_bytes());
                }
            } else {
                if enc.s_row_f32.len() != n_rows
                    || enc.s_row_f32.iter().any(|&s| {
                        let prod = s * enc.unit;
                        !prod.is_finite() || prod <= 0.0
                    })
                {
                    return Err(ModelError::InvalidShape(format!(
                        "{prefix}[{e}]: invalid s_row_f32 len/values for N={n_rows}"
                    )));
                }
                for &s in &enc.s_row_f32 {
                    rscale_bytes.extend_from_slice(&(s * enc.unit).to_le_bytes());
                }
            }
            for &w in osign {
                osign_bytes.extend_from_slice(&w.to_le_bytes());
            }
        }
        let isign_bytes: Vec<u8> = isign_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.push_raw(
            format!("{prefix}.tq_words"),
            "U32",
            vec![num_experts, n_rows, wcols],
            words_bytes,
        )?;
        self.push_raw(
            format!("{prefix}.tq_rscale"),
            "F32",
            vec![num_experts, n_rows],
            rscale_bytes,
        )?;
        self.push_raw(
            format!("{prefix}.tq_isign"),
            "U32",
            vec![k_cols / rot_in, rot_in / 32],
            isign_bytes,
        )?;
        self.push_raw(
            format!("{prefix}.tq_osign"),
            "U32",
            vec![num_experts, n_rows / 128, 4],
            osign_bytes,
        )?;
        self.oqh_tensors.insert(prefix.to_owned(), code);
        Ok(())
    }

    /// Forces flushing the current shard buffer (e.g. to isolate embeddings/MTP into a final shard).
    pub fn flush_shard(&mut self) -> Result<(), ModelError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        // Order 16B-multiple tensors first so every trellis/aligned tensor starts on a 16B boundary
        // while keeping data offsets strictly contiguous (0 inter-tensor gaps per safetensors spec).
        self.pending
            .sort_by_key(|t| usize::from(!t.bytes.len().is_multiple_of(16)));

        let idx = self.shard_records.len() + 1;
        let tmp_name = format!("tmp-shard-{idx:05}.safetensors");
        let path = self.output_dir.join(&tmp_name);

        let mut header = Map::new();
        let mut names = Vec::with_capacity(self.pending.len());
        let mut offset = 0usize;
        for t in &self.pending {
            let end = offset
                .checked_add(t.bytes.len())
                .ok_or_else(|| ModelError::InvalidShape("safetensors offset overflow".into()))?;
            header.insert(
                t.name.clone(),
                json!({
                    "dtype": t.dtype,
                    "shape": t.shape,
                    "data_offsets": [offset, end]
                }),
            );
            names.push(t.name.clone());
            offset = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&Value::Object(header))
            .map_err(|e| ModelError::UnsupportedFormat(format!("safetensors header: {e}")))?;
        while !(8 + hdr_bytes.len()).is_multiple_of(16) {
            hdr_bytes.push(b' ');
        }

        let mut file = File::create(&path).map_err(|source| ModelError::ConfigIo {
            path: path.clone(),
            source,
        })?;
        file.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .and_then(|()| file.write_all(&hdr_bytes))
            .map_err(|source| ModelError::ConfigIo {
                path: path.clone(),
                source,
            })?;
        for t in &self.pending {
            file.write_all(&t.bytes)
                .map_err(|source| ModelError::ConfigIo {
                    path: path.clone(),
                    source,
                })?;
        }
        file.sync_data().map_err(|source| ModelError::ConfigIo {
            path: path.clone(),
            source,
        })?;
        self.total_bytes = self
            .total_bytes
            .checked_add(8 + hdr_bytes.len() + offset)
            .ok_or_else(|| ModelError::InvalidShape("total safetensors bytes overflow".into()))?;
        self.shard_records.push((tmp_name, names));
        self.pending.clear();
        self.pending_bytes = 0;
        Ok(())
    }

    /// Returns the `config.json["omlx_oqh"]` v2 metadata JSON block for all written trellis tensors.
    #[must_use]
    pub fn build_omlx_oqh_config_block(&self) -> Value {
        let mut tensors = Map::new();
        for (prefix, code) in &self.oqh_tensors {
            tensors.insert(prefix.clone(), json!({ "code": code.as_str() }));
        }
        json!({
            "version": 2,
            "tensors": Value::Object(tensors),
        })
    }

    /// Flushes remaining tensors, renames shards to `model-0000i-of-0000N.safetensors`, writes
    /// `model.safetensors.index.json`, and returns `(shard_count, total_bytes, omlx_oqh_block)`.
    pub fn finish(mut self) -> Result<(usize, usize, Value), ModelError> {
        self.flush_shard()?;
        let n_shards = self.shard_records.len();
        let mut weight_map = BTreeMap::new();
        for (i, (tmp_name, names)) in self.shard_records.iter().enumerate() {
            let final_name = if n_shards == 1 {
                "model.safetensors".to_owned()
            } else {
                format!("model-{:05}-of-{:05}.safetensors", i + 1, n_shards)
            };
            fs::rename(
                self.output_dir.join(tmp_name),
                self.output_dir.join(&final_name),
            )
            .map_err(|source| ModelError::ConfigIo {
                path: self.output_dir.join(&final_name),
                source,
            })?;
            for name in names {
                weight_map.insert(name.clone(), final_name.clone());
            }
        }
        if n_shards > 1 {
            let idx = json!({
                "metadata": { "total_size": self.total_bytes },
                "weight_map": weight_map,
            });
            let idx_path = self.output_dir.join("model.safetensors.index.json");
            let idx_bytes = serde_json::to_vec_pretty(&idx)
                .map_err(|e| ModelError::UnsupportedFormat(format!("index json: {e}")))?;
            fs::write(&idx_path, idx_bytes).map_err(|source| ModelError::ConfigIo {
                path: idx_path,
                source,
            })?;
        }
        let block = self.build_omlx_oqh_config_block();
        Ok((n_shards, self.total_bytes, block))
    }
}
