//! Position-independent Pre-`RoPE` KV and raw QSA indexer storage (`HYPIC-Qwen4` Pillar C).
//!
//! Supports two archived representations:
//! - [`QsaCompressed::RopeSplitTq4`] (default for `--kv-quant tq4`): stores static `k_nope[64..256]`
//!   and `values[0..256]` directly in `Block-H64` `TQ4` (`87.5%` zero-copy `mmap` into live `TQ4`
//!   KV cache, `7.48 KB/tok` across 10 QSA layers -> `3.74 GB` for `500K` tokens) while keeping
//!   position-dependent `k_rope[0..64]` and `raw_index_keys` in group-32 INT8.
//! - [`QsaCompressed::Int8`] (`K8V8`, `12.24 KB/tok`): lossless-grade group-32 INT8 (`42 dB` SNR)
//!   used when recording for full-precision `--kv-quant bf16` runs.

use oxil_backend::{MlxBackend, QuantizedInt8, Tensor, Tq4Tensor};

use crate::KvError;

/// `K8V8` group-32 INT8 archived QSA payload (`12.24 KB/tok` across 10 layers).
#[derive(Clone)]
pub struct CompressedQsaPayload {
    /// Post-`k_norm`, pre-`RoPE` keys `[1, n_kv, L, head_dim]` in group-32 INT8.
    pub pre_rope_k_int8: QuantizedInt8,
    /// Values `[1, n_kv, L, head_dim]` in group-32 INT8.
    pub values_int8: QuantizedInt8,
    /// Unpooled pre-`RoPE` QSA indexer keys `[1, L, indexer_head_dim]` in group-32 INT8.
    pub raw_index_keys_int8: QuantizedInt8,
    /// Rotary dimension (`64`).
    pub rotary_dim: usize,
}

/// RoPE-split `TQ4` archived QSA payload (`7.48 KB/tok`, `87.5%` zero-copy into live `TQ4` KV).
#[derive(Clone)]
pub struct RopeSplitTq4Payload {
    /// Position-dependent pre-`RoPE` key head slice `[1, n_kv, L, rotary_dim]` in group-32 INT8.
    pub k_rope_int8: QuantizedInt8,
    /// Position-independent `k_nope[rotary_dim..head_dim]` in `Block-H64` TQ4 (`block_offset=1`).
    pub k_nope_tq4: Tq4Tensor,
    /// Values `[1, n_kv, L, head_dim]` in `Block-H64` TQ4 (`block_offset=0`, 100% zero-copy).
    pub values_tq4: Tq4Tensor,
    /// Unpooled pre-`RoPE` QSA indexer keys `[1, L, indexer_head_dim]` in group-32 INT8.
    pub raw_index_keys_int8: QuantizedInt8,
    /// Rotary dimension (`64`).
    pub rotary_dim: usize,
}

/// Archived compressed representation attached to a [`QsaLayerChunk`].
#[derive(Clone)]
pub enum QsaCompressed {
    /// `K8V8` group-32 INT8 (`bf16` mode).
    Int8(CompressedQsaPayload),
    /// `RoPE-split TQ4` (`tq4` mode, `87.5%` zero-copy on stitch/resume).
    RopeSplitTq4(RopeSplitTq4Payload),
}

/// Position-independent KV and QSA indexer payloads for one full-attention layer of a chunk.
#[derive(Clone)]
pub struct QsaLayerChunk {
    /// Post-`k_norm`, pre-`RoPE` keys `[1, num_kv_heads, L, head_dim]` (placeholder when compressed).
    pub pre_rope_k: Tensor,
    /// Values `[1, num_kv_heads, L, head_dim]` (placeholder when compressed).
    pub values: Tensor,
    /// Unpooled pre-`RoPE` QSA indexer keys `[1, L, indexer_head_dim]`.
    pub raw_index_keys: Tensor,
    /// Optional archived compressed payload (`Some` when stored in `HypicStore`).
    pub compressed: Option<QsaCompressed>,
}

impl QsaLayerChunk {
    /// Compresses this BF16 capture into `K8V8` group-32 INT8 (`pre_rope_k`, `values`, `idx`).
    pub fn compress_int8(&self, backend: &MlxBackend, rotary_dim: usize) -> Result<Self, KvError> {
        let pre_rope_k_int8 = backend.quantize_per_row_int8(&self.pre_rope_k)?;
        let values_int8 = backend.quantize_per_row_int8(&self.values)?;
        let raw_index_keys_int8 = backend.quantize_per_row_int8(&self.raw_index_keys)?;
        let tiny = backend.zeros_f32(&[1])?;
        Ok(Self {
            pre_rope_k: tiny.clone(),
            values: tiny.clone(),
            raw_index_keys: tiny,
            compressed: Some(QsaCompressed::Int8(CompressedQsaPayload {
                pre_rope_k_int8,
                values_int8,
                raw_index_keys_int8,
                rotary_dim,
            })),
        })
    }

    /// Compresses this BF16 capture into `RoPE-split TQ4` (`k_rope` INT8, `k_nope`+`V` TQ4).
    pub fn compress_rope_split_tq4(
        &self,
        backend: &MlxBackend,
        rotary_dim: usize,
    ) -> Result<Self, KvError> {
        self.compress_rope_split_tq4_with_v(backend, rotary_dim, None)
    }

    /// Compresses into `RoPE-split TQ4`, reusing `prepacked_v` when live `TQ4` attention
    /// already packed `values` (eliminates duplicate `tq4_pack(values, 0)` on cold recording).
    pub fn compress_rope_split_tq4_with_v(
        &self,
        backend: &MlxBackend,
        rotary_dim: usize,
        prepacked_v: Option<&Tq4Tensor>,
    ) -> Result<Self, KvError> {
        let k_shape = self.pre_rope_k.shape();
        let b = to_i32(k_shape.first().copied().unwrap_or(1))?;
        let n_kv = to_i32(k_shape.get(1).copied().unwrap_or(1))?;
        let seq = to_i32(k_shape.get(2).copied().unwrap_or(1))?;
        let d = to_i32(k_shape.get(3).copied().unwrap_or(256))?;
        let rd = to_i32(rotary_dim)?;
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(64) || rd >= d {
            return self.compress_int8(backend, rotary_dim);
        }
        let rotary_k = backend.slice(&self.pre_rope_k, &[0, 0, 0, 0], &[b, n_kv, seq, rd])?;
        let static_k = backend.slice(&self.pre_rope_k, &[0, 0, 0, rd], &[b, n_kv, seq, d])?;
        let k_rope_int8 = backend.quantize_per_row_int8(&rotary_k)?;
        let k_nope_tq4 = backend.tq4_pack(&static_k, rd / 64)?;
        let values_tq4 = match prepacked_v {
            Some(v) => v.clone(),
            None => backend.tq4_pack(&self.values, 0)?,
        };
        let raw_index_keys_int8 = backend.quantize_per_row_int8(&self.raw_index_keys)?;
        let tiny = backend.zeros_f32(&[1])?;
        Ok(Self {
            pre_rope_k: tiny.clone(),
            values: tiny.clone(),
            raw_index_keys: tiny,
            compressed: Some(QsaCompressed::RopeSplitTq4(RopeSplitTq4Payload {
                k_rope_int8,
                k_nope_tq4,
                values_tq4,
                raw_index_keys_int8,
                rotary_dim,
            })),
        })
    }

    /// Reconstructs BF16 `(pre_rope_k, values, raw_index_keys)` (for BF16 live cache or drift probing).
    pub fn materialize_bf16(
        &self,
        backend: &MlxBackend,
    ) -> Result<(Tensor, Tensor, Tensor), KvError> {
        match self.compressed.as_ref() {
            Some(QsaCompressed::RopeSplitTq4(r)) => {
                let rotary_k =
                    backend.cast_bf16(&backend.dequantize_per_row_int8(&r.k_rope_int8)?)?;
                let blk_off = to_i32(r.rotary_dim / 64)?;
                let static_k = backend.tq4_unpack(&r.k_nope_tq4, blk_off, true)?;
                let pre_rope_k = backend.concat2(&rotary_k, &static_k, 3)?;
                let values = backend.tq4_unpack(&r.values_tq4, 0, true)?;
                let raw_idx =
                    backend.cast_bf16(&backend.dequantize_per_row_int8(&r.raw_index_keys_int8)?)?;
                Ok((pre_rope_k, values, raw_idx))
            }
            Some(QsaCompressed::Int8(c)) => {
                let pre_rope_k =
                    backend.cast_bf16(&backend.dequantize_per_row_int8(&c.pre_rope_k_int8)?)?;
                let values =
                    backend.cast_bf16(&backend.dequantize_per_row_int8(&c.values_int8)?)?;
                let raw_idx =
                    backend.cast_bf16(&backend.dequantize_per_row_int8(&c.raw_index_keys_int8)?)?;
                Ok((pre_rope_k, values, raw_idx))
            }
            None => Ok((
                self.pre_rope_k.clone(),
                self.values.clone(),
                self.raw_index_keys.clone(),
            )),
        }
    }

    /// Re-rotates `K` to `offset` and packs `(K_rot, V)` into live `Block-H64` TQ4 KV cache
    /// (`87.5%` zero-copy directly from `mmap` when stored as [`QsaCompressed::RopeSplitTq4`]).
    pub fn stitch_to_tq4(
        &self,
        backend: &MlxBackend,
        offset: usize,
        rope_theta: f32,
    ) -> Result<(Tq4Tensor, Tq4Tensor, Tensor), KvError> {
        let off = to_i32(offset)?;
        if let Some(QsaCompressed::RopeSplitTq4(r)) = self.compressed.as_ref() {
            let k_tq4 = if r.rotary_dim == 64
                && r.k_nope_tq4.codes.shape().get(3).copied() == Some(96)
            {
                backend.tq4_rerotate_assemble(
                    &r.k_rope_int8.data,
                    &r.k_rope_int8.scales,
                    &r.k_nope_tq4,
                    off,
                    rope_theta,
                )?
            } else {
                let k_rope =
                    backend.cast_bf16(&backend.dequantize_per_row_int8(&r.k_rope_int8)?)?;
                let k_rope_rot = backend.rope(&k_rope, to_i32(r.rotary_dim)?, rope_theta, off)?;
                let k_rope_tq4 = backend.tq4_pack(&k_rope_rot, 0)?;
                Tq4Tensor {
                    codes: backend.concat2(&k_rope_tq4.codes, &r.k_nope_tq4.codes, 3)?,
                    scales: backend.concat2(&k_rope_tq4.scales, &r.k_nope_tq4.scales, 3)?,
                }
            };
            let raw_idx =
                backend.cast_bf16(&backend.dequantize_per_row_int8(&r.raw_index_keys_int8)?)?;
            return Ok((k_tq4, r.values_tq4.clone(), raw_idx));
        }
        let rotary_dim = match self.compressed.as_ref() {
            Some(QsaCompressed::Int8(c)) => c.rotary_dim,
            Some(QsaCompressed::RopeSplitTq4(r)) => r.rotary_dim,
            None => 64,
        };
        let (pre_rope_k, values, raw_idx) = self.materialize_bf16(backend)?;
        let k_rot = backend.rope(&pre_rope_k, to_i32(rotary_dim)?, rope_theta, off)?;
        let k_tq4 = backend.tq4_pack(&k_rot, 0)?;
        let v_tq4 = backend.tq4_pack(&values, 0)?;
        Ok((k_tq4, v_tq4, raw_idx))
    }

    /// Returns total device byte footprint of this layer chunk.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        match self.compressed.as_ref() {
            Some(QsaCompressed::RopeSplitTq4(r)) => {
                r.k_rope_int8.nbytes()
                    + r.k_nope_tq4.nbytes()
                    + r.values_tq4.nbytes()
                    + r.raw_index_keys_int8.nbytes()
            }
            Some(QsaCompressed::Int8(c)) => {
                c.pre_rope_k_int8.nbytes() + c.values_int8.nbytes() + c.raw_index_keys_int8.nbytes()
            }
            None => {
                self.pre_rope_k.nbytes().as_bytes()
                    + self.values.nbytes().as_bytes()
                    + self.raw_index_keys.nbytes().as_bytes()
            }
        }
    }
}

/// Position-independent Pre-`RoPE` KV snapshot across all QSA full-attention layers of a chunk.
#[derive(Clone)]
pub struct PreRopeChunk {
    /// Number of tokens in this chunk.
    pub token_len: usize,
    /// One [`QsaLayerChunk`] per full-attention layer in model order (10 layers on Qwen4-35B).
    pub layers: Vec<QsaLayerChunk>,
}

impl PreRopeChunk {
    /// Returns total device memory footprint of this chunk's QSA tensors in bytes.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        self.layers.iter().map(QsaLayerChunk::nbytes).sum()
    }
}

fn to_i32(v: usize) -> Result<i32, KvError> {
    i32::try_from(v).map_err(|_| KvError::InvalidRange(format!("index {v} overflows i32")))
}
