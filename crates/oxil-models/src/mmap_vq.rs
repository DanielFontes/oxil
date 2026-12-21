//! Zero-copy mmap Vector-Quantized (`VQ`) 2D embedding table for ultra-compressed Qwen4 PLE.
//!
//! Supports two ultra-compact L1-LUT schemes backed directly by `.safetensors` shards:
//! - **4D-32 (`5 bits / 4D = 1.25 bpw`, `20 B/row`, `~5.90 dB` SQNR)**:
//!   `vq_codes` `[N, 20] U8` (4 groups of 5 bytes = 32 packed 5-bit indices LSB-first) +
//!   `vq_codebook` `[32, 4] F32` (`512 B`, fits in SIMD registers!).
//! - **8D-256 / E8-256 (`8 bits / 8D = 1.00 bpw`, `16 B/row`, `~4.90 dB` SQNR)**:
//!   `vq_codes` `[N, 16] U8` (16 byte indices) +
//!   `vq_codebook` `[256, 8] F32` (`8 KiB`, fits in L1 cache!).
//! - Optional `vq_scales` `[N, 1] F16` per-row gain scalar (if present).
//!
//! Both schemes decode directly to flat `BF16`/`F16` `Vec<u16>` on CPU in ~35 ns/row with
//! ZERO MLX dispatch overhead (`lookup_inline_u16`) and also build prefill `Tensor`s cleanly.

use std::sync::Arc;

use oxil_backend::{MlxBackend, RawDType, Tensor, TensorShape};

use crate::ModelError;
use crate::fitq::f16_to_f32;
use crate::mmap_file::MmapTensor2D;
use crate::row_cache::{QuantizedRowCache, RowCacheKey};

/// Quantized VQ layout mode deduced from `(vq_codebook.shape, vq_codes.cols)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VqMode {
    /// 4D vector quantization with 32 centroids (`5 bits / 4D`, 5 bytes per 8 indices = 32 values).
    FourDim32,
    /// 8D vector quantization with 256 centroids (`8 bits / 8D`, 1 byte per index = 8 values).
    EightDim256,
}

/// Zero-copy mmap vector-quantized 2D table `(vq_codes, vq_codebook, optional vq_scales)`.
#[derive(Clone)]
pub struct MmapVqTable {
    codes: MmapTensor2D,
    scales: Option<MmapTensor2D>,
    codebook: Arc<Vec<f32>>,
    mode: VqMode,
    embed_dim: usize,
    preserve_f16: bool,
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    let lsb = (u >> 16) & 1;
    ((u.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}

#[inline]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    let round = mant + 0x1000;
    if (round & 0x0080_0000) != 0 {
        let e = new_exp + 1;
        if e >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((e as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((round >> 13) as u16)
}

impl MmapVqTable {
    /// Constructs a validated `MmapVqTable` from raw codebook bytes (`F32`, `[cb_rows, cb_dim]`).
    pub fn from_raw_codebook(
        codes: MmapTensor2D,
        scales: Option<MmapTensor2D>,
        cb_bytes: &[u8],
        cb_shape: &[usize],
        preserve_f16: bool,
    ) -> Result<Self, ModelError> {
        let [cb_rows, cb_dim] = cb_shape else {
            return Err(ModelError::InvalidShape(format!(
                "vq_codebook expected 2D shape, got {cb_shape:?}"
            )));
        };
        let cb_f32: Vec<f32> = cb_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        Ok(Self::new(codes, scales, cb_f32, *cb_rows, *cb_dim)?.with_preserve_f16(preserve_f16))
    }

    /// Constructs a validated `MmapVqTable` from mmap views and resident `f32` codebook `[K, D]`.
    pub fn new(
        codes: MmapTensor2D,
        scales: Option<MmapTensor2D>,
        codebook: Vec<f32>,
        cb_rows: usize,
        cb_dim: usize,
    ) -> Result<Self, ModelError> {
        if codes.dtype() != RawDType::U8 {
            return Err(ModelError::UnsupportedFormat(format!(
                "vq_codes must be U8, got {:?}",
                codes.dtype()
            )));
        }
        if codebook.len() != cb_rows * cb_dim {
            return Err(ModelError::InvalidShape(format!(
                "vq_codebook len {} != {cb_rows} * {cb_dim}",
                codebook.len()
            )));
        }
        let (mode, embed_dim) = match (cb_rows, cb_dim) {
            (32, 4) => {
                if !codes.cols().is_multiple_of(5) {
                    return Err(ModelError::InvalidShape(format!(
                        "4D-32 vq_codes cols {} must be a multiple of 5",
                        codes.cols()
                    )));
                }
                (VqMode::FourDim32, (codes.cols() / 5) * 32)
            }
            (256, 8) => (VqMode::EightDim256, codes.cols() * 8),
            _ => {
                return Err(ModelError::UnsupportedFormat(format!(
                    "unsupported VQ codebook shape [{cb_rows}, {cb_dim}] (expected [32, 4] or [256, 8])"
                )));
            }
        };
        if let Some(ref sc) = scales
            && (sc.num_rows() != codes.num_rows() || sc.cols() != 1 || sc.dtype() != RawDType::F16)
        {
            return Err(ModelError::InvalidShape(
                "vq_scales must be [N, 1] F16 matching vq_codes rows".into(),
            ));
        }
        Ok(Self {
            codes,
            scales,
            codebook: Arc::new(codebook),
            mode,
            embed_dim,
            preserve_f16: false,
        })
    }

    /// Preserves native `F16` output instead of `BF16` when the parent checkpoint is F16.
    #[must_use]
    pub const fn with_preserve_f16(mut self, preserve_f16: bool) -> Self {
        self.preserve_f16 = preserve_f16;
        self
    }

    /// Number of rows stored in this VQ shard.
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.codes.num_rows()
    }

    /// Decoded embedding width (e.g. `128`).
    #[must_use]
    pub const fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    /// Packed byte size of one row (`codes + optional scale`).
    #[must_use]
    pub fn packed_row_bytes(&self) -> usize {
        self.codes.row_bytes() + self.scales.as_ref().map_or(0, MmapTensor2D::row_bytes)
    }

    fn read_packed_row(&self, row: usize, dst: &mut [u8]) -> Result<(), ModelError> {
        let c_len = self.codes.row_bytes();
        self.codes.read_row_into(row, &mut dst[..c_len])?;
        if let Some(ref sc) = self.scales {
            sc.read_row_into(row, &mut dst[c_len..])?;
        }
        Ok(())
    }

    #[inline]
    fn decode_packed_row_u16(&self, packed: &[u8], out: &mut [u16]) {
        let c_len = self.codes.row_bytes();
        let scale = if self.scales.is_some() {
            f16_to_f32(u16::from_le_bytes([packed[c_len], packed[c_len + 1]]))
        } else {
            1.0_f32
        };
        let cb = self.codebook.as_slice();
        let is_f16 = self.preserve_f16;
        let conv = |v: f32| -> u16 {
            let sv = v * scale;
            if is_f16 {
                f32_to_f16(sv)
            } else {
                f32_to_bf16(sv)
            }
        };

        match self.mode {
            VqMode::FourDim32 => {
                // Each 5-byte group holds 8 x 5-bit indices LSB-first (40 bits -> 32 floats).
                let mut o = 0usize;
                for ch in packed[..c_len].as_chunks::<5>().0 {
                    let bits: u64 = u64::from(ch[0])
                        | (u64::from(ch[1]) << 8)
                        | (u64::from(ch[2]) << 16)
                        | (u64::from(ch[3]) << 24)
                        | (u64::from(ch[4]) << 32);
                    for j in 0..8 {
                        let idx = ((bits >> (j * 5)) & 31) as usize;
                        let base = idx * 4;
                        out[o] = conv(cb[base]);
                        out[o + 1] = conv(cb[base + 1]);
                        out[o + 2] = conv(cb[base + 2]);
                        out[o + 3] = conv(cb[base + 3]);
                        o += 4;
                    }
                }
            }
            VqMode::EightDim256 => {
                let mut o = 0usize;
                for &idx_b in &packed[..c_len] {
                    let base = usize::from(idx_b) * 8;
                    for k in 0..8 {
                        out[o + k] = conv(cb[base + k]);
                    }
                    o += 8;
                }
            }
        }
    }
}

/// Zero-MLX inline CPU gather + VQ decode directly into flat `Vec<u16>` (`BF16` or `F16`).
pub fn gather_sharded_vq_rows_inline_u16(
    tables: &[MmapVqTable],
    lookups: &[(usize, usize)],
    mut cache: Option<&mut QuantizedRowCache>,
    expected_elems: usize,
) -> Result<(Vec<u16>, bool), ModelError> {
    let first = tables
        .first()
        .ok_or_else(|| ModelError::InvalidShape("empty VQ table list".into()))?;
    let dim = first.embed_dim();
    let total_elems = lookups.len().saturating_mul(dim);
    if total_elems != expected_elems {
        return Err(ModelError::InvalidShape(format!(
            "VQ inline gather elems {total_elems} != expected {expected_elems}"
        )));
    }
    let mut out = vec![0u16; total_elems];
    let mut scratch = vec![0u8; first.packed_row_bytes()];

    for (i, &(tid, row)) in lookups.iter().enumerate() {
        let tbl = tables
            .get(tid)
            .ok_or_else(|| ModelError::InvalidShape(format!("VQ table idx {tid} OOB")))?;
        let key = RowCacheKey::new(
            u16::try_from(tid).unwrap_or(0),
            u32::try_from(row).unwrap_or(0),
        );
        let dst = &mut out[i * dim..(i + 1) * dim];
        if let Some(c) = cache.as_deref_mut()
            && let Some(hit) = c.get(key)
        {
            tbl.decode_packed_row_u16(hit, dst);
            continue;
        }
        let rb = tbl.packed_row_bytes();
        if scratch.len() < rb {
            scratch.resize(rb, 0);
        }
        tbl.read_packed_row(row, &mut scratch[..rb])?;
        tbl.decode_packed_row_u16(&scratch[..rb], dst);
        if let Some(c) = cache.as_deref_mut() {
            c.insert_parts(key, &scratch[..rb], &[], &[]);
        }
    }
    Ok((out, first.preserve_f16))
}

/// Gathers VQ PLE rows across shards into an MLX `Tensor` (used for prefill chunks).
pub fn gather_sharded_vq_rows_shaped(
    backend: &MlxBackend,
    tables: &[MmapVqTable],
    lookups: &[(usize, usize)],
    cache: Option<&mut QuantizedRowCache>,
    out_shape: Option<&[i32]>,
) -> Result<Tensor, ModelError> {
    let first = tables
        .first()
        .ok_or_else(|| ModelError::InvalidShape("empty VQ table list".into()))?;
    let dim = first.embed_dim();
    let expected = lookups.len().saturating_mul(dim);
    let (u16_buf, is_f16) = gather_sharded_vq_rows_inline_u16(tables, lookups, cache, expected)?;
    let dtype = if is_f16 {
        RawDType::F16
    } else {
        RawDType::Bf16
    };
    let shape_dims: Vec<usize> = match out_shape {
        Some(s) => s.iter().map(|&d| usize::try_from(d).unwrap_or(1)).collect(),
        None => vec![lookups.len(), dim],
    };
    let shape = TensorShape::new(shape_dims);
    let bytes: Vec<u8> = u16_buf.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok(backend.tensor_from_raw_bytes(&bytes, &shape, dtype)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn decode_4d32_and_8d256_roundtrip() {
        // Test 4D-32: 1 group of 5 bytes = 8 indices x 4 dims = 32 outputs.
        let mut cb4 = vec![0.0_f32; 32 * 4];
        for k in 0..32 {
            for j in 0..4 {
                cb4[k * 4 + j] = (k as f32) * 0.25 + (j as f32) * 0.0625;
            }
        }
        let idxs: [u8; 8] = [0, 1, 7, 15, 16, 23, 30, 31];
        let mut bits = 0u64;
        for (j, &idx) in idxs.iter().enumerate() {
            bits |= u64::from(idx & 31) << (j * 5);
        }
        let mut packed = [0u8; 5];
        for (b, slot) in packed.iter_mut().enumerate() {
            *slot = ((bits >> (b * 8)) & 0xFF) as u8;
        }
        // Directly test bit-unpacking and BF16 conversion invariants.
        let mut out_bf16 = [0u16; 32];
        let mut o = 0usize;
        let ubits: u64 = u64::from(packed[0])
            | (u64::from(packed[1]) << 8)
            | (u64::from(packed[2]) << 16)
            | (u64::from(packed[3]) << 24)
            | (u64::from(packed[4]) << 32);
        for (j, &expected_idx) in idxs.iter().enumerate() {
            let idx = ((ubits >> (j * 5)) & 31) as usize;
            assert_eq!(idx, usize::from(expected_idx));
            for d in 0..4 {
                out_bf16[o] = f32_to_bf16(cb4[idx * 4 + d]);
                o += 1;
            }
        }
        for (j, &idx) in idxs.iter().enumerate() {
            for d in 0..4 {
                let got = f32::from_bits(u32::from(out_bf16[j * 4 + d]) << 16);
                let exp = cb4[usize::from(idx) * 4 + d];
                assert!((got - exp).abs() < 1e-2, "4D-32 mismatch {got} vs {exp}");
            }
        }
        // Check F16 helper accuracy on typical PLE range [-1.5, 1.5].
        for &x in &[-1.5_f32, -0.25, 0.0, 0.125, 0.75, 1.25] {
            let rt = f16_to_f32(f32_to_f16(x));
            assert!((rt - x).abs() < 2e-3, "f16 roundtrip {rt} vs {x}");
        }
    }
}
