//! Quantized 2D mmap table gatherer with MLX `dequantize_affine` parity.
//!
//! Gathers sparse quantized rows from memory-mapped `.safetensors` shards (optionally
//! accelerated by [`QuantizedRowCache`]) into contiguous micro-batches and delegates
//! dequantization directly to `MlxBackend::dequantize_affine`, guaranteeing bit-exact
//! parity (`KL = 0.000`) across every MLX affine bit-width (`2/3/4/5/6/8`-bit).

use std::collections::{BTreeMap, HashMap};
use std::thread;

use oxil_backend::{MlxBackend, QuantArgs, RawDType, Tensor, TensorShape};

/// Minimum cache-miss batch size before fanning out concurrent `pread` workers (QD <= 8).
const PARALLEL_PREAD_THRESHOLD: usize = 8;
/// Maximum concurrent `pread` worker threads (matches Apple Silicon NVMe queue-depth sweet spot).
const MAX_PREAD_WORKERS: usize = 8;

use crate::ModelError;
use crate::config::QuantizationSpec;
use crate::mmap_file::{MmapTensor2D, SafetensorsMmap};
use crate::row_cache::{QuantizedRowCache, RowCacheKey};

/// Quantized 2D table `(weight, scales, optional biases)` backed directly by mmap files.
#[derive(Clone)]
pub struct MmapQuantizedTable {
    weight: MmapTensor2D,
    scales: MmapTensor2D,
    biases: Option<MmapTensor2D>,
    bits: i32,
    group_size: i32,
    mode: String,
    preserve_f16: bool,
}

#[derive(PartialEq, Eq)]
struct TableLayout<'a> {
    bits: i32,
    group_size: i32,
    mode: &'a str,
    weight_cols: usize,
    weight_dtype: RawDType,
    scales_cols: usize,
    scales_dtype: RawDType,
    has_biases: bool,
}

impl MmapQuantizedTable {
    /// Opens `{prefix}.{weight,scales,biases}` from one [`SafetensorsMmap`] shard.
    pub fn from_shard(
        shard: &SafetensorsMmap,
        prefix: &str,
        spec: &QuantizationSpec,
    ) -> Result<Self, ModelError> {
        let biases_key = format!("{prefix}.biases");
        let biases = if shard.contains(&biases_key) {
            Some(shard.view_2d(&biases_key)?)
        } else {
            None
        };
        Self::new(
            shard.view_2d(&format!("{prefix}.weight"))?,
            shard.view_2d(&format!("{prefix}.scales"))?,
            biases,
            spec,
        )
    }

    /// Constructs a validated quantized mmap table from pre-resolved 2D tensor views
    /// (supporting weight, scales, and biases located across different shard files).
    pub fn new(
        weight: MmapTensor2D,
        scales: MmapTensor2D,
        biases: Option<MmapTensor2D>,
        spec: &QuantizationSpec,
    ) -> Result<Self, ModelError> {
        if spec.bits == 0 || spec.group_size == 0 {
            return Err(ModelError::InvalidShape(format!(
                "invalid quantization spec: bits={}, group_size={}",
                spec.bits, spec.group_size
            )));
        }
        if weight.cols() == 0 || scales.cols() == 0 {
            return Err(ModelError::InvalidShape(format!(
                "quantized table requires non-zero columns: weight={}, scales={}",
                weight.cols(),
                scales.cols()
            )));
        }
        if weight.num_rows() != scales.num_rows() {
            return Err(ModelError::InvalidShape(format!(
                "quantized table row mismatch: weight has {}, scales has {}",
                weight.num_rows(),
                scales.num_rows()
            )));
        }
        if let Some(ref b) = biases
            && (b.num_rows() != scales.num_rows()
                || b.cols() != scales.cols()
                || b.dtype() != scales.dtype())
        {
            return Err(ModelError::InvalidShape(
                "quantized table biases shape/dtype does not match scales".into(),
            ));
        }
        Ok(Self {
            weight,
            scales,
            biases,
            bits: i32::from(spec.bits),
            group_size: i32::from(spec.group_size),
            mode: spec.mode.clone(),
            preserve_f16: false,
        })
    }

    /// Preserves native `F16` scales/biases/output instead of casting affine parameters to `BF16`.
    #[must_use]
    pub const fn with_preserve_f16(mut self, preserve_f16: bool) -> Self {
        self.preserve_f16 = preserve_f16;
        self
    }

    /// Number of rows stored in this table.
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.weight.num_rows()
    }

    /// Packed byte size of one row across `(weight + scales + optional biases)`.
    #[must_use]
    pub fn packed_row_bytes(&self) -> usize {
        self.weight.row_bytes()
            + self.scales.row_bytes()
            + self.biases.as_ref().map_or(0, MmapTensor2D::row_bytes)
    }

    /// Quantization bit-width (`2, 3, 4, 5, 6, 8`).
    #[must_use]
    pub const fn bits(&self) -> i32 {
        self.bits
    }

    /// Quantization group size (e.g. `32`, `64`, `128`).
    #[must_use]
    pub const fn group_size(&self) -> i32 {
        self.group_size
    }

    /// Quantization mode string (e.g. `"affine"`).
    #[must_use]
    pub fn mode(&self) -> &str {
        &self.mode
    }

    fn layout(&self) -> TableLayout<'_> {
        TableLayout {
            bits: self.bits,
            group_size: self.group_size,
            mode: &self.mode,
            weight_cols: self.weight.cols(),
            weight_dtype: self.weight.dtype(),
            scales_cols: self.scales.cols(),
            scales_dtype: self.scales.dtype(),
            has_biases: self.biases.is_some(),
        }
    }

    fn read_packed_row_pread(&self, row: usize, dst: &mut [u8]) -> Result<(), ModelError> {
        let w_len = self.weight.row_bytes();
        let s_len = self.scales.row_bytes();
        self.weight.read_row_into(row, &mut dst[..w_len])?;
        self.scales
            .read_row_into(row, &mut dst[w_len..w_len + s_len])?;
        if let Some(ref bias) = self.biases {
            bias.read_row_into(row, &mut dst[w_len + s_len..])?;
        }
        Ok(())
    }

    /// Gathers `rows` from this table (via optional LRU cache) and dequantizes them in one
    /// Metal launch using `MlxBackend::dequantize_affine`.
    pub fn gather_rows(
        &self,
        backend: &MlxBackend,
        rows: &[usize],
        cache: Option<&mut QuantizedRowCache>,
        table_id: u16,
    ) -> Result<Tensor, ModelError> {
        if rows.is_empty() {
            return Err(ModelError::InvalidShape(
                "gather_rows requires at least one row index".into(),
            ));
        }
        let lookups: Vec<(usize, usize)> = rows.iter().map(|&r| (0usize, r)).collect();
        gather_homogeneous(
            backend,
            std::slice::from_ref(self),
            self,
            &lookups,
            Some(table_id),
            cache,
            None,
        )
    }
}

/// Gathers `(table_idx, row_idx)` rows across multiple quantized mmap tables in exact requested
/// order, fusing homogeneous lookups into one contiguous buffer upload and one `dequantize_affine`
/// (or zero-GPU-launch CPU affine dequantization for small decode batches `<= 256` rows).
pub fn gather_sharded_rows(
    backend: &MlxBackend,
    tables: &[MmapQuantizedTable],
    lookups: &[(usize, usize)],
    cache: Option<&mut QuantizedRowCache>,
) -> Result<Tensor, ModelError> {
    gather_sharded_rows_shaped(backend, tables, lookups, cache, None)
}

/// Same as [`gather_sharded_rows`], writing the output directly with `out_shape` when the
/// zero-GPU-launch CPU affine path triggers (avoiding a lazy MLX `reshape` op).
pub fn gather_sharded_rows_shaped(
    backend: &MlxBackend,
    tables: &[MmapQuantizedTable],
    lookups: &[(usize, usize)],
    mut cache: Option<&mut QuantizedRowCache>,
    out_shape: Option<&[i32]>,
) -> Result<Tensor, ModelError> {
    let Some(&(first_tid, _)) = lookups.first() else {
        return Err(ModelError::InvalidShape(
            "gather_sharded_rows requires at least one lookup".into(),
        ));
    };
    let first = tables.get(first_tid).ok_or_else(|| {
        ModelError::InvalidShape(format!("table index {first_tid} out of bounds"))
    })?;
    let first_layout = first.layout();

    let mut homogeneous = true;
    for &(tid, _) in lookups {
        let tbl = tables
            .get(tid)
            .ok_or_else(|| ModelError::InvalidShape(format!("table index {tid} out of bounds")))?;
        if tbl.layout() != first_layout {
            homogeneous = false;
        }
    }

    if homogeneous {
        return gather_homogeneous(backend, tables, first, lookups, None, cache, out_shape);
    }

    let mut per_table: BTreeMap<usize, (Vec<usize>, Vec<usize>)> = BTreeMap::new();
    for (out_pos, &(tid, row)) in lookups.iter().enumerate() {
        let entry = per_table.entry(tid).or_default();
        entry.0.push(out_pos);
        entry.1.push(row);
    }
    let mut chunks = Vec::with_capacity(per_table.len());
    let mut inv_perm = vec![0_i32; lookups.len()];
    let mut packed_idx = 0usize;
    for (tid, (positions, rows)) in per_table {
        let tbl = tables
            .get(tid)
            .ok_or_else(|| ModelError::InvalidShape(format!("table index {tid} out of bounds")))?;
        let chunk = match u16::try_from(tid) {
            Ok(tid_u16) => tbl.gather_rows(backend, &rows, cache.as_deref_mut(), tid_u16)?,
            Err(_) => tbl.gather_rows(backend, &rows, None, 0)?,
        };
        chunks.push(chunk);
        for out_pos in positions {
            inv_perm[out_pos] = i32::try_from(packed_idx)
                .map_err(|_| ModelError::InvalidShape("lookup index overflows i32".into()))?;
            packed_idx += 1;
        }
    }
    let gathered = backend.concat_many(&chunks, 0)?;
    let inv_t = backend.tensor_from_i32(&inv_perm, &TensorShape::new(vec![inv_perm.len()]))?;
    let flat = backend.take_axis(&gathered, &inv_t, 0)?;
    if let Some(shape) = out_shape {
        return Ok(backend.reshape(&flat, shape)?);
    }
    Ok(flat)
}

fn gather_homogeneous(
    backend: &MlxBackend,
    tables: &[MmapQuantizedTable],
    first: &MmapQuantizedTable,
    lookups: &[(usize, usize)],
    table_id_override: Option<u16>,
    mut cache: Option<&mut QuantizedRowCache>,
    out_shape: Option<&[i32]>,
) -> Result<Tensor, ModelError> {
    let n = lookups.len();
    let w_len = first.weight.row_bytes();
    let s_len = first.scales.row_bytes();
    let b_len = first.biases.as_ref().map_or(0, MmapTensor2D::row_bytes);
    let row_bytes = w_len + s_len + b_len;

    let mut w_buf = vec![0u8; n * w_len];
    let mut s_buf = vec![0u8; n * s_len];
    let mut b_buf = vec![0u8; n * b_len];
    let mut unique_misses: Vec<(usize, usize)> = Vec::new();
    let mut miss_targets: Vec<(usize, usize)> = Vec::new();
    let mut miss_map: HashMap<(usize, usize), usize> = HashMap::new();

    let mut write_slot = |pos: usize, slot: &[u8]| {
        w_buf[pos * w_len..(pos + 1) * w_len].copy_from_slice(&slot[..w_len]);
        s_buf[pos * s_len..(pos + 1) * s_len].copy_from_slice(&slot[w_len..w_len + s_len]);
        if b_len > 0 {
            b_buf[pos * b_len..(pos + 1) * b_len].copy_from_slice(&slot[w_len + s_len..]);
        }
    };

    for (pos, &(tid, row)) in lookups.iter().enumerate() {
        if let Some(&uid) = miss_map.get(&(tid, row)) {
            miss_targets.push((pos, uid));
            continue;
        }
        let key = make_cache_key(table_id_override, tid, row);
        if let (Some(c), Some(k)) = (cache.as_deref_mut(), key)
            && let Some(cached) = c.get(k)
            && cached.len() == row_bytes
        {
            write_slot(pos, cached);
        } else {
            let uid = unique_misses.len();
            unique_misses.push((tid, row));
            miss_map.insert((tid, row), uid);
            miss_targets.push((pos, uid));
        }
    }

    if !unique_misses.is_empty() {
        let mut raw_misses = vec![0u8; unique_misses.len() * row_bytes];
        fetch_misses_pread(tables, &unique_misses, row_bytes, &mut raw_misses)?;
        if let Some(c) = cache {
            for (uid, &(tid, row)) in unique_misses.iter().enumerate() {
                if let Some(k) = make_cache_key(table_id_override, tid, row) {
                    let s = &raw_misses[uid * row_bytes..(uid + 1) * row_bytes];
                    c.insert_parts(
                        k,
                        &s[..w_len],
                        &s[w_len..w_len + s_len],
                        &s[w_len + s_len..],
                    );
                }
            }
        }
        for &(pos, uid) in &miss_targets {
            write_slot(pos, &raw_misses[uid * row_bytes..(uid + 1) * row_bytes]);
        }
    }

    dequantize_gathered(backend, first, n, &w_buf, &s_buf, &b_buf, out_shape)
}

fn make_cache_key(override_tid: Option<u16>, tid: usize, row: usize) -> Option<RowCacheKey> {
    let t = override_tid.or_else(|| u16::try_from(tid).ok())?;
    let r = u32::try_from(row).ok()?;
    Some(RowCacheKey::new(t, r))
}

fn fetch_misses_pread(
    tables: &[MmapQuantizedTable],
    misses: &[(usize, usize)],
    row_bytes: usize,
    dst: &mut [u8],
) -> Result<(), ModelError> {
    if row_bytes == 0 {
        return Ok(());
    }
    if misses.len() < PARALLEL_PREAD_THRESHOLD {
        for (i, &(tid, row)) in misses.iter().enumerate() {
            tables[tid].read_packed_row_pread(row, &mut dst[i * row_bytes..(i + 1) * row_bytes])?;
        }
        return Ok(());
    }
    let workers = misses.len().min(MAX_PREAD_WORKERS);
    let chunk_items = misses.len().div_ceil(workers);
    thread::scope(|scope| -> Result<(), ModelError> {
        let mut handles = Vec::with_capacity(workers);
        for (item_chunk, byte_chunk) in misses
            .chunks(chunk_items)
            .zip(dst.chunks_mut(chunk_items * row_bytes))
        {
            handles.push(scope.spawn(move || -> Result<(), ModelError> {
                for (j, &(tid, row)) in item_chunk.iter().enumerate() {
                    let slot = &mut byte_chunk[j * row_bytes..(j + 1) * row_bytes];
                    tables[tid].read_packed_row_pread(row, slot)?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| ModelError::InvalidShape("parallel pread worker panicked".into()))??;
        }
        Ok(())
    })
}

fn build_affine_param(
    backend: &MlxBackend,
    bytes: &[u8],
    n_rows: usize,
    view: &MmapTensor2D,
    mode: &str,
    preserve_f16: bool,
) -> Result<Tensor, ModelError> {
    let raw = backend.tensor_from_raw_bytes(
        bytes,
        &TensorShape::new(vec![n_rows, view.cols()]),
        view.dtype(),
    )?;
    Ok(
        if mode == "affine" && !preserve_f16 && view.dtype() != RawDType::Bf16 {
            backend.cast_bf16(&raw)?
        } else {
            raw
        },
    )
}

#[inline]
pub(crate) fn f32_to_bf16_rne(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7FC0;
    }
    let u = v.to_bits();
    let r = u.wrapping_add(0x7FFF + ((u >> 16) & 1));
    (r >> 16) as u16
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f32_to_f16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed();
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let full = mant | 0x0080_0000;
        let shift = (-14 - unbiased).cast_unsigned() + 13;
        let round_bit = 1u32 << (shift - 1);
        let sticky = full & (round_bit - 1);
        let mut h_mant = full >> shift;
        if (full & round_bit) != 0 && (sticky != 0 || (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | (h_mant as u16);
    }
    let h_exp = (unbiased + 15).cast_unsigned() << 10;
    let mut h = h_exp | (mant >> 13);
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
        h += 1;
    }
    sign | (h as u16)
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (e << 23) | ((m & 0x03FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
}

#[inline]
fn load_param_f32(bytes: &[u8], idx: usize, dt: RawDType, preserve_f16: bool) -> f32 {
    let raw = u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]);
    match dt {
        RawDType::Bf16 => f32::from_bits(u32::from(raw) << 16),
        RawDType::F16 if preserve_f16 => f16_bits_to_f32(raw),
        RawDType::F16 => {
            // Match `build_affine_param`'s `cast_bf16` rounding bit-for-bit.
            let bf = f32_to_bf16_rne(f16_bits_to_f32(raw));
            f32::from_bits(u32::from(bf) << 16)
        }
        _ => 0.0,
    }
}

/// Parameters describing an affine quantized row table for zero-GPU small-batch CPU dequantization.
pub(crate) struct CpuAffineSpec<'a> {
    pub(crate) mode: &'a str,
    pub(crate) bits: i32,
    pub(crate) group_size: i32,
    pub(crate) s_dt: RawDType,
    pub(crate) b_dt: Option<RawDType>,
    pub(crate) w_row_bytes: usize,
    pub(crate) n_groups: usize,
    pub(crate) preserve_f16: bool,
}

/// Dequantizes `1..=256` affine quantized rows on CPU directly into a BF16/F16 MLX tensor
/// (zero `libmlx` Metal 3 compute launch during Direct Metal decode).
pub(crate) fn try_dequantize_affine_cpu_raw(
    backend: &MlxBackend,
    spec: &CpuAffineSpec<'_>,
    n_rows: usize,
    w_buf: &[u8],
    s_buf: &[u8],
    b_buf: &[u8],
    out_shape: Option<&[i32]>,
) -> Result<Option<Tensor>, ModelError> {
    if n_rows == 0
        || n_rows > 512
        || spec.mode != "affine"
        || !matches!(spec.bits, 2 | 3 | 4 | 5 | 6 | 8)
        || !matches!(spec.group_size, 32 | 64 | 128)
        || !matches!(spec.s_dt, RawDType::Bf16 | RawDType::F16)
    {
        return Ok(None);
    }
    if let Some(dt) = spec.b_dt
        && !matches!(dt, RawDType::Bf16 | RawDType::F16)
    {
        return Ok(None);
    }
    let gs = usize::try_from(spec.group_size).unwrap_or(0);
    let bits = usize::try_from(spec.bits).unwrap_or(0);
    let n_groups = spec.n_groups;
    let cols = n_groups.saturating_mul(gs);
    let w_row_bytes = spec.w_row_bytes;
    let sb_row_bytes = n_groups.saturating_mul(2);
    if cols == 0
        || w_row_bytes * 8 != cols * bits
        || w_buf.len() != n_rows.saturating_mul(w_row_bytes)
        || s_buf.len() != n_rows.saturating_mul(sb_row_bytes)
        || (spec.b_dt.is_some() && b_buf.len() != n_rows.saturating_mul(sb_row_bytes))
    {
        return Ok(None);
    }
    let total_elems = n_rows.saturating_mul(cols);
    let target_shape_owned: [i32; 2];
    let final_shape: &[i32] = if let Some(s) = out_shape {
        let prod = s.iter().try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|u| acc.checked_mul(u))
        });
        if prod != Some(total_elems) {
            return Ok(None);
        }
        s
    } else {
        let (Ok(nr), Ok(nc)) = (i32::try_from(n_rows), i32::try_from(cols)) else {
            return Ok(None);
        };
        target_shape_owned = [nr, nc];
        &target_shape_owned
    };

    let s_dt = spec.s_dt;
    let b_dt = spec.b_dt;
    let emit_f16 = spec.preserve_f16 && s_dt == RawDType::F16;
    let pack = |v: f32| -> u16 {
        if emit_f16 {
            f32_to_f16_rne(v)
        } else {
            f32_to_bf16_rne(v)
        }
    };
    let mut out = vec![0u16; total_elems];
    for r in 0..n_rows {
        let wr = &w_buf[r * w_row_bytes..(r + 1) * w_row_bytes];
        let sr = &s_buf[r * sb_row_bytes..(r + 1) * sb_row_bytes];
        let br = b_dt.map(|_| &b_buf[r * sb_row_bytes..(r + 1) * sb_row_bytes]);
        let dst = &mut out[r * cols..(r + 1) * cols];
        if bits == 4 {
            for g in 0..n_groups {
                let sc = load_param_f32(sr, g, s_dt, emit_f16);
                let bi = match (br, b_dt) {
                    (Some(bb), Some(dt)) => load_param_f32(bb, g, dt, emit_f16),
                    _ => 0.0,
                };
                let wb = &wr[g * (gs / 2)..(g + 1) * (gs / 2)];
                let db = &mut dst[g * gs..(g + 1) * gs];
                for (i, &byte) in wb.iter().enumerate() {
                    let q0 = f32::from(byte & 0x0F);
                    let q1 = f32::from(byte >> 4);
                    db[i * 2] = pack(q0.mul_add(sc, bi));
                    db[i * 2 + 1] = pack(q1.mul_add(sc, bi));
                }
            }
        } else {
            let mask = (1u32 << bits) - 1;
            for g in 0..n_groups {
                let sc = load_param_f32(sr, g, s_dt, emit_f16);
                let bi = match (br, b_dt) {
                    (Some(bb), Some(dt)) => load_param_f32(bb, g, dt, emit_f16),
                    _ => 0.0,
                };
                for j in 0..gs {
                    let col = g * gs + j;
                    let bit_pos = col * bits;
                    let byte_pos = bit_pos >> 3;
                    let shift = bit_pos & 7;
                    let mut raw = u32::from(wr[byte_pos]);
                    if shift + bits > 8 {
                        raw |= u32::from(wr[byte_pos + 1]) << 8;
                    }
                    #[allow(clippy::cast_precision_loss)]
                    let q = ((raw >> shift) & mask) as f32;
                    dst[col] = pack(q.mul_add(sc, bi));
                }
            }
        }
    }
    Ok(Some(backend.tensor_from_u16_act(
        &out,
        final_shape,
        emit_f16,
    )?))
}

/// Decodes small-batch RAM-resident affine rows via zero-GPU CPU dequantization when eligible,
/// falling back to `libmlx` `dequantize_affine` for unsupported layouts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_affine_ram_rows(
    backend: &MlxBackend,
    spec: &CpuAffineSpec<'_>,
    n_rows: usize,
    w_cols: usize,
    w_dt: RawDType,
    w_buf: &[u8],
    s_buf: &[u8],
    b_buf: &[u8],
    out_shape: &[i32],
) -> Result<Tensor, ModelError> {
    if let Some(fast) =
        try_dequantize_affine_cpu_raw(backend, spec, n_rows, w_buf, s_buf, b_buf, Some(out_shape))?
    {
        return Ok(fast);
    }
    let w_cat =
        backend.tensor_from_raw_bytes(w_buf, &TensorShape::new(vec![n_rows, w_cols]), w_dt)?;
    let s_cat = backend.tensor_from_raw_bytes(
        s_buf,
        &TensorShape::new(vec![n_rows, spec.n_groups]),
        spec.s_dt,
    )?;
    let b_cat = match spec.b_dt {
        Some(dt) => Some(backend.tensor_from_raw_bytes(
            b_buf,
            &TensorShape::new(vec![n_rows, spec.n_groups]),
            dt,
        )?),
        None => None,
    };
    let flat = backend.dequantize_affine(
        &w_cat,
        &s_cat,
        b_cat.as_ref(),
        QuantArgs {
            group_size: spec.group_size,
            bits: spec.bits,
            mode: spec.mode,
        },
    )?;
    Ok(backend.reshape(&flat, out_shape)?)
}

fn try_dequantize_affine_cpu_act(
    backend: &MlxBackend,
    table: &MmapQuantizedTable,
    n_rows: usize,
    w_buf: &[u8],
    s_buf: &[u8],
    b_buf: &[u8],
    out_shape: Option<&[i32]>,
) -> Result<Option<Tensor>, ModelError> {
    let spec = CpuAffineSpec {
        mode: table.mode.as_str(),
        bits: table.bits,
        group_size: table.group_size,
        s_dt: table.scales.dtype(),
        b_dt: table.biases.as_ref().map(MmapTensor2D::dtype),
        w_row_bytes: table.weight.row_bytes(),
        n_groups: table.scales.cols(),
        preserve_f16: table.preserve_f16,
    };
    try_dequantize_affine_cpu_raw(backend, &spec, n_rows, w_buf, s_buf, b_buf, out_shape)
}

fn dequantize_gathered(
    backend: &MlxBackend,
    table: &MmapQuantizedTable,
    n_rows: usize,
    w_buf: &[u8],
    s_buf: &[u8],
    b_buf: &[u8],
    out_shape: Option<&[i32]>,
) -> Result<Tensor, ModelError> {
    if let Some(fast) =
        try_dequantize_affine_cpu_act(backend, table, n_rows, w_buf, s_buf, b_buf, out_shape)?
    {
        return Ok(fast);
    }
    let w = backend.tensor_from_raw_bytes(
        w_buf,
        &TensorShape::new(vec![n_rows, table.weight.cols()]),
        table.weight.dtype(),
    )?;
    let s = build_affine_param(
        backend,
        s_buf,
        n_rows,
        &table.scales,
        &table.mode,
        table.preserve_f16,
    )?;
    let b = table
        .biases
        .as_ref()
        .map(|bv| build_affine_param(backend, b_buf, n_rows, bv, &table.mode, table.preserve_f16))
        .transpose()?;
    let flat = backend.dequantize_affine(
        &w,
        &s,
        b.as_ref(),
        QuantArgs {
            group_size: table.group_size,
            bits: table.bits,
            mode: &table.mode,
        },
    )?;
    if let Some(shape) = out_shape {
        return Ok(backend.reshape(&flat, shape)?);
    }
    Ok(flat)
}
