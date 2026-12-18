//! Zero-copy `pread` mmap lookup tables for FITQ `int8row` (§5.3) and `packedrow` (§5.6) shards.
//!
//! Streams sparse PLE n-gram rows directly out of a single-file `.fitq` container without faulting
//! the 20.8 GB PLE table into unified GPU RAM, accelerating hot rows with [`QuantizedRowCache`]
//! and decoding via `MlxBackend::fitq_decode_{int8row,packedrow}` for bit-exact `mmap == ram`.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::thread;

use oxil_backend::{ComputeBackend, MlxBackend, RawDType, Tensor, TensorShape};

use crate::ModelError;
use crate::fitq::code::{
    TrellisCode, decode_packed_rows, f16_is_finite, f16_is_zero, f16_to_f32, row_words,
};
use crate::mmap_file::PreadFile;
use crate::mmap_weights::f32_to_bf16_rne;
use crate::row_cache::{QuantizedRowCache, RowCacheKey};

/// Minimum cache-miss batch size before fanning out concurrent `pread` workers (`QD <= 8`).
const PARALLEL_PREAD_THRESHOLD: usize = 8;
/// Maximum concurrent `pread` worker threads (matches Apple Silicon NVMe queue-depth sweet spot).
const MAX_PREAD_WORKERS: usize = 8;
/// Size in bytes of one on-disk FITQ per-row `f16` scale factor.
const F16_BYTES: usize = 2;

/// On-disk row representation inside a FITQ table shard (`int8row` or `packedrow`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmapFitqRowKind {
    /// FITQ §5.3 `int8row`: `cols` `u8` values + 1 `f16` scale per row.
    Int8Row,
    /// FITQ §5.6 `packedrow`: `row_words` `u32` trellis words + 1 `f16` scale per row.
    PackedRow {
        /// FITQ trellis code (`t2`..`t6`).
        code: TrellisCode,
        /// Exact `u32` word count per row (`row_words(cols, code)`).
        row_words: usize,
        /// Exact `f32::to_bits()` of the FITQ per-tensor `unit` scalar.
        unit_bits: u32,
    },
}

#[derive(PartialEq, Eq)]
struct FitqTableLayout {
    cols: usize,
    kind: MmapFitqRowKind,
}

/// Zero-copy `pread` view over one FITQ `int8row` or `packedrow` shard inside a `.fitq` file.
#[derive(Clone)]
pub struct MmapFitqTable {
    file: Arc<PreadFile>,
    data_offset: usize,
    scale_offset: usize,
    num_rows: usize,
    cols: usize,
    data_row_bytes: usize,
    kind: MmapFitqRowKind,
}

impl MmapFitqTable {
    /// Opens a validated `int8row` table at `(u8_offset, scale_offset)` inside `file`.
    pub fn new_int8row(
        file: Arc<PreadFile>,
        u8_offset: usize,
        scale_offset: usize,
        num_rows: usize,
        cols: usize,
    ) -> Result<Self, ModelError> {
        Self::new_checked(
            file,
            u8_offset,
            scale_offset,
            num_rows,
            cols,
            cols,
            MmapFitqRowKind::Int8Row,
        )
    }

    /// Opens a validated `packedrow` table at `(streams_offset, scale_offset)` inside `file`.
    pub fn new_packedrow(
        file: Arc<PreadFile>,
        streams_offset: usize,
        scale_offset: usize,
        num_rows: usize,
        cols: usize,
        code: TrellisCode,
        unit: f32,
    ) -> Result<Self, ModelError> {
        let rw = row_words(cols, code)?;
        let data_row_bytes = rw
            .checked_mul(4)
            .ok_or_else(|| ModelError::InvalidShape("packedrow row byte size overflow".into()))?;
        Self::new_checked(
            file,
            streams_offset,
            scale_offset,
            num_rows,
            cols,
            data_row_bytes,
            MmapFitqRowKind::PackedRow {
                code,
                row_words: rw,
                unit_bits: unit.to_bits(),
            },
        )
    }

    fn new_checked(
        file: Arc<PreadFile>,
        data_offset: usize,
        scale_offset: usize,
        num_rows: usize,
        cols: usize,
        data_row_bytes: usize,
        kind: MmapFitqRowKind,
    ) -> Result<Self, ModelError> {
        if num_rows == 0 || cols == 0 || data_row_bytes == 0 {
            return Err(ModelError::InvalidShape(format!(
                "FITQ mmap table requires non-zero dimensions, got [{num_rows}, {cols}]"
            )));
        }
        let data_total = num_rows
            .checked_mul(data_row_bytes)
            .and_then(|n| data_offset.checked_add(n))
            .ok_or_else(|| ModelError::InvalidShape("FITQ mmap data bounds overflow".into()))?;
        let scale_total = num_rows
            .checked_mul(F16_BYTES)
            .and_then(|n| scale_offset.checked_add(n))
            .ok_or_else(|| ModelError::InvalidShape("FITQ mmap scale bounds overflow".into()))?;
        if data_total > file.len() || scale_total > file.len() {
            return Err(ModelError::InvalidShape(format!(
                "FITQ mmap table bounds exceed file size {}",
                file.len()
            )));
        }
        Ok(Self {
            file,
            data_offset,
            scale_offset,
            num_rows,
            cols,
            data_row_bytes,
            kind,
        })
    }

    /// Number of rows stored in this table.
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Embedding column width.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Packed byte size of one row across `(data + f16 scale)`.
    #[must_use]
    pub const fn packed_row_bytes(&self) -> usize {
        self.data_row_bytes + F16_BYTES
    }

    /// Underlying FITQ row representation (`int8row` or `packedrow`).
    #[must_use]
    pub const fn kind(&self) -> MmapFitqRowKind {
        self.kind
    }

    const fn layout(&self) -> FitqTableLayout {
        FitqTableLayout {
            cols: self.cols,
            kind: self.kind,
        }
    }

    fn read_packed_row_pread(&self, row: usize, dst: &mut [u8]) -> Result<(), ModelError> {
        if row >= self.num_rows {
            return Err(ModelError::InvalidShape(format!(
                "FITQ mmap row {row} out of bounds for {} rows",
                self.num_rows
            )));
        }
        let d_len = self.data_row_bytes;
        if dst.len() != d_len + F16_BYTES {
            return Err(ModelError::InvalidShape(format!(
                "FITQ mmap row buffer len {} != expected {}",
                dst.len(),
                d_len + F16_BYTES
            )));
        }
        self.file
            .read_exact_at(self.data_offset + row * d_len, &mut dst[..d_len])?;
        self.file
            .read_exact_at(self.scale_offset + row * F16_BYTES, &mut dst[d_len..])
    }

    /// Gathers `rows` from this table (via optional LRU cache) and decodes them in one Metal call.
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

/// Gathers `(table_idx, row_idx)` rows across multiple FITQ mmap tables in exact requested order,
/// fusing homogeneous lookups into one contiguous buffer upload (decoded on CPU for small batches).
pub fn gather_sharded_fitq_rows(
    backend: &MlxBackend,
    tables: &[MmapFitqTable],
    lookups: &[(usize, usize)],
    cache: Option<&mut QuantizedRowCache>,
) -> Result<Tensor, ModelError> {
    gather_sharded_fitq_rows_shaped(backend, tables, lookups, cache, None)
}

/// Same as [`gather_sharded_fitq_rows`], optionally emitting `out_shape` directly without an
/// extra GPU `reshape` op when the small-batch CPU decoder handles the lookup.
pub fn gather_sharded_fitq_rows_shaped(
    backend: &MlxBackend,
    tables: &[MmapFitqTable],
    lookups: &[(usize, usize)],
    mut cache: Option<&mut QuantizedRowCache>,
    out_shape: Option<&[i32]>,
) -> Result<Tensor, ModelError> {
    let Some(&(first_tid, _)) = lookups.first() else {
        return Err(ModelError::InvalidShape(
            "gather_sharded_fitq_rows requires at least one lookup".into(),
        ));
    };
    let first = tables.get(first_tid).ok_or_else(|| {
        ModelError::InvalidShape(format!("FITQ table index {first_tid} out of bounds"))
    })?;
    let first_layout = first.layout();

    let mut homogeneous = true;
    for &(tid, _) in lookups {
        let tbl = tables.get(tid).ok_or_else(|| {
            ModelError::InvalidShape(format!("FITQ table index {tid} out of bounds"))
        })?;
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
        let tbl = tables.get(tid).ok_or_else(|| {
            ModelError::InvalidShape(format!("FITQ table index {tid} out of bounds"))
        })?;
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
    match out_shape {
        Some(s) => Ok(backend.reshape(&flat, s)?),
        None => Ok(flat),
    }
}

fn gather_homogeneous(
    backend: &MlxBackend,
    tables: &[MmapFitqTable],
    first: &MmapFitqTable,
    lookups: &[(usize, usize)],
    table_id_override: Option<u16>,
    mut cache: Option<&mut QuantizedRowCache>,
    out_shape: Option<&[i32]>,
) -> Result<Tensor, ModelError> {
    let n = lookups.len();
    let d_len = first.data_row_bytes;
    let row_bytes = d_len + F16_BYTES;

    let data_bytes = n
        .checked_mul(d_len)
        .ok_or_else(|| ModelError::InvalidShape("FITQ gather data buffer overflow".into()))?;
    let scale_bytes = n
        .checked_mul(F16_BYTES)
        .ok_or_else(|| ModelError::InvalidShape("FITQ gather scale buffer overflow".into()))?;
    let mut data_buf = vec![0u8; data_bytes];
    let mut scale_buf = vec![0u8; scale_bytes];
    let mut unique_misses: Vec<(usize, usize)> = Vec::new();
    let mut miss_targets: Vec<(usize, usize)> = Vec::new();
    let mut miss_map: HashMap<(usize, usize), usize> = HashMap::new();

    let mut write_slot = |pos: usize, slot: &[u8]| {
        data_buf[pos * d_len..(pos + 1) * d_len].copy_from_slice(&slot[..d_len]);
        scale_buf[pos * F16_BYTES..(pos + 1) * F16_BYTES].copy_from_slice(&slot[d_len..]);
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
        let miss_bytes = unique_misses
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::InvalidShape("FITQ miss buffer overflow".into()))?;
        let mut raw_misses = vec![0u8; miss_bytes];
        fetch_misses_pread(tables, &unique_misses, row_bytes, &mut raw_misses)?;
        if let Some(c) = cache {
            for (uid, &(tid, row)) in unique_misses.iter().enumerate() {
                if let Some(k) = make_cache_key(table_id_override, tid, row) {
                    let s = &raw_misses[uid * row_bytes..(uid + 1) * row_bytes];
                    c.insert_parts(k, &s[..d_len], &s[d_len..], &[]);
                }
            }
        }
        for &(pos, uid) in &miss_targets {
            write_slot(pos, &raw_misses[uid * row_bytes..(uid + 1) * row_bytes]);
        }
    }

    decode_gathered(backend, first, n, &data_buf, &scale_buf, out_shape)
}

fn make_cache_key(override_tid: Option<u16>, tid: usize, row: usize) -> Option<RowCacheKey> {
    let t = override_tid.or_else(|| u16::try_from(tid).ok())?;
    let r = u32::try_from(row).ok()?;
    Some(RowCacheKey::new(t, r))
}

fn fetch_misses_pread(
    tables: &[MmapFitqTable],
    misses: &[(usize, usize)],
    row_bytes: usize,
    dst: &mut [u8],
) -> Result<(), ModelError> {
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

fn resolve_cpu_shape<'a>(
    n_rows: usize,
    cols: usize,
    out_shape: Option<&'a [i32]>,
    fallback: &'a mut [i32; 2],
) -> Option<&'a [i32]> {
    let total = n_rows.checked_mul(cols)?;
    if let Some(s) = out_shape {
        let prod = s.iter().try_fold(1usize, |acc, &d| {
            usize::try_from(d).ok().and_then(|u| acc.checked_mul(u))
        });
        return (prod == Some(total)).then_some(s);
    }
    *fallback = [i32::try_from(n_rows).ok()?, i32::try_from(cols).ok()?];
    Some(&fallback[..])
}

/// Decodes `1..=256` FITQ `Int8Row` rows on CPU directly into BF16 (0-ULP parity with Metal,
/// zero `libmlx` Metal 3 compute launch during Direct Metal decode).
pub(crate) fn try_decode_fitq_int8row_cpu_bf16(
    backend: &MlxBackend,
    q_bytes: &[u8],
    rscale: &[f32],
    n_rows: usize,
    cols: usize,
    out_shape: Option<&[i32]>,
) -> Result<Option<Tensor>, ModelError> {
    if n_rows == 0
        || n_rows > 512
        || cols == 0
        || rscale.len() != n_rows
        || q_bytes.len() != n_rows.saturating_mul(cols)
    {
        return Ok(None);
    }
    let mut fallback = [0i32; 2];
    let Some(shape) = resolve_cpu_shape(n_rows, cols, out_shape, &mut fallback) else {
        return Ok(None);
    };
    let mut out = vec![0u16; n_rows * cols];
    for (r, &sc) in rscale.iter().enumerate() {
        let src = &q_bytes[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (d, &qv) in dst.iter_mut().zip(src) {
            *d = f32_to_bf16_rne((f32::from(qv) - 128.0_f32) * sc);
        }
    }
    Ok(Some(backend.tensor_from_u16_act(&out, shape, false)?))
}

/// Decodes `1..=256` FITQ `PackedRow` trellis rows on CPU directly into BF16 (0-ULP parity with
/// Metal, zero `libmlx` Metal 3 compute launch during Direct Metal decode).
pub(crate) fn try_decode_fitq_packedrow_cpu_bf16(
    backend: &MlxBackend,
    words_bytes: &[u8],
    rscale: &[f32],
    n_rows: usize,
    cols: usize,
    code: TrellisCode,
    out_shape: Option<&[i32]>,
) -> Result<Option<Tensor>, ModelError> {
    if n_rows == 0 || n_rows > 512 || cols == 0 || rscale.len() != n_rows {
        return Ok(None);
    }
    let Ok(rw) = row_words(cols, code) else {
        return Ok(None);
    };
    if words_bytes.len() != n_rows.saturating_mul(rw).saturating_mul(4) {
        return Ok(None);
    }
    let mut fallback = [0i32; 2];
    let Some(shape) = resolve_cpu_shape(n_rows, cols, out_shape, &mut fallback) else {
        return Ok(None);
    };
    let words: Vec<u32> = words_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let decoded = decode_packed_rows(&words, n_rows, cols, code)?;
    let centre = code.centre();
    let mut out = vec![0u16; n_rows * cols];
    for (r, &sc) in rscale.iter().enumerate() {
        let src = &decoded[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for (d, &qv) in dst.iter_mut().zip(src) {
            *d = f32_to_bf16_rne((f32::from(qv) - centre) * sc);
        }
    }
    Ok(Some(backend.tensor_from_u16_act(&out, shape, false)?))
}

/// Small-batch RAM FITQ row decoder (`Int8Row` or `PackedRow`) using the zero-GPU CPU path
/// before falling back to `libmlx` for oversized batches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_fitq_ram_rows(
    backend: &MlxBackend,
    kind: Option<(TrellisCode, usize)>,
    d_bytes: &[u8],
    rs_bytes: &[u8],
    n_rows: usize,
    d_cols: usize,
    d_dt: RawDType,
    out_shape: &[i32],
) -> Result<Tensor, ModelError> {
    if rs_bytes.len() == n_rows * 4 {
        let rscale: Vec<f32> = rs_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let fast = match kind {
            None if d_dt == RawDType::U8 => try_decode_fitq_int8row_cpu_bf16(
                backend,
                d_bytes,
                &rscale,
                n_rows,
                d_cols,
                Some(out_shape),
            )?,
            Some((code, cols)) if d_dt == RawDType::U32 => try_decode_fitq_packedrow_cpu_bf16(
                backend,
                d_bytes,
                &rscale,
                n_rows,
                cols,
                code,
                Some(out_shape),
            )?,
            _ => None,
        };
        if let Some(t) = fast {
            return Ok(t);
        }
    }
    let d_cat =
        backend.tensor_from_raw_bytes(d_bytes, &TensorShape::new(vec![n_rows, d_cols]), d_dt)?;
    let rs_cat =
        backend.tensor_from_raw_bytes(rs_bytes, &TensorShape::new(vec![n_rows]), RawDType::F32)?;
    let iota = build_iota_i32(n_rows)?;
    let idx_t = backend.tensor_from_i32(&iota, &TensorShape::new(vec![n_rows]))?;
    let flat = match kind {
        None => backend.fitq_decode_int8row(&d_cat, &rs_cat, &idx_t)?,
        Some((code, cols)) => {
            backend.fitq_decode_packedrow(&d_cat, &rs_cat, &idx_t, cols, code.code_id())?
        }
    };
    Ok(backend.reshape(&flat, out_shape)?)
}

fn decode_gathered(
    backend: &MlxBackend,
    table: &MmapFitqTable,
    n_rows: usize,
    data_buf: &[u8],
    scale_buf: &[u8],
    out_shape: Option<&[i32]>,
) -> Result<Tensor, ModelError> {
    let flat = match table.kind {
        MmapFitqRowKind::Int8Row => {
            let rscale = decode_checked_f16_scales(scale_buf, n_rows, 1.0_f32)?;
            if let Some(fast) = try_decode_fitq_int8row_cpu_bf16(
                backend, data_buf, &rscale, n_rows, table.cols, out_shape,
            )? {
                return Ok(fast);
            }
            let idx = build_iota_i32(n_rows)?;
            let idx_t = backend.tensor_from_i32(&idx, &TensorShape::new(vec![n_rows]))?;
            let q = backend.tensor_from_raw_bytes(
                data_buf,
                &TensorShape::new(vec![n_rows, table.cols]),
                RawDType::U8,
            )?;
            let rs = backend.tensor_from_f32(&rscale, &TensorShape::new(vec![n_rows]))?;
            backend.fitq_decode_int8row(&q, &rs, &idx_t)?
        }
        MmapFitqRowKind::PackedRow {
            code,
            row_words: rw,
            unit_bits,
        } => {
            let unit = f32::from_bits(unit_bits);
            let rscale = decode_checked_f16_scales(scale_buf, n_rows, unit)?;
            if let Some(fast) = try_decode_fitq_packedrow_cpu_bf16(
                backend, data_buf, &rscale, n_rows, table.cols, code, out_shape,
            )? {
                return Ok(fast);
            }
            let idx = build_iota_i32(n_rows)?;
            let idx_t = backend.tensor_from_i32(&idx, &TensorShape::new(vec![n_rows]))?;
            let words = backend.tensor_from_raw_bytes(
                data_buf,
                &TensorShape::new(vec![n_rows, rw]),
                RawDType::U32,
            )?;
            let rs = backend.tensor_from_f32(&rscale, &TensorShape::new(vec![n_rows]))?;
            backend.fitq_decode_packedrow(&words, &rs, &idx_t, table.cols, code.code_id())?
        }
    };
    match out_shape {
        Some(s) => Ok(backend.reshape(&flat, s)?),
        None => Ok(flat),
    }
}

fn build_iota_i32(n_rows: usize) -> Result<Vec<i32>, ModelError> {
    (0..n_rows)
        .map(|i| {
            i32::try_from(i)
                .map_err(|_| ModelError::InvalidShape("gathered row index overflows i32".into()))
        })
        .collect()
}

fn decode_checked_f16_scales(
    scale_buf: &[u8],
    n_rows: usize,
    mul: f32,
) -> Result<Vec<f32>, ModelError> {
    let mut rscale = Vec::with_capacity(n_rows);
    for c in scale_buf.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(*c);
        if !f16_is_finite(bits) || f16_is_zero(bits) {
            return Err(ModelError::UnsupportedFormat(
                "FITQ mmap table row scale must be finite and non-zero (§11.1)".into(),
            ));
        }
        rscale.push(f16_to_f32(bits) * mul);
    }
    Ok(rscale)
}

#[cfg(test)]
mod tests {
    use oxil_backend::{ComputeBackend, MlxBackend, RawDType, TensorShape};

    use super::{try_decode_fitq_int8row_cpu_bf16, try_decode_fitq_packedrow_cpu_bf16};
    use crate::fitq::code::{TrellisCode, row_words};

    #[test]
    fn cpu_fitq_int8row_and_packedrow_match_metal_bit_exact()
    -> Result<(), Box<dyn std::error::Error>> {
        let Ok(backend) = MlxBackend::new() else {
            return Ok(());
        };
        let n_rows = 4usize;
        let cols = 288usize; // tests 1 full 256-val ring + 32-val remainder ring!
        let rscale = vec![0.013_75_f32, -0.029_25_f32, 0.004_125_f32, 0.051_5_f32];
        let iota: Vec<i32> = vec![0, 1, 2, 3];
        let idx_t = backend.tensor_from_i32(&iota, &TensorShape::new(vec![n_rows]))?;
        let rs_t = backend.tensor_from_f32(&rscale, &TensorShape::new(vec![n_rows]))?;
        let out_shape = [1, 2, 2 * i32::try_from(cols)?];

        // 1. Int8Row 0-ULP bit-exact parity.
        let q_bytes: Vec<u8> = (0..(n_rows * cols))
            .map(|i| u8::try_from((i * 73 + 19) % 256).unwrap_or(0))
            .collect();
        let cpu_i8 = try_decode_fitq_int8row_cpu_bf16(
            &backend,
            &q_bytes,
            &rscale,
            n_rows,
            cols,
            Some(&out_shape),
        )?
        .ok_or("CPU int8row decode returned None")?;
        let q_t = backend.tensor_from_raw_bytes(
            &q_bytes,
            &TensorShape::new(vec![n_rows, cols]),
            RawDType::U8,
        )?;
        let gpu_i8 = backend.reshape(
            &backend.fitq_decode_int8row(&q_t, &rs_t, &idx_t)?,
            &out_shape,
        )?;
        assert_eq!(cpu_i8.to_vec_f32()?, gpu_i8.to_vec_f32()?);

        // 2. PackedRow 0-ULP bit-exact parity across all 7 FITQ codes.
        for code in TrellisCode::ALL {
            let rw = row_words(cols, code)?;
            let mut w_bytes = Vec::with_capacity(n_rows * rw * 4);
            let mut rng = 0xCAFE_BABE_1234_5678u64 ^ u64::try_from(code.code_id()).unwrap_or(0);
            for _ in 0..(n_rows * rw) {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let w = u32::try_from(rng >> 32).unwrap_or(0);
                w_bytes.extend_from_slice(&w.to_le_bytes());
            }
            let cpu_p = try_decode_fitq_packedrow_cpu_bf16(
                &backend,
                &w_bytes,
                &rscale,
                n_rows,
                cols,
                code,
                Some(&out_shape),
            )?
            .ok_or("CPU packedrow decode returned None")?;
            let w_t = backend.tensor_from_raw_bytes(
                &w_bytes,
                &TensorShape::new(vec![n_rows, rw]),
                RawDType::U32,
            )?;
            let gpu_p = backend.reshape(
                &backend.fitq_decode_packedrow(&w_t, &rs_t, &idx_t, cols, code.code_id())?,
                &out_shape,
            )?;
            assert_eq!(
                cpu_p.to_vec_f32()?,
                gpu_p.to_vec_f32()?,
                "CPU vs Metal FITQ packedrow mismatch for code {}",
                code.as_str()
            );
        }
        Ok(())
    }
}
