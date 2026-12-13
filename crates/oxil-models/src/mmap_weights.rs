//! Quantized 2D mmap table gatherer with MLX `dequantize_affine` parity.
//!
//! Gathers sparse quantized rows from memory-mapped `.safetensors` shards (optionally
//! accelerated by [`QuantizedRowCache`]) into contiguous micro-batches and delegates
//! dequantization directly to `MlxBackend::dequantize_affine`, guaranteeing bit-exact
//! parity (`KL = 0.000`) across every MLX affine bit-width (`2/3/4/5/6/8`-bit).

use std::collections::BTreeMap;

use oxil_backend::{MlxBackend, QuantArgs, RawDType, Tensor, TensorShape};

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
        })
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

    fn append_row(
        &self,
        table_id: Option<u16>,
        row: usize,
        cache: &mut Option<&mut QuantizedRowCache>,
        w_buf: &mut Vec<u8>,
        s_buf: &mut Vec<u8>,
        b_buf: &mut Vec<u8>,
    ) -> Result<(), ModelError> {
        let w_len = self.weight.row_bytes();
        let s_len = self.scales.row_bytes();
        let b_len = self.biases.as_ref().map_or(0, MmapTensor2D::row_bytes);
        let cache_key = table_id
            .zip(u32::try_from(row).ok())
            .map(|(tid, r)| RowCacheKey::new(tid, r));

        if let (Some(c), Some(key)) = (cache.as_deref_mut(), cache_key)
            && let Some(cached) = c.get(key)
            && cached.len() == w_len + s_len + b_len
        {
            w_buf.extend_from_slice(&cached[..w_len]);
            s_buf.extend_from_slice(&cached[w_len..w_len + s_len]);
            if b_len > 0 {
                b_buf.extend_from_slice(&cached[w_len + s_len..]);
            }
            return Ok(());
        }

        let w = self.weight.row_slice(row)?;
        let s = self.scales.row_slice(row)?;
        let b = match self.biases.as_ref() {
            Some(bias) => bias.row_slice(row)?,
            None => &[],
        };
        w_buf.extend_from_slice(w);
        s_buf.extend_from_slice(s);
        if !b.is_empty() {
            b_buf.extend_from_slice(b);
        }
        if let (Some(c), Some(key)) = (cache.as_deref_mut(), cache_key) {
            c.insert_parts(key, w, s, b);
        }
        Ok(())
    }

    /// Gathers `rows` from this table (via optional LRU cache) and dequantizes them in one
    /// Metal launch using `MlxBackend::dequantize_affine`.
    pub fn gather_rows(
        &self,
        backend: &MlxBackend,
        rows: &[usize],
        mut cache: Option<&mut QuantizedRowCache>,
        table_id: u16,
    ) -> Result<Tensor, ModelError> {
        if rows.is_empty() {
            return Err(ModelError::InvalidShape(
                "gather_rows requires at least one row index".into(),
            ));
        }
        let n = rows.len();
        let mut w_buf = Vec::with_capacity(n * self.weight.row_bytes());
        let mut s_buf = Vec::with_capacity(n * self.scales.row_bytes());
        let mut b_buf =
            Vec::with_capacity(n * self.biases.as_ref().map_or(0, MmapTensor2D::row_bytes));
        for &row in rows {
            self.append_row(
                Some(table_id),
                row,
                &mut cache,
                &mut w_buf,
                &mut s_buf,
                &mut b_buf,
            )?;
        }
        dequantize_gathered(backend, self, n, &w_buf, &s_buf, &b_buf)
    }
}

/// Gathers `(table_idx, row_idx)` rows across multiple quantized mmap tables in exact requested
/// order, fusing homogeneous lookups into one contiguous buffer upload and one `dequantize_affine`.
pub fn gather_sharded_rows(
    backend: &MlxBackend,
    tables: &[MmapQuantizedTable],
    lookups: &[(usize, usize)],
    mut cache: Option<&mut QuantizedRowCache>,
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
            break;
        }
    }

    if homogeneous {
        let n = lookups.len();
        let mut w_buf = Vec::with_capacity(n * first.weight.row_bytes());
        let mut s_buf = Vec::with_capacity(n * first.scales.row_bytes());
        let mut b_buf =
            Vec::with_capacity(n * first.biases.as_ref().map_or(0, MmapTensor2D::row_bytes));
        for &(tid, row) in lookups {
            tables[tid].append_row(
                u16::try_from(tid).ok(),
                row,
                &mut cache,
                &mut w_buf,
                &mut s_buf,
                &mut b_buf,
            )?;
        }
        return dequantize_gathered(backend, first, n, &w_buf, &s_buf, &b_buf);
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
        let tbl = &tables[tid];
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
    Ok(backend.take_axis(&gathered, &inv_t, 0)?)
}

fn dequantize_gathered(
    backend: &MlxBackend,
    table: &MmapQuantizedTable,
    n_rows: usize,
    w_buf: &[u8],
    s_buf: &[u8],
    b_buf: &[u8],
) -> Result<Tensor, ModelError> {
    let w = backend.tensor_from_raw_bytes(
        w_buf,
        &TensorShape::new(vec![n_rows, table.weight.cols()]),
        table.weight.dtype(),
    )?;
    let raw_s = backend.tensor_from_raw_bytes(
        s_buf,
        &TensorShape::new(vec![n_rows, table.scales.cols()]),
        table.scales.dtype(),
    )?;
    let s = if table.mode == "affine" && table.scales.dtype() != RawDType::Bf16 {
        backend.cast_bf16(&raw_s)?
    } else {
        raw_s
    };
    let b = if let Some(ref b_view) = table.biases {
        let raw_b = backend.tensor_from_raw_bytes(
            b_buf,
            &TensorShape::new(vec![n_rows, b_view.cols()]),
            b_view.dtype(),
        )?;
        Some(
            if table.mode == "affine" && b_view.dtype() != RawDType::Bf16 {
                backend.cast_bf16(&raw_b)?
            } else {
                raw_b
            },
        )
    } else {
        None
    };
    Ok(backend.dequantize_affine(
        &w,
        &s,
        b.as_ref(),
        QuantArgs {
            group_size: table.group_size,
            bits: table.bits,
            mode: &table.mode,
        },
    )?)
}
