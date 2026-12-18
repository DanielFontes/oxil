//! Storage backing (`Ram` vs zero-copy NVMe `Mmap`) for Qwen4 Per-Layer Embedding (PLE) tables.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use oxil_backend::{ComputeBackend, MlxBackend, QuantArgs, RawDType, Tensor, TensorShape};

use crate::ModelError;
use crate::config::{QuantizationMap, Qwen4MoeTextConfig};
use crate::fitq::{
    MmapFitqTable, TrellisCode, decode_fitq_ram_rows, gather_sharded_fitq_rows_shaped,
};
use crate::mmap_weights::{
    CpuAffineSpec, MmapQuantizedTable, decode_affine_ram_rows, gather_sharded_rows_shaped,
};
use crate::qwen4::hypic_probe::concat_axis;
use crate::qwen4::ple_config::ResolvedPleBacking;
use crate::row_cache::{QuantizedRowCache, RowCacheStats};
use crate::weights::{EmbeddingWeights, WeightStore};

/// Underlying storage for PLE n-gram embedding tables (`Ram`, safetensors `Mmap`, or FITQ `MmapFitq`).
pub(super) enum PleBacking {
    Ram {
        shard_offsets: Vec<usize>,
        shards: Vec<EmbeddingWeights>,
        per_head_layout: bool,
    },
    Mmap {
        shard_offsets: Vec<usize>,
        tables: Vec<MmapQuantizedTable>,
        cache: Mutex<QuantizedRowCache>,
        per_head_layout: bool,
    },
    MmapFitq {
        shard_offsets: Vec<usize>,
        tables: Vec<MmapFitqTable>,
        cache: Mutex<QuantizedRowCache>,
        per_head_layout: bool,
    },
}

impl PleBacking {
    /// Loads PLE tables in sharded (`shards.0..N-1` / FITQ `shard_0..N-1`) or per-head (`0..15`) layout.
    pub(super) fn load(
        backend: &MlxBackend,
        store: &mut WeightStore,
        emb_prefix: &str,
        config: &Qwen4MoeTextConfig,
        quant: &QuantizationMap,
        backing: ResolvedPleBacking,
        row_cache_bytes: usize,
    ) -> Result<Self, ModelError> {
        let (prefixes, per_head_layout) = resolve_table_prefixes(store, emb_prefix, config)?;
        if backing == ResolvedPleBacking::Mmap {
            if store.is_fitq() {
                let all_fitq_quant = prefixes.iter().all(|p| store.is_fitq_mmap_table(p));
                if !all_fitq_quant {
                    return Err(ModelError::UnsupportedFormat(
                        "PLE mmap offload on `.fitq` requires `int8row` or `packedrow` PLE shards; \
                         this checkpoint stores PLE shards as unquantized `exact` tensors (~41 GB). \
                         Pass `--ple-offload ram` explicitly on a 96+ GB Mac."
                            .into(),
                    ));
                }
                let mut tables = Vec::with_capacity(prefixes.len());
                let mut shard_offsets = Vec::with_capacity(prefixes.len() + 1);
                shard_offsets.push(0usize);
                let mut running = 0usize;
                for prefix in &prefixes {
                    let tbl = store.open_mmap_fitq_table(prefix)?;
                    running = running.checked_add(tbl.num_rows()).ok_or_else(|| {
                        ModelError::InvalidShape("PLE total rows overflow".into())
                    })?;
                    shard_offsets.push(running);
                    tables.push(tbl);
                }
                let max_row_bytes = tables
                    .iter()
                    .map(MmapFitqTable::packed_row_bytes)
                    .max()
                    .unwrap_or(0);
                let cache = QuantizedRowCache::new(row_cache_bytes, max_row_bytes);
                return Ok(Self::MmapFitq {
                    shard_offsets,
                    tables,
                    cache: Mutex::new(cache),
                    per_head_layout,
                });
            }
            let all_quantized = prefixes
                .iter()
                .all(|p| store.contains(&format!("{p}.scales")));
            if !all_quantized {
                return Err(ModelError::UnsupportedFormat(
                    "PLE mmap offload requires quantized PLE shards (with `.scales`); \
                     this checkpoint keeps the 20B PLE table unquantized (~41 GB BF16, e.g. `-ngram-mtp`). \
                     Use a standard quantized checkpoint (such as `oQ3h-mtp` / `oQ2.5h-mtp`) or pass \
                     `--ple-offload ram` explicitly on a 96+ GB Mac."
                        .into(),
                ));
            }
            let mut tables = Vec::with_capacity(prefixes.len());
            let mut shard_offsets = Vec::with_capacity(prefixes.len() + 1);
            shard_offsets.push(0usize);
            let mut running = 0usize;
            for prefix in &prefixes {
                let tbl = store.open_mmap_quantized_table(prefix, quant)?;
                running = running
                    .checked_add(tbl.num_rows())
                    .ok_or_else(|| ModelError::InvalidShape("PLE total rows overflow".into()))?;
                shard_offsets.push(running);
                tables.push(tbl);
            }
            let max_row_bytes = tables
                .iter()
                .map(MmapQuantizedTable::packed_row_bytes)
                .max()
                .unwrap_or(0);
            let cache = QuantizedRowCache::new(row_cache_bytes, max_row_bytes);
            return Ok(Self::Mmap {
                shard_offsets,
                tables,
                cache: Mutex::new(cache),
                per_head_layout,
            });
        }

        let mut shards = Vec::with_capacity(prefixes.len());
        let mut shard_offsets = Vec::with_capacity(prefixes.len() + 1);
        shard_offsets.push(0usize);
        let mut running = 0usize;
        let mut ev = backend.eval_batch();
        for (idx, prefix) in prefixes.iter().enumerate() {
            let shard = store.take_embedding(prefix, quant)?;
            shard.push_eval(&mut ev);
            running = running
                .checked_add(shard.row_count())
                .ok_or_else(|| ModelError::InvalidShape("PLE total rows overflow".into()))?;
            shard_offsets.push(running);
            shards.push(shard);
            if (idx + 1) % 16 == 0 {
                ev.eval()?;
                backend.clear_cache();
            }
        }
        ev.eval()?;
        Ok(Self::Ram {
            shard_offsets,
            shards,
            per_head_layout,
        })
    }

    pub(super) const fn is_mmap(&self) -> bool {
        matches!(self, Self::Mmap { .. } | Self::MmapFitq { .. })
    }

    pub(super) fn total_rows(&self) -> usize {
        let offsets = match self {
            Self::Ram { shard_offsets, .. }
            | Self::Mmap { shard_offsets, .. }
            | Self::MmapFitq { shard_offsets, .. } => shard_offsets,
        };
        offsets.last().copied().unwrap_or(0)
    }

    pub(super) fn per_head_row_counts(&self) -> Option<Vec<usize>> {
        match self {
            Self::Ram {
                shards,
                per_head_layout: true,
                ..
            } => Some(shards.iter().map(EmbeddingWeights::row_count).collect()),
            Self::Mmap {
                tables,
                per_head_layout: true,
                ..
            } => Some(tables.iter().map(MmapQuantizedTable::num_rows).collect()),
            Self::MmapFitq {
                tables,
                per_head_layout: true,
                ..
            } => Some(tables.iter().map(MmapFitqTable::num_rows).collect()),
            _ => None,
        }
    }

    pub(super) fn cache_stats(&self) -> Option<RowCacheStats> {
        match self {
            Self::Ram { .. } => None,
            Self::Mmap { cache, .. } | Self::MmapFitq { cache, .. } => {
                let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
                Some(guard.stats())
            }
        }
    }

    pub(super) fn lookup(
        &self,
        backend: &MlxBackend,
        flat_ids: &[usize],
        seq_len: usize,
        ple_embed_dim: usize,
    ) -> Result<Tensor, ModelError> {
        match self {
            Self::Ram {
                shard_offsets,
                shards,
                ..
            } => lookup_ram(
                backend,
                shard_offsets,
                shards,
                flat_ids,
                seq_len,
                ple_embed_dim,
            ),
            Self::Mmap {
                shard_offsets,
                tables,
                cache,
                ..
            } => {
                let mut lookups = Vec::with_capacity(flat_ids.len());
                for &global_id in flat_ids {
                    let (tid, local_id) =
                        resolve_shard_slot(shard_offsets, tables.len(), global_id)?;
                    lookups.push((tid, local_id));
                }
                let shape = [1, to_i32(seq_len)?, to_i32(ple_embed_dim)?];
                let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
                gather_sharded_rows_shaped(
                    backend,
                    tables,
                    &lookups,
                    Some(&mut guard),
                    Some(&shape),
                )
            }
            Self::MmapFitq {
                shard_offsets,
                tables,
                cache,
                ..
            } => {
                let mut lookups = Vec::with_capacity(flat_ids.len());
                for &global_id in flat_ids {
                    let (tid, local_id) =
                        resolve_shard_slot(shard_offsets, tables.len(), global_id)?;
                    lookups.push((tid, local_id));
                }
                let shape = [1, to_i32(seq_len)?, to_i32(ple_embed_dim)?];
                let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
                gather_sharded_fitq_rows_shaped(
                    backend,
                    tables,
                    &lookups,
                    Some(&mut guard),
                    Some(&shape),
                )
            }
        }
    }
}

fn resolve_table_prefixes(
    store: &WeightStore,
    emb_prefix: &str,
    config: &Qwen4MoeTextConfig,
) -> Result<(Vec<String>, bool), ModelError> {
    let has_table = |base: &str| {
        store.contains(&format!("{base}.weight")) || (store.is_fitq() && store.contains(base))
    };
    let sharded_0 = format!("{emb_prefix}.ngram_embedding.shards.0");
    if has_table(&sharded_0) {
        if config.split_ngram_parts == 0 {
            return Err(ModelError::InvalidShape(
                "PLE sharded layout requires split_ngram_parts >= 1".into(),
            ));
        }
        let prefixes = (0..config.split_ngram_parts)
            .map(|idx| format!("{emb_prefix}.ngram_embedding.shards.{idx}"))
            .collect();
        return Ok((prefixes, false));
    }
    let fitq_shard_0 = format!("{emb_prefix}.ngram_embedding.shard_0");
    if has_table(&fitq_shard_0) {
        if config.split_ngram_parts == 0 {
            return Err(ModelError::InvalidShape(
                "PLE sharded layout requires split_ngram_parts >= 1".into(),
            ));
        }
        let prefixes = (0..config.split_ngram_parts)
            .map(|idx| format!("{emb_prefix}.ngram_embedding.shard_{idx}"))
            .collect();
        return Ok((prefixes, false));
    }
    let per_head_0 = format!("{emb_prefix}.ngram_embedding.0");
    if has_table(&per_head_0) {
        let total_heads = config.ngram_size.saturating_sub(1) * config.heads_per_ngram;
        if total_heads == 0 {
            return Err(ModelError::InvalidShape(
                "PLE per-head layout requires ngram_size >= 2 and heads_per_ngram >= 1".into(),
            ));
        }
        let prefixes = (0..total_heads)
            .map(|idx| format!("{emb_prefix}.ngram_embedding.{idx}"))
            .collect();
        return Ok((prefixes, true));
    }
    Err(ModelError::MissingWeight(format!(
        "{sharded_0}.weight (or {fitq_shard_0}.weight / {per_head_0}.weight); checkpoint appears to have stripped PLE tables"
    )))
}

fn resolve_shard_slot(
    shard_offsets: &[usize],
    shard_count: usize,
    global_id: usize,
) -> Result<(usize, usize), ModelError> {
    let total_rows = shard_offsets.last().copied().unwrap_or(0);
    if global_id >= total_rows {
        return Err(ModelError::InvalidShape(format!(
            "PLE global id {global_id} out of bounds for {total_rows} backing rows"
        )));
    }
    let shard_idx = shard_offsets
        .partition_point(|&off| off <= global_id)
        .saturating_sub(1);
    if shard_idx >= shard_count {
        return Err(ModelError::InvalidShape(format!(
            "PLE shard index {shard_idx} out of bounds for {shard_count} shards"
        )));
    }
    Ok((shard_idx, global_id - shard_offsets[shard_idx]))
}

fn lookup_ram(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &[EmbeddingWeights],
    flat_ids: &[usize],
    seq_len: usize,
    ple_embed_dim: usize,
) -> Result<Tensor, ModelError> {
    if (1..=32).contains(&seq_len)
        && let Some(fast) = lookup_ram_small_batch_cpu(
            backend,
            shard_offsets,
            shards,
            flat_ids,
            seq_len,
            ple_embed_dim,
        )?
    {
        return Ok(fast);
    }
    if (1..=32).contains(&seq_len)
        && let Some(fast) = lookup_ram_small_batch(
            backend,
            shard_offsets,
            shards,
            flat_ids,
            seq_len,
            ple_embed_dim,
        )?
    {
        return Ok(fast);
    }
    let mut per_shard: BTreeMap<usize, (Vec<usize>, Vec<i32>)> = BTreeMap::new();
    for (flat_pos, &global_id) in flat_ids.iter().enumerate() {
        let (shard_idx, local_id) = resolve_shard_slot(shard_offsets, shards.len(), global_id)?;
        let entry = per_shard.entry(shard_idx).or_default();
        entry.0.push(flat_pos);
        entry.1.push(to_i32(local_id)?);
    }

    let mut chunks = Vec::with_capacity(per_shard.len());
    let mut inv_perm = vec![0_i32; flat_ids.len()];
    let mut packed_idx = 0usize;
    for (shard_idx, (positions, local_ids)) in per_shard {
        let shard = shards.get(shard_idx).ok_or_else(|| {
            ModelError::InvalidShape(format!("PLE shard index {shard_idx} out of bounds"))
        })?;
        let count = local_ids.len();
        let idx_t = backend.tensor_from_i32(&local_ids, &TensorShape::new(vec![count]))?;
        chunks.push(shard.forward(backend, &idx_t)?);
        for flat_pos in positions {
            inv_perm[flat_pos] = to_i32(packed_idx)?;
            packed_idx += 1;
        }
    }

    let gathered = concat_axis(backend, &chunks, 0)?;
    let inv_t = backend.tensor_from_i32(&inv_perm, &TensorShape::new(vec![inv_perm.len()]))?;
    let flat = backend.take_axis(&gathered, &inv_t, 0)?;
    Ok(backend.reshape(&flat, &[1, to_i32(seq_len)?, to_i32(ple_embed_dim)?])?)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CpuQuantLayout<'a> {
    bits: i32,
    group_size: i32,
    mode: &'a str,
    w_cols: usize,
    s_cols: usize,
    w_dt: RawDType,
    s_dt: RawDType,
    has_b: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CpuFitqLayout {
    kind: Option<(TrellisCode, usize)>,
    d_cols: usize,
    d_dt: RawDType,
}

/// Unified-memory CPU row gather for small decode batches (`seq_len <= 16`).
///
/// Copies only the `<= 128` requested quantized rows (`~16 KB` total) directly from evaluated
/// contiguous shard tensors on CPU and submits a single tiny `dequantize_affine` / `fitq_decode`
/// op. Avoids binding dozens of `100 MB` PLE shard `MTLBuffer`s on MLX's Metal 3 queue, which
/// otherwise triggers a 200+ ms Metal 3 <-> Metal 4 cross-queue residency eviction storm.
#[allow(clippy::too_many_lines)]
fn lookup_ram_small_batch_cpu(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &[EmbeddingWeights],
    flat_ids: &[usize],
    seq_len: usize,
    ple_embed_dim: usize,
) -> Result<Option<Tensor>, ModelError> {
    if flat_ids.is_empty() {
        return Ok(None);
    }
    let n = flat_ids.len();
    match shards.first() {
        Some(EmbeddingWeights::Quantized { .. }) => {
            let mut w_bytes = Vec::new();
            let mut s_bytes = Vec::new();
            let mut b_bytes = Vec::new();
            let mut layout: Option<CpuQuantLayout<'_>> = None;
            for &global_id in flat_ids {
                let (sid, local) = resolve_shard_slot(shard_offsets, shards.len(), global_id)?;
                let Some(EmbeddingWeights::Quantized {
                    weight,
                    scales,
                    biases,
                    bits,
                    group_size,
                    mode,
                }) = shards.get(sid)
                else {
                    return Ok(None);
                };
                let row = [to_i32(local)?];
                let Some(w_dt) = backend.append_rows_raw_bytes(weight, &row, &mut w_bytes)? else {
                    return Ok(None);
                };
                let Some(s_dt) = backend.append_rows_raw_bytes(scales, &row, &mut s_bytes)? else {
                    return Ok(None);
                };
                let has_b = if let Some(b) = biases.as_ref() {
                    let Some(b_dt) = backend.append_rows_raw_bytes(b, &row, &mut b_bytes)? else {
                        return Ok(None);
                    };
                    if b_dt != s_dt {
                        return Ok(None);
                    }
                    true
                } else {
                    false
                };
                let w_cols = weight.shape().get(1).copied().unwrap_or(0);
                let s_cols = scales.shape().get(1).copied().unwrap_or(0);
                if w_cols == 0 || s_cols == 0 {
                    return Ok(None);
                }
                let cur = CpuQuantLayout {
                    bits: *bits,
                    group_size: *group_size,
                    mode: mode.as_str(),
                    w_cols,
                    s_cols,
                    w_dt,
                    s_dt,
                    has_b,
                };
                if let Some(prev) = layout {
                    if prev != cur {
                        return Ok(None);
                    }
                } else {
                    layout = Some(cur);
                }
            }
            let Some(l) = layout else {
                return Ok(None);
            };
            let out_shape = [1, to_i32(seq_len)?, to_i32(ple_embed_dim)?];
            let w_row_bytes = if n > 0 && w_bytes.len().is_multiple_of(n) {
                w_bytes.len() / n
            } else {
                0
            };
            let spec = CpuAffineSpec {
                mode: l.mode,
                bits: l.bits,
                group_size: l.group_size,
                s_dt: l.s_dt,
                b_dt: l.has_b.then_some(l.s_dt),
                w_row_bytes,
                n_groups: l.s_cols,
                preserve_f16: true,
            };
            Ok(Some(decode_affine_ram_rows(
                backend, &spec, n, l.w_cols, l.w_dt, &w_bytes, &s_bytes, &b_bytes, &out_shape,
            )?))
        }
        Some(EmbeddingWeights::Dense(_)) => {
            let mut w_bytes = Vec::new();
            let mut layout: Option<(usize, RawDType)> = None;
            for &global_id in flat_ids {
                let (sid, local) = resolve_shard_slot(shard_offsets, shards.len(), global_id)?;
                let Some(EmbeddingWeights::Dense(weight)) = shards.get(sid) else {
                    return Ok(None);
                };
                let row = [to_i32(local)?];
                let Some(w_dt) = backend.append_rows_raw_bytes(weight, &row, &mut w_bytes)? else {
                    return Ok(None);
                };
                let cols = weight.shape().get(1).copied().unwrap_or(0);
                if cols == 0 {
                    return Ok(None);
                }
                if let Some(prev) = layout {
                    if prev != (cols, w_dt) {
                        return Ok(None);
                    }
                } else {
                    layout = Some((cols, w_dt));
                }
            }
            let Some((cols, w_dt)) = layout else {
                return Ok(None);
            };
            if n.saturating_mul(cols) == seq_len.saturating_mul(ple_embed_dim) {
                return Ok(Some(backend.tensor_from_raw_bytes(
                    &w_bytes,
                    &TensorShape::new(vec![1, seq_len, ple_embed_dim]),
                    w_dt,
                )?));
            }
            let flat =
                backend.tensor_from_raw_bytes(&w_bytes, &TensorShape::new(vec![n, cols]), w_dt)?;
            Ok(Some(backend.reshape(
                &flat,
                &[1, to_i32(seq_len)?, to_i32(ple_embed_dim)?],
            )?))
        }
        Some(EmbeddingWeights::Int8Row { .. } | EmbeddingWeights::PackedRow { .. }) => {
            let mut d_bytes = Vec::new();
            let mut rs_bytes = Vec::new();
            let mut layout: Option<CpuFitqLayout> = None;
            for &global_id in flat_ids {
                let (sid, local) = resolve_shard_slot(shard_offsets, shards.len(), global_id)?;
                let row = [to_i32(local)?];
                let (data, rscale, kind) = match shards.get(sid) {
                    Some(EmbeddingWeights::Int8Row { q, rscale }) => (q, rscale, None),
                    Some(EmbeddingWeights::PackedRow {
                        code,
                        cols,
                        words,
                        rscale,
                        ..
                    }) => (words, rscale, Some((*code, *cols))),
                    _ => return Ok(None),
                };
                let Some(d_dt) = backend.append_rows_raw_bytes(data, &row, &mut d_bytes)? else {
                    return Ok(None);
                };
                let Some(rs_dt) = backend.append_rows_raw_bytes(rscale, &row, &mut rs_bytes)?
                else {
                    return Ok(None);
                };
                if rs_dt != RawDType::F32 {
                    return Ok(None);
                }
                let d_cols = data.shape().get(1).copied().unwrap_or(0);
                if d_cols == 0 {
                    return Ok(None);
                }
                let cur = CpuFitqLayout { kind, d_cols, d_dt };
                if let Some(prev) = layout {
                    if prev != cur {
                        return Ok(None);
                    }
                } else {
                    layout = Some(cur);
                }
            }
            let Some(l) = layout else {
                return Ok(None);
            };
            let out_shape = [1, to_i32(seq_len)?, to_i32(ple_embed_dim)?];
            Ok(Some(decode_fitq_ram_rows(
                backend, l.kind, &d_bytes, &rs_bytes, n, l.d_cols, l.d_dt, &out_shape,
            )?))
        }
        None => Ok(None),
    }
}

fn lookup_ram_small_batch(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &[EmbeddingWeights],
    flat_ids: &[usize],
    seq_len: usize,
    ple_embed_dim: usize,
) -> Result<Option<Tensor>, ModelError> {
    if matches!(
        shards.first(),
        Some(EmbeddingWeights::Int8Row { .. } | EmbeddingWeights::PackedRow { .. })
    ) {
        return lookup_ram_small_batch_fitq(
            backend,
            shard_offsets,
            shards,
            flat_ids,
            seq_len,
            ple_embed_dim,
        );
    }
    let mut per_shard: BTreeMap<usize, (Vec<usize>, Vec<i32>)> = BTreeMap::new();
    for (flat_pos, &global_id) in flat_ids.iter().enumerate() {
        let (shard_idx, local_usize) = resolve_shard_slot(shard_offsets, shards.len(), global_id)?;
        let entry = per_shard.entry(shard_idx).or_default();
        entry.0.push(flat_pos);
        entry.1.push(to_i32(local_usize)?);
    }
    let mut w_rows = Vec::with_capacity(per_shard.len());
    let mut s_rows = Vec::with_capacity(per_shard.len());
    let mut b_rows = Vec::with_capacity(per_shard.len());
    let mut inv_perm = vec![0_i32; flat_ids.len()];
    let mut packed_idx = 0usize;
    let mut spec: Option<(i32, i32, &str, bool)> = None;
    for (shard_idx, (positions, local_ids)) in per_shard {
        let shard = shards.get(shard_idx).ok_or_else(|| {
            ModelError::InvalidShape(format!("PLE shard index {shard_idx} out of bounds"))
        })?;
        let (wr, sr, br, gs, bits, mode) = if local_ids.len() == 1 {
            let Some(parts) = shard.slice_quantized_row(backend, local_ids[0])? else {
                return Ok(None);
            };
            parts
        } else {
            let idx_t =
                backend.tensor_from_i32(&local_ids, &TensorShape::new(vec![local_ids.len()]))?;
            let Some(parts) = shard.take_quantized_rows(backend, &idx_t)? else {
                return Ok(None);
            };
            parts
        };
        let has_bias = br.is_some();
        if let Some(prev) = spec {
            if prev != (gs, bits, mode, has_bias) {
                return Ok(None);
            }
        } else {
            spec = Some((gs, bits, mode, has_bias));
        }
        w_rows.push(wr);
        s_rows.push(sr);
        if let Some(b) = br {
            b_rows.push(b);
        }
        for flat_pos in positions {
            inv_perm[flat_pos] = to_i32(packed_idx)?;
            packed_idx += 1;
        }
    }
    let Some((group_size, bits, mode, has_bias)) = spec else {
        return Ok(None);
    };
    let w_cat = concat_axis(backend, &w_rows, 0)?;
    let s_cat = concat_axis(backend, &s_rows, 0)?;
    let b_cat = if has_bias {
        Some(concat_axis(backend, &b_rows, 0)?)
    } else {
        None
    };
    let deq = backend.dequantize_affine(
        &w_cat,
        &s_cat,
        b_cat.as_ref(),
        QuantArgs {
            group_size,
            bits,
            mode,
        },
    )?;
    let needs_perm = inv_perm
        .iter()
        .enumerate()
        .any(|(i, &p)| p != i32::try_from(i).unwrap_or(-1));
    let flat = if needs_perm {
        let inv_t = backend.tensor_from_i32(&inv_perm, &TensorShape::new(vec![inv_perm.len()]))?;
        backend.take_axis(&deq, &inv_t, 0)?
    } else {
        deq
    };
    Ok(Some(backend.reshape(
        &flat,
        &[1, to_i32(seq_len)?, to_i32(ple_embed_dim)?],
    )?))
}

fn lookup_ram_small_batch_fitq(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &[EmbeddingWeights],
    flat_ids: &[usize],
    seq_len: usize,
    ple_embed_dim: usize,
) -> Result<Option<Tensor>, ModelError> {
    if flat_ids.is_empty() {
        return Ok(None);
    }
    let mut data_rows = Vec::with_capacity(flat_ids.len());
    let mut rs_rows = Vec::with_capacity(flat_ids.len());
    let mut kind: Option<Option<(TrellisCode, usize)>> = None;
    for &global_id in flat_ids {
        let (shard_idx, local_usize) = resolve_shard_slot(shard_offsets, shards.len(), global_id)?;
        let shard = shards.get(shard_idx).ok_or_else(|| {
            ModelError::InvalidShape(format!("PLE shard index {shard_idx} out of bounds"))
        })?;
        let Some((dr, rs, row_kind)) = shard.slice_fitq_row(backend, to_i32(local_usize)?)? else {
            return Ok(None);
        };
        if let Some(prev) = kind {
            if prev != row_kind {
                return Ok(None);
            }
        } else {
            kind = Some(row_kind);
        }
        data_rows.push(dr);
        rs_rows.push(rs);
    }
    let Some(row_kind) = kind else {
        return Ok(None);
    };
    let data_cat = concat_axis(backend, &data_rows, 0)?;
    let rs_cat = concat_axis(backend, &rs_rows, 0)?;
    let iota: Vec<i32> = (0..flat_ids.len()).map(to_i32).collect::<Result<_, _>>()?;
    let idx_t = backend.tensor_from_i32(&iota, &TensorShape::new(vec![flat_ids.len()]))?;
    let flat = match row_kind {
        None => backend.fitq_decode_int8row(&data_cat, &rs_cat, &idx_t)?,
        Some((code, cols)) => {
            backend.fitq_decode_packedrow(&data_cat, &rs_cat, &idx_t, cols, code.code_id())?
        }
    };
    Ok(Some(backend.reshape(
        &flat,
        &[1, to_i32(seq_len)?, to_i32(ple_embed_dim)?],
    )?))
}

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}
