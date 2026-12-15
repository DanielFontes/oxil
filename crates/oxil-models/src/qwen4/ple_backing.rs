//! Storage backing (`Ram` vs zero-copy NVMe `Mmap`) for Qwen4 Per-Layer Embedding (PLE) tables.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use oxil_backend::{ComputeBackend, MlxBackend, QuantArgs, Tensor, TensorShape};

use crate::ModelError;
use crate::config::{QuantizationMap, Qwen4MoeTextConfig};
use crate::mmap_weights::{MmapQuantizedTable, gather_sharded_rows};
use crate::qwen4::hypic_probe::concat_axis;
use crate::qwen4::ple_config::ResolvedPleBacking;
use crate::row_cache::{QuantizedRowCache, RowCacheStats};
use crate::weights::{EmbeddingWeights, WeightStore};

/// Underlying storage for PLE n-gram embedding tables (`Ram` or `Mmap`).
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
}

impl PleBacking {
    /// Loads PLE tables in either sharded (`shards.0..N-1`) or per-head (`0..15`) key layout.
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
        let all_quantized = prefixes
            .iter()
            .all(|p| store.contains(&format!("{p}.scales")));
        if backing == ResolvedPleBacking::Mmap && !all_quantized {
            return Err(ModelError::UnsupportedFormat(
                "PLE mmap offload requires quantized PLE shards (with `.scales`); \
                 this checkpoint keeps the 20B PLE table unquantized (~41 GB BF16, e.g. `-ngram-mtp`). \
                 Use a standard quantized checkpoint (such as `oQ3h-mtp` / `oQ2.5h-mtp`) or pass \
                 `--ple-offload ram` explicitly on a 96+ GB Mac."
                    .into(),
            ));
        }
        let use_mmap = backing == ResolvedPleBacking::Mmap;

        if use_mmap {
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
        matches!(self, Self::Mmap { .. })
    }

    pub(super) fn total_rows(&self) -> usize {
        let offsets = match self {
            Self::Ram { shard_offsets, .. } | Self::Mmap { shard_offsets, .. } => shard_offsets,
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
            _ => None,
        }
    }

    pub(super) fn cache_stats(&self) -> Option<RowCacheStats> {
        match self {
            Self::Ram { .. } => None,
            Self::Mmap { cache, .. } => {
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
                let flat = {
                    let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
                    gather_sharded_rows(backend, tables, &lookups, Some(&mut guard))?
                };
                Ok(backend.reshape(&flat, &[1, to_i32(seq_len)?, to_i32(ple_embed_dim)?])?)
            }
        }
    }
}

fn resolve_table_prefixes(
    store: &WeightStore,
    emb_prefix: &str,
    config: &Qwen4MoeTextConfig,
) -> Result<(Vec<String>, bool), ModelError> {
    let sharded_0 = format!("{emb_prefix}.ngram_embedding.shards.0.weight");
    if store.contains(&sharded_0) {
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
    let per_head_0 = format!("{emb_prefix}.ngram_embedding.0.weight");
    if store.contains(&per_head_0) {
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
        "{sharded_0} (or {per_head_0}); checkpoint appears to have stripped PLE tables"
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
    if (1..=8).contains(&seq_len)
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

fn lookup_ram_small_batch(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &[EmbeddingWeights],
    flat_ids: &[usize],
    seq_len: usize,
    ple_embed_dim: usize,
) -> Result<Option<Tensor>, ModelError> {
    let mut w_rows = Vec::with_capacity(flat_ids.len());
    let mut s_rows = Vec::with_capacity(flat_ids.len());
    let mut b_rows = Vec::with_capacity(flat_ids.len());
    let mut spec: Option<(i32, i32, &str, bool)> = None;
    for &global_id in flat_ids {
        let (shard_idx, local_usize) = resolve_shard_slot(shard_offsets, shards.len(), global_id)?;
        let shard = shards.get(shard_idx).ok_or_else(|| {
            ModelError::InvalidShape(format!("PLE shard index {shard_idx} out of bounds"))
        })?;
        let local_id = to_i32(local_usize)?;
        let Some((wr, sr, br, gs, bits, mode)) = shard.slice_quantized_row(backend, local_id)?
        else {
            return Ok(None);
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
    let flat = backend.dequantize_affine(
        &w_cat,
        &s_cat,
        b_cat.as_ref(),
        QuantArgs {
            group_size,
            bits,
            mode,
        },
    )?;
    Ok(Some(backend.reshape(
        &flat,
        &[1, to_i32(seq_len)?, to_i32(ple_embed_dim)?],
    )?))
}

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}
