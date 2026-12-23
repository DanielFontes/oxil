//! Storage backing (`Ram` vs zero-copy NVMe `Mmap`) for Qwen4 Per-Layer Embedding (PLE) tables.

use std::sync::{Mutex, PoisonError};

use oxil_backend::{ComputeBackend, MlxBackend, Tensor};

use crate::ModelError;
use crate::config::{QuantizationMap, Qwen4MoeTextConfig};
use crate::fitq::{MmapFitqTable, gather_sharded_fitq_rows_shaped};
use crate::mmap_vq::{
    MmapVqTable, gather_sharded_vq_rows_inline_u16, gather_sharded_vq_rows_shaped,
};
use crate::mmap_weights::{
    MmapQuantizedTable, gather_sharded_rows_shaped, try_gather_sharded_rows_inline_u16,
};
use crate::qwen4::ple_config::ResolvedPleBacking;
use crate::qwen4::ple_ram::{lookup_ram, lookup_ram_inline_u16};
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
    MmapVq {
        shard_offsets: Vec<usize>,
        tables: Vec<MmapVqTable>,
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
        if !store.is_fitq()
            && prefixes
                .iter()
                .all(|p| store.contains(&format!("{p}.vq_codes")))
        {
            let mut tables = Vec::with_capacity(prefixes.len());
            let mut shard_offsets = Vec::with_capacity(prefixes.len() + 1);
            shard_offsets.push(0usize);
            let mut running = 0usize;
            for prefix in &prefixes {
                let tbl = store.open_mmap_vq_table(prefix)?;
                running = running
                    .checked_add(tbl.num_rows())
                    .ok_or_else(|| ModelError::InvalidShape("PLE total rows overflow".into()))?;
                shard_offsets.push(running);
                tables.push(tbl);
            }
            let max_row_bytes = tables
                .iter()
                .map(MmapVqTable::packed_row_bytes)
                .max()
                .unwrap_or(0);
            let cache = QuantizedRowCache::new(row_cache_bytes, max_row_bytes);
            return Ok(Self::MmapVq {
                shard_offsets,
                tables,
                cache: Mutex::new(cache),
                per_head_layout,
            });
        }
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
        matches!(
            self,
            Self::Mmap { .. } | Self::MmapFitq { .. } | Self::MmapVq { .. }
        )
    }

    pub(super) fn total_rows(&self) -> usize {
        let offsets = match self {
            Self::Ram { shard_offsets, .. }
            | Self::Mmap { shard_offsets, .. }
            | Self::MmapFitq { shard_offsets, .. }
            | Self::MmapVq { shard_offsets, .. } => shard_offsets,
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
            Self::MmapVq {
                tables,
                per_head_layout: true,
                ..
            } => Some(tables.iter().map(MmapVqTable::num_rows).collect()),
            _ => None,
        }
    }

    pub(super) fn cache_stats(&self) -> Option<RowCacheStats> {
        match self {
            Self::Ram { .. } => None,
            Self::Mmap { cache, .. }
            | Self::MmapFitq { cache, .. }
            | Self::MmapVq { cache, .. } => {
                let guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
                Some(guard.stats())
            }
        }
    }

    /// Fast zero-MLX CPU gather + dequantization into a flat `Vec<u16>` (`BF16`/`F16`) for
    /// Direct Metal steps (`1..=512` for `Ram`, `1..=32` for `Mmap`/`MmapVq`). Returns `Ok(None)`
    /// to fall back to `lookup`.
    pub(super) fn lookup_inline_u16(
        &self,
        backend: &MlxBackend,
        flat_ids: &[usize],
        seq_len: usize,
        ple_embed_dim: usize,
    ) -> Result<Option<(Vec<u16>, bool)>, ModelError> {
        let max_inline = match self {
            Self::Ram { .. } => 512,
            Self::Mmap { .. } | Self::MmapVq { .. } => 32,
            Self::MmapFitq { .. } => 0,
        };
        if seq_len == 0 || seq_len > max_inline || flat_ids.is_empty() {
            return Ok(None);
        }
        let expected_elems = seq_len.saturating_mul(ple_embed_dim);
        match self {
            Self::Ram {
                shard_offsets,
                shards,
                ..
            } => lookup_ram_inline_u16(backend, shard_offsets, shards, flat_ids, expected_elems),
            Self::Mmap {
                shard_offsets,
                tables,
                cache,
                ..
            } => {
                let mut lookups = Vec::with_capacity(flat_ids.len());
                for &global_id in flat_ids {
                    lookups.push(resolve_shard_slot(shard_offsets, tables.len(), global_id)?);
                }
                let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
                try_gather_sharded_rows_inline_u16(
                    tables,
                    &lookups,
                    Some(&mut guard),
                    expected_elems,
                )
            }
            Self::MmapFitq { .. } => Ok(None),
            Self::MmapVq {
                shard_offsets,
                tables,
                cache,
                ..
            } => {
                let mut lookups = Vec::with_capacity(flat_ids.len());
                for &global_id in flat_ids {
                    lookups.push(resolve_shard_slot(shard_offsets, tables.len(), global_id)?);
                }
                let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
                Ok(Some(gather_sharded_vq_rows_inline_u16(
                    tables,
                    &lookups,
                    Some(&mut guard),
                    expected_elems,
                )?))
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
            Self::MmapVq {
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
                gather_sharded_vq_rows_shaped(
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
        store.contains(&format!("{base}.weight"))
            || store.contains(&format!("{base}.vq_codes"))
            || (store.is_fitq() && store.contains(base))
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

pub(super) fn resolve_shard_slot(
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

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}
