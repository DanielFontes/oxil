//! RAM-resident PLE embedding lookup paths (zero-MLX inline `Vec<u16>`, CPU gather, and MLX fallback).

use std::collections::BTreeMap;

use oxil_backend::{MlxBackend, QuantArgs, RawDType, Tensor, TensorShape};

use crate::ModelError;
use crate::fitq::{TrellisCode, decode_fitq_ram_rows};
use crate::mmap_weights::{CpuAffineSpec, decode_affine_ram_rows, try_dequantize_affine_cpu_u16};
use crate::qwen4::hypic_probe::concat_axis;
use crate::qwen4::ple_backing::resolve_shard_slot;
use crate::weights::EmbeddingWeights;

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

pub(super) fn lookup_ram(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &[EmbeddingWeights],
    flat_ids: &[usize],
    seq_len: usize,
    ple_embed_dim: usize,
) -> Result<Tensor, ModelError> {
    if (1..=2048).contains(&seq_len)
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

pub(super) fn lookup_ram_inline_u16(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &[EmbeddingWeights],
    flat_ids: &[usize],
    expected_elems: usize,
) -> Result<Option<(Vec<u16>, bool)>, ModelError> {
    let n = flat_ids.len();
    match shards.first() {
        Some(EmbeddingWeights::Quantized { .. }) => {
            let Some((l, w_bytes, s_bytes, b_bytes)) =
                collect_ram_quant_rows(backend, shard_offsets, shards, flat_ids)?
            else {
                return Ok(None);
            };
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
            Ok(
                try_dequantize_affine_cpu_u16(&spec, n, &w_bytes, &s_bytes, &b_bytes)
                    .filter(|(out, _)| out.len() == expected_elems),
            )
        }
        Some(EmbeddingWeights::Dense(_)) => {
            let Some((cols, w_dt, w_bytes)) =
                collect_ram_dense_rows(backend, shard_offsets, shards, flat_ids)?
            else {
                return Ok(None);
            };
            if !matches!(w_dt, RawDType::Bf16 | RawDType::F16)
                || n.saturating_mul(cols) != expected_elems
                || w_bytes.len() != expected_elems.saturating_mul(2)
            {
                return Ok(None);
            }
            let out: Vec<u16> = w_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            Ok(Some((out, w_dt == RawDType::F16)))
        }
        _ => Ok(None),
    }
}

#[allow(clippy::type_complexity)]
fn collect_ram_quant_rows<'a>(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &'a [EmbeddingWeights],
    flat_ids: &[usize],
) -> Result<Option<(CpuQuantLayout<'a>, Vec<u8>, Vec<u8>, Vec<u8>)>, ModelError> {
    if flat_ids.len() > 8 {
        return collect_ram_quant_rows_batched(backend, shard_offsets, shards, flat_ids);
    }
    let (mut w_bytes, mut s_bytes, mut b_bytes) = (Vec::new(), Vec::new(), Vec::new());
    let mut layout: Option<CpuQuantLayout<'a>> = None;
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
        if layout.is_some_and(|prev| prev != cur) {
            return Ok(None);
        }
        layout = Some(cur);
    }
    Ok(layout.map(|l| (l, w_bytes, s_bytes, b_bytes)))
}

#[allow(clippy::type_complexity)]
fn collect_ram_quant_rows_batched<'a>(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &'a [EmbeddingWeights],
    flat_ids: &[usize],
) -> Result<Option<(CpuQuantLayout<'a>, Vec<u8>, Vec<u8>, Vec<u8>)>, ModelError> {
    let n = flat_ids.len();
    let mut per_shard: BTreeMap<usize, (Vec<usize>, Vec<i32>)> = BTreeMap::new();
    for (pos, &global_id) in flat_ids.iter().enumerate() {
        let (sid, local) = resolve_shard_slot(shard_offsets, shards.len(), global_id)?;
        let entry = per_shard.entry(sid).or_default();
        entry.0.push(pos);
        entry.1.push(to_i32(local)?);
    }
    let mut layout: Option<CpuQuantLayout<'a>> = None;
    let (mut w_rb, mut s_rb) = (0usize, 0usize);
    let (mut w_out, mut s_out, mut b_out) = (Vec::new(), Vec::new(), Vec::new());
    let (mut w_tmp, mut s_tmp, mut b_tmp) = (Vec::new(), Vec::new(), Vec::new());
    for (sid, (positions, local_ids)) in per_shard {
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
        w_tmp.clear();
        s_tmp.clear();
        b_tmp.clear();
        let Some(w_dt) = backend.append_rows_raw_bytes(weight, &local_ids, &mut w_tmp)? else {
            return Ok(None);
        };
        let Some(s_dt) = backend.append_rows_raw_bytes(scales, &local_ids, &mut s_tmp)? else {
            return Ok(None);
        };
        let has_b = if let Some(b) = biases.as_ref() {
            let Some(b_dt) = backend.append_rows_raw_bytes(b, &local_ids, &mut b_tmp)? else {
                return Ok(None);
            };
            if b_dt != s_dt {
                return Ok(None);
            }
            true
        } else {
            false
        };
        let cnt = positions.len();
        let w_cols = weight.shape().get(1).copied().unwrap_or(0);
        let s_cols = scales.shape().get(1).copied().unwrap_or(0);
        if cnt == 0
            || w_cols == 0
            || s_cols == 0
            || !w_tmp.len().is_multiple_of(cnt)
            || !s_tmp.len().is_multiple_of(cnt)
            || (has_b && b_tmp.len() != s_tmp.len())
        {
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
            if prev != cur || w_tmp.len() != cnt * w_rb || s_tmp.len() != cnt * s_rb {
                return Ok(None);
            }
        } else {
            w_rb = w_tmp.len() / cnt;
            s_rb = s_tmp.len() / cnt;
            w_out = vec![0u8; n * w_rb];
            s_out = vec![0u8; n * s_rb];
            if has_b {
                b_out = vec![0u8; n * s_rb];
            }
            layout = Some(cur);
        }
        for (k, &pos) in positions.iter().enumerate() {
            w_out[pos * w_rb..(pos + 1) * w_rb].copy_from_slice(&w_tmp[k * w_rb..(k + 1) * w_rb]);
            s_out[pos * s_rb..(pos + 1) * s_rb].copy_from_slice(&s_tmp[k * s_rb..(k + 1) * s_rb]);
            if has_b {
                b_out[pos * s_rb..(pos + 1) * s_rb]
                    .copy_from_slice(&b_tmp[k * s_rb..(k + 1) * s_rb]);
            }
        }
    }
    Ok(layout.map(|l| (l, w_out, s_out, b_out)))
}

fn collect_ram_dense_rows(
    backend: &MlxBackend,
    shard_offsets: &[usize],
    shards: &[EmbeddingWeights],
    flat_ids: &[usize],
) -> Result<Option<(usize, RawDType, Vec<u8>)>, ModelError> {
    if flat_ids.len() > 8 {
        let n = flat_ids.len();
        let mut per_shard: BTreeMap<usize, (Vec<usize>, Vec<i32>)> = BTreeMap::new();
        for (pos, &global_id) in flat_ids.iter().enumerate() {
            let (sid, local) = resolve_shard_slot(shard_offsets, shards.len(), global_id)?;
            let entry = per_shard.entry(sid).or_default();
            entry.0.push(pos);
            entry.1.push(to_i32(local)?);
        }
        let mut layout: Option<(usize, RawDType)> = None;
        let mut rb = 0usize;
        let (mut w_out, mut w_tmp) = (Vec::new(), Vec::new());
        for (sid, (positions, local_ids)) in per_shard {
            let Some(EmbeddingWeights::Dense(weight)) = shards.get(sid) else {
                return Ok(None);
            };
            w_tmp.clear();
            let Some(w_dt) = backend.append_rows_raw_bytes(weight, &local_ids, &mut w_tmp)? else {
                return Ok(None);
            };
            let cnt = positions.len();
            let cols = weight.shape().get(1).copied().unwrap_or(0);
            if cnt == 0 || cols == 0 || !w_tmp.len().is_multiple_of(cnt) {
                return Ok(None);
            }
            if let Some(prev) = layout {
                if prev != (cols, w_dt) || w_tmp.len() != cnt * rb {
                    return Ok(None);
                }
            } else {
                rb = w_tmp.len() / cnt;
                w_out = vec![0u8; n * rb];
                layout = Some((cols, w_dt));
            }
            for (k, &pos) in positions.iter().enumerate() {
                w_out[pos * rb..(pos + 1) * rb].copy_from_slice(&w_tmp[k * rb..(k + 1) * rb]);
            }
        }
        return Ok(layout.map(|(cols, dt)| (cols, dt, w_out)));
    }
    let mut w_bytes = Vec::new();
    let mut layout: Option<(usize, RawDType)> = None;
    for &global_id in flat_ids {
        let (sid, local) = resolve_shard_slot(shard_offsets, shards.len(), global_id)?;
        let Some(EmbeddingWeights::Dense(weight)) = shards.get(sid) else {
            return Ok(None);
        };
        let Some(w_dt) = backend.append_rows_raw_bytes(weight, &[to_i32(local)?], &mut w_bytes)?
        else {
            return Ok(None);
        };
        let cols = weight.shape().get(1).copied().unwrap_or(0);
        if cols == 0 || layout.is_some_and(|prev| prev != (cols, w_dt)) {
            return Ok(None);
        }
        layout = Some((cols, w_dt));
    }
    Ok(layout.map(|(cols, dt)| (cols, dt, w_bytes)))
}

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
            let Some((l, w_bytes, s_bytes, b_bytes)) =
                collect_ram_quant_rows(backend, shard_offsets, shards, flat_ids)?
            else {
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
            let Some((cols, w_dt, w_bytes)) =
                collect_ram_dense_rows(backend, shard_offsets, shards, flat_ids)?
            else {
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
                if layout.is_some_and(|prev| prev != cur) {
                    return Ok(None);
                }
                layout = Some(cur);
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
        if spec.is_some_and(|prev| prev != (gs, bits, mode, has_bias)) {
            return Ok(None);
        }
        spec = Some((gs, bits, mode, has_bias));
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
        if kind.is_some_and(|prev| prev != row_kind) {
            return Ok(None);
        }
        kind = Some(row_kind);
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
