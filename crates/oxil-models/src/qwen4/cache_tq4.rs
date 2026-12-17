//! Preallocated zero-copy `Block-H64` `TurboQuant` 4-bit KV cache buffer management.

use oxil_backend::{MlxBackend, Tensor, Tq4Tensor};

use crate::ModelError;
use crate::config::Qwen4MoeTextConfig;
use crate::qwen4::cache::AttentionLayerCache;

const TQ4_ALLOC_STEP: usize = 256;

/// Live KV cache precision mode for `Qwen4-35B-A3B` softmax attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvQuantMode {
    /// Full-precision BF16 preallocated KV buffers (`16 bits/dim`).
    #[default]
    Bf16,
    /// `Block-H64` `TurboQuant` 4-bit KV (`4.25 bits/dim`, `3.765x` smaller) with fused
    /// Hadamard-domain Metal attention.
    TurboQuant4,
}

/// Appends packed `new_tq` (`[B, n_kv, add_len, D/2]` uint8 + `[B, n_kv, add_len, D/64]` fp16)
/// in-place into preallocated `existing`, growing in `TQ4_ALLOC_STEP` (256) increments.
pub(crate) fn append_tq4_4d(
    backend: &MlxBackend,
    existing: Option<Tq4Tensor>,
    new_tq: &Tq4Tensor,
    prev_len: usize,
    new_len: usize,
) -> Result<Tq4Tensor, ModelError> {
    let cs = new_tq.codes.shape();
    let ss = new_tq.scales.shape();
    let b = cs.first().copied().unwrap_or(1);
    let n_kv = cs.get(1).copied().unwrap_or(1);
    let c_dim = cs.get(3).copied().unwrap_or(128);
    let s_dim = ss.get(3).copied().unwrap_or(4);

    let (old_codes, old_scales) = match existing {
        Some(buf) => (Some(buf.codes), Some(buf.scales)),
        None => (None, None),
    };
    let codes = append_axis2_4d(
        backend,
        old_codes,
        &new_tq.codes,
        prev_len,
        new_len,
        (b, n_kv, c_dim),
        TQ4_ALLOC_STEP,
    )?;
    let scales = append_axis2_4d(
        backend,
        old_scales,
        &new_tq.scales,
        prev_len,
        new_len,
        (b, n_kv, s_dim),
        TQ4_ALLOC_STEP,
    )?;
    Ok(Tq4Tensor { codes, scales })
}

/// Returns a `[0..len)` view along the sequence axis of a preallocated `Tq4Tensor`.
pub(crate) fn slice_tq4_prefix(
    backend: &MlxBackend,
    buf: &Tq4Tensor,
    len: usize,
) -> Result<Tq4Tensor, ModelError> {
    let cs = buf.codes.shape();
    let ss = buf.scales.shape();
    let b = to_i32(cs.first().copied().unwrap_or(1))?;
    let n_kv = to_i32(cs.get(1).copied().unwrap_or(1))?;
    let c_dim = to_i32(cs.get(3).copied().unwrap_or(128))?;
    let s_dim = to_i32(ss.get(3).copied().unwrap_or(4))?;
    let end = to_i32(len)?;
    Ok(Tq4Tensor {
        codes: backend.slice(&buf.codes, &[0, 0, 0, 0], &[b, n_kv, end, c_dim])?,
        scales: backend.slice(&buf.scales, &[0, 0, 0, 0], &[b, n_kv, end, s_dim])?,
    })
}

/// Appends `update` at `[.., prev_len..new_len, ..]` along axis 2 of a 4D buffer,
/// growing capacity in bounded increments (`step`, `8*step` > `64*step`, `32*step` > `512*step`).
pub(crate) fn append_axis2_4d(
    backend: &MlxBackend,
    existing: Option<Tensor>,
    update: &Tensor,
    prev_len: usize,
    new_len: usize,
    dims: (usize, usize, usize),
    step: usize,
) -> Result<Tensor, ModelError> {
    let (b, heads, dim) = dims;
    let buf = match existing {
        Some(buf) if buf.shape().get(2).copied().unwrap_or(0) >= new_len => buf,
        Some(buf) => {
            let new_cap = adaptive_capacity(new_len, step);
            let fresh = backend.zeros_like_dtype(
                &[to_i32(b)?, to_i32(heads)?, to_i32(new_cap)?, to_i32(dim)?],
                update,
            )?;
            if prev_len > 0 {
                let prev_view = backend.slice(
                    &buf,
                    &[0, 0, 0, 0],
                    &[to_i32(b)?, to_i32(heads)?, to_i32(prev_len)?, to_i32(dim)?],
                )?;
                backend.slice_update_inplace(
                    fresh,
                    &prev_view,
                    &[0, 0, 0, 0],
                    &[to_i32(b)?, to_i32(heads)?, to_i32(prev_len)?, to_i32(dim)?],
                )?
            } else {
                fresh
            }
        }
        None => {
            let new_cap = adaptive_capacity(new_len, step);
            backend.zeros_like_dtype(
                &[to_i32(b)?, to_i32(heads)?, to_i32(new_cap)?, to_i32(dim)?],
                update,
            )?
        }
    };
    Ok(backend.slice_update_inplace(
        buf,
        update,
        &[0, 0, to_i32(prev_len)?, 0],
        &[to_i32(b)?, to_i32(heads)?, to_i32(new_len)?, to_i32(dim)?],
    )?)
}

fn adaptive_capacity(new_len: usize, base_step: usize) -> usize {
    let stride = if new_len > base_step.saturating_mul(512) {
        base_step.saturating_mul(32)
    } else if new_len > base_step.saturating_mul(64) {
        base_step.saturating_mul(8)
    } else {
        base_step
    };
    new_len.div_ceil(stride) * stride
}

pub(crate) fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}

/// Pre-allocates or pre-grows exact KV, pooled QSA, and `Quest` buffers for `total_tokens`
/// so large prefills (`131K`/`800K`), cold SSD resumes, and big hot-session jumps (`250K -> 800K`)
/// perform at most one allocation instead of dozens of incremental full-buffer copies.
pub(crate) fn reserve_attention_cache(
    backend: &MlxBackend,
    attn: &mut AttentionLayerCache,
    config: &Qwen4MoeTextConfig,
    total_tokens: usize,
) -> Result<bool, ModelError> {
    reserve_attention_cache_typed(backend, attn, config, total_tokens, false)
}

/// Same as [`reserve_attention_cache`], selecting `F16` (`act_is_f16 = true`) or `BF16` (`false`)
/// for newly allocated non-TQ4 KV, pooled QSA, and `Quest` buffers at `offset == 0`.
pub(crate) fn reserve_attention_cache_typed(
    backend: &MlxBackend,
    attn: &mut AttentionLayerCache,
    config: &Qwen4MoeTextConfig,
    total_tokens: usize,
    act_is_f16: bool,
) -> Result<bool, ModelError> {
    if total_tokens == 0 {
        return Ok(false);
    }
    let cap_kv = adaptive_capacity(total_tokens.saturating_add(TQ4_ALLOC_STEP), TQ4_ALLOC_STEP);
    let compress = config.indexer_compress_ratio.max(1);
    let cap_blk = adaptive_capacity(cap_kv / compress, 64);
    let cap_pages = adaptive_capacity(cap_blk / 16, 64);

    if attn.offset > 0 {
        let mut grew = false;
        if let Some(k) = attn.k_tq4.take() {
            let (codes, c_g) = grow_axis2_4d(backend, k.codes, attn.offset, total_tokens, cap_kv)?;
            let (scales, s_g) =
                grow_axis2_4d(backend, k.scales, attn.offset, total_tokens, cap_kv)?;
            attn.k_tq4 = Some(Tq4Tensor { codes, scales });
            grew |= c_g || s_g;
        }
        if let Some(v) = attn.v_tq4.take() {
            let (codes, c_g) = grow_axis2_4d(backend, v.codes, attn.offset, total_tokens, cap_kv)?;
            let (scales, s_g) =
                grow_axis2_4d(backend, v.scales, attn.offset, total_tokens, cap_kv)?;
            attn.v_tq4 = Some(Tq4Tensor { codes, scales });
            grew |= c_g || s_g;
        }
        if let Some(k) = attn.keys.take() {
            let (next, g) = grow_axis2_4d(backend, k, attn.offset, total_tokens, cap_kv)?;
            attn.keys = Some(next);
            grew |= g;
        }
        if let Some(v) = attn.values.take() {
            let (next, g) = grow_axis2_4d(backend, v, attn.offset, total_tokens, cap_kv)?;
            attn.values = Some(next);
            grew |= g;
        }
        let min_blk = total_tokens / compress + 1;
        if let Some(p) = attn.pooled_index_keys.take() {
            let (next, g) = grow_axis2_4d(backend, p, attn.pooled_blocks, min_blk, cap_blk)?;
            attn.pooled_index_keys = Some(next);
            grew |= g;
        }
        let min_pages = min_blk / 16 + 1;
        if let Some(q) = attn.quest_bounds.take() {
            let (next, g) = grow_axis2_4d(backend, q, attn.quest_pages, min_pages, cap_pages)?;
            attn.quest_bounds = Some(next);
            grew |= g;
        }
        return Ok(grew);
    }

    let alloc_act = |shape: &[i32]| -> Result<Tensor, ModelError> {
        if act_is_f16 {
            Ok(backend.zeros_f16(shape)?)
        } else {
            Ok(backend.zeros_bf16(shape)?)
        }
    };
    let n_kv = to_i32(config.num_key_value_heads)?;
    let d = to_i32(config.head_dim)?;
    let cap_kv_i = to_i32(cap_kv)?;
    match attn.kv_mode {
        KvQuantMode::TurboQuant4 if config.head_dim.is_multiple_of(64) => {
            let c_dim = to_i32(config.head_dim / 2)?;
            let s_dim = to_i32(config.head_dim / 64)?;
            attn.k_tq4 = Some(Tq4Tensor {
                codes: backend.zeros_u8(&[1, n_kv, cap_kv_i, c_dim])?,
                scales: backend.zeros_f16(&[1, n_kv, cap_kv_i, s_dim])?,
            });
            attn.v_tq4 = Some(Tq4Tensor {
                codes: backend.zeros_u8(&[1, n_kv, cap_kv_i, c_dim])?,
                scales: backend.zeros_f16(&[1, n_kv, cap_kv_i, s_dim])?,
            });
        }
        _ => {
            attn.keys = Some(alloc_act(&[1, n_kv, cap_kv_i, d])?);
            attn.values = Some(alloc_act(&[1, n_kv, cap_kv_i, d])?);
        }
    }
    let idx_dim = to_i32(config.indexer_head_dim)?;
    if cap_blk > 0 {
        attn.pooled_index_keys = Some(alloc_act(&[1, 1, to_i32(cap_blk)?, idx_dim])?);
    }
    if cap_pages > 0 {
        let bound_dim = idx_dim * 2 + 32;
        attn.quest_bounds = Some(alloc_act(&[1, 1, to_i32(cap_pages)?, bound_dim])?);
    }
    Ok(true)
}

fn grow_axis2_4d(
    backend: &MlxBackend,
    old: Tensor,
    valid_len: usize,
    min_needed: usize,
    target_cap: usize,
) -> Result<(Tensor, bool), ModelError> {
    let s = old.shape();
    let cur_cap = s.get(2).copied().unwrap_or(0);
    if cur_cap >= min_needed {
        return Ok((old, false));
    }
    let (b, h, d) = (
        to_i32(s.first().copied().unwrap_or(1))?,
        to_i32(s.get(1).copied().unwrap_or(1))?,
        to_i32(s.get(3).copied().unwrap_or(1))?,
    );
    let fresh = backend.zeros_like_dtype(&[b, h, to_i32(target_cap.max(min_needed))?, d], &old)?;
    if valid_len == 0 {
        return Ok((fresh, true));
    }
    let prev = backend.slice(&old, &[0, 0, 0, 0], &[b, h, to_i32(valid_len)?, d])?;
    let grown = backend.slice_update_inplace(
        fresh,
        &prev,
        &[0, 0, 0, 0],
        &[b, h, to_i32(valid_len)?, d],
    )?;
    Ok((grown, true))
}
