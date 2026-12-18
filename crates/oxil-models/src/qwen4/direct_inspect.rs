//! Zero-copy `MTLBuffer` weight inspection for direct Metal 3/4 (`Dense`, `Affine`, `Trellis`,
//! `Plain8`, `Int8Row`, `PackedRow`, and homogeneous / mixed-code `SwitchLinear`).

use oxil_backend::oxil_metal::{DFlashLinearDesc, RawBuf};
use oxil_backend::{MlxBackend, Tensor};

use crate::ModelError;
use crate::fitq::weights::{TrellisMixedSwitchLinear, TrellisSwitchLinear};
use crate::weights::{EmbeddingWeights, LinearWeights, SwitchLinearWeights};

pub(super) const fn is_valid_rot_in(r: u16) -> bool {
    matches!(r, 1 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096)
}

pub(super) const fn is_valid_rot_out(r: u16) -> bool {
    matches!(r, 1 | 16 | 32 | 64 | 128)
}

pub(super) fn empty_linear_desc() -> DFlashLinearDesc {
    DFlashLinearDesc {
        kind: 0,
        w_buf: 0,
        w_off: 0,
        s_buf: 0,
        s_off: 0,
        b_buf: 0,
        b_off: 0,
        out_features: 0,
        in_features: 0,
        bits: 0,
        group_size: 64,
        is_f16: false,
        code_id: 0,
        rot_in: 1,
        rot_out: 1,
        rscale_buf: 0,
        rscale_off: 0,
        isign_buf: 0,
        isign_off: 0,
        osign_buf: 0,
        osign_off: 0,
        shared_isign: false,
        is_mixed: false,
        expert_codes_buf: 0,
        expert_codes_off: 0,
        word_offsets_buf: 0,
        word_offsets_off: 0,
        row_words: 0,
    }
}

pub(super) fn inspect_tensor_aligned_n(
    backend: &MlxBackend,
    t: &Tensor,
    align: u64,
) -> Result<Option<(RawBuf, u32, u64)>, ModelError> {
    let info = backend.inspect_metal_buf(t)?;
    if !info.is_contiguous || (align > 1 && !info.raw.offset.is_multiple_of(align)) {
        return Ok(None);
    }
    Ok(Some((info.raw, info.dtype, info.nbytes)))
}

pub(super) fn inspect_tensor_aligned(
    backend: &MlxBackend,
    t: &Tensor,
) -> Result<Option<(RawBuf, u32)>, ModelError> {
    Ok(inspect_tensor_aligned_n(backend, t, 16)?.map(|(raw, dt, _)| (raw, dt)))
}

fn inspect_opt_sign(
    backend: &MlxBackend,
    sign: Option<&Tensor>,
    rot: u16,
    min_u32_elems: usize,
) -> Result<Option<(u64, u64)>, ModelError> {
    if rot <= 1 {
        return Ok(Some((0, 0)));
    }
    let Some(t) = sign else {
        return Ok(Some((0, 0)));
    };
    let Some((raw, dt, nbytes)) = inspect_tensor_aligned_n(backend, t, 4)? else {
        return Ok(None);
    };
    let min_bytes = (min_u32_elems as u64).saturating_mul(4);
    if dt != 3 || nbytes < min_bytes {
        return Ok(None);
    }
    Ok(Some((raw.mtl_buf, raw.offset)))
}

#[allow(clippy::too_many_lines)]
pub(super) fn inspect_linear(
    backend: &MlxBackend,
    lin: &LinearWeights,
) -> Result<Option<DFlashLinearDesc>, ModelError> {
    match lin {
        LinearWeights::Dense(w) => {
            let shape = w.shape();
            if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 || !shape[1].is_multiple_of(64) {
                return Ok(None);
            }
            let Some((wb, dt, nb)) = inspect_tensor_aligned_n(backend, w, 16)? else {
                return Ok(None);
            };
            let min_bytes = (shape[0] as u64)
                .saturating_mul(shape[1] as u64)
                .saturating_mul(2);
            if (dt != 0 && dt != 1) || nb < min_bytes {
                return Ok(None);
            }
            let mut d = empty_linear_desc();
            d.kind = 0;
            d.w_buf = wb.mtl_buf;
            d.w_off = wb.offset;
            d.s_buf = wb.mtl_buf;
            d.s_off = wb.offset;
            d.b_buf = wb.mtl_buf;
            d.b_off = wb.offset;
            d.out_features = u32::try_from(shape[0]).unwrap_or(0);
            d.in_features = u32::try_from(shape[1]).unwrap_or(0);
            d.is_f16 = dt == 1;
            Ok(Some(d))
        }
        LinearWeights::Quantized {
            weight,
            scales,
            biases: Some(b),
            bits,
            group_size,
            mode,
        } if mode == "affine"
            && matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
            && matches!(group_size, 32 | 64 | 128) =>
        {
            let w_shape = weight.shape();
            let s_shape = scales.shape();
            let b_shape = b.shape();
            let b_us = usize::try_from(*bits).unwrap_or(0);
            if w_shape.len() != 2 || s_shape.len() != 2 || b_shape != s_shape {
                return Ok(None);
            }
            let out_f = w_shape[0];
            let in_f = s_shape[1].saturating_mul(usize::try_from(*group_size).unwrap_or(0));
            if out_f == 0
                || s_shape[0] != out_f
                || in_f == 0
                || !in_f.is_multiple_of(64)
                || w_shape[1] != (in_f * b_us) / 32
            {
                return Ok(None);
            }
            let (Some((wb, w_dt, w_nb)), Some((sb, s_dt, s_nb)), Some((bb, b_dt, b_nb))) = (
                inspect_tensor_aligned_n(backend, weight, 16)?,
                inspect_tensor_aligned_n(backend, scales, 16)?,
                inspect_tensor_aligned_n(backend, b, 16)?,
            ) else {
                return Ok(None);
            };
            let min_w = (out_f as u64)
                .saturating_mul(w_shape[1] as u64)
                .saturating_mul(4);
            let min_sb = (out_f as u64)
                .saturating_mul(s_shape[1] as u64)
                .saturating_mul(2);
            if w_dt != 3
                || s_dt != b_dt
                || (s_dt != 0 && s_dt != 1)
                || w_nb < min_w
                || s_nb < min_sb
                || b_nb < min_sb
            {
                return Ok(None);
            }
            let mut d = empty_linear_desc();
            d.kind = 1;
            d.w_buf = wb.mtl_buf;
            d.w_off = wb.offset;
            d.s_buf = sb.mtl_buf;
            d.s_off = sb.offset;
            d.b_buf = bb.mtl_buf;
            d.b_off = bb.offset;
            d.out_features = u32::try_from(out_f).unwrap_or(0);
            d.in_features = u32::try_from(in_f).unwrap_or(0);
            d.bits = u32::try_from(*bits).unwrap_or(0);
            d.group_size = u32::try_from(*group_size).unwrap_or(64);
            d.is_f16 = s_dt == 1;
            Ok(Some(d))
        }
        LinearWeights::Trellis(t) => {
            let cid = t.code.code_id();
            let (n, k) = (t.out_features, t.in_features);
            if !(0..=6).contains(&cid)
                || n == 0
                || k == 0
                || !n.is_multiple_of(16)
                || !k.is_multiple_of(16)
                || !is_valid_rot_in(t.rot_in)
                || !is_valid_rot_out(t.rot_out)
                || !k.is_multiple_of(usize::from(t.rot_in))
                || !n.is_multiple_of(usize::from(t.rot_out))
            {
                return Ok(None);
            }
            let min_w_bytes = ((n / 16) * (k / 16) * t.code.tile_words()) as u64 * 4;
            let (Some((wb, w_dt, w_nb)), Some((rsb, rs_dt, rs_nb))) = (
                inspect_tensor_aligned_n(backend, &t.words, 16)?,
                inspect_tensor_aligned_n(backend, &t.rscale, 4)?,
            ) else {
                return Ok(None);
            };
            if w_dt != 3 || w_nb < min_w_bytes || rs_dt != 2 || rs_nb < (n as u64) * 4 {
                return Ok(None);
            }
            let (Some((is_b, is_o)), Some((os_b, os_o))) = (
                inspect_opt_sign(backend, t.isign.as_ref(), t.rot_in, k.div_ceil(32))?,
                inspect_opt_sign(backend, t.osign.as_ref(), t.rot_out, n.div_ceil(32))?,
            ) else {
                return Ok(None);
            };
            let mut d = empty_linear_desc();
            d.kind = 2;
            d.w_buf = wb.mtl_buf;
            d.w_off = wb.offset;
            d.out_features = u32::try_from(n).unwrap_or(0);
            d.in_features = u32::try_from(k).unwrap_or(0);
            d.code_id = u32::try_from(cid).unwrap_or(0);
            d.rot_in = u32::from(t.rot_in);
            d.rot_out = u32::from(t.rot_out);
            d.rscale_buf = rsb.mtl_buf;
            d.rscale_off = rsb.offset;
            d.isign_buf = is_b;
            d.isign_off = is_o;
            d.osign_buf = os_b;
            d.osign_off = os_o;
            Ok(Some(d))
        }
        LinearWeights::Plain8(p) => {
            let (n, k) = (p.out_features, p.in_features);
            if n == 0
                || k == 0
                || !is_valid_rot_in(p.rot_in)
                || !is_valid_rot_out(p.rot_out)
                || !k.is_multiple_of(usize::from(p.rot_in))
                || !n.is_multiple_of(usize::from(p.rot_out))
            {
                return Ok(None);
            }
            let (Some((qb, q_dt, q_nb)), Some((rsb, rs_dt, rs_nb))) = (
                inspect_tensor_aligned_n(backend, &p.q, 4)?,
                inspect_tensor_aligned_n(backend, &p.rscale, 4)?,
            ) else {
                return Ok(None);
            };
            if q_dt != 4 || q_nb < (n as u64) * (k as u64) || rs_dt != 2 || rs_nb < (n as u64) * 4 {
                return Ok(None);
            }
            let (Some((is_b, is_o)), Some((os_b, os_o))) = (
                inspect_opt_sign(backend, p.isign.as_ref(), p.rot_in, k.div_ceil(32))?,
                inspect_opt_sign(backend, p.osign.as_ref(), p.rot_out, n.div_ceil(32))?,
            ) else {
                return Ok(None);
            };
            let mut d = empty_linear_desc();
            d.kind = 3;
            d.w_buf = qb.mtl_buf;
            d.w_off = qb.offset;
            d.out_features = u32::try_from(n).unwrap_or(0);
            d.in_features = u32::try_from(k).unwrap_or(0);
            d.rot_in = u32::from(p.rot_in);
            d.rot_out = u32::from(p.rot_out);
            d.rscale_buf = rsb.mtl_buf;
            d.rscale_off = rsb.offset;
            d.isign_buf = is_b;
            d.isign_off = is_o;
            d.osign_buf = os_b;
            d.osign_off = os_o;
            Ok(Some(d))
        }
        LinearWeights::Quantized { .. } | LinearWeights::ConcatRows(_) => Ok(None),
    }
}

pub(super) fn inspect_linear_parts(
    backend: &MlxBackend,
    lin: &LinearWeights,
) -> Result<Option<Vec<DFlashLinearDesc>>, ModelError> {
    match lin {
        LinearWeights::ConcatRows(parts) => {
            if parts.is_empty() {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(parts.len());
            for part in parts {
                let Some(sub) = inspect_linear_parts(backend, part)? else {
                    return Ok(None);
                };
                out.extend(sub);
            }
            Ok(Some(out))
        }
        _ => Ok(inspect_linear(backend, lin)?.map(|d| vec![d])),
    }
}

pub(super) fn inspect_embedding(
    backend: &MlxBackend,
    emb: &EmbeddingWeights,
    hidden_size: usize,
) -> Result<Option<DFlashLinearDesc>, ModelError> {
    match emb {
        EmbeddingWeights::Dense(w) => {
            let shape = w.shape();
            if shape.len() != 2 || shape[0] == 0 || shape[1] != hidden_size {
                return Ok(None);
            }
            let Some((wb, dt, nb)) = inspect_tensor_aligned_n(backend, w, 16)? else {
                return Ok(None);
            };
            let min_bytes = (shape[0] as u64)
                .saturating_mul(hidden_size as u64)
                .saturating_mul(2);
            if (dt != 0 && dt != 1) || nb < min_bytes {
                return Ok(None);
            }
            let mut d = empty_linear_desc();
            d.kind = 0;
            d.w_buf = wb.mtl_buf;
            d.w_off = wb.offset;
            d.s_buf = wb.mtl_buf;
            d.s_off = wb.offset;
            d.b_buf = wb.mtl_buf;
            d.b_off = wb.offset;
            d.out_features = u32::try_from(shape[0]).unwrap_or(0);
            d.in_features = u32::try_from(shape[1]).unwrap_or(0);
            d.is_f16 = dt == 1;
            Ok(Some(d))
        }
        EmbeddingWeights::Quantized {
            weight,
            scales,
            biases: Some(b),
            bits,
            group_size,
            mode,
        } if mode == "affine"
            && matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
            && matches!(group_size, 32 | 64 | 128) =>
        {
            let w_shape = weight.shape();
            let s_shape = scales.shape();
            let b_shape = b.shape();
            let b_us = usize::try_from(*bits).unwrap_or(0);
            let in_f = s_shape
                .get(1)
                .copied()
                .unwrap_or(0)
                .saturating_mul(usize::try_from(*group_size).unwrap_or(0));
            if w_shape.len() != 2
                || s_shape.len() != 2
                || b_shape != s_shape
                || w_shape[0] == 0
                || s_shape[0] != w_shape[0]
                || in_f != hidden_size
                || !(in_f * b_us).is_multiple_of(32)
                || w_shape[1] != (in_f * b_us) / 32
            {
                return Ok(None);
            }
            let (Some((wb, w_dt, w_nb)), Some((sb, s_dt, s_nb)), Some((bb, b_dt, b_nb))) = (
                inspect_tensor_aligned_n(backend, weight, 16)?,
                inspect_tensor_aligned_n(backend, scales, 16)?,
                inspect_tensor_aligned_n(backend, b, 16)?,
            ) else {
                return Ok(None);
            };
            let min_w = (w_shape[0] as u64)
                .saturating_mul(w_shape[1] as u64)
                .saturating_mul(4);
            let min_sb = (w_shape[0] as u64)
                .saturating_mul(s_shape[1] as u64)
                .saturating_mul(2);
            if w_dt != 3
                || s_dt != b_dt
                || (s_dt != 0 && s_dt != 1)
                || w_nb < min_w
                || s_nb < min_sb
                || b_nb < min_sb
            {
                return Ok(None);
            }
            let mut d = empty_linear_desc();
            d.kind = 1;
            d.w_buf = wb.mtl_buf;
            d.w_off = wb.offset;
            d.s_buf = sb.mtl_buf;
            d.s_off = sb.offset;
            d.b_buf = bb.mtl_buf;
            d.b_off = bb.offset;
            d.out_features = u32::try_from(w_shape[0]).unwrap_or(0);
            d.in_features = u32::try_from(in_f).unwrap_or(0);
            d.bits = u32::try_from(*bits).unwrap_or(0);
            d.group_size = u32::try_from(*group_size).unwrap_or(64);
            d.is_f16 = s_dt == 1;
            Ok(Some(d))
        }
        EmbeddingWeights::Int8Row { q, rscale } => {
            let shape = q.shape();
            if shape.len() != 2 || shape[0] == 0 || shape[1] != hidden_size {
                return Ok(None);
            }
            let rows = shape[0];
            let (Some((qb, q_dt, q_nb)), Some((rsb, rs_dt, rs_nb))) = (
                inspect_tensor_aligned_n(backend, q, 4)?,
                inspect_tensor_aligned_n(backend, rscale, 4)?,
            ) else {
                return Ok(None);
            };
            if q_dt != 4
                || q_nb < (rows as u64) * (hidden_size as u64)
                || rs_dt != 2
                || rs_nb < (rows as u64) * 4
            {
                return Ok(None);
            }
            let mut d = empty_linear_desc();
            d.kind = 4;
            d.w_buf = qb.mtl_buf;
            d.w_off = qb.offset;
            d.rscale_buf = rsb.mtl_buf;
            d.rscale_off = rsb.offset;
            d.out_features = u32::try_from(rows).unwrap_or(0);
            d.in_features = u32::try_from(hidden_size).unwrap_or(0);
            Ok(Some(d))
        }
        EmbeddingWeights::PackedRow {
            code,
            rows,
            cols,
            words,
            rscale,
        } => {
            let cid = code.code_id();
            let ws = words.shape();
            let Ok(req_rw) = crate::fitq::row_words(hidden_size, *code) else {
                return Ok(None);
            };
            if !(0..=6).contains(&cid)
                || *rows == 0
                || *cols != hidden_size
                || !hidden_size.is_multiple_of(32)
                || ws.len() != 2
                || ws[0] != *rows
                || ws[1] < req_rw
            {
                return Ok(None);
            }
            let rw = ws[1];
            let (Some((wb, w_dt, w_nb)), Some((rsb, rs_dt, rs_nb))) = (
                inspect_tensor_aligned_n(backend, words, 4)?,
                inspect_tensor_aligned_n(backend, rscale, 4)?,
            ) else {
                return Ok(None);
            };
            if w_dt != 3
                || w_nb < (*rows as u64) * (rw as u64) * 4
                || rs_dt != 2
                || rs_nb < (*rows as u64) * 4
            {
                return Ok(None);
            }
            let mut d = empty_linear_desc();
            d.kind = 5;
            d.w_buf = wb.mtl_buf;
            d.w_off = wb.offset;
            d.rscale_buf = rsb.mtl_buf;
            d.rscale_off = rsb.offset;
            d.out_features = u32::try_from(*rows).unwrap_or(0);
            d.in_features = u32::try_from(hidden_size).unwrap_or(0);
            d.code_id = u32::try_from(cid).unwrap_or(0);
            d.row_words = u32::try_from(rw).unwrap_or(0);
            Ok(Some(d))
        }
        EmbeddingWeights::Quantized { .. } => Ok(None),
    }
}

fn inspect_switch_trellis(
    backend: &MlxBackend,
    t: &TrellisSwitchLinear,
) -> Result<Option<(DFlashLinearDesc, usize, usize, usize)>, ModelError> {
    let cid = t.code.code_id();
    let (ne, n, k) = (t.num_experts, t.out_features, t.in_features);
    if !(0..=6).contains(&cid)
        || ne == 0
        || n == 0
        || k == 0
        || !n.is_multiple_of(16)
        || !k.is_multiple_of(16)
        || !is_valid_rot_in(t.rot_in)
        || !is_valid_rot_out(t.rot_out)
        || !k.is_multiple_of(usize::from(t.rot_in))
        || !n.is_multiple_of(usize::from(t.rot_out))
    {
        return Ok(None);
    }
    let min_w_bytes = (ne * (n / 16) * (k / 16) * t.code.tile_words()) as u64 * 4;
    let (Some((wb, w_dt, w_nb)), Some((rsb, rs_dt, rs_nb))) = (
        inspect_tensor_aligned_n(backend, &t.words, 16)?,
        inspect_tensor_aligned_n(backend, &t.rscale, 4)?,
    ) else {
        return Ok(None);
    };
    if w_dt != 3 || w_nb < min_w_bytes || rs_dt != 2 || rs_nb < (ne as u64) * (n as u64) * 4 {
        return Ok(None);
    }
    let is_elems = (if t.shared_isign { 1 } else { ne }) * k.div_ceil(32);
    let os_elems = ne * n.div_ceil(32);
    let (Some((is_b, is_o)), Some((os_b, os_o))) = (
        inspect_opt_sign(backend, t.isign.as_ref(), t.rot_in, is_elems)?,
        inspect_opt_sign(backend, t.osign.as_ref(), t.rot_out, os_elems)?,
    ) else {
        return Ok(None);
    };
    let mut d = empty_linear_desc();
    d.kind = 2;
    d.w_buf = wb.mtl_buf;
    d.w_off = wb.offset;
    d.out_features = u32::try_from(n).unwrap_or(0);
    d.in_features = u32::try_from(k).unwrap_or(0);
    d.code_id = u32::try_from(cid).unwrap_or(0);
    d.rot_in = u32::from(t.rot_in);
    d.rot_out = u32::from(t.rot_out);
    d.rscale_buf = rsb.mtl_buf;
    d.rscale_off = rsb.offset;
    d.isign_buf = is_b;
    d.isign_off = is_o;
    d.osign_buf = os_b;
    d.osign_off = os_o;
    d.shared_isign = t.shared_isign;
    Ok(Some((d, ne, n, k)))
}

fn inspect_switch_trellis_mixed(
    backend: &MlxBackend,
    tm: &TrellisMixedSwitchLinear,
) -> Result<Option<(DFlashLinearDesc, usize, usize, usize)>, ModelError> {
    let (ne, n, k) = (tm.num_experts, tm.out_features, tm.in_features);
    if ne == 0
        || n == 0
        || k == 0
        || !n.is_multiple_of(16)
        || !k.is_multiple_of(16)
        || !is_valid_rot_in(tm.rot_in)
        || !is_valid_rot_out(tm.rot_out)
        || !k.is_multiple_of(usize::from(tm.rot_in))
        || !n.is_multiple_of(usize::from(tm.rot_out))
        || tm.expert_codes.len() != ne
        || tm.word_offsets.len() < ne
    {
        return Ok(None);
    }
    let (
        Some((wb, w_dt, w_nb)),
        Some((rsb, rs_dt, rs_nb)),
        Some((ecb, ec_dt, ec_nb)),
        Some((wob, off_dtype, off_bytes)),
    ) = (
        inspect_tensor_aligned_n(backend, &tm.words, 16)?,
        inspect_tensor_aligned_n(backend, &tm.rscale, 4)?,
        inspect_tensor_aligned_n(backend, &tm.expert_codes_gpu, 1)?,
        inspect_tensor_aligned_n(backend, &tm.word_offsets_gpu, 8)?,
    )
    else {
        return Ok(None);
    };
    let ec_s = tm.expert_codes_gpu.shape();
    let wo_s = tm.word_offsets_gpu.shape();
    if w_dt != 3
        || rs_dt != 2
        || rs_nb < (ne as u64) * (n as u64) * 4
        || ec_dt != 4
        || ec_s != [ne]
        || ec_nb < ne as u64
        || off_dtype != 6
        || wo_s.len() != 1
        || wo_s[0] < ne
        || off_bytes < (ne as u64) * 8
    {
        return Ok(None);
    }
    let words_len = w_nb / 4;
    let tiles_per_exp = ((n / 16) * (k / 16)) as u64;
    for (e, &code) in tm.expert_codes.iter().enumerate() {
        let cid = code.code_id();
        if !(0..=6).contains(&cid) {
            return Ok(None);
        }
        let off = tm.word_offsets[e];
        let need = tiles_per_exp.saturating_mul(code.tile_words() as u64);
        if off > words_len || need > words_len - off {
            return Ok(None);
        }
    }
    let is_elems = (if tm.shared_isign { 1 } else { ne }) * k.div_ceil(32);
    let os_elems = ne * n.div_ceil(32);
    let (Some((is_b, is_o)), Some((os_b, os_o))) = (
        inspect_opt_sign(backend, tm.isign.as_ref(), tm.rot_in, is_elems)?,
        inspect_opt_sign(backend, tm.osign.as_ref(), tm.rot_out, os_elems)?,
    ) else {
        return Ok(None);
    };
    let mut d = empty_linear_desc();
    d.kind = 2;
    d.w_buf = wb.mtl_buf;
    d.w_off = wb.offset;
    d.out_features = u32::try_from(n).unwrap_or(0);
    d.in_features = u32::try_from(k).unwrap_or(0);
    d.rot_in = u32::from(tm.rot_in);
    d.rot_out = u32::from(tm.rot_out);
    d.rscale_buf = rsb.mtl_buf;
    d.rscale_off = rsb.offset;
    d.isign_buf = is_b;
    d.isign_off = is_o;
    d.osign_buf = os_b;
    d.osign_off = os_o;
    d.shared_isign = tm.shared_isign;
    d.is_mixed = true;
    d.expert_codes_buf = ecb.mtl_buf;
    d.expert_codes_off = ecb.offset;
    d.word_offsets_buf = wob.mtl_buf;
    d.word_offsets_off = wob.offset;
    Ok(Some((d, ne, n, k)))
}

pub(super) fn inspect_switch_weights(
    backend: &MlxBackend,
    sw: &SwitchLinearWeights,
) -> Result<Option<(DFlashLinearDesc, usize, usize, usize)>, ModelError> {
    match sw {
        SwitchLinearWeights::Trellis(t) => inspect_switch_trellis(backend, t),
        SwitchLinearWeights::TrellisMixed(tm) => inspect_switch_trellis_mixed(backend, tm),
        SwitchLinearWeights::Quantized { .. } => {
            let Some((w, s, b, bits, gs)) = sw.as_quantized_affine() else {
                return Ok(None);
            };
            if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) || !matches!(gs, 32 | 64 | 128) {
                return Ok(None);
            }
            let ws = w.shape();
            let ss = s.shape();
            let bs = b.shape();
            let b_us = usize::try_from(bits).unwrap_or(0);
            if ws.len() != 3 || ss.len() != 3 || bs != ss {
                return Ok(None);
            }
            let ne = ws[0];
            let out_f = ws[1];
            let in_f = ss[2].saturating_mul(usize::try_from(gs).unwrap_or(0));
            if ne == 0
                || out_f == 0
                || ss[0] != ne
                || ss[1] != out_f
                || in_f == 0
                || !in_f.is_multiple_of(64)
                || ws[2] != (in_f * b_us) / 32
            {
                return Ok(None);
            }
            let (Some((wb, w_dt, w_nb)), Some((sb, s_dt, s_nb)), Some((bb, b_dt, b_nb))) = (
                inspect_tensor_aligned_n(backend, w, 16)?,
                inspect_tensor_aligned_n(backend, s, 16)?,
                inspect_tensor_aligned_n(backend, b, 16)?,
            ) else {
                return Ok(None);
            };
            let min_w = (ne as u64)
                .saturating_mul(out_f as u64)
                .saturating_mul(ws[2] as u64)
                .saturating_mul(4);
            let min_sb = (ne as u64)
                .saturating_mul(out_f as u64)
                .saturating_mul(ss[2] as u64)
                .saturating_mul(2);
            if w_dt != 3
                || s_dt != b_dt
                || (s_dt != 0 && s_dt != 1)
                || w_nb < min_w
                || s_nb < min_sb
                || b_nb < min_sb
            {
                return Ok(None);
            }
            let mut d = empty_linear_desc();
            d.kind = 1;
            d.w_buf = wb.mtl_buf;
            d.w_off = wb.offset;
            d.s_buf = sb.mtl_buf;
            d.s_off = sb.offset;
            d.b_buf = bb.mtl_buf;
            d.b_off = bb.offset;
            d.out_features = u32::try_from(out_f).unwrap_or(0);
            d.in_features = u32::try_from(in_f).unwrap_or(0);
            d.bits = u32::try_from(bits).unwrap_or(0);
            d.group_size = u32::try_from(gs).unwrap_or(64);
            d.is_f16 = s_dt == 1;
            Ok(Some((d, ne, out_f, in_f)))
        }
        SwitchLinearWeights::Dense(w) => {
            let ws = w.shape();
            if ws.len() != 3 {
                return Ok(None);
            }
            let (ne, out_f, in_f) = (ws[0], ws[1], ws[2]);
            if ne == 0 || out_f == 0 || in_f == 0 || !in_f.is_multiple_of(64) {
                return Ok(None);
            }
            let Some((wb, w_dt, w_nb)) = inspect_tensor_aligned_n(backend, w, 16)? else {
                return Ok(None);
            };
            let min_w = (ne as u64)
                .saturating_mul(out_f as u64)
                .saturating_mul(in_f as u64)
                .saturating_mul(2);
            if (w_dt != 0 && w_dt != 1) || w_nb < min_w {
                return Ok(None);
            }
            let mut d = empty_linear_desc();
            d.kind = 0;
            d.w_buf = wb.mtl_buf;
            d.w_off = wb.offset;
            d.s_buf = wb.mtl_buf;
            d.s_off = wb.offset;
            d.b_buf = wb.mtl_buf;
            d.b_off = wb.offset;
            d.out_features = u32::try_from(out_f).unwrap_or(0);
            d.in_features = u32::try_from(in_f).unwrap_or(0);
            d.bits = 0;
            d.group_size = 64;
            d.is_f16 = w_dt == 1;
            Ok(Some((d, ne, out_f, in_f)))
        }
    }
}
