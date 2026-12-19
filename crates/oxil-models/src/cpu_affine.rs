//! Zero-GPU small-batch CPU affine row dequantization (`2/3/4/5/6/8-bit` -> `BF16`/`F16`).

use oxil_backend::{MlxBackend, QuantArgs, RawDType, Tensor, TensorShape};

use crate::ModelError;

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

/// Dequantizes `1..=512` affine quantized rows on CPU into a raw `Vec<u16>` (`BF16`/`F16`)
/// alongside `emit_f16` (ZERO MLX allocation, ZERO Metal residency commit).
pub(crate) fn try_dequantize_affine_cpu_u16(
    spec: &CpuAffineSpec<'_>,
    n_rows: usize,
    w_buf: &[u8],
    s_buf: &[u8],
    b_buf: &[u8],
) -> Option<(Vec<u16>, bool)> {
    if n_rows == 0
        || n_rows > 512
        || spec.mode != "affine"
        || !matches!(spec.bits, 2 | 3 | 4 | 5 | 6 | 8)
        || !matches!(spec.group_size, 32 | 64 | 128)
        || !matches!(spec.s_dt, RawDType::Bf16 | RawDType::F16)
    {
        return None;
    }
    if let Some(dt) = spec.b_dt
        && !matches!(dt, RawDType::Bf16 | RawDType::F16)
    {
        return None;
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
        return None;
    }
    let total_elems = n_rows.saturating_mul(cols);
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
    Some((out, emit_f16))
}

/// Dequantizes `1..=512` affine quantized rows on CPU directly into a BF16/F16 MLX tensor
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
    let Some((out, emit_f16)) = try_dequantize_affine_cpu_u16(spec, n_rows, w_buf, s_buf, b_buf)
    else {
        return Ok(None);
    };
    let total_elems = out.len();
    let cols = total_elems / n_rows;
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
