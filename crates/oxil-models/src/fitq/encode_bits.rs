//! Low-level FITQ v1.0 encoding primitives: IEEE-754 binary16 RNE scales, MSB-first coarse &
//! planar fine stream packing, and rotated `plain8` / `int8row` encoders.

use crate::ModelError;
use crate::fitq::code::f16_to_f32;
use crate::fitq::rotation::rotate_f64_to_f32;

/// Smallest positive finite IEEE-754 binary16 subnormal (`2^-24 ≈ 5.9604645e-8`).
///
/// FITQ §11.1 strictly forbids `+0.0` (`0x0000`) and `-0.0` (`0x8000`) in `s_row` and `scale`.
pub const FITQ_MIN_SCALE_F16: u16 = 0x0001;

/// Largest finite positive IEEE-754 binary16 value (`65504.0`).
pub const FITQ_MAX_SCALE_F16: u16 = 0x7BFF;

/// Exact IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even (RNE).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn f32_to_f16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed();
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let sig = mant | 0x0080_0000;
        let shift = (-14 - unbiased + 13).cast_unsigned();
        let half = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = sig & rem_mask;
        let mut q = sig >> shift;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }

    let h_exp = (unbiased + 15).cast_unsigned();
    let rem = mant & 0x1FFF;
    let mut q = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q += 1;
    }
    if q == 0x0400 {
        let next_exp = h_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((h_exp as u16) << 10) | (q as u16)
}

/// Encodes a positive row scale into a FITQ §11.1-compliant positive finite `f16` (`0x0001..=0x7BFF`).
#[inline]
#[must_use]
pub fn f32_to_fitq_scale_f16(s: f32) -> u16 {
    if s.is_nan() || s <= 0.0 {
        return FITQ_MIN_SCALE_F16;
    }
    if s.is_infinite() {
        return FITQ_MAX_SCALE_F16;
    }
    let bits = f32_to_f16_rne(s);
    if bits == 0 || (bits & 0x8000) != 0 {
        FITQ_MIN_SCALE_F16
    } else if bits >= 0x7C00 {
        FITQ_MAX_SCALE_F16
    } else {
        bits
    }
}

/// Refines a positive `f16` scale via 1-ULP neighbor polish to minimize `s^2 * denom - 2 * s * numer`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn best_f16_ls_scale(numer: f64, denom: f64) -> u16 {
    if !numer.is_finite() || !denom.is_finite() || denom <= 0.0 || numer <= 0.0 {
        return FITQ_MIN_SCALE_F16;
    }
    let ratio = (numer / denom).clamp(0.0, f64::from(f16_to_f32(FITQ_MAX_SCALE_F16)));
    let c0 = f32_to_fitq_scale_f16(ratio as f32);
    let cands = [
        c0.saturating_sub(1).max(FITQ_MIN_SCALE_F16),
        c0,
        c0.saturating_add(1).min(FITQ_MAX_SCALE_F16),
    ];
    let mut best = c0;
    let mut best_dist = f64::INFINITY;
    for cand in cands {
        let dist = (f64::from(f16_to_f32(cand)) - ratio).abs();
        if dist < best_dist {
            best_dist = dist;
            best = cand;
        }
    }
    best
}

/// Packs `syms` (`ks_c` bits per symbol, `1..=16`) MSB-first into `out` (zero-filled pad bits).
pub fn pack_coarse_syms(syms: &[u16], ks_c: usize, out: &mut [u32]) -> Result<(), ModelError> {
    if ks_c == 0 || ks_c > 16 {
        return Err(ModelError::InvalidShape(format!(
            "pack_coarse_syms invalid ks_c={ks_c}"
        )));
    }
    let total_bits = syms
        .len()
        .checked_mul(ks_c)
        .ok_or_else(|| ModelError::InvalidShape("pack_coarse_syms bit count overflow".into()))?;
    let need_words = total_bits.div_ceil(32);
    if out.len() != need_words {
        return Err(ModelError::InvalidShape(format!(
            "pack_coarse_syms expects {need_words} words, got {}",
            out.len()
        )));
    }
    out.fill(0);
    let mask = (1u32 << ks_c) - 1;
    let mut bit_pos = 0usize;
    for &sym in syms {
        let val = u32::from(sym) & mask;
        let wi = bit_pos >> 5;
        let off = bit_pos & 31;
        let avail = 32 - off;
        if ks_c <= avail {
            out[wi] |= val << (avail - ks_c);
        } else {
            let spill = ks_c - avail;
            out[wi] |= val >> spill;
            out[wi + 1] |= val << (32 - spill);
        }
        bit_pos += ks_c;
    }
    Ok(())
}

/// Packs per-step 4-byte planar fine quads into `out` (exact inverse of `extract_fine_word`).
pub fn pack_fine_quads(
    fine_quads: &[u32],
    f_bits: usize,
    out: &mut [u32],
) -> Result<(), ModelError> {
    if f_bits == 0 {
        if !out.is_empty() {
            return Err(ModelError::InvalidShape(
                "pack_fine_quads expects empty output for f_bits=0".into(),
            ));
        }
        return Ok(());
    }
    if !matches!(f_bits, 2..=4) || !fine_quads.len().is_multiple_of(8) {
        return Err(ModelError::InvalidShape(format!(
            "pack_fine_quads invalid f_bits={f_bits} or step count {}",
            fine_quads.len()
        )));
    }
    let need_words = (fine_quads.len() * f_bits) / 8;
    if out.len() != need_words {
        return Err(ModelError::InvalidShape(format!(
            "pack_fine_quads expects {need_words} words, got {}",
            out.len()
        )));
    }
    out.fill(0);
    match f_bits {
        2 => {
            for (t, &ft) in fine_quads.iter().enumerate() {
                out[t >> 2] |= (ft & 0x0303_0303) << (2 * (t & 3));
            }
        }
        4 => {
            for (t, &ft) in fine_quads.iter().enumerate() {
                out[t >> 1] |= (ft & 0x0F0F_0F0F) << (4 * (t & 1));
            }
        }
        3 => {
            for (t, &ft) in fine_quads.iter().enumerate() {
                let f = ft & 0x0707_0707;
                let g = 3 * (t >> 3);
                match t & 7 {
                    0 => out[g] |= f,
                    1 => out[g] |= f << 3,
                    2 => out[g + 1] |= f,
                    3 => out[g + 1] |= f << 3,
                    4 => out[g + 2] |= f,
                    5 => out[g + 2] |= f << 3,
                    6 => {
                        out[g] |= (f & 0x0303_0303) << 6;
                        out[g + 1] |= (f & 0x0404_0404) << 4;
                    }
                    _ => {
                        out[g + 1] |= (f & 0x0101_0101) << 7;
                        out[g + 2] |= (f & 0x0606_0606) << 5;
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Encoded output for `plain8` (rotated 8-bit matrix) or `int8row` (unrotated 8-bit table).
#[derive(Debug, Clone)]
pub struct EncodedU8Rows {
    /// Quantized unsigned bytes (`scale * (u8 - 128)`), length `rows * cols`.
    pub u8_data: Vec<u8>,
    /// Per-row positive finite `f16` scales (little-endian `u16`), length `rows`.
    pub scales_f16: Vec<u16>,
    /// Signal-to-quantization-noise ratio (dB) measured in the encoded basis.
    pub sqnr_db: f64,
}

/// Quantizes row-major `vals [rows, cols]` into `u8` + positive finite `f16` row scales
/// (`scale * (u8 - 128)`) with exact zero-row handling (`q = 128`, `scale = 0x0001`) and LS polish.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn encode_u8_rows(vals: &[f32], rows: usize, cols: usize) -> Result<EncodedU8Rows, ModelError> {
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| ModelError::InvalidShape("encode_u8_rows shape overflow".into()))?;
    if rows == 0 || cols == 0 || vals.len() != total {
        return Err(ModelError::InvalidShape(format!(
            "encode_u8_rows expects {total} elements for [{rows}, {cols}], got {}",
            vals.len()
        )));
    }
    let mut u8_data = vec![128u8; total];
    let mut scales_f16 = vec![FITQ_MIN_SCALE_F16; rows];
    let mut sig_pow = 0.0_f64;
    let mut err_pow = 0.0_f64;
    let mut cand_row = vec![128u8; cols];

    for r in 0..rows {
        let src = &vals[r * cols..(r + 1) * cols];
        let dst = &mut u8_data[r * cols..(r + 1) * cols];
        let mut max_pos = 0.0_f32;
        let mut max_neg = 0.0_f32;
        for &w in src {
            let wf = if w.is_finite() { w } else { 0.0 };
            sig_pow += f64::from(wf) * f64::from(wf);
            if wf > max_pos {
                max_pos = wf;
            }
            if -wf > max_neg {
                max_neg = -wf;
            }
        }
        let s_init = (max_pos / 127.0).max(max_neg / 128.0);
        if s_init <= 0.0 {
            dst.fill(128);
            scales_f16[r] = FITQ_MIN_SCALE_F16;
            continue;
        }
        let mut sc_bits = f32_to_fitq_scale_f16(s_init);
        let mut sc = f16_to_f32(sc_bits);
        let inv = 1.0 / sc;
        let mut best_err = 0.0_f64;
        let mut numer = 0.0_f64;
        let mut denom = 0.0_f64;
        for c in 0..cols {
            let wf = if src[c].is_finite() { src[c] } else { 0.0 };
            let q = (wf * inv + 128.0).round().clamp(0.0, 255.0) as u8;
            dst[c] = q;
            let dq = f64::from(i32::from(q) - 128);
            let rec = f64::from(sc) * dq;
            let d = f64::from(wf) - rec;
            best_err += d * d;
            numer += f64::from(wf) * dq;
            denom += dq * dq;
        }
        let ls_bits = best_f16_ls_scale(numer, denom);
        if ls_bits != sc_bits {
            let ls_sc = f16_to_f32(ls_bits);
            let inv2 = 1.0 / ls_sc;
            let mut err2 = 0.0_f64;
            for c in 0..cols {
                let wf = if src[c].is_finite() { src[c] } else { 0.0 };
                let q = (wf * inv2 + 128.0).round().clamp(0.0, 255.0) as u8;
                cand_row[c] = q;
                let d = f64::from(wf) - f64::from(ls_sc) * f64::from(i32::from(q) - 128);
                err2 += d * d;
            }
            if err2 < best_err {
                best_err = err2;
                sc_bits = ls_bits;
                sc = ls_sc;
                dst.copy_from_slice(&cand_row);
            }
        }
        let _ = sc;
        scales_f16[r] = sc_bits;
        err_pow += best_err;
    }

    let sqnr_db = if sig_pow <= 0.0 {
        f64::INFINITY
    } else if err_pow <= 0.0 {
        120.0
    } else {
        10.0 * (sig_pow / err_pow).log10()
    };
    Ok(EncodedU8Rows {
        u8_data,
        scales_f16,
        sqnr_db,
    })
}

/// Encodes a rotated `plain8` matrix (`[rows, cols]`, FITQ §5.2).
pub fn encode_plain8_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    sig_in: Option<&[u8]>,
    rot_in: usize,
    sig_out: Option<&[u8]>,
    rot_out: usize,
) -> Result<EncodedU8Rows, ModelError> {
    let rotated = rotate_f64_to_f32(weights, rows, cols, sig_in, rot_in, sig_out, rot_out)?;
    encode_u8_rows(&rotated, rows, cols)
}
