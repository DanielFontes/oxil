//! Bit-exact CPU reference GGML row dequantizers matching upstream `ggml-quants.c`.
//!
//! Used both for Barrier 1 unit tests (verifying every Metal GPU kernel against exact GGML math
//! with `< 1e-4` error) and for tiny load-time CPU conversions (e.g. `F32`/`BF16` metadata tensors).

use crate::ModelError;

use super::ggml_tables_iq2::{
    IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_IQ4NL, KVALUES_MXFP4,
};
use super::ggml_tables_iq3_iq1::{IQ1S_DELTA, IQ1S_GRID_PACKED, IQ3S_GRID, IQ3XXS_GRID};
use super::ggml_types::GgmlType;

/// IEEE 754 binary16 (`f16`) raw bits -> `f32`, exact including subnormals/zero/NaN/Inf.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: (-1)^sign * 2^-14 * (frac / 1024) = frac * 2^-24.
        let mut f = frac;
        let mut e = 127u32 - 14u32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        let mant = (f & 0x03FF) << 13;
        return f32::from_bits(sign | (e << 23) | mant);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    let e = (exp + 127 - 15) << 23;
    f32::from_bits(sign | e | (frac << 13))
}

/// IEEE `bf16` raw bits -> `f32`.
#[must_use]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Upstream `GGML_E8M0_TO_FP32_HALF(x)`: converts OCP UE8M0 exponent byte to `0.5 * 2^(x - 127)`.
#[must_use]
pub fn e8m0_to_f32_half(x: u8) -> f32 {
    let bits: u32 = if x < 2 {
        0x0020_0000u32 << u32::from(x)
    } else {
        u32::from(x - 1) << 23
    };
    f32::from_bits(bits)
}

#[inline]
fn rd_u16(src: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([src[off], src[off + 1]])
}

#[inline]
fn rd_u32(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantizes a single GGML-encoded row of `k` weights into `out[0..k]`.
pub fn dequantize_row(ggml_type: GgmlType, src: &[u8], out: &mut [f32]) -> Result<(), ModelError> {
    let k = out.len();
    let expected = ggml_type.row_bytes(k)?;
    if src.len() < expected {
        return Err(ModelError::InvalidShape(format!(
            "GGML {} row buffer too small: got {} bytes, need {expected} for k={k}",
            ggml_type.name(),
            src.len()
        )));
    }
    match ggml_type {
        GgmlType::F32 => {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = f32::from_bits(rd_u32(src, i * 4));
            }
        }
        GgmlType::F16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = f16_bits_to_f32(rd_u16(src, i * 2));
            }
        }
        GgmlType::Bf16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = bf16_bits_to_f32(rd_u16(src, i * 2));
            }
        }
        GgmlType::Q8_0 => dequant_q8_0(src, out),
        GgmlType::Q4K => dequant_q4_k(src, out),
        GgmlType::Q5K => dequant_q5_k(src, out),
        GgmlType::Q6K => dequant_q6_k(src, out),
        GgmlType::Iq4Nl => dequant_iq4_nl(src, out),
        GgmlType::Iq4Xs => dequant_iq4_xs(src, out),
        GgmlType::Iq3S => dequant_iq3_s(src, out),
        GgmlType::Iq3Xxs => dequant_iq3_xxs(src, out),
        GgmlType::Iq2S => dequant_iq2_s(src, out),
        GgmlType::Iq2Xs => dequant_iq2_xs(src, out),
        GgmlType::Iq2Xxs => dequant_iq2_xxs(src, out),
        GgmlType::Iq1S => dequant_iq1_s(src, out),
        GgmlType::Iq1M => dequant_iq1_m(src, out),
        GgmlType::Mxfp4 => dequant_mxfp4(src, out),
        other => {
            return Err(ModelError::UnsupportedFormat(format!(
                "GGML CPU reference dequantizer does not support {}",
                other.name()
            )));
        }
    }
    Ok(())
}

fn dequant_q8_0(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let blk = &src[bi * 34..(bi + 1) * 34];
        let d = f16_bits_to_f32(rd_u16(blk, 0));
        for j in 0..32 {
            dst[j] = f32::from(i8::from_le_bytes([blk[2 + j]])) * d;
        }
    }
}

fn dequant_q4_k(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let blk = &src[bi * 144..(bi + 1) * 144];
        let d = f16_bits_to_f32(rd_u16(blk, 0));
        let dmin = f16_bits_to_f32(rd_u16(blk, 2));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut is = 0usize;
        for chunk in 0..4 {
            let (sc1, m1_q) = get_scale_min_k4(is, scales);
            let (sc2, m2_q) = get_scale_min_k4(is + 1, scales);
            let d1 = d * f32::from(sc1);
            let m1 = dmin * f32::from(m1_q);
            let d2 = d * f32::from(sc2);
            let m2 = dmin * f32::from(m2_q);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let base = chunk * 64;
            for l in 0..32 {
                dst[base + l] = d1 * f32::from(q[l] & 0x0F) - m1;
                dst[base + 32 + l] = d2 * f32::from(q[l] >> 4) - m2;
            }
            is += 2;
        }
    }
}

fn dequant_q5_k(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let blk = &src[bi * 176..(bi + 1) * 176];
        let d = f16_bits_to_f32(rd_u16(blk, 0));
        let dmin = f16_bits_to_f32(rd_u16(blk, 2));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let (sc1, m1_q) = get_scale_min_k4(is, scales);
            let (sc2, m2_q) = get_scale_min_k4(is + 1, scales);
            let d1 = d * f32::from(sc1);
            let m1 = dmin * f32::from(m1_q);
            let d2 = d * f32::from(sc2);
            let m2 = dmin * f32::from(m2_q);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let base = chunk * 64;
            for l in 0..32 {
                let h1 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                let h2 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                dst[base + l] = d1 * f32::from((q[l] & 0x0F) + h1) - m1;
                dst[base + 32 + l] = d2 * f32::from((q[l] >> 4) + h2) - m2;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

fn dequant_q6_k(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let blk = &src[bi * 210..(bi + 1) * 210];
        let low_nibbles = &blk[0..128];
        let hi_bits = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = f16_bits_to_f32(rd_u16(blk, 208));
        for half in 0..2 {
            let ql = &low_nibbles[half * 64..(half + 1) * 64];
            let qh = &hi_bits[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let y = &mut dst[half * 128..(half + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = i32::from((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32;
                let q2 = i32::from((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                let s0 = f32::from(i8::from_le_bytes([sc[is]]));
                let s2 = f32::from(i8::from_le_bytes([sc[is + 2]]));
                let s4 = f32::from(i8::from_le_bytes([sc[is + 4]]));
                let s6 = f32::from(i8::from_le_bytes([sc[is + 6]]));
                #[allow(clippy::cast_precision_loss)]
                {
                    y[l] = d * s0 * (q1 as f32);
                    y[l + 32] = d * s2 * (q2 as f32);
                    y[l + 64] = d * s4 * (q3 as f32);
                    y[l + 96] = d * s6 * (q4 as f32);
                }
            }
        }
    }
}

fn dequant_iq4_nl(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let blk = &src[bi * 18..(bi + 1) * 18];
        let d = f16_bits_to_f32(rd_u16(blk, 0));
        let qs = &blk[2..18];
        for j in 0..16 {
            dst[j] = d * f32::from(KVALUES_IQ4NL[usize::from(qs[j] & 0x0F)]);
            dst[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(qs[j] >> 4)]);
        }
    }
}

fn dequant_iq4_xs(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let blk = &src[bi * 136..(bi + 1) * 136];
        let d = f16_bits_to_f32(rd_u16(blk, 0));
        let scales_h = rd_u16(blk, 2);
        let scales_l = &blk[4..8];
        let qs_all = &blk[8..136];
        for ib in 0..8 {
            let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
            #[allow(clippy::cast_precision_loss)]
            let dl = d * ((ls - 32) as f32);
            let qs = &qs_all[ib * 16..(ib + 1) * 16];
            let y = &mut dst[ib * 32..(ib + 1) * 32];
            for j in 0..16 {
                y[j] = dl * f32::from(KVALUES_IQ4NL[usize::from(qs[j] & 0x0F)]);
                y[j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(qs[j] >> 4)]);
            }
        }
    }
}

fn dequant_iq3_s(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let blk = &src[bi * 110..(bi + 1) * 110];
        let d = f16_bits_to_f32(rd_u16(blk, 0));
        let qs_all = &blk[2..66];
        let hi_bits = &blk[66..74];
        let signs_all = &blk[74..106];
        let scales = &blk[106..110];
        for (pair, &sc_byte) in scales.iter().enumerate() {
            let db1 = d * f32::from(1 + 2 * (sc_byte & 0x0F));
            let db2 = d * f32::from(1 + 2 * (sc_byte >> 4));
            for sub in 0..2 {
                let ib32 = pair * 2 + sub;
                let db = if sub == 0 { db1 } else { db2 };
                let qh_b = u16::from(hi_bits[ib32]);
                let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
                let signs = &signs_all[ib32 * 4..(ib32 + 1) * 4];
                for l in 0..4 {
                    let i1 = usize::from(qs[2 * l]) | usize::from((qh_b << (8 - 2 * l)) & 256);
                    let i2 = usize::from(qs[2 * l + 1]) | usize::from((qh_b << (7 - 2 * l)) & 256);
                    let g1 = IQ3S_GRID[i1].to_le_bytes();
                    let g2 = IQ3S_GRID[i2].to_le_bytes();
                    let s = signs[l];
                    let base = ib32 * 32 + l * 8;
                    for j in 0..4 {
                        let sgn1 = if (s & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                        let sgn2 = if (s & KMASK_IQ2XS[j + 4]) != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                        dst[base + j] = db * f32::from(g1[j]) * sgn1;
                        dst[base + j + 4] = db * f32::from(g2[j]) * sgn2;
                    }
                }
            }
        }
    }
}

fn dequant_iq3_xxs(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let blk = &src[bi * 98..(bi + 1) * 98];
        let d = f16_bits_to_f32(rd_u16(blk, 0));
        let qs_all = &blk[2..66];
        let sas_all = &blk[66..98];
        for ib32 in 0..8 {
            let aux32 = rd_u32(sas_all, ib32 * 4);
            #[allow(clippy::cast_precision_loss)]
            let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
            let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
            for l in 0..4 {
                let s = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[usize::from(qs[2 * l])].to_le_bytes();
                let g2 = IQ3XXS_GRID[usize::from(qs[2 * l + 1])].to_le_bytes();
                let base = ib32 * 32 + l * 8;
                for j in 0..4 {
                    let sgn1 = if (s & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    let sgn2 = if (s & KMASK_IQ2XS[j + 4]) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    dst[base + j] = db * f32::from(g1[j]) * sgn1;
                    dst[base + j + 4] = db * f32::from(g2[j]) * sgn2;
                }
            }
        }
    }
}

fn dequant_iq2_s(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let blk = &src[bi * 82..(bi + 1) * 82];
        let d = f16_bits_to_f32(rd_u16(blk, 0));
        let qs_all = &blk[2..34];
        let signs_all = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        for ib32 in 0..8 {
            let db0 = d * (0.5 + f32::from(scales[ib32] & 0x0F)) * 0.25;
            let db1 = d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25;
            let qh_b = u16::from(qh[ib32]);
            for l in 0..4 {
                let dl = if l < 2 { db0 } else { db1 };
                let idx =
                    usize::from(qs_all[ib32 * 4 + l]) | usize::from((qh_b << (8 - 2 * l)) & 0x300);
                let g = IQ2S_GRID[idx].to_le_bytes();
                let s = signs_all[ib32 * 4 + l];
                let base = ib32 * 32 + l * 8;
                for j in 0..8 {
                    let sgn = if (s & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    dst[base + j] = dl * f32::from(g[j]) * sgn;
                }
            }
        }
    }
}

fn dequant_iq2_xs(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let blk = &src[bi * 74..(bi + 1) * 74];
        let d = f16_bits_to_f32(rd_u16(blk, 0));
        let scales = &blk[66..74];
        for (ib32, &sc_byte) in scales.iter().enumerate() {
            let db0 = d * (0.5 + f32::from(sc_byte & 0x0F)) * 0.25;
            let db1 = d * (0.5 + f32::from(sc_byte >> 4)) * 0.25;
            for l in 0..4 {
                let q = rd_u16(blk, 2 + (ib32 * 4 + l) * 2);
                let g = IQ2XS_GRID[usize::from(q & 511)].to_le_bytes();
                let s = KSIGNS_IQ2XS[usize::from(q >> 9)];
                let dl = if l < 2 { db0 } else { db1 };
                let base = ib32 * 32 + l * 8;
                for j in 0..8 {
                    let sgn = if (s & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    dst[base + j] = dl * f32::from(g[j]) * sgn;
                }
            }
        }
    }
}

fn dequant_iq2_xxs(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let blk = &src[bi * 66..(bi + 1) * 66];
        let d = f16_bits_to_f32(rd_u16(blk, 0));
        for ib32 in 0..8 {
            let aux0 = rd_u32(blk, 2 + ib32 * 8).to_le_bytes();
            let aux1 = rd_u32(blk, 2 + ib32 * 8 + 4);
            #[allow(clippy::cast_precision_loss)]
            let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
            for l in 0..4 {
                let g = IQ2XXS_GRID[usize::from(aux0[l])].to_le_bytes();
                let s = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                let base = ib32 * 32 + l * 8;
                for j in 0..8 {
                    let sgn = if (s & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    dst[base + j] = db * f32::from(g[j]) * sgn;
                }
            }
        }
    }
}

fn dequant_iq1_s(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let blk = &src[bi * 50..(bi + 1) * 50];
        let d = f16_bits_to_f32(rd_u16(blk, 0));
        let qs_all = &blk[2..34];
        for ib in 0..8 {
            let qh = rd_u16(blk, 34 + ib * 2);
            let dl = d * f32::from(2 * ((qh >> 12) & 7) + 1);
            let delta = if (qh & 0x8000) != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for l in 0..4 {
                let idx = usize::from(qs_all[ib * 4 + l]) | (usize::from((qh >> (3 * l)) & 7) << 8);
                let packed = IQ1S_GRID_PACKED[idx];
                let base = ib * 32 + l * 8;
                for j in 0..8 {
                    let val = f32::from(i8::try_from((packed >> (2 * j)) & 3).unwrap_or(1) - 1);
                    dst[base + j] = dl * (val + delta);
                }
            }
        }
    }
}

fn dequant_iq1_m(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        let blk = &src[bi * 56..(bi + 1) * 56];
        let qs_all = &blk[0..32];
        let hi_bits = &blk[32..48];
        let sc = [
            rd_u16(blk, 48),
            rd_u16(blk, 50),
            rd_u16(blk, 52),
            rd_u16(blk, 54),
        ];
        let d_bits =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        let d = f16_bits_to_f32(d_bits);
        for ib in 0..8 {
            let shift = 6 * (ib % 2);
            let dl1 = d * f32::from(2 * ((sc[ib / 2] >> shift) & 7) + 1);
            let dl2 = d * f32::from(2 * ((sc[ib / 2] >> (shift + 3)) & 7) + 1);
            let qs = &qs_all[ib * 4..(ib + 1) * 4];
            let qh = &hi_bits[ib * 2..(ib + 1) * 2];
            let idxs = [
                usize::from(qs[0]) | (usize::from(qh[0]) << 8 & 0x700),
                usize::from(qs[1]) | (usize::from(qh[0]) << 4 & 0x700),
                usize::from(qs[2]) | (usize::from(qh[1]) << 8 & 0x700),
                usize::from(qs[3]) | (usize::from(qh[1]) << 4 & 0x700),
            ];
            let deltas = [
                if (qh[0] & 0x08) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh[0] & 0x80) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh[1] & 0x08) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh[1] & 0x80) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
            ];
            for l in 0..4 {
                let dl = if l < 2 { dl1 } else { dl2 };
                let packed = IQ1S_GRID_PACKED[idxs[l]];
                let base = ib * 32 + l * 8;
                for j in 0..8 {
                    let val = f32::from(i8::try_from((packed >> (2 * j)) & 3).unwrap_or(1) - 1);
                    dst[base + j] = dl * (val + deltas[l]);
                }
            }
        }
    }
}

fn dequant_mxfp4(src: &[u8], out: &mut [f32]) {
    for (bi, dst) in out.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let blk = &src[bi * 17..(bi + 1) * 17];
        let d = e8m0_to_f32_half(blk[0]);
        let qs = &blk[1..17];
        for j in 0..16 {
            dst[j] = f32::from(KVALUES_MXFP4[usize::from(qs[j] & 0x0F)]) * d;
            dst[j + 16] = f32::from(KVALUES_MXFP4[usize::from(qs[j] >> 4)]) * d;
        }
    }
}
