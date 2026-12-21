//! FITQ v1.0 trellis code definitions (§6), IEEE-754 half conversion, and tile repacking.
//!
//! All constants and decoding equations follow FITQ Specification v1.0 §6.1-§6.7
//! (`https://github.com/Morrowmake/fitq/blob/main/FORMAT.md`, Copyright 2026 Morrowmake, CC BY 4.0).

use crate::ModelError;

/// Number of output values produced per trellis step (`V = 4` across all seven FITQ codes).
pub const TRELLIS_STEP_VALUES: usize = 4;

/// Number of weights in one canonical `16 x 16` trellis tile.
pub const TRELLIS_TILE_VALUES: usize = 256;

/// Number of `V = 4` steps in one canonical `16 x 16` trellis tile (`256 / 4`).
pub const TRELLIS_TILE_STEPS: usize = 64;

/// Number of consecutive tiles grouped along the input axis for coalesced 32-lane Metal loads.
pub const KERNEL_COL_GROUP_TILES: usize = 32;

/// Phase multipliers for the monolithic `SyAv` family (`t2`, `t2p5`, `t3`; FITQ §6.2).
pub const SYAV_K: [u32; 4] = [0x229C_08B7, 0x1721_C301, 0x1CBE_79B1, 0xEF93_FDED];

/// Primary coarse multipliers for the split-trellis family (`t3p5`, `t4`, `t5`, `t6`; FITQ §6.3).
pub const STEP_K0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];

/// Secondary coarse multipliers for the `Q3` split-trellis codes (`t4`, `t5`, `t6`; FITQ §6.3).
pub const STEP_K1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

/// The eight trellis code types (`t1p5` OXIL 1.5-bpw extension + seven FITQ v1.0 codes `t2..t6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrellisCode {
    /// 1.5 bpw monolithic 24-bit `SyAv` trellis (`12` u32 words / tile, `code_id = 7`).
    T1p5,
    /// 2.0 bpw monolithic `SyAv` trellis (`16` u32 words / tile).
    T2,
    /// 2.5 bpw monolithic `SyAv` trellis (`20` u32 words / tile).
    T2p5,
    /// 3.0 bpw monolithic `SyAv` trellis (`24` u32 words / tile).
    T3,
    /// 3.5 bpw split `Q2` + 2-bit fine trellis (`28` u32 words / tile).
    T3p5,
    /// 4.0 bpw split `Q3` + 2-bit fine trellis (`32` u32 words / tile).
    T4,
    /// 5.0 bpw split `Q3` + 3-bit fine trellis (`40` u32 words / tile).
    T5,
    /// 6.0 bpw split `Q3` + 4-bit fine trellis (`48` u32 words / tile).
    T6,
}

impl TrellisCode {
    /// All eight trellis codes in ascending bit-rate order (`t1p5` + FITQ v1.0 `t2..t6`).
    pub const ALL: [Self; 8] = [
        Self::T1p5,
        Self::T2,
        Self::T2p5,
        Self::T3,
        Self::T3p5,
        Self::T4,
        Self::T5,
        Self::T6,
    ];

    /// Parses a canonical FITQ code identifier (`"t1p5"`, `"t2"`, `"t2p5"`, ..., `"t6"`).
    #[must_use]
    pub fn from_str_name(name: &str) -> Option<Self> {
        match name {
            "t1p5" => Some(Self::T1p5),
            "t2" => Some(Self::T2),
            "t2p5" => Some(Self::T2p5),
            "t3" => Some(Self::T3),
            "t3p5" => Some(Self::T3p5),
            "t4" => Some(Self::T4),
            "t5" => Some(Self::T5),
            "t6" => Some(Self::T6),
            _ => None,
        }
    }

    /// Deduces the code uniquely from the number of `u32` words in one `16 x 16` tile (`W`).
    #[must_use]
    pub const fn from_tile_words(words: usize) -> Option<Self> {
        match words {
            12 => Some(Self::T1p5),
            16 => Some(Self::T2),
            20 => Some(Self::T2p5),
            24 => Some(Self::T3),
            28 => Some(Self::T3p5),
            32 => Some(Self::T4),
            40 => Some(Self::T5),
            48 => Some(Self::T6),
            _ => None,
        }
    }

    /// Canonical FITQ code string (`"t1p5"`, `"t2"`..`"t6"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::T1p5 => "t1p5",
            Self::T2 => "t2",
            Self::T2p5 => "t2p5",
            Self::T3 => "t3",
            Self::T3p5 => "t3p5",
            Self::T4 => "t4",
            Self::T5 => "t5",
            Self::T6 => "t6",
        }
    }

    /// Canonical integer code identifier passed to Metal kernels (`0=t2` .. `6=t6`, `7=t1p5`).
    #[must_use]
    pub const fn code_id(self) -> i32 {
        match self {
            Self::T2 => 0,
            Self::T2p5 => 1,
            Self::T3 => 2,
            Self::T3p5 => 3,
            Self::T4 => 4,
            Self::T5 => 5,
            Self::T6 => 6,
            Self::T1p5 => 7,
        }
    }

    /// Nominal bits per weight (`1.5` .. `6.0`).
    #[must_use]
    pub const fn bits_per_weight(self) -> f32 {
        match self {
            Self::T1p5 => 1.5,
            Self::T2 => 2.0,
            Self::T2p5 => 2.5,
            Self::T3 => 3.0,
            Self::T3p5 => 3.5,
            Self::T4 => 4.0,
            Self::T5 => 5.0,
            Self::T6 => 6.0,
        }
    }

    /// Trellis state window width `L` in bits (`24` for `t1p5` & `t3p5`, `32` for all others).
    #[must_use]
    pub const fn window_bits(self) -> usize {
        match self {
            Self::T1p5 | Self::T3p5 => 24,
            _ => 32,
        }
    }

    /// Total stream bits advanced per `V = 4` step (`kS`).
    #[must_use]
    pub const fn step_bits(self) -> usize {
        match self {
            Self::T1p5 => 6,
            Self::T2 => 8,
            Self::T2p5 => 10,
            Self::T3 => 12,
            Self::T3p5 => 14,
            Self::T4 => 16,
            Self::T5 => 20,
            Self::T6 => 24,
        }
    }

    /// Coarse stream bits per step (`kS_c` for split codes, equal to `step_bits` for `SyAv`).
    #[must_use]
    pub const fn coarse_step_bits(self) -> usize {
        match self {
            Self::T2p5 => 10,
            Self::T3 => 12,
            Self::T1p5 | Self::T3p5 => 6,
            Self::T2 | Self::T4 | Self::T5 | Self::T6 => 8,
        }
    }

    /// Planar fine bits per weight (`0` for `SyAv`, `2..=4` for split codes).
    #[must_use]
    pub const fn fine_bits(self) -> usize {
        match self {
            Self::T1p5 | Self::T2 | Self::T2p5 | Self::T3 => 0,
            Self::T3p5 | Self::T4 => 2,
            Self::T5 => 3,
            Self::T6 => 4,
        }
    }

    /// Number of `u32` words in one `16 x 16` tile (`W`).
    #[must_use]
    pub const fn tile_words(self) -> usize {
        match self {
            Self::T1p5 => 12,
            Self::T2 => 16,
            Self::T2p5 => 20,
            Self::T3 => 24,
            Self::T3p5 => 28,
            Self::T4 => 32,
            Self::T5 => 40,
            Self::T6 => 48,
        }
    }

    /// Number of coarse `u32` words in one `16 x 16` tile (`W_c`).
    #[must_use]
    pub const fn coarse_tile_words(self) -> usize {
        match self {
            Self::T2p5 => 20,
            Self::T3 => 24,
            Self::T1p5 | Self::T3p5 => 12,
            Self::T2 | Self::T4 | Self::T5 | Self::T6 => 16,
        }
    }

    /// Number of planar fine `u32` words in one `16 x 16` tile (`W_f`).
    #[must_use]
    pub const fn fine_tile_words(self) -> usize {
        self.tile_words() - self.coarse_tile_words()
    }

    /// `true` for the split-trellis family (`t3p5`, `t4`, `t5`, `t6`).
    #[must_use]
    pub const fn is_split(self) -> bool {
        self.fine_bits() > 0
    }

    /// `true` for `Q2` coarse scoring (`t3p5`); `false` for `Q3` (`t4`, `t5`, `t6`).
    #[must_use]
    pub const fn is_q2(self) -> bool {
        matches!(self, Self::T3p5)
    }

    /// Coarse scale multiplier `sc` in split combine `sc * c + delta * f`.
    #[must_use]
    pub const fn split_sc(self) -> u32 {
        match self {
            Self::T3p5 | Self::T4 => 1,
            Self::T5 | Self::T6 => 4,
            Self::T1p5 | Self::T2 | Self::T2p5 | Self::T3 => 0,
        }
    }

    /// Fine multiplier `delta` in split combine `sc * c + delta * f`.
    #[must_use]
    pub const fn split_delta(self) -> u32 {
        match self {
            Self::T3p5 | Self::T4 => 4,
            Self::T5 => 7,
            Self::T6 => 3,
            Self::T1p5 | Self::T2 | Self::T2p5 | Self::T3 => 0,
        }
    }

    /// Exact numerator of `centre = centre_256 / 256.0` (FITQ §6.2-§6.3).
    #[must_use]
    pub const fn centre_256(self) -> u32 {
        match self {
            Self::T1p5 | Self::T2 | Self::T2p5 | Self::T3 => 32_347,
            Self::T3p5 => 5_376,
            Self::T4 => 7_296,
            Self::T5 => 29_312,
            Self::T6 => 28_800,
        }
    }

    /// Exact dyadic `f32` centre value `centre_256 / 256.0`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub const fn centre(self) -> f32 {
        (self.centre_256() as f32) / 256.0
    }

    /// Default `effort = 1` unit scalar (`f32` bit pattern from FITQ §6.8).
    #[must_use]
    pub const fn default_unit(self) -> f32 {
        match self {
            Self::T1p5 | Self::T2 => f32::from_bits(0x3C99_E99B),
            Self::T2p5 => f32::from_bits(0x3CA8_4241),
            Self::T3 => f32::from_bits(0x3CAB_35F1),
            Self::T3p5 => f32::from_bits(0x3E14_F4B8),
            Self::T4 => f32::from_bits(0x3DF6_2ACF),
            Self::T5 => f32::from_bits(0x3D07_3D59),
            Self::T6 => f32::from_bits(0x3D16_A4F8),
        }
    }
}

/// Computes `(total_words, coarse_words, fine_words)` for a ring of `n_vals` (`n_vals > 0`, `n_vals % 32 == 0`).
pub(crate) fn ring_word_counts(
    n_vals: usize,
    code: TrellisCode,
) -> Result<(usize, usize, usize), ModelError> {
    if n_vals == 0 || !n_vals.is_multiple_of(32) {
        return Err(ModelError::InvalidShape(format!(
            "trellis ring length {n_vals} must be a positive multiple of 32"
        )));
    }
    let n_steps = n_vals / TRELLIS_STEP_VALUES;
    if code.is_split() {
        let b_c = n_steps
            .checked_mul(code.coarse_step_bits())
            .ok_or_else(|| ModelError::InvalidShape("ring coarse bit count overflow".into()))?;
        let w_c = b_c.div_ceil(32);
        let f_bits = n_steps
            .checked_mul(code.fine_bits())
            .ok_or_else(|| ModelError::InvalidShape("ring fine bit count overflow".into()))?;
        let w_f = f_bits / 8;
        let total = w_c
            .checked_add(w_f)
            .ok_or_else(|| ModelError::InvalidShape("ring word count overflow".into()))?;
        Ok((total, w_c, w_f))
    } else {
        let b = n_steps
            .checked_mul(code.step_bits())
            .ok_or_else(|| ModelError::InvalidShape("ring bit count overflow".into()))?;
        let w = b.div_ceil(32);
        Ok((w, w, 0))
    }
}

/// Number of `u32` words per row of a `packedrow` table of width `cols` (`cols % 32 == 0`, FITQ §5.6).
pub fn row_words(cols: usize, code: TrellisCode) -> Result<usize, ModelError> {
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(ModelError::InvalidShape(format!(
            "packedrow width {cols} must be a positive multiple of 32"
        )));
    }
    let full = cols / TRELLIS_TILE_VALUES;
    let rem = cols % TRELLIS_TILE_VALUES;
    let tail_words = if rem > 0 {
        ring_word_counts(rem, code)?.0
    } else {
        0
    };
    full.checked_mul(code.tile_words())
        .and_then(|v| v.checked_add(tail_words))
        .ok_or_else(|| ModelError::InvalidShape("packedrow row_words overflow".into()))
}

/// Validates that all unused low pad bits in a trellis ring are zero (FITQ §5.6, §6.2, §11.1).
pub fn check_ring_pad_bits(
    words: &[u32],
    n_vals: usize,
    code: TrellisCode,
) -> Result<bool, ModelError> {
    let (total_w, w_c, _) = ring_word_counts(n_vals, code)?;
    if words.len() != total_w {
        return Err(ModelError::InvalidShape(format!(
            "{}: ring of {n_vals} values requires {total_w} words, got {}",
            code.as_str(),
            words.len()
        )));
    }
    let n_steps = n_vals / TRELLIS_STEP_VALUES;
    let b_c = n_steps
        .checked_mul(code.coarse_step_bits())
        .ok_or_else(|| ModelError::InvalidShape("ring coarse bit count overflow".into()))?;
    let pad = w_c
        .checked_mul(32)
        .and_then(|v| v.checked_sub(b_c))
        .ok_or_else(|| ModelError::InvalidShape("ring pad bit count overflow".into()))?;
    if pad == 0 {
        return Ok(true);
    }
    let mask = (1u32 << pad) - 1;
    Ok((words[w_c - 1] & mask) == 0)
}

/// Extracts the `L`-bit MSB-first tail-biting window for step `t` from `coarse_words`.
#[inline]
pub(super) fn extract_window(
    coarse_words: &[u32],
    b_bits: usize,
    ks_c: usize,
    l_bits: usize,
    t: usize,
) -> u32 {
    let end = (t + 1) * ks_c;
    if b_bits == 32 * coarse_words.len() {
        let start = (end + b_bits - l_bits) % b_bits;
        let wi = start >> 5;
        let shift = start & 31;
        let raw = if shift == 0 {
            coarse_words[wi]
        } else {
            let next = if wi + 1 == coarse_words.len() {
                0
            } else {
                wi + 1
            };
            (coarse_words[wi] << shift) | (coarse_words[next] >> (32 - shift))
        };
        if l_bits == 32 {
            raw
        } else {
            raw >> (32 - l_bits)
        }
    } else {
        let mut x = 0u32;
        for j in (0..l_bits).rev() {
            let pos = (end + b_bits - 1 - j) % b_bits;
            let bit = (coarse_words[pos >> 5] >> (31 - (pos & 31))) & 1;
            x = (x << 1) | bit;
        }
        x
    }
}

/// Extracts the 4-byte planar fine word for step `t` (FITQ §6.3).
#[inline]
fn extract_fine_word(fine_words: &[u32], f_bits: usize, t: usize) -> u32 {
    match f_bits {
        2 => (fine_words[t >> 2] >> (2 * (t & 3))) & 0x0303_0303,
        4 => (fine_words[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F,
        3 => {
            let g = t >> 3;
            let u0 = fine_words[3 * g];
            let u1 = fine_words[3 * g + 1];
            let u2 = fine_words[3 * g + 2];
            match t & 7 {
                0 => u0 & 0x0707_0707,
                1 => (u0 >> 3) & 0x0707_0707,
                2 => u1 & 0x0707_0707,
                3 => (u1 >> 3) & 0x0707_0707,
                4 => u2 & 0x0707_0707,
                5 => (u2 >> 3) & 0x0707_0707,
                6 => ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404),
                _ => ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606),
            }
        }
        _ => 0,
    }
}

/// Decodes one step's packed 4-byte quad `r_t` from window `window` and optional planar fine `fine`.
#[inline]
#[must_use]
pub fn decode_step_quad(code: TrellisCode, window: u32, fine: u32, step_phase: usize) -> u32 {
    let phase = step_phase & 3;
    if !code.is_split() {
        let prod = window.wrapping_mul(SYAV_K[phase]);
        let masked = prod & 0x8787_8787;
        return masked.wrapping_add(masked << 4).wrapping_add(prod);
    }
    let primary = window.wrapping_mul(STEP_K0[phase]);
    let mut coarse = (primary & 0x0F0F_0F0F).wrapping_add((primary >> 4) & 0x0F0F_0F0F);
    if !code.is_q2() {
        let secondary = window.wrapping_mul(STEP_K1[phase]);
        coarse = coarse.wrapping_add(secondary & 0x0F0F_0F0F);
    }
    code.split_sc()
        .wrapping_mul(coarse)
        .wrapping_add(code.split_delta().wrapping_mul(fine))
}

/// Decodes a FITQ trellis ring of `n_vals` (`n_vals > 0`, `n_vals % 32 == 0`) into `out` (`len == n_vals`).
pub fn decode_ring(
    words: &[u32],
    n_vals: usize,
    code: TrellisCode,
    out: &mut [u8],
) -> Result<(), ModelError> {
    let (total_w, w_c, _) = ring_word_counts(n_vals, code)?;
    if words.len() != total_w || out.len() != n_vals {
        return Err(ModelError::InvalidShape(format!(
            "{}: decode_ring expects {total_w} words and {n_vals} output bytes, got {} and {}",
            code.as_str(),
            words.len(),
            out.len()
        )));
    }
    let n_steps = n_vals / TRELLIS_STEP_VALUES;
    let ks_c = code.coarse_step_bits();
    let b_c = n_steps * ks_c;
    let l_bits = code.window_bits();
    let coarse = &words[..w_c];
    let fine = &words[w_c..];
    let f_bits = code.fine_bits();

    for t in 0..n_steps {
        let x = extract_window(coarse, b_c, ks_c, l_bits, t);
        let f_t = if f_bits > 0 {
            extract_fine_word(fine, f_bits, t)
        } else {
            0
        };
        let packed = decode_step_quad(code, x, f_t, t);
        let base = t * TRELLIS_STEP_VALUES;
        out[base] = (packed & 0xFF) as u8;
        out[base + 1] = ((packed >> 8) & 0xFF) as u8;
        out[base + 2] = ((packed >> 16) & 0xFF) as u8;
        out[base + 3] = ((packed >> 24) & 0xFF) as u8;
    }
    Ok(())
}

/// Decodes one canonical `16 x 16` trellis tile (`W` `u32` words -> `256` bytes in row-major tile order).
pub fn decode_tile(
    words: &[u32],
    code: TrellisCode,
    out: &mut [u8; TRELLIS_TILE_VALUES],
) -> Result<(), ModelError> {
    decode_ring(words, TRELLIS_TILE_VALUES, code, out.as_mut_slice())
}

/// Decodes a `packedrow` table (`[rows, row_words(cols, code)]` -> row-major `[rows * cols]` bytes).
pub fn decode_packed_rows(
    words: &[u32],
    rows: usize,
    cols: usize,
    code: TrellisCode,
) -> Result<Vec<u8>, ModelError> {
    let rw = row_words(cols, code)?;
    let expected = rows
        .checked_mul(rw)
        .ok_or_else(|| ModelError::InvalidShape("packedrow word count overflow".into()))?;
    if words.len() != expected {
        return Err(ModelError::InvalidShape(format!(
            "packedrow expects {expected} words, got {}",
            words.len()
        )));
    }
    let total_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| ModelError::InvalidShape("packedrow element count overflow".into()))?;
    let full = cols / TRELLIS_TILE_VALUES;
    let rem = cols % TRELLIS_TILE_VALUES;
    let w_tile = code.tile_words();
    let mut out = vec![0u8; total_elems];

    for r in 0..rows {
        let row_w = &words[r * rw..(r + 1) * rw];
        let row_out = &mut out[r * cols..(r + 1) * cols];
        for p in 0..full {
            decode_ring(
                &row_w[p * w_tile..(p + 1) * w_tile],
                TRELLIS_TILE_VALUES,
                code,
                &mut row_out[p * TRELLIS_TILE_VALUES..(p + 1) * TRELLIS_TILE_VALUES],
            )?;
        }
        if rem > 0 {
            decode_ring(
                &row_w[full * w_tile..],
                rem,
                code,
                &mut row_out[full * TRELLIS_TILE_VALUES..],
            )?;
        }
    }
    Ok(out)
}

/// Returns `true` if IEEE-754 binary16 `bits` is finite (not NaN or Inf).
#[inline]
#[must_use]
pub const fn f16_is_finite(bits: u16) -> bool {
    (bits & 0x7C00) != 0x7C00
}

/// Returns `true` if IEEE-754 binary16 `bits` represents `+0.0` or `-0.0`.
#[inline]
#[must_use]
pub const fn f16_is_zero(bits: u16) -> bool {
    bits.trailing_zeros() >= 15
}

/// Exact IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, signed zero, inf, NaN).
#[inline]
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize leading 1 bit into implicit IEEE-754 fp32 mantissa bit 23.
        let shift = mant.leading_zeros() - 21; // mant in 1..=1023 => leading_zeros in 22..=31 => shift in 1..=10
        let f32_exp = (127 - 14 - shift) << 23;
        let f32_mant = (mant << (shift + 13)) & 0x007F_FFFF;
        return f32::from_bits(sign | f32_exp | f32_mant);
    }
    if exp == 31 {
        let f32_mant = mant << 13;
        return f32::from_bits(sign | 0x7F80_0000 | f32_mant);
    }
    let f32_exp = (exp + (127 - 15)) << 23;
    let f32_mant = mant << 13;
    f32::from_bits(sign | f32_exp | f32_mant)
}

/// Computes the exact FITQ §6.7 rotated weight `((f32(q) - centre) * unit) * s_row` (no FMA).
#[inline]
#[must_use]
pub fn q_to_rotated_weight(q: u8, code: TrellisCode, unit: f32, s_row: f32) -> f32 {
    let diff = f32::from(q) - code.centre();
    let scaled = diff * unit;
    scaled * s_row
}

// Intra-tile word permutation mapping `repacked_idx -> canonical_fitq_idx` so each of the four
// 4-row quad groups begins with 4 contiguous leading words (`uint4` coalesced Metal load).
const ORDER_T1P5: [usize; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const ORDER_T2: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
const ORDER_T2P5: [usize; 20] = [
    0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 4, 9, 14, 19,
];
const ORDER_T3: [usize; 24] = [
    0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21, 4, 5, 10, 11, 16, 17, 22, 23,
];
const ORDER_T3P5: [usize; 28] = [
    12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11,
];
const ORDER_T4: [usize; 32] = [
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15,
];
const ORDER_T5: [usize; 40] = [
    16, 17, 18, 19, 22, 23, 24, 25, 28, 29, 30, 31, 34, 35, 36, 37, 20, 21, 0, 1, 2, 3, 26, 27, 4,
    5, 6, 7, 32, 33, 8, 9, 10, 11, 38, 39, 12, 13, 14, 15,
];
const ORDER_T6: [usize; 48] = [
    16, 17, 18, 19, 24, 25, 26, 27, 32, 33, 34, 35, 40, 41, 42, 43, 20, 21, 22, 23, 0, 1, 2, 3, 28,
    29, 30, 31, 4, 5, 6, 7, 36, 37, 38, 39, 8, 9, 10, 11, 44, 45, 46, 47, 12, 13, 14, 15,
];

/// Returns the intra-tile permutation `repacked_idx -> canonical_fitq_idx` of length `code.tile_words()`.
#[must_use]
pub const fn tile_word_order(code: TrellisCode) -> &'static [usize] {
    match code {
        TrellisCode::T1p5 => &ORDER_T1P5,
        TrellisCode::T2 => &ORDER_T2,
        TrellisCode::T2p5 => &ORDER_T2P5,
        TrellisCode::T3 => &ORDER_T3,
        TrellisCode::T3p5 => &ORDER_T3P5,
        TrellisCode::T4 => &ORDER_T4,
        TrellisCode::T5 => &ORDER_T5,
        TrellisCode::T6 => &ORDER_T6,
    }
}

/// Repacks one 16-row tile-row (`k_tiles * W` canonical words) into Metal kernel column-group order.
pub fn repack_tile_row(
    canonical_row: &[u32],
    k_tiles: usize,
    code: TrellisCode,
    dst: &mut [u32],
) -> Result<(), ModelError> {
    let w = code.tile_words();
    let expected = k_tiles
        .checked_mul(w)
        .ok_or_else(|| ModelError::InvalidShape("repack_tile_row word count overflow".into()))?;
    if canonical_row.len() != expected || dst.len() != expected {
        return Err(ModelError::InvalidShape(format!(
            "repack_tile_row expects {expected} words, got {} -> {}",
            canonical_row.len(),
            dst.len()
        )));
    }
    let order = tile_word_order(code);
    let q_groups = w / 4;
    let mut tile_off = 0usize;
    while tile_off < k_tiles {
        let gw = (k_tiles - tile_off).min(KERNEL_COL_GROUP_TILES);
        let group_dst = &mut dst[tile_off * w..(tile_off + gw) * w];
        for tc in 0..gw {
            let src_tile = &canonical_row[(tile_off + tc) * w..(tile_off + tc + 1) * w];
            for qg in 0..q_groups {
                let d_base = (qg * gw + tc) * 4;
                for lane4 in 0..4 {
                    group_dst[d_base + lane4] = src_tile[order[qg * 4 + lane4]];
                }
            }
        }
        tile_off += gw;
    }
    Ok(())
}

/// Repacks canonical tile-major words (`[n_rows/16, k_cols/16, W]`) into Metal kernel tile-group order.
pub fn repack_tile_words(
    canonical: &[u32],
    n_rows: usize,
    k_cols: usize,
    code: TrellisCode,
) -> Result<Vec<u32>, ModelError> {
    if n_rows == 0 || k_cols == 0 || !n_rows.is_multiple_of(16) || !k_cols.is_multiple_of(16) {
        return Err(ModelError::InvalidShape(format!(
            "trellis matrix shape [{n_rows}, {k_cols}] must be positive multiples of 16"
        )));
    }
    let tr_count = n_rows / 16;
    let k_tiles = k_cols / 16;
    let row_len = k_tiles
        .checked_mul(code.tile_words())
        .ok_or_else(|| ModelError::InvalidShape("repack_tile_words row length overflow".into()))?;
    let expected = tr_count
        .checked_mul(row_len)
        .ok_or_else(|| ModelError::InvalidShape("repack_tile_words total overflow".into()))?;
    if canonical.len() != expected {
        return Err(ModelError::InvalidShape(format!(
            "repack_tile_words expects {expected} words, got {}",
            canonical.len()
        )));
    }
    let mut out = vec![0u32; expected];
    for tr in 0..tr_count {
        let start = tr * row_len;
        let end = start + row_len;
        repack_tile_row(&canonical[start..end], k_tiles, code, &mut out[start..end])?;
    }
    Ok(out)
}

/// Inverse of [`repack_tile_words`]: converts Metal kernel tile-group order back to canonical `[n/16, k/16, W]`.
pub fn unrepack_tile_words(
    repacked: &[u32],
    n_rows: usize,
    k_cols: usize,
    code: TrellisCode,
) -> Result<Vec<u32>, ModelError> {
    if n_rows == 0 || k_cols == 0 || !n_rows.is_multiple_of(16) || !k_cols.is_multiple_of(16) {
        return Err(ModelError::InvalidShape(format!(
            "trellis matrix shape [{n_rows}, {k_cols}] must be positive multiples of 16"
        )));
    }
    let tr_count = n_rows / 16;
    let k_tiles = k_cols / 16;
    let w = code.tile_words();
    let row_len = k_tiles.checked_mul(w).ok_or_else(|| {
        ModelError::InvalidShape("unrepack_tile_words row length overflow".into())
    })?;
    let expected = tr_count
        .checked_mul(row_len)
        .ok_or_else(|| ModelError::InvalidShape("unrepack_tile_words total overflow".into()))?;
    if repacked.len() != expected {
        return Err(ModelError::InvalidShape(format!(
            "unrepack_tile_words expects {expected} words, got {}",
            repacked.len()
        )));
    }
    let order = tile_word_order(code);
    let q_groups = w / 4;
    let mut out = vec![0u32; expected];
    for tr in 0..tr_count {
        let src_row = &repacked[tr * row_len..(tr + 1) * row_len];
        let dst_row = &mut out[tr * row_len..(tr + 1) * row_len];
        let mut tile_off = 0usize;
        while tile_off < k_tiles {
            let gw = (k_tiles - tile_off).min(KERNEL_COL_GROUP_TILES);
            let group_src = &src_row[tile_off * w..(tile_off + gw) * w];
            for tc in 0..gw {
                let dst_tile = &mut dst_row[(tile_off + tc) * w..(tile_off + tc + 1) * w];
                for qg in 0..q_groups {
                    let s_base = (qg * gw + tc) * 4;
                    for lane4 in 0..4 {
                        dst_tile[order[qg * 4 + lane4]] = group_src[s_base + lane4];
                    }
                }
            }
            tile_off += gw;
        }
    }
    Ok(out)
}
