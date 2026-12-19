//! FITQ v1.0 sign unpacking (§5.5), Sylvester Hadamard rotation (§7), and `exact` dtype decoders (§5.4).

use crate::ModelError;
use crate::fitq::code::f16_to_f32;

/// Unpacks `n` LSB-first sign bits from little-endian `u32` words (`1` = `-1.0`, `0` = `+1.0`, FITQ §5.5).
///
/// Refuses non-zero unused high bits in the final word per FITQ §5.5 & §11.1.
pub fn unpack_signs(words: &[u32], n: usize) -> Result<Vec<u8>, ModelError> {
    let expected_words = n.div_ceil(32);
    if words.len() != expected_words {
        return Err(ModelError::InvalidShape(format!(
            "sign vector of length {n} expects {expected_words} u32 words, got {}",
            words.len()
        )));
    }
    let rem = n % 32;
    if rem != 0
        && let Some(&last) = words.last()
        && (last >> rem) != 0
    {
        return Err(ModelError::InvalidShape(format!(
            "non-zero unused high sign bits in final word for n={n}"
        )));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let bit = ((words[i >> 5] >> (i & 31)) & 1) as u8;
        out.push(bit);
    }
    Ok(out)
}

/// Applies normalized block Sylvester Walsh-Hadamard transform `H_block` in place in `f64` (FITQ §7.1).
pub fn fwht_f64_in_place(buf: &mut [f64], block: usize) -> Result<(), ModelError> {
    if block == 0 || !block.is_power_of_two() || !buf.len().is_multiple_of(block) {
        return Err(ModelError::InvalidShape(format!(
            "FWHT block {block} must be a power of two dividing len {}",
            buf.len()
        )));
    }
    if block == 1 {
        return Ok(());
    }
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0_f64 / (block as f64).sqrt();
    for chunk in buf.chunks_exact_mut(block) {
        let mut h = 1usize;
        while h < block {
            let step = h * 2;
            let mut i = 0usize;
            while i < block {
                for j in 0..h {
                    let a = chunk[i + j];
                    let b = chunk[i + j + h];
                    chunk[i + j] = a + b;
                    chunk[i + j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
    Ok(())
}

/// Unrotates a `[rows, cols]` matrix `W = diag(sig_out) H_{rot_out} W_tilde H_{rot_in} diag(sig_in)`
/// in `f64`, rounding once to `f32` (FITQ §7.2 / §7.4).
#[allow(clippy::cast_possible_truncation)]
pub fn unrotate_f64_to_f32(
    rotated: &[f32],
    rows: usize,
    cols: usize,
    sig_in: Option<&[u8]>,
    rot_in: usize,
    sig_out: Option<&[u8]>,
    rot_out: usize,
) -> Result<Vec<f32>, ModelError> {
    if rows == 0 || cols == 0 {
        return Err(ModelError::InvalidShape(format!(
            "unrotate requires positive dimensions, got [{rows}, {cols}]"
        )));
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| ModelError::InvalidShape("unrotate element count overflow".into()))?;
    if rotated.len() != total {
        return Err(ModelError::InvalidShape(format!(
            "unrotate expects {total} elements for [{rows}, {cols}], got {}",
            rotated.len()
        )));
    }
    if rot_in == 0 || !rot_in.is_power_of_two() || !cols.is_multiple_of(rot_in) {
        return Err(ModelError::InvalidShape(format!(
            "rot_in={rot_in} must be a power of two dividing cols={cols}"
        )));
    }
    if rot_out == 0 || !rot_out.is_power_of_two() || !rows.is_multiple_of(rot_out) {
        return Err(ModelError::InvalidShape(format!(
            "rot_out={rot_out} must be a power of two dividing rows={rows}"
        )));
    }

    let mut work: Vec<f64> = rotated.iter().map(|&v| f64::from(v)).collect();

    if rot_in > 1 {
        let sin = sig_in.ok_or_else(|| {
            ModelError::InvalidShape(format!("rot_in={rot_in} requires input signs"))
        })?;
        if sin.len() != cols {
            return Err(ModelError::InvalidShape(format!(
                "input signs len {} != cols {cols}",
                sin.len()
            )));
        }
        for row in work.chunks_exact_mut(cols) {
            fwht_f64_in_place(row, rot_in)?;
            for (v, &s) in row.iter_mut().zip(sin.iter()) {
                if s != 0 {
                    *v = -*v;
                }
            }
        }
    }

    if rot_out > 1 {
        let sout = sig_out.ok_or_else(|| {
            ModelError::InvalidShape(format!("rot_out={rot_out} requires output signs"))
        })?;
        if sout.len() != rows {
            return Err(ModelError::InvalidShape(format!(
                "output signs len {} != rows {rows}",
                sout.len()
            )));
        }
        let mut col_buf = vec![0.0_f64; 8 * rows];
        let mut c = 0usize;
        while c + 8 <= cols {
            for r in 0..rows {
                let row_off = r * cols + c;
                for k in 0..8 {
                    col_buf[k * rows + r] = work[row_off + k];
                }
            }
            for k in 0..8 {
                fwht_f64_in_place(&mut col_buf[k * rows..(k + 1) * rows], rot_out)?;
            }
            for r in 0..rows {
                let neg = sout[r] != 0;
                let row_off = r * cols + c;
                for k in 0..8 {
                    let mut val = col_buf[k * rows + r];
                    if neg {
                        val = -val;
                    }
                    work[row_off + k] = val;
                }
            }
            c += 8;
        }
        for c_rem in c..cols {
            for r in 0..rows {
                col_buf[r] = work[r * cols + c_rem];
            }
            fwht_f64_in_place(&mut col_buf[..rows], rot_out)?;
            for r in 0..rows {
                let mut val = col_buf[r];
                if sout[r] != 0 {
                    val = -val;
                }
                work[r * cols + c_rem] = val;
            }
        }
    }

    Ok(work.into_iter().map(|v| v as f32).collect())
}

/// Packs `n` sign flags (`0` = `+1.0`, `1` = `-1.0`) LSB-first into little-endian `u32` words
/// with strictly zero unused high tail bits (exact inverse of [`unpack_signs`], FITQ §5.5 & §11.1).
pub fn pack_signs(neg: &[u8]) -> Result<Vec<u32>, ModelError> {
    if neg.is_empty() {
        return Err(ModelError::InvalidShape(
            "sign vector must be non-empty".into(),
        ));
    }
    let mut words = vec![0u32; neg.len().div_ceil(32)];
    for (i, &bit) in neg.iter().enumerate() {
        if bit > 1 {
            return Err(ModelError::InvalidShape(format!(
                "sign flag at index {i} must be 0 or 1, got {bit}"
            )));
        }
        if bit != 0 {
            words[i >> 5] |= 1u32 << (i & 31);
        }
    }
    Ok(words)
}

/// Generates deterministic Rademacher `±1` sign flags (`0`/`1`) and their packed `u32` words
/// from `(seed, tag)` via BLAKE3 XOF so sibling projections share identical `sign_in` vectors.
pub fn generate_signs(n: usize, seed: u64, tag: &str) -> Result<(Vec<u8>, Vec<u32>), ModelError> {
    if n == 0 {
        return Err(ModelError::InvalidShape(
            "sign vector length must be positive".into(),
        ));
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"OXIL-FITQ-SIGN-v1:");
    hasher.update(&seed.to_le_bytes());
    hasher.update(tag.as_bytes());
    let mut xof = hasher.finalize_xof();
    let mut raw = vec![0u8; n.div_ceil(8)];
    xof.fill(&mut raw);
    let mut flags = Vec::with_capacity(n);
    for i in 0..n {
        flags.push((raw[i >> 3] >> (i & 7)) & 1);
    }
    let words = pack_signs(&flags)?;
    Ok((flags, words))
}

/// Forward Sylvester Hadamard rotation `W_tilde = H_{rot_out} diag(sig_out) W diag(sig_in) H_{rot_in}`
/// computed in `f64` and rounded once to `f32` (exact inverse of [`unrotate_f64_to_f32`], FITQ §7.2).
#[allow(clippy::cast_possible_truncation)]
pub fn rotate_f64_to_f32(
    orig: &[f32],
    rows: usize,
    cols: usize,
    sig_in: Option<&[u8]>,
    rot_in: usize,
    sig_out: Option<&[u8]>,
    rot_out: usize,
) -> Result<Vec<f32>, ModelError> {
    if rows == 0 || cols == 0 {
        return Err(ModelError::InvalidShape(format!(
            "rotate requires positive dimensions, got [{rows}, {cols}]"
        )));
    }
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| ModelError::InvalidShape("rotate element count overflow".into()))?;
    if orig.len() != total {
        return Err(ModelError::InvalidShape(format!(
            "rotate expects {total} elements for [{rows}, {cols}], got {}",
            orig.len()
        )));
    }
    if rot_in == 0 || !rot_in.is_power_of_two() || !cols.is_multiple_of(rot_in) {
        return Err(ModelError::InvalidShape(format!(
            "rot_in={rot_in} must be a power of two dividing cols={cols}"
        )));
    }
    if rot_out == 0 || !rot_out.is_power_of_two() || !rows.is_multiple_of(rot_out) {
        return Err(ModelError::InvalidShape(format!(
            "rot_out={rot_out} must be a power of two dividing rows={rows}"
        )));
    }

    let mut work: Vec<f64> = orig
        .iter()
        .map(|&v| if v.is_finite() { f64::from(v) } else { 0.0 })
        .collect();

    if rot_in > 1 {
        let sin = sig_in.ok_or_else(|| {
            ModelError::InvalidShape(format!("rot_in={rot_in} requires input signs"))
        })?;
        if sin.len() != cols {
            return Err(ModelError::InvalidShape(format!(
                "input signs len {} != cols {cols}",
                sin.len()
            )));
        }
        for row in work.chunks_exact_mut(cols) {
            for (v, &s) in row.iter_mut().zip(sin.iter()) {
                if s != 0 {
                    *v = -*v;
                }
            }
            fwht_f64_in_place(row, rot_in)?;
        }
    }

    if rot_out > 1 {
        let sout = sig_out.ok_or_else(|| {
            ModelError::InvalidShape(format!("rot_out={rot_out} requires output signs"))
        })?;
        if sout.len() != rows {
            return Err(ModelError::InvalidShape(format!(
                "output signs len {} != rows {rows}",
                sout.len()
            )));
        }
        let mut col_buf = vec![0.0_f64; 8 * rot_out];
        for rb in (0..rows).step_by(rot_out) {
            let mut c = 0usize;
            while c + 8 <= cols {
                for lr in 0..rot_out {
                    let neg = sout[rb + lr] != 0;
                    let row_off = (rb + lr) * cols + c;
                    for k in 0..8 {
                        let v = work[row_off + k];
                        col_buf[k * rot_out + lr] = if neg { -v } else { v };
                    }
                }
                for k in 0..8 {
                    fwht_f64_in_place(&mut col_buf[k * rot_out..(k + 1) * rot_out], rot_out)?;
                }
                for lr in 0..rot_out {
                    let row_off = (rb + lr) * cols + c;
                    for k in 0..8 {
                        work[row_off + k] = col_buf[k * rot_out + lr];
                    }
                }
                c += 8;
            }
            for c_rem in c..cols {
                for lr in 0..rot_out {
                    let mut val = work[(rb + lr) * cols + c_rem];
                    if sout[rb + lr] != 0 {
                        val = -val;
                    }
                    col_buf[lr] = val;
                }
                fwht_f64_in_place(&mut col_buf[..rot_out], rot_out)?;
                for lr in 0..rot_out {
                    work[(rb + lr) * cols + c_rem] = col_buf[lr];
                }
            }
        }
    }

    Ok(work
        .into_iter()
        .map(|v| v.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32)
        .collect())
}

/// Checks FITQ §7.4 per-row conformance tolerance (`|got - ref| <= 2^-22 * max_j |ref[r,j]|`, exact `0.0` on zero rows).
#[must_use]
pub fn rowwise_ok(got: &[f32], expected: &[f32], rows: usize, cols: usize) -> bool {
    let Some(total) = rows.checked_mul(cols) else {
        return false;
    };
    if got.len() != total || expected.len() != total {
        return false;
    }
    let eps: f64 = 2.0_f64.powi(-22);
    for r in 0..rows {
        let g_row = &got[r * cols..(r + 1) * cols];
        let e_row = &expected[r * cols..(r + 1) * cols];
        let mut max_abs = 0.0_f64;
        for &ev in e_row {
            if !ev.is_finite() {
                return false;
            }
            max_abs = max_abs.max(f64::from(ev).abs());
        }
        if max_abs == 0.0 {
            if g_row.iter().any(|&v| v != 0.0) {
                return false;
            }
            continue;
        }
        let tol = eps * max_abs;
        for (&gv, &ev) in g_row.iter().zip(e_row.iter()) {
            if !gv.is_finite() || (f64::from(gv) - f64::from(ev)).abs() > tol {
                return false;
            }
        }
    }
    true
}

/// All 15 element data types permitted in FITQ `exact` tensors (§5.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FitqExactDType {
    /// 1-byte boolean (`0` or `1` only).
    Bool,
    /// Unsigned 8-bit integer.
    U8,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 16-bit integer (little-endian).
    U16,
    /// Signed 16-bit integer (little-endian).
    I16,
    /// Unsigned 32-bit integer (little-endian).
    U32,
    /// Signed 32-bit integer (little-endian).
    I32,
    /// Unsigned 64-bit integer (little-endian).
    U64,
    /// Signed 64-bit integer (little-endian).
    I64,
    /// IEEE-754 binary16 (little-endian).
    F16,
    /// Brain floating-point 16 (little-endian).
    Bf16,
    /// IEEE-754 binary32 (little-endian).
    F32,
    /// IEEE-754 binary64 (little-endian).
    F64,
    /// OCP FP8 E4M3FN (`0x7F` / `0xFF` = NaN, no infinity).
    F8E4m3,
    /// IEEE-like FP8 E5M2.
    F8E5m2,
}

impl FitqExactDType {
    /// Parses a FITQ §5.4 dtype name.
    #[must_use]
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "BOOL" => Some(Self::Bool),
            "U8" => Some(Self::U8),
            "I8" => Some(Self::I8),
            "U16" => Some(Self::U16),
            "I16" => Some(Self::I16),
            "U32" => Some(Self::U32),
            "I32" => Some(Self::I32),
            "U64" => Some(Self::U64),
            "I64" => Some(Self::I64),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::Bf16),
            "F32" => Some(Self::F32),
            "F64" => Some(Self::F64),
            "F8_E4M3" => Some(Self::F8E4m3),
            "F8_E5M2" => Some(Self::F8E5m2),
            _ => None,
        }
    }

    /// Canonical FITQ §5.4 dtype name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::F64 => "F64",
            Self::F8E4m3 => "F8_E4M3",
            Self::F8E5m2 => "F8_E5M2",
        }
    }

    /// Size in bytes of a single element.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4m3 | Self::F8E5m2 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::Bf16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    /// Decodes little-endian raw bytes to `f32` values (matching FITQ §5.4 reference reader).
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn decode_to_f32(self, raw: &[u8]) -> Result<Vec<f32>, ModelError> {
        let elem = self.byte_size();
        if !raw.len().is_multiple_of(elem) {
            return Err(ModelError::InvalidShape(format!(
                "exact {} byte length {} not divisible by {elem}",
                self.as_str(),
                raw.len()
            )));
        }
        let n = raw.len() / elem;
        let mut out = Vec::with_capacity(n);
        match self {
            Self::Bool | Self::U8 => {
                for &b in raw {
                    out.push(f32::from(b));
                }
            }
            Self::I8 => {
                for &b in raw {
                    out.push(f32::from(i8::from_le_bytes([b])));
                }
            }
            Self::U16 => {
                for &c in raw.as_chunks::<2>().0 {
                    out.push(f32::from(u16::from_le_bytes(c)));
                }
            }
            Self::I16 => {
                for &c in raw.as_chunks::<2>().0 {
                    out.push(f32::from(i16::from_le_bytes(c)));
                }
            }
            Self::U32 => {
                for &c in raw.as_chunks::<4>().0 {
                    out.push(u32::from_le_bytes(c) as f32);
                }
            }
            Self::I32 => {
                for &c in raw.as_chunks::<4>().0 {
                    out.push(i32::from_le_bytes(c) as f32);
                }
            }
            Self::U64 => {
                for &c in raw.as_chunks::<8>().0 {
                    out.push(u64::from_le_bytes(c) as f32);
                }
            }
            Self::I64 => {
                for &c in raw.as_chunks::<8>().0 {
                    out.push(i64::from_le_bytes(c) as f32);
                }
            }
            Self::F16 => {
                for &c in raw.as_chunks::<2>().0 {
                    out.push(f16_to_f32(u16::from_le_bytes(c)));
                }
            }
            Self::Bf16 => {
                for &c in raw.as_chunks::<2>().0 {
                    let bits = u32::from(u16::from_le_bytes(c)) << 16;
                    out.push(f32::from_bits(bits));
                }
            }
            Self::F32 => {
                for &c in raw.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(c));
                }
            }
            Self::F64 => {
                for &c in raw.as_chunks::<8>().0 {
                    out.push(f64::from_le_bytes(c) as f32);
                }
            }
            Self::F8E4m3 => {
                for &b in raw {
                    out.push(f8_e4m3_to_f32(b));
                }
            }
            Self::F8E5m2 => {
                for &b in raw {
                    out.push(f8_e5m2_to_f32(b));
                }
            }
        }
        Ok(out)
    }
}

/// Converts an OCP FP8 E4M3FN byte to `f32` (FITQ §5.4).
#[inline]
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn f8_e4m3_to_f32(v: u8) -> f32 {
    let sign = if (v & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = i32::from((v >> 3) & 0x0F);
    let mant = u32::from(v & 0x07);
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        return sign * (mant as f32) * 2.0_f32.powi(1 - 7 - 3);
    }
    sign * (1.0_f32 + (mant as f32) / 8.0_f32) * 2.0_f32.powi(exp - 7)
}

/// Converts an FP8 E5M2 byte to `f32` (FITQ §5.4).
#[inline]
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn f8_e5m2_to_f32(v: u8) -> f32 {
    let sign = if (v & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = i32::from((v >> 2) & 0x1F);
    let mant = u32::from(v & 0x03);
    if exp == 31 {
        return if mant == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        };
    }
    if exp == 0 {
        return sign * (mant as f32) * 2.0_f32.powi(1 - 15 - 2);
    }
    sign * (1.0_f32 + (mant as f32) / 4.0_f32) * 2.0_f32.powi(exp - 15)
}
