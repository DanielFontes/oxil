//! High-level FITQ v1.0 matrix (`packed`) and lookup-table (`packedrow`) encoders with Hadamard
//! rotation, optimal `f16` `s_row` initialization, multi-threaded tile encoding, closed-form `f64`
//! least-squares `s_row` + 1-ULP `f16` polish, and split-code fine-digit refinement.

use crate::ModelError;
use crate::fitq::code::{
    TRELLIS_STEP_VALUES, TRELLIS_TILE_STEPS, TRELLIS_TILE_VALUES, TrellisCode, decode_ring,
    decode_step_quad, decode_tile, extract_window, f16_to_f32, ring_word_counts, row_words,
};
use crate::fitq::encode_bits::{
    FITQ_MIN_SCALE_F16, best_f16_ls_scale, f32_to_fitq_scale_f16, pack_fine_quads,
};
use crate::fitq::encode_trellis::{FitqEffort, TrellisScratch, encode_ring, encode_tile};
use crate::fitq::rotation::{pack_signs, rotate_f64_to_f32};

/// Pluggable tile-batch encoder backend (CPU multi-threaded reference or future Metal GPU accelerator).
pub trait FitqTileBackend: Sync {
    /// Encodes a batch of canonical `16x16` tiles into `out_words` (`tiles.len() * code.tile_words()`).
    fn encode_tiles_batch(
        &self,
        tile_targets: &[[f32; TRELLIS_TILE_VALUES]],
        tile_weights: &[[f32; TRELLIS_TILE_STEPS]],
        code: TrellisCode,
        effort: FitqEffort,
        out_words: &mut [u32],
    ) -> Result<(), ModelError>;
}

/// Multi-threaded pure-Rust CPU trellis encoder backend (`std::thread::scope`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuTrellisBackend {
    /// Maximum worker threads (`0` = auto-detect available parallelism, capped at 10).
    pub max_threads: usize,
}

impl CpuTrellisBackend {
    fn thread_count(self) -> usize {
        if self.max_threads > 0 {
            self.max_threads
        } else {
            std::thread::available_parallelism()
                .map_or(8, std::num::NonZero::get)
                .min(10)
        }
    }
}

impl FitqTileBackend for CpuTrellisBackend {
    fn encode_tiles_batch(
        &self,
        tile_targets: &[[f32; TRELLIS_TILE_VALUES]],
        tile_weights: &[[f32; TRELLIS_TILE_STEPS]],
        code: TrellisCode,
        effort: FitqEffort,
        out_words: &mut [u32],
    ) -> Result<(), ModelError> {
        let n_tiles = tile_targets.len();
        let w = code.tile_words();
        if tile_weights.len() != n_tiles || out_words.len() != n_tiles * w {
            return Err(ModelError::InvalidShape(format!(
                "encode_tiles_batch mismatch: tiles={n_tiles}, weights={}, out={}",
                tile_weights.len(),
                out_words.len()
            )));
        }
        if n_tiles == 0 {
            return Ok(());
        }
        let n_threads = self.thread_count().min(n_tiles);
        if n_threads <= 1 || n_tiles < 8 {
            let mut scratch = TrellisScratch::new();
            for i in 0..n_tiles {
                encode_tile(
                    &tile_targets[i],
                    &tile_weights[i],
                    code,
                    effort,
                    &mut scratch,
                    &mut out_words[i * w..(i + 1) * w],
                )?;
            }
            return Ok(());
        }
        let tiles_per = n_tiles.div_ceil(n_threads);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut rem_out = out_words;
            for ti in 0..n_threads {
                let start = ti * tiles_per;
                if start >= n_tiles {
                    break;
                }
                let end = (start + tiles_per).min(n_tiles);
                let count = end - start;
                let (dst_chunk, rest) = rem_out.split_at_mut(count * w);
                rem_out = rest;
                let tgt_chunk = &tile_targets[start..end];
                let wgt_chunk = &tile_weights[start..end];
                handles.push(scope.spawn(move || -> Result<(), ModelError> {
                    let mut scratch = TrellisScratch::new();
                    for i in 0..count {
                        encode_tile(
                            &tgt_chunk[i],
                            &wgt_chunk[i],
                            code,
                            effort,
                            &mut scratch,
                            &mut dst_chunk[i * w..(i + 1) * w],
                        )?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => res?,
                    Err(_) => {
                        return Err(ModelError::UnsupportedFormat(
                            "trellis worker thread panicked".into(),
                        ));
                    }
                }
            }
            Ok(())
        })
    }
}

/// Apple Silicon Metal GPU trellis tile-batch encoder (`oxil-metal`).
///
/// Runs 1 threadgroup (128 threads) per `16x16` tile with exact 256-element bitonic beam selection,
/// bidirectional Pass-1 seam anchor discovery, joint `(last_free_t..64)` ring closure, MSB-first
/// coarse packing, and closed-form optimal planar fine digit packing across all 7 codes (`t2..t6`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalTrellisBackend;

impl FitqTileBackend for MetalTrellisBackend {
    fn encode_tiles_batch(
        &self,
        tile_targets: &[[f32; TRELLIS_TILE_VALUES]],
        tile_weights: &[[f32; TRELLIS_TILE_STEPS]],
        code: TrellisCode,
        effort: FitqEffort,
        out_words: &mut [u32],
    ) -> Result<(), ModelError> {
        let n_tiles = tile_targets.len();
        let w = code.tile_words();
        if tile_weights.len() != n_tiles || out_words.len() != n_tiles * w {
            return Err(ModelError::InvalidShape(format!(
                "MetalTrellisBackend mismatch: tiles={n_tiles}, weights={}, out={}",
                tile_weights.len(),
                out_words.len()
            )));
        }
        if n_tiles == 0 {
            return Ok(());
        }
        let flat_t = tile_targets.as_flattened();
        let flat_w = tile_weights.as_flattened();
        if flat_t.iter().any(|v| !v.is_finite()) {
            return Err(ModelError::InvalidShape(
                "MetalTrellisBackend targets must all be finite".into(),
            ));
        }
        if flat_w.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(ModelError::InvalidShape(
                "MetalTrellisBackend weights must be finite and >= 0".into(),
            ));
        }
        let code_id = u32::try_from(code.code_id())
            .map_err(|_| ModelError::InvalidShape("negative FITQ code_id".into()))?;
        let effort_id = match effort {
            FitqEffort::Fast => 0u32,
            FitqEffort::Standard => 1u32,
            FitqEffort::High => 2u32,
        };
        oxil_metal::fitq_encode_tiles(code_id, effort_id, flat_t, flat_w, out_words)
            .map_err(|e| ModelError::UnsupportedFormat(format!("Metal FITQ encoder failed: {e}")))
    }
}

/// Complete encoded result for a FITQ §5.1 `packed` matrix (`[rows, cols]`).
#[derive(Debug, Clone)]
pub struct EncodedPackedMatrix {
    /// Canonical tile-major `u32` streams (`[rows/16, cols/16, W]`).
    pub streams: Vec<u32>,
    /// Positive finite IEEE-754 binary16 row scales (`[rows]`, §11.1-compliant).
    pub s_row_f16: Vec<u16>,
    /// Exact positive finite FP32 least-squares row scales (`[rows]`, used by `oQh` v2 `tq_rscale`).
    pub s_row_f32: Vec<f32>,
    /// Packed output sign words when `rot_out > 1`, else `None`.
    pub out_signs: Option<Vec<u32>>,
    /// Exact `f32` per-tensor unit scalar (`code.default_unit()`).
    pub unit: f32,
    /// Measured Signal-to-Quantization-Noise Ratio (dB) in rotated basis (= original basis by Parseval).
    pub sqnr_db: f64,
}

/// Complete encoded result for a FITQ §5.6 `packedrow` lookup table (`[rows, cols]`).
#[derive(Debug, Clone)]
pub struct EncodedPackedRows {
    /// Canonical row-major `u32` streams (`[rows, row_words(cols, code)]`).
    pub streams: Vec<u32>,
    /// Positive finite IEEE-754 binary16 row scales (`[rows]`, §11.1-compliant).
    pub scale_f16: Vec<u16>,
    /// Exact `f32` per-tensor unit scalar (`code.default_unit()`).
    pub unit: f32,
    /// Measured Signal-to-Quantization-Noise Ratio (dB).
    pub sqnr_db: f64,
}

/// Code-specific overload guard factor `gamma * M_code` (in standard deviations).
const fn overload_span_sigma(code: TrellisCode) -> f64 {
    match code {
        TrellisCode::T1p5 => 2.15 * 1.60,
        TrellisCode::T2 => 2.374 * 1.60,
        TrellisCode::T2p5 => 2.595 * 1.60,
        TrellisCode::T3 => 2.641 * 1.60,
        TrellisCode::T3p5 => 3.055 * 1.15,
        TrellisCode::T4 => 3.426 * 1.15,
        TrellisCode::T5 => 3.781 * 1.05,
        TrellisCode::T6 => 4.138 * 1.05,
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub(super) fn init_row_scales(
    vals: &[f32],
    rows: usize,
    cols: usize,
    code: TrellisCode,
) -> Vec<u16> {
    let max_span = overload_span_sigma(code);
    let mut scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        let mut ss = 0.0_f64;
        let mut max_abs = 0.0_f64;
        for &w in row {
            if w.is_finite() {
                let wf = f64::from(w);
                ss += wf * wf;
                max_abs = max_abs.max(wf.abs());
            }
        }
        if max_abs <= 0.0 {
            scales.push(FITQ_MIN_SCALE_F16);
        } else {
            let sigma = (ss / cols as f64).sqrt();
            let s_init = sigma.max(max_abs / max_span);
            scales.push(f32_to_fitq_scale_f16(s_init as f32));
        }
    }
    scales
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn repolish_ring_fine(
    words: &mut [u32],
    targets: &[f32],
    code: TrellisCode,
) -> Result<(), ModelError> {
    let n_vals = targets.len();
    let (_, w_c, _) = ring_word_counts(n_vals, code)?;
    let n_steps = n_vals / TRELLIS_STEP_VALUES;
    let ks_c = code.coarse_step_bits();
    let b_c = n_steps * ks_c;
    let l_bits = code.window_bits();
    let inv_delta = 1.0 / (code.split_delta() as f32);
    let f_max = ((1u32 << code.fine_bits()) - 1) as f32;

    let mut fine_quads = Vec::with_capacity(n_steps);
    {
        let coarse = &words[..w_c];
        for t in 0..n_steps {
            let win = extract_window(coarse, b_c, ks_c, l_bits, t);
            let c_scaled = decode_step_quad(code, win, 0, t);
            let base = t * TRELLIS_STEP_VALUES;
            let mut fq = 0u32;
            for j in 0..4 {
                let cs = f32::from(((c_scaled >> (j * 8)) & 0xFF) as u8);
                let f = ((targets[base + j] - cs) * inv_delta)
                    .round()
                    .clamp(0.0, f_max) as u32;
                fq |= f << (j * 8);
            }
            fine_quads.push(fq);
        }
    }
    pack_fine_quads(&fine_quads, code.fine_bits(), &mut words[w_c..])
}

#[allow(clippy::cast_possible_truncation)]
pub(super) fn pack_rotated_tiles(
    rotated: &[f32],
    s_row_f16: &[u16],
    rows: usize,
    cols: usize,
    code: TrellisCode,
    tile_targets: &mut [[f32; TRELLIS_TILE_VALUES]],
    tile_weights: &mut [[f32; TRELLIS_TILE_STEPS]],
) {
    let unit = code.default_unit();
    let centre = code.centre();
    let r_tiles = rows / 16;
    let c_tiles = cols / 16;
    for tr in 0..r_tiles {
        for tc in 0..c_tiles {
            let tidx = tr * c_tiles + tc;
            let mut max_w = 0.0_f32;
            for lr in 0..16 {
                let r = tr * 16 + lr;
                let s_r = f16_to_f32(s_row_f16[r]);
                let inv = 1.0 / (s_r * unit);
                let step_w = (s_r * unit) * (s_r * unit);
                max_w = max_w.max(step_w);
                for st in 0..4 {
                    tile_weights[tidx][lr * 4 + st] = step_w;
                }
                let src_base = r * cols + tc * 16;
                for lc in 0..16 {
                    let wv = rotated[src_base + lc];
                    tile_targets[tidx][lr * 16 + lc] = if wv.is_finite() {
                        wv * inv + centre
                    } else {
                        centre
                    };
                }
            }
            if max_w > 0.0 {
                for w in &mut tile_weights[tidx] {
                    *w = (*w / max_w).max(0.0) + 0.0;
                }
            } else {
                tile_weights[tidx].fill(1.0);
            }
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
pub(super) fn polish_packed_streams(
    rotated: &[f32],
    rows: usize,
    cols: usize,
    code: TrellisCode,
    streams: &mut [u32],
    s_row_f16: &mut [u16],
) -> Result<(Vec<f32>, f64), ModelError> {
    let unit = code.default_unit();
    let centre = code.centre();
    let r_tiles = rows / 16;
    let c_tiles = cols / 16;
    let w_tile = code.tile_words();
    let polish_iters = if code.is_split() { 2 } else { 1 };
    let mut s_row_f32 = vec![0.0_f32; rows];
    let mut decoded_q = vec![0u8; rows * cols];
    let mut tile_buf = [0u8; TRELLIS_TILE_VALUES];
    for iter in 0..polish_iters {
        for tr in 0..r_tiles {
            for tc in 0..c_tiles {
                let tidx = tr * c_tiles + tc;
                decode_tile(
                    &streams[tidx * w_tile..(tidx + 1) * w_tile],
                    code,
                    &mut tile_buf,
                )?;
                for lr in 0..16 {
                    let dst = (tr * 16 + lr) * cols + tc * 16;
                    decoded_q[dst..dst + 16].copy_from_slice(&tile_buf[lr * 16..lr * 16 + 16]);
                }
            }
        }
        for r in 0..rows {
            let mut numer = 0.0_f64;
            let mut denom = 0.0_f64;
            let row_w = &rotated[r * cols..(r + 1) * cols];
            let row_q = &decoded_q[r * cols..(r + 1) * cols];
            for c in 0..cols {
                let wf = if row_w[c].is_finite() {
                    f64::from(row_w[c])
                } else {
                    0.0
                };
                let d_c = (f64::from(row_q[c]) - f64::from(centre)) * f64::from(unit);
                numer += wf * d_c;
                denom += d_c * d_c;
            }
            s_row_f16[r] = best_f16_ls_scale(numer, denom);
            let exact_f32 = if numer.is_finite() && denom.is_finite() && denom > 0.0 && numer > 0.0
            {
                ((numer / denom) as f32).clamp(f16_to_f32(FITQ_MIN_SCALE_F16), f32::MAX / 2.0)
            } else {
                f16_to_f32(FITQ_MIN_SCALE_F16)
            };
            s_row_f32[r] = exact_f32;
        }
        if code.is_split() && iter + 1 < polish_iters {
            let mut t_tgt = [0.0_f32; TRELLIS_TILE_VALUES];
            for tr in 0..r_tiles {
                for tc in 0..c_tiles {
                    let tidx = tr * c_tiles + tc;
                    for lr in 0..16 {
                        let r = tr * 16 + lr;
                        let inv = 1.0 / (f16_to_f32(s_row_f16[r]) * unit);
                        let src_base = r * cols + tc * 16;
                        for lc in 0..16 {
                            let wv = rotated[src_base + lc];
                            t_tgt[lr * 16 + lc] = if wv.is_finite() {
                                wv * inv + centre
                            } else {
                                centre
                            };
                        }
                    }
                    repolish_ring_fine(
                        &mut streams[tidx * w_tile..(tidx + 1) * w_tile],
                        &t_tgt,
                        code,
                    )?;
                }
            }
        }
    }

    let mut sig_pow = 0.0_f64;
    let mut err_pow = 0.0_f64;
    for r in 0..rows {
        let s_r = f64::from(s_row_f32[r]);
        let row_w = &rotated[r * cols..(r + 1) * cols];
        let row_q = &decoded_q[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let wf = if row_w[c].is_finite() {
                f64::from(row_w[c])
            } else {
                0.0
            };
            let rec = ((f64::from(row_q[c]) - f64::from(centre)) * f64::from(unit)) * s_r;
            let diff = wf - rec;
            sig_pow += wf * wf;
            err_pow += diff * diff;
        }
    }
    let sqnr_db = if sig_pow <= 0.0 {
        f64::INFINITY
    } else if err_pow <= 0.0 {
        120.0
    } else {
        10.0 * (sig_pow / err_pow).log10()
    };
    Ok((s_row_f32, sqnr_db))
}

/// Encodes a `[rows, cols]` weight matrix (`rows, cols % 16 == 0`) into canonical FITQ v1.0 `packed`
/// trellis streams with Hadamard rotation, LS `s_row` polish, and split fine refinement.
#[allow(clippy::too_many_arguments)]
pub fn encode_packed_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    code: TrellisCode,
    rot_in: usize,
    rot_out: usize,
    sig_in: Option<&[u8]>,
    sig_out: Option<&[u8]>,
    effort: FitqEffort,
    backend: &dyn FitqTileBackend,
) -> Result<EncodedPackedMatrix, ModelError> {
    if rows == 0 || cols == 0 || !rows.is_multiple_of(16) || !cols.is_multiple_of(16) {
        return Err(ModelError::InvalidShape(format!(
            "encode_packed_matrix shape [{rows}, {cols}] must be positive multiples of 16"
        )));
    }
    let rotated = rotate_f64_to_f32(weights, rows, cols, sig_in, rot_in, sig_out, rot_out)?;
    let out_signs = if rot_out > 1 {
        let sout = sig_out.ok_or_else(|| {
            ModelError::InvalidShape("rot_out > 1 requires output sign flags".into())
        })?;
        Some(pack_signs(sout)?)
    } else {
        None
    };

    let unit = code.default_unit();
    let mut s_row_f16 = init_row_scales(&rotated, rows, cols, code);
    let n_tiles = (rows / 16) * (cols / 16);
    let mut tile_targets = vec![[0.0_f32; TRELLIS_TILE_VALUES]; n_tiles];
    let mut tile_weights = vec![[1.0_f32; TRELLIS_TILE_STEPS]; n_tiles];
    pack_rotated_tiles(
        &rotated,
        &s_row_f16,
        rows,
        cols,
        code,
        &mut tile_targets,
        &mut tile_weights,
    );

    let mut streams = vec![0u32; n_tiles * code.tile_words()];
    backend.encode_tiles_batch(&tile_targets, &tile_weights, code, effort, &mut streams)?;
    let (s_row_f32, sqnr_db) =
        polish_packed_streams(&rotated, rows, cols, code, &mut streams, &mut s_row_f16)?;

    Ok(EncodedPackedMatrix {
        streams,
        s_row_f16,
        s_row_f32,
        out_signs,
        unit,
        sqnr_db,
    })
}

/// Encodes a `[rows, cols]` lookup table (`cols % 32 == 0`) into canonical FITQ §5.6 `packedrow`
/// streams (full 256-value pieces + optional tail ring `cols % 256` with strictly zero pad bits).
pub fn encode_packedrow_table(
    weights: &[f32],
    rows: usize,
    cols: usize,
    code: TrellisCode,
    effort: FitqEffort,
) -> Result<EncodedPackedRows, ModelError> {
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| ModelError::InvalidShape("encode_packedrow_table shape overflow".into()))?;
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) || weights.len() != total {
        return Err(ModelError::InvalidShape(format!(
            "encode_packedrow_table invalid shape [{rows}, {cols}] for {} elements",
            weights.len()
        )));
    }
    let unit = code.default_unit();
    let centre = code.centre();
    let rw = row_words(cols, code)?;
    let total_words = rows
        .checked_mul(rw)
        .ok_or_else(|| ModelError::InvalidShape("encode_packedrow_table word overflow".into()))?;
    let full_pieces = cols / TRELLIS_TILE_VALUES;
    let rem = cols % TRELLIS_TILE_VALUES;
    let w_tile = code.tile_words();
    let mut scale_f16 = init_row_scales(weights, rows, cols, code);
    let mut streams = vec![0u32; total_words];
    let mut scratch = TrellisScratch::new();
    let mut piece_tgt = vec![0.0_f32; TRELLIS_TILE_VALUES];
    let ones_64 = [1.0_f32; TRELLIS_TILE_STEPS];
    let mut row_q = vec![0u8; cols];

    let mut sig_pow = 0.0_f64;
    let mut err_pow = 0.0_f64;
    for r in 0..rows {
        let src = &weights[r * cols..(r + 1) * cols];
        let dst = &mut streams[r * rw..(r + 1) * rw];
        let inv0 = 1.0 / (f16_to_f32(scale_f16[r]) * unit);
        for p in 0..full_pieces {
            let base = p * TRELLIS_TILE_VALUES;
            for i in 0..TRELLIS_TILE_VALUES {
                let wv = src[base + i];
                piece_tgt[i] = if wv.is_finite() {
                    wv * inv0 + centre
                } else {
                    centre
                };
            }
            encode_ring(
                &piece_tgt[..TRELLIS_TILE_VALUES],
                &ones_64,
                code,
                effort,
                &mut scratch,
                &mut dst[p * w_tile..(p + 1) * w_tile],
            )?;
        }
        if rem > 0 {
            let base = full_pieces * TRELLIS_TILE_VALUES;
            let tail_tgt: Vec<f32> = src[base..]
                .iter()
                .map(|&wv| {
                    if wv.is_finite() {
                        wv * inv0 + centre
                    } else {
                        centre
                    }
                })
                .collect();
            let tail_w = vec![1.0_f32; rem / TRELLIS_STEP_VALUES];
            encode_ring(
                &tail_tgt,
                &tail_w,
                code,
                effort,
                &mut scratch,
                &mut dst[full_pieces * w_tile..],
            )?;
        }

        // LS scale polish + optional split fine repolish.
        let iters = if code.is_split() { 2 } else { 1 };
        for it in 0..iters {
            for p in 0..full_pieces {
                let base = p * TRELLIS_TILE_VALUES;
                decode_ring(
                    &dst[p * w_tile..(p + 1) * w_tile],
                    TRELLIS_TILE_VALUES,
                    code,
                    &mut row_q[base..base + TRELLIS_TILE_VALUES],
                )?;
            }
            if rem > 0 {
                let base = full_pieces * TRELLIS_TILE_VALUES;
                decode_ring(&dst[full_pieces * w_tile..], rem, code, &mut row_q[base..])?;
            }
            let mut numer = 0.0_f64;
            let mut denom = 0.0_f64;
            for c in 0..cols {
                let wf = if src[c].is_finite() {
                    f64::from(src[c])
                } else {
                    0.0
                };
                let d_c = (f64::from(row_q[c]) - f64::from(centre)) * f64::from(unit);
                numer += wf * d_c;
                denom += d_c * d_c;
            }
            scale_f16[r] = best_f16_ls_scale(numer, denom);
            if code.is_split() && it + 1 < iters {
                let inv1 = 1.0 / (f16_to_f32(scale_f16[r]) * unit);
                for p in 0..full_pieces {
                    let base = p * TRELLIS_TILE_VALUES;
                    for i in 0..TRELLIS_TILE_VALUES {
                        piece_tgt[i] = if src[base + i].is_finite() {
                            src[base + i] * inv1 + centre
                        } else {
                            centre
                        };
                    }
                    repolish_ring_fine(
                        &mut dst[p * w_tile..(p + 1) * w_tile],
                        &piece_tgt[..TRELLIS_TILE_VALUES],
                        code,
                    )?;
                }
                if rem > 0 {
                    let base = full_pieces * TRELLIS_TILE_VALUES;
                    let tail_tgt: Vec<f32> = src[base..]
                        .iter()
                        .map(|&wv| {
                            if wv.is_finite() {
                                wv * inv1 + centre
                            } else {
                                centre
                            }
                        })
                        .collect();
                    repolish_ring_fine(&mut dst[full_pieces * w_tile..], &tail_tgt, code)?;
                }
            }
        }

        let s_r = f64::from(f16_to_f32(scale_f16[r]));
        for c in 0..cols {
            let wf = if src[c].is_finite() {
                f64::from(src[c])
            } else {
                0.0
            };
            let rec = ((f64::from(row_q[c]) - f64::from(centre)) * f64::from(unit)) * s_r;
            let diff = wf - rec;
            sig_pow += wf * wf;
            err_pow += diff * diff;
        }
    }

    let sqnr_db = if sig_pow <= 0.0 {
        f64::INFINITY
    } else if err_pow <= 0.0 {
        120.0
    } else {
        10.0 * (sig_pow / err_pow).log10()
    };
    Ok(EncodedPackedRows {
        streams,
        scale_f16,
        unit,
        sqnr_db,
    })
}
