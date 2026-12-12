//! 3D interleaved `M-RoPE` (`mrope_section = [11, 11, 10]`) position indexing and `(cos, sin)` builder.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape, TokenId};

use crate::ModelError;
use crate::vision_config::VisionSpecialTokens;

/// Post-merge 3D visual token grid `(t, h_merged, w_merged)` for one visual span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisualGrid {
    /// Temporal blocks (`1` for still images and per-timestamp video frame pairs).
    pub t: usize,
    /// Merged spatial height (`grid_h / spatial_merge_size`).
    pub h: usize,
    /// Merged spatial width (`grid_w / spatial_merge_size`).
    pub w: usize,
}

impl VisualGrid {
    /// Total merged LLM visual tokens produced by this grid.
    #[must_use]
    pub const fn token_count(self) -> usize {
        self.t * self.h * self.w
    }
}

/// 3D `(T, H, W)` rotary position IDs for a multimodal prompt plus the trailing 1D decode delta.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MropePositions {
    /// Temporal position per token (`len == tokens.len()`).
    pub pos_t: Vec<i32>,
    /// Vertical spatial position per token (`len == tokens.len()`).
    pub pos_h: Vec<i32>,
    /// Horizontal spatial position per token (`len == tokens.len()`).
    pub pos_w: Vec<i32>,
    /// Offset `next_1d_pos - (start_kv_offset + tokens.len())` added to subsequent 1D `RoPE` steps.
    pub position_delta: i32,
}

/// Computes exact `Qwen4` 3D `M-RoPE` position IDs across interleaved text and visual spans.
///
/// Every contiguous run of `<|image_pad|>` or `<|video_pad|>` consumes the next [`VisualGrid`] in
/// reading order, assigning `(cur + t, cur + r, cur + c)` and advancing `cur += max(t, h, w)`.
/// Pure text tokens get `(cur, cur, cur)` and advance `cur += 1`, collapsing bit-for-bit to 1D `RoPE`.
pub fn build_mrope_positions(
    tokens: &[TokenId],
    grids: &[VisualGrid],
    special: VisionSpecialTokens,
    start_rope_pos: i32,
    start_kv_offset: usize,
) -> Result<MropePositions, ModelError> {
    let len = tokens.len();
    let mut pos_t = Vec::with_capacity(len);
    let mut pos_h = Vec::with_capacity(len);
    let mut pos_w = Vec::with_capacity(len);
    let mut cur_pos = start_rope_pos;
    let mut grid_idx = 0usize;
    let mut i = 0usize;

    while i < len {
        let tid = tokens[i].0;
        if tid == special.image_token_id || tid == special.video_token_id {
            let mut run_end = i + 1;
            while run_end < len && tokens[run_end].0 == tid {
                run_end += 1;
            }
            let run_len = run_end - i;
            let grid = grids.get(grid_idx).copied().ok_or_else(|| {
                ModelError::InvalidShape(format!(
                    "more visual spans than grids (missing grid #{grid_idx})"
                ))
            })?;
            grid_idx += 1;
            if grid.token_count() != run_len {
                return Err(ModelError::InvalidShape(format!(
                    "visual span #{grid_idx} has {run_len} pad tokens, expected {} ({}x{}x{})",
                    grid.token_count(),
                    grid.t,
                    grid.h,
                    grid.w
                )));
            }
            for tt in 0..grid.t {
                for rr in 0..grid.h {
                    for cc in 0..grid.w {
                        pos_t.push(cur_pos + to_i32(tt)?);
                        pos_h.push(cur_pos + to_i32(rr)?);
                        pos_w.push(cur_pos + to_i32(cc)?);
                    }
                }
            }
            cur_pos += to_i32(grid.t.max(grid.h).max(grid.w))?;
            i = run_end;
        } else {
            pos_t.push(cur_pos);
            pos_h.push(cur_pos);
            pos_w.push(cur_pos);
            cur_pos += 1;
            i += 1;
        }
    }

    if grid_idx != grids.len() {
        return Err(ModelError::InvalidShape(format!(
            "consumed {grid_idx} visual grids but {} were provided",
            grids.len()
        )));
    }

    let end_kv = to_i32(start_kv_offset + len)?;
    Ok(MropePositions {
        pos_t,
        pos_h,
        pos_w,
        position_delta: cur_pos - end_kv,
    })
}

/// Builds `[1, 1, L, rotary_dim]` `f32` `(cos, sin)` tensors using `Qwen4` interleaved `M-RoPE`.
///
/// For `mrope_section = [11, 11, 10]` (`rotary_dim = 64`, `half = 32`), frequencies are interleaved
/// `[T, H, W, T, H, W, ...]` matching `apply_interleaved_mrope` in `Qwen3.5` / `Qwen4`:
/// - `H` occupies indices `1, 4, 7, ..., 3 * mrope_section[1] - 2`
/// - `W` occupies indices `2, 5, 8, ..., 3 * mrope_section[2] - 1`
/// - `T` occupies all remaining slots.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn compute_interleaved_mrope_cos_sin(
    backend: &MlxBackend,
    pos_t: &[i32],
    pos_h: &[i32],
    pos_w: &[i32],
    rotary_dim: usize,
    mrope_section: [usize; 3],
    rope_theta: f32,
) -> Result<(Tensor, Tensor), ModelError> {
    let seq_len = pos_t.len();
    if pos_h.len() != seq_len
        || pos_w.len() != seq_len
        || rotary_dim == 0
        || !rotary_dim.is_multiple_of(2)
    {
        return Err(ModelError::InvalidShape(
            "invalid M-RoPE position slice lengths or rotary_dim".into(),
        ));
    }
    let half = rotary_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|k| 1.0_f64 / f64::from(rope_theta).powf((2 * k) as f64 / rotary_dim as f64))
        .collect();

    // Axis selector per frequency channel `k in 0..half`: 0 = T, 1 = H, 2 = W.
    let mut axis = vec![0u8; half];
    let h_limit = (mrope_section[1] * 3).min(half);
    let mut k = 1usize;
    while k < h_limit {
        axis[k] = 1;
        k += 3;
    }
    let w_limit = (mrope_section[2] * 3).min(half);
    let mut k = 2usize;
    while k < w_limit {
        axis[k] = 2;
        k += 3;
    }

    let mut cos_vals = Vec::with_capacity(seq_len * rotary_dim);
    let mut sin_vals = Vec::with_capacity(seq_len * rotary_dim);
    let mut row_cos = vec![0.0_f32; half];
    let mut row_sin = vec![0.0_f32; half];
    for idx in 0..seq_len {
        let p = [
            f64::from(pos_t[idx]),
            f64::from(pos_h[idx]),
            f64::from(pos_w[idx]),
        ];
        for c in 0..half {
            let ang = p[usize::from(axis[c])] * inv_freq[c];
            row_cos[c] = ang.cos() as f32;
            row_sin[c] = ang.sin() as f32;
        }
        cos_vals.extend_from_slice(&row_cos);
        cos_vals.extend_from_slice(&row_cos);
        sin_vals.extend_from_slice(&row_sin);
        sin_vals.extend_from_slice(&row_sin);
    }

    let shape = TensorShape::new(vec![1, 1, seq_len, rotary_dim]);
    let cos = backend.tensor_from_f32(&cos_vals, &shape)?;
    let sin = backend.tensor_from_f32(&sin_vals, &shape)?;
    Ok((cos, sin))
}

/// Builds `[1, 1, grid_h * grid_w, head_dim]` `f32` `(cos, sin)` tensors for `ViT` 2D Axial `RoPE`.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub(super) fn build_vit_2d_axial_rope(
    backend: &MlxBackend,
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    merge: usize,
) -> Result<(Tensor, Tensor), ModelError> {
    let spatial_dim = head_dim / 2;
    let freq_dim = spatial_dim / 2;
    let inv_freq: Vec<f64> = (0..freq_dim)
        .map(|k| 1.0_f64 / 10_000.0_f64.powf((2 * k) as f64 / spatial_dim as f64))
        .collect();
    let frame_n = grid_h * grid_w;
    let mut cos_vals = Vec::with_capacity(frame_n * head_dim);
    let mut sin_vals = Vec::with_capacity(frame_n * head_dim);
    let mut half_cos = Vec::with_capacity(spatial_dim);
    let mut half_sin = Vec::with_capacity(spatial_dim);
    for bh in 0..(grid_h / merge) {
        for bw in 0..(grid_w / merge) {
            for mh in 0..merge {
                for mw in 0..merge {
                    let (y, x) = ((bh * merge + mh) as f64, (bw * merge + mw) as f64);
                    half_cos.clear();
                    half_sin.clear();
                    for &inv in &inv_freq {
                        let a = y * inv;
                        half_cos.push(a.cos() as f32);
                        half_sin.push(a.sin() as f32);
                    }
                    for &inv in &inv_freq {
                        let a = x * inv;
                        half_cos.push(a.cos() as f32);
                        half_sin.push(a.sin() as f32);
                    }
                    cos_vals.extend_from_slice(&half_cos);
                    cos_vals.extend_from_slice(&half_cos);
                    sin_vals.extend_from_slice(&half_sin);
                    sin_vals.extend_from_slice(&half_sin);
                }
            }
        }
    }
    let shape = TensorShape::new(vec![1, 1, frame_n, head_dim]);
    Ok((
        backend.tensor_from_f32(&cos_vals, &shape)?,
        backend.tensor_from_f32(&sin_vals, &shape)?,
    ))
}

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrope_positions_match_qwen4_text_and_2x3_image() -> Result<(), ModelError> {
        let sp = VisionSpecialTokens::default();
        let mut toks = vec![TokenId(10), TokenId(sp.vision_start_id)];
        toks.extend(std::iter::repeat_n(TokenId(sp.image_token_id), 6));
        toks.push(TokenId(sp.vision_end_id));
        toks.push(TokenId(42));

        let grid = VisualGrid { t: 1, h: 2, w: 3 };
        let pos = build_mrope_positions(&toks, &[grid], sp, 0, 0)?;
        assert_eq!(pos.pos_t, vec![0, 1, 2, 2, 2, 2, 2, 2, 5, 6]);
        assert_eq!(pos.pos_h, vec![0, 1, 2, 2, 2, 3, 3, 3, 5, 6]);
        assert_eq!(pos.pos_w, vec![0, 1, 2, 3, 4, 2, 3, 4, 5, 6]);
        // next_pos = 7, len = 10 -> delta = -3.
        assert_eq!(pos.position_delta, -3);
        Ok(())
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn mrope_pure_text_collapses_exact_to_1d_rope() -> Result<(), ModelError> {
        let b = oxil_backend::require_metal_backend!();
        let sp = VisionSpecialTokens::default();
        let toks = vec![TokenId(1), TokenId(2), TokenId(3), TokenId(4), TokenId(5)];
        let pos = build_mrope_positions(&toks, &[], sp, 12, 12)?;
        assert_eq!(pos.position_delta, 0);
        let (cos, sin) = compute_interleaved_mrope_cos_sin(
            &b,
            &pos.pos_t,
            &pos.pos_h,
            &pos.pos_w,
            64,
            [11, 11, 10],
            10_000_000.0,
        )?;
        let data: Vec<f32> = (0..(2 * 5 * 256))
            .map(|i| (((i * 19 + 5) % 89) as f32 / 89.0) - 0.5)
            .collect();
        let x = b.cast_bf16(&b.tensor_from_f32(&data, &TensorShape::new(vec![1, 2, 5, 256]))?)?;
        let y_mrope = b.apply_cos_sin_rope(&x, &cos, &sin)?;
        let y_1d = b.rope(&x, 64, 10_000_000.0, 12)?;
        let diff = b.rel_l2_diff(&y_mrope, &y_1d)?;
        assert!(diff < 5e-3, "pure text M-RoPE diverged: {diff}");
        Ok(())
    }
}
