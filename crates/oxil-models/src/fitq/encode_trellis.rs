//! Tail-biting 2-pass beam-search FITQ v1.0 trellis encoder for all 7 codes (`t2`..`t6`).
//!
//! Uses precomputed multiply-strength-reduction tables, per-step lane error LUTs, `O(N)` `u64`
//! IEEE-754 quickselect pruning, and exact `P`-step lookahead ring closure so `decode_ring`
//! reproduces the exact encoded state sequence with zero boundary discrepancy and zero pad bits.

use std::sync::OnceLock;

use crate::ModelError;
use crate::fitq::code::{
    STEP_K0, STEP_K1, SYAV_K, TRELLIS_STEP_VALUES, TRELLIS_TILE_VALUES, TrellisCode,
    decode_step_quad, ring_word_counts,
};
use crate::fitq::encode_bits::{pack_coarse_syms, pack_fine_quads};

/// Quantizer search effort controlling beam width and seam-approach widening.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FitqEffort {
    /// Fast effort (`effort = "0.5"`): half beam width, ideal for rapid sweeps and CI.
    Fast,
    /// Standard FITQ effort (`effort = "1"`): production quality matching published SQNR targets.
    Standard,
    /// High effort (`effort = "2"`): doubled beam width for maximum low-bit fidelity.
    High,
}

impl FitqEffort {
    /// Canonical FITQ header `effort` label string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "0.5",
            Self::Standard => "1",
            Self::High => "2",
        }
    }

    /// Primary beam width `B` for `code`.
    #[must_use]
    pub const fn beam_width(self, code: TrellisCode) -> usize {
        match (self, code) {
            (Self::Fast, TrellisCode::T3) => 4,
            (Self::Fast, TrellisCode::T2p5) | (Self::Standard, TrellisCode::T3) => 8,
            (Self::Fast, _)
            | (Self::Standard, TrellisCode::T2p5)
            | (Self::High, TrellisCode::T3) => 16,
            (Self::Standard, TrellisCode::T1p5 | TrellisCode::T3p5) | (Self::High, _) => 64,
            (Self::Standard, _) => 32,
        }
    }

    /// Widened beam width used on the final two approach steps before ring closure.
    #[must_use]
    pub const fn seam_width(self, code: TrellisCode) -> usize {
        let base = self.beam_width(code) * 4;
        if base > 256 { 256 } else { base }
    }
}

struct MulTables {
    syav_4096: Vec<[u32; 4096]>,
    k0_256: [[u32; 256]; 4],
    k1_256: [[u32; 256]; 4],
}

fn mul_tables() -> &'static MulTables {
    static TABLES: OnceLock<MulTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut syav_4096 = vec![[0u32; 4096]; 4];
        let mut k0_256 = [[0u32; 256]; 4];
        let mut k1_256 = [[0u32; 256]; 4];
        for p in 0..4 {
            for u in 0..4096u32 {
                syav_4096[p][u as usize] = u.wrapping_mul(SYAV_K[p]);
            }
            for u in 0..256u32 {
                k0_256[p][u as usize] = u.wrapping_mul(STEP_K0[p]);
                k1_256[p][u as usize] = u.wrapping_mul(STEP_K1[p]);
            }
        }
        MulTables {
            syav_4096,
            k0_256,
            k1_256,
        }
    })
}

/// Reusable zero-allocation scratchpad for encoding rings and `16x16` tiles on one thread.
#[derive(Debug, Default)]
pub struct TrellisScratch {
    cur_states: Vec<u32>,
    cur_costs: Vec<f32>,
    next_states: Vec<u32>,
    next_costs: Vec<f32>,
    keys: Vec<u64>,
    parent_idx: Vec<u16>,
    parent_sym: Vec<u16>,
    syms: Vec<u16>,
    fine_quads: Vec<u32>,
    lane_luts: Vec<[f32; 256]>,
}

impl TrellisScratch {
    /// Creates an empty reusable scratch workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn build_step_luts(code: TrellisCode, targets: &[f32], weight: f32, out: &mut [[f32; 256]]) {
    let sc = code.split_sc();
    let delta = code.split_delta();
    let f_max = if code.is_split() {
        (1u32 << code.fine_bits()) - 1
    } else {
        0
    };
    let n_coarse = if !code.is_split() {
        256usize
    } else if code.is_q2() {
        31usize
    } else {
        46usize
    };

    for j in 0..4 {
        let y = targets[j].clamp(-1e6, 1e6);
        let lut = &mut out[j];
        if code.is_split() {
            let inv_delta = 1.0 / (delta as f32);
            let f_max_f = f_max as f32;
            let sc_f = sc as f32;
            let delta_f = delta as f32;
            for (c, slot) in lut.iter_mut().enumerate().take(n_coarse) {
                let c_base = sc_f * (c as f32);
                let f = ((y - c_base) * inv_delta).round().clamp(0.0, f_max_f);
                let d = y - (c_base + delta_f * f);
                *slot = (weight * d * d).min(1e12);
            }
        } else {
            for q in 0..256u16 {
                let d = y - f32::from(q);
                lut[usize::from(q)] = (weight * d * d).min(1e12);
            }
        }
    }
}

#[inline]
fn step_quad_cost(code: TrellisCode, win: u32, phase: usize, luts: &[[f32; 256]; 4]) -> f32 {
    let packed = if code.is_split() {
        let primary = win.wrapping_mul(STEP_K0[phase]);
        let mut coarse = (primary & 0x0F0F_0F0F).wrapping_add((primary >> 4) & 0x0F0F_0F0F);
        if !code.is_q2() {
            let secondary = win.wrapping_mul(STEP_K1[phase]);
            coarse = coarse.wrapping_add(secondary & 0x0F0F_0F0F);
        }
        coarse
    } else {
        let prod = win.wrapping_mul(SYAV_K[phase]);
        let masked = prod & 0x8787_8787;
        masked.wrapping_add(masked << 4).wrapping_add(prod)
    };
    luts[0][(packed & 0xFF) as usize]
        + luts[1][((packed >> 8) & 0xFF) as usize]
        + luts[2][((packed >> 16) & 0xFF) as usize]
        + luts[3][((packed >> 24) & 0xFF) as usize]
}

#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn expand_beam_step(
    code: TrellisCode,
    step_idx: usize,
    ks_c: usize,
    state_mask: u32,
    win_mask: u32,
    keep_w: usize,
    tables: &MulTables,
    scratch: &mut TrellisScratch,
) -> usize {
    let phase = step_idx & 3;
    let luts = &scratch.lane_luts[step_idx * 4..(step_idx + 1) * 4];
    let n_free = 1usize << ks_c;
    let cur_len = scratch.cur_states.len();
    scratch.keys.clear();
    scratch.keys.reserve(cur_len * n_free);

    let is_split = code.is_split();
    let is_q2 = code.is_q2();
    let k0_tbl = &tables.k0_256[phase];
    let k1_tbl = &tables.k1_256[phase];
    let sy_tbl = &tables.syav_4096[phase];

    for b in 0..cur_len {
        let st = scratch.cur_states[b];
        let base_cost = scratch.cur_costs[b];
        let shifted = (st << ks_c) & win_mask;
        let b_tag = (b as u64) << 16;

        if !is_split {
            let base_p = shifted.wrapping_mul(SYAV_K[phase]);
            for (u, &sy_u) in sy_tbl.iter().enumerate().take(n_free) {
                let prod = base_p.wrapping_add(sy_u);
                let masked = prod & 0x8787_8787;
                let q = masked.wrapping_add(masked << 4).wrapping_add(prod);
                let c = base_cost
                    + luts[0][(q & 0xFF) as usize]
                    + luts[1][((q >> 8) & 0xFF) as usize]
                    + luts[2][((q >> 16) & 0xFF) as usize]
                    + luts[3][((q >> 24) & 0xFF) as usize];
                scratch
                    .keys
                    .push((u64::from(c.to_bits()) << 32) | b_tag | (u as u64));
            }
        } else if is_q2 {
            let base_p = shifted.wrapping_mul(STEP_K0[phase]);
            for (u, &k0_u) in k0_tbl.iter().enumerate().take(n_free) {
                let primary = base_p.wrapping_add(k0_u);
                let q = (primary & 0x0F0F_0F0F).wrapping_add((primary >> 4) & 0x0F0F_0F0F);
                let c = base_cost
                    + luts[0][(q & 0xFF) as usize]
                    + luts[1][((q >> 8) & 0xFF) as usize]
                    + luts[2][((q >> 16) & 0xFF) as usize]
                    + luts[3][((q >> 24) & 0xFF) as usize];
                scratch
                    .keys
                    .push((u64::from(c.to_bits()) << 32) | b_tag | (u as u64));
            }
        } else {
            let base_0 = shifted.wrapping_mul(STEP_K0[phase]);
            let base_1 = shifted.wrapping_mul(STEP_K1[phase]);
            for u in 0..n_free {
                let primary = base_0.wrapping_add(k0_tbl[u]);
                let secondary = base_1.wrapping_add(k1_tbl[u]);
                let q = (primary & 0x0F0F_0F0F)
                    .wrapping_add((primary >> 4) & 0x0F0F_0F0F)
                    .wrapping_add(secondary & 0x0F0F_0F0F);
                let c = base_cost
                    + luts[0][(q & 0xFF) as usize]
                    + luts[1][((q >> 8) & 0xFF) as usize]
                    + luts[2][((q >> 16) & 0xFF) as usize]
                    + luts[3][((q >> 24) & 0xFF) as usize];
                scratch
                    .keys
                    .push((u64::from(c.to_bits()) << 32) | b_tag | (u as u64));
            }
        }
    }

    let total_cands = scratch.keys.len();
    let probe = (keep_w * 2).min(total_cands);
    if probe < total_cands {
        scratch.keys.select_nth_unstable(probe);
        scratch.keys.truncate(probe);
    }
    scratch.keys.sort_unstable();

    scratch.next_states.clear();
    scratch.next_costs.clear();
    let row_start = scratch.parent_idx.len();
    for &key in &scratch.keys {
        if scratch.next_states.len() >= keep_w {
            break;
        }
        let b = ((key >> 16) & 0xFFFF) as usize;
        let u = (key & 0xFFFF) as u32;
        let next_st = ((scratch.cur_states[b] << ks_c) | u) & state_mask;
        if scratch.next_states.contains(&next_st) {
            continue;
        }
        let cost = f32::from_bits((key >> 32) as u32);
        scratch.next_states.push(next_st);
        scratch.next_costs.push(cost);
        scratch.parent_idx.push(b as u16);
        scratch.parent_sym.push(u as u16);
    }
    std::mem::swap(&mut scratch.cur_states, &mut scratch.next_states);
    std::mem::swap(&mut scratch.cur_costs, &mut scratch.next_costs);
    row_start
}

/// Encodes one FITQ trellis ring (`n_vals > 0`, `n_vals % 32 == 0`) targeting `targets[0..n_vals]`
/// in quantized index space `y_i = W_tilde_i / (s_row * unit) + centre` with per-step weights
/// `step_weights[0..n_vals/4]`, writing canonical words into `out_words`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn encode_ring(
    targets: &[f32],
    step_weights: &[f32],
    code: TrellisCode,
    effort: FitqEffort,
    scratch: &mut TrellisScratch,
    out_words: &mut [u32],
) -> Result<(), ModelError> {
    let n_vals = targets.len();
    let (total_w, w_c, _) = ring_word_counts(n_vals, code)?;
    let n_steps = n_vals / TRELLIS_STEP_VALUES;
    if step_weights.len() != n_steps || out_words.len() != total_w {
        return Err(ModelError::InvalidShape(format!(
            "encode_ring mismatch: targets={n_vals}, weights={}, out_words={} (expected {total_w})",
            step_weights.len(),
            out_words.len()
        )));
    }
    if targets.iter().any(|v| !v.is_finite()) {
        return Err(ModelError::InvalidShape(
            "encode_ring targets must all be finite".into(),
        ));
    }
    let mut max_w = 0.0_f32;
    for &w in step_weights {
        if !w.is_finite() || w < 0.0 {
            return Err(ModelError::InvalidShape(format!(
                "encode_ring step_weight must be finite and >= 0, got {w}"
            )));
        }
        max_w = max_w.max(w);
    }

    let l_bits = code.window_bits();
    let ks_c = code.coarse_step_bits();
    let m_bits = l_bits - ks_c;
    let state_mask = (1u32 << m_bits) - 1;
    let win_mask = if l_bits == 32 {
        u32::MAX
    } else {
        (1u32 << l_bits) - 1
    };
    let b_c = n_steps * ks_c;
    let beam_w = effort.beam_width(code);
    let seam_w = effort.seam_width(code);
    let tables = mul_tables();

    // Build normalized per-step lane error LUTs in [0, 1] scale so costs never overflow f32.
    scratch.lane_luts.resize(n_steps * 4, [0.0; 256]);
    for t in 0..n_steps {
        let w_norm = if max_w > 0.0 {
            step_weights[t] / max_w
        } else {
            1.0
        };
        let dst = &mut scratch.lane_luts[t * 4..(t + 1) * 4];
        build_step_luts(code, &targets[t * 4..(t + 1) * 4], w_norm, dst);
    }

    // PASS 1: Bidirectional seam anchor discovery (`warm_start..n_steps` + `0..head_steps`).
    let warm_steps = n_steps.min(12);
    let warm_start = n_steps - warm_steps;
    scratch.cur_states.clear();
    scratch.cur_costs.clear();
    scratch.cur_states.push(0);
    scratch.cur_costs.push(0.0);
    scratch.parent_idx.clear();
    scratch.parent_sym.clear();
    for t in warm_start..n_steps {
        let _ = expand_beam_step(code, t, ks_c, state_mask, win_mask, beam_w, tables, scratch);
    }
    let seam_states = scratch.cur_states.clone();
    let head_steps = n_steps.min(4);
    let mut head_offs = Vec::with_capacity(head_steps);
    for t in 0..head_steps {
        let off = expand_beam_step(code, t, ks_c, state_mask, win_mask, beam_w, tables, scratch);
        head_offs.push(off);
    }
    let mut anc_idx = 0usize;
    for off in head_offs.into_iter().rev() {
        anc_idx = usize::from(scratch.parent_idx[off + anc_idx]);
    }
    let anchor_state = seam_states.get(anc_idx).copied().unwrap_or(0) & state_mask;

    // PASS 2: Closed tail-biting beam search (`0..last_free_t`), then joint exact `(last_free_t..n_steps)` closure.
    let pin_start = b_c - m_bits;
    let last_free_t = (pin_start - 1) / ks_c;
    let mut step_offsets = Vec::with_capacity(last_free_t);
    scratch.cur_states.clear();
    scratch.cur_costs.clear();
    scratch.cur_states.push(anchor_state);
    scratch.cur_costs.push(0.0);
    scratch.parent_idx.clear();
    scratch.parent_sym.clear();

    for t in 0..last_free_t {
        let keep_w = if t + 2 >= last_free_t { seam_w } else { beam_w };
        let off = expand_beam_step(code, t, ks_c, state_mask, win_mask, keep_w, tables, scratch);
        step_offsets.push(off);
    }

    // Jointly score EVERY `(b, u)` at `last_free_t` across all pinned closing steps `last_free_t+1..n_steps`!
    let sym_mask = (1u32 << ks_c) - 1;
    let last_pin_bits = ((last_free_t + 1) * ks_c).saturating_sub(pin_start);
    let last_pin_lo = if last_pin_bits > 0 {
        (anchor_state >> (m_bits - last_pin_bits)) & ((1u32 << last_pin_bits) - 1)
    } else {
        0
    };
    let last_n_free = 1usize << (ks_c - last_pin_bits);
    let pinned_syms: Vec<u32> = ((last_free_t + 1)..n_steps)
        .map(|tf| (anchor_state >> (b_c - (tf + 1) * ks_c)) & sym_mask)
        .collect();
    let last_luts: &[[f32; 256]; 4] = (&scratch.lane_luts[last_free_t * 4..(last_free_t + 1) * 4])
        .try_into()
        .map_err(|_| ModelError::InvalidShape("lut slice length".into()))?;
    let mut best_b = 0usize;
    let mut best_u = last_pin_lo;
    let mut best_total = f32::INFINITY;
    for b in 0..scratch.cur_states.len() {
        let st0 = scratch.cur_states[b];
        let base_c = scratch.cur_costs[b];
        if base_c >= best_total {
            continue;
        }
        let shifted0 = (st0 << ks_c) & win_mask;
        for hi in 0..last_n_free {
            let u0 = ((hi as u32) << last_pin_bits) | last_pin_lo;
            let win0 = shifted0 | u0;
            let mut total = base_c + step_quad_cost(code, win0, last_free_t & 3, last_luts);
            if total >= best_total {
                continue;
            }
            let mut st = win0 & state_mask;
            for (k, &u_pin) in pinned_syms.iter().enumerate() {
                let tf = last_free_t + 1 + k;
                let win = ((st << ks_c) | u_pin) & win_mask;
                let luts: &[[f32; 256]; 4] = (&scratch.lane_luts[tf * 4..(tf + 1) * 4])
                    .try_into()
                    .map_err(|_| ModelError::InvalidShape("lut slice length".into()))?;
                total += step_quad_cost(code, win, tf & 3, luts);
                if total >= best_total {
                    break;
                }
                st = win & state_mask;
            }
            if total < best_total {
                best_total = total;
                best_b = b;
                best_u = u0;
            }
        }
    }

    // Backtrack winning free symbols + append exact pinned tail symbols.
    scratch.syms.resize(n_steps, 0);
    scratch.syms[last_free_t] = best_u as u16;
    let mut idx = best_b;
    for t in (0..last_free_t).rev() {
        let pos = step_offsets[t] + idx;
        scratch.syms[t] = scratch.parent_sym[pos];
        idx = usize::from(scratch.parent_idx[pos]);
    }
    for (tf, slot) in scratch
        .syms
        .iter_mut()
        .enumerate()
        .take(n_steps)
        .skip(last_free_t + 1)
    {
        let rem_after = b_c - (tf + 1) * ks_c;
        *slot = ((anchor_state >> rem_after) & sym_mask) as u16;
    }

    // Pack coarse words MSB-first (guaranteed zero unused low pad bits).
    pack_coarse_syms(&scratch.syms, ks_c, &mut out_words[..w_c])?;

    // For split codes, compute exact closed-form optimal fine digits along the winning coarse path.
    if code.is_split() {
        pack_optimal_fine_for_ring(
            code,
            anchor_state,
            &scratch.syms,
            targets,
            &mut scratch.fine_quads,
            &mut out_words[w_c..],
        )?;
    }
    Ok(())
}

/// Computes and packs closed-form optimal fine words for an already-chosen coarse symbol ring.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub(crate) fn pack_optimal_fine_for_ring(
    code: TrellisCode,
    anchor_state: u32,
    syms: &[u16],
    targets: &[f32],
    fine_quads: &mut Vec<u32>,
    out_fine: &mut [u32],
) -> Result<(), ModelError> {
    let ks_c = code.coarse_step_bits();
    let l_bits = code.window_bits();
    let state_mask = (1u32 << (l_bits - ks_c)) - 1;
    let win_mask = if l_bits == 32 {
        u32::MAX
    } else {
        (1u32 << l_bits) - 1
    };
    let delta = code.split_delta() as f32;
    let inv_delta = 1.0 / delta;
    let f_max = ((1u32 << code.fine_bits()) - 1) as f32;

    fine_quads.clear();
    fine_quads.reserve(syms.len());
    let mut st = anchor_state & state_mask;
    for (t, &sym) in syms.iter().enumerate() {
        let win = ((st << ks_c) | u32::from(sym)) & win_mask;
        // `decode_step_quad(..., fine=0, t)` already returns `sc * coarse` per lane.
        let coarse_scaled = decode_step_quad(code, win, 0, t);
        let base = t * TRELLIS_STEP_VALUES;
        let mut fq = 0u32;
        for j in 0..4 {
            let c_scaled = f32::from(((coarse_scaled >> (j * 8)) & 0xFF) as u8);
            let f = ((targets[base + j] - c_scaled) * inv_delta)
                .round()
                .clamp(0.0, f_max) as u32;
            fq |= f << (j * 8);
        }
        fine_quads.push(fq);
        st = win & state_mask;
    }
    pack_fine_quads(fine_quads, code.fine_bits(), out_fine)
}

/// Encodes one canonical `16x16` FITQ trellis tile (`256` targets, `64` step weights).
pub fn encode_tile(
    targets: &[f32; TRELLIS_TILE_VALUES],
    step_weights: &[f32; 64],
    code: TrellisCode,
    effort: FitqEffort,
    scratch: &mut TrellisScratch,
    out_words: &mut [u32],
) -> Result<(), ModelError> {
    encode_ring(targets, step_weights, code, effort, scratch, out_words)
}
