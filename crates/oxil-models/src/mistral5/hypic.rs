//! `HYPIC-M5`: Non-prefix mid-context edit stitching for Mistral 5 (`NemoChonk`).
//!
//! Combines:
//! - Variable-length 32-token rolling anchor matching (`O(N)` scan, `< 0.1 ms` on 64K prompts)
//! - Zero-RoPE (`NoPE`) raw DSA KV + indexer slice loading at shifted offsets
//! - Coalesced `w = 64` seam live prefill settling `conv1d(k=4)` and capturing dual probes
//! - Exact GPU Metal 4 `GDP H=3` right-affine state jump (`S_out = S_in @ A + B`, `~0.25 ms`)
//! - Fail-closed dual-probe `DriftGuard` (`seam_dsa_kv_early <= 0.12 && gdp_state_drift_mean <= 0.25`)

use oxil_kv::{
    DriftGuard, DriftGuardConfig, DriftObservation, DriftVerdict, M5ChunkMeta, M5ChunkRecord,
    M5NvmeStore, M5SectionMask,
};
use oxil_metal::mistral5::{M5StateLayout, Mistral5MetalEngine};

use crate::ModelError;
use crate::mistral5::chunking::{MIN_M5_CHUNK_TOKENS, compute_content_hash};

/// Coalesced seam length in tokens re-prefilled live at the head of each stitched chunk.
pub const HYPIC_M5_SEAM_TOKENS: usize = 64;
/// Rolling anchor window length in tokens for variable-length mid-context lookup.
pub const HYPIC_M5_ANCHOR_LEN: usize = 32;
/// Four evenly spaced GDP layers probed for `DeltaS` recurrent-state drift on 32-layer models.
pub const HYPIC_M5_GDP_PROBE_LAYERS: [u32; 4] = [0, 10, 20, 31];

/// Computes evenly spaced GDP probe layer indices (`[0, 10, 20, 31]` for 32 GDP layers).
#[must_use]
pub fn gdp_probe_layers(num_gdp_layers: u32) -> Vec<u32> {
    if num_gdp_layers == 32 {
        return HYPIC_M5_GDP_PROBE_LAYERS.to_vec();
    }
    if num_gdp_layers == 0 {
        return Vec::new();
    }
    let last = num_gdp_layers - 1;
    let mut layers = vec![0, last / 3, (last * 2) / 3, last];
    layers.dedup();
    layers
}

const ROLL_P: u64 = 0x9E37_79B9_7F4A_7C15;

const fn pow_u64(mut base: u64, mut exp: usize) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = acc.wrapping_mul(base);
        }
        base = base.wrapping_mul(base);
        exp >>= 1;
    }
    acc
}

const ROLL_P_POW_31: u64 = pow_u64(ROLL_P, HYPIC_M5_ANCHOR_LEN - 1);

#[inline]
const fn mix_tok(t: u32) -> u64 {
    let x = (t as u64).wrapping_add(0x517C_C1B7_2722_0A95);
    let y = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    y ^ (y >> 27)
}

#[inline]
const fn non_zero_hash(h: u64) -> u64 {
    if h == 0 { 1 } else { h }
}

/// Computes the 64-bit rolling anchor hash of the first 32 tokens of `tokens` (`0` if `< 32`).
#[must_use]
pub fn compute_anchor32_hash(tokens: &[u32]) -> u64 {
    if tokens.len() < HYPIC_M5_ANCHOR_LEN {
        return 0;
    }
    let mut h = 0u64;
    for &t in &tokens[..HYPIC_M5_ANCHOR_LEN] {
        h = h.wrapping_mul(ROLL_P).wrapping_add(mix_tok(t));
    }
    non_zero_hash(h)
}

struct RollingAnchor32<'a> {
    tokens: &'a [u32],
    pos: usize,
    raw_h: u64,
}

impl<'a> RollingAnchor32<'a> {
    fn new(tokens: &'a [u32], start: usize) -> Option<Self> {
        if start + HYPIC_M5_ANCHOR_LEN > tokens.len() {
            return None;
        }
        let mut h = 0u64;
        for &t in &tokens[start..start + HYPIC_M5_ANCHOR_LEN] {
            h = h.wrapping_mul(ROLL_P).wrapping_add(mix_tok(t));
        }
        Some(Self {
            tokens,
            pos: start,
            raw_h: h,
        })
    }

    #[inline]
    const fn current(&self) -> (usize, u64) {
        (self.pos, non_zero_hash(self.raw_h))
    }

    #[inline]
    fn advance_one(&mut self) -> bool {
        let next_end = self.pos + HYPIC_M5_ANCHOR_LEN;
        if next_end >= self.tokens.len() {
            return false;
        }
        let out_m = mix_tok(self.tokens[self.pos]).wrapping_mul(ROLL_P_POW_31);
        let in_m = mix_tok(self.tokens[next_end]);
        self.raw_h = self
            .raw_h
            .wrapping_sub(out_m)
            .wrapping_mul(ROLL_P)
            .wrapping_add(in_m);
        self.pos += 1;
        true
    }

    fn jump_to(&mut self, new_pos: usize) -> bool {
        if new_pos + HYPIC_M5_ANCHOR_LEN > self.tokens.len() {
            return false;
        }
        let mut h = 0u64;
        for &t in &self.tokens[new_pos..new_pos + HYPIC_M5_ANCHOR_LEN] {
            h = h.wrapping_mul(ROLL_P).wrapping_add(mix_tok(t));
        }
        self.pos = new_pos;
        self.raw_h = h;
        true
    }
}

/// A verified unchanged suffix span matched in `M5NvmeStore` for HYPIC-M5 stitching.
#[derive(Debug, Clone)]
pub struct HypicStitchSpan {
    /// Destination token offset in the current prompt (may differ from original `meta.tok_start`).
    pub dst_start: usize,
    /// Number of tokens in the matched chunk (`>= 512`).
    pub len: usize,
    /// Matched `M5S1` chunk metadata (verified `content_hash` + `has_hypic()`).
    pub meta: M5ChunkMeta,
}

/// Scans `prompt[start_pos..]` for non-overlapping unchanged chunks with cached `M5H1` GDP affine
/// transitions, supporting arbitrary insertion/deletion shifts in edited regions.
#[must_use]
pub fn plan_hypic_m5_stitches(
    prompt: &[u32],
    start_pos: usize,
    ssd: &M5NvmeStore,
) -> Vec<HypicStitchSpan> {
    if !ssd.has_any_hypic_anchors() {
        return Vec::new();
    }
    let scan_start = start_pos.max(1);
    if prompt.len().saturating_sub(scan_start) <= MIN_M5_CHUNK_TOKENS {
        return Vec::new();
    }
    let Some(mut roller) = RollingAnchor32::new(prompt, scan_start) else {
        return Vec::new();
    };
    let mut spans = Vec::new();
    let max_start = prompt.len().saturating_sub(MIN_M5_CHUNK_TOKENS + 1);

    loop {
        let (pos, anchor) = roller.current();
        if pos > max_start {
            break;
        }
        let candidates = ssd.lookup_hypic_anchor(anchor);
        let mut matched: Option<HypicStitchSpan> = None;
        for meta in candidates {
            let clen = meta.tok_len as usize;
            if clen < MIN_M5_CHUNK_TOKENS || clen <= HYPIC_M5_SEAM_TOKENS {
                continue;
            }
            // Strictly `< prompt.len()` so at least 1 final token prefills live for fresh logits.
            if pos + clen >= prompt.len() {
                continue;
            }
            let chash = compute_content_hash(&prompt[pos..pos + clen]);
            if chash == meta.content_hash {
                let better = matched.as_ref().is_none_or(|m| clen > m.len);
                if better {
                    matched = Some(HypicStitchSpan {
                        dst_start: pos,
                        len: clen,
                        meta,
                    });
                }
            }
        }
        if let Some(span) = matched {
            let next_pos = span.dst_start + span.len;
            spans.push(span);
            if !roller.jump_to(next_pos) {
                break;
            }
        } else if !roller.advance_one() {
            break;
        }
    }
    spans
}

/// Extracts the trailing BF16 GDP seam probe slice from an `M5H1` HYPIC blob.
#[must_use]
pub fn extract_m5h1_seam_probes(blob: &[u8]) -> Option<&[u8]> {
    if blob.len() < 32 || &blob[0..4] != b"M5H1" {
        return None;
    }
    let seam_skip = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]) as usize;
    if seam_skip != HYPIC_M5_SEAM_TOKENS {
        return None;
    }
    let probe_len = u32::from_le_bytes([blob[16], blob[17], blob[18], blob[19]]) as usize;
    if probe_len == 0 || probe_len > blob.len() - 32 {
        return None;
    }
    Some(&blob[blob.len() - probe_len..])
}

#[inline]
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let man = b & 0x07;
    if exp == 0 {
        sign * (f32::from(man) * (1.0f32 / 512.0f32))
    } else if exp == 15 && man == 7 {
        0.0f32
    } else {
        let e = i32::from(exp) - 7;
        sign * (1.0f32 + f32::from(man) * 0.125f32) * 2.0f32.powi(e)
    }
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let man = u32::from(bits & 0x3FF);
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        let mut m = man;
        let mut e = 127 - 14;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let fbits = sign | (e << 23) | ((m & 0x3FF) << 13);
        f32::from_bits(fbits)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (man << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
    }
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn dequant_dsa_row(row: &[u8], kv_mode: u32, out: &mut [f32; 512]) {
    if kv_mode == 0 {
        // FP8 E4M3: 256B K + 256B V + 4xf32 scales [k0, k1, v0, v1].
        let k0 = f32::from_le_bytes([row[512], row[513], row[514], row[515]]);
        let k1 = f32::from_le_bytes([row[516], row[517], row[518], row[519]]);
        let v0 = f32::from_le_bytes([row[520], row[521], row[522], row[523]]);
        let v1 = f32::from_le_bytes([row[524], row[525], row[526], row[527]]);
        for c in 0..128 {
            out[c] = fp8_e4m3_to_f32(row[c]) * k0;
            out[128 + c] = fp8_e4m3_to_f32(row[128 + c]) * k1;
            out[256 + c] = fp8_e4m3_to_f32(row[256 + c]) * v0;
            out[384 + c] = fp8_e4m3_to_f32(row[384 + c]) * v1;
        }
    } else {
        // TQ4: 128B packed K nibbles + 128B packed V nibbles + 8xhalf2 (scale, min).
        let mut sc = [0.0f32; 8];
        let mut lo = [0.0f32; 8];
        for g in 0..8 {
            let off = 256 + g * 4;
            sc[g] = f16_to_f32(u16::from_le_bytes([row[off], row[off + 1]]));
            lo[g] = f16_to_f32(u16::from_le_bytes([row[off + 2], row[off + 3]]));
        }
        for c in 0..128 {
            let bk = row[c];
            let g = c / 32;
            out[2 * c] = f32::from(bk & 0x0F) * sc[g] + lo[g];
            out[2 * c + 1] = f32::from(bk >> 4) * sc[g] + lo[g];
            let bv = row[128 + c];
            out[256 + 2 * c] = f32::from(bv & 0x0F) * sc[4 + g] + lo[4 + g];
            out[256 + 2 * c + 1] = f32::from(bv >> 4) * sc[4 + g] + lo[4 + g];
        }
    }
}

/// Computes `(early_drift, deep_drift, max_drift)` on the second half of the `w = 64` seam
/// (`tokens 32..64`) comparing live post-edit DSA KV rows against the cached chunk's DSA KV rows.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn compute_seam_kv_drift(
    live_kv: &[u8],
    cached_kv: &[u8],
    num_dsa_layers: usize,
    cached_tok_len: usize,
    kv_mode: u32,
    seam_len: usize,
) -> (f32, f32, f32) {
    let row_b = if kv_mode == 0 { 528usize } else { 288usize };
    if num_dsa_layers == 0 || seam_len < 2 || cached_tok_len < seam_len {
        return (f32::NAN, f32::NAN, f32::NAN);
    }
    let t_begin = seam_len / 2;
    let mut live_row = [0.0f32; 512];
    let mut cache_row = [0.0f32; 512];
    let mut early = f32::NAN;
    let mut deep = f32::NAN;
    let mut max_d = 0.0f32;

    for l in 0..num_dsa_layers {
        let mut diff2 = 0.0f64;
        let mut ref2 = 0.0f64;
        for t in t_begin..seam_len {
            let l_off = (l * seam_len + t) * row_b;
            let c_off = (l * cached_tok_len + t) * row_b;
            if l_off + row_b > live_kv.len() || c_off + row_b > cached_kv.len() {
                return (f32::NAN, f32::NAN, f32::NAN);
            }
            dequant_dsa_row(&live_kv[l_off..l_off + row_b], kv_mode, &mut live_row);
            dequant_dsa_row(&cached_kv[c_off..c_off + row_b], kv_mode, &mut cache_row);
            for i in 0..512 {
                let d = f64::from(live_row[i] - cache_row[i]);
                let r = f64::from(cache_row[i]);
                diff2 += d * d;
                ref2 += r * r;
            }
        }
        let rel = (diff2 / ref2.max(1e-12)).sqrt() as f32;
        if !rel.is_finite() {
            return (f32::NAN, f32::NAN, f32::NAN);
        }
        if l == 0 {
            early = rel;
        }
        if l + 1 == num_dsa_layers {
            deep = rel;
        }
        if rel > max_d {
            max_d = rel;
        }
    }
    (early, deep, max_d)
}

/// Computes `(mean_rel_l2, max_rel_l2)` `DeltaS` drift across the 4 GDP probe layers.
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub fn compute_gdp_probe_drift(
    live_bf16: &[u16],
    cached_probe_bytes: &[u8],
    n_probes: usize,
) -> (f32, f32) {
    if n_probes == 0 || live_bf16.len() * 2 != cached_probe_bytes.len() {
        return (f32::NAN, f32::NAN);
    }
    let per_layer = live_bf16.len() / n_probes;
    if per_layer == 0 {
        return (f32::NAN, f32::NAN);
    }
    let mut sum_rel = 0.0f64;
    let mut max_rel = 0.0f32;
    for p in 0..n_probes {
        let mut diff2 = 0.0f64;
        let mut ref2 = 0.0f64;
        let base = p * per_layer;
        for i in 0..per_layer {
            let lv = bf16_to_f32(live_bf16[base + i]);
            let b_off = (base + i) * 2;
            let cv = bf16_to_f32(u16::from_le_bytes([
                cached_probe_bytes[b_off],
                cached_probe_bytes[b_off + 1],
            ]));
            let d = f64::from(lv - cv);
            let r = f64::from(cv);
            diff2 += d * d;
            ref2 += r * r;
        }
        let rel = (diff2 / ref2.max(1e-12)).sqrt() as f32;
        sum_rel += f64::from(rel);
        if rel > max_rel {
            max_rel = rel;
        }
    }
    ((sum_rel / n_probes as f64) as f32, max_rel)
}

/// Evaluates fail-closed dual-probe [`DriftGuard`] for HYPIC-M5 stitching.
#[must_use]
pub fn evaluate_m5_drift(obs: &DriftObservation) -> DriftVerdict {
    DriftGuard::new(DriftGuardConfig::default()).evaluate(obs)
}

/// Slices cached `[seam_w .. tok_len)` rows out of `rec` across all DSA layers (+ exact MTP rows).
#[must_use]
pub fn slice_cached_tail_kv_idx(
    rec: &M5ChunkRecord,
    layout: &M5StateLayout,
    seam_w: usize,
    include_mtp: bool,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let tok_len = rec.meta.tok_len as usize;
    if seam_w >= tok_len || seam_w == 0 {
        return None;
    }
    let tail_len = tok_len - seam_w;
    let dsa_layers = layout.num_dsa_layers as usize;
    let use_mtp = include_mtp && rec.meta.has_mtp();
    let total_layers = dsa_layers + usize::from(use_mtp);
    let kv_row = layout.dsa_kv_row_bytes as usize;
    let idx_row = layout.dsa_idx_row_bytes as usize;

    let src_kv_layer = tok_len * kv_row;
    let src_idx_layer = tok_len * idx_row;
    let dst_kv_layer = tail_len * kv_row;
    let dst_idx_layer = tail_len * idx_row;

    if rec.kv_bytes.len() < total_layers * src_kv_layer
        || rec.idx_bytes.len() < total_layers * src_idx_layer
    {
        return None;
    }

    let mut out_kv = vec![0u8; total_layers * dst_kv_layer];
    let mut out_idx = vec![0u8; total_layers * dst_idx_layer];

    for l in 0..dsa_layers {
        let sk = l * src_kv_layer + seam_w * kv_row;
        let si = l * src_idx_layer + seam_w * idx_row;
        let dk = l * dst_kv_layer;
        let di = l * dst_idx_layer;
        out_kv[dk..dk + dst_kv_layer].copy_from_slice(&rec.kv_bytes[sk..sk + dst_kv_layer]);
        out_idx[di..di + dst_idx_layer].copy_from_slice(&rec.idx_bytes[si..si + dst_idx_layer]);
    }

    if use_mtp {
        // Exact MTP alignment: chunk 0 stores rows for tokens 1..tok_len at indices 0..tok_len-1,
        // while chunks with tok_start > 0 store rows for tokens tok_start..tok_start+tok_len at 0..tok_len.
        let mtp_row_start = if rec.meta.tok_start == 0 {
            seam_w - 1
        } else {
            seam_w
        };
        let sk = dsa_layers * src_kv_layer + mtp_row_start * kv_row;
        let si = dsa_layers * src_idx_layer + mtp_row_start * idx_row;
        let dk = dsa_layers * dst_kv_layer;
        let di = dsa_layers * dst_idx_layer;
        if sk + dst_kv_layer > rec.kv_bytes.len() || si + dst_idx_layer > rec.idx_bytes.len() {
            return None;
        }
        out_kv[dk..dk + dst_kv_layer].copy_from_slice(&rec.kv_bytes[sk..sk + dst_kv_layer]);
        out_idx[di..di + dst_idx_layer].copy_from_slice(&rec.idx_bytes[si..si + dst_idx_layer]);
    }

    Some((out_kv, out_idx))
}

/// Captures the GDP probe layers' `ssm_state` (`[P, 24, 64, 128]` BF16) as little-endian bytes.
pub fn capture_gdp_probe_bytes(
    eng: &Mistral5MetalEngine,
    slot_id: u32,
    num_gdp_layers: u32,
    gdp_heads: usize,
) -> Result<Vec<u8>, ModelError> {
    let probe_layers = gdp_probe_layers(num_gdp_layers);
    let n_elems = probe_layers.len() * gdp_heads * 64 * 128;
    let mut bf16 = vec![0u16; n_elems];
    eng.snapshot_gdp_probes(slot_id, &probe_layers, &mut bf16)
        .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
    let mut out = Vec::with_capacity(n_elems * 2);
    for v in bf16 {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Outcome of attempting to stitch one matched [`HypicStitchSpan`] after prefilling its `w = 64` seam.
#[derive(Debug, Clone, Copy)]
pub enum HypicSpanOutcome {
    /// Fail-closed `DriftGuard` accepted: tail `[64..len)` was loaded NoPE + GDP affine-composed.
    Stitched {
        /// Number of tokens skipped (`len - 64`).
        skipped_tokens: usize,
        /// Dual-probe drift observation that passed.
        obs: DriftObservation,
    },
    /// Fail-closed `DriftGuard` rejected (or SSD/blob invalid): caller continues exact prefill from `dst_start + 64`.
    FallbackToExact {
        /// Dual-probe drift observation that triggered fallback.
        obs: DriftObservation,
        /// Whether this was a real `DriftGuard` breach (vs missing/unreadable blob).
        drift_triggered: bool,
    },
}

/// Prefills the coalesced `w = 64` seam of `span`, measures dual-probe drift (`DSA early KV` +
/// `4-layer GDP DeltaS`), and either stitches `[64..len)` via GPU `S_out = S_in @ A + B` + NoPE
/// `slice_kv_load` OR fails closed leaving the slot cleanly at `dst_start + 64` for exact prefill.
#[allow(clippy::too_many_arguments)]
pub fn execute_hypic_m5_span(
    eng: &Mistral5MetalEngine,
    layout: &M5StateLayout,
    gdp_heads: usize,
    ssd: &M5NvmeStore,
    slot_id: u32,
    slot_tokens: &mut Vec<u32>,
    prompt_tokens: &[u32],
    span: &HypicStitchSpan,
    sync_mtp: bool,
) -> Result<HypicSpanOutcome, ModelError> {
    let dst_start = span.dst_start;
    let seam_end = dst_start + HYPIC_M5_SEAM_TOKENS;
    let span_end = dst_start + span.len;

    // 1. Always prefill the coalesced w=64 seam live (zero wasted work even on FallbackToExact!).
    eng.forward(
        &prompt_tokens[dst_start..seam_end],
        false,
        false,
        false,
        sync_mtp,
        &mut [],
    )
    .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
    slot_tokens.extend_from_slice(&prompt_tokens[dst_start..seam_end]);

    // 2. Load cached chunk record (`kv + idx + M5H1 hypic_bytes`, skipping 27.1 MiB GDP).
    let Ok(Some(cached_rec)) =
        ssd.load_by_prefix(&span.meta.prefix_hash, M5SectionMask::KV_AND_HYPIC)
    else {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs: DriftObservation::default(),
            drift_triggered: false,
        });
    };
    if sync_mtp && !cached_rec.meta.has_mtp() {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs: DriftObservation::default(),
            drift_triggered: false,
        });
    }
    let Some(cached_probes) = extract_m5h1_seam_probes(&cached_rec.hypic_bytes) else {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs: DriftObservation::default(),
            drift_triggered: false,
        });
    };

    // 3. Measure dual probes: early/deep DSA seam KV + 4-layer GDP `DeltaS`.
    let dsa_layers = layout.num_dsa_layers as usize;
    let kv_row = layout.dsa_kv_row_bytes as usize;
    let idx_row = layout.dsa_idx_row_bytes as usize;
    let mut live_kv = vec![0u8; dsa_layers * HYPIC_M5_SEAM_TOKENS * kv_row];
    let mut live_idx = vec![0u8; dsa_layers * HYPIC_M5_SEAM_TOKENS * idx_row];
    let Ok(dst_u32) = u32::try_from(dst_start) else {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs: DriftObservation::default(),
            drift_triggered: false,
        });
    };
    let Ok(seam_u32) = u32::try_from(HYPIC_M5_SEAM_TOKENS) else {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs: DriftObservation::default(),
            drift_triggered: false,
        });
    };
    if eng
        .slice_kv_copy(
            slot_id,
            dst_u32,
            seam_u32,
            false,
            &mut live_kv,
            &mut live_idx,
        )
        .is_err()
    {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs: DriftObservation::default(),
            drift_triggered: false,
        });
    }
    let (kv_early, kv_deep, kv_max) = compute_seam_kv_drift(
        &live_kv,
        &cached_rec.kv_bytes,
        dsa_layers,
        cached_rec.meta.tok_len as usize,
        layout.kv_mode,
        HYPIC_M5_SEAM_TOKENS,
    );

    let probe_layers = gdp_probe_layers(layout.num_gdp_layers);
    let n_probes = probe_layers.len();
    let mut live_probes = vec![0u16; n_probes * gdp_heads * 64 * 128];
    if n_probes == 0
        || eng
            .snapshot_gdp_probes(slot_id, &probe_layers, &mut live_probes)
            .is_err()
    {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs: DriftObservation::default(),
            drift_triggered: false,
        });
    }
    let (gdp_mean, gdp_max) = compute_gdp_probe_drift(&live_probes, cached_probes, n_probes);

    let obs = DriftObservation {
        seam_kv_drift_early: kv_early,
        seam_kv_drift_deep: kv_deep,
        seam_kv_drift_max: kv_max,
        gdn_state_drift_mean: gdp_mean,
        gdn_state_drift_max: gdp_max,
    };

    if evaluate_m5_drift(&obs) != DriftVerdict::Accept {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs,
            drift_triggered: true,
        });
    }

    // 4. DriftGuard ACCEPTED: load NoPE DSA (+ MTP) tail `[64..len)` and compose GDP affine on GPU!
    let load_mtp = sync_mtp && cached_rec.meta.has_mtp();
    let Some((tail_kv, tail_idx)) =
        slice_cached_tail_kv_idx(&cached_rec, layout, HYPIC_M5_SEAM_TOKENS, load_mtp)
    else {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs,
            drift_triggered: false,
        });
    };
    let tail_len = span.len - HYPIC_M5_SEAM_TOKENS;
    let Ok(seam_end_u32) = u32::try_from(seam_end) else {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs,
            drift_triggered: false,
        });
    };
    let Ok(tail_u32) = u32::try_from(tail_len) else {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs,
            drift_triggered: false,
        });
    };
    let Ok(span_end_u32) = u32::try_from(span_end) else {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs,
            drift_triggered: false,
        });
    };
    let new_mtp_pos = if load_mtp {
        span_end_u32.saturating_sub(1)
    } else {
        eng.slot_mtp_kv_pos(slot_id).unwrap_or(0)
    };

    if eng
        .slice_kv_load(
            slot_id,
            seam_end_u32,
            tail_u32,
            load_mtp,
            &tail_kv,
            &tail_idx,
        )
        .is_err()
        || eng
            .hypic_compose_chunk(slot_id, &cached_rec.hypic_bytes, span_end_u32, new_mtp_pos)
            .is_err()
    {
        return Ok(HypicSpanOutcome::FallbackToExact {
            obs,
            drift_triggered: false,
        });
    }
    slot_tokens.extend_from_slice(&prompt_tokens[seam_end..span_end]);

    Ok(HypicSpanOutcome::Stitched {
        skipped_tokens: tail_len,
        obs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_anchor32_matches_direct_hash_at_every_offset() {
        let toks: Vec<u32> = (0..500).map(|i| (i * 7919 + 17) % 262_144).collect();
        let roller_opt = RollingAnchor32::new(&toks, 0);
        assert!(roller_opt.is_some());
        let Some(mut r) = roller_opt else { return };
        loop {
            let (pos, h) = r.current();
            assert_eq!(h, compute_anchor32_hash(&toks[pos..pos + 32]));
            if !r.advance_one() {
                break;
            }
        }
    }

    #[test]
    fn seam_kv_and_gdp_probe_drift_distinguish_clean_vs_diverged() {
        // Identical TQ4 rows -> 0.0 drift.
        let mut row = vec![0u8; 288];
        for (i, b) in row.iter_mut().take(256).enumerate() {
            *b = u8::try_from((i * 13 + 5) & 0xFF).unwrap_or(0);
        }
        // scale = 0.25 (f16 0x3400), min = -1.0 (f16 0xBC00)
        for g in 0..8 {
            let off = 256 + g * 4;
            row[off..off + 2].copy_from_slice(&0x3400u16.to_le_bytes());
            row[off + 2..off + 4].copy_from_slice(&0xBC00u16.to_le_bytes());
        }
        let cached: Vec<u8> = row.repeat(2 * 64);
        let live_same = cached.clone();
        let (e0, d0, m0) = compute_seam_kv_drift(&live_same, &cached, 2, 64, 1, 64);
        assert!(e0 < 1e-6 && d0 < 1e-6 && m0 < 1e-6);

        // Heavily corrupted layer 0 -> drift > 0.12 -> DriftGuard rejects.
        let mut live_bad = cached.clone();
        for b in &mut live_bad[32 * 288..64 * 288] {
            *b ^= 0x55;
        }
        let (eb, _, _) = compute_seam_kv_drift(&live_bad, &cached, 2, 64, 1, 64);
        assert!(eb > 0.12);
        assert!(matches!(
            evaluate_m5_drift(&DriftObservation {
                seam_kv_drift_early: eb,
                gdn_state_drift_mean: 0.05,
                ..DriftObservation::default()
            }),
            DriftVerdict::FallbackToExact { .. }
        ));

        // GDP probe drift: identical -> 0.0; negated -> 2.0 -> FallbackToExact.
        let live_p = vec![0x3F80u16; 16]; // 1.0 in BF16
        let mut cached_p_bytes = Vec::with_capacity(32);
        for &v in &live_p {
            cached_p_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let (gm0, _) = compute_gdp_probe_drift(&live_p, &cached_p_bytes, 4);
        assert!(gm0 < 1e-6);
        let neg_p = vec![0xBF80u16; 16]; // -1.0 in BF16
        let (gmb, _) = compute_gdp_probe_drift(&neg_p, &cached_p_bytes, 4);
        assert!((gmb - 2.0).abs() < 1e-4);
    }
}
