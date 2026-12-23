//! Mixed-bit MLX affine (`oQ3e`-style) quantization policy for the synthetic Mistral 5 fixtures.
//!
//! Trunk and expert weights are drawn from grids that every layout represents exactly, so the
//! native BF16 / MXFP4 twin checkpoint holds bit-identical weights and serves as the reference.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use super::mlx_test_fixtures::{EXPERT_INTER, LATENT_DIM, NUM_EXPERTS, StWriter, f32_to_bf16};

/// `(bits, group_size)` of one affine matrix.
pub(super) type Layout = (u32, usize);

#[derive(Clone, Copy)]
pub(super) struct MlxQuant {
    /// Cycled over the trunk projections in insertion order.
    pub(super) trunk: &'static [Layout],
    /// `switch_mlp.w1` / `switch_mlp.w2`.
    pub(super) experts: [Layout; 2],
    pub(super) f16_scales: bool,
}

/// MXFP4 E2M1 magnitudes (nibble bit 3 is the sign).
const FP4: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Trunk scale of column `c`: constant across every supported group size.
fn trunk_scale(c: usize) -> f32 {
    if (c / 128).is_multiple_of(2) {
        1.0 / 32.0
    } else {
        1.0 / 64.0
    }
}

/// Snaps arbitrary values onto four per-column levels `{-2, -1, 0, 1} * scale`.
pub(super) fn snap_trunk(vals: &[f32], cols: usize) -> Vec<f32> {
    vals.iter()
        .enumerate()
        .map(|(i, v)| {
            let level = ((v.to_bits() >> 3) % 4) as f32 - 2.0;
            level * trunk_scale(i % cols)
        })
        .collect()
}

fn pack(codes: &[u32], cols: usize, bits: u32) -> Vec<u8> {
    let row_bytes = cols * bits as usize / 8;
    let mut out = vec![0u8; codes.len() / cols * row_bytes];
    for (r, row) in codes.chunks(cols).enumerate() {
        for (c, &q) in row.iter().enumerate() {
            let bit = c * bits as usize;
            let at = r * row_bytes + bit / 8;
            let wide = q << (bit % 8);
            out[at] |= wide as u8;
            if bit % 8 + bits as usize > 8 {
                out[at + 1] |= (wide >> 8) as u8;
            }
        }
    }
    out
}

fn sb_bytes(vals: &[f32], f16: bool) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| {
            if f16 {
                half_bits(v).to_le_bytes()
            } else {
                f32_to_bf16(v).to_le_bytes()
            }
        })
        .collect()
}

/// IEEE half for the exactly representable normal values used here (and zero).
fn half_bits(v: f32) -> u16 {
    let u = v.to_bits();
    if v == 0.0 {
        return 0;
    }
    let exp = ((u >> 23) & 0xFF) + 15 - 127;
    (((u >> 16) & 0x8000) | (exp << 10) | ((u >> 13) & 0x3FF)) as u16
}

struct Affine {
    weight: Vec<u8>,
    scales: Vec<u8>,
    biases: Vec<u8>,
}

/// Encodes exactly representable `vals` with per-group `scale(row, col)` and a bias that places
/// zero in the middle of the code range, so high code bits are exercised.
fn encode(
    vals: &[f32],
    cols: usize,
    (bits, gs): Layout,
    f16: bool,
    scale: impl Fn(usize, usize) -> f32,
) -> Affine {
    let zero = (1u32 << (bits - 1)) as f32;
    let mut codes = Vec::with_capacity(vals.len());
    let (mut scales, mut biases) = (Vec::new(), Vec::new());
    for (r, row) in vals.chunks(cols).enumerate() {
        for (g, group) in row.chunks(gs).enumerate() {
            let s = scale(r, g * gs);
            scales.push(s);
            biases.push(-zero * s);
            codes.extend(group.iter().map(|&v| (v / s + zero) as u32));
        }
    }
    Affine {
        weight: pack(&codes, cols, bits),
        scales: sb_bytes(&scales, f16),
        biases: sb_bytes(&biases, f16),
    }
}

fn insert_affine(
    mlx: &mut StWriter,
    prefix: &str,
    dims: &[usize],
    a: Affine,
    lay: Layout,
    f16: bool,
) {
    let (bits, gs) = lay;
    let (cols, lead) = dims.split_last().map_or((0, dims), |(&c, l)| (c, l));
    let dtype = if f16 { "F16" } else { "BF16" };
    let shape = |last: usize| lead.iter().copied().chain([last]).collect::<Vec<_>>();
    mlx.insert(
        format!("{prefix}.weight"),
        "U32",
        shape(cols * bits as usize / 32),
        a.weight,
    );
    mlx.insert(
        format!("{prefix}.scales"),
        dtype,
        shape(cols / gs),
        a.scales,
    );
    mlx.insert(
        format!("{prefix}.biases"),
        dtype,
        shape(cols / gs),
        a.biases,
    );
}

/// Writes one trunk projection (already snapped by [`snap_trunk`]) with the next cycled layout.
pub(super) fn add_trunk(
    mlx: &mut StWriter,
    q: MlxQuant,
    prefix: &str,
    vals: &[f32],
    rows: usize,
    cols: usize,
) {
    let lay = q.trunk[mlx.next_layout() % q.trunk.len()];
    let a = encode(vals, cols, lay, q.f16_scales, |_, c| trunk_scale(c));
    insert_affine(mlx, prefix, &[rows, cols], a, lay, q.f16_scales);
}

/// One expert matrix expressible by both MXFP4 and the affine layout.
/// Returns `(fp4_weight, fp4_scales, values)`.
fn expert_matrix(seed: u64, rows: usize, cols: usize, bits: u32) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    // Unit values must lie on the affine grid `q * 0.5 - 2^(bits - 2)`.
    let lo = -((1u32 << bits) as f32) / 4.0;
    let hi = -lo - 0.5;
    let choices: Vec<u8> = (0u8..16)
        .filter(|&n| {
            let v = FP4[usize::from(n & 7)] * if n < 8 { 1.0 } else { -1.0 };
            n != 8 && v >= lo && v <= hi
        })
        .collect();
    let exp = |r: usize, c: usize| 120 + ((seed as usize + r + c / 128) % 4) as u8;
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut w = vec![0u8; rows * cols / 2];
    let mut vals = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let n = choices[(s >> 24) as usize % choices.len()];
            w[r * cols / 2 + c / 2] |= n << (4 * (c % 2));
            let sign = if n < 8 { 1.0 } else { -1.0 };
            let scale = 2.0f32.powi(i32::from(exp(r, c)) - 127);
            vals.push(FP4[usize::from(n & 7)] * sign * scale);
        }
    }
    let sc = (0..rows)
        .flat_map(|r| (0..cols / 32).map(move |b| exp(r, b * 32)))
        .collect();
    (w, sc, vals)
}

/// Stacked affine `switch_mlp` for MLX plus the bit-identical native MXFP4 experts.
pub(super) fn add_experts(
    nat: &mut StWriter,
    mlx: &mut StWriter,
    q: MlxQuant,
    nat_p: &str,
    mlx_p: &str,
    seed: u64,
) {
    let dims = [
        ("w1", EXPERT_INTER, LATENT_DIM),
        ("w2", LATENT_DIM, EXPERT_INTER),
    ];
    for (m, &(name, rows, cols)) in dims.iter().enumerate() {
        let lay = q.experts[m];
        let mut all = Affine {
            weight: Vec::new(),
            scales: Vec::new(),
            biases: Vec::new(),
        };
        for e in 0..NUM_EXPERTS {
            let seed = seed + (e as u64) * 13 + m as u64 + 1;
            let (w, sc, vals) = expert_matrix(seed, rows, cols, lay.0);
            nat.insert(
                format!("{nat_p}.experts.{e}.{name}.weight"),
                "U8",
                vec![rows, cols / 2],
                w,
            );
            nat.insert(
                format!("{nat_p}.experts.{e}.{name}.weight_scale"),
                "U8",
                vec![rows, cols / 32],
                sc,
            );
            let a = encode(&vals, cols, lay, q.f16_scales, |r, c| {
                [1.0, 2.0, 4.0, 8.0][(seed as usize + r + c / 128) % 4] / 256.0
            });
            all.weight.extend(a.weight);
            all.scales.extend(a.scales);
            all.biases.extend(a.biases);
        }
        insert_affine(
            mlx,
            &format!("{mlx_p}.switch_mlp.{name}"),
            &[NUM_EXPERTS, rows, cols],
            all,
            lay,
            q.f16_scales,
        );
    }
}
