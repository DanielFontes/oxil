//! Exact GPU-vs-CPU parity (224 edge-case rows across V=4096 and V=202,048/248,320) and
//! 100,000-draw Monte Carlo Leviathan zero-KL verification for Metal 3.1/4.0 zero-readback sampling.

use oxil_metal::ffi_sampling::{
    DTYPE_BF16, DTYPE_F16, DTYPE_F32, GpuSampleEvalOut, GpuSampleRowDescFfi, NO_INDEX, PROMPT_BIT,
    ROW_FLAG_SPEC_VERIFY, gpu_sample_eval,
};

const NEG_SENTINEL: f32 = -1e30;
const VALID_MIN: f32 = -1e29;
const VALID_MAX: f32 = 1e29;

struct Rng(u64);
impl Rng {
    #[allow(clippy::cast_precision_loss)]
    fn f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 40) as f32) / 16_777_216.0
    }
}

struct Ctx<'a> {
    bytes: &'a [u8],
    v: usize,
    dtype: u32,
    mult: f32,
    cap: f32,
    pen: &'a [u32],
    anc: &'a [u32],
    mask: &'a [u32],
    mw: usize,
}
impl<'a> Ctx<'a> {
    const fn plain(bytes: &'a [u8], v: usize, dtype: u32) -> Self {
        Self {
            bytes,
            v,
            dtype,
            mult: 1.0,
            cap: 0.0,
            pen: &[],
            anc: &[],
            mask: &[],
            mw: 0,
        }
    }
    fn run(
        &self,
        rows: &[GpuSampleRowDescFfi],
        m4: bool,
    ) -> Result<GpuSampleEvalOut, Box<dyn std::error::Error>> {
        let vu = u32::try_from(self.v)?;
        let ps = if self.pen.is_empty() { 0 } else { vu };
        Ok(gpu_sample_eval(
            self.bytes,
            vu,
            vu,
            self.dtype,
            self.mult,
            self.cap,
            rows,
            self.pen,
            ps,
            self.anc,
            self.mask,
            u32::try_from(self.mw)?,
            m4,
        )?)
    }
}

#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
fn key(val: f32) -> u32 {
    let bits = if val == 0.0 { 0 } else { val.to_bits() };
    bits ^ (0x8000_0000 | (((bits as i32) >> 31) as u32))
}
fn clamp_v(val: f32) -> f32 {
    if val.is_nan() {
        NEG_SENTINEL
    } else {
        val.clamp(VALID_MIN, VALID_MAX)
    }
}
fn sexp(val: f32) -> f32 {
    if val >= 0.0 {
        1.0
    } else if val < -88.0 {
        0.0
    } else {
        val.exp()
    }
}

#[allow(clippy::cast_precision_loss)]
fn decode(bytes: &[u8], idx: usize, dtype: u32) -> Option<f32> {
    if dtype == DTYPE_F16 {
        let half = u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]]);
        let (sign, exp, mant) = (
            u32::from(half & 0x8000) << 16,
            (u32::from(half) >> 10) & 0x1F,
            u32::from(half) & 0x3FF,
        );
        return match exp {
            0x1F => (mant == 0 && sign == 0).then_some(VALID_MAX),
            0 if mant == 0 => Some(0.0),
            0 => Some(((mant as f32) * 5.960_464_5e-8_f32).copysign(if sign != 0 {
                -1.0
            } else {
                1.0
            })),
            _ => Some(f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))),
        };
    }
    let bits = if dtype == DTYPE_BF16 {
        u32::from(u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]])) << 16
    } else {
        u32::from_le_bytes(bytes[idx * 4..idx * 4 + 4].try_into().unwrap_or([0; 4]))
    };
    match bits {
        val if ((val & 0x7FFF_FFFF) > 0x7F80_0000) || (val == 0xFF80_0000) => None,
        0x7F80_0000 => Some(VALID_MAX),
        val => (f32::from_bits(val) > -0.5e30).then(|| clamp_v(f32::from_bits(val))),
    }
}

fn pack(vals: &[f32], dtype: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * if dtype == DTYPE_F32 { 4 } else { 2 });
    for &val in vals {
        let bits = val.to_bits();
        match dtype {
            DTYPE_BF16 => {
                let bf = if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
                    0x7FC0
                } else {
                    u16::try_from(bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16).unwrap_or(0)
                };
                out.extend_from_slice(&bf.to_le_bytes());
            }
            DTYPE_F16 => {
                let (sign, mant) = (
                    u16::try_from((bits >> 16) & 0x8000).unwrap_or(0),
                    bits & 0x7F_FFFF,
                );
                let f16 = match i32::try_from((bits >> 23) & 0xFF).unwrap_or(0) - 112 {
                    143 => sign | if mant != 0 { 0x7E00 } else { 0x7C00 },
                    exp if exp >= 31 => sign | 0x7BFF,
                    exp if exp < -10 => sign,
                    exp if exp <= 0 => {
                        sign | u16::try_from(((mant | 0x80_0000) >> (14 - exp)) & 0x3FF)
                            .unwrap_or(0)
                    }
                    exp => {
                        sign | (u16::try_from(exp).unwrap_or(0) << 10)
                            | u16::try_from(mant >> 13).unwrap_or(0)
                    }
                };
                out.extend_from_slice(&f16.to_le_bytes());
            }
            _ => out.extend_from_slice(&bits.to_le_bytes()),
        }
    }
    out
}

#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
fn cpu_sample_oracle(ctx: &Ctx<'_>, row: usize, rd: &GpuSampleRowDescFfi) -> (u32, u32) {
    let spec = (rd.row_flags & ROW_FLAG_SPEC_VERIFY) != 0 && (rd.draft_child_id as usize) < ctx.v;
    let (rep_on, fp_on) = (
        rd.repetition_penalty > 0.0 && rd.repetition_penalty != 1.0,
        rd.frequency_penalty != 0.0 || rd.presence_penalty != 0.0,
    );
    let mut cands: Vec<(u32, f32, u32)> = (0..ctx.v)
        .filter_map(|tok| {
            let tid = u32::try_from(tok).unwrap_or(0);
            let masked = !ctx.mask.is_empty()
                && rd.mask_row_idx != NO_INDEX
                && ctx.mw > 0
                && ((ctx.mask[rd.mask_row_idx as usize * ctx.mw + (tok >> 5)] >> (tok & 31)) & 1)
                    == 0;
            if rd.exclude_eos.contains(&tid) || masked {
                return None;
            }
            let mut val = decode(ctx.bytes, row * ctx.v + tok, ctx.dtype)?;
            if ctx.mult != 1.0 {
                val = clamp_v(val * ctx.mult);
            }
            if ctx.cap > 0.0 {
                val = ctx.cap * (val / ctx.cap).clamp(-18.0, 18.0).tanh();
            }
            if rep_on || fp_on {
                let word = if !ctx.pen.is_empty() && rd.lane_id != NO_INDEX {
                    ctx.pen[rd.lane_id as usize * ctx.v + tok]
                } else {
                    0
                };
                let (mut anc, mut bits) = (0u32, rd.ancestors_mask);
                while bits != 0 {
                    anc += u32::from(
                        ctx.anc[(rd.lane_row_first + bits.trailing_zeros()) as usize] == tid,
                    );
                    bits &= bits - 1;
                }
                let cnt = (word & 0x7FFF_FFFF) + anc;
                if rep_on && (cnt > 0 || (word & PROMPT_BIT) != 0) {
                    val = clamp_v(
                        val * if val > 0.0 {
                            1.0 / rd.repetition_penalty
                        } else {
                            rd.repetition_penalty
                        },
                    );
                }
                if fp_on && cnt > 0 {
                    val =
                        clamp_v(val - (rd.frequency_penalty * (cnt as f32) + rd.presence_penalty));
                }
            }
            let val = clamp_v(val);
            Some((tid, val, key(val)))
        })
        .collect();
    if cands.is_empty() {
        return (0, u32::from(spec && rd.draft_child_id == 0));
    }
    cands.sort_by(|lhs, rhs| rhs.2.cmp(&lhs.2).then_with(|| lhs.0.cmp(&rhs.0)));
    if rd.temperature <= 1e-5 || cands.len() == 1 {
        return (
            cands[0].0,
            u32::from(spec && rd.draft_child_id == cands[0].0),
        );
    }
    let (rmax, mkey, inv_t) = (cands[0].1, cands[0].2, 1.0_f32 / rd.temperature);
    if rd.min_p > 0.0 {
        let mk = key(clamp_v(rmax + rd.temperature * rd.min_p.min(1.0).ln())).min(mkey);
        cands.retain(|cand| cand.2 >= mk);
    }
    if rd.top_k > 0 && (rd.top_k as usize) < cands.len() {
        cands.truncate(rd.top_k as usize);
    }
    if rd.top_p < 1.0 && cands.len() > 1 {
        let tot: f64 = cands
            .iter()
            .map(|cand| f64::from(sexp((cand.1 - rmax) * inv_t)))
            .sum();
        let (target_w, mut cum) = (f64::from(rd.top_p.max(0.0)) * tot, 0.0_f64);
        let keep = cands
            .iter()
            .position(|cand| {
                cum += f64::from(sexp((cand.1 - rmax) * inv_t));
                cum >= target_w
            })
            .map_or(cands.len(), |pos| pos + 1);
        cands.truncate(keep.max(1));
    }
    cands.sort_by_key(|cand| cand.0);
    let (mut res_w, mut drf_w) = (0.0_f64, 0.0_f64);
    for cand in &cands {
        let wgt = f64::from(sexp((cand.1 - rmax) * inv_t));
        if spec && cand.0 == rd.draft_child_id {
            drf_w += wgt;
        } else {
            res_w += wgt;
        }
    }
    let prob_d = if res_w + drf_w > 0.0 {
        drf_w / (res_w + drf_w)
    } else {
        0.0
    };
    if spec && (prob_d >= 1.0 - 1e-7 || res_w <= 0.0 || f64::from(rd.u_accept) < prob_d) {
        return (rd.draft_child_id, 1);
    }
    let (tgt, mut acc, mut lpos, mut lel) = (
        f64::from(rd.u_draw.clamp(0.0, 0.999_999_94)) * res_w,
        0.0,
        None,
        None,
    );
    for cand in &cands {
        if spec && cand.0 == rd.draft_child_id {
            continue;
        }
        lel = Some(cand.0);
        let wgt = f64::from(sexp((cand.1 - rmax) * inv_t));
        if wgt > 0.0 {
            lpos = Some(cand.0);
            acc += wgt;
            if acc > tgt {
                return (cand.0, 0);
            }
        }
    }
    (lpos.or(lel).unwrap_or(0), 0)
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn parity_200_edge_cases_small_and_large_vocab() -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = Rng(0x2026_1223_BEEF_CAFE);
    let m4s: &[bool] = if oxil_metal::probe_caps().has_metal4_queue {
        &[false, true]
    } else {
        &[false]
    };
    let (v_sm, mw) = (4096usize, 128usize);
    let mut pen = vec![0u32; 4 * v_sm];
    for tok in [3usize, 17, 42, 100, 511, 2048, 4095] {
        pen[tok] = PROMPT_BIT;
        pen[v_sm + tok] = 2;
        pen[2 * v_sm + tok] = PROMPT_BIT | 5;
        pen[3 * v_sm + tok] = 1;
    }
    let anc = [17u32, 42, 42, 511, 999, 1234, 4095, 3];
    let mut mask = vec![0u32; 2 * mw];
    for tok in [7usize, 19, 42, 512, 1024, 3000, 4094] {
        mask[tok >> 5] |= 1u32 << (tok & 31);
    }
    mask[mw + (2048 >> 5)] |= 1u32 << (2048 & 31);

    for &(dtype, mult, cap) in &[
        (DTYPE_BF16, 1.0_f32, 0.0_f32),
        (DTYPE_F16, 1.5, 30.0),
        (DTYPE_F32, 0.75, 0.0),
    ] {
        let mut flat: Vec<f32> = (0..72 * v_sm).map(|_| rng.f32() * 14.0 - 7.0).collect();
        let rows: Vec<GpuSampleRowDescFfi> = (0..72usize)
            .map(|idx| {
                let row = &mut flat[idx * v_sm..(idx + 1) * v_sm];
                let base = GpuSampleRowDescFfi {
                    u_draw: rng.f32() * 0.96 + 0.02,
                    u_accept: rng.f32() * 0.96 + 0.02,
                    ..GpuSampleRowDescFfi::neutral()
                };
                match idx % 12 {
                    0 => {
                        row.fill(-5.0);
                        row[111] = -0.0;
                        row[222] = 0.0;
                        row[5] = f32::NAN;
                        row[6] = f32::NEG_INFINITY;
                        row[7] = NEG_SENTINEL;
                        row[8] = 1e-6;
                        GpuSampleRowDescFfi {
                            draft_child_id: 111,
                            row_flags: ROW_FLAG_SPEC_VERIFY,
                            ..base
                        }
                    }
                    1 => {
                        row[42] = 12.0;
                        row[17] = 11.5;
                        row[999] = 11.0;
                        GpuSampleRowDescFfi {
                            repetition_penalty: 1.4,
                            frequency_penalty: 0.6,
                            presence_penalty: 1.2,
                            lane_id: 2,
                            ancestors_mask: 0b0001_0110,
                            ..base
                        }
                    }
                    2 => {
                        row[17] = 4.0;
                        row[50] = 6.5;
                        GpuSampleRowDescFfi {
                            presence_penalty: -2.5,
                            frequency_penalty: -1.0,
                            lane_id: 1,
                            ..base
                        }
                    }
                    3 => {
                        row[7] = 20.0;
                        row[19] = 19.0;
                        row[42] = 18.0;
                        GpuSampleRowDescFfi {
                            mask_row_idx: 0,
                            exclude_eos: [7, 19, 1024, NO_INDEX],
                            temperature: 0.8,
                            top_k: 20,
                            top_p: 0.9,
                            ..base
                        }
                    }
                    4 => {
                        row.fill(-12.0);
                        row[10] = 5.0;
                        row[100..600].fill(3.0);
                        GpuSampleRowDescFfi {
                            temperature: 0.9,
                            top_k: if idx < 36 { 20 } else { 300 },
                            top_p: 0.5,
                            ..base
                        }
                    }
                    5 => {
                        row.fill(f32::NEG_INFINITY);
                        GpuSampleRowDescFfi {
                            temperature: 0.7,
                            top_k: 64,
                            ..base
                        }
                    }
                    _ => GpuSampleRowDescFfi {
                        temperature: if idx.is_multiple_of(5) {
                            0.0
                        } else {
                            0.4 + 0.3 * ((idx % 4) as f32)
                        },
                        top_k: [0u32, 1, 20, 64, 256, 257, 4096][idx % 7],
                        min_p: if idx.is_multiple_of(3) {
                            0.05
                        } else if idx.is_multiple_of(11) {
                            1.0
                        } else {
                            0.0
                        },
                        top_p: [0.85, 0.5, 1.0, 0.0][idx % 4],
                        row_flags: if idx.is_multiple_of(2) {
                            ROW_FLAG_SPEC_VERIFY
                        } else {
                            0
                        },
                        draft_child_id: if idx.is_multiple_of(2) {
                            u32::try_from((idx * 97) % v_sm).unwrap_or(0)
                        } else {
                            NO_INDEX
                        },
                        ..base
                    },
                }
            })
            .collect();
        let bytes = pack(&flat, dtype);
        let ctx = Ctx {
            bytes: &bytes,
            v: v_sm,
            dtype,
            mult,
            cap,
            pen: &pen,
            anc: &anc,
            mask: &mask,
            mw,
        };
        for &m4 in m4s {
            let out = ctx.run(&rows, m4)?;
            assert!(!out.skipped_large_passes);
            for (idx, rd) in rows.iter().enumerate() {
                assert_eq!(
                    (out.tokens[idx], out.accepted[idx]),
                    cpu_sample_oracle(&ctx, idx, rd),
                    "dtype={dtype} m4={m4} r={idx}"
                );
            }
        }
    }

    for &(v_big, skip) in &[(202_048usize, true), (248_320usize, false)] {
        let mut flat: Vec<f32> = (0..4 * v_big)
            .map(|pos| (((pos % v_big).wrapping_mul(2_654_435_761) >> 24) as f32) * 0.04 - 5.0)
            .collect();
        let rows: Vec<GpuSampleRowDescFfi> = (0..4usize)
            .map(|idx| {
                let base = GpuSampleRowDescFfi {
                    u_draw: 0.37 + 0.13 * (idx as f32),
                    u_accept: 0.41,
                    ..GpuSampleRowDescFfi::neutral()
                };
                if skip {
                    GpuSampleRowDescFfi {
                        temperature: if idx == 0 { 0.0 } else { 0.8 },
                        top_k: [0, 1, 20, 256][idx],
                        top_p: 0.9,
                        ..base
                    }
                } else {
                    let row = &mut flat[idx * v_big..(idx + 1) * v_big];
                    row[100_000..100_500].fill(4.25);
                    row[200_000] = 5.5;
                    GpuSampleRowDescFfi {
                        temperature: 0.9,
                        top_k: [0, 257, 4096, 0][idx],
                        top_p: [0.6, 0.85, 0.95, 1.0][idx],
                        min_p: if idx == 3 { 0.05 } else { 0.0 },
                        row_flags: ROW_FLAG_SPEC_VERIFY,
                        draft_child_id: 200_000,
                        ..base
                    }
                }
            })
            .collect();
        let bytes = pack(&flat, DTYPE_BF16);
        let ctx = Ctx::plain(&bytes, v_big, DTYPE_BF16);
        let out = ctx.run(&rows, false)?;
        assert_eq!(out.skipped_large_passes, skip);
        for (idx, rd) in rows.iter().enumerate() {
            assert_eq!(
                (out.tokens[idx], out.accepted[idx]),
                cpu_sample_oracle(&ctx, idx, rd)
            );
        }
    }
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn leviathan_100k_monte_carlo_zero_kl() -> Result<(), Box<dyn std::error::Error>> {
    let (vocab, temp, draft_id, total, batch_r) =
        (512usize, 0.85_f32, 2u32, 50_000usize, 2000usize);
    let base: Vec<f32> = (0..vocab)
        .map(|idx| {
            [4.2, 3.9, 3.5, 3.2, 2.8, 2.5, 2.1, 1.7, 1.2, 0.8]
                .get(idx)
                .copied()
                .unwrap_or(-8.0)
        })
        .collect();
    let bytes = pack(&base.repeat(batch_r), DTYPE_F32);
    let ctx = Ctx::plain(&bytes, vocab, DTYPE_F32);
    let mut rng = Rng(0x1337_5AFE_9999_0001);
    for &(top_k, skip) in &[(12u32, true), (0u32, false)] {
        let mut ranked: Vec<(usize, f32)> = base.iter().copied().enumerate().collect();
        ranked.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
        if top_k > 0 {
            ranked.truncate(top_k as usize);
        }
        let sum_w: f64 = ranked
            .iter()
            .map(|&(_, val)| f64::from(sexp((val - 4.2) / temp)))
            .sum();
        let mut exact = vec![0.0_f64; vocab];
        for &(idx, val) in &ranked {
            exact[idx] = f64::from(sexp((val - 4.2) / temp)) / sum_w;
        }
        let (mut counts, mut acc) = (vec![0u64; vocab], 0u64);
        for _ in 0..(total / batch_r) {
            let rows: Vec<GpuSampleRowDescFfi> = (0..batch_r)
                .map(|_| GpuSampleRowDescFfi {
                    temperature: temp,
                    top_k,
                    u_draw: rng.f32(),
                    u_accept: rng.f32(),
                    draft_child_id: draft_id,
                    row_flags: ROW_FLAG_SPEC_VERIFY,
                    ..GpuSampleRowDescFfi::neutral()
                })
                .collect();
            let out = ctx.run(&rows, false)?;
            assert_eq!(out.skipped_large_passes, skip);
            for (&tok, &accepted) in out.tokens.iter().zip(&out.accepted) {
                counts[tok as usize] += 1;
                acc += u64::from(accepted);
            }
        }
        let tv: f64 = 0.5
            * (0..vocab)
                .map(|idx| ((counts[idx] as f64) / (total as f64) - exact[idx]).abs())
                .sum::<f64>();
        let acc_err = ((acc as f64) / (total as f64) - exact[draft_id as usize]).abs();
        assert!(
            tv < 0.008 && acc_err < 0.008,
            "top_k={top_k} tv={tv:.5} acc_err={acc_err:.5}"
        );
    }
    Ok(())
}
