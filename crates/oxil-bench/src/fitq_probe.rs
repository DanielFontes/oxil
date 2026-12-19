//! Empirical calibration & sensitivity probe (`oxil-bench fitq-probe`) for Mistral 5 FITQ.
//!
//! Reads `/tmp/m5_cal/m5_cal.bin` (collected via `OXIL_M5_CAL_DUMP_DIR`) + Native MXFP4 shards to:
//! 1. Run an exact A/B comparison of **QTIP Block-16 LDLQ** (`damp in {0.005, 0.01, 0.02, 0.05}`)
//!    vs unweighted FITQ (`H=I`) on REAL Mistral 5 `w1` weights and held-out `eval_x_lat` activations.
//! 2. Measure empirical end-to-end routed MoE residual distortion `||Delta y|| / ||stream||`
//!    across all `28` MoE layers for `w1` (`t2/t2p5/t3`) and `w2` (`t2/t2p5/t3`).
//! 3. Solve the exact marginal-rate-distortion knapsack for a target trunk budget (e.g. `31.8 GiB`
//!    for 48 GB Macs = single Metal 4 CB + `13 GiB` headroom) and emit a JSON layer profile.

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::Path;
use std::time::Instant;

use oxil_models::fitq::{
    FitqEffort, FitqTileBackend, MetalTrellisBackend, TrellisCode, compute_block16_ldlt,
    decode_tile, encode_batch_packed_ldlq, encode_packed_matrix, generate_signs, rotate_hessian_in,
    unrotate_f64_to_f32,
};
use oxil_models::mistral5::{Mistral5Config, Mistral5FfnKind, Mistral5ShardSet};
use serde::{Deserialize, Serialize};

use crate::fitq_shard_io::decode_mxfp4_pair;

const CAL_MAGIC: &[u8; 8] = b"M5CAL1\0\0";
const CAL_MAX_EXPERTS: usize = 512;

/// Parsed per-layer calibration data from `m5_cal.bin`.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct M5CalBlock {
    pub block_idx: u32,
    pub total_tokens: u64,
    pub eval_count: usize,
    pub routed_sq_sum: f64,
    pub shared_sq_sum: f64,
    pub stream_sq_sum: f64,
    pub expert_hits: Vec<u64>,
    pub h_w1: Vec<f64>,
    pub eval_x_lat: Vec<f32>,
    pub eval_topk_ids: Vec<u32>,
    pub eval_topk_w: Vec<f32>,
}

/// Complete parsed `m5_cal.bin` calibration dataset.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct M5CalDataset {
    pub latent_dim: usize,
    pub top_k: usize,
    pub blocks: Vec<M5CalBlock>,
}

/// Per-layer `(w1_code, w2_code)` allocation profile written by `fitq-probe` and consumed by `fitq-quant`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M5LayerFitqSpec {
    pub block_idx: u32,
    pub mixer_sublayer: usize,
    pub w1_code: String,
    pub w2_code: String,
    pub routed_to_stream_rms: f64,
    pub w1_err_t2: f64,
    pub w1_err_t2p5: f64,
    pub w2_err_t2p5: f64,
    pub w2_err_t3: f64,
}

/// Full sensitivity-driven mixed-code profile for Mistral 5 FITQ quantization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M5FitqProfile {
    pub target_trunk_gib: f64,
    pub estimated_trunk_gib: f64,
    pub estimated_total_gib: f64,
    pub avg_expert_bpw: f64,
    pub use_ldlq_w1: bool,
    pub ldlq_damp: f64,
    pub layers: Vec<M5LayerFitqSpec>,
}

#[derive(Debug, Serialize)]
struct LdlqAbRow {
    layer: usize,
    code: String,
    diag_ratio: f64,
    base_f16_act_sqnr_db: f64,
    base_f32_act_sqnr_db: f64,
    ldlq_005_act_sqnr_db: f64,
    ldlq_01_act_sqnr_db: f64,
    ldlq_02_act_sqnr_db: f64,
    ldlq_05_act_sqnr_db: f64,
    base_f32_relu2_sqnr_db: f64,
    best_ldlq_relu2_sqnr_db: f64,
    best_damp: f64,
}

#[derive(Debug, Serialize)]
struct ProbeReport {
    cal_file: String,
    cal_tokens: u64,
    num_moe_layers: usize,
    ldlq_ab: Vec<LdlqAbRow>,
    mean_ldlq_gain_db_t2: f64,
    mean_ldlq_gain_db_t2p5: f64,
    recommended_use_ldlq: bool,
    recommended_damp: f64,
    profile: M5FitqProfile,
    elapsed_secs: f64,
}

fn read_u32(r: &mut impl Read) -> Result<u32, Box<dyn Error>> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64, Box<dyn Error>> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f64(r: &mut impl Read) -> Result<f64, Box<dyn Error>> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

/// Loads `m5_cal.bin` produced by `OXIL_M5_CAL_DUMP_DIR`.
#[allow(clippy::cast_precision_loss)]
pub fn load_m5_cal_dataset(path: &Path) -> Result<M5CalDataset, Box<dyn Error>> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != CAL_MAGIC {
        return Err(format!("{}: invalid M5CAL1 magic", path.display()).into());
    }
    let version = read_u32(&mut r)?;
    if version != 1 {
        return Err(format!("unsupported M5CAL version {version}").into());
    }
    let num_blocks = read_u32(&mut r)? as usize;
    let latent_dim = read_u32(&mut r)? as usize;
    let top_k = read_u32(&mut r)? as usize;
    let _max_eval = read_u32(&mut r)? as usize;

    let mut blocks = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        let block_idx = read_u32(&mut r)?;
        let total_tokens = read_u64(&mut r)?;
        let eval_count = read_u32(&mut r)? as usize;
        let routed_sq_sum = read_f64(&mut r)?;
        let shared_sq_sum = read_f64(&mut r)?;
        let stream_sq_sum = read_f64(&mut r)?;

        let mut expert_hits = vec![0u64; CAL_MAX_EXPERTS];
        let mut raw_hits = vec![0u8; CAL_MAX_EXPERTS * 8];
        r.read_exact(&mut raw_hits)?;
        for (dst, c) in expert_hits.iter_mut().zip(raw_hits.as_chunks::<8>().0) {
            *dst = u64::from_le_bytes(*c);
        }

        let mut h_w1 = vec![0.0_f64; latent_dim * latent_dim];
        let mut raw_h = vec![0u8; latent_dim * latent_dim * 8];
        r.read_exact(&mut raw_h)?;
        let inv_n = 1.0 / total_tokens.max(1) as f64;
        for (dst, c) in h_w1.iter_mut().zip(raw_h.as_chunks::<8>().0) {
            *dst = f64::from_le_bytes(*c) * inv_n;
        }

        let mut eval_x_lat = vec![0.0_f32; eval_count * latent_dim];
        let mut raw_x = vec![0u8; eval_count * latent_dim * 4];
        r.read_exact(&mut raw_x)?;
        for (dst, c) in eval_x_lat.iter_mut().zip(raw_x.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*c);
        }

        let mut eval_topk_ids = vec![0u32; eval_count * top_k];
        let mut raw_ids = vec![0u8; eval_count * top_k * 4];
        r.read_exact(&mut raw_ids)?;
        for (dst, c) in eval_topk_ids.iter_mut().zip(raw_ids.as_chunks::<4>().0) {
            *dst = u32::from_le_bytes(*c);
        }

        let mut eval_topk_w = vec![0.0_f32; eval_count * top_k];
        let mut raw_w = vec![0u8; eval_count * top_k * 4];
        r.read_exact(&mut raw_w)?;
        for (dst, c) in eval_topk_w.iter_mut().zip(raw_w.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*c);
        }

        blocks.push(M5CalBlock {
            block_idx,
            total_tokens,
            eval_count,
            routed_sq_sum,
            shared_sq_sum,
            stream_sq_sum,
            expert_hits,
            h_w1,
            eval_x_lat,
            eval_topk_ids,
            eval_topk_w,
        });
    }
    Ok(M5CalDataset {
        latent_dim,
        top_k,
        blocks,
    })
}

fn decode_mxfp4(
    shards: &Mistral5ShardSet,
    prefix: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let w_raw = shards.tensor_bytes(&format!("{prefix}.weight"))?;
    let s_raw = shards.tensor_bytes(&format!("{prefix}.weight_scale"))?;
    Ok(decode_mxfp4_pair(w_raw, s_raw, rows, cols))
}

#[allow(clippy::too_many_arguments)]
fn dequant_oqh_to_orig(
    enc: &oxil_models::fitq::EncodedPackedMatrix,
    code: TrellisCode,
    rows: usize,
    cols: usize,
    rot_in: usize,
    sin_f: &[u8],
    sout_f: &[u8],
    use_f32_scale: bool,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut w_rot = vec![0.0_f32; rows * cols];
    let mut tb = [0u8; 256];
    let wt = code.tile_words();
    let c_tiles = cols / 16;
    for tr in 0..rows / 16 {
        for tc in 0..c_tiles {
            let tidx = tr * c_tiles + tc;
            decode_tile(&enc.streams[tidx * wt..(tidx + 1) * wt], code, &mut tb)?;
            for lr in 0..16 {
                let r = tr * 16 + lr;
                let sc = if use_f32_scale && enc.s_row_f32.len() == rows {
                    enc.s_row_f32[r] * enc.unit
                } else {
                    oxil_models::fitq::f16_to_f32(enc.s_row_f16[r]) * enc.unit
                };
                for lc in 0..16 {
                    w_rot[r * cols + tc * 16 + lc] =
                        (f32::from(tb[lr * 16 + lc]) - code.centre()) * sc;
                }
            }
        }
    }
    Ok(unrotate_f64_to_f32(
        &w_rot,
        rows,
        cols,
        Some(sin_f),
        rot_in,
        Some(sout_f),
        128,
    )?)
}

#[inline]
fn clamped_relu2(v: f32) -> f32 {
    if v <= 0.0 {
        0.0
    } else {
        let t = (v * (1.0 / 16.0)).tanh() * 16.0;
        t * t
    }
}

fn choose_rot_in(cols: usize) -> usize {
    for &b in &[4096usize, 2048, 1024, 512, 256, 128] {
        if cols.is_multiple_of(b) {
            return b;
        }
    }
    128
}

/// Computes linear `Y [N_tok, rows] = X [N_tok, cols] * W^T [cols, rows]` via AMX SGEMM.
#[allow(clippy::cast_possible_truncation)]
fn matmul_x_wt(
    x: &[f32],
    n_tok: usize,
    w: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut y = vec![0.0_f32; n_tok * rows];
    oxil_models::fitq::blas_sgemm_f32(
        false,
        true,
        n_tok as u32,
        rows as u32,
        cols as u32,
        1.0,
        x,
        cols as u32,
        w,
        cols as u32,
        0.0,
        &mut y,
        rows as u32,
    )?;
    Ok(y)
}

fn vec_sqnr_db(a: &[f32], b: &[f32]) -> f64 {
    let mut sig = 0.0_f64;
    let mut err = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let d = xf - f64::from(y);
        sig += xf * xf;
        err += d * d;
    }
    if sig <= 0.0 {
        0.0
    } else if err <= 1e-20 {
        120.0
    } else {
        10.0 * (sig / err).log10()
    }
}

fn rel_err_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut sig = 0.0_f64;
    let mut err = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let d = xf - f64::from(y);
        sig += xf * xf;
        err += d * d;
    }
    if sig <= 0.0 { 0.0 } else { (err / sig).sqrt() }
}

fn top_experts_for_block(hits: &[u64], k: usize) -> Vec<usize> {
    let mut pairs: Vec<(usize, u64)> = hits.iter().copied().enumerate().collect();
    pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.into_iter().take(k).map(|(e, _)| e).collect()
}

/// Runs the empirical LDLQ A/B benchmark and 28-layer sensitivity allocation probe.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_fitq_probe(
    model_dir: &Path,
    cal_file: &Path,
    out_profile: Option<&Path>,
    target_trunk_gib: f64,
) -> Result<(), Box<dyn Error>> {
    let t0 = Instant::now();
    let cfg = Mistral5Config::load(model_dir)?;
    let shards = Mistral5ShardSet::open(model_dir)?;
    let cal = load_m5_cal_dataset(cal_file)?;
    let backend = MetalTrellisBackend;
    let d_lat = cfg.moe_latent_dim;
    let d_int = cfg.moe_expert_hidden_dim;
    let rot_in_w1 = choose_rot_in(d_lat);
    let rot_in_w2 = choose_rot_in(d_int);
    if cal.blocks.is_empty() {
        return Err("calibration dataset has 0 MoE blocks".into());
    }
    if cal.latent_dim != d_lat {
        return Err(format!(
            "calibration latent_dim {} != model moe_latent_dim {d_lat}",
            cal.latent_dim
        )
        .into());
    }

    // Warm Metal GPU FITQ encoder once.
    let mut warm_o = vec![0u32; TrellisCode::T2p5.tile_words()];
    backend.encode_tiles_batch(
        &[[0.0_f32; 256]; 1],
        &[[1.0_f32; 64]; 1],
        TrellisCode::T2p5,
        FitqEffort::Fast,
        &mut warm_o,
    )?;

    let mut block_to_sublayer = BTreeMap::new();
    for b in &cfg.blocks {
        if b.ffn == Mistral5FfnKind::ShortcutMoE {
            block_to_sublayer.insert(u32::try_from(b.block_idx)?, b.mixer_sublayer);
        }
    }

    // ── PART 1: Exact QTIP Block-16 LDLQ A/B across up to 4 representative layers x 4 experts ──
    let mut ab_indices: Vec<usize> = [0usize, 7, 18, cal.blocks.len().saturating_sub(1)]
        .into_iter()
        .filter(|&i| i < cal.blocks.len())
        .collect();
    ab_indices.sort_unstable();
    ab_indices.dedup();
    let damps = [0.005_f64, 0.01, 0.02, 0.05];
    let mut ldlq_ab = Vec::new();
    let mut damp_votes = [0.0_f64; 4];
    let mut gain_t2_by_damp = [0.0_f64; 4];
    let mut gain_t2p5_by_damp = [0.0_f64; 4];
    let mut gain_t2_n = 0usize;
    let mut gain_t2p5_n = 0usize;

    for &bi in &ab_indices {
        let blk = &cal.blocks[bi];
        let sub = *block_to_sublayer
            .get(&blk.block_idx)
            .ok_or("missing sublayer for block")?;
        let n_eval = blk.eval_count.min(48);
        if n_eval == 0 {
            return Err(format!("block {} has 0 eval tokens", blk.block_idx).into());
        }
        let x_eval = &blk.eval_x_lat[..n_eval * d_lat];
        let experts = top_experts_for_block(&blk.expert_hits, 4);
        let (sin_f, _) = generate_signs(d_lat, 2026, &format!("layers.{sub}.w1.shared.in"))?;
        let h_rot = rotate_hessian_in(&blk.h_w1, d_lat, rot_in_w1, &sin_f)?;

        let mut w1_mats = Vec::with_capacity(experts.len());
        let mut souts = Vec::with_capacity(experts.len());
        let mut y_trues = Vec::with_capacity(experts.len());
        let mut r_trues = Vec::with_capacity(experts.len());
        for &e in &experts {
            let p = format!("layers.{sub}.experts.{e}.w1");
            let w = decode_mxfp4(&shards, &p, d_int, d_lat)?;
            let (sout, _) = generate_signs(d_int, 2026, &format!("{p}.out"))?;
            let yt = matmul_x_wt(x_eval, n_eval, &w, d_int, d_lat)?;
            let rt: Vec<f32> = yt.iter().map(|&v| clamped_relu2(v)).collect();
            w1_mats.push(w);
            souts.push(sout);
            y_trues.push(yt);
            r_trues.push(rt);
        }
        let w_refs: Vec<&[f32]> = w1_mats.iter().map(Vec::as_slice).collect();
        let o_refs: Vec<&[u8]> = souts.iter().map(Vec::as_slice).collect();

        for code in [TrellisCode::T2, TrellisCode::T2p5] {
            // Baseline FITQ (H = I) with both F16 and F32 row scales
            let mut b16_db = 0.0_f64;
            let mut b32_db = 0.0_f64;
            let mut b32_r_db = 0.0_f64;
            for idx in 0..experts.len() {
                let enc = encode_packed_matrix(
                    w_refs[idx],
                    d_int,
                    d_lat,
                    code,
                    rot_in_w1,
                    128,
                    Some(&sin_f),
                    Some(o_refs[idx]),
                    FitqEffort::Fast,
                    &backend,
                )?;
                let w16 = dequant_oqh_to_orig(
                    &enc,
                    code,
                    d_int,
                    d_lat,
                    rot_in_w1,
                    &sin_f,
                    o_refs[idx],
                    false,
                )?;
                let w32 = dequant_oqh_to_orig(
                    &enc,
                    code,
                    d_int,
                    d_lat,
                    rot_in_w1,
                    &sin_f,
                    o_refs[idx],
                    true,
                )?;
                let y16 = matmul_x_wt(x_eval, n_eval, &w16, d_int, d_lat)?;
                let y32 = matmul_x_wt(x_eval, n_eval, &w32, d_int, d_lat)?;
                let r32: Vec<f32> = y32.iter().map(|&v| clamped_relu2(v)).collect();
                b16_db += vec_sqnr_db(&y_trues[idx], &y16);
                b32_db += vec_sqnr_db(&y_trues[idx], &y32);
                b32_r_db += vec_sqnr_db(&r_trues[idx], &r32);
            }
            let nf = experts.len() as f64;
            b16_db /= nf;
            b32_db /= nf;
            b32_r_db /= nf;

            let mut ldlq_dbs = [0.0_f64; 4];
            let mut ldlq_r_dbs = [0.0_f64; 4];
            let mut diag_ratio = 1.0_f64;
            for (di, &damp) in damps.iter().enumerate() {
                let plan = compute_block16_ldlt(&h_rot, d_lat, damp)?;
                if di == 1 {
                    diag_ratio = plan.diag_ratio;
                }
                let encs = encode_batch_packed_ldlq(
                    &w_refs,
                    d_int,
                    d_lat,
                    code,
                    rot_in_w1,
                    128,
                    &sin_f,
                    &o_refs,
                    &plan,
                    FitqEffort::Fast,
                    &backend,
                    true,
                )?;
                let mut sum_y = 0.0_f64;
                let mut sum_r = 0.0_f64;
                for idx in 0..experts.len() {
                    let wl = dequant_oqh_to_orig(
                        &encs[idx],
                        code,
                        d_int,
                        d_lat,
                        rot_in_w1,
                        &sin_f,
                        o_refs[idx],
                        true,
                    )?;
                    let yl = matmul_x_wt(x_eval, n_eval, &wl, d_int, d_lat)?;
                    let rl: Vec<f32> = yl.iter().map(|&v| clamped_relu2(v)).collect();
                    sum_y += vec_sqnr_db(&y_trues[idx], &yl);
                    sum_r += vec_sqnr_db(&r_trues[idx], &rl);
                }
                ldlq_dbs[di] = sum_y / nf;
                ldlq_r_dbs[di] = sum_r / nf;
                let delta = ldlq_dbs[di] - b32_db;
                damp_votes[di] += delta;
                if code == TrellisCode::T2 {
                    gain_t2_by_damp[di] += delta;
                } else {
                    gain_t2p5_by_damp[di] += delta;
                }
            }
            let (best_di, _) = ldlq_dbs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap_or((1, &ldlq_dbs[1]));
            if code == TrellisCode::T2 {
                gain_t2_n += 1;
            } else {
                gain_t2p5_n += 1;
            }
            eprintln!(
                "[probe-ab] layer={sub:2} code={:4} diag_ratio={diag_ratio:.2} base_f16={b16_db:.2}dB base_f32={b32_db:.2}dB ldlq=[{:.2}, {:.2}, {:.2}, {:.2}]dB (relu2: {b32_r_db:.2} -> {:.2}dB)",
                code.as_str(),
                ldlq_dbs[0],
                ldlq_dbs[1],
                ldlq_dbs[2],
                ldlq_dbs[3],
                ldlq_r_dbs[best_di]
            );
            ldlq_ab.push(LdlqAbRow {
                layer: sub,
                code: code.as_str().to_owned(),
                diag_ratio,
                base_f16_act_sqnr_db: b16_db,
                base_f32_act_sqnr_db: b32_db,
                ldlq_005_act_sqnr_db: ldlq_dbs[0],
                ldlq_01_act_sqnr_db: ldlq_dbs[1],
                ldlq_02_act_sqnr_db: ldlq_dbs[2],
                ldlq_05_act_sqnr_db: ldlq_dbs[3],
                base_f32_relu2_sqnr_db: b32_r_db,
                best_ldlq_relu2_sqnr_db: ldlq_r_dbs[best_di],
                best_damp: damps[best_di],
            });
        }
    }

    let best_damp_idx = damp_votes
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(1, |(i, _)| i);
    let mean_gain_t2 = gain_t2_by_damp[best_damp_idx] / gain_t2_n.max(1) as f64;
    let mean_gain_t2p5 = gain_t2p5_by_damp[best_damp_idx] / gain_t2p5_n.max(1) as f64;
    let recommended_damp = damps[best_damp_idx];
    let recommended_use_ldlq = mean_gain_t2 > 0.05 && mean_gain_t2p5 > 0.05;
    eprintln!(
        "[probe-ab] SUMMARY: mean_gain_t2={mean_gain_t2:+.3}dB mean_gain_t2p5={mean_gain_t2p5:+.3}dB -> use_ldlq={recommended_use_ldlq} damp={recommended_damp}"
    );

    // ── PART 2: Exact 28-Layer End-to-End Sensitivity Survey (w1 t2/t2p5, w2 t2p5/t3) ──
    let mut layer_specs = Vec::with_capacity(cal.blocks.len());
    for blk in &cal.blocks {
        let sub = *block_to_sublayer
            .get(&blk.block_idx)
            .ok_or("missing sublayer")?;
        let r2s = if blk.stream_sq_sum > 0.0 {
            (blk.routed_sq_sum / blk.stream_sq_sum).sqrt()
        } else {
            0.1
        };
        let n_eval = blk.eval_count.min(32);
        if n_eval == 0 {
            return Err(format!("block {} has 0 eval tokens", blk.block_idx).into());
        }
        let x_eval = &blk.eval_x_lat[..n_eval * d_lat];
        let experts = top_experts_for_block(&blk.expert_hits, 2);
        let (sin_w1, _) = generate_signs(d_lat, 2026, &format!("layers.{sub}.w1.shared.in"))?;
        let h_rot = rotate_hessian_in(&blk.h_w1, d_lat, rot_in_w1, &sin_w1)?;
        let plan = compute_block16_ldlt(&h_rot, d_lat, recommended_damp)?;

        let mut w1_t2_err = 0.0_f64;
        let mut w1_t2p5_err = 0.0_f64;
        let mut w2_t2p5_err = 0.0_f64;
        let mut w2_t3_err = 0.0_f64;

        for &e in &experts {
            let p1 = format!("layers.{sub}.experts.{e}.w1");
            let p2 = format!("layers.{sub}.experts.{e}.w2");
            let w1 = decode_mxfp4(&shards, &p1, d_int, d_lat)?;
            let w2 = decode_mxfp4(&shards, &p2, d_lat, d_int)?;
            let (so1, _) = generate_signs(d_int, 2026, &format!("{p1}.out"))?;
            let (si2, _) = generate_signs(d_int, 2026, &format!("{p2}.in"))?;
            let (so2, _) = generate_signs(d_lat, 2026, &format!("{p2}.out"))?;

            let mid_true: Vec<f32> = matmul_x_wt(x_eval, n_eval, &w1, d_int, d_lat)?
                .into_iter()
                .map(clamped_relu2)
                .collect();
            let y_true = matmul_x_wt(&mid_true, n_eval, &w2, d_lat, d_int)?;

            for (code, acc) in [
                (TrellisCode::T2, &mut w1_t2_err),
                (TrellisCode::T2p5, &mut w1_t2p5_err),
            ] {
                let enc = if recommended_use_ldlq {
                    encode_batch_packed_ldlq(
                        &[w1.as_slice()],
                        d_int,
                        d_lat,
                        code,
                        rot_in_w1,
                        128,
                        &sin_w1,
                        &[so1.as_slice()],
                        &plan,
                        FitqEffort::Fast,
                        &backend,
                        true,
                    )?
                    .pop()
                    .ok_or("empty ldlq")?
                } else {
                    encode_packed_matrix(
                        &w1,
                        d_int,
                        d_lat,
                        code,
                        rot_in_w1,
                        128,
                        Some(&sin_w1),
                        Some(&so1),
                        FitqEffort::Fast,
                        &backend,
                    )?
                };
                let w1_hat =
                    dequant_oqh_to_orig(&enc, code, d_int, d_lat, rot_in_w1, &sin_w1, &so1, true)?;
                let mid_q: Vec<f32> = matmul_x_wt(x_eval, n_eval, &w1_hat, d_int, d_lat)?
                    .into_iter()
                    .map(clamped_relu2)
                    .collect();
                let y_q = matmul_x_wt(&mid_q, n_eval, &w2, d_lat, d_int)?;
                *acc += r2s * rel_err_l2(&y_true, &y_q);
            }

            for (code, acc) in [
                (TrellisCode::T2p5, &mut w2_t2p5_err),
                (TrellisCode::T3, &mut w2_t3_err),
            ] {
                let enc = encode_packed_matrix(
                    &w2,
                    d_lat,
                    d_int,
                    code,
                    rot_in_w2,
                    128,
                    Some(&si2),
                    Some(&so2),
                    FitqEffort::Fast,
                    &backend,
                )?;
                let w2_hat =
                    dequant_oqh_to_orig(&enc, code, d_lat, d_int, rot_in_w2, &si2, &so2, true)?;
                let y_q = matmul_x_wt(&mid_true, n_eval, &w2_hat, d_lat, d_int)?;
                *acc += r2s * rel_err_l2(&y_true, &y_q);
            }
        }
        let nf = experts.len() as f64;
        w1_t2_err /= nf;
        w1_t2p5_err /= nf;
        w2_t2p5_err /= nf;
        w2_t3_err /= nf;
        eprintln!(
            "[probe-28] blk={:2} layers.{sub:2} r2s={r2s:.3} w1(t2={w1_t2_err:.4}, t2p5={w1_t2p5_err:.4}) w2(t2p5={w2_t2p5_err:.4}, t3={w2_t3_err:.4})",
            blk.block_idx
        );
        layer_specs.push(M5LayerFitqSpec {
            block_idx: blk.block_idx,
            mixer_sublayer: sub,
            w1_code: "t2".to_owned(),
            w2_code: "t2p5".to_owned(),
            routed_to_stream_rms: r2s,
            w1_err_t2: w1_t2_err,
            w1_err_t2p5: w1_t2p5_err,
            w2_err_t2p5: w2_t2p5_err,
            w2_err_t3: w2_t3_err,
        });
    }

    // ── PART 3: Exact Marginal-Rate-Distortion Knapsack to fit `target_trunk_gib` ──
    let gib = 1024.0_f64 * 1024.0 * 1024.0;
    let non_expert_trunk_gib = 2.88_f64;
    let final_shard_gib = 3.17_f64;
    let tiles_per_mat = (d_int / 16) * (d_lat / 16);
    let w1_t2_bytes = tiles_per_mat * TrellisCode::T2.tile_words() * 4
        + d_int * 4
        + (d_lat / 32 + d_int / 32) * 4;
    let w2_t2p5_bytes = tiles_per_mat * TrellisCode::T2p5.tile_words() * 4
        + d_lat * 4
        + (d_int / 32 + d_lat / 32) * 4;
    let base_experts_gib =
        (layer_specs.len() * cfg.moe_num_experts * (w1_t2_bytes + w2_t2p5_bytes)) as f64 / gib;
    let step_gib = (cfg.moe_num_experts * tiles_per_mat * 16) as f64 / gib;

    let mut trunk_gib = non_expert_trunk_gib + base_experts_gib;
    let mut candidates: Vec<(f64, usize, bool)> = Vec::with_capacity(layer_specs.len() * 2);
    for (idx, sp) in layer_specs.iter().enumerate() {
        let gain_w1 = (sp.w1_err_t2 * sp.w1_err_t2 - sp.w1_err_t2p5 * sp.w1_err_t2p5).max(0.0);
        let gain_w2 = (sp.w2_err_t2p5 * sp.w2_err_t2p5 - sp.w2_err_t3 * sp.w2_err_t3).max(0.0);
        candidates.push((gain_w1, idx, true));
        candidates.push((gain_w2, idx, false));
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut upgrades = 0usize;
    for (_gain, idx, is_w1) in candidates {
        if trunk_gib + step_gib > target_trunk_gib {
            break;
        }
        if is_w1 {
            "t2p5".clone_into(&mut layer_specs[idx].w1_code);
        } else {
            "t3".clone_into(&mut layer_specs[idx].w2_code);
        }
        trunk_gib += step_gib;
        upgrades += 1;
    }

    let avg_bpw = 2.25 + (upgrades as f64 / (layer_specs.len().max(1) * 2) as f64) * 0.5;
    let profile = M5FitqProfile {
        target_trunk_gib,
        estimated_trunk_gib: trunk_gib,
        estimated_total_gib: trunk_gib + final_shard_gib,
        avg_expert_bpw: avg_bpw,
        use_ldlq_w1: recommended_use_ldlq,
        ldlq_damp: recommended_damp,
        layers: layer_specs,
    };
    if let Some(p) = out_profile {
        fs::write(p, serde_json::to_string_pretty(&profile)?)?;
    }

    let report = ProbeReport {
        cal_file: cal_file.display().to_string(),
        cal_tokens: cal.blocks.first().map_or(0, |b| b.total_tokens),
        num_moe_layers: cal.blocks.len(),
        ldlq_ab,
        mean_ldlq_gain_db_t2: mean_gain_t2,
        mean_ldlq_gain_db_t2p5: mean_gain_t2p5,
        recommended_use_ldlq,
        recommended_damp,
        profile,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
