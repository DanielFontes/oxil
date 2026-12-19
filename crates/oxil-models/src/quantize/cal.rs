//! Calibration dataset reader (`m5_cal.bin`) and sensitivity-driven `M5FitqProfile` types.

use std::error::Error;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use serde::{Deserialize, Serialize};

const CAL_MAGIC: &[u8; 8] = b"M5CAL1\0\0";
const CAL_MAX_EXPERTS: usize = 512;

/// Parsed per-layer calibration data from `m5_cal.bin`.
#[derive(Debug, Clone)]
pub struct M5CalBlock {
    /// Transformer block index.
    pub block_idx: u32,
    /// Total calibration tokens accumulated in this block.
    pub total_tokens: u64,
    /// Number of held-out evaluation samples captured.
    pub eval_count: usize,
    /// Sum of squared routed expert output norms.
    pub routed_sq_sum: f64,
    /// Sum of squared shared expert output norms.
    pub shared_sq_sum: f64,
    /// Sum of squared residual stream norms.
    pub stream_sq_sum: f64,
    /// Per-expert routing hit counts (`512` experts).
    pub expert_hits: Vec<u64>,
    /// Empirical input Hessian `X^T X / N` (`latent_dim x latent_dim`).
    pub h_w1: Vec<f64>,
    /// Held-out latent activations (`eval_count x latent_dim`).
    pub eval_x_lat: Vec<f32>,
    /// Held-out top-k expert indices (`eval_count x top_k`).
    pub eval_topk_ids: Vec<u32>,
    /// Held-out top-k routing weights (`eval_count x top_k`).
    pub eval_topk_w: Vec<f32>,
}

/// Complete parsed `m5_cal.bin` calibration dataset.
#[derive(Debug, Clone)]
pub struct M5CalDataset {
    /// MoE latent projection dimension.
    pub latent_dim: usize,
    /// Active experts per token.
    pub top_k: usize,
    /// Captured calibration blocks.
    pub blocks: Vec<M5CalBlock>,
}

/// Per-layer `(w1_code, w2_code)` allocation profile consumed by FITQ quantization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M5LayerFitqSpec {
    /// Transformer block index.
    pub block_idx: u32,
    /// MoE mixer sublayer index in `layers.<idx>`.
    pub mixer_sublayer: usize,
    /// Trellis code for `w1` (`t2`, `t2p5`, `t3`, ...).
    pub w1_code: String,
    /// Trellis code for `w2` (`t2`, `t2p5`, `t3`, ...).
    pub w2_code: String,
    /// Empirical routed-to-stream RMS ratio.
    pub routed_to_stream_rms: f64,
    /// Relative `w1` error at `t2`.
    pub w1_err_t2: f64,
    /// Relative `w1` error at `t2p5`.
    pub w1_err_t2p5: f64,
    /// Relative `w2` error at `t2p5`.
    pub w2_err_t2p5: f64,
    /// Relative `w2` error at `t3`.
    pub w2_err_t3: f64,
}

/// Full sensitivity-driven mixed-code profile for Mistral 5 FITQ quantization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M5FitqProfile {
    /// Target trunk size in GiB.
    pub target_trunk_gib: f64,
    /// Estimated trunk size in GiB.
    pub estimated_trunk_gib: f64,
    /// Estimated total pack size in GiB (trunk + MTP + embeddings).
    pub estimated_total_gib: f64,
    /// Average routed expert bits per weight.
    pub avg_expert_bpw: f64,
    /// Whether to activate QTIP Block-16 LDLQ error feedback on `w1` when calibration is provided.
    pub use_ldlq_w1: bool,
    /// Diagonal damping factor for LDLQ Cholesky stabilization.
    pub ldlq_damp: f64,
    /// Per-layer trellis code allocations.
    pub layers: Vec<M5LayerFitqSpec>,
}

/// Returns OXIL's empirically verified 48 GB Mistral 5 sensitivity profile (`2.60 bpw`, `34.93 GiB`,
/// `KL 0.0704` vs native MXFP4) so `oxil quantize --preset 48gb` works out of the box.
#[must_use]
pub fn default_m5_48gb_profile(use_ldlq_w1: bool) -> M5FitqProfile {
    const ALLOC: &[(u32, usize, &str, &str)] = &[
        (3, 5, "t2p5", "t3"),
        (4, 7, "t2p5", "t3"),
        (5, 9, "t2p5", "t3"),
        (7, 12, "t2p5", "t3"),
        (8, 14, "t2p5", "t3"),
        (9, 16, "t2p5", "t3"),
        (10, 18, "t2p5", "t3"),
        (12, 21, "t2p5", "t3"),
        (13, 23, "t2p5", "t3"),
        (14, 25, "t2p5", "t3"),
        (15, 27, "t2p5", "t3"),
        (17, 30, "t2p5", "t3"),
        (18, 32, "t2p5", "t3"),
        (19, 34, "t2p5", "t3"),
        (20, 36, "t2p5", "t3"),
        (22, 39, "t2p5", "t2p5"),
        (23, 41, "t2p5", "t3"),
        (24, 43, "t2p5", "t3"),
        (25, 45, "t2p5", "t3"),
        (27, 48, "t2", "t2p5"),
        (28, 50, "t2", "t2p5"),
        (29, 52, "t2", "t2p5"),
        (30, 54, "t2", "t2p5"),
        (32, 57, "t2", "t2p5"),
        (33, 59, "t2", "t2p5"),
        (34, 61, "t2", "t2p5"),
        (36, 64, "t2", "t2p5"),
        (37, 66, "t2p5", "t3"),
    ];
    let layers = ALLOC
        .iter()
        .map(|&(block_idx, mixer_sublayer, w1, w2)| M5LayerFitqSpec {
            block_idx,
            mixer_sublayer,
            w1_code: w1.to_owned(),
            w2_code: w2.to_owned(),
            routed_to_stream_rms: 0.0,
            w1_err_t2: 0.0,
            w1_err_t2p5: 0.0,
            w2_err_t2p5: 0.0,
            w2_err_t3: 0.0,
        })
        .collect();
    M5FitqProfile {
        target_trunk_gib: 31.8,
        estimated_trunk_gib: 31.76,
        estimated_total_gib: 34.93,
        avg_expert_bpw: 2.598_214,
        use_ldlq_w1,
        ldlq_damp: 0.01,
        layers,
    }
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
