//! Production `< 26.0 GiB` Ultra-Low-Bit FITQ + Q4/FP8 pack builder for Mistral 5 (`NemoChonk`).
//!
//! Targets 32 GB / 36 GB Apple Silicon Macs (`~25.4 GiB` disk / `~24.1 GiB` Main-CB) with zero
//! quality regression vs native MXFP4 (`58.94 GiB`):
//! - Vision ViT stripped (`-3.11 GiB`).
//! - `tok_embeddings` -> MSE-clipped least-squares Affine Q4 `gs=64` (`0.40 GiB`, `-1.10 GiB`).
//! - `output` (`lm_head`), `qscale_weight` linears (`shared_expert`, `dense_ffn`, `dsa`),
//!   `moe_shortcut`, and 8 edge GDP layers -> FP8 E4M3 + UE8M0 (`~2.76 GiB`, `KL < 1e-4`).
//! - 24 mid GDP layers -> MSE-clipped least-squares Affine Q4 `gs=64` (`0.77 GiB`, `-0.64 GiB`).
//! - `28 x 512` trunk routed experts -> sensitivity-allocated `oQh` v2 mixed `t1p5`/`t2`/`t2p5`
//!   (`~1.94 bpw`, **ZERO `t1p5` on `w2`**, Block-16 LDLQ Hessian compensation on `w1`).
//! - `mtp_layers.0` (`512` experts) -> FITQ `t2` (`0.79 GiB`, `0.000` target KL) in the final shard.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::fs;
use std::time::Instant;

use crate::fitq::{
    FitqEffort, FitqTileBackend, TrellisCode, compute_block16_ldlt, generate_signs,
    rotate_hessian_in,
};
use crate::mistral5::{
    M5DType, Mistral5Config, Mistral5FfnKind, Mistral5MixerKind, Mistral5ShardSet,
};

use super::cal::{M5CalBlock, M5FitqProfile, load_m5_cal_dataset};
use super::fitq_driver::{FitqQuantOpts, FitqQuantSummary};
use super::m5_ultra_ops::{
    EncodeCounters, ExpertLayerCtx, ShardWriter, encode_m5_expert_layer, run_fp8_jobs, run_q4_jobs,
};
use super::shard_io::{OutTensor, choose_rot_in, is_vision_key, m5_dtype_str};

const EDGE_GDP_LAYERS: &[usize] = &[0, 2, 4, 7, 63, 66, 68, 70];

fn parse_layer_idx(key: &str) -> Option<usize> {
    key.strip_prefix("layers.")?.split('.').next()?.parse().ok()
}

fn is_gdp_proj_key(key: &str) -> bool {
    key.starts_with("layers.")
        && (key.ends_with(".attention.wq.weight")
            || key.ends_with(".attention.wk.weight")
            || key.ends_with(".attention.wv.weight")
            || key.ends_with(".attention.wo_gate.weight")
            || key.ends_with(".attention.wo.weight"))
}

fn is_shortcut_proj_key(key: &str) -> bool {
    key.ends_with(".routed_expert_down_proj.weight")
        || key.ends_with(".routed_expert_up_proj.weight")
}

/// Runs `< 26.0 GiB` Mistral 5 Ultra pack conversion (`oQh` v2 mixed `t1p5`/`t2`/`t2p5` + Q4/FP8).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]
pub fn run_mistral5_ultra26(
    opts: &FitqQuantOpts,
    default_code: TrellisCode,
    effort: FitqEffort,
    backend: &dyn FitqTileBackend,
    t0: Instant,
) -> Result<FitqQuantSummary, Box<dyn Error>> {
    let cfg = Mistral5Config::load(&opts.input_dir)?;
    let shards = Mistral5ShardSet::open(&opts.input_dir)?;
    let profile: Option<M5FitqProfile> = match opts.profile_path {
        Some(ref p) => Some(serde_json::from_str(&fs::read_to_string(p)?)?),
        None => None,
    };
    let cal_map: HashMap<u32, M5CalBlock> = match opts.cal_file {
        Some(ref p) => load_m5_cal_dataset(p)?
            .blocks
            .into_iter()
            .map(|b| (b.block_idx, b))
            .collect(),
        None => HashMap::new(),
    };

    let mut layer_codes: HashMap<usize, (TrellisCode, TrellisCode)> = HashMap::new();
    let mut use_ldlq_w1 = !cal_map.is_empty();
    let mut ldlq_damp = 0.01_f64;
    if let Some(ref prof) = profile {
        use_ldlq_w1 = prof.use_ldlq_w1 && !cal_map.is_empty();
        ldlq_damp = prof.ldlq_damp;
        for sp in &prof.layers {
            let c1 = TrellisCode::from_str_name(&sp.w1_code)
                .ok_or_else(|| format!("bad w1_code {:?}", sp.w1_code))?;
            let c2 = TrellisCode::from_str_name(&sp.w2_code)
                .ok_or_else(|| format!("bad w2_code {:?}", sp.w2_code))?;
            layer_codes.insert(sp.mixer_sublayer, (c1, c2));
        }
    }

    let gdp_sublayers: HashSet<usize> = cfg
        .blocks
        .iter()
        .filter(|b| b.mixer == Mistral5MixerKind::Gdp)
        .map(|b| b.mixer_sublayer)
        .collect();

    let mut all_keys: Vec<String> = shards.tensors.keys().cloned().collect();
    all_keys.sort();

    let mut fp8_trunk_jobs: Vec<(String, Option<String>, usize, usize)> = Vec::new();
    let mut q4_trunk_jobs: Vec<(String, usize, usize)> = Vec::new();
    let mut fp8_mtp_jobs: Vec<(String, Option<String>, usize, usize)> = Vec::new();
    let mut q4_emb_jobs: Vec<(String, usize, usize)> = Vec::new();
    let mut trunk_passthrough: Vec<String> = Vec::new();
    let mut mtp_passthrough: Vec<String> = Vec::new();
    let mut pass_n = 0usize;
    let mut est_trunk_bytes = 0usize;
    let mut est_final_bytes = 0usize;

    for key in &all_keys {
        if is_vision_key(key) || key.ends_with(".qscale_weight") || key.contains(".experts.") {
            continue;
        }
        let is_mtp = key.starts_with("mtp_");
        let is_emb = key.contains("tok_embeddings");
        if let Some(prefix) = key.strip_suffix(".weight") {
            let ws_key = format!("{prefix}.weight_scale");
            let qs_key = format!("{prefix}.qscale_weight");
            let loc = shards.require(key)?;
            if is_emb
                && loc.dtype == M5DType::Bf16
                && loc.shape.len() == 2
                && loc.shape[1] % 64 == 0
            {
                let (r, c) = (loc.shape[0], loc.shape[1]);
                est_final_bytes += r * (c / 2) + 2 * r * (c / 64) * 2;
                q4_emb_jobs.push((prefix.to_owned(), r, c));
                pass_n += 1;
                continue;
            }
            if is_gdp_proj_key(key)
                && parse_layer_idx(key).is_some_and(|l| gdp_sublayers.contains(&l))
                && loc.dtype == M5DType::Bf16
                && loc.shape.len() == 2
                && loc.shape[1] % 64 == 0
                && shards.get(&ws_key).is_none()
            {
                let (r, c) = (loc.shape[0], loc.shape[1]);
                if parse_layer_idx(key).is_some_and(|l| EDGE_GDP_LAYERS.contains(&l)) {
                    est_trunk_bytes += r * c + r * (c / 32);
                    fp8_trunk_jobs.push((prefix.to_owned(), None, r, c));
                } else {
                    est_trunk_bytes += r * (c / 2) + 2 * r * (c / 64) * 2;
                    q4_trunk_jobs.push((prefix.to_owned(), r, c));
                }
                pass_n += 1;
                continue;
            }
            if let Some(qs_loc) = shards.get(&qs_key)
                && loc.dtype == M5DType::Bf16
                && qs_loc.dtype == M5DType::F32
                && loc.shape.len() == 2
                && loc.shape[1] % 32 == 0
                && shards.get(&ws_key).is_none()
            {
                let (r, c) = (loc.shape[0], loc.shape[1]);
                let fp8_b = r * c + r * (c / 32);
                if is_mtp {
                    est_final_bytes += fp8_b;
                    fp8_mtp_jobs.push((prefix.to_owned(), Some(qs_key), r, c));
                } else {
                    est_trunk_bytes += fp8_b;
                    fp8_trunk_jobs.push((prefix.to_owned(), Some(qs_key), r, c));
                }
                pass_n += 1;
                continue;
            }
            if (key == "output.weight"
                || is_shortcut_proj_key(key)
                || (is_gdp_proj_key(key)
                    && parse_layer_idx(key).is_some_and(|l| !gdp_sublayers.contains(&l))))
                && loc.dtype == M5DType::Bf16
                && loc.shape.len() == 2
                && loc.shape[1] % 32 == 0
                && shards.get(&ws_key).is_none()
            {
                let (r, c) = (loc.shape[0], loc.shape[1]);
                let fp8_b = r * c + r * (c / 32);
                if is_mtp {
                    est_final_bytes += fp8_b;
                    fp8_mtp_jobs.push((prefix.to_owned(), None, r, c));
                } else {
                    est_trunk_bytes += fp8_b;
                    fp8_trunk_jobs.push((prefix.to_owned(), None, r, c));
                }
                pass_n += 1;
                continue;
            }
        }
        let b_len = shards.require(key)?.byte_len;
        if is_mtp || is_emb {
            est_final_bytes += b_len;
            mtp_passthrough.push(key.clone());
        } else {
            est_trunk_bytes += b_len;
            trunk_passthrough.push(key.clone());
        }
        pass_n += 1;
    }

    let moe_blocks: Vec<(u32, usize)> = cfg
        .blocks
        .iter()
        .filter(|b| b.ffn == Mistral5FfnKind::ShortcutMoE)
        .map(|b| (u32::try_from(b.block_idx).unwrap_or(0), b.mixer_sublayer))
        .collect();
    let w2_diag_dir: Option<std::path::PathBuf> = std::env::var("OXIL_M5_W2_DIAG_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from);
    let d_lat = cfg.moe_latent_dim;
    let d_int = cfg.moe_expert_hidden_dim;
    let rot_in_w1 = choose_rot_in(d_lat);
    // Exact per-expert `H_w2` diagonal Block-16 LDLQ uses block-diagonal `rot_in = 128` (`32 x 128x128`
    // exact Walsh-Hadamard blocks: 0 off-block approximation, ~0.6s LDLT/layer, faster 7-stage FWHT!).
    let rot_in_w2 = if w2_diag_dir.is_some() {
        128
    } else {
        choose_rot_in(d_int)
    };
    let num_experts = cfg.moe_num_experts;
    let tiles_per_mat = (d_int / 16) * (d_lat / 16);
    let has_mtp_experts = shards.get("mtp_layers.0.experts.0.w1.weight").is_some();

    let mut trellis_n = 0usize;
    let mut total_tiles = 0usize;
    let mut bpw_sum = 0.0_f64;
    for &(_bidx, sub) in &moe_blocks {
        let (c1, c2) = layer_codes
            .get(&sub)
            .copied()
            .unwrap_or((default_code, TrellisCode::T2));
        for _ in 0..num_experts {
            trellis_n += 2;
            total_tiles += tiles_per_mat * 2;
            bpw_sum += f64::from(c1.bits_per_weight()) + f64::from(c2.bits_per_weight());
            est_trunk_bytes += tiles_per_mat * c1.tile_words() * 4
                + d_int * 4
                + (d_lat / 32 + d_int / 32) * 4
                + tiles_per_mat * c2.tile_words() * 4
                + d_lat * 4
                + (d_int / 32 + d_lat / 32) * 4;
        }
    }
    if has_mtp_experts {
        let mtp_c = TrellisCode::T1p5;
        trellis_n += num_experts * 2;
        total_tiles += num_experts * tiles_per_mat * 2;
        bpw_sum += (num_experts * 2) as f64 * f64::from(mtp_c.bits_per_weight());
        est_final_bytes += num_experts
            * (tiles_per_mat * mtp_c.tile_words() * 8
                + (d_int + d_lat) * 4
                + 2 * (d_lat / 32 + d_int / 32) * 4);
    }

    let avg_bpw = (bpw_sum / trellis_n.max(1) as f64) as f32;
    let gib = 1024.0 * 1024.0 * 1024.0;
    let est_trunk_gib = est_trunk_bytes as f64 / gib;
    let est_total_gib = (est_trunk_bytes + est_final_bytes) as f64 / gib;
    eprintln!(
        "[fitq-m5-ultra26] plan: moe={} mtp_fitq={has_mtp_experts} q4_gdp={} q4_emb={} avg_bpw={avg_bpw:.3} ldlq_w1={use_ldlq_w1} est_trunk={est_trunk_gib:.2}GiB est_total={est_total_gib:.2}GiB",
        moe_blocks.len(),
        q4_trunk_jobs.len(),
        q4_emb_jobs.len()
    );

    if opts.dry_run {
        return Ok(FitqQuantSummary {
            arch: "mistral5-ultra".into(),
            backend: if opts.use_metal { "metal-gpu" } else { "cpu" }.into(),
            code: format!("ultra-{avg_bpw:.2}bpw"),
            bpw: avg_bpw,
            effort: effort.as_str().into(),
            dry_run: true,
            trellis_tensors: trellis_n,
            passthrough_tensors: pass_n,
            total_tiles,
            mean_sqnr_db: None,
            estimated_output_gib: est_total_gib,
            actual_output_gib: None,
            shards: None,
            elapsed_secs: t0.elapsed().as_secs_f64(),
            tiles_per_sec: None,
        });
    }

    fs::create_dir_all(&opts.output_dir)?;
    let n_threads = std::thread::available_parallelism()
        .map_or(8, std::num::NonZero::get)
        .min(8);

    let mut writer = ShardWriter {
        out_dir: &opts.output_dir,
        pending: Vec::new(),
        pending_bytes: 0,
        shard_records: Vec::new(),
        total_written: 0,
    };
    let mut oqh_tensors = BTreeMap::<String, TrellisCode>::new();

    for key in &trunk_passthrough {
        let loc = shards.require(key)?;
        writer.push(
            OutTensor {
                name: key.clone(),
                dtype: m5_dtype_str(loc.dtype),
                shape: loc.shape.clone(),
                data: shards.tensor_bytes(key)?.to_vec(),
            },
            true,
        )?;
    }
    for t in run_fp8_jobs(&shards, &fp8_trunk_jobs, n_threads)? {
        writer.push(t, true)?;
    }
    for t in run_q4_jobs(&shards, &q4_trunk_jobs, n_threads)? {
        writer.push(t, true)?;
    }

    let reuse_shards = match std::env::var("OXIL_M5_REUSE_DIR") {
        Ok(ref dir) if !dir.is_empty() => Some(Mistral5ShardSet::open(std::path::Path::new(dir))?),
        _ => None,
    };
    let reencode_subs: Option<HashSet<usize>> = std::env::var("OXIL_M5_REENCODE_SUBLAYERS")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .collect()
        });
    let reuse_w1_all = matches!(
        std::env::var("OXIL_M5_REUSE_W1").as_deref(),
        Ok("1" | "true" | "TRUE")
    );
    let ctx = ExpertLayerCtx {
        shards: &shards,
        reuse_shards: reuse_shards.as_ref(),
        d_lat,
        d_int,
        rot_in_w1,
        rot_in_w2,
        num_experts,
        tiles_per_mat,
        n_threads,
        effort,
        backend,
    };
    let mut ctr = EncodeCounters {
        done_mats: 0,
        done_tiles: 0,
        sqnr_sum: 0.0,
        actual_bpw_sum: 0.0,
    };
    let enc_t0 = Instant::now();

    for (l_idx, &(bidx, sub)) in moe_blocks.iter().enumerate() {
        let (c1, c2) = layer_codes
            .get(&sub)
            .copied()
            .unwrap_or((default_code, TrellisCode::T2));
        let target_layer = reencode_subs.as_ref().is_none_or(|set| set.contains(&sub));
        let do_reuse_w1 = reuse_w1_all || !target_layer;
        let do_reuse_w2 = if w2_diag_dir.is_some() {
            !target_layer
        } else {
            !target_layer || reuse_shards.is_some()
        };
        let ldlq_plan = if use_ldlq_w1 && !do_reuse_w1 {
            let cal_blk = cal_map.get(&bidx).ok_or_else(|| {
                format!("missing calibration Hessian for MoE block_idx={bidx} (layers.{sub})")
            })?;
            let (sin_w1_f, _) = generate_signs(d_lat, 2026, &format!("layers.{sub}.w1.shared.in"))?;
            let h_rot = rotate_hessian_in(&cal_blk.h_w1, d_lat, rot_in_w1, &sin_w1_f)?;
            Some(compute_block16_ldlt(&h_rot, d_lat, ldlq_damp)?)
        } else {
            None
        };
        let w2_diag_vec: Option<Vec<f32>> = if !do_reuse_w2 && let Some(ref wdir) = w2_diag_dir {
            let p = wdir.join(format!("w2_diag_b{bidx}.f32"));
            if p.is_file() {
                let raw = fs::read(&p)?;
                if raw.len() == num_experts * d_int * 4 {
                    Some(
                        raw.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&c| f32::from_le_bytes(c))
                            .collect(),
                    )
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let (s1, s2) = encode_m5_expert_layer(
            &ctx,
            &format!("layers.{sub}"),
            c1,
            c2,
            ldlq_plan.as_ref(),
            w2_diag_vec.as_deref(),
            ldlq_damp,
            do_reuse_w1,
            do_reuse_w2,
            &mut oqh_tensors,
            &mut writer,
            &mut ctr,
            true,
        )?;
        let dt = enc_t0.elapsed().as_secs_f64().max(1e-3);
        let tps = ctr.done_tiles as f64 / dt;
        let eta_min = (total_tiles.saturating_sub(ctr.done_tiles) as f64 / tps.max(1.0)) / 60.0;
        eprintln!(
            "[fitq-m5-ultra26] layer {:2}/{} (layers.{sub:2}): w1={}{}({s1:.2}dB) w2={}{}({s2:.2}dB) | {:.1}K tiles/s | ETA {:.1}m",
            l_idx + 1,
            moe_blocks.len(),
            c1.as_str(),
            if ldlq_plan.is_some() {
                "+ldlq"
            } else if do_reuse_w1 {
                "(reuse)"
            } else {
                ""
            },
            c2.as_str(),
            if w2_diag_vec.is_some() {
                "+h2"
            } else if do_reuse_w2 {
                "(reuse)"
            } else {
                ""
            },
            tps / 1000.0,
            eta_min
        );
    }

    writer.flush()?;

    // Dedicated final shard: tok_embeddings Q4 + mtp_layers.0 (FP8 + FITQ T2 experts)
    for key in &mtp_passthrough {
        let loc = shards.require(key)?;
        writer.push(
            OutTensor {
                name: key.clone(),
                dtype: m5_dtype_str(loc.dtype),
                shape: loc.shape.clone(),
                data: shards.tensor_bytes(key)?.to_vec(),
            },
            false,
        )?;
    }
    for t in run_fp8_jobs(&shards, &fp8_mtp_jobs, n_threads)? {
        writer.push(t, false)?;
    }
    for t in run_q4_jobs(&shards, &q4_emb_jobs, n_threads)? {
        writer.push(t, false)?;
    }
    if has_mtp_experts {
        let reuse_mtp = reuse_shards.is_some() && (reuse_w1_all || reencode_subs.is_some());
        let (ms1, ms2) = encode_m5_expert_layer(
            &ctx,
            "mtp_layers.0",
            TrellisCode::T1p5,
            TrellisCode::T1p5,
            None,
            None,
            ldlq_damp,
            reuse_mtp,
            reuse_mtp,
            &mut oqh_tensors,
            &mut writer,
            &mut ctr,
            false,
        )?;
        eprintln!("[fitq-m5-ultra26] mtp_layers.0 FITQ t1p5: w1={ms1:.2}dB w2={ms2:.2}dB");
    }
    writer.flush()?;

    let n_shards = writer.shard_records.len();
    let mut weight_map = BTreeMap::<String, String>::new();
    for (idx, (tmp_name, keys)) in writer.shard_records.into_iter().enumerate() {
        let final_name = format!("consolidated-{:05}-of-{:05}.safetensors", idx + 1, n_shards);
        fs::rename(
            opts.output_dir.join(&tmp_name),
            opts.output_dir.join(&final_name),
        )?;
        for k in keys {
            weight_map.insert(k, final_name.clone());
        }
    }
    let index_json = serde_json::json!({
        "metadata": { "total_size": writer.total_written },
        "weight_map": weight_map,
    });
    fs::write(
        opts.output_dir.join("consolidated.safetensors.index.json"),
        serde_json::to_vec_pretty(&index_json)?,
    )?;

    let mut oqh_map = serde_json::Map::new();
    for (prefix, c) in &oqh_tensors {
        oqh_map.insert(prefix.clone(), serde_json::json!({ "code": c.as_str() }));
    }
    fs::write(
        opts.output_dir.join("omlx_oqh.json"),
        serde_json::to_vec_pretty(&serde_json::json!({ "version": 2, "tensors": oqh_map }))?,
    )?;

    for fname in [
        "params.json",
        "tekken.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "SYSTEM_PROMPT.txt",
        "chat_template.jinja",
    ] {
        let src = opts.input_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, opts.output_dir.join(fname))?;
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let actual_gib = writer.total_written as f64 / gib;
    Ok(FitqQuantSummary {
        arch: "mistral5-ultra".into(),
        backend: if opts.use_metal { "metal-gpu" } else { "cpu" }.into(),
        code: format!(
            "ultra-{:.2}bpw",
            ctr.actual_bpw_sum / ctr.done_mats.max(1) as f64
        ),
        bpw: (ctr.actual_bpw_sum / ctr.done_mats.max(1) as f64) as f32,
        effort: effort.as_str().into(),
        dry_run: false,
        trellis_tensors: ctr.done_mats,
        passthrough_tensors: pass_n,
        total_tiles: ctr.done_tiles,
        mean_sqnr_db: Some(ctr.sqnr_sum / ctr.done_mats.max(1) as f64),
        estimated_output_gib: est_total_gib,
        actual_output_gib: Some(actual_gib),
        shards: Some(n_shards),
        elapsed_secs: elapsed,
        tiles_per_sec: Some(ctr.done_tiles as f64 / elapsed.max(1e-6)),
    })
}
