//! Production Metal-4-accelerated FITQ v1.0 / `oQh` v2 pack builder for Mistral 5 (`NemoChonk`).
//!
//! Combines:
//! - Exact trunk/MTP shard separation (`tok_embeddings` + `mtp_layers.0` MXFP4 in a dedicated final
//!   shard -> zero 128 MiB window overlap with trunk -> single Metal 4 CB on 48 GB Macs!),
//! - Vision ViT stripping (`-3.11 GiB`) and FP8 E4M3 + UE8M0 packing on `qscale_weight` + GDP
//!   projections + `lm_head` (`-2.85 GiB`, `KL < 1e-4`),
//! - Shared per-layer `w1_isign` (automatically activates 10x faster `shared_w1_isign` Metal 4 kernel),
//! - Optional QTIP Block-16 LDLQ Hessian compensation on `w1` (when empirically validated by `fitq-probe`),
//! - Sensitivity-driven per-layer `(w1_code, w2_code)` mixed precision (`M5FitqProfile`),
//! - 8-thread CPU prep/polish + mega-batched Metal GPU trellis encoding (`B = 32..64`).

use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::fs;
use std::time::Instant;

use oxil_models::fitq::{
    FitqEffort, FitqTileBackend, TrellisCode, compute_block16_ldlt, encode_batch_packed_ldlq,
    encode_batch_packed_matrices, generate_signs, rotate_hessian_in,
};
use oxil_models::mistral5::{M5DType, Mistral5Config, Mistral5FfnKind, Mistral5ShardSet};

use crate::fitq_probe::{M5CalBlock, M5FitqProfile, load_m5_cal_dataset};
use crate::fitq_quant::{FitqQuantOpts, FitqQuantSummary};
use crate::fitq_shard_io::{
    OutTensor, choose_rot_in, decode_mxfp4_batch, flush_shard, is_vision_key, m5_dtype_str,
    pack_oqh_tensors,
};
use crate::mistral5_quant::{quantize_bf16_auto_fp8, quantize_bf16_qscale_to_fp8};

const MAX_SHARD_BYTES: usize = 12 * 1024 * 1024 * 1024;

/// Runs production Mistral 5 FITQ pack conversion (48 GB single-CB layout + optional LDLQ/profile).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]
pub fn run_mistral5_fitq_production(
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
        if prof.use_ldlq_w1 && cal_map.is_empty() && !opts.dry_run {
            return Err("profile requests use_ldlq_w1=true but --cal-file was not provided".into());
        }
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

    let mut all_keys: Vec<String> = shards.tensors.keys().cloned().collect();
    all_keys.sort();

    let mut fp8_trunk_jobs: Vec<(String, Option<String>, usize, usize)> = Vec::new();
    let mut fp8_mtp_jobs: Vec<(String, Option<String>, usize, usize)> = Vec::new();
    let mut trunk_passthrough: Vec<String> = Vec::new();
    let mut mtp_emb_passthrough: Vec<String> = Vec::new();
    let mut pass_n = 0usize;
    let mut est_trunk_bytes = 0usize;
    let mut est_final_bytes = 0usize;

    for key in &all_keys {
        if is_vision_key(key) || key.ends_with(".qscale_weight") {
            continue;
        }
        if key.starts_with("layers.") && key.contains(".experts.") {
            continue;
        }
        let is_mtp_or_emb = key.starts_with("mtp_") || key.contains("tok_embeddings");
        if let Some(prefix) = key.strip_suffix(".weight") {
            let ws_key = format!("{prefix}.weight_scale");
            let qs_key = format!("{prefix}.qscale_weight");
            if let Some(qs_loc) = shards.get(&qs_key) {
                let loc = shards.require(key)?;
                if loc.dtype == M5DType::Bf16
                    && qs_loc.dtype == M5DType::F32
                    && loc.shape.len() == 2
                    && loc.shape[1] % 32 == 0
                    && shards.get(&ws_key).is_none()
                {
                    let (r, c) = (loc.shape[0], loc.shape[1]);
                    let fp8_b = r * c + r * (c / 32);
                    if is_mtp_or_emb {
                        est_final_bytes += fp8_b;
                        fp8_mtp_jobs.push((prefix.to_owned(), Some(qs_key), r, c));
                    } else {
                        est_trunk_bytes += fp8_b;
                        fp8_trunk_jobs.push((prefix.to_owned(), Some(qs_key), r, c));
                    }
                    pass_n += 1;
                    continue;
                }
            }
            let is_gdp_proj = key.starts_with("layers.")
                && (key.ends_with(".attention.wq.weight")
                    || key.ends_with(".attention.wk.weight")
                    || key.ends_with(".attention.wv.weight")
                    || key.ends_with(".attention.wo_gate.weight")
                    || key.ends_with(".attention.wo.weight"));
            if is_gdp_proj || key == "output.weight" {
                let loc = shards.require(key)?;
                if loc.dtype == M5DType::Bf16
                    && loc.shape.len() == 2
                    && loc.shape[1] % 32 == 0
                    && shards.get(&ws_key).is_none()
                {
                    let (r, c) = (loc.shape[0], loc.shape[1]);
                    est_trunk_bytes += r * c + r * (c / 32);
                    fp8_trunk_jobs.push((prefix.to_owned(), None, r, c));
                    pass_n += 1;
                    continue;
                }
            }
        }
        let b_len = shards.require(key)?.byte_len;
        if is_mtp_or_emb {
            est_final_bytes += b_len;
            mtp_emb_passthrough.push(key.clone());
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
    let d_lat = cfg.moe_latent_dim;
    let d_int = cfg.moe_expert_hidden_dim;
    let rot_in_w1 = choose_rot_in(d_lat);
    let rot_in_w2 = choose_rot_in(d_int);
    let num_experts = cfg.moe_num_experts;
    let tiles_per_mat = (d_int / 16) * (d_lat / 16);

    let mut trellis_n = 0usize;
    let mut total_tiles = 0usize;
    let mut bpw_sum = 0.0_f64;
    for &(_bidx, sub) in &moe_blocks {
        let (c1, c2) = layer_codes
            .get(&sub)
            .copied()
            .unwrap_or((default_code, default_code));
        for _ in 0..num_experts {
            if opts.max_tensors.is_none_or(|cap| trellis_n < cap) {
                trellis_n += 1;
                total_tiles += tiles_per_mat;
                bpw_sum += f64::from(c1.bits_per_weight());
                est_trunk_bytes +=
                    tiles_per_mat * c1.tile_words() * 4 + d_int * 4 + (d_lat / 32 + d_int / 32) * 4;
            }
            if opts.max_tensors.is_none_or(|cap| trellis_n < cap) {
                trellis_n += 1;
                total_tiles += tiles_per_mat;
                bpw_sum += f64::from(c2.bits_per_weight());
                est_trunk_bytes +=
                    tiles_per_mat * c2.tile_words() * 4 + d_lat * 4 + (d_int / 32 + d_lat / 32) * 4;
            }
        }
    }
    let avg_bpw = if trellis_n > 0 {
        (bpw_sum / trellis_n as f64) as f32
    } else {
        default_code.bits_per_weight()
    };
    let est_total_gib = (est_trunk_bytes + est_final_bytes) as f64 / (1024.0 * 1024.0 * 1024.0);
    let est_trunk_gib = est_trunk_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "[fitq-m5] plan: moe_layers={} trellis_mats={} tiles={} avg_bpw={avg_bpw:.3} use_ldlq_w1={use_ldlq_w1} est_trunk={est_trunk_gib:.2}GiB est_total={est_total_gib:.2}GiB",
        moe_blocks.len(),
        trellis_n,
        total_tiles
    );

    if opts.dry_run {
        return Ok(FitqQuantSummary {
            arch: "mistral5".into(),
            backend: if opts.use_metal {
                "metal-gpu".into()
            } else {
                "cpu".into()
            },
            code: if profile.is_some() {
                format!("mixed-{avg_bpw:.2}bpw")
            } else {
                default_code.as_str().into()
            },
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

    if let Some(cap) = opts.max_tensors {
        eprintln!(
            "[fitq-m5] WARNING: --max-tensors={cap} produces a PARTIAL smoke-test checkpoint (un-encoded experts omitted)"
        );
    }

    fs::create_dir_all(&opts.output_dir)?;
    let n_threads = std::thread::available_parallelism()
        .map_or(8, std::num::NonZero::get)
        .min(8);

    let mut shard_records: Vec<(String, Vec<String>)> = Vec::new();
    let mut pending: Vec<OutTensor> = Vec::new();
    let mut pending_bytes = 0usize;
    let mut total_written = 0usize;
    let mut oqh_tensors = BTreeMap::<String, TrellisCode>::new();

    let push_tensor = |t: OutTensor,
                       pending: &mut Vec<OutTensor>,
                       pending_bytes: &mut usize,
                       shard_records: &mut Vec<(String, Vec<String>)>,
                       total_written: &mut usize|
     -> Result<(), Box<dyn Error>> {
        *pending_bytes += t.data.len();
        pending.push(t);
        if *pending_bytes >= MAX_SHARD_BYTES {
            *total_written += flush_shard(
                &opts.output_dir,
                shard_records.len() + 1,
                shard_records,
                pending,
            )?;
            *pending_bytes = 0;
        }
        Ok(())
    };

    // 1. Trunk passthrough tensors
    for key in &trunk_passthrough {
        let loc = shards.require(key)?;
        let bytes = shards.tensor_bytes(key)?;
        push_tensor(
            OutTensor {
                name: key.clone(),
                dtype: m5_dtype_str(loc.dtype),
                shape: loc.shape.clone(),
                data: bytes.to_vec(),
            },
            &mut pending,
            &mut pending_bytes,
            &mut shard_records,
            &mut total_written,
        )?;
    }

    // 2. Pack trunk FP8 E4M3 + UE8M0 linears in parallel (propagating all errors!)
    let shards_ref = &shards;
    let run_fp8 = |jobs: &[(String, Option<String>, usize, usize)]|
     -> Result<Vec<Vec<OutTensor>>, Box<dyn Error>> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        std::thread::scope(|scope| {
            let chunk_sz = jobs.len().div_ceil(n_threads.max(1));
            let handles: Vec<_> = jobs
                .chunks(chunk_sz.max(1))
                .map(|chunk| {
                    scope.spawn(move || -> Result<Vec<OutTensor>, String> {
                        let mut local = Vec::with_capacity(chunk.len() * 2);
                        for (prefix, qs_opt, rows, cols) in chunk {
                            let w_key = format!("{prefix}.weight");
                            let wb = shards_ref.tensor_bytes(&w_key).map_err(|e| e.to_string())?;
                            let (qw, qs) = match qs_opt {
                                Some(qs_key) => {
                                    let sb = shards_ref.tensor_bytes(qs_key).map_err(|e| e.to_string())?;
                                    quantize_bf16_qscale_to_fp8(wb, sb, *rows, *cols)
                                }
                                None => quantize_bf16_auto_fp8(wb, *rows, *cols),
                            };
                            local.push(OutTensor {
                                name: w_key,
                                dtype: "U8",
                                shape: vec![*rows, *cols],
                                data: qw,
                            });
                            local.push(OutTensor {
                                name: format!("{prefix}.weight_scale"),
                                dtype: "U8",
                                shape: vec![*rows, *cols / 32],
                                data: qs,
                            });
                        }
                        Ok(local)
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                out.push(h.join().map_err(|_| "fp8 worker panicked")??);
            }
            Ok(out)
        })
    };
    for batch in run_fp8(&fp8_trunk_jobs)? {
        for t in batch {
            push_tensor(
                t,
                &mut pending,
                &mut pending_bytes,
                &mut shard_records,
                &mut total_written,
            )?;
        }
    }

    // 3. Encode all 28 MoE layers (w1 shared-isign + optional Block-16 LDLQ, w2 mega-batched!)
    let mut done_mats = 0usize;
    let mut done_tiles = 0usize;
    let mut sqnr_sum = 0.0_f64;
    let mut actual_bpw_sum = 0.0_f64;
    let enc_t0 = Instant::now();

    for (l_idx, &(bidx, sub)) in moe_blocks.iter().enumerate() {
        let (c1, c2) = layer_codes
            .get(&sub)
            .copied()
            .unwrap_or((default_code, default_code));
        let (sin_w1_f, sin_w1_w) =
            generate_signs(d_lat, 2026, &format!("layers.{sub}.w1.shared.in"))?;
        let ldlq_plan = if use_ldlq_w1 {
            let cal_blk = cal_map.get(&bidx).ok_or_else(|| {
                format!("missing calibration Hessian for MoE block_idx={bidx} (layers.{sub})")
            })?;
            let h_rot = rotate_hessian_in(&cal_blk.h_w1, d_lat, rot_in_w1, &sin_w1_f)?;
            Some(compute_block16_ldlt(&h_rot, d_lat, ldlq_damp)?)
        } else {
            None
        };

        let mut layer_w1_sqnr = 0.0_f64;
        let mut layer_w1_cnt = 0usize;
        let mut layer_w2_sqnr = 0.0_f64;
        let mut layer_w2_cnt = 0usize;

        // 3a. w1 (`4096 x 768`, rot_in = 256, shared w1_isign, batch 64 for LDLQ / 32 unweighted)
        let w1_batch = if ldlq_plan.is_some() {
            64usize
        } else {
            32usize
        };
        let mut e = 0usize;
        while e < num_experts {
            if opts.max_tensors.is_some_and(|cap| done_mats >= cap) {
                break;
            }
            let end = (e + w1_batch).min(num_experts).min(
                opts.max_tensors
                    .map_or(num_experts, |cap| e + cap.saturating_sub(done_mats)),
            );
            let cnt = end - e;
            let prefixes: Vec<String> = (e..end)
                .map(|ei| format!("layers.{sub}.experts.{ei}.w1"))
                .collect();
            let weights = decode_mxfp4_batch(shards_ref, &prefixes, d_int, d_lat, n_threads)?;
            let souts: Vec<Vec<u8>> = prefixes
                .iter()
                .map(|p| generate_signs(d_int, 2026, &format!("{p}.out")).map(|(f, _)| f))
                .collect::<Result<_, _>>()?;
            let w_refs: Vec<&[f32]> = weights.iter().map(Vec::as_slice).collect();
            let so_refs: Vec<&[u8]> = souts.iter().map(Vec::as_slice).collect();

            let encs = if let Some(ref plan) = ldlq_plan {
                encode_batch_packed_ldlq(
                    &w_refs, d_int, d_lat, c1, rot_in_w1, 128, &sin_w1_f, &so_refs, plan, effort,
                    backend, true,
                )?
            } else {
                let in_sig_refs = vec![sin_w1_f.as_slice(); cnt];
                encode_batch_packed_matrices(
                    &w_refs,
                    d_int,
                    d_lat,
                    c1,
                    rot_in_w1,
                    128,
                    &in_sig_refs,
                    &so_refs,
                    effort,
                    backend,
                )?
            };

            let packed_all: Vec<[OutTensor; 4]> = std::thread::scope(|sc| {
                let mut hs = Vec::new();
                let ch_sz = cnt.div_ceil(n_threads).max(1);
                for (p_ch, e_ch) in prefixes.chunks(ch_sz).zip(encs.chunks(ch_sz)) {
                    let isign_w = &sin_w1_w;
                    hs.push(sc.spawn(move || -> Result<Vec<[OutTensor; 4]>, String> {
                        let mut out = Vec::with_capacity(p_ch.len());
                        for (p, enc) in p_ch.iter().zip(e_ch.iter()) {
                            out.push(
                                pack_oqh_tensors(p, c1, d_int, d_lat, rot_in_w1, isign_w, enc)
                                    .map_err(|e| e.to_string())?,
                            );
                        }
                        Ok(out)
                    }));
                }
                let mut all = Vec::with_capacity(cnt);
                for h in hs {
                    all.extend(h.join().map_err(|_| "pack panic")??);
                }
                Ok::<_, Box<dyn Error>>(all)
            })?;

            for ((p, enc), arr) in prefixes.iter().zip(encs.iter()).zip(packed_all) {
                sqnr_sum += enc.sqnr_db;
                actual_bpw_sum += f64::from(c1.bits_per_weight());
                layer_w1_sqnr += enc.sqnr_db;
                layer_w1_cnt += 1;
                done_mats += 1;
                done_tiles += tiles_per_mat;
                oqh_tensors.insert(p.clone(), c1);
                for t in arr {
                    push_tensor(
                        t,
                        &mut pending,
                        &mut pending_bytes,
                        &mut shard_records,
                        &mut total_written,
                    )?;
                }
            }
            e = end;
        }

        // 3b. w2 (`768 x 4096`, rot_in = 4096, mega-batched B = 32 unweighted with FP32 LS polish)
        let mut e2 = 0usize;
        while e2 < num_experts {
            if opts.max_tensors.is_some_and(|cap| done_mats >= cap) {
                break;
            }
            let end = (e2 + 32).min(num_experts).min(
                opts.max_tensors
                    .map_or(num_experts, |cap| e2 + cap.saturating_sub(done_mats)),
            );
            let cnt = end - e2;
            let prefixes: Vec<String> = (e2..end)
                .map(|ei| format!("layers.{sub}.experts.{ei}.w2"))
                .collect();
            let weights = decode_mxfp4_batch(shards_ref, &prefixes, d_lat, d_int, n_threads)?;
            let sins: Vec<(Vec<u8>, Vec<u32>)> = prefixes
                .iter()
                .map(|p| generate_signs(d_int, 2026, &format!("{p}.in")))
                .collect::<Result<_, _>>()?;
            let souts: Vec<Vec<u8>> = prefixes
                .iter()
                .map(|p| generate_signs(d_lat, 2026, &format!("{p}.out")).map(|(f, _)| f))
                .collect::<Result<_, _>>()?;
            let w_refs: Vec<&[f32]> = weights.iter().map(Vec::as_slice).collect();
            let in_sig_refs: Vec<&[u8]> = sins.iter().map(|(f, _)| f.as_slice()).collect();
            let out_sig_refs: Vec<&[u8]> = souts.iter().map(Vec::as_slice).collect();

            let encs = encode_batch_packed_matrices(
                &w_refs,
                d_lat,
                d_int,
                c2,
                rot_in_w2,
                128,
                &in_sig_refs,
                &out_sig_refs,
                effort,
                backend,
            )?;

            let packed_all: Vec<[OutTensor; 4]> = std::thread::scope(|sc| {
                let mut hs = Vec::new();
                let ch_sz = cnt.div_ceil(n_threads).max(1);
                for ((p_ch, e_ch), si_ch) in prefixes
                    .chunks(ch_sz)
                    .zip(encs.chunks(ch_sz))
                    .zip(sins.chunks(ch_sz))
                {
                    hs.push(sc.spawn(move || -> Result<Vec<[OutTensor; 4]>, String> {
                        let mut out = Vec::with_capacity(p_ch.len());
                        for ((p, enc), (_, iw)) in p_ch.iter().zip(e_ch.iter()).zip(si_ch.iter()) {
                            out.push(
                                pack_oqh_tensors(p, c2, d_lat, d_int, rot_in_w2, iw, enc)
                                    .map_err(|e| e.to_string())?,
                            );
                        }
                        Ok(out)
                    }));
                }
                let mut all = Vec::with_capacity(cnt);
                for h in hs {
                    all.extend(h.join().map_err(|_| "pack panic")??);
                }
                Ok::<_, Box<dyn Error>>(all)
            })?;

            for ((p, enc), arr) in prefixes.iter().zip(encs.iter()).zip(packed_all) {
                sqnr_sum += enc.sqnr_db;
                actual_bpw_sum += f64::from(c2.bits_per_weight());
                layer_w2_sqnr += enc.sqnr_db;
                layer_w2_cnt += 1;
                done_mats += 1;
                done_tiles += tiles_per_mat;
                oqh_tensors.insert(p.clone(), c2);
                for t in arr {
                    push_tensor(
                        t,
                        &mut pending,
                        &mut pending_bytes,
                        &mut shard_records,
                        &mut total_written,
                    )?;
                }
            }
            e2 = end;
        }

        let dt = enc_t0.elapsed().as_secs_f64().max(1e-3);
        let tps = done_tiles as f64 / dt;
        let rem_tiles = total_tiles.saturating_sub(done_tiles);
        let eta_min = (rem_tiles as f64 / tps.max(1.0)) / 60.0;
        eprintln!(
            "[fitq-m5] layer {:2}/{} (layers.{sub:2}): w1={}{}({:.2}dB) w2={}({:.2}dB) | {:.1}K tiles/s | ETA {:.1}m",
            l_idx + 1,
            moe_blocks.len(),
            c1.as_str(),
            if ldlq_plan.is_some() { "+ldlq" } else { "" },
            layer_w1_sqnr / layer_w1_cnt.max(1) as f64,
            c2.as_str(),
            layer_w2_sqnr / layer_w2_cnt.max(1) as f64,
            tps / 1000.0,
            eta_min,
        );
    }

    // Flush end of trunk shards BEFORE writing dedicated MTP + tok_embeddings shard!
    if !pending.is_empty() {
        total_written += flush_shard(
            &opts.output_dir,
            shard_records.len() + 1,
            &mut shard_records,
            &mut pending,
        )?;
        pending_bytes = 0;
    }

    // 4. Dedicated final shard: `tok_embeddings` + `mtp_layers.0` (MXFP4 + FP8) -> 0 overlap with trunk!
    for key in &mtp_emb_passthrough {
        let loc = shards.require(key)?;
        let bytes = shards.tensor_bytes(key)?;
        pending.push(OutTensor {
            name: key.clone(),
            dtype: m5_dtype_str(loc.dtype),
            shape: loc.shape.clone(),
            data: bytes.to_vec(),
        });
    }
    for batch in run_fp8(&fp8_mtp_jobs)? {
        for t in batch {
            pending.push(t);
        }
    }
    if !pending.is_empty() {
        total_written += flush_shard(
            &opts.output_dir,
            shard_records.len() + 1,
            &mut shard_records,
            &mut pending,
        )?;
    }
    let _ = pending_bytes;
    let actual_avg_bpw = if done_mats > 0 {
        (actual_bpw_sum / done_mats as f64) as f32
    } else {
        avg_bpw
    };

    // 5. Rename shards to `consolidated-0000i-of-0000N.safetensors` + write index + metadata
    let n_shards = shard_records.len();
    let mut weight_map = BTreeMap::<String, String>::new();
    for (idx, (tmp_name, names)) in shard_records.into_iter().enumerate() {
        let final_name = format!("consolidated-{:05}-of-{:05}.safetensors", idx + 1, n_shards);
        fs::rename(
            opts.output_dir.join(&tmp_name),
            opts.output_dir.join(&final_name),
        )?;
        for name in names {
            weight_map.insert(name, final_name.clone());
        }
    }
    let idx_json = serde_json::json!({
        "metadata": { "total_size": total_written },
        "weight_map": weight_map,
    });
    fs::write(
        opts.output_dir.join("consolidated.safetensors.index.json"),
        serde_json::to_string_pretty(&idx_json)?,
    )?;

    let mut oqh_map = serde_json::Map::new();
    for (prefix, code) in &oqh_tensors {
        oqh_map.insert(prefix.clone(), serde_json::json!({ "code": code.as_str() }));
    }
    fs::write(
        opts.output_dir.join("omlx_oqh.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "version": 2,
            "tensors": oqh_map,
        }))?,
    )?;

    for f in ["tekken.json", "LICENSE.md", "LICENSE"] {
        let src = opts.input_dir.join(f);
        if src.is_file() {
            fs::copy(&src, opts.output_dir.join(f))?;
        }
    }
    let mut params: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(opts.input_dir.join("params.json"))?)?;
    if let Some(obj) = params.as_object_mut() {
        obj.insert(
            "oxil_quant".to_owned(),
            serde_json::json!({
                "experts_format": "fitq_oqh_v2",
                "avg_expert_bpw": actual_avg_bpw,
                "shared_w1_isign": true,
                "ldlq_w1": use_ldlq_w1,
                "ldlq_damp": ldlq_damp,
                "trunk_fp8_packed": true,
                "vision_stripped": true,
                "mtp_precision": "mxfp4",
                "partial_max_tensors": opts.max_tensors
            }),
        );
    }
    fs::write(
        opts.output_dir.join("params.json"),
        serde_json::to_string_pretty(&params)?,
    )?;

    let elapsed = t0.elapsed().as_secs_f64();
    Ok(FitqQuantSummary {
        arch: "mistral5".into(),
        backend: if opts.use_metal {
            "metal-gpu".into()
        } else {
            "cpu".into()
        },
        code: if profile.is_some() {
            format!("mixed-{actual_avg_bpw:.2}bpw")
        } else {
            default_code.as_str().into()
        },
        bpw: actual_avg_bpw,
        effort: effort.as_str().into(),
        dry_run: false,
        trellis_tensors: done_mats,
        passthrough_tensors: pass_n,
        total_tiles: done_tiles,
        mean_sqnr_db: (done_mats > 0).then_some(sqnr_sum / done_mats as f64),
        estimated_output_gib: est_total_gib,
        actual_output_gib: Some(total_written as f64 / (1024.0 * 1024.0 * 1024.0)),
        shards: Some(n_shards),
        elapsed_secs: elapsed,
        tiles_per_sec: (elapsed > 0.0).then_some(done_tiles as f64 / elapsed),
    })
}
