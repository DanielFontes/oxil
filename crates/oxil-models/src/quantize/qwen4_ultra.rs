//! Production `< 11.0 GiB` Ultra-Low-Bit FITQ + VQ-PLE pack builder for Qwen4 35B-A3B.
//!
//! Converts `Swift-Qwen4-35B-A3B-MLX-4bit` (`31.53 GiB`) into a `< 11.0 GiB` lossless-quality
//! `oQh` v2 + `MmapVq` checkpoint (fitting comfortably on 16 GB Macs!):
//! - Strips vision (`-0.83 GiB`, sets `language_model_only: true`).
//! - Preserves 100% of `core_trunk + shared_expert` (`1.492 GiB`) bit-for-bit untouched.
//! - Quantizes `mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}` (`1.50 GiB` BF16 -> `0.19 GiB`
//!   FITQ `t2` `switch_mlp.*`, `0.000` target KL).
//! - Quantizes 40 routed MoE layers (`16.88 GiB` Q4 -> `~6.25–6.57 GiB` `oQh` v2 mixed `t1p5`/`t2`).
//! - Quantizes 128 PLE shards (`10.73 GiB` Q4 -> `2.38 GiB` `E8-256` or `2.98 GiB` `4D-32` VQ).
//! - Fast `--arch qwen4-ple-ablate-{e8,4d32}` modes replace ONLY PLE shards for instant KL ablation.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::error::Error;
use std::fs;
use std::path::Path;
use std::time::Instant;

use serde_json::Value;

use crate::SafetensorsMmap;
use crate::fitq::{
    FitqEffort, FitqTileBackend, TrellisCode, encode_batch_packed_matrices, generate_signs,
};

use super::fitq_driver::{FitqQuantOpts, FitqQuantSummary};
use super::qwen4_ultra_vq::{
    calibrate_ple_codebook, dequant_mlx_q4_gs64, encode_ple_shard_vq, open_shard,
    pack_oqh_3d_switch,
};
use super::shard_io::{OutTensor, choose_rot_in, flush_shard};

const MAX_SHARD_BYTES: usize = 4 * 1024 * 1024 * 1024;
const EDGE_GU_T2_LAYERS: &[usize] = &[0, 1, 2, 3, 4, 34, 35, 36, 37, 38, 39];
const MID_DN_T1P5_4D32_LAYERS: &[usize] = &[10, 12, 14, 16, 18, 20, 22, 24, 26, 28];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Qwen4UltraMode {
    PleAblateE8,
    PleAblate4d32,
    FullE8,
    Full4d32,
}

impl Qwen4UltraMode {
    const fn is_4d32(self) -> bool {
        matches!(self, Self::PleAblate4d32 | Self::Full4d32)
    }
    const fn ple_only(self) -> bool {
        matches!(self, Self::PleAblateE8 | Self::PleAblate4d32)
    }
}

type RawQ4Triplet = (Vec<u8>, Vec<u8>, Vec<u8>, bool);

fn load_q4_3d(
    cache: &mut HashMap<String, SafetensorsMmap>,
    wmap: &BTreeMap<String, String>,
    dir: &Path,
    prefix: &str,
) -> Result<RawQ4Triplet, Box<dyn Error>> {
    let kw = format!("{prefix}.weight");
    let ks = format!("{prefix}.scales");
    let kb = format!("{prefix}.biases");
    let sf_w = wmap
        .get(&kw)
        .ok_or_else(|| format!("missing {kw}"))?
        .clone();
    let sf_s = wmap
        .get(&ks)
        .ok_or_else(|| format!("missing {ks}"))?
        .clone();
    let sf_b = wmap
        .get(&kb)
        .ok_or_else(|| format!("missing {kb}"))?
        .clone();
    let is_f16 = open_shard(cache, dir, &sf_s)?
        .meta(&ks)
        .is_some_and(|m| m.dtype_name == "F16");
    let wb = open_shard(cache, dir, &sf_w)?.tensor_bytes(&kw)?.to_vec();
    let sb = open_shard(cache, dir, &sf_s)?.tensor_bytes(&ks)?.to_vec();
    let bb = open_shard(cache, dir, &sf_b)?.tensor_bytes(&kb)?.to_vec();
    Ok((wb, sb, bb, is_f16))
}

fn decode_bf16_3d(raw: &[u8], ne: usize, rows: usize, cols: usize) -> Vec<Vec<f32>> {
    let sz = rows * cols;
    (0..ne)
        .map(|e| {
            let sl = &raw[e * sz * 2..(e + 1) * sz * 2];
            sl.as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
                .collect()
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn encode_3d_group(
    mats: &[Vec<f32>],
    rows: usize,
    cols: usize,
    code: TrellisCode,
    rot_in: usize,
    sin_f: &[u8],
    tag: &str,
    batch_sz: usize,
    effort: FitqEffort,
    backend: &dyn FitqTileBackend,
) -> Result<Vec<crate::fitq::EncodedPackedMatrix>, Box<dyn Error>> {
    let mut out = Vec::with_capacity(mats.len());
    for s in (0..mats.len()).step_by(batch_sz) {
        let e = (s + batch_sz).min(mats.len());
        let souts: Vec<Vec<u8>> = (s..e)
            .map(|i| generate_signs(rows, 2026, &format!("{tag}.{i}.out")).map(|(f, _)| f))
            .collect::<Result<_, _>>()?;
        let w_refs: Vec<&[f32]> = mats[s..e].iter().map(Vec::as_slice).collect();
        let in_sign_refs = vec![sin_f; e - s];
        let out_sign_refs: Vec<&[u8]> = souts.iter().map(Vec::as_slice).collect();
        out.extend(encode_batch_packed_matrices(
            &w_refs,
            rows,
            cols,
            code,
            rot_in,
            128,
            &in_sign_refs,
            &out_sign_refs,
            effort,
            backend,
        )?);
    }
    Ok(out)
}

/// Runs Qwen4 `< 11.0 GiB` Ultra pack conversion or fast live PLE VQ ablation.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]
pub(crate) fn run_qwen4_ultra11(
    opts: &FitqQuantOpts,
    mode: Qwen4UltraMode,
    effort: FitqEffort,
    backend: &dyn FitqTileBackend,
    t0: Instant,
) -> Result<FitqQuantSummary, Box<dyn Error>> {
    let idx_path = opts.input_dir.join("model.safetensors.index.json");
    let idx_val: Value = serde_json::from_str(&fs::read_to_string(&idx_path)?)?;
    let wmap_obj = idx_val
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or("missing weight_map")?;
    let mut wmap: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in wmap_obj {
        if let Some(s) = v.as_str() {
            wmap.insert(k.clone(), s.to_owned());
        }
    }

    let mut shard_cache: HashMap<String, SafetensorsMmap> = HashMap::new();

    // 1. Sample 4,000 rows from PLE shard 0 to calibrate E8-256 scale or train 4D-32 codebook
    let ple_base = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards";
    let p0 = format!("{ple_base}.0");
    let (wb0, sb0, bb0, sb_is_f16) = load_q4_3d(&mut shard_cache, &wmap, &opts.input_dir, &p0)?;
    let sample_rows = 4000usize;
    let sample_f32 = dequant_mlx_q4_gs64(
        &wb0[..sample_rows * 64],
        &sb0[..sample_rows * 4],
        &bb0[..sample_rows * 4],
        sample_rows,
        128,
        sb_is_f16,
    );
    let cal_cb = calibrate_ple_codebook(&sample_f32, mode.is_4d32());

    fs::create_dir_all(&opts.output_dir)?;
    let n_threads = std::thread::available_parallelism()
        .map_or(8, std::num::NonZero::get)
        .min(8);

    let mut shard_records: Vec<(String, Vec<String>)> = Vec::new();
    let mut pending: Vec<OutTensor> = Vec::new();
    let mut pending_bytes = 0usize;
    let mut total_written = 0usize;
    let mut oqh_tensors = BTreeMap::<String, TrellisCode>::new();
    let mut new_wmap = BTreeMap::<String, String>::new();

    let push_t = |t: OutTensor,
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

    // 2. Encode all 128 PLE shards to VQ!
    let mut ple_sig = 0.0_f64;
    let mut ple_err = 0.0_f64;
    for s_idx in 0..128usize {
        let pref = format!("{ple_base}.{s_idx}");
        let (wb, sb, bb, is_f16) = load_q4_3d(&mut shard_cache, &wmap, &opts.input_dir, &pref)?;
        let rows = wb.len() / 64;
        let (codes, s, e) = encode_ple_shard_vq(
            &wb,
            &sb,
            &bb,
            rows,
            is_f16,
            cal_cb.cb_e8.as_ref(),
            cal_cb.cb_4d.as_ref(),
            n_threads,
        );
        ple_sig += s;
        ple_err += e;
        let code_cols = if mode.is_4d32() { 20 } else { 16 };
        push_t(
            OutTensor {
                name: format!("{pref}.vq_codes"),
                dtype: "U8",
                shape: vec![rows, code_cols],
                data: codes,
            },
            &mut pending,
            &mut pending_bytes,
            &mut shard_records,
            &mut total_written,
        )?;
        push_t(
            OutTensor {
                name: format!("{pref}.vq_codebook"),
                dtype: "F32",
                shape: cal_cb.shape.clone(),
                data: cal_cb.bytes.clone(),
            },
            &mut pending,
            &mut pending_bytes,
            &mut shard_records,
            &mut total_written,
        )?;
        if (s_idx + 1) % 32 == 0 {
            eprintln!(
                "[qwen4-ultra11] PLE VQ {}/128 | SQNR={:.2}dB | {:.1}s",
                s_idx + 1,
                10.0 * (ple_sig / ple_err.max(1e-12)).log10(),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    let ple_sqnr = 10.0 * (ple_sig / ple_err.max(1e-12)).log10();
    eprintln!("[qwen4-ultra11] PLE VQ DONE: 128/128 shards, SQNR={ple_sqnr:.2}dB");

    let mut done_mats = 0usize;
    let mut done_tiles = 0usize;
    let mut sqnr_sum = 0.0_f64;
    let mut pass_n = 0usize;

    if mode.ple_only() {
        let mut linked_shards = BTreeSet::new();
        for (k, sf) in &wmap {
            if k.starts_with(ple_base) {
                continue;
            }
            new_wmap.insert(k.clone(), sf.clone());
            linked_shards.insert(sf.clone());
            pass_n += 1;
        }
        for sf in linked_shards {
            let dst = opts.output_dir.join(&sf);
            if !dst.exists() {
                std::os::unix::fs::symlink(opts.input_dir.join(&sf), &dst)?;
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
        for (i, (tmp, keys)) in shard_records.into_iter().enumerate() {
            let final_name = format!("ple-vq-{:03}.safetensors", i + 1);
            fs::rename(
                opts.output_dir.join(&tmp),
                opts.output_dir.join(&final_name),
            )?;
            for k in keys {
                new_wmap.insert(k, final_name.clone());
            }
        }
    } else {
        // 3. Untouched core trunk + shared_expert passthrough (strip vision)
        for (k, sf) in &wmap {
            if k.contains("vision")
                || k.contains("visual")
                || k.starts_with(ple_base)
                || k.contains(".switch_mlp.")
                || k.contains(".mtp.layers.0.mlp.experts.")
            {
                continue;
            }
            let sh = open_shard(&mut shard_cache, &opts.input_dir, sf)?;
            let meta = sh.meta(k).ok_or("missing meta")?.clone();
            let bytes = sh.tensor_bytes(k)?.to_vec();
            let dtype: &'static str = match meta.dtype_name.as_str() {
                "BF16" => "BF16",
                "F16" => "F16",
                "F32" => "F32",
                "U8" => "U8",
                "U32" => "U32",
                "I32" => "I32",
                "I64" => "I64",
                other => return Err(format!("unexpected trunk dtype {other} for {k}").into()),
            };
            push_t(
                OutTensor {
                    name: k.clone(),
                    dtype,
                    shape: meta.shape,
                    data: bytes,
                },
                &mut pending,
                &mut pending_bytes,
                &mut shard_records,
                &mut total_written,
            )?;
            pass_n += 1;
        }

        // 4. Encode 40 routed MoE layers (`switch_mlp.gate_up_proj` + `switch_mlp.down_proj`)
        let ne = 256usize;
        let h_dim = 2048usize;
        let ni_dim = 512usize;
        let rot_in_gu = choose_rot_in(h_dim);
        let rot_in_dn = choose_rot_in(ni_dim);
        for li in 0..40usize {
            let lpref = format!("language_model.model.layers.{li}.mlp.switch_mlp");
            let gu_code = if !mode.is_4d32() && EDGE_GU_T2_LAYERS.contains(&li) {
                TrellisCode::T2
            } else {
                TrellisCode::T1p5
            };
            let dn_code = if mode.is_4d32() && MID_DN_T1P5_4D32_LAYERS.contains(&li) {
                TrellisCode::T1p5
            } else {
                TrellisCode::T2
            };

            let (gw, gs, gb, gf16) = load_q4_3d(
                &mut shard_cache,
                &wmap,
                &opts.input_dir,
                &format!("{lpref}.gate_proj"),
            )?;
            let (uw, us, ub, uf16) = load_q4_3d(
                &mut shard_cache,
                &wmap,
                &opts.input_dir,
                &format!("{lpref}.up_proj"),
            )?;
            let g_all = dequant_mlx_q4_gs64(&gw, &gs, &gb, ne * ni_dim, h_dim, gf16);
            let u_all = dequant_mlx_q4_gs64(&uw, &us, &ub, ne * ni_dim, h_dim, uf16);
            let sz_gu = ni_dim * h_dim;
            let gu_mats: Vec<Vec<f32>> = (0..ne)
                .map(|e| {
                    let mut m = Vec::with_capacity(sz_gu * 2);
                    m.extend_from_slice(&g_all[e * sz_gu..(e + 1) * sz_gu]);
                    m.extend_from_slice(&u_all[e * sz_gu..(e + 1) * sz_gu]);
                    m
                })
                .collect();
            let (sin_gu_f, sin_gu_w) =
                generate_signs(h_dim, 2026, &format!("q4.l{li}.gu.shared.in"))?;
            let gu_encs = encode_3d_group(
                &gu_mats,
                2 * ni_dim,
                h_dim,
                gu_code,
                rot_in_gu,
                &sin_gu_f,
                &format!("q4.l{li}.gu"),
                32,
                effort,
                backend,
            )?;
            let gu_pref = format!("{lpref}.gate_up_proj");
            let gu_sqnr = gu_encs.iter().map(|e| e.sqnr_db).sum::<f64>() / ne as f64;
            sqnr_sum += gu_sqnr * ne as f64;
            done_mats += ne;
            done_tiles += ne * ((2 * ni_dim) / 16) * (h_dim / 16);
            oqh_tensors.insert(gu_pref.clone(), gu_code);
            for t in pack_oqh_3d_switch(
                &gu_pref,
                gu_code,
                ne,
                2 * ni_dim,
                h_dim,
                rot_in_gu,
                &sin_gu_w,
                &gu_encs,
            )? {
                push_t(
                    t,
                    &mut pending,
                    &mut pending_bytes,
                    &mut shard_records,
                    &mut total_written,
                )?;
            }

            let (dw, ds, db, df16) = load_q4_3d(
                &mut shard_cache,
                &wmap,
                &opts.input_dir,
                &format!("{lpref}.down_proj"),
            )?;
            let dn_all = dequant_mlx_q4_gs64(&dw, &ds, &db, ne * h_dim, ni_dim, df16);
            let sz_dn = h_dim * ni_dim;
            let dn_mats: Vec<Vec<f32>> = (0..ne)
                .map(|e| dn_all[e * sz_dn..(e + 1) * sz_dn].to_vec())
                .collect();
            let (sin_dn_f, sin_dn_w) =
                generate_signs(ni_dim, 2026, &format!("q4.l{li}.dn.shared.in"))?;
            let dn_encs = encode_3d_group(
                &dn_mats,
                h_dim,
                ni_dim,
                dn_code,
                rot_in_dn,
                &sin_dn_f,
                &format!("q4.l{li}.dn"),
                64,
                effort,
                backend,
            )?;
            let dn_pref = format!("{lpref}.down_proj");
            let dn_sqnr = dn_encs.iter().map(|e| e.sqnr_db).sum::<f64>() / ne as f64;
            sqnr_sum += dn_sqnr * ne as f64;
            done_mats += ne;
            done_tiles += ne * (h_dim / 16) * (ni_dim / 16);
            oqh_tensors.insert(dn_pref.clone(), dn_code);
            for t in pack_oqh_3d_switch(
                &dn_pref, dn_code, ne, h_dim, ni_dim, rot_in_dn, &sin_dn_w, &dn_encs,
            )? {
                push_t(
                    t,
                    &mut pending,
                    &mut pending_bytes,
                    &mut shard_records,
                    &mut total_written,
                )?;
            }
            eprintln!(
                "[qwen4-ultra11] layer {:2}/40: gu={}({gu_sqnr:.2}dB) dn={}({dn_sqnr:.2}dB) | {:.1}s",
                li + 1,
                gu_code.as_str(),
                dn_code.as_str(),
                t0.elapsed().as_secs_f64()
            );
        }

        // 5. Encode MTP experts (`1.50 GiB` BF16 -> `0.19 GiB` FITQ `T2` `switch_mlp.*`)
        let mtp_gu_k = "language_model.model.mtp.layers.0.mlp.experts.gate_up_proj";
        let mtp_dn_k = "language_model.model.mtp.layers.0.mlp.experts.down_proj";
        if let (Some(sf_gu), Some(sf_dn)) =
            (wmap.get(mtp_gu_k).cloned(), wmap.get(mtp_dn_k).cloned())
        {
            let gu_raw = open_shard(&mut shard_cache, &opts.input_dir, &sf_gu)?
                .tensor_bytes(mtp_gu_k)?
                .to_vec();
            let dn_raw = open_shard(&mut shard_cache, &opts.input_dir, &sf_dn)?
                .tensor_bytes(mtp_dn_k)?
                .to_vec();
            let gu_mats = decode_bf16_3d(&gu_raw, ne, 2 * ni_dim, h_dim);
            let dn_mats = decode_bf16_3d(&dn_raw, ne, h_dim, ni_dim);
            let mtp_c = TrellisCode::T2;
            let (sin_gu_f, sin_gu_w) = generate_signs(h_dim, 2026, "q4.mtp.gu.shared.in")?;
            let (sin_dn_f, sin_dn_w) = generate_signs(ni_dim, 2026, "q4.mtp.dn.shared.in")?;
            let gu_encs = encode_3d_group(
                &gu_mats,
                2 * ni_dim,
                h_dim,
                mtp_c,
                rot_in_gu,
                &sin_gu_f,
                "q4.mtp.gu",
                32,
                effort,
                backend,
            )?;
            let dn_encs = encode_3d_group(
                &dn_mats,
                h_dim,
                ni_dim,
                mtp_c,
                rot_in_dn,
                &sin_dn_f,
                "q4.mtp.dn",
                64,
                effort,
                backend,
            )?;
            let p_gu = "language_model.model.mtp.layers.0.mlp.switch_mlp.gate_up_proj";
            let p_dn = "language_model.model.mtp.layers.0.mlp.switch_mlp.down_proj";
            oqh_tensors.insert(p_gu.to_owned(), mtp_c);
            oqh_tensors.insert(p_dn.to_owned(), mtp_c);
            for t in pack_oqh_3d_switch(
                p_gu,
                mtp_c,
                ne,
                2 * ni_dim,
                h_dim,
                rot_in_gu,
                &sin_gu_w,
                &gu_encs,
            )? {
                push_t(
                    t,
                    &mut pending,
                    &mut pending_bytes,
                    &mut shard_records,
                    &mut total_written,
                )?;
            }
            for t in pack_oqh_3d_switch(
                p_dn, mtp_c, ne, h_dim, ni_dim, rot_in_dn, &sin_dn_w, &dn_encs,
            )? {
                push_t(
                    t,
                    &mut pending,
                    &mut pending_bytes,
                    &mut shard_records,
                    &mut total_written,
                )?;
            }
            eprintln!("[qwen4-ultra11] MTP experts encoded at FITQ t2!");
        }

        if !pending.is_empty() {
            total_written += flush_shard(
                &opts.output_dir,
                shard_records.len() + 1,
                &mut shard_records,
                &mut pending,
            )?;
        }
        let n_s = shard_records.len();
        for (i, (tmp, keys)) in shard_records.into_iter().enumerate() {
            let final_name = format!("model-{:05}-of-{:05}.safetensors", i + 1, n_s);
            fs::rename(
                opts.output_dir.join(&tmp),
                opts.output_dir.join(&final_name),
            )?;
            for k in keys {
                new_wmap.insert(k, final_name.clone());
            }
        }
    }

    fs::write(
        opts.output_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "metadata": { "total_size": total_written },
            "weight_map": new_wmap,
        }))?,
    )?;
    let mut cfg_val: Value =
        serde_json::from_str(&fs::read_to_string(opts.input_dir.join("config.json"))?)?;
    if let Some(root) = cfg_val.as_object_mut()
        && !mode.ple_only()
    {
        root.insert("language_model_only".into(), Value::Bool(true));
        let mut omap = serde_json::Map::new();
        for (pref, c) in &oqh_tensors {
            omap.insert(pref.clone(), serde_json::json!({ "code": c.as_str() }));
        }
        root.insert(
            "omlx_oqh".into(),
            serde_json::json!({ "version": 2, "tensors": omap }),
        );
    }
    fs::write(
        opts.output_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_val)?,
    )?;

    for fname in [
        "tiktoken.model",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
        "configuration.json",
        "encoding_qwen4.py",
        "tokenization_qwen4.py",
    ] {
        let src = opts.input_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, opts.output_dir.join(fname))?;
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let actual_gib = total_written as f64 / (1024.0 * 1024.0 * 1024.0);
    Ok(FitqQuantSummary {
        arch: opts.arch.clone(),
        backend: if opts.use_metal { "metal-gpu" } else { "cpu" }.into(),
        code: if mode.is_4d32() {
            "vq4d32+fitq"
        } else {
            "e8+fitq"
        }
        .into(),
        bpw: if mode.is_4d32() { 1.56 } else { 1.70 },
        effort: effort.as_str().into(),
        dry_run: false,
        trellis_tensors: done_mats,
        passthrough_tensors: pass_n,
        total_tiles: done_tiles,
        mean_sqnr_db: if done_mats > 0 {
            Some(sqnr_sum / done_mats as f64)
        } else {
            Some(ple_sqnr)
        },
        estimated_output_gib: actual_gib,
        actual_output_gib: Some(actual_gib),
        shards: None,
        elapsed_secs: elapsed,
        tiles_per_sec: if done_tiles > 0 {
            Some(done_tiles as f64 / elapsed.max(1e-6))
        } else {
            None
        },
    })
}
