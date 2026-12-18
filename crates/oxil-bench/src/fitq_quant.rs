//! Turnkey Metal-GPU-accelerated FITQ v1.0 / `oQh` v2 offline quantizer CLI (`oxil-bench fitq-quant`).
//!
//! Supports two production architectures:
//! - `--arch mistral5`: converts Mistral 5 Nano (`28 x 512` MXFP4 routed experts) to `t2`/`t2p5`/`t3`
//!   `oQh` v2 trellis shards (`~28.3 GiB` at `t2`, `~33.5 GiB` at `t2p5`) while preserving `8x DSA`,
//!   `32x GDP`, `Wide Residual`, `shared_expert`, embeddings, `lm_head`, and `MTP depth=3` (`MXFP4`).
//! - `--arch qwen4`: converts standard HuggingFace `BF16`/`F16`/`F32` `Qwen4` checkpoints into
//!   `oQh` v2 trellis shards (`t2..t6`) with `"omlx_oqh"` v2 metadata injected into `config.json`,
//!   preserving norms, embeddings, `lm_head`, routers, `conv1d`, `mtp`, `vision`, and `ple`.

use std::collections::{BTreeMap, HashSet};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use oxil_models::SafetensorsMmap;
use oxil_models::fitq::{
    CpuTrellisBackend, FitqEffort, FitqTileBackend, MetalTrellisBackend, OqhV2ShardWriter,
    TrellisCode, encode_packed_matrix, f16_to_f32, generate_signs,
};
use oxil_models::mistral5::{M5DType, Mistral5ShardSet};
use serde::Serialize;

const FP4_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
const SHARD_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// CLI options for `oxil-bench fitq-quant`.
pub struct FitqQuantOpts {
    /// Target architecture: `"mistral5"` or `"qwen4"`.
    pub arch: String,
    /// Input checkpoint directory.
    pub input_dir: PathBuf,
    /// Output `oQh` v2 directory (ignored when `dry_run` is true).
    pub output_dir: PathBuf,
    /// FITQ trellis code (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`).
    pub code: String,
    /// Search effort (`fast`, `standard`, `high`).
    pub effort: String,
    /// Run on Apple Silicon Metal GPU (`MetalTrellisBackend`) when true, else CPU.
    pub use_metal: bool,
    /// Plan-only mode: computes exact tensor inventory, tile count, estimated output size, and ETA.
    pub dry_run: bool,
    /// Optional cap on number of trellis-quantized matrices (for fast end-to-end smoke validation).
    pub max_tensors: Option<usize>,
}

#[derive(Debug, Serialize)]
struct FitqQuantSummary {
    arch: String,
    backend: String,
    code: String,
    bpw: f32,
    effort: String,
    dry_run: bool,
    trellis_tensors: usize,
    passthrough_tensors: usize,
    total_tiles: usize,
    mean_sqnr_db: Option<f64>,
    estimated_output_gib: f64,
    actual_output_gib: Option<f64>,
    shards: Option<usize>,
    elapsed_secs: f64,
    tiles_per_sec: Option<f64>,
}

fn m5_dtype_str(dt: M5DType) -> &'static str {
    match dt {
        M5DType::Bf16 => "BF16",
        M5DType::F16 => "F16",
        M5DType::F32 => "F32",
        M5DType::U8 => "U8",
        M5DType::U32 => "U32",
        M5DType::F8E4M3 => "F8_E4M3",
    }
}

fn canonical_dtype(d: &str) -> Result<&'static str, Box<dyn Error>> {
    match d {
        "BOOL" => Ok("BOOL"),
        "U8" => Ok("U8"),
        "I8" => Ok("I8"),
        "F8_E4M3" => Ok("F8_E4M3"),
        "F8_E5M2" => Ok("F8_E5M2"),
        "U16" => Ok("U16"),
        "I16" => Ok("I16"),
        "F16" => Ok("F16"),
        "BF16" => Ok("BF16"),
        "U32" => Ok("U32"),
        "I32" => Ok("I32"),
        "F32" => Ok("F32"),
        "U64" => Ok("U64"),
        "I64" => Ok("I64"),
        "F64" => Ok("F64"),
        other => Err(format!("unsupported safetensors dtype {other:?}").into()),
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

fn decode_dense_to_f32(dtype: &str, raw: &[u8]) -> Result<Vec<f32>, Box<dyn Error>> {
    match dtype {
        "BF16" => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
            .collect()),
        "F16" => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
            .collect()),
        "F32" => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        other => Err(format!("cannot decode dense weights of dtype {other:?} to f32").into()),
    }
}

fn decode_mxfp4_pair(w_raw: &[u8], s_raw: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let n_blks = cols / 32;
    let row_b = cols / 2;
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        let wr = &w_raw[r * row_b..(r + 1) * row_b];
        let sr = &s_raw[r * n_blks..(r + 1) * n_blks];
        for b in 0..n_blks {
            let e = sr[b];
            let sc = if e == 0 {
                0.0
            } else {
                f32::from_bits(u32::from(e) << 23)
            };
            for i in 0..16 {
                let byte = wr[b * 16 + i];
                out[r * cols + b * 32 + i * 2] = FP4_LUT[(byte & 15) as usize] * sc;
                out[r * cols + b * 32 + i * 2 + 1] = FP4_LUT[(byte >> 4) as usize] * sc;
            }
        }
    }
    out
}

fn is_qwen4_trellis_candidate(name: &str, dtype: &str, shape: &[usize]) -> bool {
    if !matches!(dtype, "BF16" | "F16" | "F32") {
        return false;
    }
    let (rows, cols) = match *shape {
        [r, c] => (r, c),
        [e, r, c] if e > 0 => (r, c),
        _ => return false,
    };
    if rows == 0 || cols == 0 || !rows.is_multiple_of(128) || !cols.is_multiple_of(128) {
        return false;
    }
    let Some(stem) = name.strip_suffix(".weight") else {
        return false;
    };
    let excluded = [
        "embed_tokens",
        "lm_head",
        "visual",
        "mtp",
        "norm",
        "conv1d",
        "router",
        "per_layer_embed",
        "ple",
        "A_log",
        "dt_bias",
    ];
    !excluded.iter().any(|p| stem.contains(p))
}

fn is_mistral5_trunk_expert(name: &str) -> Option<&str> {
    let prefix = name.strip_suffix(".weight")?;
    if !prefix.starts_with("layers.") || !prefix.contains(".experts.") {
        return None;
    }
    if matches!(prefix.rsplit('.').next(), Some("w1" | "w2" | "w3")) {
        Some(prefix)
    } else {
        None
    }
}

fn copy_companion_files(src: &Path, dst: &Path, names: &[&str]) -> Result<(), Box<dyn Error>> {
    for &fname in names {
        let p = src.join(fname);
        if p.is_file() {
            fs::copy(&p, dst.join(fname))?;
        }
    }
    Ok(())
}

/// Runs `oxil-bench fitq-quant` for Mistral 5 or Qwen4 checkpoints.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_fitq_quant(opts: &FitqQuantOpts) -> Result<(), Box<dyn Error>> {
    let code = TrellisCode::from_str_name(&opts.code)
        .ok_or_else(|| format!("unknown FITQ code {:?} (expected t2..t6)", opts.code))?;
    let effort = match opts.effort.as_str() {
        "fast" | "0.5" => FitqEffort::Fast,
        "high" | "2" => FitqEffort::High,
        _ => FitqEffort::Standard,
    };
    let cpu = CpuTrellisBackend::default();
    let metal = MetalTrellisBackend;
    let backend: &dyn FitqTileBackend = if opts.use_metal { &metal } else { &cpu };
    let t0 = Instant::now();

    if opts.use_metal && !opts.dry_run {
        let warm_t = [[0.0_f32; 256]; 1];
        let warm_w = [[1.0_f32; 64]; 1];
        let mut warm_o = vec![0u32; code.tile_words()];
        backend.encode_tiles_batch(&warm_t, &warm_w, code, effort, &mut warm_o)?;
    }

    let summary = match opts.arch.as_str() {
        "mistral5" => run_mistral5_fitq(opts, code, effort, backend, t0)?,
        "qwen4" => run_qwen4_fitq(opts, code, effort, backend, t0)?,
        other => {
            return Err(
                format!("unsupported --arch {other:?} (expected mistral5 or qwen4)").into(),
            );
        }
    };
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn run_mistral5_fitq(
    opts: &FitqQuantOpts,
    code: TrellisCode,
    effort: FitqEffort,
    backend: &dyn FitqTileBackend,
    t0: Instant,
) -> Result<FitqQuantSummary, Box<dyn Error>> {
    let shards = Mistral5ShardSet::open(&opts.input_dir)?;
    let mut keys: Vec<String> = shards.tensors.keys().cloned().collect();
    keys.sort();

    let mut trellis_n = 0usize;
    let mut pass_n = 0usize;
    let mut total_tiles = 0usize;
    let mut est_bytes = 0usize;
    let mut sqnr_sum = 0.0_f64;

    let mut writer = if opts.dry_run {
        None
    } else {
        fs::create_dir_all(&opts.output_dir)?;
        Some(OqhV2ShardWriter::new(&opts.output_dir, SHARD_BYTES)?)
    };

    let mut skip_scales = HashSet::new();
    for key in &keys {
        if skip_scales.contains(key) {
            continue;
        }
        let loc = shards.require(key)?;
        if let Some(prefix) = is_mistral5_trunk_expert(key)
            && opts.max_tensors.is_none_or(|cap| trellis_n < cap)
        {
            skip_scales.insert(format!("{prefix}.weight_scale"));
            let &[rows, half_cols] = loc.shape.as_slice() else {
                return Err(format!("{key}: expected 2D MXFP4 expert").into());
            };
            let cols = half_cols * 2;
            let tiles = (rows / 16) * (cols / 16);
            total_tiles += tiles;
            est_bytes += tiles * code.tile_words() * 4 + rows * 4 + (cols / 32 + rows / 32) * 4;
            if let Some(w) = writer.as_mut() {
                let s_key = format!("{prefix}.weight_scale");
                let w_f32 = decode_mxfp4_pair(
                    shards.tensor_bytes(key)?,
                    shards.tensor_bytes(&s_key)?,
                    rows,
                    cols,
                );
                let rot_in = choose_rot_in(cols);
                let (sin_f, sin_w) = generate_signs(cols, 2026, &format!("{prefix}.in"))?;
                let (sout_f, _) = generate_signs(rows, 2026, &format!("{prefix}.out"))?;
                let enc = encode_packed_matrix(
                    &w_f32,
                    rows,
                    cols,
                    code,
                    rot_in,
                    128,
                    Some(&sin_f),
                    Some(&sout_f),
                    effort,
                    backend,
                )?;
                sqnr_sum += enc.sqnr_db;
                w.push_oqh_dense_2d(prefix, code, rows, cols, rot_in, &sin_w, &enc)?;
            }
            trellis_n += 1;
        } else {
            let bytes = shards.tensor_bytes(key)?;
            est_bytes += bytes.len();
            if let Some(w) = writer.as_mut() {
                let dt = m5_dtype_str(loc.dtype);
                w.push_raw(key.clone(), dt, loc.shape.clone(), bytes.to_vec())?;
            }
            pass_n += 1;
        }
    }

    let (shards_out, actual_gib) = if let Some(w) = writer {
        let (n_s, total_b, omlx_oqh) = w.finish()?;
        copy_companion_files(
            &opts.input_dir,
            &opts.output_dir,
            &["params.json", "tekken.json", "LICENSE.md", "LICENSE"],
        )?;
        let oqh_meta = opts.output_dir.join("omlx_oqh.json");
        fs::write(&oqh_meta, serde_json::to_vec_pretty(&omlx_oqh)?)?;
        (Some(n_s), Some(total_b as f64 / (1024.0 * 1024.0 * 1024.0)))
    } else {
        (None, None)
    };
    let elapsed = t0.elapsed().as_secs_f64();
    Ok(FitqQuantSummary {
        arch: "mistral5".into(),
        backend: if opts.use_metal {
            "metal-gpu".into()
        } else {
            "cpu".into()
        },
        code: code.as_str().into(),
        bpw: code.bits_per_weight(),
        effort: effort.as_str().into(),
        dry_run: opts.dry_run,
        trellis_tensors: trellis_n,
        passthrough_tensors: pass_n,
        total_tiles,
        mean_sqnr_db: (!opts.dry_run && trellis_n > 0).then_some(sqnr_sum / trellis_n as f64),
        estimated_output_gib: est_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        actual_output_gib: actual_gib,
        shards: shards_out,
        elapsed_secs: elapsed,
        tiles_per_sec: (!opts.dry_run && elapsed > 0.0).then_some(total_tiles as f64 / elapsed),
    })
}

#[allow(clippy::cast_precision_loss)]
fn run_qwen4_fitq(
    opts: &FitqQuantOpts,
    code: TrellisCode,
    effort: FitqEffort,
    backend: &dyn FitqTileBackend,
    t0: Instant,
) -> Result<FitqQuantSummary, Box<dyn Error>> {
    let mut shard_files: Vec<PathBuf> = fs::read_dir(&opts.input_dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        })
        .collect();
    shard_files.sort();
    if shard_files.is_empty() {
        return Err(format!(
            "no .safetensors shards found in {}",
            opts.input_dir.display()
        )
        .into());
    }

    let mut trellis_n = 0usize;
    let mut pass_n = 0usize;
    let mut total_tiles = 0usize;
    let mut est_bytes = 0usize;
    let mut sqnr_sum = 0.0_f64;

    let mut writer = if opts.dry_run {
        None
    } else {
        fs::create_dir_all(&opts.output_dir)?;
        Some(OqhV2ShardWriter::new(&opts.output_dir, SHARD_BYTES)?)
    };

    for sf in &shard_files {
        let mmap = SafetensorsMmap::open(sf)?;
        let mut keys: Vec<String> = mmap.keys().map(str::to_owned).collect();
        keys.sort();
        for key in &keys {
            let meta = mmap
                .meta(key)
                .ok_or_else(|| format!("missing meta {key}"))?;
            let bytes = mmap.tensor_bytes(key)?;
            if is_qwen4_trellis_candidate(key, &meta.dtype_name, &meta.shape)
                && opts.max_tensors.is_none_or(|cap| trellis_n < cap)
            {
                let (experts_n, rows, cols) = match *meta.shape.as_slice() {
                    [r, c] => (None, r, c),
                    [e, r, c] => (Some(e), r, c),
                    _ => continue,
                };
                let mult = experts_n.unwrap_or(1);
                let tiles = mult * (rows / 16) * (cols / 16);
                total_tiles += tiles;
                est_bytes += tiles * code.tile_words() * 4
                    + mult * rows * 4
                    + (cols / 32 + mult * (rows / 32)) * 4;
                if let Some(w) = writer.as_mut() {
                    let prefix = key.trim_end_matches(".weight");
                    let w_f32 = decode_dense_to_f32(&meta.dtype_name, bytes)?;
                    let rot_in = choose_rot_in(cols);
                    let (sin_f, sin_w) = generate_signs(cols, 2026, &format!("{prefix}.in"))?;
                    if let Some(num_e) = experts_n {
                        let mat_len = rows * cols;
                        let mut encoded = Vec::with_capacity(num_e);
                        let mut sq_e = 0.0_f64;
                        for e in 0..num_e {
                            let (sout_f, _) =
                                generate_signs(rows, 2026, &format!("{prefix}.e{e}.out"))?;
                            let enc = encode_packed_matrix(
                                &w_f32[e * mat_len..(e + 1) * mat_len],
                                rows,
                                cols,
                                code,
                                rot_in,
                                128,
                                Some(&sin_f),
                                Some(&sout_f),
                                effort,
                                backend,
                            )?;
                            sq_e += enc.sqnr_db;
                            encoded.push(enc);
                        }
                        sqnr_sum += sq_e / num_e as f64;
                        w.push_oqh_moe_3d(prefix, code, rows, cols, rot_in, &sin_w, &encoded)?;
                    } else {
                        let (sout_f, _) = generate_signs(rows, 2026, &format!("{prefix}.out"))?;
                        let enc = encode_packed_matrix(
                            &w_f32,
                            rows,
                            cols,
                            code,
                            rot_in,
                            128,
                            Some(&sin_f),
                            Some(&sout_f),
                            effort,
                            backend,
                        )?;
                        sqnr_sum += enc.sqnr_db;
                        w.push_oqh_dense_2d(prefix, code, rows, cols, rot_in, &sin_w, &enc)?;
                    }
                }
                trellis_n += 1;
            } else {
                est_bytes += bytes.len();
                if let Some(w) = writer.as_mut() {
                    let dt = canonical_dtype(&meta.dtype_name)?;
                    w.push_raw(key.clone(), dt, meta.shape.clone(), bytes.to_vec())?;
                }
                pass_n += 1;
            }
        }
    }

    let (shards_out, actual_gib) = if let Some(w) = writer {
        let (n_s, total_b, omlx_oqh) = w.finish()?;
        copy_companion_files(
            &opts.input_dir,
            &opts.output_dir,
            &[
                "tokenizer.json",
                "tokenizer_config.json",
                "generation_config.json",
                "chat_template.jinja",
                "LICENSE",
                "LICENSE.md",
            ],
        )?;
        let cfg_in = opts.input_dir.join("config.json");
        if cfg_in.is_file() {
            let mut root: BTreeMap<String, serde_json::Value> =
                serde_json::from_slice(&fs::read(&cfg_in)?)?;
            root.insert("omlx_oqh".into(), omlx_oqh);
            fs::write(
                opts.output_dir.join("config.json"),
                serde_json::to_vec_pretty(&root)?,
            )?;
        }
        (Some(n_s), Some(total_b as f64 / (1024.0 * 1024.0 * 1024.0)))
    } else {
        (None, None)
    };
    let elapsed = t0.elapsed().as_secs_f64();
    Ok(FitqQuantSummary {
        arch: "qwen4".into(),
        backend: if opts.use_metal {
            "metal-gpu".into()
        } else {
            "cpu".into()
        },
        code: code.as_str().into(),
        bpw: code.bits_per_weight(),
        effort: effort.as_str().into(),
        dry_run: opts.dry_run,
        trellis_tensors: trellis_n,
        passthrough_tensors: pass_n,
        total_tiles,
        mean_sqnr_db: (!opts.dry_run && trellis_n > 0).then_some(sqnr_sum / trellis_n as f64),
        estimated_output_gib: est_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        actual_output_gib: actual_gib,
        shards: shards_out,
        elapsed_secs: elapsed,
        tiles_per_sec: (!opts.dry_run && elapsed > 0.0).then_some(total_tiles as f64 / elapsed),
    })
}
