//! CLI benchmark runner for `oxil`.

mod batch_bench;
mod dflash_compare;
mod fitq_bench;
mod fitq_probe;
mod fitq_quant;
mod fitq_quant_m5;
mod fitq_shard_io;
mod hypic_bench;
mod metrics;
mod mistral5_batch_bench;
mod mistral5_bench;
mod mistral5_cal_corpus;
mod mistral5_cal_eval;
mod mistral5_oracle;
mod mistral5_oracle_math;
mod mistral5_quant;
mod mistral5_session_bench;
mod mistral5_vision_bench;
mod oracle;
mod qwen4_verify;

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use batch_bench::{BatchBenchOpts, run_batch_bench};
use clap::{Parser, Subcommand};
use fitq_bench::run_fitq_bench;
use fitq_probe::run_fitq_probe;
use fitq_quant::{FitqQuantOpts, run_fitq_quant};
use hypic_bench::{HypicBenchOpts, run_hypic_bench};
use metrics::{LatencySummary, QualityGate, SmokeBenchReport};
use mistral5_bench::{Mistral5BenchOpts, run_mistral5_bench};
use mistral5_quant::run_mistral5_quant_q3;
use oracle::{OracleOpts, run_oracle};
use oxil_backend::{ComputeBackend, MlxBackend, TensorShape};
use oxil_engine::current_phys_footprint;
use oxil_models::{
    DEFAULT_PLE_ROW_CACHE_BYTES, DFlashTapMode, KvQuantMode, PleOffloadMode, Qwen4LoadOptions,
    ResolvedVisionMode,
};
use qwen4_verify::{Qwen4VerifyOpts, run_qwen4_verify};

#[derive(Debug, Parser)]
#[command(name = "oxil-bench", about = "Scientific benchmark harness for oxil")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Square matrix dimension for the default Metal GPU matmul smoke test.
    #[arg(long, default_value_t = 512)]
    dim: usize,

    /// Number of timed iterations for the default smoke test.
    #[arg(long, default_value_t = 10)]
    iters: usize,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Runs `Qwen4-35B-A3B` prefill and greedy decode to compare exact logits against MLX Python.
    Qwen4 {
        /// Path to the local `qwen4_moe` checkpoint directory.
        #[arg(long)]
        model_dir: PathBuf,
        /// Comma-separated input token IDs.
        #[arg(long, default_value = "9707,11,1246,525,498,30")]
        tokens: String,
        /// Optional path to a whitespace/comma-separated file of input token IDs.
        #[arg(long)]
        tokens_file: Option<PathBuf>,
        /// Prefill chunk size (0 runs the entire prompt in a single forward call).
        #[arg(long, default_value_t = 2048)]
        prefill_chunk: usize,
        /// Number of greedy decode steps after prefill.
        #[arg(long, default_value_t = 5)]
        decode_steps: usize,
        /// Live KV cache quantization mode (`bf16` or `tq4`).
        #[arg(long, default_value = "bf16")]
        kv_quant: String,
        /// Run one untimed warmup pass first to eliminate cold SSD mmap page-in jitter.
        #[arg(long, default_value_t = false)]
        warmup: bool,
        /// Compare against a BF16 pass on the same loaded model and report exact FP32 KL.
        #[arg(long, default_value_t = false)]
        compare_bf16: bool,
        /// Optional override for Quest `page_topk` (0 forces 1-stage exact QSA oracle).
        #[arg(long)]
        qsa_quest_pages: Option<usize>,
        /// Compare against a forced 1-stage exact QSA oracle and report KL + per-layer recall.
        #[arg(long, default_value_t = false)]
        compare_exact_qsa: bool,
        /// Optional `Lightning MTP` lossless speculative draft depth (`0` = off, `1..=4`).
        #[arg(long, default_value_t = 0)]
        mtp_draft_k: usize,
        /// Optional `DFlash2` draft checkpoint directory (`RadixArk/Qwen4-35B-A3B-Dflash2`).
        #[arg(long)]
        dflash_dir: Option<PathBuf>,
        /// Quantize `DFlash2` 2D linear weights to affine Q8 at load time (`500 MB -> 250 MB`).
        #[arg(long, default_value_t = false)]
        dflash_q8: bool,
        /// Target HC tap mode for `DFlash2` (`mix` or `mean`).
        #[arg(long, default_value = "mix")]
        dflash_tap: String,
        /// PLE n-gram table storage (`ram` or `mmap`).
        #[arg(long, default_value = "ram")]
        ple_offload: String,
        /// Vision encoder loading mode (`off`, `lazy`, or `eager`).
        #[arg(long, default_value = "off")]
        vision: String,
    },
    /// Runs layer-by-layer and FP32 KL numerical parity audit against unfused `libmlx`.
    Oracle {
        /// Path to the local `qwen4_moe` checkpoint directory.
        #[arg(long)]
        model_dir: PathBuf,
        /// Prompt context length in tokens (e.g. `256`, `4096`, `22300`, `64000`).
        #[arg(long, default_value_t = 256)]
        ctx_len: usize,
        /// Prefill chunk size (`0` = single pass).
        #[arg(long, default_value_t = 2048)]
        prefill_chunk: usize,
        /// Number of `L=1` decode steps to audit against unfused `libmlx`.
        #[arg(long, default_value_t = 8)]
        steps: usize,
        /// Live KV cache quantization mode (`bf16` or `tq4`).
        #[arg(long, default_value = "tq4")]
        kv_quant: String,
        /// PLE n-gram table storage (`mmap` default for swap safety, or `ram`).
        #[arg(long, default_value = "mmap")]
        ple_offload: String,
        /// Vision encoder loading mode (`off` default, `lazy`, or `eager`).
        #[arg(long, default_value = "off")]
        vision: String,
        /// Capture per-layer hidden error traces on step 0.
        #[arg(long, default_value_t = false)]
        layer_trace: bool,
        /// Also audit `L=8` batched verify logits vs 8 sequential `L=1` reference steps.
        #[arg(long, default_value_t = false)]
        compare_l8: bool,
        /// Also compare `TQ4` vs `BF16` prefill last-token KL on the same prompt.
        #[arg(long, default_value_t = false)]
        compare_bf16: bool,
    },
    /// Benchmarks `HYPIC-Qwen4` mid-context edit TTFT, KL divergence, and greedy parity.
    Hypic {
        /// Path to the local `qwen4_moe` checkpoint directory.
        #[arg(long)]
        model_dir: PathBuf,
        /// Path to a JSON scenario file containing base and edited token chunks.
        #[arg(long)]
        scenario_file: PathBuf,
        /// Number of greedy decode steps to compare after prefill.
        #[arg(long, default_value_t = 9)]
        decode_steps: usize,
        /// Maximum early QSA (Layer 3) seam KV L2 drift before fail-closed fallback.
        #[arg(long, default_value_t = 0.12)]
        max_seam_kv_early_drift: f32,
        /// Optional maximum mean `DeltaS` GDN state drift before fail-closed fallback.
        #[arg(long, default_value_t = 0.25)]
        max_gdn_state_drift: f32,
        /// Live KV cache quantization mode (`bf16` or `tq4`) for the `HYPIC` path.
        #[arg(long, default_value = "tq4")]
        kv_quant: String,
        /// Optional `NVMe` SSD directory to exercise cold-RAM tiered `HYPIC-Qwen4` persistence.
        #[arg(long)]
        ssd_cache_dir: Option<PathBuf>,
        /// Skip redundant 2nd/3rd full-context cold & prefix-only passes (recommended at 500K).
        #[arg(long, default_value_t = false)]
        skip_exact_cold: bool,
    },
    /// Benchmarks continuous multi-stream batching throughput across concurrency tiers (`1,4,8,16,32`).
    Batch {
        /// Path to the local `qwen4_moe` checkpoint directory.
        #[arg(long)]
        model_dir: PathBuf,
        /// Optional `DFlash2` companion draft checkpoint directory (active on `B == 1` & demotion).
        #[arg(long)]
        dflash_dir: Option<PathBuf>,
        /// Comma-separated concurrency levels to benchmark (e.g. `1,4,8,16`).
        #[arg(long, default_value = "1,4,8,16")]
        concurrency: String,
        /// Approximate prompt tokens per stream.
        #[arg(long, default_value_t = 128)]
        prompt_tokens: usize,
        /// Maximum completion tokens per stream.
        #[arg(long, default_value_t = 128)]
        gen_tokens: usize,
        /// Live KV cache quantization mode (`tq4` or `bf16`).
        #[arg(long, default_value = "tq4")]
        kv_quant: String,
        /// PLE n-gram table storage (`auto`, `ram`, or `mmap`).
        #[arg(long, default_value = "auto")]
        ple_offload: String,
        /// Sampling temperature (`0.0` = greedy).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Share a common `prompt_tokens`-token system prefix across all concurrent streams (swarm mode).
        #[arg(long, default_value_t = false)]
        shared_prefix: bool,
        /// Explicit `--max-batch-size` override (`0` = max requested concurrency).
        #[arg(long, default_value_t = 0)]
        max_batch_size: usize,
        /// Disable bundled `Lightning MTP` head.
        #[arg(long, default_value_t = false)]
        no_mtp: bool,
        /// Skip initial untimed solo warmup pass.
        #[arg(long, default_value_t = false)]
        no_warmup: bool,
    },
    /// Benchmarks & audits Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`) on Direct Metal 4.
    Mistral5 {
        /// Path to the local Mistral 5 checkpoint directory (`params.json` + `tekken.json`).
        #[arg(long)]
        model_dir: PathBuf,
        /// Mode: `parity`, `speed`, `niah`, or `soak`.
        #[arg(long, default_value = "parity")]
        mode: String,
        /// DSA KV cache mode (`fp8` or `tq4`).
        #[arg(long, default_value = "fp8")]
        kv_quant: String,
        /// Prefill chunk size (`1..=512`, default `512` for grouped MoE + MMA saturation).
        #[arg(long, default_value_t = 512)]
        chunk_size: usize,
        /// Max decode tokens per test.
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// Target context length for `niah` mode (e.g. `32768`, `131072`, `524288`).
        #[arg(long, default_value_t = 32768)]
        ctx_len: usize,
        /// Keep `qscale_weight` trunk layers in BF16 instead of FP8 on load.
        #[arg(long, default_value_t = false)]
        no_fp8_trunk: bool,
        /// Disable integrated `MTP depth=3` speculative decoding.
        #[arg(long, default_value_t = false)]
        no_mtp: bool,
        /// Optional path to dump FP32 first-token logits for external KL comparison.
        #[arg(long)]
        dump_logits: Option<PathBuf>,
        /// Optional path to reference FP32 logits `.f32` file for KL comparison.
        #[arg(long)]
        compare_logits: Option<PathBuf>,
        /// Number of turns in `soak` mode.
        #[arg(long, default_value_t = 12)]
        soak_turns: usize,
    },
    /// Quantizes Mistral 5 MXFP4 checkpoint into `Q3-Mixed` (`3-bit` affine `gs=64` trunk experts + MXFP4 MTP).
    Mistral5Quant {
        /// Input native Mistral 5 checkpoint directory.
        #[arg(long)]
        input_dir: PathBuf,
        /// Output directory for `Q3-Mixed` pack.
        #[arg(long)]
        output_dir: PathBuf,
    },
    /// Benchmarks OXIL's FITQ v1.0 Trellis + Hadamard offline encoder across all 7 codes (`t2`..`t6`).
    FitqBench {
        /// Optional native Mistral 5 checkpoint directory to also benchmark real MXFP4 expert matrices.
        #[arg(long)]
        mistral5_dir: Option<PathBuf>,
        /// Effort preset (`fast`, `standard`, or `high`).
        #[arg(long, default_value = "standard")]
        effort: String,
        /// Use Apple Silicon Metal GPU trellis encoder (`MetalTrellisBackend`) instead of CPU.
        #[arg(long, default_value_t = false)]
        metal: bool,
    },
    /// Quantizes a Mistral 5 or Qwen4 checkpoint into OXIL FITQ v1.0 / `oQh` v2 trellis shards.
    FitqQuant {
        /// Target model architecture (`mistral5` or `qwen4`).
        #[arg(long)]
        arch: String,
        /// Input source checkpoint directory.
        #[arg(long)]
        input_dir: PathBuf,
        /// Output `oQh` v2 directory (ignored when `--dry-run` is set).
        #[arg(long)]
        output_dir: PathBuf,
        /// FITQ trellis code (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`).
        #[arg(long, default_value = "t2p5")]
        code: String,
        /// Effort preset (`fast`, `standard`, or `high`).
        #[arg(long, default_value = "standard")]
        effort: String,
        /// Run on CPU instead of Apple Silicon Metal GPU (`MetalTrellisBackend`).
        #[arg(long, default_value_t = false)]
        cpu: bool,
        /// Plan-only mode: report exact tensor inventory, tile count, and estimated output GiB.
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Optional cap on number of trellis-quantized matrices (for fast end-to-end smoke checks).
        #[arg(long)]
        max_tensors: Option<usize>,
        /// Optional sensitivity-driven per-layer JSON profile from `fitq-probe`.
        #[arg(long)]
        profile: Option<PathBuf>,
        /// Optional calibration Hessian dump (`m5_cal.bin`) for Block-16 LDLQ on Mistral 5 `w1`.
        #[arg(long)]
        cal_file: Option<PathBuf>,
    },
    /// Runs empirical LDLQ A/B & 28-layer Mistral 5 sensitivity allocation probe.
    FitqProbe {
        /// Native Mistral 5 checkpoint directory.
        #[arg(long)]
        model_dir: PathBuf,
        /// Calibration Hessian dump (`m5_cal.bin` from `OXIL_M5_CAL_DUMP_DIR`).
        #[arg(long)]
        cal_file: PathBuf,
        /// Optional JSON output path for the optimal per-layer `(w1_code, w2_code)` profile.
        #[arg(long)]
        out_profile: Option<PathBuf>,
        /// Target trunk weight budget in GiB (default `31.8` for 48 GB Mac single-CB residency).
        #[arg(long, default_value_t = 31.8)]
        target_trunk_gib: f64,
    },
}

fn main() -> Result<(), Box<dyn Error>> {
    let cli = Cli::parse();
    match cli.command {
        Some(Command::Qwen4 {
            model_dir,
            tokens,
            tokens_file,
            prefill_chunk,
            decode_steps,
            kv_quant,
            warmup,
            compare_bf16,
            qsa_quest_pages,
            compare_exact_qsa,
            mtp_draft_k,
            dflash_dir,
            dflash_q8,
            dflash_tap,
            ple_offload,
            vision,
        }) => {
            let kv_mode = parse_kv_mode(&kv_quant)?;
            let dflash_tap_mode = parse_dflash_tap(&dflash_tap)?;
            let load = parse_load_options(&ple_offload, &vision)?;
            let raw = match tokens_file {
                Some(path) => std::fs::read_to_string(path)?,
                None => tokens,
            };
            let parsed_tokens: Vec<u32> = raw
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .map(str::parse::<u32>)
                .collect::<Result<Vec<_>, _>>()?;
            let report = run_qwen4_verify(
                &model_dir,
                &parsed_tokens,
                &Qwen4VerifyOpts {
                    prefill_chunk,
                    decode_steps,
                    kv_mode,
                    warmup,
                    compare_bf16,
                    qsa_quest_pages,
                    compare_exact_qsa,
                    mtp_draft_k,
                    dflash_dir,
                    dflash_q8,
                    dflash_tap: dflash_tap_mode,
                    load,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Some(Command::Oracle {
            model_dir,
            ctx_len,
            prefill_chunk,
            steps,
            kv_quant,
            ple_offload,
            vision,
            layer_trace,
            compare_l8,
            compare_bf16,
        }) => {
            let kv_mode = parse_kv_mode(&kv_quant)?;
            let load = parse_load_options(&ple_offload, &vision)?;
            let report = run_oracle(
                &model_dir,
                &OracleOpts {
                    load,
                    ctx_len,
                    prefill_chunk,
                    decode_steps: steps,
                    kv_mode,
                    layer_trace,
                    compare_l8,
                    compare_bf16,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Some(Command::Hypic {
            model_dir,
            scenario_file,
            decode_steps,
            max_seam_kv_early_drift,
            max_gdn_state_drift,
            kv_quant,
            ssd_cache_dir,
            skip_exact_cold,
        }) => {
            let kv_mode = parse_kv_mode(&kv_quant)?;
            let gdn_limit = (max_gdn_state_drift > 0.0).then_some(max_gdn_state_drift);
            let report = run_hypic_bench(
                &model_dir,
                &scenario_file,
                HypicBenchOpts {
                    decode_steps,
                    max_seam_kv_early_drift,
                    max_gdn_state_drift: gdn_limit,
                    kv_mode,
                    ssd_cache_dir: ssd_cache_dir.as_deref(),
                    skip_exact_cold,
                },
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Some(Command::Batch {
            model_dir,
            dflash_dir,
            concurrency,
            prompt_tokens,
            gen_tokens,
            kv_quant,
            ple_offload,
            temperature,
            shared_prefix,
            max_batch_size,
            no_mtp,
            no_warmup,
        }) => {
            let kv_mode = parse_kv_mode(&kv_quant)?;
            let ple_mode = PleOffloadMode::from_label(&ple_offload).ok_or_else(|| {
                format!(
                    "unsupported --ple-offload '{ple_offload}' (expected 'auto', 'ram', or 'mmap')"
                )
            })?;
            let concurrencies: Vec<usize> = concurrency
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<usize>())
                .collect::<Result<Vec<_>, _>>()?;
            let report = run_batch_bench(&BatchBenchOpts {
                model_dir,
                dflash_dir,
                concurrencies,
                prompt_tokens,
                gen_tokens,
                kv_mode,
                ple_offload: ple_mode,
                temperature,
                shared_prefix,
                max_batch_size,
                no_mtp,
                warmup: !no_warmup,
            })?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Some(Command::Mistral5 {
            model_dir,
            mode,
            kv_quant,
            chunk_size,
            max_tokens,
            ctx_len,
            no_fp8_trunk,
            no_mtp,
            dump_logits,
            compare_logits,
            soak_turns,
        }) => {
            let kv_mode = match kv_quant.to_ascii_lowercase().as_str() {
                "fp8" => oxil_models::Mistral5KvMode::Fp8,
                "tq4" | "turboquant4" => oxil_models::Mistral5KvMode::Tq4,
                other => {
                    return Err(format!(
                        "unsupported mistral5 --kv-quant '{other}' (expected 'fp8' or 'tq4')"
                    )
                    .into());
                }
            };
            run_mistral5_bench(&Mistral5BenchOpts {
                model_dir,
                mode,
                kv_mode,
                chunk_size,
                max_tokens,
                ctx_len,
                quantize_trunk_fp8: !no_fp8_trunk,
                enable_mtp: !no_mtp,
                dump_logits,
                compare_logits,
                soak_turns,
            })?;
        }
        Some(Command::Mistral5Quant {
            input_dir,
            output_dir,
        }) => {
            run_mistral5_quant_q3(&input_dir, &output_dir)?;
        }
        Some(Command::FitqBench {
            mistral5_dir,
            effort,
            metal,
        }) => {
            run_fitq_bench(mistral5_dir.as_deref(), &effort, metal)?;
        }
        Some(Command::FitqQuant {
            arch,
            input_dir,
            output_dir,
            code,
            effort,
            cpu,
            dry_run,
            max_tensors,
            profile,
            cal_file,
        }) => {
            run_fitq_quant(&FitqQuantOpts {
                arch,
                input_dir,
                output_dir,
                code,
                effort,
                use_metal: !cpu,
                dry_run,
                max_tensors,
                profile_path: profile,
                cal_file,
            })?;
        }
        Some(Command::FitqProbe {
            model_dir,
            cal_file,
            out_profile,
            target_trunk_gib,
        }) => {
            run_fitq_probe(
                &model_dir,
                &cal_file,
                out_profile.as_deref(),
                target_trunk_gib,
            )?;
        }
        None => run_smoke(cli.dim, cli.iters)?,
    }
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn run_smoke(dim: usize, iters: usize) -> Result<(), Box<dyn Error>> {
    let backend = MlxBackend::new()?;

    let val = 0.01_f32;
    let payload = vec![val; dim * dim];
    let shape = TensorShape::new(vec![dim, dim]);
    let lhs = backend.tensor_from_f32(&payload, &shape)?;
    let rhs = backend.tensor_from_f32(&payload, &shape)?;

    let warmup = backend.matmul(&lhs, &rhs)?;
    backend.eval(&warmup)?;
    backend.synchronize()?;

    let expected = (dim as f64) * f64::from(val) * f64::from(val);
    let values = warmup.to_vec_f32()?;
    let max_abs_error = values
        .iter()
        .map(|&v| (f64::from(v) - expected).abs())
        .fold(0.0_f64, f64::max);
    let gate = QualityGate {
        max_kl_divergence: 1e-3,
    };

    let mut samples_ms = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        let out = backend.matmul(&lhs, &rhs)?;
        backend.eval(&out)?;
        backend.synchronize()?;
        samples_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
    }

    let summary =
        LatencySummary::from_samples(&samples_ms).ok_or("benchmark requires at least one iter")?;
    let report = SmokeBenchReport {
        mlx_version: backend.version(),
        matmul_dim: dim,
        matmul_latency: summary,
        max_abs_error,
        quality_gate_passed: gate.passes(max_abs_error),
        phys_footprint_bytes: current_phys_footprint().as_bytes(),
    };

    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn parse_kv_mode(raw: &str) -> Result<KvQuantMode, Box<dyn Error>> {
    match raw.to_ascii_lowercase().as_str() {
        "bf16" => Ok(KvQuantMode::Bf16),
        "tq4" | "turboquant4" => Ok(KvQuantMode::TurboQuant4),
        other => Err(format!("unsupported --kv-quant '{other}' (expected 'bf16' or 'tq4')").into()),
    }
}

fn parse_dflash_tap(raw: &str) -> Result<DFlashTapMode, Box<dyn Error>> {
    match raw.to_ascii_lowercase().as_str() {
        "mean" | "layer_output_mean" => Ok(DFlashTapMode::LayerOutputMean),
        "mix" | "post_next_hc_mix" => Ok(DFlashTapMode::PostNextHcMix),
        other => {
            Err(format!("unsupported --dflash-tap '{other}' (expected 'mean' or 'mix')").into())
        }
    }
}

fn parse_load_options(ple: &str, vision: &str) -> Result<Qwen4LoadOptions, Box<dyn Error>> {
    let ple_mode = PleOffloadMode::from_label(ple).ok_or_else(|| {
        format!("unsupported --ple-offload '{ple}' (expected 'auto', 'ram', or 'mmap')")
    })?;
    let vision_mode = match vision.trim().to_ascii_lowercase().as_str() {
        "off" => ResolvedVisionMode::Off,
        "lazy" => ResolvedVisionMode::Lazy,
        "eager" => ResolvedVisionMode::Eager,
        other => {
            return Err(format!(
                "unsupported --vision '{other}' (expected 'off', 'lazy', or 'eager')"
            )
            .into());
        }
    };
    Ok(Qwen4LoadOptions {
        ple_backing: ple_mode.resolve(0),
        ple_row_cache_bytes: DEFAULT_PLE_ROW_CACHE_BYTES,
        vision_mode,
    })
}

#[cfg(test)]
mod tests {
    use super::metrics::{LatencySummary, QualityGate};

    #[test]
    fn percentiles_and_quality_gate_behave_deterministically() {
        let summary = LatencySummary::from_samples(&[10.0, 2.0, 4.0, 8.0, 6.0]);
        assert!(summary.is_some());
        if let Some(s) = summary {
            assert!((s.p50_ms - 6.0).abs() < 1e-9);
            assert!((s.p95_ms - 10.0).abs() < 1e-9);
        }

        let gate = QualityGate {
            max_kl_divergence: 0.02,
        };
        assert!(gate.passes(0.005));
        assert!(!gate.passes(0.05));
        assert!(!gate.passes(f64::NAN));
    }
}
