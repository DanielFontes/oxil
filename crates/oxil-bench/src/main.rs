//! CLI benchmark runner for `oxil`.

mod dflash_compare;
mod hypic_bench;
mod metrics;
mod oracle;
mod qwen4_verify;

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use hypic_bench::{HypicBenchOpts, run_hypic_bench};
use metrics::{LatencySummary, QualityGate, SmokeBenchReport};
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
