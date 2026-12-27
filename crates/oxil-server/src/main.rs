//! CLI entrypoint for `oxil-server`.

use std::error::Error;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, ValueEnum};
use oxil_backend::{ByteBudget, ComputeBackend, MlxAbiStatus, MlxBackend};
use oxil_engine::{
    EngineConfig, InferenceEngine, MemoryGuard, MemoryGuardConfig, default_hot_checkpoints,
    default_hot_pool_bytes, default_hot_pool_slots, default_memory_ceiling, physical_memory_bytes,
};
use oxil_models::{
    KvQuantMode, M5HotPoolConfig, Mistral5Config, Mistral5KvMode, ModelArchitecture, ModelConfig,
    PleOffloadMode, ReasoningEffort, ResolvedPleBacking, ResolvedVisionMode, UniversalConfig,
    VisionMode,
};
use oxil_server::discovery::{
    expand_tilde, has_fitq_file, home_dir, is_loopback_host, resolve_checkpoint_dir,
    resolve_dflash_dir, resolve_ssd_cache_dir,
};
use oxil_server::{
    AppState, ServerDefaults, build_router, serve_mistral5, serve_universal_with_cache_dir,
};
use tokio::net::TcpListener;
use tracing::{info, warn};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum KvQuantArg {
    Tq4,
    Bf16,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PleOffloadArg {
    Auto,
    Ram,
    Mmap,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum VisionArg {
    Auto,
    Eager,
    Lazy,
    Off,
}

#[derive(Debug, Parser)]
#[allow(clippy::struct_excessive_bools)]
#[command(
    name = "oxil-server",
    version,
    about = "Headless Apple Silicon inference server (OpenAI + Anthropic SSE, HYPIC NVMe, TQ4, MTP)"
)]
struct Cli {
    /// Model checkpoint directory (containing `config.json`) or parent directory to scan.
    #[arg(long, default_value = "~/.lmstudio/models")]
    model_dir: PathBuf,

    /// Bind host address.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Bind port.
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Process memory ceiling in GiB (auto-detected ~85% of unified RAM if omitted; 0 disables).
    #[arg(long)]
    memory_ceiling_gib: Option<u64>,

    /// Permit local filesystem / `file://` media paths even when binding a non-loopback address.
    #[arg(long, default_value_t = false)]
    allow_local_media: bool,

    /// Live KV cache quantization mode (`tq4`: 3.8x smaller KV for 500K-1M context; `bf16`: strict byte-identical greedy spec-vs-AR parity).
    #[arg(long, value_enum, default_value_t = KvQuantArg::Tq4)]
    kv_quant: KvQuantArg,

    /// PLE n-gram table storage (`auto`: mmap on <=52 GiB Macs or 6/8-bit on <=80 GiB, `ram`: GPU RAM, `mmap`: stream from SSD).
    #[arg(long, value_enum, default_value_t = PleOffloadArg::Auto)]
    ple_offload: PleOffloadArg,

    /// Compact quantized PLE row LRU cache budget in MiB when `mmap` offload is active (`0` disables cache).
    #[arg(long, default_value_t = 32)]
    ple_cache_mb: usize,

    /// Vision tower (`~893 MB` BF16 ViT) residency (`auto`/`lazy`: load on first image & evict when idle/tight, `eager`: keep resident, `off`: disable).
    #[arg(long, value_enum, default_value_t = VisionArg::Auto)]
    vision: VisionArg,

    /// Optional `NVMe` SSD cache directory for tiered persistent `HYPIC-Qwen4` chunks (defaults to `~/.cache/oxil-hypic`).
    #[arg(long)]
    ssd_cache_dir: Option<PathBuf>,

    /// Disable the default `~/.cache/oxil-hypic` tiered `NVMe` SSD cache.
    #[arg(long, default_value_t = false, conflicts_with = "ssd_cache_dir")]
    no_ssd_cache: bool,

    /// Maximum `NVMe` SSD cache size in GiB before LRU eviction (`0` disables cap).
    #[arg(long, default_value_t = 12)]
    ssd_max_gb: u64,

    /// Maximum tokens per semantic chunk when splitting oversized messages (`>= 512`).
    #[arg(long, default_value_t = 4096)]
    chunk_tokens: usize,

    /// Disable native `Lightning MTP` (`k = 1`) lossless speculative decoding.
    #[arg(long, default_value_t = false)]
    no_mtp: bool,

    /// Try calibrated GPU + Neural Engine W8A8 prefill on M1 Glimmer 30B (experimental).
    #[arg(long = "splash-m1")]
    splash_m1: bool,

    /// Optional `DFlash2` companion draft checkpoint directory (auto-discovered in sibling/`~/models`/`~/.lmstudio/models` if omitted).
    #[arg(long)]
    dflash_dir: Option<PathBuf>,

    /// Disable `DFlash2` companion draft auto-discovery and loading (overrides `--dflash-dir`).
    #[arg(long, default_value_t = false)]
    no_dflash: bool,

    /// Keep `DFlash2` draft projections in BF16 instead of on-the-fly affine Q8 quantization.
    #[arg(long, default_value_t = false)]
    no_dflash_q8: bool,

    /// Discovery-only mode: start `/health` and `/v1/models` without loading model weights.
    #[arg(long, default_value_t = false)]
    no_load: bool,

    /// Check runtime vs compile-time `libmlx` C++ ABI compatibility and exit immediately.
    #[arg(long, default_value_t = false)]
    check_mlx: bool,

    /// Default sampling temperature when requests omit `temperature` (default: Qwen4 official 1.0 thinking / 0.7 direct).
    #[arg(long)]
    default_temperature: Option<f32>,

    /// Default nucleus `top_p` when requests omit `top_p` (default: Qwen4 official 0.95 thinking / 0.8 direct).
    #[arg(long)]
    default_top_p: Option<f32>,

    /// Default `top_k` when requests omit `top_k` (default: 20).
    #[arg(long)]
    default_top_k: Option<usize>,

    /// Default `presence_penalty` when requests omit `presence_penalty` (default: Qwen4 official 0.0 thinking / 1.5 direct).
    #[arg(long, allow_hyphen_values = true)]
    default_presence_penalty: Option<f32>,

    /// Default reasoning effort (`off`, `low`, `high`, `xhigh`) when requests omit thinking flags (default: high).
    #[arg(long)]
    default_reasoning: Option<String>,

    /// Maximum concurrent streams decoded in a continuous batch (auto-scaled by unified RAM if omitted).
    #[arg(long)]
    max_batch_size: Option<usize>,

    /// Enable per-commit Metal 4 GPU timing feedback (opt-in; disabled by default for M5 Pro decode speed, Issue #73).
    #[arg(long, default_value_t = false)]
    gpu_timing: bool,
}

fn build_server_defaults(cli: &Cli) -> ServerDefaults {
    ServerDefaults {
        temperature: cli.default_temperature,
        top_p: cli.default_top_p,
        top_k: cli.default_top_k,
        presence_penalty: cli.default_presence_penalty,
        reasoning_effort: cli
            .default_reasoning
            .as_deref()
            .and_then(ReasoningEffort::from_label),
    }
}

fn run_check_mlx() -> Result<(), Box<dyn Error>> {
    match MlxBackend::check_abi() {
        MlxAbiStatus::Match { runtime, compiled } => {
            println!("status=ok runtime={runtime} compiled={compiled}");
            Ok(())
        }
        MlxAbiStatus::NewerPatch { runtime, compiled } => {
            println!(
                "status=warn runtime={runtime} compiled={compiled} \
                 hint=if Metal warmup fails, run `oxil upgrade`"
            );
            Ok(())
        }
        MlxAbiStatus::Incompatible {
            runtime,
            compiled,
            fix_hint,
        } => {
            println!("status=incompatible runtime={runtime} compiled={compiled} hint={fix_hint}");
            Err(format!(
                "incompatible libmlx runtime {runtime} vs compiled {compiled} (fix: {fix_hint})"
            )
            .into())
        }
        MlxAbiStatus::Unknown { runtime, compiled } => {
            println!("status=unknown runtime={runtime} compiled={compiled}");
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.first().map(String::as_str) == Some("--quantize") {
        return match oxil_server::quantize::run_quantize_cli(&raw_args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("oxil-server --quantize: {err}");
                ExitCode::FAILURE
            }
        };
    }

    let cli = Cli::parse();
    if cli.gpu_timing {
        oxil_backend::oxil_metal::set_m4_feedback_enabled(true);
    }
    if cli.check_mlx {
        return match run_check_mlx() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("oxil-server: {err}");
                ExitCode::FAILURE
            }
        };
    }

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("oxil-server: failed to initialize async runtime: {err}");
            return ExitCode::FAILURE;
        }
    };

    match rt.block_on(run_server(cli)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("oxil-server: {err}");
            ExitCode::FAILURE
        }
    }
}

async fn run_server(cli: Cli) -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let model_root = expand_tilde(&cli.model_dir);
    let home = home_dir();
    let ssd_resolved = resolve_ssd_cache_dir(
        cli.ssd_cache_dir.as_deref(),
        cli.no_ssd_cache,
        home.as_deref(),
    );
    let ssd_cache_dir = ssd_resolved.as_ref().map(|(p, _)| p.clone());
    if cli.splash_m1 {
        oxil_metal::univ::enable_splash_m1(ssd_cache_dir.as_deref());
    }
    let phys_ram = physical_memory_bytes();
    let ceiling = match cli.memory_ceiling_gib {
        Some(gib) => ByteBudget::from_gib(gib),
        None => default_memory_ceiling(phys_ram),
    };
    let hot_pool_bytes = default_hot_pool_bytes(phys_ram);
    let hot_pool_max_slots = default_hot_pool_slots(phys_ram);
    let hot_pool_max_checkpoints = default_hot_checkpoints(phys_ram);
    let loopback = is_loopback_host(&cli.host);
    let allow_local_media = loopback || cli.allow_local_media;
    if !loopback {
        warn!(
            host = %cli.host,
            allow_local_media,
            "oxil-server is bound to a non-loopback interface without built-in authentication; place an authenticating reverse proxy in front of it"
        );
    }
    let ple_offload = match cli.ple_offload {
        PleOffloadArg::Auto => PleOffloadMode::Auto,
        PleOffloadArg::Ram => PleOffloadMode::Ram,
        PleOffloadArg::Mmap => PleOffloadMode::Mmap,
    };
    let vision_mode = match cli.vision {
        VisionArg::Auto => VisionMode::Auto,
        VisionArg::Eager => VisionMode::Eager,
        VisionArg::Lazy => VisionMode::Lazy,
        VisionArg::Off => VisionMode::Off,
    };
    let memory_guard = MemoryGuard::new(MemoryGuardConfig::with_ceiling(ceiling));
    let kv_mode = match cli.kv_quant {
        KvQuantArg::Tq4 => KvQuantMode::TurboQuant4,
        KvQuantArg::Bf16 => KvQuantMode::Bf16,
    };

    if !cli.no_load && Mistral5Config::is_mistral5_dir(&model_root) {
        let m5_kv = match cli.kv_quant {
            KvQuantArg::Tq4 => Mistral5KvMode::Tq4,
            KvQuantArg::Bf16 => Mistral5KvMode::Fp8,
        };
        let pool_cfg = M5HotPoolConfig {
            max_slots: hot_pool_max_slots.clamp(1, 4),
            max_checkpoints: hot_pool_max_checkpoints.clamp(1, 4),
            max_pool_bytes: oxil_models::default_m5_hot_pool_bytes(phys_ram),
            chunk_tokens: cli.chunk_tokens,
            ssd_cache_dir,
            ssd_max_bytes: cli.ssd_max_gb.saturating_mul(1024 * 1024 * 1024),
        };
        return serve_mistral5(
            &model_root,
            &cli.host,
            cli.port,
            m5_kv,
            !cli.no_mtp,
            vision_mode,
            allow_local_media,
            cli.max_batch_size
                .unwrap_or_else(|| oxil_models::default_m5_max_batch_size(phys_ram)),
            pool_cfg,
            memory_guard,
            build_server_defaults(&cli),
        )
        .await;
    }

    if !cli.no_load && UniversalConfig::is_universal_dir(&model_root) {
        let ucfg = UniversalConfig::from_dir(&model_root)?;
        let df_resolved = resolve_dflash_dir(
            cli.dflash_dir.as_deref(),
            cli.no_dflash,
            &model_root,
            Some(ucfg.hidden_size),
            Some(ucfg.vocab_size),
            Some(16),
            home.as_deref(),
        );
        // Guard auto-discovered companion DFlash2 against pushing tight Macs (e.g. 24 GB)
        // over 80% physical RAM; explicit `--dflash-dir` is always honored.
        let df_resolved = match df_resolved {
            Some((ref p, true)) if phys_ram > 0 => {
                let target_b = checkpoint_weight_bytes(&model_root);
                let draft_b = checkpoint_weight_bytes(p);
                let ram_cap = phys_ram.saturating_mul(80) / 100;
                if target_b.saturating_add(draft_b) > ram_cap {
                    let target_mib = target_b >> 20;
                    let draft_mib = draft_b >> 20;
                    warn!(
                        dflash_dir = %p.display(),
                        target_gib = format!("{:.2}", f64::from(u32::try_from(target_mib).unwrap_or(u32::MAX)) / 1024.0),
                        draft_gib = format!("{:.2}", f64::from(u32::try_from(draft_mib).unwrap_or(u32::MAX)) / 1024.0),
                        ram_gib = phys_ram / 1_073_741_824,
                        "skipping auto-discovered DFlash2 drafter to preserve macOS RAM headroom (pass --dflash-dir to force)"
                    );
                    None
                } else {
                    df_resolved
                }
            }
            other => other,
        };
        let df_dir = df_resolved.as_ref().map(|(p, _)| p.as_path());
        if let Some((ref p, true)) = df_resolved {
            info!(
                dflash_dir = %p.display(),
                "auto-discovered companion DFlash2 drafter for Universal Direct Metal 4 model"
            );
        }
        let univ_pool_cfg = oxil_models::UnivHotPoolConfig {
            max_slots: hot_pool_max_slots.clamp(1, 4),
            max_pool_bytes: oxil_models::default_univ_hot_pool_bytes(phys_ram),
        };
        let univ_max_batch = cli
            .max_batch_size
            .unwrap_or_else(|| oxil_models::default_univ_max_batch_size(phys_ram));
        return serve_universal_with_cache_dir(
            &model_root,
            df_dir,
            &cli.host,
            cli.port,
            matches!(cli.kv_quant, KvQuantArg::Tq4),
            allow_local_media,
            univ_max_batch,
            univ_pool_cfg,
            memory_guard,
            build_server_defaults(&cli),
            ssd_cache_dir.as_deref(),
        )
        .await;
    }

    let (engine, mlx_version) = if cli.no_load {
        let backend = MlxBackend::new()?;
        log_metal_runtime_caps(&backend);
        (None, backend.version())
    } else {
        let backend_probe = MlxBackend::new()?;
        log_metal_runtime_caps(&backend_probe);
        let ckpt = resolve_checkpoint_dir(&model_root)?;
        let (ckpt_dir, is_direct_fitq) = oxil_models::split_fitq_file_path(&ckpt);
        let ckpt_is_fitq = is_direct_fitq || has_fitq_file(ckpt_dir);
        let parsed_cfg = ModelConfig::from_dir(ckpt_dir).ok();
        let ckpt_bits = parsed_cfg
            .as_ref()
            .and_then(|c| c.effective_bulk_bits(ckpt_is_fitq));
        let (exp_hidden, exp_vocab) = match parsed_cfg.as_ref().map(|c| &c.architecture) {
            Some(ModelArchitecture::Qwen4Moe(q)) => (Some(q.hidden_size), Some(q.vocab_size)),
            _ => (None, None),
        };
        let resolved_ple = ple_offload.resolve_for_model(phys_ram, ckpt_bits);
        let min_recommended_ram = match resolved_ple {
            ResolvedPleBacking::Ram if matches!(ckpt_bits, Some(b) if b >= 6) => {
                80 * 1024 * 1024 * 1024
            }
            ResolvedPleBacking::Ram => 53 * 1024 * 1024 * 1024,
            ResolvedPleBacking::Mmap => 24 * 1024 * 1024 * 1024,
        };
        if phys_ram > 0 && phys_ram < min_recommended_ram {
            warn!(
                system_ram_gib = phys_ram / (1024 * 1024 * 1024),
                ple_offload = resolved_ple.as_label(),
                ckpt_bits = ?ckpt_bits,
                "Unified RAM is tight for this model + PLE mode; pass --ple-offload mmap to save ~10.8-21 GiB with KL=0"
            );
        }
        let dflash_resolved = resolve_dflash_dir(
            cli.dflash_dir.as_deref(),
            cli.no_dflash,
            &ckpt,
            exp_hidden,
            exp_vocab,
            Some(8),
            home.as_deref(),
        );
        let dflash_dir = dflash_resolved.as_ref().map(|(p, _)| p.clone());
        let dflash_auto_discovered = dflash_resolved.as_ref().is_some_and(|(_, auto)| *auto);
        if let Some((ref df_path, true)) = dflash_resolved {
            info!(
                dflash_dir = %df_path.display(),
                "auto-discovered DFlash2 companion drafter (~2x lossless speculative decode)"
            );
        }
        info!(
            checkpoint = %ckpt.display(),
            ?kv_mode,
            ple_offload = resolved_ple.as_label(),
            ple_cache_mb = cli.ple_cache_mb,
            ?ssd_cache_dir,
            ssd_cache_default = ssd_resolved.as_ref().is_some_and(|(_, d)| *d),
            system_ram_gib = phys_ram / (1024 * 1024 * 1024),
            memory_ceiling_gib = ceiling.as_bytes() / (1024 * 1024 * 1024),
            hot_pool_mib = hot_pool_bytes / (1024 * 1024),
            hot_pool_slots = hot_pool_max_slots,
            hot_pool_checkpoints = hot_pool_max_checkpoints,
            allow_local_media,
            "loading Qwen4 model + Metal shader warmup"
        );
        if dflash_dir.is_none() && !cli.no_dflash {
            warn!(
                "DFlash2 not found; run `oxil models pull dflash2` (or pass --dflash-dir) for ~1.8-2x faster lossless decode"
            );
        }
        let eng = InferenceEngine::start(EngineConfig {
            model_dir: ckpt,
            kv_mode,
            ple_offload,
            vision_mode,
            ple_row_cache_bytes: cli.ple_cache_mb.saturating_mul(1024 * 1024),
            ssd_cache_dir,
            ssd_max_bytes: cli.ssd_max_gb.saturating_mul(1024 * 1024 * 1024),
            chunk_tokens: cli.chunk_tokens,
            enable_mtp: !cli.no_mtp,
            dflash_dir,
            dflash_auto_discovered,
            dflash_q8: !cli.no_dflash_q8,
            allow_local_media,
            hot_pool_bytes,
            hot_pool_max_slots,
            hot_pool_max_checkpoints,
            max_batch_size: cli.max_batch_size.unwrap_or(0),
            memory_guard,
        })?;
        let info_meta = eng.model_info();
        info!(
            model = %info_meta.model_id,
            decode_backend = %info_meta.decode_backend,
            max_batch_size = info_meta.max_batch_size,
            load_secs = format!("{:.2}", info_meta.load_secs),
            ple_offload = info_meta.ple_backing.as_label(),
            vision_mode = info_meta
                .vision_mode
                .map_or("none", ResolvedVisionMode::as_label),
            vision_resident = eng.vision_resident(),
            dflash = info_meta.dflash_loaded,
            mtp = info_meta.mtp_loaded,
            max_context = info_meta.max_context_tokens,
            "model loaded and Quest Metal shaders pre-warmed"
        );
        let ver = info_meta.mlx_version.clone();
        (Some(eng), ver)
    };

    let defaults = build_server_defaults(&cli);
    info!(
        default_reasoning = defaults
            .reasoning_effort
            .map_or("high (official default)", |e| {
                match e {
                    ReasoningEffort::Off => "off",
                    ReasoningEffort::Low => "low",
                    ReasoningEffort::High => "high",
                    ReasoningEffort::XHigh => "xhigh",
                }
            }),
        default_presence_penalty = defaults.presence_penalty.map_or_else(
            || "auto (0.0 think / 1.5 direct)".to_owned(),
            |v| format!("{v:.2}")
        ),
        "configured sampling & reasoning defaults"
    );

    let state = Arc::new(AppState {
        model_dir: oxil_models::split_fitq_file_path(&model_root)
            .0
            .to_path_buf(),
        memory_guard,
        mlx_version: mlx_version.clone(),
        engine,
        defaults,
        allow_local_media,
    });

    let addr: SocketAddr = format!("{}:{}", cli.host, cli.port).parse()?;
    let listener = TcpListener::bind(addr).await?;
    info!(%addr, %mlx_version, "oxil-server listening (OpenAI /v1/chat/completions + Anthropic /v1/messages)");
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(oxil_server::shutdown_signal())
        .await?;
    Ok(())
}

/// Logs authoritative `oxil-metal` and `oxil-backend` capabilities at startup and warns loudly
/// if the two NAX/MPP probes ever disagree (prevents silent M5/M6 NAX fallback).
fn log_metal_runtime_caps(backend: &MlxBackend) {
    let direct_caps = oxil_backend::oxil_metal::probe_caps();
    let backend_caps = backend.gpu_capabilities();
    info!(
        gpu = %direct_caps.summary_line(),
        mlx_nax = backend_caps.has_mlx_nax,
        "Metal Direct runtime initialized"
    );
    if direct_caps.apple_family >= 10 && backend_caps.has_metal4_mpp != direct_caps.has_metal4_nax {
        warn!(
            oxil_metal_nax = direct_caps.has_metal4_nax,
            oxil_backend_mpp = backend_caps.has_metal4_mpp,
            "oxil-metal and oxil-backend Metal 4 NAX probes disagreed; check stderr for compiler diagnostics"
        );
    }
}

/// Sums checkpoint weight sizes (`.safetensors`, `.gguf`, `.fitq`) for RAM headroom checks.
fn checkpoint_weight_bytes(path: &std::path::Path) -> u64 {
    if path.is_file() {
        return std::fs::metadata(path).map_or(0, |m| m.len());
    }
    let Ok(rd) = std::fs::read_dir(path) else {
        return 0;
    };
    rd.flatten()
        .filter(|e| {
            e.path()
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| {
                    x.eq_ignore_ascii_case("safetensors")
                        || x.eq_ignore_ascii_case("gguf")
                        || x.eq_ignore_ascii_case("fitq")
                })
        })
        .filter_map(|e| e.metadata().ok().map(|m| m.len()))
        .sum()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use oxil_server::discovery::is_broad_or_system_dir;

    #[test]
    fn splash_is_opt_in() {
        assert!(!Cli::parse_from(["oxil-server"]).splash_m1);
        assert!(Cli::parse_from(["oxil-server", "--splash-m1"]).splash_m1);
    }

    #[test]
    fn resolves_default_and_opt_out_ssd_cache_dir() {
        let home = PathBuf::from("/tmp/oxil-fake-home");
        assert_eq!(
            resolve_ssd_cache_dir(None, false, Some(&home)),
            Some((home.join(".cache").join("oxil-hypic"), true))
        );
        assert_eq!(resolve_ssd_cache_dir(None, true, Some(&home)), None);
        let custom = PathBuf::from("/tmp/custom-cache");
        assert_eq!(
            resolve_ssd_cache_dir(Some(&custom), false, Some(&home)),
            Some((custom, false))
        );
    }

    #[test]
    fn auto_discovers_dflash_sibling_and_honors_no_dflash() {
        let root =
            std::env::temp_dir().join(format!("oxil_server_dflash_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let models_root = root.join("models");
        let model_dir = models_root
            .join("ukisai")
            .join("Swift-Qwen4-35B-A3B-MLX-4bit");
        let df_dir = models_root.join("RadixArk").join("Qwen4-35B-A3B-Dflash2");
        let wrong_df = models_root.join("Other").join("Qwen3-8B-Dflash2");
        let fake_named = models_root.join("Fake").join("Qwen4-dflash-base-model");
        assert!(std::fs::create_dir_all(&model_dir).is_ok());
        assert!(std::fs::create_dir_all(&df_dir).is_ok());
        assert!(std::fs::create_dir_all(&wrong_df).is_ok());
        assert!(std::fs::create_dir_all(&fake_named).is_ok());
        assert!(
            std::fs::write(
                df_dir.join("config.json"),
                r#"{"model_type":"qwen3","hidden_size":2048,"vocab_size":248320,"dflash_config":{"block_size":8}}"#
            )
            .is_ok()
        );
        assert!(std::fs::write(df_dir.join("model.safetensors"), b"stub").is_ok());
        assert!(
            std::fs::write(
                wrong_df.join("config.json"),
                r#"{"model_type":"qwen3","hidden_size":4096,"vocab_size":151936,"dflash_config":{"block_size":8}}"#
            )
            .is_ok()
        );
        assert!(std::fs::write(wrong_df.join("model.safetensors"), b"stub").is_ok());
        assert!(
            std::fs::write(
                fake_named.join("config.json"),
                r#"{"model_type":"qwen4_moe"}"#
            )
            .is_ok()
        );
        assert!(std::fs::write(fake_named.join("model.safetensors"), b"stub").is_ok());

        let block16_df = models_root.join("Glimmer").join("Muse-Glimmer-Dflash2");
        assert!(std::fs::create_dir_all(&block16_df).is_ok());
        assert!(
            std::fs::write(
                block16_df.join("config.json"),
                r#"{"model_type":"qwen3","hidden_size":2048,"vocab_size":248320,"dflash_config":{"block_size":16}}"#
            )
            .is_ok()
        );
        assert!(std::fs::write(block16_df.join("model.safetensors"), b"stub").is_ok());

        let found = resolve_dflash_dir(
            None,
            false,
            &model_dir,
            Some(2048),
            Some(248_320),
            Some(8),
            None,
        );
        assert!(found.as_ref().is_some_and(|(_, auto)| *auto));
        let found_canon = found.map(|(p, _)| std::fs::canonicalize(&p).unwrap_or(p));
        let df_canon = std::fs::canonicalize(&df_dir).unwrap_or(df_dir.clone());
        assert_eq!(found_canon, Some(df_canon));

        // Issue #64: Qwen4 (`max_block_size = Some(8)`) must skip `block_size: 16` drafters,
        // while Universal (`max_block_size = Some(16)`) accepts them.
        assert_eq!(
            resolve_dflash_dir(
                None,
                false,
                &block16_df.join("sibling"),
                Some(2048),
                Some(248_320),
                Some(8),
                None,
            ),
            None
        );
        assert!(
            resolve_dflash_dir(
                None,
                false,
                &block16_df.join("sibling"),
                Some(2048),
                Some(248_320),
                Some(16),
                None,
            )
            .is_some()
        );

        assert_eq!(
            resolve_dflash_dir(
                None,
                false,
                &model_dir,
                Some(9999),
                Some(248_320),
                Some(8),
                None
            ),
            None
        );
        assert_eq!(
            resolve_dflash_dir(
                None,
                true,
                &model_dir,
                Some(2048),
                Some(248_320),
                Some(8),
                None
            ),
            None
        );
        assert!(is_broad_or_system_dir(Path::new("/"), None));
        assert!(is_broad_or_system_dir(Path::new("/tmp"), None));
        assert!(is_broad_or_system_dir(&root, Some(&root)));

        let _ = std::fs::remove_dir_all(&root);
    }
}
