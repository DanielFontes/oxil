//! CLI entrypoint for `oxil-server`.

use std::error::Error;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, ValueEnum};
use oxil_backend::{ByteBudget, ComputeBackend, MlxAbiStatus, MlxBackend};
use oxil_engine::{
    EngineConfig, InferenceEngine, MemoryGuard, MemoryGuardConfig, default_hot_checkpoints,
    default_hot_pool_bytes, default_hot_pool_slots, default_memory_ceiling, physical_memory_bytes,
};
use oxil_models::{
    KvQuantMode, ModelArchitecture, ModelConfig, PleOffloadMode, ReasoningEffort,
    ResolvedPleBacking, ResolvedVisionMode, VisionMode, discover_model_dirs,
};
use oxil_server::{AppState, ServerDefaults, build_router};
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

    /// Live KV cache quantization mode (`tq4` recommended for 500K-1M context, or `bf16`).
    #[arg(long, value_enum, default_value_t = KvQuantArg::Tq4)]
    kv_quant: KvQuantArg,

    /// PLE n-gram table storage (`auto`: mmap on <=40 GiB Macs, `ram`: keep in GPU RAM, `mmap`: stream from SSD).
    #[arg(long, value_enum, default_value_t = PleOffloadArg::Auto)]
    ple_offload: PleOffloadArg,

    /// Compact quantized PLE row LRU cache budget in MiB when `mmap` offload is active (`0` disables cache).
    #[arg(long, default_value_t = 32)]
    ple_cache_mb: usize,

    /// Vision tower (`~893 MB` BF16 ViT) residency (`auto`/`lazy`: load on first image & evict when idle/tight, `eager`: keep resident, `off`: disable).
    #[arg(long, value_enum, default_value_t = VisionArg::Auto)]
    vision: VisionArg,

    /// Optional `NVMe` SSD cache directory for tiered persistent `HYPIC-Qwen4` chunks.
    #[arg(long)]
    ssd_cache_dir: Option<PathBuf>,

    /// Maximum `NVMe` SSD cache size in GiB before LRU eviction (`0` disables cap).
    #[arg(long, default_value_t = 12)]
    ssd_max_gb: u64,

    /// Maximum tokens per semantic chunk when splitting oversized messages (`>= 512`).
    #[arg(long, default_value_t = 4096)]
    chunk_tokens: usize,

    /// Disable native `Lightning MTP` (`k = 1`) lossless speculative decoding.
    #[arg(long, default_value_t = false)]
    no_mtp: bool,

    /// Optional `DFlash2` companion draft checkpoint directory (e.g. `Qwen4-35B-A3B-Dflash2`).
    #[arg(long)]
    dflash_dir: Option<PathBuf>,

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

    /// Default `presence_penalty` when requests omit `presence_penalty` (default: 0.0).
    #[arg(long, allow_hyphen_values = true)]
    default_presence_penalty: Option<f32>,

    /// Default reasoning effort (`off`, `low`, `high`, `xhigh`) when requests omit thinking flags.
    #[arg(long)]
    default_reasoning: Option<String>,
}

fn expand_tilde(path: &Path) -> PathBuf {
    if let Some(s) = path.to_str()
        && let Some(rest) = s.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    path.to_path_buf()
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn resolve_checkpoint_dir(root: &Path) -> Result<PathBuf, String> {
    let (effective_root, is_direct_fitq) = oxil_models::split_fitq_file_path(root);
    if is_direct_fitq && !root.is_file() {
        return Err(format!(
            "FITQ checkpoint file not found: {}",
            root.display()
        ));
    }
    if effective_root.join("config.json").is_file() {
        let cfg = ModelConfig::from_dir(effective_root)
            .map_err(|e| format!("invalid checkpoint at {}: {e}", effective_root.display()))?;
        return match cfg.architecture {
            ModelArchitecture::Qwen4Moe(_) => Ok(if is_direct_fitq {
                root.to_path_buf()
            } else {
                effective_root.to_path_buf()
            }),
            ModelArchitecture::Unsupported { model_type } => Err(format!(
                "unsupported architecture `{model_type}` at {}. oxil v0.1 supports `qwen4_moe` MLX checkpoints (e.g. `hf download lmstudio-community/Qwen4-35B-A3B-MLX-4bit`).",
                effective_root.display()
            )),
        };
    }
    let mut skipped = Vec::new();
    for dir in discover_model_dirs(root) {
        if let Ok(cfg) = ModelConfig::from_dir(&dir) {
            match cfg.architecture {
                ModelArchitecture::Qwen4Moe(_) => return Ok(dir),
                ModelArchitecture::Unsupported { model_type } => {
                    skipped.push(format!("{} ({model_type})", cfg.model_id));
                }
            }
        }
    }
    let skipped_note = if skipped.is_empty() {
        String::new()
    } else {
        format!(" Found non-Qwen4 models: {}.", skipped.join(", "))
    };
    Err(format!(
        "no `qwen4_moe` checkpoint found under {}.{} Download one via `hf download lmstudio-community/Qwen4-35B-A3B-MLX-4bit` and pass `--model-dir <path>`.",
        root.display(),
        skipped_note
    ))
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
    let cli = Cli::parse();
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
    let ssd_cache_dir = cli.ssd_cache_dir.as_deref().map(expand_tilde);
    let dflash_dir = cli.dflash_dir.as_deref().map(expand_tilde);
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
    let resolved_ple = ple_offload.resolve(phys_ram);
    let min_recommended_ram = match resolved_ple {
        ResolvedPleBacking::Ram => 42 * 1024 * 1024 * 1024,
        ResolvedPleBacking::Mmap => 24 * 1024 * 1024 * 1024,
    };
    if phys_ram > 0 && phys_ram < min_recommended_ram {
        warn!(
            system_ram_gib = phys_ram / (1024 * 1024 * 1024),
            ple_offload = resolved_ple.as_label(),
            "Qwen4-35B-A3B 4-bit requires ~23 GiB with PLE mmap offload (~34 GiB in RAM mode)"
        );
    }
    let memory_guard = MemoryGuard::new(MemoryGuardConfig::with_ceiling(ceiling));
    let kv_mode = match cli.kv_quant {
        KvQuantArg::Tq4 => KvQuantMode::TurboQuant4,
        KvQuantArg::Bf16 => KvQuantMode::Bf16,
    };

    let (engine, mlx_version) = if cli.no_load {
        let backend = MlxBackend::new()?;
        (None, backend.version())
    } else {
        let ckpt = resolve_checkpoint_dir(&model_root)?;
        info!(
            checkpoint = %ckpt.display(),
            ?kv_mode,
            ple_offload = resolved_ple.as_label(),
            ple_cache_mb = cli.ple_cache_mb,
            ?ssd_cache_dir,
            system_ram_gib = phys_ram / (1024 * 1024 * 1024),
            memory_ceiling_gib = ceiling.as_bytes() / (1024 * 1024 * 1024),
            hot_pool_mib = hot_pool_bytes / (1024 * 1024),
            hot_pool_slots = hot_pool_max_slots,
            hot_pool_checkpoints = hot_pool_max_checkpoints,
            allow_local_media,
            "loading Qwen4 model + Metal shader warmup"
        );
        if dflash_dir.is_none() {
            info!(
                "DFlash2 not configured; pass --dflash-dir <path-to-Qwen4-35B-A3B-Dflash2> for ~2x lossless speculative decode"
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
            dflash_q8: !cli.no_dflash_q8,
            allow_local_media,
            hot_pool_bytes,
            hot_pool_max_slots,
            hot_pool_max_checkpoints,
            memory_guard,
        })?;
        let info_meta = eng.model_info();
        info!(
            model = %info_meta.model_id,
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

    let state = Arc::new(AppState {
        model_dir: oxil_models::split_fitq_file_path(&model_root)
            .0
            .to_path_buf(),
        memory_guard,
        mlx_version: mlx_version.clone(),
        engine,
        defaults,
    });

    let addr: SocketAddr = format!("{}:{}", cli.host, cli.port).parse()?;
    let listener = TcpListener::bind(addr).await?;
    info!(%addr, %mlx_version, "oxil-server listening (OpenAI /v1/chat/completions + Anthropic /v1/messages)");
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
