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
    KvQuantMode, M5HotPoolConfig, Mistral5Config, Mistral5KvMode, ModelArchitecture, ModelConfig,
    PleOffloadMode, ReasoningEffort, ResolvedPleBacking, ResolvedVisionMode, VisionMode,
    discover_model_dirs,
};
use oxil_server::{AppState, ServerDefaults, build_router, serve_mistral5};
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

    /// Optional `DFlash2` companion draft checkpoint directory (auto-discovered in sibling/`~/models`/`~/.lmstudio/models` if omitted).
    #[arg(long)]
    dflash_dir: Option<PathBuf>,

    /// Disable `DFlash2` companion draft auto-discovery and loading.
    #[arg(long, default_value_t = false, conflicts_with = "dflash_dir")]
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

    /// Default `presence_penalty` when requests omit `presence_penalty` (default: 0.0).
    #[arg(long, allow_hyphen_values = true)]
    default_presence_penalty: Option<f32>,

    /// Default reasoning effort (`off`, `low`, `high`, `xhigh`) when requests omit thinking flags.
    #[arg(long)]
    default_reasoning: Option<String>,

    /// Maximum concurrent streams decoded in a continuous batch (auto-scaled by unified RAM if omitted).
    #[arg(long)]
    max_batch_size: Option<usize>,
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

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn has_safetensors_file(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    })
}

fn has_fitq_file(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        path.is_file()
            && path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("fitq"))
    })
}

fn is_broad_or_system_dir(dir: &Path, home: Option<&Path>) -> bool {
    let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    for sys in [
        "/",
        "/Users",
        "/Volumes",
        "/tmp",
        "/private",
        "/private/tmp",
        "/var",
        "/private/var",
    ] {
        let sc = std::fs::canonicalize(sys).unwrap_or_else(|_| PathBuf::from(sys));
        if canon == sc {
            return true;
        }
    }
    if let Some(h) = home {
        let hc = std::fs::canonicalize(h).unwrap_or_else(|_| h.to_path_buf());
        if canon == hc || canon == hc.join("Library") {
            return true;
        }
    }
    false
}

fn is_valid_dflash_checkpoint(
    dir: &Path,
    expected_hidden: Option<usize>,
    expected_vocab: Option<usize>,
) -> bool {
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file() || !has_safetensors_file(dir) {
        return false;
    }
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    if val.get("dflash_config").is_none() {
        return false;
    }
    if let (Some(exp_h), Some(got_h)) = (
        expected_hidden,
        val.get("hidden_size")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok()),
    ) && got_h != exp_h
    {
        return false;
    }
    if let (Some(exp_v), Some(got_v)) = (
        expected_vocab,
        val.get("vocab_size")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok()),
    ) && got_v != exp_v
    {
        return false;
    }
    true
}

fn scan_dflash_dirs(
    dir: &Path,
    depth: usize,
    expected_hidden: Option<usize>,
    expected_vocab: Option<usize>,
    out: &mut Vec<PathBuf>,
) {
    if is_valid_dflash_checkpoint(dir, expected_hidden, expected_vocab) {
        out.push(dir.to_path_buf());
        return;
    }
    if depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_dflash_dirs(&path, depth - 1, expected_hidden, expected_vocab, out);
        }
    }
}

/// Resolves `DFlash2` draft directory: explicit `--dflash-dir`, or auto-discovered compatible
/// companion near `model_ckpt` / standard model roots unless `--no-dflash` is set.
/// Returns `(path, auto_discovered)`.
fn resolve_dflash_dir(
    cli_dir: Option<&Path>,
    no_dflash: bool,
    model_ckpt: &Path,
    expected_hidden: Option<usize>,
    expected_vocab: Option<usize>,
    home: Option<&Path>,
) -> Option<(PathBuf, bool)> {
    if no_dflash {
        return None;
    }
    if let Some(dir) = cli_dir {
        return Some((expand_tilde(dir), false));
    }
    let raw_ckpt = oxil_models::split_fitq_file_path(model_ckpt).0;
    let ckpt_dir = std::fs::canonicalize(raw_ckpt).unwrap_or_else(|_| {
        if raw_ckpt.is_relative() {
            std::env::current_dir()
                .map_or_else(|_| raw_ckpt.to_path_buf(), |cwd| cwd.join(raw_ckpt))
        } else {
            raw_ckpt.to_path_buf()
        }
    });
    let mut roots: Vec<(PathBuf, usize)> = Vec::new();
    if let Some(parent) = ckpt_dir.parent().filter(|p| !p.as_os_str().is_empty())
        && !is_broad_or_system_dir(parent, home)
    {
        roots.push((parent.to_path_buf(), 2));
        let is_std_root = home.is_some_and(|h| {
            let pc = std::fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
            let m1 = std::fs::canonicalize(h.join("models")).unwrap_or_else(|_| h.join("models"));
            let m2 = std::fs::canonicalize(h.join(".lmstudio").join("models"))
                .unwrap_or_else(|_| h.join(".lmstudio").join("models"));
            pc == m1 || pc == m2
        });
        if !is_std_root
            && let Some(grandparent) = parent.parent().filter(|p| !p.as_os_str().is_empty())
            && !is_broad_or_system_dir(grandparent, home)
        {
            roots.push((grandparent.to_path_buf(), 2));
        }
    }
    if let Some(h) = home {
        roots.push((h.join("models"), 3));
        roots.push((h.join(".lmstudio").join("models"), 3));
    }
    // Track maximum scanned depth per canonical root so a shallow scan never shadows a deeper one.
    let mut scanned_depth: Vec<(PathBuf, usize)> = Vec::new();
    for (root, depth) in roots {
        if !root.is_dir() {
            continue;
        }
        let canon = std::fs::canonicalize(&root).unwrap_or(root);
        if scanned_depth
            .iter()
            .any(|(seen, d)| seen == &canon && *d >= depth)
        {
            continue;
        }
        scanned_depth.push((canon.clone(), depth));
        let mut found = Vec::new();
        scan_dflash_dirs(&canon, depth, expected_hidden, expected_vocab, &mut found);
        found.sort();
        if let Some(first) = found.into_iter().next() {
            return Some((first, true));
        }
    }
    None
}

/// Resolves the `HYPIC-Qwen4` tiered `NVMe` SSD cache directory, defaulting to `~/.cache/oxil-hypic`
/// unless `--no-ssd-cache` is passed. Returns `(path, is_default)`.
fn resolve_ssd_cache_dir(
    cli_dir: Option<&Path>,
    no_ssd_cache: bool,
    home: Option<&Path>,
) -> Option<(PathBuf, bool)> {
    if no_ssd_cache {
        return None;
    }
    if let Some(dir) = cli_dir {
        return Some((expand_tilde(dir), false));
    }
    home.map(|h| (h.join(".cache").join("oxil-hypic"), true))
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
    let home = home_dir();
    let ssd_resolved = resolve_ssd_cache_dir(
        cli.ssd_cache_dir.as_deref(),
        cli.no_ssd_cache,
        home.as_deref(),
    );
    let ssd_cache_dir = ssd_resolved.as_ref().map(|(p, _)| p.clone());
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
            build_server_defaults(&cli),
        )
        .await;
    }

    let (engine, mlx_version) = if cli.no_load {
        let backend = MlxBackend::new()?;
        info!(gpu = %backend.gpu_capabilities().summary_line(), "Metal Direct runtime initialized");
        (None, backend.version())
    } else {
        let backend_probe = MlxBackend::new()?;
        info!(gpu = %backend_probe.gpu_capabilities().summary_line(), "Metal Direct runtime initialized");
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

#[cfg(test)]
mod tests {
    use super::*;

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

        let found = resolve_dflash_dir(None, false, &model_dir, Some(2048), Some(248_320), None);
        assert!(found.as_ref().is_some_and(|(_, auto)| *auto));
        let found_canon = found.map(|(p, _)| std::fs::canonicalize(&p).unwrap_or(p));
        let df_canon = std::fs::canonicalize(&df_dir).unwrap_or(df_dir.clone());
        assert_eq!(found_canon, Some(df_canon));

        assert_eq!(
            resolve_dflash_dir(None, false, &model_dir, Some(9999), Some(248_320), None),
            None
        );
        assert_eq!(
            resolve_dflash_dir(None, true, &model_dir, Some(2048), Some(248_320), None),
            None
        );
        assert!(is_broad_or_system_dir(Path::new("/"), None));
        assert!(is_broad_or_system_dir(Path::new("/tmp"), None));
        assert!(is_broad_or_system_dir(&root, Some(&root)));

        let _ = std::fs::remove_dir_all(&root);
    }
}
