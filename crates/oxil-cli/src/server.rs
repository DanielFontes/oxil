//! Background `oxil-server` lifecycle (`start`, `stop`, `status`, `logs`, `serve`).

use std::fs::{self, OpenOptions};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::client::{self, ServerEndpoint};
use crate::discover::{
    expand_tilde, find_server_bin, home_dir, is_mistral5_dir, lsof_listener_pid, pid_alive,
    read_log_tail, resolve_model_dir, send_signal,
};
use crate::mlx::inject_mlx_library_path;
use crate::update;
use crate::user_config;

/// Runtime options controlling how `oxil` starts or probes `oxil-server`.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Bind host (default `127.0.0.1`).
    pub host: String,
    /// Bind port (default `8080`).
    pub port: u16,
    /// Optional explicit MLX model directory override.
    pub model_dir: Option<PathBuf>,
    /// Optional explicit `DFlash2` draft directory override.
    pub dflash_dir: Option<PathBuf>,
    /// Disable `DFlash2` auto-discovery.
    pub no_dflash: bool,
    /// Disable bundled `MTP` speculative head (`--no-mtp`, saves ~0.5-1.6 GiB RAM in `DFlash2`-only mode).
    pub no_mtp: bool,
    /// Live KV cache quantization mode (`tq4` or `bf16`).
    pub kv_quant: String,
    /// PLE n-gram table storage (`auto`, `ram`, or `mmap`).
    pub ple_offload: String,
    /// Compact quantized PLE row LRU cache budget in MiB when `mmap` is active.
    pub ple_cache_mb: usize,
    /// Vision tower residency policy (`auto`, `eager`, `lazy`, or `off`).
    pub vision: String,
    /// Semantic chunk token cap (default `4096`).
    pub chunk_tokens: usize,
    /// `NVMe` SSD cache quota in GiB (default `12`).
    pub ssd_max_gb: u64,
    /// `NVMe` SSD cache + PID/log directory.
    pub cache_dir: PathBuf,
    /// Optional memory ceiling override in GiB (`None` = auto ~85% unified RAM).
    pub memory_ceiling_gib: Option<u64>,
    /// Allow local media paths on non-loopback binds.
    pub allow_local_media: bool,
    /// Optional default reasoning effort override (`off`, `low`, `high`, `xhigh`).
    pub default_reasoning: Option<String>,
    /// Optional default sampling temperature override.
    pub default_temperature: Option<f32>,
    /// Optional default nucleus `top_p` override.
    pub default_top_p: Option<f32>,
    /// Optional default `top_k` override.
    pub default_top_k: Option<usize>,
    /// Optional default `presence_penalty` override.
    pub default_presence_penalty: Option<f32>,
}

impl ServerConfig {
    /// Builds configuration using precedence: CLI flags -> `OXIL_*` env -> `~/.config/oxil/config.json` -> defaults.
    pub fn from_env(
        host: Option<String>,
        port: Option<u16>,
        model_dir: Option<PathBuf>,
        dflash_dir: Option<PathBuf>,
        no_dflash: bool,
        no_mtp: bool,
    ) -> Self {
        let saved = user_config::load();
        let env_str = |k: &str| {
            std::env::var(k)
                .ok()
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
        };
        let host = host
            .or_else(|| env_str("OXIL_HOST"))
            .or(saved.host)
            .unwrap_or_else(|| "127.0.0.1".to_owned());
        let port = port
            .or_else(|| env_str("OXIL_PORT").and_then(|s| s.parse().ok()))
            .or(saved.port)
            .unwrap_or(8080);
        let model_dir = model_dir
            .map(|p| expand_tilde(&p.display().to_string()))
            .or_else(|| env_str("OXIL_MODEL_DIR").map(|s| expand_tilde(&s)))
            .or_else(|| saved.model_dir.map(|s| expand_tilde(&s)));
        let cli_has_dflash_dir = dflash_dir.is_some();
        let dflash_dir = dflash_dir
            .map(|p| expand_tilde(&p.display().to_string()))
            .or_else(|| env_str("OXIL_DFLASH_DIR").map(|s| expand_tilde(&s)))
            .or_else(|| saved.dflash_dir.map(|s| expand_tilde(&s)));
        let no_dflash = if no_dflash {
            true
        } else if cli_has_dflash_dir {
            // Explicit CLI `--dflash-dir <path>` overrides saved `no_dflash: true` in config.json.
            false
        } else {
            parse_env_bool("OXIL_NO_DFLASH").unwrap_or_else(|| saved.no_dflash.unwrap_or(false))
        };
        let no_mtp = no_mtp
            || parse_env_bool("OXIL_NO_MTP").unwrap_or_else(|| saved.no_mtp.unwrap_or(false));
        let kv_quant = env_str("OXIL_KV_QUANT")
            .or(saved.kv_quant)
            .unwrap_or_else(|| "tq4".to_owned());
        let ple_offload = env_str("OXIL_PLE_OFFLOAD")
            .or(saved.ple_offload)
            .map_or_else(|| "auto".to_owned(), |s| s.trim().to_ascii_lowercase());
        let ple_cache_mb = env_str("OXIL_PLE_CACHE_MB")
            .and_then(|s| s.parse().ok())
            .or(saved.ple_cache_mb)
            .unwrap_or(32);
        let vision = env_str("OXIL_VISION")
            .or(saved.vision)
            .map_or_else(|| "auto".to_owned(), |s| s.trim().to_ascii_lowercase());
        let chunk_tokens = env_str("OXIL_CHUNK_TOKENS")
            .and_then(|s| s.parse().ok())
            .or(saved.chunk_tokens)
            .unwrap_or(4096);
        let ssd_max_gb = env_str("OXIL_SSD_MAX_GB")
            .and_then(|s| s.parse().ok())
            .or(saved.ssd_max_gb)
            .unwrap_or(12);
        let cache_dir = env_str("OXIL_SSD_CACHE_DIR")
            .or(saved.ssd_cache_dir)
            .map_or_else(
                || home_dir().join(".cache").join("oxil-hypic"),
                |s| expand_tilde(&s),
            );
        let memory_ceiling_gib = env_str("OXIL_MEMORY_CEILING_GIB")
            .and_then(|s| s.parse().ok())
            .or(saved.memory_ceiling_gib);
        let allow_local_media = parse_env_bool("OXIL_ALLOW_LOCAL_MEDIA")
            .unwrap_or_else(|| saved.allow_local_media.unwrap_or(false));
        let default_reasoning = env_str("OXIL_DEFAULT_REASONING").or(saved.reasoning);
        let default_temperature = env_str("OXIL_DEFAULT_TEMPERATURE")
            .and_then(|s| s.parse().ok())
            .or(saved.temperature);
        let default_top_p = env_str("OXIL_DEFAULT_TOP_P")
            .and_then(|s| s.parse().ok())
            .or(saved.top_p);
        let default_top_k = env_str("OXIL_DEFAULT_TOP_K")
            .and_then(|s| s.parse().ok())
            .or(saved.top_k);
        let default_presence_penalty = env_str("OXIL_DEFAULT_PRESENCE_PENALTY")
            .and_then(|s| s.parse().ok())
            .or(saved.presence_penalty);
        Self {
            host,
            port,
            model_dir,
            dflash_dir,
            no_dflash,
            no_mtp,
            kv_quant,
            ple_offload,
            ple_cache_mb,
            vision,
            chunk_tokens,
            ssd_max_gb,
            cache_dir,
            memory_ceiling_gib,
            allow_local_media,
            default_reasoning,
            default_temperature,
            default_top_p,
            default_top_k,
            default_presence_penalty,
        }
    }

    /// PID file path for background `oxil-server` scoped to `self.port`.
    pub fn pid_file(&self) -> PathBuf {
        if self.port == 8080 {
            self.cache_dir.join("oxil-server.pid")
        } else {
            self.cache_dir
                .join(format!("oxil-server-{}.pid", self.port))
        }
    }

    /// Log file path for background `oxil-server`.
    pub fn log_file(&self) -> PathBuf {
        self.cache_dir.join("server.log")
    }

    /// Telemetry JSONL path written by `oxil-server`.
    pub fn telemetry_file(&self) -> PathBuf {
        self.cache_dir.join("telemetry.jsonl")
    }

    /// Base HTTP URL without trailing slash.
    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }
}

/// Returns the PID of a process listening on `cfg.port` (or tracked in `cfg.pid_file()`).
pub fn running_pid(cfg: &ServerConfig) -> Option<i32> {
    if let Some(pid) = lsof_listener_pid(cfg.port) {
        return Some(pid);
    }
    if let Ok(raw) = fs::read_to_string(cfg.pid_file())
        && let Ok(pid) = raw.trim().parse::<i32>()
        && pid_alive(pid)
    {
        return Some(pid);
    }
    None
}

/// Returns true if `/health` responds with HTTP 200.
pub fn server_healthy(cfg: &ServerConfig) -> bool {
    client::get_health(&cfg.host, cfg.port).is_ok()
}

/// Ensures `oxil-server` is running and healthy, starting it in the background if needed.
pub fn ensure_running(cfg: &ServerConfig) -> Result<ServerEndpoint, String> {
    if !server_healthy(cfg) {
        cmd_start(cfg, &[], true)?;
    }
    client::resolve_endpoint(&cfg.host, cfg.port)
}

/// Starts `oxil-server` detached in the background and waits for `/health`.
pub fn cmd_start(cfg: &ServerConfig, extra_args: &[String], to_stderr: bool) -> Result<(), String> {
    fs::create_dir_all(&cfg.cache_dir).map_err(|e| format!("cannot create cache dir: {e}"))?;
    if let Some(pid) = running_pid(cfg) {
        if server_healthy(cfg) {
            if !to_stderr {
                println!("oxil is already running (PID {pid}) on {}", cfg.base_url());
                let _ = cmd_status(cfg);
            }
            return Ok(());
        }
        return Err(format!(
            "port {} is already in use by PID {pid} (not answering /health)",
            cfg.port
        ));
    }

    let bin = find_server_bin()?;
    let args = build_server_args(cfg, extra_args)?;
    let log = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(cfg.log_file())
        .map_err(|e| format!("cannot open log file {}: {e}", cfg.log_file().display()))?;
    let log_err = log
        .try_clone()
        .map_err(|e| format!("cannot clone log handle: {e}"))?;

    if to_stderr {
        eprintln!("Starting oxil-server on {}...", cfg.base_url());
    } else {
        println!("Starting oxil-server on {}...", cfg.base_url());
    }

    let mut cmd = Command::new(&bin);
    inject_mlx_library_path(&mut cmd);
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err));
    // SAFETY: `setsid()` is async-signal-safe and detaches `oxil-server` into its own
    // session so closing the launching terminal or subshell never kills the daemon.
    #[allow(unsafe_code)]
    unsafe {
        cmd.pre_exec(|| {
            let _ = libc::setsid();
            Ok(())
        });
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", bin.display()))?;

    let pid = child.id();
    let _ = fs::write(cfg.pid_file(), format!("{pid}\n"));

    let deadline = Instant::now() + Duration::from_secs(120);
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            let _ = fs::remove_file(cfg.pid_file());
            let tail = read_log_tail(&cfg.log_file(), 20);
            return Err(format!(
                "oxil-server exited early ({status}). Last log lines:\n{tail}"
            ));
        }
        if server_healthy(cfg) {
            if to_stderr {
                eprintln!("oxil ready (PID {pid}) on {}", cfg.base_url());
            } else {
                println!("oxil ready (PID {pid}) on {}", cfg.base_url());
                let _ = cmd_status(cfg);
            }
            return Ok(());
        }
        thread::sleep(Duration::from_millis(250));
    }
    Err(format!(
        "oxil-server startup timed out (inspect {})",
        cfg.log_file().display()
    ))
}

/// Gracefully stops the background `oxil-server` (`SIGINT` so `NVMe` SSD cache flushes cleanly).
pub fn cmd_stop(cfg: &ServerConfig) {
    let Some(pid) = running_pid(cfg) else {
        let _ = fs::remove_file(cfg.pid_file());
        println!("oxil is already stopped.");
        return;
    };
    println!("Stopping oxil-server (PID {pid}, flushing SSD cache)...");
    send_signal(pid, libc::SIGINT);
    for _ in 0..60 {
        if !pid_alive(pid) {
            let _ = fs::remove_file(cfg.pid_file());
            println!("oxil stopped.");
            return;
        }
        thread::sleep(Duration::from_millis(250));
    }
    send_signal(pid, libc::SIGKILL);
    let _ = fs::remove_file(cfg.pid_file());
    println!("oxil stopped (forced).");
}

/// Formats live vision residency state for `oxil status` and `oxil status --watch`.
pub(crate) fn format_vision_status(h: &client::HealthInfo) -> &'static str {
    match (h.vision_mode.as_deref(), h.vision_resident) {
        (Some("lazy"), Some(true)) => "lazy(resident)",
        (Some("lazy"), Some(false)) => "lazy(idle)",
        (Some("lazy"), None) => "lazy",
        (Some("eager"), _) => "eager",
        (Some("off"), _) => "off",
        _ => {
            if h.vision_loaded {
                "true"
            } else {
                "false"
            }
        }
    }
}

/// Prints live status from `/health`.
pub fn cmd_status(cfg: &ServerConfig) -> Result<(), String> {
    let Some(pid) = running_pid(cfg) else {
        println!("oxil: stopped (port {} free)", cfg.port);
        return Err("stopped".to_owned());
    };
    if let Ok(h) = client::get_health(&cfg.host, cfg.port) {
        #[allow(clippy::cast_precision_loss)]
        let gb = h.phys_footprint_bytes as f64 / 1e9;
        let model = h.loaded_model.as_deref().unwrap_or("none");
        let kv = h.kv_mode.as_deref().unwrap_or("n/a");
        let ple = h.ple_offload.as_deref().unwrap_or("n/a");
        let ctx = h
            .max_context_tokens
            .map_or_else(|| "n/a".to_owned(), |n| format!("{}K", n / 1024));
        let vis = format_vision_status(&h);
        let backend = h
            .decode_backend
            .as_deref()
            .map_or_else(String::new, |b| format!(" | backend={b}"));
        if h.is_mistral5() {
            println!(
                "oxil: running (PID {pid}) | model={model}{backend} | ctx={ctx} | kv={kv} | \
                 vision={vis} | mtp={} | ram={gb:.2} GB",
                h.mtp_loaded
            );
        } else {
            println!(
                "oxil: running (PID {pid}) | model={model}{backend} | ctx={ctx} | kv={kv} | ple={ple} | \
                 vision={vis} | dflash={} | mtp={} | ram={gb:.2} GB",
                h.dflash_loaded, h.mtp_loaded
            );
        }
        if let Some(splash) = &h.splash_m1 {
            println!("{}", splash.summary());
        }
        if let Some(msg) =
            update::server_version_mismatch(h.version.as_deref(), update::CURRENT_VERSION)
        {
            println!("Note: {msg}");
        }
    } else {
        println!("oxil: starting (PID {pid})...");
    }
    Ok(())
}

/// Replaces the current process with `tail -n 40 -f <server.log>`.
pub fn cmd_logs(cfg: &ServerConfig) -> Result<(), String> {
    fs::create_dir_all(&cfg.cache_dir).map_err(|e| format!("cannot create cache dir: {e}"))?;
    let _ = OpenOptions::new()
        .create(true)
        .append(true)
        .open(cfg.log_file());
    let err = crate::discover::system_cmd("/usr/bin/tail", "tail")
        .args(["-n", "40", "-f"])
        .arg(cfg.log_file())
        .exec();
    Err(format!("failed to exec tail: {err}"))
}

/// Runs `oxil-server` directly in the foreground.
pub fn cmd_serve(cfg: &ServerConfig, extra_args: &[String]) -> Result<(), String> {
    let bin = find_server_bin()?;
    let args = build_server_args(cfg, extra_args)?;
    let mut cmd = Command::new(&bin);
    inject_mlx_library_path(&mut cmd);
    let err = cmd.args(&args).exec();
    Err(format!("failed to exec {}: {err}", bin.display()))
}

/// Parses a boolean environment variable (`1|true|yes|on` / `0|false|no|off`), trimming whitespace.
pub(crate) fn parse_env_bool(key: &str) -> Option<bool> {
    let raw = std::env::var(key).ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn has_cli_flag(extra_args: &[String], flag: &str) -> bool {
    extra_args.iter().any(|arg| {
        arg == flag
            || arg
                .strip_prefix(flag)
                .is_some_and(|rest| rest.starts_with('='))
    })
}

/// Returns `true` when `dflash_dir` is geometry- and `block_size`-compatible with `model_dir`.
///
/// Prevents a `block_size = 16` Universal/Glimmer drafter pinned in `~/.config/oxil/config.json`
/// from crashing `Qwen4` boot (`DFlash2 block_size 16 must be in 2..=8`, Issue #64).
pub(crate) fn dflash_matches_model(
    dflash_dir: &std::path::Path,
    model_dir: &std::path::Path,
) -> bool {
    let Ok(df_raw) = fs::read_to_string(dflash_dir.join("config.json")) else {
        return false;
    };
    let Ok(df_val) = serde_json::from_str::<serde_json::Value>(&df_raw) else {
        return false;
    };
    let Some(df_cfg) = df_val.get("dflash_config") else {
        return false;
    };
    let Ok(m_raw) = fs::read_to_string(model_dir.join("config.json")) else {
        if let Some(mh) = crate::gguf_pull::inspect_gguf_hidden_size(model_dir)
            && let Some(dh) = df_val
                .get("hidden_size")
                .and_then(serde_json::Value::as_u64)
        {
            return mh == dh;
        }
        return true;
    };
    let Ok(m_val) = serde_json::from_str::<serde_json::Value>(&m_raw) else {
        return true;
    };
    let get_u64 = |v: &serde_json::Value, key: &str| {
        v.get(key).and_then(serde_json::Value::as_u64).or_else(|| {
            v.get("text_config")
                .and_then(|t| t.get(key))
                .and_then(serde_json::Value::as_u64)
        })
    };
    if let (Some(mh), Some(dh)) = (
        get_u64(&m_val, "hidden_size"),
        get_u64(&df_val, "hidden_size"),
    ) && mh != dh
    {
        return false;
    }
    if let (Some(mv), Some(dv)) = (
        get_u64(&m_val, "vocab_size"),
        get_u64(&df_val, "vocab_size"),
    ) && mv != dv
    {
        return false;
    }
    let mt = m_val
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            m_val
                .get("text_config")
                .and_then(|t| t.get("model_type"))
                .and_then(serde_json::Value::as_str)
        })
        .unwrap_or("");
    if mt.to_ascii_lowercase().contains("qwen4") {
        let blk = df_cfg
            .get("block_size")
            .or_else(|| df_val.get("block_size"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(8);
        if !(2..=8).contains(&blk) {
            return false;
        }
    }
    true
}

pub(crate) fn build_server_args(
    cfg: &ServerConfig,
    extra_args: &[String],
) -> Result<Vec<String>, String> {
    let model_dir = resolve_model_dir(cfg)?;
    let mut args = vec![
        "--model-dir".to_owned(),
        model_dir.to_string_lossy().into_owned(),
        "--host".to_owned(),
        cfg.host.clone(),
        "--port".to_owned(),
        cfg.port.to_string(),
        "--kv-quant".to_owned(),
        cfg.kv_quant.clone(),
        "--ssd-max-gb".to_owned(),
        cfg.ssd_max_gb.to_string(),
        "--chunk-tokens".to_owned(),
        cfg.chunk_tokens.to_string(),
    ];
    if !has_cli_flag(extra_args, "--ssd-cache-dir") && !has_cli_flag(extra_args, "--no-ssd-cache") {
        args.extend([
            "--ssd-cache-dir".to_owned(),
            cfg.cache_dir.to_string_lossy().into_owned(),
        ]);
    }
    let is_m5 = is_mistral5_dir(&model_dir);
    if !is_m5 && !has_cli_flag(extra_args, "--ple-offload") {
        args.extend(["--ple-offload".to_owned(), cfg.ple_offload.clone()]);
    }
    if !is_m5 && !has_cli_flag(extra_args, "--ple-cache-mb") {
        args.extend(["--ple-cache-mb".to_owned(), cfg.ple_cache_mb.to_string()]);
    }
    if !has_cli_flag(extra_args, "--vision") {
        args.extend(["--vision".to_owned(), cfg.vision.clone()]);
    }
    if !is_m5
        && cfg.no_dflash
        && !has_cli_flag(extra_args, "--no-dflash")
        && !has_cli_flag(extra_args, "--dflash-dir")
    {
        args.push("--no-dflash".to_owned());
    } else if !is_m5
        && !cfg.no_dflash
        && !has_cli_flag(extra_args, "--no-dflash")
        && !has_cli_flag(extra_args, "--dflash-dir")
        && let Some(ref df) = cfg.dflash_dir
        && dflash_matches_model(df, &model_dir)
    {
        args.push("--dflash-dir".to_owned());
        args.push(df.to_string_lossy().into_owned());
    }
    if cfg.no_mtp && !has_cli_flag(extra_args, "--no-mtp") {
        args.push("--no-mtp".to_owned());
    }
    if cfg.allow_local_media {
        args.push("--allow-local-media".to_owned());
    }
    if let Some(mem) = cfg.memory_ceiling_gib {
        args.extend(["--memory-ceiling-gib".to_owned(), mem.to_string()]);
    }
    if let Some(ref r) = cfg.default_reasoning {
        args.extend(["--default-reasoning".to_owned(), r.clone()]);
    }
    if let Some(t) = cfg.default_temperature {
        args.extend(["--default-temperature".to_owned(), t.to_string()]);
    }
    if let Some(p) = cfg.default_top_p {
        args.extend(["--default-top-p".to_owned(), p.to_string()]);
    }
    if let Some(k) = cfg.default_top_k {
        args.extend(["--default-top-k".to_owned(), k.to_string()]);
    }
    if let Some(pp) = cfg.default_presence_penalty {
        args.extend(["--default-presence-penalty".to_owned(), pp.to_string()]);
    }
    args.extend(extra_args.iter().cloned());
    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_server_args_forwards_no_dflash_and_avoids_extra_arg_conflicts() {
        let _env_lock = crate::tests::ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root =
            std::env::temp_dir().join(format!("oxil_cli_nodflash_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let model_dir = root.join("Swift-Qwen4-35B-A3B-MLX-4bit");
        let df_dir = root.join("Qwen4-35B-A3B-Dflash2");
        assert!(std::fs::create_dir_all(&model_dir).is_ok());
        assert!(std::fs::create_dir_all(&df_dir).is_ok());
        assert!(std::fs::write(model_dir.join("config.json"), "{}").is_ok());
        assert!(
            std::fs::write(
                df_dir.join("config.json"),
                r#"{"dflash_config":{"block_size":8}}"#
            )
            .is_ok()
        );

        let mut cfg =
            ServerConfig::from_env(None, None, Some(model_dir), Some(df_dir), true, false);
        cfg.no_dflash = true;
        let args = build_server_args(&cfg, &[]).unwrap_or_default();
        assert!(args.iter().any(|a| a == "--no-dflash"));
        assert!(!args.iter().any(|a| a == "--dflash-dir"));

        // Explicit `--dflash-dir` in extra args suppresses `--no-dflash`.
        let extra = vec!["--dflash-dir".to_owned(), "/tmp/df".to_owned()];
        let args_override = build_server_args(&cfg, &extra).unwrap_or_default();
        assert!(!args_override.iter().any(|a| a == "--no-dflash"));
        assert!(args_override.iter().any(|a| a == "--dflash-dir"));

        // Explicit `--no-dflash` in extra args suppresses auto-emitted `--dflash-dir`.
        cfg.no_dflash = false;
        let args_extra_nodf =
            build_server_args(&cfg, &["--no-dflash".to_owned()]).unwrap_or_default();
        assert!(args_extra_nodf.iter().any(|a| a == "--no-dflash"));
        assert!(!args_extra_nodf.iter().any(|a| a == "--dflash-dir"));

        // Explicit `--no-ssd-cache` or `--ssd-cache-dir` suppresses duplicate default `--ssd-cache-dir`.
        let args_nossd =
            build_server_args(&cfg, &["--no-ssd-cache".to_owned()]).unwrap_or_default();
        assert!(args_nossd.iter().any(|a| a == "--no-ssd-cache"));
        assert!(!args_nossd.iter().any(|a| a == "--ssd-cache-dir"));
        let args_custom_ssd = build_server_args(
            &cfg,
            &["--ssd-cache-dir".to_owned(), "/tmp/custom-ssd".to_owned()],
        )
        .unwrap_or_default();
        assert_eq!(
            args_custom_ssd
                .iter()
                .filter(|a| a.as_str() == "--ssd-cache-dir")
                .count(),
            1
        );

        cfg.default_presence_penalty = Some(1.5);
        let args_pp = build_server_args(&cfg, &[]).unwrap_or_default();
        assert!(
            args_pp
                .windows(2)
                .any(|w| w == ["--default-presence-penalty", "1.5"])
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn build_server_args_skips_incompatible_dflash_block16_for_qwen4_issue_64() {
        let _env_lock = crate::tests::ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = std::env::temp_dir().join(format!("oxil_cli_issue64_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let qwen4_dir = root.join("Swift-Qwen4-35B-A3B-MLX-4bit");
        let glimmer_df = root.join("Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit");
        assert!(std::fs::create_dir_all(&qwen4_dir).is_ok());
        assert!(std::fs::create_dir_all(&glimmer_df).is_ok());
        assert!(
            std::fs::write(
                qwen4_dir.join("config.json"),
                r#"{"model_type":"qwen4_moe","hidden_size":2048,"vocab_size":248320}"#
            )
            .is_ok()
        );
        assert!(
            std::fs::write(
                glimmer_df.join("config.json"),
                r#"{"model_type":"qwen3","hidden_size":6656,"vocab_size":202048,"dflash_config":{"block_size":16}}"#
            )
            .is_ok()
        );
        let cfg =
            ServerConfig::from_env(None, None, Some(qwen4_dir), Some(glimmer_df), false, false);
        let args = build_server_args(&cfg, &[]).unwrap_or_default();
        assert!(
            !args.iter().any(|a| a == "--dflash-dir"),
            "incompatible Glimmer block_size=16 drafter must not be forwarded to Qwen4: {args:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
