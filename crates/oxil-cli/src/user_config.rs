//! Persistent user configuration (`~/.config/oxil/config.json`) managed via `oxil config`.

use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::checkpoint_info::{inspect_checkpoint_dir, parse_bits_label};
use crate::discover::{
    expand_tilde, home_dir, normalize_checkpoint_path, resolve_dflash_dir, resolve_model_dir,
    unified_ram_bytes,
};
use crate::profiles::format_ple_resolution_for_model;
use crate::server::{ServerConfig, parse_env_bool};
use crate::update;

/// Persistent overrides stored in `~/.config/oxil/config.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct UserConfig {
    /// Pinned MLX model directory override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_dir: Option<String>,
    /// Pinned `DFlash2` draft checkpoint directory override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dflash_dir: Option<String>,
    /// Disable `DFlash2` auto-discovery.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_dflash: Option<bool>,
    /// Disable bundled `MTP` head (`--no-mtp`; enables `DFlash2`-only mode saving ~0.5-1.6 GiB RAM).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_mtp: Option<bool>,
    /// Bind host (default `127.0.0.1`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// Bind port (default `8080`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    /// Live KV cache quantization (`tq4` or `bf16`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_quant: Option<String>,
    /// PLE n-gram table storage (`auto`, `ram`, or `mmap`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ple_offload: Option<String>,
    /// Compact quantized PLE row cache size in MiB when `mmap` is active (`0` disables cache).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ple_cache_mb: Option<usize>,
    /// Vision tower (`~893 MB` BF16 ViT) residency policy (`auto`, `eager`, `lazy`, or `off`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<String>,
    /// `NVMe` SSD cache directory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ssd_cache_dir: Option<String>,
    /// `NVMe` SSD cache cap in GiB (`0` disables cap).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ssd_max_gb: Option<u64>,
    /// Maximum tokens per semantic chunk (`>= 512`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_tokens: Option<usize>,
    /// Memory ceiling override in GiB (`None` = auto via `sysctl hw.memsize`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_ceiling_gib: Option<u64>,
    /// Allow local media paths on non-loopback binds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_local_media: Option<bool>,
    /// Default reasoning effort (`off`, `low`, `high`, `xhigh`) when client omits thinking flags.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Default sampling temperature override (`None` = Qwen4 official `1.0` think / `0.7` direct).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Default nucleus `top_p` override (`None` = Qwen4 official `0.95` think / `0.8` direct).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Default `top_k` override (`None` = Qwen4 official `20`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Default `presence_penalty` override (`None` = Qwen4 official `0.0` think / `1.5` direct).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    /// Opt-in daily GitHub Releases check in interactive `oxil` CLI commands (default: `false` / offline).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub check_updates: Option<bool>,
}

/// Returns the user config path (`OXIL_CONFIG_PATH` or `~/.config/oxil/config.json`).
pub fn config_path() -> PathBuf {
    std::env::var("OXIL_CONFIG_PATH")
        .ok()
        .filter(|v| !v.is_empty())
        .map_or_else(
            || home_dir().join(".config").join("oxil").join("config.json"),
            |s| expand_tilde(&s),
        )
}

/// Loads `~/.config/oxil/config.json` (or returns empty defaults if absent).
pub fn load() -> UserConfig {
    let Ok(raw) = fs::read_to_string(config_path()) else {
        return UserConfig::default();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

/// Atomically writes `cfg` to `~/.config/oxil/config.json`.
pub fn save(cfg: &UserConfig) -> Result<(), String> {
    let path = config_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let body = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("failed to serialize config: {e}"))?
        + "\n";
    let tmp = path.with_extension("json.oxil.tmp");
    fs::write(&tmp, body).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, &path).map_err(|e| format!("cannot rename {}: {e}", path.display()))
}

/// Prints the active `oxil` settings table (with value + origin: `default`, `config`, `env`).
pub fn cmd_show(active: &ServerConfig) {
    let file_cfg = load();
    println!("oxil config ({})\n", config_path().display());
    println!("  {:<20} {:<10} VALUE", "KEY", "SOURCE");
    println!("  {:<20} {:<10} -----", "---", "------");
    for (k, v, origin) in build_server_rows(active, &file_cfg) {
        println!("  {k:<20} {origin:<10} {v}");
    }
    for (k, v, origin) in build_sampling_rows(active, &file_cfg) {
        println!("  {k:<20} {origin:<10} {v}");
    }
    let upd_state = update::update_check_state(&file_cfg);
    println!(
        "  {:<20} {:<10} {}",
        "check_updates",
        upd_state.source_label(),
        upd_state.display_value()
    );
    println!(
        "\nChange any key: `oxil config set <key> <value>` · Reset one: `oxil config unset <key>`"
    );
    println!(
        "Note: run `oxil restart` after changing server settings while oxil-server is running."
    );
}

fn build_server_rows(
    active: &ServerConfig,
    file_cfg: &UserConfig,
) -> Vec<(&'static str, String, &'static str)> {
    let active_model_path = active
        .model_dir
        .clone()
        .or_else(|| resolve_model_dir(active).ok());
    let active_model_bits = active_model_path
        .as_deref()
        .and_then(|p| inspect_checkpoint_dir(p).bits_label)
        .and_then(|l| parse_bits_label(&l));
    let model_val =
        active_model_path.map_or_else(|| "(not found)".to_owned(), |p| p.display().to_string());
    let dflash_val = if active.no_dflash {
        "(disabled)".to_owned()
    } else {
        active
            .dflash_dir
            .clone()
            .or_else(|| resolve_dflash_dir(active))
            .map_or_else(|| "(none)".to_owned(), |p| p.display().to_string())
    };
    let mem_val = active
        .memory_ceiling_gib
        .map_or_else(|| "auto (~85% RAM)".to_owned(), |g| format!("{g} GiB"));
    vec![
        (
            "model_dir",
            model_val,
            src("OXIL_MODEL_DIR", file_cfg.model_dir.is_some()),
        ),
        (
            "dflash_dir",
            dflash_val,
            src("OXIL_DFLASH_DIR", file_cfg.dflash_dir.is_some()),
        ),
        (
            "no_dflash",
            active.no_dflash.to_string(),
            src_bool("OXIL_NO_DFLASH", file_cfg.no_dflash.is_some()),
        ),
        (
            "no_mtp",
            active.no_mtp.to_string(),
            src_bool("OXIL_NO_MTP", file_cfg.no_mtp.is_some()),
        ),
        (
            "host",
            active.host.clone(),
            src("OXIL_HOST", file_cfg.host.is_some()),
        ),
        (
            "port",
            active.port.to_string(),
            src("OXIL_PORT", file_cfg.port.is_some()),
        ),
        (
            "kv_quant",
            active.kv_quant.clone(),
            src("OXIL_KV_QUANT", file_cfg.kv_quant.is_some()),
        ),
        (
            "ple_offload",
            format_ple_resolution_for_model(
                &active.ple_offload,
                unified_ram_bytes().map(|b| b / (1024 * 1024 * 1024)),
                active_model_bits,
            ),
            src("OXIL_PLE_OFFLOAD", file_cfg.ple_offload.is_some()),
        ),
        (
            "ple_cache_mb",
            format!("{} MiB", active.ple_cache_mb),
            src("OXIL_PLE_CACHE_MB", file_cfg.ple_cache_mb.is_some()),
        ),
        (
            "vision",
            active.vision.clone(),
            src("OXIL_VISION", file_cfg.vision.is_some()),
        ),
        (
            "ssd_cache_dir",
            active.cache_dir.display().to_string(),
            src("OXIL_SSD_CACHE_DIR", file_cfg.ssd_cache_dir.is_some()),
        ),
        (
            "ssd_max_gb",
            format!("{} GiB", active.ssd_max_gb),
            src("OXIL_SSD_MAX_GB", file_cfg.ssd_max_gb.is_some()),
        ),
        (
            "chunk_tokens",
            active.chunk_tokens.to_string(),
            src("OXIL_CHUNK_TOKENS", file_cfg.chunk_tokens.is_some()),
        ),
        (
            "memory_ceiling_gib",
            mem_val,
            src(
                "OXIL_MEMORY_CEILING_GIB",
                file_cfg.memory_ceiling_gib.is_some(),
            ),
        ),
        (
            "allow_local_media",
            active.allow_local_media.to_string(),
            src_bool(
                "OXIL_ALLOW_LOCAL_MEDIA",
                file_cfg.allow_local_media.is_some(),
            ),
        ),
    ]
}

fn build_sampling_rows(
    active: &ServerConfig,
    file_cfg: &UserConfig,
) -> Vec<(&'static str, String, &'static str)> {
    let reason = active
        .default_reasoning
        .clone()
        .unwrap_or_else(|| "high (official default; client-controlled)".to_owned());
    let temp = active.default_temperature.map_or_else(
        || "auto (Qwen4: 1.0 think / 0.7 direct)".to_owned(),
        |v| format!("{v:.2}"),
    );
    let top_p = active.default_top_p.map_or_else(
        || "auto (Qwen4: 0.95 think / 0.80 direct)".to_owned(),
        |v| format!("{v:.2}"),
    );
    let top_k = active
        .default_top_k
        .map_or_else(|| "auto (Qwen4: 20)".to_owned(), |v| v.to_string());
    let presence_penalty = active.default_presence_penalty.map_or_else(
        || "auto (Qwen4: 0.0 think / 1.5 direct)".to_owned(),
        |v| format!("{v:.2}"),
    );
    vec![
        (
            "reasoning",
            reason,
            src("OXIL_DEFAULT_REASONING", file_cfg.reasoning.is_some()),
        ),
        (
            "temperature",
            temp,
            src("OXIL_DEFAULT_TEMPERATURE", file_cfg.temperature.is_some()),
        ),
        (
            "top_p",
            top_p,
            src("OXIL_DEFAULT_TOP_P", file_cfg.top_p.is_some()),
        ),
        (
            "top_k",
            top_k,
            src("OXIL_DEFAULT_TOP_K", file_cfg.top_k.is_some()),
        ),
        (
            "presence_penalty",
            presence_penalty,
            src(
                "OXIL_DEFAULT_PRESENCE_PENALTY",
                file_cfg.presence_penalty.is_some(),
            ),
        ),
    ]
}

/// Validates and persists a single setting into `~/.config/oxil/config.json`.
pub fn cmd_set(key: &str, value: &str) -> Result<(), String> {
    let mut cfg = load();
    let k = key.trim().to_ascii_lowercase().replace('-', "_");
    match k.as_str() {
        "model_dir" => {
            let expanded = expand_tilde(value.trim());
            let norm = normalize_checkpoint_path(&expanded)?;
            cfg.model_dir = Some(norm.display().to_string());
        }
        "dflash_dir" => cfg.dflash_dir = Some(validate_checkpoint_dir(value)?),
        "no_dflash" => cfg.no_dflash = Some(parse_bool(value)?),
        "no_mtp" => cfg.no_mtp = Some(parse_bool(value)?),
        "host" => cfg.host = Some(value.trim().to_owned()),
        "port" => cfg.port = Some(parse_num(value, "port")?),
        "kv_quant" => cfg.kv_quant = Some(parse_enum(value, "kv_quant", &["tq4", "bf16"])?),
        "ple_offload" => {
            cfg.ple_offload = Some(parse_enum(value, "ple_offload", &["auto", "ram", "mmap"])?);
        }
        "ple_cache_mb" => cfg.ple_cache_mb = Some(parse_num(value, "ple_cache_mb")?),
        "vision" => {
            cfg.vision = Some(parse_enum(
                value,
                "vision",
                &["auto", "eager", "lazy", "off"],
            )?);
        }
        "ssd_cache_dir" => cfg.ssd_cache_dir = Some(expand_tilde(value).display().to_string()),
        "ssd_max_gb" => cfg.ssd_max_gb = Some(parse_num(value, "ssd_max_gb")?),
        "chunk_tokens" => {
            let n: usize = parse_num(value, "chunk_tokens")?;
            if n < 512 {
                return Err("chunk_tokens must be >= 512".to_owned());
            }
            cfg.chunk_tokens = Some(n);
        }
        "memory_ceiling_gib" => {
            cfg.memory_ceiling_gib = Some(parse_num(value, "memory_ceiling_gib")?);
        }
        "allow_local_media" => cfg.allow_local_media = Some(parse_bool(value)?),
        "reasoning" => {
            cfg.reasoning = Some(parse_enum(
                value,
                "reasoning",
                &["off", "low", "medium", "high", "xhigh", "max"],
            )?);
        }
        "temperature" => {
            let v: f32 = parse_num(value, "temperature")?;
            if !v.is_finite() || v < 0.0 {
                return Err("temperature must be >= 0.0".to_owned());
            }
            cfg.temperature = Some(v);
        }
        "top_p" => {
            let v: f32 = parse_num(value, "top_p")?;
            if !v.is_finite() || v <= 0.0 || v > 1.0 {
                return Err("top_p must be in (0.0, 1.0]".to_owned());
            }
            cfg.top_p = Some(v);
        }
        "top_k" => cfg.top_k = Some(parse_num(value, "top_k")?),
        "presence_penalty" => {
            let v: f32 = parse_num(value, "presence_penalty")?;
            if !v.is_finite() || !(-2.0..=2.0).contains(&v) {
                return Err("presence_penalty must be in [-2.0, 2.0]".to_owned());
            }
            cfg.presence_penalty = Some(v);
        }
        "check_updates" => cfg.check_updates = Some(parse_bool(value)?),
        _ => {
            return Err(format!(
                "unknown config key '{key}'. Run `oxil config show` to list all keys."
            ));
        }
    }
    save(&cfg)?;
    println!("Saved {k} = {value} in {}", config_path().display());
    if k == "reasoning" && cfg.reasoning.as_deref() == Some("off") && cfg.presence_penalty.is_none()
    {
        println!(
            "Note: Qwen4 non-thinking mode automatically applies presence_penalty = 1.5 \
             (official Qwen4 default to prevent repetition loops). Override via `oxil config set presence_penalty <val>`."
        );
    }
    Ok(())
}

/// Clears a single setting override back to auto/default.
pub fn cmd_unset(key: &str) -> Result<(), String> {
    let mut cfg = load();
    let k = key.trim().to_ascii_lowercase().replace('-', "_");
    match k.as_str() {
        "model_dir" => cfg.model_dir = None,
        "dflash_dir" => cfg.dflash_dir = None,
        "no_dflash" => cfg.no_dflash = None,
        "no_mtp" => cfg.no_mtp = None,
        "host" => cfg.host = None,
        "port" => cfg.port = None,
        "kv_quant" => cfg.kv_quant = None,
        "ple_offload" => cfg.ple_offload = None,
        "ple_cache_mb" => cfg.ple_cache_mb = None,
        "vision" => cfg.vision = None,
        "ssd_cache_dir" => cfg.ssd_cache_dir = None,
        "ssd_max_gb" => cfg.ssd_max_gb = None,
        "chunk_tokens" => cfg.chunk_tokens = None,
        "memory_ceiling_gib" => cfg.memory_ceiling_gib = None,
        "allow_local_media" => cfg.allow_local_media = None,
        "reasoning" => cfg.reasoning = None,
        "temperature" => cfg.temperature = None,
        "top_p" => cfg.top_p = None,
        "top_k" => cfg.top_k = None,
        "presence_penalty" => cfg.presence_penalty = None,
        "check_updates" => cfg.check_updates = None,
        _ => {
            return Err(format!(
                "unknown config key '{key}'. Run `oxil config show` to list all keys."
            ));
        }
    }
    save(&cfg)?;
    println!("Cleared override '{k}' (back to auto/default).");
    Ok(())
}

/// Removes `~/.config/oxil/config.json`, restoring all defaults.
pub fn cmd_reset() -> Result<(), String> {
    let path = config_path();
    if path.is_file() {
        fs::remove_file(&path).map_err(|e| format!("cannot remove {}: {e}", path.display()))?;
        println!(
            "Removed {} (all settings reset to defaults).",
            path.display()
        );
    } else {
        println!(
            "Already at defaults (no config file at {}).",
            path.display()
        );
    }
    Ok(())
}

fn src(env_key: &str, in_file: bool) -> &'static str {
    if std::env::var(env_key).is_ok_and(|v| !v.is_empty()) {
        "env"
    } else if in_file {
        "config"
    } else {
        "default"
    }
}

pub(crate) fn src_bool(env_key: &str, in_file: bool) -> &'static str {
    if parse_env_bool(env_key).is_some() {
        "env"
    } else if in_file {
        "config"
    } else {
        "default"
    }
}

fn validate_checkpoint_dir(raw: &str) -> Result<String, String> {
    let p = expand_tilde(raw);
    if !p.join("config.json").is_file() {
        return Err(format!("{} does not contain config.json", p.display()));
    }
    Ok(p.display().to_string())
}

fn parse_num<T: std::str::FromStr>(raw: &str, label: &str) -> Result<T, String> {
    raw.parse::<T>()
        .map_err(|_| format!("invalid {label} '{raw}'"))
}

fn parse_enum(raw: &str, label: &str, allowed: &[&str]) -> Result<String, String> {
    let v = raw.trim().to_ascii_lowercase();
    if allowed.contains(&v.as_str()) {
        Ok(v)
    } else {
        Err(format!(
            "invalid {label} '{raw}' (expected: {})",
            allowed.join(" | ")
        ))
    }
}

fn parse_bool(raw: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!("invalid boolean '{raw}' (expected: true | false)")),
    }
}
