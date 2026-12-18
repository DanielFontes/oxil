//! Path helpers, executable discovery, and local MLX checkpoint scanning.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::checkpoint_info::{
    CheckpointFormat, CheckpointProbe, has_safetensors_weights, inspect_checkpoint_dir,
    inspect_fitq_preamble, list_fitq_files, parse_bits_label,
};
use crate::server::ServerConfig;

/// Returns the user's home directory from `HOME`.
pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from)
}

/// Expands a leading `~/` relative to `HOME`.
pub fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/") {
        home_dir().join(rest)
    } else if raw == "~" {
        home_dir()
    } else {
        PathBuf::from(raw)
    }
}

/// Returns `oxil`'s private CLI state directory (`~/.cache/oxil` or `OXIL_STATE_DIR`).
pub fn state_dir() -> PathBuf {
    std::env::var("OXIL_STATE_DIR")
        .ok()
        .filter(|v| !v.is_empty())
        .map_or_else(
            || home_dir().join(".cache").join("oxil"),
            |s| expand_tilde(&s),
        )
}

/// Locates `oxil-server` via `OXIL_BIN`, sibling binary, or `PATH`.
pub fn find_server_bin() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("OXIL_BIN")
        && !p.is_empty()
    {
        let path = expand_tilde(&p);
        if path.is_file() {
            return Ok(path);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("oxil-server");
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    if let Some(found) = find_in_path("oxil-server") {
        return Ok(found);
    }
    Err(
        "oxil-server binary not found. Build it with: cargo build --release --bin oxil --bin oxil-server"
            .to_owned(),
    )
}

/// Searches `PATH` (or an optional `<TOOL>_BIN` env override) for an executable binary.
pub fn find_tool_bin(name: &str, env_override: Option<&str>) -> Option<PathBuf> {
    if let Some(env_key) = env_override
        && let Ok(val) = std::env::var(env_key)
        && !val.is_empty()
    {
        let cand = expand_tilde(&val);
        if is_executable(&cand) {
            return Some(cand);
        }
    }
    find_in_path(name)
}

/// Searches `PATH` for an executable binary.
pub fn find_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(name);
        if is_executable(&cand) {
            return Some(cand);
        }
    }
    None
}

/// Searches `/Applications` and `~/Applications` (or an optional env override) for a macOS `.app` bundle.
pub fn find_macos_app(candidates: &[&str], env_override: Option<&str>) -> Option<PathBuf> {
    if let Some(env_key) = env_override
        && let Ok(val) = std::env::var(env_key)
        && !val.is_empty()
    {
        let cand = expand_tilde(&val);
        if cand.exists() {
            return Some(cand);
        }
    }
    let roots = [
        PathBuf::from("/Applications"),
        home_dir().join("Applications"),
    ];
    for root in &roots {
        for app_name in candidates {
            let cand = root.join(app_name);
            if cand.is_dir() {
                return Some(cand);
            }
        }
    }
    None
}

/// Returns true if `path` exists and has any execute bit set.
pub fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path).is_ok_and(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
}

/// Compares two optional paths after resolving symlinks and relative segments.
#[must_use]
pub fn same_path(a: Option<&Path>, b: Option<&Path>) -> bool {
    let (Some(a), Some(b)) = (a, b) else {
        return false;
    };
    let ca = fs::canonicalize(a).unwrap_or_else(|_| a.to_path_buf());
    let cb = fs::canonicalize(b).unwrap_or_else(|_| b.to_path_buf());
    ca == cb
}

/// Normalizes a checkpoint path override: accepts a model directory containing `config.json`
/// or a direct `*.fitq` file whose parent directory contains `config.json` and no conflicting weights.
pub fn normalize_checkpoint_path(raw: &Path) -> Result<PathBuf, String> {
    if raw.is_file() && raw.extension().and_then(|e| e.to_str()) == Some("fitq") {
        let parent = raw
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent.join("config.json").is_file() {
            return Err(format!(
                "FITQ folder {} does not contain config.json next to {}",
                parent.display(),
                raw.display()
            ));
        }
        if has_safetensors_weights(parent) {
            return Err(format!(
                "folder {} contains both .safetensors and {}; keep .fitq in its own model folder",
                parent.display(),
                raw.display()
            ));
        }
        let fitqs = list_fitq_files(parent);
        if fitqs.len() > 1 {
            return Err(format!(
                "ambiguous FITQ folder {} contains {} .fitq files; keep one .fitq file per model directory",
                parent.display(),
                fitqs.len()
            ));
        }
        if inspect_fitq_preamble(raw) != CheckpointFormat::FitqV1 {
            return Err(format!(
                "{} is not a valid FITQ v1.0 container",
                raw.display()
            ));
        }
        return Ok(fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf()));
    }
    if raw.join("config.json").is_file() || is_mistral5_dir(raw) {
        return Ok(fs::canonicalize(raw).unwrap_or_else(|_| raw.to_path_buf()));
    }
    Err(format!(
        "model directory {} does not contain config.json or Mistral 5 params.json+tekken.json",
        raw.display()
    ))
}

/// Returns `true` when `dir` is a Mistral 5 (`NemoChonk`) checkpoint directory (`params.json` + `tekken.json`).
#[must_use]
pub fn is_mistral5_dir(dir: &Path) -> bool {
    dir.join("params.json").is_file() && dir.join("tekken.json").is_file()
}

/// Resolves the target base checkpoint (`Qwen4` or `Mistral 5`) from CLI flag, env, or standard roots.
pub fn resolve_model_dir(cfg: &ServerConfig) -> Result<PathBuf, String> {
    if let Some(dir) = &cfg.model_dir {
        return normalize_checkpoint_path(dir);
    }
    list_qwen4_checkpoints()
        .into_iter()
        .next()
        .or_else(|| list_mistral5_checkpoints().into_iter().next())
        .ok_or_else(|| {
            "no supported Qwen4 or Mistral 5 checkpoint found in ~/models or ~/.lmstudio/models.\n\
             Pick one for your Mac with:\n  oxil setup\n\
             or download directly with `oxil models pull swift-qwen4` / `oxil models pull mistral5-q3`."
                .to_owned()
        })
}

/// Resolves an optional `DFlash2` companion draft checkpoint directory.
pub fn resolve_dflash_dir(cfg: &ServerConfig) -> Option<PathBuf> {
    if let Some(dir) = &cfg.dflash_dir {
        return dir.join("config.json").is_file().then(|| dir.clone());
    }
    list_dflash_checkpoints().into_iter().next()
}

/// Checks whether `haystack` contains `needle` at a non-digit boundary so `"16bit"` never
/// matches `"6bit"`, `"12bit"` never matches `"2bit"`, and `"18bit"` never matches `"8bit"`.
fn contains_token_non_digit_prefix(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let prev_is_digit = haystack[..idx]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_digit());
        if !prev_is_digit {
            return true;
        }
        start = idx + needle.len();
    }
    false
}

/// Computes the automatic discovery priority for a local `Qwen4` checkpoint given its basename,
/// inspected metadata, and the host's unified RAM tier (`None` falls back to balanced/4-bit).
///
/// Preserves the Strict Opt-In Rule: trellis packs (`oQh v2`, `.fitq`) always rank after standard
/// MLX affine checkpoints unless explicitly pinned via `oxil models use` or `--model-dir`.
#[must_use]
pub(crate) fn rank_qwen4_checkpoint(
    basename_lower: &str,
    probe: &CheckpointProbe,
    ram_gib: Option<u64>,
) -> u8 {
    if probe.format.is_unsupported() {
        return 10;
    }
    if matches!(
        probe.format,
        CheckpointFormat::OqhV2 | CheckpointFormat::FitqV1
    ) {
        return 9;
    }
    // Unquantized 41 GB BF16 PLE checkpoints (`-ngram-mtp`) cannot use PLE mmap on <= 80 GiB Macs.
    if probe.has_unquantized_ple && ram_gib.is_none_or(|g| g <= 80) {
        return 8;
    }

    let parsed_bits = probe.bits_label.as_deref().and_then(parse_bits_label);
    let is_mlx4 = contains_token_non_digit_prefix(basename_lower, "mlx-4bit")
        || contains_token_non_digit_prefix(basename_lower, "mlx-4-bit");
    let is_2bit = matches!(parsed_bits, Some(2))
        || contains_token_non_digit_prefix(basename_lower, "oq2.5e")
        || contains_token_non_digit_prefix(basename_lower, "oq2e")
        || contains_token_non_digit_prefix(basename_lower, "2.5bit")
        || contains_token_non_digit_prefix(basename_lower, "2.5-bit")
        || contains_token_non_digit_prefix(basename_lower, "2bit")
        || contains_token_non_digit_prefix(basename_lower, "2-bit");
    let is_3bit = matches!(parsed_bits, Some(3))
        || contains_token_non_digit_prefix(basename_lower, "oq3.5e")
        || contains_token_non_digit_prefix(basename_lower, "oq3e")
        || contains_token_non_digit_prefix(basename_lower, "3.5bit")
        || contains_token_non_digit_prefix(basename_lower, "3bit")
        || contains_token_non_digit_prefix(basename_lower, "3-bit");
    let is_4bit = is_mlx4
        || matches!(parsed_bits, Some(4))
        || contains_token_non_digit_prefix(basename_lower, "oq4e")
        || contains_token_non_digit_prefix(basename_lower, "4bit")
        || contains_token_non_digit_prefix(basename_lower, "4-bit");
    let is_6bit = matches!(parsed_bits, Some(6))
        || contains_token_non_digit_prefix(basename_lower, "oq6e")
        || contains_token_non_digit_prefix(basename_lower, "6bit")
        || contains_token_non_digit_prefix(basename_lower, "6-bit");
    let is_8bit = matches!(parsed_bits, Some(8))
        || contains_token_non_digit_prefix(basename_lower, "oq8e")
        || contains_token_non_digit_prefix(basename_lower, "8bit")
        || contains_token_non_digit_prefix(basename_lower, "8-bit");

    match ram_gib {
        // Compact (< 32 GiB) Macs: prioritize 2.5-bit / 3-bit so `oxil start` avoids swap.
        Some(g) if g > 0 && g < 32 => {
            if is_2bit {
                0
            } else if is_3bit {
                1
            } else if is_mlx4 {
                2
            } else if is_4bit {
                3
            } else if is_6bit {
                4
            } else if is_8bit {
                5
            } else {
                6
            }
        }
        // Studio 96+ GiB Macs: prefer highest precision (8-bit -> 6-bit -> 4-bit).
        Some(g) if g >= 96 => {
            if is_8bit {
                0
            } else if is_6bit {
                1
            } else if is_mlx4 {
                2
            } else if is_4bit {
                3
            } else if is_3bit {
                4
            } else if is_2bit {
                5
            } else {
                6
            }
        }
        // 32-95 GiB (or unknown RAM): prefer standard 4-bit (`mlx-4bit`, then `oq4e`).
        _ => {
            if is_mlx4 {
                0
            } else if is_4bit {
                1
            } else if is_6bit {
                2
            } else if is_3bit {
                3
            } else if is_2bit {
                4
            } else if is_8bit {
                5
            } else {
                6
            }
        }
    }
}

/// Scans standard checkpoint roots for all supported `Qwen4` MLX checkpoints.
pub fn list_qwen4_checkpoints() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for root in checkpoint_roots() {
        collect_checkpoints(&root, 3, &mut found, is_qwen4_checkpoint);
    }
    let ram_gib = unified_ram_bytes().map(|b| b / (1024 * 1024 * 1024));
    found.sort_by_cached_key(|p| {
        let base_lower = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let full_lower = p.to_string_lossy().to_ascii_lowercase();
        let probe = inspect_checkpoint_dir(p);
        let rank = rank_qwen4_checkpoint(&base_lower, &probe, ram_gib);
        (rank, full_lower)
    });
    dedup_paths(found)
}

/// Scans standard checkpoint roots for all `Mistral 5` (`NemoChonk`) checkpoints.
pub fn list_mistral5_checkpoints() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for root in checkpoint_roots() {
        collect_mistral5_checkpoints(&root, 3, &mut found);
    }
    let ram_gib = unified_ram_bytes().map(|b| b / (1024 * 1024 * 1024));
    found.sort_by_cached_key(|p| {
        let probe = inspect_checkpoint_dir(p);
        let rank = match (ram_gib, probe.format) {
            (Some(g), CheckpointFormat::Mistral5Mxfp4) if g >= 96 => 0u8,
            (_, CheckpointFormat::Mistral5Q3Mixed) => 1u8,
            (_, CheckpointFormat::Mistral5Fitq) => 2u8,
            _ => 3u8,
        };
        (rank, p.to_string_lossy().to_ascii_lowercase())
    });
    dedup_paths(found)
}

fn collect_mistral5_checkpoints(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if is_mistral5_dir(dir) {
        out.push(dir.to_path_buf());
        return;
    }
    if depth == 0 {
        return;
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                collect_mistral5_checkpoints(&entry.path(), depth - 1, out);
            }
        }
    }
}

/// Scans standard checkpoint roots for all `DFlash2` draft checkpoints.
pub fn list_dflash_checkpoints() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for root in checkpoint_roots() {
        collect_checkpoints(&root, 3, &mut found, is_dflash_checkpoint);
    }
    found.sort();
    dedup_paths(found)
}

/// Returns true if `dir` is a valid `DFlash2` draft checkpoint directory.
pub fn is_dflash_dir(dir: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    serde_json::from_str::<serde_json::Value>(&raw).is_ok_and(|val| is_dflash_checkpoint(dir, &val))
}

fn checkpoint_roots() -> [PathBuf; 2] {
    [
        home_dir().join("models"),
        home_dir().join(".lmstudio").join("models"),
    ]
}

fn dedup_paths(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut seen = Vec::with_capacity(paths.len());
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if !seen.contains(&canon) {
            seen.push(canon);
            out.push(p);
        }
    }
    out
}

fn collect_checkpoints(
    dir: &Path,
    depth: usize,
    out: &mut Vec<PathBuf>,
    pred: fn(&Path, &serde_json::Value) -> bool,
) {
    let cfg_path = dir.join("config.json");
    if cfg_path.is_file() {
        if let Ok(raw) = fs::read_to_string(&cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && pred(dir, &val)
        {
            out.push(dir.to_path_buf());
        }
        return;
    }
    if depth == 0 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_checkpoints(&path, depth - 1, out, pred);
        }
    }
}

fn is_qwen4_checkpoint(dir: &Path, val: &serde_json::Value) -> bool {
    if looks_like_dflash(dir, val) {
        return false;
    }
    let mt = val
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            val.get("text_config")
                .and_then(|t| t.get("model_type"))
                .and_then(serde_json::Value::as_str)
        })
        .unwrap_or("");
    mt.to_ascii_lowercase().contains("qwen4")
}

fn looks_like_dflash(dir: &Path, val: &serde_json::Value) -> bool {
    val.get("dflash_config").is_some()
        || val
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|s| s.to_ascii_lowercase().contains("dflash"))
        || dir
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.to_ascii_lowercase().contains("dflash"))
}

fn is_dflash_checkpoint(dir: &Path, val: &serde_json::Value) -> bool {
    if !looks_like_dflash(dir, val) {
        return false;
    }
    // Standalone `.fitq` drafters are out of scope for v0.1.7 (ADR 0003 §4); only auto-discover
    // safetensors DFlash2 checkpoints (preserving config-only test dirs with no `.fitq` files).
    has_safetensors_weights(dir) || list_fitq_files(dir).is_empty()
}

/// Returns true if process `pid` exists on this host.
pub fn pid_alive(pid: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    // SAFETY: `kill(pid, 0)` only checks process existence without delivering a signal.
    #[allow(unsafe_code)]
    let rc = unsafe { libc::kill(pid, 0) };
    rc == 0
}

/// Sends a POSIX signal to a validated positive PID.
pub fn send_signal(pid: i32, sig: i32) {
    if pid > 0 {
        // SAFETY: Standard POSIX signal delivery to a validated positive PID.
        #[allow(unsafe_code)]
        let _ = unsafe { libc::kill(pid, sig) };
    }
}

/// Builds a [`Command`] preferring a fixed macOS system path when present so headless SSH,
/// `launchd`, and router daemons with a stripped `$PATH` (omitting `/usr/sbin`) still succeed.
pub fn system_cmd(abs_path: &str, fallback: &str) -> Command {
    if Path::new(abs_path).is_file() {
        Command::new(abs_path)
    } else {
        Command::new(fallback)
    }
}

/// Returns the PID listening on TCP `port`, if any.
pub fn lsof_listener_pid(port: u16) -> Option<i32> {
    let out = system_cmd("/usr/sbin/lsof", "lsof")
        .args([&format!("-tiTCP:{port}"), "-sTCP:LISTEN"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .and_then(|l| l.trim().parse::<i32>().ok())
}

/// Reads the last `lines` lines from a log file.
pub fn read_log_tail(path: &Path, lines: usize) -> String {
    let Ok(raw) = fs::read_to_string(path) else {
        return String::new();
    };
    let all: Vec<&str> = raw.lines().collect();
    let start = all.len().saturating_sub(lines);
    all[start..].join("\n")
}

#[cfg(target_os = "macos")]
fn sysctlbyname_string(key: &str) -> Option<String> {
    use std::ffi::CString;

    let cname = CString::new(key).ok()?;
    let mut len: libc::size_t = 0;
    // SAFETY: Standard macOS `sysctlbyname` size query with valid NUL-terminated key.
    #[allow(unsafe_code)]
    let rc_size = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            std::ptr::null_mut(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc_size != 0 || len == 0 || len > 4096 {
        return None;
    }
    let mut buf = vec![0u8; len];
    // SAFETY: `buf` is allocated to `len` bytes matching the preceding `sysctlbyname` query.
    #[allow(unsafe_code)]
    let rc_val = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr().cast::<libc::c_void>(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc_val != 0 || len == 0 {
        return None;
    }
    buf.truncate(len);
    // Reject binary integer keys (e.g. `hw.memsize`) that are not NUL-terminated ASCII strings.
    if buf.last() != Some(&0) {
        return None;
    }
    while buf.last() == Some(&0) {
        buf.pop();
    }
    let s = String::from_utf8(buf).ok()?;
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b < 0x20 && b != b'\t') {
        return None;
    }
    Some(trimmed.to_owned())
}

#[cfg(target_os = "macos")]
fn sysctlbyname_u64(key: &str) -> Option<u64> {
    use std::ffi::CString;

    let cname = CString::new(key).ok()?;
    let mut val: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `sysctlbyname` writes an 8-byte `u64` into `val` when returning 0.
    #[allow(unsafe_code)]
    let rc = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            (&raw mut val).cast::<libc::c_void>(),
            &raw mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && len == std::mem::size_of::<u64>() && val > 0).then_some(val)
}

/// Reads a macOS `sysctl` string key via native `sysctlbyname`, falling back to `/usr/sbin/sysctl`.
pub fn sysctl_string(key: &str) -> Option<String> {
    #[cfg(target_os = "macos")]
    if let Some(val) = sysctlbyname_string(key) {
        return Some(val);
    }
    let out = system_cmd("/usr/sbin/sysctl", "sysctl")
        .args(["-n", key])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!s.is_empty()).then_some(s)
}

/// Returns total unified RAM in bytes via native `sysctlbyname("hw.memsize")` with `/usr/sbin/sysctl` fallback.
pub fn unified_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    if let Some(bytes) = sysctlbyname_u64("hw.memsize") {
        return Some(bytes);
    }
    let out = system_cmd("/usr/sbin/sysctl", "sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<u64>()
        .ok()
}

/// Returns macOS product version (e.g., `26.6.2`) via `kern.osproductversion` or `/usr/bin/sw_vers`.
pub fn macos_version() -> Option<String> {
    if let Some(v) = sysctl_string("kern.osproductversion") {
        return Some(v);
    }
    let out = system_cmd("/usr/bin/sw_vers", "sw_vers")
        .arg("-productVersion")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!s.is_empty()).then_some(s)
}

/// Recursively sums file sizes under `dir` (non-following symlinks).
pub fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_file() {
            total = total.saturating_add(meta.len());
        } else if meta.is_dir() {
            total = total.saturating_add(dir_size_bytes(&entry.path()));
        }
    }
    total
}

/// Formats a byte count cleanly in `B`, `KB`, `MB`, or `GB` (binary GiB/MiB units).
#[allow(clippy::cast_precision_loss)]
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_qwen4_checkpoints_by_mac_ram_tier_while_keeping_trellis_opt_in() {
        let mk = |format: CheckpointFormat, bits: Option<&str>, unq_ple: bool| CheckpointProbe {
            format,
            bits_label: bits.map(str::to_owned),
            has_vision: false,
            has_mtp: false,
            has_unquantized_ple: unq_ple,
        };
        let p4 = mk(CheckpointFormat::StandardAffine, Some("4-bit"), false);
        let p25 = mk(CheckpointFormat::StandardAffine, Some("2.5-bit"), false);
        let p8 = mk(CheckpointFormat::StandardAffine, Some("8-bit"), false);
        let p16 = mk(CheckpointFormat::StandardAffine, None, false);
        let p_unq = mk(CheckpointFormat::StandardAffine, Some("4-bit"), true);
        let p_oqh = mk(CheckpointFormat::OqhV2, Some("2.5-bit"), false);
        let p_fitq = mk(CheckpointFormat::FitqV1, Some("4.00bpw"), false);

        let q4 = "swift-qwen4-35b-a3b-mlx-4bit";
        let q25 = "qwen4-35b-a3b-oq2.5e-mtp";
        let q8 = "swift-qwen4-35b-a3b-oq8e-mtp";

        // 16 GB & 24 GB Macs prefer 2.5-bit affine over 4-bit; trellis stays opt-in.
        assert!(
            rank_qwen4_checkpoint(q25, &p25, Some(16)) < rank_qwen4_checkpoint(q4, &p4, Some(16))
        );
        assert!(
            rank_qwen4_checkpoint(q25, &p25, Some(24)) < rank_qwen4_checkpoint(q4, &p4, Some(24))
        );
        assert!(
            rank_qwen4_checkpoint(q4, &p4, Some(24))
                < rank_qwen4_checkpoint("qwen4-oq2.5h", &p_oqh, Some(24))
        );

        // 64 GB Mac prefers 4-bit Swift over 8-bit, 2.5-bit, and unquantized BF16 PLE.
        assert!(
            rank_qwen4_checkpoint(q4, &p4, Some(64)) < rank_qwen4_checkpoint(q8, &p8, Some(64))
        );
        assert!(
            rank_qwen4_checkpoint(q4, &p4, Some(64)) < rank_qwen4_checkpoint(q25, &p25, Some(64))
        );
        assert!(
            rank_qwen4_checkpoint(q4, &p4, Some(64))
                < rank_qwen4_checkpoint("qwen4-ngram-mtp", &p_unq, Some(64))
        );

        // 128 GB Studio prefers 8-bit over 4-bit, while trellis stays opt-in.
        assert!(
            rank_qwen4_checkpoint(q8, &p8, Some(128)) < rank_qwen4_checkpoint(q4, &p4, Some(128))
        );
        assert!(
            rank_qwen4_checkpoint(q4, &p4, Some(128))
                < rank_qwen4_checkpoint("qwen4-fitq", &p_fitq, Some(128))
        );

        // Numeric prefix collision checks: 16bit / 12bit / 18bit must NOT match 6bit / 2bit / 8bit.
        assert_eq!(rank_qwen4_checkpoint("qwen4-bf16bit", &p16, Some(128)), 6);
        assert_eq!(rank_qwen4_checkpoint("qwen4-12bit", &p16, Some(24)), 6);
        assert_eq!(rank_qwen4_checkpoint("qwen4-18bit", &p16, Some(128)), 6);
        // Config-derived `bits_label` works even when the folder was renamed cleanly.
        assert_eq!(rank_qwen4_checkpoint("my-custom-model", &p8, Some(128)), 0);
    }
}
