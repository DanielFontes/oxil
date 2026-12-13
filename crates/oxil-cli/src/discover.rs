//! Path helpers, executable discovery, and local MLX checkpoint scanning.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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

/// Resolves the target `Qwen4` MLX checkpoint directory from CLI flag, env, or standard roots.
pub fn resolve_model_dir(cfg: &ServerConfig) -> Result<PathBuf, String> {
    if let Some(dir) = &cfg.model_dir {
        if dir.join("config.json").is_file() {
            return Ok(dir.clone());
        }
        return Err(format!(
            "model directory {} does not contain config.json",
            dir.display()
        ));
    }
    list_qwen4_checkpoints().into_iter().next().ok_or_else(|| {
        "no supported Qwen4 MLX checkpoint found in ~/models or ~/.lmstudio/models.\n\
         Pick one for your Mac with:\n  oxil setup\n\
         or download directly with `oxil models pull swift-qwen4` / pass --model-dir <path>."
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

/// Scans standard checkpoint roots for all supported `Qwen4` MLX checkpoints.
pub fn list_qwen4_checkpoints() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for root in checkpoint_roots() {
        collect_checkpoints(&root, 3, &mut found, is_qwen4_checkpoint);
    }
    found.sort_by_key(|p| {
        let lower = p.to_string_lossy().to_ascii_lowercase();
        let rank = if lower.contains("mlx-4bit") {
            0
        } else if lower.contains("oq4e") {
            1
        } else {
            2
        };
        (rank, lower)
    });
    dedup_paths(found)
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
    if is_dflash_checkpoint(dir, val) {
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

fn is_dflash_checkpoint(dir: &Path, val: &serde_json::Value) -> bool {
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

/// Returns the PID listening on TCP `port`, if any.
pub fn lsof_listener_pid(port: u16) -> Option<i32> {
    let out = Command::new("lsof")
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

/// Runs `sysctl -n <key>` and returns its trimmed string output.
pub fn sysctl_string(key: &str) -> Option<String> {
    let out = Command::new("sysctl").args(["-n", key]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!s.is_empty()).then_some(s)
}

/// Returns total unified RAM in bytes via `sysctl -n hw.memsize`.
pub fn unified_ram_bytes() -> Option<u64> {
    sysctl_string("hw.memsize")?.parse::<u64>().ok()
}

/// Returns macOS product version (e.g., `15.3.1`) via `sw_vers -productVersion`.
pub fn macos_version() -> Option<String> {
    let out = Command::new("sw_vers")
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
