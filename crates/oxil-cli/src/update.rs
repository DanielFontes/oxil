//! Opt-in update checker, strict SemVer parsing, and local CLI/server version drift detection.
//!
//! Privacy contract (offline by default):
//! - `oxil-server` never makes outbound network requests.
//! - `oxil` CLI makes zero background network requests unless the user explicitly opts in
//!   (`oxil config set check_updates true`, `OXIL_CHECK_UPDATES=true`, or interactive `oxil setup`)
//!   or invokes an explicit check (`oxil upgrade` / `oxil upgrade --check`).
//! - Any opt-in check uses a single anonymous `HEAD` request to GitHub Releases (`302` redirect),
//!   sends zero telemetry or machine identifiers, ignores `~/.curlrc` (`curl -q`), and always
//!   honors `OXIL_NO_UPDATE_CHECK`, `DO_NOT_TRACK`, and `CI`.

use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{IsTerminal, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::discover::find_in_path;
use crate::server::{ServerConfig, parse_env_bool};
use crate::user_config::{self, UserConfig};

/// Version of the currently executing `oxil` CLI binary.
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Public GitHub Releases redirect endpoint (zero API rate-limit, single-hop `302`).
pub const RELEASES_LATEST_URL: &str = "https://github.com/zach0028/oxil/releases/latest";

/// Public GitHub Releases page URL shown in guidance messages.
pub const RELEASES_PAGE_URL: &str = "https://github.com/zach0028/oxil/releases";

/// Canonical tag URL prefix accepted from the `302` redirect (rejects captive-portal spoofing).
pub const RELEASES_TAG_PREFIX: &str = "https://github.com/zach0028/oxil/releases/tag/";

/// Cache TTL after a successful check (`24h`).
pub(crate) const CACHE_TTL_OK_SECS: u64 = 24 * 60 * 60;

/// Cache retry backoff after an offline/failed check (`1h`).
pub(crate) const CACHE_TTL_ERR_SECS: u64 = 60 * 60;

/// Cache filename inside `cfg.cache_dir` (`~/.cache/oxil-hypic/update-check.json`).
const CACHE_FILENAME: &str = "update-check.json";

/// Non-blocking flock file preventing concurrent refresh stampedes.
const LOCK_FILENAME: &str = "update-check.lock";

/// Strict 3-part stable semantic version (`major.minor.patch`, pre-releases rejected).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SemVer {
    /// Major release number.
    pub major: u64,
    /// Minor release number.
    pub minor: u64,
    /// Patch release number.
    pub patch: u64,
}

impl SemVer {
    /// Parses a strict stable `major.minor.patch` version (with optional leading `v`/`V`).
    ///
    /// Returns `None` for pre-releases (`-rc1`, `-beta`), build metadata (`+...`), or malformed strings.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let s = normalize_version(raw);
        if s.is_empty() || s.contains('-') || s.contains('+') {
            return None;
        }
        let mut parts = s.split('.');
        let major = parse_ascii_u64(parts.next()?)?;
        let minor = parse_ascii_u64(parts.next()?)?;
        let patch = parse_ascii_u64(parts.next()?)?;
        if parts.next().is_some() {
            return None;
        }
        Some(Self {
            major,
            minor,
            patch,
        })
    }
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

fn parse_ascii_u64(part: &str) -> Option<u64> {
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    part.parse::<u64>().ok()
}

/// Trims whitespace and strips an optional leading `v`/`V` prefix.
#[must_use]
pub fn normalize_version(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed)
}

/// Returns `true` when `candidate` is strictly newer than `current` under stable SemVer.
#[must_use]
pub fn is_newer(candidate: &str, current: &str) -> bool {
    matches!(
        (SemVer::parse(candidate), SemVer::parse(current)),
        (Some(cand), Some(curr)) if cand > curr
    )
}

fn validated_drift_pair<'a>(
    server_version: Option<&'a str>,
    cli_version: &'a str,
) -> Option<(&'a str, &'a str)> {
    let sv = normalize_version(server_version?);
    let cv = normalize_version(cli_version);
    if sv.is_empty()
        || cv.is_empty()
        || sv == cv
        || sv.chars().any(char::is_control)
        || cv.chars().any(char::is_control)
    {
        return None;
    }
    Some((sv, cv))
}

/// Returns a warning message when a running `oxil-server` version differs from the `oxil` CLI.
#[must_use]
pub fn server_version_mismatch(server_version: Option<&str>, cli_version: &str) -> Option<String> {
    let (sv, cv) = validated_drift_pair(server_version, cli_version)?;
    Some(format!(
        "oxil-server is running v{sv} while oxil CLI is v{cv} (run: oxil restart)"
    ))
}

/// Compact version-drift warning sized to fit cleanly inside the 78-char `oxil status --watch` box.
#[must_use]
pub fn server_version_mismatch_compact(
    server_version: Option<&str>,
    cli_version: &str,
) -> Option<String> {
    let (sv, cv) = validated_drift_pair(server_version, cli_version)?;
    Some(format!("server v{sv} != CLI v{cv} (run: oxil restart)"))
}

/// Effective opt-in state for background CLI update checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateCheckState {
    /// Enabled explicitly by user config or `OXIL_CHECK_UPDATES=true`.
    Enabled {
        /// Origin label (`"config"` or `"env"`).
        source: &'static str,
    },
    /// Offline default (`check_updates` unset; zero background network calls).
    DisabledDefault,
    /// Explicitly disabled by user config or `OXIL_CHECK_UPDATES=false`.
    DisabledExplicit {
        /// Origin label (`"config"` or `"env"`).
        source: &'static str,
    },
    /// Forced off by a privacy or CI environment guard.
    DisabledByGuard {
        /// Name of the active guard variable (`OXIL_NO_UPDATE_CHECK`, `DO_NOT_TRACK`, or `CI`).
        env_var: &'static str,
    },
}

impl UpdateCheckState {
    /// Returns `true` only when background update checking is actively opted in and unguarded.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled { .. })
    }

    /// Source column label for `oxil config show`.
    #[must_use]
    pub const fn source_label(self) -> &'static str {
        match self {
            Self::Enabled { source } | Self::DisabledExplicit { source } => source,
            Self::DisabledDefault => "default",
            Self::DisabledByGuard { .. } => "env",
        }
    }

    /// Human-readable description for `oxil config show`.
    #[must_use]
    pub fn display_value(self) -> String {
        match self {
            Self::Enabled { .. } => "true (GitHub Releases HEAD / 24h, zero telemetry)".to_owned(),
            Self::DisabledDefault => {
                "false (offline default; opt-in: `oxil config set check_updates true`)".to_owned()
            }
            Self::DisabledExplicit { .. } => "false (disabled)".to_owned(),
            Self::DisabledByGuard { env_var } => format!("false (disabled by {env_var})"),
        }
    }

    /// Concise status summary for `oxil doctor`.
    #[must_use]
    pub fn doctor_label(self) -> String {
        match self {
            Self::Enabled { .. } => "opt-in 24h check".to_owned(),
            Self::DisabledDefault => "offline default (`oxil upgrade --check`)".to_owned(),
            Self::DisabledExplicit { source } => format!("disabled ({source})"),
            Self::DisabledByGuard { env_var } => format!("disabled by {env_var}"),
        }
    }
}

/// Resolves the effective background update-check policy (offline by default).
#[must_use]
pub fn update_check_state(saved: &UserConfig) -> UpdateCheckState {
    for guard in ["OXIL_NO_UPDATE_CHECK", "DO_NOT_TRACK", "CI"] {
        if env_guard_active(guard) {
            return UpdateCheckState::DisabledByGuard { env_var: guard };
        }
    }
    if let Some(enabled) = parse_env_bool("OXIL_CHECK_UPDATES") {
        return if enabled {
            UpdateCheckState::Enabled { source: "env" }
        } else {
            UpdateCheckState::DisabledExplicit { source: "env" }
        };
    }
    match saved.check_updates {
        Some(true) => UpdateCheckState::Enabled { source: "config" },
        Some(false) => UpdateCheckState::DisabledExplicit { source: "config" },
        None => UpdateCheckState::DisabledDefault,
    }
}

fn env_guard_active(key: &str) -> bool {
    let Ok(val) = std::env::var(key) else {
        return false;
    };
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return false;
    }
    !matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "0" | "false" | "no" | "off"
    )
}

/// On-disk cache for opt-in GitHub Releases version checks.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpdateCache {
    /// UNIX epoch timestamp (seconds) of the last check attempt.
    pub checked_at_secs: u64,
    /// Latest stable release version observed (without leading `v`), if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_version: Option<String>,
    /// Whether the last network check succeeded (`true` -> 24h TTL, `false` -> 1h retry backoff).
    pub last_ok: bool,
}

impl UpdateCache {
    /// Returns `true` when the cached record is older than its TTL (or clock skewed beyond TTL).
    #[must_use]
    pub const fn is_stale(&self, now_secs: u64) -> bool {
        let ttl = if self.last_ok {
            CACHE_TTL_OK_SECS
        } else {
            CACHE_TTL_ERR_SECS
        };
        now_secs.abs_diff(self.checked_at_secs) >= ttl
    }
}

/// Returns the update-check cache file path inside `cfg.cache_dir`.
#[must_use]
pub fn cache_path(cfg: &ServerConfig) -> PathBuf {
    cfg.cache_dir.join(CACHE_FILENAME)
}

/// Loads `update-check.json` from `path` (returns `None` if absent or unreadable).
#[must_use]
pub fn load_cache_at(path: &Path) -> Option<UpdateCache> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Atomically persists `cache` to `path` via an exclusively created `0600` temp file + rename.
pub fn save_cache_at(path: &Path, cache: &UpdateCache) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let body = serde_json::to_string_pretty(cache)
        .map_err(|e| format!("failed to serialize update cache: {e}"))?
        + "\n";
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let tmp = path.with_extension(format!("json.{}.{nanos}.tmp", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
    if let Err(e) = file.write_all(body.as_bytes()) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("cannot write {}: {e}", tmp.display()));
    }
    drop(file);
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("cannot rename {}: {e}", path.display())
    })
}

/// Current UNIX epoch timestamp in seconds.
#[must_use]
pub(crate) fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Parses `curl -q -I -w '%{http_code} %{redirect_url}'` output into a validated stable version.
///
/// Strictly requires a `3xx` redirect targeting `https://github.com/zach0028/oxil/releases/tag/vX.Y.Z`
/// so captive portals or unexpected redirects can never poison the cache.
#[must_use]
pub fn parse_redirect_response(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let (code_str, url_part) = trimmed.split_once(char::is_whitespace)?;
    let code: u16 = code_str.trim().parse().ok()?;
    if !matches!(code, 301 | 302 | 303 | 307 | 308) {
        return None;
    }
    let url = url_part.trim();
    let tag_rest = url.strip_prefix(RELEASES_TAG_PREFIX)?;
    let tag = tag_rest
        .split(['?', '#', '/'])
        .next()
        .unwrap_or_default()
        .trim();
    let ver = SemVer::parse(tag)?;
    Some(ver.to_string())
}

/// Performs a single anonymous `HEAD` check against GitHub Releases (`302` redirect).
///
/// Passes `-q` first to ignore `~/.curlrc` (preventing header/cookie leaks or `-L` override),
/// sends zero telemetry, consumes zero GitHub API quota, and times out within 3 seconds.
pub fn fetch_latest_version() -> Result<String, String> {
    let curl = if Path::new("/usr/bin/curl").is_file() {
        PathBuf::from("/usr/bin/curl")
    } else {
        find_in_path("curl").ok_or_else(|| {
            "curl not found in PATH (required to check GitHub Releases)".to_owned()
        })?
    };
    let out = Command::new(curl)
        .args([
            "-q",
            "-sS",
            "-I",
            "--proto",
            "=https",
            "--connect-timeout",
            "2",
            "--max-time",
            "3",
            "-o",
            "/dev/null",
            "-w",
            "%{http_code} %{redirect_url}",
            RELEASES_LATEST_URL,
        ])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("failed to run curl: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "could not reach GitHub Releases ({})",
            stderr.trim()
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    parse_redirect_response(&text)
        .ok_or_else(|| format!("unexpected redirect from GitHub Releases ({})", text.trim()))
}

/// Handle returned at CLI startup for optional, opt-in background update checks.
pub struct UpdateCheckHandle {
    cache_file: Option<PathBuf>,
    child: Option<Child>,
}

impl UpdateCheckHandle {
    /// Returns a no-op handle (used when opt-in is off, stderr is non-TTY, or command is ineligible).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            cache_file: None,
            child: None,
        }
    }

    /// Reaps any completed background checker without blocking and prints a 1-line notice to `stderr`
    /// when `show_banner` is `true` and the cache contains a strictly newer stable version.
    pub fn finish_and_notify(mut self, show_banner: bool) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.try_wait();
        }
        if !show_banner {
            return;
        }
        let Some(path) = self.cache_file else {
            return;
        };
        if let Some(latest) = cached_newer_version_at(&path, CURRENT_VERSION) {
            eprintln!(
                "\nUpdate available: oxil v{CURRENT_VERSION} -> v{latest} (run: oxil upgrade)"
            );
        }
    }
}

/// Returns the cached newer stable version when opt-in is enabled and cache holds `latest > current`.
///
/// Makes zero network calls and never blocks (safe for `oxil status --watch` TUI frames).
#[must_use]
pub fn cached_update_if_opted_in(cfg: &ServerConfig) -> Option<String> {
    let saved = user_config::load();
    if !update_check_state(&saved).is_enabled() {
        return None;
    }
    cached_newer_version_at(&cache_path(cfg), CURRENT_VERSION)
}

pub(crate) fn cached_newer_version_at(path: &Path, current: &str) -> Option<String> {
    let cache = load_cache_at(path)?;
    let latest = cache.latest_version?;
    if is_newer(&latest, current) {
        Some(SemVer::parse(&latest)?.to_string())
    } else {
        None
    }
}

/// Starts an opt-in, zero-latency background update refresh at the beginning of an interactive command.
///
/// Under the offline default, this returns [`UpdateCheckHandle::disabled()`] immediately
/// with zero network or subprocess activity unless the user explicitly opted in.
#[must_use]
pub fn maybe_begin_check(cfg: &ServerConfig, eligible_command: bool) -> UpdateCheckHandle {
    if !eligible_command || !std::io::stderr().is_terminal() {
        return UpdateCheckHandle::disabled();
    }
    let saved = user_config::load();
    if !update_check_state(&saved).is_enabled() {
        return UpdateCheckHandle::disabled();
    }
    let path = cache_path(cfg);
    let now = now_unix_secs();
    let needs_refresh = load_cache_at(&path).is_none_or(|c| c.is_stale(now));
    let child = if needs_refresh {
        spawn_detached_refresh(cfg)
    } else {
        None
    };
    UpdateCheckHandle {
        cache_file: Some(path),
        child,
    }
}

fn spawn_detached_refresh(cfg: &ServerConfig) -> Option<Child> {
    let exe = std::env::current_exe().ok()?;
    let mut cmd = Command::new(exe);
    cmd.args(["upgrade", "--refresh-cache"])
        .env("OXIL_SSD_CACHE_DIR", &cfg.cache_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // SAFETY: `setsid()` is async-signal-safe and detaches the short-lived cache refresher
    // so closing the terminal or finishing a fast CLI command does not terminate it mid-write.
    #[allow(unsafe_code)]
    unsafe {
        cmd.pre_exec(|| {
            let _ = libc::setsid();
            Ok(())
        });
    }
    cmd.spawn().ok()
}

/// Acquires a non-blocking exclusive `flock` on `<cache_dir>/update-check.lock`.
fn try_lock_refresh(cache_dir: &Path) -> Option<fs::File> {
    fs::create_dir_all(cache_dir).ok()?;
    let lock_path = cache_dir.join(LOCK_FILENAME);
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .mode(0o600)
        .open(lock_path)
        .ok()?;
    // SAFETY: `file.as_raw_fd()` is a valid open file descriptor for the lifetime of `file`,
    // and `flock` with `LOCK_EX | LOCK_NB` never blocks or touches memory.
    #[allow(unsafe_code)]
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 { Some(file) } else { None }
}

/// Hidden helper invoked by detached background refresh (`oxil upgrade --refresh-cache`).
pub fn cmd_refresh_cache(cfg: &ServerConfig) {
    let saved = user_config::load();
    if !update_check_state(&saved).is_enabled() {
        return;
    }
    let Some(_lock) = try_lock_refresh(&cfg.cache_dir) else {
        return;
    };
    let path = cache_path(cfg);
    let now = now_unix_secs();
    let existing = load_cache_at(&path);
    if existing.as_ref().is_some_and(|c| !c.is_stale(now)) {
        return;
    }
    let prev_latest = existing.and_then(|c| c.latest_version);
    let record = match fetch_latest_version() {
        Ok(ver) => UpdateCache {
            checked_at_secs: now,
            latest_version: Some(ver),
            last_ok: true,
        },
        Err(_) => UpdateCache {
            checked_at_secs: now,
            latest_version: prev_latest,
            last_ok: false,
        },
    };
    let _ = save_cache_at(&path, &record);
}

#[cfg(test)]
#[path = "update_tests.rs"]
mod tests;
