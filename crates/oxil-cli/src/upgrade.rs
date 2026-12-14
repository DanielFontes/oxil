//! Install-method classification and `oxil upgrade [--check] [--no-restart]`.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use crate::client::{self, HealthInfo};
use crate::discover::{find_in_path, find_server_bin};
use crate::doctor::{MlxProbeResult, is_mlx_older, probe_server_mlx_abi};
use crate::server::{self, ServerConfig};
use crate::update::{
    CURRENT_VERSION, RELEASES_PAGE_URL, RELEASES_TAG_PREFIX, SemVer, UpdateCache, cache_path,
    cmd_refresh_cache, fetch_latest_version, is_newer, normalize_version, now_unix_secs,
    save_cache_at, server_version_mismatch, update_check_state,
};
use crate::user_config;

/// One-line prebuilt installer URL for non-Homebrew local installs.
const INSTALL_SCRIPT_URL: &str =
    "https://raw.githubusercontent.com/zach0028/oxil/main/scripts/install.sh";

/// Detected installation method of the running `oxil` binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstallMethod {
    /// Installed via Homebrew (`<prefix>/Cellar/oxil/<ver>/bin/oxil`).
    Homebrew {
        /// Homebrew prefix directory (e.g. `/opt/homebrew`).
        prefix: PathBuf,
        /// Primary linked path `<prefix>/bin/oxil`.
        bin_path: PathBuf,
        /// Resolved `brew` executable path if available.
        brew_bin: Option<PathBuf>,
    },
    /// Running directly from a local Cargo build directory (`.../target/{debug,release}/oxil`).
    SourceBuild {
        /// Path of the executing binary.
        exe_path: PathBuf,
    },
    /// Installed via `cargo install` (`~/.cargo/bin/oxil`).
    CargoInstall {
        /// Path of the executing binary.
        exe_path: PathBuf,
    },
    /// Standalone binary (e.g. `~/.local/bin/oxil` via `scripts/install.sh` or `make install`).
    LocalBinary {
        /// Path of the executing binary.
        exe_path: PathBuf,
    },
}

impl InstallMethod {
    /// Short human-readable label for `oxil doctor` and `oxil upgrade`.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Homebrew { prefix, .. } => format!("Homebrew ({})", prefix.display()),
            Self::SourceBuild { exe_path } => format!("source build ({})", exe_path.display()),
            Self::CargoInstall { exe_path } => format!("cargo ({})", exe_path.display()),
            Self::LocalBinary { exe_path } => format!("local binary ({})", exe_path.display()),
        }
    }
}

/// Classifies how `exe` was installed based on its canonicalized filesystem path.
#[must_use]
pub fn detect_install_method(exe: &Path) -> InstallMethod {
    let resolved = fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    let comps: Vec<Component<'_>> = resolved.components().collect();

    for i in 0..comps.len().saturating_sub(1) {
        if comps[i].as_os_str() == "Cellar" && comps[i + 1].as_os_str() == "oxil" {
            let prefix: PathBuf = comps[..i].iter().collect();
            let bin_path = prefix.join("bin").join("oxil");
            let candidate_brew = prefix.join("bin").join("brew");
            let brew_bin = if candidate_brew.is_file() {
                Some(candidate_brew)
            } else {
                find_in_path("brew")
            };
            return InstallMethod::Homebrew {
                prefix,
                bin_path,
                brew_bin,
            };
        }
    }

    for i in 0..comps.len().saturating_sub(1) {
        let is_profile = |c: Component<'_>| c.as_os_str() == "release" || c.as_os_str() == "debug";
        if comps[i].as_os_str() == "target"
            && (is_profile(comps[i + 1]) || (i + 2 < comps.len() && is_profile(comps[i + 2])))
        {
            return InstallMethod::SourceBuild { exe_path: resolved };
        }
        if comps[i].as_os_str() == ".cargo" && comps[i + 1].as_os_str() == "bin" {
            return InstallMethod::CargoInstall { exe_path: resolved };
        }
    }

    InstallMethod::LocalBinary { exe_path: resolved }
}

/// Detects the installation method of the currently running `oxil` executable.
#[must_use]
pub fn current_install_method() -> InstallMethod {
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("oxil"));
    detect_install_method(&exe)
}

/// Resolves the upgraded Homebrew `oxil` binary (`<prefix>/bin/oxil` -> `<prefix>/opt/oxil/bin/oxil` -> `PATH`).
#[must_use]
pub(crate) fn resolve_homebrew_bin(prefix: &Path, bin_path: &Path) -> PathBuf {
    if bin_path.is_file() {
        return bin_path.to_path_buf();
    }
    let opt_bin = prefix.join("opt").join("oxil").join("bin").join("oxil");
    if opt_bin.is_file() {
        return opt_bin;
    }
    find_in_path("oxil").unwrap_or_else(|| bin_path.to_path_buf())
}

/// Returns `true` only when a `/health` payload positively identifies an `oxil-server` instance.
///
/// Requires both `version` and `mlx_version` (emitted by `oxil-server` since `v0.1.0`) so generic
/// web services returning `{"status":"ok","version":"..."}` on the same port are never touched.
#[must_use]
pub(crate) const fn is_verified_oxil_health(health: &HealthInfo) -> bool {
    health.version.is_some() && health.mlx_version.is_some()
}

/// Extracts the SemVer token from `oxil --version` output (e.g. `"oxil 0.1.6\n"` -> `"0.1.6"`).
#[must_use]
pub fn parse_cli_version_output(stdout: &str) -> Option<String> {
    stdout
        .split_whitespace()
        .find_map(SemVer::parse)
        .map(|v| v.to_string())
}

/// Runs `oxil upgrade [--check] [--no-restart]`.
pub fn cmd_upgrade(
    cfg: &ServerConfig,
    check_only: bool,
    no_restart: bool,
    refresh_cache: bool,
) -> Result<(), String> {
    if refresh_cache {
        cmd_refresh_cache(cfg);
        return Ok(());
    }

    let method = current_install_method();
    let saved = user_config::load();
    let opted_in = update_check_state(&saved).is_enabled();

    let live_latest = match fetch_latest_version() {
        Ok(ver) => {
            if opted_in {
                let _ = save_cache_at(
                    &cache_path(cfg),
                    &UpdateCache {
                        checked_at_secs: now_unix_secs(),
                        latest_version: Some(ver.clone()),
                        last_ok: true,
                    },
                );
            }
            Some(ver)
        }
        Err(err) => {
            if check_only {
                return Err(err);
            }
            eprintln!("Warning: {err}");
            None
        }
    };

    if check_only {
        let latest = live_latest.as_deref().unwrap_or(CURRENT_VERSION);
        println!("oxil CLI : v{CURRENT_VERSION} ({})", method.label());
        if is_newer(latest, CURRENT_VERSION) {
            println!("Latest   : v{latest} (update available!)");
            println!("Release  : {RELEASES_TAG_PREFIX}v{latest}");
            println!("Upgrade  : {}", upgrade_hint(&method));
        } else {
            println!("Latest   : v{latest} (up to date)");
        }
        print_live_server_drift(cfg, CURRENT_VERSION);
        return Ok(());
    }

    match &method {
        InstallMethod::Homebrew {
            prefix,
            bin_path,
            brew_bin,
        } => run_homebrew_upgrade(
            cfg,
            prefix,
            bin_path,
            brew_bin.as_deref(),
            live_latest.as_deref(),
            no_restart,
            opted_in,
        ),
        InstallMethod::SourceBuild { .. }
        | InstallMethod::CargoInstall { .. }
        | InstallMethod::LocalBinary { .. } => {
            println!("oxil CLI : v{CURRENT_VERSION} ({})", method.label());
            if let Some(latest) = &live_latest {
                if is_newer(latest, CURRENT_VERSION) {
                    println!("Latest   : v{latest} ({RELEASES_TAG_PREFIX}v{latest})");
                    println!("\nThis installation is not managed by Homebrew.");
                    println!("To upgrade cleanly without duplicating binaries on PATH:");
                    for line in manual_upgrade_steps(&method) {
                        println!("  {line}");
                    }
                } else {
                    println!("Latest   : v{latest} (already up to date)");
                }
            } else {
                println!("\nThis installation is not managed by Homebrew.");
                println!("To upgrade manually:");
                for line in manual_upgrade_steps(&method) {
                    println!("  {line}");
                }
            }
            print_live_server_drift(cfg, CURRENT_VERSION);
            Ok(())
        }
    }
}

fn run_homebrew_upgrade(
    cfg: &ServerConfig,
    prefix: &Path,
    bin_path: &Path,
    brew_bin: Option<&Path>,
    live_latest: Option<&str>,
    no_restart: bool,
    opted_in: bool,
) -> Result<(), String> {
    if let Some(latest) = live_latest
        && !is_newer(latest, CURRENT_VERSION)
    {
        match probe_sibling_server_mlx(prefix) {
            MlxProbeResult::Ok { runtime, .. } | MlxProbeResult::Warn { runtime, .. } => {
                println!("oxil v{CURRENT_VERSION} is already up to date (latest: v{latest}).");
                let resolved_bin = resolve_homebrew_bin(prefix, bin_path);
                maybe_restart_for_drift(
                    cfg,
                    &resolved_bin,
                    CURRENT_VERSION,
                    Some(&runtime),
                    false,
                    no_restart,
                )?;
                return Ok(());
            }
            MlxProbeResult::Unsupported => {
                println!("oxil v{CURRENT_VERSION} is already up to date (latest: v{latest}).");
                let resolved_bin = resolve_homebrew_bin(prefix, bin_path);
                maybe_restart_for_drift(
                    cfg,
                    &resolved_bin,
                    CURRENT_VERSION,
                    None,
                    false,
                    no_restart,
                )?;
                return Ok(());
            }
            MlxProbeResult::Incompatible { .. } | MlxProbeResult::DyldLinkError(_) => {
                let brew = brew_bin.ok_or_else(|| {
                    "libmlx ABI mismatch detected, but `brew` was not found in PATH.".to_owned()
                })?;
                println!(
                    "oxil v{CURRENT_VERSION} matches latest tag v{latest}, but libmlx ABI check failed; syncing Homebrew..."
                );
                run_brew_update(brew)?;
                if brew_formula_outdated(brew, "oxil") {
                    run_brew_cmd(brew, &["upgrade", "zach0028/oxil/oxil"])?;
                }
                let (mlx_changed, runtime_ver) = heal_homebrew_mlx_after_upgrade(brew, prefix)?;
                let resolved_bin = resolve_homebrew_bin(prefix, bin_path);
                let after_ver = query_binary_version(&resolved_bin)
                    .unwrap_or_else(|| CURRENT_VERSION.to_owned());
                maybe_restart_for_drift(
                    cfg,
                    &resolved_bin,
                    &after_ver,
                    runtime_ver.as_deref(),
                    mlx_changed,
                    no_restart,
                )?;
                return Ok(());
            }
        }
    }

    let brew = brew_bin.ok_or_else(|| {
        "Homebrew installation detected, but `brew` was not found in PATH.".to_owned()
    })?;

    println!("Updating Homebrew tap and upgrading zach0028/oxil/oxil...");
    run_brew_update(brew)?;
    run_brew_cmd(brew, &["upgrade", "zach0028/oxil/oxil"])?;

    let (mlx_changed, runtime_ver) = heal_homebrew_mlx_after_upgrade(brew, prefix)?;
    let new_bin = resolve_homebrew_bin(prefix, bin_path);
    let after_ver = query_binary_version(&new_bin).unwrap_or_else(|| CURRENT_VERSION.to_owned());

    if is_newer(&after_ver, CURRENT_VERSION) {
        println!("\nUpgraded oxil: v{CURRENT_VERSION} -> v{after_ver}");
    } else if let Some(latest) = live_latest
        && is_newer(latest, &after_ver)
    {
        println!(
            "\noxil is still at v{after_ver} while GitHub Release v{latest} is live.\n\
             The Homebrew tap may still be syncing; retry `oxil upgrade` in a minute or check {RELEASES_PAGE_URL}."
        );
    } else {
        println!("\noxil is up to date at v{after_ver}.");
    }

    if opted_in {
        let _ = save_cache_at(
            &cache_path(cfg),
            &UpdateCache {
                checked_at_secs: now_unix_secs(),
                latest_version: live_latest
                    .map(str::to_owned)
                    .or_else(|| Some(after_ver.clone())),
                last_ok: true,
            },
        );
    }

    maybe_restart_for_drift(
        cfg,
        &new_bin,
        &after_ver,
        runtime_ver.as_deref(),
        mlx_changed,
        no_restart,
    )
}

fn run_brew_update(brew: &Path) -> Result<(), String> {
    let status = Command::new(brew)
        .arg("update")
        .status()
        .map_err(|e| format!("failed to run `brew update`: {e}"))?;
    if !status.success() {
        return Err(format!("`brew update` exited with {status}"));
    }
    Ok(())
}

fn run_brew_cmd(brew: &Path, args: &[&str]) -> Result<(), String> {
    let status = Command::new(brew)
        .args(args)
        .env("HOMEBREW_NO_AUTO_UPDATE", "1")
        .status()
        .map_err(|e| format!("failed to run `brew {}`: {e}", args.join(" ")))?;
    if !status.success() {
        return Err(format!("`brew {}` exited with {status}", args.join(" ")));
    }
    Ok(())
}

/// Parses `brew outdated --formula --quiet <formula>` output.
///
/// Homebrew exits `1` when a named formula IS outdated and `0` when up to date.
#[must_use]
pub(crate) fn parse_brew_outdated_output(stdout: &str, code: Option<i32>, formula: &str) -> bool {
    if !matches!(code, Some(0 | 1)) {
        return false;
    }
    let suffix = format!("/{formula}");
    stdout.lines().any(|line| {
        let t = line.trim();
        t == formula || t.ends_with(&suffix)
    })
}

fn brew_formula_outdated(brew: &Path, formula: &str) -> bool {
    let Ok(out) = Command::new(brew)
        .args(["outdated", "--formula", "--quiet", formula])
        .env("HOMEBREW_NO_AUTO_UPDATE", "1")
        .output()
    else {
        return false;
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_brew_outdated_output(&stdout, out.status.code(), formula)
}

/// Probes the upgraded `oxil-server` and only upgrades/installs Homebrew `mlx` when required
/// to satisfy `oxil-server`'s compiled ABI (never blindly upgrading `mlx` into a newer breaking minor).
fn heal_homebrew_mlx_after_upgrade(
    brew: &Path,
    prefix: &Path,
) -> Result<(bool, Option<String>), String> {
    let mut mlx_changed = false;
    match probe_sibling_server_mlx(prefix) {
        MlxProbeResult::Ok { runtime, .. } | MlxProbeResult::Warn { runtime, .. } => {
            return Ok((false, Some(runtime)));
        }
        MlxProbeResult::Unsupported => return Ok((false, None)),
        MlxProbeResult::Incompatible {
            runtime, compiled, ..
        } => {
            if is_mlx_older(&runtime, &compiled) {
                println!(
                    "Upgrading Homebrew `mlx` (v{runtime} -> compiled v{compiled}) to align C++ ABI..."
                );
                run_brew_cmd(brew, &["upgrade", "mlx"])?;
                mlx_changed = true;
            }
        }
        MlxProbeResult::DyldLinkError(detail) => {
            if detail.contains("Library not loaded") {
                println!("Installing missing Homebrew `mlx` dependency...");
                run_brew_cmd(brew, &["install", "mlx"])?;
                mlx_changed = true;
            } else if brew_formula_outdated(brew, "mlx") {
                println!("Upgrading Homebrew `mlx` to resolve dynamic link error ({detail})...");
                run_brew_cmd(brew, &["upgrade", "mlx"])?;
                mlx_changed = true;
            }
        }
    }

    // Re-probe to verify the upgraded installation is actually ABI-compatible.
    match probe_sibling_server_mlx(prefix) {
        MlxProbeResult::Ok { runtime, .. } | MlxProbeResult::Warn { runtime, .. } => {
            Ok((mlx_changed, Some(runtime)))
        }
        MlxProbeResult::Unsupported => Ok((mlx_changed, None)),
        MlxProbeResult::Incompatible {
            runtime, compiled, ..
        } => {
            if is_mlx_older(&runtime, &compiled) {
                Err(format!(
                    "libmlx is still v{runtime} while oxil-server requires v{compiled} \
                     (check `brew pin mlx` or shadowing libmlx on DYLD_LIBRARY_PATH / MLX_DIR)."
                ))
            } else {
                Err(format!(
                    "loaded libmlx v{runtime} is newer than oxil-server (compiled against v{compiled}). \
                     Wait for a rebuilt release at {RELEASES_PAGE_URL} or rebuild from source."
                ))
            }
        }
        MlxProbeResult::DyldLinkError(detail) => Err(format!(
            "oxil-server still failed to link libmlx ({detail}). Check {RELEASES_PAGE_URL} or rebuild from source."
        )),
    }
}

fn probe_sibling_server_mlx(prefix: &Path) -> MlxProbeResult {
    let candidates = [
        prefix.join("bin").join("oxil-server"),
        prefix
            .join("opt")
            .join("oxil")
            .join("bin")
            .join("oxil-server"),
    ];
    let bin = candidates
        .into_iter()
        .find(|p| p.is_file())
        .or_else(|| find_server_bin().ok());
    bin.map_or(MlxProbeResult::Unsupported, |p| probe_server_mlx_abi(&p))
}

fn maybe_restart_for_drift(
    cfg: &ServerConfig,
    new_bin: &Path,
    installed_ver: &str,
    probed_mlx_runtime: Option<&str>,
    mlx_changed: bool,
    no_restart: bool,
) -> Result<(), String> {
    let Some(pid) = server::running_pid(cfg) else {
        return Ok(());
    };
    let Ok(health) = client::get_health(&cfg.host, cfg.port) else {
        if pid_file_matches(cfg, pid) {
            println!(
                "Note: oxil-server (PID {pid}) is still starting on {}; run `oxil restart` once ready.",
                cfg.base_url()
            );
        }
        return Ok(());
    };
    if !is_verified_oxil_health(&health) {
        return Ok(());
    }

    let version_changed = is_newer(installed_ver, CURRENT_VERSION);
    let server_drifted = health
        .version
        .as_deref()
        .is_some_and(|sv| normalize_version(sv) != normalize_version(installed_ver));
    let mlx_drifted = match (health.mlx_version.as_deref(), probed_mlx_runtime) {
        (Some(live_mlx), Some(disk_mlx)) => {
            normalize_version(live_mlx) != normalize_version(disk_mlx)
        }
        _ => false,
    };
    if !version_changed && !server_drifted && !mlx_changed && !mlx_drifted {
        return Ok(());
    }
    if no_restart {
        println!(
            "oxil-server is still running on {} (--no-restart passed); run `oxil restart` when ready.",
            cfg.base_url()
        );
        return Ok(());
    }

    println!(
        "Restarting oxil-server using upgraded {}...",
        new_bin.display()
    );
    let args = build_restart_args(cfg);
    let status = Command::new(new_bin)
        .args(&args)
        .env("OXIL_NO_UPDATE_CHECK", "1")
        .status()
        .map_err(|e| {
            format!(
                "failed to invoke upgraded `{}` restart: {e}",
                new_bin.display()
            )
        })?;
    if !status.success() {
        return Err(format!(
            "upgraded binary succeeded, but `oxil restart` exited with {status}"
        ));
    }
    Ok(())
}

/// Builds CLI arguments for invoking the upgraded `oxil restart` preserving active overrides.
#[must_use]
pub(crate) fn build_restart_args(cfg: &ServerConfig) -> Vec<String> {
    let mut args = vec![
        "--host".to_owned(),
        cfg.host.clone(),
        "--port".to_owned(),
        cfg.port.to_string(),
    ];
    if let Some(dir) = &cfg.model_dir {
        args.push("--model-dir".to_owned());
        args.push(dir.display().to_string());
    }
    if let Some(dir) = &cfg.dflash_dir {
        args.push("--dflash-dir".to_owned());
        args.push(dir.display().to_string());
    }
    if cfg.no_dflash {
        args.push("--no-dflash".to_owned());
    }
    if cfg.no_mtp {
        args.push("--no-mtp".to_owned());
    }
    args.push("restart".to_owned());
    args
}

fn pid_file_matches(cfg: &ServerConfig, pid: i32) -> bool {
    fs::read_to_string(cfg.pid_file())
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .is_some_and(|p| p == pid)
}

fn query_binary_version(bin: &Path) -> Option<String> {
    let out = Command::new(bin).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    parse_cli_version_output(&text)
}

fn print_live_server_drift(cfg: &ServerConfig, cli_version: &str) {
    if let Ok(h) = client::get_health(&cfg.host, cfg.port)
        && is_verified_oxil_health(&h)
        && let Some(msg) = server_version_mismatch(h.version.as_deref(), cli_version)
    {
        println!("Note     : {msg}");
    }
}

fn upgrade_hint(method: &InstallMethod) -> &'static str {
    match method {
        InstallMethod::Homebrew { .. } => {
            "oxil upgrade  (runs brew update && brew upgrade zach0028/oxil/oxil)"
        }
        InstallMethod::SourceBuild { .. } => "git pull && cargo build --release",
        InstallMethod::CargoInstall { .. } => {
            "git pull && cargo install --path crates/oxil-cli && cargo install --path crates/oxil-server"
        }
        InstallMethod::LocalBinary { .. } => {
            "curl -fsSL https://raw.githubusercontent.com/zach0028/oxil/main/scripts/install.sh | sh"
        }
    }
}

fn manual_upgrade_steps(method: &InstallMethod) -> Vec<String> {
    match method {
        InstallMethod::SourceBuild { .. } => vec![
            "git pull && cargo build --release   # rebuilds ./target/release/oxil* in place"
                .to_owned(),
            "or install to ~/.local/bin: git pull && make install".to_owned(),
            "oxil restart   # if oxil-server is running".to_owned(),
        ],
        InstallMethod::CargoInstall { .. } => vec![
            "git pull && cargo install --path crates/oxil-cli && cargo install --path crates/oxil-server"
                .to_owned(),
            "oxil restart   # if oxil-server is running".to_owned(),
        ],
        InstallMethod::LocalBinary { .. } => vec![
            format!("curl -fsSL {INSTALL_SCRIPT_URL} | sh   # prebuilt SHA-256 verified binary"),
            "or from a local git clone: git pull && make install".to_owned(),
            "or switch to Homebrew: brew install zach0028/oxil/oxil".to_owned(),
            "oxil restart   # if oxil-server is running".to_owned(),
        ],
        InstallMethod::Homebrew { .. } => vec!["oxil upgrade".to_owned()],
    }
}
