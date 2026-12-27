//! Unit tests for opt-in update checks, strict SemVer parsing, install detection, and safety guards.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::PoisonError;

use clap::Parser;

use super::{
    CACHE_TTL_ERR_SECS, CACHE_TTL_OK_SECS, CURRENT_VERSION, SemVer, UpdateCache, UpdateCheckState,
    cached_newer_version_at, is_newer, load_cache_at, parse_redirect_response, save_cache_at,
    server_version_mismatch, server_version_mismatch_compact, update_check_state,
};
use crate::client::HealthInfo;
use crate::doctor::{MlxProbeResult, is_mlx_older, parse_mlx_check_output};
use crate::profiles::parse_opt_in_updates_input;
use crate::server::ServerConfig;
use crate::tests::ENV_LOCK;
use crate::upgrade::{
    InstallMethod, build_restart_args, detect_install_method, is_verified_oxil_health,
    parse_brew_outdated_output, parse_cli_version_output, resolve_homebrew_bin,
};
use crate::user_config::{self, UserConfig};
use crate::watch;
use crate::{Cli, Commands, ModelsAction, is_update_notice_eligible};

/// RAII guard restoring modified environment variables even if an assertion panics.
struct EnvGuard {
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl EnvGuard {
    fn new(keys: &[&'static str]) -> Self {
        let saved = keys.iter().map(|&k| (k, std::env::var_os(k))).collect();
        Self { saved }
    }

    fn set(&self, key: &str, val: impl AsRef<OsStr>) {
        assert!(self.saved.iter().any(|(k, _)| *k == key));
        // SAFETY: caller holds `crate::tests::ENV_LOCK` for the lifetime of `EnvGuard`.
        #[allow(unsafe_code)]
        unsafe {
            std::env::set_var(key, val);
        }
    }

    fn remove(&self, key: &str) {
        assert!(self.saved.iter().any(|(k, _)| *k == key));
        // SAFETY: caller holds `crate::tests::ENV_LOCK` for the lifetime of `EnvGuard`.
        #[allow(unsafe_code)]
        unsafe {
            std::env::remove_var(key);
        }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: caller holds `crate::tests::ENV_LOCK` for the lifetime of `EnvGuard`.
        #[allow(unsafe_code)]
        unsafe {
            for (k, orig) in &self.saved {
                match orig {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
    }
}

fn unique_tmp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    std::env::temp_dir().join(format!("oxil-{tag}-{}-{nanos}", std::process::id()))
}

#[test]
fn semver_parses_strict_stable_and_rejects_prereleases() {
    assert_eq!(
        SemVer::parse("0.1.5"),
        Some(SemVer {
            major: 0,
            minor: 1,
            patch: 5
        })
    );
    assert_eq!(
        SemVer::parse("v0.1.6"),
        Some(SemVer {
            major: 0,
            minor: 1,
            patch: 6
        })
    );
    assert_eq!(
        SemVer::parse("  V2.10.3 \n"),
        Some(SemVer {
            major: 2,
            minor: 10,
            patch: 3
        })
    );

    for invalid in [
        "",
        "0.1",
        "0.1.5.1",
        "0.2.0-rc1",
        "v0.1.6-beta.1",
        "0.1.6+meta",
        "v0.1.x",
        "latest",
    ] {
        assert_eq!(SemVer::parse(invalid), None, "expected None for {invalid}");
    }

    assert!(is_newer("0.1.6", "0.1.5"));
    assert!(is_newer("v0.2.0", "0.1.99"));
    assert!(is_newer("1.0.0", "0.99.99"));
    assert!(!is_newer("0.1.5", "0.1.5"));
    assert!(!is_newer("0.1.4", "0.1.5"));
    assert!(!is_newer("0.2.0-rc1", "0.1.5"));
}

#[test]
fn redirect_parser_validates_github_origin_and_stable_tag() {
    assert_eq!(
        parse_redirect_response("302 https://github.com/zach0028/oxil/releases/tag/v0.1.6\n"),
        Some("0.1.6".to_owned())
    );
    assert_eq!(
        parse_redirect_response("301 https://github.com/zach0028/oxil/releases/tag/0.2.0/?src=1"),
        Some("0.2.0".to_owned())
    );

    for bad in [
        "200 https://github.com/zach0028/oxil/releases/tag/v0.1.6",
        "404 https://github.com/zach0028/oxil/releases/tag/v0.1.6",
        "302 https://evil.portal.local/releases/tag/v9.9.9",
        "302 https://github.com/zach0028/oxil/releases",
        "302 https://github.com/zach0028/oxil/releases/latest",
        "302 https://github.com/zach0028/oxil/releases/tag/v0.2.0-rc1",
        "000 ",
    ] {
        assert_eq!(
            parse_redirect_response(bad),
            None,
            "expected None for {bad}"
        );
    }
}

#[test]
fn install_method_detects_homebrew_symlinks_target_triples_cargo_and_local() {
    match detect_install_method(Path::new("/opt/homebrew/Cellar/oxil/0.1.5/bin/oxil")) {
        InstallMethod::Homebrew {
            prefix, bin_path, ..
        } => {
            assert_eq!(prefix, Path::new("/opt/homebrew"));
            assert_eq!(bin_path, Path::new("/opt/homebrew/bin/oxil"));
        }
        other => unreachable!("expected Homebrew, got {other:?}"),
    }

    // Real symlink layout: <prefix>/bin/oxil -> ../Cellar/oxil/0.1.5/bin/oxil
    // and fallback to <prefix>/opt/oxil/bin/oxil when unlinked.
    let tmp = unique_tmp_dir("brew-symlink");
    let cellar_bin = tmp.join("Cellar/oxil/0.1.5/bin");
    let prefix_bin = tmp.join("bin");
    let opt_bin = tmp.join("opt/oxil/bin");
    assert!(fs::create_dir_all(&cellar_bin).is_ok());
    assert!(fs::create_dir_all(&prefix_bin).is_ok());
    assert!(fs::create_dir_all(&opt_bin).is_ok());
    let real_oxil = cellar_bin.join("oxil");
    assert!(fs::write(&real_oxil, b"").is_ok());
    let linked_oxil = prefix_bin.join("oxil");
    assert!(symlink(&real_oxil, &linked_oxil).is_ok());
    let opt_oxil = opt_bin.join("oxil");
    assert!(symlink(&real_oxil, &opt_oxil).is_ok());

    let canon_tmp = fs::canonicalize(&tmp).unwrap_or_else(|_| tmp.clone());
    match detect_install_method(&linked_oxil) {
        InstallMethod::Homebrew {
            prefix, bin_path, ..
        } => {
            assert_eq!(prefix, canon_tmp);
            assert_eq!(bin_path, canon_tmp.join("bin/oxil"));
            assert_eq!(resolve_homebrew_bin(&prefix, &bin_path), bin_path);
            let _ = fs::remove_file(&linked_oxil);
            assert_eq!(
                resolve_homebrew_bin(&prefix, &bin_path),
                canon_tmp.join("opt/oxil/bin/oxil")
            );
        }
        other => unreachable!("expected Homebrew via symlink, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&tmp);

    assert!(matches!(
        detect_install_method(Path::new("/Users/dev/oxil/target/release/oxil")),
        InstallMethod::SourceBuild { .. }
    ));
    assert!(matches!(
        detect_install_method(Path::new(
            "/Users/dev/oxil/target/aarch64-apple-darwin/release/oxil"
        )),
        InstallMethod::SourceBuild { .. }
    ));
    assert!(matches!(
        detect_install_method(Path::new("/Users/dev/.cargo/bin/oxil")),
        InstallMethod::CargoInstall { .. }
    ));
    assert!(matches!(
        detect_install_method(Path::new("/Users/dev/.local/bin/oxil")),
        InstallMethod::LocalBinary { .. }
    ));
}

#[test]
fn update_policy_is_offline_by_default_and_honors_opt_in_and_guards() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let keys = [
        "OXIL_NO_UPDATE_CHECK",
        "DO_NOT_TRACK",
        "CI",
        "OXIL_CHECK_UPDATES",
    ];
    let guard = EnvGuard::new(&keys);
    for k in keys {
        guard.remove(k);
    }

    let default_cfg = UserConfig::default();
    assert_eq!(
        update_check_state(&default_cfg),
        UpdateCheckState::DisabledDefault
    );
    assert!(!update_check_state(&default_cfg).is_enabled());

    let opted_in = UserConfig {
        check_updates: Some(true),
        ..UserConfig::default()
    };
    assert_eq!(
        update_check_state(&opted_in),
        UpdateCheckState::Enabled { source: "config" }
    );

    let opted_out = UserConfig {
        check_updates: Some(false),
        ..UserConfig::default()
    };
    assert_eq!(
        update_check_state(&opted_out),
        UpdateCheckState::DisabledExplicit { source: "config" }
    );

    guard.set("OXIL_CHECK_UPDATES", "true");
    assert_eq!(
        update_check_state(&default_cfg),
        UpdateCheckState::Enabled { source: "env" }
    );
    guard.set("OXIL_CHECK_UPDATES", "false");
    assert_eq!(
        update_check_state(&opted_in),
        UpdateCheckState::DisabledExplicit { source: "env" }
    );

    guard.set("OXIL_CHECK_UPDATES", "true");
    guard.set("CI", "true");
    assert_eq!(
        update_check_state(&opted_in),
        UpdateCheckState::DisabledByGuard { env_var: "CI" }
    );
    guard.set("CI", "0");
    assert!(update_check_state(&opted_in).is_enabled());

    guard.set("DO_NOT_TRACK", "1");
    assert_eq!(
        update_check_state(&opted_in),
        UpdateCheckState::DisabledByGuard {
            env_var: "DO_NOT_TRACK"
        }
    );

    // Non-standard truthy values on OXIL_NO_UPDATE_CHECK must fail closed.
    guard.set("OXIL_NO_UPDATE_CHECK", "always");
    assert_eq!(
        update_check_state(&opted_in),
        UpdateCheckState::DisabledByGuard {
            env_var: "OXIL_NO_UPDATE_CHECK"
        }
    );
}

#[test]
fn cache_roundtrip_normalizes_version_and_respects_ttl_backoff() {
    let dir = unique_tmp_dir("update-cache");
    let path = dir.join("update-check.json");

    let ok_rec = UpdateCache {
        checked_at_secs: 1_000_000,
        latest_version: Some("v0.1.6".to_owned()),
        last_ok: true,
    };
    assert!(save_cache_at(&path, &ok_rec).is_ok());
    assert_eq!(load_cache_at(&path), Some(ok_rec.clone()));
    assert!(!ok_rec.is_stale(1_000_000 + CACHE_TTL_OK_SECS - 1));
    assert!(ok_rec.is_stale(1_000_000 + CACHE_TTL_OK_SECS));
    assert!(ok_rec.is_stale(1_000_000 - CACHE_TTL_OK_SECS));

    // Leading `v` is normalized so callers never print `vv0.1.6`.
    assert_eq!(
        cached_newer_version_at(&path, "0.1.5"),
        Some("0.1.6".to_owned())
    );
    assert_eq!(cached_newer_version_at(&path, "0.1.6"), None);
    assert_eq!(cached_newer_version_at(&path, "0.2.0"), None);

    let err_rec = UpdateCache {
        checked_at_secs: 1_000_000,
        latest_version: None,
        last_ok: false,
    };
    assert!(!err_rec.is_stale(1_000_000 + CACHE_TTL_ERR_SECS - 1));
    assert!(err_rec.is_stale(1_000_000 + CACHE_TTL_ERR_SECS));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn server_version_mismatch_rejects_control_chars_and_fits_tui_box() {
    assert_eq!(server_version_mismatch(Some("0.1.5"), "0.1.5"), None);
    assert_eq!(server_version_mismatch(Some("v0.1.5"), "0.1.5"), None);
    assert_eq!(server_version_mismatch(None, "0.1.5"), None);
    assert_eq!(
        server_version_mismatch(Some("0.1.4\x1b[31m"), "0.1.5"),
        None
    );

    let msg = server_version_mismatch(Some("0.1.4"), "0.1.5");
    assert!(
        msg.as_deref()
            .is_some_and(|s| s.contains("v0.1.4") && s.contains("v0.1.5"))
    );

    // Compact row must fit within watch.rs's 78-char interior including `"Version  : WARN "`.
    let compact = server_version_mismatch_compact(Some("0.10.14"), "0.10.15");
    let row = format!("Version  : WARN {}", compact.as_deref().unwrap_or_default());
    assert!(row.chars().count() <= 78, "row overflowed 78 chars: {row}");
    assert!(row.contains("oxil restart"));

    assert_eq!(
        parse_cli_version_output("oxil 0.1.6\n"),
        Some("0.1.6".to_owned())
    );
    assert_eq!(parse_cli_version_output("unknown"), None);
}

#[test]
fn non_oxil_health_payload_is_rejected_and_restart_args_preserve_flags() {
    let unrelated: Result<HealthInfo, _> = serde_json::from_str(r#"{"status":"ok"}"#);
    assert!(
        unrelated
            .as_ref()
            .is_ok_and(|h| !is_verified_oxil_health(h))
    );

    let unrelated_with_ver: Result<HealthInfo, _> =
        serde_json::from_str(r#"{"status":"ok","version":"1.2.0"}"#);
    assert!(
        unrelated_with_ver
            .as_ref()
            .is_ok_and(|h| !is_verified_oxil_health(h))
    );

    let oxil_health: Result<HealthInfo, _> =
        serde_json::from_str(r#"{"status":"ok","version":"0.1.5","mlx_version":"0.32.5"}"#);
    assert!(oxil_health.as_ref().is_ok_and(is_verified_oxil_health));

    let mut cfg = ServerConfig::from_env(None, None, None, None, false, false);
    cfg.host = "127.0.0.1".to_owned();
    cfg.port = 9090;
    cfg.model_dir = Some(PathBuf::from("/tmp/my-model"));
    cfg.dflash_dir = Some(PathBuf::from("/tmp/my-dflash"));
    cfg.no_dflash = true;
    cfg.no_mtp = true;
    let args = build_restart_args(&cfg);
    assert_eq!(
        args,
        vec![
            "--host",
            "127.0.0.1",
            "--port",
            "9090",
            "--model-dir",
            "/tmp/my-model",
            "--dflash-dir",
            "/tmp/my-dflash",
            "--no-dflash",
            "--no-mtp",
            "restart",
        ]
    );
}

#[test]
fn watch_render_frame_shows_opted_in_update_without_truncating() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let keys = [
        "OXIL_NO_UPDATE_CHECK",
        "DO_NOT_TRACK",
        "CI",
        "OXIL_CHECK_UPDATES",
        "OXIL_SSD_CACHE_DIR",
    ];
    let guard = EnvGuard::new(&keys);
    for k in keys {
        guard.remove(k);
    }

    let dir = unique_tmp_dir("watch-update");
    assert!(
        save_cache_at(
            &dir.join("update-check.json"),
            &UpdateCache {
                checked_at_secs: 1_000_000,
                latest_version: Some("99.99.99".to_owned()),
                last_ok: true,
            },
        )
        .is_ok()
    );
    guard.set("OXIL_CHECK_UPDATES", "true");
    guard.set("OXIL_SSD_CACHE_DIR", &dir);

    let mut cfg = ServerConfig::from_env(
        Some("127.0.0.1".to_owned()),
        Some(1),
        None,
        None,
        false,
        false,
    );
    cfg.cache_dir.clone_from(&dir);
    let frame = watch::render_frame(&cfg, 10, false);
    assert!(
        frame.contains(&format!(
            "Update   : v{CURRENT_VERSION} -> v99.99.99 available (run: oxil upgrade)"
        )),
        "expected untruncated update row in watch frame:\n{frame}"
    );
    for line in frame.lines() {
        assert_eq!(line.chars().count(), 82, "unexpected box width: {line}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn setup_opt_in_prompt_distinguishes_eof_default_no_and_yes() {
    assert_eq!(parse_opt_in_updates_input(0, ""), None);
    assert_eq!(parse_opt_in_updates_input(1, "\n"), Some(false));
    assert_eq!(parse_opt_in_updates_input(2, "n\n"), Some(false));
    assert_eq!(parse_opt_in_updates_input(3, "no\n"), Some(false));
    assert_eq!(parse_opt_in_updates_input(2, "y\n"), Some(true));
    assert_eq!(parse_opt_in_updates_input(4, "YES\n"), Some(true));
}

#[test]
fn cli_parses_upgrade_and_enforces_notice_eligibility() {
    let parsed = Cli::try_parse_from(["oxil", "upgrade", "--check", "--no-restart"]);
    assert!(matches!(
        parsed.map(|c| c.command),
        Ok(Commands::Upgrade {
            check: true,
            no_restart: true,
            refresh_cache: false,
        })
    ));

    assert!(is_update_notice_eligible(&Commands::Doctor));
    assert!(is_update_notice_eligible(&Commands::Start {
        extra: vec![]
    }));
    assert!(is_update_notice_eligible(&Commands::Status {
        watch: false,
        interval: 1,
        once: false,
    }));
    assert!(is_update_notice_eligible(&Commands::Launch {
        dry_run: false,
        tool: "list".to_owned(),
        rest: vec![],
    }));
    assert!(is_update_notice_eligible(&Commands::Launch {
        dry_run: false,
        tool: "editor".to_owned(),
        rest: vec![],
    }));
    // Exec'd agent launchers & dry-run commands must NOT spawn background children.
    assert!(!is_update_notice_eligible(&Commands::Launch {
        dry_run: false,
        tool: "claude".to_owned(),
        rest: vec![],
    }));
    assert!(!is_update_notice_eligible(&Commands::Code {
        dry_run: false,
        rest: vec![],
    }));
    assert!(!is_update_notice_eligible(&Commands::Models {
        action: Some(ModelsAction::Pull {
            target: "swift-qwen4".to_owned(),
            file: None,
            dir: None,
            dry_run: true,
            no_use: false,
            no_dflash: false,
            no_vision: false,
            no_audio: false,
        }),
    }));
    assert!(!is_update_notice_eligible(&Commands::Status {
        watch: true,
        interval: 1,
        once: false,
    }));
    assert!(!is_update_notice_eligible(&Commands::Status {
        watch: false,
        interval: 1,
        once: true,
    }));
    assert!(!is_update_notice_eligible(&Commands::Setup {
        choice: Some(1),
        pull: false,
        dry_run: true,
    }));
    assert!(!is_update_notice_eligible(&Commands::Upgrade {
        check: true,
        no_restart: false,
        refresh_cache: false,
    }));
    assert!(!is_update_notice_eligible(&Commands::Stop));
}

#[test]
fn config_set_and_unset_check_updates_persists() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let dir = unique_tmp_dir("cfg-upd");
    let cfg_file = dir.join("config.json");
    let guard = EnvGuard::new(&["OXIL_CONFIG_PATH"]);
    guard.set("OXIL_CONFIG_PATH", &cfg_file);

    assert!(user_config::cmd_set("check-updates", "true").is_ok());
    assert_eq!(user_config::load().check_updates, Some(true));
    assert!(user_config::cmd_unset("check_updates").is_ok());
    assert_eq!(user_config::load().check_updates, None);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn doctor_parses_oxil_server_check_mlx_statuses_and_dyld_errors() {
    assert_eq!(
        parse_mlx_check_output("status=ok runtime=0.32.5 compiled=0.32.5\n", "", true),
        MlxProbeResult::Ok {
            runtime: "0.32.5".to_owned(),
            compiled: "0.32.5".to_owned(),
        }
    );

    assert_eq!(
        parse_mlx_check_output(
            "status=warn runtime=0.32.6 compiled=0.32.5 hint=if Metal warmup fails, run `oxil upgrade`\n",
            "",
            true,
        ),
        MlxProbeResult::Warn {
            runtime: "0.32.6".to_owned(),
            compiled: "0.32.5".to_owned(),
            hint: "if Metal warmup fails, run `oxil upgrade`".to_owned(),
        }
    );

    assert_eq!(
        parse_mlx_check_output(
            "status=incompatible runtime=0.32.4 compiled=0.32.5 hint=run `brew update && brew upgrade mlx`\n",
            "Error: incompatible libmlx runtime 0.32.4 vs compiled 0.32.5",
            false,
        ),
        MlxProbeResult::Incompatible {
            runtime: "0.32.4".to_owned(),
            compiled: "0.32.5".to_owned(),
            hint: "run `brew update && brew upgrade mlx`".to_owned(),
        }
    );

    assert!(matches!(
        parse_mlx_check_output(
            "",
            "dyld[123]: Symbol not found: __ZN3mlx4core4fast12metal_kernelE\n",
            false,
        ),
        MlxProbeResult::DyldLinkError(msg) if msg.contains("Symbol not found")
    ));

    // Older oxil-server binaries that do not support `--check-mlx` fall back gracefully.
    assert_eq!(
        parse_mlx_check_output(
            "",
            "error: unexpected argument '--check-mlx' found\n",
            false,
        ),
        MlxProbeResult::Unsupported
    );

    // Non-zero exit on `status=warn` or missing `compiled=` must not be misclassified as healthy.
    assert_eq!(
        parse_mlx_check_output("status=warn runtime=0.32.6 compiled=0.32.5\n", "", false),
        MlxProbeResult::Unsupported
    );
    assert_eq!(
        parse_mlx_check_output("status=ok runtime=0.32.5\n", "", true),
        MlxProbeResult::Unsupported
    );

    // Permissive MLX version comparison supports `.devYYYYMMDD+hash` and `-rc` tags.
    assert!(is_mlx_older("0.32.4", "0.32.5"));
    assert!(is_mlx_older("0.32.4.dev20261201+abc123", "0.32.5"));
    assert!(is_mlx_older("v0.32.4-rc1", "0.32.5"));
    assert!(!is_mlx_older("0.32.5", "0.32.5"));
    assert!(!is_mlx_older("0.33.0", "0.32.5"));
    assert!(!is_mlx_older("0.32.4foo", "0.32.5"));

    // Homebrew `brew outdated --formula --quiet <name>` exits 1 when outdated, 0 when current.
    assert!(parse_brew_outdated_output("mlx\n", Some(1), "mlx"));
    assert!(parse_brew_outdated_output(
        "zach0028/oxil/oxil\n",
        Some(1),
        "oxil"
    ));
    assert!(!parse_brew_outdated_output("", Some(0), "mlx"));
    assert!(!parse_brew_outdated_output("other\n", Some(1), "mlx"));
    assert!(!parse_brew_outdated_output("mlx\n", Some(2), "mlx"));
}
