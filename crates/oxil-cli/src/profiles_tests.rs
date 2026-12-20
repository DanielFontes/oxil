//! Unit tests for hardware memory tiers, advisor rendering, `ple_offload` config, and compressed presets.

use std::ffi::OsString;
use std::path::PathBuf;

use clap::Parser;

use super::*;
use crate::client::HealthInfo;
use crate::server::build_server_args;
use crate::tests::ENV_LOCK;
use crate::{Cli, Commands};

/// RAII guard restoring modified environment variables and removing a temp config file on drop.
struct EnvGuard {
    saved: Vec<(&'static str, Option<OsString>)>,
    cleanup_file: Option<PathBuf>,
}

impl EnvGuard {
    fn new(keys: &[&'static str], cleanup_file: Option<PathBuf>) -> Self {
        let saved = keys.iter().map(|&k| (k, std::env::var_os(k))).collect();
        Self {
            saved,
            cleanup_file,
        }
    }

    fn set(&self, key: &str, val: &std::ffi::OsStr) {
        assert!(
            self.saved.iter().any(|(k, _)| *k == key),
            "EnvGuard must track '{key}' so it is restored on drop"
        );
        // SAFETY: caller holds `crate::tests::ENV_LOCK` for the entire lifetime of `EnvGuard`.
        #[allow(unsafe_code)]
        unsafe {
            std::env::set_var(key, val);
        }
    }

    fn remove(&self, key: &str) {
        assert!(
            self.saved.iter().any(|(k, _)| *k == key),
            "EnvGuard must track '{key}' so it is restored on drop"
        );
        // SAFETY: caller holds `crate::tests::ENV_LOCK` for the entire lifetime of `EnvGuard`.
        #[allow(unsafe_code)]
        unsafe {
            std::env::remove_var(key);
        }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        if let Some(ref path) = self.cleanup_file {
            let _ = std::fs::remove_file(path);
        }
        for (key, old) in &self.saved {
            // SAFETY: caller holds `crate::tests::ENV_LOCK` until after `EnvGuard` drops.
            #[allow(unsafe_code)]
            unsafe {
                match old {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

#[test]
fn hardware_tier_classifies_all_apple_silicon_ram_sizes() {
    for (ram, expected) in [
        (0u64, HardwareTier::Limited),
        (8, HardwareTier::Limited),
        (16, HardwareTier::Limited),
        (18, HardwareTier::Limited),
        (23, HardwareTier::Limited),
        (24, HardwareTier::Compact),
        (31, HardwareTier::Compact),
        (32, HardwareTier::Balanced),
        (36, HardwareTier::Balanced),
        (40, HardwareTier::Balanced),
        (47, HardwareTier::Balanced),
        (48, HardwareTier::High),
        (64, HardwareTier::Full),
        (95, HardwareTier::Full),
        (96, HardwareTier::Studio),
        (128, HardwareTier::Studio),
        (192, HardwareTier::Studio),
    ] {
        assert_eq!(
            HardwareTier::from_ram_gib(ram),
            expected,
            "unexpected tier for {ram} GB"
        );
    }
}

#[test]
fn memory_advisor_renders_three_transparent_options_for_36gb_and_24gb() {
    let table_36 = render_memory_advisor(36, "Apple M3 Max");
    assert!(table_36.contains("balanced (32-36 GB)"));
    assert!(table_36.contains("swift-qwen4"));
    assert!(table_36.contains("qwen4-oq3e"));
    assert!(table_36.contains("qwen4-oq2.5e"));
    assert!(!table_36.contains("Planned for v0.2"));

    let table_24 = render_memory_advisor(24, "Apple M4 Pro");
    assert!(table_24.contains("compact (24 GB)"));
    assert!(table_24.contains("qwen4-oq2.5e"));
    assert!(!table_24.contains("qwen4-3bit-text"));
    assert!(!table_24.contains("qwen4-oq3e"));
    assert!(table_24.contains("glimmer-1.5") && table_24.contains("qwen3-4b"));

    let table_128 = render_memory_advisor(128, "Apple M3 Ultra");
    assert!(table_128.contains("studio (96+ GB)"));
    assert!(table_128.contains("swift-qwen4-8bit"));

    let table_16 = render_memory_advisor(16, "Apple M3");
    assert!(table_16.contains("edge (< 24 GB)"));
    assert!(table_16.contains("qwen3-4b"));

    // Verify every ASCII border & cell row across all 6 tiers has identical exact width
    // and never recommends uncensored / abliterated fine-tunes.
    for ram in [16u64, 18, 24, 36, 48, 64, 128] {
        let rendered = render_memory_advisor(ram, "Apple M4 Max");
        let lower = rendered.to_ascii_lowercase();
        for banned in ["uncensored", "abliterat", "atomicchat", "dsif2012"] {
            assert!(
                !lower.contains(banned),
                "advisor for {ram} GB must not contain '{banned}'"
            );
        }
        let box_lines: Vec<&str> = rendered.lines().skip(1).collect();
        let expected_w = box_lines[0].chars().count();
        for line in &box_lines {
            assert_eq!(
                line.chars().count(),
                expected_w,
                "misaligned advisor row for {ram} GB: {line}"
            );
        }
    }
}

#[test]
fn format_ple_resolution_matches_52gb_auto_threshold_and_flags_invalid() {
    assert_eq!(
        format_ple_resolution("auto", Some(36)),
        "auto -> mmap (36 GB RAM <= 52 GB)"
    );
    assert_eq!(
        format_ple_resolution("auto", Some(48)),
        "auto -> mmap (48 GB RAM <= 52 GB)"
    );
    assert_eq!(
        format_ple_resolution("auto", Some(52)),
        "auto -> mmap (52 GB RAM <= 52 GB)"
    );
    assert_eq!(
        format_ple_resolution("auto", Some(53)),
        "auto -> ram (53 GB RAM > 52 GB)"
    );
    assert_eq!(
        format_ple_resolution("auto", Some(64)),
        "auto -> ram (64 GB RAM > 52 GB)"
    );
    assert!(format_ple_resolution("MMAP", Some(64)).contains("-8..21 GiB"));
    assert!(format_ple_resolution("RAM", Some(36)).contains("GPU memory"));
    assert!(format_ple_resolution("bogus", Some(64)).contains("invalid"));
}

#[test]
fn choice_parser_handles_eof_enter_and_option_selectability() {
    let valid = vec!["1".to_owned(), "3".to_owned()];
    assert!(parse_choice_input(0, "", &valid).is_err());
    assert_eq!(parse_choice_input(1, "\n", &valid), Ok(1));
    assert_eq!(parse_choice_input(2, "3\n", &valid), Ok(3));
    assert!(parse_choice_input(4, "abc\n", &valid).is_err());

    // All Compact (24 GB) & Limited (8-18 GB) options are selectable in v0.2.0.
    assert!(select_profile_option(HardwareTier::Balanced.options(), 1).is_ok());
    assert!(select_profile_option(HardwareTier::Balanced.options(), 2).is_ok());
    assert!(select_profile_option(HardwareTier::Balanced.options(), 3).is_ok());
    assert!(select_profile_option(HardwareTier::Compact.options(), 1).is_ok());
    assert!(select_profile_option(HardwareTier::Compact.options(), 2).is_ok());
    assert!(select_profile_option(HardwareTier::Compact.options(), 3).is_ok());
    assert!(select_profile_option(HardwareTier::Compact.options(), 4).is_ok());
    assert!(select_profile_option(HardwareTier::Limited.options(), 1).is_ok());
    // Non-selectable placeholder option still returns a clear error naming only ready choices.
    let mut mock_opts = HardwareTier::Compact.options()[..3].to_vec();
    mock_opts[2].selectable = false;
    let unavail = select_profile_option(&mock_opts, 3)
        .err()
        .unwrap_or_default();
    assert!(unavail.contains("--choice 1 or --choice 2") && !unavail.contains("--choice 3"));
    // Verify Compact choice 1 enables DFlash2 and choice 2 disables DFlash2 in UserConfig.
    let mut cfg = user_config::UserConfig::default();
    if let Ok(opt2) = select_profile_option(HardwareTier::Compact.options(), 2) {
        apply_profile_option(&mut cfg, opt2);
        assert_eq!(cfg.ple_offload.as_deref(), Some("mmap"));
        assert_eq!(cfg.no_dflash, Some(true));
    }
    if let Ok(opt1) = select_profile_option(HardwareTier::Compact.options(), 1) {
        apply_profile_option(&mut cfg, opt1);
        assert_eq!(cfg.ple_offload.as_deref(), Some("mmap"));
        assert_eq!(cfg.no_dflash, Some(false));
    }
    assert!(select_profile_option(HardwareTier::High.options(), 2).is_ok());
    assert!(select_profile_option(HardwareTier::Full.options(), 2).is_ok());
    assert!(select_profile_option(HardwareTier::Studio.options(), 1).is_ok());
    assert!(select_profile_option(HardwareTier::Full.options(), 9).is_err());
}

#[test]
fn compressed_qwen4_pull_presets_resolve_to_verified_clean_hf_repos() {
    for (preset, expected_repo, expected_dir) in [
        (
            "qwen4-oq2.5e",
            "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp",
            "Qwen4-35B-A3B-oQ2.5e-mtp",
        ),
        (
            "qwen4-2bit",
            "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp",
            "Qwen4-35B-A3B-oQ2.5e-mtp",
        ),
        (
            "qwen4-3bit-text",
            "mlx-community/Qwen4-35B-A3B-3bit-text",
            "Qwen4-35B-A3B-3bit-text",
        ),
        (
            "qwen4-3bit",
            "mlx-community/Qwen4-35B-A3B-3bit",
            "Qwen4-35B-A3B-3bit",
        ),
        (
            "qwen4-oq3e",
            "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
            "Qwen4-35B-A3B-oQ3e-mtp",
        ),
        (
            "qwen4-4bit-text",
            "mlx-community/Qwen4-35B-A3B-4bit-text",
            "Qwen4-35B-A3B-4bit-text",
        ),
        (
            "oq4e",
            "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
            "Qwen4-35B-A3B-oQ4e-mtp",
        ),
        (
            "qwen4-oq4e",
            "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
            "Qwen4-35B-A3B-oQ4e-mtp",
        ),
        (
            "qwen4-mtp",
            "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
            "Qwen4-35B-A3B-oQ4e-mtp",
        ),
        (
            "swift-qwen4-4bit",
            "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
            "Swift-Qwen4-35B-A3B-MLX-4bit",
        ),
        (
            "swift-qwen4-6bit",
            "ukisai/Swift-Qwen4-35B-A3B-MLX-6bit",
            "Swift-Qwen4-35B-A3B-MLX-6bit",
        ),
        (
            "swift-6bit",
            "ukisai/Swift-Qwen4-35B-A3B-MLX-6bit",
            "Swift-Qwen4-35B-A3B-MLX-6bit",
        ),
        (
            "qwen4-oq6e",
            "mlx-community/Qwen4-35B-A3B-oQ6e-mtp",
            "Qwen4-35B-A3B-oQ6e-mtp",
        ),
        (
            "qwen4-oq8e",
            "mlx-community/Qwen4-35B-A3B-oQ8e-mtp",
            "Qwen4-35B-A3B-oQ8e-mtp",
        ),
        (
            "swift-qwen4-8bit",
            "mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp",
            "Swift-Qwen4-35B-A3B-oQ8e-mtp",
        ),
        (
            "swift-8bit",
            "mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp",
            "Swift-Qwen4-35B-A3B-oQ8e-mtp",
        ),
    ] {
        let lower_repo = expected_repo.to_ascii_lowercase();
        for banned in ["uncensored", "abliterat", "atomicchat", "dsif2012"] {
            assert!(
                !lower_repo.contains(banned),
                "preset {preset} must point to a clean repo (found '{banned}')"
            );
        }
        assert_eq!(
            models::resolve_pull_spec(preset).ok(),
            Some((expected_repo.to_owned(), expected_dir.to_owned())),
            "mismatch for preset {preset}"
        );
    }

    // Every profile option across all 6 tiers that names a preset must resolve cleanly.
    for tier in [
        HardwareTier::Studio,
        HardwareTier::Full,
        HardwareTier::High,
        HardwareTier::Balanced,
        HardwareTier::Compact,
        HardwareTier::Limited,
    ] {
        for opt in tier.options() {
            if let Some(preset) = opt.model_preset {
                let resolved = models::resolve_pull_spec(preset);
                assert!(
                    resolved.is_ok(),
                    "tier {tier:?} option {} preset '{preset}' failed to resolve",
                    opt.id
                );
                if let Ok((repo, _)) = resolved {
                    let lower = repo.to_ascii_lowercase();
                    for banned in ["uncensored", "abliterat", "atomicchat", "dsif2012"] {
                        assert!(
                            !lower.contains(banned),
                            "tier {tier:?} preset '{preset}' resolved to disallowed repo {repo} ('{banned}')",
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn setup_subcommand_parses_ple_config_roundtrips_and_cli_flags_override_defaults() {
    let parsed = Cli::try_parse_from(["oxil", "setup", "--choice", "3", "--dry-run"]);
    assert!(parsed.is_ok());
    if let Ok(cli) = parsed {
        assert!(matches!(
            cli.command,
            Commands::Setup {
                choice: Some(3),
                pull: false,
                dry_run: true
            }
        ));
    }

    let _lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tmp = std::env::temp_dir().join(format!("oxil_cli_ple_cfg_{}.json", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let env = EnvGuard::new(
        &["OXIL_CONFIG_PATH", "OXIL_PLE_OFFLOAD", "OXIL_PLE_CACHE_MB"],
        Some(tmp.clone()),
    );
    env.set("OXIL_CONFIG_PATH", tmp.as_os_str());
    env.remove("OXIL_PLE_OFFLOAD");
    env.remove("OXIL_PLE_CACHE_MB");

    assert!(user_config::cmd_set("ple_offload", "mmap").is_ok());
    assert!(user_config::cmd_set("ple_cache_mb", "64").is_ok());
    assert!(user_config::cmd_set("ple_offload", "invalid").is_err());

    let loaded = user_config::load();
    assert_eq!(loaded.ple_offload.as_deref(), Some("mmap"));
    assert_eq!(loaded.ple_cache_mb, Some(64));

    let srv = ServerConfig::from_env(None, None, None, None, false, false);
    assert_eq!(srv.ple_offload, "mmap");
    assert_eq!(srv.ple_cache_mb, 64);

    // Uppercase env var is normalized so clap ValueEnum on oxil-server accepts it.
    env.set("OXIL_PLE_OFFLOAD", std::ffi::OsStr::new("RAM"));
    let srv_env = ServerConfig::from_env(None, None, None, None, false, false);
    assert_eq!(srv_env.ple_offload, "ram");
    env.remove("OXIL_PLE_OFFLOAD");

    // Passing `--ple-offload` or `--ple-cache-mb=` via extra_args must not emit duplicate flags.
    let fake_model_dir =
        std::env::temp_dir().join(format!("oxil_cli_fake_model_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&fake_model_dir);
    let _ = std::fs::write(fake_model_dir.join("config.json"), "{}");
    let mut cfg_with_dir = srv.clone();
    cfg_with_dir.model_dir = Some(fake_model_dir.clone());
    let extra = vec![
        "--ple-offload".to_owned(),
        "ram".to_owned(),
        "--ple-cache-mb=128".to_owned(),
    ];
    let args = build_server_args(&cfg_with_dir, &extra);
    let _ = std::fs::remove_dir_all(&fake_model_dir);
    assert!(args.is_ok(), "build_server_args failed: {args:?}");
    if let Ok(built) = args {
        assert_eq!(built.iter().filter(|a| *a == "--ple-offload").count(), 1);
        assert_eq!(
            built
                .iter()
                .filter(|a| a.starts_with("--ple-cache-mb"))
                .count(),
            1
        );
    }

    assert!(user_config::cmd_unset("ple_offload").is_ok());
    assert!(user_config::cmd_unset("ple_cache_mb").is_ok());
    let cleared = user_config::load();
    assert_eq!(cleared.ple_offload, None);
    assert_eq!(cleared.ple_cache_mb, None);
}

#[test]
fn health_info_deserializes_with_and_without_ple_offload_field() {
    let with_ple = r#"{
        "status": "ok", "version": "0.1.2", "mlx_version": "0.31.1",
        "loaded_model": "Swift-Qwen4", "mtp_loaded": false, "dflash_loaded": true,
        "vision_loaded": true, "kv_mode": "tq4", "ple_offload": "mmap",
        "max_context_tokens": 262144, "phys_footprint_bytes": 100,
        "gpu_active_bytes": 50, "memory_pressure": "normal"
    }"#;
    let parsed: Result<HealthInfo, _> = serde_json::from_str(with_ple);
    assert!(parsed.is_ok());
    assert_eq!(
        parsed.ok().and_then(|h| h.ple_offload).as_deref(),
        Some("mmap")
    );

    // Backwards compatibility with older `oxil-server` binaries that omit `ple_offload`.
    let legacy = r#"{
        "status": "ok", "version": "0.1.1", "mlx_version": "0.31.1",
        "loaded_model": "Swift-Qwen4", "mtp_loaded": false, "dflash_loaded": true,
        "vision_loaded": true, "kv_mode": "tq4",
        "max_context_tokens": 262144, "phys_footprint_bytes": 100,
        "gpu_active_bytes": 50, "memory_pressure": "normal"
    }"#;
    let parsed_legacy: Result<HealthInfo, _> = serde_json::from_str(legacy);
    assert!(parsed_legacy.is_ok());
    assert_eq!(parsed_legacy.ok().and_then(|h| h.ple_offload), None);
}

#[test]
fn no_mtp_config_env_and_cli_arg_dedup_roundtrip() {
    let _lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tmp = std::env::temp_dir().join(format!("oxil_cli_nomtp_cfg_{}.json", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let env = EnvGuard::new(&["OXIL_CONFIG_PATH", "OXIL_NO_MTP"], Some(tmp.clone()));
    env.set("OXIL_CONFIG_PATH", tmp.as_os_str());
    env.remove("OXIL_NO_MTP");

    assert!(user_config::cmd_set("no_mtp", "true").is_ok());
    assert_eq!(user_config::load().no_mtp, Some(true));

    let srv = ServerConfig::from_env(None, None, None, None, false, false);
    assert!(srv.no_mtp);

    // OXIL_NO_MTP=0 explicitly overrides saved config=true.
    env.set("OXIL_NO_MTP", std::ffi::OsStr::new("0"));
    let srv_override = ServerConfig::from_env(None, None, None, None, false, false);
    assert!(!srv_override.no_mtp);
    env.remove("OXIL_NO_MTP");

    let fake_model_dir =
        std::env::temp_dir().join(format!("oxil_cli_fake_nomtp_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&fake_model_dir);
    let _ = std::fs::write(fake_model_dir.join("config.json"), "{}");
    let mut cfg = srv.clone();
    cfg.model_dir = Some(fake_model_dir.clone());
    let built_single = build_server_args(&cfg, &[]);
    let built_dedup = build_server_args(&cfg, &["--no-mtp".to_owned()]);
    let _ = std::fs::remove_dir_all(&fake_model_dir);

    assert_eq!(
        built_single
            .unwrap_or_default()
            .iter()
            .filter(|a| *a == "--no-mtp")
            .count(),
        1
    );
    assert_eq!(
        built_dedup
            .unwrap_or_default()
            .iter()
            .filter(|a| *a == "--no-mtp")
            .count(),
        1
    );

    assert!(user_config::cmd_unset("no_mtp").is_ok());
    assert_eq!(user_config::load().no_mtp, None);
}

#[test]
fn pull_disables_xet_behind_proxy_unless_explicitly_configured() {
    let _lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let env = EnvGuard::new(
        &[
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "HF_HUB_DISABLE_XET",
        ],
        None,
    );
    for k in [
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "HF_HUB_DISABLE_XET",
    ] {
        env.remove(k);
    }
    assert!(!models::should_disable_xet());

    env.set("HTTP_PROXY", std::ffi::OsStr::new("http://127.0.0.1:8888"));
    assert!(models::should_disable_xet());

    // Respect explicit user override if already set in environment.
    env.set("HF_HUB_DISABLE_XET", std::ffi::OsStr::new("0"));
    assert!(!models::should_disable_xet());
}

#[test]
fn env_bool_overrides_saved_no_dflash_and_ignores_invalid_source() {
    let _lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tmp = std::env::temp_dir().join(format!("oxil_cli_envbool_{}.json", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let env = EnvGuard::new(
        &["OXIL_CONFIG_PATH", "OXIL_NO_DFLASH", "OXIL_NO_MTP"],
        Some(tmp.clone()),
    );
    env.set("OXIL_CONFIG_PATH", tmp.as_os_str());
    env.remove("OXIL_NO_DFLASH");
    env.remove("OXIL_NO_MTP");

    assert!(user_config::cmd_set("no_dflash", "true").is_ok());
    let srv_saved = ServerConfig::from_env(None, None, None, None, false, false);
    assert!(srv_saved.no_dflash);

    // Trimmed `0`/`false` env var overrides saved config=true.
    env.set("OXIL_NO_DFLASH", std::ffi::OsStr::new(" false "));
    let srv_off = ServerConfig::from_env(None, None, None, None, false, false);
    assert!(!srv_off.no_dflash);
    assert_eq!(user_config::src_bool("OXIL_NO_DFLASH", true), "env");

    // Invalid env value falls back to config and reports SOURCE = config (not env).
    env.set("OXIL_NO_MTP", std::ffi::OsStr::new("bogus"));
    assert_eq!(user_config::src_bool("OXIL_NO_MTP", true), "config");
    assert_eq!(user_config::src_bool("OXIL_NO_MTP", false), "default");

    // `reload_config_for_use` preserves CLI --no-mtp and --no-dflash for base models,
    // while clearing --no-dflash when switching to a DFlash2 drafter.
    env.remove("OXIL_NO_DFLASH");
    env.remove("OXIL_NO_MTP");
    let mut cli_cfg = ServerConfig::from_env(None, None, None, None, true, true);
    cli_cfg.no_dflash = true;
    cli_cfg.no_mtp = true;
    let base_reloaded = models::reload_config_for_use(&cli_cfg, false);
    assert!(base_reloaded.no_mtp);
    assert!(base_reloaded.no_dflash);
    assert!(user_config::cmd_set("no_dflash", "false").is_ok());
    let draft_reloaded = models::reload_config_for_use(&cli_cfg, true);
    assert!(draft_reloaded.no_mtp);
    assert!(!draft_reloaded.no_dflash);
}

#[test]
fn doctor_speculative_notes_distinguish_dflash_only_from_l1() {
    assert_eq!(
        crate::doctor::format_speculative_notes(false, true, true),
        "DFlash2 ready | MTP disabled (DFlash2-only)"
    );
    assert_eq!(
        crate::doctor::format_speculative_notes(true, true, true),
        "DFlash2 disabled | MTP disabled (L=1, no speculative decoding)"
    );
    assert_eq!(
        crate::doctor::format_speculative_notes(false, false, true),
        "no DFlash2 (optional: `oxil models pull dflash2`) | MTP disabled (L=1, no speculative decoding)"
    );
    assert_eq!(
        crate::doctor::format_speculative_notes(false, true, false),
        "DFlash2 ready"
    );
}

#[test]
fn vision_config_env_dedup_and_health_backwards_compat() -> Result<(), serde_json::Error> {
    let _lock = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tmp = std::env::temp_dir().join(format!("oxil_cli_vision_{}.json", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let env = EnvGuard::new(&["OXIL_CONFIG_PATH", "OXIL_VISION"], Some(tmp.clone()));
    env.set("OXIL_CONFIG_PATH", tmp.as_os_str());
    env.remove("OXIL_VISION");

    let srv_default = ServerConfig::from_env(None, None, None, None, false, false);
    assert_eq!(srv_default.vision, "auto");

    assert!(user_config::cmd_set("vision", "eager").is_ok());
    assert!(user_config::cmd_set("vision", "invalid").is_err());
    let srv_saved = ServerConfig::from_env(None, None, None, None, false, false);
    assert_eq!(srv_saved.vision, "eager");

    env.set("OXIL_VISION", std::ffi::OsStr::new(" OFF "));
    let srv_env = ServerConfig::from_env(None, None, None, None, false, false);
    assert_eq!(srv_env.vision, "off");

    let fake_model_dir =
        std::env::temp_dir().join(format!("oxil_cli_fake_vision_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&fake_model_dir);
    let _ = std::fs::write(fake_model_dir.join("config.json"), "{}");
    let mut cfg = srv_env;
    cfg.model_dir = Some(fake_model_dir.clone());
    let args_default = build_server_args(&cfg, &[]).unwrap_or_default();
    let args_override =
        build_server_args(&cfg, &["--vision".to_owned(), "lazy".to_owned()]).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&fake_model_dir);

    assert_eq!(args_default.iter().filter(|a| *a == "--vision").count(), 1);
    assert!(args_default.windows(2).any(|w| w == ["--vision", "off"]));
    assert_eq!(args_override.iter().filter(|a| *a == "--vision").count(), 1);
    assert!(args_override.windows(2).any(|w| w == ["--vision", "lazy"]));

    assert!(user_config::cmd_unset("vision").is_ok());
    assert_eq!(user_config::load().vision, None);

    // HealthInfo parses both v0.1.3 payloads (no vision_mode/vision_resident) and v0.1.4 payloads.
    let legacy: crate::client::HealthInfo =
        serde_json::from_str(r#"{"loaded_model":"Qwen4","vision_loaded":true,"kv_mode":"tq4"}"#)?;
    assert_eq!(crate::server::format_vision_status(&legacy), "true");

    let lazy_idle: crate::client::HealthInfo = serde_json::from_str(
        r#"{"loaded_model":"Qwen4","vision_loaded":true,"vision_mode":"lazy","vision_resident":false,"kv_mode":"tq4"}"#,
    )?;
    assert_eq!(
        crate::server::format_vision_status(&lazy_idle),
        "lazy(idle)"
    );

    let lazy_res: crate::client::HealthInfo = serde_json::from_str(
        r#"{"loaded_model":"Qwen4","vision_loaded":true,"vision_mode":"lazy","vision_resident":true,"kv_mode":"tq4"}"#,
    )?;
    assert_eq!(
        crate::server::format_vision_status(&lazy_res),
        "lazy(resident)"
    );
    Ok(())
}

#[test]
fn opt_in_trellis_presets_strict_policy_and_fitq_path_normalization() {
    for (preset, expected_repo, expected_dir) in [
        (
            "qwen4-oq4h",
            "Jundot/Qwen4-35B-A3B-oQ4h-mtp",
            "Qwen4-35B-A3B-oQ4h-mtp",
        ),
        (
            "oq4h",
            "Jundot/Qwen4-35B-A3B-oQ4h-mtp",
            "Qwen4-35B-A3B-oQ4h-mtp",
        ),
        (
            "qwen4-oq3h",
            "Jundot/Qwen4-35B-A3B-oQ3h-mtp",
            "Qwen4-35B-A3B-oQ3h-mtp",
        ),
        (
            "oq3h",
            "Jundot/Qwen4-35B-A3B-oQ3h-mtp",
            "Qwen4-35B-A3B-oQ3h-mtp",
        ),
        (
            "qwen4-oq2.5h",
            "Jundot/Qwen4-35B-A3B-oQ2.5h-mtp",
            "Qwen4-35B-A3B-oQ2.5h-mtp",
        ),
        (
            "qwen4-oq2h",
            "Jundot/Qwen4-35B-A3B-oQ2h-mtp",
            "Qwen4-35B-A3B-oQ2h-mtp",
        ),
        (
            "qwen4-fitq-4bpw",
            "aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw",
            "Qwen4-35B-A3B-FITQ-4.00bpw",
        ),
        (
            "fitq-4bpw",
            "aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw",
            "Qwen4-35B-A3B-FITQ-4.00bpw",
        ),
    ] {
        let resolved = models::resolve_pull_spec(preset).ok();
        assert_eq!(
            resolved,
            Some((expected_repo.to_owned(), expected_dir.to_owned())),
            "mismatch for trellis preset {preset}"
        );
        let lower = expected_repo.to_ascii_lowercase();
        for banned in [
            "uncensored",
            "abliterat",
            "atomicchat",
            "dsif2012",
            "-ngram-mtp",
            "mlx-community/qwen4-35b-a3b-oq4h-mtp",
        ] {
            assert!(
                !lower.contains(banned),
                "preset {preset} must not resolve to disallowed repo '{banned}'"
            );
        }
    }

    // Strict Opt-In Rule: Choice 1 across every hardware tier stays standard MLX affine.
    for tier in [
        HardwareTier::Studio,
        HardwareTier::Full,
        HardwareTier::High,
        HardwareTier::Balanced,
        HardwareTier::Compact,
        HardwareTier::Limited,
    ] {
        if let Some(first) = tier.options().first()
            && let Some(preset) = first.model_preset
        {
            assert!(
                !preset.contains("oq2h")
                    && !preset.contains("oq2.5h")
                    && !preset.contains("oq3h")
                    && !preset.contains("oq4h")
                    && !preset.contains("fitq"),
                "tier {tier:?} Choice 1 must stay affine MLX, got '{preset}'"
            );
        }
    }

    assert!(render_trellis_opt_in_hint(16).is_none());
    assert!(render_trellis_opt_in_hint(24).is_some_and(|h| h.contains("qwen4-oq2.5h")));
    assert!(
        render_trellis_opt_in_hint(36)
            .is_some_and(|h| h.contains("qwen4-oq3h") && h.contains("qwen4-fitq-4bpw"))
    );
    assert!(
        render_trellis_opt_in_hint(64)
            .is_some_and(|h| h.contains("qwen4-oq4h") && h.contains("qwen4-fitq-4bpw"))
    );

    // Direct .fitq path normalizes to its parent directory when unambiguous.
    let tmp_dir = std::env::temp_dir().join(format!("oxil_cli_fitq_norm_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let _ = std::fs::create_dir_all(&tmp_dir);
    let _ = std::fs::write(tmp_dir.join("config.json"), r#"{"model_type":"qwen4_moe"}"#);
    let mut fitq_hdr = Vec::from(&b"FITQ"[..]);
    fitq_hdr.extend_from_slice(&1u32.to_le_bytes());
    fitq_hdr.extend_from_slice(&48u64.to_le_bytes());
    fitq_hdr.extend_from_slice(&[b' '; 48]);
    let f1 = tmp_dir.join("model.fitq");
    let _ = std::fs::write(&f1, &fitq_hdr);
    let expected_canon = std::fs::canonicalize(&tmp_dir).unwrap_or_else(|_| tmp_dir.clone());
    assert_eq!(
        crate::discover::normalize_checkpoint_path(&f1).ok(),
        Some(expected_canon)
    );
    let _ = std::fs::write(tmp_dir.join("extra.fitq"), &fitq_hdr);
    assert!(crate::discover::normalize_checkpoint_path(&f1).is_err());
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
