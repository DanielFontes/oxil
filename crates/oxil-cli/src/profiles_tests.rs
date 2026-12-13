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
        (96, HardwareTier::Full),
        (128, HardwareTier::Full),
        (192, HardwareTier::Full),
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
    assert!(table_36.contains("Planned for v0.2"));

    let table_24 = render_memory_advisor(24, "Apple M4 Pro");
    assert!(table_24.contains("compact (24 GB)"));
    assert!(table_24.contains("qwen4-3bit"));
    assert!(table_24.contains("qwen4-2bit"));

    let table_16 = render_memory_advisor(16, "Apple M3");
    assert!(table_16.contains("edge (< 24 GB)"));
    assert!(table_16.contains("v0.2"));

    // Verify every ASCII border & cell row across all 5 tiers has identical exact width.
    for ram in [16u64, 18, 24, 36, 48, 64] {
        let rendered = render_memory_advisor(ram, "Apple M4 Max");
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
fn format_ple_resolution_matches_40gb_auto_threshold_and_flags_invalid() {
    assert_eq!(
        format_ple_resolution("auto", Some(36)),
        "auto -> mmap (36 GB RAM <= 40 GB)"
    );
    assert_eq!(
        format_ple_resolution("auto", Some(40)),
        "auto -> mmap (40 GB RAM <= 40 GB)"
    );
    assert_eq!(
        format_ple_resolution("auto", Some(41)),
        "auto -> ram (41 GB RAM > 40 GB)"
    );
    assert_eq!(
        format_ple_resolution("auto", Some(44)),
        "auto -> ram (44 GB RAM > 40 GB)"
    );
    assert_eq!(
        format_ple_resolution("auto", Some(48)),
        "auto -> ram (48 GB RAM > 40 GB)"
    );
    assert!(format_ple_resolution("MMAP", Some(64)).contains("-10.7 GiB"));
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

    // Choice 2 is planned v0.2 on Balanced/Compact, selectable on High/Full.
    assert!(select_profile_option(HardwareTier::Balanced.options(), 2).is_err());
    assert!(select_profile_option(HardwareTier::Compact.options(), 2).is_err());
    assert!(select_profile_option(HardwareTier::Balanced.options(), 3).is_ok());
    assert!(select_profile_option(HardwareTier::High.options(), 2).is_ok());
    assert!(select_profile_option(HardwareTier::Full.options(), 2).is_ok());
    assert!(select_profile_option(HardwareTier::Full.options(), 9).is_err());
}

#[test]
fn compressed_qwen4_pull_presets_resolve_to_verified_hf_repos() {
    assert_eq!(
        models::resolve_pull_spec("qwen4-oq3e").ok(),
        Some((
            "mlx-community/Qwen4-35B-A3B-oQ3e-mtp".to_owned(),
            "Qwen4-35B-A3B-oQ3e-mtp".to_owned()
        ))
    );
    assert_eq!(
        models::resolve_pull_spec("qwen4-3bit").ok(),
        Some((
            "mlx-community/Qwen4-35B-A3B-3bit".to_owned(),
            "Qwen4-35B-A3B-3bit".to_owned()
        ))
    );
    assert_eq!(
        models::resolve_pull_spec("qwen4-2bit").ok(),
        Some((
            "AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-2bit".to_owned(),
            "Qwen4-35B-A3B-Uncensored-MLX-AD-2bit".to_owned()
        ))
    );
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

    let srv = ServerConfig::from_env(None, None, None, None, false);
    assert_eq!(srv.ple_offload, "mmap");
    assert_eq!(srv.ple_cache_mb, 64);

    // Uppercase env var is normalized so clap ValueEnum on oxil-server accepts it.
    env.set("OXIL_PLE_OFFLOAD", std::ffi::OsStr::new("RAM"));
    let srv_env = ServerConfig::from_env(None, None, None, None, false);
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
