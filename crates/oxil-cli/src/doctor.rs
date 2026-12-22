//! Pre-flight Apple Silicon environment diagnostic (`oxil doctor`).

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::cache;
use crate::checkpoint_info::{CheckpointFormat, inspect_checkpoint_dir, parse_bits_label};
use crate::client;
use crate::discover::{
    find_in_path, find_server_bin, format_bytes, list_dflash_checkpoints,
    list_mistral5_checkpoints, list_qwen4_checkpoints, list_universal_checkpoints, macos_version,
    normalize_checkpoint_path, same_path, sysctl_string, system_cmd, unified_ram_bytes,
};
use crate::profiles::{
    HardwareTier, PLE_AUTO_MMAP_HIGH_PRECISION_RAM_GIB, PLE_AUTO_MMAP_THRESHOLD_GIB,
    render_memory_advisor, render_trellis_opt_in_hint,
};
use crate::server::{self, ServerConfig};
use crate::update;
use crate::upgrade;
use crate::user_config;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Severity {
    Ok,
    Warn,
    Fail,
}

struct CheckRow {
    sev: Severity,
    label: &'static str,
    detail: String,
    hint: Option<String>,
}

impl CheckRow {
    fn ok(label: &'static str, detail: impl Into<String>) -> Self {
        Self {
            sev: Severity::Ok,
            label,
            detail: detail.into(),
            hint: None,
        }
    }

    fn warn(label: &'static str, detail: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            sev: Severity::Warn,
            label,
            detail: detail.into(),
            hint: Some(hint.into()),
        }
    }

    fn fail(label: &'static str, detail: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            sev: Severity::Fail,
            label,
            detail: detail.into(),
            hint: Some(hint.into()),
        }
    }
}

/// Runs all Apple Silicon pre-flight diagnostics and prints a crisp report.
pub fn cmd_doctor(cfg: &ServerConfig) -> Result<(), String> {
    let rows = vec![
        check_oxil_version(),
        check_chip(),
        check_ram(),
        check_macos(),
        check_server_bin(),
        check_libmlx(),
        check_checkpoints(cfg),
        check_ffmpeg(),
        check_server_port(cfg),
        check_proxy(),
        check_disk_and_cache(cfg),
    ];

    println!("oxil doctor\n");
    let mut warns = 0usize;
    let mut fails = 0usize;
    for r in &rows {
        let tag = match r.sev {
            Severity::Ok => "[OK]  ",
            Severity::Warn => {
                warns += 1;
                "[WARN]"
            }
            Severity::Fail => {
                fails += 1;
                "[FAIL]"
            }
        };
        println!("  {tag} {:<14} {}", r.label, r.detail);
        if let Some(h) = &r.hint {
            println!("         {:14} -> {h}", "");
        }
    }

    println!();
    if let Some(bytes) = unified_ram_bytes() {
        let gib = bytes / (1024 * 1024 * 1024);
        let chip =
            sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".to_owned());
        print!("{}", render_memory_advisor(gib, &chip));
        if let Some(opt_in) = render_trellis_opt_in_hint(gib) {
            println!("{opt_in}");
        }
        println!(
            "Configure interactively: `oxil setup` | PLE: `oxil config set ple_offload auto|ram|mmap` | DFlash2-only (-0.5..1.6 GiB): `oxil config set no_mtp true`\n"
        );
    }

    if fails > 0 {
        println!("Summary: {fails} failing check(s), {warns} warning(s).");
        Err("oxil doctor found failing prerequisites".to_owned())
    } else if warns > 0 {
        println!("Summary: ready with {warns} optional warning(s).");
        Ok(())
    } else {
        println!("Summary: all checks passed. Your Mac is ready for oxil.");
        Ok(())
    }
}

fn check_oxil_version() -> CheckRow {
    let method = upgrade::current_install_method();
    let saved = user_config::load();
    let updates_note = update::update_check_state(&saved).doctor_label();
    CheckRow::ok(
        "OXIL",
        format!(
            "v{} | {} | updates: {updates_note}",
            update::CURRENT_VERSION,
            method.label()
        ),
    )
}

fn check_chip() -> CheckRow {
    let arch = std::env::consts::ARCH;
    let chip = sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "unknown".to_owned());
    let model = sysctl_string("hw.model").unwrap_or_default();
    let label = if model.is_empty() {
        chip.clone()
    } else {
        format!("{chip} ({model})")
    };
    if arch == "aarch64" && cfg!(target_os = "macos") {
        CheckRow::ok("Hardware", label)
    } else {
        CheckRow::fail(
            "Hardware",
            format!("{arch} / {} ({label})", std::env::consts::OS),
            "oxil requires macOS on Apple Silicon (M1/M2/M3/M4/M5/M6+)",
        )
    }
}

fn check_ram() -> CheckRow {
    let Some(bytes) = unified_ram_bytes() else {
        return CheckRow::warn(
            "Unified RAM",
            "could not read sysctl hw.memsize",
            "verify your Mac's unified memory (8+ GB: Qwen3-4B · 24+ GB: Glimmer 1.5/Qwen4 · 48+ GB: Mistral 5 95B)",
        );
    };
    let gib = bytes / (1024 * 1024 * 1024);
    match HardwareTier::from_ram_gib(gib) {
        HardwareTier::Studio => CheckRow::ok(
            "Unified RAM",
            format!(
                "{gib} GB (96+ GB Studio: Mistral 5 native MXFP4+ViT 59 GiB or 8-bit Swift-Qwen4 full RAM + 500K-1M ctx)"
            ),
        ),
        HardwareTier::Full => CheckRow::ok(
            "Unified RAM",
            format!(
                "{gib} GB (64 GB sweet spot: Mistral 5 Q3 44.2 GiB, Swift-Qwen4 4-bit full RAM, or 6/8-bit PLE mmap)"
            ),
        ),
        HardwareTier::High => CheckRow::ok(
            "Unified RAM",
            format!(
                "{gib} GB (fits Mistral 5 95B Q2.5-FITQ 34.9 GiB or 4/6-bit Swift-Qwen4 via PLE mmap, 0 swap)"
            ),
        ),
        HardwareTier::Balanced => CheckRow::ok(
            "Unified RAM",
            format!(
                "{gib} GB (fits Swift-Qwen4 4-bit via auto PLE mmap ~21.3 GiB or Muse Glimmer 1.5 30B 13.6 GiB)"
            ),
        ),
        HardwareTier::Compact => CheckRow::ok(
            "Unified RAM",
            format!(
                "{gib} GB (fits Muse Glimmer 1.5 30B 13.6 GiB + DFlash2 or Qwen4 oQ2.5e via auto PLE mmap ~14.5 GiB)"
            ),
        ),
        HardwareTier::Limited => CheckRow::ok(
            "Unified RAM",
            format!(
                "{gib} GB (8-18 GB Universal Direct Metal 4: Qwen3-4B 2.78 GiB @ 71-73 tok/s + Cohere ASR 912 MB)"
            ),
        ),
    }
}

fn check_macos() -> CheckRow {
    let Some(ver) = macos_version() else {
        return CheckRow::warn("macOS", "unknown version", "macOS 14+ required");
    };
    let major = ver
        .split('.')
        .next()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    if major >= 14 {
        CheckRow::ok("macOS", format!("{ver} (>= 14 required)"))
    } else {
        CheckRow::warn("macOS", format!("{ver} (< 14)"), "upgrade to macOS 14+")
    }
}

fn check_server_bin() -> CheckRow {
    match find_server_bin() {
        Ok(p) => CheckRow::ok("oxil-server", p.display().to_string()),
        Err(_) => CheckRow::fail(
            "oxil-server",
            "binary not found next to oxil or in PATH",
            "run `make install` from the oxil repository",
        ),
    }
}

/// Parsed result from invoking `oxil-server --check-mlx`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MlxProbeResult {
    /// Runtime `libmlx.dylib` matches compile-time headers.
    Ok { runtime: String, compiled: String },
    /// Runtime `libmlx.dylib` is a newer patch in the same `major.minor` series.
    Warn {
        runtime: String,
        compiled: String,
        hint: String,
    },
    /// Runtime `libmlx.dylib` is ABI-incompatible with `oxil-server`.
    Incompatible {
        runtime: String,
        compiled: String,
        hint: String,
    },
    /// Dynamic linker (`dyld`) failed before `main()` (e.g. missing `libmlx` symbol).
    DyldLinkError(String),
    /// Server binary does not support `--check-mlx` (older release) or returned unknown status.
    Unsupported,
}

/// Probes `oxil-server --check-mlx` to detect `libmlx` C++ ABI mismatches before startup.
pub(crate) fn probe_server_mlx_abi(server_bin: &Path) -> MlxProbeResult {
    let Ok(out) = Command::new(server_bin).arg("--check-mlx").output() else {
        return MlxProbeResult::Unsupported;
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    parse_mlx_check_output(&stdout, &stderr, out.status.success())
}

/// Parses a `libmlx` version string (`"0.32.5"`, `"0.32.4.dev20261201+abc"`, `"v0.32.4-rc1"`)
/// into `(major, minor, patch)`, matching `oxil_backend::MlxVersion::parse`.
pub(crate) fn parse_mlx_version_triple(raw: &str) -> Option<(u32, u32, u32)> {
    let trimmed = raw.trim();
    let cleaned = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let mut parts = cleaned.split('.');
    let major = parse_u32_digits(parts.next()?)?;
    let minor = parse_u32_digits(parts.next()?)?;
    let patch_raw = parts.next()?;
    let patch_len = patch_raw.bytes().take_while(u8::is_ascii_digit).count();
    let (patch_digits, tail) = patch_raw.split_at(patch_len);
    if !tail.is_empty() && !tail.starts_with('-') && !tail.starts_with('+') {
        return None;
    }
    let patch = parse_u32_digits(patch_digits)?;
    Some((major, minor, patch))
}

fn parse_u32_digits(part: &str) -> Option<u32> {
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    part.parse::<u32>().ok()
}

/// Returns `true` when `runtime` `libmlx` version is strictly older than `compiled`.
pub(crate) fn is_mlx_older(runtime: &str, compiled: &str) -> bool {
    matches!(
        (
            parse_mlx_version_triple(runtime),
            parse_mlx_version_triple(compiled)
        ),
        (Some(rt), Some(cp)) if rt < cp
    )
}

/// Pure parser for `oxil-server --check-mlx` output (unit-testable without spawning binaries).
pub(crate) fn parse_mlx_check_output(stdout: &str, stderr: &str, success: bool) -> MlxProbeResult {
    if let Some(line) = stdout.lines().find(|l| l.starts_with("status=")) {
        let (head, hint) = match line.split_once(" hint=") {
            Some((h, rest)) => (h, rest.trim().to_owned()),
            None => (line, String::new()),
        };
        let mut status = "";
        let mut runtime = "";
        let mut compiled = "";
        for token in head.split_whitespace() {
            if let Some(v) = token.strip_prefix("status=") {
                status = v;
            } else if let Some(v) = token.strip_prefix("runtime=") {
                runtime = v;
            } else if let Some(v) = token.strip_prefix("compiled=") {
                compiled = v;
            }
        }
        let has_versions = !runtime.is_empty() && !compiled.is_empty();
        return match status {
            "ok" if success && has_versions => MlxProbeResult::Ok {
                runtime: runtime.to_owned(),
                compiled: compiled.to_owned(),
            },
            "warn" if success && has_versions => MlxProbeResult::Warn {
                runtime: runtime.to_owned(),
                compiled: compiled.to_owned(),
                hint: if hint.is_empty() {
                    "if Metal warmup fails, run `oxil upgrade`".to_owned()
                } else {
                    hint
                },
            },
            "incompatible" if has_versions => MlxProbeResult::Incompatible {
                runtime: runtime.to_owned(),
                compiled: compiled.to_owned(),
                hint: if hint.is_empty() {
                    "run `brew update && brew upgrade mlx`".to_owned()
                } else {
                    hint
                },
            },
            _ => MlxProbeResult::Unsupported,
        };
    }

    if !success
        && (stderr.contains("dyld")
            || stderr.contains("Library not loaded")
            || stderr.contains("Symbol not found"))
    {
        let first = stderr
            .lines()
            .find(|l| {
                l.contains("Symbol not found")
                    || l.contains("Library not loaded")
                    || l.contains("dyld")
            })
            .unwrap_or("dyld link error")
            .trim()
            .to_owned();
        return MlxProbeResult::DyldLinkError(first);
    }

    MlxProbeResult::Unsupported
}

fn check_libmlx() -> CheckRow {
    let mut lib_label = find_libmlx_dylib().map(|p| p.display().to_string());
    let mut linked_unverified: Option<String> = None;
    let server_bin = find_server_bin().ok();

    if lib_label.is_none()
        && let Some(bin) = &server_bin
        && let Ok(out) = system_cmd("/usr/bin/otool", "otool")
            .args(["-L", &bin.display().to_string()])
            .output()
        && out.status.success()
    {
        let stdout = String::from_utf8_lossy(&out.stdout);
        if let Some(line) = stdout.lines().find(|l| l.contains("libmlx")) {
            let linked = line
                .split_whitespace()
                .next()
                .unwrap_or("libmlx")
                .to_owned();
            if Path::new(&linked).is_file() {
                lib_label = Some(linked);
            } else {
                linked_unverified = Some(linked);
            }
        }
    }

    let display_label = lib_label
        .as_deref()
        .or(linked_unverified.as_deref())
        .unwrap_or("libmlx.dylib");

    if let Some(bin) = &server_bin {
        match probe_server_mlx_abi(bin) {
            MlxProbeResult::Ok { runtime, .. } => {
                return CheckRow::ok(
                    "libmlx",
                    format!("{display_label} (v{runtime}, matches oxil-server)"),
                );
            }
            MlxProbeResult::Warn {
                runtime,
                compiled,
                hint,
            } => {
                return CheckRow::warn(
                    "libmlx",
                    format!(
                        "{display_label} (runtime v{runtime} > oxil-server compiled v{compiled})"
                    ),
                    hint,
                );
            }
            MlxProbeResult::Incompatible {
                runtime,
                compiled,
                hint,
            } => {
                return CheckRow::fail(
                    "libmlx",
                    format!(
                        "{display_label} (runtime v{runtime} incompatible with oxil-server compiled v{compiled})"
                    ),
                    hint,
                );
            }
            MlxProbeResult::DyldLinkError(detail) => {
                let hint = if detail.contains("Library not loaded") {
                    "install with `brew install mlx` (or verify `MLX_DIR`)"
                } else {
                    "run `brew update && brew upgrade mlx` (or `oxil upgrade`)"
                };
                return CheckRow::fail("libmlx", format!("{display_label} ({detail})"), hint);
            }
            MlxProbeResult::Unsupported => {}
        }
    }

    if let Some(label) = lib_label {
        return CheckRow::ok("libmlx", label);
    }
    if let Some(linked) = linked_unverified {
        return CheckRow::warn(
            "libmlx",
            format!("linked via {linked} (not found in standard Homebrew paths)"),
            "verify `brew install mlx` or set `MLX_DIR` if oxil-server fails to start",
        );
    }
    CheckRow::fail(
        "libmlx",
        "libmlx.dylib not found",
        "install with `brew install mlx`",
    )
}

fn find_libmlx_dylib() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(dir) = std::env::var("MLX_DIR")
        && !dir.is_empty()
    {
        let d = PathBuf::from(dir);
        candidates.push(d.join("lib").join("libmlx.dylib"));
        candidates.push(d.join("libmlx.dylib"));
    }
    for prefix in [
        "/opt/homebrew/opt/mlx/lib/libmlx.dylib",
        "/usr/local/opt/mlx/lib/libmlx.dylib",
        "/opt/homebrew/lib/libmlx.dylib",
        "/opt/homebrew/opt/omlx/libexec/lib/python3.11/site-packages/mlx/lib/libmlx.dylib",
        "/opt/homebrew/opt/omlx/libexec/lib/python3.12/site-packages/mlx/lib/libmlx.dylib",
    ] {
        candidates.push(PathBuf::from(prefix));
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn check_checkpoints(cfg: &ServerConfig) -> CheckRow {
    let qwen_models = list_qwen4_checkpoints();
    let m5_models = list_mistral5_checkpoints();
    let univ_models = list_universal_checkpoints();
    let dflash_models = list_dflash_checkpoints();
    let pinned_norm = match &cfg.model_dir {
        Some(raw_pinned) => match normalize_checkpoint_path(raw_pinned) {
            Ok(norm) => Some(norm),
            Err(msg) => {
                return CheckRow::fail(
                    "Checkpoints",
                    msg,
                    "pass a valid Qwen4, Mistral 5, or Universal (Muse Glimmer / Qwen3 / Llama / Gemma) checkpoint folder",
                );
            }
        },
        None => None,
    };
    let known_pinned = pinned_norm.as_deref().is_some_and(|pn| {
        qwen_models
            .iter()
            .chain(m5_models.iter())
            .chain(univ_models.iter())
            .any(|p| same_path(Some(p.as_path()), Some(pn)))
    });
    let total = qwen_models.len()
        + m5_models.len()
        + univ_models.len()
        + usize::from(pinned_norm.is_some() && !known_pinned);
    if total == 0 {
        return CheckRow::fail(
            "Checkpoints",
            "no Qwen4, Mistral 5, or Universal checkpoint found in ~/models or ~/.lmstudio/models",
            "run `oxil setup` or `oxil models pull swift-qwen4` / `mistral5-q2.5` / `glimmer-1.5` / `qwen3-4b`",
        );
    }
    let active_dir = pinned_norm
        .as_deref()
        .or_else(|| qwen_models.first().map(PathBuf::as_path))
        .or_else(|| m5_models.first().map(PathBuf::as_path))
        .or_else(|| univ_models.first().map(PathBuf::as_path));
    let active_name = active_dir
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let dflash_present = cfg.dflash_dir.is_some() || !dflash_models.is_empty();
    let ram_gib = unified_ram_bytes().map(|b| b / (1024 * 1024 * 1024));
    let ple_mode = cfg.ple_offload.trim();

    if let Some(dir) = active_dir {
        let probe = inspect_checkpoint_dir(dir);
        if probe.format.is_mistral5() {
            let mtp_note = if cfg.no_mtp {
                "MTP disabled (L=1)"
            } else if probe.has_mtp {
                "MTP depth=3 ready"
            } else {
                "no MTP"
            };
            let detail = format!(
                "{total} model(s) (active: {active_name} [{}]) | Direct Metal 4 · {mtp_note}",
                probe.format.badge()
            );
            return CheckRow::ok("Checkpoints", detail);
        }
        if probe.format == CheckpointFormat::UniversalAffine {
            let has_glimmer_df = active_name.to_ascii_lowercase().contains("glimmer")
                && (cfg.dflash_dir.is_some()
                    || dflash_models
                        .iter()
                        .any(|p| p.to_string_lossy().to_ascii_lowercase().contains("glimmer")));
            let spec_tag = if cfg.no_dflash {
                "DFlash2 disabled · B=1..32 batching"
            } else if has_glimmer_df {
                "DFlash2 ready · B=1..32 batching"
            } else {
                "B=1..32 batching"
            };
            let detail = format!(
                "{total} model(s) (active: {active_name} [{}]) | Universal Direct Metal 4 · zero libmlx · {spec_tag}",
                probe.format.badge()
            );
            return CheckRow::ok("Checkpoints", detail);
        }
        let spec_note = format_speculative_notes(cfg.no_dflash, dflash_present, cfg.no_mtp);
        let model_bits = probe.bits_label.as_deref().and_then(parse_bits_label);
        let effective_mmap = ple_mode.eq_ignore_ascii_case("mmap")
            || (ple_mode.eq_ignore_ascii_case("auto")
                && ram_gib.is_some_and(|g| {
                    g <= PLE_AUTO_MMAP_THRESHOLD_GIB
                        || (g <= PLE_AUTO_MMAP_HIGH_PRECISION_RAM_GIB
                            && matches!(model_bits, Some(b) if b >= 6))
                }));
        let base_detail = format!(
            "{total} model(s) (active: {active_name} [{}]) | {spec_note}",
            probe.format.badge()
        );
        match probe.format {
            CheckpointFormat::OqhV1Unsupported => {
                return CheckRow::fail(
                    "Checkpoints",
                    base_detail,
                    "legacy oQh v1 is unsupported; pull an oQh v2 preset (`oxil models pull qwen4-oq3h` or `qwen4-oq2.5h`)",
                );
            }
            CheckpointFormat::FitqAmbiguous(count) => {
                return CheckRow::fail(
                    "Checkpoints",
                    format!("{base_detail} ({count} .fitq files in folder)"),
                    "keep exactly one .fitq file per model directory",
                );
            }
            CheckpointFormat::FitqUnsupported => {
                return CheckRow::fail(
                    "Checkpoints",
                    base_detail,
                    "invalid or unsupported .fitq container version (FITQ v1.0 required)",
                );
            }
            CheckpointFormat::StandardAffine
            | CheckpointFormat::OqhV2
            | CheckpointFormat::FitqV1
            | CheckpointFormat::Mistral5Mxfp4
            | CheckpointFormat::Mistral5Q3Mixed
            | CheckpointFormat::Mistral5Fitq
            | CheckpointFormat::UniversalAffine => {}
        }
        if probe.has_unquantized_ple {
            let hint = "unquantized ~41 GB BF16 PLE table (`-ngram-mtp`) cannot use PLE mmap; switch to `swift-qwen4` / `qwen4-oq3h` / `qwen4-oq2.5h` or pass `ple_offload ram` on 96+ GB Macs";
            return if effective_mmap {
                CheckRow::fail("Checkpoints", base_detail, hint)
            } else {
                CheckRow::warn("Checkpoints", base_detail, hint)
            };
        }
        return CheckRow::ok("Checkpoints", base_detail);
    }
    let spec_note = format_speculative_notes(cfg.no_dflash, dflash_present, cfg.no_mtp);
    CheckRow::ok(
        "Checkpoints",
        format!("{total} model(s) (active: {active_name}) | {spec_note}"),
    )
}

pub(crate) fn format_speculative_notes(
    no_dflash: bool,
    dflash_present: bool,
    no_mtp: bool,
) -> String {
    let dflash_active = !no_dflash && dflash_present;
    let dflash_note = if no_dflash {
        "DFlash2 disabled"
    } else if dflash_present {
        "DFlash2 ready"
    } else {
        "no DFlash2 (optional: `oxil models pull dflash2`)"
    };
    let mtp_note = if !no_mtp {
        ""
    } else if dflash_active {
        " | MTP disabled (DFlash2-only)"
    } else {
        " | MTP disabled (L=1, no speculative decoding)"
    };
    format!("{dflash_note}{mtp_note}")
}

fn check_ffmpeg() -> CheckRow {
    if let Some(p) = find_in_path("ffmpeg") {
        CheckRow::ok("ffmpeg", format!("{} (video_url enabled)", p.display()))
    } else {
        CheckRow::warn(
            "ffmpeg",
            "not installed (only needed for video_url inputs)",
            "optional: `brew install ffmpeg`",
        )
    }
}

fn check_server_port(cfg: &ServerConfig) -> CheckRow {
    if let Ok(h) = client::get_health(&cfg.host, cfg.port) {
        let model = h.loaded_model.as_deref().unwrap_or("none");
        let kv = h.kv_mode.as_deref().unwrap_or("-");
        let ple = h.ple_offload.as_deref().unwrap_or("-");
        let ram = format_bytes(h.phys_footprint_bytes);
        let mapped = if h.mapped_weight_bytes > 0 {
            format!(" + {} mmap", format_bytes(h.mapped_weight_bytes))
        } else {
            String::new()
        };
        let pres = h.memory_pressure.as_deref().unwrap_or("Normal");
        let backend = h
            .decode_backend
            .as_deref()
            .map_or_else(String::new, |b| format!(" | backend={b}"));
        let detail = format!(
            "running at {} | model={model}{backend} | kv={kv} | ple={ple} | ram={ram}{mapped} ({pres})",
            cfg.base_url()
        );
        if let Some(msg) =
            update::server_version_mismatch(h.version.as_deref(), update::CURRENT_VERSION)
        {
            return CheckRow::warn("Server", detail, msg);
        }
        if !pres.eq_ignore_ascii_case("ok") && !pres.eq_ignore_ascii_case("normal") {
            return CheckRow::warn(
                "Server",
                detail,
                "macOS memory pressure is elevated — close heavy apps or switch to a smaller quant",
            );
        }
        return CheckRow::ok("Server", detail);
    }
    if let Some(pid) = server::running_pid(cfg) {
        return CheckRow::fail(
            "Server",
            format!(
                "port {} is busy (PID {pid}, not answering /health)",
                cfg.port
            ),
            format!("stop PID {pid} or run `oxil --port {} start`", cfg.port + 1),
        );
    }
    CheckRow::ok(
        "Server",
        format!(
            "port {} free (start with `oxil start` or `oxil launch <tool>`)",
            cfg.port
        ),
    )
}

fn check_proxy() -> CheckRow {
    let proxy = ["HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"]
        .into_iter()
        .find_map(|k| std::env::var(k).ok().filter(|v| !v.is_empty()));
    let Some(proxy_val) = proxy else {
        return CheckRow::ok("Loopback", "no HTTP_PROXY interfering with 127.0.0.1");
    };
    let no_proxy = std::env::var("NO_PROXY")
        .or_else(|_| std::env::var("no_proxy"))
        .unwrap_or_default();
    if no_proxy.contains("127.0.0.1") && no_proxy.contains("localhost") {
        CheckRow::ok(
            "Loopback",
            "HTTP_PROXY set, NO_PROXY bypasses 127.0.0.1 & localhost",
        )
    } else {
        CheckRow::warn(
            "Loopback",
            format!("HTTP_PROXY={proxy_val} without 127.0.0.1 in NO_PROXY"),
            "`oxil launch` handles this automatically; for raw curl export NO_PROXY=127.0.0.1,localhost",
        )
    }
}

fn check_disk_and_cache(cfg: &ServerConfig) -> CheckRow {
    let sum = cache::inspect_cache(&cfg.cache_dir);
    let probe = if cfg.cache_dir.exists() {
        cfg.cache_dir.as_path()
    } else {
        cfg.cache_dir.parent().unwrap_or_else(|| Path::new("/"))
    };
    let free = free_disk_bytes(probe);
    let detail = match free {
        Some(f) => format!(
            "{} free on disk | HYPIC cache {} / {} GiB cap",
            format_bytes(f),
            format_bytes(sum.cache_bytes),
            cfg.ssd_max_gb
        ),
        None => format!(
            "HYPIC cache {} / {} GiB cap",
            format_bytes(sum.cache_bytes),
            cfg.ssd_max_gb
        ),
    };
    if let Some(f) = free
        && f < 5 * 1024 * 1024 * 1024
    {
        return CheckRow::warn(
            "NVMe / Disk",
            detail,
            "less than 5 GB free; run `oxil cache clear` or lower `ssd_max_gb`",
        );
    }
    CheckRow::ok("NVMe / Disk", detail)
}

fn free_disk_bytes(path: &Path) -> Option<u64> {
    let out = system_cmd("/bin/df", "df")
        .args(["-k", &path.display().to_string()])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().nth(1)?;
    let avail_kib = line.split_whitespace().nth(3)?.parse::<u64>().ok()?;
    Some(avail_kib.saturating_mul(1024))
}
