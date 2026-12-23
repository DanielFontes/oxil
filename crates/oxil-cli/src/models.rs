//! Local MLX checkpoint discovery, switching, and download (`oxil models [list|use|pull]`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::checkpoint_info::{CheckpointProbe, inspect_checkpoint_dir};
use crate::client;
use crate::configs;
use crate::discover::{
    dir_size_bytes, expand_tilde, find_in_path, format_bytes, home_dir, is_dflash_dir,
    is_mistral5_dir, list_dflash_checkpoints, list_mistral5_checkpoints, list_qwen4_checkpoints,
    list_universal_checkpoints, normalize_checkpoint_path, resolve_dflash_dir, resolve_model_dir,
    same_path, unified_ram_bytes,
};
use crate::server::{self, ServerConfig};
use crate::user_config;

/// Column width wide enough for every [`crate::checkpoint_info::CheckpointFormat::badge`] variant.
const FORMAT_COL_WIDTH: usize = 20;

/// Inspected metadata for a local MLX / FITQ checkpoint directory.
#[derive(Debug, Clone)]
struct CheckpointMeta {
    name: String,
    path: PathBuf,
    is_dflash: bool,
    size_bytes: u64,
    probe: CheckpointProbe,
}

/// Lists all discovered `Qwen4`, `Mistral 5`, and `DFlash2` checkpoints on this Mac.
pub fn cmd_list(cfg: &ServerConfig) {
    let pinned_is_m5 = cfg
        .model_dir
        .as_deref()
        .is_some_and(|p| normalize_checkpoint_path(p).is_ok_and(|n| is_mistral5_dir(&n)));
    let base_paths = collect_with_pinned(
        list_qwen4_checkpoints(),
        (!pinned_is_m5).then_some(cfg.model_dir.as_ref()).flatten(),
    );
    let m5_paths = collect_with_pinned(
        list_mistral5_checkpoints(),
        pinned_is_m5.then_some(cfg.model_dir.as_ref()).flatten(),
    );
    let univ_paths = list_universal_checkpoints();
    let draft_paths = collect_with_pinned(list_dflash_checkpoints(), cfg.dflash_dir.as_ref());
    let live_model = client::get_health(&cfg.host, cfg.port)
        .ok()
        .and_then(|h| h.loaded_model);
    let active_base = resolve_model_dir(cfg).ok();
    let active_draft = if cfg.no_dflash {
        None
    } else {
        resolve_dflash_dir(cfg)
    };

    println!("oxil models\n\n  Base models (Qwen4 MLX / FITQ):");
    if base_paths.is_empty() {
        println!("    (none found — run `oxil setup` or `oxil models pull swift-qwen4`)");
    } else {
        println!(
            "    {:<2} {:<38} {:<10} {:<w$} {:<18} PATH",
            "",
            "NAME",
            "SIZE",
            "FORMAT",
            "CAPS",
            w = FORMAT_COL_WIDTH
        );
        for p in &base_paths {
            let meta = inspect_checkpoint(p, false);
            let active = live_model.as_deref() == Some(meta.name.as_str())
                || (live_model.is_none() && same_path(active_base.as_deref(), Some(p.as_path())));
            print_row(&meta, active);
        }
    }

    println!("\n  Base models (Mistral 5 Direct Metal 4):");
    if m5_paths.is_empty() {
        println!(
            "    (none found — 32 GB: `oxil models pull mistral5-lite` | 48 GB: `mistral5-q2.5` | 64 GB: `mistral5-q3` | 96+ GB: `mistral5-native`)"
        );
    } else {
        println!(
            "    {:<2} {:<38} {:<10} {:<w$} {:<18} PATH",
            "",
            "NAME",
            "SIZE",
            "FORMAT",
            "CAPS",
            w = FORMAT_COL_WIDTH
        );
        for p in &m5_paths {
            let meta = inspect_checkpoint(p, false);
            let active = live_model.as_deref() == Some(meta.name.as_str())
                || (live_model.is_none() && same_path(active_base.as_deref(), Some(p.as_path())));
            print_row(&meta, active);
        }
    }

    println!("\n  Base models (Universal Metal 4 — Muse Glimmer / Llama / Qwen3 / Gemma3):");
    if univ_paths.is_empty() {
        println!(
            "    (none found — 32+ GB: `oxil models pull glimmer-1.5`, 8-18 GB: `oxil models pull qwen3-4b`)"
        );
    } else {
        println!(
            "    {:<2} {:<38} {:<10} {:<w$} {:<18} PATH",
            "",
            "NAME",
            "SIZE",
            "FORMAT",
            "CAPS",
            w = FORMAT_COL_WIDTH
        );
        for p in &univ_paths {
            let meta = inspect_checkpoint(p, false);
            let active = live_model.as_deref() == Some(meta.name.as_str())
                || (live_model.is_none() && same_path(active_base.as_deref(), Some(p.as_path())));
            print_row(&meta, active);
        }
    }

    println!("\n  Draft models (DFlash2 for Qwen4 & Muse Glimmer):");
    if draft_paths.is_empty() {
        println!(
            "    (none found — optional ~2x decode: `oxil models pull dflash2` or `glimmer-dflash2`)"
        );
    } else {
        for p in &draft_paths {
            let meta = inspect_checkpoint(p, true);
            print_row(&meta, same_path(active_draft.as_deref(), Some(p.as_path())));
        }
    }

    println!("\n  Multimodal add-ons (Direct Metal 4, 0 MiB idle):");
    if let Some(vdir) = find_local_m5_vision(None) {
        println!(
            "    Vision (Mistral 5 FP8, 1.61 GB)  : installed ({})",
            compact_home(&vdir)
        );
    } else {
        println!(
            "    Vision (Mistral 5 FP8, 1.61 GB)  : not installed — `oxil models pull mistral5-vision`"
        );
    }
    if let Some(adir) = find_local_cohere_asr(None) {
        println!(
            "    Audio  (Transcribe Nano, 870 MB) : installed ({})",
            compact_home(&adir)
        );
    } else {
        println!(
            "    Audio  (Transcribe Nano, 870 MB) : not installed — `oxil models pull transcribe-nano`"
        );
    }

    println!(
        "\nSwitch: `oxil models use <name>` | Qwen4: `swift-qwen4|qwen4-oq3e|qwen4-oq2.5e|swift-qwen4-6bit|swift-qwen4-8bit|dflash2`"
    );
    println!(
        "Mistral 5 (95B, Metal 4 + MTP-d3): `mistral5-lite` (26 GB, 32+ GB Macs, auto-bundles Vision + Audio) | `mistral5-q2.5` (48 GB) | `mistral5-q3` (64 GB) | `mistral5-native` (96+ GB)"
    );
    println!(
        "Universal Metal 4: `glimmer-1.5` (Meta Muse Glimmer 1.5 30B + DFlash2, 24+ GB) | `qwen3-4b` (2.8 GiB, 8+ GB) | `glimmer-dflash2`"
    );
    println!(
        "Opt-in trellis (oQh v2 / FITQ v1.0): `oxil models pull qwen4-oq3h|qwen4-oq2.5h|qwen4-oq4h|qwen4-fitq-4bpw`"
    );
}

fn print_row(meta: &CheckpointMeta, active: bool) {
    let mark = if active { "*" } else { " " };
    let fmt_badge = if meta.is_dflash {
        "dflash2"
    } else {
        meta.probe.format.badge()
    };
    let warn_suffix = if !meta.is_dflash && meta.probe.has_unquantized_ple {
        " [WARN: 41 GB BF16 PLE]"
    } else {
        ""
    };
    println!(
        "    {mark:<2} {:<38} {:<10} {:<w$} {:<18} {}{warn_suffix}",
        meta.name,
        format_bytes(meta.size_bytes),
        fmt_badge,
        format_caps(meta),
        compact_home(&meta.path),
        w = FORMAT_COL_WIDTH
    );
}

/// Persists a chosen model or `DFlash2` drafter in `config.json`, optionally restarting the server.
pub fn cmd_use(cfg: &ServerConfig, query: &str, no_restart: bool) -> Result<(), String> {
    let target = resolve_model_query(cfg, query)?;
    let is_draft = is_dflash_dir(&target);
    let mut saved = user_config::load();
    let display_path = target.display().to_string();
    if is_draft {
        saved.dflash_dir = Some(display_path.clone());
        saved.no_dflash = Some(false);
    } else {
        saved.model_dir = Some(display_path.clone());
    }
    user_config::save(&saved)?;

    let role = if is_draft { "dflash_dir" } else { "model_dir" };
    println!(
        "Selected {role} = {display_path} (saved to {}).",
        user_config::config_path().display()
    );

    if no_restart {
        println!("Skipped restart (--no-restart). Run `oxil restart` when ready.");
        return Ok(());
    }
    if server::running_pid(cfg).is_some() {
        let was_opencode_linked =
            configs::inspect_opencode(&cfg.base_url(), None).0 != "not connected";
        server::cmd_stop(cfg);
        let reloaded = reload_config_for_use(cfg, is_draft);
        server::cmd_start(&reloaded, &[], false)?;
        if was_opencode_linked
            && let Ok(ep) = client::resolve_endpoint(&reloaded.host, reloaded.port)
        {
            let _ = configs::setup_opencode(&ep);
            println!("Synced OpenCode / OpenWork config to oxil/{}.", ep.model_id);
        }
    } else {
        println!("Server is stopped. Start it with `oxil start` or `oxil launch <tool>`.");
    }
    Ok(())
}

/// Companion `DFlash2` drafter specification auto-bundled for matching base models.
pub(crate) fn companion_dflash_spec(
    repo: &str,
    folder: &str,
) -> Option<(&'static str, &'static str, &'static str, u64, &'static str)> {
    let rl = repo.to_ascii_lowercase();
    let fl = folder.to_ascii_lowercase();
    if rl.contains("dflash") || fl.contains("dflash") {
        return None;
    }
    if rl.contains("qwen4-35b")
        || rl.contains("qwen4_35b")
        || fl.contains("qwen4-35b")
        || fl.contains("qwen4_35b")
    {
        return Some((
            "dflash2",
            "RadixArk/Qwen4-35B-A3B-Dflash2",
            "Qwen4-35B-A3B-Dflash2",
            24,
            "~790 MB",
        ));
    }
    if rl.contains("muse-glimmer-1.5")
        || rl.contains("muse_glimmer_1.5")
        || fl.contains("muse-glimmer-1.5")
    {
        return Some((
            "glimmer-dflash2",
            "kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
            "Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
            32,
            "~1.6 GB",
        ));
    }
    None
}

/// Returns `true` when `oxil models pull` should auto-bundle a companion `DFlash2` drafter
/// alongside a base model so users get full speculative decode out of the box.
pub(crate) fn should_bundle_dflash(
    repo: &str,
    folder: &str,
    no_dflash: bool,
    ram_gib: Option<u64>,
    has_local_dflash: bool,
) -> bool {
    if no_dflash || has_local_dflash {
        return false;
    }
    let Some((_, _, _, min_ram, _)) = companion_dflash_spec(repo, folder) else {
        return false;
    };
    !ram_gib.is_some_and(|g| g > 0 && g < min_ram)
}

/// Options controlling `oxil models pull` destination and companion auto-bundling.
#[derive(Debug, Clone, Copy, Default)]
#[allow(clippy::struct_excessive_bools)]
pub struct PullOpts<'a> {
    /// Optional explicit destination directory override.
    pub dir: Option<&'a Path>,
    /// Print resolved repos and commands without downloading.
    pub dry_run: bool,
    /// Download without activating the model in `~/.config/oxil/config.json`.
    pub no_use: bool,
    /// Skip auto-bundling companion `DFlash2` drafter (`Qwen4` / `Glimmer`).
    pub no_dflash: bool,
    /// Skip auto-bundling `Mistral5-Vision-FP8` (`1.61 GB` lazy, `0 MiB` idle).
    pub no_vision: bool,
    /// Skip auto-bundling `Cohere Transcribe 2.0 Nano` (`870 MB` lazy, `0 MiB` idle).
    pub no_audio: bool,
}

fn is_mistral5_base_repo(repo: &str, folder: &str) -> bool {
    let rl = repo.to_ascii_lowercase();
    let fl = folder.to_ascii_lowercase();
    if rl.contains("vision")
        || fl.contains("vision")
        || rl.contains("transcribe")
        || fl.contains("transcribe")
        || rl.contains("dflash")
        || fl.contains("dflash")
    {
        return false;
    }
    rl.contains("mistral-5")
        || rl.contains("mistral5")
        || rl.contains("nemochonk")
        || fl.contains("mistral-5")
        || fl.contains("mistral5")
        || fl.contains("nemochonk")
}

fn is_mistral5_native_vision_repo(repo: &str, folder: &str) -> bool {
    let rl = repo.to_ascii_lowercase();
    let fl = folder.to_ascii_lowercase();
    rl.starts_with("mistralai/")
        || (rl.contains("nemochonk") && rl.contains("preview"))
        || (fl.contains("nemochonk") && fl.contains("preview"))
}

/// Returns `true` when `oxil models pull` should auto-bundle `Mistral5-Vision-FP8` (`1.61 GB` lazy)
/// alongside a compressed Mistral 5 pack (`mistral5-lite`, `mistral5-q2.5`, `mistral5-q3`).
pub(crate) fn should_bundle_m5_vision(
    repo: &str,
    folder: &str,
    no_vision: bool,
    has_local_vision: bool,
) -> bool {
    !no_vision
        && !has_local_vision
        && is_mistral5_base_repo(repo, folder)
        && !is_mistral5_native_vision_repo(repo, folder)
}

/// Returns `true` when `oxil models pull` should auto-bundle `Cohere Transcribe 2.0 Nano`
/// (`870 MB` lazy, Apache-2.0) alongside a Mistral 5 base checkpoint.
pub(crate) fn should_bundle_m5_audio(
    repo: &str,
    folder: &str,
    no_audio: bool,
    has_local_audio: bool,
) -> bool {
    !no_audio && !has_local_audio && is_mistral5_base_repo(repo, folder)
}

fn is_m5_vision_addon_dir(dir: &Path) -> bool {
    let cfg_path = dir.join("vision_config.json");
    if !cfg_path.is_file() || !dir.join("model.safetensors").is_file() {
        return false;
    }
    let Ok(raw) = fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    matches!(
        v.get("model_type").and_then(serde_json::Value::as_str),
        Some("mistral5_vision_fp8" | "mistral5_vision")
    )
}

fn find_local_m5_vision(extra_dir: Option<&Path>) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("OXIL_M5_VISION_MODEL") {
        let trimmed = explicit.trim();
        if trimmed.eq_ignore_ascii_case("off") || trimmed.eq_ignore_ascii_case("none") {
            return None;
        }
        if !trimmed.is_empty() {
            let p = expand_tilde(trimmed);
            if is_m5_vision_addon_dir(&p) {
                return Some(p);
            }
        }
    }
    if let Some(d) = extra_dir
        && is_m5_vision_addon_dir(d)
    {
        return Some(d.to_path_buf());
    }
    let home = home_dir();
    let candidates = [
        home.join(".cache/oxil/models/Mistral5-Vision-FP8"),
        home.join(".cache/oxil/models/mistral5-vision-fp8"),
        home.join("models/oxil-engine/Mistral5-Vision-FP8"),
        home.join("models/Mistral5-Vision-FP8"),
        home.join("models/mistral5-vision-fp8"),
    ];
    candidates.into_iter().find(|p| is_m5_vision_addon_dir(p))
}

fn is_cohere_asr_addon_dir(dir: &Path) -> bool {
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file()
        || !dir.join("model.safetensors").is_file()
        || !dir.join("tokenizer.json").is_file()
    {
        return false;
    }
    let Ok(raw) = fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    v.get("model_type").and_then(serde_json::Value::as_str) == Some("cohere_asr_v2")
}

fn find_local_cohere_asr(extra_dir: Option<&Path>) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("OXIL_ASR_MODEL") {
        let trimmed = explicit.trim();
        if trimmed.eq_ignore_ascii_case("off") || trimmed.eq_ignore_ascii_case("none") {
            return None;
        }
        if !trimmed.is_empty() {
            let p = expand_tilde(trimmed);
            if is_cohere_asr_addon_dir(&p) {
                return Some(p);
            }
        }
    }
    if let Some(d) = extra_dir
        && is_cohere_asr_addon_dir(d)
    {
        return Some(d.to_path_buf());
    }
    let home = home_dir();
    let candidates = [
        home.join(".cache/oxil/models/cohere-transcribe-2.0-nano"),
        home.join("models/CohereLabs/cohere-transcribe-2.0-nano"),
        home.join("models/cohere-transcribe-2.0-nano"),
        home.join("models/transcribe-nano"),
        home.join("models/oxil-engine/cohere-transcribe-2.0-nano"),
    ];
    candidates.into_iter().find(|p| is_cohere_asr_addon_dir(p))
}

/// Downloads a verified preset (`mistral5-lite`, `mistral5-q2.5`, `mistral5-q3`, `mistral5-native`,
/// `mistral5-vision`, `transcribe-nano`, `swift-qwen4`, `glimmer-1.5`, `qwen4`, `dflash2`) or
/// `HuggingFace` `org/repo` via `hf`, auto-bundling companion drafters/vision/audio add-ons.
#[allow(clippy::too_many_lines)]
pub fn cmd_pull(target: &str, opts: PullOpts<'_>) -> Result<(), String> {
    let (repo, folder) = resolve_pull_spec(target)?;
    let models_root = opts.dir.map_or_else(
        || home_dir().join("models"),
        |d| {
            let expanded = expand_tilde(&d.display().to_string());
            expanded
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        },
    );
    let dest = opts.dir.map_or_else(
        || home_dir().join("models").join(&folder),
        |d| expand_tilde(&d.display().to_string()),
    );
    let companion = companion_dflash_spec(&repo, &folder);
    let dflash_folder = companion.map_or("Qwen4-35B-A3B-Dflash2", |(_, _, f, _, _)| f);
    let dflash_dest = models_root.join(dflash_folder);
    let m5_vision_dest = models_root.join("Mistral5-Vision-FP8");
    let m5_audio_dest = models_root.join("cohere-transcribe-2.0-nano");
    let want_glimmer = dflash_folder.to_ascii_lowercase().contains("glimmer");
    let matches_family = |p: &Path| {
        let name = p.to_string_lossy().to_ascii_lowercase();
        if want_glimmer {
            name.contains("glimmer")
        } else {
            !name.contains("glimmer")
        }
    };
    let saved_initial = user_config::load();
    let has_configured_dflash = saved_initial.dflash_dir.as_deref().is_some_and(|p| {
        let e = expand_tilde(p);
        is_dflash_dir(&e) && matches_family(&e)
    }) || std::env::var("OXIL_DFLASH_DIR").is_ok_and(|p| {
        let e = expand_tilde(p.trim());
        !p.trim().is_empty() && is_dflash_dir(&e) && matches_family(&e)
    });
    let has_local_dflash = list_dflash_checkpoints().iter().any(|p| matches_family(p))
        || is_dflash_dir(&dflash_dest)
        || has_configured_dflash;
    let ram_gib = unified_ram_bytes().map(|b| b / (1024 * 1024 * 1024));
    let bundle_dflash =
        should_bundle_dflash(&repo, &folder, opts.no_dflash, ram_gib, has_local_dflash);
    let has_local_vision = find_local_m5_vision(Some(&m5_vision_dest)).is_some();
    let has_local_audio = find_local_cohere_asr(Some(&m5_audio_dest)).is_some();
    let bundle_vision = should_bundle_m5_vision(&repo, &folder, opts.no_vision, has_local_vision);
    let bundle_audio = should_bundle_m5_audio(&repo, &folder, opts.no_audio, has_local_audio);
    let (bin_label, bin_path, prefix_args) = match find_hf_cli() {
        Some((label, path, prefix)) => (label, Some(path), prefix),
        None => ("hf", None, &[][..]),
    };
    let mut args: Vec<String> = prefix_args.iter().map(|s| (*s).to_owned()).collect();
    args.extend([
        "download".to_owned(),
        repo.clone(),
        "--local-dir".to_owned(),
        dest.display().to_string(),
    ]);
    if repo.starts_with("ukisai/Swift-Qwen4-") {
        args.extend(["--exclude".to_owned(), "*.gguf".to_owned()]);
    }

    let disable_xet = should_disable_xet();
    if opts.dry_run {
        println!("Repo : {repo}");
        println!("Dest : {}", dest.display());
        println!("Cmd  : {bin_label} {}", args.join(" "));
        if bundle_dflash && let Some((_, df_repo, _, _, df_sz)) = companion {
            println!(
                "Comp : {df_repo} -> {} (auto-bundled {df_sz} for ~2x decode; pass --no-dflash to skip)",
                dflash_dest.display()
            );
        }
        if bundle_vision {
            println!(
                "Comp : oxil-engine/Mistral5-Vision-FP8 -> {} (auto-bundled 1.61 GB lazy Vision, 0 MiB idle; pass --no-vision to skip)",
                m5_vision_dest.display()
            );
        }
        if bundle_audio {
            println!(
                "Comp : CohereLabs/cohere-transcribe-2.0-nano -> {} (auto-bundled 870 MB lazy Audio ASR, 0 MiB idle; pass --no-audio to skip)",
                m5_audio_dest.display()
            );
        }
        if disable_xet {
            println!("Env  : HF_HUB_DISABLE_XET=1 (HTTP(S)_PROXY detected)");
        }
        if bin_path.is_none() {
            println!(
                "Note : install `hf` first (`brew install huggingface-cli` or `uv tool install huggingface_hub`)."
            );
        }
        return Ok(());
    }

    let Some(bin_path) = bin_path else {
        return Err(
            "neither `hf`, `huggingface-cli`, nor `uvx` was found in PATH.\n\
             Install it with: `brew install huggingface-cli` (or `uv tool install huggingface_hub`)."
                .to_owned(),
        );
    };

    if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    println!("Downloading {repo} -> {}...", dest.display());
    let mut cmd = Command::new(&bin_path);
    cmd.args(&args);
    if disable_xet {
        println!(
            "Note: HTTP(S)_PROXY detected; setting HF_HUB_DISABLE_XET=1 for reliable download."
        );
        cmd.env("HF_HUB_DISABLE_XET", "1");
    }
    let status = cmd
        .status()
        .map_err(|e| format!("failed to run {bin_label}: {e}"))?;
    if !status.success() {
        return Err(format!("{bin_label} download exited with {status}"));
    }
    println!("\nDownloaded {repo} to {}.", dest.display());
    if repo.to_ascii_lowercase().contains("cohere-transcribe") {
        println!(
            "Installed native Metal 4 ASR tower (auto-detected for video+audio, 0 MiB idle RAM)."
        );
        return Ok(());
    }
    if repo.to_ascii_lowercase().contains("mistral5-vision") {
        println!(
            "Installed standalone Direct Metal 4 FP8 Vision tower (auto-detected for Mistral 5, 0 MiB idle RAM)."
        );
        return Ok(());
    }
    if opts.no_use {
        println!("Activate it later with: `oxil models use {folder}`");
    } else {
        let resolved = fs::canonicalize(&dest).unwrap_or(dest);
        let is_draft = is_dflash_dir(&resolved);
        let mut saved = user_config::load();
        let display_path = resolved.display().to_string();
        if is_draft {
            saved.dflash_dir = Some(display_path.clone());
            saved.no_dflash = Some(false);
        } else {
            saved.model_dir = Some(display_path.clone());
        }
        user_config::save(&saved)?;
        let role = if is_draft { "dflash_dir" } else { "model_dir" };
        println!(
            "Activated {role} = {display_path} (saved to {}).",
            user_config::config_path().display()
        );
    }
    if bundle_dflash && let Some((df_preset, _, _, _, df_sz)) = companion {
        println!(
            "\nDownloading companion DFlash2 drafter ({df_sz}) for ~2x lossless decode (pass --no-dflash to skip)..."
        );
        if let Err(err) = cmd_pull(
            df_preset,
            PullOpts {
                dir: Some(&dflash_dest),
                dry_run: false,
                no_use: opts.no_use,
                no_dflash: true,
                no_vision: true,
                no_audio: true,
            },
        ) {
            eprintln!(
                "Warning: base model downloaded, but companion DFlash2 pull failed ({err}). Retry with: `oxil models pull {df_preset}`"
            );
        }
    }
    if bundle_vision {
        println!(
            "\nDownloading companion Mistral5-Vision-FP8 tower (1.61 GB lazy, 0 MiB idle; pass --no-vision to skip)..."
        );
        if let Err(err) = cmd_pull(
            "mistral5-vision",
            PullOpts {
                dir: Some(&m5_vision_dest),
                dry_run: false,
                no_use: true,
                no_dflash: true,
                no_vision: true,
                no_audio: true,
            },
        ) {
            eprintln!(
                "Warning: base model downloaded, but companion Vision pull failed ({err}). Retry with: `oxil models pull mistral5-vision`"
            );
        }
    }
    if bundle_audio {
        println!(
            "\nDownloading companion Cohere Transcribe 2.0 Nano ASR (870 MB lazy, 0 MiB idle; pass --no-audio to skip)..."
        );
        if let Err(err) = cmd_pull(
            "transcribe-nano",
            PullOpts {
                dir: Some(&m5_audio_dest),
                dry_run: false,
                no_use: true,
                no_dflash: true,
                no_vision: true,
                no_audio: true,
            },
        ) {
            eprintln!(
                "Warning: base model downloaded, but companion Audio pull failed ({err}). Retry with: `oxil models pull transcribe-nano`"
            );
        }
    }
    if !repo.to_ascii_lowercase().contains("dflash") {
        println!("Start or restart with: `oxil start` (or `oxil restart` if already running)");
    }
    Ok(())
}

/// Resolves a clean pull preset (`swift-qwen4`, `swift-qwen4-6bit`, `swift-qwen4-8bit`, `qwen4`,
/// `qwen4-4bit-text`, `qwen4-oq4e`, `qwen4-oq6e`, `qwen4-oq8e`, `qwen4-oq3e`, `qwen4-3bit-text`,
/// `qwen4-3bit`, `qwen4-oq2.5e`, `qwen4-oq4h`, `qwen4-oq3h`, `qwen4-oq2.5h`, `qwen4-oq2h`,
/// `qwen4-fitq-4bpw`, `dflash2`) or `HuggingFace` `org/repo` to `(repo, folder)`.
pub fn resolve_pull_spec(raw: &str) -> Result<(String, String), String> {
    let q = raw.trim();
    let mapped = match q.to_ascii_lowercase().as_str() {
        "qwen4" | "qwen4-4bit" | "mlx-4bit" => "lmstudio-community/Qwen4-35B-A3B-MLX-4bit",
        "qwen4-4bit-text" | "4bit-text" => "mlx-community/Qwen4-35B-A3B-4bit-text",
        "swift" | "swift-qwen4" | "swift-qwen4-4bit" | "swift-4bit" => {
            "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit"
        }
        "swift-qwen4-6bit" | "swift-6bit" => "ukisai/Swift-Qwen4-35B-A3B-MLX-6bit",
        "swift-qwen4-8bit" | "swift-8bit" => "mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp",
        "dflash2" | "dflash" => "RadixArk/Qwen4-35B-A3B-Dflash2",
        "qwen4-oq4e" | "oq4e" | "qwen4-mtp" | "oq4e-mtp" | "mtp" => {
            "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
        }
        "qwen4-oq6e" | "oq6e" | "oq6e-mtp" => "mlx-community/Qwen4-35B-A3B-oQ6e-mtp",
        "qwen4-oq8e" | "oq8e" | "oq8e-mtp" => "mlx-community/Qwen4-35B-A3B-oQ8e-mtp",
        "qwen4-oq3e" | "oq3e" | "oq3e-mtp" => "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
        "qwen4-3bit-text" | "3bit-text" => "mlx-community/Qwen4-35B-A3B-3bit-text",
        "qwen4-3bit" | "3bit" => "mlx-community/Qwen4-35B-A3B-3bit",
        "qwen4-oq2.5e" | "oq2.5e" | "oq2.5e-mtp" | "qwen4-2bit" | "2bit" => {
            "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp"
        }
        // Opt-in trellis presets (oQh v2 & open FITQ v1.0; strictly verified non-uncensored,
        // non-`-ngram-mtp`, and oQh v2 only).
        "qwen4-oq4h" | "oq4h" | "oq4h-mtp" => "Jundot/Qwen4-35B-A3B-oQ4h-mtp",
        "qwen4-oq3h" | "oq3h" | "oq3h-mtp" => "Jundot/Qwen4-35B-A3B-oQ3h-mtp",
        "qwen4-oq2.5h" | "oq2.5h" | "oq2.5h-mtp" => "Jundot/Qwen4-35B-A3B-oQ2.5h-mtp",
        "qwen4-oq2h" | "oq2h" | "oq2h-mtp" => "Jundot/Qwen4-35B-A3B-oQ2h-mtp",
        "qwen4-fitq-4bpw" | "qwen4-fitq" | "fitq-4bpw" | "fitq" => {
            "aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw"
        }
        // Mistral 5 Nano 95B-A7B (pure Direct Metal 4 + built-in MTP depth=3 + TQ4 1M context).
        "mistral5-lite" | "mistral5-oxil-lite" | "m5-lite" | "mistral5-32gb" | "m5-32gb" => {
            "oxil-engine/Mistral-5-OXIL-Lite"
        }
        "mistral5-q2.5" | "mistral5-fitq" | "mistral5-48gb" | "m5-q2.5" | "m5-48gb" => {
            "oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP"
        }
        "mistral5" | "mistral5-q3" | "nemochonk-q3" | "m5-q3" => {
            "oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP"
        }
        "mistral5-native" | "mistral5-mxfp4" | "nemochonk" | "m5-native" => {
            "mistralai/NemoChonk-Nano-95B-A7B-Preview"
        }
        "mistral5-vision" | "m5-vision" | "mistral5-vision-fp8" | "vision-m5" => {
            "oxil-engine/Mistral5-Vision-FP8"
        }
        // Meta Muse Glimmer 1.5 (30B, Apache 2.0, Direct Metal 4 + DFlash2 L=16).
        "glimmer" | "glimmer-1.5" | "muse-glimmer" | "muse-glimmer-1.5" | "glimmer-4bit" => {
            "Duckets/Muse-Glimmer-1.5-30B-MLX-4bit"
        }
        "glimmer-dflash2" | "glimmer-dflash" | "muse-glimmer-dflash2" => {
            "kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit"
        }
        "qwen3-4b" | "qwen3" | "qwen3-4b-4bit" => "mlx-community/Qwen3-4B-4bit",
        "transcribe-nano" | "cohere-transcribe" | "cohere-transcribe-2-nano" | "asr" => {
            "CohereLabs/cohere-transcribe-2.0-nano"
        }
        _ => q,
    };
    if let Some((org, repo)) = mapped.split_once('/')
        && !org.is_empty()
        && !repo.is_empty()
        && !repo.contains('/')
    {
        return Ok((mapped.to_owned(), repo.to_owned()));
    }
    Err(format!(
        "unknown model preset '{raw}'. Use `mistral5-lite`, `mistral5-q2.5`, `mistral5-q3`, `mistral5-native`, `mistral5-vision`, `transcribe-nano`, `swift-qwen4`, `swift-qwen4-6bit`, `swift-qwen4-8bit`, `glimmer-1.5`, `glimmer-dflash2`, `qwen3-4b`, `qwen4`, `qwen4-oq4e`, `qwen4-oq3e`, `qwen4-oq2.5e`, `dflash2`, or a HuggingFace `org/repo`."
    ))
}

fn resolve_model_query(cfg: &ServerConfig, query: &str) -> Result<PathBuf, String> {
    let direct = expand_tilde(query.trim());
    if direct.exists() {
        let normalized = normalize_checkpoint_path(&direct)?;
        return Ok(fs::canonicalize(&normalized).unwrap_or(normalized));
    }
    let mut all = collect_with_pinned(list_qwen4_checkpoints(), cfg.model_dir.as_ref());
    all.extend(list_mistral5_checkpoints());
    all.extend(list_universal_checkpoints());
    all.extend(collect_with_pinned(
        list_dflash_checkpoints(),
        cfg.dflash_dir.as_ref(),
    ));
    match_checkpoint_query(&all, query)
}

fn match_checkpoint_query(candidates: &[PathBuf], query: &str) -> Result<PathBuf, String> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return Err("model name cannot be empty".to_owned());
    }
    if let Some(exact) = candidates.iter().find(|p| {
        p.file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case(&q))
    }) {
        return Ok(exact.clone());
    }
    let partial: Vec<&PathBuf> = candidates
        .iter()
        .filter(|p| p.to_string_lossy().to_ascii_lowercase().contains(&q))
        .collect();
    match partial.as_slice() {
        [only] => Ok((*only).clone()),
        [] => Err(format!(
            "no local checkpoint matching '{query}'. Run `oxil models list` to inspect available checkpoints."
        )),
        many => {
            let names: Vec<String> = many
                .iter()
                .map(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("?")
                        .to_owned()
                })
                .collect();
            Err(format!(
                "ambiguous model query '{query}' matched: {}. Be more specific.",
                names.join(", ")
            ))
        }
    }
}

fn collect_with_pinned(mut out: Vec<PathBuf>, pinned: Option<&PathBuf>) -> Vec<PathBuf> {
    if let Some(p) = pinned
        && let Ok(norm) = normalize_checkpoint_path(p)
        && !out.iter().any(|x| same_path(Some(x), Some(&norm)))
    {
        out.insert(0, norm);
    }
    out
}

fn inspect_checkpoint(dir: &Path, is_dflash: bool) -> CheckpointMeta {
    let name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_owned();
    CheckpointMeta {
        name,
        path: dir.to_path_buf(),
        is_dflash,
        size_bytes: dir_size_bytes(dir),
        probe: inspect_checkpoint_dir(dir),
    }
}

fn format_caps(m: &CheckpointMeta) -> String {
    if m.is_dflash {
        return "speculative".to_owned();
    }
    let mut tags = Vec::new();
    if let Some(ref b) = m.probe.bits_label {
        tags.push(b.clone());
    }
    if m.probe.has_vision {
        tags.push("vision".to_owned());
    }
    if m.probe.has_mtp {
        tags.push("mtp".to_owned());
    }
    if tags.is_empty() {
        "text".to_owned()
    } else {
        tags.join(",")
    }
}

/// Reloads server config after `oxil models use` while preserving explicit CLI `--no-dflash`/`--no-mtp` flags.
pub(crate) fn reload_config_for_use(cfg: &ServerConfig, is_draft: bool) -> ServerConfig {
    ServerConfig::from_env(
        Some(cfg.host.clone()),
        Some(cfg.port),
        None,
        None,
        !is_draft && cfg.no_dflash,
        cfg.no_mtp,
    )
}

/// Returns `true` when an `HTTP(S)_PROXY` is configured and `HF_HUB_DISABLE_XET` is unset,
/// avoiding `hf-xet` CAS middleware failures behind local or corporate proxies.
pub(crate) fn should_disable_xet() -> bool {
    let behind_proxy = ["HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"]
        .into_iter()
        .any(|k| std::env::var(k).is_ok_and(|v| !v.is_empty()));
    behind_proxy && std::env::var_os("HF_HUB_DISABLE_XET").is_none()
}

fn find_hf_cli() -> Option<(&'static str, PathBuf, &'static [&'static str])> {
    find_in_path("hf")
        .map(|p| ("hf", p, &[][..]))
        .or_else(|| find_in_path("huggingface-cli").map(|p| ("huggingface-cli", p, &[][..])))
        .or_else(|| {
            find_in_path("uvx").map(|p| ("uvx", p, &["--from", "huggingface_hub", "hf"][..]))
        })
}

fn compact_home(p: &Path) -> String {
    let home = home_dir();
    if let Ok(rel) = p.strip_prefix(&home) {
        format!("~/{}", rel.display())
    } else {
        p.display().to_string()
    }
}

#[cfg(test)]
#[path = "models_tests.rs"]
mod tests;
