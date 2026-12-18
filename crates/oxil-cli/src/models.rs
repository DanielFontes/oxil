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
    normalize_checkpoint_path, resolve_dflash_dir, resolve_model_dir, same_path, unified_ram_bytes,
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
            "    (none found — 64 GB: `oxil models pull mistral5-q3` | 96+ GB: `oxil models pull mistral5-native`)"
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

    println!("\n  Draft models (DFlash2 for Qwen4):");
    if draft_paths.is_empty() {
        println!("    (none found — optional ~2x decode: `oxil models pull dflash2`)");
    } else {
        for p in &draft_paths {
            let meta = inspect_checkpoint(p, true);
            print_row(&meta, same_path(active_draft.as_deref(), Some(p.as_path())));
        }
    }

    println!(
        "\nSwitch: `oxil models use <name>` | Qwen4: `swift-qwen4|qwen4-oq3e|qwen4-oq2.5e|swift-qwen4-6bit|swift-qwen4-8bit|dflash2`"
    );
    println!(
        "Mistral 5 (95B, Metal 4 + MTP-d3): `oxil models pull mistral5-q3` (64 GB) | `mistral5-native` (96+ GB, Vision)"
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

/// Returns `true` when `oxil models pull` should auto-bundle `DFlash2` (`~790 MB`) alongside
/// a `Qwen4-35B` base model so users get full speculative decode out of the box.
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
    if ram_gib.is_some_and(|g| g > 0 && g < 24) {
        return false;
    }
    let rl = repo.to_ascii_lowercase();
    let fl = folder.to_ascii_lowercase();
    if rl.contains("dflash") || fl.contains("dflash") {
        return false;
    }
    rl.contains("qwen4-35b")
        || rl.contains("qwen4_35b")
        || fl.contains("qwen4-35b")
        || fl.contains("qwen4_35b")
}

/// Downloads a verified preset (`swift-qwen4`, `swift-qwen4-6bit`, `swift-qwen4-8bit`, `qwen4`,
/// `qwen4-4bit-text`, `qwen4-oq4e`, `qwen4-oq6e`, `qwen4-oq8e`, `qwen4-oq3e`, `qwen4-3bit-text`,
/// `qwen4-3bit`, `qwen4-oq2.5e`, `qwen4-oq4h`, `qwen4-oq3h`, `qwen4-oq2.5h`, `qwen4-oq2h`,
/// `qwen4-fitq-4bpw`, `dflash2`) or `HuggingFace` `org/repo` via `hf`.
pub fn cmd_pull(
    target: &str,
    dir: Option<&Path>,
    dry_run: bool,
    no_use: bool,
    no_dflash: bool,
) -> Result<(), String> {
    let (repo, folder) = resolve_pull_spec(target)?;
    let dest = dir.map_or_else(
        || home_dir().join("models").join(&folder),
        |d| expand_tilde(&d.display().to_string()),
    );
    let dflash_dest = dir
        .map_or_else(
            || home_dir().join("models"),
            |d| {
                let expanded = expand_tilde(&d.display().to_string());
                expanded
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
            },
        )
        .join("Qwen4-35B-A3B-Dflash2");
    let saved_initial = user_config::load();
    let has_configured_dflash = saved_initial
        .dflash_dir
        .as_deref()
        .is_some_and(|p| is_dflash_dir(&expand_tilde(p)))
        || std::env::var("OXIL_DFLASH_DIR")
            .is_ok_and(|p| !p.trim().is_empty() && is_dflash_dir(&expand_tilde(p.trim())));
    let has_local_dflash = !list_dflash_checkpoints().is_empty()
        || is_dflash_dir(&dflash_dest)
        || has_configured_dflash;
    let ram_gib = unified_ram_bytes().map(|b| b / (1024 * 1024 * 1024));
    let bundle_dflash = should_bundle_dflash(&repo, &folder, no_dflash, ram_gib, has_local_dflash);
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
    if dry_run {
        println!("Repo : {repo}");
        println!("Dest : {}", dest.display());
        println!("Cmd  : {bin_label} {}", args.join(" "));
        if bundle_dflash {
            println!(
                "Comp : RadixArk/Qwen4-35B-A3B-Dflash2 -> {} (auto-bundled ~790 MB for ~2x decode; pass --no-dflash to skip)",
                dflash_dest.display()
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
    if no_use {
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
    if bundle_dflash {
        println!(
            "\nDownloading companion DFlash2 drafter (~790 MB) for ~2x lossless decode (pass --no-dflash to skip)..."
        );
        if let Err(err) = cmd_pull("dflash2", Some(&dflash_dest), false, no_use, true) {
            eprintln!(
                "Warning: base model downloaded, but companion DFlash2 pull failed ({err}). Retry with: `oxil models pull dflash2`"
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
        "mistral5" | "mistral5-q3" | "nemochonk-q3" | "m5-q3" => {
            "oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP"
        }
        "mistral5-native" | "mistral5-mxfp4" | "nemochonk" | "m5-native" => {
            "mistralai/NemoChonk-Nano-95B-A7B-Preview"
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
        "unknown model preset '{raw}'. Use `swift-qwen4`, `swift-qwen4-6bit`, `swift-qwen4-8bit`, `mistral5-q3`, `mistral5-native`, `qwen4`, `qwen4-oq4e`, `qwen4-oq3e`, `qwen4-oq2.5e`, `qwen4-oq4h`, `qwen4-oq3h`, `qwen4-oq2.5h`, `qwen4-fitq-4bpw`, `dflash2`, or a HuggingFace `org/repo`."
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
mod tests {
    use super::*;

    #[test]
    fn resolves_pull_presets_and_hf_repos() {
        let q = resolve_pull_spec("qwen4").ok();
        assert_eq!(
            q.as_ref().map(|(r, _)| r.as_str()),
            Some("lmstudio-community/Qwen4-35B-A3B-MLX-4bit")
        );
        let s = resolve_pull_spec("swift-qwen4").ok();
        assert_eq!(
            s.as_ref().map(|(r, f)| (r.as_str(), f.as_str())),
            Some((
                "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
                "Swift-Qwen4-35B-A3B-MLX-4bit"
            ))
        );
        assert_eq!(resolve_pull_spec("swift").ok(), s);
        let d = resolve_pull_spec("dflash2").ok();
        assert_eq!(
            d.as_ref().map(|(_, f)| f.as_str()),
            Some("Qwen4-35B-A3B-Dflash2")
        );
        let c = resolve_pull_spec("org/Custom-Model").ok();
        assert_eq!(
            c.as_ref().map(|(r, f)| (r.as_str(), f.as_str())),
            Some(("org/Custom-Model", "Custom-Model"))
        );
        assert!(resolve_pull_spec("not-a-valid-spec").is_err());
    }

    #[test]
    fn matches_checkpoint_queries_exact_substring_and_ambiguous() {
        let cands = vec![
            PathBuf::from("/models/Qwen4-35B-A3B-MLX-4bit"),
            PathBuf::from("/models/Qwen4-35B-A3B-oQ4e-mtp"),
            PathBuf::from("/models/Qwen4-35B-A3B-Dflash2"),
        ];
        assert_eq!(
            match_checkpoint_query(&cands, "oq4e").ok(),
            Some(cands[1].clone())
        );
        assert_eq!(
            match_checkpoint_query(&cands, "qwen4-35b-a3b-dflash2").ok(),
            Some(cands[2].clone())
        );
        assert!(match_checkpoint_query(&cands, "qwen4-35b").is_err());
        assert!(match_checkpoint_query(&cands, "llama").is_err());
    }

    #[test]
    fn bundles_dflash_only_for_qwen4_35b_on_24gb_plus_when_missing() {
        assert!(should_bundle_dflash(
            "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
            "Swift-Qwen4-35B-A3B-MLX-4bit",
            false,
            Some(64),
            false
        ));
        assert!(should_bundle_dflash(
            "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp",
            "Qwen4-35B-A3B-oQ2.5e-mtp",
            false,
            Some(24),
            false
        ));
        // Opt-out via flag, already downloaded, <24 GB, non-35B Qwen4, or pulling dflash2 itself.
        assert!(!should_bundle_dflash(
            "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
            "Swift-Qwen4-35B-A3B-MLX-4bit",
            true,
            Some(64),
            false
        ));
        assert!(!should_bundle_dflash(
            "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
            "Swift-Qwen4-35B-A3B-MLX-4bit",
            false,
            Some(64),
            true
        ));
        assert!(!should_bundle_dflash(
            "ukisai/Swift-Qwen4-35B-A3B-MLX-4bit",
            "Swift-Qwen4-35B-A3B-MLX-4bit",
            false,
            Some(16),
            false
        ));
        assert!(!should_bundle_dflash(
            "mlx-community/Qwen4-8B-MLX-4bit",
            "Qwen4-8B-MLX-4bit",
            false,
            Some(64),
            false
        ));
        assert!(!should_bundle_dflash(
            "RadixArk/Qwen4-35B-A3B-Dflash2",
            "Qwen4-35B-A3B-Dflash2",
            false,
            Some(64),
            false
        ));
    }

    #[test]
    fn format_column_width_fits_every_checkpoint_format_badge() {
        use crate::checkpoint_info::CheckpointFormat;
        for fmt in [
            CheckpointFormat::StandardAffine,
            CheckpointFormat::OqhV2,
            CheckpointFormat::OqhV1Unsupported,
            CheckpointFormat::FitqV1,
            CheckpointFormat::FitqUnsupported,
            CheckpointFormat::FitqAmbiguous(2),
            CheckpointFormat::Mistral5Mxfp4,
            CheckpointFormat::Mistral5Q3Mixed,
            CheckpointFormat::Mistral5Fitq,
        ] {
            assert!(
                fmt.badge().chars().count() <= FORMAT_COL_WIDTH,
                "badge '{}' exceeds FORMAT_COL_WIDTH={FORMAT_COL_WIDTH}",
                fmt.badge()
            );
        }
    }

    #[test]
    fn resolves_mistral5_presets_without_bundling_dflash() {
        let (r_q3, f_q3) = resolve_pull_spec("mistral5-q3").unwrap_or_default();
        assert_eq!(r_q3, "oxil-engine/NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP");
        assert_eq!(f_q3, "NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP");
        assert!(!should_bundle_dflash(&r_q3, &f_q3, false, Some(64), false));

        let (r_nat, f_nat) = resolve_pull_spec("mistral5-native").unwrap_or_default();
        assert_eq!(r_nat, "mistralai/NemoChonk-Nano-95B-A7B-Preview");
        assert_eq!(f_nat, "NemoChonk-Nano-95B-A7B-Preview");
        assert!(!should_bundle_dflash(
            &r_nat,
            &f_nat,
            false,
            Some(128),
            false
        ));
    }
}
