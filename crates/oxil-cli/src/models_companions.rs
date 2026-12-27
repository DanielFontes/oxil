//! Companion drafter (`DFlash2`) and multimodal add-on (`Mistral5-Vision-FP8`, `Cohere Transcribe 2.0 Nano`)
//! auto-bundling policy and local discovery helpers for `oxil models`.

use std::fs;
use std::path::{Path, PathBuf};

use crate::discover::{expand_tilde, home_dir};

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
    if rl.contains("gguf") || fl.contains("gguf") {
        return false;
    }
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

pub(crate) fn find_local_m5_vision(extra_dir: Option<&Path>) -> Option<PathBuf> {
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

pub(crate) fn find_local_cohere_asr(extra_dir: Option<&Path>) -> Option<PathBuf> {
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
