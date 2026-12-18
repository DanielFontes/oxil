//! Config helpers for `OpenClaw`, `Hermes Agent`, and IDE/editor connection snippets.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};

use crate::client::ServerEndpoint;
use crate::configs::{backup_once, backup_path};
use crate::discover::{expand_tilde, home_dir};

/// Inspects `OpenClaw`'s connection state to `oxil`.
pub fn inspect_openclaw(base_url: &str, running_model: Option<&str>) -> (&'static str, String) {
    let path = home_dir().join(".openclaw").join("openclaw.json");
    let Ok(raw) = fs::read_to_string(&path) else {
        return (
            "not connected",
            "oxil launch openclaw connects it".to_owned(),
        );
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return ("ready", "oxil launch openclaw".to_owned());
    };
    let url = val
        .pointer("/models/providers/oxil/baseUrl")
        .and_then(Value::as_str);
    let want = format!("{base_url}/v1");
    let primary = val
        .pointer("/agents/defaults/model/primary")
        .and_then(Value::as_str)
        .unwrap_or("");
    match url {
        None => (
            "not connected",
            "oxil launch openclaw connects it".to_owned(),
        ),
        Some(u) if u != want => ("needs repair", format!("points at {u} (server is {want})")),
        Some(_) if primary.starts_with("oxil/") => {
            let configured = primary.strip_prefix("oxil/").unwrap_or(primary);
            if let Some(live) = running_model
                && configured != live
            {
                return (
                    "needs repair",
                    format!("configured for {configured}, server runs {live}"),
                );
            }
            ("connected", format!("default model {primary}"))
        }
        Some(_) => ("connected", "provider registered".to_owned()),
    }
}

/// Inspects `Hermes Agent`'s connection state to `oxil`.
pub fn inspect_hermes(base_url: &str, running_model: Option<&str>) -> (&'static str, String) {
    let path = home_dir().join(".hermes").join("config.yaml");
    let Ok(raw) = fs::read_to_string(&path) else {
        return ("not connected", "oxil launch hermes connects it".to_owned());
    };
    let fields = parse_hermes_model_yaml(&raw);
    let want = format!("{base_url}/v1");
    match fields.get("base_url").map(String::as_str) {
        Some(u) if u == want => {
            let Some(model) = fields.get("default").map(String::as_str) else {
                return (
                    "needs repair",
                    "missing model.default (run `oxil launch hermes`)".to_owned(),
                );
            };
            if let Some(live) = running_model
                && model != live
            {
                return (
                    "needs repair",
                    format!("configured for {model}, server runs {live}"),
                );
            }
            ("connected", format!("default model {model}"))
        }
        Some(u) if u.contains("127.0.0.1") || u.contains("localhost") => {
            ("needs repair", format!("points at {u} (server is {want})"))
        }
        _ => ("not connected", "oxil launch hermes connects it".to_owned()),
    }
}

/// Configures `OpenClaw` via `openclaw config set` with a one-time backup.
pub fn setup_openclaw(bin: &Path, ep: &ServerEndpoint) -> Result<(), String> {
    let cfg_path = detect_cli_config_path(bin, &["config", "file"])
        .unwrap_or_else(|| home_dir().join(".openclaw").join("openclaw.json"));
    let already_ours = fs::read_to_string(&cfg_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .is_some_and(|v| v.pointer("/models/providers/oxil").is_some());
    if cfg_path.is_file() && !already_ours {
        backup_once("openclaw", &cfg_path)?;
    }

    let mut input_modalities = vec![json!("text")];
    if ep.vision_loaded {
        input_modalities.push(json!("image"));
    }
    let provider_json = json!({
        "baseUrl": format!("{}/v1", ep.base_url),
        "apiKey": "oxil",
        "api": "openai-completions",
        "models": [{
            "id": ep.model_id,
            "name": format!("{} (oxil)", ep.model_id),
            "reasoning": true,
            "input": input_modalities,
            "contextWindow": ep.context_length,
            "maxTokens": 65536
        }]
    })
    .to_string();
    run_checked(
        bin,
        &[
            "config",
            "set",
            "models.providers.oxil",
            &provider_json,
            "--strict-json",
        ],
        "openclaw",
    )?;
    run_checked(
        bin,
        &[
            "config",
            "set",
            "agents.defaults.model.primary",
            &format!("oxil/{}", ep.model_id),
        ],
        "openclaw",
    )
}

/// Removes `oxil` from `OpenClaw`'s config and restores the prior primary model from backup.
pub fn disconnect_openclaw(bin: &Path) -> Vec<String> {
    let mut changed = Vec::new();
    let prev_primary = read_openclaw_backup_primary(&backup_path("openclaw"));

    if run_checked(
        bin,
        &["config", "unset", "models.providers.oxil"],
        "openclaw",
    )
    .is_ok()
    {
        changed.push("removed models.providers.oxil".to_owned());
    }
    if let Some(prev) = prev_primary.filter(|p| !p.starts_with("oxil/")) {
        if run_checked(
            bin,
            &["config", "set", "agents.defaults.model.primary", &prev],
            "openclaw",
        )
        .is_ok()
        {
            changed.push(format!("restored agents.defaults.model.primary={prev}"));
        }
    } else if run_checked(
        bin,
        &["config", "unset", "agents.defaults.model.primary"],
        "openclaw",
    )
    .is_ok()
    {
        changed.push("cleared agents.defaults.model.primary".to_owned());
    }
    let _ = fs::remove_file(backup_path("openclaw"));
    changed
}

/// Configures `Hermes Agent` via `hermes config set` with a one-time backup.
pub fn setup_hermes(bin: &Path, ep: &ServerEndpoint) -> Result<(), String> {
    let cfg_path = detect_cli_config_path(bin, &["config", "path"])
        .unwrap_or_else(|| home_dir().join(".hermes").join("config.yaml"));
    let already_ours = fs::read_to_string(&cfg_path).is_ok_and(|s| {
        parse_hermes_model_yaml(&s)
            .get("api_key")
            .is_some_and(|v| v == "oxil")
    });
    if cfg_path.is_file() && !already_ours {
        backup_once("hermes", &cfg_path)?;
    }

    let base_v1 = format!("{}/v1", ep.base_url);
    for (k, v) in [
        ("model.provider", "custom"),
        ("model.base_url", base_v1.as_str()),
        ("model.default", ep.model_id.as_str()),
        ("model.api_key", "oxil"),
    ] {
        run_checked(bin, &["config", "set", k, v], "hermes")?;
    }
    Ok(())
}

/// Removes `oxil` model settings from `Hermes Agent` and restores backed-up values when present.
pub fn disconnect_hermes(bin: &Path) -> Vec<String> {
    let prev = fs::read_to_string(backup_path("hermes"))
        .map(|s| parse_hermes_model_yaml(&s))
        .unwrap_or_default();
    let mut changed = Vec::new();
    for field in ["provider", "base_url", "default", "api_key"] {
        let key = format!("model.{field}");
        if let Some(old_val) = prev.get(field) {
            if run_checked(bin, &["config", "set", &key, old_val], "hermes").is_ok() {
                changed.push(format!("restored {key}={old_val}"));
            }
        } else if run_checked(bin, &["config", "unset", &key], "hermes").is_ok() {
            changed.push(format!("unset {key}"));
        }
    }
    let _ = fs::remove_file(backup_path("hermes"));
    changed
}

/// Extracts `agents.defaults.model.primary` from a backed-up `OpenClaw` JSON config.
pub fn read_openclaw_backup_primary(path: &Path) -> Option<String> {
    let raw = fs::read_to_string(path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    val.pointer("/agents/defaults/model/primary")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
}

/// Extracts top-level `model:` scalar fields (`provider`, `base_url`, `default`, `api_key`) from Hermes YAML.
pub fn parse_hermes_model_yaml(yaml: &str) -> std::collections::BTreeMap<String, String> {
    let mut out = std::collections::BTreeMap::new();
    let mut in_model = false;
    for raw_line in yaml.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = raw_line.len() - raw_line.trim_start().len();
        if indent == 0 {
            in_model = trimmed == "model:";
            continue;
        }
        if !in_model {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim();
            let raw_val = v.trim();
            let no_comment = if raw_val.starts_with('"') || raw_val.starts_with('\'') {
                raw_val
            } else {
                raw_val.split('#').next().unwrap_or(raw_val).trim()
            };
            let val = no_comment.trim_matches('"').trim_matches('\'').trim();
            if !val.is_empty() && matches!(key, "provider" | "base_url" | "default" | "api_key") {
                out.insert(key.to_owned(), val.to_owned());
            }
        }
    }
    out
}

/// Prints ready-to-paste `OpenAI`-compatible settings for IDEs (VS Code Copilot, Roo Code, Continue, Zed, `JetBrains`).
pub fn print_editor_settings(ep: &ServerEndpoint) {
    let v1 = format!("{}/v1", ep.base_url);
    println!(
        "Point your editor's OpenAI-compatible provider at oxil:\n\n\
         \x20 Base URL        {v1}\n\
         \x20 Anthropic URL   {}\n\
         \x20 Model           {}\n\
         \x20 API key         oxil\n\
         \x20 Context window  {} tokens (reported via context_length / max_model_len / context_window)\n\n\
         \x20 VS Code Copilot (LLM Gateway)        settings.json -> \"github.copilot.llm-gateway.modelContextWindows\": {{ \"{}\": {} }}\n\
         \x20 Roo Code / Cline / Kilo (VS Code)    API Provider: OpenAI Compatible, URL + Model above\n\
         \x20 Continue (~/.continue/config.yaml)   provider: openai, model: {}, apiBase: {v1}\n\
         \x20 Zed (settings.json)                  language_models.openai_compatible.oxil.api_url = \"{v1}\"\n\
         \x20 JetBrains AI Assistant               Third-party AI providers -> OpenAI-compatible, URL {v1}\n\n\
         oxil-server stays running in the background (stop with: oxil stop).",
        ep.base_url, ep.model_id, ep.context_length, ep.model_id, ep.context_length, ep.model_id
    );
}

/// Prints a short connection guide when launching GUI desktop apps (`Cherry Studio`, `Msty`).
pub fn print_desktop_app_guide(app_name: &str, ep: &ServerEndpoint) {
    let v1 = format!("{}/v1", ep.base_url);
    let where_hint = if app_name == "Cherry Studio" {
        "Settings -> Model Service -> Add -> OpenAI-compatible"
    } else {
        "Model Providers -> Add Remote Model Provider -> OpenAI Compatible Endpoint (then Fetch Models)"
    };
    eprintln!(
        "Launching {app_name} against oxil ({v1}):\n  \
         Where   : {where_hint}\n  \
         Base URL: {v1}\n  \
         API key : oxil\n  \
         Model   : {} (context: {} tokens)",
        ep.model_id, ep.context_length
    );
}

fn detect_cli_config_path(bin: &Path, args: &[&str]) -> Option<PathBuf> {
    let out = Command::new(bin).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout)
        .lines()
        .last()?
        .trim()
        .to_owned();
    (!line.is_empty()).then(|| expand_tilde(&line))
}

fn run_checked(bin: &Path, args: &[&str], label: &str) -> Result<(), String> {
    let out = Command::new(bin)
        .args(args)
        .output()
        .map_err(|e| format!("failed to run {label}: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!("{label} {args:?} failed:\n{stdout}{err}"));
    }
    Ok(())
}
