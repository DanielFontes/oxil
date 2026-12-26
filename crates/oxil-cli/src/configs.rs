//! Reversible config setup for `OpenCode`, plus isolated `Kilo Code` and `Cline` profiles.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Map, Value, json};

use crate::client::ServerEndpoint;
use crate::discover::{home_dir, state_dir};

/// Returns the canonical `OpenCode` configuration path (`~/.config/opencode/opencode.json`).
pub fn opencode_config_path() -> PathBuf {
    home_dir()
        .join(".config")
        .join("opencode")
        .join("opencode.json")
}

/// Returns the isolated `Kilo Code` config file managed by `oxil`.
pub fn kilo_config_path() -> PathBuf {
    state_dir().join("kilo.json")
}

/// Returns the isolated `Cline` config directory managed by `oxil`.
pub fn cline_config_dir() -> PathBuf {
    state_dir().join("cline")
}

/// Returns the one-time backup file path for a configured agent.
pub fn backup_path(tool: &str) -> PathBuf {
    state_dir().join("backups").join(format!("{tool}.bak"))
}

/// Copies `src` to `backups/<tool>.bak` once before `oxil` modifies it.
pub fn backup_once(tool: &str, src: &Path) -> Result<(), String> {
    let dst = backup_path(tool);
    if dst.is_file() || !src.is_file() {
        return Ok(());
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("cannot create backup dir: {e}"))?;
    }
    fs::copy(src, &dst)
        .map(|_| ())
        .map_err(|e| format!("cannot back up {}: {e}", src.display()))
}

/// Inspects `OpenCode`'s current connection state to `oxil`.
pub fn inspect_opencode(base_url: &str, running_model: Option<&str>) -> (&'static str, String) {
    let path = opencode_config_path();
    let Ok(raw) = fs::read_to_string(&path) else {
        return (
            "not connected",
            "oxil launch opencode connects it".to_owned(),
        );
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return (
            "needs repair",
            format!("{} is not plain JSON", path.display()),
        );
    };
    let url = val
        .pointer("/provider/oxil/options/baseURL")
        .and_then(Value::as_str);
    let want = format!("{base_url}/v1");
    let model = val.get("model").and_then(Value::as_str).unwrap_or("");
    match url {
        None => (
            "not connected",
            "oxil launch opencode connects it".to_owned(),
        ),
        Some(u) if u != want => ("needs repair", format!("points at {u} (server is {want})")),
        Some(_) if model.starts_with("oxil/") => {
            let configured = model.strip_prefix("oxil/").unwrap_or(model);
            if let Some(live) = running_model
                && configured != live
            {
                return (
                    "needs repair",
                    format!("configured for {configured}, server runs {live}"),
                );
            }
            ("connected", format!("default model {model}"))
        }
        Some(_) => (
            "connected",
            format!(
                "provider registered (active default: {})",
                if model.is_empty() { "unset" } else { model }
            ),
        ),
    }
}

/// Configures `OpenCode` to use `oxil` while backing up the original config once.
pub fn setup_opencode(ep: &ServerEndpoint) -> Result<(), String> {
    let path = opencode_config_path();
    let mut root: Map<String, Value> = if path.is_file() {
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let parsed: Value = serde_json::from_str(&raw).map_err(|e| {
            format!(
                "{} is not plain JSON ({e}); remove comments/trailing commas or edit manually",
                path.display()
            )
        })?;
        parsed
            .as_object()
            .cloned()
            .ok_or_else(|| format!("{} root must be a JSON object", path.display()))?
    } else {
        Map::new()
    };

    if path.is_file() && root.get("provider").and_then(|p| p.get("oxil")).is_none() {
        backup_once("opencode", &path)?;
    }

    root.entry("$schema".to_owned())
        .or_insert_with(|| Value::String("https://opencode.ai/config.json".to_owned()));

    let providers = root
        .entry("provider".to_owned())
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .ok_or_else(|| format!("'provider' in {} must be a JSON object", path.display()))?;

    let model_entry = build_ai_sdk_model_entry(ep);

    let mut models = Map::new();
    models.insert(ep.model_id.clone(), model_entry);
    providers.insert(
        "oxil".to_owned(),
        json!({
            "npm": "@ai-sdk/openai-compatible",
            "name": "oxil (Apple Silicon)",
            "options": { "baseURL": format!("{}/v1", ep.base_url), "apiKey": "oxil" },
            "models": models
        }),
    );
    root.insert(
        "model".to_owned(),
        Value::String(format!("oxil/{}", ep.model_id)),
    );

    write_json_atomic(&path, &Value::Object(root))?;
    sync_opencode_recent_model(&ep.model_id);
    Ok(())
}

/// Keeps `OpenCode`'s TUI recent-model selector in sync when switching `oxil` checkpoints.
fn sync_opencode_recent_model(model_id: &str) {
    let state_path = home_dir()
        .join(".local")
        .join("state")
        .join("opencode")
        .join("model.json");
    if !state_path.is_file() {
        return;
    }
    let Ok(raw) = fs::read_to_string(&state_path) else {
        return;
    };
    let Ok(mut val) = serde_json::from_str::<Value>(&raw) else {
        return;
    };
    let Some(obj) = val.as_object_mut() else {
        return;
    };
    let recent = obj
        .entry("recent".to_owned())
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Some(arr) = recent.as_array_mut() {
        arr.retain(|entry| {
            !(entry.get("providerID").and_then(Value::as_str) == Some("oxil")
                && entry.get("modelID").and_then(Value::as_str) == Some(model_id))
        });
        arr.insert(0, json!({ "providerID": "oxil", "modelID": model_id }));
        let _ = write_json_atomic(&state_path, &val);
    }
}

/// Removes `oxil` from `OpenCode`'s config and restores the prior default model from backup.
pub fn disconnect_opencode() -> Result<Vec<String>, String> {
    let path = opencode_config_path();
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw =
        fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut root = serde_json::from_str::<Value>(&raw)
        .map_err(|e| {
            format!(
                "{} is not plain JSON ({e}); edit it manually",
                path.display()
            )
        })?
        .as_object()
        .cloned()
        .ok_or_else(|| format!("{} root must be a JSON object", path.display()))?;

    let backup = read_json_backup("opencode");
    let mut changed = Vec::new();

    if let Some(prov) = root.get_mut("provider").and_then(Value::as_object_mut)
        && prov.remove("oxil").is_some()
    {
        changed.push("removed provider.oxil".to_owned());
        if prov.is_empty() && backup.as_ref().and_then(|b| b.get("provider")).is_none() {
            root.remove("provider");
        }
    }

    if root
        .get("model")
        .and_then(Value::as_str)
        .is_some_and(|m| m.starts_with("oxil/"))
    {
        if let Some(prev) = backup
            .as_ref()
            .and_then(|b| b.get("model"))
            .and_then(Value::as_str)
            .filter(|m| !m.starts_with("oxil/"))
        {
            root.insert("model".to_owned(), Value::String(prev.to_owned()));
            changed.push(format!("restored model={prev}"));
        } else {
            root.remove("model");
            changed.push("cleared oxil default model".to_owned());
        }
    }

    if !changed.is_empty() {
        write_json_atomic(&path, &Value::Object(root))?;
    }
    let _ = fs::remove_file(backup_path("opencode"));
    Ok(changed)
}

/// Builds the shared `@ai-sdk/openai-compatible` model metadata block for `OpenCode` and `Kilo Code`.
fn build_ai_sdk_model_entry(ep: &ServerEndpoint) -> Value {
    let mut input_modalities = vec![json!("text")];
    if ep.vision_loaded {
        input_modalities.push(json!("image"));
    }
    let lower = ep.model_id.to_ascii_lowercase();
    let is_m5 =
        lower.contains("nemochonk") || lower.contains("mistral5") || lower.contains("mistral-5");
    let is_glimmer = lower.contains("glimmer") || lower.contains("muse");
    let is_qwen3 = lower.contains("qwen3") && !lower.contains("qwen4");
    let is_qwen4 = lower.contains("qwen4");
    let (reasoning, variants) = if is_m5 {
        (
            true,
            Some(json!({
                "off":  { "reasoningEffort": "none", "reasoning_effort": "off",  "enable_thinking": false, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005 },
                "low":  { "reasoningEffort": "low",  "reasoning_effort": "low",  "enable_thinking": true,  "temperature": 1.0, "top_p": 1.0, "min_p": 0.005 },
                "high": { "reasoningEffort": "high", "reasoning_effort": "high", "enable_thinking": true,  "temperature": 1.0, "top_p": 1.0, "min_p": 0.005 },
                "max":  { "reasoningEffort": "max",  "reasoning_effort": "max",  "enable_thinking": true,  "temperature": 1.0, "top_p": 1.0, "min_p": 0.005 }
            })),
        )
    } else if is_glimmer {
        (
            true,
            Some(json!({
                "off":   { "reasoningEffort": "none",  "reasoning_effort": "off",   "enable_thinking": false, "temperature": 1.0, "top_p": 0.95, "top_k": 64 },
                "low":   { "reasoningEffort": "low",   "reasoning_effort": "low",   "enable_thinking": true,  "temperature": 1.0, "top_p": 0.95, "top_k": 64 },
                "high":  { "reasoningEffort": "high",  "reasoning_effort": "high",  "enable_thinking": true,  "temperature": 1.0, "top_p": 0.95, "top_k": 64 },
                "xhigh": { "reasoningEffort": "xhigh", "reasoning_effort": "xhigh", "enable_thinking": true,  "temperature": 1.0, "top_p": 0.95, "top_k": 64 }
            })),
        )
    } else if is_qwen3 {
        (
            true,
            Some(json!({
                "off":   { "reasoningEffort": "none",  "reasoning_effort": "off",   "enable_thinking": false, "temperature": 0.7, "top_p": 0.8,  "top_k": 20 },
                "low":   { "reasoningEffort": "low",   "reasoning_effort": "low",   "enable_thinking": true,  "temperature": 0.6, "top_p": 0.95, "top_k": 20 },
                "high":  { "reasoningEffort": "high",  "reasoning_effort": "high",  "enable_thinking": true,  "temperature": 0.6, "top_p": 0.95, "top_k": 20 },
                "xhigh": { "reasoningEffort": "xhigh", "reasoning_effort": "xhigh", "enable_thinking": true,  "temperature": 0.6, "top_p": 0.95, "top_k": 20 }
            })),
        )
    } else if is_qwen4 {
        (
            true,
            Some(json!({
                "off":   { "reasoningEffort": "none",  "reasoning_effort": "off",   "enable_thinking": false, "temperature": 0.7, "top_p": 0.8,  "top_k": 20, "presence_penalty": 1.5 },
                "low":   { "reasoningEffort": "low",   "reasoning_effort": "low",   "enable_thinking": true,  "temperature": 1.0, "top_p": 0.95, "top_k": 20 },
                "high":  { "reasoningEffort": "high",  "reasoning_effort": "high",  "enable_thinking": true,  "temperature": 1.0, "top_p": 0.95, "top_k": 20 },
                "xhigh": { "reasoningEffort": "xhigh", "reasoning_effort": "xhigh", "enable_thinking": true,  "temperature": 1.0, "top_p": 0.95, "top_k": 20 }
            })),
        )
    } else {
        (false, None)
    };
    let mut entry = serde_json::Map::new();
    entry.insert("name".to_owned(), json!(format!("{} (oxil)", ep.model_id)));
    entry.insert("tool_call".to_owned(), json!(true));
    entry.insert("reasoning".to_owned(), json!(reasoning));
    entry.insert("attachment".to_owned(), json!(ep.vision_loaded));
    entry.insert(
        "modalities".to_owned(),
        json!({ "input": input_modalities, "output": ["text"] }),
    );
    entry.insert(
        "limit".to_owned(),
        json!({ "context": ep.context_length, "output": 65536 }),
    );
    if let Some(v) = variants {
        entry.insert("variants".to_owned(), v);
    }
    Value::Object(entry)
}

/// Writes an isolated `Kilo Code` config file (`KILO_CONFIG`), leaving user config untouched.
pub fn setup_kilo(ep: &ServerEndpoint) -> Result<PathBuf, String> {
    let path = kilo_config_path();
    let cfg = json!({
        "$schema": "https://app.kilo.ai/config.json",
        "provider": {
            "oxil": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "oxil (Apple Silicon)",
                "options": { "baseURL": format!("{}/v1", ep.base_url), "apiKey": "oxil" },
                "models": {
                    ep.model_id.clone(): build_ai_sdk_model_entry(ep)
                }
            }
        },
        "model": format!("oxil/{}", ep.model_id)
    });
    write_json_atomic(&path, &cfg)?;
    Ok(path)
}

/// Isolation strategy supported by the installed `Cline` CLI binary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClineIsolation {
    /// Cline CLI v2+ supporting `--config <dir>` on both `auth` and main invocations.
    ConfigFlag(PathBuf),
    /// Older Cline CLI v1.x using `CLINE_DIR=<dir>` environment isolation.
    EnvDir(PathBuf),
}

/// Probes whether the installed `cline` CLI supports `--config` (v2+) or falls back to `CLINE_DIR`.
pub fn detect_cline_isolation(cline_bin: &Path) -> ClineIsolation {
    let dir = cline_config_dir();
    let supports_flag = Command::new(cline_bin)
        .args(["auth", "--help"])
        .output()
        .is_ok_and(|out| {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            text.contains("--config")
        });
    if supports_flag {
        ClineIsolation::ConfigFlag(dir)
    } else {
        ClineIsolation::EnvDir(dir)
    }
}

/// Configures an isolated `Cline` profile under `~/.cache/oxil/cline` via `cline auth`.
pub fn setup_cline(cline_bin: &Path, ep: &ServerEndpoint) -> Result<ClineIsolation, String> {
    let iso = detect_cline_isolation(cline_bin);
    let base_v1 = format!("{}/v1", ep.base_url);
    let mut cmd = Command::new(cline_bin);
    cmd.arg("auth");
    let dir = match &iso {
        ClineIsolation::ConfigFlag(d) => {
            fs::create_dir_all(d).map_err(|e| format!("cannot create {}: {e}", d.display()))?;
            cmd.args(["--config", &d.to_string_lossy()]);
            d
        }
        ClineIsolation::EnvDir(d) => {
            fs::create_dir_all(d).map_err(|e| format!("cannot create {}: {e}", d.display()))?;
            cmd.env("CLINE_DIR", d);
            d
        }
    };
    let out = cmd
        .args([
            "-p",
            "openai",
            "-k",
            "oxil",
            "-m",
            &ep.model_id,
            "-b",
            &base_v1,
        ])
        .output()
        .map_err(|e| format!("failed to run cline auth: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!(
            "cline auth failed (profile {}):\n{stdout}{stderr}\n\
             Tip: upgrade Cline CLI (`npm i -g cline@latest`) or run `oxil launch editor` for the VS Code extension.",
            dir.display()
        ));
    }
    Ok(iso)
}

fn read_json_backup(tool: &str) -> Option<Value> {
    let raw = fs::read_to_string(backup_path(tool)).ok()?;
    serde_json::from_str(&raw).ok()
}

pub(crate) fn write_json_atomic(path: &Path, val: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let body = serde_json::to_string_pretty(val)
        .map_err(|e| format!("JSON serialization error: {e}"))?
        + "\n";
    let tmp = path.with_extension("json.oxil.tmp");
    fs::write(&tmp, body).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("cannot rename {}: {e}", path.display()))
}
