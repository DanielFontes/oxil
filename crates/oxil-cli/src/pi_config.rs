//! Reversible JSON config setup and inspection for the `Pi` coding agent (`~/.pi/agent/models.json`).
//!
//! Preserves all existing user providers and settings while registering/updating the `oxil`
//! OpenAI-compatible provider (`api = "openai-completions"`, `baseUrl = "<server>/v1"`).

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::client::ServerEndpoint;
use crate::configs::{backup_once, backup_path, write_json_atomic};
use crate::discover::{expand_tilde, home_dir};

/// Returns the canonical `Pi` models config path (`$PI_CODING_AGENT_DIR/models.json` or `~/.pi/agent/models.json`).
pub fn pi_models_path() -> PathBuf {
    if let Ok(dir) = std::env::var("PI_CODING_AGENT_DIR")
        && !dir.trim().is_empty()
    {
        return expand_tilde(dir.trim()).join("models.json");
    }
    home_dir().join(".pi").join("agent").join("models.json")
}

/// Inspects `Pi`'s current connection state to `oxil`.
pub fn inspect_pi(base_url: &str, running_model: Option<&str>) -> (&'static str, String) {
    inspect_pi_at(&pi_models_path(), base_url, running_model)
}

fn inspect_pi_at(
    path: &Path,
    base_url: &str,
    running_model: Option<&str>,
) -> (&'static str, String) {
    let Ok(raw) = fs::read_to_string(path) else {
        return ("not connected", "oxil pi connects it".to_owned());
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return (
            "needs repair",
            format!("{} is not valid JSON", path.display()),
        );
    };
    let Some(prov) = val.pointer("/providers/oxil") else {
        return ("not connected", "oxil pi connects it".to_owned());
    };
    let want_url = format!("{base_url}/v1");
    let got_url = prov.get("baseUrl").and_then(Value::as_str).unwrap_or("");
    if got_url != want_url {
        return (
            "needs repair",
            format!("points at {got_url} (server is {want_url})"),
        );
    }
    let configured_model = prov
        .pointer("/models/0/id")
        .and_then(Value::as_str)
        .unwrap_or("");
    if let Some(live) = running_model
        && !configured_model.is_empty()
        && configured_model != live
    {
        return (
            "needs repair",
            format!("configured for {configured_model}, server runs {live}"),
        );
    }
    let label = if configured_model.is_empty() {
        "oxil"
    } else {
        configured_model
    };
    ("connected", format!("provider oxil ({label})"))
}

/// Registers or updates the `oxil` provider in `Pi`'s `models.json` with a one-time backup.
pub fn setup_pi(ep: &ServerEndpoint) -> Result<(), String> {
    let path = pi_models_path();
    setup_pi_at(&path, ep, true)
}

fn setup_pi_at(path: &Path, ep: &ServerEndpoint, create_backup: bool) -> Result<(), String> {
    let mut root: Map<String, Value> = if path.is_file() {
        let raw =
            fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let parsed: Value = serde_json::from_str(&raw)
            .map_err(|e| format!("{} is not valid JSON ({e}); edit manually", path.display()))?;
        parsed
            .as_object()
            .cloned()
            .ok_or_else(|| format!("{} root must be a JSON object", path.display()))?
    } else {
        Map::new()
    };

    if create_backup
        && path.is_file()
        && root.get("providers").and_then(|p| p.get("oxil")).is_none()
    {
        backup_once("pi", path)?;
    }

    let providers = root
        .entry("providers".to_owned())
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .ok_or_else(|| format!("'providers' in {} must be a JSON object", path.display()))?;

    let inputs = if ep.vision_loaded {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };
    let max_tokens = (ep.context_length / 4).clamp(4096, 16_384);

    providers.insert(
        "oxil".to_owned(),
        json!({
            "baseUrl": format!("{}/v1", ep.base_url),
            "api": "openai-completions",
            "apiKey": "oxil",
            "models": [
                {
                    "id": ep.model_id,
                    "name": format!("{} (oxil)", ep.model_id),
                    "reasoning": true,
                    "input": inputs,
                    "contextWindow": ep.context_length,
                    "maxTokens": max_tokens
                }
            ]
        }),
    );

    write_json_atomic(path, &Value::Object(root))
}

/// Removes the `oxil` provider from `Pi`'s `models.json` while keeping all other providers intact.
pub fn disconnect_pi() -> Result<Vec<String>, String> {
    let path = pi_models_path();
    let changed = disconnect_pi_at(&path)?;
    let _ = fs::remove_file(backup_path("pi"));
    Ok(changed)
}

fn disconnect_pi_at(path: &Path) -> Result<Vec<String>, String> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw =
        fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut root = serde_json::from_str::<Value>(&raw)
        .map_err(|e| format!("{} is not valid JSON ({e}); edit manually", path.display()))?
        .as_object()
        .cloned()
        .ok_or_else(|| format!("{} root must be a JSON object", path.display()))?;

    let mut changed = Vec::new();
    if let Some(provs) = root.get_mut("providers").and_then(Value::as_object_mut)
        && provs.remove("oxil").is_some()
    {
        changed.push("removed providers.oxil".to_owned());
    }
    if !changed.is_empty() {
        write_json_atomic(path, &Value::Object(root))?;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_ep(model: &str, vision: bool) -> ServerEndpoint {
        ServerEndpoint {
            base_url: "http://127.0.0.1:8080".to_owned(),
            model_id: model.to_owned(),
            context_length: 262_144,
            vision_loaded: vision,
        }
    }

    #[test]
    fn pi_setup_preserves_existing_providers_and_disconnects_cleanly() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("oxil-pi-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = dir.join("models.json");
        fs::write(
            &path,
            r#"{"providers":{"anthropic":{"baseUrl":"https://api.anthropic.com","api":"anthropic","models":[]}}}"#,
        )
        .map_err(|e| e.to_string())?;

        assert_eq!(
            inspect_pi_at(&path, "http://127.0.0.1:8080", None).0,
            "not connected"
        );

        let ep = sample_ep("Mistral-5-OXIL-Lite", true);
        setup_pi_at(&path, &ep, false)?;

        let (state, detail) =
            inspect_pi_at(&path, "http://127.0.0.1:8080", Some("Mistral-5-OXIL-Lite"));
        assert_eq!(state, "connected");
        assert!(detail.contains("Mistral-5-OXIL-Lite"));

        let (stale_state, _) = inspect_pi_at(&path, "http://127.0.0.1:8080", Some("Other-Model"));
        assert_eq!(stale_state, "needs repair");

        let parsed: Value =
            serde_json::from_str(&fs::read_to_string(&path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        assert!(parsed.pointer("/providers/anthropic").is_some());
        assert_eq!(
            parsed
                .pointer("/providers/oxil/api")
                .and_then(Value::as_str),
            Some("openai-completions")
        );
        assert_eq!(
            parsed
                .pointer("/providers/oxil/models/0/input")
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(2)
        );

        let changed = disconnect_pi_at(&path)?;
        assert_eq!(changed, vec!["removed providers.oxil"]);
        let after: Value =
            serde_json::from_str(&fs::read_to_string(&path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        assert!(after.pointer("/providers/anthropic").is_some());
        assert!(after.pointer("/providers/oxil").is_none());

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
