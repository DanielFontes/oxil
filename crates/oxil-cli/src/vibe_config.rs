//! Reversible TOML config setup and inspection for `Mistral Vibe` (`~/.vibe/config.toml`).
//!
//! Preserves all existing user settings, comments, `[tools.*]` allowlists, MCP servers, and
//! non-`oxil` providers/models while managing the `oxil` provider (`backend = "generic"`,
//! `api_style = "openai"`, `reasoning_field_name = "reasoning_content"`) and model aliases
//! (`oxil`, plus `oxil-fast` and `oxil-max` for reasoning-capable models).

use std::fs;
use std::path::{Path, PathBuf};

use crate::client::ServerEndpoint;
use crate::configs::{backup_once, backup_path};
use crate::discover::{expand_tilde, home_dir};

const OXIL_VIBE_ALIASES: &[&str] = &["oxil", "oxil-fast", "oxil-max"];

/// Returns the canonical `Mistral Vibe` config file (`$VIBE_HOME/config.toml` or `~/.vibe/config.toml`).
pub fn vibe_config_path() -> PathBuf {
    if let Ok(home) = std::env::var("VIBE_HOME")
        && !home.trim().is_empty()
    {
        return expand_tilde(home.trim()).join("config.toml");
    }
    home_dir().join(".vibe").join("config.toml")
}

/// Inspects `Mistral Vibe`'s current connection state to `oxil`.
pub fn inspect_vibe(base_url: &str, running_model: Option<&str>) -> (&'static str, String) {
    let path = vibe_config_path();
    let Ok(raw) = fs::read_to_string(&path) else {
        return ("not connected", "oxil vibe connects it".to_owned());
    };
    let doc = TomlDoc::parse(&raw);
    let want_url = format!("{base_url}/v1");
    let oxil_provider = doc
        .sections
        .iter()
        .find(|s| s.kind() == SectionKind::Provider && s.str_field("name") == Some("oxil"));
    let Some(prov) = oxil_provider else {
        return ("not connected", "oxil vibe connects it".to_owned());
    };
    let api_base = prov.str_field("api_base").unwrap_or("");
    if api_base != want_url {
        return (
            "needs repair",
            format!("points at {api_base} (server is {want_url})"),
        );
    }
    let oxil_model = doc
        .sections
        .iter()
        .find(|s| s.kind() == SectionKind::Model && s.str_field("alias") == Some("oxil"))
        .and_then(|s| s.str_field("name"));
    let active = doc.header_str("active_model").unwrap_or("");
    if OXIL_VIBE_ALIASES.contains(&active) {
        if let (Some(live), Some(cfg_model)) = (running_model, oxil_model)
            && cfg_model != live
        {
            return (
                "needs repair",
                format!("configured for {cfg_model}, server runs {live}"),
            );
        }
        let target = oxil_model.unwrap_or("oxil");
        ("connected", format!("active model {active} ({target})"))
    } else {
        let label = if active.is_empty() { "unset" } else { active };
        (
            "connected",
            format!("provider registered (active: {label})"),
        )
    }
}

/// Configures `Mistral Vibe` (`~/.vibe/config.toml`) to talk natively to `oxil` with one-time backup.
pub fn setup_vibe(ep: &ServerEndpoint) -> Result<(), String> {
    let path = vibe_config_path();
    let raw = if path.is_file() {
        fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?
    } else {
        String::new()
    };
    let mut doc = TomlDoc::parse(&raw);
    let already_has_oxil = doc
        .sections
        .iter()
        .any(|s| s.kind() == SectionKind::Provider && s.str_field("name") == Some("oxil"));
    if path.is_file() && !already_has_oxil {
        backup_once("vibe", &path)?;
    }

    doc.set_header_str("active_model", "oxil");
    doc.sections.retain(|s| !is_oxil_section(s));

    let provider_sec = build_oxil_provider_section(&format!("{}/v1", ep.base_url));
    let model_secs = build_oxil_model_sections(ep);

    // Insert `[[providers]]` right after existing `[[providers]]` (or before first section).
    let prov_insert = doc
        .sections
        .iter()
        .rposition(|s| s.kind() == SectionKind::Provider)
        .map_or(0, |i| i + 1);
    doc.sections.insert(prov_insert, provider_sec);

    // Insert `[[models]]` right after existing `[[models]]` (or right after providers).
    let model_insert = doc
        .sections
        .iter()
        .rposition(|s| s.kind() == SectionKind::Model)
        .map_or(prov_insert + 1, |i| i + 1);
    for (offset, sec) in model_secs.into_iter().enumerate() {
        doc.sections.insert(model_insert + offset, sec);
    }

    write_text_atomic(&path, &doc.render())
}

/// Removes `oxil` provider/models from `~/.vibe/config.toml` and restores the original `active_model`.
pub fn disconnect_vibe() -> Result<Vec<String>, String> {
    let path = vibe_config_path();
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw =
        fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut doc = TomlDoc::parse(&raw);
    let mut changed = Vec::new();

    let prev_len = doc.sections.len();
    doc.sections.retain(|s| !is_oxil_section(s));
    let removed = prev_len.saturating_sub(doc.sections.len());
    if removed > 0 {
        changed.push(format!("removed {removed} oxil provider/model block(s)"));
    }

    let backup_active = fs::read_to_string(backup_path("vibe")).ok().and_then(|b| {
        TomlDoc::parse(&b)
            .header_str("active_model")
            .map(ToOwned::to_owned)
    });

    if doc
        .header_str("active_model")
        .is_some_and(|m| OXIL_VIBE_ALIASES.contains(&m))
    {
        if let Some(prev) = backup_active.filter(|m| !OXIL_VIBE_ALIASES.contains(&m.as_str())) {
            doc.set_header_str("active_model", &prev);
            changed.push(format!("restored active_model={prev}"));
        } else {
            doc.remove_header_key("active_model");
            changed.push("cleared oxil active_model".to_owned());
        }
    }

    if !changed.is_empty() {
        write_text_atomic(&path, &doc.render())?;
    }
    let _ = fs::remove_file(backup_path("vibe"));
    Ok(changed)
}

fn is_oxil_section(sec: &TomlSection) -> bool {
    match sec.kind() {
        SectionKind::Provider => sec.str_field("name") == Some("oxil"),
        SectionKind::Model => {
            sec.str_field("provider") == Some("oxil")
                || sec
                    .str_field("alias")
                    .is_some_and(|a| OXIL_VIBE_ALIASES.contains(&a))
        }
        SectionKind::Other => false,
    }
}

fn build_oxil_provider_section(api_base: &str) -> TomlSection {
    TomlSection {
        header: "[[providers]]".to_owned(),
        body: vec![
            r#"name = "oxil""#.to_owned(),
            format!(r#"api_base = "{}""#, escape_toml_str(api_base)),
            r#"api_key_env_var = """#.to_owned(),
            r#"api_style = "openai""#.to_owned(),
            r#"backend = "generic""#.to_owned(),
            r#"reasoning_field_name = "reasoning_content""#.to_owned(),
            "emits_finish_reason = true".to_owned(),
            "preserve_api_base = true".to_owned(),
        ],
    }
}

fn model_tuning(ep: &ServerEndpoint) -> (bool, f32, usize) {
    let lower = ep.model_id.to_ascii_lowercase();
    let is_m5 =
        lower.contains("nemochonk") || lower.contains("mistral5") || lower.contains("mistral-5");
    let is_qwen4 = lower.contains("qwen4");
    let is_glimmer = lower.contains("glimmer") || lower.contains("muse");
    let is_qwen3 = lower.contains("qwen3") && !is_qwen4;

    let (reasoning, temp) = if is_m5 || is_qwen4 || is_glimmer {
        (true, 1.0)
    } else if is_qwen3 {
        (true, 0.6)
    } else {
        (false, 0.2)
    };
    let compact = if ep.context_length >= 1_000_000 {
        800_000
    } else if ep.context_length >= 500_000 {
        400_000
    } else if ep.context_length >= 262_144 {
        200_000
    } else if ep.context_length >= 131_072 {
        96_000
    } else {
        (ep.context_length.saturating_mul(3) / 4).max(16_000)
    };
    (reasoning, temp, compact)
}

fn build_oxil_model_sections(ep: &ServerEndpoint) -> Vec<TomlSection> {
    let (reasoning, temp, compact) = model_tuning(ep);
    let specs: &[(&str, &str, &str)] = if reasoning {
        &[
            ("oxil", "high", ""),
            ("oxil-fast", "low", " · fast"),
            ("oxil-max", "max", " · max"),
        ]
    } else {
        &[("oxil", "off", "")]
    };
    let thinking_levels = if reasoning {
        r#"["off", "low", "high", "max"]"#
    } else {
        r#"["off"]"#
    };
    specs
        .iter()
        .map(|(alias, thinking, suffix)| {
            let display = format!("{} (oxil{suffix})", ep.model_id);
            TomlSection {
                header: "[[models]]".to_owned(),
                body: vec![
                    format!(r#"name = "{}""#, escape_toml_str(&ep.model_id)),
                    r#"provider = "oxil""#.to_owned(),
                    format!(r#"alias = "{alias}""#),
                    format!(r#"display_name = "{}""#, escape_toml_str(&display)),
                    format!("temperature = {temp:.1}"),
                    "input_price = 0.0".to_owned(),
                    "output_price = 0.0".to_owned(),
                    "cached_input_price = 0.0".to_owned(),
                    format!(r#"thinking = "{thinking}""#),
                    format!("thinking_levels = {thinking_levels}"),
                    format!("supports_images = {}", ep.vision_loaded),
                    format!("max_context_length = {}", ep.context_length),
                    format!("auto_compact_threshold = {compact}"),
                ],
            }
        })
        .collect()
}

fn escape_toml_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn parse_toml_kv_str<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let trimmed = line.trim();
    if trimmed.starts_with('#') {
        return None;
    }
    let (k, rest) = trimmed.split_once('=')?;
    if k.trim() != key {
        return None;
    }
    let val = rest.trim();
    if let Some(stripped) = val.strip_prefix('"') {
        let end = stripped.find('"')?;
        Some(&stripped[..end])
    } else if let Some(stripped) = val.strip_prefix('\'') {
        let end = stripped.find('\'')?;
        Some(&stripped[..end])
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SectionKind {
    Provider,
    Model,
    Other,
}

#[derive(Debug, Clone)]
struct TomlSection {
    header: String,
    body: Vec<String>,
}

impl TomlSection {
    fn kind(&self) -> SectionKind {
        match self.header.trim() {
            "[[providers]]" => SectionKind::Provider,
            "[[models]]" => SectionKind::Model,
            _ => SectionKind::Other,
        }
    }

    fn str_field(&self, key: &str) -> Option<&str> {
        self.body.iter().find_map(|l| parse_toml_kv_str(l, key))
    }
}

struct TomlDoc {
    header_lines: Vec<String>,
    sections: Vec<TomlSection>,
}

impl TomlDoc {
    fn parse(raw: &str) -> Self {
        let mut header_lines = Vec::new();
        let mut sections: Vec<TomlSection> = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            let is_table = (trimmed.starts_with("[[") && trimmed.ends_with("]]"))
                || (trimmed.starts_with('[')
                    && !trimmed.starts_with("[[")
                    && trimmed.ends_with(']')
                    && !trimmed.contains(',')
                    && !trimmed.contains('"'));
            if is_table {
                sections.push(TomlSection {
                    header: line.to_owned(),
                    body: Vec::new(),
                });
            } else if let Some(last) = sections.last_mut() {
                last.body.push(line.to_owned());
            } else {
                header_lines.push(line.to_owned());
            }
        }
        // Trim trailing blank lines inside sections so rendering emits uniform single blank separators.
        while header_lines.last().is_some_and(|l| l.trim().is_empty()) {
            header_lines.pop();
        }
        for sec in &mut sections {
            while sec.body.last().is_some_and(|l| l.trim().is_empty()) {
                sec.body.pop();
            }
        }
        Self {
            header_lines,
            sections,
        }
    }

    fn header_str(&self, key: &str) -> Option<&str> {
        self.header_lines
            .iter()
            .find_map(|l| parse_toml_kv_str(l, key))
    }

    fn set_header_str(&mut self, key: &str, val: &str) {
        let formatted = format!(r#"{key} = "{}""#, escape_toml_str(val));
        for line in &mut self.header_lines {
            let trimmed = line.trim();
            if !trimmed.starts_with('#')
                && trimmed
                    .split_once('=')
                    .is_some_and(|(k, _)| k.trim() == key)
            {
                *line = formatted;
                return;
            }
        }
        self.header_lines.insert(0, formatted);
    }

    fn remove_header_key(&mut self, key: &str) {
        self.header_lines.retain(|line| {
            let trimmed = line.trim();
            trimmed.starts_with('#') || trimmed.split_once('=').is_none_or(|(k, _)| k.trim() != key)
        });
    }

    fn render(&self) -> String {
        let mut out = String::new();
        for line in &self.header_lines {
            out.push_str(line);
            out.push('\n');
        }
        for sec in &self.sections {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&sec.header);
            out.push('\n');
            for line in &sec.body {
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    }
}

fn write_text_atomic(path: &Path, body: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, body).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("cannot replace {}: {e}", path.display())
    })
}

#[cfg(test)]
mod tests {
    use super::{TomlDoc, build_oxil_model_sections, build_oxil_provider_section, is_oxil_section};
    use crate::client::ServerEndpoint;

    #[test]
    fn toml_upsert_preserves_user_sections_and_disconnects_cleanly() {
        let orig = r#"active_model = "devstral-2"
textual_theme = "flexoki"

[[providers]]
name = "mistral"
api_base = "https://api.mistral.ai/v1"
api_key_env_var = "MISTRAL_API_KEY"
api_style = "openai"
backend = "mistral"

[[models]]
name = "mistral-vibe-cli-latest"
provider = "mistral"
alias = "devstral-2"
temperature = 0.2

[tools.bash]
allowlist = [
    "echo",
    "git status",
]
"#;
        let ep = ServerEndpoint {
            base_url: "http://127.0.0.1:8080".to_owned(),
            model_id: "Mistral-5-OXIL-Lite".to_owned(),
            context_length: 1_048_576,
            vision_loaded: true,
        };
        let mut doc = TomlDoc::parse(orig);
        doc.set_header_str("active_model", "oxil");
        doc.sections.retain(|s| !is_oxil_section(s));
        let prov_idx = doc
            .sections
            .iter()
            .rposition(|s| s.kind() == super::SectionKind::Provider)
            .map_or(0, |i| i + 1);
        doc.sections.insert(
            prov_idx,
            build_oxil_provider_section("http://127.0.0.1:8080/v1"),
        );
        let model_idx = doc
            .sections
            .iter()
            .rposition(|s| s.kind() == super::SectionKind::Model)
            .map_or(prov_idx + 1, |i| i + 1);
        for (i, sec) in build_oxil_model_sections(&ep).into_iter().enumerate() {
            doc.sections.insert(model_idx + i, sec);
        }
        let rendered = doc.render();
        assert!(rendered.contains(r#"active_model = "oxil""#));
        assert!(rendered.contains(r#"textual_theme = "flexoki""#));
        assert!(rendered.contains(r#"name = "oxil""#));
        assert!(rendered.contains(r#"reasoning_field_name = "reasoning_content""#));
        assert!(rendered.contains("preserve_api_base = true"));
        assert!(rendered.contains(r#"name = "Mistral-5-OXIL-Lite""#));
        assert!(rendered.contains(r#"alias = "oxil""#));
        assert!(rendered.contains(r#"alias = "oxil-fast""#));
        assert!(rendered.contains(r#"alias = "oxil-max""#));
        assert!(rendered.contains(r#"thinking_levels = ["off", "low", "high", "max"]"#));
        assert!(rendered.contains("supports_images = true"));
        assert!(rendered.contains("max_context_length = 1048576"));
        assert!(rendered.contains("auto_compact_threshold = 800000"));
        assert!(rendered.contains("[tools.bash]"));
        assert!(rendered.contains(r#""git status""#));

        // Disconnect strips oxil blocks while keeping original provider, model, and tools intact.
        let mut back = TomlDoc::parse(&rendered);
        back.sections.retain(|s| !is_oxil_section(s));
        back.set_header_str("active_model", "devstral-2");
        let restored = back.render();
        assert!(restored.contains(r#"active_model = "devstral-2""#));
        assert!(!restored.contains(r#"provider = "oxil""#));
        assert!(restored.contains(r#"name = "mistral""#));
        assert!(restored.contains("[tools.bash]"));
    }

    #[test]
    fn non_reasoning_model_emits_single_oxil_alias_with_thinking_off() {
        let ep = ServerEndpoint {
            base_url: "http://127.0.0.1:8080".to_owned(),
            model_id: "Llama-3.3-70B-Instruct".to_owned(),
            context_length: 131_072,
            vision_loaded: false,
        };
        let secs = build_oxil_model_sections(&ep);
        assert_eq!(secs.len(), 1);
        assert_eq!(secs[0].str_field("alias"), Some("oxil"));
        assert_eq!(secs[0].str_field("thinking"), Some("off"));
        assert!(
            secs[0]
                .body
                .iter()
                .any(|l| l == r#"thinking_levels = ["off"]"#)
        );
        assert!(secs[0].body.iter().any(|l| l == "supports_images = false"));
        assert!(
            secs[0]
                .body
                .iter()
                .any(|l| l == "max_context_length = 131072")
        );
        assert!(
            secs[0]
                .body
                .iter()
                .any(|l| l == "auto_compact_threshold = 96000")
        );
    }
}
