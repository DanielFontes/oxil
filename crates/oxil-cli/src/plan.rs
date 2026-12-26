//! Deterministic process & environment launch plans for every supported agent and desktop app.

use std::path::{Path, PathBuf};

use crate::agent_kind::AgentKind;
use crate::client::ServerEndpoint;
use crate::configs::ClineIsolation;

/// Concrete process execution plan constructed before calling `exec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchPlan {
    /// Target executable path.
    pub program: PathBuf,
    /// Arguments passed to `program`.
    pub args: Vec<String>,
    /// Environment variables set for the launched agent.
    pub env_set: Vec<(String, String)>,
    /// Cloud/conflicting environment variables removed for local routing.
    pub env_remove: Vec<String>,
}

/// Optional isolated config path or strategy returned by `prepare_agent_config`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IsolatedConfig {
    /// Isolated `KILO_CONFIG` file path.
    KiloFile(PathBuf),
    /// Isolated `Cline` profile (`--config` flag on v2+, `CLINE_DIR` on v1).
    Cline(ClineIsolation),
}

/// Builds the exact command & environment plan for launching `kind` against `ep`.
pub fn build_launch_plan(
    kind: AgentKind,
    exe: &Path,
    ep: &ServerEndpoint,
    rest: &[String],
    isolated: Option<&IsolatedConfig>,
) -> LaunchPlan {
    let base_v1 = format!("{}/v1", ep.base_url);
    let mut env_set = Vec::new();
    let mut env_remove = Vec::new();
    let mut args = Vec::new();

    match kind {
        AgentKind::Claude => {
            push_claude_env(ep, &mut env_set, &mut env_remove);
            args.extend(rest.iter().cloned());
        }
        AgentKind::Vibe => push_vibe_plan(rest, &mut args, &mut env_set, &mut env_remove),
        AgentKind::Pi => push_pi_plan(ep, rest, &mut args),
        AgentKind::Copilot => push_copilot_plan(&base_v1, ep, rest, &mut args, &mut env_set),
        AgentKind::Aider => push_aider_plan(&base_v1, ep, rest, &mut args, &mut env_set),
        AgentKind::Cline => {
            if let Some(IsolatedConfig::Cline(iso)) = isolated {
                match iso {
                    ClineIsolation::ConfigFlag(dir) => {
                        args.extend(["--config".to_owned(), dir.to_string_lossy().into_owned()]);
                    }
                    ClineIsolation::EnvDir(dir) => {
                        env_set.push(("CLINE_DIR".to_owned(), dir.to_string_lossy().into_owned()));
                    }
                }
            }
            args.extend(rest.iter().cloned());
        }
        AgentKind::Kilo => {
            if let Some(IsolatedConfig::KiloFile(cfg_file)) = isolated {
                env_set.push((
                    "KILO_CONFIG".to_owned(),
                    cfg_file.to_string_lossy().into_owned(),
                ));
            }
            args.extend(rest.iter().cloned());
        }
        AgentKind::Openhands => {
            for (k, v) in [
                ("LLM_MODEL", format!("openai/{}", ep.model_id)),
                ("LLM_BASE_URL", base_v1),
                ("LLM_API_KEY", "oxil".to_owned()),
                ("OPENHANDS_SUPPRESS_BANNER", "1".to_owned()),
            ] {
                env_set.push((k.to_owned(), v));
            }
            args.push("--override-with-envs".to_owned());
            args.extend(rest.iter().cloned());
        }
        AgentKind::OpenWebui => push_open_webui_plan(&base_v1, rest, &mut args, &mut env_set),
        AgentKind::OpencodeDesktop
        | AgentKind::Openwork
        | AgentKind::CherryStudio
        | AgentKind::Msty => {
            args.extend(["-a".to_owned(), exe.to_string_lossy().into_owned()]);
            args.extend(rest.iter().cloned());
        }
        AgentKind::Opencode | AgentKind::Openclaw | AgentKind::Hermes | AgentKind::Editor => {
            args.extend(rest.iter().cloned());
        }
    }

    let program = if kind.macos_app_names().is_empty() {
        exe.to_path_buf()
    } else {
        PathBuf::from("/usr/bin/open")
    };

    let no_proxy = merged_loopback_no_proxy();
    env_set.push(("NO_PROXY".to_owned(), no_proxy.clone()));
    env_set.push(("no_proxy".to_owned(), no_proxy));

    LaunchPlan {
        program,
        args,
        env_set,
        env_remove,
    }
}

fn push_claude_env(
    ep: &ServerEndpoint,
    env_set: &mut Vec<(String, String)>,
    env_remove: &mut Vec<String>,
) {
    for k in [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
    ] {
        env_remove.push(k.to_owned());
    }
    for (k, v) in [
        ("ANTHROPIC_BASE_URL", ep.base_url.clone()),
        ("ANTHROPIC_AUTH_TOKEN", "oxil".to_owned()),
        ("ANTHROPIC_MODEL", ep.model_id.clone()),
        ("ANTHROPIC_SMALL_FAST_MODEL", ep.model_id.clone()),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", ep.model_id.clone()),
        ("ANTHROPIC_DEFAULT_SONNET_MODEL", ep.model_id.clone()),
        ("ANTHROPIC_DEFAULT_OPUS_MODEL", ep.model_id.clone()),
        (
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
            ep.context_length.to_string(),
        ),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1".to_owned()),
        ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0".to_owned()),
        ("API_TIMEOUT_MS", "3600000".to_owned()),
    ] {
        env_set.push((k.to_owned(), v));
    }
    // Intentionally leave `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS` unset: setting it to `1`
    // strips the `advanced-tool-use-2025-11-20` beta header and silently disables `ToolSearch`
    // / `defer_loading`, causing Claude Code to dump every MCP tool schema (~100K+ tokens) into
    // every turn. `oxil-server` natively handles `defer_loading`, `tool_reference`, and ignores
    // unknown Anthropic beta fields (`context_management`, `safeguards`, `thinking.display`).
    if std::env::var_os("ENABLE_TOOL_SEARCH").is_none() {
        env_set.push(("ENABLE_TOOL_SEARCH".to_owned(), "true".to_owned()));
    }
}

/// Pure-local `Mistral Vibe` launch plan (`vibe` CLI).
///
/// Strips `MISTRAL_API_KEY` from the child process so Vibe's background utility helper never leaks
/// title/worktree side-calls to Mistral Cloud, disables background title generation (which defaults
/// to `true` in Vibe 3.x), and translates a leading directory path (e.g. `oxil vibe ~/proj`) into
/// `--workdir <dir>` since Vibe's positional argument is an initial prompt.
///
/// Intentionally does NOT force `VIBE_ACTIVE_MODEL=oxil` in the child environment: `setup_vibe`
/// already sets `active_model = "oxil"` in `config.toml`, and pinning the env var (which has
/// higher priority than `user_layer`) would block interactive `/model` switching between `oxil`,
/// `oxil-fast`, and `oxil-max`.
fn push_vibe_plan(
    rest: &[String],
    args: &mut Vec<String>,
    env_set: &mut Vec<(String, String)>,
    env_remove: &mut Vec<String>,
) {
    env_remove.push("MISTRAL_API_KEY".to_owned());
    if std::env::var_os("VIBE_SESSION_LOGGING__GENERATE_TITLES").is_none() {
        env_set.push((
            "VIBE_SESSION_LOGGING__GENERATE_TITLES".to_owned(),
            "false".to_owned(),
        ));
    }
    // Disable Vibe 3.x forced Mistral OIDC login migration modal when a legacy `~/.vibe/.env`
    // API key exists — OXIL runs 100% locally and never needs Mistral Cloud sign-in.
    if std::env::var_os("VIBE_CLI_OIDC_MIGRATION_MODE").is_none() {
        env_set.push(("VIBE_CLI_OIDC_MIGRATION_MODE".to_owned(), "off".to_owned()));
    }
    if std::env::var_os("VIBE_CLI_OIDC_MIGRATION_ENABLED").is_none() {
        env_set.push(("VIBE_CLI_OIDC_MIGRATION_ENABLED".to_owned(), "0".to_owned()));
    }
    let has_workdir = rest
        .iter()
        .any(|a| a == "--workdir" || a.starts_with("--workdir="));
    if !has_workdir
        && let Some(first) = rest.first()
        && !first.starts_with('-')
        && Path::new(first).is_dir()
    {
        args.push("--workdir".to_owned());
        args.push(first.clone());
        args.extend(rest[1..].iter().cloned());
    } else {
        args.extend(rest.iter().cloned());
    }
}

/// Local `Pi` coding agent launch plan (`pi` CLI, Issue #70).
///
/// Targets the `oxil` provider registered in `~/.pi/agent/models.json` via `--provider oxil` and
/// `--model <active-model>` unless the user explicitly overrides those flags.
fn push_pi_plan(ep: &ServerEndpoint, rest: &[String], args: &mut Vec<String>) {
    let has_provider = rest
        .iter()
        .any(|a| a == "--provider" || a.starts_with("--provider="));
    let has_model = rest
        .iter()
        .any(|a| a == "--model" || a.starts_with("--model="));
    if !has_provider {
        args.extend(["--provider".to_owned(), "oxil".to_owned()]);
    }
    if !has_model {
        args.extend(["--model".to_owned(), ep.model_id.clone()]);
    }
    args.extend(rest.iter().cloned());
}

/// BYOK provider env vars for the `GitHub Copilot CLI` (`copilot`), mirroring the
/// `COPILOT_PROVIDER_*` / `COPILOT_MODEL` contract documented by `copilot help providers-env`.
///
/// Only the prompt budget is pinned to the full server context (`COPILOT_PROVIDER_MAX_PROMPT_TOKENS`);
/// no output cap is set, because oxil rejects requests where `prompt_tokens + max_tokens` exceeds the
/// context window, and a full-length output budget would overflow for any prompt. Copilot's default
/// output limit then applies, which is well within oxil's `>= 128K` contexts.
fn push_copilot_plan(
    base_v1: &str,
    ep: &ServerEndpoint,
    rest: &[String],
    args: &mut Vec<String>,
    env_set: &mut Vec<(String, String)>,
) {
    for (k, v) in [
        ("COPILOT_PROVIDER_BASE_URL", base_v1.to_owned()),
        ("COPILOT_PROVIDER_TYPE", "openai".to_owned()),
        ("COPILOT_PROVIDER_API_KEY", "oxil".to_owned()),
        ("COPILOT_MODEL", ep.model_id.clone()),
        (
            "COPILOT_PROVIDER_MAX_PROMPT_TOKENS",
            ep.context_length.to_string(),
        ),
    ] {
        env_set.push((k.to_owned(), v));
    }
    if ep.vision_loaded {
        env_set.push(("COPILOT_PROVIDER_VISION".to_owned(), "true".to_owned()));
    }
    args.extend(rest.iter().cloned());
}

fn push_aider_plan(
    base_v1: &str,
    ep: &ServerEndpoint,
    rest: &[String],
    args: &mut Vec<String>,
    env_set: &mut Vec<(String, String)>,
) {
    for (k, v) in [
        ("OPENAI_BASE_URL", base_v1.to_owned()),
        ("OPENAI_API_BASE", base_v1.to_owned()),
        ("OPENAI_API_KEY", "oxil".to_owned()),
    ] {
        env_set.push((k.to_owned(), v));
    }
    args.extend([
        "--model".to_owned(),
        format!("openai/{}", ep.model_id),
        "--no-show-model-warnings".to_owned(),
        "--edit-format".to_owned(),
        "diff".to_owned(),
        "--set-env".to_owned(),
        format!("OPENAI_BASE_URL={base_v1}"),
        "--set-env".to_owned(),
        format!("OPENAI_API_BASE={base_v1}"),
        "--set-env".to_owned(),
        "OPENAI_API_KEY=oxil".to_owned(),
    ]);
    args.extend(rest.iter().cloned());
}

fn push_open_webui_plan(
    base_v1: &str,
    rest: &[String],
    args: &mut Vec<String>,
    env_set: &mut Vec<(String, String)>,
) {
    for (k, v) in [
        ("OPENAI_API_BASE_URL", base_v1.to_owned()),
        ("OPENAI_API_KEY", "oxil".to_owned()),
        ("ENABLE_OPENAI_API", "True".to_owned()),
        ("ENABLE_OLLAMA_API", "False".to_owned()),
    ] {
        env_set.push((k.to_owned(), v));
    }
    let has_subcmd = rest
        .first()
        .is_some_and(|a| matches!(a.as_str(), "serve" | "dev" | "main"));
    if !has_subcmd {
        args.push("serve".to_owned());
        if !rest.iter().any(|a| a == "--host") {
            args.extend(["--host".to_owned(), "127.0.0.1".to_owned()]);
        }
        if !rest.iter().any(|a| a == "--port" || a == "-p") {
            args.extend(["--port".to_owned(), "3000".to_owned()]);
        }
    }
    args.extend(rest.iter().cloned());
}

/// Ensures loopback traffic (`127.0.0.1`, `localhost`, `::1`) bypasses any corporate `HTTP_PROXY`.
fn merged_loopback_no_proxy() -> String {
    let existing = std::env::var("NO_PROXY")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("no_proxy").ok().filter(|s| !s.is_empty()))
        .unwrap_or_default();
    let mut entries: Vec<String> = existing
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    for required in ["127.0.0.1", "localhost", "::1"] {
        if !entries.iter().any(|e| e.eq_ignore_ascii_case(required)) {
            entries.push(required.to_owned());
        }
    }
    entries.join(",")
}

#[cfg(test)]
mod pi_plan_tests {
    use super::*;

    #[test]
    fn pi_launch_plan_injects_oxil_provider_and_model_unless_overridden() {
        let ep = ServerEndpoint {
            base_url: "http://127.0.0.1:8080".to_owned(),
            model_id: "Mistral-5-OXIL-Lite".to_owned(),
            context_length: 262_144,
            vision_loaded: false,
        };
        let plan = build_launch_plan(
            AgentKind::Pi,
            Path::new("/usr/local/bin/pi"),
            &ep,
            &["--print".to_owned()],
            None,
        );
        assert_eq!(
            plan.args,
            vec![
                "--provider",
                "oxil",
                "--model",
                "Mistral-5-OXIL-Lite",
                "--print"
            ]
        );

        let custom = build_launch_plan(
            AgentKind::Pi,
            Path::new("/usr/local/bin/pi"),
            &ep,
            &["--provider".to_owned(), "custom".to_owned()],
            None,
        );
        assert_eq!(
            custom.args,
            vec!["--model", "Mistral-5-OXIL-Lite", "--provider", "custom"]
        );
    }
}
