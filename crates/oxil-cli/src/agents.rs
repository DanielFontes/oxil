//! Coding-agent and desktop-app launcher execution (`oxil launch`, `oxil code`, `oxil disconnect`).

use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::agent_kind::AgentKind;
use crate::client::{self, ServerEndpoint};
use crate::configs;
use crate::configs_extra;
use crate::discover::{find_macos_app, find_tool_bin};
use crate::pi_config;
use crate::plan::{IsolatedConfig, LaunchPlan, build_launch_plan};
use crate::server::{self, ServerConfig};
use crate::vibe_config;

/// Prints all supported coding agents and desktop apps with local status.
pub fn cmd_launch_list(cfg: &ServerConfig) {
    let health = client::get_health(&cfg.host, cfg.port).ok();
    let running_model = health.as_ref().and_then(|h| h.loaded_model.as_deref());
    let base = cfg.base_url();
    if let Some(m) = running_model {
        println!("oxil-server: running at {base}/v1 (model: {m})\n");
    } else if health.is_some() {
        println!("oxil-server: running at {base}/v1\n");
    } else {
        println!("oxil-server: stopped (a launch starts it automatically at {base}/v1)\n");
    }
    for kind in AgentKind::ALL {
        let (state, detail) = inspect_agent(kind, &base, running_model);
        println!(
            "  {:<17} {:<17} {:<14} {detail}",
            kind.slug(),
            kind.display_name(),
            state
        );
    }
    println!(
        "\nRun `oxil launch <tool>` to start, or `oxil disconnect <opencode|vibe|pi|openclaw|hermes>` to restore config."
    );
}

/// Starts `oxil-server` if needed, configures/env-wires `tool`, and execs the agent or app.
pub fn cmd_launch(
    cfg: &ServerConfig,
    tool: &str,
    rest: &[String],
    dry_run: bool,
) -> Result<(), String> {
    if tool.eq_ignore_ascii_case("list") {
        cmd_launch_list(cfg);
        return Ok(());
    }
    let Some(kind) = AgentKind::parse(tool) else {
        return Err(format!(
            "unknown tool '{tool}'. Run `oxil launch list` to see supported agents and apps."
        ));
    };

    if kind == AgentKind::Editor {
        let ep = resolve_endpoint_or_dry(cfg, dry_run)?;
        configs_extra::print_editor_settings(&ep);
        return Ok(());
    }

    let Some(exe) = resolve_target_path(kind) else {
        return Err(format!(
            "{} is not installed.\nInstall: {}",
            kind.display_name(),
            kind.install_hint()
        ));
    };

    if kind.macos_app_names().is_empty()
        && rest.len() == 1
        && matches!(rest[0].as_str(), "-h" | "--help")
        && !dry_run
    {
        let err = Command::new(&exe).args(rest).exec();
        return Err(format!("failed to exec {}: {err}", exe.display()));
    }

    let ep = resolve_endpoint_or_dry(cfg, dry_run)?;
    let isolated = prepare_agent_config(kind, &exe, &ep, dry_run)?;
    let plan = build_launch_plan(kind, &exe, &ep, rest, isolated.as_ref());

    if dry_run {
        print_dry_run(kind, &plan);
        return Ok(());
    }

    let mut cmd = Command::new(&plan.program);
    cmd.args(&plan.args);
    if kind == AgentKind::OpenWebui {
        let webui_dir = crate::discover::state_dir().join("open-webui");
        let _ = std::fs::create_dir_all(&webui_dir);
        if std::env::var_os("DATA_DIR").is_none() {
            cmd.env("DATA_DIR", &webui_dir);
        }
        cmd.current_dir(&webui_dir);
    } else if let Ok(cwd) = std::env::current_dir() {
        cmd.env("PWD", cwd);
    }
    for k in &plan.env_remove {
        cmd.env_remove(k);
    }
    for (k, v) in &plan.env_set {
        cmd.env(k, v);
    }
    let err = cmd.exec();
    Err(format!("failed to exec {}: {err}", plan.program.display()))
}

/// Restores the original user config for a config-backed agent (`opencode`, `vibe`, `pi`, `openclaw`, `hermes`).
pub fn cmd_disconnect(tool: &str) -> Result<(), String> {
    let changed = match tool.to_ascii_lowercase().as_str() {
        "opencode" | "opencode-desktop" | "openwork" => configs::disconnect_opencode()?,
        "vibe" | "mistral-vibe" | "mistralvibe" => vibe_config::disconnect_vibe()?,
        "pi" | "pi-coding-agent" => pi_config::disconnect_pi()?,
        "openclaw" => {
            let bin = find_tool_bin("openclaw", Some("OPENCLAW_BIN"))
                .ok_or_else(|| "openclaw is not installed on PATH".to_owned())?;
            configs_extra::disconnect_openclaw(&bin)
        }
        "hermes" => {
            let bin = find_tool_bin("hermes", Some("HERMES_BIN"))
                .ok_or_else(|| "hermes is not installed on PATH".to_owned())?;
            configs_extra::disconnect_hermes(&bin)
        }
        other => {
            return Err(format!(
                "'{other}' does not modify user config files (or is unknown). \
                 Disconnect applies to: opencode, vibe, pi, openclaw, hermes."
            ));
        }
    };
    if changed.is_empty() {
        println!("{tool} is not connected to oxil; nothing to change.");
    } else {
        println!("Disconnected {tool} from oxil: {}.", changed.join(", "));
    }
    Ok(())
}

fn inspect_agent(
    kind: AgentKind,
    base: &str,
    running_model: Option<&str>,
) -> (&'static str, String) {
    if kind == AgentKind::Editor {
        return (
            "ready",
            "oxil launch editor (VS Code, Roo, Continue, Zed)".to_owned(),
        );
    }
    if resolve_target_path(kind).is_none() {
        return ("not installed", kind.install_hint().to_owned());
    }
    match kind {
        AgentKind::Opencode | AgentKind::OpencodeDesktop | AgentKind::Openwork => {
            configs::inspect_opencode(base, running_model)
        }
        AgentKind::Vibe => vibe_config::inspect_vibe(base, running_model),
        AgentKind::Pi => pi_config::inspect_pi(base, running_model),
        AgentKind::Openclaw => configs_extra::inspect_openclaw(base, running_model),
        AgentKind::Hermes => configs_extra::inspect_hermes(base, running_model),
        _ => ("ready", format!("oxil launch {}", kind.slug())),
    }
}

fn resolve_target_path(kind: AgentKind) -> Option<PathBuf> {
    if !kind.macos_app_names().is_empty() {
        return find_macos_app(kind.macos_app_names(), kind.bin_env_var());
    }
    kind.binary_name()
        .and_then(|b| find_tool_bin(b, kind.bin_env_var()))
}

fn resolve_endpoint_or_dry(cfg: &ServerConfig, dry_run: bool) -> Result<ServerEndpoint, String> {
    if dry_run && !server::server_healthy(cfg) {
        let model_id = cfg
            .model_dir
            .as_ref()
            .and_then(|p| {
                crate::discover::normalize_checkpoint_path(p)
                    .ok()
                    .or_else(|| Some(p.clone()))
            })
            .and_then(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .map(ToOwned::to_owned)
            })
            .unwrap_or_else(|| "Qwen4-35B-A3B-MLX-4bit".to_owned());
        return Ok(ServerEndpoint {
            base_url: cfg.base_url(),
            model_id,
            context_length: 1_048_576,
            vision_loaded: true,
        });
    }
    server::ensure_running(cfg)
}

fn prepare_agent_config(
    kind: AgentKind,
    exe: &Path,
    ep: &ServerEndpoint,
    dry_run: bool,
) -> Result<Option<IsolatedConfig>, String> {
    if dry_run {
        return Ok(match kind {
            AgentKind::Kilo => Some(IsolatedConfig::KiloFile(configs::kilo_config_path())),
            AgentKind::Cline => Some(IsolatedConfig::Cline(configs::detect_cline_isolation(exe))),
            _ => None,
        });
    }
    match kind {
        AgentKind::Opencode | AgentKind::OpencodeDesktop | AgentKind::Openwork => {
            configs::setup_opencode(ep).map(|()| None)
        }
        AgentKind::Vibe => vibe_config::setup_vibe(ep).map(|()| None),
        AgentKind::Pi => pi_config::setup_pi(ep).map(|()| None),
        AgentKind::Kilo => configs::setup_kilo(ep).map(|p| Some(IsolatedConfig::KiloFile(p))),
        AgentKind::Cline => configs::setup_cline(exe, ep).map(|i| Some(IsolatedConfig::Cline(i))),
        AgentKind::Openclaw => configs_extra::setup_openclaw(exe, ep).map(|()| None),
        AgentKind::Hermes => configs_extra::setup_hermes(exe, ep).map(|()| None),
        AgentKind::CherryStudio | AgentKind::Msty => {
            configs_extra::print_desktop_app_guide(kind.display_name(), ep);
            Ok(None)
        }
        AgentKind::Claude
        | AgentKind::Copilot
        | AgentKind::Aider
        | AgentKind::Openhands
        | AgentKind::OpenWebui
        | AgentKind::Editor => Ok(None),
    }
}

fn print_dry_run(kind: AgentKind, plan: &LaunchPlan) {
    println!("tool: {}", kind.display_name());
    println!("exec: {}", plan.program.display());
    if !plan.args.is_empty() {
        println!("args: {}", plan.args.join(" "));
    }
    for k in &plan.env_remove {
        println!("unset: {k}");
    }
    for (k, v) in &plan.env_set {
        println!("env: {k}={v}");
    }
}
