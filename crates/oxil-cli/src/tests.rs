//! Unit tests for `oxil-cli` launch plans, reversible configs, and backup parsers.

use std::fs;
use std::path::Path;
use std::sync::Mutex;

use clap::Parser;

use crate::agent_kind::AgentKind;
use crate::client::ServerEndpoint;
use crate::configs::{
    ClineIsolation, disconnect_opencode, opencode_config_path, setup_kilo, setup_opencode,
};
use crate::configs_extra::{parse_hermes_model_yaml, read_openclaw_backup_primary};
use crate::plan::{IsolatedConfig, build_launch_plan};
use crate::{Cli, Commands};

pub(crate) static ENV_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn splash_m1_is_forwarded_to_server() {
    for action in ["start", "restart", "serve"] {
        let cli = Cli::parse_from(["oxil", action, "--splash-m1"]);
        assert!(matches!(
            cli.command,
            Commands::Start { extra } | Commands::Restart { extra } | Commands::Serve { extra }
                if extra == ["--splash-m1"]
        ));
    }
}

fn sample_ep() -> ServerEndpoint {
    ServerEndpoint {
        base_url: "http://127.0.0.1:8080".to_owned(),
        model_id: "Qwen4-35B-A3B-MLX-4bit".to_owned(),
        context_length: 1_048_576,
        vision_loaded: true,
    }
}

#[test]
fn claude_plan_strips_cloud_keys_and_sets_anthropic_vars() {
    let ep = sample_ep();
    let plan = build_launch_plan(
        AgentKind::Claude,
        Path::new("/usr/local/bin/claude"),
        &ep,
        &["-p".to_owned(), "hello".to_owned()],
        None,
    );
    assert!(plan.env_remove.contains(&"ANTHROPIC_API_KEY".to_owned()));
    assert!(
        plan.env_remove
            .contains(&"CLAUDE_CODE_USE_BEDROCK".to_owned())
    );
    assert!(plan.env_set.contains(&(
        "ANTHROPIC_BASE_URL".to_owned(),
        "http://127.0.0.1:8080".to_owned()
    )));
    assert!(plan.env_set.contains(&(
        "ANTHROPIC_MODEL".to_owned(),
        "Qwen4-35B-A3B-MLX-4bit".to_owned()
    )));
    assert!(plan.env_set.contains(&(
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS".to_owned(),
        "1048576".to_owned()
    )));
    assert!(
        plan.env_set
            .contains(&("CLAUDE_CODE_ATTRIBUTION_HEADER".to_owned(), "0".to_owned()))
    );
    assert!(
        !plan
            .env_set
            .iter()
            .any(|(k, _)| k == "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"),
        "disabling experimental betas suppresses advanced-tool-use and turns off ToolSearch"
    );
    if std::env::var_os("ENABLE_TOOL_SEARCH").is_none() {
        assert!(
            plan.env_set
                .contains(&("ENABLE_TOOL_SEARCH".to_owned(), "true".to_owned()))
        );
    }
    assert!(
        plan.env_set
            .iter()
            .any(|(k, v)| k == "NO_PROXY" && v.contains("127.0.0.1") && v.contains("localhost"))
    );
    assert_eq!(plan.args, vec!["-p", "hello"]);
}

#[test]
fn vibe_plan_strips_mistral_cloud_key_and_maps_leading_dir_to_workdir() {
    let ep = sample_ep();
    let dir = std::env::temp_dir().to_string_lossy().into_owned();
    let plan_dir = build_launch_plan(
        AgentKind::Vibe,
        Path::new("/Users/test/.local/bin/vibe"),
        &ep,
        &[dir.clone(), "--auto-approve".to_owned()],
        None,
    );
    assert!(plan_dir.env_remove.contains(&"MISTRAL_API_KEY".to_owned()));
    assert!(
        !plan_dir
            .env_set
            .iter()
            .any(|(k, _)| k == "VIBE_ACTIVE_MODEL"),
        "VIBE_ACTIVE_MODEL must not be pinned so interactive /model switching stays unblocked"
    );
    if std::env::var_os("VIBE_SESSION_LOGGING__GENERATE_TITLES").is_none() {
        assert!(plan_dir.env_set.contains(&(
            "VIBE_SESSION_LOGGING__GENERATE_TITLES".to_owned(),
            "false".to_owned()
        )));
    }
    assert_eq!(plan_dir.args, vec!["--workdir", &dir, "--auto-approve"]);

    let plan_prompt = build_launch_plan(
        AgentKind::Vibe,
        Path::new("/Users/test/.local/bin/vibe"),
        &ep,
        &["-p".to_owned(), "Explain this repo".to_owned()],
        None,
    );
    assert_eq!(plan_prompt.args, vec!["-p", "Explain this repo"]);
}

#[test]
fn copilot_plan_sets_byok_env_vars_and_passes_trailing_args() {
    let ep = sample_ep();
    let plan = build_launch_plan(
        AgentKind::Copilot,
        Path::new("/opt/homebrew/bin/copilot"),
        &ep,
        &["-p".to_owned(), "hello".to_owned()],
        None,
    );
    assert!(plan.env_set.contains(&(
        "COPILOT_PROVIDER_BASE_URL".to_owned(),
        "http://127.0.0.1:8080/v1".to_owned()
    )));
    assert!(
        plan.env_set
            .contains(&("COPILOT_PROVIDER_TYPE".to_owned(), "openai".to_owned()))
    );
    assert!(
        plan.env_set
            .contains(&("COPILOT_PROVIDER_API_KEY".to_owned(), "oxil".to_owned()))
    );
    assert!(plan.env_set.contains(&(
        "COPILOT_MODEL".to_owned(),
        "Qwen4-35B-A3B-MLX-4bit".to_owned()
    )));
    assert!(plan.env_set.contains(&(
        "COPILOT_PROVIDER_MAX_PROMPT_TOKENS".to_owned(),
        "1048576".to_owned()
    )));
    // No output cap: oxil rejects `prompt_tokens + max_tokens > context`, so a full-length
    // output budget would overflow for any prompt; copilot's default output limit applies.
    assert!(
        !plan
            .env_set
            .iter()
            .any(|(k, _)| k == "COPILOT_PROVIDER_MAX_OUTPUT_TOKENS")
    );
    assert!(
        plan.env_set
            .contains(&("COPILOT_PROVIDER_VISION".to_owned(), "true".to_owned()))
    );
    assert!(
        plan.env_set
            .iter()
            .any(|(k, v)| k == "NO_PROXY" && v.contains("127.0.0.1") && v.contains("localhost"))
    );
    assert_eq!(plan.args, vec!["-p", "hello"]);

    // Text-only endpoints must not advertise vision to the Copilot CLI.
    let text_ep = ServerEndpoint {
        vision_loaded: false,
        ..sample_ep()
    };
    let text_plan = build_launch_plan(
        AgentKind::Copilot,
        Path::new("/opt/homebrew/bin/copilot"),
        &text_ep,
        &[],
        None,
    );
    assert!(
        !text_plan
            .env_set
            .iter()
            .any(|(k, _)| k == "COPILOT_PROVIDER_VISION")
    );
}

#[test]
fn aider_plan_sets_diff_format_and_override_env_flags() {
    let ep = sample_ep();
    let plan = build_launch_plan(
        AgentKind::Aider,
        Path::new("/opt/homebrew/bin/aider"),
        &ep,
        &["--message".to_owned(), "fix".to_owned()],
        None,
    );
    assert!(
        plan.args
            .contains(&"openai/Qwen4-35B-A3B-MLX-4bit".to_owned())
    );
    assert!(plan.args.contains(&"diff".to_owned()));
    assert!(
        plan.args
            .contains(&"OPENAI_BASE_URL=http://127.0.0.1:8080/v1".to_owned())
    );
    assert_eq!(plan.args.last().map(String::as_str), Some("fix"));
}

#[test]
fn cline_kilo_openhands_webui_and_desktop_plans_stay_clean() {
    let ep = sample_ep();
    let cline_v2 = build_launch_plan(
        AgentKind::Cline,
        Path::new("/usr/local/bin/cline"),
        &ep,
        &[],
        Some(&IsolatedConfig::Cline(ClineIsolation::ConfigFlag(
            Path::new("/tmp/oxil-cline").to_path_buf(),
        ))),
    );
    assert_eq!(cline_v2.args, vec!["--config", "/tmp/oxil-cline"]);

    let cline_v1 = build_launch_plan(
        AgentKind::Cline,
        Path::new("/usr/local/bin/cline"),
        &ep,
        &[],
        Some(&IsolatedConfig::Cline(ClineIsolation::EnvDir(
            Path::new("/tmp/oxil-cline").to_path_buf(),
        ))),
    );
    assert_eq!(cline_v1.args, Vec::<String>::new());
    assert!(
        cline_v1
            .env_set
            .contains(&("CLINE_DIR".to_owned(), "/tmp/oxil-cline".to_owned()))
    );

    let kilo = build_launch_plan(
        AgentKind::Kilo,
        Path::new("/usr/local/bin/kilo"),
        &ep,
        &[],
        Some(&IsolatedConfig::KiloFile(
            Path::new("/tmp/kilo.json").to_path_buf(),
        )),
    );
    assert!(
        kilo.env_set
            .contains(&("KILO_CONFIG".to_owned(), "/tmp/kilo.json".to_owned()))
    );

    let oh = build_launch_plan(
        AgentKind::Openhands,
        Path::new("/usr/local/bin/openhands"),
        &ep,
        &[],
        None,
    );
    assert_eq!(oh.args, vec!["--override-with-envs"]);
    assert!(oh.env_set.contains(&(
        "LLM_MODEL".to_owned(),
        "openai/Qwen4-35B-A3B-MLX-4bit".to_owned()
    )));

    let webui = build_launch_plan(
        AgentKind::OpenWebui,
        Path::new("/usr/local/bin/open-webui"),
        &ep,
        &[],
        None,
    );
    assert_eq!(
        webui.args,
        vec!["serve", "--host", "127.0.0.1", "--port", "3000"]
    );
    assert!(webui.env_set.contains(&(
        "OPENAI_API_BASE_URL".to_owned(),
        "http://127.0.0.1:8080/v1".to_owned()
    )));

    let desk = build_launch_plan(
        AgentKind::OpencodeDesktop,
        Path::new("/Applications/OpenCode.app"),
        &ep,
        &[],
        None,
    );
    assert_eq!(desk.program, Path::new("/usr/bin/open"));
    assert_eq!(desk.args, vec!["-a", "/Applications/OpenCode.app"]);

    let cherry = build_launch_plan(
        AgentKind::CherryStudio,
        Path::new("/Applications/Cherry Studio.app"),
        &ep,
        &[],
        None,
    );
    assert_eq!(cherry.program, Path::new("/usr/bin/open"));
    assert_eq!(cherry.args, vec!["-a", "/Applications/Cherry Studio.app"]);

    let msty = build_launch_plan(
        AgentKind::Msty,
        Path::new("/Applications/Msty.app"),
        &ep,
        &[],
        None,
    );
    assert_eq!(msty.program, Path::new("/usr/bin/open"));
    assert_eq!(msty.args, vec!["-a", "/Applications/Msty.app"]);
}

#[test]
fn openclaw_and_hermes_backup_parsers_extract_prior_settings() {
    let tmp = std::env::temp_dir().join(format!("oxil-claw-bak-{}.json", std::process::id()));
    assert!(
        fs::write(
            &tmp,
            r#"{"agents":{"defaults":{"model":{"primary":"anthropic/claude-sonnet-4"}}}}"#
        )
        .is_ok()
    );
    assert_eq!(
        read_openclaw_backup_primary(&tmp).as_deref(),
        Some("anthropic/claude-sonnet-4")
    );
    let _ = fs::remove_file(&tmp);

    let yaml = "model:\n  provider: openrouter\n  base_url: https://openrouter.ai/api/v1\n  default: anthropic/claude\nother:\n  provider: ignored\n";
    let parsed = parse_hermes_model_yaml(yaml);
    assert_eq!(
        parsed.get("provider").map(String::as_str),
        Some("openrouter")
    );
    assert_eq!(
        parsed.get("default").map(String::as_str),
        Some("anthropic/claude")
    );
}

#[test]
fn opencode_connect_and_disconnect_restores_original_user_config() {
    let _guard = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tmp = std::env::temp_dir().join(format!("oxil-cli-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let state = tmp.join("state");
    // SAFETY: Serialized by `ENV_LOCK` within this test module.
    #[allow(unsafe_code)]
    unsafe {
        std::env::set_var("HOME", &tmp);
        std::env::set_var("OXIL_STATE_DIR", &state);
    }

    let cfg_path = opencode_config_path();
    assert!(fs::create_dir_all(cfg_path.parent().unwrap_or(&tmp)).is_ok());
    assert!(
        fs::write(
            &cfg_path,
            r#"{"provider":{"anthropic":{"name":"Anthropic"}},"model":"anthropic/claude-sonnet"}"#
        )
        .is_ok()
    );

    let ep = sample_ep();
    assert!(setup_opencode(&ep).is_ok());
    let connected = fs::read_to_string(&cfg_path).unwrap_or_default();
    assert!(connected.contains("oxil/Qwen4-35B-A3B-MLX-4bit"));
    assert!(connected.contains("1048576"));
    assert!(connected.contains("Anthropic"));
    assert!(connected.contains("\"presence_penalty\": 1.5"));

    let kilo_path = setup_kilo(&ep);
    assert!(kilo_path.is_ok_and(|p| p.is_file()));

    let m5_ep = ServerEndpoint {
        base_url: "http://127.0.0.1:8080".to_owned(),
        model_id: "NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP".to_owned(),
        context_length: 1_048_576,
        vision_loaded: false,
    };
    let m5_kilo = setup_kilo(&m5_ep).unwrap_or_default();
    let m5_raw = fs::read_to_string(&m5_kilo).unwrap_or_default();
    assert!(m5_raw.contains("\"off\""));
    assert!(m5_raw.contains("\"max\""));
    assert!(m5_raw.contains("\"enable_thinking\": false"));
    assert!(m5_raw.contains("\"attachment\": false"));

    let m5_lite_ep = ServerEndpoint {
        base_url: "http://127.0.0.1:8080".to_owned(),
        model_id: "Mistral-5-OXIL-Lite".to_owned(),
        context_length: 1_048_576,
        vision_loaded: true,
    };
    let m5_lite_raw =
        fs::read_to_string(setup_kilo(&m5_lite_ep).unwrap_or_default()).unwrap_or_default();
    assert!(m5_lite_raw.contains("\"reasoning\": true"));
    assert!(m5_lite_raw.contains("\"max\""));
    assert!(m5_lite_raw.contains("\"min_p\": 0.005"));
    assert!(m5_lite_raw.contains("\"attachment\": true"));

    let glimmer_ep = ServerEndpoint {
        base_url: "http://127.0.0.1:8080".to_owned(),
        model_id: "Muse-Glimmer-1.5-30B-MLX-4bit".to_owned(),
        context_length: 131_072,
        vision_loaded: false,
    };
    let glimmer_raw =
        fs::read_to_string(setup_kilo(&glimmer_ep).unwrap_or_default()).unwrap_or_default();
    assert!(glimmer_raw.contains("\"top_k\": 64"));
    assert!(!glimmer_raw.contains("\"presence_penalty\""));

    let qwen3_ep = ServerEndpoint {
        base_url: "http://127.0.0.1:8080".to_owned(),
        model_id: "Qwen3-4B-MLX-4bit".to_owned(),
        context_length: 131_072,
        vision_loaded: false,
    };
    let qwen3_raw =
        fs::read_to_string(setup_kilo(&qwen3_ep).unwrap_or_default()).unwrap_or_default();
    assert!(qwen3_raw.contains("\"temperature\": 0.6"));
    assert!(qwen3_raw.contains("\"top_k\": 20"));

    let llama_ep = ServerEndpoint {
        base_url: "http://127.0.0.1:8080".to_owned(),
        model_id: "Llama-3.3-70B-Instruct".to_owned(),
        context_length: 131_072,
        vision_loaded: false,
    };
    let llama_raw =
        fs::read_to_string(setup_kilo(&llama_ep).unwrap_or_default()).unwrap_or_default();
    assert!(llama_raw.contains("\"reasoning\": false"));
    assert!(!llama_raw.contains("\"variants\""));

    let changed = disconnect_opencode().unwrap_or_default();
    assert_ne!(changed, Vec::<String>::new());
    let restored = fs::read_to_string(&cfg_path).unwrap_or_default();
    assert!(restored.contains("anthropic/claude-sonnet"));
    assert!(!restored.contains("\"oxil\""));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn user_config_set_load_unset_and_reset_roundtrip() {
    let _guard = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let tmp = std::env::temp_dir().join(format!("oxil-usercfg-{}.json", std::process::id()));
    let _ = fs::remove_file(&tmp);
    // SAFETY: Serialized by `ENV_LOCK` within this test module.
    #[allow(unsafe_code)]
    unsafe {
        std::env::set_var("OXIL_CONFIG_PATH", &tmp);
    }

    assert!(crate::user_config::cmd_set("kv_quant", "bf16").is_ok());
    assert!(crate::user_config::cmd_set("reasoning", "max").is_ok());
    assert_eq!(crate::user_config::load().reasoning.as_deref(), Some("max"));
    assert!(crate::user_config::cmd_set("reasoning", "high").is_ok());
    assert!(crate::user_config::cmd_set("temperature", "0.85").is_ok());
    assert!(crate::user_config::cmd_set("presence_penalty", "1.5").is_ok());
    assert!(crate::user_config::cmd_set("presence_penalty", "5.0").is_err());
    assert!(crate::user_config::cmd_set("kv_quant", "invalid").is_err());

    let loaded = crate::user_config::load();
    assert_eq!(loaded.kv_quant.as_deref(), Some("bf16"));
    assert_eq!(loaded.reasoning.as_deref(), Some("high"));
    assert!(loaded.temperature.is_some_and(|t| (t - 0.85).abs() < 1e-5));
    assert!(
        loaded
            .presence_penalty
            .is_some_and(|p| (p - 1.5).abs() < 1e-5)
    );

    assert!(crate::user_config::cmd_unset("temperature").is_ok());
    assert!(crate::user_config::cmd_unset("presence_penalty").is_ok());
    assert!(crate::user_config::load().temperature.is_none());
    assert!(crate::user_config::load().presence_penalty.is_none());

    assert!(crate::user_config::cmd_reset().is_ok());
    assert!(!tmp.exists());
    // SAFETY: Serialized by `ENV_LOCK`.
    #[allow(unsafe_code)]
    unsafe {
        std::env::remove_var("OXIL_CONFIG_PATH");
    }
}

#[test]
fn launch_preserves_trailing_tool_flags_without_swallowing_port() {
    let parsed = Cli::try_parse_from([
        "oxil",
        "--port",
        "8081",
        "launch",
        "open-webui",
        "--port",
        "13000",
    ]);
    assert!(parsed.is_ok());
    if let Ok(cli) = parsed {
        assert_eq!(cli.common.port, Some(8081));
        match cli.command {
            Commands::Launch { tool, rest, .. } => {
                assert_eq!(tool, "open-webui");
                assert_eq!(rest, vec!["--port", "13000"]);
            }
            other => assert_eq!(format!("{other:?}"), "Launch"),
        }
    }
}

#[test]
fn parses_doctor_models_cache_ask_bench_and_watch_subcommands() {
    assert!(Cli::try_parse_from(["oxil", "doctor"]).is_ok());
    assert!(Cli::try_parse_from(["oxil", "models"]).is_ok());
    assert!(Cli::try_parse_from(["oxil", "models", "use", "oq4e", "--no-restart"]).is_ok());
    assert!(Cli::try_parse_from(["oxil", "models", "pull", "qwen4", "--dry-run"]).is_ok());
    assert!(Cli::try_parse_from(["oxil", "cache"]).is_ok());
    assert!(Cli::try_parse_from(["oxil", "cache", "clear", "--restart"]).is_ok());
    assert!(
        Cli::try_parse_from(["oxil", "status", "--watch", "--interval", "2", "--once"]).is_ok()
    );
    assert!(Cli::try_parse_from(["oxil", "bench", "--quick", "--markdown"]).is_ok());
    let ask = Cli::try_parse_from([
        "oxil",
        "ask",
        "--reasoning",
        "high",
        "--image",
        "screen.png",
        "--raw",
        "explain",
        "this",
    ]);
    assert!(ask.is_ok());
    if let Ok(cli) = ask {
        match cli.command {
            Commands::Ask {
                images,
                reasoning,
                raw,
                prompt,
                ..
            } => {
                assert_eq!(images.len(), 1);
                assert_eq!(reasoning.as_deref(), Some("high"));
                assert!(raw);
                assert_eq!(prompt, vec!["explain", "this"]);
            }
            other => assert_eq!(format!("{other:?}"), "Ask"),
        }
    }
}

#[test]
fn agent_kind_slug_round_trips_through_parse() {
    const ALL: [AgentKind; 15] = [
        AgentKind::Opencode,
        AgentKind::OpencodeDesktop,
        AgentKind::Claude,
        AgentKind::Copilot,
        AgentKind::Aider,
        AgentKind::Cline,
        AgentKind::Kilo,
        AgentKind::Openhands,
        AgentKind::Openclaw,
        AgentKind::Hermes,
        AgentKind::Openwork,
        AgentKind::OpenWebui,
        AgentKind::CherryStudio,
        AgentKind::Msty,
        AgentKind::Editor,
    ];
    for kind in ALL {
        assert_eq!(AgentKind::parse(kind.slug()), Some(kind), "{}", kind.slug());
    }
}

#[test]
fn agent_kind_parse_accepts_aliases_case_insensitively() {
    assert_eq!(AgentKind::parse("OpenCode"), Some(AgentKind::Opencode));
    assert_eq!(
        AgentKind::parse("OPENCODE-APP"),
        Some(AgentKind::OpencodeDesktop)
    );
    assert_eq!(AgentKind::parse("Claude-Code"), Some(AgentKind::Claude));
    assert_eq!(AgentKind::parse("kilocode"), Some(AgentKind::Kilo));
    assert_eq!(AgentKind::parse("webui"), Some(AgentKind::OpenWebui));
    assert_eq!(AgentKind::parse("cherry"), Some(AgentKind::CherryStudio));
    assert_eq!(AgentKind::parse("msty-studio"), Some(AgentKind::Msty));
    assert_eq!(AgentKind::parse("vscode"), Some(AgentKind::Editor));
    assert_eq!(AgentKind::parse("copilot"), Some(AgentKind::Copilot));
    assert_eq!(AgentKind::parse("copilot-cli"), Some(AgentKind::Copilot));
    assert_eq!(AgentKind::parse("gh-copilot"), Some(AgentKind::Copilot));
}

#[test]
fn agent_kind_parse_rejects_unknown_tokens() {
    assert_eq!(AgentKind::parse(""), None);
    assert_eq!(AgentKind::parse("unknown-tool"), None);
    assert_eq!(AgentKind::parse("opencodex"), None);
}

#[cfg(target_os = "macos")]
#[test]
fn native_macos_host_probes_succeed_without_path_dependency() {
    let ram = crate::discover::unified_ram_bytes();
    assert!(
        ram.is_some_and(|b| b >= 4 * 1024 * 1024 * 1024),
        "expected unified_ram_bytes >= 4 GiB, got {ram:?}"
    );
    let chip = crate::discover::sysctl_string("machdep.cpu.brand_string");
    assert!(
        chip.as_deref().is_some_and(|s| !s.is_empty()),
        "expected non-empty CPU brand string, got {chip:?}"
    );
    let model = crate::discover::sysctl_string("hw.model");
    assert!(
        model.as_deref().is_some_and(|s| !s.is_empty()),
        "expected non-empty hw.model, got {model:?}"
    );
    let os = crate::discover::macos_version();
    assert!(
        os.as_deref().is_some_and(|s| s.contains('.')),
        "expected dotted macOS version, got {os:?}"
    );
}

#[test]
fn bench_cli_parses_long_and_context_and_rejects_quick_combo() -> Result<(), String> {
    let parsed = Cli::try_parse_from([
        "oxil",
        "bench",
        "--long",
        "--context",
        "128k",
        "--markdown",
        "--out-json",
        "/tmp/long.json",
    ])
    .map_err(|e| e.to_string())?;
    let Commands::Bench {
        quick,
        long,
        context,
        eval,
        share,
        dry_run,
        yes,
        with_diag,
        no_diag,
        leaderboard_url,
        markdown,
        out_json,
    } = parsed.command
    else {
        return Err("expected Bench command".to_owned());
    };
    assert!(
        !quick && long && markdown && !eval && !share && !dry_run && !yes && !with_diag && !no_diag
    );
    assert!(leaderboard_url.is_none());
    assert_eq!(context.as_deref(), Some("128k"));
    assert_eq!(out_json.as_deref(), Some(Path::new("/tmp/long.json")));

    let q_cli = Cli::try_parse_from([
        "oxil",
        "quantize",
        "/tmp/in",
        "/tmp/out",
        "--preset",
        "48gb",
        "--dry-run",
    ])
    .map_err(|e| e.to_string())?;
    assert!(matches!(
        q_cli.command,
        Commands::Quantize { dry_run: true, .. }
    ));

    let eval_share = Cli::try_parse_from(["oxil", "bench", "--eval", "--share", "--dry-run"])
        .map_err(|e| e.to_string())?;
    assert!(matches!(
        eval_share.command,
        Commands::Bench {
            eval: true,
            share: true,
            dry_run: true,
            ..
        }
    ));

    let conflict =
        Cli::try_parse_from(["oxil", "bench", "--quick", "--long"]).map_err(|e| e.to_string())?;
    let cfg = crate::server::ServerConfig::from_env(None, None, None, None, false, false);
    let Err(err) = crate::dispatch(&cfg, conflict.command) else {
        return Err("expected error for --quick + --long".to_owned());
    };
    assert!(err.contains("--quick") && err.contains("--long"));

    let conflict_ctx = Cli::try_parse_from(["oxil", "bench", "--quick", "--context", "64k"])
        .map_err(|e| e.to_string())?;
    let Err(err_ctx) = crate::dispatch(&cfg, conflict_ctx.command) else {
        return Err("expected error for --quick + --context".to_owned());
    };
    assert!(err_ctx.contains("--quick") && err_ctx.contains("--context"));
    Ok(())
}

#[test]
fn vibe_launch_plan_disables_oidc_login_modal_and_strips_cloud_key() {
    let ep = ServerEndpoint {
        base_url: "http://127.0.0.1:8080".to_owned(),
        model_id: "Mistral-5-OXIL-Lite".to_owned(),
        context_length: 262_144,
        vision_loaded: false,
    };
    let plan = build_launch_plan(
        AgentKind::Vibe,
        Path::new("/usr/local/bin/vibe"),
        &ep,
        &[],
        None,
    );
    assert!(plan.env_remove.contains(&"MISTRAL_API_KEY".to_owned()));
    assert!(plan.env_set.contains(&(
        "VIBE_SESSION_LOGGING__GENERATE_TITLES".to_owned(),
        "false".to_owned()
    )));
    assert!(
        plan.env_set
            .contains(&("VIBE_CLI_OIDC_MIGRATION_MODE".to_owned(), "off".to_owned()))
    );
    assert!(
        plan.env_set
            .contains(&("VIBE_CLI_OIDC_MIGRATION_ENABLED".to_owned(), "0".to_owned()))
    );
}

#[test]
fn bench_warnings_surface_flight_recorder_bottlenecks() {
    let h = crate::client::HealthInfo {
        version: Some("0.2.10".to_owned()),
        loaded_model: Some("Muse-Glimmer-1.5-30B-MLX-4bit".to_owned()),
        architecture: Some("muse_glimmer".to_owned()),
        dflash_loaded: true,
        kv_mode: Some("q4_asym".to_owned()),
        decode_backend: Some("direct-metal3".to_owned()),
        max_context_tokens: Some(131_072),
        memory_pressure: Some("ok".to_owned()),
        diag: Some(crate::client::HealthDiag {
            working_set_bytes: 16u64 << 30,
            weight_residency_bytes: 17u64 << 30,
            metal4_fallback_reason: "working_set_cap".to_owned(),
            thermal_state: "serious".to_owned(),
            low_power_mode: true,
            cb_commits: 64,
            cb_mean_wait_ms: 42.0,
            cb_mean_gpu_ms: 6.0,
            cb_overhead_ms: 36.0,
            spec_mean_accept_len: Some(1.15),
            active_oxil_envs: vec!["OXIL_M4_FEEDBACK".to_owned()],
            ..crate::client::HealthDiag::default()
        }),
        ..crate::client::HealthInfo::default()
    };
    let warns = crate::bench_helpers::collect_bench_warnings(&h, 24, true);
    assert!(warns.iter().any(|w| w.contains("Low Power Mode")));
    assert!(warns.iter().any(|w| w.contains("thermal throttling")));
    assert!(warns.iter().any(|w| w.contains("commit/driver overhead")));
    assert!(warns.iter().any(|w| w.contains("working_set_cap")));
    assert!(
        warns
            .iter()
            .any(|w| w.contains("Low speculative acceptance"))
    );
    assert!(warns.iter().any(|w| w.contains("OXIL_M4_FEEDBACK")));
}
