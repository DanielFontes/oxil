//! `oxil`: unified Apple Silicon CLI and coding-agent launcher for `oxil-server`.

mod agent_kind;
mod agents;
mod ask;
mod bench;
mod bench_eval;
mod bench_helpers;
mod bench_long;
mod bench_share;
mod cache;
mod checkpoint_info;
mod client;
mod configs;
mod configs_extra;
mod discover;
mod doctor;
mod gguf_pull;
mod mlx;
mod models;
mod notch;
mod pi_config;
mod plan;
mod profiles;
mod quantize;
mod server;
mod sse;
mod stats;
mod update;
mod upgrade;
mod user_config;
mod vibe_config;
mod watch;

#[cfg(test)]
mod tests;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand};

use crate::ask::AskOpts;
use crate::bench_helpers::BenchRunOpts;
use crate::quantize::QuantizeOpts;
use crate::server::ServerConfig;

/// Unified CLI for managing `oxil-server` and launching coding agents against it.
#[derive(Debug, Parser)]
#[command(
    name = "oxil",
    version,
    about = "Apple Silicon LLM/VLM server manager & coding-agent launcher"
)]
struct Cli {
    /// Common server connection / model options.
    #[command(flatten)]
    common: CommonOpts,

    /// Action to perform.
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Args)]
struct CommonOpts {
    /// Bind host (default: `$OXIL_HOST` or `127.0.0.1`).
    #[arg(long)]
    host: Option<String>,
    /// Bind port (default: `$OXIL_PORT` or `8080`).
    #[arg(long)]
    port: Option<u16>,
    /// MLX model directory override (default: `$OXIL_MODEL_DIR` or auto-discovered).
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Optional `DFlash2` draft checkpoint override (default: `$OXIL_DFLASH_DIR` or auto-discovered).
    #[arg(long)]
    dflash_dir: Option<PathBuf>,
    /// Disable `DFlash2` auto-discovery.
    #[arg(long)]
    no_dflash: bool,
    /// Disable bundled `MTP` head (`--no-mtp`; enables `DFlash2`-only mode saving ~0.5-1.6 GiB RAM).
    #[arg(long)]
    no_mtp: bool,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Start `oxil-server` in the background and wait until `/health` is ready.
    #[command(about = "Start oxil-server in the background and wait until /health is ready")]
    Start {
        /// Extra flags forwarded verbatim to `oxil-server`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
    /// Gracefully stop the background `oxil-server` (flushing `NVMe` SSD cache).
    #[command(about = "Gracefully stop the background oxil-server (flushing NVMe SSD cache)")]
    Stop,
    /// Restart the background `oxil-server`.
    #[command(about = "Restart the background oxil-server")]
    Restart {
        /// Extra flags forwarded verbatim to `oxil-server`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
    /// Show live status, loaded model, KV mode, drafter, and RAM usage.
    #[command(about = "Show live status, loaded model, KV mode, drafter, and RAM usage")]
    Status {
        /// Live refreshing TUI dashboard (`Ctrl+C` to quit).
        #[arg(long, short = 'w')]
        watch: bool,
        /// Refresh interval in seconds for `--watch` (default: `1`).
        #[arg(long, default_value_t = 1)]
        interval: u64,
        /// Render one `--watch` TUI frame and exit (useful for snapshots/scripts).
        #[arg(long)]
        once: bool,
    },
    /// Tail `oxil-server` logs (`~/.cache/oxil-hypic/server.log`).
    #[command(about = "Tail oxil-server logs (~/.cache/oxil-hypic/server.log)")]
    Logs,
    /// Launch or control the native Apple Silicon notch HUD (`oxil-notch`).
    #[command(about = "Launch or control the native MacBook notch live metrics HUD")]
    Notch {
        /// Optional action (`start`, `stop`, `status`). Defaults to `start`.
        #[arg(value_name = "ACTION")]
        action: Option<String>,
        /// Hide the notch HUD while idle and reveal automatically when requests run.
        #[arg(long)]
        active_only: bool,
        /// Cycle simulated Prefill / Multi-Agent Decode / Idle telemetry states for visual preview.
        #[arg(long)]
        demo: bool,
        /// Target display (`auto` follows primary display with simulated notch on external screens; `built-in` locks to physical MacBook notch).
        #[arg(long, value_name = "SCREEN")]
        screen: Option<String>,
    },
    /// Summarize recent request latency and decode throughput from `telemetry.jsonl`.
    #[command(about = "Summarize recent latency and decode throughput from telemetry.jsonl")]
    Stats {
        /// Number of recent requests to summarize.
        #[arg(default_value_t = 50)]
        limit: usize,
    },
    /// Run `oxil-server` directly in the foreground.
    #[command(about = "Run oxil-server directly in the foreground")]
    Serve {
        /// Extra flags forwarded verbatim to `oxil-server`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        extra: Vec<String>,
    },
    /// Run Apple Silicon pre-flight diagnostics (chip, RAM, `libmlx`, models, port, disk).
    #[command(about = "Check Apple Silicon prerequisites, memory profile, checkpoints, and cache")]
    Doctor,
    /// Choose a hardware-matched memory & model profile (`1 / 2 / 3`) for your Mac's unified RAM.
    #[command(about = "Pick a hardware-matched memory & model profile (1/2/3) for your Mac")]
    Setup {
        /// Profile option number (`1`, `2`, or `3`) to apply non-interactively.
        #[arg(long)]
        choice: Option<u8>,
        /// Also download the recommended checkpoint for the chosen profile via `oxil models pull`.
        #[arg(long)]
        pull: bool,
        /// Show the resolved profile and settings without modifying `~/.config/oxil/config.json`.
        #[arg(long)]
        dry_run: bool,
    },
    /// Discover, switch, or download local `Qwen4` and `DFlash2` MLX checkpoints.
    #[command(about = "List, switch, or download local Qwen4 / DFlash2 MLX checkpoints")]
    Models {
        /// Model action (`list`, `use`, `pull`). Defaults to `list`.
        #[command(subcommand)]
        action: Option<ModelsAction>,
    },
    /// Inspect or clear the `NVMe` SSD `HYPIC-Qwen4` KV cache.
    #[command(about = "Inspect or clear the NVMe SSD HYPIC KV cache")]
    Cache {
        /// Cache action (`status`, `clear`). Defaults to `status`.
        #[command(subcommand)]
        action: Option<CacheAction>,
    },
    /// Send a streaming text/vision prompt directly from the terminal (supports piped `stdin`).
    #[command(about = "Stream a quick prompt (or piped stdin / --image) directly in the terminal")]
    Ask {
        /// Local image file(s) attached as base64 `image_url`.
        #[arg(long = "image", short = 'i')]
        images: Vec<PathBuf>,
        /// Local video file(s) attached as `video_url` (frames + audio track).
        #[arg(long = "video")]
        videos: Vec<PathBuf>,
        /// Local audio file(s) attached as `audio_url` (WAV, MP3, M4A, FLAC, OGG).
        #[arg(long = "audio", short = 'a')]
        audios: Vec<PathBuf>,
        /// Optional system instruction.
        #[arg(long, short = 's')]
        system: Option<String>,
        /// Reasoning effort (`off`, `low`, `high`, `xhigh`).
        #[arg(long, short = 'r')]
        reasoning: Option<String>,
        /// Optional sampling temperature override.
        #[arg(long, short = 't')]
        temperature: Option<f32>,
        /// Optional max completion tokens.
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Print only visible assistant text to stdout (no `<think>`, no stats line).
        #[arg(long)]
        raw: bool,
        /// Prompt text (optional when piping via `stdin`).
        prompt: Vec<String>,
    },
    /// Run the standardized Apple Silicon benchmark and print a shareable card.
    #[command(about = "Run the standardized Apple Silicon benchmark and print a shareable card")]
    Bench {
        /// Fast ~10s 4-gate smoke benchmark instead of the full 6-gate 16K/HYPIC suite.
        #[arg(long)]
        quick: bool,
        /// Adaptive long-context + NIAH + HotSession card calibrated to your Mac's RAM.
        #[arg(long)]
        long: bool,
        /// Target context size for `--long` (e.g. `32k`, `64k`, `128k`, `256k`, `512k`; implies `--long`).
        #[arg(long, value_name = "SIZE")]
        context: Option<String>,
        /// Run 4 deterministic speed+quality verification gates (`code`, `math`, `tool JSON`, `mini-NIAH`; enabled automatically with `--share`).
        #[arg(long, conflicts_with = "no_eval")]
        eval: bool,
        /// Skip the default `--eval` quality gates when running `oxil bench --share`.
        #[arg(long, conflicts_with = "eval")]
        no_eval: bool,
        /// Opt-in transparent submission to the OXIL Shareable Mac Leaderboard (`oxil.dev/leaderboard`).
        #[arg(long)]
        share: bool,
        /// Preview the exact `--share` JSON payload without sending any network request.
        #[arg(long)]
        dry_run: bool,
        /// Skip interactive `[y/N]` confirmation prompt when publishing with `--share`.
        #[arg(long)]
        yes: bool,
        /// Include privacy-safe Metal/hardware diagnostics in `--share` (required to attach `diag` with `--yes`).
        #[arg(long, conflicts_with = "no_diag")]
        with_diag: bool,
        /// Omit hardware/Metal diagnostics from `--share` (publish benchmark metrics only).
        #[arg(long, conflicts_with = "with_diag")]
        no_diag: bool,
        /// Custom leaderboard submission URL override (defaults to `https://oxil.dev/api/leaderboard`).
        #[arg(long, value_name = "URL")]
        leaderboard_url: Option<String>,
        /// Also print a ready-to-paste Markdown table for GitHub Hardware Benchmark issues.
        #[arg(long)]
        markdown: bool,
        /// Optional path to save structured JSON results.
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    /// Quantize a local checkpoint on Apple Silicon Metal 4 GPU (`FITQ+LDLQ` or `Q3-Mixed`).
    #[command(about = "Quantize a local model checkpoint using Metal 4 FITQ+LDLQ or Q3-Mixed")]
    Quantize {
        /// Source checkpoint directory (e.g. `~/models/NemoChonk-Nano-95B-A7B-Preview`).
        input: PathBuf,
        /// Destination directory for the quantized pack.
        output: PathBuf,
        /// Quantization preset (`48gb` FITQ+LDLQ ~35 GiB, `q3` Q3-Mixed ~44 GiB, or `fitq` custom).
        #[arg(long, default_value = "48gb")]
        preset: String,
        /// Explicit trellis code when `--preset fitq` (`t2`, `t2p5`, `t3`, `t4`).
        #[arg(long, default_value = "t2p5")]
        code: String,
        /// Trellis search effort (`balanced` or `high`).
        #[arg(long, default_value = "balanced")]
        effort: String,
        /// Force CPU encoder instead of Metal 4 GPU.
        #[arg(long)]
        cpu: bool,
        /// Optional Hessian calibration JSON directory for LDLQ error feedback.
        #[arg(long)]
        cal_dir: Option<PathBuf>,
        /// Print resolved command and plan without quantizing.
        #[arg(long)]
        dry_run: bool,
        /// Skip auto-generating a Hugging Face Model Card (`README.md`).
        #[arg(long)]
        no_model_card: bool,
    },
    /// Start `oxil-server` (if stopped) and launch a coding agent or desktop app wired to it.
    #[command(
        about = "Start oxil-server (if stopped) and launch a coding agent or app wired to it"
    )]
    Launch {
        /// Print the resolved command and environment without launching the agent.
        #[arg(long)]
        dry_run: bool,
        /// Tool name (`list`, `opencode`, `opencode-desktop`, `claude`, `vibe`, `pi`, `copilot`, `aider`, `cline`, `kilo`, `openhands`, `openclaw`, `hermes`, `openwork`, `open-webui`, `cherry-studio`, `msty`, `editor`).
        tool: String,
        /// Additional arguments forwarded verbatim to the launched agent.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    /// Shorthand for `oxil launch opencode [dir] [args...]`.
    #[command(about = "Shorthand for: oxil launch opencode [dir] [args...]")]
    Code {
        /// Print the resolved command without launching `OpenCode`.
        #[arg(long)]
        dry_run: bool,
        /// Optional project directory and extra arguments forwarded to `OpenCode`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    /// Shorthand for `oxil launch vibe [dir] [args...]` (`Mistral Vibe` CLI).
    #[command(about = "Shorthand for: oxil launch vibe [dir] [args...] (Mistral Vibe CLI)")]
    Vibe {
        /// Print the resolved command without launching `Mistral Vibe`.
        #[arg(long)]
        dry_run: bool,
        /// Optional project directory (mapped to `--workdir`) and extra arguments for `Mistral Vibe`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    /// Shorthand for `oxil launch pi [args...]` (`Pi` coding agent CLI, Issue #70).
    #[command(about = "Shorthand for: oxil launch pi [args...] (Pi coding agent CLI)")]
    Pi {
        /// Print the resolved command without launching `Pi`.
        #[arg(long)]
        dry_run: bool,
        /// Extra arguments forwarded verbatim to `Pi`.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        rest: Vec<String>,
    },
    /// Remove `oxil` from a configured tool and restore its original settings (`opencode`, `vibe`, `pi`, `openclaw`, `hermes`).
    #[command(about = "Remove oxil from a configured tool (opencode, vibe, pi, openclaw, hermes)")]
    Disconnect {
        /// Tool name (`opencode`, `vibe`, `pi`, `openclaw`, `hermes`).
        tool: String,
    },
    /// View or modify persistent `oxil` settings (`~/.config/oxil/config.json`).
    #[command(about = "View or modify persistent oxil model & server settings")]
    Config {
        /// Config action (`show`, `set`, `unset`, `reset`, `path`). Defaults to `show`.
        #[command(subcommand)]
        action: Option<ConfigAction>,
    },
    /// Check for new `oxil` releases or upgrade a Homebrew installation (restarts server if running).
    #[command(about = "Check for a newer oxil release or upgrade Homebrew install")]
    Upgrade {
        /// Only check GitHub Releases for a newer version without installing.
        #[arg(long)]
        check: bool,
        /// Upgrade without restarting a running `oxil-server`.
        #[arg(long)]
        no_restart: bool,
        /// Internal hidden helper used by opt-in detached background cache refresh.
        #[arg(long, hide = true)]
        refresh_cache: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    /// List all discovered local `Qwen4`, `Mistral 5`, and `DFlash2` checkpoints.
    #[command(about = "List all discovered local Qwen4, Mistral 5, and DFlash2 checkpoints")]
    List,
    /// Select the active model or `DFlash2` drafter (persists to `config.json` and restarts if running).
    #[command(about = "Switch active model or DFlash2 drafter by name, substring, or path")]
    Use {
        /// Model name, substring (e.g. `swift`, `mistral5`, `oq4e`, `dflash2`), or checkpoint path.
        model: String,
        /// Save the selection without restarting a running `oxil-server`.
        #[arg(long)]
        no_restart: bool,
    },
    /// Download a clean preset (`swift-qwen4`, `mistral5-lite`, `mistral5-q2.5`, `mistral5-q3`, `mistral5-native`, `mistral5-vision`, `transcribe-nano`, `glimmer-1.5`, `qwen4-oq3e`, `qwen4-oq2.5e`, `dflash2`) or `org/repo`.
    #[command(
        about = "Download a preset (mistral5-lite/q2.5/q3/native, swift-qwen4, glimmer-1.5) or org/repo"
    )]
    Pull {
        /// Preset, `org/repo`, `org/repo:QUANT`, `org/repo:file.gguf`, or HuggingFace URL.
        target: String,
        /// Optional child filename or quant filter (matching `hf download <repo> <file>` syntax).
        file: Option<String>,
        /// Destination directory override (defaults to `~/models/<repo>`).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Print resolved repo and command without downloading.
        #[arg(long)]
        dry_run: bool,
        /// Download without saving as the active model in `~/.config/oxil/config.json`.
        #[arg(long)]
        no_use: bool,
        /// Skip auto-bundling the companion `DFlash2` drafter (`~790 MB`) alongside `Qwen4` models.
        #[arg(long)]
        no_dflash: bool,
        /// Skip auto-bundling `Mistral5-Vision-FP8` (`1.61 GB` lazy, `0 MiB` idle) alongside Mistral 5 packs.
        #[arg(long)]
        no_vision: bool,
        /// Skip auto-bundling `Cohere Transcribe 2.0 Nano` (`870 MB` lazy, `0 MiB` idle) alongside Mistral 5 packs.
        #[arg(long)]
        no_audio: bool,
    },
}

#[derive(Debug, Subcommand)]
enum CacheAction {
    /// Show `NVMe` SSD HYPIC cache size, chunk count, quota usage, and file ages.
    #[command(about = "Show NVMe SSD HYPIC cache usage and chunk counts")]
    Status,
    /// Purge cached `chunks/` and `boundaries/` while keeping logs and telemetry.
    #[command(about = "Purge cached NVMe chunks & boundaries (preserves logs & telemetry)")]
    Clear {
        /// Stop `oxil-server`, clear cache, and restart cleanly if currently running.
        #[arg(long)]
        restart: bool,
    },
}

#[derive(Debug, Subcommand)]
enum ConfigAction {
    /// Print all active settings, their values, and their source (`default`, `config`, `env`).
    #[command(about = "Show all active settings and their source")]
    Show,
    /// Save a persistent setting override in `~/.config/oxil/config.json`.
    #[command(about = "Set a persistent setting (e.g. oxil config set reasoning high)")]
    Set {
        /// Setting key (see `oxil config show`).
        key: String,
        /// Setting value.
        value: String,
    },
    /// Remove a single setting override back to auto/default.
    #[command(about = "Clear a setting override back to auto/default")]
    Unset {
        /// Setting key to clear.
        key: String,
    },
    /// Reset all settings back to defaults.
    #[command(about = "Reset all settings back to defaults")]
    Reset,
    /// Print the path to `oxil`'s config file.
    #[command(about = "Print the path to ~/.config/oxil/config.json")]
    Path,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let cfg = ServerConfig::from_env(
        cli.common.host,
        cli.common.port,
        cli.common.model_dir,
        cli.common.dflash_dir,
        cli.common.no_dflash,
        cli.common.no_mtp,
    );

    let update_handle = update::maybe_begin_check(&cfg, is_update_notice_eligible(&cli.command));
    let res = dispatch(&cfg, cli.command);
    update_handle.finish_and_notify(res.is_ok());
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            if msg != "stopped" {
                eprintln!("oxil: {msg}");
            }
            ExitCode::FAILURE
        }
    }
}

fn is_update_notice_eligible(command: &Commands) -> bool {
    match command {
        Commands::Start { .. } | Commands::Restart { .. } | Commands::Doctor => true,
        Commands::Bench { dry_run, .. } | Commands::Setup { dry_run, .. } => !*dry_run,
        Commands::Models { action } => {
            !matches!(action, Some(ModelsAction::Pull { dry_run: true, .. }))
        }
        Commands::Status { watch, once, .. } => !*watch && !*once,
        // `launch list` and `launch editor` return to `main()` without calling `exec()`;
        // all other `launch` tools and `code` replace the process image via `exec()`, so
        // spawning a child would leak a `<defunct>` zombie into the launched agent.
        Commands::Launch {
            dry_run: false,
            tool,
            ..
        } => tool.eq_ignore_ascii_case("list") || tool.eq_ignore_ascii_case("editor"),
        Commands::Launch { dry_run: true, .. }
        | Commands::Code { .. }
        | Commands::Vibe { .. }
        | Commands::Pi { .. }
        | Commands::Stop
        | Commands::Logs
        | Commands::Notch { .. }
        | Commands::Stats { .. }
        | Commands::Serve { .. }
        | Commands::Cache { .. }
        | Commands::Ask { .. }
        | Commands::Disconnect { .. }
        | Commands::Config { .. }
        | Commands::Quantize { .. }
        | Commands::Upgrade { .. } => false,
    }
}

fn dispatch(cfg: &ServerConfig, command: Commands) -> Result<(), String> {
    match command {
        Commands::Start { extra } => server::cmd_start(cfg, &extra, false),
        Commands::Stop => {
            server::cmd_stop(cfg);
            Ok(())
        }
        Commands::Restart { extra } => {
            server::cmd_stop(cfg);
            server::cmd_start(cfg, &extra, false)
        }
        Commands::Status {
            watch: true,
            interval,
            once,
        } => watch::cmd_watch(cfg, interval, once),
        Commands::Status {
            once: true,
            interval,
            ..
        } => watch::cmd_watch(cfg, interval, true),
        Commands::Status { .. } => server::cmd_status(cfg),
        Commands::Logs => server::cmd_logs(cfg),
        Commands::Notch {
            action,
            active_only,
            demo,
            screen,
        } => match action.as_deref().unwrap_or("start") {
            "start" => notch::cmd_start(cfg, active_only, demo, screen.as_deref()),
            "stop" => {
                notch::cmd_stop();
                Ok(())
            }
            "status" => {
                notch::cmd_status(cfg);
                Ok(())
            }
            other => Err(format!(
                "unknown `oxil notch` action '{other}' (expected start, stop, or status)"
            )),
        },
        Commands::Stats { limit } => stats::cmd_stats(cfg, limit),
        Commands::Serve { extra } => server::cmd_serve(cfg, &extra),
        Commands::Doctor => doctor::cmd_doctor(cfg),
        Commands::Setup {
            choice,
            pull,
            dry_run,
        } => profiles::cmd_setup(cfg, choice, pull, dry_run),
        Commands::Models { action } => match action.unwrap_or(ModelsAction::List) {
            ModelsAction::List => {
                models::cmd_list(cfg);
                Ok(())
            }
            ModelsAction::Use { model, no_restart } => models::cmd_use(cfg, &model, no_restart),
            ModelsAction::Pull {
                target,
                file,
                dir,
                dry_run,
                no_use,
                no_dflash,
                no_vision,
                no_audio,
            } => {
                let effective = match file {
                    Some(f) if !f.trim().is_empty() => format!("{}:{}", target.trim(), f.trim()),
                    _ => target,
                };
                models::cmd_pull(
                    &effective,
                    models::PullOpts {
                        dir: dir.as_deref(),
                        dry_run,
                        no_use,
                        no_dflash: no_dflash || cfg.no_dflash,
                        no_vision,
                        no_audio,
                    },
                )
            }
        },
        Commands::Cache { action } => match action.unwrap_or(CacheAction::Status) {
            CacheAction::Status => {
                cache::cmd_status(cfg);
                Ok(())
            }
            CacheAction::Clear { restart } => cache::cmd_clear(cfg, restart),
        },
        Commands::Ask {
            images,
            videos,
            audios,
            system,
            reasoning,
            temperature,
            max_tokens,
            raw,
            prompt,
        } => ask::cmd_ask(
            cfg,
            &AskOpts {
                prompt,
                images,
                videos,
                audios,
                system,
                reasoning,
                temperature,
                max_tokens,
                raw,
            },
        ),
        Commands::Bench {
            quick,
            long,
            context,
            eval,
            no_eval,
            share,
            dry_run,
            yes,
            with_diag,
            no_diag,
            leaderboard_url,
            markdown,
            out_json,
        } => {
            if quick && (long || context.is_some()) {
                return Err(
                    "cannot combine `--quick` with `--long` or `--context`; pick one benchmark mode"
                        .to_owned(),
                );
            }
            if dry_run && !share {
                return Err("`--dry-run` is only valid with `--share`".to_owned());
            }
            if (with_diag || no_diag) && !share {
                return Err("`--with-diag` / `--no-diag` are only valid with `--share`".to_owned());
            }
            if no_eval && !share {
                return Err("`--no-eval` is only valid with `--share`".to_owned());
            }
            let effective_eval = eval || (share && !no_eval);
            if share && !eval && !no_eval {
                eprintln!(
                    "Note: `--share` enables `--eval` automatically for leaderboard quality verification (pass `--no-eval` to skip)."
                );
            }
            let opts = BenchRunOpts {
                markdown,
                out_json: out_json.as_deref(),
                eval: effective_eval,
                share,
                dry_run,
                yes,
                with_diag,
                no_diag,
                leaderboard_url: leaderboard_url.as_deref(),
            };
            if long || context.is_some() {
                bench_long::cmd_bench_long(cfg, context.as_deref(), &opts)
            } else {
                bench::cmd_bench(cfg, quick, &opts)
            }
        }
        Commands::Quantize {
            input,
            output,
            preset,
            code,
            effort,
            cpu,
            cal_dir,
            dry_run,
            no_model_card,
        } => quantize::cmd_quantize(&QuantizeOpts {
            input,
            output,
            preset,
            code,
            effort,
            cpu,
            cal_dir,
            dry_run,
            no_model_card,
        }),
        Commands::Launch {
            dry_run,
            tool,
            rest,
        } => agents::cmd_launch(cfg, &tool, &rest, dry_run),
        Commands::Code { dry_run, rest } => agents::cmd_launch(cfg, "opencode", &rest, dry_run),
        Commands::Vibe { dry_run, rest } => agents::cmd_launch(cfg, "vibe", &rest, dry_run),
        Commands::Pi { dry_run, rest } => agents::cmd_launch(cfg, "pi", &rest, dry_run),
        Commands::Disconnect { tool } => agents::cmd_disconnect(&tool),
        Commands::Config { action } => match action.unwrap_or(ConfigAction::Show) {
            ConfigAction::Show => {
                user_config::cmd_show(cfg);
                Ok(())
            }
            ConfigAction::Set { key, value } => user_config::cmd_set(&key, &value),
            ConfigAction::Unset { key } => user_config::cmd_unset(&key),
            ConfigAction::Reset => user_config::cmd_reset(),
            ConfigAction::Path => {
                println!("{}", user_config::config_path().display());
                Ok(())
            }
        },
        Commands::Upgrade {
            check,
            no_restart,
            refresh_cache,
        } => upgrade::cmd_upgrade(cfg, check, no_restart, refresh_cache),
    }
}
