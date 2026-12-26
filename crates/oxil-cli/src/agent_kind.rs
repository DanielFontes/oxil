//! Metadata registry of supported coding agents, desktop chat apps, and IDE helpers.

/// Supported coding agents, desktop apps, and IDE helpers launched via `oxil launch <tool>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentKind {
    /// `OpenCode` terminal coding agent.
    Opencode,
    /// `OpenCode Desktop` macOS app.
    OpencodeDesktop,
    /// `Claude Code` via `oxil-server`'s native Anthropic `/v1/messages` API.
    Claude,
    /// `Mistral Vibe` CLI (`~/.vibe/config.toml`) via native `OpenAI` + `reasoning_content`.
    Vibe,
    /// `Pi` coding agent CLI (`~/.pi/agent/models.json`) via native `openai-completions`.
    Pi,
    /// `GitHub Copilot CLI` via BYOK `COPILOT_PROVIDER_*` environment variables.
    Copilot,
    /// `Aider` AI pair programmer via `OpenAI` `/v1`.
    Aider,
    /// `Cline` CLI with an isolated `oxil` profile.
    Cline,
    /// `Kilo Code` CLI with an isolated `KILO_CONFIG`.
    Kilo,
    /// `OpenHands` CLI via `--override-with-envs`.
    Openhands,
    /// `OpenClaw` agent configured via `openclaw config`.
    Openclaw,
    /// `Hermes Agent` configured via `hermes config`.
    Hermes,
    /// `OpenWork` macOS app (powered by `OpenCode` provider config).
    Openwork,
    /// `Open WebUI` local web interface wired to `OPENAI_API_BASE_URL`.
    OpenWebui,
    /// `Cherry Studio` macOS desktop client.
    CherryStudio,
    /// `Msty` macOS desktop client.
    Msty,
    /// Prints copy-paste settings for VS Code, Roo Code, Continue, Zed, `JetBrains`.
    Editor,
}

impl AgentKind {
    /// Parses a CLI tool token (case-insensitive, supports friendly aliases).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "opencode" => Some(Self::Opencode),
            "opencode-desktop" | "opencode-app" => Some(Self::OpencodeDesktop),
            "claude" | "claude-code" => Some(Self::Claude),
            "vibe" | "mistral-vibe" | "mistralvibe" => Some(Self::Vibe),
            "pi" | "pi-coding-agent" => Some(Self::Pi),
            "copilot" | "copilot-cli" | "gh-copilot" => Some(Self::Copilot),
            "aider" => Some(Self::Aider),
            "cline" => Some(Self::Cline),
            "kilo" | "kilocode" => Some(Self::Kilo),
            "openhands" => Some(Self::Openhands),
            "openclaw" => Some(Self::Openclaw),
            "hermes" => Some(Self::Hermes),
            "openwork" => Some(Self::Openwork),
            "open-webui" | "openwebui" | "webui" => Some(Self::OpenWebui),
            "cherry-studio" | "cherry" | "cherrystudio" => Some(Self::CherryStudio),
            "msty" | "msty-studio" => Some(Self::Msty),
            "editor" | "ide" | "roo" | "vscode" => Some(Self::Editor),
            _ => None,
        }
    }

    /// Canonical subcommand name.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Opencode => "opencode",
            Self::OpencodeDesktop => "opencode-desktop",
            Self::Claude => "claude",
            Self::Vibe => "vibe",
            Self::Pi => "pi",
            Self::Copilot => "copilot",
            Self::Aider => "aider",
            Self::Cline => "cline",
            Self::Kilo => "kilo",
            Self::Openhands => "openhands",
            Self::Openclaw => "openclaw",
            Self::Hermes => "hermes",
            Self::Openwork => "openwork",
            Self::OpenWebui => "open-webui",
            Self::CherryStudio => "cherry-studio",
            Self::Msty => "msty",
            Self::Editor => "editor",
        }
    }

    /// Human-readable tool name.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Opencode => "OpenCode",
            Self::OpencodeDesktop => "OpenCode Desktop",
            Self::Claude => "Claude Code",
            Self::Vibe => "Mistral Vibe",
            Self::Pi => "Pi Coding Agent",
            Self::Copilot => "GitHub Copilot CLI",
            Self::Aider => "Aider",
            Self::Cline => "Cline",
            Self::Kilo => "Kilo Code",
            Self::Openhands => "OpenHands",
            Self::Openclaw => "OpenClaw",
            Self::Hermes => "Hermes Agent",
            Self::Openwork => "OpenWork",
            Self::OpenWebui => "Open WebUI",
            Self::CherryStudio => "Cherry Studio",
            Self::Msty => "Msty",
            Self::Editor => "Editors / IDE",
        }
    }

    /// Executable CLI binary name on `PATH` (if CLI-launched).
    pub const fn binary_name(self) -> Option<&'static str> {
        match self {
            Self::Opencode => Some("opencode"),
            Self::Claude => Some("claude"),
            Self::Vibe => Some("vibe"),
            Self::Pi => Some("pi"),
            Self::Copilot => Some("copilot"),
            Self::Aider => Some("aider"),
            Self::Cline => Some("cline"),
            Self::Kilo => Some("kilo"),
            Self::Openhands => Some("openhands"),
            Self::Openclaw => Some("openclaw"),
            Self::Hermes => Some("hermes"),
            Self::OpenWebui => Some("open-webui"),
            Self::OpencodeDesktop
            | Self::Openwork
            | Self::CherryStudio
            | Self::Msty
            | Self::Editor => None,
        }
    }

    /// Candidate macOS `.app` bundle names under `/Applications` or `~/Applications`.
    pub const fn macos_app_names(self) -> &'static [&'static str] {
        match self {
            Self::OpencodeDesktop => &["OpenCode.app", "OpenCode Desktop.app"],
            Self::Openwork => &["OpenWork.app"],
            Self::CherryStudio => &["Cherry Studio.app"],
            Self::Msty => &["Msty.app", "Msty Studio.app"],
            _ => &[],
        }
    }

    /// Optional environment variable allowing a custom binary or `.app` path.
    pub const fn bin_env_var(self) -> Option<&'static str> {
        match self {
            Self::Opencode => Some("OPENCODE_BIN"),
            Self::OpencodeDesktop => Some("OPENCODE_DESKTOP_APP"),
            Self::Claude => Some("CLAUDE_BIN"),
            Self::Vibe => Some("VIBE_BIN"),
            Self::Pi => Some("PI_BIN"),
            Self::Copilot => Some("COPILOT_BIN"),
            Self::Aider => Some("AIDER_BIN"),
            Self::Cline => Some("CLINE_BIN"),
            Self::Kilo => Some("KILO_BIN"),
            Self::Openhands => Some("OPENHANDS_BIN"),
            Self::Openclaw => Some("OPENCLAW_BIN"),
            Self::Hermes => Some("HERMES_BIN"),
            Self::Openwork => Some("OPENWORK_APP"),
            Self::OpenWebui => Some("OPEN_WEBUI_BIN"),
            Self::CherryStudio => Some("CHERRY_STUDIO_APP"),
            Self::Msty => Some("MSTY_APP"),
            Self::Editor => None,
        }
    }

    /// Install hint printed when a tool is not found locally.
    pub const fn install_hint(self) -> &'static str {
        match self {
            Self::Opencode => "https://opencode.ai (brew install anomalyco/tap/opencode)",
            Self::OpencodeDesktop => "https://opencode.ai/download (macOS Desktop app)",
            Self::Claude => "https://docs.anthropic.com/en/docs/claude-code",
            Self::Vibe => {
                "https://github.com/mistralai/mistral-vibe (uv tool install mistral-vibe)"
            }
            Self::Pi => "https://pi.dev (npm i -g @mariozechner/pi-coding-agent)",
            Self::Copilot => {
                "https://docs.github.com/en/copilot/how-tos/copilot-cli (brew install --cask copilot-cli or npm i -g @github/copilot)"
            }
            Self::Aider => "https://aider.chat (brew install aider)",
            Self::Cline => "https://cline.bot (npm i -g cline)",
            Self::Kilo => "https://kilocode.ai (npm i -g @kilocode/cli)",
            Self::Openhands => "https://docs.all-hands.dev",
            Self::Openclaw => "https://openclaw.ai (npm i -g openclaw)",
            Self::Hermes => "https://github.com/NousResearch/hermes-agent",
            Self::Openwork => "https://openwork.software (macOS app)",
            Self::OpenWebui => "pip install open-webui  (or Docker with OPENAI_API_BASE_URL)",
            Self::CherryStudio => "https://cherry-ai.com (macOS app)",
            Self::Msty => "https://msty.app (macOS app)",
            Self::Editor => "VS Code Copilot / Roo Code / Continue / Zed / JetBrains",
        }
    }

    /// All launchable agents and apps in display order.
    pub const ALL: [Self; 17] = [
        Self::Opencode,
        Self::OpencodeDesktop,
        Self::Claude,
        Self::Vibe,
        Self::Pi,
        Self::Copilot,
        Self::Aider,
        Self::Cline,
        Self::Kilo,
        Self::Openhands,
        Self::Openclaw,
        Self::Hermes,
        Self::Openwork,
        Self::OpenWebui,
        Self::CherryStudio,
        Self::Msty,
        Self::Editor,
    ];
}

#[cfg(test)]
mod tests {
    use super::AgentKind;

    #[test]
    fn parses_editor_aliases_to_editor() {
        assert_eq!(AgentKind::parse("editor"), Some(AgentKind::Editor));
        assert_eq!(AgentKind::parse("vscode"), Some(AgentKind::Editor));
        assert_eq!(AgentKind::parse("ROO"), Some(AgentKind::Editor));
    }

    #[test]
    fn parses_copilot_cli_aliases_case_insensitively() {
        assert_eq!(AgentKind::parse("copilot"), Some(AgentKind::Copilot));
        assert_eq!(AgentKind::parse("COPILOT"), Some(AgentKind::Copilot));
        assert_eq!(AgentKind::parse("copilot-cli"), Some(AgentKind::Copilot));
        assert_eq!(AgentKind::parse("gh-copilot"), Some(AgentKind::Copilot));
    }

    #[test]
    fn parses_mistral_vibe_aliases_case_insensitively() {
        assert_eq!(AgentKind::parse("vibe"), Some(AgentKind::Vibe));
        assert_eq!(AgentKind::parse("VIBE"), Some(AgentKind::Vibe));
        assert_eq!(AgentKind::parse("mistral-vibe"), Some(AgentKind::Vibe));
        assert_eq!(AgentKind::parse("mistralvibe"), Some(AgentKind::Vibe));
    }

    #[test]
    fn parses_pi_aliases_case_insensitively() {
        assert_eq!(AgentKind::parse("pi"), Some(AgentKind::Pi));
        assert_eq!(AgentKind::parse("PI"), Some(AgentKind::Pi));
        assert_eq!(AgentKind::parse("pi-coding-agent"), Some(AgentKind::Pi));
    }
}
