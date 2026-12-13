//! Hardware memory tiers, transparent 3-choice advisor, and interactive `oxil setup`.

use std::fmt::Write as _;
use std::io::{self, BufRead, Write};

use crate::discover::{sysctl_string, unified_ram_bytes};
use crate::models;
use crate::server::ServerConfig;
use crate::user_config;

/// Unified RAM threshold (GiB) at or below which `auto` offloads PLE to NVMe `mmap`.
pub const PLE_AUTO_MMAP_THRESHOLD_GIB: u64 = 40;

/// Coarse Apple Silicon unified-memory tier guiding model and PLE recommendations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareTier {
    /// 64 GiB+ (full RAM mode, 500K-1M context, 4-slot hot pool).
    Full,
    /// 48-63 GiB (4-bit RAM mode default, or `mmap` for 500K-1M headroom).
    High,
    /// 32-47 GiB (e.g. 32 / 36 GB: automatic PLE `mmap` unlocks 4-bit Swift-Qwen4 at ~21.3 GiB).
    Balanced,
    /// 24-31 GiB (24 GB Macs: 3-bit / 2-bit Qwen4 + PLE `mmap` at ~14-19 GiB).
    Compact,
    /// Below 24 GiB (8 / 16 GB Macs: Qwen4-35B too large; dedicated smaller models in v0.2).
    Limited,
}

/// One transparent configuration option shown in `oxil doctor` and `oxil setup`.
#[derive(Debug, Clone, Copy)]
pub struct ProfileOption {
    /// 1-based menu index (`1`, `2`, `3`).
    pub id: u8,
    /// Short label describing the quality vs context trade-off.
    pub title: &'static str,
    /// Verified `oxil models pull` preset (`None` for upcoming `v0.2` roadmap options).
    pub model_preset: Option<&'static str>,
    /// Recommended `ple_offload` setting (`"ram"`, `"mmap"`, or `"auto"`).
    pub ple_offload: &'static str,
    /// Estimated resident unified memory footprint.
    pub est_ram: &'static str,
    /// Context window and trade-off summary.
    pub trade_off: &'static str,
    /// Copy-paste command or roadmap note.
    pub action_hint: &'static str,
    /// Whether this option can be applied immediately in `v0.1.2`.
    pub selectable: bool,
}

impl HardwareTier {
    /// Classifies a Mac's unified RAM capacity in GiB.
    #[must_use]
    pub const fn from_ram_gib(ram_gib: u64) -> Self {
        if ram_gib >= 64 {
            Self::Full
        } else if ram_gib >= 48 {
            Self::High
        } else if ram_gib >= 32 {
            Self::Balanced
        } else if ram_gib >= 24 {
            Self::Compact
        } else {
            Self::Limited
        }
    }

    /// Short lowercase tier label displayed in `oxil doctor` and `oxil setup`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Full => "full (64+ GB)",
            Self::High => "high (48 GB)",
            Self::Balanced => "balanced (32-36 GB)",
            Self::Compact => "compact (24 GB)",
            Self::Limited => "edge (< 24 GB)",
        }
    }

    /// Returns the transparent 3-choice recommendation table for this hardware tier.
    #[must_use]
    pub const fn options(self) -> &'static [ProfileOption] {
        match self {
            Self::Full => FULL_OPTIONS,
            Self::High => HIGH_OPTIONS,
            Self::Balanced => BALANCED_OPTIONS,
            Self::Compact => COMPACT_OPTIONS,
            Self::Limited => LIMITED_OPTIONS,
        }
    }
}

const FULL_OPTIONS: &[ProfileOption] = &[
    ProfileOption {
        id: 1,
        title: "4-bit full speed (default)",
        model_preset: Some("swift-qwen4"),
        ple_offload: "ram",
        est_ram: "~33-43 GiB",
        trade_off: "500K-1M exact TQ4, 0 quality loss, 102-135 tok/s",
        action_hint: "oxil models pull swift-qwen4 && oxil models pull dflash2",
        selectable: true,
    },
    ProfileOption {
        id: 2,
        title: "4-bit low-RAM mode (PLE mmap)",
        model_preset: Some("swift-qwen4"),
        ple_offload: "mmap",
        est_ram: "~22-32 GiB",
        trade_off: "Same 4-bit exact (KL=0), frees ~11 GiB for apps",
        action_hint: "oxil config set ple_offload mmap",
        selectable: true,
    },
    ProfileOption {
        id: 3,
        title: "3-bit imatrix + max headroom",
        model_preset: Some("qwen4-oq3e"),
        ple_offload: "mmap",
        est_ram: "~18-26 GiB",
        trade_off: "1M exact KV intact, ultra-light weight footprint",
        action_hint: "oxil models pull qwen4-oq3e && oxil config set ple_offload mmap",
        selectable: true,
    },
];

const HIGH_OPTIONS: &[ProfileOption] = &[
    ProfileOption {
        id: 1,
        title: "4-bit max speed, bounded ctx (default)",
        model_preset: Some("swift-qwen4"),
        ple_offload: "ram",
        est_ram: "~33-36 GiB",
        trade_off: "128K-256K exact TQ4, 0 quality loss",
        action_hint: "oxil models pull swift-qwen4 && oxil config set ple_offload ram",
        selectable: true,
    },
    ProfileOption {
        id: 2,
        title: "4-bit long context via PLE mmap",
        model_preset: Some("swift-qwen4"),
        ple_offload: "mmap",
        est_ram: "~22-33 GiB",
        trade_off: "500K-1M exact TQ4, frees ~11 GiB RAM (KL=0)",
        action_hint: "oxil config set ple_offload mmap",
        selectable: true,
    },
    ProfileOption {
        id: 3,
        title: "3-bit imatrix + 1M exact + IDE room",
        model_preset: Some("qwen4-oq3e"),
        ple_offload: "mmap",
        est_ram: "~18-26 GiB",
        trade_off: "3-bit imatrix weights, untouched 1M exact KV",
        action_hint: "oxil models pull qwen4-oq3e && oxil config set ple_offload mmap",
        selectable: true,
    },
];

const BALANCED_OPTIONS: &[ProfileOption] = &[
    ProfileOption {
        id: 1,
        title: "4-bit exact, bounded ctx (default)",
        model_preset: Some("swift-qwen4"),
        ple_offload: "mmap",
        est_ram: "~21-25 GiB",
        trade_off: "64K-128K exact TQ4, 0 quality loss (auto PLE mmap)",
        action_hint: "oxil models pull swift-qwen4 && oxil start",
        selectable: true,
    },
    ProfileOption {
        id: 2,
        title: "4-bit extended ctx (opt-in KV reduction)",
        model_preset: Some("swift-qwen4"),
        ple_offload: "mmap",
        est_ram: "~24-27 GiB",
        trade_off: "256K-512K (bounded recall trade-off, planned v0.2)",
        action_hint: "Planned for v0.2 (use option 1 or 3 today)",
        selectable: false,
    },
    ProfileOption {
        id: 3,
        title: "3-bit model + 500K-1M intact ctx",
        model_preset: Some("qwen4-oq3e"),
        ple_offload: "mmap",
        est_ram: "~18-24 GiB",
        trade_off: "3-bit imatrix weights, pure untouched TQ4 KV",
        action_hint: "oxil models pull qwen4-oq3e && oxil start",
        selectable: true,
    },
];

const COMPACT_OPTIONS: &[ProfileOption] = &[
    ProfileOption {
        id: 1,
        title: "3-bit exact, bounded ctx (recommended)",
        model_preset: Some("qwen4-3bit"),
        ple_offload: "mmap",
        est_ram: "~16-18 GiB",
        trade_off: "32K-64K exact TQ4, fits 24 GB via PLE mmap",
        action_hint: "oxil models pull qwen4-3bit && oxil start",
        selectable: true,
    },
    ProfileOption {
        id: 2,
        title: "3-bit extended ctx (opt-in KV reduction)",
        model_preset: Some("qwen4-3bit"),
        ple_offload: "mmap",
        est_ram: "~18-19 GiB",
        trade_off: "128K-256K (bounded recall trade-off, planned v0.2)",
        action_hint: "Planned for v0.2 (use option 1 or 3 today)",
        selectable: false,
    },
    ProfileOption {
        id: 3,
        title: "2-bit uncensored AD + longer intact ctx",
        model_preset: Some("qwen4-2bit"),
        ple_offload: "mmap",
        est_ram: "~14-16 GiB",
        trade_off: "2-bit/8-bit weights, 128K-256K pure TQ4 KV",
        action_hint: "oxil models pull qwen4-2bit && oxil start",
        selectable: true,
    },
];

const LIMITED_OPTIONS: &[ProfileOption] = &[ProfileOption {
    id: 1,
    title: "Smaller 8-10 GB models (planned v0.2)",
    model_preset: None,
    ple_offload: "mmap",
    est_ram: "~8-10 GiB",
    trade_off: "Qwen4-35B needs >= 24 GB; smaller models in v0.2",
    action_hint: "Track roadmap: docs/adr/0002-ple-mmap-offload-and-hardware-profiles.md",
    selectable: false,
}];

/// Resolves the effective PLE backing string (`"mmap"` or `"ram"`) for display in `oxil config`.
#[must_use]
pub fn format_ple_resolution(mode: &str, ram_gib: Option<u64>) -> String {
    match mode.trim().to_ascii_lowercase().as_str() {
        "ram" => "ram (pinned in GPU memory)".to_owned(),
        "mmap" => "mmap (NVMe parallel pread, -10.7 GiB RAM)".to_owned(),
        "auto" => match ram_gib {
            Some(g) if g > 0 => {
                let (eff, cmp) = if g <= PLE_AUTO_MMAP_THRESHOLD_GIB {
                    ("mmap", "<=")
                } else {
                    ("ram", ">")
                };
                format!("auto -> {eff} ({g} GB RAM {cmp} {PLE_AUTO_MMAP_THRESHOLD_GIB} GB)")
            }
            _ => "auto (mmap on <=40 GB, ram on >40 GB)".to_owned(),
        },
        other => format!("{other} (invalid; expected auto | ram | mmap)"),
    }
}

/// Renders the terminal-native Memory Advisor table for a Mac with `ram_gib` GiB unified RAM.
#[must_use]
pub fn render_memory_advisor(ram_gib: u64, chip: &str) -> String {
    let tier = HardwareTier::from_ram_gib(ram_gib);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Memory Advisor ({chip}, {ram_gib} GB unified RAM -> profile: {})",
        tier.label()
    );
    let sep = "+---+------------------------------------------+-------------+------------------------------------------------------+";
    let _ = writeln!(out, "{sep}");
    let _ = writeln!(
        out,
        "| # | {:<40} | {:<11} | {:<52} |",
        "Option", "Est. RAM", "Context & trade-off"
    );
    let _ = writeln!(out, "{sep}");
    for opt in tier.options() {
        let _ = writeln!(
            out,
            "| {} | {:<40} | {:<11} | {:<52} |",
            opt.id, opt.title, opt.est_ram, opt.trade_off
        );
        let _ = writeln!(out, "|   |   -> {:<104} |", opt.action_hint);
        let _ = writeln!(out, "{sep}");
    }
    out
}

/// Interactive or scripted profile selector (`oxil setup [--choice 1|2|3] [--pull] [--dry-run]`).
pub fn cmd_setup(
    _cfg: &ServerConfig,
    choice: Option<u8>,
    pull: bool,
    dry_run: bool,
) -> Result<(), String> {
    let ram_gib = unified_ram_bytes()
        .map(|b| b / (1024 * 1024 * 1024))
        .filter(|&g| g > 0)
        .ok_or_else(|| {
            "could not detect unified RAM via `sysctl hw.memsize`; configure manually with `oxil config set ple_offload auto|ram|mmap`."
                .to_owned()
        })?;
    let chip = sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".into());
    let tier = HardwareTier::from_ram_gib(ram_gib);
    let options = tier.options();

    print!("{}", render_memory_advisor(ram_gib, &chip));

    if options.iter().all(|o| !o.selectable) {
        return Err(format!(
            "your Mac reports {ram_gib} GB unified RAM; Qwen4-35B requires >= 24 GB (smaller 16 GB models are planned for v0.2)."
        ));
    }

    let picked_id = match choice {
        Some(n) => n,
        None => prompt_choice(options)?,
    };
    let opt = select_profile_option(options, picked_id)?;

    if dry_run {
        println!(
            "\n[dry-run] Would set ple_offload = {} (profile: {})",
            opt.ple_offload, opt.title
        );
        if let Some(preset) = opt.model_preset {
            let (repo, _) = models::resolve_pull_spec(preset)?;
            if pull {
                println!("[dry-run] Would pull {preset} ({repo})");
            } else {
                println!("[dry-run] Recommended model: {preset} ({repo})");
            }
        }
        return Ok(());
    }

    let mut saved = user_config::load();
    saved.ple_offload = Some(opt.ple_offload.to_owned());
    user_config::save(&saved)?;
    println!(
        "\nSaved ple_offload = {} in {} (profile: {}).",
        opt.ple_offload,
        user_config::config_path().display(),
        opt.title
    );

    if let Some(preset) = opt.model_preset {
        if pull {
            models::cmd_pull(preset, None, false, false)?;
        } else {
            println!(
                "Next step: run `oxil models pull {preset}` (if not downloaded) then `oxil start` (or `oxil restart` if already running)."
            );
        }
    }
    Ok(())
}

fn select_profile_option(
    options: &[ProfileOption],
    picked_id: u8,
) -> Result<&ProfileOption, String> {
    let Some(opt) = options.iter().find(|o| o.id == picked_id) else {
        return Err(format!(
            "invalid choice '{picked_id}'. Pick one of the numbered options above."
        ));
    };
    if !opt.selectable {
        return Err(format!(
            "option {} ({}) is planned for v0.2. Pick a ready option (e.g. --choice 1 or --choice 3).",
            opt.id, opt.title
        ));
    }
    Ok(opt)
}

fn parse_choice_input(bytes_read: usize, line: &str, valid: &[String]) -> Result<u8, String> {
    if bytes_read == 0 {
        return Err(
            "setup cancelled (EOF on stdin; pass --choice <1|2|3> for non-interactive use)"
                .to_owned(),
        );
    }
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(1);
    }
    trimmed.parse::<u8>().map_err(|_| {
        format!(
            "invalid choice '{trimmed}' (expected {})",
            valid.join(" or ")
        )
    })
}

fn prompt_choice(options: &[ProfileOption]) -> Result<u8, String> {
    let valid: Vec<String> = options
        .iter()
        .filter(|o| o.selectable)
        .map(|o| o.id.to_string())
        .collect();
    print!(
        "\nChoose profile [{}] (default 1, Enter to confirm): ",
        valid.join("/")
    );
    let _ = io::stdout().flush();
    let mut line = String::new();
    let bytes_read = io::stdin()
        .lock()
        .read_line(&mut line)
        .map_err(|e| format!("failed to read selection: {e}"))?;
    parse_choice_input(bytes_read, &line, &valid)
}

#[cfg(test)]
#[path = "profiles_tests.rs"]
mod tests;
