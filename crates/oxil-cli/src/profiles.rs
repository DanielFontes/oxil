//! Hardware memory tiers, transparent 3-choice advisor, and interactive `oxil setup`.

use std::fmt::Write as _;
use std::io::{self, BufRead, IsTerminal, Write};

use crate::discover::{
    list_dflash_checkpoints, list_mistral5_checkpoints, list_qwen4_checkpoints, sysctl_string,
    unified_ram_bytes,
};
use crate::models;
use crate::server::ServerConfig;
use crate::update::{self, UpdateCheckState};
use crate::user_config;

/// Unified RAM threshold (GiB) at or below which `auto` offloads PLE to NVMe `mmap`.
pub const PLE_AUTO_MMAP_THRESHOLD_GIB: u64 = 52;

/// Unified RAM threshold (GiB) at or below which `auto` offloads PLE to `mmap` for 6-bit / 8-bit models.
pub const PLE_AUTO_MMAP_HIGH_PRECISION_RAM_GIB: u64 = 80;

/// Coarse Apple Silicon unified-memory tier guiding model and PLE recommendations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareTier {
    /// 96 GiB+ (Mac Studio / 96-512 GB: near-lossless 8-bit in full RAM + 500K-1M context).
    Studio,
    /// 64-95 GiB (4-bit in full RAM, or 6-bit / 8-bit via PLE `mmap`, 256K-1M context).
    Full,
    /// 48-63 GiB (4-bit / 6-bit via PLE `mmap`, or 4-bit full RAM with bounded context).
    High,
    /// 32-47 GiB (e.g. 32 / 36 GB: automatic PLE `mmap` unlocks 4-bit Swift-Qwen4 at ~21.3 GiB).
    Balanced,
    /// 24-31 GiB (24 GB Macs: 2.5-bit imatrix `oQ2.5e` + PLE `mmap` + `DFlash2` at 14.47 GiB boot).
    Compact,
    /// Below 24 GiB (8 / 16 / 18 GB Macs: Qwen4-35B too large; dedicated smaller models in v0.2).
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
    /// Optional `no_dflash` setting applied by `oxil setup` (`None` preserves user setting).
    pub no_dflash: Option<bool>,
    /// Whether `oxil setup --pull` should also pull `dflash2` if not already present locally.
    pub pull_dflash: bool,
    /// Estimated resident unified memory footprint.
    pub est_ram: &'static str,
    /// Context window and trade-off summary.
    pub trade_off: &'static str,
    /// Copy-paste command or roadmap note.
    pub action_hint: &'static str,
    /// Whether this option can be applied immediately.
    pub selectable: bool,
}

impl HardwareTier {
    /// Classifies a Mac's unified RAM capacity in GiB.
    #[must_use]
    pub const fn from_ram_gib(ram_gib: u64) -> Self {
        if ram_gib >= 96 {
            Self::Studio
        } else if ram_gib >= 64 {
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
            Self::Studio => "studio (96+ GB)",
            Self::Full => "full (64 GB)",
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
            Self::Studio => STUDIO_OPTIONS,
            Self::Full => FULL_OPTIONS,
            Self::High => HIGH_OPTIONS,
            Self::Balanced => BALANCED_OPTIONS,
            Self::Compact => COMPACT_OPTIONS,
            Self::Limited => LIMITED_OPTIONS,
        }
    }
}

const STUDIO_OPTIONS: &[ProfileOption] = &[
    ProfileOption {
        id: 1,
        title: "8-bit near-lossless, full RAM (default)",
        model_preset: Some("swift-qwen4-8bit"),
        ple_offload: "ram",
        no_dflash: None,
        pull_dflash: true,
        est_ram: "~58-68 GiB",
        trade_off: "500K-1M exact TQ4, 8-bit Swift + Vision + MTP",
        action_hint: "oxil models pull swift-qwen4-8bit && oxil models pull dflash2",
        selectable: true,
    },
    ProfileOption {
        id: 2,
        title: "6-bit Swift full RAM (quality/speed)",
        model_preset: Some("swift-qwen4-6bit"),
        ple_offload: "ram",
        no_dflash: None,
        pull_dflash: true,
        est_ram: "~45-55 GiB",
        trade_off: "6-bit fused Metal, 500K-1M exact TQ4, faster tok/s",
        action_hint: "oxil models pull swift-qwen4-6bit && oxil models pull dflash2",
        selectable: true,
    },
    ProfileOption {
        id: 3,
        title: "4-bit Swift max tok/s (~2x faster)",
        model_preset: Some("swift-qwen4"),
        ple_offload: "ram",
        no_dflash: None,
        pull_dflash: true,
        est_ram: "32.1-39 GiB",
        trade_off: "Peak decode (89.6% HE, 111+ tok/s), 606K+ exact TQ4",
        action_hint: "oxil models pull swift-qwen4 && oxil models pull dflash2",
        selectable: true,
    },
    ProfileOption {
        id: 4,
        title: "Mistral 5 95B Native MXFP4+ViT (KL=0)",
        model_preset: Some("mistral5-native"),
        ple_offload: "auto",
        no_dflash: None,
        pull_dflash: false,
        est_ram: "58.9-63 GiB",
        trade_off: "Pure Metal 4, 1M TQ4, 30-block ViT + MTP depth=3",
        action_hint: "oxil models pull mistral5-native && oxil start",
        selectable: true,
    },
];

const FULL_OPTIONS: &[ProfileOption] = &[
    ProfileOption {
        id: 1,
        title: "4-bit Swift max speed, full RAM (def.)",
        model_preset: Some("swift-qwen4"),
        ple_offload: "ram",
        no_dflash: None,
        pull_dflash: true,
        est_ram: "32.1-39 GiB",
        trade_off: "606K+ exact TQ4 (KL=0), 89.6% HE, 141 tok/s",
        action_hint: "oxil models pull swift-qwen4 && oxil models pull dflash2",
        selectable: true,
    },
    ProfileOption {
        id: 2,
        title: "6-bit Swift via PLE mmap (higher prec.)",
        model_preset: Some("swift-qwen4-6bit"),
        ple_offload: "mmap",
        no_dflash: None,
        pull_dflash: false,
        est_ram: "~30-37 GiB",
        trade_off: "6-bit fused Metal, 500K-1M exact TQ4 (KL=0)",
        action_hint: "oxil models pull swift-qwen4-6bit && oxil config set ple_offload mmap",
        selectable: true,
    },
    ProfileOption {
        id: 3,
        title: "8-bit near-lossless via PLE mmap",
        model_preset: Some("swift-qwen4-8bit"),
        ple_offload: "mmap",
        no_dflash: None,
        pull_dflash: false,
        est_ram: "~37-43 GiB",
        trade_off: "8-bit Swift + MTP, 256K-512K exact TQ4 (-21 GiB)",
        action_hint: "oxil models pull swift-qwen4-8bit && oxil config set ple_offload mmap",
        selectable: true,
    },
    ProfileOption {
        id: 4,
        title: "Mistral 5 95B OXIL Q3-MTP (reasoning)",
        model_preset: Some("mistral5-q3"),
        ple_offload: "auto",
        no_dflash: None,
        pull_dflash: false,
        est_ram: "44.2-46 GiB",
        trade_off: "Pure Metal 4, 61.1 t/s B=1, 83.7 B=8, MTP-d3 KL=3e-7",
        action_hint: "oxil models pull mistral5-q3 && oxil start",
        selectable: true,
    },
];

const HIGH_OPTIONS: &[ProfileOption] = &[
    ProfileOption {
        id: 1,
        title: "4-bit Swift via PLE mmap, 1M ctx (def.)",
        model_preset: Some("swift-qwen4"),
        ple_offload: "mmap",
        no_dflash: None,
        pull_dflash: true,
        est_ram: "21.3-27 GiB",
        trade_off: "500K-1M exact TQ4 (KL=0), 89.6% HE, 139 tok/s",
        action_hint: "oxil models pull swift-qwen4 && oxil config set ple_offload mmap",
        selectable: true,
    },
    ProfileOption {
        id: 2,
        title: "6-bit Swift via PLE mmap (high qual.)",
        model_preset: Some("swift-qwen4-6bit"),
        ple_offload: "mmap",
        no_dflash: None,
        pull_dflash: false,
        est_ram: "~30-33 GiB",
        trade_off: "6-bit fused Metal + 128K-256K exact TQ4 (KL=0)",
        action_hint: "oxil models pull swift-qwen4-6bit && oxil config set ple_offload mmap",
        selectable: true,
    },
    ProfileOption {
        id: 3,
        title: "4-bit Swift full RAM (zero SSD reads)",
        model_preset: Some("swift-qwen4"),
        ple_offload: "ram",
        no_dflash: None,
        pull_dflash: false,
        est_ram: "32.1-35 GiB",
        trade_off: "64K-128K exact TQ4, zero SSD (tight w/ DFlash2)",
        action_hint: "oxil models pull swift-qwen4 && oxil config set ple_offload ram",
        selectable: true,
    },
    ProfileOption {
        id: 4,
        title: "Mistral 5 95B FITQ 48GB (reasoning)",
        model_preset: Some("mistral5-q2.5"),
        ple_offload: "auto",
        no_dflash: None,
        pull_dflash: false,
        est_ram: "34.9-38 GiB",
        trade_off: "Pure Metal 4, 2.6bpw FITQ+MTP, 0 swap, 512K TQ4",
        action_hint: "oxil models pull mistral5-q2.5 && oxil start",
        selectable: true,
    },
];

const BALANCED_OPTIONS: &[ProfileOption] = &[
    ProfileOption {
        id: 1,
        title: "4-bit Swift exact, bounded ctx (def.)",
        model_preset: Some("swift-qwen4"),
        ple_offload: "mmap",
        no_dflash: None,
        pull_dflash: true,
        est_ram: "21.3-25 GiB",
        trade_off: "Lowest KL, 89.6% HE, 139 tok/s, 64K-128K exact TQ4",
        action_hint: "oxil models pull swift-qwen4 && oxil models pull dflash2 && oxil start",
        selectable: true,
    },
    ProfileOption {
        id: 2,
        title: "3-bit imatrix + 256K-1M intact ctx",
        model_preset: Some("qwen4-oq3e"),
        ple_offload: "mmap",
        no_dflash: None,
        pull_dflash: true,
        est_ram: "17.3-21 GiB",
        trade_off: "90.9% HE, 131 tok/s, low KL (0.18), 256K-1M TQ4",
        action_hint: "oxil models pull qwen4-oq3e && oxil models pull dflash2 && oxil start",
        selectable: true,
    },
    ProfileOption {
        id: 3,
        title: "2.5-bit imatrix (max headroom & speed)",
        model_preset: Some("qwen4-oq2.5e"),
        ple_offload: "mmap",
        no_dflash: None,
        pull_dflash: true,
        est_ram: "14.5-18 GiB",
        trade_off: "90.9% HE, 136 tok/s, >14 GiB free for IDE/Docker",
        action_hint: "oxil models pull qwen4-oq2.5e && oxil models pull dflash2 && oxil start",
        selectable: true,
    },
    ProfileOption {
        id: 4,
        title: "Muse Glimmer 1.5 30B + DFlash2 (Meta)",
        model_preset: Some("glimmer-1.5"),
        ple_offload: "auto",
        no_dflash: None,
        pull_dflash: false,
        est_ram: "~18-21 GiB",
        trade_off: "Pure Metal 4 + DFlash2 (L=16), Apache 2.0, 256K TQ4",
        action_hint: "oxil models pull glimmer-1.5 && oxil start",
        selectable: true,
    },
];

const COMPACT_OPTIONS: &[ProfileOption] = &[
    ProfileOption {
        id: 1,
        title: "2.5-bit imatrix + DFlash2 (rec.)",
        model_preset: Some("qwen4-oq2.5e"),
        ple_offload: "mmap",
        no_dflash: Some(false),
        pull_dflash: true,
        est_ram: "14.5-18 GiB",
        trade_off: "90.9% HE, 136 tok/s, 64K-128K TQ4 (beats 3b +24pp)",
        action_hint: "oxil models pull qwen4-oq2.5e && oxil models pull dflash2 && oxil start",
        selectable: true,
    },
    ProfileOption {
        id: 2,
        title: "2.5-bit imatrix, no DFlash2 (-0.5 GiB)",
        model_preset: Some("qwen4-oq2.5e"),
        ple_offload: "mmap",
        no_dflash: Some(true),
        pull_dflash: false,
        est_ram: "~14.0 GiB",
        trade_off: "MTP only (no DFlash2), 64K-128K pure TQ4 KV",
        action_hint: "oxil models pull qwen4-oq2.5e && oxil config set no_dflash true && oxil start",
        selectable: true,
    },
    ProfileOption {
        id: 3,
        title: "Muse Glimmer 1.5 30B (Meta, 13.6 GiB)",
        model_preset: Some("glimmer-1.5"),
        ple_offload: "auto",
        no_dflash: Some(true),
        pull_dflash: false,
        est_ram: "~13.6 GiB",
        trade_off: "Pure Metal 4 (zero libmlx), Apache 2.0, 110K+ TQ4",
        action_hint: "oxil models pull glimmer-1.5 && oxil start",
        selectable: true,
    },
    ProfileOption {
        id: 4,
        title: "Qwen3-4B 4-bit (fast edge, 2.8 GiB)",
        model_preset: Some("qwen3-4b"),
        ple_offload: "auto",
        no_dflash: Some(true),
        pull_dflash: false,
        est_ram: "~2.8 GiB",
        trade_off: "71-73 tok/s, 313 tok/s prefill, zero libmlx, 0 swap",
        action_hint: "oxil models pull qwen3-4b && oxil start",
        selectable: true,
    },
];

const LIMITED_OPTIONS: &[ProfileOption] = &[ProfileOption {
    id: 1,
    title: "Qwen3-4B 4-bit (Universal Metal 4, rec.)",
    model_preset: Some("qwen3-4b"),
    ple_offload: "auto",
    no_dflash: Some(true),
    pull_dflash: false,
    est_ram: "~2.8 GiB",
    trade_off: "71-73 tok/s, 313 tok/s prefill, zero libmlx, 0 swap",
    action_hint: "oxil models pull qwen3-4b && oxil start",
    selectable: true,
}];

/// Resolves the effective PLE backing string (`"mmap"` or `"ram"`) for display in `oxil config`.
#[cfg(test)]
#[must_use]
pub fn format_ple_resolution(mode: &str, ram_gib: Option<u64>) -> String {
    format_ple_resolution_for_model(mode, ram_gib, None)
}

/// Resolves the effective PLE backing string accounting for optional active checkpoint bit-width.
#[must_use]
pub fn format_ple_resolution_for_model(
    mode: &str,
    ram_gib: Option<u64>,
    model_bits: Option<u8>,
) -> String {
    match mode.trim().to_ascii_lowercase().as_str() {
        "ram" => "ram (pinned in GPU memory)".to_owned(),
        "mmap" => "mmap (NVMe parallel pread, -8..21 GiB RAM)".to_owned(),
        "auto" => match ram_gib {
            Some(g) if g > 0 => {
                if g <= PLE_AUTO_MMAP_THRESHOLD_GIB {
                    format!("auto -> mmap ({g} GB RAM <= {PLE_AUTO_MMAP_THRESHOLD_GIB} GB)")
                } else if g <= PLE_AUTO_MMAP_HIGH_PRECISION_RAM_GIB
                    && matches!(model_bits, Some(b) if b >= 6)
                {
                    let bits = model_bits.unwrap_or(6);
                    format!(
                        "auto -> mmap ({g} GB RAM <= {PLE_AUTO_MMAP_HIGH_PRECISION_RAM_GIB} GB, {bits}-bit model)"
                    )
                } else {
                    format!("auto -> ram ({g} GB RAM > {PLE_AUTO_MMAP_THRESHOLD_GIB} GB)")
                }
            }
            _ => format!(
                "auto (mmap on <={PLE_AUTO_MMAP_THRESHOLD_GIB} GB or 6/8-bit on <={PLE_AUTO_MMAP_HIGH_PRECISION_RAM_GIB} GB)"
            ),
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

/// Returns an optional, strictly opt-in trellis (`oQh v2` / open `FITQ v1.0`) footer hint
/// displayed below the Memory Advisor table while keeping all Choice 1 defaults on affine MLX.
#[must_use]
pub const fn render_trellis_opt_in_hint(ram_gib: u64) -> Option<&'static str> {
    match HardwareTier::from_ram_gib(ram_gib) {
        HardwareTier::Compact => Some(
            "Opt-in trellis (higher precision at ~14 GiB PLE mmap): `oxil models pull qwen4-oq2.5h` (oQh v2)",
        ),
        HardwareTier::Balanced => Some(
            "Opt-in trellis (4-bit class precision at 3-bit RAM): `oxil models pull qwen4-oq3h` (oQh v2, ~16.9 GiB) | `oxil models pull qwen4-fitq-4bpw` (FITQ v1.0, ~17.8 GiB)",
        ),
        HardwareTier::High | HardwareTier::Full | HardwareTier::Studio => Some(
            "Opt-in trellis (oQh v2 / open FITQ v1.0): `oxil models pull qwen4-oq3h` | `qwen4-oq4h` | `qwen4-fitq-4bpw`",
        ),
        HardwareTier::Limited => None,
    }
}

/// Interactive or scripted profile selector (`oxil setup [--choice 1|2|3] [--pull] [--dry-run]`).
pub fn cmd_setup(
    cfg: &ServerConfig,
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
    if let Some(hint) = render_trellis_opt_in_hint(ram_gib) {
        println!("{hint}");
    }

    if options.iter().all(|o| !o.selectable) {
        return Err(format!(
            "your Mac reports {ram_gib} GB unified RAM; Qwen4-35B requires >= 24 GB (smaller 8-18 GB-friendly models are planned for v0.2)."
        ));
    }

    let picked_id = match choice {
        Some(n) => n,
        None => prompt_choice(options)?,
    };
    let opt = select_profile_option(options, picked_id)?;

    let will_enable_dflash = opt.no_dflash == Some(false) || !cfg.no_dflash;
    let needs_dflash_pull = opt.pull_dflash
        && will_enable_dflash
        && cfg.dflash_dir.is_none()
        && list_dflash_checkpoints().is_empty();
    if dry_run {
        println!(
            "\n[dry-run] Would set ple_offload = {} (profile: {})",
            opt.ple_offload, opt.title
        );
        if let Some(no_df) = opt.no_dflash {
            println!("[dry-run] Would set no_dflash = {no_df}");
        }
        if let Some(preset) = opt.model_preset {
            let (repo, _) = models::resolve_pull_spec(preset)?;
            if pull {
                println!("[dry-run] Would pull {preset} ({repo})");
                if needs_dflash_pull {
                    let (df_repo, _) = models::resolve_pull_spec("dflash2")?;
                    println!("[dry-run] Would pull dflash2 ({df_repo})");
                }
            } else {
                println!("[dry-run] Recommended model: {preset} ({repo})");
                if needs_dflash_pull {
                    println!("[dry-run] Recommended drafter: dflash2 (`oxil models pull dflash2`)");
                }
            }
        }
        return Ok(());
    }

    let mut saved = user_config::load();
    apply_profile_option(&mut saved, opt);
    let prompted_updates = if choice.is_none()
        && io::stdin().is_terminal()
        && io::stdout().is_terminal()
        && matches!(
            update::update_check_state(&saved),
            UpdateCheckState::DisabledDefault
        ) {
        let decision = prompt_opt_in_updates();
        if let Some(val) = decision {
            saved.check_updates = Some(val);
        }
        decision
    } else {
        None
    };
    user_config::save(&saved)?;
    println!(
        "\nSaved ple_offload = {} in {} (profile: {}).",
        opt.ple_offload,
        user_config::config_path().display(),
        opt.title
    );
    if let Some(no_df) = opt.no_dflash {
        println!("Saved no_dflash = {no_df}.");
    }
    if prompted_updates == Some(true) {
        println!(
            "Saved check_updates = true (opt-in daily GitHub Releases check, zero telemetry)."
        );
    }

    if let Some(preset) = opt.model_preset {
        if pull {
            models::cmd_pull(
                preset,
                models::PullOpts {
                    dir: None,
                    dry_run: false,
                    no_use: false,
                    no_dflash: !needs_dflash_pull,
                    no_vision: false,
                    no_audio: false,
                },
            )?;
        } else {
            let (_, folder) = models::resolve_pull_spec(preset)?;
            let already_local = list_qwen4_checkpoints()
                .into_iter()
                .chain(list_mistral5_checkpoints())
                .any(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case(&folder))
                });
            let dflash_hint = if needs_dflash_pull {
                " && oxil models pull dflash2"
            } else {
                ""
            };
            if already_local {
                println!(
                    "Model '{folder}' is already downloaded locally. Activate it with: `oxil models use {folder}{dflash_hint}` (then `oxil start` or `oxil restart`)."
                );
            } else {
                println!(
                    "Next step: run `oxil models pull {preset}{dflash_hint}` then `oxil start` (or `oxil restart` if already running)."
                );
            }
        }
    }
    Ok(())
}

fn apply_profile_option(saved: &mut user_config::UserConfig, opt: &ProfileOption) {
    saved.ple_offload = Some(opt.ple_offload.to_owned());
    if let Some(no_df) = opt.no_dflash {
        saved.no_dflash = Some(no_df);
    }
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
        let ready: Vec<String> = options
            .iter()
            .filter(|o| o.selectable)
            .map(|o| format!("--choice {}", o.id))
            .collect();
        let hint = if ready.is_empty() {
            "No ready Qwen4-35B option fits this RAM tier yet.".to_owned()
        } else {
            format!("Pick a ready option ({}).", ready.join(" or "))
        };
        return Err(format!(
            "option {} ({}) is planned for v0.2. {hint}",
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

pub(crate) fn parse_opt_in_updates_input(bytes_read: usize, line: &str) -> Option<bool> {
    if bytes_read == 0 {
        return None;
    }
    Some(matches!(
        line.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}

fn prompt_opt_in_updates() -> Option<bool> {
    print!(
        "Optional: check GitHub Releases once a day for new oxil versions (no telemetry)? [y/N]: "
    );
    let _ = io::stdout().flush();
    let mut line = String::new();
    let bytes_read = io::stdin().lock().read_line(&mut line).ok()?;
    parse_opt_in_updates_input(bytes_read, &line)
}

#[cfg(test)]
#[path = "profiles_tests.rs"]
mod tests;
