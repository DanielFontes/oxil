//! Live refreshing TUI status monitor (`oxil status --watch`).

use std::fmt::Write as _;
use std::io::{self, Write as _};
use std::thread;
use std::time::Duration;

use crate::cache;
use crate::client;
use crate::discover::{format_bytes, sysctl_string, unified_ram_bytes};
use crate::server::{self, ServerConfig};
use crate::stats;
use crate::update;

/// Runs the live TUI status dashboard (once when `once == true`, or refreshing every `interval_secs`).
pub fn cmd_watch(cfg: &ServerConfig, interval_secs: u64, once: bool) -> Result<(), String> {
    let interval = Duration::from_secs(interval_secs.max(1));
    let is_tty = stdout_is_tty();
    loop {
        if is_tty && !once {
            print!("\x1b[2J\x1b[H");
        }
        let frame = render_frame(cfg, interval_secs, once);
        print!("{frame}");
        let _ = io::stdout().flush();
        if once {
            return Ok(());
        }
        thread::sleep(interval);
    }
}

/// Renders a single snapshot of the live status dashboard.
pub fn render_frame(cfg: &ServerConfig, interval_secs: u64, once: bool) -> String {
    let mut out = String::with_capacity(1024);
    let chip =
        sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".to_owned());
    let total_ram = unified_ram_bytes().unwrap_or(0);
    let total_gib = total_ram / (1024 * 1024 * 1024);
    let mode_tag = if once {
        "snapshot".to_owned()
    } else {
        format!("watch {interval_secs}s · Ctrl+C to quit")
    };

    out.push_str(
        "┌────────────────────────────────────────────────────────────────────────────────┐\n",
    );
    push_row(
        &mut out,
        &format!("oxil live · {chip} ({total_gib} GB) · {mode_tag}"),
    );
    out.push_str(
        "├────────────────────────────────────────────────────────────────────────────────┤\n",
    );
    push_health_section(&mut out, cfg, total_ram, total_gib);
    out.push_str(
        "├────────────────────────────────────────────────────────────────────────────────┤\n",
    );
    push_telemetry_and_cache(&mut out, cfg);
    out.push_str(
        "└────────────────────────────────────────────────────────────────────────────────┘\n",
    );
    out
}

#[allow(clippy::cast_precision_loss)]
fn push_health_section(out: &mut String, cfg: &ServerConfig, total_ram: u64, total_gib: u64) {
    let Ok(h) = client::get_health(&cfg.host, cfg.port) else {
        push_row(
            out,
            &format!("State    : STOPPED @ {} (run `oxil start`)", cfg.base_url()),
        );
        if let Some(latest) = update::cached_update_if_opted_in(cfg) {
            push_row(
                out,
                &format!(
                    "Update   : v{} -> v{latest} available (run: oxil upgrade)",
                    update::CURRENT_VERSION
                ),
            );
        }
        return;
    };
    let pid = server::running_pid(cfg).map_or_else(|| "?".to_owned(), |p| p.to_string());
    let model = h.loaded_model.as_deref().unwrap_or("none");
    let kv = h.kv_mode.as_deref().unwrap_or("-");
    let ple = h.ple_offload.as_deref().unwrap_or("-");
    let ctx_k = h.max_context_tokens.unwrap_or(0) / 1024;
    let mlx = h.mlx_version.as_deref().unwrap_or("-");
    let drafter = match (h.dflash_loaded, h.mtp_loaded) {
        (true, true) => "DFlash2+MTP",
        (true, false) => "DFlash2",
        (false, true) => "MTP",
        (false, false) => "none",
    };
    let pres = h.memory_pressure.as_deref().unwrap_or("Normal");
    let ram_bar = cache::usage_bar(h.phys_footprint_bytes, total_ram, 14);
    let ram_pct = if total_ram > 0 {
        (h.phys_footprint_bytes as f64 / total_ram as f64) * 100.0
    } else {
        0.0
    };

    push_row(
        out,
        &format!(
            "State    : RUNNING (PID {pid}) @ {} (mlx {mlx})",
            cfg.base_url()
        ),
    );
    if let Some(msg) =
        update::server_version_mismatch_compact(h.version.as_deref(), update::CURRENT_VERSION)
    {
        push_row(out, &format!("Version  : WARN {msg}"));
    }
    if let Some(latest) = update::cached_update_if_opted_in(cfg) {
        push_row(
            out,
            &format!(
                "Update   : v{} -> v{latest} available (run: oxil upgrade)",
                update::CURRENT_VERSION
            ),
        );
    }
    push_row(out, &format!("Model    : {model} ({ctx_k}K)"));
    let vis = server::format_vision_status(&h);
    let backend = h
        .decode_backend
        .as_deref()
        .map_or_else(String::new, |b| format!("{b} | "));
    push_row(
        out,
        &format!("Engine   : {backend}kv={kv} | ple={ple} | {drafter} | vis={vis}"),
    );
    push_row(
        out,
        &format!(
            "Memory   : {} / {total_gib} GB {ram_bar} {ram_pct:4.1}% | GPU {} | {pres}",
            format_bytes(h.phys_footprint_bytes),
            format_bytes(h.gpu_active_bytes),
        ),
    );
}

fn push_telemetry_and_cache(out: &mut String, cfg: &ServerConfig) {
    match stats::read_recent_snapshot(&cfg.telemetry_file(), 20) {
        Ok(Some(snap)) => {
            let ttft = snap
                .ttft_p50
                .map_or_else(|| "-".to_owned(), |v| format!("{v:.1} ms"));
            let dec = snap
                .decode_p50
                .map_or_else(|| "-".to_owned(), |v| format!("{v:.1}"));
            let dec_max = snap
                .decode_max
                .map_or_else(|| "-".to_owned(), |v| format!("{v:.1}"));
            push_row(
                out,
                &format!(
                    "Stats({}) : hot={}/{} | TTFT p50={ttft} | Dec p50={dec} / max {dec_max} t/s",
                    snap.count, snap.hot_hits, snap.count
                ),
            );
            let mode = if snap.last.mode.is_empty() {
                "-"
            } else {
                &snap.last.mode
            };
            push_row(
                out,
                &format!(
                    "Last req : {mode} | in={} out={} | TTFT={:.0} ms | {:.1} t/s | T={:.2}",
                    snap.last.prompt_tokens,
                    snap.last.completion_tokens,
                    snap.last.ttft_ms,
                    snap.last.decode_tok_s,
                    snap.last.temperature
                ),
            );
        }
        _ => push_row(out, "Stats    : no requests recorded yet"),
    }

    let c = cache::inspect_cache(&cfg.cache_dir);
    let quota_bytes = cfg.ssd_max_gb.saturating_mul(1024 * 1024 * 1024);
    let ssd_bar = cache::usage_bar(c.cache_bytes, quota_bytes, 14);
    push_row(
        out,
        &format!(
            "NVMe SSD : {} / {} GiB {ssd_bar} ({} chunks, {} bounds)",
            format_bytes(c.cache_bytes),
            cfg.ssd_max_gb,
            c.chunk_blobs,
            c.boundary_files
        ),
    );
}

fn push_row(out: &mut String, text: &str) {
    let _ = writeln!(out, "│ {:<78} │", truncate(text, 78));
}

fn truncate(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_owned()
    } else if max_chars > 1 {
        let mut t: String = s.chars().take(max_chars - 1).collect();
        t.push('…');
        t
    } else {
        s.chars().take(max_chars).collect()
    }
}

fn stdout_is_tty() -> bool {
    // SAFETY: `isatty` only queries whether fd 1 is connected to a terminal.
    #[allow(unsafe_code)]
    unsafe {
        libc::isatty(libc::STDOUT_FILENO) != 0
    }
}
