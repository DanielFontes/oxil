//! `NVMe` SSD HYPIC cache inspection and cleanup (`oxil cache [status|clear]`).

use std::fs;
use std::path::Path;
use std::time::SystemTime;

use crate::discover::format_bytes;
use crate::server::{self, ServerConfig};

/// Snapshot of on-disk `HYPIC-Qwen4` `NVMe` cache contents.
#[derive(Debug, Clone, Default)]
pub struct CacheSummary {
    /// Total bytes across `chunks/` and `boundaries/`.
    pub cache_bytes: u64,
    /// Number of chunk `.safetensors` payload files.
    pub chunk_blobs: usize,
    /// Number of boundary manifest `.json` files.
    pub boundary_files: usize,
    /// Total files inside `chunks/` and `boundaries/`.
    pub total_files: usize,
    /// Combined size of `server.log` + `telemetry.jsonl`.
    pub log_bytes: u64,
    /// Oldest mtime across cached files, if any.
    pub oldest: Option<SystemTime>,
    /// Newest mtime across cached files, if any.
    pub newest: Option<SystemTime>,
}

/// Inspects `cache_dir` (`chunks/` + `boundaries/`) without touching any files.
pub fn inspect_cache(cache_dir: &Path) -> CacheSummary {
    let mut sum = CacheSummary::default();
    scan_subdir(&cache_dir.join("chunks"), true, &mut sum);
    scan_subdir(&cache_dir.join("boundaries"), false, &mut sum);
    for meta_file in ["server.log", "telemetry.jsonl"] {
        if let Ok(m) = fs::metadata(cache_dir.join(meta_file)) {
            sum.log_bytes = sum.log_bytes.saturating_add(m.len());
        }
    }
    sum
}

/// Prints a TUI summary of the `NVMe` SSD HYPIC cache.
#[allow(clippy::cast_precision_loss)]
pub fn cmd_status(cfg: &ServerConfig) {
    let s = inspect_cache(&cfg.cache_dir);
    let quota_bytes = cfg.ssd_max_gb.saturating_mul(1024 * 1024 * 1024);
    let bar = if quota_bytes > 0 {
        let pct = ((s.cache_bytes as f64 / quota_bytes as f64) * 100.0).min(100.0);
        format!("{} {pct:.0}%", usage_bar(s.cache_bytes, quota_bytes, 16))
    } else {
        "unlimited".to_owned()
    };
    let quota_label = if cfg.ssd_max_gb > 0 {
        format!("{} GiB", cfg.ssd_max_gb)
    } else {
        "unlimited".to_owned()
    };

    println!("oxil cache ({})\n", cfg.cache_dir.display());
    println!(
        "  SSD usage   : {} / {}  {}",
        format_bytes(s.cache_bytes),
        quota_label,
        bar
    );
    println!(
        "  HYPIC store : {} chunks (.safetensors) | {} boundaries | {} files total",
        s.chunk_blobs, s.boundary_files, s.total_files
    );
    if let (Some(old), Some(new)) = (s.oldest, s.newest) {
        println!(
            "  Age range   : oldest {} | newest {}",
            format_age(old),
            format_age(new)
        );
    }
    println!(
        "  Logs/stats  : {} (preserved on clear)",
        format_bytes(s.log_bytes)
    );
    println!(
        "\nPurge NVMe cache: `oxil cache clear` (or `oxil cache clear --restart` while running)"
    );
}

/// Removes `chunks/` and `boundaries/` while preserving logs, telemetry, and PID files.
pub fn cmd_clear(cfg: &ServerConfig, restart_if_running: bool) -> Result<(), String> {
    let was_running = server::running_pid(cfg).is_some();
    if was_running && !restart_if_running {
        return Err(
            "oxil-server is currently running; clearing NVMe chunks underneath a live server would \
             desync its in-memory index.\nStop it first (`oxil stop`) or pass `oxil cache clear --restart`."
                .to_owned(),
        );
    }
    if was_running {
        server::cmd_stop(cfg);
    }

    let before = inspect_cache(&cfg.cache_dir);
    remove_dir_contents(&cfg.cache_dir.join("chunks"))?;
    remove_dir_contents(&cfg.cache_dir.join("boundaries"))?;
    println!(
        "Cleared {} ({} files) from {} (logs & telemetry preserved).",
        format_bytes(before.cache_bytes),
        before.total_files,
        cfg.cache_dir.display()
    );

    if was_running && restart_if_running {
        server::cmd_start(cfg, &[], false)?;
    }
    Ok(())
}

/// Renders a fixed-width Unicode usage bar (`[████████░░░░]`).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn usage_bar(used: u64, total: u64, width: usize) -> String {
    if total == 0 || width == 0 {
        return format!("[{}]", "░".repeat(width));
    }
    let ratio = (used as f64 / total as f64).clamp(0.0, 1.0);
    let filled = (ratio * width as f64).round() as usize;
    let empty = width.saturating_sub(filled);
    format!("[{}{}]", "█".repeat(filled), "░".repeat(empty))
}

fn scan_subdir(dir: &Path, is_chunks: bool, sum: &mut CacheSummary) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        sum.cache_bytes = sum.cache_bytes.saturating_add(meta.len());
        sum.total_files += 1;
        let path = entry.path();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if is_chunks && ext == "safetensors" {
            sum.chunk_blobs += 1;
        } else if !is_chunks && ext == "json" {
            sum.boundary_files += 1;
        }
        if let Ok(mt) = meta.modified() {
            sum.oldest = Some(sum.oldest.map_or(mt, |cur| cur.min(mt)));
            sum.newest = Some(sum.newest.map_or(mt, |cur| cur.max(mt)));
        }
    }
}

fn remove_dir_contents(dir: &Path) -> Result<(), String> {
    if !dir.is_dir() {
        return Ok(());
    }
    let entries = fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("cannot read entry in {}: {e}", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            fs::remove_dir_all(&path)
                .map_err(|e| format!("cannot remove {}: {e}", path.display()))?;
        } else {
            fs::remove_file(&path).map_err(|e| format!("cannot remove {}: {e}", path.display()))?;
        }
    }
    Ok(())
}

fn format_age(ts: SystemTime) -> String {
    let Ok(elapsed) = SystemTime::now().duration_since(ts) else {
        return "just now".to_owned();
    };
    let secs = elapsed.as_secs();
    if secs < 60 {
        format!("{secs}s ago")
    } else if secs < 3600 {
        format!("{}m ago", secs / 60)
    } else if secs < 86_400 {
        format!("{}h ago", secs / 3600)
    } else {
        format!("{}d ago", secs / 86_400)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_and_clear_preserves_logs_and_telemetry() {
        let tmp = std::env::temp_dir().join(format!("oxil-cache-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(tmp.join("chunks")).ok();
        fs::create_dir_all(tmp.join("boundaries")).ok();
        fs::write(tmp.join("chunks/abc.safetensors"), vec![0u8; 4096]).ok();
        fs::write(tmp.join("chunks/abc.json"), b"{}").ok();
        fs::write(tmp.join("boundaries/b1.json"), b"{}").ok();
        fs::write(tmp.join("server.log"), b"log-line\n").ok();
        fs::write(tmp.join("telemetry.jsonl"), b"{}\n").ok();

        let sum = inspect_cache(&tmp);
        assert_eq!(sum.chunk_blobs, 1);
        assert_eq!(sum.boundary_files, 1);
        assert_eq!(sum.total_files, 3);
        assert_eq!(sum.cache_bytes, 4100);
        assert!(sum.log_bytes >= 12);

        remove_dir_contents(&tmp.join("chunks")).ok();
        remove_dir_contents(&tmp.join("boundaries")).ok();
        let after = inspect_cache(&tmp);
        assert_eq!(after.total_files, 0);
        assert_eq!(after.cache_bytes, 0);
        assert!(tmp.join("server.log").is_file());
        assert!(tmp.join("telemetry.jsonl").is_file());
        let _ = fs::remove_dir_all(&tmp);
    }
}
