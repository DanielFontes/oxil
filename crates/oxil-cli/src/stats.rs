//! Telemetry summary (`oxil stats`) and snapshot helper for `oxil status --watch`.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use serde::Deserialize;

use crate::server::ServerConfig;

/// Single parsed request record from `telemetry.jsonl`.
#[derive(Debug, Clone, Deserialize)]
pub struct TelemetryRow {
    /// Whether this request hit a hot in-RAM session slot.
    #[serde(default)]
    pub hot_hit: bool,
    /// Cache resolution mode (`hot_live`, `prefix_restore`, `cold`, etc.).
    #[serde(default, alias = "cache_mode")]
    pub mode: String,
    /// Prompt token count.
    #[serde(default)]
    pub prompt_tokens: usize,
    /// Time to first token in milliseconds.
    #[serde(default)]
    pub ttft_ms: f64,
    /// Decode throughput in tokens/sec.
    #[serde(default)]
    pub decode_tok_s: f64,
    /// Generated completion tokens.
    #[serde(default)]
    pub completion_tokens: usize,
    /// Active Metal GPU memory in GB after the request.
    #[serde(default)]
    pub gpu_active_gb_after: f64,
    /// Effective sampling temperature used for the request.
    #[serde(default, alias = "temp")]
    pub temperature: f32,
}

/// Aggregated statistics over the last `N` telemetry entries.
#[derive(Debug, Clone)]
pub struct TelemetrySnapshot {
    /// Number of aggregated rows.
    pub count: usize,
    /// Number of hot-session hits.
    pub hot_hits: usize,
    /// Median TTFT (ms).
    pub ttft_p50: Option<f64>,
    /// Max TTFT (ms).
    pub ttft_max: Option<f64>,
    /// Median decode throughput (tok/s, completion >= 8 tok).
    pub decode_p50: Option<f64>,
    /// Max decode throughput (tok/s, completion >= 8 tok).
    pub decode_max: Option<f64>,
    /// Min active GPU memory (GB).
    pub gpu_min: Option<f64>,
    /// Max active GPU memory (GB).
    pub gpu_max: Option<f64>,
    /// Most recent active GPU memory (GB).
    pub gpu_last: Option<f64>,
    /// Most recent request row.
    pub last: TelemetryRow,
}

/// Reads and summarizes up to `limit` most recent rows from `telemetry.jsonl`.
pub fn read_recent_snapshot(
    path: &Path,
    limit: usize,
) -> Result<Option<TelemetrySnapshot>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut rows: Vec<TelemetryRow> = BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str(&l).ok())
        .collect();
    if rows.is_empty() {
        return Ok(None);
    }
    if rows.len() > limit {
        rows = rows.split_off(rows.len() - limit);
    }
    let count = rows.len();
    let hot_hits = rows.iter().filter(|r| r.hot_hit).count();
    let mut ttfts: Vec<f64> = rows
        .iter()
        .map(|r| r.ttft_ms)
        .filter(|&v| v > 0.0)
        .collect();
    let mut decs: Vec<f64> = rows
        .iter()
        .filter(|r| r.decode_tok_s > 0.0 && r.completion_tokens >= 8)
        .map(|r| r.decode_tok_s)
        .collect();
    let gpus: Vec<f64> = rows
        .iter()
        .map(|r| r.gpu_active_gb_after)
        .filter(|&v| v > 0.0)
        .collect();
    let last = rows.pop().ok_or_else(|| "empty telemetry".to_owned())?;
    Ok(Some(TelemetrySnapshot {
        count,
        hot_hits,
        ttft_p50: median(&mut ttfts),
        ttft_max: max_f64(&ttfts),
        decode_p50: median(&mut decs),
        decode_max: max_f64(&decs),
        gpu_min: min_f64(&gpus),
        gpu_max: max_f64(&gpus),
        gpu_last: gpus.last().copied(),
        last,
    }))
}

/// Summarizes recent requests from `telemetry.jsonl` natively in Rust.
pub fn cmd_stats(cfg: &ServerConfig, limit: usize) -> Result<(), String> {
    let path = cfg.telemetry_file();
    let Some(snap) = read_recent_snapshot(&path, limit)? else {
        println!("No telemetry recorded yet at {}.", path.display());
        return Ok(());
    };
    println!(
        "oxil stats (last {} requests): hot_hit={}/{}",
        snap.count, snap.hot_hits, snap.count
    );
    if let (Some(p50), Some(mx)) = (snap.ttft_p50, snap.ttft_max) {
        println!("  TTFT  : p50={p50:.1} ms | max={mx:.1} ms");
    }
    if let (Some(p50), Some(mx)) = (snap.decode_p50, snap.decode_max) {
        println!("  Decode: p50={p50:.1} tok/s | max={mx:.1} tok/s");
    }
    if let (Some(mn), Some(mx), Some(last)) = (snap.gpu_min, snap.gpu_max, snap.gpu_last) {
        println!("  GPU   : {mn:.2}..{mx:.2} GB (last={last:.2} GB)");
    }
    Ok(())
}

fn median(vals: &mut [f64]) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some(f64::midpoint(vals[mid - 1], vals[mid]))
    }
}

fn min_f64(vals: &[f64]) -> Option<f64> {
    vals.iter().copied().reduce(f64::min)
}

fn max_f64(vals: &[f64]) -> Option<f64> {
    vals.iter().copied().reduce(f64::max)
}
