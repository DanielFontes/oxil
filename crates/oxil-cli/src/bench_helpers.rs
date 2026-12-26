//! Shared benchmark helpers used by both `oxil bench` and `oxil bench --long`.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::json;

use crate::bench_share::compute_cb_run_delta;
use crate::client::HealthInfo;
use crate::discover::{macos_version, sysctl_string, unified_ram_bytes};
use crate::profiles::{PLE_AUTO_MMAP_HIGH_PRECISION_RAM_GIB, PLE_AUTO_MMAP_THRESHOLD_GIB};
use crate::server::ServerConfig;

/// Shared options for `oxil bench` and `oxil bench --long`.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct BenchRunOpts<'a> {
    /// Emit a copy-paste Markdown table.
    pub markdown: bool,
    /// Optional path to write structured JSON report.
    pub out_json: Option<&'a Path>,
    /// Run 4 deterministic quality gates (`--eval`).
    pub eval: bool,
    /// Opt-in transparent submission to the OXIL Shareable Mac Leaderboard (`--share`).
    pub share: bool,
    /// Preview leaderboard JSON without any network call (`--dry-run`).
    pub dry_run: bool,
    /// Skip interactive confirmation prompt for `--share` (`--yes`).
    pub yes: bool,
    /// Explicitly include hardware/Metal diagnostics in `--share` (required with `--yes`).
    pub with_diag: bool,
    /// Omit hardware/Metal diagnostics from `--share` (metrics only).
    pub no_diag: bool,
    /// Optional custom leaderboard API endpoint URL.
    pub leaderboard_url: Option<&'a str>,
}

/// Probed Apple Silicon host and live server configuration shared across bench modes.
pub(crate) struct HostMeta {
    pub(crate) chip: String,
    pub(crate) model_hw: String,
    pub(crate) ram_gb: u64,
    pub(crate) macos: String,
    pub(crate) kv_mode: String,
    pub(crate) ple_offload: String,
    pub(crate) decode_backend: String,
    pub(crate) is_m5: bool,
    pub(crate) is_universal: bool,
}

impl HostMeta {
    pub(crate) fn probe(health: &HealthInfo) -> Self {
        let is_m5 = health.is_mistral5();
        let is_universal = health.is_universal();
        Self {
            chip: sysctl_string("machdep.cpu.brand_string")
                .unwrap_or_else(|| "Apple Silicon".to_owned()),
            model_hw: sysctl_string("hw.model").unwrap_or_else(|| "Mac".to_owned()),
            ram_gb: unified_ram_bytes().unwrap_or(0) / (1024 * 1024 * 1024),
            macos: macos_version().unwrap_or_else(|| "unknown".to_owned()),
            kv_mode: health
                .kv_mode
                .clone()
                .unwrap_or_else(|| "unknown".to_owned()),
            ple_offload: health.ple_offload.clone().unwrap_or_else(|| {
                if is_m5 || is_universal {
                    "n/a"
                } else {
                    "unknown"
                }
                .to_owned()
            }),
            decode_backend: health
                .decode_backend
                .clone()
                .unwrap_or_else(|| "unknown".to_owned()),
            is_m5,
            is_universal,
        }
    }
}

pub(crate) fn format_ctx_label(tokens: usize) -> String {
    if tokens == 0 {
        "0 tok".to_owned()
    } else if tokens.is_multiple_of(1_048_576) {
        format!("{}M", tokens / 1_048_576)
    } else if tokens.is_multiple_of(1_024) {
        format!("{}K", tokens / 1_024)
    } else {
        format!("{tokens} tok")
    }
}

pub(crate) fn format_commas(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().enumerate() {
        if idx > 0 && (s.len() - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub(crate) fn unix_nonce() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |d| {
        let secs = d.as_secs();
        let nanos = u64::from(d.subsec_nanos());
        secs.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ nanos
    })
}

#[derive(Debug, Deserialize)]
struct TelemetryKvRow {
    #[serde(default)]
    ts_unix_ms: u64,
    #[serde(default)]
    prompt_tokens: usize,
    #[serde(default)]
    live_kv_mb: f64,
    #[serde(default)]
    live_indexer_mb: f64,
}

pub(crate) fn chat_req(
    model: &str,
    messages: &serde_json::Value,
    temp: f64,
    max_tokens: usize,
) -> serde_json::Value {
    json!({
        "model": model,
        "messages": messages,
        "temperature": temp,
        "max_tokens": max_tokens,
        "enable_thinking": false
    })
}

pub(crate) fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub(crate) fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

pub(crate) fn format_ctx_k_precise(tokens: usize) -> String {
    #[allow(clippy::cast_precision_loss)]
    if tokens >= 1_000 {
        format!("{:.1}K", tokens as f64 / 1000.0)
    } else {
        format!("{tokens} tok")
    }
}

/// Parses `used = <N>M` (or `G` / `K`) from macOS `sysctl -n vm.swapusage` output into MiB.
pub(crate) fn parse_swap_used_mb(raw: &str) -> Option<f64> {
    let after = raw.split("used =").nth(1)?;
    let token = after.split_whitespace().next()?;
    if let Some(num) = token.strip_suffix('M') {
        num.parse::<f64>().ok()
    } else if let Some(num) = token.strip_suffix('G') {
        num.parse::<f64>().ok().map(|g| g * 1024.0)
    } else if let Some(num) = token.strip_suffix('K') {
        num.parse::<f64>().ok().map(|k| k / 1024.0)
    } else {
        token.parse::<f64>().ok()
    }
}

pub(crate) fn read_swap_used_mb() -> Option<f64> {
    sysctl_string("vm.swapusage").and_then(|s| parse_swap_used_mb(&s))
}

/// Parses `/usr/bin/pmset -g batt` first line (`'AC Power'` -> `Some(true)`, `'Battery Power'` -> `Some(false)`).
pub(crate) fn parse_pmset_on_ac_power(raw: &str) -> Option<bool> {
    let first = raw.lines().next()?;
    if first.contains("'AC Power'") {
        Some(true)
    } else if first.contains("'Battery Power'") {
        Some(false)
    } else {
        None
    }
}

/// Probes whether the Mac is currently running on AC wall power (`Some(false)` = battery).
pub(crate) fn read_on_ac_power() -> Option<bool> {
    let out = Command::new("/usr/bin/pmset")
        .args(["-g", "batt"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_pmset_on_ac_power(&String::from_utf8_lossy(&out.stdout))
}

pub(crate) fn format_swap_warning(
    delta_mb: f64,
    ple_offload: &str,
    ram_gb: u64,
    dual_drafters: bool,
) -> String {
    if ple_offload == "n/a" {
        if ram_gb > 0 && ram_gb <= 48 {
            format!(
                "macOS swapped +{delta_mb:.1} MB during this benchmark. Close heavy apps or use a smaller model (e.g. `swift-qwen4`) for peak numbers on {ram_gb} GB Macs."
            )
        } else {
            format!(
                "macOS swapped +{delta_mb:.1} MB during this benchmark. Close heavy apps or use a smaller quant (e.g. `mistral5-q2.5`) for peak numbers."
            )
        }
    } else if ple_offload == "mmap" {
        if ram_gb > 0 && ram_gb <= 28 && dual_drafters {
            format!(
                "macOS swapped +{delta_mb:.1} MB during this benchmark (PLE mmap is already active). Close heavy apps or pass `--no-mtp` (~530 MB saved) / a smaller quant for peak numbers."
            )
        } else {
            format!(
                "macOS swapped +{delta_mb:.1} MB during this benchmark (PLE mmap is already active). Close heavy apps or use a smaller quant for peak numbers."
            )
        }
    } else {
        format!(
            "macOS swapped +{delta_mb:.1} MB during this benchmark. Close heavy apps or run `oxil config set ple_offload mmap && oxil restart` for peak numbers."
        )
    }
}

pub(crate) fn format_disk_thrash_warning(disk_read_delta_mb: f64) -> String {
    format!(
        "server re-read +{disk_read_delta_mb:.0} MB from disk during this benchmark (silent mmap weight page-cache thrashing even if swap=0 MB). Close heavy apps, pass `--no-dflash`, or use a smaller quant."
    )
}

fn is_loopback_host(host: &str) -> bool {
    matches!(
        host.trim().to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1" | "0.0.0.0" | "::"
    )
}

/// Reads live KV cache bytes from `/health` (`kv_cache_bytes`), falling back to the freshest
/// matching local `telemetry.jsonl` record for loopback servers when `/health` omits it.
pub(crate) fn resolve_kv_cache_bytes(
    cfg: &ServerConfig,
    health: Option<&HealthInfo>,
    since_unix_ms: u64,
    expected_prompt_tokens: usize,
) -> u64 {
    if let Some(h) = health
        && h.kv_cache_bytes > 0
    {
        return h.kv_cache_bytes;
    }
    if !is_loopback_host(&cfg.host) {
        return 0;
    }
    read_kv_bytes_from_telemetry(&cfg.telemetry_file(), since_unix_ms, expected_prompt_tokens)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn read_kv_bytes_from_telemetry(
    path: &Path,
    since_unix_ms: u64,
    expected_prompt_tokens: usize,
) -> u64 {
    let Ok(file) = File::open(path) else {
        return 0;
    };
    let rows: Vec<TelemetryKvRow> = BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str(&l).ok())
        .collect();
    let best = rows
        .iter()
        .rev()
        .take(16)
        .find(|r| {
            r.ts_unix_ms >= since_unix_ms
                && r.live_kv_mb > 0.0
                && (expected_prompt_tokens == 0
                    || r.prompt_tokens.abs_diff(expected_prompt_tokens) <= 128)
        })
        .or_else(|| {
            rows.iter()
                .rev()
                .take(8)
                .find(|r| r.ts_unix_ms >= since_unix_ms && r.live_kv_mb > 0.0)
        });
    best.map_or(0, |r| {
        ((r.live_kv_mb + r.live_indexer_mb.max(0.0)) * 1_000_000.0)
            .round()
            .max(0.0) as u64
    })
}

fn model_looks_high_precision(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    ["6bit", "6-bit", "oq6e", "8bit", "8-bit", "oq8e"]
        .into_iter()
        .any(|needle| {
            let mut pos = 0;
            while let Some(rel) = lower[pos..].find(needle) {
                let idx = pos + rel;
                let prev_digit = lower[..idx]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_digit());
                if !prev_digit {
                    return true;
                }
                pos = idx + needle.len();
            }
            false
        })
}

/// Inspects live server health before running `oxil bench` and flags sub-optimal settings
/// (missing `DFlash2`, swap-prone PLE RAM on `<= 52 GB` Macs or 6/8-bit on `<= 80 GB`,
/// disabled Direct Metal, or memory pressure) so users never unknowingly publish a degraded card.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn collect_bench_warnings(
    h: &HealthInfo,
    ram_gb: u64,
    dflash_local: bool,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let is_m5 = h.is_mistral5();
    let is_univ = h.is_universal();
    if is_m5 {
        if !h.mtp_loaded {
            warnings.push(
                "Mistral 5 built-in MTP depth=3 is disabled (slower decode). Fix: `oxil config unset no_mtp && oxil restart`"
                    .to_owned(),
            );
        }
        if h.kv_mode.as_deref() == Some("fp8") && ram_gb > 0 && ram_gb <= 64 {
            warnings.push(
                "KV cache is `fp8` (2x larger than default `tq4`). Fix: `oxil config set kv_quant tq4 && oxil restart`"
                    .to_owned(),
            );
        }
    } else if is_univ {
        if h.is_glimmer() && !h.dflash_loaded && (ram_gb == 0 || ram_gb >= 32) {
            warnings.push(
                "Muse Glimmer DFlash2 is NOT loaded (~3-4x faster decode with L=16). Fix: `oxil models pull glimmer-dflash2 && oxil restart`"
                    .to_owned(),
            );
        }
    } else {
        if !h.dflash_loaded {
            let fix = if dflash_local {
                "oxil config unset no_dflash && oxil restart"
            } else {
                "oxil models pull dflash2 && oxil restart"
            };
            warnings.push(format!(
                "DFlash2 is NOT loaded (~1.7-2x slower decode). Fix: `{fix}`"
            ));
        }
        let ple_ram = h.ple_offload.as_deref() == Some("ram");
        let high_prec_tight = ram_gb > 0
            && ram_gb <= PLE_AUTO_MMAP_HIGH_PRECISION_RAM_GIB
            && h.loaded_model
                .as_deref()
                .is_some_and(model_looks_high_precision);
        if ple_ram && ((ram_gb > 0 && ram_gb <= PLE_AUTO_MMAP_THRESHOLD_GIB) || high_prec_tight) {
            warnings.push(format!(
                "PLE table is in RAM on a {ram_gb} GB Mac (swap risk). Fix: `oxil config set ple_offload mmap && oxil restart`"
            ));
        }
        if h.kv_mode.as_deref() == Some("bf16") && ram_gb > 0 && ram_gb <= 64 {
            warnings.push(
                "KV cache is `bf16` (6x larger than default `tq4`). Fix: `oxil config set kv_quant tq4 && oxil restart`"
                    .to_owned(),
            );
        }
    }
    if let Some(ref b) = h.decode_backend
        && b.contains("libmlx")
    {
        warnings.push(format!(
            "Direct Metal decode is not fully active (`{b}`). Unset `OXIL_NO_DIRECT_QWEN4` / `OXIL_NO_DIRECT_DFLASH` for peak Direct Metal speed."
        ));
    }
    if let Some(ref p) = h.memory_pressure
        && !p.eq_ignore_ascii_case("ok")
        && !p.eq_ignore_ascii_case("normal")
    {
        let on_q25 = h.loaded_model.as_deref().is_some_and(|m| {
            m.to_ascii_lowercase().contains("q2.5") || m.to_ascii_lowercase().contains("fitq")
        });
        let hint = if is_m5 {
            if (ram_gb > 0 && ram_gb <= 48) || on_q25 {
                "close heavy apps (browsers/IDEs) or switch to `swift-qwen4` for headroom"
            } else {
                "close heavy apps or switch to `mistral5-q2.5`"
            }
        } else if is_univ {
            "close heavy apps or run `oxil config set no_dflash true && oxil restart` / use a smaller model"
        } else {
            "close heavy apps or run `oxil config set ple_offload mmap && oxil restart`"
        };
        warnings.push(format!("Memory pressure is `{p}`; {hint}."));
    }
    if let Some(ref d) = h.diag {
        if d.low_power_mode {
            warnings.push(
                "[BOTTLENECK] macOS Low Power Mode is ON (severely throttles GPU clocks). Disable it in System Settings > Battery."
                    .to_owned(),
            );
        }
        if matches!(d.thermal_state.as_str(), "serious" | "critical") {
            warnings.push(format!(
                "[BOTTLENECK] macOS thermal throttling active (`{}`). Let the Mac cool before benchmarking.",
                d.thermal_state
            ));
        }
        if d.cb_commits >= 20 && d.cb_overhead_ms > 5.0 {
            let hint = overhead_bottleneck_hint(h.decode_backend.as_deref(), d.m4_feedback_enabled);
            warnings.push(format!(
                "[BOTTLENECK] Metal commit/driver overhead is {:.1} ms/CB (GPU {:.1} ms vs wall {:.1} ms across {} CBs). {hint}",
                d.cb_overhead_ms, d.cb_mean_gpu_ms, d.cb_mean_wait_ms, d.cb_commits
            ));
        }
        if !d.metal4_fallback_reason.is_empty() && d.metal4_fallback_reason != "none" {
            let weights_gib = d.weight_residency_bytes as f64 / 1_073_741_824.0;
            let budget_gib = d.working_set_bytes as f64 / 1_073_741_824.0;
            warnings.push(format!(
                "[INFO] Metal 4 -> Metal 3 fallback (`{}`): weights {weights_gib:.2} GiB vs working set {budget_gib:.2} GiB.",
                d.metal4_fallback_reason
            ));
        }
        if let Some(al) = d.spec_mean_accept_len
            && al > 0.0
            && al < 1.5
        {
            warnings.push(format!(
                "[BOTTLENECK] Low speculative acceptance ({al:.2} tok/step) — drafter overhead may outweigh gain."
            ));
        }
        if !d.active_oxil_envs.is_empty() {
            warnings.push(format!(
                "[INFO] Active OXIL_* env overrides: {}",
                d.active_oxil_envs.join(", ")
            ));
        }
    }
    warnings
}

/// Checks post-run `/health` deltas after `oxil bench` finishes (Issue #69 fix: catches
/// commit/driver overhead, GPU queue stalls, or thermal throttling that occurred during the run).
#[must_use]
pub(crate) fn collect_post_bench_warnings(
    before: &HealthInfo,
    after: Option<&HealthInfo>,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let Some(ha) = after else {
        return warnings;
    };
    let stalls_delta = ha.gpu_stalls_total.saturating_sub(before.gpu_stalls_total);
    if stalls_delta > 0 {
        warnings.push(format!(
            "[BOTTLENECK] Metal 4 GPU queue stalled {stalls_delta} time(s) (>30 s) during this benchmark."
        ));
    }
    if let Some(ref d) = ha.diag {
        let cb = compute_cb_run_delta(before.diag.as_ref(), d);
        if cb.commits >= 20 && cb.overhead_ms > 5.0 {
            let hint =
                overhead_bottleneck_hint(ha.decode_backend.as_deref(), d.m4_feedback_enabled);
            warnings.push(format!(
                "[BOTTLENECK] Metal commit/driver overhead during this run was {:.1} ms/CB (GPU {:.1} ms vs wall {:.1} ms across {} CBs). {hint}",
                cb.overhead_ms, cb.mean_gpu_ms, cb.mean_wait_ms, cb.commits
            ));
        }
        let was_hot = before
            .diag
            .as_ref()
            .is_some_and(|b| matches!(b.thermal_state.as_str(), "serious" | "critical"));
        if !was_hot && matches!(d.thermal_state.as_str(), "serious" | "critical") {
            warnings.push(format!(
                "[BOTTLENECK] macOS entered `{}` thermal state during this benchmark (scores may be throttled).",
                d.thermal_state
            ));
        }
        let was_lpm = before.diag.as_ref().is_some_and(|b| b.low_power_mode);
        if !was_lpm && d.low_power_mode {
            warnings.push(
                "[BOTTLENECK] macOS Low Power Mode turned ON during this benchmark (throttles GPU clocks)."
                    .to_owned(),
            );
        }
    }
    warnings
}

/// Emits post-run swap, disk-thrash, and Metal delta warnings to stderr.
pub(crate) fn emit_post_bench_notices(
    swap_delta_mb: Option<f64>,
    disk_read_delta_mb: Option<f64>,
    ple_offload: &str,
    ram_gb: u64,
    dual_drafters: bool,
    before: &HealthInfo,
    after: Option<&HealthInfo>,
) {
    if let Some(delta) = swap_delta_mb
        && delta > 128.0
    {
        eprintln!(
            "\n[!] {}",
            format_swap_warning(delta, ple_offload, ram_gb, dual_drafters)
        );
    }
    if let Some(disk_mb) = disk_read_delta_mb
        && disk_mb > 512.0
    {
        eprintln!("\n[!] {}", format_disk_thrash_warning(disk_mb));
    }
    for w in collect_post_bench_warnings(before, after) {
        eprintln!("\n[!] {w}");
    }
}

fn overhead_bottleneck_hint(
    decode_backend: Option<&str>,
    m4_feedback_enabled: bool,
) -> &'static str {
    let on_metal3 = decode_backend.is_some_and(|b| b.contains("metal3"));
    if on_metal3 {
        "Check background GPU load or thermal throttling."
    } else if m4_feedback_enabled {
        "Try `OXIL_M4_FEEDBACK=0` or `OXIL_NO_METAL4=1`."
    } else {
        "Try `OXIL_NO_METAL4=1`."
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pmset_ac_and_battery_power_states() {
        assert_eq!(
            parse_pmset_on_ac_power(
                "Now drawing from 'AC Power'\n -InternalBattery-0\t100%; charged"
            ),
            Some(true)
        );
        assert_eq!(
            parse_pmset_on_ac_power(
                "Now drawing from 'Battery Power'\n -InternalBattery-0\t82%; discharging"
            ),
            Some(false)
        );
        assert_eq!(parse_pmset_on_ac_power(""), None);
    }

    #[test]
    fn post_bench_warning_catches_run_delta_overhead_even_when_pre_run_was_clean()
    -> Result<(), String> {
        let before: HealthInfo = serde_json::from_value(serde_json::json!({
            "loaded_model": "Qwen3-4B-4bit",
            "gpu_stalls_total": 0,
            "diag": {
                "cb_commits": 20,
                "cb_gpu_timed_commits": 20,
                "cb_mean_wait_ms": 2.4,
                "cb_mean_gpu_ms": 2.3,
                "cb_overhead_ms": 0.1,
                "thermal_state": "nominal",
                "low_power_mode": false
            }
        }))
        .map_err(|e| e.to_string())?;
        let after: HealthInfo = serde_json::from_value(serde_json::json!({
            "loaded_model": "Qwen3-4B-4bit",
            "gpu_stalls_total": 1,
            "diag": {
                "cb_commits": 220,
                "cb_gpu_timed_commits": 220,
                "cb_mean_wait_ms": 11.4,
                "cb_mean_gpu_ms": 3.3,
                "cb_overhead_ms": 8.1,
                "thermal_state": "serious",
                "low_power_mode": false
            }
        }))
        .map_err(|e| e.to_string())?;
        let warns = collect_post_bench_warnings(&before, Some(&after));
        assert!(warns.iter().any(|w| w.contains("overhead during this run")));
        assert!(warns.iter().any(|w| w.contains("stalled 1 time(s)")));
        assert!(warns.iter().any(|w| w.contains("`serious` thermal state")));
        Ok(())
    }

    #[test]
    fn metal3_overhead_warning_omits_metal4_env_suggestions() -> Result<(), String> {
        let h: HealthInfo = serde_json::from_value(serde_json::json!({
            "loaded_model": "Muse-Glimmer-1.5-30B-MLX-4bit",
            "decode_backend": "direct-metal3",
            "diag": {
                "cb_commits": 434,
                "cb_gpu_timed_commits": 434,
                "cb_mean_wait_ms": 837.3,
                "cb_mean_gpu_ms": 826.0,
                "cb_overhead_ms": 11.3,
                "m4_feedback_enabled": false,
                "thermal_state": "nominal",
                "low_power_mode": false
            }
        }))
        .map_err(|e| e.to_string())?;
        let warns = collect_bench_warnings(&h, 24, true);
        let ovh = warns
            .iter()
            .find(|w| w.contains("Metal commit/driver overhead"))
            .ok_or_else(|| "expected overhead warning".to_owned())?;
        assert!(!ovh.contains("OXIL_NO_METAL4=1"));
        assert!(!ovh.contains("OXIL_M4_FEEDBACK=0"));
        Ok(())
    }
}
