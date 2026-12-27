//! Transparent, strictly opt-in Mac Leaderboard sharing (`oxil bench --share`).
//!
//! Privacy & security guarantees:
//! - Never runs without explicit `--share`.
//! - Strips all local file paths, usernames, hostnames, prompts, and IP data.
//! - Displays the exact public JSON payload before asking `[y/N]` confirmation (fails closed
//!   on non-TTY unless `--yes` is passed; `--dry-run` performs zero network I/O).
//! - Uses `/usr/bin/curl -q -sS --proto =https` with JSON piped via stdin (zero TLS crates,
//!   never leaks payload on the process command line, ignores `~/.curlrc`).

use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

use crate::bench_eval::{EvalReport, sha256_hex};
use crate::client::{HealthDiag, HealthInfo};
use crate::update::CURRENT_VERSION;

/// Default public endpoint for the OXIL Mac Leaderboard.
pub const DEFAULT_LEADERBOARD_URL: &str = "https://oxil.dev/api/leaderboard";

/// Fails closed before `--share` if the running `oxil-server` does not match `oxil` CLI's version
/// (prevents stale server binaries from uploading mismatched metadata to `oxil.dev/leaderboard`).
pub fn verify_share_server_version(health: &HealthInfo) -> Result<(), String> {
    match health.version.as_deref().map(str::trim) {
        Some(v) if v == CURRENT_VERSION => Ok(()),
        Some(v) if !v.is_empty() => Err(format!(
            "version mismatch: running oxil-server is v{v} while oxil CLI is v{CURRENT_VERSION}; \
             run `oxil restart` before sharing to the leaderboard (or omit `--share`)."
        )),
        _ => Err(format!(
            "running oxil-server did not report its version on /health (expected v{CURRENT_VERSION}); \
             run `oxil restart` before sharing to the leaderboard."
        )),
    }
}

/// Options controlling `oxil bench --share`.
#[derive(Debug, Clone)]
pub struct ShareOpts<'a> {
    /// Print target URL and exact public JSON without making any network call.
    pub dry_run: bool,
    /// Skip interactive `[y/N]` confirmation prompt (required in non-TTY scripts).
    pub yes: bool,
    /// Optional custom endpoint override (defaults to `https://oxil.dev/api/leaderboard`).
    pub endpoint_url: Option<&'a str>,
}

/// Public, auditable Mac Leaderboard submission payload (`schema_version = "oxil-lb-v1"`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct LeaderboardSubmission {
    /// Fixed wire schema version.
    pub schema_version: String,
    /// Benchmark mode (`"standard"`, `"quick"`, or `"long"`).
    pub mode: String,
    /// `oxil` binary version (e.g. `"0.2.0"`).
    pub oxil_version: String,
    /// Apple Silicon chip brand (e.g. `"Apple M4 Max"`).
    pub chip: String,
    /// Mac hardware identifier (e.g. `"Mac16,5"`).
    pub model_hw: String,
    /// Unified memory in GiB.
    pub ram_gb: u64,
    /// macOS version string.
    pub macos: String,
    /// Loaded model display name (folder basename only, never a filesystem path).
    pub loaded_model: String,
    /// Model architecture identifier (e.g. `"qwen4"`, `"mistral5_nemochonk"`, `"muse_glimmer"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    /// Checkpoint format identifier (`"gguf"`, `"fitq"`, `"mlx"`, `"native"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_format: Option<String>,
    /// Short SHA-256 of the model's `config.json` / `params.json` (proves exact checkpoint).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_fingerprint_sha256: Option<String>,
    /// Active Metal backend (`"direct-metal4"`, `"direct-metal4-nax"`, etc.).
    pub decode_backend: String,
    /// KV cache quantization (`"tq4"`, `"bf16"`, `"fp8"`).
    pub kv_mode: String,
    /// PLE backing (`"ram"`, `"mmap"`, `"n/a"`).
    pub ple_offload: String,
    /// Whether `DFlash2` drafter was active.
    pub dflash_loaded: bool,
    /// Whether `MTP` head was active.
    pub mtp_loaded: bool,
    /// Primary greedy coding decode speed (`tok/s`), when measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coding_greedy_tok_s: Option<f64>,
    /// Sampled coding decode speed (`tok/s`), when measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coding_temp06_tok_s: Option<f64>,
    /// Prefill prompt tokens.
    pub prefill_tokens: usize,
    /// Cold prefill throughput (`tok/s`).
    pub prefill_tok_s: f64,
    /// Cold short TTFT (`ms`), when measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cold_short_ttft_ms: Option<f64>,
    /// Turn-2 HotSession TTFT (`ms`).
    pub hot_live_ttft_ms: f64,
    /// Decode speed at context (`tok/s`), when measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hot_decode_tok_s: Option<f64>,
    /// Live KV cache footprint (`MiB`), when measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache_mib: Option<f64>,
    /// Measured macOS swap delta (`MB`), when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swap_delta_mb: Option<f64>,
    /// `true` iff swap delta was measured and `<= 16.0 MB`.
    pub zero_swap_verified: bool,
    /// Long-context NIAH recall string (e.g. `"2/2"`), when `--long` ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub niah_recall: Option<String>,
    /// Optional deterministic `--eval` verification summary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval: Option<EvalSummary>,
    /// `true` iff `--eval` ran and passed 100 % (or `--long` NIAH passed 2/2).
    pub quality_verified: bool,
    /// Optional privacy-safe hardware & Metal run-delta diagnostics (numbers & strict enums only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diag: Option<ShareDiag>,
    /// SHA-256 over the canonical metric fields (tamper-evident integrity digest).
    pub payload_sha256: String,
}

/// Privacy-safe numeric/enum Metal diagnostic summary for `oxil bench --share`.
/// Never contains file paths, usernames, hostnames, env vars, prompts, or raw logs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct ShareDiag {
    /// Apple GPU family (`7`=M1, `8`=M2, `9`=M3/M4, `10`=M5, `11`=M6).
    pub apple_family: u32,
    /// Hardware GPU core count.
    pub gpu_cores: u32,
    /// Effective working set (`MiB`).
    pub working_set_mb: u64,
    /// Static weight residency (`MiB`).
    pub weight_residency_mb: u64,
    /// Whether static weight residency hit its ceiling.
    pub residency_capped: bool,
    /// Whether `requestResidency` wired pinning was active.
    pub residency_pinned: bool,
    /// Active zero-copy mmap alignment (`8` or `16`), when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_nocopy_align: Option<u32>,
    /// Metal 4 -> Metal 3 fallback reason enum (`"none"` when Metal 4 is active).
    pub metal4_fallback_reason: String,
    /// Active prefill backend enum (`"direct-metal4"`, `"libmlx"`, etc.).
    pub prefill_backend: String,
    /// macOS thermal state enum (`"nominal"`, `"fair"`, `"serious"`, `"critical"`).
    pub thermal_state: String,
    /// Whether macOS Low Power Mode was enabled.
    pub low_power_mode: bool,
    /// Whether the Mac was plugged into AC wall power (`false` = running on battery).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub on_ac_power: Option<bool>,
    /// Server disk bytes re-read during this benchmark run (`MiB`, exposes silent mmap thrashing).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk_read_delta_mb: Option<f64>,
    /// Completed Metal command buffers during this benchmark run (delta).
    pub cb_commits: u64,
    /// GPU-timed Metal command buffers during this benchmark run (delta).
    pub cb_gpu_timed_commits: u64,
    /// Mean wall-clock CB wait during this benchmark run (`ms`).
    pub cb_mean_wait_ms: f64,
    /// Mean GPU execution per CB during this benchmark run (`ms`).
    pub cb_mean_gpu_ms: f64,
    /// Estimated driver/commit overhead per CB during this benchmark run (`ms`).
    pub cb_overhead_ms: f64,
    /// Peak observed CB wait (`ms`).
    pub cb_max_wait_ms: f64,
    /// Metal 4 GPU stalls (>30 s) observed during this benchmark run (delta).
    pub gpu_stalls_delta: u64,
    /// Last speculative mean acceptance length (`DFlash2` / `MTP`), when active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_mean_accept_len: Option<f64>,
}

/// Run-scoped command-buffer timing delta between pre-bench and post-bench `/health` snapshots.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CbRunDelta {
    pub(crate) commits: u64,
    pub(crate) gpu_timed_commits: u64,
    pub(crate) mean_wait_ms: f64,
    pub(crate) mean_gpu_ms: f64,
    pub(crate) overhead_ms: f64,
    pub(crate) max_wait_ms: f64,
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Computes exact per-run Metal CB timing deltas from `before` and `after` `/health.diag` readings.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub(crate) fn compute_cb_run_delta(before: Option<&HealthDiag>, after: &HealthDiag) -> CbRunDelta {
    let Some(b) = before.filter(|b| after.cb_commits >= b.cb_commits) else {
        return CbRunDelta {
            commits: after.cb_commits,
            gpu_timed_commits: after.cb_gpu_timed_commits,
            mean_wait_ms: round2(after.cb_mean_wait_ms),
            mean_gpu_ms: round2(after.cb_mean_gpu_ms),
            overhead_ms: round2(after.cb_overhead_ms),
            max_wait_ms: round2(after.cb_max_wait_ms),
        };
    };
    let commits = after.cb_commits.saturating_sub(b.cb_commits);
    let gpu_timed = after
        .cb_gpu_timed_commits
        .saturating_sub(b.cb_gpu_timed_commits);
    let wait_ms_sum = (after.cb_mean_wait_ms * after.cb_commits as f64
        - b.cb_mean_wait_ms * b.cb_commits as f64)
        .max(0.0);
    let gpu_ms_sum = (after.cb_mean_gpu_ms * after.cb_gpu_timed_commits as f64
        - b.cb_mean_gpu_ms * b.cb_gpu_timed_commits as f64)
        .max(0.0);
    let mean_wait_ms = if commits > 0 {
        wait_ms_sum / commits as f64
    } else {
        0.0
    };
    let mean_gpu_ms = if gpu_timed > 0 {
        gpu_ms_sum / gpu_timed as f64
    } else {
        0.0
    };
    let aligned = commits > 0 && gpu_timed.saturating_mul(20) >= commits.saturating_mul(19);
    let overhead_ms = if aligned {
        (mean_wait_ms - mean_gpu_ms).max(0.0)
    } else {
        0.0
    };
    CbRunDelta {
        commits,
        gpu_timed_commits: gpu_timed,
        mean_wait_ms: round2(mean_wait_ms),
        mean_gpu_ms: round2(mean_gpu_ms),
        overhead_ms: round2(overhead_ms),
        max_wait_ms: round2(after.cb_max_wait_ms),
    }
}

/// Consent rule for `diag` in `oxil bench --share` (X poll + issue #69 `--yes` privacy guard):
/// - `--no-diag` always omits `diag`.
/// - `--with-diag` explicitly includes `diag` (including under `--yes`).
/// - Interactive `--share` (shows exact JSON before `[y/N]`) includes `diag` by default.
/// - Non-interactive `--share --yes` skips `[y/N]`, so it omits `diag` unless `--with-diag` is set.
#[must_use]
pub const fn should_include_diag(yes: bool, with_diag: bool, no_diag: bool) -> bool {
    if no_diag {
        false
    } else if with_diag {
        true
    } else {
        !yes
    }
}

fn sanitize_enum(raw: &str, allowed: &[&str]) -> String {
    if allowed.contains(&raw) {
        raw.to_owned()
    } else {
        "unknown".to_owned()
    }
}

/// Builds a strictly allow-listed numeric/enum `ShareDiag` from pre- and post-bench `/health`.
#[must_use]
pub fn build_share_diag(
    before: &HealthInfo,
    after: Option<&HealthInfo>,
    disk_read_delta_mb: Option<f64>,
    on_ac_power: Option<bool>,
) -> Option<ShareDiag> {
    let end = after.unwrap_or(before);
    let d = end.diag.as_ref()?;
    let cb = compute_cb_run_delta(before.diag.as_ref(), d);
    let stalls_delta = end.gpu_stalls_total.saturating_sub(before.gpu_stalls_total);
    let min_align = d.min_nocopy_align.filter(|&a| a == 8 || a == 16);
    let spec_al = d
        .spec_mean_accept_len
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 64.0)
        .map(round2);
    let disk_mb = disk_read_delta_mb
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(round2);
    Some(ShareDiag {
        apple_family: d.apple_family,
        gpu_cores: d.gpu_cores,
        working_set_mb: d.working_set_bytes >> 20,
        weight_residency_mb: d.weight_residency_bytes >> 20,
        residency_capped: d.residency_capped,
        residency_pinned: d.residency_pinned,
        min_nocopy_align: min_align,
        metal4_fallback_reason: sanitize_enum(
            &d.metal4_fallback_reason,
            &[
                "none",
                "working_set_cap",
                "working_set_transient_cap",
                "no_metal4_queue",
                "no_residency_set",
                "metal3_active",
                "metal4_poisoned",
                "libmlx_only",
            ],
        ),
        prefill_backend: sanitize_enum(
            &d.prefill_backend,
            &[
                "direct-metal4",
                "direct-metal4-nax",
                "direct-metal3",
                "direct-metal-auto",
                "libmlx",
            ],
        ),
        thermal_state: sanitize_enum(
            &d.thermal_state,
            &["nominal", "fair", "serious", "critical"],
        ),
        low_power_mode: d.low_power_mode,
        on_ac_power,
        disk_read_delta_mb: disk_mb,
        cb_commits: cb.commits,
        cb_gpu_timed_commits: cb.gpu_timed_commits,
        cb_mean_wait_ms: cb.mean_wait_ms,
        cb_mean_gpu_ms: cb.mean_gpu_ms,
        cb_overhead_ms: cb.overhead_ms,
        cb_max_wait_ms: cb.max_wait_ms,
        gpu_stalls_delta: stalls_delta,
        spec_mean_accept_len: spec_al,
    })
}

/// Compact public summary of `--eval` gates included in leaderboard submissions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSummary {
    /// Gates passed.
    pub passed: usize,
    /// Total gates executed.
    pub total: usize,
    /// Deterministic output proof SHA-256.
    pub output_proof_sha256: String,
}

/// Server acknowledgment returned by `POST /api/leaderboard`.
#[derive(Debug, Deserialize)]
struct ShareResponse {
    id: String,
    url: Option<String>,
    rank_chip: Option<usize>,
    total_chip: Option<usize>,
}

/// Computes a privacy-safe short SHA-256 over the checkpoint's static metadata JSON
/// (`config.json` / `params.json`) or the first 64 KiB header of its primary `.gguf` file,
/// never exposing any local path.
#[must_use]
pub fn fingerprint_checkpoint_dir(dir: &Path) -> Option<String> {
    if dir.is_file()
        && dir
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return hash_gguf_header(dir);
    }
    for fname in ["config.json", "params.json"] {
        let p = dir.join(fname);
        if let Ok(bytes) = fs::read(&p) {
            let full = sha256_hex(&bytes);
            return Some(full[..16].to_owned());
        }
    }
    let mut ggufs: Vec<_> = fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                return false;
            };
            let low = name.to_ascii_lowercase();
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && !low.starts_with("mtp-")
                && !low.starts_with("mmproj-")
        })
        .collect();
    ggufs.sort();
    ggufs.first().and_then(|p| hash_gguf_header(p))
}

fn hash_gguf_header(path: &Path) -> Option<String> {
    use std::io::Read;
    let mut f = fs::File::open(path).ok()?;
    let mut buf = vec![0u8; 65_536];
    let n = f.read(&mut buf).ok()?;
    if n < 24 || &buf[..4] != b"GGUF" {
        return None;
    }
    let full = sha256_hex(&buf[..n]);
    Some(full[..16].to_owned())
}

/// Computes the canonical integrity digest over a submission (with `payload_sha256` cleared).
#[must_use]
pub fn finalize_submission(mut sub: LeaderboardSubmission) -> LeaderboardSubmission {
    sub.payload_sha256.clear();
    let canonical = serde_json::to_string(&sub).unwrap_or_default();
    sub.payload_sha256 = sha256_hex(canonical.as_bytes());
    sub
}

/// Converts an `EvalReport` into the compact leaderboard `EvalSummary`.
#[must_use]
pub fn eval_summary_from(rep: &EvalReport) -> EvalSummary {
    EvalSummary {
        passed: rep.passed,
        total: rep.total,
        output_proof_sha256: rep.output_proof_sha256.clone(),
    }
}

/// Builds a submission template with defaults filled (`schema_version`, `oxil_version`).
#[must_use]
pub fn base_submission(
    mode: &str,
    chip: String,
    model_hw: String,
    ram_gb: u64,
    macos: String,
    loaded_model: String,
) -> LeaderboardSubmission {
    LeaderboardSubmission {
        schema_version: "oxil-lb-v1".to_owned(),
        mode: mode.to_owned(),
        oxil_version: CURRENT_VERSION.to_owned(),
        chip,
        model_hw,
        ram_gb,
        macos,
        loaded_model,
        architecture: None,
        model_format: None,
        model_fingerprint_sha256: None,
        decode_backend: String::new(),
        kv_mode: String::new(),
        ple_offload: String::new(),
        dflash_loaded: false,
        mtp_loaded: false,
        coding_greedy_tok_s: None,
        coding_temp06_tok_s: None,
        prefill_tokens: 0,
        prefill_tok_s: 0.0,
        cold_short_ttft_ms: None,
        hot_live_ttft_ms: 0.0,
        hot_decode_tok_s: None,
        kv_cache_mib: None,
        swap_delta_mb: None,
        zero_swap_verified: false,
        niah_recall: None,
        eval: None,
        quality_verified: false,
        diag: None,
        payload_sha256: String::new(),
    }
}

/// Displays the exact payload preview, prompts for explicit confirmation, and publishes
/// to the OXIL Mac Leaderboard when confirmed.
pub fn submit_to_leaderboard(
    sub: LeaderboardSubmission,
    opts: &ShareOpts<'_>,
) -> Result<(), String> {
    let url = opts.endpoint_url.unwrap_or(DEFAULT_LEADERBOARD_URL);
    if !url.starts_with("https://") && !url.starts_with("http://127.0.0.1") {
        return Err(format!(
            "refusing insecure leaderboard endpoint '{url}' (must use https://)"
        ));
    }
    let finalized = finalize_submission(sub);
    let pretty = serde_json::to_string_pretty(&finalized)
        .map_err(|e| format!("failed to format leaderboard JSON: {e}"))?;

    println!("\n=== OXIL Shareable Mac Leaderboard Preview ===");
    println!("Endpoint : {url}");
    if finalized.diag.is_some() {
        println!(
            "Privacy  : No local paths, usernames, prompts, raw logs, or IPs (pass --no-diag for metrics only)."
        );
    } else {
        println!("Privacy  : Metrics only (no diag, local paths, usernames, prompts, or IPs).");
    }
    println!("{pretty}");

    if opts.dry_run {
        println!("\n[dry-run] No network request was sent.");
        return Ok(());
    }

    if !opts.yes {
        if !io::stdin().is_terminal() {
            return Err(
                "refusing non-interactive --share without explicit consent; re-run with `--yes` or `--dry-run`"
                    .to_owned(),
            );
        }
        print!("\nPublish this exact JSON to {url}? [y/N] ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        io::stdin()
            .read_line(&mut line)
            .map_err(|e| format!("failed to read confirmation: {e}"))?;
        let ans = line.trim().to_ascii_lowercase();
        if ans != "y" && ans != "yes" {
            println!("Cancelled — nothing was sent.");
            return Ok(());
        }
    }

    let body = serde_json::to_string(&finalized)
        .map_err(|e| format!("failed to serialize submission: {e}"))?;
    let resp_raw = post_https_json(url, &body)?;
    if let Ok(ack) = serde_json::from_str::<ShareResponse>(&resp_raw) {
        let link = ack
            .url
            .unwrap_or_else(|| format!("https://oxil.dev/leaderboard/r/{}", ack.id));
        match (ack.rank_chip, ack.total_chip) {
            (Some(r), Some(t)) => {
                println!("\nPublished! Rank #{r}/{t} on {} -> {link}", finalized.chip);
            }
            _ => println!("\nPublished! Shareable card -> {link}"),
        }
    } else {
        println!("\nPublished to {url}. Response: {}", resp_raw.trim());
    }
    Ok(())
}

fn post_https_json(url: &str, body: &str) -> Result<String, String> {
    let proto_flag = if url.starts_with("https://") {
        "=https"
    } else {
        "=http"
    };
    let mut child = Command::new("/usr/bin/curl")
        .args([
            "-q",
            "-sS",
            "--proto",
            proto_flag,
            "--connect-timeout",
            "5",
            "--max-time",
            "15",
            "-X",
            "POST",
            "-H",
            "Content-Type: application/json",
            "-H",
            &format!("User-Agent: oxil-cli/{CURRENT_VERSION}"),
            "--data-binary",
            "@-",
            "-w",
            "\n%{http_code}",
            url,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to launch /usr/bin/curl: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(body.as_bytes())
            .map_err(|e| format!("failed to send JSON to curl stdin: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("curl execution failed: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("leaderboard POST failed: {}", stderr.trim()));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let (resp_body, code) = stdout.rsplit_once('\n').unwrap_or((stdout.as_ref(), "0"));
    if !code.starts_with('2') {
        return Err(format!(
            "leaderboard returned HTTP {code}: {}",
            resp_body.trim()
        ));
    }
    Ok(resp_body.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finalized_submission_has_deterministic_sha256_and_zero_paths() {
        let mut s = base_submission(
            "standard",
            "Apple M4 Max".to_owned(),
            "Mac16,5".to_owned(),
            64,
            "27.0.1".to_owned(),
            "NemoChonk-Nano-95B-A7B-OXIL-Q2.5-FITQ-MTP".to_owned(),
        );
        s.decode_backend = "direct-metal4".to_owned();
        s.kv_mode = "tq4".to_owned();
        s.ple_offload = "n/a".to_owned();
        s.mtp_loaded = true;
        s.coding_greedy_tok_s = Some(53.9);
        s.zero_swap_verified = true;
        let a = finalize_submission(s.clone());
        let b = finalize_submission(s);
        assert_eq!(a.payload_sha256.len(), 64);
        assert_eq!(a.payload_sha256, b.payload_sha256);
        let json = serde_json::to_string(&a).unwrap_or_default();
        assert!(!json.contains("/Users/"));
        assert!(json.contains("\"schema_version\":\"oxil-lb-v1\""));
    }

    #[test]
    fn dry_run_rejects_insecure_http_remote() {
        let s = base_submission(
            "quick",
            "Apple M1 Max".to_owned(),
            "MacBookPro18,2".to_owned(),
            64,
            "27.0.1".to_owned(),
            "Swift-Qwen4-35B-A3B-MLX-4bit".to_owned(),
        );
        let res = submit_to_leaderboard(
            s,
            &ShareOpts {
                dry_run: true,
                yes: false,
                endpoint_url: Some("http://evil.example.com/api"),
            },
        );
        assert!(res.is_err_and(|e| e.contains("https://")));
    }

    #[test]
    fn diag_consent_rule_protects_yes_scripts_and_allows_interactive_preview() {
        // Interactive `--share`: includes diag unless `--no-diag` is passed.
        assert!(should_include_diag(false, false, false));
        assert!(!should_include_diag(false, false, true));
        assert!(should_include_diag(false, true, false));
        // Unattended `--share --yes`: skips `[y/N]`, so omits diag unless `--with-diag` is passed.
        assert!(!should_include_diag(true, false, false));
        assert!(should_include_diag(true, true, false));
        assert!(!should_include_diag(true, false, true));
    }

    #[test]
    fn build_share_diag_computes_per_run_delta_and_sanitizes_enums() -> Result<(), String> {
        let before: HealthInfo = serde_json::from_value(serde_json::json!({
            "loaded_model": "Qwen3-4B-4bit",
            "gpu_stalls_total": 1,
            "diag": {
                "apple_family": 11,
                "gpu_cores": 12,
                "working_set_bytes": 24_159_191_040_u64,
                "weight_residency_bytes": 2_254_857_830_u64,
                "residency_capped": false,
                "residency_pinned": true,
                "min_nocopy_align": 16,
                "metal4_fallback_reason": "none",
                "prefill_backend": "direct-metal4",
                "thermal_state": "nominal",
                "low_power_mode": false,
                "cb_commits": 20,
                "cb_gpu_timed_commits": 20,
                "cb_mean_wait_ms": 2.0,
                "cb_mean_gpu_ms": 1.8,
                "cb_overhead_ms": 0.2,
                "cb_max_wait_ms": 3.5
            }
        }))
        .map_err(|e| e.to_string())?;
        let after: HealthInfo = serde_json::from_value(serde_json::json!({
            "loaded_model": "Qwen3-4B-4bit",
            "gpu_stalls_total": 3,
            "diag": {
                "apple_family": 11,
                "gpu_cores": 12,
                "working_set_bytes": 24_159_191_040_u64,
                "weight_residency_bytes": 2_254_857_830_u64,
                "residency_capped": false,
                "residency_pinned": true,
                "min_nocopy_align": 16,
                "metal4_fallback_reason": "/Users/leak",
                "prefill_backend": "direct-metal4",
                "thermal_state": "fair",
                "low_power_mode": false,
                "cb_commits": 120,
                "cb_gpu_timed_commits": 120,
                "cb_mean_wait_ms": 10.333,
                "cb_mean_gpu_ms": 4.3,
                "cb_overhead_ms": 6.033,
                "cb_max_wait_ms": 24.5,
                "spec_mean_accept_len": 4.25
            }
        }))
        .map_err(|e| e.to_string())?;

        let d = build_share_diag(&before, Some(&after), Some(142.5), Some(true))
            .ok_or_else(|| "expected ShareDiag".to_owned())?;
        assert_eq!(d.apple_family, 11);
        assert_eq!(d.on_ac_power, Some(true));
        assert_eq!(d.disk_read_delta_mb, Some(142.5));
        assert_eq!(d.cb_commits, 100);
        assert_eq!(d.cb_gpu_timed_commits, 100);
        // Total wait delta = 120*10.333 - 20*2.0 = 1199.96 -> ~12.0 ms/CB
        // Total gpu delta  = 120*4.3    - 20*1.8 = 480.0   -> 4.8 ms/CB
        // Overhead delta   = 12.0 - 4.8 = 7.2 ms/CB
        assert!((d.cb_mean_wait_ms - 12.0).abs() < 0.05);
        assert!((d.cb_mean_gpu_ms - 4.8).abs() < 0.05);
        assert!((d.cb_overhead_ms - 7.2).abs() < 0.05);
        assert_eq!(d.gpu_stalls_delta, 2);
        // Path-like string rejected by strict enum sanitizer.
        assert_eq!(d.metal4_fallback_reason, "unknown");
        assert_eq!(d.spec_mean_accept_len, Some(4.25));
        Ok(())
    }

    #[test]
    fn share_rejects_stale_or_missing_server_version() {
        let mut h = HealthInfo::default();
        assert!(verify_share_server_version(&h).is_err());

        h.version = Some("0.2.12".to_owned());
        let err = verify_share_server_version(&h).err().unwrap_or_default();
        assert!(err.contains("0.2.12") && err.contains("oxil restart"));

        h.version = Some(CURRENT_VERSION.to_owned());
        assert!(verify_share_server_version(&h).is_ok());
    }
}
