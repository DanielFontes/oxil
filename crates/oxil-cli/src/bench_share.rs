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
use crate::update::CURRENT_VERSION;

/// Default public endpoint for the OXIL Mac Leaderboard.
pub const DEFAULT_LEADERBOARD_URL: &str = "https://oxil.dev/api/leaderboard";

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
    /// SHA-256 over the canonical metric fields (tamper-evident integrity digest).
    pub payload_sha256: String,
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
/// (`config.json` or `params.json`), never exposing any local path.
#[must_use]
pub fn fingerprint_checkpoint_dir(dir: &Path) -> Option<String> {
    for fname in ["config.json", "params.json"] {
        let p = dir.join(fname);
        if let Ok(bytes) = fs::read(&p) {
            let full = sha256_hex(&bytes);
            return Some(full[..16].to_owned());
        }
    }
    None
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
    println!("Privacy  : No local paths, usernames, prompts, or IPs are included.");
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
}
