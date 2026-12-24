use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Extension;
use oxil_engine::current_phys_footprint;
use oxil_models::{ReasoningEffort, UniversalGenOutcome};
use serde_json::json;

use crate::sse::OxilMetricsJson;

pub(super) fn build_oxil_metrics(out: &UniversalGenOutcome) -> OxilMetricsJson {
    OxilMetricsJson {
        ttft_ms: (out.ttft_ms * 100.0).round() / 100.0,
        decode_tok_s: (out.decode_tok_s * 100.0).round() / 100.0,
        hypic_prefix_reused_tokens: out.cached_tokens,
        hypic_stitched_tokens: 0,
        hypic_recomputed_tokens: out.prompt_tokens.saturating_sub(out.cached_tokens),
        ssd_hydrated_chunks: 0,
        mtp_enabled: false,
        mtp_acceptance_rate: 0.0,
        hot_session_hit: out.cached_tokens > 0,
    }
}

#[derive(Clone)]
pub(super) struct TelemetryPath(pub PathBuf);

#[allow(clippy::cast_precision_loss)]
pub(super) fn log_univ_telemetry(
    path: Option<&Extension<TelemetryPath>>,
    endpoint: &str,
    arch: &str,
    temp: f32,
    effort: ReasoningEffort,
    out: &UniversalGenOutcome,
) {
    let effort = match effort {
        ReasoningEffort::Off => "off",
        ReasoningEffort::Low => "low",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "xhigh",
    };
    crate::health_diag::record_request_diag(
        (out.block_size > 1).then_some(out.mean_accept_len),
        out.prompt_tokens,
        out.cached_tokens,
    );
    let kv_mib = out.kv_cache_bytes as f64 / 1_048_576.0;
    let phys_gb = current_phys_footprint().as_bytes() as f64 / 1_073_741_824.0;
    tracing::info!(
        endpoint,
        arch,
        effort,
        prompt = out.prompt_tokens,
        cached = out.cached_tokens,
        comp = out.completion_tokens,
        ttft_ms = format!("{:.1}", out.ttft_ms),
        dec_ts = format!("{:.1}", out.decode_tok_s),
        al = format!("{:.2}", out.mean_accept_len),
        block = out.block_size,
        steps = out.verify_steps,
        draft_ms = format!("{:.1}", out.draft_ms),
        verify_ms = format!("{:.1}", out.verify_ms),
        kv_mib = format!("{:.1}", kv_mib),
        phys_gb = format!("{:.2}", phys_gb),
        finish = out.finish_reason,
        "universal request telemetry"
    );
    if let Some(Extension(path)) = path
        && let Err(error) = path.append(endpoint, arch, temp, effort, out, phys_gb)
    {
        tracing::warn!(%error, path = %path.0.display(), "cannot append universal request telemetry");
    }
}

impl TelemetryPath {
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn append(
        &self,
        endpoint: &str,
        arch: &str,
        temp: f32,
        effort: &str,
        out: &UniversalGenOutcome,
        phys_gb: f64,
    ) -> io::Result<()> {
        let hot_hit = out.cached_tokens > 0;
        // Keep this allowlist independent of generated text, token IDs and tool arguments.
        let row = json!({
            "ts_unix_ms": SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis(),
            "endpoint": endpoint,
            "architecture": arch,
            "cache_mode": if hot_hit { "hot_live" } else { "cold" },
            "hot_hit": hot_hit,
            "prompt_tokens": out.prompt_tokens,
            "cached_tokens": out.cached_tokens,
            "completion_tokens": out.completion_tokens,
            "ttft_ms": out.ttft_ms,
            "decode_tok_s": out.decode_tok_s,
            "spec_al": out.mean_accept_len,
            "block_size": out.block_size,
            "verify_steps": out.verify_steps,
            "draft_ms": out.draft_ms,
            "verify_ms": out.verify_ms,
            "temp": temp,
            "effort": effort,
            // Same unified-memory proxy as Universal /health and Mistral 5 stats.
            "gpu_active_gb_after": phys_gb,
            "live_kv_mb": out.kv_cache_bytes as f64 / 1e6,
            "finish_reason": out.finish_reason,
        });
        if let Some(parent) = self.0.parent() {
            fs::create_dir_all(parent)?;
        }
        // Append the newline in the same write so concurrent completions stay separate.
        let mut line = serde_json::to_vec(&row)?;
        line.push(b'\n');
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.0)?
            .write_all(&line)
    }
}

#[test]
fn completed_requests_append_stats_without_content() -> io::Result<()> {
    let dir = std::env::temp_dir().join(format!("oxil-univ-stats-{}", std::process::id()));
    let path = TelemetryPath(dir.join("telemetry.jsonl"));
    let mut out = UniversalGenOutcome {
        parsed: oxil_models::UnivParsedCompletion::default(),
        completion_token_ids: vec![12_345_678],
        prompt_tokens: 100,
        cached_tokens: 0,
        completion_tokens: 12,
        ttft_ms: 99.0,
        decode_tok_s: 16.4,
        mean_accept_len: 6.0,
        draft_ms: 12.0,
        verify_ms: 30.0,
        verify_steps: 2,
        block_size: 8,
        finish_reason: "stop",
        kv_cache_bytes: 2_000_000,
    };
    out.parsed.content = "private response".into();
    for endpoint in ["openai_json", "openai_sse", "anthropic"] {
        path.append(endpoint, "muse_glimmer", 0.5, "high", &out, 14.0)?;
        out.cached_tokens = 90;
    }
    let text = fs::read_to_string(&path.0)?;
    fs::remove_file(&path.0)?;
    fs::remove_dir(dir)?;
    let rows = text
        .lines()
        .map(serde_json::from_str::<serde_json::Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["hot_hit"], false);
    assert_eq!(rows[1]["hot_hit"], true);
    assert_eq!(rows[2]["decode_tok_s"], 16.4);
    assert_eq!(rows[2]["effort"], "high");
    assert_eq!(rows[2]["live_kv_mb"], 2.0);
    assert!(!text.contains("private response"));
    assert!(!text.contains("completion_token_ids"));
    Ok(())
}
