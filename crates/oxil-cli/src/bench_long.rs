//! Adaptive long-context + NIAH + HotSession benchmark card (`oxil bench --long`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Duration;

use serde::Serialize;
use serde_json::json;

use crate::bench_helpers::{
    HostMeta, chat_req, collect_bench_warnings, format_commas, format_ctx_k_precise,
    format_ctx_label, format_swap_warning, read_swap_used_mb, resolve_kv_cache_bytes, round1,
    unix_nonce, unix_now_ms,
};
use crate::client;
use crate::discover::list_dflash_checkpoints;
use crate::server::{self, ServerConfig};
use crate::sse;

const LONG_HTTP_TIMEOUT: Duration = Duration::from_secs(1800);
const MIN_CONTEXT_TOKENS: usize = 4_096;
const MAX_CONTEXT_TOKENS: usize = 1_048_576;

#[derive(Debug, Default, Serialize)]
#[allow(clippy::struct_excessive_bools)]
struct LongBenchReport {
    chip: String,
    model_hw: String,
    ram_gb: u64,
    macos: String,
    loaded_model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    architecture: Option<String>,
    decode_backend: String,
    kv_mode: String,
    ple_offload: String,
    dflash_loaded: bool,
    mtp_loaded: bool,
    target_context_tokens: usize,
    context_auto: bool,
    actual_prompt_tokens: usize,
    prefill_tok_s: f64,
    prefill_secs: f64,
    cold_decode_tok_s: f64,
    niah_found: usize,
    niah_total: usize,
    niah_needle_a_ok: bool,
    niah_needle_b_ok: bool,
    hot_ttft_ms: f64,
    hot_decode_tok_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_cache_mib: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    swap_delta_mb: Option<f64>,
}

struct LongGateMetrics {
    actual_prompt_tokens: usize,
    prefill_tok_s: f64,
    prefill_secs: f64,
    cold_decode_tok_s: f64,
    a_ok: bool,
    b_ok: bool,
    hot_ttft_ms: f64,
    hot_decode_tok_s: f64,
    kv_cache_mib: Option<f64>,
}

/// Runs `oxil bench --long [--context <SIZE>]` and prints the shareable long-context card.
pub fn cmd_bench_long(
    cfg: &ServerConfig,
    context_override: Option<&str>,
    markdown: bool,
    out_json: Option<&Path>,
) -> Result<(), String> {
    let parsed_override = context_override.map(parse_context_size).transpose()?;
    let ep = server::ensure_running(cfg)?;
    let health = client::get_health(&cfg.host, cfg.port)?;
    let meta = HostMeta::probe(&health);

    let (auto_tokens, auto_note) =
        default_long_context_tokens(meta.ram_gb, meta.is_m5, &ep.model_id);
    let (target_tokens, context_auto) = match parsed_override {
        Some(tokens) => (tokens, false),
        None => (auto_tokens, true),
    };
    if let Some(max_ctx) = health.max_context_tokens
        && max_ctx > 0
        && target_tokens > max_ctx
    {
        return Err(format!(
            "requested --context {} exceeds loaded model max context ({max_ctx} tokens)",
            format_ctx_label(target_tokens)
        ));
    }

    print_long_header(
        cfg,
        &health,
        &meta,
        &ep.model_id,
        target_tokens,
        context_auto,
        auto_note.as_deref(),
    );

    let swap_before_mb = read_swap_used_mb();
    let gates = run_long_gates(cfg, &ep.model_id, target_tokens, meta.is_m5)?;
    let swap_after_mb = read_swap_used_mb();
    let swap_delta_mb = match (swap_before_mb, swap_after_mb) {
        (Some(b), Some(a)) => Some(round1((a - b).max(0.0))),
        _ => None,
    };

    let report = LongBenchReport {
        chip: meta.chip,
        model_hw: meta.model_hw,
        ram_gb: meta.ram_gb,
        macos: meta.macos,
        loaded_model: ep.model_id,
        architecture: health.architecture.clone(),
        decode_backend: meta.decode_backend,
        kv_mode: meta.kv_mode,
        ple_offload: meta.ple_offload,
        dflash_loaded: health.dflash_loaded,
        mtp_loaded: health.mtp_loaded,
        target_context_tokens: target_tokens,
        context_auto,
        actual_prompt_tokens: gates.actual_prompt_tokens,
        prefill_tok_s: gates.prefill_tok_s,
        prefill_secs: gates.prefill_secs,
        cold_decode_tok_s: gates.cold_decode_tok_s,
        niah_found: usize::from(gates.a_ok) + usize::from(gates.b_ok),
        niah_total: 2,
        niah_needle_a_ok: gates.a_ok,
        niah_needle_b_ok: gates.b_ok,
        hot_ttft_ms: gates.hot_ttft_ms,
        hot_decode_tok_s: gates.hot_decode_tok_s,
        kv_cache_mib: gates.kv_cache_mib,
        swap_delta_mb,
    };
    emit_long_report(&report, markdown, out_json)
}

fn print_long_header(
    cfg: &ServerConfig,
    health: &client::HealthInfo,
    meta: &HostMeta,
    model_id: &str,
    target_tokens: usize,
    context_auto: bool,
    auto_note: Option<&str>,
) {
    eprintln!(
        "Target: {} {} GB ({}, macOS {})",
        meta.chip, meta.ram_gb, meta.model_hw, meta.macos
    );
    if meta.is_m5 {
        eprintln!(
            "Server: model={model_id} backend={} kv={} mtp={}",
            meta.decode_backend, meta.kv_mode, health.mtp_loaded
        );
    } else {
        eprintln!(
            "Server: model={model_id} backend={} kv={} ple={} dflash={} mtp={}",
            meta.decode_backend,
            meta.kv_mode,
            meta.ple_offload,
            health.dflash_loaded,
            health.mtp_loaded
        );
    }
    let mode_tag = if context_auto { "auto" } else { "manual" };
    eprintln!(
        "Long-Context Target: {} ({} tokens, {mode_tag}-calibrated for {} GB Mac + {})",
        format_ctx_label(target_tokens),
        format_commas(target_tokens),
        meta.ram_gb,
        if meta.is_m5 { "Mistral 5" } else { "Qwen4" }
    );
    if context_auto && let Some(note) = auto_note {
        eprintln!("  [i] {note}");
    }
    if let Some(warn) = swap_risk_warning(
        target_tokens,
        meta.ram_gb,
        meta.is_m5,
        &meta.kv_mode,
        model_id,
    ) {
        eprintln!("  [!] {warn}");
    }
    let dflash_local = !list_dflash_checkpoints().is_empty() || cfg.dflash_dir.is_some();
    for w in collect_bench_warnings(health, meta.ram_gb, dflash_local) {
        eprintln!("  [!] {w}");
    }
    eprintln!(
        "Estimated time: {} (cold GPU prefill in progress; please wait, do not Ctrl+C)\n",
        estimate_duration_label(target_tokens, meta.is_m5, meta.ram_gb)
    );
}

#[allow(clippy::cast_precision_loss)]
fn run_long_gates(
    cfg: &ServerConfig,
    model_id: &str,
    target_tokens: usize,
    is_m5: bool,
) -> Result<LongGateMetrics, String> {
    let bench_start_ms = unix_now_ms();
    let nonce = unix_nonce();
    let (prompt_text, needle_a, needle_b) = build_long_niah_prompt(target_tokens, is_m5, nonce);

    let user_msg = json!({"role": "user", "content": prompt_text});
    eprint!(
        "  [1/2] Cold Long Prefill + NIAH ({}) ",
        format_ctx_label(target_tokens)
    );
    let r1 = sse::post_chat_sse(
        &cfg.host,
        cfg.port,
        &chat_req(model_id, &json!([&user_msg]), 0.0, 256),
        LONG_HTTP_TIMEOUT,
        |_| {},
    )?;
    let prefill_secs = (r1.ttft_ms / 1000.0).max(0.001);
    let prefill_tok_s = (r1.prompt_tokens as f64 / prefill_secs).round();
    let (a_ok, b_ok) = evaluate_niah(&r1.content, &needle_a, &needle_b);
    let niah_found = usize::from(a_ok) + usize::from(b_ok);
    eprintln!(
        "TTFT={:.1}s ({:.0} tok/s) | decode={:.1} tok/s | NIAH={niah_found}/2 ({} -> {} tok)",
        prefill_secs, prefill_tok_s, r1.tok_s, r1.prompt_tokens, r1.completion_tokens
    );

    let turn2_msgs = json!([
        user_msg,
        {"role": "assistant", "content": r1.content},
        {
            "role": "user",
            "content": "In 3 short bullet points, describe what the module functions compute and confirm both verification keys."
        }
    ]);
    eprint!(
        "  [2/2] Turn 2 HotSession @ {}       ",
        format_ctx_k_precise(r1.prompt_tokens)
    );
    let r2 = sse::post_chat_sse(
        &cfg.host,
        cfg.port,
        &chat_req(model_id, &turn2_msgs, 0.0, 64),
        LONG_HTTP_TIMEOUT,
        |_| {},
    )?;
    eprintln!(
        "TTFT={:.1} ms | decode={:.1} tok/s ({} -> {} tok)",
        r2.ttft_ms, r2.tok_s, r2.prompt_tokens, r2.completion_tokens
    );

    let health_after = client::get_health(&cfg.host, cfg.port).ok();
    let kv_bytes = resolve_kv_cache_bytes(
        cfg,
        health_after.as_ref(),
        bench_start_ms,
        r2.prompt_tokens.max(r1.prompt_tokens),
    );
    let kv_cache_mib = (kv_bytes > 0).then(|| round1(kv_bytes as f64 / (1024.0 * 1024.0)));
    Ok(LongGateMetrics {
        actual_prompt_tokens: r1.prompt_tokens,
        prefill_tok_s,
        prefill_secs: round1(prefill_secs),
        cold_decode_tok_s: round1(r1.tok_s),
        a_ok,
        b_ok,
        hot_ttft_ms: round1(r2.ttft_ms),
        hot_decode_tok_s: round1(r2.tok_s),
        kv_cache_mib,
    })
}

fn emit_long_report(
    report: &LongBenchReport,
    markdown: bool,
    out_json: Option<&Path>,
) -> Result<(), String> {
    println!();
    print!("{}", format_long_tui_card(report));
    if let Some(delta) = report.swap_delta_mb
        && delta > 128.0
    {
        eprintln!(
            "\n[!] {}",
            format_swap_warning(
                delta,
                &report.ple_offload,
                report.ram_gb,
                report.dflash_loaded && report.mtp_loaded
            )
        );
    }
    if markdown {
        println!("\n{}", format_long_markdown_card(report));
    }
    if let Some(path) = out_json {
        let body = serde_json::to_string_pretty(report)
            .map_err(|e| format!("failed to serialize long benchmark JSON: {e}"))?
            + "\n";
        fs::write(path, body).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        eprintln!("Saved JSON report to {}", path.display());
    }
    Ok(())
}

/// Parses `--context <SIZE>` strings such as `32k`, `64K`, `128k`, `256k`, `512k`, `1m`, or `65536`.
pub(crate) fn parse_context_size(raw: &str) -> Result<usize, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty --context value (expected e.g. 32k, 64k, 128k, 256k, 512k)".to_owned());
    }
    let lower = trimmed.to_ascii_lowercase();
    let (num_str, mult) = if let Some(s) = lower.strip_suffix('k') {
        (s, 1_024usize)
    } else if let Some(s) = lower.strip_suffix('m') {
        (s, 1_048_576usize)
    } else {
        (lower.as_str(), 1usize)
    };
    let base = num_str.trim().parse::<usize>().map_err(|_| {
        format!("invalid --context '{raw}' (expected e.g. 32k, 64k, 128k, 256k, 512k)")
    })?;
    let tokens = base
        .checked_mul(mult)
        .ok_or_else(|| format!("--context '{raw}' overflows token count"))?;
    if tokens < MIN_CONTEXT_TOKENS {
        return Err(format!(
            "--context '{raw}' ({tokens} tok) is too small; minimum is 4k ({MIN_CONTEXT_TOKENS} tokens)"
        ));
    }
    if tokens > MAX_CONTEXT_TOKENS {
        return Err(format!(
            "--context '{raw}' ({tokens} tok) exceeds maximum 1m ({MAX_CONTEXT_TOKENS} tokens)"
        ));
    }
    Ok(tokens)
}

/// Auto-calibrates the default `--long` context target from Mac unified RAM, architecture, and model.
pub(crate) fn default_long_context_tokens(
    ram_gb: u64,
    is_mistral5: bool,
    model_name: &str,
) -> (usize, Option<String>) {
    if is_mistral5 {
        return if ram_gb <= 80 {
            (
                65_536,
                Some("Pass `--context 128k` to benchmark 128K on Mistral 5.".to_owned()),
            )
        } else {
            (
                131_072,
                Some("Pass `--context 256k` to benchmark 256K on Mistral 5.".to_owned()),
            )
        };
    }
    let lower = model_name.to_ascii_lowercase();
    let is_q25 = lower.contains("oq2.5")
        || lower.contains("q2.5")
        || lower.contains("2.5bit")
        || lower.contains("2.5-bit")
        || lower.contains("2.5bpw");
    let tokens = if ram_gb == 0 {
        32_768
    } else if ram_gb <= 28 {
        if is_q25 { 65_536 } else { 32_768 }
    } else if ram_gb <= 40 {
        65_536
    } else if ram_gb <= 80 {
        131_072
    } else {
        262_144
    };
    (tokens, None)
}

fn swap_risk_warning(
    target_tokens: usize,
    ram_gb: u64,
    is_mistral5: bool,
    kv_mode: &str,
    model_name: &str,
) -> Option<String> {
    if ram_gb == 0 {
        return None;
    }
    let (safe_default, _) = default_long_context_tokens(ram_gb, is_mistral5, model_name);
    if target_tokens > safe_default {
        Some(format!(
            "Forced --context {} exceeds the auto-calibrated {} budget for a {ram_gb} GB Mac (higher swap / prefill time risk).",
            format_ctx_label(target_tokens),
            format_ctx_label(safe_default)
        ))
    } else if kv_mode == "bf16" && target_tokens >= 65_536 && ram_gb <= 64 {
        Some(format!(
            "{} with kv=bf16 on a {ram_gb} GB Mac uses ~6x more KV RAM than tq4 (swap risk).",
            format_ctx_label(target_tokens)
        ))
    } else if kv_mode == "fp8" && target_tokens >= 65_536 && ram_gb <= 64 {
        Some(format!(
            "{} with kv=fp8 on a {ram_gb} GB Mac uses ~2x more KV RAM than tq4 (swap risk).",
            format_ctx_label(target_tokens)
        ))
    } else {
        None
    }
}

fn estimate_duration_label(target_tokens: usize, is_mistral5: bool, ram_gb: u64) -> &'static str {
    if is_mistral5 {
        if target_tokens <= 32_768 {
            "~1-3 min"
        } else if target_tokens <= 65_536 {
            "~2-6 min"
        } else if target_tokens <= 131_072 {
            "~5-12 min"
        } else {
            "~10-25 min"
        }
    } else if target_tokens <= 32_768 {
        if ram_gb > 0 && ram_gb <= 28 {
            "~1-3 min"
        } else {
            "~20-60s"
        }
    } else if target_tokens <= 65_536 {
        "~1-3 min"
    } else if target_tokens <= 131_072 {
        "~2-6 min"
    } else {
        "~4-12 min"
    }
}

fn build_long_niah_prompt(
    target_tokens: usize,
    is_mistral5: bool,
    nonce: u64,
) -> (String, String, String) {
    let tag = format!("r{:08x}", nonce & 0xFFFF_FFFF);
    let needle_a = format!(
        "OXIL-A-{:04X}-{:04X}",
        (nonce ^ 0xA53C) & 0xFFFF,
        ((nonce >> 16) ^ 0x5C3A) & 0xFFFF
    );
    let needle_b = format!(
        "OXIL-B-{:04X}-{:04X}",
        ((nonce >> 8) ^ 0x7E19) & 0xFFFF,
        ((nonce >> 24) ^ 0x91E7) & 0xFFFF
    );
    // Calibrated against live Qwen4 (~63 tok/block) and Mistral 5 Tekken (~52 tok/block), leaving
    // 512 tokens of headroom for chat framing + Turn 1 (256 tok) + Turn 2 (64 tok).
    let tok_per_block = if is_mistral5 { 52 } else { 63 };
    let n_blocks = (target_tokens.saturating_sub(512) / tok_per_block).max(64);
    let pos_a = (n_blocks * 15) / 100;
    let pos_b = (n_blocks * 55) / 100;

    let mut out = String::with_capacity(n_blocks * 140 + 512);
    let _ = writeln!(
        out,
        "// Long-context repository telemetry snapshot ({tag}). Two audit verification keys are embedded below.\n"
    );
    for i in 0..n_blocks {
        if i == pos_a {
            let _ = writeln!(
                out,
                "// AUDIT_MARKER_ALPHA: primary deployment verification key is {needle_a}\n\
                 pub const VERIFICATION_KEY_ALPHA: &str = \"{needle_a}\";"
            );
        }
        if i == pos_b {
            let _ = writeln!(
                out,
                "// AUDIT_MARKER_BETA: secondary failover verification key is {needle_b}\n\
                 pub const VERIFICATION_KEY_BETA: &str = \"{needle_b}\";"
            );
        }
        let k = i + 1;
        let _ = writeln!(
            out,
            "pub fn metric_{i}(xs: &[f64]) -> f64 {{ // {tag}\n\
             \x20   xs.iter().enumerate().map(|(k, v)| v * ((k + {k}) as f64)).sum()\n\
             }}"
        );
    }
    out.push_str(
        "\nFind VERIFICATION_KEY_ALPHA (OXIL-A-...) and VERIFICATION_KEY_BETA (OXIL-B-...) in the codebase above. \
         Reply with BOTH exact keys on one line, separated by a single space, nothing else.",
    );
    (out, needle_a, needle_b)
}

/// Evaluates exact recall of both NIAH needles in assistant output.
pub(crate) fn evaluate_niah(output: &str, needle_a: &str, needle_b: &str) -> (bool, bool) {
    (output.contains(needle_a), output.contains(needle_b))
}

fn format_niah_result(a_ok: bool, b_ok: bool) -> String {
    match (a_ok, b_ok) {
        (true, true) => "2/2 PASS".to_owned(),
        (true, false) => "1/2 FAIL (miss B)".to_owned(),
        (false, true) => "1/2 FAIL (miss A)".to_owned(),
        (false, false) => "0/2 FAIL".to_owned(),
    }
}

fn format_long_tui_card(r: &LongBenchReport) -> String {
    let chip_short: String = r.chip.chars().take(17).collect();
    let ram_hdr = format!("{} GB · macOS {}", r.ram_gb, r.macos);
    let ram_hdr_short: String = ram_hdr.chars().take(24).collect();
    let is_m5 = r
        .architecture
        .as_deref()
        .is_some_and(|a| a.to_ascii_lowercase().contains("mistral5"));
    let cfg_raw = if is_m5 {
        format!(
            "backend={} · kv={} · mtp={} (mistral5)",
            r.decode_backend, r.kv_mode, r.mtp_loaded
        )
    } else {
        format!(
            "backend={} · ple={} · kv={} · dflash={}",
            r.decode_backend, r.ple_offload, r.kv_mode, r.dflash_loaded
        )
    };
    let cfg_short: String = cfg_raw.chars().take(64).collect();
    let mut s = format!(
        "┌───────────────────────────────────────┬──────────────────────────┐\n\
         │ oxil Long-Context · {chip_short:<17} │ {ram_hdr_short:>24} │\n\
         ├───────────────────────────────────────┴──────────────────────────┤\n\
         │ {cfg_short:<64} │\n\
         ├───────────────────────────────────────┬──────────────────────────┤\n",
    );
    let mut row = |k: &str, v: String| {
        let k_trim: String = k.chars().take(37).collect();
        let v_trim: String = v.chars().take(23).collect();
        let _ = writeln!(s, "│ {k_trim:<37} │ {v_trim:>23}  │");
    };
    let ctx_mode = if r.context_auto { "auto" } else { "manual" };
    row(
        &format!("Target Context ({ctx_mode})"),
        format!("{} tok", format_commas(r.actual_prompt_tokens)),
    );
    row(
        "Cold Prefill",
        format!("{:.0} tok/s ({:.1}s)", r.prefill_tok_s, r.prefill_secs),
    );
    row(
        &format!(
            "Decode @ {} (Cold)",
            format_ctx_k_precise(r.actual_prompt_tokens)
        ),
        format!("{:.1} tok/s", r.cold_decode_tok_s),
    );
    row(
        "Needle Recall (NIAH)",
        format_niah_result(r.niah_needle_a_ok, r.niah_needle_b_ok),
    );
    row("Turn 2 HotSession TTFT", format!("{:.1} ms", r.hot_ttft_ms));
    row(
        "Turn 2 HotSession Decode",
        format!("{:.1} tok/s", r.hot_decode_tok_s),
    );
    let kv_val = r
        .kv_cache_mib
        .map_or_else(|| "n/a".to_owned(), |m| format!("{m:.1} MiB"));
    row(&format!("KV Cache Footprint ({})", r.kv_mode), kv_val);
    let swap_val = r
        .swap_delta_mb
        .map_or_else(|| "n/a".to_owned(), |d| format!("+{d:.1} MB"));
    row("macOS Swap Delta", swap_val);
    s.push_str("└───────────────────────────────────────┴──────────────────────────┘\n");
    s
}

fn format_long_markdown_card(r: &LongBenchReport) -> String {
    let is_m5 = r
        .architecture
        .as_deref()
        .is_some_and(|a| a.to_ascii_lowercase().contains("mistral5"));
    let meta_line = if is_m5 {
        format!(
            "`backend={be}`, `kv={kv}`, `mtp={mtp}`",
            be = r.decode_backend,
            kv = r.kv_mode,
            mtp = r.mtp_loaded
        )
    } else {
        format!(
            "`backend={be}`, `kv={kv}`, `ple={ple}`, `dflash={df}`, `mtp={mtp}`",
            be = r.decode_backend,
            kv = r.kv_mode,
            ple = r.ple_offload,
            df = r.dflash_loaded,
            mtp = r.mtp_loaded
        )
    };
    let ctx_mode = if r.context_auto { "auto" } else { "manual" };
    let niah = format_niah_result(r.niah_needle_a_ok, r.niah_needle_b_ok);
    let kv_str = r
        .kv_cache_mib
        .map_or_else(|| "n/a".to_owned(), |m| format!("{m:.1} MiB"));
    let swap_str = r
        .swap_delta_mb
        .map_or_else(|| "n/a".to_owned(), |d| format!("+{d:.1} MB"));
    format!(
        "### OXIL Long-Context Benchmark (`{c}` · {ram} GB · macOS {os})\n\n\
         - **Model**: `{m}` ({meta_line})\n\n\
         | Gate | Result |\n| :--- | :---: |\n\
         | Target Context ({ctx_mode}) | `{tok} tok` |\n\
         | Cold Prefill | `{pre:.0} tok/s ({secs:.1}s)` |\n\
         | Decode @ Long Context | `{cdec:.1} tok/s` |\n\
         | Needle Recall (`NIAH`) | `{niah}` |\n\
         | Turn 2 `HotSession` TTFT | `{httft:.1} ms` |\n\
         | Turn 2 `HotSession` Decode | `{hdec:.1} tok/s` |\n\
         | KV Cache Footprint (`{kv}`) | `{kv_str}` |\n\
         | macOS Swap Delta | `{swap_str}` |\n",
        c = r.chip,
        ram = r.ram_gb,
        os = r.macos,
        m = r.loaded_model,
        tok = format_commas(r.actual_prompt_tokens),
        pre = r.prefill_tok_s,
        secs = r.prefill_secs,
        cdec = r.cold_decode_tok_s,
        httft = r.hot_ttft_ms,
        hdec = r.hot_decode_tok_s,
        kv = r.kv_mode,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_helpers::read_kv_bytes_from_telemetry;

    #[test]
    fn parses_context_sizes_and_rejects_out_of_bounds() {
        assert_eq!(parse_context_size("32k"), Ok(32_768));
        assert_eq!(parse_context_size("64K"), Ok(65_536));
        assert_eq!(parse_context_size("128k"), Ok(131_072));
        assert_eq!(parse_context_size("256k"), Ok(262_144));
        assert_eq!(parse_context_size("512K"), Ok(524_288));
        assert_eq!(parse_context_size("1m"), Ok(1_048_576));
        assert_eq!(parse_context_size("4096"), Ok(4_096));
        assert!(parse_context_size("2k").is_err());
        assert!(parse_context_size("2m").is_err());
        assert!(parse_context_size("abc").is_err());
        assert!(parse_context_size("").is_err());
    }

    #[test]
    fn auto_calibrates_context_for_ram_and_model() {
        assert_eq!(
            default_long_context_tokens(0, false, "Swift-Qwen4-35B-A3B-MLX-4bit").0,
            32_768
        );
        assert_eq!(
            default_long_context_tokens(24, false, "Swift-Qwen4-35B-A3B-MLX-4bit").0,
            32_768
        );
        assert_eq!(
            default_long_context_tokens(24, false, "Qwen2.5-32B-Instruct-4bit").0,
            32_768
        );
        assert_eq!(
            default_long_context_tokens(24, false, "Qwen4-35B-A3B-oQ2.5e-mtp").0,
            65_536
        );
        assert_eq!(format_ctx_label(0), "0 tok");
        assert_eq!(
            default_long_context_tokens(36, false, "Swift-Qwen4-35B-A3B-MLX-4bit").0,
            65_536
        );
        assert_eq!(
            default_long_context_tokens(64, false, "Swift-Qwen4-35B-A3B-MLX-4bit").0,
            131_072
        );
        assert_eq!(
            default_long_context_tokens(128, false, "Swift-Qwen4-35B-A3B-MLX-4bit").0,
            262_144
        );
        let (m5_64, note_64) =
            default_long_context_tokens(64, true, "NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP");
        assert_eq!(m5_64, 65_536);
        assert!(note_64.is_some_and(|n| n.contains("--context 128k")));
        let (m5_128, note_128) =
            default_long_context_tokens(128, true, "NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP");
        assert_eq!(m5_128, 131_072);
        assert!(note_128.is_some_and(|n| n.contains("--context 256k")));
    }

    #[test]
    fn builds_and_evaluates_niah_prompt_needles() {
        let (prompt, a, b) = build_long_niah_prompt(32_768, false, 0x1234_5678_9ABC_DEF0);
        assert!(a.starts_with("OXIL-A-") && b.starts_with("OXIL-B-"));
        let idx_a = prompt.find(&a);
        let idx_b = prompt.find(&b);
        assert!(idx_a.is_some() && idx_b.is_some());
        assert!(idx_a < idx_b);
        assert_eq!(evaluate_niah(&format!("{a} {b}"), &a, &b), (true, true));
        assert_eq!(evaluate_niah(&a, &a, &b), (true, false));
        assert_eq!(evaluate_niah(&b, &a, &b), (false, true));
        assert_eq!(evaluate_niah("nothing", &a, &b), (false, false));
        assert_eq!(format_niah_result(true, true), "2/2 PASS");
        assert_eq!(format_niah_result(true, false), "1/2 FAIL (miss B)");
        assert_eq!(format_niah_result(false, false), "0/2 FAIL");
    }

    #[test]
    fn renders_long_tui_and_markdown_cards_with_exact_width() {
        let r = LongBenchReport {
            chip: "Apple M1 Max".to_owned(),
            ram_gb: 64,
            macos: "27.0.1".to_owned(),
            loaded_model: "Swift-Qwen4-35B-A3B-MLX-4bit".to_owned(),
            decode_backend: "direct-metal4".to_owned(),
            kv_mode: "tq4".to_owned(),
            ple_offload: "ram".to_owned(),
            dflash_loaded: true,
            mtp_loaded: true,
            target_context_tokens: 131_072,
            context_auto: true,
            actual_prompt_tokens: 131_240,
            prefill_tok_s: 952.0,
            prefill_secs: 137.9,
            cold_decode_tok_s: 69.4,
            niah_found: 2,
            niah_total: 2,
            niah_needle_a_ok: true,
            niah_needle_b_ok: true,
            hot_ttft_ms: 148.2,
            hot_decode_tok_s: 72.1,
            kv_cache_mib: Some(785.4),
            swap_delta_mb: Some(0.0),
            ..LongBenchReport::default()
        };
        let card = format_long_tui_card(&r);
        let expected_w = card.lines().next().map_or(0, |l| l.chars().count());
        assert_eq!(expected_w, 68);
        for line in card.lines() {
            assert_eq!(line.chars().count(), expected_w, "misaligned row: {line}");
        }
        assert!(card.contains("2/2 PASS"));
        assert!(card.contains("785.4 MiB"));
        assert!(card.contains("+0.0 MB"));

        let wide = LongBenchReport {
            ram_gb: 1024,
            macos: "27.2.1-beta".to_owned(),
            architecture: Some("mistral5_nemochonk".to_owned()),
            decode_backend: "direct-metal4-nax (mistral5-q3)".to_owned(),
            actual_prompt_tokens: 1_048_576,
            prefill_tok_s: 12_345.0,
            prefill_secs: 1234.5,
            niah_needle_b_ok: false,
            ..r
        };
        let wide_card = format_long_tui_card(&wide);
        for line in wide_card.lines() {
            assert_eq!(
                line.chars().count(),
                expected_w,
                "misaligned wide row: {line}"
            );
        }
        let md = format_long_markdown_card(&wide);
        assert!(md.contains("`1,048,576 tok`"));
        assert!(md.contains("`1/2 FAIL (miss B)`"));
        assert!(md.contains("`785.4 MiB`"));
        assert!(md.contains("`+0.0 MB`"));
    }

    #[test]
    fn reads_kv_bytes_from_telemetry_when_health_omits_it() {
        let dir = std::env::temp_dir().join(format!("oxil-bench-long-kv-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("telemetry.jsonl");
        let _ = fs::write(
            &path,
            "{\"ts_unix_ms\":1000,\"prompt_tokens\":32700,\"live_kv_mb\":182.5,\"live_indexer_mb\":24.5}\n",
        );
        let bytes = read_kv_bytes_from_telemetry(&path, 500, 32_710);
        assert_eq!(bytes, 207_000_000);
        let _ = fs::remove_dir_all(&dir);
    }
}
