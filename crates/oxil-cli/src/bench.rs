//! Standardized pure-Rust Apple Silicon benchmark card (`oxil bench`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::json;

use crate::client;
use crate::discover::{macos_version, sysctl_string, unified_ram_bytes};
use crate::server::{self, ServerConfig};
use crate::sse::{self, StreamResult};

#[derive(Debug, Default, Serialize)]
struct BenchReport {
    chip: String,
    model_hw: String,
    ram_gb: u64,
    macos: String,
    loaded_model: String,
    kv_mode: String,
    dflash_loaded: bool,
    mtp_loaded: bool,
    quick_mode: bool,
    cold_short_ttft_ms: f64,
    coding_greedy_tok_s: f64,
    coding_greedy_ttft_ms: f64,
    coding_temp06_tok_s: Option<f64>,
    prefill_tokens: usize,
    prefill_tok_s: f64,
    hot_live_ttft_ms: f64,
    hypic_edit_tokens: Option<usize>,
    hypic_edit_ttft_ms: Option<f64>,
}

/// Runs the standardized Apple Silicon benchmark against `oxil-server` and prints a shareable card.
pub fn cmd_bench(
    cfg: &ServerConfig,
    quick: bool,
    markdown: bool,
    out_json: Option<&Path>,
) -> Result<(), String> {
    let ep = server::ensure_running(cfg)?;
    let health = client::get_health(&cfg.host, cfg.port)?;
    let chip =
        sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".to_owned());
    let model_hw = sysctl_string("hw.model").unwrap_or_else(|| "Mac".to_owned());
    let ram_gb = unified_ram_bytes().unwrap_or(0) / (1024 * 1024 * 1024);
    let macos = macos_version().unwrap_or_else(|| "unknown".to_owned());
    let kv_mode = health.kv_mode.unwrap_or_else(|| "unknown".to_owned());

    eprintln!("Target: {chip} {ram_gb} GB ({model_hw}, macOS {macos})");
    eprintln!(
        "Server: model={} kv={kv_mode} dflash={} mtp={}\n",
        ep.model_id, health.dflash_loaded, health.mtp_loaded
    );

    let total_steps = if quick { 4 } else { 6 };
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (r1, r2, coding_temp06_tok_s) = run_decode_gates(cfg, &ep.model_id, quick, total_steps)?;
    let (prefill_tokens, prefill_tok_s, hot_live_ttft_ms) =
        run_prefill_and_hot_gates(cfg, &ep.model_id, quick, total_steps, nonce)?;
    let (hypic_edit_tokens, hypic_edit_ttft_ms) = if quick {
        (None, None)
    } else {
        let r_edit = run_hypic_gate(cfg, &ep.model_id, total_steps, nonce)?;
        (Some(r_edit.prompt_tokens), Some(round1(r_edit.ttft_ms)))
    };

    let report = BenchReport {
        chip,
        model_hw,
        ram_gb,
        macos,
        loaded_model: ep.model_id,
        kv_mode,
        dflash_loaded: health.dflash_loaded,
        mtp_loaded: health.mtp_loaded,
        quick_mode: quick,
        cold_short_ttft_ms: round1(r1.ttft_ms),
        coding_greedy_tok_s: round1(r2.tok_s),
        coding_greedy_ttft_ms: round1(r2.ttft_ms),
        coding_temp06_tok_s,
        prefill_tokens,
        prefill_tok_s,
        hot_live_ttft_ms,
        hypic_edit_tokens,
        hypic_edit_ttft_ms,
    };

    println!();
    print!("{}", format_tui_card(&report));
    if markdown {
        println!("\n{}", format_markdown_card(&report));
    }
    if let Some(path) = out_json {
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize benchmark JSON: {e}"))?
            + "\n";
        fs::write(path, body).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        eprintln!("Saved JSON report to {}", path.display());
    }
    Ok(())
}

fn chat_req(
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

fn run_decode_gates(
    cfg: &ServerConfig,
    model: &str,
    quick: bool,
    total_steps: usize,
) -> Result<(StreamResult, StreamResult, Option<f64>), String> {
    let r1 = run_gate(
        cfg,
        1,
        total_steps,
        "Cold Short Request",
        &chat_req(
            model,
            &json!([{"role": "user", "content": "Reply with exactly: OK."}]),
            0.0,
            16,
        ),
    )?;
    let greedy_max = if quick { 200 } else { 450 };
    let lru_prompt = "Write a complete, clean Python LRU cache class using a doubly linked list and dict with O(1) get and put methods, type hints, and tests.";
    let r2 = run_gate(
        cfg,
        2,
        total_steps,
        &format!("Coding Greedy ({greedy_max} tok)"),
        &chat_req(
            model,
            &json!([{"role": "user", "content": lru_prompt}]),
            0.0,
            greedy_max,
        ),
    )?;
    let t06 = if quick {
        None
    } else {
        let mut req3 = chat_req(
            model,
            &json!([{"role": "user", "content": "Write a clean Rust ring buffer struct with push, pop, and len methods."}]),
            0.6,
            300,
        );
        req3["seed"] = json!(42);
        let r3 = run_gate(cfg, 3, total_steps, "Coding Sampled (temp=0.6)", &req3)?;
        Some(round1(r3.tok_s))
    };
    Ok((r1, r2, t06))
}

#[allow(clippy::cast_precision_loss)]
fn run_prefill_and_hot_gates(
    cfg: &ServerConfig,
    model: &str,
    quick: bool,
    total_steps: usize,
    nonce: u64,
) -> Result<(usize, f64, f64), String> {
    let (n_funcs, prefill_step, label) = if quick {
        (40, 3, "Cold Prefill (~2K)")
    } else {
        (290, 4, "Cold Prefill (~16K)")
    };
    let ctx_text = make_code_blocks(n_funcs, "metric", &format!("run{nonce}"));
    let m_ctx = json!({
        "role": "user",
        "content": format!("{ctx_text}\nWhat does metric_0 compute? One sentence.")
    });
    let r_pre = run_gate(
        cfg,
        prefill_step,
        total_steps,
        label,
        &chat_req(model, &json!([&m_ctx]), 0.0, 48),
    )?;
    let prefill_tok_s = (r_pre.prompt_tokens as f64 / (r_pre.ttft_ms.max(1.0) / 1000.0)).round();
    let msgs_hot = json!([
        m_ctx,
        {"role": "assistant", "content": r_pre.content},
        {"role": "user", "content": "What does metric_0 return on an empty slice? One short sentence."}
    ]);
    let r_hot = run_gate(
        cfg,
        prefill_step + 1,
        total_steps,
        "Turn 2 HotSession",
        &chat_req(model, &msgs_hot, 0.0, 48),
    )?;
    Ok((r_pre.prompt_tokens, prefill_tok_s, round1(r_hot.ttft_ms)))
}

fn run_hypic_gate(
    cfg: &ServerConfig,
    model: &str,
    total_steps: usize,
    nonce: u64,
) -> Result<StreamResult, String> {
    let f1_a = make_code_blocks(50, "alpha", &format!("revA_{nonce}"));
    let f1_b = f1_a.replacen("pub fn alpha_0", "pub fn alpha_0 /* revB_patch */", 1);
    let f2 = make_code_blocks(50, "beta", &format!("stable_{nonce}"));
    let f3 = make_code_blocks(50, "gamma", &format!("stable_{nonce}"));
    let warm_msgs = json!([
        {"role": "user", "content": f1_a},
        {"role": "user", "content": f2},
        {"role": "user", "content": f3},
        {"role": "user", "content": "Reply OK."}
    ]);
    let _ = sse::post_chat_sse(
        &cfg.host,
        cfg.port,
        &chat_req(model, &warm_msgs, 0.0, 12),
        Duration::from_secs(300),
        |_| {},
    )?;
    let edit_msgs = json!([
        {"role": "user", "content": f1_b},
        {"role": "user", "content": f2},
        {"role": "user", "content": f3},
        {"role": "user", "content": "What patch comment was added on alpha_0?"}
    ]);
    run_gate(
        cfg,
        6,
        total_steps,
        "HYPIC Mid-Edit (~8.5K)",
        &chat_req(model, &edit_msgs, 0.0, 24),
    )
}

fn run_gate(
    cfg: &ServerConfig,
    idx: usize,
    total: usize,
    label: &str,
    payload: &serde_json::Value,
) -> Result<StreamResult, String> {
    eprint!("  [{idx}/{total}] {label:<30} ");
    let res = sse::post_chat_sse(
        &cfg.host,
        cfg.port,
        payload,
        Duration::from_secs(300),
        |_| {},
    )?;
    eprintln!(
        "TTFT={:.1} ms | {:.1} tok/s ({} -> {} tok)",
        res.ttft_ms, res.tok_s, res.prompt_tokens, res.completion_tokens
    );
    Ok(res)
}

fn make_code_blocks(n_funcs: usize, prefix: &str, tag: &str) -> String {
    let mut out = String::with_capacity(n_funcs * 128);
    for i in 0..n_funcs {
        let k = i + 1;
        let _ = writeln!(
            out,
            "pub fn {prefix}_{i}(xs: &[f64]) -> f64 {{ // {tag}\n\
             \x20   xs.iter().enumerate().map(|(k, v)| v * ((k + {k}) as f64)).sum()\n\
             }}"
        );
    }
    out
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn format_tui_card(r: &BenchReport) -> String {
    let chip_short: String = r.chip.chars().take(16).collect();
    let macos_short: String = r.macos.chars().take(7).collect();
    let greedy_tok = if r.quick_mode { 200 } else { 450 };
    let mut s = format!(
        "┌───────────────────────────────────────┬────────────────────────┐\n\
         │ oxil Mac Benchmark · {chip_short:<16} │ {:3} GB · macOS {macos_short:<7} │\n\
         ├───────────────────────────────────────┼────────────────────────┤\n",
        r.ram_gb
    );
    let mut row = |k: &str, v: String| {
        let _ = writeln!(s, "│ {k:<37} │ {v:>21}  │");
    };
    row(
        "Cold Short Request TTFT",
        format!("{:.1} ms", r.cold_short_ttft_ms),
    );
    row(
        &format!("Coding Greedy ({greedy_tok} tok)"),
        format!("{:.1} tok/s", r.coding_greedy_tok_s),
    );
    if let Some(t06) = r.coding_temp06_tok_s {
        row(
            "Coding Sampled (temp=0.6, 300 tok)",
            format!("{t06:.1} tok/s"),
        );
    }
    row(
        &format!("Cold Prefill ({} tok)", r.prefill_tokens),
        format!("{:.0} tok/s", r.prefill_tok_s),
    );
    row(
        "Turn 2 HotSession TTFT",
        format!("{:.1} ms", r.hot_live_ttft_ms),
    );
    if let (Some(tok), Some(ms)) = (r.hypic_edit_tokens, r.hypic_edit_ttft_ms) {
        row(
            &format!("HYPIC Mid-Edit TTFT ({tok} tok)"),
            format!("{ms:.1} ms"),
        );
    }
    s.push_str("└───────────────────────────────────────┴────────────────────────┘\n");
    s
}

fn format_markdown_card(r: &BenchReport) -> String {
    let mut s = format!(
        "### OXIL Hardware Benchmark (`{c}` · {ram} GB · macOS {os})\n\n\
         - **Model**: `{m}` (`kv={kv}`, `dflash={df}`, `mtp={mtp}`)\n\n\
         | Gate | Result |\n| :--- | :---: |\n\
         | Cold Short Request TTFT | `{c1:.1} ms` |\n\
         | Coding Greedy | `{g:.1} tok/s` |\n",
        c = r.chip,
        ram = r.ram_gb,
        os = r.macos,
        m = r.loaded_model,
        kv = r.kv_mode,
        df = r.dflash_loaded,
        mtp = r.mtp_loaded,
        c1 = r.cold_short_ttft_ms,
        g = r.coding_greedy_tok_s
    );
    if let Some(t06) = r.coding_temp06_tok_s {
        let _ = writeln!(s, "| Coding Sampled (`temp=0.6`) | `{t06:.1} tok/s` |");
    }
    let _ = writeln!(
        s,
        "| Cold Prefill (`{}` tok) | `{:.0} tok/s` |",
        r.prefill_tokens, r.prefill_tok_s
    );
    let _ = writeln!(
        s,
        "| Turn 2 `HotSession` TTFT | `{:.1} ms` |",
        r.hot_live_ttft_ms
    );
    if let (Some(tok), Some(ms)) = (r.hypic_edit_tokens, r.hypic_edit_ttft_ms) {
        let _ = writeln!(s, "| `HYPIC` Mid-Edit TTFT (`{tok}` tok) | `{ms:.1} ms` |");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_tui_and_markdown_cards_cleanly() {
        let r = BenchReport {
            chip: "Apple M1 Max".to_owned(),
            ram_gb: 64,
            macos: "15.3.1".to_owned(),
            loaded_model: "Qwen4-35B-A3B-MLX-4bit".to_owned(),
            kv_mode: "tq4".to_owned(),
            dflash_loaded: true,
            cold_short_ttft_ms: 199.0,
            coding_greedy_tok_s: 103.9,
            coding_temp06_tok_s: Some(98.5),
            prefill_tokens: 16100,
            prefill_tok_s: 710.0,
            hot_live_ttft_ms: 112.4,
            hypic_edit_tokens: Some(8512),
            hypic_edit_ttft_ms: Some(1820.0),
            ..BenchReport::default()
        };
        assert!(format_tui_card(&r).contains("103.9 tok/s"));
        let md = format_markdown_card(&r);
        assert!(md.contains("`103.9 tok/s`") && md.contains("`HYPIC` Mid-Edit"));
    }
}
