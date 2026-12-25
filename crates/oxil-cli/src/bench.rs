//! Standardized pure-Rust Apple Silicon benchmark card (`oxil bench`).

use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::time::Duration;

use serde::Serialize;
use serde_json::json;

use crate::bench_eval::{self, EvalReport};
use crate::bench_helpers::{
    BenchRunOpts, chat_req, collect_bench_warnings, emit_post_bench_notices, format_ctx_k_precise,
    read_on_ac_power, read_swap_used_mb, resolve_kv_cache_bytes, round1, unix_nonce, unix_now_ms,
};
use crate::bench_share::{
    self, ShareOpts, base_submission, build_share_diag, eval_summary_from,
    fingerprint_checkpoint_dir, should_include_diag,
};
use crate::client;
use crate::discover::{
    list_dflash_checkpoints, macos_version, resolve_model_dir, sysctl_string, unified_ram_bytes,
};
use crate::server::{self, ServerConfig};
use crate::sse::{self, StreamResult};

#[derive(Debug, Default, Serialize)]
struct BenchReport {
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
    quick_mode: bool,
    cold_short_ttft_ms: f64,
    coding_greedy_tok_s: f64,
    coding_greedy_ttft_ms: f64,
    coding_temp06_tok_s: Option<f64>,
    prefill_tokens: usize,
    prefill_tok_s: f64,
    hot_live_ttft_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    hot_decode_tok_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_cache_mib: Option<f64>,
    hypic_edit_tokens: Option<usize>,
    hypic_edit_ttft_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    swap_delta_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    disk_read_delta_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    eval: Option<EvalReport>,
}

/// Runs the standardized Apple Silicon benchmark against `oxil-server` and prints a shareable card.
pub fn cmd_bench(cfg: &ServerConfig, quick: bool, opts: &BenchRunOpts<'_>) -> Result<(), String> {
    let ep = server::ensure_running(cfg)?;
    let health = client::get_health(&cfg.host, cfg.port)?;
    let chip =
        sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".to_owned());
    let model_hw = sysctl_string("hw.model").unwrap_or_else(|| "Mac".to_owned());
    let ram_gb = unified_ram_bytes().unwrap_or(0) / (1024 * 1024 * 1024);
    let macos = macos_version().unwrap_or_else(|| "unknown".to_owned());
    let kv_mode = health
        .kv_mode
        .clone()
        .unwrap_or_else(|| "unknown".to_owned());
    let is_m5 = health.is_mistral5();
    let is_univ = health.is_universal();
    let ple_offload = health
        .ple_offload
        .clone()
        .unwrap_or_else(|| if is_m5 || is_univ { "n/a" } else { "unknown" }.to_owned());
    let decode_backend = health
        .decode_backend
        .clone()
        .unwrap_or_else(|| "unknown".to_owned());

    eprintln!("Target: {chip} {ram_gb} GB ({model_hw}, macOS {macos})");
    if is_m5 {
        eprintln!(
            "Server: model={} backend={decode_backend} kv={kv_mode} mtp={}",
            ep.model_id, health.mtp_loaded
        );
    } else {
        eprintln!(
            "Server: model={} backend={decode_backend} kv={kv_mode} ple={ple_offload} dflash={} mtp={}",
            ep.model_id, health.dflash_loaded, health.mtp_loaded
        );
    }
    let dflash_local = !list_dflash_checkpoints().is_empty() || cfg.dflash_dir.is_some();
    let warnings = collect_bench_warnings(&health, ram_gb, dflash_local);
    if !warnings.is_empty() {
        eprintln!(
            "\nPreflight optimization check ({} notice(s)):",
            warnings.len()
        );
        for w in &warnings {
            eprintln!("  [!] {w}");
        }
    }
    eprintln!();

    let swap_before_mb = read_swap_used_mb();
    let total_steps = if quick { 4 } else { 6 };
    let nonce = unix_nonce();
    let (r1, r2, coding_temp06_tok_s) =
        run_decode_gates(cfg, &ep.model_id, quick, total_steps, nonce)?;
    let ph = run_prefill_and_hot_gates(cfg, &ep.model_id, quick, total_steps, nonce)?;
    let (hypic_edit_tokens, hypic_edit_ttft_ms) = if quick {
        (None, None)
    } else {
        let r_edit = run_hypic_gate(cfg, &ep.model_id, total_steps, nonce)?;
        (Some(r_edit.prompt_tokens), Some(round1(r_edit.ttft_ms)))
    };
    let swap_after_mb = read_swap_used_mb();
    let swap_delta_mb = match (swap_before_mb, swap_after_mb) {
        (Some(b), Some(a)) => Some(round1((a - b).max(0.0))),
        _ => None,
    };
    let health_after = client::get_health(&cfg.host, cfg.port).ok();
    #[allow(clippy::cast_precision_loss)]
    let disk_read_delta_mb = health_after.as_ref().and_then(|ha| {
        (ha.disk_read_bytes >= health.disk_read_bytes
            && (ha.disk_read_bytes > 0 || health.disk_read_bytes > 0))
            .then(|| {
                round1((ha.disk_read_bytes - health.disk_read_bytes) as f64 / (1024.0 * 1024.0))
            })
    });
    let pressure_ok = health_after
        .as_ref()
        .and_then(|ha| ha.memory_pressure.as_deref())
        .is_none_or(|p| !p.eq_ignore_ascii_case("critical") && !p.eq_ignore_ascii_case("hard"));
    let eval_report = if opts.eval {
        Some(bench_eval::run_eval_gates(cfg, &ep.model_id)?)
    } else {
        None
    };

    let report = BenchReport {
        chip,
        model_hw,
        ram_gb,
        macos,
        loaded_model: ep.model_id,
        architecture: health.architecture.clone(),
        decode_backend,
        kv_mode,
        ple_offload,
        dflash_loaded: health.dflash_loaded,
        mtp_loaded: health.mtp_loaded,
        quick_mode: quick,
        cold_short_ttft_ms: round1(r1.ttft_ms),
        coding_greedy_tok_s: round1(r2.tok_s),
        coding_greedy_ttft_ms: round1(r2.ttft_ms),
        coding_temp06_tok_s,
        prefill_tokens: ph.prefill_tokens,
        prefill_tok_s: ph.prefill_tok_s,
        hot_live_ttft_ms: ph.hot_live_ttft_ms,
        hot_decode_tok_s: ph.hot_decode_tok_s,
        kv_cache_mib: ph.kv_cache_mib,
        hypic_edit_tokens,
        hypic_edit_ttft_ms,
        swap_delta_mb,
        disk_read_delta_mb,
        eval: eval_report,
    };

    println!();
    print!("{}", format_tui_card(&report));
    if let Some(ref ev) = report.eval {
        print!("{}", bench_eval::format_eval_tui(ev));
    }
    let _ = io::stdout().flush();
    eprintln!(
        "Tip: run 'oxil bench --long' for 64K-256K TQ4 long-context + NIAH, or '--eval --share' for the Mac leaderboard."
    );
    emit_post_bench_notices(
        swap_delta_mb,
        disk_read_delta_mb,
        &report.ple_offload,
        report.ram_gb,
        report.dflash_loaded && report.mtp_loaded,
        &health,
        health_after.as_ref(),
    );
    if opts.markdown {
        println!("\n{}", format_markdown_card(&report));
        if let Some(ref ev) = report.eval {
            println!("{}", bench_eval::format_eval_markdown(ev));
        }
    }
    if let Some(path) = opts.out_json {
        let body = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize benchmark JSON: {e}"))?
            + "\n";
        fs::write(path, body).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        eprintln!("Saved JSON report to {}", path.display());
    }
    if opts.share {
        let ckpt_dir = resolve_model_dir(cfg).ok();
        let mut sub = base_submission(
            if quick { "quick" } else { "standard" },
            report.chip.clone(),
            report.model_hw.clone(),
            report.ram_gb,
            report.macos.clone(),
            report.loaded_model.clone(),
        );
        sub.architecture.clone_from(&report.architecture);
        sub.model_fingerprint_sha256 = ckpt_dir.as_deref().and_then(fingerprint_checkpoint_dir);
        sub.decode_backend.clone_from(&report.decode_backend);
        sub.kv_mode.clone_from(&report.kv_mode);
        sub.ple_offload.clone_from(&report.ple_offload);
        sub.dflash_loaded = report.dflash_loaded;
        sub.mtp_loaded = report.mtp_loaded;
        sub.coding_greedy_tok_s = Some(report.coding_greedy_tok_s);
        sub.coding_temp06_tok_s = report.coding_temp06_tok_s;
        sub.prefill_tokens = report.prefill_tokens;
        sub.prefill_tok_s = report.prefill_tok_s;
        sub.cold_short_ttft_ms = Some(report.cold_short_ttft_ms);
        sub.hot_live_ttft_ms = report.hot_live_ttft_ms;
        sub.hot_decode_tok_s = report.hot_decode_tok_s;
        sub.kv_cache_mib = report.kv_cache_mib;
        sub.swap_delta_mb = report.swap_delta_mb;
        sub.zero_swap_verified = report.swap_delta_mb.is_some_and(|d| d <= 16.0)
            && report.disk_read_delta_mb.is_none_or(|d| d <= 512.0)
            && pressure_ok;
        if let Some(ref ev) = report.eval {
            sub.quality_verified = ev.quality_verified;
            sub.eval = Some(eval_summary_from(ev));
        }
        if should_include_diag(opts.yes, opts.with_diag, opts.no_diag) {
            sub.diag = build_share_diag(
                &health,
                health_after.as_ref(),
                report.disk_read_delta_mb,
                read_on_ac_power(),
            );
        }
        bench_share::submit_to_leaderboard(
            sub,
            &ShareOpts {
                dry_run: opts.dry_run,
                yes: opts.yes,
                endpoint_url: opts.leaderboard_url,
            },
        )?;
    }
    Ok(())
}

fn run_decode_gates(
    cfg: &ServerConfig,
    model: &str,
    quick: bool,
    total_steps: usize,
    nonce: u64,
) -> Result<(StreamResult, StreamResult, Option<f64>), String> {
    let tag = format!("{:08x}", nonce & 0xFFFF_FFFF);
    let r1 = run_gate(
        cfg,
        1,
        total_steps,
        "Cold Short Request",
        &chat_req(
            model,
            &json!([{"role": "user", "content": format!("[r:{tag}] Reply with exactly: OK.")}]),
            0.0,
            16,
        ),
    )?;
    let greedy_max = if quick { 200 } else { 450 };
    let lru_prompt = format!(
        "[r:{tag}] Write a complete, clean Python LRU cache class using a doubly linked list and dict with O(1) get and put methods, type hints, and tests."
    );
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
            &json!([{"role": "user", "content": format!("[r:{tag}] Write a clean Rust ring buffer struct with push, pop, and len methods.")}]),
            0.6,
            300,
        );
        req3["seed"] = json!(42);
        let r3 = run_gate(cfg, 3, total_steps, "Coding Sampled (temp=0.6)", &req3)?;
        Some(round1(r3.tok_s))
    };
    Ok((r1, r2, t06))
}

struct PrefillHotMetrics {
    prefill_tokens: usize,
    prefill_tok_s: f64,
    hot_live_ttft_ms: f64,
    hot_decode_tok_s: Option<f64>,
    kv_cache_mib: Option<f64>,
}

#[allow(clippy::cast_precision_loss)]
fn run_prefill_and_hot_gates(
    cfg: &ServerConfig,
    model: &str,
    quick: bool,
    total_steps: usize,
    nonce: u64,
) -> Result<PrefillHotMetrics, String> {
    let prefill_start_ms = unix_now_ms();
    let (n_funcs, prefill_step, label) = if quick {
        (40, 3, "Cold Prefill (~2K)")
    } else {
        (290, 4, "Cold Prefill (~16K)")
    };
    let tag = format!("r{:08x}", nonce & 0xFFFF_FFFF);
    let ctx_text = make_code_blocks(n_funcs, "metric", &tag);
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
    let hot_decode_tok_s = (r_hot.tok_s > 0.0).then(|| round1(r_hot.tok_s));
    let health_after = client::get_health(&cfg.host, cfg.port).ok();
    let kv_bytes = resolve_kv_cache_bytes(
        cfg,
        health_after.as_ref(),
        prefill_start_ms,
        r_hot.prompt_tokens.max(r_pre.prompt_tokens),
    );
    let kv_cache_mib = (kv_bytes > 0).then(|| round1(kv_bytes as f64 / (1024.0 * 1024.0)));
    Ok(PrefillHotMetrics {
        prefill_tokens: r_pre.prompt_tokens,
        prefill_tok_s,
        hot_live_ttft_ms: round1(r_hot.ttft_ms),
        hot_decode_tok_s,
        kv_cache_mib,
    })
}

fn run_hypic_gate(
    cfg: &ServerConfig,
    model: &str,
    total_steps: usize,
    nonce: u64,
) -> Result<StreamResult, String> {
    let tag = format!("{:08x}", nonce & 0xFFFF_FFFF);
    let f1_a = make_code_blocks(50, "alpha", &format!("revA_{tag}"));
    let f1_b = f1_a.replacen("pub fn alpha_0", "pub fn alpha_0 /* revB_patch */", 1);
    let f2 = make_code_blocks(50, "beta", &format!("stable_{tag}"));
    let f3 = make_code_blocks(50, "gamma", &format!("stable_{tag}"));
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

fn format_tui_card(r: &BenchReport) -> String {
    let chip_short: String = r.chip.chars().take(16).collect();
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
    let greedy_tok = if r.quick_mode { 200 } else { 450 };
    let mut s = format!(
        "┌───────────────────────────────────────┬──────────────────────────┐\n\
         │ oxil Mac Benchmark · {chip_short:<16} │ {ram_hdr_short:>24} │\n\
         ├───────────────────────────────────────┴──────────────────────────┤\n\
         │ {cfg_short:<64} │\n\
         ├───────────────────────────────────────┬──────────────────────────┤\n",
    );
    let mut row = |k: &str, v: String| {
        let k_trim: String = k.chars().take(37).collect();
        let v_trim: String = v.chars().take(23).collect();
        let _ = writeln!(s, "│ {k_trim:<37} │ {v_trim:>23}  │");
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
    if let Some(ts) = r.hot_decode_tok_s
        && ts > 0.0
    {
        row(
            &format!("Decode @ {}", format_ctx_k_precise(r.prefill_tokens)),
            format!("{ts:.1} tok/s"),
        );
    }
    if let Some(mib) = r.kv_cache_mib
        && mib > 0.0
    {
        row(
            &format!("KV Cache Footprint ({})", r.kv_mode),
            format!("{mib:.1} MiB"),
        );
    }
    if let (Some(tok), Some(ms)) = (r.hypic_edit_tokens, r.hypic_edit_ttft_ms) {
        row(
            &format!("HYPIC Mid-Edit TTFT ({tok} tok)"),
            format!("{ms:.1} ms"),
        );
    }
    s.push_str("└───────────────────────────────────────┴──────────────────────────┘\n");
    s
}

fn format_markdown_card(r: &BenchReport) -> String {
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
    let mut s = format!(
        "### OXIL Hardware Benchmark (`{c}` · {ram} GB · macOS {os})\n\n\
         - **Model**: `{m}` ({meta_line})\n\n\
         | Gate | Result |\n| :--- | :---: |\n\
         | Cold Short Request TTFT | `{c1:.1} ms` |\n\
         | Coding Greedy | `{g:.1} tok/s` |\n",
        c = r.chip,
        ram = r.ram_gb,
        os = r.macos,
        m = r.loaded_model,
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
    if let Some(ts) = r.hot_decode_tok_s
        && ts > 0.0
    {
        let _ = writeln!(
            s,
            "| Decode @ `{}` | `{ts:.1} tok/s` |",
            format_ctx_k_precise(r.prefill_tokens)
        );
    }
    if let Some(mib) = r.kv_cache_mib
        && mib > 0.0
    {
        let _ = writeln!(
            s,
            "| KV Cache Footprint (`{}`) | `{mib:.1} MiB` |",
            r.kv_mode
        );
    }
    if let (Some(tok), Some(ms)) = (r.hypic_edit_tokens, r.hypic_edit_ttft_ms) {
        let _ = writeln!(s, "| `HYPIC` Mid-Edit TTFT (`{tok}` tok) | `{ms:.1} ms` |");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_helpers::format_swap_warning;

    #[test]
    fn renders_tui_and_markdown_cards_cleanly() {
        let r = BenchReport {
            chip: "Apple M1 Max".to_owned(),
            ram_gb: 64,
            macos: "15.3.1".to_owned(),
            loaded_model: "Qwen4-35B-A3B-MLX-4bit".to_owned(),
            decode_backend: "direct-metal3".to_owned(),
            kv_mode: "tq4".to_owned(),
            ple_offload: "mmap".to_owned(),
            dflash_loaded: true,
            cold_short_ttft_ms: 199.0,
            coding_greedy_tok_s: 103.9,
            coding_temp06_tok_s: Some(98.5),
            prefill_tokens: 16100,
            prefill_tok_s: 710.0,
            hot_live_ttft_ms: 112.4,
            hot_decode_tok_s: Some(88.2),
            kv_cache_mib: Some(98.5),
            hypic_edit_tokens: Some(8512),
            hypic_edit_ttft_ms: Some(1820.0),
            ..BenchReport::default()
        };
        let card = format_tui_card(&r);
        assert!(card.contains("103.9 tok/s"));
        assert!(card.contains("88.2 tok/s") && card.contains("98.5 MiB"));
        assert!(card.contains("backend=direct-metal3 · ple=mmap"));
        let expected_w = card.lines().next().map_or(0, |l| l.chars().count());
        for line in card.lines() {
            assert_eq!(line.chars().count(), expected_w, "misaligned row: {line}");
        }
        // Extreme width inputs (1024 GB RAM + long fallback backend tag) must preserve exact width.
        let wide = BenchReport {
            ram_gb: 1024,
            macos: "27.0.1-beta".to_owned(),
            decode_backend: "direct-metal4-nax (dflash:libmlx)".to_owned(),
            ..r
        };
        let wide_card = format_tui_card(&wide);
        for line in wide_card.lines() {
            assert_eq!(
                line.chars().count(),
                expected_w,
                "misaligned wide row: {line}"
            );
        }
        let md = format_markdown_card(&wide);
        assert!(md.contains("`103.9 tok/s`") && md.contains("`HYPIC` Mid-Edit"));
        assert!(
            md.contains("`backend=direct-metal4-nax (dflash:libmlx)`") && md.contains("`ple=mmap`")
        );
    }

    #[test]
    fn bench_preflight_flags_missing_dflash_ple_ram_swap_and_libmlx_fallback() {
        let optimal = client::HealthInfo {
            version: Some("0.1.9".to_owned()),
            mlx_version: Some("0.32.5".to_owned()),
            loaded_model: Some("Swift-Qwen4-35B-A3B-MLX-4bit".to_owned()),
            architecture: None,
            mtp_loaded: true,
            dflash_loaded: true,
            vision_loaded: true,
            vision_mode: Some("lazy".to_owned()),
            vision_resident: Some(false),
            kv_mode: Some("tq4".to_owned()),
            ple_offload: Some("mmap".to_owned()),
            decode_backend: Some("direct-metal3".to_owned()),
            max_context_tokens: Some(1_048_576),
            phys_footprint_bytes: 22_000_000_000,
            gpu_active_bytes: 21_500_000_000,
            disk_read_bytes: 0,
            mapped_weight_bytes: 0,
            kv_cache_bytes: 0,
            memory_pressure: Some("ok".to_owned()),
            diag: None,
            gpu_stalls_total: 0,
        };
        assert_eq!(
            collect_bench_warnings(&optimal, 64, true),
            Vec::<String>::new()
        );

        let degraded = client::HealthInfo {
            dflash_loaded: false,
            ple_offload: Some("ram".to_owned()),
            decode_backend: Some("libmlx".to_owned()),
            kv_mode: Some("bf16".to_owned()),
            memory_pressure: Some("soft".to_owned()),
            ..optimal.clone()
        };
        let warns = collect_bench_warnings(&degraded, 48, false);
        assert_eq!(warns.len(), 5);
        assert!(warns.iter().any(|w| w.contains("oxil models pull dflash2")));
        assert!(warns.iter().any(|w| w.contains("48 GB Mac")));
        assert!(warns.iter().any(|w| w.contains("Direct Metal")));
        assert!(warns.iter().any(|w| w.contains("Memory pressure")));
        assert!(warns.iter().any(|w| w.contains("kv_quant tq4")));

        // When DFlash2 is already local but disabled, hint suggests unsetting `no_dflash`.
        let local_disabled = collect_bench_warnings(&degraded, 64, true);
        assert!(local_disabled.iter().any(|w| w.contains("unset no_dflash")));

        // 64 GB Mac running a 6-bit model with PLE in RAM also gets flagged.
        let six_bit_ram = client::HealthInfo {
            loaded_model: Some("Swift-Qwen4-35B-A3B-MLX-6bit".to_owned()),
            ple_offload: Some("ram".to_owned()),
            ..optimal
        };
        assert_eq!(collect_bench_warnings(&six_bit_ram, 64, true).len(), 1);

        // Swap parser handles M, G, and K suffixes from macOS `sysctl -n vm.swapusage`.
        assert_eq!(
            crate::bench_helpers::parse_swap_used_mb(
                "total = 10240.00M  used = 8833.06M  free = 1406.94M  (encrypted)"
            ),
            Some(8833.06)
        );
        assert_eq!(
            crate::bench_helpers::parse_swap_used_mb("total = 4.00G  used = 1.50G  free = 2.50G"),
            Some(1536.0)
        );
        let w_ram = format_swap_warning(1200.0, "ram", 32, true);
        assert!(w_ram.contains("ple_offload mmap"));
        let w_mmap = format_swap_warning(2936.8, "mmap", 24, true);
        assert!(w_mmap.contains("already active"));
        assert!(!w_mmap.contains("config set ple_offload mmap"));
        assert!(w_mmap.contains("--no-mtp"));

        // Mistral 5 optimal health produces zero false DFlash2/PLE warnings and clean aligned card.
        let m5_ok = client::HealthInfo {
            version: Some("0.1.9".to_owned()),
            mlx_version: None,
            loaded_model: Some("NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP".to_owned()),
            architecture: Some("mistral5_nemochonk".to_owned()),
            mtp_loaded: true,
            dflash_loaded: false,
            vision_loaded: false,
            vision_mode: Some("off".to_owned()),
            vision_resident: Some(false),
            kv_mode: Some("tq4".to_owned()),
            ple_offload: None,
            decode_backend: Some("direct-metal4".to_owned()),
            max_context_tokens: Some(1_048_576),
            phys_footprint_bytes: 1_000_000_000,
            gpu_active_bytes: 0,
            disk_read_bytes: 0,
            mapped_weight_bytes: 0,
            kv_cache_bytes: 0,
            memory_pressure: Some("ok".to_owned()),
            diag: None,
            gpu_stalls_total: 0,
        };
        assert_eq!(
            collect_bench_warnings(&m5_ok, 64, false),
            Vec::<String>::new()
        );
        let m5_no_mtp = client::HealthInfo {
            mtp_loaded: false,
            ..m5_ok
        };
        assert!(
            collect_bench_warnings(&m5_no_mtp, 64, false)
                .iter()
                .any(|w| w.contains("MTP depth=3"))
        );
        let m5_card = format_tui_card(&BenchReport {
            chip: "Apple M1 Max".to_owned(),
            ram_gb: 64,
            macos: "27.0.1".to_owned(),
            loaded_model: "NemoChonk-Nano-95B-A7B-OXIL-Q3-MTP".to_owned(),
            architecture: Some("mistral5_nemochonk".to_owned()),
            decode_backend: "direct-metal4".to_owned(),
            kv_mode: "tq4".to_owned(),
            ple_offload: "n/a".to_owned(),
            mtp_loaded: true,
            coding_greedy_tok_s: 46.5,
            ..BenchReport::default()
        });
        assert!(m5_card.contains("(mistral5)"));
        let m5_w = m5_card.lines().next().map_or(0, |l| l.chars().count());
        for line in m5_card.lines() {
            assert_eq!(line.chars().count(), m5_w, "misaligned m5 row: {line}");
        }
    }
}
