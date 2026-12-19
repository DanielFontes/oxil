//! Comprehensive benchmark, parity oracle, NIAH, and soak harness for Mistral 5 (`NemoChonk`).

use std::error::Error;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use oxil_backend::TokenId;
use oxil_engine::current_phys_footprint;
use oxil_models::{
    ChatMessage, ChatRole, Mistral5KvMode, Mistral5LoadOptions, Mistral5Model,
    Mistral5SampleParams, ReasoningEffort, encode_mistral5_chat,
};
use serde::Serialize;

/// CLI options for `oxil-bench mistral5`.
#[derive(Debug, Clone)]
pub struct Mistral5BenchOpts {
    pub model_dir: PathBuf,
    pub mode: String,
    pub kv_mode: Mistral5KvMode,
    pub chunk_size: usize,
    pub max_tokens: usize,
    pub ctx_len: usize,
    pub quantize_trunk_fp8: bool,
    pub enable_mtp: bool,
    pub dump_logits: Option<PathBuf>,
    pub compare_logits: Option<PathBuf>,
    pub soak_turns: usize,
}

#[derive(Debug, Serialize)]
struct ParityReport {
    model_dir: String,
    kv_mode: String,
    quantize_trunk_fp8: bool,
    used_metal4: bool,
    load_ms: f64,
    prompt_tokens: usize,
    l1_tokens: Vec<u32>,
    mtp_tokens: Vec<u32>,
    bit_exact_match: bool,
    first_divergence: Option<usize>,
    l1_decode_tok_s: f64,
    mtp_decode_tok_s: f64,
    mtp_speedup: f64,
    mtp_al: f64,
    mtp_accept_rate: f64,
    mtp_draft_ms: f64,
    mtp_verify_ms: f64,
    mtp_commit_ms: f64,
    top5_first_logits: Vec<(u32, f32)>,
    hidden_l2_norm: f64,
    hidden_first8: Vec<f32>,
    kl_vs_ref: Option<f64>,
    top1_match_vs_ref: Option<bool>,
    decoded_preview: String,
    phys_footprint_gib: f64,
    mapped_shard_gib: f64,
    owned_weight_gib: f64,
    kv_cache_mib: f64,
}

#[derive(Debug, Serialize)]
struct SpeedReport {
    model_dir: String,
    kv_mode: String,
    used_metal4: bool,
    load_ms: f64,
    prefill_1k_tok_s: f64,
    prefill_1k_ms: f64,
    prefill_16k_tok_s: f64,
    prefill_16k_ms: f64,
    decode_l1_greedy_tok_s: f64,
    decode_mtp_greedy_tok_s: f64,
    decode_mtp_greedy_al: f64,
    decode_mtp_temp06_tok_s: f64,
    decode_mtp_temp06_al: f64,
    warm_turn2_ttft_ms: f64,
    phys_footprint_gib: f64,
    kv_cache_mib: f64,
    swap_delta_mb: f64,
}

#[derive(Debug, Serialize)]
struct NiahReport {
    model_dir: String,
    kv_mode: String,
    used_metal4: bool,
    target_ctx: usize,
    actual_prompt_tokens: usize,
    prefill_ms: f64,
    prefill_tok_s: f64,
    decode_tok_s: f64,
    mtp_al: f64,
    needles_expected: Vec<String>,
    needles_found: usize,
    needle_recall: f64,
    output_text: String,
    phys_footprint_gib: f64,
    kv_cache_mib: f64,
    swap_before_mb: f64,
    swap_after_mb: f64,
    swap_delta_mb: f64,
}

#[derive(Debug, Serialize)]
struct SoakReport {
    model_dir: String,
    kv_mode: String,
    turns: usize,
    total_tokens: usize,
    mean_tok_s: f64,
    min_tok_s: f64,
    max_tok_s: f64,
    mean_al: f64,
    peak_phys_gib: f64,
    swap_delta_mb: f64,
    per_turn_tok_s: Vec<f64>,
}

fn read_macos_swap_used_mb() -> f64 {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "vm.swapusage"])
        .output();
    let Ok(out) = out else { return 0.0 };
    let text = String::from_utf8_lossy(&out.stdout);
    // Format: "total = 1024.00M  used = 12.50M  free = 1011.50M  (encrypted)"
    if let Some(pos) = text.find("used = ") {
        let rest = &text[pos + 7..];
        let num_str: String = rest
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        if let Ok(v) = num_str.parse::<f64>() {
            let unit = rest[num_str.len()..].chars().next().unwrap_or('M');
            return if unit == 'G' { v * 1024.0 } else { v };
        }
    }
    0.0
}

pub(crate) fn compute_kl_f32(p_ref: &[f32], q_cand: &[f32]) -> (f64, bool) {
    let n = p_ref.len().min(q_cand.len());
    if n == 0 {
        return (f64::NAN, false);
    }
    if !p_ref[..n].iter().all(|v| v.is_finite()) || !q_cand[..n].iter().all(|v| v.is_finite()) {
        return (f64::NAN, false);
    }
    let mut max_p = f32::NEG_INFINITY;
    let mut max_q = f32::NEG_INFINITY;
    let mut arg_p = 0usize;
    let mut arg_q = 0usize;
    for i in 0..n {
        if p_ref[i] > max_p {
            max_p = p_ref[i];
            arg_p = i;
        }
        if q_cand[i] > max_q {
            max_q = q_cand[i];
            arg_q = i;
        }
    }
    let mut sum_p = 0.0f64;
    let mut sum_q = 0.0f64;
    for i in 0..n {
        sum_p += f64::from(p_ref[i] - max_p).exp();
        sum_q += f64::from(q_cand[i] - max_q).exp();
    }
    let log_norm_ref = f64::from(max_p) + sum_p.ln();
    let log_norm_cand = f64::from(max_q) + sum_q.ln();
    let mut kl = 0.0f64;
    for i in 0..n {
        let lp = f64::from(p_ref[i]) - log_norm_ref;
        let lq = f64::from(q_cand[i]) - log_norm_cand;
        let p = lp.exp();
        if p > 1e-12 {
            kl += p * (lp - lq);
        }
    }
    if !kl.is_finite() {
        return (f64::NAN, false);
    }
    (kl.max(0.0), arg_p == arg_q)
}

fn kv_label(m: Mistral5KvMode) -> String {
    match m {
        Mistral5KvMode::Fp8 => "fp8".to_owned(),
        Mistral5KvMode::Tq4 => "tq4".to_owned(),
    }
}

fn build_coding_prompt(model: &Mistral5Model) -> Vec<u32> {
    let msgs = vec![ChatMessage::text(
        ChatRole::User,
        "Write a clean, well-documented Python function `dijkstra(graph, start)` using heapq that returns shortest path distances from `start` to all reachable nodes. Include edge cases and a quick self-test.",
    )];
    encode_mistral5_chat(&model.tokenizer, &msgs, None, ReasoningEffort::Low)
        .into_iter()
        .map(|t| t.0)
        .collect()
}

fn build_synthetic_prompt(model: &Mistral5Model, target_tokens: usize) -> Vec<u32> {
    let base = "In distributed systems engineering, consistent hashing distributes keys across a ring of nodes to minimize remapping when cluster membership changes. Each node owns multiple virtual slots on the hash ring. ";
    let base_ids: Vec<u32> = model
        .tokenizer
        .encode_ordinary(base)
        .into_iter()
        .map(|t| t.0)
        .collect();
    let mut out = Vec::with_capacity(target_tokens + 64);
    out.push(model.tokenizer.bos_id().0);
    while out.len() + base_ids.len() < target_tokens {
        out.extend_from_slice(&base_ids);
    }
    out.truncate(target_tokens);
    out
}

/// Runs the requested Mistral 5 benchmark mode and prints a structured JSON report.
pub fn run_mistral5_bench(opts: &Mistral5BenchOpts) -> Result<(), Box<dyn Error>> {
    if opts.mode == "oracle-cpu" {
        return crate::mistral5_oracle::run_mistral5_cpu_oracle(
            &opts.model_dir,
            opts.kv_mode,
            opts.quantize_trunk_fp8,
            compute_kl_f32,
        );
    }
    let model = Mistral5Model::load(
        &opts.model_dir,
        Mistral5LoadOptions {
            kv_mode: opts.kv_mode,
            enable_mtp: opts.enable_mtp,
            quantize_trunk_fp8: opts.quantize_trunk_fp8,
            ..Mistral5LoadOptions::default()
        },
    )?;

    match opts.mode.as_str() {
        "parity" => run_parity(&model, opts),
        "speed" => run_speed(&model, opts),
        "niah" => run_niah(&model, opts),
        "soak" => run_soak(&model, opts),
        "session" => crate::mistral5_session_bench::run_session_verify(
            &std::sync::Arc::new(model),
            opts,
        ),
        "hypic" => crate::mistral5_session_bench::run_hypic_verify(
            &std::sync::Arc::new(model),
            opts,
        ),
        "vision" => crate::mistral5_vision_bench::run_vision_verify(
            &std::sync::Arc::new(model),
            opts,
        ),
        "batch" => crate::mistral5_batch_bench::run_batch_verify(
            &std::sync::Arc::new(model),
            opts,
        ),
        "calibrate" => crate::mistral5_cal_eval::run_mistral5_calibrate(&model, opts),
        "ppl-kl" => crate::mistral5_cal_eval::run_mistral5_ppl_kl(&model, opts),
        other => Err(format!(
            "unsupported mistral5 --mode '{other}' (expected parity|speed|niah|soak|session|hypic|vision|batch|calibrate|ppl-kl|oracle-cpu)"
        )
        .into()),
    }
}

#[allow(clippy::cast_precision_loss)]
fn run_parity(model: &Mistral5Model, opts: &Mistral5BenchOpts) -> Result<(), Box<dyn Error>> {
    let prompt = build_coding_prompt(model);
    let greedy = Mistral5SampleParams {
        temperature: 0.0,
        ..Mistral5SampleParams::default()
    };

    // 1. Oracle logits + hidden state on exact prompt
    model.reset_cache()?;
    let (_first, logits, _pre_ms) = model.prefill(&prompt, opts.chunk_size, true, false)?;
    let hidden = model.copy_last_hidden()?;
    let hidden_l2 = hidden
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let hidden_first8: Vec<f32> = hidden.iter().take(8).copied().collect();

    let mut top: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (u32::try_from(i).unwrap_or(0), v))
        .collect();
    top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    top.truncate(5);

    if let Some(ref dump_path) = opts.dump_logits {
        let mut f = File::create(dump_path)?;
        for &v in &logits {
            f.write_all(&v.to_le_bytes())?;
        }
    }

    let (kl_vs_ref, top1_match_vs_ref) = if let Some(ref cmp_path) = opts.compare_logits {
        let raw = fs::read(cmp_path)?;
        let ref_logits: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let (kl, top1) = compute_kl_f32(&ref_logits, &logits);
        (Some(kl), Some(top1))
    } else {
        (None, None)
    };

    // 2. Greedy L=1 baseline
    let (l1_toks, l1_stats) =
        model.generate_l1(&prompt, opts.max_tokens, greedy, opts.chunk_size, |_| true)?;

    // 3. Greedy MTP depth=3 (L=4) speculative
    let (mtp_toks, mtp_stats) =
        model.generate_mtp(&prompt, opts.max_tokens, greedy, opts.chunk_size, |_| true)?;

    let first_div = l1_toks
        .iter()
        .zip(mtp_toks.iter())
        .position(|(a, b)| a != b)
        .or_else(|| (l1_toks.len() != mtp_toks.len()).then_some(l1_toks.len().min(mtp_toks.len())));

    let l1_tids: Vec<TokenId> = l1_toks.iter().copied().map(TokenId).collect();
    let preview = model.tokenizer.decode(&l1_tids, false);
    let mem = model.mem_stats()?;
    let report = ParityReport {
        model_dir: opts.model_dir.display().to_string(),
        kv_mode: kv_label(opts.kv_mode),
        quantize_trunk_fp8: opts.quantize_trunk_fp8,
        used_metal4: mem.used_metal4,
        load_ms: model.load_ms(),
        prompt_tokens: prompt.len(),
        l1_tokens: l1_toks,
        mtp_tokens: mtp_toks,
        bit_exact_match: first_div.is_none(),
        first_divergence: first_div,
        l1_decode_tok_s: l1_stats.decode_tok_s(),
        mtp_decode_tok_s: mtp_stats.decode_tok_s(),
        mtp_speedup: if l1_stats.decode_tok_s() > 0.0 {
            mtp_stats.decode_tok_s() / l1_stats.decode_tok_s()
        } else {
            0.0
        },
        mtp_al: mtp_stats.avg_accept_len(),
        mtp_accept_rate: if mtp_stats.draft_proposed > 0 {
            mtp_stats.draft_accepted as f64 / mtp_stats.draft_proposed as f64
        } else {
            0.0
        },
        mtp_draft_ms: mtp_stats.draft_ms,
        mtp_verify_ms: mtp_stats.verify_ms,
        mtp_commit_ms: mtp_stats.commit_ms,
        top5_first_logits: top,
        hidden_l2_norm: hidden_l2,
        hidden_first8,
        kl_vs_ref,
        top1_match_vs_ref,
        decoded_preview: preview.chars().take(400).collect(),
        phys_footprint_gib: current_phys_footprint().as_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        mapped_shard_gib: mem.mapped_shard_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        owned_weight_gib: mem.owned_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        kv_cache_mib: mem.kv_cache_bytes as f64 / (1024.0 * 1024.0),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn run_speed(model: &Mistral5Model, opts: &Mistral5BenchOpts) -> Result<(), Box<dyn Error>> {
    let swap0 = read_macos_swap_used_mb();
    // Warmup 16-token pass to ensure pages & Metal 4 binary pipelines are warm
    let warm_p = build_synthetic_prompt(model, 16);
    model.reset_cache()?;
    let _ = model.prefill(&warm_p, opts.chunk_size, false, false)?;

    // 1. Prefill 1K & 16K
    let short_prompt = build_synthetic_prompt(model, 1024);
    model.reset_cache()?;
    let (_, _, short_prefill_ms) = model.prefill(&short_prompt, opts.chunk_size, false, true)?;

    let long_prompt = build_synthetic_prompt(model, 16384);
    model.reset_cache()?;
    let (_, _, long_prefill_ms) = model.prefill(&long_prompt, opts.chunk_size, false, true)?;

    // Warm Turn-2 incremental TTFT (append 32 tokens directly onto live 16K KV/GDP state!)
    let turn2_delta = build_synthetic_prompt(model, 32);
    let t_w2 = Instant::now();
    let _ = model.prefill(&turn2_delta, opts.chunk_size, false, true)?;
    let warm_turn2_ms = t_w2.elapsed().as_secs_f64() * 1000.0;

    // 2. Decode L=1 greedy, MTP depth=3 greedy, MTP depth=3 temp=0.6
    let coding = build_coding_prompt(model);
    let greedy = Mistral5SampleParams {
        temperature: 0.0,
        ..Mistral5SampleParams::default()
    };
    let sampled = Mistral5SampleParams {
        temperature: 0.6,
        top_p: 0.95,
        top_k: 0,
        min_p: 0.005,
        seed: 123,
    };
    let (_, l1_s) =
        model.generate_l1(&coding, opts.max_tokens, greedy, opts.chunk_size, |_| true)?;
    let (_, mtp_g) =
        model.generate_mtp(&coding, opts.max_tokens, greedy, opts.chunk_size, |_| true)?;
    let (_, mtp_t) =
        model.generate_mtp(&coding, opts.max_tokens, sampled, opts.chunk_size, |_| true)?;

    let mem = model.mem_stats()?;
    let swap1 = read_macos_swap_used_mb();
    let report = SpeedReport {
        model_dir: opts.model_dir.display().to_string(),
        kv_mode: kv_label(opts.kv_mode),
        used_metal4: mem.used_metal4,
        load_ms: model.load_ms(),
        prefill_1k_tok_s: 1024.0 / (short_prefill_ms / 1000.0),
        prefill_1k_ms: short_prefill_ms,
        prefill_16k_tok_s: 16384.0 / (long_prefill_ms / 1000.0),
        prefill_16k_ms: long_prefill_ms,
        decode_l1_greedy_tok_s: l1_s.decode_tok_s(),
        decode_mtp_greedy_tok_s: mtp_g.decode_tok_s(),
        decode_mtp_greedy_al: mtp_g.avg_accept_len(),
        decode_mtp_temp06_tok_s: mtp_t.decode_tok_s(),
        decode_mtp_temp06_al: mtp_t.avg_accept_len(),
        warm_turn2_ttft_ms: warm_turn2_ms,
        phys_footprint_gib: current_phys_footprint().as_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        kv_cache_mib: mem.kv_cache_bytes as f64 / (1024.0 * 1024.0),
        swap_delta_mb: (swap1 - swap0).max(0.0),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn run_niah(model: &Mistral5Model, opts: &Mistral5BenchOpts) -> Result<(), Box<dyn Error>> {
    let swap0 = read_macos_swap_used_mb();
    let needle1 = "ALPHA-9472-QUARTZ";
    let needle2 = "OMEGA-3819-COBALT";
    let filler = "The archival ledger records standard operational telemetry across regional storage clusters with nominal latency and stable throughput across routine maintenance windows.\n";
    let filler_toks = model.tokenizer.encode_ordinary(filler).len().max(1);
    let total_lines = (opts.ctx_len.saturating_sub(128)) / filler_toks;
    let pos1 = total_lines / 4;
    let pos2 = (total_lines * 3) / 4;

    let mut body = String::with_capacity(opts.ctx_len * 5);
    body.push_str("Read the following archival log carefully and extract the two secret verification codes at the end.\n\n");
    for i in 0..total_lines {
        if i == pos1 {
            let _ = writeln!(
                body,
                "CRITICAL RECORD #1: The first secret verification code is {needle1}."
            );
        } else if i == pos2 {
            let _ = writeln!(
                body,
                "CRITICAL RECORD #2: The second secret verification code is {needle2}."
            );
        } else {
            body.push_str(filler);
        }
    }
    body.push_str(
        "\nQuestion: Output ONLY the two secret verification codes separated by a space.",
    );

    let msgs = vec![ChatMessage::text(ChatRole::User, body)];
    let prompt: Vec<u32> =
        encode_mistral5_chat(&model.tokenizer, &msgs, None, ReasoningEffort::Low)
            .into_iter()
            .map(|t| t.0)
            .collect();
    let greedy = Mistral5SampleParams {
        temperature: 0.0,
        ..Mistral5SampleParams::default()
    };
    let (toks, stats) = model.generate_mtp(
        &prompt,
        opts.max_tokens.clamp(1, 512),
        greedy,
        opts.chunk_size,
        |_| true,
    )?;
    let out_tids: Vec<TokenId> = toks.iter().copied().map(TokenId).collect();
    let out_text = model.tokenizer.decode(&out_tids, false);
    let found = usize::from(out_text.contains(needle1)) + usize::from(out_text.contains(needle2));
    let mem = model.mem_stats()?;
    let swap1 = read_macos_swap_used_mb();
    let report = NiahReport {
        model_dir: opts.model_dir.display().to_string(),
        kv_mode: kv_label(opts.kv_mode),
        used_metal4: mem.used_metal4,
        target_ctx: opts.ctx_len,
        actual_prompt_tokens: prompt.len(),
        prefill_ms: stats.prefill_ms,
        prefill_tok_s: stats.prefill_tok_s(),
        decode_tok_s: stats.decode_tok_s(),
        mtp_al: stats.avg_accept_len(),
        needles_expected: vec![needle1.to_owned(), needle2.to_owned()],
        needles_found: found,
        needle_recall: found as f64 / 2.0,
        output_text: out_text,
        phys_footprint_gib: current_phys_footprint().as_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        kv_cache_mib: mem.kv_cache_bytes as f64 / (1024.0 * 1024.0),
        swap_before_mb: swap0,
        swap_after_mb: swap1,
        swap_delta_mb: (swap1 - swap0).max(0.0),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn run_soak(model: &Mistral5Model, opts: &Mistral5BenchOpts) -> Result<(), Box<dyn Error>> {
    let swap0 = read_macos_swap_used_mb();
    let prompt = build_coding_prompt(model);
    let mut per_turn = Vec::with_capacity(opts.soak_turns);
    let mut total_toks = 0usize;
    let mut sum_al = 0.0f64;
    let mut peak_phys = 0.0f64;
    for t in 0..opts.soak_turns {
        let sample = Mistral5SampleParams {
            temperature: if t % 2 == 0 { 0.0 } else { 0.6 },
            seed: 100 + t as u64,
            ..Mistral5SampleParams::default()
        };
        let (_, st) =
            model.generate_mtp(&prompt, opts.max_tokens, sample, opts.chunk_size, |_| true)?;
        per_turn.push(st.decode_tok_s());
        total_toks += st.completion_tokens;
        sum_al += st.avg_accept_len();
        let gib = current_phys_footprint().as_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        if gib > peak_phys {
            peak_phys = gib;
        }
    }
    let swap1 = read_macos_swap_used_mb();
    let mean = per_turn.iter().sum::<f64>() / per_turn.len().max(1) as f64;
    let min = per_turn.iter().copied().fold(f64::INFINITY, f64::min);
    let max = per_turn.iter().copied().fold(0.0f64, f64::max);
    let report = SoakReport {
        model_dir: opts.model_dir.display().to_string(),
        kv_mode: kv_label(opts.kv_mode),
        turns: opts.soak_turns,
        total_tokens: total_toks,
        mean_tok_s: mean,
        min_tok_s: min,
        max_tok_s: max,
        mean_al: sum_al / opts.soak_turns.max(1) as f64,
        peak_phys_gib: peak_phys,
        swap_delta_mb: (swap1 - swap0).max(0.0),
        per_turn_tok_s: per_turn,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
