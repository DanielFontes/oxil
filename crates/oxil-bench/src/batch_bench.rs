//! Multi-stream continuous batching benchmark harness (`oxil-bench batch`).
//!
//! Drives `InferenceEngine` directly at configurable stream concurrency levels (`1, 4, 8, 16, 32`)
//! in either uncached independent-prompt mode (comparable to `oMLX 0.8.5` multi-stream cards) or
//! shared-prefix agent-swarm mode (testing `HYPIC` prefix reuse across concurrent streams).

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use oxil_engine::{
    ChatInferenceRequest, EngineConfig, GenerationEvent, InferenceEngine, MemoryGuard,
    MemoryGuardConfig, RequestId, SamplingParams, current_phys_footprint, default_hot_checkpoints,
    default_hot_pool_bytes, default_hot_pool_slots, default_memory_ceiling, physical_memory_bytes,
};
use oxil_models::{
    ChatMessage, ChatRole, DEFAULT_PLE_ROW_CACHE_BYTES, KvQuantMode, PleOffloadMode,
    ReasoningEffort, VisionMode,
};
use serde::Serialize;
use tokio_util::sync::CancellationToken;

/// Configuration for `oxil-bench batch`.
pub struct BatchBenchOpts {
    /// Model checkpoint directory.
    pub model_dir: PathBuf,
    /// Optional `DFlash2` companion draft checkpoint directory.
    pub dflash_dir: Option<PathBuf>,
    /// List of concurrent stream counts to sweep (e.g. `[1, 4, 8, 16]`).
    pub concurrencies: Vec<usize>,
    /// Approximate prompt length in tokens per stream.
    pub prompt_tokens: usize,
    /// Generation length (`max_tokens`) per stream.
    pub gen_tokens: usize,
    /// Live KV quantization mode.
    pub kv_mode: KvQuantMode,
    /// PLE table offload mode.
    pub ple_offload: PleOffloadMode,
    /// Sampling temperature (`0.0` = greedy).
    pub temperature: f32,
    /// When `true`, all concurrent streams share a common `prompt_tokens`-token system prefix.
    pub shared_prefix: bool,
    /// Optional explicit `--max-batch-size` override (`0` = auto).
    pub max_batch_size: usize,
    /// Disable bundled `Lightning MTP` draft head.
    pub no_mtp: bool,
    /// Run a short untimed solo warmup turn before measuring.
    pub warmup: bool,
}

/// Metrics recorded for a single concurrency tier `c`.
#[derive(Debug, Clone, Serialize)]
pub struct ConcurrencyTierReport {
    /// Concurrent parallel requests launched simultaneously.
    pub concurrency: usize,
    /// Total wall-clock seconds from batch launch until final stream completion.
    pub wall_secs: f64,
    /// Total completion tokens generated across all streams.
    pub total_completion_tokens: usize,
    /// Total prompt tokens across all streams.
    pub total_prompt_tokens: usize,
    /// Total prompt tokens served from cache (`HYPIC` / `HotSession`).
    pub total_cached_tokens: usize,
    /// End-to-end aggregate throughput (`total_completion_tokens / wall_secs`).
    pub e2e_agg_tok_s: f64,
    /// Pure decode-window aggregate throughput (`total_completion_tokens / decode_window_secs`).
    pub decode_agg_tok_s: f64,
    /// Mean per-stream decode throughput (`tok/s`).
    pub per_stream_tok_s: f64,
    /// Median time-to-first-token across streams (ms).
    pub ttft_p50_ms: f64,
    /// 95th percentile time-to-first-token across streams (ms).
    pub ttft_p95_ms: f64,
    /// Median inter-token latency across all streamed deltas (ms).
    pub itl_p50_ms: f64,
    /// 95th percentile inter-token latency across all streamed deltas (ms).
    pub itl_p95_ms: f64,
    /// Active Metal GPU memory observed at tier completion (GiB).
    pub gpu_active_gib: f64,
    /// Darwin process `phys_footprint` observed at tier completion (GiB).
    pub phys_footprint_gib: f64,
    /// macOS swap delta across this concurrency tier (MiB).
    pub swap_delta_mib: f64,
}

/// Complete JSON report returned by `oxil-bench batch`.
#[derive(Debug, Serialize)]
pub struct BatchBenchReport {
    /// Loaded model identifier.
    pub model_id: String,
    /// Active decode backend (`direct-metal4-nax`, `direct-metal3`, or `libmlx`).
    pub decode_backend: String,
    /// Resolved continuous-batching `max_batch_size`.
    pub max_batch_size: usize,
    /// Whether `DFlash2` drafter was loaded (active on `B == 1` & demotion).
    pub dflash_loaded: bool,
    /// Whether `shared_prefix` swarm mode was enabled.
    pub shared_prefix: bool,
    /// Sampling temperature used across all tiers.
    pub temperature: f32,
    /// Generation cap per stream.
    pub gen_tokens: usize,
    /// Per-concurrency benchmark results.
    pub tiers: Vec<ConcurrencyTierReport>,
}

/// Runs the continuous batching benchmark sweep and prints an ASCII summary table.
#[allow(clippy::cast_precision_loss)]
pub fn run_batch_bench(opts: &BatchBenchOpts) -> Result<BatchBenchReport, Box<dyn Error>> {
    let phys_ram = physical_memory_bytes();
    let ceiling = default_memory_ceiling(phys_ram);
    let max_requested = opts.concurrencies.iter().copied().max().unwrap_or(1);
    let max_batch_size = if opts.max_batch_size > 0 {
        opts.max_batch_size
    } else {
        max_requested
    };

    let engine = InferenceEngine::start(EngineConfig {
        model_dir: opts.model_dir.clone(),
        kv_mode: opts.kv_mode,
        ple_offload: opts.ple_offload,
        vision_mode: VisionMode::Off,
        ple_row_cache_bytes: DEFAULT_PLE_ROW_CACHE_BYTES,
        ssd_cache_dir: None,
        ssd_max_bytes: 0,
        chunk_tokens: 4_096,
        enable_mtp: !opts.no_mtp,
        dflash_dir: opts.dflash_dir.clone(),
        dflash_auto_discovered: false,
        dflash_q8: true,
        allow_local_media: false,
        hot_pool_bytes: default_hot_pool_bytes(phys_ram),
        hot_pool_max_slots: default_hot_pool_slots(phys_ram),
        hot_pool_max_checkpoints: default_hot_checkpoints(phys_ram),
        max_batch_size,
        memory_guard: MemoryGuard::new(MemoryGuardConfig::with_ceiling(ceiling)),
    })?;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()?;

    let mut next_req_id = 1u64;
    if opts.warmup {
        let _ = rt.block_on(run_tier(
            &engine,
            1,
            32,
            16,
            opts.temperature,
            false,
            &mut next_req_id,
        ))?;
    }

    let mut tiers = Vec::with_capacity(opts.concurrencies.len());
    for &c in &opts.concurrencies {
        if c == 0 {
            continue;
        }
        let tier = rt.block_on(run_tier(
            &engine,
            c,
            opts.prompt_tokens,
            opts.gen_tokens,
            opts.temperature,
            opts.shared_prefix,
            &mut next_req_id,
        ))?;
        tiers.push(tier);
    }

    let info = engine.model_info();
    let report = BatchBenchReport {
        model_id: info.model_id.clone(),
        decode_backend: info.decode_backend.clone(),
        max_batch_size: info.max_batch_size,
        dflash_loaded: info.dflash_loaded,
        shared_prefix: opts.shared_prefix,
        temperature: opts.temperature,
        gen_tokens: opts.gen_tokens,
        tiers,
    };
    print_summary_table(&report);
    Ok(report)
}

#[allow(clippy::cast_precision_loss)]
async fn run_tier(
    engine: &InferenceEngine,
    concurrency: usize,
    prompt_tokens: usize,
    gen_tokens: usize,
    temperature: f32,
    shared_prefix: bool,
    next_req_id: &mut u64,
) -> Result<ConcurrencyTierReport, Box<dyn Error>> {
    let swap_before = macos_swap_used_bytes();
    let shared_sys = if shared_prefix {
        // Ensure the shared system prefix reliably exceeds `MIN_SHARED_PREFIX_CACHE_TOKENS` (128)
        // when `prompt_tokens >= 128` so Stream 0 caches it in `HypicStore` for Streams 1..N.
        let target_sys = if prompt_tokens >= 128 {
            prompt_tokens.max(144)
        } else {
            prompt_tokens
        };
        Some(format!(
            "Shared repository guidelines for run {}: {}",
            *next_req_id,
            build_filler_text(0, target_sys, 0)
        ))
    } else {
        None
    };

    // Pre-build all requests before submitting so the tight submission burst lands together in
    // `BatchScheduler` instead of racing Stream 0 into solo `B == 1` prefill.
    let mut requests = Vec::with_capacity(concurrency);
    for stream_idx in 0..concurrency {
        let req_id = RequestId(*next_req_id);
        *next_req_id += 1;
        let messages =
            build_stream_messages(stream_idx, req_id.0, prompt_tokens, shared_sys.as_deref());
        requests.push(ChatInferenceRequest {
            id: req_id,
            messages,
            tools: Vec::new(),
            reasoning_effort: ReasoningEffort::Off,
            preserve_thinking: false,
            max_tokens: gen_tokens,
            sampling: SamplingParams {
                temperature,
                top_p: 0.95,
                top_k: 20,
                seed: Some(1_000 + stream_idx as u64),
                presence_penalty: 0.0,
                stop_sequences: Vec::new(),
            },
            constraint: None,
            cancel: CancellationToken::new(),
        });
    }

    let t_launch = Instant::now();
    let mut receivers = Vec::with_capacity(concurrency);
    for req in requests {
        let rx = engine.submit_chat(req)?;
        receivers.push((rx, Instant::now()));
    }

    let mut handles = Vec::with_capacity(concurrency);
    for (mut rx, stream_start) in receivers {
        handles.push(tokio::spawn(async move {
            let mut first_delta_at: Option<Instant> = None;
            let mut last_delta_at: Option<Instant> = None;
            let mut itls_ms = Vec::new();
            let mut prompt_toks = 0usize;
            let mut cached_toks = 0usize;
            let mut comp_toks = 0usize;
            let mut ttft_ms = 0.0_f64;
            let mut dec_tps = 0.0_f64;
            let mut saw_finished = false;
            let mut err_msg: Option<String> = None;

            while let Some(ev) = rx.recv().await {
                match ev {
                    GenerationEvent::Delta { content, reasoning }
                        if !content.is_empty() || !reasoning.is_empty() =>
                    {
                        let now = Instant::now();
                        if first_delta_at.is_none() {
                            first_delta_at = Some(now);
                        } else if let Some(prev) = last_delta_at {
                            itls_ms.push(now.duration_since(prev).as_secs_f64() * 1_000.0);
                        }
                        last_delta_at = Some(now);
                    }
                    GenerationEvent::Delta { .. } | GenerationEvent::ToolCall(_) => {}
                    GenerationEvent::Finished { usage, metrics, .. } => {
                        prompt_toks = usage.prompt_tokens;
                        cached_toks = usage.cached_tokens;
                        comp_toks = usage.completion_tokens;
                        ttft_ms = metrics.ttft_ms;
                        dec_tps = metrics.decode_tok_s;
                        saw_finished = true;
                        break;
                    }
                    GenerationEvent::Error(e) => {
                        err_msg = Some(e.to_string());
                        break;
                    }
                }
            }
            if !saw_finished && err_msg.is_none() {
                err_msg = Some("stream channel closed prematurely before Finished event".into());
            }
            let finished_at = Instant::now();
            // Always prefer client wall-clock TTFT (includes queue wait + prefill + first token).
            if let Some(t0) = first_delta_at {
                ttft_ms = t0.duration_since(stream_start).as_secs_f64() * 1_000.0;
            }
            StreamResult {
                first_delta_at,
                finished_at,
                itls_ms,
                prompt_toks,
                cached_toks,
                comp_toks,
                ttft_ms,
                dec_tps,
                err_msg,
            }
        }));
    }

    let mut total_comp = 0usize;
    let mut total_prompt = 0usize;
    let mut total_cached = 0usize;
    let mut ttfts = Vec::with_capacity(concurrency);
    let mut all_itls = Vec::new();
    let mut sum_per_stream_tps = 0.0_f64;
    let mut earliest_first_tok: Option<Instant> = None;
    let mut latest_finish = t_launch;

    for h in handles {
        let r = h.await?;
        if let Some(msg) = r.err_msg {
            return Err(format!("stream failed at c={concurrency}: {msg}").into());
        }
        total_comp += r.comp_toks;
        total_prompt += r.prompt_toks;
        total_cached += r.cached_toks;
        ttfts.push(r.ttft_ms);
        all_itls.extend(r.itls_ms);
        sum_per_stream_tps += r.dec_tps;
        if let Some(ft) = r.first_delta_at {
            earliest_first_tok = Some(match earliest_first_tok {
                Some(prev) => prev.min(ft),
                None => ft,
            });
        }
        latest_finish = latest_finish.max(r.finished_at);
    }

    let wall_secs = latest_finish
        .duration_since(t_launch)
        .as_secs_f64()
        .max(1e-6);
    let decode_window_secs = earliest_first_tok
        .map_or(wall_secs, |t0| {
            latest_finish.duration_since(t0).as_secs_f64()
        })
        .max(1e-6);
    // Subtract each stream's initial pre-window token to match `per_stream_tok_s` (`(N - 1) / dec_s`).
    let post_first_comp = total_comp.saturating_sub(concurrency);
    let decode_agg_tok_s = if post_first_comp > 0 {
        (post_first_comp as f64) / decode_window_secs
    } else {
        0.0
    };
    let swap_after = macos_swap_used_bytes();
    let swap_delta_mib = (swap_after.saturating_sub(swap_before) as f64) / (1024.0 * 1024.0);

    Ok(ConcurrencyTierReport {
        concurrency,
        wall_secs,
        total_completion_tokens: total_comp,
        total_prompt_tokens: total_prompt,
        total_cached_tokens: total_cached,
        e2e_agg_tok_s: (total_comp as f64) / wall_secs,
        decode_agg_tok_s,
        per_stream_tok_s: sum_per_stream_tps / (concurrency.max(1) as f64),
        ttft_p50_ms: percentile(&mut ttfts, 50.0),
        ttft_p95_ms: percentile(&mut ttfts, 95.0),
        itl_p50_ms: percentile(&mut all_itls, 50.0),
        itl_p95_ms: percentile(&mut all_itls, 95.0),
        gpu_active_gib: (engine.gpu_active_bytes().as_bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
        phys_footprint_gib: (current_phys_footprint().as_bytes() as f64)
            / (1024.0 * 1024.0 * 1024.0),
        swap_delta_mib,
    })
}

struct StreamResult {
    first_delta_at: Option<Instant>,
    finished_at: Instant,
    itls_ms: Vec<f64>,
    prompt_toks: usize,
    cached_toks: usize,
    comp_toks: usize,
    ttft_ms: f64,
    dec_tps: f64,
    err_msg: Option<String>,
}

fn build_stream_messages(
    stream_idx: usize,
    unique_salt: u64,
    prompt_tokens: usize,
    shared_sys: Option<&str>,
) -> Vec<ChatMessage> {
    const TOPICS: [&str; 8] = [
        "lock-free ring buffer in Rust with atomic acquire-release ordering",
        "B+ tree node split and merge algorithm with unit tests",
        "async HTTP/1.1 chunked transfer parser without allocations",
        "SIMD-friendly radix sort for 64-bit unsigned keys",
        "consistent hashing ring with virtual nodes and bounded load",
        "incremental JSON streaming parser handling split UTF-8 bytes",
        "LRU-K page replacement cache with O(1) eviction",
        "parallel work-stealing deque using Chase-Lev indices",
    ];
    let topic = TOPICS[stream_idx % TOPICS.len()];
    if let Some(sys) = shared_sys {
        vec![
            ChatMessage {
                role: ChatRole::System,
                content: sys.to_owned(),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                parts: Vec::new(),
            },
            ChatMessage {
                role: ChatRole::User,
                content: format!(
                    "Worker #{stream_idx} (run {unique_salt}): Write a clean implementation of a {topic}. Keep it concise and complete."
                ),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
                parts: Vec::new(),
            },
        ]
    } else {
        // Unique uncached prompt per stream (different leading token sequence to guarantee cold prefill).
        let filler = build_filler_text(stream_idx, prompt_tokens.saturating_sub(40), unique_salt);
        let content = if filler.is_empty() {
            format!("Task {unique_salt}.{stream_idx}: Write a clean, concise {topic}.")
        } else {
            format!("Task {unique_salt}.{stream_idx}: {filler} Write a clean, concise {topic}.")
        };
        vec![ChatMessage {
            role: ChatRole::User,
            content,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            parts: Vec::new(),
        }]
    }
}

fn build_filler_text(stream_idx: usize, approx_tokens: usize, salt: u64) -> String {
    const CLAUSES: [&str; 16] = [
        "Keep memory allocations bounded and avoid hidden copies on the hot path.",
        "Ensure thread safety with clear ownership invariants and deterministic behavior.",
        "Prefer simple contiguous data structures that stay friendly to CPU caches.",
        "Handle empty inputs, boundary indices, and capacity wraparound cleanly.",
        "Document complexity guarantees for insertion, lookup, and eviction paths.",
        "Avoid recursion so stack usage remains constant under adversarial inputs.",
        "Separate public interfaces from internal helpers to keep testing straightforward.",
        "Validate preconditions early and return typed errors instead of panicking.",
        "Use explicit integer widths and checked arithmetic for buffer offsets.",
        "Design the layout to minimize false sharing across concurrent workers.",
        "Support incremental streaming without buffering the entire payload upfront.",
        "Preserve deterministic ordering when two keys compare equal during merges.",
        "Keep lock hold durations minimal and release handles before external callbacks.",
        "Expose concise helper methods so callers can inspect live utilization metrics.",
        "Favor zero-copy slices when parsing headers or framing binary records.",
        "Include brief inline comments explaining subtle synchronization barriers.",
    ];
    if approx_tokens == 0 {
        return String::new();
    }
    // Each clause is ~11-13 BPE tokens; ceil-divide by 11 so shared prefixes hit target length.
    let n_clauses = approx_tokens.div_ceil(11).max(1);
    let salt_idx = usize::try_from(salt % (CLAUSES.len() as u64)).unwrap_or(0);
    let start = (salt_idx * 7 + stream_idx * 3) % CLAUSES.len();
    let mut out = String::with_capacity(n_clauses * 80);
    for i in 0..n_clauses {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(CLAUSES[(start + i) % CLAUSES.len()]);
    }
    out
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn percentile(samples: &mut [f64], pct: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(f64::total_cmp);
    let rank = ((pct / 100.0) * (samples.len().saturating_sub(1) as f64)).round() as usize;
    samples[rank.min(samples.len() - 1)]
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn macos_swap_used_bytes() -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct XswUsage {
        total: u64,
        avail: u64,
        used: u64,
        pagesize: u32,
        encrypted: u32,
    }
    let mut usage = XswUsage::default();
    let mut size = std::mem::size_of::<XswUsage>();
    // SAFETY: `sysctlbyname` writes `xsw_usage` when returning 0.
    let rc = unsafe {
        libc::sysctlbyname(
            c"vm.swapusage".as_ptr(),
            (&raw mut usage).cast::<libc::c_void>(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { usage.used } else { 0 }
}

#[cfg(not(target_os = "macos"))]
fn macos_swap_used_bytes() -> u64 {
    0
}

fn print_summary_table(report: &BatchBenchReport) {
    eprintln!(
        "\n┌──────────────────────────────────────────────────────────────────────────────────────────┐"
    );
    eprintln!(
        "│ OXIL Continuous Batching · {} · {} · max_batch={} {:>6} │",
        report.model_id,
        report.decode_backend,
        report.max_batch_size,
        if report.shared_prefix {
            "SWARM"
        } else {
            "COLD"
        }
    );
    eprintln!(
        "├──────┬─────────┬────────────┬────────────┬──────────┬──────────┬──────────┬──────────────┤"
    );
    eprintln!(
        "│ Conc │ Wall(s) │ E2E Agg t/s│ Dec Agg t/s│ Stream/s │ TTFT p50 │ ITL p50  │ GPU / Swap   │"
    );
    eprintln!(
        "├──────┼─────────┼────────────┼────────────┼──────────┼──────────┼──────────┼──────────────┤"
    );
    for t in &report.tiers {
        eprintln!(
            "│ {:>4} │ {:>7.2} │ {:>10.1} │ {:>10.1} │ {:>8.1} │ {:>6.0}ms │ {:>6.1}ms │ {:>4.1}G/{:>+5.0}M │",
            t.concurrency,
            t.wall_secs,
            t.e2e_agg_tok_s,
            t.decode_agg_tok_s,
            t.per_stream_tok_s,
            t.ttft_p50_ms,
            t.itl_p50_ms,
            t.gpu_active_gib,
            t.swap_delta_mib
        );
    }
    eprintln!(
        "└──────┴─────────┴────────────┴────────────┴──────────┴──────────┴──────────┴──────────────┘"
    );
}
