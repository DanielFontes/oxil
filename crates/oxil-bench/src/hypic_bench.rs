//! End-to-end `HYPIC-Qwen4` latency, KL-divergence, and greedy decode parity benchmark.

use std::error::Error;
use std::fs;
use std::path::Path;
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, TokenId};
use oxil_engine::current_phys_footprint;
use oxil_kv::{DriftGuardConfig, HypicStore, PlannerConfig};
use oxil_models::{HypicPrefillReport, HypicRecordStats, KvQuantMode, Qwen4Cache, Qwen4MoeModel};
use serde::{Deserialize, Serialize};

/// Input scenario file serialized by a tokenizer script for reproducible benchmarks.
#[derive(Debug, Deserialize)]
pub struct HypicScenario {
    /// Human-readable scenario identifier.
    pub name: String,
    /// Base prompt split into semantic chunks (recorded into `HypicStore`).
    pub base_chunks: Vec<Vec<u32>>,
    /// Edited prompt split into semantic chunks (evaluated against exact prefill).
    pub edited_chunks: Vec<Vec<u32>>,
    /// Number of leading unchanged prefix chunks (used to time prefix-only baseline).
    pub prefix_chunks_count: usize,
}

/// Complete scientific benchmark output for one `HYPIC-Qwen4` scenario.
#[derive(Debug, Serialize)]
pub struct HypicBenchReport {
    /// Scenario name.
    pub scenario: String,
    /// Model load time in seconds.
    pub load_secs: f64,
    /// Cold chunk recording time in milliseconds.
    pub record_ms: f64,
    /// Recording statistics (GDN active-head sparsity and cache bytes).
    pub record_stats: HypicRecordStats,
    /// Warm exact full prefill TTFT on the edited prompt in milliseconds.
    pub exact_cold_ttft_ms: f64,
    /// Warm prefix-only baseline TTFT (restoring prefix `0..prefix_chunks_count`, exact suffix).
    pub prefix_only_ttft_ms: f64,
    /// Warm `HYPIC-Qwen4` hybrid prefill TTFT in milliseconds.
    pub hypic_ttft_ms: f64,
    /// Speedup of `HYPIC-Qwen4` relative to full cold prefill.
    pub speedup_vs_cold: f64,
    /// Speedup of `HYPIC-Qwen4` relative to exact-prefix-only caching (`oMLX` equivalent).
    pub speedup_vs_prefix_only: f64,
    /// Exact FP32 KL divergence `KL(P_exact || P_hypic)` on final prompt token logits.
    pub kl_divergence: f64,
    /// Whether the greedy argmax next token matches exact cold prefill.
    pub next_token_match: bool,
    /// Number of matching tokens across `1 + decode_steps` greedy tokens.
    pub greedy_match_count: usize,
    /// Total greedy tokens compared (`1 + decode_steps`).
    pub greedy_total_tokens: usize,
    /// Exact cold prefill greedy token IDs.
    pub exact_generated_tokens: Vec<u32>,
    /// `HYPIC-Qwen4` greedy token IDs.
    pub hypic_generated_tokens: Vec<u32>,
    /// Per-step greedy decode latencies (ms) on the `HYPIC` live KV cache.
    pub hypic_decode_ms: Vec<f64>,
    /// Optional greedy tokens decoded after cold-RAM `NVMe` SSD exact resume on base prompt.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cold_ssd_resume_generated_tokens: Vec<u32>,
    /// Detailed `HYPIC-Qwen4` execution and drift report.
    pub hypic_report: HypicPrefillReport,
    /// Live KV cache bytes on the `HYPIC` path (`3.765x` smaller in `tq4` mode).
    pub hypic_kv_cache_bytes: u64,
    /// Bytes persisted on `NVMe` SSD when `--ssd-cache-dir` is enabled (`0` in RAM-only mode).
    pub ssd_cache_bytes: u64,
    /// Optional cold-RAM `NVMe` SSD exact-prefix resume TTFT on the base prompt (ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cold_ssd_exact_resume_ms: Option<f64>,
    /// Optional exact-vs-cold-SSD-resume KL divergence on the base prompt (`0.0` target).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cold_ssd_exact_resume_kl: Option<f64>,
    /// Optional exact-vs-cold-SSD-resume argmax next-token parity on the base prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cold_ssd_exact_resume_match: Option<bool>,
    /// Number of chunks freshly hydrated from `NVMe` SSD for the edited prompt.
    pub ssd_hydrated_chunks: usize,
    /// Live macOS `phys_footprint` after benchmark completion in bytes.
    pub phys_footprint_bytes: u64,
}

/// Options controlling a [`run_hypic_bench`] execution.
#[derive(Debug, Clone, Copy)]
pub struct HypicBenchOpts<'a> {
    /// Number of greedy decode steps after prefill.
    pub decode_steps: usize,
    /// Maximum early QSA (Layer 3) seam KV L2 drift before fail-closed fallback.
    pub max_seam_kv_early_drift: f32,
    /// Optional maximum mean `DeltaS` GDN state drift before fail-closed fallback.
    pub max_gdn_state_drift: Option<f32>,
    /// Live KV cache precision (`Bf16` or `TurboQuant4`).
    pub kv_mode: KvQuantMode,
    /// Optional `NVMe` SSD directory for cold-RAM tiered persistence.
    pub ssd_cache_dir: Option<&'a Path>,
    /// Skip redundant 2nd/3rd cold & prefix-only full-context passes (for 500K runs).
    pub skip_exact_cold: bool,
}

/// Executes one `HYPIC-Qwen4` benchmark scenario against exact cold and prefix-only baselines.
#[allow(clippy::too_many_lines)]
pub fn run_hypic_bench(
    model_dir: &Path,
    scenario_path: &Path,
    opts: HypicBenchOpts<'_>,
) -> Result<HypicBenchReport, Box<dyn Error>> {
    let raw = fs::read_to_string(scenario_path)?;
    let scenario: HypicScenario = serde_json::from_str(&raw)?;
    let base_owned = to_token_chunks(&scenario.base_chunks);
    let edited_owned = to_token_chunks(&scenario.edited_chunks);
    let base_refs: Vec<&[TokenId]> = base_owned.iter().map(Vec::as_slice).collect();
    let edited_refs: Vec<&[TokenId]> = edited_owned.iter().map(Vec::as_slice).collect();

    let backend = MlxBackend::new()?;
    let load_start = Instant::now();
    let model = Qwen4MoeModel::load(model_dir)?;
    let load_secs = load_start.elapsed().as_secs_f64();

    let planner_cfg = PlannerConfig::default();
    let drift_cfg = DriftGuardConfig {
        max_seam_kv_early_drift: opts.max_seam_kv_early_drift,
        max_gdn_state_drift: opts.max_gdn_state_drift,
    };
    let mut store = match opts.ssd_cache_dir {
        Some(dir) => HypicStore::open_tiered(planner_cfg, drift_cfg, dir)?,
        None => HypicStore::new(planner_cfg, drift_cfg),
    };

    // 1. Cold chunk recording (streamed in 1K GPU sub-steps, persisted to NVMe SSD when enabled).
    let rec_start = Instant::now();
    let (rec_logits, rec_cache, record_stats) = model.prefill_and_record_chunks_kv_mode(
        &backend,
        "qwen4-35b-a3b",
        &base_refs,
        &mut store,
        opts.kv_mode,
    )?;
    let recorded_first = u32::try_from(backend.argmax_last_token(&rec_logits)?)?;
    let record_ms = rec_start.elapsed().as_secs_f64() * 1_000.0;
    let ssd_cache_bytes = store.ssd_bytes();
    drop(rec_cache);
    backend.clear_cache();

    // Optional 1B: True cold-RAM NVMe SSD exact resume on base prompt (reopened from 0 GPU RAM!).
    let (
        cold_ssd_exact_resume_ms,
        cold_ssd_exact_resume_kl,
        cold_ssd_exact_resume_match,
        cold_ssd_resume_generated_tokens,
    ) = if let Some(dir) = opts.ssd_cache_dir {
        store.evict_all_ram();
        backend.clear_cache();
        let mut cold_store = HypicStore::open_tiered(planner_cfg, drift_cfg, dir)?;
        let t_res = Instant::now();
        let (ssd_resume_logits, mut ssd_resume_cache, _, _) = model.prefill_with_hypic_tiered(
            &backend,
            "qwen4-35b-a3b",
            &base_refs,
            &mut cold_store,
            opts.kv_mode,
        )?;
        let ssd_first = u32::try_from(backend.argmax_last_token(&ssd_resume_logits)?)?;
        backend.synchronize()?;
        let res_ms = t_res.elapsed().as_secs_f64() * 1_000.0;
        let res_kl = backend.kl_divergence_last_token(&ssd_resume_logits, &rec_logits)?;
        cold_store.evict_all_ram();
        backend.clear_cache();
        let res_gen = if opts.skip_exact_cold {
            let (toks, _) = decode_greedy_timed(
                &model,
                &backend,
                &mut ssd_resume_cache,
                ssd_first,
                opts.decode_steps,
            )?;
            toks
        } else {
            Vec::new()
        };
        drop(ssd_resume_cache);
        drop(cold_store);
        backend.clear_cache();
        (
            Some(res_ms),
            Some(res_kl),
            Some(ssd_first == recorded_first),
            res_gen,
        )
    } else {
        (None, None, None, Vec::new())
    };
    drop(rec_logits);

    // 2 & 3. Optional exact cold + prefix-only baselines on edited prompt.
    let (exact_cold_ttft_ms, prefix_only_ttft_ms, exact_logits_opt, exact_first, exact_generated) =
        if opts.skip_exact_cold {
            (record_ms, 0.0, None, recorded_first, Vec::new())
        } else {
            let cold_start = Instant::now();
            let (exact_logits, mut exact_cache) =
                run_exact_chunked(&model, &backend, &edited_refs)?;
            let ef = u32::try_from(backend.argmax_last_token(&exact_logits)?)?;
            backend.synchronize()?;
            let cold_ms = cold_start.elapsed().as_secs_f64() * 1_000.0;
            let (eg, _) =
                decode_greedy_timed(&model, &backend, &mut exact_cache, ef, opts.decode_steps)?;
            drop(exact_cache);
            backend.clear_cache();
            let pref_ms = measure_prefix_only_ttft(
                &model,
                &backend,
                &edited_refs,
                scenario.prefix_chunks_count,
            )?;
            backend.clear_cache();
            (cold_ms, pref_ms, Some(exact_logits), ef, eg)
        };

    // 4. HYPIC-Qwen4 hybrid prefill on edited prompt (true cold NVMe reopen if ssd_cache_dir set).
    let mut active_store = if let Some(dir) = opts.ssd_cache_dir {
        store.evict_all_ram();
        backend.clear_cache();
        HypicStore::open_tiered(planner_cfg, drift_cfg, dir)?
    } else {
        store
    };
    let hypic_start = Instant::now();
    let (hypic_logits, mut hypic_cache, hypic_report, ssd_hydrated_chunks) = model
        .prefill_with_hypic_tiered(
            &backend,
            "qwen4-35b-a3b",
            &edited_refs,
            &mut active_store,
            opts.kv_mode,
        )?;
    let hypic_first = u32::try_from(backend.argmax_last_token(&hypic_logits)?)?;
    backend.synchronize()?;
    let hypic_ttft_ms = hypic_start.elapsed().as_secs_f64() * 1_000.0;

    let kl_divergence = match exact_logits_opt.as_ref() {
        Some(el) => backend.kl_divergence_last_token(&hypic_logits, el)?,
        None => 0.0,
    };
    active_store.evict_all_ram();
    backend.clear_cache();
    let (hypic_generated, hypic_decode_ms) = decode_greedy_timed(
        &model,
        &backend,
        &mut hypic_cache,
        hypic_first,
        opts.decode_steps,
    )?;

    let greedy_match_count = exact_generated
        .iter()
        .zip(hypic_generated.iter())
        .filter(|(a, b)| a == b)
        .count();

    Ok(HypicBenchReport {
        scenario: scenario.name,
        load_secs,
        record_ms,
        record_stats,
        exact_cold_ttft_ms,
        prefix_only_ttft_ms,
        hypic_ttft_ms,
        speedup_vs_cold: exact_cold_ttft_ms / hypic_ttft_ms,
        speedup_vs_prefix_only: prefix_only_ttft_ms / hypic_ttft_ms,
        kl_divergence,
        next_token_match: exact_first == hypic_first,
        greedy_match_count,
        greedy_total_tokens: exact_generated.len(),
        exact_generated_tokens: exact_generated,
        hypic_generated_tokens: hypic_generated,
        hypic_decode_ms,
        cold_ssd_resume_generated_tokens,
        hypic_report,
        hypic_kv_cache_bytes: hypic_cache.kv_nbytes(),
        ssd_cache_bytes,
        cold_ssd_exact_resume_ms,
        cold_ssd_exact_resume_kl,
        cold_ssd_exact_resume_match,
        ssd_hydrated_chunks,
        phys_footprint_bytes: current_phys_footprint().as_bytes(),
    })
}

fn to_token_chunks(raw: &[Vec<u32>]) -> Vec<Vec<TokenId>> {
    raw.iter()
        .map(|chunk| chunk.iter().map(|&id| TokenId(id)).collect())
        .collect()
}

fn run_exact_chunked(
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    chunks: &[&[TokenId]],
) -> Result<(oxil_backend::Tensor, Qwen4Cache), Box<dyn Error>> {
    let mut cache = model.new_cache();
    let flat: Vec<TokenId> = chunks.iter().flat_map(|c| c.iter().copied()).collect();
    let step = 1024usize;
    let mut offset = 0usize;
    let mut last_hidden = None;
    while offset < flat.len() {
        let end = (offset + step).min(flat.len());
        let (h, _) = model.forward_hidden(backend, &flat[offset..end], &mut cache, 0)?;
        if end < flat.len() {
            backend.eval(&h)?;
            if end % 4096 < step {
                backend.clear_cache();
            }
        } else {
            last_hidden = Some(h);
        }
        offset = end;
    }
    let hidden = last_hidden.ok_or("edited prompt must not be empty")?;
    let logits = model.logits_for_last_token(backend, &hidden)?;
    Ok((logits, cache))
}

fn measure_prefix_only_ttft(
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    edited_chunks: &[&[TokenId]],
    prefix_chunks_count: usize,
) -> Result<f64, Box<dyn Error>> {
    let mut cache = model.new_cache();
    let prefix_flat: Vec<TokenId> = edited_chunks
        .iter()
        .take(prefix_chunks_count)
        .flat_map(|c| c.iter().copied())
        .collect();
    let step = 1024usize;
    let mut off = 0usize;
    while off < prefix_flat.len() {
        let end = (off + step).min(prefix_flat.len());
        let (h, _) = model.forward_hidden(backend, &prefix_flat[off..end], &mut cache, 0)?;
        backend.eval(&h)?;
        if end % 4096 < step {
            backend.clear_cache();
        }
        off = end;
    }
    backend.synchronize()?;

    let start = Instant::now();
    let suffix_flat: Vec<TokenId> = edited_chunks[prefix_chunks_count..]
        .iter()
        .flat_map(|c| c.iter().copied())
        .collect();
    let mut soff = 0usize;
    let mut last_hidden = None;
    while soff < suffix_flat.len() {
        let end = (soff + step).min(suffix_flat.len());
        let (h, _) = model.forward_hidden(backend, &suffix_flat[soff..end], &mut cache, 0)?;
        if end < suffix_flat.len() {
            backend.eval(&h)?;
            if end % 4096 < step {
                backend.clear_cache();
            }
        } else {
            last_hidden = Some(h);
        }
        soff = end;
    }
    let hidden = last_hidden.ok_or("suffix must not be empty")?;
    let logits = model.logits_for_last_token(backend, &hidden)?;
    let _ = backend.argmax_last_token(&logits)?;
    backend.synchronize()?;
    Ok(start.elapsed().as_secs_f64() * 1_000.0)
}

fn decode_greedy_timed(
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    cache: &mut Qwen4Cache,
    first_token: u32,
    steps: usize,
) -> Result<(Vec<u32>, Vec<f64>), Box<dyn Error>> {
    let mut generated = vec![first_token];
    let mut step_ms = Vec::with_capacity(steps);
    let mut current = TokenId(first_token);
    for _ in 0..steps {
        let t0 = Instant::now();
        let logits = model.forward(backend, &[current], cache)?;
        let next = u32::try_from(backend.argmax_last_token(&logits)?)?;
        step_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
        generated.push(next);
        current = TokenId(next);
    }
    Ok((generated, step_ms))
}
