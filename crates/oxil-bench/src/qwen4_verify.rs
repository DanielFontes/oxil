//! End-to-end `Qwen4-35B-A3B` prefill and greedy decode verification runner.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};
use oxil_engine::current_phys_footprint;
use oxil_models::{DFlashTapMode, KvQuantMode, MtpDecodeStats, Qwen4LoadOptions, Qwen4MoeModel};
use serde::Serialize;

use crate::dflash_compare::{run_dflash_compare, run_mtp_compare};

/// JSON output emitted by `oxil-bench qwen4` for numerical comparison against MLX Python.
#[derive(Debug, Serialize)]
pub struct Qwen4VerifyReport {
    /// Model load time in seconds.
    pub load_secs: f64,
    /// Prefill latency in milliseconds for the input prompt tokens.
    pub prefill_ms: f64,
    /// Per-step decode latencies in milliseconds.
    pub decode_ms: Vec<f64>,
    /// Generated greedy token IDs (prefill next token + decoded tokens).
    pub generated_token_ids: Vec<u32>,
    /// First 16 logits of the final prompt position for exact oracle comparison.
    pub first_16_logits: Vec<f32>,
    /// Optional activation probes (embed[0,0,:4], then after layer 0..3 [0,-1,:4]).
    pub layer_probes: Vec<Vec<f32>>,
    /// Total live KV cache bytes across all 10 QSA attention layers.
    pub kv_cache_bytes: u64,
    /// Total live QSA indexer cache bytes (ring tail + pooled blocks + Quest bounds).
    pub indexer_cache_bytes: u64,
    /// Peak `phys_footprint` observed after generation in bytes.
    pub phys_footprint_bytes: u64,
    /// Optional standalone KL(`P_bf16 || P_tq4`) when `--compare-bf16` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_bf16_kl: Option<f64>,
    /// Optional matching greedy token count vs BF16 when `--compare-bf16` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_bf16_match: Option<usize>,
    /// Optional KL(`P_exact_qsa || P_quest_qsa`) when `--compare-exact-qsa` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_exact_qsa_kl: Option<f64>,
    /// Optional matching greedy token count vs exact 1-stage QSA when `--compare-exact-qsa` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_exact_qsa_match: Option<usize>,
    /// Per-layer `[k=256, k=64, k=32]` top-512 block recall on the final decode token.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub quest_recall_probes: Vec<[f32; 3]>,
    /// Optional `Lightning MTP` lossless speculative decode statistics (`--mtp-draft-k > 0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_stats: Option<MtpDecodeStats>,
    /// Exact token-for-token match count between `Lightning MTP` and baseline greedy decode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_exact_match_count: Option<usize>,
    /// Decode speedup of `Lightning MTP` relative to standard 1-token greedy decode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_speedup: Option<f64>,
    /// Optional `Lightning MTP` generated token IDs for exact parity verification.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mtp_generated_token_ids: Vec<u32>,
    /// Optional `DFlash2` (`L = 8`) lossless speculative decode statistics (`--dflash-dir`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dflash_stats: Option<MtpDecodeStats>,
    /// Exact token-for-token match count between `DFlash2` and baseline greedy decode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dflash_exact_match_count: Option<usize>,
    /// Decode speedup of `DFlash2` relative to baseline 1-token greedy decode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dflash_speedup: Option<f64>,
    /// Live `DFlashKvRing` memory footprint in bytes at the end of decode.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dflash_kv_ring_bytes: Option<u64>,
    /// Optional `DFlash2` generated token IDs for exact parity verification.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub dflash_generated_token_ids: Vec<u32>,
}

/// Options controlling a [`run_qwen4_verify`] run.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct Qwen4VerifyOpts {
    /// Prefill chunk size (`0` = single pass).
    pub prefill_chunk: usize,
    /// Number of greedy decode steps after prefill.
    pub decode_steps: usize,
    /// Live KV precision (`Bf16` or `TurboQuant4`).
    pub kv_mode: KvQuantMode,
    /// Run one untimed warmup pass first.
    pub warmup: bool,
    /// Compare against a BF16 pass on the same loaded model.
    pub compare_bf16: bool,
    /// Optional override for Quest `page_topk` (`Some(0)` = force exact 1-stage).
    pub qsa_quest_pages: Option<usize>,
    /// Compare against a forced 1-stage exact QSA pass on the same loaded model.
    pub compare_exact_qsa: bool,
    /// `Lightning MTP` draft depth (`0` = disabled, `1..=4`).
    pub mtp_draft_k: usize,
    /// Optional `DFlash2` draft checkpoint directory (`RadixArk/Qwen4-35B-A3B-Dflash2`).
    pub dflash_dir: Option<PathBuf>,
    /// Quantize `DFlash2` 2D linear weights to affine Q8 at load time (`500 MB -> 250 MB`).
    pub dflash_q8: bool,
    /// Target HC layer tap reduction mode (`layer_output_mean` or `post_next_hc_mix`).
    pub dflash_tap: DFlashTapMode,
    /// Model loading options (`ple_backing`, `vision_mode`, row cache).
    pub load: Qwen4LoadOptions,
}

/// Loads `Qwen4MoeModel`, executes optional warmup + prefill + `steps` greedy decode steps.
#[allow(clippy::too_many_lines)]
pub fn run_qwen4_verify(
    model_dir: &Path,
    prompt_tokens: &[u32],
    opts: &Qwen4VerifyOpts,
) -> Result<Qwen4VerifyReport, Box<dyn Error>> {
    let backend = MlxBackend::new()?;
    let load_start = Instant::now();
    let model = Qwen4MoeModel::load_with_options(model_dir, opts.load)?;
    let load_secs = load_start.elapsed().as_secs_f64();
    let prompt_ids: Vec<TokenId> = prompt_tokens.iter().map(|&id| TokenId(id)).collect();

    if opts.warmup {
        let _ = run_pass(
            &model,
            &backend,
            &prompt_ids,
            opts.prefill_chunk,
            3,
            opts.kv_mode,
            opts.qsa_quest_pages,
            false,
        )?;
        backend.clear_cache();
    }

    let bf16_ref = if opts.compare_bf16 {
        let r = run_pass(
            &model,
            &backend,
            &prompt_ids,
            opts.prefill_chunk,
            opts.decode_steps,
            KvQuantMode::Bf16,
            opts.qsa_quest_pages,
            false,
        )?;
        backend.clear_cache();
        Some(r)
    } else {
        None
    };

    let exact_qsa_ref = if opts.compare_exact_qsa {
        let r = run_pass(
            &model,
            &backend,
            &prompt_ids,
            opts.prefill_chunk,
            opts.decode_steps,
            opts.kv_mode,
            Some(0),
            false,
        )?;
        backend.clear_cache();
        Some(r)
    } else {
        None
    };

    let main = run_pass(
        &model,
        &backend,
        &prompt_ids,
        opts.prefill_chunk,
        opts.decode_steps,
        opts.kv_mode,
        opts.qsa_quest_pages,
        opts.compare_exact_qsa,
    )?;

    let (compare_bf16_kl, compare_bf16_match) = compare_passes(&backend, &main, bf16_ref.as_ref())?;
    let (compare_exact_qsa_kl, compare_exact_qsa_match) =
        compare_passes(&backend, &main, exact_qsa_ref.as_ref())?;

    let (mtp_stats, mtp_exact_match_count, mtp_speedup, mtp_generated_token_ids) =
        if opts.mtp_draft_k > 0 {
            run_mtp_compare(
                model_dir,
                &model,
                &backend,
                &prompt_ids,
                &main.generated_token_ids,
                &main.decode_ms,
                opts.prefill_chunk,
                opts.decode_steps,
                opts.kv_mode,
                opts.qsa_quest_pages,
                opts.mtp_draft_k,
                opts.warmup,
            )?
        } else {
            (None, None, None, Vec::new())
        };

    let dflash_out = opts
        .dflash_dir
        .as_deref()
        .map(|dir| {
            run_dflash_compare(
                dir,
                opts.dflash_q8,
                opts.dflash_tap,
                &model,
                &backend,
                &prompt_ids,
                &main.generated_token_ids,
                &main.decode_ms,
                opts.prefill_chunk,
                opts.decode_steps,
                opts.kv_mode,
                opts.qsa_quest_pages,
                opts.warmup,
            )
        })
        .transpose()?;

    Ok(Qwen4VerifyReport {
        load_secs,
        prefill_ms: main.prefill_ms,
        decode_ms: main.decode_ms,
        generated_token_ids: main.generated_token_ids,
        first_16_logits: main.first_16_logits,
        layer_probes: main.layer_probes,
        kv_cache_bytes: main.kv_cache_bytes,
        indexer_cache_bytes: main.indexer_cache_bytes,
        phys_footprint_bytes: current_phys_footprint().as_bytes(),
        compare_bf16_kl,
        compare_bf16_match,
        compare_exact_qsa_kl,
        compare_exact_qsa_match,
        quest_recall_probes: main.quest_recall_probes,
        mtp_stats,
        mtp_exact_match_count,
        mtp_speedup,
        mtp_generated_token_ids,
        dflash_stats: dflash_out.as_ref().map(|d| d.stats.clone()),
        dflash_exact_match_count: dflash_out.as_ref().map(|d| d.exact_match_count),
        dflash_speedup: dflash_out.as_ref().map(|d| d.speedup),
        dflash_kv_ring_bytes: dflash_out.as_ref().map(|d| d.kv_ring_bytes),
        dflash_generated_token_ids: dflash_out.map_or_else(Vec::new, |d| d.generated_token_ids),
    })
}

fn compare_passes(
    backend: &MlxBackend,
    main: &PassResult,
    ref_opt: Option<&PassResult>,
) -> Result<(Option<f64>, Option<usize>), Box<dyn Error>> {
    let Some(ref_run) = ref_opt else {
        return Ok((None, None));
    };
    let kl = backend.kl_divergence_last_token(&main.prefill_logits, &ref_run.prefill_logits)?;
    let matches = main
        .generated_token_ids
        .iter()
        .zip(ref_run.generated_token_ids.iter())
        .filter(|(a, b)| a == b)
        .count();
    Ok((Some(kl), Some(matches)))
}

struct PassResult {
    prefill_ms: f64,
    decode_ms: Vec<f64>,
    generated_token_ids: Vec<u32>,
    first_16_logits: Vec<f32>,
    layer_probes: Vec<Vec<f32>>,
    kv_cache_bytes: u64,
    indexer_cache_bytes: u64,
    quest_recall_probes: Vec<[f32; 3]>,
    prefill_logits: Tensor,
}

#[allow(clippy::too_many_arguments)]
fn run_pass(
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    prompt_ids: &[TokenId],
    prefill_chunk: usize,
    decode_steps: usize,
    kv_mode: KvQuantMode,
    qsa_quest_pages: Option<usize>,
    probe_recall_on_last_step: bool,
) -> Result<PassResult, Box<dyn Error>> {
    let mut cache = model.new_cache_reserved(backend, kv_mode, prompt_ids.len() + decode_steps)?;
    cache.configure_quest_audit(qsa_quest_pages, false);
    let prefill_start = Instant::now();
    let step = if prefill_chunk == 0 || prefill_chunk >= prompt_ids.len() {
        prompt_ids.len()
    } else {
        prefill_chunk
    };
    let mut prefill_logits = None;
    let mut layer_probes = Vec::new();
    let mut offset = 0usize;
    while offset < prompt_ids.len() {
        let end = (offset + step).min(prompt_ids.len());
        let is_last = end == prompt_ids.len();
        let slice = &prompt_ids[offset..end];
        if is_last && offset == 0 {
            let (logits, probes) = model.forward_with_probes(backend, slice, &mut cache, 4)?;
            prefill_logits = Some(logits);
            layer_probes = probes;
        } else if is_last {
            let logits = model.forward(backend, slice, &mut cache)?;
            backend.eval(&logits)?;
            prefill_logits = Some(logits);
        } else {
            let (hidden, _) = model.forward_hidden(backend, slice, &mut cache, 0)?;
            backend.eval(&hidden)?;
            // Release transient prefill allocator buffers every 4K tokens to avoid 64 GB swap pressure.
            if end % 4096 < step {
                backend.clear_cache();
            }
        }
        offset = end;
    }
    let prefill_logits = prefill_logits.ok_or("prompt must not be empty")?;
    let first_next = backend.argmax_last_token(&prefill_logits)?;
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1_000.0;

    let shape = prefill_logits.shape();
    let seq_len = i32::try_from(shape.get(1).copied().unwrap_or(1))?;
    let head_slice = backend.slice(&prefill_logits, &[0, seq_len - 1, 0], &[1, seq_len, 16])?;
    let first_16_logits = head_slice.to_vec_f32()?;
    if prompt_ids.len() >= 2048 {
        backend.clear_cache();
    }

    let mut generated = vec![u32::try_from(first_next)?];
    let mut decode_ms = Vec::with_capacity(decode_steps);
    let mut current = TokenId(u32::try_from(first_next)?);

    for step_idx in 0..decode_steps {
        if probe_recall_on_last_step && step_idx + 1 == decode_steps {
            cache.configure_quest_audit(qsa_quest_pages, true);
        }
        let step_start = Instant::now();
        let logits = model.forward(backend, &[current], &mut cache)?;
        let next_id = backend.argmax_last_token(&logits)?;
        decode_ms.push(step_start.elapsed().as_secs_f64() * 1_000.0);
        let next_u32 = u32::try_from(next_id)?;
        generated.push(next_u32);
        current = TokenId(next_u32);
    }

    Ok(PassResult {
        prefill_ms,
        decode_ms,
        generated_token_ids: generated,
        first_16_logits,
        layer_probes,
        kv_cache_bytes: cache.kv_nbytes(),
        indexer_cache_bytes: cache.indexer_nbytes(),
        quest_recall_probes: cache.quest_recall_probes(),
        prefill_logits,
    })
}
