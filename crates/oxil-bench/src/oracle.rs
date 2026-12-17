//! Layer-by-layer and logit KL numerical oracle runner for `Qwen4-35B-A3B` (`oxil-bench oracle`).

use std::error::Error;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, TokenId};
use oxil_engine::current_phys_footprint;
use oxil_models::{
    KvQuantMode, LayerTrace, LogitOracleMetrics, Qwen4LoadOptions, Qwen4MoeModel, Qwen4Tokenizer,
    compare_layer_traces, compute_logit_oracle_metrics,
};
use serde::Serialize;

/// Options controlling an `oxil-bench oracle` run.
#[derive(Debug, Clone)]
pub struct OracleOpts {
    /// Model loading options (`ple_backing`, `vision_mode`, row cache).
    pub load: Qwen4LoadOptions,
    /// Target prompt context length in tokens (e.g. `256`, `4096`, `22300`, `64000`).
    pub ctx_len: usize,
    /// Prefill chunk size (`2048` default).
    pub prefill_chunk: usize,
    /// Number of sequential `L=1` decode steps to audit against unfused `libmlx`.
    pub decode_steps: usize,
    /// Live KV cache quantization mode (`Bf16` or `TurboQuant4`).
    pub kv_mode: KvQuantMode,
    /// Capture per-layer `[0..num_layers)` hidden error traces on the first audited decode step.
    pub layer_trace: bool,
    /// Also audit `L=8` batched verify logits against 8 sequential `L=1` reference steps.
    pub compare_l8: bool,
    /// Also compare `TQ4` against `BF16` on the same prompt and decode steps.
    pub compare_bf16: bool,
}

/// Summary report serialized as JSON by `oxil-bench oracle`.
#[derive(Debug, Serialize)]
pub struct OracleReport {
    /// Model load time in seconds.
    pub load_secs: f64,
    /// Resolved PLE backing (`ram` or `mmap`).
    pub ple_backing: &'static str,
    /// Active KV cache mode (`bf16` or `tq4`).
    pub kv_mode: &'static str,
    /// Exact prefilled prompt length in tokens.
    pub prompt_tokens: usize,
    /// Prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Candidate `L=1` decode step latencies in milliseconds.
    pub cand_decode_ms: Vec<f64>,
    /// Per-step logit parity (`candidate L=1` vs `unfused libmlx reference L=1`).
    pub l1_steps: Vec<LogitOracleMetrics>,
    /// Worst forward KL observed across `l1_steps`.
    pub l1_max_kl_fwd: f64,
    /// Worst reverse KL observed across `l1_steps`.
    pub l1_max_kl_rev: f64,
    /// Fraction of `l1_steps` with exact Top-1 greedy match (`0.0..=1.0`).
    pub l1_top1_rate: f64,
    /// Optional per-layer activation traces on step 0 (`--layer-trace`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub layer_traces: Vec<LayerTrace>,
    /// Optional per-position `L=8` verify vs 8x `L=1` reference parity (`--compare-l8`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub l8_positions: Vec<LogitOracleMetrics>,
    /// Optional worst `L=8` forward KL (`--compare-l8`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub l8_max_kl_fwd: Option<f64>,
    /// Optional `TQ4` vs `BF16` prefill last-token KL (`--compare-bf16`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bf16_vs_tq4_kl: Option<f64>,
    /// Live KV cache bytes after prefill + decode.
    pub kv_cache_bytes: u64,
    /// Live QSA indexer cache bytes (ring tail + pooled blocks + Quest bounds).
    pub indexer_cache_bytes: u64,
    /// Resident `phys_footprint` in bytes at report completion.
    pub phys_footprint_bytes: u64,
}

/// Runs the `Qwen4-35B-A3B` numerical parity oracle against unfused `libmlx`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_oracle(model_dir: &Path, opts: &OracleOpts) -> Result<OracleReport, Box<dyn Error>> {
    let backend = MlxBackend::new()?;
    let load_start = Instant::now();
    let model = Qwen4MoeModel::load_with_options(model_dir, opts.load)?;
    let load_secs = load_start.elapsed().as_secs_f64();

    let prompt_ids = build_deterministic_prompt(model_dir, opts.ctx_len, model.config().vocab_size);
    let total_reserve = prompt_ids.len() + opts.decode_steps + 16;

    // 1. Prefill candidate cache and snapshot it cleanly so ref & L=8 share the exact prefix
    // without allocating 3 copies of 64K KV simultaneously!
    let mut cache = model.new_cache_reserved(&backend, opts.kv_mode, total_reserve)?;
    let prefill_start = Instant::now();
    let prefill_logits = prefill_chunked(
        &model,
        &backend,
        &prompt_ids,
        opts.prefill_chunk,
        &mut cache,
    )?;
    let first_tok = TokenId(u32::try_from(backend.argmax_last_token(&prefill_logits)?)?);
    cache.materialize(&backend)?;
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1_000.0;
    backend.clear_cache();

    let prefix_snap = cache.snapshot_hot();

    // 2. Run unfused `libmlx` reference L=1 decode for `decode_steps` (and up to 8 for L=8).
    let ref_count = opts.decode_steps.max(if opts.compare_l8 { 8 } else { 0 });
    let mut ref_tokens = Vec::with_capacity(ref_count);
    let mut ref_logits_list = Vec::with_capacity(ref_count);
    let mut ref_layer0 = Vec::new();
    let mut cur = first_tok;
    for step in 0..ref_count {
        ref_tokens.push(cur);
        let capture = opts.layer_trace && step == 0;
        let (logits, traces) =
            model.forward_decode_reference_one(&backend, cur, &mut cache, capture)?;
        backend.eval(&logits)?;
        for t in &traces {
            backend.eval(t)?;
        }
        let next = TokenId(u32::try_from(backend.argmax_last_token(&logits)?)?);
        ref_logits_list.push(logits);
        if capture {
            ref_layer0 = traces;
        }
        cur = next;
    }

    // 3. Rewind to prefix snapshot and run candidate fast L=1 decode on identical input tokens!
    cache.restore_hot(&prefix_snap);
    let mut l1_steps = Vec::with_capacity(opts.decode_steps);
    let mut cand_decode_ms = Vec::with_capacity(opts.decode_steps);
    let mut layer_traces = Vec::new();
    for step in 0..opts.decode_steps {
        let capture = opts.layer_trace && step == 0;
        let t0 = Instant::now();
        let (cand_logits, cand_layers) =
            model.forward_decode_one_audited(&backend, ref_tokens[step], &mut cache, capture)?;
        backend.eval(&cand_logits)?;
        cand_decode_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
        let m = compute_logit_oracle_metrics(&backend, &cand_logits, &ref_logits_list[step])?;
        l1_steps.push(m);
        if capture {
            layer_traces = compare_layer_traces(&cand_layers, &ref_layer0)?;
        }
    }

    // 4. Optional L=8 batched verify vs 8 sequential L=1 reference steps.
    let mut l8_positions = Vec::new();
    if opts.compare_l8 && ref_tokens.len() >= 8 {
        cache.restore_hot(&prefix_snap);
        let l8_logits =
            model.forward_verify_batch_oracle(&backend, &ref_tokens[..8], &mut cache)?;
        backend.eval(&l8_logits)?;
        let vocab_i32 = i32::try_from(model.config().vocab_size)?;
        for (pos, ref_l) in ref_logits_list.iter().enumerate().take(8usize) {
            let p = i32::try_from(pos)?;
            let row = backend.slice(&l8_logits, &[0, p, 0], &[1, p + 1, vocab_i32])?;
            l8_positions.push(compute_logit_oracle_metrics(&backend, &row, ref_l)?);
        }
    }

    let kv_cache_bytes = cache.kv_nbytes();
    let indexer_cache_bytes = cache.indexer_nbytes();

    // 5. Optional BF16 vs TQ4 prefill KL (drop primary cache first to keep RAM flat!).
    let bf16_vs_tq4_kl = if opts.compare_bf16 && opts.kv_mode == KvQuantMode::TurboQuant4 {
        drop(prefix_snap);
        drop(cache);
        backend.clear_cache();
        let mut bf_cache =
            model.new_cache_reserved(&backend, KvQuantMode::Bf16, prompt_ids.len() + 16)?;
        let bf_logits = prefill_chunked(
            &model,
            &backend,
            &prompt_ids,
            opts.prefill_chunk,
            &mut bf_cache,
        )?;
        let kl = backend.kl_divergence_last_token(&prefill_logits, &bf_logits)?;
        drop(bf_cache);
        backend.clear_cache();
        Some(kl)
    } else {
        None
    };

    let nan_max = |a: f64, b: f64| -> f64 {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.max(b)
        }
    };
    let l1_max_kl_fwd = l1_steps.iter().map(|m| m.kl_fwd).fold(0.0_f64, nan_max);
    let l1_max_kl_rev = l1_steps.iter().map(|m| m.kl_rev).fold(0.0_f64, nan_max);
    let top1_hits = l1_steps.iter().filter(|m| m.top1_match).count();
    let l1_top1_rate = if l1_steps.is_empty() {
        1.0
    } else {
        top1_hits as f64 / l1_steps.len() as f64
    };
    let l8_max_kl_fwd = (!l8_positions.is_empty())
        .then(|| l8_positions.iter().map(|m| m.kl_fwd).fold(0.0_f64, nan_max));

    Ok(OracleReport {
        load_secs,
        ple_backing: opts.load.ple_backing.as_label(),
        kv_mode: match opts.kv_mode {
            KvQuantMode::Bf16 => "bf16",
            KvQuantMode::TurboQuant4 => "tq4",
        },
        prompt_tokens: prompt_ids.len(),
        prefill_ms,
        cand_decode_ms,
        l1_steps,
        l1_max_kl_fwd,
        l1_max_kl_rev,
        l1_top1_rate,
        layer_traces,
        l8_positions,
        l8_max_kl_fwd,
        bf16_vs_tq4_kl,
        kv_cache_bytes,
        indexer_cache_bytes,
        phys_footprint_bytes: current_phys_footprint().as_bytes(),
    })
}

fn prefill_chunked(
    model: &Qwen4MoeModel,
    backend: &MlxBackend,
    prompt_ids: &[TokenId],
    prefill_chunk: usize,
    cache: &mut oxil_models::Qwen4Cache,
) -> Result<oxil_backend::Tensor, Box<dyn Error>> {
    let step = if prefill_chunk == 0 || prefill_chunk >= prompt_ids.len() {
        prompt_ids.len()
    } else {
        prefill_chunk
    };
    let mut offset = 0usize;
    let mut last_logits = None;
    while offset < prompt_ids.len() {
        let end = (offset + step).min(prompt_ids.len());
        let slice = &prompt_ids[offset..end];
        if end == prompt_ids.len() {
            let logits = model.forward(backend, slice, cache)?;
            backend.eval(&logits)?;
            last_logits = Some(logits);
        } else {
            let (hidden, _) = model.forward_hidden(backend, slice, cache, 0)?;
            backend.eval(&hidden)?;
            if end % 4096 < step {
                backend.clear_cache();
            }
        }
        offset = end;
    }
    Ok(last_logits.ok_or("prompt must not be empty")?)
}

fn build_deterministic_prompt(
    model_dir: &Path,
    target_len: usize,
    vocab_size: usize,
) -> Vec<TokenId> {
    let target = target_len.max(16);
    if let Ok(tok) = Qwen4Tokenizer::load(model_dir) {
        let mut text = String::with_capacity(target * 5);
        text.push_str(
            "<|im_start|>system\nYou are a meticulous Rust and systems engineer.<|im_end|>\n<|im_start|>user\nReview the modules below and write the exact invariant check.\n",
        );
        let mut sec = 0usize;
        while text.len() < target * 5 {
            let _ = write!(
                text,
                "### Module {sec}: RingBufferShard_{sec}\n\
                 fn update_slot_{sec}(buf: &mut [u32], idx: usize, key: u64) -> u64 {{\n\
                     let mask = buf.len().saturating_sub(1);\n\
                     let slot = (idx + {sec}) & mask;\n\
                     let prev = u64::from(buf[slot]);\n\
                     buf[slot] = ((key ^ 0x9E37_79B9u64) as u32).wrapping_add({sec});\n\
                     prev.wrapping_mul(31).wrapping_add(u64::from(buf[slot]))\n\
                 }}\n\
                 // Audit note {sec}: latency budget = {} us, checksum = {:08x}\n",
                120 + (sec * 17) % 400,
                sec.wrapping_mul(2_654_435_761) & 0xFFFF_FFFF,
            );
            sec += 1;
        }
        let mut ids = tok.encode_segment(&text, true);
        if ids.len() >= target {
            ids.truncate(target.saturating_sub(6));
            ids.extend(tok.encode_segment("<|im_end|>\n<|im_start|>assistant\n", true));
            ids.truncate(target);
            return ids;
        }
    }
    let bound = u32::try_from(vocab_size.clamp(64, 50_000)).unwrap_or(50_000);
    (0..target)
        .map(|i| {
            let v = u32::try_from(((i as u64).wrapping_mul(2_654_435_761) >> 16) & 0xFFFF_FFFF)
                .unwrap_or(0);
            TokenId(100 + (v % (bound - 100)))
        })
        .collect()
}
