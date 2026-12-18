//! Unit and Metal GPU tests for continuous batching admission, 3-tier heterogeneous batch
//! sampling, grammar Phase A/B zero-rollback handoff, and PRNG promotion/demotion continuity.

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use oxil_backend::{ComputeBackend, MlxBackend, TensorShape, TokenId};
use oxil_models::{KvQuantMode, Qwen4Tokenizer, ReasoningEffort};
use serde_json::json;

use crate::grammar::{ConstrainedDecoder, ThinkStep};
use crate::grammar_types::StructuredOutputConstraint;
use crate::memory::{default_max_batch_size, est_stream_cache_bytes};
use crate::sampler::{BatchPrunePlan, SamplingParams, TokenSampler};

static BATCH_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
type TestResult = Result<(), Box<dyn Error>>;

fn encode_b64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = usize::from(chunk[0]);
        let b1 = usize::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = usize::from(chunk.get(2).copied().unwrap_or(0));
        out.push(TABLE[b0 >> 2] as char);
        out.push(TABLE[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((b1 & 0x0F) << 2) | (b2 >> 6)] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[b2 & 0x3F] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn build_batch_test_tokenizer() -> Result<(Qwen4Tokenizer, PathBuf), Box<dyn Error>> {
    let id = BATCH_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("oxil_batch_test_tok_{}_{}", std::process::id(), id));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;

    let mut lines = String::new();
    for b in 0u8..=255u8 {
        let _ = writeln!(lines, "{} {}", encode_b64(&[b]), b);
    }
    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];
    let mut added = Vec::new();
    for (i, tok) in specials.iter().enumerate() {
        added.push(json!({"id": 256 + i, "content": tok, "special": true}));
    }
    fs::write(dir.join("tiktoken.model"), lines)?;
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_string(&json!({
            "added_tokens_decoder": added
                .iter()
                .map(|v| (v["id"].to_string(), v.clone()))
                .collect::<serde_json::Map<String, serde_json::Value>>()
        }))?,
    )?;
    let tok = Qwen4Tokenizer::load(&dir)?;
    Ok((tok, dir))
}

#[test]
fn default_batch_limits_and_ram_estimates_scale_across_mac_tiers() {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    assert_eq!(default_max_batch_size(24 * GIB), 4);
    assert_eq!(default_max_batch_size(32 * GIB), 8);
    assert_eq!(default_max_batch_size(48 * GIB), 12);
    assert_eq!(default_max_batch_size(64 * GIB), 16);
    assert_eq!(default_max_batch_size(128 * GIB), 24);
    assert_eq!(default_max_batch_size(512 * GIB), 32);
    assert_eq!(default_max_batch_size(0), 16);

    let tq4_short = est_stream_cache_bytes(128, 256, KvQuantMode::TurboQuant4);
    let bf16_short = est_stream_cache_bytes(128, 256, KvQuantMode::Bf16);
    assert!((72 * MIB..80 * MIB).contains(&tq4_short));
    assert!(bf16_short > tq4_short);
    // Long output cap: `max_tokens = 131072` should NOT inflate admission estimate beyond 1024 headroom.
    assert_eq!(
        est_stream_cache_bytes(4096, 131_072, KvQuantMode::TurboQuant4),
        est_stream_cache_bytes(4096, 1_024, KvQuantMode::TurboQuant4)
    );
}

#[test]
fn sampler_prng_state_roundtrip_matches_continuous_stream_exact() {
    let params = SamplingParams {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 4,
        seed: Some(42_4242),
        presence_penalty: 0.0,
        stop_sequences: Vec::new(),
    };
    let logits = [2.1_f32, 1.9, 1.7, 1.4, 0.2, -5.0];
    let mut ref_sampler = TokenSampler::new(params.clone());
    let mut handoff_a = TokenSampler::new(params.clone());
    for _ in 0..8 {
        assert_eq!(
            ref_sampler.sample_from_slice(&logits),
            handoff_a.sample_from_slice(&logits)
        );
    }
    let saved_state = handoff_a.rng_state();
    // Simulate promotion/demotion transfer into a fresh sampler restored from `saved_state`.
    let mut handoff_b = TokenSampler::new(SamplingParams {
        seed: Some(saved_state),
        ..params
    });
    assert_eq!(handoff_b.rng_state(), saved_state);
    handoff_b.set_rng_state(saved_state);
    for _ in 0..16 {
        assert_eq!(
            ref_sampler.sample_from_slice(&logits),
            handoff_b.sample_from_slice(&logits)
        );
    }
}

#[test]
fn heterogeneous_batch_per_row_pruning_and_constrained_grammar_match_exact() -> TestResult {
    let backend = MlxBackend::new()?;
    let (tok, tmp_dir) = build_batch_test_tokenizer()?;
    let vocab = tok.vocab_size();

    // Row 0: fast greedy (skipped on GPU pruner).
    // Row 1: stochastic top_k=3 (GPU pruned).
    // Row 2: negative presence penalty (FullRowFallback, skipped on GPU pruner).
    // Row 3: Phase B JSON Object grammar (`{` must be selected even if `X` has higher raw logit).
    let mut data = vec![-20.0_f32; 4 * vocab];
    data[usize::from(b'A')] = 9.0;
    data[vocab + usize::from(b'B')] = 8.0;
    data[vocab + usize::from(b'C')] = 7.9;
    data[vocab + usize::from(b'D')] = 7.8;
    data[2 * vocab + usize::from(b'E')] = 4.0;
    data[2 * vocab + usize::from(b'F')] = 3.5;
    // Row 3: `'X'` is highest invalid token; `'{'` is highest valid JSON Object start.
    data[3 * vocab + usize::from(b'X')] = 12.0;
    data[3 * vocab + usize::from(b'{')] = 9.5;

    let logits =
        backend.cast_bf16(&backend.tensor_from_f32(&data, &TensorShape::new(vec![4, vocab]))?)?;

    let s0 = TokenSampler::new(SamplingParams::default());
    let mut s1 = TokenSampler::new(SamplingParams {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 3,
        seed: Some(99),
        presence_penalty: 0.0,
        stop_sequences: Vec::new(),
    });
    let mut s2 = TokenSampler::new(SamplingParams {
        temperature: 0.0,
        presence_penalty: -2.0,
        ..SamplingParams::default()
    });
    s2.record_external_token(TokenId(u32::from(b'F'))); // boosted to 3.5 - (-2.0) = 5.5 > 4.0!
    let mut s3 = TokenSampler::new(SamplingParams::default());
    let dec3 = ConstrainedDecoder::new(
        &tok,
        &StructuredOutputConstraint::JsonObject,
        ReasoningEffort::Off,
    )?;

    assert!(matches!(
        s0.batch_prune_plan(),
        BatchPrunePlan::UseGpuArgmax
    ));
    let BatchPrunePlan::GpuPrune {
        cutoff: c1,
        top_k: k1,
    } = s1.batch_prune_plan()
    else {
        return Err("expected GpuPrune for sampled row 1".into());
    };
    assert!(matches!(
        s2.batch_prune_plan(),
        BatchPrunePlan::FullRowFallback
    ));
    let BatchPrunePlan::GpuPrune {
        cutoff: c3,
        top_k: k3,
    } = dec3.batch_prune_plan(&s3, vocab)
    else {
        return Err("expected GpuPrune for constrained row 3".into());
    };

    let pruned =
        backend.logits_tail_pruned_per_row(&logits, &[-1.0, c1, -1.0, c3], &[0, k1, 0, k3])?;
    assert_eq!(pruned.len(), 4);
    assert_eq!(pruned[0], Some(vec![]));
    assert_eq!(pruned[2], Some(vec![]));

    let r1 = pruned[1].clone().ok_or("row 1 should not overflow")?;
    let t1 = s1
        .sample_from_pruned_row_opt_record(r1, true)
        .ok_or("row 1 pruned sample failed")?;
    assert!([u32::from(b'B'), u32::from(b'C'), u32::from(b'D')].contains(&t1.0));

    let t2 = s2.sample_from_slice(&data[2 * vocab..3 * vocab]);
    assert_eq!(t2, TokenId(u32::from(b'F')));

    let r3 = pruned[3].as_ref().ok_or("row 3 should not overflow")?;
    let t3 = dec3
        .try_sample_from_pruned_row(r3, c3, k3, &mut s3, &tok)
        .ok_or("row 3 Tier 1 constrained sample should succeed")?;
    assert_eq!(t3, TokenId(u32::from(b'{')));

    // Verify Phase A `<think>` zero-rollback rejection preview.
    let dec_think = ConstrainedDecoder::new(
        &tok,
        &StructuredOutputConstraint::JsonObject,
        ReasoningEffort::High,
    )?;
    let eos = tok.im_end_id().ok_or("missing eos")?;
    assert_eq!(
        dec_think.preview_think_token(&tok, eos),
        ThinkStep::RejectAndForceClose
    );

    let _ = fs::remove_dir_all(&tmp_dir);
    Ok(())
}
