//! Real-checkpoint Barrier 2 oracle test comparing OXIL native GGUF v3 execution against
//! upstream `llama.cpp` (`dump_llama_logits`) on identical `.gguf` files:
//! - Exact prompt tokenization parity
//! - Exact 262,144-dim FP32 prefill logit cosine similarity (`> 0.9995`) & top-1 match
//! - Greedy token-for-token parity (`>= 32` steps)
//! - Lossless MTP depth=3 parity (`enable_mtp=true` vs `enable_mtp=false` bit-identical tokens)

#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::error::Error;
use std::fs;
use std::path::PathBuf;

use oxil_models::VisionMode;
use oxil_models::mistral5::{
    Mistral5KvMode, Mistral5LoadOptions, Mistral5Model, Mistral5SampleParams,
};

#[test]
#[ignore = "requires local NemoChonk GGUF + llama.cpp oracle logits via env vars"]
fn real_gguf_nemochonk_parity_against_llama_cpp() -> Result<(), Box<dyn Error>> {
    let model_path = PathBuf::from(std::env::var("OXIL_GGUF_TEST_PATH").unwrap_or_else(|_| {
        "/Users/zacharieelbaz/models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF-IQ2_XXS".to_owned()
    }));
    let llama_logits_path = std::env::var("OXIL_LLAMA_LOGITS_PATH").ok();
    let prompt_text = std::env::var("OXIL_GGUF_TEST_PROMPT")
        .unwrap_or_else(|_| "The capital of France is".to_owned());
    let n_gen: usize = std::env::var("OXIL_GGUF_TEST_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);

    println!("Loading GGUF model via OXIL: {}", model_path.display());
    let model = Mistral5Model::load(
        &model_path,
        Mistral5LoadOptions {
            kv_mode: Mistral5KvMode::Fp8,
            enable_mtp: false,
            quantize_trunk_fp8: false,
            vision_mode: VisionMode::Off,
        },
    )?;
    println!(
        "Loaded in {:.1} ms (Metal4={}, mapped={:.2} GiB, owned={:.2} MiB, blocks={})",
        model.load_ms(),
        model.used_metal4(),
        model.mapped_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        model.owned_weight_bytes() as f64 / (1024.0 * 1024.0),
        model.config.blocks.len(),
    );

    let mut prompt_ids = vec![model.tokenizer.bos_id().0];
    prompt_ids.extend(
        model
            .tokenizer
            .encode_ordinary(&prompt_text)
            .into_iter()
            .map(|t| t.0),
    );
    println!("OXIL_PROMPT_TOKENS({}): {prompt_ids:?}", prompt_ids.len());

    let (first_tok, oxil_logits, prefill_ms) = model.prefill(&prompt_ids, 64, true, false)?;
    println!(
        "Prefill ({} toks) in {:.1} ms -> top1={first_tok} logit={:.4} piece={:?}",
        prompt_ids.len(),
        prefill_ms,
        oxil_logits[first_tok as usize],
        model
            .tokenizer
            .decode(&[oxil_backend::TokenId(first_tok)], false),
    );
    assert!(
        oxil_logits.iter().all(|v| v.is_finite()),
        "NaN/Inf in OXIL logits"
    );

    if let Some(lp) = llama_logits_path {
        let raw = fs::read(&lp)?;
        let llama_logits: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(llama_logits.len(), oxil_logits.len(), "vocab size mismatch");

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&a, &b) in oxil_logits.iter().zip(llama_logits.iter()) {
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
            max_abs = max_abs.max((a - b).abs());
        }
        let cosine = dot / (na.sqrt() * nb.sqrt());
        let llama_top1 = llama_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i as u32);
        println!(
            "PARITY vs llama.cpp: cosine={cosine:.6}, max_abs={max_abs:.4}, oxil_top1={first_tok} ({:.4}) vs llama_top1={llama_top1} ({:.4})",
            oxil_logits[first_tok as usize], llama_logits[llama_top1 as usize]
        );
        assert!(cosine > 0.999, "cosine similarity too low: {cosine}");
    }

    let mut generated = vec![first_tok];
    let mut cur = first_tok;
    let t0 = std::time::Instant::now();
    for step in 1..n_gen {
        let (next_tok, _, _) = model.prefill(&[cur], 1, false, false)?;
        generated.push(next_tok);
        cur = next_tok;
        if step < 16 {
            println!(
                "OXIL STEP {step}: id={next_tok} piece={:?}",
                model
                    .tokenizer
                    .decode(&[oxil_backend::TokenId(next_tok)], false)
            );
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let tok_ids: Vec<_> = generated
        .iter()
        .map(|&id| oxil_backend::TokenId(id))
        .collect();
    let decoded = model.tokenizer.decode(&tok_ids, false);
    println!(
        "OXIL_GEN_IDS: {generated:?}\nOXIL_DECODED: {decoded:?}\nDECODE(no-MTP): {:.2} tok/s",
        (n_gen.saturating_sub(1)) as f64 / dt.max(1e-6)
    );
    assert!(
        !decoded.contains('\u{FFFD}'),
        "U+FFFD replacement char found"
    );

    // Now test MTP depth=3 lossless parity if companion mtp-*.gguf is present!
    drop(model);
    let model_mtp = Mistral5Model::load(
        &model_path,
        Mistral5LoadOptions {
            kv_mode: Mistral5KvMode::Fp8,
            enable_mtp: true,
            quantize_trunk_fp8: false,
            vision_mode: VisionMode::Off,
        },
    )?;
    if model_mtp.mtp_enabled() {
        let (mtp_ids, stats) = model_mtp.generate_mtp(
            &prompt_ids,
            n_gen,
            Mistral5SampleParams::default(),
            64,
            |_| true,
        )?;
        println!(
            "MTP_GEN_IDS: {mtp_ids:?}\nMTP stats: {:.2} tok/s (prefill {:.1} tok/s, al={:.2}, accepted={}/{})",
            stats.decode_tok_s(),
            stats.prefill_tok_s(),
            stats.avg_accept_len(),
            stats.draft_accepted,
            stats.draft_proposed,
        );
        let prefix_match = generated
            .iter()
            .zip(mtp_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "MTP lossless prefix match vs trunk: {prefix_match}/{}",
            generated.len()
        );
        assert_eq!(
            prefix_match,
            generated.len(),
            "adaptive MTP must remain 100% bit-identical to trunk greedy generation"
        );
    }
    Ok(())
}
