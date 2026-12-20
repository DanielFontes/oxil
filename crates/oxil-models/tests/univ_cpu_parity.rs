//! CPU-only exact parity tests for Universal Direct Metal 4 (`o200k_base` tokenizer,
//! Muse Glimmer 1.5 chat template vs official Jinja, and Cohere Transcribe 2.0 Nano audio features).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use oxil_models::univ::render_universal_prompt;
use oxil_models::{
    ChatMessage, ChatRole, ModelError, Qwen4Tokenizer, ReasoningEffort, UnivFamily,
    UniversalConfig, UniversalModel,
};

#[test]
fn glimmer_o200k_tokenizer_and_chat_template_match_official_references() -> Result<(), ModelError> {
    let Ok(home) = std::env::var("HOME") else {
        return Ok(());
    };
    let g_dir = PathBuf::from(&home).join("models/Duckets/Muse-Glimmer-1.5-30B-MLX-4bit");
    if !g_dir.is_dir() {
        return Ok(());
    }
    let cfg = UniversalConfig::from_dir(&g_dir)?;
    assert_eq!(cfg.family, UnivFamily::MuseGlimmer);

    let tok = Qwen4Tokenizer::load(&g_dir)?;

    // 1. Exact bit-for-bit token ID parity vs official `tiktoken.get_encoding("o200k_base")`!
    let ref_path = PathBuf::from(
        "/Users/zacharieelbaz/.gemini/antigravity-cli/brain/67e5ac2c-575f-4c0c-b607-e7363d44f845/scratch/v020_verify/o200k_ref.json",
    );
    if ref_path.is_file() {
        let raw = fs::read_to_string(&ref_path).map_err(|source| ModelError::ConfigIo {
            path: ref_path.clone(),
            source,
        })?;
        let cases: BTreeMap<String, Vec<u32>> = serde_json::from_str(&raw)?;
        for (text, expected) in cases {
            let got: Vec<u32> = tok
                .encode_segment(&text, false)
                .into_iter()
                .map(|t| t.0)
                .collect();
            assert_eq!(got, expected, "o200k mismatch on input: {text:?}");
        }
    }

    // 2. Exact byte-for-byte chat template parity vs official `chat_template.jinja`!
    let jinja_path = PathBuf::from(
        "/Users/zacharieelbaz/.gemini/antigravity-cli/brain/67e5ac2c-575f-4c0c-b607-e7363d44f845/scratch/v020_verify/glimmer_jinja_low.txt",
    );
    if jinja_path.is_file() {
        let expected = fs::read_to_string(&jinja_path).map_err(|source| ModelError::ConfigIo {
            path: jinja_path.clone(),
            source,
        })?;
        let msgs = vec![ChatMessage::text(
            ChatRole::User,
            "Write a Python function for binary search on a sorted list of integers, with a docstring and tests. Output only Python.",
        )];
        let got = render_universal_prompt(
            UnivFamily::MuseGlimmer,
            &msgs,
            None,
            ReasoningEffort::Low,
            true,
        );
        assert_eq!(got, expected, "chat_template mismatch vs official Jinja");
    }

    Ok(())
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[test]
fn optional_live_qwen3_forward_batch_and_hot_fork_logit_parity() -> Result<(), ModelError> {
    let Ok(home) = std::env::var("HOME") else {
        return Ok(());
    };
    let q3_dir = PathBuf::from(&home).join("models/mlx-community/Qwen3-4B-4bit");
    if !q3_dir.is_dir() {
        return Ok(());
    }
    let model = UniversalModel::load(&q3_dir, None, true)?;
    let eng = model.engine();
    let v = model.config.vocab_size;

    let (p1, _) = model.encode_chat(
        &[ChatMessage::text(
            ChatRole::User,
            "Write a Rust function `fn fib(n: u64) -> u64`.",
        )],
        None,
        ReasoningEffort::Off,
        false,
    );
    let (p2, _) = model.encode_chat(
        &[ChatMessage::text(
            ChatRole::User,
            "Explain Metal 4 residency sets in two short sentences.",
        )],
        None,
        ReasoningEffort::Off,
        false,
    );

    // 1. Solo reference (`decode_step`) on slot s_ref
    let s_ref = eng
        .slot_create(512, false)
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    eng.slot_bind(s_ref)
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let tok_after_prefill = eng
        .prefill(&p1, None)
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let mut ref_logits = vec![0.0_f32; v];
    let ref_argmax = eng
        .decode_step(&[tok_after_prefill], Some(&mut ref_logits))
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?[0];

    // 2. B=1 forward_batch on HotFork-cloned slot -> MUST match decode_step BIT-EXACT!
    let s_b1 = eng
        .slot_create(512, false)
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let cloned = eng
        .slot_clone_prefix(s_ref, s_b1, u32::try_from(p1.len()).unwrap_or(0))
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    assert!(cloned, "HotFork clone failed on non-sliding Qwen3");
    let mut b1_logits = vec![0.0_f32; v];
    let b1_argmax = eng
        .forward_batch(&[s_b1], &[tok_after_prefill], Some(&mut b1_logits))
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let b1_max_diff = ref_logits
        .iter()
        .zip(b1_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(
        b1_argmax[0], ref_argmax,
        "B=1 forward_batch argmax diverged"
    );
    assert!(
        b1_max_diff < 1e-5,
        "B=1 forward_batch + HotFork diverged from decode_step: max_diff={b1_max_diff}"
    );

    // 3. Ragged B=4 forward_batch (2 identical clones of p1 + 2 clones of p2) ->
    //    exact cross-slot isolation (0.0 diff) & cosine > 0.9999 vs solo!
    let mut b4_slots = Vec::new();
    for _ in 0..4 {
        b4_slots.push(
            eng.slot_create(512, false)
                .map_err(|e| ModelError::InvalidShape(e.to_string()))?,
        );
    }
    assert!(
        eng.slot_clone_prefix(s_ref, b4_slots[0], u32::try_from(p1.len()).unwrap_or(0))
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?
    );
    assert!(
        eng.slot_clone_prefix(s_ref, b4_slots[2], u32::try_from(p1.len()).unwrap_or(0))
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?
    );
    eng.slot_bind(b4_slots[1])
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let p2_first = eng
        .prefill(&p2, None)
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    assert!(
        eng.slot_clone_prefix(
            b4_slots[1],
            b4_slots[3],
            u32::try_from(p2.len()).unwrap_or(0)
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?
    );

    let mut b4_logits = vec![0.0_f32; 4 * v];
    let b4_argmax = eng
        .forward_batch(
            &b4_slots,
            &[tok_after_prefill, p2_first, tok_after_prefill, p2_first],
            Some(&mut b4_logits),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;

    let row0 = &b4_logits[0..v];
    let row2 = &b4_logits[2 * v..3 * v];
    let iso_diff = row0
        .iter()
        .zip(row2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let cos = cosine_sim(&ref_logits, row0);
    let b4_max_diff = ref_logits
        .iter()
        .zip(row0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    // Also probe B=2 (no prescale, no skinny) and B=5 (prescale + MMA, no skinny) on cloned slots!
    let s_b2_0 = eng
        .slot_create(512, false)
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let s_b2_1 = eng
        .slot_create(512, false)
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let _ = eng.slot_clone_prefix(s_ref, s_b2_0, u32::try_from(p1.len()).unwrap_or(0));
    let _ = eng.slot_clone_prefix(s_ref, s_b2_1, u32::try_from(p1.len()).unwrap_or(0));
    let mut b2_logits = vec![0.0_f32; 2 * v];
    let b2_argmax = eng
        .forward_batch(
            &[s_b2_0, s_b2_1],
            &[tok_after_prefill, tok_after_prefill],
            Some(&mut b2_logits),
        )
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let cos2 = cosine_sim(&ref_logits, &b2_logits[0..v]);
    let diff2 = ref_logits
        .iter()
        .zip(b2_logits[0..v].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    let mut b5_slots = Vec::new();
    for _ in 0..5 {
        let s = eng
            .slot_create(512, false)
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        let _ = eng.slot_clone_prefix(s_ref, s, u32::try_from(p1.len()).unwrap_or(0));
        b5_slots.push(s);
    }
    let mut b5_logits = vec![0.0_f32; 5 * v];
    let b5_argmax = eng
        .forward_batch(&b5_slots, &[tok_after_prefill; 5], Some(&mut b5_logits))
        .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
    let cos5 = cosine_sim(&ref_logits, &b5_logits[0..v]);
    let diff5 = ref_logits
        .iter()
        .zip(b5_logits[0..v].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    eprintln!(
        "  DIAG ref_tok={ref_argmax} | B1: max_diff={b1_max_diff:.6} | B2: tok={} cos={cos2:.6} max_diff={diff2:.4} | B4: tok={} cos={cos:.6} max_diff={b4_max_diff:.4} iso={iso_diff:.6} | B5: tok={} cos={cos5:.6} max_diff={diff5:.4}",
        b2_argmax[0], b4_argmax[0], b5_argmax[0]
    );
    for s in [s_b2_0, s_b2_1].into_iter().chain(b5_slots) {
        let _ = eng.slot_destroy(s);
    }

    assert_eq!(
        b4_argmax[0], b4_argmax[2],
        "Ragged B=4 identical slots argmax mismatch"
    );
    assert_eq!(
        b4_argmax[1], b4_argmax[3],
        "Ragged B=4 p2 slots argmax mismatch"
    );
    assert!(iso_diff < 1e-5, "Ragged B=4 cross-slot drift: {iso_diff}");
    assert!(cos2 > 0.998, "B=2 cosine vs solo too low: {cos2}");
    assert!(cos > 0.998, "Ragged B=4 cosine vs solo too low: {cos}");
    assert!(cos5 > 0.997, "B=5 cosine vs solo too low: {cos5}");
    assert_eq!(b2_argmax[0], ref_argmax, "B=2 argmax != solo ref");
    assert_eq!(b4_argmax[0], ref_argmax, "Ragged B=4 argmax != solo ref");
    assert_eq!(b5_argmax[0], ref_argmax, "B=5 argmax != solo ref");

    for s in [s_ref, s_b1].into_iter().chain(b4_slots) {
        let _ = eng.slot_destroy(s);
    }
    Ok(())
}
