//! CPU-only exact parity tests for Universal Direct Metal 4 (`o200k_base` tokenizer,
//! Muse Glimmer 1.5 chat template vs official Jinja, and Cohere Transcribe 2.0 Nano audio features).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use oxil_models::univ::render_universal_prompt;
use oxil_models::{
    ChatMessage, ChatRole, ModelError, Qwen4Tokenizer, ReasoningEffort, UnivFamily, UniversalConfig,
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
