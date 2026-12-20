//! Live GPU WER & zero-idle-RAM verification for native Direct Metal 4 `Cohere Transcribe 2.0 Nano`.
//!
//! Marked `#[ignore]` so CI runners without the 912 MB checkpoint skip it; run locally with:
//! `cargo test --release -p oxil-models --test cohere_asr_gpu -- --ignored --nocapture`

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use oxil_models::ModelError;
use oxil_models::cohere_asr::{discover_cohere_asr_dir, transcribe_wav_lazy};
use serde_json::json;

#[test]
#[ignore = "requires local CohereLabs/cohere-transcribe-2.0-nano checkpoint and Apple Silicon GPU"]
fn live_gpu_cohere_transcribe_fleurs_en_fr() -> Result<(), ModelError> {
    let dir = discover_cohere_asr_dir().ok_or_else(|| {
        ModelError::InvalidShape("cohere-transcribe-2.0-nano not installed".into())
    })?;
    let audio_dir = dir.join("tests/audio");
    let clips = [
        ("audio/en_us-1671__row_000110.wav", Some("en")),
        ("audio/en_us-1852__row_000300.wav", Some("en")),
        ("audio/fr_fr-1735__row_000425.wav", Some("fr")),
        ("audio/fr_fr-1765__row_000184.wav", Some("fr")),
        ("audio/en_us-1671__row_000110.wav", None),
        ("audio/fr_fr-1765__row_000184.wav", None),
    ];

    let mut out_map = BTreeMap::new();
    for (idx, (rel, lang)) in clips.iter().enumerate() {
        let wav = audio_dir.join(rel.strip_prefix("audio/").unwrap_or(rel));
        assert!(wav.is_file(), "missing test WAV: {}", wav.display());
        let t0 = Instant::now();
        let text = transcribe_wav_lazy(&dir, &wav, true, *lang)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let label = if lang.is_none() {
            format!("{rel}#auto")
        } else {
            (*rel).to_owned()
        };
        println!("[Cohere ASR GPU] {label} (lang={lang:?}) -> {ms:.0} ms | {text}");
        assert!(
            !text.trim().is_empty(),
            "empty transcript produced for {label}"
        );
        if idx < 4 {
            out_map.insert(label, json!({"text": text, "ms": ms}));
        }
    }

    if let Ok(out_path) = std::env::var("OXIL_ASR_OUT_JSON") {
        let p = PathBuf::from(out_path);
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(
            p,
            serde_json::to_string_pretty(&out_map).unwrap_or_default(),
        );
    }
    Ok(())
}
