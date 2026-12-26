//! Native zero-Python `HuggingFace` `tokenizer.json` (`ByteLevel` BPE) loader for `Qwen4`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::ModelError;

/// Detected pre-tokenizer regex dialect from `tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PretokenizerKind {
    /// Qwen2 / Qwen3 / Qwen4 (`\p{N}` single-digit split + standalone contractions).
    Qwen4,
    /// Meta Muse Glimmer 1.5 / Llama 3 / GPT-4o (`o200k_base`: `\p{N}{1,3}` + attached contractions).
    O200k,
}

/// Parsed base vocabulary (`encoder`, `decoder`) plus special tokens from `tokenizer.json`.
pub(crate) struct HfTokenizerVocab {
    pub(crate) encoder: HashMap<Vec<u8>, u32>,
    pub(crate) decoder: Vec<Vec<u8>>,
    pub(crate) added_tokens: HashMap<usize, String>,
    pub(crate) pretokenizer: PretokenizerKind,
}

#[derive(Debug, Deserialize)]
struct HfTokenizerFile {
    model: HfModelSection,
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct HfModelSection {
    vocab: HashMap<String, u32>,
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: usize,
    content: String,
}

/// Builds the inverse GPT-2 `ByteLevel` mapping (`char -> raw u8`) matching `tokenizers` / `tiktoken`.
pub(crate) fn build_gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut direct: Vec<u8> = Vec::with_capacity(256);
    direct.extend(b'!'..=b'~');
    direct.extend(0xA1_u8..=0xAC_u8);
    direct.extend(0xAE_u8..=0xFF_u8);

    let mut is_direct = [false; 256];
    for &b in &direct {
        is_direct[usize::from(b)] = true;
    }

    let mut map = HashMap::with_capacity(256);
    for &b in &direct {
        map.insert(char::from(b), b);
    }
    let mut extra = 0_u32;
    for b in 0_u8..=255_u8 {
        if !is_direct[usize::from(b)] {
            if let Some(ch) = char::from_u32(256 + extra) {
                map.insert(ch, b);
            }
            extra += 1;
        }
    }
    map
}

pub(crate) fn decode_gpt2_byte_level(
    token: &str,
    u2b: &HashMap<char, u8>,
) -> Result<Vec<u8>, ModelError> {
    let mut out = Vec::with_capacity(token.len());
    for ch in token.chars() {
        let Some(&b) = u2b.get(&ch) else {
            return Err(ModelError::InvalidShape(format!(
                "unexpected ByteLevel unicode scalar U+{:04X} in tokenizer.json",
                u32::from(ch)
            )));
        };
        out.push(b);
    }
    Ok(out)
}

/// Loads a `HuggingFace` `tokenizer.json` (`ByteLevel` BPE) into raw byte-rank encoder/decoder tables.
pub(crate) fn load_hf_tokenizer_json(path: &Path) -> Result<HfTokenizerVocab, ModelError> {
    let raw = fs::read_to_string(path).map_err(|source| ModelError::ConfigIo {
        path: path.to_path_buf(),
        source,
    })?;
    let parsed: HfTokenizerFile = serde_json::from_str(&raw)?;
    let u2b = build_gpt2_unicode_to_byte();

    let mut added_tokens = HashMap::with_capacity(parsed.added_tokens.len());
    for entry in parsed.added_tokens {
        added_tokens.insert(entry.id, entry.content);
    }

    let mut encoder = HashMap::with_capacity(parsed.model.vocab.len());
    let mut decoder: Vec<Vec<u8>> = Vec::with_capacity(parsed.model.vocab.len() + 276);

    for (sym, rank) in parsed.model.vocab {
        let idx = usize::try_from(rank)
            .map_err(|_| ModelError::InvalidShape("tokenizer.json rank overflows usize".into()))?;
        let bytes = if added_tokens.contains_key(&idx) {
            sym.into_bytes()
        } else {
            decode_gpt2_byte_level(&sym, &u2b)?
        };
        if idx >= decoder.len() {
            decoder.resize(idx + 1, Vec::new());
        }
        decoder[idx].clone_from(&bytes);
        encoder.insert(bytes, rank);
    }

    let pretok_str = parsed
        .pre_tokenizer
        .as_ref()
        .map(serde_json::Value::to_string)
        .unwrap_or_default();
    let pretokenizer = if pretok_str.contains("p{N}{1,3}") {
        PretokenizerKind::O200k
    } else {
        PretokenizerKind::Qwen4
    };

    Ok(HfTokenizerVocab {
        encoder,
        decoder,
        added_tokens,
        pretokenizer,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_unicode_to_byte_covers_all_256_bytes_bijectively() {
        let u2b = build_gpt2_unicode_to_byte();
        assert_eq!(u2b.len(), 256);
        let mut seen = [false; 256];
        for &b in u2b.values() {
            seen[usize::from(b)] = true;
        }
        assert!(seen.iter().all(|&x| x));
        // Space (0x20) maps to 'Ġ' (U+0120) and newline (0x0A) maps to 'Ċ' (U+010A).
        assert_eq!(u2b.get(&'\u{0120}'), Some(&b' '));
        assert_eq!(u2b.get(&'\u{010A}'), Some(&b'\n'));
    }

    #[test]
    fn loads_synthetic_hf_tokenizer_json_and_roundtrips() -> Result<(), ModelError> {
        let dir = std::env::temp_dir().join("oxil_test_hf_tok");
        let _ = fs::create_dir_all(&dir);
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 0, "i": 1, "hi": 2, "\u0120": 3, "\u0120hi": 4
                }
            },
            "added_tokens": [
                {"id": 5, "content": "<|endoftext|>"},
                {"id": 6, "content": "<|im_start|>"},
                {"id": 7, "content": "<|im_end|>"}
            ]
        }"#;
        fs::write(dir.join("tokenizer.json"), json).map_err(|source| ModelError::ConfigIo {
            path: dir.join("tokenizer.json"),
            source,
        })?;
        let tok = crate::Qwen4Tokenizer::load(&dir)?;
        let _ = fs::remove_dir_all(&dir);
        let ids = tok.encode_segment("<|im_start|>hi hi<|im_end|>", true);
        assert_eq!(
            ids.iter().map(|t| t.0).collect::<Vec<_>>(),
            vec![6, 2, 4, 7]
        );
        assert_eq!(tok.decode(&ids), "<|im_start|>hi hi<|im_end|>");
        assert_eq!(tok.im_end_id(), Some(oxil_backend::TokenId(7)));
        assert_eq!(tok.endoftext_id(), Some(oxil_backend::TokenId(5)));
        Ok(())
    }
}
