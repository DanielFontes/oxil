//! Embedded zero-external-file GGUF tokenizer loader for Universal dense models
//! (GPT-2 ByteLevel BPE for Muse Glimmer / Llama 3 / Qwen2 / Qwen3, plus SentencePiece BPE
//! for Gemma2 / Gemma3 / Llama 2 / Mistral).

use std::collections::HashMap;

use crate::ModelError;
use crate::gguf::{GgufFile, GgufValue};
use crate::tokenizer::Qwen4Tokenizer;
use crate::tokenizer_hf::{PretokenizerKind, build_gpt2_unicode_to_byte, decode_gpt2_byte_level};
use crate::univ::spec::{UnivFamily, UniversalConfig};

fn select_pretokenizer(gf: &GgufFile, family: UnivFamily) -> PretokenizerKind {
    let pre = gf
        .metadata
        .get("tokenizer.ggml.pre")
        .and_then(GgufValue::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    if pre.contains("inkling")
        || pre.contains("llama")
        || pre.contains("o200k")
        || pre.contains("gpt-4o")
    {
        return PretokenizerKind::O200k;
    }
    if pre.contains("qwen") {
        return PretokenizerKind::Qwen4;
    }
    match family {
        UnivFamily::MuseGlimmer | UnivFamily::Llama | UnivFamily::Mistral => {
            PretokenizerKind::O200k
        }
        UnivFamily::Qwen2 | UnivFamily::Qwen3 | UnivFamily::Gemma2 | UnivFamily::Gemma3 => {
            PretokenizerKind::Qwen4
        }
    }
}

fn parse_spm_byte_token(sym: &str) -> Option<u8> {
    let hex = sym.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() == 2 {
        u8::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

fn looks_like_special_symbol(sym: &str) -> bool {
    (sym.starts_with("<|") && sym.ends_with("|>"))
        || matches!(
            sym,
            "<s>"
                | "</s>"
                | "<bos>"
                | "<eos>"
                | "<end_of_turn>"
                | "<start_of_turn>"
                | "<think>"
                | "</think>"
                | "<tool_call>"
                | "</tool_call>"
                | "[INST]"
                | "[/INST]"
        )
}

/// Builds a [`Qwen4Tokenizer`] directly from `tokenizer.ggml.*` metadata inside a `.gguf` file.
pub fn build_univ_gguf_tokenizer(
    gf: &GgufFile,
    cfg: &UniversalConfig,
) -> Result<Qwen4Tokenizer, ModelError> {
    let tokens = gf
        .get_string_array("tokenizer.ggml.tokens")?
        .ok_or_else(|| ModelError::MissingWeight("tokenizer.ggml.tokens".to_owned()))?;
    let token_types = gf.get_i32_array("tokenizer.ggml.token_type")?;
    let tok_model = gf
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(GgufValue::as_str)
        .unwrap_or("gpt2");
    let is_spm = tok_model.eq_ignore_ascii_case("llama") || tok_model.eq_ignore_ascii_case("spm");
    let pretokenizer = select_pretokenizer(gf, cfg.family);
    let u2b = build_gpt2_unicode_to_byte();

    let vocab_len = tokens.len();
    let mut encoder: HashMap<Vec<u8>, u32> = HashMap::with_capacity(vocab_len);
    let mut decoder: Vec<Vec<u8>> = Vec::with_capacity(vocab_len);
    let mut specials: Vec<(String, u32)> = Vec::new();
    let mut num_base_tokens = 0usize;

    for (idx, sym) in tokens.into_iter().enumerate() {
        let id = u32::try_from(idx)
            .map_err(|_| ModelError::InvalidShape("GGUF token id overflows u32".into()))?;
        let ty = token_types
            .as_ref()
            .and_then(|v| v.get(idx).copied())
            .unwrap_or(1);
        // GGUF token_type: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
        let is_special =
            matches!(ty, 2 | 3 | 4 | 5) || (ty != 6 && looks_like_special_symbol(&sym));
        if is_special {
            decoder.push(sym.as_bytes().to_vec());
            specials.push((sym, id));
            continue;
        }
        num_base_tokens = idx + 1;
        let bytes = if is_spm {
            if ty == 6
                && let Some(b) = parse_spm_byte_token(&sym)
            {
                vec![b]
            } else if let Some(b) = parse_spm_byte_token(&sym) {
                vec![b]
            } else {
                sym.replace('\u{2581}', " ").into_bytes()
            }
        } else {
            decode_gpt2_byte_level(&sym, &u2b).unwrap_or_else(|_| sym.into_bytes())
        };
        decoder.push(bytes.clone());
        encoder.entry(bytes).or_insert(id);
    }

    Ok(Qwen4Tokenizer::from_raw_parts(
        encoder,
        decoder,
        num_base_tokens,
        specials,
        pretokenizer,
        &cfg.eos_token_ids,
    ))
}
