//! Native zero-Python `Qwen4` (`tiktoken.model`) BPE tokenizer and streaming UTF-8 decoder.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;

use oxil_backend::TokenId;
use serde::Deserialize;

use crate::ModelError;
use crate::pretokenize::{decode_base64, pretokenize_o200k, pretokenize_qwen4};
use crate::tokenizer_hf::{PretokenizerKind, load_hf_tokenizer_json};

/// Number of reserved special token slots appended after the `tiktoken.model` base ranks.
const QWEN4_RESERVED_SPECIALS: usize = 276;

/// Native Rust `Qwen4` BPE tokenizer matching `tokenization_qwen4.py` / `tiktoken` bit-for-bit.
pub struct Qwen4Tokenizer {
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    num_base_tokens: usize,
    special_by_len_desc: Vec<(String, u32)>,
    special_min_byte_mask: [bool; 256],
    pretokenizer: PretokenizerKind,
    eos_ids: Vec<TokenId>,
    im_end_id: Option<TokenId>,
    endoftext_id: Option<TokenId>,
    think_open_id: Option<TokenId>,
    think_close_id: Option<TokenId>,
    tool_call_open_id: Option<TokenId>,
    tool_call_close_id: Option<TokenId>,
}

#[derive(Debug, Deserialize)]
struct TokenizerConfigFile {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedTokenEntry>,
    #[serde(default)]
    eos_token: Option<String>,
    #[serde(default)]
    pad_token: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AddedTokenEntry {
    content: String,
}

impl Qwen4Tokenizer {
    /// Loads `tiktoken.model` or `HuggingFace` `tokenizer.json` (+ `tokenizer_config.json`) from `model_dir`
    /// (or the parent folder of a `.fitq` file).
    #[allow(clippy::too_many_lines)]
    pub fn load(model_dir: &Path) -> Result<Self, ModelError> {
        let (dir, _) = crate::split_fitq_file_path(model_dir);
        let tiktoken_path = dir.join("tiktoken.model");
        let hf_path = dir.join("tokenizer.json");
        let (encoder, mut decoder, mut known_specials, pretokenizer) = if tiktoken_path.is_file() {
            let (enc, dec) = load_tiktoken_vocab(&tiktoken_path)?;
            (enc, dec, HashMap::new(), PretokenizerKind::Qwen4)
        } else if hf_path.is_file() {
            let hf = load_hf_tokenizer_json(&hf_path)?;
            (hf.encoder, hf.decoder, hf.added_tokens, hf.pretokenizer)
        } else {
            return Err(ModelError::ConfigIo {
                path: tiktoken_path,
                source: std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "neither tiktoken.model nor tokenizer.json found in model directory",
                ),
            });
        };

        let num_base = decoder.len();
        let cfg_path = dir.join("tokenizer_config.json");
        let cfg: TokenizerConfigFile = if cfg_path.is_file() {
            let raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::ConfigIo {
                path: cfg_path,
                source,
            })?;
            serde_json::from_str(&raw)?
        } else {
            TokenizerConfigFile {
                added_tokens_decoder: HashMap::new(),
                eos_token: Some("<|im_end|>".to_owned()),
                pad_token: Some("<|endoftext|>".to_owned()),
            }
        };

        for (id_str, entry) in cfg.added_tokens_decoder {
            if let Ok(id) = id_str.parse::<usize>() {
                known_specials.entry(id).or_insert(entry.content);
            }
        }

        let max_special = known_specials.keys().copied().max().unwrap_or(0);
        let total_vocab = (num_base + QWEN4_RESERVED_SPECIALS).max(max_special + 1);
        decoder.resize(total_vocab, Vec::new());
        let mut special_by_len_desc = Vec::with_capacity(QWEN4_RESERVED_SPECIALS);
        let mut special_min_byte_mask = [false; 256];
        let mut special_map: HashMap<String, u32> = HashMap::with_capacity(QWEN4_RESERVED_SPECIALS);

        for (id, slot) in decoder
            .iter_mut()
            .enumerate()
            .take(total_vocab)
            .skip(num_base)
        {
            let content = known_specials
                .remove(&id)
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            let id_u32 = u32::try_from(id)
                .map_err(|_| ModelError::InvalidShape("special token id overflows u32".into()))?;
            *slot = content.as_bytes().to_vec();
            if let Some(&first_b) = content.as_bytes().first() {
                special_min_byte_mask[usize::from(first_b)] = true;
            }
            special_map.insert(content.clone(), id_u32);
            special_by_len_desc.push((content, id_u32));
        }
        // Longest match first so overlapping specials resolve deterministically.
        special_by_len_desc.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let im_end_id = cfg
            .eos_token
            .as_deref()
            .and_then(|s| special_map.get(s).copied())
            .or_else(|| special_map.get("<|im_end|>").copied())
            .map(TokenId);
        let endoftext_id = cfg
            .pad_token
            .as_deref()
            .and_then(|s| special_map.get(s).copied())
            .or_else(|| special_map.get("<|endoftext|>").copied())
            .map(TokenId);
        let think_open_id = special_map.get("<think>").copied().map(TokenId);
        let think_close_id = special_map.get("</think>").copied().map(TokenId);
        let tool_call_open_id = special_map.get("<tool_call>").copied().map(TokenId);
        let tool_call_close_id = special_map.get("</tool_call>").copied().map(TokenId);

        let mut eos_ids = Vec::new();
        if let Some(id) = im_end_id {
            eos_ids.push(id);
        }
        if let Some(id) = endoftext_id
            && !eos_ids.contains(&id)
        {
            eos_ids.push(id);
        }

        Ok(Self {
            encoder,
            decoder,
            num_base_tokens: num_base,
            special_by_len_desc,
            special_min_byte_mask,
            pretokenizer,
            eos_ids,
            im_end_id,
            endoftext_id,
            think_open_id,
            think_close_id,
            tool_call_open_id,
            tool_call_close_id,
        })
    }

    /// Builds a [`Qwen4Tokenizer`] directly from pre-parsed vocab & special-token tables
    /// (used by embedded GGUF Universal tokenizers with zero external `tokenizer.json`).
    pub(crate) fn from_raw_parts(
        encoder: HashMap<Vec<u8>, u32>,
        decoder: Vec<Vec<u8>>,
        num_base_tokens: usize,
        specials: Vec<(String, u32)>,
        pretokenizer: PretokenizerKind,
        extra_eos_ids: &[u32],
    ) -> Self {
        let mut special_by_len_desc = specials;
        special_by_len_desc.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        special_by_len_desc.dedup_by(|a, b| a.0 == b.0);
        let mut special_min_byte_mask = [false; 256];
        let mut special_map: HashMap<String, u32> =
            HashMap::with_capacity(special_by_len_desc.len());
        for (tok, id) in &special_by_len_desc {
            if let Some(&first_b) = tok.as_bytes().first() {
                special_min_byte_mask[usize::from(first_b)] = true;
            }
            special_map.insert(tok.clone(), *id);
        }
        let im_end_id = special_map
            .get("<|im_end|>")
            .or_else(|| special_map.get("<|eot_id|>"))
            .or_else(|| special_map.get("<|eot|>"))
            .or_else(|| special_map.get("<end_of_turn>"))
            .copied()
            .map(TokenId);
        let endoftext_id = special_map
            .get("<|endoftext|>")
            .or_else(|| special_map.get("<|end_of_text|>"))
            .or_else(|| special_map.get("</s>"))
            .copied()
            .map(TokenId);
        let think_open_id = special_map.get("<think>").copied().map(TokenId);
        let think_close_id = special_map.get("</think>").copied().map(TokenId);
        let tool_call_open_id = special_map.get("<tool_call>").copied().map(TokenId);
        let tool_call_close_id = special_map.get("</tool_call>").copied().map(TokenId);

        let mut eos_ids = Vec::new();
        for &id in extra_eos_ids {
            let tid = TokenId(id);
            if !eos_ids.contains(&tid) {
                eos_ids.push(tid);
            }
        }
        for opt in [im_end_id, endoftext_id] {
            if let Some(tid) = opt
                && !eos_ids.contains(&tid)
            {
                eos_ids.push(tid);
            }
        }
        Self {
            encoder,
            decoder,
            num_base_tokens,
            special_by_len_desc,
            special_min_byte_mask,
            pretokenizer,
            eos_ids,
            im_end_id,
            endoftext_id,
            think_open_id,
            think_close_id,
            tool_call_open_id,
            tool_call_close_id,
        }
    }

    /// Total vocabulary size (`248,320` on `Qwen4-35B-A3B`).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    /// Returns `true` when `id` is a special or reserved control token (`>= num_base_tokens`).
    #[must_use]
    pub fn is_special(&self, id: TokenId) -> bool {
        let idx = id.0 as usize;
        idx >= self.num_base_tokens && idx < self.decoder.len()
    }

    /// Stop / EOS token IDs (`<|im_end|>` and `<|endoftext|>`).
    #[must_use]
    pub fn eos_token_ids(&self) -> &[TokenId] {
        &self.eos_ids
    }

    /// Returns true if `id` is an end-of-turn / end-of-text stop token.
    #[must_use]
    pub fn is_eos(&self, id: TokenId) -> bool {
        self.eos_ids.contains(&id)
    }

    /// Returns all EOS token IDs (`<|im_end|>`, `<|endoftext|>`, etc.) for O(1) logit masking.
    #[must_use]
    pub fn eos_ids(&self) -> &[TokenId] {
        &self.eos_ids
    }

    /// Token ID of `<|im_end|>` if present.
    #[must_use]
    pub const fn im_end_id(&self) -> Option<TokenId> {
        self.im_end_id
    }

    /// Token ID of `<|endoftext|>` if present.
    #[must_use]
    pub const fn endoftext_id(&self) -> Option<TokenId> {
        self.endoftext_id
    }

    /// Token ID of `<think>` if present.
    #[must_use]
    pub const fn think_open_id(&self) -> Option<TokenId> {
        self.think_open_id
    }

    /// Token ID of `</think>` if present.
    #[must_use]
    pub const fn think_close_id(&self) -> Option<TokenId> {
        self.think_close_id
    }

    /// Token ID of `<tool_call>` if present.
    #[must_use]
    pub const fn tool_call_open_id(&self) -> Option<TokenId> {
        self.tool_call_open_id
    }

    /// Token ID of `</tool_call>` if present.
    #[must_use]
    pub const fn tool_call_close_id(&self) -> Option<TokenId> {
        self.tool_call_close_id
    }

    /// Encodes `text` into token IDs (`allow_special = false` disables control-token injection).
    #[must_use]
    pub fn encode_segment(&self, text: &str, allow_special: bool) -> Vec<TokenId> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_segment_into(text, allow_special, &mut out);
        out
    }

    /// Appends encoded token IDs for `text` into `out`.
    pub fn encode_segment_into(&self, text: &str, allow_special: bool, out: &mut Vec<TokenId>) {
        if text.is_empty() {
            return;
        }
        if !allow_special {
            self.encode_ordinary_into(text, out);
            return;
        }
        let mut cursor = 0usize;
        let mut plain_start = 0usize;
        let bytes = text.as_bytes();
        while cursor < text.len() {
            if self.special_min_byte_mask[usize::from(bytes[cursor])]
                && let Some((matched_len, tok_id)) = self.match_special(&text[cursor..])
            {
                if cursor > plain_start {
                    self.encode_ordinary_into(&text[plain_start..cursor], out);
                }
                out.push(TokenId(tok_id));
                cursor += matched_len;
                plain_start = cursor;
                continue;
            }
            let step = text[cursor..].chars().next().map_or(1, char::len_utf8);
            cursor += step;
        }
        if plain_start < text.len() {
            self.encode_ordinary_into(&text[plain_start..], out);
        }
    }

    /// Returns raw byte sequence for a single token ID (empty slice if out of range).
    #[must_use]
    pub fn token_bytes(&self, id: TokenId) -> &[u8] {
        usize::try_from(id.0)
            .ok()
            .and_then(|idx| self.decoder.get(idx))
            .map_or(&[], Vec::as_slice)
    }

    /// Decodes a sequence of token IDs into a UTF-8 string (lossy on invalid byte sequences).
    #[must_use]
    pub fn decode(&self, ids: &[TokenId]) -> String {
        let mut buf = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            buf.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn match_special(&self, tail: &str) -> Option<(usize, u32)> {
        for (tok, id) in &self.special_by_len_desc {
            if tail.starts_with(tok.as_str()) {
                return Some((tok.len(), *id));
            }
        }
        None
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<TokenId>) {
        let mut pieces = Vec::new();
        match self.pretokenizer {
            PretokenizerKind::Qwen4 => pretokenize_qwen4(text, &mut pieces),
            PretokenizerKind::O200k => pretokenize_o200k(text, &mut pieces),
        }
        for piece in pieces {
            let b = piece.as_bytes();
            if let Some(&rank) = self.encoder.get(b) {
                out.push(TokenId(rank));
            } else {
                self.bpe_encode_bytes(b, out);
            }
        }
    }

    /// Exact `tiktoken` byte-pair merge algorithm (`O(L log L)` doubly-linked list + min-heap).
    /// Preserves bit-exact lowest-rank, leftmost-position tie-breaking without `O(L^2)` hangs on
    /// long contiguous CJK/base64/hex/minified-JS runs in 256K-500K prompts.
    fn bpe_encode_bytes(&self, piece: &[u8], out: &mut Vec<TokenId>) {
        let len = piece.len();
        if len == 0 {
            return;
        }
        if len == 1 {
            if let Some(&rank) = self.encoder.get(piece) {
                out.push(TokenId(rank));
            }
            return;
        }
        let mut prev: Vec<usize> = (0..=len)
            .map(|i| if i == 0 { usize::MAX } else { i - 1 })
            .collect();
        let mut next: Vec<usize> = (0..=len)
            .map(|i| if i == len { usize::MAX } else { i + 1 })
            .collect();
        let mut alive = vec![true; len + 1];
        let mut ranks = vec![u32::MAX; len + 1];
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(len);

        for i in 0..(len - 1) {
            if let Some(&r) = self.encoder.get(&piece[i..i + 2]) {
                ranks[i] = r;
                heap.push(Reverse((r, i)));
            }
        }

        while let Some(Reverse((r, i))) = heap.pop() {
            if !alive[i] || ranks[i] != r {
                continue;
            }
            let mid = next[i];
            if mid >= len || !alive[mid] {
                continue;
            }
            let after = next[mid];
            if after > len {
                continue;
            }
            alive[mid] = false;
            next[i] = after;
            prev[after] = i;

            let new_r = if after < len {
                let after2 = next[after];
                if after2 <= len {
                    self.encoder
                        .get(&piece[i..after2])
                        .copied()
                        .unwrap_or(u32::MAX)
                } else {
                    u32::MAX
                }
            } else {
                u32::MAX
            };
            ranks[i] = new_r;
            if new_r != u32::MAX {
                heap.push(Reverse((new_r, i)));
            }

            let p = prev[i];
            if p != usize::MAX {
                let pr = self
                    .encoder
                    .get(&piece[p..after])
                    .copied()
                    .unwrap_or(u32::MAX);
                ranks[p] = pr;
                if pr != u32::MAX {
                    heap.push(Reverse((pr, p)));
                }
            }
        }

        let mut cur = 0usize;
        while cur < len {
            let nx = next[cur];
            if let Some(&rank) = self.encoder.get(&piece[cur..nx]) {
                out.push(TokenId(rank));
            }
            cur = nx;
        }
    }
}

type ByteVocabTables = (HashMap<Vec<u8>, u32>, Vec<Vec<u8>>);

fn load_tiktoken_vocab(path: &Path) -> Result<ByteVocabTables, ModelError> {
    let vocab_raw = fs::read_to_string(path).map_err(|source| ModelError::ConfigIo {
        path: path.to_path_buf(),
        source,
    })?;
    let mut encoder: HashMap<Vec<u8>, u32> = HashMap::with_capacity(250_000);
    let mut decoder: Vec<Vec<u8>> = Vec::with_capacity(248_320);

    for (line_no, line) in vocab_raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((b64, rank_str)) = trimmed.split_once(' ') else {
            return Err(ModelError::InvalidShape(format!(
                "malformed tiktoken.model line {}",
                line_no + 1
            )));
        };
        let bytes = decode_base64(b64).map_err(ModelError::InvalidShape)?;
        let rank: u32 = rank_str.parse().map_err(|_| {
            ModelError::InvalidShape(format!("invalid rank on line {}", line_no + 1))
        })?;
        let idx = usize::try_from(rank)
            .map_err(|_| ModelError::InvalidShape("rank overflows usize".into()))?;
        if idx >= decoder.len() {
            decoder.resize(idx + 1, Vec::new());
        }
        decoder[idx].clone_from(&bytes);
        encoder.insert(bytes, rank);
    }
    Ok((encoder, decoder))
}
