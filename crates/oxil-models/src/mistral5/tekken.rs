//! Native zero-Python Mistral Tekken (`tekken.json` v15) BPE tokenizer.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use oxil_backend::TokenId;
use regex_syntax::hir::{Class, HirKind};
use serde::Deserialize;

use crate::ModelError;
use crate::pretokenize::{Utf8StreamDecoder, decode_base64};

struct TekkenTables {
    letters: Vec<(char, char)>,
    upper_only: Vec<(char, char)>,
    lower_only: Vec<(char, char)>,
    shared_lm: Vec<(char, char)>,
    numbers: Vec<(char, char)>,
    whitespace: Vec<(char, char)>,
}

impl TekkenTables {
    fn build() -> Self {
        Self {
            letters: load_ranges(r"\p{L}"),
            upper_only: load_ranges(r"[\p{Lu}\p{Lt}]"),
            lower_only: load_ranges(r"\p{Ll}"),
            shared_lm: load_ranges(r"[\p{Lm}\p{Lo}\p{M}]"),
            numbers: load_ranges(r"\p{N}"),
            whitespace: load_ranges(r"\s"),
        }
    }

    #[inline]
    fn is_l(&self, c: char) -> bool {
        if c.is_ascii() {
            c.is_ascii_alphabetic()
        } else {
            in_ranges(&self.letters, c)
        }
    }

    #[inline]
    fn is_upper_set(&self, c: char) -> bool {
        if c.is_ascii() {
            c.is_ascii_uppercase()
        } else {
            in_ranges(&self.upper_only, c) || in_ranges(&self.shared_lm, c)
        }
    }

    #[inline]
    fn is_lower_set(&self, c: char) -> bool {
        if c.is_ascii() {
            c.is_ascii_lowercase()
        } else {
            in_ranges(&self.lower_only, c) || in_ranges(&self.shared_lm, c)
        }
    }

    #[inline]
    fn is_n(&self, c: char) -> bool {
        if c.is_ascii() {
            c.is_ascii_digit()
        } else {
            in_ranges(&self.numbers, c)
        }
    }

    #[inline]
    fn is_s(&self, c: char) -> bool {
        if c.is_ascii() {
            c.is_ascii_whitespace()
        } else {
            in_ranges(&self.whitespace, c)
        }
    }

    #[inline]
    fn is_punct_other(&self, c: char) -> bool {
        !self.is_s(c) && !self.is_l(c) && !self.is_n(c)
    }
}

fn load_ranges(pattern: &str) -> Vec<(char, char)> {
    let Ok(hir) = regex_syntax::parse(pattern) else {
        return Vec::new();
    };
    if let HirKind::Class(Class::Unicode(cls)) = hir.into_kind() {
        cls.ranges().iter().map(|r| (r.start(), r.end())).collect()
    } else {
        Vec::new()
    }
}

#[inline]
fn in_ranges(ranges: &[(char, char)], c: char) -> bool {
    ranges
        .binary_search_by(|&(lo, hi)| {
            if c < lo {
                std::cmp::Ordering::Greater
            } else if c > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn tekken_tables() -> &'static TekkenTables {
    static TABLES: OnceLock<TekkenTables> = OnceLock::new();
    TABLES.get_or_init(TekkenTables::build)
}

/// Exact O(N) Tekken v15 pre-tokenizer matching `tekken.json`'s `config.pattern`.
pub(crate) fn pretokenize_tekken<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let t = tekken_tables();
    let mut pos = 0usize;
    while pos < text.len() {
        let Some(c0) = text[pos..].chars().next() else {
            break;
        };
        if t.is_n(c0) {
            // Emit the entire digit run in O(N) chunks (`1..3` leading + `3`-digit groups).
            let mut ends = Vec::new();
            for (rel, c) in text[pos..].char_indices() {
                if t.is_n(c) {
                    ends.push(pos + rel + c.len_utf8());
                } else {
                    break;
                }
            }
            let rem = ends.len() % 3;
            let mut idx = if rem == 0 { 3 } else { rem };
            let mut start = pos;
            while idx <= ends.len() {
                let end = ends[idx - 1];
                out.push(&text[start..end]);
                start = end;
                idx += 3;
            }
            pos = start;
            continue;
        }
        let end = next_tekken_piece(text, pos, t);
        out.push(&text[pos..end]);
        pos = end;
    }
}

fn match_upper_star_lower_plus(text: &str, start: usize, t: &TekkenTables) -> Option<usize> {
    // Greedy [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* followed by [\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    // Track every position where Upper* could stop; choose the longest total match (backtracking
    // shared Lm/Lo/M into Lower+ if needed).
    let mut p = start;
    let mut upper_stops = Vec::new();
    upper_stops.push(p);
    for (rel, c) in text[start..].char_indices() {
        if t.is_upper_set(c) {
            p = start + rel + c.len_utf8();
            upper_stops.push(p);
        } else {
            break;
        }
    }
    for &u_end in upper_stops.iter().rev() {
        let mut l_end = u_end;
        for (rel, c) in text[u_end..].char_indices() {
            if t.is_lower_set(c) {
                l_end = u_end + rel + c.len_utf8();
            } else {
                break;
            }
        }
        if l_end > u_end {
            return Some(l_end);
        }
    }
    None
}

fn match_upper_plus_lower_star(text: &str, start: usize, t: &TekkenTables) -> Option<usize> {
    let mut u_end = start;
    for (rel, c) in text[start..].char_indices() {
        if t.is_upper_set(c) {
            u_end = start + rel + c.len_utf8();
        } else {
            break;
        }
    }
    if u_end == start {
        return None;
    }
    let mut l_end = u_end;
    for (rel, c) in text[u_end..].char_indices() {
        if t.is_lower_set(c) {
            l_end = u_end + rel + c.len_utf8();
        } else {
            break;
        }
    }
    Some(l_end)
}

fn next_tekken_piece(text: &str, pos: usize, t: &TekkenTables) -> usize {
    let mut chars = text[pos..].char_indices();
    let Some((_, c0)) = chars.next() else {
        return text.len();
    };
    let c0_end = pos + c0.len_utf8();
    let prefix_ok = c0 != '\r' && c0 != '\n' && !t.is_l(c0) && !t.is_n(c0);

    // 1. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    if prefix_ok && let Some(end) = match_upper_star_lower_plus(text, c0_end, t) {
        return end;
    }
    if let Some(end) = match_upper_star_lower_plus(text, pos, t) {
        return end;
    }

    // 2. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    if prefix_ok && let Some(end) = match_upper_plus_lower_star(text, c0_end, t) {
        return end;
    }
    if let Some(end) = match_upper_plus_lower_star(text, pos, t) {
        return end;
    }

    // 3. \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
    if t.is_n(c0) {
        let mut digit_ends = Vec::new();
        for (rel, c) in text[pos..].char_indices() {
            if t.is_n(c) {
                digit_ends.push(pos + rel + c.len_utf8());
            } else {
                break;
            }
        }
        let rem = digit_ends.len() % 3;
        let take = if rem == 0 { 3 } else { rem };
        return digit_ends[take - 1];
    }

    // 4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
    if c0 == ' '
        && let Some((_, c1)) = chars.next()
        && t.is_punct_other(c1)
    {
        let mut end = c0_end + c1.len_utf8();
        let run_start = end;
        for (rel, c) in text[run_start..].char_indices() {
            if t.is_punct_other(c) {
                end = run_start + rel + c.len_utf8();
            } else {
                break;
            }
        }
        let tail_start = end;
        for (rel, c) in text[tail_start..].char_indices() {
            if c == '\r' || c == '\n' || c == '/' {
                end = tail_start + rel + c.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }
    if t.is_punct_other(c0) {
        let mut end = c0_end;
        let run_start = end;
        for (rel, c) in text[run_start..].char_indices() {
            if t.is_punct_other(c) {
                end = run_start + rel + c.len_utf8();
            } else {
                break;
            }
        }
        let tail_start = end;
        for (rel, c) in text[tail_start..].char_indices() {
            if c == '\r' || c == '\n' || c == '/' {
                end = tail_start + rel + c.len_utf8();
            } else {
                break;
            }
        }
        return end;
    }

    // 5. \s*[\r\n]+ | 6. \s+(?!\S) | 7. \s+
    let mut ws_end = pos;
    let mut prev_ws_end = pos;
    let mut last_nl_end: Option<usize> = None;
    for (rel, c) in text[pos..].char_indices() {
        if !t.is_s(c) {
            break;
        }
        prev_ws_end = ws_end;
        ws_end = pos + rel + c.len_utf8();
        if c == '\r' || c == '\n' {
            last_nl_end = Some(ws_end);
        }
    }
    if let Some(nl_end) = last_nl_end {
        return nl_end;
    }
    if ws_end < text.len() && prev_ws_end > pos {
        return prev_ws_end;
    }
    ws_end.max(c0_end)
}

#[derive(Debug, Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecialEntry>,
}

#[derive(Debug, Deserialize)]
struct TekkenConfig {
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct TekkenVocabEntry {
    rank: usize,
    token_bytes: String,
}

#[derive(Debug, Deserialize)]
struct TekkenSpecialEntry {
    rank: usize,
    token_str: String,
    #[serde(default)]
    is_control: bool,
}

/// Native Rust Mistral Tekken (`tekken.json` v15) BPE tokenizer.
pub struct TekkenTokenizer {
    /// Maps raw token bytes -> BPE rank (`0..num_bpe_tokens`); token ID is `num_special + rank`.
    bpe_ranks: HashMap<Vec<u8>, u32>,
    /// Token ID -> raw bytes (`0..vocab_size`).
    decoder: Vec<Vec<u8>>,
    /// Control/special flag per token ID (`0..num_special`).
    is_control: Vec<bool>,
    /// Number of leading special tokens (`1000` on v15).
    num_special_tokens: u32,
    /// Map of special token string -> token ID (`<s>`, `</s>`, `[INST]`, `[THINK]`, etc.).
    special_map: HashMap<String, TokenId>,
}

impl TekkenTokenizer {
    /// Loads `tekken.json` (or falls back to HuggingFace `tokenizer.json` for MLX `mistral_large5`
    /// checkpoints, or embedded `tokenizer.ggml.tokens` for GGUF v3 checkpoints).
    pub fn load(model_dir: &Path) -> Result<Self, ModelError> {
        if super::config_gguf::is_gguf_mistral5_path(model_dir) {
            let cat = crate::gguf::GgufCatalog::open(model_dir)?;
            return Self::from_gguf(cat.primary());
        }
        let path = model_dir.join("tekken.json");
        if !path.is_file() {
            let hf_path = model_dir.join("tokenizer.json");
            if hf_path.is_file() {
                return Self::load_from_hf_tokenizer_json(&hf_path);
            }
        }
        let raw =
            fs::read_to_string(&path).map_err(|source| ModelError::ConfigIo { path, source })?;
        let parsed: TekkenFile = serde_json::from_str(&raw)?;
        let num_special = parsed.config.default_num_special_tokens;
        let vocab_size = parsed.config.default_vocab_size;
        let num_bpe = vocab_size.saturating_sub(num_special);

        let mut decoder = vec![Vec::new(); vocab_size];
        let mut is_control = vec![false; num_special];
        let mut special_map = HashMap::with_capacity(num_special);

        for sp in parsed.special_tokens {
            if sp.rank < num_special {
                decoder[sp.rank] = sp.token_str.as_bytes().to_vec();
                is_control[sp.rank] = sp.is_control;
                let id = u32::try_from(sp.rank)
                    .map_err(|_| ModelError::InvalidShape("special rank overflows u32".into()))?;
                special_map.insert(sp.token_str, TokenId(id));
            }
        }

        let mut bpe_ranks = HashMap::with_capacity(num_bpe);
        for entry in parsed.vocab {
            if entry.rank >= num_bpe {
                continue;
            }
            let bytes = decode_base64(&entry.token_bytes)
                .map_err(|e| ModelError::UnsupportedFormat(format!("tekken base64: {e}")))?;
            let rank_u32 = u32::try_from(entry.rank)
                .map_err(|_| ModelError::InvalidShape("tekken rank overflows u32".into()))?;
            decoder[num_special + entry.rank].clone_from(&bytes);
            bpe_ranks.insert(bytes, rank_u32);
        }

        let num_special_u32 = u32::try_from(num_special)
            .map_err(|_| ModelError::InvalidShape("num_special overflows u32".into()))?;
        Ok(Self {
            bpe_ranks,
            decoder,
            is_control,
            num_special_tokens: num_special_u32,
            special_map,
        })
    }

    fn load_from_hf_tokenizer_json(path: &Path) -> Result<Self, ModelError> {
        let hf = crate::tokenizer_hf::load_hf_tokenizer_json(path)?;
        let mut vocab_size = hf.decoder.len();
        for &id in hf.added_tokens.keys() {
            vocab_size = vocab_size.max(id + 1);
        }
        let mut decoder = hf.decoder;
        if decoder.len() < vocab_size {
            decoder.resize(vocab_size, Vec::new());
        }
        let mut is_control = vec![false; vocab_size];
        let mut special_map = HashMap::with_capacity(hf.added_tokens.len());
        for (&id, content) in &hf.added_tokens {
            if id < vocab_size {
                decoder[id] = content.as_bytes().to_vec();
                is_control[id] = true;
            }
            if let Ok(id_u32) = u32::try_from(id) {
                special_map.insert(content.clone(), TokenId(id_u32));
            }
        }
        // Detect Tekken leading special offset (`1000` on v15) from byte `0x00`'s token ID.
        let num_special_u32 = hf.encoder.get(&vec![0u8]).copied().unwrap_or(0u32);
        let mut bpe_ranks = HashMap::with_capacity(hf.encoder.len());
        for (bytes, id) in hf.encoder {
            let idx = id as usize;
            if idx < is_control.len() && is_control[idx] {
                continue;
            }
            if let Some(rank) = id.checked_sub(num_special_u32) {
                bpe_ranks.insert(bytes, rank);
            }
        }
        Ok(Self {
            bpe_ranks,
            decoder,
            is_control,
            num_special_tokens: num_special_u32,
            special_map,
        })
    }

    /// Loads a Tekken v15 BPE tokenizer directly from GGUF v3 `tokenizer.ggml.tokens` metadata
    /// (zero external `tekken.json` or `tokenizer.json` required).
    pub fn from_gguf(gguf: &crate::gguf::GgufFile) -> Result<Self, ModelError> {
        let tokens = gguf
            .get_string_array("tokenizer.ggml.tokens")?
            .ok_or_else(|| ModelError::MissingWeight("tokenizer.ggml.tokens".to_owned()))?;
        let token_types = gguf.get_i32_array("tokenizer.ggml.token_type")?;
        let vocab_size = tokens.len();
        let u2b = crate::tokenizer_hf::build_gpt2_unicode_to_byte();

        let mut decoder = Vec::with_capacity(vocab_size);
        let mut is_control = vec![false; vocab_size];
        let mut special_map = HashMap::new();
        let mut raw_entries: Vec<(u32, Vec<u8>)> = Vec::with_capacity(vocab_size);
        let mut byte_zero_id: Option<u32> = None;

        for (idx, sym) in tokens.into_iter().enumerate() {
            let id = u32::try_from(idx)
                .map_err(|_| ModelError::InvalidShape("GGUF token index overflows u32".into()))?;
            let ty = token_types
                .as_ref()
                .and_then(|v| v.get(idx).copied())
                .unwrap_or(1);
            // GGUF token_type: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
            let is_special = ty == 3 || ty == 4 || ty == 2 || ty == 5;
            if is_special {
                is_control[idx] = true;
                decoder.push(sym.as_bytes().to_vec());
                special_map.insert(sym, TokenId(id));
            } else {
                let bytes = crate::tokenizer_hf::decode_gpt2_byte_level(&sym, &u2b)?;
                if bytes.len() == 1 && bytes[0] == 0 && byte_zero_id.is_none() {
                    byte_zero_id = Some(id);
                }
                decoder.push(bytes.clone());
                raw_entries.push((id, bytes));
            }
        }

        let num_special_u32 = byte_zero_id.unwrap_or(0);
        let mut bpe_ranks = HashMap::with_capacity(raw_entries.len());
        for (id, bytes) in raw_entries {
            if let Some(rank) = id.checked_sub(num_special_u32) {
                bpe_ranks.insert(bytes, rank);
            }
        }
        Ok(Self {
            bpe_ranks,
            decoder,
            is_control,
            num_special_tokens: num_special_u32,
            special_map,
        })
    }

    /// Total vocabulary size (`262144`).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    /// Resolves a special/control token name (e.g. `"[INST]"`, `"[THINK]"`, `"</s>"`).
    #[must_use]
    pub fn special_id(&self, name: &str) -> Option<TokenId> {
        self.special_map.get(name).copied()
    }

    /// BOS token ID (`<s>` = `1`).
    #[must_use]
    pub fn bos_id(&self) -> TokenId {
        self.special_id("<s>").unwrap_or(TokenId(1))
    }

    /// EOS token ID (`</s>` = `2`).
    #[must_use]
    pub fn eos_id(&self) -> TokenId {
        self.special_id("</s>").unwrap_or(TokenId(2))
    }

    /// Returns `true` when `token` is an EOS stop token (`</s>`).
    #[must_use]
    pub fn is_eos(&self, token: TokenId) -> bool {
        token == self.eos_id()
    }

    /// Encodes ordinary text (never interpreting special control tokens inside user text).
    #[must_use]
    pub fn encode_ordinary(&self, text: &str) -> Vec<TokenId> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut pieces = Vec::new();
        pretokenize_tekken(text, &mut pieces);
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        for piece in pieces {
            self.encode_bpe_piece(piece.as_bytes(), &mut out);
        }
        out
    }

    /// Encodes a single BPE piece into `TokenId`s (`O(L log L)` doubly-linked list + min-heap).
    fn encode_bpe_piece(&self, bytes: &[u8], out: &mut Vec<TokenId>) {
        let len = bytes.len();
        if len == 0 {
            return;
        }
        if let Some(&rank) = self.bpe_ranks.get(bytes) {
            out.push(TokenId(self.num_special_tokens + rank));
            return;
        }
        if len == 1 {
            out.push(TokenId(self.num_special_tokens + u32::from(bytes[0])));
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
            if let Some(&r) = self.bpe_ranks.get(&bytes[i..i + 2]) {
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
                    self.bpe_ranks
                        .get(&bytes[i..after2])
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
                    .bpe_ranks
                    .get(&bytes[p..after])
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
            let slice = &bytes[cur..nx];
            if let Some(&rank) = self.bpe_ranks.get(slice) {
                out.push(TokenId(self.num_special_tokens + rank));
            } else {
                for &b in slice {
                    out.push(TokenId(self.num_special_tokens + u32::from(b)));
                }
            }
            cur = nx;
        }
    }

    /// Decodes token IDs into UTF-8 text (`skip_control` omits control tokens like `<s>`/`</s>`).
    #[must_use]
    pub fn decode(&self, ids: &[TokenId], skip_control: bool) -> String {
        let mut dec = Utf8StreamDecoder::new();
        let mut out = String::new();
        for &id in ids {
            let idx = id.0 as usize;
            if skip_control && idx < self.is_control.len() && self.is_control[idx] {
                continue;
            }
            if let Some(bytes) = self.decoder.get(idx) {
                out.push_str(&dec.push_bytes(bytes));
            }
        }
        out.push_str(&dec.finish());
        out
    }

    /// Raw bytes for one token ID (used by streaming decoders).
    #[must_use]
    pub fn token_bytes(&self, id: TokenId) -> &[u8] {
        self.decoder.get(id.0 as usize).map_or(&[], Vec::as_slice)
    }

    /// Returns `true` if `id` is a control special token.
    #[must_use]
    pub fn is_control_token(&self, id: TokenId) -> bool {
        self.is_control.get(id.0 as usize).copied().unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenizer_splits_digits_right_to_left_and_camel_case() {
        let mut out = Vec::new();
        pretokenize_tekken("HelloWorld 1234567 café!", &mut out);
        assert_eq!(
            out,
            vec!["Hello", "World", " ", "1", "234", "567", " café", "!"]
        );
    }

    #[test]
    fn pretokenizer_handles_space_followed_by_multi_punct_and_utf8() {
        let mut out = Vec::new();
        pretokenize_tekken(" ... --- ```é ```rust", &mut out);
        assert_eq!(out, vec![" ...", " ---", " ```", "é", " ```", "rust"]);
    }
}
