//! Exact O(N) Qwen4 pre-tokenizer (`pat_str`) backed by Unicode General Categories (`\p{L}`,
//! `\p{M}`, `\p{N}`, `\s`) plus RFC 4648 base64 decoding for `tiktoken.model`.

use std::sync::OnceLock;

use regex_syntax::hir::{Class, HirKind};

struct CharTables {
    ascii_l: [bool; 128],
    ascii_n: [bool; 128],
    ascii_s: [bool; 128],
    class_l: Vec<(char, char)>,
    class_m: Vec<(char, char)>,
    class_n: Vec<(char, char)>,
    class_s: Vec<(char, char)>,
}

impl CharTables {
    fn build() -> Self {
        let class_l = load_ranges(r"\p{L}");
        let class_m = load_ranges(r"\p{M}");
        let class_n = load_ranges(r"\p{N}");
        let class_s = load_ranges(r"\s");

        let mut ascii_l = [false; 128];
        let mut ascii_n = [false; 128];
        let mut ascii_s = [false; 128];
        for b in 0u8..128 {
            let c = char::from(b);
            let idx = usize::from(b);
            ascii_l[idx] = in_ranges(&class_l, c);
            ascii_n[idx] = in_ranges(&class_n, c);
            ascii_s[idx] = in_ranges(&class_s, c);
        }

        Self {
            ascii_l,
            ascii_n,
            ascii_s,
            class_l,
            class_m,
            class_n,
            class_s,
        }
    }

    #[inline]
    fn is_letter(&self, c: char) -> bool {
        if c.is_ascii() {
            self.ascii_l[c as usize]
        } else {
            in_ranges(&self.class_l, c)
        }
    }

    #[inline]
    fn is_mark(&self, c: char) -> bool {
        !c.is_ascii() && in_ranges(&self.class_m, c)
    }

    #[inline]
    fn is_letter_or_mark(&self, c: char) -> bool {
        self.is_letter(c) || self.is_mark(c)
    }

    #[inline]
    fn is_number(&self, c: char) -> bool {
        if c.is_ascii() {
            self.ascii_n[c as usize]
        } else {
            in_ranges(&self.class_n, c)
        }
    }

    #[inline]
    fn is_space(&self, c: char) -> bool {
        if c.is_ascii() {
            self.ascii_s[c as usize]
        } else {
            in_ranges(&self.class_s, c)
        }
    }

    #[inline]
    fn is_punct_other(&self, c: char) -> bool {
        !self.is_space(c) && !self.is_letter_or_mark(c) && !self.is_number(c)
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

fn tables() -> &'static CharTables {
    static TABLES: OnceLock<CharTables> = OnceLock::new();
    TABLES.get_or_init(CharTables::build)
}

/// Splits `text` into exact Qwen4 / `tiktoken` pre-tokenization pieces matching:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub(crate) fn pretokenize_qwen4<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let t = tables();
    let bytes = text.as_bytes();
    let mut pos = 0usize;
    while pos < text.len() {
        let end = next_piece_end(text, bytes, pos, t);
        out.push(&text[pos..end]);
        pos = end;
    }
}

fn next_piece_end(text: &str, bytes: &[u8], pos: usize, t: &CharTables) -> usize {
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if let Some(end) = match_contraction(bytes, pos) {
        return end;
    }

    let mut chars = text[pos..].char_indices();
    let Some((_, c0)) = chars.next() else {
        return text.len();
    };
    let c0_end = pos + c0.len_utf8();

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    let prefix_ok = c0 != '\r' && c0 != '\n' && !t.is_letter(c0) && !t.is_number(c0);
    if prefix_ok
        && let Some((_, c1)) = chars.clone().next()
        && t.is_letter_or_mark(c1)
    {
        return consume_while(text, c0_end, |c| t.is_letter_or_mark(c));
    }
    if t.is_letter_or_mark(c0) {
        return consume_while(text, c0_end, |c| t.is_letter_or_mark(c));
    }

    // 3. \p{N}
    if t.is_number(c0) {
        return c0_end;
    }

    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    if c0 == ' '
        && let Some((_, c1)) = chars.next()
        && t.is_punct_other(c1)
    {
        let p_end = consume_while(text, c0_end + c1.len_utf8(), |c| t.is_punct_other(c));
        return consume_while(text, p_end, |c| c == '\r' || c == '\n');
    }
    if t.is_punct_other(c0) {
        let p_end = consume_while(text, c0_end, |c| t.is_punct_other(c));
        return consume_while(text, p_end, |c| c == '\r' || c == '\n');
    }

    // 5. \s*[\r\n]+ | 6. \s+(?!\S) | 7. \s+
    let mut ws_end = pos;
    let mut prev_ws_end = pos;
    let mut last_nl_end: Option<usize> = None;
    for (rel, c) in text[pos..].char_indices() {
        if !t.is_space(c) {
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

#[inline]
fn match_contraction(bytes: &[u8], pos: usize) -> Option<usize> {
    if bytes.get(pos).copied() != Some(b'\'') {
        return None;
    }
    let b1 = bytes.get(pos + 1)?.to_ascii_lowercase();
    if matches!(b1, b's' | b't' | b'm' | b'd') {
        return Some(pos + 2);
    }
    let b2 = bytes.get(pos + 2)?.to_ascii_lowercase();
    if matches!((b1, b2), (b'r' | b'v', b'e') | (b'l', b'l')) {
        return Some(pos + 3);
    }
    None
}

#[inline]
fn consume_while<F: Fn(char) -> bool>(text: &str, start: usize, pred: F) -> usize {
    let mut end = start;
    for (rel, c) in text[start..].char_indices() {
        if !pred(c) {
            break;
        }
        end = start + rel + c.len_utf8();
    }
    end
}

/// Decodes standard RFC 4648 base64 (`tiktoken.model` token strings) with zero dependencies.
pub(crate) fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("invalid base64 length {}", bytes.len()));
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let a = b64_val(chunk[0])?;
        let b = b64_val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = b64_val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = b64_val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

#[inline]
fn b64_val(b: u8) -> Result<u8, String> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(format!("invalid base64 byte {b:#x}")),
    }
}

/// Incremental UTF-8 byte decoder buffering incomplete multi-byte characters across streamed tokens.
#[derive(Debug, Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    /// Creates an empty incremental UTF-8 stream decoder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// Pushes raw token bytes and returns any newly completed valid UTF-8 prefix.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                            out.push_str(prefix);
                        }
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(err_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len);
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    /// Flushes any trailing incomplete UTF-8 bytes at end-of-stream using replacement characters.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
