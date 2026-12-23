//! Bounded Blake3-keyed per-turn token cache and safe BPE-boundary `PromptTokenCache`
//! eliminating redundant BPE re-encoding across multi-turn and edited long prompts.

use std::collections::HashMap;
use std::mem::size_of;

use oxil_backend::TokenId;
use serde_json::Value;

use crate::chat_template::{
    ChatMessage, EncodeSegment, ReasoningEffort, push_turn_chunks,
    render_qwen4_turn_segments_with_tools,
};
use crate::tokenizer::Qwen4Tokenizer;

const MAX_CACHED_TURNS: usize = 512;
const MAX_CACHED_TOKENS: usize = 2_000_000;
const LARGE_TURN_FALLBACK_BYTES: usize = 4_096;
const PROMPT_CACHE_MAX_ENTRIES: usize = 16;
const PROMPT_CACHE_MAX_TOKENS: usize = 2_000_000;
const PROMPT_CACHE_MAX_BYTES: usize = 48 * 1024 * 1024;
const BPE_CUT_STRIDE_BYTES: usize = 32 * 1024;

type CutPoint = (usize, usize);

struct PromptEntry {
    text: String,
    sp: bool,
    tokens: Vec<TokenId>,
    cuts: Vec<CutPoint>,
    approx_bytes: usize,
    last_used: u64,
}

/// Bounded LRU prompt-prefix token cache (`16` entries, `<= 2M` tokens / `<= 48 MiB`) reusing
/// unchanged prefix tokens at provably safe BPE and special-token boundaries (`100%` bit-exact).
#[derive(Default)]
pub struct PromptTokenCache {
    entries: Vec<PromptEntry>,
    total_tokens: usize,
    total_bytes: usize,
    clock: u64,
    hits: u64,
    misses: u64,
}

impl PromptTokenCache {
    /// Creates an empty prompt-prefix token cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Cumulative `(hits, misses)` counters.
    #[cfg_attr(not(test), allow(dead_code))]
    #[must_use]
    pub const fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    /// Encodes `text` bit-identically to [`Qwen4Tokenizer::encode_segment`].
    pub fn encode_segment(&mut self, tok: &Qwen4Tokenizer, text: &str, sp: bool) -> Vec<TokenId> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_segment_into(tok, text, sp, &mut out);
        out
    }

    /// Appends encoded token IDs for `text` into `out`, reusing safe cached prefix spans.
    pub fn encode_segment_into(
        &mut self,
        tok: &Qwen4Tokenizer,
        text: &str,
        sp: bool,
        out: &mut Vec<TokenId>,
    ) {
        if text.is_empty() {
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        let (tick, nb) = (self.clock, text.as_bytes());
        if let Some(e) = self
            .entries
            .iter_mut()
            .find(|e| e.sp == sp && e.text.as_bytes() == nb)
        {
            e.last_used = tick;
            self.hits += 1;
            out.extend_from_slice(&e.tokens);
            return;
        }
        // Deepest verified safe cut with mandatory right-byte check `nb.get(end) == cb.get(end)`.
        let best = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.sp == sp && !e.cuts.is_empty())
            .filter_map(|(i, e)| {
                let cb = e.text.as_bytes();
                let lcp = cb.iter().zip(nb).take_while(|(x, y)| x == y).count();
                e.cuts
                    .iter()
                    .rev()
                    .copied()
                    .find(|&(end, t)| end <= lcp && t > 0 && nb.get(end) == cb.get(end))
                    .map(|c| (i, c))
            })
            .max_by_key(|&(_, (b, _))| b);
        let start = out.len();
        if let Some((i, (b_end, t_end))) = best {
            self.entries[i].last_used = tick;
            self.hits += 1;
            out.extend_from_slice(&self.entries[i].tokens[..t_end]);
            tok.encode_segment_into(&text[b_end..], sp, out);
        } else {
            self.misses += 1;
            tok.encode_segment_into(text, sp, out);
        }
        let tokens = out[start..].to_vec();
        let cuts = collect_safe_cuts(tok, nb, &tokens);
        let approx_bytes =
            text.len() + tokens.len() * size_of::<TokenId>() + cuts.len() * size_of::<CutPoint>();
        if tokens.len() > PROMPT_CACHE_MAX_TOKENS || approx_bytes > PROMPT_CACHE_MAX_BYTES {
            return;
        }
        self.total_tokens += tokens.len();
        self.total_bytes += approx_bytes;
        self.entries.push(PromptEntry {
            text: text.to_owned(),
            sp,
            tokens,
            cuts,
            approx_bytes,
            last_used: tick,
        });
        while self.entries.len() > PROMPT_CACHE_MAX_ENTRIES
            || self.total_tokens > PROMPT_CACHE_MAX_TOKENS
            || self.total_bytes > PROMPT_CACHE_MAX_BYTES
        {
            let Some((v, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            else {
                break;
            };
            let rm = self.entries.swap_remove(v);
            self.total_tokens = self.total_tokens.saturating_sub(rm.tokens.len());
            self.total_bytes = self.total_bytes.saturating_sub(rm.approx_bytes);
        }
    }
}

/// Safe interior BPE boundary for BOTH `Qwen4` and `O200k`:
/// ASCII alnum followed by `' '`, OR `'\n'` followed by ASCII alpha.
#[inline]
pub(crate) fn is_safe_bpe_cut(bytes: &[u8], pos: usize) -> bool {
    pos > 0
        && pos < bytes.len()
        && ((bytes[pos - 1].is_ascii_alphanumeric() && bytes[pos] == b' ')
            || (bytes[pos - 1] == b'\n' && bytes[pos].is_ascii_alphabetic()))
}

fn collect_safe_cuts(tok: &Qwen4Tokenizer, bytes: &[u8], tokens: &[TokenId]) -> Vec<CutPoint> {
    let stride = if bytes.len() <= 65_536 {
        4_096
    } else {
        BPE_CUT_STRIDE_BYTES
    };
    let (mut cuts, mut pos, mut last) = (Vec::new(), 0usize, 0usize);
    for (idx, &t) in tokens.iter().enumerate() {
        let tb = tok.token_bytes(t);
        let next = pos.saturating_add(tb.len());
        if next > bytes.len() || &bytes[pos..next] != tb {
            return Vec::new();
        }
        pos = next;
        if pos < bytes.len()
            && ((tok.is_special(t) && pos > last)
                || (pos - last >= stride && is_safe_bpe_cut(bytes, pos)))
        {
            cuts.push((pos, idx + 1));
            last = pos;
        }
    }
    if pos == bytes.len() { cuts } else { Vec::new() }
}

/// Bounded LRU per-turn token cache backed by [`PromptTokenCache`] for large edited turns (`> 4096` bytes).
#[derive(Default)]
pub struct TurnTokenCache {
    entries: HashMap<[u8; 32], (Vec<TokenId>, u64)>,
    prompt_cache: PromptTokenCache,
    total_tokens: usize,
    clock: u64,
    hits: u64,
    misses: u64,
}

impl TurnTokenCache {
    /// Creates an empty per-turn token cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Cumulative `(hits, misses)` counters.
    #[must_use]
    pub const fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    /// Encodes `messages` and `tools` into semantic chunks bit-identical to
    /// [`crate::chunk_qwen4_chat_with_tools`], reusing unchanged turns and safe prefixes.
    pub fn chunk_chat_with_tools(
        &mut self,
        tok: &Qwen4Tokenizer,
        messages: &[ChatMessage],
        tools: &[Value],
        effort: ReasoningEffort,
        max_chunk_tokens: usize,
    ) -> Vec<Vec<TokenId>> {
        let cap = max_chunk_tokens.max(512);
        let turns = render_qwen4_turn_segments_with_tools(messages, tools, effort, true);
        let mut chunks = Vec::with_capacity(turns.len());
        for segs in &turns {
            let key = hash_segments(segs);
            self.clock = self.clock.wrapping_add(1);
            let tick = self.clock;
            if let Some((toks, last)) = self.entries.get_mut(&key) {
                *last = tick;
                self.hits += 1;
                if !toks.is_empty() {
                    push_turn_chunks(toks, cap, &mut chunks);
                }
                continue;
            }
            self.misses += 1;
            let mut ids = Vec::new();
            for s in segs {
                if s.text.len() > LARGE_TURN_FALLBACK_BYTES {
                    self.prompt_cache
                        .encode_segment_into(tok, &s.text, s.allow_special, &mut ids);
                } else {
                    tok.encode_segment_into(&s.text, s.allow_special, &mut ids);
                }
            }
            if !ids.is_empty() {
                push_turn_chunks(&ids, cap, &mut chunks);
            }
            let len = ids.len();
            if len <= MAX_CACHED_TOKENS {
                if let Some((prev, _)) = self.entries.insert(key, (ids, tick)) {
                    self.total_tokens = self.total_tokens.saturating_sub(prev.len());
                }
                self.total_tokens += len;
                while self.entries.len() > MAX_CACHED_TURNS || self.total_tokens > MAX_CACHED_TOKENS
                {
                    let Some((&k, _)) = self.entries.iter().min_by_key(|(_, (_, ts))| *ts) else {
                        break;
                    };
                    if let Some((rm, _)) = self.entries.remove(&k) {
                        self.total_tokens = self.total_tokens.saturating_sub(rm.len());
                    }
                }
            }
        }
        chunks
    }
}

fn hash_segments(segs: &[EncodeSegment]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&(u64::try_from(segs.len()).unwrap_or(0)).to_le_bytes());
    for s in segs {
        h.update(&[u8::from(s.allow_special)]);
        h.update(&(u64::try_from(s.text.len()).unwrap_or(0)).to_le_bytes());
        h.update(s.text.as_bytes());
    }
    *h.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::{Map, Value, json};

    use super::{PromptTokenCache, hash_segments, is_safe_bpe_cut};
    use crate::ModelError;
    use crate::chat_template::EncodeSegment;
    use crate::tokenizer::Qwen4Tokenizer;

    static TMP_ID: AtomicU64 = AtomicU64::new(0);

    fn build_fuzz_tok(o200k: bool) -> Result<Qwen4Tokenizer, ModelError> {
        let (mut tbl, mut ex) = (['\0'; 256], 0u32);
        for b in 0u8..=255u8 {
            tbl[usize::from(b)] = if matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                char::from(b)
            } else {
                ex += 1;
                char::from_u32(255 + ex).unwrap_or('?')
            };
        }
        let b2s = |bs: &[u8]| bs.iter().map(|&b| tbl[usize::from(b)]).collect::<String>();
        let mut vocab: Map<String, Value> = (0u8..=255u8).map(|b| (b2s(&[b]), b.into())).collect();
        let merges = "he;ll;lo;hello; w; wo; world; the;'s;'re;'t;don;don't;12;123;45;456;  ;   ;.\n;\n\n;:\n;:\n/;foo; alpha; it's";
        for (i, m) in merges.split(';').enumerate() {
            vocab.insert(b2s(m.as_bytes()), (256 + i).into());
        }
        let (rank, pat) = (vocab.len(), if o200k { r"\p{N}{1,3}" } else { r"\p{N}" });
        let added: Vec<Value> = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|eot_id|>"]
            .iter()
            .enumerate()
            .map(|(i, s)| json!({"id": rank + i, "content": s}))
            .collect();
        let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("oxil_ptc_{}_{id}", std::process::id()));
        let _ = (fs::remove_dir_all(&dir), fs::create_dir_all(&dir));
        let doc = json!({"model": {"type": "BPE", "vocab": vocab}, "added_tokens": added, "pre_tokenizer": {"type": "Split", "pattern": {"Regex": pat}}});
        let _ = fs::write(dir.join("tokenizer.json"), doc.to_string());
        let tok = Qwen4Tokenizer::load(&dir);
        let _ = fs::remove_dir_all(&dir);
        tok
    }

    fn run_edits(
        tok: &Qwen4Tokenizer,
        mut cur: String,
        n: usize,
        mut rng: u64,
        c: &mut PromptTokenCache,
    ) {
        let snips: Vec<&str> = " edited;'s;'re;123;   ;\nalpha;\n/s; 🚀🔥; café;<|im_end|>;<|eot_id|>;don't ;\n\n;a\u{0301}; 456 ;X".split(';').collect();
        assert_eq!(
            c.encode_segment(tok, &cur, true),
            tok.encode_segment(&cur, true)
        );
        for step in 0..n {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let (r, sp) = (
                usize::try_from(rng & 0xFFFF_FFFF).unwrap_or(0),
                step % 5 != 0,
            );
            let mut pos = match step % 4 {
                0 => r % 96,
                1 => (cur.len() / 2).saturating_sub(256) + (r % 512),
                2 => cur.len().saturating_sub(256) + (r % 256),
                _ => r % cur.len().max(1),
            }
            .min(cur.len());
            while pos > 0 && !cur.is_char_boundary(pos) {
                pos -= 1;
            }
            let mut del = (pos + (r % 12)).min(cur.len());
            while del < cur.len() && !cur.is_char_boundary(del) {
                del += 1;
            }
            let ed = format!(
                "{}{}{}",
                &cur[..pos],
                snips[(r >> 16) % snips.len()],
                &cur[del..]
            );
            assert_eq!(c.encode_segment(tok, &ed, sp), tok.encode_segment(&ed, sp));
            if step % 3 == 0 {
                cur = ed;
            }
        }
    }

    #[test]
    fn segment_hash_and_safe_bpe_cut_boundaries() {
        let h = |sp, first: &str, rest: &str| {
            let s0 = if sp {
                EncodeSegment::special(first)
            } else {
                EncodeSegment::data(first)
            };
            hash_segments(&[s0, EncodeSegment::data(rest)])
        };
        assert_ne!(
            h(true, "<|im_start|>", "hi"),
            h(false, "<|im_start|>", "hi")
        );
        assert_ne!(h(true, "<|im_start|>", "hi"), h(true, "<|im_start|>h", "i"));
        assert_eq!(h(true, "<|im_start|>", "hi"), h(true, "<|im_start|>", "hi"));
        assert!(is_safe_bpe_cut(b"foo bar", 3) && is_safe_bpe_cut(b"x\nalpha", 2));
        assert!(!is_safe_bpe_cut(b"x\n/slash", 2) && !is_safe_bpe_cut(b"foo's", 3));
    }

    #[test]
    fn prompt_token_cache_500_edit_fuzz_qwen4_and_o200k_bit_identical() -> Result<(), ModelError> {
        let u = "hello world! don't stop; they're 123456 789 🚀 café e\u{0301}  foo:\nalpha.\n";
        let mk = |k| {
            format!(
                "{}<|im_end|>\n<|im_start|>user\n{}<|eot_id|>tail 999 it's 🚀",
                u.repeat(k),
                u.repeat(k)
            )
        };
        for (o200k, seed) in [
            (false, 0xCAFE_BABE_1234_5678u64),
            (true, 0xDEAD_BEEF_8765_4321),
        ] {
            let (tok, mut cache) = (build_fuzz_tok(o200k)?, PromptTokenCache::new());
            run_edits(&tok, mk(80), 480, seed, &mut cache);
            run_edits(&tok, mk(450), 20, seed ^ 0x55AA_55AA, &mut cache);
            assert!(cache.stats().0 > 0);
        }
        Ok(())
    }
}
