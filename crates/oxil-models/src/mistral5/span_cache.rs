//! Exact sampled-token span cache for Mistral 5 (`NemoChonk`) multi-turn `HotLive` parity.
//!
//! Under `temperature > 0` (e.g. Mistral Vibe `temp = 1.0`), a model can sample a non-canonical
//! BPE split (e.g. `[" ", "the"]` instead of `[" the"]`) that decodes to valid UTF-8 yet would
//! re-encode differently through greedy `TekkenTokenizer::encode_ordinary`. A single differing
//! token anywhere inside a 15K-token `<think>` block breaks `HotLive` exact-prefix matching.
//!
//! [`M5ExactSpanCache`] retains a small bounded ring of recently generated `(blake3, byte_len) ->
//! Vec<TokenId>` spans (for `[THINK]` bodies, visible assistant text, and raw `[ARGS]` JSON
//! payloads). When the next turn echoes the byte-identical string back, prompt encoding replays
//! the exact sampled token IDs already resident in Metal KV cache.

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

use oxil_backend::TokenId;

use crate::mistral5::tekken::TekkenTokenizer;

const MAX_CACHED_SPANS: usize = 256;
const MAX_SPAN_TOKENS: usize = 65_536;

fn m5_span_cache_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("OXIL_M5_SPAN_CACHE").map_or(true, |v| {
            let s = v.trim();
            !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off"))
        })
    })
}

struct CachedSpan {
    hash: [u8; 32],
    byte_len: usize,
    tokens: Vec<TokenId>,
}

/// Thread-safe bounded ring mapping exact decoded assistant text spans back to the raw
/// sampled [`TokenId`] sequence already committed in Metal KV cache.
#[derive(Default)]
pub struct M5ExactSpanCache {
    entries: Mutex<VecDeque<CachedSpan>>,
}

impl M5ExactSpanCache {
    /// Creates an empty span cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Mutex::new(VecDeque::new()),
        }
    }

    /// Inserts an explicit `(text, tokens)` exact-replay mapping (bounded by `MAX_SPAN_TOKENS`).
    pub fn insert(&self, text: &str, tokens: &[TokenId]) {
        if text.is_empty() || tokens.is_empty() || tokens.len() > MAX_SPAN_TOKENS {
            return;
        }
        let hash = *blake3::hash(text.as_bytes()).as_bytes();
        let byte_len = text.len();
        let mut ring = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pos) = ring
            .iter()
            .position(|e| e.byte_len == byte_len && e.hash == hash)
        {
            ring.remove(pos);
        }
        if ring.len() >= MAX_CACHED_SPANS {
            ring.pop_front();
        }
        ring.push_back(CachedSpan {
            hash,
            byte_len,
            tokens: tokens.to_vec(),
        });
    }

    /// Looks up the exact sampled [`TokenId`]s for `text`, returning `None` on a miss.
    #[must_use]
    pub fn lookup(&self, text: &str) -> Option<Vec<TokenId>> {
        if text.is_empty() || !m5_span_cache_enabled() {
            return None;
        }
        let hash = *blake3::hash(text.as_bytes()).as_bytes();
        let byte_len = text.len();
        let ring = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ring.iter()
            .rev()
            .find(|e| e.byte_len == byte_len && e.hash == hash)
            .map(|e| e.tokens.clone())
    }

    /// Extracts and records `[THINK]` body, visible content, and raw `[ARGS]` JSON token spans
    /// from one completed Mistral 5 decode sequence (`generated`, with or without trailing `</s>`).
    pub fn record_completion(&self, tok: &TekkenTokenizer, generated: &[u32]) {
        if !m5_span_cache_enabled() {
            return;
        }
        let eos = tok.eos_id().0;
        let trimmed = if generated.last().copied() == Some(eos) {
            &generated[..generated.len() - 1]
        } else {
            generated
        };
        if trimmed.is_empty() {
            return;
        }

        let think_open = tok.special_id("[THINK]").map_or(34, |t| t.0);
        let think_close = tok.special_id("[/THINK]").map_or(35, |t| t.0);
        let tool_calls_tok = tok.special_id("[TOOL_CALLS]").map_or(9, |t| t.0);
        let args_tok = tok.special_id("[ARGS]").map_or(32, |t| t.0);

        let after_think = if trimmed.first().copied() == Some(think_open) {
            if let Some(rel_close) = trimmed[1..].iter().position(|&t| t == think_close) {
                let think_slice = &trimmed[1..=rel_close];
                let tail = &trimmed[rel_close + 2..];
                if !think_slice.contains(&think_open) && !tail.contains(&think_open) {
                    self.record_plain_slice(tok, think_slice, false);
                }
                tail
            } else {
                // Unclosed `[THINK]` (e.g. hit max_tokens): still cache inner reasoning body.
                if !trimmed[1..].contains(&think_open) {
                    self.record_plain_slice(tok, &trimmed[1..], false);
                }
                return;
            }
        } else {
            trimmed
        };

        if after_think.is_empty() {
            return;
        }

        let first_tc = after_think
            .iter()
            .position(|&t| t == tool_calls_tok)
            .unwrap_or(after_think.len());
        if first_tc > 0 {
            self.record_plain_slice(tok, &after_think[..first_tc], false);
        }

        let mut cursor = first_tc;
        while cursor < after_think.len() {
            let seg_start = cursor + 1;
            let seg_end = after_think[seg_start..]
                .iter()
                .position(|&t| t == tool_calls_tok)
                .map_or(after_think.len(), |rel| seg_start + rel);
            let seg = &after_think[seg_start..seg_end];
            if let Some(args_pos) = seg.iter().position(|&t| t == args_tok) {
                self.record_plain_slice(tok, &seg[args_pos + 1..], true);
            }
            cursor = seg_end;
        }
    }

    fn record_plain_slice(&self, tok: &TekkenTokenizer, raw: &[u32], require_trimmed: bool) {
        if raw.is_empty() || raw.len() > MAX_SPAN_TOKENS {
            return;
        }
        let tids: Vec<TokenId> = raw.iter().copied().map(TokenId).collect();
        if tids.iter().any(|&id| tok.is_control_token(id)) {
            return;
        }
        let decoded = tok.decode(&tids, false);
        if decoded.is_empty() {
            return;
        }
        if require_trimmed && decoded != decoded.trim() {
            return;
        }
        // Only cache spans where `temp > 0` sampling actually diverged from canonical BPE;
        // canonical spans round-trip identically via `encode_ordinary` with zero ring churn.
        if tok.encode_ordinary(&decoded) == tids {
            return;
        }
        self.insert(&decoded, &tids);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_lookup_and_ring_eviction_preserve_exact_tokens() {
        let cache = M5ExactSpanCache::new();
        let non_canonical = vec![TokenId(100), TokenId(101), TokenId(102)];
        cache.insert("hello world", &non_canonical);
        assert_eq!(cache.lookup("hello world"), Some(non_canonical.clone()));
        assert_eq!(cache.lookup("hello world!"), None);
        assert_eq!(cache.lookup(""), None);

        // Ring caps at `MAX_CACHED_SPANS` by evicting oldest entries first.
        let total = u32::try_from(MAX_CACHED_SPANS).unwrap_or(64) + 5;
        for i in 0u32..total {
            cache.insert(&format!("span_{i}"), &[TokenId(200 + i)]);
        }
        assert_eq!(cache.lookup("hello world"), None);
        assert_eq!(cache.lookup("span_0"), None);
        assert_eq!(
            cache.lookup(&format!("span_{}", total - 1)),
            Some(vec![TokenId(200 + total - 1)])
        );
    }
}
