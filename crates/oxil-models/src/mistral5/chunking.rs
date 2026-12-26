//! Deterministic position-only prompt chunking and model fingerprinting for Mistral 5
//! (`NemoChonk`) `M5S1` NVMe prefix caching and HYPIC-M5 mid-edit stitching.

use std::fs;
use std::path::Path;

use crate::mistral5::{Mistral5Config, Mistral5KvMode};

/// Minimum allowed chunk size in tokens.
pub const MIN_M5_CHUNK_TOKENS: usize = 512;
/// Early fixed grid boundary so 1K..4K prompts also benefit from NVMe prefix caching while
/// preserving strict prefix-grid invariance (`chunks(P)` is always a prefix of `chunks(P + S)`).
const EARLY_GRID_BOUNDARY: usize = 1024;

/// A deterministic chunk span with both chained prefix hash and position-independent content hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct M5PromptChunk {
    /// Starting token index in the prompt.
    pub start: usize,
    /// Number of tokens in this chunk.
    pub len: usize,
    /// Chained BLAKE3 hash over all tokens `0 .. start + len`.
    pub prefix_hash: [u8; 32],
    /// Position-independent BLAKE3 hash over tokens `start .. start + len` (for HYPIC-M5).
    pub content_hash: [u8; 32],
}

impl M5PromptChunk {
    /// Exclusive ending token index (`start + len`).
    #[must_use]
    pub const fn end(&self) -> usize {
        self.start + self.len
    }
}

/// Computes a stable 32-byte BLAKE3 fingerprint uniquely identifying the checkpoint weights,
/// quantization format, KV cache precision, and MTP mode.
#[must_use]
pub fn compute_m5_model_fingerprint(
    model_dir: &Path,
    config: &Mistral5Config,
    kv_mode: Mistral5KvMode,
    enable_mtp: bool,
    quantize_trunk_fp8: bool,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"oxil.m5.model_fp.v2");
    h.update(&[match kv_mode {
        Mistral5KvMode::Fp8 => 0u8,
        Mistral5KvMode::Tq4 => 1u8,
    }]);
    h.update(&[u8::from(enable_mtp), u8::from(quantize_trunk_fp8)]);
    h.update(&u64::try_from(config.dim).unwrap_or(0).to_le_bytes());
    h.update(&u64::try_from(config.n_sublayers).unwrap_or(0).to_le_bytes());
    h.update(&u64::try_from(config.vocab_size).unwrap_or(0).to_le_bytes());
    h.update(&[match config.expert_format {
        crate::mistral5::Mistral5ExpertFormat::Mxfp4 => 0u8,
        crate::mistral5::Mistral5ExpertFormat::AffineQ3Gs64 => 1u8,
        crate::mistral5::Mistral5ExpertFormat::FitqOqhV2 => 2u8,
        crate::mistral5::Mistral5ExpertFormat::Gguf => 3u8,
    }]);

    for name in [
        "params.json",
        "config.json",
        "omlx_oqh.json",
        "consolidated.safetensors.index.json",
        "model.safetensors.index.json",
    ] {
        if let Ok(bytes) = fs::read(model_dir.join(name)) {
            h.update(name.as_bytes());
            h.update(&bytes);
        }
    }

    if model_dir.is_file() {
        if let Some(fname) = model_dir.file_name().and_then(|s| s.to_str()) {
            h.update(fname.as_bytes());
        }
        if let Ok(meta) = fs::metadata(model_dir) {
            h.update(&meta.len().to_le_bytes());
        }
    } else if let Ok(entries) = fs::read_dir(model_dir) {
        let mut shards: Vec<(String, u64)> = entries
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                let ext = p.extension().and_then(|s| s.to_str())?;
                if !ext.eq_ignore_ascii_case("safetensors") && !ext.eq_ignore_ascii_case("gguf") {
                    return None;
                }
                let fname = p.file_name()?.to_str()?.to_owned();
                let len = fs::metadata(&p).ok()?.len();
                Some((fname, len))
            })
            .collect();
        shards.sort();
        for (fname, len) in shards {
            h.update(fname.as_bytes());
            h.update(&len.to_le_bytes());
        }
    }

    *h.finalize().as_bytes()
}

/// Computes position-independent BLAKE3 content hash for a token slice.
#[must_use]
pub fn compute_content_hash(tokens: &[u32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"oxil.m5.content.v1");
    h.update(&u64::try_from(tokens.len()).unwrap_or(0).to_le_bytes());
    for &t in tokens {
        h.update(&t.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// Advances the chained prefix BLAKE3 hash with the next chunk's tokens.
#[must_use]
pub fn chain_prefix_hash(prev_prefix: &[u8; 32], chunk_tokens: &[u32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"oxil.m5.prefix.v1");
    h.update(prev_prefix);
    h.update(&u64::try_from(chunk_tokens.len()).unwrap_or(0).to_le_bytes());
    for &t in chunk_tokens {
        h.update(&t.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// Splits `tokens` into complete deterministic chunks on a pure position-only grid.
///
/// Boundaries depend ONLY on token offset (never on `tokens.len()`), guaranteeing that
/// `split_m5_prompt_chunks(prefix, C)` is ALWAYS a strict prefix of
/// `split_m5_prompt_chunks(prefix + suffix, C)`.
///
/// When `chunk_tokens > 1024`, places one early boundary at `1024`, a bridge chunk
/// `[1024..chunk_tokens)`, and then uniform `chunk_tokens` strides (`[4096..8192)`, ...).
/// Partial trailing tokens beyond the last completed grid boundary are omitted (they remain
/// uncached tail tokens to prefill live).
#[must_use]
pub fn split_m5_prompt_chunks(tokens: &[u32], chunk_tokens: usize) -> Vec<M5PromptChunk> {
    let stride = chunk_tokens.max(MIN_M5_CHUNK_TOKENS);
    let mut chunks = Vec::new();
    let mut pos = 0usize;
    let mut prev_prefix = [0u8; 32];

    while pos < tokens.len() {
        let use_early_split = stride >= EARLY_GRID_BOUNDARY + MIN_M5_CHUNK_TOKENS;
        let next_end = if use_early_split && pos == 0 {
            EARLY_GRID_BOUNDARY
        } else if use_early_split && pos == EARLY_GRID_BOUNDARY {
            stride
        } else {
            pos + stride
        };
        if next_end > tokens.len() {
            break;
        }
        let slice = &tokens[pos..next_end];
        let content_hash = compute_content_hash(slice);
        let prefix_hash = chain_prefix_hash(&prev_prefix, slice);
        chunks.push(M5PromptChunk {
            start: pos,
            len: next_end - pos,
            prefix_hash,
            content_hash,
        });
        prev_prefix = prefix_hash;
        pos = next_end;
    }
    chunks
}

/// Computes longest common prefix length between two token slices.
#[must_use]
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_grid_is_strictly_prefix_invariant() {
        let short: Vec<u32> = (0..1500).collect();
        let med: Vec<u32> = (0..5000).collect();
        let long: Vec<u32> = (0..12_500).collect();

        let c_short = split_m5_prompt_chunks(&short, 4096);
        let c_med = split_m5_prompt_chunks(&med, 4096);
        let c_long = split_m5_prompt_chunks(&long, 4096);

        assert_eq!(c_short.len(), 1);
        assert_eq!((c_short[0].start, c_short[0].len), (0, 1024));

        assert_eq!(c_med.len(), 2);
        assert_eq!(c_med[0], c_short[0]);
        assert_eq!((c_med[1].start, c_med[1].len), (1024, 3072));

        assert_eq!(c_long.len(), 4);
        assert_eq!(&c_long[..2], &c_med[..]);
        assert_eq!((c_long[2].start, c_long[2].len), (4096, 4096));
        assert_eq!((c_long[3].start, c_long[3].len), (8192, 4096));
    }

    #[test]
    fn uniform_chunk_grid_when_chunk_tokens_le_1024() {
        let toks: Vec<u32> = (0..2500).collect();
        let chunks = split_m5_prompt_chunks(&toks, 512);
        assert_eq!(chunks.len(), 4);
        for (i, c) in chunks.iter().enumerate() {
            assert_eq!(c.start, i * 512);
            assert_eq!(c.len, 512);
        }
        // Stride in 1025..1535 must NEVER produce a sub-512 bridge chunk!
        let mid = split_m5_prompt_chunks(&toks, 1200);
        assert_eq!(mid.len(), 2);
        assert_eq!((mid[0].start, mid[0].len), (0, 1200));
        assert_eq!((mid[1].start, mid[1].len), (1200, 1200));
    }
}
