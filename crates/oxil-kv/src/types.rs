//! Strongly-typed identifiers and `HYPIC-Qwen4` reuse plans for the hybrid KV store.

use oxil_backend::TokenId;

/// Default token count per paged attention KV block.
pub const DEFAULT_PAGE_TOKENS: usize = 32;

/// Default contiguous post-edit seam window (`EPIC` `LegoLink` / `HYPIC-Qwen4`).
///
/// Clears GDN `conv1d` (9 tokens), Layer-1 PLE dilated `conv1d` (11 tokens),
/// and 50% of GDN heads while providing a live calibration probe for `DriftGuard`.
pub const DEFAULT_SEAM_TOKENS: usize = 64;

/// Default cumulative decay threshold `Gamma_h` below which GDN heads are memoryless
/// over a chunk (`||M_j||_2 <= Gamma_h < 3e-3`, below 1 BF16 ULP) and need not store `M`.
pub const DEFAULT_DECAY_THRESHOLD: f32 = 3e-3;

/// Unique identifier for a paged Pre-RoPE KV block in unified memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PageId(pub u64);

/// Content-addressed Blake3 hash identifying a semantic prompt chunk or prefix chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkHash([u8; 32]);

impl ChunkHash {
    /// Computes a deterministic hash for a `(model_id, tokens)` chunk.
    #[must_use]
    pub fn compute(model_id: &str, tokens: &[TokenId]) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(model_id.as_bytes());
        hasher.update(&[0u8]);
        for token in tokens {
            hasher.update(&token.0.to_le_bytes());
        }
        Self(*hasher.finalize().as_bytes())
    }

    /// Constructs a [`ChunkHash`] directly from a 32-byte Blake3 digest.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Returns the raw 32-byte digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encodes the 32-byte Blake3 digest as lowercase 64-character hexadecimal.
    #[must_use]
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &b in &self.0 {
            out.push(HEX[usize::from(b >> 4)] as char);
            out.push(HEX[usize::from(b & 0x0F)] as char);
        }
        out
    }

    /// Parses a 64-character lowercase/uppercase hexadecimal Blake3 digest.
    #[must_use]
    pub fn from_hex(hex: &str) -> Option<Self> {
        let bytes = hex.as_bytes();
        if bytes.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        for (idx, slot) in out.iter_mut().enumerate() {
            let hi = hex_nibble(bytes[idx * 2])?;
            let lo = hex_nibble(bytes[idx * 2 + 1])?;
            *slot = (hi << 4) | lo;
        }
        Some(Self(out))
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Execution strategy chosen by [`crate::ChunkMatcher`] for one semantic prompt chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkReuseMode {
    /// Exact Radix prefix hit backed by a stored boundary snapshot: zero recomputation.
    ExactPrefixBoundary,
    /// Exact prefix split without a boundary GDN snapshot: reuse attention KV and replay
    /// trailing tokens through GDN (`Tail-Replay`, arXiv:2608.30310).
    TailReplaySuffix {
        /// Number of trailing tokens to replay through GDN layers.
        replay_tokens: usize,
    },
    /// First cached chunk after a mid-context edit (`HYPIC-Qwen4` + `EPIC` `LegoLink`):
    /// recompute `[0..seam_tokens]` coalesced with the edit, validate `DriftGuard`, then
    /// algebraically compose `[seam_tokens..]` via decay-sparse GDN affine + Pre-RoPE QSA.
    SeamThenCompose {
        /// Number of contiguous leading tokens recomputed as a calibration seam.
        seam_tokens: usize,
    },
    /// Subsequent cached chunk after a seam (`Spool` arXiv:2601.18207 + Pre-RoPE QSA):
    /// pure `O(1)` algebraic GDN composition `S <- S @ M + U` and `RoPE` key shift.
    AffineComposeOnly,
    /// Unseen chunk (or tiny post-edit chunk `<= seam_tokens`) requiring full prefill.
    FullPrefill,
}

/// Planned reuse decision for one semantic segment of a prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedChunk {
    /// Position-independent content hash of this chunk.
    pub hash: ChunkHash,
    /// Cumulative prefix-chain hash from chunk 0 through this chunk.
    pub chain_hash: ChunkHash,
    /// Token offset in the incoming prompt.
    pub prompt_offset: usize,
    /// Token length of this segment.
    pub token_len: usize,
    /// Chosen execution strategy.
    pub mode: ChunkReuseMode,
}
