//! Hybrid prefix and `HYPIC-Qwen4` non-prefix chunk planner.
//!
//! Scientific foundations:
//! - `EPIC` (`arXiv:2410.15332`): position-independent Pre-`RoPE` KV caching with `LegoLink` seams.
//! - `Spool` (`arXiv:2601.18207`): associative affine state composition for linear-attention chunks.
//! - `Tail-Replay` (`arXiv:2608.30310`): suffix replay fallback when a prefix splits without a snapshot.
//! - `HYPIC-Qwen4`: coalesces `[Edit || Seam(w=64)]` and applies decay-sparse GDN composition.

use std::collections::{HashMap, HashSet};

use oxil_backend::TokenId;

use crate::types::{
    ChunkHash, ChunkReuseMode, DEFAULT_DECAY_THRESHOLD, DEFAULT_SEAM_TOKENS, PlannedChunk,
};

/// Configuration knobs for `HYPIC-Qwen4` hybrid chunk reuse planning.
#[derive(Debug, Clone, Copy)]
pub struct PlannerConfig {
    /// Contiguous post-edit calibration seam window in tokens (default: `64`).
    pub seam_tokens: usize,
    /// Cumulative decay threshold `Gamma_h` for decay-sparse GDN affine extraction.
    pub decay_threshold: f32,
    /// Fraction of matched prefix length replayed on GDN layers during `Tail-Replay` fallback.
    pub tail_replay_ratio: f32,
    /// Minimum replay window in tokens for `Tail-Replay` fidelity.
    pub min_tail_replay_tokens: usize,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            seam_tokens: DEFAULT_SEAM_TOKENS,
            decay_threshold: DEFAULT_DECAY_THRESHOLD,
            tail_replay_ratio: 0.08,
            min_tail_replay_tokens: 128,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PrefixEntry {
    has_gdn_snapshot: bool,
}

/// Tracks cached chunk hashes and prefix chains to emit `HYPIC-Qwen4` execution plans.
#[derive(Debug, Default)]
pub struct ChunkMatcher {
    config: PlannerConfig,
    /// Exact prefix chains stored as `chain_hash -> PrefixEntry`.
    prefix_chains: HashMap<ChunkHash, PrefixEntry>,
    /// Position-independent cached chunks indexed by content hash.
    known_chunks: HashSet<ChunkHash>,
}

impl ChunkMatcher {
    /// Creates a new matcher with explicit planner parameters.
    #[must_use]
    pub fn new(config: PlannerConfig) -> Self {
        Self {
            config,
            prefix_chains: HashMap::new(),
            known_chunks: HashSet::new(),
        }
    }

    /// Returns the active planner configuration.
    #[must_use]
    pub const fn config(&self) -> PlannerConfig {
        self.config
    }

    /// Clears all indexed chunks and prefix chains (used when evicting pure in-memory stores).
    pub fn clear(&mut self) {
        self.prefix_chains.clear();
        self.known_chunks.clear();
    }

    /// Returns `true` when `content_hash` is already indexed in RAM or on the `NVMe` SSD tier.
    #[must_use]
    pub fn contains_chunk(&self, content_hash: ChunkHash) -> bool {
        self.known_chunks.contains(&content_hash)
    }

    /// Returns `true` when `chain_hash` is already indexed as a prefix boundary.
    #[must_use]
    pub fn contains_chain(&self, chain_hash: ChunkHash) -> bool {
        self.prefix_chains.contains_key(&chain_hash)
    }

    /// Registers a single content hash and optional prefix-chain entry.
    pub fn register_chunk_and_chain(
        &mut self,
        content_hash: ChunkHash,
        chain: Option<(ChunkHash, usize, bool)>,
    ) {
        self.known_chunks.insert(content_hash);
        if let Some((chain_hash, _len, has_gdn_snapshot)) = chain {
            self.prefix_chains
                .insert(chain_hash, PrefixEntry { has_gdn_snapshot });
        }
    }

    /// Removes chunks and prefix-chain boundaries evicted from the `NVMe` SSD tier.
    pub fn unregister_chunks(&mut self, chunks: &[ChunkHash], chains: &[ChunkHash]) {
        for h in chunks {
            self.known_chunks.remove(h);
        }
        for c in chains {
            self.prefix_chains.remove(c);
        }
    }

    /// Registers a complete prompt sequence (with optional GDN boundary snapshots).
    pub fn record_prompt(
        &mut self,
        model_id: &str,
        chunks: &[&[TokenId]],
        with_gdn_snapshots: bool,
    ) {
        let mut chain_hasher = blake3::Hasher::new();
        chain_hasher.update(model_id.as_bytes());
        for chunk in chunks {
            let content_hash = ChunkHash::compute(model_id, chunk);
            chain_hasher.update(content_hash.as_bytes());
            let chain_hash = ChunkHash::from_bytes(*chain_hasher.finalize().as_bytes());
            self.register_chunk_and_chain(
                content_hash,
                Some((chain_hash, chunk.len(), with_gdn_snapshots)),
            );
        }
    }

    /// Computes cumulative `(content_hash, chain_hash)` pairs for a chunk sequence.
    #[must_use]
    pub fn compute_hashes(model_id: &str, chunks: &[&[TokenId]]) -> Vec<(ChunkHash, ChunkHash)> {
        let mut out = Vec::with_capacity(chunks.len());
        let mut chain_hasher = blake3::Hasher::new();
        chain_hasher.update(model_id.as_bytes());
        for chunk in chunks {
            let content_hash = ChunkHash::compute(model_id, chunk);
            chain_hasher.update(content_hash.as_bytes());
            let chain_hash = ChunkHash::from_bytes(*chain_hasher.finalize().as_bytes());
            out.push((content_hash, chain_hash));
        }
        out
    }

    /// Builds a chunk-by-chunk `HYPIC-Qwen4` execution plan for an incoming prompt.
    #[must_use]
    pub fn plan(
        &self,
        model_id: &str,
        chunks: &[&[TokenId]],
        is_hybrid_gdn: bool,
    ) -> Vec<PlannedChunk> {
        let hashes = Self::compute_hashes(model_id, chunks);
        let mut plan: Vec<PlannedChunk> = Vec::with_capacity(chunks.len());

        let mut prefix_broken = false;
        let mut seam_remaining = 0usize;
        let mut prompt_offset = 0usize;
        let mut matched_prefix_tokens = 0usize;
        let mut last_prefix_had_snapshot = true;

        for (idx, (&chunk, &(content_hash, chain_hash))) in
            chunks.iter().zip(hashes.iter()).enumerate()
        {
            let mode = if !prefix_broken && let Some(entry) = self.prefix_chains.get(&chain_hash) {
                matched_prefix_tokens += chunk.len();
                last_prefix_had_snapshot = entry.has_gdn_snapshot;
                ChunkReuseMode::ExactPrefixBoundary
            } else {
                if !prefix_broken {
                    if is_hybrid_gdn
                        && matched_prefix_tokens > 0
                        && idx > 0
                        && !last_prefix_had_snapshot
                        && let Some(prev) = plan.last_mut()
                    {
                        let replay = self.tail_replay_budget(matched_prefix_tokens, prev.token_len);
                        prev.mode = ChunkReuseMode::TailReplaySuffix {
                            replay_tokens: replay,
                        };
                    }
                    prefix_broken = true;
                    seam_remaining = self.config.seam_tokens;
                }

                if !self.known_chunks.contains(&content_hash) {
                    seam_remaining = self.config.seam_tokens;
                    ChunkReuseMode::FullPrefill
                } else if seam_remaining > 0 {
                    if chunk.len() > seam_remaining {
                        let seam = seam_remaining;
                        seam_remaining = 0;
                        ChunkReuseMode::SeamThenCompose { seam_tokens: seam }
                    } else {
                        ChunkReuseMode::FullPrefill
                    }
                } else {
                    ChunkReuseMode::AffineComposeOnly
                }
            };

            plan.push(PlannedChunk {
                hash: content_hash,
                chain_hash,
                prompt_offset,
                token_len: chunk.len(),
                mode,
            });
            prompt_offset += chunk.len();
        }
        plan
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    fn tail_replay_budget(&self, matched_prefix_tokens: usize, boundary_len: usize) -> usize {
        let scaled = (matched_prefix_tokens as f32 * self.config.tail_replay_ratio).ceil() as usize;
        scaled
            .max(self.config.min_tail_replay_tokens)
            .min(boundary_len)
    }
}
