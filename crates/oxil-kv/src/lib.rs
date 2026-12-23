//! Hybrid non-prefix KV and recurrent-state cache engine (`HYPIC-Qwen4`) for `oxil`.

mod disk;
mod drift_guard;
mod gdn_transition;
mod hypic_store;
mod hypic_tier;
#[cfg(test)]
mod hypic_tier_tests;
mod m5_format;
mod m5_index;
mod m5_nvme_store;
#[cfg(test)]
mod m5_nvme_tests;
mod matcher;
mod nvme_boundary;
mod nvme_codec;
mod nvme_store;
mod pre_rope_ops;
mod pre_rope_store;
mod quest;
mod types;
mod write_budget;

use oxil_backend::BackendError;
use thiserror::Error;

pub use drift_guard::{DriftGuard, DriftGuardConfig, DriftObservation, DriftVerdict};
pub use gdn_transition::{GdnFileTransition, GdnLayerTransition};
pub use hypic_store::{CachedChunkEntry, HypicStore, PrefixBoundarySnapshot};
pub use m5_format::{
    M5ChunkMeta, M5ChunkRecord, M5S1_FLAG_HAS_GDP, M5S1_FLAG_HAS_HYPIC, M5S1_FLAG_HAS_MTP,
    M5SectionMask, encode_m5s1_to_writer, hash32_to_hex, parse_m5s1_header, read_m5s1_file,
    read_m5s1_header,
};
pub use m5_index::M5StoreStats;
pub use m5_nvme_store::M5NvmeStore;
pub use matcher::{ChunkMatcher, PlannerConfig};
pub use nvme_store::NvmeTier;
pub use pre_rope_store::{
    CompressedQsaPayload, PreRopeChunk, QsaCompressed, QsaLayerChunk, RopeSplitTq4Payload,
};
pub use quest::{QuestConfig, QuestPageIndex};
pub use types::{
    ChunkHash, ChunkReuseMode, DEFAULT_DECAY_THRESHOLD, DEFAULT_PAGE_TOKENS, DEFAULT_SEAM_TOKENS,
    PageId, PlannedChunk,
};
pub use write_budget::{SsdWriteConfig, SsdWritePolicy, WriteBudgetGuard};

/// Errors produced by KV cache storage, planning, and algebraic stitching operations.
#[derive(Debug, Error)]
pub enum KvError {
    /// Underlying compute backend error during tensor slicing or affine composition.
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),

    /// Invalid slice or dimension range requested on a cached chunk.
    #[error("invalid KV range: {0}")]
    InvalidRange(String),

    /// Filesystem or manifest I/O failure on the `NVMe` SSD tier.
    #[error("NVMe SSD cache I/O error: {0}")]
    Io(String),

    /// A cached SSD page failed Blake3 integrity verification.
    #[error("corrupted KV cache page {page:?}: {reason}")]
    CorruptedPage {
        /// Page identifier that failed validation.
        page: PageId,
        /// Human-readable cause.
        reason: String,
    },

    /// `DriftGuard` detected excessive non-linear divergence and required exact fallback.
    #[error("HYPIC drift {observed:.4} exceeded threshold {threshold:.4}")]
    DivergenceFallback {
        /// Observed relative L2 activation or state drift.
        observed: f32,
        /// Configured fail-closed threshold.
        threshold: f32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxil_backend::TokenId;

    fn make_tokens(start: u32, len: usize) -> Vec<TokenId> {
        (0..len)
            .map(|offset| TokenId(start + u32::try_from(offset).unwrap_or(0)))
            .collect()
    }

    #[test]
    fn mid_context_edit_plans_prefix_seam_and_affine_compose() {
        let model = "qwen4-35b-a3b";
        let system = make_tokens(1, 512);
        let file_a = make_tokens(1000, 1024);
        let file_b = make_tokens(3000, 1024);
        let file_b_edited = make_tokens(9000, 1024);
        let file_c = make_tokens(5000, 1024);
        let file_d = make_tokens(7000, 1024);
        let query = make_tokens(11000, 64);

        let mut matcher = ChunkMatcher::new(PlannerConfig::default());
        matcher.record_prompt(model, &[&system, &file_a, &file_b, &file_c, &file_d], true);

        let plan = matcher.plan(
            model,
            &[&system, &file_a, &file_b_edited, &file_c, &file_d, &query],
            true,
        );
        assert_eq!(plan.len(), 6);
        assert_eq!(plan[0].mode, ChunkReuseMode::ExactPrefixBoundary);
        assert_eq!(plan[1].mode, ChunkReuseMode::ExactPrefixBoundary);
        assert_eq!(plan[2].mode, ChunkReuseMode::FullPrefill);
        assert_eq!(
            plan[3].mode,
            ChunkReuseMode::SeamThenCompose { seam_tokens: 64 }
        );
        assert_eq!(plan[4].mode, ChunkReuseMode::AffineComposeOnly);
        assert_eq!(plan[5].mode, ChunkReuseMode::FullPrefill);
    }

    #[test]
    fn prefix_without_gdn_snapshot_triggers_tail_replay() {
        let model = "qwen4-35b-a3b";
        let system = make_tokens(1, 512);
        let file_a = make_tokens(1000, 1024);
        let file_b = make_tokens(3000, 1024);
        let file_b_edited = make_tokens(9000, 1024);

        let mut matcher = ChunkMatcher::new(PlannerConfig::default());
        matcher.record_prompt(model, &[&system, &file_a, &file_b], false);

        let plan = matcher.plan(model, &[&system, &file_a, &file_b_edited], true);
        assert_eq!(plan[0].mode, ChunkReuseMode::ExactPrefixBoundary);
        assert!(matches!(
            plan[1].mode,
            ChunkReuseMode::TailReplaySuffix { replay_tokens } if replay_tokens >= 128
        ));
        assert_eq!(plan[2].mode, ChunkReuseMode::FullPrefill);
    }

    #[test]
    fn identical_prompt_hits_exact_prefix_on_all_chunks() {
        let model = "qwen4-35b-a3b";
        let c1 = make_tokens(1, 256);
        let c2 = make_tokens(500, 256);

        let mut matcher = ChunkMatcher::new(PlannerConfig::default());
        matcher.record_prompt(model, &[&c1, &c2], true);

        let plan = matcher.plan(model, &[&c1, &c2], true);
        assert!(
            plan.iter()
                .all(|c| c.mode == ChunkReuseMode::ExactPrefixBoundary)
        );
    }

    #[test]
    fn drift_guard_fails_closed_on_high_or_nan_drift() {
        let guard = DriftGuard::new(DriftGuardConfig::default());
        assert_eq!(
            guard.evaluate(&DriftObservation {
                seam_kv_drift_early: 0.07,
                seam_kv_drift_deep: 0.50,
                gdn_state_drift_mean: 0.17,
                ..DriftObservation::default()
            }),
            DriftVerdict::Accept
        );
        assert!(matches!(
            guard.evaluate(&DriftObservation {
                seam_kv_drift_early: 0.15,
                gdn_state_drift_mean: 0.15,
                ..DriftObservation::default()
            }),
            DriftVerdict::FallbackToExact { .. }
        ));
        assert!(matches!(
            guard.evaluate(&DriftObservation {
                seam_kv_drift_early: 0.06,
                gdn_state_drift_mean: 0.28,
                ..DriftObservation::default()
            }),
            DriftVerdict::FallbackToExact { .. }
        ));
        assert!(matches!(
            guard.evaluate(&DriftObservation {
                seam_kv_drift_early: f32::NAN,
                ..DriftObservation::default()
            }),
            DriftVerdict::FallbackToExact { .. }
        ));
    }
}
