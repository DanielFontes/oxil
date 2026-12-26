//! Model definitions, configuration parsing, and MLX checkpoint loading for `oxil`.

mod chat_template;
pub mod cohere_asr;
mod config;
mod cpu_affine;
pub mod fitq;
pub mod gguf;
mod media;
mod media_audio;
mod media_video;
pub mod mistral5;
mod mmap_file;
mod mmap_vq;
mod mmap_weights;
mod pretokenize;
pub mod quantize;
mod qwen4;
mod row_cache;
mod safetensors_catalog;
mod token_cache;
mod tokenizer;
mod tokenizer_hf;
mod tool_call;
pub mod univ;
mod vision_config;
mod weights;
mod weights_embed;
mod weights_fuse;

use std::fs;
use std::path::{Path, PathBuf};

use oxil_backend::BackendError;
use thiserror::Error;

pub use chat_template::{
    ChatMessage, ChatRole, EncodeSegment, ReasoningEffort, apply_preserve_thinking,
    chunk_qwen4_chat, chunk_qwen4_chat_multimodal, chunk_qwen4_chat_with_tools, chunk_raw_tokens,
    collect_message_media, encode_qwen4_chat, encode_qwen4_chat_with_tools,
    render_qwen4_turn_segments, render_qwen4_turn_segments_with_tools,
};
pub use cohere_asr::{discover_cohere_asr_dir, is_cohere_asr_dir, transcribe_wav_lazy};
pub use config::{
    LayerKind, ModelArchitecture, ModelConfig, QuantizationMap, QuantizationSpec,
    Qwen4MoeTextConfig, RopeParameters,
};
pub use fitq::{MmapFitqRowKind, MmapFitqTable, gather_sharded_fitq_rows};
pub use media::{
    ContentPart, MediaConfig, MediaInput, MediaKind, ProcessedMedia, media_input_key,
    preprocess_media, smart_resize,
};
pub use media_audio::{
    AudioAnalysis, AudioEnrichOptions, analyze_audio_media, enrich_media_messages,
    has_audio_or_video,
};
pub use media_video::MediaExpansion;
pub use mistral5::{
    M5_BATCH_PERSIST_MIN_TOKENS, M5_MAX_BATCH_STREAMS, M5AdaptiveMtp, M5CacheMode, M5EncodedImage,
    M5ExactSpanCache, M5HotPoolConfig, M5ImageGrid, M5MultimodalPrompt, M5PoolStats,
    M5PrefillReport, M5PreparedBatchSlot, M5SlotCheckpoint, M5ThinkBudgetGuard,
    M5VisionEncodeStats, M5YieldableOutcome, Mistral5BatchSlotGuard, Mistral5Config,
    Mistral5DecodeStats, Mistral5ExpertFormat, Mistral5KvMode, Mistral5LoadOptions, Mistral5Model,
    Mistral5SampleParams, Mistral5SessionManager, Mistral5VisionConfig, Mistral5VisionTower,
    SplitMix64, TekkenTokenizer, default_m5_hot_pool_bytes, default_m5_max_batch_size,
    discover_mistral5_vision_dir, encode_mistral5_chat, encode_mistral5_chat_multimodal,
    encode_mistral5_chat_multimodal_with_span_cache, encode_mistral5_chat_with_span_cache,
    is_mistral5_vision_dir, parse_mistral5_completion,
};
pub use mmap_file::{MmapFile, MmapTensor2D, PreadFile, SafetensorsMmap, TensorMeta};
pub use mmap_vq::{MmapVqTable, VqMode};
pub use mmap_weights::{MmapQuantizedTable, gather_sharded_rows};
pub use pretokenize::Utf8StreamDecoder;
pub use qwen4::{
    AttentionLayerCache, BATCH_SPEC_MIN_ACCEPT_EMA, BatchDecodeOut, BatchLogitsMode,
    BatchSpecLaneBudgetInput, COMPACT_VISION_IDLE_TURNS, ChunkedPrefillDone, ChunkedPrefillDriver,
    DEFAULT_PLE_ROW_CACHE_BYTES, DFlash2DraftModel, DFlashBatchLaneRequest, DFlashConfig,
    DFlashKvRing, DFlashKvSnap, DFlashTapMode, DIRECT_BATCH_MAX_STREAMS, GdnLayerCache, HotMtpSnap,
    HotMtpState, HotSessionSnapshot, HypicPrefillReport, HypicRecordStats, KvQuantMode, LayerCache,
    LayerTrace, LogitOracleMetrics, MropePositions, MtpDecodeStats, MtpDraftModel, MtpSampleConfig,
    PLE_AUTO_MMAP_HIGH_PRECISION_RAM_BYTES, PLE_AUTO_MMAP_THRESHOLD_BYTES, PleOffloadMode,
    QWEN4_BATCH_SPEC_MAX_ROWS, Qwen4BatchCommitLaneInput, Qwen4BatchCommitResult,
    Qwen4BatchDraftBlock, Qwen4BatchSpecLaneInput, Qwen4BatchSpecVerifyState, Qwen4Cache,
    Qwen4LoadOptions, Qwen4MoeModel, Qwen4VisionTower, ResolvedPleBacking, ResolvedVisionMode,
    ServingPrefillOutput, SpecDecodeOutcome, VISION_TOWER_EST_BYTES, VisionMode, VisualGrid,
    VisualSpan, active_direct_metal_tag, build_mrope_positions, compare_layer_traces,
    compute_interleaved_mrope_cos_sin, compute_logit_oracle_metrics,
    decode_adaptive_dflash_l1_streaming, decode_adaptive_dflash_l1_streaming_yieldable,
    decode_adaptive_dual_streaming, decode_adaptive_dual_streaming_yieldable,
    plan_qwen4_batch_spec_lens,
};
pub use row_cache::{QuantizedRowCache, RowCacheKey, RowCacheStats};
pub use token_cache::TurnTokenCache;
pub use tokenizer::Qwen4Tokenizer;
pub use tool_call::{
    ChatToolCall, ParsedToolCall, has_declared_tool, normalize_tool_schema,
    parse_qwen4_tool_call_body, parse_qwen4_tool_call_body_with_tools,
};
pub use univ::{
    GlimmerStreamRouter, SoloLoopStop, UNIV_MAX_BATCH_STREAMS, UnivBatchSlotGuard, UnivCacheMode,
    UnivDFlashConfig, UnivDecodeState, UnivFamily, UnivHotPoolConfig, UnivParsedCompletion,
    UnivPoolStats, UnivPreparedBatchSlot, UnivSessionManager, UnivStreamEvent, UnivYieldOutcome,
    UniversalConfig, UniversalGenOutcome, UniversalGenParams, UniversalModel,
    default_univ_hot_pool_bytes, default_univ_hot_slots, default_univ_max_batch_size,
    sample_univ_batch_row,
};
pub use vision_config::{VisionConfig, VisionSpecialTokens};
pub use weights::{EmbeddingWeights, LinearWeights, SwitchLinearWeights, WeightStore};
pub use weights_fuse::{fuse_linears_along_rows, fuse_switch_linears_along_rows};

/// Errors encountered while reading, validating, or running model checkpoints.
#[derive(Debug, Error)]
pub enum ModelError {
    /// Failed to read `config.json` or index file from disk.
    #[error("failed to read model config at {path}: {source}")]
    ConfigIo {
        /// Path that failed to open or read.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// `config.json` or safetensors index could not be parsed.
    #[error("invalid model config JSON: {0}")]
    InvalidJson(#[from] serde_json::Error),

    /// Expected weight tensor was absent from the checkpoint.
    #[error("missing required weight tensor: {0}")]
    MissingWeight(String),

    /// Checkpoint architecture is not supported by this loader.
    #[error("unsupported model architecture: {0}")]
    UnsupportedArchitecture(String),

    /// Checkpoint weight container or quantization format is invalid or unsupported.
    #[error("unsupported or invalid checkpoint format: {0}")]
    UnsupportedFormat(String),

    /// Tensor shape or dimension invariant was violated.
    #[error("invalid tensor shape: {0}")]
    InvalidShape(String),

    /// Unified memory pressure exceeded the safe ceiling mid-prefill.
    #[error("memory pressure exceeded safe limit: {0}")]
    MemoryPressure(String),

    /// Underlying backend error.
    #[error(transparent)]
    Backend(#[from] BackendError),

    /// Underlying KV cache error.
    #[error(transparent)]
    Kv(#[from] oxil_kv::KvError),
}

/// Resolves a direct `.fitq` file path (even if not yet checked on disk) to `(parent_dir, true)`,
/// or returns `(path, false)` for normal checkpoint directories.
#[must_use]
pub fn split_fitq_file_path(path: &Path) -> (&Path, bool) {
    if !path.is_dir() && path.extension().and_then(|e| e.to_str()) == Some("fitq") {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        (dir, true)
    } else {
        (path, false)
    }
}

/// Discovers model directories (flat or `<org>/<model>`) containing a `config.json`.
#[must_use]
pub fn discover_model_dirs(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir(root) else {
        return found;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        if path.join("config.json").is_file() {
            found.push(path);
            continue;
        }
        if let Ok(sub_entries) = fs::read_dir(&path) {
            for sub in sub_entries.flatten() {
                let sub_path = sub.path();
                if sub_path.is_dir() && sub_path.join("config.json").is_file() {
                    found.push(sub_path);
                }
            }
        }
    }
    found.sort();
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxil_backend::LayerIdx;

    #[test]
    fn parses_qwen4_moe_with_mixed_precision_overrides() -> Result<(), ModelError> {
        let sample = r#"{
            "model_type": "qwen4_moe",
            "text_config": {
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "hc_count": 4,
                "indexer_budget": 2048,
                "max_position_embeddings": 1048576,
                "ple_layer_ids": [2],
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "vocab_size": 248320
            },
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "language_model.lm_head": { "bits": 8, "group_size": 64, "mode": "affine" }
            }
        }"#;

        let cfg = ModelConfig::from_json_str("Qwen4-35B-A3B", sample)?;
        assert!(cfg.is_hybrid_gdn());
        assert_eq!(cfg.quantization.resolve("lm_head").map(|q| q.bits), Some(8));
        assert_eq!(
            cfg.quantization.resolve("layers.0.q_proj").map(|q| q.bits),
            Some(4)
        );

        let ModelArchitecture::Qwen4Moe(text) = cfg.architecture else {
            return Err(ModelError::UnsupportedArchitecture(
                "expected qwen4_moe".into(),
            ));
        };
        assert_eq!(text.linear_layer_count(), 3);
        assert_eq!(text.full_attention_layer_count(), 1);
        assert_eq!(text.rotary_dim(), 64);
        assert_eq!(text.layer_kind(LayerIdx(3)), Some(LayerKind::FullAttention));
        Ok(())
    }
}
