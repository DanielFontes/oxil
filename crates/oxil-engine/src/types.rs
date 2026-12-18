//! Request lifecycle, inference configuration, telemetry, and error types for `oxil-engine`.

use std::path::PathBuf;

use oxil_backend::{BackendError, ByteBudget, TokenId};
use oxil_kv::KvError;
use oxil_models::{
    ChatMessage, KvQuantMode, ModelError, ParsedToolCall, PleOffloadMode, ReasoningEffort,
    ResolvedPleBacking, ResolvedVisionMode, VisionMode,
};
use serde_json::Value;
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::grammar_types::StructuredOutputConstraint;
use crate::memory::MemoryGuard;
use crate::sampler::SamplingParams;

/// Unique request identifier tracked through prefill and decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

/// Input batch passed to a single decode forward step.
#[derive(Debug, Clone)]
pub struct DecodeStepInput {
    /// Active sequence identifier.
    pub request_id: RequestId,
    /// One token for standard autoregressive decode, or `k > 1` candidate tokens.
    pub candidate_tokens: Vec<TokenId>,
    /// Token position of the first candidate in the full sequence.
    pub position_offset: usize,
}

/// Scheduling metadata for an admitted generation request.
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    /// Request identifier.
    pub id: RequestId,
    /// Target model identifier.
    pub model_id: String,
    /// Encoded prompt tokens.
    pub prompt_tokens: Vec<TokenId>,
    /// Maximum tokens to generate.
    pub max_tokens: usize,
    /// Cooperative cancellation token triggered on client disconnect.
    pub cancel: CancellationToken,
}

/// Configuration for launching the dedicated [`crate::InferenceEngine`] worker thread.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct EngineConfig {
    /// Directory containing the `Qwen4` MLX checkpoint and `tiktoken.model`.
    pub model_dir: PathBuf,
    /// Live attention KV quantization mode (`TurboQuant4` or `Bf16`).
    pub kv_mode: KvQuantMode,
    /// Policy for Qwen4 PLE n-gram table storage (`Auto`, `Ram`, or `Mmap`).
    pub ple_offload: PleOffloadMode,
    /// Policy for `Qwen4VisionTower` (`~893 MB` BF16 ViT) GPU residency (`Auto`, `Eager`, `Lazy`, `Off`).
    pub vision_mode: VisionMode,
    /// RAM budget in bytes for the compact quantized PLE row LRU cache when `Mmap` is active.
    pub ple_row_cache_bytes: usize,
    /// Optional `NVMe` SSD directory enabling tiered cold-RAM `HYPIC` persistence.
    pub ssd_cache_dir: Option<PathBuf>,
    /// Optional on-disk LRU quota for `ssd_cache_dir` in bytes (`0` = unlimited).
    pub ssd_max_bytes: u64,
    /// Maximum tokens per semantic chunk for oversized messages (`>= 512`, default `4096`).
    pub chunk_tokens: usize,
    /// Enable native bundled `Lightning MTP` (`k = 1`) lossless speculative decoding on greedy runs.
    pub enable_mtp: bool,
    /// Optional `DFlash2` companion draft checkpoint directory (replaces `MTP` when present).
    pub dflash_dir: Option<PathBuf>,
    /// True when `dflash_dir` came from automatic discovery (soft-fallback on load failure instead of aborting boot).
    pub dflash_auto_discovered: bool,
    /// Quantize `DFlash2` 2D linear projections to affine Q8 at load time (recommended).
    pub dflash_q8: bool,
    /// Allow local filesystem / `file://` media paths in multimodal requests.
    pub allow_local_media: bool,
    /// Maximum RAM budget for `HotSessionPool` in bytes (`0` = default 6 GiB).
    pub hot_pool_bytes: u64,
    /// Maximum concurrent hot session slots retained in RAM (`0` = default 4).
    pub hot_pool_max_slots: usize,
    /// Maximum rewind checkpoints retained per hot session (`0` = default 4).
    pub hot_pool_max_checkpoints: usize,
    /// Maximum concurrent streams decoded in a single continuous batch (`0` = auto by RAM tier).
    pub max_batch_size: usize,
    /// Process / GPU memory guard enforced before admitting requests.
    pub memory_guard: MemoryGuard,
}

/// Static metadata about the loaded model exposed to `/health` and `/v1/models`.
#[derive(Debug, Clone)]
pub struct LoadedModelInfo {
    /// Model identifier from checkpoint directory name.
    pub model_id: String,
    /// Architecture label (`"qwen4_moe"`).
    pub architecture: String,
    /// Maximum native context window (`1,048,576`).
    pub max_context_tokens: usize,
    /// Underlying `libmlx` version string.
    pub mlx_version: String,
    /// Whether `Lightning MTP` draft head is loaded.
    pub mtp_loaded: bool,
    /// Whether `DFlash2` (`L = 8`) block-diffusion draft model is loaded.
    pub dflash_loaded: bool,
    /// Whether native `Qwen4VisionTower` (image + video) capability is enabled (eager or lazy).
    pub vision_loaded: bool,
    /// Resolved `Qwen4VisionTower` residency mode (`None` for text-only checkpoints).
    pub vision_mode: Option<ResolvedVisionMode>,
    /// Active live KV quantization mode.
    pub kv_mode: KvQuantMode,
    /// Active PLE n-gram table backing (`Ram` or `Mmap`).
    pub ple_backing: ResolvedPleBacking,
    /// Active decode execution backend (`"direct-metal4-nax"`, `"direct-metal3"`, or `"libmlx"`).
    pub decode_backend: String,
    /// Resolved maximum continuous-batching stream concurrency (`1..=DIRECT_BATCH_MAX_STREAMS`).
    pub max_batch_size: usize,
    /// Startup load + `Quest` shader warmup duration in seconds.
    pub load_secs: f64,
}

/// High-level chat generation request submitted by `OpenAI` or Anthropic handlers.
#[derive(Debug, Clone)]
pub struct ChatInferenceRequest {
    /// Unique request ID for tracing and cancellation errors.
    pub id: RequestId,
    /// Normalized conversation turns.
    pub messages: Vec<ChatMessage>,
    /// Optional function/tool JSON schemas exposed to the model (`OpenAI` or Anthropic format).
    pub tools: Vec<Value>,
    /// Reasoning effort mode controlling `<think>` prompt prefix and stream splitting.
    pub reasoning_effort: ReasoningEffort,
    /// When `false`, strips historical assistant `reasoning_content` prior to the last `user` turn
    /// (matching `encoding_qwen4.py::normalize_messages(preserve_thinking=False)`).
    pub preserve_thinking: bool,
    /// Maximum new tokens to generate.
    pub max_tokens: usize,
    /// Sampling and stop-sequence configuration.
    pub sampling: SamplingParams,
    /// Optional structured output constraint (`json_object`, `json_schema`, or forced `<tool_call>`).
    pub constraint: Option<StructuredOutputConstraint>,
    /// Cooperative cancellation token triggered on HTTP disconnect.
    pub cancel: CancellationToken,
}

/// Reason why token generation terminated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// Stopped on model EOS token (`<|im_end|>` or `<|endoftext|>`).
    Stop,
    /// Stopped after emitting one or more structured `<tool_call>` invocations.
    ToolCalls,
    /// Reached caller-requested `max_tokens`.
    Length,
    /// Matched one of the caller's literal stop sequences.
    StopSequence(String),
}

/// Token counts reported in `OpenAI` `usage` and Anthropic `usage`.
#[derive(Debug, Clone, Copy, Default)]
pub struct UsageStats {
    /// Total encoded prompt tokens.
    pub prompt_tokens: usize,
    /// Prompt tokens satisfied from `HYPIC` prefix reuse or algebraic stitching.
    pub cached_tokens: usize,
    /// Total generated completion tokens.
    pub completion_tokens: usize,
}

/// Performance and cache telemetry attached to completed requests.
#[derive(Debug, Clone, Copy, Default)]
pub struct InferenceMetrics {
    /// Time to first generated token in milliseconds.
    pub ttft_ms: f64,
    /// Sustained decode throughput in tokens/sec.
    pub decode_tok_s: f64,
    /// Prompt tokens restored at zero compute from exact prefix snapshots.
    pub hypic_prefix_reused_tokens: usize,
    /// Prompt tokens stitched algebraically across a mid-context edit.
    pub hypic_stitched_tokens: usize,
    /// Prompt tokens executed live on GPU.
    pub hypic_recomputed_tokens: usize,
    /// Chunks hydrated from `NVMe` SSD for this request.
    pub ssd_hydrated_chunks: usize,
    /// Whether lossless `Lightning MTP` speculative decoding was active.
    pub mtp_enabled: bool,
    /// Empirical draft acceptance rate (`0.0..=1.0`) when `mtp_enabled`.
    pub mtp_acceptance_rate: f64,
    /// Whether this request reused the in-RAM hot session cache with zero re-stitching.
    pub hot_session_hit: bool,
}

/// Streamed generation events pushed from the Metal worker to an HTTP response stream.
#[derive(Debug)]
pub enum GenerationEvent {
    /// Incremental UTF-8 text and/or reasoning delta.
    Delta {
        /// Visible assistant response delta.
        content: String,
        /// Reasoning delta extracted from inside `<think>...</think>`.
        reasoning: String,
    },
    /// Completed structured function call parsed from `<tool_call>...</tool_call>`.
    ToolCall(ParsedToolCall),
    /// Normal stream completion with final usage and performance metrics.
    Finished {
        /// Why generation stopped.
        finish_reason: FinishReason,
        /// Prompt, cached, and completion token counts.
        usage: UsageStats,
        /// Latency, throughput, `HYPIC`, and `MTP` telemetry.
        metrics: InferenceMetrics,
    },
    /// Terminal execution error.
    Error(EngineError),
}

/// Typed engine errors mapped cleanly onto `OpenAI` and Anthropic HTTP status codes.
#[derive(Debug, Error)]
pub enum EngineError {
    /// Memory usage exceeded the configured soft or hard ceiling.
    #[error("memory ceiling reached ({observed} / {ceiling}); retry after {retry_after_secs}s")]
    MemoryPressure {
        /// Observed process or GPU memory usage.
        observed: ByteBudget,
        /// Configured ceiling.
        ceiling: ByteBudget,
        /// Suggested client retry delay in seconds.
        retry_after_secs: u64,
    },

    /// Prompt plus requested generation exceeds the model context window.
    #[error("context length {requested} exceeds model limit {limit}")]
    ContextOverflow {
        /// Total requested tokens.
        requested: usize,
        /// Model maximum supported context length.
        limit: usize,
    },

    /// Malformed or semantically invalid client request (HTTP 400).
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// Request was cancelled by client disconnect or model unload.
    #[error("request {0:?} cancelled")]
    Cancelled(RequestId),

    /// Requested model was not found in the registry.
    #[error("model not found: {0}")]
    ModelNotFound(String),

    /// Underlying KV engine error.
    #[error(transparent)]
    Kv(#[from] KvError),

    /// Underlying model loader error.
    #[error(transparent)]
    Model(#[from] ModelError),

    /// Underlying compute backend error.
    #[error(transparent)]
    Backend(#[from] BackendError),
}
