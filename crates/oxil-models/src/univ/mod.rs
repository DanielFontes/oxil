//! Pure Direct Metal 4 Universal Transformer (`Muse Glimmer`, `Llama`, `Qwen2/3`, `Gemma2/3`, `Mistral`)
//! with optional lossless `DFlash2` (`L <= 16`) speculative decoding, multi-slot `HotSessionPool`,
//! and `B = 1..32` continuous batching.

mod gguf_loader;
mod gguf_spec;
mod gguf_tokenizer;
mod hot_pool;
mod loader;
#[allow(dead_code)]
mod sample;
mod sessions;
mod solo;
mod solo_dflash;
mod spec;
#[allow(dead_code)]
mod spec_calibrator;
mod spec_tree;
mod template;

use std::path::Path;
use std::time::Instant;

use oxil_metal::univ::DirectUnivEngine;
use serde_json::Value;

use crate::{ChatMessage, ModelError, Qwen4Tokenizer, ReasoningEffort, SplitMix64};
use sample::sample_logits;
use solo::run_solo_decode_loop;

pub use hot_pool::{
    UNIV_MAX_BATCH_STREAMS, UnivBatchSlotGuard, UnivCacheMode, UnivHotPoolConfig, UnivPoolStats,
    UnivPreparedBatchSlot, UnivYieldOutcome, default_univ_hot_pool_bytes, default_univ_hot_slots,
    default_univ_max_batch_size,
};
pub use sessions::UnivSessionManager;
pub use solo::{GlimmerStreamRouter, SoloLoopStop, UnivDecodeState, sample_univ_batch_row};
pub use spec::{UnivDFlashConfig, UnivFamily, UnivLayerSchedule, UniversalConfig};
pub use spec_tree::{
    MAX_CHILDREN, MAX_TREE_NODES, MIN_SLOT_SCORE, UnivDraftLattice, UnivSpecTreePlan,
    UnivTreeSampleParams, UnivTreeVerifyOutcome,
};
pub use template::{
    UnivParsedCompletion, parse_atem_blocks, parse_glimmer_completion, parse_universal_completion,
    render_universal_prompt,
};

/// Sampling & generation parameters for [`UniversalModel`].
#[derive(Debug, Clone)]
pub struct UniversalGenParams {
    /// Maximum generated tokens.
    pub max_tokens: usize,
    /// Sampling temperature (`0.0` = greedy).
    pub temperature: f32,
    /// Nucleus `top_p` (`0.0..=1.0`).
    pub top_p: f32,
    /// Top-K candidate truncation (`0` = disabled).
    pub top_k: usize,
    /// Min-P probability threshold (`0.0` = disabled).
    pub min_p: f32,
    /// OpenAI-style presence penalty (`0.0` = disabled; subtracted once per generated token).
    pub presence_penalty: f32,
    /// Optional RNG seed for reproducible sampling.
    pub seed: Option<u64>,
    /// Reasoning effort (`off`, `low`, `high`, `xhigh`).
    pub reasoning_effort: ReasoningEffort,
    /// Whether thinking/reasoning is enabled.
    pub enable_thinking: bool,
    /// Optional stop sequences.
    pub stop: Vec<String>,
}

/// Real-time streaming event emitted per token/chunk from [`UniversalModel::generate_streaming`]
/// and [`UnivSessionManager`].
#[derive(Debug, Clone)]
pub enum UnivStreamEvent {
    /// Visible assistant text delta.
    Content(String),
    /// Reasoning / thinking text delta (`to=self` on Muse Glimmer).
    Reasoning(String),
}

/// Completion statistics returned by [`UniversalModel::generate_streaming`] and
/// [`UnivSessionManager`].
#[derive(Debug, Clone)]
pub struct UniversalGenOutcome {
    /// Parsed final completion (`content`, `reasoning`, `tool_calls`).
    pub parsed: UnivParsedCompletion,
    /// Raw completion token IDs generated (excluding EOS).
    pub completion_token_ids: Vec<u32>,
    /// Total prompt tokens.
    pub prompt_tokens: usize,
    /// Prompt tokens reused from `HotSession` KV cache.
    pub cached_tokens: usize,
    /// Number of completion tokens generated.
    pub completion_tokens: usize,
    /// Time to first token in milliseconds.
    pub ttft_ms: f64,
    /// Decode throughput in tokens/sec.
    pub decode_tok_s: f64,
    /// Average accepted tokens per target verify step (`1.0` without DFlash2).
    pub mean_accept_len: f64,
    /// Total time spent in `DFlash2` draft + fused commit-and-draft (ms).
    pub draft_ms: f64,
    /// Total time spent in target forward verify / decode steps (ms).
    pub verify_ms: f64,
    /// Number of target decode/verify forward steps executed.
    pub verify_steps: usize,
    /// Effective `DFlash2` draft block size (`1` when disabled).
    pub block_size: usize,
    /// Stop reason (`"stop"`, `"length"`, or `"tool_calls"`).
    pub finish_reason: &'static str,
    /// Live KV cache footprint in bytes.
    pub kv_cache_bytes: u64,
}

/// Loaded Pure Direct Metal 4 Universal Transformer model + tokenizer + default `HotSession` slot.
pub struct UniversalModel {
    /// Parsed model configuration.
    pub config: UniversalConfig,
    /// Pure-Rust tokenizer loaded from `tokenizer.json`.
    pub tokenizer: Qwen4Tokenizer,
    /// Direct Metal 4 GPU engine (zero `libmlx`).
    engine: DirectUnivEngine,
    /// Active KV quantization mode label (`"q4_asym"`, `"tq4"`, or `"bf16"`).
    kv_mode_label: &'static str,
    /// Detected checkpoint weight format (`"gguf"`, `"fp8"`, or `"mlx"`).
    model_format: &'static str,
    /// Exact load time in seconds.
    load_secs: f64,
    /// Token IDs currently resident in default slot `0` for legacy single-stream `generate_streaming`.
    cached_tokens: Vec<u32>,
}

impl UniversalModel {
    /// Loads a Universal Transformer checkpoint (Safetensors MLX/FP8/BF16 or zero-copy GGUF v2/v3,
    /// plus optional companion `DFlash2` drafter) directly onto Apple Silicon Metal 3.1/3.2/4.0.
    pub fn load(
        model_dir: &Path,
        dflash_dir: Option<&Path>,
        kv_tq4: bool,
    ) -> Result<Self, ModelError> {
        let t0 = Instant::now();
        let kv_mode = if kv_tq4 { 2 } else { 0 };
        let (config, tokenizer, init_desc, model_format) =
            if gguf_spec::is_universal_gguf(model_dir) {
                let catalog = crate::gguf::GgufCatalog::open(model_dir)?;
                let cfg = gguf_spec::config_from_gguf(&catalog, model_dir)?;
                let tok = gguf_tokenizer::build_univ_gguf_tokenizer(catalog.primary(), &cfg)?;
                let desc =
                    gguf_loader::build_univ_gguf_init_desc(&catalog, &cfg, dflash_dir, kv_mode)?;
                (cfg, tok, desc, "gguf")
            } else {
                let cfg = UniversalConfig::from_dir(model_dir)?;
                let tok = Qwen4Tokenizer::load(model_dir)?;
                let desc = loader::build_univ_init_desc(model_dir, &cfg, dflash_dir, kv_mode)?;
                let fmt = loader::detect_univ_init_format(&desc);
                (cfg, tok, desc, fmt)
            };
        let engine = DirectUnivEngine::create(&init_desc)
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        let kv_mode_label = engine.kv_mode_name();
        Ok(Self {
            config,
            tokenizer,
            engine,
            kv_mode_label,
            model_format,
            load_secs: t0.elapsed().as_secs_f64(),
            cached_tokens: Vec::new(),
        })
    }

    /// Returns the detected weight format label (`"gguf"`, `"fp8"`, or `"mlx"`).
    #[must_use]
    pub const fn model_format(&self) -> &'static str {
        self.model_format
    }

    /// Accesses the underlying thread-safe Direct Metal 4 engine (for [`UnivSessionManager`]).
    #[must_use]
    pub const fn engine(&self) -> &DirectUnivEngine {
        &self.engine
    }

    /// Returns whether a companion `DFlash2` drafter is active.
    #[must_use]
    pub const fn dflash_loaded(&self) -> bool {
        self.engine.has_dflash()
    }

    /// Returns active KV cache mode string (`"q4_asym"`, `"tq4"`, or `"bf16"`).
    #[must_use]
    pub const fn kv_mode_label(&self) -> &'static str {
        self.kv_mode_label
    }

    /// Returns model load duration in seconds.
    #[must_use]
    pub const fn load_secs(&self) -> f64 {
        self.load_secs
    }

    /// Live Splash selection and hybrid layer count, excluding calibration.
    #[must_use]
    pub fn splash_status(&self) -> Option<(i32, u64)> {
        self.engine.splash_status()
    }

    /// Returns the actual active Metal backend tag (`"direct-metal4-nax"`, `"direct-metal4"`, or
    /// `"direct-metal3"`), reflecting both Apple10+ NAX availability and any working-set fallback (#67).
    #[must_use]
    pub fn decode_backend_tag(&self) -> &'static str {
        if self.engine.using_metal4() {
            if oxil_metal::probe_caps().has_metal4_nax {
                "direct-metal4-nax"
            } else {
                "direct-metal4"
            }
        } else {
            "direct-metal3"
        }
    }

    /// Returns why Metal 4 fell back to Metal 3 (`"none"` when running on Metal 4).
    #[must_use]
    pub fn metal4_fallback_reason(&self) -> String {
        self.engine.metal4_fallback_reason()
    }

    /// Returns the active zero-copy mmap weight alignment (`8` or `16`).
    #[must_use]
    pub fn min_nocopy_align(&self) -> u32 {
        self.engine.min_nocopy_align()
    }

    /// Current total allocated KV cache + DFlash ring footprint across all live Metal slots.
    #[must_use]
    pub fn kv_cache_bytes(&self) -> u64 {
        self.engine.kv_bytes().unwrap_or(0)
    }

    /// Resets default slot `0` completely.
    pub fn reset_cache(&mut self) {
        let _ = self.engine.slot_bind(0);
        let _ = self.engine.reset();
        self.cached_tokens.clear();
    }

    /// Encodes a multi-turn conversation using the model's exact family chat template.
    #[must_use]
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Value]>,
        effort: ReasoningEffort,
        enable_thinking: bool,
    ) -> (Vec<u32>, bool) {
        let has_tools = tools.is_some_and(|t| !t.is_empty());
        let prefilled_user =
            self.config.family == UnivFamily::MuseGlimmer && !enable_thinking && !has_tools;
        let prompt =
            render_universal_prompt(self.config.family, messages, tools, effort, enable_thinking);
        let ids: Vec<u32> = self
            .tokenizer
            .encode_segment(&prompt, true)
            .into_iter()
            .map(|t| t.0)
            .collect();
        (ids, prefilled_user)
    }

    /// Legacy single-slot `HotSession` generation helper (used by CLI bench/unit tests).
    pub fn generate_streaming<F>(
        &mut self,
        prompt_ids: &[u32],
        prefilled_user: bool,
        params: &UniversalGenParams,
        mut on_event: F,
    ) -> Result<UniversalGenOutcome, ModelError>
    where
        F: FnMut(UnivStreamEvent),
    {
        if prompt_ids.is_empty() {
            return Err(ModelError::InvalidShape("empty prompt_ids".into()));
        }
        let t_start = Instant::now();
        self.engine
            .slot_bind(0)
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;

        let lcp = longest_common_prefix(&self.cached_tokens, prompt_ids)
            .min(prompt_ids.len().saturating_sub(1));
        if lcp == 0 {
            self.engine
                .reset()
                .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
            self.cached_tokens.clear();
        } else if lcp < self.cached_tokens.len() {
            self.engine
                .truncate(u32::try_from(lcp).unwrap_or(u32::MAX))
                .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
            let actual_pos = self.engine.kv_pos().unwrap_or(0) as usize;
            self.cached_tokens.truncate(actual_pos);
        }
        let reuse_len = self
            .cached_tokens
            .len()
            .min(prompt_ids.len().saturating_sub(1));
        let suffix = &prompt_ids[reuse_len..];

        let has_penalty = params.presence_penalty.is_finite() && params.presence_penalty != 0.0;
        let fast_greedy = params.temperature <= 1e-5 && !has_penalty;
        let mut logits_buf = if fast_greedy {
            Vec::new()
        } else {
            vec![0.0_f32; self.config.vocab_size]
        };
        let mut rng = SplitMix64::new(params.seed.unwrap_or_else(seed_from_clock));

        let first_greedy = self
            .engine
            .prefill(suffix, (!fast_greedy).then_some(logits_buf.as_mut_slice()))
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        let first_tok = if fast_greedy {
            first_greedy
        } else {
            sample_logits(
                &logits_buf,
                params.temperature,
                params.top_p,
                params.top_k,
                params.min_p,
                params.presence_penalty,
                None,
                &[],
                &mut rng,
            )
        };
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let mut decode_state = UnivDecodeState::new_after_prefill(
            &self.config,
            &self.tokenizer,
            prompt_ids,
            reuse_len,
            prefilled_user,
            first_tok,
            rng,
            params,
            ttft_ms,
            &mut on_event,
        );
        let _ = run_solo_decode_loop(
            &self.engine,
            &self.config,
            &self.tokenizer,
            params,
            &mut decode_state,
            &mut on_event,
            &|| false,
            &|| false,
        )?;
        let kv_bytes = self.kv_cache_bytes();
        let (outcome, final_tokens) = decode_state.finalize(&self.config, kv_bytes, &mut on_event);
        self.cached_tokens = final_tokens;
        Ok(outcome)
    }
}

fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn seed_from_clock() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(42, |d| d.as_secs() ^ u64::from(d.subsec_nanos()))
}
