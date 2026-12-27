//! Pure Direct Metal 4 implementation of Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`).
//!
//! Covers Tekken v15 tokenization, v15 reasoning/tool chat templates, zero-copy `mmap`
//! Megatron safetensors loading, native MXFP4/FP8/Q3-Mixed execution, chunked MMA prefill,
//! FP8 & TQ4 DSA KV caches (up to 1M tokens), and lossless `MTP depth=3` (`L=4`) decode.

mod adaptive_mtp;
pub mod batch;
mod batch_mtp;
mod builder;
mod builder_gguf;
mod builder_mlx;
mod chat_template;
pub mod chunking;
mod config;
mod config_gguf;
mod config_mlx;
#[cfg(test)]
mod fitq_tests;
pub mod hot_pool;
mod hot_pool_route;
pub mod hypic;
mod loader;
#[cfg(test)]
mod mlx_test_fixtures;
#[cfg(test)]
mod mlx_test_quant;
#[cfg(test)]
mod mlx_tests;
mod sampling;
mod session_decode;
mod session_exec;
mod span_cache;
mod tekken;
pub mod vision;
pub mod vision_preprocess;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use oxil_metal::mistral5::{M5MemStats, Mistral5MetalEngine};

use crate::ModelError;
use crate::media::MediaInput;
use crate::qwen4::{ResolvedVisionMode, VisionMode};

pub use adaptive_mtp::M5AdaptiveMtp;
pub use batch::{
    M5_BATCH_PERSIST_MIN_TOKENS, M5_MAX_BATCH_STREAMS, M5PreparedBatchSlot, M5SlotCheckpoint,
    M5YieldableOutcome, Mistral5BatchSlotGuard, default_m5_max_batch_size,
};
pub use chat_template::{
    M5ImageGrid, encode_mistral5_chat, encode_mistral5_chat_multimodal,
    encode_mistral5_chat_multimodal_with_span_cache, encode_mistral5_chat_with_span_cache,
    parse_mistral5_completion,
};
pub use chunking::{M5PromptChunk, compute_m5_model_fingerprint, split_m5_prompt_chunks};
pub use config::{
    Mistral5BlockSpec, Mistral5Config, Mistral5ExpertFormat, Mistral5FfnKind, Mistral5MixerKind,
    Mistral5VisionConfig,
};
pub use hot_pool::{
    M5CacheMode, M5HotPoolConfig, M5PoolStats, M5PrefillReport, Mistral5SessionManager,
    default_m5_hot_pool_bytes,
};
pub use hypic::{
    HYPIC_M5_ANCHOR_LEN, HYPIC_M5_GDP_PROBE_LAYERS, HYPIC_M5_SEAM_TOKENS, HypicStitchSpan,
    compute_anchor32_hash, plan_hypic_m5_stitches,
};
pub use loader::{M5DType, M5TensorLoc, Mistral5ShardSet};
pub use sampling::{M5ThinkBudgetGuard, SplitMix64};
pub(crate) use sampling::{sample_from_logits, verify_sampled_draft};
pub use span_cache::M5ExactSpanCache;
pub use tekken::TekkenTokenizer;
pub use vision::{
    M5EncodedImage, M5MultimodalPrompt, M5VisionEncodeStats, Mistral5VisionTower,
    discover_mistral5_vision_dir, is_mistral5_vision_dir,
};

/// KV cache precision for Mistral 5's 8 DSA layers (and MTP DSA layer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mistral5KvMode {
    /// Exact Mistral FP8 E4M3 + UE8M0 (`528 B/row`, `~4.2 GiB` at 1M context).
    #[default]
    Fp8,
    /// OXIL 4-bit affine TQ4 (`288 B/row`, `~2.3 GiB` at 1M context).
    Tq4,
}

/// Loading options for [`Mistral5Model`].
#[derive(Debug, Clone, Copy)]
pub struct Mistral5LoadOptions {
    /// DSA KV cache mode (`Fp8` or `Tq4`).
    pub kv_mode: Mistral5KvMode,
    /// Enable integrated `MTP depth=3` speculative decoding (`L=4` lossless verification).
    pub enable_mtp: bool,
    /// Quantize `qscale_weight` trunk layers on load to compact FP8 E4M3 + UE8M0 (saves ~1.2 GiB).
    pub quantize_trunk_fp8: bool,
    /// Lazy / eager / off residency mode for the `30`-block Pixtral Vision ViT (`Auto` -> `Lazy`).
    pub vision_mode: VisionMode,
}

impl Default for Mistral5LoadOptions {
    fn default() -> Self {
        Self {
            kv_mode: Mistral5KvMode::Fp8,
            enable_mtp: true,
            quantize_trunk_fp8: true,
            vision_mode: VisionMode::Auto,
        }
    }
}

/// Sampling parameters for Mistral 5 generation (supports `temp`, `top_p`, `top_k`, `min_p`).
#[derive(Debug, Clone, Copy)]
pub struct Mistral5SampleParams {
    /// Temperature (`0.0` = exact greedy argmax).
    pub temperature: f32,
    /// Nucleus sampling threshold (`1.0` = disabled).
    pub top_p: f32,
    /// Top-k cutoff (`0` = disabled).
    pub top_k: usize,
    /// Min-p threshold (`0.005` is Mistral 5's recommended default when `temperature > 0`).
    pub min_p: f32,
    /// Deterministic PRNG seed for reproducible sampling.
    pub seed: u64,
}

impl Default for Mistral5SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.005,
            seed: 42,
        }
    }
}

/// Detailed performance and speculative acceptance metrics for a Mistral 5 generation run.
#[derive(Debug, Clone, Default)]
pub struct Mistral5DecodeStats {
    /// Total prompt tokens prefilled.
    pub prompt_tokens: usize,
    /// Total completion tokens generated.
    pub completion_tokens: usize,
    /// Prefill wall-clock duration in milliseconds.
    pub prefill_ms: f64,
    /// Decode wall-clock duration in milliseconds.
    pub decode_ms: f64,
    /// Total target verify steps executed during decode.
    pub verify_steps: usize,
    /// Total MTP draft tokens proposed across all steps.
    pub draft_proposed: usize,
    /// Total MTP draft tokens accepted by the target model.
    pub draft_accepted: usize,
    /// Cumulative milliseconds spent inside `mtp_draft`.
    pub draft_ms: f64,
    /// Cumulative milliseconds spent inside target `forward`.
    pub verify_ms: f64,
    /// Cumulative milliseconds spent inside `commit_spec`.
    pub commit_ms: f64,
    /// Whether MTP speculative decoding was active.
    pub mtp_used: bool,
}

impl Mistral5DecodeStats {
    /// Average tokens produced per target verify step (`al = completion / verify_steps`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn avg_accept_len(&self) -> f64 {
        if self.verify_steps == 0 {
            0.0
        } else {
            self.completion_tokens as f64 / self.verify_steps as f64
        }
    }

    /// Prefill throughput in tokens per second.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn prefill_tok_s(&self) -> f64 {
        if self.prefill_ms <= 0.0 {
            0.0
        } else {
            self.prompt_tokens as f64 / (self.prefill_ms / 1000.0)
        }
    }

    /// Decode throughput in tokens per second.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_ms <= 0.0 {
            0.0
        } else {
            self.completion_tokens as f64 / (self.decode_ms / 1000.0)
        }
    }
}

/// Complete Pure Direct Metal 4 Mistral 5 model runtime.
pub struct Mistral5Model {
    /// Parsed `params.json` configuration.
    pub config: Mistral5Config,
    /// Tekken v15 BPE tokenizer.
    pub tokenizer: TekkenTokenizer,
    engine: Mistral5MetalEngine,
    vision: Option<Mistral5VisionTower>,
    model_dir: PathBuf,
    model_fingerprint: [u8; 32],
    mtp_enabled: bool,
    used_metal4: bool,
    mapped_weight_bytes: u64,
    owned_weight_bytes: u64,
    kv_mode: Mistral5KvMode,
    load_ms: f64,
}

impl Mistral5Model {
    /// Loads a Mistral 5 checkpoint directory (`params.json` + `tekken.json` + `.safetensors`),
    /// MLX `mistral_large5` directory, or GGUF v3 `nemochonk` file/directory.
    pub fn load(model_dir: &Path, opts: Mistral5LoadOptions) -> Result<Self, ModelError> {
        let t0 = Instant::now();
        let (config, tokenizer, vision, init_desc) =
            if config_gguf::is_gguf_mistral5_path(model_dir) {
                let catalog = crate::gguf::GgufCatalog::open(model_dir)?;
                let config = config_gguf::load_gguf_config(&catalog, model_dir)?;
                let tokenizer = TekkenTokenizer::from_gguf(catalog.primary())?;
                let vision = Mistral5VisionTower::try_from_shards(
                    &config,
                    None,
                    opts.vision_mode,
                    Some(model_dir),
                )?;
                let init_desc =
                    builder_gguf::build_gguf_engine_init_desc(&config, &catalog, model_dir, opts)?;
                (config, tokenizer, vision, init_desc)
            } else {
                let config = Mistral5Config::load(model_dir)?;
                let tokenizer = TekkenTokenizer::load(model_dir)?;
                let shards = Mistral5ShardSet::open(model_dir)?;
                let vision = Mistral5VisionTower::try_from_shards(
                    &config,
                    Some(&shards),
                    opts.vision_mode,
                    Some(model_dir),
                )?;
                let init_desc = builder::build_engine_init_desc(&config, &shards, opts)?;
                (config, tokenizer, vision, init_desc)
            };
        let mtp_enabled = init_desc.mtp.enabled;
        let model_fingerprint = compute_m5_model_fingerprint(
            model_dir,
            &config,
            opts.kv_mode,
            mtp_enabled,
            opts.quantize_trunk_fp8,
        );
        let engine = Mistral5MetalEngine::create(&init_desc)
            .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
        let init_mem = engine.mem_stats().ok();
        let used_metal4 = init_mem.as_ref().is_some_and(|m| m.used_metal4);
        let mapped_weight_bytes = init_mem.as_ref().map_or(0, |m| m.mapped_shard_bytes);
        let owned_weight_bytes = init_mem.as_ref().map_or(0, |m| m.owned_weight_bytes);
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Self {
            config,
            tokenizer,
            engine,
            vision,
            model_dir: model_dir.to_path_buf(),
            model_fingerprint,
            mtp_enabled,
            used_metal4,
            mapped_weight_bytes,
            owned_weight_bytes,
            kv_mode: opts.kv_mode,
            load_ms,
        })
    }

    /// Returns `true` when the `30`-block Vision ViT tower is available on this checkpoint.
    #[must_use]
    pub const fn vision_loaded(&self) -> bool {
        self.vision.is_some()
    }

    /// Returns the resolved Vision residency mode (`None` if disabled or text-only checkpoint).
    #[must_use]
    pub fn vision_mode(&self) -> Option<ResolvedVisionMode> {
        self.vision.as_ref().map(Mistral5VisionTower::resolved_mode)
    }

    /// Returns `true` when the `3.11 GiB` Vision weights are currently mapped in unified GPU RAM.
    #[must_use]
    pub fn vision_resident(&self) -> bool {
        self.vision
            .as_ref()
            .is_some_and(Mistral5VisionTower::is_resident)
    }

    /// Optional reference to the standalone Vision ViT tower.
    #[must_use]
    pub const fn vision_tower(&self) -> Option<&Mistral5VisionTower> {
        self.vision.as_ref()
    }

    /// Encodes `inputs` via the lazy Direct Metal 4 Vision ViT tower (`M5MediaCache` + auto-evict).
    pub fn encode_images(
        &self,
        inputs: &[MediaInput],
        allow_local_paths: bool,
    ) -> Result<(Vec<Arc<M5EncodedImage>>, M5VisionEncodeStats), ModelError> {
        let tower = self.vision.as_ref().ok_or_else(|| {
            ModelError::InvalidShape(
                "this Mistral 5 checkpoint has no vision_encoder weights loaded (or --vision off)"
                    .into(),
            )
        })?;
        tower.encode_images(inputs, allow_local_paths)
    }

    /// Underlying Direct Metal 4 execution engine (multi-slot + residency + state FFI).
    #[must_use]
    pub const fn engine(&self) -> &Mistral5MetalEngine {
        &self.engine
    }

    /// Checkpoint directory path on disk.
    #[must_use]
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// 32-byte BLAKE3 model fingerprint (weights + config + `kv_mode` + `mtp`).
    #[must_use]
    pub const fn model_fingerprint(&self) -> &[u8; 32] {
        &self.model_fingerprint
    }

    /// Cold load time in milliseconds.
    #[must_use]
    pub const fn load_ms(&self) -> f64 {
        self.load_ms
    }

    /// Returns whether MTP depth=3 speculative decoding is loaded and active.
    #[must_use]
    pub const fn mtp_enabled(&self) -> bool {
        self.mtp_enabled
    }

    /// Returns whether the Direct Metal 4 backend is active (lock-free cached at load).
    #[must_use]
    pub const fn used_metal4(&self) -> bool {
        self.used_metal4
    }

    /// Immutable zero-copy mmap weight bytes (lock-free cached at load for `/health`).
    #[must_use]
    pub const fn mapped_weight_bytes(&self) -> u64 {
        self.mapped_weight_bytes
    }

    /// Immutable GPU-owned weight slab bytes (lock-free cached at load for `/health`).
    #[must_use]
    pub const fn owned_weight_bytes(&self) -> u64 {
        self.owned_weight_bytes
    }

    /// Active KV cache precision mode.
    #[must_use]
    pub const fn kv_mode(&self) -> Mistral5KvMode {
        self.kv_mode
    }

    /// Resets all GDP recurrent states and DSA/MTP KV caches to position `0`.
    pub fn reset_cache(&self) -> Result<(), ModelError> {
        self.engine
            .reset_cache()
            .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))
    }

    /// Returns live Metal 4 memory, KV position, and backend stats.
    pub fn mem_stats(&self) -> Result<M5MemStats, ModelError> {
        self.engine
            .mem_stats()
            .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))
    }

    /// Copies the last committed post-norm hidden state `[dim]` (FP32) for oracle parity checks.
    pub fn copy_last_hidden(&self) -> Result<Vec<f32>, ModelError> {
        let mut out = vec![0.0f32; self.config.dim];
        self.engine
            .copy_last_hidden(&mut out)
            .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
        Ok(out)
    }

    /// Prefills `prompt_tokens` in chunks of `chunk_size` (recommended `64` or `128`),
    /// returning `(last_argmax_token, optional_last_logits, prefill_ms)`.
    pub fn prefill(
        &self,
        prompt_tokens: &[u32],
        chunk_size: usize,
        need_logits: bool,
        sync_mtp: bool,
    ) -> Result<(u32, Vec<f32>, f64), ModelError> {
        if prompt_tokens.is_empty() {
            return Err(ModelError::InvalidShape("empty prompt".to_owned()));
        }
        let base_chunk = chunk_size.clamp(1, 1024);
        let t0 = Instant::now();
        let mut last_tok = 0u32;
        let mut logits = if need_logits {
            vec![0.0f32; self.config.vocab_size]
        } else {
            Vec::new()
        };
        let total = prompt_tokens.len();
        let mut pos = 0usize;
        while pos < total {
            let end = (pos + base_chunk).min(total);
            if end < total {
                self.engine
                    .forward_no_head(&prompt_tokens[pos..end], sync_mtp && self.mtp_enabled)
                    .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
            } else {
                let out = self
                    .engine
                    .forward(
                        &prompt_tokens[pos..end],
                        need_logits,
                        false,
                        false,
                        sync_mtp && self.mtp_enabled,
                        if need_logits { &mut logits } else { &mut [] },
                    )
                    .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
                if let Some(&tok) = out.argmax_tokens.last() {
                    last_tok = tok;
                }
            }
            pos = end;
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((last_tok, logits, prefill_ms))
    }

    /// Runs a single-token (`L=1`) decode loop without MTP (baseline & parity reference).
    pub fn generate_l1<F>(
        &self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        sample: Mistral5SampleParams,
        chunk_size: usize,
        mut on_token: F,
    ) -> Result<(Vec<u32>, Mistral5DecodeStats), ModelError>
    where
        F: FnMut(u32) -> bool,
    {
        self.reset_cache()?;
        let need_logits = sample.temperature > 0.0;
        let (first_argmax, mut logits_buf, prefill_ms) =
            self.prefill(prompt_tokens, chunk_size, need_logits, false)?;
        let mut rng = SplitMix64::new(sample.seed);
        let mut generated = Vec::with_capacity(max_tokens);
        let mut stats = Mistral5DecodeStats {
            prompt_tokens: prompt_tokens.len(),
            prefill_ms,
            mtp_used: false,
            ..Mistral5DecodeStats::default()
        };
        if max_tokens == 0 {
            return Ok((generated, stats));
        }

        let eos = self.tokenizer.eos_id().0;
        let mut cur_tok = if need_logits {
            sample_from_logits(&logits_buf, sample, &mut rng)
        } else {
            first_argmax
        };

        let t_dec = Instant::now();
        generated.push(cur_tok);
        stats.completion_tokens = 1;
        if cur_tok == eos || !on_token(cur_tok) || generated.len() >= max_tokens {
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok((generated, stats));
        }

        if need_logits && logits_buf.len() < self.config.vocab_size {
            logits_buf.resize(self.config.vocab_size, 0.0);
        }

        while generated.len() < max_tokens {
            let t_step = Instant::now();
            let out = self
                .engine
                .forward(
                    &[cur_tok],
                    need_logits,
                    false,
                    false,
                    false,
                    if need_logits {
                        &mut logits_buf[..self.config.vocab_size]
                    } else {
                        &mut []
                    },
                )
                .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
            stats.verify_ms += t_step.elapsed().as_secs_f64() * 1000.0;
            stats.verify_steps += 1;

            let next_tok = if need_logits {
                sample_from_logits(&logits_buf[..self.config.vocab_size], sample, &mut rng)
            } else {
                out.argmax_tokens.first().copied().unwrap_or(eos)
            };
            generated.push(next_tok);
            stats.completion_tokens = generated.len();
            if next_tok == eos || !on_token(next_tok) {
                break;
            }
            cur_tok = next_tok;
        }
        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        Ok((generated, stats))
    }

    /// Runs lossless `MTP depth=3` (`L=4` tokens per GPU pass) speculative generation.
    ///
    /// - At `temperature == 0.0`: **100% bit-exact** against [`Self::generate_l1`].
    /// - At `temperature > 0.0`: **exact zero-bias** rejection sampling from the target
    ///   `temp + top_k + top_p + min_p` distribution.
    pub fn generate_mtp<F>(
        &self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        sample: Mistral5SampleParams,
        chunk_size: usize,
        mut on_token: F,
    ) -> Result<(Vec<u32>, Mistral5DecodeStats), ModelError>
    where
        F: FnMut(u32) -> bool,
    {
        if !self.mtp_enabled {
            return self.generate_l1(prompt_tokens, max_tokens, sample, chunk_size, on_token);
        }
        self.reset_cache()?;
        let need_logits = sample.temperature > 0.0;
        let (first_argmax, first_logits, prefill_ms) =
            self.prefill(prompt_tokens, chunk_size, need_logits, true)?;
        let mut rng = SplitMix64::new(sample.seed);
        let mut generated = Vec::with_capacity(max_tokens);
        let mut stats = Mistral5DecodeStats {
            prompt_tokens: prompt_tokens.len(),
            prefill_ms,
            mtp_used: true,
            ..Mistral5DecodeStats::default()
        };
        if max_tokens == 0 {
            return Ok((generated, stats));
        }

        let eos = self.tokenizer.eos_id().0;
        let mut mtp_gov = M5AdaptiveMtp::new(self.config.mtp_depth);
        let mut cur_tok = if need_logits {
            sample_from_logits(&first_logits, sample, &mut rng)
        } else {
            first_argmax
        };

        let t_dec = Instant::now();
        generated.push(cur_tok);
        stats.completion_tokens = 1;
        if cur_tok == eos || !on_token(cur_tok) || generated.len() >= max_tokens {
            stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            return Ok((generated, stats));
        }

        let v = self.config.vocab_size;
        let mut verify_logits = if need_logits {
            vec![0.0f32; 4 * v]
        } else {
            Vec::new()
        };
        let mut verify_buf = Vec::with_capacity(4);

        let mut prefetched_drafts: Option<Vec<u32>> = None;
        let mut prev_commit_ms = 0.0f64;
        while generated.len() < max_tokens {
            let remaining = max_tokens - generated.len();
            let d = mtp_gov.next_depth(remaining);
            if d == 0 && prefetched_drafts.is_none() {
                let t_vf = Instant::now();
                let step = self
                    .engine
                    .forward(
                        &[cur_tok],
                        need_logits,
                        false,
                        false,
                        true,
                        if need_logits {
                            &mut verify_logits[..v]
                        } else {
                            &mut []
                        },
                    )
                    .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
                let l1_ms = t_vf.elapsed().as_secs_f64() * 1000.0;
                stats.verify_ms += l1_ms;
                stats.verify_steps += 1;
                mtp_gov.observe(0, 0, 0, l1_ms);
                prev_commit_ms = 0.0;

                let next_tok = if need_logits {
                    sample_from_logits(&verify_logits[..v], sample, &mut rng)
                } else {
                    step.argmax_tokens.first().copied().unwrap_or(eos)
                };
                generated.push(next_tok);
                stats.completion_tokens = generated.len();
                if next_tok == eos || !on_token(next_tok) || generated.len() >= max_tokens {
                    break;
                }
                cur_tok = next_tok;
                continue;
            }

            let mut draft_ms_step = 0.0f64;
            let drafts = if let Some(mut pf) = prefetched_drafts.take() {
                if pf.len() > d as usize {
                    pf.truncate(d as usize);
                }
                pf
            } else if d > 0 {
                let t_dr = Instant::now();
                let dr = self
                    .engine
                    .mtp_draft(cur_tok, d)
                    .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?
                    .draft_tokens;
                draft_ms_step = t_dr.elapsed().as_secs_f64() * 1000.0;
                stats.draft_ms += draft_ms_step;
                dr
            } else {
                Vec::new()
            };
            stats.draft_proposed += drafts.len();

            verify_buf.clear();
            verify_buf.push(cur_tok);
            verify_buf.extend_from_slice(&drafts);
            let l_len = verify_buf.len();

            let t_vf = Instant::now();
            let step = self
                .engine
                .forward(
                    &verify_buf,
                    false,
                    need_logits,
                    true,
                    false,
                    if need_logits {
                        &mut verify_logits[..l_len * v]
                    } else {
                        &mut []
                    },
                )
                .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
            let vf_ms = t_vf.elapsed().as_secs_f64() * 1000.0;
            stats.verify_ms += vf_ms;
            stats.verify_steps += 1;

            let mut accepted_in_verify = 1usize; // cur_tok itself is always committed
            let mut stopped = false;
            let mut next_tok = eos;
            let mut matched_all = true;

            for (i, &cand) in drafts.iter().enumerate() {
                if need_logits {
                    let row = &verify_logits[i * v..(i + 1) * v];
                    match verify_sampled_draft(row, cand, sample, &mut rng) {
                        Ok(()) => {
                            stats.draft_accepted += 1;
                            accepted_in_verify += 1;
                            generated.push(cand);
                            if cand == eos || !on_token(cand) || generated.len() >= max_tokens {
                                stopped = true;
                                matched_all = false;
                                break;
                            }
                        }
                        Err(correction) => {
                            next_tok = correction;
                            matched_all = false;
                            break;
                        }
                    }
                } else {
                    let tgt = step.argmax_tokens.get(i).copied().unwrap_or(eos);
                    if tgt == cand {
                        stats.draft_accepted += 1;
                        accepted_in_verify += 1;
                        generated.push(cand);
                        if cand == eos || !on_token(cand) || generated.len() >= max_tokens {
                            stopped = true;
                            matched_all = false;
                            break;
                        }
                    } else {
                        next_tok = tgt;
                        matched_all = false;
                        break;
                    }
                }
            }

            if matched_all {
                let last_idx = drafts.len();
                next_tok = if need_logits {
                    let row = &verify_logits[last_idx * v..(last_idx + 1) * v];
                    sample_from_logits(row, sample, &mut rng)
                } else {
                    step.argmax_tokens.get(last_idx).copied().unwrap_or(eos)
                };
            }

            let used_d = u32::try_from(drafts.len()).unwrap_or(0);
            mtp_gov.observe(
                used_d,
                drafts.len(),
                accepted_in_verify.saturating_sub(1),
                draft_ms_step + vf_ms + prev_commit_ms,
            );

            if stopped {
                let t_cm = Instant::now();
                self.engine
                    .commit_spec(&verify_buf[..accepted_in_verify])
                    .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
                stats.completion_tokens = generated.len();
                break;
            }

            generated.push(next_tok);
            stats.completion_tokens = generated.len();
            let stop_after_next =
                next_tok == eos || !on_token(next_tok) || generated.len() >= max_tokens;
            let next_d = if stop_after_next {
                0
            } else {
                mtp_gov.next_depth(max_tokens - generated.len())
            };

            let t_cm = Instant::now();
            if next_d > 0 {
                let fused = self
                    .engine
                    .commit_spec_and_mtp_draft(&verify_buf[..accepted_in_verify], next_tok, next_d)
                    .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
                prefetched_drafts = Some(fused.draft_tokens);
                prev_commit_ms = t_cm.elapsed().as_secs_f64() * 1000.0;
                stats.commit_ms += prev_commit_ms;
            } else {
                self.engine
                    .commit_spec(&verify_buf[..accepted_in_verify])
                    .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
                prev_commit_ms = 0.0;
                stats.commit_ms += t_cm.elapsed().as_secs_f64() * 1000.0;
            }

            if stop_after_next {
                break;
            }
            cur_tok = next_tok;
        }

        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        Ok((generated, stats))
    }
}
