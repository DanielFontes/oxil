//! Lazy 30-block Direct Metal 4 Vision ViT tower (`vision_encoder`) and BLAKE3 `M5MediaCache`
//! for Mistral 5 (`NemoChonk`).
//!
//! Resolves all 276 BF16 Vision tensors exclusively from their shard (`3.11 GiB`), runs
//! on-demand Metal 4 encoding, caches merged BF16 embeddings across turns (`0 ms` Turn-2 hit),
//! and evicts the `3.11 GiB` ViT weight mapping immediately after encoding in `Lazy`/`Auto`
//! mode so peak RAM never overlaps with the 95B text trunk prefill.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use oxil_metal::mistral5_vision::{M5VisionInitDesc, M5VisionLayerDesc, Mistral5VisionMetalEngine};

use crate::ModelError;
use crate::media::{MediaInput, MediaKind, media_input_key_checked};
use crate::mistral5::config::{Mistral5Config, Mistral5VisionConfig};
use crate::mistral5::loader::{M5DType, Mistral5ShardSet};
use crate::mistral5::vision_preprocess::preprocess_mistral5_image;
use crate::qwen4::{ResolvedVisionMode, VisionMode};

const M5_MEDIA_CACHE_CAPACITY: usize = 16;

/// Encoded visual embeddings for one image produced by [`Mistral5VisionTower`].
#[derive(Debug, Clone)]
pub struct M5EncodedImage {
    /// Post-merge grid height (`gh / 2`).
    pub mh: usize,
    /// Post-merge grid width (`gw / 2`).
    pub mw: usize,
    /// Concatenated `[mh * mw * out_dim]` raw BF16 (`u16`) visual embeddings.
    pub embeds_bf16: Vec<u16>,
    /// Deterministic 32-byte BLAKE3 media identity hash (guards `HotSessionPool` against collisions).
    pub media_hash: [u8; 32],
}

/// Borrowed multimodal payload passed into `Mistral5SessionManager::generate_session_multimodal`.
#[derive(Debug, Clone, Copy)]
pub struct M5MultimodalPrompt<'a> {
    /// Special `[IMG]` placeholder token ID (`10`).
    pub img_token_id: u32,
    /// Concatenated raw BF16 embeddings across all images in prompt order.
    pub mm_embeds_bf16: &'a [u16],
    /// `(first_img_token_pos, media_hash)` for each image occurrence in `prompt_tokens`.
    pub media_spans: &'a [(usize, [u8; 32])],
}

/// Telemetry returned by [`Mistral5VisionTower::encode_images`].
#[derive(Debug, Clone, Copy, Default)]
pub struct M5VisionEncodeStats {
    /// Number of images satisfied directly from `M5MediaCache` (`0 ms`).
    pub cache_hits: usize,
    /// Number of images freshly encoded on GPU Metal 4.
    pub cache_misses: usize,
    /// Total wall-clock encoding duration in milliseconds (preprocess + GPU ViT + eviction).
    pub encode_ms: f64,
}

struct M5MediaCache {
    entries: VecDeque<([u8; 32], Arc<M5EncodedImage>)>,
}

impl M5MediaCache {
    fn new() -> Self {
        Self {
            entries: VecDeque::with_capacity(M5_MEDIA_CACHE_CAPACITY),
        }
    }

    fn get(&mut self, key: &[u8; 32]) -> Option<Arc<M5EncodedImage>> {
        let pos = self.entries.iter().position(|(k, _)| k == key)?;
        let item = self.entries.remove(pos)?;
        let out = Arc::clone(&item.1);
        self.entries.push_back(item);
        Some(out)
    }

    fn insert(&mut self, key: [u8; 32], val: Arc<M5EncodedImage>) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        }
        while self.entries.len() >= M5_MEDIA_CACHE_CAPACITY {
            self.entries.pop_front();
        }
        self.entries.push_back((key, val));
    }
}

struct LazyEvictGuard<'a> {
    engine: &'a Mistral5VisionMetalEngine,
    resident: &'a AtomicBool,
    should_evict: bool,
}

impl Drop for LazyEvictGuard<'_> {
    fn drop(&mut self) {
        if self.should_evict {
            let _ = self.engine.evict();
            self.resident.store(false, Ordering::Release);
        }
    }
}

/// Standalone lazy Direct Metal 4 Vision ViT tower for Mistral 5 (`NemoChonk`).
pub struct Mistral5VisionTower {
    cfg: Mistral5VisionConfig,
    resolved_mode: ResolvedVisionMode,
    engine: Mistral5VisionMetalEngine,
    encode_mu: Mutex<()>,
    resident_flag: AtomicBool,
    cache: Mutex<M5MediaCache>,
}

impl Mistral5VisionTower {
    /// Inspects `shards` and builds a lazy Vision ViT tower when all 276 BF16 vision tensors exist.
    ///
    /// Returns `Ok(None)` cleanly for text-only checkpoints (such as `Q3-Mixed`) or `VisionMode::Off`.
    pub fn try_from_shards(
        cfg: &Mistral5Config,
        shards: &Mistral5ShardSet,
        mode: VisionMode,
    ) -> Result<Option<Self>, ModelError> {
        if matches!(mode, VisionMode::Off) {
            return Ok(None);
        }
        let Some(vcfg) = cfg.vision.as_ref() else {
            return Ok(None);
        };
        if shards.get("vision_encoder.patch_conv.weight").is_none() {
            return Ok(None);
        }

        let init = build_vision_init_desc(cfg, vcfg, shards)?;
        let engine = Mistral5VisionMetalEngine::create(&init)
            .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
        // Default `Auto` -> `Lazy` on Mistral 5 so the 3.11 GiB ViT never competes with the 95B trunk.
        let resolved_mode = match mode {
            VisionMode::Eager => ResolvedVisionMode::Eager,
            VisionMode::Auto | VisionMode::Lazy => ResolvedVisionMode::Lazy,
            VisionMode::Off => return Ok(None),
        };
        if resolved_mode == ResolvedVisionMode::Eager {
            engine
                .warmup()
                .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
        }
        Ok(Some(Self {
            cfg: vcfg.clone(),
            resolved_mode,
            engine,
            encode_mu: Mutex::new(()),
            resident_flag: AtomicBool::new(resolved_mode == ResolvedVisionMode::Eager),
            cache: Mutex::new(M5MediaCache::new()),
        }))
    }

    /// Parsed Mistral 5 Vision configuration.
    #[must_use]
    pub const fn config(&self) -> &Mistral5VisionConfig {
        &self.cfg
    }

    /// Active residency policy (`Lazy` or `Eager`).
    #[must_use]
    pub const fn resolved_mode(&self) -> ResolvedVisionMode {
        self.resolved_mode
    }

    /// Returns `true` when the `3.11 GiB` BF16 Vision weights are currently mapped in GPU memory
    /// (lock-free atomic snapshot safe to poll from `/health`).
    #[must_use]
    pub fn is_resident(&self) -> bool {
        self.resident_flag.load(Ordering::Acquire)
    }

    /// Explicitly evicts the `3.11 GiB` ViT weights from unified RAM (`madvise(MADV_DONTNEED)` + `munmap`).
    pub fn evict(&self) -> Result<(), ModelError> {
        let _enc_lk = self
            .encode_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let res = self
            .engine
            .evict()
            .map_err(|e| ModelError::UnsupportedFormat(e.to_string()));
        if res.is_ok() {
            self.resident_flag.store(false, Ordering::Release);
        }
        res
    }

    /// Encodes all `inputs` into BF16 visual embeddings (serving hits from `M5MediaCache` in `0 ms`),
    /// and evicts ViT weights immediately afterward in `Lazy` mode so `0 GiB` idle RAM is retained.
    pub fn encode_images(
        &self,
        inputs: &[MediaInput],
        allow_local_paths: bool,
    ) -> Result<(Vec<Arc<M5EncodedImage>>, M5VisionEncodeStats), ModelError> {
        let t0 = Instant::now();
        let mut results: Vec<Option<Arc<M5EncodedImage>>> = vec![None; inputs.len()];
        let mut misses: Vec<(usize, [u8; 32])> = Vec::new();
        let mut stats = M5VisionEncodeStats::default();

        // Validate every input policy BEFORE touching the cache (prevents allow_local_paths bypass).
        let mut keys = Vec::with_capacity(inputs.len());
        for input in inputs {
            if input.kind != MediaKind::Image {
                return Err(ModelError::InvalidShape(
                    "Mistral 5 Vision currently supports still images only (`image_url` / `image`)"
                        .into(),
                ));
            }
            keys.push(media_input_key_checked(input, allow_local_paths)?);
        }

        {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (idx, key) in keys.into_iter().enumerate() {
                if let Some(hit) = cache.get(&key) {
                    results[idx] = Some(hit);
                    stats.cache_hits += 1;
                } else {
                    misses.push((idx, key));
                }
            }
        }

        if !misses.is_empty() {
            let _enc_lk = self
                .encode_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _evict_guard = LazyEvictGuard {
                engine: &self.engine,
                resident: &self.resident_flag,
                should_evict: self.resolved_mode == ResolvedVisionMode::Lazy,
            };
            for (idx, key) in misses {
                {
                    let mut cache = self
                        .cache
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if let Some(hit) = cache.get(&key) {
                        results[idx] = Some(hit);
                        stats.cache_hits += 1;
                        continue;
                    }
                }
                let proc_img =
                    preprocess_mistral5_image(&inputs[idx].source, &self.cfg, allow_local_paths)?;
                self.resident_flag.store(true, Ordering::Release);
                let embeds_bf16 = self
                    .engine
                    .encode(&proc_img.img_chw_f32, proc_img.gh, proc_img.gw)
                    .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
                let enc = Arc::new(M5EncodedImage {
                    mh: proc_img.mh,
                    mw: proc_img.mw,
                    embeds_bf16,
                    media_hash: key,
                });
                let mut cache = self
                    .cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                cache.insert(key, Arc::clone(&enc));
                results[idx] = Some(enc);
                stats.cache_misses += 1;
            }
        }

        stats.encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let out: Vec<Arc<M5EncodedImage>> = results.into_iter().flatten().collect();
        if out.len() != inputs.len() {
            return Err(ModelError::InvalidShape(
                "internal vision encoding count mismatch".into(),
            ));
        }
        Ok((out, stats))
    }
}

fn require_bf16_off(
    shards: &Mistral5ShardSet,
    name: &str,
    expected_shard: usize,
) -> Result<u64, ModelError> {
    let loc = shards.require(name)?;
    if loc.dtype != M5DType::Bf16 {
        return Err(ModelError::UnsupportedFormat(format!(
            "Mistral 5 Vision weight `{name}` must be BF16, got {:?}",
            loc.dtype
        )));
    }
    if loc.shard_idx != expected_shard {
        return Err(ModelError::UnsupportedFormat(format!(
            "Mistral 5 Vision weight `{name}` resides in shard {} (expected shard {expected_shard})",
            loc.shard_idx
        )));
    }
    u64::try_from(loc.file_offset)
        .map_err(|_| ModelError::InvalidShape(format!("offset overflow for `{name}`")))
}

fn build_vision_init_desc(
    cfg: &Mistral5Config,
    vcfg: &Mistral5VisionConfig,
    shards: &Mistral5ShardSet,
) -> Result<M5VisionInitDesc, ModelError> {
    let patch_loc = shards.require("vision_encoder.patch_conv.weight")?;
    let shard_idx = patch_loc.shard_idx;
    let shard_path = shards
        .shard_paths
        .get(shard_idx)
        .ok_or_else(|| ModelError::MissingWeight("vision shard path missing".into()))?
        .to_string_lossy()
        .into_owned();

    let patch_conv_off = require_bf16_off(shards, "vision_encoder.patch_conv.weight", shard_idx)?;
    let ln_pre_off = require_bf16_off(shards, "vision_encoder.ln_pre.weight", shard_idx)?;
    let pre_mm_norm_off = require_bf16_off(shards, "pre_mm_projector_norm.weight", shard_idx)?;
    let patch_merger_off =
        require_bf16_off(shards, "patch_merger.merging_layer.weight", shard_idx)?;
    let adapter_w_in_off =
        require_bf16_off(shards, "vision_language_adapter.w_in.weight", shard_idx)?;
    let adapter_w_out_off =
        require_bf16_off(shards, "vision_language_adapter.w_out.weight", shard_idx)?;

    let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
    for l in 0..vcfg.num_hidden_layers {
        let p = format!("vision_encoder.transformer.layers.{l}");
        layers.push(M5VisionLayerDesc {
            attn_norm_off: require_bf16_off(
                shards,
                &format!("{p}.attention_norm.weight"),
                shard_idx,
            )?,
            wq_off: require_bf16_off(shards, &format!("{p}.attention.wq.weight"), shard_idx)?,
            wk_off: require_bf16_off(shards, &format!("{p}.attention.wk.weight"), shard_idx)?,
            wv_off: require_bf16_off(shards, &format!("{p}.attention.wv.weight"), shard_idx)?,
            wo_off: require_bf16_off(shards, &format!("{p}.attention.wo.weight"), shard_idx)?,
            ffn_norm_off: require_bf16_off(shards, &format!("{p}.ffn_norm.weight"), shard_idx)?,
            w1_off: require_bf16_off(shards, &format!("{p}.feed_forward.w1.weight"), shard_idx)?,
            w2_off: require_bf16_off(shards, &format!("{p}.feed_forward.w2.weight"), shard_idx)?,
            w3_off: require_bf16_off(shards, &format!("{p}.feed_forward.w3.weight"), shard_idx)?,
        });
    }

    Ok(M5VisionInitDesc {
        shard_path,
        hidden_dim: u32::try_from(vcfg.hidden_size)
            .map_err(|_| ModelError::InvalidShape("vision hidden_size overflow".into()))?,
        intermediate_dim: u32::try_from(vcfg.intermediate_size)
            .map_err(|_| ModelError::InvalidShape("vision intermediate_size overflow".into()))?,
        num_heads: u32::try_from(vcfg.num_attention_heads)
            .map_err(|_| ModelError::InvalidShape("vision num_attention_heads overflow".into()))?,
        patch_size: u32::try_from(vcfg.patch_size)
            .map_err(|_| ModelError::InvalidShape("vision patch_size overflow".into()))?,
        out_dim: u32::try_from(cfg.dim)
            .map_err(|_| ModelError::InvalidShape("model dim overflow".into()))?,
        rope_theta: vcfg.rope_theta,
        norm_eps: vcfg.norm_eps,
        patch_conv_off,
        ln_pre_off,
        pre_mm_norm_off,
        patch_merger_off,
        adapter_w_in_off,
        adapter_w_out_off,
        layers,
    })
}
