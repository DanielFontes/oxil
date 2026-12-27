//! Lazy 30-block Direct Metal 4 Vision ViT tower (`vision_encoder`) and BLAKE3 `M5MediaCache`
//! for Mistral 5 (`NemoChonk`).
//!
//! Resolves all 276 Vision tensors — either embedded BF16 (`3.11 GiB` in shard 3) or a standalone
//! block-32 FP8 E4M3 + UE8M0 add-on (`1.61 GiB`, `oxil-engine/Mistral5-Vision-FP8`) auto-discovered
//! on disk — runs on-demand Direct Metal 4 encoding, caches merged BF16 embeddings across turns
//! (`0 ms` Turn-2 hit), and evicts the ViT weight mapping immediately after encoding in `Lazy`/`Auto`
//! mode so `0.0 MiB` idle RAM is retained and peak RAM never overlaps with the 95B text trunk prefill.

use std::collections::VecDeque;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use oxil_metal::mistral5_vision::{M5VisionInitDesc, M5VisionLayerDesc, Mistral5VisionMetalEngine};
use serde_json::Value;

use crate::ModelError;
use crate::media::{MediaInput, MediaKind, media_input_key_checked};
use crate::mistral5::config::{Mistral5Config, Mistral5VisionConfig};
use crate::mistral5::loader::{M5DType, Mistral5ShardSet};
use crate::mistral5::vision_preprocess::preprocess_mistral5_image;
use crate::qwen4::{ResolvedVisionMode, VisionMode};

const M5_MEDIA_CACHE_CAPACITY: usize = 16;

/// Discovers an installed standalone `Mistral5-Vision-FP8` add-on directory on disk.
///
/// Checks `OXIL_M5_VISION_MODEL` (set to `off`/`none` to disable standalone auto-discovery),
/// `~/.cache/oxil/models/Mistral5-Vision-FP8`, `~/.cache/oxil/models/mistral5-vision-fp8`,
/// `~/models/oxil-engine/Mistral5-Vision-FP8`, `~/models/Mistral5-Vision-FP8`, and
/// `~/models/mistral5-vision-fp8`.
#[must_use]
pub fn discover_mistral5_vision_dir() -> Option<PathBuf> {
    discover_mistral5_vision_dir_for(None)
}

/// Discovers a standalone `Mistral5-Vision-FP8` add-on directory, checking sibling folders next to
/// `model_dir` (`<model-dir>/../Mistral5-Vision-FP8`, Issue #73) before standard `HOME` locations.
#[must_use]
pub fn discover_mistral5_vision_dir_for(model_dir: Option<&Path>) -> Option<PathBuf> {
    if let Ok(explicit) = env::var("OXIL_M5_VISION_MODEL") {
        let trimmed = explicit.trim();
        if trimmed.eq_ignore_ascii_case("off") || trimmed.eq_ignore_ascii_case("none") {
            return None;
        }
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if is_mistral5_vision_dir(&p) {
                return Some(p);
            }
        }
    }
    if let Some(base) = model_dir {
        let dir = if base.is_file() {
            base.parent()
        } else {
            Some(base)
        };
        for anchor in [dir, dir.and_then(Path::parent)].into_iter().flatten() {
            for name in ["Mistral5-Vision-FP8", "mistral5-vision-fp8"] {
                let cand = anchor.join(name);
                if is_mistral5_vision_dir(&cand) {
                    return Some(cand);
                }
            }
        }
    }
    let home = env::var("HOME").ok().map(PathBuf::from)?;
    let candidates = [
        home.join(".cache/oxil/models/Mistral5-Vision-FP8"),
        home.join(".cache/oxil/models/mistral5-vision-fp8"),
        home.join("models/oxil-engine/Mistral5-Vision-FP8"),
        home.join("models/Mistral5-Vision-FP8"),
        home.join("models/mistral5-vision-fp8"),
    ];
    candidates.into_iter().find(|p| is_mistral5_vision_dir(p))
}

/// Returns `true` iff `dir` is a valid standalone Mistral 5 Vision add-on
/// (`vision_config.json` with `model_type == "mistral5_vision_fp8" | "mistral5_vision"` + `model.safetensors`).
#[must_use]
pub fn is_mistral5_vision_dir(dir: &Path) -> bool {
    let cfg_path = dir.join("vision_config.json");
    if !cfg_path.is_file() || !dir.join("model.safetensors").is_file() {
        return false;
    }
    let Ok(raw) = fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    matches!(
        v.get("model_type").and_then(Value::as_str),
        Some("mistral5_vision_fp8" | "mistral5_vision")
    )
}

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
    /// Inspects `shards` (or falls back to an auto-discovered standalone `Mistral5-Vision-FP8`
    /// add-on on disk) and builds a lazy Direct Metal 4 Vision ViT tower.
    ///
    /// Returns `Ok(None)` cleanly for text-only checkpoints when no standalone Vision add-on is
    /// installed, or when `VisionMode::Off` is requested.
    pub fn try_from_shards(
        cfg: &Mistral5Config,
        shards: Option<&Mistral5ShardSet>,
        mode: VisionMode,
        model_dir: Option<&Path>,
    ) -> Result<Option<Self>, ModelError> {
        if matches!(mode, VisionMode::Off) {
            return Ok(None);
        }
        let Some(vcfg) = cfg.vision.as_ref() else {
            return Ok(None);
        };
        let init = if let Some(s) = shards
            && s.get("vision_encoder.patch_conv.weight").is_some()
        {
            build_vision_init_desc(cfg.dim, vcfg, s)?
        } else if let Some(addon_dir) = discover_mistral5_vision_dir_for(model_dir) {
            let addon_shards = Mistral5ShardSet::open(&addon_dir)?;
            if addon_shards
                .get("vision_encoder.patch_conv.weight")
                .is_none()
            {
                return Ok(None);
            }
            build_vision_init_desc(cfg.dim, vcfg, &addon_shards)?
        } else {
            return Ok(None);
        };

        let engine = Mistral5VisionMetalEngine::create(&init)
            .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
        // Default `Auto` -> `Lazy` on Mistral 5 so ViT weights never compete with the 95B trunk.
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

fn require_linear_offs(
    shards: &Mistral5ShardSet,
    prefix: &str,
    expected_shard: usize,
) -> Result<(u64, u64), ModelError> {
    let w_name = format!("{prefix}.weight");
    let loc = shards.require(&w_name)?;
    if loc.shard_idx != expected_shard {
        return Err(ModelError::UnsupportedFormat(format!(
            "Mistral 5 Vision weight `{w_name}` resides in shard {} (expected shard {expected_shard})",
            loc.shard_idx
        )));
    }
    let w_off = u64::try_from(loc.file_offset)
        .map_err(|_| ModelError::InvalidShape(format!("offset overflow for `{w_name}`")))?;
    if loc.dtype == M5DType::Bf16 {
        return Ok((w_off, 0u64));
    }
    if matches!(loc.dtype, M5DType::F8E4M3 | M5DType::U8) {
        let s_name = format!("{prefix}.weight_scale");
        let s_loc = shards.require(&s_name)?;
        if s_loc.dtype != M5DType::U8 {
            return Err(ModelError::UnsupportedFormat(format!(
                "Mistral 5 Vision FP8 scale `{s_name}` must be U8 UE8M0, got {:?}",
                s_loc.dtype
            )));
        }
        if s_loc.shard_idx != expected_shard {
            return Err(ModelError::UnsupportedFormat(format!(
                "Mistral 5 Vision scale `{s_name}` resides in shard {} (expected shard {expected_shard})",
                s_loc.shard_idx
            )));
        }
        if loc.shape.len() != 2
            || s_loc.shape.len() != 2
            || !loc.shape[1].is_multiple_of(32)
            || s_loc.shape[0] != loc.shape[0]
            || s_loc.shape[1] != loc.shape[1] / 32
        {
            return Err(ModelError::InvalidShape(format!(
                "Mistral 5 Vision FP8 scale shape mismatch for `{prefix}`: weight {:?} vs scale {:?}",
                loc.shape, s_loc.shape
            )));
        }
        let s_off = u64::try_from(s_loc.file_offset)
            .map_err(|_| ModelError::InvalidShape(format!("offset overflow for `{s_name}`")))?;
        if s_off == 0 {
            return Err(ModelError::InvalidShape(format!(
                "invalid zero file offset for `{s_name}`"
            )));
        }
        return Ok((w_off, s_off));
    }
    Err(ModelError::UnsupportedFormat(format!(
        "Mistral 5 Vision weight `{w_name}` must be BF16 or FP8 E4M3, got {:?}",
        loc.dtype
    )))
}

#[allow(clippy::similar_names)]
fn build_vision_init_desc(
    out_dim: usize,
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
    let (patch_merger_off, patch_merger_scale_off) =
        require_linear_offs(shards, "patch_merger.merging_layer", shard_idx)?;
    let (adapter_w_in_off, adapter_w_in_scale_off) =
        require_linear_offs(shards, "vision_language_adapter.w_in", shard_idx)?;
    let (adapter_w_out_off, adapter_w_out_scale_off) =
        require_linear_offs(shards, "vision_language_adapter.w_out", shard_idx)?;

    let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
    for l in 0..vcfg.num_hidden_layers {
        let p = format!("vision_encoder.transformer.layers.{l}");
        let (wq_off, wq_scale_off) =
            require_linear_offs(shards, &format!("{p}.attention.wq"), shard_idx)?;
        let (wk_off, wk_scale_off) =
            require_linear_offs(shards, &format!("{p}.attention.wk"), shard_idx)?;
        let (wv_off, wv_scale_off) =
            require_linear_offs(shards, &format!("{p}.attention.wv"), shard_idx)?;
        let (wo_off, wo_scale_off) =
            require_linear_offs(shards, &format!("{p}.attention.wo"), shard_idx)?;
        let (w1_off, w1_scale_off) =
            require_linear_offs(shards, &format!("{p}.feed_forward.w1"), shard_idx)?;
        let (w2_off, w2_scale_off) =
            require_linear_offs(shards, &format!("{p}.feed_forward.w2"), shard_idx)?;
        let (w3_off, w3_scale_off) =
            require_linear_offs(shards, &format!("{p}.feed_forward.w3"), shard_idx)?;
        layers.push(M5VisionLayerDesc {
            attn_norm_off: require_bf16_off(
                shards,
                &format!("{p}.attention_norm.weight"),
                shard_idx,
            )?,
            wq_off,
            wq_scale_off,
            wk_off,
            wk_scale_off,
            wv_off,
            wv_scale_off,
            wo_off,
            wo_scale_off,
            ffn_norm_off: require_bf16_off(shards, &format!("{p}.ffn_norm.weight"), shard_idx)?,
            w1_off,
            w1_scale_off,
            w2_off,
            w2_scale_off,
            w3_off,
            w3_scale_off,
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
        out_dim: u32::try_from(out_dim)
            .map_err(|_| ModelError::InvalidShape("model dim overflow".into()))?,
        rope_theta: vcfg.rope_theta,
        norm_eps: vcfg.norm_eps,
        patch_conv_off,
        ln_pre_off,
        pre_mm_norm_off,
        patch_merger_off,
        patch_merger_scale_off,
        adapter_w_in_off,
        adapter_w_in_scale_off,
        adapter_w_out_off,
        adapter_w_out_scale_off,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn is_mistral5_vision_dir_validates_manifest_and_weights() -> Result<(), Box<dyn Error>> {
        let dir = std::env::temp_dir().join(format!("oxil-m5-vis-dir-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        assert!(!is_mistral5_vision_dir(&dir));

        fs::write(dir.join("model.safetensors"), b"")?;
        fs::write(
            dir.join("vision_config.json"),
            r#"{"model_type":"wrong_type"}"#,
        )?;
        assert!(!is_mistral5_vision_dir(&dir));

        fs::write(
            dir.join("vision_config.json"),
            r#"{"model_type":"mistral5_vision_fp8"}"#,
        )?;
        assert!(is_mistral5_vision_dir(&dir));

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn build_vision_init_desc_accepts_fp8_safetensors() -> Result<(), Box<dyn Error>> {
        use std::collections::BTreeMap;

        let dir =
            std::env::temp_dir().join(format!("oxil-m5-vis-fp8-desc-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;

        let d = 128usize;
        let inter = 256usize;
        let out_dim = 128usize;
        let patch = 14usize;

        let mut header: BTreeMap<String, Value> = BTreeMap::new();
        let mut raw = Vec::<u8>::new();
        let push_tensor = |header: &mut BTreeMap<String, Value>,
                           raw: &mut Vec<u8>,
                           name: &str,
                           dtype: &str,
                           shape: &[usize],
                           nbytes: usize| {
            let start = raw.len();
            raw.resize(start + nbytes, 0u8);
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, start + nbytes],
                }),
            );
        };
        let push_fp8 = |header: &mut BTreeMap<String, Value>,
                        raw: &mut Vec<u8>,
                        prefix: &str,
                        rows: usize,
                        cols: usize| {
            push_tensor(
                header,
                raw,
                &format!("{prefix}.weight"),
                "F8_E4M3",
                &[rows, cols],
                rows * cols,
            );
            push_tensor(
                header,
                raw,
                &format!("{prefix}.weight_scale"),
                "U8",
                &[rows, cols / 32],
                rows * (cols / 32),
            );
        };

        push_tensor(
            &mut header,
            &mut raw,
            "vision_encoder.patch_conv.weight",
            "BF16",
            &[d, 3, patch, patch],
            d * 3 * patch * patch * 2,
        );
        push_tensor(
            &mut header,
            &mut raw,
            "vision_encoder.ln_pre.weight",
            "BF16",
            &[d],
            d * 2,
        );
        push_tensor(
            &mut header,
            &mut raw,
            "pre_mm_projector_norm.weight",
            "BF16",
            &[d],
            d * 2,
        );
        push_fp8(
            &mut header,
            &mut raw,
            "patch_merger.merging_layer",
            d,
            d * 4,
        );
        push_fp8(
            &mut header,
            &mut raw,
            "vision_language_adapter.w_in",
            out_dim,
            d,
        );
        push_fp8(
            &mut header,
            &mut raw,
            "vision_language_adapter.w_out",
            out_dim,
            out_dim,
        );

        let p = "vision_encoder.transformer.layers.0";
        push_tensor(
            &mut header,
            &mut raw,
            &format!("{p}.attention_norm.weight"),
            "BF16",
            &[d],
            d * 2,
        );
        push_fp8(&mut header, &mut raw, &format!("{p}.attention.wq"), d, d);
        push_fp8(&mut header, &mut raw, &format!("{p}.attention.wk"), d, d);
        push_fp8(&mut header, &mut raw, &format!("{p}.attention.wv"), d, d);
        push_fp8(&mut header, &mut raw, &format!("{p}.attention.wo"), d, d);
        push_tensor(
            &mut header,
            &mut raw,
            &format!("{p}.ffn_norm.weight"),
            "BF16",
            &[d],
            d * 2,
        );
        push_fp8(
            &mut header,
            &mut raw,
            &format!("{p}.feed_forward.w1"),
            inter,
            d,
        );
        push_fp8(
            &mut header,
            &mut raw,
            &format!("{p}.feed_forward.w2"),
            d,
            inter,
        );
        push_fp8(
            &mut header,
            &mut raw,
            &format!("{p}.feed_forward.w3"),
            inter,
            d,
        );

        let mut hdr_bytes = serde_json::to_vec(&header)?;
        while !(8 + hdr_bytes.len()).is_multiple_of(64) {
            hdr_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + raw.len());
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        file_bytes.extend_from_slice(&raw);
        fs::write(dir.join("model.safetensors"), &file_bytes)?;

        let shards = Mistral5ShardSet::open(&dir)?;
        let vcfg = Mistral5VisionConfig {
            hidden_size: d,
            intermediate_size: inter,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            patch_size: patch,
            max_image_size: 224,
            spatial_merge_size: 2,
            rope_theta: 10000.0,
            norm_eps: 1e-5,
            image_token_id: 10,
            image_break_token_id: 12,
            image_end_token_id: 13,
        };

        let desc = build_vision_init_desc(out_dim, &vcfg, &shards)?;
        assert!(desc.patch_merger_scale_off > 0);
        assert!(desc.adapter_w_in_scale_off > 0);
        assert!(desc.adapter_w_out_scale_off > 0);
        assert_eq!(desc.layers.len(), 1);
        assert!(desc.layers[0].wq_scale_off > 0);
        assert!(desc.layers[0].w2_scale_off > 0);

        let engine = Mistral5VisionMetalEngine::create(&desc)?;
        assert!(!engine.is_resident()?);
        let img = vec![0.1f32; 3 * (4 * patch) * (4 * patch)];
        let embeds = engine.encode(&img, 4, 4)?;
        assert_eq!(embeds.len(), 4 * out_dim);
        assert!(engine.is_resident()?);
        engine.evict()?;
        assert!(!engine.is_resident()?);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn discovers_sibling_mistral5_vision_dir_for_custom_model_dir()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = env::temp_dir().join(format!("oxil-m5-sibling-vis-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_dir = root.join("Mistral-5-OXIL-Lite");
        let vis_dir = root.join("Mistral5-Vision-FP8");
        fs::create_dir_all(&model_dir)?;
        fs::create_dir_all(&vis_dir)?;
        fs::write(
            vis_dir.join("vision_config.json"),
            r#"{"model_type":"mistral5_vision_fp8"}"#,
        )?;
        fs::write(vis_dir.join("model.safetensors"), b"stub")?;

        // When OXIL_M5_VISION_MODEL is not overriding, sibling discovery finds `<model-dir>/../Mistral5-Vision-FP8`.
        if env::var("OXIL_M5_VISION_MODEL").is_err() {
            let found = discover_mistral5_vision_dir_for(Some(&model_dir));
            assert_eq!(found.as_deref(), Some(vis_dir.as_path()));
        }

        let _ = fs::remove_dir_all(&root);
        Ok(())
    }
}
