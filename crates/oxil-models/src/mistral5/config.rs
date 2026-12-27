//! Configuration parser and hybrid sublayer/block layout for Mistral 5 (`NemoChonk`).

use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::ModelError;
use crate::fitq::OqhConfig;

/// Mixer kernel type for a Mistral 5 decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mistral5MixerKind {
    /// Gated DeltaProduct linear-attention mixer (`M` in `hybrid_layer_pattern`).
    Gdp,
    /// Dynamic Sparse Attention MQA (`*` in `hybrid_layer_pattern`, NoPE).
    Dsa,
}

/// Feed-forward block type attached to a Mistral 5 decoder block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mistral5FfnKind {
    /// Mixer-only block with no FFN (`M` immediately followed by `*` or `M`).
    None,
    /// Non-gated dense `clamped_relu2` MLP (`-` in `hybrid_layer_pattern`).
    Dense,
    /// Shortcut Latent MoE with 512 experts (`E` in `hybrid_layer_pattern`).
    ShortcutMoE,
}

/// Structural specification of one fused Mistral 5 decoder block (`0..40` on Nano).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mistral5BlockSpec {
    /// Decoder block index (`0..num_blocks`).
    pub block_idx: usize,
    /// Sublayer index in `layers.<idx>` holding the mixer (and fused MoE, if `ShortcutMoE`).
    pub mixer_sublayer: usize,
    /// Optional sublayer index in `layers.<idx>` holding the standalone dense FFN (`-`).
    pub dense_ffn_sublayer: Option<usize>,
    /// Mixer type (`Gdp` or `Dsa`).
    pub mixer: Mistral5MixerKind,
    /// Attached FFN type (`None`, `Dense`, or `ShortcutMoE`).
    pub ffn: Mistral5FfnKind,
    /// Whether this block uses DSA top-k sparse attention (`*` with `sharing != off`).
    pub use_sparse: bool,
    /// Whether this block owns its own DSA lightning indexer (`sharing == full`).
    pub has_indexer: bool,
}

/// Routed expert storage format detected in the checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mistral5ExpertFormat {
    /// Official Mistral packed MXFP4 (`U8` `[N, K/2]` E2M1 nibbles + `U8` `[N, K/32]` UE8M0 scales).
    Mxfp4,
    /// OXIL `Q3-Mixed` packed 3-bit affine (`group_size=64`) on trunk MoE experts (`MTP` stays MXFP4).
    AffineQ3Gs64,
    /// FITQ v1.0 / `oQh` v2 Hadamard-rotated trellis experts (`t2..t6`, `rot_out=128`).
    FitqOqhV2,
    /// Native zero-copy GGUF v3 / GGML stacked 3D experts (including mixed GSQ-RCO per-block types).
    Gguf,
}

/// Parsed `vision_encoder` configuration block from Mistral 5 `params.json`.
#[derive(Debug, Clone)]
pub struct Mistral5VisionConfig {
    /// Special `[IMG]` placeholder token ID (`10`).
    pub image_token_id: u32,
    /// Special `[IMG_BREAK]` row-separator token ID (`12`).
    pub image_break_token_id: u32,
    /// Special `[IMG_END]` image-terminator token ID (`13`).
    pub image_end_token_id: u32,
    /// ViT hidden dimension (`2048`).
    pub hidden_size: usize,
    /// ViT SwiGLU FFN intermediate width (`6144`).
    pub intermediate_size: usize,
    /// Number of ViT transformer layers (`30`).
    pub num_hidden_layers: usize,
    /// Number of ViT attention heads (`16`, `head_dim = 128`).
    pub num_attention_heads: usize,
    /// Spatial patch-merger factor (`2`, merging `2x2` patches into 1 LLM token).
    pub spatial_merge_size: usize,
    /// Input conv patch size in pixels (`14`).
    pub patch_size: usize,
    /// Maximum resized image side length in pixels (`1540`).
    pub max_image_size: usize,
    /// Pixtral 2D RoPE base theta (`10000.0`).
    pub rope_theta: f32,
    /// ViT RMSNorm epsilon (`1e-5`).
    pub norm_eps: f32,
}

/// Parsed `params.json` for Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview` and OXIL quantizations).
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct Mistral5Config {
    /// Model hidden dimension (`3072` on Nano).
    pub dim: usize,
    /// Number of sublayer characters in `hybrid_layer_pattern` (`72` on Nano).
    pub n_sublayers: usize,
    /// Dense FFN intermediate width (`12288` on Nano).
    pub hidden_dim: usize,
    /// DSA query head count (`16` on Nano).
    pub n_heads: usize,
    /// DSA KV head count (`1` MQA on Nano).
    pub n_kv_heads: usize,
    /// DSA attention head dimension (`256` on Nano).
    pub head_dim: usize,
    /// RMSNorm epsilon (`1e-5`).
    pub norm_eps: f32,
    /// Vocabulary size (`262144` Tekken v15).
    pub vocab_size: usize,
    /// Maximum context length (`1048576` = 1M tokens).
    pub max_position_embeddings: usize,
    /// Whether embeddings and `lm_head` are tied (`false`).
    pub tied_embeddings: bool,
    /// Tanh clamp scale for `clamped_relu2` (`16.0`).
    pub relu2_clamp_scale: f32,
    /// Number of wide residual streams (`3`).
    pub num_residuals: usize,
    /// Wide residual maximum forget factor (`0.1`).
    pub wide_residual_max_forget: f32,
    /// GDP query/key head count (`24`).
    pub gdp_n_qk_heads: usize,
    /// GDP value head count (`24`).
    pub gdp_n_v_heads: usize,
    /// GDP key head dimension (`128`).
    pub gdp_qk_head_dim: usize,
    /// GDP value head dimension (`64`).
    pub gdp_v_head_dim: usize,
    /// GDP causal conv1d kernel size (`4`).
    pub gdp_conv_kernel: usize,
    /// GDP Householder reflections per token (`3`).
    pub gdp_num_householder: usize,
    /// Optional GDP log-decay lower bound (`None` on Nano, `-20.0` on Flash).
    pub gdp_decay_lower_bound: Option<f32>,
    /// DSA lightning indexer top-k budget (`2048`).
    pub dsa_topk: usize,
    /// DSA indexer head count (`4`).
    pub dsa_n_heads: usize,
    /// DSA indexer head dimension (`128`).
    pub dsa_head_dim: usize,
    /// DSA indexer LayerNorm epsilon (`1e-6`).
    pub dsa_norm_eps: f32,
    /// Whether the model uses FP8 KV cache natively (`true`).
    pub dsa_fp8_kv_cache: bool,
    /// Total routed experts per MoE block (`512`).
    pub moe_num_experts: usize,
    /// Active experts per token (`10`).
    pub moe_top_k: usize,
    /// Routed expert scaling factor (`3.16`).
    pub moe_routed_scale: f32,
    /// Routed & shared expert intermediate width (`4096`).
    pub moe_expert_hidden_dim: usize,
    /// Latent bottleneck dimension (`768`).
    pub moe_latent_dim: usize,
    /// Number of shared experts (`1`).
    pub moe_num_shared: usize,
    /// Whether `router_biases` are added in sigmoid score space (`true` on Nano) vs logit space.
    pub moe_bias_on_score: bool,
    /// Number of sequential MTP draft steps (`3`).
    pub mtp_depth: usize,
    /// Number of layers in the sequential MTP module (`1`).
    pub mtp_n_layers: usize,
    /// Whether MTP uses Shortcut Latent MoE (`true`).
    pub mtp_is_moe: bool,
    /// Whether MTP uses shortcut residual routing (`true`).
    pub mtp_shortcut_moe: bool,
    /// Routed expert weight format (`Mxfp4`, `AffineQ3Gs64`, or `FitqOqhV2`).
    pub expert_format: Mistral5ExpertFormat,
    /// Optional parsed `omlx_oqh` v2 metadata (from `omlx_oqh.json` or `params.json["omlx_oqh"]`).
    pub oqh: Option<OqhConfig>,
    /// Optional parsed `vision_encoder` configuration (`30`-block Pixtral ViT).
    pub vision: Option<Mistral5VisionConfig>,
    /// Parsed decoder block specifications (`40` on Nano).
    pub blocks: Vec<Mistral5BlockSpec>,
    /// Raw `hybrid_layer_pattern` string.
    pub hybrid_layer_pattern: String,
}

#[derive(Debug, Deserialize)]
struct RawParamsJson {
    dim: usize,
    n_layers: usize,
    head_dim: usize,
    hidden_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    #[serde(default = "default_norm_eps")]
    norm_eps: f32,
    vocab_size: usize,
    #[serde(default)]
    tied_embeddings: bool,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    max_seq_len: Option<usize>,
    hybrid_layer_pattern: String,
    #[serde(default = "default_clamp_scale")]
    squared_relu_tanh_clamp_scale: f32,
    gdp: RawGdp,
    dsa: RawDsa,
    moe: RawMoe,
    residual: RawResidual,
    #[serde(default)]
    mtp: Option<RawMtp>,
    #[serde(default)]
    vision_encoder: Option<RawVisionEncoder>,
    #[serde(default)]
    oxil_quant: Option<RawOxilQuant>,
}

const fn default_norm_eps() -> f32 {
    1e-5
}
const fn default_max_pos() -> usize {
    1_048_576
}
const fn default_clamp_scale() -> f32 {
    16.0
}

#[derive(Debug, Deserialize)]
struct RawGdp {
    n_qk_heads: usize,
    n_v_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    conv_kernel_size: usize,
    num_householder: usize,
    #[serde(default)]
    decay: Option<RawDecay>,
}

#[derive(Debug, Deserialize)]
struct RawDecay {
    #[serde(default)]
    lower_bound: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawDsa {
    topk: usize,
    n_heads: usize,
    head_dim: usize,
    #[serde(default = "default_dsa_eps")]
    norm_eps: f32,
    #[serde(default)]
    sharing: Option<String>,
    #[serde(default = "default_true")]
    fp8_kv_cache: bool,
}

const fn default_dsa_eps() -> f32 {
    1e-6
}
const fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct RawMoe {
    num_experts: usize,
    num_experts_per_tok: usize,
    #[serde(default = "default_routed_scale")]
    routed_scale: f32,
    expert_hidden_dim: usize,
    #[serde(default = "default_one")]
    num_shared_experts: usize,
    expert_latent_dim: usize,
    #[serde(default = "default_score")]
    router_bias_space: String,
}

const fn default_routed_scale() -> f32 {
    1.0
}
const fn default_one() -> usize {
    1
}
fn default_score() -> String {
    "score".to_owned()
}

#[derive(Debug, Deserialize)]
struct RawResidual {
    wide_residual: RawWideResidual,
}

#[derive(Debug, Deserialize)]
struct RawWideResidual {
    num_residuals: usize,
    retention: RawRetention,
}

#[derive(Debug, Deserialize)]
struct RawRetention {
    max_forget: f32,
}

#[derive(Debug, Deserialize)]
struct RawMtp {
    #[serde(default = "default_one")]
    n_layers: usize,
    #[serde(default)]
    depth: usize,
    #[serde(default)]
    is_moe: bool,
    #[serde(default)]
    shortcut_moe: bool,
}

#[derive(Debug, Deserialize)]
struct RawOxilQuant {
    #[serde(default)]
    experts_format: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawVisionAddonJson {
    #[serde(default)]
    text_hidden_dim: Option<usize>,
    vision_encoder: RawVisionEncoder,
}

impl Mistral5VisionConfig {
    /// Parses `vision_config.json` from a standalone `Mistral5-Vision-FP8` add-on directory.
    ///
    /// Returns `None` if the file is missing, unreadable, malformed, or targets a different text
    /// hidden dimension than `expected_text_dim`.
    #[must_use]
    pub fn from_addon_dir(
        addon_dir: &Path,
        expected_text_dim: usize,
        default_norm_eps: f32,
    ) -> Option<Self> {
        let raw = fs::read_to_string(addon_dir.join("vision_config.json")).ok()?;
        let parsed: RawVisionAddonJson = serde_json::from_str(&raw).ok()?;
        if parsed
            .text_hidden_dim
            .is_some_and(|d| d != expected_text_dim)
        {
            return None;
        }
        let v = parsed.vision_encoder;
        Some(Self {
            image_token_id: v.image_token_id,
            image_break_token_id: v.image_break_token_id,
            image_end_token_id: v.image_end_token_id,
            hidden_size: v.hidden_size,
            intermediate_size: v.intermediate_size,
            num_hidden_layers: v.num_hidden_layers,
            num_attention_heads: v.num_attention_heads,
            spatial_merge_size: v.spatial_merge_size.max(1),
            patch_size: v.patch_size.max(1),
            max_image_size: v.max_image_size.max(28),
            rope_theta: v.rope_theta,
            norm_eps: default_norm_eps,
        })
    }
}

#[derive(Debug, Deserialize)]
struct RawVisionEncoder {
    #[serde(default = "default_img_tok")]
    image_token_id: u32,
    #[serde(default = "default_img_break")]
    image_break_token_id: u32,
    #[serde(default = "default_img_end")]
    image_end_token_id: u32,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default = "default_merge")]
    spatial_merge_size: usize,
    #[serde(default = "default_patch")]
    patch_size: usize,
    #[serde(default = "default_max_img")]
    max_image_size: usize,
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
}

const fn default_img_tok() -> u32 {
    10
}
const fn default_img_break() -> u32 {
    12
}
const fn default_img_end() -> u32 {
    13
}
const fn default_merge() -> usize {
    2
}
const fn default_patch() -> usize {
    14
}
const fn default_max_img() -> usize {
    1540
}
const fn default_rope_theta() -> f32 {
    10_000.0
}

impl Mistral5Config {
    /// Returns `true` when `model_dir` contains a native Mistral 5 (`params.json` with
    /// `hybrid_layer_pattern` + `gdp`), MLX-converted `mistral_large5` (`config.json`), or
    /// GGUF v3 `nemochonk` checkpoint (file or directory).
    #[must_use]
    pub fn is_mistral5_dir(model_dir: &Path) -> bool {
        let p = model_dir.join("params.json");
        if let Ok(raw) = fs::read_to_string(p)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && val.get("hybrid_layer_pattern").is_some()
            && val.get("gdp").is_some()
        {
            return true;
        }
        super::config_mlx::is_mlx_mistral5_dir(model_dir)
            || super::config_gguf::is_gguf_mistral5_path(model_dir)
    }

    /// Loads and validates `params.json` (or MLX `mistral_large5` `config.json`, or GGUF v3
    /// `nemochonk` metadata, plus optional standalone `omlx_oqh.json`) from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self, ModelError> {
        if super::config_gguf::is_gguf_mistral5_path(model_dir) {
            let cat = crate::gguf::GgufCatalog::open(model_dir)?;
            return super::config_gguf::load_gguf_config(&cat, model_dir);
        }
        let path = model_dir.join("params.json");
        let mut cfg = if path.is_file() {
            let raw = fs::read_to_string(&path)
                .map_err(|source| ModelError::ConfigIo { path, source })?;
            Self::from_json_str(&raw)?
        } else if super::config_mlx::is_mlx_mistral5_dir(model_dir) {
            super::config_mlx::load_mlx_config_json(model_dir)?
        } else {
            let raw = fs::read_to_string(&path)
                .map_err(|source| ModelError::ConfigIo { path, source })?;
            Self::from_json_str(&raw)?
        };
        let oqh_path = model_dir.join("omlx_oqh.json");
        if oqh_path.is_file() {
            let oqh_raw = fs::read_to_string(&oqh_path).map_err(|source| ModelError::ConfigIo {
                path: oqh_path,
                source,
            })?;
            let val: serde_json::Value = serde_json::from_str(&oqh_raw)?;
            cfg.oqh = Some(OqhConfig::parse_from_object(&val)?);
            cfg.expert_format = Mistral5ExpertFormat::FitqOqhV2;
        }
        Ok(cfg)
    }

    /// Parses a `params.json` payload into a validated [`Mistral5Config`].
    pub fn from_json_str(raw: &str) -> Result<Self, ModelError> {
        let root_val: serde_json::Value = serde_json::from_str(raw)?;
        let oqh = OqhConfig::parse_from_root(&root_val)?;
        let r: RawParamsJson = serde_json::from_str(raw)?;
        if r.hybrid_layer_pattern.len() != r.n_layers {
            return Err(ModelError::InvalidShape(format!(
                "hybrid_layer_pattern len {} != n_layers {}",
                r.hybrid_layer_pattern.len(),
                r.n_layers
            )));
        }
        let blocks = parse_mistral5_blocks(&r.hybrid_layer_pattern, r.dsa.sharing.as_deref())?;
        let expert_format = if oqh.is_some() {
            Mistral5ExpertFormat::FitqOqhV2
        } else {
            match r
                .oxil_quant
                .as_ref()
                .and_then(|q| q.experts_format.as_deref())
            {
                Some("affine_q3_gs64") => Mistral5ExpertFormat::AffineQ3Gs64,
                Some("fitq_oqh_v2") => Mistral5ExpertFormat::FitqOqhV2,
                _ => Mistral5ExpertFormat::Mxfp4,
            }
        };
        let mtp = r.mtp.unwrap_or(RawMtp {
            n_layers: 0,
            depth: 0,
            is_moe: false,
            shortcut_moe: false,
        });
        let max_pos = r.max_position_embeddings.max(r.max_seq_len.unwrap_or(0));
        let vision = r.vision_encoder.map(|v| Mistral5VisionConfig {
            image_token_id: v.image_token_id,
            image_break_token_id: v.image_break_token_id,
            image_end_token_id: v.image_end_token_id,
            hidden_size: v.hidden_size,
            intermediate_size: v.intermediate_size,
            num_hidden_layers: v.num_hidden_layers,
            num_attention_heads: v.num_attention_heads,
            spatial_merge_size: v.spatial_merge_size.max(1),
            patch_size: v.patch_size.max(1),
            max_image_size: v.max_image_size.max(28),
            rope_theta: v.rope_theta,
            norm_eps: r.norm_eps,
        });

        Ok(Self {
            dim: r.dim,
            n_sublayers: r.n_layers,
            hidden_dim: r.hidden_dim,
            n_heads: r.n_heads,
            n_kv_heads: r.n_kv_heads,
            head_dim: r.head_dim,
            norm_eps: r.norm_eps,
            vocab_size: r.vocab_size,
            max_position_embeddings: max_pos,
            tied_embeddings: r.tied_embeddings,
            relu2_clamp_scale: r.squared_relu_tanh_clamp_scale,
            num_residuals: r.residual.wide_residual.num_residuals,
            wide_residual_max_forget: r.residual.wide_residual.retention.max_forget,
            gdp_n_qk_heads: r.gdp.n_qk_heads,
            gdp_n_v_heads: r.gdp.n_v_heads,
            gdp_qk_head_dim: r.gdp.qk_head_dim,
            gdp_v_head_dim: r.gdp.v_head_dim,
            gdp_conv_kernel: r.gdp.conv_kernel_size,
            gdp_num_householder: r.gdp.num_householder,
            gdp_decay_lower_bound: r.gdp.decay.and_then(|d| d.lower_bound),
            dsa_topk: r.dsa.topk,
            dsa_n_heads: r.dsa.n_heads,
            dsa_head_dim: r.dsa.head_dim,
            dsa_norm_eps: r.dsa.norm_eps,
            dsa_fp8_kv_cache: r.dsa.fp8_kv_cache,
            moe_num_experts: r.moe.num_experts,
            moe_top_k: r.moe.num_experts_per_tok,
            moe_routed_scale: r.moe.routed_scale,
            moe_expert_hidden_dim: r.moe.expert_hidden_dim,
            moe_latent_dim: r.moe.expert_latent_dim,
            moe_num_shared: r.moe.num_shared_experts,
            moe_bias_on_score: r.moe.router_bias_space != "logit",
            mtp_depth: mtp.depth,
            mtp_n_layers: mtp.n_layers,
            mtp_is_moe: mtp.is_moe,
            mtp_shortcut_moe: mtp.shortcut_moe,
            expert_format,
            oqh,
            vision,
            blocks,
            hybrid_layer_pattern: r.hybrid_layer_pattern,
        })
    }

    /// Number of GDP linear-attention blocks (`32` on Nano).
    #[must_use]
    pub fn num_gdp_blocks(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.mixer == Mistral5MixerKind::Gdp)
            .count()
    }

    /// Number of DSA sparse-MQA blocks (`8` on Nano).
    #[must_use]
    pub fn num_dsa_blocks(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.mixer == Mistral5MixerKind::Dsa)
            .count()
    }
}

/// Parses `hybrid_layer_pattern` and optional `dsa.sharing` CSV into decoder block specs.
pub fn parse_mistral5_blocks(
    pattern: &str,
    dsa_sharing: Option<&str>,
) -> Result<Vec<Mistral5BlockSpec>, ModelError> {
    let sharing_modes: Vec<&str> = match dsa_sharing {
        Some(csv) => csv.split(',').map(str::trim).collect(),
        None => Vec::new(),
    };
    let mut blocks: Vec<Mistral5BlockSpec> = Vec::new();
    for (sub_idx, ch) in pattern.chars().enumerate() {
        match ch {
            'M' | '*' => {
                let mixer = if ch == 'M' {
                    Mistral5MixerKind::Gdp
                } else {
                    Mistral5MixerKind::Dsa
                };
                let (use_sparse, has_indexer) = if mixer == Mistral5MixerKind::Dsa {
                    let mode = sharing_modes.get(sub_idx).copied().unwrap_or("full");
                    match mode {
                        "full" => (true, true),
                        "shared" => (true, false),
                        _ => (false, false),
                    }
                } else {
                    (false, false)
                };
                let block_idx = blocks.len();
                blocks.push(Mistral5BlockSpec {
                    block_idx,
                    mixer_sublayer: sub_idx,
                    dense_ffn_sublayer: None,
                    mixer,
                    ffn: Mistral5FfnKind::None,
                    use_sparse,
                    has_indexer,
                });
            }
            '-' => {
                let Some(last) = blocks.last_mut() else {
                    return Err(ModelError::InvalidShape(
                        "dense FFN '-' cannot start hybrid_layer_pattern".into(),
                    ));
                };
                if last.ffn != Mistral5FfnKind::None {
                    return Err(ModelError::InvalidShape(format!(
                        "duplicate FFN at sublayer {sub_idx}"
                    )));
                }
                last.ffn = Mistral5FfnKind::Dense;
                last.dense_ffn_sublayer = Some(sub_idx);
            }
            'E' => {
                let Some(last) = blocks.last_mut() else {
                    return Err(ModelError::InvalidShape(
                        "MoE 'E' cannot start hybrid_layer_pattern".into(),
                    ));
                };
                if last.ffn != Mistral5FfnKind::None {
                    return Err(ModelError::InvalidShape(format!(
                        "duplicate FFN at sublayer {sub_idx}"
                    )));
                }
                last.ffn = Mistral5FfnKind::ShortcutMoE;
            }
            other => {
                return Err(ModelError::UnsupportedFormat(format!(
                    "unexpected char '{other}' in hybrid_layer_pattern at {sub_idx}"
                )));
            }
        }
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NANO_PAT: &str =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

    #[test]
    fn nano_pattern_parses_to_40_blocks() -> Result<(), ModelError> {
        let blocks = parse_mistral5_blocks(NANO_PAT, None)?;
        assert_eq!(blocks.len(), 40);
        assert_eq!(
            blocks
                .iter()
                .filter(|b| b.mixer == Mistral5MixerKind::Gdp)
                .count(),
            32
        );
        assert_eq!(
            blocks
                .iter()
                .filter(|b| b.mixer == Mistral5MixerKind::Dsa)
                .count(),
            8
        );
        assert_eq!(
            blocks
                .iter()
                .filter(|b| b.ffn == Mistral5FfnKind::Dense)
                .count(),
            4
        );
        assert_eq!(
            blocks
                .iter()
                .filter(|b| b.ffn == Mistral5FfnKind::ShortcutMoE)
                .count(),
            28
        );
        assert_eq!(
            blocks
                .iter()
                .filter(|b| b.ffn == Mistral5FfnKind::None)
                .count(),
            8
        );
        assert_eq!(blocks[0].mixer_sublayer, 0);
        assert_eq!(blocks[0].dense_ffn_sublayer, Some(1));
        assert_eq!(blocks[3].mixer_sublayer, 5);
        assert_eq!(blocks[3].mixer, Mistral5MixerKind::Dsa);
        assert_eq!(blocks[3].ffn, Mistral5FfnKind::ShortcutMoE);
        Ok(())
    }
}
