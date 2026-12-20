//! Parser for HuggingFace / MLX `mistral_large5` `config.json` checkpoints
//! (e.g. `*-mxfp4-a8-mtp` converted via `omlx` / `mlx-lm`).

use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::ModelError;

use super::config::{
    Mistral5BlockSpec, Mistral5Config, Mistral5ExpertFormat, Mistral5FfnKind, Mistral5MixerKind,
    Mistral5VisionConfig, parse_mistral5_blocks,
};

/// Returns `true` when `model_dir/config.json` declares `model_type == "mistral_large5"`.
#[must_use]
pub fn is_mlx_mistral5_dir(model_dir: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(model_dir.join("config.json")) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    is_mlx_mistral5_value(&val)
}

#[must_use]
pub(crate) fn is_mlx_mistral5_value(val: &serde_json::Value) -> bool {
    let root_mt = val
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let text_mt = val
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    root_mt == "mistral_large5" || text_mt == "mistral_large5"
}

#[derive(Debug, Deserialize)]
struct MlxRootConfig {
    #[serde(default)]
    text_config: Option<MlxTextConfig>,
    #[serde(default)]
    vision_config: Option<MlxVisionConfig>,
    #[serde(default = "d_img_tok")]
    image_token_index: u32,
    #[serde(default = "d_img_brk")]
    image_break_token_id: u32,
    #[serde(default = "d_img_end")]
    image_end_token_id: u32,
    #[serde(default = "d_two")]
    spatial_merge_size: usize,
}

#[derive(Debug, Deserialize)]
struct MlxTextConfig {
    #[serde(default = "d_vocab")]
    vocab_size: usize,
    #[serde(default = "d_hidden")]
    hidden_size: usize,
    #[serde(default = "d_layers")]
    num_hidden_layers: usize,
    #[serde(default = "d_heads")]
    num_attention_heads: usize,
    #[serde(default = "d_one")]
    num_key_value_heads: usize,
    #[serde(default = "d_hdim")]
    head_dim: usize,
    #[serde(default = "d_inter")]
    intermediate_size: usize,
    #[serde(default = "d_eps")]
    rms_norm_eps: f32,
    #[serde(default = "d_max_pos")]
    max_position_embeddings: usize,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    hybrid_layer_pattern: String,
    #[serde(default)]
    layer_types: Vec<String>,
    #[serde(default)]
    ffn_layer_types: Vec<String>,
    #[serde(default)]
    index_topk_pattern: Vec<String>,
    #[serde(default = "d_clamp")]
    activation_tanh_clamp_scale: f32,
    #[serde(default = "d_three")]
    num_residual_streams: usize,
    #[serde(default = "d_forget")]
    wide_residual_max_forget: f32,
    #[serde(default = "d_gdp_heads")]
    linear_num_key_heads: usize,
    #[serde(default = "d_gdp_heads")]
    linear_num_value_heads: usize,
    #[serde(default = "d_128")]
    linear_key_head_dim: usize,
    #[serde(default = "d_64")]
    linear_value_head_dim: usize,
    #[serde(default = "d_four")]
    linear_conv_kernel_dim: usize,
    #[serde(default = "d_three")]
    linear_num_householder: usize,
    #[serde(default)]
    linear_decay_lower_bound: Option<f32>,
    #[serde(default = "d_experts")]
    n_routed_experts: usize,
    #[serde(default = "d_topk")]
    num_experts_per_tok: usize,
    #[serde(default = "d_moe_inter")]
    moe_intermediate_size: usize,
    #[serde(default = "d_latent")]
    moe_latent_size: usize,
    #[serde(default = "d_one")]
    n_shared_experts: usize,
    #[serde(default = "d_rscale")]
    routed_scaling_factor: f32,
    #[serde(default = "d_score")]
    router_bias_space: String,
    #[serde(default)]
    index_topk: Option<usize>,
    #[serde(default = "d_four")]
    index_n_heads: usize,
    #[serde(default = "d_128")]
    index_head_dim: usize,
    #[serde(default = "d_idx_eps")]
    indexer_norm_eps: f32,
    #[serde(default)]
    mtp_config: Option<MlxMtpConfig>,
    #[serde(default)]
    num_nextn_predict_layers: usize,
}

#[derive(Debug, Deserialize)]
struct MlxMtpConfig {
    #[serde(default = "d_one")]
    n_layers: usize,
    #[serde(default = "d_three")]
    depth: usize,
    #[serde(default = "d_true")]
    is_moe: bool,
    #[serde(default = "d_true")]
    shortcut_moe: bool,
}

#[derive(Debug, Deserialize)]
struct MlxVisionConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default = "d_patch")]
    patch_size: usize,
    #[serde(default = "d_img_size")]
    image_size: usize,
    #[serde(default = "d_rope")]
    rope_theta: f32,
    #[serde(default = "d_eps")]
    rms_norm_eps: f32,
}

const fn d_img_tok() -> u32 {
    10
}
const fn d_img_brk() -> u32 {
    12
}
const fn d_img_end() -> u32 {
    13
}
const fn d_one() -> usize {
    1
}
const fn d_two() -> usize {
    2
}
const fn d_three() -> usize {
    3
}
const fn d_four() -> usize {
    4
}
const fn d_64() -> usize {
    64
}
const fn d_128() -> usize {
    128
}
const fn d_vocab() -> usize {
    262_144
}
const fn d_hidden() -> usize {
    3072
}
const fn d_layers() -> usize {
    40
}
const fn d_heads() -> usize {
    16
}
const fn d_hdim() -> usize {
    256
}
const fn d_inter() -> usize {
    12288
}
const fn d_max_pos() -> usize {
    1_048_576
}
const fn d_gdp_heads() -> usize {
    24
}
const fn d_experts() -> usize {
    512
}
const fn d_topk() -> usize {
    10
}
const fn d_moe_inter() -> usize {
    4096
}
const fn d_latent() -> usize {
    768
}
const fn d_patch() -> usize {
    14
}
const fn d_img_size() -> usize {
    1540
}
const fn d_eps() -> f32 {
    1e-5
}
const fn d_idx_eps() -> f32 {
    1e-6
}
const fn d_clamp() -> f32 {
    16.0
}
const fn d_forget() -> f32 {
    0.1
}
const fn d_rscale() -> f32 {
    3.16
}
const fn d_rope() -> f32 {
    10_000.0
}
const fn d_true() -> bool {
    true
}
fn d_score() -> String {
    "score".to_owned()
}

/// Loads an MLX `mistral_large5` `config.json` into a validated [`Mistral5Config`].
pub fn load_mlx_config_json(model_dir: &Path) -> Result<Mistral5Config, ModelError> {
    let path = model_dir.join("config.json");
    let raw = fs::read_to_string(&path).map_err(|source| ModelError::ConfigIo { path, source })?;
    from_mlx_config_str(&raw)
}

/// Parses a `config.json` string with `model_type == "mistral_large5"`.
pub fn from_mlx_config_str(raw: &str) -> Result<Mistral5Config, ModelError> {
    let root: MlxRootConfig = serde_json::from_str(raw)?;
    let tc: MlxTextConfig = match root.text_config {
        Some(t) => t,
        None => serde_json::from_str(raw)?,
    };

    let blocks = if !tc.layer_types.is_empty() && !tc.ffn_layer_types.is_empty() {
        if tc.layer_types.len() != tc.ffn_layer_types.len() {
            return Err(ModelError::InvalidShape(format!(
                "mistral_large5 layer_types len {} != ffn_layer_types len {}",
                tc.layer_types.len(),
                tc.ffn_layer_types.len()
            )));
        }
        let mut out = Vec::with_capacity(tc.layer_types.len());
        let mut dsa_seen = 0usize;
        for (block_idx, (lt, ft)) in tc
            .layer_types
            .iter()
            .zip(tc.ffn_layer_types.iter())
            .enumerate()
        {
            let mixer = match lt.as_str() {
                "linear_attention" => Mistral5MixerKind::Gdp,
                "full_attention" => Mistral5MixerKind::Dsa,
                other => {
                    return Err(ModelError::UnsupportedFormat(format!(
                        "unsupported mistral_large5 layer_type {other:?}"
                    )));
                }
            };
            let ffn = match ft.as_str() {
                "none" => Mistral5FfnKind::None,
                "dense" => Mistral5FfnKind::Dense,
                "moe" => Mistral5FfnKind::ShortcutMoE,
                other => {
                    return Err(ModelError::UnsupportedFormat(format!(
                        "unsupported mistral_large5 ffn_layer_type {other:?}"
                    )));
                }
            };
            let (use_sparse, has_indexer) = if mixer == Mistral5MixerKind::Dsa {
                let mode = if tc.index_topk_pattern.is_empty() {
                    "full"
                } else {
                    tc.index_topk_pattern
                        .get(dsa_seen % tc.index_topk_pattern.len())
                        .map_or("full", String::as_str)
                };
                dsa_seen += 1;
                match mode {
                    "full" => (true, true),
                    "shared" => (true, false),
                    _ => (false, false),
                }
            } else {
                (false, false)
            };
            out.push(Mistral5BlockSpec {
                block_idx,
                mixer_sublayer: block_idx,
                dense_ffn_sublayer: (ffn == Mistral5FfnKind::Dense).then_some(block_idx),
                mixer,
                ffn,
                use_sparse,
                has_indexer,
            });
        }
        out
    } else if !tc.hybrid_layer_pattern.is_empty() {
        parse_mistral5_blocks(&tc.hybrid_layer_pattern, None)?
    } else {
        return Err(ModelError::InvalidShape(
            "mistral_large5 config.json missing hybrid_layer_pattern and layer_types".into(),
        ));
    };

    let n_sublayers = if tc.hybrid_layer_pattern.is_empty() {
        tc.num_hidden_layers.max(blocks.len())
    } else {
        tc.hybrid_layer_pattern.len()
    };
    let (mtp_depth, mtp_n_layers, mtp_is_moe, mtp_shortcut_moe) = match tc.mtp_config {
        Some(m) => (m.depth, m.n_layers, m.is_moe, m.shortcut_moe),
        None if tc.num_nextn_predict_layers > 0 => (3, tc.num_nextn_predict_layers, true, true),
        None => (0, 0, false, false),
    };
    let vision = root.vision_config.map(|v| Mistral5VisionConfig {
        image_token_id: root.image_token_index,
        image_break_token_id: root.image_break_token_id,
        image_end_token_id: root.image_end_token_id,
        hidden_size: v.hidden_size,
        intermediate_size: v.intermediate_size,
        num_hidden_layers: v.num_hidden_layers,
        num_attention_heads: v.num_attention_heads,
        spatial_merge_size: root.spatial_merge_size.max(1),
        patch_size: v.patch_size.max(1),
        max_image_size: v.image_size.max(28),
        rope_theta: v.rope_theta,
        norm_eps: v.rms_norm_eps,
    });

    Ok(Mistral5Config {
        dim: tc.hidden_size,
        n_sublayers,
        hidden_dim: tc.intermediate_size,
        n_heads: tc.num_attention_heads,
        n_kv_heads: tc.num_key_value_heads,
        head_dim: tc.head_dim,
        norm_eps: tc.rms_norm_eps,
        vocab_size: tc.vocab_size,
        max_position_embeddings: tc.max_position_embeddings,
        tied_embeddings: tc.tie_word_embeddings,
        relu2_clamp_scale: tc.activation_tanh_clamp_scale,
        num_residuals: tc.num_residual_streams,
        wide_residual_max_forget: tc.wide_residual_max_forget,
        gdp_n_qk_heads: tc.linear_num_key_heads,
        gdp_n_v_heads: tc.linear_num_value_heads,
        gdp_qk_head_dim: tc.linear_key_head_dim,
        gdp_v_head_dim: tc.linear_value_head_dim,
        gdp_conv_kernel: tc.linear_conv_kernel_dim,
        gdp_num_householder: tc.linear_num_householder,
        gdp_decay_lower_bound: tc.linear_decay_lower_bound,
        dsa_topk: tc.index_topk.unwrap_or(2048),
        dsa_n_heads: tc.index_n_heads,
        dsa_head_dim: tc.index_head_dim,
        dsa_norm_eps: tc.indexer_norm_eps,
        dsa_fp8_kv_cache: true,
        moe_num_experts: tc.n_routed_experts,
        moe_top_k: tc.num_experts_per_tok,
        moe_routed_scale: tc.routed_scaling_factor,
        moe_expert_hidden_dim: tc.moe_intermediate_size,
        moe_latent_dim: tc.moe_latent_size,
        moe_num_shared: tc.n_shared_experts,
        moe_bias_on_score: tc.router_bias_space != "logit",
        mtp_depth,
        mtp_n_layers,
        mtp_is_moe,
        mtp_shortcut_moe,
        expert_format: Mistral5ExpertFormat::Mxfp4,
        oqh: None,
        vision,
        blocks,
        hybrid_layer_pattern: tc.hybrid_layer_pattern,
    })
}
