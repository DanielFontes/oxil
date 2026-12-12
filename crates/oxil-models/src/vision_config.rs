//! Vision encoder configuration and multimodal special token IDs for `Qwen4-35B-A3B`.

use serde::Deserialize;
use serde_json::Value;

/// Special token IDs marking visual spans in `Qwen4` token streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionSpecialTokens {
    /// `<|vision_start|>` (`248_053`).
    pub vision_start_id: u32,
    /// `<|vision_end|>` (`248_054`).
    pub vision_end_id: u32,
    /// `<|image_pad|>` (`248_056`).
    pub image_token_id: u32,
    /// `<|video_pad|>` (`248_057`).
    pub video_token_id: u32,
}

impl Default for VisionSpecialTokens {
    fn default() -> Self {
        Self {
            vision_start_id: 248_053,
            vision_end_id: 248_054,
            image_token_id: 248_056,
            video_token_id: 248_057,
        }
    }
}

impl VisionSpecialTokens {
    /// Parses optional vision special token ID overrides from root `config.json`.
    #[must_use]
    pub fn from_root(root: &Value) -> Self {
        let def = Self::default();
        let read_u32 = |key: &str, fallback: u32| -> u32 {
            root.get(key)
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(fallback)
        };
        Self {
            vision_start_id: read_u32("vision_start_token_id", def.vision_start_id),
            vision_end_id: read_u32("vision_end_token_id", def.vision_end_id),
            image_token_id: read_u32("image_token_id", def.image_token_id),
            video_token_id: read_u32("video_token_id", def.video_token_id),
        }
    }
}

/// Configuration for the `Qwen4` Vision Transformer tower (`vision_config` in `config.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    /// Number of `ViT` transformer blocks (`27`).
    #[serde(default = "default_depth")]
    pub depth: usize,
    /// `ViT` hidden width (`1152`).
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    /// Number of `ViT` attention heads (`16`, `head_dim = 72`).
    #[serde(default = "default_num_heads")]
    pub num_heads: usize,
    /// `ViT` MLP intermediate width (`4304`).
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    /// RGB input channels (`3`).
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    /// Spatial patch size (`16`).
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    /// Temporal patch size (`2`).
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    /// Spatial patch-merger factor (`2`, merging `2x2` patches into one LLM visual token).
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    /// Projected output hidden size matching the text backbone (`2048`).
    #[serde(default = "default_out_hidden_size")]
    pub out_hidden_size: usize,
    /// Learned 2D absolute position table size (`2304 = 48 x 48`).
    #[serde(default = "default_num_pos_emb")]
    pub num_position_embeddings: usize,
    /// Hidden activation in `ViT` blocks (`"gelu_pytorch_tanh"`).
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
}

impl VisionConfig {
    /// Per-head dimension inside the `ViT` (`hidden_size / num_heads`, `72`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Spatial stride factor (`patch_size * spatial_merge_size`, `32`).
    #[must_use]
    pub const fn image_factor(&self) -> usize {
        self.patch_size * self.spatial_merge_size
    }

    /// Per-patch flattened pixel count (`temporal_patch_size * patch_size^2 * in_channels`, `1536`).
    #[must_use]
    pub const fn patch_elements(&self) -> usize {
        self.temporal_patch_size * self.patch_size * self.patch_size * self.in_channels
    }

    /// Whether `ViT` block MLPs use tanh-approximate `GELU` (`gelu_pytorch_tanh`).
    #[must_use]
    pub fn uses_tanh_gelu(&self) -> bool {
        self.hidden_act.contains("tanh")
    }
}

const fn default_depth() -> usize {
    27
}
const fn default_hidden_size() -> usize {
    1_152
}
const fn default_num_heads() -> usize {
    16
}
const fn default_intermediate_size() -> usize {
    4_304
}
const fn default_in_channels() -> usize {
    3
}
const fn default_patch_size() -> usize {
    16
}
const fn default_temporal_patch_size() -> usize {
    2
}
const fn default_spatial_merge_size() -> usize {
    2
}
const fn default_out_hidden_size() -> usize {
    2_048
}
const fn default_num_pos_emb() -> usize {
    2_304
}
fn default_hidden_act() -> String {
    "gelu_pytorch_tanh".to_owned()
}
