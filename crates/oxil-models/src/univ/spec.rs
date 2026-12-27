//! Universal Direct Metal 4 Transformer configuration & family specifications.
//!
//! Parameterizes Meta `Muse Glimmer` (`1.0` & `1.5`), `Llama`, `Qwen2`, `Qwen3`, `Gemma2`,
//! `Gemma3`, and `Mistral` checkpoints from standard Hugging Face / MLX `config.json` files.

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::ModelError;

/// Supported Universal Direct Metal 4 Transformer architecture families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnivFamily {
    /// Meta Muse Glimmer (`1.0` / `1.5`, 30B hybrid sliding/NoPE + attention gate + softcap).
    MuseGlimmer,
    /// Meta Llama 2 / 3 / 3.1 / 3.2 / 3.3 dense GQA models.
    Llama,
    /// Alibaba Qwen2 / Qwen2.5 dense GQA models.
    Qwen2,
    /// Alibaba Qwen3 dense GQA models (weighted QK-Norm).
    Qwen3,
    /// Google Gemma 2 (sandwich centered RMSNorm + GeGLU + softcap).
    Gemma2,
    /// Google Gemma 3 (hybrid sliding/full + weighted centered QK-Norm + GeGLU).
    Gemma3,
    /// Mistral / Devstral / Codestral standard GQA models (`config.json`).
    Mistral,
}

impl UnivFamily {
    /// Short architecture label exposed in `GET /health`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MuseGlimmer => "muse_glimmer",
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Gemma2 => "gemma2",
            Self::Gemma3 => "gemma3",
            Self::Mistral => "mistral",
        }
    }

    fn from_model_type(mt: &str) -> Option<Self> {
        match mt.to_ascii_lowercase().as_str() {
            "muse_glimmer" | "muse_glimmer_text" => Some(Self::MuseGlimmer),
            "llama" => Some(Self::Llama),
            "qwen2" => Some(Self::Qwen2),
            "qwen3" => Some(Self::Qwen3),
            "gemma2" => Some(Self::Gemma2),
            "gemma3" | "gemma3_text" => Some(Self::Gemma3),
            "mistral" => Some(Self::Mistral),
            _ => None,
        }
    }
}

/// Per-layer attention schedule (sliding window vs full attention, RoPE vs NoPE).
#[derive(Debug, Clone, Copy)]
pub struct UnivLayerSchedule {
    /// RoPE base theta (`0.0` for NoPE layers).
    pub rope_theta: f32,
    /// Sliding window size in tokens (`0` for full causal attention).
    pub sliding_window: u32,
    /// Whether this layer uses a sliding-window KV ring buffer.
    pub is_sliding: bool,
    /// Whether rotary position embeddings are applied on this layer.
    pub has_rope: bool,
}

/// Parsed Universal Direct Metal 4 model configuration.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct UniversalConfig {
    /// Human-readable model identifier (directory basename).
    pub model_id: String,
    /// Architecture family.
    pub family: UnivFamily,
    /// Model hidden dimension `H`.
    pub hidden_size: usize,
    /// MLP intermediate dimension `I`.
    pub intermediate_size: usize,
    /// Vocabulary size `V`.
    pub vocab_size: usize,
    /// Number of Transformer decoder layers.
    pub num_layers: usize,
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of key/value heads (GQA).
    pub num_kv_heads: usize,
    /// Per-head dimension `D`.
    pub head_dim: usize,
    /// Maximum supported context window.
    pub max_position_embeddings: usize,
    /// Pre-norm RMSNorm epsilon.
    pub rms_norm_eps: f32,
    /// Post-norm RMSNorm epsilon (used by sandwich-norm architectures like Muse Glimmer).
    pub post_norm_eps: f32,
    /// Attention softmax scaling factor (`1 / sqrt(head_dim)` or `1 / sqrt(query_pre_attn_scalar)`).
    pub attn_scale: f32,
    /// Extra Q scaling factor applied after QK-Norm (`3.87` for Muse Glimmer, `1.0` otherwise).
    pub qk_scale_factor: f32,
    /// Embedding lookup multiplier (`sqrt(H)` for Gemma, `1.0` otherwise).
    pub embed_scale: f32,
    /// Pre-softcap logit multiplier (`0.19611613...` for Muse Glimmer, `1.0` otherwise).
    pub output_multiplier: f32,
    /// Final logit tanh softcap (`20.0` for Muse Glimmer, `30.0` for Gemma2, `0.0` = disabled).
    pub final_logit_softcap: f32,
    /// Apply weightless RMSNorm on embeddings (`true` for Muse Glimmer target).
    pub norm_embed_weightless: bool,
    /// Use Gemma-style `(1 + w)` centered RMSNorm for per-layer norms.
    pub layer_norms_zero_centered: bool,
    /// Use Gemma-style `(1 + w)` centered RMSNorm for final `model.norm`.
    pub final_norm_zero_centered: bool,
    /// QK-Norm mode: `0 = none`, `1 = weightless`, `2 = weighted w`, `3 = weighted (1+w)`.
    pub qk_norm_mode: u32,
    /// Use `gelu_tanh(gate) * up` instead of `silu(gate) * up`.
    pub use_gelu_tanh: bool,
    /// Use GGUF interleaved `(2i, 2i+1)` RoPE pairs instead of HF NeoX split-half `(i, i+D/2)`.
    pub interleaved_rope: bool,
    /// Whether `lm_head` shares `embed_tokens` weights.
    pub tie_word_embeddings: bool,
    /// Default affine quantization bits from `config.json` (`0` = dense BF16/F16).
    pub quant_bits: u32,
    /// Default affine quantization group size (`64` typical).
    pub quant_group_size: u32,
    /// BOS token ID, if declared.
    pub bos_token_id: Option<u32>,
    /// All EOS / stop token IDs.
    pub eos_token_ids: Vec<u32>,
    /// Official default sampling temperature.
    pub default_temperature: f32,
    /// Official default nucleus `top_p`.
    pub default_top_p: f32,
    /// Official default `top_k`.
    pub default_top_k: usize,
    /// Official default `min_p` (`0.0` = disabled).
    pub default_min_p: f32,
    /// Per-layer attention/RoPE schedule.
    pub layer_schedule: Vec<UnivLayerSchedule>,
}

/// Companion `DFlash2` block-diffusion drafter configuration (e.g. `Muse-Glimmer-1.5-30B-DFlash2`).
#[derive(Debug, Clone)]
pub struct UnivDFlashConfig {
    /// Draft hidden dimension (matches target `hidden_size`).
    pub hidden_size: usize,
    /// Draft MLP intermediate dimension.
    pub intermediate_size: usize,
    /// Number of draft Transformer layers (typically `5`).
    pub num_layers: usize,
    /// Number of draft query heads.
    pub num_heads: usize,
    /// Number of draft KV heads.
    pub num_kv_heads: usize,
    /// Per-head dimension (typically `128`).
    pub head_dim: usize,
    /// Draft block length `B` (`16` for Muse Glimmer 1.5 DFlash-2).
    pub block_size: usize,
    /// Mask token ID inserted at draft slots `1..B`.
    pub mask_token_id: u32,
    /// Draft sliding window ring capacity (`2048`).
    pub max_ctx: usize,
    /// Grouped convolution tap count (`2`).
    pub conv_taps: usize,
    /// Grouped convolution channel group size (`16`).
    pub conv_group_size: usize,
    /// RoPE base theta (`500000.0`).
    pub rope_theta: f32,
    /// RMSNorm epsilon (`1e-5`).
    pub rms_norm_eps: f32,
    /// Target hidden-state layer indices tapped into `fc`.
    pub target_layer_ids: Vec<u32>,
    /// Bilinear `CandidateSelector` low-rank dimension (e.g. `256`, `0` if absent).
    pub selector_rank: usize,
    /// Bilinear `CandidateSelector` top-K width (e.g. `16`).
    pub selector_top_k: usize,
    /// Default quantization bits (`4`, `8`, or `0`).
    pub quant_bits: u32,
    /// Default quantization group size (`64`).
    pub quant_group_size: u32,
}

fn u64_field(v: &Value, key: &str) -> Option<u64> {
    v.get(key).and_then(Value::as_u64)
}

#[allow(clippy::cast_possible_truncation)]
fn f32_field(v: &Value, key: &str) -> Option<f32> {
    v.get(key).and_then(Value::as_f64).map(|x| x as f32)
}

fn parse_eos_ids(root: &Value, text: &Value, gen_file: Option<&Value>) -> Vec<u32> {
    let mut out = Vec::new();
    for src in [
        gen_file,
        root.get("generation_config"),
        Some(root),
        Some(text),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(eos) = src.get("eos_token_id") {
            if let Some(id) = eos.as_u64().and_then(|x| u32::try_from(x).ok())
                && !out.contains(&id)
            {
                out.push(id);
            } else if let Some(arr) = eos.as_array() {
                for item in arr {
                    if let Some(id) = item.as_u64().and_then(|x| u32::try_from(x).ok())
                        && !out.contains(&id)
                    {
                        out.push(id);
                    }
                }
            }
        }
    }
    out
}

impl UniversalConfig {
    /// Returns `true` when `dir` is a supported Universal Metal 4 safetensors or GGUF checkpoint
    /// (excluding `qwen4`, `nemochonk`, and `dflash` drafters).
    #[must_use]
    pub fn is_universal_dir(dir: &Path) -> bool {
        if crate::univ::gguf_spec::is_universal_gguf(dir) {
            return true;
        }
        let cfg_path = dir.join("config.json");
        let Ok(raw) = fs::read_to_string(&cfg_path) else {
            return false;
        };
        let Ok(val) = serde_json::from_str::<Value>(&raw) else {
            return false;
        };
        if val.get("dflash_config").is_some() {
            return false;
        }
        let mt = val
            .get("model_type")
            .and_then(Value::as_str)
            .or_else(|| {
                val.get("text_config")
                    .and_then(|t| t.get("model_type"))
                    .and_then(Value::as_str)
            })
            .unwrap_or("");
        UnivFamily::from_model_type(mt).is_some()
    }

    /// Loads and validates a Universal Transformer checkpoint (`config.json` or `.gguf`).
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn from_dir(dir: &Path) -> Result<Self, ModelError> {
        if crate::univ::gguf_spec::is_universal_gguf(dir) {
            return crate::univ::gguf_spec::config_from_gguf_path(dir);
        }
        let cfg_path = dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::ConfigIo {
            path: cfg_path,
            source,
        })?;
        let root: Value = serde_json::from_str(&raw)?;
        let text = root
            .get("text_config")
            .filter(|v| v.is_object())
            .unwrap_or(&root);
        let mt = root
            .get("model_type")
            .and_then(Value::as_str)
            .or_else(|| text.get("model_type").and_then(Value::as_str))
            .unwrap_or("unknown");
        let family = UnivFamily::from_model_type(mt)
            .ok_or_else(|| ModelError::UnsupportedArchitecture(mt.to_owned()))?;

        let hidden_size = u64_field(text, "hidden_size").unwrap_or(0) as usize;
        let intermediate_size = u64_field(text, "intermediate_size").unwrap_or(0) as usize;
        let vocab_size = u64_field(text, "vocab_size").unwrap_or(0) as usize;
        let num_layers = u64_field(text, "num_hidden_layers").unwrap_or(0) as usize;
        let num_heads = u64_field(text, "num_attention_heads").unwrap_or(0) as usize;
        let num_kv_heads =
            u64_field(text, "num_key_value_heads").unwrap_or(num_heads as u64) as usize;
        let head_dim = u64_field(text, "head_dim")
            .map_or_else(|| hidden_size / num_heads.max(1), |v| v as usize);
        if hidden_size == 0 || num_layers == 0 || num_heads == 0 || vocab_size == 0 {
            return Err(ModelError::InvalidShape(
                "universal config.json missing required dimensions".into(),
            ));
        }

        let max_position_embeddings =
            u64_field(text, "max_position_embeddings").unwrap_or(131_072) as usize;
        let rms_norm_eps = f32_field(text, "rms_norm_eps").unwrap_or(1e-5);
        let post_norm_eps = f32_field(text, "post_norm_eps").unwrap_or(rms_norm_eps);
        let qk_scale_factor = f32_field(text, "qk_scale_factor").unwrap_or(1.0);
        let query_pre_attn = f32_field(text, "query_pre_attn_scalar");
        let attn_scale =
            query_pre_attn.map_or_else(|| 1.0 / (head_dim as f32).sqrt(), |s| 1.0 / s.sqrt());
        let embed_scale = match family {
            UnivFamily::Gemma2 | UnivFamily::Gemma3 => (hidden_size as f32).sqrt(),
            _ => 1.0,
        };
        let output_multiplier = f32_field(text, "output_multiplier").unwrap_or(1.0);
        let final_logit_softcap = f32_field(text, "final_logit_softcapping").unwrap_or(0.0);

        let norm_embed_weightless = family == UnivFamily::MuseGlimmer;
        let layer_norms_zero_centered = matches!(
            family,
            UnivFamily::MuseGlimmer | UnivFamily::Gemma2 | UnivFamily::Gemma3
        );
        // Verified directly from HF `modeling_muse_glimmer.py`: final `self.norm` is standard `w`!
        let final_norm_zero_centered = matches!(family, UnivFamily::Gemma2 | UnivFamily::Gemma3);
        let qk_norm_mode = match family {
            UnivFamily::MuseGlimmer => 1, // weightless FP32 QK RMSNorm
            UnivFamily::Qwen3 => 2,       // weighted `w` QK RMSNorm
            UnivFamily::Gemma3 => 3,      // weighted `(1+w)` QK RMSNorm
            _ => 0,
        };
        let act_str = text
            .get("hidden_activation")
            .or_else(|| text.get("hidden_act"))
            .and_then(Value::as_str)
            .unwrap_or("silu")
            .to_ascii_lowercase();
        let use_gelu_tanh = act_str.contains("gelu");
        let tie_word_embeddings = text
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let qcfg = root
            .get("quantization")
            .or_else(|| root.get("quantization_config"));
        let quant_bits = qcfg
            .and_then(|q| q.get("bits"))
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        let quant_group_size = qcfg
            .and_then(|q| q.get("group_size"))
            .and_then(Value::as_u64)
            .unwrap_or(64) as u32;

        let default_theta = text
            .pointer("/rope_parameters/rope_theta")
            .and_then(Value::as_f64)
            .or_else(|| text.get("rope_theta").and_then(Value::as_f64))
            .unwrap_or(500_000.0) as f32;
        let local_theta = text
            .get("rope_local_base_freq")
            .and_then(Value::as_f64)
            .map_or(default_theta, |v| v as f32);
        let default_sw = u64_field(text, "sliding_window").unwrap_or(0) as u32;
        let layer_types = text.get("layer_types").and_then(Value::as_array);
        let layer_thetas = text.get("layer_rope_theta").and_then(Value::as_array);

        let mut layer_schedule = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let is_sliding = layer_types
                .and_then(|a| a.get(i))
                .and_then(Value::as_str)
                .map_or(
                    default_sw > 0 && family == UnivFamily::Gemma2 && i % 2 == 0,
                    |s| s.contains("sliding"),
                );
            let fallback_theta = if is_sliding {
                local_theta
            } else {
                default_theta
            };
            let theta = layer_thetas
                .and_then(|a| a.get(i))
                .and_then(Value::as_f64)
                .map_or(fallback_theta, |t| t as f32);
            let has_rope = theta > 0.0;
            layer_schedule.push(UnivLayerSchedule {
                rope_theta: if has_rope { theta } else { 0.0 },
                sliding_window: if is_sliding { default_sw } else { 0 },
                is_sliding: is_sliding && default_sw > 0,
                has_rope,
            });
        }

        let gen_file: Option<Value> = fs::read_to_string(dir.join("generation_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let gen_cfg = root.get("generation_config");
        let model_id = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("universal-model")
            .to_owned();

        let bos_token_id = text
            .get("bos_token_id")
            .or_else(|| gen_file.as_ref().and_then(|g| g.get("bos_token_id")))
            .or_else(|| root.pointer("/generation_config/bos_token_id"))
            .or_else(|| root.get("bos_token_id"))
            .and_then(Value::as_u64)
            .and_then(|x| u32::try_from(x).ok());
        let eos_token_ids = parse_eos_ids(&root, text, gen_file.as_ref());

        let (fb_temp, fb_top_p, fb_top_k, fb_min_p) = family_creator_defaults(family, &model_id);
        let default_temperature = gen_file
            .as_ref()
            .and_then(|g| f32_field(g, "temperature"))
            .or_else(|| gen_cfg.and_then(|g| f32_field(g, "temperature")))
            .or_else(|| f32_field(&root, "temperature"))
            .unwrap_or(fb_temp);
        let default_top_p = gen_file
            .as_ref()
            .and_then(|g| f32_field(g, "top_p"))
            .or_else(|| gen_cfg.and_then(|g| f32_field(g, "top_p")))
            .or_else(|| f32_field(&root, "top_p"))
            .unwrap_or(fb_top_p);
        let default_top_k = gen_file
            .as_ref()
            .and_then(|g| u64_field(g, "top_k"))
            .or_else(|| gen_cfg.and_then(|g| u64_field(g, "top_k")))
            .or_else(|| u64_field(&root, "top_k"))
            .map_or(fb_top_k, |v| v as usize);
        let default_min_p = gen_file
            .as_ref()
            .and_then(|g| f32_field(g, "min_p"))
            .or_else(|| gen_cfg.and_then(|g| f32_field(g, "min_p")))
            .or_else(|| f32_field(&root, "min_p"))
            .unwrap_or(fb_min_p);

        Ok(Self {
            model_id,
            family,
            hidden_size,
            intermediate_size,
            vocab_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            max_position_embeddings,
            rms_norm_eps,
            post_norm_eps,
            attn_scale,
            qk_scale_factor,
            embed_scale,
            output_multiplier,
            final_logit_softcap,
            norm_embed_weightless,
            layer_norms_zero_centered,
            final_norm_zero_centered,
            qk_norm_mode,
            use_gelu_tanh,
            interleaved_rope: false,
            tie_word_embeddings,
            quant_bits,
            quant_group_size,
            bos_token_id,
            eos_token_ids,
            default_temperature,
            default_top_p,
            default_top_k,
            default_min_p,
            layer_schedule,
        })
    }

    /// Resolves `(temperature, top_p, top_k, min_p)` for the active thinking mode.
    ///
    /// Uses `dir/generation_config.json` (or creator family defaults), switching `Qwen3`
    /// to its official Non-Thinking preset (`0.7 / 0.80 / 20`) when `enable_thinking == false`.
    #[must_use]
    pub const fn resolve_mode_defaults(&self, enable_thinking: bool) -> (f32, f32, usize, f32) {
        if matches!(self.family, UnivFamily::Qwen3) && !enable_thinking {
            return (0.7, 0.8, 20, 0.0);
        }
        (
            self.default_temperature,
            self.default_top_p,
            self.default_top_k,
            self.default_min_p,
        )
    }
}

/// Official creator fallback `(temperature, top_p, top_k, min_p)` when `generation_config.json` omits fields.
pub(crate) fn family_creator_defaults(
    family: UnivFamily,
    model_id: &str,
) -> (f32, f32, usize, f32) {
    match family {
        UnivFamily::MuseGlimmer | UnivFamily::Gemma2 | UnivFamily::Gemma3 => (1.0, 0.95, 64, 0.0),
        UnivFamily::Qwen3 => (0.6, 0.95, 20, 0.0),
        UnivFamily::Qwen2 => (0.7, 0.8, 20, 0.0),
        UnivFamily::Llama => (0.6, 0.9, 0, 0.0),
        UnivFamily::Mistral => {
            if model_id.to_ascii_lowercase().contains("devstral") {
                (0.15, 1.0, 0, 0.0)
            } else {
                (0.7, 1.0, 0, 0.0)
            }
        }
    }
}

impl UnivDFlashConfig {
    /// Parses a companion `DFlash2` `config.json` and validates shape compatibility with `target`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_dir(dir: &Path, target: &UniversalConfig) -> Result<Self, ModelError> {
        let cfg_path = dir.join("config.json");
        let raw = fs::read_to_string(&cfg_path).map_err(|source| ModelError::ConfigIo {
            path: cfg_path,
            source,
        })?;
        let root: Value = serde_json::from_str(&raw)?;
        let df = root
            .get("dflash_config")
            .ok_or_else(|| ModelError::UnsupportedFormat("missing dflash_config".into()))?;
        let hidden_size = u64_field(&root, "hidden_size").unwrap_or(0) as usize;
        let vocab_size = u64_field(&root, "vocab_size").unwrap_or(0) as usize;
        if hidden_size != target.hidden_size || (vocab_size > 0 && vocab_size != target.vocab_size)
        {
            return Err(ModelError::InvalidShape(format!(
                "DFlash2 shape mismatch (got H={hidden_size}, V={vocab_size}; target H={}, V={})",
                target.hidden_size, target.vocab_size
            )));
        }
        let target_layer_ids: Vec<u32> = df
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                ModelError::InvalidShape("missing dflash_config.target_layer_ids".into())
            })?
            .iter()
            .filter_map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok()))
            .collect();
        let qcfg = root
            .get("quantization")
            .or_else(|| root.get("quantization_config"));
        Ok(Self {
            hidden_size,
            intermediate_size: u64_field(&root, "intermediate_size").unwrap_or(0) as usize,
            num_layers: u64_field(&root, "num_hidden_layers").unwrap_or(5) as usize,
            num_heads: u64_field(&root, "num_attention_heads").unwrap_or(32) as usize,
            num_kv_heads: u64_field(&root, "num_key_value_heads").unwrap_or(8) as usize,
            head_dim: u64_field(&root, "head_dim").unwrap_or(128) as usize,
            block_size: u64_field(df, "block_size").unwrap_or(16) as usize,
            mask_token_id: u64_field(df, "mask_token_id").unwrap_or(0) as u32,
            max_ctx: u64_field(&root, "sliding_window").unwrap_or(2048) as usize,
            conv_taps: u64_field(df, "conv_kernel_size").unwrap_or(2) as usize,
            conv_group_size: u64_field(df, "conv_group_size").unwrap_or(16) as usize,
            rope_theta: root
                .pointer("/rope_parameters/rope_theta")
                .and_then(Value::as_f64)
                .or_else(|| root.get("rope_theta").and_then(Value::as_f64))
                .unwrap_or(500_000.0) as f32,
            rms_norm_eps: f32_field(&root, "rms_norm_eps").unwrap_or(1e-5),
            target_layer_ids,
            selector_rank: u64_field(df, "selector_rank").unwrap_or(0) as usize,
            selector_top_k: u64_field(df, "selector_top_k").unwrap_or(16) as usize,
            quant_bits: qcfg
                .and_then(|q| q.get("bits"))
                .and_then(Value::as_u64)
                .unwrap_or(0) as u32,
            quant_group_size: qcfg
                .and_then(|q| q.get("group_size"))
                .and_then(Value::as_u64)
                .unwrap_or(64) as u32,
        })
    }
}
