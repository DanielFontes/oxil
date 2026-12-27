//! Universal Dense GGUF architecture detection and `UniversalConfig` parser across all 7
//! `UnivFamily` architectures (`MuseGlimmer`, `Llama`, `Qwen2`, `Qwen3`, `Gemma2`, `Gemma3`,
//! `Mistral`).

use std::path::Path;

use crate::ModelError;
use crate::gguf::{GgufCatalog, GgufFile, GgufValue, is_gguf_checkpoint, resolve_gguf_shards};
use crate::univ::spec::{UnivFamily, UnivLayerSchedule, UniversalConfig, family_creator_defaults};

/// Maps a GGUF `general.architecture` string to a supported [`UnivFamily`].
///
/// Explicitly excludes `nemochonk` (routed to `Mistral5`) and `dflash` drafters.
#[must_use]
pub fn univ_family_from_gguf_arch(arch: &str) -> Option<UnivFamily> {
    match arch.to_ascii_lowercase().as_str() {
        "muse-glimmer" | "muse_glimmer" | "muse_glimmer_text" => Some(UnivFamily::MuseGlimmer),
        "llama" => Some(UnivFamily::Llama),
        "qwen2" => Some(UnivFamily::Qwen2),
        "qwen3" => Some(UnivFamily::Qwen3),
        "gemma2" => Some(UnivFamily::Gemma2),
        "gemma3" | "gemma3_text" => Some(UnivFamily::Gemma3),
        "mistral" | "mistral3" => Some(UnivFamily::Mistral),
        _ => None,
    }
}

/// Returns `true` when `path` is a `.gguf` file or directory whose primary shard declares a
/// supported Universal dense architecture (`muse-glimmer`, `llama`, `qwen2`, `qwen3`, `gemma2`,
/// `gemma3`, `mistral`) and is not a standalone `dflash` drafter.
#[must_use]
pub fn is_universal_gguf(path: &Path) -> bool {
    if !is_gguf_checkpoint(path) {
        return false;
    }
    let Ok(shards) = resolve_gguf_shards(path) else {
        return false;
    };
    let Some(first) = shards.first() else {
        return false;
    };
    let Ok(gf) = GgufFile::open(first) else {
        return false;
    };
    if gf.metadata.contains_key("dflash.block_size") {
        return false;
    }
    gf.architecture()
        .and_then(univ_family_from_gguf_arch)
        .is_some()
}

/// Parses a [`UniversalConfig`] directly from a GGUF path (file or directory).
pub fn config_from_gguf_path(path: &Path) -> Result<UniversalConfig, ModelError> {
    let catalog = GgufCatalog::open(path)?;
    config_from_gguf(&catalog, path)
}

fn meta_u64(gf: &GgufFile, arch: &str, suffix: &str) -> Option<u64> {
    gf.metadata
        .get(&format!("{arch}.{suffix}"))
        .and_then(GgufValue::as_u64)
}

fn meta_f32(gf: &GgufFile, arch: &str, suffix: &str) -> Option<f32> {
    gf.metadata
        .get(&format!("{arch}.{suffix}"))
        .and_then(GgufValue::as_f32)
}

fn parse_sliding_pattern(gf: &GgufFile, arch: &str, num_layers: usize) -> Option<Vec<bool>> {
    let val = gf
        .metadata
        .get(&format!("{arch}.attention.sliding_window_pattern"))?;
    match val {
        GgufValue::Array(items) if items.len() == num_layers => items
            .iter()
            .map(GgufValue::as_bool)
            .collect::<Option<Vec<bool>>>(),
        _ => {
            // Scalar period `P` (Gemma 3 convention: every P-th layer is full, others sliding).
            let period = val.as_u64().and_then(|v| usize::try_from(v).ok())?;
            if period == 0 {
                return None;
            }
            Some(
                (0..num_layers)
                    .map(|i| !(i + 1).is_multiple_of(period))
                    .collect(),
            )
        }
    }
}

fn infer_vocab_size(catalog: &GgufCatalog) -> usize {
    let gf = catalog.primary();
    if let Some(val) = gf.metadata.get("tokenizer.ggml.tokens") {
        match val {
            GgufValue::Array(v) => return v.len(),
            GgufValue::LazyArray { count, .. } => return *count,
            _ => {}
        }
    }
    catalog
        .get("token_embd.weight")
        .and_then(|loc| loc.info.row_major_shape().first().copied())
        .unwrap_or(0)
}

fn gguf_model_id(path: &Path) -> String {
    if path.is_file() {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("universal-gguf")
            .to_owned()
    } else {
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("universal-gguf")
            .to_owned()
    }
}

/// Parses a complete [`UniversalConfig`] from an already-opened [`GgufCatalog`].
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]
pub fn config_from_gguf(
    catalog: &GgufCatalog,
    model_path: &Path,
) -> Result<UniversalConfig, ModelError> {
    let gf = catalog.primary();
    let arch = gf
        .architecture()
        .ok_or_else(|| ModelError::InvalidShape("GGUF missing general.architecture".into()))?;
    let family = univ_family_from_gguf_arch(arch)
        .ok_or_else(|| ModelError::UnsupportedArchitecture(arch.to_owned()))?;

    let num_layers = meta_u64(gf, arch, "block_count").unwrap_or(0) as usize;
    let hidden_size = meta_u64(gf, arch, "embedding_length").unwrap_or(0) as usize;
    let intermediate_size = meta_u64(gf, arch, "feed_forward_length").unwrap_or(0) as usize;
    let num_heads = meta_u64(gf, arch, "attention.head_count").unwrap_or(0) as usize;
    let num_kv_heads =
        meta_u64(gf, arch, "attention.head_count_kv").unwrap_or(num_heads as u64) as usize;
    let head_dim = meta_u64(gf, arch, "attention.key_length")
        .map_or_else(|| hidden_size / num_heads.max(1), |v| v as usize);
    let vocab_size = infer_vocab_size(catalog);
    if hidden_size == 0 || num_layers == 0 || num_heads == 0 || vocab_size == 0 {
        return Err(ModelError::InvalidShape(format!(
            "GGUF ({arch}) missing required model dimensions (H={hidden_size}, L={num_layers}, n_q={num_heads}, V={vocab_size})"
        )));
    }

    let max_position_embeddings = meta_u64(gf, arch, "context_length").unwrap_or(131_072) as usize;
    let rms_norm_eps = meta_f32(gf, arch, "attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
    let post_norm_eps = if family == UnivFamily::MuseGlimmer {
        meta_f32(gf, arch, "attention.post_norm_rms_epsilon").unwrap_or(1e-8)
    } else {
        rms_norm_eps
    };

    let query_pre_attn = meta_f32(gf, arch, "attention.query_pre_attn_scalar");
    let attn_scale = query_pre_attn
        .filter(|&s| s > 0.0)
        .map_or_else(|| 1.0 / (head_dim as f32).sqrt(), |s| 1.0 / s.sqrt());

    let embed_scale = match family {
        UnivFamily::Gemma2 | UnivFamily::Gemma3 => (hidden_size as f32).sqrt(),
        _ => 1.0,
    };
    let output_multiplier = meta_f32(gf, arch, "logit_scale").unwrap_or(1.0);
    let final_logit_softcap = meta_f32(gf, arch, "final_logit_softcapping").unwrap_or(0.0);

    let has_qk_norm_tensors = catalog.get("blk.0.attn_q_norm.weight").is_some()
        && catalog.get("blk.0.attn_k_norm.weight").is_some();
    // In llama.cpp GGUF checkpoints, Gemma2/Gemma3/Muse-Glimmer norm weights ALREADY have `+1.0`
    // baked in, and Muse-Glimmer `attn_q_norm.weight` stores the `qk_scale_factor` (`3.87`) directly.
    let (qk_norm_mode, qk_scale_factor) = if has_qk_norm_tensors {
        (2u32, 1.0f32)
    } else if family == UnivFamily::MuseGlimmer {
        (1u32, 3.87f32)
    } else {
        (0u32, 1.0f32)
    };

    let default_theta = meta_f32(gf, arch, "rope.freq_base").unwrap_or(match family {
        UnivFamily::Gemma3 => 1_000_000.0,
        UnivFamily::Qwen2 | UnivFamily::Qwen3 => 1_000_000.0,
        _ => 500_000.0,
    });
    let local_theta = meta_f32(gf, arch, "rope.freq_base_local").unwrap_or(match family {
        UnivFamily::Gemma3 => 10_000.0,
        _ => default_theta,
    });
    let default_sw = meta_u64(gf, arch, "attention.sliding_window").unwrap_or(0) as u32;
    let sw_pattern = parse_sliding_pattern(gf, arch, num_layers);

    let mut layer_schedule = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let is_sliding = match (&sw_pattern, family) {
            (Some(pat), _) => pat[i] && default_sw > 0,
            (None, UnivFamily::MuseGlimmer) => !(i + 1).is_multiple_of(4) && default_sw > 0,
            (None, UnivFamily::Gemma2) => i % 2 == 0 && default_sw > 0,
            (None, UnivFamily::Gemma3) => !(i + 1).is_multiple_of(6) && default_sw > 0,
            (None, UnivFamily::Mistral) => default_sw > 0,
            (None, _) => false,
        };
        let has_rope = match family {
            UnivFamily::MuseGlimmer => is_sliding,
            _ => true,
        };
        let theta = if !has_rope {
            0.0
        } else if is_sliding {
            local_theta
        } else {
            default_theta
        };
        layer_schedule.push(UnivLayerSchedule {
            rope_theta: theta,
            sliding_window: if is_sliding { default_sw } else { 0 },
            is_sliding,
            has_rope,
        });
    }

    let bos_token_id = gf
        .metadata
        .get("tokenizer.ggml.bos_token_id")
        .and_then(GgufValue::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    let mut eos_token_ids = Vec::new();
    for key in [
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eog_token_id",
    ] {
        if let Some(id) = gf
            .metadata
            .get(key)
            .and_then(GgufValue::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            && !eos_token_ids.contains(&id)
        {
            eos_token_ids.push(id);
        }
    }

    let model_id = gguf_model_id(model_path);
    let (default_temperature, default_top_p, default_top_k, default_min_p) =
        family_creator_defaults(family, &model_id);
    let interleaved_rope = matches!(
        family,
        UnivFamily::Llama | UnivFamily::Mistral | UnivFamily::MuseGlimmer
    );
    let tie_word_embeddings = catalog.get("output.weight").is_none();

    Ok(UniversalConfig {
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
        norm_embed_weightless: family == UnivFamily::MuseGlimmer,
        layer_norms_zero_centered: false,
        final_norm_zero_centered: false,
        qk_norm_mode,
        use_gelu_tanh: matches!(family, UnivFamily::Gemma2 | UnivFamily::Gemma3),
        interleaved_rope,
        tie_word_embeddings,
        quant_bits: 0,
        quant_group_size: 0,
        bos_token_id,
        eos_token_ids,
        default_temperature,
        default_top_p,
        default_top_k,
        default_min_p,
        layer_schedule,
    })
}
