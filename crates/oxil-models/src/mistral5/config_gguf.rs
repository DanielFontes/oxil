//! Parses [`Mistral5Config`] directly from GGUF v3 `nemochonk.*` metadata (zero `params.json` needed).

use std::path::Path;

use crate::ModelError;
use crate::gguf::{GgufCatalog, GgufFile, GgufValue, discover_companion_mtp, resolve_gguf_shards};

use super::config::{
    Mistral5BlockSpec, Mistral5Config, Mistral5ExpertFormat, Mistral5FfnKind, Mistral5MixerKind,
    Mistral5VisionConfig,
};
use super::vision::discover_mistral5_vision_dir_for;

/// Fast header-only probe returning `true` when `path` is a `.gguf` file or directory containing
/// a `general.architecture == "nemochonk"` GGUF v3 checkpoint (excluding standalone `mtp-*.gguf` /
/// `mmproj-*.gguf` companion files).
#[must_use]
pub fn is_gguf_mistral5_path(path: &Path) -> bool {
    let Ok(shards) = resolve_gguf_shards(path) else {
        return false;
    };
    let Some(first) = shards.first() else {
        return false;
    };
    let Ok(gf) = GgufFile::open(first) else {
        return false;
    };
    if gf.architecture() != Some("nemochonk") {
        return false;
    }
    // Reject standalone MTP draft files opened directly as trunk (they omit `output_norm.weight`).
    gf.tensors.contains_key("output_norm.weight")
}

fn req_usize(gf: &GgufFile, key: &str) -> Result<usize, ModelError> {
    gf.metadata
        .get(key)
        .and_then(GgufValue::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| ModelError::InvalidShape(format!("missing/invalid GGUF key `{key}`")))
}

fn opt_usize(gf: &GgufFile, key: &str, default: usize) -> usize {
    gf.metadata
        .get(key)
        .and_then(GgufValue::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(default)
}

fn opt_f32(gf: &GgufFile, key: &str, default: f32) -> f32 {
    gf.metadata
        .get(key)
        .and_then(GgufValue::as_f32)
        .unwrap_or(default)
}

/// Reads a per-layer scalar-or-array u32/u64 metadata key (matching llama.cpp `get_key_or_arr`).
fn layer_u32_arr(
    gf: &GgufFile,
    key: &str,
    n_layers: usize,
    default: usize,
) -> Result<Vec<usize>, ModelError> {
    match gf.metadata.get(key) {
        None => Ok(vec![default; n_layers]),
        Some(v) if v.as_u64().is_some() => {
            let x = usize::try_from(v.as_u64().unwrap_or(0)).unwrap_or(default);
            Ok(vec![x; n_layers])
        }
        Some(_) => {
            let arr = gf.get_u32_array(key)?.ok_or_else(|| {
                ModelError::InvalidShape(format!("expected u32 array for `{key}`"))
            })?;
            if arr.len() < n_layers {
                return Err(ModelError::InvalidShape(format!(
                    "GGUF array `{key}` len {} < block_count {n_layers}",
                    arr.len()
                )));
            }
            Ok(arr
                .into_iter()
                .take(n_layers)
                .map(|v| usize::try_from(v).unwrap_or(0))
                .collect())
        }
    }
}

fn resolve_trunk_block_count(
    raw_blocks: usize,
    nextn_layers: usize,
    has_embedded_nextn: bool,
) -> usize {
    if nextn_layers > 0 && raw_blocks > nextn_layers && has_embedded_nextn {
        raw_blocks - nextn_layers
    } else {
        raw_blocks
    }
}

/// Builds a validated [`Mistral5Config`] from a `nemochonk` GGUF v3 [`GgufCatalog`].
pub fn load_gguf_config(
    catalog: &GgufCatalog,
    source_path: &Path,
) -> Result<Mistral5Config, ModelError> {
    let gf = catalog.primary();
    let arch = gf.architecture().unwrap_or("unknown");
    if arch != "nemochonk" {
        return Err(ModelError::UnsupportedFormat(format!(
            "expected GGUF architecture `nemochonk`, got `{arch}`"
        )));
    }

    let raw_blocks = req_usize(gf, "nemochonk.block_count")?;
    let nextn_layers = opt_usize(gf, "nemochonk.nextn_predict_layers", 0);
    // Converters that embed MTP inside the trunk GGUF (e.g. lmstudio-community) report
    // `block_count = trunk + nextn` (41 = 40 + 1). Strip trailing `blk.<N>.nextn.*` blocks
    // so `blocks` holds only the trunk and `build_companion_mtp` binds `blk.<trunk>` cleanly.
    let has_embedded_nextn = nextn_layers > 0
        && raw_blocks > nextn_layers
        && catalog
            .get(&format!(
                "blk.{}.nextn.eh_proj.weight",
                raw_blocks - nextn_layers
            ))
            .is_some();
    let n_blocks = resolve_trunk_block_count(raw_blocks, nextn_layers, has_embedded_nextn);
    let dim = req_usize(gf, "nemochonk.embedding_length")?;
    let max_pos = opt_usize(gf, "nemochonk.context_length", 1_048_576);
    let n_heads = req_usize(gf, "nemochonk.attention.head_count")?;
    let head_dim = req_usize(gf, "nemochonk.attention.key_length")?;
    let kv_heads_arr = layer_u32_arr(gf, "nemochonk.attention.head_count_kv", n_blocks, 0)?;
    let ff_arr = layer_u32_arr(gf, "nemochonk.feed_forward_length", n_blocks, 0)?;
    let exp_ff_arr = layer_u32_arr(gf, "nemochonk.expert_feed_forward_length", n_blocks, 0)?;

    let hidden_dim = ff_arr.iter().copied().max().unwrap_or(12_288);
    let moe_expert_hidden_dim = exp_ff_arr.iter().copied().max().unwrap_or(4096);
    let n_kv_heads = kv_heads_arr.iter().copied().max().unwrap_or(1).max(1);
    let norm_eps = opt_f32(gf, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    let dsa_norm_eps = opt_f32(gf, "nemochonk.attention.layer_norm_epsilon", 1e-6);
    let num_residuals = opt_usize(gf, "nemochonk.hyper_connection.count", 3);

    let gdp_n_qk_heads = opt_usize(gf, "nemochonk.ssm.group_count", 24);
    let gdp_qk_head_dim = opt_usize(gf, "nemochonk.ssm.state_size", 128);
    let ssm_inner = opt_usize(gf, "nemochonk.ssm.inner_size", gdp_n_qk_heads * 64);
    let gdp_v_head_dim = ssm_inner / gdp_n_qk_heads.max(1);
    let gdp_conv_kernel = opt_usize(gf, "nemochonk.ssm.conv_kernel", 4);
    let gdp_decay_lower_bound = gf
        .metadata
        .get("nemochonk.ssm.decay_min")
        .and_then(GgufValue::as_f32)
        .filter(|&v| v < 0.0);

    let dsa_n_heads = opt_usize(gf, "nemochonk.attention.indexer.head_count", 4);
    let dsa_head_dim = opt_usize(gf, "nemochonk.attention.indexer.key_length", 128);
    let dsa_topk = opt_usize(gf, "nemochonk.attention.indexer.top_k", 2048);

    let moe_num_experts = opt_usize(gf, "nemochonk.expert_count", 512);
    let moe_top_k = opt_usize(gf, "nemochonk.expert_used_count", 10);
    let moe_num_shared = opt_usize(gf, "nemochonk.expert_shared_count", 1);
    let moe_routed_scale = opt_f32(gf, "nemochonk.expert_weights_scale", 3.16);
    let moe_latent_dim = opt_usize(gf, "nemochonk.moe_latent_size", 768);
    let bias_space = gf
        .metadata
        .get("nemochonk.router_bias_space")
        .and_then(GgufValue::as_str)
        .unwrap_or("score");
    let moe_bias_on_score = bias_space != "logit";

    let vocab_size = catalog
        .get("token_embd.weight")
        .and_then(|t| t.info.row_major_shape().first().copied())
        .or_else(|| {
            gf.metadata
                .get("tokenizer.ggml.tokens")
                .and_then(|v| match v {
                    GgufValue::Array(a) => Some(a.len()),
                    GgufValue::LazyArray { count, .. } => Some(*count),
                    _ => None,
                })
        })
        .unwrap_or(262_144);

    let mut blocks = Vec::with_capacity(n_blocks);
    let mut pattern = String::with_capacity(n_blocks * 2);
    for i in 0..n_blocks {
        let is_dsa = kv_heads_arr[i] > 0;
        let mixer = if is_dsa {
            pattern.push('*');
            Mistral5MixerKind::Dsa
        } else {
            pattern.push('M');
            Mistral5MixerKind::Gdp
        };
        let ffn = if exp_ff_arr[i] > 0 {
            pattern.push('E');
            Mistral5FfnKind::ShortcutMoE
        } else if ff_arr[i] > 0 {
            pattern.push('-');
            Mistral5FfnKind::Dense
        } else {
            Mistral5FfnKind::None
        };
        blocks.push(Mistral5BlockSpec {
            block_idx: i,
            mixer_sublayer: i,
            dense_ffn_sublayer: (ffn == Mistral5FfnKind::Dense).then_some(i),
            mixer,
            ffn,
            use_sparse: is_dsa,
            has_indexer: is_dsa,
        });
    }

    let has_mtp = discover_companion_mtp(source_path).is_some()
        || gf
            .metadata
            .get("nemochonk.nextn_predict_layers")
            .and_then(GgufValue::as_u64)
            .is_some_and(|n| n > 0);

    let vision = discover_mistral5_vision_dir_for(Some(source_path))
        .and_then(|dir| Mistral5VisionConfig::from_addon_dir(&dir, dim, norm_eps));

    Ok(Mistral5Config {
        dim,
        n_sublayers: pattern.len(),
        hidden_dim,
        n_heads,
        n_kv_heads,
        head_dim,
        norm_eps,
        vocab_size,
        max_position_embeddings: max_pos,
        tied_embeddings: false,
        relu2_clamp_scale: 16.0,
        num_residuals,
        wide_residual_max_forget: 0.1,
        gdp_n_qk_heads,
        gdp_n_v_heads: gdp_n_qk_heads,
        gdp_qk_head_dim,
        gdp_v_head_dim,
        gdp_conv_kernel,
        gdp_num_householder: 3,
        gdp_decay_lower_bound,
        dsa_topk,
        dsa_n_heads,
        dsa_head_dim,
        dsa_norm_eps,
        dsa_fp8_kv_cache: true,
        moe_num_experts,
        moe_top_k,
        moe_routed_scale,
        moe_expert_hidden_dim,
        moe_latent_dim,
        moe_num_shared,
        moe_bias_on_score,
        mtp_depth: if has_mtp { 3 } else { 0 },
        mtp_n_layers: usize::from(has_mtp),
        mtp_is_moe: has_mtp,
        mtp_shortcut_moe: has_mtp,
        expert_format: Mistral5ExpertFormat::Gguf,
        oqh: None,
        vision,
        blocks,
        hybrid_layer_pattern: pattern,
    })
}

#[cfg(test)]
mod tests {
    use super::resolve_trunk_block_count;

    #[test]
    fn strips_embedded_nextn_mtp_layer_from_block_count() {
        // lmstudio-community GGUF: block_count=41 includes embedded blk.40.nextn.*
        assert_eq!(resolve_trunk_block_count(41, 1, true), 40);
        // Standalone trunk GGUF (ISTA-DASLab): block_count=40 with companion mtp-*.gguf
        assert_eq!(resolve_trunk_block_count(40, 0, false), 40);
        assert_eq!(resolve_trunk_block_count(40, 1, false), 40);
    }
}
