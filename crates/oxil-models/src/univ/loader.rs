//! Zero-copy Safetensors shard mapper building `UnivInitDesc` for `DirectUnivEngine`.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use oxil_metal::univ::{
    UnivBufDesc, UnivDFlashDesc, UnivDFlashLayerDesc, UnivInitDesc, UnivLayerDesc, UnivLinearDesc,
};
use serde_json::Value;

use crate::ModelError;
use crate::univ::spec::{UnivDFlashConfig, UniversalConfig};

#[derive(Debug, Clone)]
struct TensorLoc {
    shard_idx: u32,
    abs_offset: u64,
    dtype: String,
    shape: Vec<usize>,
}

struct ShardRegistry {
    paths: Vec<String>,
    tensors: HashMap<String, TensorLoc>,
}

impl ShardRegistry {
    fn new() -> Self {
        Self {
            paths: Vec::new(),
            tensors: HashMap::new(),
        }
    }

    fn register_dir(&mut self, dir: &Path) -> Result<HashMap<String, TensorLoc>, ModelError> {
        let mut local_map = HashMap::new();
        let shard_files = discover_shard_files(dir)?;
        for path in shard_files {
            let shard_idx = u32::try_from(self.paths.len())
                .map_err(|_| ModelError::InvalidShape("too many safetensors shards".into()))?;
            self.paths.push(path.display().to_string());
            parse_safetensors_header(&path, shard_idx, &mut local_map)?;
        }
        for (k, v) in &local_map {
            self.tensors.insert(k.clone(), v.clone());
        }
        Ok(local_map)
    }
}

fn discover_shard_files(dir: &Path) -> Result<Vec<PathBuf>, ModelError> {
    let idx_path = dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let raw = fs::read_to_string(&idx_path).map_err(|source| ModelError::ConfigIo {
            path: idx_path,
            source,
        })?;
        let val: Value = serde_json::from_str(&raw)?;
        let wm = val
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| ModelError::InvalidShape("missing weight_map in index.json".into()))?;
        let mut names: Vec<String> = wm
            .values()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        names.sort();
        names.dedup();
        return Ok(names.into_iter().map(|n| dir.join(n)).collect());
    }
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|source| ModelError::ConfigIo {
            path: dir.to_path_buf(),
            source,
        })?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        })
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(ModelError::MissingWeight(format!(
            "no .safetensors files in {}",
            dir.display()
        )));
    }
    Ok(files)
}

fn parse_safetensors_header(
    path: &Path,
    shard_idx: u32,
    out: &mut HashMap<String, TensorLoc>,
) -> Result<(), ModelError> {
    let mut f = File::open(path).map_err(|source| ModelError::ConfigIo {
        path: path.to_path_buf(),
        source,
    })?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|source| ModelError::ConfigIo {
            path: path.to_path_buf(),
            source,
        })?;
    let hlen = u64::from_le_bytes(len_buf);
    let hlen_usize = usize::try_from(hlen)
        .map_err(|_| ModelError::InvalidShape("safetensors header size overflow".into()))?;
    let mut hbuf = vec![0u8; hlen_usize];
    f.read_exact(&mut hbuf)
        .map_err(|source| ModelError::ConfigIo {
            path: path.to_path_buf(),
            source,
        })?;
    let map: BTreeMap<String, Value> = serde_json::from_slice(&hbuf)?;
    let data_base = 8u64 + hlen;
    for (name, entry) in map {
        if name == "__metadata__" {
            continue;
        }
        let dtype = entry
            .get("dtype")
            .and_then(Value::as_str)
            .unwrap_or("BF16")
            .to_owned();
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64().and_then(|x| usize::try_from(x).ok()))
                    .collect()
            })
            .unwrap_or_default();
        let start = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_u64)
            .unwrap_or(0);
        out.insert(
            name,
            TensorLoc {
                shard_idx,
                abs_offset: data_base + start,
                dtype,
                shape,
            },
        );
    }
    Ok(())
}

#[allow(clippy::cast_possible_truncation)]
fn resolve_linear(
    map: &HashMap<String, TensorLoc>,
    stem: &str,
    expected_rows: usize,
    expected_cols: usize,
    default_bits: u32,
    default_gs: u32,
) -> Option<UnivLinearDesc> {
    let w = map.get(&format!("{stem}.weight"))?;
    let rows = w.shape.first().copied().unwrap_or(expected_rows);
    let w_cols = w.shape.get(1).copied().unwrap_or(expected_cols);
    if let (Some(s), Some(b)) = (
        map.get(&format!("{stem}.scales")),
        map.get(&format!("{stem}.biases")),
    ) {
        let s_cols = s.shape.get(1).copied().unwrap_or(1).max(1);
        let cols = if expected_cols > 0 {
            expected_cols
        } else {
            s_cols * (default_gs as usize).max(1)
        };
        let gs = (cols / s_cols).max(1) as u32;
        let bits = if cols > 0 && w.dtype == "U32" {
            ((w_cols * 32) / cols) as u32
        } else {
            default_bits.max(4)
        };
        Some(UnivLinearDesc {
            w_shard: w.shard_idx,
            w_off: w.abs_offset,
            s_shard: s.shard_idx,
            s_off: s.abs_offset,
            b_shard: b.shard_idx,
            b_off: b.abs_offset,
            rows: rows as u32,
            cols: cols as u32,
            bits,
            gs,
            is_f16: s.dtype == "F16",
            present: true,
        })
    } else {
        Some(UnivLinearDesc {
            w_shard: w.shard_idx,
            w_off: w.abs_offset,
            s_shard: 0,
            s_off: 0,
            b_shard: 0,
            b_off: 0,
            rows: rows as u32,
            cols: w_cols as u32,
            bits: 0,
            gs: 0,
            is_f16: w.dtype == "F16",
            present: true,
        })
    }
}

fn require_linear(
    map: &HashMap<String, TensorLoc>,
    stem: &str,
    rows: usize,
    cols: usize,
    bits: u32,
    gs: u32,
) -> Result<UnivLinearDesc, ModelError> {
    resolve_linear(map, stem, rows, cols, bits, gs)
        .ok_or_else(|| ModelError::MissingWeight(format!("{stem}.weight")))
}

fn resolve_buf(map: &HashMap<String, TensorLoc>, key: &str) -> UnivBufDesc {
    map.get(key)
        .map_or_else(UnivBufDesc::default, |loc| UnivBufDesc {
            shard: loc.shard_idx,
            off: loc.abs_offset,
            is_f16: loc.dtype == "F16",
            present: true,
        })
}

fn require_buf(map: &HashMap<String, TensorLoc>, key: &str) -> Result<UnivBufDesc, ModelError> {
    let b = resolve_buf(map, key);
    if b.present {
        Ok(b)
    } else {
        Err(ModelError::MissingWeight(key.to_owned()))
    }
}

/// Builds the complete zero-copy `UnivInitDesc` for `DirectUnivEngine::create`.
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
pub fn build_univ_init_desc(
    model_dir: &Path,
    cfg: &UniversalConfig,
    dflash_dir: Option<&Path>,
    kv_mode: u32,
) -> Result<UnivInitDesc, ModelError> {
    let mut reg = ShardRegistry::new();
    let base_map = reg.register_dir(model_dir)?;

    let prefix = if base_map.contains_key("language_model.model.embed_tokens.weight") {
        "language_model.model"
    } else if base_map.contains_key("model.embed_tokens.weight") {
        "model"
    } else {
        return Err(ModelError::MissingWeight(
            "embed_tokens.weight (tried language_model.model.* and model.*)".into(),
        ));
    };

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let v = cfg.vocab_size;
    let q_dim = cfg.num_heads * cfg.head_dim;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;

    let embed_tokens = require_linear(
        &base_map,
        &format!("{prefix}.embed_tokens"),
        v,
        h,
        cfg.quant_bits,
        cfg.quant_group_size,
    )?;
    let final_norm = require_buf(&base_map, &format!("{prefix}.norm.weight"))?;
    let lm_head = resolve_linear(
        &base_map,
        "language_model.lm_head",
        v,
        h,
        cfg.quant_bits,
        cfg.quant_group_size,
    )
    .or_else(|| {
        resolve_linear(
            &base_map,
            "lm_head",
            v,
            h,
            cfg.quant_bits,
            cfg.quant_group_size,
        )
    })
    .unwrap_or(embed_tokens);

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for i in 0..cfg.num_layers {
        let lp = format!("{prefix}.layers.{i}");
        let sched = cfg.layer_schedule[i];
        let input_norm = require_buf(&base_map, &format!("{lp}.input_layernorm.weight"))?;
        let raw_post_attn =
            resolve_buf(&base_map, &format!("{lp}.post_attention_layernorm.weight"));
        let raw_pre_ffn = resolve_buf(&base_map, &format!("{lp}.pre_feedforward_layernorm.weight"));
        let raw_post_ffn = resolve_buf(
            &base_map,
            &format!("{lp}.post_feedforward_layernorm.weight"),
        );

        // Sandwich-norm models (Muse Glimmer, Gemma2/3) have all 4 norms; standard pre-norm
        // models (Llama, Qwen2/3, Mistral) use `post_attention_layernorm` as the pre-MLP norm.
        let (post_attn_norm, pre_ffn_norm, post_ffn_norm) = if raw_pre_ffn.present {
            (raw_post_attn, raw_pre_ffn, raw_post_ffn)
        } else {
            (
                UnivBufDesc::default(),
                raw_post_attn,
                UnivBufDesc::default(),
            )
        };
        if !pre_ffn_norm.present {
            return Err(ModelError::MissingWeight(format!(
                "{lp}.pre_feedforward_layernorm.weight or post_attention_layernorm.weight"
            )));
        }

        layers.push(UnivLayerDesc {
            input_norm,
            post_attn_norm,
            pre_ffn_norm,
            post_ffn_norm,
            q_proj: require_linear(
                &base_map,
                &format!("{lp}.self_attn.q_proj"),
                q_dim,
                h,
                cfg.quant_bits,
                cfg.quant_group_size,
            )?,
            k_proj: require_linear(
                &base_map,
                &format!("{lp}.self_attn.k_proj"),
                kv_dim,
                h,
                cfg.quant_bits,
                cfg.quant_group_size,
            )?,
            v_proj: require_linear(
                &base_map,
                &format!("{lp}.self_attn.v_proj"),
                kv_dim,
                h,
                cfg.quant_bits,
                cfg.quant_group_size,
            )?,
            o_proj: require_linear(
                &base_map,
                &format!("{lp}.self_attn.o_proj"),
                h,
                q_dim,
                cfg.quant_bits,
                cfg.quant_group_size,
            )?,
            attn_gate_proj: resolve_linear(
                &base_map,
                &format!("{lp}.self_attn.gate_proj"),
                q_dim,
                h,
                cfg.quant_bits,
                cfg.quant_group_size,
            )
            .unwrap_or_default(),
            q_norm: resolve_buf(&base_map, &format!("{lp}.self_attn.q_norm.weight")),
            k_norm: resolve_buf(&base_map, &format!("{lp}.self_attn.k_norm.weight")),
            gate_proj: require_linear(
                &base_map,
                &format!("{lp}.mlp.gate_proj"),
                inter,
                h,
                cfg.quant_bits,
                cfg.quant_group_size,
            )?,
            up_proj: require_linear(
                &base_map,
                &format!("{lp}.mlp.up_proj"),
                inter,
                h,
                cfg.quant_bits,
                cfg.quant_group_size,
            )?,
            down_proj: require_linear(
                &base_map,
                &format!("{lp}.mlp.down_proj"),
                h,
                inter,
                cfg.quant_bits,
                cfg.quant_group_size,
            )?,
            rope_theta: sched.rope_theta,
            sliding_window: sched.sliding_window,
            is_sliding: sched.is_sliding,
            has_rope: sched.has_rope,
        });
    }

    let dflash = if let Some(df_dir) = dflash_dir {
        build_dflash_desc(&mut reg, df_dir, cfg)?
    } else {
        UnivDFlashDesc::default()
    };

    let mut desc = UnivInitDesc {
        shard_paths: reg.paths,
        hidden_size: h as u32,
        intermediate_size: inter as u32,
        vocab_size: v as u32,
        num_layers: cfg.num_layers as u32,
        num_heads: cfg.num_heads as u32,
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        rms_norm_eps: cfg.rms_norm_eps,
        post_norm_eps: cfg.post_norm_eps,
        attn_scale: cfg.attn_scale,
        qk_scale_factor: cfg.qk_scale_factor,
        embed_scale: cfg.embed_scale,
        output_multiplier: cfg.output_multiplier,
        final_logit_softcap: cfg.final_logit_softcap,
        norm_embed_weightless: cfg.norm_embed_weightless,
        layer_norms_zero_centered: cfg.layer_norms_zero_centered,
        final_norm_zero_centered: cfg.final_norm_zero_centered,
        qk_norm_mode: cfg.qk_norm_mode,
        use_gelu_tanh: cfg.use_gelu_tanh,
        kv_mode,
        embed_tokens,
        final_norm,
        lm_head,
        layers,
        dflash,
    };
    compact_referenced_shards(&mut desc);
    Ok(desc)
}

/// Visits every active shard index inside `desc` (shared by shard-mark and shard-remap passes).
fn for_each_shard_mut(desc: &mut UnivInitDesc, mut f: impl FnMut(&mut u32)) {
    fn visit_buf(b: &mut UnivBufDesc, f: &mut impl FnMut(&mut u32)) {
        if b.present {
            f(&mut b.shard);
        }
    }
    fn visit_lin(l: &mut UnivLinearDesc, f: &mut impl FnMut(&mut u32)) {
        if l.present {
            f(&mut l.w_shard);
            if l.bits > 0 {
                f(&mut l.s_shard);
                f(&mut l.b_shard);
            }
        }
    }
    visit_lin(&mut desc.embed_tokens, &mut f);
    visit_buf(&mut desc.final_norm, &mut f);
    visit_lin(&mut desc.lm_head, &mut f);
    for l in &mut desc.layers {
        for b in [
            &mut l.input_norm,
            &mut l.post_attn_norm,
            &mut l.pre_ffn_norm,
            &mut l.post_ffn_norm,
            &mut l.q_norm,
            &mut l.k_norm,
        ] {
            visit_buf(b, &mut f);
        }
        for lin in [
            &mut l.q_proj,
            &mut l.k_proj,
            &mut l.v_proj,
            &mut l.o_proj,
            &mut l.attn_gate_proj,
            &mut l.gate_proj,
            &mut l.up_proj,
            &mut l.down_proj,
        ] {
            visit_lin(lin, &mut f);
        }
    }
    if desc.dflash.enabled {
        let df = &mut desc.dflash;
        visit_lin(&mut df.fc, &mut f);
        visit_buf(&mut df.hidden_norm, &mut f);
        visit_buf(&mut df.final_norm, &mut f);
        visit_lin(&mut df.selector_hidden_proj, &mut f);
        visit_buf(&mut df.selector_pred_cb, &mut f);
        visit_buf(&mut df.selector_succ_cb, &mut f);
        for l in &mut df.layers {
            for b in [
                &mut l.input_norm,
                &mut l.post_attn_norm,
                &mut l.q_norm,
                &mut l.k_norm,
                &mut l.attn_conv_base,
                &mut l.mlp_conv_base,
            ] {
                visit_buf(b, &mut f);
            }
            for lin in [
                &mut l.q_proj,
                &mut l.k_proj,
                &mut l.v_proj,
                &mut l.o_proj,
                &mut l.gate_proj,
                &mut l.up_proj,
                &mut l.down_proj,
                &mut l.attn_conv_proj,
                &mut l.mlp_conv_proj,
            ] {
                visit_lin(lin, &mut f);
            }
        }
    }
}

/// Prunes unreferenced safetensors shards (e.g. 3.5 GB vision-only shards on VLM checkpoints)
/// so Metal never opens, mmaps, or pins unused files, and remaps all shard indices densely.
fn compact_referenced_shards(desc: &mut UnivInitDesc) {
    let mut used = vec![false; desc.shard_paths.len()];
    for_each_shard_mut(desc, |s| {
        if let Some(slot) = used.get_mut(*s as usize) {
            *slot = true;
        }
    });
    if used.iter().all(|&x| x) {
        return;
    }
    let mut remap = vec![0u32; desc.shard_paths.len()];
    let mut next_paths = Vec::with_capacity(desc.shard_paths.len());
    for (old_idx, path) in desc.shard_paths.drain(..).enumerate() {
        if used[old_idx] {
            remap[old_idx] = u32::try_from(next_paths.len()).unwrap_or(0);
            next_paths.push(path);
        }
    }
    desc.shard_paths = next_paths;
    for_each_shard_mut(desc, |s| *s = remap[*s as usize]);
}

#[allow(clippy::cast_possible_truncation)]
fn build_dflash_desc(
    reg: &mut ShardRegistry,
    df_dir: &Path,
    target: &UniversalConfig,
) -> Result<UnivDFlashDesc, ModelError> {
    let df_cfg = UnivDFlashConfig::from_dir(df_dir, target)?;
    let map = reg.register_dir(df_dir)?;
    let pfx = if map.contains_key("model.fc.weight") {
        "model."
    } else {
        ""
    };
    let h = df_cfg.hidden_size;
    let inter = df_cfg.intermediate_size;
    let q_dim = df_cfg.num_heads * df_cfg.head_dim;
    let kv_dim = df_cfg.num_kv_heads * df_cfg.head_dim;
    let fc_in = df_cfg.target_layer_ids.len() * h;
    let conv_out = 2 * df_cfg.conv_taps * (h / df_cfg.conv_group_size.max(1));

    let fc = require_linear(
        &map,
        &format!("{pfx}fc"),
        h,
        fc_in,
        df_cfg.quant_bits,
        df_cfg.quant_group_size,
    )?;
    let hidden_norm = require_buf(&map, &format!("{pfx}hidden_norm.weight"))?;
    let final_norm = require_buf(&map, &format!("{pfx}norm.weight"))?;
    let sel_rank = df_cfg.selector_rank;
    let selector_hidden_proj = resolve_linear(
        &map,
        &format!("{pfx}candidate_selector.hidden_projection"),
        sel_rank,
        h,
        df_cfg.quant_bits,
        df_cfg.quant_group_size,
    )
    .unwrap_or_default();
    let selector_pred_cb = resolve_buf(
        &map,
        &format!("{pfx}candidate_selector.predecessor_codebook"),
    );
    let selector_succ_cb =
        resolve_buf(&map, &format!("{pfx}candidate_selector.successor_codebook"));
    let effective_sel_rank = if selector_hidden_proj.present {
        selector_hidden_proj.rows
    } else {
        sel_rank as u32
    };

    let mut layers = Vec::with_capacity(df_cfg.num_layers);
    for i in 0..df_cfg.num_layers {
        let lp = format!("{pfx}layers.{i}");
        layers.push(UnivDFlashLayerDesc {
            input_norm: require_buf(&map, &format!("{lp}.input_layernorm.weight"))?,
            post_attn_norm: require_buf(&map, &format!("{lp}.post_attention_layernorm.weight"))?,
            q_proj: require_linear(
                &map,
                &format!("{lp}.self_attn.q_proj"),
                q_dim,
                h,
                df_cfg.quant_bits,
                df_cfg.quant_group_size,
            )?,
            k_proj: require_linear(
                &map,
                &format!("{lp}.self_attn.k_proj"),
                kv_dim,
                h,
                df_cfg.quant_bits,
                df_cfg.quant_group_size,
            )?,
            v_proj: require_linear(
                &map,
                &format!("{lp}.self_attn.v_proj"),
                kv_dim,
                h,
                df_cfg.quant_bits,
                df_cfg.quant_group_size,
            )?,
            o_proj: require_linear(
                &map,
                &format!("{lp}.self_attn.o_proj"),
                h,
                q_dim,
                df_cfg.quant_bits,
                df_cfg.quant_group_size,
            )?,
            q_norm: require_buf(&map, &format!("{lp}.self_attn.q_norm.weight"))?,
            k_norm: require_buf(&map, &format!("{lp}.self_attn.k_norm.weight"))?,
            gate_proj: require_linear(
                &map,
                &format!("{lp}.mlp.gate_proj"),
                inter,
                h,
                df_cfg.quant_bits,
                df_cfg.quant_group_size,
            )?,
            up_proj: require_linear(
                &map,
                &format!("{lp}.mlp.up_proj"),
                inter,
                h,
                df_cfg.quant_bits,
                df_cfg.quant_group_size,
            )?,
            down_proj: require_linear(
                &map,
                &format!("{lp}.mlp.down_proj"),
                h,
                inter,
                df_cfg.quant_bits,
                df_cfg.quant_group_size,
            )?,
            attn_conv_base: resolve_buf(&map, &format!("{lp}.attention_conv.base_kernel")),
            attn_conv_proj: resolve_linear(
                &map,
                &format!("{lp}.attention_conv.kernel_projection"),
                conv_out,
                h,
                df_cfg.quant_bits,
                df_cfg.quant_group_size,
            )
            .unwrap_or_default(),
            mlp_conv_base: resolve_buf(&map, &format!("{lp}.mlp_conv.base_kernel")),
            mlp_conv_proj: resolve_linear(
                &map,
                &format!("{lp}.mlp_conv.kernel_projection"),
                conv_out,
                h,
                df_cfg.quant_bits,
                df_cfg.quant_group_size,
            )
            .unwrap_or_default(),
        });
    }

    Ok(UnivDFlashDesc {
        enabled: true,
        num_layers: df_cfg.num_layers as u32,
        n_q: df_cfg.num_heads as u32,
        n_kv: df_cfg.num_kv_heads as u32,
        head_dim: df_cfg.head_dim as u32,
        hidden_size: h as u32,
        inter_size: inter as u32,
        block_size: df_cfg.block_size as u32,
        mask_token_id: df_cfg.mask_token_id,
        max_ctx: df_cfg.max_ctx as u32,
        conv_taps: df_cfg.conv_taps as u32,
        conv_group_size: df_cfg.conv_group_size as u32,
        rope_theta: df_cfg.rope_theta,
        rms_eps: df_cfg.rms_norm_eps,
        target_layer_ids: df_cfg.target_layer_ids,
        fc,
        hidden_norm,
        final_norm,
        selector_rank: effective_sel_rank,
        selector_top_k: df_cfg.selector_top_k as u32,
        selector_hidden_proj,
        selector_pred_cb,
        selector_succ_cb,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_univ_init_desc_for_local_glimmer_dflash_and_qwen3_if_present()
    -> Result<(), ModelError> {
        let Ok(home) = std::env::var("HOME") else {
            return Ok(());
        };
        let glimmer = PathBuf::from(&home).join("models/Duckets/Muse-Glimmer-1.5-30B-MLX-4bit");
        let dflash =
            PathBuf::from(&home).join("models/kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit");
        if glimmer.is_dir() && dflash.is_dir() {
            let cfg = UniversalConfig::from_dir(&glimmer)?;
            let desc = build_univ_init_desc(&glimmer, &cfg, Some(&dflash), 1)?;
            assert_eq!(desc.num_layers, 52);
            assert_eq!(desc.hidden_size, 6656);
            assert_eq!(desc.intermediate_size, 19968);
            assert_eq!(desc.num_heads, 32);
            assert_eq!(desc.num_kv_heads, 2);
            assert!(desc.dflash.enabled);
            assert_eq!(desc.dflash.num_layers, 5);
            assert_eq!(desc.dflash.selector_rank, 256);
            assert!(desc.dflash.selector_hidden_proj.present);
            assert!(desc.dflash.selector_pred_cb.present);
            assert!(desc.dflash.selector_succ_cb.present);
            assert!(desc.layers[0].attn_gate_proj.present);
            assert!(desc.layers[0].is_sliding && desc.layers[0].has_rope);
            assert!(!desc.layers[3].is_sliding && !desc.layers[3].has_rope);
            // Vision-only shard 4 (3.5 GB) must be pruned so only 3 text + 1 draft shard remain.
            assert_eq!(desc.shard_paths.len(), 4);
        }
        let qwen3 = PathBuf::from(&home).join("models/mlx-community/Qwen3-4B-4bit");
        if qwen3.is_dir() {
            let cfg = UniversalConfig::from_dir(&qwen3)?;
            let desc = build_univ_init_desc(&qwen3, &cfg, None, 1)?;
            assert_eq!(desc.num_layers, 36);
            assert_eq!(desc.qk_norm_mode, 2);
            assert!(desc.layers[0].q_norm.present && desc.layers[0].k_norm.present);
        }
        Ok(())
    }
}
