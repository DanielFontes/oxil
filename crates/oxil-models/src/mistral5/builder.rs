//! Builds the zero-copy `M5EngineInitDesc` from parsed `Mistral5Config` and `Mistral5ShardSet`.

use oxil_metal::mistral5::{
    M5BlockDesc, M5EngineInitDesc, M5ExpertDesc, M5FitqExpertDesc, M5LinearDesc, M5MtpDesc,
    M5TensorRef,
};

use crate::ModelError;
use crate::fitq::{OqhConfig, deduce_oqh_v2_spec, validate_no_oqh_v1_keys};

use super::config::{Mistral5Config, Mistral5FfnKind, Mistral5MixerKind};
use super::loader::{M5DType, M5TensorLoc, Mistral5ShardSet};
use super::{Mistral5KvMode, Mistral5LoadOptions};

fn to_u32(val: usize, label: &str) -> Result<u32, ModelError> {
    u32::try_from(val)
        .map_err(|_| ModelError::InvalidShape(format!("Mistral 5 {label} overflows u32: {val}")))
}

fn dtype_code(dt: M5DType) -> u32 {
    match dt {
        M5DType::Bf16 => 0,
        M5DType::F16 => 1,
        M5DType::F32 => 2,
        M5DType::U8 => 3,
        M5DType::U32 => 4,
        M5DType::F8E4M3 => 5,
    }
}

fn tref(shards: &Mistral5ShardSet, name: &str) -> Result<M5TensorRef, ModelError> {
    let loc = shards.require(name)?;
    loc_to_ref(loc)
}

fn loc_to_ref(loc: &M5TensorLoc) -> Result<M5TensorRef, ModelError> {
    Ok(M5TensorRef {
        shard_idx: to_u32(loc.shard_idx, "shard_idx")?,
        byte_offset: loc.file_offset as u64,
        dtype: dtype_code(loc.dtype),
    })
}

/// Resolves a linear projection supporting:
/// - `format = 0`: BF16 (`<prefix>.weight`)
/// - `format = 1`: pre-packed FP8 E4M3 (`<prefix>.weight` U8/F8_E4M3 + `<prefix>.weight_scale` U8)
/// - `format = 2`: BF16 + FP32 `<prefix>.qscale_weight` (quantized on load to FP8 + UE8M0)
/// - `format = 3`: Affine Q8 `gs=64` (`<prefix>.weight` U32/U8 + `.scales` + `.biases`)
/// - `format = 4`: Affine Q4 `gs=64` (`<prefix>.weight` U32/U8 + `.scales` + `.biases`)
fn linear_desc(
    shards: &Mistral5ShardSet,
    prefix: &str,
    expected_in_dim: usize,
) -> Result<M5LinearDesc, ModelError> {
    let weight_key = format!("{prefix}.weight");
    let w = shards.require(&weight_key)?;
    let &[out_dim, w_cols] = w.shape.as_slice() else {
        return Err(ModelError::InvalidShape(format!(
            "expected 2D linear weight for {weight_key}, got {:?}",
            w.shape
        )));
    };
    if let (Some(sc), Some(bi)) = (
        shards.get(&format!("{prefix}.scales")),
        shards.get(&format!("{prefix}.biases")),
    ) {
        let &[s_rows, n_groups] = sc.shape.as_slice() else {
            return Err(ModelError::InvalidShape(format!(
                "expected 2D affine scales for {prefix}.scales, got {:?}",
                sc.shape
            )));
        };
        if s_rows != out_dim || bi.shape != sc.shape || n_groups == 0 {
            return Err(ModelError::InvalidShape(format!(
                "affine scales/biases shape mismatch for {prefix}: {:?} vs {:?}",
                sc.shape, bi.shape
            )));
        }
        if expected_in_dim == 0
            || !expected_in_dim.is_multiple_of(n_groups)
            || expected_in_dim / n_groups != 64
        {
            return Err(ModelError::UnsupportedFormat(format!(
                "affine linear {prefix} requires group_size=64 (in_dim={expected_in_dim}, n_groups={n_groups})"
            )));
        }
        let in_dim = expected_in_dim;
        let w_row_bytes = match w.dtype {
            M5DType::U32 => w_cols * 4,
            M5DType::U8 => w_cols,
            other => {
                return Err(ModelError::UnsupportedFormat(format!(
                    "unsupported affine weight dtype {other:?} for {weight_key}"
                )));
            }
        };
        let format = if w_row_bytes == in_dim {
            3u32
        } else if w_row_bytes * 2 == in_dim {
            4u32
        } else {
            return Err(ModelError::UnsupportedFormat(format!(
                "affine linear {prefix} unsupported row_bytes={w_row_bytes} for in_dim={in_dim}"
            )));
        };
        let sb_is_f16 = match sc.dtype {
            M5DType::Bf16 => false,
            M5DType::F16 => true,
            other => {
                return Err(ModelError::UnsupportedFormat(format!(
                    "unsupported affine scales dtype {other:?} for {prefix}.scales"
                )));
            }
        };
        return Ok(M5LinearDesc {
            w_shard: to_u32(w.shard_idx, "w_shard")?,
            w_offset: w.file_offset as u64,
            s_shard: to_u32(sc.shard_idx, "s_shard")?,
            s_offset: sc.file_offset as u64,
            b_shard: to_u32(bi.shard_idx, "b_shard")?,
            b_offset: bi.file_offset as u64,
            out_dim: to_u32(out_dim, "out_dim")?,
            in_dim: to_u32(in_dim, "in_dim")?,
            format,
            sb_is_f16,
        });
    }
    let in_dim = w_cols;
    let scale_key = format!("{prefix}.weight_scale");
    let qscale_key = format!("{prefix}.qscale_weight");

    let (s_shard, s_offset, format) = if matches!(w.dtype, M5DType::U8 | M5DType::F8E4M3) {
        let sc = shards.require(&scale_key)?;
        (
            to_u32(sc.shard_idx, "s_shard")?,
            sc.file_offset as u64,
            1u32,
        )
    } else if let Some(qs) = shards.get(&qscale_key) {
        (
            to_u32(qs.shard_idx, "s_shard")?,
            qs.file_offset as u64,
            2u32,
        )
    } else {
        (0u32, 0u64, 0u32)
    };

    Ok(M5LinearDesc {
        w_shard: to_u32(w.shard_idx, "w_shard")?,
        w_offset: w.file_offset as u64,
        s_shard,
        s_offset,
        b_shard: 0,
        b_offset: 0,
        out_dim: to_u32(out_dim, "out_dim")?,
        in_dim: to_u32(in_dim, "in_dim")?,
        format,
        sb_is_f16: false,
    })
}

type CollectedExperts = (u8, Vec<M5ExpertDesc>, Vec<M5FitqExpertDesc>);

fn collect_experts(
    shards: &Mistral5ShardSet,
    prefix: &str,
    num_experts: usize,
    oqh: Option<&OqhConfig>,
    latent_dim: usize,
    inter_dim: usize,
) -> Result<CollectedExperts, ModelError> {
    let probe_fitq = format!("{prefix}.experts.0.w1.tq_words");
    if shards.get(&probe_fitq).is_some() {
        let mut out = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let p1 = format!("{prefix}.experts.{e}.w1");
            let p2 = format!("{prefix}.experts.{e}.w2");
            let w1_w = shards.require(&format!("{p1}.tq_words"))?;
            let w1_r = shards.require(&format!("{p1}.tq_rscale"))?;
            let w1_i = shards.require(&format!("{p1}.tq_isign"))?;
            let w1_o = shards.require(&format!("{p1}.tq_osign"))?;
            let s1 = deduce_oqh_v2_spec(
                &p1,
                &w1_w.shape,
                &w1_r.shape,
                &w1_i.shape,
                &w1_o.shape,
                oqh.and_then(|o| o.resolve(&p1)),
            )?;
            if s1.out_features != inter_dim || s1.in_features != latent_dim {
                return Err(ModelError::InvalidShape(format!(
                    "{p1} FITQ shape ({}, {}) != ({inter_dim}, {latent_dim})",
                    s1.out_features, s1.in_features
                )));
            }
            let w2_w = shards.require(&format!("{p2}.tq_words"))?;
            let w2_r = shards.require(&format!("{p2}.tq_rscale"))?;
            let w2_i = shards.require(&format!("{p2}.tq_isign"))?;
            let w2_o = shards.require(&format!("{p2}.tq_osign"))?;
            let s2 = deduce_oqh_v2_spec(
                &p2,
                &w2_w.shape,
                &w2_r.shape,
                &w2_i.shape,
                &w2_o.shape,
                oqh.and_then(|o| o.resolve(&p2)),
            )?;
            if s2.out_features != latent_dim || s2.in_features != inter_dim {
                return Err(ModelError::InvalidShape(format!(
                    "{p2} FITQ shape ({}, {}) != ({latent_dim}, {inter_dim})",
                    s2.out_features, s2.in_features
                )));
            }
            out.push(M5FitqExpertDesc {
                w1_words_shard: to_u32(w1_w.shard_idx, "w1_words_shard")?,
                w1_words_off: w1_w.file_offset as u64,
                w1_rscale_shard: to_u32(w1_r.shard_idx, "w1_rscale_shard")?,
                w1_rscale_off: w1_r.file_offset as u64,
                w1_isign_shard: to_u32(w1_i.shard_idx, "w1_isign_shard")?,
                w1_isign_off: w1_i.file_offset as u64,
                w1_osign_shard: to_u32(w1_o.shard_idx, "w1_osign_shard")?,
                w1_osign_off: w1_o.file_offset as u64,
                w1_code: u8::try_from(s1.code.code_id()).unwrap_or(0),
                w1_rot_in: s1.rot_in,
                w2_words_shard: to_u32(w2_w.shard_idx, "w2_words_shard")?,
                w2_words_off: w2_w.file_offset as u64,
                w2_rscale_shard: to_u32(w2_r.shard_idx, "w2_rscale_shard")?,
                w2_rscale_off: w2_r.file_offset as u64,
                w2_isign_shard: to_u32(w2_i.shard_idx, "w2_isign_shard")?,
                w2_isign_off: w2_i.file_offset as u64,
                w2_osign_shard: to_u32(w2_o.shard_idx, "w2_osign_shard")?,
                w2_osign_off: w2_o.file_offset as u64,
                w2_code: u8::try_from(s2.code.code_id()).unwrap_or(0),
                w2_rot_in: s2.rot_in,
            });
        }
        return Ok((2u8, Vec::new(), out));
    }

    let probe_q3 = format!("{prefix}.experts.0.w1.qweight");
    let is_q3 = shards.get(&probe_q3).is_some();
    let mut out = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        if is_q3 {
            let w1 = shards.require(&format!("{prefix}.experts.{e}.w1.qweight"))?;
            let s1 = shards.require(&format!("{prefix}.experts.{e}.w1.scales"))?;
            let b1 = shards.require(&format!("{prefix}.experts.{e}.w1.biases"))?;
            let w2 = shards.require(&format!("{prefix}.experts.{e}.w2.qweight"))?;
            let s2 = shards.require(&format!("{prefix}.experts.{e}.w2.scales"))?;
            let b2 = shards.require(&format!("{prefix}.experts.{e}.w2.biases"))?;
            out.push(M5ExpertDesc {
                w1_shard: to_u32(w1.shard_idx, "w1_shard")?,
                w1_off: w1.file_offset as u64,
                s1_shard: to_u32(s1.shard_idx, "s1_shard")?,
                s1_off: s1.file_offset as u64,
                b1_shard: to_u32(b1.shard_idx, "b1_shard")?,
                b1_off: b1.file_offset as u64,
                w2_shard: to_u32(w2.shard_idx, "w2_shard")?,
                w2_off: w2.file_offset as u64,
                s2_shard: to_u32(s2.shard_idx, "s2_shard")?,
                s2_off: s2.file_offset as u64,
                b2_shard: to_u32(b2.shard_idx, "b2_shard")?,
                b2_off: b2.file_offset as u64,
            });
        } else {
            let w1 = shards.require(&format!("{prefix}.experts.{e}.w1.weight"))?;
            let s1 = shards.require(&format!("{prefix}.experts.{e}.w1.weight_scale"))?;
            let w2 = shards.require(&format!("{prefix}.experts.{e}.w2.weight"))?;
            let s2 = shards.require(&format!("{prefix}.experts.{e}.w2.weight_scale"))?;
            out.push(M5ExpertDesc {
                w1_shard: to_u32(w1.shard_idx, "w1_shard")?,
                w1_off: w1.file_offset as u64,
                s1_shard: to_u32(s1.shard_idx, "s1_shard")?,
                s1_off: s1.file_offset as u64,
                b1_shard: 0,
                b1_off: 0,
                w2_shard: to_u32(w2.shard_idx, "w2_shard")?,
                w2_off: w2.file_offset as u64,
                s2_shard: to_u32(s2.shard_idx, "s2_shard")?,
                s2_off: s2.file_offset as u64,
                b2_shard: 0,
                b2_off: 0,
            });
        }
    }
    Ok((u8::from(is_q3), out, Vec::new()))
}

/// Constructs a complete zero-copy [`M5EngineInitDesc`] for `oxil-metal`
/// (supporting both official consolidated Megatron/OXIL shards and MLX `mistral_large5` shards).
pub fn build_engine_init_desc(
    cfg: &Mistral5Config,
    shards: &Mistral5ShardSet,
    opts: Mistral5LoadOptions,
) -> Result<M5EngineInitDesc, ModelError> {
    validate_no_oqh_v1_keys(shards.tensors.keys().map(String::as_str))?;
    if super::builder_mlx::is_mlx_shard_layout(shards) {
        return super::builder_mlx::build_mlx_engine_init_desc(cfg, shards, opts);
    }
    let shard_paths: Vec<String> = shards
        .shard_paths
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();

    let (emb_prefix, tok_embed_loc) = if let Some(loc) = shards.get("tok_embeddings.weight") {
        ("tok_embeddings", loc)
    } else if let Some(loc) = shards.get("mm_embeddings.tok_embeddings.weight") {
        ("mm_embeddings.tok_embeddings", loc)
    } else {
        return Err(ModelError::MissingWeight(
            "tok_embeddings.weight".to_owned(),
        ));
    };
    let tok_embeddings = loc_to_ref(tok_embed_loc)?;
    let (tok_emb_scales, tok_emb_biases, tok_emb_bits, tok_emb_gs, tok_emb_sb_f16) =
        if let (Some(sc), Some(bi)) = (
            shards.get(&format!("{emb_prefix}.scales")),
            shards.get(&format!("{emb_prefix}.biases")),
        ) {
            let n_groups = sc.shape.get(1).copied().unwrap_or(0);
            let gs = if n_groups > 0 && cfg.dim.is_multiple_of(n_groups) {
                cfg.dim / n_groups
            } else {
                64
            };
            let w_row_bytes = match tok_embed_loc.dtype {
                M5DType::U32 => tok_embed_loc.shape.get(1).copied().unwrap_or(0) * 4,
                M5DType::U8 => tok_embed_loc.shape.get(1).copied().unwrap_or(0),
                _ => cfg.dim,
            };
            let bits = (w_row_bytes * 8) / cfg.dim.max(1);
            (
                loc_to_ref(sc)?,
                loc_to_ref(bi)?,
                to_u32(bits, "tok_emb_bits")?,
                to_u32(gs, "tok_emb_gs")?,
                sc.dtype == M5DType::F16,
            )
        } else {
            let bits = if tok_embed_loc.dtype == M5DType::F16 {
                16
            } else {
                0
            };
            (
                M5TensorRef::default(),
                M5TensorRef::default(),
                bits,
                64,
                false,
            )
        };
    let wide_readout_logit = tref(shards, "wide_residual_readout.read_logit")?;
    let final_norm = tref(shards, "norm.weight")?;
    let lm_head = linear_desc(shards, "output", cfg.dim)?;

    let mut blocks = Vec::with_capacity(cfg.blocks.len());
    for b in &cfg.blocks {
        let m = b.mixer_sublayer;
        let mp = format!("layers.{m}");
        let mut bd = M5BlockDesc {
            block_idx: to_u32(b.block_idx, "block_idx")?,
            is_dsa: b.mixer == Mistral5MixerKind::Dsa,
            ffn_kind: match b.ffn {
                Mistral5FfnKind::None => 0,
                Mistral5FfnKind::Dense => 1,
                Mistral5FfnKind::ShortcutMoE => 2,
            },
            use_sparse: b.use_sparse,
            has_indexer: b.has_indexer,
            attn_read_logit: tref(
                shards,
                &format!("{mp}.attention_connection.reader.read_logit"),
            )?,
            attn_write_logit: tref(
                shards,
                &format!("{mp}.attention_connection.writer.write_logit"),
            )?,
            attn_ret_logit: tref(
                shards,
                &format!("{mp}.attention_connection.writer.discount.retention_logit"),
            )?,
            attn_norm: tref(shards, &format!("{mp}.attention_norm.weight"))?,
            ..M5BlockDesc::default()
        };

        if bd.is_dsa {
            bd.dsa_wq = linear_desc(shards, &format!("{mp}.attention.wq"), cfg.dim)?;
            bd.dsa_wk = linear_desc(shards, &format!("{mp}.attention.wk"), cfg.dim)?;
            bd.dsa_wv = linear_desc(shards, &format!("{mp}.attention.wv"), cfg.dim)?;
            bd.dsa_wo = linear_desc(
                shards,
                &format!("{mp}.attention.wo"),
                cfg.n_heads * cfg.head_dim,
            )?;
            if b.has_indexer {
                bd.idx_q_ln_w = tref(
                    shards,
                    &format!("{mp}.attention.indexer.q_input_norm.weight"),
                )?;
                bd.idx_q_ln_b = tref(shards, &format!("{mp}.attention.indexer.q_input_norm.bias"))?;
                bd.idx_k_ln_w = tref(shards, &format!("{mp}.attention.indexer.k_norm.weight"))?;
                bd.idx_k_ln_b = tref(shards, &format!("{mp}.attention.indexer.k_norm.bias"))?;
                bd.idx_wq_b =
                    linear_desc(shards, &format!("{mp}.attention.indexer.wq_b"), cfg.dim)?;
                bd.idx_wk = linear_desc(shards, &format!("{mp}.attention.indexer.wk"), cfg.dim)?;
                bd.idx_w_proj = linear_desc(
                    shards,
                    &format!("{mp}.attention.indexer.weights_proj"),
                    cfg.dim,
                )?;
            }
        } else {
            bd.gdp_wq = linear_desc(shards, &format!("{mp}.attention.wq"), cfg.dim)?;
            bd.gdp_wk = linear_desc(shards, &format!("{mp}.attention.wk"), cfg.dim)?;
            bd.gdp_wv = linear_desc(shards, &format!("{mp}.attention.wv"), cfg.dim)?;
            bd.gdp_wo_gate = linear_desc(shards, &format!("{mp}.attention.wo_gate"), cfg.dim)?;
            bd.gdp_w_decay = linear_desc(shards, &format!("{mp}.attention.w_decay"), cfg.dim)?;
            bd.gdp_w_beta = linear_desc(shards, &format!("{mp}.attention.w_beta"), cfg.dim)?;
            bd.gdp_wo = linear_desc(
                shards,
                &format!("{mp}.attention.wo"),
                bd.gdp_wo_gate.out_dim as usize,
            )?;
            bd.gdp_q_conv = tref(shards, &format!("{mp}.attention.q_conv1d.weight"))?;
            bd.gdp_k_conv = tref(shards, &format!("{mp}.attention.k_conv1d.weight"))?;
            bd.gdp_v_conv = tref(shards, &format!("{mp}.attention.v_conv1d.weight"))?;
            bd.gdp_a_log = tref(shards, &format!("{mp}.attention.decay.A_log"))?;
            bd.gdp_dt_bias = tref(shards, &format!("{mp}.attention.decay.dt_bias"))?;
            bd.gdp_o_norm = tref(shards, &format!("{mp}.attention.o_norm.weight"))?;
        }

        match b.ffn {
            Mistral5FfnKind::None => {}
            Mistral5FfnKind::Dense => {
                let f = b.dense_ffn_sublayer.ok_or_else(|| {
                    ModelError::InvalidShape(format!(
                        "block {} dense FFN missing sublayer",
                        b.block_idx
                    ))
                })?;
                let fp = format!("layers.{f}");
                bd.ffn_read_logit =
                    tref(shards, &format!("{fp}.ffn_connection.reader.read_logit"))?;
                bd.ffn_write_logit =
                    tref(shards, &format!("{fp}.ffn_connection.writer.write_logit"))?;
                bd.ffn_ret_logit = tref(
                    shards,
                    &format!("{fp}.ffn_connection.writer.discount.retention_logit"),
                )?;
                bd.ffn_norm = tref(shards, &format!("{fp}.ffn_norm.weight"))?;
                bd.dense_w1 = linear_desc(shards, &format!("{fp}.ffn.ffn.w1"), cfg.dim)?;
                bd.dense_w2 = linear_desc(
                    shards,
                    &format!("{fp}.ffn.ffn.w2"),
                    bd.dense_w1.out_dim as usize,
                )?;
            }
            Mistral5FfnKind::ShortcutMoE => {
                bd.ffn_read_logit =
                    tref(shards, &format!("{mp}.ffn_connection.reader.read_logit"))?;
                bd.ffn_write_logit =
                    tref(shards, &format!("{mp}.ffn_connection.writer.write_logit"))?;
                bd.ffn_ret_logit = tref(
                    shards,
                    &format!("{mp}.ffn_connection.writer.discount.retention_logit"),
                )?;
                bd.ffn_norm = tref(shards, &format!("{mp}.ffn_norm.weight"))?;
                bd.shortcut_read_logit =
                    tref(shards, &format!("{mp}.shortcut_moe_reader.read_logit"))?;
                bd.shortcut_norm = tref(shards, &format!("{mp}.shortcut_moe_pre_norm.weight"))?;
                bd.moe_gate = linear_desc(shards, &format!("{mp}.gate"), cfg.dim)?;
                bd.moe_router_bias = tref(shards, &format!("{mp}.router_biases"))?;
                bd.moe_down =
                    linear_desc(shards, &format!("{mp}.routed_expert_down_proj"), cfg.dim)?;
                bd.moe_up = linear_desc(
                    shards,
                    &format!("{mp}.routed_expert_up_proj"),
                    cfg.moe_latent_dim,
                )?;
                bd.moe_latent_norm = tref(shards, &format!("{mp}.routed_expert_norm.weight"))?;
                bd.shared_w1 = linear_desc(shards, &format!("{mp}.shared_experts.w1"), cfg.dim)?;
                bd.shared_w2 = linear_desc(
                    shards,
                    &format!("{mp}.shared_experts.w2"),
                    bd.shared_w1.out_dim as usize,
                )?;
                let (expert_format, experts, fitq_experts) = collect_experts(
                    shards,
                    &mp,
                    cfg.moe_num_experts,
                    cfg.oqh.as_ref(),
                    cfg.moe_latent_dim,
                    cfg.moe_expert_hidden_dim,
                )?;
                bd.expert_format = expert_format;
                bd.experts = experts;
                bd.fitq_experts = fitq_experts;
            }
        }
        blocks.push(bd);
    }

    let mtp = if opts.enable_mtp && cfg.mtp_depth > 0 && shards.get("mtp_linear.weight").is_some() {
        let p = "mtp_layers.0";
        let (expert_format, experts, fitq_experts) = collect_experts(
            shards,
            p,
            cfg.moe_num_experts,
            cfg.oqh.as_ref(),
            cfg.moe_latent_dim,
            cfg.moe_expert_hidden_dim,
        )?;
        let mtp_sh_w1 = linear_desc(shards, &format!("{p}.shared_experts.w1"), cfg.dim)?;
        let mtp_sh_w2 = linear_desc(
            shards,
            &format!("{p}.shared_experts.w2"),
            mtp_sh_w1.out_dim as usize,
        )?;
        M5MtpDesc {
            enabled: true,
            depth: to_u32(cfg.mtp_depth, "mtp_depth")?,
            is_moe: cfg.mtp_is_moe,
            shortcut_moe: cfg.mtp_shortcut_moe,
            norm_e: tref(shards, "mtp_norm_e.weight")?,
            norm_h: tref(shards, "mtp_norm_h.weight")?,
            final_norm: tref(shards, "mtp_norm.weight")?,
            input_proj: linear_desc(shards, "mtp_linear", cfg.dim * 2)?,
            attn_norm: tref(shards, &format!("{p}.attention_norm.weight"))?,
            ffn_norm: tref(shards, &format!("{p}.ffn_norm.weight"))?,
            dsa_wq: linear_desc(shards, &format!("{p}.attention.wq"), cfg.dim)?,
            dsa_wk: linear_desc(shards, &format!("{p}.attention.wk"), cfg.dim)?,
            dsa_wv: linear_desc(shards, &format!("{p}.attention.wv"), cfg.dim)?,
            dsa_wo: linear_desc(
                shards,
                &format!("{p}.attention.wo"),
                cfg.n_heads * cfg.head_dim,
            )?,
            idx_q_ln_w: tref(
                shards,
                &format!("{p}.attention.indexer.q_input_norm.weight"),
            )?,
            idx_q_ln_b: tref(shards, &format!("{p}.attention.indexer.q_input_norm.bias"))?,
            idx_k_ln_w: tref(shards, &format!("{p}.attention.indexer.k_norm.weight"))?,
            idx_k_ln_b: tref(shards, &format!("{p}.attention.indexer.k_norm.bias"))?,
            idx_wq_b: linear_desc(shards, &format!("{p}.attention.indexer.wq_b"), cfg.dim)?,
            idx_wk: linear_desc(shards, &format!("{p}.attention.indexer.wk"), cfg.dim)?,
            idx_w_proj: linear_desc(
                shards,
                &format!("{p}.attention.indexer.weights_proj"),
                cfg.dim,
            )?,
            shortcut_norm: tref(shards, &format!("{p}.shortcut_moe_pre_norm.weight"))?,
            moe_gate: linear_desc(shards, &format!("{p}.gate"), cfg.dim)?,
            moe_router_bias: tref(shards, &format!("{p}.router_biases"))?,
            moe_down: linear_desc(shards, &format!("{p}.routed_expert_down_proj"), cfg.dim)?,
            moe_up: linear_desc(
                shards,
                &format!("{p}.routed_expert_up_proj"),
                cfg.moe_latent_dim,
            )?,
            moe_latent_norm: tref(shards, &format!("{p}.routed_expert_norm.weight"))?,
            shared_w1: mtp_sh_w1,
            shared_w2: mtp_sh_w2,
            expert_format,
            expert_meta: 0,
            experts,
            fitq_experts,
        }
    } else {
        M5MtpDesc::default()
    };

    Ok(M5EngineInitDesc {
        shard_paths,
        dim: to_u32(cfg.dim, "dim")?,
        hidden_dim: to_u32(cfg.hidden_dim, "hidden_dim")?,
        vocab_size: to_u32(cfg.vocab_size, "vocab_size")?,
        n_heads: to_u32(cfg.n_heads, "n_heads")?,
        head_dim: to_u32(cfg.head_dim, "head_dim")?,
        num_residuals: to_u32(cfg.num_residuals, "num_residuals")?,
        gdp_heads: to_u32(cfg.gdp_n_qk_heads, "gdp_heads")?,
        gdp_num_householder: to_u32(cfg.gdp_num_householder, "gdp_num_householder")?,
        dsa_topk: {
            let env_topk = std::env::var("OXIL_M5_DSA_TOPK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .map(|v| v.clamp(256, 16_384));
            to_u32(env_topk.unwrap_or(cfg.dsa_topk), "dsa_topk")?
        },
        dsa_idx_heads: to_u32(cfg.dsa_n_heads, "dsa_idx_heads")?,
        dsa_idx_dim: to_u32(cfg.dsa_head_dim, "dsa_idx_dim")?,
        moe_num_experts: to_u32(cfg.moe_num_experts, "moe_num_experts")?,
        moe_top_k: to_u32(cfg.moe_top_k, "moe_top_k")?,
        moe_latent_dim: to_u32(cfg.moe_latent_dim, "moe_latent_dim")?,
        moe_inter_dim: to_u32(cfg.moe_expert_hidden_dim, "moe_inter_dim")?,
        kv_mode: match opts.kv_mode {
            Mistral5KvMode::Fp8 => 0,
            Mistral5KvMode::Tq4 => 1,
        },
        has_gdp_lower_bound: cfg.gdp_decay_lower_bound.is_some(),
        gdp_lower_bound: cfg.gdp_decay_lower_bound.unwrap_or(-20.0),
        moe_bias_on_score: cfg.moe_bias_on_score,
        quantize_trunk_fp8: opts.quantize_trunk_fp8,
        norm_eps: cfg.norm_eps,
        dsa_ln_eps: cfg.dsa_norm_eps,
        relu2_clamp: cfg.relu2_clamp_scale,
        wide_max_forget: cfg.wide_residual_max_forget,
        moe_routed_scale: cfg.moe_routed_scale,
        tok_embeddings,
        tok_emb_scales,
        tok_emb_biases,
        tok_emb_bits,
        tok_emb_gs,
        tok_emb_sb_f16,
        wide_readout_logit,
        final_norm,
        lm_head,
        blocks,
        mtp,
    })
}
