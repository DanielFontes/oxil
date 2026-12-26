//! Zero-copy `M5EngineInitDesc` builder for GGUF v3 `NemoChonk` (GSQ-RCO / mixed-quant)
//! checkpoints, with automatic companion `mtp-*.gguf` discovery.

use std::path::Path;

use oxil_metal::mistral5::{
    M5BlockDesc, M5EngineInitDesc, M5ExpertDesc, M5LinearDesc, M5MtpDesc, M5TensorRef,
};

use crate::ModelError;
use crate::gguf::{GgmlType, GgufCatalog, GgufTensorLoc, discover_companion_mtp};

use super::config::{Mistral5Config, Mistral5FfnKind, Mistral5MixerKind};
use super::{Mistral5KvMode, Mistral5LoadOptions};

/// `M5LinearDesc.format` high bit identifying native GGML tensors (`0x200 | ggml_type`).
pub const GGML_LINEAR_FLAG: u32 = 0x200;
/// `M5BlockDesc.expert_format` identifying stacked 3D GGML experts (`expert_meta = w1 | w2 << 16`).
pub const EXPERT_GGML: u8 = 4;
/// `M5TensorRef.dtype` instructing `m5_resolve_buf_ref` to keep raw FP32 bytes (no BF16 downcast)
/// for pre-activated `hc_*` Hyper-Connection 1D vectors and `-exp(A_log)` `ssm_a` vectors.
pub const DTYPE_F32_RAW: u32 = 6;
/// `M5TensorRef.dtype` for raw FP32 2D `[N, N]` square matrices (`hc_*_mix.weight`).
pub const DTYPE_F32_MAT_RAW: u32 = 7;
/// `M5TensorRef.dtype` for F16 1D vectors upcast to FP32 at load time.
pub const DTYPE_F16_TO_F32_RAW: u32 = 8;
/// `M5TensorRef.dtype` for F16 2D `[N, N]` square matrices (`hc_*_mix.weight`) upcast to FP32.
pub const DTYPE_F16_MAT_TO_F32_RAW: u32 = 9;
/// `M5TensorRef.dtype` for BF16 1D vectors upcast to FP32 at load time.
pub const DTYPE_BF16_TO_F32_RAW: u32 = 10;
/// `M5TensorRef.dtype` for BF16 2D `[N, N]` square matrices upcast to FP32.
pub const DTYPE_BF16_MAT_TO_F32_RAW: u32 = 11;
/// Sentinel `wide_max_forget` signaling pre-activated `F32` `hc_*` + `ssm_a` to `oxil-metal`.
pub const WIDE_PREACTIVATED_SENTINEL: f32 = -1.0;

fn to_u32(val: usize, label: &str) -> Result<u32, ModelError> {
    u32::try_from(val).map_err(|_| {
        ModelError::InvalidShape(format!("Mistral 5 GGUF {label} overflows u32: {val}"))
    })
}

fn scalar_dtype_code(ty: GgmlType, keep_f32_raw: bool) -> Result<u32, ModelError> {
    match ty {
        GgmlType::Bf16 => Ok(0),
        GgmlType::F16 => Ok(1),
        GgmlType::F32 => Ok(if keep_f32_raw { DTYPE_F32_RAW } else { 2 }),
        other => Err(ModelError::UnsupportedFormat(format!(
            "expected F32/F16/BF16 for scalar/norm tensor, got {}",
            other.name()
        ))),
    }
}

fn loc_to_ref(
    loc: &GgufTensorLoc,
    shard_offset: usize,
    extra_bytes: u64,
    keep_f32_raw: bool,
) -> Result<M5TensorRef, ModelError> {
    Ok(M5TensorRef {
        shard_idx: to_u32(loc.shard_idx + shard_offset, "shard_idx")?,
        byte_offset: loc.info.file_offset as u64 + extra_bytes,
        dtype: scalar_dtype_code(loc.info.ggml_type, keep_f32_raw)?,
    })
}

fn tref(cat: &GgufCatalog, shard_offset: usize, name: &str) -> Result<M5TensorRef, ModelError> {
    loc_to_ref(cat.require(name)?, shard_offset, 0, false)
}

fn tref_f32_raw(
    cat: &GgufCatalog,
    shard_offset: usize,
    name: &str,
) -> Result<M5TensorRef, ModelError> {
    let loc = cat.require(name)?;
    let dtype = match loc.info.ggml_type {
        GgmlType::F32 => DTYPE_F32_RAW,
        GgmlType::F16 => DTYPE_F16_TO_F32_RAW,
        GgmlType::Bf16 => DTYPE_BF16_TO_F32_RAW,
        other => {
            return Err(ModelError::UnsupportedFormat(format!(
                "GGUF tensor `{name}` expected F32/F16/BF16, got {}",
                other.name()
            )));
        }
    };
    Ok(M5TensorRef {
        shard_idx: to_u32(loc.shard_idx + shard_offset, "shard_idx")?,
        byte_offset: loc.info.file_offset as u64,
        dtype,
    })
}

fn tref_f32_mat_raw(
    cat: &GgufCatalog,
    shard_offset: usize,
    name: &str,
) -> Result<M5TensorRef, ModelError> {
    let mut r = tref_f32_raw(cat, shard_offset, name)?;
    r.dtype = match r.dtype {
        DTYPE_F32_RAW => DTYPE_F32_MAT_RAW,
        DTYPE_F16_TO_F32_RAW => DTYPE_F16_MAT_TO_F32_RAW,
        _ => DTYPE_BF16_MAT_TO_F32_RAW,
    };
    Ok(r)
}

fn gguf_linear(
    cat: &GgufCatalog,
    shard_offset: usize,
    name: &str,
    expected_in_dim: usize,
) -> Result<M5LinearDesc, ModelError> {
    let loc = cat.require(name)?;
    let shape = loc.info.row_major_shape();
    let &[out_dim, in_dim] = shape.as_slice() else {
        return Err(ModelError::InvalidShape(format!(
            "expected 2D GGUF linear weight `{name}`, got shape {shape:?}"
        )));
    };
    if expected_in_dim != 0 && in_dim != expected_in_dim {
        return Err(ModelError::InvalidShape(format!(
            "GGUF linear `{name}` in_dim={in_dim} != expected {expected_in_dim}"
        )));
    }
    let ty = loc.info.ggml_type;
    if !ty.is_oxil_supported() {
        return Err(ModelError::UnsupportedFormat(format!(
            "GGUF linear `{name}` uses unsupported type {}",
            ty.name()
        )));
    }
    // Pure BF16 uses native format = 0 (Metal 4 NAX / MMA fast path); all other GGML types use
    // native zero-copy GGML dispatch (`0x200 | ggml_type`).
    let format = if ty == GgmlType::Bf16 {
        0u32
    } else {
        GGML_LINEAR_FLAG | ty.as_u32()
    };
    Ok(M5LinearDesc {
        w_shard: to_u32(loc.shard_idx + shard_offset, "w_shard")?,
        w_offset: loc.info.file_offset as u64,
        s_shard: 0,
        s_offset: 0,
        b_shard: 0,
        b_offset: 0,
        out_dim: to_u32(out_dim, "out_dim")?,
        in_dim: to_u32(in_dim, "in_dim")?,
        format,
        sb_is_f16: false,
    })
}

/// Maps stacked 3D GGML experts (`[E, inter, lat]` + `[E, lat, inter]`) to zero-copy per-expert
/// byte offsets with independent `(w1_type, w2_type)` encoded in `expert_meta`.
fn collect_gguf_experts(
    cat: &GgufCatalog,
    shard_offset: usize,
    w1_name: &str,
    w2_name: &str,
    num_experts: usize,
    latent_dim: usize,
    inter_dim: usize,
) -> Result<(u8, u32, Vec<M5ExpertDesc>), ModelError> {
    let w1 = cat.require(w1_name)?;
    let w2 = cat.require(w2_name)?;
    let s1 = w1.info.row_major_shape();
    let s2 = w2.info.row_major_shape();
    if s1.as_slice() != [num_experts, inter_dim, latent_dim] {
        return Err(ModelError::InvalidShape(format!(
            "GGUF `{w1_name}` shape {s1:?} != [{num_experts}, {inter_dim}, {latent_dim}]"
        )));
    }
    if s2.as_slice() != [num_experts, latent_dim, inter_dim] {
        return Err(ModelError::InvalidShape(format!(
            "GGUF `{w2_name}` shape {s2:?} != [{num_experts}, {latent_dim}, {inter_dim}]"
        )));
    }
    let t1 = w1.info.ggml_type;
    let t2 = w2.info.ggml_type;
    if !t1.is_oxil_supported() || !t2.is_oxil_supported() {
        return Err(ModelError::UnsupportedFormat(format!(
            "unsupported GGML expert type ({}, {}) at `{w1_name}` / `{w2_name}`",
            t1.name(),
            t2.name()
        )));
    }
    let w1_expert_bytes = u64::try_from(inter_dim * t1.row_bytes(latent_dim)?)
        .map_err(|_| ModelError::InvalidShape("w1 expert stride overflows u64".into()))?;
    let w2_expert_bytes = u64::try_from(latent_dim * t2.row_bytes(inter_dim)?)
        .map_err(|_| ModelError::InvalidShape("w2 expert stride overflows u64".into()))?;

    let w1_shard = to_u32(w1.shard_idx + shard_offset, "w1_shard")?;
    let w2_shard = to_u32(w2.shard_idx + shard_offset, "w2_shard")?;
    let mut out = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let eu = u64::try_from(e).unwrap_or(0);
        out.push(M5ExpertDesc {
            w1_shard,
            w1_off: w1.info.file_offset as u64 + eu * w1_expert_bytes,
            s1_shard: 0,
            s1_off: 0,
            b1_shard: 0,
            b1_off: 0,
            w2_shard,
            w2_off: w2.info.file_offset as u64 + eu * w2_expert_bytes,
            s2_shard: 0,
            s2_off: 0,
            b2_shard: 0,
            b2_off: 0,
        });
    }
    let meta = t1.as_u32() | (t2.as_u32() << 16);
    Ok((EXPERT_GGML, meta, out))
}

/// Builds a complete zero-copy [`M5EngineInitDesc`] directly from a GGUF v3 `NemoChonk` catalog,
/// auditing 100% of tensor types upfront (`< 5 ms` fail-fast) and auto-attaching companion `mtp-*.gguf`.
pub fn build_gguf_engine_init_desc(
    cfg: &Mistral5Config,
    catalog: &GgufCatalog,
    source_path: &Path,
    opts: Mistral5LoadOptions,
) -> Result<M5EngineInitDesc, ModelError> {
    catalog.audit().ensure_supported()?;

    let mut shard_paths: Vec<String> = catalog
        .shards
        .iter()
        .map(|s| s.path.to_string_lossy().into_owned())
        .collect();

    let emb_loc = catalog.require("token_embd.weight")?;
    let tok_emb_bits = match emb_loc.info.ggml_type {
        GgmlType::Bf16 => 0u32,
        GgmlType::F16 => 16u32,
        other if other.is_oxil_supported() => GGML_LINEAR_FLAG | other.as_u32(),
        other => {
            return Err(ModelError::UnsupportedFormat(format!(
                "unsupported GGUF token_embd.weight type {}",
                other.name()
            )));
        }
    };
    let tok_embeddings = M5TensorRef {
        shard_idx: to_u32(emb_loc.shard_idx, "tok_emb_shard")?,
        byte_offset: emb_loc.info.file_offset as u64,
        dtype: if emb_loc.info.ggml_type == GgmlType::Bf16 {
            0
        } else {
            3
        },
    };

    let wide_readout_logit = tref_f32_raw(catalog, 0, "hc_head_read.weight")?;
    let final_norm = tref(catalog, 0, "output_norm.weight")?;
    let lm_head = gguf_linear(catalog, 0, "output.weight", cfg.dim)?;

    let mut blocks = Vec::with_capacity(cfg.blocks.len());
    for b in &cfg.blocks {
        let i = b.block_idx;
        let p = format!("blk.{i}");
        let mut bd = M5BlockDesc {
            block_idx: to_u32(i, "block_idx")?,
            is_dsa: b.mixer == Mistral5MixerKind::Dsa,
            ffn_kind: match b.ffn {
                Mistral5FfnKind::None => 0,
                Mistral5FfnKind::Dense => 1,
                Mistral5FfnKind::ShortcutMoE => 2,
            },
            use_sparse: b.use_sparse,
            has_indexer: b.has_indexer,
            attn_read_logit: tref_f32_raw(catalog, 0, &format!("{p}.hc_attn_read.weight"))?,
            attn_write_logit: tref_f32_raw(catalog, 0, &format!("{p}.hc_attn_write.weight"))?,
            attn_ret_logit: tref_f32_mat_raw(catalog, 0, &format!("{p}.hc_attn_mix.weight"))?,
            attn_norm: tref(catalog, 0, &format!("{p}.attn_norm.weight"))?,
            ..M5BlockDesc::default()
        };

        if bd.is_dsa {
            bd.dsa_wq = gguf_linear(catalog, 0, &format!("{p}.attn_q.weight"), cfg.dim)?;
            bd.dsa_wk = gguf_linear(catalog, 0, &format!("{p}.attn_k.weight"), cfg.dim)?;
            bd.dsa_wv = gguf_linear(catalog, 0, &format!("{p}.attn_v.weight"), cfg.dim)?;
            bd.dsa_wo = gguf_linear(
                catalog,
                0,
                &format!("{p}.attn_output.weight"),
                cfg.n_heads * cfg.head_dim,
            )?;
            if b.has_indexer {
                bd.idx_q_ln_w = tref(catalog, 0, &format!("{p}.indexer.q_norm.weight"))?;
                bd.idx_q_ln_b = tref(catalog, 0, &format!("{p}.indexer.q_norm.bias"))?;
                bd.idx_k_ln_w = tref(catalog, 0, &format!("{p}.indexer.k_norm.weight"))?;
                bd.idx_k_ln_b = tref(catalog, 0, &format!("{p}.indexer.k_norm.bias"))?;
                bd.idx_wq_b =
                    gguf_linear(catalog, 0, &format!("{p}.indexer.attn_q_b.weight"), cfg.dim)?;
                bd.idx_wk =
                    gguf_linear(catalog, 0, &format!("{p}.indexer.attn_k.weight"), cfg.dim)?;
                bd.idx_w_proj =
                    gguf_linear(catalog, 0, &format!("{p}.indexer.proj.weight"), cfg.dim)?;
            }
        } else {
            bd.gdp_wq = gguf_linear(catalog, 0, &format!("{p}.attn_q.weight"), cfg.dim)?;
            bd.gdp_wk = gguf_linear(catalog, 0, &format!("{p}.attn_k.weight"), cfg.dim)?;
            bd.gdp_wv = gguf_linear(catalog, 0, &format!("{p}.attn_v.weight"), cfg.dim)?;
            bd.gdp_wo_gate = gguf_linear(catalog, 0, &format!("{p}.attn_gate.weight"), cfg.dim)?;
            bd.gdp_w_decay = gguf_linear(catalog, 0, &format!("{p}.ssm_alpha.weight"), cfg.dim)?;
            bd.gdp_w_beta = gguf_linear(catalog, 0, &format!("{p}.ssm_beta.weight"), cfg.dim)?;
            bd.gdp_wo = gguf_linear(
                catalog,
                0,
                &format!("{p}.attn_output.weight"),
                bd.gdp_wo_gate.out_dim as usize,
            )?;
            // Fused `ssm_conv1d.weight` has row-major shape `[q+k+v = 16896, kernel = 4]` F32.
            let conv = catalog.require(&format!("{p}.ssm_conv1d.weight"))?;
            let elem_bytes: u64 = match conv.info.ggml_type {
                GgmlType::F32 => 4,
                GgmlType::F16 | GgmlType::Bf16 => 2,
                other => {
                    return Err(ModelError::UnsupportedFormat(format!(
                        "unsupported ssm_conv1d type {}",
                        other.name()
                    )));
                }
            };
            let q_ch = (cfg.gdp_n_qk_heads * cfg.gdp_qk_head_dim) as u64;
            let k_ch = (cfg.gdp_n_qk_heads * cfg.gdp_num_householder * cfg.gdp_qk_head_dim) as u64;
            let stride = (cfg.gdp_conv_kernel as u64) * elem_bytes;
            bd.gdp_q_conv = loc_to_ref(conv, 0, 0, false)?;
            bd.gdp_k_conv = loc_to_ref(conv, 0, q_ch * stride, false)?;
            bd.gdp_v_conv = loc_to_ref(conv, 0, (q_ch + k_ch) * stride, false)?;
            bd.gdp_a_log = tref_f32_raw(catalog, 0, &format!("{p}.ssm_a.weight"))?;
            bd.gdp_dt_bias = tref(catalog, 0, &format!("{p}.ssm_dt.bias"))?;
            bd.gdp_o_norm = tref(catalog, 0, &format!("{p}.ssm_norm.weight"))?;
        }

        match b.ffn {
            Mistral5FfnKind::None => {}
            Mistral5FfnKind::Dense => {
                bd.ffn_read_logit = tref_f32_raw(catalog, 0, &format!("{p}.hc_ffn_read.weight"))?;
                bd.ffn_write_logit = tref_f32_raw(catalog, 0, &format!("{p}.hc_ffn_write.weight"))?;
                bd.ffn_ret_logit = tref_f32_mat_raw(catalog, 0, &format!("{p}.hc_ffn_mix.weight"))?;
                bd.ffn_norm = tref(catalog, 0, &format!("{p}.ffn_norm.weight"))?;
                bd.dense_w1 = gguf_linear(catalog, 0, &format!("{p}.ffn_up.weight"), cfg.dim)?;
                bd.dense_w2 = gguf_linear(
                    catalog,
                    0,
                    &format!("{p}.ffn_down.weight"),
                    bd.dense_w1.out_dim as usize,
                )?;
            }
            Mistral5FfnKind::ShortcutMoE => {
                bd.ffn_read_logit = tref_f32_raw(catalog, 0, &format!("{p}.hc_ffn_read.weight"))?;
                bd.ffn_write_logit = tref_f32_raw(catalog, 0, &format!("{p}.hc_ffn_write.weight"))?;
                bd.ffn_ret_logit = tref_f32_mat_raw(catalog, 0, &format!("{p}.hc_ffn_mix.weight"))?;
                bd.ffn_norm = tref(catalog, 0, &format!("{p}.ffn_norm.weight"))?;
                bd.shortcut_read_logit =
                    tref_f32_raw(catalog, 0, &format!("{p}.hc_moe_read.weight"))?;
                bd.shortcut_norm = tref(catalog, 0, &format!("{p}.ffn_pre_exp_norm.weight"))?;
                bd.moe_gate =
                    gguf_linear(catalog, 0, &format!("{p}.ffn_gate_inp.weight"), cfg.dim)?;
                bd.moe_router_bias = tref(catalog, 0, &format!("{p}.exp_probs_b.bias"))?;
                bd.moe_down =
                    gguf_linear(catalog, 0, &format!("{p}.ffn_latent_down.weight"), cfg.dim)?;
                bd.moe_up = gguf_linear(
                    catalog,
                    0,
                    &format!("{p}.ffn_latent_up.weight"),
                    cfg.moe_latent_dim,
                )?;
                bd.moe_latent_norm = tref(catalog, 0, &format!("{p}.ffn_routed_norm.weight"))?;
                bd.shared_w1 =
                    gguf_linear(catalog, 0, &format!("{p}.ffn_up_shexp.weight"), cfg.dim)?;
                bd.shared_w2 = gguf_linear(
                    catalog,
                    0,
                    &format!("{p}.ffn_down_shexp.weight"),
                    bd.shared_w1.out_dim as usize,
                )?;
                let (efmt, emeta, experts) = collect_gguf_experts(
                    catalog,
                    0,
                    &format!("{p}.ffn_up_exps.weight"),
                    &format!("{p}.ffn_down_exps.weight"),
                    cfg.moe_num_experts,
                    cfg.moe_latent_dim,
                    cfg.moe_expert_hidden_dim,
                )?;
                bd.expert_format = efmt;
                bd.expert_meta = emeta;
                bd.experts = experts;
            }
        }
        blocks.push(bd);
    }

    let mtp = build_companion_mtp(cfg, catalog, source_path, opts.enable_mtp, &mut shard_paths)?;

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
        quantize_trunk_fp8: false,
        norm_eps: cfg.norm_eps,
        dsa_ln_eps: cfg.dsa_norm_eps,
        relu2_clamp: cfg.relu2_clamp_scale,
        wide_max_forget: WIDE_PREACTIVATED_SENTINEL,
        moe_routed_scale: cfg.moe_routed_scale,
        tok_embeddings,
        tok_emb_scales: M5TensorRef::default(),
        tok_emb_biases: M5TensorRef::default(),
        tok_emb_bits,
        tok_emb_gs: 64,
        tok_emb_sb_f16: false,
        wide_readout_logit,
        final_norm,
        lm_head,
        blocks,
        mtp,
    })
}

fn build_companion_mtp(
    cfg: &Mistral5Config,
    trunk_cat: &GgufCatalog,
    source_path: &Path,
    enable_mtp: bool,
    shard_paths: &mut Vec<String>,
) -> Result<M5MtpDesc, ModelError> {
    if !enable_mtp {
        return Ok(M5MtpDesc::default());
    }
    let mtp_idx = cfg.blocks.len();
    let p = format!("blk.{mtp_idx}");
    let eh_key = format!("{p}.nextn.eh_proj.weight");

    // Check embedded MTP layer inside trunk first, otherwise auto-discover sibling `mtp-*.gguf`.
    let owned_mtp_cat;
    let (cat, shard_off) = if trunk_cat.get(&eh_key).is_some() {
        (trunk_cat, 0usize)
    } else if let Some(mtp_path) = discover_companion_mtp(source_path) {
        let mc = GgufCatalog::open(&mtp_path)?;
        mc.audit().ensure_supported()?;
        if mc.get(&eh_key).is_none() {
            return Ok(M5MtpDesc::default());
        }
        let off = shard_paths.len();
        for sh in &mc.shards {
            shard_paths.push(sh.path.to_string_lossy().into_owned());
        }
        owned_mtp_cat = mc;
        (&owned_mtp_cat, off)
    } else {
        return Ok(M5MtpDesc::default());
    };

    let shared_w1 = gguf_linear(cat, shard_off, &format!("{p}.ffn_up_shexp.weight"), cfg.dim)?;
    let shared_w2 = gguf_linear(
        cat,
        shard_off,
        &format!("{p}.ffn_down_shexp.weight"),
        shared_w1.out_dim as usize,
    )?;
    let (efmt, emeta, experts) = collect_gguf_experts(
        cat,
        shard_off,
        &format!("{p}.ffn_up_exps.weight"),
        &format!("{p}.ffn_down_exps.weight"),
        cfg.moe_num_experts,
        cfg.moe_latent_dim,
        cfg.moe_expert_hidden_dim,
    )?;

    let shortcut_norm = if cat.get(&format!("{p}.ffn_pre_exp_norm.weight")).is_some() {
        tref(cat, shard_off, &format!("{p}.ffn_pre_exp_norm.weight"))?
    } else {
        tref(cat, shard_off, &format!("{p}.ffn_norm.weight"))?
    };

    Ok(M5MtpDesc {
        enabled: true,
        depth: to_u32(cfg.mtp_depth.max(3), "mtp_depth")?,
        is_moe: true,
        shortcut_moe: cat.get(&format!("{p}.ffn_pre_exp_norm.weight")).is_some(),
        norm_e: tref(cat, shard_off, &format!("{p}.nextn.enorm.weight"))?,
        norm_h: tref(cat, shard_off, &format!("{p}.nextn.hnorm.weight"))?,
        final_norm: tref(
            cat,
            shard_off,
            &format!("{p}.nextn.shared_head_norm.weight"),
        )?,
        input_proj: gguf_linear(cat, shard_off, &eh_key, cfg.dim * 2)?,
        attn_norm: tref(cat, shard_off, &format!("{p}.attn_norm.weight"))?,
        ffn_norm: tref(cat, shard_off, &format!("{p}.ffn_norm.weight"))?,
        dsa_wq: gguf_linear(cat, shard_off, &format!("{p}.attn_q.weight"), cfg.dim)?,
        dsa_wk: gguf_linear(cat, shard_off, &format!("{p}.attn_k.weight"), cfg.dim)?,
        dsa_wv: gguf_linear(cat, shard_off, &format!("{p}.attn_v.weight"), cfg.dim)?,
        dsa_wo: gguf_linear(
            cat,
            shard_off,
            &format!("{p}.attn_output.weight"),
            cfg.n_heads * cfg.head_dim,
        )?,
        idx_q_ln_w: tref(cat, shard_off, &format!("{p}.indexer.q_norm.weight"))?,
        idx_q_ln_b: tref(cat, shard_off, &format!("{p}.indexer.q_norm.bias"))?,
        idx_k_ln_w: tref(cat, shard_off, &format!("{p}.indexer.k_norm.weight"))?,
        idx_k_ln_b: tref(cat, shard_off, &format!("{p}.indexer.k_norm.bias"))?,
        idx_wq_b: gguf_linear(
            cat,
            shard_off,
            &format!("{p}.indexer.attn_q_b.weight"),
            cfg.dim,
        )?,
        idx_wk: gguf_linear(
            cat,
            shard_off,
            &format!("{p}.indexer.attn_k.weight"),
            cfg.dim,
        )?,
        idx_w_proj: gguf_linear(cat, shard_off, &format!("{p}.indexer.proj.weight"), cfg.dim)?,
        shortcut_norm,
        moe_gate: gguf_linear(cat, shard_off, &format!("{p}.ffn_gate_inp.weight"), cfg.dim)?,
        moe_router_bias: tref(cat, shard_off, &format!("{p}.exp_probs_b.bias"))?,
        moe_down: gguf_linear(
            cat,
            shard_off,
            &format!("{p}.ffn_latent_down.weight"),
            cfg.dim,
        )?,
        moe_up: gguf_linear(
            cat,
            shard_off,
            &format!("{p}.ffn_latent_up.weight"),
            cfg.moe_latent_dim,
        )?,
        moe_latent_norm: tref(cat, shard_off, &format!("{p}.ffn_routed_norm.weight"))?,
        shared_w1,
        shared_w2,
        expert_format: efmt,
        expert_meta: emeta,
        experts,
        fitq_experts: Vec::new(),
    })
}
