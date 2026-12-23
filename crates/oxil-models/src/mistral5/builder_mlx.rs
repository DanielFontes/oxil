//! Zero-copy `M5EngineInitDesc` builder for MLX-converted Mistral 5 (`mistral_large5`) checkpoints
//! (e.g. `*-mxfp4-a8-mtp` or mixed-bit `oQ3e`): affine 2..8-bit trunk projections plus stacked
//! `U32` MXFP4 or affine `switch_mlp` experts.

use oxil_metal::mistral5::{
    M5BlockDesc, M5EngineInitDesc, M5ExpertDesc, M5LinearDesc, M5MtpDesc, M5TensorRef,
};

use crate::ModelError;

use super::config::{Mistral5Config, Mistral5FfnKind, Mistral5MixerKind};
use super::loader::{M5DType, M5TensorLoc, Mistral5ShardSet};
use super::{Mistral5KvMode, Mistral5LoadOptions};

fn to_u32(val: usize, label: &str) -> Result<u32, ModelError> {
    u32::try_from(val).map_err(|_| {
        ModelError::InvalidShape(format!("Mistral 5 MLX {label} overflows u32: {val}"))
    })
}

const fn dtype_code(dt: M5DType) -> u32 {
    match dt {
        M5DType::Bf16 => 0,
        M5DType::F16 => 1,
        M5DType::F32 => 2,
        M5DType::U8 => 3,
        M5DType::U32 => 4,
        M5DType::F8E4M3 => 5,
    }
}

fn loc_to_ref(loc: &M5TensorLoc, extra_bytes: usize) -> Result<M5TensorRef, ModelError> {
    Ok(M5TensorRef {
        shard_idx: to_u32(loc.shard_idx, "shard_idx")?,
        byte_offset: (loc.file_offset + extra_bytes) as u64,
        dtype: dtype_code(loc.dtype),
    })
}

fn tref(shards: &Mistral5ShardSet, name: &str) -> Result<M5TensorRef, ModelError> {
    loc_to_ref(shards.require(name)?, 0)
}

/// Returns `true` when `shards` uses the MLX `mistral_large5` tensor layout.
#[must_use]
pub fn is_mlx_shard_layout(shards: &Mistral5ShardSet) -> bool {
    shards
        .get("language_model.model.embed_tokens.weight")
        .is_some()
        || shards.get("model.embed_tokens.weight").is_some()
}

/// `M5LinearDesc.format` flag for affine layouts other than the dedicated Q8/Q4 `gs=64` kernels.
const AFFINE_FLAG: u32 = 0x100;
/// `expert_format` of MLX affine `switch_mlp` experts.
const EXPERT_AFFINE: u8 = 3;

/// Bytes per packed MLX quantized weight row, from its dtype and last dimension.
fn packed_row_bytes(w: &M5TensorLoc, cols: usize, key: &str) -> Result<usize, ModelError> {
    match w.dtype {
        M5DType::U32 => Ok(cols * 4),
        M5DType::U8 => Ok(cols),
        other => Err(ModelError::UnsupportedFormat(format!(
            "unsupported MLX quantized weight dtype {other:?} for {key}"
        ))),
    }
}

/// Infers `(bits, group_size)` of an MLX affine matrix purely from its tensor shapes.
fn affine_layout(
    in_dim: usize,
    row_bytes: usize,
    n_groups: usize,
    key: &str,
) -> Result<(u32, u32), ModelError> {
    let bits = (row_bytes * 8).checked_div(in_dim).unwrap_or(0);
    let gs = in_dim.checked_div(n_groups).unwrap_or(0);
    if !matches!(bits, 2..=6 | 8)
        || !matches!(gs, 32 | 64 | 128)
        || bits * in_dim != row_bytes * 8
        || gs * n_groups != in_dim
        || !in_dim.is_multiple_of(64)
    {
        return Err(ModelError::UnsupportedFormat(format!(
            "MLX affine {key} unsupported layout (in_dim={in_dim}, row_bytes={row_bytes}, n_groups={n_groups})"
        )));
    }
    Ok((to_u32(bits, "bits")?, to_u32(gs, "group_size")?))
}

fn scales_are_f16(sc: &M5TensorLoc, key: &str) -> Result<bool, ModelError> {
    match sc.dtype {
        M5DType::Bf16 => Ok(false),
        M5DType::F16 => Ok(true),
        other => Err(ModelError::UnsupportedFormat(format!(
            "MLX affine scales dtype {other:?} unsupported for {key}"
        ))),
    }
}

/// Resolves an MLX linear projection (or zero-copy contiguous row slice `[row_start..row_start+row_count)`).
/// Automatically detects Affine 2/3/4/5/6/8-bit (`gs` 32/64/128 via `.scales` + `.biases`), FP8,
/// or BF16 without requiring `quantization` entries in `config.json`.
fn mlx_linear_slice(
    shards: &Mistral5ShardSet,
    prefix: &str,
    expected_in_dim: usize,
    row_start: usize,
    row_count: Option<usize>,
) -> Result<M5LinearDesc, ModelError> {
    let w_key = format!("{prefix}.weight");
    let w = shards.require(&w_key)?;
    let &[total_out, w_cols] = w.shape.as_slice() else {
        return Err(ModelError::InvalidShape(format!(
            "expected 2D MLX weight for {w_key}, got {:?}",
            w.shape
        )));
    };
    let out_dim = row_count.unwrap_or(total_out.saturating_sub(row_start));
    if row_start + out_dim > total_out {
        return Err(ModelError::InvalidShape(format!(
            "MLX linear slice [{row_start}..{}] exceeds {w_key} rows {total_out}",
            row_start + out_dim
        )));
    }

    let scales_key = format!("{prefix}.scales");
    let biases_key = format!("{prefix}.biases");
    if let (Some(sc), Some(bi)) = (shards.get(&scales_key), shards.get(&biases_key)) {
        let &[s_rows, n_groups] = sc.shape.as_slice() else {
            return Err(ModelError::InvalidShape(format!(
                "expected 2D MLX scales for {scales_key}, got {:?}",
                sc.shape
            )));
        };
        if s_rows != total_out || bi.shape != sc.shape {
            return Err(ModelError::InvalidShape(format!(
                "MLX scales/biases shape mismatch for {prefix}: {:?} vs {:?}",
                sc.shape, bi.shape
            )));
        }
        let w_row_bytes = packed_row_bytes(w, w_cols, &w_key)?;
        let (bits, gs) = affine_layout(expected_in_dim, w_row_bytes, n_groups, prefix)?;
        let format = match (bits, gs) {
            (8, 64) => 3u32,
            (4, 64) => 4u32,
            _ => AFFINE_FLAG | bits | (gs.trailing_zeros() << 4),
        };
        let sb_is_f16 = scales_are_f16(sc, &scales_key)?;
        if bi.dtype != sc.dtype {
            return Err(ModelError::UnsupportedFormat(format!(
                "MLX affine biases dtype {:?} != scales dtype {:?} for {prefix}",
                bi.dtype, sc.dtype
            )));
        }
        let sb_row_bytes = n_groups * 2;
        return Ok(M5LinearDesc {
            w_shard: to_u32(w.shard_idx, "w_shard")?,
            w_offset: (w.file_offset + row_start * w_row_bytes) as u64,
            s_shard: to_u32(sc.shard_idx, "s_shard")?,
            s_offset: (sc.file_offset + row_start * sb_row_bytes) as u64,
            b_shard: to_u32(bi.shard_idx, "b_shard")?,
            b_offset: (bi.file_offset + row_start * sb_row_bytes) as u64,
            out_dim: to_u32(out_dim, "out_dim")?,
            in_dim: to_u32(expected_in_dim, "in_dim")?,
            format,
            sb_is_f16,
        });
    }

    if matches!(w.dtype, M5DType::U8 | M5DType::F8E4M3) {
        let sc = shards
            .get(&format!("{prefix}.weight_scale"))
            .or_else(|| shards.get(&scales_key))
            .ok_or_else(|| ModelError::MissingWeight(format!("{prefix}.weight_scale")))?;
        let s_row_bytes = w_cols / 32;
        return Ok(M5LinearDesc {
            w_shard: to_u32(w.shard_idx, "w_shard")?,
            w_offset: (w.file_offset + row_start * w_cols) as u64,
            s_shard: to_u32(sc.shard_idx, "s_shard")?,
            s_offset: (sc.file_offset + row_start * s_row_bytes) as u64,
            b_shard: 0,
            b_offset: 0,
            out_dim: to_u32(out_dim, "out_dim")?,
            in_dim: to_u32(w_cols, "in_dim")?,
            format: 1u32,
            sb_is_f16: false,
        });
    }

    if w.dtype != M5DType::Bf16 {
        return Err(ModelError::UnsupportedFormat(format!(
            "unquantized MLX linear {w_key} must be BF16, got {:?}",
            w.dtype
        )));
    }
    let w_row_bytes = w_cols * 2;
    Ok(M5LinearDesc {
        w_shard: to_u32(w.shard_idx, "w_shard")?,
        w_offset: (w.file_offset + row_start * w_row_bytes) as u64,
        s_shard: 0,
        s_offset: 0,
        b_shard: 0,
        b_offset: 0,
        out_dim: to_u32(out_dim, "out_dim")?,
        in_dim: to_u32(w_cols, "in_dim")?,
        format: 0u32,
        sb_is_f16: false,
    })
}

/// One stacked `[E, out_dim, ..]` affine expert matrix.
struct AffineStack<'a> {
    w: &'a M5TensorLoc,
    s: &'a M5TensorLoc,
    b: &'a M5TensorLoc,
    w_bytes: usize,
    sb_bytes: usize,
    meta: u32,
}

impl<'a> AffineStack<'a> {
    fn load(
        shards: &'a Mistral5ShardSet,
        prefix: &str,
        num_experts: usize,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, ModelError> {
        let w = shards.require(&format!("{prefix}.weight"))?;
        let s = shards.require(&format!("{prefix}.scales"))?;
        let b = shards.require(&format!("{prefix}.biases"))?;
        let (&[we, wo, cols], &[se, so, n_groups]) = (w.shape.as_slice(), s.shape.as_slice())
        else {
            return Err(ModelError::InvalidShape(format!(
                "expected stacked 3D MLX weight/scales at {prefix}, got {:?} / {:?}",
                w.shape, s.shape
            )));
        };
        if (we, wo) != (num_experts, out_dim)
            || (se, so) != (num_experts, out_dim)
            || b.shape != s.shape
            || b.dtype != s.dtype
        {
            return Err(ModelError::InvalidShape(format!(
                "MLX stacked affine shape mismatch at {prefix}: {:?} / {:?} / {:?}",
                w.shape, s.shape, b.shape
            )));
        }
        let row_bytes = packed_row_bytes(w, cols, prefix)?;
        let (bits, gs) = affine_layout(in_dim, row_bytes, n_groups, prefix)?;
        let f16 = scales_are_f16(s, prefix)?;
        let w_bytes = out_dim * row_bytes;
        let sb_bytes = out_dim * n_groups * 2;
        if w.byte_len < num_experts * w_bytes
            || s.byte_len < num_experts * sb_bytes
            || b.byte_len < num_experts * sb_bytes
        {
            return Err(ModelError::InvalidShape(format!(
                "MLX switch_mlp byte_len too small at {prefix}"
            )));
        }
        let meta = bits | (gs.trailing_zeros() << 4) | (u32::from(f16) << 8);
        Ok(Self {
            w,
            s,
            b,
            w_bytes,
            sb_bytes,
            meta,
        })
    }

    /// `(shard, offset)` of expert `e`'s weight, scales and biases.
    fn expert(&self, e: usize) -> Result<[(u32, u64); 3], ModelError> {
        let at = |t: &M5TensorLoc, stride: usize| {
            Ok::<_, ModelError>((
                to_u32(t.shard_idx, "expert_shard")?,
                (t.file_offset + e * stride) as u64,
            ))
        };
        Ok([
            at(self.w, self.w_bytes)?,
            at(self.s, self.sb_bytes)?,
            at(self.b, self.sb_bytes)?,
        ])
    }
}

/// `(expert_format, expert_meta, descriptors)` for one `switch_mlp`.
type MlxExperts = (u8, u32, Vec<M5ExpertDesc>);

/// MLX affine experts when `.biases` exist, otherwise stacked MXFP4.
fn collect_mlx_switch_experts(
    shards: &Mistral5ShardSet,
    mlp_prefix: &str,
    num_experts: usize,
    latent_dim: usize,
    inter_dim: usize,
) -> Result<MlxExperts, ModelError> {
    let has_biases = ["w1", "w2"].iter().any(|m| {
        shards
            .get(&format!("{mlp_prefix}.switch_mlp.{m}.biases"))
            .is_some()
    });
    if has_biases {
        let stack = |m: &str, out_dim, in_dim| {
            AffineStack::load(
                shards,
                &format!("{mlp_prefix}.switch_mlp.{m}"),
                num_experts,
                out_dim,
                in_dim,
            )
        };
        let w1 = stack("w1", inter_dim, latent_dim)?;
        let w2 = stack("w2", latent_dim, inter_dim)?;
        let experts = (0..num_experts)
            .map(|e| {
                let [(w1_shard, w1_off), (s1_shard, s1_off), (b1_shard, b1_off)] = w1.expert(e)?;
                let [(w2_shard, w2_off), (s2_shard, s2_off), (b2_shard, b2_off)] = w2.expert(e)?;
                Ok(M5ExpertDesc {
                    w1_shard,
                    w1_off,
                    s1_shard,
                    s1_off,
                    b1_shard,
                    b1_off,
                    w2_shard,
                    w2_off,
                    s2_shard,
                    s2_off,
                    b2_shard,
                    b2_off,
                })
            })
            .collect::<Result<Vec<_>, ModelError>>()?;
        return Ok((EXPERT_AFFINE, w1.meta | (w2.meta << 16), experts));
    }

    let w1 = shards.require(&format!("{mlp_prefix}.switch_mlp.w1.weight"))?;
    let s1 = shards.require(&format!("{mlp_prefix}.switch_mlp.w1.scales"))?;
    let w2 = shards.require(&format!("{mlp_prefix}.switch_mlp.w2.weight"))?;
    let s2 = shards.require(&format!("{mlp_prefix}.switch_mlp.w2.scales"))?;

    let w1_exp_bytes = inter_dim * (latent_dim / 2);
    let s1_exp_bytes = inter_dim * (latent_dim / 32);
    let w2_exp_bytes = latent_dim * (inter_dim / 2);
    let s2_exp_bytes = latent_dim * (inter_dim / 32);

    if w1.byte_len < num_experts * w1_exp_bytes
        || s1.byte_len < num_experts * s1_exp_bytes
        || w2.byte_len < num_experts * w2_exp_bytes
        || s2.byte_len < num_experts * s2_exp_bytes
    {
        return Err(ModelError::InvalidShape(format!(
            "MLX switch_mlp byte_len too small at {mlp_prefix}"
        )));
    }

    let w1_sh = to_u32(w1.shard_idx, "w1_shard")?;
    let s1_sh = to_u32(s1.shard_idx, "s1_shard")?;
    let w2_sh = to_u32(w2.shard_idx, "w2_shard")?;
    let s2_sh = to_u32(s2.shard_idx, "s2_shard")?;
    let mut out = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        out.push(M5ExpertDesc {
            w1_shard: w1_sh,
            w1_off: (w1.file_offset + e * w1_exp_bytes) as u64,
            s1_shard: s1_sh,
            s1_off: (s1.file_offset + e * s1_exp_bytes) as u64,
            b1_shard: 0,
            b1_off: 0,
            w2_shard: w2_sh,
            w2_off: (w2.file_offset + e * w2_exp_bytes) as u64,
            s2_shard: s2_sh,
            s2_off: (s2.file_offset + e * s2_exp_bytes) as u64,
            b2_shard: 0,
            b2_off: 0,
        });
    }
    Ok((0, 0, out))
}

/// Builds a complete zero-copy [`M5EngineInitDesc`] directly from an MLX `mistral_large5` checkpoint.
#[allow(clippy::too_many_lines)]
pub fn build_mlx_engine_init_desc(
    cfg: &Mistral5Config,
    shards: &Mistral5ShardSet,
    opts: Mistral5LoadOptions,
) -> Result<M5EngineInitDesc, ModelError> {
    let lm_prefix = if shards
        .get("language_model.model.embed_tokens.weight")
        .is_some()
    {
        "language_model"
    } else {
        ""
    };
    let join_lm = |sub: &str| {
        if lm_prefix.is_empty() {
            sub.to_owned()
        } else {
            format!("{lm_prefix}.{sub}")
        }
    };

    let shard_paths: Vec<String> = shards
        .shard_paths
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();

    let emb_prefix = join_lm("model.embed_tokens");
    let emb_w = shards.require(&format!("{emb_prefix}.weight"))?;
    let tok_embeddings = loc_to_ref(emb_w, 0)?;
    let (tok_emb_scales, tok_emb_biases, tok_emb_bits, tok_emb_gs, tok_emb_sb_f16) =
        if let (Some(sc), Some(bi)) = (
            shards.get(&format!("{emb_prefix}.scales")),
            shards.get(&format!("{emb_prefix}.biases")),
        ) {
            let n_groups = sc.shape.get(1).copied().unwrap_or(0);
            let cols = emb_w.shape.get(1).copied().unwrap_or(0);
            let row_bytes = packed_row_bytes(emb_w, cols, &emb_prefix)?;
            let (bits, gs) = affine_layout(cfg.dim, row_bytes, n_groups, &emb_prefix)?;
            (
                loc_to_ref(sc, 0)?,
                loc_to_ref(bi, 0)?,
                bits,
                gs,
                scales_are_f16(sc, &emb_prefix)?,
            )
        } else {
            let bits = if emb_w.dtype == M5DType::F16 { 16 } else { 0 };
            (
                M5TensorRef::default(),
                M5TensorRef::default(),
                bits,
                64,
                false,
            )
        };

    let wide_readout_logit = tref(shards, &join_lm("model.wide_residual_readout.read_logit"))?;
    let final_norm = tref(shards, &join_lm("model.norm.weight"))?;
    let lm_head_prefix = if shards.get(&join_lm("lm_head.weight")).is_some() {
        join_lm("lm_head")
    } else {
        emb_prefix
    };
    let lm_head = mlx_linear_slice(shards, &lm_head_prefix, cfg.dim, 0, None)?;

    let h = cfg.gdp_n_qk_heads;
    let hh = cfg.gdp_num_householder;
    let q_dim = h * cfg.gdp_qk_head_dim;
    let k_dim = h * hh * cfg.gdp_qk_head_dim;
    let v_dim = h * hh * cfg.gdp_v_head_dim;
    let gate_dim = h * cfg.gdp_v_head_dim;
    let dsa_q = cfg.n_heads * cfg.head_dim;
    let dsa_kv = cfg.n_kv_heads * cfg.head_dim;

    let mut blocks = Vec::with_capacity(cfg.blocks.len());
    for (bi, b) in cfg.blocks.iter().enumerate() {
        let lp = join_lm(&format!("model.layers.{bi}"));
        let mut bd = M5BlockDesc {
            block_idx: to_u32(bi, "block_idx")?,
            is_dsa: b.mixer == Mistral5MixerKind::Dsa,
            ffn_kind: match b.ffn {
                Mistral5FfnKind::None => 0,
                Mistral5FfnKind::Dense => 1,
                Mistral5FfnKind::ShortcutMoE => 2,
            },
            use_sparse: b.use_sparse,
            has_indexer: b.has_indexer,
            attn_read_logit: tref(shards, &format!("{lp}.attention_wide_residual.read_logit"))?,
            attn_write_logit: tref(shards, &format!("{lp}.attention_wide_residual.write_logit"))?,
            attn_ret_logit: tref(
                shards,
                &format!("{lp}.attention_wide_residual.retention_logit"),
            )?,
            attn_norm: tref(shards, &format!("{lp}.input_layernorm.weight"))?,
            ..M5BlockDesc::default()
        };

        if bd.is_dsa {
            let qkv = format!("{lp}.self_attn.qkv_proj");
            if shards.get(&format!("{qkv}.weight")).is_some() {
                bd.dsa_wq = mlx_linear_slice(shards, &qkv, cfg.dim, 0, Some(dsa_q))?;
                bd.dsa_wk = mlx_linear_slice(shards, &qkv, cfg.dim, dsa_q, Some(dsa_kv))?;
                bd.dsa_wv = mlx_linear_slice(shards, &qkv, cfg.dim, dsa_q + dsa_kv, Some(dsa_kv))?;
            } else {
                bd.dsa_wq =
                    mlx_linear_slice(shards, &format!("{lp}.self_attn.wq"), cfg.dim, 0, None)?;
                bd.dsa_wk =
                    mlx_linear_slice(shards, &format!("{lp}.self_attn.wk"), cfg.dim, 0, None)?;
                bd.dsa_wv =
                    mlx_linear_slice(shards, &format!("{lp}.self_attn.wv"), cfg.dim, 0, None)?;
            }
            bd.dsa_wo =
                mlx_linear_slice(shards, &format!("{lp}.self_attn.o_proj"), dsa_q, 0, None)?;
            if b.has_indexer {
                bd.idx_q_ln_w = tref(
                    shards,
                    &format!("{lp}.self_attn.indexer.q_input_norm.weight"),
                )?;
                bd.idx_q_ln_b = tref(shards, &format!("{lp}.self_attn.indexer.q_input_norm.bias"))?;
                bd.idx_k_ln_w = tref(shards, &format!("{lp}.self_attn.indexer.k_norm.weight"))?;
                bd.idx_k_ln_b = tref(shards, &format!("{lp}.self_attn.indexer.k_norm.bias"))?;
                bd.idx_wq_b = mlx_linear_slice(
                    shards,
                    &format!("{lp}.self_attn.indexer.wq_b"),
                    cfg.dim,
                    0,
                    None,
                )?;
                bd.idx_wk = mlx_linear_slice(
                    shards,
                    &format!("{lp}.self_attn.indexer.wk"),
                    cfg.dim,
                    0,
                    None,
                )?;
                bd.idx_w_proj = mlx_linear_slice(
                    shards,
                    &format!("{lp}.self_attn.indexer.weights_proj"),
                    cfg.dim,
                    0,
                    None,
                )?;
            }
        } else {
            let fused = format!("{lp}.self_attn.wqkv_gate");
            bd.gdp_wq = mlx_linear_slice(shards, &fused, cfg.dim, 0, Some(q_dim))?;
            bd.gdp_wk = mlx_linear_slice(shards, &fused, cfg.dim, q_dim, Some(k_dim))?;
            bd.gdp_wv = mlx_linear_slice(shards, &fused, cfg.dim, q_dim + k_dim, Some(v_dim))?;
            bd.gdp_wo_gate = mlx_linear_slice(
                shards,
                &fused,
                cfg.dim,
                q_dim + k_dim + v_dim,
                Some(gate_dim),
            )?;

            let db = format!("{lp}.self_attn.w_decay_beta");
            bd.gdp_w_decay = mlx_linear_slice(shards, &db, cfg.dim, 0, Some(h))?;
            bd.gdp_w_beta = mlx_linear_slice(shards, &db, cfg.dim, h, Some(h * hh))?;
            bd.gdp_wo =
                mlx_linear_slice(shards, &format!("{lp}.self_attn.o_proj"), gate_dim, 0, None)?;

            let conv = shards.require(&format!("{lp}.self_attn.conv1d.weight"))?;
            let elem_b = if conv.dtype == M5DType::F32 { 4 } else { 2 };
            let c_row_b = cfg.gdp_conv_kernel * elem_b;
            bd.gdp_q_conv = loc_to_ref(conv, 0)?;
            bd.gdp_k_conv = loc_to_ref(conv, q_dim * c_row_b)?;
            bd.gdp_v_conv = loc_to_ref(conv, (q_dim + k_dim) * c_row_b)?;
            bd.gdp_a_log = tref(shards, &format!("{lp}.self_attn.A_log"))?;
            bd.gdp_dt_bias = tref(shards, &format!("{lp}.self_attn.dt_bias"))?;
            bd.gdp_o_norm = tref(shards, &format!("{lp}.self_attn.o_norm.weight"))?;
        }

        match b.ffn {
            Mistral5FfnKind::None => {}
            Mistral5FfnKind::Dense => {
                bd.ffn_read_logit = tref(shards, &format!("{lp}.ffn_wide_residual.read_logit"))?;
                bd.ffn_write_logit = tref(shards, &format!("{lp}.ffn_wide_residual.write_logit"))?;
                bd.ffn_ret_logit =
                    tref(shards, &format!("{lp}.ffn_wide_residual.retention_logit"))?;
                bd.ffn_norm = tref(shards, &format!("{lp}.post_attention_layernorm.weight"))?;
                bd.dense_w1 = mlx_linear_slice(shards, &format!("{lp}.mlp.w1"), cfg.dim, 0, None)?;
                bd.dense_w2 =
                    mlx_linear_slice(shards, &format!("{lp}.mlp.w2"), cfg.hidden_dim, 0, None)?;
            }
            Mistral5FfnKind::ShortcutMoE => {
                bd.ffn_read_logit = tref(shards, &format!("{lp}.ffn_wide_residual.read_logit"))?;
                bd.ffn_write_logit = tref(shards, &format!("{lp}.ffn_wide_residual.write_logit"))?;
                bd.ffn_ret_logit =
                    tref(shards, &format!("{lp}.ffn_wide_residual.retention_logit"))?;
                bd.ffn_norm = tref(shards, &format!("{lp}.post_attention_layernorm.weight"))?;
                bd.shortcut_read_logit = tref(
                    shards,
                    &format!("{lp}.mlp.shortcut_wide_residual.read_logit"),
                )?;
                bd.shortcut_norm = tref(shards, &format!("{lp}.mlp.shortcut_norm.weight"))?;
                bd.moe_gate =
                    mlx_linear_slice(shards, &format!("{lp}.mlp.gate"), cfg.dim, 0, None)?;
                bd.moe_router_bias = tref(shards, &format!("{lp}.mlp.router_biases"))?;
                bd.moe_down = mlx_linear_slice(
                    shards,
                    &format!("{lp}.mlp.routed_expert_down_proj"),
                    cfg.dim,
                    0,
                    None,
                )?;
                bd.moe_up = mlx_linear_slice(
                    shards,
                    &format!("{lp}.mlp.routed_expert_up_proj"),
                    cfg.moe_latent_dim,
                    0,
                    None,
                )?;
                bd.moe_latent_norm = tref(shards, &format!("{lp}.mlp.routed_expert_norm.weight"))?;
                bd.shared_w1 = mlx_linear_slice(
                    shards,
                    &format!("{lp}.mlp.shared_experts.w1"),
                    cfg.dim,
                    0,
                    None,
                )?;
                bd.shared_w2 = mlx_linear_slice(
                    shards,
                    &format!("{lp}.mlp.shared_experts.w2"),
                    cfg.moe_expert_hidden_dim,
                    0,
                    None,
                )?;
                (bd.expert_format, bd.expert_meta, bd.experts) = collect_mlx_switch_experts(
                    shards,
                    &format!("{lp}.mlp"),
                    cfg.moe_num_experts,
                    cfg.moe_latent_dim,
                    cfg.moe_expert_hidden_dim,
                )?;
            }
        }
        blocks.push(bd);
    }

    let mtp_eagle = join_lm("mtp.eagle_linear");
    let mtp = if opts.enable_mtp && shards.get(&format!("{mtp_eagle}.weight")).is_some() {
        let mp = join_lm("mtp.layers.0");
        let qkv = format!("{mp}.self_attn.qkv_proj");
        let (mtp_query, mtp_key, mtp_value) = if shards.get(&format!("{qkv}.weight")).is_some() {
            (
                mlx_linear_slice(shards, &qkv, cfg.dim, 0, Some(dsa_q))?,
                mlx_linear_slice(shards, &qkv, cfg.dim, dsa_q, Some(dsa_kv))?,
                mlx_linear_slice(shards, &qkv, cfg.dim, dsa_q + dsa_kv, Some(dsa_kv))?,
            )
        } else {
            (
                mlx_linear_slice(shards, &format!("{mp}.self_attn.wq"), cfg.dim, 0, None)?,
                mlx_linear_slice(shards, &format!("{mp}.self_attn.wk"), cfg.dim, 0, None)?,
                mlx_linear_slice(shards, &format!("{mp}.self_attn.wv"), cfg.dim, 0, None)?,
            )
        };
        let (expert_format, expert_meta, experts) = collect_mlx_switch_experts(
            shards,
            &format!("{mp}.mlp"),
            cfg.moe_num_experts,
            cfg.moe_latent_dim,
            cfg.moe_expert_hidden_dim,
        )?;
        let depth = if cfg.mtp_depth > 0 { cfg.mtp_depth } else { 3 };
        M5MtpDesc {
            enabled: true,
            depth: to_u32(depth, "mtp_depth")?,
            is_moe: true,
            shortcut_moe: cfg.mtp_shortcut_moe
                || shards
                    .get(&format!("{mp}.mlp.shortcut_norm.weight"))
                    .is_some(),
            norm_e: tref(shards, &join_lm("mtp.norm_e.weight"))?,
            norm_h: tref(shards, &join_lm("mtp.norm_h.weight"))?,
            final_norm: tref(shards, &join_lm("mtp.norm.weight"))?,
            input_proj: mlx_linear_slice(shards, &mtp_eagle, cfg.dim * 2, 0, None)?,
            attn_norm: tref(shards, &format!("{mp}.input_layernorm.weight"))?,
            ffn_norm: tref(shards, &format!("{mp}.post_attention_layernorm.weight"))?,
            dsa_wq: mtp_query,
            dsa_wk: mtp_key,
            dsa_wv: mtp_value,
            dsa_wo: mlx_linear_slice(shards, &format!("{mp}.self_attn.o_proj"), dsa_q, 0, None)?,
            idx_q_ln_w: tref(
                shards,
                &format!("{mp}.self_attn.indexer.q_input_norm.weight"),
            )?,
            idx_q_ln_b: tref(shards, &format!("{mp}.self_attn.indexer.q_input_norm.bias"))?,
            idx_k_ln_w: tref(shards, &format!("{mp}.self_attn.indexer.k_norm.weight"))?,
            idx_k_ln_b: tref(shards, &format!("{mp}.self_attn.indexer.k_norm.bias"))?,
            idx_wq_b: mlx_linear_slice(
                shards,
                &format!("{mp}.self_attn.indexer.wq_b"),
                cfg.dim,
                0,
                None,
            )?,
            idx_wk: mlx_linear_slice(
                shards,
                &format!("{mp}.self_attn.indexer.wk"),
                cfg.dim,
                0,
                None,
            )?,
            idx_w_proj: mlx_linear_slice(
                shards,
                &format!("{mp}.self_attn.indexer.weights_proj"),
                cfg.dim,
                0,
                None,
            )?,
            shortcut_norm: tref(shards, &format!("{mp}.mlp.shortcut_norm.weight"))?,
            moe_gate: mlx_linear_slice(shards, &format!("{mp}.mlp.gate"), cfg.dim, 0, None)?,
            moe_router_bias: tref(shards, &format!("{mp}.mlp.router_biases"))?,
            moe_down: mlx_linear_slice(
                shards,
                &format!("{mp}.mlp.routed_expert_down_proj"),
                cfg.dim,
                0,
                None,
            )?,
            moe_up: mlx_linear_slice(
                shards,
                &format!("{mp}.mlp.routed_expert_up_proj"),
                cfg.moe_latent_dim,
                0,
                None,
            )?,
            moe_latent_norm: tref(shards, &format!("{mp}.mlp.routed_expert_norm.weight"))?,
            shared_w1: mlx_linear_slice(
                shards,
                &format!("{mp}.mlp.shared_experts.w1"),
                cfg.dim,
                0,
                None,
            )?,
            shared_w2: mlx_linear_slice(
                shards,
                &format!("{mp}.mlp.shared_experts.w2"),
                cfg.moe_expert_hidden_dim,
                0,
                None,
            )?,
            expert_format,
            expert_meta,
            experts,
            fitq_experts: Vec::new(),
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
