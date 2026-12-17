//! Single `DFlash2` causal sliding-window decoder layer (grouped conv + GQA + `SwiGLU` MLP).

use oxil_backend::{ComputeBackend, MlxBackend, Tensor};

use crate::ModelError;
use crate::qwen4::dflash_config::{DFlashConfig, LayerKvSlot};
use crate::qwen4::dflash_conv::{DFlashGroupedConv, to_i32};
use crate::weights::{LinearWeights, WeightStore};

pub(super) struct DFlashDecoderLayer {
    pub(super) input_layernorm: Tensor,
    pub(super) post_attention_layernorm: Tensor,
    pub(super) attention_conv: Option<DFlashGroupedConv>,
    pub(super) mlp_conv: Option<DFlashGroupedConv>,
    /// Fused `[q_proj ; k_proj ; v_proj]` (`[(n_q + 2 * n_kv) * head_dim, hidden_size]`).
    pub(super) qkv_proj: LinearWeights,
    /// Fused `[k_proj ; v_proj]` (`[2 * kv_dim, hidden_size]`) for context KV updates.
    pub(super) kv_proj: LinearWeights,
    pub(super) o_proj: LinearWeights,
    pub(super) q_norm: Tensor,
    pub(super) k_norm: Tensor,
    /// Fused `[gate_proj ; up_proj]` (`[2 * intermediate_size, hidden_size]`).
    pub(super) gate_up_proj: LinearWeights,
    pub(super) down_proj: LinearWeights,
}

impl DFlashDecoderLayer {
    pub(super) fn load(
        backend: &MlxBackend,
        store: &mut WeightStore,
        idx: usize,
        cfg: &DFlashConfig,
        quantize_q8: bool,
    ) -> Result<Self, ModelError> {
        let lp = format!("layers.{idx}");
        let input_layernorm = store.take_tensor(&format!("{lp}.input_layernorm.weight"))?;
        let post_attention_layernorm =
            store.take_tensor(&format!("{lp}.post_attention_layernorm.weight"))?;
        let attention_conv = (cfg.conv_kernel_size > 0)
            .then(|| {
                DFlashGroupedConv::load(
                    backend,
                    store,
                    &format!("{lp}.attention_conv"),
                    cfg,
                    quantize_q8,
                )
            })
            .transpose()?;
        let mlp_conv = (cfg.conv_kernel_size > 0)
            .then(|| {
                DFlashGroupedConv::load(backend, store, &format!("{lp}.mlp_conv"), cfg, quantize_q8)
            })
            .transpose()?;

        let q_raw = store.take_tensor(&format!("{lp}.self_attn.q_proj.weight"))?;
        let key_w = store.take_tensor(&format!("{lp}.self_attn.k_proj.weight"))?;
        let val_w = store.take_tensor(&format!("{lp}.self_attn.v_proj.weight"))?;
        let kv_raw = backend.concat2(&key_w, &val_w, 0)?;
        let qkv_raw = backend.concat2(&q_raw, &kv_raw, 0)?;
        let o_raw = store.take_tensor(&format!("{lp}.self_attn.o_proj.weight"))?;
        let q_norm = store.take_tensor(&format!("{lp}.self_attn.q_norm.weight"))?;
        let k_norm = store.take_tensor(&format!("{lp}.self_attn.k_norm.weight"))?;

        let gate_raw = store.take_tensor(&format!("{lp}.mlp.gate_proj.weight"))?;
        let up_raw = store.take_tensor(&format!("{lp}.mlp.up_proj.weight"))?;
        let gu_raw = backend.concat2(&gate_raw, &up_raw, 0)?;
        let down_raw = store.take_tensor(&format!("{lp}.mlp.down_proj.weight"))?;

        let qkv_proj = maybe_quantize_linear(backend, qkv_raw, quantize_q8)?;
        let kv_proj = maybe_quantize_linear(backend, kv_raw, quantize_q8)?;
        let o_proj = maybe_quantize_linear(backend, o_raw, quantize_q8)?;
        let gate_up_proj = maybe_quantize_linear(backend, gu_raw, quantize_q8)?;
        let down_proj = maybe_quantize_linear(backend, down_raw, quantize_q8)?;

        let mut ev = backend.eval_batch();
        for t in [
            &input_layernorm,
            &post_attention_layernorm,
            &q_norm,
            &k_norm,
        ] {
            ev.push(t);
        }
        for lin in [&qkv_proj, &kv_proj, &o_proj, &gate_up_proj, &down_proj] {
            lin.push_eval(&mut ev);
        }
        ev.eval()?;

        Ok(Self {
            input_layernorm,
            post_attention_layernorm,
            attention_conv,
            mlp_conv,
            qkv_proj,
            kv_proj,
            o_proj,
            q_norm,
            k_norm,
            gate_up_proj,
            down_proj,
        })
    }

    /// Projects `ctx_h [1, n, H]` to rotated K and V `[1, num_kv_heads, n, head_dim]`.
    pub(super) fn project_context_kv(
        &self,
        backend: &MlxBackend,
        ctx_h: &Tensor,
        cfg: &DFlashConfig,
        n: usize,
        pos_offset: i32,
    ) -> Result<(Tensor, Tensor), ModelError> {
        let (ni, n_kv, d) = (
            to_i32(n)?,
            to_i32(cfg.num_key_value_heads)?,
            to_i32(cfg.head_dim)?,
        );
        let kv_w = n_kv * d;
        let kv = self.kv_proj.forward_qmm(backend, ctx_h)?;
        let k_raw = backend.reshape(
            &backend.slice(&kv, &[0, 0, 0], &[1, ni, kv_w])?,
            &[1, ni, n_kv, d],
        )?;
        let v_raw = backend.reshape(
            &backend.slice(&kv, &[0, 0, kv_w], &[1, ni, 2 * kv_w])?,
            &[1, ni, n_kv, d],
        )?;
        let k_rot = apply_norm_rope(
            backend,
            &k_raw,
            &self.k_norm,
            cfg.rms_norm_eps,
            d,
            cfg.rope_theta,
            pos_offset,
        )?;
        let v_t = backend.transpose(&v_raw, &[0, 2, 1, 3])?;
        Ok((k_rot, v_t))
    }

    /// Runs one draft decoder layer over `[1, block, H]` attending to `slot` + self block.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_block(
        &self,
        backend: &MlxBackend,
        hidden: &Tensor,
        slot: &LayerKvSlot,
        ctx_len: usize,
        cfg: &DFlashConfig,
        attn_scale: f32,
        pos_offset: i32,
    ) -> Result<Tensor, ModelError> {
        let bi = to_i32(cfg.block_size)?;
        let n_q = to_i32(cfg.num_attention_heads)?;
        let n_kv = to_i32(cfg.num_key_value_heads)?;
        let d = to_i32(cfg.head_dim)?;
        let kv_w = n_kv * d;
        let eps = cfg.rms_norm_eps;

        let mut x = backend.rms_norm(hidden, &self.input_layernorm, eps)?;
        let attn_d1 = if let Some(conv) = self.attention_conv.as_ref() {
            let (cx, d1) = conv.prepare(backend, &x)?;
            x = cx;
            Some(d1)
        } else {
            None
        };
        let qkv = self.qkv_proj.forward_qmm(backend, &x)?;
        let (q_rot, k_rot, v_t) = if cfg.head_dim == 128 {
            backend.dflash_qkv_prep(
                &qkv,
                &self.q_norm,
                &self.k_norm,
                n_q,
                n_kv,
                d,
                pos_offset,
                cfg.rope_theta,
                eps,
            )?
        } else {
            let q_w = n_q * d;
            let q_raw = backend.reshape(
                &backend.slice(&qkv, &[0, 0, 0], &[1, bi, q_w])?,
                &[1, bi, n_q, d],
            )?;
            let k_raw = backend.reshape(
                &backend.slice(&qkv, &[0, 0, q_w], &[1, bi, q_w + kv_w])?,
                &[1, bi, n_kv, d],
            )?;
            let v_raw = backend.reshape(
                &backend.slice(&qkv, &[0, 0, q_w + kv_w], &[1, bi, q_w + 2 * kv_w])?,
                &[1, bi, n_kv, d],
            )?;
            let q_r = apply_norm_rope(
                backend,
                &q_raw,
                &self.q_norm,
                eps,
                d,
                cfg.rope_theta,
                pos_offset,
            )?;
            let k_r = apply_norm_rope(
                backend,
                &k_raw,
                &self.k_norm,
                eps,
                d,
                cfg.rope_theta,
                pos_offset,
            )?;
            let v_r = backend.transpose(&v_raw, &[0, 2, 1, 3])?;
            (q_r, k_r, v_r)
        };

        let merged = match (slot.keys.as_ref(), slot.values.as_ref()) {
            (Some(rk), Some(rv))
                if ctx_len > 0
                    && cfg.head_dim == 128
                    && cfg.num_attention_heads == cfg.num_key_value_heads * 8
                    && cfg.block_size <= 16 =>
            {
                backend.dflash_ring_attn(
                    &q_rot,
                    rk,
                    rv,
                    &k_rot,
                    &v_t,
                    to_i32(ctx_len)?,
                    attn_scale,
                    cfg.is_causal,
                )?
            }
            (Some(rk), Some(rv)) if ctx_len > 0 => {
                let ci = to_i32(ctx_len)?;
                let ck = backend.slice(rk, &[0, 0, 0, 0], &[1, n_kv, ci, d])?;
                let cv = backend.slice(rv, &[0, 0, 0, 0], &[1, n_kv, ci, d])?;
                let k_full = backend.concat2(&ck, &k_rot, 2)?;
                let v_full = backend.concat2(&cv, &v_t, 2)?;
                let attn = backend.sdpa(&q_rot, &k_full, &v_full, attn_scale, cfg.is_causal)?;
                backend.reshape(&backend.transpose(&attn, &[0, 2, 1, 3])?, &[1, bi, n_q * d])?
            }
            _ => {
                let attn = backend.sdpa(&q_rot, &k_rot, &v_t, attn_scale, cfg.is_causal)?;
                backend.reshape(&backend.transpose(&attn, &[0, 2, 1, 3])?, &[1, bi, n_q * d])?
            }
        };
        let attn_out = self.o_proj.forward_qmm(backend, &merged)?;
        let after_attn =
            if let (Some(conv), Some(d1)) = (self.attention_conv.as_ref(), attn_d1.as_ref()) {
                conv.finish(backend, &attn_out, d1, Some(hidden))?
            } else {
                backend.add(hidden, &attn_out)?
            };

        let mut x = backend.rms_norm(&after_attn, &self.post_attention_layernorm, eps)?;
        let mlp_d1 = if let Some(conv) = self.mlp_conv.as_ref() {
            let (cx, d1) = conv.prepare(backend, &x)?;
            x = cx;
            Some(d1)
        } else {
            None
        };
        let gu = self.gate_up_proj.forward_qmm(backend, &x)?;
        let act = backend.swiglu_split(&gu)?;
        let mlp_out = self.down_proj.forward_qmm(backend, &act)?;
        if let (Some(conv), Some(d1)) = (self.mlp_conv.as_ref(), mlp_d1.as_ref()) {
            conv.finish(backend, &mlp_out, d1, Some(&after_attn))
        } else {
            Ok(backend.add(&after_attn, &mlp_out)?)
        }
    }
}

pub(super) fn maybe_quantize_linear(
    backend: &MlxBackend,
    weight: Tensor,
    quantize: bool,
) -> Result<LinearWeights, ModelError> {
    let k_dim = weight.shape().last().copied().unwrap_or(0);
    if !quantize || k_dim == 0 || !k_dim.is_multiple_of(64) {
        return Ok(LinearWeights::Dense(weight));
    }
    // 8-bit affine (group_size = 64) preserves full DFlash2 acceptance length (vs Q4 AL drop).
    let q = backend.quantize_affine(&weight, 64, 8)?;
    Ok(LinearWeights::Quantized {
        weight: q.weight,
        scales: q.scales,
        biases: Some(q.biases),
        bits: 8,
        group_size: 64,
        mode: "affine".to_owned(),
    })
}

fn apply_norm_rope(
    backend: &MlxBackend,
    x: &Tensor,
    norm: &Tensor,
    eps: f32,
    head_dim: i32,
    theta: f32,
    offset: i32,
) -> Result<Tensor, ModelError> {
    let normed = backend.rms_norm(x, norm, eps)?;
    let trans = backend.transpose(&normed, &[0, 2, 1, 3])?;
    Ok(backend.rope(&trans, head_dim, theta, offset)?)
}
