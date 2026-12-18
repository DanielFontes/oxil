//! Pinned `MTLBuffer` execution-plan builder for direct Metal 3/4 [`Qwen4MoeModel`] decode.

use std::sync::OnceLock;

use oxil_backend::oxil_metal::{
    Qwen4GdnDesc, Qwen4HcDesc, Qwen4LayerDesc, Qwen4MoeDesc, Qwen4PlanDesc, Qwen4PleDesc,
    Qwen4QsaDesc,
};
use oxil_backend::{MlxBackend, Tensor};

use crate::ModelError;
use crate::qwen4::cache::{LayerCache, Qwen4Cache};
use crate::qwen4::cache_tq4::KvQuantMode;
use crate::qwen4::direct_inspect::{
    empty_linear_desc, inspect_embedding, inspect_linear, inspect_linear_parts,
    inspect_switch_weights, inspect_tensor_aligned,
};
use crate::qwen4::hyper_conn::GatedResidual;
use crate::qwen4::{AttentionBranch, Qwen4MoeModel};

/// Returns `true` unless the user explicitly disables direct Metal `Qwen4` via env var.
#[must_use]
pub(super) fn direct_qwen4_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("OXIL_NO_DIRECT_QWEN4").as_deref(),
            Ok("1" | "true" | "TRUE")
        )
    })
}

/// Cached pinned `MTLBuffer` descriptor plan (or negative cache) for [`Qwen4MoeModel`].
pub(crate) enum DirectQwen4Cache {
    Ready(Box<Qwen4PlanDesc>),
    Unsupported(&'static str),
}

fn inspect_hc(
    backend: &MlxBackend,
    hc: &GatedResidual,
    act_dtype: u32,
) -> Result<Option<Qwen4HcDesc>, ModelError> {
    if hc.hc_count == 0
        || hc.hc_count > 8
        || hc.hidden_size == 0
        || hc.hc_lowrank == 0
        || hc.hc_lowrank.saturating_add(hc.hc_count) > 1024
    {
        return Ok(None);
    }
    let (Some((nb, n_dt)), Some(down_parts), Some(up_proj)) = (
        inspect_tensor_aligned(backend, &hc.hc_norm)?,
        inspect_linear_parts(backend, &hc.down_proj)?,
        inspect_linear(backend, &hc.input_mix_weight_up)?,
    ) else {
        return Ok(None);
    };
    let expected_in = hc.hc_count * hc.hidden_size;
    let expected_down_out = hc.hc_lowrank + if hc.has_fused_inject { hc.hc_count } else { 0 };
    let down_out_sum: usize = down_parts
        .iter()
        .map(|p| usize::try_from(p.out_features).unwrap_or(0))
        .sum();
    if n_dt != act_dtype
        || down_out_sum != expected_down_out
        || !down_parts
            .iter()
            .all(|p| usize::try_from(p.in_features).unwrap_or(0) == expected_in)
        || usize::try_from(up_proj.in_features).unwrap_or(0) != hc.hc_lowrank
        || usize::try_from(up_proj.out_features).unwrap_or(0) != expected_in
    {
        return Ok(None);
    }
    let norm_elems: usize = hc.hc_norm.shape().iter().product();
    let norm_groups = if norm_elems >= hc.hc_count * hc.hidden_size {
        hc.hc_count
    } else {
        1
    };
    Ok(Some(Qwen4HcDesc {
        hc_norm_buf: nb.mtl_buf,
        hc_norm_off: nb.offset,
        norm_groups: u32::try_from(norm_groups).unwrap_or(1),
        hc_lowrank: u32::try_from(hc.hc_lowrank).unwrap_or(0),
        has_fused_inject: hc.has_fused_inject,
        down_proj: down_parts,
        up_proj,
    }))
}

fn empty_ple_desc() -> Qwen4PleDesc {
    Qwen4PleDesc {
        present: false,
        ple_embed_dim: 0,
        state_len: 0,
        kernel_size: 0,
        dilation: 1,
        kv_proj: Vec::new(),
        norm_key_buf: 0,
        norm_key_off: 0,
        norm_key_groups: 1,
        norm_query_buf: 0,
        norm_query_off: 0,
        norm_query_groups: 1,
        norm_conv_buf: 0,
        norm_conv_off: 0,
        norm_conv_groups: 1,
        conv1d_w_buf: 0,
        conv1d_w_off: 0,
    }
}

fn empty_gdn_desc() -> Qwen4GdnDesc {
    Qwen4GdnDesc {
        num_k_heads: 0,
        num_v_heads: 0,
        head_dim: 0,
        use_sigmoid_gate: false,
        a_log_dtype: 0,
        in_proj_all: Vec::new(),
        conv1d_w_buf: 0,
        conv1d_w_off: 0,
        a_log_buf: 0,
        a_log_off: 0,
        dt_bias_buf: 0,
        dt_bias_off: 0,
        norm_w_buf: 0,
        norm_w_off: 0,
        out_proj: empty_linear_desc(),
    }
}

fn empty_qsa_desc() -> Qwen4QsaDesc {
    Qwen4QsaDesc {
        num_heads: 0,
        num_kv_heads: 0,
        head_dim: 0,
        idx_heads: 0,
        idx_dim: 0,
        compress_ratio: 4,
        block_topk: 512,
        rope_theta: 1_000_000.0,
        scale: 0.0625,
        qkv_idx_proj: Vec::new(),
        q_norm_buf: 0,
        q_norm_off: 0,
        k_norm_buf: 0,
        k_norm_off: 0,
        q_idx_ln_buf: 0,
        q_idx_ln_off: 0,
        k_idx_ln_buf: 0,
        k_idx_ln_off: 0,
        o_proj: empty_linear_desc(),
    }
}

impl Qwen4MoeModel {
    fn cache_direct_unsupported(&self, reason: &'static str) -> Option<Qwen4PlanDesc> {
        if let Ok(mut guard) = self.direct_plan.lock() {
            *guard = Some(DirectQwen4Cache::Unsupported(reason));
        }
        None
    }

    /// Returns `true` iff direct Metal `Qwen4` decode resolved to an active `Ready` execution plan.
    #[must_use]
    pub fn direct_metal_ready(&self) -> bool {
        self.direct_plan
            .lock()
            .is_ok_and(|guard| matches!(guard.as_ref(), Some(DirectQwen4Cache::Ready(_))))
    }

    /// Returns `Some(reason)` if direct Metal `Qwen4` decode was declined during plan resolution.
    #[must_use]
    pub fn direct_metal_decline_reason(&self) -> Option<&'static str> {
        let guard = self.direct_plan.lock().ok()?;
        match guard.as_ref() {
            Some(DirectQwen4Cache::Unsupported(reason)) => Some(reason),
            _ => None,
        }
    }

    /// Builds and caches a pinned direct Metal 3/4 execution plan for this model, returning
    /// `Ok(None)` cleanly (and negatively caching once) if any weight uses an unsupported format.
    pub(super) fn resolve_direct_plan(
        &self,
        backend: &MlxBackend,
    ) -> Result<Option<Qwen4PlanDesc>, ModelError> {
        if !direct_qwen4_enabled() {
            return Ok(self.cache_direct_unsupported("disabled_by_env"));
        }
        if let Ok(guard) = self.direct_plan.lock() {
            match guard.as_ref() {
                Some(DirectQwen4Cache::Ready(plan)) => return Ok(Some((**plan).clone())),
                Some(DirectQwen4Cache::Unsupported(_)) => return Ok(None),
                None => {}
            }
        }
        let resolved = self.resolve_direct_plan_inner(backend)?;
        // Exotic shape declined Direct Metal on the `None -> Unsupported` transition: wire weights
        // once via libmlx's detached residency fallback since `load_with_options_and_mtp` skipped it.
        if resolved.is_none() && oxil_backend::oxil_metal::probe_caps().has_residency_set {
            self.register_resident_weights(backend);
        }
        Ok(resolved)
    }

    #[allow(clippy::too_many_lines)]
    fn resolve_direct_plan_inner(
        &self,
        backend: &MlxBackend,
    ) -> Result<Option<Qwen4PlanDesc>, ModelError> {
        if self.config.hidden_size == 0
            || !self.config.hidden_size.is_multiple_of(64)
            || self.config.vocab_size == 0
            || self.config.hc_count == 0
            || self.config.hc_count > 8
            || self.layers.is_empty()
        {
            return Ok(self.cache_direct_unsupported("unsupported_model_geometry"));
        }
        let Some(embed_tokens) =
            inspect_embedding(backend, &self.embed_tokens, self.config.hidden_size)?
        else {
            return Ok(self.cache_direct_unsupported("unsupported_embed_tokens"));
        };
        let Some(lm_head) = inspect_linear(backend, &self.lm_head)? else {
            return Ok(self.cache_direct_unsupported("unsupported_lm_head"));
        };
        if usize::try_from(lm_head.in_features).unwrap_or(0) != self.config.hidden_size
            || usize::try_from(lm_head.out_features).unwrap_or(0) != self.config.vocab_size
        {
            return Ok(self.cache_direct_unsupported("unsupported_lm_head_shape"));
        }

        let Some((_, act_dtype)) =
            inspect_tensor_aligned(backend, &self.hyper_connection_mixer.hc_norm)?
        else {
            return Ok(self.cache_direct_unsupported("unaligned_final_hc_norm"));
        };
        if act_dtype != 0 && act_dtype != 1 {
            return Ok(self.cache_direct_unsupported("unsupported_act_dtype"));
        }
        let Some(final_hc) = inspect_hc(backend, &self.hyper_connection_mixer, act_dtype)? else {
            return Ok(self.cache_direct_unsupported("unsupported_final_hc"));
        };

        let h = self.config.hidden_size;
        let hc = self.config.hc_count;
        let mut ple_count = 0usize;
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (Some(attn_hc), Some(mlp_hc)) = (
                inspect_hc(backend, &layer.attn_hc, act_dtype)?,
                inspect_hc(backend, &layer.mlp_hc, act_dtype)?,
            ) else {
                return Ok(self.cache_direct_unsupported("unsupported_layer_hc"));
            };
            let ple_desc = if let Some(ple) = layer.ple.as_ref() {
                ple_count += 1;
                if ple_count > 1 || ple.short_conv_state_len > 16 || ple.conv_dilation == 0 {
                    return Ok(self.cache_direct_unsupported("unsupported_ple_geometry"));
                }
                let (
                    Some(kv_proj),
                    Some((nk, key_norm_dt)),
                    Some((nq, query_norm_dt)),
                    Some((nc, conv_norm_dt)),
                    Some((cw, cw_dt)),
                ) = (
                    inspect_linear_parts(backend, &ple.kv_proj)?,
                    inspect_tensor_aligned(backend, &ple.norm_key)?,
                    inspect_tensor_aligned(backend, &ple.norm_query)?,
                    inspect_tensor_aligned(backend, &ple.norm_conv)?,
                    inspect_tensor_aligned(backend, &ple.conv1d_weight)?,
                )
                else {
                    return Ok(self.cache_direct_unsupported("unsupported_ple_weights"));
                };
                if key_norm_dt != act_dtype
                    || query_norm_dt != act_dtype
                    || conv_norm_dt != act_dtype
                    || cw_dt != act_dtype
                {
                    return Ok(self.cache_direct_unsupported("ple_dtype_mismatch"));
                }
                let k_size = ple.short_conv_state_len / ple.conv_dilation + 1;
                let grp = |t: &Tensor| -> u32 {
                    let elems: usize = t.shape().iter().product();
                    u32::try_from(if elems >= hc * h { hc } else { 1 }).unwrap_or(1)
                };
                Qwen4PleDesc {
                    present: true,
                    ple_embed_dim: u32::try_from(ple.ple_embed_dim).unwrap_or(0),
                    state_len: u32::try_from(ple.short_conv_state_len).unwrap_or(0),
                    kernel_size: u32::try_from(k_size).unwrap_or(1),
                    dilation: u32::try_from(ple.conv_dilation).unwrap_or(1),
                    kv_proj,
                    norm_key_buf: nk.mtl_buf,
                    norm_key_off: nk.offset,
                    norm_key_groups: grp(&ple.norm_key),
                    norm_query_buf: nq.mtl_buf,
                    norm_query_off: nq.offset,
                    norm_query_groups: grp(&ple.norm_query),
                    norm_conv_buf: nc.mtl_buf,
                    norm_conv_off: nc.offset,
                    norm_conv_groups: grp(&ple.norm_conv),
                    conv1d_w_buf: cw.mtl_buf,
                    conv1d_w_off: cw.offset,
                }
            } else {
                empty_ple_desc()
            };

            let (is_full_attn, gdn_desc, qsa_desc) = match &layer.attn_branch {
                AttentionBranch::Gdn(g) => {
                    if g.conv_kernel_size != 4
                        || g.head_k_dim != 128
                        || g.head_v_dim != 128
                        || g.num_k_heads == 0
                        || g.num_v_heads == 0
                        || !g.num_v_heads.is_multiple_of(g.num_k_heads)
                    {
                        return Ok(self.cache_direct_unsupported("unsupported_gdn_geometry"));
                    }
                    let (
                        Some(in_proj),
                        Some((cw, cw_dt)),
                        Some((al, al_dt)),
                        Some((db, db_dt)),
                        Some((nw, nw_dt)),
                        Some(out_proj),
                    ) = (
                        inspect_linear_parts(backend, &g.in_proj_all)?,
                        inspect_tensor_aligned(backend, &g.conv1d_weight)?,
                        inspect_tensor_aligned(backend, &g.a_log)?,
                        inspect_tensor_aligned(backend, &g.dt_bias)?,
                        inspect_tensor_aligned(backend, &g.norm_weight)?,
                        inspect_linear(backend, &g.out_proj)?,
                    )
                    else {
                        return Ok(self.cache_direct_unsupported("unsupported_gdn_weights"));
                    };
                    if cw_dt != act_dtype || db_dt != act_dtype || nw_dt != act_dtype || al_dt > 2 {
                        return Ok(self.cache_direct_unsupported("gdn_dtype_mismatch"));
                    }
                    (
                        false,
                        Qwen4GdnDesc {
                            num_k_heads: u32::try_from(g.num_k_heads).unwrap_or(0),
                            num_v_heads: u32::try_from(g.num_v_heads).unwrap_or(0),
                            head_dim: u32::try_from(g.head_k_dim).unwrap_or(128),
                            use_sigmoid_gate: g.use_sigmoid_gate,
                            a_log_dtype: al_dt,
                            in_proj_all: in_proj,
                            conv1d_w_buf: cw.mtl_buf,
                            conv1d_w_off: cw.offset,
                            a_log_buf: al.mtl_buf,
                            a_log_off: al.offset,
                            dt_bias_buf: db.mtl_buf,
                            dt_bias_off: db.offset,
                            norm_w_buf: nw.mtl_buf,
                            norm_w_off: nw.offset,
                            out_proj,
                        },
                        empty_qsa_desc(),
                    )
                }
                AttentionBranch::Full(fa) => {
                    if fa.rotary_dim != 64
                        || fa.num_heads == 0
                        || fa.num_kv_heads == 0
                        || !fa.num_heads.is_multiple_of(fa.num_kv_heads)
                        || fa.head_dim == 0
                        || fa.head_dim > 256
                        || !fa.head_dim.is_multiple_of(64)
                        || fa.indexer.n_heads == 0
                        || fa.indexer.n_heads > 8
                        || fa.indexer.head_dim != 128
                        || fa.indexer.compress_ratio != 4
                        || fa.indexer.block_topk == 0
                        || fa.indexer.block_topk > 512
                    {
                        return Ok(self.cache_direct_unsupported("unsupported_qsa_geometry"));
                    }
                    let (
                        Some(qkv_idx),
                        Some((qn, qnorm_dt)),
                        Some((kn, knorm_dt)),
                        Some((qiln, q_idx_dt)),
                        Some((kiln, k_idx_dt)),
                        Some(o_proj),
                    ) = (
                        inspect_linear_parts(backend, &fa.qkv_idx_proj)?,
                        inspect_tensor_aligned(backend, &fa.q_norm)?,
                        inspect_tensor_aligned(backend, &fa.k_norm)?,
                        inspect_tensor_aligned(backend, &fa.indexer.q_layernorm)?,
                        inspect_tensor_aligned(backend, &fa.indexer.k_layernorm)?,
                        inspect_linear(backend, &fa.o_proj)?,
                    )
                    else {
                        return Ok(self.cache_direct_unsupported("unsupported_qsa_weights"));
                    };
                    if qnorm_dt != act_dtype
                        || knorm_dt != act_dtype
                        || q_idx_dt != act_dtype
                        || k_idx_dt != act_dtype
                    {
                        return Ok(self.cache_direct_unsupported("qsa_dtype_mismatch"));
                    }
                    (
                        true,
                        empty_gdn_desc(),
                        Qwen4QsaDesc {
                            num_heads: u32::try_from(fa.num_heads).unwrap_or(0),
                            num_kv_heads: u32::try_from(fa.num_kv_heads).unwrap_or(0),
                            head_dim: u32::try_from(fa.head_dim).unwrap_or(0),
                            idx_heads: u32::try_from(fa.indexer.n_heads).unwrap_or(0),
                            idx_dim: u32::try_from(fa.indexer.head_dim).unwrap_or(128),
                            compress_ratio: u32::try_from(fa.indexer.compress_ratio).unwrap_or(4),
                            block_topk: u32::try_from(fa.indexer.block_topk).unwrap_or(512),
                            rope_theta: fa.rope_theta,
                            scale: fa.scale,
                            qkv_idx_proj: qkv_idx,
                            q_norm_buf: qn.mtl_buf,
                            q_norm_off: qn.offset,
                            k_norm_buf: kn.mtl_buf,
                            k_norm_off: kn.offset,
                            q_idx_ln_buf: qiln.mtl_buf,
                            q_idx_ln_off: qiln.offset,
                            k_idx_ln_buf: kiln.mtl_buf,
                            k_idx_ln_off: kiln.offset,
                            o_proj,
                        },
                    )
                }
            };

            let moe = &layer.mlp;
            let (Some((rt_gu, ne, gu_out, _)), Some((rt_dn, ne2, _, ni))) = (
                inspect_switch_weights(backend, &moe.switch_gate_up)?,
                inspect_switch_weights(backend, &moe.switch_down)?,
            ) else {
                return Ok(self.cache_direct_unsupported("unsupported_moe_switch_weights"));
            };
            let is_fitq_moe = rt_gu.kind == 2 && rt_dn.kind == 2;
            let is_std_moe = rt_gu.kind <= 1 && rt_dn.kind <= 1;
            let ni_ok = if is_fitq_moe {
                ni.is_multiple_of(16)
                    && ni.is_multiple_of(usize::try_from(rt_gu.rot_out.max(1)).unwrap_or(1))
            } else {
                ni.is_multiple_of(64)
            };
            if !(is_fitq_moe || is_std_moe)
                || ne != ne2
                || ne > 512
                || moe.top_k == 0
                || moe.top_k > 8
                || ne < moe.top_k
                || gu_out != 2 * ni
                || !ni_ok
            {
                return Ok(self.cache_direct_unsupported("unsupported_moe_geometry"));
            }
            let (has_packed_sg, router, sh_gate) =
                if let Some(rws) = moe.router_with_shgate.as_ref() {
                    let Some(r) = inspect_linear(backend, rws)? else {
                        return Ok(self.cache_direct_unsupported("unsupported_moe_router"));
                    };
                    (true, r, empty_linear_desc())
                } else {
                    let (Some(r), Some(sg)) = (
                        inspect_linear(backend, &moe.router)?,
                        inspect_linear(backend, &moe.shared_expert_gate)?,
                    ) else {
                        return Ok(self.cache_direct_unsupported("unsupported_moe_router"));
                    };
                    (false, r, sg)
                };
            if usize::try_from(router.in_features).unwrap_or(0) != h
                || usize::try_from(router.out_features).unwrap_or(0)
                    != ne + usize::from(has_packed_sg)
                || (!has_packed_sg
                    && (usize::try_from(sh_gate.in_features).unwrap_or(0) != h
                        || sh_gate.out_features != 1))
            {
                return Ok(self.cache_direct_unsupported("unsupported_moe_router_shape"));
            }
            let (Some(sh_gu), Some(sh_dn)) = (
                inspect_linear(backend, &moe.shared_gate_up)?,
                inspect_linear(backend, &moe.shared_down_proj)?,
            ) else {
                return Ok(self.cache_direct_unsupported("unsupported_moe_shared_expert"));
            };
            let sh_ni = usize::try_from(sh_dn.in_features).unwrap_or(0);
            let sh_ok = sh_ni > 0
                && usize::try_from(sh_gu.out_features).unwrap_or(0) == 2 * sh_ni
                && usize::try_from(sh_gu.in_features).unwrap_or(0) == h
                && usize::try_from(sh_dn.out_features).unwrap_or(0) == h;
            if !sh_ok
                || usize::try_from(rt_gu.in_features).unwrap_or(0) != h
                || usize::try_from(rt_dn.out_features).unwrap_or(0) != h
            {
                return Ok(self.cache_direct_unsupported("unsupported_moe_shared_shape"));
            }

            layers.push(Qwen4LayerDesc {
                is_full_attn,
                attn_hc,
                mlp_hc,
                ple: ple_desc,
                gdn: gdn_desc,
                qsa: qsa_desc,
                moe: Qwen4MoeDesc {
                    num_experts: u32::try_from(ne).unwrap_or(0),
                    top_k: u32::try_from(moe.top_k).unwrap_or(0),
                    intermediate_size: u32::try_from(ni).unwrap_or(0),
                    norm_topk_prob: moe.norm_topk_prob,
                    has_packed_sg,
                    router,
                    sh_gate,
                    rt_gate_up: rt_gu,
                    rt_down: rt_dn,
                    sh_gate_up: sh_gu,
                    sh_down: sh_dn,
                },
            });
        }

        let plan = Qwen4PlanDesc {
            hidden_size: u32::try_from(h).unwrap_or(0),
            hc_count: u32::try_from(hc).unwrap_or(0),
            vocab_size: u32::try_from(self.config.vocab_size).unwrap_or(0),
            rms_norm_eps: self.config.rms_norm_eps,
            act_is_f16: act_dtype == 1,
            embed_tokens,
            final_hc,
            lm_head,
            layers,
        };
        if let Ok(mut guard) = self.direct_plan.lock() {
            *guard = Some(DirectQwen4Cache::Ready(Box::new(plan.clone())));
        }
        Ok(Some(plan))
    }

    /// Read-only pre-validation across every cache layer before mutating any buffer on fallback.
    pub(super) fn validate_caches_readonly(
        &self,
        backend: &MlxBackend,
        cache: &Qwen4Cache,
        act_dt: u32,
    ) -> Result<bool, ModelError> {
        if self.layers.len() != cache.layers.len() {
            return Ok(false);
        }
        for (layer, slot) in self.layers.iter().zip(cache.layers.iter()) {
            match (&layer.attn_branch, slot) {
                (AttentionBranch::Gdn(_), LayerCache::Gdn(c)) => {
                    if let Some(st) = c.recurrent_state.as_ref()
                        && backend.inspect_metal_buf(st)?.dtype != 2
                    {
                        return Ok(false);
                    }
                    if let Some(cv) = c.conv_state.as_ref()
                        && backend.inspect_metal_buf(cv)?.dtype != act_dt
                    {
                        return Ok(false);
                    }
                    if layer.ple.is_some()
                        && let Some(pc) = c.ple_conv_state.as_ref()
                        && backend.inspect_metal_buf(pc)?.dtype != act_dt
                    {
                        return Ok(false);
                    }
                }
                (AttentionBranch::Full(fa), LayerCache::Attention(c)) => {
                    let is_tq4 = c.kv_mode == KvQuantMode::TurboQuant4;
                    if is_tq4 && (fa.head_dim != 256 || fa.num_heads != fa.num_kv_heads * 8) {
                        return Ok(false);
                    }
                    if c.offset > 0 {
                        if is_tq4 {
                            let (Some(kt), Some(vt)) = (c.k_tq4.as_ref(), c.v_tq4.as_ref()) else {
                                return Ok(false);
                            };
                            if backend.inspect_metal_buf(&kt.codes)?.dtype != 4
                                || backend.inspect_metal_buf(&vt.codes)?.dtype != 4
                                || backend.inspect_metal_buf(&kt.scales)?.dtype != 1
                                || backend.inspect_metal_buf(&vt.scales)?.dtype != 1
                            {
                                return Ok(false);
                            }
                        } else {
                            let (Some(k), Some(v)) = (c.keys.as_ref(), c.values.as_ref()) else {
                                return Ok(false);
                            };
                            if backend.inspect_metal_buf(k)?.dtype != act_dt
                                || backend.inspect_metal_buf(v)?.dtype != act_dt
                            {
                                return Ok(false);
                            }
                        }
                    }
                    if c.pooled_blocks > 0
                        && let Some(p) = c.pooled_index_keys.as_ref()
                        && backend.inspect_metal_buf(p)?.dtype != act_dt
                    {
                        return Ok(false);
                    }
                    if c.raw_index_tail_len > 0
                        && let Some(rt) = c.raw_index_tail.as_ref()
                        && backend.inspect_metal_buf(rt)?.dtype != act_dt
                    {
                        return Ok(false);
                    }
                }
                _ => return Ok(false),
            }
        }
        Ok(true)
    }
}
