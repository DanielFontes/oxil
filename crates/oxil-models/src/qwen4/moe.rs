//! Qwen4 sparse `MoE` block with fused `gate+up` weights and `SwiGLU` Metal kernel.

use oxil_backend::{ComputeBackend, FitqMoeDecodeParams, MlxBackend, MoeDecodeWeights, Tensor};

use crate::ModelError;
use crate::config::{QuantizationMap, Qwen4MoeTextConfig};
use crate::fitq::TrellisWarmupSig;
use crate::weights::{LinearWeights, SwitchLinearWeights, WeightStore};
use crate::weights_fuse::{fuse_linears_along_rows, fuse_switch_linears_along_rows};

/// Sparse `MoE` block combining top-k routed experts with a sigmoid-gated shared expert.
pub struct SparseMoeLayer {
    pub(super) top_k: usize,
    pub(super) norm_topk_prob: bool,
    pub(super) router: LinearWeights,
    /// Optional fused `[router ; shared_expert_gate]` (`[NE + 1, H]`) for 1-launch L=3..=8 routing.
    pub(super) router_with_shgate: Option<LinearWeights>,
    /// Fused `[switch_mlp.gate_proj ; switch_mlp.up_proj]` (`[256, 1024, 256]` Q4 gs=64).
    pub(super) switch_gate_up: SwitchLinearWeights,
    pub(super) switch_down: SwitchLinearWeights,
    /// Fused `[shared_expert.gate_proj ; shared_expert.up_proj]` (`Q8 gs=128`).
    pub(super) shared_gate_up: LinearWeights,
    pub(super) shared_down_proj: LinearWeights,
    pub(super) shared_expert_gate: LinearWeights,
}

impl SparseMoeLayer {
    /// Returns `true` when routed experts use FITQ / `oQh` trellis weights (higher prefill MoE
    /// rotation scratch per token on tight unified-memory Macs).
    #[must_use]
    pub(super) const fn has_trellis_experts(&self) -> bool {
        matches!(
            self.switch_gate_up,
            SwitchLinearWeights::Trellis(_) | SwitchLinearWeights::TrellisMixed(_)
        )
    }

    /// Loads `mlp.*` weights and fuses `gate + up` projections for routed and shared experts.
    pub fn load(
        backend: &MlxBackend,
        store: &mut WeightStore,
        prefix: &str,
        config: &Qwen4MoeTextConfig,
        quant: &QuantizationMap,
    ) -> Result<Self, ModelError> {
        let fitq_experts_prefix = store.fitq_names().map(|n| {
            let trimmed = n.experts.trim_matches('.');
            let rel = trimmed.strip_prefix("mlp.").unwrap_or(trimmed);
            format!("{prefix}.{rel}")
        });
        let fused_experts_key = format!("{prefix}.experts.gate_up_proj");
        let prefused_switch_prefix = format!("{prefix}.switch_mlp.gate_up_proj");
        let (switch_gate_up, switch_down, eval_switch_gate_up) = if let Some(ref exp_prefix) =
            fitq_experts_prefix
            && store.has_fitq_routed_experts(exp_prefix)
        {
            let (gu, dn) = store.take_fitq_routed_experts(exp_prefix, config.num_experts)?;
            (gu, dn, false)
        } else if store.contains(&fused_experts_key) {
            let gu = store.take_switch_linear_dense(&fused_experts_key)?;
            let dn = store.take_switch_linear_dense(&format!("{prefix}.experts.down_proj"))?;
            (gu, dn, true)
        } else if store.has_linear(&prefused_switch_prefix) {
            let gu = store.take_switch_linear(&prefused_switch_prefix, quant)?;
            let dn = store.take_switch_linear(&format!("{prefix}.switch_mlp.down_proj"), quant)?;
            (gu, dn, true)
        } else {
            let switch_gate =
                store.take_switch_linear(&format!("{prefix}.switch_mlp.gate_proj"), quant)?;
            let switch_up =
                store.take_switch_linear(&format!("{prefix}.switch_mlp.up_proj"), quant)?;
            let gu = fuse_switch_linears_along_rows(backend, switch_gate, switch_up)?;
            let dn = store.take_switch_linear(&format!("{prefix}.switch_mlp.down_proj"), quant)?;
            (gu, dn, false)
        };

        let prefused_shared_prefix = format!("{prefix}.shared_expert.gate_up_proj");
        let (shared_gate_up, eval_shared_gate_up) = if store.has_linear(&prefused_shared_prefix) {
            (store.take_linear(&prefused_shared_prefix, quant)?, true)
        } else {
            let shared_gate =
                store.take_linear(&format!("{prefix}.shared_expert.gate_proj"), quant)?;
            let shared_up = store.take_linear(&format!("{prefix}.shared_expert.up_proj"), quant)?;
            (
                fuse_linears_along_rows(backend, vec![shared_gate, shared_up])?,
                false,
            )
        };

        let router = store.take_linear(&format!("{prefix}.gate"), quant)?;
        let shared_down_proj =
            store.take_linear(&format!("{prefix}.shared_expert.down_proj"), quant)?;
        let shared_expert_gate =
            store.take_linear(&format!("{prefix}.shared_expert_gate"), quant)?;
        let router_with_shgate = match (&router, &shared_expert_gate) {
            (LinearWeights::Dense(rw), LinearWeights::Dense(gw))
                if rw.shape().len() == 2
                    && gw.shape().len() == 2
                    && gw.shape().first() == Some(&1)
                    && rw.shape().get(1) == gw.shape().get(1) =>
            {
                let r_rows = rw.shape().first().copied().unwrap_or(0);
                let cols = rw.shape().get(1).copied().unwrap_or(0);
                let r_exp = u64::try_from(r_rows.saturating_mul(cols))
                    .ok()
                    .and_then(|n| n.checked_mul(2));
                let g_exp = u64::try_from(cols).ok().and_then(|n| n.checked_mul(2));
                let f_exp = u64::try_from(r_rows.saturating_add(1).saturating_mul(cols))
                    .ok()
                    .and_then(|n| n.checked_mul(2));
                if r_exp == Some(rw.nbytes().0) && g_exp == Some(gw.nbytes().0) {
                    let fw = backend.concat2(rw, gw, 0)?;
                    // Mixed BF16 + F16 promotes to FP32 (4 B/elem) in MLX; accept only lossless 2 B/elem!
                    if f_exp == Some(fw.nbytes().0) {
                        Some(LinearWeights::Dense(fw))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => match (
                router.as_quantized_affine(),
                shared_expert_gate.as_quantized_affine(),
            ) {
                (Some((rw, rs, rb, rbits, rgs)), Some((gw, gs, gb, gbits, ggs)))
                    if rbits == gbits && rgs == ggs =>
                {
                    let fw = backend.concat2(rw, gw, 0)?;
                    let fs = backend.concat2(rs, gs, 0)?;
                    let fb = backend.concat2(rb, gb, 0)?;
                    Some(LinearWeights::Quantized {
                        weight: fw,
                        scales: fs,
                        biases: Some(fb),
                        bits: rbits,
                        group_size: rgs,
                        mode: "affine".to_owned(),
                    })
                }
                _ => None,
            },
        };
        let mut ev = backend.eval_batch();
        if eval_switch_gate_up {
            switch_gate_up.push_eval(&mut ev);
        }
        if eval_shared_gate_up {
            shared_gate_up.push_eval(&mut ev);
        }
        router.push_eval(&mut ev);
        if let Some(ref rsg) = router_with_shgate {
            rsg.push_eval(&mut ev);
        }
        switch_down.push_eval(&mut ev);
        shared_down_proj.push_eval(&mut ev);
        shared_expert_gate.push_eval(&mut ev);
        ev.eval()?;

        Ok(Self {
            top_k: config.num_experts_per_tok,
            norm_topk_prob: config.norm_topk_prob,
            router,
            router_with_shgate,
            switch_gate_up,
            switch_down,
            shared_gate_up,
            shared_down_proj,
            shared_expert_gate,
        })
    }

    /// Runs sparse top-k expert routing and merges with the shared expert branch.
    ///
    /// Takes the 4-launch fused Metal decode kernel (binding `[:1]` one-expert views to avoid
    /// MLX's 50 MB command-buffer commits) whenever `B = 1, L = 1..=8` and weights are
    /// `{2, 3, 4, 5, 6, 8}`-bit affine.
    pub fn forward(&self, backend: &MlxBackend, x: &Tensor) -> Result<Tensor, ModelError> {
        let shape = x.shape();
        let batch_usize = shape.first().copied().unwrap_or(1);
        let seq_usize = shape.get(1).copied().unwrap_or(1);
        if shape.len() == 3
            && batch_usize == 1
            && (1..=2).contains(&seq_usize)
            && self.norm_topk_prob
            && let Some(fused_out) = self.try_forward_decode_fused(backend, x)?
        {
            return Ok(fused_out);
        }
        if shape.len() == 3
            && batch_usize == 1
            && (1..=8).contains(&seq_usize)
            && let Some(trellis_out) = self.try_forward_trellis_decode(backend, x)?
        {
            return Ok(trellis_out);
        }

        let top_k = i32::try_from(self.top_k)
            .map_err(|_| ModelError::InvalidShape("top_k overflows i32".into()))?;
        let total_routes = batch_usize * seq_usize * self.top_k;
        if batch_usize == 1
            && (3..=8).contains(&seq_usize)
            && self.norm_topk_prob
            && (16..=64).contains(&total_routes)
            && self.top_k <= 16
            && let Some(slab_out) = self.try_forward_grouped_l8(backend, x, top_k)?
        {
            return Ok(slab_out);
        }
        let router_logits = self.router.forward(backend, x)?;
        let num_experts = router_logits.shape().last().copied().unwrap_or(0);
        if batch_usize == 1
            && (3..=8).contains(&seq_usize)
            && self.norm_topk_prob
            && (24..=64).contains(&total_routes)
            && self.top_k <= 16
            && num_experts > 0
            && num_experts <= 4096
            && num_experts.is_multiple_of(128)
        {
            let (sorted_x, sorted_idx, inv_order, scores) =
                backend.moe_route_and_sort_small(x, &router_logits, top_k)?;
            let shared_gu = self.shared_gate_up.forward(backend, x)?;
            let shared_act = backend.swiglu_split(&shared_gu)?;
            let shared_out = self.shared_down_proj.forward(backend, &shared_act)?;
            let shared_gate_logit = self.shared_expert_gate.forward(backend, x)?;
            let gate_up = self
                .switch_gate_up
                .forward(backend, &sorted_x, &sorted_idx, true)?;
            let routed_act = backend.swiglu_split(&gate_up)?;
            let sorted_y = self
                .switch_down
                .forward(backend, &routed_act, &sorted_idx, true)?;
            return Ok(backend.moe_unsort_combine_prefill(
                &sorted_y,
                &inv_order,
                &scores,
                &shared_out,
                &shared_gate_logit,
            )?);
        }

        let gates = backend.softmax(&router_logits, -1, true)?;
        let indices = backend.topk_indices(&gates, top_k)?;
        let raw_scores = backend.take_along_axis(&gates, &indices, -1)?;
        let scores = if self.norm_topk_prob {
            let denom = backend.sum_axis(&raw_scores, -1, true)?;
            backend.div(&raw_scores, &denom)?
        } else {
            raw_scores
        };

        let shared_gu = self.shared_gate_up.forward(backend, x)?;
        let shared_act = backend.swiglu_split(&shared_gu)?;
        let shared_out = self.shared_down_proj.forward(backend, &shared_act)?;
        let shared_gate_logit = self.shared_expert_gate.forward(backend, x)?;

        if total_routes >= 24 || self.switch_gate_up.is_trellis() || self.switch_down.is_trellis() {
            let (sorted_x, sorted_idx, inv_order) =
                backend.moe_sort_tokens_with_inv(x, &indices)?;
            let gate_up = self
                .switch_gate_up
                .forward(backend, &sorted_x, &sorted_idx, true)?;
            let routed_act = backend.swiglu_split(&gate_up)?;
            let sorted_y = self
                .switch_down
                .forward(backend, &routed_act, &sorted_idx, true)?;
            return Ok(backend.moe_unsort_combine_prefill(
                &sorted_y,
                &inv_order,
                &scores,
                &shared_out,
                &shared_gate_logit,
            )?);
        }

        let x_exp = backend.expand_dims(&backend.expand_dims(x, -2)?, -3)?;
        let gate_up = self
            .switch_gate_up
            .forward(backend, &x_exp, &indices, false)?;
        let routed_act = backend.swiglu_split(&gate_up)?;
        let routed_out = backend.squeeze(
            &self
                .switch_down
                .forward(backend, &routed_act, &indices, false)?,
            -2,
        )?;

        let weighted = backend.mul(&routed_out, &backend.expand_dims(&scores, -1)?)?;
        let routed = backend.sum_axis(&weighted, -2, false)?;
        let shared_scale = backend.sigmoid(&shared_gate_logit)?;
        let shared = backend.mul(&shared_scale, &shared_out)?;

        Ok(backend.add(&routed, &shared)?)
    }

    fn try_forward_grouped_l8(
        &self,
        backend: &MlxBackend,
        x: &Tensor,
        top_k: i32,
    ) -> Result<Option<Tensor>, ModelError> {
        let valid_q = |bits: i32, gs: i32| {
            matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) && matches!(gs, 32 | 64 | 128)
        };
        let (
            Some((rgu_w, rgu_s, rgu_b, bits_r, gs_r)),
            Some((rdn_w, rdn_s, rdn_b, bits_rd, gs_rd)),
            Some((sgu_w, sgu_s, sgu_b, bits_s, gs_s)),
            Some((sdn_w, sdn_s, sdn_b, sh_dn_bits, sh_dn_gs)),
        ) = (
            self.switch_gate_up.as_quantized_affine(),
            self.switch_down.as_quantized_affine(),
            self.shared_gate_up.as_quantized_affine(),
            self.shared_down_proj.as_quantized_affine(),
        )
        else {
            return Ok(None);
        };
        if !valid_q(bits_r, gs_r)
            || !valid_q(bits_rd, gs_rd)
            || !valid_q(bits_s, gs_s)
            || !valid_q(sh_dn_bits, sh_dn_gs)
        {
            return Ok(None);
        }
        let h = x.shape().last().copied().unwrap_or(0);
        let ne = rgu_w.shape().first().copied().unwrap_or(0);
        let rgu_rows = rgu_w.shape().get(1).copied().unwrap_or(0);
        let sgu_rows = sgu_w.shape().first().copied().unwrap_or(0);
        let ni = rgu_rows / 2;
        let ns = sgu_rows / 2;
        let elems: usize = x.shape().iter().product();
        if h == 0
            || !h.is_multiple_of(512)
            || ne == 0
            || ne > 4096
            || !ne.is_multiple_of(128)
            || rgu_rows % 2 != 0
            || sgu_rows % 2 != 0
            || ni == 0
            || ni != ns
            || !ni.is_multiple_of(512)
            || u64::try_from(elems)
                .ok()
                .is_none_or(|n| x.nbytes().0 != n.saturating_mul(2))
        {
            return Ok(None);
        }
        let (router_logits, shared_gate_logit) = if let Some(ref rsg) = self.router_with_shgate {
            let packed = rsg.forward(backend, x)?;
            (packed.clone(), packed)
        } else {
            let rl = self.router.forward(backend, x)?;
            let sg = self.shared_expert_gate.forward(backend, x)?;
            (rl, sg)
        };
        let qspec = [
            bits_r, gs_r, bits_rd, gs_rd, bits_s, gs_s, sh_dn_bits, sh_dn_gs,
        ];
        Ok(Some(backend.moe_grouped_l8(
            x,
            &router_logits,
            &shared_gate_logit,
            rgu_w,
            rgu_s,
            rgu_b,
            rdn_w,
            rdn_s,
            rdn_b,
            sgu_w,
            sgu_s,
            sgu_b,
            sdn_w,
            sdn_s,
            sdn_b,
            top_k,
            &qspec,
        )?))
    }

    fn try_forward_decode_fused(
        &self,
        backend: &MlxBackend,
        x: &Tensor,
    ) -> Result<Option<Tensor>, ModelError> {
        let valid_q = |bits: i32, gs: i32| {
            matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) && matches!(gs, 32 | 64 | 128)
        };
        let (router_w, router_quant) = if let Some(w) = self.router.as_dense() {
            (w, None)
        } else if let Some((w, s, b, bits, gs)) = self.router.as_quantized_affine()
            && valid_q(bits, gs)
        {
            (w, Some((s, b, bits, gs)))
        } else {
            return Ok(None);
        };
        let (
            Some((rgu_w, rgu_s, rgu_b, rgu_bits, routed_gu_gs)),
            Some((rdn_w, rdn_s, rdn_b, rdn_bits, routed_dn_gs)),
            Some((sgu_w, sgu_s, sgu_b, sgu_bits, shared_gu_gs)),
            Some((sdn_w, sdn_s, sdn_b, sdn_bits, shared_dn_gs)),
            Some((gate_w, gate_s, gate_b, gate_bits, gate_group_size)),
        ) = (
            self.switch_gate_up.as_quantized_affine(),
            self.switch_down.as_quantized_affine(),
            self.shared_gate_up.as_quantized_affine(),
            self.shared_down_proj.as_quantized_affine(),
            self.shared_expert_gate.as_quantized_affine(),
        )
        else {
            return Ok(None);
        };
        if !valid_q(rgu_bits, routed_gu_gs)
            || !valid_q(rdn_bits, routed_dn_gs)
            || !valid_q(sgu_bits, shared_gu_gs)
            || !valid_q(sdn_bits, shared_dn_gs)
            || !valid_q(gate_bits, gate_group_size)
        {
            return Ok(None);
        }
        let ne = router_w.shape().first().copied().unwrap_or(0);
        let k = x.shape().last().copied().unwrap_or(0);
        let rgu_rows = rgu_w.shape().get(1).copied().unwrap_or(0);
        let sgu_rows = sgu_w.shape().first().copied().unwrap_or(0);
        let ni = rgu_rows / 2;
        let ns = sgu_rows / 2;
        let n = rdn_w.shape().get(1).copied().unwrap_or(0);
        let routed_align = if rdn_bits == 8 { 256 } else { 512 };
        let shared_align = if sdn_bits == 8 { 256 } else { 512 };
        let sh_split = if sdn_bits == 8 && ns >= 512 && ns % 512 == 0 {
            2
        } else {
            1
        };
        if ne == 0
            || ne > 4096
            || k == 0
            || rgu_rows % 2 != 0
            || sgu_rows % 2 != 0
            || ni == 0
            || ns == 0
            || n == 0
            || self.top_k == 0
            || self.top_k > ne
            || self.top_k + sh_split > 32
            || ne % 128 != 0
            || k % 512 != 0
            || ni % routed_align != 0
            || ns % shared_align != 0
            || n % 2 != 0
        {
            return Ok(None);
        }
        let top_k = i32::try_from(self.top_k)
            .map_err(|_| ModelError::InvalidShape("top_k overflows i32".into()))?;
        Ok(Some(backend.moe_decode_fused(
            x,
            &MoeDecodeWeights {
                router_w,
                router_quant,
                routed_gate_up_w: rgu_w,
                routed_gate_up_s: rgu_s,
                routed_gate_up_b: rgu_b,
                routed_down_w: rdn_w,
                routed_down_s: rdn_s,
                routed_down_b: rdn_b,
                shared_gate_up_w: sgu_w,
                shared_gate_up_s: sgu_s,
                shared_gate_up_b: sgu_b,
                shared_down_w: sdn_w,
                shared_down_s: sdn_s,
                shared_down_b: sdn_b,
                shared_gate_w: gate_w,
                shared_gate_s: gate_s,
                shared_gate_b: gate_b,
                top_k,
                bits_routed: rgu_bits,
                gs_routed: routed_gu_gs,
                bits_routed_down: rdn_bits,
                gs_routed_down: routed_dn_gs,
                bits_shared: sgu_bits,
                gs_shared: shared_gu_gs,
                bits_shared_down: sdn_bits,
                gs_shared_down: shared_dn_gs,
                bits_gate: gate_bits,
                gs_gate: gate_group_size,
            },
        )?))
    }

    fn try_forward_trellis_decode(
        &self,
        backend: &MlxBackend,
        x: &Tensor,
    ) -> Result<Option<Tensor>, ModelError> {
        let (Some((ne_gu, gate_up)), Some((ne_dn, down))) = (
            self.switch_gate_up.as_trellis_switch_proj(),
            self.switch_down.as_trellis_switch_proj(),
        ) else {
            return Ok(None);
        };
        if ne_gu != ne_dn
            || self.top_k == 0
            || self.top_k > 16
            || self.top_k > ne_gu
            || !down
                .in_features
                .is_multiple_of(usize::try_from(gate_up.rot_out).unwrap_or(1))
        {
            return Ok(None);
        }
        let router_logits = self.router.forward(backend, x)?;
        let shared_gu = self.shared_gate_up.forward(backend, x)?;
        let shared_act = backend.swiglu_split(&shared_gu)?;
        let shared_out = self.shared_down_proj.forward(backend, &shared_act)?;
        let shared_gate_logit = self.shared_expert_gate.forward(backend, x)?;
        let out = backend.fitq_trellis_moe_routed_decode(
            x,
            &FitqMoeDecodeParams {
                num_experts: ne_gu,
                top_k: self.top_k,
                norm_topk_prob: self.norm_topk_prob,
                router_logits: &router_logits,
                shared_out: &shared_out,
                shared_gate_logit: &shared_gate_logit,
                gate_up,
                down,
            },
        )?;
        Ok(Some(out))
    }

    pub(super) fn register_resident(&self, backend: &MlxBackend) {
        self.router.register_resident(backend);
        if let Some(packed) = &self.router_with_shgate {
            packed.register_resident(backend);
        }
        self.switch_gate_up.register_resident(backend);
        self.switch_down.register_resident(backend);
        self.shared_gate_up.register_resident(backend);
        self.shared_down_proj.register_resident(backend);
        self.shared_expert_gate.register_resident(backend);
    }

    pub(super) fn collect_trellis_signatures(&self, out: &mut Vec<TrellisWarmupSig>) {
        self.router.collect_trellis_signatures(out);
        self.switch_gate_up.collect_trellis_signatures(out);
        self.switch_down.collect_trellis_signatures(out);
        self.shared_gate_up.collect_trellis_signatures(out);
        self.shared_down_proj.collect_trellis_signatures(out);
        self.shared_expert_gate.collect_trellis_signatures(out);
    }
}
