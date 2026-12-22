//! Model-derived boot Metal shader warmup eliminating Request #1 JIT compilation stalls.
//!
//! Exercises 2-3 representative layers (`GDN`, `PLE`, `QSA`) directly against the loaded checkpoint's
//! resident weights so every `(bits, group_size, dtype, router_quant)` Metal specialization matches
//! both `oQ4e-mtp` and `lmstudio-4bit` (`< 0.5 s`, `< 20 MB` transient, cleared before returning).

use std::collections::HashSet;
use std::time::Instant;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::fitq::TrellisWarmupSig;
use crate::qwen4::cache::{AttentionLayerCache, GdnLayerCache, LayerCache};
use crate::qwen4::cache_tq4::{KvQuantMode, reserve_attention_cache};
use crate::qwen4::dflash::DFlash2DraftModel;
use crate::qwen4::dflash_config::DFlashTapMode;
use crate::qwen4::hyper_conn::GatedResidual;
use crate::qwen4::mtp::MtpDraftModel;
use crate::qwen4::{AttentionBranch, CaptureOptions, Qwen4DecoderLayer, Qwen4MoeModel};

const WARMUP_PREFILL_LEN: usize = 64;
const WARMUP_KV_CAP: usize = 128;

struct WarmupTransientGuard;

impl Drop for WarmupTransientGuard {
    fn drop(&mut self) {
        oxil_backend::oxil_metal::clear_transient_residency();
    }
}

impl Qwen4MoeModel {
    /// Pre-compiles Metal shaders for prefill (`L=16`), decode (`L=1`), optional `MTP` (`L=2`),
    /// optional `DFlash2` (`L=8` verify + `L=7` draft), and optional `ViT` (`1x2x2` patches).
    ///
    /// Returns the elapsed warmup duration in seconds after synchronizing and clearing MLX caches.
    pub fn warmup_serving_shaders(
        &self,
        backend: &MlxBackend,
        kv_mode: KvQuantMode,
        mtp: Option<&MtpDraftModel>,
        dflash: Option<&DFlash2DraftModel>,
    ) -> Result<f64, ModelError> {
        let t0 = Instant::now();
        let rep_indices = self.representative_layer_indices();
        if rep_indices.is_empty() {
            return Ok(0.0);
        }
        let mut slots = Vec::with_capacity(rep_indices.len());
        for &idx in &rep_indices {
            slots.push(self.new_layer_cache(backend, &self.layers[idx], kv_mode)?);
        }

        // 1. Prefill + capture (L=16): compiles HC prefill, GDN prep/update, QSA TQ4 MMA/pool,
        // PLE prefill, and MoE prefill against actual checkpoint weights.
        let prefill_toks = vec![TokenId(1); WARMUP_PREFILL_LEN];
        let mut hidden = self.embed_and_tile(backend, &prefill_toks)?;
        let mut pending: Option<(Tensor, Tensor)> = None;
        let opts = CaptureOptions {
            seam_tokens: WARMUP_PREFILL_LEN,
            capture_gdn: true,
        };
        let mut ev = backend.eval_batch();
        let mut keep = Vec::new();
        for (&idx, slot) in rep_indices.iter().zip(slots.iter_mut()) {
            let out = self.layers[idx].forward_capturing(
                backend,
                &hidden,
                pending,
                &prefill_toks,
                slot,
                opts,
                None,
            )?;
            hidden = out.hidden;
            pending = out.pending;
            if let Some(q) = out.qsa_cap {
                ev.push(&q.pre_rope_k);
                keep.push(q.pre_rope_k);
            }
            if let Some(g) = out.gdn_cap {
                let s0 = backend.gdn_zero_v_transition(
                    &g.k_full,
                    &g.g_full,
                    &g.beta_full,
                    &[0, 1],
                    None,
                    &[],
                )?;
                ev.push(&s0);
                keep.push(s0);
            }
        }
        if let Some((b, inj)) = pending {
            hidden = GatedResidual::inject(backend, &hidden, &b, &inj)?;
        }
        ev.push(&hidden);
        ev.eval()?;
        drop(keep);

        // 2. Decode (L=1): compiles HC L=1 (HAS_WRITE=0/1), GDN L=1, QSA SPLITS=32, MoE L=1,
        // PLE L=1, final mix_only_decode, lm_head L=1, and logits_tail_pruned.
        let tok1 = [TokenId(1)];
        let h1 = self.embed_and_tile(backend, &tok1)?;
        let (h1_out, p1) =
            self.warmup_decode_chain(backend, &rep_indices, &mut slots, &h1, &tok1)?;
        let m1_a = self
            .hyper_connection_mixer
            .mix_only_decode(backend, &h1_out, p1.as_ref())?;
        let m1_b = self
            .hyper_connection_mixer
            .mix_only_decode(backend, &h1_out, None)?;
        let logits1 = self.lm_head.forward(backend, &m1_a)?;
        let mut ev1 = backend.eval_batch();
        ev1.push(&m1_b);
        ev1.push(&logits1);
        ev1.eval()?;
        let _ = backend.logits_tail_pruned(&logits1, 14.0, 20)?;
        let _ = backend.argmax_last_token(&logits1)?;

        // 3. Optional Lightning MTP (L=2 verify + 1 draft step + qmv_q6_l2).
        if let Some(mtp_model) = mtp {
            self.warmup_mtp_path(backend, &rep_indices, &mut slots, kv_mode, mtp_model)?;
        }

        // 4. Optional DFlash2 (L=8 verify + HC L=8 + GDN multi + QSA SPLITS=8 + 5-layer draft).
        if let Some(df) = dflash {
            self.warmup_dflash_path(backend, &rep_indices, &mut slots, df)?;
        }
        // Always warm MLX `L=4` (`SEQ_CAP=4`) across representative layers so short cold prompts
        // (`L in 2..=8`) and Turn-2 hot-delta chunks never stall on MLX JIT (e.g. M1 Max 860ms TTFT).
        {
            let tok4 = [TokenId(1); 4];
            let mut h4 = self.embed_and_tile(backend, &tok4)?;
            let mut p4 = None;
            for (&idx, slot) in rep_indices.iter().zip(slots.iter_mut()) {
                let (nh, np) =
                    self.layers[idx].warmup_verify_step(backend, &h4, p4, &tok4, slot)?;
                h4 = nh;
                p4 = np;
            }
            let m4 = self
                .hyper_connection_mixer
                .mix_only_decode(backend, &h4, p4.as_ref())?;
            let logits4 = self.lm_head.forward(backend, &m4)?;
            backend.eval(&logits4)?;
        }

        // 5. Optional Direct Metal 3/4 PSO warmup (`Qwen4` L=1/L=8 + `DFlash2` 1-CB) so Request #1
        // never stalls on shader JIT inside `AdaptivePolicy` window #1.
        self.warmup_direct_metal_path(backend, kv_mode, mtp, dflash)?;

        // 6. Optional Vision Tower (1x2x2 patches = 1 merged token -> compiles all 27 ViT blocks).
        if let Some(vt) = self.vision_tower.as_ref() {
            let merge = vt.config().spatial_merge_size;
            let n_floats = merge * merge * vt.config().patch_elements();
            let zeros = vec![0.0f32; n_floats];
            let enc = vt.encode_patches(backend, &zeros, [1, merge, merge])?;
            backend.eval(&enc)?;
        }

        drop(slots);
        backend.synchronize()?;
        backend.clear_cache();
        Ok(t0.elapsed().as_secs_f64())
    }

    fn warmup_direct_metal_path(
        &self,
        backend: &MlxBackend,
        kv_mode: KvQuantMode,
        mtp: Option<&MtpDraftModel>,
        dflash: Option<&DFlash2DraftModel>,
    ) -> Result<(), ModelError> {
        let Some(plan) = self.resolve_direct_plan(backend)? else {
            // Still resolve DFlash2's plan so `/health` and boot logs accurately report whether
            // DFlash2 itself is direct-metal-ready or declined (e.g. `OXIL_NO_DIRECT_DFLASH=1`).
            if let Some(df) = dflash {
                let _ = df.resolve_direct_plan(self, backend)?;
            }
            return Ok(());
        };
        let act_is_f16 = plan.act_is_f16;
        let mut dc = self.new_cache_with_kv_mode(kv_mode);
        let mut df_ring = dflash.map(DFlash2DraftModel::new_ring);
        let mut direct_taps = None;
        // Declared AFTER `dc`, `df_ring`, and `direct_taps` so Rust LIFO drop order ALWAYS
        // clears Metal 4 transient residency BEFORE any warmup buffer is freed (even on `?`).
        let _warmup_res_guard = WarmupTransientGuard;
        let (tap_layers, tap_mode, tap_w) = match dflash {
            Some(df) => (
                df.config().target_layer_ids.as_slice(),
                df.tap_mode(),
                df.config().target_layer_ids.len() * self.config.hidden_size,
            ),
            None => (&[][..], DFlashTapMode::PostNextHcMix, 0usize),
        };
        let toks8 = [TokenId(1); 8];
        let lin8 = [-1i8, 0, 1, 2, 3, 4, 5, 6];
        if let Some(out) = self.try_forward_verify_direct(
            backend,
            &toks8,
            &lin8,
            &mut dc,
            tap_layers,
            tap_mode,
            true,
            mtp.is_some(),
        )? {
            direct_taps = self.commit_verify_direct(
                backend,
                &mut dc,
                &out.state,
                &[0, 1, 2, 3, 4, 5, 6, 7],
                tap_w,
                false,
            )?;
        }
        // Second L=8 call exercises greedy tile-argmax + `pooled_blocks > 0` QSA path.
        if let Some(out) = self.try_forward_verify_direct(
            backend, &toks8, &lin8, &mut dc, tap_layers, tap_mode, false, false,
        )? {
            let _ =
                self.commit_verify_direct(backend, &mut dc, &out.state, &[0, 1], tap_w, false)?;
        }
        // L=2 (MTP verify `m2_fast` / `argmax_m2`) + 4-node forked tree (`gdn_verify_tree`) + L=10
        // (`is_l16` / NAX `_l16` for 4/6/8-bit checkpoints like `oQ8e`).
        let toks2 = [TokenId(1); 2];
        if let Some(out) = self.try_forward_verify_direct(
            backend,
            &toks2,
            &[-1, 0],
            &mut dc,
            tap_layers,
            tap_mode,
            false,
            mtp.is_some(),
        )? {
            let _ = self.commit_verify_direct(backend, &mut dc, &out.state, &[0], tap_w, false)?;
        }
        let toks4 = [TokenId(1); 4];
        if let Some(out) = self.try_forward_verify_direct(
            backend,
            &toks4,
            &[-1, 0, 1, 0],
            &mut dc,
            tap_layers,
            tap_mode,
            false,
            false,
        )? {
            let _ = self.commit_verify_direct(backend, &mut dc, &out.state, &[0], tap_w, false)?;
        }
        if self.supports_direct_l16(backend, &dc) {
            let toks10 = [TokenId(1); 10];
            let lin10 = [-1i8, 0, 1, 2, 3, 4, 5, 6, 7, 8];
            if let Some(out) = self.try_forward_verify_direct(
                backend, &toks10, &lin10, &mut dc, tap_layers, tap_mode, false, false,
            )? {
                let _ =
                    self.commit_verify_direct(backend, &mut dc, &out.state, &[0], tap_w, false)?;
            }
        }
        // Single-token L=1 direct path warmup.
        let _ = self.try_forward_decode_one_direct(backend, TokenId(1), &mut dc, false)?;
        // Pre-compile sparse QSA selection & attention PSOs (`> 2K` contexts) + long-ctx split-K
        // DFlash2 ring attention PSOs (`>= 256` tokens) and persist the binary archive so the first
        // long-context cold decode never stalls on Metal JIT.
        oxil_backend::oxil_metal::qwen4_warmup_sparse(act_is_f16);
        if dflash.is_some() {
            oxil_backend::oxil_metal::dflash_warmup_long_ctx();
        }
        if let Some((df, ring)) = dflash.zip(df_ring.as_mut())
            && df.resolve_direct_plan(self, backend)?.is_some()
        {
            let raw_arg = direct_taps
                .as_ref()
                .map(|(_, raw, f16, n)| (*raw, *f16, *n));
            let _ = df.try_propose_block_direct_raw(
                self,
                backend,
                TokenId(1),
                ring,
                raw_arg,
                false,
                None,
                0.0,
                &[],
            )?;
        }
        Ok(())
    }

    pub(super) fn representative_layer_indices(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(3);
        if let Some(i) = self
            .layers
            .iter()
            .position(|l| matches!(l.attn_branch, AttentionBranch::Gdn(_)) && l.ple.is_none())
            .or_else(|| {
                self.layers
                    .iter()
                    .position(|l| matches!(l.attn_branch, AttentionBranch::Gdn(_)))
            })
        {
            out.push(i);
        }
        if let Some(i) = self.layers.iter().position(|l| l.ple.is_some())
            && !out.contains(&i)
        {
            out.push(i);
        }
        if let Some(i) = self
            .layers
            .iter()
            .position(|l| matches!(l.attn_branch, AttentionBranch::Full(_)))
            && !out.contains(&i)
        {
            out.push(i);
        }
        // Cover every distinct FITQ trellis / plain8 `(kind, code, rot_in, rot_out)` present in
        // deeper layers so neither Linear nor MoE PSOs collide or miss warmup.
        let mut seen: HashSet<TrellisWarmupSig> = HashSet::new();
        let mut layer_sigs = Vec::new();
        for &idx in &out {
            collect_layer_trellis_sigs(&self.layers[idx], &mut layer_sigs);
            seen.extend(layer_sigs.drain(..));
        }
        for (idx, layer) in self.layers.iter().enumerate() {
            if out.contains(&idx) {
                continue;
            }
            collect_layer_trellis_sigs(layer, &mut layer_sigs);
            let mut introduces_new = false;
            for sig in layer_sigs.drain(..) {
                if seen.insert(sig) {
                    introduces_new = true;
                }
            }
            if introduces_new {
                out.push(idx);
            }
        }
        out
    }

    fn new_layer_cache(
        &self,
        backend: &MlxBackend,
        layer: &Qwen4DecoderLayer,
        kv_mode: KvQuantMode,
    ) -> Result<LayerCache, ModelError> {
        match layer.attn_branch {
            AttentionBranch::Gdn(_) => Ok(LayerCache::Gdn(GdnLayerCache::default())),
            AttentionBranch::Full(_) => {
                let mut ac = AttentionLayerCache {
                    kv_mode,
                    ..AttentionLayerCache::default()
                };
                reserve_attention_cache(backend, &mut ac, &self.config, WARMUP_KV_CAP)?;
                Ok(LayerCache::Attention(ac))
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn warmup_decode_chain(
        &self,
        backend: &MlxBackend,
        indices: &[usize],
        slots: &mut [LayerCache],
        h_in: &Tensor,
        toks: &[TokenId],
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>), ModelError> {
        let mut h = h_in.clone();
        let mut pending = None;
        for (&idx, slot) in indices.iter().zip(slots.iter_mut()) {
            let (nh, np) =
                self.layers[idx].forward_decode_step(backend, &h, pending, toks, slot)?;
            h = nh;
            pending = np;
        }
        Ok((h, pending))
    }

    fn warmup_mtp_path(
        &self,
        backend: &MlxBackend,
        indices: &[usize],
        slots: &mut [LayerCache],
        kv_mode: KvQuantMode,
        mtp: &MtpDraftModel,
    ) -> Result<(), ModelError> {
        let toks2 = [TokenId(1), TokenId(2)];
        let mut h = self.embed_and_tile(backend, &toks2)?;
        let mut pending = None;
        for (&idx, slot) in indices.iter().zip(slots.iter_mut()) {
            let (nh, np) =
                self.layers[idx].warmup_verify_step(backend, &h, pending, &toks2, slot)?;
            h = nh;
            pending = np;
        }
        let m2_a = self
            .hyper_connection_mixer
            .mix_only_decode(backend, &h, pending.as_ref())?;
        let m2_b = self
            .hyper_connection_mixer
            .mix_only_decode(backend, &h, None)?;
        let logits2 = self.lm_head.forward(backend, &m2_a)?;
        let mut mtp_cache = mtp.new_cache(kv_mode);
        reserve_attention_cache(backend, &mut mtp_cache, &self.config, WARMUP_KV_CAP)?;
        let mtp_pre_toks = [TokenId(1); WARMUP_PREFILL_LEN];
        let h_pre = self.embed_and_tile(backend, &mtp_pre_toks)?;
        let mtp_pre = mtp.forward_hidden_step(
            backend,
            &h_pre,
            &mtp_pre_toks,
            &self.embed_tokens,
            &mut mtp_cache,
        )?;
        let h1 = self.embed_and_tile(backend, &[TokenId(1)])?;
        let (mtp_logits, _) =
            mtp.draft_step_logits(self, backend, &h1, &[TokenId(1)], &mut mtp_cache, false)?;
        let mut ev = backend.eval_batch();
        ev.push(&m2_b);
        ev.push(&logits2);
        ev.push(&mtp_pre);
        ev.push(&mtp_logits);
        ev.eval()?;
        Ok(())
    }

    fn warmup_dflash_path(
        &self,
        backend: &MlxBackend,
        indices: &[usize],
        slots: &mut [LayerCache],
        dflash: &DFlash2DraftModel,
    ) -> Result<(), ModelError> {
        let toks8 = [TokenId(1); 8];
        let mut h = self.embed_and_tile(backend, &toks8)?;
        let mut pending = None;
        for (&idx, slot) in indices.iter().zip(slots.iter_mut()) {
            let (nh, np) =
                self.layers[idx].warmup_verify_step(backend, &h, pending, &toks8, slot)?;
            h = nh;
            pending = np;
        }
        let m8_a = self
            .hyper_connection_mixer
            .mix_only_decode(backend, &h, pending.as_ref())?;
        let m8_b = self
            .hyper_connection_mixer
            .mix_only_decode(backend, &h, None)?;
        let logits8 = self.lm_head.forward(backend, &m8_a)?;
        let mut ev = backend.eval_batch();
        ev.push(&m8_b);
        ev.push(&logits8);
        ev.eval()?;

        let tap_w = i32::try_from(dflash.config().target_layer_ids.len() * self.config.hidden_size)
            .map_err(|_| ModelError::InvalidShape("DFlash2 tap width overflows i32".into()))?;
        let pre_len = i32::try_from(WARMUP_PREFILL_LEN)
            .map_err(|_| ModelError::InvalidShape("warmup prefill len overflows i32".into()))?;
        let taps_f32 = backend.zeros_f32(&[1, pre_len, tap_w])?;
        let taps_bf = backend.cast_bf16(&taps_f32)?;
        let mut ring = dflash.new_ring();
        dflash.append_context_hidden(backend, &taps_bf, &mut ring)?;
        let _ = dflash.propose_block(self, backend, TokenId(1), &ring, 0.0, &[])?;
        Ok(())
    }
}

fn collect_layer_trellis_sigs(layer: &Qwen4DecoderLayer, out: &mut Vec<TrellisWarmupSig>) {
    if let Some(ref ple) = layer.ple {
        ple.collect_trellis_signatures(out);
    }
    layer.attn_hc.collect_trellis_signatures(out);
    match layer.attn_branch {
        AttentionBranch::Gdn(ref gdn) => gdn.collect_trellis_signatures(out),
        AttentionBranch::Full(ref attn) => attn.collect_trellis_signatures(out),
    }
    layer.mlp_hc.collect_trellis_signatures(out);
    layer.mlp.collect_trellis_signatures(out);
}
