//! Ragged packed multi-stream prefill (`forward_prefill_packed_batch`) for continuous batching.
//!
//! Packs `B` independent ragged prompt (or post-`HYPIC` suffix) slices end-to-end into a single
//! `[1, sum(T_b), ...]` sequence with zero padding so `embed_tokens`, `PLE kv_proj`, `HC`,
//! `GDN in/out`, `QSA qkv/o`, `MoE` (35B weights!), and `lm_head` read weights ONCE across all
//! `B` streams while per-stream stateful slices (`PLE conv1d`, `GDN`, `QSA`) remain mathematically
//! identical to sequential [`Qwen4MoeModel::forward`].

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TensorShape, TokenId};

use crate::ModelError;
use crate::qwen4::cache::{AttentionLayerCache, GdnLayerCache, LayerCache, Qwen4Cache};
use crate::qwen4::hyper_conn::GatedResidual;
use crate::qwen4::mtp::to_i32;
use crate::qwen4::{AttentionBranch, Qwen4MoeModel};

impl Qwen4MoeModel {
    /// Returns the RAM-tiered maximum packed prefill token count per GPU pass.
    /// High-RAM Macs (`>= 96 GiB` working set: 128–512 GB Max/Ultra) allow `4,096` tokens so
    /// 32x 128-token uncached bursts land in a single packed prefill wave.
    #[must_use]
    pub fn prefill_pack_token_cap(&self, backend: &MlxBackend) -> usize {
        const HIGH_RAM_WS: u64 = 96 * 1024 * 1024 * 1024;
        let base = self.live_prefill_step_tokens(backend);
        if crate::qwen4::hypic_ops::prefill_step_tokens_override().is_none()
            && backend.recommended_working_set_bytes().as_bytes() >= HIGH_RAM_WS
        {
            base.max(4_096)
        } else {
            base
        }
    }

    /// Runs ragged packed prefill across `B` independent streams (`token_slices[b]` advances
    /// `caches[b]`), returning evaluated `[B, vocab_size]` last-token logits.
    ///
    /// Every stream's resulting cache and last-token logits match running [`Self::forward`]
    /// sequentially while amortizing all 40 layers' dense + MoE weight reads across the batch.
    pub fn forward_prefill_packed_batch(
        &self,
        backend: &MlxBackend,
        token_slices: &[&[TokenId]],
        caches: &mut [&mut Qwen4Cache],
    ) -> Result<Tensor, ModelError> {
        let batch_size = token_slices.len();
        if batch_size == 0 || caches.len() != batch_size {
            return Err(ModelError::InvalidShape(format!(
                "forward_prefill_packed_batch mismatch: slices={batch_size}, caches={}",
                caches.len()
            )));
        }
        if batch_size == 1 {
            let lg = self.forward(backend, token_slices[0], caches[0])?;
            let vocab = to_i32(self.config.vocab_size)?;
            let row = backend.reshape(&lg, &[1, vocab])?;
            let mut ev = backend.eval_batch();
            ev.push(&row);
            caches[0].push_to_eval_batch(&mut ev);
            ev.eval()?;
            return Ok(row);
        }

        let mut lengths = Vec::with_capacity(batch_size);
        let mut last_positions = Vec::with_capacity(batch_size);
        let mut total_t = 0usize;
        for (b, slice) in token_slices.iter().enumerate() {
            if slice.is_empty() {
                return Err(ModelError::InvalidShape(format!(
                    "forward_prefill_packed_batch: empty token slice at stream {b}"
                )));
            }
            if caches[b].layers.len() != self.layers.len() {
                return Err(ModelError::InvalidShape(format!(
                    "forward_prefill_packed_batch: cache layer count mismatch at stream {b}"
                )));
            }
            lengths.push(slice.len());
            total_t += slice.len();
            last_positions.push(to_i32(total_t - 1)?);
        }

        let mut packed_tokens = Vec::with_capacity(total_t);
        for slice in token_slices {
            packed_tokens.extend_from_slice(slice);
        }

        let mut hidden = self.embed_and_tile(backend, &packed_tokens)?;
        let mut pending: Option<(Tensor, Tensor)> = None;

        for (li, layer) in self.layers.iter().enumerate() {
            let base = if let Some(ple) = layer.ple.as_ref() {
                let materialized = match pending.take() {
                    Some((branch, inj)) => GatedResidual::inject(backend, &hidden, &branch, &inj)?,
                    None => hidden.clone(),
                };
                let mut gdn_caches = collect_gdn_caches_at(caches, li)?;
                let delta = ple.forward_packed_batch(
                    backend,
                    &materialized,
                    token_slices,
                    &mut gdn_caches,
                )?;
                backend.add(&materialized, &delta)?
            } else {
                hidden.clone()
            };

            let (h_after_prev, attn_prep) = match pending {
                Some((branch, inj)) => layer
                    .attn_hc
                    .prepare_with_inject(backend, &base, &branch, &inj)?,
                None => (base.clone(), layer.attn_hc.prepare(backend, &base)?),
            };

            let attn_out = match &layer.attn_branch {
                AttentionBranch::Gdn(gdn) => {
                    let mut gdn_caches = collect_gdn_caches_at(caches, li)?;
                    gdn.forward_packed_batch(
                        backend,
                        &attn_prep.mixed_input,
                        &lengths,
                        &mut gdn_caches,
                    )?
                }
                AttentionBranch::Full(fa) => {
                    let mut attn_caches = collect_attn_caches_at(caches, li)?;
                    fa.forward_packed_batch(
                        backend,
                        &attn_prep.mixed_input,
                        &lengths,
                        &mut attn_caches,
                    )?
                }
            };

            let (after_attn, mlp_prep) = layer.mlp_hc.prepare_with_inject(
                backend,
                &h_after_prev,
                &attn_out,
                &attn_prep.injection_weights,
            )?;
            let mlp_out = layer.mlp.forward(backend, &mlp_prep.mixed_input)?;
            hidden = after_attn;
            pending = Some((mlp_out, mlp_prep.injection_weights));
        }

        // Gather ONLY the `B` final-token positions before final HC inject/mix + `lm_head`.
        let idx_t =
            backend.tensor_from_i32(&last_positions, &TensorShape::new(vec![batch_size]))?;
        let last_hidden = backend.take_axis(&hidden, &idx_t, 1)?;
        let last_final = match pending {
            Some((branch, inj)) => {
                let last_branch = backend.take_axis(&branch, &idx_t, 1)?;
                let last_inj = backend.take_axis(&inj, &idx_t, 1)?;
                GatedResidual::inject(backend, &last_hidden, &last_branch, &last_inj)?
            }
            None => last_hidden,
        };
        let mixed = self.hyper_connection_mixer.mix_only(backend, &last_final)?;
        let logits_3d = self.lm_head.forward(backend, &mixed)?;
        let vocab = to_i32(self.config.vocab_size)?;
        let logits_2d = backend.reshape(&logits_3d, &[to_i32(batch_size)?, vocab])?;

        // One batched MLX graph evaluation across final logits and ALL `B` live stream caches.
        let mut ev = backend.eval_batch();
        ev.push(&logits_2d);
        for cache in caches.iter() {
            cache.push_to_eval_batch(&mut ev);
        }
        ev.eval()?;
        Ok(logits_2d)
    }
}

fn collect_gdn_caches_at<'a>(
    caches: &'a mut [&mut Qwen4Cache],
    li: usize,
) -> Result<Vec<&'a mut GdnLayerCache>, ModelError> {
    let mut out = Vec::with_capacity(caches.len());
    for cache in caches.iter_mut() {
        match cache.layers.get_mut(li) {
            Some(LayerCache::Gdn(g)) => out.push(g),
            _ => {
                return Err(ModelError::InvalidShape(format!(
                    "expected GDN cache slot at layer {li}"
                )));
            }
        }
    }
    Ok(out)
}

fn collect_attn_caches_at<'a>(
    caches: &'a mut [&mut Qwen4Cache],
    li: usize,
) -> Result<Vec<&'a mut AttentionLayerCache>, ModelError> {
    let mut out = Vec::with_capacity(caches.len());
    for cache in caches.iter_mut() {
        match cache.layers.get_mut(li) {
            Some(LayerCache::Attention(a)) => out.push(a),
            _ => {
                return Err(ModelError::InvalidShape(format!(
                    "expected attention cache slot at layer {li}"
                )));
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use oxil_backend::{TokenId, require_metal_backend};

    use crate::qwen4::oracle_tests::build_mini_affine_qwen4_layers;
    use crate::qwen4::{
        KvQuantMode, Qwen4LoadOptions, Qwen4MoeModel, ResolvedPleBacking, ResolvedVisionMode,
        compute_logit_oracle_metrics,
    };

    #[test]
    fn packed_prefill_ragged_mixed_cold_warm_and_kv_matches_sequential()
    -> Result<(), Box<dyn std::error::Error>> {
        let _guard = crate::qwen4::direct_target::DIRECT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let backend = require_metal_backend!();
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let dir = std::env::temp_dir().join(format!("oxil_packed_prefill_{stamp}"));
        build_mini_affine_qwen4_layers(&backend, &dir, 8)?;

        let model = Qwen4MoeModel::load_with_options(
            &dir,
            Qwen4LoadOptions {
                ple_backing: ResolvedPleBacking::Ram,
                ple_row_cache_bytes: 1024 * 1024,
                vision_mode: ResolvedVisionMode::Off,
            },
        )?;

        // 6 ragged streams: cold BF16, cold TQ4, warm offset=12 BF16 (len=1 & len=7),
        // warm offset=17 TQ4 (len=3 & len=13) — covering `l_seq in 1..=3` GDN conv edge cases!
        let specs: [(usize, usize, KvQuantMode); 6] = [
            (0, 5, KvQuantMode::Bf16),
            (0, 11, KvQuantMode::TurboQuant4),
            (12, 1, KvQuantMode::Bf16),
            (12, 7, KvQuantMode::Bf16),
            (17, 3, KvQuantMode::TurboQuant4),
            (17, 13, KvQuantMode::TurboQuant4),
        ];

        let mut ref_caches = Vec::with_capacity(specs.len());
        let mut pack_caches = Vec::with_capacity(specs.len());
        let mut suffixes: Vec<Vec<TokenId>> = Vec::with_capacity(specs.len());
        for (i, &(prefix_len, suffix_len, kv_mode)) in specs.iter().enumerate() {
            let mut c_r =
                model.new_cache_reserved(&backend, kv_mode, prefix_len + suffix_len + 8)?;
            let mut c_p =
                model.new_cache_reserved(&backend, kv_mode, prefix_len + suffix_len + 8)?;
            if prefix_len > 0 {
                let prefix: Vec<TokenId> = (0..prefix_len)
                    .map(|j| TokenId(u32::try_from((i * 19 + j * 5 + 3) % 120 + 1).unwrap_or(1)))
                    .collect();
                let _ = model.forward(&backend, &prefix, &mut c_r)?;
                let _ = model.forward(&backend, &prefix, &mut c_p)?;
                c_r.materialize(&backend)?;
                c_p.materialize(&backend)?;
            }
            let suffix: Vec<TokenId> = (0..suffix_len)
                .map(|j| TokenId(u32::try_from((i * 31 + j * 11 + 7) % 120 + 1).unwrap_or(1)))
                .collect();
            ref_caches.push(c_r);
            pack_caches.push(c_p);
            suffixes.push(suffix);
        }

        let slices: Vec<&[TokenId]> = suffixes.iter().map(Vec::as_slice).collect();
        let mut pack_refs: Vec<&mut crate::qwen4::Qwen4Cache> = pack_caches.iter_mut().collect();
        let packed_logits =
            model.forward_prefill_packed_batch(&backend, &slices, &mut pack_refs)?;
        let vocab = i32::try_from(packed_logits.shape()[1])?;

        for b in 0..specs.len() {
            let ref_lg = model.forward(&backend, &suffixes[b], &mut ref_caches[b])?;
            let r = i32::try_from(b)?;
            let row = backend.slice(&packed_logits, &[r, 0], &[r + 1, vocab])?;
            let row_3d = backend.reshape(&row, &[1, 1, vocab])?;
            let m = compute_logit_oracle_metrics(&backend, &row_3d, &ref_lg)?;
            let is_tq4 = specs[b].2 == KvQuantMode::TurboQuant4;
            let (kl_lim, diff_lim) = if is_tq4 { (2e-4, 6e-2) } else { (6e-5, 3e-2) };
            assert!(
                m.kl_fwd < kl_lim
                    && m.max_abs_logit_diff < diff_lim
                    && (m.top1_match || m.top5_overlap >= 4),
                "packed prefill stream={b} spec={:?} diverged: {m:?}",
                specs[b]
            );

            // Also verify 1 subsequent decode step on each cache to prove zero state drift!
            let next_tok = TokenId(u32::try_from(b).unwrap_or(0) * 17 + 9);
            let ref_dec = model.forward_decode_one(&backend, next_tok, &mut ref_caches[b])?;
            let pack_dec = model.forward_decode_one(&backend, next_tok, &mut pack_caches[b])?;
            let dm = compute_logit_oracle_metrics(&backend, &pack_dec, &ref_dec)?;
            assert!(
                dm.kl_fwd < kl_lim
                    && dm.max_abs_logit_diff < diff_lim
                    && (dm.top1_match || dm.top5_overlap >= 4),
                "post-packed decode stream={b} spec={:?} diverged: {dm:?}",
                specs[b]
            );
        }

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
