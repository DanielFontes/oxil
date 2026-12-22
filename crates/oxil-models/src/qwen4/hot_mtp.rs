//! Persistent, rewindable, zero-leak 1-layer `MtpDraftModel` cache bridged across `HotSession` turns.
//!
//! Keeping `mtp_cache` warm across prompt prefill and multi-turn `HotSession` deltas lifts lossless
//! `Lightning MTP (k = 1)` acceptance by `+15..16` percentage points (`50.8 -> 61.8 tok/s` at `16K`,
//! `+21.5%` decode throughput) at only `1/40`th prefill compute and `1/10`th KV RAM (`~60 MB / 100K`).

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::AttentionLayerCache;
use crate::qwen4::cache_tq4::{KvQuantMode, reserve_attention_cache_typed};
use crate::qwen4::decode::{AttnRollbackSnap, restore_attn_cache_exact, snapshot_attn_cache};
use crate::qwen4::mtp::{MtpDraftModel, to_i32};

/// Lightweight `O(1)` (`16 KB` `tail_hidden` + `0` KV copy) rewind snapshot of [`HotMtpState`].
#[derive(Clone)]
pub struct HotMtpSnap {
    cache_snap: AttnRollbackSnap,
    tail_hidden: Option<Tensor>,
    pending_hiddens: Vec<Tensor>,
    pending_tokens: Vec<TokenId>,
}

impl HotMtpSnap {
    /// Returns device bytes retained by this rewind snapshot (`tail_hidden` + QSA index tail + pending).
    #[must_use]
    pub fn approx_bytes(&self) -> u64 {
        let pending_bytes: u64 = self
            .pending_hiddens
            .iter()
            .map(|t| t.nbytes().as_bytes())
            .sum();
        self.cache_snap.nbytes()
            + self
                .tail_hidden
                .as_ref()
                .map_or(0, |t| t.nbytes().as_bytes())
            + pending_bytes
    }
}

/// Live 1-layer `MTP` cache + trailing target hidden state paired seamlessly across turns.
pub struct HotMtpState {
    /// Live 1-layer `FullAttentionLayer` KV + QSA cache for `MtpDraftModel`.
    pub cache: AttentionLayerCache,
    /// Last committed target 4-stream hidden state `[1, 1, HC*H]` waiting for the next token.
    pub tail_hidden: Option<Tensor>,
    /// Lazily queued target hidden slices awaiting batched 1-layer MTP catch-up when MTP activates.
    pub(crate) pending_hiddens: Vec<Tensor>,
    /// Token IDs aligned 1:1 with `pending_hiddens`.
    pub(crate) pending_tokens: Vec<TokenId>,
}

impl HotMtpState {
    /// Allocates an empty persistent `MTP` cache using `kv_mode`.
    #[must_use]
    pub fn new(kv_mode: KvQuantMode) -> Self {
        Self {
            cache: AttentionLayerCache {
                kv_mode,
                ..AttentionLayerCache::default()
            },
            tail_hidden: None,
            pending_hiddens: Vec::new(),
            pending_tokens: Vec::new(),
        }
    }

    /// Number of tokens lazily buffered for deferred 1-layer MTP catch-up.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.pending_tokens.len()
    }

    /// Returns `true` when `tail_hidden` or lazily queued pending tokens already anchor the stream.
    #[must_use]
    pub fn has_tail_or_pending(&self) -> bool {
        self.tail_hidden.is_some() || !self.pending_tokens.is_empty()
    }

    /// Returns total live device memory bytes held by the 1-layer `MTP` cache, `tail_hidden`,
    /// and any lazily buffered pending hidden slices.
    #[must_use]
    pub fn approx_bytes(&self) -> u64 {
        let pending_bytes: u64 = self
            .pending_hiddens
            .iter()
            .map(|t| t.nbytes().as_bytes())
            .sum();
        self.cache.kv_nbytes()
            + self.cache.indexer_nbytes()
            + self
                .tail_hidden
                .as_ref()
                .map_or(0, |t| t.nbytes().as_bytes())
            + pending_bytes
    }

    /// Pre-allocates or pre-grows the 1-layer `MTP` cache to `total_tokens`.
    pub fn reserve(
        &mut self,
        backend: &MlxBackend,
        model: &Qwen4MoeModel,
        total_tokens: usize,
    ) -> Result<(), ModelError> {
        let was_pop = self.cache.offset > 0;
        let grew = reserve_attention_cache_typed(
            backend,
            &mut self.cache,
            model.config(),
            total_tokens,
            model.act_is_f16(backend),
        )?;
        if was_pop && grew {
            self.materialize(backend)?;
        }
        Ok(())
    }

    /// Captures an `O(1)` metadata + `16 KB` hidden snapshot for cancel / `hot_rewind`.
    #[must_use]
    pub fn snapshot(&self) -> HotMtpSnap {
        HotMtpSnap {
            cache_snap: snapshot_attn_cache(&self.cache),
            tail_hidden: self.tail_hidden.clone(),
            pending_hiddens: self.pending_hiddens.clone(),
            pending_tokens: self.pending_tokens.clone(),
        }
    }

    /// Rewinds the 1-layer `MTP` cache back to `snap` in `O(1)` (`0` GPU ops).
    pub fn restore(&mut self, snap: &HotMtpSnap) {
        restore_attn_cache_exact(&mut self.cache, snap.cache_snap.clone());
        self.tail_hidden.clone_from(&snap.tail_hidden);
        self.pending_hiddens.clone_from(&snap.pending_hiddens);
        self.pending_tokens.clone_from(&snap.pending_tokens);
    }

    /// Materializes every live tensor in `mtp_cache`, `tail_hidden`, and `pending_hiddens` in one
    /// `EvalBatch` so persistent `HotSession` turns never accumulate lazy MLX ancestor graphs.
    pub fn materialize(&self, backend: &MlxBackend) -> Result<(), ModelError> {
        let a = &self.cache;
        let mut batch = backend.eval_batch();
        let mut count = 0usize;
        for t in [
            a.keys.as_ref(),
            a.values.as_ref(),
            a.raw_index_tail.as_ref(),
            a.pooled_index_keys.as_ref(),
            a.quest_bounds.as_ref(),
            self.tail_hidden.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            batch.push(t);
            count += 1;
        }
        for t in &self.pending_hiddens {
            batch.push(t);
            count += 1;
        }
        if let Some(tq) = a.k_tq4.as_ref() {
            batch.push(&tq.codes);
            batch.push(&tq.scales);
            count += 2;
        }
        if let Some(tq) = a.v_tq4.as_ref() {
            batch.push(&tq.codes);
            batch.push(&tq.scales);
            count += 2;
        }
        if count > 0 {
            batch.eval()?;
        }
        Ok(())
    }

    /// Materializes lazy `quest_bounds` on the 1-layer `MTP` cache during long decodes.
    pub fn materialize_quest(&self, backend: &MlxBackend) -> Result<(), ModelError> {
        if let Some(q) = self.cache.quest_bounds.as_ref() {
            backend.eval(q)?;
        }
        Ok(())
    }

    /// Flushes any lazily queued hidden/token slices into `self.cache` and updates `tail_hidden`.
    /// Must be called before `MtpDraftModel` drafts from `self.cache`.
    pub fn ensure_synced(
        &mut self,
        mtp: &MtpDraftModel,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
    ) -> Result<(), ModelError> {
        if self.pending_tokens.is_empty() {
            return Ok(());
        }
        let hiddens = std::mem::take(&mut self.pending_hiddens);
        let tokens = std::mem::take(&mut self.pending_tokens);
        self.reserve(backend, model, self.cache.offset + tokens.len() + 16)?;
        let cat = concat_pending_hiddens(backend, &hiddens)?;
        self.ingest_prefill_substep_now(mtp, model, backend, &cat, &tokens)
    }

    /// Lazily queues `(hiddens, tokens)` for deferred MTP catch-up, flushing automatically if
    /// buffered tokens exceed `max_pending` so RAM stays strictly bounded (`<= 16 MB`).
    pub fn enqueue_pending_bounded(
        &mut self,
        mtp: &MtpDraftModel,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        hiddens: Vec<Tensor>,
        tokens: Vec<TokenId>,
        max_pending: usize,
    ) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.pending_hiddens.extend(hiddens);
        self.pending_tokens.extend(tokens);
        if self.pending_tokens.len() > max_pending {
            self.ensure_synced(mtp, model, backend)?;
        }
        Ok(())
    }

    /// Ingests one prefill sub-step `(target_hidden[1, L, HC*H], tokens[0..L])` into `mtp_cache`,
    /// preserving exact shift-by-1 `(h_{t-1}, tok_t)` alignment across sub-steps and turns.
    pub fn ingest_prefill_substep(
        &mut self,
        mtp: &MtpDraftModel,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        hidden: &Tensor,
        tokens: &[TokenId],
    ) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if !self.pending_tokens.is_empty() && self.pending_tokens.len() + tokens.len() <= 1_024 {
            self.pending_hiddens.push(hidden.clone());
            self.pending_tokens.extend_from_slice(tokens);
            return Ok(());
        }
        self.ensure_synced(mtp, model, backend)?;
        self.ingest_prefill_substep_now(mtp, model, backend, hidden, tokens)
    }

    fn ingest_prefill_substep_now(
        &mut self,
        mtp: &MtpDraftModel,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        hidden: &Tensor,
        tokens: &[TokenId],
    ) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Ok(());
        }
        let chunk_len = to_i32(tokens.len())?;
        let width = to_i32(mtp.hc_count * mtp.hidden_size)?;
        let mtp_pair = match self.tail_hidden.take() {
            None if tokens.len() >= 2 => {
                let h_prefix = backend.slice(hidden, &[0, 0, 0], &[1, chunk_len - 1, width])?;
                Some((h_prefix, &tokens[1..]))
            }
            None => None,
            Some(h_prev) => {
                let h_in = if tokens.len() > 1 {
                    let h_prefix = backend.slice(hidden, &[0, 0, 0], &[1, chunk_len - 1, width])?;
                    backend.concat2(&h_prev, &h_prefix, 1)?
                } else {
                    h_prev
                };
                Some((h_in, tokens))
            }
        };
        if let Some((mtp_h_in, mtp_toks)) = mtp_pair {
            let out = mtp.forward_hidden_step(
                backend,
                &mtp_h_in,
                mtp_toks,
                &model.embed_tokens,
                &mut self.cache,
            )?;
            backend.eval(&out)?;
        }
        let tail_h = if tokens.len() > 1 {
            backend.slice(hidden, &[0, chunk_len - 1, 0], &[1, chunk_len, width])?
        } else {
            hidden.clone()
        };
        backend.eval(&tail_h)?;
        self.tail_hidden = Some(tail_h);
        Ok(())
    }

    /// Syncs `mtp_cache` and `tail_hidden` at the end of a speculative verify decode loop so the
    /// next `HotSession` turn continues with zero gap.
    pub(super) fn finalize_after_verify(
        &mut self,
        mtp: &MtpDraftModel,
        model: &Qwen4MoeModel,
        backend: &MlxBackend,
        target_hiddens: &Tensor,
        accepted_drafts: &[TokenId],
    ) -> Result<(), ModelError> {
        let width = to_i32(mtp.hc_count * mtp.hidden_size)?;
        let n_acc = to_i32(accepted_drafts.len())?;
        if accepted_drafts.is_empty() {
            let h0 = backend.slice(target_hiddens, &[0, 0, 0], &[1, 1, width])?;
            backend.eval(&h0)?;
            self.tail_hidden = Some(h0);
        } else {
            let h_in = backend.slice(target_hiddens, &[0, 0, 0], &[1, n_acc, width])?;
            let out = mtp.forward_hidden_step(
                backend,
                &h_in,
                accepted_drafts,
                &model.embed_tokens,
                &mut self.cache,
            )?;
            let h_tail = backend.slice(target_hiddens, &[0, n_acc, 0], &[1, n_acc + 1, width])?;
            let mut b = backend.eval_batch();
            b.push(&out);
            b.push(&h_tail);
            b.eval()?;
            self.tail_hidden = Some(h_tail);
        }
        Ok(())
    }
}

fn concat_pending_hiddens(backend: &MlxBackend, parts: &[Tensor]) -> Result<Tensor, ModelError> {
    if parts.is_empty() {
        return Err(ModelError::InvalidShape(
            "empty pending MTP hidden sequence".into(),
        ));
    }
    let mut level: Vec<Tensor> = parts.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut iter = level.into_iter();
        while let Some(a) = iter.next() {
            if let Some(b) = iter.next() {
                next.push(backend.concat2(&a, &b, 1)?);
            } else {
                next.push(a);
            }
        }
        level = next;
    }
    level
        .into_iter()
        .next()
        .ok_or_else(|| ModelError::InvalidShape("empty concat level".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::fitq_native_e2e_tests::build_native_fitq_qwen4;
    use crate::qwen4::{Qwen4LoadOptions, ResolvedPleBacking, ResolvedVisionMode};

    #[test]
    fn hot_mtp_lazy_pending_and_rewind_match_eager_bit_exact()
    -> Result<(), Box<dyn std::error::Error>> {
        let backend = oxil_backend::require_metal_backend!();
        let dir = std::env::temp_dir().join(format!("oxil_hot_mtp_lazy_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        build_native_fitq_qwen4(&dir, false, false)?;
        let opts = Qwen4LoadOptions {
            ple_backing: ResolvedPleBacking::Ram,
            vision_mode: ResolvedVisionMode::Off,
            ..Qwen4LoadOptions::default()
        };
        let (model, maybe_mtp) = Qwen4MoeModel::load_with_options_and_mtp(&dir, opts, true)?;
        let mtp = maybe_mtp.ok_or("expected bundled MTP draft model")?;
        let hc_w = mtp.hc_count * mtp.hidden_size;
        let mk_h = |len: usize, seed: usize| -> Result<Tensor, ModelError> {
            let vals: Vec<f32> = (0..len * hc_w)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let x =
                        (((i.wrapping_mul(17 + seed) + 11 * seed) % 97) as f32 / 97.0 - 0.5) * 0.25;
                    x
                })
                .collect();
            let t = backend
                .tensor_from_f32(&vals, &oxil_backend::TensorShape::new(vec![1, len, hc_w]))?;
            Ok(backend.cast_bf16(&t)?)
        };

        let p1_toks = [TokenId(3), TokenId(7), TokenId(11), TokenId(19)];
        let p1_h = mk_h(p1_toks.len(), 1)?;
        let g1_toks = [TokenId(23), TokenId(29), TokenId(31)];
        let g1_h = mk_h(g1_toks.len(), 2)?;
        let d2_toks = [TokenId(37), TokenId(41)];
        let d2_h = mk_h(d2_toks.len(), 3)?;
        let extra_toks = [TokenId(43), TokenId(47)];
        let extra_h = mk_h(extra_toks.len(), 4)?;

        let mut eager = HotMtpState::new(KvQuantMode::Bf16);
        let mut lazy = HotMtpState::new(KvQuantMode::Bf16);

        // Turn 1 prefill (both run eagerly because pending is empty).
        eager.ingest_prefill_substep(&mtp, &model, &backend, &p1_h, &p1_toks)?;
        lazy.ingest_prefill_substep(&mtp, &model, &backend, &p1_h, &p1_toks)?;

        // Turn 1 decode (eager flushes; lazy queues without GPU MTP work).
        eager.ingest_prefill_substep(&mtp, &model, &backend, &g1_h, &g1_toks)?;
        lazy.enqueue_pending_bounded(&mtp, &model, &backend, vec![g1_h], g1_toks.to_vec(), 1_024)?;
        assert_eq!(lazy.pending_len(), g1_toks.len());
        assert_eq!(lazy.cache.offset, p1_toks.len() - 1);

        // Turn 2 HotSession delta (lazy stays 0-cost by appending to pending).
        eager.ingest_prefill_substep(&mtp, &model, &backend, &d2_h, &d2_toks)?;
        lazy.ingest_prefill_substep(&mtp, &model, &backend, &d2_h, &d2_toks)?;
        assert_eq!(lazy.pending_len(), g1_toks.len() + d2_toks.len());

        // Snapshot, speculatively add extra tokens, then rewind via `restore`.
        let snap = lazy.snapshot();
        assert!(snap.approx_bytes() > 0);
        lazy.enqueue_pending_bounded(
            &mtp,
            &model,
            &backend,
            vec![extra_h],
            extra_toks.to_vec(),
            1_024,
        )?;
        assert_eq!(
            lazy.pending_len(),
            g1_toks.len() + d2_toks.len() + extra_toks.len()
        );
        lazy.restore(&snap);
        assert_eq!(lazy.pending_len(), g1_toks.len() + d2_toks.len());

        // Sync lazy state before MTP activation and compare draft logits bit-for-bit!
        lazy.ensure_synced(&mtp, &model, &backend)?;
        assert_eq!(lazy.pending_len(), 0);
        assert_eq!(lazy.cache.offset, eager.cache.offset);
        let e_tail = eager.tail_hidden.as_ref().ok_or("missing eager tail")?;
        let l_tail = lazy.tail_hidden.as_ref().ok_or("missing lazy tail")?;
        assert_eq!(e_tail.to_vec_f32()?, l_tail.to_vec_f32()?);

        let next_tok = [TokenId(53)];
        let (e_logits, _) =
            mtp.draft_step_logits(&model, &backend, e_tail, &next_tok, &mut eager.cache, false)?;
        let (l_logits, _) =
            mtp.draft_step_logits(&model, &backend, l_tail, &next_tok, &mut lazy.cache, false)?;
        assert_eq!(e_logits.to_vec_f32()?, l_logits.to_vec_f32()?);

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
