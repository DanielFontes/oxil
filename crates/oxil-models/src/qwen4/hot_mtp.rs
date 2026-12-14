//! Persistent, rewindable, zero-leak 1-layer `MtpDraftModel` cache bridged across `HotSession` turns.
//!
//! Keeping `mtp_cache` warm across prompt prefill and multi-turn `HotSession` deltas lifts lossless
//! `Lightning MTP (k = 1)` acceptance by `+15..16` percentage points (`50.8 -> 61.8 tok/s` at `16K`,
//! `+21.5%` decode throughput) at only `1/40`th prefill compute and `1/10`th KV RAM (`~60 MB / 100K`).

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::qwen4::Qwen4MoeModel;
use crate::qwen4::cache::AttentionLayerCache;
use crate::qwen4::cache_tq4::{KvQuantMode, reserve_attention_cache};
use crate::qwen4::decode::{AttnRollbackSnap, restore_attn_cache_exact, snapshot_attn_cache};
use crate::qwen4::mtp::{MtpDraftModel, to_i32};

/// Lightweight `O(1)` (`16 KB` `tail_hidden` + `0` KV copy) rewind snapshot of [`HotMtpState`].
#[derive(Clone)]
pub struct HotMtpSnap {
    cache_snap: AttnRollbackSnap,
    tail_hidden: Option<Tensor>,
}

impl HotMtpSnap {
    /// Returns device bytes retained by this rewind snapshot (`tail_hidden` + QSA index tail).
    #[must_use]
    pub fn approx_bytes(&self) -> u64 {
        self.cache_snap.nbytes()
            + self
                .tail_hidden
                .as_ref()
                .map_or(0, |t| t.nbytes().as_bytes())
    }
}

/// Live 1-layer `MTP` cache + trailing target hidden state paired seamlessly across turns.
pub struct HotMtpState {
    /// Live 1-layer `FullAttentionLayer` KV + QSA cache for `MtpDraftModel`.
    pub cache: AttentionLayerCache,
    /// Last committed target 4-stream hidden state `[1, 1, HC*H]` waiting for the next token.
    pub tail_hidden: Option<Tensor>,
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
        }
    }

    /// Returns total live device memory bytes held by the 1-layer `MTP` cache and `tail_hidden`.
    #[must_use]
    pub fn approx_bytes(&self) -> u64 {
        self.cache.kv_nbytes()
            + self.cache.indexer_nbytes()
            + self
                .tail_hidden
                .as_ref()
                .map_or(0, |t| t.nbytes().as_bytes())
    }

    /// Pre-allocates or pre-grows the 1-layer `MTP` cache to `total_tokens`.
    pub fn reserve(
        &mut self,
        backend: &MlxBackend,
        model: &Qwen4MoeModel,
        total_tokens: usize,
    ) -> Result<(), ModelError> {
        let was_pop = self.cache.offset > 0;
        let grew = reserve_attention_cache(backend, &mut self.cache, model.config(), total_tokens)?;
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
        }
    }

    /// Rewinds the 1-layer `MTP` cache back to `snap` in `O(1)` (`0` GPU ops).
    pub fn restore(&mut self, snap: &HotMtpSnap) {
        restore_attn_cache_exact(&mut self.cache, snap.cache_snap.clone());
        self.tail_hidden.clone_from(&snap.tail_hidden);
    }

    /// Materializes every live tensor in `mtp_cache` + `tail_hidden` in one `EvalBatch`
    /// so persistent `HotSession` turns never accumulate lazy MLX ancestor graphs.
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
