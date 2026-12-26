//! Shared-weight concurrent MTP (`B = 1..=4`, `L = 2..=4`) execution wrappers on [`Mistral5Model`].

use crate::ModelError;
use crate::mistral5::hot_pool::metal_err;
use crate::mistral5::{Mistral5Model, Mistral5SampleParams, SplitMix64, verify_sampled_draft};

impl Mistral5Model {
    /// Verifies one speculative draft token against a sampled target distribution row.
    pub fn verify_batch_sampled_draft(
        logits_row: &[f32],
        draft_tok: u32,
        sample: Mistral5SampleParams,
        rng: &mut SplitMix64,
    ) -> Result<(), u32> {
        verify_sampled_draft(logits_row, draft_tok, sample, rng)
    }

    /// Executes one shared-weight speculative MTP verify step across `B` (`1..=4`) isolated slots x
    /// `verify_len` (`2..=4`) tokens per slot.
    pub fn forward_batch_mtp_step(
        &self,
        slot_ids: &[u32],
        tokens: &[u32],
        verify_len: usize,
        need_logits: bool,
        logits_buf: &mut Vec<f32>,
    ) -> Result<Vec<u32>, ModelError> {
        let batch_n = slot_ids.len();
        let total_t = batch_n.saturating_mul(verify_len);
        if batch_n == 0 || batch_n > 4 || !(2..=4).contains(&verify_len) || tokens.len() != total_t
        {
            return Err(ModelError::InvalidShape(format!(
                "invalid Mistral 5 batch MTP shape B={batch_n} L={verify_len}"
            )));
        }
        let need_len = if need_logits {
            total_t.saturating_mul(self.config.vocab_size)
        } else {
            0
        };
        if logits_buf.len() < need_len {
            logits_buf.resize(need_len, 0.0);
        }
        let out_slice = if need_logits {
            &mut logits_buf[..need_len]
        } else {
            &mut []
        };
        let len_u32 = u32::try_from(verify_len).unwrap_or(4);
        self.engine
            .forward_batch_mtp(slot_ids, tokens, len_u32, need_logits, out_slice)
            .map_err(metal_err)
    }

    /// Runs solo concurrent-MoE speculative verify (`T = 1..=4`) on an isolated batch slot.
    pub fn slot_forward_spec(
        &self,
        slot_id: u32,
        verify_tokens: &[u32],
        need_logits: bool,
        logits_buf: &mut Vec<f32>,
    ) -> Result<Vec<u32>, ModelError> {
        self.engine.slot_bind(slot_id).map_err(metal_err)?;
        let need_len = if need_logits {
            verify_tokens.len().saturating_mul(self.config.vocab_size)
        } else {
            0
        };
        if logits_buf.len() < need_len {
            logits_buf.resize(need_len, 0.0);
        }
        let out_slice = if need_logits {
            &mut logits_buf[..need_len]
        } else {
            &mut []
        };
        let step = self
            .engine
            .forward(verify_tokens, false, need_logits, true, false, out_slice)
            .map_err(metal_err)?;
        Ok(step.argmax_tokens)
    }

    /// Runs a single fast non-speculative `L = 1` decode step on `slot_id` while keeping its MTP
    /// KV cache and `saved_hidden_buf` synchronized (`mtp_kv_pos + 1 == kv_pos`) with zero replay.
    pub fn slot_forward_l1_sync_mtp(
        &self,
        slot_id: u32,
        token: u32,
        need_logits: bool,
        logits_buf: &mut Vec<f32>,
    ) -> Result<u32, ModelError> {
        self.engine.slot_bind(slot_id).map_err(metal_err)?;
        let need_len = if need_logits {
            self.config.vocab_size
        } else {
            0
        };
        if logits_buf.len() < need_len {
            logits_buf.resize(need_len, 0.0);
        }
        let out_slice = if need_logits {
            &mut logits_buf[..need_len]
        } else {
            &mut []
        };
        let step = self
            .engine
            .forward(&[token], need_logits, false, false, true, out_slice)
            .map_err(metal_err)?;
        Ok(step.argmax_tokens.first().copied().unwrap_or(0))
    }

    /// Runs `depth` (`1..=3`) MTP draft steps on `slot_id`.
    pub fn slot_mtp_draft(
        &self,
        slot_id: u32,
        first_token: u32,
        depth: u32,
    ) -> Result<Vec<u32>, ModelError> {
        self.engine.slot_bind(slot_id).map_err(metal_err)?;
        Ok(self
            .engine
            .mtp_draft(first_token, depth)
            .map_err(metal_err)?
            .draft_tokens)
    }

    /// Commits `accepted_tokens` (`1..=L`) on `slot_id` and syncs its MTP KV cache.
    pub fn slot_commit_spec(
        &self,
        slot_id: u32,
        accepted_tokens: &[u32],
    ) -> Result<(), ModelError> {
        self.engine.slot_bind(slot_id).map_err(metal_err)?;
        self.engine.commit_spec(accepted_tokens).map_err(metal_err)
    }

    /// Fused commit + next MTP draft (`depth` in `1..=3`) on `slot_id`.
    pub fn slot_commit_spec_and_mtp_draft(
        &self,
        slot_id: u32,
        accepted_tokens: &[u32],
        first_token: u32,
        depth: u32,
    ) -> Result<Vec<u32>, ModelError> {
        self.engine.slot_bind(slot_id).map_err(metal_err)?;
        Ok(self
            .engine
            .commit_spec_and_mtp_draft(accepted_tokens, first_token, depth)
            .map_err(metal_err)?
            .draft_tokens)
    }
}
