//! Qwen4 Per-Layer Embedding (PLE) sharded n-gram lookup, gating, and dilated `conv1d`.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::config::{QuantizationMap, Qwen4MoeTextConfig};
use crate::fitq::TrellisWarmupSig;
use crate::qwen4::cache::GdnLayerCache;
use crate::qwen4::ple_backing::PleBacking;
use crate::qwen4::ple_config::{PleHashParams, ResolvedPleBacking, load_or_derive_hash_params};
use crate::row_cache::RowCacheStats;
use crate::weights::{LinearWeights, WeightStore};
use crate::weights_fuse::fuse_linears_along_rows;

/// O(1) rollback snapshot for layer-1 PLE dilated conv and n-gram history during verify.
pub(super) struct PleVerifySnap {
    prev_token_history: Vec<i64>,
    tokens_fed: Vec<TokenId>,
    conv_input: Tensor,
    short_conv_state_len: usize,
    hc_hidden_dim: usize,
}

/// Sharded n-gram Per-Layer Embedding block attached to `ple_layer_ids`.
pub struct PleLayer {
    hidden_size: usize,
    hc_count: usize,
    ple_embed_dim: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    conv_dilation: usize,
    short_conv_state_len: usize,
    eos_token_id: i64,
    eps: f32,
    layer_multipliers: Vec<i64>,
    head_vocab_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
    backing: PleBacking,
    /// Fused `[key_proj (hc*H) ; value_proj (H)]` Q8 projection.
    kv_proj: LinearWeights,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    conv1d_weight: Tensor,
}

impl PleLayer {
    /// Loads PLE n-gram tables (in RAM or zero-copy `mmap`), hash metadata, and fused
    /// projections under `prefix`.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        backend: &MlxBackend,
        store: &mut WeightStore,
        prefix: &str,
        config: &Qwen4MoeTextConfig,
        quant: &QuantizationMap,
        ple_layer_index: usize,
        backing_mode: ResolvedPleBacking,
        row_cache_bytes: usize,
    ) -> Result<Self, ModelError> {
        if config.ngram_size < 2 || config.ple_conv_kernel_size < 1 || config.heads_per_ngram == 0 {
            return Err(ModelError::InvalidShape(format!(
                "invalid PLE config: ngram_size={}, ple_conv_kernel_size={}, heads_per_ngram={}",
                config.ngram_size, config.ple_conv_kernel_size, config.heads_per_ngram
            )));
        }
        let emb_prefix = format!("{prefix}.ple_embedding");
        let hash = load_or_derive_hash_params(store, &emb_prefix, config, ple_layer_index)?;
        let backing = PleBacking::load(
            backend,
            store,
            &emb_prefix,
            config,
            quant,
            backing_mode,
            row_cache_bytes,
        )?;
        validate_hash_params(&hash, config, &backing)?;

        let conv_dilation = config.ngram_size;
        let short_conv_state_len = (config.ple_conv_kernel_size - 1) * conv_dilation;

        let key_proj = store.take_linear(&format!("{prefix}.key_proj"), quant)?;
        let value_proj = store.take_linear(&format!("{prefix}.value_proj"), quant)?;
        let kv_proj = fuse_linears_along_rows(backend, vec![key_proj, value_proj])?;

        let raw_conv1d = store.take_tensor(&format!("{prefix}.conv1d.weight"))?;
        let conv1d_weight = match raw_conv1d.shape().as_slice() {
            [_, 1, k] if *k > 1 => backend.transpose(&raw_conv1d, &[0, 2, 1])?,
            _ => raw_conv1d,
        };
        let norm_key = store.take_zero_centered_norm(&format!("{prefix}.norm_key.weight"))?;
        let norm_query = store.take_zero_centered_norm(&format!("{prefix}.norm_query.weight"))?;
        let norm_conv = store.take_zero_centered_norm(&format!("{prefix}.norm_conv.weight"))?;
        let mut ev_tail = backend.eval_batch();
        ev_tail.push(&conv1d_weight);
        ev_tail.push(&norm_key);
        ev_tail.push(&norm_query);
        ev_tail.push(&norm_conv);
        ev_tail.eval()?;

        Ok(Self {
            hidden_size: config.hidden_size,
            hc_count: config.hc_count,
            ple_embed_dim: config.ple_embed_dim.unwrap_or(config.hidden_size),
            ngram_size: config.ngram_size,
            heads_per_ngram: config.heads_per_ngram,
            conv_dilation,
            short_conv_state_len,
            eos_token_id: config.primary_eos_token_id(),
            eps: config.rms_norm_eps,
            layer_multipliers: hash.layer_multipliers,
            head_vocab_sizes: hash.head_vocab_sizes,
            head_offsets: hash.head_offsets,
            backing,
            kv_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
        })
    }

    /// Returns `true` if this PLE layer streams rows on demand via `mmap`.
    #[must_use]
    pub const fn is_mmap(&self) -> bool {
        self.backing.is_mmap()
    }

    /// Returns current LRU row cache telemetry when backed by `mmap`.
    #[must_use]
    pub fn cache_stats(&self) -> Option<RowCacheStats> {
        self.backing.cache_stats()
    }

    /// Computes PLE residual contribution for a single-batch sequence `[1, L, hc_count*hidden]`.
    pub fn forward(
        &self,
        backend: &MlxBackend,
        hidden_states: &Tensor,
        tokens: &[TokenId],
        cache: &mut GdnLayerCache,
    ) -> Result<Tensor, ModelError> {
        let (out, _) = self.forward_with_snap(backend, hidden_states, tokens, cache)?;
        Ok(out)
    }

    /// Runs PLE and returns an O(1) rollback snapshot for batched speculative verification.
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn forward_with_snap(
        &self,
        backend: &MlxBackend,
        hidden_states: &Tensor,
        tokens: &[TokenId],
        cache: &mut GdnLayerCache,
    ) -> Result<(Tensor, PleVerifySnap), ModelError> {
        let seq_len = tokens.len();
        let l = to_i32(seq_len)?;
        let hc = to_i32(self.hc_count)?;
        let h = to_i32(self.hidden_size)?;
        let hc_h = to_i32(self.hc_count * self.hidden_size)?;
        let prev_token_history = cache.ple_token_history.clone();

        let ngram_ids = self.compute_ngram_ids(tokens, cache);
        let embeddings = self
            .backing
            .lookup(backend, &ngram_ids, seq_len, self.ple_embed_dim)?;

        let kv = self.kv_proj.forward(backend, &embeddings)?;
        let k_proj = backend.slice(&kv, &[0, 0, 0], &[1, l, hc_h])?;
        let values = backend.slice(&kv, &[0, 0, hc_h], &[1, l, hc_h + h])?;

        let k_norm = backend.zero_centered_rms_norm_metal(&k_proj, &self.norm_key, h, self.eps)?;
        let keys = backend.reshape(&k_norm, &[1, l, hc, h])?;

        let q_norm =
            backend.zero_centered_rms_norm_metal(hidden_states, &self.norm_query, h, self.eps)?;
        let queries = backend.reshape(&q_norm, &[1, l, hc, h])?;

        let dot = backend.sum_axis(&backend.mul(&keys, &queries)?, -1, true)?;
        let scaled = backend.scale(&dot, 1.0 / (self.hidden_size as f32).sqrt())?;
        let gate = backend.sign_sqrt_clamped(&scaled, 1e-6)?;

        let val_exp = backend.expand_dims(&values, -2)?;
        let gated_4d = backend.mul(&backend.sigmoid(&gate)?, &val_exp)?;
        let gated_values = backend.reshape(&gated_4d, &[1, l, hc_h])?;

        let normed =
            backend.zero_centered_rms_norm_metal(&gated_values, &self.norm_conv, h, self.eps)?;
        let state_len = to_i32(self.short_conv_state_len)?;
        let prev_state = match cache.ple_conv_state.take() {
            Some(st) => st,
            None => backend.zeros_like_dtype(&[1, state_len, hc_h], &normed)?,
        };
        let conv_input = backend.concat2(&prev_state, &normed, 1)?;
        let total = state_len + l;
        cache.ple_conv_state =
            Some(backend.slice(&conv_input, &[0, total - state_len, 0], &[1, total, hc_h])?);

        let conv_out = backend.silu(&backend.conv1d(
            &conv_input,
            &self.conv1d_weight,
            1,
            0,
            to_i32(self.conv_dilation)?,
            hc_h,
        )?)?;
        let snap = PleVerifySnap {
            prev_token_history,
            tokens_fed: tokens.to_vec(),
            conv_input,
            short_conv_state_len: self.short_conv_state_len,
            hc_hidden_dim: self.hc_count * self.hidden_size,
        };
        Ok((backend.add(&gated_values, &conv_out)?, snap))
    }

    /// Rewinds `cache` PLE conv and n-gram history to exact state after `keep` tokens (`1..=L`).
    pub(super) fn rollback_to_keep(
        &self,
        backend: &MlxBackend,
        cache: &mut GdnLayerCache,
        snap: &PleVerifySnap,
        keep: usize,
    ) -> Result<(), ModelError> {
        let s = to_i32(keep)?;
        let e = to_i32(keep + snap.short_conv_state_len)?;
        cache.ple_conv_state = Some(backend.slice(
            &snap.conv_input,
            &[0, s, 0],
            &[1, e, to_i32(snap.hc_hidden_dim)?],
        )?);
        let ctx = self.ngram_size - 1;
        let mut history = if snap.prev_token_history.len() == ctx {
            snap.prev_token_history.clone()
        } else {
            vec![self.eos_token_id; ctx]
        };
        history.extend(snap.tokens_fed.iter().take(keep).map(|t| i64::from(t.0)));
        cache.ple_token_history = history[history.len().saturating_sub(ctx)..].to_vec();
        Ok(())
    }

    fn compute_ngram_ids(&self, tokens: &[TokenId], cache: &mut GdnLayerCache) -> Vec<usize> {
        let context_len = self.ngram_size - 1;
        let mut history = Vec::with_capacity(context_len + tokens.len());
        if cache.ple_token_history.len() == context_len {
            history.extend_from_slice(&cache.ple_token_history);
        } else {
            history.resize(context_len, self.eos_token_id);
        }
        for t in tokens {
            history.push(i64::from(t.0));
        }
        let keep_start = history.len().saturating_sub(context_len);
        cache.ple_token_history = history[keep_start..].to_vec();

        // Compute segment start (one past most recent EOS) matching `_shift_right_ignore_eos`.
        let mut prev_eos = vec![-1_isize; history.len()];
        let mut last_eos = -1_isize;
        for (idx, &tok) in history.iter().enumerate() {
            prev_eos[idx] = last_eos;
            if tok == self.eos_token_id {
                last_eos = isize::try_from(idx).unwrap_or(isize::MAX);
            }
        }

        let total_heads = context_len * self.heads_per_ngram;
        let mut out = Vec::with_capacity(tokens.len() * total_heads);
        let start_pos = history.len() - tokens.len();

        for pos in start_pos..history.len() {
            let pos_in_seg = isize::try_from(pos).unwrap_or(0) - (prev_eos[pos] + 1);
            let mut shifted = Vec::with_capacity(self.ngram_size);
            for shift in 0..self.ngram_size {
                let shift_i = isize::try_from(shift).unwrap_or(0);
                let val = if shift == 0 || (pos_in_seg >= shift_i && pos >= shift) {
                    history[pos - shift]
                } else {
                    self.eos_token_id
                };
                shifted.push(val);
            }

            for ngram in 2..=self.ngram_size {
                let mut mixed = shifted[0].wrapping_mul(self.layer_multipliers[0]);
                for p in 1..ngram {
                    mixed ^= shifted[p].wrapping_mul(self.layer_multipliers[p]);
                }
                let head_start = (ngram - 2) * self.heads_per_ngram;
                for h_idx in head_start..(head_start + self.heads_per_ngram) {
                    let vocab = self.head_vocab_sizes[h_idx];
                    let id = mixed.rem_euclid(vocab) + self.head_offsets[h_idx];
                    out.push(usize::try_from(id).unwrap_or(0));
                }
            }
        }
        out
    }

    pub(super) fn collect_trellis_signatures(&self, out: &mut Vec<TrellisWarmupSig>) {
        self.kv_proj.collect_trellis_signatures(out);
    }
}

fn validate_hash_params(
    hash: &PleHashParams,
    config: &Qwen4MoeTextConfig,
    backing: &PleBacking,
) -> Result<(), ModelError> {
    let total_heads = (config.ngram_size - 1) * config.heads_per_ngram;
    if hash.layer_multipliers.len() < config.ngram_size {
        return Err(ModelError::InvalidShape(format!(
            "PLE layer_multipliers len {} < ngram_size {}",
            hash.layer_multipliers.len(),
            config.ngram_size
        )));
    }
    if hash.head_vocab_sizes.len() != total_heads || hash.head_offsets.len() != total_heads {
        return Err(ModelError::InvalidShape(format!(
            "PLE hash head counts mismatch: vocabs={}, offsets={}, expected={total_heads}",
            hash.head_vocab_sizes.len(),
            hash.head_offsets.len()
        )));
    }
    let total_rows = backing.total_rows();
    let per_head_rows = backing.per_head_row_counts();
    if let Some(ref rows) = per_head_rows
        && rows.len() != total_heads
    {
        return Err(ModelError::InvalidShape(format!(
            "PLE per-head table count {} != expected {total_heads}",
            rows.len()
        )));
    }
    for h in 0..total_heads {
        let vocab_i64 = hash.head_vocab_sizes[h];
        let offset_i64 = hash.head_offsets[h];
        if vocab_i64 <= 0 || offset_i64 < 0 {
            return Err(ModelError::InvalidShape(format!(
                "invalid PLE head {h} params: vocab={vocab_i64}, offset={offset_i64}"
            )));
        }
        let vocab = usize::try_from(vocab_i64)
            .map_err(|_| ModelError::InvalidShape(format!("PLE head {h} vocab overflows usize")))?;
        let offset = usize::try_from(offset_i64).map_err(|_| {
            ModelError::InvalidShape(format!("PLE head {h} offset overflows usize"))
        })?;
        let end = offset
            .checked_add(vocab)
            .ok_or_else(|| ModelError::InvalidShape(format!("PLE head {h} range overflows")))?;
        if end > total_rows {
            return Err(ModelError::InvalidShape(format!(
                "PLE head {h} range [{offset}..{end}) exceeds backing rows ({total_rows})"
            )));
        }
        if let Some(ref rows) = per_head_rows
            && rows[h] != vocab
        {
            return Err(ModelError::InvalidShape(format!(
                "PLE per-head table {h} has {} rows but hash vocab is {vocab}",
                rows[h]
            )));
        }
    }
    Ok(())
}

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}

#[cfg(test)]
#[path = "ple_tests.rs"]
mod tests;
