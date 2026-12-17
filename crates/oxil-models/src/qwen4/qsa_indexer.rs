//! Qwen Sparse Attention (QSA) indexer backed by an O(1) ring tail, preallocated block buffers,
//! and 2-level GPU admissible `Quest` super-pages scaling up to `1,048,576` tokens.

use std::collections::HashSet;

use oxil_backend::{MlxBackend, QsaQuestSelectParams, Tensor, Tq4Tensor};

use crate::ModelError;
use crate::config::{QuantizationMap, Qwen4MoeTextConfig};
use crate::qwen4::cache::AttentionLayerCache;
use crate::weights::{LinearWeights, WeightStore};

/// Position-independent pre-`RoPE` key/value and QSA indexer outputs captured for `HYPIC`.
pub struct QsaStepCapture {
    /// Post-`k_norm`, pre-`RoPE` keys `[B, num_kv_heads, L, head_dim]`.
    pub pre_rope_k: Tensor,
    /// Values `[B, num_kv_heads, L, head_dim]`.
    pub values: Tensor,
    /// Unpooled pre-`RoPE` QSA indexer keys `[B, L, indexer_head_dim]`.
    pub raw_index_keys: Tensor,
    /// Optional already-packed `Block-H64` TQ4 values from live `TurboQuant4` attention.
    pub values_tq4: Option<Tq4Tensor>,
}

/// Pooled blocks grouped into one `Quest` super-page (`16 * 4 = 64` tokens/page).
pub(super) const QUEST_PAGE_BLOCKS: usize = 16;
/// Mid-context (`40K..131K` tokens) `Quest` Stage-1 top pages (`512 * 16 = 8,192` blocks,
/// `80%..25%` admissible page retention).
pub(super) const QUEST_MID_PAGE_TOPK: usize = 512;
/// Ultra-long-context (`131K..1M` tokens) `Quest` Stage-1 top pages (`1,024 * 16 = 16,384` blocks).
pub(super) const QUEST_LARGE_PAGE_TOPK: usize = 1_024;
/// Exact 1-stage streaming radix ceiling (`10,240` blocks = `40,960` tokens -> `KL = 0.0`).
pub(super) const QUEST_EXACT_DIRECT_LIMIT: usize = 10_240;
/// Boundary where `Quest` widens from `K512` to `K1024` (`32,768` blocks = `131,072` tokens).
pub(super) const QUEST_MID_BLOCKS_LIMIT: usize = 32_768;
/// Maximum blocks supported by 2-level `Quest` (`262,144` blocks = `1,048,576` tokens).
const MAX_QUEST_BLOCKS: usize = 262_144;

/// Output of [`QsaIndexer`] sparse block selection.
pub(crate) enum QsaSelection {
    /// Strictly ascending `int32[L_q, block_topk]` indices for direct-indexed Metal QSA attention.
    TopBlocks(Tensor),
    /// General fallback dense boolean mask `[B, 1, L_q, L_k]` for `batch > 1` or non-standard ratios.
    DenseMask(Tensor),
}

/// Block-compressed QSA sparse attention indexer (`compress_ratio = 4`, `budget = 2048`).
pub struct QsaIndexer {
    pub(super) n_heads: usize,
    pub(super) head_dim: usize,
    pub(super) compress_ratio: usize,
    pub(super) block_topk: usize,
    pub(super) rotary_dim: usize,
    pub(super) rope_theta: f32,
    eps: f32,
    pub(super) q_layernorm: Tensor,
    pub(super) k_layernorm: Tensor,
}

impl QsaIndexer {
    /// Loads `self_attn.indexer.*` weights, returning `(indexer, index_qk_proj)` so
    /// [`crate::qwen4::attention::FullAttentionLayer`] can fuse `index_qk_proj` with `q/k/v`.
    pub fn load_for_fusion(
        store: &mut WeightStore,
        prefix: &str,
        config: &Qwen4MoeTextConfig,
        quant: &QuantizationMap,
    ) -> Result<(Self, LinearWeights), ModelError> {
        let compress_ratio = config.indexer_compress_ratio.max(1);
        let block_topk = config.indexer_budget / compress_ratio;
        let index_qk_proj = store.take_linear(&format!("{prefix}.index_qk_proj"), quant)?;
        let indexer = Self {
            n_heads: config.indexer_n_heads,
            head_dim: config.indexer_head_dim,
            compress_ratio,
            block_topk,
            rotary_dim: config.rotary_dim(),
            rope_theta: config.rope_parameters.rope_theta,
            eps: config.rms_norm_eps,
            q_layernorm: store.take_zero_centered_norm(&format!("{prefix}.q_layernorm.weight"))?,
            k_layernorm: store.take_zero_centered_norm(&format!("{prefix}.k_layernorm.weight"))?,
        };
        Ok((indexer, index_qk_proj))
    }

    /// Output projection width `(n_heads + 1) * head_dim` (`640` on `Qwen4-35B-A3B`).
    #[must_use]
    pub const fn proj_dim(&self) -> usize {
        (self.n_heads + 1) * self.head_dim
    }

    /// Number of QSA indexer query heads (`4`).
    #[must_use]
    pub const fn n_heads(&self) -> usize {
        self.n_heads
    }

    /// QSA indexer head dimension (`128`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Query `RMSNorm` weight `[head_dim]` for fused 1-token QSA decode prep.
    #[must_use]
    pub const fn q_layernorm(&self) -> &Tensor {
        &self.q_layernorm
    }

    /// Number of tokens pooled per QSA index block (`4`).
    #[must_use]
    pub const fn compress_ratio(&self) -> usize {
        self.compress_ratio
    }

    /// Maximum dense block count before QSA sparse top-K engages (`512`).
    #[must_use]
    pub const fn block_topk(&self) -> usize {
        self.block_topk
    }

    /// Incrementally pools `raw_new_keys` (`[B, L, D]`) through the O(1) ring buffer
    /// into preallocated `pooled_index_keys`, deferring `Quest` super-page builds until
    /// context actually crosses `QUEST_EXACT_DIRECT_LIMIT` (40,960 tokens) so lazy
    /// `quest_bounds` never pins `pooled_index_keys` against in-place MLX buffer donation.
    pub(crate) fn pool_raw_keys(
        &self,
        backend: &MlxBackend,
        raw_new_keys: &Tensor,
        cache: &mut AttentionLayerCache,
    ) -> Result<(), ModelError> {
        self.pool_raw_keys_only(backend, raw_new_keys, cache)?;
        if cache.pooled_blocks > QUEST_EXACT_DIRECT_LIMIT
            || cache.qsa_quest_pages_override.is_some_and(|k| k > 0)
        {
            update_quest_pages(backend, cache)?;
        }
        Ok(())
    }

    /// Pools aligned blocks into `pooled_index_keys` without rebuilding `Quest` bounds yet
    /// (call [`Self::flush_quest_pages`] once after stitching a batch of chunks).
    pub(crate) fn pool_raw_keys_only(
        &self,
        backend: &MlxBackend,
        raw_new_keys: &Tensor,
        cache: &mut AttentionLayerCache,
    ) -> Result<(), ModelError> {
        if let Some(aligned) =
            cache.consume_raw_index_for_pooling(backend, raw_new_keys, self.compress_ratio)?
        {
            let new_pooled = backend.qsa_pool_aligned_blocks(
                &aligned,
                &self.k_layernorm,
                to_i32(cache.pooled_blocks)?,
                to_i32(self.compress_ratio)?,
                to_i32(self.rotary_dim)?,
                self.rope_theta,
                self.eps,
            )?;
            let _ = cache.append_pooled_index_keys(backend, &new_pooled)?;
        }
        Ok(())
    }

    /// Rebuilds any newly completed `Quest` super-page bounds in one batched GPU launch.
    pub(crate) fn flush_quest_pages(
        backend: &MlxBackend,
        cache: &mut AttentionLayerCache,
    ) -> Result<(), ModelError> {
        update_quest_pages(backend, cache)
    }

    /// 1-token decode fast path consuming pre-rotated `q_rot` and `raw_new_keys` from
    /// `oxil_qsa_decode_prep` (zero extra norm/transpose/RoPE launches).
    pub(crate) fn update_and_select_prepped_decode(
        &self,
        backend: &MlxBackend,
        q_rot: &Tensor,
        raw_new_keys: &Tensor,
        cache: &mut AttentionLayerCache,
    ) -> Result<Option<QsaSelection>, ModelError> {
        self.pool_raw_keys(backend, raw_new_keys, cache)?;
        if cache.pooled_blocks <= self.block_topk {
            return Ok(None);
        }
        self.select_sparse_blocks(backend, q_rot, cache, 1)
            .map(Some)
    }

    /// Sparse block selection strictly over already-committed past blocks (no pooling yet),
    /// used during 2-branch speculative tree verification so trunk and alt keys never mix.
    pub(crate) fn select_sparse_blocks_only(
        &self,
        backend: &MlxBackend,
        q_rot: &Tensor,
        cache: &mut AttentionLayerCache,
    ) -> Result<Option<QsaSelection>, ModelError> {
        if cache.pooled_blocks <= self.block_topk {
            return Ok(None);
        }
        self.select_sparse_blocks(backend, q_rot, cache, 1)
            .map(Some)
    }

    /// Updates pooled index keys and `Quest` bounds from pre-projected `qk` (`[B, L, 640]`),
    /// returning `(raw_new_keys, sparse_selection)`.
    pub(crate) fn update_and_select_from_projected(
        &self,
        backend: &MlxBackend,
        qk: &Tensor,
        cache: &mut AttentionLayerCache,
        mrope: Option<&(Tensor, Tensor)>,
    ) -> Result<(Tensor, Option<QsaSelection>), ModelError> {
        let shape = qk.shape();
        let batch = to_i32(shape.first().copied().unwrap_or(1))?;
        let seq_len = to_i32(shape.get(1).copied().unwrap_or(1))?;
        let n_q = to_i32(self.n_heads)?;
        let d = to_i32(self.head_dim)?;

        let qk_4d = backend.reshape(qk, &[batch, seq_len, n_q + 1, d])?;
        let q_raw = backend.slice(&qk_4d, &[0, 0, 0, 0], &[batch, seq_len, n_q, d])?;
        let k_raw_4d = backend.slice(&qk_4d, &[0, 0, n_q, 0], &[batch, seq_len, n_q + 1, d])?;
        let raw_new_keys = backend.squeeze(&k_raw_4d, 2)?;

        self.pool_raw_keys(backend, &raw_new_keys, cache)?;
        if cache.pooled_blocks <= self.block_topk {
            return Ok((raw_new_keys, None));
        }

        let q_norm =
            backend.zero_centered_rms_norm_metal(&q_raw, &self.q_layernorm, 0, self.eps)?;
        let q_t = backend.transpose(&q_norm, &[0, 2, 1, 3])?;
        let q_rot = if let Some((cos, sin)) = mrope {
            backend.apply_cos_sin_rope(&q_t, cos, sin)?
        } else {
            let rope_off = (to_i32(cache.offset)? + cache.mrope_position_delta).max(0);
            backend.rope(&q_t, to_i32(self.rotary_dim)?, self.rope_theta, rope_off)?
        };
        let sel = self.select_sparse_blocks(backend, &q_rot, cache, batch)?;
        Ok((raw_new_keys, Some(sel)))
    }

    fn select_sparse_blocks(
        &self,
        backend: &MlxBackend,
        q_rot: &Tensor,
        cache: &mut AttentionLayerCache,
        batch: i32,
    ) -> Result<QsaSelection, ModelError> {
        let max_blocks = cache.pooled_blocks;
        let force_exact = cache.qsa_quest_pages_override == Some(0);
        let (page_topk, direct_limit) = match cache.qsa_quest_pages_override {
            Some(k) if k > 0 => (k, k.saturating_mul(QUEST_PAGE_BLOCKS)),
            _ if max_blocks <= QUEST_MID_BLOCKS_LIMIT => {
                (QUEST_MID_PAGE_TOPK, QUEST_EXACT_DIRECT_LIMIT)
            }
            _ => (QUEST_LARGE_PAGE_TOPK, QUEST_MID_BLOCKS_LIMIT),
        };

        if batch == 1
            && self.head_dim.is_multiple_of(32)
            && self.compress_ratio == 4
            && max_blocks <= MAX_QUEST_BLOCKS
            && self.block_topk <= page_topk.saturating_mul(QUEST_PAGE_BLOCKS)
        {
            let pooled_buf = cache
                .pooled_index_keys
                .as_ref()
                .ok_or_else(|| ModelError::InvalidShape("missing pooled QSA buffer".into()))?;
            if force_exact || max_blocks <= direct_limit {
                let top_blocks = backend.qsa_select_topk_blocks(
                    q_rot,
                    pooled_buf,
                    to_i32(max_blocks)?,
                    to_i32(cache.offset)?,
                    to_i32(self.compress_ratio)?,
                    to_i32(self.block_topk)?,
                )?;
                return Ok(QsaSelection::TopBlocks(top_blocks));
            }
            update_quest_pages(backend, cache)?;
            let pooled_buf = cache
                .pooled_index_keys
                .as_ref()
                .ok_or_else(|| ModelError::InvalidShape("missing pooled QSA buffer".into()))?;
            let bounds = cache
                .quest_bounds
                .as_ref()
                .ok_or_else(|| ModelError::InvalidShape("missing Quest bounds buffer".into()))?;
            let top_blocks = backend.qsa_select_topk_quest(
                q_rot,
                pooled_buf,
                bounds,
                QsaQuestSelectParams {
                    valid_blocks: to_i32(max_blocks)?,
                    valid_pages: to_i32(cache.quest_pages)?,
                    past_len: to_i32(cache.offset)?,
                    compress_ratio: to_i32(self.compress_ratio)?,
                    block_topk: to_i32(self.block_topk)?,
                    page_blocks: to_i32(QUEST_PAGE_BLOCKS)?,
                    page_topk: to_i32(page_topk)?,
                },
            )?;
            let recall = if cache.probe_quest_recall && q_rot.shape().get(2).copied() == Some(1) {
                Some(self.measure_quest_recall(backend, q_rot, pooled_buf, bounds, cache)?)
            } else {
                None
            };
            if let Some(r) = recall {
                cache.last_quest_recall = Some(r);
            }
            return Ok(QsaSelection::TopBlocks(top_blocks));
        }

        let pooled_view = cache
            .active_pooled_index_keys(backend)?
            .ok_or_else(|| ModelError::InvalidShape("missing pooled QSA keys".into()))?;
        let mask = backend.qsa_build_mask(
            q_rot,
            &pooled_view,
            to_i32(cache.offset)?,
            to_i32(cache.raw_index_len)?,
            to_i32(self.compress_ratio)?,
            to_i32(self.block_topk)?,
        )?;
        Ok(QsaSelection::DenseMask(mask))
    }

    #[allow(clippy::cast_precision_loss)]
    fn measure_quest_recall(
        &self,
        backend: &MlxBackend,
        q_rot: &Tensor,
        pooled_buf: &Tensor,
        bounds: &Tensor,
        cache: &AttentionLayerCache,
    ) -> Result<[f32; 3], ModelError> {
        let exact = backend.qsa_select_topk_blocks(
            q_rot,
            pooled_buf,
            to_i32(cache.pooled_blocks)?,
            to_i32(cache.offset)?,
            to_i32(self.compress_ratio)?,
            to_i32(self.block_topk)?,
        )?;
        let exact_set: HashSet<i64> = exact.to_vec_i64()?.into_iter().collect();
        let denom = exact_set.len().max(1) as f32;
        // Probe selectivities matching 89% (512/576), 22% (128/576 = 295K eq), 11% (64/576 = 590K eq)
        // when P16 runs at 36,864 tokens (576 pages).
        let mut recalls = [1.0_f32; 3];
        for (slot, &kp) in recalls.iter_mut().zip([512usize, 128, 64].iter()) {
            let q_sel = backend.qsa_select_topk_quest(
                q_rot,
                pooled_buf,
                bounds,
                QsaQuestSelectParams {
                    valid_blocks: to_i32(cache.pooled_blocks)?,
                    valid_pages: to_i32(cache.quest_pages)?,
                    past_len: to_i32(cache.offset)?,
                    compress_ratio: to_i32(self.compress_ratio)?,
                    block_topk: to_i32(self.block_topk)?,
                    page_blocks: to_i32(QUEST_PAGE_BLOCKS)?,
                    page_topk: to_i32(kp)?,
                },
            )?;
            let hits = q_sel
                .to_vec_i64()?
                .into_iter()
                .filter(|id| exact_set.contains(id))
                .count();
            *slot = (hits as f32) / denom;
        }
        Ok(recalls)
    }
}

fn update_quest_pages(
    backend: &MlxBackend,
    cache: &mut AttentionLayerCache,
) -> Result<(), ModelError> {
    let total_pages = cache.pooled_blocks / QUEST_PAGE_BLOCKS;
    if total_pages <= cache.quest_pages {
        return Ok(());
    }
    let Some(pooled_buf) = cache.pooled_index_keys.as_ref() else {
        return Ok(());
    };
    let new_bounds = backend.qsa_build_quest_pages(
        pooled_buf,
        to_i32(cache.quest_pages)?,
        to_i32(total_pages)?,
        to_i32(QUEST_PAGE_BLOCKS)?,
    )?;
    cache.append_quest_pages(backend, &new_bounds)
}

fn to_i32(v: usize) -> Result<i32, ModelError> {
    i32::try_from(v).map_err(|_| ModelError::InvalidShape(format!("dimension {v} overflows i32")))
}
