//! Per-layer runtime cache state with preallocated zero-copy KV, ring-buffer QSA tail,
//! and incremental `Quest` super-page bounding boxes.

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, Tq4Tensor};

use crate::ModelError;
use crate::config::{LayerKind, Qwen4MoeTextConfig};
use crate::qwen4::cache_tq4::{
    KvQuantMode, append_axis2_4d, append_tq4_4d, reserve_attention_cache_typed, to_i32,
};

const KV_ALLOC_STEP: usize = 256;
const POOLED_BLOCK_STEP: usize = 64;
const QUEST_PAGE_STEP: usize = 64;

/// Mutable recurrent and convolution cache owned by a `GatedDeltaNet` layer.
#[derive(Default)]
pub struct GdnLayerCache {
    /// Trailing `conv_kernel_size - 1` frames `[B, K-1, conv_dim]`.
    pub conv_state: Option<Tensor>,
    /// Recurrent delta-rule state `[B, Hv, Dv, Dk]`.
    pub recurrent_state: Option<Tensor>,
    /// Optional PLE dilated conv state `[B, (K_ple-1)*ngram_size, hc_count*hidden]`.
    pub ple_conv_state: Option<Tensor>,
    /// Trailing `ngram_size - 1` token IDs for PLE n-gram hashing across steps.
    pub ple_token_history: Vec<i64>,
}

/// Mutable preallocated KV and QSA indexer cache owned by a softmax full-attention layer.
#[derive(Default)]
pub struct AttentionLayerCache {
    /// Precision mode for live KV storage (`Bf16` or `Block-H64` `TurboQuant4`).
    pub kv_mode: KvQuantMode,
    /// Preallocated rotated keys buffer `[B, num_kv_heads, cap, head_dim]` (`Bf16` mode).
    pub keys: Option<Tensor>,
    /// Preallocated values buffer `[B, num_kv_heads, cap, head_dim]` (`Bf16` mode).
    pub values: Option<Tensor>,
    /// Preallocated `Block-H64` TQ4 rotated keys (`TurboQuant4` mode).
    pub k_tq4: Option<Tq4Tensor>,
    /// Preallocated `Block-H64` TQ4 values (`TurboQuant4` mode).
    pub v_tq4: Option<Tq4Tensor>,
    /// O(1) ring buffer holding only the `0..(compress_ratio - 1)` unpooled trailing raw QSA
    /// indexer keys (`[B, 1..3, indexer_head_dim]`, max 768 bytes/layer instead of 256 MB at 1M).
    pub raw_index_tail: Option<Tensor>,
    /// Number of unpooled tokens currently stored in `raw_index_tail` (`0..compress_ratio`).
    pub raw_index_tail_len: usize,
    /// Preallocated block-4 pooled QSA keys `[B, 1, block_cap, indexer_head_dim]`.
    pub pooled_index_keys: Option<Tensor>,
    /// Preallocated packed RoPE-aware `Quest` super-page bounds `[B, 1, page_cap, 288]`
    /// (`[k_min(128) | k_max(128) | r_max_rope(32)]`).
    pub quest_bounds: Option<Tensor>,
    /// Valid token count written into `keys` and `values`.
    pub offset: usize,
    /// Cumulative 3D `M-RoPE` position delta (`<= 0`) applied to subsequent 1D `RoPE` offsets.
    pub mrope_position_delta: i32,
    /// Total QSA indexer tokens ingested (`pooled_blocks * compress_ratio + raw_index_tail_len`).
    pub raw_index_len: usize,
    /// Valid complete block count written into `pooled_index_keys`.
    pub pooled_blocks: usize,
    /// Valid complete `Quest` super-page count written into `quest_k_min` / `quest_k_max`.
    pub quest_pages: usize,
    /// Optional `Quest` override for quality audits: `Some(0)` forces exact 1-stage radix,
    /// `Some(k)` forces 2-level `Quest` with `page_topk = k`, `None` uses production default.
    pub qsa_quest_pages_override: Option<usize>,
    /// When true, records per-layer top-512 block recall `[k=256, k=64, k=32]` vs exact oracle.
    pub probe_quest_recall: bool,
    /// Last measured `[k=256, k=64, k=32]` top-512 block recall vs exact 1-stage oracle.
    pub last_quest_recall: Option<[f32; 3]>,
}

impl AttentionLayerCache {
    /// Appends rotated `new_k` and `new_v` (`[B, n_kv, L, D]`) in-place via `slice_update`,
    /// growing backing buffers in bounded increments, and returns active views.
    pub fn append_kv(
        &mut self,
        backend: &MlxBackend,
        new_k: &Tensor,
        new_v: &Tensor,
    ) -> Result<(Tensor, Tensor), ModelError> {
        let shape = new_k.shape();
        let b = shape.first().copied().unwrap_or(1);
        let n_kv = shape.get(1).copied().unwrap_or(1);
        let add_len = shape.get(2).copied().unwrap_or(0);
        let head_dim = shape.get(3).copied().unwrap_or(1);
        let prev_len = self.offset;
        let new_len = prev_len + add_len;

        let keys_buf = append_axis2_4d(
            backend,
            self.keys.take(),
            new_k,
            prev_len,
            new_len,
            (b, n_kv, head_dim),
            KV_ALLOC_STEP,
        )?;
        let vals_buf = append_axis2_4d(
            backend,
            self.values.take(),
            new_v,
            prev_len,
            new_len,
            (b, n_kv, head_dim),
            KV_ALLOC_STEP,
        )?;

        let end = [
            to_i32(b)?,
            to_i32(n_kv)?,
            to_i32(new_len)?,
            to_i32(head_dim)?,
        ];
        let active_k = backend.slice(&keys_buf, &[0, 0, 0, 0], &end)?;
        let active_v = backend.slice(&vals_buf, &[0, 0, 0, 0], &end)?;
        self.keys = Some(keys_buf);
        self.values = Some(vals_buf);
        self.offset = new_len;
        Ok((active_k, active_v))
    }

    /// Consumes `new_raw` (`[B, L, D]`) through the O(1) `raw_index_tail` ring buffer.
    ///
    /// Prepends any `1..compress_ratio-1` leftover tail, updates `raw_index_tail` with the new
    /// `0..compress_ratio-1` remainder, advances `raw_index_len`, and returns `Some(aligned)` of
    /// length `n_complete * compress_ratio` whenever at least one complete block is ready to pool.
    pub fn consume_raw_index_for_pooling(
        &mut self,
        backend: &MlxBackend,
        new_raw: &Tensor,
        compress_ratio: usize,
    ) -> Result<Option<Tensor>, ModelError> {
        let shape = new_raw.shape();
        let b = shape.first().copied().unwrap_or(1);
        let add_len = shape.get(1).copied().unwrap_or(0);
        let dim = shape.get(2).copied().unwrap_or(1);
        if add_len == 0 {
            return Ok(None);
        }

        let prev_buf = self.raw_index_tail.take();
        let prev_len = self.raw_index_tail_len;
        let combined = match prev_buf.as_ref() {
            Some(tail) if prev_len > 0 => {
                let tail_cap = tail.shape().get(1).copied().unwrap_or(0);
                let active_tail = if tail_cap > prev_len {
                    backend.slice(
                        tail,
                        &[0, 0, 0],
                        &[to_i32(b)?, to_i32(prev_len)?, to_i32(dim)?],
                    )?
                } else {
                    tail.clone()
                };
                backend.concat2(&active_tail, new_raw, 1)?
            }
            _ => new_raw.clone(),
        };
        let combined_len = prev_len + add_len;
        let complete_blocks = combined_len / compress_ratio;
        let aligned_len = complete_blocks * compress_ratio;
        let rem = combined_len - aligned_len;

        self.raw_index_len += add_len;
        self.raw_index_tail_len = rem;

        // Keep `raw_index_tail` permanently allocated at `[B, compress_ratio, dim]` so Direct Metal
        // decode step 1 NEVER hits a 10-layer realloc + sync eval. Never mutate `prev_buf` in-place
        // while `combined` lazily references `active_tail` (allocate a fresh 2 KB buffer instead).
        let b_i = to_i32(b)?;
        let cr_i = to_i32(compress_ratio)?;
        let d_i = to_i32(dim)?;
        if rem == 0 {
            self.raw_index_tail = Some(backend.zeros_like_dtype(&[b_i, cr_i, d_i], new_raw)?);
        } else {
            let rem_i = to_i32(rem)?;
            let tail_slice = if complete_blocks == 0 {
                combined.clone()
            } else {
                backend.slice(
                    &combined,
                    &[0, to_i32(aligned_len)?, 0],
                    &[b_i, to_i32(combined_len)?, d_i],
                )?
            };
            let fresh_tail = backend.zeros_like_dtype(&[b_i, cr_i, d_i], new_raw)?;
            let updated_tail = backend.slice_update_inplace(
                fresh_tail,
                &tail_slice,
                &[0, 0, 0],
                &[b_i, rem_i, d_i],
            )?;
            self.raw_index_tail = Some(updated_tail);
        }

        if complete_blocks == 0 {
            return Ok(None);
        }
        if rem == 0 {
            return Ok(Some(combined));
        }
        let aligned = backend.slice(&combined, &[0, 0, 0], &[b_i, to_i32(aligned_len)?, d_i])?;
        Ok(Some(aligned))
    }

    /// Bounded stride growth for pooled QSA index blocks (avoids 1-2 GB doubling spikes at 500K-1M).
    pub(super) fn next_pooled_block_cap(cur: usize, min_blks: usize) -> usize {
        let step = match cur {
            32_768.. => 16_384,
            8_192.. => 8_192,
            _ => cur.max(1024),
        };
        min_blks
            .max(cur.saturating_add(step))
            .next_multiple_of(1024)
    }

    /// Evaluates only this layer's active KV storage slabs and releases old slabs immediately.
    pub(super) fn eval_kv_buffers(&self, backend: &MlxBackend) -> Result<(), ModelError> {
        let mut ev = backend.eval_batch();
        if self.kv_mode == KvQuantMode::TurboQuant4 {
            if let Some(kt) = self.k_tq4.as_ref() {
                ev.push(&kt.codes);
                ev.push(&kt.scales);
            }
            if let Some(vt) = self.v_tq4.as_ref() {
                ev.push(&vt.codes);
                ev.push(&vt.scales);
            }
        } else {
            if let Some(k) = self.keys.as_ref() {
                ev.push(k);
            }
            if let Some(v) = self.values.as_ref() {
                ev.push(v);
            }
        }
        ev.eval()?;
        backend.clear_cache();
        Ok(())
    }

    /// Appends newly pooled QSA block keys `[B, 1, new_blocks, D]` in-place and returns the active view.
    pub fn append_pooled_index_keys(
        &mut self,
        backend: &MlxBackend,
        new_pooled: &Tensor,
    ) -> Result<Tensor, ModelError> {
        let shape = new_pooled.shape();
        let b = shape.first().copied().unwrap_or(1);
        let add_blocks = shape.get(2).copied().unwrap_or(0);
        let dim = shape.get(3).copied().unwrap_or(1);
        let prev_blocks = self.pooled_blocks;
        let new_blocks = prev_blocks + add_blocks;

        let buf = append_axis2_4d(
            backend,
            self.pooled_index_keys.take(),
            new_pooled,
            prev_blocks,
            new_blocks,
            (b, 1, dim),
            POOLED_BLOCK_STEP,
        )?;
        let active = backend.slice(
            &buf,
            &[0, 0, 0, 0],
            &[to_i32(b)?, 1, to_i32(new_blocks)?, to_i32(dim)?],
        )?;
        self.pooled_index_keys = Some(buf);
        self.pooled_blocks = new_blocks;
        Ok(active)
    }

    /// Appends newly computed packed `Quest` super-page bounds `[B, 1, new_pages, 288]`.
    pub fn append_quest_pages(
        &mut self,
        backend: &MlxBackend,
        new_bounds: &Tensor,
    ) -> Result<(), ModelError> {
        let shape = new_bounds.shape();
        let b = shape.first().copied().unwrap_or(1);
        let add_pages = shape.get(2).copied().unwrap_or(0);
        let dim = shape.get(3).copied().unwrap_or(288);
        if add_pages == 0 {
            return Ok(());
        }
        let prev_pages = self.quest_pages;
        let new_pages = prev_pages + add_pages;
        let buf = append_axis2_4d(
            backend,
            self.quest_bounds.take(),
            new_bounds,
            prev_pages,
            new_pages,
            (b, 1, dim),
            QUEST_PAGE_STEP,
        )?;
        self.quest_bounds = Some(buf);
        self.quest_pages = new_pages;
        Ok(())
    }

    /// Returns the active pooled block view `[B, 1, pooled_blocks, D]` if present.
    pub fn active_pooled_index_keys(
        &self,
        backend: &MlxBackend,
    ) -> Result<Option<Tensor>, ModelError> {
        let Some(buf) = self.pooled_index_keys.as_ref() else {
            return Ok(None);
        };
        let s = buf.shape();
        let (b, dim) = (
            s.first().copied().unwrap_or(1),
            s.get(3).copied().unwrap_or(1),
        );
        Ok(Some(backend.slice(
            buf,
            &[0, 0, 0, 0],
            &[to_i32(b)?, 1, to_i32(self.pooled_blocks)?, to_i32(dim)?],
        )?))
    }

    /// Appends packed `Block-H64` TQ4 `new_k` and `new_v` in-place into preallocated buffers.
    pub fn append_kv_tq4(
        &mut self,
        backend: &MlxBackend,
        new_k: &Tq4Tensor,
        new_v: &Tq4Tensor,
    ) -> Result<(), ModelError> {
        let add_len = new_k.codes.shape().get(2).copied().unwrap_or(0);
        let prev_len = self.offset;
        let new_len = prev_len + add_len;
        let k_buf = append_tq4_4d(backend, self.k_tq4.take(), new_k, prev_len, new_len)?;
        let v_buf = append_tq4_4d(backend, self.v_tq4.take(), new_v, prev_len, new_len)?;
        self.k_tq4 = Some(k_buf);
        self.v_tq4 = Some(v_buf);
        self.offset = new_len;
        Ok(())
    }

    /// Returns total device memory bytes occupied by this layer's live K/V buffers.
    #[must_use]
    pub fn kv_nbytes(&self) -> u64 {
        opt_nbytes(self.keys.as_ref())
            + opt_nbytes(self.values.as_ref())
            + self.k_tq4.as_ref().map_or(0, Tq4Tensor::nbytes)
            + self.v_tq4.as_ref().map_or(0, Tq4Tensor::nbytes)
    }

    /// Returns total device memory bytes occupied by QSA indexer state (tail + pooled + Quest).
    #[must_use]
    pub fn indexer_nbytes(&self) -> u64 {
        opt_nbytes(self.raw_index_tail.as_ref())
            + opt_nbytes(self.pooled_index_keys.as_ref())
            + opt_nbytes(self.quest_bounds.as_ref())
    }
}

/// Cache slot matching one decoder layer in [`crate::Qwen4MoeModel`].
pub enum LayerCache {
    /// Cache for a `linear_attention` (`GatedDeltaNet`) layer.
    Gdn(GdnLayerCache),
    /// Cache for a `full_attention` (`QSA`/`GQA`) layer.
    Attention(AttentionLayerCache),
}

/// Full sequence cache spanning all decoder layers of a `Qwen4-35B-A3B` model.
pub struct Qwen4Cache {
    /// One cache slot per decoder layer in model order.
    pub layers: Vec<LayerCache>,
}

impl Qwen4Cache {
    /// Allocates an empty cache matching the layer layout of `config` (`Bf16` KV default).
    #[must_use]
    pub fn new(config: &Qwen4MoeTextConfig) -> Self {
        Self::new_with_kv_mode(config, KvQuantMode::Bf16)
    }

    /// Allocates an empty cache using the specified [`KvQuantMode`] (`Bf16` or `TurboQuant4`).
    #[must_use]
    pub fn new_with_kv_mode(config: &Qwen4MoeTextConfig, kv_mode: KvQuantMode) -> Self {
        let layers = config
            .layer_types
            .iter()
            .map(|&kind| match kind {
                LayerKind::LinearAttention => LayerCache::Gdn(GdnLayerCache::default()),
                LayerKind::FullAttention => LayerCache::Attention(AttentionLayerCache {
                    kv_mode,
                    ..AttentionLayerCache::default()
                }),
            })
            .collect();
        Self { layers }
    }

    fn attn_layers(&self) -> impl Iterator<Item = &AttentionLayerCache> {
        self.layers.iter().filter_map(|slot| match slot {
            LayerCache::Attention(attn) => Some(attn),
            LayerCache::Gdn(_) => None,
        })
    }

    /// Returns total live K/V cache bytes across all softmax attention layers.
    #[must_use]
    pub fn kv_nbytes(&self) -> u64 {
        self.attn_layers().map(AttentionLayerCache::kv_nbytes).sum()
    }

    /// Returns total live QSA indexer cache bytes across all softmax attention layers.
    #[must_use]
    pub fn indexer_nbytes(&self) -> u64 {
        self.attn_layers()
            .map(AttentionLayerCache::indexer_nbytes)
            .sum()
    }

    /// Returns total live GDN recurrent/conv state bytes across all linear-attention layers.
    #[must_use]
    pub fn gdn_nbytes(&self) -> u64 {
        self.layers
            .iter()
            .filter_map(|slot| match slot {
                LayerCache::Gdn(g) => Some(
                    opt_nbytes(g.conv_state.as_ref())
                        + opt_nbytes(g.recurrent_state.as_ref())
                        + opt_nbytes(g.ple_conv_state.as_ref()),
                ),
                LayerCache::Attention(_) => None,
            })
            .sum()
    }

    /// Returns the number of tokens currently cached (read from the first attention layer).
    #[must_use]
    pub fn offset(&self) -> usize {
        self.attn_layers().next().map_or(0, |attn| attn.offset)
    }

    /// Pre-allocates or pre-grows KV, QSA, and `Quest` buffers for `total_tokens` (`+256` headroom),
    /// materializing and freeing old buffers immediately if any live layer grew.
    pub fn reserve_tokens(
        &mut self,
        backend: &MlxBackend,
        config: &Qwen4MoeTextConfig,
        total_tokens: usize,
    ) -> Result<(), ModelError> {
        self.reserve_tokens_typed(backend, config, total_tokens, false)
    }

    /// Same as [`Self::reserve_tokens`], specifying whether empty buffers should use `F16` (`true`)
    /// or `BF16` (`false`) to match FP16 checkpoints cleanly.
    pub(crate) fn reserve_tokens_typed(
        &mut self,
        backend: &MlxBackend,
        config: &Qwen4MoeTextConfig,
        total_tokens: usize,
        act_is_f16: bool,
    ) -> Result<(), ModelError> {
        let was_populated = self.offset() > 0;
        let mut grew_since_eval = 0usize;
        for idx in 0..self.layers.len() {
            let grew = if let LayerCache::Attention(attn) = &mut self.layers[idx] {
                reserve_attention_cache_typed(backend, attn, config, total_tokens, act_is_f16)?
            } else {
                false
            };
            if grew && was_populated {
                grew_since_eval += 1;
                if grew_since_eval >= 2 {
                    self.materialize(backend)?;
                    backend.clear_cache();
                    grew_since_eval = 0;
                }
            }
        }
        if was_populated && grew_since_eval > 0 {
            self.materialize(backend)?;
            backend.clear_cache();
        }
        Ok(())
    }

    /// Configures `Quest` override and optional exact-vs-Quest recall probing on all QSA layers.
    pub fn configure_quest_audit(&mut self, pages_override: Option<usize>, probe_recall: bool) {
        for slot in &mut self.layers {
            if let LayerCache::Attention(attn) = slot {
                attn.qsa_quest_pages_override = pages_override;
                attn.probe_quest_recall = probe_recall;
            }
        }
    }

    /// Collects the latest per-layer `[k=256, k=64, k=32]` top-512 `Quest` recall probes.
    #[must_use]
    pub fn quest_recall_probes(&self) -> Vec<[f32; 3]> {
        self.attn_layers()
            .filter_map(|attn| attn.last_quest_recall)
            .collect()
    }
}

fn opt_nbytes(t: Option<&Tensor>) -> u64 {
    t.map_or(0, |arr| arr.nbytes().as_bytes())
}
