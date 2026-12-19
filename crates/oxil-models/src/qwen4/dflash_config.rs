//! Configuration parser and constant-size sliding-window KV ring for `DFlash2` draft models.

use std::fs;
use std::path::Path;

use oxil_backend::{MlxBackend, Tensor};
use serde::Deserialize;

use crate::ModelError;
use crate::qwen4::dflash_conv::to_i32;
use crate::qwen4::direct_scratch::CachedDirectRing;

/// Which Qwen4 target hidden-state reduction is captured at each `target_layer_ids[i]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DFlashTapMode {
    /// Mean across the 4 target Hyper-Connection streams immediately after layer `k`
    /// (`SpecForge` `"layer_output_mean"`).
    LayerOutputMean,
    /// Mixed single stream produced by layer `k + 1`'s `attn_hyper_connection`
    /// (`SpecForge` `"post_next_hc_mix"`, default for `Qwen4-35B-A3B-Dflash2`).
    #[default]
    PostNextHcMix,
}

/// Parsed configuration for a `DFlash2DraftModel` checkpoint directory.
#[derive(Debug, Clone)]
pub struct DFlashConfig {
    /// Draft transformer hidden dimension (`2048` on Qwen4-35B-A3B).
    pub hidden_size: usize,
    /// Shared target vocabulary size (`248320`).
    pub vocab_size: usize,
    /// Number of causal sliding-window draft decoder layers (`5`).
    pub num_hidden_layers: usize,
    /// Dense `SwiGLU` MLP intermediate width (`6144`).
    pub intermediate_size: usize,
    /// Number of query attention heads (`16`).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`2`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Sliding window length for draft self-attention (`2048`).
    pub sliding_window: usize,
    /// Whether draft self-attention uses a causal mask (`true` on Qwen4 `DFlash2`).
    pub is_causal: bool,
    /// Rotary embedding theta base (`10_000_000.0`).
    pub rope_theta: f32,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Total verification block width including anchor (`8` = 1 anchor + 7 proposals).
    pub block_size: usize,
    /// Target model decoder layer indices tapped for context features (`[19, 23, 27, 31, 35]`).
    pub target_layer_ids: Vec<usize>,
    /// Mask token ID filling proposal slots `1..block_size` (`248077` = `<|MASK|>`).
    pub mask_token_id: u32,
    /// Grouped causal convolution tap count (`2`, or `0` to disable).
    pub conv_kernel_size: usize,
    /// Channels per dynamic convolution group (`16`).
    pub conv_group_size: usize,
    /// Low-rank dimension of the `CandidateSelector` codebooks (`256`).
    pub selector_rank: usize,
    /// Number of unary top-k candidates scored per proposal slot (`16`).
    pub selector_top_k: usize,
    /// Scalar multiplier applied to unary logits before selector scoring (`1.0`).
    pub output_multiplier: f32,
    /// Optional softcap `tanh(x / cap) * cap` applied to unary logits.
    pub final_logit_softcapping: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawDFlashConfig {
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default = "default_sliding_window")]
    sliding_window: usize,
    #[serde(default = "default_true")]
    is_causal: bool,
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    block_size: Option<usize>,
    dflash_config: RawDFlashInner,
}

#[derive(Debug, Deserialize)]
struct RawDFlashInner {
    block_size: Option<usize>,
    target_layer_ids: Vec<usize>,
    mask_token_id: u32,
    #[serde(default)]
    conv_kernel_size: usize,
    #[serde(default = "default_conv_group")]
    conv_group_size: usize,
    #[serde(default)]
    selector_rank: usize,
    #[serde(default = "default_selector_topk")]
    selector_top_k: usize,
    #[serde(default = "default_one")]
    output_multiplier: f32,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
}

const fn default_sliding_window() -> usize {
    2048
}
const fn default_true() -> bool {
    true
}
const fn default_rope_theta() -> f32 {
    10_000_000.0
}
const fn default_rms_eps() -> f32 {
    1e-6
}
const fn default_conv_group() -> usize {
    16
}
const fn default_selector_topk() -> usize {
    16
}
const fn default_one() -> f32 {
    1.0
}

impl DFlashConfig {
    /// Parses `<dflash_dir>/config.json` and validates structural invariants.
    pub fn from_dir(dflash_dir: &Path) -> Result<Self, ModelError> {
        let path = dflash_dir.join("config.json");
        let raw = fs::read_to_string(&path).map_err(|source| ModelError::ConfigIo {
            path: path.clone(),
            source,
        })?;
        let parsed: RawDFlashConfig = serde_json::from_str(&raw)?;
        let block_size = parsed
            .dflash_config
            .block_size
            .or(parsed.block_size)
            .unwrap_or(8);
        if !(2..=8).contains(&block_size) {
            return Err(ModelError::InvalidShape(format!(
                "DFlash2 block_size {block_size} must be in 2..=8"
            )));
        }
        if parsed.dflash_config.target_layer_ids.is_empty() {
            return Err(ModelError::InvalidShape(
                "DFlash2 target_layer_ids must not be empty".into(),
            ));
        }
        if parsed.dflash_config.conv_kernel_size > 0
            && (parsed.dflash_config.conv_group_size == 0
                || !parsed
                    .hidden_size
                    .is_multiple_of(parsed.dflash_config.conv_group_size))
        {
            return Err(ModelError::InvalidShape(format!(
                "DFlash2 hidden_size {} not divisible by conv_group_size {}",
                parsed.hidden_size, parsed.dflash_config.conv_group_size
            )));
        }
        Ok(Self {
            hidden_size: parsed.hidden_size,
            vocab_size: parsed.vocab_size,
            num_hidden_layers: parsed.num_hidden_layers,
            intermediate_size: parsed.intermediate_size,
            num_attention_heads: parsed.num_attention_heads,
            num_key_value_heads: parsed.num_key_value_heads,
            head_dim: parsed.head_dim,
            sliding_window: parsed.sliding_window,
            is_causal: parsed.is_causal,
            rope_theta: parsed.rope_theta,
            rms_norm_eps: parsed.rms_norm_eps,
            block_size,
            target_layer_ids: parsed.dflash_config.target_layer_ids,
            mask_token_id: parsed.dflash_config.mask_token_id,
            conv_kernel_size: parsed.dflash_config.conv_kernel_size,
            conv_group_size: parsed.dflash_config.conv_group_size,
            selector_rank: parsed.dflash_config.selector_rank,
            selector_top_k: parsed.dflash_config.selector_top_k,
            output_multiplier: parsed.dflash_config.output_multiplier,
            final_logit_softcapping: parsed.dflash_config.final_logit_softcapping,
        })
    }

    /// Number of drafted proposal tokens per verification block (`block_size - 1`).
    #[must_use]
    pub const fn num_proposals(&self) -> usize {
        self.block_size - 1
    }
}

#[derive(Clone)]
pub(super) struct LayerKvSlot {
    pub(super) keys: Option<Tensor>,
    pub(super) values: Option<Tensor>,
}

/// Constant-size (`<= 10.5 MB` BF16) preallocated circular sliding-window KV ring for `DFlash2`.
#[derive(Clone)]
pub struct DFlashKvRing {
    pub(super) layers: Vec<LayerKvSlot>,
    pub(super) max_ctx_tokens: usize,
    pub(super) seq_pos: usize,
    pub(super) ctx_len: usize,
    pub(super) write_head: usize,
    /// Circular bitmasks tracking whether each of the last 64 committed tokens fell outside
    /// Qwen4's narrow Latin/code (`[0..95744) U [248000..248320)`) or CJK (`[0..148288) U ...`)
    /// vocabulary subsets, enabling zero-copy 38.7%/59.8% draft `lm_head` slicing (100% lossless).
    pub(super) non_narrow_mask: u64,
    pub(super) non_cjk_mask: u64,
}

/// Exact `O(1)` rewind snapshot of [`DFlashKvRing`] for `HotCheckpoint` cancel/edit recovery.
#[derive(Clone)]
pub struct DFlashKvSnap {
    inner: DFlashKvRing,
}

impl DFlashKvSnap {
    /// Returns device bytes retained by this rewind snapshot's sliding-window KV tensors.
    #[must_use]
    pub fn approx_bytes(&self) -> u64 {
        self.inner.nbytes()
    }
}

impl DFlashKvRing {
    /// Allocates an empty sliding-window ring matching `cfg`.
    #[must_use]
    pub fn new(cfg: &DFlashConfig) -> Self {
        let max_ctx_tokens = cfg.sliding_window.saturating_sub(cfg.block_size).max(1);
        Self {
            layers: vec![
                LayerKvSlot {
                    keys: None,
                    values: None,
                };
                cfg.num_hidden_layers
            ],
            max_ctx_tokens,
            seq_pos: 0,
            ctx_len: 0,
            write_head: 0,
            non_narrow_mask: 0,
            non_cjk_mask: 0,
        }
    }

    /// Records committed tokens in the 64-token vocabulary-subset window used to narrow `DFlash2`
    /// draft `lm_head` projections cleanly without ever dropping accuracy on CJK or rare scripts.
    pub fn observe_token_ids(&mut self, tokens: &[oxil_backend::TokenId]) {
        for &tok in tokens {
            let id = tok.0;
            let in_special = (248_000..248_320).contains(&id);
            let in_narrow = id < 95_744 || in_special;
            let in_cjk = id < 148_288 || in_special;
            self.non_narrow_mask = (self.non_narrow_mask << 1) | u64::from(!in_narrow);
            self.non_cjk_mask = (self.non_cjk_mask << 1) | u64::from(!in_cjk);
        }
    }

    /// Selects `(prefix_rows, tail_start, tail_rows)` for Qwen4's 248,320 vocabulary, or `None`
    /// when full vocabulary projection is needed.
    #[must_use]
    pub const fn draft_vocab_subset(
        &self,
        vocab_size: usize,
        anchor: oxil_backend::TokenId,
    ) -> Option<(i32, i32, i32)> {
        if vocab_size != 248_320 {
            return None;
        }
        let id = anchor.0;
        let in_special = id >= 248_000 && id < 248_320;
        if self.non_narrow_mask == 0 && (id < 95_744 || in_special) {
            return Some((95_744, 248_000, 320));
        }
        if self.non_cjk_mask == 0 && (id < 148_288 || in_special) {
            return Some((148_288, 248_000, 320));
        }
        None
    }

    /// Global target sequence position corresponding to the next unverified anchor token.
    #[must_use]
    pub const fn seq_pos(&self) -> usize {
        self.seq_pos
    }

    /// Number of committed context tokens currently resident in the sliding window.
    #[must_use]
    pub const fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    /// Maximum context tokens kept inside the sliding window (`sliding_window - block_size`).
    #[must_use]
    pub const fn max_ctx_tokens(&self) -> usize {
        self.max_ctx_tokens
    }

    /// Advances `seq_pos` without appending KVs for prefix spans older than the sliding window.
    ///
    /// Clears any previously resident KV slices so the ring never bridges an un-appended `RoPE` gap.
    pub fn advance_skipped_prefix(&mut self, skipped_tokens: usize) {
        if skipped_tokens == 0 {
            return;
        }
        for slot in &mut self.layers {
            slot.keys = None;
            slot.values = None;
        }
        self.ctx_len = 0;
        self.write_head = 0;
        self.seq_pos = self.seq_pos.saturating_add(skipped_tokens);
    }

    /// Captures an exact `O(1)` snapshot (shallow clones of 5 small `<= 1 MB` KV tensors).
    #[must_use]
    pub fn snapshot(&self) -> DFlashKvSnap {
        DFlashKvSnap {
            inner: self.clone(),
        }
    }

    /// Restores the ring to an earlier `HotCheckpoint` snapshot in `O(1)`.
    pub fn restore(&mut self, snap: &DFlashKvSnap) {
        *self = snap.inner.clone();
    }

    /// Evaluates all resident KV tensors in a single `EvalBatch` (prevents lazy graph retention).
    pub fn materialize(&self, backend: &MlxBackend) -> Result<(), ModelError> {
        let mut ev = backend.eval_batch();
        for slot in &self.layers {
            if let Some(k) = slot.keys.as_ref() {
                ev.push(k);
            }
            if let Some(v) = slot.values.as_ref() {
                ev.push(v);
            }
        }
        ev.eval()?;
        Ok(())
    }

    /// Total live GPU bytes currently held by this sliding-window ring.
    #[must_use]
    pub fn nbytes(&self) -> u64 {
        self.layers
            .iter()
            .map(|s| {
                s.keys.as_ref().map_or(0, |t| t.nbytes().as_bytes())
                    + s.values.as_ref().map_or(0, |t| t.nbytes().as_bytes())
            })
            .sum()
    }

    pub(super) fn validate_direct_readonly(
        &self,
        backend: &MlxBackend,
        n_layers: usize,
        n_ctx: usize,
    ) -> Result<bool, ModelError> {
        if self.layers.len() != n_layers {
            return Ok(false);
        }
        if n_ctx > 0 && (self.max_ctx_tokens == 0 || self.write_head >= self.max_ctx_tokens) {
            return Ok(false);
        }
        let mut ring_dt: Option<u32> = None;
        let mut saw_none = false;
        for slot in &self.layers {
            match (slot.keys.as_ref(), slot.values.as_ref()) {
                (Some(k), Some(v)) => {
                    let ki = backend.inspect_metal_buf(k)?;
                    let vi = backend.inspect_metal_buf(v)?;
                    if !ki.is_contiguous
                        || !vi.is_contiguous
                        || ki.dtype != vi.dtype
                        || (ki.dtype != 0 && ki.dtype != 1)
                        || ring_dt.is_some_and(|d| d != ki.dtype)
                    {
                        return Ok(false);
                    }
                    ring_dt = Some(ki.dtype);
                }
                (None, None) => saw_none = true,
                _ => return Ok(false),
            }
        }
        Ok(!(n_ctx > 0 && saw_none && ring_dt == Some(1)))
    }

    /// Extracts (or reuses cached) detached Direct Metal buffer descriptors for all ring layers.
    #[allow(clippy::too_many_lines)]
    pub(super) fn prepare_direct_buffers(
        &mut self,
        backend: &MlxBackend,
        n_layers: usize,
        num_kv_heads: usize,
        n_ctx: usize,
        cached_slot: Option<&mut Option<CachedDirectRing>>,
    ) -> Result<Option<(CachedDirectRing, bool)>, ModelError> {
        if let Some(slot) = cached_slot.as_deref()
            && let Some(cached) = slot.as_ref()
            && cached.matches(self, n_layers, n_ctx)
        {
            return Ok(Some((cached.clone(), true)));
        }
        if !self.validate_direct_readonly(backend, n_layers, n_ctx)? {
            return Ok(None);
        }
        let max_ctx = self.max_ctx_tokens;
        let n_kv = to_i32(num_kv_heads)?;
        let max_ctx_i32 = to_i32(max_ctx)?;
        let mut k_bufs = Vec::with_capacity(n_layers);
        let mut k_offs = Vec::with_capacity(n_layers);
        let mut v_bufs = Vec::with_capacity(n_layers);
        let mut v_offs = Vec::with_capacity(n_layers);
        let mut ring_dtype: Option<u32> = None;

        if n_ctx > 0 {
            let mut ev = backend.eval_batch();
            let mut need_eval = false;
            for slot in &mut self.layers {
                if slot.keys.is_none() {
                    let z = backend.zeros_bf16(&[1, n_kv, max_ctx_i32, 128])?;
                    ev.push(&z);
                    need_eval = true;
                    slot.keys = Some(z);
                }
                if slot.values.is_none() {
                    let z = backend.zeros_bf16(&[1, n_kv, max_ctx_i32, 128])?;
                    ev.push(&z);
                    need_eval = true;
                    slot.values = Some(z);
                }
            }
            if need_eval {
                ev.eval()?;
            }
            // Mandatory batch CoW detach gate: protects `DFlashKvSnap` in ONE Metal blit CB!
            let mut mut_refs: Vec<&mut Tensor> = Vec::with_capacity(n_layers * 2);
            for slot in &mut self.layers {
                mut_refs.push(
                    slot.keys
                        .as_mut()
                        .ok_or_else(|| ModelError::InvalidShape("missing ring key slot".into()))?,
                );
                mut_refs.push(
                    slot.values
                        .as_mut()
                        .ok_or_else(|| ModelError::InvalidShape("missing ring val slot".into()))?,
                );
            }
            let infos = backend.ensure_mutable_metal_buf_batch(&mut mut_refs)?;
            for pair in infos.as_chunks::<2>().0 {
                let (k_info, v_info) = (pair[0], pair[1]);
                if k_info.dtype != v_info.dtype || (k_info.dtype != 0 && k_info.dtype != 1) {
                    return Ok(None);
                }
                if ring_dtype.is_some_and(|d| d != k_info.dtype) {
                    return Ok(None);
                }
                ring_dtype = Some(k_info.dtype);
                k_bufs.push(k_info.raw.mtl_buf);
                k_offs.push(k_info.raw.offset);
                v_bufs.push(v_info.raw.mtl_buf);
                v_offs.push(v_info.raw.offset);
            }
        } else {
            for slot in &self.layers {
                if let (Some(k), Some(v)) = (slot.keys.as_ref(), slot.values.as_ref()) {
                    let ki = backend.inspect_metal_buf(k)?;
                    let vi = backend.inspect_metal_buf(v)?;
                    if !ki.is_contiguous
                        || !vi.is_contiguous
                        || ki.dtype != vi.dtype
                        || (ki.dtype != 0 && ki.dtype != 1)
                    {
                        return Ok(None);
                    }
                    if ring_dtype.is_some_and(|d| d != ki.dtype) {
                        return Ok(None);
                    }
                    ring_dtype = Some(ki.dtype);
                    k_bufs.push(ki.raw.mtl_buf);
                    k_offs.push(ki.raw.offset);
                    v_bufs.push(vi.raw.mtl_buf);
                    v_offs.push(vi.raw.offset);
                } else {
                    k_bufs.push(0);
                    k_offs.push(0);
                    v_bufs.push(0);
                    v_offs.push(0);
                }
            }
        }
        let built = CachedDirectRing {
            k_bufs,
            k_offs,
            v_bufs,
            v_offs,
            ring_is_f16: ring_dtype == Some(1),
            max_ctx,
            writable: n_ctx > 0,
        };
        if let Some(slot) = cached_slot
            && (n_ctx > 0 || slot.is_none())
        {
            *slot = Some(built.clone());
        }
        Ok(Some((built, false)))
    }
}
