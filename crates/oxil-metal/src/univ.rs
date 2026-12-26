//! Safe Rust handle to OXIL's Universal Direct Metal 4 Transformer + `DFlash2` engine.

use crate::MetalError;
use crate::ffi_sampling::GpuSampleRowDescFfi;
use crate::ffi_univ::raw_univ;

static SPLASH_CACHE: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Opt in before model creation. `None` runs calibration without disk caching.
pub fn enable_splash_m1(cache: Option<&std::path::Path>) {
    SPLASH_CACHE.get_or_init(|| {
        cache
            .and_then(std::path::Path::to_str)
            .unwrap_or_default()
            .to_owned()
    });
}

pub use crate::ffi_univ::raw_univ::{
    UnivBatchDFlashLaneDesc, UnivBatchDFlashOut, UnivBatchSpecLaneDesc, UnivBufDesc,
    UnivDFlashDesc, UnivDFlashLayerDesc, UnivDraftLatticeOut, UnivInitDesc, UnivLayerDesc,
    UnivLinearDesc, UnivSampleOut, UnivSampleRowDesc, UnivTreeKickOut, UnivVerification,
};

fn convert_sample_rows(rows: &[GpuSampleRowDescFfi]) -> Vec<UnivSampleRowDesc> {
    rows.iter()
        .map(|r| UnivSampleRowDesc {
            temperature: r.temperature,
            top_p: r.top_p,
            min_p: r.min_p,
            top_k: r.top_k,
            repetition_penalty: r.repetition_penalty,
            frequency_penalty: r.frequency_penalty,
            presence_penalty: r.presence_penalty,
            u_draw: r.u_draw,
            u_accept: r.u_accept,
            draft_child_id: r.draft_child_id,
            row_flags: r.row_flags,
            lane_id: r.lane_id,
            lane_row_first: r.lane_row_first,
            ancestors_mask: r.ancestors_mask,
            mask_row_idx: r.mask_row_idx,
            exclude_eos: r.exclude_eos,
        })
        .collect()
}

/// Pure Direct Metal 3.1/3.2/4.0 execution engine for any standard/hybrid Transformer family
/// (`Muse Glimmer`, `Llama`, `Qwen2`, `Qwen3`, `Gemma2`, `Gemma3`, `Mistral`) with optional
/// companion `DFlash2` block-diffusion speculative decoding.
pub struct DirectUnivEngine {
    handle: u64,
    vocab_size: usize,
    has_dflash: bool,
    dflash_block_size: usize,
    kv_mode: u32,
}

/// Alias matching Wave 2D naming (`UnivMetalEngine` == [`DirectUnivEngine`]).
pub type UnivMetalEngine = DirectUnivEngine;

// SAFETY: Every C++ FFI entrypoint serializes through the engine's internal `std::mutex` and
// Metal command stream, allowing safe `Arc<DirectUnivEngine>` sharing across worker and `/health`.
#[allow(unsafe_code)]
unsafe impl Send for DirectUnivEngine {}
#[allow(unsafe_code)]
unsafe impl Sync for DirectUnivEngine {}

impl DirectUnivEngine {
    /// Verify a draft. Empty logits request greedy IDs; positive temperature enables sparse readback.
    pub fn verify_draft(
        &self,
        draft: &[u32],
        logits: &mut [f32],
        tree: bool,
        sparse_temp: f32,
    ) -> Result<UnivVerification, MetalError> {
        raw_univ::oxil_metal_univ_verify(self.handle, draft, logits, tree, sparse_temp)
            .map_err(MetalError::from)
    }

    /// Select a verified node and its ancestors for the following commit.
    pub fn select_leaf(&self, leaf: u32) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_select_leaf(self.handle, leaf).map_err(MetalError::from)
    }

    /// Opt-in adaptation, unless a valid fixed block was requested.
    #[must_use]
    pub fn adaptive_dflash_block(&self) -> bool {
        raw_univ::oxil_metal_univ_adaptive_block(self.handle).unwrap_or(false)
    }

    /// Maps zero-copy safetensors shards, compiles Metal pipelines, and allocates KV caches.
    pub fn create(desc: &UnivInitDesc) -> Result<Self, MetalError> {
        let cache = SPLASH_CACHE.get().map(String::as_str);
        let handle =
            raw_univ::oxil_metal_univ_create(desc, cache.is_some(), cache.unwrap_or_default())?;
        let kv_mode = raw_univ::oxil_metal_univ_kv_mode(handle).unwrap_or(desc.kv_mode);
        Ok(Self {
            handle,
            vocab_size: desc.vocab_size as usize,
            has_dflash: desc.dflash.enabled,
            dflash_block_size: desc.dflash.block_size as usize,
            kv_mode,
        })
    }

    /// Runs the standalone GPU math self-test (`q4_gs32_zpf16`, tree-mask, `kv_path_commit`,
    /// fused `attn_gate`, narrow-vocab, `multi4`, indirect Split-K, and `accept_tree_greedy`).
    #[must_use]
    pub fn selftest() -> bool {
        raw_univ::oxil_metal_univ_selftest()
    }

    /// Returns whether a companion `DFlash2` drafter is loaded and active.
    #[must_use]
    pub const fn has_dflash(&self) -> bool {
        self.has_dflash
    }

    /// Returns the configured `DFlash2` draft block size (e.g. `16` for Muse Glimmer 1.5).
    #[must_use]
    pub const fn dflash_block_size(&self) -> usize {
        self.dflash_block_size
    }

    /// Returns vocabulary size.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Returns active full-attention KV cache mode label (`"bf16"`, `"tq4"`, or `"q4_asym"`).
    #[must_use]
    pub const fn kv_mode_name(&self) -> &'static str {
        match self.kv_mode {
            0 => "bf16",
            1 => "tq4",
            _ => "q4_asym",
        }
    }

    /// Observes committed tokens into the active slot's 64-token 3-tier narrow vocabulary window.
    pub fn vocab_observe(&self, token_ids: &[u32]) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_vocab_observe(self.handle, token_ids).map_err(MetalError::from)
    }

    /// Resets KV cache position and `DFlash2` ring buffer to empty on the active slot.
    pub fn reset(&self) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_reset(self.handle).map_err(MetalError::from)
    }

    /// Runs an isolated Metal 3 / ANE prefill comparison on an empty Glimmer
    /// engine. Returns whether the last-token logits passed KL and greedy checks
    /// and, in the default checked trial, matched the GPU bit for bit.
    /// No experimental KV state is retained.
    pub fn compare_ane_prefill(&mut self, tokens: &[u32]) -> Result<bool, MetalError> {
        raw_univ::oxil_metal_univ_compare_ane(self.handle, tokens).map_err(MetalError::from)
    }

    /// Rewinds KV cache to `keep_pos` tokens (for `HotSession` prefix reuse & `Esc` rewind).
    pub fn truncate(&self, keep_pos: u32) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_truncate(self.handle, keep_pos).map_err(MetalError::from)
    }

    /// Current KV cache token count.
    pub fn kv_pos(&self) -> Result<u32, MetalError> {
        raw_univ::oxil_metal_univ_kv_pos(self.handle).map_err(MetalError::from)
    }

    /// Current allocated KV cache footprint in bytes.
    pub fn kv_bytes(&self) -> Result<u64, MetalError> {
        raw_univ::oxil_metal_univ_kv_bytes(self.handle).map_err(MetalError::from)
    }

    /// Prefills `token_ids` in chunked Metal 4 command buffers and returns the greedy next token.
    pub fn prefill(
        &self,
        token_ids: &[u32],
        out_logits: Option<&mut [f32]>,
    ) -> Result<u32, MetalError> {
        if let Some(buf) = out_logits {
            raw_univ::oxil_metal_univ_prefill(self.handle, token_ids, true, buf)
                .map_err(MetalError::from)
        } else {
            let mut empty = [];
            raw_univ::oxil_metal_univ_prefill(self.handle, token_ids, false, &mut empty)
                .map_err(MetalError::from)
        }
    }

    /// Decodes `M = token_ids.len()` linear tokens in ONE Metal 3/4 command buffer.
    pub fn decode_step(
        &self,
        token_ids: &[u32],
        out_logits: Option<&mut [f32]>,
    ) -> Result<Vec<u32>, MetalError> {
        if let Some(buf) = out_logits {
            raw_univ::oxil_metal_univ_decode_step(self.handle, token_ids, true, buf)
                .map_err(MetalError::from)
        } else {
            let mut empty = [];
            raw_univ::oxil_metal_univ_decode_step(self.handle, token_ids, false, &mut empty)
                .map_err(MetalError::from)
        }
    }

    /// Verifies an arbitrary topological speculative tree (`1 <= L <= 16`) in ONE Metal 3/4 CB.
    pub fn decode_tree_step(
        &self,
        token_ids: &[u32],
        parents: &[i8],
        out_logits: Option<&mut [f32]>,
    ) -> Result<Vec<u32>, MetalError> {
        if let Some(buf) = out_logits {
            raw_univ::oxil_metal_univ_decode_tree_step(self.handle, token_ids, parents, true, buf)
                .map_err(MetalError::from)
        } else {
            let mut empty = [];
            raw_univ::oxil_metal_univ_decode_tree_step(
                self.handle,
                token_ids,
                parents,
                false,
                &mut empty,
            )
            .map_err(MetalError::from)
        }
    }

    /// Stage 1 + async Stage 2 kick: verifies a greedy speculative tree on GPU, runs GPU greedy
    /// acceptance, asynchronously kicks KV compaction + 5L `DFlash2` lookahead on `stream_tail`,
    /// and returns accepted path metadata immediately once Stage 1 completes.
    pub fn decode_tree_step_and_kick_ahead(
        &self,
        token_ids: &[u32],
        parents: &[i8],
        remaining_budget: u32,
        eos_ids: &[u32],
        draft_block_size: u32,
    ) -> Result<UnivTreeKickOut, MetalError> {
        raw_univ::oxil_metal_univ_decode_tree_step_and_kick_ahead(
            self.handle,
            token_ids,
            parents,
            remaining_budget,
            eos_ids,
            draft_block_size,
        )
        .map_err(MetalError::from)
    }

    /// Stage 1 + async Stage 2 kick for sampled (`temp > 0`) and/or penalized (`presence_penalty`)
    /// decoding: zero-readback GPU exact sampling (`encode_gpu_sampling`) + GPU acceptance + async
    /// KV compaction and 5L `DFlash2` lookahead on `stream_tail`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_tree_step_sampled_and_kick_ahead(
        &self,
        token_ids: &[u32],
        parents: &[i8],
        rows: &[GpuSampleRowDescFfi],
        penalty_words: &[u32],
        penalty_stride: u32,
        constraint_mask: &[u32],
        mask_words_per_row: u32,
        remaining_budget: u32,
        eos_ids: &[u32],
        draft_block_size: u32,
        sampled_chain: bool,
    ) -> Result<UnivTreeKickOut, MetalError> {
        let converted = convert_sample_rows(rows);
        raw_univ::oxil_metal_univ_decode_tree_step_sampled_and_kick_ahead(
            self.handle,
            token_ids,
            parents,
            &converted,
            penalty_words,
            penalty_stride,
            constraint_mask,
            mask_words_per_row,
            remaining_budget,
            eos_ids,
            draft_block_size,
            sampled_chain,
        )
        .map_err(MetalError::from)
    }

    /// Zero-readback GPU-sampled decode/verify step (optional tree `parents`, exact GPU Top-K/P/Min-P).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_sampled(
        &self,
        token_ids: &[u32],
        parents: &[i8],
        rows: &[GpuSampleRowDescFfi],
        penalty_words: &[u32],
        penalty_stride: u32,
        constraint_mask: &[u32],
        mask_words_per_row: u32,
    ) -> Result<UnivSampleOut, MetalError> {
        let converted = convert_sample_rows(rows);
        raw_univ::oxil_metal_univ_decode_step_sampled(
            self.handle,
            token_ids,
            parents,
            &converted,
            penalty_words,
            penalty_stride,
            constraint_mask,
            mask_words_per_row,
        )
        .map_err(MetalError::from)
    }

    /// Runs the 5-layer companion `DFlash2` drafter in ONE Metal 3/4 CB and returns
    /// `[anchor_id, draft_1, ..., draft_{block_size-1}]`.
    pub fn dflash_draft(&self, anchor_id: u32, block_size: u32) -> Result<Vec<u32>, MetalError> {
        raw_univ::oxil_metal_univ_dflash_draft(self.handle, anchor_id, block_size)
            .map_err(MetalError::from)
    }

    /// Runs `DFlash2` with 3-tier narrow-vocab `lm_head` and returns the full `S x K x K` lattice.
    pub fn dflash_draft_lattice(
        &self,
        anchor_id: u32,
        block_size: u32,
    ) -> Result<UnivDraftLatticeOut, MetalError> {
        raw_univ::oxil_metal_univ_dflash_draft_lattice(self.handle, anchor_id, block_size)
            .map_err(MetalError::from)
    }

    /// Stage 3 of `draft_ahead`: runs narrow-vocab `lm_head` + selector over precomputed
    /// `ahead_hidden_buf` (or falls back transparently to sync `dflash_draft_lattice`).
    pub fn dflash_finish_ahead_lattice(
        &self,
        anchor_id: u32,
        block_size: u32,
    ) -> Result<UnivDraftLatticeOut, MetalError> {
        raw_univ::oxil_metal_univ_dflash_finish_ahead_lattice(self.handle, anchor_id, block_size)
            .map_err(MetalError::from)
    }

    /// Commits a winning tree path `commit_idx` (overlapping GPU `kv_path_commit` on `stream_tail`
    /// with tap gather + scatter + 5L `DFlash2` + narrow head on `stream`) and returns the lattice.
    pub fn dflash_commit_tree_and_draft_lattice(
        &self,
        commit_idx: &[u32],
        anchor_id: u32,
        block_size: u32,
    ) -> Result<UnivDraftLatticeOut, MetalError> {
        raw_univ::oxil_metal_univ_dflash_commit_tree_and_draft_lattice(
            self.handle,
            commit_idx,
            anchor_id,
            block_size,
        )
        .map_err(MetalError::from)
    }

    /// Drains any in-flight `draft_ahead` Stage-2 command buffer cleanly without running Stage 3.
    pub fn dflash_cancel_ahead(&self) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_dflash_cancel_ahead(self.handle).map_err(MetalError::from)
    }

    /// Commits `n_accepted` tokens from the last `decode_step`, scattering their tapped target
    /// hidden states into the `DFlash2` ring KV cache and rewinding target `kv_pos`.
    pub fn dflash_commit(&self, n_accepted: u32) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_dflash_commit(self.handle, n_accepted).map_err(MetalError::from)
    }

    /// Fused single-command-buffer `dflash_commit(n_accepted)` + `dflash_draft(anchor_id, block_size)`.
    pub fn dflash_commit_and_draft(
        &self,
        n_accepted: u32,
        anchor_id: u32,
        block_size: u32,
    ) -> Result<Vec<u32>, MetalError> {
        raw_univ::oxil_metal_univ_dflash_commit_and_draft(
            self.handle,
            n_accepted,
            anchor_id,
            block_size,
        )
        .map_err(MetalError::from)
    }

    /// Prefills one chunk (`1 <= token_ids.len() <= 1024`) into the currently bound slot.
    pub fn prefill_chunk(
        &self,
        token_ids: &[u32],
        capture_taps: bool,
        out_logits: Option<&mut [f32]>,
    ) -> Result<u32, MetalError> {
        if let Some(buf) = out_logits {
            raw_univ::oxil_metal_univ_prefill_chunk(self.handle, token_ids, capture_taps, true, buf)
                .map_err(MetalError::from)
        } else {
            let mut empty = [];
            raw_univ::oxil_metal_univ_prefill_chunk(
                self.handle,
                token_ids,
                capture_taps,
                false,
                &mut empty,
            )
            .map_err(MetalError::from)
        }
    }

    /// Allocates a new isolated Metal 4 session slot (`slot_id >= 1`).
    pub fn slot_create(&self, initial_kv_cap: u32, with_dflash: bool) -> Result<u32, MetalError> {
        raw_univ::oxil_metal_univ_slot_create(self.handle, initial_kv_cap, with_dflash)
            .map_err(MetalError::from)
    }

    /// Destroys an isolated session slot (`slot_id != 0`) and immediately releases its Metal KV RAM.
    pub fn slot_destroy(&self, slot_id: u32) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_slot_destroy(self.handle, slot_id).map_err(MetalError::from)
    }

    /// Binds `slot_id` as the active slot for subsequent single-stream calls.
    pub fn slot_bind(&self, slot_id: u32) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_slot_bind(self.handle, slot_id).map_err(MetalError::from)
    }

    /// Returns the currently bound active `slot_id`.
    pub fn slot_active(&self) -> Result<u32, MetalError> {
        raw_univ::oxil_metal_univ_slot_active(self.handle).map_err(MetalError::from)
    }

    /// Returns committed KV position of `slot_id`.
    pub fn slot_kv_pos(&self, slot_id: u32) -> Result<u32, MetalError> {
        raw_univ::oxil_metal_univ_slot_kv_pos(self.handle, slot_id).map_err(MetalError::from)
    }

    /// Returns live Metal unified RAM bytes owned by `slot_id`.
    pub fn slot_mem_bytes(&self, slot_id: u32) -> Result<u64, MetalError> {
        raw_univ::oxil_metal_univ_slot_mem_bytes(self.handle, slot_id).map_err(MetalError::from)
    }

    /// Resets `slot_id` to empty (`kv_pos = 0`) and shrinks oversized full-attention KV buffers.
    pub fn slot_reset(&self, slot_id: u32) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_slot_reset(self.handle, slot_id).map_err(MetalError::from)
    }

    /// Rewinds `slot_id` to `keep_pos` tokens.
    pub fn slot_truncate(&self, slot_id: u32, keep_pos: u32) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_slot_truncate(self.handle, slot_id, keep_pos)
            .map_err(MetalError::from)
    }

    /// Pre-reserves KV cache capacity on `slot_id` in one allocation before chunked prefill.
    pub fn slot_reserve_kv(&self, slot_id: u32, min_cap: u32) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_slot_reserve_kv(self.handle, slot_id, min_cap)
            .map_err(MetalError::from)
    }

    /// Clones `[0..prefix_tokens)` KV state from `src_slot` into `dst_slot` (`HotFork`).
    pub fn slot_clone_prefix(
        &self,
        src_slot: u32,
        dst_slot: u32,
        prefix_tokens: u32,
    ) -> Result<bool, MetalError> {
        raw_univ::oxil_metal_univ_slot_clone_prefix(self.handle, src_slot, dst_slot, prefix_tokens)
            .map_err(MetalError::from)
    }

    /// Executes ONE lockstep Direct Metal 4 continuous-batching decode step across `1..=32` slots.
    pub fn forward_batch(
        &self,
        slot_ids: &[u32],
        tokens: &[u32],
        out_logits: Option<&mut [f32]>,
    ) -> Result<Vec<u32>, MetalError> {
        if let Some(buf) = out_logits {
            raw_univ::oxil_metal_univ_forward_batch(self.handle, slot_ids, tokens, true, buf)
                .map_err(MetalError::from)
        } else {
            let mut empty = [];
            raw_univ::oxil_metal_univ_forward_batch(
                self.handle,
                slot_ids,
                tokens,
                false,
                &mut empty,
            )
            .map_err(MetalError::from)
        }
    }

    /// Executes ONE lockstep Direct Metal 4 batch decode step with zero-readback GPU exact sampling.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_batch_sampled(
        &self,
        slot_ids: &[u32],
        tokens: &[u32],
        rows: &[GpuSampleRowDescFfi],
        penalty_words: &[u32],
        penalty_stride: u32,
        constraint_mask: &[u32],
        mask_words_per_row: u32,
    ) -> Result<UnivSampleOut, MetalError> {
        let converted = convert_sample_rows(rows);
        raw_univ::oxil_metal_univ_decode_batch_sampled(
            self.handle,
            slot_ids,
            tokens,
            &converted,
            penalty_words,
            penalty_stride,
            constraint_mask,
            mask_words_per_row,
        )
        .map_err(MetalError::from)
    }

    /// Executes ragged `B=1..32` packed speculative target verify (`sum(L_b) <= 64`) with
    /// fused zero-readback GPU exact sampling + Leviathan acceptance.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_spec(
        &self,
        lanes: &[UnivBatchSpecLaneDesc],
        tokens: &[u32],
        parents: &[i8],
        rows: &[GpuSampleRowDescFfi],
        penalty_words: &[u32],
        penalty_stride: u32,
        constraint_mask: &[u32],
        mask_words_per_row: u32,
        capture_taps: bool,
    ) -> Result<UnivSampleOut, MetalError> {
        let converted = convert_sample_rows(rows);
        raw_univ::oxil_metal_univ_forward_batch_spec(
            self.handle,
            lanes,
            tokens,
            parents,
            &converted,
            penalty_words,
            penalty_stride,
            constraint_mask,
            mask_words_per_row,
            capture_taps,
        )
        .map_err(MetalError::from)
    }

    /// Executes 1-CB Universal batched KV path commit + DFlash2 tap scatter + batched 5L draft.
    pub fn dflash_batch_commit_draft(
        &self,
        lanes: &[UnivBatchDFlashLaneDesc],
    ) -> Result<UnivBatchDFlashOut, MetalError> {
        raw_univ::oxil_metal_univ_dflash_batch_commit_draft(self.handle, lanes)
            .map_err(MetalError::from)
    }

    /// Hardware-optimal default `DFlash2` draft block size (`8` on Apple7/8, `16` on Apple9/10+).
    #[must_use]
    pub fn optimal_dflash_block(&self) -> usize {
        raw_univ::oxil_metal_univ_optimal_dflash_block(self.handle)
            .ok()
            .filter(|&b| b >= 2)
            .map_or(self.dflash_block_size, |b| b as usize)
    }

    /// Returns whether this engine actually runs on Metal 4 (vs Metal 3 working-set fallback).
    #[must_use]
    pub fn using_metal4(&self) -> bool {
        raw_univ::oxil_metal_univ_using_metal4(self.handle).unwrap_or(false)
    }

    /// Returns the Metal 4 -> Metal 3 fallback reason (`"none"` when running on Metal 4).
    #[must_use]
    pub fn metal4_fallback_reason(&self) -> String {
        raw_univ::oxil_metal_univ_m4_fallback_reason(self.handle)
            .unwrap_or_else(|_| "unknown".to_owned())
    }

    /// Returns the active zero-copy mmap weight buffer alignment (`8` on tight RAM, `16` otherwise).
    #[must_use]
    pub fn min_nocopy_align(&self) -> u32 {
        raw_univ::oxil_metal_univ_min_nocopy_align(self.handle).unwrap_or(16)
    }
}

impl Drop for DirectUnivEngine {
    fn drop(&mut self) {
        if self.handle != 0 {
            raw_univ::oxil_metal_univ_destroy(self.handle);
            self.handle = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DirectUnivEngine;
    use crate::{MetalError, bench_qgemm};

    #[test]
    fn univ_metal4_shaders_and_math_selftest() {
        assert!(
            DirectUnivEngine::selftest(),
            "Universal Direct Metal 4 shaders and math selftest failed"
        );
    }

    #[test]
    fn q4_auto_dispatch_fp32_parity_all_buckets() -> Result<(), MetalError> {
        for &(label, m, n, k, gs) in &[
            ("m1_32l2r_n130_k256", 1u32, 130u32, 256u32, 64u32),
            ("m1_32l2r_n1024_k768", 1, 1_024, 768, 64),
            ("m1_2rq_n2050_k512", 1, 2_050, 512, 64),
            ("m4_skinny_n6144_k4096", 4, 6_144, 4_096, 64),
            ("m8_wk4_n4100_k256", 5, 4_100, 256, 64),
            ("m8_4n32_n5130_k256", 5, 5_130, 256, 64),
            ("m8_yt_n16400_k256", 5, 16_400, 256, 64),
            ("m16_wn4_m11_n130", 11, 130, 256, 64),
            ("m16_yt_m16_n16400", 16, 16_400, 256, 64),
            ("m32_2x4_m19_n130", 19, 130, 256, 64),
            ("m32_2x4_m32_n192", 32, 192, 256, 64),
            ("m64_4x4_m51_n130", 51, 130, 256, 64),
            ("m64_4x4_m64_n192_g32", 64, 192, 256, 32),
        ] {
            let err = crate::verify_qgemm_parity(m, n, k, 4, gs, true, 0)?;
            assert!(err < 8e-3, "{label} parity error too high: {err}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU kernel shootout on Muse Glimmer 1.5 and Qwen3-4B exact shapes"]
    fn bench_glimmer_qgemm_shootout() -> Result<(), MetalError> {
        let _ = bench_qgemm(1, 9_728, 2_560, 4, 64, 16, true, 0)?;
        let (mut q3_auto, mut q3_l12) = (0.0_f64, 0.0_f64);
        for &(label, mult, m, n, k) in &[
            ("q3 q    M=1", 36u32, 1u32, 4_096u32, 2_560u32),
            ("q3 k/v  M=1", 72, 1, 1_024, 2_560),
            ("q3 o    M=1", 36, 1, 2_560, 4_096),
            ("q3 g/u  M=1", 72, 1, 9_728, 2_560),
            ("q3 dn   M=1", 36, 1, 2_560, 9_728),
            ("q3 lm   M=1", 1, 1, 151_936, 2_560),
        ] {
            let r0 = bench_qgemm(m, n, k, 4, 64, 12, true, 0)?;
            let r3 = bench_qgemm(m, n, k, 4, 64, 12, true, 3)?;
            q3_auto += r0.median_us * f64::from(mult);
            q3_l12 += r3.median_us * f64::from(mult);
            eprintln!(
                "  {label} x{mult:2} | auto={:7.1}us ({:5.1} GB/s) l12={:7.1}us ({:5.1} GB/s)",
                r0.median_us, r0.achieved_gb_s, r3.median_us, r3.achieved_gb_s
            );
        }
        eprintln!(
            "  => Qwen3-4B QMV sum: auto={:.2} ms ({:.1} tok/s) | l12={:.2} ms ({:.1} tok/s)",
            q3_auto / 1000.0,
            1e6 / q3_auto,
            q3_l12 / 1000.0,
            1e6 / q3_l12
        );
        Ok(())
    }
}
