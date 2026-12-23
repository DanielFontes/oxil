//! `cxx` FFI bridge for OXIL's Zero-Readback GPU Exact Sampling (Metal 3.1 M1–M6).
//!
//! Exposes `GpuSampleRowDescFfi`, `GpuSampleEvalOut`, and `oxil_metal_gpu_sample_eval`
//! for standalone Rust parity & statistical verification as well as safe helpers.

/// Input logits dtype code: BF16 (`u16` raw bits, little-endian).
pub const DTYPE_BF16: u32 = 0;
/// Input logits dtype code: FP16 (`u16` IEEE-754 binary16 bits, little-endian).
pub const DTYPE_F16: u32 = 1;
/// Input logits dtype code: FP32 (`f32` IEEE-754 binary32 bits, little-endian).
pub const DTYPE_F32: u32 = 2;

/// Row flag enabling exact Leviathan speculative verification against `draft_child_id`.
pub const ROW_FLAG_SPEC_VERIFY: u32 = 1 << 0;
/// Row flag marking penalties active (convenience flag; kernel also checks scalar values).
pub const ROW_FLAG_HAS_PENALTY: u32 = 1 << 1;
/// Row flag marking a constraint mask row active.
pub const ROW_FLAG_HAS_MASK: u32 = 1 << 2;
/// Row flag marking intra-block speculative ancestor popcount active.
pub const ROW_FLAG_HAS_ANCESTORS: u32 = 1 << 3;

/// Bit 31 of `penalty_words[lane * V + tok]`: token appeared in the prompt.
pub const PROMPT_BIT: u32 = 0x8000_0000;
/// Sentinel index denoting unused `lane_id`, `mask_row_idx`, `draft_child_id`, or `exclude_eos`.
pub const NO_INDEX: u32 = u32::MAX;

#[allow(
    unsafe_code,
    missing_docs,
    clippy::clone_on_copy,
    clippy::similar_names,
    clippy::too_many_arguments
)]
#[cxx::bridge(namespace = "oxil::metal")]
pub mod raw_sampling {
    /// Per-row GPU sampling parameters mirroring C++/MSL `GpuSampleRowDesc`.
    #[derive(Debug, Clone, Copy, Default)]
    struct GpuSampleRowDescFfi {
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: u32,
        repetition_penalty: f32,
        frequency_penalty: f32,
        presence_penalty: f32,
        u_draw: f32,
        u_accept: f32,
        draft_child_id: u32,
        row_flags: u32,
        lane_id: u32,
        lane_row_first: u32,
        ancestors_mask: u32,
        mask_row_idx: u32,
        exclude_eos: [u32; 4],
    }

    /// Output tokens, Leviathan acceptance flags, and execution metadata from GPU sampling.
    #[derive(Debug, Clone, Default)]
    struct GpuSampleEvalOut {
        tokens: Vec<u32>,
        accepted: Vec<u32>,
        used_metal4: bool,
        skipped_large_passes: bool,
    }

    /// Per-lane descriptor for ragged `B=1..32` packed Qwen4 speculative verify (`sum(len) <= 32`).
    #[derive(Debug, Clone, Copy, Default)]
    struct Qwen4BatchSpecLaneDesc {
        stream_id: u64,
        row_off: u32,
        len: u32,
    }

    /// Output of `oxil_metal_qwen4_forward_batch_spec` (`0 B` logits readback!).
    #[derive(Debug, Clone, Default)]
    struct Qwen4BatchSpecOut {
        tokens: Vec<u32>,
        accepted: Vec<u32>,
        taps_mtl_buf: u64,
        taps_offset: u64,
        taps_is_f16: bool,
        snap_gen: u64,
        used_metal4: bool,
    }

    /// Per-lane commit & tap-gather descriptor for `oxil_metal_qwen4_commit_batch_step`.
    #[derive(Debug, Clone, Copy, Default)]
    struct Qwen4BatchCommitLaneDesc {
        stream_id: u64,
        keep: u32,
        in_place_already_committed: bool,
        gather_taps: bool,
        commit_idx: [u32; 16],
    }

    /// Output of `oxil_metal_qwen4_commit_batch_step` pointing to packed kept DFlash2 taps.
    #[derive(Debug, Clone, Default)]
    struct Qwen4BatchCommitOut {
        taps_mtl_buf: u64,
        taps_offset: u64,
        taps_is_f16: bool,
        lane_taps_row_off: Vec<u32>,
        total_taps_rows: u32,
    }

    /// Per-lane descriptor for batched 5-layer `DFlash2` draft (`block_size == 0` => scatter-only).
    #[derive(Debug, Clone, Copy, Default)]
    struct DFlashBatchLaneDesc {
        stream_id: u64,
        ctx_row_off: u32,
        n_ctx: u32,
        write_head: u32,
        start_pos: i32,
        max_ctx: u32,
        new_ctx_len: u32,
        anchor_id: u32,
        pos_offset: i32,
        block_size: u32,
    }

    /// Packed bilinear lattice outputs across all active drafting lanes in `oxil_metal_dflash_batch_step`.
    #[derive(Debug, Clone, Default)]
    struct DFlashBatchStepOut {
        cand_ids: Vec<u32>,
        unary_logits: Vec<f32>,
        pair_scores: Vec<f32>,
        lane_slot_off: Vec<u32>,
        lane_slot_cnt: Vec<u32>,
    }

    unsafe extern "C++" {
        include!("oxil_gpu_sampling.hpp");
        include!("oxil-metal/src/ffi.rs.h");
        include!("oxil_qwen4_batch_spec.hpp");

        type Qwen4PlanDesc = crate::ffi::raw::Qwen4PlanDesc;
        type Qwen4LayerCacheDesc = crate::ffi::raw::Qwen4LayerCacheDesc;
        type DFlashPlanDesc = crate::ffi::raw::DFlashPlanDesc;

        fn oxil_metal_gpu_sample_eval(
            logits_bytes: &[u8],
            vocab_size: u32,
            logits_stride: u32,
            logits_dtype: u32,
            output_mult: f32,
            softcap: f32,
            rows: &[GpuSampleRowDescFfi],
            penalty_words: &[u32],
            penalty_stride: u32,
            lane_input_tokens: &[u32],
            constraint_mask: &[u32],
            mask_words_per_row: u32,
            prefer_metal4: bool,
        ) -> Result<GpuSampleEvalOut>;

        fn oxil_metal_qwen4_forward_batch_sampled(
            plan: &Qwen4PlanDesc,
            stream_ids: &[u64],
            caches_flat: &[Qwen4LayerCacheDesc],
            tok_ids: &[u32],
            ple_emb_buf: u64,
            ple_emb_off: u64,
            ple_emb_is_f16: bool,
            ple_emb_inline: &[u16],
            sample_rows: &[GpuSampleRowDescFfi],
            penalty_words: &[u32],
            penalty_stride: u32,
            constraint_mask: &[u32],
            mask_words_per_row: u32,
            prefer_metal4: bool,
        ) -> Result<GpuSampleEvalOut>;

        fn oxil_metal_qwen4_forward_batch_spec(
            plan: &Qwen4PlanDesc,
            lanes: &[Qwen4BatchSpecLaneDesc],
            caches_flat: &[Qwen4LayerCacheDesc],
            tok_ids: &[u32],
            parents: &[i8],
            ple_emb_buf: u64,
            ple_emb_off: u64,
            ple_emb_is_f16: bool,
            ple_emb_inline: &[u16],
            tap_layers: &[u32],
            tap_mode: u32,
            sample_rows: &[GpuSampleRowDescFfi],
            penalty_words: &[u32],
            penalty_stride: u32,
            constraint_mask: &[u32],
            mask_words_per_row: u32,
            prefer_metal4: bool,
        ) -> Result<Qwen4BatchSpecOut>;

        fn oxil_metal_qwen4_commit_batch_step(
            plan: &Qwen4PlanDesc,
            lanes: &[Qwen4BatchCommitLaneDesc],
            caches_flat: &[Qwen4LayerCacheDesc],
            expected_snap_gen: u64,
            taps_out_buf: u64,
            taps_out_off: u64,
            prefer_metal4: bool,
            sync_wait: bool,
        ) -> Result<Qwen4BatchCommitOut>;

        fn oxil_metal_dflash_batch_step(
            plan: &DFlashPlanDesc,
            lanes: &[DFlashBatchLaneDesc],
            ctx_hidden_buf: u64,
            ctx_hidden_off: u64,
            ctx_is_f16: bool,
            ring_k_bufs_flat: &[u64],
            ring_k_offs_flat: &[u64],
            ring_v_bufs_flat: &[u64],
            ring_v_offs_flat: &[u64],
            ring_is_f16: bool,
            vocab_prefix: u32,
            vocab_tail_start: u32,
            vocab_sub_n: u32,
            prefer_metal4: bool,
        ) -> Result<DFlashBatchStepOut>;
    }
}

pub use raw_sampling::{
    DFlashBatchLaneDesc, DFlashBatchStepOut, GpuSampleEvalOut, GpuSampleRowDescFfi,
    Qwen4BatchCommitLaneDesc, Qwen4BatchCommitOut, Qwen4BatchSpecLaneDesc, Qwen4BatchSpecOut,
};

impl GpuSampleRowDescFfi {
    /// Constructs a neutral greedy row descriptor (no penalties, no mask, no EOS exclusion).
    #[must_use]
    pub const fn neutral() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            u_draw: 0.0,
            u_accept: 0.0,
            draft_child_id: NO_INDEX,
            row_flags: 0,
            lane_id: NO_INDEX,
            lane_row_first: 0,
            ancestors_mask: 0,
            mask_row_idx: NO_INDEX,
            exclude_eos: [NO_INDEX; 4],
        }
    }
}

/// Evaluates zero-readback GPU exact sampling on Apple Silicon Metal 3.1/4.0 hardware.
#[allow(clippy::too_many_arguments)]
pub fn gpu_sample_eval(
    logits_bytes: &[u8],
    vocab_size: u32,
    logits_stride: u32,
    logits_dtype: u32,
    output_mult: f32,
    softcap: f32,
    rows: &[GpuSampleRowDescFfi],
    penalty_words: &[u32],
    penalty_stride: u32,
    lane_input_tokens: &[u32],
    constraint_mask: &[u32],
    mask_words_per_row: u32,
    prefer_metal4: bool,
) -> Result<GpuSampleEvalOut, crate::MetalError> {
    Ok(raw_sampling::oxil_metal_gpu_sample_eval(
        logits_bytes,
        vocab_size,
        logits_stride,
        logits_dtype,
        output_mult,
        softcap,
        rows,
        penalty_words,
        penalty_stride,
        lane_input_tokens,
        constraint_mask,
        mask_words_per_row,
        prefer_metal4,
    )?)
}

/// Zero-readback GPU-sampled lockstep `B=1..32` Qwen4 batch decode (`0 B` logits readback).
#[allow(clippy::too_many_arguments)]
pub fn qwen4_forward_batch_sampled(
    plan: &crate::ffi::raw::Qwen4PlanDesc,
    stream_ids: &[u64],
    caches_flat: &[crate::ffi::raw::Qwen4LayerCacheDesc],
    tok_ids: &[u32],
    ple_emb_buf: u64,
    ple_emb_off: u64,
    ple_emb_is_f16: bool,
    ple_emb_inline: &[u16],
    sample_rows: &[GpuSampleRowDescFfi],
    penalty_words: &[u32],
    penalty_stride: u32,
    constraint_mask: &[u32],
    mask_words_per_row: u32,
    prefer_metal4: bool,
) -> Result<GpuSampleEvalOut, crate::MetalError> {
    Ok(raw_sampling::oxil_metal_qwen4_forward_batch_sampled(
        plan,
        stream_ids,
        caches_flat,
        tok_ids,
        ple_emb_buf,
        ple_emb_off,
        ple_emb_is_f16,
        ple_emb_inline,
        sample_rows,
        penalty_words,
        penalty_stride,
        constraint_mask,
        mask_words_per_row,
        prefer_metal4,
    )?)
}

/// Ragged `B=1..32` packed Qwen4 speculative verify (`sum(L_b) <= 32`) + fused GPU exact sampling.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_forward_batch_spec(
    plan: &crate::ffi::raw::Qwen4PlanDesc,
    lanes: &[Qwen4BatchSpecLaneDesc],
    caches_flat: &[crate::ffi::raw::Qwen4LayerCacheDesc],
    tok_ids: &[u32],
    parents: &[i8],
    ple_emb_buf: u64,
    ple_emb_off: u64,
    ple_emb_is_f16: bool,
    ple_emb_inline: &[u16],
    tap_layers: &[u32],
    tap_mode: u32,
    sample_rows: &[GpuSampleRowDescFfi],
    penalty_words: &[u32],
    penalty_stride: u32,
    constraint_mask: &[u32],
    mask_words_per_row: u32,
    prefer_metal4: bool,
) -> Result<Qwen4BatchSpecOut, crate::MetalError> {
    Ok(raw_sampling::oxil_metal_qwen4_forward_batch_spec(
        plan,
        lanes,
        caches_flat,
        tok_ids,
        parents,
        ple_emb_buf,
        ple_emb_off,
        ple_emb_is_f16,
        ple_emb_inline,
        tap_layers,
        tap_mode,
        sample_rows,
        penalty_words,
        penalty_stride,
        constraint_mask,
        mask_words_per_row,
        prefer_metal4,
    )?)
}

/// Async split batched Qwen4 commit (`taps_m4` gathers kept taps first; `commit_m4` commits GDN/QSA/PLE).
#[allow(clippy::too_many_arguments)]
pub fn qwen4_commit_batch_step(
    plan: &crate::ffi::raw::Qwen4PlanDesc,
    lanes: &[Qwen4BatchCommitLaneDesc],
    caches_flat: &[crate::ffi::raw::Qwen4LayerCacheDesc],
    expected_snap_gen: u64,
    taps_out_buf: u64,
    taps_out_off: u64,
    prefer_metal4: bool,
    sync_wait: bool,
) -> Result<Qwen4BatchCommitOut, crate::MetalError> {
    Ok(raw_sampling::oxil_metal_qwen4_commit_batch_step(
        plan,
        lanes,
        caches_flat,
        expected_snap_gen,
        taps_out_buf,
        taps_out_off,
        prefer_metal4,
        sync_wait,
    )?)
}

/// Batched 5-layer `DFlash2` draft across `B` active lanes (`sum(K_b) <= 64`, `sum(n_ctx) <= 64`).
#[allow(clippy::too_many_arguments)]
pub fn dflash_batch_step(
    plan: &crate::ffi::raw::DFlashPlanDesc,
    lanes: &[DFlashBatchLaneDesc],
    ctx_hidden_buf: u64,
    ctx_hidden_off: u64,
    ctx_is_f16: bool,
    key_ring_bufs: &[u64],
    key_ring_offs: &[u64],
    val_ring_bufs: &[u64],
    val_ring_offs: &[u64],
    ring_is_f16: bool,
    vocab_prefix: u32,
    vocab_tail_start: u32,
    vocab_sub_n: u32,
    prefer_metal4: bool,
) -> Result<DFlashBatchStepOut, crate::MetalError> {
    Ok(raw_sampling::oxil_metal_dflash_batch_step(
        plan,
        lanes,
        ctx_hidden_buf,
        ctx_hidden_off,
        ctx_is_f16,
        key_ring_bufs,
        key_ring_offs,
        val_ring_bufs,
        val_ring_offs,
        ring_is_f16,
        vocab_prefix,
        vocab_tail_start,
        vocab_sub_n,
        prefer_metal4,
    )?)
}
