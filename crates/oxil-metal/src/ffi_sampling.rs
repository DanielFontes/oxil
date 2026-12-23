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

    unsafe extern "C++" {
        include!("oxil_gpu_sampling.hpp");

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
    }
}

pub use raw_sampling::{GpuSampleEvalOut, GpuSampleRowDescFfi};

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
