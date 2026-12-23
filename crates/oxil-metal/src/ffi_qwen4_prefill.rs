//! Secondary `cxx` FFI bridge for Track E Pure Direct Metal 4 Qwen4 Prefill (`M = 1..512`),
//! Final-Layer Last-Token MoE Skip, zero-copy HYPIC capture, and GPU-vs-CPU parity verifier.

use crate::{MetalError, Qwen4LayerCacheDesc, Qwen4PlanDesc, Qwen4StepOut, RawBuf};

#[allow(
    unsafe_code,
    missing_docs,
    clippy::clone_on_copy,
    clippy::similar_names,
    clippy::too_many_arguments
)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw_prefill {
    /// Execution hints and capture flags for a Direct Metal Qwen4 prefill chunk (`1 <= M <= 512`).
    #[derive(Debug, Clone, Copy, Default)]
    struct Qwen4PrefillOpts {
        /// `true` when the caller only needs logits/head for the final prompt token (no MTP full hidden).
        only_last_head: bool,
        /// `true` for the final chunk of the prompt (computes `L_tail = 1` logits); `false` skips final MLP+head.
        is_final_chunk: bool,
        /// Diagnostic kill-switch (`OXIL_QWEN4_DISABLE_FINAL_SKIP=1`) forcing full final-layer execution.
        disable_final_skip: bool,
        /// `true` to compute greedy FP32 argmax token ID(s) on GPU.
        compute_argmax: bool,
        /// `true` to prefer Metal 4 (`MTL4CommandQueue`) when available.
        prefer_metal4: bool,
        /// `DFlash2` tap mode (`0` = `PostNextHcMix`, `1` = `MeanStreams`).
        tap_mode: u32,
        /// Optional HYPIC GDN seam snapshot position (`0` = disabled, `1..M` = snapshot FP32 `S` after `seam_tokens`).
        seam_tokens: u32,
        /// `true` to write zero-copy QSA capture tensors (`pre_rope_k`, `v`, `raw_k_idx`) into `caps[li]`.
        capture_qsa: bool,
        /// `true` to write zero-copy GDN capture tensors (`k_norm`, `g_decay`, `beta`, optional `s_seam`) into `caps[li]`.
        capture_gdn: bool,
    }

    /// Per-layer zero-copy HYPIC capture destination buffers (all `0` when layer does not capture).
    #[derive(Debug, Clone, Copy, Default)]
    struct Qwen4PrefillCapDesc {
        /// QSA post-`k_norm`, pre-RoPE K `[1, NKV, M, D]` (`ActT`).
        pre_rope_k_buf: u64,
        pre_rope_k_off: u64,
        /// QSA V `[1, NKV, M, D]` (`ActT`; `0` when TQ4 V is sliced directly from KV cache).
        v_buf: u64,
        v_off: u64,
        /// QSA unnormalized raw indexer keys `[1, M, D_IDX]` (`ActT`).
        raw_k_idx_buf: u64,
        raw_k_idx_off: u64,
        /// GDN L2-normalized K `[1, M, HK, 128]` (`ActT`).
        k_norm_buf: u64,
        k_norm_off: u64,
        /// GDN scalar decay `g` `[1, M, HV]` (`F32`).
        g_decay_buf: u64,
        g_decay_off: u64,
        /// GDN update gate `beta` `[1, M, HV]` (`ActT`).
        beta_buf: u64,
        beta_off: u64,
        /// Optional GDN FP32 seam state `[1, HV, 128, 128]` (`F32`) captured at `seam_tokens`.
        s_seam_buf: u64,
        s_seam_off: u64,
    }

    unsafe extern "C++" {
        include!("oxil-metal/src/ffi.rs.h");
        include!("oxil_qwen4_prefill.hpp");

        type Qwen4PlanDesc = crate::ffi::raw::Qwen4PlanDesc;
        type Qwen4LayerCacheDesc = crate::ffi::raw::Qwen4LayerCacheDesc;
        type Qwen4StepOut = crate::ffi::raw::Qwen4StepOut;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_qwen4_prefill_chunk(
            plan: &Qwen4PlanDesc,
            caches: &[Qwen4LayerCacheDesc],
            caps: &[Qwen4PrefillCapDesc],
            tok_ids: &[u32],
            ple_emb_buf: u64,
            ple_emb_off: u64,
            ple_emb_is_f16: bool,
            ple_emb_inline: &[u16],
            tap_layers: &[u32],
            taps_out_buf: u64,
            taps_out_off: u64,
            logits_out_buf: u64,
            logits_out_off: u64,
            hidden_out_buf: u64,
            hidden_out_off: u64,
            opts: &Qwen4PrefillOpts,
        ) -> Result<Qwen4StepOut>;

        fn oxil_metal_verify_track_e_prefill() -> Result<()>;
    }
}

pub use raw_prefill::{Qwen4PrefillCapDesc, Qwen4PrefillOpts};

/// Executes a Pure Direct Metal 3/4 `Qwen4-35B-A3B` prefill chunk (`1 <= M <= 512`) with in-place
/// GDN/PLE/QSA/Quest cache updates, 74 MiB aliased scratch slab, 2-CB Early-Kick, optional
/// Final-Layer Last-Token MoE Skip, optional `DFlash2` taps, and optional zero-copy HYPIC capture.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn qwen4_prefill_chunk(
    plan: &Qwen4PlanDesc,
    caches: &[Qwen4LayerCacheDesc],
    caps: &[Qwen4PrefillCapDesc],
    tok_ids: &[u32],
    ple_emb: Option<(RawBuf, bool)>,
    ple_emb_inline: Option<(&[u16], bool)>,
    tap_layers: &[u32],
    taps_out: Option<RawBuf>,
    logits_out: Option<RawBuf>,
    hidden_out: Option<RawBuf>,
    opts: &Qwen4PrefillOpts,
) -> Result<Qwen4StepOut, MetalError> {
    let (pe_b, pe_o, pe_f16, pe_in): (u64, u64, bool, &[u16]) = match (ple_emb, ple_emb_inline) {
        (Some((r, f)), _) => (r.mtl_buf, r.offset, f, &[]),
        (None, Some((s, f))) => (0, 0, f, s),
        (None, None) => (0, 0, false, &[]),
    };
    let (tp_b, tp_o) = taps_out.map_or((0, 0), |r| (r.mtl_buf, r.offset));
    let (lg_b, lg_o) = logits_out.map_or((0, 0), |r| (r.mtl_buf, r.offset));
    let (hd_b, hd_o) = hidden_out.map_or((0, 0), |r| (r.mtl_buf, r.offset));
    Ok(raw_prefill::oxil_metal_qwen4_prefill_chunk(
        plan, caches, caps, tok_ids, pe_b, pe_o, pe_f16, pe_in, tap_layers, tp_b, tp_o, lg_b, lg_o,
        hd_b, hd_o, opts,
    )?)
}

/// Runs GPU-vs-CPU FP64 parity verification for all Track E Qwen4 prefill kernels (GDN WY
/// solve/scan + seam probe, QSA pool/Quest/dense+TQ4 FlashAttention, grouped MoE route/bucket/
/// GU/DOWN/combine) plus offline MSL 4.0 NAX compilation checks.
pub fn verify_track_e_prefill() -> Result<(), MetalError> {
    Ok(raw_prefill::oxil_metal_verify_track_e_prefill()?)
}
