#pragma once

#include "rust/cxx.h"

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import "oxil_qwen4.hpp"
#endif

namespace oxil::metal {

// Types defined in `oxil-metal/src/ffi.rs.h`:
struct Qwen4PlanDesc;
struct Qwen4LayerCacheDesc;
struct DFlashPlanDesc;

// Types defined in `oxil-metal/src/ffi_sampling.rs.h`:
struct GpuSampleRowDescFfi;
struct GpuSampleEvalOut;
struct Qwen4BatchSpecLaneDesc;
struct Qwen4BatchSpecOut;
struct Qwen4BatchCommitLaneDesc;
struct Qwen4BatchCommitOut;
struct DFlashBatchLaneDesc;
struct DFlashBatchStepOut;

// Zero-readback GPU exact sampling for lockstep B=1..32 Qwen4 batch decode (`0 B` logits readback).
GpuSampleEvalOut oxil_metal_qwen4_forward_batch_sampled(
    const Qwen4PlanDesc& plan,
    rust::Slice<const std::uint64_t> stream_ids,
    rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    rust::Slice<const std::uint32_t> tok_ids,
    std::uint64_t ple_emb_buf,
    std::uint64_t ple_emb_off,
    bool ple_emb_is_f16,
    rust::Slice<const std::uint16_t> ple_emb_inline,
    rust::Slice<const GpuSampleRowDescFfi> sample_rows,
    rust::Slice<const std::uint32_t> penalty_words,
    std::uint32_t penalty_stride,
    rust::Slice<const std::uint32_t> constraint_mask,
    std::uint32_t mask_words_per_row,
    bool prefer_metal4);

// Ragged B=1..32 packed speculative target verify (`M_tot = sum(L_b) <= 32`) + fused zero-readback
// GPU exact sampling & Leviathan verify + packed DFlash2 taps capture!
Qwen4BatchSpecOut oxil_metal_qwen4_forward_batch_spec(
    const Qwen4PlanDesc& plan,
    rust::Slice<const Qwen4BatchSpecLaneDesc> lanes,
    rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    rust::Slice<const std::uint32_t> tok_ids,
    rust::Slice<const std::int8_t> parents,
    std::uint64_t ple_emb_buf,
    std::uint64_t ple_emb_off,
    bool ple_emb_is_f16,
    rust::Slice<const std::uint16_t> ple_emb_inline,
    rust::Slice<const std::uint32_t> tap_layers,
    std::uint32_t tap_mode,
    rust::Slice<const GpuSampleRowDescFfi> sample_rows,
    rust::Slice<const std::uint32_t> penalty_words,
    std::uint32_t penalty_stride,
    rust::Slice<const std::uint32_t> constraint_mask,
    std::uint32_t mask_words_per_row,
    bool prefer_metal4);

// Async split batched commit: `taps_m4` gathers kept taps across all B lanes first (`attach_weights=false`)
// so batched DFlash2 can start immediately while `commit_m4` commits all B_spec GDN/QSA/PLE states in background.
Qwen4BatchCommitOut oxil_metal_qwen4_commit_batch_step(
    const Qwen4PlanDesc& plan,
    rust::Slice<const Qwen4BatchCommitLaneDesc> lanes,
    rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    std::uint64_t expected_snap_gen,
    std::uint64_t taps_out_buf,
    std::uint64_t taps_out_off,
    bool prefer_metal4,
    bool sync_wait);

// Batched 5-layer DFlash2 draft across B active lanes (`M_df = sum(K_b) <= 64`, `M_ctx = sum(n_ctx) <= 64`)
// with shared embed/norms/QKV/O/MLP/LM-head and concurrent per-lane conv & circular-ring attention.
DFlashBatchStepOut oxil_metal_dflash_batch_step(
    const DFlashPlanDesc& plan,
    rust::Slice<const DFlashBatchLaneDesc> lanes,
    std::uint64_t ctx_hidden_buf,
    std::uint64_t ctx_hidden_off,
    bool ctx_is_f16,
    rust::Slice<const std::uint64_t> ring_k_bufs_flat,
    rust::Slice<const std::uint64_t> ring_k_offs_flat,
    rust::Slice<const std::uint64_t> ring_v_bufs_flat,
    rust::Slice<const std::uint64_t> ring_v_offs_flat,
    bool ring_is_f16,
    std::uint32_t vocab_prefix,
    std::uint32_t vocab_tail_start,
    std::uint32_t vocab_sub_n,
    bool prefer_metal4);

#ifdef __OBJC__

// Shared tree metadata builder (defined in `oxil_qwen4.mm`).
Qwen4TreeMeta build_qwen4_tree_meta(rust::Slice<const std::int8_t> parents);

// Encodes Qwen4 `lm_head` directly into `logits_dst` for fused `encode_gpu_sampling` (defined in `oxil_qwen4.mm`).
void encode_q4_lm_head_for_gpu_sample(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L,
    const BufRef& logits_dst);

// Invalidates file-local batched spec snapshot (caller MUST hold `qwen4_runtime().mu`).
void oxil_qwen4_batch_spec_invalidate() noexcept;

// Clears batched DFlash2 Metal 4 residency caches (safe to call from Qwen4 residency teardown).
void oxil_dflash_batch_clear_residency() noexcept;

struct Qwen4QsaDesc;
std::uint64_t qsa_lane_score_bytes(
    const Qwen4QsaDesc& qa, const Qwen4LayerCacheDesc& lc, std::uint32_t lb, bool is_tree) noexcept;

void encode_q4_ple_batch_spec(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly, rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    const Qwen4TreeMeta* trees, const std::uint32_t* row_off, std::uint32_t B, std::uint32_t M_tot,
    std::uint32_t n_layers, std::uint32_t li, const Qwen4ScratchRefs& sc,
    BufRef& cur_hyper, BufRef& alt_hyper, bool& has_pending,
    std::uint64_t ple_emb_buf, std::uint64_t ple_emb_off, bool ple_emb_is_f16);

void encode_q4_gdn_batch_spec(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly, rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    const Qwen4TreeMeta* trees, const std::uint32_t* row_off,
    const std::uint64_t* g_lane_off, const std::uint64_t* beta_lane_off,
    std::uint32_t B, std::uint32_t M_tot, std::uint32_t n_layers, std::uint32_t li,
    const Qwen4GdnSnapRef& gs, const Qwen4ScratchRefs& sc);

void encode_q4_qsa_batch_spec(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly, rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    const Qwen4TreeMeta* trees, const std::uint32_t* row_off, std::uint32_t B, std::uint32_t M_tot,
    std::uint32_t n_layers, std::uint32_t li, const BufRef& raw_k_idx_all, const Qwen4ScratchRefs& sc);

#endif

}  // namespace oxil::metal
