#pragma once

#include "oxil_types.hpp"
#include "rust/cxx.h"

#include <cstdint>

namespace oxil::metal {

struct DFlashLinearDesc;
struct DFlashConvDesc;
struct DFlashLayerDesc;
struct DFlashPlanDesc;
struct DFlashStepOut;

// Executes optional context KV scatter (`n_ctx <= 8`) + full 5-layer `DFlash2` draft block +
// single-pass narrow-vocab `lm_head` + GPU Top-16 + bilinear selector inside ONE Metal 3/4 CB,
// emitting only 8 KB (`cand_ids`, `unary_logits`, `pair_scores`) directly to shared memory.
DFlashStepOut oxil_metal_dflash_step(
    const DFlashPlanDesc& plan,
    std::uint64_t ctx_hidden_buf,
    std::uint64_t ctx_hidden_off,
    bool ctx_is_f16,
    std::uint32_t n_ctx,
    std::uint32_t write_head,
    std::int32_t start_pos,
    rust::Slice<const std::uint64_t> ring_k_bufs,
    rust::Slice<const std::uint64_t> ring_k_offs,
    rust::Slice<const std::uint64_t> ring_v_bufs,
    rust::Slice<const std::uint64_t> ring_v_offs,
    bool ring_is_f16,
    std::uint32_t max_ctx,
    std::uint32_t new_ctx_len,
    std::uint32_t anchor_id,
    std::int32_t pos_offset,
    std::uint32_t vocab_prefix,
    std::uint32_t vocab_tail_start,
    std::uint32_t vocab_sub_n,
    bool ctx_stable,
    bool prefer_metal4);

// Acquires DFlashRuntime's mutex, clears its cached transient residency set, and runs `fn`
// (preserving strict lock order `df_runtime().mu -> qwen4_runtime().mu -> ctx.res_mu_`).
void oxil_metal_dflash_clear_residency_and_run(void (*fn)(), bool reset_pinned_epoch);

// Pre-compiles split-K long-context DFlash2 ring attention PSOs (`ctx_len >= 256`) and flushes archive.
void oxil_metal_dflash_warmup_long_ctx();

}  // namespace oxil::metal
