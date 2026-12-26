#pragma once

// General MLX affine (2/3/4/5/6/8-bit, group_size 32/64/128) support for Mistral 5.
// Included by `oxil_mistral5_runtime.hpp` and by `oxil-metal/src/ffi_m5.rs` (`cxx` bridge).

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#include "oxil_types.hpp"
#include "rust/cxx.h"
#include <cstddef>
#include <vector>
#endif

namespace oxil::metal {

#ifdef __OBJC__

struct M5ExpertDesc;
struct M5GpuLinear;
struct M5LinearDesc;
struct Mistral5EngineImpl;
struct Mistral5PsoTable;
class OxilCommandStream;

// `M5LinearDesc.format = kM5LinearAffineFlag | bits | log2(gs) << 4`.
inline constexpr std::uint32_t kM5LinearAffineFlag = 0x100u;
inline constexpr std::uint8_t kM5GpuLinearAffine = 4u;
inline constexpr std::uint8_t kM5ExpertAffine = 3u;

struct M5AffinePsos {
  id<MTLComputePipelineState> gemm = nil;
  id<MTLComputePipelineState> relu2 = nil;
  id<MTLComputePipelineState> lm_head_argmax = nil;
  id<MTLComputePipelineState> w1 = nil;
  id<MTLComputePipelineState> w2_par = nil;
  id<MTLComputePipelineState> w1_dedup = nil;
  id<MTLComputePipelineState> w2_dedup = nil;
  id<MTLComputePipelineState> w1_grp = nil;
  id<MTLComputePipelineState> w2_grp = nil;
};

// Shortcut MoE expert pipelines for one non-FITQ `expert_format`.
struct M5MoePsos {
  id<MTLComputePipelineState> w1, w2_par, w1_dedup, w2_dedup, w1_grp, w2_grp;
  id<MTLComputePipelineState> w1_grp_nax = nil;
  id<MTLComputePipelineState> w2_grp_nax = nil;
};

M5MoePsos m5_moe_psos(
    const Mistral5PsoTable& p, std::uint8_t expert_format, int w1_code = -1, int w2_code = -1);

void m5_init_affine_psos(Mistral5PsoTable& tbl);

// M3+ BF16-out affine GEMM via the shared QGEMM; `relu2_params` is the `M5LinearParams` block.
void m5_encode_affine_qgemm(
    OxilCommandStream& s, const Mistral5PsoTable& psos, const BufRef& x, const M5GpuLinear& lin,
    const BufRef& y, std::uint32_t T, bool apply_relu2, const void* relu2_params,
    std::size_t relu2_params_len);

// BF16 / FP8 / Q8 / Q4 via `m5_resolve_linear`, any other affine layout zero-copy here.
M5GpuLinear m5_resolve_linear_any(
    Mistral5EngineImpl& eng, id<MTLDevice> dev, const M5LinearDesc& d,
    bool quantize_bf16_to_fp8, std::vector<id<MTLBuffer>>& used_bufs);

// Per-expert `{w1, s1, b1, w2, s2, b2, meta1, meta2}` table for affine `switch_mlp` experts.
id<MTLBuffer> m5_build_affine_expert_ptrs_buf(
    Mistral5EngineImpl& eng, id<MTLDevice> dev, const rust::Vec<M5ExpertDesc>& experts,
    std::uint32_t expert_meta, std::vector<id<MTLBuffer>>& used_bufs);

#endif

// GPU vs FP32 CPU reference over every affine width, group size and dispatch path.
// Returns the worst relative L2 error (`1.0` on any failure).
float oxil_metal_m5_verify_affine();

}  // namespace oxil::metal
