#pragma once

#import <Metal/Metal.h>

#include "oxil_mistral5_runtime.hpp"

#include <cstdint>

namespace oxil::metal {

struct M5VitParamsHost {
  std::uint32_t gh, gw, n_patches, hidden_dim, n_heads, head_dim, patch_size, count;
  float rope_theta, attn_scale;
  std::uint32_t pad0, pad1;
};

struct M5VitPsoTable {
  bool initialized = false;
  id<MTLComputePipelineState> patch_conv = nil;
  id<MTLComputePipelineState> rope_2d = nil;
  id<MTLComputePipelineState> sdpa = nil;
  id<MTLComputePipelineState> swiglu_mul = nil;
  id<MTLComputePipelineState> patch_merger_unfold = nil;
  id<MTLComputePipelineState> gelu_tanh = nil;
};

M5VitPsoTable& mistral5_vit_psos();

void encode_vit_gemm_raw(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const BufRef& x,
    const BufRef& w,
    bool is_fp8,
    const BufRef& scale,
    const BufRef& y,
    std::uint32_t T,
    std::uint32_t N,
    std::uint32_t K);

}  // namespace oxil::metal
