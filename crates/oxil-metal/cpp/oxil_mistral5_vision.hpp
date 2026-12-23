#pragma once

#include <cstdint>

#include "rust/cxx.h"

namespace oxil::metal {

struct M5VisionInitDesc;

/// Creates a lazy Mistral 5 / Pixtral 30-block Vision Transformer handle (`0 B` mapped until first encode or warmup).
std::uint64_t oxil_metal_m5_vision_create(const M5VisionInitDesc& desc);

/// Destroys a Mistral 5 vision handle and unmaps any resident shard ranges.
void oxil_metal_m5_vision_destroy(std::uint64_t handle);

/// Explicitly maps & commits vision weights into unified Metal residency (for `eager` mode).
void oxil_metal_m5_vision_warmup(std::uint64_t handle);

/// Unmaps vision shard ranges (`madvise(MADV_DONTNEED)` + `munmap`) and frees GPU scratch (`0 GiB` idle RAM).
void oxil_metal_m5_vision_evict(std::uint64_t handle);

/// Returns whether the vision tower weights are currently resident in unified RAM.
bool oxil_metal_m5_vision_is_resident(std::uint64_t handle);

/// Encodes one normalized RGB image `[3, gh*14, gw*14]` FP32 into `[(gh/2)*(gw/2), out_dim]` BF16 (`u16`).
rust::Vec<std::uint16_t> oxil_metal_m5_vision_encode(
    std::uint64_t handle,
    rust::Slice<const float> img_chw_f32,
    std::uint32_t gh,
    std::uint32_t gw);

/// Standalone GPU-vs-CPU FP32 oracle parity self-test covering all 6 Pixtral ViT kernels + 1 full ViT block
/// + 2x2 channel-major PatchMerger + gelu_tanh adapter. Returns max relative L2 error (`< 5e-3`).
float oxil_metal_m5_verify_vision_vit();

/// Standalone GPU-vs-CPU FP32 oracle parity self-test covering the block-32 FP8 E4M3 + UE8M0
/// Vision ViT GEMM path (`fp8_gemm_mma` for `T > 24` and `fp8_gemm_m8` for `T <= 24`).
/// Returns max relative L2 error (`< 2.5e-2`).
float oxil_metal_m5_verify_vision_vit_fp8();

}  // namespace oxil::metal
