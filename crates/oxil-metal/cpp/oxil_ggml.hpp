#pragma once

#include "oxil_encoder.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "rust/cxx.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

struct M5LinearDesc;
struct M5ExpertDesc;
struct M5GpuLinear;
struct Mistral5PsoTable;
struct Mistral5EngineImpl;

/// `M5LinearDesc.format` high bit identifying native GGML tensors (`0x200 | ggml_type`).
inline constexpr std::uint32_t kM5LinearGgmlFlag = 0x200u;
/// `M5GpuLinear.format` value for zero-copy GGML dense linears.
inline constexpr std::uint8_t kM5GpuLinearGgml = 5u;
/// `M5BlockDesc.expert_format` / `M5GpuBlock.expert_format` for stacked 3D GGML experts.
inline constexpr std::uint8_t kM5ExpertGgml = 4u;
/// `M5TensorRef.dtype` for raw FP32 1D vectors (`hc_*_read/write`, `ssm_a`).
inline constexpr std::uint32_t kM5DtypeF32Raw = 6u;
/// `M5TensorRef.dtype` for raw FP32 2D square matrices (`hc_*_mix [N, N]`).
inline constexpr std::uint32_t kM5DtypeF32MatRaw = 7u;
/// `M5TensorRef.dtype` for F16 1D / 2D `[N, N]` upcast to FP32 at load time.
inline constexpr std::uint32_t kM5DtypeF16ToF32Raw = 8u;
inline constexpr std::uint32_t kM5DtypeF16MatToF32Raw = 9u;
/// `M5TensorRef.dtype` for BF16 1D / 2D `[N, N]` upcast to FP32 at load time.
inline constexpr std::uint32_t kM5DtypeBf16ToF32Raw = 10u;
inline constexpr std::uint32_t kM5DtypeBf16MatToF32Raw = 11u;

/// Converts one IEEE F16 (`is_bf16 == false`) or BF16 (`is_bf16 == true`) word to FP32.
float oxil_half_to_f32_cpu(std::uint16_t h, bool is_bf16);

/// Byte size of one quantized GGML row of `cols` elements (`0` if unsupported or invalid).
std::size_t oxil_ggml_row_bytes_cpu(std::uint32_t ggml_type, std::uint32_t cols);

/// Runs `oxil_ggml_dequant_to_bf16` on GPU for bit-exact parity testing against `libggml-base`.
void oxil_metal_ggml_eval_dequant(
    std::uint32_t ggml_type,
    std::uint32_t rows,
    std::uint32_t cols,
    rust::Slice<const std::uint8_t> w_raw,
    rust::Slice<std::uint16_t> out_bf16);

/// Runs `m5_encode_ggml_linear` (`T=1`, `T=4`, `T>=16` tile->MMA) and optional `lm_head_argmax`.
void oxil_metal_ggml_eval_linear(
    std::uint32_t ggml_type,
    std::uint32_t t,
    std::uint32_t n,
    std::uint32_t k,
    bool apply_relu2,
    float clamp_scale,
    rust::Slice<const std::uint16_t> x_bf16,
    rust::Slice<const std::uint8_t> w_raw,
    rust::Slice<float> out_f32,
    rust::Slice<std::uint32_t> out_argmax);

/// Runs the production GGML MoE pipeline (`T=1`, `T=2..15` dedup, `T>=16` grouped MMA).
void oxil_metal_ggml_eval_moe(
    std::uint32_t t,
    std::uint32_t num_experts,
    std::uint32_t top_k,
    std::uint32_t latent_dim,
    std::uint32_t inter_dim,
    std::uint32_t w1_type,
    std::uint32_t w2_type,
    float clamp_scale,
    rust::Slice<const std::uint16_t> x_bf16,
    rust::Slice<const std::uint32_t> topk_ids,
    rust::Slice<const float> topk_weights,
    rust::Slice<const std::uint8_t> w1_raw,
    rust::Slice<const std::uint8_t> w2_raw,
    rust::Slice<std::uint16_t> out_bf16);

#ifdef __OBJC__

struct M5GgmlTypePsos {
  id<MTLComputePipelineState> gemv = nil;
  id<MTLComputePipelineState> gemv_r1 = nil;
  id<MTLComputePipelineState> gemv_t4 = nil;
  id<MTLComputePipelineState> lm_head_argmax_t1 = nil;
  id<MTLComputePipelineState> lm_head_argmax_t4 = nil;
  id<MTLComputePipelineState> dequant_to_bf16 = nil;
  id<MTLComputePipelineState> gemm_mma = nil;
  id<MTLComputePipelineState> moe_w1 = nil;
  id<MTLComputePipelineState> moe_w2_par = nil;
  id<MTLComputePipelineState> moe_w1_dedup = nil;
  id<MTLComputePipelineState> moe_w2_dedup = nil;
  id<MTLComputePipelineState> moe_w1_grp = nil;
  id<MTLComputePipelineState> moe_w2_grp = nil;
  id<MTLComputePipelineState> moe_w1_grp_nax = nil;
  id<MTLComputePipelineState> moe_w2_grp_nax = nil;
};

struct M5GgmlPsos {
  id<MTLComputePipelineState> scatter_cols = nil;
};

/// Returns compile-time specialized Metal PSOs for `ggml_type` (lazy-compiled ONCE per type,
/// cached lock-free in RAM and persisted in `MTLBinaryArchive`).
const M5GgmlTypePsos& m5_ggml_type_psos(std::uint32_t ggml_type);

void m5_init_ggml_psos(Mistral5PsoTable& tbl);

M5GpuLinear m5_resolve_ggml_linear(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5LinearDesc& d,
    std::vector<id<MTLBuffer>>& used_bufs);

id<MTLBuffer> m5_build_ggml_expert_ptrs_buf(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const rust::Vec<M5ExpertDesc>& experts,
    std::uint32_t expert_meta,
    std::vector<id<MTLBuffer>>& used_bufs,
    int& out_w1_type,
    int& out_w2_type);

void m5_encode_ggml_linear(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    id<MTLBuffer> x_buf,
    std::size_t x_off,
    const M5GpuLinear& lin,
    id<MTLBuffer> y_buf,
    std::size_t y_off,
    std::uint32_t T,
    bool apply_relu2,
    bool out_f32,
    float clamp_scale);

void m5_encode_ggml_lm_head_argmax(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    id<MTLBuffer> x_buf,
    std::size_t x_off,
    const M5GpuLinear& lm_head,
    id<MTLBuffer> blk_v,
    id<MTLBuffer> blk_i,
    std::uint32_t T,
    std::uint32_t eff_v,
    std::uint32_t n_blocks);

#endif

}  // namespace oxil::metal
