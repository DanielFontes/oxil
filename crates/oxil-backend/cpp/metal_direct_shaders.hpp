#pragma once

#include <string>

namespace oxil::bridge {

// Clean-room minimal residency-end kick kernel (1 thread writes 1 word to a private scratch buffer).
inline const char* kDirectResidencyKickShader = R"(
#include <metal_stdlib>
using namespace metal;

kernel void oxil_residency_kick(device uint* slot [[buffer(0)]]) {
  slot[0] = 1u;
}
)";

// Tier 0 — Apple7/Apple8 (M1/M2) Metal 3.1:
// 100% contiguous cache-line affine Q4/Q8 QMV (2 SGs/TG, k_lanes=8 -> 64B Q8 / 32B Q4 coalesced)
// + zero-copy single-encoder batched GEMV over MLX backing MTLBuffers.
inline const char* kDirectApple78Shader = R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct DirectLinearParams {
  uint M;
  uint N;
  uint K;
  uint group_size;
  uint bits;
};

inline float4 oxil_dm_u4_lo(uint32_t w) {
  return float4(float(w & 0xfu), float((w >> 4) & 0xfu),
                float((w >> 8) & 0xfu), float((w >> 12) & 0xfu));
}

inline float4 oxil_dm_u4_hi(uint32_t w) {
  return float4(float((w >> 16) & 0xfu), float((w >> 20) & 0xfu),
                float((w >> 24) & 0xfu), float((w >> 28) & 0xfu));
}

inline float4 oxil_dm_u8(uint32_t w) {
  const uchar4 u = as_type<uchar4>(w);
  return float4(float(u.x), float(u.y), float(u.z), float(u.w));
}

inline ushort oxil_dm_to_bf16(float v) {
  if ((as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  uint32_t u = as_type<uint32_t>(v);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return ushort(u >> 16u);
}

inline float oxil_dm_dot8_bf16(float4 w0, float4 w1, const device ushort* xp) {
  const ushort4 u0 = ((const device ushort4*)xp)[0];
  const ushort4 u1 = ((const device ushort4*)xp)[1];
  const float4 x0 = as_type<float4>(uint4(u0) << 16u);
  const float4 x1 = as_type<float4>(uint4(u1) << 16u);
  return dot(w0, x0) + dot(w1, x1);
}

kernel void oxil_direct_q4_bf16_m3(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]],
    const device ushort* biases [[buffer(3)]],
    device ushort* y [[buffer(4)]],
    constant DirectLinearParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint RPS = 4u;
  const uint kl = lane & 7u;
  const uint sg_row = lane >> 3u;
  const uint row = tgp.y * 8u + sg * RPS + sg_row;
  if (row >= p.N) return;

  const uint m_base = tgp.x * 8u;
  if (m_base >= p.M) return;
  const uint m_cnt = min(8u, p.M - m_base);
  const uint n_g = p.K / p.group_size;
  const device uint8_t* wrow = w + size_t(row) * size_t(p.K / 2u);
  const device ushort* srow = scales + size_t(row) * size_t(n_g);
  const device ushort* brow = biases + size_t(row) * size_t(n_g);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  const device ushort* xb = x + size_t(m_base) * size_t(p.K);

  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    const uint k0 = k_base + kl * 8u;
    const uint g = k0 / p.group_size;
    const float sc = as_type<float>(uint32_t(srow[g]) << 16u);
    const float bi = as_type<float>(uint32_t(brow[g]) << 16u);
    const uint32_t pk = ((const device uint32_t*)(wrow + (k0 >> 1u)))[0];
    const float4 w0 = fma(oxil_dm_u4_lo(pk), sc, bi);
    const float4 w1 = fma(oxil_dm_u4_hi(pk), sc, bi);
    const device ushort* xp = xb + size_t(k0);
    if (m_cnt > 0u) a0 += oxil_dm_dot8_bf16(w0, w1, xp);
    if (m_cnt > 1u) a1 += oxil_dm_dot8_bf16(w0, w1, xp + size_t(p.K));
    if (m_cnt > 2u) a2 += oxil_dm_dot8_bf16(w0, w1, xp + 2u * size_t(p.K));
    if (m_cnt > 3u) a3 += oxil_dm_dot8_bf16(w0, w1, xp + 3u * size_t(p.K));
    if (m_cnt > 4u) a4 += oxil_dm_dot8_bf16(w0, w1, xp + 4u * size_t(p.K));
    if (m_cnt > 5u) a5 += oxil_dm_dot8_bf16(w0, w1, xp + 5u * size_t(p.K));
    if (m_cnt > 6u) a6 += oxil_dm_dot8_bf16(w0, w1, xp + 6u * size_t(p.K));
    if (m_cnt > 7u) a7 += oxil_dm_dot8_bf16(w0, w1, xp + 7u * size_t(p.K));
  }

  for (ushort d = 4; d >= 1; d >>= 1) {
    if (m_cnt > 0u) a0 += simd_shuffle_down(a0, d);
    if (m_cnt > 1u) a1 += simd_shuffle_down(a1, d);
    if (m_cnt > 2u) a2 += simd_shuffle_down(a2, d);
    if (m_cnt > 3u) a3 += simd_shuffle_down(a3, d);
    if (m_cnt > 4u) a4 += simd_shuffle_down(a4, d);
    if (m_cnt > 5u) a5 += simd_shuffle_down(a5, d);
    if (m_cnt > 6u) a6 += simd_shuffle_down(a6, d);
    if (m_cnt > 7u) a7 += simd_shuffle_down(a7, d);
  }
  if (kl == 0u) {
    device ushort* yb = y + size_t(m_base) * size_t(p.N) + size_t(row);
    if (m_cnt > 0u) yb[0] = oxil_dm_to_bf16(a0);
    if (m_cnt > 1u) yb[size_t(p.N)] = oxil_dm_to_bf16(a1);
    if (m_cnt > 2u) yb[2u * size_t(p.N)] = oxil_dm_to_bf16(a2);
    if (m_cnt > 3u) yb[3u * size_t(p.N)] = oxil_dm_to_bf16(a3);
    if (m_cnt > 4u) yb[4u * size_t(p.N)] = oxil_dm_to_bf16(a4);
    if (m_cnt > 5u) yb[5u * size_t(p.N)] = oxil_dm_to_bf16(a5);
    if (m_cnt > 6u) yb[6u * size_t(p.N)] = oxil_dm_to_bf16(a6);
    if (m_cnt > 7u) yb[7u * size_t(p.N)] = oxil_dm_to_bf16(a7);
  }
}

kernel void oxil_direct_q8_bf16_m3(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]],
    const device ushort* biases [[buffer(3)]],
    device ushort* y [[buffer(4)]],
    constant DirectLinearParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint RPS = 4u;
  const uint kl = lane & 7u;
  const uint sg_row = lane >> 3u;
  const uint row = tgp.y * 8u + sg * RPS + sg_row;
  if (row >= p.N) return;

  const uint m_base = tgp.x * 8u;
  if (m_base >= p.M) return;
  const uint m_cnt = min(8u, p.M - m_base);
  const uint n_g = p.K / p.group_size;
  const device uint8_t* wrow = w + size_t(row) * size_t(p.K);
  const device ushort* srow = scales + size_t(row) * size_t(n_g);
  const device ushort* brow = biases + size_t(row) * size_t(n_g);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  const device ushort* xb = x + size_t(m_base) * size_t(p.K);

  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    const uint k0 = k_base + kl * 8u;
    const uint g = k0 / p.group_size;
    const float sc = as_type<float>(uint32_t(srow[g]) << 16u);
    const float bi = as_type<float>(uint32_t(brow[g]) << 16u);
    const uint2 pk = ((const device uint2*)(wrow + k0))[0];
    const float4 w0 = fma(oxil_dm_u8(pk.x), sc, bi);
    const float4 w1 = fma(oxil_dm_u8(pk.y), sc, bi);
    const device ushort* xp = xb + size_t(k0);
    if (m_cnt > 0u) a0 += oxil_dm_dot8_bf16(w0, w1, xp);
    if (m_cnt > 1u) a1 += oxil_dm_dot8_bf16(w0, w1, xp + size_t(p.K));
    if (m_cnt > 2u) a2 += oxil_dm_dot8_bf16(w0, w1, xp + 2u * size_t(p.K));
    if (m_cnt > 3u) a3 += oxil_dm_dot8_bf16(w0, w1, xp + 3u * size_t(p.K));
    if (m_cnt > 4u) a4 += oxil_dm_dot8_bf16(w0, w1, xp + 4u * size_t(p.K));
    if (m_cnt > 5u) a5 += oxil_dm_dot8_bf16(w0, w1, xp + 5u * size_t(p.K));
    if (m_cnt > 6u) a6 += oxil_dm_dot8_bf16(w0, w1, xp + 6u * size_t(p.K));
    if (m_cnt > 7u) a7 += oxil_dm_dot8_bf16(w0, w1, xp + 7u * size_t(p.K));
  }
  for (ushort d = 4; d >= 1; d >>= 1) {
    if (m_cnt > 0u) a0 += simd_shuffle_down(a0, d);
    if (m_cnt > 1u) a1 += simd_shuffle_down(a1, d);
    if (m_cnt > 2u) a2 += simd_shuffle_down(a2, d);
    if (m_cnt > 3u) a3 += simd_shuffle_down(a3, d);
    if (m_cnt > 4u) a4 += simd_shuffle_down(a4, d);
    if (m_cnt > 5u) a5 += simd_shuffle_down(a5, d);
    if (m_cnt > 6u) a6 += simd_shuffle_down(a6, d);
    if (m_cnt > 7u) a7 += simd_shuffle_down(a7, d);
  }
  if (kl == 0u) {
    device ushort* yb = y + size_t(m_base) * size_t(p.N) + size_t(row);
    if (m_cnt > 0u) yb[0] = oxil_dm_to_bf16(a0);
    if (m_cnt > 1u) yb[size_t(p.N)] = oxil_dm_to_bf16(a1);
    if (m_cnt > 2u) yb[2u * size_t(p.N)] = oxil_dm_to_bf16(a2);
    if (m_cnt > 3u) yb[3u * size_t(p.N)] = oxil_dm_to_bf16(a3);
    if (m_cnt > 4u) yb[4u * size_t(p.N)] = oxil_dm_to_bf16(a4);
    if (m_cnt > 5u) yb[5u * size_t(p.N)] = oxil_dm_to_bf16(a5);
    if (m_cnt > 6u) yb[6u * size_t(p.N)] = oxil_dm_to_bf16(a6);
    if (m_cnt > 7u) yb[7u * size_t(p.N)] = oxil_dm_to_bf16(a7);
  }
}
)";

// Tier 1 — Apple9 (M3/M4) Metal 3.2:
// Native HW `bfloat` + `simdgroup_bfloat8x8` + INT-pipe biased affine Q4 decode (`0x43004300u`
// encodes `128 + nibble` in BF16 on the integer pipe with zero FP32 int-to-float conversions!).
inline const char* kDirectApple9Shader = R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct DirectLinearParams {
  uint M;
  uint N;
  uint K;
  uint group_size;
  uint bits;
};

// INT-pipe Q4 -> exact biased BF16 (128.0 + code) via bitwise OR with 0x4300 (BF16 128.0).
inline bfloat4 oxil_a9_q4_lo_biased(uint32_t pk) {
  const uint32_t p0 = ((pk & 0x000Fu) | ((pk & 0x00F0u) << 12u)) | 0x43004300u;
  const uint32_t p1 = (((pk >> 8u) & 0x000Fu) | (((pk >> 8u) & 0x00F0u) << 12u)) | 0x43004300u;
  return bfloat4(as_type<bfloat2>(p0), as_type<bfloat2>(p1));
}

inline bfloat4 oxil_a9_q4_hi_biased(uint32_t pk) {
  const uint32_t hi = pk >> 16u;
  const uint32_t p0 = ((hi & 0x000Fu) | ((hi & 0x00F0u) << 12u)) | 0x43004300u;
  const uint32_t p1 = (((hi >> 8u) & 0x000Fu) | (((hi >> 8u) & 0x00F0u) << 12u)) | 0x43004300u;
  return bfloat4(as_type<bfloat2>(p0), as_type<bfloat2>(p1));
}

inline float oxil_a9_acc_tok(
    const device bfloat* tp, float4 q0, float4 q1, float sc, float bi_adj) {
  const float4 f0 = float4(((const device bfloat4*)tp)[0]);
  const float4 f1 = float4(((const device bfloat4*)tp)[1]);
  const float4 sv = f0 + f1;
  const float s = sv.x + sv.y + sv.z + sv.w;
  return fma(sc, dot(q0, f0) + dot(q1, f1), bi_adj * s);
}

kernel void oxil_direct_q4_bf16_a9(
    const device bfloat* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant DirectLinearParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint RPS = 4u;
  const uint kl = lane & 7u;
  const uint sg_row = lane >> 3u;
  const uint row = tgp.y * 8u + sg * RPS + sg_row;
  if (row >= p.N) return;

  const uint m_base = tgp.x * 8u;
  if (m_base >= p.M) return;
  const uint m_cnt = min(8u, p.M - m_base);
  const uint n_g = p.K / p.group_size;
  const device uint8_t* wrow = w + size_t(row) * size_t(p.K / 2u);
  const device bfloat* srow = scales + size_t(row) * size_t(n_g);
  const device bfloat* brow = biases + size_t(row) * size_t(n_g);
  const device bfloat* xb = x + size_t(m_base) * size_t(p.K);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    const uint k0 = k_base + kl * 8u;
    const uint g = k0 / p.group_size;
    const float sc = float(srow[g]);
    const float bi_adj = fma(-128.0f, sc, float(brow[g]));
    const uint32_t pk = ((const device uint32_t*)(wrow + (k0 >> 1u)))[0];
    const float4 q0 = float4(oxil_a9_q4_lo_biased(pk));
    const float4 q1 = float4(oxil_a9_q4_hi_biased(pk));
    const device bfloat* xp = xb + size_t(k0);
    if (m_cnt > 0u) a0 += oxil_a9_acc_tok(xp, q0, q1, sc, bi_adj);
    if (m_cnt > 1u) a1 += oxil_a9_acc_tok(xp + size_t(p.K), q0, q1, sc, bi_adj);
    if (m_cnt > 2u) a2 += oxil_a9_acc_tok(xp + 2u * size_t(p.K), q0, q1, sc, bi_adj);
    if (m_cnt > 3u) a3 += oxil_a9_acc_tok(xp + 3u * size_t(p.K), q0, q1, sc, bi_adj);
    if (m_cnt > 4u) a4 += oxil_a9_acc_tok(xp + 4u * size_t(p.K), q0, q1, sc, bi_adj);
    if (m_cnt > 5u) a5 += oxil_a9_acc_tok(xp + 5u * size_t(p.K), q0, q1, sc, bi_adj);
    if (m_cnt > 6u) a6 += oxil_a9_acc_tok(xp + 6u * size_t(p.K), q0, q1, sc, bi_adj);
    if (m_cnt > 7u) a7 += oxil_a9_acc_tok(xp + 7u * size_t(p.K), q0, q1, sc, bi_adj);
  }
  for (ushort d = 4; d >= 1; d >>= 1) {
    if (m_cnt > 0u) a0 += simd_shuffle_down(a0, d);
    if (m_cnt > 1u) a1 += simd_shuffle_down(a1, d);
    if (m_cnt > 2u) a2 += simd_shuffle_down(a2, d);
    if (m_cnt > 3u) a3 += simd_shuffle_down(a3, d);
    if (m_cnt > 4u) a4 += simd_shuffle_down(a4, d);
    if (m_cnt > 5u) a5 += simd_shuffle_down(a5, d);
    if (m_cnt > 6u) a6 += simd_shuffle_down(a6, d);
    if (m_cnt > 7u) a7 += simd_shuffle_down(a7, d);
  }
  if (kl == 0u) {
    device bfloat* yb = y + size_t(m_base) * size_t(p.N) + size_t(row);
    if (m_cnt > 0u) yb[0] = bfloat(a0);
    if (m_cnt > 1u) yb[size_t(p.N)] = bfloat(a1);
    if (m_cnt > 2u) yb[2u * size_t(p.N)] = bfloat(a2);
    if (m_cnt > 3u) yb[3u * size_t(p.N)] = bfloat(a3);
    if (m_cnt > 4u) yb[4u * size_t(p.N)] = bfloat(a4);
    if (m_cnt > 5u) yb[5u * size_t(p.N)] = bfloat(a5);
    if (m_cnt > 6u) yb[6u * size_t(p.N)] = bfloat(a6);
    if (m_cnt > 7u) yb[7u * size_t(p.N)] = bfloat(a7);
  }
}
)";

// Tier 2 — Apple10/Apple11 (M5/M6, macOS 26.2+) Metal 4.0 MPP Neural Accelerators:
// Uses `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` `mpp::tensor_ops::matmul2d`
// with FP32 cooperative_tensor accumulation targeting Apple M5/M6 per-core Neural Accelerators!
inline const char* kDirectApple10MppShader = R"(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DirectMppParams {
  uint M;
  uint N;
  uint K;
};

kernel void oxil_direct_dense_bf16_mpp(
    device bfloat* x [[buffer(0)]],
    device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant DirectMppParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  constexpr ushort TM = 32;
  constexpr ushort TN = 64;
  constexpr ushort BK = 64;
  const uint row0 = tgp.x * TM;
  const uint col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb = tensor(w + ulong(col0) * p.K, dextents<int, 2>{int(p.K), n_rem}, array<int, 2>{1, int(p.K)});
  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto b0 = tb.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  for (uint k = 0; k < p.K; k += BK) {
    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    auto sb = tb.template slice<BK, dynamic_extent>(int(k), 0);
    op.run(sa, sb, acc);
    threadgroup_barrier(mem_flags::mem_none);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = row0 + uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (r < p.M && c < p.N) {
      y[ulong(r) * p.N + c] = bfloat(acc[i]);
    }
  }
}
)";

}  // namespace oxil::bridge
