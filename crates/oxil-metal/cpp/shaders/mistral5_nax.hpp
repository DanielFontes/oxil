#pragma once

#include <string>

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP Neural Accelerators (`matmul2d`)
// for Mistral 5 (`NemoChonk-Nano-95B-A7B` — Native BF16/FP8+MXFP4, OXIL Q3-MTP, and MLX Affine Q8/Q4).
// Eliminates the ~4.4x M5 prefill gap by routing ALL prefill linear projections (GDP, DSA, Dense,
// Shortcut MoE router/down/up/shared, lm_head) AND grouped MoE expert GEMMs (`BM=32, BN=64, BK=64`,
// 2x fewer expert DRAM reloads!) onto Apple M5 hardware Neural Accelerators.
inline const char* kMistral5NaxSource = R"(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct M5LinearParams {
  uint T;
  uint N;
  uint K;
  uint apply_relu2;   // 1 -> fused clamped_relu2(16.0) on BF16 output
  uint out_f32;       // 1 -> write FP32 output (router gate / lm_head)
  uint scale_is_f32;  // bit 0: fp8 f32 scale; bit 1: affine scales/biases are F16 (else BF16)
  float clamp_scale;
  float inv_clamp_scale;
};

struct M5MoeGrpParams {
  uint T;
  uint top_k;          // 10
  uint latent_dim;     // 768
  uint inter_dim;      // 4096
  float clamp_scale;   // 16.0
  float inv_clamp;     // 1/16.0
  uint num_experts;    // 512
  uint pad0;
};

struct M5Mxfp4GrpPtrs {
  uint64_t w1;
  uint64_t s1;
  uint64_t w2;
  uint64_t s2;
};

struct M5Q3GrpPtrs {
  uint64_t w1_q;
  uint64_t w1_s;
  uint64_t w1_b;
  uint64_t w2_q;
  uint64_t w2_s;
  uint64_t w2_b;
};

// Branchless SIMD4 FP4 E2M1 -> FP16 decode (ZERO constant-memory LUT serialization!).
inline half4 m5_nax_e2m1_x4_h4(uint16_t packed) {
  const ushort4 n = ushort4(packed & 15u, (packed >> 4u) & 15u, (packed >> 8u) & 15u, (packed >> 12u) & 15u);
  const ushort4 s = (n & 8u) << 12u;
  const ushort4 m = n & 7u;
  const ushort4 h_ge2 = ushort4(0x3800u) + (m << 9u);
  const ushort4 h_lt2 = select(ushort4(0u), ushort4(0x3800u), m == 1u);
  return as_type<half4>(s | select(h_ge2, h_lt2, m < 2u));
}

inline float m5_nax_ue8m0(uint8_t e) {
  return (e == 0u || e == 255u) ? 0.0f : as_type<float>(uint(e) << 23u);
}

constant constexpr uint kM5NaxLd = 72u;
constant constexpr uint kM5NaxLd32 = 40u;

inline uint2 m5_nax_swizzle_tgp(uint2 tgp, uint n_tiles_x, uint m_tiles_y) {
  if (n_tiles_x < 2u || m_tiles_y < 4u) return tgp;
  const uint grp_y = tgp.y >> 2u;
  const uint h = min(4u, m_tiles_y - (grp_y << 2u));
  const uint idx = (tgp.y & 3u) * n_tiles_x + tgp.x;
  return uint2(idx / h, (grp_y << 2u) + (idx % h));
}

inline float m5_nax_ld16(ushort v, bool is_f16) {
  return is_f16 ? float(as_type<half>(v)) : float(as_type<bfloat>(v));
}
inline uchar4 m5_nax_ld_u4b(const device uint8_t* p) {
  return ((ulong(p) & 3ULL) == 0ULL) ? *reinterpret_cast<const device uchar4*>(p) : uchar4(p[0], p[1], p[2], p[3]);
}
inline uint2 m5_nax_ld_u2(const device uint8_t* p) {
  if ((ulong(p) & 7ULL) == 0ULL) return *reinterpret_cast<const device uint2*>(p);
  return uint2(as_type<uint>(m5_nax_ld_u4b(p)), as_type<uint>(m5_nax_ld_u4b(p + 4u)));
}
inline uint4 m5_nax_ld_u4(const device uint8_t* p) {
  if ((ulong(p) & 15ULL) == 0ULL) return *reinterpret_cast<const device uint4*>(p);
  return uint4(as_type<uint>(m5_nax_ld_u4b(p)), as_type<uint>(m5_nax_ld_u4b(p + 4u)),
               as_type<uint>(m5_nax_ld_u4b(p + 8u)), as_type<uint>(m5_nax_ld_u4b(p + 12u)));
}

inline float m5_nax_clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
  const float c = float(bfloat(clamp_scale * metal::precise::tanh(x * inv_clamp_scale)));
  const float r = (c > 0.0f) ? c : 0.0f;
  return r * r;
}

inline bfloat4 m5_nax_fp8_e4m3_bf4(uchar4 q, float sc) {
  const ushort4 u = ushort4(q);
  const ushort4 s = (u & 0x80u) << 8u;
  const ushort4 em = u & 0x7Fu;
  const half4 f_norm = as_type<half4>(s | ushort4((em + 64u) << 7u));
  const half4 f_sub = as_type<half4>(
      s | as_type<ushort4>(as_type<half4>(ushort4(0x2400u | (em << 7u))) - half4(0.015625h)));
  const half4 hv = select(select(f_norm, f_sub, em < 8u), half4(0.0h), em == 0x7Fu);
  return bfloat4(float4(hv) * sc);
}

inline void m5_nax_store_out(
    device uint8_t* y_raw, uint r, uint c, float v, constant M5LinearParams& p) {
  if (p.apply_relu2 != 0u) v = m5_nax_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
  if (p.out_f32 != 0u) {
    reinterpret_cast<device float*>(y_raw)[ulong(r) * ulong(p.N) + ulong(c)] = v;
  } else {
    reinterpret_cast<device bfloat*>(y_raw)[ulong(r) * ulong(p.N) + ulong(c)] = bfloat(v);
  }
}

// ============================================================================
// 1. Direct BF16 Linear NAX (`TM in {8, 64}, TN = 64, BK = 64`, ZERO SRAM copy!)
// Grid: {ceil(N/64), ceil(T/TM), 1}, TG: {128, 1, 1}.
// ============================================================================
template <ushort TM>
inline void m5_bf16_gemm_nax_impl(
    device bfloat* x,
    device bfloat* w,
    device uint8_t* y_raw,
    constant M5LinearParams& p,
    uint2 tgp) {
  constexpr ushort TN = 64;
  constexpr ushort BK = 64;
  if constexpr (TM >= 32) {
    tgp = m5_nax_swizzle_tgp(tgp, (p.N + uint(TN) - 1u) / uint(TN), (p.T + uint(TM) - 1u) / uint(TM));
  }
  const uint n0 = tgp.x * uint(TN);
  const uint m0 = tgp.y * uint(TM);
  if (n0 >= p.N || m0 >= p.T) return;

  const int m_rem = int(min(uint(TM), p.T - m0));
  const int n_rem = int(min(uint(TN), p.N - n0));
  auto ta = tensor(x + ulong(m0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb = tensor(w + ulong(n0) * p.K, dextents<int, 2>{int(p.K), n_rem}, array<int, 2>{1, int(p.K)});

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
  for (uint k = 0u; k < p.K; k += uint(BK)) {
    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    auto sb = tb.template slice<BK, dynamic_extent>(int(k), 0);
    op.run(sa, sb, acc);
    threadgroup_barrier(mem_flags::mem_none);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = m0 + uint(idx[1]);
    const uint c = n0 + uint(idx[0]);
    if (r < p.T && c < p.N) {
      m5_nax_store_out(y_raw, r, c, acc[i], p);
    }
  }
}

#define M5_NAX_BF16_KERNEL(NAME, TM)                                                            \
kernel void NAME(                                                                               \
    device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],                             \
    device uint8_t* y_raw [[buffer(2)]], constant M5LinearParams& p [[buffer(3)]],              \
    uint2 tgp [[threadgroup_position_in_grid]]) {                                               \
  m5_bf16_gemm_nax_impl<TM>(x, w, y_raw, p, tgp);                                               \
}
M5_NAX_BF16_KERNEL(oxil_m5_bf16_gemm_nax, 64)
M5_NAX_BF16_KERNEL(oxil_m5_bf16_gemm_m32_nax, 32)
M5_NAX_BF16_KERNEL(oxil_m5_bf16_gemm_m16_nax, 16)
M5_NAX_BF16_KERNEL(oxil_m5_bf16_gemm_m8_nax, 8)
#undef M5_NAX_BF16_KERNEL

// ============================================================================
// 2. Double-Buffered FP8 E4M3 + UE8M0 Linear NAX (`TM in {8, 16, 32, 64}, TN = 64, BK = 64`)
// 1 barrier per K-step: overlaps next-K FP8 unpack with current-K M5 NAX `matmul2d`!
inline void m5_fp8_nax_unpack_k(
    const device uint8_t* w, const device uint8_t* scales, uint n0, uint k, uint tid,
    uint n_blocks, constant M5LinearParams& p, threadgroup bfloat* wb) {
#pragma unroll
  for (uint iter = 0u; iter < 4u; ++iter) {
    const uint idx = tid + iter * 128u;
    const uint r = idx >> 3u, c = (idx & 7u) << 3u;
    const uint gn = n0 + r, gk = k + c;
    threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(wb + r * kM5NaxLd + c);
    if (gn < p.N && (gk + 7u) < p.K) {
      const float sc = m5_nax_ue8m0(scales[ulong(gn) * ulong(n_blocks) + ulong(gk >> 5u)]);
      const uint2 q = m5_nax_ld_u2(w + ulong(gn) * ulong(p.K) + ulong(gk));
      dst[0] = m5_nax_fp8_e4m3_bf4(as_type<uchar4>(q.x), sc);
      dst[1] = m5_nax_fp8_e4m3_bf4(as_type<uchar4>(q.y), sc);
    } else {
      dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf);
    }
  }
}

template <ushort TM>
inline void m5_fp8_gemm_nax_impl(
    device bfloat* x, const device uint8_t* w, const device uint8_t* scales,
    device uint8_t* y_raw, constant M5LinearParams& p, uint2 tgp, uint tid,
    threadgroup bfloat* wb0, threadgroup bfloat* wb1) {
  constexpr ushort TN = 64;
  constexpr ushort BK = 64;
  if constexpr (TM >= 32) {
    tgp = m5_nax_swizzle_tgp(tgp, (p.N + uint(TN) - 1u) / uint(TN), (p.T + uint(TM) - 1u) / uint(TM));
  }
  const uint n0 = tgp.x * uint(TN), m0 = tgp.y * uint(TM);
  if (n0 >= p.N || m0 >= p.T) return;
  const int m_rem = int(min(uint(TM), p.T - m0)), n_rem = int(min(uint(TN), p.N - n0));
  const uint n_blocks = p.K >> 5u;

  auto ta = tensor(x + ulong(m0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(wb0, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(kM5NaxLd)});
  auto tb1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(wb1, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(kM5NaxLd)});

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) { if (acc.is_valid_element(i)) acc[i] = 0.0f; }

  if (p.K > 0u) m5_fp8_nax_unpack_k(w, scales, n0, 0u, tid, n_blocks, p, wb0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint buf = 0u;
  for (uint k = 0u; k < p.K; k += uint(BK)) {
    const uint k_next = k + uint(BK);
    if (k_next < p.K) m5_fp8_nax_unpack_k(w, scales, n0, k_next, tid, n_blocks, p, (buf == 0u) ? wb1 : wb0);
    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    if (buf == 0u) op.run(sa, tb0, acc); else op.run(sa, tb1, acc);
    buf ^= 1u;
    if (k_next < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
    if (r < p.T && c < p.N) m5_nax_store_out(y_raw, r, c, acc[i], p);
  }
}

#define M5_NAX_FP8_KERNEL(NAME, TM)                                                             \
kernel void NAME(                                                                               \
    device bfloat* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                      \
    const device uint8_t* scales [[buffer(2)]], device uint8_t* y_raw [[buffer(3)]],            \
    constant M5LinearParams& p [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],       \
    uint tid [[thread_index_in_threadgroup]]) {                                                 \
  alignas(16) threadgroup bfloat wb0[64 * 72], wb1[64 * 72];                                    \
  m5_fp8_gemm_nax_impl<TM>(x, w, scales, y_raw, p, tgp, tid, wb0, wb1);                         \
}
M5_NAX_FP8_KERNEL(oxil_m5_fp8_gemm_nax, 64)
M5_NAX_FP8_KERNEL(oxil_m5_fp8_gemm_m32_nax, 32)
M5_NAX_FP8_KERNEL(oxil_m5_fp8_gemm_m16_nax, 16)
M5_NAX_FP8_KERNEL(oxil_m5_fp8_gemm_m8_nax, 8)
#undef M5_NAX_FP8_KERNEL

// 3. Double-Buffered MLX Affine Q8 / Q4 (g=64) Linear NAX (`TM in {8, 16, 32, 64}, TN = 64, BK = 64`)
template <uint BITS>
inline void m5_aff_nax_unpack_k(
    const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    uint n0, uint k, uint r_half, uint c16, ulong w_row_bytes, ulong n_groups, bool w_f16,
    constant M5LinearParams& p, threadgroup bfloat* wb) {
  const uint g = k >> 6u;
#pragma unroll
  for (uint half_i = 0u; half_i < 2u; ++half_i) {
    const uint r = r_half + half_i * 32u, gn = n0 + r, gk = k + c16 * 16u;
    threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(wb + r * kM5NaxLd + c16 * 16u);
    if (gn < p.N) {
      const float sc = m5_nax_ld16(scales[ulong(gn) * n_groups + ulong(g)], w_f16);
      const float bi = m5_nax_ld16(biases[ulong(gn) * n_groups + ulong(g)], w_f16);
      if (BITS == 8u) {
        const uint4 wv = m5_nax_ld_u4(w + ulong(gn) * w_row_bytes + ulong(gk));
        dst[0] = bfloat4(fma(float4(as_type<uchar4>(wv.x)), sc, bi));
        dst[1] = bfloat4(fma(float4(as_type<uchar4>(wv.y)), sc, bi));
        dst[2] = bfloat4(fma(float4(as_type<uchar4>(wv.z)), sc, bi));
        dst[3] = bfloat4(fma(float4(as_type<uchar4>(wv.w)), sc, bi));
      } else {
        const uint2 wv = m5_nax_ld_u2(w + ulong(gn) * w_row_bytes + (ulong(gk) >> 1u));
        const uint32_t u0 = wv.x, u1 = wv.y;
        const bfloat2 a04 = as_type<bfloat2>((u0 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
        const bfloat2 a15 = as_type<bfloat2>(((u0 >> 4u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
        const bfloat2 a26 = as_type<bfloat2>(((u0 >> 8u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
        const bfloat2 a37 = as_type<bfloat2>(((u0 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
        dst[0] = bfloat4(fma(float4(a04.x, a15.x, a26.x, a37.x), sc, bi));
        dst[1] = bfloat4(fma(float4(a04.y, a15.y, a26.y, a37.y), sc, bi));
        const bfloat2 b04 = as_type<bfloat2>((u1 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
        const bfloat2 b15 = as_type<bfloat2>(((u1 >> 4u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
        const bfloat2 b26 = as_type<bfloat2>(((u1 >> 8u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
        const bfloat2 b37 = as_type<bfloat2>(((u1 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
        dst[2] = bfloat4(fma(float4(b04.x, b15.x, b26.x, b37.x), sc, bi));
        dst[3] = bfloat4(fma(float4(b04.y, b15.y, b26.y, b37.y), sc, bi));
      }
    } else {
      dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf); dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
    }
  }
}

template <uint BITS, ushort TM>
inline void m5_affine_gemm_nax_impl(
    device bfloat* x, const device uint8_t* w, const device ushort* scales,
    const device ushort* biases, device uint8_t* y_raw, constant M5LinearParams& p,
    uint2 tgp, uint tid, threadgroup bfloat* wb0, threadgroup bfloat* wb1) {
  constexpr ushort TN = 64;
  constexpr ushort BK = 64;
  if constexpr (TM >= 32) {
    tgp = m5_nax_swizzle_tgp(tgp, (p.N + uint(TN) - 1u) / uint(TN), (p.T + uint(TM) - 1u) / uint(TM));
  }
  const uint n0 = tgp.x * uint(TN), m0 = tgp.y * uint(TM);
  if (n0 >= p.N || m0 >= p.T) return;
  const int m_rem = int(min(uint(TM), p.T - m0)), n_rem = int(min(uint(TN), p.N - n0));
  const bool w_f16 = ((p.scale_is_f32 & 2u) != 0u);
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K >> 6u);

  auto ta = tensor(x + ulong(m0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(wb0, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(kM5NaxLd)});
  auto tb1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(wb1, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(kM5NaxLd)});

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) { if (acc.is_valid_element(i)) acc[i] = 0.0f; }

  const uint r_half = tid >> 2u, c16 = tid & 3u;
  if (p.K > 0u) m5_aff_nax_unpack_k<BITS>(w, scales, biases, n0, 0u, r_half, c16, w_row_bytes, n_groups, w_f16, p, wb0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint buf = 0u;
  for (uint k = 0u; k < p.K; k += uint(BK)) {
    const uint k_next = k + uint(BK);
    if (k_next < p.K) {
      m5_aff_nax_unpack_k<BITS>(w, scales, biases, n0, k_next, r_half, c16, w_row_bytes, n_groups, w_f16, p, (buf == 0u) ? wb1 : wb0);
    }
    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    if (buf == 0u) op.run(sa, tb0, acc); else op.run(sa, tb1, acc);
    buf ^= 1u;
    if (k_next < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
    if (r < p.T && c < p.N) m5_nax_store_out(y_raw, r, c, acc[i], p);
  }
}

#define M5_NAX_AFFINE_KERNEL(NAME, BITS, TM)                                                    \
kernel void NAME(                                                                               \
    device bfloat* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                      \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],       \
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],              \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  alignas(16) threadgroup bfloat wb0[64 * 72], wb1[64 * 72];                                    \
  m5_affine_gemm_nax_impl<BITS, TM>(x, w, scales, biases, y_raw, p, tgp, tid, wb0, wb1);        \
}

M5_NAX_AFFINE_KERNEL(oxil_m5_q8_gemm_nax, 8u, 64)
M5_NAX_AFFINE_KERNEL(oxil_m5_q8_gemm_m32_nax, 8u, 32)
M5_NAX_AFFINE_KERNEL(oxil_m5_q8_gemm_m16_nax, 8u, 16)
M5_NAX_AFFINE_KERNEL(oxil_m5_q8_gemm_m8_nax, 8u, 8)
M5_NAX_AFFINE_KERNEL(oxil_m5_q4_gemm_nax, 4u, 64)
M5_NAX_AFFINE_KERNEL(oxil_m5_q4_gemm_m32_nax, 4u, 32)
M5_NAX_AFFINE_KERNEL(oxil_m5_q4_gemm_m16_nax, 4u, 16)
M5_NAX_AFFINE_KERNEL(oxil_m5_q4_gemm_m8_nax, 4u, 8)
#undef M5_NAX_AFFINE_KERNEL

// ============================================================================
// 4. High-Intensity TN=128 Double-Buffered Dense Linear NAX (`TM=64, TN=128, BK=32`, 8 SGs!)
//    Doubles X-reuse on large-N projections (`N >= 1024, T >= 32`), 20.0 KB SRAM, 1 barrier/K-step!
//    Grid: {ceil(N/128), ceil(T/64), 1}, TG: {256, 1, 1}.
// ============================================================================
kernel void oxil_m5_bf16_gemm_tn128_nax(
    device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
    device uint8_t* y_raw [[buffer(2)]], constant M5LinearParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  tgp = m5_nax_swizzle_tgp(tgp, (p.N + 127u) / 128u, (p.T + 63u) / 64u);
  const uint n0 = tgp.x * 128u, m0 = tgp.y * 64u;
  if (n0 >= p.N || m0 >= p.T) return;
  const int m_rem = int(min(64u, p.T - m0)), n_rem = int(min(128u, p.N - n0));
  auto ta = tensor(x + ulong(m0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb = tensor(w + ulong(n0) * p.K, dextents<int, 2>{int(p.K), n_rem}, array<int, 2>{1, int(p.K)});
  constexpr auto desc = matmul2d_descriptor(
      64, 128, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto a0 = ta.template slice<32, dynamic_extent>(0, 0);
  auto b0 = tb.template slice<32, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) { if (acc.is_valid_element(i)) acc[i] = 0.0f; }
  for (uint k = 0u; k < p.K; k += 32u) {
    auto sa = ta.template slice<32, dynamic_extent>(int(k), 0);
    auto sb = tb.template slice<32, dynamic_extent>(int(k), 0);
    op.run(sa, sb, acc);
    threadgroup_barrier(mem_flags::mem_none);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
    if (r < p.T && c < p.N) m5_nax_store_out(y_raw, r, c, acc[i], p);
  }
}

inline void m5_fp8_nax_unpack_tn128_k32(
    const device uint8_t* w, const device uint8_t* scales, uint n0, uint k, uint tid,
    uint n_blocks, constant M5LinearParams& p, threadgroup bfloat* wb) {
  const uint r = tid >> 1u, c = (tid & 1u) << 4u;
  const uint gn = n0 + r, gk = k + c;
  threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(wb + r * kM5NaxLd32 + c);
  if (gn < p.N && (gk + 15u) < p.K) {
    const float sc = m5_nax_ue8m0(scales[ulong(gn) * ulong(n_blocks) + ulong(gk >> 5u)]);
    const uint4 q = m5_nax_ld_u4(w + ulong(gn) * ulong(p.K) + ulong(gk));
    dst[0] = m5_nax_fp8_e4m3_bf4(as_type<uchar4>(q.x), sc);
    dst[1] = m5_nax_fp8_e4m3_bf4(as_type<uchar4>(q.y), sc);
    dst[2] = m5_nax_fp8_e4m3_bf4(as_type<uchar4>(q.z), sc);
    dst[3] = m5_nax_fp8_e4m3_bf4(as_type<uchar4>(q.w), sc);
  } else {
    dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf); dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
  }
}

kernel void oxil_m5_fp8_gemm_tn128_nax(
    device bfloat* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]], device uint8_t* y_raw [[buffer(3)]],
    constant M5LinearParams& p [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat wb0[128 * 40], wb1[128 * 40];
  tgp = m5_nax_swizzle_tgp(tgp, (p.N + 127u) / 128u, (p.T + 63u) / 64u);
  const uint n0 = tgp.x * 128u, m0 = tgp.y * 64u;
  if (n0 >= p.N || m0 >= p.T) return;
  const int m_rem = int(min(64u, p.T - m0)), n_rem = int(min(128u, p.N - n0));
  const uint n_blocks = p.K >> 5u;
  auto ta = tensor(x + ulong(m0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(wb0, dextents<int, 2>{32, n_rem}, array<int, 2>{1, int(kM5NaxLd32)});
  auto tb1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(wb1, dextents<int, 2>{32, n_rem}, array<int, 2>{1, int(kM5NaxLd32)});
  constexpr auto desc = matmul2d_descriptor(
      64, 128, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto a0 = ta.template slice<32, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) { if (acc.is_valid_element(i)) acc[i] = 0.0f; }
  if (p.K > 0u) m5_fp8_nax_unpack_tn128_k32(w, scales, n0, 0u, tid, n_blocks, p, wb0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint buf = 0u;
  for (uint k = 0u; k < p.K; k += 32u) {
    const uint k_next = k + 32u;
    if (k_next < p.K) m5_fp8_nax_unpack_tn128_k32(w, scales, n0, k_next, tid, n_blocks, p, (buf == 0u) ? wb1 : wb0);
    auto sa = ta.template slice<32, dynamic_extent>(int(k), 0);
    if (buf == 0u) op.run(sa, tb0, acc); else op.run(sa, tb1, acc);
    buf ^= 1u;
    if (k_next < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
    if (r < p.T && c < p.N) m5_nax_store_out(y_raw, r, c, acc[i], p);
  }
}

template <uint BITS>
inline void m5_aff_nax_unpack_tn128_k32(
    const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    uint n0, uint k, uint tid, ulong w_row_bytes, ulong n_groups, bool w_f16,
    constant M5LinearParams& p, threadgroup bfloat* wb) {
  const uint r = tid >> 1u, c = (tid & 1u) << 4u;
  const uint gn = n0 + r, gk = k + c, g = k >> 6u;
  threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(wb + r * kM5NaxLd32 + c);
  if (gn < p.N) {
    const float sc = m5_nax_ld16(scales[ulong(gn) * n_groups + ulong(g)], w_f16);
    const float bi = m5_nax_ld16(biases[ulong(gn) * n_groups + ulong(g)], w_f16);
    if (BITS == 8u) {
      const uint4 wv = m5_nax_ld_u4(w + ulong(gn) * w_row_bytes + ulong(gk));
      dst[0] = bfloat4(fma(float4(as_type<uchar4>(wv.x)), sc, bi));
      dst[1] = bfloat4(fma(float4(as_type<uchar4>(wv.y)), sc, bi));
      dst[2] = bfloat4(fma(float4(as_type<uchar4>(wv.z)), sc, bi));
      dst[3] = bfloat4(fma(float4(as_type<uchar4>(wv.w)), sc, bi));
    } else {
      const uint2 wv = m5_nax_ld_u2(w + ulong(gn) * w_row_bytes + (ulong(gk) >> 1u));
      const uint32_t u0 = wv.x, u1 = wv.y;
      const bfloat2 a04 = as_type<bfloat2>((u0 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 a15 = as_type<bfloat2>(((u0 >> 4u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 a26 = as_type<bfloat2>(((u0 >> 8u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 a37 = as_type<bfloat2>(((u0 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      dst[0] = bfloat4(fma(float4(a04.x, a15.x, a26.x, a37.x), sc, bi));
      dst[1] = bfloat4(fma(float4(a04.y, a15.y, a26.y, a37.y), sc, bi));
      const bfloat2 b04 = as_type<bfloat2>((u1 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 b15 = as_type<bfloat2>(((u1 >> 4u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 b26 = as_type<bfloat2>(((u1 >> 8u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 b37 = as_type<bfloat2>(((u1 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      dst[2] = bfloat4(fma(float4(b04.x, b15.x, b26.x, b37.x), sc, bi));
      dst[3] = bfloat4(fma(float4(b04.y, b15.y, b26.y, b37.y), sc, bi));
    }
  } else {
    dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf); dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
  }
}

template <uint BITS>
inline void m5_affine_gemm_tn128_nax_impl(
    device bfloat* x, const device uint8_t* w, const device ushort* scales,
    const device ushort* biases, device uint8_t* y_raw, constant M5LinearParams& p,
    uint2 tgp, uint tid, threadgroup bfloat* wb0, threadgroup bfloat* wb1) {
  tgp = m5_nax_swizzle_tgp(tgp, (p.N + 127u) / 128u, (p.T + 63u) / 64u);
  const uint n0 = tgp.x * 128u, m0 = tgp.y * 64u;
  if (n0 >= p.N || m0 >= p.T) return;
  const int m_rem = int(min(64u, p.T - m0)), n_rem = int(min(128u, p.N - n0));
  const bool w_f16 = ((p.scale_is_f32 & 2u) != 0u);
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL, n_groups = ulong(p.K >> 6u);
  auto ta = tensor(x + ulong(m0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(wb0, dextents<int, 2>{32, n_rem}, array<int, 2>{1, int(kM5NaxLd32)});
  auto tb1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(wb1, dextents<int, 2>{32, n_rem}, array<int, 2>{1, int(kM5NaxLd32)});
  constexpr auto desc = matmul2d_descriptor(
      64, 128, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto a0 = ta.template slice<32, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) { if (acc.is_valid_element(i)) acc[i] = 0.0f; }
  if (p.K > 0u) m5_aff_nax_unpack_tn128_k32<BITS>(w, scales, biases, n0, 0u, tid, w_row_bytes, n_groups, w_f16, p, wb0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint buf = 0u;
  for (uint k = 0u; k < p.K; k += 32u) {
    const uint k_next = k + 32u;
    if (k_next < p.K) m5_aff_nax_unpack_tn128_k32<BITS>(w, scales, biases, n0, k_next, tid, w_row_bytes, n_groups, w_f16, p, (buf == 0u) ? wb1 : wb0);
    auto sa = ta.template slice<32, dynamic_extent>(int(k), 0);
    if (buf == 0u) op.run(sa, tb0, acc); else op.run(sa, tb1, acc);
    buf ^= 1u;
    if (k_next < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = m0 + uint(idx[1]), c = n0 + uint(idx[0]);
    if (r < p.T && c < p.N) m5_nax_store_out(y_raw, r, c, acc[i], p);
  }
}

kernel void oxil_m5_q8_gemm_tn128_nax(
    device bfloat* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat wb0[128 * 40], wb1[128 * 40];
  m5_affine_gemm_tn128_nax_impl<8u>(x, w, scales, biases, y_raw, p, tgp, tid, wb0, wb1);
}

kernel void oxil_m5_q4_gemm_tn128_nax(
    device bfloat* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat wb0[128 * 40], wb1[128 * 40];
  m5_affine_gemm_tn128_nax_impl<4u>(x, w, scales, biases, y_raw, p, tgp, tid, wb0, wb1);
}

// ============================================================================
// 5. Double-Buffered Flat Indirect Grouped MoE Prefill NAX (`TM=64, TN=64, BK=32`, 20.5 KB SRAM!)
//    True 1-barrier/K-step software pipeline overlapping As gather + branchless E2M1/Q3 unpack
//    with M5 NAX `matmul2d`! Indirect Grid: {ceil(N/64), n_tiles, 1}, TG: {128, 1, 1}.
// ============================================================================
inline void m5_nax_gather_as64_k32(
    const device bfloat* src, const threadgroup uint* batch_row,
    uint nb, uint src_cols, uint kb, uint tid, threadgroup bfloat* As) {
  const uint n_loads = ((nb + 7u) >> 3u) << 6u;  // ceil(nb/8)*64 bfloat4 loads (max 512)
  for (uint idx = tid; idx < n_loads; idx += 128u) {
    const uint a_r = idx >> 3u, a_c = (idx & 7u) << 2u;
    threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(As + a_r * kM5NaxLd32 + a_c);
    *dst = (a_r < nb)
        ? *reinterpret_cast<const device bfloat4*>(src + ulong(batch_row[a_r]) * ulong(src_cols) + ulong(kb + a_c))
        : bfloat4(0.0bf);
  }
}

inline void m5_nax_unpack16_mxfp4_k32(
    const device uint8_t* wp, const device uint8_t* sp,
    uint gn, uint N, uint K, uint kb, uint bq, uint r, threadgroup bfloat* Bs) {
  threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(Bs + r * kM5NaxLd32 + (bq << 4u));
  if (gn >= N) {
    dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf); dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
    return;
  }
  const uint n_blk = K >> 5u, gk = kb + (bq << 4u);
  const float sc = m5_nax_ue8m0(sp[ulong(gn) * ulong(n_blk) + ulong(gk >> 5u)]);
  const uint2 v = m5_nax_ld_u2(wp + ulong(gn) * ulong(K >> 1u) + ulong(gk >> 1u));
  dst[0] = bfloat4(float4(m5_nax_e2m1_x4_h4(uint16_t(v.x & 0xFFFFu))) * sc);
  dst[1] = bfloat4(float4(m5_nax_e2m1_x4_h4(uint16_t(v.x >> 16u))) * sc);
  dst[2] = bfloat4(float4(m5_nax_e2m1_x4_h4(uint16_t(v.y & 0xFFFFu))) * sc);
  dst[3] = bfloat4(float4(m5_nax_e2m1_x4_h4(uint16_t(v.y >> 16u))) * sc);
}

inline void m5_nax_unpack16_q3_k32(
    const device uint* wq, const device ushort* ws, const device ushort* wb,
    uint gn, uint N, uint n_groups, uint kb, uint bq, uint r, threadgroup bfloat* Bs) {
  threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(Bs + r * kM5NaxLd32 + (bq << 4u));
  if (gn >= N) {
    dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf); dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
    return;
  }
  const uint g = kb >> 6u, h = kb >> 5u, n_halves = n_groups << 1u;
  const float sc = float(as_type<bfloat>(ws[ulong(gn) * ulong(n_groups) + ulong(g)]));
  const float bi = float(as_type<bfloat>(wb[ulong(gn) * ulong(n_groups) + ulong(g)]));
  const device uint* u = wq + (ulong(gn) * ulong(n_halves) + ulong(h)) * 3u;
  const uint a0 = u[0], a1 = u[1], a2 = u[2];
  const uint t0 = (bq == 0u) ? a0 : ((a1 >> 16u) | ((a2 & 0xFFu) << 16u));
  const uint t1 = (bq == 0u) ? ((a0 >> 24u) | ((a1 & 0xFFFFu) << 8u)) : (a2 >> 8u);
  const uint t0h = t0 >> 12u, t1h = t1 >> 12u;
  dst[0] = bfloat4(fma(float4(uint4(t0  & 7u, (t0  >> 3u) & 7u, (t0  >> 6u) & 7u, (t0  >> 9u) & 7u)), sc, bi));
  dst[1] = bfloat4(fma(float4(uint4(t0h & 7u, (t0h >> 3u) & 7u, (t0h >> 6u) & 7u, (t0h >> 9u) & 7u)), sc, bi));
  dst[2] = bfloat4(fma(float4(uint4(t1  & 7u, (t1  >> 3u) & 7u, (t1  >> 6u) & 7u, (t1  >> 9u) & 7u)), sc, bi));
  dst[3] = bfloat4(fma(float4(uint4(t1h & 7u, (t1h >> 3u) & 7u, (t1h >> 6u) & 7u, (t1h >> 9u) & 7u)), sc, bi));
}

template <bool IS_W2, bool IS_Q3>
inline void m5_moe_grp_nax_impl(
    const device bfloat* x_in, const device float* topk_weights,
    const device uint2* tile_descs, const device uint* sorted_slots,
    const device M5Mxfp4GrpPtrs* mxfp4_ptrs, const device M5Q3GrpPtrs* q3_ptrs,
    device bfloat* y_out, constant M5MoeGrpParams& p, uint2 tgp, uint tid,
    threadgroup bfloat* As0, threadgroup bfloat* As1,
    threadgroup bfloat* Bs0, threadgroup bfloat* Bs1,
    threadgroup uint* batch_sl, threadgroup uint* batch_row, threadgroup float* batch_w) {
  const uint N = IS_W2 ? p.latent_dim : p.inter_dim;
  const uint K = IS_W2 ? p.inter_dim : p.latent_dim;
  const uint n0 = tgp.x * 64u;
  if (n0 >= N) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x, b0 = td.y >> 8u, nb = td.y & 0xFFu;
  if (nb == 0u) return;

  if (tid < 64u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_row[tid] = (tid < nb) ? (IS_W2 ? sl : (sl / p.top_k)) : 0u;
    if constexpr (IS_W2) batch_w[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint b_r = tid >> 1u, b_q = tid & 1u, n_groups = K >> 6u;
  const int n_rem = int(min(64u, N - n0));
  const device uint8_t* m_wp = nullptr; const device uint8_t* m_sp = nullptr;
  const device uint* q_wq = nullptr; const device ushort* q_ws = nullptr; const device ushort* q_wb = nullptr;
  if constexpr (!IS_Q3) {
    const M5Mxfp4GrpPtrs ep = mxfp4_ptrs[eid];
    m_wp = reinterpret_cast<const device uint8_t*>(IS_W2 ? ep.w2 : ep.w1);
    m_sp = reinterpret_cast<const device uint8_t*>(IS_W2 ? ep.s2 : ep.s1);
  } else {
    const M5Q3GrpPtrs ep = q3_ptrs[eid];
    q_wq = reinterpret_cast<const device uint*>(IS_W2 ? ep.w2_q : ep.w1_q);
    q_ws = reinterpret_cast<const device ushort*>(IS_W2 ? ep.w2_s : ep.w1_s);
    q_wb = reinterpret_cast<const device ushort*>(IS_W2 ? ep.w2_b : ep.w1_b);
  }

  constexpr auto desc = matmul2d_descriptor(
      64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto ta0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(As0, dextents<int, 2>{32, int(nb)}, array<int, 2>{1, int(kM5NaxLd32)});
  auto ta1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(As1, dextents<int, 2>{32, int(nb)}, array<int, 2>{1, int(kM5NaxLd32)});
  auto tb0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(Bs0, dextents<int, 2>{32, n_rem}, array<int, 2>{1, int(kM5NaxLd32)});
  auto tb1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(Bs1, dextents<int, 2>{32, n_rem}, array<int, 2>{1, int(kM5NaxLd32)});
  auto acc = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) { if (acc.is_valid_element(i)) acc[i] = 0.0f; }

  if (K > 0u) {
    m5_nax_gather_as64_k32(x_in, batch_row, nb, K, 0u, tid, As0);
    if constexpr (!IS_Q3) m5_nax_unpack16_mxfp4_k32(m_wp, m_sp, n0 + b_r, N, K, 0u, b_q, b_r, Bs0);
    else m5_nax_unpack16_q3_k32(q_wq, q_ws, q_wb, n0 + b_r, N, n_groups, 0u, b_q, b_r, Bs0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint buf = 0u;
  for (uint kb = 0u; kb < K; kb += 32u) {
    const uint kb_next = kb + 32u;
    if (kb_next < K) {
      threadgroup bfloat* nAs = (buf == 0u) ? As1 : As0;
      threadgroup bfloat* nBs = (buf == 0u) ? Bs1 : Bs0;
      m5_nax_gather_as64_k32(x_in, batch_row, nb, K, kb_next, tid, nAs);
      if constexpr (!IS_Q3) m5_nax_unpack16_mxfp4_k32(m_wp, m_sp, n0 + b_r, N, K, kb_next, b_q, b_r, nBs);
      else m5_nax_unpack16_q3_k32(q_wq, q_ws, q_wb, n0 + b_r, N, n_groups, kb_next, b_q, b_r, nBs);
    }
    if (buf == 0u) op.run(ta0, tb0, acc); else op.run(ta1, tb1, acc);
    buf ^= 1u;
    if (kb_next < K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = uint(idx[1]), gn = n0 + uint(idx[0]);
    if (r < nb && gn < N) {
      const float v = IS_W2 ? (acc[i] * batch_w[r]) : m5_nax_clamped_relu2(acc[i], p.clamp_scale, p.inv_clamp);
      y_out[ulong(batch_sl[r]) * ulong(N) + ulong(gn)] = bfloat(v);
    }
  }
}

kernel void oxil_m5_moe_w1_mxfp4_grp_nax(
    const device bfloat* latent_in [[buffer(0)]], const device uint2* tile_descs [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]], const device M5Mxfp4GrpPtrs* eptrs [[buffer(3)]],
    device bfloat* mid_out [[buffer(4)]], constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat As0[64 * 40], As1[64 * 40], Bs0[64 * 40], Bs1[64 * 40];
  threadgroup uint batch_sl[64], batch_row[64];
  threadgroup float batch_w[1];
  m5_moe_grp_nax_impl<false, false>(latent_in, nullptr, tile_descs, sorted_slots, eptrs, nullptr, mid_out, p, tgp, tid, As0, As1, Bs0, Bs1, batch_sl, batch_row, batch_w);
}

kernel void oxil_m5_moe_w2_mxfp4_grp_nax(
    const device bfloat* mid_in [[buffer(0)]], const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]], const device uint* sorted_slots [[buffer(3)]],
    const device M5Mxfp4GrpPtrs* eptrs [[buffer(4)]], device bfloat* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat As0[64 * 40], As1[64 * 40], Bs0[64 * 40], Bs1[64 * 40];
  threadgroup uint batch_sl[64], batch_row[64];
  threadgroup float batch_w[64];
  m5_moe_grp_nax_impl<true, false>(mid_in, topk_weights, tile_descs, sorted_slots, eptrs, nullptr, slot_out, p, tgp, tid, As0, As1, Bs0, Bs1, batch_sl, batch_row, batch_w);
}

kernel void oxil_m5_moe_w1_q3_grp_nax(
    const device bfloat* latent_in [[buffer(0)]], const device uint2* tile_descs [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]], const device M5Q3GrpPtrs* eptrs [[buffer(3)]],
    device bfloat* mid_out [[buffer(4)]], constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat As0[64 * 40], As1[64 * 40], Bs0[64 * 40], Bs1[64 * 40];
  threadgroup uint batch_sl[64], batch_row[64];
  threadgroup float batch_w[1];
  m5_moe_grp_nax_impl<false, true>(latent_in, nullptr, tile_descs, sorted_slots, nullptr, eptrs, mid_out, p, tgp, tid, As0, As1, Bs0, Bs1, batch_sl, batch_row, batch_w);
}

kernel void oxil_m5_moe_w2_q3_grp_nax(
    const device bfloat* mid_in [[buffer(0)]], const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]], const device uint* sorted_slots [[buffer(3)]],
    const device M5Q3GrpPtrs* eptrs [[buffer(4)]], device bfloat* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat As0[64 * 40], As1[64 * 40], Bs0[64 * 40], Bs1[64 * 40];
  threadgroup uint batch_sl[64], batch_row[64];
  threadgroup float batch_w[64];
  m5_moe_grp_nax_impl<true, true>(mid_in, topk_weights, tile_descs, sorted_slots, nullptr, eptrs, slot_out, p, tgp, tid, As0, As1, Bs0, Bs1, batch_sl, batch_row, batch_w);
}
)";

}  // namespace oxil::metal
