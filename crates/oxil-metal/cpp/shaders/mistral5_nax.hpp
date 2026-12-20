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

constant float kM5NaxFp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float m5_nax_ue8m0(uint8_t e) {
  return (e == 0u) ? 0.0f : as_type<float>(uint(e) << 23u);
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

kernel void oxil_m5_bf16_gemm_nax(
    device bfloat* x [[buffer(0)]],
    device bfloat* w [[buffer(1)]],
    device uint8_t* y_raw [[buffer(2)]],
    constant M5LinearParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  m5_bf16_gemm_nax_impl<64>(x, w, y_raw, p, tgp);
}

kernel void oxil_m5_bf16_gemm_m8_nax(
    device bfloat* x [[buffer(0)]],
    device bfloat* w [[buffer(1)]],
    device uint8_t* y_raw [[buffer(2)]],
    constant M5LinearParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  m5_bf16_gemm_nax_impl<8>(x, w, y_raw, p, tgp);
}

// ============================================================================
// 2. FP8 E4M3 + UE8M0 Linear NAX (`TM in {8, 64}, TN = 64, BK = 64`, 8 KB SRAM)
// Direct device BF16 `ta` x cooperative unpacked `threadgroup bfloat wb[64*64]`.
// Grid: {ceil(N/64), ceil(T/TM), 1}, TG: {128, 1, 1}.
// ============================================================================
template <ushort TM>
inline void m5_fp8_gemm_nax_impl(
    device bfloat* x,
    const device uint8_t* w,
    const device uint8_t* scales,
    device uint8_t* y_raw,
    constant M5LinearParams& p,
    uint2 tgp,
    uint tid,
    threadgroup bfloat* wb) {
  constexpr ushort TN = 64;
  constexpr ushort BK = 64;
  const uint n0 = tgp.x * uint(TN);
  const uint m0 = tgp.y * uint(TM);
  if (n0 >= p.N || m0 >= p.T) return;

  const int m_rem = int(min(uint(TM), p.T - m0));
  const int n_rem = int(min(uint(TN), p.N - n0));
  const uint n_blocks = p.K >> 5u;

  auto ta = tensor(x + ulong(m0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      wb, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK)});

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  // 128 threads cooperatively unpack [64 x 64] FP8 -> 4 iters/thread x 8 weights (`uint2`).
  for (uint k = 0u; k < p.K; k += uint(BK)) {
#pragma unroll
    for (uint iter = 0u; iter < 4u; ++iter) {
      const uint idx = tid + iter * 128u;  // 0..511
      const uint r = idx >> 3u;            // 0..63
      const uint c = (idx & 7u) << 3u;     // 0, 8, ..., 56
      const uint gn = n0 + r;
      const uint gk = k + c;
      threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(wb + r * uint(BK) + c);
      if (gn < p.N && (gk + 7u) < p.K) {
        const uint blk = gk >> 5u;
        const float sc = m5_nax_ue8m0(scales[ulong(gn) * ulong(n_blocks) + ulong(blk)]);
        const uint2 q = m5_nax_ld_u2(w + ulong(gn) * ulong(p.K) + ulong(gk));
        dst[0] = m5_nax_fp8_e4m3_bf4(as_type<uchar4>(q.x), sc);
        dst[1] = m5_nax_fp8_e4m3_bf4(as_type<uchar4>(q.y), sc);
      } else {
        dst[0] = bfloat4(0.0bf);
        dst[1] = bfloat4(0.0bf);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    op.run(sa, tb, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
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

kernel void oxil_m5_fp8_gemm_nax(
    device bfloat* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    device uint8_t* y_raw [[buffer(3)]],
    constant M5LinearParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat wb[64 * 64];
  m5_fp8_gemm_nax_impl<64>(x, w, scales, y_raw, p, tgp, tid, wb);
}

kernel void oxil_m5_fp8_gemm_m8_nax(
    device bfloat* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    device uint8_t* y_raw [[buffer(3)]],
    constant M5LinearParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat wb[64 * 64];
  m5_fp8_gemm_nax_impl<8>(x, w, scales, y_raw, p, tgp, tid, wb);
}

// ============================================================================
// 3. MLX Affine Q8 / Q4 (g=64) Linear NAX (`TM in {8, 64}, TN = 64, BK = 64`)
// Grid: {ceil(N/64), ceil(T/TM), 1}, TG: {128, 1, 1}.
// ============================================================================
template <uint BITS, ushort TM>
inline void m5_affine_gemm_nax_impl(
    device bfloat* x,
    const device uint8_t* w,
    const device ushort* scales,
    const device ushort* biases,
    device uint8_t* y_raw,
    constant M5LinearParams& p,
    uint2 tgp,
    uint tid,
    threadgroup bfloat* wb) {
  constexpr ushort TN = 64;
  constexpr ushort BK = 64;
  const uint n0 = tgp.x * uint(TN);
  const uint m0 = tgp.y * uint(TM);
  if (n0 >= p.N || m0 >= p.T) return;

  const int m_rem = int(min(uint(TM), p.T - m0));
  const int n_rem = int(min(uint(TN), p.N - n0));
  const bool w_f16 = ((p.scale_is_f32 & 2u) != 0u);
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K >> 6u);

  auto ta = tensor(x + ulong(m0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      wb, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK)});

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  // 128 threads x 2 iters = 256 chunks of 16 weights = [64 x 64].
  const uint r_half = tid >> 2u;  // 0..31
  const uint c16 = tid & 3u;      // 0..3
  for (uint k = 0u; k < p.K; k += uint(BK)) {
    const uint g = k >> 6u;
#pragma unroll
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
      const uint r = r_half + half_i * 32u;
      const uint gn = n0 + r;
      const uint gk = k + c16 * 16u;
      threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(wb + r * uint(BK) + c16 * 16u);
      if (gn < p.N) {
        const float sc = m5_nax_ld16(scales[ulong(gn) * n_groups + ulong(g)], w_f16);
        const float bi = m5_nax_ld16(biases[ulong(gn) * n_groups + ulong(g)], w_f16);
        if constexpr (BITS == 8u) {
          const uint4 wv = m5_nax_ld_u4(w + ulong(gn) * w_row_bytes + ulong(gk));
          dst[0] = bfloat4(fma(float4(as_type<uchar4>(wv.x)), sc, bi));
          dst[1] = bfloat4(fma(float4(as_type<uchar4>(wv.y)), sc, bi));
          dst[2] = bfloat4(fma(float4(as_type<uchar4>(wv.z)), sc, bi));
          dst[3] = bfloat4(fma(float4(as_type<uchar4>(wv.w)), sc, bi));
        } else {
          const uint2 wv = m5_nax_ld_u2(w + ulong(gn) * w_row_bytes + (ulong(gk) >> 1u));
          const uint32_t u0 = wv.x;
          const bfloat2 a04 = as_type<bfloat2>((u0 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
          const bfloat2 a15 = as_type<bfloat2>(((u0 >> 4u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
          const bfloat2 a26 = as_type<bfloat2>(((u0 >> 8u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
          const bfloat2 a37 = as_type<bfloat2>(((u0 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
          dst[0] = bfloat4(fma(float4(a04.x, a15.x, a26.x, a37.x), sc, bi));
          dst[1] = bfloat4(fma(float4(a04.y, a15.y, a26.y, a37.y), sc, bi));
          const uint32_t u1 = wv.y;
          const bfloat2 b04 = as_type<bfloat2>((u1 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
          const bfloat2 b15 = as_type<bfloat2>(((u1 >> 4u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
          const bfloat2 b26 = as_type<bfloat2>(((u1 >> 8u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
          const bfloat2 b37 = as_type<bfloat2>(((u1 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
          dst[2] = bfloat4(fma(float4(b04.x, b15.x, b26.x, b37.x), sc, bi));
          dst[3] = bfloat4(fma(float4(b04.y, b15.y, b26.y, b37.y), sc, bi));
        }
      } else {
        dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf);
        dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    op.run(sa, tb, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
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

#define M5_NAX_AFFINE_KERNEL(NAME, BITS, TM)                                                    \
kernel void NAME(                                                                               \
    device bfloat* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                      \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],       \
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],              \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  alignas(16) threadgroup bfloat wb[64 * 64];                                                   \
  m5_affine_gemm_nax_impl<BITS, TM>(x, w, scales, biases, y_raw, p, tgp, tid, wb);              \
}

M5_NAX_AFFINE_KERNEL(oxil_m5_q8_gemm_nax, 8u, 64)
M5_NAX_AFFINE_KERNEL(oxil_m5_q8_gemm_m8_nax, 8u, 8)
M5_NAX_AFFINE_KERNEL(oxil_m5_q4_gemm_nax, 4u, 64)
M5_NAX_AFFINE_KERNEL(oxil_m5_q4_gemm_m8_nax, 4u, 8)
#undef M5_NAX_AFFINE_KERNEL

// ============================================================================
// 4. Grouped MoE Prefill NAX (`BM = 32, BN = 64, BK = 64`, 12.1 KB SRAM!)
//    Covers BOTH Native MXFP4 experts AND OXIL Q3-Mixed experts!
//    Grid: {ceil(N/64), num_experts, 1}, TG: {128, 1, 1}.
// ============================================================================
inline void m5_nax_gather_as32(
    const device bfloat* src,
    const threadgroup uint* batch_sl,
    uint nb, uint src_cols, uint kb, uint div_topk, uint tid,
    threadgroup bfloat* As) {
  for (uint idx = tid; idx < 512u; idx += 128u) {
    const uint a_r = idx >> 4u;          // 0..31
    const uint a_c = (idx & 15u) << 2u;  // 0..60 step 4
    threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(As + a_r * 64u + a_c);
    if (a_r < nb) {
      const uint sl = batch_sl[a_r];
      const uint row = (div_topk != 0u) ? (sl / div_topk) : sl;
      *dst = *reinterpret_cast<const device bfloat4*>(src + ulong(row) * ulong(src_cols) + ulong(kb + a_c));
    } else {
      *dst = bfloat4(0.0bf);
    }
  }
}

inline void m5_nax_unpack16_mxfp4_bf(
    const device uint8_t* wp,
    const device uint8_t* sp,
    uint gn, uint N, uint K, uint kb, uint q, uint r,
    threadgroup bfloat* Bs) {
  threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(Bs + r * 64u + (q << 4u));
  if (gn >= N) {
    dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf);
    dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
    return;
  }
  const uint n_blk = K >> 5u;
  const uint gk = kb + (q << 4u);
  const float sc = m5_nax_ue8m0(sp[ulong(gn) * ulong(n_blk) + ulong(gk >> 5u)]);
  const uint2 v = m5_nax_ld_u2(wp + ulong(gn) * ulong(K >> 1u) + ulong(gk >> 1u));
  const uchar4 p0 = as_type<uchar4>(v.x);
  const uchar4 p1 = as_type<uchar4>(v.y);
  dst[0] = bfloat4(float4(kM5NaxFp4Lut[p0.x & 15u] * sc, kM5NaxFp4Lut[p0.x >> 4u] * sc,
                          kM5NaxFp4Lut[p0.y & 15u] * sc, kM5NaxFp4Lut[p0.y >> 4u] * sc));
  dst[1] = bfloat4(float4(kM5NaxFp4Lut[p0.z & 15u] * sc, kM5NaxFp4Lut[p0.z >> 4u] * sc,
                          kM5NaxFp4Lut[p0.w & 15u] * sc, kM5NaxFp4Lut[p0.w >> 4u] * sc));
  dst[2] = bfloat4(float4(kM5NaxFp4Lut[p1.x & 15u] * sc, kM5NaxFp4Lut[p1.x >> 4u] * sc,
                          kM5NaxFp4Lut[p1.y & 15u] * sc, kM5NaxFp4Lut[p1.y >> 4u] * sc));
  dst[3] = bfloat4(float4(kM5NaxFp4Lut[p1.z & 15u] * sc, kM5NaxFp4Lut[p1.z >> 4u] * sc,
                          kM5NaxFp4Lut[p1.w & 15u] * sc, kM5NaxFp4Lut[p1.w >> 4u] * sc));
}

inline void m5_nax_unpack16_q3_bf(
    const device uint* wq,
    const device ushort* ws,
    const device ushort* wb,
    uint gn, uint N, uint n_groups, uint g, uint q, uint r,
    threadgroup bfloat* Bs) {
  threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(Bs + r * 64u + (q << 4u));
  if (gn >= N) {
    dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf);
    dst[2] = bfloat4(0.0bf); dst[3] = bfloat4(0.0bf);
    return;
  }
  const uint n_halves = n_groups << 1u;
  const float sc = float(as_type<bfloat>(ws[ulong(gn) * ulong(n_groups) + ulong(g)]));
  const float bi = float(as_type<bfloat>(wb[ulong(gn) * ulong(n_groups) + ulong(g)]));
  const uint h = (g << 1u) + (q >> 1u);
  const device uint* u = wq + (ulong(gn) * ulong(n_halves) + ulong(h)) * 3u;
  const uint a0 = u[0], a1 = u[1], a2 = u[2];
  const uint t0 = ((q & 1u) == 0u) ? a0 : ((a1 >> 16u) | ((a2 & 0xFFu) << 16u));
  const uint t1 = ((q & 1u) == 0u) ? ((a0 >> 24u) | ((a1 & 0xFFFFu) << 8u)) : (a2 >> 8u);
  const uint t0h = t0 >> 12u;
  const uint t1h = t1 >> 12u;
  dst[0] = bfloat4(float4(fma(float(t0  & 7u), sc, bi), fma(float((t0  >> 3u) & 7u), sc, bi),
                          fma(float((t0  >> 6u) & 7u), sc, bi), fma(float((t0  >> 9u) & 7u), sc, bi)));
  dst[1] = bfloat4(float4(fma(float(t0h & 7u), sc, bi), fma(float((t0h >> 3u) & 7u), sc, bi),
                          fma(float((t0h >> 6u) & 7u), sc, bi), fma(float((t0h >> 9u) & 7u), sc, bi)));
  dst[2] = bfloat4(float4(fma(float(t1  & 7u), sc, bi), fma(float((t1  >> 3u) & 7u), sc, bi),
                          fma(float((t1  >> 6u) & 7u), sc, bi), fma(float((t1  >> 9u) & 7u), sc, bi)));
  dst[3] = bfloat4(float4(fma(float(t1h & 7u), sc, bi), fma(float((t1h >> 3u) & 7u), sc, bi),
                          fma(float((t1h >> 6u) & 7u), sc, bi), fma(float((t1h >> 9u) & 7u), sc, bi)));
}

kernel void oxil_m5_moe_w1_mxfp4_grp_nax(
    const device bfloat* latent_in [[buffer(0)]],
    const device uint* expert_offsets [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5Mxfp4GrpPtrs* eptrs [[buffer(3)]],
    device bfloat* mid_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint eid = tgp.y;
  const uint s0 = expert_offsets[eid];
  const uint s1 = expert_offsets[eid + 1u];
  const uint n0 = tgp.x * 64u;
  if (s0 >= s1 || n0 >= p.inter_dim) return;

  alignas(16) threadgroup bfloat As[32 * 64];
  alignas(16) threadgroup bfloat Bs[64 * 64];
  threadgroup uint batch_sl[32];

  const M5Mxfp4GrpPtrs ep = eptrs[eid];
  const device uint8_t* wp = reinterpret_cast<const device uint8_t*>(ep.w1);
  const device uint8_t* sp = reinterpret_cast<const device uint8_t*>(ep.s1);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;
  const int n_rem = int(min(64u, p.inter_dim - n0));

  constexpr auto desc = matmul2d_descriptor(
      32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tb = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      Bs, dextents<int, 2>{64, n_rem}, array<int, 2>{1, 64});

  for (uint b = s0; b < s1; b += 32u) {
    const uint nb = min(32u, s1 - b);
    if (tid < 32u) batch_sl[tid] = (tid < nb) ? sorted_slots[b + tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ta = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        As, dextents<int, 2>{64, int(nb)}, array<int, 2>{1, 64});
    auto acc = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint kb = 0u; kb < p.latent_dim; kb += 64u) {
      m5_nax_gather_as32(latent_in, batch_sl, nb, p.latent_dim, kb, p.top_k, tid, As);
      m5_nax_unpack16_mxfp4_bf(wp, sp, n0 + b_r, p.inter_dim, p.latent_dim, kb, b_q, b_r, Bs);
      m5_nax_unpack16_mxfp4_bf(wp, sp, n0 + b_r + 32u, p.inter_dim, p.latent_dim, kb, b_q, b_r + 32u, Bs);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(ta, tb, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      const uint r = uint(idx[1]);
      const uint c = uint(idx[0]);
      const uint gn = n0 + c;
      if (r < nb && gn < p.inter_dim) {
        const uint sl = batch_sl[r];
        mid_out[ulong(sl) * ulong(p.inter_dim) + ulong(gn)] =
            bfloat(m5_nax_clamped_relu2(acc[i], p.clamp_scale, p.inv_clamp));
      }
    }
    if (b + 32u < s1) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void oxil_m5_moe_w2_mxfp4_grp_nax(
    const device bfloat* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* expert_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5Mxfp4GrpPtrs* eptrs [[buffer(4)]],
    device bfloat* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint eid = tgp.y;
  const uint s0 = expert_offsets[eid];
  const uint s1 = expert_offsets[eid + 1u];
  const uint n0 = tgp.x * 64u;
  if (s0 >= s1 || n0 >= p.latent_dim) return;

  alignas(16) threadgroup bfloat As[32 * 64];
  alignas(16) threadgroup bfloat Bs[64 * 64];
  threadgroup uint batch_sl[32];
  threadgroup float batch_w[32];

  const M5Mxfp4GrpPtrs ep = eptrs[eid];
  const device uint8_t* wp = reinterpret_cast<const device uint8_t*>(ep.w2);
  const device uint8_t* sp = reinterpret_cast<const device uint8_t*>(ep.s2);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;
  const int n_rem = int(min(64u, p.latent_dim - n0));

  constexpr auto desc = matmul2d_descriptor(
      32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tb = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      Bs, dextents<int, 2>{64, n_rem}, array<int, 2>{1, 64});

  for (uint b = s0; b < s1; b += 32u) {
    const uint nb = min(32u, s1 - b);
    if (tid < 32u) {
      const uint sl = (tid < nb) ? sorted_slots[b + tid] : 0u;
      batch_sl[tid] = sl;
      batch_w[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ta = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        As, dextents<int, 2>{64, int(nb)}, array<int, 2>{1, 64});
    auto acc = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint kb = 0u; kb < p.inter_dim; kb += 64u) {
      m5_nax_gather_as32(mid_in, batch_sl, nb, p.inter_dim, kb, 0u, tid, As);
      m5_nax_unpack16_mxfp4_bf(wp, sp, n0 + b_r, p.latent_dim, p.inter_dim, kb, b_q, b_r, Bs);
      m5_nax_unpack16_mxfp4_bf(wp, sp, n0 + b_r + 32u, p.latent_dim, p.inter_dim, kb, b_q, b_r + 32u, Bs);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(ta, tb, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      const uint r = uint(idx[1]);
      const uint c = uint(idx[0]);
      const uint gn = n0 + c;
      if (r < nb && gn < p.latent_dim) {
        const uint sl = batch_sl[r];
        slot_out[ulong(sl) * ulong(p.latent_dim) + ulong(gn)] = bfloat(acc[i] * batch_w[r]);
      }
    }
    if (b + 32u < s1) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void oxil_m5_moe_w1_q3_grp_nax(
    const device bfloat* latent_in [[buffer(0)]],
    const device uint* expert_offsets [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5Q3GrpPtrs* eptrs [[buffer(3)]],
    device bfloat* mid_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint eid = tgp.y;
  const uint s0 = expert_offsets[eid];
  const uint s1 = expert_offsets[eid + 1u];
  const uint n0 = tgp.x * 64u;
  if (s0 >= s1 || n0 >= p.inter_dim) return;

  alignas(16) threadgroup bfloat As[32 * 64];
  alignas(16) threadgroup bfloat Bs[64 * 64];
  threadgroup uint batch_sl[32];

  const M5Q3GrpPtrs ep = eptrs[eid];
  const device uint* wq = reinterpret_cast<const device uint*>(ep.w1_q);
  const device ushort* ws = reinterpret_cast<const device ushort*>(ep.w1_s);
  const device ushort* wb = reinterpret_cast<const device ushort*>(ep.w1_b);
  const uint n_groups = p.latent_dim >> 6u;
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;
  const int n_rem = int(min(64u, p.inter_dim - n0));

  constexpr auto desc = matmul2d_descriptor(
      32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tb = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      Bs, dextents<int, 2>{64, n_rem}, array<int, 2>{1, 64});

  for (uint b = s0; b < s1; b += 32u) {
    const uint nb = min(32u, s1 - b);
    if (tid < 32u) batch_sl[tid] = (tid < nb) ? sorted_slots[b + tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ta = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        As, dextents<int, 2>{64, int(nb)}, array<int, 2>{1, 64});
    auto acc = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint g = 0u; g < n_groups; ++g) {
      m5_nax_gather_as32(latent_in, batch_sl, nb, p.latent_dim, g << 6u, p.top_k, tid, As);
      m5_nax_unpack16_q3_bf(wq, ws, wb, n0 + b_r, p.inter_dim, n_groups, g, b_q, b_r, Bs);
      m5_nax_unpack16_q3_bf(wq, ws, wb, n0 + b_r + 32u, p.inter_dim, n_groups, g, b_q, b_r + 32u, Bs);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(ta, tb, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      const uint r = uint(idx[1]);
      const uint c = uint(idx[0]);
      const uint gn = n0 + c;
      if (r < nb && gn < p.inter_dim) {
        const uint sl = batch_sl[r];
        mid_out[ulong(sl) * ulong(p.inter_dim) + ulong(gn)] =
            bfloat(m5_nax_clamped_relu2(acc[i], p.clamp_scale, p.inv_clamp));
      }
    }
    if (b + 32u < s1) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void oxil_m5_moe_w2_q3_grp_nax(
    const device bfloat* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* expert_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5Q3GrpPtrs* eptrs [[buffer(4)]],
    device bfloat* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint eid = tgp.y;
  const uint s0 = expert_offsets[eid];
  const uint s1 = expert_offsets[eid + 1u];
  const uint n0 = tgp.x * 64u;
  if (s0 >= s1 || n0 >= p.latent_dim) return;

  alignas(16) threadgroup bfloat As[32 * 64];
  alignas(16) threadgroup bfloat Bs[64 * 64];
  threadgroup uint batch_sl[32];
  threadgroup float batch_w[32];

  const M5Q3GrpPtrs ep = eptrs[eid];
  const device uint* wq = reinterpret_cast<const device uint*>(ep.w2_q);
  const device ushort* ws = reinterpret_cast<const device ushort*>(ep.w2_s);
  const device ushort* wb = reinterpret_cast<const device ushort*>(ep.w2_b);
  const uint n_groups = p.inter_dim >> 6u;
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;
  const int n_rem = int(min(64u, p.latent_dim - n0));

  constexpr auto desc = matmul2d_descriptor(
      32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tb = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      Bs, dextents<int, 2>{64, n_rem}, array<int, 2>{1, 64});

  for (uint b = s0; b < s1; b += 32u) {
    const uint nb = min(32u, s1 - b);
    if (tid < 32u) {
      const uint sl = (tid < nb) ? sorted_slots[b + tid] : 0u;
      batch_sl[tid] = sl;
      batch_w[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ta = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        As, dextents<int, 2>{64, int(nb)}, array<int, 2>{1, 64});
    auto acc = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    for (uint g = 0u; g < n_groups; ++g) {
      m5_nax_gather_as32(mid_in, batch_sl, nb, p.inter_dim, g << 6u, 0u, tid, As);
      m5_nax_unpack16_q3_bf(wq, ws, wb, n0 + b_r, p.latent_dim, n_groups, g, b_q, b_r, Bs);
      m5_nax_unpack16_q3_bf(wq, ws, wb, n0 + b_r + 32u, p.latent_dim, n_groups, g, b_q, b_r + 32u, Bs);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(ta, tb, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      const uint r = uint(idx[1]);
      const uint c = uint(idx[0]);
      const uint gn = n0 + c;
      if (r < nb && gn < p.latent_dim) {
        const uint sl = batch_sl[r];
        slot_out[ulong(sl) * ulong(p.latent_dim) + ulong(gn)] = bfloat(acc[i] * batch_w[r]);
      }
    }
    if (b + 32u < s1) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)";

}  // namespace oxil::metal
