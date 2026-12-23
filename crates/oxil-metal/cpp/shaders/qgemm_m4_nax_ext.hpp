#pragma once

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Extended Metal 4.0 MPP Neural Accelerator kernels!
// - `oxil_qgemm_q*_nax_m4_l64_tn128`: `TM=64, TN=128, BK=32` double-buffered (`8` SGs, 20 KB SRAM,
//   2x A-matrix reuse + 2x NAX columns/TG for high-throughput prefill on M5/M6!).
// - `oxil_qgemm_q*_nax_m4_tn32*`: `TN=32, BK=64` double-buffered (`4` SGs, 9.2 KB SRAM, 2x occupancy
//   on small-N KV projections `N <= 1024` & routers `N = 256` across 40-core M5 Max!).
// - `oxil_qgemm_q4_nax_m4_swiglu*`: Fused `gate + up + SiLU/GELU-tanh` NAX kernel (`TM in {16, 64}`,
//   zero `mlp_up` DRAM write + 52 fewer barriers on Glimmer!).
// - `oxil_quantize_x_i8_blk64` + `oxil_qgemm_q{4,6,8}_a8_nax_m4_l64`: Per-64-block INT8 activation
//   quantization + 42 TOP/s hardware INT8xINT8->INT32 NAX prefill (`TM=64, TN=128, BK=64`, 8 SGs)!
inline const char* kQgemmM4NaxExtSource = R"(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct QgemmParams {
  uint M;
  uint N;
  uint K;
  uint group_size;
  uint bits;
  uint prefix_rows;
  uint tail_start;
  uint flags;
  uint y_stride;
  uint y_col_off;
  uint pad0;
  uint pad1;
};

inline float nax_ld16(ushort v, bool is_f16) {
  return is_f16 ? float(as_type<half>(v)) : float(as_type<bfloat>(v));
}

inline ushort nax_st16(float v, bool is_f16) {
  return is_f16 ? as_type<ushort>(half(metal::clamp(v, -65504.0f, 65504.0f))) : as_type<ushort>(bfloat(v));
}

inline float nax_swiglu(float g, float u, bool use_gelu) {
  if (use_gelu) {
    if (g > 10.0f) return g * u;
    if (g < -10.0f) return 0.0f;
    const float gc = metal::clamp(g, -10.0f, 10.0f);
    const float inner = metal::clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -20.0f, 20.0f);
    return 0.5f * g * (1.0f + metal::precise::tanh(inner)) * u;
  }
  const float e = metal::precise::exp(-metal::abs(g));
  const float sig = (g >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
  return g * sig * u;
}

template <typename XT>
inline void nax_unpack8_q4_e(uint32_t u, float sc, float bi, threadgroup vec<XT, 4>* dst) {
  if constexpr (is_same_v<XT, half>) {
    const half sh = half(sc), bh = half(bi);
    const half2 w04 = fma(as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sh, bh);
    const half2 w15 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sh, bh);
    const half2 w26 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sh, bh);
    const half2 w37 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sh, bh);
    dst[0] = half4(w04.x, w15.x, w26.x, w37.x);
    dst[1] = half4(w04.y, w15.y, w26.y, w37.y);
  } else {
    const bfloat2 q04 = as_type<bfloat2>((u & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q15 = as_type<bfloat2>(((u >> 4u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q26 = as_type<bfloat2>(((u >> 8u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q37 = as_type<bfloat2>(((u >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    dst[0] = vec<XT, 4>(fma(float4(q04.x, q15.x, q26.x, q37.x), sc, bi));
    dst[1] = vec<XT, 4>(fma(float4(q04.y, q15.y, q26.y, q37.y), sc, bi));
  }
}

template <typename XT, uint BITS>
inline void nax_dequant16_blk(
    const device uint8_t* w_row, const device ushort* s_row, const device ushort* b_row,
    uint k0, uint gs_shift, bool w_f16, bool ok, threadgroup vec<XT, 4>* dst) {
  if (!ok) {
    const vec<XT, 4> z = vec<XT, 4>(XT(0.0f));
    dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
    return;
  }
  const uint g = k0 >> gs_shift;
  const float sc = nax_ld16(s_row[g], w_f16);
  const float bi = nax_ld16(b_row[g], w_f16);
  if constexpr (BITS == 4u) {
    const uint2 wv = reinterpret_cast<const device uint2*>(w_row + (ulong(k0) >> 1u))[0];
    nax_unpack8_q4_e<XT>(wv.x, sc, bi, dst + 0u);
    nax_unpack8_q4_e<XT>(wv.y, sc, bi, dst + 2u);
  } else if constexpr (BITS == 8u) {
    const device uint2* wp = reinterpret_cast<const device uint2*>(w_row + ulong(k0));
    const uint4 w0 = uint4(wp[0], wp[1]);
    dst[0] = vec<XT, 4>(fma(float4(as_type<uchar4>(w0.x)), sc, bi));
    dst[1] = vec<XT, 4>(fma(float4(as_type<uchar4>(w0.y)), sc, bi));
    dst[2] = vec<XT, 4>(fma(float4(as_type<uchar4>(w0.z)), sc, bi));
    dst[3] = vec<XT, 4>(fma(float4(as_type<uchar4>(w0.w)), sc, bi));
  } else if constexpr (BITS == 6u) {
    const device uint32_t* up =
        reinterpret_cast<const device uint32_t*>(w_row + ulong(k0) * 3ULL / 4ULL);
    const uint32_t a0w = up[0], a1w = up[1], a2w = up[2];
    const uint32_t tv[4] = {
        a0w, (a0w >> 24u) | (a1w << 8u), (a1w >> 16u) | (a2w << 16u), a2w >> 8u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t t = tv[i];
      dst[i] = vec<XT, 4>(fma(float4(
          float(t & 0x3Fu), float((t >> 6u) & 0x3Fu),
          float((t >> 12u) & 0x3Fu), float((t >> 18u) & 0x3Fu)), sc, bi));
    }
  } else if constexpr (BITS == 3u) {
    const device uint8_t* p = w_row + ulong(k0) * 3ULL / 8ULL;
    const uint32_t u0 = uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u);
    const uint32_t u1 = uint32_t(p[3]) | (uint32_t(p[4]) << 8u) | (uint32_t(p[5]) << 16u);
    dst[0] = vec<XT, 4>(fma(float4(float(u0 & 7u), float((u0 >> 3u) & 7u), float((u0 >> 6u) & 7u), float((u0 >> 9u) & 7u)), sc, bi));
    dst[1] = vec<XT, 4>(fma(float4(float((u0 >> 12u) & 7u), float((u0 >> 15u) & 7u), float((u0 >> 18u) & 7u), float((u0 >> 21u) & 7u)), sc, bi));
    dst[2] = vec<XT, 4>(fma(float4(float(u1 & 7u), float((u1 >> 3u) & 7u), float((u1 >> 6u) & 7u), float((u1 >> 9u) & 7u)), sc, bi));
    dst[3] = vec<XT, 4>(fma(float4(float((u1 >> 12u) & 7u), float((u1 >> 15u) & 7u), float((u1 >> 18u) & 7u), float((u1 >> 21u) & 7u)), sc, bi));
  } else if constexpr (BITS == 2u) {
    const uint32_t u = reinterpret_cast<const device uint32_t*>(w_row + (ulong(k0) >> 2u))[0];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t t = u >> (i * 8u);
      dst[i] = vec<XT, 4>(fma(float4(
          float(t & 3u), float((t >> 2u) & 3u), float((t >> 4u) & 3u), float((t >> 6u) & 3u)), sc, bi));
    }
  } else {
    const device uint8_t* p = w_row + ulong(k0) * 5ULL / 8ULL;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const device uint8_t* q = p + h * 5;
      const uint32_t lo = uint32_t(q[0]) | (uint32_t(q[1]) << 8u)
          | (uint32_t(q[2]) << 16u) | (uint32_t(q[3]) << 24u);
      const uint32_t hi = uint32_t(q[4]);
      dst[h * 2 + 0] = vec<XT, 4>(fma(float4(
          float(lo & 31u), float((lo >> 5u) & 31u), float((lo >> 10u) & 31u), float((lo >> 15u) & 31u)), sc, bi));
      dst[h * 2 + 1] = vec<XT, 4>(fma(float4(
          float((lo >> 20u) & 31u), float((lo >> 25u) & 31u),
          float((lo >> 30u) | ((hi & 7u) << 2u)), float((hi >> 3u) & 31u)), sc, bi));
    }
  }
}

// 1. High-throughput Prefill NAX: `TM=64, TN=128, BK=32` double-buffered (`8` SGs = 256 threads, 20 KB SRAM!).
template <typename XT, uint BITS>
inline void qgemm_nax_l64_tn128_impl(
    device XT* x, const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    device ushort* y, constant QgemmParams& p, uint2 tgp, uint tid,
    threadgroup XT* wb0, threadgroup XT* wb1) {
  constexpr ushort TM = 64, TN = 128, BK = 32, BK_PAD = 40;
  uint tile_m = tgp.x, tile_n = tgp.y;
  const uint m_tiles = (p.M + 63u) >> 6u;
  const uint n_tiles = (p.N + 127u) >> 7u;
  if (m_tiles >= 4u && n_tiles >= 4u) {
    constexpr uint SW = 4u;
    const uint lin = tile_n * m_tiles + tile_m;
    const uint grp = lin / (SW * n_tiles);
    const uint rem = lin - grp * (SW * n_tiles);
    const uint sw_m = min(SW, m_tiles - grp * SW);
    tile_m = grp * SW + (rem % sw_m);
    tile_n = rem / sw_m;
  }
  const uint row0 = tile_m * TM, col0 = tile_n * TN;
  if (row0 >= p.M || col0 >= p.N) return;
  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const uint gs_shift = ctz(p.group_size);

  const uint r_loc = tid >> 1u;   // 0..127
  const uint c16 = tid & 1u;      // 0..1 (16 weights/thread)
  const uint out_r = col0 + r_loc;
  const bool ok = (out_r < p.N);
  const uint src_r = ok
      ? ((p.prefix_rows == 0u || out_r < p.prefix_rows) ? out_r : (p.tail_start + (out_r - p.prefix_rows)))
      : 0u;
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K) >> gs_shift;
  const device uint8_t* w_row = w + ulong(src_r) * w_row_bytes;
  const device ushort* s_row = scales + ulong(src_r) * n_groups;
  const device ushort* b_row = biases + ulong(src_r) * n_groups;
  threadgroup vec<XT, 4>* dst0 = reinterpret_cast<threadgroup vec<XT, 4>*>(wb0 + r_loc * BK_PAD + c16 * 16u);
  threadgroup vec<XT, 4>* dst1 = reinterpret_cast<threadgroup vec<XT, 4>*>(wb1 + r_loc * BK_PAD + c16 * 16u);

  auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup XT, dextents<int, 2>, tensor_inline>(
      wb0, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});
  auto tb1 = tensor<threadgroup XT, dextents<int, 2>, tensor_inline>(
      wb1, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  nax_dequant16_blk<XT, BITS>(w_row, s_row, b_row, c16 * 16u, gs_shift, w_f16, ok, dst0);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint cur = 0u;
  for (uint k = 0u; k < p.K; k += BK) {
    const bool has_next = (k + BK < p.K);
    if constexpr (BITS == 4u) {
      uint2 nw = uint2(0u);
      float nsc = 0.0f, nbi = 0.0f;
      if (has_next && ok) {
        const uint nk0 = k + BK + c16 * 16u;
        nw = reinterpret_cast<const device uint2*>(w_row + (ulong(nk0) >> 1u))[0];
        const uint ng = nk0 >> gs_shift;
        nsc = nax_ld16(s_row[ng], w_f16);
        nbi = nax_ld16(b_row[ng], w_f16);
      }
      auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
      if (cur == 0u) op.run(sa, tb0, acc);
      else           op.run(sa, tb1, acc);
      if (has_next) {
        threadgroup vec<XT, 4>* nd = (cur == 0u) ? dst1 : dst0;
        if (ok) {
          nax_unpack8_q4_e<XT>(nw.x, nsc, nbi, nd + 0u);
          nax_unpack8_q4_e<XT>(nw.y, nsc, nbi, nd + 2u);
        } else {
          const vec<XT, 4> z = vec<XT, 4>(XT(0.0f));
          nd[0] = z; nd[1] = z; nd[2] = z; nd[3] = z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur ^= 1u;
      }
    } else {
      if (has_next) {
        nax_dequant16_blk<XT, BITS>(
            w_row, s_row, b_row, k + BK + c16 * 16u, gs_shift, w_f16, ok, (cur == 0u) ? dst1 : dst0);
      }
      auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
      if (cur == 0u) op.run(sa, tb0, acc);
      else           op.run(sa, tb1, acc);
      if (has_next) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur ^= 1u;
      }
    }
  }

  const ulong y_stride = ulong((p.y_stride != 0u) ? p.y_stride : p.N);
  const ulong y_col_off = ulong(p.y_col_off);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = row0 + uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (r < p.M && c < p.N) {
      y[ulong(r) * y_stride + y_col_off + c] = nax_st16(acc[i], y_f16);
    }
  }
}

// 2. Small-N high-occupancy NAX (`TN=32, BK=64`, 4 SGs, 9.2 KB SRAM -> 2x TGs on KV/router!).
template <typename XT, uint BITS, ushort TM>
inline void qgemm_nax_tn32_impl(
    device XT* x, const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    device ushort* y, constant QgemmParams& p, uint2 tgp, uint tid,
    threadgroup XT* wb0, threadgroup XT* wb1) {
  constexpr ushort TN = 32, BK = 64, BK_PAD = 72;
  const uint row0 = tgp.x * TM, col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;
  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const uint gs_shift = ctz(p.group_size);

  const uint r_loc = tid >> 2u;   // 0..31
  const uint c16 = tid & 3u;      // 0..3 (16 weights/thread)
  const uint out_r = col0 + r_loc;
  const bool ok = (out_r < p.N);
  const uint src_r = ok
      ? ((p.prefix_rows == 0u || out_r < p.prefix_rows) ? out_r : (p.tail_start + (out_r - p.prefix_rows)))
      : 0u;
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K) >> gs_shift;
  const device uint8_t* w_row = w + ulong(src_r) * w_row_bytes;
  const device ushort* s_row = scales + ulong(src_r) * n_groups;
  const device ushort* b_row = biases + ulong(src_r) * n_groups;
  threadgroup vec<XT, 4>* dst0 = reinterpret_cast<threadgroup vec<XT, 4>*>(wb0 + r_loc * BK_PAD + c16 * 16u);
  threadgroup vec<XT, 4>* dst1 = reinterpret_cast<threadgroup vec<XT, 4>*>(wb1 + r_loc * BK_PAD + c16 * 16u);

  auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup XT, dextents<int, 2>, tensor_inline>(
      wb0, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});
  auto tb1 = tensor<threadgroup XT, dextents<int, 2>, tensor_inline>(
      wb1, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  nax_dequant16_blk<XT, BITS>(w_row, s_row, b_row, c16 * 16u, gs_shift, w_f16, ok, dst0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint cur = 0u;
  for (uint k = 0u; k < p.K; k += BK) {
    const bool has_next = (k + BK < p.K);
    if (has_next) {
      nax_dequant16_blk<XT, BITS>(
          w_row, s_row, b_row, k + BK + c16 * 16u, gs_shift, w_f16, ok, (cur == 0u) ? dst1 : dst0);
    }
    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    if (cur == 0u) op.run(sa, tb0, acc);
    else           op.run(sa, tb1, acc);
    if (has_next) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cur ^= 1u;
    }
  }
  const ulong y_stride = ulong((p.y_stride != 0u) ? p.y_stride : p.N);
  const ulong y_col_off = ulong(p.y_col_off);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = row0 + uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (r < p.M && c < p.N) {
      y[ulong(r) * y_stride + y_col_off + c] = nax_st16(acc[i], y_f16);
    }
  }
}

// 3. Fused NAX `gate_proj + up_proj + SiLU/GELU-tanh` (`TN=32, BK=64`, 4 SGs, 18.4 KB SRAM).
template <typename XT, uint BITS, ushort TM>
inline void qgemm_nax_swiglu_impl(
    device XT* x,
    const device uint8_t* wg, const device ushort* sg, const device ushort* bg,
    const device uint8_t* wu, const device ushort* su, const device ushort* bu,
    device ushort* y, constant QgemmParams& p, uint2 tgp, uint tid,
    threadgroup XT* wb_g, threadgroup XT* wb_u) {
  constexpr ushort TN = 32, BK = 64, BK_PAD = 72;
  const uint row0 = tgp.x * TM, col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;
  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const bool use_gelu = ((p.flags & 8u) != 0u);
  const uint gs_shift = ctz(p.group_size);

  const uint is_up = tid >> 6u;       // 0..1 (64 threads gate, 64 threads up)
  const uint r_loc = (tid >> 1u) & 31u; // 0..31
  const uint c32 = tid & 1u;          // 0..1 (32 weights/thread)
  const uint out_r = col0 + r_loc;
  const bool ok = (out_r < p.N);
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K) >> gs_shift;
  const device uint8_t* w_row = (is_up ? wu : wg) + ulong(ok ? out_r : 0u) * w_row_bytes;
  const device ushort* s_row = (is_up ? su : sg) + ulong(ok ? out_r : 0u) * n_groups;
  const device ushort* b_row = (is_up ? bu : bg) + ulong(ok ? out_r : 0u) * n_groups;
  threadgroup vec<XT, 4>* dst = reinterpret_cast<threadgroup vec<XT, 4>*>(
      (is_up ? wb_u : wb_g) + r_loc * BK_PAD + c32 * 32u);

  auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tbg = tensor<threadgroup XT, dextents<int, 2>, tensor_inline>(
      wb_g, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});
  auto tbu = tensor<threadgroup XT, dextents<int, 2>, tensor_inline>(
      wb_u, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc_g = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tbg), float>();
  auto acc_u = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tbu), float>();
#pragma unroll
  for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
    if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
  }

  for (uint k = 0u; k < p.K; k += BK) {
    nax_dequant16_blk<XT, BITS>(w_row, s_row, b_row, k + c32 * 32u + 0u,  gs_shift, w_f16, ok, dst + 0u);
    nax_dequant16_blk<XT, BITS>(w_row, s_row, b_row, k + c32 * 32u + 16u, gs_shift, w_f16, ok, dst + 4u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    op.run(sa, tbg, acc_g);
    op.run(sa, tbu, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const ulong y_stride = ulong((p.y_stride != 0u) ? p.y_stride : p.N);
  const ulong y_col_off = ulong(p.y_col_off);
#pragma unroll
  for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
    if (!acc_g.is_valid_element(i)) continue;
    auto idx = acc_g.get_multidimensional_index(i);
    const uint r = row0 + uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (r < p.M && c < p.N) {
      y[ulong(r) * y_stride + y_col_off + c] = nax_st16(nax_swiglu(acc_g[i], acc_u[i], use_gelu), y_f16);
    }
  }
}

// 4. Per-64-element-block INT8 activation quantizer (exact FP32 x_sum for zero-error affine bias!).
// Grid: {K / 64, M, 1}, TG: {64, 1, 1} (2 SGs/block -> ~4 us for [512, 4096]!).
kernel void oxil_quantize_x_i8_blk64(
    const device ushort* x_in [[buffer(0)]],
    device int8_t* x_i8 [[buffer(1)]],
    device float* x_sc [[buffer(2)]],
    device float* x_sum [[buffer(3)]],
    constant uint4& mkf [[buffer(4)]], // {M, K, x_f16, pad}
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tgp.x;
  const uint row = tgp.y;
  const uint M = mkf.x, K = mkf.y;
  const bool x_f16 = (mkf.z != 0u);
  if (row >= M) return;
  const uint n_blks = K >> 6u;
  const ulong idx = ulong(row) * ulong(K) + ulong(blk) * 64ULL + ulong(tid);
  const float v = nax_ld16(x_in[idx], x_f16);
  const float smx = simd_max(metal::abs(v));
  const float ssm = simd_sum(v);
  threadgroup float tmx[2], tsm[2];
  if (lane == 0u) { tmx[sg] = smx; tsm[sg] = ssm; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float amax = metal::max(tmx[0], tmx[1]);
  const float sc = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
  const float inv = (sc > 0.0f) ? (127.0f / amax) : 0.0f;
  const int qi = int(metal::clamp(metal::rint(v * inv), -127.0f, 127.0f));
  x_i8[idx] = int8_t(qi);
  if (tid == 0u) {
    const ulong bidx = ulong(row) * ulong(n_blks) + ulong(blk);
    x_sc[bidx] = sc;
    x_sum[bidx] = tsm[0] + tsm[1];
  }
}

template <uint BITS>
inline void nax_unpack32_i8(const device uint8_t* w_row, uint k0, bool ok, threadgroup int8_t* dst) {
  if (!ok) {
    threadgroup uint2* d2 = reinterpret_cast<threadgroup uint2*>(dst);
    d2[0] = uint2(0u); d2[1] = uint2(0u); d2[2] = uint2(0u); d2[3] = uint2(0u);
    return;
  }
  if constexpr (BITS == 4u) {
    const device uint2* wp = reinterpret_cast<const device uint2*>(w_row + (ulong(k0) >> 1u));
    const uint4 wv = uint4(wp[0], wp[1]);
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t u = words[i];
      dst[i * 8 + 0] = int8_t(int(u & 0xFu) - 8);
      dst[i * 8 + 1] = int8_t(int((u >> 4u) & 0xFu) - 8);
      dst[i * 8 + 2] = int8_t(int((u >> 8u) & 0xFu) - 8);
      dst[i * 8 + 3] = int8_t(int((u >> 12u) & 0xFu) - 8);
      dst[i * 8 + 4] = int8_t(int((u >> 16u) & 0xFu) - 8);
      dst[i * 8 + 5] = int8_t(int((u >> 20u) & 0xFu) - 8);
      dst[i * 8 + 6] = int8_t(int((u >> 24u) & 0xFu) - 8);
      dst[i * 8 + 7] = int8_t(int((u >> 28u) & 0xFu) - 8);
    }
  } else if constexpr (BITS == 8u) {
    const device uint2* wp = reinterpret_cast<const device uint2*>(w_row + ulong(k0));
    const uint32_t words[8] = {wp[0].x, wp[0].y, wp[1].x, wp[1].y, wp[2].x, wp[2].y, wp[3].x, wp[3].y};
    threadgroup uint32_t* d32 = reinterpret_cast<threadgroup uint32_t*>(dst);
#pragma unroll
    for (int i = 0; i < 8; ++i) d32[i] = words[i] ^ 0x80808080u;
  } else {
    // BITS == 6: 32 weights = 24 bytes
    const device uint32_t* up =
        reinterpret_cast<const device uint32_t*>(w_row + ulong(k0) * 3ULL / 4ULL);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t a0w = up[h * 3 + 0], a1w = up[h * 3 + 1], a2w = up[h * 3 + 2];
      const uint32_t tv[4] = {
          a0w, (a0w >> 24u) | (a1w << 8u), (a1w >> 16u) | (a2w << 16u), a2w >> 8u};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t t = tv[i];
        dst[h * 16 + i * 4 + 0] = int8_t(int(t & 0x3Fu) - 32);
        dst[h * 16 + i * 4 + 1] = int8_t(int((t >> 6u) & 0x3Fu) - 32);
        dst[h * 16 + i * 4 + 2] = int8_t(int((t >> 12u) & 0x3Fu) - 32);
        dst[h * 16 + i * 4 + 3] = int8_t(int((t >> 18u) & 0x3Fu) - 32);
      }
    }
  }
}

// 5. 42 TOP/s INT8xINT8->INT32 NAX Prefill (`TM=64, TN=128, BK=64`, 8 SGs, gs in {64, 128, 256})!
template <uint BITS>
inline void qgemm_a8_nax_l64_impl(
    device int8_t* x_i8, const device float* x_sc, const device float* x_sum,
    const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    device ushort* y, constant QgemmParams& p, uint2 tgp, uint tid,
    threadgroup int8_t* wb0, threadgroup int8_t* wb1,
    threadgroup float* x_sc_s, threadgroup float* x_sum_s,
    threadgroup float* w_sc_s, threadgroup float* w_bc_s) {
  constexpr ushort TM = 64, TN = 128, BK = 64, BK_PAD = 72;
  constexpr float Q_CENTER = (BITS == 4u) ? 8.0f : ((BITS == 6u) ? 32.0f : 128.0f);
  uint tile_m = tgp.x, tile_n = tgp.y;
  const uint m_tiles = (p.M + 63u) >> 6u;
  const uint n_tiles = (p.N + 127u) >> 7u;
  if (m_tiles >= 4u && n_tiles >= 4u) {
    constexpr uint SW = 4u;
    const uint lin = tile_n * m_tiles + tile_m;
    const uint grp = lin / (SW * n_tiles);
    const uint rem = lin - grp * (SW * n_tiles);
    const uint sw_m = min(SW, m_tiles - grp * SW);
    tile_m = grp * SW + (rem % sw_m);
    tile_n = rem / sw_m;
  }
  const uint row0 = tile_m * TM, col0 = tile_n * TN;
  if (row0 >= p.M || col0 >= p.N) return;
  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const uint gs_shift = ctz(p.group_size);
  const uint n_blks = p.K >> 6u;

  const uint r_loc = tid >> 1u;   // 0..127
  const uint c32 = tid & 1u;      // 0..1 (32 weights/thread)
  const uint out_r = col0 + r_loc;
  const bool ok = (out_r < p.N);
  const uint src_r = ok
      ? ((p.prefix_rows == 0u || out_r < p.prefix_rows) ? out_r : (p.tail_start + (out_r - p.prefix_rows)))
      : 0u;
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K) >> gs_shift;
  const device uint8_t* w_row = w + ulong(src_r) * w_row_bytes;
  const device ushort* s_row = scales + ulong(src_r) * n_groups;
  const device ushort* b_row = biases + ulong(src_r) * n_groups;

  auto ta = tensor(x_i8 + ulong(row0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
      wb0, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});
  auto tb1 = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
      wb1, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});

  constexpr auto desc_set = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_set, execution_simdgroups<8>> op_set;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc_i = op_set.template get_destination_cooperative_tensor<decltype(a0), decltype(tb0), int32_t>();
  auto acc_f = op_set.template get_destination_cooperative_tensor<decltype(a0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc_f.get_capacity(); ++i) {
    if (acc_f.is_valid_element(i)) acc_f[i] = 0.0f;
  }

  // Prologue: stage blk=0 into slot 0 (1 barrier/K-step inside loop!).
  if (tid < 64u) {
    const bool mok = (int(tid) < m_rem);
    const ulong bi = ulong(row0 + tid) * ulong(n_blks);
    x_sc_s[tid] = mok ? x_sc[bi] : 0.0f;
    x_sum_s[tid] = mok ? x_sum[bi] : 0.0f;
  }
  if (c32 == 0u) {
    const float sc = ok ? nax_ld16(s_row[0], w_f16) : 0.0f;
    const float bi = ok ? nax_ld16(b_row[0], w_f16) : 0.0f;
    w_sc_s[r_loc] = sc;
    w_bc_s[r_loc] = fma(Q_CENTER, sc, bi);
  }
  nax_unpack32_i8<BITS>(w_row, c32 * 32u, ok, wb0 + r_loc * BK_PAD + c32 * 32u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint cur = 0u;
  for (uint k = 0u, blk = 0u; k < p.K; k += BK, ++blk) {
    const bool has_next = (k + BK < p.K);
    const uint nxt = cur ^ 1u;
    if (has_next) {
      if (tid < 64u) {
        const bool mok = (int(tid) < m_rem);
        const ulong bi = ulong(row0 + tid) * ulong(n_blks) + ulong(blk + 1u);
        x_sc_s[nxt * 64u + tid] = mok ? x_sc[bi] : 0.0f;
        x_sum_s[nxt * 64u + tid] = mok ? x_sum[bi] : 0.0f;
      }
      if (c32 == 0u) {
        const uint g = (k + BK) >> gs_shift;
        const float sc = ok ? nax_ld16(s_row[g], w_f16) : 0.0f;
        const float bi = ok ? nax_ld16(b_row[g], w_f16) : 0.0f;
        w_sc_s[nxt * 128u + r_loc] = sc;
        w_bc_s[nxt * 128u + r_loc] = fma(Q_CENTER, sc, bi);
      }
      nax_unpack32_i8<BITS>(
          w_row, k + BK + c32 * 32u, ok, ((nxt == 0u) ? wb0 : wb1) + r_loc * BK_PAD + c32 * 32u);
    }

    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    if (cur == 0u) op_set.run(sa, tb0, acc_i);
    else           op_set.run(sa, tb1, acc_i);
#pragma unroll
    for (ushort i = 0; i < acc_i.get_capacity(); ++i) {
      if (!acc_i.is_valid_element(i)) continue;
      auto idx = acc_i.get_multidimensional_index(i);
      const uint r = uint(idx[1]);
      const uint c = uint(idx[0]);
      acc_f[i] = fma(
          float(acc_i[i]) * x_sc_s[cur * 64u + r], w_sc_s[cur * 128u + c],
          fma(x_sum_s[cur * 64u + r], w_bc_s[cur * 128u + c], acc_f[i]));
    }
    if (has_next) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cur = nxt;
    }
  }

  const ulong y_stride = ulong((p.y_stride != 0u) ? p.y_stride : p.N);
  const ulong y_col_off = ulong(p.y_col_off);
#pragma unroll
  for (ushort i = 0; i < acc_f.get_capacity(); ++i) {
    if (!acc_f.is_valid_element(i)) continue;
    auto idx = acc_f.get_multidimensional_index(i);
    const uint r = row0 + uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (r < p.M && c < p.N) {
      y[ulong(r) * y_stride + y_col_off + c] = nax_st16(acc_f[i], y_f16);
    }
  }
}

#define OXIL_NAX_TN128_KERNEL(NAME, XT, BITS)                                                   \
kernel void NAME(                                                                               \
    device XT* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                          \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],       \
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]],                      \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  alignas(16) threadgroup XT wb0[128 * 40];                                                     \
  alignas(16) threadgroup XT wb1[128 * 40];                                                     \
  qgemm_nax_l64_tn128_impl<XT, BITS>(x, w, scales, biases, y, p, tgp, tid, wb0, wb1);           \
}

#define OXIL_NAX_TN32_KERNEL(NAME, XT, BITS, TM)                                                \
kernel void NAME(                                                                               \
    device XT* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                          \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],       \
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]],                      \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  alignas(16) threadgroup XT wb0[32 * 72];                                                      \
  alignas(16) threadgroup XT wb1[32 * 72];                                                      \
  qgemm_nax_tn32_impl<XT, BITS, TM>(x, w, scales, biases, y, p, tgp, tid, wb0, wb1);            \
}

#define OXIL_NAX_SWIGLU_KERNEL(NAME, XT, BITS, TM)                                              \
kernel void NAME(                                                                               \
    device XT* x [[buffer(0)]],                                                                 \
    const device uint8_t* wg [[buffer(1)]], const device ushort* sg [[buffer(2)]], const device ushort* bg [[buffer(3)]], \
    const device uint8_t* wu [[buffer(4)]], const device ushort* su [[buffer(5)]], const device ushort* bu [[buffer(6)]], \
    device ushort* y [[buffer(7)]], constant QgemmParams& p [[buffer(8)]],                      \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  alignas(16) threadgroup XT wb_g[32 * 72];                                                     \
  alignas(16) threadgroup XT wb_u[32 * 72];                                                     \
  qgemm_nax_swiglu_impl<XT, BITS, TM>(x, wg, sg, bg, wu, su, bu, y, p, tgp, tid, wb_g, wb_u);   \
}

#define OXIL_NAX_A8_KERNEL(NAME, BITS)                                                          \
kernel void NAME(                                                                               \
    device int8_t* x_i8 [[buffer(0)]], const device float* x_sc [[buffer(1)]],                  \
    const device float* x_sum [[buffer(2)]], const device uint8_t* w [[buffer(3)]],             \
    const device ushort* scales [[buffer(4)]], const device ushort* biases [[buffer(5)]],       \
    device ushort* y [[buffer(6)]], constant QgemmParams& p [[buffer(7)]],                      \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  alignas(16) threadgroup int8_t wb0[128 * 72];                                                 \
  alignas(16) threadgroup int8_t wb1[128 * 72];                                                 \
  threadgroup float x_sc_s[128];                                                                \
  threadgroup float x_sum_s[128];                                                               \
  threadgroup float w_sc_s[256];                                                                \
  threadgroup float w_bc_s[256];                                                                \
  qgemm_a8_nax_l64_impl<BITS>(                                                                  \
      x_i8, x_sc, x_sum, w, scales, biases, y, p, tgp, tid, wb0, wb1,                           \
      x_sc_s, x_sum_s, w_sc_s, w_bc_s);                                                         \
}

OXIL_NAX_TN128_KERNEL(oxil_qgemm_q2_nax_m4_l64_tn128, bfloat, 2u)
OXIL_NAX_TN128_KERNEL(oxil_qgemm_q3_nax_m4_l64_tn128, bfloat, 3u)
OXIL_NAX_TN128_KERNEL(oxil_qgemm_q4_nax_m4_l64_tn128, bfloat, 4u)
OXIL_NAX_TN128_KERNEL(oxil_qgemm_q5_nax_m4_l64_tn128, bfloat, 5u)
OXIL_NAX_TN128_KERNEL(oxil_qgemm_q6_nax_m4_l64_tn128, bfloat, 6u)
OXIL_NAX_TN128_KERNEL(oxil_qgemm_q8_nax_m4_l64_tn128, bfloat, 8u)
OXIL_NAX_TN128_KERNEL(oxil_qgemm_q4_f16_nax_m4_l64_tn128, half, 4u)
OXIL_NAX_TN128_KERNEL(oxil_qgemm_q8_f16_nax_m4_l64_tn128, half, 8u)

OXIL_NAX_TN32_KERNEL(oxil_qgemm_q4_nax_m4_tn32_l8, bfloat, 4u, 8)
OXIL_NAX_TN32_KERNEL(oxil_qgemm_q4_nax_m4_tn32_l16, bfloat, 4u, 16)
OXIL_NAX_TN32_KERNEL(oxil_qgemm_q4_nax_m4_tn32_l64, bfloat, 4u, 64)
OXIL_NAX_TN32_KERNEL(oxil_qgemm_q6_nax_m4_tn32_l8, bfloat, 6u, 8)
OXIL_NAX_TN32_KERNEL(oxil_qgemm_q6_nax_m4_tn32_l16, bfloat, 6u, 16)
OXIL_NAX_TN32_KERNEL(oxil_qgemm_q8_nax_m4_tn32_l8, bfloat, 8u, 8)
OXIL_NAX_TN32_KERNEL(oxil_qgemm_q8_nax_m4_tn32_l16, bfloat, 8u, 16)

OXIL_NAX_SWIGLU_KERNEL(oxil_qgemm_q4_nax_m4_swiglu_l16, bfloat, 4u, 16)
OXIL_NAX_SWIGLU_KERNEL(oxil_qgemm_q4_nax_m4_swiglu_l64, bfloat, 4u, 64)
OXIL_NAX_SWIGLU_KERNEL(oxil_qgemm_q6_nax_m4_swiglu_l16, bfloat, 6u, 16)
OXIL_NAX_SWIGLU_KERNEL(oxil_qgemm_q6_nax_m4_swiglu_l64, bfloat, 6u, 64)
OXIL_NAX_SWIGLU_KERNEL(oxil_qgemm_q8_nax_m4_swiglu_l16, bfloat, 8u, 16)
OXIL_NAX_SWIGLU_KERNEL(oxil_qgemm_q8_nax_m4_swiglu_l64, bfloat, 8u, 64)

OXIL_NAX_A8_KERNEL(oxil_qgemm_q4_a8_nax_m4_l64, 4u)
OXIL_NAX_A8_KERNEL(oxil_qgemm_q6_a8_nax_m4_l64, 6u)
OXIL_NAX_A8_KERNEL(oxil_qgemm_q8_a8_nax_m4_l64, 8u)

#undef OXIL_NAX_TN128_KERNEL
#undef OXIL_NAX_TN32_KERNEL
#undef OXIL_NAX_SWIGLU_KERNEL
#undef OXIL_NAX_A8_KERNEL
)";

}  // namespace oxil::metal
