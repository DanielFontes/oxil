#pragma once

namespace oxil::metal {

// Tier 2C Fused Metal 4.0 NAX Kernels (`half` SRAM weight tiles + `bfloat x half -> float` NAX):
// 1. Fused `gate + up + SiLU/GELU-tanh` using a SINGLE 2-slot ping-pong buffer (`wb0=gate`,
//    `wb1=up`): zero `mlp_up` DRAM write, 2x `X` reuse, minimal SRAM (`4 KB` occ16, `8 KB` m64_n32).
// 2. Single-dispatch `multi4_occ16` (`TM=16, TN=16, BK=64, NSG=2`, 4 KB SRAM) for uniform Q4 QKVG.
// 3. Fast fused `lm_head + stage-1 tile argmax` (`TM=16/64, TN=32, BK=64, NSG=4`, 8 KB SRAM).
inline const char* kQgemmM4NaxFusedSource = R"(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct QgemmParams {
  uint M, N, K, group_size, bits, prefix_rows, tail_start, flags, y_stride, y_col_off, pad0, pad1;
};

struct QgemmMulti4Params {
  uint M, K, group_size, flags;
  uint N[4];
  uint tile_end[4];
};

inline half naxfu_ld_h(ushort v, bool is_f16) {
  return is_f16 ? as_type<half>(v) : half(as_type<bfloat>(v));
}

inline ushort naxfu_st16(float v, bool is_f16) {
  return is_f16 ? as_type<ushort>(half(metal::clamp(v, -65504.0f, 65504.0f))) : as_type<ushort>(bfloat(v));
}

inline uint naxfu_map_row(uint r, constant QgemmParams& p) {
  return (p.prefix_rows == 0u || r < p.prefix_rows) ? r : (p.tail_start + (r - p.prefix_rows));
}

inline float naxfu_swiglu(float g, float u, bool use_gelu) {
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

template <uint BITS>
inline void naxfu_dequant16_h(
    const device uint8_t* wp, const device ushort* sp, const device ushort* bp,
    uint g, bool w_f16, threadgroup half4* dst) {
  const half sc = naxfu_ld_h(sp[g], w_f16);
  const half bi = naxfu_ld_h(bp[g], w_f16);
  if constexpr (BITS == 4u) {
    const ushort4 pk = reinterpret_cast<const device ushort4*>(wp)[0];
    dst[0] = fma(half4(pk.x & 15u, (pk.x >> 4u) & 15u, (pk.x >> 8u) & 15u, (pk.x >> 12u) & 15u), sc, bi);
    dst[1] = fma(half4(pk.y & 15u, (pk.y >> 4u) & 15u, (pk.y >> 8u) & 15u, (pk.y >> 12u) & 15u), sc, bi);
    dst[2] = fma(half4(pk.z & 15u, (pk.z >> 4u) & 15u, (pk.z >> 8u) & 15u, (pk.z >> 12u) & 15u), sc, bi);
    dst[3] = fma(half4(pk.w & 15u, (pk.w >> 4u) & 15u, (pk.w >> 8u) & 15u, (pk.w >> 12u) & 15u), sc, bi);
  } else if constexpr (BITS == 8u) {
    const device uint2* w2 = reinterpret_cast<const device uint2*>(wp);
    const uint4 w0 = uint4(w2[0], w2[1]);
    dst[0] = fma(half4(as_type<uchar4>(w0.x)), sc, bi);
    dst[1] = fma(half4(as_type<uchar4>(w0.y)), sc, bi);
    dst[2] = fma(half4(as_type<uchar4>(w0.z)), sc, bi);
    dst[3] = fma(half4(as_type<uchar4>(w0.w)), sc, bi);
  } else if constexpr (BITS == 6u) {
    const device uint32_t* up = reinterpret_cast<const device uint32_t*>(wp);
    const uint32_t w0 = up[0], w1 = up[1], w2 = up[2];
    dst[0] = fma(half4(w0 & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u), sc, bi);
    dst[1] = fma(half4((w0 >> 24u) & 63u, ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u), sc, bi);
    dst[2] = fma(half4((w1 >> 16u) & 63u, (w1 >> 22u) & 63u, ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u), sc, bi);
    dst[3] = fma(half4((w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u), sc, bi);
  } else {
    const device ushort* h = reinterpret_cast<const device ushort*>(wp);
    const uint32_t w0 = uint32_t(h[0]) | (uint32_t(h[1]) << 16u);
    const uint32_t w1 = uint32_t(h[2]) | (uint32_t(h[3]) << 16u);
    const uint32_t w2 = uint32_t(h[4]);
    dst[0] = fma(half4(w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u), sc, bi);
    dst[1] = fma(half4((w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u), sc, bi);
    dst[2] = fma(half4((w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u), sc, bi);
    dst[3] = fma(half4(((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u), sc, bi);
  }
}

// 1. Fused ping-pong `gate + up + SwiGLU/GELU-tanh` sharing ONE 2-slot SRAM pair (`wb0` / `wb1`):
//    `op(sa, wb0, acc_g)` overlaps with loading `up[k]` into `wb1`,
//    `op(sa, wb1, acc_u)` overlaps with loading `gate[k+64]` into `wb0`!
template <typename XT, uint BITS, ushort TM, ushort TN, int NSG>
inline void qgemm_nax_swiglu_fast_impl(
    device XT* x,
    const device uint8_t* wg, const device ushort* sg, const device ushort* bg,
    const device uint8_t* wu, const device ushort* su, const device ushort* bu,
    device ushort* y, constant QgemmParams& p, uint2 tgp, uint tid,
    threadgroup half* wb0, threadgroup half* wb1) {
  constexpr ushort BK = 64;
  constexpr uint W_KSTEP = 64u * BITS / 8u;
  const uint row0 = tgp.x * uint(TM), col0 = tgp.y * uint(TN);
  if (row0 >= p.M || col0 >= p.N) return;
  const int m_rem = int(min(uint(TM), p.M - row0));
  const bool w_f16 = ((p.flags & 2u) != 0u), y_f16 = ((p.flags & 4u) != 0u), use_gelu = ((p.flags & 8u) != 0u);
  const uint gs_shift = ctz(p.group_size);
  const uint r_loc = tid >> 2u, c16 = tid & 3u, k_off_t = c16 * 16u;
  const uint src_r = min(col0 + r_loc, p.N - 1u);
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K) >> gs_shift;
  const ulong w_base_off = ulong(src_r) * w_row_bytes + ulong(k_off_t) * ulong(BITS) / 8ULL;
  const device uint8_t* wg_ptr = wg + w_base_off;
  const device uint8_t* wu_ptr = wu + w_base_off;
  const device ushort* sg_row = sg + ulong(src_r) * n_groups;
  const device ushort* bg_row = bg + ulong(src_r) * n_groups;
  const device ushort* su_row = su + ulong(src_r) * n_groups;
  const device ushort* bu_row = bu + ulong(src_r) * n_groups;
  threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(wb0 + r_loc * BK + k_off_t);
  threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(wb1 + r_loc * BK + k_off_t);

  device XT* x_base = x + ulong(row0) * p.K;
  auto ta0 = tensor<device XT, dextents<int, 2>, tensor_inline>(
      x_base, dextents<int, 2>{int(BK), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup half, extents<int, BK, TN>, tensor_inline>(wb0, extents<int, BK, TN>());
  auto tb1 = tensor<threadgroup half, extents<int, BK, TN>, tensor_inline>(wb1, extents<int, BK, TN>());

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto acc_g = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb0), float>();
  auto acc_u = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb1), float>();
#pragma unroll
  for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
    if (acc_g.is_valid_element(i)) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }
  }

  // Prologue: load gate[k=0] into wb0.
  naxfu_dequant16_h<BITS>(wg_ptr, sg_row, bg_row, k_off_t >> gs_shift, w_f16, dst0);
  wg_ptr += W_KSTEP;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint k = 0u; k < p.K; k += BK) {
    auto sa = tensor<device XT, dextents<int, 2>, tensor_inline>(
        x_base + k, dextents<int, 2>{int(BK), m_rem}, array<int, 2>{1, int(p.K)});
    op.run(sa, tb0, acc_g);
    naxfu_dequant16_h<BITS>(wu_ptr, su_row, bu_row, (k + k_off_t) >> gs_shift, w_f16, dst1);
    wu_ptr += W_KSTEP;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op.run(sa, tb1, acc_u);
    if (k + BK < p.K) {
      naxfu_dequant16_h<BITS>(wg_ptr, sg_row, bg_row, (k + BK + k_off_t) >> gs_shift, w_f16, dst0);
      wg_ptr += W_KSTEP;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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
      y[ulong(r) * y_stride + y_col_off + c] = naxfu_st16(naxfu_swiglu(acc_g[i], acc_u[i], use_gelu), y_f16);
    }
  }
}

// 2. Single-dispatch 4 KB SRAM `multi4_occ16` (`TM=16, TN=16, BK=64, NSG=2`) for uniform Q4 QKVG!
kernel void oxil_qgemm_q4_multi4_occ16(
    device bfloat* x [[buffer(0)]],
    const device uint8_t* w0 [[buffer(1)]], const device ushort* s0 [[buffer(2)]], const device ushort* b0 [[buffer(3)]],
    const device uint8_t* w1 [[buffer(4)]], const device ushort* s1 [[buffer(5)]], const device ushort* b1 [[buffer(6)]],
    const device uint8_t* w2 [[buffer(7)]], const device ushort* s2 [[buffer(8)]], const device ushort* b2 [[buffer(9)]],
    const device uint8_t* w3 [[buffer(10)]], const device ushort* s3 [[buffer(11)]], const device ushort* b3 [[buffer(12)]],
    device ushort* y0 [[buffer(13)]], device ushort* y1 [[buffer(14)]],
    device ushort* y2 [[buffer(15)]], device ushort* y3 [[buffer(16)]],
    constant QgemmMulti4Params& p [[buffer(17)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  uint id, local_tile;
  if (tgp.y < p.tile_end[0])      { id = 0u; local_tile = tgp.y; }
  else if (tgp.y < p.tile_end[1]) { id = 1u; local_tile = tgp.y - p.tile_end[0]; }
  else if (tgp.y < p.tile_end[2]) { id = 2u; local_tile = tgp.y - p.tile_end[1]; }
  else if (tgp.y < p.tile_end[3]) { id = 3u; local_tile = tgp.y - p.tile_end[2]; }
  else return;
  const uint cur_N = p.N[id];
  const uint row0 = tgp.x * 16u, col0 = local_tile * 16u;
  if (row0 >= p.M || col0 >= cur_N) return;
  const device uint8_t* w = (id == 0u) ? w0 : ((id == 1u) ? w1 : ((id == 2u) ? w2 : w3));
  const device ushort* s  = (id == 0u) ? s0 : ((id == 1u) ? s1 : ((id == 2u) ? s2 : s3));
  const device ushort* b  = (id == 0u) ? b0 : ((id == 1u) ? b1 : ((id == 2u) ? b2 : b3));
  device ushort* y        = (id == 0u) ? y0 : ((id == 1u) ? y1 : ((id == 2u) ? y2 : y3));

  alignas(16) threadgroup half wb0[16 * 64];
  alignas(16) threadgroup half wb1[16 * 64];
  const int m_rem = int(min(16u, p.M - row0));
  const bool w_f16 = ((p.flags & 2u) != 0u), y_f16 = ((p.flags & 4u) != 0u);
  const uint gs_shift = ctz(p.group_size);
  const uint r_loc = tid >> 2u, c16 = tid & 3u, k_off_t = c16 * 16u;
  const uint src_r = min(col0 + r_loc, cur_N - 1u);
  const device uint8_t* w_ptr = w + ulong(src_r) * (ulong(p.K) >> 1u) + (ulong(k_off_t) >> 1u);
  const device ushort* s_row = s + ulong(src_r) * (ulong(p.K) >> gs_shift);
  const device ushort* b_row = b + ulong(src_r) * (ulong(p.K) >> gs_shift);
  threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(wb0 + r_loc * 64u + k_off_t);
  threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(wb1 + r_loc * 64u + k_off_t);

  device bfloat* x_base = x + ulong(row0) * p.K;
  auto ta0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
      x_base, dextents<int, 2>{64, m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(wb0, extents<int, 64, 16>());
  auto tb1 = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(wb1, extents<int, 64, 16>());
  constexpr auto desc = matmul2d_descriptor(
      16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<2>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) { if (acc.is_valid_element(i)) acc[i] = 0.0f; }

  naxfu_dequant16_h<4u>(w_ptr, s_row, b_row, k_off_t >> gs_shift, w_f16, dst0);
  w_ptr += 32u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint k = 0u;
  for (; k + 128u <= p.K; k += 128u) {
    auto sa0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        x_base + k, dextents<int, 2>{64, m_rem}, array<int, 2>{1, int(p.K)});
    op.run(sa0, tb0, acc);
    naxfu_dequant16_h<4u>(w_ptr, s_row, b_row, (k + 64u + k_off_t) >> gs_shift, w_f16, dst1);
    w_ptr += 32u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto sa1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        x_base + k + 64u, dextents<int, 2>{64, m_rem}, array<int, 2>{1, int(p.K)});
    op.run(sa1, tb1, acc);
    if (k + 128u < p.K) {
      naxfu_dequant16_h<4u>(w_ptr, s_row, b_row, (k + 128u + k_off_t) >> gs_shift, w_f16, dst0);
      w_ptr += 32u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (k < p.K) {
    auto sa0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        x_base + k, dextents<int, 2>{64, m_rem}, array<int, 2>{1, int(p.K)});
    op.run(sa0, tb0, acc);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = row0 + uint(idx[1]), c = col0 + uint(idx[0]);
    if (r < p.M && c < cur_N) y[ulong(r) * ulong(cur_N) + ulong(c)] = naxfu_st16(acc[i], y_f16);
  }
}

// 3. Fast fused `lm_head + stage-1 tile argmax` (`TN=32, BK=64, NSG=4`, 8 KB SRAM, `TM in {16, 64}`).
template <uint BITS, ushort TM>
inline void qgemm_lm_head_argmax_fast_impl(
    device bfloat* x, const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    device float* tile_vals, device uint* tile_ids, constant QgemmParams& p,
    uint2 tgp, uint tid, uint sg, uint lane,
    threadgroup half* wb0, threadgroup half* wb1, threadgroup float* red) {
  constexpr ushort TN = 32, BK = 64;
  constexpr uint W_KSTEP = 64u * BITS / 8u;
  const uint row0 = tgp.x * uint(TM), col0 = tgp.y * uint(TN);
  if (row0 >= p.M || col0 >= p.N) return;
  const int m_rem = int(min(uint(TM), p.M - row0));
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const uint gs_shift = ctz(p.group_size);
  const uint r_loc = tid >> 2u, c16 = tid & 3u, k_off_t = c16 * 16u;
  const uint out_r = min(col0 + r_loc, p.N - 1u);
  const uint src_r = naxfu_map_row(out_r, p);
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K) >> gs_shift;
  const device uint8_t* w_ptr = w + ulong(src_r) * w_row_bytes + ulong(k_off_t) * ulong(BITS) / 8ULL;
  const device ushort* s_row = scales + ulong(src_r) * n_groups;
  const device ushort* b_row = biases + ulong(src_r) * n_groups;
  threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(wb0 + r_loc * BK + k_off_t);
  threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(wb1 + r_loc * BK + k_off_t);

  device bfloat* x_base = x + ulong(row0) * p.K;
  auto ta0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
      x_base, dextents<int, 2>{int(BK), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup half, extents<int, BK, TN>, tensor_inline>(wb0, extents<int, BK, TN>());
  auto tb1 = tensor<threadgroup half, extents<int, BK, TN>, tensor_inline>(wb1, extents<int, BK, TN>());
  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) { if (acc.is_valid_element(i)) acc[i] = 0.0f; }

  naxfu_dequant16_h<BITS>(w_ptr, s_row, b_row, k_off_t >> gs_shift, w_f16, dst0);
  w_ptr += W_KSTEP;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint k = 0u;
  for (; k + 128u <= p.K; k += 128u) {
    auto sa0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        x_base + k, dextents<int, 2>{int(BK), m_rem}, array<int, 2>{1, int(p.K)});
    op.run(sa0, tb0, acc);
    naxfu_dequant16_h<BITS>(w_ptr, s_row, b_row, (k + 64u + k_off_t) >> gs_shift, w_f16, dst1);
    w_ptr += W_KSTEP;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto sa1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        x_base + k + 64u, dextents<int, 2>{int(BK), m_rem}, array<int, 2>{1, int(p.K)});
    op.run(sa1, tb1, acc);
    if (k + 128u < p.K) {
      naxfu_dequant16_h<BITS>(w_ptr, s_row, b_row, (k + 128u + k_off_t) >> gs_shift, w_f16, dst0);
      w_ptr += W_KSTEP;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (k < p.K) {
    auto sa0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        x_base + k, dextents<int, 2>{int(BK), m_rem}, array<int, 2>{1, int(p.K)});
    op.run(sa0, tb0, acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    red[uint(idx[1]) * TN + uint(idx[0])] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_tiles = (p.N + TN - 1u) / TN;
  for (uint r = sg; r < uint(m_rem); r += 4u) {
    const uint c = col0 + lane;
    float v = (c < p.N) ? red[r * TN + lane] : -FLT_MAX;
    uint id = (c < p.N) ? naxfu_map_row(c, p) : 0xFFFFFFFFu;
    for (ushort d = 16; d >= 1; d >>= 1) {
      const float ov = simd_shuffle_down(v, d);
      const uint oi = simd_shuffle_down(id, d);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0u) {
      const size_t at = size_t(row0 + r) * size_t(n_tiles) + size_t(tgp.y);
      tile_vals[at] = v;
      tile_ids[at] = id;
    }
  }
}

#define OXIL_NAXFU_SWIGLU(NAME, BITS, TM, TN, NSG)                                              \
kernel void NAME(                                                                               \
    device bfloat* x [[buffer(0)]],                                                             \
    const device uint8_t* wg [[buffer(1)]], const device ushort* sg [[buffer(2)]], const device ushort* bg [[buffer(3)]], \
    const device uint8_t* wu [[buffer(4)]], const device ushort* su [[buffer(5)]], const device ushort* bu [[buffer(6)]], \
    device ushort* y [[buffer(7)]], constant QgemmParams& p [[buffer(8)]],                      \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  alignas(16) threadgroup half wb0[(TN) * 64];                                                  \
  alignas(16) threadgroup half wb1[(TN) * 64];                                                  \
  qgemm_nax_swiglu_fast_impl<bfloat, BITS, TM, TN, NSG>(x, wg, sg, bg, wu, su, bu, y, p, tgp, tid, wb0, wb1); \
}

#define OXIL_NAXFU_ARGMAX(NAME, BITS, TM)                                                       \
kernel void NAME(                                                                               \
    device bfloat* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                      \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],       \
    device float* tile_vals [[buffer(4)]], device uint* tile_ids [[buffer(5)]],                 \
    constant QgemmParams& p [[buffer(6)]],                                                      \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],       \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {      \
  alignas(16) threadgroup half wb0[32 * 64];                                                    \
  alignas(16) threadgroup half wb1[32 * 64];                                                    \
  threadgroup float red[(TM) * 32];                                                             \
  qgemm_lm_head_argmax_fast_impl<BITS, TM>(x, w, scales, biases, tile_vals, tile_ids, p, tgp, tid, sg, lane, wb0, wb1, red); \
}

OXIL_NAXFU_SWIGLU(oxil_qgemm_q4_nax_swiglu_occ16, 4u, 16, 16, 2)
OXIL_NAXFU_SWIGLU(oxil_qgemm_q5_nax_swiglu_occ16, 5u, 16, 16, 2)
OXIL_NAXFU_SWIGLU(oxil_qgemm_q6_nax_swiglu_occ16, 6u, 16, 16, 2)
OXIL_NAXFU_SWIGLU(oxil_qgemm_q8_nax_swiglu_occ16, 8u, 16, 16, 2)
OXIL_NAXFU_SWIGLU(oxil_qgemm_q4_nax_swiglu_m64_n32, 4u, 64, 32, 4)
OXIL_NAXFU_SWIGLU(oxil_qgemm_q5_nax_swiglu_m64_n32, 5u, 64, 32, 4)
OXIL_NAXFU_SWIGLU(oxil_qgemm_q6_nax_swiglu_m64_n32, 6u, 64, 32, 4)
OXIL_NAXFU_SWIGLU(oxil_qgemm_q8_nax_swiglu_m64_n32, 8u, 64, 32, 4)

OXIL_NAXFU_ARGMAX(oxil_lm_head_argmax_q4_nax_fast_m16, 4u, 16)
OXIL_NAXFU_ARGMAX(oxil_lm_head_argmax_q5_nax_fast_m16, 5u, 16)
OXIL_NAXFU_ARGMAX(oxil_lm_head_argmax_q6_nax_fast_m16, 6u, 16)
OXIL_NAXFU_ARGMAX(oxil_lm_head_argmax_q8_nax_fast_m16, 8u, 16)
OXIL_NAXFU_ARGMAX(oxil_lm_head_argmax_q4_nax_fast_m64, 4u, 64)
OXIL_NAXFU_ARGMAX(oxil_lm_head_argmax_q5_nax_fast_m64, 5u, 64)
OXIL_NAXFU_ARGMAX(oxil_lm_head_argmax_q6_nax_fast_m64, 6u, 64)
OXIL_NAXFU_ARGMAX(oxil_lm_head_argmax_q8_nax_fast_m64, 8u, 64)

#undef OXIL_NAXFU_SWIGLU
#undef OXIL_NAXFU_ARGMAX
)";

}  // namespace oxil::metal
