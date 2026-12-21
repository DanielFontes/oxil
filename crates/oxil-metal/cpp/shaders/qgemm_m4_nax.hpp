#pragma once

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP Neural Accelerators!
// Hardware `matmul2d_descriptor(TM, 64, 64)` covering `TM in {8, 16, 32, 64}` with double-buffered
// 16 KB SRAM (`wb[2][64 * 64]` -> 1 barrier/K-step, 2x TN, 2x TM = 4x NAX throughput on prefill!)
// across 4-bit, 6-bit & 8-bit affine (`gs in {32, 64, 128}`) AND dense `bfloat`/`half`!
inline const char* kQgemmM4NaxSource = R"(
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
  return is_f16 ? as_type<ushort>(half(v)) : as_type<ushort>(bfloat(v));
}

template <typename XT, uint BITS>
inline void nax_dequant16_blk(
    const device uint8_t* w_row, const device ushort* s_row, const device ushort* b_row,
    uint k0, uint gs, bool w_f16, bool ok, threadgroup vec<XT, 4>* dst) {
  if (!ok) {
    const vec<XT, 4> z = vec<XT, 4>(XT(0.0f));
    dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
    return;
  }
  const uint g = k0 / gs;
  const float sc = nax_ld16(s_row[g], w_f16);
  const float bi = nax_ld16(b_row[g], w_f16);
  if constexpr (BITS == 8u) {
    const uint4 wv = reinterpret_cast<const device uint4*>(w_row + ulong(k0))[0];
    dst[0] = vec<XT, 4>(fma(float4(as_type<uchar4>(wv.x)), sc, bi));
    dst[1] = vec<XT, 4>(fma(float4(as_type<uchar4>(wv.y)), sc, bi));
    dst[2] = vec<XT, 4>(fma(float4(as_type<uchar4>(wv.z)), sc, bi));
    dst[3] = vec<XT, 4>(fma(float4(as_type<uchar4>(wv.w)), sc, bi));
  } else if constexpr (BITS == 4u) {
    const uint2 wv = reinterpret_cast<const device uint2*>(w_row + (ulong(k0) >> 1u))[0];
    const uint32_t u0 = wv.x;
    const bfloat2 a04 = as_type<bfloat2>((u0 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 a15 = as_type<bfloat2>(((u0 >> 4u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 a26 = as_type<bfloat2>(((u0 >> 8u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 a37 = as_type<bfloat2>(((u0 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    dst[0] = vec<XT, 4>(fma(float4(a04.x, a15.x, a26.x, a37.x), sc, bi));
    dst[1] = vec<XT, 4>(fma(float4(a04.y, a15.y, a26.y, a37.y), sc, bi));
    const uint32_t u1 = wv.y;
    const bfloat2 b04 = as_type<bfloat2>((u1 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 b15 = as_type<bfloat2>(((u1 >> 4u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 b26 = as_type<bfloat2>(((u1 >> 8u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 b37 = as_type<bfloat2>(((u1 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    dst[2] = vec<XT, 4>(fma(float4(b04.x, b15.x, b26.x, b37.x), sc, bi));
    dst[3] = vec<XT, 4>(fma(float4(b04.y, b15.y, b26.y, b37.y), sc, bi));
  } else {
    const device uint32_t* up =
        reinterpret_cast<const device uint32_t*>(w_row + ulong(k0) * 3ULL / 4ULL);
    const uint32_t a0w = up[0], a1w = up[1], a2w = up[2];
    const uint32_t tv[4] = {
        a0w, (a0w >> 24u) | (a1w << 8u), (a1w >> 16u) | (a2w << 16u), a2w >> 8u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t t = tv[i];
      const float4 qf = float4(
          float(t & 0x3Fu), float((t >> 6u) & 0x3Fu),
          float((t >> 12u) & 0x3Fu), float((t >> 18u) & 0x3Fu));
      dst[i] = vec<XT, 4>(fma(qf, sc, bi));
    }
  }
}

// Double-buffered `TN = 64, BK = 64` hardware NAX for Q4/Q6/Q8 (`16 KB` SRAM -> 1 barrier/K-step!).
template <typename XT, uint BITS, ushort TM>
inline void qgemm_q468_nax_impl(
    device XT* x,
    const device uint8_t* w,
    const device ushort* scales,
    const device ushort* biases,
    device ushort* y,
    constant QgemmParams& p,
    uint2 tgp,
    uint tid,
    threadgroup XT* wb0,
    threadgroup XT* wb1) {
  constexpr ushort TN = 64;
  constexpr ushort BK = 64;
  const uint row0 = tgp.x * TM;
  const uint col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);

  const uint r_loc = tid >> 1u;   // 0..63
  const uint c32 = tid & 1u;      // 0..1 (each thread dequants 32 weights = 2x16)
  const uint out_r = col0 + r_loc;
  const bool ok = (out_r < p.N);
  const uint src_r = ok
      ? ((p.prefix_rows == 0u || out_r < p.prefix_rows) ? out_r : (p.tail_start + (out_r - p.prefix_rows)))
      : 0u;
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K / p.group_size);
  const device uint8_t* w_row = w + ulong(src_r) * w_row_bytes;
  const device ushort* s_row = scales + ulong(src_r) * n_groups;
  const device ushort* b_row = biases + ulong(src_r) * n_groups;
  threadgroup vec<XT, 4>* dst0 = reinterpret_cast<threadgroup vec<XT, 4>*>(wb0 + r_loc * BK + c32 * 32u);
  threadgroup vec<XT, 4>* dst1 = reinterpret_cast<threadgroup vec<XT, 4>*>(wb1 + r_loc * BK + c32 * 32u);

  auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup XT, dextents<int, 2>, tensor_inline>(
      wb0, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK)});
  auto tb1 = tensor<threadgroup XT, dextents<int, 2>, tensor_inline>(
      wb1, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK)});

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  // Prologue: load K=0 into wb0.
  nax_dequant16_blk<XT, BITS>(w_row, s_row, b_row, c32 * 32u + 0u, p.group_size, w_f16, ok, dst0);
  nax_dequant16_blk<XT, BITS>(w_row, s_row, b_row, c32 * 32u + 16u, p.group_size, w_f16, ok, dst0 + 4u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint cur = 0u;
  for (uint k = 0u; k < p.K; k += BK) {
    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    if (cur == 0u) op.run(sa, tb0, acc);
    else           op.run(sa, tb1, acc);
    if (k + BK < p.K) {
      threadgroup vec<XT, 4>* nd = (cur == 0u) ? dst1 : dst0;
      const uint kn = k + BK + c32 * 32u;
      nax_dequant16_blk<XT, BITS>(w_row, s_row, b_row, kn + 0u, p.group_size, w_f16, ok, nd);
      nax_dequant16_blk<XT, BITS>(w_row, s_row, b_row, kn + 16u, p.group_size, w_f16, ok, nd + 4u);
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

template <typename AT, ushort TM>
inline void dense_nax_impl(
    device AT* x,
    device AT* w,
    device ushort* y,
    constant QgemmParams& p,
    uint2 tgp) {
  constexpr ushort TN = 64;
  constexpr ushort BK = 64;
  const uint row0 = tgp.x * TM;
  const uint col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  const bool y_f16 = ((p.flags & 4u) != 0u);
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
  for (uint k = 0u; k < p.K; k += BK) {
    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    auto sb = tb.template slice<BK, dynamic_extent>(int(k), 0);
    op.run(sa, sb, acc);
    threadgroup_barrier(mem_flags::mem_none);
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

#define OXIL_NAX_Q_KERNEL(NAME, XT, BITS, TM)                                                   \
kernel void NAME(                                                                               \
    device XT* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                          \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],       \
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]],                      \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  alignas(16) threadgroup XT wb0[64 * 64];                                                      \
  alignas(16) threadgroup XT wb1[64 * 64];                                                      \
  qgemm_q468_nax_impl<XT, BITS, TM>(x, w, scales, biases, y, p, tgp, tid, wb0, wb1);            \
}

OXIL_NAX_Q_KERNEL(oxil_qgemm_q4_nax_m4, bfloat, 4u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q4_nax_m4_l16, bfloat, 4u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q4_nax_m4_l32, bfloat, 4u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q4_nax_m4_l64, bfloat, 4u, 64)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q4_f16_nax_m4, half, 4u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q4_f16_nax_m4_l16, half, 4u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q4_f16_nax_m4_l32, half, 4u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q4_f16_nax_m4_l64, half, 4u, 64)

OXIL_NAX_Q_KERNEL(oxil_qgemm_q6_nax_m4, bfloat, 6u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q6_nax_m4_l16, bfloat, 6u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q6_nax_m4_l32, bfloat, 6u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q6_nax_m4_l64, bfloat, 6u, 64)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q6_f16_nax_m4, half, 6u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q6_f16_nax_m4_l16, half, 6u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q6_f16_nax_m4_l32, half, 6u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q6_f16_nax_m4_l64, half, 6u, 64)

OXIL_NAX_Q_KERNEL(oxil_qgemm_q8_nax_m4, bfloat, 8u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q8_nax_m4_l16, bfloat, 8u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q8_nax_m4_l32, bfloat, 8u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q8_nax_m4_l64, bfloat, 8u, 64)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q8_f16_nax_m4, half, 8u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q8_f16_nax_m4_l16, half, 8u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q8_f16_nax_m4_l32, half, 8u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q8_f16_nax_m4_l64, half, 8u, 64)

#undef OXIL_NAX_Q_KERNEL

kernel void oxil_dense_bf16_nax_m4(
    device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<bfloat, 16>(x, w, y, p, tgp);
}

kernel void oxil_dense_bf16_nax_m4_l32(
    device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<bfloat, 32>(x, w, y, p, tgp);
}

kernel void oxil_dense_bf16_nax_m4_l64(
    device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<bfloat, 64>(x, w, y, p, tgp);
}

kernel void oxil_dense_f16_nax_m4(
    device half* x [[buffer(0)]], device half* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<half, 16>(x, w, y, p, tgp);
}

kernel void oxil_dense_f16_nax_m4_l32(
    device half* x [[buffer(0)]], device half* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<half, 32>(x, w, y, p, tgp);
}

kernel void oxil_dense_f16_nax_m4_l64(
    device half* x [[buffer(0)]], device half* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<half, 64>(x, w, y, p, tgp);
}
)";

}  // namespace oxil::metal
