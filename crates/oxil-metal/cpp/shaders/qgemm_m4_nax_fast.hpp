#pragma once

namespace oxil::metal {

// Tier 2C (Apple10/Apple11 M5/M6, macOS 26.2+): High-occupancy & high-throughput Metal 4.0 NAX
// affine QGEMM kernels specialized per bit-width (`BITS in {4, 5, 6, 8}`):
// - Native `half4` affine dequant (`2x` FP16 ALU) stored to static-extent `threadgroup bfloat`
//   tiles (`bfloat x bfloat -> float` NAX: bit-consistent with MLX/oxil BF16 parity tests).
// - `occ16`    (`TM=16,  TN=16, BK=64, NSG=2`,  64 thr,  4 KB SRAM): M=5..16 verify/batch.
// - `m32_n32`  (`TM=32,  TN=32, BK=64, NSG=4`, 128 thr,  8 KB SRAM): M=17..32 batch.
// - `m64_n32`  (`TM=64,  TN=32, BK=64, NSG=4`, 128 thr,  8 KB SRAM): M=33..95 (`B=4` DFlash2 M=64).
// - `m128_n64` (`TM=128, TN=64, BK=64, NSG=8`, 256 thr, 16 KB SRAM): M>=96 prefill (~50+ TFLOP/s).
inline const char* kQgemmM4NaxFastSource = R"(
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

inline half naxf_ld_h(ushort v, bool is_f16) {
  return is_f16 ? as_type<half>(v) : half(as_type<bfloat>(v));
}

inline ushort naxf_st16(float v, bool is_f16) {
  return is_f16 ? as_type<ushort>(half(metal::clamp(v, -65504.0f, 65504.0f))) : as_type<ushort>(bfloat(v));
}

inline uint naxf_map_row(uint r, constant QgemmParams& p) {
  return (p.prefix_rows == 0u || r < p.prefix_rows) ? r : (p.tail_start + (r - p.prefix_rows));
}

// Fast native FP16 16-weight affine dequantizer (hoisted `wp` pointer, zero `if (!ok)` branch).
template <typename XT, uint BITS>
inline void naxf_dequant16(
    const device uint8_t* wp, const device ushort* sp, const device ushort* bp,
    uint g, bool w_f16, threadgroup vec<XT, 4>* dst) {
  const half sc = naxf_ld_h(sp[g], w_f16);
  const half bi = naxf_ld_h(bp[g], w_f16);
  if constexpr (BITS == 4u) {
    const ushort4 pk = reinterpret_cast<const device ushort4*>(wp)[0];
    dst[0] = vec<XT, 4>(fma(half4(pk.x & 15u, (pk.x >> 4u) & 15u, (pk.x >> 8u) & 15u, (pk.x >> 12u) & 15u), sc, bi));
    dst[1] = vec<XT, 4>(fma(half4(pk.y & 15u, (pk.y >> 4u) & 15u, (pk.y >> 8u) & 15u, (pk.y >> 12u) & 15u), sc, bi));
    dst[2] = vec<XT, 4>(fma(half4(pk.z & 15u, (pk.z >> 4u) & 15u, (pk.z >> 8u) & 15u, (pk.z >> 12u) & 15u), sc, bi));
    dst[3] = vec<XT, 4>(fma(half4(pk.w & 15u, (pk.w >> 4u) & 15u, (pk.w >> 8u) & 15u, (pk.w >> 12u) & 15u), sc, bi));
  } else if constexpr (BITS == 8u) {
    const device uint2* w2 = reinterpret_cast<const device uint2*>(wp);
    const uint4 w0 = uint4(w2[0], w2[1]);
    dst[0] = vec<XT, 4>(fma(half4(as_type<uchar4>(w0.x)), sc, bi));
    dst[1] = vec<XT, 4>(fma(half4(as_type<uchar4>(w0.y)), sc, bi));
    dst[2] = vec<XT, 4>(fma(half4(as_type<uchar4>(w0.z)), sc, bi));
    dst[3] = vec<XT, 4>(fma(half4(as_type<uchar4>(w0.w)), sc, bi));
  } else if constexpr (BITS == 6u) {
    const device uint32_t* up = reinterpret_cast<const device uint32_t*>(wp);
    const uint32_t w0 = up[0], w1 = up[1], w2 = up[2];
    dst[0] = vec<XT, 4>(fma(half4(w0 & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u), sc, bi));
    dst[1] = vec<XT, 4>(fma(half4((w0 >> 24u) & 63u, ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u), sc, bi));
    dst[2] = vec<XT, 4>(fma(half4((w1 >> 16u) & 63u, (w1 >> 22u) & 63u, ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u), sc, bi));
    dst[3] = vec<XT, 4>(fma(half4((w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u), sc, bi));
  } else {
    // BITS == 5: 16 weights = 10 bytes = 5 x uint16_t (always 2B-aligned since w.offset % 4 == 0).
    const device ushort* h = reinterpret_cast<const device ushort*>(wp);
    const uint32_t w0 = uint32_t(h[0]) | (uint32_t(h[1]) << 16u);
    const uint32_t w1 = uint32_t(h[2]) | (uint32_t(h[3]) << 16u);
    const uint32_t w2 = uint32_t(h[4]);
    dst[0] = vec<XT, 4>(fma(half4(w0 & 31u, (w0 >> 5u) & 31u, (w0 >> 10u) & 31u, (w0 >> 15u) & 31u), sc, bi));
    dst[1] = vec<XT, 4>(fma(half4((w0 >> 20u) & 31u, (w0 >> 25u) & 31u, ((w0 >> 30u) | (w1 << 2u)) & 31u, (w1 >> 3u) & 31u), sc, bi));
    dst[2] = vec<XT, 4>(fma(half4((w1 >> 8u) & 31u, (w1 >> 13u) & 31u, (w1 >> 18u) & 31u, (w1 >> 23u) & 31u), sc, bi));
    dst[3] = vec<XT, 4>(fma(half4(((w1 >> 28u) | (w2 << 4u)) & 31u, (w2 >> 1u) & 31u, (w2 >> 6u) & 31u, (w2 >> 11u) & 31u), sc, bi));
  }
}

template <typename XT, uint BITS, ushort TM, ushort TN, int NSG>
inline void qgemm_nax_fast_impl(
    device XT* x, const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    device ushort* y, constant QgemmParams& p, uint2 tgp, uint tid,
    threadgroup XT* wb0, threadgroup XT* wb1) {
  constexpr ushort BK = 64;
  constexpr uint W_KSTEP = 64u * BITS / 8u;
  uint tile_m = tgp.x;
  uint tile_n = tgp.y;
  if constexpr (TM >= 64) {
    const uint m_tiles = (p.M + uint(TM) - 1u) / uint(TM);
    const uint n_tiles = (p.N + uint(TN) - 1u) / uint(TN);
    if (m_tiles >= 4u && n_tiles >= 4u) {
      constexpr uint SW = 4u;
      const uint lin = tile_n * m_tiles + tile_m;
      const uint grp = lin / (SW * n_tiles);
      const uint rem = lin - grp * (SW * n_tiles);
      const uint sw_m = min(SW, m_tiles - grp * SW);
      tile_m = grp * SW + (rem % sw_m);
      tile_n = rem / sw_m;
    }
  }
  const uint row0 = tile_m * uint(TM);
  const uint col0 = tile_n * uint(TN);
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(uint(TM), p.M - row0));
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const uint gs_shift = ctz(p.group_size);

  const uint r_loc = tid >> 2u;   // 0..TN-1
  const uint c16 = tid & 3u;      // 0..3 (16 weights/thread -> 64 weights/row!)
  const uint k_off_t = c16 * 16u;
  const uint out_r = min(col0 + r_loc, p.N - 1u);
  const uint src_r = naxf_map_row(out_r, p);
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K) >> gs_shift;
  const device uint8_t* w_ptr = w + ulong(src_r) * w_row_bytes + ulong(k_off_t) * ulong(BITS) / 8ULL;
  const device ushort* s_row = scales + ulong(src_r) * n_groups;
  const device ushort* b_row = biases + ulong(src_r) * n_groups;
  threadgroup vec<XT, 4>* dst0 = reinterpret_cast<threadgroup vec<XT, 4>*>(wb0 + r_loc * BK + k_off_t);
  threadgroup vec<XT, 4>* dst1 = reinterpret_cast<threadgroup vec<XT, 4>*>(wb1 + r_loc * BK + k_off_t);

  device XT* x_base = x + ulong(row0) * p.K;
  auto ta0 = tensor<device XT, dextents<int, 2>, tensor_inline>(
      x_base, dextents<int, 2>{int(BK), m_rem}, array<int, 2>{1, int(p.K)});
  auto tb0 = tensor<threadgroup XT, extents<int, BK, TN>, tensor_inline>(wb0, extents<int, BK, TN>());
  auto tb1 = tensor<threadgroup XT, extents<int, BK, TN>, tensor_inline>(wb1, extents<int, BK, TN>());

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  // Prologue: load K=0..63 into wb0.
  naxf_dequant16<XT, BITS>(w_ptr, s_row, b_row, k_off_t >> gs_shift, w_f16, dst0);
  w_ptr += W_KSTEP;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2x unrolled ping-pong K-loop: op.run() first, then dequant next tile!
  uint k = 0u;
  for (; k + 128u <= p.K; k += 128u) {
    auto sa0 = tensor<device XT, dextents<int, 2>, tensor_inline>(
        x_base + k, dextents<int, 2>{int(BK), m_rem}, array<int, 2>{1, int(p.K)});
    op.run(sa0, tb0, acc);
    naxf_dequant16<XT, BITS>(w_ptr, s_row, b_row, (k + 64u + k_off_t) >> gs_shift, w_f16, dst1);
    w_ptr += W_KSTEP;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto sa1 = tensor<device XT, dextents<int, 2>, tensor_inline>(
        x_base + k + 64u, dextents<int, 2>{int(BK), m_rem}, array<int, 2>{1, int(p.K)});
    op.run(sa1, tb1, acc);
    if (k + 128u < p.K) {
      naxf_dequant16<XT, BITS>(w_ptr, s_row, b_row, (k + 128u + k_off_t) >> gs_shift, w_f16, dst0);
      w_ptr += W_KSTEP;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (k < p.K) {
    auto sa0 = tensor<device XT, dextents<int, 2>, tensor_inline>(
        x_base + k, dextents<int, 2>{int(BK), m_rem}, array<int, 2>{1, int(p.K)});
    op.run(sa0, tb0, acc);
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
      y[ulong(r) * y_stride + y_col_off + c] = naxf_st16(acc[i], y_f16);
    }
  }
}

#define OXIL_NAXF_KERNEL(NAME, XT, BITS, TM, TN, NSG)                                           \
kernel void NAME(                                                                               \
    device XT* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                          \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],       \
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]],                      \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  alignas(16) threadgroup XT wb0[(TN) * 64];                                                    \
  alignas(16) threadgroup XT wb1[(TN) * 64];                                                    \
  qgemm_nax_fast_impl<XT, BITS, TM, TN, NSG>(x, w, scales, biases, y, p, tgp, tid, wb0, wb1);   \
}

// High-occupancy 4 KB SRAM (`TM=16, TN=16, BK=64, NSG=2`) for M=5..16 verify/batch.
OXIL_NAXF_KERNEL(oxil_qgemm_q4_nax_occ16, bfloat, 4u, 16, 16, 2)
OXIL_NAXF_KERNEL(oxil_qgemm_q5_nax_occ16, bfloat, 5u, 16, 16, 2)
OXIL_NAXF_KERNEL(oxil_qgemm_q6_nax_occ16, bfloat, 6u, 16, 16, 2)
OXIL_NAXF_KERNEL(oxil_qgemm_q8_nax_occ16, bfloat, 8u, 16, 16, 2)
OXIL_NAXF_KERNEL(oxil_qgemm_q4_f16_nax_occ16, half, 4u, 16, 16, 2)
OXIL_NAXF_KERNEL(oxil_qgemm_q8_f16_nax_occ16, half, 8u, 16, 16, 2)

// Medium-batch 8 KB SRAM (`TM=32/64, TN=32, BK=64, NSG=4`) for M=17..95 (`B=4` DFlash2 M=64).
OXIL_NAXF_KERNEL(oxil_qgemm_q4_nax_m32_n32, bfloat, 4u, 32, 32, 4)
OXIL_NAXF_KERNEL(oxil_qgemm_q5_nax_m32_n32, bfloat, 5u, 32, 32, 4)
OXIL_NAXF_KERNEL(oxil_qgemm_q6_nax_m32_n32, bfloat, 6u, 32, 32, 4)
OXIL_NAXF_KERNEL(oxil_qgemm_q8_nax_m32_n32, bfloat, 8u, 32, 32, 4)
OXIL_NAXF_KERNEL(oxil_qgemm_q4_nax_m64_n32, bfloat, 4u, 64, 32, 4)
OXIL_NAXF_KERNEL(oxil_qgemm_q5_nax_m64_n32, bfloat, 5u, 64, 32, 4)
OXIL_NAXF_KERNEL(oxil_qgemm_q6_nax_m64_n32, bfloat, 6u, 64, 32, 4)
OXIL_NAXF_KERNEL(oxil_qgemm_q8_nax_m64_n32, bfloat, 8u, 64, 32, 4)

// High-throughput prefill 16 KB SRAM (`TM=128, TN=64, BK=64, NSG=8`) for M>=96 (~50+ TFLOP/s).
OXIL_NAXF_KERNEL(oxil_qgemm_q4_nax_m128_n64, bfloat, 4u, 128, 64, 8)
OXIL_NAXF_KERNEL(oxil_qgemm_q5_nax_m128_n64, bfloat, 5u, 128, 64, 8)
OXIL_NAXF_KERNEL(oxil_qgemm_q6_nax_m128_n64, bfloat, 6u, 128, 64, 8)
OXIL_NAXF_KERNEL(oxil_qgemm_q8_nax_m128_n64, bfloat, 8u, 128, 64, 8)
OXIL_NAXF_KERNEL(oxil_qgemm_q4_f16_nax_m128_n64, half, 4u, 128, 64, 8)
OXIL_NAXF_KERNEL(oxil_qgemm_q8_f16_nax_m128_n64, half, 8u, 128, 64, 8)

#undef OXIL_NAXF_KERNEL
)";

}  // namespace oxil::metal
