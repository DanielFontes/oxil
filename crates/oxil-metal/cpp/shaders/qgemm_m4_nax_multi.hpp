#pragma once

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP Neural Accelerator N-partitioned
// single-dispatch for 4 uniform Q4 projections (`Q|AttnGate|K|V`, 18 buffer slots <= 19,
// `BK=32` double-buffered 10 KB SRAM -> 3 TGs/core, explicit `ushort` cooperative_tensor
// indexing for macOS 27.3+ MSL 4.0, normal-range BF16/FP16 unpack safe under MTLMathModeFast!).
inline const char* kQgemmM4NaxMultiSource = R"(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct QgemmMulti4Params {
  uint M;
  uint K;
  uint group_size;
  uint flags;
  uint N[4];
  uint tile_end[4];
};

inline float nax_m4_ld16(ushort v, bool is_f16) {
  return is_f16 ? float(as_type<half>(v)) : float(as_type<bfloat>(v));
}

inline ushort nax_m4_st16(float v, bool is_f16) {
  return is_f16 ? as_type<ushort>(half(v)) : as_type<ushort>(bfloat(v));
}

template <typename XT>
inline void nax_m4_unpack8_q4(uint32_t u, float sc, float bi, threadgroup vec<XT, 4>* dst) {
  if constexpr (is_same_v<XT, half>) {
    const half sh = half(sc);
    const half bh = half(bi);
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

template <typename XT, ushort TM>
inline void qgemm_q4_multi4_nax_impl(
    device XT* x,
    const device uint8_t* w,
    const device ushort* scales,
    const device ushort* biases,
    device ushort* y,
    uint cur_N,
    uint local_tile,
    constant QgemmMulti4Params& p,
    uint m_tile,
    uint tid,
    threadgroup XT* wb0,
    threadgroup XT* wb1) {
  constexpr ushort TN = 64;
  constexpr ushort BK = 32;
  constexpr ushort BK_PAD = 40;
  const uint row0 = m_tile * uint(TM);
  const uint col0 = local_tile * uint(TN);
  if (row0 >= p.M || col0 >= cur_N) return;

  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), cur_N - col0));
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const uint gs_shift = ctz(p.group_size);

  const uint r_loc = tid >> 1u;  // 0..63
  const uint c16 = tid & 1u;     // 0..1 (16 weights/thread -> 10 KB SRAM, 3 TGs/core!)
  const uint out_r = col0 + r_loc;
  const bool ok = (out_r < cur_N);
  const ulong w_row_bytes = ulong(p.K) >> 1u;
  const ulong n_groups = ulong(p.K) >> gs_shift;
  const device uint8_t* w_row = w + ulong(ok ? out_r : 0u) * w_row_bytes;
  const device ushort* s_row = scales + ulong(ok ? out_r : 0u) * n_groups;
  const device ushort* b_row = biases + ulong(ok ? out_r : 0u) * n_groups;
  threadgroup vec<XT, 4>* dst0 =
      reinterpret_cast<threadgroup vec<XT, 4>*>(wb0 + r_loc * BK_PAD + c16 * 16u);
  threadgroup vec<XT, 4>* dst1 =
      reinterpret_cast<threadgroup vec<XT, 4>*>(wb1 + r_loc * BK_PAD + c16 * 16u);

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
    if (acc.is_valid_element(ushort(i))) acc[ushort(i)] = 0.0f;
  }

  // Prologue: load K=0..31 into wb0.
  if (ok) {
    const uint k0 = c16 * 16u;
    const uint2 wv = reinterpret_cast<const device uint2*>(w_row + (ulong(k0) >> 1u))[0];
    const uint g = k0 >> gs_shift;
    const float sc = nax_m4_ld16(s_row[g], w_f16);
    const float bi = nax_m4_ld16(b_row[g], w_f16);
    nax_m4_unpack8_q4<XT>(wv.x, sc, bi, dst0 + 0u);
    nax_m4_unpack8_q4<XT>(wv.y, sc, bi, dst0 + 2u);
  } else {
    const vec<XT, 4> z = vec<XT, 4>(XT(0.0f));
    dst0[0] = z; dst0[1] = z; dst0[2] = z; dst0[3] = z;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint cur = 0u;
  for (uint k = 0u; k < p.K; k += BK) {
    const bool has_next = (k + BK < p.K);
    uint2 nw = uint2(0u);
    float nsc = 0.0f, nbi = 0.0f;
    if (has_next && ok) {
      const uint nk0 = k + BK + c16 * 16u;
      nw = reinterpret_cast<const device uint2*>(w_row + (ulong(nk0) >> 1u))[0];
      const uint ng = nk0 >> gs_shift;
      nsc = nax_m4_ld16(s_row[ng], w_f16);
      nbi = nax_m4_ld16(b_row[ng], w_f16);
    }
    auto sa = ta.template slice<BK, dynamic_extent>(int(k), 0);
    if (cur == 0u) op.run(sa, tb0, acc);
    else           op.run(sa, tb1, acc);
    if (has_next) {
      threadgroup vec<XT, 4>* nd = (cur == 0u) ? dst1 : dst0;
      if (ok) {
        nax_m4_unpack8_q4<XT>(nw.x, nsc, nbi, nd + 0u);
        nax_m4_unpack8_q4<XT>(nw.y, nsc, nbi, nd + 2u);
      } else {
        const vec<XT, 4> z = vec<XT, 4>(XT(0.0f));
        nd[0] = z; nd[1] = z; nd[2] = z; nd[3] = z;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cur ^= 1u;
    }
  }

#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(ushort(i))) continue;
    auto idx = acc.get_multidimensional_index(ushort(i));
    const uint r = row0 + uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (r < p.M && c < cur_N) {
      y[ulong(r) * ulong(cur_N) + ulong(c)] = nax_m4_st16(acc[ushort(i)], y_f16);
    }
  }
}

#define OXIL_NAX_MULTI4_KERNEL(NAME, XT, TM)                                                    \
kernel void NAME(                                                                               \
    device XT* x [[buffer(0)]],                                                                 \
    const device uint8_t* w0 [[buffer(1)]], const device ushort* s0 [[buffer(2)]],              \
    const device ushort* b0 [[buffer(3)]], const device uint8_t* w1 [[buffer(4)]],              \
    const device ushort* s1 [[buffer(5)]], const device ushort* b1 [[buffer(6)]],               \
    const device uint8_t* w2 [[buffer(7)]], const device ushort* s2 [[buffer(8)]],              \
    const device ushort* b2 [[buffer(9)]], const device uint8_t* w3 [[buffer(10)]],             \
    const device ushort* s3 [[buffer(11)]], const device ushort* b3 [[buffer(12)]],             \
    device ushort* y0 [[buffer(13)]], device ushort* y1 [[buffer(14)]],                         \
    device ushort* y2 [[buffer(15)]], device ushort* y3 [[buffer(16)]],                         \
    constant QgemmMulti4Params& p [[buffer(17)]],                                               \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  uint id, local_tile;                                                                          \
  if (tgp.y < p.tile_end[0]) { id = 0u; local_tile = tgp.y; }                                   \
  else if (tgp.y < p.tile_end[1]) { id = 1u; local_tile = tgp.y - p.tile_end[0]; }              \
  else if (tgp.y < p.tile_end[2]) { id = 2u; local_tile = tgp.y - p.tile_end[1]; }              \
  else if (tgp.y < p.tile_end[3]) { id = 3u; local_tile = tgp.y - p.tile_end[2]; }              \
  else return;                                                                                  \
  const device uint8_t* w = (id == 0u) ? w0 : ((id == 1u) ? w1 : ((id == 2u) ? w2 : w3));       \
  const device ushort* s = (id == 0u) ? s0 : ((id == 1u) ? s1 : ((id == 2u) ? s2 : s3));        \
  const device ushort* b = (id == 0u) ? b0 : ((id == 1u) ? b1 : ((id == 2u) ? b2 : b3));        \
  device ushort* y = (id == 0u) ? y0 : ((id == 1u) ? y1 : ((id == 2u) ? y2 : y3));              \
  alignas(16) threadgroup XT wb0[64 * 40];                                                      \
  alignas(16) threadgroup XT wb1[64 * 40];                                                      \
  qgemm_q4_multi4_nax_impl<XT, TM>(x, w, s, b, y, p.N[id], local_tile, p, tgp.x, tid, wb0, wb1);\
}

OXIL_NAX_MULTI4_KERNEL(oxil_qgemm_q4_multi4_nax_m4_l8, bfloat, 8)
OXIL_NAX_MULTI4_KERNEL(oxil_qgemm_q4_multi4_nax_m4_l16, bfloat, 16)
OXIL_NAX_MULTI4_KERNEL(oxil_qgemm_q4_multi4_f16_nax_m4_l8, half, 8)
OXIL_NAX_MULTI4_KERNEL(oxil_qgemm_q4_multi4_f16_nax_m4_l16, half, 16)
#undef OXIL_NAX_MULTI4_KERNEL
)";

}  // namespace oxil::metal
