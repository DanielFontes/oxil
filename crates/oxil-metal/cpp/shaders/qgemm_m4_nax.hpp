#pragma once

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP Neural Accelerators!
// Hardware `matmul2d_descriptor(TM, 64, 64)` covering `TM in {8, 16, 32, 64}` with double-buffered
// 16 KB SRAM (`wb[2][64 * 64]` -> 1 barrier/K-step, 2x TN, 2x TM = 4x NAX throughput on prefill!),
// 16B `uint4` burst Q4 dequant, single scale/bias load per 32 weights, all `bits in {2,3,4,5,6,8}`,
// fused M5 NAX `lm_head + argmax` (`TM in {8,16}`, zero logits DRAM write!), and dense `bfloat`/`half`.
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
  return is_f16 ? as_type<ushort>(half(metal::clamp(v, -65504.0f, 65504.0f))) : as_type<ushort>(bfloat(v));
}

inline uint nax_map_row(uint r, constant QgemmParams& p) {
  return (p.prefix_rows == 0u || r < p.prefix_rows) ? r : (p.tail_start + (r - p.prefix_rows));
}

template <typename XT>
inline void nax_unpack8_q4(uint32_t u, float sc, float bi, threadgroup vec<XT, 4>* dst) {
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

template <typename XT, uint BITS>
inline void nax_dequant16_blk_q(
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
    nax_unpack8_q4<XT>(wv.x, sc, bi, dst + 0u);
    nax_unpack8_q4<XT>(wv.y, sc, bi, dst + 2u);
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

// Staged register fetch + bank-conflict-free dequant (`uint2` loads -> 100% 8B-aligned safe!).
template <typename XT, uint BITS>
inline void nax_dequant32_blk(
    const device uint8_t* w_row, const device ushort* s_row, const device ushort* b_row,
    uint k0, uint gs, bool w_f16, bool ok, threadgroup vec<XT, 4>* dst) {
  if (!ok) {
    const vec<XT, 4> z = vec<XT, 4>(XT(0.0f));
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = z;
    return;
  }
  const uint g = k0 >> ctz(gs);
  const float sc = nax_ld16(s_row[g], w_f16);
  const float bi = nax_ld16(b_row[g], w_f16);
  if constexpr (BITS == 4u) {
    const device uint2* wp = reinterpret_cast<const device uint2*>(w_row + (ulong(k0) >> 1u));
    const uint4 wv = uint4(wp[0], wp[1]);
    nax_unpack8_q4<XT>(wv.x, sc, bi, dst + 0u);
    nax_unpack8_q4<XT>(wv.y, sc, bi, dst + 2u);
    nax_unpack8_q4<XT>(wv.z, sc, bi, dst + 4u);
    nax_unpack8_q4<XT>(wv.w, sc, bi, dst + 6u);
  } else if constexpr (BITS == 8u) {
    const device uint2* wp = reinterpret_cast<const device uint2*>(w_row + ulong(k0));
    const uint4 w0 = uint4(wp[0], wp[1]), w1 = uint4(wp[2], wp[3]);
    dst[0] = vec<XT, 4>(fma(float4(as_type<uchar4>(w0.x)), sc, bi));
    dst[1] = vec<XT, 4>(fma(float4(as_type<uchar4>(w0.y)), sc, bi));
    dst[2] = vec<XT, 4>(fma(float4(as_type<uchar4>(w0.z)), sc, bi));
    dst[3] = vec<XT, 4>(fma(float4(as_type<uchar4>(w0.w)), sc, bi));
    dst[4] = vec<XT, 4>(fma(float4(as_type<uchar4>(w1.x)), sc, bi));
    dst[5] = vec<XT, 4>(fma(float4(as_type<uchar4>(w1.y)), sc, bi));
    dst[6] = vec<XT, 4>(fma(float4(as_type<uchar4>(w1.z)), sc, bi));
    dst[7] = vec<XT, 4>(fma(float4(as_type<uchar4>(w1.w)), sc, bi));
  } else if constexpr (BITS == 6u) {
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
        const float4 qf = float4(
            float(t & 0x3Fu), float((t >> 6u) & 0x3Fu),
            float((t >> 12u) & 0x3Fu), float((t >> 18u) & 0x3Fu));
        dst[h * 4 + i] = vec<XT, 4>(fma(qf, sc, bi));
      }
    }
  } else if constexpr (BITS == 3u) {
    const device uint32_t* up =
        reinterpret_cast<const device uint32_t*>(w_row + ulong(k0) * 3ULL / 8ULL);
    const uint32_t u0 = up[0], u1 = up[1], u2 = up[2];
    const uint32_t tv[4] = {
        u0, (u0 >> 24u) | (u1 << 8u), (u1 >> 16u) | (u2 << 16u), u2 >> 8u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t t = tv[i];
      dst[i * 2 + 0] = vec<XT, 4>(fma(float4(
          float(t & 7u), float((t >> 3u) & 7u), float((t >> 6u) & 7u), float((t >> 9u) & 7u)), sc, bi));
      dst[i * 2 + 1] = vec<XT, 4>(fma(float4(
          float((t >> 12u) & 7u), float((t >> 15u) & 7u), float((t >> 18u) & 7u), float((t >> 21u) & 7u)), sc, bi));
    }
  } else if constexpr (BITS == 2u) {
    const uint2 wv = reinterpret_cast<const device uint2*>(w_row + (ulong(k0) >> 2u))[0];
    const uint32_t words[2] = {wv.x, wv.y};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t u = words[h];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t t = u >> (i * 8u);
        dst[h * 4 + i] = vec<XT, 4>(fma(float4(
            float(t & 3u), float((t >> 2u) & 3u), float((t >> 4u) & 3u), float((t >> 6u) & 3u)), sc, bi));
      }
    }
  } else {
    // BITS == 5: 32 weights = 20 bytes (4 blocks of 8 weights = 5 bytes each).
    const device uint8_t* p = w_row + ulong(k0) * 5ULL / 8ULL;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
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

// Double-buffered `TN = 64, BK = 64, BK_PAD = 72` hardware NAX (`18.4 KB` SRAM, 0 bank conflicts,
// staged `fetch -> op.run() -> dequant+store` overlap + L2 tile swizzle for TM >= 32!).
template <typename XT, uint BITS, ushort TM, bool SwiGLU = false>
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
  constexpr ushort BK = (TM <= 16) ? 32 : 64;
  constexpr ushort BK_PAD = (TM <= 16) ? 40 : 72;
  constexpr uint C_STEP = (TM <= 16) ? 16u : 32u;
  uint tile_m = tgp.x;
  uint tile_n = tgp.y;
  if constexpr (TM >= 32) {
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
  const uint row0 = tile_m * TM;
  const uint col0 = tile_n * (SwiGLU ? 32u : uint(TN));
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = SwiGLU ? int(TN) : int(min(uint(TN), p.N - col0));
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);

  const uint r_loc = tid >> 1u;   // 0..63
  const uint c_idx = tid & 1u;    // 0..1 (16 weights/thread for TM<=16 -> 3 TGs/core; 32 for TM>=32)
  const uint out_r = col0 + (SwiGLU ? r_loc % 32u : r_loc);
  const bool ok = (out_r < p.N);
  const uint src_r = ok ? nax_map_row(out_r, p) : 0u;
  const uint gs_shift = ctz(p.group_size);
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K) >> gs_shift;
  const device uint8_t* w_row = w + ulong(src_r) * w_row_bytes;
  const device ushort* s_row = scales + ulong(src_r) * n_groups;
  const device ushort* b_row = biases + ulong(src_r) * n_groups;
  threadgroup vec<XT, 4>* dst0 = reinterpret_cast<threadgroup vec<XT, 4>*>(wb0 + r_loc * BK_PAD + c_idx * C_STEP);
  threadgroup vec<XT, 4>* dst1 = reinterpret_cast<threadgroup vec<XT, 4>*>(wb1 + r_loc * BK_PAD + c_idx * C_STEP);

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

  // Prologue: load K=0 into wb0.
  if constexpr (TM <= 16) {
    nax_dequant16_blk_q<XT, BITS>(w_row, s_row, b_row, c_idx * C_STEP, gs_shift, w_f16, ok, dst0);
  } else {
    nax_dequant32_blk<XT, BITS>(w_row, s_row, b_row, c_idx * C_STEP, p.group_size, w_f16, ok, dst0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint cur = 0u;
  for (uint k = 0u; k < p.K; k += BK) {
    const bool has_next = (k + BK < p.K);
    if constexpr (BITS == 4u && TM <= 16) {
      uint2 nw = uint2(0u);
      float nsc = 0.0f, nbi = 0.0f;
      if (has_next && ok) {
        const uint nk0 = k + BK + c_idx * C_STEP;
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
          nax_unpack8_q4<XT>(nw.x, nsc, nbi, nd + 0u);
          nax_unpack8_q4<XT>(nw.y, nsc, nbi, nd + 2u);
        } else {
          const vec<XT, 4> z = vec<XT, 4>(XT(0.0f));
          nd[0] = z; nd[1] = z; nd[2] = z; nd[3] = z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur ^= 1u;
      }
    } else if constexpr (BITS == 4u) {
      // Staged fetch -> op.run() -> dequant+store: DRAM fetch hides under NAX matmul2d!
      uint4 nw = uint4(0u);
      float nsc = 0.0f, nbi = 0.0f;
      if (has_next && ok) {
        const uint nk0 = k + BK + c_idx * C_STEP;
        const device uint2* wp = reinterpret_cast<const device uint2*>(w_row + (ulong(nk0) >> 1u));
        nw = uint4(wp[0], wp[1]);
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
          nax_unpack8_q4<XT>(nw.x, nsc, nbi, nd + 0u);
          nax_unpack8_q4<XT>(nw.y, nsc, nbi, nd + 2u);
          nax_unpack8_q4<XT>(nw.z, nsc, nbi, nd + 4u);
          nax_unpack8_q4<XT>(nw.w, nsc, nbi, nd + 6u);
        } else {
          const vec<XT, 4> z = vec<XT, 4>(XT(0.0f));
#pragma unroll
          for (int i = 0; i < 8; ++i) nd[i] = z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur ^= 1u;
      }
    } else {
      if (has_next) {
        threadgroup vec<XT, 4>* nd = (cur == 0u) ? dst1 : dst0;
        if constexpr (TM <= 16) {
          nax_dequant16_blk_q<XT, BITS>(w_row, s_row, b_row, k + BK + c_idx * C_STEP, gs_shift, w_f16, ok, nd);
        } else {
          nax_dequant32_blk<XT, BITS>(w_row, s_row, b_row, k + BK + c_idx * C_STEP, p.group_size, w_f16, ok, nd);
        }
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

  if constexpr (SwiGLU) {
    threadgroup bfloat* tile = reinterpret_cast<threadgroup bfloat*>(wb0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      auto idx = acc.get_multidimensional_index(i);
      tile[uint(idx[1]) * 64u + uint(idx[0])] = bfloat(acc[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < uint(m_rem) * 32u; e += 128u) {
      const uint r = e / 32u, c = e & 31u;
      const float a = float(tile[r * 64u + c]), b = float(tile[r * 64u + c + 32u]);
      const float z = metal::precise::exp(-abs(a));
      const float sig = a >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
      y[ulong(row0 + r) * p.N + col0 + c] = nax_st16((a * sig) * b, false);
    }
    return;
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

// Fused M5 NAX `lm_head + stage-1 tile argmax` (`TN = 64, BK = 64`, zero logits DRAM write!).
// Accelerates Muse-Glimmer `V=202K` M=16 DFlash2 verify AND Qwen4 `oQ8e` `V=248K` 8-bit lm_head!
template <typename XT, uint BITS, ushort TM>
inline void qgemm_lm_head_argmax_nax_impl(
    device XT* x,
    const device uint8_t* w,
    const device ushort* scales,
    const device ushort* biases,
    device float* tile_vals,
    device uint* tile_ids,
    constant QgemmParams& p,
    uint2 tgp,
    uint sg,
    uint lane,
    threadgroup XT* wb0,
    threadgroup XT* wb1) {
  constexpr ushort TN = 64;
  constexpr ushort BK = 32;
  constexpr ushort BK_PAD = 40;
  const uint row0 = tgp.x * TM;
  const uint col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;

  const uint tid = sg * 32u + lane;
  const int m_rem = int(min(uint(TM), p.M - row0));
  const int n_rem = int(min(uint(TN), p.N - col0));
  const bool w_f16 = ((p.flags & 2u) != 0u);

  const uint r_loc = tid >> 1u;
  const uint c16 = tid & 1u;
  const uint out_r = col0 + r_loc;
  const bool ok = (out_r < p.N);
  const uint src_r = ok ? nax_map_row(out_r, p) : 0u;
  const uint gs_shift = ctz(p.group_size);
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

  nax_dequant16_blk_q<XT, BITS>(w_row, s_row, b_row, c16 * 16u, gs_shift, w_f16, ok, dst0);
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
          nax_unpack8_q4<XT>(nw.x, nsc, nbi, nd + 0u);
          nax_unpack8_q4<XT>(nw.y, nsc, nbi, nd + 2u);
        } else {
          const vec<XT, 4> z = vec<XT, 4>(XT(0.0f));
          nd[0] = z; nd[1] = z; nd[2] = z; nd[3] = z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cur ^= 1u;
      }
    } else {
      if (has_next) {
        threadgroup vec<XT, 4>* nd = (cur == 0u) ? dst1 : dst0;
        nax_dequant16_blk_q<XT, BITS>(w_row, s_row, b_row, k + BK + c16 * 16u, gs_shift, w_f16, ok, nd);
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
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Reuse `wb0` (8 KB) as `float red[TM * 64]` (<= 4 KB for TM <= 16 -> zero extra SRAM!).
  threadgroup float* red = reinterpret_cast<threadgroup float*>(wb0);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    red[uint(idx[1]) * 64u + uint(idx[0])] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_tiles = (p.N + 63u) / 64u;
  for (uint r = sg; r < uint(m_rem); r += 4u) {
    const uint c0 = lane;
    const uint c1 = lane + 32u;
    const bool ok0 = (c0 < uint(n_rem));
    const bool ok1 = (c1 < uint(n_rem));
    float v = ok0 ? red[r * 64u + c0] : -FLT_MAX;
    uint id = ok0 ? nax_map_row(col0 + c0, p) : 0xFFFFFFFFu;
    if (ok1) {
      const float v1 = red[r * 64u + c1];
      const uint id1 = nax_map_row(col0 + c1, p);
      if (v1 > v || (v1 == v && id1 < id)) { v = v1; id = id1; }
    }
    for (ushort d = 16; d >= 1; d >>= 1) {
      const float ov = simd_shuffle_down(v, d);
      const uint oi = simd_shuffle_down(id, d);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0u) {
      tile_vals[size_t(row0 + r) * size_t(n_tiles) + size_t(tgp.y)] = v;
      tile_ids[size_t(row0 + r) * size_t(n_tiles) + size_t(tgp.y)] = id;
    }
  }
}

#define OXIL_NAX_Q_KERNEL(NAME, XT, BITS, TM)                                                   \
kernel void NAME(                                                                               \
    device XT* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                          \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],       \
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]],                      \
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {     \
  constexpr uint WB_SZ = ((TM) <= 16) ? (64u * 40u) : (64u * 72u);                              \
  alignas(16) threadgroup XT wb0[WB_SZ];                                                        \
  alignas(16) threadgroup XT wb1[WB_SZ];                                                        \
  qgemm_q468_nax_impl<XT, BITS, TM>(x, w, scales, biases, y, p, tgp, tid, wb0, wb1);            \
}

#define OXIL_NAX_ARGMAX_KERNEL(NAME, XT, BITS, TM)                                              \
kernel void NAME(                                                                               \
    device XT* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                          \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],       \
    device float* tile_vals [[buffer(4)]], device uint* tile_ids [[buffer(5)]],                 \
    constant QgemmParams& p [[buffer(6)]], uint2 tgp [[threadgroup_position_in_grid]],          \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {      \
  alignas(16) threadgroup XT wb0[64 * 40];                                                      \
  alignas(16) threadgroup XT wb1[64 * 40];                                                      \
  qgemm_lm_head_argmax_nax_impl<XT, BITS, TM>(x, w, scales, biases, tile_vals, tile_ids, p, tgp, sg, lane, wb0, wb1); \
}

OXIL_NAX_Q_KERNEL(oxil_qgemm_q2_nax_m4, bfloat, 2u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q2_nax_m4_l16, bfloat, 2u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q2_nax_m4_l32, bfloat, 2u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q2_nax_m4_l64, bfloat, 2u, 64)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q2_f16_nax_m4, half, 2u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q2_f16_nax_m4_l16, half, 2u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q2_f16_nax_m4_l32, half, 2u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q2_f16_nax_m4_l64, half, 2u, 64)

OXIL_NAX_Q_KERNEL(oxil_qgemm_q3_nax_m4, bfloat, 3u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q3_nax_m4_l16, bfloat, 3u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q3_nax_m4_l32, bfloat, 3u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q3_nax_m4_l64, bfloat, 3u, 64)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q3_f16_nax_m4, half, 3u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q3_f16_nax_m4_l16, half, 3u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q3_f16_nax_m4_l32, half, 3u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q3_f16_nax_m4_l64, half, 3u, 64)

OXIL_NAX_Q_KERNEL(oxil_qgemm_q5_nax_m4, bfloat, 5u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q5_nax_m4_l16, bfloat, 5u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q5_nax_m4_l32, bfloat, 5u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q5_nax_m4_l64, bfloat, 5u, 64)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q5_f16_nax_m4, half, 5u, 8)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q5_f16_nax_m4_l16, half, 5u, 16)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q5_f16_nax_m4_l32, half, 5u, 32)
OXIL_NAX_Q_KERNEL(oxil_qgemm_q5_f16_nax_m4_l64, half, 5u, 64)

OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q2_nax_m4, bfloat, 2u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q2_nax_m4_l16, bfloat, 2u, 16)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q2_f16_nax_m4, half, 2u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q2_f16_nax_m4_l16, half, 2u, 16)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q3_nax_m4, bfloat, 3u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q3_nax_m4_l16, bfloat, 3u, 16)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q3_f16_nax_m4, half, 3u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q3_f16_nax_m4_l16, half, 3u, 16)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q4_nax_m4, bfloat, 4u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q4_nax_m4_l16, bfloat, 4u, 16)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q4_f16_nax_m4, half, 4u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q4_f16_nax_m4_l16, half, 4u, 16)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q5_nax_m4, bfloat, 5u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q5_nax_m4_l16, bfloat, 5u, 16)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q5_f16_nax_m4, half, 5u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q5_f16_nax_m4_l16, half, 5u, 16)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q6_nax_m4, bfloat, 6u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q6_nax_m4_l16, bfloat, 6u, 16)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q6_f16_nax_m4, half, 6u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q6_f16_nax_m4_l16, half, 6u, 16)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q8_nax_m4, bfloat, 8u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q8_nax_m4_l16, bfloat, 8u, 16)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q8_f16_nax_m4, half, 8u, 8)
OXIL_NAX_ARGMAX_KERNEL(oxil_lm_head_argmax_q8_f16_nax_m4_l16, half, 8u, 16)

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
#undef OXIL_NAX_ARGMAX_KERNEL

kernel void oxil_dense_bf16_nax_m4_l8(
    device bfloat* x [[buffer(0)]], device bfloat* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<bfloat, 8>(x, w, y, p, tgp);
}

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

kernel void oxil_dense_f16_nax_m4_l8(
    device half* x [[buffer(0)]], device half* w [[buffer(1)]],
    device ushort* y [[buffer(2)]], constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]]) {
  dense_nax_impl<half, 8>(x, w, y, p, tgp);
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
