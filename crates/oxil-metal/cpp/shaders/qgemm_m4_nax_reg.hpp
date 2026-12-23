#pragma once

#include "nax_reg_common.hpp"

#include <string>

namespace oxil::metal {

// Tier 2B (Apple10/11 M5/M6): Register-Direct `execution_simdgroup` NAX QGEMM!
// - 0 B weight SRAM, 0 B activation SRAM, 0 K-loop barriers (`S = 8` SGs interleaved K, `TN = 32`,
//   `BK = 32` / `64` A8): A streams directly via `metal::tensor` slice while B decodes directly into
//   `ct_b` registers via `MatmulLaneQuads` (valid for ALL `TM in {8,16,32}` and A8 `BK = 64` on
//   macOS 27.3.1!).
// - Cross-TG Split-K via `device coherent(device) float* partials` + self-resetting `atomic_uint*`.
// - Covers Affine QGEMM (`BITS in {2,3,4,5,6,8}`, `BF16/F16`, `TM in {8,16,32}`, `prefix_rows/tail_start`,
//   `y_stride/y_col_off`), INT8 A8 NAX (`Q4/Q6/Q8`, `TM in {16,32}`), and Mistral 5 Linear
//   (`BF16/FP8/Q8/Q4` + `clamped_relu2`/`out_f32` + Split-K).
inline constexpr const char* kQgemmM4NaxRegBody = R"(
struct QgemmParams {
  uint M, N, K, group_size, bits, prefix_rows, tail_start, flags, y_stride, y_col_off, splits, pad1;
};

struct M5LinearRegParams {
  uint T, N, K, apply_relu2, out_f32, scale_is_f32;
  float clamp_scale, inv_clamp_scale;
  uint splits, pad0, pad1, pad2;
};

inline uint nax_reg_map_row(uint r, constant QgemmParams& p) {
  return (p.prefix_rows == 0u || r < p.prefix_rows) ? r : (p.tail_start + (r - p.prefix_rows));
}

inline float nax_reg_m5_relu2(float x, float cs, float inv_cs) {
  const float c = float(bfloat(cs * metal::precise::tanh(x * inv_cs)));
  const float r = (c > 0.0f) ? c : 0.0f;
  return r * r;
}

// 8-SG tree reduction of `TM x 32` FP32 cooperative accumulator into `red[0 .. TM*32 - 1]`.
template <uint TM, typename AccT>
inline void nax_reg_reduce_8sg(thread AccT& acc, MatmulLaneQuads lq, uint sg, threadgroup float* red) {
  constexpr uint TE = TM * 32u, CAP = (TM / 8u) * 8u;
#pragma unroll
  for (uint step = 4u; step >= 1u; step >>= 1u) {
    if (sg >= step && sg < step * 2u) {
      threadgroup float* dst = red + (sg - step) * TE;
#pragma unroll
      for (uint e = 0u; e < CAP; ++e) {
        if (acc.is_valid_element(ushort(e))) { const uint2 mn = lq.offset(e, 2u); dst[mn.y * 32u + mn.x] = acc[ushort(e)]; }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < step) {
      const threadgroup float* src = red + sg * TE;
#pragma unroll
      for (uint e = 0u; e < CAP; ++e) {
        if (acc.is_valid_element(ushort(e))) { const uint2 mn = lq.offset(e, 2u); acc[ushort(e)] += src[mn.y * 32u + mn.x]; }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0u) {
#pragma unroll
    for (uint e = 0u; e < CAP; ++e) {
      if (acc.is_valid_element(ushort(e))) { const uint2 mn = lq.offset(e, 2u); red[mn.y * 32u + mn.x] = acc[ushort(e)]; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 8-SG tree reduction for flat FP32 register array `acc[CAP]` (used by INT8 A8 path).
template <uint TM>
inline void nax_reg_reduce_8sg_arr(thread float* acc, MatmulLaneQuads lq, uint sg, threadgroup float* red) {
  constexpr uint TE = TM * 32u, CAP = (TM / 8u) * 8u;
#pragma unroll
  for (uint step = 4u; step >= 1u; step >>= 1u) {
    if (sg >= step && sg < step * 2u) {
      threadgroup float* dst = red + (sg - step) * TE;
#pragma unroll
      for (uint e = 0u; e < CAP; ++e) { const uint2 mn = lq.offset(e, 2u); dst[mn.y * 32u + mn.x] = acc[e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < step) {
      const threadgroup float* src = red + sg * TE;
#pragma unroll
      for (uint e = 0u; e < CAP; ++e) { const uint2 mn = lq.offset(e, 2u); acc[e] += src[mn.y * 32u + mn.x]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg == 0u) {
#pragma unroll
    for (uint e = 0u; e < CAP; ++e) { const uint2 mn = lq.offset(e, 2u); red[mn.y * 32u + mn.x] = acc[e]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Shared QGEMM epilogue (direct write for splits==1; coherent Split-K + self-reset counter for splits>1).
template <uint TM>
inline void nax_reg_qgemm_epilogue(
    const threadgroup float* red, device ushort* y,
    device coherent(device) float* partials, device atomic_uint* counters,
    constant QgemmParams& p, uint row0, uint col0, uint tile_id, uint sp, uint splits,
    uint tid, threadgroup uint& is_last_s) {
  constexpr uint TE = TM * 32u;
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const ulong y_stride = ulong((p.y_stride != 0u) ? p.y_stride : p.N);
  const ulong y_col_off = ulong(p.y_col_off);
  if (splits == 1u) {
    for (uint i = tid; i < TE; i += 256u) {
      const uint r = row0 + (i >> 5u), c = col0 + (i & 31u);
      if (r < p.M && c < p.N) y[ulong(r) * y_stride + y_col_off + ulong(c)] = nax_reg_st16(red[i], y_f16);
    }
    return;
  }
  const ulong tile_base = ulong(tile_id) * ulong(splits) * ulong(TE);
  for (uint i = tid; i < TE; i += 256u) {
    const uint r = row0 + (i >> 5u), c = col0 + (i & 31u);
    if (r < p.M && c < p.N) partials[tile_base + ulong(sp) * ulong(TE) + ulong(i)] = red[i];
  }
  if (!nax_split_arrive_last(counters, tile_id, splits, tid, is_last_s)) return;
  for (uint i = tid; i < TE; i += 256u) {
    const uint r = row0 + (i >> 5u), c = col0 + (i & 31u);
    if (r < p.M && c < p.N) {
      y[ulong(r) * y_stride + y_col_off + ulong(c)] =
          nax_reg_st16(nax_split_sum(partials, tile_base, i, TE, splits), y_f16);
    }
  }
}

// 1. Register-Direct Affine QGEMM (`BITS in {2,3,4,5,6,8}`, `BF16/F16`, `TM in {8,16,32}`, `S=8`).
template <typename XT, uint BITS, uint TM>
inline void qgemm_nax_reg_impl(
    device XT* x, const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    device ushort* y, device coherent(device) float* partials, device atomic_uint* counters,
    constant QgemmParams& p, uint3 tgp, uint sg, uint lane, threadgroup float* red, threadgroup uint& is_last_s) {
  constexpr uint TN = 32u, BK = 32u;
  const uint row0 = tgp.x * TM, col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(TM, p.M - row0));
  const uint splits = (p.splits > 1u) ? p.splits : 1u, sp = tgp.z;
  const uint k_chunks = p.K >> 5u;
  const uint k_beg = ((k_chunks * sp) / splits) << 5u;
  const uint k_end = ((k_chunks * (sp + 1u)) / splits) << 5u;
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const uint gs_shift = ctz(p.group_size);
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL;
  const ulong n_groups = ulong(p.K) >> gs_shift;

  auto ta = tensor(x + ulong(row0) * ulong(p.K), dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto a0 = ta.template slice<int(BK), dynamic_extent>(0, 0);
  const MatmulLaneQuads lq(lane);
  constexpr auto desc = matmul2d_descriptor(
      int(TM), int(TN), int(BK), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_b = op.template get_right_input_cooperative_tensor<XT, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), remove_addrspace_t<decltype(ct_b)>, float>();
#pragma unroll
  for (ushort e = 0; e < acc.get_capacity(); ++e) { if (acc.is_valid_element(e)) acc[e] = 0.0f; }

  uint src_rows[4]; bool row_ok[4];
#pragma unroll
  for (uint rb = 0u; rb < 4u; ++rb) {
    const uint out_n = col0 + lq.y + rb * 8u;
    row_ok[rb] = (out_n < p.N);
    src_rows[rb] = row_ok[rb] ? nax_reg_map_row(out_n, p) : 0u;
  }

  for (uint k = k_beg + sg * BK; k < k_end; k += 8u * BK) {
    const uint g = k >> gs_shift;
#pragma unroll
    for (uint rb = 0u; rb < 4u; ++rb) {
      half4 w0 = half4(0.0h), w1 = half4(0.0h);
      if (row_ok[rb]) {
        const ulong sr = ulong(src_rows[rb]);
        const float sc = nax_reg_ld16(scales[sr * n_groups + ulong(g)], w_f16);
        const float bi = nax_reg_ld16(biases[sr * n_groups + ulong(g)], w_f16);
        const device uint8_t* wp = w + sr * w_row_bytes;
        w0 = nax_reg_decode4_q<BITS>(wp, k + lq.x, sc, bi);
        w1 = nax_reg_decode4_q<BITS>(wp, k + 16u + lq.x, sc, bi);
      }
      nax_ct_st4(ct_b, rb * 8u + 0u, w0);
      nax_ct_st4(ct_b, rb * 8u + 4u, w1);
    }
    auto sa = ta.template slice<int(BK), dynamic_extent>(int(k), 0);
    op.run(sa, ct_b, acc);
  }
  nax_reg_reduce_8sg<TM>(acc, lq, sg, red);
  const uint tile_id = tgp.x * ((p.N + TN - 1u) / TN) + tgp.y;
  nax_reg_qgemm_epilogue<TM>(red, y, partials, counters, p, row0, col0, tile_id, sp, splits, sg * 32u + lane, is_last_s);
}

// 2. Register-Direct INT8 A8 NAX (`BITS in {4, 6, 8}`, `TM in {16, 32}`, `TN=32, BK=64`, `S=8`).
template <uint BITS, uint TM>
inline void qgemm_a8_nax_reg_impl(
    device int8_t* x_i8, const device float* x_sc, const device float* x_sum,
    const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    device ushort* y, device coherent(device) float* partials, device atomic_uint* counters,
    constant QgemmParams& p, uint3 tgp, uint sg, uint lane, threadgroup float* red, threadgroup uint& is_last_s) {
  constexpr uint TN = 32u, BK = 64u, CAP_C = (TM / 8u) * 8u;
  constexpr float Q_CENTER = (BITS == 4u) ? 8.0f : ((BITS == 6u) ? 32.0f : 128.0f);
  const uint row0 = tgp.x * TM, col0 = tgp.y * TN;
  if (row0 >= p.M || col0 >= p.N) return;

  const int m_rem = int(min(TM, p.M - row0));
  const uint splits = (p.splits > 1u) ? p.splits : 1u, sp = tgp.z;
  const uint k_blks = p.K >> 6u;
  const uint b_beg = (k_blks * sp) / splits, b_end = (k_blks * (sp + 1u)) / splits;
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const uint gs_shift = ctz(p.group_size);
  const ulong w_row_bytes = ulong(p.K) * ulong(BITS) / 8ULL, n_groups = ulong(p.K) >> gs_shift;

  auto ta = tensor(x_i8 + ulong(row0) * ulong(p.K), dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto a0 = ta.template slice<int(BK), dynamic_extent>(0, 0);
  const MatmulLaneQuads lq(lane);
  constexpr auto desc = matmul2d_descriptor(
      int(TM), int(TN), int(BK), false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc_i = op.template get_destination_cooperative_tensor<decltype(a0), remove_addrspace_t<decltype(ct_b)>, int32_t>();
  float acc_f[CAP_C];
#pragma unroll
  for (uint e = 0u; e < CAP_C; ++e) acc_f[e] = 0.0f;

  uint src_rows[4], c_rows[8]; bool row_ok[4], c_ok[8];
#pragma unroll
  for (uint rb = 0u; rb < 4u; ++rb) {
    const uint out_n = col0 + lq.y + rb * 8u;
    row_ok[rb] = (out_n < p.N); src_rows[rb] = row_ok[rb] ? nax_reg_map_row(out_n, p) : 0u;
  }
#pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    const uint out_n = col0 + lq.x + (j & 3u) + ((j >> 2u) * 16u);
    c_ok[j] = (out_n < p.N); c_rows[j] = c_ok[j] ? nax_reg_map_row(out_n, p) : 0u;
  }

  for (uint blk = b_beg + sg; blk < b_end; blk += 8u) {
    const uint k = blk << 6u;
#pragma unroll
    for (uint rb = 0u; rb < 4u; ++rb) {
      const device uint8_t* wp = w + ulong(src_rows[rb]) * w_row_bytes;
#pragma unroll
      for (uint cb = 0u; cb < 4u; ++cb) {
        nax_ct_st4(ct_b, rb * 16u + cb * 4u, row_ok[rb] ? nax_reg_decode4_i8<BITS>(wp, k + cb * 16u + lq.x) : char4(0));
      }
    }
    auto sa = ta.template slice<int(BK), dynamic_extent>(int(k), 0);
    op.run(sa, ct_b, acc_i);

    const uint g = k >> gs_shift;
    float wsc[8], wbc[8];
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      if (c_ok[j]) {
        const ulong idx = ulong(c_rows[j]) * n_groups + ulong(g);
        const float sc = nax_reg_ld16(scales[idx], w_f16);
        wsc[j] = sc; wbc[j] = fma(Q_CENTER, sc, nax_reg_ld16(biases[idx], w_f16));
      } else { wsc[j] = 0.0f; wbc[j] = 0.0f; }
    }
#pragma unroll
    for (uint mr = 0u; mr < TM / 8u; ++mr) {
      const uint gr = row0 + lq.y + mr * 8u;
      const float xs = (gr < p.M) ? x_sc[ulong(gr) * ulong(k_blks) + ulong(blk)] : 0.0f;
      const float xm = (gr < p.M) ? x_sum[ulong(gr) * ulong(k_blks) + ulong(blk)] : 0.0f;
#pragma unroll
      for (uint j = 0u; j < 8u; ++j) {
        const uint ei = mr * 8u + j;
        if (acc_i.is_valid_element(ushort(ei))) acc_f[ei] = fma(float(acc_i[ushort(ei)]) * xs, wsc[j], fma(xm, wbc[j], acc_f[ei]));
      }
    }
  }
  nax_reg_reduce_8sg_arr<TM>(acc_f, lq, sg, red);
  const uint tile_id = tgp.x * ((p.N + TN - 1u) / TN) + tgp.y;
  nax_reg_qgemm_epilogue<TM>(red, y, partials, counters, p, row0, col0, tile_id, sp, splits, sg * 32u + lane, is_last_s);
}

// 3. Mistral 5 Linear Register-Direct NAX (`FMT: 0=BF16, 1=FP8, 2=Q8, 3=Q4`, `TM in {8,16,32}`).
template <uint FMT, uint TM>
inline void m5_linear_nax_reg_impl(
    device bfloat* x, const device uint8_t* w, const device uint8_t* s_raw, const device ushort* b_raw,
    device uint8_t* y_raw, device coherent(device) float* partials, device atomic_uint* counters,
    constant M5LinearRegParams& p, uint3 tgp, uint sg, uint lane, threadgroup float* red, threadgroup uint& is_last_s) {
  constexpr uint TN = 32u, BK = 32u, TE = TM * TN;
  using WT = conditional_t<FMT == 0u, bfloat, half>;
  const uint col0 = tgp.x * TN, row0 = tgp.y * TM;
  if (row0 >= p.T || col0 >= p.N) return;

  const int m_rem = int(min(TM, p.T - row0));
  const uint splits = (p.splits > 1u) ? p.splits : 1u, sp = tgp.z;
  const uint k_chunks = p.K >> 5u;
  const uint k_beg = ((k_chunks * sp) / splits) << 5u;
  const uint k_end = ((k_chunks * (sp + 1u)) / splits) << 5u;
  const bool w_f16 = ((p.scale_is_f32 & 2u) != 0u);
  const ulong w_row_bytes = (FMT == 0u) ? (ulong(p.K) * 2ULL) : ((FMT == 3u) ? (ulong(p.K) >> 1u) : ulong(p.K));
  const ulong n_blk32 = ulong(p.K >> 5u), n_grp64 = ulong(p.K >> 6u);
  const device ushort* s16 = reinterpret_cast<const device ushort*>(s_raw);

  auto ta = tensor(x + ulong(row0) * ulong(p.K), dextents<int, 2>{int(p.K), m_rem}, array<int, 2>{1, int(p.K)});
  auto a0 = ta.template slice<int(BK), dynamic_extent>(0, 0);
  const MatmulLaneQuads lq(lane);
  constexpr auto desc = matmul2d_descriptor(
      int(TM), int(TN), int(BK), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, WT, float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), remove_addrspace_t<decltype(ct_b)>, float>();
#pragma unroll
  for (ushort e = 0; e < acc.get_capacity(); ++e) { if (acc.is_valid_element(e)) acc[e] = 0.0f; }

  for (uint k = k_beg + sg * BK; k < k_end; k += 8u * BK) {
#pragma unroll
    for (uint rb = 0u; rb < 4u; ++rb) {
      const uint gn = col0 + lq.y + rb * 8u;
      vec<WT, 4> w0 = vec<WT, 4>(WT(0.0f)), w1 = vec<WT, 4>(WT(0.0f));
      if (gn < p.N) {
        const device uint8_t* wp = w + ulong(gn) * w_row_bytes;
        if constexpr (FMT == 0u) {
          const device bfloat* bp = reinterpret_cast<const device bfloat*>(wp);
          w0 = *reinterpret_cast<const device bfloat4*>(bp + ulong(k + lq.x));
          w1 = *reinterpret_cast<const device bfloat4*>(bp + ulong(k + 16u + lq.x));
        } else if constexpr (FMT == 1u) {
          const float sc = nax_reg_ue8m0(s_raw[ulong(gn) * n_blk32 + ulong(k >> 5u)]);
          w0 = nax_reg_decode4_fp8(wp, k + lq.x, sc);
          w1 = nax_reg_decode4_fp8(wp, k + 16u + lq.x, sc);
        } else {
          constexpr uint B = (FMT == 2u) ? 8u : 4u;
          const ulong gidx = ulong(gn) * n_grp64 + ulong(k >> 6u);
          const float sc = nax_reg_ld16(s16[gidx], w_f16), bi = nax_reg_ld16(b_raw[gidx], w_f16);
          w0 = nax_reg_decode4_q<B>(wp, k + lq.x, sc, bi);
          w1 = nax_reg_decode4_q<B>(wp, k + 16u + lq.x, sc, bi);
        }
      }
      nax_ct_st4(ct_b, rb * 8u + 0u, w0);
      nax_ct_st4(ct_b, rb * 8u + 4u, w1);
    }
    auto sa = ta.template slice<int(BK), dynamic_extent>(int(k), 0);
    op.run(sa, ct_b, acc);
  }

  nax_reg_reduce_8sg<TM>(acc, lq, sg, red);
  const uint tid = sg * 32u + lane;
  auto store_m5 = [&](uint r, uint c, float v) {
    if (p.apply_relu2 != 0u) v = nax_reg_m5_relu2(v, p.clamp_scale, p.inv_clamp_scale);
    if (p.out_f32 != 0u) reinterpret_cast<device float*>(y_raw)[ulong(r) * ulong(p.N) + ulong(c)] = v;
    else reinterpret_cast<device bfloat*>(y_raw)[ulong(r) * ulong(p.N) + ulong(c)] = bfloat(v);
  };
  if (splits == 1u) {
    for (uint i = tid; i < TE; i += 256u) {
      const uint r = row0 + (i >> 5u), c = col0 + (i & 31u);
      if (r < p.T && c < p.N) store_m5(r, c, red[i]);
    }
    return;
  }
  const uint tile_id = tgp.y * ((p.N + TN - 1u) / TN) + tgp.x;
  const ulong tile_base = ulong(tile_id) * ulong(splits) * ulong(TE);
  for (uint i = tid; i < TE; i += 256u) {
    const uint r = row0 + (i >> 5u), c = col0 + (i & 31u);
    if (r < p.T && c < p.N) partials[tile_base + ulong(sp) * ulong(TE) + ulong(i)] = red[i];
  }
  if (!nax_split_arrive_last(counters, tile_id, splits, tid, is_last_s)) return;
  for (uint i = tid; i < TE; i += 256u) {
    const uint r = row0 + (i >> 5u), c = col0 + (i & 31u);
    if (r < p.T && c < p.N) store_m5(r, c, nax_split_sum(partials, tile_base, i, TE, splits));
  }
}

#define OXIL_NAX_REG_Q(NAME, XT, BITS, TM)                                                        \
kernel void NAME(                                                                                 \
    device XT* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                            \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],         \
    device ushort* y [[buffer(4)]], device coherent(device) float* partials [[buffer(5)]],        \
    device atomic_uint* counters [[buffer(6)]], constant QgemmParams& p [[buffer(7)]],            \
    uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],       \
    uint lane [[thread_index_in_simdgroup]]) {                                                    \
  threadgroup float red[4u * (TM) * 32u]; threadgroup uint is_last_s;                             \
  qgemm_nax_reg_impl<XT, BITS, TM>(x, w, scales, biases, y, partials, counters, p, tgp, sg, lane, red, is_last_s); \
}
#define OXIL_NAX_REG_Q_ALL(PFX, XT, B) OXIL_NAX_REG_Q(PFX##_m8,XT,B,8u) OXIL_NAX_REG_Q(PFX##_m16,XT,B,16u) OXIL_NAX_REG_Q(PFX##_m32,XT,B,32u)

OXIL_NAX_REG_Q_ALL(oxil_qgemm_q2_nax_reg, bfloat, 2u)
OXIL_NAX_REG_Q_ALL(oxil_qgemm_q3_nax_reg, bfloat, 3u)
OXIL_NAX_REG_Q_ALL(oxil_qgemm_q4_nax_reg, bfloat, 4u)
OXIL_NAX_REG_Q_ALL(oxil_qgemm_q5_nax_reg, bfloat, 5u)
OXIL_NAX_REG_Q_ALL(oxil_qgemm_q6_nax_reg, bfloat, 6u)
OXIL_NAX_REG_Q_ALL(oxil_qgemm_q8_nax_reg, bfloat, 8u)
OXIL_NAX_REG_Q_ALL(oxil_qgemm_q2_f16_nax_reg, half, 2u)
OXIL_NAX_REG_Q_ALL(oxil_qgemm_q3_f16_nax_reg, half, 3u)
OXIL_NAX_REG_Q_ALL(oxil_qgemm_q4_f16_nax_reg, half, 4u)
OXIL_NAX_REG_Q_ALL(oxil_qgemm_q5_f16_nax_reg, half, 5u)
OXIL_NAX_REG_Q_ALL(oxil_qgemm_q6_f16_nax_reg, half, 6u)
OXIL_NAX_REG_Q_ALL(oxil_qgemm_q8_f16_nax_reg, half, 8u)

#define OXIL_NAX_REG_A8(NAME, BITS, TM)                                                           \
kernel void NAME(                                                                                 \
    device int8_t* x_i8 [[buffer(0)]], const device float* x_sc [[buffer(1)]],                    \
    const device float* x_sum [[buffer(2)]], const device uint8_t* w [[buffer(3)]],               \
    const device ushort* scales [[buffer(4)]], const device ushort* biases [[buffer(5)]],         \
    device ushort* y [[buffer(6)]], device coherent(device) float* partials [[buffer(7)]],        \
    device atomic_uint* counters [[buffer(8)]], constant QgemmParams& p [[buffer(9)]],            \
    uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],       \
    uint lane [[thread_index_in_simdgroup]]) {                                                    \
  threadgroup float red[4u * (TM) * 32u]; threadgroup uint is_last_s;                             \
  qgemm_a8_nax_reg_impl<BITS, TM>(x_i8, x_sc, x_sum, w, scales, biases, y, partials, counters, p, tgp, sg, lane, red, is_last_s); \
}
OXIL_NAX_REG_A8(oxil_qgemm_q4_a8_nax_reg_m16, 4u, 16u) OXIL_NAX_REG_A8(oxil_qgemm_q4_a8_nax_reg_m32, 4u, 32u)
OXIL_NAX_REG_A8(oxil_qgemm_q6_a8_nax_reg_m16, 6u, 16u) OXIL_NAX_REG_A8(oxil_qgemm_q6_a8_nax_reg_m32, 6u, 32u)
OXIL_NAX_REG_A8(oxil_qgemm_q8_a8_nax_reg_m16, 8u, 16u) OXIL_NAX_REG_A8(oxil_qgemm_q8_a8_nax_reg_m32, 8u, 32u)

#define OXIL_NAX_REG_M5(NAME, FMT, TM)                                                            \
kernel void NAME(                                                                                 \
    device bfloat* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],                        \
    const device uint8_t* s_raw [[buffer(2)]], const device ushort* b_raw [[buffer(3)]],          \
    device uint8_t* y_raw [[buffer(4)]], device coherent(device) float* partials [[buffer(5)]],   \
    device atomic_uint* counters [[buffer(6)]], constant M5LinearRegParams& p [[buffer(7)]],      \
    uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],       \
    uint lane [[thread_index_in_simdgroup]]) {                                                    \
  threadgroup float red[4u * (TM) * 32u]; threadgroup uint is_last_s;                             \
  m5_linear_nax_reg_impl<FMT, TM>(x, w, s_raw, b_raw, y_raw, partials, counters, p, tgp, sg, lane, red, is_last_s); \
}
#define OXIL_NAX_REG_M5_ALL(PFX, F) OXIL_NAX_REG_M5(PFX##_m8,F,8u) OXIL_NAX_REG_M5(PFX##_m16,F,16u) OXIL_NAX_REG_M5(PFX##_m32,F,32u)

OXIL_NAX_REG_M5_ALL(oxil_m5_bf16_nax_reg, 0u)
OXIL_NAX_REG_M5_ALL(oxil_m5_fp8_nax_reg,  1u)
OXIL_NAX_REG_M5_ALL(oxil_m5_q8_nax_reg,   2u)
OXIL_NAX_REG_M5_ALL(oxil_m5_q4_nax_reg,   3u)

#undef OXIL_NAX_REG_Q
#undef OXIL_NAX_REG_Q_ALL
#undef OXIL_NAX_REG_A8
#undef OXIL_NAX_REG_M5
#undef OXIL_NAX_REG_M5_ALL
)";

inline std::string build_qgemm_m4_nax_reg_source() {
  return std::string(kNaxRegCommonHeader) + kQgemmM4NaxRegBody;
}

}  // namespace oxil::metal
