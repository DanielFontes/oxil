#pragma once

#include <string>

namespace oxil::metal {

// 64-wide tiles on 4 simdgroups: 8 simdgroups and 1-2 simdgroups both measured slower.
inline constexpr unsigned kDirectSimdgroups = 4u;

// Direct packed-weight NAX QGEMM (Apple10+, Metal 4.0 MPP `matmul2d`):
//
//   y = sum_g  s_g * (A_g . Wq_g^T)  +  b_g * sum(A_g)
//
// `Wq` is read straight from the packed `uint4b_format` / `uint8_t` weight buffer (no dequantized
// copy), activations stay exact BF16/F16, accumulation is FP32 in two `cooperative_tensor`s
// (running total + one group; a third one spills and is slower). Per-group scales, biases and row
// sums come either straight from device memory (short rows, narrow `K`) or through two
// threadgroup slots filled one group ahead (`TG_SLOTS`; long rows, wide `K`, in-kernel sums).
// Output tiles never overlap in what they WRITE: the last column
// tile is shifted back to end on `seg_n` but stores only its own columns, and a partial row tile
// uses a dynamic extent (`DYN_M`), so no activation row `>= M` is ever read.
//
// Compile-time configuration (prepended as `#define`s): `GS`, `TM`, `TN`, `NSG`, `XT`, `WS`,
// `WT`, `WBITS`, `SUMS_IN_KERNEL`, `ARGMAX`, `DYN_M`, `TG_SLOTS`.
inline constexpr const char* kQgemmM4DirectBody = R"(
struct DirectParams {
  uint M;
  uint K;
  uint seg_n;       // output columns in this segment (>= TN)
  uint w_row0;      // first weight row of the segment
  uint out_col0;    // first output column of the segment
  uint y_stride;
  uint flags;       // bit 0 = y_f16
  uint tile_base;   // argmax: first tile slot of the segment
  uint n_tiles;     // argmax: tile slots per row
};

// Contiguous 4-wide reads: one vector per lane covers `GS <= 128` activations.
inline float row_sum(const device XT* row, uint lane) {
  float acc = 0.0f;
  if (lane * 4u < GS) {
    const float4 v = float4(*reinterpret_cast<const device vec<XT, 4>*>(row + lane * 4u));
    acc = (v.x + v.y) + (v.z + v.w);
  }
  return simd_sum(acc);
}

#if TG_SLOTS
struct GroupTg {
  float2 sb[TN];
  float xs[TM];
};

// Stages group `g`'s scales, biases and row sums. The caller orders it with a later barrier.
inline void load_group(
    threadgroup GroupTg& tg, const device WS* sp, const device WS* bp, const device float* xs,
    const device XT* x_tile, uint ng, uint k, uint row0, uint m_rem, uint g,
    uint tid, uint sg, uint lane) {
  if (tid < TN) {
    const ulong at = ulong(tid) * ng + g;
    tg.sb[tid] = float2(float(sp[at]), float(bp[at]));
  }
#if SUMS_IN_KERNEL
  for (uint r = sg; r < TM; r += NSG) {
    const float v = (r < m_rem) ? row_sum(x_tile + ulong(r) * k + g * GS, lane) : 0.0f;
    if (lane == 0u) tg.xs[r] = v;
  }
#else
  if (tid < TM) {
    tg.xs[tid] = (tid < m_rem) ? xs[ulong(row0 + tid) * ng + g] : 0.0f;
  }
#endif
}
#endif

// Element loops over cooperative tensors MUST be fully unrolled: a dynamic index forces the
// tensor out of registers. No `is_valid_element` branch in the fold either (> 2x slower on M5);
// the clamps keep an invalid slot's operand reads in bounds.
#define FOLD_TG(TG)                                                            \
  _Pragma("unroll")                                                            \
  for (ushort i = 0; i < tot.get_capacity(); ++i) {                            \
    const auto idx = tot.get_multidimensional_index(i);                        \
    const float2 v = (TG).sb[min(uint(idx[0]), TN - 1u)];                      \
    const float rs = (TG).xs[min(uint(idx[1]), TM - 1u)];                      \
    tot[i] = fma(v.x, acc[i], fma(v.y, rs, tot[i]));                           \
  }

// Scales, biases and row sums read straight from device memory: no threadgroup state.
#define FOLD_DEV(G)                                                            \
  _Pragma("unroll")                                                            \
  for (ushort i = 0; i < tot.get_capacity(); ++i) {                            \
    const auto idx = tot.get_multidimensional_index(i);                        \
    const uint at = min(uint(idx[0]), TN - 1u) * ng + (G);                     \
    const uint r = min(uint(idx[1]), m_last);                                  \
    const float rs = xs_tile[r * ng + (G)];                                    \
    tot[i] = fma(float(sp[at]), acc[i], fma(float(bp[at]), rs, tot[i]));       \
  }

#if DYN_M
#define A_SLICE(G) ta.template slice<GS, dynamic_extent>(int((G) * GS), 0)
#else
#define A_SLICE(G) ta.template slice<GS, TM>(int((G) * GS), 0)
#endif
#define B_SLICE(G) tb.template slice<GS, TN>(int((G) * GS), 0)
#define MATMUL(G)                                                              \
  {                                                                            \
    auto sa = A_SLICE(G);                                                      \
    auto sb = B_SLICE(G);                                                      \
    op.run(sa, sb, acc);                                                       \
  }

// Group `G` lives in slot `CUR`: its matmul overlaps the barrier wait, and slot `NXT` is filled
// before the fold so the next barrier never waits on a load.
#define STEP_TG(G, CUR, NXT)                                                   \
  {                                                                            \
    MATMUL(G)                                                                  \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    if ((G) + 1u < ng) {                                                       \
      load_group(tg[NXT], sp, bp, xs, x_tile, ng, p.K, row0, m_rem,            \
                 (G) + 1u, tid, sg, lane);                                     \
    }                                                                          \
    FOLD_TG(tg[CUR])                                                           \
  }

kernel void oxil_qgemm_direct(
    const device XT* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device WS* scales [[buffer(2)]],
    const device WS* biases [[buffer(3)]],
#if ARGMAX
    device float* tile_vals [[buffer(4)]],
    device uint* tile_ids [[buffer(7)]],
#else
    device ushort* y [[buffer(4)]],
#endif
    constant DirectParams& p [[buffer(5)]],
    const device float* xs [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint tile_m = tgp.x, tile_n = tgp.y;
#if !ARGMAX
  if (TM >= 32u) {
    // Walk 4 M-tiles per weight column block so neighbouring groups share L2 weight lines.
    const uint m_tiles = (p.M + TM - 1u) / TM;
    const uint n_tiles = (p.seg_n + TN - 1u) / TN;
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
#endif
  const uint row0 = tile_m * TM;
#if DYN_M
  const uint m_rem = min(uint(TM), p.M - row0);
#else
  const uint m_rem = TM;
#endif
  const uint col0 = min(tile_n * TN, p.seg_n - TN);
  const uint col_lo = tile_n * TN - col0;  // columns below belong to the previous tile

  const uint w_row = p.w_row0 + col0;
  const uint ng = p.K / GS;
  const device uint8_t* wp = w + ulong(w_row) * (ulong(p.K) * WBITS / 8u);
  const device WS* sp = scales + ulong(w_row) * ng;
  const device WS* bp = biases + ulong(w_row) * ng;
  const device XT* x_tile = x + ulong(row0) * p.K;

  auto ta = tensor<device XT, dextents<int, 2>, tensor_inline>(
      const_cast<device XT*>(x_tile), dextents<int, 2>{int(p.K), int(m_rem)},
      array<int, 2>{1, int(p.K)});
  auto tb = tensor<device WT, dextents<int, 2>, tensor_inline>(
      const_cast<device uint8_t*>(wp),  // packed formats take a byte handle
      dextents<int, 2>{int(p.K), int(TN)}, array<int, 2>{1, int(p.K)});

  constexpr auto desc = matmul2d_descriptor(
      TM, TN, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto a_first = A_SLICE(0u);
  auto b_first = B_SLICE(0u);
  auto tot = op.template get_destination_cooperative_tensor<
      decltype(a_first), decltype(b_first), float>();
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a_first), decltype(b_first), float>();
#pragma unroll
  for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) tot[i] = 0.0f;
  }

#if TG_SLOTS
  threadgroup GroupTg tg[2];
  load_group(tg[0], sp, bp, xs, x_tile, ng, p.K, row0, m_rem, 0u, tid, sg, lane);
  uint g = 0u;
  for (; g + 1u < ng; g += 2u) {
    STEP_TG(g, 0, 1)
    STEP_TG(g + 1u, 1, 0)
  }
  if (g < ng) STEP_TG(g, 0, 1)
#else
  const device float* xs_tile = xs + ulong(row0) * ng;
  const uint m_last = m_rem - 1u;
  uint g = 0u;
  for (; g + 1u < ng; g += 2u) {
    MATMUL(g)
    FOLD_DEV(g)
    MATMUL(g + 1u)
    FOLD_DEV(g + 1u)
  }
  if (g < ng) {
    MATMUL(g)
    FOLD_DEV(g)
  }
#endif

#if ARGMAX
  threadgroup float red[TM * TN];
#pragma unroll
  for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (!tot.is_valid_element(i)) continue;
    const auto idx = tot.get_multidimensional_index(i);
    red[uint(idx[1]) * TN + uint(idx[0])] = tot[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Winners are real vocabulary ids (weight rows), so a split tail reports its own tokens.
  const uint base = p.w_row0 + col0;
  for (uint r = sg; r < m_rem; r += NSG) {
    float v = -FLT_MAX;
    uint id = 0xFFFFFFFFu;
    for (uint c = lane; c < TN; c += 32u) {
      if (c < col_lo) continue;
      const float cv = red[r * TN + c];
      if (cv > v || (cv == v && base + c < id)) { v = cv; id = base + c; }
    }
    for (ushort d = 16; d >= 1; d >>= 1) {
      const float ov = simd_shuffle_down(v, d);
      const uint oi = simd_shuffle_down(id, d);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0u) {
      const size_t at = size_t(row0 + r) * size_t(p.n_tiles) + size_t(p.tile_base + tgp.y);
      tile_vals[at] = v;
      tile_ids[at] = id;
    }
  }
#else
  const bool y_f16 = (p.flags & 1u) != 0u;
  const uint out0 = p.out_col0 + col0;
#pragma unroll
  for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (!tot.is_valid_element(i)) continue;
    const auto idx = tot.get_multidimensional_index(i);
    const uint c = uint(idx[0]), r = uint(idx[1]);
    if (r < m_rem && c >= col_lo) {
      y[ulong(row0 + r) * p.y_stride + out0 + c] =
          y_f16 ? as_type<ushort>(half(clamp(tot[i], -65504.0f, 65504.0f)))
                : as_type<ushort>(bfloat(tot[i]));
    }
  }
#endif
}
)";

// Row-sum prepass: one simdgroup per `(row, quant group)` writes FP32 `xs[row * K/gs + g]`.
// Grid: `{K / gs, M}` threadgroups of 32 threads. Compile-time: `GS`, `XT`.
inline constexpr const char* kQgemmRowSumsBody = R"(
kernel void oxil_qgemm_row_sums(
    const device XT* x [[buffer(0)]],
    device float* xs [[buffer(1)]],
    constant uint2& kg [[buffer(2)]],   // {K, K / gs}
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const device XT* row = x + ulong(tgp.y) * kg.x + tgp.x * GS;
  float acc = 0.0f;
  if (lane * 4u < GS) {
    const float4 v = float4(*reinterpret_cast<const device vec<XT, 4>*>(row + lane * 4u));
    acc = (v.x + v.y) + (v.z + v.w);
  }
  acc = simd_sum(acc);
  if (lane == 0u) xs[ulong(tgp.y) * kg.y + tgp.x] = acc;
}
)";

inline std::string qgemm_direct_preamble() {
  return "#include <metal_stdlib>\n"
         "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
         "using namespace metal;\n"
         "using namespace mpp::tensor_ops;\n";
}

// Compile-time shape of one direct pipeline.
struct DirectConfig {
  unsigned bits = 4u, gs = 64u, tm = 8u, tn = 64u;
  bool x_f16 = false, w_f16 = false;
  bool sums_in_kernel = false, argmax = false;
  bool dyn_m = false;     // partial row tiles
  bool tg_slots = false;  // staged scales/sums instead of direct device reads
};

inline std::string build_qgemm_direct_source(const DirectConfig& c) {
  auto def = [](const char* name, const std::string& v) {
    return std::string("#define ") + name + " " + v + "\n";
  };
  auto flag = [&](const char* name, bool v) { return def(name, v ? "1" : "0"); };
  return qgemm_direct_preamble()
      + def("GS", std::to_string(c.gs) + "u") + def("TM", std::to_string(c.tm) + "u")
      + def("TN", std::to_string(c.tn) + "u") + def("NSG", std::to_string(kDirectSimdgroups))
      + def("XT", c.x_f16 ? "half" : "bfloat") + def("WS", c.w_f16 ? "half" : "bfloat")
      + def("WT", c.bits == 4u ? "uint4b_format" : "uint8_t")
      + def("WBITS", std::to_string(c.bits) + "u")
      + flag("SUMS_IN_KERNEL", c.sums_in_kernel) + flag("ARGMAX", c.argmax)
      + flag("DYN_M", c.dyn_m) + flag("TG_SLOTS", c.tg_slots || c.sums_in_kernel)
      + kQgemmM4DirectBody;
}

inline std::string build_qgemm_row_sums_source(unsigned gs, bool x_f16) {
  return qgemm_direct_preamble()
      + "#define GS " + std::to_string(gs) + "u\n"
      + "#define XT " + (x_f16 ? "half" : "bfloat") + "\n"
      + kQgemmRowSumsBody;
}

}  // namespace oxil::metal
