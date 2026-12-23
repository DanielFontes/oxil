#pragma once

#include <string>

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP Neural Accelerators for Qwen4 MoE!
// Drop-in indirect-dispatch replacements for `oxil_q4_moe_gu_big{,16}` and `oxil_q4_moe_down_big{,16}`
// supporting `BITS_R / BITS_S in {0 (dense BF16/F16), 4, 6, 8}`, `GS in {32, 64, 128}`, and both
// `BF16` & `F16` activations (`ACT_F16 in {0, 1}`).
//
// Geometry matches existing `route_pack` indirect grid with ZERO dispatch changes:
//  - `gu_big_nax` (`BM=8`) & `gu_big16_nax` (`BM=16`): Grid `{1, ceil(NI/16), u_b}`, TG `{128,1,1}`.
//    16 `(gate, up)` pairs = 32 output rows -> ONE `matmul2d_descriptor(BM, 32, 64)` hardware op!
//  - `down_big_nax` (`BM=8`) & `down_big16_nax` (`BM=16`): Grid `{1, ceil(H/32), u_b}`, TG `{128,1,1}`.
//    Direct device tensor `act[start..start+count]` x 4 KB SRAM `wb[32, 64]` -> ONE NAX op!
inline std::string build_qwen4_moe_nax_source(
    bool act_is_f16, int bits_r, int gs_r, int bits_s, int gs_s) {
  const int safe_gs_r = (bits_r == 0 || gs_r <= 0) ? 64 : gs_r;
  const int safe_gs_s = (bits_s == 0 || gs_s <= 0) ? 64 : gs_s;
  std::string src = "#include <metal_stdlib>\n";
  src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
  src += "using namespace metal;\nusing namespace mpp::tensor_ops;\n";
  src += std::string("#define OXIL_Q4N_ACT_F16 ") + (act_is_f16 ? "1\n" : "0\n");
  src += "#define OXIL_Q4N_BITS_R " + std::to_string(bits_r) + "\n";
  src += "#define OXIL_Q4N_GS_R " + std::to_string(safe_gs_r) + "\n";
  src += "#define OXIL_Q4N_BITS_S " + std::to_string(bits_s) + "\n";
  src += "#define OXIL_Q4N_GS_S " + std::to_string(safe_gs_s) + "\n";
  src += R"(
#if OXIL_Q4N_ACT_F16
using Q4NaxT = half;
inline half q4n_st(float v) { return half(metal::clamp(v, -65504.0f, 65504.0f)); }
inline half4 q4n_st4(float4 v) { return half4(metal::clamp(v, -65504.0f, 65504.0f)); }
#else
using Q4NaxT = bfloat;
inline bfloat q4n_st(float v) { return bfloat(v); }
inline bfloat4 q4n_st4(float4 v) { return bfloat4(v); }
#endif

struct Q4MoeParams {
  uint L;
  uint H;
  uint NI;
  uint NE;
  uint TOPK;
  uint has_packed_sg;
  uint rt_f16;
  uint sh_f16;
  uint norm_topk_prob;
  uint gu_q4_fast;
  uint dn_q4_fast;
  uint skip_shared;
};

inline float q4n_ld16(ushort v, bool is_f16) {
  return is_f16 ? float(as_type<half>(v)) : float(as_type<bfloat>(v));
}

inline Q4NaxT q4n_swiglu(float g_s, float u_s) {
  const float gv = float(q4n_st(g_s));
  const float uv = float(q4n_st(u_s));
  const float e = metal::precise::exp(-metal::abs(gv));
  const float sig = float(q4n_st((gv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e))));
  return q4n_st(float(q4n_st(gv * sig)) * uv);
}

template <int BITS, int GS>
inline void q4n_dequant16_wb(
    const device uint8_t* w_base,
    const device ushort* s_base,
    const device ushort* b_base,
    ulong row, uint k0, uint K, bool wf16,
    threadgroup vec<Q4NaxT, 4>* dst) {
  if constexpr (BITS == 0) {
    const device ushort4* wp =
        reinterpret_cast<const device ushort4*>(w_base + (row * ulong(K) + ulong(k0)) * 2ULL);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 fv = wf16 ? float4(as_type<half4>(wp[i])) : float4(as_type<bfloat4>(wp[i]));
      dst[i] = q4n_st4(fv);
    }
  } else {
    const ulong rb = ulong(K) * ulong(BITS) / 8ULL;
    constexpr uint G_SHIFT = (GS == 256) ? 8u : ((GS == 128) ? 7u : ((GS == 64) ? 6u : 5u));
    const ulong ng = ulong(K) >> G_SHIFT;
    const uint g = k0 >> G_SHIFT;
    const float sc = q4n_ld16(s_base[row * ng + ulong(g)], wf16);
    const float bi = q4n_ld16(b_base[row * ng + ulong(g)], wf16);
    const device uint8_t* p = w_base + row * rb + ulong(k0) * ulong(BITS) / 8ULL;
    if constexpr (BITS == 8) {
      const uint4 wv = *reinterpret_cast<const device uint4*>(p);
      dst[0] = vec<Q4NaxT, 4>(fma(float4(as_type<uchar4>(wv.x)), sc, bi));
      dst[1] = vec<Q4NaxT, 4>(fma(float4(as_type<uchar4>(wv.y)), sc, bi));
      dst[2] = vec<Q4NaxT, 4>(fma(float4(as_type<uchar4>(wv.z)), sc, bi));
      dst[3] = vec<Q4NaxT, 4>(fma(float4(as_type<uchar4>(wv.w)), sc, bi));
    } else if constexpr (BITS == 4) {
      const uint2 wv = *reinterpret_cast<const device uint2*>(p);
      const uint32_t u0 = wv.x;
      const bfloat2 a04 = as_type<bfloat2>((u0 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 a15 = as_type<bfloat2>(((u0 >> 4u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 a26 = as_type<bfloat2>(((u0 >> 8u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 a37 = as_type<bfloat2>(((u0 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      dst[0] = vec<Q4NaxT, 4>(fma(float4(a04.x, a15.x, a26.x, a37.x), sc, bi));
      dst[1] = vec<Q4NaxT, 4>(fma(float4(a04.y, a15.y, a26.y, a37.y), sc, bi));
      const uint32_t u1 = wv.y;
      const bfloat2 b04 = as_type<bfloat2>((u1 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 b15 = as_type<bfloat2>(((u1 >> 4u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 b26 = as_type<bfloat2>(((u1 >> 8u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 b37 = as_type<bfloat2>(((u1 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      dst[2] = vec<Q4NaxT, 4>(fma(float4(b04.x, b15.x, b26.x, b37.x), sc, bi));
      dst[3] = vec<Q4NaxT, 4>(fma(float4(b04.y, b15.y, b26.y, b37.y), sc, bi));
    } else if constexpr (BITS == 6) {
      const device uint32_t* up = reinterpret_cast<const device uint32_t*>(p);
      const uint32_t a0w = up[0], a1w = up[1], a2w = up[2];
      const uint32_t tv[4] = {
          a0w, (a0w >> 24u) | (a1w << 8u), (a1w >> 16u) | (a2w << 16u), a2w >> 8u};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t t = tv[i];
        const float4 qf = float4(
            float(t & 0x3Fu), float((t >> 6u) & 0x3Fu),
            float((t >> 12u) & 0x3Fu), float((t >> 18u) & 0x3Fu));
        dst[i] = vec<Q4NaxT, 4>(fma(qf, sc, bi));
      }
    } else if constexpr (BITS == 3) {
      const uint32_t u0 = uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u);
      const uint32_t u1 = uint32_t(p[3]) | (uint32_t(p[4]) << 8u) | (uint32_t(p[5]) << 16u);
      dst[0] = vec<Q4NaxT, 4>(fma(float4(float(u0 & 7u), float((u0 >> 3u) & 7u), float((u0 >> 6u) & 7u), float((u0 >> 9u) & 7u)), sc, bi));
      dst[1] = vec<Q4NaxT, 4>(fma(float4(float((u0 >> 12u) & 7u), float((u0 >> 15u) & 7u), float((u0 >> 18u) & 7u), float((u0 >> 21u) & 7u)), sc, bi));
      dst[2] = vec<Q4NaxT, 4>(fma(float4(float(u1 & 7u), float((u1 >> 3u) & 7u), float((u1 >> 6u) & 7u), float((u1 >> 9u) & 7u)), sc, bi));
      dst[3] = vec<Q4NaxT, 4>(fma(float4(float((u1 >> 12u) & 7u), float((u1 >> 15u) & 7u), float((u1 >> 18u) & 7u), float((u1 >> 21u) & 7u)), sc, bi));
    } else if constexpr (BITS == 2) {
      const uint32_t u = *reinterpret_cast<const device uint32_t*>(p);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t t = u >> (i * 8u);
        dst[i] = vec<Q4NaxT, 4>(fma(float4(
            float(t & 3u), float((t >> 2u) & 3u), float((t >> 4u) & 3u), float((t >> 6u) & 3u)), sc, bi));
      }
    } else {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const device uint8_t* q = p + h * 5;
        const uint32_t lo = uint32_t(q[0]) | (uint32_t(q[1]) << 8u) | (uint32_t(q[2]) << 16u) | (uint32_t(q[3]) << 24u);
        const uint32_t hi = uint32_t(q[4]);
        dst[h * 2 + 0] = vec<Q4NaxT, 4>(fma(float4(float(lo & 31u), float((lo >> 5u) & 31u), float((lo >> 10u) & 31u), float((lo >> 15u) & 31u)), sc, bi));
        dst[h * 2 + 1] = vec<Q4NaxT, 4>(fma(float4(float((lo >> 20u) & 31u), float((lo >> 25u) & 31u), float((lo >> 30u) | ((hi & 7u) << 2u)), float((hi >> 3u) & 31u)), sc, bi));
      }
    }
  }
}

template <ushort BM>
union Q4NaxGuSmem {
  struct {
    Q4NaxT xs[2u][BM * 72u];
    Q4NaxT wb[2u][32u * 72u];
  } ab;
  float cs[BM * 32u];
};

template <ushort BM, uint META_COUNT_IDX>
inline void q4_moe_gu_nax_impl(
    const device Q4NaxT* x_in,
    const device uint8_t* rt_w, const device ushort* rt_s, const device ushort* rt_b,
    const device uint8_t* sh_w, const device ushort* sh_s, const device ushort* sh_b,
    const device uint* slot_info, const device uint* meta,
    device Q4NaxT* act_out, constant Q4MoeParams& p,
    uint3 tgp, uint tid,
    threadgroup Q4NaxGuSmem<BM>& smem,
    threadgroup uint* tg_toks) {
  constexpr ushort TN = 32;
  constexpr ushort BK = 64;
  constexpr ushort BK_PAD = 72;
  const uint u = tgp.z;
  if (u >= meta[META_COUNT_IDX]) return;
  const uint expert = meta[u * 3u + 0u];
  const bool is_shared = (expert == 0xFFFFFFFFu);
  const uint start = meta[u * 3u + 1u];
  const uint count = min(meta[u * 3u + 2u], uint(BM));
  if (count == 0u) return;
  const uint pair_base = tgp.y * 16u;
  if (tid < count) {
    tg_toks[tid] = is_shared ? ((start - 256u) + tid) : slot_info[(start + tid) * 2u];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint r_loc = tid >> 2u;   // 0..31 (0..15 = gate, 16..31 = up)
  const uint c16 = tid & 3u;      // 0..3
  const uint is_up = r_loc >> 4u;
  const uint col_n = pair_base + (r_loc & 15u);
  const bool col_ok = (col_n < p.NI);
  const ulong row_in_mat = (is_shared ? 0ULL : ulong(expert) * ulong(2u * p.NI))
      + ulong(is_up * p.NI + (col_ok ? col_n : 0u));
  const bool wf16 = (is_shared ? p.sh_f16 : p.rt_f16) != 0u;

  auto ta0 = tensor<threadgroup Q4NaxT, dextents<int, 2>, tensor_inline>(
      smem.ab.xs[0], dextents<int, 2>{int(BK), int(BM)}, array<int, 2>{1, int(BK_PAD)});
  auto ta1 = tensor<threadgroup Q4NaxT, dextents<int, 2>, tensor_inline>(
      smem.ab.xs[1], dextents<int, 2>{int(BK), int(BM)}, array<int, 2>{1, int(BK_PAD)});
  auto tb0 = tensor<threadgroup Q4NaxT, dextents<int, 2>, tensor_inline>(
      smem.ab.wb[0], dextents<int, 2>{int(BK), int(TN)}, array<int, 2>{1, int(BK_PAD)});
  auto tb1 = tensor<threadgroup Q4NaxT, dextents<int, 2>, tensor_inline>(
      smem.ab.wb[1], dextents<int, 2>{int(BK), int(TN)}, array<int, 2>{1, int(BK_PAD)});
  constexpr auto desc = matmul2d_descriptor(
      BM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  const uint xr = tid >> 4u;      // 0..7
  const uint xc4 = (tid & 15u) * 4u;
  constexpr uint X_ITERS = (BM == 16) ? 2u : 1u;

  // Prologue: load k=0 into slot 0 for true software-pipelined double-buffering (1 barrier/K-step!).
#pragma unroll
  for (uint mr = 0u; mr < X_ITERS; ++mr) {
    const uint r_ld = xr + mr * 8u;
    threadgroup vec<Q4NaxT, 4>* xd =
        reinterpret_cast<threadgroup vec<Q4NaxT, 4>*>(smem.ab.xs[0] + r_ld * uint(BK_PAD) + xc4);
    xd[0] = (r_ld < count)
        ? *reinterpret_cast<const device vec<Q4NaxT, 4>*>(x_in + ulong(tg_toks[r_ld]) * ulong(p.H) + ulong(xc4))
        : vec<Q4NaxT, 4>(Q4NaxT(0.0f));
  }
  {
    threadgroup vec<Q4NaxT, 4>* wd =
        reinterpret_cast<threadgroup vec<Q4NaxT, 4>*>(smem.ab.wb[0] + r_loc * uint(BK_PAD) + c16 * 16u);
    if (col_ok) {
      if (is_shared) q4n_dequant16_wb<OXIL_Q4N_BITS_S, OXIL_Q4N_GS_S>(sh_w, sh_s, sh_b, row_in_mat, c16 * 16u, p.H, wf16, wd);
      else           q4n_dequant16_wb<OXIL_Q4N_BITS_R, OXIL_Q4N_GS_R>(rt_w, rt_s, rt_b, row_in_mat, c16 * 16u, p.H, wf16, wd);
    } else {
      wd[0] = vec<Q4NaxT, 4>(Q4NaxT(0.0f)); wd[1] = vec<Q4NaxT, 4>(Q4NaxT(0.0f));
      wd[2] = vec<Q4NaxT, 4>(Q4NaxT(0.0f)); wd[3] = vec<Q4NaxT, 4>(Q4NaxT(0.0f));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint buf = 0u;
  for (uint k_base = 0u; k_base < p.H; k_base += uint(BK)) {
    const bool has_next = (k_base + uint(BK) < p.H);
    const uint nxt = buf ^ 1u;
    if (has_next) {
      const uint nk = k_base + uint(BK);
#pragma unroll
      for (uint mr = 0u; mr < X_ITERS; ++mr) {
        const uint r_ld = xr + mr * 8u;
        threadgroup vec<Q4NaxT, 4>* xd =
            reinterpret_cast<threadgroup vec<Q4NaxT, 4>*>(smem.ab.xs[nxt] + r_ld * uint(BK_PAD) + xc4);
        xd[0] = (r_ld < count)
            ? *reinterpret_cast<const device vec<Q4NaxT, 4>*>(x_in + ulong(tg_toks[r_ld]) * ulong(p.H) + ulong(nk + xc4))
            : vec<Q4NaxT, 4>(Q4NaxT(0.0f));
      }
      threadgroup vec<Q4NaxT, 4>* wd =
          reinterpret_cast<threadgroup vec<Q4NaxT, 4>*>(smem.ab.wb[nxt] + r_loc * uint(BK_PAD) + c16 * 16u);
      if (col_ok) {
        if (is_shared) q4n_dequant16_wb<OXIL_Q4N_BITS_S, OXIL_Q4N_GS_S>(sh_w, sh_s, sh_b, row_in_mat, nk + c16 * 16u, p.H, wf16, wd);
        else           q4n_dequant16_wb<OXIL_Q4N_BITS_R, OXIL_Q4N_GS_R>(rt_w, rt_s, rt_b, row_in_mat, nk + c16 * 16u, p.H, wf16, wd);
      } else {
        wd[0] = vec<Q4NaxT, 4>(Q4NaxT(0.0f)); wd[1] = vec<Q4NaxT, 4>(Q4NaxT(0.0f));
        wd[2] = vec<Q4NaxT, 4>(Q4NaxT(0.0f)); wd[3] = vec<Q4NaxT, 4>(Q4NaxT(0.0f));
      }
    }
    if (buf == 0u) op.run(ta0, tb0, acc); else op.run(ta1, tb1, acc);
    if (has_next) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      buf = nxt;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    smem.cs[uint(idx[1]) * 32u + uint(idx[0])] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < count * 16u; e += 128u) {
    const uint m = e >> 4u;
    const uint c = e & 15u;
    const uint col = pair_base + c;
    if (col < p.NI) {
      act_out[ulong(start + m) * ulong(p.NI) + ulong(col)] =
          q4n_swiglu(smem.cs[m * 32u + c], smem.cs[m * 32u + 16u + c]);
    }
  }
}

template <ushort BM, uint META_COUNT_IDX>
inline void q4_moe_down_nax_impl(
    device Q4NaxT* act,
    const device uint8_t* rt_w, const device ushort* rt_s, const device ushort* rt_b,
    const device uint8_t* sh_w, const device ushort* sh_s, const device ushort* sh_b,
    const device uint* meta,
    device Q4NaxT* out_slots, constant Q4MoeParams& p,
    uint3 tgp, uint tid,
    threadgroup Q4NaxT* wb) {
  constexpr ushort TN = 32;
  constexpr ushort BK = 64;
  constexpr ushort BK_PAD = 72;
  const uint u = tgp.z;
  if (u >= meta[META_COUNT_IDX]) return;
  const uint expert = meta[u * 3u + 0u];
  const bool is_shared = (expert == 0xFFFFFFFFu);
  const uint start = meta[u * 3u + 1u];
  const uint count = min(meta[u * 3u + 2u], uint(BM));
  const uint col0 = tgp.y * uint(TN);
  if (col0 >= p.H || count == 0u) return;

  const int n_rem = int(min(uint(TN), p.H - col0));
  const uint r_loc = tid >> 2u;
  const uint c16 = tid & 3u;
  const uint out_col = col0 + r_loc;
  const bool col_ok = (out_col < p.H);
  const ulong row = (is_shared ? 0ULL : ulong(expert) * ulong(p.H)) + ulong(col_ok ? out_col : 0u);
  const bool wf16 = (is_shared ? p.sh_f16 : p.rt_f16) != 0u;
  auto ta = tensor(act + ulong(start) * ulong(p.NI),
                   dextents<int, 2>{int(p.NI), int(count)}, array<int, 2>{1, int(p.NI)});
  auto tb0 = tensor<threadgroup Q4NaxT, dextents<int, 2>, tensor_inline>(
      wb, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});
  auto tb1 = tensor<threadgroup Q4NaxT, dextents<int, 2>, tensor_inline>(
      wb + 32u * uint(BK_PAD), dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});
  constexpr auto desc = matmul2d_descriptor(
      BM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  // Prologue: load k=0 into wb0 (true double-buffered pipeline!).
  {
    threadgroup vec<Q4NaxT, 4>* wd =
        reinterpret_cast<threadgroup vec<Q4NaxT, 4>*>(wb + r_loc * uint(BK_PAD) + c16 * 16u);
    if (col_ok) {
      if (is_shared) q4n_dequant16_wb<OXIL_Q4N_BITS_S, OXIL_Q4N_GS_S>(sh_w, sh_s, sh_b, row, c16 * 16u, p.NI, wf16, wd);
      else           q4n_dequant16_wb<OXIL_Q4N_BITS_R, OXIL_Q4N_GS_R>(rt_w, rt_s, rt_b, row, c16 * 16u, p.NI, wf16, wd);
    } else {
      wd[0] = vec<Q4NaxT, 4>(Q4NaxT(0.0f)); wd[1] = vec<Q4NaxT, 4>(Q4NaxT(0.0f));
      wd[2] = vec<Q4NaxT, 4>(Q4NaxT(0.0f)); wd[3] = vec<Q4NaxT, 4>(Q4NaxT(0.0f));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint buf = 0u;
  for (uint k_base = 0u; k_base < p.NI; k_base += uint(BK)) {
    const bool has_next = (k_base + uint(BK) < p.NI);
    const uint nxt = buf ^ 1u;
    if (has_next) {
      threadgroup vec<Q4NaxT, 4>* wd = reinterpret_cast<threadgroup vec<Q4NaxT, 4>*>(
          wb + nxt * (32u * uint(BK_PAD)) + r_loc * uint(BK_PAD) + c16 * 16u);
      if (col_ok) {
        const uint nk = k_base + uint(BK) + c16 * 16u;
        if (is_shared) q4n_dequant16_wb<OXIL_Q4N_BITS_S, OXIL_Q4N_GS_S>(sh_w, sh_s, sh_b, row, nk, p.NI, wf16, wd);
        else           q4n_dequant16_wb<OXIL_Q4N_BITS_R, OXIL_Q4N_GS_R>(rt_w, rt_s, rt_b, row, nk, p.NI, wf16, wd);
      } else {
        wd[0] = vec<Q4NaxT, 4>(Q4NaxT(0.0f)); wd[1] = vec<Q4NaxT, 4>(Q4NaxT(0.0f));
        wd[2] = vec<Q4NaxT, 4>(Q4NaxT(0.0f)); wd[3] = vec<Q4NaxT, 4>(Q4NaxT(0.0f));
      }
    }
    auto sa = ta.template slice<BK, dynamic_extent>(int(k_base), 0);
    if (buf == 0u) op.run(sa, tb0, acc); else op.run(sa, tb1, acc);
    if (has_next) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      buf = nxt;
    }
  }

#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint m = uint(idx[1]);
    const uint c = col0 + uint(idx[0]);
    if (m < count && c < p.H) {
      out_slots[ulong(start + m) * ulong(p.H) + ulong(c)] = q4n_st(acc[i]);
    }
  }
}

kernel void oxil_q4_moe_gu_big_nax(
    const device Q4NaxT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* rt_w [[buffer(2)]], const device ushort* rt_s [[buffer(3)]], const device ushort* rt_b [[buffer(4)]],
    const device uint8_t* sh_w [[buffer(5)]], const device ushort* sh_s [[buffer(6)]], const device ushort* sh_b [[buffer(7)]],
    const device uint* slot_info [[buffer(8)]], const device uint* meta_big [[buffer(9)]],
    device Q4NaxT* act_out [[buffer(10)]], constant Q4MoeParams& p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  (void)x_unscale;
  alignas(16) threadgroup Q4NaxGuSmem<8> smem;
  threadgroup uint tg_toks[8];
  q4_moe_gu_nax_impl<8, 95u * 3u>(x_in, rt_w, rt_s, rt_b, sh_w, sh_s, sh_b, slot_info, meta_big, act_out, p, tgp, tid, smem, tg_toks);
}

kernel void oxil_q4_moe_gu_big16_nax(
    const device Q4NaxT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* rt_w [[buffer(2)]], const device ushort* rt_s [[buffer(3)]], const device ushort* rt_b [[buffer(4)]],
    const device uint8_t* sh_w [[buffer(5)]], const device ushort* sh_s [[buffer(6)]], const device ushort* sh_b [[buffer(7)]],
    const device uint* slot_info [[buffer(8)]], const device uint* meta_big16 [[buffer(9)]],
    device Q4NaxT* act_out [[buffer(10)]], constant Q4MoeParams& p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  (void)x_unscale;
  alignas(16) threadgroup Q4NaxGuSmem<16> smem;
  threadgroup uint tg_toks[16];
  q4_moe_gu_nax_impl<16, 35u * 3u>(x_in, rt_w, rt_s, rt_b, sh_w, sh_s, sh_b, slot_info, meta_big16, act_out, p, tgp, tid, smem, tg_toks);
}

kernel void oxil_q4_moe_down_big_nax(
    device Q4NaxT* act [[buffer(0)]],
    const device uint8_t* rt_w [[buffer(1)]], const device ushort* rt_s [[buffer(2)]], const device ushort* rt_b [[buffer(3)]],
    const device uint8_t* sh_w [[buffer(4)]], const device ushort* sh_s [[buffer(5)]], const device ushort* sh_b [[buffer(6)]],
    const device uint* meta_big [[buffer(7)]],
    device Q4NaxT* out_slots [[buffer(8)]], constant Q4MoeParams& p [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup Q4NaxT wb[2u * 32u * 72u];
  q4_moe_down_nax_impl<8, 95u * 3u>(act, rt_w, rt_s, rt_b, sh_w, sh_s, sh_b, meta_big, out_slots, p, tgp, tid, wb);
}

kernel void oxil_q4_moe_down_big16_nax(
    device Q4NaxT* act [[buffer(0)]],
    const device uint8_t* rt_w [[buffer(1)]], const device ushort* rt_s [[buffer(2)]], const device ushort* rt_b [[buffer(3)]],
    const device uint8_t* sh_w [[buffer(4)]], const device ushort* sh_s [[buffer(5)]], const device ushort* sh_b [[buffer(6)]],
    const device uint* meta_big16 [[buffer(7)]],
    device Q4NaxT* out_slots [[buffer(8)]], constant Q4MoeParams& p [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup Q4NaxT wb[2u * 32u * 72u];
  q4_moe_down_nax_impl<16, 35u * 3u>(act, rt_w, rt_s, rt_b, sh_w, sh_s, sh_b, meta_big16, out_slots, p, tgp, tid, wb);
}
)";
  return src;
}

}  // namespace oxil::metal
