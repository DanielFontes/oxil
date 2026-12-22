#include "kernels_moe_common.hpp"
#include "kernels_pillar_c.hpp"
#include "metal_direct.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

mx::array one_expert_view(const mx::array& a) {
  mx::Shape start(a.ndim(), 0);
  mx::Shape stop = a.shape();
  stop[0] = 1;
  return mx::slice(a, start, stop);
}

std::string make_moe_slab_mma_header(bool use_bf16_mma) {
  std::string mma_defs = use_bf16_mma
      ? "#define OXIL_MMA_NEEDS_SCALE 0\nusing OxilMmaT = bfloat;\nusing OxilSgmMat = simdgroup_bfloat8x8;\n"
      : "#define OXIL_MMA_NEEDS_SCALE 1\nusing OxilMmaT = half;\nusing OxilSgmMat = simdgroup_half8x8;\n";
  return "#include <metal_simdgroup_matrix>\n" + kMoeHeader + mma_defs + R"(
inline float oxil_slab_half_simd_max(float v) {
  v = metal::max(v, simd_shuffle_xor(v, 8));
  v = metal::max(v, simd_shuffle_xor(v, 4));
  v = metal::max(v, simd_shuffle_xor(v, 2));
  v = metal::max(v, simd_shuffle_xor(v, 1));
  return v;
}

template <int BITS>
inline void oxil_slab_dequant_q16(
    const device uint8_t* p, float sf, float bf, threadgroup OxilMmaT* dst) {
#if OXIL_MMA_NEEDS_SCALE
  sf *= 64.0f;
  bf *= 64.0f;
#endif
  using V4 = vec<OxilMmaT, 4>;
  threadgroup V4* d4 = reinterpret_cast<threadgroup V4*>(dst);
  if constexpr (BITS == 4) {
    const uint2 wv = ((const device uint2*)p)[0];
    const uint32_t w0 = wv.x, w1 = wv.y;
    const float4 q0 = fma(float4(float(w0 & 0xfu), float((w0 >> 4) & 0xfu),
                                 float((w0 >> 8) & 0xfu), float((w0 >> 12) & 0xfu)), sf, bf);
    const float4 q1 = fma(float4(float((w0 >> 16) & 0xfu), float((w0 >> 20) & 0xfu),
                                 float((w0 >> 24) & 0xfu), float((w0 >> 28) & 0xfu)), sf, bf);
    const float4 q2 = fma(float4(float(w1 & 0xfu), float((w1 >> 4) & 0xfu),
                                 float((w1 >> 8) & 0xfu), float((w1 >> 12) & 0xfu)), sf, bf);
    const float4 q3 = fma(float4(float((w1 >> 16) & 0xfu), float((w1 >> 20) & 0xfu),
                                 float((w1 >> 24) & 0xfu), float((w1 >> 28) & 0xfu)), sf, bf);
    d4[0] = V4(OxilMmaT(q0.x), OxilMmaT(q0.y), OxilMmaT(q0.z), OxilMmaT(q0.w));
    d4[1] = V4(OxilMmaT(q1.x), OxilMmaT(q1.y), OxilMmaT(q1.z), OxilMmaT(q1.w));
    d4[2] = V4(OxilMmaT(q2.x), OxilMmaT(q2.y), OxilMmaT(q2.z), OxilMmaT(q2.w));
    d4[3] = V4(OxilMmaT(q3.x), OxilMmaT(q3.y), OxilMmaT(q3.z), OxilMmaT(q3.w));
  } else if constexpr (BITS == 8) {
    const uint4 wv = ((const device uint4*)p)[0];
    const uchar4 u0 = as_type<uchar4>(wv.x), u1 = as_type<uchar4>(wv.y);
    const uchar4 u2 = as_type<uchar4>(wv.z), u3 = as_type<uchar4>(wv.w);
    const float4 q0 = fma(float4(u0.x, u0.y, u0.z, u0.w), sf, bf);
    const float4 q1 = fma(float4(u1.x, u1.y, u1.z, u1.w), sf, bf);
    const float4 q2 = fma(float4(u2.x, u2.y, u2.z, u2.w), sf, bf);
    const float4 q3 = fma(float4(u3.x, u3.y, u3.z, u3.w), sf, bf);
    d4[0] = V4(OxilMmaT(q0.x), OxilMmaT(q0.y), OxilMmaT(q0.z), OxilMmaT(q0.w));
    d4[1] = V4(OxilMmaT(q1.x), OxilMmaT(q1.y), OxilMmaT(q1.z), OxilMmaT(q1.w));
    d4[2] = V4(OxilMmaT(q2.x), OxilMmaT(q2.y), OxilMmaT(q2.z), OxilMmaT(q2.w));
    d4[3] = V4(OxilMmaT(q3.x), OxilMmaT(q3.y), OxilMmaT(q3.z), OxilMmaT(q3.w));
  } else {
    float4 q0, q1, q2, q3;
    oxil_unpack_q16<BITS>(p, q0, q1, q2, q3);
    q0 = fma(q0, sf, bf); q1 = fma(q1, sf, bf);
    q2 = fma(q2, sf, bf); q3 = fma(q3, sf, bf);
    d4[0] = V4(OxilMmaT(q0.x), OxilMmaT(q0.y), OxilMmaT(q0.z), OxilMmaT(q0.w));
    d4[1] = V4(OxilMmaT(q1.x), OxilMmaT(q1.y), OxilMmaT(q1.z), OxilMmaT(q1.w));
    d4[2] = V4(OxilMmaT(q2.x), OxilMmaT(q2.y), OxilMmaT(q2.z), OxilMmaT(q2.w));
    d4[3] = V4(OxilMmaT(q3.x), OxilMmaT(q3.y), OxilMmaT(q3.z), OxilMmaT(q3.w));
  }
}
)";
}

// Launch 1 (1 TG = 256 threads = 8 SGs): exact FP32 router softmax + top-K + partitioned slab table.
// Separates small experts (count == 1 or 2 -> zero-SRAM pure QMV!) from big experts (count >= 3 +
// shared expert at big[0] -> BM=8 MMA!), so 94% of DRAM traffic pays ZERO SRAM or MMA reg bloat!
const std::string kMoeRouteSlabSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint l_seq = uint(l_seq_in);
  const uint total = l_seq * uint(TOPK);
  const uint rl_stride = uint(NE) + uint(HAS_PACKED_SG);

  threadgroup uint raw_exp[64];
  threadgroup float raw_w[64];
  threadgroup uint sorted_exp[64];
  threadgroup uint sorted_orig[64];

  if (sg < l_seq) {
    constexpr uint PER = uint(NE) / 32u;
    float vals[PER];
    oxil_router_softmax_row<T, NE>(router_logits + size_t(sg) * size_t(rl_stride), lane, vals);
    bool taken[PER];
    for (uint k = 0u; k < PER; ++k) taken[k] = false;
    float sel_p[TOPK], w_sum = 0.0f;
    uint sel_i[TOPK];
    for (int j = 0; j < TOPK; ++j) {
      oxil_router_select_one<T, NE>(vals, taken, lane, sel_p[j], sel_i[j]);
      w_sum += sel_p[j];
    }
    if (lane == 0u) {
      const float inv = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
      for (int j = 0; j < TOPK; ++j) {
        const uint idx = sg * uint(TOPK) + uint(j);
        raw_exp[idx] = sel_i[j];
        raw_w[idx] = float(T(sel_p[j] * inv));
      }
      sh_gate_out[sg] = (HAS_PACKED_SG == 1)
          ? router_logits[size_t(sg) * size_t(rl_stride) + size_t(NE)]
          : sh_gate_in[sg];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < total) {
    const uint my_e = raw_exp[tid];
    uint rank = 0u;
    for (uint j = 0u; j < total; ++j) {
      const uint ej = raw_exp[j];
      if (ej < my_e || (ej == my_e && j < tid)) rank += 1u;
    }
    sorted_exp[rank] = my_e;
    sorted_orig[rank] = tid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < total) {
    const uint orig = sorted_orig[tid];
    slot_info[tid * 2u] = orig / uint(TOPK);
    slot_info[tid * 2u + 1u] = orig % uint(TOPK);
    slot_w[tid] = raw_w[orig];
  }
  if (tid == 0u) {
    // meta_big[0] is ALWAYS the shared expert (expert=0xFFFFFFFF, start=64, count=l_seq).
    meta_big[0] = 0xFFFFFFFFu;
    meta_big[1] = 64u;
    meta_big[2] = l_seq;
    uint u_s = 0u;
    uint u_b = 1u;
    uint s = 0u;
    while (s < total) {
      const uint e = sorted_exp[s];
      uint cnt = 1u;
      while (s + cnt < total && sorted_exp[s + cnt] == e) cnt += 1u;
      if (cnt <= 2u) {
        meta_small[u_s * 3u + 0u] = e;
        meta_small[u_s * 3u + 1u] = s;
        meta_small[u_s * 3u + 2u] = cnt;
        u_s += 1u;
      } else {
        meta_big[u_b * 3u + 0u] = e;
        meta_big[u_b * 3u + 1u] = s;
        meta_big[u_b * 3u + 2u] = cnt;
        u_b += 1u;
      }
      s += cnt;
    }
    meta_small[64u * 3u] = u_s;
    meta_big[23u * 3u] = u_b;
  }
)";

// Launch 2a: ZERO-SRAM, 2-SG (64-thread) pure low-register QMV gate_up + SwiGLU for count in {1, 2}.
// Keeps register count minimal (2 gate + 2 up rows/SG, grid.y = NI/4) for maximum M1-M6 occupancy.
const std::string kMoeSlabGuSmallSrc = R"(
  const uint u = threadgroup_position_in_grid.z;
  if (u >= meta_small[64u * 3u]) return;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint expert = meta_small[u * 3u + 0u];
  const uint start = meta_small[u * 3u + 1u];
  const uint count = meta_small[u * 3u + 2u];
  const uint r0 = threadgroup_position_in_grid.y * 4u + sg * 2u;
  const size_t e_row = size_t(expert) * size_t(2 * NI);

  if (count == 1u) {
    const device T* x0 = x + size_t(slot_info[start * 2u]) * size_t(K);
    float res[4];
    oxil_qmv_rows<T, K, 2, 2, BITS_R, GS_R>(
        (const device uint8_t*)rt_w, rt_s, rt_b, e_row + size_t(r0),
        (const device uint8_t*)rt_w, rt_s, rt_b, e_row + size_t(NI + r0),
        x0, lane, res);
    oxil_swiglu_store<T, 2>(res, act + size_t(start) * size_t(NI) + size_t(r0), lane);
  } else {
    const device T* x0 = x + size_t(slot_info[start * 2u]) * size_t(K);
    const device T* x1 = x + size_t(slot_info[(start + 1u) * 2u]) * size_t(K);
    float a0[4], a1[4];
    oxil_qmv_rows_l2<T, K, 2, 2, BITS_R, GS_R>(
        (const device uint8_t*)rt_w, rt_s, rt_b, e_row + size_t(r0),
        (const device uint8_t*)rt_w, rt_s, rt_b, e_row + size_t(NI + r0),
        x0, x1, lane, a0, a1);
    oxil_swiglu_store<T, 2>(a0, act + size_t(start) * size_t(NI) + size_t(r0), lane);
    oxil_swiglu_store<T, 2>(a1, act + size_t(start + 1u) * size_t(NI) + size_t(r0), lane);
  }
)";

// Launch 2b: BM=8 simdgroup MMA gate_up + SwiGLU for shared expert (u==0) & routed count >= 3.
// Grid: {128, NI / 16, 22}, TG: {128, 1, 1}.
const std::string kMoeSlabGuBigSrc = R"(
  constexpr uint BK = 64u;
  constexpr uint X_STRIDE = 72u;
  constexpr uint W_STRIDE = 72u;

  const uint u = threadgroup_position_in_grid.z;
  if (u >= meta_big[23u * 3u]) return;
  const bool is_shared = (u == 0u);
  const uint expert = meta_big[u * 3u + 0u];
  const uint start = meta_big[u * 3u + 1u];
  const uint count = meta_big[u * 3u + 2u];

  const uint tg_y = threadgroup_position_in_grid.y;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint pair_base = tg_y * 16u;

  alignas(16) threadgroup OxilMmaT x_s[8 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT w_s[4 * 8 * W_STRIDE];
  threadgroup uint tg_toks[8];
  if (tid < count) tg_toks[tid] = is_shared ? tid : slot_info[(start + tid) * 2u];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup OxilMmaT* my_ws = w_s + sg * (8u * W_STRIDE);
  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint sg_is_up = sg & 1u;
  const uint sg_half = sg >> 1u;
  const uint wr_local = lane >> 2u;
  const uint wc16 = lane & 3u;
  const uint local_col = sg_half * 8u + wr_local;
  const size_t row_in_mat = (is_shared ? 0u : size_t(expert) * size_t(2 * NI))
      + size_t(sg_is_up * uint(NI) + pair_base + local_col);
  const uint xr = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
#if OXIL_MMA_NEEDS_SCALE
  threadgroup float x_inv[8], x_unscale[8];
  {
    float mx = 0.0f;
    if (xr < count) {
      const device T* xp = x + size_t(tg_toks[xr]) * size_t(K);
      for (uint ch = 0u; ch < uint(K) / BK; ++ch) {
        const vec<T, 4> xv = ((const device vec<T, 4>*)(xp + size_t(ch * BK + xc4)))[0];
        mx = metal::max(mx, metal::max(metal::max(metal::abs(float(xv.x)), metal::abs(float(xv.y))),
                                       metal::max(metal::abs(float(xv.z)), metal::abs(float(xv.w)))));
      }
    }
    mx = oxil_slab_half_simd_max(mx);
    if ((tid & 15u) == 0u) {
      x_inv[xr] = (xr < count && mx > 0.0f) ? (1024.0f / mx) : 0.0f;
      x_unscale[xr] = (xr < count && mx > 0.0f) ? (mx / (1024.0f * 64.0f)) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

  for (uint ch = 0u; ch < uint(K) / BK; ++ch) {
    const uint k_base = ch * BK;
    threadgroup vec<OxilMmaT, 4>* xd =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(x_s + xr * X_STRIDE + xc4);
    if (xr < count) {
      const vec<T, 4> xv =
          ((const device vec<T, 4>*)(x + size_t(tg_toks[xr]) * size_t(K) + size_t(k_base + xc4)))[0];
#if OXIL_MMA_NEEDS_SCALE
      const float xi = x_inv[xr];
      xd[0] = vec<OxilMmaT, 4>(
          OxilMmaT(float(xv.x) * xi), OxilMmaT(float(xv.y) * xi),
          OxilMmaT(float(xv.z) * xi), OxilMmaT(float(xv.w) * xi));
#else
      xd[0] = vec<OxilMmaT, 4>(
          OxilMmaT(xv.x), OxilMmaT(xv.y), OxilMmaT(xv.z), OxilMmaT(xv.w));
#endif
    } else {
      xd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup OxilMmaT* dst = my_ws + wr_local * W_STRIDE + wc16 * 16u;
    if (is_shared) {
      constexpr size_t SH_ROW_B = size_t(K) * size_t(BITS_S) / 8u;
      constexpr size_t SH_GRP = size_t(K / GS_S);
      const uint g = (k_base + wc16 * 16u) / uint(GS_S);
      oxil_slab_dequant_q16<BITS_S>(
          ((const device uint8_t*)sh_w) + row_in_mat * SH_ROW_B + size_t(k_base + wc16 * 16u) * size_t(BITS_S) / 8u,
          float(sh_s[row_in_mat * SH_GRP + size_t(g)]),
          float(sh_b[row_in_mat * SH_GRP + size_t(g)]), dst);
    } else {
      constexpr size_t RT_ROW_B = size_t(K) * size_t(BITS_R) / 8u;
      constexpr size_t RT_GRP = size_t(K / GS_R);
      const uint g = (k_base + wc16 * 16u) / uint(GS_R);
      oxil_slab_dequant_q16<BITS_R>(
          ((const device uint8_t*)rt_w) + row_in_mat * RT_ROW_B + size_t(k_base + wc16 * 16u) * size_t(BITS_R) / 8u,
          float(rt_s[row_in_mat * RT_GRP + size_t(g)]),
          float(rt_b[row_in_mat * RT_GRP + size_t(g)]), dst);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm;
      simdgroup_load(xm, x_s + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, xm, wm, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* o_s = reinterpret_cast<threadgroup float*>(w_s);
  simdgroup_store(acc, o_s + sg * 64u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_is_up == 0u) {
    const threadgroup float* gp = o_s + sg * 64u;
    const threadgroup float* up = o_s + (sg + 1u) * 64u;
    for (uint e = lane; e < 64u; e += 32u) {
      const uint m = e >> 3u;
      const uint col = pair_base + sg_half * 8u + (e & 7u);
      if (m < count) {
#if OXIL_MMA_NEEDS_SCALE
        const float sc = x_unscale[m];
        const T g = T(gp[e] * sc);
        const T uv = T(up[e] * sc);
#else
        const T g = T(gp[e]);
        const T uv = T(up[e]);
#endif
        act_out[size_t(start + m) * size_t(NI) + size_t(col)] = (g * oxil_mlx_sigmoid<T>(g)) * uv;
      }
    }
  }
)";

// Launch 3a: ZERO-SRAM, 2-SG (64-thread) pure low-register QMV down_proj for count in {1, 2}.
// Loads `act[512]` ONCE per 16 rows with 1 scalar accumulator! Grid: {64, H / 32, 64}, TG: {64, 1, 1}.
const std::string kMoeSlabDnSmallSrc = R"(
  const uint u = threadgroup_position_in_grid.z;
  if (u >= meta_small[64u * 3u]) return;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint expert = meta_small[u * 3u + 0u];
  const uint start = meta_small[u * 3u + 1u];
  const uint count = meta_small[u * 3u + 2u];
  const uint h_off = threadgroup_position_in_grid.y * 32u + sg * 16u;
  const size_t e_row = size_t(expert) * size_t(H) + size_t(h_off);
  const uint slots_per_tok = uint(TOPK) + 1u;

  constexpr int VPT = oxil_vpt<BITS_RD>();
  constexpr int BLOCK = VPT * 32;
  constexpr int SCALE_STEP = GS_RD / VPT;
  constexpr size_t ROW_BYTES = size_t(NI) * size_t(BITS_RD) / 8u;
  constexpr size_t LANE_BYTES = size_t(VPT) * size_t(BITS_RD) / 8u;
  constexpr size_t ROW_GROUPS = size_t(NI / GS_RD);

  if (count == 1u) {
    const uint tok0 = slot_info[start * 2u];
    const uint rank0 = slot_info[start * 2u + 1u];
    const float w0 = slot_w[start];
    const device T* a0 = act + size_t(start) * size_t(NI);
    device T* dst = out_slots + size_t(tok0 * slots_per_tok + rank0) * size_t(H) + size_t(h_off);
    if constexpr (NI == BLOCK) {
      float xt[VPT];
      const float sum0 = oxil_load_vec<T, VPT, BITS_RD>(a0 + size_t(lane) * size_t(VPT), xt);
      const device uint8_t* wbase = ((const device uint8_t*)rt_w) + e_row * ROW_BYTES + size_t(lane) * LANE_BYTES;
      const device T* sbase = rt_s + e_row * ROW_GROUPS + size_t(lane / SCALE_STEP);
      const device T* bbase = rt_b + e_row * ROW_GROUPS + size_t(lane / SCALE_STEP);
      for (int r = 0; r < 16; ++r) {
        const float d = simd_sum(oxil_qdot<VPT, BITS_RD>(
            wbase + size_t(r) * ROW_BYTES, xt,
            float(sbase[size_t(r) * ROW_GROUPS]), float(bbase[size_t(r) * ROW_GROUPS]), sum0));
        if (lane == 0u) dst[r] = T(float(T(d)) * w0);
      }
    } else {
      for (int b = 0; b < 16; b += 4) {
        float r[4];
        oxil_qmv_rows<T, NI, 4, 0, BITS_RD, GS_RD>(
            (const device uint8_t*)rt_w, rt_s, rt_b, e_row + size_t(b),
            (const device uint8_t*)rt_w, rt_s, rt_b, 0, a0, lane, r);
        if (lane == 0u) {
          for (int i = 0; i < 4; ++i) dst[b + i] = T(float(T(r[i])) * w0);
        }
      }
    }
  } else {
    const uint tok0 = slot_info[start * 2u], rank0 = slot_info[start * 2u + 1u];
    const uint tok1 = slot_info[(start + 1u) * 2u], rank1 = slot_info[(start + 1u) * 2u + 1u];
    const float w0 = slot_w[start], w1 = slot_w[start + 1u];
    const device T* a0 = act + size_t(start) * size_t(NI);
    const device T* a1 = act + size_t(start + 1u) * size_t(NI);
    device T* d0 = out_slots + size_t(tok0 * slots_per_tok + rank0) * size_t(H) + size_t(h_off);
    device T* d1 = out_slots + size_t(tok1 * slots_per_tok + rank1) * size_t(H) + size_t(h_off);
    if constexpr (NI == BLOCK) {
      float xt0[VPT], xt1[VPT];
      const float s0 = oxil_load_vec<T, VPT, BITS_RD>(a0 + size_t(lane) * size_t(VPT), xt0);
      const float s1 = oxil_load_vec<T, VPT, BITS_RD>(a1 + size_t(lane) * size_t(VPT), xt1);
      const device uint8_t* wbase = ((const device uint8_t*)rt_w) + e_row * ROW_BYTES + size_t(lane) * LANE_BYTES;
      const device T* sbase = rt_s + e_row * ROW_GROUPS + size_t(lane / SCALE_STEP);
      const device T* bbase = rt_b + e_row * ROW_GROUPS + size_t(lane / SCALE_STEP);
      for (int r = 0; r < 16; ++r) {
        float v0 = 0.0f, v1 = 0.0f;
        oxil_qdot_l2<VPT, BITS_RD>(
            wbase + size_t(r) * ROW_BYTES, xt0, s0, xt1, s1,
            float(sbase[size_t(r) * ROW_GROUPS]), float(bbase[size_t(r) * ROW_GROUPS]), v0, v1);
        v0 = simd_sum(v0);
        v1 = simd_sum(v1);
        if (lane == 0u) {
          d0[r] = T(float(T(v0)) * w0);
          d1[r] = T(float(T(v1)) * w1);
        }
      }
    } else {
      for (int b = 0; b < 16; b += 4) {
        float o0[4], o1[4];
        oxil_qmv_rows_l2<T, NI, 4, 0, BITS_RD, GS_RD>(
            (const device uint8_t*)rt_w, rt_s, rt_b, e_row + size_t(b),
            (const device uint8_t*)rt_w, rt_s, rt_b, 0, a0, a1, lane, o0, o1);
        if (lane == 0u) {
          for (int i = 0; i < 4; ++i) {
            d0[b + i] = T(float(T(o0[i])) * w0);
            d1[b + i] = T(float(T(o1[i])) * w1);
          }
        }
      }
    }
  }
)";

// Launch 3b: BM=8 simdgroup MMA down_proj for shared expert (u==0) & routed count >= 3.
// Grid: {128, H / 32, 22}, TG: {128, 1, 1}.
const std::string kMoeSlabDnBigSrc = R"(
  constexpr uint BK = 64u;
  constexpr uint X_STRIDE = 72u;
  constexpr uint W_STRIDE = 72u;

  const uint u = threadgroup_position_in_grid.z;
  if (u >= meta_big[23u * 3u]) return;
  const bool is_shared = (u == 0u);
  const uint expert = meta_big[u * 3u + 0u];
  const uint start = meta_big[u * 3u + 1u];
  const uint count = meta_big[u * 3u + 2u];
  const uint slots_per_tok = uint(TOPK) + 1u;

  const uint tg_y = threadgroup_position_in_grid.y;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint h_base = tg_y * 32u;

  alignas(16) threadgroup OxilMmaT x_s[8 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT w_s[4 * 8 * W_STRIDE];
  threadgroup uint tg_dst_slot[8];
  threadgroup float tg_w[8];
  if (tid < count) {
    if (is_shared) {
      tg_dst_slot[tid] = tid * slots_per_tok + uint(TOPK);
      tg_w[tid] = float(oxil_mlx_sigmoid<T>(sh_gate[tid]));
    } else {
      const uint tk = slot_info[(start + tid) * 2u];
      const uint rk = slot_info[(start + tid) * 2u + 1u];
      tg_dst_slot[tid] = tk * slots_per_tok + rk;
      tg_w[tid] = slot_w[start + tid];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup OxilMmaT* my_ws = w_s + sg * (8u * W_STRIDE);
  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint wr_local = lane >> 2u;
  const uint wc16 = lane & 3u;
  const uint row_out = h_base + sg * 8u + wr_local;
  const size_t row_in_mat = (is_shared ? 0u : size_t(expert) * size_t(H)) + size_t(row_out);
  const uint xr = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
#if OXIL_MMA_NEEDS_SCALE
  threadgroup float a_inv[8], a_unscale[8];
  {
    float mx = 0.0f;
    if (xr < count) {
      const device T* ap = act + size_t(start + xr) * size_t(NI);
      for (uint ch = 0u; ch < uint(NI) / BK; ++ch) {
        const vec<T, 4> xv = ((const device vec<T, 4>*)(ap + size_t(ch * BK + xc4)))[0];
        mx = metal::max(mx, metal::max(metal::max(metal::abs(float(xv.x)), metal::abs(float(xv.y))),
                                       metal::max(metal::abs(float(xv.z)), metal::abs(float(xv.w)))));
      }
    }
    mx = oxil_slab_half_simd_max(mx);
    if ((tid & 15u) == 0u) {
      a_inv[xr] = (xr < count && mx > 0.0f) ? (1024.0f / mx) : 0.0f;
      a_unscale[xr] = (xr < count && mx > 0.0f) ? (mx / (1024.0f * 64.0f)) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

  for (uint ch = 0u; ch < uint(NI) / BK; ++ch) {
    const uint k_base = ch * BK;
    threadgroup vec<OxilMmaT, 4>* xd =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(x_s + xr * X_STRIDE + xc4);
    if (xr < count) {
      const vec<T, 4> xv =
          ((const device vec<T, 4>*)(act + size_t(start + xr) * size_t(NI) + size_t(k_base + xc4)))[0];
#if OXIL_MMA_NEEDS_SCALE
      const float ai = a_inv[xr];
      xd[0] = vec<OxilMmaT, 4>(
          OxilMmaT(float(xv.x) * ai), OxilMmaT(float(xv.y) * ai),
          OxilMmaT(float(xv.z) * ai), OxilMmaT(float(xv.w) * ai));
#else
      xd[0] = vec<OxilMmaT, 4>(
          OxilMmaT(xv.x), OxilMmaT(xv.y), OxilMmaT(xv.z), OxilMmaT(xv.w));
#endif
    } else {
      xd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup OxilMmaT* dst = my_ws + wr_local * W_STRIDE + wc16 * 16u;
    if (is_shared) {
      constexpr size_t SH_ROW_B = size_t(NI) * size_t(BITS_SD) / 8u;
      constexpr size_t SH_GRP = size_t(NI / GS_SD);
      const uint g = (k_base + wc16 * 16u) / uint(GS_SD);
      oxil_slab_dequant_q16<BITS_SD>(
          ((const device uint8_t*)sh_w) + row_in_mat * SH_ROW_B + size_t(k_base + wc16 * 16u) * size_t(BITS_SD) / 8u,
          float(sh_s[row_in_mat * SH_GRP + size_t(g)]),
          float(sh_b[row_in_mat * SH_GRP + size_t(g)]), dst);
    } else {
      constexpr size_t RT_ROW_B = size_t(NI) * size_t(BITS_RD) / 8u;
      constexpr size_t RT_GRP = size_t(NI / GS_RD);
      const uint g = (k_base + wc16 * 16u) / uint(GS_RD);
      oxil_slab_dequant_q16<BITS_RD>(
          ((const device uint8_t*)rt_w) + row_in_mat * RT_ROW_B + size_t(k_base + wc16 * 16u) * size_t(BITS_RD) / 8u,
          float(rt_s[row_in_mat * RT_GRP + size_t(g)]),
          float(rt_b[row_in_mat * RT_GRP + size_t(g)]), dst);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm;
      simdgroup_load(xm, x_s + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, xm, wm, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* sg_out = reinterpret_cast<threadgroup float*>(w_s) + sg * 64u;
  simdgroup_store(acc, sg_out, 8u);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint m = e >> 3u;
    const uint col = h_base + sg * 8u + (e & 7u);
    if (m < count) {
#if OXIL_MMA_NEEDS_SCALE
      const float val = sg_out[e] * a_unscale[m];
#else
      const float val = sg_out[e];
#endif
      out_slots[size_t(tg_dst_slot[m]) * size_t(H) + size_t(col)] =
          T(float(T(val)) * tg_w[m]);
    }
  }
)";

// Launch 4: Reduces `TOPK + 1` weighted expert slots per token into `out[1, L, H]`.
// Note: small writes directly into `out_slots_small` and big writes into `out_slots_big`?
// Even cleaner: merge both in Launch 4 using `slot_is_big`? NO — MLX custom metal_kernel
// outputs must be distinct arrays (no in-place aliasing between two kernel outputs!).
// So `act_small` (`[64, NI]`) and `act_big` (`[72, NI]`) are merged cleanly by reading `act`
// according to `is_big` in Launch 3 (Launch 3a reads `act_small`, Launch 3b reads `act_big`!),
// and Launch 4 sums BOTH `out_slots_s` (zeroed for big slots) + `out_slots_b` (zeroed for small slots)
// OR Launch 3a/3b write a dense `out_small[64, H]` and `out_big[22*8? no, 64+L, H]` and Launch 4
// reads slot_info! Wait: even simpler, Launch 4 reads `out_slots_small[L, TOPK, H]`? NO, Launch 3a
// only writes small slots! If we pass a 64-byte `slot_src[L * (TOPK + 1)]` mask (`0 = small, 1 = big`)
// from Launch 1, Launch 4 picks `out_small[slot]` vs `out_big[slot]` with ZERO zeroing and ZERO aliasing!
const std::string kMoeSlabReduceSrc = R"(
  const uint col = threadgroup_position_in_grid.x * 256u + thread_index_in_threadgroup;
  const uint tok = threadgroup_position_in_grid.y;
  if (col >= uint(H)) return;
  const uint slots_per_tok = uint(TOPK) + 1u;
  float sum = 0.0f;
  for (uint r = 0u; r < slots_per_tok; ++r) {
    const uint sidx = tok * slots_per_tok + r;
    const uint src = slot_src[sidx];
    const size_t off = size_t(sidx) * size_t(H) + size_t(col);
    sum += (src == 0u) ? float(out_small[off]) : float(out_big[off]);
  }
  out[size_t(tok) * size_t(H) + size_t(col)] = T(sum);
)";

}  // namespace

std::unique_ptr<MlxArray> op_moe_grouped_l8(
    const MlxArray& x,
    const MlxArray& router_logits,
    const MlxArray& shared_gate_logit,
    const MlxArray& rgu_w, const MlxArray& rgu_s, const MlxArray& rgu_b,
    const MlxArray& rdn_w, const MlxArray& rdn_s, const MlxArray& rdn_b,
    const MlxArray& sgu_w, const MlxArray& sgu_s, const MlxArray& sgu_b,
    const MlxArray& sdn_w, const MlxArray& sdn_s, const MlxArray& sdn_b,
    std::int32_t top_k,
    rust::Slice<const std::int32_t> qspec) {
  static const std::string kRouteWithSrc = kMoeRouteSlabSrc + R"(
  if (tid == 0u) {
    const uint spt = uint(TOPK) + 1u;
    for (uint tk = 0u; tk < l_seq; ++tk) slot_src[tk * spt + uint(TOPK)] = 1u;
    uint u_s = meta_small[64u * 3u];
    for (uint u = 0u; u < u_s; ++u) {
      uint st = meta_small[u * 3u + 1u], cn = meta_small[u * 3u + 2u];
      for (uint i = 0u; i < cn; ++i) {
        uint orig = sorted_orig[st + i];
        uint tk = orig / uint(TOPK), rk = orig % uint(TOPK);
        slot_src[tk * spt + rk] = 0u;
      }
    }
    uint u_b = meta_big[23u * 3u];
    for (uint u = 1u; u < u_b; ++u) {
      uint st = meta_big[u * 3u + 1u], cn = meta_big[u * 3u + 2u];
      for (uint i = 0u; i < cn; ++i) {
        uint orig = sorted_orig[st + i];
        uint tk = orig / uint(TOPK), rk = orig % uint(TOPK);
        slot_src[tk * spt + rk] = 1u;
      }
    }
  }
)";
  static const auto k_route = mx::fast::metal_kernel(
      "oxil_moe_route_slab_v3", {"router_logits", "sh_gate_in", "l_seq_in"},
      {"meta_small", "meta_big", "slot_info", "slot_w", "slot_src", "sh_gate_out"},
      kRouteWithSrc, kMoeHeader);
  static const auto k_gu_sm = mx::fast::metal_kernel(
      "oxil_moe_slab_gu_small",
      {"x", "rt_w", "rt_s", "rt_b", "meta_small", "slot_info"},
      {"act"}, kMoeSlabGuSmallSrc, kMoeHeader);
  static const auto k_gu_bg_f16 = mx::fast::metal_kernel(
      "oxil_moe_slab_gu_big_f16",
      {"x", "rt_w", "rt_s", "rt_b", "sh_w", "sh_s", "sh_b", "meta_big", "slot_info"},
      {"act_out"}, kMoeSlabGuBigSrc, make_moe_slab_mma_header(false));
  static const auto k_gu_bg_bf16 = mx::fast::metal_kernel(
      "oxil_moe_slab_gu_big_bf16",
      {"x", "rt_w", "rt_s", "rt_b", "sh_w", "sh_s", "sh_b", "meta_big", "slot_info"},
      {"act_out"}, kMoeSlabGuBigSrc, make_moe_slab_mma_header(true));
  static const auto k_dn_sm = mx::fast::metal_kernel(
      "oxil_moe_slab_dn_small",
      {"act", "rt_w", "rt_s", "rt_b", "meta_small", "slot_info", "slot_w"},
      {"out_slots"}, kMoeSlabDnSmallSrc, kMoeHeader);
  static const auto k_dn_bg_f16 = mx::fast::metal_kernel(
      "oxil_moe_slab_dn_big_f16",
      {"act", "rt_w", "rt_s", "rt_b", "sh_w", "sh_s", "sh_b", "sh_gate",
       "meta_big", "slot_info", "slot_w"},
      {"out_slots"}, kMoeSlabDnBigSrc, make_moe_slab_mma_header(false));
  static const auto k_dn_bg_bf16 = mx::fast::metal_kernel(
      "oxil_moe_slab_dn_big_bf16",
      {"act", "rt_w", "rt_s", "rt_b", "sh_w", "sh_s", "sh_b", "sh_gate",
       "meta_big", "slot_info", "slot_w"},
      {"out_slots"}, kMoeSlabDnBigSrc, make_moe_slab_mma_header(true));
  static const auto k_red = mx::fast::metal_kernel(
      "oxil_moe_slab_reduce_v2", {"out_small", "out_big", "slot_src"}, {"out"}, kMoeSlabReduceSrc);

  if (qspec.size() < 8) throw std::invalid_argument("op_moe_grouped_l8 expects 8 qspec entries");
  const int bits_r = qspec[0], gs_r = qspec[1], bits_rd = qspec[2], gs_rd = qspec[3];
  const int bits_s = qspec[4], gs_s = qspec[5], bits_sd = qspec[6], gs_sd = qspec[7];
  auto valid_q = [](int b, int gs) {
    return (b == 2 || b == 3 || b == 4 || b == 5 || b == 6 || b == 8) &&
           (gs == 32 || gs == 64 || gs == 128);
  };
  if (!valid_q(bits_r, gs_r) || !valid_q(bits_rd, gs_rd) ||
      !valid_q(bits_s, gs_s) || !valid_q(bits_sd, gs_sd)) {
    throw std::invalid_argument("op_moe_grouped_l8 unsupported quant config");
  }
  mx::Dtype dt = x.inner.dtype();
  if (dt != mx::float16 && dt != mx::bfloat16) {
    throw std::invalid_argument("op_moe_grouped_l8 requires float16 or bfloat16");
  }
  if (x.inner.ndim() != 3 || router_logits.inner.ndim() != 3 ||
      rgu_w.inner.ndim() != 3 || rdn_w.inner.ndim() != 3 ||
      sgu_w.inner.ndim() != 2 || sdn_w.inner.ndim() != 2) {
    throw std::invalid_argument("op_moe_grouped_l8 invalid input ranks");
  }
  const auto& xs = x.inner.shape();
  int l_seq = xs[1], h = xs[2];
  int rl_last = router_logits.inner.shape(2);
  bool has_packed_sg = ((rl_last % 128) == 1);
  int ne = has_packed_sg ? (rl_last - 1) : rl_last;
  int ni = rgu_w.inner.shape(1) / 2;
  int ns = sgu_w.inner.shape(0) / 2;
  if (xs[0] != 1 || l_seq < 2 || l_seq > 8 || top_k <= 0 || top_k > ne ||
      l_seq * top_k > 64 || ni != ns || (h % 512) != 0 || (ni % 512) != 0 ||
      ne <= 0 || ne > 4096 || (ne % 128) != 0 ||
      rgu_w.inner.shape(0) != ne || rdn_w.inner.shape(0) != ne ||
      router_logits.inner.shape(0) != 1 || router_logits.inner.shape(1) != l_seq ||
      rgu_s.inner.dtype() != dt || rgu_b.inner.dtype() != dt ||
      rdn_s.inner.dtype() != dt || rdn_b.inner.dtype() != dt ||
      sgu_s.inner.dtype() != dt || sgu_b.inner.dtype() != dt ||
      sdn_s.inner.dtype() != dt || sdn_b.inner.dtype() != dt) {
    throw std::invalid_argument("op_moe_grouped_l8 unsupported geometry or dtype");
  }

  // Keep 11-bit `simdgroup_half8x8` when either routed or shared weights are >=6-bit so Q6/Q8
  // precision is never truncated to 7-bit `bfloat` on Apple9/10.
  const bool use_bf16_gu =
      (dt == mx::bfloat16 && bits_r <= 5 && bits_s <= 5 && direct_has_metal32_bfloat());
  const bool use_bf16_dn =
      (dt == mx::bfloat16 && bits_rd <= 5 && bits_sd <= 5 && direct_has_metal32_bfloat());
  mx::array l_arr(static_cast<std::int32_t>(l_seq), mx::int32);
  mx::array xc = mx::contiguous(x.inner);
  mx::array rlc_raw = router_logits.inner.dtype() == dt
      ? router_logits.inner
      : mx::astype(router_logits.inner, dt);
  mx::array rlc = mx::contiguous(rlc_raw);
  mx::array sgc = has_packed_sg
      ? mx::zeros(mx::Shape{l_seq}, dt)
      : mx::contiguous(mx::reshape(
            shared_gate_logit.inner.dtype() == dt
                ? shared_gate_logit.inner
                : mx::astype(shared_gate_logit.inner, dt),
            {l_seq}));

  mx::array rgu_w1 = one_expert_view(mx::contiguous(rgu_w.inner));
  mx::array rgu_s1 = one_expert_view(mx::contiguous(rgu_s.inner));
  mx::array rgu_b1 = one_expert_view(mx::contiguous(rgu_b.inner));
  mx::array rdn_w1 = one_expert_view(mx::contiguous(rdn_w.inner));
  mx::array rdn_s1 = one_expert_view(mx::contiguous(rdn_s.inner));
  mx::array rdn_b1 = one_expert_view(mx::contiguous(rdn_b.inner));

  auto l1 = k_route(
      {rlc, sgc, l_arr},
      {mx::Shape{65 * 3}, mx::Shape{24 * 3}, mx::Shape{64 * 2}, mx::Shape{64},
       mx::Shape{l_seq * (top_k + 1)}, mx::Shape{l_seq}},
      {mx::uint32, mx::uint32, mx::uint32, mx::float32, mx::uint32, dt},
      {256, 1, 1}, {256, 1, 1},
      {{"T", dt}, {"NE", ne}, {"TOPK", static_cast<int>(top_k)},
       {"HAS_PACKED_SG", has_packed_sg ? 1 : 0}},
      std::nullopt, false, {});

  auto l2_sm = k_gu_sm(
      {xc, rgu_w1, rgu_s1, rgu_b1, l1.at(0), l1.at(2)},
      {mx::Shape{64, ni}}, {dt},
      {64, ni / 4, 64}, {64, 1, 1},
      {{"T", dt}, {"K", h}, {"NI", ni}, {"BITS_R", bits_r}, {"GS_R", gs_r}},
      std::nullopt, false, {});

  const auto& k_gu_bg = use_bf16_gu ? k_gu_bg_bf16 : k_gu_bg_f16;
  auto l2_bg = k_gu_bg(
      {xc, rgu_w1, rgu_s1, rgu_b1, sgu_w.inner, sgu_s.inner, sgu_b.inner, l1.at(1), l1.at(2)},
      {mx::Shape{64 + l_seq, ni}}, {dt},
      {128, ni / 16, 22}, {128, 1, 1},
      {{"T", dt}, {"K", h}, {"NI", ni},
       {"BITS_R", bits_r}, {"GS_R", gs_r}, {"BITS_S", bits_s}, {"GS_S", gs_s}},
      std::nullopt, false, {});

  auto l3_sm = k_dn_sm(
      {l2_sm.at(0), rdn_w1, rdn_s1, rdn_b1, l1.at(0), l1.at(2), l1.at(3)},
      {mx::Shape{l_seq, top_k + 1, h}}, {dt},
      {64, h / 32, 64}, {64, 1, 1},
      {{"T", dt}, {"H", h}, {"NI", ni}, {"TOPK", static_cast<int>(top_k)},
       {"BITS_RD", bits_rd}, {"GS_RD", gs_rd}},
      std::nullopt, false, {});

  const auto& k_dn_bg = use_bf16_dn ? k_dn_bg_bf16 : k_dn_bg_f16;
  auto l3_bg = k_dn_bg(
      {l2_bg.at(0), rdn_w1, rdn_s1, rdn_b1, sdn_w.inner, sdn_s.inner, sdn_b.inner,
       l1.at(5), l1.at(1), l1.at(2), l1.at(3)},
      {mx::Shape{l_seq, top_k + 1, h}}, {dt},
      {128, h / 32, 22}, {128, 1, 1},
      {{"T", dt}, {"H", h}, {"NI", ni}, {"TOPK", static_cast<int>(top_k)},
       {"BITS_RD", bits_rd}, {"GS_RD", gs_rd}, {"BITS_SD", bits_sd}, {"GS_SD", gs_sd}},
      std::nullopt, false, {});

  auto l4 = k_red(
      {l3_sm.at(0), l3_bg.at(0), l1.at(4)},
      {mx::Shape{1, l_seq, h}}, {dt},
      {h, l_seq, 1}, {256, 1, 1},
      {{"T", dt}, {"H", h}, {"TOPK", static_cast<int>(top_k)}},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(l4.at(0)));
}

}  // namespace oxil::bridge
