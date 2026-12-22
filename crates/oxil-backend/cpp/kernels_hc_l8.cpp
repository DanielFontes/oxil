#include "kernels.hpp"
#include "kernels_pillar_c.hpp"
#include "kernels_qmv.hpp"
#include "metal_direct.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

std::string make_hc_mma_header(bool use_bf16_mma) {
  std::string mma_defs = use_bf16_mma
      ? "#define OXIL_MMA_NEEDS_SCALE 0\nusing OxilMmaT = bfloat;\nusing OxilSgmMat = simdgroup_bfloat8x8;\n"
      : "#define OXIL_MMA_NEEDS_SCALE 1\nusing OxilMmaT = half;\nusing OxilSgmMat = simdgroup_half8x8;\n";
  return "#include <metal_simdgroup_matrix>\n" + kQmvHeader + mma_defs + R"(
inline float oxil_hc_half_simd_max(float v) {
  v = metal::max(v, simd_shuffle_xor(v, 8));
  v = metal::max(v, simd_shuffle_xor(v, 4));
  v = metal::max(v, simd_shuffle_xor(v, 2));
  v = metal::max(v, simd_shuffle_xor(v, 1));
  return v;
}

template <int BITS>
inline void oxil_hc_dequant_q16(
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

template <typename T>
inline float oxil_hc_gate_mul(float d, T xn_val) {
  const float gate = float(T(1.0f / (1.0f + metal::exp(-d))));
  return float(T(gate * float(xn_val)));
}
)";
}

// Launch 2a: Split-K=8 BM=8, BN=32, BK=64 simdgroup MMA `down_proj` (`[L, 4*H] @ [PR, 4*H]^T`).
// Stages both x_s and w_s before a single threadgroup_barrier (only 2 barriers per 64-elem chunk!).
const std::string kHcDownMmaSplitKSrc = R"(
  constexpr uint BK = 64u;
  constexpr uint X_STRIDE = 72u;
  constexpr uint W_STRIDE = 72u;
  constexpr uint BN = 32u;

  const uint M = uint(params[0]);
  const uint PR = uint(params[1]);
  const uint K = uint(params[2]);
  const uint tg_y = threadgroup_position_in_grid.y;
  const uint sp = threadgroup_position_in_grid.z;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup OxilMmaT x_s[8 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT w_s[4 * 8 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = w_s + sg * (8u * W_STRIDE);

  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint n_chunks = K / BK;
  const uint c_start = (sp * n_chunks) / uint(SPLIT_K);
  const uint c_end = ((sp + 1u) * n_chunks) / uint(SPLIT_K);
  const size_t w_row_bytes = size_t(K) * size_t(BITS_D) / 8u;
  const size_t n_groups = size_t(K / uint(GS_D));
  const uint row_base = tg_y * BN + sg * 8u;
  const uint wr_local = lane >> 2u;
  const uint wc16 = lane & 3u;
  const uint row = row_base + wr_local;
  const uint xr = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  threadgroup OxilMmaT* dst = my_ws + wr_local * W_STRIDE + wc16 * 16u;
#if OXIL_MMA_NEEDS_SCALE
  threadgroup float x_inv[8];
  threadgroup float x_unscale[8];
  {
    float mx = 0.0f;
    if (xr < M) {
      for (uint ch = c_start; ch < c_end; ++ch) {
        const device T* xp = xn + size_t(xr) * size_t(K) + size_t(ch * BK + xc4);
        const vec<T, 4> xv = ((const device vec<T, 4>*)xp)[0];
        mx = metal::max(mx, metal::max(metal::max(metal::abs(float(xv.x)), metal::abs(float(xv.y))),
                                       metal::max(metal::abs(float(xv.z)), metal::abs(float(xv.w)))));
      }
    }
    mx = oxil_hc_half_simd_max(mx);
    if ((tid & 15u) == 0u) {
      x_inv[xr] = (xr < M && mx > 0.0f) ? (1024.0f / mx) : 0.0f;
      x_unscale[xr] = (xr < M && mx > 0.0f) ? (mx / (1024.0f * 64.0f)) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

  for (uint ch = c_start; ch < c_end; ++ch) {
    const uint k_base = ch * BK;
    threadgroup vec<OxilMmaT, 4>* xd =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(x_s + xr * X_STRIDE + xc4);
    if (xr < M) {
      const device T* xp = xn + size_t(xr) * size_t(K) + size_t(k_base + xc4);
      const vec<T, 4> xv = ((const device vec<T, 4>*)xp)[0];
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

    if (row < PR) {
      const uint g = (k_base + wc16 * 16u) / uint(GS_D);
      const float sc = float(down_s[size_t(row) * n_groups + size_t(g)]);
      const float bi = float(down_b[size_t(row) * n_groups + size_t(g)]);
      const device uint8_t* wp = ((const device uint8_t*)down_w)
          + size_t(row) * w_row_bytes + size_t(k_base + wc16 * 16u) * size_t(BITS_D) / 8u;
      oxil_hc_dequant_q16<BITS_D>(wp, sc, bi, dst);
    } else {
      threadgroup vec<OxilMmaT, 4>* d4 = reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(dst);
      d4[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      d4[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      d4[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      d4[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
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
    const uint r = e >> 3u;
    const uint col = row_base + (e & 7u);
    if (r < M && col < PR) {
#if OXIL_MMA_NEEDS_SCALE
      const float val = sg_out[e] * x_unscale[r];
#else
      const float val = sg_out[e];
#endif
      part[(size_t(sp) * size_t(M) + size_t(r)) * size_t(PR) + size_t(col)] = val;
    }
  }
)";

// Launch 2b: Reduces Split-K partials and fuses `* 0.25 + silu / 2*sigmoid` into `acts` & `inj`.
const std::string kHcDownReduceSiluSrc = R"(
  const uint row = threadgroup_position_in_grid.x * 256u + thread_index_in_threadgroup;
  const uint tok = threadgroup_position_in_grid.y;
  const uint M = uint(params[0]);
  const uint PR = uint(params[1]);
  if (tok >= M || row >= PR) return;
  float raw = 0.0f;
  for (int sp = 0; sp < SPLIT_K; ++sp) {
    raw += part[(size_t(sp) * size_t(M) + size_t(tok)) * size_t(PR) + size_t(row)];
  }
  const float v = float(T(raw * 0.25f));
  const float sig = float(T(1.0f / (1.0f + metal::exp(-v))));
  if (row < uint(R)) {
    acts[size_t(tok) * size_t(R) + size_t(row)] = T(v * sig);
  } else if constexpr (HAS_INJ == 1) {
    inj[size_t(tok) * 4u + size_t(row - uint(R))] = T(2.0f * sig);
  }
)";

// Launch 3: 4-SG, BK=64 BM=8 simdgroup MMA `up_proj` + fused `sigmoid + hc_mix_streams`.
const std::string kHcUpMixMmaSrc = R"(
  constexpr uint HC = 4u;
  constexpr uint R = 256u;
  constexpr uint A_STRIDE = 264u;
  constexpr uint W_STRIDE = 72u;

  const uint M = uint(params[0]);
  const uint H = uint(params[1]);
  const uint tg_y = threadgroup_position_in_grid.y;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup OxilMmaT a_s[8 * A_STRIDE];
  alignas(16) threadgroup OxilMmaT w_s[4 * 8 * W_STRIDE];
  threadgroup float o_s[4 * 64];
  threadgroup OxilMmaT* my_ws = w_s + sg * (8u * W_STRIDE);
  threadgroup float* my_os = o_s + sg * 64u;
#if OXIL_MMA_NEEDS_SCALE
  threadgroup float a_inv[8];
  threadgroup float a_unscale[8];
  {
    const uint ar = tid >> 4u;
    const uint ac4 = (tid & 15u) * 4u;
    float mx = 0.0f;
    if (ar < M) {
      for (uint ch = 0u; ch < 4u; ++ch) {
        const vec<T, 4> av = ((const device vec<T, 4>*)(acts + size_t(ar) * size_t(R) + size_t(ch * 64u + ac4)))[0];
        mx = metal::max(mx, metal::max(metal::max(metal::abs(float(av.x)), metal::abs(float(av.y))),
                                       metal::max(metal::abs(float(av.z)), metal::abs(float(av.w)))));
      }
    }
    mx = oxil_hc_half_simd_max(mx);
    if ((tid & 15u) == 0u) {
      a_inv[ar] = (ar < M && mx > 0.0f) ? (1024.0f / mx) : 0.0f;
      a_unscale[ar] = (ar < M && mx > 0.0f) ? (mx / (1024.0f * 64.0f)) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

  for (uint blk = tid; blk < 512u; blk += 128u) {
    const uint r = blk >> 6u;
    const uint c4 = (blk & 63u) * 4u;
    threadgroup vec<OxilMmaT, 4>* ad =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(a_s + r * A_STRIDE + c4);
    if (r < M) {
      const vec<T, 4> av = ((const device vec<T, 4>*)(acts + size_t(r) * size_t(R) + size_t(c4)))[0];
#if OXIL_MMA_NEEDS_SCALE
      const float ai = a_inv[r];
      ad[0] = vec<OxilMmaT, 4>(
          OxilMmaT(float(av.x) * ai), OxilMmaT(float(av.y) * ai),
          OxilMmaT(float(av.z) * ai), OxilMmaT(float(av.w) * ai));
#else
      ad[0] = vec<OxilMmaT, 4>(
          OxilMmaT(av.x), OxilMmaT(av.y), OxilMmaT(av.z), OxilMmaT(av.w));
#endif
    } else {
      ad[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint h_base = tg_y * 32u + sg * 8u;
  const uint wr_local = lane >> 2u;
  const uint wc16 = lane & 3u;
  constexpr size_t ROW_BYTES = size_t(R) * size_t(BITS_U) / 8u;
  constexpr size_t ROW_GROUPS = size_t(R / uint(GS_U));
  const size_t k_stride = size_t(HC) * size_t(H);

  const uint r0 = lane >> 3u, c0 = lane & 7u;
  const uint r1 = (lane + 32u) >> 3u, c1 = (lane + 32u) & 7u;
  float m0 = 0.0f, m1 = 0.0f;

  for (uint s = 0u; s < HC; ++s) {
    const size_t nj = size_t(s) * size_t(H) + size_t(h_base + wr_local);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (uint ch = 0u; ch < 4u; ++ch) {
      const uint k_base = ch * 64u;
      threadgroup OxilMmaT* dst = my_ws + wr_local * W_STRIDE + wc16 * 16u;
      if (h_base + wr_local < H) {
        const uint g = (k_base + wc16 * 16u) / uint(GS_U);
        const float sc = float(up_s[nj * ROW_GROUPS + size_t(g)]);
        const float bi = float(up_b[nj * ROW_GROUPS + size_t(g)]);
        const device uint8_t* wp = ((const device uint8_t*)up_w)
            + nj * ROW_BYTES + size_t(k_base + wc16 * 16u) * size_t(BITS_U) / 8u;
        oxil_hc_dequant_q16<BITS_U>(wp, sc, bi, dst);
      } else {
        threadgroup vec<OxilMmaT, 4>* d4 = reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(dst);
        d4[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
        d4[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
        d4[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
        d4[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        OxilSgmMat am, wm;
        simdgroup_load(am, a_s + k_base + uint(c) * 8u, A_STRIDE);
        simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, am, wm, acc);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, my_os, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (r0 < M && (h_base + c0) < H) {
      const size_t x_off = size_t(r0) * k_stride + size_t(s) * size_t(H) + size_t(h_base + c0);
#if OXIL_MMA_NEEDS_SCALE
      m0 += oxil_hc_gate_mul<T>(my_os[lane] * a_unscale[r0], xn[x_off]);
#else
      m0 += oxil_hc_gate_mul<T>(my_os[lane], xn[x_off]);
#endif
    }
    if (r1 < M && (h_base + c1) < H) {
      const size_t x_off = size_t(r1) * k_stride + size_t(s) * size_t(H) + size_t(h_base + c1);
#if OXIL_MMA_NEEDS_SCALE
      m1 += oxil_hc_gate_mul<T>(my_os[lane + 32u] * a_unscale[r1], xn[x_off]);
#else
      m1 += oxil_hc_gate_mul<T>(my_os[lane + 32u], xn[x_off]);
#endif
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (r0 < M && (h_base + c0) < H) {
    mixed[size_t(r0) * size_t(H) + size_t(h_base + c0)] = T(m0 * 0.25f);
  }
  if (r1 < M && (h_base + c1) < H) {
    mixed[size_t(r1) * size_t(H) + size_t(h_base + c1)] = T(m1 * 0.25f);
  }
)";

}  // namespace

std::unique_ptr<HcDecodeOut> op_hc_decode_fused_l8(
    const MlxArray& hyper_in, const MlxArray& prev_branch, const MlxArray& prev_inj,
    bool has_write, bool emit_updated_hyper, const MlxArray& hc_norm,
    const MlxArray& down_w, const MlxArray& down_s, const MlxArray& down_b,
    const MlxArray& up_w, const MlxArray& up_s, const MlxArray& up_b,
    std::int32_t hidden_size, std::int32_t lowrank_dim, bool has_inject, float eps,
    rust::Slice<const std::int32_t> qspec) {
  static const auto k_down_f16 = mx::fast::metal_kernel(
      "oxil_hc_mma_down_f16", {"xn", "down_w", "down_s", "down_b", "params"}, {"part"},
      kHcDownMmaSplitKSrc, make_hc_mma_header(false));
  static const auto k_down_bf16 = mx::fast::metal_kernel(
      "oxil_hc_mma_down_bf16", {"xn", "down_w", "down_s", "down_b", "params"}, {"part"},
      kHcDownMmaSplitKSrc, make_hc_mma_header(true));
  static const auto k_red = mx::fast::metal_kernel(
      "oxil_hc_mma_down_reduce", {"part", "params"}, {"acts", "inj"},
      kHcDownReduceSiluSrc);
  static const auto k_up_f16 = mx::fast::metal_kernel(
      "oxil_hc_mma_up_mix_f16", {"acts", "xn", "up_w", "up_s", "up_b", "params"}, {"mixed"},
      kHcUpMixMmaSrc, make_hc_mma_header(false));
  static const auto k_up_bf16 = mx::fast::metal_kernel(
      "oxil_hc_mma_up_mix_bf16", {"acts", "xn", "up_w", "up_s", "up_b", "params"}, {"mixed"},
      kHcUpMixMmaSrc, make_hc_mma_header(true));

  const int bits_d = int(qspec[0]), gs_d = int(qspec[1]);
  const int bits_u = int(qspec[2]), gs_u = int(qspec[3]);
  mx::Dtype dt = hyper_in.inner.dtype();
  int seq_len = hyper_in.inner.shape(1);
  int h = int(hidden_size), r = int(lowrank_dim), k = 4 * h;
  int pr = has_inject ? (r + 4) : r;
  bool emit_y = has_write && emit_updated_hyper;
  // Keep 11-bit `simdgroup_half8x8` for Q6/Q8 weights so 8-bit mantissa precision isn't truncated
  // by 7-bit `bfloat` MMA on Apple9/10; use zero-prescale `simdgroup_bfloat8x8` for <=5-bit weights.
  const bool use_bf16_down = (dt == mx::bfloat16 && bits_d <= 5 && direct_has_metal32_bfloat());
  const bool use_bf16_up = (dt == mx::bfloat16 && bits_u <= 5 && direct_has_metal32_bfloat());

  std::unique_ptr<MlxArray> updated_arr;
  std::unique_ptr<MlxArray> xn_arr;
  if (has_write) {
    auto pair = op_hc_inject_and_norm(hyper_in, prev_branch, prev_inj, hc_norm, eps);
    updated_arr = std::move(pair->first);
    xn_arr = std::move(pair->second);
  } else {
    xn_arr = op_zero_centered_rms_norm_metal(hyper_in, hc_norm, hidden_size, eps);
    updated_arr = std::make_unique<MlxArray>(hyper_in.inner);
  }

  constexpr int kSplitK = 8;
  int inj_len = has_inject ? 4 : 1;
  int down_tgs = (pr + 31) / 32;
  std::int32_t dp_vals[3] = {static_cast<std::int32_t>(seq_len), static_cast<std::int32_t>(pr),
                             static_cast<std::int32_t>(k)};
  mx::array dp_arr(dp_vals, mx::Shape{3}, mx::int32);
  const auto& k_down = use_bf16_down ? k_down_bf16 : k_down_f16;
  auto l2a = k_down(
      {xn_arr->inner, down_w.inner, down_s.inner, down_b.inner, dp_arr},
      {mx::Shape{kSplitK, seq_len, pr}},
      {mx::float32},
      {128, down_tgs, kSplitK},
      {128, 1, 1},
      {{"T", dt}, {"BITS_D", bits_d}, {"GS_D", gs_d}, {"SPLIT_K", kSplitK}},
      std::nullopt, false, {});

  int red_grid_x = ((pr + 255) / 256) * 256;
  auto l2b = k_red(
      {l2a.at(0), dp_arr},
      {mx::Shape{seq_len, r}, mx::Shape{1, seq_len, inj_len}},
      {dt, dt},
      {red_grid_x, seq_len, 1},
      {256, 1, 1},
      {{"T", dt}, {"R", r}, {"HAS_INJ", has_inject ? 1 : 0}, {"SPLIT_K", kSplitK}},
      std::nullopt, false, {});

  int up_tgs = (h + 31) / 32;
  std::int32_t up_vals[2] = {static_cast<std::int32_t>(seq_len), static_cast<std::int32_t>(h)};
  mx::array up_arr(up_vals, mx::Shape{2}, mx::int32);
  const auto& k_up = use_bf16_up ? k_up_bf16 : k_up_f16;
  auto l3 = k_up(
      {l2b.at(0), xn_arr->inner, up_w.inner, up_s.inner, up_b.inner, up_arr},
      {mx::Shape{1, seq_len, h}},
      {dt},
      {128, up_tgs, 1},
      {128, 1, 1},
      {{"T", dt}, {"BITS_U", bits_u}, {"GS_U", gs_u}},
      std::nullopt, false, {});

  auto out = std::make_unique<HcDecodeOut>();
  out->mixed_input = std::make_unique<MlxArray>(std::move(l3.at(0)));
  out->injection_weights = std::make_unique<MlxArray>(std::move(l2b.at(1)));
  out->updated_hyper = emit_y ? std::move(updated_arr) : std::make_unique<MlxArray>(hyper_in.inner);
  return out;
}

}  // namespace oxil::bridge
