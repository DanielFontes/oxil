#pragma once
#include "qgemm_m3.hpp"
#include "qgemm_m4_nax.hpp"

namespace oxil::metal {
// Appended to the Q4/Q6/Q8 shader library. Each projection keeps its own
// mmap-backed weights, scales and biases. No packed copy of the model.
inline constexpr const char* kUnivFusion = R"(
#if OXIL_FUSION_NAX
using FusionT = bfloat;
#else
using FusionT = OxilMmaT;
template <bool SwiGLU, bool Wide>
inline void oxil_yt_tile(
    const device OxilMmaT* x_in, const device float* x_unscale,
    const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    device ushort* y, constant QgemmParams& p, uint2 tgp, uint sg, uint lane,
    threadgroup OxilMmaT* x_s, threadgroup OxilMmaT* sg_w) {
  constexpr uint W_STRIDE = 72u;
  constexpr uint X_STRIDE = Wide ? 20u : 12u;
  const uint m_base = tgp.x * 8u;
  if (m_base >= p.M) return;
  const uint m_lo = min(8u, p.M - m_base);
  const uint n_sg0 = SwiGLU ? tgp.y * 32u + (sg & 1u) * 16u : tgp.y * 64u + sg * 16u;
  const uint tid = sg * 32u + lane;

  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  const uint r_loc = lane >> 1u;
  const uint c32 = lane & 1u;
  const uint out_r = n_sg0 + r_loc;
  const bool ok = (out_r < p.N);
  const size_t src_r = ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const size_t w_row_bytes = size_t(p.K) * OXIL_BITS / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + src_r * w_row_bytes + size_t(c32) * (4u * OXIL_BITS);
  const device OxilStorageT* sp = scales + src_r * n_groups;
  const device OxilStorageT* bp = biases + src_r * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c32 * 32u);

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u);

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint buf = 0u;

  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
#if OXIL_USE_BF16_HW
    vec<OxilMmaT, 4> h = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    if (m_base + xr < p.M) {
      const ushort4 xv = reinterpret_cast<const device ushort4*>(
          reinterpret_cast<const device ushort*>(x_in) + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
      h = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
    }
#else
    (void)x_f16;
    const vec<OxilMmaT, 4> h = (m_base + xr < p.M)
        ? reinterpret_cast<const device vec<OxilMmaT, 4>*>(
              x_in + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + xc4))[0]
        : vec<OxilMmaT, 4>(OxilMmaT(0.0f));
#endif
    cur_xs[(xc4 + 0u) * X_STRIDE + xr] = h.x;
    cur_xs[(xc4 + 1u) * X_STRIDE + xr] = h.y;
    cur_xs[(xc4 + 2u) * X_STRIDE + xr] = h.z;
    cur_xs[(xc4 + 3u) * X_STRIDE + xr] = h.w;
    if constexpr (Wide) {
      for (uint j = 0; j < 4u; ++j)
        cur_xs[(xc4 + j) * X_STRIDE + 8u + xr] = xr + 8u < p.M
            ? x_in[size_t(xr + 8u) * p.K + k_base + xc4 + j] : OxilMmaT(0.0f);
    }

    if (ok) {
      const uint g = (k_base + c32 * 32u) >> G_SHIFT;
      const float sf = oxil_ld16(sp[g], w_f16), bf = oxil_ld16(bp[g], w_f16);
#if OXIL_BITS == 4
      const uint4 wv = oxil_ld_u4_a8(wp);
      oxil_dequant16_q4_u2(wv.xy, sf, bf, wd);
      oxil_dequant16_q4_u2(wv.zw, sf, bf, wd + 4u);
#else
      oxil_dequant16_fast(wp, sf, bf, wd);
      oxil_dequant16_fast(wp + 2u * OXIL_BITS, sf, bf, wd + 4u);
#endif
      wp += 8u * OXIL_BITS;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) wd[i] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm0, wm1;
      simdgroup_load(xm, cur_xs + uint(c) * 8u * X_STRIDE, X_STRIDE);
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc0, wm0, xm, acc0);
      simdgroup_multiply_accumulate(acc1, wm1, xm, acc1);
      if constexpr (Wide) {
        simdgroup_load(xm, cur_xs + uint(c) * 8u * X_STRIDE + 8u, X_STRIDE);
        simdgroup_multiply_accumulate(acc2, wm0, xm, acc2);
        simdgroup_multiply_accumulate(acc3, wm1, xm, acc3);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc0, out_s + 0u, 8u);
  simdgroup_store(acc1, out_s + 64u, 8u);
  if constexpr (Wide) {
    simdgroup_store(acc2, out_s + 128u, 8u);
    simdgroup_store(acc3, out_s + 192u, 8u);
  }
  if constexpr (SwiGLU) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 2u) return;
    threadgroup float* up = reinterpret_cast<threadgroup float*>(my_ws + 32u * W_STRIDE);
    for (uint e = lane; e < (Wide ? 256u : 128u); e += 32u) {
      const uint r = m_base + (e & 7u) + (e / 128u) * 8u, col = n_sg0 + ((e >> 3u) & 15u);
      if (r >= p.M || col >= p.N) continue;
#if OXIL_USE_BF16_HW
      const float scale = 1.0f;
#else
      const float scale = x_unscale[r];
#endif
      const float a = oxil_ld16(oxil_st16(out_s[e] * scale, false), false);
      const float b = oxil_ld16(oxil_st16(up[e] * scale, false), false);
      const float z = metal::precise::exp(-abs(a));
      const float sig = a >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
      y[size_t(r) * p.N + col] = oxil_st16((a * sig) * b, false);
    }
    return;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  if constexpr (Wide) {
    for (uint e = lane; e < 128u; e += 32u)
      if ((e & 7u) + 8u < p.M) y[size_t((e & 7u) + 8u) * p.N + n_sg0 + e / 8u] = oxil_st16(out_s[128u + e], false);
  }
  for (uint e = lane; e < 64u; e += 32u) {
    const uint ni = e >> 3u, mj = e & 7u;
    if (mj < m_lo) {
#if OXIL_USE_BF16_HW
      const float u0 = 1.0f;
#else
      const float u0 = x_unscale[m_base + mj];
#endif
      const size_t row_off = size_t(m_base + mj) * y_stride + y_col_off;
      if (n_sg0 + 0u + ni < p.N) y[row_off + size_t(n_sg0 + 0u + ni)] = oxil_st16(out_s[0u + e] * u0, y_f16);
      if (n_sg0 + 8u + ni < p.N) y[row_off + size_t(n_sg0 + 8u + ni)] = oxil_st16(out_s[64u + e] * u0, y_f16);
    }
  }
}


#endif
kernel void univ_fused_affine(
    device FusionT* x [[buffer(0)]], const device float* scale [[buffer(1)]],
    constant QgemmParams* params [[buffer(2)]],
    const device uchar* w0 [[buffer(3)]], const device ushort* s0 [[buffer(4)]],
    const device ushort* b0 [[buffer(5)]], device ushort* y0 [[buffer(6)]],
    const device uchar* w1 [[buffer(7)]], const device ushort* s1 [[buffer(8)]],
    const device ushort* b1 [[buffer(9)]], device ushort* y1 [[buffer(10)]],
    const device uchar* w2 [[buffer(11)]], const device ushort* s2 [[buffer(12)]],
    const device ushort* b2 [[buffer(13)]], device ushort* y2 [[buffer(14)]],
    const device uchar* w3 [[buffer(15)]], const device ushort* s3 [[buffer(16)]],
    const device ushort* b3 [[buffer(17)]], device ushort* y3 [[buffer(18)]],
    uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint slot = 0u;
#if OXIL_FUSION_GLU
  // Two 32-column halves of the same tile, paired before the BF16 store.
  slot = tid / 64u;
#else
  while (slot < 3u && tile.y >= params[slot].N / 64u) {
    tile.y -= params[slot].N / 64u;
    ++slot;
  }
#endif
  const device uchar* w = slot == 0 ? w0 : slot == 1 ? w1 : slot == 2 ? w2 : w3;
  const device ushort* s = slot == 0 ? s0 : slot == 1 ? s1 : slot == 2 ? s2 : s3;
  const device ushort* b = slot == 0 ? b0 : slot == 1 ? b1 : slot == 2 ? b2 : b3;
  device ushort* y = slot == 0 ? y0 : slot == 1 ? y1 : slot == 2 ? y2 : y3;
  constant QgemmParams& p = params[OXIL_FUSION_GLU ? 0u : slot];
#if OXIL_FUSION_NAX
  alignas(16) threadgroup bfloat wb0[64 * 72], wb1[64 * 72];
  qgemm_q468_nax_impl<bfloat, OXIL_FUSION_BITS, OXIL_FUSION_TM, OXIL_FUSION_GLU>(
      x, w, s, b, y, p, tile, tid, wb0, wb1);
#else
  alignas(16) threadgroup OxilMmaT xs[2 * 64 * (OXIL_FUSION_TM + 4)], ws[4 * 16 * 72];
  oxil_yt_tile<OXIL_FUSION_GLU, OXIL_FUSION_TM == 16>(x, scale, w, s, b, y, p, tile, sg, lane, xs, ws);
#endif
}
)";

inline std::string build_univ_fusion_source(bool nax, bool bf, bool glu, unsigned tm,
                                            unsigned gs, unsigned bits) {
  std::string src = nax ? kQgemmM4NaxSource : build_qgemm_m3_source(bf, int(bits), int(gs));
  src += "\n#define OXIL_FUSION_NAX " + std::to_string(nax) +
         "\n#define OXIL_FUSION_BITS " + std::to_string(bits) +
         "\n#define OXIL_FUSION_GLU " + std::to_string(glu) +
         "\n#define OXIL_FUSION_TM " + std::to_string(tm) + "\n";
  return src + kUnivFusion;
}
}  // namespace oxil::metal
