#pragma once

#include <string>

namespace oxil::metal {

// Clean-room Apple7/8/9 Metal 3.1/3.2 Q4 single-dispatch multi-projection (`multi4`, <= 19 slots)
// and Apple9 M=3..8 2-acc/SG fused SwiGLU/GeGLU (`BM=8, BN=32, BK=64`).
// 100% MTLMathModeFast safe: normal-range `| 0x64006400u - 1024.0h` / `| 0x43004300u - 128.0bf`.
inline std::string build_qgemm_m3_multi_source(bool use_bf16_mma, int gs) {
  std::string src = "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n";
  src += "#define OXIL_GS " + std::to_string(gs) + "\n";
  if (use_bf16_mma) {
    src += R"(
#define OXIL_USE_BF16_HW 1
using OxilStorageT = ushort; using OxilMmaT = bfloat; using OxilSgmMat = simdgroup_bfloat8x8;
inline float oxil_ld16(ushort v, bool f16) { return f16 ? float(as_type<half>(v)) : float(as_type<bfloat>(v)); }
inline ushort oxil_st16(float v, bool f16) { return f16 ? as_type<ushort>(half(metal::clamp(v, -65504.0f, 65504.0f))) : as_type<ushort>(bfloat(v)); }
)";
  } else {
    src += R"(
#define OXIL_USE_BF16_HW 0
using OxilStorageT = ushort; using OxilMmaT = half; using OxilSgmMat = simdgroup_half8x8;
inline float oxil_ld16(ushort v, bool f16) { return f16 ? float(as_type<half>(v)) : as_type<float>(uint32_t(v) << 16u); }
inline ushort oxil_st16(float v, bool f16) {
  if (f16) return as_type<ushort>(half(metal::clamp(v, -65504.0f, 65504.0f)));
  if (((as_type<uint32_t>(v) & 0x7FFFFFFFu) > 0x7F800000u)) return 0x7FC0u;
  uint32_t u = as_type<uint32_t>(v); u += 0x7FFFu + ((u >> 16u) & 1u); return ushort(u >> 16u);
}
)";
  }

  src += R"(
struct QgemmParams { uint M, N, K, group_size, bits, prefix_rows, tail_start, flags, y_stride, y_col_off, pad0, pad1; };
struct QgemmMulti4Params { uint M, K, group_size, flags; uint N[4]; uint tile_end[4]; };
inline uint4 oxil_ld_u4_a8(const device uint8_t* p) { const device uint2* q = (const device uint2*)p; return uint4(q[0], q[1]); }

inline void oxil_dequant16_q4_u2(uint2 wv, float sf_raw, float bf_raw, threadgroup vec<OxilMmaT, 4>* dst) {
  const uint32_t ws[2] = {wv.x, wv.y};
#if !OXIL_USE_BF16_HW
  const half sc = half(sf_raw * 64.0f), bi = half(bf_raw * 64.0f);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t u = ws[h];
    const half2 w04 = fma(as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w15 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w26 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w37 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
    dst[h * 2 + 0] = half4(w04.x, w15.x, w26.x, w37.x);
    dst[h * 2 + 1] = half4(w04.y, w15.y, w26.y, w37.y);
  }
#else
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t u = ws[h];
    const bfloat2 q04 = as_type<bfloat2>((u & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q15 = as_type<bfloat2>(((u >> 4u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q26 = as_type<bfloat2>(((u >> 8u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q37 = as_type<bfloat2>(((u >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    dst[h * 2 + 0] = bfloat4(fma(float4(q04.x, q15.x, q26.x, q37.x), sf_raw, bf_raw));
    dst[h * 2 + 1] = bfloat4(fma(float4(q04.y, q15.y, q26.y, q37.y), sf_raw, bf_raw));
  }
#endif
}

inline vec<OxilMmaT, 4> oxil_m3m_ld_x4(
    const device OxilMmaT* x_in, uint row, uint M, uint K, uint col, bool x_f16) {
#if OXIL_USE_BF16_HW
  if (row >= M) return bfloat4(0.0bf);
  const ushort4 xv = reinterpret_cast<const device ushort4*>(
      reinterpret_cast<const device ushort*>(x_in) + size_t(row) * size_t(K) + size_t(col))[0];
  return x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
#else
  (void)x_f16;
  return (row < M)
      ? reinterpret_cast<const device half4*>(x_in + size_t(row) * size_t(K) + size_t(col))[0]
      : half4(0.0h);
#endif
}

inline void oxil_m3m_deq32(
    const device uint8_t* wp, const device OxilStorageT* sp, const device OxilStorageT* bp,
    uint g, bool w_f16, bool ok, threadgroup vec<OxilMmaT, 4>* wd) {
  if (ok) {
    const uint4 wv = oxil_ld_u4_a8(wp);
    const float sf = oxil_ld16(sp[g], w_f16), bf = oxil_ld16(bp[g], w_f16);
    oxil_dequant16_q4_u2(wv.xy, sf, bf, wd);
    oxil_dequant16_q4_u2(wv.zw, sf, bf, wd + 4u);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) wd[i] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
  }
}

inline float oxil_swiglu_act(float g, float u, bool use_gelu) {
  if (use_gelu) {
    if (g > 10.0f) return g * u;
    if (g < -10.0f) return 0.0f;
    const float gc = metal::clamp(g, -10.0f, 10.0f);
    const float inner = metal::clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -20.0f, 20.0f);
    return 0.5f * g * (1.0f + metal::precise::tanh(inner)) * u;
  }
  const float e = metal::precise::exp(-metal::abs(g));
  const float sig = (g >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
  return g * sig * u;
}

// N-partitioned single-dispatch for 4 uniform Q4 projections (`Q|AttnGate|K|V`, 19 buffer slots).
// Exact 3-TG/core (`W_STRIDE=68, X_STRIDE=BM`) `Y^T = W * X^T` body with unconditional
// `threadgroup_barrier` before `my_ws` reuse!
template <uint BM>
inline void oxil_qgemm_q4_multi4_yt_impl(
    const device OxilMmaT* x_in, const device float* x_unscale,
    const device uint8_t* w, const device OxilStorageT* scales, const device OxilStorageT* biases,
    device OxilStorageT* y, uint cur_N, uint local_tile, constant QgemmMulti4Params& p,
    uint m_tile, uint sg, uint lane, threadgroup OxilMmaT* x_s, threadgroup OxilMmaT* sg_w) {
  constexpr uint W_STRIDE = 68u, X_STRIDE = BM, MT = BM >> 3u;
  const uint m_base = m_tile * BM;
  if (m_base >= p.M) return;
  const uint m_lo = min(BM, p.M - m_base);
  const uint n_sg0 = local_tile * 64u + sg * 16u;
  const uint tid = sg * 32u + lane;
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr0 = tid >> 4u, xc4 = (tid & 15u) * 4u;
  const uint r_loc = lane >> 1u, c32 = lane & 1u;
  const uint out_r = n_sg0 + r_loc;
  const bool ok = (out_r < cur_N);
  const size_t w_row_bytes = size_t(p.K) >> 1u, n_groups = size_t(p.K / uint(OXIL_GS));
  const size_t r_off = size_t(ok ? out_r : 0u);
  const device uint8_t* wp = w + r_off * w_row_bytes + size_t(c32) * 16u;
  const device OxilStorageT* sp = scales + r_off * n_groups, *bp = biases + r_off * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c32 * 32u);

  const bool x_f16 = ((p.flags & 1u) != 0u), w_f16 = ((p.flags & 2u) != 0u), y_f16 = ((p.flags & 4u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc0[MT], acc1[MT];
#pragma unroll
  for (uint mp = 0u; mp < MT; ++mp) {
    acc0[mp] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[mp] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  uint buf = 0u;

  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
#pragma unroll
    for (uint mp = 0u; mp < MT; ++mp) {
      const uint xr = mp * 8u + xr0;
      const vec<OxilMmaT, 4> h = oxil_m3m_ld_x4(x_in, m_base + xr, p.M, p.K, k_base + xc4, x_f16);
      cur_xs[(xc4 + 0u) * X_STRIDE + xr] = h.x; cur_xs[(xc4 + 1u) * X_STRIDE + xr] = h.y;
      cur_xs[(xc4 + 2u) * X_STRIDE + xr] = h.z; cur_xs[(xc4 + 3u) * X_STRIDE + xr] = h.w;
    }
    oxil_m3m_deq32(wp, sp, bp, (k_base + c32 * 32u) >> G_SHIFT, w_f16, ok, wd);
    wp += 32u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat wm0, wm1;
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
#pragma unroll
      for (uint mp = 0u; mp < MT; ++mp) {
        OxilSgmMat xm;
        simdgroup_load(xm, cur_xs + uint(c) * 8u * X_STRIDE + mp * 8u, X_STRIDE);
        simdgroup_multiply_accumulate(acc0[mp], wm0, xm, acc0[mp]);
        simdgroup_multiply_accumulate(acc1[mp], wm1, xm, acc1[mp]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
#pragma unroll
  for (uint mp = 0u; mp < MT; ++mp) {
    simdgroup_store(acc0[mp], out_s + mp * 64u, 8u);
    simdgroup_store(acc1[mp], out_s + (MT + mp) * 64u, 8u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint ni = e >> 3u, mj = e & 7u;
#pragma unroll
    for (uint mp = 0u; mp < MT; ++mp) {
      const uint m_loc = mp * 8u + mj;
      if (m_loc < m_lo) {
#if OXIL_USE_BF16_HW
        const float u0 = 1.0f;
#else
        const float u0 = x_unscale[m_base + m_loc];
#endif
        const size_t row_off = size_t(m_base + m_loc) * size_t(cur_N);
        if (n_sg0 + 0u + ni < cur_N) y[row_off + size_t(n_sg0 + 0u + ni)] = oxil_st16(out_s[mp * 64u + e] * u0, y_f16);
        if (n_sg0 + 8u + ni < cur_N) y[row_off + size_t(n_sg0 + 8u + ni)] = oxil_st16(out_s[(MT + mp) * 64u + e] * u0, y_f16);
      }
    }
  }
}

#define OXIL_MULTI4_YT_KERNEL(NAME, BM)                                                         \
kernel void NAME(                                                                               \
    const device OxilMmaT* x_in [[buffer(0)]], const device float* x_unscale [[buffer(1)]],     \
    const device uint8_t* w0 [[buffer(2)]], const device OxilStorageT* s0 [[buffer(3)]],        \
    const device OxilStorageT* b0 [[buffer(4)]], const device uint8_t* w1 [[buffer(5)]],        \
    const device OxilStorageT* s1 [[buffer(6)]], const device OxilStorageT* b1 [[buffer(7)]],   \
    const device uint8_t* w2 [[buffer(8)]], const device OxilStorageT* s2 [[buffer(9)]],        \
    const device OxilStorageT* b2 [[buffer(10)]], const device uint8_t* w3 [[buffer(11)]],      \
    const device OxilStorageT* s3 [[buffer(12)]], const device OxilStorageT* b3 [[buffer(13)]], \
    device OxilStorageT* y0 [[buffer(14)]], device OxilStorageT* y1 [[buffer(15)]],             \
    device OxilStorageT* y2 [[buffer(16)]], device OxilStorageT* y3 [[buffer(17)]],             \
    constant QgemmMulti4Params& p [[buffer(18)]], uint2 tgp [[threadgroup_position_in_grid]],   \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {      \
  uint id, local_tile;                                                                          \
  if (tgp.y < p.tile_end[0]) { id = 0u; local_tile = tgp.y; }                                   \
  else if (tgp.y < p.tile_end[1]) { id = 1u; local_tile = tgp.y - p.tile_end[0]; }              \
  else if (tgp.y < p.tile_end[2]) { id = 2u; local_tile = tgp.y - p.tile_end[1]; }              \
  else if (tgp.y < p.tile_end[3]) { id = 3u; local_tile = tgp.y - p.tile_end[2]; }              \
  else return;                                                                                  \
  const device uint8_t* w = (id == 0u) ? w0 : ((id == 1u) ? w1 : ((id == 2u) ? w2 : w3));       \
  const device OxilStorageT* s = (id == 0u) ? s0 : ((id == 1u) ? s1 : ((id == 2u) ? s2 : s3));  \
  const device OxilStorageT* b = (id == 0u) ? b0 : ((id == 1u) ? b1 : ((id == 2u) ? b2 : b3));  \
  device OxilStorageT* y = (id == 0u) ? y0 : ((id == 1u) ? y1 : ((id == 2u) ? y2 : y3));        \
  alignas(16) threadgroup OxilMmaT x_s[2 * 64 * (BM)];                                          \
  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * 68];                                           \
  oxil_qgemm_q4_multi4_yt_impl<(BM)>(                                                           \
      x_in, x_unscale, w, s, b, y, p.N[id], local_tile, p, tgp.x, sg, lane, x_s, sg_w);         \
}

OXIL_MULTI4_YT_KERNEL(oxil_qgemm_q4_multi4_yt_m8_n64, 8u)
OXIL_MULTI4_YT_KERNEL(oxil_qgemm_q4_multi4_yt_m16_n64, 16u)
#undef OXIL_MULTI4_YT_KERNEL

// Apple9 M=3..8 Fused `gate + up + SiLU/GELU` (`BM=8, BN=32, BK=64`, ONLY 2 accs/SG -> 3 TGs/core!).
kernel void oxil_qgemm_q4_yt_m8_n32_swiglu(
    const device OxilMmaT* x_in [[buffer(0)]], const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w_gate [[buffer(2)]], const device OxilStorageT* s_gate [[buffer(3)]],
    const device OxilStorageT* b_gate [[buffer(4)]], const device uint8_t* w_up [[buffer(5)]],
    const device OxilStorageT* s_up [[buffer(6)]], const device OxilStorageT* b_up [[buffer(7)]],
    device OxilStorageT* y [[buffer(8)]], constant QgemmParams& p [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint W_STRIDE = 68u, X_STRIDE = 8u;
  const uint m_base = tgp.x * 8u;
  if (m_base >= p.M) return;
  const uint m_lo = min(8u, p.M - m_base);
  const uint n_sg0 = tgp.y * 32u + sg * 8u;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup OxilMmaT x_s[2 * 64 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr = tid >> 4u, xc4 = (tid & 15u) * 4u;
  const uint is_up = lane >> 4u, r_loc = (lane & 15u) >> 1u, c32 = lane & 1u;
  const uint out_r = n_sg0 + r_loc;
  const bool ok = (out_r < p.N);
  const size_t w_row_bytes = size_t(p.K) >> 1u, n_groups = size_t(p.K / uint(OXIL_GS)), r_off = size_t(ok ? out_r : 0u);
  const device uint8_t* wp = (is_up ? w_up : w_gate) + r_off * w_row_bytes + size_t(c32) * 16u;
  const device OxilStorageT* sp = (is_up ? s_up : s_gate) + r_off * n_groups;
  const device OxilStorageT* bp = (is_up ? b_up : b_gate) + r_off * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + (is_up * 8u + r_loc) * W_STRIDE + c32 * 32u);

  const bool x_f16 = ((p.flags & 1u) != 0u), w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u), use_gelu = ((p.flags & 8u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint buf = 0u;

  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
    const vec<OxilMmaT, 4> h = oxil_m3m_ld_x4(x_in, m_base + xr, p.M, p.K, k_base + xc4, x_f16);
    cur_xs[(xc4 + 0u) * X_STRIDE + xr] = h.x; cur_xs[(xc4 + 1u) * X_STRIDE + xr] = h.y;
    cur_xs[(xc4 + 2u) * X_STRIDE + xr] = h.z; cur_xs[(xc4 + 3u) * X_STRIDE + xr] = h.w;
    oxil_m3m_deq32(wp, sp, bp, (k_base + c32 * 32u) >> G_SHIFT, w_f16, ok, wd);
    wp += 32u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wg, wu;
      simdgroup_load(xm, cur_xs + uint(c) * 8u * X_STRIDE, X_STRIDE);
      simdgroup_load(wg, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wu, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc_g, wg, xm, acc_g);
      simdgroup_multiply_accumulate(acc_u, wu, xm, acc_u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc_g, out_s + 0u, 8u);
  simdgroup_store(acc_u, out_s + 64u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N), y_col_off = size_t(p.y_col_off);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint ni = e >> 3u, mj = e & 7u;
    if (mj < m_lo && n_sg0 + ni < p.N) {
#if OXIL_USE_BF16_HW
      const float u0 = 1.0f;
#else
      const float u0 = x_unscale[m_base + mj];
#endif
      const float v = oxil_swiglu_act(out_s[e] * u0, out_s[64u + e] * u0, use_gelu);
      y[size_t(m_base + mj) * y_stride + y_col_off + size_t(n_sg0 + ni)] = oxil_st16(v, y_f16);
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
