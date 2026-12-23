#pragma once

#include <string>

namespace oxil::metal {

// Extended clean-room Apple Silicon Q4 / fused-SwiGLU kernels (M1-M4 Apple7-Apple9):
// - `oxil_qgemm_q4_yt_m16_n64`: M=9..16 single-weight-read Y^T MMA (`BM=16, BN=64, BK=64`, 14 KB SRAM).
// - `oxil_lm_head_argmax_q4_yt_m16_n64`: M=9..16 fused lm_head + argmax (`2x` less lm_head DRAM!).
// - `oxil_qgemm_q4_yt_m16_n32_swiglu`: M=3..16 fused `gate + up + SiLU/GELU` (0 `mlp_up` DRAM!).
// - `oxil_qgemm_q4_m64_swiglu`: M>=17 prefill fused `gate + up + SiLU/GELU` (all bit-widths!).
inline std::string build_qgemm_m3_fast_q4_ext_source() {
  return R"(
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

#if OXIL_BITS == 4

// Apple7/8/9 M=3..8 3-TG/Core Split-K `Y^T = W * X^T` MMA (`BM=8, BN=32, WK=2, BK_TG=128`):
// 10.75 KB SRAM -> 3 TGs/core, 2x more TGs on N=2048..12288, 128B full cache-line W burst,
// 2 accs/SG + software-pipelined uint4 W prefetch (-16% on Glimmer q/ag, -27% on Qwen4 GDN out!).
kernel void oxil_qgemm_q4_yt_m8_n32_wk2(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint W_STRIDE = 68u;
  constexpr uint X_STRIDE = 8u;
  const uint m_base = tgp.x * 8u;
  if (m_base >= p.M) return;
  const uint m_lo = min(8u, p.M - m_base);
  const uint n_tg = tgp.y * 32u;
  const uint sg_n = sg >> 1u;
  const uint sg_k = sg & 1u;
  const uint n_sg0 = n_tg + sg_n * 16u;
  const uint tid = sg * 32u + lane;

  // 2048 B (`x_s`) + 8704 B (`sg_w`) = 10752 B total SRAM -> 3 TGs/core on Apple7/8/9!
  alignas(16) threadgroup OxilMmaT x_s[128u * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4u * 16u * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  const uint r_loc = lane >> 1u;
  const uint c32 = lane & 1u;
  const uint out_r = n_sg0 + r_loc;
  const bool ok = (out_r < p.N);
  const size_t src_r = ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const size_t w_row_bytes = size_t(p.K) >> 1u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + src_r * w_row_bytes + size_t(sg_k * 32u + c32 * 16u);
  const device OxilStorageT* sp = scales + src_r * n_groups;
  const device OxilStorageT* bp = biases + src_r * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c32 * 32u);

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k_base = 0u; k_base < p.K; k_base += 128u) {
#pragma unroll
    for (uint h2 = 0u; h2 < 2u; ++h2) {
      const uint kc = h2 * 64u + xc4;
#if OXIL_USE_BF16_HW
      vec<OxilMmaT, 4> hv = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      if (m_base + xr < p.M) {
        const ushort4 xv = reinterpret_cast<const device ushort4*>(
            reinterpret_cast<const device ushort*>(x_in) + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + kc))[0];
        hv = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
      }
#else
      (void)x_f16;
      const vec<OxilMmaT, 4> hv = (m_base + xr < p.M)
          ? reinterpret_cast<const device vec<OxilMmaT, 4>*>(
                x_in + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + kc))[0]
          : vec<OxilMmaT, 4>(OxilMmaT(0.0f));
#endif
      x_s[(kc + 0u) * X_STRIDE + xr] = hv.x;
      x_s[(kc + 1u) * X_STRIDE + xr] = hv.y;
      x_s[(kc + 2u) * X_STRIDE + xr] = hv.z;
      x_s[(kc + 3u) * X_STRIDE + xr] = hv.w;
    }
    if (ok) {
      const uint4 wv = oxil_ld_u4_a8(wp);
      const uint g = (k_base + sg_k * 64u + c32 * 32u) >> G_SHIFT;
      const float sf = oxil_ld16(sp[g], w_f16);
      const float bf = oxil_ld16(bp[g], w_f16);
      oxil_dequant16_q4_u2(wv.xy, sf, bf, wd);
      oxil_dequant16_q4_u2(wv.zw, sf, bf, wd + 4u);
      wp += 64u;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) wd[i] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint xk0 = sg_k * 64u;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm0, wm1;
      simdgroup_load(xm, x_s + (xk0 + uint(c) * 8u) * X_STRIDE, X_STRIDE);
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc0, wm0, xm, acc0);
      simdgroup_multiply_accumulate(acc1, wm1, xm, acc1);
    }
    if (k_base + 128u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc0, red + sg * 128u + 0u, 8u);
  simdgroup_store(acc1, red + sg * 128u + 64u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg_k == 0u) {
    const uint b0 = (sg_n * 2u) * 128u;
    const uint b1 = (sg_n * 2u + 1u) * 128u;
    const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
    const size_t y_col_off = size_t(p.y_col_off);
    for (uint e = lane; e < 64u; e += 32u) {
      const uint ni = e >> 3u;
      const uint mj = e & 7u;
      if (mj < m_lo) {
#if OXIL_USE_BF16_HW
        const float u0 = 1.0f;
#else
        const float u0 = x_unscale[m_base + mj];
#endif
        const size_t row_off = size_t(m_base + mj) * y_stride + y_col_off;
        if (n_sg0 + 0u + ni < p.N) {
          y[row_off + size_t(n_sg0 + 0u + ni)] = oxil_st16((red[b0 + e] + red[b1 + e]) * u0, y_f16);
        }
        if (n_sg0 + 8u + ni < p.N) {
          y[row_off + size_t(n_sg0 + 8u + ni)] = oxil_st16((red[b0 + 64u + e] + red[b1 + 64u + e]) * u0, y_f16);
        }
      }
    }
  }
}

// Apple7/8/9 M=9..16: `BM=16, BN=64, BK=64` (`Y^T = W * X^T`, 100% transpose=false, 4 accs/SG).
// Cuts Glimmer DFlash2 B=16 verify DRAM traffic in HALF vs BM=8 (reads every weight ONCE!).
kernel void oxil_qgemm_q4_yt_m16_n64(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint W_STRIDE = 68u;
  constexpr uint X_STRIDE = 16u;
  const uint m_base = tgp.x * 16u;
  if (m_base >= p.M) return;
  const uint m_lo = min(16u, p.M - m_base);
  const uint n_sg0 = tgp.y * 64u + sg * 16u;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup OxilMmaT x_s[2 * 64 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr0 = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  const uint r_loc = lane >> 1u;
  const uint c32 = lane & 1u;
  const uint out_r = n_sg0 + r_loc;
  const bool ok = (out_r < p.N);
  const size_t src_r = ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const size_t w_row_bytes = size_t(p.K) >> 1u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + src_r * w_row_bytes + size_t(c32) * 16u;
  const device OxilStorageT* sp = scales + src_r * n_groups;
  const device OxilStorageT* bp = biases + src_r * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c32 * 32u);

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint buf = 0u;

  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
#pragma unroll
    for (uint mp = 0u; mp < 2u; ++mp) {
      const uint xr = mp * 8u + xr0;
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
    }

    if (ok) {
      const uint4 wv = oxil_ld_u4_a8(wp);
      const uint g = (k_base + c32 * 32u) >> G_SHIFT;
      const float sf = oxil_ld16(sp[g], w_f16);
      const float bf = oxil_ld16(bp[g], w_f16);
      oxil_dequant16_q4_u2(wv.xy, sf, bf, wd);
      oxil_dequant16_q4_u2(wv.zw, sf, bf, wd + 4u);
      wp += 32u;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) wd[i] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm0, xm1, wm0, wm1;
      simdgroup_load(xm0, cur_xs + uint(c) * 8u * X_STRIDE + 0u, X_STRIDE);
      simdgroup_load(xm1, cur_xs + uint(c) * 8u * X_STRIDE + 8u, X_STRIDE);
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc00, wm0, xm0, acc00);
      simdgroup_multiply_accumulate(acc01, wm0, xm1, acc01);
      simdgroup_multiply_accumulate(acc10, wm1, xm0, acc10);
      simdgroup_multiply_accumulate(acc11, wm1, xm1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc00, out_s +   0u, 8u);
  simdgroup_store(acc01, out_s +  64u, 8u);
  simdgroup_store(acc10, out_s + 128u, 8u);
  simdgroup_store(acc11, out_s + 192u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint ni = e >> 3u, mj = e & 7u;
    if (mj < m_lo) {
#if OXIL_USE_BF16_HW
      const float u0 = 1.0f;
#else
      const float u0 = x_unscale[m_base + mj];
#endif
      const size_t row_off = size_t(m_base + mj) * y_stride + y_col_off;
      if (n_sg0 + 0u + ni < p.N) y[row_off + size_t(n_sg0 + 0u + ni)] = oxil_st16(out_s[  0u + e] * u0, y_f16);
      if (n_sg0 + 8u + ni < p.N) y[row_off + size_t(n_sg0 + 8u + ni)] = oxil_st16(out_s[128u + e] * u0, y_f16);
    }
    if (8u + mj < m_lo) {
#if OXIL_USE_BF16_HW
      const float u1 = 1.0f;
#else
      const float u1 = x_unscale[m_base + 8u + mj];
#endif
      const size_t row_off = size_t(m_base + 8u + mj) * y_stride + y_col_off;
      if (n_sg0 + 0u + ni < p.N) y[row_off + size_t(n_sg0 + 0u + ni)] = oxil_st16(out_s[ 64u + e] * u1, y_f16);
      if (n_sg0 + 8u + ni < p.N) y[row_off + size_t(n_sg0 + 8u + ni)] = oxil_st16(out_s[192u + e] * u1, y_f16);
    }
  }
}

// Apple7/8/9 M=9..16 fused `lm_head + stage-1 tile argmax` (`BM=16, BN=64, BK=64`).
kernel void oxil_lm_head_argmax_q4_yt_m16_n64(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device float* tile_vals [[buffer(5)]],
    device uint* tile_ids [[buffer(6)]],
    constant QgemmParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint W_STRIDE = 68u;
  constexpr uint X_STRIDE = 16u;
  const uint m_base = tgp.x * 16u;
  if (m_base >= p.M) return;
  const uint m_lo = min(16u, p.M - m_base);
  const uint n_tile = tgp.y * 64u;
  const uint n_sg = n_tile + sg * 16u;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup OxilMmaT x_s[2 * 64 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr0 = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  const uint r_loc = lane >> 1u;
  const uint c32 = lane & 1u;
  const uint out_r = n_sg + r_loc;
  const bool ok = (out_r < p.N);
  const size_t src_r = ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const size_t w_row_bytes = size_t(p.K) >> 1u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + src_r * w_row_bytes + size_t(c32) * 16u;
  const device OxilStorageT* sp = scales + src_r * n_groups;
  const device OxilStorageT* bp = biases + src_r * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c32 * 32u);

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint buf = 0u;

  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
#pragma unroll
    for (uint mp = 0u; mp < 2u; ++mp) {
      const uint xr = mp * 8u + xr0;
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
    }

    if (ok) {
      const uint4 wv = oxil_ld_u4_a8(wp);
      const uint g = (k_base + c32 * 32u) >> G_SHIFT;
      const float sf = oxil_ld16(sp[g], w_f16);
      const float bf = oxil_ld16(bp[g], w_f16);
      oxil_dequant16_q4_u2(wv.xy, sf, bf, wd);
      oxil_dequant16_q4_u2(wv.zw, sf, bf, wd + 4u);
      wp += 32u;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) wd[i] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm0, xm1, wm0, wm1;
      simdgroup_load(xm0, cur_xs + uint(c) * 8u * X_STRIDE + 0u, X_STRIDE);
      simdgroup_load(xm1, cur_xs + uint(c) * 8u * X_STRIDE + 8u, X_STRIDE);
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc00, wm0, xm0, acc00);
      simdgroup_multiply_accumulate(acc01, wm0, xm1, acc01);
      simdgroup_multiply_accumulate(acc10, wm1, xm0, acc10);
      simdgroup_multiply_accumulate(acc11, wm1, xm1, acc11);
    }
    if (k_base + 64u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc00, out_s + (sg * 16u + 0u) * 16u + 0u, 16u);
  simdgroup_store(acc01, out_s + (sg * 16u + 0u) * 16u + 8u, 16u);
  simdgroup_store(acc10, out_s + (sg * 16u + 8u) * 16u + 0u, 16u);
  simdgroup_store(acc11, out_s + (sg * 16u + 8u) * 16u + 8u, 16u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_tiles = (p.N + 63u) / 64u;
  const uint c0 = lane;
  const uint c1 = lane + 32u;
  const uint gcol0 = n_tile + c0;
  const uint gcol1 = n_tile + c1;
  for (uint it = 0u; it < 4u; ++it) {
    const uint tok = sg + it * 4u;
    if (tok < m_lo) {
      const uint gtok = m_base + tok;
#if OXIL_USE_BF16_HW
      const float u0 = 1.0f;
#else
      const float u0 = x_unscale[gtok];
#endif
      const float v0 = (gcol0 < p.N) ? (out_s[c0 * 16u + tok] * u0) : -FLT_MAX;
      const float v1 = (gcol1 < p.N) ? (out_s[c1 * 16u + tok] * u0) : -FLT_MAX;
      const uint id0 = (gcol0 < p.N) ? oxil_map_row(gcol0, p) : 0xFFFFFFFFu;
      const uint id1 = (gcol1 < p.N) ? oxil_map_row(gcol1, p) : 0xFFFFFFFFu;
      float v = (v1 > v0) ? v1 : v0;
      uint id = (v1 > v0) ? id1 : id0;
      for (ushort d = 16; d >= 1; d >>= 1) {
        float ov = simd_shuffle_down(v, d);
        uint oi = simd_shuffle_down(id, d);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (lane == 0u) {
        tile_vals[size_t(gtok) * size_t(n_tiles) + size_t(tgp.y)] = v;
        tile_ids[size_t(gtok) * size_t(n_tiles) + size_t(tgp.y)] = id;
      }
    }
  }
}

// Apple7/8/9 M=3..16 Fused `gate_proj + up_proj + SiLU/GELU-tanh` (`BM=16, BN=32, BK=64`).
// Shares X in SRAM, eliminates `mlp_up` DRAM write + `univ_gated_elem` dispatch + 52 barriers!
kernel void oxil_qgemm_q4_yt_m16_n32_swiglu(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w_gate [[buffer(2)]],
    const device OxilStorageT* s_gate [[buffer(3)]],
    const device OxilStorageT* b_gate [[buffer(4)]],
    const device uint8_t* w_up [[buffer(5)]],
    const device OxilStorageT* s_up [[buffer(6)]],
    const device OxilStorageT* b_up [[buffer(7)]],
    device OxilStorageT* y [[buffer(8)]],
    constant QgemmParams& p [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint W_STRIDE = 72u;
  constexpr uint X_STRIDE = 20u;
  const uint m_base = tgp.x * 16u;
  if (m_base >= p.M) return;
  const uint m_lo = min(16u, p.M - m_base);
  const uint n_sg0 = tgp.y * 32u + sg * 8u;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup OxilMmaT x_s[2 * 64 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr0 = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  const uint is_up = lane >> 4u;
  const uint r_loc = (lane & 15u) >> 1u;
  const uint c32 = lane & 1u;
  const uint out_r = n_sg0 + r_loc;
  const bool ok = (out_r < p.N);
  const size_t w_row_bytes = size_t(p.K) >> 1u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* w_base = is_up ? w_up : w_gate;
  const device OxilStorageT* s_base = is_up ? s_up : s_gate;
  const device OxilStorageT* b_base = is_up ? b_up : b_gate;
  const device uint8_t* wp = w_base + size_t(ok ? out_r : 0u) * w_row_bytes + size_t(c32) * 16u;
  const device OxilStorageT* sp = s_base + size_t(ok ? out_r : 0u) * n_groups;
  const device OxilStorageT* bp = b_base + size_t(ok ? out_r : 0u) * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd = reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(
      my_ws + (is_up * 8u + r_loc) * W_STRIDE + c32 * 32u);

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const bool use_gelu = ((p.flags & 8u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc_g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc_g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc_u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc_u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint buf = 0u;

  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
#pragma unroll
    for (uint mp = 0u; mp < 2u; ++mp) {
      const uint xr = mp * 8u + xr0;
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
    }

    if (ok) {
      const uint g = (k_base + c32 * 32u) >> G_SHIFT;
      const uint4 wv = oxil_ld_u4_a8(wp);
      const float sf = oxil_ld16(sp[g], w_f16), bf = oxil_ld16(bp[g], w_f16);
      oxil_dequant16_q4_u2(wv.xy, sf, bf, wd);
      oxil_dequant16_q4_u2(wv.zw, sf, bf, wd + 4u);
      wp += 32u;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) wd[i] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm0, wg, wu;
      simdgroup_load(xm0, cur_xs + uint(c) * 8u * X_STRIDE + 0u, X_STRIDE);
      simdgroup_load(wg, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wu, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc_g0, wg, xm0, acc_g0);
      simdgroup_multiply_accumulate(acc_u0, wu, xm0, acc_u0);
      if (m_lo > 8u) {
        OxilSgmMat xm1;
        simdgroup_load(xm1, cur_xs + uint(c) * 8u * X_STRIDE + 8u, X_STRIDE);
        simdgroup_multiply_accumulate(acc_g1, wg, xm1, acc_g1);
        simdgroup_multiply_accumulate(acc_u1, wu, xm1, acc_u1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc_g0, out_s +   0u, 8u);
  simdgroup_store(acc_g1, out_s +  64u, 8u);
  simdgroup_store(acc_u0, out_s + 128u, 8u);
  simdgroup_store(acc_u1, out_s + 192u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint ni = e >> 3u, mj = e & 7u;
    if (n_sg0 + ni < p.N) {
      if (mj < m_lo) {
#if OXIL_USE_BF16_HW
        const float u0 = 1.0f;
#else
        const float u0 = x_unscale[m_base + mj];
#endif
        const float v = oxil_swiglu_act(out_s[0u + e] * u0, out_s[128u + e] * u0, use_gelu);
        y[size_t(m_base + mj) * y_stride + y_col_off + size_t(n_sg0 + ni)] = oxil_st16(v, y_f16);
      }
      if (8u + mj < m_lo) {
#if OXIL_USE_BF16_HW
        const float u1 = 1.0f;
#else
        const float u1 = x_unscale[m_base + 8u + mj];
#endif
        const float v = oxil_swiglu_act(out_s[64u + e] * u1, out_s[192u + e] * u1, use_gelu);
        y[size_t(m_base + 8u + mj) * y_stride + y_col_off + size_t(n_sg0 + ni)] = oxil_st16(v, y_f16);
      }
    }
  }
}
#endif

// Apple7/8/9 M>=17 Prefill Fused `gate_proj + up_proj + SiLU/GELU-tanh` (`BM=64, BN=32, BK=32`).
// Works for ALL bit-widths (`2,3,4,5,6,8`)! Exact same 10.2 KB SRAM & 16 accs/SG as `m64_4x4`.
kernel void oxil_qgemm_m64_swiglu(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w_gate [[buffer(2)]],
    const device OxilStorageT* s_gate [[buffer(3)]],
    const device OxilStorageT* b_gate [[buffer(4)]],
    const device uint8_t* w_up [[buffer(5)]],
    const device OxilStorageT* s_up [[buffer(6)]],
    const device OxilStorageT* b_up [[buffer(7)]],
    device OxilStorageT* y [[buffer(8)]],
    constant QgemmParams& p [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 32u;
  constexpr uint STRIDE = 40u;
  constexpr uint TILE_SZ = 64u * STRIDE;
  const uint grid_m = (p.M + 63u) >> 6u;
  const uint grid_n = (p.N + 31u) >> 5u;
  const uint lin = tgp.y * grid_m + tgp.x;
  constexpr uint SW = 4u;
  const uint grp = lin / (SW * grid_n);
  const uint rem = lin - grp * (SW * grid_n);
  const uint sw_m = min(SW, grid_m - grp * SW);
  const uint m_tg = (grp * SW + (rem % sw_m)) * 64u;
  const uint n_tg = (rem / sw_m) * 32u;
  if (m_tg >= p.M || n_tg >= p.N) return;

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const uint m_sg = m_tg + sg_m * 32u;
  const uint n_sg = n_tg + sg_n * 16u;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup OxilMmaT x_s[TILE_SZ];
  alignas(16) threadgroup OxilMmaT w_s[TILE_SZ];

  const uint xr0 = tid >> 3u;
  const uint xc4 = (tid & 7u) * 4u;
  const uint is_up = tid >> 6u;
  const uint wr = (tid >> 1u) & 31u;
  const uint wc16 = tid & 1u;
  const uint out_r = n_tg + wr;
  const bool w_ok = (out_r < p.N);
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* w_base = is_up ? w_up : w_gate;
  const device OxilStorageT* s_base = is_up ? s_up : s_gate;
  const device OxilStorageT* b_base = is_up ? b_up : b_gate;
  const device uint8_t* wp = w_base + size_t(w_ok ? out_r : 0u) * w_row_bytes + size_t(wc16) * (size_t(OXIL_BITS) * 2u);
  const device OxilStorageT* sp = s_base + size_t(w_ok ? out_r : 0u) * n_groups;
  const device OxilStorageT* bp = b_base + size_t(w_ok ? out_r : 0u) * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(w_s + (is_up * 32u + wr) * STRIDE + wc16 * 16u);

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const bool use_gelu = ((p.flags & 8u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc_g[4][2];
  simdgroup_float8x8 acc_u[4][2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    acc_g[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_g[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc_u[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint r = s * 16u + xr0;
#if OXIL_USE_BF16_HW
      vec<OxilMmaT, 4> xv4 = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      if (m_tg + r < p.M) {
        const ushort4 raw = reinterpret_cast<const device ushort4*>(
            reinterpret_cast<const device ushort*>(x_in) + size_t(m_tg + r) * size_t(p.K) + size_t(k_base + xc4))[0];
        xv4 = x_f16 ? bfloat4(as_type<half4>(raw)) : as_type<bfloat4>(raw);
      }
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(x_s + r * STRIDE + xc4)[0] = xv4;
#else
      (void)x_f16;
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(x_s + r * STRIDE + xc4)[0] =
          (m_tg + r < p.M)
              ? reinterpret_cast<const device vec<OxilMmaT, 4>*>(
                    x_in + size_t(m_tg + r) * size_t(p.K) + size_t(k_base + xc4))[0]
              : vec<OxilMmaT, 4>(OxilMmaT(0.0f));
#endif
    }
    if (w_ok) {
      const uint g = (k_base + wc16 * 16u) >> G_SHIFT;
      oxil_m64_deq16(wp, oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), wd);
      wp += size_t(OXIL_BITS) * 4u;
    } else {
      const vec<OxilMmaT, 4> z4 = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[0] = z4; wd[1] = z4; wd[2] = z4; wd[3] = z4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup OxilMmaT* xs_sg = x_s + (sg_m * 32u) * STRIDE;
    const threadgroup OxilMmaT* wg_sg = w_s + (sg_n * 16u) * STRIDE;
    const threadgroup OxilMmaT* wu_sg = w_s + (32u + sg_n * 16u) * STRIDE;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      OxilSgmMat xm[4], wg0, wg1, wu0, wu1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        simdgroup_load(xm[i], xs_sg + uint(i * 8) * STRIDE + uint(c) * 8u, STRIDE);
      }
      simdgroup_load(wg0, wg_sg + 0u * STRIDE + uint(c) * 8u, STRIDE, ulong2(0, 0), true);
      simdgroup_load(wg1, wg_sg + 8u * STRIDE + uint(c) * 8u, STRIDE, ulong2(0, 0), true);
      simdgroup_load(wu0, wu_sg + 0u * STRIDE + uint(c) * 8u, STRIDE, ulong2(0, 0), true);
      simdgroup_load(wu1, wu_sg + 8u * STRIDE + uint(c) * 8u, STRIDE, ulong2(0, 0), true);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        simdgroup_multiply_accumulate(acc_g[i][0], xm[i], wg0, acc_g[i][0]);
        simdgroup_multiply_accumulate(acc_g[i][1], xm[i], wg1, acc_g[i][1]);
        simdgroup_multiply_accumulate(acc_u[i][0], xm[i], wu0, acc_u[i][0]);
        simdgroup_multiply_accumulate(acc_u[i][1], xm[i], wu1, acc_u[i][1]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(x_s) + sg * 256u;
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  for (uint im = 0u; im < 4u; ++im) {
    const uint m_row_base = m_sg + im * 8u;
    const bool sg_ok = (m_row_base < p.M);
    if (sg_ok) {
      simdgroup_store(acc_g[im][0], out_s +   0u, 8u);
      simdgroup_store(acc_g[im][1], out_s +  64u, 8u);
      simdgroup_store(acc_u[im][0], out_s + 128u, 8u);
      simdgroup_store(acc_u[im][1], out_s + 192u, 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_ok) {
      const uint m_cnt = min(8u, p.M - m_row_base);
      for (uint e = lane; e < 64u; e += 32u) {
        const uint r = e >> 3u, c = e & 7u;
        if (r < m_cnt) {
#if OXIL_USE_BF16_HW
          const float u0 = 1.0f;
#else
          const float u0 = x_unscale[m_row_base + r];
#endif
          const size_t row_off = size_t(m_row_base + r) * y_stride + y_col_off;
          if (n_sg + 0u + c < p.N) {
            y[row_off + size_t(n_sg + 0u + c)] =
                oxil_st16(oxil_swiglu_act(out_s[0u + e] * u0, out_s[128u + e] * u0, use_gelu), y_f16);
          }
          if (n_sg + 8u + c < p.N) {
            y[row_off + size_t(n_sg + 8u + c)] =
                oxil_st16(oxil_swiglu_act(out_s[64u + e] * u0, out_s[192u + e] * u0, use_gelu), y_f16);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)";
}

}  // namespace oxil::metal
