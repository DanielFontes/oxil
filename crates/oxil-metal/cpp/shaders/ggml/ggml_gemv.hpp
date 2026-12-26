#pragma once

#include "ggml_dequant.hpp"

#include <string>

namespace oxil::metal {

// Shared model-agnostic GGML decode GEMV (T=1, T=1..15) and fused full-vocab lm_head argmax
// kernels reading zero-copy mmap'd GGML blocks directly with threadgroup SRAM codebook caching.
inline std::string build_ggml_gemv_source() {
  std::string src = build_ggml_dequant_source();
  src += R"(
struct GgmlLinearParams {
  uint T;
  uint N;
  uint K;
  uint ggml_type;
  uint apply_relu2;
  uint out_f32;
  float clamp_scale;
  float inv_clamp_scale;
};

// Direct zero-copy GGML GEMV for T = 1 decode (`4` rows/TG = `128` threads = `4` SGs).
// Grid: {ceil(N / 4), 1, 1}, TG: {128, 1, 1}.
kernel void oxil_ggml_gemv(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device uint8_t* y [[buffer(2)]],
    constant GgmlLinearParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_lut[2048];
  ggml_load_tg_lut(p.ggml_type, tid, 128u, tg_lut);

  const uint row = tgp * 4u + sg;
  if (row >= p.N) return;
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const device uint8_t* w_row = w + ulong(row) * row_b;
  const uint n_b32 = p.K >> 5u;
  const uint l = lane & 3u;
  float acc = 0.0f;

  for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
    float4 w_lo, w_hi;
    ggml_decode_8(p.ggml_type, w_row, b32, l, tg_lut, w_lo, w_hi);
    const uint k0 = b32 * 32u + l * 8u;
    const float4 x_lo = m5_bf16x4_ld(m5_ld_ushort4_safe(x + k0));
    const float4 x_hi = m5_bf16x4_ld(m5_ld_ushort4_safe(x + k0 + 4u));
    acc += dot(w_lo, x_lo) + dot(w_hi, x_hi);
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    if (p.apply_relu2 != 0u) {
      acc = m5_clamped_relu2(acc, p.clamp_scale, p.inv_clamp_scale);
    }
    if (p.out_f32 != 0u) {
      reinterpret_cast<device float*>(y)[row] = acc;
    } else {
      reinterpret_cast<device ushort*>(y)[row] = m5_bf16_st(acc);
    }
  }
}

// Direct zero-copy GGML multi-token GEMV (`4` rows/TG x up to `4` tokens/TG-y):
// loads each GGML weight block ONCE and reuses it across up to 4 tokens in registers!
// Grid: {ceil(N / 4), ceil(T / 4), 1}, TG: {128, 1, 1}.
kernel void oxil_ggml_gemv_t4(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device uint8_t* y [[buffer(2)]],
    constant GgmlLinearParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_lut[2048];
  ggml_load_tg_lut(p.ggml_type, tid, 128u, tg_lut);

  const uint row = tgp.x * 4u + sg;
  const uint t0 = tgp.y * 4u;
  if (row >= p.N || t0 >= p.T) return;
  const uint tc = min(4u, p.T - t0);

  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const device uint8_t* w_row = w + ulong(row) * row_b;
  const uint n_b32 = p.K >> 5u;
  const uint l = lane & 3u;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
    float4 w_lo, w_hi;
    ggml_decode_8(p.ggml_type, w_row, b32, l, tg_lut, w_lo, w_hi);
    const uint k0 = b32 * 32u + l * 8u;
    const device ushort* xp0 = x + ulong(t0) * ulong(p.K) + ulong(k0);
    acc0 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xp0)))
          + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xp0 + 4u)));
    if (tc > 1u) {
      const device ushort* xp1 = xp0 + ulong(p.K);
      acc1 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xp1)))
            + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xp1 + 4u)));
    }
    if (tc > 2u) {
      const device ushort* xp2 = xp0 + 2ULL * ulong(p.K);
      acc2 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xp2)))
            + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xp2 + 4u)));
    }
    if (tc > 3u) {
      const device ushort* xp3 = xp0 + 3ULL * ulong(p.K);
      acc3 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xp3)))
            + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xp3 + 4u)));
    }
  }
  acc0 = simd_sum(acc0);
  if (tc > 1u) acc1 = simd_sum(acc1);
  if (tc > 2u) acc2 = simd_sum(acc2);
  if (tc > 3u) acc3 = simd_sum(acc3);

  if (lane == 0u) {
    float vals[4] = {acc0, acc1, acc2, acc3};
    for (uint ti = 0u; ti < tc; ++ti) {
      float v = vals[ti];
      if (p.apply_relu2 != 0u) v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
      const ulong out_idx = ulong(t0 + ti) * ulong(p.N) + ulong(row);
      if (p.out_f32 != 0u) {
        reinterpret_cast<device float*>(y)[out_idx] = v;
      } else {
        reinterpret_cast<device ushort*>(y)[out_idx] = m5_bf16_st(v);
      }
    }
  }
}

struct GgmlLmHeadArgmaxParams {
  uint T;
  uint V;
  uint K;
  uint n_blocks;
  uint ggml_type;
  uint pad0;
};

// Fused zero-copy GGML `lm_head` + Stage-1 argmax (`256` TGs x `128` threads, `T = 1..4`):
// caches the GGML codebook ONCE in SRAM per TG across ~1024 vocab rows!
// Grid: {n_blocks, 1, 1}, TG: {128, 1, 1}.
kernel void oxil_ggml_lm_head_argmax(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device float* blk_vals [[buffer(2)]],
    device uint* blk_idxs [[buffer(3)]],
    constant GgmlLmHeadArgmaxParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_lut[2048];
  ggml_load_tg_lut(p.ggml_type, tid, 128u, tg_lut);

  const uint T = min(p.T, 4u);
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const uint n_b32 = p.K >> 5u;
  const uint l = lane & 3u;
  const uint stride = p.n_blocks * 4u;

  float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint  best_i[4] = {0u, 0u, 0u, 0u};

  for (uint v = tgp * 4u + sg; v < p.V; v += stride) {
    const device uint8_t* w_row = w + ulong(v) * row_b;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
      float4 w_lo, w_hi;
      ggml_decode_8(p.ggml_type, w_row, b32, l, tg_lut, w_lo, w_hi);
      const uint k0 = b32 * 32u + l * 8u;
      const device ushort* xp = x + ulong(k0);
      a0 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xp)))
          + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xp + 4u)));
      if (T > 1u) {
        const device ushort* xp1 = xp + ulong(p.K);
        a1 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xp1)))
            + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xp1 + 4u)));
      }
      if (T > 2u) {
        const device ushort* xp2 = xp + 2ULL * ulong(p.K);
        a2 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xp2)))
            + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xp2 + 4u)));
      }
      if (T > 3u) {
        const device ushort* xp3 = xp + 3ULL * ulong(p.K);
        a3 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xp3)))
            + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xp3 + 4u)));
      }
    }
    a0 = simd_sum(a0);
    if (lane == 0u && a0 > best_v[0]) { best_v[0] = a0; best_i[0] = v; }
    if (T > 1u) {
      a1 = simd_sum(a1);
      if (lane == 0u && a1 > best_v[1]) { best_v[1] = a1; best_i[1] = v; }
    }
    if (T > 2u) {
      a2 = simd_sum(a2);
      if (lane == 0u && a2 > best_v[2]) { best_v[2] = a2; best_i[2] = v; }
    }
    if (T > 3u) {
      a3 = simd_sum(a3);
      if (lane == 0u && a3 > best_v[3]) { best_v[3] = a3; best_i[3] = v; }
    }
  }

  threadgroup float sh_v[4][4];
  threadgroup uint  sh_i[4][4];
  if (lane == 0u) {
    for (uint ti = 0u; ti < T; ++ti) {
      sh_v[ti][sg] = best_v[ti];
      sh_i[ti][sg] = best_i[ti];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < T) {
    float bv = sh_v[tid][0];
    uint bi = sh_i[tid][0];
    for (uint s = 1u; s < 4u; ++s) {
      if (sh_v[tid][s] > bv) { bv = sh_v[tid][s]; bi = sh_i[tid][s]; }
    }
    const ulong idx = ulong(tid) * ulong(p.n_blocks) + ulong(tgp);
    blk_vals[idx] = bv;
    blk_idxs[idx] = bi;
  }
}
)";
  return src;
}

}  // namespace oxil::metal
