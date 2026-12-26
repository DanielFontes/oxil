#pragma once

#include "ggml_dequant.hpp"

#include <string>

namespace oxil::metal {

// Shared model-agnostic GGML decode GEMV (4-row x-reuse `16 rows/TG` for N>=256, `4 rows/TG` for
// narrow N, spill-free `4 rows/TG` branchless `T=4` verify) and split `T=1` / `T=4` contiguous-chunk
// full-bandwidth `lm_head_argmax` kernels.
inline std::string build_ggml_gemv_source(int fixed_type = -1) {
  std::string src = build_ggml_dequant_source(fixed_type, false);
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

inline void ggml_store_y(device uint8_t* y, ulong idx, float v, constant GgmlLinearParams& p) {
  if (p.apply_relu2 != 0u) {
    v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
  }
  if (p.out_f32 != 0u) {
    reinterpret_cast<device float*>(y)[idx] = v;
  } else {
    reinterpret_cast<device ushort*>(y)[idx] = m5_bf16_st(v);
  }
}

// High-occupancy 4-row x-reuse GGML GEMV for T = 1 decode (`16` rows/TG = `4` SGs x `4` rows).
// Grid: {ceil(N / 16), 1, 1}, TG: {128, 1, 1}.
kernel void oxil_ggml_gemv(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device uint8_t* y [[buffer(2)]],
    constant GgmlLinearParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_GGML_SETUP_LUT(p.ggml_type, tid, 128u);

  const uint r0 = tgp * 16u + sg * 4u;
  if (r0 >= p.N) return;
  const uint nr = min(4u, p.N - r0);
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const device uint8_t* w0 = w + ulong(r0) * row_b;
  const device uint8_t* w1 = w0 + ((nr > 1u) ? row_b : 0ULL);
  const device uint8_t* w2 = w0 + ((nr > 2u) ? (2ULL * row_b) : 0ULL);
  const device uint8_t* w3 = w0 + ((nr > 3u) ? (3ULL * row_b) : 0ULL);

  const uint n_b32 = p.K >> 5u;
  const uint l = lane & 3u;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  if (nr == 4u) {
    for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
      const uint k0 = b32 * 32u + l * 8u;
      const float4 x_lo = ggml_ld_x4(x + k0);
      const float4 x_hi = ggml_ld_x4(x + k0 + 4u);
      a0 += ggml_dot8_x1(p.ggml_type, w0, b32, l, tg_lut, tg_signs, x_lo, x_hi);
      a1 += ggml_dot8_x1(p.ggml_type, w1, b32, l, tg_lut, tg_signs, x_lo, x_hi);
      a2 += ggml_dot8_x1(p.ggml_type, w2, b32, l, tg_lut, tg_signs, x_lo, x_hi);
      a3 += ggml_dot8_x1(p.ggml_type, w3, b32, l, tg_lut, tg_signs, x_lo, x_hi);
    }
  } else {
    for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
      const uint k0 = b32 * 32u + l * 8u;
      const float4 x_lo = ggml_ld_x4(x + k0);
      const float4 x_hi = ggml_ld_x4(x + k0 + 4u);
      a0 += ggml_dot8_x1(p.ggml_type, w0, b32, l, tg_lut, tg_signs, x_lo, x_hi);
      if (nr > 1u) a1 += ggml_dot8_x1(p.ggml_type, w1, b32, l, tg_lut, tg_signs, x_lo, x_hi);
      if (nr > 2u) a2 += ggml_dot8_x1(p.ggml_type, w2, b32, l, tg_lut, tg_signs, x_lo, x_hi);
    }
  }

  a0 = simd_sum(a0);
  if (nr > 1u) a1 = simd_sum(a1);
  if (nr > 2u) a2 = simd_sum(a2);
  if (nr > 3u) a3 = simd_sum(a3);

  if (lane == 0u) {
    ggml_store_y(y, ulong(r0), a0, p);
    if (nr > 1u) ggml_store_y(y, ulong(r0 + 1u), a1, p);
    if (nr > 2u) ggml_store_y(y, ulong(r0 + 2u), a2, p);
    if (nr > 3u) ggml_store_y(y, ulong(r0 + 3u), a3, p);
  }
}

// Fine-grained 1-row/SG GGML GEMV (`4` rows/TG) for narrow projections (`N < 256`).
// Grid: {ceil(N / 4), 1, 1}, TG: {128, 1, 1}.
kernel void oxil_ggml_gemv_r1(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device uint8_t* y [[buffer(2)]],
    constant GgmlLinearParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_GGML_SETUP_LUT(p.ggml_type, tid, 128u);

  const uint row = tgp * 4u + sg;
  if (row >= p.N) return;
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const device uint8_t* w_row = w + ulong(row) * row_b;
  const uint n_b32 = p.K >> 5u;
  const uint l = lane & 3u;
  float acc = 0.0f;
  for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
    const uint k0 = b32 * 32u + l * 8u;
    acc += ggml_dot8_x1(p.ggml_type, w_row, b32, l, tg_lut, tg_signs,
                        ggml_ld_x4(x + k0), ggml_ld_x4(x + k0 + 4u));
  }
  acc = simd_sum(acc);
  if (lane == 0u) ggml_store_y(y, ulong(row), acc, p);
}

// Spill-free GGML multi-token GEMV (`4` rows/TG = `1` row/SG, up to `4` tokens/TG-y):
// keeps register pressure < 24 regs/thread (2x higher CU occupancy than 2-row/SG!) with
// direct `ushort4` L1-cached `x` loads and branchless `tc == 4` MTP verify fast path.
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
  OXIL_GGML_SETUP_LUT(p.ggml_type, tid, 128u);

  const uint row = tgp.x * 4u + sg;
  const uint t0 = tgp.y * 4u;
  if (row >= p.N || t0 >= p.T) return;
  const uint tc = min(4u, p.T - t0);

  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const device uint8_t* w_row = w + ulong(row) * row_b;
  const uint n_b32 = p.K >> 5u;
  const uint l = lane & 3u;
  const ulong k_stride = ulong(p.K);
  const device ushort* x_base = x + ulong(t0) * k_stride;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  if (tc == 4u) {
    for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
      float4 w_lo, w_hi;
      ggml_decode_8(p.ggml_type, w_row, b32, l, tg_lut, tg_signs, w_lo, w_hi);
      const uint k0 = b32 * 32u + l * 8u;
      const device ushort* xp = x_base + ulong(k0);
      a0 += dot(w_lo, ggml_ld_x4(xp))                   + dot(w_hi, ggml_ld_x4(xp + 4u));
      a1 += dot(w_lo, ggml_ld_x4(xp + k_stride))        + dot(w_hi, ggml_ld_x4(xp + k_stride + 4u));
      a2 += dot(w_lo, ggml_ld_x4(xp + 2ULL * k_stride)) + dot(w_hi, ggml_ld_x4(xp + 2ULL * k_stride + 4u));
      a3 += dot(w_lo, ggml_ld_x4(xp + 3ULL * k_stride)) + dot(w_hi, ggml_ld_x4(xp + 3ULL * k_stride + 4u));
    }
  } else {
    for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
      float4 w_lo, w_hi;
      ggml_decode_8(p.ggml_type, w_row, b32, l, tg_lut, tg_signs, w_lo, w_hi);
      const uint k0 = b32 * 32u + l * 8u;
      const device ushort* xp = x_base + ulong(k0);
      a0 += dot(w_lo, ggml_ld_x4(xp)) + dot(w_hi, ggml_ld_x4(xp + 4u));
      if (tc > 1u) {
        a1 += dot(w_lo, ggml_ld_x4(xp + k_stride)) + dot(w_hi, ggml_ld_x4(xp + k_stride + 4u));
      }
      if (tc > 2u) {
        a2 += dot(w_lo, ggml_ld_x4(xp + 2ULL * k_stride)) + dot(w_hi, ggml_ld_x4(xp + 2ULL * k_stride + 4u));
      }
    }
  }

  a0 = simd_sum(a0);
  if (tc > 1u) a1 = simd_sum(a1);
  if (tc > 2u) a2 = simd_sum(a2);
  if (tc > 3u) a3 = simd_sum(a3);

  if (lane == 0u) {
    const float vals[4] = {a0, a1, a2, a3};
    for (uint ti = 0u; ti < tc; ++ti) {
      ggml_store_y(y, ulong(t0 + ti) * ulong(p.N) + ulong(row), vals[ti], p);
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

// Dedicated T=1 full-bandwidth GGML `lm_head` + Stage-1 argmax:
// - Contiguous per-TG row chunks (100% sequential L2 stream prefetcher, zero TLB thrashing!)
// - 4-row adjacent `x`-reuse per SG using factored `ggml_dot8_x1` (minimal register pressure!)
// Grid: {n_blocks, 1, 1}, TG: {128, 1, 1}.
kernel void oxil_ggml_lm_head_argmax_t1(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device float* blk_vals [[buffer(2)]],
    device uint* blk_idxs [[buffer(3)]],
    constant GgmlLmHeadArgmaxParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_GGML_SETUP_LUT(p.ggml_type, tid, 128u);

  const uint chunk = ((p.V + p.n_blocks - 1u) / p.n_blocks + 15u) & ~15u;
  const uint v_begin = tgp * chunk;
  const uint v_end = min(p.V, v_begin + chunk);
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const uint n_b32 = p.K >> 5u;
  const uint l = lane & 3u;

  float best_v = -INFINITY;
  uint  best_i = 0u;

  for (uint v0 = v_begin + sg * 4u; v0 < v_end; v0 += 16u) {
    const uint nr = min(4u, v_end - v0);
    const device uint8_t* w0 = w + ulong(v0) * row_b;
    const device uint8_t* w1 = w0 + ((nr > 1u) ? row_b : 0ULL);
    const device uint8_t* w2 = w0 + ((nr > 2u) ? (2ULL * row_b) : 0ULL);
    const device uint8_t* w3 = w0 + ((nr > 3u) ? (3ULL * row_b) : 0ULL);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (nr == 4u) {
      for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
        const uint k0 = b32 * 32u + l * 8u;
        const float4 x_lo = ggml_ld_x4(x + k0);
        const float4 x_hi = ggml_ld_x4(x + k0 + 4u);
        a0 += ggml_dot8_x1(p.ggml_type, w0, b32, l, tg_lut, tg_signs, x_lo, x_hi);
        a1 += ggml_dot8_x1(p.ggml_type, w1, b32, l, tg_lut, tg_signs, x_lo, x_hi);
        a2 += ggml_dot8_x1(p.ggml_type, w2, b32, l, tg_lut, tg_signs, x_lo, x_hi);
        a3 += ggml_dot8_x1(p.ggml_type, w3, b32, l, tg_lut, tg_signs, x_lo, x_hi);
      }
      a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
      if (lane == 0u) {
        if (a0 > best_v) { best_v = a0; best_i = v0; }
        if (a1 > best_v) { best_v = a1; best_i = v0 + 1u; }
        if (a2 > best_v) { best_v = a2; best_i = v0 + 2u; }
        if (a3 > best_v) { best_v = a3; best_i = v0 + 3u; }
      }
    } else {
      for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
        const uint k0 = b32 * 32u + l * 8u;
        const float4 x_lo = ggml_ld_x4(x + k0);
        const float4 x_hi = ggml_ld_x4(x + k0 + 4u);
        a0 += ggml_dot8_x1(p.ggml_type, w0, b32, l, tg_lut, tg_signs, x_lo, x_hi);
        if (nr > 1u) a1 += ggml_dot8_x1(p.ggml_type, w1, b32, l, tg_lut, tg_signs, x_lo, x_hi);
        if (nr > 2u) a2 += ggml_dot8_x1(p.ggml_type, w2, b32, l, tg_lut, tg_signs, x_lo, x_hi);
      }
      a0 = simd_sum(a0);
      if (lane == 0u && a0 > best_v) { best_v = a0; best_i = v0; }
      if (nr > 1u) { a1 = simd_sum(a1); if (lane == 0u && a1 > best_v) { best_v = a1; best_i = v0 + 1u; } }
      if (nr > 2u) { a2 = simd_sum(a2); if (lane == 0u && a2 > best_v) { best_v = a2; best_i = v0 + 2u; } }
    }
  }

  threadgroup float sh_v[4];
  threadgroup uint  sh_i[4];
  if (lane == 0u) { sh_v[sg] = best_v; sh_i[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float bv = sh_v[0]; uint bi = sh_i[0];
    for (uint s = 1u; s < 4u; ++s) {
      if (sh_v[s] > bv) { bv = sh_v[s]; bi = sh_i[s]; }
    }
    blk_vals[tgp] = bv;
    blk_idxs[tgp] = bi;
  }
}

// Dedicated T=2..4 contiguous-chunk GGML `lm_head` + Stage-1 argmax (MTP verify fast path).
// Grid: {n_blocks, 1, 1}, TG: {128, 1, 1}.
kernel void oxil_ggml_lm_head_argmax_t4(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device float* blk_vals [[buffer(2)]],
    device uint* blk_idxs [[buffer(3)]],
    constant GgmlLmHeadArgmaxParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_GGML_SETUP_LUT(p.ggml_type, tid, 128u);

  const uint T = min(p.T, 4u);
  const uint chunk = ((p.V + p.n_blocks - 1u) / p.n_blocks + 3u) & ~3u;
  const uint v_begin = tgp * chunk;
  const uint v_end = min(p.V, v_begin + chunk);
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const uint n_b32 = p.K >> 5u;
  const uint l = lane & 3u;
  const ulong k_stride = ulong(p.K);

  float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint  best_i[4] = {0u, 0u, 0u, 0u};

  if (T == 4u) {
    for (uint v = v_begin + sg; v < v_end; v += 4u) {
      const device uint8_t* w_row = w + ulong(v) * row_b;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
        float4 w_lo, w_hi;
        ggml_decode_8(p.ggml_type, w_row, b32, l, tg_lut, tg_signs, w_lo, w_hi);
        const uint k0 = b32 * 32u + l * 8u;
        const device ushort* xp = x + ulong(k0);
        a0 += dot(w_lo, ggml_ld_x4(xp))                   + dot(w_hi, ggml_ld_x4(xp + 4u));
        a1 += dot(w_lo, ggml_ld_x4(xp + k_stride))        + dot(w_hi, ggml_ld_x4(xp + k_stride + 4u));
        a2 += dot(w_lo, ggml_ld_x4(xp + 2ULL * k_stride)) + dot(w_hi, ggml_ld_x4(xp + 2ULL * k_stride + 4u));
        a3 += dot(w_lo, ggml_ld_x4(xp + 3ULL * k_stride)) + dot(w_hi, ggml_ld_x4(xp + 3ULL * k_stride + 4u));
      }
      a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
      if (lane == 0u) {
        if (a0 > best_v[0]) { best_v[0] = a0; best_i[0] = v; }
        if (a1 > best_v[1]) { best_v[1] = a1; best_i[1] = v; }
        if (a2 > best_v[2]) { best_v[2] = a2; best_i[2] = v; }
        if (a3 > best_v[3]) { best_v[3] = a3; best_i[3] = v; }
      }
    }
  } else {
    for (uint v = v_begin + sg; v < v_end; v += 4u) {
      const device uint8_t* w_row = w + ulong(v) * row_b;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
        float4 w_lo, w_hi;
        ggml_decode_8(p.ggml_type, w_row, b32, l, tg_lut, tg_signs, w_lo, w_hi);
        const uint k0 = b32 * 32u + l * 8u;
        const device ushort* xp = x + ulong(k0);
        a0 += dot(w_lo, ggml_ld_x4(xp)) + dot(w_hi, ggml_ld_x4(xp + 4u));
        if (T > 1u) a1 += dot(w_lo, ggml_ld_x4(xp + k_stride)) + dot(w_hi, ggml_ld_x4(xp + k_stride + 4u));
        if (T > 2u) a2 += dot(w_lo, ggml_ld_x4(xp + 2ULL * k_stride)) + dot(w_hi, ggml_ld_x4(xp + 2ULL * k_stride + 4u));
      }
      a0 = simd_sum(a0);
      if (lane == 0u && a0 > best_v[0]) { best_v[0] = a0; best_i[0] = v; }
      if (T > 1u) { a1 = simd_sum(a1); if (lane == 0u && a1 > best_v[1]) { best_v[1] = a1; best_i[1] = v; } }
      if (T > 2u) { a2 = simd_sum(a2); if (lane == 0u && a2 > best_v[2]) { best_v[2] = a2; best_i[2] = v; } }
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
