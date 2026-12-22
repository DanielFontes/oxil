#pragma once

#include <string>

namespace oxil::metal {

// High-bandwidth single-weight-read M=2 QMV & fused M=2 lm_head+argmax kernels (Qwen4 MTP-only!).
// Reads each quantized weight word ONCE from DRAM and accumulates dot products for BOTH input
// tokens (x0, x1) in registers — halving DRAM weight traffic across 2/3/4/6/8-bit affine layers!
inline std::string build_qgemm_m3_qmv_m2_source() {
  return R"(
#if OXIL_BITS == 2 || OXIL_BITS == 3 || OXIL_BITS == 4 || OXIL_BITS == 6 || OXIL_BITS == 8
inline void oxil_qmv_dot32_pair_m2(
    const device uint8_t* wp0, const device uint8_t* wp1,
    const device ushort4* xp0, const device ushort4* xp1, bool x_f16,
    float sc0, float bi0, float sc1, float bi1,
    thread float& a00, thread float& a10, thread float& a01, thread float& a11) {
  float q00 = 0.0f, q10 = 0.0f, q01 = 0.0f, q11 = 0.0f;
  float xs0 = 0.0f, xs1 = 0.0f;
#if OXIL_BITS == 4
  const uint4 wv0 = ((const device uint4*)wp0)[0], wv1 = ((const device uint4*)wp1)[0];
  const uint32_t wa[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
  const uint32_t wb[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t a = wa[j], b = wb[j];
    const half2 a04 = as_type<half2>((a & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 a15 = as_type<half2>(((a >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 a26 = as_type<half2>(((a >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 a37 = as_type<half2>(((a >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const float4 fa0 = float4(a04.x, a15.x, a26.x, a37.x), fa1 = float4(a04.y, a15.y, a26.y, a37.y);
    const half2 b04 = as_type<half2>((b & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 b15 = as_type<half2>(((b >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 b26 = as_type<half2>(((b >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const half2 b37 = as_type<half2>(((b >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    const float4 fb0 = float4(b04.x, b15.x, b26.x, b37.x), fb1 = float4(b04.y, b15.y, b26.y, b37.y);
    {
      const float4 v0 = oxil_ld16x4(xp0[j * 2], x_f16), v1 = oxil_ld16x4(xp0[j * 2 + 1], x_f16);
      const float4 sv = v0 + v1; xs0 += (sv.x + sv.y) + (sv.z + sv.w);
      q00 += dot(v0, fa0) + dot(v1, fa1);
      q10 += dot(v0, fb0) + dot(v1, fb1);
    }
    {
      const float4 v0 = oxil_ld16x4(xp1[j * 2], x_f16), v1 = oxil_ld16x4(xp1[j * 2 + 1], x_f16);
      const float4 sv = v0 + v1; xs1 += (sv.x + sv.y) + (sv.z + sv.w);
      q01 += dot(v0, fa0) + dot(v1, fa1);
      q11 += dot(v0, fb0) + dot(v1, fb1);
    }
  }
#elif OXIL_BITS == 8
  const device uint4* ua = (const device uint4*)wp0;
  const device uint4* ub = (const device uint4*)wp1;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 wa = ua[h], wb = ub[h];
    const float4 a0 = float4(as_type<uchar4>(wa.x)), a1 = float4(as_type<uchar4>(wa.y));
    const float4 a2 = float4(as_type<uchar4>(wa.z)), a3 = float4(as_type<uchar4>(wa.w));
    const float4 b0 = float4(as_type<uchar4>(wb.x)), b1 = float4(as_type<uchar4>(wb.y));
    const float4 b2 = float4(as_type<uchar4>(wb.z)), b3 = float4(as_type<uchar4>(wb.w));
    {
      const float4 v0 = oxil_ld16x4(xp0[h * 4 + 0], x_f16), v1 = oxil_ld16x4(xp0[h * 4 + 1], x_f16);
      const float4 v2 = oxil_ld16x4(xp0[h * 4 + 2], x_f16), v3 = oxil_ld16x4(xp0[h * 4 + 3], x_f16);
      const float4 sv = (v0 + v1) + (v2 + v3); xs0 += (sv.x + sv.y) + (sv.z + sv.w);
      q00 += (dot(a0, v0) + dot(a1, v1)) + (dot(a2, v2) + dot(a3, v3));
      q10 += (dot(b0, v0) + dot(b1, v1)) + (dot(b2, v2) + dot(b3, v3));
    }
    {
      const float4 v0 = oxil_ld16x4(xp1[h * 4 + 0], x_f16), v1 = oxil_ld16x4(xp1[h * 4 + 1], x_f16);
      const float4 v2 = oxil_ld16x4(xp1[h * 4 + 2], x_f16), v3 = oxil_ld16x4(xp1[h * 4 + 3], x_f16);
      const float4 sv = (v0 + v1) + (v2 + v3); xs1 += (sv.x + sv.y) + (sv.z + sv.w);
      q01 += (dot(a0, v0) + dot(a1, v1)) + (dot(a2, v2) + dot(a3, v3));
      q11 += (dot(b0, v0) + dot(b1, v1)) + (dot(b2, v2) + dot(b3, v3));
    }
  }
#elif OXIL_BITS == 6
  constexpr float4 kS6 = float4(1.0f, 1.0f / 64.0f, 1.0f / 4096.0f, 1.0f / 262144.0f);
  const device uint32_t* ua = (const device uint32_t*)wp0;
  const device uint32_t* ub = (const device uint32_t*)wp1;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t a0 = ua[h * 3], a1 = ua[h * 3 + 1], a2 = ua[h * 3 + 2];
    const uint32_t b0 = ub[h * 3], b1 = ub[h * 3 + 1], b2 = ub[h * 3 + 2];
    const uint32_t ta[4] = {a0, (a0 >> 24u) | (a1 << 8u), (a1 >> 16u) | (a2 << 16u), a2 >> 8u};
    const uint32_t tb[4] = {b0, (b0 >> 24u) | (b1 << 8u), (b1 >> 16u) | (b2 << 16u), b2 >> 8u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t t0 = ta[i], t1 = tb[i];
      const float4 fa = float4(float(t0 & 0x3Fu), float(t0 & 0xFC0u), float(t0 & 0x3F000u), float(t0 & 0xFC0000u));
      const float4 fb = float4(float(t1 & 0x3Fu), float(t1 & 0xFC0u), float(t1 & 0x3F000u), float(t1 & 0xFC0000u));
      const float4 v0 = oxil_ld16x4(xp0[h * 4 + i], x_f16);
      xs0 += (v0.x + v0.y) + (v0.z + v0.w);
      const float4 p0 = v0 * kS6;
      q00 += dot(p0, fa); q10 += dot(p0, fb);
      const float4 v1 = oxil_ld16x4(xp1[h * 4 + i], x_f16);
      xs1 += (v1.x + v1.y) + (v1.z + v1.w);
      const float4 p1 = v1 * kS6;
      q01 += dot(p1, fa); q11 += dot(p1, fb);
    }
  }
#elif OXIL_BITS == 3
  constexpr float4 kS3 = float4(1.0f, 1.0f / 8.0f, 1.0f / 64.0f, 1.0f / 512.0f);
  const device uint32_t* ua = (const device uint32_t*)wp0;
  const device uint32_t* ub = (const device uint32_t*)wp1;
  const uint32_t a0w = ua[0], a1w = ua[1], a2w = ua[2], b0w = ub[0], b1w = ub[1], b2w = ub[2];
  const uint32_t wa[4] = {a0w, (a0w >> 24u) | ((a1w & 0xFFFFu) << 8u), (a1w >> 16u) | ((a2w & 0xFFu) << 16u), a2w >> 8u};
  const uint32_t wb[4] = {b0w, (b0w >> 24u) | ((b1w & 0xFFFFu) << 8u), (b1w >> 16u) | ((b2w & 0xFFu) << 16u), b2w >> 8u};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t a_lo = wa[j], a_hi = a_lo >> 12u, b_lo = wb[j], b_hi = b_lo >> 12u;
    const float4 fa0 = float4(float(a_lo & 0x007u), float(a_lo & 0x038u), float(a_lo & 0x1C0u), float(a_lo & 0xE00u));
    const float4 fa1 = float4(float(a_hi & 0x007u), float(a_hi & 0x038u), float(a_hi & 0x1C0u), float(a_hi & 0xE00u));
    const float4 fb0 = float4(float(b_lo & 0x007u), float(b_lo & 0x038u), float(b_lo & 0x1C0u), float(b_lo & 0xE00u));
    const float4 fb1 = float4(float(b_hi & 0x007u), float(b_hi & 0x038u), float(b_hi & 0x1C0u), float(b_hi & 0xE00u));
    {
      const float4 v0 = oxil_ld16x4(xp0[j * 2], x_f16), v1 = oxil_ld16x4(xp0[j * 2 + 1], x_f16);
      const float4 sv = v0 + v1; xs0 += (sv.x + sv.y) + (sv.z + sv.w);
      const float4 p0 = v0 * kS3, p1 = v1 * kS3;
      q00 += dot(p0, fa0) + dot(p1, fa1); q10 += dot(p0, fb0) + dot(p1, fb1);
    }
    {
      const float4 v0 = oxil_ld16x4(xp1[j * 2], x_f16), v1 = oxil_ld16x4(xp1[j * 2 + 1], x_f16);
      const float4 sv = v0 + v1; xs1 += (sv.x + sv.y) + (sv.z + sv.w);
      const float4 p0 = v0 * kS3, p1 = v1 * kS3;
      q01 += dot(p0, fa0) + dot(p1, fa1); q11 += dot(p0, fb0) + dot(p1, fb1);
    }
  }
#elif OXIL_BITS == 2
  constexpr float4 kS2 = float4(1.0f, 0.25f, 1.0f / 16.0f, 1.0f / 64.0f);
  const uint2 wv0 = ((const device uint2*)wp0)[0], wv1 = ((const device uint2*)wp1)[0];
  const uint32_t wa[4] = {wv0.x, wv0.x >> 16u, wv0.y, wv0.y >> 16u};
  const uint32_t wb[4] = {wv1.x, wv1.x >> 16u, wv1.y, wv1.y >> 16u};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t a_lo = wa[j], a_hi = a_lo >> 8u, b_lo = wb[j], b_hi = b_lo >> 8u;
    const float4 fa0 = float4(float(a_lo & 0x03u), float(a_lo & 0x0Cu), float(a_lo & 0x30u), float(a_lo & 0xC0u));
    const float4 fa1 = float4(float(a_hi & 0x03u), float(a_hi & 0x0Cu), float(a_hi & 0x30u), float(a_hi & 0xC0u));
    const float4 fb0 = float4(float(b_lo & 0x03u), float(b_lo & 0x0Cu), float(b_lo & 0x30u), float(b_lo & 0xC0u));
    const float4 fb1 = float4(float(b_hi & 0x03u), float(b_hi & 0x0Cu), float(b_hi & 0x30u), float(b_hi & 0xC0u));
    {
      const float4 v0 = oxil_ld16x4(xp0[j * 2], x_f16), v1 = oxil_ld16x4(xp0[j * 2 + 1], x_f16);
      const float4 sv = v0 + v1; xs0 += (sv.x + sv.y) + (sv.z + sv.w);
      const float4 p0 = v0 * kS2, p1 = v1 * kS2;
      q00 += dot(p0, fa0) + dot(p1, fa1); q10 += dot(p0, fb0) + dot(p1, fb1);
    }
    {
      const float4 v0 = oxil_ld16x4(xp1[j * 2], x_f16), v1 = oxil_ld16x4(xp1[j * 2 + 1], x_f16);
      const float4 sv = v0 + v1; xs1 += (sv.x + sv.y) + (sv.z + sv.w);
      const float4 p0 = v0 * kS2, p1 = v1 * kS2;
      q01 += dot(p0, fa0) + dot(p1, fa1); q11 += dot(p0, fb0) + dot(p1, fb1);
    }
  }
#endif
  a00 = fma(sc0, q00, fma(bi0, xs0, a00));
  a10 = fma(sc1, q10, fma(bi1, xs0, a10));
  a01 = fma(sc0, q01, fma(bi0, xs1, a01));
  a11 = fma(sc1, q11, fma(bi1, xs1, a11));
}

// Single-weight-read M == 2 QMV: 4 SGs x 4 quarters x 2 rows = 32 rows/TG, TG={128,1,1}.
// Grid: {1, ceil(N / 32), 1}. Requires (K & 255) == 0.
kernel void oxil_qmv_m2_fast(
    const device OxilStorageT* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device OxilStorageT* scales [[buffer(2)]],
    const device OxilStorageT* biases [[buffer(3)]],
    device OxilStorageT* y [[buffer(4)]],
    constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const uint q_id = lane >> 3u, q_lane = lane & 7u;
  const uint r0 = tgp.y * 32u + sg * 8u + q_id * 2u;
  const bool ok0 = (r0 < p.N), ok1 = (r0 + 1u < p.N);
  const size_t s0 = ok0 ? size_t(oxil_map_row(r0, p)) : 0u;
  const size_t s1 = ok1 ? size_t(oxil_map_row(r0 + 1u, p)) : s0;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  constexpr size_t B32 = size_t(OXIL_BITS) * 4u;
  constexpr size_t B256 = size_t(OXIL_BITS) * 32u;
  const device uint8_t* wp0 = w + s0 * w_row_bytes + size_t(q_lane) * B32;
  const device uint8_t* wp1 = w + s1 * w_row_bytes + size_t(q_lane) * B32;
  const device OxilStorageT* sp0 = scales + s0 * n_groups, *bp0 = biases + s0 * n_groups;
  const device OxilStorageT* sp1 = scales + s1 * n_groups, *bp1 = biases + s1 * n_groups;
  const device ushort4* xp0 = (const device ushort4*)(x + size_t(q_lane) * 32u);
  const device ushort4* xp1 = (const device ushort4*)(x + size_t(p.K) + size_t(q_lane) * 32u);
  constexpr uint G_SHIFT = (OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u);

  float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
  for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
    const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
    oxil_qmv_dot32_pair_m2(
        wp0, wp1, xp0, xp1, x_f16,
        oxil_ld16(sp0[g], w_f16), oxil_ld16(bp0[g], w_f16),
        oxil_ld16(sp1[g], w_f16), oxil_ld16(bp1[g], w_f16), a00, a10, a01, a11);
    wp0 += B256; wp1 += B256; xp0 += 64u; xp1 += 64u;
  }
  a00 += simd_shuffle_down(a00, 4); a00 += simd_shuffle_down(a00, 2); a00 += simd_shuffle_down(a00, 1);
  a10 += simd_shuffle_down(a10, 4); a10 += simd_shuffle_down(a10, 2); a10 += simd_shuffle_down(a10, 1);
  a01 += simd_shuffle_down(a01, 4); a01 += simd_shuffle_down(a01, 2); a01 += simd_shuffle_down(a01, 1);
  a11 += simd_shuffle_down(a11, 4); a11 += simd_shuffle_down(a11, 2); a11 += simd_shuffle_down(a11, 1);
  if (q_lane == 0u) {
    const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
    const size_t y_col_off = size_t(p.y_col_off);
    if (ok0) {
      y[y_col_off + size_t(r0)] = oxil_st16(a00, y_f16);
      y[y_stride + y_col_off + size_t(r0)] = oxil_st16(a01, y_f16);
    }
    if (ok1) {
      y[y_col_off + size_t(r0 + 1u)] = oxil_st16(a10, y_f16);
      y[y_stride + y_col_off + size_t(r0 + 1u)] = oxil_st16(a11, y_f16);
    }
  }
}

// Single-weight-read M == 2 fused lm_head + stage-1 tile argmax (16 vocab rows/TG, TG={64,1,1}).
// Grid: {1, ceil(N / 16), 1}. Requires (K & 255) == 0.
kernel void oxil_lm_head_argmax_m2_stage1(
    const device OxilStorageT* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device OxilStorageT* scales [[buffer(2)]],
    const device OxilStorageT* biases [[buffer(3)]],
    device float* tile_vals [[buffer(4)]],
    device uint* tile_ids [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tile_idx = tgp.y;
  const uint n_tg = tile_idx * 16u;
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const uint q_id = lane >> 3u, q_lane = lane & 7u;
  const uint r0 = n_tg + sg * 8u + q_id * 2u;
  const bool ok0 = (r0 < p.N), ok1 = (r0 + 1u < p.N);
  const size_t s0 = ok0 ? size_t(r0) : 0u;
  const size_t s1 = ok1 ? size_t(r0 + 1u) : s0;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  constexpr size_t B32 = size_t(OXIL_BITS) * 4u;
  constexpr size_t B256 = size_t(OXIL_BITS) * 32u;
  const device uint8_t* wp0 = w + s0 * w_row_bytes + size_t(q_lane) * B32;
  const device uint8_t* wp1 = w + s1 * w_row_bytes + size_t(q_lane) * B32;
  const device OxilStorageT* sp0 = scales + s0 * n_groups, *bp0 = biases + s0 * n_groups;
  const device OxilStorageT* sp1 = scales + s1 * n_groups, *bp1 = biases + s1 * n_groups;
  const device ushort4* xp0 = (const device ushort4*)(x + size_t(q_lane) * 32u);
  const device ushort4* xp1 = (const device ushort4*)(x + size_t(p.K) + size_t(q_lane) * 32u);
  constexpr uint G_SHIFT = (OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u);

  float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
  for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
    const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
    oxil_qmv_dot32_pair_m2(
        wp0, wp1, xp0, xp1, x_f16,
        oxil_ld16(sp0[g], w_f16), oxil_ld16(bp0[g], w_f16),
        oxil_ld16(sp1[g], w_f16), oxil_ld16(bp1[g], w_f16), a00, a10, a01, a11);
    wp0 += B256; wp1 += B256; xp0 += 64u; xp1 += 64u;
  }
  a00 += simd_shuffle_down(a00, 4); a00 += simd_shuffle_down(a00, 2); a00 += simd_shuffle_down(a00, 1);
  a10 += simd_shuffle_down(a10, 4); a10 += simd_shuffle_down(a10, 2); a10 += simd_shuffle_down(a10, 1);
  a01 += simd_shuffle_down(a01, 4); a01 += simd_shuffle_down(a01, 2); a01 += simd_shuffle_down(a01, 1);
  a11 += simd_shuffle_down(a11, 4); a11 += simd_shuffle_down(a11, 2); a11 += simd_shuffle_down(a11, 1);

  threadgroup float out_s[2 * 16];
  if (q_lane == 0u) {
    const uint idx = sg * 8u + q_id * 2u;
    out_s[idx] = ok0 ? a00 : -FLT_MAX;
    out_s[idx + 1u] = ok1 ? a10 : -FLT_MAX;
    out_s[16u + idx] = ok0 ? a01 : -FLT_MAX;
    out_s[16u + idx + 1u] = ok1 ? a11 : -FLT_MAX;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint n_tiles = (p.N + 15u) / 16u;
    const uint sub = lane >> 4u;
    const uint col_l = lane & 15u;
    const uint col = n_tg + col_l;
    const bool valid = (col < p.N);
    float v = valid ? out_s[sub * 16u + col_l] : -FLT_MAX;
    uint id = valid ? col : 0xFFFFFFFFu;
    for (ushort d = 8; d >= 1; d >>= 1) {
      const float ov = simd_shuffle_down(v, d);
      const uint oi = simd_shuffle_down(id, d);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (col_l == 0u) {
      tile_vals[size_t(sub) * size_t(n_tiles) + size_t(tile_idx)] = v;
      tile_ids[size_t(sub) * size_t(n_tiles) + size_t(tile_idx)] = id;
    }
  }
}
#endif

// Zero-SRAM full-bandwidth dense BF16/F16 QMV for M in {1, 2} (e.g. Meta BF16 DFlash2 `fc` & `k/v`
// scatter when `n_accepted <= 2`, replacing BM=8 padded MMA with 100% coalesced 256B bursts!).
// Grid: {1, ceil(N / 32), 1}, TG: {128, 1, 1} (4 SGs x 4 quarters x 2 rows = 32 rows/TG).
// Requires (K & 127) == 0. Single weight read shared across both tokens when M == 2.
kernel void oxil_dense_bf16_qmv_l12(
    const device OxilStorageT* x [[buffer(0)]],
    const device OxilStorageT* w [[buffer(1)]],
    device OxilStorageT* y [[buffer(2)]],
    constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint q_id = lane >> 3u;
  const uint q_lane = lane & 7u;
  const uint r0 = tgp.y * 32u + sg * 8u + q_id * 2u;
  if (r0 >= p.N) return;
  const bool ok1 = (r0 + 1u < p.N);
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const device ushort4* wp0 = (const device ushort4*)(w + size_t(r0) * size_t(p.K) + size_t(q_lane) * 16u);
  const device ushort4* wp1 = (const device ushort4*)(w + size_t(ok1 ? (r0 + 1u) : r0) * size_t(p.K) + size_t(q_lane) * 16u);
  const device ushort4* xp0 = (const device ushort4*)(x + size_t(q_lane) * 16u);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);

  if (p.M == 1u) {
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    for (uint kb = 0u; kb < p.K; kb += 128u) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float4 xv = oxil_ld16x4(xp0[j], x_f16);
        a0 = fma(xv, oxil_ld16x4(wp0[j], w_f16), a0);
        a1 = fma(xv, oxil_ld16x4(wp1[j], w_f16), a1);
      }
      wp0 += 32u; wp1 += 32u; xp0 += 32u;
    }
    float s0 = (a0.x + a0.y) + (a0.z + a0.w);
    float s1 = (a1.x + a1.y) + (a1.z + a1.w);
    s0 += simd_shuffle_down(s0, 4); s0 += simd_shuffle_down(s0, 2); s0 += simd_shuffle_down(s0, 1);
    s1 += simd_shuffle_down(s1, 4); s1 += simd_shuffle_down(s1, 2); s1 += simd_shuffle_down(s1, 1);
    if (q_lane == 0u) {
      y[y_col_off + size_t(r0)] = oxil_st16(s0, y_f16);
      if (ok1) y[y_col_off + size_t(r0 + 1u)] = oxil_st16(s1, y_f16);
    }
  } else {
    const device ushort4* xp1 = (const device ushort4*)(x + size_t(p.K) + size_t(q_lane) * 16u);
    float4 a00 = float4(0.0f), a10 = float4(0.0f), a01 = float4(0.0f), a11 = float4(0.0f);
    for (uint kb = 0u; kb < p.K; kb += 128u) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float4 x0 = oxil_ld16x4(xp0[j], x_f16);
        const float4 x1 = oxil_ld16x4(xp1[j], x_f16);
        const float4 w0 = oxil_ld16x4(wp0[j], w_f16);
        const float4 w1 = oxil_ld16x4(wp1[j], w_f16);
        a00 = fma(x0, w0, a00); a10 = fma(x0, w1, a10);
        a01 = fma(x1, w0, a01); a11 = fma(x1, w1, a11);
      }
      wp0 += 32u; wp1 += 32u; xp0 += 32u; xp1 += 32u;
    }
    float s00 = (a00.x + a00.y) + (a00.z + a00.w);
    float s10 = (a10.x + a10.y) + (a10.z + a10.w);
    float s01 = (a01.x + a01.y) + (a01.z + a01.w);
    float s11 = (a11.x + a11.y) + (a11.z + a11.w);
    s00 += simd_shuffle_down(s00, 4); s00 += simd_shuffle_down(s00, 2); s00 += simd_shuffle_down(s00, 1);
    s10 += simd_shuffle_down(s10, 4); s10 += simd_shuffle_down(s10, 2); s10 += simd_shuffle_down(s10, 1);
    s01 += simd_shuffle_down(s01, 4); s01 += simd_shuffle_down(s01, 2); s01 += simd_shuffle_down(s01, 1);
    s11 += simd_shuffle_down(s11, 4); s11 += simd_shuffle_down(s11, 2); s11 += simd_shuffle_down(s11, 1);
    if (q_lane == 0u) {
      y[y_col_off + size_t(r0)] = oxil_st16(s00, y_f16);
      y[y_stride + y_col_off + size_t(r0)] = oxil_st16(s01, y_f16);
      if (ok1) {
        y[y_col_off + size_t(r0 + 1u)] = oxil_st16(s10, y_f16);
        y[y_stride + y_col_off + size_t(r0 + 1u)] = oxil_st16(s11, y_f16);
      }
    }
  }
}

// Apple7/8/9 Dense BF16/F16 Tiled Prefill (`BM in {32, 64}, BN = 64, BK = 32`, TG=128):
// 3-5x higher arithmetic intensity than `mma_wn4` (`BM=8/16, BN=32`) for BF16 checkpoints,
// BF16 `lm_head`, and BF16 DFlash2 prefill!
template <uint BM>
inline void oxil_dense_bf16_tiled_impl(
    const device OxilMmaT* x_in,
    const device float* x_unscale,
    const device OxilStorageT* w,
    device OxilStorageT* y,
    constant QgemmParams& p,
    uint2 tgp, uint sg, uint lane,
    threadgroup OxilMmaT* x_s,
    threadgroup OxilMmaT* w_s) {
  constexpr uint BK = 32u;
  constexpr uint STRIDE = 40u;
  constexpr uint M_TILES = BM / 16u;
  const uint m_tg = tgp.x * BM;
  const uint n_tg = tgp.y * 64u;
  if (m_tg >= p.M || n_tg >= p.N) return;

  const uint sg_m = sg >> 1u, sg_n = sg & 1u;
  const uint m_sg = m_tg + sg_m * (BM >> 1u);
  const uint n_sg = n_tg + sg_n * 32u;
  const uint tid = sg * 32u + lane;
  const uint xr0 = tid >> 3u, xc4 = (tid & 7u) * 4u;
  const uint wr = tid >> 1u, wc16 = tid & 1u;
  const uint out_r = n_tg + wr;
  const bool w_ok = (out_r < p.N);
  const device OxilStorageT* w_ptr = w + size_t(w_ok ? out_r : 0u) * size_t(p.K);
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(w_s + wr * STRIDE + wc16 * 16u);
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
#if OXIL_USE_BF16_HW
  const device OxilStorageT* x_raw = reinterpret_cast<const device OxilStorageT*>(x_in);
#endif

  simdgroup_float8x8 acc[M_TILES][4];
#pragma unroll
  for (uint i = 0u; i < M_TILES; ++i) {
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
#pragma unroll
    for (uint s = 0u; s < (BM >> 4u); ++s) {
      const uint r = s * 16u + xr0;
      threadgroup vec<OxilMmaT, 4>* xd =
          reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(x_s + r * STRIDE + xc4);
      if (m_tg + r < p.M) {
#if OXIL_USE_BF16_HW
        const ushort4 xv = reinterpret_cast<const device ushort4*>(
            x_raw + size_t(m_tg + r) * size_t(p.K) + size_t(k_base + xc4))[0];
        xd[0] = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
#else
        xd[0] = reinterpret_cast<const device half4*>(
            x_in + size_t(m_tg + r) * size_t(p.K) + size_t(k_base + xc4))[0];
#endif
      } else {
        xd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      }
    }
    if (w_ok) {
      const device ushort4* wp =
          reinterpret_cast<const device ushort4*>(w_ptr + size_t(k_base + wc16 * 16u));
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
#if OXIL_USE_BF16_HW
        wd[j] = w_f16 ? bfloat4(as_type<half4>(wp[j])) : as_type<bfloat4>(wp[j]);
#else
        wd[j] = half4(oxil_ld16x4(wp[j], w_f16) * 64.0f);
#endif
      }
    } else {
      const vec<OxilMmaT, 4> z4 = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[0] = z4; wd[1] = z4; wd[2] = z4; wd[3] = z4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup OxilMmaT* xs_sg = x_s + (sg_m * (BM >> 1u)) * STRIDE;
    const threadgroup OxilMmaT* ws_sg = w_s + (sg_n * 32u) * STRIDE;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      OxilSgmMat wm[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_load(wm[j], ws_sg + uint(j * 8) * STRIDE + uint(c) * 8u, STRIDE, ulong2(0, 0), true);
      }
#pragma unroll
      for (uint i = 0u; i < M_TILES; ++i) {
        OxilSgmMat xm;
        simdgroup_load(xm, xs_sg + (i * 8u) * STRIDE + uint(c) * 8u, STRIDE);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_multiply_accumulate(acc[i][j], xm, wm[j], acc[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(w_s) + sg * 256u;
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  for (uint im = 0u; im < M_TILES; ++im) {
    const uint m_row_base = m_sg + im * 8u;
    if (m_row_base >= p.M) break;
    const uint m_cnt = min(8u, p.M - m_row_base);
    simdgroup_store(acc[im][0], out_s +   0u, 8u);
    simdgroup_store(acc[im][1], out_s +  64u, 8u);
    simdgroup_store(acc[im][2], out_s + 128u, 8u);
    simdgroup_store(acc[im][3], out_s + 192u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u, c = e & 7u;
      if (r < m_cnt) {
#if OXIL_USE_BF16_HW
        const float u0 = 1.0f;
#else
        const float u0 = x_unscale[m_row_base + r];
#endif
        const size_t row_off = size_t(m_row_base + r) * y_stride + y_col_off;
        if (n_sg +  0u + c < p.N) y[row_off + size_t(n_sg +  0u + c)] = oxil_st16(out_s[  0u + e] * u0, y_f16);
        if (n_sg +  8u + c < p.N) y[row_off + size_t(n_sg +  8u + c)] = oxil_st16(out_s[ 64u + e] * u0, y_f16);
        if (n_sg + 16u + c < p.N) y[row_off + size_t(n_sg + 16u + c)] = oxil_st16(out_s[128u + e] * u0, y_f16);
        if (n_sg + 24u + c < p.N) y[row_off + size_t(n_sg + 24u + c)] = oxil_st16(out_s[192u + e] * u0, y_f16);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void oxil_dense_bf16_m32_2x4(
    const device OxilMmaT* x_in [[buffer(0)]], const device float* x_unscale [[buffer(1)]],
    const device OxilStorageT* w [[buffer(2)]], device OxilStorageT* y [[buffer(3)]],
    constant QgemmParams& p [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup OxilMmaT x_s[32 * 40], w_s[64 * 40];
  oxil_dense_bf16_tiled_impl<32u>(x_in, x_unscale, w, y, p, tgp, sg, lane, x_s, w_s);
}

kernel void oxil_dense_bf16_m64_4x4(
    const device OxilMmaT* x_in [[buffer(0)]], const device float* x_unscale [[buffer(1)]],
    const device OxilStorageT* w [[buffer(2)]], device OxilStorageT* y [[buffer(3)]],
    constant QgemmParams& p [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup OxilMmaT x_s[64 * 40], w_s[64 * 40];
  oxil_dense_bf16_tiled_impl<64u>(x_in, x_unscale, w, y, p, tgp, sg, lane, x_s, w_s);
}
)";
}

}  // namespace oxil::metal
