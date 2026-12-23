#pragma once

#include <string>

namespace oxil::metal {

// High-bandwidth single-weight-read M=2 QMV & fused M=2 lm_head+argmax kernels (Qwen4 MTP-only!).
// Reads each quantized weight word ONCE from DRAM and accumulates dot products for BOTH input
// tokens (x0, x1) in registers — halving DRAM weight traffic across 2/3/4/6/8-bit affine layers!
inline std::string build_qgemm_m3_qmv_m2_source() {
  return R"(
#if OXIL_BITS == 2 || OXIL_BITS == 3 || OXIL_BITS == 4 || OXIL_BITS == 6 || OXIL_BITS == 8
// Cooperative TG-staged M=2 single-row dot32 helper:
// - 1 row per quarter-SIMD (8 lanes/row, 4 rows/SG, 16 rows/TG, TG=128) -> ~36 regs, maxTG=896!
// - Zero Apple7/8 register spill (~5.2-5.7x faster than 2-row direct QMV on M1/M2, beats M=1!).
// - Reads each quantized weight word ONCE from DRAM and dots against both TG-staged tokens (x0, x1).
inline void oxil_qmv_dot32_tgx_m2(
    const device uint8_t* wp,
    const threadgroup float4* xs, uint q_lane,
    float sc, float bi, float xs0, float xs1,
    thread float& acc0, thread float& acc1) {
#if OXIL_BITS == 4
  const uint4 wv = oxil_ld_u4_a8(wp);
  const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
  float2 q0 = float2(0.0f), q1 = float2(0.0f);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t u = ws[j];
    const float2 f04 = float2(as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
    const float2 f15 = float2(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
    const float2 f26 = float2(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
    const float2 f37 = float2(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h));
    const uint off0 = uint(j * 2) * 8u + q_lane;
    const float4 v0a = xs[off0], v1a = xs[off0 + 8u];
    q0 = fma(f04, float2(v0a.x, v1a.x), fma(f15, float2(v0a.y, v1a.y),
         fma(f26, float2(v0a.z, v1a.z), fma(f37, float2(v0a.w, v1a.w), q0))));
    const float4 v0b = xs[64u + off0], v1b = xs[64u + off0 + 8u];
    q1 = fma(f04, float2(v0b.x, v1b.x), fma(f15, float2(v0b.y, v1b.y),
         fma(f26, float2(v0b.z, v1b.z), fma(f37, float2(v0b.w, v1b.w), q1))));
  }
  acc0 = fma(sc, q0.x + q0.y, fma(bi, xs0, acc0));
  acc1 = fma(sc, q1.x + q1.y, fma(bi, xs1, acc1));
#elif OXIL_BITS == 8
  float q0 = 0.0f, q1 = 0.0f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 wv = oxil_ld_u4_s(wp + h * 16);
    const float4 w0 = float4(as_type<uchar4>(wv.x)), w1 = float4(as_type<uchar4>(wv.y));
    const float4 w2 = float4(as_type<uchar4>(wv.z)), w3 = float4(as_type<uchar4>(wv.w));
    const uint off0 = uint(h * 4) * 8u + q_lane;
    q0 += (dot(w0, xs[off0]) + dot(w1, xs[off0 + 8u]))
        + (dot(w2, xs[off0 + 16u]) + dot(w3, xs[off0 + 24u]));
    q1 += (dot(w0, xs[64u + off0]) + dot(w1, xs[64u + off0 + 8u]))
        + (dot(w2, xs[64u + off0 + 16u]) + dot(w3, xs[64u + off0 + 24u]));
  }
  acc0 = fma(sc, q0, fma(bi, xs0, acc0));
  acc1 = fma(sc, q1, fma(bi, xs1, acc1));
#elif OXIL_BITS == 6
  constexpr float4 kS6 = float4(1.0f, 1.0f / 64.0f, 1.0f / 4096.0f, 1.0f / 262144.0f);
  const device uint32_t* uw = (const device uint32_t*)wp;
  float q0 = 0.0f, q1 = 0.0f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t u0 = uw[h * 3], u1 = uw[h * 3 + 1], u2 = uw[h * 3 + 2];
    const uint32_t t[4] = {u0, (u0 >> 24u) | (u1 << 8u), (u1 >> 16u) | (u2 << 16u), u2 >> 8u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t tw = t[i];
      const float4 fw = float4(float(tw & 0x3Fu), float(tw & 0xFC0u), float(tw & 0x3F000u), float(tw & 0xFC0000u));
      const uint off = uint(h * 4 + i) * 8u + q_lane;
      q0 += dot(xs[off] * kS6, fw);
      q1 += dot(xs[64u + off] * kS6, fw);
    }
  }
  acc0 = fma(sc, q0, fma(bi, xs0, acc0));
  acc1 = fma(sc, q1, fma(bi, xs1, acc1));
#elif OXIL_BITS == 3
  constexpr float4 kS3 = float4(1.0f, 1.0f / 8.0f, 1.0f / 64.0f, 1.0f / 512.0f);
  const device uint32_t* uw = (const device uint32_t*)wp;
  const uint32_t u0 = uw[0], u1 = uw[1], u2 = uw[2];
  const uint32_t ws[4] = {u0, (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u), (u1 >> 16u) | ((u2 & 0xFFu) << 16u), u2 >> 8u};
  float q0 = 0.0f, q1 = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t lo = ws[j], hi = lo >> 12u;
    const float4 f0 = float4(float(lo & 0x007u), float(lo & 0x038u), float(lo & 0x1C0u), float(lo & 0xE00u));
    const float4 f1 = float4(float(hi & 0x007u), float(hi & 0x038u), float(hi & 0x1C0u), float(hi & 0xE00u));
    const uint off0 = uint(j * 2) * 8u + q_lane;
    q0 += dot(xs[off0] * kS3, f0) + dot(xs[off0 + 8u] * kS3, f1);
    q1 += dot(xs[64u + off0] * kS3, f0) + dot(xs[64u + off0 + 8u] * kS3, f1);
  }
  acc0 = fma(sc, q0, fma(bi, xs0, acc0));
  acc1 = fma(sc, q1, fma(bi, xs1, acc1));
#elif OXIL_BITS == 2
  constexpr float4 kS2 = float4(1.0f, 0.25f, 1.0f / 16.0f, 1.0f / 64.0f);
  const uint2 wv = oxil_ld_u2_s(wp);
  const uint32_t ws[4] = {wv.x, wv.x >> 16u, wv.y, wv.y >> 16u};
  float q0 = 0.0f, q1 = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t lo = ws[j], hi = lo >> 8u;
    const float4 f0 = float4(float(lo & 0x03u), float(lo & 0x0Cu), float(lo & 0x30u), float(lo & 0xC0u));
    const float4 f1 = float4(float(hi & 0x03u), float(hi & 0x0Cu), float(hi & 0x30u), float(hi & 0xC0u));
    const uint off0 = uint(j * 2) * 8u + q_lane;
    q0 += dot(xs[off0] * kS2, f0) + dot(xs[off0 + 8u] * kS2, f1);
    q1 += dot(xs[64u + off0] * kS2, f0) + dot(xs[64u + off0 + 8u] * kS2, f1);
  }
  acc0 = fma(sc, q0, fma(bi, xs0, acc0));
  acc1 = fma(sc, q1, fma(bi, xs1, acc1));
#endif
}

// Single-weight-read TG-staged M == 2 QMV: 4 SGs x 4 quarters x 1 row = 16 rows/TG, TG={128,1,1}.
// Grid: {1, ceil(N / 16), 1}. Requires (K & 255) == 0.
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
  const uint tid = sg * 32u + lane;
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const uint q_id = lane >> 3u, q_lane = lane & 7u;
  const uint r = tgp.y * 16u + sg * 4u + q_id;
  const bool ok = (r < p.N);
  const size_t sr = ok ? size_t(oxil_map_row(r, p)) : 0u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  constexpr size_t B32 = size_t(OXIL_BITS) * 4u;
  constexpr size_t B256 = size_t(OXIL_BITS) * 32u;
  const device uint8_t* wp = w + sr * w_row_bytes + size_t(q_lane) * B32;
  const device OxilStorageT* sp = scales + sr * n_groups;
  const device OxilStorageT* bp = biases + sr * n_groups;
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  threadgroup float4 xs[128];
  threadgroup float xsum_s[16];
  const uint lm = tid >> 6u, l4 = tid & 63u, lql = l4 >> 3u, lj2 = l4 & 7u;

  float a0 = 0.0f, a1 = 0.0f;
  for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
    const ushort4 raw = ((const device ushort4*)(x + size_t(lm) * size_t(p.K) + size_t(k_base + l4 * 4u)))[0];
    const float4 fv = oxil_ld16x4(raw, x_f16);
    xs[lm * 64u + lj2 * 8u + lql] = fv;
    float s = (fv.x + fv.y) + (fv.z + fv.w);
    s += simd_shuffle_down(s, 4); s += simd_shuffle_down(s, 2); s += simd_shuffle_down(s, 1);
    if (lj2 == 0u) xsum_s[lm * 8u + lql] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ok) {
      const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
      oxil_qmv_dot32_tgx_m2(
          wp, xs, q_lane,
          oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16),
          xsum_s[q_lane], xsum_s[8u + q_lane], a0, a1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    wp += B256;
  }
  if (!ok) return;
  a0 += simd_shuffle_down(a0, 4); a0 += simd_shuffle_down(a0, 2); a0 += simd_shuffle_down(a0, 1);
  a1 += simd_shuffle_down(a1, 4); a1 += simd_shuffle_down(a1, 2); a1 += simd_shuffle_down(a1, 1);
  if (q_lane == 0u) {
    const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
    const size_t y_col_off = size_t(p.y_col_off);
    y[y_col_off + size_t(r)] = oxil_st16(a0, y_f16);
    y[y_stride + y_col_off + size_t(r)] = oxil_st16(a1, y_f16);
  }
}

// Single-weight-read TG-staged M == 2 fused lm_head + stage-1 tile argmax (16 vocab rows/TG, TG={128,1,1}).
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
  const uint tid = sg * 32u + lane;
  const uint tile_idx = tgp.y;
  const uint n_tg = tile_idx * 16u;
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const uint q_id = lane >> 3u, q_lane = lane & 7u;
  const uint row_in_tg = sg * 4u + q_id;
  const uint r = n_tg + row_in_tg;
  const bool ok = (r < p.N);
  const size_t sr = ok ? size_t(oxil_map_row(r, p)) : 0u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  constexpr size_t B32 = size_t(OXIL_BITS) * 4u;
  constexpr size_t B256 = size_t(OXIL_BITS) * 32u;
  const device uint8_t* wp = w + sr * w_row_bytes + size_t(q_lane) * B32;
  const device OxilStorageT* sp = scales + sr * n_groups;
  const device OxilStorageT* bp = biases + sr * n_groups;
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  threadgroup float4 xs[128];
  threadgroup float xsum_s[16];
  const uint lm = tid >> 6u, l4 = tid & 63u, lql = l4 >> 3u, lj2 = l4 & 7u;

  float a0 = 0.0f, a1 = 0.0f;
  for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
    const ushort4 raw = ((const device ushort4*)(x + size_t(lm) * size_t(p.K) + size_t(k_base + l4 * 4u)))[0];
    const float4 fv = oxil_ld16x4(raw, x_f16);
    xs[lm * 64u + lj2 * 8u + lql] = fv;
    float s = (fv.x + fv.y) + (fv.z + fv.w);
    s += simd_shuffle_down(s, 4); s += simd_shuffle_down(s, 2); s += simd_shuffle_down(s, 1);
    if (lj2 == 0u) xsum_s[lm * 8u + lql] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ok) {
      const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
      oxil_qmv_dot32_tgx_m2(
          wp, xs, q_lane,
          oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16),
          xsum_s[q_lane], xsum_s[8u + q_lane], a0, a1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    wp += B256;
  }
  a0 += simd_shuffle_down(a0, 4); a0 += simd_shuffle_down(a0, 2); a0 += simd_shuffle_down(a0, 1);
  a1 += simd_shuffle_down(a1, 4); a1 += simd_shuffle_down(a1, 2); a1 += simd_shuffle_down(a1, 1);

  threadgroup float out_s[2 * 16];
  if (q_lane == 0u) {
    out_s[row_in_tg] = ok ? a0 : -FLT_MAX;
    out_s[16u + row_in_tg] = ok ? a1 : -FLT_MAX;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint n_tiles = (p.N + 15u) / 16u;
    const uint sub = lane >> 4u;
    const uint col_l = lane & 15u;
    const uint col = n_tg + col_l;
    const bool valid = (col < p.N);
    float v = valid ? out_s[sub * 16u + col_l] : -FLT_MAX;
    uint id = valid ? oxil_map_row(col, p) : 0xFFFFFFFFu;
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
    const bool sg_ok = (m_row_base < p.M);
    if (sg_ok) {
      simdgroup_store(acc[im][0], out_s +   0u, 8u);
      simdgroup_store(acc[im][1], out_s +  64u, 8u);
      simdgroup_store(acc[im][2], out_s + 128u, 8u);
      simdgroup_store(acc[im][3], out_s + 192u, 8u);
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
          if (n_sg +  0u + c < p.N) y[row_off + size_t(n_sg +  0u + c)] = oxil_st16(out_s[  0u + e] * u0, y_f16);
          if (n_sg +  8u + c < p.N) y[row_off + size_t(n_sg +  8u + c)] = oxil_st16(out_s[ 64u + e] * u0, y_f16);
          if (n_sg + 16u + c < p.N) y[row_off + size_t(n_sg + 16u + c)] = oxil_st16(out_s[128u + e] * u0, y_f16);
          if (n_sg + 24u + c < p.N) y[row_off + size_t(n_sg + 24u + c)] = oxil_st16(out_s[192u + e] * u0, y_f16);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
