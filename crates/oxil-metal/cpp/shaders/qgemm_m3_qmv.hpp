#pragma once

#include <string>

namespace oxil::metal {

// QMV (L=1..2), dual-row quarter-SIMD uint4 fused lm_head+argmax, and dense BF16/F16 MMA kernels.
// Concatenated into `build_qgemm_m3_source()` right after the MMA + argmax stage-2 kernels.
inline std::string build_qgemm_m3_qmv_source() {
  return R"(
// Ultra-high-BW zero-SRAM 256B-burst QMV for L=1..2 reading raw BF16/F16 X directly:
// - Pre-scaled Q4 nibble-mask trick (`xt[i] / {1, 16, 256, 4096}`) eliminates ALL half2 conversions!
// - 4 rows/SG (16 rows/TG) for M=1 -> 4x memory-level parallelism + 4x X reuse!
// - Half-SIMD (16 lanes/row) fast path for K == 256 (`hc.up_proj`) -> 100% lane utilization!
inline float oxil_qdot16_f32(
    const device uint8_t* wp, const thread float* xt, float sc, float bi, float sx) {
#if OXIL_BITS == 4
  const uint2 wv = ((const device uint2*)wp)[0];
  const uint32_t wl = wv.x, wh = wv.y;
  const uint32_t wlh = wl >> 16u, whh = wh >> 16u;
  const float a0 = fma(xt[0], float(wl  & 0x000Fu), fma(xt[1], float(wl  & 0x00F0u),
                   fma(xt[2], float(wl  & 0x0F00u), xt[3]  * float(wl  & 0xF000u))));
  const float a1 = fma(xt[4], float(wlh & 0x000Fu), fma(xt[5], float(wlh & 0x00F0u),
                   fma(xt[6], float(wlh & 0x0F00u), xt[7]  * float(wlh & 0xF000u))));
  const float a2 = fma(xt[8], float(wh  & 0x000Fu), fma(xt[9], float(wh  & 0x00F0u),
                   fma(xt[10], float(wh & 0x0F00u), xt[11] * float(wh  & 0xF000u))));
  const float a3 = fma(xt[12], float(whh & 0x000Fu), fma(xt[13], float(whh & 0x00F0u),
                   fma(xt[14], float(whh & 0x0F00u), xt[15] * float(whh & 0xF000u))));
  return fma(sc, (a0 + a1) + (a2 + a3), bi * sx);
#elif OXIL_BITS == 3
  const device uint16_t* u = (const device uint16_t*)wp;
  const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
  const uint32_t v0 = u0 | ((u1 & 0xFFu) << 16u);
  const uint32_t v1 = (u1 >> 8u) | (u2 << 8u);
  const uint32_t v0h = v0 >> 12u, v1h = v1 >> 12u;
  const float a0 = fma(xt[0], float(v0  & 0x007u), fma(xt[1], float(v0  & 0x038u),
                   fma(xt[2], float(v0  & 0x1C0u), xt[3]  * float(v0  & 0xE00u))));
  const float a1 = fma(xt[4], float(v0h & 0x007u), fma(xt[5], float(v0h & 0x038u),
                   fma(xt[6], float(v0h & 0x1C0u), xt[7]  * float(v0h & 0xE00u))));
  const float a2 = fma(xt[8], float(v1  & 0x007u), fma(xt[9], float(v1  & 0x038u),
                   fma(xt[10], float(v1 & 0x1C0u), xt[11] * float(v1  & 0xE00u))));
  const float a3 = fma(xt[12], float(v1h & 0x007u), fma(xt[13], float(v1h & 0x038u),
                   fma(xt[14], float(v1h & 0x1C0u), xt[15] * float(v1h & 0xE00u))));
  return fma(sc, (a0 + a1) + (a2 + a3), bi * sx);
#elif OXIL_BITS == 6
  const device uint32_t* up = (const device uint32_t*)wp;
  const uint32_t a0 = up[0], a1 = up[1], a2 = up[2];
  const uint32_t t0 = a0, t1 = (a0 >> 24u) | (a1 << 8u), t2 = (a1 >> 16u) | (a2 << 16u), t3 = a2 >> 8u;
  const float r0 = fma(xt[0], float(t0 & 0x3Fu), fma(xt[1], float(t0 & 0xFC0u), fma(xt[2], float(t0 & 0x3F000u), xt[3] * float(t0 & 0xFC0000u))));
  const float r1 = fma(xt[4], float(t1 & 0x3Fu), fma(xt[5], float(t1 & 0xFC0u), fma(xt[6], float(t1 & 0x3F000u), xt[7] * float(t1 & 0xFC0000u))));
  const float r2 = fma(xt[8], float(t2 & 0x3Fu), fma(xt[9], float(t2 & 0xFC0u), fma(xt[10], float(t2 & 0x3F000u), xt[11] * float(t2 & 0xFC0000u))));
  const float r3 = fma(xt[12], float(t3 & 0x3Fu), fma(xt[13], float(t3 & 0xFC0u), fma(xt[14], float(t3 & 0x3F000u), xt[15] * float(t3 & 0xFC0000u))));
  return fma(sc, (r0 + r1) + (r2 + r3), bi * sx);
#elif OXIL_BITS == 2
  const uint32_t v = ((const device uint32_t*)wp)[0];
  const uint32_t v1 = v >> 8u, v2 = v >> 16u, v3 = v >> 24u;
  const float r0 = fma(xt[0], float(v  & 0x03u), fma(xt[1], float(v  & 0x0Cu), fma(xt[2], float(v  & 0x30u), xt[3]  * float(v  & 0xC0u))));
  const float r1 = fma(xt[4], float(v1 & 0x03u), fma(xt[5], float(v1 & 0x0Cu), fma(xt[6], float(v1 & 0x30u), xt[7]  * float(v1 & 0xC0u))));
  const float r2 = fma(xt[8], float(v2 & 0x03u), fma(xt[9], float(v2 & 0x0Cu), fma(xt[10], float(v2 & 0x30u), xt[11] * float(v2 & 0xC0u))));
  const float r3 = fma(xt[12], float(v3 & 0x03u), fma(xt[13], float(v3 & 0x0Cu), fma(xt[14], float(v3 & 0x30u), xt[15] * float(v3 & 0xC0u))));
  return fma(sc, (r0 + r1) + (r2 + r3), bi * sx);
#else
  float4 q0, q1, q2, q3;
#if OXIL_BITS == 8
  const uint4 wv = oxil_ld_u4_a8(wp);
  q0 = float4(as_type<uchar4>(wv.x)); q1 = float4(as_type<uchar4>(wv.y));
  q2 = float4(as_type<uchar4>(wv.z)); q3 = float4(as_type<uchar4>(wv.w));
#elif OXIL_BITS == 5
  const uint32_t lo0 = uint32_t(wp[0]) | (uint32_t(wp[1]) << 8u) | (uint32_t(wp[2]) << 16u) | (uint32_t(wp[3]) << 24u);
  const uint32_t hi0 = uint32_t(wp[4]);
  const uint32_t lo1 = uint32_t(wp[5]) | (uint32_t(wp[6]) << 8u) | (uint32_t(wp[7]) << 16u) | (uint32_t(wp[8]) << 24u);
  const uint32_t hi1 = uint32_t(wp[9]);
  q0 = float4(float(lo0 & 0x1fu), float((lo0 >> 5) & 0x1fu), float((lo0 >> 10) & 0x1fu), float((lo0 >> 15) & 0x1fu));
  q1 = float4(float((lo0 >> 20) & 0x1fu), float((lo0 >> 25) & 0x1fu), float((lo0 >> 30) | ((hi0 & 7u) << 2)), float((hi0 >> 3) & 0x1fu));
  q2 = float4(float(lo1 & 0x1fu), float((lo1 >> 5) & 0x1fu), float((lo1 >> 10) & 0x1fu), float((lo1 >> 15) & 0x1fu));
  q3 = float4(float((lo1 >> 20) & 0x1fu), float((lo1 >> 25) & 0x1fu), float((lo1 >> 30) | ((hi1 & 7u) << 2)), float((hi1 >> 3) & 0x1fu));
#endif
  const float acc = dot(float4(xt[0], xt[1], xt[2], xt[3]), q0)
                  + dot(float4(xt[4], xt[5], xt[6], xt[7]), q1)
                  + dot(float4(xt[8], xt[9], xt[10], xt[11]), q2)
                  + dot(float4(xt[12], xt[13], xt[14], xt[15]), q3);
  return fma(sc, acc, bi * sx);
#endif
}

inline float oxil_load_xt16(const device OxilStorageT* x, bool x_f16, thread float* xt) {
  const device ushort4* xp = (const device ushort4*)x;
  const float4 v0 = oxil_ld16x4(xp[0], x_f16);
  const float4 v1 = oxil_ld16x4(xp[1], x_f16);
  const float4 v2 = oxil_ld16x4(xp[2], x_f16);
  const float4 v3 = oxil_ld16x4(xp[3], x_f16);
  const float4 sv = v0 + v1 + v2 + v3;
#if OXIL_BITS == 4
  xt[0] = v0.x; xt[1] = v0.y * (1.0f / 16.0f); xt[2] = v0.z * (1.0f / 256.0f); xt[3] = v0.w * (1.0f / 4096.0f);
  xt[4] = v1.x; xt[5] = v1.y * (1.0f / 16.0f); xt[6] = v1.z * (1.0f / 256.0f); xt[7] = v1.w * (1.0f / 4096.0f);
  xt[8] = v2.x; xt[9] = v2.y * (1.0f / 16.0f); xt[10] = v2.z * (1.0f / 256.0f); xt[11] = v2.w * (1.0f / 4096.0f);
  xt[12] = v3.x; xt[13] = v3.y * (1.0f / 16.0f); xt[14] = v3.z * (1.0f / 256.0f); xt[15] = v3.w * (1.0f / 4096.0f);
#elif OXIL_BITS == 3
  xt[0] = v0.x; xt[1] = v0.y * (1.0f / 8.0f); xt[2] = v0.z * (1.0f / 64.0f); xt[3] = v0.w * (1.0f / 512.0f);
  xt[4] = v1.x; xt[5] = v1.y * (1.0f / 8.0f); xt[6] = v1.z * (1.0f / 64.0f); xt[7] = v1.w * (1.0f / 512.0f);
  xt[8] = v2.x; xt[9] = v2.y * (1.0f / 8.0f); xt[10] = v2.z * (1.0f / 64.0f); xt[11] = v2.w * (1.0f / 512.0f);
  xt[12] = v3.x; xt[13] = v3.y * (1.0f / 8.0f); xt[14] = v3.z * (1.0f / 64.0f); xt[15] = v3.w * (1.0f / 512.0f);
#elif OXIL_BITS == 2
  xt[0] = v0.x; xt[1] = v0.y * 0.25f; xt[2] = v0.z * (1.0f / 16.0f); xt[3] = v0.w * (1.0f / 64.0f);
  xt[4] = v1.x; xt[5] = v1.y * 0.25f; xt[6] = v1.z * (1.0f / 16.0f); xt[7] = v1.w * (1.0f / 64.0f);
  xt[8] = v2.x; xt[9] = v2.y * 0.25f; xt[10] = v2.z * (1.0f / 16.0f); xt[11] = v2.w * (1.0f / 64.0f);
  xt[12] = v3.x; xt[13] = v3.y * 0.25f; xt[14] = v3.z * (1.0f / 16.0f); xt[15] = v3.w * (1.0f / 64.0f);
#elif OXIL_BITS == 6
  xt[0] = v0.x; xt[1] = v0.y * (1.0f / 64.0f); xt[2] = v0.z * (1.0f / 4096.0f); xt[3] = v0.w * (1.0f / 262144.0f);
  xt[4] = v1.x; xt[5] = v1.y * (1.0f / 64.0f); xt[6] = v1.z * (1.0f / 4096.0f); xt[7] = v1.w * (1.0f / 262144.0f);
  xt[8] = v2.x; xt[9] = v2.y * (1.0f / 64.0f); xt[10] = v2.z * (1.0f / 4096.0f); xt[11] = v2.w * (1.0f / 262144.0f);
  xt[12] = v3.x; xt[13] = v3.y * (1.0f / 64.0f); xt[14] = v3.z * (1.0f / 4096.0f); xt[15] = v3.w * (1.0f / 262144.0f);
#else
  xt[0] = v0.x; xt[1] = v0.y; xt[2] = v0.z; xt[3] = v0.w;
  xt[4] = v1.x; xt[5] = v1.y; xt[6] = v1.z; xt[7] = v1.w;
  xt[8] = v2.x; xt[9] = v2.y; xt[10] = v2.z; xt[11] = v2.w;
  xt[12] = v3.x; xt[13] = v3.y; xt[14] = v3.z; xt[15] = v3.w;
#endif
  return sv.x + sv.y + sv.z + sv.w;
}

#if OXIL_BITS == 2 || OXIL_BITS == 3 || OXIL_BITS == 4 || OXIL_BITS == 6 || OXIL_BITS == 8
inline void oxil_qmv_dot32_pair(
    const device uint8_t* wp0, const device uint8_t* wp1, const device ushort4* xp, bool x_f16,
    float sc0, float bi0, float sc1, float bi1, thread float& acc0, thread float& acc1) {
  float qsum0 = 0.0f, qsum1 = 0.0f, xsum = 0.0f;
#if OXIL_BITS == 4
  const uint4 wv0 = oxil_ld_u4_a8(wp0), wv1 = oxil_ld_u4_a8(wp1);
  const uint32_t wa[4] = {wv0.x, wv0.y, wv0.z, wv0.w}, wb[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
  float2 q0 = float2(0.0f), q1 = float2(0.0f);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 v0 = oxil_ld16x4(xp[j * 2], x_f16), v1 = oxil_ld16x4(xp[j * 2 + 1], x_f16);
    const float4 sv = v0 + v1; xsum += (sv.x + sv.y) + (sv.z + sv.w);
    const float2 x04 = float2(v0.x, v1.x), x15 = float2(v0.y, v1.y);
    const float2 x26 = float2(v0.z, v1.z), x37 = float2(v0.w, v1.w);
    {
      const uint32_t u = wa[j];
      const half2 n04 = as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n15 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n26 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n37 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      q0 = fma(float2(n04), x04, fma(float2(n15), x15, fma(float2(n26), x26, fma(float2(n37), x37, q0))));
    }
    {
      const uint32_t u = wb[j];
      const half2 n04 = as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n15 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n26 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n37 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      q1 = fma(float2(n04), x04, fma(float2(n15), x15, fma(float2(n26), x26, fma(float2(n37), x37, q1))));
    }
  }
  qsum0 = q0.x + q0.y;
  qsum1 = q1.x + q1.y;
#elif OXIL_BITS == 3
  const device uint32_t* ua = (const device uint32_t*)wp0;
  const device uint32_t* ub = (const device uint32_t*)wp1;
  const uint32_t a0w = ua[0], a1w = ua[1], a2w = ua[2], b0w = ub[0], b1w = ub[1], b2w = ub[2];
  const uint32_t wa[4] = {a0w, (a0w >> 24u) | ((a1w & 0xFFFFu) << 8u), (a1w >> 16u) | ((a2w & 0xFFu) << 16u), a2w >> 8u};
  const uint32_t wb[4] = {b0w, (b0w >> 24u) | ((b1w & 0xFFFFu) << 8u), (b1w >> 16u) | ((b2w & 0xFFu) << 16u), b2w >> 8u};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 v0 = oxil_ld16x4(xp[j * 2], x_f16), v1 = oxil_ld16x4(xp[j * 2 + 1], x_f16);
    const float4 sv = v0 + v1; xsum += (sv.x + sv.y) + (sv.z + sv.w);
    const float x0 = v0.x, x1 = v0.y * (1.0f / 8.0f), x2 = v0.z * (1.0f / 64.0f), x3 = v0.w * (1.0f / 512.0f);
    const float x4 = v1.x, x5 = v1.y * (1.0f / 8.0f), x6 = v1.z * (1.0f / 64.0f), x7 = v1.w * (1.0f / 512.0f);
    const uint32_t a_lo = wa[j], a_hi = a_lo >> 12u, b_lo = wb[j], b_hi = b_lo >> 12u;
    qsum0 += fma(x0, float(a_lo & 0x007u), fma(x1, float(a_lo & 0x038u), fma(x2, float(a_lo & 0x1C0u), x3 * float(a_lo & 0xE00u))))
           + fma(x4, float(a_hi & 0x007u), fma(x5, float(a_hi & 0x038u), fma(x6, float(a_hi & 0x1C0u), x7 * float(a_hi & 0xE00u))));
    qsum1 += fma(x0, float(b_lo & 0x007u), fma(x1, float(b_lo & 0x038u), fma(x2, float(b_lo & 0x1C0u), x3 * float(b_lo & 0xE00u))))
           + fma(x4, float(b_hi & 0x007u), fma(x5, float(b_hi & 0x038u), fma(x6, float(b_hi & 0x1C0u), x7 * float(b_hi & 0xE00u))));
  }
#elif OXIL_BITS == 2
  const uint2 wv0 = oxil_ld_u2_s(wp0), wv1 = oxil_ld_u2_s(wp1);
  const uint32_t wa[4] = {wv0.x, wv0.x >> 16u, wv0.y, wv0.y >> 16u};
  const uint32_t wb[4] = {wv1.x, wv1.x >> 16u, wv1.y, wv1.y >> 16u};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 v0 = oxil_ld16x4(xp[j * 2], x_f16), v1 = oxil_ld16x4(xp[j * 2 + 1], x_f16);
    const float4 sv = v0 + v1; xsum += (sv.x + sv.y) + (sv.z + sv.w);
    const float x0 = v0.x, x1 = v0.y * 0.25f, x2 = v0.z * (1.0f / 16.0f), x3 = v0.w * (1.0f / 64.0f);
    const float x4 = v1.x, x5 = v1.y * 0.25f, x6 = v1.z * (1.0f / 16.0f), x7 = v1.w * (1.0f / 64.0f);
    const uint32_t a_lo = wa[j], a_hi = a_lo >> 8u, b_lo = wb[j], b_hi = b_lo >> 8u;
    qsum0 += fma(x0, float(a_lo & 0x03u), fma(x1, float(a_lo & 0x0Cu), fma(x2, float(a_lo & 0x30u), x3 * float(a_lo & 0xC0u))))
           + fma(x4, float(a_hi & 0x03u), fma(x5, float(a_hi & 0x0Cu), fma(x6, float(a_hi & 0x30u), x7 * float(a_hi & 0xC0u))));
    qsum1 += fma(x0, float(b_lo & 0x03u), fma(x1, float(b_lo & 0x0Cu), fma(x2, float(b_lo & 0x30u), x3 * float(b_lo & 0xC0u))))
           + fma(x4, float(b_hi & 0x03u), fma(x5, float(b_hi & 0x0Cu), fma(x6, float(b_hi & 0x30u), x7 * float(b_hi & 0xC0u))));
  }
#elif OXIL_BITS == 6
  constexpr float4 kSix = float4(1.0f, 1.0f / 64.0f, 1.0f / 4096.0f, 1.0f / 262144.0f);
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
      const float4 v = oxil_ld16x4(xp[h * 4 + i], x_f16);
      xsum += (v.x + v.y) + (v.z + v.w);
      const float4 p = v * kSix;
      const uint32_t t0 = ta[i], t1 = tb[i];
      qsum0 += fma(p.x, float(t0 & 0x3Fu), fma(p.y, float(t0 & 0xFC0u), fma(p.z, float(t0 & 0x3F000u), p.w * float(t0 & 0xFC0000u))));
      qsum1 += fma(p.x, float(t1 & 0x3Fu), fma(p.y, float(t1 & 0xFC0u), fma(p.z, float(t1 & 0x3F000u), p.w * float(t1 & 0xFC0000u))));
    }
  }
#elif OXIL_BITS == 8
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 wa = oxil_ld_u4_s(wp0 + h * 16), wb = oxil_ld_u4_s(wp1 + h * 16);
    const float4 v0 = oxil_ld16x4(xp[h * 4 + 0], x_f16), v1 = oxil_ld16x4(xp[h * 4 + 1], x_f16);
    const float4 v2 = oxil_ld16x4(xp[h * 4 + 2], x_f16), v3 = oxil_ld16x4(xp[h * 4 + 3], x_f16);
    const float4 sv = (v0 + v1) + (v2 + v3); xsum += (sv.x + sv.y) + (sv.z + sv.w);
    qsum0 += (dot(float4(as_type<uchar4>(wa.x)), v0) + dot(float4(as_type<uchar4>(wa.y)), v1))
           + (dot(float4(as_type<uchar4>(wa.z)), v2) + dot(float4(as_type<uchar4>(wa.w)), v3));
    qsum1 += (dot(float4(as_type<uchar4>(wb.x)), v0) + dot(float4(as_type<uchar4>(wb.y)), v1))
           + (dot(float4(as_type<uchar4>(wb.z)), v2) + dot(float4(as_type<uchar4>(wb.w)), v3));
  }
#endif
  acc0 = fma(sc0, qsum0, fma(bi0, xsum, acc0));
  acc1 = fma(sc1, qsum1, fma(bi1, xsum, acc1));
}
#endif

// Grid: {1, ceil(N/16), 1} (M==1 Q4 K%256==0) or {1, ceil(N/8), 1} (M==1 other) or {1, ceil(N/4), 1} (M==2), TG: {64}.
kernel void oxil_qmv_vec_l12(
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
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));

  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  if (p.M == 1u) {
#if OXIL_BITS == 2 || OXIL_BITS == 3 || OXIL_BITS == 4 || OXIL_BITS == 6 || OXIL_BITS == 8
    // Dual-row quarter-SIMD (8 lanes/row x 2 rows/quarter x 32 elems/lane across ALL 2/3/4/6/8-bit!).
    if ((p.K & 255u) == 0u) {
      const uint q_id = lane >> 3u;
      const uint q_lane = lane & 7u;
      const uint r0 = tgp.y * 16u + sg * 8u + q_id * 2u;
      const bool ok0 = (r0 < p.N);
      const bool ok1 = (r0 + 1u < p.N);
      const size_t s0 = ok0 ? size_t(oxil_map_row(r0, p)) : 0u;
      const size_t s1 = ok1 ? size_t(oxil_map_row(r0 + 1u, p)) : s0;
      constexpr size_t B32 = size_t(OXIL_BITS) * 4u;
      constexpr size_t B256 = size_t(OXIL_BITS) * 32u;
      const device uint8_t* wp0 = w + s0 * w_row_bytes + size_t(q_lane) * B32;
      const device uint8_t* wp1 = w + s1 * w_row_bytes + size_t(q_lane) * B32;
      const device OxilStorageT* sp0 = scales + s0 * n_groups;
      const device OxilStorageT* bp0 = biases + s0 * n_groups;
      const device OxilStorageT* sp1 = scales + s1 * n_groups;
      const device OxilStorageT* bp1 = biases + s1 * n_groups;
      const device ushort4* xp = (const device ushort4*)(x + size_t(q_lane) * 32u);
      constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));
      float acc0 = 0.0f, acc1 = 0.0f;
      for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
        const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
        oxil_qmv_dot32_pair(
            wp0, wp1, xp, x_f16,
            oxil_ld16(sp0[g], w_f16), oxil_ld16(bp0[g], w_f16),
            oxil_ld16(sp1[g], w_f16), oxil_ld16(bp1[g], w_f16), acc0, acc1);
        wp0 += B256; wp1 += B256; xp += 64u;
      }
      acc0 += simd_shuffle_down(acc0, 4); acc0 += simd_shuffle_down(acc0, 2); acc0 += simd_shuffle_down(acc0, 1);
      acc1 += simd_shuffle_down(acc1, 4); acc1 += simd_shuffle_down(acc1, 2); acc1 += simd_shuffle_down(acc1, 1);
      if (q_lane == 0u) {
        if (ok0) y[y_col_off + size_t(r0)] = oxil_st16(acc0, y_f16);
        if (ok1) y[y_col_off + size_t(r0 + 1u)] = oxil_st16(acc1, y_f16);
      }
      return;
    }
#endif
    if (p.K == 256u) {
      const uint half_id = lane >> 4u;
      const uint hl = lane & 15u;
      const uint r_base = tgp.y * 8u + sg * 4u + half_id * 2u;
      const uint k0 = hl * 16u;
      const uint g = k0 / uint(OXIL_GS);
      float xt[16];
      const float sx = oxil_load_xt16(x + k0, x_f16, xt);
      const size_t k_off = size_t(k0) * size_t(OXIL_BITS) / 8u;
      for (uint ri = 0u; ri < 2u; ++ri) {
        const uint out_r = r_base + ri;
        const bool ok = (out_r < p.N);
        const uint src_r = ok ? oxil_map_row(out_r, p) : 0u;
        float d = oxil_qdot16_f32(
            w + size_t(src_r) * w_row_bytes + k_off, xt,
            oxil_ld16(scales[size_t(src_r) * n_groups + g], w_f16),
            oxil_ld16(biases[size_t(src_r) * n_groups + g], w_f16), sx);
        d += simd_shuffle_down(d, 8);
        d += simd_shuffle_down(d, 4);
        d += simd_shuffle_down(d, 2);
        d += simd_shuffle_down(d, 1);
        if (hl == 0u && ok) y[y_col_off + size_t(out_r)] = oxil_st16(d, y_f16);
      }
      return;
    }

    const uint r_base = tgp.y * 8u + sg * 4u;
    if (r_base >= p.N) return;
    const bool contig = (p.prefix_rows == 0u) && (r_base + 3u < p.N);
    const size_t s0 = size_t(oxil_map_row(r_base, p));
    const size_t s1 = contig ? (s0 + 1u) : ((r_base + 1u < p.N) ? size_t(oxil_map_row(r_base + 1u, p)) : s0);
    const size_t s2 = contig ? (s0 + 2u) : ((r_base + 2u < p.N) ? size_t(oxil_map_row(r_base + 2u, p)) : s0);
    const size_t s3 = contig ? (s0 + 3u) : ((r_base + 3u < p.N) ? size_t(oxil_map_row(r_base + 3u, p)) : s0);
    const device uint8_t* wr = w + s0 * w_row_bytes;
    const device OxilStorageT* sr = scales + s0 * n_groups;
    const device OxilStorageT* br = biases + s0 * n_groups;
    const size_t d1 = s1 - s0, d2 = s2 - s0, d3 = s3 - s0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k_base = 0u; k_base < p.K; k_base += 512u) {
      const uint k0 = k_base + lane * 16u;
      if (k0 < p.K) {
        const uint g = k0 / uint(OXIL_GS);
        float xt[16];
        const float sx = oxil_load_xt16(x + k0, x_f16, xt);
        const size_t k_off = size_t(k0) * size_t(OXIL_BITS) / 8u;
        a0 += oxil_qdot16_f32(wr + k_off, xt, oxil_ld16(sr[g], w_f16), oxil_ld16(br[g], w_f16), sx);
        a1 += oxil_qdot16_f32(wr + d1 * w_row_bytes + k_off, xt,
                              oxil_ld16(sr[d1 * n_groups + g], w_f16), oxil_ld16(br[d1 * n_groups + g], w_f16), sx);
        a2 += oxil_qdot16_f32(wr + d2 * w_row_bytes + k_off, xt,
                              oxil_ld16(sr[d2 * n_groups + g], w_f16), oxil_ld16(br[d2 * n_groups + g], w_f16), sx);
        a3 += oxil_qdot16_f32(wr + d3 * w_row_bytes + k_off, xt,
                              oxil_ld16(sr[d3 * n_groups + g], w_f16), oxil_ld16(br[d3 * n_groups + g], w_f16), sx);
      }
    }
    a0 = simd_sum(a0); if (lane == 0u) y[y_col_off + size_t(r_base)] = oxil_st16(a0, y_f16);
    if (r_base + 1u < p.N) { a1 = simd_sum(a1); if (lane == 0u) y[y_col_off + size_t(r_base + 1u)] = oxil_st16(a1, y_f16); }
    if (r_base + 2u < p.N) { a2 = simd_sum(a2); if (lane == 0u) y[y_col_off + size_t(r_base + 2u)] = oxil_st16(a2, y_f16); }
    if (r_base + 3u < p.N) { a3 = simd_sum(a3); if (lane == 0u) y[y_col_off + size_t(r_base + 3u)] = oxil_st16(a3, y_f16); }
    return;
  }

  // M == 2: 2 SGs x 2 rows/SG = 4 rows/TG.
  const uint out_r0 = tgp.y * 4u + sg * 2u;
  if (out_r0 >= p.N) return;
  const uint out_r1 = out_r0 + 1u;
  const bool has_r1 = (out_r1 < p.N);
  const size_t src_r0 = size_t(oxil_map_row(out_r0, p));
  const size_t src_r1 = has_r1 ? size_t(oxil_map_row(out_r1, p)) : src_r0;
  const device uint8_t* wr0 = w + src_r0 * w_row_bytes;
  const device uint8_t* wr1 = w + src_r1 * w_row_bytes;
  const device OxilStorageT* sr0 = scales + src_r0 * n_groups;
  const device OxilStorageT* br0 = biases + src_r0 * n_groups;
  const device OxilStorageT* sr1 = scales + src_r1 * n_groups;
  const device OxilStorageT* br1 = biases + src_r1 * n_groups;

  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  for (uint k_base = 0u; k_base < p.K; k_base += 512u) {
    const uint k0 = k_base + lane * 16u;
    if (k0 < p.K) {
      const uint g = k0 / uint(OXIL_GS);
      float xt0[16], xt1[16];
      const float sx0 = oxil_load_xt16(x + k0, x_f16, xt0);
      const float sx1 = oxil_load_xt16(x + size_t(p.K) + k0, x_f16, xt1);
      const size_t k_off = size_t(k0) * size_t(OXIL_BITS) / 8u;
      const float sc0 = oxil_ld16(sr0[g], w_f16), bi0 = oxil_ld16(br0[g], w_f16);
      a0 += oxil_qdot16_f32(wr0 + k_off, xt0, sc0, bi0, sx0);
      a1 += oxil_qdot16_f32(wr0 + k_off, xt1, sc0, bi0, sx1);
      if (has_r1) {
        const float sc1 = oxil_ld16(sr1[g], w_f16), bi1 = oxil_ld16(br1[g], w_f16);
        b0 += oxil_qdot16_f32(wr1 + k_off, xt0, sc1, bi1, sx0);
        b1 += oxil_qdot16_f32(wr1 + k_off, xt1, sc1, bi1, sx1);
      }
    }
  }
  a0 = simd_sum(a0); if (lane == 0u) y[y_col_off + size_t(out_r0)] = oxil_st16(a0, y_f16);
  a1 = simd_sum(a1); if (lane == 0u) y[y_stride + y_col_off + size_t(out_r0)] = oxil_st16(a1, y_f16);
  if (has_r1) {
    b0 = simd_sum(b0); if (lane == 0u) y[y_col_off + size_t(out_r1)] = oxil_st16(b0, y_f16);
    b1 = simd_sum(b1); if (lane == 0u) y[y_stride + y_col_off + size_t(out_r1)] = oxil_st16(b1, y_f16);
  }
}

// Fast QMV fused lm_head + tile-argmax stage 1 for M <= 2 (`16` vocab rows/TG).
// Grid: {1, ceil(N / 16), 1}, TG: {64} for M==1 Q4 K%256==0 (301 GB/s!) else {128}.
kernel void oxil_lm_head_argmax_f32_stage1(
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
  const uint m_cnt = min(2u, p.M);
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));

  threadgroup float out_s[2 * 16];
#if OXIL_BITS == 2 || OXIL_BITS == 3 || OXIL_BITS == 4 || OXIL_BITS == 6 || OXIL_BITS == 8
  if (m_cnt == 1u && (p.K & 255u) == 0u) {
    const uint q_id = lane >> 3u;
    const uint q_lane = lane & 7u;
    const uint r0 = n_tg + sg * 8u + q_id * 2u;
    const bool ok0 = (r0 < p.N), ok1 = (r0 + 1u < p.N);
    const size_t s0 = ok0 ? size_t(oxil_map_row(r0, p)) : 0u;
    const size_t s1 = ok1 ? size_t(oxil_map_row(r0 + 1u, p)) : s0;
    constexpr size_t B32 = size_t(OXIL_BITS) * 4u;
    constexpr size_t B256 = size_t(OXIL_BITS) * 32u;
    const device uint8_t* wp0 = w + s0 * w_row_bytes + size_t(q_lane) * B32;
    const device uint8_t* wp1 = w + s1 * w_row_bytes + size_t(q_lane) * B32;
    const device OxilStorageT* sp0 = scales + s0 * n_groups;
    const device OxilStorageT* bp0 = biases + s0 * n_groups;
    const device OxilStorageT* sp1 = scales + s1 * n_groups;
    const device OxilStorageT* bp1 = biases + s1 * n_groups;
    const device ushort4* xp = (const device ushort4*)(x + size_t(q_lane) * 32u);
    constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
      const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
      oxil_qmv_dot32_pair(
          wp0, wp1, xp, x_f16,
          oxil_ld16(sp0[g], w_f16), oxil_ld16(bp0[g], w_f16),
          oxil_ld16(sp1[g], w_f16), oxil_ld16(bp1[g], w_f16), acc0, acc1);
      wp0 += B256; wp1 += B256; xp += 64u;
    }
    acc0 += simd_shuffle_down(acc0, 4); acc0 += simd_shuffle_down(acc0, 2); acc0 += simd_shuffle_down(acc0, 1);
    acc1 += simd_shuffle_down(acc1, 4); acc1 += simd_shuffle_down(acc1, 2); acc1 += simd_shuffle_down(acc1, 1);
    if (q_lane == 0u) {
      out_s[sg * 8u + q_id * 2u] = ok0 ? acc0 : -FLT_MAX;
      out_s[sg * 8u + q_id * 2u + 1u] = ok1 ? acc1 : -FLT_MAX;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint col_l = lane & 15u;
      const uint col = n_tg + col_l;
      const bool valid = (lane < 16u) && (col < p.N);
      float v = valid ? out_s[col_l] : -FLT_MAX;
      uint id = valid ? oxil_map_row(col, p) : 0xFFFFFFFFu;
      for (ushort d = 8; d >= 1; d >>= 1) {
        float ov = simd_shuffle_down(v, d);
        uint oi = simd_shuffle_down(id, d);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (lane == 0u) {
        tile_vals[size_t(tile_idx)] = v;
        tile_ids[size_t(tile_idx)] = id;
      }
    }
    return;
  }
#endif
  const uint r_base = n_tg + sg * 4u;
  const bool ok0 = (r_base < p.N), ok1 = (r_base + 1u < p.N);
  const bool ok2 = (r_base + 2u < p.N), ok3 = (r_base + 3u < p.N);
  const size_t s0 = ok0 ? size_t(oxil_map_row(r_base, p)) : 0u;
  const size_t s1 = ok1 ? size_t(oxil_map_row(r_base + 1u, p)) : s0;
  const size_t s2 = ok2 ? size_t(oxil_map_row(r_base + 2u, p)) : s0;
  const size_t s3 = ok3 ? size_t(oxil_map_row(r_base + 3u, p)) : s0;
  if (m_cnt == 1u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k_base = 0u; k_base < p.K; k_base += 512u) {
      const uint k0 = k_base + lane * 16u;
      if (k0 < p.K) {
        const uint g = k0 / uint(OXIL_GS);
        float xt[16];
        const float sx = oxil_load_xt16(x + k0, x_f16, xt);
        const size_t ko = size_t(k0) * size_t(OXIL_BITS) / 8u;
        if (ok0) a0 += oxil_qdot16_f32(w + s0 * w_row_bytes + ko, xt, oxil_ld16(scales[s0 * n_groups + g], w_f16), oxil_ld16(biases[s0 * n_groups + g], w_f16), sx);
        if (ok1) a1 += oxil_qdot16_f32(w + s1 * w_row_bytes + ko, xt, oxil_ld16(scales[s1 * n_groups + g], w_f16), oxil_ld16(biases[s1 * n_groups + g], w_f16), sx);
        if (ok2) a2 += oxil_qdot16_f32(w + s2 * w_row_bytes + ko, xt, oxil_ld16(scales[s2 * n_groups + g], w_f16), oxil_ld16(biases[s2 * n_groups + g], w_f16), sx);
        if (ok3) a3 += oxil_qdot16_f32(w + s3 * w_row_bytes + ko, xt, oxil_ld16(scales[s3 * n_groups + g], w_f16), oxil_ld16(biases[s3 * n_groups + g], w_f16), sx);
      }
    }
    a0 = ok0 ? simd_sum(a0) : -1e30f;
    a1 = ok1 ? simd_sum(a1) : -1e30f;
    a2 = ok2 ? simd_sum(a2) : -1e30f;
    a3 = ok3 ? simd_sum(a3) : -1e30f;
    if (lane == 0u) {
      out_s[sg * 4u + 0u] = a0; out_s[sg * 4u + 1u] = a1;
      out_s[sg * 4u + 2u] = a2; out_s[sg * 4u + 3u] = a3;
    }
  } else {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint k_base = 0u; k_base < p.K; k_base += 512u) {
      const uint k0 = k_base + lane * 16u;
      if (k0 < p.K) {
        const uint g = k0 / uint(OXIL_GS);
        float xt0[16], xt1[16];
        const float sx0 = oxil_load_xt16(x + k0, x_f16, xt0);
        const float sx1 = oxil_load_xt16(x + size_t(p.K) + k0, x_f16, xt1);
        const size_t ko = size_t(k0) * size_t(OXIL_BITS) / 8u;
        if (ok0) { const float s = oxil_ld16(scales[s0 * n_groups + g], w_f16), b = oxil_ld16(biases[s0 * n_groups + g], w_f16); a0 += oxil_qdot16_f32(w + s0 * w_row_bytes + ko, xt0, s, b, sx0); b0 += oxil_qdot16_f32(w + s0 * w_row_bytes + ko, xt1, s, b, sx1); }
        if (ok1) { const float s = oxil_ld16(scales[s1 * n_groups + g], w_f16), b = oxil_ld16(biases[s1 * n_groups + g], w_f16); a1 += oxil_qdot16_f32(w + s1 * w_row_bytes + ko, xt0, s, b, sx0); b1 += oxil_qdot16_f32(w + s1 * w_row_bytes + ko, xt1, s, b, sx1); }
        if (ok2) { const float s = oxil_ld16(scales[s2 * n_groups + g], w_f16), b = oxil_ld16(biases[s2 * n_groups + g], w_f16); a2 += oxil_qdot16_f32(w + s2 * w_row_bytes + ko, xt0, s, b, sx0); b2 += oxil_qdot16_f32(w + s2 * w_row_bytes + ko, xt1, s, b, sx1); }
        if (ok3) { const float s = oxil_ld16(scales[s3 * n_groups + g], w_f16), b = oxil_ld16(biases[s3 * n_groups + g], w_f16); a3 += oxil_qdot16_f32(w + s3 * w_row_bytes + ko, xt0, s, b, sx0); b3 += oxil_qdot16_f32(w + s3 * w_row_bytes + ko, xt1, s, b, sx1); }
      }
    }
    a0 = ok0 ? simd_sum(a0) : -1e30f; a1 = ok1 ? simd_sum(a1) : -1e30f;
    a2 = ok2 ? simd_sum(a2) : -1e30f; a3 = ok3 ? simd_sum(a3) : -1e30f;
    b0 = ok0 ? simd_sum(b0) : -1e30f; b1 = ok1 ? simd_sum(b1) : -1e30f;
    b2 = ok2 ? simd_sum(b2) : -1e30f; b3 = ok3 ? simd_sum(b3) : -1e30f;
    if (lane == 0u) {
      out_s[sg * 4u + 0u] = a0; out_s[sg * 4u + 1u] = a1; out_s[sg * 4u + 2u] = a2; out_s[sg * 4u + 3u] = a3;
      out_s[16u + sg * 4u + 0u] = b0; out_s[16u + sg * 4u + 1u] = b1; out_s[16u + sg * 4u + 2u] = b2; out_s[16u + sg * 4u + 3u] = b3;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint n_tiles = (p.N + 15u) / 16u;
    const uint sub = lane >> 4u;
    const uint col_l = lane & 15u;
    const uint col = n_tg + col_l;
    const bool valid = (sub < m_cnt) && (col < p.N);
    float v = valid ? out_s[sub * 16u + col_l] : -FLT_MAX;
    uint id = valid ? oxil_map_row(col, p) : 0xFFFFFFFFu;
    for (ushort d = 8; d >= 1; d >>= 1) {
      float ov = simd_shuffle_down(v, d);
      uint oi = simd_shuffle_down(id, d);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (sub < m_cnt && col_l == 0u) {
      tile_vals[size_t(sub) * size_t(n_tiles) + size_t(tile_idx)] = v;
      tile_ids[size_t(sub) * size_t(n_tiles) + size_t(tile_idx)] = id;
    }
  }
}

// Dense BF16/F16 MMA projection (for DFlash2/Qwen4 dense layers) sharing the zero-X-SRAM WK=4 core.
kernel void oxil_dense_bf16_mma_fast(
    const device OxilMmaT* x_mma [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device OxilStorageT* w [[buffer(2)]],
    device OxilStorageT* y [[buffer(3)]],
    constant QgemmParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK_SG = 64u, BK_TG = 256u, W_STRIDE = 72u;
  constexpr uint BM_TILE = OXIL_L16 ? 16u : 8u;
  const uint m_base = tgp.x * BM_TILE, n_base = tgp.y * 8u;
  if (m_base >= p.M || n_base >= p.N) return;
  const uint m_lo = min(8u, p.M - m_base);
#if OXIL_L16
  const uint m_hi = (p.M > m_base + 8u) ? min(8u, p.M - (m_base + 8u)) : 0u;
#endif
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);

  alignas(16) threadgroup OxilMmaT sg_w[4 * 8 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (8u * W_STRIDE);
#if OXIL_USE_BF16_HW
  alignas(16) threadgroup bfloat sg_x[4 * 8 * W_STRIDE];
  threadgroup bfloat* my_xs = sg_x + sg * (8u * W_STRIDE);
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const device ushort* x_raw = reinterpret_cast<const device ushort*>(x_mma);
#endif
  const uint r_loc = lane >> 2u, c16 = lane & 3u, out_row = n_base + r_loc;
  const bool row_ok = (out_row < p.N);
  const device OxilStorageT* w_ptr = w + size_t(row_ok ? out_row : 0u) * size_t(p.K);
  threadgroup vec<OxilMmaT, 4>* wd = reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);
#if OXIL_USE_BF16_HW
  threadgroup bfloat4* xd = reinterpret_cast<threadgroup bfloat4*>(my_xs + r_loc * W_STRIDE + c16 * 16u);
#endif
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#if OXIL_L16
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif
  for (uint k_tg = 0u; k_tg < p.K; k_tg += BK_TG) {
    const uint k_base = k_tg + sg * BK_SG, k0 = k_base + c16 * 16u;
    const bool k_sg_ok = (k_base < p.K);
    if (k_sg_ok && row_ok && k0 < p.K) {
      const device ushort4* wp = (const device ushort4*)(w_ptr + k0);
#if OXIL_USE_BF16_HW
      for (uint j = 0u; j < 4u; ++j) wd[j] = w_f16 ? bfloat4(as_type<half4>(wp[j])) : as_type<bfloat4>(wp[j]);
#else
      for (uint j = 0u; j < 4u; ++j) wd[j] = half4(oxil_ld16x4(wp[j], w_f16) * 64.0f);
#endif
    } else {
      wd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
#if OXIL_USE_BF16_HW
    if (k_sg_ok && r_loc < m_lo && k0 < p.K) {
      const device ushort4* xp = (const device ushort4*)(x_raw + size_t(m_base + r_loc) * size_t(p.K) + size_t(k0));
      for (uint j = 0u; j < 4u; ++j) xd[j] = x_f16 ? bfloat4(as_type<half4>(xp[j])) : as_type<bfloat4>(xp[j]);
    } else {
      xd[0] = bfloat4(0.0bf); xd[1] = bfloat4(0.0bf); xd[2] = bfloat4(0.0bf); xd[3] = bfloat4(0.0bf);
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_sg_ok) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        OxilSgmMat xm, wm;
#if OXIL_USE_BF16_HW
        simdgroup_load(xm, my_xs + uint(c) * 8u, W_STRIDE);
#else
        simdgroup_load(xm, x_mma + size_t(m_base) * size_t(p.K) + size_t(k_base + uint(c) * 8u), size_t(p.K));
#endif
        simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc0, xm, wm, acc0);
#if OXIL_L16 && !OXIL_USE_BF16_HW
        if (m_hi > 0u) {
          simdgroup_load(xm, x_mma + size_t(m_base + 8u) * size_t(p.K) + size_t(k_base + uint(c) * 8u), size_t(p.K));
          simdgroup_multiply_accumulate(acc1, xm, wm, acc1);
        }
#endif
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if OXIL_L16 && OXIL_USE_BF16_HW
    if (m_hi > 0u) {
      if (k_sg_ok && r_loc < m_hi && k0 < p.K) {
        const device ushort4* xp = (const device ushort4*)(x_raw + size_t(m_base + 8u + r_loc) * size_t(p.K) + size_t(k0));
        for (uint j = 0u; j < 4u; ++j) xd[j] = x_f16 ? bfloat4(as_type<half4>(xp[j])) : as_type<bfloat4>(xp[j]);
      } else {
        xd[0] = bfloat4(0.0bf); xd[1] = bfloat4(0.0bf); xd[2] = bfloat4(0.0bf); xd[3] = bfloat4(0.0bf);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (k_sg_ok) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          OxilSgmMat xm, wm;
          simdgroup_load(xm, my_xs + uint(c) * 8u, W_STRIDE);
          simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc1, xm, wm, acc1);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc0, red + sg * 64u, 8u);
#if OXIL_L16
  if (m_hi > 0u) simdgroup_store(acc1, red + 256u + sg * 64u, 8u);
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N), y_col_off = size_t(p.y_col_off);
  if (sg == 0u) {
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u, c = e & 7u;
      if (r < m_lo && (n_base + c) < p.N) {
#if OXIL_USE_BF16_HW
        const float sum = red[e] + red[64u + e] + red[128u + e] + red[192u + e];
#else
        const float sum = (red[e] + red[64u + e] + red[128u + e] + red[192u + e]) * x_unscale[m_base + r];
#endif
        y[size_t(m_base + r) * y_stride + y_col_off + size_t(n_base + c)] = oxil_st16(sum, y_f16);
      }
    }
  }
#if OXIL_L16
  else if (m_hi > 0u && sg == 1u) {
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u, c = e & 7u;
      if (r < m_hi && (n_base + c) < p.N) {
#if OXIL_USE_BF16_HW
        const float sum = red[256u + e] + red[320u + e] + red[384u + e] + red[448u + e];
#else
        const float sum = (red[256u + e] + red[320u + e] + red[384u + e] + red[448u + e]) * x_unscale[m_base + 8u + r];
#endif
        y[size_t(m_base + 8u + r) * y_stride + y_col_off + size_t(n_base + c)] = oxil_st16(sum, y_f16);
      }
    }
  }
#endif
}

// High-BW double-buffered SRAM-X + SRAM-W dense BF16/F16 MMA (`WN=4, BN_TG=32, TG=128`, raw-BF16 on Apple9+).
kernel void oxil_dense_bf16_mma_wn4(
    const device OxilMmaT* x_mma [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device OxilStorageT* w [[buffer(2)]],
    device OxilStorageT* y [[buffer(3)]],
    constant QgemmParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u, X_STRIDE = 72u, W_STRIDE = 72u;
  constexpr uint BM = OXIL_L16 ? 16u : 8u;
  const uint m_base = tgp.x * BM;
  if (m_base >= p.M) return;
  const uint tid = sg * 32u + lane, m_lo = min(8u, p.M - m_base);
#if OXIL_L16
  const uint m_hi = (p.M > m_base + 8u) ? min(8u, p.M - (m_base + 8u)) : 0u;
#endif
  const uint n_sg = tgp.y * 32u + sg * 8u;
#if OXIL_USE_BF16_HW
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const device ushort* x_raw = reinterpret_cast<const device ushort*>(x_mma);
#endif
  const bool w_f16 = ((p.flags & 2u) != 0u), y_f16 = ((p.flags & 4u) != 0u);
  alignas(16) threadgroup OxilMmaT x_s[2 * BM * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 8 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (8u * W_STRIDE);
  const uint xr = tid >> 4u, xc4 = (tid & 15u) * 4u, r_loc = lane >> 2u, c16 = lane & 3u, out_r = n_sg + r_loc;
  const bool ok = (out_r < p.N);
  const device OxilStorageT* w_ptr = w + size_t(ok ? out_r : 0u) * size_t(p.K);
  threadgroup vec<OxilMmaT, 4>* wd = reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#if OXIL_L16
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif
  uint buf = 0u;
  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (BM * X_STRIDE);
    for (uint mr = 0u; mr < (OXIL_L16 ? 2u : 1u); ++mr) {
      const uint r_ld = xr + mr * 8u;
      threadgroup vec<OxilMmaT, 4>* xd = reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + r_ld * X_STRIDE + xc4);
#if OXIL_USE_BF16_HW
      if (m_base + r_ld < p.M) {
        const ushort4 xv = reinterpret_cast<const device ushort4*>(x_raw + size_t(m_base + r_ld) * size_t(p.K) + size_t(k_base + xc4))[0];
        xd[0] = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
      } else {
        xd[0] = bfloat4(0.0bf);
      }
#else
      xd[0] = reinterpret_cast<const device half4*>(x_mma + size_t(m_base + r_ld) * size_t(p.K) + size_t(k_base + xc4))[0];
#endif
    }
    const uint k0 = k_base + c16 * 16u;
    if (ok && k0 < p.K) {
      const device ushort4* wp = (const device ushort4*)(w_ptr + k0);
#if OXIL_USE_BF16_HW
      for (uint j = 0u; j < 4u; ++j) wd[j] = w_f16 ? bfloat4(as_type<half4>(wp[j])) : as_type<bfloat4>(wp[j]);
#else
      for (uint j = 0u; j < 4u; ++j) wd[j] = half4(oxil_ld16x4(wp[j], w_f16) * 64.0f);
#endif
    } else {
      wd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm;
      simdgroup_load(xm, cur_xs + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, xm, wm, acc0);
#if OXIL_L16
      if (m_hi > 0u) {
        simdgroup_load(xm, cur_xs + 8u * X_STRIDE + uint(c) * 8u, X_STRIDE);
        simdgroup_multiply_accumulate(acc1, xm, wm, acc1);
      }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc0, out_s, 8u);
#if OXIL_L16
  if (m_hi > 0u) simdgroup_store(acc1, out_s + 64u, 8u);
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N), y_col_off = size_t(p.y_col_off);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint r = e >> 3u, c = e & 7u;
    if (r < m_lo && (n_sg + c) < p.N) {
#if OXIL_USE_BF16_HW
      const float val = out_s[e];
#else
      const float val = out_s[e] * x_unscale[m_base + r];
#endif
      y[size_t(m_base + r) * y_stride + y_col_off + size_t(n_sg + c)] = oxil_st16(val, y_f16);
    }
#if OXIL_L16
    if (r < m_hi && (n_sg + c) < p.N) {
#if OXIL_USE_BF16_HW
      const float val = out_s[64u + e];
#else
      const float val = out_s[64u + e] * x_unscale[m_base + 8u + r];
#endif
      y[size_t(m_base + 8u + r) * y_stride + y_col_off + size_t(n_sg + c)] = oxil_st16(val, y_f16);
    }
#endif
  }
}
)";
}

}  // namespace oxil::metal
