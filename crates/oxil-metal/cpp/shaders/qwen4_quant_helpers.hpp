#pragma once

#include "qwen4_quant_dot32.hpp"

#include <string>

namespace oxil::metal {

// Shared affine Q2..Q8 dequantization, pre-scaled Q4 dot-product, and half-SIMD helpers
// used by `qwen4_hc_fused.hpp` and `qwen4_moe_common.hpp`.
// Requires `OxilActT`, `OXIL_ACT_F16`, `act_ld`, `act_st`, `w16_ld` from `build_qwen4_act_preamble`.
inline std::string build_qwen4_quant_helpers_source(bool use_bf16_hw) {
  std::string src;
  if (use_bf16_hw) {
    src += R"(
#define OXIL_Q4_BF16_MMA 1
using OxilQ4MmaT = bfloat;
using OxilQ4Sgm = simdgroup_bfloat8x8;
)";
  } else {
    src += R"(
#define OXIL_Q4_BF16_MMA 0
using OxilQ4MmaT = half;
using OxilQ4Sgm = simdgroup_half8x8;
)";
  }

  src += R"(
inline float4 q4_act_ld4(const device OxilActT* p) {
  const ushort4 u = ((const device ushort4*)p)[0];
#if OXIL_ACT_F16
  return float4(as_type<half4>(u));
#elif OXIL_Q4_BF16_MMA
  return float4(as_type<bfloat4>(u));
#else
  return as_type<float4>(uint4(u) << 16u);
#endif
}

inline float4 q4_tg_ld4(const threadgroup OxilActT* p) {
  return float4(act_ld(p[0]), act_ld(p[1]), act_ld(p[2]), act_ld(p[3]));
}

inline float4 q4_w16_ld4(const device uint8_t* p, bool wf16) {
  const ushort4 u = ((const device ushort4*)p)[0];
  if (wf16) return float4(as_type<half4>(u));
#if OXIL_Q4_BF16_MMA
  return float4(as_type<bfloat4>(u));
#else
  return as_type<float4>(uint4(u) << 16u);
#endif
}

template <int BITS>
inline float q4_pack_xt16(float4 v0, float4 v1, float4 v2, float4 v3, thread float* xt) {
  const float4 sv = v0 + v1 + v2 + v3;
  if (BITS == 4) {
    xt[0] = v0.x; xt[1] = v0.y * (1.0f / 16.0f); xt[2] = v0.z * (1.0f / 256.0f); xt[3] = v0.w * (1.0f / 4096.0f);
    xt[4] = v1.x; xt[5] = v1.y * (1.0f / 16.0f); xt[6] = v1.z * (1.0f / 256.0f); xt[7] = v1.w * (1.0f / 4096.0f);
    xt[8] = v2.x; xt[9] = v2.y * (1.0f / 16.0f); xt[10] = v2.z * (1.0f / 256.0f); xt[11] = v2.w * (1.0f / 4096.0f);
    xt[12] = v3.x; xt[13] = v3.y * (1.0f / 16.0f); xt[14] = v3.z * (1.0f / 256.0f); xt[15] = v3.w * (1.0f / 4096.0f);
  } else if (BITS == 3) {
    xt[0] = v0.x; xt[1] = v0.y * (1.0f / 8.0f); xt[2] = v0.z * (1.0f / 64.0f); xt[3] = v0.w * (1.0f / 512.0f);
    xt[4] = v1.x; xt[5] = v1.y * (1.0f / 8.0f); xt[6] = v1.z * (1.0f / 64.0f); xt[7] = v1.w * (1.0f / 512.0f);
    xt[8] = v2.x; xt[9] = v2.y * (1.0f / 8.0f); xt[10] = v2.z * (1.0f / 64.0f); xt[11] = v2.w * (1.0f / 512.0f);
    xt[12] = v3.x; xt[13] = v3.y * (1.0f / 8.0f); xt[14] = v3.z * (1.0f / 64.0f); xt[15] = v3.w * (1.0f / 512.0f);
  } else if (BITS == 2) {
    xt[0] = v0.x; xt[1] = v0.y * 0.25f; xt[2] = v0.z * (1.0f / 16.0f); xt[3] = v0.w * (1.0f / 64.0f);
    xt[4] = v1.x; xt[5] = v1.y * 0.25f; xt[6] = v1.z * (1.0f / 16.0f); xt[7] = v1.w * (1.0f / 64.0f);
    xt[8] = v2.x; xt[9] = v2.y * 0.25f; xt[10] = v2.z * (1.0f / 16.0f); xt[11] = v2.w * (1.0f / 64.0f);
    xt[12] = v3.x; xt[13] = v3.y * 0.25f; xt[14] = v3.z * (1.0f / 16.0f); xt[15] = v3.w * (1.0f / 64.0f);
  } else if (BITS == 6) {
    xt[0] = v0.x; xt[1] = v0.y * (1.0f / 64.0f); xt[2] = v0.z * (1.0f / 4096.0f); xt[3] = v0.w * (1.0f / 262144.0f);
    xt[4] = v1.x; xt[5] = v1.y * (1.0f / 64.0f); xt[6] = v1.z * (1.0f / 4096.0f); xt[7] = v1.w * (1.0f / 262144.0f);
    xt[8] = v2.x; xt[9] = v2.y * (1.0f / 64.0f); xt[10] = v2.z * (1.0f / 4096.0f); xt[11] = v2.w * (1.0f / 262144.0f);
    xt[12] = v3.x; xt[13] = v3.y * (1.0f / 64.0f); xt[14] = v3.z * (1.0f / 4096.0f); xt[15] = v3.w * (1.0f / 262144.0f);
  } else {
    xt[0] = v0.x; xt[1] = v0.y; xt[2] = v0.z; xt[3] = v0.w;
    xt[4] = v1.x; xt[5] = v1.y; xt[6] = v1.z; xt[7] = v1.w;
    xt[8] = v2.x; xt[9] = v2.y; xt[10] = v2.z; xt[11] = v2.w;
    xt[12] = v3.x; xt[13] = v3.y; xt[14] = v3.z; xt[15] = v3.w;
  }
  return sv.x + sv.y + sv.z + sv.w;
}

template <int BITS>
inline float q4_load_xt16(const device OxilActT* p, thread float* xt) {
  return q4_pack_xt16<BITS>(q4_act_ld4(p), q4_act_ld4(p + 4u), q4_act_ld4(p + 8u), q4_act_ld4(p + 12u), xt);
}

template <int BITS>
inline float q4_load_tg_xt16(const threadgroup OxilActT* p, thread float* xt) {
  return q4_pack_xt16<BITS>(q4_tg_ld4(p), q4_tg_ld4(p + 4u), q4_tg_ld4(p + 8u), q4_tg_ld4(p + 12u), xt);
}

template <int BITS>
inline float q4_qdot16(
    const device uint8_t* p, const thread float* xt, float sc, float bi, float sx, bool wf16 = false) {
  if constexpr (BITS == 0) {
    return (dot(float4(xt[0], xt[1], xt[2], xt[3]), q4_w16_ld4(p, wf16))
          + dot(float4(xt[4], xt[5], xt[6], xt[7]), q4_w16_ld4(p + 8u, wf16)))
         + (dot(float4(xt[8], xt[9], xt[10], xt[11]), q4_w16_ld4(p + 16u, wf16))
          + dot(float4(xt[12], xt[13], xt[14], xt[15]), q4_w16_ld4(p + 24u, wf16)));
  }
  if (BITS == 4) {
    const uint2 wv = ((const device uint2*)p)[0];
    const uint32_t wl = wv.x, wh = wv.y;
    const uint32_t wlh = wl >> 16u, whh = wh >> 16u;
    const float a0 = fma(xt[0],  float(wl  & 0x000Fu), fma(xt[1],  float(wl  & 0x00F0u),
                     fma(xt[2],  float(wl  & 0x0F00u), xt[3]  * float(wl  & 0xF000u))));
    const float a1 = fma(xt[4],  float(wlh & 0x000Fu), fma(xt[5],  float(wlh & 0x00F0u),
                     fma(xt[6],  float(wlh & 0x0F00u), xt[7]  * float(wlh & 0xF000u))));
    const float a2 = fma(xt[8],  float(wh  & 0x000Fu), fma(xt[9],  float(wh  & 0x00F0u),
                     fma(xt[10], float(wh  & 0x0F00u), xt[11] * float(wh  & 0xF000u))));
    const float a3 = fma(xt[12], float(whh & 0x000Fu), fma(xt[13], float(whh & 0x00F0u),
                     fma(xt[14], float(whh & 0x0F00u), xt[15] * float(whh & 0xF000u))));
    return fma(sc, (a0 + a1) + (a2 + a3), bi * sx);
  }
  if (BITS == 3) {
    const device uint16_t* u = (const device uint16_t*)p;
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
  }
  if (BITS == 6) {
    const device uint32_t* up = (const device uint32_t*)p;
    const uint32_t a0 = up[0], a1 = up[1], a2 = up[2];
    const uint32_t t0 = a0, t1 = (a0 >> 24u) | (a1 << 8u), t2 = (a1 >> 16u) | (a2 << 16u), t3 = a2 >> 8u;
    const float r0 = fma(xt[0], float(t0 & 0x3Fu), fma(xt[1], float(t0 & 0xFC0u), fma(xt[2], float(t0 & 0x3F000u), xt[3] * float(t0 & 0xFC0000u))));
    const float r1 = fma(xt[4], float(t1 & 0x3Fu), fma(xt[5], float(t1 & 0xFC0u), fma(xt[6], float(t1 & 0x3F000u), xt[7] * float(t1 & 0xFC0000u))));
    const float r2 = fma(xt[8], float(t2 & 0x3Fu), fma(xt[9], float(t2 & 0xFC0u), fma(xt[10], float(t2 & 0x3F000u), xt[11] * float(t2 & 0xFC0000u))));
    const float r3 = fma(xt[12], float(t3 & 0x3Fu), fma(xt[13], float(t3 & 0xFC0u), fma(xt[14], float(t3 & 0x3F000u), xt[15] * float(t3 & 0xFC0000u))));
    return fma(sc, (r0 + r1) + (r2 + r3), bi * sx);
  }
  if (BITS == 2) {
    const uint32_t v = ((const device uint32_t*)p)[0];
    const uint32_t v1 = v >> 8u, v2 = v >> 16u, v3 = v >> 24u;
    const float r0 = fma(xt[0], float(v  & 0x03u), fma(xt[1], float(v  & 0x0Cu), fma(xt[2], float(v  & 0x30u), xt[3]  * float(v  & 0xC0u))));
    const float r1 = fma(xt[4], float(v1 & 0x03u), fma(xt[5], float(v1 & 0x0Cu), fma(xt[6], float(v1 & 0x30u), xt[7]  * float(v1 & 0xC0u))));
    const float r2 = fma(xt[8], float(v2 & 0x03u), fma(xt[9], float(v2 & 0x0Cu), fma(xt[10], float(v2 & 0x30u), xt[11] * float(v2 & 0xC0u))));
    const float r3 = fma(xt[12], float(v3 & 0x03u), fma(xt[13], float(v3 & 0x0Cu), fma(xt[14], float(v3 & 0x30u), xt[15] * float(v3 & 0xC0u))));
    return fma(sc, (r0 + r1) + (r2 + r3), bi * sx);
  }
  float4 q0, q1, q2, q3;
  if (BITS == 8) {
    const uint4 wv = ((const device uint4*)p)[0];
    q0 = float4(as_type<uchar4>(wv.x)); q1 = float4(as_type<uchar4>(wv.y));
    q2 = float4(as_type<uchar4>(wv.z)); q3 = float4(as_type<uchar4>(wv.w));
  } else {
    const uint32_t lo0 = uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u);
    const uint32_t hi0 = uint32_t(p[4]);
    const uint32_t lo1 = uint32_t(p[5]) | (uint32_t(p[6]) << 8u) | (uint32_t(p[7]) << 16u) | (uint32_t(p[8]) << 24u);
    const uint32_t hi1 = uint32_t(p[9]);
    q0 = float4(float(lo0 & 0x1fu), float((lo0 >> 5) & 0x1fu), float((lo0 >> 10) & 0x1fu), float((lo0 >> 15) & 0x1fu));
    q1 = float4(float((lo0 >> 20) & 0x1fu), float((lo0 >> 25) & 0x1fu), float((lo0 >> 30) | ((hi0 & 7u) << 2)), float((hi0 >> 3) & 0x1fu));
    q2 = float4(float(lo1 & 0x1fu), float((lo1 >> 5) & 0x1fu), float((lo1 >> 10) & 0x1fu), float((lo1 >> 15) & 0x1fu));
    q3 = float4(float((lo1 >> 20) & 0x1fu), float((lo1 >> 25) & 0x1fu), float((lo1 >> 30) | ((hi1 & 7u) << 2)), float((hi1 >> 3) & 0x1fu));
  }
  const float acc = dot(float4(xt[0], xt[1], xt[2], xt[3]), q0)
                  + dot(float4(xt[4], xt[5], xt[6], xt[7]), q1)
                  + dot(float4(xt[8], xt[9], xt[10], xt[11]), q2)
                  + dot(float4(xt[12], xt[13], xt[14], xt[15]), q3);
  return fma(sc, acc, bi * sx);
}

template <int BITS>
inline void q4_dequant16_sram(
    const device uint8_t* p, float sf_raw, float bf_raw, threadgroup vec<OxilQ4MmaT, 4>* dst,
    bool wf16 = false) {
  if constexpr (BITS == 0) {
    const device ushort4* wp = (const device ushort4*)p;
#if OXIL_Q4_BF16_MMA
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      dst[j] = wf16 ? bfloat4(as_type<half4>(wp[j])) : as_type<bfloat4>(wp[j]);
    }
#else
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const float4 fv = wf16 ? float4(as_type<half4>(wp[j])) : as_type<float4>(uint4(wp[j]) << 16u);
      dst[j] = half4(fv * 64.0f);
    }
#endif
    return;
  }
#if !OXIL_Q4_BF16_MMA
  const half sc = half(sf_raw * 64.0f);
  const half bi = half(bf_raw * 64.0f);
  if (BITS == 4) {
    const uint2 wv = ((const device uint2*)p)[0];
    {
      const uint32_t u = wv.x;
      const half2 w04 = fma(as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w15 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w26 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w37 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
      dst[0] = half4(w04.x, w15.x, w26.x, w37.x);
      dst[1] = half4(w04.y, w15.y, w26.y, w37.y);
    }
    {
      const uint32_t u = wv.y;
      const half2 w04 = fma(as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w15 = fma(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w26 = fma(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w37 = fma(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h), sc, bi);
      dst[2] = half4(w04.x, w15.x, w26.x, w37.x);
      dst[3] = half4(w04.y, w15.y, w26.y, w37.y);
    }
  } else if (BITS == 8) {
    const uint4 wv = ((const device uint4*)p)[0];
    dst[0] = fma(half4(as_type<uchar4>(wv.x)), sc, bi);
    dst[1] = fma(half4(as_type<uchar4>(wv.y)), sc, bi);
    dst[2] = fma(half4(as_type<uchar4>(wv.z)), sc, bi);
    dst[3] = fma(half4(as_type<uchar4>(wv.w)), sc, bi);
  } else if (BITS == 6) {
    const device uint32_t* up = (const device uint32_t*)p;
    const uint32_t a0 = up[0], a1 = up[1], a2 = up[2];
    const uint32_t tv[4] = {a0, (a0 >> 24u) | (a1 << 8u), (a1 >> 16u) | (a2 << 16u), a2 >> 8u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t t = tv[i];
      const half2 lo = fma(as_type<half2>(((t & 0x3Fu) | (((t >> 6u) & 0x3Fu) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 hi = fma(as_type<half2>((((t >> 12u) & 0x3Fu) | (((t >> 18u) & 0x3Fu) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
      dst[i] = half4(lo, hi);
    }
  } else if (BITS == 3) {
    const device uint16_t* u = (const device uint16_t*)p;
    const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
    const uint32_t v0 = u0 | ((u1 & 0xFFu) << 16u);
    const uint32_t v1 = (u1 >> 8u) | (u2 << 8u);
    {
      const half2 w04 = fma(as_type<half2>(((v0 & 0x7u) | (((v0 >> 12u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w15 = fma(as_type<half2>((((v0 >> 3u) & 0x7u) | (((v0 >> 15u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w26 = fma(as_type<half2>((((v0 >> 6u) & 0x7u) | (((v0 >> 18u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w37 = fma(as_type<half2>((((v0 >> 9u) & 0x7u) | (((v0 >> 21u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
      dst[0] = half4(w04.x, w15.x, w26.x, w37.x);
      dst[1] = half4(w04.y, w15.y, w26.y, w37.y);
    }
    {
      const half2 w04 = fma(as_type<half2>(((v1 & 0x7u) | (((v1 >> 12u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w15 = fma(as_type<half2>((((v1 >> 3u) & 0x7u) | (((v1 >> 15u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w26 = fma(as_type<half2>((((v1 >> 6u) & 0x7u) | (((v1 >> 18u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
      const half2 w37 = fma(as_type<half2>((((v1 >> 9u) & 0x7u) | (((v1 >> 21u) & 0x7u) << 16u)) | 0x64006400u) - half2(1024.0h), sc, bi);
      dst[2] = half4(w04.x, w15.x, w26.x, w37.x);
      dst[3] = half4(w04.y, w15.y, w26.y, w37.y);
    }
  } else if (BITS == 2) {
    const uint32_t v = ((const device uint32_t*)p)[0];
    const half2 w0 = fma(as_type<half2>((v & 0x00030003u) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w1 = fma(as_type<half2>(((v >> 2u)  & 0x00030003u) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w2 = fma(as_type<half2>(((v >> 4u)  & 0x00030003u) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w3 = fma(as_type<half2>(((v >> 6u)  & 0x00030003u) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w4 = fma(as_type<half2>(((v >> 8u)  & 0x00030003u) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w5 = fma(as_type<half2>(((v >> 10u) & 0x00030003u) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w6 = fma(as_type<half2>(((v >> 12u) & 0x00030003u) | 0x64006400u) - half2(1024.0h), sc, bi);
    const half2 w7 = fma(as_type<half2>(((v >> 14u) & 0x00030003u) | 0x64006400u) - half2(1024.0h), sc, bi);
    dst[0] = half4(w0.x, w1.x, w2.x, w3.x); dst[1] = half4(w4.x, w5.x, w6.x, w7.x);
    dst[2] = half4(w0.y, w1.y, w2.y, w3.y); dst[3] = half4(w4.y, w5.y, w6.y, w7.y);
  } else {
    for (int h = 0; h < 2; ++h) {
      const device uint8_t* q = p + h * 5;
      const uint32_t lo = uint32_t(q[0]) | (uint32_t(q[1]) << 8)
                        | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24);
      const uint32_t hi = uint32_t(q[4]);
      dst[h * 2] = fma(half4(half(lo & 0x1fu), half((lo >> 5) & 0x1fu),
                             half((lo >> 10) & 0x1fu), half((lo >> 15) & 0x1fu)), sc, bi);
      dst[h * 2 + 1] = fma(half4(half((lo >> 20) & 0x1fu), half((lo >> 25) & 0x1fu),
                                 half((lo >> 30) | ((hi & 7u) << 2)), half((hi >> 3) & 0x1fu)), sc, bi);
    }
  }
#else
  if (BITS == 4) {
    const uint2 wv = ((const device uint2*)p)[0];
    {
      const uint32_t u = wv.x;
      const bfloat2 q04 = as_type<bfloat2>((u & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 q15 = as_type<bfloat2>(((u >> 4u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 q26 = as_type<bfloat2>(((u >> 8u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 q37 = as_type<bfloat2>(((u >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      dst[0] = bfloat4(fma(float4(q04.x, q15.x, q26.x, q37.x), sf_raw, bf_raw));
      dst[1] = bfloat4(fma(float4(q04.y, q15.y, q26.y, q37.y), sf_raw, bf_raw));
    }
    {
      const uint32_t u = wv.y;
      const bfloat2 q04 = as_type<bfloat2>((u & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 q15 = as_type<bfloat2>(((u >> 4u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 q26 = as_type<bfloat2>(((u >> 8u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 q37 = as_type<bfloat2>(((u >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      dst[2] = bfloat4(fma(float4(q04.x, q15.x, q26.x, q37.x), sf_raw, bf_raw));
      dst[3] = bfloat4(fma(float4(q04.y, q15.y, q26.y, q37.y), sf_raw, bf_raw));
    }
  } else if (BITS == 8) {
    const uint4 wv = ((const device uint4*)p)[0];
    dst[0] = bfloat4(fma(float4(as_type<uchar4>(wv.x)), sf_raw, bf_raw));
    dst[1] = bfloat4(fma(float4(as_type<uchar4>(wv.y)), sf_raw, bf_raw));
    dst[2] = bfloat4(fma(float4(as_type<uchar4>(wv.z)), sf_raw, bf_raw));
    dst[3] = bfloat4(fma(float4(as_type<uchar4>(wv.w)), sf_raw, bf_raw));
  } else if (BITS == 6) {
    const device uint32_t* up = (const device uint32_t*)p;
    const uint32_t a0 = up[0], a1 = up[1], a2 = up[2];
    const uint32_t tv[4] = {a0, (a0 >> 24u) | (a1 << 8u), (a1 >> 16u) | (a2 << 16u), a2 >> 8u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t t = tv[i];
      const bfloat2 lo = as_type<bfloat2>(((t & 0x3Fu) | (((t >> 6u) & 0x3Fu) << 16u)) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 hi = as_type<bfloat2>((((t >> 12u) & 0x3Fu) | (((t >> 18u) & 0x3Fu) << 16u)) | 0x43004300u) - bfloat2(128.0bf);
      dst[i] = bfloat4(fma(float4(bfloat4(lo, hi)), sf_raw, bf_raw));
    }
  } else if (BITS == 3) {
    const device uint16_t* u = (const device uint16_t*)p;
    const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
    const uint32_t v0 = u0 | ((u1 & 0xFFu) << 16u);
    const uint32_t v1 = (u1 >> 8u) | (u2 << 8u);
    const uint32_t v0h = v0 >> 12u, v1h = v1 >> 12u;
    const float4 sc3 = sf_raw * float4(1.0f, 1.0f / 8.0f, 1.0f / 64.0f, 1.0f / 512.0f);
    dst[0] = bfloat4(fma(float4(float(v0  & 0x007u), float(v0  & 0x038u),
                                float(v0  & 0x1C0u), float(v0  & 0xE00u)), sc3, bf_raw));
    dst[1] = bfloat4(fma(float4(float(v0h & 0x007u), float(v0h & 0x038u),
                                float(v0h & 0x1C0u), float(v0h & 0xE00u)), sc3, bf_raw));
    dst[2] = bfloat4(fma(float4(float(v1  & 0x007u), float(v1  & 0x038u),
                                float(v1  & 0x1C0u), float(v1  & 0xE00u)), sc3, bf_raw));
    dst[3] = bfloat4(fma(float4(float(v1h & 0x007u), float(v1h & 0x038u),
                                float(v1h & 0x1C0u), float(v1h & 0xE00u)), sc3, bf_raw));
  } else if (BITS == 2) {
    const uint32_t v = ((const device uint32_t*)p)[0];
    const bfloat2 q0 = as_type<bfloat2>((v & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q1 = as_type<bfloat2>(((v >> 2u)  & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q2 = as_type<bfloat2>(((v >> 4u)  & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q3 = as_type<bfloat2>(((v >> 6u)  & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q4 = as_type<bfloat2>(((v >> 8u)  & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q5 = as_type<bfloat2>(((v >> 10u) & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q6 = as_type<bfloat2>(((v >> 12u) & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q7 = as_type<bfloat2>(((v >> 14u) & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
    dst[0] = bfloat4(fma(float4(q0.x, q1.x, q2.x, q3.x), sf_raw, bf_raw));
    dst[1] = bfloat4(fma(float4(q4.x, q5.x, q6.x, q7.x), sf_raw, bf_raw));
    dst[2] = bfloat4(fma(float4(q0.y, q1.y, q2.y, q3.y), sf_raw, bf_raw));
    dst[3] = bfloat4(fma(float4(q4.y, q5.y, q6.y, q7.y), sf_raw, bf_raw));
  } else {
    for (int h = 0; h < 2; ++h) {
      const device uint8_t* q = p + h * 5;
      const uint32_t lo = uint32_t(q[0]) | (uint32_t(q[1]) << 8)
                        | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24);
      const uint32_t hi = uint32_t(q[4]);
      dst[h * 2] = bfloat4(fma(float4(float(lo & 0x1fu), float((lo >> 5) & 0x1fu),
                                      float((lo >> 10) & 0x1fu), float((lo >> 15) & 0x1fu)), sf_raw, bf_raw));
      dst[h * 2 + 1] = bfloat4(fma(float4(float((lo >> 20) & 0x1fu), float((lo >> 25) & 0x1fu),
                                          float((lo >> 30) | ((hi & 7u) << 2)), float((hi >> 3) & 0x1fu)), sf_raw, bf_raw));
    }
  }
#endif
}

inline float q4_half_simd_max(float v) {
  v = metal::max(v, simd_shuffle_xor(v, 8));
  v = metal::max(v, simd_shuffle_xor(v, 4));
  v = metal::max(v, simd_shuffle_xor(v, 2));
  v = metal::max(v, simd_shuffle_xor(v, 1));
  return v;
}

// High-bandwidth 128B/256B-coalesced Q4 32-element `uint4` dot helpers (pre-scaled `kNib` hoisted!).
inline float q4_nibble_dot8_pre(uint32_t w, float4 p0, float4 p1) {
  const uint32_t wh = w >> 16u;
  return fma(p0.x, float(w & 0x000Fu),
         fma(p0.y, float(w & 0x00F0u),
         fma(p0.z, float(w & 0x0F00u), p0.w * float(w & 0xF000u))))
       + fma(p1.x, float(wh & 0x000Fu),
         fma(p1.y, float(wh & 0x00F0u),
         fma(p1.z, float(wh & 0x0F00u), p1.w * float(wh & 0xF000u))));
}

inline float q4_q4_dot32_1x1(uint4 wv, const device OxilActT* xp, float sc, float bi) {
  constexpr float4 kNib = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  float qs = 0.0f, xs = 0.0f;
  uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 v0 = q4_act_ld4(xp + uint(j) * 8u);
    const float4 v1 = q4_act_ld4(xp + uint(j) * 8u + 4u);
    const float4 sv = v0 + v1;
    xs += (sv.x + sv.y) + (sv.z + sv.w);
    qs += q4_nibble_dot8_pre(ww[j], v0 * kNib, v1 * kNib);
  }
  return fma(sc, qs, bi * xs);
}

inline void q4_q4_dot32_1x2(
    uint4 wv, const device OxilActT* xp0, const device OxilActT* xp1,
    float sc, float bi, thread float& a0, thread float& a1) {
  constexpr float4 kNib = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  float qs0 = 0.0f, qs1 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
  uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 u0 = q4_act_ld4(xp0 + uint(j) * 8u);
    const float4 u1 = q4_act_ld4(xp0 + uint(j) * 8u + 4u);
    const float4 s0 = u0 + u1;
    xs0 += (s0.x + s0.y) + (s0.z + s0.w);
    qs0 += q4_nibble_dot8_pre(ww[j], u0 * kNib, u1 * kNib);
    const float4 v0 = q4_act_ld4(xp1 + uint(j) * 8u);
    const float4 v1 = q4_act_ld4(xp1 + uint(j) * 8u + 4u);
    const float4 s1 = v0 + v1;
    xs1 += (s1.x + s1.y) + (s1.z + s1.w);
    qs1 += q4_nibble_dot8_pre(ww[j], v0 * kNib, v1 * kNib);
  }
  a0 = fma(sc, qs0, fma(bi, xs0, a0));
  a1 = fma(sc, qs1, fma(bi, xs1, a1));
}

inline void q4_q4_dot32_2x1(
    uint4 wv0, uint4 wv1, const device OxilActT* xp,
    float sc0, float bi0, float sc1, float bi1, thread float& a0, thread float& a1) {
  constexpr float4 kNib = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  float qs0 = 0.0f, qs1 = 0.0f, xs = 0.0f;
  uint32_t wa[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
  uint32_t wb[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 v0 = q4_act_ld4(xp + uint(j) * 8u);
    const float4 v1 = q4_act_ld4(xp + uint(j) * 8u + 4u);
    const float4 sv = v0 + v1;
    xs += (sv.x + sv.y) + (sv.z + sv.w);
    const float4 p0 = v0 * kNib, p1 = v1 * kNib;
    qs0 += q4_nibble_dot8_pre(wa[j], p0, p1);
    qs1 += q4_nibble_dot8_pre(wb[j], p0, p1);
  }
  a0 = fma(sc0, qs0, fma(bi0, xs, a0));
  a1 = fma(sc1, qs1, fma(bi1, xs, a1));
}

inline void q4_q4_dot32_2x2(
    uint4 wv0, uint4 wv1, const device OxilActT* xp0, const device OxilActT* xp1,
    float sc0, float bi0, float sc1, float bi1,
    thread float& a00, thread float& a10, thread float& a01, thread float& a11) {
  constexpr float4 kNib = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  float q00 = 0.0f, q10 = 0.0f, q01 = 0.0f, q11 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
  uint32_t wa[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
  uint32_t wb[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 u0 = q4_act_ld4(xp0 + uint(j) * 8u);
    const float4 u1 = q4_act_ld4(xp0 + uint(j) * 8u + 4u);
    const float4 s0 = u0 + u1;
    xs0 += (s0.x + s0.y) + (s0.z + s0.w);
    const float4 pu0 = u0 * kNib, pu1 = u1 * kNib;
    q00 += q4_nibble_dot8_pre(wa[j], pu0, pu1);
    q10 += q4_nibble_dot8_pre(wb[j], pu0, pu1);
    const float4 v0 = q4_act_ld4(xp1 + uint(j) * 8u);
    const float4 v1 = q4_act_ld4(xp1 + uint(j) * 8u + 4u);
    const float4 s1 = v0 + v1;
    xs1 += (s1.x + s1.y) + (s1.z + s1.w);
    const float4 pv0 = v0 * kNib, pv1 = v1 * kNib;
    q01 += q4_nibble_dot8_pre(wa[j], pv0, pv1);
    q11 += q4_nibble_dot8_pre(wb[j], pv0, pv1);
  }
  a00 = fma(sc0, q00, fma(bi0, xs0, a00));
  a10 = fma(sc1, q10, fma(bi1, xs0, a10));
  a01 = fma(sc0, q01, fma(bi0, xs1, a01));
  a11 = fma(sc1, q11, fma(bi1, xs1, a11));
}

inline void q4_q4_dot32_tg_2x1(
    uint4 wv0, uint4 wv1, const threadgroup OxilActT* xp,
    float sc0, float bi0, float sc1, float bi1, thread float& a0, thread float& a1) {
  constexpr float4 kNib = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  float qs0 = 0.0f, qs1 = 0.0f, xs = 0.0f;
  uint32_t wa[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
  uint32_t wb[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 v0 = q4_tg_ld4(xp + uint(j) * 8u);
    const float4 v1 = q4_tg_ld4(xp + uint(j) * 8u + 4u);
    const float4 sv = v0 + v1;
    xs += (sv.x + sv.y) + (sv.z + sv.w);
    const float4 p0 = v0 * kNib, p1 = v1 * kNib;
    qs0 += q4_nibble_dot8_pre(wa[j], p0, p1);
    qs1 += q4_nibble_dot8_pre(wb[j], p0, p1);
  }
  a0 = fma(sc0, qs0, fma(bi0, xs, a0));
  a1 = fma(sc1, qs1, fma(bi1, xs, a1));
}

inline float q4_q4_dot32_tg_1x1(uint4 wv, const threadgroup OxilActT* xp, float sc, float bi) {
  constexpr float4 kNib = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  float qs = 0.0f, xs = 0.0f;
  uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 v0 = q4_tg_ld4(xp + uint(j) * 8u);
    const float4 v1 = q4_tg_ld4(xp + uint(j) * 8u + 4u);
    const float4 sv = v0 + v1;
    xs += (sv.x + sv.y) + (sv.z + sv.w);
    qs += q4_nibble_dot8_pre(ww[j], v0 * kNib, v1 * kNib);
  }
  return fma(sc, qs, bi * xs);
}

inline void q4_q4_dot32_tg_1x2(
    uint4 wv, const threadgroup OxilActT* xp0, const threadgroup OxilActT* xp1,
    float sc, float bi, thread float& a0, thread float& a1) {
  constexpr float4 kNib = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
  float qs0 = 0.0f, qs1 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
  uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 u0 = q4_tg_ld4(xp0 + uint(j) * 8u);
    const float4 u1 = q4_tg_ld4(xp0 + uint(j) * 8u + 4u);
    const float4 s0 = u0 + u1;
    xs0 += (s0.x + s0.y) + (s0.z + s0.w);
    qs0 += q4_nibble_dot8_pre(ww[j], u0 * kNib, u1 * kNib);
    const float4 v0 = q4_tg_ld4(xp1 + uint(j) * 8u);
    const float4 v1 = q4_tg_ld4(xp1 + uint(j) * 8u + 4u);
    const float4 s1 = v0 + v1;
    xs1 += (s1.x + s1.y) + (s1.z + s1.w);
    qs1 += q4_nibble_dot8_pre(ww[j], v0 * kNib, v1 * kNib);
  }
  a0 = fma(sc, qs0, fma(bi, xs0, a0));
  a1 = fma(sc, qs1, fma(bi, xs1, a1));
}
)";
  src += build_qwen4_quant_dot32_source();
  return src;
}

}  // namespace oxil::metal
