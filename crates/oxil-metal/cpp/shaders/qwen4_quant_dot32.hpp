#pragma once

#include <string>

namespace oxil::metal {

// Clean-room zero-stack-array 16-elem & 32-elem coalesced dot helpers for ALL affine bit-widths
// (`BITS in {2, 3, 4, 6, 8}`), shared across MoE small/L1, HC fused L=1..2, and QMV/argmax.
// Requires `OxilActT`, `q4_act_ld4`, `q4_tg_ld4`, and `q4_nibble_dot8_pre` from `qwen4_quant_helpers.hpp`.
inline std::string build_qwen4_quant_dot32_source() {
  return R"(
inline float q4_two_dot8_pre(uint32_t w16, float4 p0, float4 p1) {
  const uint32_t wh = w16 >> 8u;
  return fma(p0.x, float(w16 & 0x03u),
         fma(p0.y, float(w16 & 0x0Cu),
         fma(p0.z, float(w16 & 0x30u), p0.w * float(w16 & 0xC0u))))
       + fma(p1.x, float(wh  & 0x03u),
         fma(p1.y, float(wh  & 0x0Cu),
         fma(p1.z, float(wh  & 0x30u), p1.w * float(wh  & 0xC0u))));
}

inline float q4_tri_dot8_pre(uint32_t v24, float4 p0, float4 p1) {
  const uint32_t vh = v24 >> 12u;
  return fma(p0.x, float(v24 & 0x007u),
         fma(p0.y, float(v24 & 0x038u),
         fma(p0.z, float(v24 & 0x1C0u), p0.w * float(v24 & 0xE00u))))
       + fma(p1.x, float(vh  & 0x007u),
         fma(p1.y, float(vh  & 0x038u),
         fma(p1.z, float(vh  & 0x1C0u), p1.w * float(vh  & 0xE00u))));
}

inline float q4_six_dot4_pre(uint32_t t24, float4 p) {
  return fma(p.x, float(t24 & 0x00003Fu),
         fma(p.y, float(t24 & 0x000FC0u),
         fma(p.z, float(t24 & 0x03F000u), p.w * float(t24 & 0xFC0000u))));
}

template <int BITS>
inline float4 q4_prescale_v4(float4 v) {
  if constexpr (BITS == 4) {
    return v;
  } else if constexpr (BITS == 3) {
    return v * float4(1.0f, 1.0f / 8.0f, 1.0f / 64.0f, 1.0f / 512.0f);
  } else if constexpr (BITS == 2) {
    return v * float4(1.0f, 0.25f, 1.0f / 16.0f, 1.0f / 64.0f);
  } else if constexpr (BITS == 6) {
    return v * float4(1.0f, 1.0f / 64.0f, 1.0f / 4096.0f, 1.0f / 262144.0f);
  } else {
    return v;
  }
}

// 16-element register-only dot product (pre-scaled `p0..p3`, zero stack array!).
template <int BITS>
inline float q4_reg16_dot(
    const device uint8_t* wp, float4 p0, float4 p1, float4 p2, float4 p3, bool wf16 = false) {
  if constexpr (BITS == 0) {
    return (dot(q4_w16_ld4(wp, wf16), p0) + dot(q4_w16_ld4(wp + 8u, wf16), p1))
         + (dot(q4_w16_ld4(wp + 16u, wf16), p2) + dot(q4_w16_ld4(wp + 24u, wf16), p3));
  } else if constexpr (BITS == 4) {
    const uint2 wv = ((const device uint2*)wp)[0];
    return q4_nibble_dot8_pre(wv.x, p0, p1) + q4_nibble_dot8_pre(wv.y, p2, p3);
  } else if constexpr (BITS == 8) {
    const uint4 wv = ((const device uint4*)wp)[0];
    return (dot(float4(as_type<uchar4>(wv.x)), p0) + dot(float4(as_type<uchar4>(wv.y)), p1))
         + (dot(float4(as_type<uchar4>(wv.z)), p2) + dot(float4(as_type<uchar4>(wv.w)), p3));
  } else if constexpr (BITS == 6) {
    const device uint32_t* up = (const device uint32_t*)wp;
    const uint32_t a0 = up[0], a1 = up[1], a2 = up[2];
    return (q4_six_dot4_pre(a0, p0) + q4_six_dot4_pre((a0 >> 24u) | (a1 << 8u), p1))
         + (q4_six_dot4_pre((a1 >> 16u) | (a2 << 16u), p2) + q4_six_dot4_pre(a2 >> 8u, p3));
  } else if constexpr (BITS == 3) {
    const device uint16_t* u = (const device uint16_t*)wp;
    const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
    const uint32_t v0 = u0 | ((u1 & 0xFFu) << 16u);
    const uint32_t v1 = (u1 >> 8u) | (u2 << 8u);
    return q4_tri_dot8_pre(v0, p0, p1) + q4_tri_dot8_pre(v1, p2, p3);
  } else if constexpr (BITS == 2) {
    const uint32_t w = ((const device uint32_t*)wp)[0];
    return q4_two_dot8_pre(w, p0, p1) + q4_two_dot8_pre(w >> 16u, p2, p3);
  } else {
    const uint32_t lo0 = uint32_t(wp[0]) | (uint32_t(wp[1]) << 8u)
                       | (uint32_t(wp[2]) << 16u) | (uint32_t(wp[3]) << 24u);
    const uint32_t hi0 = uint32_t(wp[4]);
    const uint32_t lo1 = uint32_t(wp[5]) | (uint32_t(wp[6]) << 8u)
                       | (uint32_t(wp[7]) << 16u) | (uint32_t(wp[8]) << 24u);
    const uint32_t hi1 = uint32_t(wp[9]);
    const float4 q0 = float4(float(lo0 & 0x1fu), float((lo0 >> 5) & 0x1fu),
                             float((lo0 >> 10) & 0x1fu), float((lo0 >> 15) & 0x1fu));
    const float4 q1 = float4(float((lo0 >> 20) & 0x1fu), float((lo0 >> 25) & 0x1fu),
                             float((lo0 >> 30) | ((hi0 & 7u) << 2)), float((hi0 >> 3) & 0x1fu));
    const float4 q2 = float4(float(lo1 & 0x1fu), float((lo1 >> 5) & 0x1fu),
                             float((lo1 >> 10) & 0x1fu), float((lo1 >> 15) & 0x1fu));
    const float4 q3 = float4(float((lo1 >> 20) & 0x1fu), float((lo1 >> 25) & 0x1fu),
                             float((lo1 >> 30) | ((hi1 & 7u) << 2)), float((hi1 >> 3) & 0x1fu));
    return (dot(p0, q0) + dot(p1, q1)) + (dot(p2, q2) + dot(p3, q3));
  }
}

// Single-weight-read 16-element dual-token dot (`count == 2` MoE `down_ni512_fast`).
template <int BITS>
inline void q4_reg16_dot_m2(
    const device uint8_t* wp,
    float4 p0, float4 p1, float4 p2, float4 p3,
    float4 q0, float4 q1, float4 q2, float4 q3,
    thread float& r0, thread float& r1, bool wf16 = false) {
  if constexpr (BITS == 0) {
    const float4 w0 = q4_w16_ld4(wp, wf16), w1 = q4_w16_ld4(wp + 8u, wf16);
    const float4 w2 = q4_w16_ld4(wp + 16u, wf16), w3 = q4_w16_ld4(wp + 24u, wf16);
    r0 = (dot(w0, p0) + dot(w1, p1)) + (dot(w2, p2) + dot(w3, p3));
    r1 = (dot(w0, q0) + dot(w1, q1)) + (dot(w2, q2) + dot(w3, q3));
  } else if constexpr (BITS == 4) {
    const uint2 wv = ((const device uint2*)wp)[0];
    float4 w0, w1, w2, w3;
    q4_nibble_unpack8_fp16(wv.x, w0, w1);
    q4_nibble_unpack8_fp16(wv.y, w2, w3);
    r0 = (dot(w0, p0) + dot(w1, p1)) + (dot(w2, p2) + dot(w3, p3));
    r1 = (dot(w0, q0) + dot(w1, q1)) + (dot(w2, q2) + dot(w3, q3));
  } else if constexpr (BITS == 8) {
    const uint4 wv = ((const device uint4*)wp)[0];
    const float4 w0 = float4(as_type<uchar4>(wv.x)), w1 = float4(as_type<uchar4>(wv.y));
    const float4 w2 = float4(as_type<uchar4>(wv.z)), w3 = float4(as_type<uchar4>(wv.w));
    r0 = (dot(w0, p0) + dot(w1, p1)) + (dot(w2, p2) + dot(w3, p3));
    r1 = (dot(w0, q0) + dot(w1, q1)) + (dot(w2, q2) + dot(w3, q3));
  } else if constexpr (BITS == 6) {
    const device uint32_t* up = (const device uint32_t*)wp;
    const uint32_t a0 = up[0], a1 = up[1], a2 = up[2];
    const uint32_t t1 = (a0 >> 24u) | (a1 << 8u), t2 = (a1 >> 16u) | (a2 << 16u), t3 = a2 >> 8u;
    r0 = (q4_six_dot4_pre(a0, p0) + q4_six_dot4_pre(t1, p1)) + (q4_six_dot4_pre(t2, p2) + q4_six_dot4_pre(t3, p3));
    r1 = (q4_six_dot4_pre(a0, q0) + q4_six_dot4_pre(t1, q1)) + (q4_six_dot4_pre(t2, q2) + q4_six_dot4_pre(t3, q3));
  } else if constexpr (BITS == 3) {
    const device uint16_t* u = (const device uint16_t*)wp;
    const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
    const uint32_t v0 = u0 | ((u1 & 0xFFu) << 16u), v1 = (u1 >> 8u) | (u2 << 8u);
    r0 = q4_tri_dot8_pre(v0, p0, p1) + q4_tri_dot8_pre(v1, p2, p3);
    r1 = q4_tri_dot8_pre(v0, q0, q1) + q4_tri_dot8_pre(v1, q2, q3);
  } else if constexpr (BITS == 2) {
    const uint32_t w = ((const device uint32_t*)wp)[0];
    r0 = q4_two_dot8_pre(w, p0, p1) + q4_two_dot8_pre(w >> 16u, p2, p3);
    r1 = q4_two_dot8_pre(w, q0, q1) + q4_two_dot8_pre(w >> 16u, q2, q3);
  } else {
    r0 = q4_reg16_dot<BITS>(wp, p0, p1, p2, p3, wf16);
    r1 = q4_reg16_dot<BITS>(wp, q0, q1, q2, q3, wf16);
  }
}

// 32-element coalesced dual-row dot product (`BITS in {0(dense), 2, 3, 4, 6, 8}`, 2x activation reuse!).
template <int BITS>
inline void q4_dot32_2x1(
    const device uint8_t* wpa, const device uint8_t* wpb, const device OxilActT* xp,
    float sc0, float bi0, float sc1, float bi1, thread float& a0, thread float& a1,
    bool wf16 = false) {
  if constexpr (BITS == 0) {
    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float4 v = q4_act_ld4(xp + uint(j) * 4u);
      d0 += dot(q4_w16_ld4(wpa + uint(j) * 8u, wf16), v);
      d1 += dot(q4_w16_ld4(wpb + uint(j) * 8u, wf16), v);
    }
    a0 += d0;
    a1 += d1;
    return;
  } else if constexpr (BITS == 4) {
    q4_q4_dot32_2x1(
        ((const device uint4*)wpa)[0], ((const device uint4*)wpb)[0],
        xp, sc0, bi0, sc1, bi1, a0, a1);
    return;
  }
  float qs0 = 0.0f, qs1 = 0.0f, xs = 0.0f;
  if constexpr (BITS == 3) {
    const device uint32_t* ua = (const device uint32_t*)wpa;
    const device uint32_t* ub = (const device uint32_t*)wpb;
    const uint32_t a0w = ua[0], a1w = ua[1], a2w = ua[2];
    const uint32_t b0w = ub[0], b1w = ub[1], b2w = ub[2];
    const uint32_t va[4] = {a0w, (a0w >> 24u) | ((a1w & 0xFFFFu) << 8u), (a1w >> 16u) | ((a2w & 0xFFu) << 16u), a2w >> 8u};
    const uint32_t vb[4] = {b0w, (b0w >> 24u) | ((b1w & 0xFFFFu) << 8u), (b1w >> 16u) | ((b2w & 0xFFu) << 16u), b2w >> 8u};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 v0 = q4_act_ld4(xp + uint(j) * 8u), v1 = q4_act_ld4(xp + uint(j) * 8u + 4u);
      const float4 sv = v0 + v1;
      xs += (sv.x + sv.y) + (sv.z + sv.w);
      const float4 p0 = q4_prescale_v4<3>(v0), p1 = q4_prescale_v4<3>(v1);
      qs0 += q4_tri_dot8_pre(va[j], p0, p1);
      qs1 += q4_tri_dot8_pre(vb[j], p0, p1);
    }
  } else {
    constexpr size_t B16 = size_t(BITS) * 2u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const device OxilActT* xh = xp + uint(h) * 16u;
      const float4 v0 = q4_act_ld4(xh), v1 = q4_act_ld4(xh + 4u);
      const float4 v2 = q4_act_ld4(xh + 8u), v3 = q4_act_ld4(xh + 12u);
      const float4 sv = (v0 + v1) + (v2 + v3);
      xs += (sv.x + sv.y) + (sv.z + sv.w);
      const float4 p0 = q4_prescale_v4<BITS>(v0), p1 = q4_prescale_v4<BITS>(v1);
      const float4 p2 = q4_prescale_v4<BITS>(v2), p3 = q4_prescale_v4<BITS>(v3);
      qs0 += q4_reg16_dot<BITS>(wpa + size_t(h) * B16, p0, p1, p2, p3);
      qs1 += q4_reg16_dot<BITS>(wpb + size_t(h) * B16, p0, p1, p2, p3);
    }
  }
  a0 = fma(sc0, qs0, fma(bi0, xs, a0));
  a1 = fma(sc1, qs1, fma(bi1, xs, a1));
}

// 32-element coalesced dual-row dual-token dot product (`BITS in {0(dense), 2, 3, 4, 6, 8}`).
template <int BITS>
inline void q4_dot32_2x2(
    const device uint8_t* wpa, const device uint8_t* wpb,
    const device OxilActT* xp0, const device OxilActT* xp1,
    float sc0, float bi0, float sc1, float bi1,
    thread float& a00, thread float& a10, thread float& a01, thread float& a11,
    bool wf16 = false) {
  if constexpr (BITS == 0) {
    float d00 = 0.0f, d10 = 0.0f, d01 = 0.0f, d11 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float4 wa = q4_w16_ld4(wpa + uint(j) * 8u, wf16);
      const float4 wb = q4_w16_ld4(wpb + uint(j) * 8u, wf16);
      const float4 u = q4_act_ld4(xp0 + uint(j) * 4u);
      const float4 v = q4_act_ld4(xp1 + uint(j) * 4u);
      d00 += dot(wa, u); d10 += dot(wb, u);
      d01 += dot(wa, v); d11 += dot(wb, v);
    }
    a00 += d00; a10 += d10; a01 += d01; a11 += d11;
    return;
  } else if constexpr (BITS == 4) {
    q4_q4_dot32_2x2(
        ((const device uint4*)wpa)[0], ((const device uint4*)wpb)[0],
        xp0, xp1, sc0, bi0, sc1, bi1, a00, a10, a01, a11);
    return;
  }
  float q00 = 0.0f, q10 = 0.0f, q01 = 0.0f, q11 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
  if constexpr (BITS == 3) {
    const device uint32_t* ua = (const device uint32_t*)wpa;
    const device uint32_t* ub = (const device uint32_t*)wpb;
    const uint32_t a0w = ua[0], a1w = ua[1], a2w = ua[2];
    const uint32_t b0w = ub[0], b1w = ub[1], b2w = ub[2];
    const uint32_t va[4] = {a0w, (a0w >> 24u) | ((a1w & 0xFFFFu) << 8u), (a1w >> 16u) | ((a2w & 0xFFu) << 16u), a2w >> 8u};
    const uint32_t vb[4] = {b0w, (b0w >> 24u) | ((b1w & 0xFFFFu) << 8u), (b1w >> 16u) | ((b2w & 0xFFu) << 16u), b2w >> 8u};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 u0 = q4_act_ld4(xp0 + uint(j) * 8u), u1 = q4_act_ld4(xp0 + uint(j) * 8u + 4u);
      const float4 s0 = u0 + u1; xs0 += (s0.x + s0.y) + (s0.z + s0.w);
      const float4 pu0 = q4_prescale_v4<3>(u0), pu1 = q4_prescale_v4<3>(u1);
      q00 += q4_tri_dot8_pre(va[j], pu0, pu1);
      q10 += q4_tri_dot8_pre(vb[j], pu0, pu1);
      const float4 v0 = q4_act_ld4(xp1 + uint(j) * 8u), v1 = q4_act_ld4(xp1 + uint(j) * 8u + 4u);
      const float4 s1 = v0 + v1; xs1 += (s1.x + s1.y) + (s1.z + s1.w);
      const float4 pv0 = q4_prescale_v4<3>(v0), pv1 = q4_prescale_v4<3>(v1);
      q01 += q4_tri_dot8_pre(va[j], pv0, pv1);
      q11 += q4_tri_dot8_pre(vb[j], pv0, pv1);
    }
  } else {
    constexpr size_t B16 = size_t(BITS) * 2u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const device OxilActT* xh0 = xp0 + uint(h) * 16u;
      const float4 u0 = q4_act_ld4(xh0), u1 = q4_act_ld4(xh0 + 4u);
      const float4 u2 = q4_act_ld4(xh0 + 8u), u3 = q4_act_ld4(xh0 + 12u);
      const float4 s0 = (u0 + u1) + (u2 + u3); xs0 += (s0.x + s0.y) + (s0.z + s0.w);
      const float4 pu0 = q4_prescale_v4<BITS>(u0), pu1 = q4_prescale_v4<BITS>(u1);
      const float4 pu2 = q4_prescale_v4<BITS>(u2), pu3 = q4_prescale_v4<BITS>(u3);
      q00 += q4_reg16_dot<BITS>(wpa + size_t(h) * B16, pu0, pu1, pu2, pu3);
      q10 += q4_reg16_dot<BITS>(wpb + size_t(h) * B16, pu0, pu1, pu2, pu3);
      const device OxilActT* xh1 = xp1 + uint(h) * 16u;
      const float4 v0 = q4_act_ld4(xh1), v1 = q4_act_ld4(xh1 + 4u);
      const float4 v2 = q4_act_ld4(xh1 + 8u), v3 = q4_act_ld4(xh1 + 12u);
      const float4 s1 = (v0 + v1) + (v2 + v3); xs1 += (s1.x + s1.y) + (s1.z + s1.w);
      const float4 pv0 = q4_prescale_v4<BITS>(v0), pv1 = q4_prescale_v4<BITS>(v1);
      const float4 pv2 = q4_prescale_v4<BITS>(v2), pv3 = q4_prescale_v4<BITS>(v3);
      q01 += q4_reg16_dot<BITS>(wpa + size_t(h) * B16, pv0, pv1, pv2, pv3);
      q11 += q4_reg16_dot<BITS>(wpb + size_t(h) * B16, pv0, pv1, pv2, pv3);
    }
  }
  a00 = fma(sc0, q00, fma(bi0, xs0, a00));
  a10 = fma(sc1, q10, fma(bi1, xs0, a10));
  a01 = fma(sc0, q01, fma(bi0, xs1, a01));
  a11 = fma(sc1, q11, fma(bi1, xs1, a11));
}

// Threadgroup-activation variants for `oxil_q4_hc_norm_down_l12` & `oxil_q4_hc_up_mix_l12`.
template <int BITS>
inline float q4_dot32_tg_1x1(
    const device uint8_t* wp, const threadgroup OxilActT* xp, float sc, float bi) {
  if constexpr (BITS == 4) {
    return q4_q4_dot32_tg_1x1(((const device uint4*)wp)[0], xp, sc, bi);
  }
  float qs = 0.0f, xs = 0.0f;
  if constexpr (BITS == 3) {
    const device uint32_t* up = (const device uint32_t*)wp;
    const uint32_t w0 = up[0], w1 = up[1], w2 = up[2];
    const uint32_t vv[4] = {w0, (w0 >> 24u) | ((w1 & 0xFFFFu) << 8u), (w1 >> 16u) | ((w2 & 0xFFu) << 16u), w2 >> 8u};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 v0 = q4_tg_ld4(xp + uint(j) * 8u), v1 = q4_tg_ld4(xp + uint(j) * 8u + 4u);
      const float4 sv = v0 + v1; xs += (sv.x + sv.y) + (sv.z + sv.w);
      qs += q4_tri_dot8_pre(vv[j], q4_prescale_v4<3>(v0), q4_prescale_v4<3>(v1));
    }
  } else {
    constexpr size_t B16 = size_t(BITS) * 2u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const threadgroup OxilActT* xh = xp + uint(h) * 16u;
      const float4 v0 = q4_tg_ld4(xh), v1 = q4_tg_ld4(xh + 4u);
      const float4 v2 = q4_tg_ld4(xh + 8u), v3 = q4_tg_ld4(xh + 12u);
      const float4 sv = (v0 + v1) + (v2 + v3); xs += (sv.x + sv.y) + (sv.z + sv.w);
      qs += q4_reg16_dot<BITS>(wp + size_t(h) * B16, q4_prescale_v4<BITS>(v0), q4_prescale_v4<BITS>(v1),
                               q4_prescale_v4<BITS>(v2), q4_prescale_v4<BITS>(v3));
    }
  }
  return fma(sc, qs, bi * xs);
}

template <int BITS>
inline void q4_dot32_tg_2x1(
    const device uint8_t* wpa, const device uint8_t* wpb, const threadgroup OxilActT* xp,
    float sc0, float bi0, float sc1, float bi1, thread float& a0, thread float& a1) {
  if constexpr (BITS == 4) {
    q4_q4_dot32_tg_2x1(
        ((const device uint4*)wpa)[0], ((const device uint4*)wpb)[0],
        xp, sc0, bi0, sc1, bi1, a0, a1);
    return;
  }
  float qs0 = 0.0f, qs1 = 0.0f, xs = 0.0f;
  if constexpr (BITS == 3) {
    const device uint32_t* ua = (const device uint32_t*)wpa;
    const device uint32_t* ub = (const device uint32_t*)wpb;
    const uint32_t a0w = ua[0], a1w = ua[1], a2w = ua[2];
    const uint32_t b0w = ub[0], b1w = ub[1], b2w = ub[2];
    const uint32_t va[4] = {a0w, (a0w >> 24u) | ((a1w & 0xFFFFu) << 8u), (a1w >> 16u) | ((a2w & 0xFFu) << 16u), a2w >> 8u};
    const uint32_t vb[4] = {b0w, (b0w >> 24u) | ((b1w & 0xFFFFu) << 8u), (b1w >> 16u) | ((b2w & 0xFFu) << 16u), b2w >> 8u};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 v0 = q4_tg_ld4(xp + uint(j) * 8u), v1 = q4_tg_ld4(xp + uint(j) * 8u + 4u);
      const float4 sv = v0 + v1; xs += (sv.x + sv.y) + (sv.z + sv.w);
      const float4 p0 = q4_prescale_v4<3>(v0), p1 = q4_prescale_v4<3>(v1);
      qs0 += q4_tri_dot8_pre(va[j], p0, p1);
      qs1 += q4_tri_dot8_pre(vb[j], p0, p1);
    }
  } else {
    constexpr size_t B16 = size_t(BITS) * 2u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const threadgroup OxilActT* xh = xp + uint(h) * 16u;
      const float4 v0 = q4_tg_ld4(xh), v1 = q4_tg_ld4(xh + 4u);
      const float4 v2 = q4_tg_ld4(xh + 8u), v3 = q4_tg_ld4(xh + 12u);
      const float4 sv = (v0 + v1) + (v2 + v3); xs += (sv.x + sv.y) + (sv.z + sv.w);
      const float4 p0 = q4_prescale_v4<BITS>(v0), p1 = q4_prescale_v4<BITS>(v1);
      const float4 p2 = q4_prescale_v4<BITS>(v2), p3 = q4_prescale_v4<BITS>(v3);
      qs0 += q4_reg16_dot<BITS>(wpa + size_t(h) * B16, p0, p1, p2, p3);
      qs1 += q4_reg16_dot<BITS>(wpb + size_t(h) * B16, p0, p1, p2, p3);
    }
  }
  a0 = fma(sc0, qs0, fma(bi0, xs, a0));
  a1 = fma(sc1, qs1, fma(bi1, xs, a1));
}

template <int BITS>
inline void q4_dot32_tg_1x2(
    const device uint8_t* wp, const threadgroup OxilActT* xp0, const threadgroup OxilActT* xp1,
    float sc, float bi, thread float& a0, thread float& a1) {
  if constexpr (BITS == 4) {
    q4_q4_dot32_tg_1x2(((const device uint4*)wp)[0], xp0, xp1, sc, bi, a0, a1);
    return;
  }
  float qs0 = 0.0f, qs1 = 0.0f, xs0 = 0.0f, xs1 = 0.0f;
  if constexpr (BITS == 3) {
    const device uint32_t* up = (const device uint32_t*)wp;
    const uint32_t w0 = up[0], w1 = up[1], w2 = up[2];
    const uint32_t vv[4] = {w0, (w0 >> 24u) | ((w1 & 0xFFFFu) << 8u), (w1 >> 16u) | ((w2 & 0xFFu) << 16u), w2 >> 8u};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 u0 = q4_tg_ld4(xp0 + uint(j) * 8u), u1 = q4_tg_ld4(xp0 + uint(j) * 8u + 4u);
      const float4 s0 = u0 + u1; xs0 += (s0.x + s0.y) + (s0.z + s0.w);
      qs0 += q4_tri_dot8_pre(vv[j], q4_prescale_v4<3>(u0), q4_prescale_v4<3>(u1));
      const float4 v0 = q4_tg_ld4(xp1 + uint(j) * 8u), v1 = q4_tg_ld4(xp1 + uint(j) * 8u + 4u);
      const float4 s1 = v0 + v1; xs1 += (s1.x + s1.y) + (s1.z + s1.w);
      qs1 += q4_tri_dot8_pre(vv[j], q4_prescale_v4<3>(v0), q4_prescale_v4<3>(v1));
    }
  } else {
    constexpr size_t B16 = size_t(BITS) * 2u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const threadgroup OxilActT* xh0 = xp0 + uint(h) * 16u;
      const float4 u0 = q4_tg_ld4(xh0), u1 = q4_tg_ld4(xh0 + 4u);
      const float4 u2 = q4_tg_ld4(xh0 + 8u), u3 = q4_tg_ld4(xh0 + 12u);
      const float4 s0 = (u0 + u1) + (u2 + u3); xs0 += (s0.x + s0.y) + (s0.z + s0.w);
      qs0 += q4_reg16_dot<BITS>(wp + size_t(h) * B16, q4_prescale_v4<BITS>(u0), q4_prescale_v4<BITS>(u1),
                                q4_prescale_v4<BITS>(u2), q4_prescale_v4<BITS>(u3));
      const threadgroup OxilActT* xh1 = xp1 + uint(h) * 16u;
      const float4 v0 = q4_tg_ld4(xh1), v1 = q4_tg_ld4(xh1 + 4u);
      const float4 v2 = q4_tg_ld4(xh1 + 8u), v3 = q4_tg_ld4(xh1 + 12u);
      const float4 s1 = (v0 + v1) + (v2 + v3); xs1 += (s1.x + s1.y) + (s1.z + s1.w);
      qs1 += q4_reg16_dot<BITS>(wp + size_t(h) * B16, q4_prescale_v4<BITS>(v0), q4_prescale_v4<BITS>(v1),
                                q4_prescale_v4<BITS>(v2), q4_prescale_v4<BITS>(v3));
    }
  }
  a0 = fma(sc, qs0, fma(bi, xs0, a0));
  a1 = fma(sc, qs1, fma(bi, xs1, a1));
}
)";
}

}  // namespace oxil::metal
