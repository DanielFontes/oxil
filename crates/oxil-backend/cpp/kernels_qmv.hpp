#pragma once

#include <string>

namespace oxil::bridge {

// Shared Metal affine QMV helpers (`bits` in `{2, 3, 4, 5, 6, 8}`) matching libmlx bit-packing.
inline const std::string kQmvHeader = R"(
using namespace metal;

template <int BITS>
inline constexpr int oxil_vpt() {
  return (BITS == 8) ? 8 : 16;
}

inline float4 oxil_u8_f4(uint32_t w) {
  const uchar4 u = as_type<uchar4>(w);
  return float4(float(u.x), float(u.y), float(u.z), float(u.w));
}

inline float4 oxil_u4_lo_f4(uint32_t w) {
  return float4(float(w & 0xfu), float((w >> 4) & 0xfu),
                float((w >> 8) & 0xfu), float((w >> 12) & 0xfu));
}

inline float4 oxil_u4_hi_f4(uint32_t w) {
  return float4(float((w >> 16) & 0xfu), float((w >> 20) & 0xfu),
                float((w >> 24) & 0xfu), float((w >> 28) & 0xfu));
}

// Unpacks 16 contiguous MLX affine quantized weights starting at byte pointer `p`
// (`2 * BITS` bytes = 4/6/8/10/12/16 B for bits 2/3/4/5/6/8) using naturally aligned loads.
template <int BITS>
inline void oxil_unpack_q16(
    const device uint8_t* p,
    thread float4& q0, thread float4& q1, thread float4& q2, thread float4& q3) {
  if constexpr (BITS == 2) {
    const uint32_t w = ((const device uint32_t*)p)[0];
    q0 = float4(float(w & 3u), float((w >> 2) & 3u), float((w >> 4) & 3u), float((w >> 6) & 3u));
    q1 = float4(float((w >> 8) & 3u), float((w >> 10) & 3u), float((w >> 12) & 3u), float((w >> 14) & 3u));
    q2 = float4(float((w >> 16) & 3u), float((w >> 18) & 3u), float((w >> 20) & 3u), float((w >> 22) & 3u));
    q3 = float4(float((w >> 24) & 3u), float((w >> 26) & 3u), float((w >> 28) & 3u), float((w >> 30) & 3u));
  } else if constexpr (BITS == 3) {
    const device uint16_t* h = (const device uint16_t*)p;
    const uint32_t w0 = uint32_t(h[0]) | (uint32_t(h[1]) << 16);
    const uint32_t w1 = uint32_t(h[2]);
    q0 = float4(float(w0 & 7u), float((w0 >> 3) & 7u), float((w0 >> 6) & 7u), float((w0 >> 9) & 7u));
    q1 = float4(float((w0 >> 12) & 7u), float((w0 >> 15) & 7u), float((w0 >> 18) & 7u), float((w0 >> 21) & 7u));
    q2 = float4(float((w0 >> 24) & 7u), float((w0 >> 27) & 7u),
                float((w0 >> 30) | ((w1 & 1u) << 2)), float((w1 >> 1) & 7u));
    q3 = float4(float((w1 >> 4) & 7u), float((w1 >> 7) & 7u), float((w1 >> 10) & 7u), float((w1 >> 13) & 7u));
  } else if constexpr (BITS == 4) {
    const uint2 wv = ((const device uint2*)p)[0];
    q0 = oxil_u4_lo_f4(wv.x);
    q1 = oxil_u4_hi_f4(wv.x);
    q2 = oxil_u4_lo_f4(wv.y);
    q3 = oxil_u4_hi_f4(wv.y);
  } else if constexpr (BITS == 5) {
    const device uint16_t* h = (const device uint16_t*)p;
    const uint32_t w0 = uint32_t(h[0]) | (uint32_t(h[1]) << 16);
    const uint32_t w1 = uint32_t(h[2]) | (uint32_t(h[3]) << 16);
    const uint32_t w2 = uint32_t(h[4]);
    q0 = float4(float(w0 & 0x1fu), float((w0 >> 5) & 0x1fu),
                float((w0 >> 10) & 0x1fu), float((w0 >> 15) & 0x1fu));
    q1 = float4(float((w0 >> 20) & 0x1fu), float((w0 >> 25) & 0x1fu),
                float((w0 >> 30) | ((w1 & 0x7u) << 2)), float((w1 >> 3) & 0x1fu));
    q2 = float4(float((w1 >> 8) & 0x1fu), float((w1 >> 13) & 0x1fu),
                float((w1 >> 18) & 0x1fu), float((w1 >> 23) & 0x1fu));
    q3 = float4(float((w1 >> 28) | ((w2 & 0x1u) << 4)), float((w2 >> 1) & 0x1fu),
                float((w2 >> 6) & 0x1fu), float((w2 >> 11) & 0x1fu));
  } else if constexpr (BITS == 6) {
    const device uint32_t* w = (const device uint32_t*)p;
    const uint32_t w0 = w[0], w1 = w[1], w2 = w[2];
    q0 = float4(float(w0 & 0x3fu), float((w0 >> 6) & 0x3fu),
                float((w0 >> 12) & 0x3fu), float((w0 >> 18) & 0x3fu));
    q1 = float4(float((w0 >> 24) & 0x3fu), float((w0 >> 30) | ((w1 & 0xfu) << 2)),
                float((w1 >> 4) & 0x3fu), float((w1 >> 10) & 0x3fu));
    q2 = float4(float((w1 >> 16) & 0x3fu), float((w1 >> 22) & 0x3fu),
                float((w1 >> 28) | ((w2 & 0x3u) << 4)), float((w2 >> 2) & 0x3fu));
    q3 = float4(float((w2 >> 8) & 0x3fu), float((w2 >> 14) & 0x3fu),
                float((w2 >> 20) & 0x3fu), float(w2 >> 26));
  } else if constexpr (BITS == 8) {
    const uint4 wv = ((const device uint4*)p)[0];
    q0 = oxil_u8_f4(wv.x);
    q1 = oxil_u8_f4(wv.y);
    q2 = oxil_u8_f4(wv.z);
    q3 = oxil_u8_f4(wv.w);
  } else {
    static_assert(
        BITS == 2 || BITS == 3 || BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8,
        "oxil_unpack_q16 supports only affine bit-widths {2, 3, 4, 5, 6, 8}");
  }
}

template <int BITS>
inline void oxil_load_q16(
    const device uint8_t* base, size_t idx16,
    thread float4& q0, thread float4& q1, thread float4& q2, thread float4& q3) {
  oxil_unpack_q16<BITS>(base + idx16 * size_t(2 * BITS), q0, q1, q2, q3);
}

// Decodes 8 contiguous MLX affine quantized weights (`BITS` bytes, byte-aligned for all
// `BITS in {2,3,4,5,6,8}`) directly into pre-scaled `float4` pairs `w0, w1 = fma(q, sc, bi)`.
// Reused across multiple tokens in zero-barrier `qmv_wide` MoE & HC kernels (280-340 GB/s).
template <int BITS>
inline void oxil_dequant_q8_f4(
    const device uint8_t* p, float sc, float bi, thread float4& w0, thread float4& w1) {
  float4 q0, q1;
  if constexpr (BITS == 4) {
    const uint32_t w = ((const device uint32_t*)p)[0];
    q0 = oxil_u4_lo_f4(w);
    q1 = oxil_u4_hi_f4(w);
  } else if constexpr (BITS == 8) {
    const uint2 w = ((const device uint2*)p)[0];
    q0 = oxil_u8_f4(w.x);
    q1 = oxil_u8_f4(w.y);
  } else if constexpr (BITS == 2) {
    const uint16_t w = ((const device uint16_t*)p)[0];
    q0 = float4(float(w & 3u), float((w >> 2) & 3u), float((w >> 4) & 3u), float((w >> 6) & 3u));
    q1 = float4(float((w >> 8) & 3u), float((w >> 10) & 3u), float((w >> 12) & 3u), float((w >> 14) & 3u));
  } else if constexpr (BITS == 3) {
    const uint32_t w = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
    q0 = float4(float(w & 7u), float((w >> 3) & 7u), float((w >> 6) & 7u), float((w >> 9) & 7u));
    q1 = float4(float((w >> 12) & 7u), float((w >> 15) & 7u), float((w >> 18) & 7u), float((w >> 21) & 7u));
  } else if constexpr (BITS == 5) {
    const uint32_t w0 = uint32_t(p[0]) | (uint32_t(p[1]) << 8)
                      | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    const uint32_t w1 = uint32_t(p[4]);
    q0 = float4(float(w0 & 0x1fu), float((w0 >> 5) & 0x1fu),
                float((w0 >> 10) & 0x1fu), float((w0 >> 15) & 0x1fu));
    q1 = float4(float((w0 >> 20) & 0x1fu), float((w0 >> 25) & 0x1fu),
                float((w0 >> 30) | ((w1 & 0x7u) << 2)), float((w1 >> 3) & 0x1fu));
  } else if constexpr (BITS == 6) {
    const uint16_t h0 = ((const device uint16_t*)p)[0];
    const uint16_t h1 = ((const device uint16_t*)p)[1];
    const uint16_t h2 = ((const device uint16_t*)p)[2];
    const uint32_t lo = uint32_t(h0) | (uint32_t(h1) << 16);
    const uint32_t hi = uint32_t(h2);
    q0 = float4(float(lo & 0x3fu), float((lo >> 6) & 0x3fu),
                float((lo >> 12) & 0x3fu), float((lo >> 18) & 0x3fu));
    q1 = float4(float((lo >> 24) & 0x3fu), float((lo >> 30) | ((hi & 0xfu) << 2)),
                float((hi >> 4) & 0x3fu), float((hi >> 10) & 0x3fu));
  } else {
    static_assert(
        BITS == 2 || BITS == 3 || BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8,
        "oxil_dequant_q8_f4 supports only affine bit-widths {2, 3, 4, 5, 6, 8}");
  }
  w0 = fma(q0, sc, bi);
  w1 = fma(q1, sc, bi);
}

template <typename T, int VPT, int BITS>
inline float oxil_load_vec(const device T* x, thread float* xt) {
  float sum = 0.0f;
  if constexpr (BITS == 4) {
    for (int i = 0; i < VPT; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      xt[i] = float(x[i]);
      xt[i + 1] = float(x[i + 1]) / 16.0f;
      xt[i + 2] = float(x[i + 2]) / 256.0f;
      xt[i + 3] = float(x[i + 3]) / 4096.0f;
    }
  } else {
    for (int i = 0; i < VPT; ++i) {
      float v = float(x[i]);
      sum += v;
      xt[i] = v;
    }
  }
  return sum;
}

template <int VPT, int BITS>
inline float oxil_qdot(
    const device uint8_t* w,
    const thread float* xt,
    float scale,
    float bias,
    float sum) {
  float accum = 0.0f;
  if constexpr (BITS == 4 && VPT == 16) {
    const uint2 w2 = ((const device uint2*)w)[0];
    const uint32_t wl = w2.x, wh = w2.y;
    accum = xt[0] * float(wl & 0x000fu) + xt[1] * float(wl & 0x00f0u)
          + xt[2] * float(wl & 0x0f00u) + xt[3] * float(wl & 0xf000u)
          + xt[4] * float((wl >> 16) & 0x000fu) + xt[5] * float((wl >> 16) & 0x00f0u)
          + xt[6] * float((wl >> 16) & 0x0f00u) + xt[7] * float((wl >> 16) & 0xf000u)
          + xt[8] * float(wh & 0x000fu) + xt[9] * float(wh & 0x00f0u)
          + xt[10] * float(wh & 0x0f00u) + xt[11] * float(wh & 0xf000u)
          + xt[12] * float((wh >> 16) & 0x000fu) + xt[13] * float((wh >> 16) & 0x00f0u)
          + xt[14] * float((wh >> 16) & 0x0f00u) + xt[15] * float((wh >> 16) & 0xf000u);
  } else if constexpr (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < VPT / 4; ++i) {
      const uint16_t wi = ws[i];
      accum += xt[4 * i] * float(wi & 0x000fu)
             + xt[4 * i + 1] * float(wi & 0x00f0u)
             + xt[4 * i + 2] * float(wi & 0x0f00u)
             + xt[4 * i + 3] * float(wi & 0xf000u);
    }
  } else if constexpr (BITS == 8 && VPT == 8) {
    const uint2 w2 = ((const device uint2*)w)[0];
    const uchar4 w0 = as_type<uchar4>(w2.x);
    const uchar4 w1 = as_type<uchar4>(w2.y);
    accum = xt[0] * float(w0.x) + xt[1] * float(w0.y) + xt[2] * float(w0.z) + xt[3] * float(w0.w)
          + xt[4] * float(w1.x) + xt[5] * float(w1.y) + xt[6] * float(w1.z) + xt[7] * float(w1.w);
  } else if constexpr (VPT == 16) {
    float4 q0, q1, q2, q3;
    oxil_unpack_q16<BITS>(w, q0, q1, q2, q3);
    accum = dot(float4(xt[0], xt[1], xt[2], xt[3]), q0)
          + dot(float4(xt[4], xt[5], xt[6], xt[7]), q1)
          + dot(float4(xt[8], xt[9], xt[10], xt[11]), q2)
          + dot(float4(xt[12], xt[13], xt[14], xt[15]), q3);
  } else {
    static_assert(
        BITS == 2 || BITS == 3 || BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8,
        "oxil_qdot unsupported (VPT, BITS) specialization");
  }
  return scale * accum + sum * bias;
}

template <typename T, int K, int NA, int NB, int BITS, int GS, typename PtrSa, typename PtrSb>
METAL_FUNC void oxil_qmv_rows(
    const device uint8_t* wa,
    PtrSa sa,
    PtrSa ba,
    size_t row_a,
    const device uint8_t* wb,
    PtrSb sb,
    PtrSb bb,
    size_t row_b,
    const device T* x,
    uint lane,
    thread float* result) {
  constexpr int VPT = oxil_vpt<BITS>();
  constexpr int BLOCK = VPT * 32;
  constexpr int SCALE_STEP = GS / VPT;
  constexpr size_t ROW_BYTES = size_t(K) * size_t(BITS) / 8;
  constexpr size_t BLOCK_BYTES = size_t(BLOCK) * size_t(BITS) / 8;
  constexpr size_t LANE_BYTES = size_t(VPT) * size_t(BITS) / 8;
  constexpr size_t ROW_GROUPS = size_t(K / GS);
  const size_t lane_w = size_t(lane) * LANE_BYTES;
  const size_t lane_g = size_t(lane / SCALE_STEP);
  wa += row_a * ROW_BYTES + lane_w;
  sa += row_a * ROW_GROUPS + lane_g;
  ba += row_a * ROW_GROUPS + lane_g;
  wb += row_b * ROW_BYTES + lane_w;
  sb += row_b * ROW_GROUPS + lane_g;
  bb += row_b * ROW_GROUPS + lane_g;
  x += size_t(lane) * size_t(VPT);

  float xt[VPT];
  for (int r = 0; r < NA + NB; ++r) result[r] = 0.0f;
  for (int k = 0; k < K; k += BLOCK) {
    float sum = oxil_load_vec<T, VPT, BITS>(x, xt);
    for (int row = 0; row < NA + NB; ++row) {
      const bool a = row < NA;
      const size_t r = size_t(a ? row : row - NA);
      const device uint8_t* wl = (a ? wa : wb) + r * ROW_BYTES;
      float s = a ? float(sa[r * ROW_GROUPS]) : float(sb[r * ROW_GROUPS]);
      float b = a ? float(ba[r * ROW_GROUPS]) : float(bb[r * ROW_GROUPS]);
      result[row] += oxil_qdot<VPT, BITS>(wl, xt, s, b, sum);
    }
    wa += BLOCK_BYTES;
    wb += BLOCK_BYTES;
    sa += size_t(BLOCK / GS);
    ba += size_t(BLOCK / GS);
    sb += size_t(BLOCK / GS);
    bb += size_t(BLOCK / GS);
    x += size_t(BLOCK);
  }
  for (int r = 0; r < NA + NB; ++r) result[r] = simd_sum(result[r]);
}

template <typename T, int K_STRIDE, int K_LEN, int NA, int BITS, int GS>
METAL_FUNC void oxil_qmv_rows_slice(
    const device uint8_t* wa,
    const device T* sa,
    const device T* ba,
    size_t row_a,
    size_t k_off,
    const device T* x,
    uint lane,
    thread float* result) {
  constexpr int VPT = oxil_vpt<BITS>();
  constexpr int BLOCK = VPT * 32;
  constexpr int SCALE_STEP = GS / VPT;
  constexpr size_t ROW_BYTES = size_t(K_STRIDE) * size_t(BITS) / 8;
  constexpr size_t BLOCK_BYTES = size_t(BLOCK) * size_t(BITS) / 8;
  constexpr size_t LANE_BYTES = size_t(VPT) * size_t(BITS) / 8;
  constexpr size_t ROW_GROUPS = size_t(K_STRIDE / GS);
  wa += row_a * ROW_BYTES + (k_off * size_t(BITS) / 8) + size_t(lane) * LANE_BYTES;
  sa += row_a * ROW_GROUPS + (k_off / size_t(GS)) + size_t(lane / SCALE_STEP);
  ba += row_a * ROW_GROUPS + (k_off / size_t(GS)) + size_t(lane / SCALE_STEP);
  x += size_t(lane) * size_t(VPT);
  float xt[VPT];
  for (int r = 0; r < NA; ++r) result[r] = 0.0f;
  for (int k = 0; k < K_LEN; k += BLOCK) {
    float sum = oxil_load_vec<T, VPT, BITS>(x, xt);
    for (int r = 0; r < NA; ++r) {
      const device uint8_t* wl = wa + size_t(r) * ROW_BYTES;
      float s = float(sa[size_t(r) * ROW_GROUPS]);
      float b = float(ba[size_t(r) * ROW_GROUPS]);
      result[r] += oxil_qdot<VPT, BITS>(wl, xt, s, b, sum);
    }
    wa += BLOCK_BYTES;
    sa += size_t(BLOCK / GS);
    ba += size_t(BLOCK / GS);
    x += size_t(BLOCK);
  }
  for (int r = 0; r < NA; ++r) result[r] = simd_sum(result[r]);
}

template <int VPT, int BITS>
inline void oxil_qdot_l2(
    const device uint8_t* w,
    const thread float* xt0, float sum0,
    const thread float* xt1, float sum1,
    float scale, float bias,
    thread float& out0, thread float& out1) {
  float a0 = 0.0f, a1 = 0.0f;
  if constexpr (BITS == 4 && VPT == 16) {
    const uint2 w2 = ((const device uint2*)w)[0];
    const uint32_t wl = w2.x, wh = w2.y;
    const float f0 = float(wl & 0x000fu), f1 = float(wl & 0x00f0u);
    const float f2 = float(wl & 0x0f00u), f3 = float(wl & 0xf000u);
    a0 += xt0[0]*f0 + xt0[1]*f1 + xt0[2]*f2 + xt0[3]*f3;
    a1 += xt1[0]*f0 + xt1[1]*f1 + xt1[2]*f2 + xt1[3]*f3;
    const uint32_t wl1 = wl >> 16;
    const float f4 = float(wl1 & 0x000fu), f5 = float(wl1 & 0x00f0u);
    const float f6 = float(wl1 & 0x0f00u), f7 = float(wl1 & 0xf000u);
    a0 += xt0[4]*f4 + xt0[5]*f5 + xt0[6]*f6 + xt0[7]*f7;
    a1 += xt1[4]*f4 + xt1[5]*f5 + xt1[6]*f6 + xt1[7]*f7;
    const float f8 = float(wh & 0x000fu), f9 = float(wh & 0x00f0u);
    const float f10 = float(wh & 0x0f00u), f11 = float(wh & 0xf000u);
    a0 += xt0[8]*f8 + xt0[9]*f9 + xt0[10]*f10 + xt0[11]*f11;
    a1 += xt1[8]*f8 + xt1[9]*f9 + xt1[10]*f10 + xt1[11]*f11;
    const uint32_t wh1 = wh >> 16;
    const float f12 = float(wh1 & 0x000fu), f13 = float(wh1 & 0x00f0u);
    const float f14 = float(wh1 & 0x0f00u), f15 = float(wh1 & 0xf000u);
    a0 += xt0[12]*f12 + xt0[13]*f13 + xt0[14]*f14 + xt0[15]*f15;
    a1 += xt1[12]*f12 + xt1[13]*f13 + xt1[14]*f14 + xt1[15]*f15;
  } else if constexpr (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < VPT / 4; ++i) {
      const uint16_t wi = ws[i];
      const float f0 = float(wi & 0x000fu), f1 = float(wi & 0x00f0u);
      const float f2 = float(wi & 0x0f00u), f3 = float(wi & 0xf000u);
      a0 += xt0[4 * i] * f0 + xt0[4 * i + 1] * f1 + xt0[4 * i + 2] * f2 + xt0[4 * i + 3] * f3;
      a1 += xt1[4 * i] * f0 + xt1[4 * i + 1] * f1 + xt1[4 * i + 2] * f2 + xt1[4 * i + 3] * f3;
    }
  } else if constexpr (BITS == 8 && VPT == 8) {
    const uint2 w2 = ((const device uint2*)w)[0];
    const uchar4 w0 = as_type<uchar4>(w2.x);
    const uchar4 w1 = as_type<uchar4>(w2.y);
    const float f0 = float(w0.x), f1 = float(w0.y), f2 = float(w0.z), f3 = float(w0.w);
    const float f4 = float(w1.x), f5 = float(w1.y), f6 = float(w1.z), f7 = float(w1.w);
    a0 = xt0[0]*f0 + xt0[1]*f1 + xt0[2]*f2 + xt0[3]*f3 + xt0[4]*f4 + xt0[5]*f5 + xt0[6]*f6 + xt0[7]*f7;
    a1 = xt1[0]*f0 + xt1[1]*f1 + xt1[2]*f2 + xt1[3]*f3 + xt1[4]*f4 + xt1[5]*f5 + xt1[6]*f6 + xt1[7]*f7;
  } else if constexpr (VPT == 16) {
    float4 q0, q1, q2, q3;
    oxil_unpack_q16<BITS>(w, q0, q1, q2, q3);
    a0 = dot(float4(xt0[0], xt0[1], xt0[2], xt0[3]), q0)
       + dot(float4(xt0[4], xt0[5], xt0[6], xt0[7]), q1)
       + dot(float4(xt0[8], xt0[9], xt0[10], xt0[11]), q2)
       + dot(float4(xt0[12], xt0[13], xt0[14], xt0[15]), q3);
    a1 = dot(float4(xt1[0], xt1[1], xt1[2], xt1[3]), q0)
       + dot(float4(xt1[4], xt1[5], xt1[6], xt1[7]), q1)
       + dot(float4(xt1[8], xt1[9], xt1[10], xt1[11]), q2)
       + dot(float4(xt1[12], xt1[13], xt1[14], xt1[15]), q3);
  } else {
    static_assert(
        BITS == 2 || BITS == 3 || BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8,
        "oxil_qdot_l2 unsupported (VPT, BITS) specialization");
  }
  out0 += scale * a0 + sum0 * bias;
  out1 += scale * a1 + sum1 * bias;
}

template <typename T, int K, int NA, int NB, int BITS, int GS, bool SPLIT_HALVES = false,
          typename PtrSa, typename PtrSb>
METAL_FUNC void oxil_qmv_rows_l2(
    const device uint8_t* wa, PtrSa sa, PtrSa ba, size_t row_a,
    const device uint8_t* wb, PtrSb sb, PtrSb bb, size_t row_b,
    const device T* x0, const device T* x1, uint lane,
    thread float* res0, thread float* res1) {
  constexpr int VPT = oxil_vpt<BITS>();
  constexpr int BLOCK = VPT * 32;
  constexpr int SCALE_STEP = GS / VPT;
  constexpr size_t ROW_BYTES = size_t(K) * size_t(BITS) / 8;
  constexpr size_t BLOCK_BYTES = size_t(BLOCK) * size_t(BITS) / 8;
  constexpr size_t LANE_BYTES = size_t(VPT) * size_t(BITS) / 8;
  constexpr size_t ROW_GROUPS = size_t(K / GS);
  const size_t lane_w = size_t(lane) * LANE_BYTES;
  const size_t lane_g = size_t(lane / SCALE_STEP);
  wa += row_a * ROW_BYTES + lane_w; sa += row_a * ROW_GROUPS + lane_g; ba += row_a * ROW_GROUPS + lane_g;
  wb += row_b * ROW_BYTES + lane_w; sb += row_b * ROW_GROUPS + lane_g; bb += row_b * ROW_GROUPS + lane_g;
  x0 += size_t(lane) * size_t(VPT); x1 += size_t(lane) * size_t(VPT);
  float xt0[VPT], xt1[VPT];
  if constexpr (SPLIT_HALVES) {
    float hi0[NA + NB], hi1[NA + NB];
    for (int r = 0; r < NA + NB; ++r) { res0[r] = 0.0f; res1[r] = 0.0f; hi0[r] = 0.0f; hi1[r] = 0.0f; }
    for (int k = 0; k < K; k += BLOCK) {
      float s0 = oxil_load_vec<T, VPT, BITS>(x0, xt0);
      float s1 = oxil_load_vec<T, VPT, BITS>(x1, xt1);
      const bool second = (k >= K / 2);
      for (int row = 0; row < NA + NB; ++row) {
        const bool a = row < NA;
        const size_t r = size_t(a ? row : row - NA);
        const device uint8_t* wl = (a ? wa : wb) + r * ROW_BYTES;
        float sc = a ? float(sa[r * ROW_GROUPS]) : float(sb[r * ROW_GROUPS]);
        float bi = a ? float(ba[r * ROW_GROUPS]) : float(bb[r * ROW_GROUPS]);
        oxil_qdot_l2<VPT, BITS>(
            wl, xt0, s0, xt1, s1, sc, bi,
            second ? hi0[row] : res0[row], second ? hi1[row] : res1[row]);
      }
      wa += BLOCK_BYTES; wb += BLOCK_BYTES;
      sa += size_t(BLOCK / GS); ba += size_t(BLOCK / GS);
      sb += size_t(BLOCK / GS); bb += size_t(BLOCK / GS);
      x0 += size_t(BLOCK); x1 += size_t(BLOCK);
    }
    for (int r = 0; r < NA + NB; ++r) {
      res0[r] = simd_sum(res0[r]) + simd_sum(hi0[r]);
      res1[r] = simd_sum(res1[r]) + simd_sum(hi1[r]);
    }
    return;
  }
  for (int r = 0; r < NA + NB; ++r) { res0[r] = 0.0f; res1[r] = 0.0f; }
  for (int k = 0; k < K; k += BLOCK) {
    float s0 = oxil_load_vec<T, VPT, BITS>(x0, xt0);
    float s1 = oxil_load_vec<T, VPT, BITS>(x1, xt1);
    for (int row = 0; row < NA + NB; ++row) {
      const bool a = row < NA;
      const size_t r = size_t(a ? row : row - NA);
      const device uint8_t* wl = (a ? wa : wb) + r * ROW_BYTES;
      float sc = a ? float(sa[r * ROW_GROUPS]) : float(sb[r * ROW_GROUPS]);
      float bi = a ? float(ba[r * ROW_GROUPS]) : float(bb[r * ROW_GROUPS]);
      oxil_qdot_l2<VPT, BITS>(wl, xt0, s0, xt1, s1, sc, bi, res0[row], res1[row]);
    }
    wa += BLOCK_BYTES; wb += BLOCK_BYTES;
    sa += size_t(BLOCK / GS); ba += size_t(BLOCK / GS);
    sb += size_t(BLOCK / GS); bb += size_t(BLOCK / GS);
    x0 += size_t(BLOCK); x1 += size_t(BLOCK);
  }
  for (int r = 0; r < NA + NB; ++r) { res0[r] = simd_sum(res0[r]); res1[r] = simd_sum(res1[r]); }
}
)";

}  // namespace oxil::bridge
