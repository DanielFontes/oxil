#pragma once

#include <string>

namespace oxil::bridge {

// Shared Metal Q4/Q8 affine QMV helpers matching libmlx quantized.h bit-packing.
inline const std::string kQmvHeader = R"(
using namespace metal;

template <int BITS>
inline constexpr int oxil_pack_factor() {
  return 32 / BITS;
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

template <typename T, int VPT, int BITS>
inline float oxil_load_vec_tg(const threadgroup T* x, thread float* xt) {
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
  } else {
    for (int i = 0; i < VPT; ++i) {
      accum += xt[i] * float(w[i]);
    }
  }
  return scale * accum + sum * bias;
}

template <typename T, int K, int NA, int NB, int BITS, int GS>
METAL_FUNC void oxil_qmv_rows(
    const device uint8_t* wa,
    const device T* sa,
    const device T* ba,
    size_t row_a,
    const device uint8_t* wb,
    const device T* sb,
    const device T* bb,
    size_t row_b,
    const device T* x,
    uint lane,
    thread float* result) {
  constexpr int PF = oxil_pack_factor<BITS>();
  constexpr int VPT = PF * 2;
  constexpr int BLOCK = VPT * 32;
  constexpr int SCALE_STEP = GS / VPT;
  constexpr size_t ROW_BYTES = size_t(K) * 4 / size_t(PF);
  constexpr size_t ROW_GROUPS = size_t(K / GS);
  const size_t lane_w = size_t(lane) * 8;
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
      float s = float((a ? sa : sb)[r * ROW_GROUPS]);
      float b = float((a ? ba : bb)[r * ROW_GROUPS]);
      result[row] += oxil_qdot<VPT, BITS>(wl, xt, s, b, sum);
    }
    wa += size_t(BLOCK) * 4 / size_t(PF);
    wb += size_t(BLOCK) * 4 / size_t(PF);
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
  constexpr int PF = oxil_pack_factor<BITS>();
  constexpr int VPT = PF * 2;
  constexpr int BLOCK = VPT * 32;
  constexpr int SCALE_STEP = GS / VPT;
  constexpr size_t ROW_BYTES = size_t(K_STRIDE) * 4 / size_t(PF);
  constexpr size_t ROW_GROUPS = size_t(K_STRIDE / GS);
  wa += row_a * ROW_BYTES + (k_off * 4 / size_t(PF)) + size_t(lane) * 8;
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
    wa += size_t(BLOCK) * 4 / size_t(PF);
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
  } else {
    for (int i = 0; i < VPT; ++i) {
      const float wf = float(w[i]);
      a0 += xt0[i] * wf;
      a1 += xt1[i] * wf;
    }
  }
  out0 += scale * a0 + sum0 * bias;
  out1 += scale * a1 + sum1 * bias;
}

template <typename T, int K, int NA, int NB, int BITS, int GS>
METAL_FUNC void oxil_qmv_rows_l2(
    const device uint8_t* wa, const device T* sa, const device T* ba, size_t row_a,
    const device uint8_t* wb, const device T* sb, const device T* bb, size_t row_b,
    const device T* x0, const device T* x1, uint lane,
    thread float* res0, thread float* res1) {
  constexpr int PF = oxil_pack_factor<BITS>();
  constexpr int VPT = PF * 2;
  constexpr int BLOCK = VPT * 32;
  constexpr int SCALE_STEP = GS / VPT;
  constexpr size_t ROW_BYTES = size_t(K) * 4 / size_t(PF);
  constexpr size_t ROW_GROUPS = size_t(K / GS);
  const size_t lane_w = size_t(lane) * 8;
  const size_t lane_g = size_t(lane / SCALE_STEP);
  wa += row_a * ROW_BYTES + lane_w; sa += row_a * ROW_GROUPS + lane_g; ba += row_a * ROW_GROUPS + lane_g;
  wb += row_b * ROW_BYTES + lane_w; sb += row_b * ROW_GROUPS + lane_g; bb += row_b * ROW_GROUPS + lane_g;
  x0 += size_t(lane) * size_t(VPT); x1 += size_t(lane) * size_t(VPT);
  float xt0[VPT], xt1[VPT];
  for (int r = 0; r < NA + NB; ++r) { res0[r] = 0.0f; res1[r] = 0.0f; }
  for (int k = 0; k < K; k += BLOCK) {
    float s0 = oxil_load_vec<T, VPT, BITS>(x0, xt0);
    float s1 = oxil_load_vec<T, VPT, BITS>(x1, xt1);
    for (int row = 0; row < NA + NB; ++row) {
      const bool a = row < NA;
      const size_t r = size_t(a ? row : row - NA);
      const device uint8_t* wl = (a ? wa : wb) + r * ROW_BYTES;
      float sc = float((a ? sa : sb)[r * ROW_GROUPS]);
      float bi = float((a ? ba : bb)[r * ROW_GROUPS]);
      oxil_qdot_l2<VPT, BITS>(wl, xt0, s0, xt1, s1, sc, bi, res0[row], res1[row]);
    }
    wa += size_t(BLOCK) * 4 / size_t(PF); wb += size_t(BLOCK) * 4 / size_t(PF);
    sa += size_t(BLOCK / GS); ba += size_t(BLOCK / GS);
    sb += size_t(BLOCK / GS); bb += size_t(BLOCK / GS);
    x0 += size_t(BLOCK); x1 += size_t(BLOCK);
  }
  for (int r = 0; r < NA + NB; ++r) { res0[r] = simd_sum(res0[r]); res1[r] = simd_sum(res1[r]); }
}
)";

}  // namespace oxil::bridge
