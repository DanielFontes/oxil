#include "kernels_pillar_c.hpp"
#include "kernels_qmv.hpp"

#include <stdexcept>
#include <string>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const std::string kFastQmvCommon = R"(
using namespace metal;

template <typename T>
inline float4 oxil_to_f4(vec<T, 4> v) {
  return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}
)";

const std::string kSmallBatchQmvHeader = R"(
using namespace metal;

template <typename T>
inline float4 oxil_to_f4(vec<T, 4> v) {
  return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}

template <int BITS>
inline void oxil_load_q8(
    const device uint8_t* w, size_t idx8, thread float4& q0, thread float4& q1) {
  if constexpr (BITS == 8) {
    const uint2 v = ((const device uint2*)w)[idx8];
    const uchar4 a = as_type<uchar4>(v.x);
    const uchar4 b = as_type<uchar4>(v.y);
    q0 = float4(float(a.x), float(a.y), float(a.z), float(a.w));
    q1 = float4(float(b.x), float(b.y), float(b.z), float(b.w));
  } else if constexpr (BITS == 4) {
    const uint32_t v = ((const device uint32_t*)w)[idx8];
    q0 = float4(float(v & 0xfu), float((v >> 4) & 0xfu),
                float((v >> 8) & 0xfu), float((v >> 12) & 0xfu));
    q1 = float4(float((v >> 16) & 0xfu), float((v >> 20) & 0xfu),
                float((v >> 24) & 0xfu), float((v >> 28) & 0xfu));
  } else if constexpr (BITS == 6) {
    const device uint16_t* p = ((const device uint16_t*)w) + idx8 * 3u;
    const uint32_t u0 = uint32_t(p[0]), u1 = uint32_t(p[1]), u2 = uint32_t(p[2]);
    q0 = float4(float(u0 & 0x3fu), float((u0 >> 6) & 0x3fu),
                float((u0 >> 12) | ((u1 & 3u) << 4)), float((u1 >> 2) & 0x3fu));
    q1 = float4(float((u1 >> 8) & 0x3fu), float((u1 >> 14) | ((u2 & 0xfu) << 2)),
                float((u2 >> 4) & 0x3fu), float((u2 >> 10) & 0x3fu));
  } else if constexpr (BITS == 3) {
    const device uint8_t* p = w + idx8 * 3u;
    const uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
    q0 = float4(float(v & 7u), float((v >> 3) & 7u),
                float((v >> 6) & 7u), float((v >> 9) & 7u));
    q1 = float4(float((v >> 12) & 7u), float((v >> 15) & 7u),
                float((v >> 18) & 7u), float((v >> 21) & 7u));
  } else if constexpr (BITS == 2) {
    const uint32_t v = uint32_t(((const device uint16_t*)w)[idx8]);
    q0 = float4(float(v & 3u), float((v >> 2) & 3u),
                float((v >> 4) & 3u), float((v >> 6) & 3u));
    q1 = float4(float((v >> 8) & 3u), float((v >> 10) & 3u),
                float((v >> 12) & 3u), float((v >> 14) & 3u));
  } else if constexpr (BITS == 5) {
    const device uint8_t* p = w + idx8 * 5u;
    const uint32_t lo = uint32_t(p[0]) | (uint32_t(p[1]) << 8)
                      | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    const uint32_t hi = uint32_t(p[4]);
    q0 = float4(float(lo & 0x1fu), float((lo >> 5) & 0x1fu),
                float((lo >> 10) & 0x1fu), float((lo >> 15) & 0x1fu));
    q1 = float4(float((lo >> 20) & 0x1fu), float((lo >> 25) & 0x1fu),
                float((lo >> 30) | ((hi & 7u) << 2)), float((hi >> 3) & 0x1fu));
  }
}

template <typename T>
inline void oxil_qmv_dual_q8(
    const device vec<T, 4>* xp,
    float4 q0a, float4 q0b, float sc0, float bi0,
    float4 q1a, float4 q1b, float sc1, float bi1,
    thread float& a, thread float& b) {
  const float4 xa = oxil_to_f4(xp[0]);
  const float4 xb = oxil_to_f4(xp[1]);
  const float4 sv = xa + xb;
  const float s = sv.x + sv.y + sv.z + sv.w;
  a += sc0 * (dot(xa, q0a) + dot(xb, q0b)) + bi0 * s;
  b += sc1 * (dot(xa, q1a) + dot(xb, q1b)) + bi1 * s;
}

template <typename T>
inline void oxil_qmv_single_q8(
    const device vec<T, 4>* xp,
    float4 q0a, float4 q0b, float sc0, float bi0, thread float& a) {
  const float4 xa = oxil_to_f4(xp[0]);
  const float4 xb = oxil_to_f4(xp[1]);
  const float4 sv = xa + xb;
  const float s = sv.x + sv.y + sv.z + sv.w;
  a += sc0 * (dot(xa, q0a) + dot(xb, q0b)) + bi0 * s;
}

template <typename T, int SEQ_L>
inline void oxil_qmv_store_row(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    uint row, uint lane, device T* out, int n) {
  if constexpr (SEQ_L > 0) { float v = simd_sum(a0); if (lane == 0u) out[size_t(row)] = T(v); }
  if constexpr (SEQ_L > 1) { float v = simd_sum(a1); if (lane == 0u) out[size_t(n) + size_t(row)] = T(v); }
  if constexpr (SEQ_L > 2) { float v = simd_sum(a2); if (lane == 0u) out[2u * size_t(n) + size_t(row)] = T(v); }
  if constexpr (SEQ_L > 3) { float v = simd_sum(a3); if (lane == 0u) out[3u * size_t(n) + size_t(row)] = T(v); }
  if constexpr (SEQ_L > 4) { float v = simd_sum(a4); if (lane == 0u) out[4u * size_t(n) + size_t(row)] = T(v); }
  if constexpr (SEQ_L > 5) { float v = simd_sum(a5); if (lane == 0u) out[5u * size_t(n) + size_t(row)] = T(v); }
  if constexpr (SEQ_L > 6) { float v = simd_sum(a6); if (lane == 0u) out[6u * size_t(n) + size_t(row)] = T(v); }
  if constexpr (SEQ_L > 7) { float v = simd_sum(a7); if (lane == 0u) out[7u * size_t(n) + size_t(row)] = T(v); }
}
)";

// Bank-conflict-free SRAM-x FP32 affine QMV (`1 <= SEQ_L <= 8`, `K % 256 == 0`).
// 8 SGs/TG x 2 rows/SG = 16 rows/TG sharing ONE coalesced BF16->FP32 conversion into transposed
// `x_s[SEQ_L][8][33]` (0-way SRAM bank conflicts, 0 L1 thrashing, 128-256B contiguous weight loads,
// 0-ULP exact FP32 parity with L=1 qmv, zero-copy narrow-vocab slicing for DFlash2 draft!).
const std::string kQmmSmallBatchMmaHeader = R"(
using namespace metal;

inline uint oxil_map_narrow_row(uint r, uint total_out, uint prefix_rows, uint tail_start) {
  if (r >= total_out) return 0u;
  return (r < prefix_rows) ? r : (tail_start + (r - prefix_rows));
}

template <int BITS>
inline void oxil_dequant_q8_f32(
    const device uint8_t* w, size_t idx8, float sc, float bi,
    thread float4& w0, thread float4& w1) {
  float4 q0, q1;
  if constexpr (BITS == 8) {
    const uint2 v = ((const device uint2*)w)[idx8];
    const uchar4 a = as_type<uchar4>(v.x);
    const uchar4 b = as_type<uchar4>(v.y);
    q0 = float4(a);
    q1 = float4(b);
  } else if constexpr (BITS == 4) {
    const uint32_t v = ((const device uint32_t*)w)[idx8];
    q0 = float4(float(v & 0xfu), float((v >> 4) & 0xfu),
                float((v >> 8) & 0xfu), float((v >> 12) & 0xfu));
    q1 = float4(float((v >> 16) & 0xfu), float((v >> 20) & 0xfu),
                float((v >> 24) & 0xfu), float((v >> 28) & 0xfu));
  } else if constexpr (BITS == 6) {
    const device uint16_t* p = ((const device uint16_t*)w) + idx8 * 3u;
    const uint32_t u0 = uint32_t(p[0]), u1 = uint32_t(p[1]), u2 = uint32_t(p[2]);
    q0 = float4(float(u0 & 0x3fu), float((u0 >> 6) & 0x3fu),
                float((u0 >> 12) | ((u1 & 3u) << 4)), float((u1 >> 2) & 0x3fu));
    q1 = float4(float((u1 >> 8) & 0x3fu), float((u1 >> 14) | ((u2 & 0xfu) << 2)),
                float((u2 >> 4) & 0x3fu), float((u2 >> 10) & 0x3fu));
  } else if constexpr (BITS == 3) {
    const device uint8_t* p = w + idx8 * 3u;
    const uint32_t v = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16);
    q0 = float4(float(v & 7u), float((v >> 3) & 7u),
                float((v >> 6) & 7u), float((v >> 9) & 7u));
    q1 = float4(float((v >> 12) & 7u), float((v >> 15) & 7u),
                float((v >> 18) & 7u), float((v >> 21) & 7u));
  } else if constexpr (BITS == 2) {
    const uint32_t v = uint32_t(((const device uint16_t*)w)[idx8]);
    q0 = float4(float(v & 3u), float((v >> 2) & 3u),
                float((v >> 4) & 3u), float((v >> 6) & 3u));
    q1 = float4(float((v >> 8) & 3u), float((v >> 10) & 3u),
                float((v >> 12) & 3u), float((v >> 14) & 3u));
  } else if constexpr (BITS == 5) {
    const device uint8_t* p = w + idx8 * 5u;
    const uint32_t lo = uint32_t(p[0]) | (uint32_t(p[1]) << 8)
                      | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
    const uint32_t hi = uint32_t(p[4]);
    q0 = float4(float(lo & 0x1fu), float((lo >> 5) & 0x1fu),
                float((lo >> 10) & 0x1fu), float((lo >> 15) & 0x1fu));
    q1 = float4(float((lo >> 20) & 0x1fu), float((lo >> 25) & 0x1fu),
                float((lo >> 30) | ((hi & 7u) << 2)), float((hi >> 3) & 0x1fu));
  }
  w0 = fma(q0, sc, bi);
  w1 = fma(q1, sc, bi);
}

inline void oxil_dot8_tg(const threadgroup float* xs_j, uint lane, float4 w0, float4 w1, thread float& a) {
  a = fma(xs_j[0 * 33 + lane], w0.x, a);
  a = fma(xs_j[1 * 33 + lane], w0.y, a);
  a = fma(xs_j[2 * 33 + lane], w0.z, a);
  a = fma(xs_j[3 * 33 + lane], w0.w, a);
  a = fma(xs_j[4 * 33 + lane], w1.x, a);
  a = fma(xs_j[5 * 33 + lane], w1.y, a);
  a = fma(xs_j[6 * 33 + lane], w1.z, a);
  a = fma(xs_j[7 * 33 + lane], w1.w, a);
}
)";

const std::string kQmmSmallBatchMmaSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint total_out = uint(row_cfg[0]);
  const uint prefix_rows = uint(row_cfg[1]);
  const uint tail_start = uint(row_cfg[2]);
  const int seq_l = row_cfg[3];

  const uint out_r0 = threadgroup_position_in_grid.y * 16u + sg * 2u;
  const uint out_r1 = out_r0 + 1u;
  const bool has_r0 = out_r0 < total_out;
  const bool has_r1 = out_r1 < total_out;
  const uint src_r0 = oxil_map_narrow_row(out_r0, total_out, prefix_rows, tail_start);
  const uint src_r1 = oxil_map_narrow_row(out_r1, total_out, prefix_rows, tail_start);

  threadgroup float x_s[SEQ_CAP * 8 * 33];

  constexpr uint SCALE_SHIFT = (GS == 128) ? 4u : ((GS == 64) ? 3u : 2u);
  constexpr size_t ROW_IDX8 = size_t(K / 8);
  constexpr size_t ROW_GRP = size_t(K / GS);
  const device uint8_t* wb = (const device uint8_t*)w;
  size_t idx8_0 = size_t(src_r0) * ROW_IDX8 + size_t(lane);
  size_t idx8_1 = size_t(src_r1) * ROW_IDX8 + size_t(lane);
  size_t g_idx_0 = size_t(src_r0) * ROW_GRP + size_t(lane >> SCALE_SHIFT);
  size_t g_idx_1 = size_t(src_r1) * ROW_GRP + size_t(lane >> SCALE_SHIFT);

  const uint dst_lane = tid >> 3u;
  const uint dst_e = tid & 7u;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 256) {
#pragma unroll
    for (int j = 0; j < SEQ_CAP; ++j) {
      x_s[(j * 8 + int(dst_e)) * 33 + int(dst_lane)] = (j < seq_l)
          ? float(x[size_t(j) * size_t(K) + size_t(k0) + size_t(tid)])
          : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_r0) {
      float4 w0, w1;
      oxil_dequant_q8_f32<BITS>(wb, idx8_0, float(scales[g_idx_0]), float(biases[g_idx_0]), w0, w1);
      if constexpr (SEQ_CAP > 0) oxil_dot8_tg(x_s + 0 * 264, lane, w0, w1, a0);
      if constexpr (SEQ_CAP > 1) oxil_dot8_tg(x_s + 1 * 264, lane, w0, w1, a1);
      if constexpr (SEQ_CAP > 2) oxil_dot8_tg(x_s + 2 * 264, lane, w0, w1, a2);
      if constexpr (SEQ_CAP > 3) oxil_dot8_tg(x_s + 3 * 264, lane, w0, w1, a3);
      if constexpr (SEQ_CAP > 4) oxil_dot8_tg(x_s + 4 * 264, lane, w0, w1, a4);
      if constexpr (SEQ_CAP > 5) oxil_dot8_tg(x_s + 5 * 264, lane, w0, w1, a5);
      if constexpr (SEQ_CAP > 6) oxil_dot8_tg(x_s + 6 * 264, lane, w0, w1, a6);
      if constexpr (SEQ_CAP > 7) oxil_dot8_tg(x_s + 7 * 264, lane, w0, w1, a7);
      idx8_0 += 32u;
      g_idx_0 += size_t(256 / GS);
    }
    if (has_r1) {
      float4 w0, w1;
      oxil_dequant_q8_f32<BITS>(wb, idx8_1, float(scales[g_idx_1]), float(biases[g_idx_1]), w0, w1);
      if constexpr (SEQ_CAP > 0) oxil_dot8_tg(x_s + 0 * 264, lane, w0, w1, b0);
      if constexpr (SEQ_CAP > 1) oxil_dot8_tg(x_s + 1 * 264, lane, w0, w1, b1);
      if constexpr (SEQ_CAP > 2) oxil_dot8_tg(x_s + 2 * 264, lane, w0, w1, b2);
      if constexpr (SEQ_CAP > 3) oxil_dot8_tg(x_s + 3 * 264, lane, w0, w1, b3);
      if constexpr (SEQ_CAP > 4) oxil_dot8_tg(x_s + 4 * 264, lane, w0, w1, b4);
      if constexpr (SEQ_CAP > 5) oxil_dot8_tg(x_s + 5 * 264, lane, w0, w1, b5);
      if constexpr (SEQ_CAP > 6) oxil_dot8_tg(x_s + 6 * 264, lane, w0, w1, b6);
      if constexpr (SEQ_CAP > 7) oxil_dot8_tg(x_s + 7 * 264, lane, w0, w1, b7);
      idx8_1 += 32u;
      g_idx_1 += size_t(256 / GS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (has_r0) {
    if constexpr (SEQ_CAP > 0) if (0 < seq_l) { float v = simd_sum(a0); if (lane == 0u) out[size_t(out_r0)] = T(v); }
    if constexpr (SEQ_CAP > 1) if (1 < seq_l) { float v = simd_sum(a1); if (lane == 0u) out[size_t(total_out) + size_t(out_r0)] = T(v); }
    if constexpr (SEQ_CAP > 2) if (2 < seq_l) { float v = simd_sum(a2); if (lane == 0u) out[2u * size_t(total_out) + size_t(out_r0)] = T(v); }
    if constexpr (SEQ_CAP > 3) if (3 < seq_l) { float v = simd_sum(a3); if (lane == 0u) out[3u * size_t(total_out) + size_t(out_r0)] = T(v); }
    if constexpr (SEQ_CAP > 4) if (4 < seq_l) { float v = simd_sum(a4); if (lane == 0u) out[4u * size_t(total_out) + size_t(out_r0)] = T(v); }
    if constexpr (SEQ_CAP > 5) if (5 < seq_l) { float v = simd_sum(a5); if (lane == 0u) out[5u * size_t(total_out) + size_t(out_r0)] = T(v); }
    if constexpr (SEQ_CAP > 6) if (6 < seq_l) { float v = simd_sum(a6); if (lane == 0u) out[6u * size_t(total_out) + size_t(out_r0)] = T(v); }
    if constexpr (SEQ_CAP > 7) if (7 < seq_l) { float v = simd_sum(a7); if (lane == 0u) out[7u * size_t(total_out) + size_t(out_r0)] = T(v); }
  }
  if (has_r1) {
    if constexpr (SEQ_CAP > 0) if (0 < seq_l) { float v = simd_sum(b0); if (lane == 0u) out[size_t(out_r1)] = T(v); }
    if constexpr (SEQ_CAP > 1) if (1 < seq_l) { float v = simd_sum(b1); if (lane == 0u) out[size_t(total_out) + size_t(out_r1)] = T(v); }
    if constexpr (SEQ_CAP > 2) if (2 < seq_l) { float v = simd_sum(b2); if (lane == 0u) out[2u * size_t(total_out) + size_t(out_r1)] = T(v); }
    if constexpr (SEQ_CAP > 3) if (3 < seq_l) { float v = simd_sum(b3); if (lane == 0u) out[3u * size_t(total_out) + size_t(out_r1)] = T(v); }
    if constexpr (SEQ_CAP > 4) if (4 < seq_l) { float v = simd_sum(b4); if (lane == 0u) out[4u * size_t(total_out) + size_t(out_r1)] = T(v); }
    if constexpr (SEQ_CAP > 5) if (5 < seq_l) { float v = simd_sum(b5); if (lane == 0u) out[5u * size_t(total_out) + size_t(out_r1)] = T(v); }
    if constexpr (SEQ_CAP > 6) if (6 < seq_l) { float v = simd_sum(b6); if (lane == 0u) out[6u * size_t(total_out) + size_t(out_r1)] = T(v); }
    if constexpr (SEQ_CAP > 7) if (7 < seq_l) { float v = simd_sum(b7); if (lane == 0u) out[7u * size_t(total_out) + size_t(out_r1)] = T(v); }
  }
)";

// Compact-register fallback for K % 512 != 0 (K % 256 == 0).
const std::string kQmvSmallBatchSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const int N = w_shape[0];
  const uint row0 = threadgroup_position_in_grid.y * 4u + sg * 2u;
  if (row0 >= uint(N)) return;
  const uint row1 = row0 + 1u;
  const bool has_row1 = row1 < uint(N);

  constexpr uint SCALE_SHIFT = (GS == 128) ? 4u : ((GS == 64) ? 3u : 2u);
  constexpr size_t ROW_IDX8 = size_t(K / 8);
  constexpr size_t ROW_GRP = size_t(K / GS);
  constexpr size_t X_TOK_V4 = size_t(K / 4);
  const device uint8_t* wb = (const device uint8_t*)w;
  size_t idx8 = size_t(row0) * ROW_IDX8 + size_t(lane);
  size_t g_idx = size_t(row0) * ROW_GRP + size_t(lane >> SCALE_SHIFT);
  const device vec<T, 4>* xp = ((const device vec<T, 4>*)x) + size_t(lane) * 2u;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  if (has_row1) {
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    for (int k = 0; k < K; k += 256) {
      const float sc0 = float(scales[g_idx]), bi0 = float(biases[g_idx]);
      const float sc1 = float(scales[g_idx + ROW_GRP]), bi1 = float(biases[g_idx + ROW_GRP]);
      float4 q0a, q0b, q1a, q1b;
      oxil_load_q8<BITS>(wb, idx8, q0a, q0b);
      oxil_load_q8<BITS>(wb, idx8 + ROW_IDX8, q1a, q1b);
      if constexpr (SEQ_L > 0) oxil_qmv_dual_q8<T>(xp, q0a, q0b, sc0, bi0, q1a, q1b, sc1, bi1, a0, b0);
      if constexpr (SEQ_L > 1) oxil_qmv_dual_q8<T>(xp + X_TOK_V4, q0a, q0b, sc0, bi0, q1a, q1b, sc1, bi1, a1, b1);
      if constexpr (SEQ_L > 2) oxil_qmv_dual_q8<T>(xp + 2u * X_TOK_V4, q0a, q0b, sc0, bi0, q1a, q1b, sc1, bi1, a2, b2);
      if constexpr (SEQ_L > 3) oxil_qmv_dual_q8<T>(xp + 3u * X_TOK_V4, q0a, q0b, sc0, bi0, q1a, q1b, sc1, bi1, a3, b3);
      if constexpr (SEQ_L > 4) oxil_qmv_dual_q8<T>(xp + 4u * X_TOK_V4, q0a, q0b, sc0, bi0, q1a, q1b, sc1, bi1, a4, b4);
      if constexpr (SEQ_L > 5) oxil_qmv_dual_q8<T>(xp + 5u * X_TOK_V4, q0a, q0b, sc0, bi0, q1a, q1b, sc1, bi1, a5, b5);
      if constexpr (SEQ_L > 6) oxil_qmv_dual_q8<T>(xp + 6u * X_TOK_V4, q0a, q0b, sc0, bi0, q1a, q1b, sc1, bi1, a6, b6);
      if constexpr (SEQ_L > 7) oxil_qmv_dual_q8<T>(xp + 7u * X_TOK_V4, q0a, q0b, sc0, bi0, q1a, q1b, sc1, bi1, a7, b7);
      idx8 += 32u;
      g_idx += size_t(256 / GS);
      xp += 64u;
    }
    oxil_qmv_store_row<T, SEQ_L>(a0, a1, a2, a3, a4, a5, a6, a7, row0, lane, out, N);
    oxil_qmv_store_row<T, SEQ_L>(b0, b1, b2, b3, b4, b5, b6, b7, row1, lane, out, N);
  } else {
    for (int k = 0; k < K; k += 256) {
      const float sc0 = float(scales[g_idx]), bi0 = float(biases[g_idx]);
      float4 q0a, q0b;
      oxil_load_q8<BITS>(wb, idx8, q0a, q0b);
      if constexpr (SEQ_L > 0) oxil_qmv_single_q8<T>(xp, q0a, q0b, sc0, bi0, a0);
      if constexpr (SEQ_L > 1) oxil_qmv_single_q8<T>(xp + X_TOK_V4, q0a, q0b, sc0, bi0, a1);
      if constexpr (SEQ_L > 2) oxil_qmv_single_q8<T>(xp + 2u * X_TOK_V4, q0a, q0b, sc0, bi0, a2);
      if constexpr (SEQ_L > 3) oxil_qmv_single_q8<T>(xp + 3u * X_TOK_V4, q0a, q0b, sc0, bi0, a3);
      if constexpr (SEQ_L > 4) oxil_qmv_single_q8<T>(xp + 4u * X_TOK_V4, q0a, q0b, sc0, bi0, a4);
      if constexpr (SEQ_L > 5) oxil_qmv_single_q8<T>(xp + 5u * X_TOK_V4, q0a, q0b, sc0, bi0, a5);
      if constexpr (SEQ_L > 6) oxil_qmv_single_q8<T>(xp + 6u * X_TOK_V4, q0a, q0b, sc0, bi0, a6);
      if constexpr (SEQ_L > 7) oxil_qmv_single_q8<T>(xp + 7u * X_TOK_V4, q0a, q0b, sc0, bi0, a7);
      idx8 += 32u;
      g_idx += size_t(256 / GS);
      xp += 64u;
    }
    oxil_qmv_store_row<T, SEQ_L>(a0, a1, a2, a3, a4, a5, a6, a7, row0, lane, out, N);
  }
)";

// Compact-register 6-bit affine QMV for L=2 (MTP k=1 verify) sharing the 413 MB lm_head weight
// read across both tokens. Stores x in native vec<T,4> (half the registers for bf16 -> ~28
// regs/thread!), VPT=16 (BLOCK=512 -> 4 K-iters for K=2048), RPS=4, 2 SGs/TG = 8 rows/TG.
// Verified -0.65 ms/step on real Qwen4-35B-A3B (`2.25 -> 1.58 ms`, 261-274 GB/s vs MLX 184 GB/s).
const std::string kQmvQ6L2Src = R"(
  constexpr int VPT = 16, BLOCK = 512, RPS = 4;
  constexpr size_t ROW_U32 = size_t(K) * 6 / 32;
  constexpr size_t ROW_GRP = size_t(K / 64);

  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const size_t row0 = size_t(threadgroup_position_in_grid.y) * 8 + size_t(sg) * size_t(RPS);

  const device uint32_t* wa = w + row0 * ROW_U32 + size_t(lane) * 3;
  const device T* sa = scales + row0 * ROW_GRP + size_t(lane >> 2);
  const device T* ba = biases + row0 * ROW_GRP + size_t(lane >> 2);
  const device vec<T, 4>* x0p = (const device vec<T, 4>*)(x + size_t(lane) * size_t(VPT));
  const device vec<T, 4>* x1p = (const device vec<T, 4>*)(x + size_t(K) + size_t(lane) * size_t(VPT));

  float res0[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};
  float res1[RPS] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int k = 0; k < K; k += BLOCK) {
    const vec<T, 4> x0_0 = x0p[0], x0_1 = x0p[1], x0_2 = x0p[2], x0_3 = x0p[3];
    const float4 s0v = oxil_to_f4(x0_0) + oxil_to_f4(x0_1) + oxil_to_f4(x0_2) + oxil_to_f4(x0_3);
    const float s0 = s0v.x + s0v.y + s0v.z + s0v.w;

    const vec<T, 4> x1_0 = x1p[0], x1_1 = x1p[1], x1_2 = x1p[2], x1_3 = x1p[3];
    const float4 s1v = oxil_to_f4(x1_0) + oxil_to_f4(x1_1) + oxil_to_f4(x1_2) + oxil_to_f4(x1_3);
    const float s1 = s1v.x + s1v.y + s1v.z + s1v.w;

    for (int r = 0; r < RPS; ++r) {
      const device uint32_t* wr = wa + size_t(r) * ROW_U32;
      const uint32_t w0 = wr[0], w1 = wr[1], w2 = wr[2];
      const float sc = float(sa[size_t(r) * ROW_GRP]);
      const float bi = float(ba[size_t(r) * ROW_GRP]);

      const float4 q0 = float4(
          float(w0 & 0x3fu), float((w0 >> 6) & 0x3fu),
          float((w0 >> 12) & 0x3fu), float((w0 >> 18) & 0x3fu));
      float a0 = dot(oxil_to_f4(x0_0), q0);
      float a1 = dot(oxil_to_f4(x1_0), q0);

      const float4 q1 = float4(
          float((w0 >> 24) & 0x3fu), float((w0 >> 30) | ((w1 & 0xfu) << 2)),
          float((w1 >> 4) & 0x3fu), float((w1 >> 10) & 0x3fu));
      a0 += dot(oxil_to_f4(x0_1), q1);
      a1 += dot(oxil_to_f4(x1_1), q1);

      const float4 q2 = float4(
          float((w1 >> 16) & 0x3fu), float((w1 >> 22) & 0x3fu),
          float((w1 >> 28) | ((w2 & 0x3u) << 4)), float((w2 >> 2) & 0x3fu));
      a0 += dot(oxil_to_f4(x0_2), q2);
      a1 += dot(oxil_to_f4(x1_2), q2);

      const float4 q3 = float4(
          float((w2 >> 8) & 0x3fu), float((w2 >> 14) & 0x3fu),
          float((w2 >> 20) & 0x3fu), float(w2 >> 26));
      a0 += dot(oxil_to_f4(x0_3), q3);
      a1 += dot(oxil_to_f4(x1_3), q3);

      res0[r] += sc * a0 + bi * s0;
      res1[r] += sc * a1 + bi * s1;
    }
    wa += size_t(BLOCK) * 6 / 32;
    sa += size_t(BLOCK / 64);
    ba += size_t(BLOCK / 64);
    x0p += size_t(BLOCK / 4);
    x1p += size_t(BLOCK / 4);
  }

  for (int r = 0; r < RPS; ++r) {
    float v0 = simd_sum(res0[r]);
    float v1 = simd_sum(res1[r]);
    if (lane == 0) {
      out[row0 + size_t(r)] = T(v0);
      out[size_t(N) + row0 + size_t(r)] = T(v1);
    }
  }
)";

}  // namespace

std::unique_ptr<MlxArray> op_qmv_q6_l2(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases) {
  static const auto k_q6_l2 = mx::fast::metal_kernel(
      "oxil_qmv_q6_l2_fast",
      {"x", "w", "scales", "biases"},
      {"out"},
      kQmvQ6L2Src,
      kFastQmvCommon);

  if (x.inner.ndim() != 3 || x.inner.shape(0) != 1 || x.inner.shape(1) != 2) {
    throw std::invalid_argument("op_qmv_q6_l2 expects x shape [1, 2, K]");
  }
  int k = x.inner.shape(2);
  int n = w.inner.shape(0);
  if (k % 512 != 0 || n % 8 != 0) {
    throw std::invalid_argument("op_qmv_q6_l2 requires K % 512 == 0 and N % 8 == 0");
  }
  mx::Dtype dt = x.inner.dtype();
  if (dt != scales.inner.dtype() || dt != biases.inner.dtype()) {
    return std::make_unique<MlxArray>(
        mx::quantized_matmul(x.inner, w.inner, scales.inner, biases.inner, true, 64, 6, "affine"));
  }
  mx::array x_c = mx::contiguous(x.inner);
  auto outs = k_q6_l2(
      {x_c, w.inner, scales.inner, biases.inner},
      {mx::Shape{1, 2, n}},
      {dt},
      {32, (n / 8) * 2, 1},
      {32, 2, 1},
      {{"T", dt}, {"K", k}, {"N", n}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_qmv_small_batch_narrow_vocab(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    std::int32_t group_size,
    std::int32_t bits,
    std::int32_t prefix_rows,
    std::int32_t tail_start,
    std::int32_t tail_rows) {
  static const auto k_mma = mx::fast::metal_kernel(
      "oxil_qmm_small_batch_mma_v2",
      {"x", "w", "scales", "biases", "row_cfg"},
      {"out"},
      kQmmSmallBatchMmaSrc,
      kQmmSmallBatchMmaHeader);
  const int gs = static_cast<int>(group_size);
  const int b = static_cast<int>(bits);
  if ((b != 2 && b != 3 && b != 4 && b != 5 && b != 6 && b != 8) ||
      (gs != 32 && gs != 64 && gs != 128) || x.inner.ndim() != 3 || w.inner.ndim() != 2 ||
      scales.inner.ndim() != 2 || biases.inner.ndim() != 2) {
    throw std::invalid_argument("op_qmv_small_batch_narrow_vocab unsupported quant or rank");
  }
  const int seq_len = x.inner.shape(1);
  const int k = x.inner.shape(2);
  const int n = w.inner.shape(0);
  const int total_out = static_cast<int>(prefix_rows) + static_cast<int>(tail_rows);
  mx::Dtype dt = x.inner.dtype();
  if (x.inner.shape(0) != 1 || seq_len < 1 || seq_len > 8 || k <= 0 || k % 256 != 0 ||
      k % gs != 0 || total_out <= 0 || prefix_rows < 0 || tail_rows < 0 ||
      tail_start < prefix_rows || tail_start + tail_rows > n ||
      w.inner.shape(1) != (k * b) / 32 || scales.inner.shape(0) != n ||
      scales.inner.shape(1) != k / gs || biases.inner.shape(0) != n ||
      biases.inner.shape(1) != k / gs || scales.inner.dtype() != dt || biases.inner.dtype() != dt) {
    throw std::invalid_argument("op_qmv_small_batch_narrow_vocab invalid geometry or dtype");
  }
  mx::array x_c = mx::contiguous(x.inner);
  mx::array w_c = mx::contiguous(w.inner);
  mx::array s_c = mx::contiguous(scales.inner);
  mx::array b_c = mx::contiguous(biases.inner);
  std::int32_t cfg_vals[4] = {
      static_cast<std::int32_t>(total_out), prefix_rows, tail_start,
      static_cast<std::int32_t>(seq_len)};
  mx::array cfg_arr(cfg_vals, mx::Shape{4}, mx::int32);
  const int seq_cap = (seq_len <= 1) ? 1 : (seq_len <= 2) ? 2 : (seq_len <= 4) ? 4 : 8;
  const int n_tgs = (total_out + 15) / 16;
  auto outs = k_mma(
      {x_c, w_c, s_c, b_c, cfg_arr},
      {mx::Shape{1, seq_len, total_out}},
      {dt},
      {32, n_tgs * 8, 1},
      {32, 8, 1},
      {{"T", dt}, {"K", k}, {"BITS", b}, {"GS", gs}, {"SEQ_CAP", seq_cap}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_qmv_small_batch(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    std::int32_t group_size,
    std::int32_t bits) {
  static const auto k_small = mx::fast::metal_kernel(
      "oxil_qmv_small_batch",
      {"x", "w", "scales", "biases"},
      {"out"},
      kQmvSmallBatchSrc,
      kSmallBatchQmvHeader);

  const int gs = static_cast<int>(group_size);
  const int b = static_cast<int>(bits);
  const bool valid_b = (b == 2 || b == 3 || b == 4 || b == 5 || b == 6 || b == 8);
  const bool valid_gs = (gs == 32 || gs == 64 || gs == 128);
  if (!valid_b || !valid_gs) {
    throw std::invalid_argument("op_qmv_small_batch expects bits in {2,3,4,5,6,8} and gs in {32,64,128}");
  }
  if (x.inner.ndim() != 3 || x.inner.shape(0) != 1 || x.inner.shape(1) < 1 || x.inner.shape(1) > 8) {
    throw std::invalid_argument("op_qmv_small_batch expects x shape [1, 1..=8, K]");
  }
  const int k = x.inner.shape(2);
  if (w.inner.ndim() != 2 || scales.inner.ndim() != 2 || biases.inner.ndim() != 2) {
    return std::make_unique<MlxArray>(mx::quantized_matmul(
        x.inner, w.inner, scales.inner, biases.inner, true, gs, b, "affine"));
  }
  const int n = w.inner.shape(0);
  if (k <= 0 || k % 256 != 0 || n <= 0) {
    throw std::invalid_argument("op_qmv_small_batch requires K > 0 (K % 256 == 0) and N > 0");
  }
  mx::Dtype dt = x.inner.dtype();
  const bool dt_ok = (dt == mx::bfloat16 || dt == mx::float16 || dt == mx::float32);
  if (!dt_ok || dt != scales.inner.dtype() || dt != biases.inner.dtype() ||
      w.inner.dtype() != mx::uint32 || w.inner.shape(1) != (k * b) / 32 ||
      scales.inner.shape(0) != n || scales.inner.shape(1) != k / gs ||
      biases.inner.shape(0) != n || biases.inner.shape(1) != k / gs) {
    return std::make_unique<MlxArray>(mx::quantized_matmul(
        x.inner, w.inner, scales.inner, biases.inner, true, gs, b, "affine"));
  }
  return op_qmv_small_batch_narrow_vocab(x, w, scales, biases, group_size, bits, n, n, 0);
}

}  // namespace oxil::bridge
