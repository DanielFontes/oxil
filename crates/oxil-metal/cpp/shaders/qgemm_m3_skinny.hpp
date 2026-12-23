#pragma once

#include <string>

namespace oxil::metal {

// Clean-room register-only skinny-M (`M = 3..8`) Q3/Q4/Q5/Q8 GEMM, fused lm_head+argmax,
// and wave-balanced dense BF16/F16 router kernels.
//
// Key Apple Silicon micro-architecture invariants:
// 1. Flat 1D threadgroup arrays (NEVER pass multi-dim TG arrays to helpers -> avoids AIR alloca spill).
// 2. `q_lane` innermost in `x_s` (`stride = 8B = 2 banks` -> ZERO 32-bank conflicts across lanes 0..7).
// 3. Per-32-slice normalized FP16 `x_s` in `[-1, +1]` (11-bit mantissa > 7-bit BF16; zero overflow even
//    at |x|=1e30; zero subnormal loss because `sc` & `bi` stay pure FP32; 2x FP16 inner-loop ALU!).
// 4. Explicit `float4`/`half4` register accumulators (ZERO thread-local arrays).
inline std::string build_qgemm_skinny_source(
    bool use_bf16_hw, int bits, int gs, int m_cap, int tg_threads, int nr) {
  std::string src = "#include <metal_stdlib>\nusing namespace metal;\n";
  src += "#define OXIL_BITS " + std::to_string(bits) + "\n";
  src += "#define OXIL_GS " + std::to_string(gs) + "\n";
  src += "#define OXIL_MCAP " + std::to_string(m_cap) + "\n";
  src += "#define OXIL_TG " + std::to_string(tg_threads) + "\n";
  src += "#define OXIL_NR " + std::to_string(nr) + "\n";
  if (use_bf16_hw) {
    src += R"(
#define OXIL_USE_BF16_HW 1
inline float oxil_ld16(ushort v, bool is_f16) {
  return is_f16 ? float(as_type<half>(v)) : float(as_type<bfloat>(v));
}
inline float4 oxil_ld16x4(ushort4 v, bool is_f16) {
  return is_f16 ? float4(as_type<half4>(v)) : float4(as_type<bfloat4>(v));
}
inline ushort oxil_st16(float v, bool is_f16) {
  return is_f16 ? as_type<ushort>(half(metal::clamp(v, -65504.0f, 65504.0f))) : as_type<ushort>(bfloat(v));
}
)";
  } else {
    src += R"(
#define OXIL_USE_BF16_HW 0
inline float oxil_ld16(ushort v, bool is_f16) {
  return is_f16 ? float(as_type<half>(v)) : as_type<float>(uint32_t(v) << 16u);
}
inline float4 oxil_ld16x4(ushort4 v, bool is_f16) {
  return is_f16 ? float4(as_type<half4>(v)) : as_type<float4>(uint4(v) << 16u);
}
inline ushort oxil_st16(float v, bool is_f16) {
  if (is_f16) return as_type<ushort>(half(metal::clamp(v, -65504.0f, 65504.0f)));
  if (((as_type<uint32_t>(v) & 0x7FFFFFFFu) > 0x7F800000u)) return 0x7FC0u;
  uint32_t u = as_type<uint32_t>(v);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return ushort(u >> 16u);
}
)";
  }

  src += R"(
struct QgemmParams {
  uint M;
  uint N;
  uint K;
  uint group_size;
  uint bits;
  uint prefix_rows;
  uint tail_start;
  uint flags;
  uint y_stride;
  uint y_col_off;
  uint pad0;
  uint pad1;
};

inline uint oxil_map_row(uint r, constant QgemmParams& p) {
  if (p.prefix_rows == 0u || r < p.prefix_rows) return r;
  return p.tail_start + (r - p.prefix_rows);
}

inline float4 oxil_qreduce4(float4 v) {
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

// Cooperative load of X[M, k_base..k_base+256) into bank-conflict-free flat `x_s`:
// `x_s[((j * OXIL_MCAP + m) * 2u + h) * 8u + ql]` (stride in `ql` is 8B = 2 banks -> 0 bank conflict!).
// Also records per-(m, ql) FP32 `x_sc_s` (max_abs) and `x_sum_s` (sum of 32 elements).
#if OXIL_TG == 128 && OXIL_MCAP == 8
#define OXIL_LOAD_X256(X, M, K, KB, XF16, TID, XS, XSC, XSUM) { \
  const uint lm = (TID) >> 4u; \
  const uint lql = ((TID) >> 1u) & 7u; \
  const uint lhj = (TID) & 1u; \
  const uint lj0 = lhj * 2u; \
  float mx = 0.0f, ps = 0.0f; \
  float4 f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f; \
  if (lm < (M)) { \
    const device ushort4* xp = (const device ushort4*)((X) + size_t(lm) * size_t(K) + size_t((KB) + lql * 32u + lhj * 16u)); \
    f0 = oxil_ld16x4(xp[0], (XF16)); f1 = oxil_ld16x4(xp[1], (XF16)); \
    f2 = oxil_ld16x4(xp[2], (XF16)); f3 = oxil_ld16x4(xp[3], (XF16)); \
    const float4 fm = metal::max(metal::max(metal::abs(f0), metal::abs(f1)), metal::max(metal::abs(f2), metal::abs(f3))); \
    mx = metal::max(metal::max(fm.x, fm.y), metal::max(fm.z, fm.w)); \
    const float4 fs = (f0 + f1) + (f2 + f3); \
    ps = (fs.x + fs.y) + (fs.z + fs.w); \
  } \
  mx = metal::max(mx, simd_shuffle_xor(mx, 1)); \
  const float inv_mx = (mx > 1e-30f) ? (1.0f / mx) : 0.0f; \
  (XS)[((lj0 * 8u + lm) * 2u + 0u) * 8u + lql] = half4(f0 * inv_mx); \
  (XS)[((lj0 * 8u + lm) * 2u + 1u) * 8u + lql] = half4(f1 * inv_mx); \
  (XS)[(((lj0 + 1u) * 8u + lm) * 2u + 0u) * 8u + lql] = half4(f2 * inv_mx); \
  (XS)[(((lj0 + 1u) * 8u + lm) * 2u + 1u) * 8u + lql] = half4(f3 * inv_mx); \
  const float sum32 = ps + simd_shuffle_xor(ps, 1); \
  if (lhj == 0u) { (XSC)[lm * 8u + lql] = mx; (XSUM)[lm * 8u + lql] = sum32; } \
}
#elif OXIL_TG == 128 && OXIL_MCAP == 4
#define OXIL_LOAD_X256(X, M, K, KB, XF16, TID, XS, XSC, XSUM) { \
  const uint lm = (TID) >> 5u; \
  const uint lql = ((TID) >> 2u) & 7u; \
  const uint lj = (TID) & 3u; \
  float mx = 0.0f, ps = 0.0f; \
  float4 f0 = 0.0f, f1 = 0.0f; \
  if (lm < (M)) { \
    const device ushort4* xp = (const device ushort4*)((X) + size_t(lm) * size_t(K) + size_t((KB) + lql * 32u + lj * 8u)); \
    f0 = oxil_ld16x4(xp[0], (XF16)); f1 = oxil_ld16x4(xp[1], (XF16)); \
    const float4 fm = metal::max(metal::abs(f0), metal::abs(f1)); \
    mx = metal::max(metal::max(fm.x, fm.y), metal::max(fm.z, fm.w)); \
    const float4 fs = f0 + f1; \
    ps = (fs.x + fs.y) + (fs.z + fs.w); \
  } \
  mx = metal::max(mx, simd_shuffle_xor(mx, 1)); \
  mx = metal::max(mx, simd_shuffle_xor(mx, 2)); \
  const float inv_mx = (mx > 1e-30f) ? (1.0f / mx) : 0.0f; \
  (XS)[((lj * 4u + lm) * 2u + 0u) * 8u + lql] = half4(f0 * inv_mx); \
  (XS)[((lj * 4u + lm) * 2u + 1u) * 8u + lql] = half4(f1 * inv_mx); \
  float sum32 = ps + simd_shuffle_xor(ps, 1); \
  sum32 += simd_shuffle_xor(sum32, 2); \
  if (lj == 0u) { (XSC)[lm * 8u + lql] = mx; (XSUM)[lm * 8u + lql] = sum32; } \
}
#elif OXIL_TG == 64 && OXIL_MCAP == 8
#define OXIL_LOAD_X256(X, M, K, KB, XF16, TID, XS, XSC, XSUM) { \
  const uint lm = (TID) >> 3u; \
  const uint lql = (TID) & 7u; \
  if (lm < (M)) { \
    const device ushort4* xp = (const device ushort4*)((X) + size_t(lm) * size_t(K) + size_t((KB) + lql * 32u)); \
    const float4 f0 = oxil_ld16x4(xp[0], (XF16)), f1 = oxil_ld16x4(xp[1], (XF16)); \
    const float4 f2 = oxil_ld16x4(xp[2], (XF16)), f3 = oxil_ld16x4(xp[3], (XF16)); \
    const float4 f4 = oxil_ld16x4(xp[4], (XF16)), f5 = oxil_ld16x4(xp[5], (XF16)); \
    const float4 f6 = oxil_ld16x4(xp[6], (XF16)), f7 = oxil_ld16x4(xp[7], (XF16)); \
    const float4 m0 = metal::max(metal::max(metal::abs(f0), metal::abs(f1)), metal::max(metal::abs(f2), metal::abs(f3))); \
    const float4 m1 = metal::max(metal::max(metal::abs(f4), metal::abs(f5)), metal::max(metal::abs(f6), metal::abs(f7))); \
    const float4 fm = metal::max(m0, m1); \
    const float mx = metal::max(metal::max(fm.x, fm.y), metal::max(fm.z, fm.w)); \
    const float inv_mx = (mx > 1e-30f) ? (1.0f / mx) : 0.0f; \
    (XS)[((0u * 8u + lm) * 2u + 0u) * 8u + lql] = half4(f0 * inv_mx); \
    (XS)[((0u * 8u + lm) * 2u + 1u) * 8u + lql] = half4(f1 * inv_mx); \
    (XS)[((1u * 8u + lm) * 2u + 0u) * 8u + lql] = half4(f2 * inv_mx); \
    (XS)[((1u * 8u + lm) * 2u + 1u) * 8u + lql] = half4(f3 * inv_mx); \
    (XS)[((2u * 8u + lm) * 2u + 0u) * 8u + lql] = half4(f4 * inv_mx); \
    (XS)[((2u * 8u + lm) * 2u + 1u) * 8u + lql] = half4(f5 * inv_mx); \
    (XS)[((3u * 8u + lm) * 2u + 0u) * 8u + lql] = half4(f6 * inv_mx); \
    (XS)[((3u * 8u + lm) * 2u + 1u) * 8u + lql] = half4(f7 * inv_mx); \
    const float4 fs = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7)); \
    (XSC)[lm * 8u + lql] = mx; \
    (XSUM)[lm * 8u + lql] = (fs.x + fs.y) + (fs.z + fs.w); \
  } else { \
    (XS)[((0u * 8u + lm) * 2u + 0u) * 8u + lql] = half4(0.0h); \
    (XS)[((0u * 8u + lm) * 2u + 1u) * 8u + lql] = half4(0.0h); \
    (XS)[((1u * 8u + lm) * 2u + 0u) * 8u + lql] = half4(0.0h); \
    (XS)[((1u * 8u + lm) * 2u + 1u) * 8u + lql] = half4(0.0h); \
    (XS)[((2u * 8u + lm) * 2u + 0u) * 8u + lql] = half4(0.0h); \
    (XS)[((2u * 8u + lm) * 2u + 1u) * 8u + lql] = half4(0.0h); \
    (XS)[((3u * 8u + lm) * 2u + 0u) * 8u + lql] = half4(0.0h); \
    (XS)[((3u * 8u + lm) * 2u + 1u) * 8u + lql] = half4(0.0h); \
    (XSC)[lm * 8u + lql] = 0.0f; \
    (XSUM)[lm * 8u + lql] = 0.0f; \
  } \
}
#elif OXIL_TG == 64 && OXIL_MCAP == 4
#define OXIL_LOAD_X256(X, M, K, KB, XF16, TID, XS, XSC, XSUM) { \
  const uint lm = (TID) >> 4u; \
  const uint lql = ((TID) >> 1u) & 7u; \
  const uint lhj = (TID) & 1u; \
  const uint lj0 = lhj * 2u; \
  float mx = 0.0f, ps = 0.0f; \
  float4 f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f; \
  if (lm < (M)) { \
    const device ushort4* xp = (const device ushort4*)((X) + size_t(lm) * size_t(K) + size_t((KB) + lql * 32u + lhj * 16u)); \
    f0 = oxil_ld16x4(xp[0], (XF16)); f1 = oxil_ld16x4(xp[1], (XF16)); \
    f2 = oxil_ld16x4(xp[2], (XF16)); f3 = oxil_ld16x4(xp[3], (XF16)); \
    const float4 fm = metal::max(metal::max(metal::abs(f0), metal::abs(f1)), metal::max(metal::abs(f2), metal::abs(f3))); \
    mx = metal::max(metal::max(fm.x, fm.y), metal::max(fm.z, fm.w)); \
    const float4 fs = (f0 + f1) + (f2 + f3); \
    ps = (fs.x + fs.y) + (fs.z + fs.w); \
  } \
  mx = metal::max(mx, simd_shuffle_xor(mx, 1)); \
  const float inv_mx = (mx > 1e-30f) ? (1.0f / mx) : 0.0f; \
  (XS)[((lj0 * 4u + lm) * 2u + 0u) * 8u + lql] = half4(f0 * inv_mx); \
  (XS)[((lj0 * 4u + lm) * 2u + 1u) * 8u + lql] = half4(f1 * inv_mx); \
  (XS)[(((lj0 + 1u) * 4u + lm) * 2u + 0u) * 8u + lql] = half4(f2 * inv_mx); \
  (XS)[(((lj0 + 1u) * 4u + lm) * 2u + 1u) * 8u + lql] = half4(f3 * inv_mx); \
  const float sum32 = ps + simd_shuffle_xor(ps, 1); \
  if (lhj == 0u) { (XSC)[lm * 8u + lql] = mx; (XSUM)[lm * 8u + lql] = sum32; } \
}
#endif

// Unpack 8 centered integer codes (`q - 2^(BITS-1)`, ZERO-MEAN!) into exact half4s (0 ULP!).
// Centering eliminates catastrophic cancellation against `bi * sum(x)` (algebraically:
// `sc * q + bi == sc * (q - C) + (bi + C * sc)` with `C = 2^(BITS - 1)`).
#define OXIL_Q_CENTER (float(1u << (OXIL_BITS - 1u)))
#define OXIL_UNPACK8_Q4(U, WL, WH) { \
  const half2 _c04 = as_type<half2>(((U) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h); \
  const half2 _c15 = as_type<half2>((((U) >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h); \
  const half2 _c26 = as_type<half2>((((U) >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h); \
  const half2 _c37 = as_type<half2>((((U) >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h); \
  (WL) = half4(_c04.x, _c15.x, _c26.x, _c37.x); \
  (WH) = half4(_c04.y, _c15.y, _c26.y, _c37.y); \
}

#define OXIL_UNPACK8_Q3(U, WL, WH) { \
  const half2 _c04 = as_type<half2>((((U) & 0x7u) | ((((U) >> 12u) & 0x7u) << 16u)) | 0x64006400u) - half2(1028.0h); \
  const half2 _c15 = as_type<half2>(((((U) >> 3u) & 0x7u) | ((((U) >> 15u) & 0x7u) << 16u)) | 0x64006400u) - half2(1028.0h); \
  const half2 _c26 = as_type<half2>(((((U) >> 6u) & 0x7u) | ((((U) >> 18u) & 0x7u) << 16u)) | 0x64006400u) - half2(1028.0h); \
  const half2 _c37 = as_type<half2>(((((U) >> 9u) & 0x7u) | ((((U) >> 21u) & 0x7u) << 16u)) | 0x64006400u) - half2(1028.0h); \
  (WL) = half4(_c04.x, _c15.x, _c26.x, _c37.x); \
  (WH) = half4(_c04.y, _c15.y, _c26.y, _c37.y); \
}

#define OXIL_UNPACK8_Q5(LO, HI, WL, WH) { \
  const uint32_t _q4 = ((LO) >> 20u) & 0x1Fu, _q5 = ((LO) >> 25u) & 0x1Fu; \
  const uint32_t _q6 = ((LO) >> 30u) | (((HI) & 7u) << 2u), _q7 = ((HI) >> 3u) & 0x1Fu; \
  const half2 _c04 = as_type<half2>((((LO) & 0x1Fu) | (_q4 << 16u)) | 0x64006400u) - half2(1040.0h); \
  const half2 _c15 = as_type<half2>(((((LO) >> 5u) & 0x1Fu) | (_q5 << 16u)) | 0x64006400u) - half2(1040.0h); \
  const half2 _c26 = as_type<half2>(((((LO) >> 10u) & 0x1Fu) | (_q6 << 16u)) | 0x64006400u) - half2(1040.0h); \
  const half2 _c37 = as_type<half2>(((((LO) >> 15u) & 0x1Fu) | (_q7 << 16u)) | 0x64006400u) - half2(1040.0h); \
  (WL) = half4(_c04.x, _c15.x, _c26.x, _c37.x); \
  (WH) = half4(_c04.y, _c15.y, _c26.y, _c37.y); \
}

#define OXIL_UNPACK8_Q8(U0, U1, WL, WH) { \
  const half2 _a02 = as_type<half2>(((U0) & 0x00FF00FFu) | 0x64006400u) - half2(1152.0h); \
  const half2 _a13 = as_type<half2>((((U0) >> 8u) & 0x00FF00FFu) | 0x64006400u) - half2(1152.0h); \
  const half2 _b02 = as_type<half2>(((U1) & 0x00FF00FFu) | 0x64006400u) - half2(1152.0h); \
  const half2 _b13 = as_type<half2>((((U1) >> 8u) & 0x00FF00FFu) | 0x64006400u) - half2(1152.0h); \
  (WL) = half4(_a02.x, _a13.x, _a02.y, _a13.y); \
  (WH) = half4(_b02.x, _b13.x, _b02.y, _b13.y); \
}

#define OXIL_ACCUM_TYPE float4
#define OXIL_ACCUM_ZERO float4(0.0f)
#define OXIL_DOT_CAST(V) float(V)

#if OXIL_MCAP == 8
#define OXIL_MAC_2ROWS(J, W0L, W0H, W1L, W1H, XS, QL, Q0L, Q0H, Q1L, Q1H) { \
  const threadgroup half4* _xp = (XS) + (J) * 128u + (QL); \
  half4 _x0, _x1; \
  _x0 = _xp[0*16]; _x1 = _xp[0*16+8]; (Q0L).x += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1L).x += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
  _x0 = _xp[1*16]; _x1 = _xp[1*16+8]; (Q0L).y += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1L).y += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
  _x0 = _xp[2*16]; _x1 = _xp[2*16+8]; (Q0L).z += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1L).z += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
  _x0 = _xp[3*16]; _x1 = _xp[3*16+8]; (Q0L).w += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1L).w += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
  _x0 = _xp[4*16]; _x1 = _xp[4*16+8]; (Q0H).x += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1H).x += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
  _x0 = _xp[5*16]; _x1 = _xp[5*16+8]; (Q0H).y += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1H).y += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
  _x0 = _xp[6*16]; _x1 = _xp[6*16+8]; (Q0H).z += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1H).z += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
  _x0 = _xp[7*16]; _x1 = _xp[7*16+8]; (Q0H).w += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1H).w += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
}
#define OXIL_MAC_1ROW(J, W0L, W0H, XS, QL, Q0L, Q0H) { \
  const threadgroup half4* _xp = (XS) + (J) * 128u + (QL); \
  (Q0L).x += OXIL_DOT_CAST(dot((W0L), _xp[0*16]) + dot((W0H), _xp[0*16+8])); \
  (Q0L).y += OXIL_DOT_CAST(dot((W0L), _xp[1*16]) + dot((W0H), _xp[1*16+8])); \
  (Q0L).z += OXIL_DOT_CAST(dot((W0L), _xp[2*16]) + dot((W0H), _xp[2*16+8])); \
  (Q0L).w += OXIL_DOT_CAST(dot((W0L), _xp[3*16]) + dot((W0H), _xp[3*16+8])); \
  (Q0H).x += OXIL_DOT_CAST(dot((W0L), _xp[4*16]) + dot((W0H), _xp[4*16+8])); \
  (Q0H).y += OXIL_DOT_CAST(dot((W0L), _xp[5*16]) + dot((W0H), _xp[5*16+8])); \
  (Q0H).z += OXIL_DOT_CAST(dot((W0L), _xp[6*16]) + dot((W0H), _xp[6*16+8])); \
  (Q0H).w += OXIL_DOT_CAST(dot((W0L), _xp[7*16]) + dot((W0H), _xp[7*16+8])); \
}
#else
#define OXIL_MAC_2ROWS(J, W0L, W0H, W1L, W1H, XS, QL, Q0L, Q0H, Q1L, Q1H) { \
  const threadgroup half4* _xp = (XS) + (J) * 64u + (QL); \
  half4 _x0, _x1; \
  _x0 = _xp[0*16]; _x1 = _xp[0*16+8]; (Q0L).x += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1L).x += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
  _x0 = _xp[1*16]; _x1 = _xp[1*16+8]; (Q0L).y += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1L).y += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
  _x0 = _xp[2*16]; _x1 = _xp[2*16+8]; (Q0L).z += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1L).z += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
  _x0 = _xp[3*16]; _x1 = _xp[3*16+8]; (Q0L).w += OXIL_DOT_CAST(dot((W0L), _x0) + dot((W0H), _x1)); (Q1L).w += OXIL_DOT_CAST(dot((W1L), _x0) + dot((W1H), _x1)); \
}
#define OXIL_MAC_1ROW(J, W0L, W0H, XS, QL, Q0L, Q0H) { \
  const threadgroup half4* _xp = (XS) + (J) * 64u + (QL); \
  (Q0L).x += OXIL_DOT_CAST(dot((W0L), _xp[0*16]) + dot((W0H), _xp[0*16+8])); \
  (Q0L).y += OXIL_DOT_CAST(dot((W0L), _xp[1*16]) + dot((W0H), _xp[1*16+8])); \
  (Q0L).z += OXIL_DOT_CAST(dot((W0L), _xp[2*16]) + dot((W0H), _xp[2*16+8])); \
  (Q0L).w += OXIL_DOT_CAST(dot((W0L), _xp[3*16]) + dot((W0H), _xp[3*16+8])); \
}
#endif

#if OXIL_BITS == 4
#define OXIL_STEP32_2ROWS(WP0, WP1, XS, QL, Q0L, Q0H, Q1L, Q1H) { \
  const device uint2* _q0 = (const device uint2*)(WP0); \
  const device uint2* _q1 = (const device uint2*)(WP1); \
  const uint4 _v0 = uint4(_q0[0], _q0[1]); \
  const uint4 _v1 = uint4(_q1[0], _q1[1]); \
  half4 _w0l, _w0h, _w1l, _w1h; \
  OXIL_UNPACK8_Q4(_v0.x, _w0l, _w0h); OXIL_UNPACK8_Q4(_v1.x, _w1l, _w1h); OXIL_MAC_2ROWS(0u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q4(_v0.y, _w0l, _w0h); OXIL_UNPACK8_Q4(_v1.y, _w1l, _w1h); OXIL_MAC_2ROWS(1u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q4(_v0.z, _w0l, _w0h); OXIL_UNPACK8_Q4(_v1.z, _w1l, _w1h); OXIL_MAC_2ROWS(2u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q4(_v0.w, _w0l, _w0h); OXIL_UNPACK8_Q4(_v1.w, _w1l, _w1h); OXIL_MAC_2ROWS(3u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
}
#define OXIL_STEP32_1ROW(WP0, XS, QL, Q0L, Q0H) { \
  const device uint2* _q0 = (const device uint2*)(WP0); \
  const uint4 _v0 = uint4(_q0[0], _q0[1]); \
  half4 _w0l, _w0h; \
  OXIL_UNPACK8_Q4(_v0.x, _w0l, _w0h); OXIL_MAC_1ROW(0u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q4(_v0.y, _w0l, _w0h); OXIL_MAC_1ROW(1u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q4(_v0.z, _w0l, _w0h); OXIL_MAC_1ROW(2u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q4(_v0.w, _w0l, _w0h); OXIL_MAC_1ROW(3u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
}
#elif OXIL_BITS == 3
#define OXIL_STEP32_2ROWS(WP0, WP1, XS, QL, Q0L, Q0H, Q1L, Q1H) { \
  const device uint32_t* _p0 = (const device uint32_t*)(WP0); \
  const device uint32_t* _p1 = (const device uint32_t*)(WP1); \
  const uint32_t _a0 = _p0[0], _b0 = _p0[1], _c0 = _p0[2]; \
  const uint32_t _a1 = _p1[0], _b1 = _p1[1], _c1 = _p1[2]; \
  half4 _w0l, _w0h, _w1l, _w1h; \
  OXIL_UNPACK8_Q3(_a0 & 0xFFFFFFu, _w0l, _w0h); OXIL_UNPACK8_Q3(_a1 & 0xFFFFFFu, _w1l, _w1h); OXIL_MAC_2ROWS(0u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q3((_a0 >> 24u) | ((_b0 & 0xFFFFu) << 8u), _w0l, _w0h); OXIL_UNPACK8_Q3((_a1 >> 24u) | ((_b1 & 0xFFFFu) << 8u), _w1l, _w1h); OXIL_MAC_2ROWS(1u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q3((_b0 >> 16u) | ((_c0 & 0xFFu) << 16u), _w0l, _w0h); OXIL_UNPACK8_Q3((_b1 >> 16u) | ((_c1 & 0xFFu) << 16u), _w1l, _w1h); OXIL_MAC_2ROWS(2u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q3(_c0 >> 8u, _w0l, _w0h); OXIL_UNPACK8_Q3(_c1 >> 8u, _w1l, _w1h); OXIL_MAC_2ROWS(3u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
}
#define OXIL_STEP32_1ROW(WP0, XS, QL, Q0L, Q0H) { \
  const device uint32_t* _p0 = (const device uint32_t*)(WP0); \
  const uint32_t _a0 = _p0[0], _b0 = _p0[1], _c0 = _p0[2]; \
  half4 _w0l, _w0h; \
  OXIL_UNPACK8_Q3(_a0 & 0xFFFFFFu, _w0l, _w0h); OXIL_MAC_1ROW(0u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q3((_a0 >> 24u) | ((_b0 & 0xFFFFu) << 8u), _w0l, _w0h); OXIL_MAC_1ROW(1u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q3((_b0 >> 16u) | ((_c0 & 0xFFu) << 16u), _w0l, _w0h); OXIL_MAC_1ROW(2u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q3(_c0 >> 8u, _w0l, _w0h); OXIL_MAC_1ROW(3u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
}
#elif OXIL_BITS == 5
#define OXIL_STEP32_2ROWS(WP0, WP1, XS, QL, Q0L, Q0H, Q1L, Q1H) { \
  const device uint32_t* _p0 = (const device uint32_t*)(WP0); \
  const device uint32_t* _p1 = (const device uint32_t*)(WP1); \
  const uint32_t _a0 = _p0[0], _a1 = _p0[1], _a2 = _p0[2], _a3 = _p0[3], _a4 = _p0[4]; \
  const uint32_t _b0 = _p1[0], _b1 = _p1[1], _b2 = _p1[2], _b3 = _p1[3], _b4 = _p1[4]; \
  half4 _w0l, _w0h, _w1l, _w1h; \
  OXIL_UNPACK8_Q5(_a0, _a1 & 0xFFu, _w0l, _w0h); OXIL_UNPACK8_Q5(_b0, _b1 & 0xFFu, _w1l, _w1h); OXIL_MAC_2ROWS(0u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q5((_a1 >> 8u) | (_a2 << 24u), (_a2 >> 8u) & 0xFFu, _w0l, _w0h); OXIL_UNPACK8_Q5((_b1 >> 8u) | (_b2 << 24u), (_b2 >> 8u) & 0xFFu, _w1l, _w1h); OXIL_MAC_2ROWS(1u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q5((_a2 >> 16u) | (_a3 << 16u), (_a3 >> 16u) & 0xFFu, _w0l, _w0h); OXIL_UNPACK8_Q5((_b2 >> 16u) | (_b3 << 16u), (_b3 >> 16u) & 0xFFu, _w1l, _w1h); OXIL_MAC_2ROWS(2u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q5((_a3 >> 24u) | (_a4 << 8u), _a4 >> 24u, _w0l, _w0h); OXIL_UNPACK8_Q5((_b3 >> 24u) | (_b4 << 8u), _b4 >> 24u, _w1l, _w1h); OXIL_MAC_2ROWS(3u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
}
#define OXIL_STEP32_1ROW(WP0, XS, QL, Q0L, Q0H) { \
  const device uint32_t* _p0 = (const device uint32_t*)(WP0); \
  const uint32_t _a0 = _p0[0], _a1 = _p0[1], _a2 = _p0[2], _a3 = _p0[3], _a4 = _p0[4]; \
  half4 _w0l, _w0h; \
  OXIL_UNPACK8_Q5(_a0, _a1 & 0xFFu, _w0l, _w0h); OXIL_MAC_1ROW(0u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q5((_a1 >> 8u) | (_a2 << 24u), (_a2 >> 8u) & 0xFFu, _w0l, _w0h); OXIL_MAC_1ROW(1u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q5((_a2 >> 16u) | (_a3 << 16u), (_a3 >> 16u) & 0xFFu, _w0l, _w0h); OXIL_MAC_1ROW(2u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q5((_a3 >> 24u) | (_a4 << 8u), _a4 >> 24u, _w0l, _w0h); OXIL_MAC_1ROW(3u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
}
#elif OXIL_BITS == 8
#define OXIL_STEP32_2ROWS(WP0, WP1, XS, QL, Q0L, Q0H, Q1L, Q1H) { \
  const device uint2* _p0 = (const device uint2*)(WP0); \
  const device uint2* _p1 = (const device uint2*)(WP1); \
  const uint4 _a0 = uint4(_p0[0], _p0[1]), _b0 = uint4(_p0[2], _p0[3]); \
  const uint4 _a1 = uint4(_p1[0], _p1[1]), _b1 = uint4(_p1[2], _p1[3]); \
  half4 _w0l, _w0h, _w1l, _w1h; \
  OXIL_UNPACK8_Q8(_a0.x, _a0.y, _w0l, _w0h); OXIL_UNPACK8_Q8(_a1.x, _a1.y, _w1l, _w1h); OXIL_MAC_2ROWS(0u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q8(_a0.z, _a0.w, _w0l, _w0h); OXIL_UNPACK8_Q8(_a1.z, _a1.w, _w1l, _w1h); OXIL_MAC_2ROWS(1u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q8(_b0.x, _b0.y, _w0l, _w0h); OXIL_UNPACK8_Q8(_b1.x, _b1.y, _w1l, _w1h); OXIL_MAC_2ROWS(2u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
  OXIL_UNPACK8_Q8(_b0.z, _b0.w, _w0l, _w0h); OXIL_UNPACK8_Q8(_b1.z, _b1.w, _w1l, _w1h); OXIL_MAC_2ROWS(3u, _w0l, _w0h, _w1l, _w1h, XS, QL, Q0L, Q0H, Q1L, Q1H); \
}
#define OXIL_STEP32_1ROW(WP0, XS, QL, Q0L, Q0H) { \
  const device uint2* _p0 = (const device uint2*)(WP0); \
  const uint4 _a0 = uint4(_p0[0], _p0[1]), _b0 = uint4(_p0[2], _p0[3]); \
  half4 _w0l, _w0h; \
  OXIL_UNPACK8_Q8(_a0.x, _a0.y, _w0l, _w0h); OXIL_MAC_1ROW(0u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q8(_a0.z, _a0.w, _w0l, _w0h); OXIL_MAC_1ROW(1u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q8(_b0.x, _b0.y, _w0l, _w0h); OXIL_MAC_1ROW(2u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
  OXIL_UNPACK8_Q8(_b0.z, _b0.w, _w0l, _w0h); OXIL_MAC_1ROW(3u, _w0l, _w0h, XS, QL, Q0L, Q0H); \
}
#endif

kernel void oxil_qgemm_skinny_m(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]],
    const device ushort* biases [[buffer(3)]],
    device ushort* y [[buffer(4)]],
    constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint ROWS_TG = (OXIL_TG / 8u) * OXIL_NR;
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));
  constexpr size_t W_STEP = 256u * size_t(OXIL_BITS) / 8u;
  const uint tid = sg * 32u + lane;
  const uint q_id = lane >> 3u;
  const uint q_lane = lane & 7u;
  const uint r0 = tgp.y * ROWS_TG + (sg * 4u + q_id) * OXIL_NR;
  const bool ok0 = (r0 < p.N);
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K) >> G_SHIFT;
  const size_t lane_off = size_t(q_lane * 32u) * size_t(OXIL_BITS) / 8u;
  const size_t s0 = ok0 ? size_t(oxil_map_row(r0, p)) : 0u;
  const device uint8_t* wp0 = w + s0 * w_row_bytes + lane_off;
  const device ushort* sp0 = scales + s0 * n_groups;
  const device ushort* bp0 = biases + s0 * n_groups;
#if OXIL_NR == 2
  const bool ok1 = (r0 + 1u < p.N);
  const size_t s1 = ok1 ? size_t(oxil_map_row(r0 + 1u, p)) : s0;
  const device uint8_t* wp1 = w + s1 * w_row_bytes + lane_off;
  const device ushort* sp1 = scales + s1 * n_groups;
  const device ushort* bp1 = biases + s1 * n_groups;
#endif

  alignas(16) threadgroup half4 x_s[OXIL_MCAP * 64];
  threadgroup float x_sc_s[OXIL_MCAP * 8];
  threadgroup float x_sum_s[OXIL_MCAP * 8];

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);

  float4 a0_lo = float4(0.0f), a0_hi = float4(0.0f);
#if OXIL_NR == 2
  float4 a1_lo = float4(0.0f), a1_hi = float4(0.0f);
#endif

  for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
    OXIL_LOAD_X256(x, p.M, p.K, k_base, x_f16, tid, x_s, x_sc_s, x_sum_s);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
    const float sc0 = oxil_ld16(sp0[g], w_f16);
    const float bi0 = fma(OXIL_Q_CENTER, sc0, oxil_ld16(bp0[g], w_f16));
    const float4 xsc_lo = float4(x_sc_s[0*8+q_lane], x_sc_s[1*8+q_lane], x_sc_s[2*8+q_lane], x_sc_s[3*8+q_lane]);
    const float4 xs_lo  = float4(x_sum_s[0*8+q_lane], x_sum_s[1*8+q_lane], x_sum_s[2*8+q_lane], x_sum_s[3*8+q_lane]);
#if OXIL_MCAP == 8
    const float4 xsc_hi = float4(x_sc_s[4*8+q_lane], x_sc_s[5*8+q_lane], x_sc_s[6*8+q_lane], x_sc_s[7*8+q_lane]);
    const float4 xs_hi  = float4(x_sum_s[4*8+q_lane], x_sum_s[5*8+q_lane], x_sum_s[6*8+q_lane], x_sum_s[7*8+q_lane]);
#endif
    OXIL_ACCUM_TYPE q0_lo = OXIL_ACCUM_ZERO, q0_hi = OXIL_ACCUM_ZERO;
#if OXIL_NR == 2
    const float sc1 = oxil_ld16(sp1[g], w_f16);
    const float bi1 = fma(OXIL_Q_CENTER, sc1, oxil_ld16(bp1[g], w_f16));
    OXIL_ACCUM_TYPE q1_lo = OXIL_ACCUM_ZERO, q1_hi = OXIL_ACCUM_ZERO;
    OXIL_STEP32_2ROWS(wp0, wp1, x_s, q_lane, q0_lo, q0_hi, q1_lo, q1_hi);
    a0_lo = fma(sc0 * xsc_lo, float4(q0_lo), fma(bi0, xs_lo, a0_lo));
    a1_lo = fma(sc1 * xsc_lo, float4(q1_lo), fma(bi1, xs_lo, a1_lo));
#if OXIL_MCAP == 8
    a0_hi = fma(sc0 * xsc_hi, float4(q0_hi), fma(bi0, xs_hi, a0_hi));
    a1_hi = fma(sc1 * xsc_hi, float4(q1_hi), fma(bi1, xs_hi, a1_hi));
#else
    (void)q0_hi; (void)q1_hi;
#endif
    wp1 += W_STEP;
#else
    OXIL_STEP32_1ROW(wp0, x_s, q_lane, q0_lo, q0_hi);
    a0_lo = fma(sc0 * xsc_lo, float4(q0_lo), fma(bi0, xs_lo, a0_lo));
#if OXIL_MCAP == 8
    a0_hi = fma(sc0 * xsc_hi, float4(q0_hi), fma(bi0, xs_hi, a0_hi));
#else
    (void)q0_hi;
#endif
#endif
    wp0 += W_STEP;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  a0_lo = oxil_qreduce4(a0_lo);
#if OXIL_MCAP == 8
  a0_hi = oxil_qreduce4(a0_hi);
#endif
#if OXIL_NR == 2
  a1_lo = oxil_qreduce4(a1_lo);
#if OXIL_MCAP == 8
  a1_hi = oxil_qreduce4(a1_hi);
#endif
#endif

  if (q_lane == 0u) {
    const size_t ys = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
    const size_t yc = size_t(p.y_col_off) + size_t(r0);
    if (ok0) {
      if (0u < p.M) y[0u * ys + yc] = oxil_st16(a0_lo.x, y_f16);
      if (1u < p.M) y[1u * ys + yc] = oxil_st16(a0_lo.y, y_f16);
      if (2u < p.M) y[2u * ys + yc] = oxil_st16(a0_lo.z, y_f16);
      if (3u < p.M) y[3u * ys + yc] = oxil_st16(a0_lo.w, y_f16);
#if OXIL_MCAP == 8
      if (4u < p.M) y[4u * ys + yc] = oxil_st16(a0_hi.x, y_f16);
      if (5u < p.M) y[5u * ys + yc] = oxil_st16(a0_hi.y, y_f16);
      if (6u < p.M) y[6u * ys + yc] = oxil_st16(a0_hi.z, y_f16);
      if (7u < p.M) y[7u * ys + yc] = oxil_st16(a0_hi.w, y_f16);
#endif
    }
#if OXIL_NR == 2
    if (ok1) {
      if (0u < p.M) y[0u * ys + yc + 1u] = oxil_st16(a1_lo.x, y_f16);
      if (1u < p.M) y[1u * ys + yc + 1u] = oxil_st16(a1_lo.y, y_f16);
      if (2u < p.M) y[2u * ys + yc + 1u] = oxil_st16(a1_lo.z, y_f16);
      if (3u < p.M) y[3u * ys + yc + 1u] = oxil_st16(a1_lo.w, y_f16);
#if OXIL_MCAP == 8
      if (4u < p.M) y[4u * ys + yc + 1u] = oxil_st16(a1_hi.x, y_f16);
      if (5u < p.M) y[5u * ys + yc + 1u] = oxil_st16(a1_hi.y, y_f16);
      if (6u < p.M) y[6u * ys + yc + 1u] = oxil_st16(a1_hi.z, y_f16);
      if (7u < p.M) y[7u * ys + yc + 1u] = oxil_st16(a1_hi.w, y_f16);
#endif
    }
#endif
  }
}

#if OXIL_TG == 128 && OXIL_NR == 2
kernel void oxil_lm_head_argmax_skinny_stage1(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]],
    const device ushort* biases [[buffer(3)]],
    device float* tile_vals [[buffer(4)]],
    device uint* tile_ids [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));
  constexpr size_t W_STEP = 256u * size_t(OXIL_BITS) / 8u;
  const uint tid = sg * 32u + lane;
  const uint q_id = lane >> 3u;
  const uint q_lane = lane & 7u;
  const uint n_base = tgp.y * 32u;
  const uint loc0 = sg * 8u + q_id * 2u;
  const uint r0 = n_base + loc0;
  const bool ok0 = (r0 < p.N);
  const bool ok1 = (r0 + 1u < p.N);
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K) >> G_SHIFT;
  const size_t lane_off = size_t(q_lane * 32u) * size_t(OXIL_BITS) / 8u;
  const size_t s0 = ok0 ? size_t(oxil_map_row(r0, p)) : 0u;
  const size_t s1 = ok1 ? size_t(oxil_map_row(r0 + 1u, p)) : s0;
  const device uint8_t* wp0 = w + s0 * w_row_bytes + lane_off;
  const device uint8_t* wp1 = w + s1 * w_row_bytes + lane_off;
  const device ushort* sp0 = scales + s0 * n_groups;
  const device ushort* bp0 = biases + s0 * n_groups;
  const device ushort* sp1 = scales + s1 * n_groups;
  const device ushort* bp1 = biases + s1 * n_groups;

  alignas(16) threadgroup half4 x_s[OXIL_MCAP * 64];
  threadgroup float x_sc_s[OXIL_MCAP * 8];
  threadgroup float x_sum_s[OXIL_MCAP * 8];
  threadgroup float out_s[OXIL_MCAP * 32];

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);

  float4 a0_lo = float4(0.0f), a0_hi = float4(0.0f);
  float4 a1_lo = float4(0.0f), a1_hi = float4(0.0f);

  for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
    OXIL_LOAD_X256(x, p.M, p.K, k_base, x_f16, tid, x_s, x_sc_s, x_sum_s);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
    const float sc0 = oxil_ld16(sp0[g], w_f16);
    const float bi0 = fma(OXIL_Q_CENTER, sc0, oxil_ld16(bp0[g], w_f16));
    const float sc1 = oxil_ld16(sp1[g], w_f16);
    const float bi1 = fma(OXIL_Q_CENTER, sc1, oxil_ld16(bp1[g], w_f16));
    const float4 xsc_lo = float4(x_sc_s[0*8+q_lane], x_sc_s[1*8+q_lane], x_sc_s[2*8+q_lane], x_sc_s[3*8+q_lane]);
    const float4 xs_lo  = float4(x_sum_s[0*8+q_lane], x_sum_s[1*8+q_lane], x_sum_s[2*8+q_lane], x_sum_s[3*8+q_lane]);
#if OXIL_MCAP == 8
    const float4 xsc_hi = float4(x_sc_s[4*8+q_lane], x_sc_s[5*8+q_lane], x_sc_s[6*8+q_lane], x_sc_s[7*8+q_lane]);
    const float4 xs_hi  = float4(x_sum_s[4*8+q_lane], x_sum_s[5*8+q_lane], x_sum_s[6*8+q_lane], x_sum_s[7*8+q_lane]);
#endif
    OXIL_ACCUM_TYPE q0_lo = OXIL_ACCUM_ZERO, q0_hi = OXIL_ACCUM_ZERO;
    OXIL_ACCUM_TYPE q1_lo = OXIL_ACCUM_ZERO, q1_hi = OXIL_ACCUM_ZERO;
    OXIL_STEP32_2ROWS(wp0, wp1, x_s, q_lane, q0_lo, q0_hi, q1_lo, q1_hi);
    a0_lo = fma(sc0 * xsc_lo, float4(q0_lo), fma(bi0, xs_lo, a0_lo));
    a1_lo = fma(sc1 * xsc_lo, float4(q1_lo), fma(bi1, xs_lo, a1_lo));
#if OXIL_MCAP == 8
    a0_hi = fma(sc0 * xsc_hi, float4(q0_hi), fma(bi0, xs_hi, a0_hi));
    a1_hi = fma(sc1 * xsc_hi, float4(q1_hi), fma(bi1, xs_hi, a1_hi));
#else
    (void)q0_hi; (void)q1_hi;
#endif
    wp0 += W_STEP;
    wp1 += W_STEP;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  a0_lo = oxil_qreduce4(a0_lo);
  a1_lo = oxil_qreduce4(a1_lo);
#if OXIL_MCAP == 8
  a0_hi = oxil_qreduce4(a0_hi);
  a1_hi = oxil_qreduce4(a1_hi);
#endif
  if (q_lane == 0u) {
    out_s[0u * 32u + loc0] = ok0 ? a0_lo.x : -FLT_MAX; out_s[0u * 32u + loc0 + 1u] = ok1 ? a1_lo.x : -FLT_MAX;
    out_s[1u * 32u + loc0] = ok0 ? a0_lo.y : -FLT_MAX; out_s[1u * 32u + loc0 + 1u] = ok1 ? a1_lo.y : -FLT_MAX;
    out_s[2u * 32u + loc0] = ok0 ? a0_lo.z : -FLT_MAX; out_s[2u * 32u + loc0 + 1u] = ok1 ? a1_lo.z : -FLT_MAX;
    out_s[3u * 32u + loc0] = ok0 ? a0_lo.w : -FLT_MAX; out_s[3u * 32u + loc0 + 1u] = ok1 ? a1_lo.w : -FLT_MAX;
#if OXIL_MCAP == 8
    out_s[4u * 32u + loc0] = ok0 ? a0_hi.x : -FLT_MAX; out_s[4u * 32u + loc0 + 1u] = ok1 ? a1_hi.x : -FLT_MAX;
    out_s[5u * 32u + loc0] = ok0 ? a0_hi.y : -FLT_MAX; out_s[5u * 32u + loc0 + 1u] = ok1 ? a1_hi.y : -FLT_MAX;
    out_s[6u * 32u + loc0] = ok0 ? a0_hi.z : -FLT_MAX; out_s[6u * 32u + loc0 + 1u] = ok1 ? a1_hi.z : -FLT_MAX;
    out_s[7u * 32u + loc0] = ok0 ? a0_hi.w : -FLT_MAX; out_s[7u * 32u + loc0 + 1u] = ok1 ? a1_hi.w : -FLT_MAX;
#endif
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_tiles = (p.N + 31u) / 32u;
  for (uint tok = sg; tok < p.M; tok += 4u) {
    const uint col = n_base + lane;
    float v = (col < p.N) ? out_s[tok * 32u + lane] : -FLT_MAX;
    uint id = (col < p.N) ? oxil_map_row(col, p) : 0xFFFFFFFFu;
    for (ushort d = 16; d >= 1; d >>= 1) {
      const float ov = simd_shuffle_down(v, d);
      const uint oi = simd_shuffle_down(id, d);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0u) {
      tile_vals[size_t(tok) * size_t(n_tiles) + size_t(tgp.y)] = v;
      tile_ids[size_t(tok) * size_t(n_tiles) + size_t(tgp.y)] = id;
    }
  }
}
#endif
)";
  return src;
}

// Wave-balanced zero-prescale dense BF16/F16 router (`M = 1..8`, `N in {256, 257}`, `K % 256 == 0`).
// Grid: {1, 128, 1}, TG: {64, 1, 1}. Flat 1D SRAM + explicit registers (zero AIR spill!).
inline std::string build_dense_skinny_router_source(bool use_bf16_hw, int m_cap) {
  std::string src = "#include <metal_stdlib>\nusing namespace metal;\n";
  src += "#define OXIL_MCAP " + std::to_string(m_cap) + "\n";
  if (use_bf16_hw) {
    src += R"(
inline float4 oxil_ld16x4(ushort4 v, bool is_f16) {
  return is_f16 ? float4(as_type<half4>(v)) : float4(as_type<bfloat4>(v));
}
inline ushort oxil_st16(float v, bool is_f16) {
  return is_f16 ? as_type<ushort>(half(metal::clamp(v, -65504.0f, 65504.0f))) : as_type<ushort>(bfloat(v));
}
)";
  } else {
    src += R"(
inline float4 oxil_ld16x4(ushort4 v, bool is_f16) {
  return is_f16 ? float4(as_type<half4>(v)) : as_type<float4>(uint4(v) << 16u);
}
inline ushort oxil_st16(float v, bool is_f16) {
  if (is_f16) return as_type<ushort>(half(metal::clamp(v, -65504.0f, 65504.0f)));
  if (((as_type<uint32_t>(v) & 0x7FFFFFFFu) > 0x7F800000u)) return 0x7FC0u;
  uint32_t u = as_type<uint32_t>(v);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return ushort(u >> 16u);
}
)";
  }

  src += R"(
struct QgemmParams {
  uint M;
  uint N;
  uint K;
  uint group_size;
  uint bits;
  uint prefix_rows;
  uint tail_start;
  uint flags;
  uint y_stride;
  uint y_col_off;
  uint pad0;
  uint pad1;
};

kernel void oxil_dense_skinny_router(
    const device ushort* x [[buffer(0)]],
    const device ushort* w [[buffer(1)]],
    device ushort* y [[buffer(2)]],
    constant QgemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tid = sg * 32u + lane;
  const uint row = tgp.y * 2u + sg;
  const bool do_extra = (p.N == 257u && tgp.y == 0u && sg == 0u);
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);

  alignas(16) threadgroup ushort4 x_s[OXIL_MCAP * 64];

  const device ushort4* wp = (const device ushort4*)(w + size_t(row) * size_t(p.K));
  const device ushort4* wp_ex = (const device ushort4*)(w + size_t(256u) * size_t(p.K));

  float4 a_lo = float4(0.0f), a_hi = float4(0.0f);
  float4 e_lo = float4(0.0f), e_hi = float4(0.0f);

  for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
#if OXIL_MCAP == 1
    const device ushort4* xp = (const device ushort4*)(x + size_t(k_base));
    x_s[tid] = xp[tid];
#elif OXIL_MCAP == 2
    const uint m0 = sg;
    const device ushort4* xp = (const device ushort4*)(x + size_t(m0) * size_t(p.K) + size_t(k_base));
    x_s[m0 * 64u + lane] = xp[lane]; x_s[m0 * 64u + 32u + lane] = xp[32u + lane];
#elif OXIL_MCAP == 4
    const uint m0 = tid >> 4u, c4 = tid & 15u;
    if (m0 < p.M) {
      const device ushort4* xp = (const device ushort4*)(x + size_t(m0) * size_t(p.K) + size_t(k_base));
      x_s[m0 * 64u + c4] = xp[c4]; x_s[m0 * 64u + 16u + c4] = xp[16u + c4];
      x_s[m0 * 64u + 32u + c4] = xp[32u + c4]; x_s[m0 * 64u + 48u + c4] = xp[48u + c4];
    } else {
      x_s[m0 * 64u + c4] = ushort4(0u); x_s[m0 * 64u + 16u + c4] = ushort4(0u);
      x_s[m0 * 64u + 32u + c4] = ushort4(0u); x_s[m0 * 64u + 48u + c4] = ushort4(0u);
    }
#else
    const uint m0 = tid >> 3u, c8 = (tid & 7u) * 8u;
    if (m0 < p.M) {
      const device ushort4* xp = (const device ushort4*)(x + size_t(m0) * size_t(p.K) + size_t(k_base)) + c8;
      for (uint j = 0u; j < 8u; ++j) x_s[m0 * 64u + c8 + j] = xp[j];
    } else {
      for (uint j = 0u; j < 8u; ++j) x_s[m0 * 64u + c8 + j] = ushort4(0u);
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k4 = k_base >> 2u;
    const float4 w0 = oxil_ld16x4(wp[k4 + lane], w_f16);
    const float4 w1 = oxil_ld16x4(wp[k4 + 32u + lane], w_f16);
    a_lo.x += dot(w0, oxil_ld16x4(x_s[0u * 64u + lane], x_f16)) + dot(w1, oxil_ld16x4(x_s[0u * 64u + 32u + lane], x_f16));
#if OXIL_MCAP >= 2
    a_lo.y += dot(w0, oxil_ld16x4(x_s[1u * 64u + lane], x_f16)) + dot(w1, oxil_ld16x4(x_s[1u * 64u + 32u + lane], x_f16));
#endif
#if OXIL_MCAP >= 4
    a_lo.z += dot(w0, oxil_ld16x4(x_s[2u * 64u + lane], x_f16)) + dot(w1, oxil_ld16x4(x_s[2u * 64u + 32u + lane], x_f16));
    a_lo.w += dot(w0, oxil_ld16x4(x_s[3u * 64u + lane], x_f16)) + dot(w1, oxil_ld16x4(x_s[3u * 64u + 32u + lane], x_f16));
#endif
#if OXIL_MCAP == 8
    a_hi.x += dot(w0, oxil_ld16x4(x_s[4u * 64u + lane], x_f16)) + dot(w1, oxil_ld16x4(x_s[4u * 64u + 32u + lane], x_f16));
    a_hi.y += dot(w0, oxil_ld16x4(x_s[5u * 64u + lane], x_f16)) + dot(w1, oxil_ld16x4(x_s[5u * 64u + 32u + lane], x_f16));
    a_hi.z += dot(w0, oxil_ld16x4(x_s[6u * 64u + lane], x_f16)) + dot(w1, oxil_ld16x4(x_s[6u * 64u + 32u + lane], x_f16));
    a_hi.w += dot(w0, oxil_ld16x4(x_s[7u * 64u + lane], x_f16)) + dot(w1, oxil_ld16x4(x_s[7u * 64u + 32u + lane], x_f16));
#endif
    if (do_extra) {
      const float4 f0 = oxil_ld16x4(wp_ex[k4 + lane], w_f16);
      const float4 f1 = oxil_ld16x4(wp_ex[k4 + 32u + lane], w_f16);
      e_lo.x += dot(f0, oxil_ld16x4(x_s[0u * 64u + lane], x_f16)) + dot(f1, oxil_ld16x4(x_s[0u * 64u + 32u + lane], x_f16));
#if OXIL_MCAP >= 2
      e_lo.y += dot(f0, oxil_ld16x4(x_s[1u * 64u + lane], x_f16)) + dot(f1, oxil_ld16x4(x_s[1u * 64u + 32u + lane], x_f16));
#endif
#if OXIL_MCAP >= 4
      e_lo.z += dot(f0, oxil_ld16x4(x_s[2u * 64u + lane], x_f16)) + dot(f1, oxil_ld16x4(x_s[2u * 64u + 32u + lane], x_f16));
      e_lo.w += dot(f0, oxil_ld16x4(x_s[3u * 64u + lane], x_f16)) + dot(f1, oxil_ld16x4(x_s[3u * 64u + 32u + lane], x_f16));
#endif
#if OXIL_MCAP == 8
      e_hi.x += dot(f0, oxil_ld16x4(x_s[4u * 64u + lane], x_f16)) + dot(f1, oxil_ld16x4(x_s[4u * 64u + 32u + lane], x_f16));
      e_hi.y += dot(f0, oxil_ld16x4(x_s[5u * 64u + lane], x_f16)) + dot(f1, oxil_ld16x4(x_s[5u * 64u + 32u + lane], x_f16));
      e_hi.z += dot(f0, oxil_ld16x4(x_s[6u * 64u + lane], x_f16)) + dot(f1, oxil_ld16x4(x_s[6u * 64u + 32u + lane], x_f16));
      e_hi.w += dot(f0, oxil_ld16x4(x_s[7u * 64u + lane], x_f16)) + dot(f1, oxil_ld16x4(x_s[7u * 64u + 32u + lane], x_f16));
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const size_t ys = size_t((p.y_stride != 0u) ? p.y_stride : p.N), yb = size_t(p.y_col_off);
  const float r0 = simd_sum(a_lo.x); if (lane == 0u && 0u < p.M) y[0u * ys + yb + size_t(row)] = oxil_st16(r0, y_f16);
#if OXIL_MCAP >= 2
  const float r1 = simd_sum(a_lo.y); if (lane == 0u && 1u < p.M) y[1u * ys + yb + size_t(row)] = oxil_st16(r1, y_f16);
#endif
#if OXIL_MCAP >= 4
  const float r2 = simd_sum(a_lo.z); if (lane == 0u && 2u < p.M) y[2u * ys + yb + size_t(row)] = oxil_st16(r2, y_f16);
  const float r3 = simd_sum(a_lo.w); if (lane == 0u && 3u < p.M) y[3u * ys + yb + size_t(row)] = oxil_st16(r3, y_f16);
#endif
#if OXIL_MCAP == 8
  const float r4 = simd_sum(a_hi.x); if (lane == 0u && 4u < p.M) y[4u * ys + yb + size_t(row)] = oxil_st16(r4, y_f16);
  const float r5 = simd_sum(a_hi.y); if (lane == 0u && 5u < p.M) y[5u * ys + yb + size_t(row)] = oxil_st16(r5, y_f16);
  const float r6 = simd_sum(a_hi.z); if (lane == 0u && 6u < p.M) y[6u * ys + yb + size_t(row)] = oxil_st16(r6, y_f16);
  const float r7 = simd_sum(a_hi.w); if (lane == 0u && 7u < p.M) y[7u * ys + yb + size_t(row)] = oxil_st16(r7, y_f16);
#endif
  if (do_extra) {
    const float q0 = simd_sum(e_lo.x); if (lane == 0u && 0u < p.M) y[0u * ys + yb + 256u] = oxil_st16(q0, y_f16);
#if OXIL_MCAP >= 2
    const float q1 = simd_sum(e_lo.y); if (lane == 0u && 1u < p.M) y[1u * ys + yb + 256u] = oxil_st16(q1, y_f16);
#endif
#if OXIL_MCAP >= 4
    const float q2 = simd_sum(e_lo.z); if (lane == 0u && 2u < p.M) y[2u * ys + yb + 256u] = oxil_st16(q2, y_f16);
    const float q3 = simd_sum(e_lo.w); if (lane == 0u && 3u < p.M) y[3u * ys + yb + 256u] = oxil_st16(q3, y_f16);
#endif
#if OXIL_MCAP == 8
    const float q4 = simd_sum(e_hi.x); if (lane == 0u && 4u < p.M) y[4u * ys + yb + 256u] = oxil_st16(q4, y_f16);
    const float q5 = simd_sum(e_hi.y); if (lane == 0u && 5u < p.M) y[5u * ys + yb + 256u] = oxil_st16(q5, y_f16);
    const float q6 = simd_sum(e_hi.z); if (lane == 0u && 6u < p.M) y[6u * ys + yb + 256u] = oxil_st16(q6, y_f16);
    const float q7 = simd_sum(e_hi.w); if (lane == 0u && 7u < p.M) y[7u * ys + yb + 256u] = oxil_st16(q7, y_f16);
#endif
  }
}
)";
  return src;
}

}  // namespace oxil::metal
