#pragma once

#include "qgemm_m3_argmax.hpp"
#include "qgemm_m3_fast_q4.hpp"
#include "qgemm_m3_fast_q4_ext.hpp"
#include "qgemm_m3_qmv.hpp"
#include "qgemm_m3_qmv_m2.hpp"

#include <string>

namespace oxil::metal {

// Clean-room ultra-high-bandwidth Apple Silicon QGEMM + QMV + fused lm_head+argmax.
inline std::string build_qgemm_m3_source(bool use_bf16_mma, int bits, int gs, bool is_l16 = false) {
  std::string hdr = "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n";
  hdr += "#define OXIL_BITS " + std::to_string(bits) + "\n";
  hdr += "#define OXIL_GS " + std::to_string(gs) + "\n";
  hdr += std::string("#define OXIL_L16 ") + (is_l16 ? "1\n" : "0\n");
  if (use_bf16_mma) {
    hdr += R"(
#define OXIL_USE_BF16_HW 1
using OxilStorageT = ushort;
using OxilMmaT = bfloat;
using OxilSgmMat = simdgroup_bfloat8x8;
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
    hdr += R"(
#define OXIL_USE_BF16_HW 0
using OxilStorageT = ushort;
using OxilMmaT = half;
using OxilSgmMat = simdgroup_half8x8;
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

  hdr += R"(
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

// 1-launch pre-scale (8 TGs x 256 threads, ~2 us): converts X [M, K] BF16 -> scaled half [8, K]
// (zero-padding rows M..7 so simdgroup_load never reads OOB for M < 8!) and writes
// `x_unscale[m] = (max_abs / (1024 * 64))` so QGEMM never re-scans or re-converts X!
kernel void oxil_prescale_x(
    const device OxilStorageT* x_in [[buffer(0)]],
    device OxilMmaT* x_mma [[buffer(1)]],
    device float* x_unscale [[buffer(2)]],
    constant uint4& mkf [[buffer(3)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint M = mkf.x;
  const uint K = mkf.y;
  const bool x_f16 = (mkf.z != 0u);
  device OxilMmaT* yp = x_mma + size_t(tok) * size_t(K);
  if (tok >= M) {
    if (tid == 0u) x_unscale[tok] = 0.0f;
    for (uint k = tid * 4u; k < K; k += 1024u) {
      ((device vec<OxilMmaT, 4>*)(yp + k))[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    return;
  }
  const device OxilStorageT* xp = x_in + size_t(tok) * size_t(K);
#if OXIL_USE_BF16_HW
  if (tid == 0u) x_unscale[tok] = 1.0f;
  for (uint k = tid * 4u; k < K; k += 1024u) {
    const ushort4 uv = ((const device ushort4*)(xp + k))[0];
    ((device bfloat4*)(yp + k))[0] = x_f16 ? bfloat4(as_type<half4>(uv)) : as_type<bfloat4>(uv);
  }
#else
  float mx = 0.0f;
  for (uint k = tid * 4u; k < K; k += 1024u) {
    const ushort4 uv = ((const device ushort4*)(xp + k))[0];
    const float4 fv = metal::abs(oxil_ld16x4(uv, x_f16));
    mx = metal::max(mx, metal::max(metal::max(fv.x, fv.y), metal::max(fv.z, fv.w)));
  }
  mx = simd_max(mx);
  threadgroup float sm[8];
  if (lane == 0u) sm[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = 0.0f;
  for (int i = 0; i < 8; ++i) gmax = metal::max(gmax, sm[i]);
  const float inv = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
  if (tid == 0u) x_unscale[tok] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
  for (uint k = tid * 4u; k < K; k += 1024u) {
    const ushort4 uv = ((const device ushort4*)(xp + k))[0];
    ((device half4*)(yp + k))[0] = half4(oxil_ld16x4(uv, x_f16) * inv);
  }
#endif
}

#if OXIL_BITS == 4
inline void oxil_dequant16_q4_u2(
    uint2 wv, float sf_raw, float bf_raw, threadgroup vec<OxilMmaT, 4>* dst) {
#if !OXIL_USE_BF16_HW
  const half sc = half(sf_raw * 64.0f);
  const half bi = half(bf_raw * 64.0f);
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
#else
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
#endif
}
#endif

inline uint4 oxil_ld_u4_a8(const device uint8_t* p) {
  const device uint2* q = (const device uint2*)p;
  return uint4(q[0], q[1]);
}
inline uint32_t oxil_ld_u32_s(const device uint8_t* p) {
  if ((ulong(p) & 3ULL) == 0ULL) return ((const device uint32_t*)p)[0];
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u);
}
inline uint2 oxil_ld_u2_s(const device uint8_t* p) {
  if ((ulong(p) & 7ULL) == 0ULL) return ((const device uint2*)p)[0];
  return uint2(oxil_ld_u32_s(p), oxil_ld_u32_s(p + 4));
}
inline uint4 oxil_ld_u4_s(const device uint8_t* p) {
  if ((ulong(p) & 15ULL) == 0ULL) return ((const device uint4*)p)[0];
  if ((ulong(p) & 7ULL) == 0ULL) { const device uint2* q = (const device uint2*)p; return uint4(q[0], q[1]); }
  return uint4(oxil_ld_u32_s(p), oxil_ld_u32_s(p + 4), oxil_ld_u32_s(p + 8), oxil_ld_u32_s(p + 12));
}

// Pure 2x-rate FP16-pipe (Apple7/8) / 38-op BF16 (Apple9+) dequant of 16 weights -> SRAM!
inline void oxil_dequant16_fast(
    const device uint8_t* p, float sf_raw, float bf_raw, threadgroup vec<OxilMmaT, 4>* dst) {
#if OXIL_BITS == 4
  oxil_dequant16_q4_u2(oxil_ld_u2_s(p), sf_raw, bf_raw, dst);
#elif !OXIL_USE_BF16_HW
  const half sc = half(sf_raw * 64.0f);
  const half bi = half(bf_raw * 64.0f);
#if OXIL_BITS == 8
  const uint4 wv = oxil_ld_u4_s(p);
  dst[0] = fma(half4(as_type<uchar4>(wv.x)), sc, bi);
  dst[1] = fma(half4(as_type<uchar4>(wv.y)), sc, bi);
  dst[2] = fma(half4(as_type<uchar4>(wv.z)), sc, bi);
  dst[3] = fma(half4(as_type<uchar4>(wv.w)), sc, bi);
#elif OXIL_BITS == 6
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
#elif OXIL_BITS == 3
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
#elif OXIL_BITS == 2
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
#elif OXIL_BITS == 5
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
#endif
#else
  // Apple9+ (M3/M4): native HW bfloat dequant (`OXIL_BITS == 4` handled above).
#if OXIL_BITS == 8
  const uint4 wv = oxil_ld_u4_s(p);
  dst[0] = bfloat4(fma(float4(as_type<uchar4>(wv.x)), sf_raw, bf_raw));
  dst[1] = bfloat4(fma(float4(as_type<uchar4>(wv.y)), sf_raw, bf_raw));
  dst[2] = bfloat4(fma(float4(as_type<uchar4>(wv.z)), sf_raw, bf_raw));
  dst[3] = bfloat4(fma(float4(as_type<uchar4>(wv.w)), sf_raw, bf_raw));
#elif OXIL_BITS == 6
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
#elif OXIL_BITS == 3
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
#elif OXIL_BITS == 2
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
#elif OXIL_BITS == 5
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
#endif
#endif
}

// Flagship zero-X-SRAM, zero-K-barrier MMA QGEMM (`WK=4, BM=8, BN=8, BK_TG=256 = 64/SG`):
// - `simdgroup_load` reads pre-scaled `x_mma` DIRECTLY from L1 cache (0 bytes X SRAM!)
// - Pure FP16-pipe `0x64006400u` Q4/Q8 unpack into ONLY 4.6 KB W SRAM -> max occupancy!
// - ZERO `threadgroup_barrier`s in the entire K-loop (1 single epilogue reduction barrier!).
// Grid: {1, ceil(N/8), 1}, TG: {128, 1, 1}.
kernel void oxil_qgemm_mma_fast(
    const device OxilMmaT* x_mma [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK_SG = 64u;
  constexpr uint BK_TG = 256u;
  constexpr uint W_STRIDE = 72u;
  constexpr uint BM_TILE = OXIL_L16 ? 16u : 8u;
  const uint m_base = tgp.x * BM_TILE;
  const uint n_base = tgp.y * 8u;
  if (m_base >= p.M || n_base >= p.N) return;
  const uint m_lo = min(8u, p.M - m_base);
  const uint m_hi = (p.M > m_base + 8u) ? min(8u, p.M - (m_base + 8u)) : 0u;

  // Apple7/8: 4.6 KB W SRAM reading prescaled `x_mma`; Apple9+: +4.6 KB SG-private `sg_x` (ZERO `prescale_x`!).
  alignas(16) threadgroup OxilMmaT sg_w[4 * 8 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (8u * W_STRIDE);
#if OXIL_USE_BF16_HW
  alignas(16) threadgroup bfloat sg_x[4 * 8 * W_STRIDE];
  threadgroup bfloat* my_xs = sg_x + sg * (8u * W_STRIDE);
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const device ushort* x_raw = reinterpret_cast<const device ushort*>(x_mma);
#endif

  const uint r_loc = lane >> 2u;   // 0..7
  const uint c16 = lane & 3u;      // 0..3 (16 elems/lane = 64 elems/row)
  const uint out_row = n_base + r_loc;
  const bool row_ok = (out_row < p.N);
  const uint src_row = row_ok ? oxil_map_row(out_row, p) : 0u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* w_ptr = w + size_t(src_row) * w_row_bytes;
  const device OxilStorageT* s_ptr = scales + size_t(src_row) * n_groups;
  const device OxilStorageT* b_ptr = biases + size_t(src_row) * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);
#if OXIL_USE_BF16_HW
  threadgroup bfloat4* xd =
      reinterpret_cast<threadgroup bfloat4*>(my_xs + r_loc * W_STRIDE + c16 * 16u);
#endif

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#if OXIL_L16
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  for (uint k_tg = 0u; k_tg < p.K; k_tg += BK_TG) {
    const uint k_base = k_tg + sg * BK_SG, k0 = k_base + c16 * 16u;
    const bool k_sg_ok = (k_base < p.K);
    if (k_sg_ok && row_ok && k0 < p.K) {
      const uint g = k0 / uint(OXIL_GS);
      oxil_dequant16_fast(
          w_ptr + size_t(k0) * size_t(OXIL_BITS) / 8u,
          oxil_ld16(s_ptr[g], w_f16), oxil_ld16(b_ptr[g], w_f16), wd);
    } else {
      wd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
#if OXIL_USE_BF16_HW
    if (k_sg_ok && r_loc < m_lo && k0 < p.K) {
      const device ushort4* xp = (const device ushort4*)(x_raw + size_t(m_base + r_loc) * size_t(p.K) + size_t(k0));
      xd[0] = x_f16 ? bfloat4(as_type<half4>(xp[0])) : as_type<bfloat4>(xp[0]);
      xd[1] = x_f16 ? bfloat4(as_type<half4>(xp[1])) : as_type<bfloat4>(xp[1]);
      xd[2] = x_f16 ? bfloat4(as_type<half4>(xp[2])) : as_type<bfloat4>(xp[2]);
      xd[3] = x_f16 ? bfloat4(as_type<half4>(xp[3])) : as_type<bfloat4>(xp[3]);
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
        xd[0] = x_f16 ? bfloat4(as_type<half4>(xp[0])) : as_type<bfloat4>(xp[0]);
        xd[1] = x_f16 ? bfloat4(as_type<half4>(xp[1])) : as_type<bfloat4>(xp[1]);
        xd[2] = x_f16 ? bfloat4(as_type<half4>(xp[2])) : as_type<bfloat4>(xp[2]);
        xd[3] = x_f16 ? bfloat4(as_type<half4>(xp[3])) : as_type<bfloat4>(xp[3]);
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

  // Wait for ALL 4 simdgroups to finish reading `sg_w` before aliasing `sg_w` as `red`!
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc0, red + sg * 64u, 8u);
#if OXIL_L16
  if (m_hi > 0u) simdgroup_store(acc1, red + 256u + sg * 64u, 8u);
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  if (sg == 0u) {
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u;
      const uint c = e & 7u;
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
      const uint r = e >> 3u;
      const uint c = e & 7u;
      if (r < m_hi && (n_base + c) < p.N) {
#if OXIL_USE_BF16_HW
        const float sum = red[256u + e] + red[320u + e] + red[384u + e] + red[448u + e];
#else
        const float sum =
            (red[256u + e] + red[320u + e] + red[384u + e] + red[448u + e]) * x_unscale[m_base + 8u + r];
#endif
        y[size_t(m_base + 8u + r) * y_stride + y_col_off + size_t(n_base + c)] = oxil_st16(sum, y_f16);
      }
    }
  }
#endif
}

// High-BW double-buffered SRAM-X + SRAM-W MMA QGEMM (`WN=4, TG=128, BN_TG=32`):
// - `OXIL_L16 == 0` (`M <= 8`): 1 `acc0`/SG (avoids Apple7 2-acc occupancy cliff -> 1.7x faster!).
// - `OXIL_L16 == 1` (`M = 9..16`): `acc0 + acc1` (1x weight DRAM read for L=9..16).
// - Apple9+ (`OXIL_USE_BF16_HW=1`): reads raw `x` directly as `bfloat4` (ZERO `prescale_x`!).
// - Apple7/8 (`OXIL_USE_BF16_HW=0`): reads pre-scaled `x_mma` (`half4`) + `x_unscale`.
kernel void oxil_qgemm_mma_wn4(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u;
  constexpr uint X_STRIDE = 72u;
  constexpr uint W_STRIDE = 72u;
  constexpr uint BM_TILE = OXIL_L16 ? 16u : 8u;
  const uint m_base = tgp.x * BM_TILE;
  if (m_base >= p.M) return;
  const uint tid = sg * 32u + lane;
  const uint m_lo = min(8u, p.M - m_base);
#if OXIL_L16
  const uint m_hi = (p.M > m_base + 8u) ? min(8u, p.M - (m_base + 8u)) : 0u;
  alignas(16) threadgroup OxilMmaT x_s[2 * 16 * X_STRIDE];
#else
  alignas(16) threadgroup OxilMmaT x_s[2 * 8 * X_STRIDE];
#endif
  const uint n_sg = tgp.y * 32u + sg * 8u;
  alignas(16) threadgroup OxilMmaT sg_w[4 * 8 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (8u * W_STRIDE);

  const uint xr = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  const uint r_loc = lane >> 2u;
  const uint c16 = lane & 3u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  constexpr size_t W_STEP = size_t(BK) * size_t(OXIL_BITS) / 8u;

  const uint out_r = n_sg + r_loc;
  const bool ok = (out_r < p.N);
  const uint src_r = ok ? oxil_map_row(out_r, p) : 0u;
  const device uint8_t* wp = w + size_t(src_r) * w_row_bytes + size_t(c16 * 16u) * size_t(OXIL_BITS) / 8u;
  const device OxilStorageT* sp = scales + size_t(src_r) * n_groups;
  const device OxilStorageT* bp = biases + size_t(src_r) * n_groups;

  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#if OXIL_L16
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

#if OXIL_USE_BF16_HW
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const device ushort* x_raw = reinterpret_cast<const device ushort*>(x_in);
#endif
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  uint buf = 0u;
#if OXIL_BITS == 4
  if ((p.K & 127u) == 0u && (ulong(w) & 7ULL) == 0ULL) {
    const uint col_sub = ((c16 & 1u) * 2u + (c16 >> 1u)) * 16u;
    threadgroup vec<OxilMmaT, 4>* wd_sub =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + col_sub);
    const device uint8_t* wp128 = w + size_t(src_r) * w_row_bytes + size_t(c16 * 16u);
    for (uint k_base = 0u; k_base < p.K; k_base += 128u) {
      const uint4 wv = ok ? oxil_ld_u4_a8(wp128) : uint4(0u);
      const uint2 sh_hi = uint2(simd_shuffle_xor(wv.z, 2), simd_shuffle_xor(wv.w, 2));
      const uint2 sh_lo = uint2(simd_shuffle_xor(wv.x, 2), simd_shuffle_xor(wv.y, 2));
      const uint2 w_c[2] = {
          ((c16 & 2u) == 0u) ? wv.xy : sh_hi,
          ((c16 & 2u) == 0u) ? sh_lo : wv.zw};
      wp128 += 64u;
#pragma unroll
      for (uint h = 0u; h < 2u; ++h) {
        const uint k_cur = k_base + h * 64u;
#if OXIL_L16
        threadgroup OxilMmaT* cur_xs = x_s + buf * (16u * X_STRIDE);
#else
        threadgroup OxilMmaT* cur_xs = x_s + buf * (8u * X_STRIDE);
#endif
        threadgroup vec<OxilMmaT, 4>* xd =
            reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + xr * X_STRIDE + xc4);
#if OXIL_USE_BF16_HW
        if (m_base + xr < p.M) {
          const ushort4 xv = reinterpret_cast<const device ushort4*>(
              x_raw + size_t(m_base + xr) * size_t(p.K) + size_t(k_cur + xc4))[0];
          xd[0] = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
        } else {
          xd[0] = bfloat4(0.0bf);
        }
#else
        xd[0] = reinterpret_cast<const device half4*>(
            x_in + size_t(m_base + xr) * size_t(p.K) + size_t(k_cur + xc4))[0];
#endif
#if OXIL_L16
        threadgroup vec<OxilMmaT, 4>* xd1 =
            reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + (8u + xr) * X_STRIDE + xc4);
#if OXIL_USE_BF16_HW
        if (m_base + 8u + xr < p.M) {
          const ushort4 xv1 = reinterpret_cast<const device ushort4*>(
              x_raw + size_t(m_base + 8u + xr) * size_t(p.K) + size_t(k_cur + xc4))[0];
          xd1[0] = x_f16 ? bfloat4(as_type<half4>(xv1)) : as_type<bfloat4>(xv1);
        } else {
          xd1[0] = bfloat4(0.0bf);
        }
#else
        const uint m_pad = (p.M + 7u) & ~7u;
        xd1[0] = (m_base + 8u + xr < m_pad)
            ? reinterpret_cast<const device half4*>(
                  x_in + size_t(m_base + 8u + xr) * size_t(p.K) + size_t(k_cur + xc4))[0]
            : half4(0.0h);
#endif
#endif
        if (ok) {
          const uint g = (k_cur + col_sub) / uint(OXIL_GS);
          oxil_dequant16_q4_u2(w_c[h], oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), wd_sub);
        } else {
          wd_sub[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd_sub[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
          wd_sub[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd_sub[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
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
    }
  } else
#endif
  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
#if OXIL_L16
    threadgroup OxilMmaT* cur_xs = x_s + buf * (16u * X_STRIDE);
#else
    threadgroup OxilMmaT* cur_xs = x_s + buf * (8u * X_STRIDE);
#endif
    threadgroup vec<OxilMmaT, 4>* xd =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + xr * X_STRIDE + xc4);
#if OXIL_USE_BF16_HW
    if (m_base + xr < p.M) {
      const ushort4 xv = reinterpret_cast<const device ushort4*>(
          x_raw + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
      xd[0] = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
    } else {
      xd[0] = bfloat4(0.0bf);
    }
#else
    xd[0] = reinterpret_cast<const device half4*>(
        x_in + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
#endif
#if OXIL_L16
    threadgroup vec<OxilMmaT, 4>* xd1 =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + (8u + xr) * X_STRIDE + xc4);
#if OXIL_USE_BF16_HW
    if (m_base + 8u + xr < p.M) {
      const ushort4 xv1 = reinterpret_cast<const device ushort4*>(
          x_raw + size_t(m_base + 8u + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
      xd1[0] = x_f16 ? bfloat4(as_type<half4>(xv1)) : as_type<bfloat4>(xv1);
    } else {
      xd1[0] = bfloat4(0.0bf);
    }
#else
    const uint m_pad = (p.M + 7u) & ~7u;
    xd1[0] = (m_base + 8u + xr < m_pad)
        ? reinterpret_cast<const device half4*>(
              x_in + size_t(m_base + 8u + xr) * size_t(p.K) + size_t(k_base + xc4))[0]
        : half4(0.0h);
#endif
#endif
    if (ok) {
      const uint g = (k_base + c16 * 16u) / uint(OXIL_GS);
      oxil_dequant16_fast(wp, oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), wd);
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
    wp += W_STEP;
    buf ^= 1u;
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  simdgroup_store(acc0, out_s, 8u);
#if OXIL_L16
  if (m_hi > 0u) simdgroup_store(acc1, out_s + 64u, 8u);
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint r = e >> 3u;
    const uint c = e & 7u;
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
  hdr += build_qgemm_m3_argmax_source();
  hdr += build_qgemm_m3_qmv_source();
  hdr += build_qgemm_m3_qmv_m2_source();
  hdr += build_qgemm_m3_fast_q4_source();
  hdr += build_qgemm_m3_fast_q4_ext_source();
  return hdr;
}

}  // namespace oxil::metal
