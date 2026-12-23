#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// High-throughput Affine Q8 and Q4 (group_size = 64, BF16 or F16 scales/biases) trunk kernels
// for MLX-converted Mistral 5 (`mistral_large5`, e.g. `*-mxfp4-a8-mtp` and oQ4 builds) across
// ALL Apple Silicon generations (M1-M4 Metal 3/4 + M5 fallback for T=1..3 & lm_head).
inline std::string build_mistral5_affine_linear_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5LinearParams {
  uint T;
  uint N;
  uint K;
  uint apply_relu2;   // 1 -> fused clamped_relu2(16.0) on BF16 output
  uint out_f32;       // 1 -> write FP32 output (router gate / lm_head)
  uint scale_is_f32;  // bit 1 -> affine scales/biases are F16 (else BF16)
  float clamp_scale;
  float inv_clamp_scale;
};

struct M5LmHeadArgmaxParams {
  uint T;         // 1..4
  uint V;         // vocab rows (262144)
  uint K;         // 3072
  uint n_blocks;  // 256 (Grid.x)
};

inline float m5_aff_ld16(ushort v, bool is_f16) {
  return is_f16 ? float(as_type<half>(v)) : m5_bf16_ld(v);
}

inline void m5_aff_store(device uint8_t* y_raw, uint r, uint c, float v, constant M5LinearParams& p) {
  if (p.apply_relu2 != 0u) v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
  if (p.out_f32 != 0u) {
    reinterpret_cast<device float*>(y_raw)[size_t(r) * size_t(p.N) + size_t(c)] = v;
  } else {
    reinterpret_cast<device ushort*>(y_raw)[size_t(r) * size_t(p.N) + size_t(c)] = m5_bf16_st(v);
  }
}

// ============================================================================
// T == 1 Dual-Row GEMV (8 rows/TG, TG=128) for Affine Q8 / Q4 (g=64)
// Grid: {ceil(N/8), 1, 1}, TG: {128, 1, 1}.
// ============================================================================
template <uint BITS>
inline void m5_aff_gemv_impl(
    const device ushort* x,
    const device uint8_t* w,
    const device ushort* scales,
    const device ushort* biases,
    device uint8_t* y_raw,
    constant M5LinearParams& p,
    uint tgp, uint sg, uint lane) {
  const uint r0 = (tgp * 4u + sg) * 2u;
  const uint r1 = r0 + 1u;
  if (r0 >= p.N) return;
  const bool ok1 = (r1 < p.N);
  const uint sr1 = ok1 ? r1 : r0;
  const bool w_f16 = ((p.scale_is_f32 & 2u) != 0u);
  const size_t n_groups = size_t(p.K >> 6u);
  const size_t row_bytes = size_t(p.K) * size_t(BITS) / 8u;
  const device uint8_t* wa = w + size_t(r0) * row_bytes;
  const device uint8_t* wb = w + size_t(sr1) * row_bytes;
  const device ushort* sa = scales + size_t(r0) * n_groups;
  const device ushort* ba = biases + size_t(r0) * n_groups;
  const device ushort* sb = scales + size_t(sr1) * n_groups;
  const device ushort* bb = biases + size_t(sr1) * n_groups;

  float acc0 = 0.0f, acc1 = 0.0f;
  // Each lane processes 16 weights at a time -> 512 weights per SG iteration.
  for (uint kb = 0u; kb < p.K; kb += 512u) {
    const uint k0 = kb + lane * 16u;
    if (k0 < p.K) {
      const uint g = k0 >> 6u;
      const float sc0 = m5_aff_ld16(sa[g], w_f16), bi0 = m5_aff_ld16(ba[g], w_f16);
      const float sc1 = m5_aff_ld16(sb[g], w_f16), bi1 = m5_aff_ld16(bb[g], w_f16);
      const device ushort4* xp = reinterpret_cast<const device ushort4*>(x + k0);
      const float4 v0 = m5_bf16x4_ld(xp[0]), v1 = m5_bf16x4_ld(xp[1]);
      const float4 v2 = m5_bf16x4_ld(xp[2]), v3 = m5_bf16x4_ld(xp[3]);
      const float4 sv = (v0 + v1) + (v2 + v3);
      const float xsum = (sv.x + sv.y) + (sv.z + sv.w);
      float q0 = 0.0f, q1 = 0.0f;
      if (BITS == 8u) {
        const uint4 w0 = m5_ld_uint4_safe(wa + k0);
        const uint4 w1 = m5_ld_uint4_safe(wb + k0);
        q0 = (metal::dot(float4(as_type<uchar4>(w0.x)), v0) + metal::dot(float4(as_type<uchar4>(w0.y)), v1))
           + (metal::dot(float4(as_type<uchar4>(w0.z)), v2) + metal::dot(float4(as_type<uchar4>(w0.w)), v3));
        q1 = (metal::dot(float4(as_type<uchar4>(w1.x)), v0) + metal::dot(float4(as_type<uchar4>(w1.y)), v1))
           + (metal::dot(float4(as_type<uchar4>(w1.z)), v2) + metal::dot(float4(as_type<uchar4>(w1.w)), v3));
      } else {
        const uint2 w0 = m5_ld_uint2_safe(wa + (k0 >> 1u));
        const uint2 w1 = m5_ld_uint2_safe(wb + (k0 >> 1u));
        const uint a_lo = w0.x, a_hi = w0.y, b_lo = w1.x, b_hi = w1.y;
        const float4 p0 = float4(v0.x, v0.y * (1.0f / 16.0f), v0.z * (1.0f / 256.0f), v0.w * (1.0f / 4096.0f));
        const float4 p1 = float4(v1.x, v1.y * (1.0f / 16.0f), v1.z * (1.0f / 256.0f), v1.w * (1.0f / 4096.0f));
        const float4 p2 = float4(v2.x, v2.y * (1.0f / 16.0f), v2.z * (1.0f / 256.0f), v2.w * (1.0f / 4096.0f));
        const float4 p3 = float4(v3.x, v3.y * (1.0f / 16.0f), v3.z * (1.0f / 256.0f), v3.w * (1.0f / 4096.0f));
        const uint a0h = a_lo >> 16u, a1h = a_hi >> 16u;
        const uint b0h = b_lo >> 16u, b1h = b_hi >> 16u;
        q0 = fma(p0.x, float(a_lo & 0x000Fu), fma(p0.y, float(a_lo & 0x00F0u), fma(p0.z, float(a_lo & 0x0F00u), p0.w * float(a_lo & 0xF000u))))
           + fma(p1.x, float(a0h  & 0x000Fu), fma(p1.y, float(a0h  & 0x00F0u), fma(p1.z, float(a0h  & 0x0F00u), p1.w * float(a0h  & 0xF000u))))
           + fma(p2.x, float(a_hi & 0x000Fu), fma(p2.y, float(a_hi & 0x00F0u), fma(p2.z, float(a_hi & 0x0F00u), p2.w * float(a_hi & 0xF000u))))
           + fma(p3.x, float(a1h  & 0x000Fu), fma(p3.y, float(a1h  & 0x00F0u), fma(p3.z, float(a1h  & 0x0F00u), p3.w * float(a1h  & 0xF000u))));
        q1 = fma(p0.x, float(b_lo & 0x000Fu), fma(p0.y, float(b_lo & 0x00F0u), fma(p0.z, float(b_lo & 0x0F00u), p0.w * float(b_lo & 0xF000u))))
           + fma(p1.x, float(b0h  & 0x000Fu), fma(p1.y, float(b0h  & 0x00F0u), fma(p1.z, float(b0h  & 0x0F00u), p1.w * float(b0h  & 0xF000u))))
           + fma(p2.x, float(b_hi & 0x000Fu), fma(p2.y, float(b_hi & 0x00F0u), fma(p2.z, float(b_hi & 0x0F00u), p2.w * float(b_hi & 0xF000u))))
           + fma(p3.x, float(b1h  & 0x000Fu), fma(p3.y, float(b1h  & 0x00F0u), fma(p3.z, float(b1h  & 0x0F00u), p3.w * float(b1h  & 0xF000u))));
      }
      acc0 = fma(sc0, q0, fma(bi0, xsum, acc0));
      acc1 = fma(sc1, q1, fma(bi1, xsum, acc1));
    }
  }
  acc0 = simd_sum(acc0);
  acc1 = simd_sum(acc1);
  if (lane == 0u) {
    m5_aff_store(y_raw, 0u, r0, acc0, p);
    if (ok1) m5_aff_store(y_raw, 0u, r1, acc1, p);
  }
}

// ============================================================================
// T = 2..4 Spill-Free Multi-Token SRAM-Cached GEMV (8 rows/TG, 1 weight read!)
// Explicit scalar accumulators + 4-reg streaming unpack -> ZERO register spills!
// Grid: {ceil(N/8), 1, 1}, TG: {128, 1, 1} (4 SGs x 2 rows/SG).
// ============================================================================
inline float4 m5_aff_q4_u16_f4_t4(uint packed16, float sc, float bi) {
  const uint p0 = ((packed16 & 0x000Fu) | ((packed16 & 0x00F0u) << 12u)) | 0x64006400u;
  const uint p1 = (((packed16 >> 8u) & 0x000Fu) | ((packed16 & 0xF000u) << 4u)) | 0x64006400u;
  const half2 h0 = as_type<half2>(p0) - half2(1024.0h);
  const half2 h1 = as_type<half2>(p1) - half2(1024.0h);
  return fma(float4(h0.x, h0.y, h1.x, h1.y), sc, bi);
}

template <uint BITS>
inline void m5_aff_gemv_t4_impl(
    const device ushort* x,
    const device uint8_t* w,
    const device ushort* scales,
    const device ushort* biases,
    device uint8_t* y_raw,
    constant M5LinearParams& p,
    uint tgp, uint tid, uint sg, uint lane,
    threadgroup ushort (*Xs)[512]) {
  const uint r0 = (tgp * 4u + sg) * 2u;
  const uint r1 = r0 + 1u;
  const bool ok0 = (r0 < p.N);
  const bool ok1 = (r1 < p.N);
  const uint sr0 = ok0 ? r0 : 0u;
  const uint sr1 = ok1 ? r1 : sr0;
  const bool w_f16 = ((p.scale_is_f32 & 2u) != 0u);
  const size_t n_groups = size_t(p.K >> 6u);
  const size_t row_bytes = size_t(p.K) * size_t(BITS) / 8u;
  const device uint8_t* wa = w + size_t(sr0) * row_bytes;
  const device uint8_t* wb = w + size_t(sr1) * row_bytes;
  const device ushort* sa = scales + size_t(sr0) * n_groups;
  const device ushort* ba = biases + size_t(sr0) * n_groups;
  const device ushort* sb = scales + size_t(sr1) * n_groups;
  const device ushort* bb = biases + size_t(sr1) * n_groups;

  const uint T = p.T;
  float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
  float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

  for (uint kb = 0u; kb < p.K; kb += 512u) {
    const uint c = tid * 4u;
    const bool c_ok = (kb + c + 3u < p.K);
    for (uint t = 0u; t < T; ++t) {
      *reinterpret_cast<threadgroup ushort4*>(&Xs[t][c]) = c_ok
          ? *reinterpret_cast<const device ushort4*>(x + size_t(t) * size_t(p.K) + size_t(kb + c))
          : ushort4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_loc = lane * 16u;
    const uint k0 = kb + k_loc;
    if (k0 < p.K) {
      const uint g = k0 >> 6u;
      const float sc0 = m5_aff_ld16(sa[g], w_f16), bi0 = m5_aff_ld16(ba[g], w_f16);
      const float sc1 = m5_aff_ld16(sb[g], w_f16), bi1 = m5_aff_ld16(bb[g], w_f16);
      const threadgroup ushort4* xp0 = reinterpret_cast<const threadgroup ushort4*>(&Xs[0][k_loc]);
      const threadgroup ushort4* xp1 = reinterpret_cast<const threadgroup ushort4*>(&Xs[1][k_loc]);
      const threadgroup ushort4* xp2 = reinterpret_cast<const threadgroup ushort4*>(&Xs[2][k_loc]);
      const threadgroup ushort4* xp3 = reinterpret_cast<const threadgroup ushort4*>(&Xs[3][k_loc]);
      if (BITS == 8u) {
        const uint4 w0 = m5_ld_uint4_safe(wa + k0);
        const uint4 w1 = m5_ld_uint4_safe(wb + k0);
        const uint w0a[4] = {w0.x, w0.y, w0.z, w0.w};
        const uint w1a[4] = {w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
          const float4 va = fma(float4(as_type<uchar4>(w0a[q])), sc0, bi0);
          const float4 vb = fma(float4(as_type<uchar4>(w1a[q])), sc1, bi1);
          const float4 x0 = m5_bf16x4_ld(xp0[q]);
          a0_0 += metal::dot(va, x0); a1_0 += metal::dot(vb, x0);
          if (T >= 2u) { const float4 x1 = m5_bf16x4_ld(xp1[q]); a0_1 += metal::dot(va, x1); a1_1 += metal::dot(vb, x1); }
          if (T >= 3u) { const float4 x2 = m5_bf16x4_ld(xp2[q]); a0_2 += metal::dot(va, x2); a1_2 += metal::dot(vb, x2); }
          if (T >= 4u) { const float4 x3 = m5_bf16x4_ld(xp3[q]); a0_3 += metal::dot(va, x3); a1_3 += metal::dot(vb, x3); }
        }
      } else {
        const uint2 w0 = m5_ld_uint2_safe(wa + (k0 >> 1u));
        const uint2 w1 = m5_ld_uint2_safe(wb + (k0 >> 1u));
        const uint p0a[4] = {w0.x & 0xFFFFu, w0.x >> 16u, w0.y & 0xFFFFu, w0.y >> 16u};
        const uint p1a[4] = {w1.x & 0xFFFFu, w1.x >> 16u, w1.y & 0xFFFFu, w1.y >> 16u};
#pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
          const float4 va = m5_aff_q4_u16_f4_t4(p0a[q], sc0, bi0);
          const float4 vb = m5_aff_q4_u16_f4_t4(p1a[q], sc1, bi1);
          const float4 x0 = m5_bf16x4_ld(xp0[q]);
          a0_0 += metal::dot(va, x0); a1_0 += metal::dot(vb, x0);
          if (T >= 2u) { const float4 x1 = m5_bf16x4_ld(xp1[q]); a0_1 += metal::dot(va, x1); a1_1 += metal::dot(vb, x1); }
          if (T >= 3u) { const float4 x2 = m5_bf16x4_ld(xp2[q]); a0_2 += metal::dot(va, x2); a1_2 += metal::dot(vb, x2); }
          if (T >= 4u) { const float4 x3 = m5_bf16x4_ld(xp3[q]); a0_3 += metal::dot(va, x3); a1_3 += metal::dot(vb, x3); }
        }
      }
    }
    if (kb + 512u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float s0_0 = simd_sum(a0_0), s1_0 = simd_sum(a1_0);
  if (lane == 0u) { if (ok0) m5_aff_store(y_raw, 0u, r0, s0_0, p); if (ok1) m5_aff_store(y_raw, 0u, r1, s1_0, p); }
  if (T >= 2u) {
    const float s0 = simd_sum(a0_1), s1 = simd_sum(a1_1);
    if (lane == 0u) { if (ok0) m5_aff_store(y_raw, 1u, r0, s0, p); if (ok1) m5_aff_store(y_raw, 1u, r1, s1, p); }
  }
  if (T >= 3u) {
    const float s0 = simd_sum(a0_2), s1 = simd_sum(a1_2);
    if (lane == 0u) { if (ok0) m5_aff_store(y_raw, 2u, r0, s0, p); if (ok1) m5_aff_store(y_raw, 2u, r1, s1, p); }
  }
  if (T >= 4u) {
    const float s0 = simd_sum(a0_3), s1 = simd_sum(a1_3);
    if (lane == 0u) { if (ok0) m5_aff_store(y_raw, 3u, r0, s0, p); if (ok1) m5_aff_store(y_raw, 3u, r1, s1, p); }
  }
}

// ============================================================================
// T >= 5 `simdgroup_matrix` Tiled GEMM (`BM in {8, 32}, BN = 64, BK = 64`)
// Grid: {ceil(N/64), ceil(T/BM), 1}, TG: {128, 1, 1}.
// ============================================================================
template <uint BM>
union M5AffMmaSmem {
  struct {
    half As[BM][72];
    half Bs[64][72];
  } ab;
  float Cs[BM][64];
};

template <uint BITS, uint BM>
inline void m5_aff_gemm_mma_impl(
    const device ushort* x,
    const device uint8_t* w,
    const device ushort* scales,
    const device ushort* biases,
    device uint8_t* y_raw,
    constant M5LinearParams& p,
    uint2 tgp, uint tid, uint sg,
    threadgroup M5AffMmaSmem<BM>& smem) {
  constexpr uint BN = 64u, BK = 64u;
  const uint n0 = tgp.x * BN;
  const uint m0 = tgp.y * BM;
  if (n0 >= p.N || m0 >= p.T) return;
  const bool w_f16 = ((p.scale_is_f32 & 2u) != 0u);
  const size_t n_groups = size_t(p.K >> 6u);
  const size_t row_bytes = size_t(p.K) * size_t(BITS) / 8u;

  constexpr uint SG_M_TILES = (BM == 32u) ? 2u : 1u;
  constexpr uint SG_N_TILES = (BM == 32u) ? 4u : 2u;
  const uint sg_m = (BM == 32u) ? ((sg >> 1u) * 16u) : 0u;
  const uint sg_n = (BM == 32u) ? ((sg & 1u) * 32u) : (sg * 16u);
  simdgroup_float8x8 acc[SG_M_TILES][SG_N_TILES];
  for (uint i = 0u; i < SG_M_TILES; ++i)
    for (uint j = 0u; j < SG_N_TILES; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint r_half = tid >> 2u;
  const uint c16 = tid & 3u;
  for (uint kb = 0u; kb < p.K; kb += BK) {
    for (uint idx = tid; idx < (BM * (BK >> 2u)); idx += 128u) {
      const uint r = idx >> 4u;
      const uint c = (idx & 15u) << 2u;
      const uint gm = m0 + r;
      const uint gk = kb + c;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smem.ab.As[r][c]);
      if (gm < p.T && (gk + 3u) < p.K) {
        const ushort4 v = *reinterpret_cast<const device ushort4*>(x + size_t(gm) * size_t(p.K) + size_t(gk));
        *dst = half4(
            metal::clamp(m5_bf16_ld(v.x), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.y), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.z), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.w), -65504.0f, 65504.0f));
      } else {
        *dst = half4(0.0h);
      }
    }
    const uint g = kb >> 6u;
#pragma unroll
    for (uint hi = 0u; hi < 2u; ++hi) {
      const uint r = r_half + hi * 32u;
      const uint gn = n0 + r;
      const uint gk = kb + c16 * 16u;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smem.ab.Bs[r][c16 * 16u]);
      if (gn < p.N) {
        const float sc = m5_aff_ld16(scales[size_t(gn) * n_groups + size_t(g)], w_f16);
        const float bi = m5_aff_ld16(biases[size_t(gn) * n_groups + size_t(g)], w_f16);
        if (BITS == 8u) {
          const uint4 wv = m5_ld_uint4_safe(w + size_t(gn) * row_bytes + size_t(gk));
          dst[0] = half4(metal::clamp(fma(float4(as_type<uchar4>(wv.x)), sc, bi), -65504.0f, 65504.0f));
          dst[1] = half4(metal::clamp(fma(float4(as_type<uchar4>(wv.y)), sc, bi), -65504.0f, 65504.0f));
          dst[2] = half4(metal::clamp(fma(float4(as_type<uchar4>(wv.z)), sc, bi), -65504.0f, 65504.0f));
          dst[3] = half4(metal::clamp(fma(float4(as_type<uchar4>(wv.w)), sc, bi), -65504.0f, 65504.0f));
        } else {
          const uint2 wv = m5_ld_uint2_safe(w + size_t(gn) * row_bytes + size_t(gk >> 1u));
          const uint a0 = wv.x, a1 = wv.y;
          dst[0] = half4(metal::clamp(fma(float4(float(a0 & 15u), float((a0 >> 4u) & 15u), float((a0 >> 8u) & 15u), float((a0 >> 12u) & 15u)), sc, bi), -65504.0f, 65504.0f));
          dst[1] = half4(metal::clamp(fma(float4(float((a0 >> 16u) & 15u), float((a0 >> 20u) & 15u), float((a0 >> 24u) & 15u), float((a0 >> 28u) & 15u)), sc, bi), -65504.0f, 65504.0f));
          dst[2] = half4(metal::clamp(fma(float4(float(a1 & 15u), float((a1 >> 4u) & 15u), float((a1 >> 8u) & 15u), float((a1 >> 12u) & 15u)), sc, bi), -65504.0f, 65504.0f));
          dst[3] = half4(metal::clamp(fma(float4(float((a1 >> 16u) & 15u), float((a1 >> 20u) & 15u), float((a1 >> 24u) & 15u), float((a1 >> 28u) & 15u)), sc, bi), -65504.0f, 65504.0f));
        }
      } else {
        dst[0] = half4(0.0h); dst[1] = half4(0.0h);
        dst[2] = half4(0.0h); dst[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_half8x8 ma[SG_M_TILES], mb[SG_N_TILES];
      for (uint i = 0u; i < SG_M_TILES; ++i)
        simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8u][kk], BK + 8u);
      for (uint j = 0u; j < SG_N_TILES; ++j)
        simdgroup_load(mb[j], &smem.ab.Bs[sg_n + j * 8u][kk], BK + 8u, ulong2(0), true);
      for (uint i = 0u; i < SG_M_TILES; ++i)
        for (uint j = 0u; j < SG_N_TILES; ++j)
          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < SG_M_TILES; ++i)
    for (uint j = 0u; j < SG_N_TILES; ++j)
      simdgroup_store(acc[i][j], &smem.Cs[sg_m + i * 8u][sg_n + j * 8u], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < BM * BN; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gm = m0 + r;
    const uint gn = n0 + c;
    if (gm < p.T && gn < p.N) {
      m5_aff_store(y_raw, gm, gn, smem.Cs[r][c], p);
    }
  }
}

// ============================================================================
// T >= 16 High-Throughput `simdgroup_matrix` Tiled GEMM (`BM=64, BN=64, BK=32`)
// 4x4 accs/SG, L2 SW=4 band swizzle, 10.0 KB SRAM (< 16 KB -> 2 TGs/core on Apple7!).
// Grid: {ceil(N/64), ceil(T/64), 1}, TG: {128, 1, 1}.
// ============================================================================
template <uint BITS>
inline void m5_aff_gemm_m64_impl(
    const device ushort* x,
    const device uint8_t* w,
    const device ushort* scales,
    const device ushort* biases,
    device uint8_t* y_raw,
    constant M5LinearParams& p,
    uint2 tgp, uint tid, uint sg,
    threadgroup half* As,
    threadgroup half* Bs) {
  constexpr uint BM = 64u, BN = 64u, BK = 32u, STRIDE = 40u, SW = 4u;
  const uint grid_n = (p.N + 63u) >> 6u;
  const uint grid_m = (p.T + 63u) >> 6u;
  const uint lin = tgp.y * grid_n + tgp.x;
  const uint grp = lin / (SW * grid_n);
  const uint rem = lin - grp * (SW * grid_n);
  const uint sw_m = metal::min(SW, grid_m - grp * SW);
  const uint m0 = (grp * SW + (rem % sw_m)) * BM;
  const uint n0 = (rem / sw_m) * BN;
  if (n0 >= p.N || m0 >= p.T) return;
  const bool w_f16 = ((p.scale_is_f32 & 2u) != 0u);
  const size_t n_groups = size_t(p.K >> 6u);
  const size_t row_bytes = size_t(p.K) * size_t(BITS) / 8u;

  const uint sg_m = (sg >> 1u) * 32u;
  const uint sg_n = (sg & 1u) * 32u;
  const uint lane = tid & 31u;
  const uint r0 = tid >> 3u;
  const uint c4 = (tid & 7u) << 2u;
  const uint wr = tid >> 1u;
  const uint wc16 = (tid & 1u) << 4u;
  const uint gn_w = n0 + wr;
  const bool w_ok = (gn_w < p.N);
  const device uint8_t* w_row = w + size_t(w_ok ? gn_w : 0u) * row_bytes;
  const device ushort* s_row = scales + size_t(w_ok ? gn_w : 0u) * n_groups;
  const device ushort* b_row = biases + size_t(w_ok ? gn_w : 0u) * n_groups;
  threadgroup half4* w_dst = reinterpret_cast<threadgroup half4*>(Bs + wr * STRIDE + wc16);

  simdgroup_float8x8 acc[4][4];
#pragma unroll
  for (uint i = 0u; i < 4u; ++i)
#pragma unroll
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint kb = 0u; kb < p.K; kb += BK) {
    const uint gk = kb + c4;
    const bool k_ok = ((gk + 3u) < p.K);
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint r = s * 16u + r0;
      const uint gm = m0 + r;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(As + r * STRIDE + c4);
      if (gm < p.T && k_ok) {
        const float4 xf = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + size_t(gm) * size_t(p.K) + size_t(gk)));
        *dst = half4(metal::clamp(xf, -65504.0f, 65504.0f));
      } else {
        *dst = half4(0.0h);
      }
    }
    if (w_ok) {
      const uint g = kb >> 6u;
      const uint gk_w = kb + wc16;
      const float sc = m5_aff_ld16(s_row[g], w_f16);
      const float bi = m5_aff_ld16(b_row[g], w_f16);
      if (BITS == 8u) {
        const uint4 wv = m5_ld_uint4_safe(w_row + size_t(gk_w));
        w_dst[0] = half4(metal::clamp(fma(float4(as_type<uchar4>(wv.x)), sc, bi), -65504.0f, 65504.0f));
        w_dst[1] = half4(metal::clamp(fma(float4(as_type<uchar4>(wv.y)), sc, bi), -65504.0f, 65504.0f));
        w_dst[2] = half4(metal::clamp(fma(float4(as_type<uchar4>(wv.z)), sc, bi), -65504.0f, 65504.0f));
        w_dst[3] = half4(metal::clamp(fma(float4(as_type<uchar4>(wv.w)), sc, bi), -65504.0f, 65504.0f));
      } else {
        const uint2 wv = m5_ld_uint2_safe(w_row + size_t(gk_w >> 1u));
        const uint a0 = wv.x, a1 = wv.y;
        w_dst[0] = half4(metal::clamp(fma(float4(float(a0 & 15u), float((a0 >> 4u) & 15u), float((a0 >> 8u) & 15u), float((a0 >> 12u) & 15u)), sc, bi), -65504.0f, 65504.0f));
        w_dst[1] = half4(metal::clamp(fma(float4(float((a0 >> 16u) & 15u), float((a0 >> 20u) & 15u), float((a0 >> 24u) & 15u), float((a0 >> 28u) & 15u)), sc, bi), -65504.0f, 65504.0f));
        w_dst[2] = half4(metal::clamp(fma(float4(float(a1 & 15u), float((a1 >> 4u) & 15u), float((a1 >> 8u) & 15u), float((a1 >> 12u) & 15u)), sc, bi), -65504.0f, 65504.0f));
        w_dst[3] = half4(metal::clamp(fma(float4(float((a1 >> 16u) & 15u), float((a1 >> 20u) & 15u), float((a1 >> 24u) & 15u), float((a1 >> 28u) & 15u)), sc, bi), -65504.0f, 65504.0f));
      }
    } else {
      w_dst[0] = half4(0.0h); w_dst[1] = half4(0.0h);
      w_dst[2] = half4(0.0h); w_dst[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup half* xs_sg = As + sg_m * STRIDE;
    const threadgroup half* ws_sg = Bs + sg_n * STRIDE;
#pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_half8x8 ma[4], mb[4];
#pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        simdgroup_load(ma[i], xs_sg + (i * 8u) * STRIDE + kk, STRIDE);
        simdgroup_load(mb[i], ws_sg + (i * 8u) * STRIDE + kk, STRIDE, ulong2(0), true);
      }
#pragma unroll
      for (uint i = 0u; i < 4u; ++i)
#pragma unroll
        for (uint j = 0u; j < 4u; ++j)
          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(As) + sg * 256u;
  const uint m_sg = m0 + sg_m;
  const uint n_sg = n0 + sg_n;
  for (uint im = 0u; im < 4u; ++im) {
    const uint m_row_base = m_sg + im * 8u;
    const bool sg_ok = (m_row_base < p.T);
    if (sg_ok) {
      simdgroup_store(acc[im][0], out_s + 0u,   8u);
      simdgroup_store(acc[im][1], out_s + 64u,  8u);
      simdgroup_store(acc[im][2], out_s + 128u, 8u);
      simdgroup_store(acc[im][3], out_s + 192u, 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_ok) {
      const uint m_cnt = metal::min(8u, p.T - m_row_base);
      for (uint e = lane; e < 64u; e += 32u) {
        const uint r = e >> 3u, c = e & 7u;
        if (r < m_cnt) {
#pragma unroll
          for (uint j = 0u; j < 4u; ++j) {
            const uint gn = n_sg + j * 8u + c;
            if (gn < p.N) m5_aff_store(y_raw, m_row_base + r, gn, out_s[j * 64u + e], p);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// Fused Dual-Row Affine Q8 / Q4 `lm_head` + Stage-1 Argmax (`T = 1..4`)
// 2 rows/SG -> 2x fewer `x` reads + FP16-trick Q4 nibble unpack (`0x64006400u - 1024.0h`)!
// Grid: {256, 1, 1}, TG: {128, 1, 1}.
// ============================================================================
inline float4 m5_aff_q4_u16_f4(uint packed16, float sc, float bi) {
  const uint p0 = ((packed16 & 0x000Fu) | ((packed16 & 0x00F0u) << 12u)) | 0x64006400u;
  const uint p1 = (((packed16 >> 8u) & 0x000Fu) | ((packed16 & 0xF000u) << 4u)) | 0x64006400u;
  const half2 h0 = as_type<half2>(p0) - half2(1024.0h);
  const half2 h1 = as_type<half2>(p1) - half2(1024.0h);
  return fma(float4(h0.x, h0.y, h1.x, h1.y), sc, bi);
}

template <uint BITS>
inline void m5_aff_lm_head_argmax_impl(
    const device ushort* x,
    const device uint8_t* w,
    const device ushort* scales,
    const device ushort* biases,
    device float* block_vals,
    device uint* block_idxs,
    constant M5LmHeadArgmaxParams& p,
    uint tgp, uint sg, uint lane,
    bool w_f16,
    threadgroup float (*sv)[4],
    threadgroup uint (*si)[4]) {
  const uint rows_per_tg = (p.V + p.n_blocks - 1u) / p.n_blocks;
  const uint r_begin = tgp * rows_per_tg;
  const uint r_end = metal::min(p.V, r_begin + rows_per_tg);
  const size_t n_groups = size_t(p.K >> 6u);
  const size_t row_bytes = size_t(p.K) * size_t(BITS) / 8u;

  float bv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
  uint bi[4] = {0u, 0u, 0u, 0u};

  for (uint r0 = r_begin + sg * 2u; r0 < r_end; r0 += 8u) {
    const uint r1 = r0 + 1u;
    const bool ok1 = (r1 < r_end);
    const uint sr1 = ok1 ? r1 : r0;
    const device uint8_t* wa = w + size_t(r0) * row_bytes;
    const device uint8_t* wb = w + size_t(sr1) * row_bytes;
    const device ushort* sa = scales + size_t(r0) * n_groups;
    const device ushort* ba = biases + size_t(r0) * n_groups;
    const device ushort* sb = scales + size_t(sr1) * n_groups;
    const device ushort* bb = biases + size_t(sr1) * n_groups;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint kb = 0u; kb < p.K; kb += 512u) {
      const uint k0 = kb + lane * 16u;
      if (k0 < p.K) {
        const uint g = k0 >> 6u;
        const float sc0 = m5_aff_ld16(sa[g], w_f16), bi0 = m5_aff_ld16(ba[g], w_f16);
        const float sc1 = m5_aff_ld16(sb[g], w_f16), bi1 = m5_aff_ld16(bb[g], w_f16);
        // Stream 1 `float4` weight pair at a time across `t=0..p.T-1` (-24 live float regs on M1/M2!).
        if (BITS == 8u) {
          const uint4 wva = m5_ld_uint4_safe(wa + k0);
          const uint4 wvb = m5_ld_uint4_safe(wb + k0);
          const uint a4[4] = {wva.x, wva.y, wva.z, wva.w};
          const uint b4[4] = {wvb.x, wvb.y, wvb.z, wvb.w};
#pragma unroll
          for (uint q = 0u; q < 4u; ++q) {
            const float4 waq = fma(float4(as_type<uchar4>(a4[q])), sc0, bi0);
            const float4 wbq = fma(float4(as_type<uchar4>(b4[q])), sc1, bi1);
            for (uint t = 0u; t < p.T; ++t) {
              const device ushort4* xp = reinterpret_cast<const device ushort4*>(x + size_t(t) * size_t(p.K) + size_t(k0));
              const float4 xq = m5_bf16x4_ld(xp[q]);
              acc0[t] += metal::dot(waq, xq);
              acc1[t] += metal::dot(wbq, xq);
            }
          }
        } else {
          const uint2 wva = m5_ld_uint2_safe(wa + (k0 >> 1u));
          const uint2 wvb = m5_ld_uint2_safe(wb + (k0 >> 1u));
          const uint a4[4] = {wva.x & 0xFFFFu, wva.x >> 16u, wva.y & 0xFFFFu, wva.y >> 16u};
          const uint b4[4] = {wvb.x & 0xFFFFu, wvb.x >> 16u, wvb.y & 0xFFFFu, wvb.y >> 16u};
#pragma unroll
          for (uint q = 0u; q < 4u; ++q) {
            const float4 waq = m5_aff_q4_u16_f4(a4[q], sc0, bi0);
            const float4 wbq = m5_aff_q4_u16_f4(b4[q], sc1, bi1);
            for (uint t = 0u; t < p.T; ++t) {
              const device ushort4* xp = reinterpret_cast<const device ushort4*>(x + size_t(t) * size_t(p.K) + size_t(k0));
              const float4 xq = m5_bf16x4_ld(xp[q]);
              acc0[t] += metal::dot(waq, xq);
              acc1[t] += metal::dot(wbq, xq);
            }
          }
        }
      }
    }
    for (uint t = 0u; t < p.T; ++t) {
      const float s0 = simd_sum(acc0[t]);
      const float s1 = simd_sum(acc1[t]);
      if (s0 > bv[t] || (s0 == bv[t] && r0 < bi[t])) { bv[t] = s0; bi[t] = r0; }
      if (ok1 && (s1 > bv[t] || (s1 == bv[t] && r1 < bi[t]))) { bv[t] = s1; bi[t] = r1; }
    }
  }
  if (lane == 0u) {
    for (uint t = 0u; t < p.T; ++t) { sv[t][sg] = bv[t]; si[t][sg] = bi[t]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < p.T) {
    const uint t = lane;
    float fv = sv[t][0]; uint fi = si[t][0];
    for (uint k = 1u; k < 4u; ++k) {
      if (sv[t][k] > fv || (sv[t][k] == fv && si[t][k] < fi)) { fv = sv[t][k]; fi = si[t][k]; }
    }
    block_vals[size_t(t) * size_t(p.n_blocks) + size_t(tgp)] = fv;
    block_idxs[size_t(t) * size_t(p.n_blocks) + size_t(tgp)] = fi;
  }
}

kernel void oxil_m5_q8_gemv(
    const device ushort* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  m5_aff_gemv_impl<8u>(x, w, scales, biases, y_raw, p, tgp, sg, lane);
}

kernel void oxil_m5_q8_gemv_t4(
    const device ushort* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort Xs[4][512];
  m5_aff_gemv_t4_impl<8u>(x, w, scales, biases, y_raw, p, tgp, tid, sg, lane, Xs);
}

kernel void oxil_m5_q8_gemm_m8(
    const device ushort* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup M5AffMmaSmem<8u> smem;
  m5_aff_gemm_mma_impl<8u, 8u>(x, w, scales, biases, y_raw, p, tgp, tid, sg, smem);
}

kernel void oxil_m5_q8_gemm_mma(
    const device ushort* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half As[64 * 40];
  alignas(16) threadgroup half Bs[64 * 40];
  m5_aff_gemm_m64_impl<8u>(x, w, scales, biases, y_raw, p, tgp, tid, sg, As, Bs);
}

kernel void oxil_m5_q4_gemv(
    const device ushort* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  m5_aff_gemv_impl<4u>(x, w, scales, biases, y_raw, p, tgp, sg, lane);
}

kernel void oxil_m5_q4_gemv_t4(
    const device ushort* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort Xs[4][512];
  m5_aff_gemv_t4_impl<4u>(x, w, scales, biases, y_raw, p, tgp, tid, sg, lane, Xs);
}

kernel void oxil_m5_q4_gemm_m8(
    const device ushort* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup M5AffMmaSmem<8u> smem;
  m5_aff_gemm_mma_impl<4u, 8u>(x, w, scales, biases, y_raw, p, tgp, tid, sg, smem);
}

kernel void oxil_m5_q4_gemm_mma(
    const device ushort* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup half As[64 * 40];
  alignas(16) threadgroup half Bs[64 * 40];
  m5_aff_gemm_m64_impl<4u>(x, w, scales, biases, y_raw, p, tgp, tid, sg, As, Bs);
}

kernel void oxil_m5_q8_lm_head_argmax(
    const device ushort* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device float* block_vals [[buffer(4)]], device uint* block_idxs [[buffer(5)]],
    constant M5LmHeadArgmaxParams& p [[buffer(6)]],
    constant uint& w_f16 [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sv[4][4];
  threadgroup uint si[4][4];
  m5_aff_lm_head_argmax_impl<8u>(x, w, scales, biases, block_vals, block_idxs, p, tgp, sg, lane, w_f16 != 0u, sv, si);
}

kernel void oxil_m5_q4_lm_head_argmax(
    const device ushort* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]],
    device float* block_vals [[buffer(4)]], device uint* block_idxs [[buffer(5)]],
    constant M5LmHeadArgmaxParams& p [[buffer(6)]],
    constant uint& w_f16 [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sv[4][4];
  threadgroup uint si[4][4];
  m5_aff_lm_head_argmax_impl<4u>(x, w, scales, biases, block_vals, block_idxs, p, tgp, sg, lane, w_f16 != 0u, sv, si);
}
)";
  return src;
}

}  // namespace oxil::metal
