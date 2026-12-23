#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// High-throughput BF16, FP8 E4M3 + UE8M0, and FP32-logit `lm_head` GEMV (dedicated T=1 Dual-Row
// and zero-spill T=2..4 multi-token) and `simdgroup_matrix` tiled GEMM (BM=32, BN=64, BK=32 for
// prefill T >= 5) kernels for Mistral 5 (`NemoChonk`).
inline std::string build_mistral5_linear_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5LinearParams {
  uint T;
  uint N;
  uint K;
  uint apply_relu2;   // 1 -> fused clamped_relu2(16.0) on BF16 output
  uint out_f32;       // 1 -> write FP32 output (router gate / lm_head)
  uint scale_is_f32;  // 1 -> FP8 scale buffer is FP32, 0 -> uint8 UE8M0
  float clamp_scale;
  float inv_clamp_scale;
};

// Decode GEMV (`T == 1`) for BF16 weights [N, K]: Dual-Row per SG (8 rows/TG, 2x X reuse).
// Grid: {ceil(N/8), 1, 1}, TG: {128, 1, 1}.
kernel void oxil_m5_bf16_gemv(
    const device ushort* x [[buffer(0)]],
    const device ushort* w [[buffer(1)]],
    device uint8_t* y_raw [[buffer(2)]],
    constant M5LinearParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tgp * 4u + sg) * 2u;
  const uint r1 = r0 + 1u;
  if (r0 >= p.N) return;
  const bool ok1 = (r1 < p.N);
  const uint k_vec = p.K >> 2u;
  const device ushort4* x0 = reinterpret_cast<const device ushort4*>(x);
  const device ushort* wa = w + size_t(r0) * size_t(p.K);
  const device ushort* wb = w + size_t(ok1 ? r1 : r0) * size_t(p.K);
  float acc0 = 0.0f, acc1 = 0.0f;
  const bool w_aligned = (((ulong(wa) | ulong(wb)) & 7ULL) == 0ULL);
  for (uint i = lane; i < k_vec; i += 32u) {
    const ushort4 a0 = x0[i];
    const float4 xf = m5_bf16x4_ld(a0);
    const ushort4 wva = w_aligned ? reinterpret_cast<const device ushort4*>(wa)[i] : m5_ld_ushort4_safe(wa + (i << 2u));
    const ushort4 wvb = w_aligned ? reinterpret_cast<const device ushort4*>(wb)[i] : m5_ld_ushort4_safe(wb + (i << 2u));
    acc0 += metal::dot(xf, m5_bf16x4_ld(wva));
    acc1 += metal::dot(xf, m5_bf16x4_ld(wvb));
  }
  acc0 = simd_sum(acc0);
  acc1 = simd_sum(acc1);
  if (lane == 0u) {
    if (p.apply_relu2 != 0u) {
      acc0 = m5_clamped_relu2(acc0, p.clamp_scale, p.inv_clamp_scale);
      acc1 = m5_clamped_relu2(acc1, p.clamp_scale, p.inv_clamp_scale);
    }
    if (p.out_f32 != 0u) {
      reinterpret_cast<device float*>(y_raw)[r0] = acc0;
      if (ok1) reinterpret_cast<device float*>(y_raw)[r1] = acc1;
    } else {
      reinterpret_cast<device ushort*>(y_raw)[r0] = m5_bf16_st(acc0);
      if (ok1) reinterpret_cast<device ushort*>(y_raw)[r1] = m5_bf16_st(acc1);
    }
  }
}

// Multi-token verify SRAM-cached Dual-Row GEMV (`T = 2..4`) for BF16 weights [N, K].
// Caches `Xs[4][1024]` (8 KB exact BF16 bits) in threadgroup SRAM -> 16x X reuse across 16 rows/TG,
// ZERO L1 thrash, ZERO Bs traffic, only ceil(K/1024) barriers, 0-ULP exact vs T=1!
// Grid: {ceil(N/16), 1, 1}, TG: {256, 1, 1} (8 SGs x 2 rows/SG).
kernel void oxil_m5_bf16_gemv_t4(
    const device ushort* x [[buffer(0)]],
    const device ushort* w [[buffer(1)]],
    device uint8_t* y_raw [[buffer(2)]],
    constant M5LinearParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort Xs[4][1024];
  const uint r0 = (tgp * 8u + sg) * 2u;
  const uint r1 = r0 + 1u;
  const bool ok0 = (r0 < p.N);
  const bool ok1 = (r1 < p.N);
  const uint sr0 = ok0 ? r0 : 0u;
  const uint sr1 = ok1 ? r1 : 0u;
  const device ushort* wra = w + size_t(sr0) * size_t(p.K);
  const device ushort* wrb = w + size_t(sr1) * size_t(p.K);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

  for (uint k0 = 0u; k0 < p.K; k0 += 1024u) {
    const uint chunk = metal::min(1024u, p.K - k0);
    const uint chunk_v4 = chunk >> 2u;
    if (tid < chunk_v4) {
      const uint c = tid << 2u;
      *reinterpret_cast<threadgroup ushort4*>(&Xs[0][c]) =
          *reinterpret_cast<const device ushort4*>(x + size_t(k0 + c));
      *reinterpret_cast<threadgroup ushort4*>(&Xs[1][c]) =
          *reinterpret_cast<const device ushort4*>(x + size_t(p.K) + size_t(k0 + c));
      if (p.T > 2u) {
        *reinterpret_cast<threadgroup ushort4*>(&Xs[2][c]) =
            *reinterpret_cast<const device ushort4*>(x + size_t(2u * p.K) + size_t(k0 + c));
      }
      if (p.T > 3u) {
        *reinterpret_cast<threadgroup ushort4*>(&Xs[3][c]) =
            *reinterpret_cast<const device ushort4*>(x + size_t(3u * p.K) + size_t(k0 + c));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ok0) {
      const device ushort* wa = wra + k0;
      const device ushort* wb = wrb + k0;
      const bool w_aligned = (((ulong(wa) | ulong(wb)) & 7ULL) == 0ULL);
      const threadgroup ushort4* x0 = reinterpret_cast<const threadgroup ushort4*>(&Xs[0][0]);
      const threadgroup ushort4* x1 = reinterpret_cast<const threadgroup ushort4*>(&Xs[1][0]);
      const threadgroup ushort4* x2 = reinterpret_cast<const threadgroup ushort4*>(&Xs[2][0]);
      const threadgroup ushort4* x3 = reinterpret_cast<const threadgroup ushort4*>(&Xs[3][0]);
      if (p.T == 4u) {
        for (uint i = lane; i < chunk_v4; i += 32u) {
          const ushort4 wva = w_aligned ? reinterpret_cast<const device ushort4*>(wa)[i] : m5_ld_ushort4_safe(wa + (i << 2u));
          const ushort4 wvb = w_aligned ? reinterpret_cast<const device ushort4*>(wb)[i] : m5_ld_ushort4_safe(wb + (i << 2u));
          const float4 wfa = m5_bf16x4_ld(wva), wfb = m5_bf16x4_ld(wvb);
          { const float4 xf = m5_bf16x4_ld(x0[i]); a0 += metal::dot(wfa, xf); b0 += metal::dot(wfb, xf); }
          { const float4 xf = m5_bf16x4_ld(x1[i]); a1 += metal::dot(wfa, xf); b1 += metal::dot(wfb, xf); }
          { const float4 xf = m5_bf16x4_ld(x2[i]); a2 += metal::dot(wfa, xf); b2 += metal::dot(wfb, xf); }
          { const float4 xf = m5_bf16x4_ld(x3[i]); a3 += metal::dot(wfa, xf); b3 += metal::dot(wfb, xf); }
        }
      } else if (p.T == 3u) {
        for (uint i = lane; i < chunk_v4; i += 32u) {
          const ushort4 wva = w_aligned ? reinterpret_cast<const device ushort4*>(wa)[i] : m5_ld_ushort4_safe(wa + (i << 2u));
          const ushort4 wvb = w_aligned ? reinterpret_cast<const device ushort4*>(wb)[i] : m5_ld_ushort4_safe(wb + (i << 2u));
          const float4 wfa = m5_bf16x4_ld(wva), wfb = m5_bf16x4_ld(wvb);
          { const float4 xf = m5_bf16x4_ld(x0[i]); a0 += metal::dot(wfa, xf); b0 += metal::dot(wfb, xf); }
          { const float4 xf = m5_bf16x4_ld(x1[i]); a1 += metal::dot(wfa, xf); b1 += metal::dot(wfb, xf); }
          { const float4 xf = m5_bf16x4_ld(x2[i]); a2 += metal::dot(wfa, xf); b2 += metal::dot(wfb, xf); }
        }
      } else {
        for (uint i = lane; i < chunk_v4; i += 32u) {
          const ushort4 wva = w_aligned ? reinterpret_cast<const device ushort4*>(wa)[i] : m5_ld_ushort4_safe(wa + (i << 2u));
          const ushort4 wvb = w_aligned ? reinterpret_cast<const device ushort4*>(wb)[i] : m5_ld_ushort4_safe(wb + (i << 2u));
          const float4 wfa = m5_bf16x4_ld(wva), wfb = m5_bf16x4_ld(wvb);
          { const float4 xf = m5_bf16x4_ld(x0[i]); a0 += metal::dot(wfa, xf); b0 += metal::dot(wfb, xf); }
          { const float4 xf = m5_bf16x4_ld(x1[i]); a1 += metal::dot(wfa, xf); b1 += metal::dot(wfb, xf); }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!ok0) return;
  a0 = simd_sum(a0); a1 = simd_sum(a1);
  b0 = simd_sum(b0); b1 = simd_sum(b1);
  if (p.T > 2u) { a2 = simd_sum(a2); b2 = simd_sum(b2); }
  if (p.T > 3u) { a3 = simd_sum(a3); b3 = simd_sum(b3); }

  if (lane == 0u) {
    if (p.apply_relu2 != 0u) {
      a0 = m5_clamped_relu2(a0, p.clamp_scale, p.inv_clamp_scale);
      a1 = m5_clamped_relu2(a1, p.clamp_scale, p.inv_clamp_scale);
      b0 = m5_clamped_relu2(b0, p.clamp_scale, p.inv_clamp_scale);
      b1 = m5_clamped_relu2(b1, p.clamp_scale, p.inv_clamp_scale);
      if (p.T > 2u) {
        a2 = m5_clamped_relu2(a2, p.clamp_scale, p.inv_clamp_scale);
        b2 = m5_clamped_relu2(b2, p.clamp_scale, p.inv_clamp_scale);
      }
      if (p.T > 3u) {
        a3 = m5_clamped_relu2(a3, p.clamp_scale, p.inv_clamp_scale);
        b3 = m5_clamped_relu2(b3, p.clamp_scale, p.inv_clamp_scale);
      }
    }
    const size_t N = size_t(p.N);
    if (p.out_f32 != 0u) {
      device float* yf = reinterpret_cast<device float*>(y_raw);
      yf[r0] = a0; yf[N + r0] = a1;
      if (p.T > 2u) yf[2u * N + r0] = a2;
      if (p.T > 3u) yf[3u * N + r0] = a3;
      if (ok1) {
        yf[r1] = b0; yf[N + r1] = b1;
        if (p.T > 2u) yf[2u * N + r1] = b2;
        if (p.T > 3u) yf[3u * N + r1] = b3;
      }
    } else {
      device ushort* yh = reinterpret_cast<device ushort*>(y_raw);
      yh[r0] = m5_bf16_st(a0); yh[N + r0] = m5_bf16_st(a1);
      if (p.T > 2u) yh[2u * N + r0] = m5_bf16_st(a2);
      if (p.T > 3u) yh[3u * N + r0] = m5_bf16_st(a3);
      if (ok1) {
        yh[r1] = m5_bf16_st(b0); yh[N + r1] = m5_bf16_st(b1);
        if (p.T > 2u) yh[2u * N + r1] = m5_bf16_st(b2);
        if (p.T > 3u) yh[3u * N + r1] = m5_bf16_st(b3);
      }
    }
  }
}

// Decode GEMV (`T == 1`) for FP8 E4M3 + UE8M0 weights [N, K]:
// 100% coalesced 4-lanes/block `uint2` loads (256 contiguous B/iter = 2 full 128B cache lines!)
// + branchless 0-ULP `m5_fp8_e4m3_h4` dual-issue FP16 vector decode. Dual-Row/SG (8 rows/TG).
// Grid: {ceil(N/8), 1, 1}, TG: {128, 1, 1}.
kernel void oxil_m5_fp8_gemv(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    device uint8_t* y_raw [[buffer(3)]],
    constant M5LinearParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tgp * 4u + sg) * 2u;
  const uint r1 = r0 + 1u;
  if (r0 >= p.N) return;
  const bool ok1 = (r1 < p.N);
  const uint sr1 = ok1 ? r1 : r0;
  const uint n_blocks = p.K >> 5u;
  const device uint8_t* wra = w + size_t(r0) * size_t(p.K);
  const device uint8_t* wrb = w + size_t(sr1) * size_t(p.K);
  const device uint8_t* sra = scales + size_t(r0) * size_t(n_blocks);
  const device uint8_t* srb = scales + size_t(sr1) * size_t(n_blocks);
  const uint blk_lane = lane >> 2u;   // 0..7 (8 consecutive 32B blocks per iteration)
  const uint sub_off = (lane & 3u) << 3u;  // 0, 8, 16, 24 bytes inside block
  float acc0 = 0.0f, acc1 = 0.0f;
  const bool w_aligned = (((ulong(wra) | ulong(wrb)) & 7ULL) == 0ULL);
  for (uint blk = blk_lane; blk < n_blocks; blk += 8u) {
    const float sc0 = m5_ue8m0(sra[blk]);
    const float sc1 = m5_ue8m0(srb[blk]);
    const uint k0 = (blk << 5u) + sub_off;
    const uint2 qa = w_aligned ? *reinterpret_cast<const device uint2*>(wra + k0) : m5_ld_uint2_safe(wra + k0);
    const uint2 qb = w_aligned ? *reinterpret_cast<const device uint2*>(wrb + k0) : m5_ld_uint2_safe(wrb + k0);
    const ushort4 xv0 = *reinterpret_cast<const device ushort4*>(x + k0);
    const ushort4 xv1 = *reinterpret_cast<const device ushort4*>(x + k0 + 4u);
    const float4 xf0 = float4(m5_bf16_ld(xv0.x), m5_bf16_ld(xv0.y), m5_bf16_ld(xv0.z), m5_bf16_ld(xv0.w));
    const float4 xf1 = float4(m5_bf16_ld(xv1.x), m5_bf16_ld(xv1.y), m5_bf16_ld(xv1.z), m5_bf16_ld(xv1.w));
    const float4 wa0 = float4(m5_fp8_e4m3_h4(as_type<uchar4>(qa.x)));
    const float4 wa1 = float4(m5_fp8_e4m3_h4(as_type<uchar4>(qa.y)));
    const float4 wb0 = float4(m5_fp8_e4m3_h4(as_type<uchar4>(qb.x)));
    const float4 wb1 = float4(m5_fp8_e4m3_h4(as_type<uchar4>(qb.y)));
    acc0 = fma(metal::dot(xf0, wa0) + metal::dot(xf1, wa1), sc0, acc0);
    acc1 = fma(metal::dot(xf0, wb0) + metal::dot(xf1, wb1), sc1, acc1);
  }
  acc0 = simd_sum(acc0);
  acc1 = simd_sum(acc1);
  if (lane == 0u) {
    if (p.apply_relu2 != 0u) {
      acc0 = m5_clamped_relu2(acc0, p.clamp_scale, p.inv_clamp_scale);
      acc1 = m5_clamped_relu2(acc1, p.clamp_scale, p.inv_clamp_scale);
    }
    if (p.out_f32 != 0u) {
      reinterpret_cast<device float*>(y_raw)[r0] = acc0;
      if (ok1) reinterpret_cast<device float*>(y_raw)[r1] = acc1;
    } else {
      reinterpret_cast<device ushort*>(y_raw)[r0] = m5_bf16_st(acc0);
      if (ok1) reinterpret_cast<device ushort*>(y_raw)[r1] = m5_bf16_st(acc1);
    }
  }
}

template <uint TT, bool ALIGNED16>
inline void m5_fp8_gemv_t4_loop(
    const device ushort* x,
    const device uint8_t* wra, const device uint8_t* wrb,
    const device uint8_t* sra, const device uint8_t* srb,
    uint blk_lane, uint sub_off, uint n_blocks, size_t K,
    thread float& a0, thread float& a1, thread float& a2, thread float& a3,
    thread float& b0, thread float& b1, thread float& b2, thread float& b3) {
  for (uint blk = blk_lane; blk < n_blocks; blk += 16u) {
    const float sca = m5_ue8m0(sra[blk]);
    const float scb = m5_ue8m0(srb[blk]);
    const uint k0 = (blk << 5u) + sub_off;
    const uint4 qa = ALIGNED16 ? *reinterpret_cast<const device uint4*>(wra + k0) : m5_ld_uint4_safe(wra + k0);
    const uint4 qb = ALIGNED16 ? *reinterpret_cast<const device uint4*>(wrb + k0) : m5_ld_uint4_safe(wrb + k0);
    {
      const half4 wa0 = m5_fp8_e4m3_h4(as_type<uchar4>(qa.x));
      const half4 wa1 = m5_fp8_e4m3_h4(as_type<uchar4>(qa.y));
      const half4 wb0 = m5_fp8_e4m3_h4(as_type<uchar4>(qb.x));
      const half4 wb1 = m5_fp8_e4m3_h4(as_type<uchar4>(qb.y));
      {
        const float4 x0 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + k0));
        const float4 x1 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + k0 + 4u));
        a0 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a0);
        b0 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b0);
      }
      if (TT > 1u) {
        const float4 x0 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + K + k0));
        const float4 x1 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + K + k0 + 4u));
        a1 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a1);
        b1 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b1);
      }
      if (TT > 2u) {
        const float4 x0 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + 2u * K + k0));
        const float4 x1 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + 2u * K + k0 + 4u));
        a2 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a2);
        b2 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b2);
      }
      if (TT > 3u) {
        const float4 x0 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + 3u * K + k0));
        const float4 x1 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + 3u * K + k0 + 4u));
        a3 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a3);
        b3 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b3);
      }
    }
    {
      const half4 wa0 = m5_fp8_e4m3_h4(as_type<uchar4>(qa.z));
      const half4 wa1 = m5_fp8_e4m3_h4(as_type<uchar4>(qa.w));
      const half4 wb0 = m5_fp8_e4m3_h4(as_type<uchar4>(qb.z));
      const half4 wb1 = m5_fp8_e4m3_h4(as_type<uchar4>(qb.w));
      {
        const float4 x0 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + k0 + 8u));
        const float4 x1 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + k0 + 12u));
        a0 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a0);
        b0 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b0);
      }
      if (TT > 1u) {
        const float4 x0 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + K + k0 + 8u));
        const float4 x1 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + K + k0 + 12u));
        a1 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a1);
        b1 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b1);
      }
      if (TT > 2u) {
        const float4 x0 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + 2u * K + k0 + 8u));
        const float4 x1 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + 2u * K + k0 + 12u));
        a2 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a2);
        b2 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b2);
      }
      if (TT > 3u) {
        const float4 x0 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + 3u * K + k0 + 8u));
        const float4 x1 = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x + 3u * K + k0 + 12u));
        a3 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a3);
        b3 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b3);
      }
    }
  }
}

// Multi-token verify GEMV (`T = 2..4`) for FP8 E4M3 + UE8M0 weights [N, K]:
// Branch-free 128-bit coalesced `uint4` loads (512B/iter, 2x fewer loop iters & scale loads!)
// + L1D-direct `x` + `half4` decoded FP8 weights (zero barriers, zero inner-loop alignment branch!).
// Grid: {ceil(N/8), 1, 1}, TG: {128, 1, 1} (4 SGs x 2 rows/SG = 8 rows/TG).
kernel void oxil_m5_fp8_gemv_t4(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    device uint8_t* y_raw [[buffer(3)]],
    constant M5LinearParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tgp * 4u + sg) * 2u;
  const uint r1 = r0 + 1u;
  if (r0 >= p.N) return;
  const bool ok1 = (r1 < p.N);
  const uint sr1 = ok1 ? r1 : r0;
  const uint n_blocks = p.K >> 5u;
  const size_t K = size_t(p.K);
  const device uint8_t* wra = w + size_t(r0) * K;
  const device uint8_t* wrb = w + size_t(sr1) * K;
  const device uint8_t* sra = scales + size_t(r0) * size_t(n_blocks);
  const device uint8_t* srb = scales + size_t(sr1) * size_t(n_blocks);
  const uint blk_lane = lane >> 1u;         // 0..15 (16 consecutive 32B blocks = 512B/iter!)
  const uint sub_off = (lane & 1u) << 4u;   // 0 or 16 bytes inside block
  const bool aligned16 = (((ulong(wra) | ulong(wrb)) & 15ULL) == 0ULL);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  if (aligned16) {
    if (p.T == 4u)      m5_fp8_gemv_t4_loop<4u, true>(x, wra, wrb, sra, srb, blk_lane, sub_off, n_blocks, K, a0, a1, a2, a3, b0, b1, b2, b3);
    else if (p.T == 3u) m5_fp8_gemv_t4_loop<3u, true>(x, wra, wrb, sra, srb, blk_lane, sub_off, n_blocks, K, a0, a1, a2, a3, b0, b1, b2, b3);
    else                m5_fp8_gemv_t4_loop<2u, true>(x, wra, wrb, sra, srb, blk_lane, sub_off, n_blocks, K, a0, a1, a2, a3, b0, b1, b2, b3);
  } else {
    if (p.T == 4u)      m5_fp8_gemv_t4_loop<4u, false>(x, wra, wrb, sra, srb, blk_lane, sub_off, n_blocks, K, a0, a1, a2, a3, b0, b1, b2, b3);
    else if (p.T == 3u) m5_fp8_gemv_t4_loop<3u, false>(x, wra, wrb, sra, srb, blk_lane, sub_off, n_blocks, K, a0, a1, a2, a3, b0, b1, b2, b3);
    else                m5_fp8_gemv_t4_loop<2u, false>(x, wra, wrb, sra, srb, blk_lane, sub_off, n_blocks, K, a0, a1, a2, a3, b0, b1, b2, b3);
  }

  a0 = simd_sum(a0); a1 = simd_sum(a1);
  b0 = simd_sum(b0); b1 = simd_sum(b1);
  if (p.T > 2u) { a2 = simd_sum(a2); b2 = simd_sum(b2); }
  if (p.T > 3u) { a3 = simd_sum(a3); b3 = simd_sum(b3); }

  if (lane == 0u) {
    if (p.apply_relu2 != 0u) {
      a0 = m5_clamped_relu2(a0, p.clamp_scale, p.inv_clamp_scale);
      a1 = m5_clamped_relu2(a1, p.clamp_scale, p.inv_clamp_scale);
      b0 = m5_clamped_relu2(b0, p.clamp_scale, p.inv_clamp_scale);
      b1 = m5_clamped_relu2(b1, p.clamp_scale, p.inv_clamp_scale);
      if (p.T > 2u) {
        a2 = m5_clamped_relu2(a2, p.clamp_scale, p.inv_clamp_scale);
        b2 = m5_clamped_relu2(b2, p.clamp_scale, p.inv_clamp_scale);
      }
      if (p.T > 3u) {
        a3 = m5_clamped_relu2(a3, p.clamp_scale, p.inv_clamp_scale);
        b3 = m5_clamped_relu2(b3, p.clamp_scale, p.inv_clamp_scale);
      }
    }
    const size_t N = size_t(p.N);
    if (p.out_f32 != 0u) {
      device float* yf = reinterpret_cast<device float*>(y_raw);
      yf[r0] = a0; yf[N + r0] = a1;
      if (p.T > 2u) yf[2u * N + r0] = a2;
      if (p.T > 3u) yf[3u * N + r0] = a3;
      if (ok1) {
        yf[r1] = b0; yf[N + r1] = b1;
        if (p.T > 2u) yf[2u * N + r1] = b2;
        if (p.T > 3u) yf[3u * N + r1] = b3;
      }
    } else {
      device ushort* yh = reinterpret_cast<device ushort*>(y_raw);
      yh[r0] = m5_bf16_st(a0); yh[N + r0] = m5_bf16_st(a1);
      if (p.T > 2u) yh[2u * N + r0] = m5_bf16_st(a2);
      if (p.T > 3u) yh[3u * N + r0] = m5_bf16_st(a3);
      if (ok1) {
        yh[r1] = m5_bf16_st(b0); yh[N + r1] = m5_bf16_st(b1);
        if (p.T > 2u) yh[2u * N + r1] = m5_bf16_st(b2);
        if (p.T > 3u) yh[3u * N + r1] = m5_bf16_st(b3);
      }
    }
  }
}

// High-throughput `simdgroup_matrix` tiled GEMM for prefill (`T >= 16`) — BF16 weights [N, K].
// Tile: BM=64, BN=64, BK=32 (4x4 accs/SG, L2 SW=4 band swizzle, 10.0 KB < 16 KB -> 2 TGs/core!).
// Grid: {ceil(N/64), ceil(T/64), 1}, TG: {128, 1, 1}.
kernel void oxil_m5_bf16_gemm_mma(
    const device ushort* x [[buffer(0)]],
    const device ushort* w [[buffer(1)]],
    device uint8_t* y_raw [[buffer(2)]],
    constant M5LinearParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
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

  alignas(16) threadgroup half As[BM * STRIDE];
  alignas(16) threadgroup half Bs[BN * STRIDE];

  const uint sg_m = (sg >> 1u) * 32u;
  const uint sg_n = (sg & 1u) * 32u;
  const uint lane = tid & 31u;
  const uint r0 = tid >> 3u;
  const uint c4 = (tid & 7u) << 2u;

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
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint r = s * 16u + r0;
      const uint gn = n0 + r;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(Bs + r * STRIDE + c4);
      if (gn < p.N && k_ok) {
        const float4 wf = m5_bf16x4_ld(m5_ld_ushort4_safe(w + size_t(gn) * size_t(p.K) + size_t(gk)));
        *dst = half4(metal::clamp(wf, -65504.0f, 65504.0f));
      } else {
        *dst = half4(0.0h);
      }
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
          const size_t row_off = size_t(m_row_base + r) * size_t(p.N);
#pragma unroll
          for (uint j = 0u; j < 4u; ++j) {
            const uint gn = n_sg + j * 8u + c;
            if (gn < p.N) {
              float v = out_s[j * 64u + e];
              if (p.apply_relu2 != 0u) v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
              if (p.out_f32 != 0u) reinterpret_cast<device float*>(y_raw)[row_off + size_t(gn)] = v;
              else reinterpret_cast<device ushort*>(y_raw)[row_off + size_t(gn)] = m5_bf16_st(v);
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// High-throughput `simdgroup_matrix` tiled GEMM for prefill (`T >= 16`) — FP8 E4M3 + UE8M0 weights!
// Tile: BM=64, BN=64, BK=32 (EXACTLY 1 UE8M0 scale block = 1 loop-free uint4 load/thread!, 4x4 MMA,
// L2 SW=4 band swizzle, 10.0 KB < 16 KB -> 2 TGs/core on Apple7!).
// Grid: {ceil(N/64), ceil(T/64), 1}, TG: {128, 1, 1}.
kernel void oxil_m5_fp8_gemm_mma(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    device uint8_t* y_raw [[buffer(3)]],
    constant M5LinearParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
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
  const uint n_blocks = p.K >> 5u;

  alignas(16) threadgroup half As[BM * STRIDE];
  alignas(16) threadgroup half Bs[BN * STRIDE];

  const uint sg_m = (sg >> 1u) * 32u;
  const uint sg_n = (sg & 1u) * 32u;
  const uint lane = tid & 31u;
  const uint r0 = tid >> 3u;
  const uint c4 = (tid & 7u) << 2u;
  const uint wr = tid >> 1u;
  const uint wc16 = (tid & 1u) << 4u;
  const uint gn_w = n0 + wr;
  const bool w_ok = (gn_w < p.N);
  const device uint8_t* w_row = w + size_t(w_ok ? gn_w : 0u) * size_t(p.K) + size_t(wc16);
  const device uint8_t* s_row = scales + size_t(w_ok ? gn_w : 0u) * size_t(n_blocks);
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
    if (w_ok && (kb + wc16 + 15u) < p.K) {
      const float sc = m5_ue8m0(s_row[kb >> 5u]);
      const uint4 q = m5_ld_uint4_safe(w_row + size_t(kb));
      w_dst[0] = half4(metal::clamp(float4(m5_fp8_e4m3_h4(as_type<uchar4>(q.x))) * sc, -65504.0f, 65504.0f));
      w_dst[1] = half4(metal::clamp(float4(m5_fp8_e4m3_h4(as_type<uchar4>(q.y))) * sc, -65504.0f, 65504.0f));
      w_dst[2] = half4(metal::clamp(float4(m5_fp8_e4m3_h4(as_type<uchar4>(q.z))) * sc, -65504.0f, 65504.0f));
      w_dst[3] = half4(metal::clamp(float4(m5_fp8_e4m3_h4(as_type<uchar4>(q.w))) * sc, -65504.0f, 65504.0f));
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
          const size_t row_off = size_t(m_row_base + r) * size_t(p.N);
#pragma unroll
          for (uint j = 0u; j < 4u; ++j) {
            const uint gn = n_sg + j * 8u + c;
            if (gn < p.N) {
              float v = out_s[j * 64u + e];
              if (p.apply_relu2 != 0u) v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
              if (p.out_f32 != 0u) reinterpret_cast<device float*>(y_raw)[row_off + size_t(gn)] = v;
              else reinterpret_cast<device ushort*>(y_raw)[row_off + size_t(gn)] = m5_bf16_st(v);
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct M5ArgmaxParams {
  uint T;
  uint V;
  uint n_blocks;
  uint pad0;
};

// Stage 1: parallel argmax over [T, V] FP32 logits -> per-block (val, idx) [T, n_blocks].
// Grid: {n_blocks, T, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_argmax_s1(
    const device float* logits [[buffer(0)]],
    device float* block_vals [[buffer(1)]],
    device uint* block_idxs [[buffer(2)]],
    constant M5ArgmaxParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tgp.x;
  const uint t = tgp.y;
  if (t >= p.T) return;
  const device float* row = logits + size_t(t) * size_t(p.V);
  const uint start = blk * 1024u + tid;
  const uint end = metal::min(p.V, (blk + 1u) * 1024u);
  float best_v = -1e38f;
  uint best_i = 0u;
  for (uint i = start; i < end; i += 256u) {
    const float v = row[i];
    if (v > best_v) { best_v = v; best_i = i; }
  }
  for (uint off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_down(best_v, off);
    const uint oi = simd_shuffle_down(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }
  threadgroup float sv[8];
  threadgroup uint si[8];
  if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float bv = sv[0]; uint bi = si[0];
    for (uint s = 1u; s < 8u; ++s) {
      if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
    }
    block_vals[size_t(t) * size_t(p.n_blocks) + size_t(blk)] = bv;
    block_idxs[size_t(t) * size_t(p.n_blocks) + size_t(blk)] = bi;
  }
}

// Stage 2: reduce [T, n_blocks] -> [T] argmax token IDs. Grid: {T, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_argmax_s2(
    const device float* block_vals [[buffer(0)]],
    const device uint* block_idxs [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    constant M5ArgmaxParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tgp;
  if (t >= p.T) return;
  const device float* bv = block_vals + size_t(t) * size_t(p.n_blocks);
  const device uint* bi = block_idxs + size_t(t) * size_t(p.n_blocks);
  float best_v = -1e38f;
  uint best_i = 0u;
  for (uint i = tid; i < p.n_blocks; i += 256u) {
    const float v = bv[i];
    const uint id = bi[i];
    if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
  }
  for (uint off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_down(best_v, off);
    const uint oi = simd_shuffle_down(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }
  threadgroup float sv[8];
  threadgroup uint si[8];
  if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fv = sv[0]; uint fi = si[0];
    for (uint s = 1u; s < 8u; ++s) {
      if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
    }
    out_ids[t] = fi;
  }
}
)";
  return src;
}

}  // namespace oxil::metal
