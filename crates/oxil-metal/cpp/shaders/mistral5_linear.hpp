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
  const device ushort4* wa = reinterpret_cast<const device ushort4*>(w + size_t(r0) * size_t(p.K));
  const device ushort4* wb = reinterpret_cast<const device ushort4*>(w + size_t(ok1 ? r1 : r0) * size_t(p.K));
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint i = lane; i < k_vec; i += 32u) {
    const ushort4 a0 = x0[i];
    const float4 xf = float4(m5_bf16_ld(a0.x), m5_bf16_ld(a0.y), m5_bf16_ld(a0.z), m5_bf16_ld(a0.w));
    const ushort4 wva = wa[i];
    const ushort4 wvb = wb[i];
    acc0 += metal::dot(xf, float4(m5_bf16_ld(wva.x), m5_bf16_ld(wva.y), m5_bf16_ld(wva.z), m5_bf16_ld(wva.w)));
    acc1 += metal::dot(xf, float4(m5_bf16_ld(wvb.x), m5_bf16_ld(wvb.y), m5_bf16_ld(wvb.z), m5_bf16_ld(wvb.w)));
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
      const device ushort4* wa = reinterpret_cast<const device ushort4*>(wra + k0);
      const device ushort4* wb = reinterpret_cast<const device ushort4*>(wrb + k0);
      const threadgroup ushort4* x0 = reinterpret_cast<const threadgroup ushort4*>(&Xs[0][0]);
      const threadgroup ushort4* x1 = reinterpret_cast<const threadgroup ushort4*>(&Xs[1][0]);
      const threadgroup ushort4* x2 = reinterpret_cast<const threadgroup ushort4*>(&Xs[2][0]);
      const threadgroup ushort4* x3 = reinterpret_cast<const threadgroup ushort4*>(&Xs[3][0]);
      if (p.T == 4u) {
        for (uint i = lane; i < chunk_v4; i += 32u) {
          const ushort4 wva = wa[i], wvb = wb[i];
          const float4 wfa = float4(m5_bf16_ld(wva.x), m5_bf16_ld(wva.y), m5_bf16_ld(wva.z), m5_bf16_ld(wva.w));
          const float4 wfb = float4(m5_bf16_ld(wvb.x), m5_bf16_ld(wvb.y), m5_bf16_ld(wvb.z), m5_bf16_ld(wvb.w));
          ushort4 v = x0[i];
          float4 xf = float4(m5_bf16_ld(v.x), m5_bf16_ld(v.y), m5_bf16_ld(v.z), m5_bf16_ld(v.w));
          a0 += metal::dot(wfa, xf); b0 += metal::dot(wfb, xf);
          v = x1[i];
          xf = float4(m5_bf16_ld(v.x), m5_bf16_ld(v.y), m5_bf16_ld(v.z), m5_bf16_ld(v.w));
          a1 += metal::dot(wfa, xf); b1 += metal::dot(wfb, xf);
          v = x2[i];
          xf = float4(m5_bf16_ld(v.x), m5_bf16_ld(v.y), m5_bf16_ld(v.z), m5_bf16_ld(v.w));
          a2 += metal::dot(wfa, xf); b2 += metal::dot(wfb, xf);
          v = x3[i];
          xf = float4(m5_bf16_ld(v.x), m5_bf16_ld(v.y), m5_bf16_ld(v.z), m5_bf16_ld(v.w));
          a3 += metal::dot(wfa, xf); b3 += metal::dot(wfb, xf);
        }
      } else if (p.T == 3u) {
        for (uint i = lane; i < chunk_v4; i += 32u) {
          const ushort4 wva = wa[i], wvb = wb[i];
          const float4 wfa = float4(m5_bf16_ld(wva.x), m5_bf16_ld(wva.y), m5_bf16_ld(wva.z), m5_bf16_ld(wva.w));
          const float4 wfb = float4(m5_bf16_ld(wvb.x), m5_bf16_ld(wvb.y), m5_bf16_ld(wvb.z), m5_bf16_ld(wvb.w));
          ushort4 v = x0[i];
          float4 xf = float4(m5_bf16_ld(v.x), m5_bf16_ld(v.y), m5_bf16_ld(v.z), m5_bf16_ld(v.w));
          a0 += metal::dot(wfa, xf); b0 += metal::dot(wfb, xf);
          v = x1[i];
          xf = float4(m5_bf16_ld(v.x), m5_bf16_ld(v.y), m5_bf16_ld(v.z), m5_bf16_ld(v.w));
          a1 += metal::dot(wfa, xf); b1 += metal::dot(wfb, xf);
          v = x2[i];
          xf = float4(m5_bf16_ld(v.x), m5_bf16_ld(v.y), m5_bf16_ld(v.z), m5_bf16_ld(v.w));
          a2 += metal::dot(wfa, xf); b2 += metal::dot(wfb, xf);
        }
      } else {
        for (uint i = lane; i < chunk_v4; i += 32u) {
          const ushort4 wva = wa[i], wvb = wb[i];
          const float4 wfa = float4(m5_bf16_ld(wva.x), m5_bf16_ld(wva.y), m5_bf16_ld(wva.z), m5_bf16_ld(wva.w));
          const float4 wfb = float4(m5_bf16_ld(wvb.x), m5_bf16_ld(wvb.y), m5_bf16_ld(wvb.z), m5_bf16_ld(wvb.w));
          ushort4 v = x0[i];
          float4 xf = float4(m5_bf16_ld(v.x), m5_bf16_ld(v.y), m5_bf16_ld(v.z), m5_bf16_ld(v.w));
          a0 += metal::dot(wfa, xf); b0 += metal::dot(wfb, xf);
          v = x1[i];
          xf = float4(m5_bf16_ld(v.x), m5_bf16_ld(v.y), m5_bf16_ld(v.z), m5_bf16_ld(v.w));
          a1 += metal::dot(wfa, xf); b1 += metal::dot(wfb, xf);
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
  for (uint blk = blk_lane; blk < n_blocks; blk += 8u) {
    const float sc0 = m5_ue8m0(sra[blk]);
    const float sc1 = m5_ue8m0(srb[blk]);
    const uint k0 = (blk << 5u) + sub_off;
    const uint2 qa = *reinterpret_cast<const device uint2*>(wra + k0);
    const uint2 qb = *reinterpret_cast<const device uint2*>(wrb + k0);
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

template <uint TT>
inline void m5_fp8_gemv_t4_loop(
    const device ushort* x,
    const device uint8_t* wra, const device uint8_t* wrb,
    const device uint8_t* sra, const device uint8_t* srb,
    uint blk_lane, uint sub_off, uint n_blocks, size_t K,
    thread float& a0, thread float& a1, thread float& a2, thread float& a3,
    thread float& b0, thread float& b1, thread float& b2, thread float& b3) {
  for (uint blk = blk_lane; blk < n_blocks; blk += 8u) {
    const float sca = m5_ue8m0(sra[blk]);
    const float scb = m5_ue8m0(srb[blk]);
    const uint k0 = (blk << 5u) + sub_off;
    const uint2 qa = *reinterpret_cast<const device uint2*>(wra + k0);
    const uint2 qb = *reinterpret_cast<const device uint2*>(wrb + k0);
    const half4 wa0 = m5_fp8_e4m3_h4(as_type<uchar4>(qa.x));
    const half4 wa1 = m5_fp8_e4m3_h4(as_type<uchar4>(qa.y));
    const half4 wb0 = m5_fp8_e4m3_h4(as_type<uchar4>(qb.x));
    const half4 wb1 = m5_fp8_e4m3_h4(as_type<uchar4>(qb.y));
    {
      const ushort4 v0 = *reinterpret_cast<const device ushort4*>(x + k0);
      const ushort4 v1 = *reinterpret_cast<const device ushort4*>(x + k0 + 4u);
      const float4 x0 = float4(m5_bf16_ld(v0.x), m5_bf16_ld(v0.y), m5_bf16_ld(v0.z), m5_bf16_ld(v0.w));
      const float4 x1 = float4(m5_bf16_ld(v1.x), m5_bf16_ld(v1.y), m5_bf16_ld(v1.z), m5_bf16_ld(v1.w));
      a0 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a0);
      b0 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b0);
    }
    if (TT > 1u) {
      const ushort4 v0 = *reinterpret_cast<const device ushort4*>(x + K + k0);
      const ushort4 v1 = *reinterpret_cast<const device ushort4*>(x + K + k0 + 4u);
      const float4 x0 = float4(m5_bf16_ld(v0.x), m5_bf16_ld(v0.y), m5_bf16_ld(v0.z), m5_bf16_ld(v0.w));
      const float4 x1 = float4(m5_bf16_ld(v1.x), m5_bf16_ld(v1.y), m5_bf16_ld(v1.z), m5_bf16_ld(v1.w));
      a1 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a1);
      b1 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b1);
    }
    if (TT > 2u) {
      const ushort4 v0 = *reinterpret_cast<const device ushort4*>(x + 2u * K + k0);
      const ushort4 v1 = *reinterpret_cast<const device ushort4*>(x + 2u * K + k0 + 4u);
      const float4 x0 = float4(m5_bf16_ld(v0.x), m5_bf16_ld(v0.y), m5_bf16_ld(v0.z), m5_bf16_ld(v0.w));
      const float4 x1 = float4(m5_bf16_ld(v1.x), m5_bf16_ld(v1.y), m5_bf16_ld(v1.z), m5_bf16_ld(v1.w));
      a2 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a2);
      b2 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b2);
    }
    if (TT > 3u) {
      const ushort4 v0 = *reinterpret_cast<const device ushort4*>(x + 3u * K + k0);
      const ushort4 v1 = *reinterpret_cast<const device ushort4*>(x + 3u * K + k0 + 4u);
      const float4 x0 = float4(m5_bf16_ld(v0.x), m5_bf16_ld(v0.y), m5_bf16_ld(v0.z), m5_bf16_ld(v0.w));
      const float4 x1 = float4(m5_bf16_ld(v1.x), m5_bf16_ld(v1.y), m5_bf16_ld(v1.z), m5_bf16_ld(v1.w));
      a3 = fma(metal::dot(float4(wa0), x0) + metal::dot(float4(wa1), x1), sca, a3);
      b3 = fma(metal::dot(float4(wb0), x0) + metal::dot(float4(wb1), x1), scb, b3);
    }
  }
}

// Multi-token verify GEMV (`T = 2..4`) for FP8 E4M3 + UE8M0 weights [N, K]:
// 100% coalesced `uint2` weight loads + L1D-direct `x` + `half4` decoded FP8 weights (8 fewer FP32 regs).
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
  const uint blk_lane = lane >> 2u;
  const uint sub_off = (lane & 3u) << 3u;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  if (p.T == 4u)      m5_fp8_gemv_t4_loop<4u>(x, wra, wrb, sra, srb, blk_lane, sub_off, n_blocks, K, a0, a1, a2, a3, b0, b1, b2, b3);
  else if (p.T == 3u) m5_fp8_gemv_t4_loop<3u>(x, wra, wrb, sra, srb, blk_lane, sub_off, n_blocks, K, a0, a1, a2, a3, b0, b1, b2, b3);
  else                m5_fp8_gemv_t4_loop<2u>(x, wra, wrb, sra, srb, blk_lane, sub_off, n_blocks, K, a0, a1, a2, a3, b0, b1, b2, b3);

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

// High-throughput `simdgroup_matrix` tiled GEMM for prefill (`T >= 5`) — BF16 weights [N, K].
// Tile: BM=32, BN=64, BK=64 (2x fewer barriers!), `Cs` overlaid onto `As+Bs` (`13.5 KB < 16 KB` ->
// 2 TGs/core on Apple7!), 4 SGs (2x2 layout, each SG owns 2x4 8x8 FP32 tiles) + ushort4 loads.
// Grid: {ceil(N/64), ceil(T/32), 1}, TG: {128, 1, 1}.
kernel void oxil_m5_bf16_gemm_mma(
    const device ushort* x [[buffer(0)]],
    const device ushort* w [[buffer(1)]],
    device uint8_t* y_raw [[buffer(2)]],
    constant M5LinearParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 32u, BN = 64u, BK = 64u;
  const uint n0 = tgp.x * BN;
  const uint m0 = tgp.y * BM;
  if (n0 >= p.N || m0 >= p.T) return;

  union M5Bf16MmaSmem {
    struct {
      half As[BM][BK + 8u];
      half Bs[BN][BK + 8u];
    } ab;
    float Cs[BM][BN];
  };
  threadgroup M5Bf16MmaSmem smem;

  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 32u;
  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint kb = 0u; kb < p.K; kb += BK) {
    // 512 ushort4 loads for A [32, 64] -> 4 iters/thread, vectorized half4 store.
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
    // 1024 ushort4 loads for row-major B [64, 64] -> 8 iters/thread, ZERO bank conflicts!
    for (uint idx = tid; idx < (BN * (BK >> 2u)); idx += 128u) {
      const uint r = idx >> 4u;
      const uint c = (idx & 15u) << 2u;
      const uint gn = n0 + r;
      const uint gk = kb + c;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smem.ab.Bs[r][c]);
      if (gn < p.N && (gk + 3u) < p.K) {
        const ushort4 v = *reinterpret_cast<const device ushort4*>(w + size_t(gn) * size_t(p.K) + size_t(gk));
        *dst = half4(
            metal::clamp(m5_bf16_ld(v.x), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.y), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.z), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.w), -65504.0f, 65504.0f));
      } else {
        *dst = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_half8x8 ma[2], mb[4];
      for (uint i = 0u; i < 2u; ++i)
        simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8u][kk], BK + 8u);
      for (uint j = 0u; j < 4u; ++j)
        simdgroup_load(mb[j], &smem.ab.Bs[sg_n + j * 8u][kk], BK + 8u, ulong2(0), true);
      for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      simdgroup_store(acc[i][j], &smem.Cs[sg_m + i * 8u][sg_n + j * 8u], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < BM * BN; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gm = m0 + r;
    const uint gn = n0 + c;
    if (gm < p.T && gn < p.N) {
      float v = smem.Cs[r][c];
      if (p.apply_relu2 != 0u) v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
      if (p.out_f32 != 0u) {
        reinterpret_cast<device float*>(y_raw)[size_t(gm) * size_t(p.N) + size_t(gn)] = v;
      } else {
        reinterpret_cast<device ushort*>(y_raw)[size_t(gm) * size_t(p.N) + size_t(gn)] = m5_bf16_st(v);
      }
    }
  }
}

// High-throughput `simdgroup_matrix` tiled GEMM for prefill (`T >= 5`) — FP8 E4M3 + UE8M0 weights!
// Tile: BM=32, BN=64, BK=64 (2x fewer barriers!), `Cs` overlaid onto `As+Bs` (`13.8 KB < 16 KB` ->
// 2 TGs/core on Apple7!), coalesced `uint2` loads + branchless `m5_fp8_e4m3_h4`!
// Grid: {ceil(N/64), ceil(T/32), 1}, TG: {128, 1, 1}.
kernel void oxil_m5_fp8_gemm_mma(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    device uint8_t* y_raw [[buffer(3)]],
    constant M5LinearParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 32u, BN = 64u, BK = 64u;
  const uint n0 = tgp.x * BN;
  const uint m0 = tgp.y * BM;
  if (n0 >= p.N || m0 >= p.T) return;
  const uint n_blocks = p.K >> 5u;

  union M5Fp8MmaSmem {
    struct {
      half As[BM][BK + 8u];
      half Bs[BN][BK + 8u];
    } ab;
    float Cs[BM][BN];
  };
  threadgroup M5Fp8MmaSmem smem;

  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 32u;
  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint kb = 0u; kb < p.K; kb += BK) {
    // 512 ushort4 loads for A [32, 64] -> 4 iters/thread.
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
    // 512 uint2 loads (8 FP8 weights/load) for B [64, 64] -> 4 iters/thread, vectorized `m5_fp8_e4m3_h4`!
    for (uint idx = tid; idx < (BN * (BK >> 3u)); idx += 128u) {
      const uint r = idx >> 3u;
      const uint c = (idx & 7u) << 3u;
      const uint gn = n0 + r;
      const uint gk = kb + c;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smem.ab.Bs[r][c]);
      if (gn < p.N && (gk + 7u) < p.K) {
        const uint blk = gk >> 5u;
        const half sc = half(m5_ue8m0(scales[size_t(gn) * size_t(n_blocks) + size_t(blk)]));
        const uint2 q = *reinterpret_cast<const device uint2*>(w + size_t(gn) * size_t(p.K) + size_t(gk));
        dst[0] = m5_fp8_e4m3_h4(as_type<uchar4>(q.x)) * sc;
        dst[1] = m5_fp8_e4m3_h4(as_type<uchar4>(q.y)) * sc;
      } else {
        dst[0] = half4(0.0h);
        dst[1] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_half8x8 ma[2], mb[4];
      for (uint i = 0u; i < 2u; ++i)
        simdgroup_load(ma[i], &smem.ab.As[sg_m + i * 8u][kk], BK + 8u);
      for (uint j = 0u; j < 4u; ++j)
        simdgroup_load(mb[j], &smem.ab.Bs[sg_n + j * 8u][kk], BK + 8u, ulong2(0), true);
      for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      simdgroup_store(acc[i][j], &smem.Cs[sg_m + i * 8u][sg_n + j * 8u], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < BM * BN; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gm = m0 + r;
    const uint gn = n0 + c;
    if (gm < p.T && gn < p.N) {
      float v = smem.Cs[r][c];
      if (p.apply_relu2 != 0u) v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
      if (p.out_f32 != 0u) {
        reinterpret_cast<device float*>(y_raw)[size_t(gm) * size_t(p.N) + size_t(gn)] = v;
      } else {
        reinterpret_cast<device ushort*>(y_raw)[size_t(gm) * size_t(p.N) + size_t(gn)] = m5_bf16_st(v);
      }
    }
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
