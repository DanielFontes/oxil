#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// Pure Direct Metal 4 kernels for Mistral 5 Shortcut Latent MoE (512 experts, top-10,
// latent_dim = 768, intermediate_dim = 4096, clamped_relu2(16.0), NORMALIZED_SIGMOID * 3.16):
//   - Native MXFP4 (FP4 E2M1 LUT + UE8M0 block=32) zero-copy via 64-bit GPU pointers!
//   - OXIL Q3-Mixed (3-bit affine group_size=64 packed + BF16 scale/bias) zero-copy via GPU pointers!
inline std::string build_mistral5_moe_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5RouterParams {
  uint T;
  uint num_experts;    // 512
  uint top_k;          // 10
  uint bias_on_score;  // 1 on Nano ("score"), 0 on Flash ("logit")
  float routed_scale;  // 3.16
  float pad0;
};

// Exact `sigmoid_bias_topk` router matching `moe.py:52-102` (512 experts, top-10, deterministic tie-break).
// Grid: {T, 1, 1}, TG: {256, 1, 1} (each thread inspects 2 experts: tid and tid + 256).
kernel void oxil_m5_moe_router(
    const device float* logits [[buffer(0)]],   // [T, 512] FP32
    const device float* bias [[buffer(1)]],     // [512] FP32 (converted from BF16/FP32 at load)
    device uint* topk_ids [[buffer(2)]],        // [T, 10]
    device float* topk_weights [[buffer(3)]],   // [T, 10]
    constant M5RouterParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tgp;
  if (t >= p.T) return;
  const device float* row = logits + size_t(t) * size_t(p.num_experts);
  threadgroup float keys[512];
  threadgroup float scores[512];
  for (uint e = tid; e < p.num_experts; e += 256u) {
    const float lg = row[e];
    const float sc = m5_sigmoid(lg);
    const float bi = bias[e];
    scores[e] = ((as_type<uint>(sc) & 0x7F800000u) != 0x7F800000u) ? sc : 0.0f;
    const float raw_k = (p.bias_on_score != 0u) ? (sc + bi) : (lg + bi);
    keys[e] = ((as_type<uint>(raw_k) & 0x7F800000u) != 0x7F800000u) ? raw_k : -1e37f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float sg_val[8];
  threadgroup uint sg_idx[8];
  threadgroup uint chosen_ids[16];
  threadgroup float chosen_sc[16];

  for (uint k = 0u; k < p.top_k; ++k) {
    float bv = -1e38f;
    uint bi = 0xFFFFFFFFu;
    for (uint e = tid; e < p.num_experts; e += 256u) {
      const float v = keys[e];
      if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
      const float ov = simd_shuffle_down(bv, off);
      const uint oi = simd_shuffle_down(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sg_val[sg] = bv; sg_idx[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float fv = sg_val[0]; uint fi = sg_idx[0];
      for (uint s = 1u; s < 8u; ++s) {
        if (sg_val[s] > fv || (sg_val[s] == fv && sg_idx[s] < fi)) {
          fv = sg_val[s]; fi = sg_idx[s];
        }
      }
      if (fi >= p.num_experts) fi = 0u;
      chosen_ids[k] = fi;
      chosen_sc[k] = scores[fi];
      keys[fi] = -3e38f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0u) {
    float sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) sum += chosen_sc[k];
    const float inv = (sum > 0.0f) ? (p.routed_scale / sum) : 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
      topk_ids[size_t(t) * size_t(p.top_k) + k] = chosen_ids[k];
      topk_weights[size_t(t) * size_t(p.top_k) + k] = chosen_sc[k] * inv;
    }
  }
}

struct M5MoeParams {
  uint T;
  uint top_k;          // 10
  uint latent_dim;     // 768
  uint inter_dim;      // 4096
  float clamp_scale;   // 16.0
  float inv_clamp;     // 1/16.0
  uint pad0;
  uint pad1;
};

// Zero-copy per-expert GPU address table (4 uint64 pointers per expert for MXFP4).
struct M5Mxfp4ExpertPtrs {
  uint64_t w1;
  uint64_t s1;
  uint64_t w2;
  uint64_t s2;
};

// Helper: dual-row MXFP4 dot product of 32 weights (16 packed bytes = 4 uchar4) sharing BF16 x32.
inline void m5_mxfp4_dot32_pair(
    const device uint8_t* wa,
    const device uint8_t* wb,
    const device ushort4* xp,
    float sca,
    float scb,
    thread float& acca,
    thread float& accb) {
  float sa = 0.0f, sb = 0.0f;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const ushort4 a0 = xp[j * 2u];
    const ushort4 a1 = xp[j * 2u + 1u];
    const float4 x0 = float4(m5_bf16_ld(a0.x), m5_bf16_ld(a0.y), m5_bf16_ld(a0.z), m5_bf16_ld(a0.w));
    const float4 x1 = float4(m5_bf16_ld(a1.x), m5_bf16_ld(a1.y), m5_bf16_ld(a1.z), m5_bf16_ld(a1.w));
    const uchar4 qa = m5_ld_uchar4_safe(wa + j * 4u);
    const float4 wa0 = float4(kM5Fp4Lut[qa.x & 15u], kM5Fp4Lut[qa.x >> 4u],
                              kM5Fp4Lut[qa.y & 15u], kM5Fp4Lut[qa.y >> 4u]);
    const float4 wa1 = float4(kM5Fp4Lut[qa.z & 15u], kM5Fp4Lut[qa.z >> 4u],
                              kM5Fp4Lut[qa.w & 15u], kM5Fp4Lut[qa.w >> 4u]);
    sa += metal::dot(wa0, x0) + metal::dot(wa1, x1);
    const uchar4 qb = m5_ld_uchar4_safe(wb + j * 4u);
    const float4 wb0 = float4(kM5Fp4Lut[qb.x & 15u], kM5Fp4Lut[qb.x >> 4u],
                              kM5Fp4Lut[qb.y & 15u], kM5Fp4Lut[qb.y >> 4u]);
    const float4 wb1 = float4(kM5Fp4Lut[qb.z & 15u], kM5Fp4Lut[qb.z >> 4u],
                              kM5Fp4Lut[qb.w & 15u], kM5Fp4Lut[qb.w >> 4u]);
    sb += metal::dot(wb0, x0) + metal::dot(wb1, x1);
  }
  acca = fma(sa, sca, acca);
  accb = fma(sb, scb, accb);
}

// Native MXFP4 Shortcut MoE W1 (`768 -> 4096`) + fused `clamped_relu2(16.0)`!
// Dual-Row Quarter-SIMD: 8 lanes/row x 2 rows/quarter = 8 rows/SG = 32 rows/TG!
// Grid: {ceil(inter_dim / 32), top_k, T} = {128, 10, T}, TG: {128, 1, 1}.
// 100% SIMD lane occupancy (32/32 active), 2x X reuse, 8x fewer TGs!
kernel void oxil_m5_moe_w1_mxfp4(
    const device ushort* latent_in [[buffer(0)]],        // [T, 768] BF16
    const device uint* topk_ids [[buffer(1)]],           // [T, 10]
    const device M5Mxfp4ExpertPtrs* eptrs [[buffer(2)]], // [512]
    device ushort* mid_out [[buffer(3)]],                // [T, 10, 4096] BF16
    constant M5MoeParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint q_id = lane >> 3u;
  const uint q_lane = lane & 7u;
  const uint r0 = tgp.x * 32u + sg * 8u + q_id * 2u;
  const uint r1 = r0 + 1u;
  const uint slot = tgp.y;
  const uint t = tgp.z;
  if (r0 >= p.inter_dim || slot >= p.top_k || t >= p.T) return;
  const bool ok1 = (r1 < p.inter_dim);
  const uint sr1 = ok1 ? r1 : r0;

  const uint eid = topk_ids[size_t(t) * size_t(p.top_k) + slot];
  const M5Mxfp4ExpertPtrs ep = eptrs[eid];
  const device uint8_t* w1 = reinterpret_cast<const device uint8_t*>(ep.w1);
  const device uint8_t* s1 = reinterpret_cast<const device uint8_t*>(ep.s1);
  const uint n_blocks = p.latent_dim >> 5u;  // 24
  const size_t row_w_b = size_t(p.latent_dim >> 1u);
  const device ushort* x = latent_in + size_t(t) * size_t(p.latent_dim);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint blk_base = 0u; blk_base < n_blocks; blk_base += 8u) {
    const uint blk = blk_base + q_lane;
    if (blk < n_blocks) {
      const float sc0 = m5_ue8m0(s1[size_t(r0) * size_t(n_blocks) + size_t(blk)]);
      const float sc1 = m5_ue8m0(s1[size_t(sr1) * size_t(n_blocks) + size_t(blk)]);
      const device uint8_t* wa = w1 + size_t(r0) * row_w_b + size_t(blk << 4u);
      const device uint8_t* wb = w1 + size_t(sr1) * row_w_b + size_t(blk << 4u);
      const device ushort4* xp = reinterpret_cast<const device ushort4*>(x + (blk << 5u));
      m5_mxfp4_dot32_pair(wa, wb, xp, sc0, sc1, acc0, acc1);
    }
  }
  acc0 += simd_shuffle_down(acc0, 4u); acc1 += simd_shuffle_down(acc1, 4u);
  acc0 += simd_shuffle_down(acc0, 2u); acc1 += simd_shuffle_down(acc1, 2u);
  acc0 += simd_shuffle_down(acc0, 1u); acc1 += simd_shuffle_down(acc1, 1u);
  if (q_lane == 0u) {
    const size_t base = (size_t(t) * size_t(p.top_k) + slot) * size_t(p.inter_dim);
    mid_out[base + size_t(r0)] = m5_bf16_st(m5_clamped_relu2(acc0, p.clamp_scale, p.inv_clamp));
    if (ok1) {
      mid_out[base + size_t(r1)] = m5_bf16_st(m5_clamped_relu2(acc1, p.clamp_scale, p.inv_clamp));
    }
  }
}

// Native MXFP4 Shortcut MoE W2 (`4096 -> 768`) + fused top-10 weighted reduction!
// Dual-Row per SG (`8` rows/TG): Grid = {ceil(latent_dim / 8), T, 1} = {96, T, 1}, TG = {128, 1, 1}.
kernel void oxil_m5_moe_w2_mxfp4(
    const device ushort* mid_in [[buffer(0)]],           // [T, 10, 4096] BF16
    const device uint* topk_ids [[buffer(1)]],           // [T, 10]
    const device float* topk_weights [[buffer(2)]],      // [T, 10]
    const device M5Mxfp4ExpertPtrs* eptrs [[buffer(3)]], // [512]
    device ushort* routed_out [[buffer(4)]],             // [T, 768] BF16
    constant M5MoeParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tgp.x * 4u + sg) * 2u;
  const uint r1 = r0 + 1u;
  const uint t = tgp.y;
  if (r0 >= p.latent_dim || t >= p.T) return;
  const bool ok1 = (r1 < p.latent_dim);
  const uint sr1 = ok1 ? r1 : r0;
  const uint n_blocks = p.inter_dim >> 5u;  // 128
  const size_t row_w_b = size_t(p.inter_dim >> 1u);

  float total0 = 0.0f, total1 = 0.0f;
  for (uint slot = 0u; slot < p.top_k; ++slot) {
    const uint eid = topk_ids[size_t(t) * size_t(p.top_k) + slot];
    const float rw = topk_weights[size_t(t) * size_t(p.top_k) + slot];
    const M5Mxfp4ExpertPtrs ep = eptrs[eid];
    const device uint8_t* w2 = reinterpret_cast<const device uint8_t*>(ep.w2);
    const device uint8_t* s2 = reinterpret_cast<const device uint8_t*>(ep.s2);
    const device ushort* x = mid_in + (size_t(t) * size_t(p.top_k) + slot) * size_t(p.inter_dim);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint blk = lane; blk < n_blocks; blk += 32u) {
      const float sc0 = m5_ue8m0(s2[size_t(r0) * size_t(n_blocks) + size_t(blk)]);
      const float sc1 = m5_ue8m0(s2[size_t(sr1) * size_t(n_blocks) + size_t(blk)]);
      const device uint8_t* wa = w2 + size_t(r0) * row_w_b + size_t(blk << 4u);
      const device uint8_t* wb = w2 + size_t(sr1) * row_w_b + size_t(blk << 4u);
      const device ushort4* xp = reinterpret_cast<const device ushort4*>(x + (blk << 5u));
      m5_mxfp4_dot32_pair(wa, wb, xp, sc0, sc1, acc0, acc1);
    }
    total0 = fma(simd_sum(acc0), rw, total0);
    total1 = fma(simd_sum(acc1), rw, total1);
  }
  if (lane == 0u) {
    const size_t base = size_t(t) * size_t(p.latent_dim);
    routed_out[base + size_t(r0)] = m5_bf16_st(total0);
    if (ok1) routed_out[base + size_t(r1)] = m5_bf16_st(total1);
  }
}

// OXIL Q3-Mixed per-expert GPU address table (3-bit affine group_size=64):
//   w1_q: [4096, 288] U8 (12 groups * 24 bytes), w1_s/b: [4096, 12] BF16
//   w2_q: [768, 1536] U8 (64 groups * 24 bytes), w2_s/b: [768, 64] BF16
struct M5Q3ExpertPtrs {
  uint64_t w1_q;
  uint64_t w1_s;
  uint64_t w1_b;
  uint64_t w2_q;
  uint64_t w2_s;
  uint64_t w2_b;
};

// Pre-scaled 3-bit mask dual-row dot32 (`x / {1, 8, 64, 512}`, ZERO right-shifts per weight, 2x X reuse!).
inline void m5_q3_dot32_pair(
    const device uint* ua,
    const device uint* ub,
    const device ushort4* xp,
    float sc0, float bi0,
    float sc1, float bi1,
    thread float& acc0,
    thread float& acc1) {
  const uint a0w = ua[0], a1w = ua[1], a2w = ua[2];
  const uint b0w = ub[0], b1w = ub[1], b2w = ub[2];
  const uint wa[4] = {
      a0w,
      (a0w >> 24u) | ((a1w & 0xFFFFu) << 8u),
      (a1w >> 16u) | ((a2w & 0xFFu) << 16u),
      a2w >> 8u,
  };
  const uint wb[4] = {
      b0w,
      (b0w >> 24u) | ((b1w & 0xFFFFu) << 8u),
      (b1w >> 16u) | ((b2w & 0xFFu) << 16u),
      b2w >> 8u,
  };
  float qsum0 = 0.0f, qsum1 = 0.0f, xsum = 0.0f;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const ushort4 u0 = xp[j * 2u];
    const ushort4 u1 = xp[j * 2u + 1u];
    const float4 v0 = float4(m5_bf16_ld(u0.x), m5_bf16_ld(u0.y), m5_bf16_ld(u0.z), m5_bf16_ld(u0.w));
    const float4 v1 = float4(m5_bf16_ld(u1.x), m5_bf16_ld(u1.y), m5_bf16_ld(u1.z), m5_bf16_ld(u1.w));
    const float4 sv = v0 + v1;
    xsum += (sv.x + sv.y) + (sv.z + sv.w);
    const float x0 = v0.x, x1 = v0.y * (1.0f / 8.0f), x2 = v0.z * (1.0f / 64.0f), x3 = v0.w * (1.0f / 512.0f);
    const float x4 = v1.x, x5 = v1.y * (1.0f / 8.0f), x6 = v1.z * (1.0f / 64.0f), x7 = v1.w * (1.0f / 512.0f);
    const uint a_lo = wa[j], a_hi = a_lo >> 12u;
    const uint b_lo = wb[j], b_hi = b_lo >> 12u;
    qsum0 += fma(x0, float(a_lo & 0x007u), fma(x1, float(a_lo & 0x038u), fma(x2, float(a_lo & 0x1C0u), x3 * float(a_lo & 0xE00u))))
           + fma(x4, float(a_hi & 0x007u), fma(x5, float(a_hi & 0x038u), fma(x6, float(a_hi & 0x1C0u), x7 * float(a_hi & 0xE00u))));
    qsum1 += fma(x0, float(b_lo & 0x007u), fma(x1, float(b_lo & 0x038u), fma(x2, float(b_lo & 0x1C0u), x3 * float(b_lo & 0xE00u))))
           + fma(x4, float(b_hi & 0x007u), fma(x5, float(b_hi & 0x038u), fma(x6, float(b_hi & 0x1C0u), x7 * float(b_hi & 0xE00u))));
  }
  acc0 = fma(sc0, qsum0, fma(bi0, xsum, acc0));
  acc1 = fma(sc1, qsum1, fma(bi1, xsum, acc1));
}

// Q3-Mixed Shortcut MoE W1 (`768 -> 4096`) + fused `clamped_relu2(16.0)`.
// Dual-Row Quarter-SIMD: 8 lanes/row x 2 rows/quarter = 8 rows/SG = 32 rows/TG!
// Grid: {ceil(inter_dim / 32), top_k, T} = {128, 10, T}, TG: {128, 1, 1}.
kernel void oxil_m5_moe_w1_q3(
    const device ushort* latent_in [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device M5Q3ExpertPtrs* eptrs [[buffer(2)]],
    device ushort* mid_out [[buffer(3)]],
    constant M5MoeParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint q_id = lane >> 3u;
  const uint q_lane = lane & 7u;
  const uint r0 = tgp.x * 32u + sg * 8u + q_id * 2u;
  const uint r1 = r0 + 1u;
  const uint slot = tgp.y;
  const uint t = tgp.z;
  if (r0 >= p.inter_dim || slot >= p.top_k || t >= p.T) return;
  const bool ok1 = (r1 < p.inter_dim);
  const uint sr1 = ok1 ? r1 : r0;

  const uint eid = topk_ids[size_t(t) * size_t(p.top_k) + slot];
  const M5Q3ExpertPtrs ep = eptrs[eid];
  const device uint* wq = reinterpret_cast<const device uint*>(ep.w1_q);
  const device ushort* ws = reinterpret_cast<const device ushort*>(ep.w1_s);
  const device ushort* wb = reinterpret_cast<const device ushort*>(ep.w1_b);
  const uint n_groups = p.latent_dim >> 6u;     // 12
  const uint n_halves = p.latent_dim >> 5u;     // 24
  const device ushort* x = latent_in + size_t(t) * size_t(p.latent_dim);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint h_base = 0u; h_base < n_halves; h_base += 8u) {
    const uint h = h_base + q_lane;
    if (h < n_halves) {
      const uint grp = h >> 1u;
      const float sc0 = m5_bf16_ld(ws[size_t(r0) * size_t(n_groups) + grp]);
      const float bi0 = m5_bf16_ld(wb[size_t(r0) * size_t(n_groups) + grp]);
      const float sc1 = m5_bf16_ld(ws[size_t(sr1) * size_t(n_groups) + grp]);
      const float bi1 = m5_bf16_ld(wb[size_t(sr1) * size_t(n_groups) + grp]);
      const device uint* ua = wq + (size_t(r0) * size_t(n_halves) + size_t(h)) * 3u;
      const device uint* ub = wq + (size_t(sr1) * size_t(n_halves) + size_t(h)) * 3u;
      const device ushort4* xp = reinterpret_cast<const device ushort4*>(x + (h << 5u));
      m5_q3_dot32_pair(ua, ub, xp, sc0, bi0, sc1, bi1, acc0, acc1);
    }
  }
  acc0 += simd_shuffle_down(acc0, 4u); acc1 += simd_shuffle_down(acc1, 4u);
  acc0 += simd_shuffle_down(acc0, 2u); acc1 += simd_shuffle_down(acc1, 2u);
  acc0 += simd_shuffle_down(acc0, 1u); acc1 += simd_shuffle_down(acc1, 1u);
  if (q_lane == 0u) {
    const size_t base = (size_t(t) * size_t(p.top_k) + slot) * size_t(p.inter_dim);
    mid_out[base + size_t(r0)] = m5_bf16_st(m5_clamped_relu2(acc0, p.clamp_scale, p.inv_clamp));
    if (ok1) {
      mid_out[base + size_t(r1)] = m5_bf16_st(m5_clamped_relu2(acc1, p.clamp_scale, p.inv_clamp));
    }
  }
}

// Q3-Mixed Shortcut MoE W2 (`4096 -> 768`) + fused top-10 weighted reduction.
// Dual-Row per SG (`8` rows/TG): Grid = {ceil(latent_dim / 8), T, 1} = {96, T, 1}, TG = {128, 1, 1}.
kernel void oxil_m5_moe_w2_q3(
    const device ushort* mid_in [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device M5Q3ExpertPtrs* eptrs [[buffer(3)]],
    device ushort* routed_out [[buffer(4)]],
    constant M5MoeParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tgp.x * 4u + sg) * 2u;
  const uint r1 = r0 + 1u;
  const uint t = tgp.y;
  if (r0 >= p.latent_dim || t >= p.T) return;
  const bool ok1 = (r1 < p.latent_dim);
  const uint sr1 = ok1 ? r1 : r0;
  const uint n_groups = p.inter_dim >> 6u;   // 64
  const uint n_halves = p.inter_dim >> 5u;   // 128

  float total0 = 0.0f, total1 = 0.0f;
  for (uint slot = 0u; slot < p.top_k; ++slot) {
    const uint eid = topk_ids[size_t(t) * size_t(p.top_k) + slot];
    const float rw = topk_weights[size_t(t) * size_t(p.top_k) + slot];
    const M5Q3ExpertPtrs ep = eptrs[eid];
    const device uint* wq = reinterpret_cast<const device uint*>(ep.w2_q);
    const device ushort* ws = reinterpret_cast<const device ushort*>(ep.w2_s);
    const device ushort* wb = reinterpret_cast<const device ushort*>(ep.w2_b);
    const device ushort* x = mid_in + (size_t(t) * size_t(p.top_k) + slot) * size_t(p.inter_dim);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint h = lane; h < n_halves; h += 32u) {
      const uint grp = h >> 1u;
      const float sc0 = m5_bf16_ld(ws[size_t(r0) * size_t(n_groups) + grp]);
      const float bi0 = m5_bf16_ld(wb[size_t(r0) * size_t(n_groups) + grp]);
      const float sc1 = m5_bf16_ld(ws[size_t(sr1) * size_t(n_groups) + grp]);
      const float bi1 = m5_bf16_ld(wb[size_t(sr1) * size_t(n_groups) + grp]);
      const device uint* ua = wq + (size_t(r0) * size_t(n_halves) + size_t(h)) * 3u;
      const device uint* ub = wq + (size_t(sr1) * size_t(n_halves) + size_t(h)) * 3u;
      const device ushort4* xp = reinterpret_cast<const device ushort4*>(x + (h << 5u));
      m5_q3_dot32_pair(ua, ub, xp, sc0, bi0, sc1, bi1, acc0, acc1);
    }
    total0 = fma(simd_sum(acc0), rw, total0);
    total1 = fma(simd_sum(acc1), rw, total1);
  }
  if (lane == 0u) {
    const size_t base = size_t(t) * size_t(p.latent_dim);
    routed_out[base + size_t(r0)] = m5_bf16_st(total0);
    if (ok1) routed_out[base + size_t(r1)] = m5_bf16_st(total1);
  }
}

// Slot-parallel MXFP4 Shortcut MoE W2 (`4096 -> 768`) writing weighted `slot_out[T, top_k, 768]`:
// Grid: {ceil(latent_dim / 8), top_k, T} = {96, 10, 1} = 960 TGs (10x higher occupancy vs 96 TGs!),
// TG: {128, 1, 1}. Feeds `oxil_m5_moe_w2_reduce_rmsnorm` for 0-ULP parity with `T = 2..4` dedup!
kernel void oxil_m5_moe_w2_mxfp4_par(
    const device ushort* mid_in [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device M5Mxfp4ExpertPtrs* eptrs [[buffer(3)]],
    device ushort* slot_out [[buffer(4)]],
    constant M5MoeParams& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tgp.x * 4u + sg) * 2u;
  const uint r1 = r0 + 1u;
  const uint slot = tgp.y;
  const uint t = tgp.z;
  if (r0 >= p.latent_dim || slot >= p.top_k || t >= p.T) return;
  const bool ok1 = (r1 < p.latent_dim);
  const uint sr1 = ok1 ? r1 : r0;
  const uint sl = t * p.top_k + slot;
  const uint eid = topk_ids[sl];
  const float rw = topk_weights[sl];
  const M5Mxfp4ExpertPtrs ep = eptrs[eid];
  const device uint8_t* w2 = reinterpret_cast<const device uint8_t*>(ep.w2);
  const device uint8_t* s2 = reinterpret_cast<const device uint8_t*>(ep.s2);
  const uint n_blocks = p.inter_dim >> 5u;
  const size_t row_w_b = size_t(p.inter_dim >> 1u);
  const device ushort* x = mid_in + size_t(sl) * size_t(p.inter_dim);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint blk = lane; blk < n_blocks; blk += 32u) {
    const float sc0 = m5_ue8m0(s2[size_t(r0) * size_t(n_blocks) + size_t(blk)]);
    const float sc1 = m5_ue8m0(s2[size_t(sr1) * size_t(n_blocks) + size_t(blk)]);
    const device uint8_t* wa = w2 + size_t(r0) * row_w_b + size_t(blk << 4u);
    const device uint8_t* wb = w2 + size_t(sr1) * row_w_b + size_t(blk << 4u);
    const device ushort4* xp = reinterpret_cast<const device ushort4*>(x + (blk << 5u));
    m5_mxfp4_dot32_pair(wa, wb, xp, sc0, sc1, acc0, acc1);
  }
  const float s0v = simd_sum(acc0);
  const float s1v = simd_sum(acc1);
  if (lane == 0u) {
    const size_t base = size_t(sl) * size_t(p.latent_dim);
    slot_out[base + size_t(r0)] = m5_bf16_st(s0v * rw);
    if (ok1) slot_out[base + size_t(r1)] = m5_bf16_st(s1v * rw);
  }
}

// Slot-parallel Q3-Mixed Shortcut MoE W2 (`4096 -> 768`) writing weighted `slot_out[T, top_k, 768]`:
// Grid: {ceil(latent_dim / 8), top_k, T} = {96, 10, 1} = 960 TGs, TG: {128, 1, 1}.
kernel void oxil_m5_moe_w2_q3_par(
    const device ushort* mid_in [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device M5Q3ExpertPtrs* eptrs [[buffer(3)]],
    device ushort* slot_out [[buffer(4)]],
    constant M5MoeParams& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tgp.x * 4u + sg) * 2u;
  const uint r1 = r0 + 1u;
  const uint slot = tgp.y;
  const uint t = tgp.z;
  if (r0 >= p.latent_dim || slot >= p.top_k || t >= p.T) return;
  const bool ok1 = (r1 < p.latent_dim);
  const uint sr1 = ok1 ? r1 : r0;
  const uint sl = t * p.top_k + slot;
  const uint eid = topk_ids[sl];
  const float rw = topk_weights[sl];
  const M5Q3ExpertPtrs ep = eptrs[eid];
  const device uint* wq = reinterpret_cast<const device uint*>(ep.w2_q);
  const device ushort* ws = reinterpret_cast<const device ushort*>(ep.w2_s);
  const device ushort* wb = reinterpret_cast<const device ushort*>(ep.w2_b);
  const uint n_groups = p.inter_dim >> 6u;
  const uint n_halves = p.inter_dim >> 5u;
  const device ushort* x = mid_in + size_t(sl) * size_t(p.inter_dim);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint h = lane; h < n_halves; h += 32u) {
    const uint grp = h >> 1u;
    const float sc0 = m5_bf16_ld(ws[size_t(r0) * size_t(n_groups) + grp]);
    const float bi0 = m5_bf16_ld(wb[size_t(r0) * size_t(n_groups) + grp]);
    const float sc1 = m5_bf16_ld(ws[size_t(sr1) * size_t(n_groups) + grp]);
    const float bi1 = m5_bf16_ld(wb[size_t(sr1) * size_t(n_groups) + grp]);
    const device uint* ua = wq + (size_t(r0) * size_t(n_halves) + size_t(h)) * 3u;
    const device uint* ub = wq + (size_t(sr1) * size_t(n_halves) + size_t(h)) * 3u;
    const device ushort4* xp = reinterpret_cast<const device ushort4*>(x + (h << 5u));
    m5_q3_dot32_pair(ua, ub, xp, sc0, bi0, sc1, bi1, acc0, acc1);
  }
  const float s0v = simd_sum(acc0);
  const float s1v = simd_sum(acc1);
  if (lane == 0u) {
    const size_t base = size_t(sl) * size_t(p.latent_dim);
    slot_out[base + size_t(r0)] = m5_bf16_st(s0v * rw);
    if (ok1) slot_out[base + size_t(r1)] = m5_bf16_st(s1v * rw);
  }
}
)";
  return src;
}

}  // namespace oxil::metal
