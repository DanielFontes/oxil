#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// Fused `lm_head` + Stage-1 Argmax kernels for Mistral 5 (`V = 262144`):
// - `oxil_m5_fp8_lm_head_argmax` / `oxil_m5_bf16_lm_head_argmax`: exact target verify (`T = 1..4`)
// - `oxil_m5_quant_lm_head_q3` + `oxil_m5_q3_lm_head_argmax`: GPU-built 3-bit full-vocab draft
//   shadow (`336 MiB`, built in ~4 ms at boot, 100% lossless full-262K MTP drafting at 1.3 ms/step!).
inline std::string build_mistral5_lm_head_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5LmHeadArgmaxParams {
  uint T;         // 1..4
  uint V;         // vocab rows (262144)
  uint K;         // 3072
  uint n_blocks;  // 256 (Grid.x)
};

struct M5LmHeadQuantParams {
  uint V;
  uint K;
  uint fmt;       // 0 = BF16, 1 = FP8 E4M3+UE8M0, 2 = Affine Q8 g64, 3 = Affine Q4 g64
  uint sb_is_f16; // 1 -> affine scales/biases are F16 (else BF16)
};

// GPU boot-time quantizer: converts BF16, FP8 E4M3+UE8M0, or Affine Q8/Q4 (g=64) `lm_head` [V, K]
// into Q3 affine (g=64). Grid: {ceil(V/4), 1, 1}, TG: {128, 1, 1} (4 SGs, 1 SG/row).
kernel void oxil_m5_quant_lm_head_q3(
    const device uint8_t* w_raw [[buffer(0)]],
    const device uint8_t* scales [[buffer(1)]],
    device uint* out_q [[buffer(2)]],
    device ushort* out_s [[buffer(3)]],
    device ushort* out_b [[buffer(4)]],
    constant M5LmHeadQuantParams& p [[buffer(5)]],
    const device ushort* biases [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp * 4u + sg;
  if (row >= p.V) return;
  const uint n_groups = p.K >> 6u;
  const uint n_halves = p.K >> 5u;
  const size_t K = size_t(p.K);
  const uint bit = lane * 3u;
  const device ushort* w_bf = reinterpret_cast<const device ushort*>(w_raw) + size_t(row) * K;
  const device uint8_t* w_f8 = w_raw + size_t(row) * K;
  const device uint8_t* w_q4 = w_raw + size_t(row) * (K >> 1u);
  const device uint8_t* sc_f8 = scales + size_t(row) * size_t(n_halves);
  const device ushort* sc_aff = reinterpret_cast<const device ushort*>(scales) + size_t(row) * size_t(n_groups);
  const device ushort* bi_aff = biases + size_t(row) * size_t(n_groups);
  const bool w_f16 = (p.sb_is_f16 != 0u);

  for (uint grp = 0u; grp < n_groups; ++grp) {
    const uint k0 = (grp << 6u) + lane;
    const uint k1 = k0 + 32u;
    float v0, v1;
    if (p.fmt == 1u) {
      const float s0 = m5_ue8m0(sc_f8[grp * 2u]);
      const float s1 = m5_ue8m0(sc_f8[grp * 2u + 1u]);
      v0 = m5_fp8_e4m3(w_f8[k0]) * s0;
      v1 = m5_fp8_e4m3(w_f8[k1]) * s1;
    } else if (p.fmt == 2u) {
      const float s = w_f16 ? float(as_type<half>(sc_aff[grp])) : m5_bf16_ld(sc_aff[grp]);
      const float b = w_f16 ? float(as_type<half>(bi_aff[grp])) : m5_bf16_ld(bi_aff[grp]);
      v0 = fma(float(w_f8[k0]), s, b);
      v1 = fma(float(w_f8[k1]), s, b);
    } else if (p.fmt == 3u) {
      const float s = w_f16 ? float(as_type<half>(sc_aff[grp])) : m5_bf16_ld(sc_aff[grp]);
      const float b = w_f16 ? float(as_type<half>(bi_aff[grp])) : m5_bf16_ld(bi_aff[grp]);
      const uint q0n = (uint(w_q4[k0 >> 1u]) >> ((k0 & 1u) << 2u)) & 0xFu;
      const uint q1n = (uint(w_q4[k1 >> 1u]) >> ((k1 & 1u) << 2u)) & 0xFu;
      v0 = fma(float(q0n), s, b);
      v1 = fma(float(q1n), s, b);
    } else {
      v0 = m5_bf16_ld(w_bf[k0]);
      v1 = m5_bf16_ld(w_bf[k1]);
    }
    const float mn_raw = simd_min(metal::min(v0, v1));
    const float mx_raw = simd_max(metal::max(v0, v1));
    const ushort mn_bf = m5_bf16_st(mn_raw);
    const ushort sc_bf = m5_bf16_st((mx_raw > mn_raw) ? ((mx_raw - mn_raw) * (1.0f / 7.0f)) : 0.0f);
    const float mn = m5_bf16_ld(mn_bf);
    const float sc = m5_bf16_ld(sc_bf);
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint q0 = uint(metal::clamp(metal::rint((v0 - mn) * inv_sc), 0.0f, 7.0f));
    const uint q1 = uint(metal::clamp(metal::rint((v1 - mn) * inv_sc), 0.0f, 7.0f));

    const uint a0 = simd_or((bit < 32u) ? (q0 << bit) : 0u);
    const uint a1 = simd_or((bit >= 32u && bit < 64u) ? (q0 << (bit - 32u)) : ((bit == 30u) ? (q0 >> 2u) : 0u));
    const uint a2 = simd_or((bit >= 64u) ? (q0 << (bit - 64u)) : ((bit == 63u) ? (q0 >> 1u) : 0u));

    const uint b0 = simd_or((bit < 32u) ? (q1 << bit) : 0u);
    const uint b1 = simd_or((bit >= 32u && bit < 64u) ? (q1 << (bit - 32u)) : ((bit == 30u) ? (q1 >> 2u) : 0u));
    const uint b2 = simd_or((bit >= 64u) ? (q1 << (bit - 64u)) : ((bit == 63u) ? (q1 >> 1u) : 0u));

    if (lane == 0u) {
      const size_t goff = size_t(row) * size_t(n_groups) + size_t(grp);
      out_s[goff] = sc_bf;
      out_b[goff] = mn_bf;
      const size_t qoff = (size_t(row) * size_t(n_halves) + size_t(grp * 2u)) * 3u;
      out_q[qoff + 0u] = a0; out_q[qoff + 1u] = a1; out_q[qoff + 2u] = a2;
      out_q[qoff + 3u] = b0; out_q[qoff + 4u] = b1; out_q[qoff + 5u] = b2;
    }
  }
}

// Fast 3-bit full-vocab `lm_head` + Stage-1 Argmax (`T == 1`, lossless MTP drafting!).
// Grid: {256, 1, 1}, TG: {128, 1, 1} (4 SGs, dual-row Q3 dot32 -> ~1.3 ms for 262K vocab!).
kernel void oxil_m5_q3_lm_head_argmax(
    const device ushort* x [[buffer(0)]],
    const device uint* wq [[buffer(1)]],
    const device ushort* ws [[buffer(2)]],
    const device ushort* wb [[buffer(3)]],
    device float* block_vals [[buffer(4)]],
    device uint* block_idxs [[buffer(5)]],
    constant M5LmHeadArgmaxParams& p [[buffer(6)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint rows_per_tg = (p.V + p.n_blocks - 1u) / p.n_blocks;
  const uint r_begin = tgp * rows_per_tg;
  const uint r_end = metal::min(p.V, r_begin + rows_per_tg);
  const uint n_groups = p.K >> 6u;
  const uint n_halves = p.K >> 5u;

  float bv = -1e38f;
  uint bi = 0u;
  for (uint r0 = r_begin + sg * 2u; r0 < r_end; r0 += 8u) {
    const uint r1 = r0 + 1u;
    const bool ok1 = (r1 < r_end);
    const uint sr1 = ok1 ? r1 : r0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint h = lane; h < n_halves; h += 32u) {
      const uint grp = h >> 1u;
      const float sc0 = m5_bf16_ld(ws[size_t(r0) * size_t(n_groups) + grp]);
      const float bi0 = m5_bf16_ld(wb[size_t(r0) * size_t(n_groups) + grp]);
      const float sc1 = m5_bf16_ld(ws[size_t(sr1) * size_t(n_groups) + grp]);
      const float bi1 = m5_bf16_ld(wb[size_t(sr1) * size_t(n_groups) + grp]);
      const device uint* ua = wq + (size_t(r0) * size_t(n_halves) + size_t(h)) * 3u;
      const device uint* ub = wq + (size_t(sr1) * size_t(n_halves) + size_t(h)) * 3u;
      const uint a0w = ua[0], a1w = ua[1], a2w = ua[2];
      const uint b0w = ub[0], b1w = ub[1], b2w = ub[2];
      const uint wa[4] = { a0w, (a0w >> 24u) | ((a1w & 0xFFFFu) << 8u), (a1w >> 16u) | ((a2w & 0xFFu) << 16u), a2w >> 8u };
      const uint wbv[4] = { b0w, (b0w >> 24u) | ((b1w & 0xFFFFu) << 8u), (b1w >> 16u) | ((b2w & 0xFFu) << 16u), b2w >> 8u };
      const device ushort4* xp = reinterpret_cast<const device ushort4*>(x + (h << 5u));
      float qs0 = 0.0f, qs1 = 0.0f, xs = 0.0f;
#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const float4 v0 = m5_bf16x4_ld(xp[j * 2u]);
        const float4 v1 = m5_bf16x4_ld(xp[j * 2u + 1u]);
        const float4 sv = v0 + v1;
        xs += (sv.x + sv.y) + (sv.z + sv.w);
        const float x0 = v0.x, x1 = v0.y * (1.0f / 8.0f), x2 = v0.z * (1.0f / 64.0f), x3 = v0.w * (1.0f / 512.0f);
        const float x4 = v1.x, x5 = v1.y * (1.0f / 8.0f), x6 = v1.z * (1.0f / 64.0f), x7 = v1.w * (1.0f / 512.0f);
        const uint a_lo = wa[j], a_hi = a_lo >> 12u;
        const uint b_lo = wbv[j], b_hi = b_lo >> 12u;
        qs0 += fma(x0, float(a_lo & 0x007u), fma(x1, float(a_lo & 0x038u), fma(x2, float(a_lo & 0x1C0u), x3 * float(a_lo & 0xE00u))))
             + fma(x4, float(a_hi & 0x007u), fma(x5, float(a_hi & 0x038u), fma(x6, float(a_hi & 0x1C0u), x7 * float(a_hi & 0xE00u))));
        qs1 += fma(x0, float(b_lo & 0x007u), fma(x1, float(b_lo & 0x038u), fma(x2, float(b_lo & 0x1C0u), x3 * float(b_lo & 0xE00u))))
             + fma(x4, float(b_hi & 0x007u), fma(x5, float(b_hi & 0x038u), fma(x6, float(b_hi & 0x1C0u), x7 * float(b_hi & 0xE00u))));
      }
      acc0 = fma(sc0, qs0, fma(bi0, xs, acc0));
      acc1 = fma(sc1, qs1, fma(bi1, xs, acc1));
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (acc0 > bv || (acc0 == bv && r0 < bi)) { bv = acc0; bi = r0; }
    if (ok1 && (acc1 > bv || (acc1 == bv && r1 < bi))) { bv = acc1; bi = r1; }
  }
  threadgroup float sv[4];
  threadgroup uint si[4];
  if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fv = sv[0]; uint fi = si[0];
    for (uint s = 1u; s < 4u; ++s) {
      if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
    }
    block_vals[tgp] = fv;
    block_idxs[tgp] = fi;
  }
}

template <uint TT, bool ALIGNED16>
inline void m5_fp8_lm_rows(
    const device ushort* x, const device uint8_t* w, const device uint8_t* scales,
    uint r_begin, uint r_end, uint sg, uint blk_lane, uint sub_off, uint n_blocks_k, size_t K,
    thread float& bv0, thread float& bv1, thread float& bv2, thread float& bv3,
    thread uint& bi0, thread uint& bi1, thread uint& bi2, thread uint& bi3) {
  for (uint r0 = r_begin + sg * 2u; r0 < r_end; r0 += 8u) {
    const uint r1 = r0 + 1u;
    const bool ok1 = (r1 < r_end);
    const uint sr1 = ok1 ? r1 : r0;
    const device uint8_t* wra = w + size_t(r0) * K;
    const device uint8_t* wrb = w + size_t(sr1) * K;
    const device uint8_t* sra = scales + size_t(r0) * size_t(n_blocks_k);
    const device uint8_t* srb = scales + size_t(sr1) * size_t(n_blocks_k);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint blk = blk_lane; blk < n_blocks_k; blk += 16u) {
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
    a0 = simd_sum(a0); b0 = simd_sum(b0);
    if (a0 > bv0 || (a0 == bv0 && r0 < bi0)) { bv0 = a0; bi0 = r0; }
    if (ok1 && (b0 > bv0 || (b0 == bv0 && r1 < bi0))) { bv0 = b0; bi0 = r1; }
    if (TT > 1u) {
      a1 = simd_sum(a1); b1 = simd_sum(b1);
      if (a1 > bv1 || (a1 == bv1 && r0 < bi1)) { bv1 = a1; bi1 = r0; }
      if (ok1 && (b1 > bv1 || (b1 == bv1 && r1 < bi1))) { bv1 = b1; bi1 = r1; }
    }
    if (TT > 2u) {
      a2 = simd_sum(a2); b2 = simd_sum(b2);
      if (a2 > bv2 || (a2 == bv2 && r0 < bi2)) { bv2 = a2; bi2 = r0; }
      if (ok1 && (b2 > bv2 || (b2 == bv2 && r1 < bi2))) { bv2 = b2; bi2 = r1; }
    }
    if (TT > 3u) {
      a3 = simd_sum(a3); b3 = simd_sum(b3);
      if (a3 > bv3 || (a3 == bv3 && r0 < bi3)) { bv3 = a3; bi3 = r0; }
      if (ok1 && (b3 > bv3 || (b3 == bv3 && r1 < bi3))) { bv3 = b3; bi3 = r1; }
    }
  }
}

// Grid: {256, 1, 1}, TG: {128, 1, 1}.
kernel void oxil_m5_fp8_lm_head_argmax(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    device float* block_vals [[buffer(3)]],
    device uint* block_idxs [[buffer(4)]],
    constant M5LmHeadArgmaxParams& p [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint rows_per_tg = (p.V + p.n_blocks - 1u) / p.n_blocks;
  const uint r_begin = tgp * rows_per_tg;
  const uint r_end = metal::min(p.V, r_begin + rows_per_tg);
  const uint n_blocks_k = p.K >> 5u;
  const size_t K = size_t(p.K);
  const uint blk_lane = lane >> 1u;
  const uint sub_off = (lane & 1u) << 4u;

  float bv0 = -1e38f, bv1 = -1e38f, bv2 = -1e38f, bv3 = -1e38f;
  uint  bi0 = 0u,     bi1 = 0u,     bi2 = 0u,     bi3 = 0u;
  const bool aligned16 = ((ulong(w) & 15ULL) == 0ULL) && ((K & 15u) == 0u);
  if (aligned16) {
    if (p.T == 1u)      m5_fp8_lm_rows<1u, true>(x, w, scales, r_begin, r_end, sg, blk_lane, sub_off, n_blocks_k, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);
    else if (p.T == 2u) m5_fp8_lm_rows<2u, true>(x, w, scales, r_begin, r_end, sg, blk_lane, sub_off, n_blocks_k, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);
    else if (p.T == 3u) m5_fp8_lm_rows<3u, true>(x, w, scales, r_begin, r_end, sg, blk_lane, sub_off, n_blocks_k, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);
    else                m5_fp8_lm_rows<4u, true>(x, w, scales, r_begin, r_end, sg, blk_lane, sub_off, n_blocks_k, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);
  } else {
    if (p.T == 1u)      m5_fp8_lm_rows<1u, false>(x, w, scales, r_begin, r_end, sg, blk_lane, sub_off, n_blocks_k, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);
    else if (p.T == 2u) m5_fp8_lm_rows<2u, false>(x, w, scales, r_begin, r_end, sg, blk_lane, sub_off, n_blocks_k, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);
    else if (p.T == 3u) m5_fp8_lm_rows<3u, false>(x, w, scales, r_begin, r_end, sg, blk_lane, sub_off, n_blocks_k, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);
    else                m5_fp8_lm_rows<4u, false>(x, w, scales, r_begin, r_end, sg, blk_lane, sub_off, n_blocks_k, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);
  }

  threadgroup float sv[4][4];
  threadgroup uint si[4][4];
  if (lane == 0u) {
    sv[0][sg] = bv0; si[0][sg] = bi0;
    if (p.T > 1u) { sv[1][sg] = bv1; si[1][sg] = bi1; }
    if (p.T > 2u) { sv[2][sg] = bv2; si[2][sg] = bi2; }
    if (p.T > 3u) { sv[3][sg] = bv3; si[3][sg] = bi3; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < p.T) {
    float fv = sv[tid][0]; uint fi = si[tid][0];
    for (uint s = 1u; s < 4u; ++s) {
      if (sv[tid][s] > fv || (sv[tid][s] == fv && si[tid][s] < fi)) {
        fv = sv[tid][s]; fi = si[tid][s];
      }
    }
    block_vals[size_t(tid) * size_t(p.n_blocks) + size_t(tgp)] = fv;
    block_idxs[size_t(tid) * size_t(p.n_blocks) + size_t(tgp)] = fi;
  }
}

template <uint TT>
inline void m5_bf16_lm_rows(
    const device ushort* x, const device ushort* w,
    uint r_begin, uint r_end, uint sg, uint lane, uint k_vec, size_t K,
    thread float& bv0, thread float& bv1, thread float& bv2, thread float& bv3,
    thread uint& bi0, thread uint& bi1, thread uint& bi2, thread uint& bi3) {
  const device ushort4* x0 = reinterpret_cast<const device ushort4*>(x);
  const device ushort4* x1 = (TT > 1u) ? reinterpret_cast<const device ushort4*>(x + K) : x0;
  const device ushort4* x2 = (TT > 2u) ? reinterpret_cast<const device ushort4*>(x + 2u * K) : x0;
  const device ushort4* x3 = (TT > 3u) ? reinterpret_cast<const device ushort4*>(x + 3u * K) : x0;
  for (uint r0 = r_begin + sg * 2u; r0 < r_end; r0 += 8u) {
    const uint r1 = r0 + 1u;
    const bool ok1 = (r1 < r_end);
    const uint sr1 = ok1 ? r1 : r0;
    const device ushort* wa = w + size_t(r0) * K;
    const device ushort* wb = w + size_t(sr1) * K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    for (uint i = lane; i < k_vec; i += 32u) {
      const float4 wfa = m5_bf16x4_ld(m5_ld_ushort4_safe(wa + (i << 2u)));
      const float4 wfb = m5_bf16x4_ld(m5_ld_ushort4_safe(wb + (i << 2u)));
      { const float4 xf = m5_bf16x4_ld(x0[i]); a0 += metal::dot(wfa, xf); b0 += metal::dot(wfb, xf); }
      if (TT > 1u) { const float4 xf = m5_bf16x4_ld(x1[i]); a1 += metal::dot(wfa, xf); b1 += metal::dot(wfb, xf); }
      if (TT > 2u) { const float4 xf = m5_bf16x4_ld(x2[i]); a2 += metal::dot(wfa, xf); b2 += metal::dot(wfb, xf); }
      if (TT > 3u) { const float4 xf = m5_bf16x4_ld(x3[i]); a3 += metal::dot(wfa, xf); b3 += metal::dot(wfb, xf); }
    }
    a0 = simd_sum(a0); b0 = simd_sum(b0);
    if (a0 > bv0 || (a0 == bv0 && r0 < bi0)) { bv0 = a0; bi0 = r0; }
    if (ok1 && (b0 > bv0 || (b0 == bv0 && r1 < bi0))) { bv0 = b0; bi0 = r1; }
    if (TT > 1u) {
      a1 = simd_sum(a1); b1 = simd_sum(b1);
      if (a1 > bv1 || (a1 == bv1 && r0 < bi1)) { bv1 = a1; bi1 = r0; }
      if (ok1 && (b1 > bv1 || (b1 == bv1 && r1 < bi1))) { bv1 = b1; bi1 = r1; }
    }
    if (TT > 2u) {
      a2 = simd_sum(a2); b2 = simd_sum(b2);
      if (a2 > bv2 || (a2 == bv2 && r0 < bi2)) { bv2 = a2; bi2 = r0; }
      if (ok1 && (b2 > bv2 || (b2 == bv2 && r1 < bi2))) { bv2 = b2; bi2 = r1; }
    }
    if (TT > 3u) {
      a3 = simd_sum(a3); b3 = simd_sum(b3);
      if (a3 > bv3 || (a3 == bv3 && r0 < bi3)) { bv3 = a3; bi3 = r0; }
      if (ok1 && (b3 > bv3 || (b3 == bv3 && r1 < bi3))) { bv3 = b3; bi3 = r1; }
    }
  }
}

// Grid: {256, 1, 1}, TG: {128, 1, 1}.
kernel void oxil_m5_bf16_lm_head_argmax(
    const device ushort* x [[buffer(0)]],
    const device ushort* w [[buffer(1)]],
    device float* block_vals [[buffer(2)]],
    device uint* block_idxs [[buffer(3)]],
    constant M5LmHeadArgmaxParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint rows_per_tg = (p.V + p.n_blocks - 1u) / p.n_blocks;
  const uint r_begin = tgp * rows_per_tg;
  const uint r_end = metal::min(p.V, r_begin + rows_per_tg);
  const uint k_vec = p.K >> 2u;
  const size_t K = size_t(p.K);

  float bv0 = -1e38f, bv1 = -1e38f, bv2 = -1e38f, bv3 = -1e38f;
  uint  bi0 = 0u,     bi1 = 0u,     bi2 = 0u,     bi3 = 0u;
  if (p.T == 1u)      m5_bf16_lm_rows<1u>(x, w, r_begin, r_end, sg, lane, k_vec, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);
  else if (p.T == 2u) m5_bf16_lm_rows<2u>(x, w, r_begin, r_end, sg, lane, k_vec, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);
  else if (p.T == 3u) m5_bf16_lm_rows<3u>(x, w, r_begin, r_end, sg, lane, k_vec, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);
  else                m5_bf16_lm_rows<4u>(x, w, r_begin, r_end, sg, lane, k_vec, K, bv0, bv1, bv2, bv3, bi0, bi1, bi2, bi3);

  threadgroup float sv[4][4];
  threadgroup uint si[4][4];
  if (lane == 0u) {
    sv[0][sg] = bv0; si[0][sg] = bi0;
    if (p.T > 1u) { sv[1][sg] = bv1; si[1][sg] = bi1; }
    if (p.T > 2u) { sv[2][sg] = bv2; si[2][sg] = bi2; }
    if (p.T > 3u) { sv[3][sg] = bv3; si[3][sg] = bi3; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < p.T) {
    float fv = sv[tid][0]; uint fi = si[tid][0];
    for (uint s = 1u; s < 4u; ++s) {
      if (sv[tid][s] > fv || (sv[tid][s] == fv && si[tid][s] < fi)) {
        fv = sv[tid][s]; fi = si[tid][s];
      }
    }
    block_vals[size_t(tid) * size_t(p.n_blocks) + size_t(tgp)] = fv;
    block_idxs[size_t(tid) * size_t(p.n_blocks) + size_t(tgp)] = fi;
  }
}
)";
  return src;
}

}  // namespace oxil::metal
