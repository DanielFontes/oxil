#pragma once

#include "../mistral5_moe_grouped.hpp"
#include "ggml_dequant.hpp"

#include <string>

namespace oxil::metal {

// Six fused zero-copy GGML MoE kernels mirroring `M5MoePsos` (`w1`, `w2_par`, `w1_dedup`,
// `w2_dedup`, `w1_grp`, `w2_grp`):
// - Independent `(w1_type, w2_type)` per block (supports all 13 GGML quant formats + F32/F16/BF16)
// - Cooperative 8 KB threadgroup SRAM codebook caching (`tg_lut[2048]`) loaded ONCE per TG
// - T=1 decode, T=2..15 4-token-batched expert dedup, T>=16 simdgroup_matrix (BM=32, BN=64, BK=64)
inline std::string build_mistral5_moe_ggml_source() {
  // Note: both `mistral5_moe_grouped` and `ggml_dequant` start from `build_mistral5_preamble()`.
  // Avoid duplicating preamble definitions by appending only the non-preamble GGML dequant body
  // onto `build_mistral5_moe_grouped_source()`.
  std::string grp = build_mistral5_moe_grouped_source();
  std::string dq = build_ggml_dequant_source();
  const std::string pre = build_mistral5_preamble();
  if (dq.rfind(pre, 0) == 0) {
    dq.erase(0, pre.size());
  }
  std::string src = grp + "\n" + dq;
  src += R"(
struct M5GgmlExpertPtrs {
  uint64_t w1;
  uint64_t w2;
  uint w1_type;
  uint w2_type;
};

// Dot product of 1 GGML row against BF16 vector `x` across 32 SIMD lanes (8 elems/lane/step).
inline float m5_ggml_dot_row(
    uint ggml_type,
    const device uint8_t* w_row,
    const device ushort* x,
    uint cols,
    uint lane,
    const threadgroup uint* tg_lut) {
  const uint n_b32 = cols >> 5u;
  const uint l = lane & 3u;
  float acc = 0.0f;
  for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
    float4 w_lo, w_hi;
    ggml_decode_8(ggml_type, w_row, b32, l, tg_lut, w_lo, w_hi);
    const uint k0 = b32 * 32u + l * 8u;
    acc += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(x + k0)))
         + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(x + k0 + 4u)));
  }
  return simd_sum(acc);
}

// Grid {ceil(inter_dim / 32), top_k, T}, TG 128 (4 SGs x 8 rows).
kernel void oxil_m5_moe_w1_ggml(
    const device ushort* latent_in [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(2)]],
    device ushort* mid_out [[buffer(3)]],
    constant M5MoeGrpParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint slot = tgp.y, t = tgp.z;
  if (slot >= p.top_k || t >= p.T) return;
  const size_t sl = size_t(t) * size_t(p.top_k) + slot;
  const M5GgmlExpertPtrs ep = eptrs[topk_ids[sl]];
  threadgroup uint tg_lut[2048];
  ggml_load_tg_lut(ep.w1_type, tid, 128u, tg_lut);

  const ulong row_b = ggml_row_bytes(ep.w1_type, p.latent_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w1);
  const device ushort* x = latent_in + size_t(t) * size_t(p.latent_dim);
  for (uint i = 0u; i < 8u; ++i) {
    const uint r = tgp.x * 32u + sg * 8u + i;
    if (r >= p.inter_dim) return;
    const float v = m5_ggml_dot_row(ep.w1_type, base + ulong(r) * row_b, x, p.latent_dim, lane, tg_lut);
    if (lane == 0u) {
      mid_out[sl * size_t(p.inter_dim) + r] =
          m5_bf16_st(m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp));
    }
  }
}

// Grid {ceil(latent_dim / 8), top_k, T}, TG 128 (4 SGs x 2 rows) -> weighted `slot_out`.
kernel void oxil_m5_moe_w2_ggml_par(
    const device ushort* mid_in [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(3)]],
    device ushort* slot_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint slot = tgp.y, t = tgp.z;
  if (slot >= p.top_k || t >= p.T) return;
  const size_t sl = size_t(t) * size_t(p.top_k) + slot;
  const M5GgmlExpertPtrs ep = eptrs[topk_ids[sl]];
  threadgroup uint tg_lut[2048];
  ggml_load_tg_lut(ep.w2_type, tid, 128u, tg_lut);

  const ulong row_b = ggml_row_bytes(ep.w2_type, p.inter_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w2);
  const device ushort* x = mid_in + sl * size_t(p.inter_dim);
  const float rw = topk_weights[sl];
  for (uint i = 0u; i < 2u; ++i) {
    const uint r = tgp.x * 8u + sg * 2u + i;
    if (r >= p.latent_dim) return;
    const float v = m5_ggml_dot_row(ep.w2_type, base + ulong(r) * row_b, x, p.inter_dim, lane, tg_lut);
    if (lane == 0u) slot_out[sl * size_t(p.latent_dim) + r] = m5_bf16_st(v * rw);
  }
}

// Indirect Grid {ceil(inter_dim / 32), n_active_experts, 1}, TG 128.
// Batches up to 4 routed slots per weight-dequant pass (4x lower ALU during T=4 verify!).
kernel void oxil_m5_moe_w1_ggml_dedup(
    const device ushort* latent_in [[buffer(0)]],
    const device uint* active_eids [[buffer(1)]],
    const device uint* active_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(4)]],
    device ushort* mid_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const M5GgmlExpertPtrs ep = eptrs[active_eids[tgp.y]];
  threadgroup uint tg_lut[2048];
  ggml_load_tg_lut(ep.w1_type, tid, 128u, tg_lut);

  const uint s0 = active_offsets[tgp.y], s1 = active_offsets[tgp.y + 1u];
  const ulong row_b = ggml_row_bytes(ep.w1_type, p.latent_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w1);
  const uint n_b32 = p.latent_dim >> 5u;
  const uint l = lane & 3u;

  for (uint i = 0u; i < 8u; ++i) {
    const uint r = tgp.x * 32u + sg * 8u + i;
    if (r >= p.inter_dim) return;
    const device uint8_t* w_row = base + ulong(r) * row_b;
    for (uint b = s0; b < s1; b += 4u) {
      const uint cnt = min(4u, s1 - b);
      uint sls[4];
      const device ushort* xs[4];
      for (uint k = 0u; k < cnt; ++k) {
        sls[k] = sorted_slots[b + k];
        xs[k] = latent_in + size_t(sls[k] / p.top_k) * size_t(p.latent_dim);
      }
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
        float4 w_lo, w_hi;
        ggml_decode_8(ep.w1_type, w_row, b32, l, tg_lut, w_lo, w_hi);
        const uint k0 = b32 * 32u + l * 8u;
        a0 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[0] + k0)))
            + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[0] + k0 + 4u)));
        if (cnt > 1u) {
          a1 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[1] + k0)))
              + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[1] + k0 + 4u)));
        }
        if (cnt > 2u) {
          a2 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[2] + k0)))
              + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[2] + k0 + 4u)));
        }
        if (cnt > 3u) {
          a3 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[3] + k0)))
              + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[3] + k0 + 4u)));
        }
      }
      a0 = simd_sum(a0);
      if (cnt > 1u) a1 = simd_sum(a1);
      if (cnt > 2u) a2 = simd_sum(a2);
      if (cnt > 3u) a3 = simd_sum(a3);
      if (lane == 0u) {
        float vals[4] = {a0, a1, a2, a3};
        for (uint k = 0u; k < cnt; ++k) {
          mid_out[size_t(sls[k]) * size_t(p.inter_dim) + r] =
              m5_bf16_st(m5_clamped_relu2(vals[k], p.clamp_scale, p.inv_clamp));
        }
      }
    }
  }
}

// Indirect Grid {ceil(latent_dim / 8), n_active_experts, 1}, TG 128.
kernel void oxil_m5_moe_w2_ggml_dedup(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* active_eids [[buffer(2)]],
    const device uint* active_offsets [[buffer(3)]],
    const device uint* sorted_slots [[buffer(4)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(5)]],
    device ushort* slot_out [[buffer(6)]],
    constant M5MoeGrpParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const M5GgmlExpertPtrs ep = eptrs[active_eids[tgp.y]];
  threadgroup uint tg_lut[2048];
  ggml_load_tg_lut(ep.w2_type, tid, 128u, tg_lut);

  const uint s0 = active_offsets[tgp.y], s1 = active_offsets[tgp.y + 1u];
  const ulong row_b = ggml_row_bytes(ep.w2_type, p.inter_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w2);
  const uint n_b32 = p.inter_dim >> 5u;
  const uint l = lane & 3u;

  for (uint i = 0u; i < 2u; ++i) {
    const uint r = tgp.x * 8u + sg * 2u + i;
    if (r >= p.latent_dim) return;
    const device uint8_t* w_row = base + ulong(r) * row_b;
    for (uint b = s0; b < s1; b += 4u) {
      const uint cnt = min(4u, s1 - b);
      uint sls[4];
      const device ushort* xs[4];
      for (uint k = 0u; k < cnt; ++k) {
        sls[k] = sorted_slots[b + k];
        xs[k] = mid_in + size_t(sls[k]) * size_t(p.inter_dim);
      }
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
        float4 w_lo, w_hi;
        ggml_decode_8(ep.w2_type, w_row, b32, l, tg_lut, w_lo, w_hi);
        const uint k0 = b32 * 32u + l * 8u;
        a0 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[0] + k0)))
            + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[0] + k0 + 4u)));
        if (cnt > 1u) {
          a1 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[1] + k0)))
              + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[1] + k0 + 4u)));
        }
        if (cnt > 2u) {
          a2 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[2] + k0)))
              + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[2] + k0 + 4u)));
        }
        if (cnt > 3u) {
          a3 += dot(w_lo, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[3] + k0)))
              + dot(w_hi, m5_bf16x4_ld(m5_ld_ushort4_safe(xs[3] + k0 + 4u)));
        }
      }
      a0 = simd_sum(a0);
      if (cnt > 1u) a1 = simd_sum(a1);
      if (cnt > 2u) a2 = simd_sum(a2);
      if (cnt > 3u) a3 = simd_sum(a3);
      if (lane == 0u) {
        float vals[4] = {a0, a1, a2, a3};
        for (uint k = 0u; k < cnt; ++k) {
          slot_out[size_t(sls[k]) * size_t(p.latent_dim) + r] =
              m5_bf16_st(vals[k] * topk_weights[sls[k]]);
        }
      }
    }
  }
}

// Unpack 16 GGML weights (`k0 = g * 64 + q * 16`) into `Bs[r][q * 16 ..]`.
inline void m5_ggml_unpack16_rowmajor64(
    uint ggml_type, const device uint8_t* base, ulong row_b, uint gn, uint N,
    uint g, uint q, uint r, const threadgroup uint* tg_lut,
    threadgroup half (&Bs)[64][72]) {
  threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&Bs[r][q << 4u]);
  if (gn >= N) {
    dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
    return;
  }
  const device uint8_t* w_row = base + ulong(gn) * row_b;
  const uint b32 = (g << 1u) + (q >> 1u);
  const uint l0 = (q & 1u) << 1u;
  float4 lo, hi;
  ggml_decode_8(ggml_type, w_row, b32, l0, tg_lut, lo, hi);
  dst[0] = half4(metal::clamp(lo, -65504.0f, 65504.0f));
  dst[1] = half4(metal::clamp(hi, -65504.0f, 65504.0f));
  ggml_decode_8(ggml_type, w_row, b32, l0 + 1u, tg_lut, lo, hi);
  dst[2] = half4(metal::clamp(lo, -65504.0f, 65504.0f));
  dst[3] = half4(metal::clamp(hi, -65504.0f, 65504.0f));
}

// Grouped M-tile W1 (BM=32, BN=64, BK=64) with SRAM-cached GGML LUT (~22 KB total SRAM < 32 KB).
kernel void oxil_m5_moe_w1_ggml_grp(
    const device ushort* latent_in [[buffer(0)]],
    const device uint2* tile_descs [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(3)]],
    device ushort* mid_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.inter_dim) return;
  const uint2 td = tile_descs[tgp.y];
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  const M5GgmlExpertPtrs ep = eptrs[td.x];

  threadgroup M5MoeGrpSmem smem;
  threadgroup uint tg_lut[2048];
  threadgroup uint batch_sl[32];
  threadgroup uint batch_row[32];
  ggml_load_tg_lut(ep.w1_type, tid, 128u, tg_lut);
  if (tid < 32u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_row[tid] = (tid < nb) ? (sl / p.top_k) : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_b = ggml_row_bytes(ep.w1_type, p.latent_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w1);
  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 32u;
  const bool ok_m0 = (sg_m < nb);
  const bool ok_m1 = (sg_m + 8u < nb);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint g = 0u; g < (p.latent_dim >> 6u); ++g) {
    m5_load_as32(latent_in, batch_row, nb, p.latent_dim, g << 6u, tid, smem.ab.As);
    m5_ggml_unpack16_rowmajor64(ep.w1_type, base, row_b, n0 + b_r, p.inter_dim, g, b_q, b_r, tg_lut, smem.ab.Bs);
    m5_ggml_unpack16_rowmajor64(ep.w1_type, base, row_b, n0 + b_r + 32u, p.inter_dim, g, b_q, b_r + 32u, tg_lut, smem.ab.Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m5_mma_step_32x64(smem, sg_m, sg_n, ok_m0, ok_m1, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (ok_m0) {
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[0][j], &smem.Cs[sg_m][sg_n + j * 8u], 64u);
    if (ok_m1) {
      for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[1][j], &smem.Cs[sg_m + 8u][sg_n + j * 8u], 64u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < nb * 64u; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gn = n0 + c;
    if (gn < p.inter_dim) {
      mid_out[size_t(batch_sl[r]) * size_t(p.inter_dim) + size_t(gn)] =
          m5_bf16_st(m5_clamped_relu2(smem.Cs[r][c], p.clamp_scale, p.inv_clamp));
    }
  }
}

// Grouped M-tile W2 (BM=32, BN=64, BK=64) with SRAM-cached GGML LUT (~22 KB total SRAM < 32 KB).
kernel void oxil_m5_moe_w2_ggml_grp(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(4)]],
    device ushort* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.latent_dim) return;
  const uint2 td = tile_descs[tgp.y];
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  const M5GgmlExpertPtrs ep = eptrs[td.x];

  threadgroup M5MoeGrpSmem smem;
  threadgroup uint tg_lut[2048];
  threadgroup uint batch_sl[32];
  threadgroup float batch_rw[32];
  ggml_load_tg_lut(ep.w2_type, tid, 128u, tg_lut);
  if (tid < 32u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_rw[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_b = ggml_row_bytes(ep.w2_type, p.inter_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w2);
  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 32u;
  const bool ok_m0 = (sg_m < nb);
  const bool ok_m1 = (sg_m + 8u < nb);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint g = 0u; g < (p.inter_dim >> 6u); ++g) {
    m5_load_as32(mid_in, batch_sl, nb, p.inter_dim, g << 6u, tid, smem.ab.As);
    m5_ggml_unpack16_rowmajor64(ep.w2_type, base, row_b, n0 + b_r, p.latent_dim, g, b_q, b_r, tg_lut, smem.ab.Bs);
    m5_ggml_unpack16_rowmajor64(ep.w2_type, base, row_b, n0 + b_r + 32u, p.latent_dim, g, b_q, b_r + 32u, tg_lut, smem.ab.Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m5_mma_step_32x64(smem, sg_m, sg_n, ok_m0, ok_m1, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (ok_m0) {
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[0][j], &smem.Cs[sg_m][sg_n + j * 8u], 64u);
    if (ok_m1) {
      for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[1][j], &smem.Cs[sg_m + 8u][sg_n + j * 8u], 64u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < nb * 64u; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gn = n0 + c;
    if (gn < p.latent_dim) {
      slot_out[size_t(batch_sl[r]) * size_t(p.latent_dim) + size_t(gn)] =
          m5_bf16_st(smem.Cs[r][c] * batch_rw[r]);
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
