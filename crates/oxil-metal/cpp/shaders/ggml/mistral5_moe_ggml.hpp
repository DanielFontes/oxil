#pragma once

#include "ggml_dequant.hpp"

#include <string>

namespace oxil::metal {

namespace detail {

inline std::string ggml_moe_common_structs() {
  return R"(
struct M5MoeGrpParams {
  uint T;
  uint top_k;          // 10
  uint latent_dim;     // 768
  uint inter_dim;      // 4096
  float clamp_scale;   // 16.0
  float inv_clamp;     // 1/16.0
  uint num_experts;    // 512
  uint tile_bm;        // 32
};

struct M5GgmlExpertPtrs {
  uint64_t w1;
  uint64_t w2;
  uint w1_type;
  uint w2_type;
};
)";
}

}  // namespace detail

// Four specialized zero-copy GGML MoE decode/dedup kernels (`w1`, `w2_par`, `w1_dedup`, `w2_dedup`):
// - Compile-time dead-stripped per `fixed_type` + exact-sized SRAM LUT (`0 B` for MXFP4/Q8_0!)
// - Direct `ushort4` loads + factored single-scale `ggml_dot8_x1` (~3x lower ALU)
// - `w1` & `w1_dedup (cnt==1)` cache ALL 24 floats of `x[768]` in registers across 8 output rows!
// - `w2_par` & `w2_dedup (cnt==1)` compute both rows per SG in ONE K-pass (2x less x traffic)!
inline std::string build_mistral5_moe_ggml_decode_source(int fixed_type = -1) {
  std::string src = build_ggml_dequant_source(fixed_type, false);
  src += detail::ggml_moe_common_structs();
  src += R"(
inline float m5_ggml_dot_row(
    uint ggml_type,
    const device uint8_t* w_row,
    const device ushort* x,
    uint cols,
    uint lane,
    const threadgroup uint* tg_lut,
    const threadgroup uchar* tg_signs) {
  const uint n_b32 = cols >> 5u;
  const uint l = lane & 3u;
  float acc = 0.0f;
  for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
    const uint k0 = b32 * 32u + l * 8u;
    acc += ggml_dot8_x1(ggml_type, w_row, b32, l, tg_lut, tg_signs,
                        ggml_ld_x4(x + k0), ggml_ld_x4(x + k0 + 4u));
  }
  return simd_sum(acc);
}

inline void m5_ggml_w1_one_slot(
    uint ggml_type,
    const device uint8_t* base,
    ulong row_b,
    const device ushort* x,
    device ushort* mid_row_out,
    uint r_base,
    uint inter_dim,
    uint latent_dim,
    float clamp_scale,
    float inv_clamp,
    uint lane,
    const threadgroup uint* tg_lut,
    const threadgroup uchar* tg_signs) {
  const uint l = lane & 3u;
  const uint b0 = lane >> 2u;
  if (latent_dim == 768u) {
    const uint k0 = b0 * 32u + l * 8u;
    const uint k1 = (b0 + 8u) * 32u + l * 8u;
    const uint k2 = (b0 + 16u) * 32u + l * 8u;
    const float4 x0_lo = ggml_ld_x4(x + k0),      x0_hi = ggml_ld_x4(x + k0 + 4u);
    const float4 x1_lo = ggml_ld_x4(x + k1),      x1_hi = ggml_ld_x4(x + k1 + 4u);
    const float4 x2_lo = ggml_ld_x4(x + k2),      x2_hi = ggml_ld_x4(x + k2 + 4u);
    for (uint i = 0u; i < 8u; ++i) {
      const uint r = r_base + i;
      if (r >= inter_dim) return;
      const device uint8_t* w_row = base + ulong(r) * row_b;
      float acc = ggml_dot8_x1(ggml_type, w_row, b0,       l, tg_lut, tg_signs, x0_lo, x0_hi);
      acc      += ggml_dot8_x1(ggml_type, w_row, b0 + 8u,  l, tg_lut, tg_signs, x1_lo, x1_hi);
      acc      += ggml_dot8_x1(ggml_type, w_row, b0 + 16u, l, tg_lut, tg_signs, x2_lo, x2_hi);
      acc = simd_sum(acc);
      if (lane == 0u) mid_row_out[r] = m5_bf16_st(m5_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
    return;
  }
  for (uint i = 0u; i < 8u; ++i) {
    const uint r = r_base + i;
    if (r >= inter_dim) return;
    const float v = m5_ggml_dot_row(ggml_type, base + ulong(r) * row_b, x, latent_dim, lane, tg_lut, tg_signs);
    if (lane == 0u) mid_row_out[r] = m5_bf16_st(m5_clamped_relu2(v, clamp_scale, inv_clamp));
  }
}

inline void m5_ggml_w2_one_slot(
    uint ggml_type,
    const device uint8_t* base,
    ulong row_b,
    const device ushort* x,
    device ushort* out_row,
    float rw,
    uint r0,
    uint latent_dim,
    uint inter_dim,
    uint lane,
    const threadgroup uint* tg_lut,
    const threadgroup uchar* tg_signs) {
  if (r0 >= latent_dim) return;
  const bool has_r1 = (r0 + 1u < latent_dim);
  const device uint8_t* w0 = base + ulong(r0) * row_b;
  const device uint8_t* w1 = w0 + (has_r1 ? row_b : 0ULL);
  const uint n_b32 = inter_dim >> 5u;
  const uint l = lane & 3u;
  float a0 = 0.0f, a1 = 0.0f;
  for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
    const uint k0 = b32 * 32u + l * 8u;
    const float4 x_lo = ggml_ld_x4(x + k0);
    const float4 x_hi = ggml_ld_x4(x + k0 + 4u);
    a0 += ggml_dot8_x1(ggml_type, w0, b32, l, tg_lut, tg_signs, x_lo, x_hi);
    if (has_r1) a1 += ggml_dot8_x1(ggml_type, w1, b32, l, tg_lut, tg_signs, x_lo, x_hi);
  }
  a0 = simd_sum(a0);
  if (has_r1) a1 = simd_sum(a1);
  if (lane == 0u) {
    out_row[r0] = m5_bf16_st(a0 * rw);
    if (has_r1) out_row[r0 + 1u] = m5_bf16_st(a1 * rw);
  }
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
  OXIL_GGML_SETUP_LUT(ep.w1_type, tid, 128u);

  const ulong row_b = ggml_row_bytes(ep.w1_type, p.latent_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w1);
  const device ushort* x = latent_in + size_t(t) * size_t(p.latent_dim);
  device ushort* out_row = mid_out + sl * size_t(p.inter_dim);
  m5_ggml_w1_one_slot(ep.w1_type, base, row_b, x, out_row, tgp.x * 32u + sg * 8u,
                      p.inter_dim, p.latent_dim, p.clamp_scale, p.inv_clamp, lane, tg_lut, tg_signs);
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
  OXIL_GGML_SETUP_LUT(ep.w2_type, tid, 128u);

  const ulong row_b = ggml_row_bytes(ep.w2_type, p.inter_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w2);
  const device ushort* x = mid_in + sl * size_t(p.inter_dim);
  device ushort* out_row = slot_out + sl * size_t(p.latent_dim);
  m5_ggml_w2_one_slot(ep.w2_type, base, row_b, x, out_row, topk_weights[sl],
                      tgp.x * 8u + sg * 2u, p.latent_dim, p.inter_dim, lane, tg_lut, tg_signs);
}

// Indirect Grid {ceil(inter_dim / 32), n_active_experts, 1}, TG 128.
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
  OXIL_GGML_SETUP_LUT(ep.w1_type, tid, 128u);

  const uint s0 = active_offsets[tgp.y], s1 = active_offsets[tgp.y + 1u];
  const ulong row_b = ggml_row_bytes(ep.w1_type, p.latent_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w1);

  if (s1 - s0 == 1u) {
    const uint sl = sorted_slots[s0];
    const device ushort* x = latent_in + size_t(sl / p.top_k) * size_t(p.latent_dim);
    device ushort* out_row = mid_out + size_t(sl) * size_t(p.inter_dim);
    m5_ggml_w1_one_slot(ep.w1_type, base, row_b, x, out_row, tgp.x * 32u + sg * 8u,
                        p.inter_dim, p.latent_dim, p.clamp_scale, p.inv_clamp, lane, tg_lut, tg_signs);
    return;
  }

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
        ggml_decode_8(ep.w1_type, w_row, b32, l, tg_lut, tg_signs, w_lo, w_hi);
        const uint k0 = b32 * 32u + l * 8u;
        a0 += dot(w_lo, ggml_ld_x4(xs[0] + k0)) + dot(w_hi, ggml_ld_x4(xs[0] + k0 + 4u));
        if (cnt > 1u) a1 += dot(w_lo, ggml_ld_x4(xs[1] + k0)) + dot(w_hi, ggml_ld_x4(xs[1] + k0 + 4u));
        if (cnt > 2u) a2 += dot(w_lo, ggml_ld_x4(xs[2] + k0)) + dot(w_hi, ggml_ld_x4(xs[2] + k0 + 4u));
        if (cnt > 3u) a3 += dot(w_lo, ggml_ld_x4(xs[3] + k0)) + dot(w_hi, ggml_ld_x4(xs[3] + k0 + 4u));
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
  OXIL_GGML_SETUP_LUT(ep.w2_type, tid, 128u);

  const uint s0 = active_offsets[tgp.y], s1 = active_offsets[tgp.y + 1u];
  const ulong row_b = ggml_row_bytes(ep.w2_type, p.inter_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w2);

  if (s1 - s0 == 1u) {
    const uint sl = sorted_slots[s0];
    const device ushort* x = mid_in + size_t(sl) * size_t(p.inter_dim);
    device ushort* out_row = slot_out + size_t(sl) * size_t(p.latent_dim);
    m5_ggml_w2_one_slot(ep.w2_type, base, row_b, x, out_row, topk_weights[sl],
                        tgp.x * 8u + sg * 2u, p.latent_dim, p.inter_dim, lane, tg_lut, tg_signs);
    return;
  }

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
        ggml_decode_8(ep.w2_type, w_row, b32, l, tg_lut, tg_signs, w_lo, w_hi);
        const uint k0 = b32 * 32u + l * 8u;
        a0 += dot(w_lo, ggml_ld_x4(xs[0] + k0)) + dot(w_hi, ggml_ld_x4(xs[0] + k0 + 4u));
        if (cnt > 1u) a1 += dot(w_lo, ggml_ld_x4(xs[1] + k0)) + dot(w_hi, ggml_ld_x4(xs[1] + k0 + 4u));
        if (cnt > 2u) a2 += dot(w_lo, ggml_ld_x4(xs[2] + k0)) + dot(w_hi, ggml_ld_x4(xs[2] + k0 + 4u));
        if (cnt > 3u) a3 += dot(w_lo, ggml_ld_x4(xs[3] + k0)) + dot(w_hi, ggml_ld_x4(xs[3] + k0 + 4u));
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
)";
  return src;
}

// High-occupancy Grouped M-tile W1 & W2 prefill MMA kernels (`BM=32, BN=64, BK=64`):
// Uses `constant`-cache grids (`0 B` SRAM LUT -> `13.0 KB` total < `16 KB` -> 2 TGs/CU!) +
// compile-time dead-stripped `fixed_type` decode with 2B-aligned `half`/`ushort` + `uchar4` unpack.
inline std::string build_mistral5_moe_ggml_grp_source(int fixed_type = -1) {
  std::string src = build_ggml_dequant_source(fixed_type, /*use_const_lut=*/true);
  src += detail::ggml_moe_common_structs();
  src += R"(
union M5GgmlGrpSmem {
  struct {
    half As[32][68];
    half Bs[64][68];
  } ab;
  float Cs[32][64];
};

inline void m5_ggml_load_as32(
    const device ushort* src,
    const threadgroup uint* batch_row,
    uint nb, uint src_cols, uint kb, uint tid,
    threadgroup half (&As)[32][68]) {
  const uint n_loads = (nb > 24u) ? 512u : ((nb > 16u) ? 384u : ((nb > 8u) ? 256u : 128u));
  for (uint idx = tid; idx < n_loads; idx += 128u) {
    const uint a_r = idx >> 4u;
    const uint a_c = (idx & 15u) << 2u;
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&As[a_r][a_c]);
    if (a_r < nb) {
      const ushort4 v = *reinterpret_cast<const device ushort4*>(
          src + size_t(batch_row[a_r]) * size_t(src_cols) + size_t(kb + a_c));
      *dst = half4(
          metal::clamp(m5_bf16_ld(v.x), -65504.0f, 65504.0f),
          metal::clamp(m5_bf16_ld(v.y), -65504.0f, 65504.0f),
          metal::clamp(m5_bf16_ld(v.z), -65504.0f, 65504.0f),
          metal::clamp(m5_bf16_ld(v.w), -65504.0f, 65504.0f));
    } else {
      *dst = half4(0.0h);
    }
  }
}

inline void m5_ggml_mma_step_32x64(
    threadgroup M5GgmlGrpSmem& smem,
    uint sg_m, uint sg_n, bool ok_m0, bool ok_m1,
    thread simdgroup_float8x8 (&acc)[2][4]) {
  if (!ok_m0) return;
#pragma unroll
  for (uint kk = 0u; kk < 64u; kk += 8u) {
    simdgroup_half8x8 ma0, mb[4];
    simdgroup_load(ma0, &smem.ab.As[sg_m][kk], 68u);
#pragma unroll
    for (uint j = 0u; j < 4u; ++j)
      simdgroup_load(mb[j], &smem.ab.Bs[sg_n + j * 8u][kk], 68u, ulong2(0), true);
#pragma unroll
    for (uint j = 0u; j < 4u; ++j)
      simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
    if (ok_m1) {
      simdgroup_half8x8 ma1;
      simdgroup_load(ma1, &smem.ab.As[sg_m + 8u][kk], 68u);
#pragma unroll
      for (uint j = 0u; j < 4u; ++j)
        simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
    }
  }
}

inline void m5_ggml_unpack16_rowmajor64(
    uint ggml_type, const device uint8_t* base, ulong row_b, uint gn, uint N,
    uint g, uint q, uint r, const threadgroup uint* tg_lut, const threadgroup uchar* tg_signs,
    threadgroup half (&Bs)[64][68]) {
  threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&Bs[r][q << 4u]);
  if (gn >= N) {
    dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
    return;
  }
  const device uint8_t* w_row = base + ulong(gn) * row_b;
  const uint b32 = (g << 1u) + (q >> 1u);
  const uint l0 = (q & 1u) << 1u;
  float4 lo, hi;
  ggml_decode_8(ggml_type, w_row, b32, l0, tg_lut, tg_signs, lo, hi);
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 0 || OXIL_GGML_FIXED_TYPE == 30
  dst[0] = half4(metal::clamp(lo, -65504.0f, 65504.0f));
  dst[1] = half4(metal::clamp(hi, -65504.0f, 65504.0f));
#else
  dst[0] = half4(lo);
  dst[1] = half4(hi);
#endif
  ggml_decode_8(ggml_type, w_row, b32, l0 + 1u, tg_lut, tg_signs, lo, hi);
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 0 || OXIL_GGML_FIXED_TYPE == 30
  dst[2] = half4(metal::clamp(lo, -65504.0f, 65504.0f));
  dst[3] = half4(metal::clamp(hi, -65504.0f, 65504.0f));
#else
  dst[2] = half4(lo);
  dst[3] = half4(hi);
#endif
}

// Grouped M-tile W1 (BM=32, BN=64, BK=64) with 32-bank SRAM LUT.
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

  threadgroup M5GgmlGrpSmem smem;
  threadgroup uint batch_sl[32];
  threadgroup uint batch_row[32];
  if (tid < 32u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_row[tid] = (tid < nb) ? (sl / p.top_k) : 0u;
  }
  OXIL_GGML_SETUP_LUT(ep.w1_type, tid, 128u);
#if OXIL_GGML_LUT_WORDS == 0u
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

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
    m5_ggml_load_as32(latent_in, batch_row, nb, p.latent_dim, g << 6u, tid, smem.ab.As);
    m5_ggml_unpack16_rowmajor64(ep.w1_type, base, row_b, n0 + b_r, p.inter_dim, g, b_q, b_r, tg_lut, tg_signs, smem.ab.Bs);
    m5_ggml_unpack16_rowmajor64(ep.w1_type, base, row_b, n0 + b_r + 32u, p.inter_dim, g, b_q, b_r + 32u, tg_lut, tg_signs, smem.ab.Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m5_ggml_mma_step_32x64(smem, sg_m, sg_n, ok_m0, ok_m1, acc);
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

// Grouped M-tile W2 (BM=32, BN=64, BK=64) with 32-bank SRAM LUT.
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

  threadgroup M5GgmlGrpSmem smem;
  threadgroup uint batch_sl[32];
  threadgroup float batch_rw[32];
  if (tid < 32u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_rw[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
  }
  OXIL_GGML_SETUP_LUT(ep.w2_type, tid, 128u);
#if OXIL_GGML_LUT_WORDS == 0u
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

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
    m5_ggml_load_as32(mid_in, batch_sl, nb, p.inter_dim, g << 6u, tid, smem.ab.As);
    m5_ggml_unpack16_rowmajor64(ep.w2_type, base, row_b, n0 + b_r, p.latent_dim, g, b_q, b_r, tg_lut, tg_signs, smem.ab.Bs);
    m5_ggml_unpack16_rowmajor64(ep.w2_type, base, row_b, n0 + b_r + 32u, p.latent_dim, g, b_q, b_r + 32u, tg_lut, tg_signs, smem.ab.Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m5_ggml_mma_step_32x64(smem, sg_m, sg_n, ok_m0, ok_m1, acc);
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
