#pragma once

#include "mistral5_moe_grouped.hpp"

#include <string>

namespace oxil::metal {

// MLX affine (2/3/4/5/6/8-bit, group_size 32/64/128, BF16 or F16 scales/biases) stacked
// `switch_mlp` experts. One matrix `meta` code = `bits | log2(gs) << 4 | f16 << 8`.
//
// Byte-wise loads only: MLX safetensors payloads carry no alignment guarantee and experts are
// mapped zero-copy. Eight consecutive `bits`-wide elements always span exactly `bits` bytes.
inline constexpr const char* kMistral5AffineUnpackSource = R"(
struct M5AffMat {
  const device uchar* w;
  const device uchar* s;
  const device uchar* b;
  size_t row_bytes;
  size_t groups;
  uint bits;
  uint gs_log2;
  bool f16;
};

inline M5AffMat m5_aff_mat(const device uchar* w, const device uchar* s, const device uchar* b,
                           uint meta, uint cols) {
  M5AffMat m;
  m.w = w; m.s = s; m.b = b;
  m.bits = meta & 15u;
  m.gs_log2 = (meta >> 4u) & 15u;
  m.f16 = ((meta >> 8u) & 1u) != 0u;
  m.row_bytes = size_t(cols >> 3u) * size_t(m.bits);
  m.groups = size_t(cols >> m.gs_log2);
  return m;
}

inline float m5_aff_sb(const device uchar* p, size_t i, bool f16) {
  const ushort v = ushort(uint(p[i * 2u]) | (uint(p[i * 2u + 1u]) << 8u));
  return f16 ? float(as_type<half>(v)) : as_type<float>(uint(v) << 16u);
}

// Dequantized elements `[i8 * 8, i8 * 8 + 8)` of `row`.
inline void m5_aff_row8(thread const M5AffMat& m, uint row, uint i8,
                        thread float4& lo, thread float4& hi) {
  const device uchar* p = m.w + size_t(row) * m.row_bytes + size_t(i8) * size_t(m.bits);
  ulong v = 0ul;
  for (uint k = 0u; k < m.bits; ++k) v |= ulong(p[k]) << (k * 8u);
  const uint mask = (1u << m.bits) - 1u;
  const uint n = m.bits;
  const uint4 a = uint4(uint(v), uint(v >> n), uint(v >> (2u * n)), uint(v >> (3u * n))) & mask;
  const uint4 c = uint4(uint(v >> (4u * n)), uint(v >> (5u * n)),
                        uint(v >> (6u * n)), uint(v >> (7u * n))) & mask;
  const size_t g = size_t(row) * m.groups + size_t((i8 << 3u) >> m.gs_log2);
  const float sc = m5_aff_sb(m.s, g, m.f16);
  const float bi = m5_aff_sb(m.b, g, m.f16);
  lo = fma(float4(a), sc, bi);
  hi = fma(float4(c), sc, bi);
}

// Full-row dot product against BF16 `x`, split across one 32-wide SIMD group.
inline float m5_aff_dot_row(thread const M5AffMat& m, uint row, const device ushort* x,
                            uint cols, uint lane) {
  float acc = 0.0f;
  const uint n8 = cols >> 3u;
  for (uint i = lane; i < n8; i += 32u) {
    float4 lo, hi;
    m5_aff_row8(m, row, i, lo, hi);
    const device ushort4* xp = reinterpret_cast<const device ushort4*>(x + (i << 3u));
    acc += metal::dot(lo, m5_bf16x4_ld(xp[0])) + metal::dot(hi, m5_bf16x4_ld(xp[1]));
  }
  return simd_sum(acc);
}
)";

// Six kernels mirroring the MXFP4 dispatch shapes: slot-parallel (`T = 1`), expert-dedup
// (`T = 2..15`) and grouped M-tile prefill (`T >= 16`). All reuse `M5MoeGrpParams`.
inline std::string build_mistral5_moe_affine_source() {
  std::string src = build_mistral5_moe_grouped_source();
  src += kMistral5AffineUnpackSource;
  src += R"(
struct M5AffExpertPtrs {
  uint64_t w1;
  uint64_t s1;
  uint64_t b1;
  uint64_t w2;
  uint64_t s2;
  uint64_t b2;
  uint meta1;
  uint meta2;
};

inline M5AffMat m5_aff_w1(const device M5AffExpertPtrs& e, uint latent_dim) {
  return m5_aff_mat(reinterpret_cast<const device uchar*>(e.w1),
                    reinterpret_cast<const device uchar*>(e.s1),
                    reinterpret_cast<const device uchar*>(e.b1), e.meta1, latent_dim);
}

inline M5AffMat m5_aff_w2(const device M5AffExpertPtrs& e, uint inter_dim) {
  return m5_aff_mat(reinterpret_cast<const device uchar*>(e.w2),
                    reinterpret_cast<const device uchar*>(e.s2),
                    reinterpret_cast<const device uchar*>(e.b2), e.meta2, inter_dim);
}

// Grid {ceil(inter_dim / 32), top_k, T}, TG 128 (4 SGs x 8 rows).
kernel void oxil_m5_moe_w1_aff(
    const device ushort* latent_in [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device M5AffExpertPtrs* eptrs [[buffer(2)]],
    device ushort* mid_out [[buffer(3)]],
    constant M5MoeGrpParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint slot = tgp.y, t = tgp.z;
  if (slot >= p.top_k || t >= p.T) return;
  const size_t sl = size_t(t) * size_t(p.top_k) + slot;
  const M5AffMat m = m5_aff_w1(eptrs[topk_ids[sl]], p.latent_dim);
  const device ushort* x = latent_in + size_t(t) * size_t(p.latent_dim);
  for (uint i = 0u; i < 8u; ++i) {
    const uint r = tgp.x * 32u + sg * 8u + i;
    if (r >= p.inter_dim) return;
    const float v = m5_aff_dot_row(m, r, x, p.latent_dim, lane);
    if (lane == 0u) {
      mid_out[sl * size_t(p.inter_dim) + r] =
          m5_bf16_st(m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp));
    }
  }
}

// Grid {ceil(latent_dim / 8), top_k, T}, TG 128 (4 SGs x 2 rows) -> weighted `slot_out`.
kernel void oxil_m5_moe_w2_aff_par(
    const device ushort* mid_in [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device M5AffExpertPtrs* eptrs [[buffer(3)]],
    device ushort* slot_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint slot = tgp.y, t = tgp.z;
  if (slot >= p.top_k || t >= p.T) return;
  const size_t sl = size_t(t) * size_t(p.top_k) + slot;
  const M5AffMat m = m5_aff_w2(eptrs[topk_ids[sl]], p.inter_dim);
  const device ushort* x = mid_in + sl * size_t(p.inter_dim);
  for (uint i = 0u; i < 2u; ++i) {
    const uint r = tgp.x * 8u + sg * 2u + i;
    if (r >= p.latent_dim) return;
    const float v = m5_aff_dot_row(m, r, x, p.inter_dim, lane);
    if (lane == 0u) slot_out[sl * size_t(p.latent_dim) + r] = m5_bf16_st(v * topk_weights[sl]);
  }
}

// Indirect Grid {ceil(inter_dim / 32), n_active_experts, 1}, TG 128.
kernel void oxil_m5_moe_w1_aff_dedup(
    const device ushort* latent_in [[buffer(0)]],
    const device uint* active_eids [[buffer(1)]],
    const device uint* active_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5AffExpertPtrs* eptrs [[buffer(4)]],
    device ushort* mid_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const M5AffMat m = m5_aff_w1(eptrs[active_eids[tgp.y]], p.latent_dim);
  const uint s0 = active_offsets[tgp.y], s1 = active_offsets[tgp.y + 1u];
  for (uint i = 0u; i < 8u; ++i) {
    const uint r = tgp.x * 32u + sg * 8u + i;
    if (r >= p.inter_dim) return;
    for (uint b = s0; b < s1; ++b) {
      const uint sl = sorted_slots[b];
      const device ushort* x = latent_in + size_t(sl / p.top_k) * size_t(p.latent_dim);
      const float v = m5_aff_dot_row(m, r, x, p.latent_dim, lane);
      if (lane == 0u) {
        mid_out[size_t(sl) * size_t(p.inter_dim) + r] =
            m5_bf16_st(m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp));
      }
    }
  }
}

// Indirect Grid {ceil(latent_dim / 8), n_active_experts, 1}, TG 128.
kernel void oxil_m5_moe_w2_aff_dedup(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* active_eids [[buffer(2)]],
    const device uint* active_offsets [[buffer(3)]],
    const device uint* sorted_slots [[buffer(4)]],
    const device M5AffExpertPtrs* eptrs [[buffer(5)]],
    device ushort* slot_out [[buffer(6)]],
    constant M5MoeGrpParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const M5AffMat m = m5_aff_w2(eptrs[active_eids[tgp.y]], p.inter_dim);
  const uint s0 = active_offsets[tgp.y], s1 = active_offsets[tgp.y + 1u];
  for (uint i = 0u; i < 2u; ++i) {
    const uint r = tgp.x * 8u + sg * 2u + i;
    if (r >= p.latent_dim) return;
    for (uint b = s0; b < s1; ++b) {
      const uint sl = sorted_slots[b];
      const float v = m5_aff_dot_row(m, r, mid_in + size_t(sl) * size_t(p.inter_dim),
                                     p.inter_dim, lane);
      if (lane == 0u) {
        slot_out[size_t(sl) * size_t(p.latent_dim) + r] = m5_bf16_st(v * topk_weights[sl]);
      }
    }
  }
}

// Unpack 16 affine weights (`k0 = g * 64 + q * 16`) into `Bs[r][q * 16 ..]`.
inline void m5_aff_unpack16_rowmajor64(
    thread const M5AffMat& m, uint gn, uint N, uint g, uint q, uint r,
    threadgroup half (&Bs)[64][72]) {
  threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&Bs[r][q << 4u]);
  if (gn >= N) {
    dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
    return;
  }
  const uint i8 = (g << 3u) + (q << 1u);
  float4 lo, hi;
  m5_aff_row8(m, gn, i8, lo, hi);
  dst[0] = half4(metal::clamp(lo, -65504.0f, 65504.0f));
  dst[1] = half4(metal::clamp(hi, -65504.0f, 65504.0f));
  m5_aff_row8(m, gn, i8 + 1u, lo, hi);
  dst[2] = half4(metal::clamp(lo, -65504.0f, 65504.0f));
  dst[3] = half4(metal::clamp(hi, -65504.0f, 65504.0f));
}

// Grouped M-tile W1/W2 (BM=32, BN=64, BK=64); same indirect layout as the MXFP4 `_grp` kernels.
kernel void oxil_m5_moe_w1_aff_grp(
    const device ushort* latent_in [[buffer(0)]],
    const device uint2* tile_descs [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5AffExpertPtrs* eptrs [[buffer(3)]],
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

  threadgroup M5MoeGrpSmem smem;
  threadgroup uint batch_sl[32];
  threadgroup uint batch_row[32];
  if (tid < 32u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_row[tid] = (tid < nb) ? (sl / p.top_k) : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const M5AffMat m = m5_aff_w1(eptrs[td.x], p.latent_dim);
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
    m5_aff_unpack16_rowmajor64(m, n0 + b_r, p.inter_dim, g, b_q, b_r, smem.ab.Bs);
    m5_aff_unpack16_rowmajor64(m, n0 + b_r + 32u, p.inter_dim, g, b_q, b_r + 32u, smem.ab.Bs);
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

kernel void oxil_m5_moe_w2_aff_grp(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5AffExpertPtrs* eptrs [[buffer(4)]],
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

  threadgroup M5MoeGrpSmem smem;
  threadgroup uint batch_sl[32];
  threadgroup float batch_rw[32];
  if (tid < 32u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_rw[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const M5AffMat m = m5_aff_w2(eptrs[td.x], p.inter_dim);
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
    m5_aff_unpack16_rowmajor64(m, n0 + b_r, p.latent_dim, g, b_q, b_r, smem.ab.Bs);
    m5_aff_unpack16_rowmajor64(m, n0 + b_r + 32u, p.latent_dim, g, b_q, b_r + 32u, smem.ab.Bs);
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
