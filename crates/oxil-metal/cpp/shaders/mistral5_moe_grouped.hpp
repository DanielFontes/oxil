#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// High-throughput Flat Indirect M-Tile `simdgroup_matrix` Grouped Shortcut Latent MoE prefill (`T >= 16`).
// Tile: BM=32 slots/tile, BN=64 output rows, BK=64 (1 Q3 group or 2 MXFP4 blocks), 4 SGs (2x2 layout).
// - Eliminates BOTH empty-expert TGs AND hot-expert serial wave-tail stalls via indirect `(eid, b0, nb)` tiles!
// - 2x higher B-weight reuse (`BM=32` vs `16`) halves weight DRAM + dequant ALU!
// - Precomputes `batch_row[32] = sl / top_k` ONCE per TG instead of per-K-step division!
// - Union overlays `Cs[32][64]` (8 KB) onto `As[32][72] + Bs[64][72]` = 13.5 KB < 16 KB -> 2 TGs/core!
inline std::string build_mistral5_moe_grouped_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5MoeGrpParams {
  uint T;
  uint top_k;          // 10
  uint latent_dim;     // 768
  uint inter_dim;      // 4096
  float clamp_scale;   // 16.0
  float inv_clamp;     // 1/16.0
  uint num_experts;    // 512
  uint tile_bm;        // 32 (MMA) or 64 (M5 NAX)
};

struct M5Mxfp4GrpPtrs {
  uint64_t w1;
  uint64_t s1;
  uint64_t w2;
  uint64_t s2;
};

struct M5Q3GrpPtrs {
  uint64_t w1_q;
  uint64_t w1_s;
  uint64_t w1_b;
  uint64_t w2_q;
  uint64_t w2_s;
  uint64_t w2_b;
};

union M5MoeGrpSmem {
  struct {
    half As[32][72];
    half Bs[64][72];
  } ab;
  float Cs[32][64];
};

// Bucket `T * top_k` router slots by expert ID -> flat M-tile descriptors `tile_descs[n_tiles]`
// (`uint2{eid, (b0 << 8) | nb}`), `sorted_slots[T*top_k]`, and 16B-aligned indirect dispatch args!
// Grid: {1, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_moe_bucket_slots(
    const device uint* topk_ids [[buffer(0)]],
    device uint2* tile_descs [[buffer(1)]],
    device uint* sorted_slots [[buffer(2)]],
    device uint* ind_args [[buffer(3)]],
    constant M5MoeGrpParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint cnt[512];
  threadgroup atomic_uint cur[512];
  const uint n_slots = p.T * p.top_k;
  for (uint e = tid; e < p.num_experts; e += 256u) {
    atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < n_slots; i += 256u) {
    const uint eid = topk_ids[i];
    if (eid < p.num_experts) {
      atomic_fetch_add_explicit(&cnt[eid], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const uint bm = (p.tile_bm > 0u) ? p.tile_bm : 32u;
    uint run = 0u;
    uint n_tiles = 0u;
    for (uint e = 0u; e < p.num_experts; ++e) {
      const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      atomic_store_explicit(&cur[e], run, memory_order_relaxed);
      for (uint off = 0u; off < c; off += bm) {
        const uint nb = metal::min(bm, c - off);
        tile_descs[n_tiles++] = uint2(e, ((run + off) << 8u) | nb);
      }
      run += c;
    }
    // [0] off 0:  W1 {ceil(inter_dim / 64), n_tiles, 1}
    ind_args[0] = (p.inter_dim + 63u) / 64u;
    ind_args[1] = n_tiles;
    ind_args[2] = 1u;
    ind_args[3] = 0u;
    // [1] off 16: W2 {ceil(latent_dim / 64), n_tiles, 1}
    ind_args[4] = (p.latent_dim + 63u) / 64u;
    ind_args[5] = n_tiles;
    ind_args[6] = 1u;
    ind_args[7] = 0u;
    // [2] off 32: FITQ NAX W1 {inter_dim / 128, n_tiles, 1}
    ind_args[8]  = p.inter_dim / 128u;
    ind_args[9]  = n_tiles;
    ind_args[10] = 1u;
    ind_args[11] = 0u;
    // [3] off 48: FITQ NAX W2 {latent_dim / 128, n_tiles, 1}
    ind_args[12] = p.latent_dim / 128u;
    ind_args[13] = n_tiles;
    ind_args[14] = 1u;
    ind_args[15] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < n_slots; i += 256u) {
    const uint eid = topk_ids[i];
    if (eid < p.num_experts) {
      const uint pos = atomic_fetch_add_explicit(&cur[eid], 1u, memory_order_relaxed);
      sorted_slots[pos] = i;
    }
  }
}

// Helper: unpack 16 Q3 weights row-major into `Bs[r][q*16..q*16+15]` via vectorized `half4` stores!
inline void m5_q3_unpack16_rowmajor64(
    const device uint* wq,
    const device ushort* ws,
    const device ushort* wb,
    uint gn, uint N, uint n_groups, uint g, uint q, uint r,
    threadgroup half (&Bs)[64][72]) {
  threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&Bs[r][q << 4u]);
  if (gn >= N) {
    dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
    return;
  }
  const float sc = m5_bf16_ld(ws[size_t(gn) * size_t(n_groups) + size_t(g)]);
  const float bi = m5_bf16_ld(wb[size_t(gn) * size_t(n_groups) + size_t(g)]);
  const uint q_half = q >> 1u;
  const uint q_sub = q & 1u;
  const device uint* u = wq + (size_t(gn) * size_t(n_groups) * 2u + size_t(g * 2u + q_half)) * 3u;
  uint w24_0, w24_1;
  if (q_sub == 0u) {
    const uint u0 = u[0], u1 = u[1];
    w24_0 = u0;
    w24_1 = (u0 >> 24u) | ((u1 & 0xFFFFu) << 8u);
  } else {
    const uint u1 = u[1], u2 = u[2];
    w24_0 = (u1 >> 16u) | ((u2 & 0xFFu) << 16u);
    w24_1 = u2 >> 8u;
  }
  dst[0] = half4(fma(float4(uint4(w24_0 & 7u, (w24_0 >> 3u) & 7u, (w24_0 >> 6u) & 7u, (w24_0 >> 9u) & 7u)), sc, bi));
  dst[1] = half4(fma(float4(uint4((w24_0 >> 12u) & 7u, (w24_0 >> 15u) & 7u, (w24_0 >> 18u) & 7u, (w24_0 >> 21u) & 7u)), sc, bi));
  dst[2] = half4(fma(float4(uint4(w24_1 & 7u, (w24_1 >> 3u) & 7u, (w24_1 >> 6u) & 7u, (w24_1 >> 9u) & 7u)), sc, bi));
  dst[3] = half4(fma(float4(uint4((w24_1 >> 12u) & 7u, (w24_1 >> 15u) & 7u, (w24_1 >> 18u) & 7u, (w24_1 >> 21u) & 7u)), sc, bi));
}

// Branchless SIMD4 FP4 E2M1 -> FP16 decode (ZERO constant-memory LUT serialization!).
inline half4 m5_e2m1_x4_h4_grp(uint16_t packed) {
  const ushort4 n = ushort4(packed & 15u, (packed >> 4u) & 15u, (packed >> 8u) & 15u, (packed >> 12u) & 15u);
  const ushort4 s = (n & 8u) << 12u;
  const ushort4 m = n & 7u;
  const ushort4 h_ge2 = ushort4(0x3800u) + (m << 9u);
  const ushort4 h_lt2 = select(ushort4(0u), ushort4(0x3800u), m == 1u);
  return as_type<half4>(s | select(h_ge2, h_lt2, m < 2u));
}

// Helper: unpack 16 MXFP4 weights row-major into `Bs[r][q*16..q*16+15]` via branchless SIMD4 E2M1!
inline void m5_mxfp4_unpack16_rowmajor64(
    const device uint8_t* w,
    const device uint8_t* s,
    uint gn, uint N, uint cols, uint g, uint q, uint r,
    threadgroup half (&Bs)[64][72]) {
  threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&Bs[r][q << 4u]);
  if (gn >= N) {
    dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
    return;
  }
  const uint n_blocks = cols >> 5u;
  const uint blk = (g << 1u) + (q >> 1u);
  const float sc = m5_ue8m0(s[size_t(gn) * size_t(n_blocks) + size_t(blk)]);
  const size_t byte_off = size_t(gn) * size_t(cols >> 1u) + size_t(g << 5u) + size_t(q << 3u);
  const uchar4 p0 = m5_ld_uchar4_safe(w + byte_off), p1 = m5_ld_uchar4_safe(w + byte_off + 4u);
  const uint u0 = as_type<uint>(p0), u1 = as_type<uint>(p1);
  dst[0] = half4(float4(m5_e2m1_x4_h4_grp(uint16_t(u0 & 0xFFFFu))) * sc);
  dst[1] = half4(float4(m5_e2m1_x4_h4_grp(uint16_t(u0 >> 16u))) * sc);
  dst[2] = half4(float4(m5_e2m1_x4_h4_grp(uint16_t(u1 & 0xFFFFu))) * sc);
  dst[3] = half4(float4(m5_e2m1_x4_h4_grp(uint16_t(u1 >> 16u))) * sc);
}

// Helper: load `nb` (<= 32) rows into `As[32][72]` using precomputed `batch_row[32]` (ZERO div!).
inline void m5_load_as32(
    const device ushort* src,
    const threadgroup uint* batch_row,
    uint nb, uint src_cols, uint kb, uint tid,
    threadgroup half (&As)[32][72]) {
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

inline void m5_mma_step_32x64(
    threadgroup M5MoeGrpSmem& smem,
    uint sg_m, uint sg_n, bool ok_m0, bool ok_m1,
    thread simdgroup_float8x8 (&acc)[2][4]) {
  if (!ok_m0) return;
#pragma unroll
  for (uint kk = 0u; kk < 64u; kk += 8u) {
    simdgroup_half8x8 ma0, mb[4];
    simdgroup_load(ma0, &smem.ab.As[sg_m][kk], 72u);
#pragma unroll
    for (uint j = 0u; j < 4u; ++j)
      simdgroup_load(mb[j], &smem.ab.Bs[sg_n + j * 8u][kk], 72u, ulong2(0), true);
#pragma unroll
    for (uint j = 0u; j < 4u; ++j)
      simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
    if (ok_m1) {
      simdgroup_half8x8 ma1;
      simdgroup_load(ma1, &smem.ab.As[sg_m + 8u][kk], 72u);
#pragma unroll
      for (uint j = 0u; j < 4u; ++j)
        simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
    }
  }
}

// Flat Indirect MMA Q3 W1 (`768 -> 4096`) + clamped_relu2: BM=32, BN=64, BK=64.
// Indirect Grid: {ceil(inter_dim / 64), n_tiles, 1}, TG: {128, 1, 1}.
kernel void oxil_m5_moe_w1_q3_grp(
    const device ushort* latent_in [[buffer(0)]],
    const device uint2* tile_descs [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5Q3GrpPtrs* eptrs [[buffer(3)]],
    device ushort* mid_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.inter_dim) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x;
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

  const M5Q3GrpPtrs ep = eptrs[eid];
  const device uint* wq = reinterpret_cast<const device uint*>(ep.w1_q);
  const device ushort* ws = reinterpret_cast<const device ushort*>(ep.w1_s);
  const device ushort* wb = reinterpret_cast<const device ushort*>(ep.w1_b);
  const uint n_groups = p.latent_dim >> 6u;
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

  for (uint g = 0u; g < n_groups; ++g) {
    m5_load_as32(latent_in, batch_row, nb, p.latent_dim, g << 6u, tid, smem.ab.As);
    m5_q3_unpack16_rowmajor64(wq, ws, wb, n0 + b_r, p.inter_dim, n_groups, g, b_q, b_r, smem.ab.Bs);
    m5_q3_unpack16_rowmajor64(wq, ws, wb, n0 + b_r + 32u, p.inter_dim, n_groups, g, b_q, b_r + 32u, smem.ab.Bs);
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

// Flat Indirect MMA MXFP4 W1 (`768 -> 4096`) + clamped_relu2: BM=32, BN=64, BK=64.
kernel void oxil_m5_moe_w1_mxfp4_grp(
    const device ushort* latent_in [[buffer(0)]],
    const device uint2* tile_descs [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5Mxfp4GrpPtrs* eptrs [[buffer(3)]],
    device ushort* mid_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.inter_dim) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x;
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

  const M5Mxfp4GrpPtrs ep = eptrs[eid];
  const device uint8_t* w1 = reinterpret_cast<const device uint8_t*>(ep.w1);
  const device uint8_t* s1p = reinterpret_cast<const device uint8_t*>(ep.s1);
  const uint n_chunks = p.latent_dim >> 6u;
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

  for (uint g = 0u; g < n_chunks; ++g) {
    m5_load_as32(latent_in, batch_row, nb, p.latent_dim, g << 6u, tid, smem.ab.As);
    m5_mxfp4_unpack16_rowmajor64(w1, s1p, n0 + b_r, p.inter_dim, p.latent_dim, g, b_q, b_r, smem.ab.Bs);
    m5_mxfp4_unpack16_rowmajor64(w1, s1p, n0 + b_r + 32u, p.inter_dim, p.latent_dim, g, b_q, b_r + 32u, smem.ab.Bs);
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

// Flat Indirect MMA Q3 W2 (`4096 -> 768`): BM=32, BN=64, BK=64.
// Indirect Grid: {ceil(latent_dim / 64), n_tiles, 1}, TG: {128, 1, 1}.
kernel void oxil_m5_moe_w2_q3_grp(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5Q3GrpPtrs* eptrs [[buffer(4)]],
    device ushort* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.latent_dim) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x;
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

  const M5Q3GrpPtrs ep = eptrs[eid];
  const device uint* wq = reinterpret_cast<const device uint*>(ep.w2_q);
  const device ushort* ws = reinterpret_cast<const device ushort*>(ep.w2_s);
  const device ushort* wb = reinterpret_cast<const device ushort*>(ep.w2_b);
  const uint n_groups = p.inter_dim >> 6u;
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

  for (uint g = 0u; g < n_groups; ++g) {
    m5_load_as32(mid_in, batch_sl, nb, p.inter_dim, g << 6u, tid, smem.ab.As);
    m5_q3_unpack16_rowmajor64(wq, ws, wb, n0 + b_r, p.latent_dim, n_groups, g, b_q, b_r, smem.ab.Bs);
    m5_q3_unpack16_rowmajor64(wq, ws, wb, n0 + b_r + 32u, p.latent_dim, n_groups, g, b_q, b_r + 32u, smem.ab.Bs);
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

// Flat Indirect MMA MXFP4 W2 (`4096 -> 768`): BM=32, BN=64, BK=64.
kernel void oxil_m5_moe_w2_mxfp4_grp(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5Mxfp4GrpPtrs* eptrs [[buffer(4)]],
    device ushort* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.latent_dim) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x;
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

  const M5Mxfp4GrpPtrs ep = eptrs[eid];
  const device uint8_t* w2 = reinterpret_cast<const device uint8_t*>(ep.w2);
  const device uint8_t* s2 = reinterpret_cast<const device uint8_t*>(ep.s2);
  const uint n_chunks = p.inter_dim >> 6u;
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

  for (uint g = 0u; g < n_chunks; ++g) {
    m5_load_as32(mid_in, batch_sl, nb, p.inter_dim, g << 6u, tid, smem.ab.As);
    m5_mxfp4_unpack16_rowmajor64(w2, s2, n0 + b_r, p.latent_dim, p.inter_dim, g, b_q, b_r, smem.ab.Bs);
    m5_mxfp4_unpack16_rowmajor64(w2, s2, n0 + b_r + 32u, p.latent_dim, p.inter_dim, g, b_q, b_r + 32u, smem.ab.Bs);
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

// Deterministic reduction of `slot_out[T, top_k, 768]` -> `routed_out[T, 768]` BF16.
// Grid: {ceil(768/256), T, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_moe_w2_reduce(
    const device ushort* slot_out [[buffer(0)]],
    device ushort* routed_out [[buffer(1)]],
    constant M5MoeGrpParams& p [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint d = tid.x;
  const uint t = tid.y;
  if (d >= p.latent_dim || t >= p.T) return;
  float sum = 0.0f;
  const size_t base = size_t(t) * size_t(p.top_k);
  for (uint k = 0u; k < p.top_k; ++k) {
    sum += m5_bf16_ld(slot_out[(base + k) * size_t(p.latent_dim) + size_t(d)]);
  }
  routed_out[size_t(t) * size_t(p.latent_dim) + size_t(d)] = m5_bf16_st(sum);
}
)";
  return src;
}

}  // namespace oxil::metal
