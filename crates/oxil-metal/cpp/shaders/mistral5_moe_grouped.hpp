#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// High-throughput `simdgroup_matrix` Grouped Shortcut Latent MoE prefill kernels (`T >= 16`).
// Tile: BM=16 slots/expert, BN=64 output rows (2x wider than BN=32 -> halves `As` traffic & TGs!),
// BK=64 (1 Q3 group or 2 MXFP4 blocks), 4 SGs (128 threads, each SG owns 2 N-tiles = 16 rows).
// Union overlays `Cs[16][64]` (4 KB) onto `As[16][72] + Bs[64][72]` = 11.5 KB < 16 KB -> 2 TGs/core!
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
  uint pad0;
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
    half As[16][72];
    half Bs[64][72];
  } ab;
  float Cs[16][64];
};

// Bucket `T * top_k` router slots by expert ID -> `expert_offsets[513]` & `sorted_slots[T*top_k]`.
// Grid: {1, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_moe_bucket_slots(
    const device uint* topk_ids [[buffer(0)]],
    device uint* expert_offsets [[buffer(1)]],
    device uint* sorted_slots [[buffer(2)]],
    constant M5MoeGrpParams& p [[buffer(3)]],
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
    uint run = 0u;
    for (uint e = 0u; e < p.num_experts; ++e) {
      const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      expert_offsets[e] = run;
      atomic_store_explicit(&cur[e], run, memory_order_relaxed);
      run += c;
    }
    expert_offsets[p.num_experts] = run;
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
  dst[0] = half4(fma(float(w24_0 & 7u), sc, bi), fma(float((w24_0 >> 3u) & 7u), sc, bi),
                 fma(float((w24_0 >> 6u) & 7u), sc, bi), fma(float((w24_0 >> 9u) & 7u), sc, bi));
  dst[1] = half4(fma(float((w24_0 >> 12u) & 7u), sc, bi), fma(float((w24_0 >> 15u) & 7u), sc, bi),
                 fma(float((w24_0 >> 18u) & 7u), sc, bi), fma(float((w24_0 >> 21u) & 7u), sc, bi));
  dst[2] = half4(fma(float(w24_1 & 7u), sc, bi), fma(float((w24_1 >> 3u) & 7u), sc, bi),
                 fma(float((w24_1 >> 6u) & 7u), sc, bi), fma(float((w24_1 >> 9u) & 7u), sc, bi));
  dst[3] = half4(fma(float((w24_1 >> 12u) & 7u), sc, bi), fma(float((w24_1 >> 15u) & 7u), sc, bi),
                 fma(float((w24_1 >> 18u) & 7u), sc, bi), fma(float((w24_1 >> 21u) & 7u), sc, bi));
}

// Helper: unpack 16 MXFP4 weights row-major into `Bs[r][q*16..q*16+15]` via vectorized `half4` stores!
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
  const device uchar4* wp = reinterpret_cast<const device uchar4*>(w + byte_off);
  const uchar4 p0 = wp[0], p1 = wp[1];
  dst[0] = half4(kM5Fp4Lut[p0.x & 15u] * sc, kM5Fp4Lut[p0.x >> 4u] * sc,
                 kM5Fp4Lut[p0.y & 15u] * sc, kM5Fp4Lut[p0.y >> 4u] * sc);
  dst[1] = half4(kM5Fp4Lut[p0.z & 15u] * sc, kM5Fp4Lut[p0.z >> 4u] * sc,
                 kM5Fp4Lut[p0.w & 15u] * sc, kM5Fp4Lut[p0.w >> 4u] * sc);
  dst[2] = half4(kM5Fp4Lut[p1.x & 15u] * sc, kM5Fp4Lut[p1.x >> 4u] * sc,
                 kM5Fp4Lut[p1.y & 15u] * sc, kM5Fp4Lut[p1.y >> 4u] * sc);
  dst[3] = half4(kM5Fp4Lut[p1.z & 15u] * sc, kM5Fp4Lut[p1.z >> 4u] * sc,
                 kM5Fp4Lut[p1.w & 15u] * sc, kM5Fp4Lut[p1.w >> 4u] * sc);
}

// Helper: load `nb` rows into `As[16][72]` via vectorized `half4` stores.
inline void m5_load_as16(
    const device ushort* src,
    const threadgroup uint* batch_sl,
    uint nb, uint src_cols, uint kb, uint div_topk, uint tid,
    threadgroup half (&As)[16][72]) {
  const uint n_loads = (nb > 8u) ? 256u : 128u;
  for (uint idx = tid; idx < n_loads; idx += 128u) {
    const uint a_r = idx >> 4u;
    const uint a_c = (idx & 15u) << 2u;
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&As[a_r][a_c]);
    if (a_r < nb) {
      const uint sl = batch_sl[a_r];
      const uint row = (div_topk != 0u) ? (sl / div_topk) : sl;
      const ushort4 v = *reinterpret_cast<const device ushort4*>(
          src + size_t(row) * size_t(src_cols) + size_t(kb + a_c));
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

// Grouped MMA Q3 W1 (`768 -> 4096`) + clamped_relu2: BM=16, BN=64, BK=64.
// Grid: {ceil(inter_dim / 64), 512, 1}, TG: {128, 1, 1}.
kernel void oxil_m5_moe_w1_q3_grp(
    const device ushort* latent_in [[buffer(0)]],
    const device uint* expert_offsets [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5Q3GrpPtrs* eptrs [[buffer(3)]],
    device ushort* mid_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint eid = tgp.y;
  const uint s0 = expert_offsets[eid];
  const uint s1 = expert_offsets[eid + 1u];
  const uint n0 = tgp.x * 64u;
  if (s0 >= s1 || n0 >= p.inter_dim) return;

  threadgroup M5MoeGrpSmem smem;
  threadgroup uint batch_sl[16];

  const M5Q3GrpPtrs ep = eptrs[eid];
  const device uint* wq = reinterpret_cast<const device uint*>(ep.w1_q);
  const device ushort* ws = reinterpret_cast<const device ushort*>(ep.w1_s);
  const device ushort* wb = reinterpret_cast<const device ushort*>(ep.w1_b);
  const uint n_groups = p.latent_dim >> 6u;
  const uint sg_n = sg * 16u;
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;

  for (uint b = s0; b < s1; b += 16u) {
    const uint nb = metal::min(16u, s1 - b);
    const bool has_hi = (nb > 8u);
    if (tid < 16u) batch_sl[tid] = (tid < nb) ? sorted_slots[b + tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0u; g < n_groups; ++g) {
      m5_load_as16(latent_in, batch_sl, nb, p.latent_dim, g << 6u, p.top_k, tid, smem.ab.As);
      m5_q3_unpack16_rowmajor64(wq, ws, wb, n0 + b_r, p.inter_dim, n_groups, g, b_q, b_r, smem.ab.Bs);
      m5_q3_unpack16_rowmajor64(wq, ws, wb, n0 + b_r + 32u, p.inter_dim, n_groups, g, b_q, b_r + 32u, smem.ab.Bs);
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_half8x8 ma0, mb0, mb1;
        simdgroup_load(ma0, &smem.ab.As[0][kk], 72u);
        simdgroup_load(mb0, &smem.ab.Bs[sg_n][kk], 72u, ulong2(0), true);
        simdgroup_load(mb1, &smem.ab.Bs[sg_n + 8u][kk], 72u, ulong2(0), true);
        simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
        simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
        if (has_hi) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &smem.ab.As[8][kk], 72u);
          simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
          simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &smem.Cs[0][sg_n], 64u);
    simdgroup_store(acc01, &smem.Cs[0][sg_n + 8u], 64u);
    if (has_hi) {
      simdgroup_store(acc10, &smem.Cs[8][sg_n], 64u);
      simdgroup_store(acc11, &smem.Cs[8][sg_n + 8u], 64u);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Grouped MMA MXFP4 W1 (`768 -> 4096`) + clamped_relu2: BM=16, BN=64, BK=64.
kernel void oxil_m5_moe_w1_mxfp4_grp(
    const device ushort* latent_in [[buffer(0)]],
    const device uint* expert_offsets [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5Mxfp4GrpPtrs* eptrs [[buffer(3)]],
    device ushort* mid_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint eid = tgp.y;
  const uint s0 = expert_offsets[eid];
  const uint s1 = expert_offsets[eid + 1u];
  const uint n0 = tgp.x * 64u;
  if (s0 >= s1 || n0 >= p.inter_dim) return;

  threadgroup M5MoeGrpSmem smem;
  threadgroup uint batch_sl[16];

  const M5Mxfp4GrpPtrs ep = eptrs[eid];
  const device uint8_t* w1 = reinterpret_cast<const device uint8_t*>(ep.w1);
  const device uint8_t* s1p = reinterpret_cast<const device uint8_t*>(ep.s1);
  const uint n_chunks = p.latent_dim >> 6u;
  const uint sg_n = sg * 16u;
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;

  for (uint b = s0; b < s1; b += 16u) {
    const uint nb = metal::min(16u, s1 - b);
    const bool has_hi = (nb > 8u);
    if (tid < 16u) batch_sl[tid] = (tid < nb) ? sorted_slots[b + tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0u; g < n_chunks; ++g) {
      m5_load_as16(latent_in, batch_sl, nb, p.latent_dim, g << 6u, p.top_k, tid, smem.ab.As);
      m5_mxfp4_unpack16_rowmajor64(w1, s1p, n0 + b_r, p.inter_dim, p.latent_dim, g, b_q, b_r, smem.ab.Bs);
      m5_mxfp4_unpack16_rowmajor64(w1, s1p, n0 + b_r + 32u, p.inter_dim, p.latent_dim, g, b_q, b_r + 32u, smem.ab.Bs);
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_half8x8 ma0, mb0, mb1;
        simdgroup_load(ma0, &smem.ab.As[0][kk], 72u);
        simdgroup_load(mb0, &smem.ab.Bs[sg_n][kk], 72u, ulong2(0), true);
        simdgroup_load(mb1, &smem.ab.Bs[sg_n + 8u][kk], 72u, ulong2(0), true);
        simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
        simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
        if (has_hi) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &smem.ab.As[8][kk], 72u);
          simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
          simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &smem.Cs[0][sg_n], 64u);
    simdgroup_store(acc01, &smem.Cs[0][sg_n + 8u], 64u);
    if (has_hi) {
      simdgroup_store(acc10, &smem.Cs[8][sg_n], 64u);
      simdgroup_store(acc11, &smem.Cs[8][sg_n + 8u], 64u);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Grouped MMA Q3 W2 (`4096 -> 768`): BM=16, BN=64, BK=64.
// Grid: {ceil(latent_dim / 64), 512, 1}, TG: {128, 1, 1}.
kernel void oxil_m5_moe_w2_q3_grp(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* expert_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5Q3GrpPtrs* eptrs [[buffer(4)]],
    device ushort* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint eid = tgp.y;
  const uint s0 = expert_offsets[eid];
  const uint s1 = expert_offsets[eid + 1u];
  const uint n0 = tgp.x * 64u;
  if (s0 >= s1 || n0 >= p.latent_dim) return;

  threadgroup M5MoeGrpSmem smem;
  threadgroup uint batch_sl[16];
  threadgroup float batch_rw[16];

  const M5Q3GrpPtrs ep = eptrs[eid];
  const device uint* wq = reinterpret_cast<const device uint*>(ep.w2_q);
  const device ushort* ws = reinterpret_cast<const device ushort*>(ep.w2_s);
  const device ushort* wb = reinterpret_cast<const device ushort*>(ep.w2_b);
  const uint n_groups = p.inter_dim >> 6u;
  const uint sg_n = sg * 16u;
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;

  for (uint b = s0; b < s1; b += 16u) {
    const uint nb = metal::min(16u, s1 - b);
    const bool has_hi = (nb > 8u);
    if (tid < 16u) {
      const uint sl = (tid < nb) ? sorted_slots[b + tid] : 0u;
      batch_sl[tid] = sl;
      batch_rw[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0u; g < n_groups; ++g) {
      m5_load_as16(mid_in, batch_sl, nb, p.inter_dim, g << 6u, 0u, tid, smem.ab.As);
      m5_q3_unpack16_rowmajor64(wq, ws, wb, n0 + b_r, p.latent_dim, n_groups, g, b_q, b_r, smem.ab.Bs);
      m5_q3_unpack16_rowmajor64(wq, ws, wb, n0 + b_r + 32u, p.latent_dim, n_groups, g, b_q, b_r + 32u, smem.ab.Bs);
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_half8x8 ma0, mb0, mb1;
        simdgroup_load(ma0, &smem.ab.As[0][kk], 72u);
        simdgroup_load(mb0, &smem.ab.Bs[sg_n][kk], 72u, ulong2(0), true);
        simdgroup_load(mb1, &smem.ab.Bs[sg_n + 8u][kk], 72u, ulong2(0), true);
        simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
        simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
        if (has_hi) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &smem.ab.As[8][kk], 72u);
          simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
          simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &smem.Cs[0][sg_n], 64u);
    simdgroup_store(acc01, &smem.Cs[0][sg_n + 8u], 64u);
    if (has_hi) {
      simdgroup_store(acc10, &smem.Cs[8][sg_n], 64u);
      simdgroup_store(acc11, &smem.Cs[8][sg_n + 8u], 64u);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Grouped MMA MXFP4 W2 (`4096 -> 768`): BM=16, BN=64, BK=64.
kernel void oxil_m5_moe_w2_mxfp4_grp(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* expert_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5Mxfp4GrpPtrs* eptrs [[buffer(4)]],
    device ushort* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint eid = tgp.y;
  const uint s0 = expert_offsets[eid];
  const uint s1 = expert_offsets[eid + 1u];
  const uint n0 = tgp.x * 64u;
  if (s0 >= s1 || n0 >= p.latent_dim) return;

  threadgroup M5MoeGrpSmem smem;
  threadgroup uint batch_sl[16];
  threadgroup float batch_rw[16];

  const M5Mxfp4GrpPtrs ep = eptrs[eid];
  const device uint8_t* w2 = reinterpret_cast<const device uint8_t*>(ep.w2);
  const device uint8_t* s2 = reinterpret_cast<const device uint8_t*>(ep.s2);
  const uint n_chunks = p.inter_dim >> 6u;
  const uint sg_n = sg * 16u;
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;

  for (uint b = s0; b < s1; b += 16u) {
    const uint nb = metal::min(16u, s1 - b);
    const bool has_hi = (nb > 8u);
    if (tid < 16u) {
      const uint sl = (tid < nb) ? sorted_slots[b + tid] : 0u;
      batch_sl[tid] = sl;
      batch_rw[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = 0u; g < n_chunks; ++g) {
      m5_load_as16(mid_in, batch_sl, nb, p.inter_dim, g << 6u, 0u, tid, smem.ab.As);
      m5_mxfp4_unpack16_rowmajor64(w2, s2, n0 + b_r, p.latent_dim, p.inter_dim, g, b_q, b_r, smem.ab.Bs);
      m5_mxfp4_unpack16_rowmajor64(w2, s2, n0 + b_r + 32u, p.latent_dim, p.inter_dim, g, b_q, b_r + 32u, smem.ab.Bs);
      threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_half8x8 ma0, mb0, mb1;
        simdgroup_load(ma0, &smem.ab.As[0][kk], 72u);
        simdgroup_load(mb0, &smem.ab.Bs[sg_n][kk], 72u, ulong2(0), true);
        simdgroup_load(mb1, &smem.ab.Bs[sg_n + 8u][kk], 72u, ulong2(0), true);
        simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
        simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
        if (has_hi) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &smem.ab.As[8][kk], 72u);
          simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
          simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &smem.Cs[0][sg_n], 64u);
    simdgroup_store(acc01, &smem.Cs[0][sg_n + 8u], 64u);
    if (has_hi) {
      simdgroup_store(acc10, &smem.Cs[8][sg_n], 64u);
      simdgroup_store(acc11, &smem.Cs[8][sg_n + 8u], 64u);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
