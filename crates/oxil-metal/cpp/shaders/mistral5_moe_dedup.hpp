#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// Ultra-lean (~28-register, 100% occupancy) GPU expert-deduplicated indirect-dispatch Shortcut MoE
// kernels for BOTH MTP speculative verify (`T = 2..4`) AND Continuous Batching (`B = 2..15`)!
// Chunks slots per unique expert in pairs (`nb <= 2`) with inline scalar `fma` (ZERO `float4`
// weight-unpack arrays, ZERO dynamic thread-local array indexing -> ZERO Apple GPU stack spills!),
// while keeping deterministic `0..9` slot reduction (`oxil_m5_moe_w2_reduce`) for 0-ULP parity!
inline std::string build_mistral5_moe_dedup_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5MoeDedupParams {
  uint T;              // 2..32
  uint top_k;          // 10
  uint latent_dim;     // 768
  uint inter_dim;      // 4096
  float clamp_scale;   // 16.0
  float inv_clamp;     // 1/16.0
  uint num_experts;    // 512
  uint fitq_w2_splitk; // 1, 2, or 4 (used for ind_args[3])
};

struct M5Mxfp4DedupPtrs {
  uint64_t w1;
  uint64_t s1;
  uint64_t w2;
  uint64_t s2;
};

struct M5Q3DedupPtrs {
  uint64_t w1_q;
  uint64_t w1_s;
  uint64_t w1_b;
  uint64_t w2_q;
  uint64_t w2_s;
  uint64_t w2_b;
};

// Compact active-expert bucketer + 16B-aligned indirect dispatch argument generator.
// Grid: {1, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_moe_bucket_compact(
    const device uint* topk_ids [[buffer(0)]],
    device uint* active_eids [[buffer(1)]],
    device uint* active_offsets [[buffer(2)]],
    device uint* sorted_slots [[buffer(3)]],
    device uint* ind_args [[buffer(4)]],
    constant M5MoeDedupParams& p [[buffer(5)]],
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
    uint n_single = 0u;
    uint n_multi = 0u;
    const bool pair_split = (p.T <= 15u && n_slots <= p.num_experts);
    const uint max_c = 4u;
    // Pass 1: emit `c == 1` single-slot experts FIRST into `[0 .. n_single)`.
    for (uint e = 0u; e < p.num_experts; ++e) {
      const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      if (c == 1u) {
        atomic_store_explicit(&cur[e], run, memory_order_relaxed);
        active_eids[n_single] = e;
        active_offsets[n_single] = run;
        ++n_single;
        run += 1u;
      }
    }
    // Pass 2: emit `c >= 2` multi-slot experts into `[n_single .. n_act)` AND mirrored into
    // `[512 .. 512 + n_multi)` / `active_offsets[576 .. 576 + n_multi]` for concurrent FITQ single||multi!
    uint n_act = n_single;
    for (uint e = 0u; e < p.num_experts; ++e) {
      const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      if (c >= 2u) {
        atomic_store_explicit(&cur[e], run, memory_order_relaxed);
        if (pair_split && c > max_c) {
          for (uint off = 0u; off < c; off += max_c) {
            active_eids[n_act] = e;
            active_offsets[n_act] = run + off;
            ++n_act;
            active_eids[512u + n_multi] = e;
            active_offsets[576u + n_multi] = run + off;
            ++n_multi;
          }
        } else {
          active_eids[n_act] = e;
          active_offsets[n_act] = run;
          ++n_act;
          active_eids[512u + n_multi] = e;
          active_offsets[576u + n_multi] = run;
          ++n_multi;
        }
        run += c;
      }
    }
    active_offsets[n_act] = run;
    active_offsets[576u + n_multi] = run;
    // [0] off 0:  Q3/MXFP4 w1_dedup {ceil(inter/32), n_act, 1}
    ind_args[0] = (p.inter_dim + 31u) / 32u;
    ind_args[1] = n_act;
    ind_args[2] = 1u;
    ind_args[3] = 0u;
    // [1] off 16: Q3/MXFP4 w2_dedup {ceil(latent/8), n_act, 1}
    ind_args[4] = (p.latent_dim + 7u) / 8u;
    ind_args[5] = n_act;
    ind_args[6] = 1u;
    ind_args[7] = 0u;
    // [2] off 32: FITQ w1_all {inter/128, n_act, 1}
    ind_args[8]  = p.inter_dim / 128u;
    ind_args[9]  = n_act;
    ind_args[10] = 1u;
    ind_args[11] = 0u;
    // [3] off 48: FITQ w2_all {latent/128, n_act, fitq_w2_splitk}
    const uint w2_sk = (p.fitq_w2_splitk > 0u) ? p.fitq_w2_splitk : 1u;
    ind_args[12] = p.latent_dim / 128u;
    ind_args[13] = n_act;
    ind_args[14] = w2_sk;
    ind_args[15] = 0u;
    // [4] off 64: FITQ w1_single {inter/128, n_single, 1}
    ind_args[16] = p.inter_dim / 128u;
    ind_args[17] = n_single;
    ind_args[18] = 1u;
    ind_args[19] = 0u;
    // [5] off 80: FITQ w1_multi {inter/128, n_multi, 1}
    ind_args[20] = p.inter_dim / 128u;
    ind_args[21] = n_multi;
    ind_args[22] = 1u;
    ind_args[23] = 0u;
    // [6] off 96: FITQ w2_single {latent/128, n_single, w2_sk}
    ind_args[24] = p.latent_dim / 128u;
    ind_args[25] = n_single;
    ind_args[26] = w2_sk;
    ind_args[27] = 0u;
    // [7] off 112: FITQ w2_multi {latent/128, n_multi, w2_sk}
    ind_args[28] = p.latent_dim / 128u;
    ind_args[29] = n_multi;
    ind_args[30] = w2_sk;
    ind_args[31] = 0u;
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

// Inline 28-reg Q3 dual-row dot32 for 1 OR 2 slots (zero float4 weight arrays, zero stack spill!).
inline void m5_q3_dot32_pair_1or2(
    const device uint* ua, const device uint* ub,
    const device ushort4* xp0, const device ushort4* xp1, bool has2,
    float sc0, float bi0, float sc1, float bi1,
    thread float& a0, thread float& b0, thread float& a1, thread float& b1) {
  const uint a0w = ua[0], a1w = ua[1], a2w = ua[2];
  const uint b0w = ub[0], b1w = ub[1], b2w = ub[2];
  const uint wa[4] = {a0w, (a0w >> 24u) | ((a1w & 0xFFFFu) << 8u), (a1w >> 16u) | ((a2w & 0xFFu) << 16u), a2w >> 8u};
  const uint wb[4] = {b0w, (b0w >> 24u) | ((b1w & 0xFFFFu) << 8u), (b1w >> 16u) | ((b2w & 0xFFu) << 16u), b2w >> 8u};
  float q0_0 = 0.0f, q1_0 = 0.0f, xs_0 = 0.0f, q0_1 = 0.0f, q1_1 = 0.0f, xs_1 = 0.0f;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const uint a_lo = wa[j], a_hi = a_lo >> 12u, b_lo = wb[j], b_hi = b_lo >> 12u;
#define M5_Q3_P12(XP, Q0, Q1, XS) { \
      const ushort4 u0 = (XP)[j * 2u], u1 = (XP)[j * 2u + 1u]; \
      const float4 v0 = float4(m5_bf16_ld(u0.x), m5_bf16_ld(u0.y), m5_bf16_ld(u0.z), m5_bf16_ld(u0.w)); \
      const float4 v1 = float4(m5_bf16_ld(u1.x), m5_bf16_ld(u1.y), m5_bf16_ld(u1.z), m5_bf16_ld(u1.w)); \
      const float4 sv = v0 + v1; (XS) += (sv.x + sv.y) + (sv.z + sv.w); \
      const float x0 = v0.x, x1 = v0.y * (1.0f / 8.0f), x2 = v0.z * (1.0f / 64.0f), x3 = v0.w * (1.0f / 512.0f); \
      const float x4 = v1.x, x5 = v1.y * (1.0f / 8.0f), x6 = v1.z * (1.0f / 64.0f), x7 = v1.w * (1.0f / 512.0f); \
      (Q0) += fma(x0, float(a_lo & 0x007u), fma(x1, float(a_lo & 0x038u), fma(x2, float(a_lo & 0x1C0u), x3 * float(a_lo & 0xE00u)))) \
            + fma(x4, float(a_hi & 0x007u), fma(x5, float(a_hi & 0x038u), fma(x6, float(a_hi & 0x1C0u), x7 * float(a_hi & 0xE00u)))); \
      (Q1) += fma(x0, float(b_lo & 0x007u), fma(x1, float(b_lo & 0x038u), fma(x2, float(b_lo & 0x1C0u), x3 * float(b_lo & 0xE00u)))) \
            + fma(x4, float(b_hi & 0x007u), fma(x5, float(b_hi & 0x038u), fma(x6, float(b_hi & 0x1C0u), x7 * float(b_hi & 0xE00u)))); \
    }
    M5_Q3_P12(xp0, q0_0, q1_0, xs_0)
    if (has2) M5_Q3_P12(xp1, q0_1, q1_1, xs_1)
#undef M5_Q3_P12
  }
  a0 = fma(sc0, q0_0, fma(bi0, xs_0, a0)); b0 = fma(sc1, q1_0, fma(bi1, xs_0, b0));
  if (has2) { a1 = fma(sc0, q0_1, fma(bi0, xs_1, a1)); b1 = fma(sc1, q1_1, fma(bi1, xs_1, b1)); }
}

// Inline 28-reg MXFP4 dual-row dot32 for 1 OR 2 slots!
inline void m5_mxfp4_dot32_pair_1or2(
    const device uint8_t* wa,
    const device uint8_t* wb,
    const device ushort4* xp0,
    const device ushort4* xp1,
    bool has2,
    float sca, float scb,
    thread float& a0, thread float& b0,
    thread float& a1, thread float& b1) {
  float sa0 = 0.0f, sb0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const uchar4 qa = m5_ld_uchar4_safe(wa + j * 4u), qb = m5_ld_uchar4_safe(wb + j * 4u);
    const float4 wa0 = float4(kM5Fp4Lut[qa.x & 15u], kM5Fp4Lut[qa.x >> 4u], kM5Fp4Lut[qa.y & 15u], kM5Fp4Lut[qa.y >> 4u]);
    const float4 wa1 = float4(kM5Fp4Lut[qa.z & 15u], kM5Fp4Lut[qa.z >> 4u], kM5Fp4Lut[qa.w & 15u], kM5Fp4Lut[qa.w >> 4u]);
    const float4 wb0 = float4(kM5Fp4Lut[qb.x & 15u], kM5Fp4Lut[qb.x >> 4u], kM5Fp4Lut[qb.y & 15u], kM5Fp4Lut[qb.y >> 4u]);
    const float4 wb1 = float4(kM5Fp4Lut[qb.z & 15u], kM5Fp4Lut[qb.z >> 4u], kM5Fp4Lut[qb.w & 15u], kM5Fp4Lut[qb.w >> 4u]);
    {
      const ushort4 u0 = xp0[j * 2u], u1 = xp0[j * 2u + 1u];
      const float4 x0 = float4(m5_bf16_ld(u0.x), m5_bf16_ld(u0.y), m5_bf16_ld(u0.z), m5_bf16_ld(u0.w));
      const float4 x1 = float4(m5_bf16_ld(u1.x), m5_bf16_ld(u1.y), m5_bf16_ld(u1.z), m5_bf16_ld(u1.w));
      sa0 += metal::dot(wa0, x0) + metal::dot(wa1, x1);
      sb0 += metal::dot(wb0, x0) + metal::dot(wb1, x1);
    }
    if (has2) {
      const ushort4 u0 = xp1[j * 2u], u1 = xp1[j * 2u + 1u];
      const float4 x0 = float4(m5_bf16_ld(u0.x), m5_bf16_ld(u0.y), m5_bf16_ld(u0.z), m5_bf16_ld(u0.w));
      const float4 x1 = float4(m5_bf16_ld(u1.x), m5_bf16_ld(u1.y), m5_bf16_ld(u1.z), m5_bf16_ld(u1.w));
      sa1 += metal::dot(wa0, x0) + metal::dot(wa1, x1);
      sb1 += metal::dot(wb0, x0) + metal::dot(wb1, x1);
    }
  }
  a0 = fma(sa0, sca, a0); b0 = fma(sb0, scb, b0);
  if (has2) { a1 = fma(sa1, sca, a1); b1 = fma(sb1, scb, b1); }
}

// Inline 32-reg Q3 dual-row dot32 for 3 OR 4 slots (1 weight load for up to 4 slots -> 2x less DRAM!).
inline void m5_q3_dot32_pair_3or4(
    const device uint* ua,
    const device uint* ub,
    const device ushort4* xp0,
    const device ushort4* xp1,
    const device ushort4* xp2,
    const device ushort4* xp3,
    bool has4,
    float sc0, float bi0, float sc1, float bi1,
    thread float& a0, thread float& b0,
    thread float& a1, thread float& b1,
    thread float& a2, thread float& b2,
    thread float& a3, thread float& b3) {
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
  float q0_0 = 0.0f, q1_0 = 0.0f, xs_0 = 0.0f;
  float q0_1 = 0.0f, q1_1 = 0.0f, xs_1 = 0.0f;
  float q0_2 = 0.0f, q1_2 = 0.0f, xs_2 = 0.0f;
  float q0_3 = 0.0f, q1_3 = 0.0f, xs_3 = 0.0f;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const uint a_lo = wa[j], a_hi = a_lo >> 12u;
    const uint b_lo = wb[j], b_hi = b_lo >> 12u;
    const float fa0 = float(a_lo & 0x007u), fa1 = float(a_lo & 0x038u), fa2 = float(a_lo & 0x1C0u), fa3 = float(a_lo & 0xE00u);
    const float fa4 = float(a_hi & 0x007u), fa5 = float(a_hi & 0x038u), fa6 = float(a_hi & 0x1C0u), fa7 = float(a_hi & 0xE00u);
    const float fb0 = float(b_lo & 0x007u), fb1 = float(b_lo & 0x038u), fb2 = float(b_lo & 0x1C0u), fb3 = float(b_lo & 0xE00u);
    const float fb4 = float(b_hi & 0x007u), fb5 = float(b_hi & 0x038u), fb6 = float(b_hi & 0x1C0u), fb7 = float(b_hi & 0xE00u);
#define M5_Q3_ACC(XP, Q0, Q1, XS)                                                                  \
    {                                                                                              \
      const ushort4 u0 = (XP)[j * 2u], u1 = (XP)[j * 2u + 1u];                                     \
      const float4 v0 = float4(m5_bf16_ld(u0.x), m5_bf16_ld(u0.y), m5_bf16_ld(u0.z), m5_bf16_ld(u0.w)); \
      const float4 v1 = float4(m5_bf16_ld(u1.x), m5_bf16_ld(u1.y), m5_bf16_ld(u1.z), m5_bf16_ld(u1.w)); \
      const float4 sv = v0 + v1;                                                                   \
      (XS) += (sv.x + sv.y) + (sv.z + sv.w);                                                       \
      const float x0 = v0.x, x1 = v0.y * (1.0f / 8.0f), x2 = v0.z * (1.0f / 64.0f), x3 = v0.w * (1.0f / 512.0f); \
      const float x4 = v1.x, x5 = v1.y * (1.0f / 8.0f), x6 = v1.z * (1.0f / 64.0f), x7 = v1.w * (1.0f / 512.0f); \
      (Q0) += fma(x0, fa0, fma(x1, fa1, fma(x2, fa2, x3 * fa3)))                                   \
            + fma(x4, fa4, fma(x5, fa5, fma(x6, fa6, x7 * fa7)));                                  \
      (Q1) += fma(x0, fb0, fma(x1, fb1, fma(x2, fb2, x3 * fb3)))                                   \
            + fma(x4, fb4, fma(x5, fb5, fma(x6, fb6, x7 * fb7)));                                  \
    }
    M5_Q3_ACC(xp0, q0_0, q1_0, xs_0)
    M5_Q3_ACC(xp1, q0_1, q1_1, xs_1)
    M5_Q3_ACC(xp2, q0_2, q1_2, xs_2)
    if (has4) M5_Q3_ACC(xp3, q0_3, q1_3, xs_3)
#undef M5_Q3_ACC
  }
  a0 = fma(sc0, q0_0, fma(bi0, xs_0, a0)); b0 = fma(sc1, q1_0, fma(bi1, xs_0, b0));
  a1 = fma(sc0, q0_1, fma(bi0, xs_1, a1)); b1 = fma(sc1, q1_1, fma(bi1, xs_1, b1));
  a2 = fma(sc0, q0_2, fma(bi0, xs_2, a2)); b2 = fma(sc1, q1_2, fma(bi1, xs_2, b2));
  if (has4) {
    a3 = fma(sc0, q0_3, fma(bi0, xs_3, a3)); b3 = fma(sc1, q1_3, fma(bi1, xs_3, b3));
  }
}

// Inline 32-reg MXFP4 dual-row dot32 for 3 OR 4 slots!
inline void m5_mxfp4_dot32_pair_3or4(
    const device uint8_t* wa,
    const device uint8_t* wb,
    const device ushort4* xp0,
    const device ushort4* xp1,
    const device ushort4* xp2,
    const device ushort4* xp3,
    bool has4,
    float sca, float scb,
    thread float& a0, thread float& b0,
    thread float& a1, thread float& b1,
    thread float& a2, thread float& b2,
    thread float& a3, thread float& b3) {
  float sa0 = 0.0f, sb0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f;
  float sa2 = 0.0f, sb2 = 0.0f, sa3 = 0.0f, sb3 = 0.0f;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const uchar4 qa = m5_ld_uchar4_safe(wa + j * 4u), qb = m5_ld_uchar4_safe(wb + j * 4u);
    const float4 wa0 = float4(kM5Fp4Lut[qa.x & 15u], kM5Fp4Lut[qa.x >> 4u], kM5Fp4Lut[qa.y & 15u], kM5Fp4Lut[qa.y >> 4u]);
    const float4 wa1 = float4(kM5Fp4Lut[qa.z & 15u], kM5Fp4Lut[qa.z >> 4u], kM5Fp4Lut[qa.w & 15u], kM5Fp4Lut[qa.w >> 4u]);
    const float4 wb0 = float4(kM5Fp4Lut[qb.x & 15u], kM5Fp4Lut[qb.x >> 4u], kM5Fp4Lut[qb.y & 15u], kM5Fp4Lut[qb.y >> 4u]);
    const float4 wb1 = float4(kM5Fp4Lut[qb.z & 15u], kM5Fp4Lut[qb.z >> 4u], kM5Fp4Lut[qb.w & 15u], kM5Fp4Lut[qb.w >> 4u]);
#define M5_FP4_ACC(XP, SA, SB)                                                                     \
    {                                                                                              \
      const ushort4 u0 = (XP)[j * 2u], u1 = (XP)[j * 2u + 1u];                                     \
      const float4 x0 = float4(m5_bf16_ld(u0.x), m5_bf16_ld(u0.y), m5_bf16_ld(u0.z), m5_bf16_ld(u0.w)); \
      const float4 x1 = float4(m5_bf16_ld(u1.x), m5_bf16_ld(u1.y), m5_bf16_ld(u1.z), m5_bf16_ld(u1.w)); \
      (SA) += metal::dot(wa0, x0) + metal::dot(wa1, x1);                                           \
      (SB) += metal::dot(wb0, x0) + metal::dot(wb1, x1);                                           \
    }
    M5_FP4_ACC(xp0, sa0, sb0)
    M5_FP4_ACC(xp1, sa1, sb1)
    M5_FP4_ACC(xp2, sa2, sb2)
    if (has4) M5_FP4_ACC(xp3, sa3, sb3)
#undef M5_FP4_ACC
  }
  a0 = fma(sa0, sca, a0); b0 = fma(sb0, scb, b0);
  a1 = fma(sa1, sca, a1); b1 = fma(sb1, scb, b1);
  a2 = fma(sa2, sca, a2); b2 = fma(sb2, scb, b2);
  if (has4) { a3 = fma(sa3, sca, a3); b3 = fma(sb3, scb, b3); }
}

inline void m5_reduce_store_w1(
    float av, float bv, uint sl, uint r0, uint r1, bool ok1, uint q_lane,
    constant M5MoeDedupParams& p, device ushort* mid_out) {
  av += simd_shuffle_down(av, 4u); bv += simd_shuffle_down(bv, 4u);
  av += simd_shuffle_down(av, 2u); bv += simd_shuffle_down(bv, 2u);
  av += simd_shuffle_down(av, 1u); bv += simd_shuffle_down(bv, 1u);
  if (q_lane == 0u) {
    const size_t base = size_t(sl) * size_t(p.inter_dim);
    mid_out[base + size_t(r0)] = m5_bf16_st(m5_clamped_relu2(av, p.clamp_scale, p.inv_clamp));
    if (ok1) mid_out[base + size_t(r1)] = m5_bf16_st(m5_clamped_relu2(bv, p.clamp_scale, p.inv_clamp));
  }
}

inline void m5_reduce_store_w2(
    float av, float bv, uint sl, uint r0, uint r1, bool ok1, uint lane,
    const device float* topk_weights, constant M5MoeDedupParams& p, device ushort* slot_out) {
  const float s0v = simd_sum(av);
  const float s1v = simd_sum(bv);
  if (lane == 0u) {
    const float rw = topk_weights[sl];
    const size_t base = size_t(sl) * size_t(p.latent_dim);
    slot_out[base + size_t(r0)] = m5_bf16_st(s0v * rw);
    if (ok1) slot_out[base + size_t(r1)] = m5_bf16_st(s1v * rw);
  }
}

// Q3-Mixed Dedup W1 (`768 -> 4096`) + clamped_relu2(16.0): Indirect Grid `{ceil(4096/32), n_act, 1}`, TG `{128,1,1}`.
kernel void oxil_m5_moe_w1_q3_dedup(
    const device ushort* latent_in [[buffer(0)]],
    const device uint* active_eids [[buffer(1)]],
    const device uint* active_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5Q3DedupPtrs* eptrs [[buffer(4)]],
    device ushort* mid_out [[buffer(5)]],
    constant M5MoeDedupParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint q_id = lane >> 3u, q_lane = lane & 7u;
  const uint r0 = tgp.x * 32u + sg * 8u + q_id * 2u;
  const uint r1 = r0 + 1u;
  if (r0 >= p.inter_dim) return;
  const bool ok1 = (r1 < p.inter_dim);
  const uint sr1 = ok1 ? r1 : r0;
  const uint uidx = tgp.y;
  const uint eid = active_eids[uidx];
  const uint s0 = active_offsets[uidx], s1 = active_offsets[uidx + 1u];
  const M5Q3DedupPtrs ep = eptrs[eid];
  const device uint* wq = reinterpret_cast<const device uint*>(ep.w1_q);
  const device ushort* ws = reinterpret_cast<const device ushort*>(ep.w1_s);
  const device ushort* wb = reinterpret_cast<const device ushort*>(ep.w1_b);
  const uint n_groups = p.latent_dim >> 6u;
  const uint n_halves = p.latent_dim >> 5u;

  for (uint b = s0; b < s1; ) {
    const uint rem = s1 - b;
    if (rem <= 2u) {
      const bool has2 = (rem == 2u);
      const uint sl0 = sorted_slots[b];
      const uint sl1 = has2 ? sorted_slots[b + 1u] : sl0;
      const device ushort* x0 = latent_in + size_t(sl0 / p.top_k) * size_t(p.latent_dim);
      const device ushort* x1 = latent_in + size_t(sl1 / p.top_k) * size_t(p.latent_dim);
      float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f;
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
          m5_q3_dot32_pair_1or2(
              ua, ub, reinterpret_cast<const device ushort4*>(x0 + (h << 5u)),
              reinterpret_cast<const device ushort4*>(x1 + (h << 5u)), has2, sc0, bi0, sc1, bi1, a0, b0, a1, b1);
        }
      }
      m5_reduce_store_w1(a0, b0, sl0, r0, r1, ok1, q_lane, p, mid_out);
      if (has2) m5_reduce_store_w1(a1, b1, sl1, r0, r1, ok1, q_lane, p, mid_out);
      b += rem;
    } else {
      const bool has4 = (rem >= 4u);
      const uint sl0 = sorted_slots[b], sl1 = sorted_slots[b + 1u], sl2 = sorted_slots[b + 2u];
      const uint sl3 = has4 ? sorted_slots[b + 3u] : sl2;
      const device ushort* x0 = latent_in + size_t(sl0 / p.top_k) * size_t(p.latent_dim);
      const device ushort* x1 = latent_in + size_t(sl1 / p.top_k) * size_t(p.latent_dim);
      const device ushort* x2 = latent_in + size_t(sl2 / p.top_k) * size_t(p.latent_dim);
      const device ushort* x3 = latent_in + size_t(sl3 / p.top_k) * size_t(p.latent_dim);
      float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, a2 = 0.0f, b2 = 0.0f, a3 = 0.0f, b3 = 0.0f;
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
          m5_q3_dot32_pair_3or4(
              ua, ub, reinterpret_cast<const device ushort4*>(x0 + (h << 5u)),
              reinterpret_cast<const device ushort4*>(x1 + (h << 5u)),
              reinterpret_cast<const device ushort4*>(x2 + (h << 5u)),
              reinterpret_cast<const device ushort4*>(x3 + (h << 5u)),
              has4, sc0, bi0, sc1, bi1, a0, b0, a1, b1, a2, b2, a3, b3);
        }
      }
      m5_reduce_store_w1(a0, b0, sl0, r0, r1, ok1, q_lane, p, mid_out);
      m5_reduce_store_w1(a1, b1, sl1, r0, r1, ok1, q_lane, p, mid_out);
      m5_reduce_store_w1(a2, b2, sl2, r0, r1, ok1, q_lane, p, mid_out);
      if (has4) m5_reduce_store_w1(a3, b3, sl3, r0, r1, ok1, q_lane, p, mid_out);
      b += has4 ? 4u : 3u;
    }
  }
}

// Q3-Mixed Dedup W2 (`4096 -> 768`) -> weighted `slot_out[T*top_k, 768]`: Indirect Grid `{ceil(768/8), n_act, 1}`, TG `{128,1,1}`.
kernel void oxil_m5_moe_w2_q3_dedup(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* active_eids [[buffer(2)]],
    const device uint* active_offsets [[buffer(3)]],
    const device uint* sorted_slots [[buffer(4)]],
    const device M5Q3DedupPtrs* eptrs [[buffer(5)]],
    device ushort* slot_out [[buffer(6)]],
    constant M5MoeDedupParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tgp.x * 4u + sg) * 2u;
  const uint r1 = r0 + 1u;
  if (r0 >= p.latent_dim) return;
  const bool ok1 = (r1 < p.latent_dim);
  const uint sr1 = ok1 ? r1 : r0;
  const uint uidx = tgp.y;
  const uint eid = active_eids[uidx];
  const uint s0 = active_offsets[uidx], s1 = active_offsets[uidx + 1u];
  const M5Q3DedupPtrs ep = eptrs[eid];
  const device uint* wq = reinterpret_cast<const device uint*>(ep.w2_q);
  const device ushort* ws = reinterpret_cast<const device ushort*>(ep.w2_s);
  const device ushort* wb = reinterpret_cast<const device ushort*>(ep.w2_b);
  const uint n_groups = p.inter_dim >> 6u;
  const uint n_halves = p.inter_dim >> 5u;

  for (uint b = s0; b < s1; ) {
    const uint rem = s1 - b;
    if (rem <= 2u) {
      const bool has2 = (rem == 2u);
      const uint sl0 = sorted_slots[b];
      const uint sl1 = has2 ? sorted_slots[b + 1u] : sl0;
      const device ushort* x0 = mid_in + size_t(sl0) * size_t(p.inter_dim);
      const device ushort* x1 = mid_in + size_t(sl1) * size_t(p.inter_dim);
      float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f;
      for (uint h = lane; h < n_halves; h += 32u) {
        const uint grp = h >> 1u;
        const float sc0 = m5_bf16_ld(ws[size_t(r0) * size_t(n_groups) + grp]);
        const float bi0 = m5_bf16_ld(wb[size_t(r0) * size_t(n_groups) + grp]);
        const float sc1 = m5_bf16_ld(ws[size_t(sr1) * size_t(n_groups) + grp]);
        const float bi1 = m5_bf16_ld(wb[size_t(sr1) * size_t(n_groups) + grp]);
        const device uint* ua = wq + (size_t(r0) * size_t(n_halves) + size_t(h)) * 3u;
        const device uint* ub = wq + (size_t(sr1) * size_t(n_halves) + size_t(h)) * 3u;
        m5_q3_dot32_pair_1or2(
            ua, ub, reinterpret_cast<const device ushort4*>(x0 + (h << 5u)),
            reinterpret_cast<const device ushort4*>(x1 + (h << 5u)), has2, sc0, bi0, sc1, bi1, a0, b0, a1, b1);
      }
      m5_reduce_store_w2(a0, b0, sl0, r0, r1, ok1, lane, topk_weights, p, slot_out);
      if (has2) m5_reduce_store_w2(a1, b1, sl1, r0, r1, ok1, lane, topk_weights, p, slot_out);
      b += rem;
    } else {
      const bool has4 = (rem >= 4u);
      const uint sl0 = sorted_slots[b], sl1 = sorted_slots[b + 1u], sl2 = sorted_slots[b + 2u];
      const uint sl3 = has4 ? sorted_slots[b + 3u] : sl2;
      const device ushort* x0 = mid_in + size_t(sl0) * size_t(p.inter_dim);
      const device ushort* x1 = mid_in + size_t(sl1) * size_t(p.inter_dim);
      const device ushort* x2 = mid_in + size_t(sl2) * size_t(p.inter_dim);
      const device ushort* x3 = mid_in + size_t(sl3) * size_t(p.inter_dim);
      float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, a2 = 0.0f, b2 = 0.0f, a3 = 0.0f, b3 = 0.0f;
      for (uint h = lane; h < n_halves; h += 32u) {
        const uint grp = h >> 1u;
        const float sc0 = m5_bf16_ld(ws[size_t(r0) * size_t(n_groups) + grp]);
        const float bi0 = m5_bf16_ld(wb[size_t(r0) * size_t(n_groups) + grp]);
        const float sc1 = m5_bf16_ld(ws[size_t(sr1) * size_t(n_groups) + grp]);
        const float bi1 = m5_bf16_ld(wb[size_t(sr1) * size_t(n_groups) + grp]);
        const device uint* ua = wq + (size_t(r0) * size_t(n_halves) + size_t(h)) * 3u;
        const device uint* ub = wq + (size_t(sr1) * size_t(n_halves) + size_t(h)) * 3u;
        m5_q3_dot32_pair_3or4(
            ua, ub, reinterpret_cast<const device ushort4*>(x0 + (h << 5u)),
            reinterpret_cast<const device ushort4*>(x1 + (h << 5u)),
            reinterpret_cast<const device ushort4*>(x2 + (h << 5u)),
            reinterpret_cast<const device ushort4*>(x3 + (h << 5u)),
            has4, sc0, bi0, sc1, bi1, a0, b0, a1, b1, a2, b2, a3, b3);
      }
      m5_reduce_store_w2(a0, b0, sl0, r0, r1, ok1, lane, topk_weights, p, slot_out);
      m5_reduce_store_w2(a1, b1, sl1, r0, r1, ok1, lane, topk_weights, p, slot_out);
      m5_reduce_store_w2(a2, b2, sl2, r0, r1, ok1, lane, topk_weights, p, slot_out);
      if (has4) m5_reduce_store_w2(a3, b3, sl3, r0, r1, ok1, lane, topk_weights, p, slot_out);
      b += has4 ? 4u : 3u;
    }
  }
}

// MXFP4 Dedup W1 (`768 -> 4096`) + clamped_relu2(16.0): Indirect Grid `{ceil(4096/32), n_act, 1}`, TG `{128,1,1}`.
kernel void oxil_m5_moe_w1_mxfp4_dedup(
    const device ushort* latent_in [[buffer(0)]],
    const device uint* active_eids [[buffer(1)]],
    const device uint* active_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5Mxfp4DedupPtrs* eptrs [[buffer(4)]],
    device ushort* mid_out [[buffer(5)]],
    constant M5MoeDedupParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint q_id = lane >> 3u, q_lane = lane & 7u;
  const uint r0 = tgp.x * 32u + sg * 8u + q_id * 2u;
  const uint r1 = r0 + 1u;
  if (r0 >= p.inter_dim) return;
  const bool ok1 = (r1 < p.inter_dim);
  const uint sr1 = ok1 ? r1 : r0;
  const uint uidx = tgp.y;
  const uint eid = active_eids[uidx];
  const uint s0 = active_offsets[uidx], s1 = active_offsets[uidx + 1u];
  const M5Mxfp4DedupPtrs ep = eptrs[eid];
  const device uint8_t* w1 = reinterpret_cast<const device uint8_t*>(ep.w1);
  const device uint8_t* s1p = reinterpret_cast<const device uint8_t*>(ep.s1);
  const uint n_blocks = p.latent_dim >> 5u;
  const size_t row_w_b = size_t(p.latent_dim >> 1u);

  for (uint b = s0; b < s1; ) {
    const uint rem = s1 - b;
    if (rem <= 2u) {
      const bool has2 = (rem == 2u);
      const uint sl0 = sorted_slots[b];
      const uint sl1 = has2 ? sorted_slots[b + 1u] : sl0;
      const device ushort* x0 = latent_in + size_t(sl0 / p.top_k) * size_t(p.latent_dim);
      const device ushort* x1 = latent_in + size_t(sl1 / p.top_k) * size_t(p.latent_dim);
      float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f;
      for (uint blk_base = 0u; blk_base < n_blocks; blk_base += 8u) {
        const uint blk = blk_base + q_lane;
        if (blk < n_blocks) {
          const float sc0 = m5_ue8m0(s1p[size_t(r0) * size_t(n_blocks) + size_t(blk)]);
          const float sc1 = m5_ue8m0(s1p[size_t(sr1) * size_t(n_blocks) + size_t(blk)]);
          const device uint8_t* wa = w1 + size_t(r0) * row_w_b + size_t(blk << 4u);
          const device uint8_t* wb = w1 + size_t(sr1) * row_w_b + size_t(blk << 4u);
          m5_mxfp4_dot32_pair_1or2(
              wa, wb, reinterpret_cast<const device ushort4*>(x0 + (blk << 5u)),
              reinterpret_cast<const device ushort4*>(x1 + (blk << 5u)), has2, sc0, sc1, a0, b0, a1, b1);
        }
      }
      m5_reduce_store_w1(a0, b0, sl0, r0, r1, ok1, q_lane, p, mid_out);
      if (has2) m5_reduce_store_w1(a1, b1, sl1, r0, r1, ok1, q_lane, p, mid_out);
      b += rem;
    } else {
      const bool has4 = (rem >= 4u);
      const uint sl0 = sorted_slots[b], sl1 = sorted_slots[b + 1u], sl2 = sorted_slots[b + 2u];
      const uint sl3 = has4 ? sorted_slots[b + 3u] : sl2;
      const device ushort* x0 = latent_in + size_t(sl0 / p.top_k) * size_t(p.latent_dim);
      const device ushort* x1 = latent_in + size_t(sl1 / p.top_k) * size_t(p.latent_dim);
      const device ushort* x2 = latent_in + size_t(sl2 / p.top_k) * size_t(p.latent_dim);
      const device ushort* x3 = latent_in + size_t(sl3 / p.top_k) * size_t(p.latent_dim);
      float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, a2 = 0.0f, b2 = 0.0f, a3 = 0.0f, b3 = 0.0f;
      for (uint blk_base = 0u; blk_base < n_blocks; blk_base += 8u) {
        const uint blk = blk_base + q_lane;
        if (blk < n_blocks) {
          const float sc0 = m5_ue8m0(s1p[size_t(r0) * size_t(n_blocks) + size_t(blk)]);
          const float sc1 = m5_ue8m0(s1p[size_t(sr1) * size_t(n_blocks) + size_t(blk)]);
          const device uint8_t* wa = w1 + size_t(r0) * row_w_b + size_t(blk << 4u);
          const device uint8_t* wb = w1 + size_t(sr1) * row_w_b + size_t(blk << 4u);
          m5_mxfp4_dot32_pair_3or4(
              wa, wb, reinterpret_cast<const device ushort4*>(x0 + (blk << 5u)),
              reinterpret_cast<const device ushort4*>(x1 + (blk << 5u)),
              reinterpret_cast<const device ushort4*>(x2 + (blk << 5u)),
              reinterpret_cast<const device ushort4*>(x3 + (blk << 5u)),
              has4, sc0, sc1, a0, b0, a1, b1, a2, b2, a3, b3);
        }
      }
      m5_reduce_store_w1(a0, b0, sl0, r0, r1, ok1, q_lane, p, mid_out);
      m5_reduce_store_w1(a1, b1, sl1, r0, r1, ok1, q_lane, p, mid_out);
      m5_reduce_store_w1(a2, b2, sl2, r0, r1, ok1, q_lane, p, mid_out);
      if (has4) m5_reduce_store_w1(a3, b3, sl3, r0, r1, ok1, q_lane, p, mid_out);
      b += has4 ? 4u : 3u;
    }
  }
}

// MXFP4 Dedup W2 (`4096 -> 768`) -> weighted `slot_out[T*top_k, 768]`: Indirect Grid `{ceil(768/8), n_act, 1}`, TG `{128,1,1}`.
kernel void oxil_m5_moe_w2_mxfp4_dedup(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* active_eids [[buffer(2)]],
    const device uint* active_offsets [[buffer(3)]],
    const device uint* sorted_slots [[buffer(4)]],
    const device M5Mxfp4DedupPtrs* eptrs [[buffer(5)]],
    device ushort* slot_out [[buffer(6)]],
    constant M5MoeDedupParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tgp.x * 4u + sg) * 2u;
  const uint r1 = r0 + 1u;
  if (r0 >= p.latent_dim) return;
  const bool ok1 = (r1 < p.latent_dim);
  const uint sr1 = ok1 ? r1 : r0;
  const uint uidx = tgp.y;
  const uint eid = active_eids[uidx];
  const uint s0 = active_offsets[uidx], s1 = active_offsets[uidx + 1u];
  const M5Mxfp4DedupPtrs ep = eptrs[eid];
  const device uint8_t* w2 = reinterpret_cast<const device uint8_t*>(ep.w2);
  const device uint8_t* s2 = reinterpret_cast<const device uint8_t*>(ep.s2);
  const uint n_blocks = p.inter_dim >> 5u;
  const size_t row_w_b = size_t(p.inter_dim >> 1u);

  for (uint b = s0; b < s1; ) {
    const uint rem = s1 - b;
    if (rem <= 2u) {
      const bool has2 = (rem == 2u);
      const uint sl0 = sorted_slots[b];
      const uint sl1 = has2 ? sorted_slots[b + 1u] : sl0;
      const device ushort* x0 = mid_in + size_t(sl0) * size_t(p.inter_dim);
      const device ushort* x1 = mid_in + size_t(sl1) * size_t(p.inter_dim);
      float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f;
      for (uint blk = lane; blk < n_blocks; blk += 32u) {
        const float sc0 = m5_ue8m0(s2[size_t(r0) * size_t(n_blocks) + size_t(blk)]);
        const float sc1 = m5_ue8m0(s2[size_t(sr1) * size_t(n_blocks) + size_t(blk)]);
        const device uint8_t* wa = w2 + size_t(r0) * row_w_b + size_t(blk << 4u);
        const device uint8_t* wb = w2 + size_t(sr1) * row_w_b + size_t(blk << 4u);
        m5_mxfp4_dot32_pair_1or2(
            wa, wb, reinterpret_cast<const device ushort4*>(x0 + (blk << 5u)),
            reinterpret_cast<const device ushort4*>(x1 + (blk << 5u)), has2, sc0, sc1, a0, b0, a1, b1);
      }
      m5_reduce_store_w2(a0, b0, sl0, r0, r1, ok1, lane, topk_weights, p, slot_out);
      if (has2) m5_reduce_store_w2(a1, b1, sl1, r0, r1, ok1, lane, topk_weights, p, slot_out);
      b += rem;
    } else {
      const bool has4 = (rem >= 4u);
      const uint sl0 = sorted_slots[b], sl1 = sorted_slots[b + 1u], sl2 = sorted_slots[b + 2u];
      const uint sl3 = has4 ? sorted_slots[b + 3u] : sl2;
      const device ushort* x0 = mid_in + size_t(sl0) * size_t(p.inter_dim);
      const device ushort* x1 = mid_in + size_t(sl1) * size_t(p.inter_dim);
      const device ushort* x2 = mid_in + size_t(sl2) * size_t(p.inter_dim);
      const device ushort* x3 = mid_in + size_t(sl3) * size_t(p.inter_dim);
      float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, a2 = 0.0f, b2 = 0.0f, a3 = 0.0f, b3 = 0.0f;
      for (uint blk = lane; blk < n_blocks; blk += 32u) {
        const float sc0 = m5_ue8m0(s2[size_t(r0) * size_t(n_blocks) + size_t(blk)]);
        const float sc1 = m5_ue8m0(s2[size_t(sr1) * size_t(n_blocks) + size_t(blk)]);
        const device uint8_t* wa = w2 + size_t(r0) * row_w_b + size_t(blk << 4u);
        const device uint8_t* wb = w2 + size_t(sr1) * row_w_b + size_t(blk << 4u);
        m5_mxfp4_dot32_pair_3or4(
            wa, wb, reinterpret_cast<const device ushort4*>(x0 + (blk << 5u)),
            reinterpret_cast<const device ushort4*>(x1 + (blk << 5u)),
            reinterpret_cast<const device ushort4*>(x2 + (blk << 5u)),
            reinterpret_cast<const device ushort4*>(x3 + (blk << 5u)),
            has4, sc0, sc1, a0, b0, a1, b1, a2, b2, a3, b3);
      }
      m5_reduce_store_w2(a0, b0, sl0, r0, r1, ok1, lane, topk_weights, p, slot_out);
      m5_reduce_store_w2(a1, b1, sl1, r0, r1, ok1, lane, topk_weights, p, slot_out);
      m5_reduce_store_w2(a2, b2, sl2, r0, r1, ok1, lane, topk_weights, p, slot_out);
      if (has4) m5_reduce_store_w2(a3, b3, sl3, r0, r1, ok1, lane, topk_weights, p, slot_out);
      b += has4 ? 4u : 3u;
    }
  }
}

struct M5MoeReduceNormParams {
  uint T;
  uint top_k;
  uint latent_dim;
  float eps;
};

// Fused deterministic 0..top_k-1 W2 reduction + BF16 intermediate round + latent RMSNorm!
// 0-ULP bit-exact with `oxil_m5_moe_w2_reduce` + `oxil_m5_rmsnorm`; eliminates Wave 9 in FITQ MoE
// and allows `shared_w2 || moe_up` concurrency across all 28 Shortcut MoE blocks!
// Grid: {T, 1, 1}, TG: {256, 1, 1} (supports latent_dim <= 1024; Mistral 5 = 768).
kernel void oxil_m5_moe_w2_reduce_rmsnorm(
    const device ushort* slot_out [[buffer(0)]],  // [T, top_k, D]
    const device ushort* norm_w [[buffer(1)]],    // [D]
    device ushort* out_norm [[buffer(2)]],        // [T, D]
    constant M5MoeReduceNormParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tgp;
  if (t >= p.T) return;
  const uint D = p.latent_dim;
  const size_t base = size_t(t) * size_t(p.top_k) * size_t(D);
  threadgroup float r_s[1024];
  threadgroup float sh_ss[8];

  float ss = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    float acc = 0.0f;
    for (uint s = 0u; s < p.top_k; ++s) {
      acc += m5_bf16_ld(slot_out[base + size_t(s) * size_t(D) + size_t(d)]);
    }
    const float rv = m5_bf16_round(acc);
    if (d < 1024u) r_s[d] = rv;
    ss += rv * rv;
  }
  const float sg_ss = simd_sum(ss);
  if (lane == 0u) sh_ss[sg] = sg_ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float tot = (sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3])
                  + (sh_ss[4] + sh_ss[5]) + (sh_ss[6] + sh_ss[7]);
  const float inv = metal::rsqrt(tot / float(D) + p.eps);
  device ushort* dst = out_norm + size_t(t) * size_t(D);
  for (uint d = tid; d < D; d += 256u) {
    float rv;
    if (d < 1024u) {
      rv = r_s[d];
    } else {
      float acc = 0.0f;
      for (uint s = 0u; s < p.top_k; ++s) {
        acc += m5_bf16_ld(slot_out[base + size_t(s) * size_t(D) + size_t(d)]);
      }
      rv = m5_bf16_round(acc);
    }
    dst[d] = m5_bf16_st(rv * inv * m5_bf16_ld(norm_w[d]));
  }
}
)";
  return src;
}

}  // namespace oxil::metal
