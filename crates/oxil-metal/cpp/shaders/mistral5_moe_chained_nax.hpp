#pragma once

#include "nax_reg_common.hpp"

#include <string>

namespace oxil::metal {

// Tier 2B (Apple10/11 M5/M6): Gatherless Chained & Unchained MXFP4/Q3 Mistral 5 MoE NAX!
// - `oxil_m5_moe_bucket_chained`: buckets T=3..256 slots into BM=32 flat tiles, zeroes `sync_buf`
//   inline, and writes 16B-aligned indirect args for chained + unchained W1/W2 dispatches.
// - `oxil_m5_moe_{mxfp4,q3}_chained_nax` & unchained `oxil_m5_moe_{w1,w2}_{mxfp4,q3}_chained_nax`:
//   TG = 64 (2 SGs split N: SG0 -> n0+0..31, SG1 -> n0+32..63), 452 B SRAM, 0 K-loop barriers,
//   contiguous bucket-order `mid_out` via `device coherent(device)` into `ct_a`, deadlock-free
//   `PENDING/READY/GIVEN_UP` adoption!
inline constexpr const char* kMistral5MoeChainedNaxBody = R"(
constant constexpr uint kM5ChMaxTiles = 1024u;
constant constexpr uint kM5ChSpinBudget = 256u;

struct M5MoeChainedParams {
  uint T, top_k, latent_dim, inter_dim;
  float clamp_scale, inv_clamp;
  uint num_experts, pad0;
};
struct M5Mxfp4ChPtrs { uint64_t w1, s1, w2, s2; };
struct M5Q3ChPtrs    { uint64_t w1_q, w1_s, w1_b, w2_q, w2_s, w2_b; };

inline float m5c_relu2(float x, float cs, float inv_cs) {
  const float c = float(bfloat(cs * metal::precise::tanh(x * inv_cs)));
  const float r = (c > 0.0f) ? c : 0.0f;
  return r * r;
}

template <bool IS_Q3>
inline half4 m5c_decode4(
    const device uint8_t* m_w, const device uint8_t* m_s,
    const device uint8_t* q_w, const device ushort* q_s, const device ushort* q_b,
    uint gn, uint k0, uint K) {
  if constexpr (!IS_Q3) {
    return nax_reg_decode4_mxfp4(
        m_w + ulong(gn) * ulong(K >> 1u), k0,
        nax_reg_ue8m0(m_s[ulong(gn) * ulong(K >> 5u) + ulong(k0 >> 5u)]));
  } else {
    const ulong gi = ulong(gn) * ulong(K >> 6u) + ulong(k0 >> 6u);
    return nax_reg_decode4_q<3u>(
        q_w + ulong(gn) * (ulong(K) * 3ULL / 8ULL), k0,
        float(as_type<bfloat>(q_s[gi])), float(as_type<bfloat>(q_b[gi])));
  }
}

// Launch 1 (1 TG x 256 threads): Bucket T*top_k slots (T=3..256) into BM=32 tiles + zero sync_buf.
kernel void oxil_m5_moe_bucket_chained(
    const device uint* topk_ids [[buffer(0)]], device uint2* tile_descs [[buffer(1)]],
    device uint* sorted_slots [[buffer(2)]], device uint* ind_args [[buffer(3)]],
    device atomic_uint* sync_buf [[buffer(4)]], constant M5MoeChainedParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint cnt[512], cur[512], n_tiles_s;
  const uint n_slots = p.T * p.top_k;
  for (uint e = tid; e < p.num_experts; e += 256u) atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < n_slots; i += 256u) {
    const uint eid = topk_ids[i];
    if (eid < p.num_experts) atomic_fetch_add_explicit(&cnt[eid], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint run = 0u, nt = 0u;
    for (uint e = 0u; e < p.num_experts; ++e) {
      const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      atomic_store_explicit(&cur[e], run, memory_order_relaxed);
      for (uint off = 0u; off < c; off += 32u) {
        if (nt < kM5ChMaxTiles) tile_descs[nt++] = uint2(e, ((run + off) << 8u) | min(32u, c - off));
      }
      run += c;
    }
    atomic_store_explicit(&n_tiles_s, nt, memory_order_relaxed);
    const uint w1_t = (p.inter_dim + 63u) / 64u, w2_t = (p.latent_dim + 63u) / 64u;
    ind_args[0] = max(w1_t, w2_t); ind_args[1] = nt; ind_args[2] = 1u; ind_args[3] = 0u;
    ind_args[4] = w1_t; ind_args[5] = nt; ind_args[6] = 1u; ind_args[7] = 0u;
    ind_args[8] = w2_t; ind_args[9] = nt; ind_args[10] = 1u; ind_args[11] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_tiles = atomic_load_explicit(&n_tiles_s, memory_order_relaxed);
  for (uint i = tid; i < n_tiles; i += 256u) {
    atomic_store_explicit(&sync_buf[i], 0u, memory_order_relaxed);
    atomic_store_explicit(&sync_buf[kM5ChMaxTiles + i], 0u, memory_order_relaxed);
    atomic_store_explicit(&sync_buf[2u * kM5ChMaxTiles + i], 0u, memory_order_relaxed);
  }
  for (uint i = tid; i < n_slots; i += 256u) {
    const uint eid = topk_ids[i];
    if (eid < p.num_experts) sorted_slots[atomic_fetch_add_explicit(&cur[eid], 1u, memory_order_relaxed)] = i;
  }
}

// Unified W1/W2 register-direct NAX body (`IS_W2`, `IS_Q3`, `TM in {8,16}`, `M_HALVES in {1,2}`).
template <bool IS_W2, bool IS_Q3, uint TM, uint M_HALVES>
inline void m5c_nax_body(
    const device bfloat* latent_in, const device coherent(device) bfloat* mid_in,
    const device uint8_t* m_w, const device uint8_t* m_s,
    const device uint8_t* q_w, const device ushort* q_s, const device ushort* q_b,
    const threadgroup uint* batch_row, const threadgroup uint* batch_sl, const threadgroup float* batch_w,
    uint col0, uint b0, uint nb,
    device coherent(device) bfloat* mid_out, device bfloat* slot_out,
    constant M5MoeChainedParams& p, uint lane) {
  const uint K = IS_W2 ? p.inter_dim : p.latent_dim;
  const uint N = IS_W2 ? p.latent_dim : p.inter_dim;
  const MatmulLaneQuads lq(lane);
  constexpr auto desc = matmul2d_descriptor(
      int(TM), 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  constexpr uint CAP_A = (TM / 8u) * 8u;
#pragma unroll
  for (uint e = 0u; e < CAP_A; ++e) {
    if (acc0.is_valid_element(ushort(e))) { acc0[ushort(e)] = 0.0f; if constexpr (M_HALVES == 2u) acc1[ushort(e)] = 0.0f; }
  }
  for (uint k = 0u; k < K; k += 32u) {
#pragma unroll
    for (uint rb = 0u; rb < 4u; ++rb) {
      const uint gn = col0 + lq.y + rb * 8u;
      half4 w0 = half4(0.0h), w1 = half4(0.0h);
      if (gn < N) {
        w0 = m5c_decode4<IS_Q3>(m_w, m_s, q_w, q_s, q_b, gn, k + lq.x, K);
        w1 = m5c_decode4<IS_Q3>(m_w, m_s, q_w, q_s, q_b, gn, k + 16u + lq.x, K);
      }
      nax_ct_st4(ct_b, rb * 8u + 0u, w0); nax_ct_st4(ct_b, rb * 8u + 4u, w1);
    }
#pragma unroll
    for (uint mh = 0u; mh < M_HALVES; ++mh) {
      const uint m_off = mh * 16u;
#pragma unroll
      for (uint e = 0u; e < CAP_A; e += 4u) {
        const uint2 km = lq.offset(e, 2u);
        if (m_off + km.y < nb) {
          if constexpr (!IS_W2) {
            nax_ct_st4(ct_a, e, *reinterpret_cast<const device bfloat4*>(
                latent_in + ulong(batch_row[m_off + km.y]) * ulong(K) + ulong(k + km.x)));
          } else {
            const ulong base = ulong(b0 + m_off + km.y) * ulong(K) + ulong(k + km.x);
            nax_ct_st4(ct_a, e, bfloat4(mid_in[base], mid_in[base + 1u], mid_in[base + 2u], mid_in[base + 3u]));
          }
        } else { nax_ct_st4(ct_a, e, bfloat4(0.0bf)); }
      }
      if (mh == 0u) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
    }
  }
#pragma unroll
  for (uint mh = 0u; mh < M_HALVES; ++mh) {
    const uint m_off = mh * 16u;
#pragma unroll
    for (uint e = 0u; e < CAP_A; ++e) {
      const bool valid = (mh == 0u) ? acc0.is_valid_element(ushort(e)) : acc1.is_valid_element(ushort(e));
      if (!valid) continue;
      const uint2 mn = lq.offset(e, 2u);
      const uint r = m_off + mn.y, gn = col0 + mn.x;
      if (r < nb && gn < N) {
        const float v = (mh == 0u) ? acc0[ushort(e)] : acc1[ushort(e)];
        if constexpr (!IS_W2) {
          mid_out[ulong(b0 + r) * ulong(N) + ulong(gn)] = bfloat(m5c_relu2(v, p.clamp_scale, p.inv_clamp));
        } else {
          slot_out[ulong(batch_sl[r]) * ulong(N) + ulong(gn)] = bfloat(v * batch_w[r]);
        }
      }
    }
  }
}

template <bool IS_W2, bool IS_Q3>
inline void m5c_run_tile(
    const device bfloat* latent_in, const device coherent(device) bfloat* mid_in,
    const device uint8_t* m_w, const device uint8_t* m_s,
    const device uint8_t* q_w, const device ushort* q_s, const device ushort* q_b,
    const threadgroup uint* batch_row, const threadgroup uint* batch_sl, const threadgroup float* batch_w,
    uint tile_x, uint b0, uint nb,
    device coherent(device) bfloat* mid_out, device bfloat* slot_out,
    constant M5MoeChainedParams& p, uint sg, uint lane) {
  const uint K = IS_W2 ? p.inter_dim : p.latent_dim;
  const uint N = IS_W2 ? p.latent_dim : p.inter_dim;
  const uint col0 = tile_x * 64u + sg * 32u;
  if (col0 >= N) return;
  if (nb <= 2u) {
    const uint sub = lane & 3u;
#pragma unroll
    for (uint pass = 0u; pass < 4u; ++pass) {
      const uint gn = col0 + pass * 8u + (lane >> 2u);
      float a0 = 0.0f, a1 = 0.0f;
      if (gn < N) {
        for (uint k = sub * 4u; k < K; k += 16u) {
          const float4 wv = float4(m5c_decode4<IS_Q3>(m_w, m_s, q_w, q_s, q_b, gn, k, K));
          if constexpr (!IS_W2) {
            a0 += dot(float4(*reinterpret_cast<const device bfloat4*>(latent_in + ulong(batch_row[0]) * ulong(K) + ulong(k))), wv);
            if (nb > 1u) a1 += dot(float4(*reinterpret_cast<const device bfloat4*>(latent_in + ulong(batch_row[1]) * ulong(K) + ulong(k))), wv);
          } else {
            const ulong r0 = ulong(b0) * ulong(K) + ulong(k), r1 = ulong(b0 + 1u) * ulong(K) + ulong(k);
            a0 += dot(float4(float(mid_in[r0]), float(mid_in[r0 + 1u]), float(mid_in[r0 + 2u]), float(mid_in[r0 + 3u])), wv);
            if (nb > 1u) a1 += dot(float4(float(mid_in[r1]), float(mid_in[r1 + 1u]), float(mid_in[r1 + 2u]), float(mid_in[r1 + 3u])), wv);
          }
        }
      }
      a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 2u);
      a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 2u);
      if (sub == 0u && gn < N) {
        if constexpr (!IS_W2) {
          mid_out[ulong(b0) * ulong(N) + ulong(gn)] = bfloat(m5c_relu2(a0, p.clamp_scale, p.inv_clamp));
          if (nb > 1u) mid_out[ulong(b0 + 1u) * ulong(N) + ulong(gn)] = bfloat(m5c_relu2(a1, p.clamp_scale, p.inv_clamp));
        } else {
          slot_out[ulong(batch_sl[0]) * ulong(N) + ulong(gn)] = bfloat(a0 * batch_w[0]);
          if (nb > 1u) slot_out[ulong(batch_sl[1]) * ulong(N) + ulong(gn)] = bfloat(a1 * batch_w[1]);
        }
      }
    }
  } else if (nb <= 16u) {
    m5c_nax_body<IS_W2, IS_Q3, 16u, 1u>(latent_in, mid_in, m_w, m_s, q_w, q_s, q_b, batch_row, batch_sl, batch_w, col0, b0, nb, mid_out, slot_out, p, lane);
  } else {
    m5c_nax_body<IS_W2, IS_Q3, 16u, 2u>(latent_in, mid_in, m_w, m_s, q_w, q_s, q_b, batch_row, batch_sl, batch_w, col0, b0, nb, mid_out, slot_out, p, lane);
  }
}

template <bool IS_Q3>
inline void m5c_chained_impl(
    const device bfloat* latent_in, const device float* topk_weights,
    const device uint2* tile_descs, const device uint* sorted_slots,
    const device M5Mxfp4ChPtrs* mxfp4_ptrs, const device M5Q3ChPtrs* q3_ptrs,
    device coherent(device) bfloat* mid_buf, device bfloat* slot_out,
    device atomic_uint* sync_buf, constant M5MoeChainedParams& p,
    uint2 tgp, uint sg, uint lane,
    threadgroup uint* batch_sl, threadgroup uint* batch_row,
    threadgroup float* batch_w, threadgroup uint* tg_ctrl) {
  const uint tid = sg * 32u + lane, tile_y = tgp.y;
  const uint2 td = tile_descs[tile_y];
  const uint eid = td.x, b0 = td.y >> 8u, nb = min(td.y & 0xFFu, 32u);
  if (nb == 0u) return;

  if (tid < 32u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl; batch_row[tid] = (tid < nb) ? (sl / p.top_k) : 0u;
    batch_w[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device uint8_t *m_w1 = nullptr, *m_s1 = nullptr, *m_w2 = nullptr, *m_s2 = nullptr, *q_w1 = nullptr, *q_w2 = nullptr;
  const device ushort *q_s1 = nullptr, *q_b1 = nullptr, *q_s2 = nullptr, *q_b2 = nullptr;
  if constexpr (!IS_Q3) {
    const M5Mxfp4ChPtrs ep = mxfp4_ptrs[eid];
    m_w1 = reinterpret_cast<const device uint8_t*>(ep.w1); m_s1 = reinterpret_cast<const device uint8_t*>(ep.s1);
    m_w2 = reinterpret_cast<const device uint8_t*>(ep.w2); m_s2 = reinterpret_cast<const device uint8_t*>(ep.s2);
  } else {
    const M5Q3ChPtrs ep = q3_ptrs[eid];
    q_w1 = reinterpret_cast<const device uint8_t*>(ep.w1_q); q_s1 = reinterpret_cast<const device ushort*>(ep.w1_s); q_b1 = reinterpret_cast<const device ushort*>(ep.w1_b);
    q_w2 = reinterpret_cast<const device uint8_t*>(ep.w2_q); q_s2 = reinterpret_cast<const device ushort*>(ep.w2_s); q_b2 = reinterpret_cast<const device ushort*>(ep.w2_b);
  }

  const uint w1_t = (p.inter_dim + 63u) / 64u, w2_t = (p.latent_dim + 63u) / 64u;
  device atomic_uint* st_ptr = sync_buf + tile_y;
  device atomic_uint* w1_done = sync_buf + kM5ChMaxTiles + tile_y;
  device atomic_uint* w2_next = sync_buf + 2u * kM5ChMaxTiles + tile_y;
  bool adopted = false;
  if (tgp.x < w1_t) {
    m5c_run_tile<false, IS_Q3>(latent_in, nullptr, m_w1, m_s1, q_w1, q_s1, q_b1, batch_row, batch_sl, batch_w, tgp.x, b0, nb, mid_buf, nullptr, p, sg, lane);
    adopted = nax_chained_p1_arrive(st_ptr, w1_done, w1_t, tid, tg_ctrl[0]);
  }
  if (!adopted && tgp.x >= w2_t) return;
  if (!adopted && !nax_chained_p2_wait(st_ptr, kM5ChSpinBudget, tid, tg_ctrl[1])) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  for (;;) {
    if (tid == 0u) tg_ctrl[2] = atomic_fetch_add_explicit(w2_next, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint dt = tg_ctrl[2];
    if (dt >= w2_t) break;
    m5c_run_tile<true, IS_Q3>(nullptr, mid_buf, m_w2, m_s2, q_w2, q_s2, q_b2, batch_row, batch_sl, batch_w, dt, b0, nb, nullptr, slot_out, p, sg, lane);
    if (!adopted) break;
  }
}

kernel void oxil_m5_moe_mxfp4_chained_nax(
    const device bfloat* latent_in [[buffer(0)]], const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]], const device uint* sorted_slots [[buffer(3)]],
    const device M5Mxfp4ChPtrs* eptrs [[buffer(4)]], device coherent(device) bfloat* mid_buf [[buffer(5)]],
    device bfloat* slot_out [[buffer(6)]], device atomic_uint* sync_buf [[buffer(7)]],
    constant M5MoeChainedParams& p [[buffer(8)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  // Exact 452 B SRAM: batch_sl[32](128B) + batch_row[32](128B) + batch_w[32](128B) + tg_ctrl[17](68B).
  threadgroup uint batch_sl[32], batch_row[32], tg_ctrl[17];
  threadgroup float batch_w[32];
  m5c_chained_impl<false>(latent_in, topk_weights, tile_descs, sorted_slots, eptrs, nullptr, mid_buf, slot_out, sync_buf, p, tgp, sg, lane, batch_sl, batch_row, batch_w, tg_ctrl);
}

kernel void oxil_m5_moe_q3_chained_nax(
    const device bfloat* latent_in [[buffer(0)]], const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]], const device uint* sorted_slots [[buffer(3)]],
    const device M5Q3ChPtrs* eptrs [[buffer(4)]], device coherent(device) bfloat* mid_buf [[buffer(5)]],
    device bfloat* slot_out [[buffer(6)]], device atomic_uint* sync_buf [[buffer(7)]],
    constant M5MoeChainedParams& p [[buffer(8)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint batch_sl[32], batch_row[32], tg_ctrl[17];
  threadgroup float batch_w[32];
  m5c_chained_impl<true>(latent_in, topk_weights, tile_descs, sorted_slots, nullptr, eptrs, mid_buf, slot_out, sync_buf, p, tgp, sg, lane, batch_sl, batch_row, batch_w, tg_ctrl);
}

#define M5C_UNCHAINED_W1(NAME, PTR_T, IS_Q3, MW, MS, QW, QS, QB)                                  \
kernel void NAME(                                                                                 \
    const device bfloat* latent_in [[buffer(0)]], const device uint2* tile_descs [[buffer(1)]],   \
    const device uint* sorted_slots [[buffer(2)]], const device PTR_T* eptrs [[buffer(3)]],       \
    device coherent(device) bfloat* mid_out [[buffer(4)]], constant M5MoeChainedParams& p [[buffer(5)]], \
    uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],       \
    uint lane [[thread_index_in_simdgroup]]) {                                                    \
  const uint2 td = tile_descs[tgp.y]; const uint b0 = td.y >> 8u, nb = min(td.y & 0xFFu, 32u);    \
  if (nb == 0u) return;                                                                           \
  threadgroup uint batch_row[32], dsl[1]; threadgroup float dw[1];                                \
  const uint tid = sg * 32u + lane;                                                               \
  if (tid < nb) batch_row[tid] = sorted_slots[b0 + tid] / p.top_k;                                \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
  const PTR_T ep = eptrs[td.x];                                                                   \
  m5c_run_tile<false, IS_Q3>(latent_in, nullptr, MW, MS, QW, QS, QB, batch_row, dsl, dw, tgp.x, b0, nb, mid_out, nullptr, p, sg, lane); \
}

#define M5C_UNCHAINED_W2(NAME, PTR_T, IS_Q3, MW, MS, QW, QS, QB)                                  \
kernel void NAME(                                                                                 \
    const device coherent(device) bfloat* mid_in [[buffer(0)]], const device float* tw [[buffer(1)]], \
    const device uint2* tile_descs [[buffer(2)]], const device uint* sorted_slots [[buffer(3)]],  \
    const device PTR_T* eptrs [[buffer(4)]], device bfloat* slot_out [[buffer(5)]],               \
    constant M5MoeChainedParams& p [[buffer(6)]], uint2 tgp [[threadgroup_position_in_grid]],     \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {        \
  const uint2 td = tile_descs[tgp.y]; const uint b0 = td.y >> 8u, nb = min(td.y & 0xFFu, 32u);    \
  if (nb == 0u) return;                                                                           \
  threadgroup uint batch_sl[32], dr[1]; threadgroup float batch_w[32];                            \
  const uint tid = sg * 32u + lane;                                                               \
  if (tid < nb) { const uint sl = sorted_slots[b0 + tid]; batch_sl[tid] = sl; batch_w[tid] = tw[sl]; } \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                                \
  const PTR_T ep = eptrs[td.x];                                                                   \
  m5c_run_tile<true, IS_Q3>(nullptr, mid_in, MW, MS, QW, QS, QB, dr, batch_sl, batch_w, tgp.x, b0, nb, nullptr, slot_out, p, sg, lane); \
}

M5C_UNCHAINED_W1(oxil_m5_moe_w1_mxfp4_chained_nax, M5Mxfp4ChPtrs, false,
    reinterpret_cast<const device uint8_t*>(ep.w1), reinterpret_cast<const device uint8_t*>(ep.s1), nullptr, nullptr, nullptr)
M5C_UNCHAINED_W2(oxil_m5_moe_w2_mxfp4_chained_nax, M5Mxfp4ChPtrs, false,
    reinterpret_cast<const device uint8_t*>(ep.w2), reinterpret_cast<const device uint8_t*>(ep.s2), nullptr, nullptr, nullptr)
M5C_UNCHAINED_W1(oxil_m5_moe_w1_q3_chained_nax, M5Q3ChPtrs, true,
    nullptr, nullptr, reinterpret_cast<const device uint8_t*>(ep.w1_q), reinterpret_cast<const device ushort*>(ep.w1_s), reinterpret_cast<const device ushort*>(ep.w1_b))
M5C_UNCHAINED_W2(oxil_m5_moe_w2_q3_chained_nax, M5Q3ChPtrs, true,
    nullptr, nullptr, reinterpret_cast<const device uint8_t*>(ep.w2_q), reinterpret_cast<const device ushort*>(ep.w2_s), reinterpret_cast<const device ushort*>(ep.w2_b))

#undef M5C_UNCHAINED_W1
#undef M5C_UNCHAINED_W2
)";

inline std::string build_mistral5_moe_chained_nax_source() {
  return std::string(kNaxRegCommonHeader) + kMistral5MoeChainedNaxBody;
}

}  // namespace oxil::metal
