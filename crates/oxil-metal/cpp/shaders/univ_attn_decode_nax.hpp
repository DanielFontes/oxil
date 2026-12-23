#pragma once

#include "attn_nax_common.hpp"
#include "attn_splits_plan.hpp"

#include <string>

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP NAX Decode/Verify FlashAttention!
// - `execution_simdgroups<8>` (TG = 256), `M in {16, 32, 64}`, `D in {128, 256}`, `kv_mode in {0, 1, 2}`.
// - 3-barrier Q4 ping-pong overlap (`20.8 KiB` SRAM @ `D=128, M=32` and `D=256, M=64`):
//     Barrier #1: `QK^T (kv_s[0])` + overlapped `V` unpack into `kv_s[1]`
//     Barrier #2: In-row Lazy-Ref FP16 `exp2` softmax (`S_s` -> in-place `P_s` + `alpha_s`)
//     Barrier #3: `o_acc` rescale + `PV (kv_s[1])` + overlapped NEXT `K` unpack into `kv_s[0]`
// - Unmasked whole-page fast path, tree-mask verify, fused `attn_gate` epilogue, Split-K, AND
//   1-dispatch ragged batch indirect decode (`OxilAttnLaneDesc` / `OxilAttnSplitsPlan`)!
inline std::string build_univ_attn_decode_nax_source() {
  std::string src = build_attn_nax_common_source();
  src += build_attn_splits_plan_structs();
  src += R"(
struct UnivAttnParams {
  uint M, n_q, n_kv, head_dim, pos_base, kv_cap, sliding_window, is_sliding, kv_mode, num_splits;
  float attn_scale;
  uint pad0, has_attn_gate, pass_page_begin, pass_page_end, pass_flags, tree_active;
  uint depth_packed[2], tree_mask_packed[8], pad_end;
};

inline uint univ_dec_tree_depth(constant UnivAttnParams& p, uint tok) {
  return (p.tree_active != 0u && tok < 16u)
      ? ((p.depth_packed[tok >> 3u] >> ((tok & 7u) * 4u)) & 0xFu) : tok;
}
inline bool univ_dec_tree_vis(constant UnivAttnParams& p, uint tok, uint kp) {
  if (kp < p.pos_base) return true;
  const uint rel = kp - p.pos_base;
  if (rel >= p.M || rel >= 16u || tok >= 16u) return false;
  const uint mask = (p.tree_mask_packed[tok >> 1u] >> ((tok & 1u) * 16u)) & 0xFFFFu;
  return ((mask >> rel) & 1u) != 0u;
}

template <uint D, uint BKV>
inline void univ_dec_stage_kv_tile(
    const device uint8_t* cache_h, uint kb, uint k_cnt, uint kv_cap, uint is_sliding,
    bool pow2_slide, uint kv_mask, uint kv_mode, uint kv_hb, uint tid, threadgroup bfloat* kv_buf) {
  constexpr uint VEC8_PER_ROW = D >> 3u;
#pragma unroll
  for (uint it = 0u; it < ((BKV * VEC8_PER_ROW) >> 8u); ++it) {
    const uint idx = tid + it * 256u;
    const uint kr = idx / VEC8_PER_ROW;
    const uint d0 = (idx - kr * VEC8_PER_ROW) * 8u;
    oxil_nax_stage_kv8(cache_h, kb, k_cnt, kr, d0, D, kv_cap, is_sliding, pow2_slide, kv_mask, kv_mode, kv_hb,
                       reinterpret_cast<threadgroup bfloat4*>(kv_buf + kr * D + d0));
  }
}

template <uint M_TILE, uint D, uint BKV>
inline void univ_dec_run_qk(
    const device bfloat* q_buf, uint q_tile_base, uint total_q, uint kvh, uint gqa, uint M, uint n_q,
    bool q_contig, bool q_kvh_major, uint tid, threadgroup bfloat* kv_k, threadgroup float* S_s) {
  constexpr ushort BK_Q = (D == 128u) ? 64 : 32;
  constexpr auto desc_qk = matmul2d_descriptor(
      int(M_TILE), int(BKV), int(BK_Q), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
  auto k_t = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      kv_k, dextents<int, 2>{int(D), int(BKV)}, array<int, 2>{1, int(D)});
  auto ks0 = k_t.template slice<int(BK_Q), dynamic_extent>(0, 0);
  auto s_dst = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
      S_s, dextents<int, 2>{int(BKV), int(M_TILE)}, array<int, 2>{1, int(BKV)});

  if (q_contig) {
    const size_t q_base = q_kvh_major
        ? ((size_t(kvh) * size_t(M) * size_t(gqa) + size_t(q_tile_base)) * size_t(D))
        : ((size_t(q_tile_base) + size_t((M == 1u) ? (kvh * gqa) : 0u)) * size_t(D));
    auto q_t = tensor(const_cast<device bfloat*>(q_buf + q_base),
                      dextents<int, 2>{int(D), int(metal::min(M_TILE, total_q - q_tile_base))}, array<int, 2>{1, int(D)});
    auto qs0 = q_t.template slice<int(BK_Q), dynamic_extent>(0, 0);
    auto s_ct = op_qk.template get_destination_cooperative_tensor<decltype(qs0), decltype(ks0), float>();
#pragma unroll
    for (ushort e = 0; e < s_ct.get_capacity(); ++e) if (s_ct.is_valid_element(ushort(e))) s_ct[ushort(e)] = 0.0f;
    for (uint dk = 0u; dk < D; dk += uint(BK_Q)) {
      auto qs = q_t.template slice<int(BK_Q), dynamic_extent>(int(dk), 0);
      auto ks = k_t.template slice<int(BK_Q), dynamic_extent>(int(dk), 0);
      op_qk.run(qs, ks, s_ct);
    }
    s_ct.store(s_dst);
  } else {
    threadgroup bfloat* q_tmp = reinterpret_cast<threadgroup bfloat*>(S_s);
    auto q_t = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        q_tmp, dextents<int, 2>{int(BK_Q), int(M_TILE)}, array<int, 2>{1, int(BK_Q)});
    auto s_ct = op_qk.template get_destination_cooperative_tensor<decltype(q_t), decltype(ks0), float>();
#pragma unroll
    for (ushort e = 0; e < s_ct.get_capacity(); ++e) if (s_ct.is_valid_element(ushort(e))) s_ct[ushort(e)] = 0.0f;
    constexpr uint V4_PER_ROW = uint(BK_Q) >> 2u;
    for (uint dk = 0u; dk < D; dk += uint(BK_Q)) {
      for (uint idx = tid; idx < M_TILE * V4_PER_ROW; idx += 256u) {
        const uint r = idx / V4_PER_ROW, c4 = (idx - r * V4_PER_ROW) * 4u, q_idx = q_tile_base + r;
        threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(q_tmp + r * uint(BK_Q) + c4);
        if (q_idx < total_q) {
          const uint tok = q_idx / gqa, qh = kvh * gqa + (q_idx - tok * gqa);
          *dst = *reinterpret_cast<const device bfloat4*>(
              q_buf + (size_t(tok) * size_t(n_q) + size_t(qh)) * size_t(D) + size_t(dk + c4));
        } else {
          *dst = bfloat4(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto ks = k_t.template slice<int(BK_Q), dynamic_extent>(int(dk), 0);
      op_qk.run(q_t, ks, s_ct);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    s_ct.store(s_dst);
  }
}

// Single-row lazy-ref update helper shared by BKV=32 (32-lane SIMD) & BKV=16 (16-lane half-SIMD).
template <uint BKV>
inline void univ_dec_softmax_row_body(
    uint r, uint kl, float sv, bool vis,
    threadgroup bfloat* P_s, threadgroup float* m_ref_s, threadgroup float* l_tot_s,
    threadgroup float* alpha_s, threadgroup atomic_uint* any_rescale_s) {
  float rmax = sv;
  if constexpr (BKV == 32u) {
    rmax = simd_max(sv);
  } else {
    rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(8u)));
    rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(4u)));
    rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(2u)));
    rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(1u)));
  }
  float m_ref = m_ref_s[r], l_tot = l_tot_s[r], alp = 1.0f;
  bool rescaled = false;
  const bool uninit = (m_ref <= kNegCheck);
  if (rmax > kNegCheck && (uninit || ((rmax - m_ref) > kEGuard))) {
    const float new_ref = rmax - kLazyHead;
    alp = uninit ? 0.0f : oxil_nax_exp2_f(m_ref - new_ref);
    rescaled = (!uninit) && (l_tot > 0.0f);
    l_tot *= alp;
    m_ref = new_ref;
  }
  const half ph = (vis && (m_ref > kNegCheck)) ? oxil_nax_exp2_h(sv - m_ref) : half(0.0h);
  float rsum = float(ph);
  if constexpr (BKV == 32u) {
    rsum = simd_sum(rsum);
  } else {
    rsum += simd_shuffle_xor(rsum, ushort(8u)); rsum += simd_shuffle_xor(rsum, ushort(4u));
    rsum += simd_shuffle_xor(rsum, ushort(2u)); rsum += simd_shuffle_xor(rsum, ushort(1u));
  }
  P_s[r * (BKV * 2u) + kl] = bfloat(ph);
  if (kl == 0u) {
    m_ref_s[r] = m_ref; l_tot_s[r] = l_tot + rsum; alpha_s[r] = alp;
    if (rescaled) atomic_store_explicit(any_rescale_s, 1u, memory_order_relaxed);
  }
}

template <uint M_TILE, uint BKV, bool WHOLE_PAGE>
inline void univ_dec_softmax_inrow(
    uint kb, uint k_cnt, float q_scale, uint q_tile_base, uint total_q, uint gqa,
    bool check_causal, constant UnivAttnParams* p_opt, uint sg, uint lane,
    threadgroup float* S_s, threadgroup float* m_ref_s, threadgroup float* l_tot_s,
    threadgroup float* alpha_s, threadgroup atomic_uint* any_rescale_s) {
  threadgroup bfloat* P_s = reinterpret_cast<threadgroup bfloat*>(S_s);
  const uint rows_per_it = (BKV == 32u) ? (M_TILE >> 3u) : (M_TILE >> 4u);
  const uint kl = (BKV == 32u) ? lane : (lane & 15u);
  for (uint it = 0u; it < rows_per_it; ++it) {
    const uint r = (BKV == 32u) ? (sg * rows_per_it + it) : (it * 16u + sg * 2u + (lane >> 4u));
    const uint q_idx = q_tile_base + r;
    bool vis = (q_idx < total_q);
    if constexpr (!WHOLE_PAGE) {
      if (vis) {
        vis = (kl < k_cnt);
        if (vis && check_causal) {
          const uint tok = q_idx / gqa, kp = kb + kl;
          const bool has_tree = (p_opt->tree_active != 0u);
          const uint lpos = p_opt->pos_base + (has_tree ? univ_dec_tree_depth(*p_opt, tok) : tok);
          const uint k_start = (p_opt->sliding_window > 0u && (lpos + 1u) > p_opt->sliding_window)
              ? (lpos + 1u - p_opt->sliding_window) : 0u;
          vis = (kp >= k_start) && (has_tree ? univ_dec_tree_vis(*p_opt, tok, kp) : (kp <= p_opt->pos_base + tok));
        }
      }
    }
    const float sv = vis ? (S_s[r * BKV + kl] * q_scale) : kNegSentinel;
    univ_dec_softmax_row_body<BKV>(r, kl, sv, vis, P_s, m_ref_s, l_tot_s, alpha_s, any_rescale_s);
  }
}

// Unified 3-barrier Q4 ping-pong engine shared by BOTH direct Decode/Verify AND indirect ragged batch!
template <uint M_TILE, uint D, bool IS_INDIRECT>
inline void univ_dec_pingpong_loop(
    const device bfloat* q_buf, const device uint8_t* kc_h, const device uint8_t* vc_h,
    uint q_tile_base, uint total_q, uint kvh, uint gqa, uint M, uint n_q,
    bool q_contig, bool q_kvh_major,
    uint s_begin, uint s_end, uint unmasked_lo, uint unmasked_hi,
    uint kv_cap, uint is_sliding, uint kv_mode, float q_scale,
    constant UnivAttnParams* p_opt, uint tid, uint sg, uint lane,
    threadgroup bfloat (*kv_s)[((D == 128u) ? 32u : 16u) * D],
    threadgroup float* S_s, threadgroup float* m_ref_s, threadgroup float* l_tot_s,
    threadgroup float* alpha_s, threadgroup atomic_uint* any_rescale_s,
    device bfloat* direct_out, device float* partial_out, device float* partial_m, device float* partial_l,
    const device bfloat* attn_gate, uint has_attn_gate, uint num_splits, uint split_or_task,
    uint ind_q_row, uint ind_h0) {
  constexpr uint BKV = (D == 128u) ? 32u : 16u;
  constexpr uint N_D64 = D >> 6u;
  if (tid < M_TILE) { m_ref_s[tid] = kNegSentinel; l_tot_s[tid] = 0.0f; alpha_s[tid] = 1.0f; }

  constexpr auto desc_pv = matmul2d_descriptor(
      int(M_TILE), 64, int(BKV), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<8>> op_pv;
  auto p_t = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      reinterpret_cast<threadgroup bfloat*>(S_s), dextents<int, 2>{int(BKV), int(M_TILE)}, array<int, 2>{1, int(BKV * 2u)});
  auto v_base_t = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      kv_s[1], dextents<int, 2>{int(D), int(BKV)}, array<int, 2>{1, int(D)});
  auto v_sl0 = v_base_t.template slice<64, int(BKV)>(0, 0);
  auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_sl0), float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_sl0), float>();
  auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_sl0), float>();
  auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_sl0), float>();
#pragma unroll
  for (ushort e = 0; e < o0.get_capacity(); ++e) {
    if (o0.is_valid_element(ushort(e))) {
      o0[ushort(e)] = 0.0f; o1[ushort(e)] = 0.0f;
      if constexpr (N_D64 > 2u) { o2[ushort(e)] = 0.0f; o3[ushort(e)] = 0.0f; }
    }
  }

  const uint kv_hb = oxil_nax_kv_head_bytes(D, kv_mode);
  const bool pow2_slide = (is_sliding != 0u) && ((kv_cap & (kv_cap - 1u)) == 0u);
  const uint kv_mask = kv_cap - 1u;
  const uint n_pages = (s_end > s_begin) ? ((s_end - s_begin + BKV - 1u) / BKV) : 0u;

  if (n_pages > 0u) {
    univ_dec_stage_kv_tile<D, BKV>(kc_h, s_begin, metal::min(BKV, s_end - s_begin), kv_cap, is_sliding,
                                   pow2_slide, kv_mask, kv_mode, kv_hb, tid, kv_s[0]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint pg = 0u; pg < n_pages; ++pg) {
    const uint kb = s_begin + pg * BKV;
    const uint k_cnt = metal::min(BKV, s_end - kb);
    const bool whole_page = (k_cnt == BKV) && (kb >= unmasked_lo) && (kb + BKV <= unmasked_hi);
    if (tid == 0u) atomic_store_explicit(any_rescale_s, 0u, memory_order_relaxed);

    // Stage A: QK^T (kv_s[0]) + overlapped V unpack (kv_s[1]).
    univ_dec_run_qk<M_TILE, D, BKV>(q_buf, q_tile_base, total_q, IS_INDIRECT ? 0u : kvh, gqa, M, n_q,
                                    q_contig, q_kvh_major, tid, kv_s[0], S_s);
    univ_dec_stage_kv_tile<D, BKV>(vc_h, kb, k_cnt, kv_cap, is_sliding, pow2_slide, kv_mask, kv_mode, kv_hb, tid, kv_s[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier #1

    // Stage B: In-row Lazy-Ref FP16 exp2 softmax (S_s -> in-place P_s + alpha_s).
    if (whole_page) {
      univ_dec_softmax_inrow<M_TILE, BKV, true>(kb, BKV, q_scale, q_tile_base, total_q, gqa, !IS_INDIRECT, p_opt,
                                                sg, lane, S_s, m_ref_s, l_tot_s, alpha_s, any_rescale_s);
    } else {
      univ_dec_softmax_inrow<M_TILE, BKV, false>(kb, k_cnt, q_scale, q_tile_base, total_q, gqa, !IS_INDIRECT, p_opt,
                                                 sg, lane, S_s, m_ref_s, l_tot_s, alpha_s, any_rescale_s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier #2

    // Stage C: Guarded rescale + PV (kv_s[1]) + overlapped NEXT K unpack (kv_s[0]).
    if (atomic_load_explicit(any_rescale_s, memory_order_relaxed) != 0u) {
#pragma unroll
      for (ushort e = 0; e < o0.get_capacity(); ++e) {
        if (!o0.is_valid_element(ushort(e))) continue;
        const float alp = alpha_s[uint(o0.get_multidimensional_index(ushort(e))[1])];
        o0[ushort(e)] *= alp; o1[ushort(e)] *= alp;
        if constexpr (N_D64 > 2u) { o2[ushort(e)] *= alp; o3[ushort(e)] *= alp; }
      }
    }
    auto v0 = v_base_t.template slice<64, int(BKV)>(0, 0);
    auto v1 = v_base_t.template slice<64, int(BKV)>(64, 0);
    op_pv.run(p_t, v0, o0); op_pv.run(p_t, v1, o1);
    if constexpr (N_D64 > 2u) {
      auto v2 = v_base_t.template slice<64, int(BKV)>(128, 0);
      auto v3 = v_base_t.template slice<64, int(BKV)>(192, 0);
      op_pv.run(p_t, v2, o2); op_pv.run(p_t, v3, o3);
    }
    if (pg + 1u < n_pages) {
      const uint nkb = kb + BKV;
      univ_dec_stage_kv_tile<D, BKV>(kc_h, nkb, metal::min(BKV, s_end - nkb), kv_cap, is_sliding,
                                     pow2_slide, kv_mask, kv_mode, kv_hb, tid, kv_s[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier #3
  }

  const bool write_partial = (num_splits > 1u);
#define OXIL_DEC_ST_TILE(OA, DOFF)                                                              \
  for (ushort e = 0; e < (OA).get_capacity(); ++e) {                                            \
    if (!(OA).is_valid_element(ushort(e))) continue;                                            \
    const auto idx = (OA).get_multidimensional_index(ushort(e));                                \
    const uint r = uint(idx[1]), c = uint(idx[0]);                                              \
    const uint q_idx = q_tile_base + r;                                                         \
    if (q_idx >= total_q) continue;                                                             \
    const uint tok = IS_INDIRECT ? ind_q_row : (q_idx / gqa);                                   \
    const uint qh = IS_INDIRECT ? (kvh * gqa + ind_h0 + r) : (kvh * gqa + (q_idx - tok * gqa)); \
    const uint d = (DOFF) + c;                                                                  \
    if (!write_partial) {                                                                       \
      const float lv = l_tot_s[r], inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;                    \
      const size_t out_off = (size_t(tok) * size_t(n_q) + size_t(qh)) * size_t(D) + size_t(d);  \
      direct_out[out_off] = oxil_nax_out_st((OA)[ushort(e)] * inv_l, attn_gate, out_off, has_attn_gate); \
    } else {                                                                                    \
      const size_t bi = IS_INDIRECT                                                             \
          ? (size_t(split_or_task) * size_t(n_q) + size_t(qh))                                  \
          : ((size_t(tok) * size_t(n_q) + size_t(qh)) * size_t(num_splits) + size_t(split_or_task)); \
      partial_out[bi * size_t(D) + size_t(d)] = (OA)[ushort(e)];                                \
    }                                                                                           \
  }
  OXIL_DEC_ST_TILE(o0, 0u) OXIL_DEC_ST_TILE(o1, 64u)
  if constexpr (N_D64 > 2u) { OXIL_DEC_ST_TILE(o2, 128u) OXIL_DEC_ST_TILE(o3, 192u) }
#undef OXIL_DEC_ST_TILE

  if (write_partial && tid < M_TILE) {
    const uint q_idx = q_tile_base + tid;
    if (q_idx < total_q) {
      const uint tok = IS_INDIRECT ? ind_q_row : (q_idx / gqa);
      const uint qh = IS_INDIRECT ? (kvh * gqa + ind_h0 + tid) : (kvh * gqa + (q_idx - tok * gqa));
      const size_t bi = IS_INDIRECT
          ? (size_t(split_or_task) * size_t(n_q) + size_t(qh))
          : ((size_t(tok) * size_t(n_q) + size_t(qh)) * size_t(num_splits) + size_t(split_or_task));
      partial_m[bi] = (m_ref_s[tid] <= kNegCheck) ? kNegSentinel : (m_ref_s[tid] * kLn2);
      partial_l[bi] = l_tot_s[tid];
    }
  }
}

#define OXIL_UNIV_DEC_NAX_KERNEL(NAME, MT, DV)                                                    \
kernel void NAME(                                                                                 \
    const device bfloat* q_buf [[buffer(0)]], const device uint8_t* k_cache [[buffer(1)]],        \
    const device uint8_t* v_cache [[buffer(2)]], device bfloat* direct_out [[buffer(3)]],         \
    device float* partial_out [[buffer(4)]], device float* partial_m [[buffer(5)]],               \
    device float* partial_l [[buffer(6)]], constant UnivAttnParams& p [[buffer(7)]],              \
    const device bfloat* attn_gate [[buffer(8)]],                                                 \
    uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],         \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {        \
  constexpr uint BKV = ((DV) == 128u) ? 32u : 16u;                                                \
  const uint split_id = tgp.x, kvh = tgp.z, gqa = p.n_q / p.n_kv, total_q = p.M * gqa;            \
  const uint q_tile_base = tgp.y * (MT);                                                          \
  if (kvh >= p.n_kv || q_tile_base >= total_q) return;                                            \
  const uint q_idx_max = metal::min(total_q - 1u, q_tile_base + (MT) - 1u);                       \
  const uint min_q_pos = (p.tree_active != 0u) ? p.pos_base : (p.pos_base + q_tile_base / gqa);   \
  const uint max_k_end = (p.tree_active != 0u) ? (p.pos_base + p.M) : (p.pos_base + q_idx_max / gqa + 1u); \
  const uint min_k_start = (p.sliding_window > 0u && (min_q_pos + 1u) > p.sliding_window) ? (min_q_pos + 1u - p.sliding_window) : 0u; \
  const uint max_k_start = (p.sliding_window > 0u && max_k_end > p.sliding_window) ? (max_k_end - p.sliding_window) : 0u; \
  const uint span = (max_k_end > min_k_start) ? (max_k_end - min_k_start) : 0u;                   \
  const uint chunk = (span + p.num_splits - 1u) / p.num_splits;                                   \
  const uint s_begin = metal::min(max_k_end, min_k_start + split_id * chunk);                     \
  const uint s_end = metal::min(max_k_end, s_begin + chunk);                                      \
  const uint u_lo = metal::max(s_begin, max_k_start);                                             \
  uint u_hi = metal::min(s_end, min_q_pos + 1u);                                                  \
  if (p.tree_active != 0u) u_hi = metal::min(u_hi, p.pos_base);                                   \
  const uint kv_hb = oxil_nax_kv_head_bytes((DV), p.kv_mode);                                     \
  const size_t hoff = size_t(kvh) * size_t(p.kv_cap) * size_t(kv_hb);                             \
  const bool q_kvh_m = (p.pass_flags & 8u) != 0u;                                                 \
  alignas(16) threadgroup bfloat kv_s[2][BKV * (DV)];                                             \
  alignas(16) threadgroup float S_s[(MT) * BKV], m_ref_s[MT], l_tot_s[MT], alpha_s[MT];           \
  threadgroup atomic_uint any_rescale_s;                                                          \
  univ_dec_pingpong_loop<MT, DV, false>(                                                          \
      q_buf, k_cache + hoff, v_cache + hoff, q_tile_base, total_q, kvh, gqa, p.M, p.n_q,          \
      q_kvh_m || (p.n_kv == 1u) || (p.M == 1u), q_kvh_m, s_begin, s_end, u_lo, u_hi,              \
      p.kv_cap, p.is_sliding, p.kv_mode, p.attn_scale * kLog2E, &p, tid, sg, lane,                \
      kv_s, S_s, m_ref_s, l_tot_s, alpha_s, &any_rescale_s,                                       \
      direct_out, partial_out, partial_m, partial_l, attn_gate, p.has_attn_gate, p.num_splits,    \
      split_id, 0u, 0u);                                                                          \
}

OXIL_UNIV_DEC_NAX_KERNEL(univ_flash_attn_decode_nax_m16_d128, 16u, 128u)
OXIL_UNIV_DEC_NAX_KERNEL(univ_flash_attn_decode_nax_m32_d128, 32u, 128u)
OXIL_UNIV_DEC_NAX_KERNEL(univ_flash_attn_decode_nax_m64_d128, 64u, 128u)
OXIL_UNIV_DEC_NAX_KERNEL(univ_flash_attn_decode_nax_m16_d256, 16u, 256u)
OXIL_UNIV_DEC_NAX_KERNEL(univ_flash_attn_decode_nax_m32_d256, 32u, 256u)
OXIL_UNIV_DEC_NAX_KERNEL(univ_flash_attn_decode_nax_m64_d256, 64u, 256u)
#undef OXIL_UNIV_DEC_NAX_KERNEL

#define OXIL_UNIV_DEC_IND_KERNEL(NAME, DV)                                                        \
kernel void NAME(                                                                                 \
    const device bfloat* q_buf [[buffer(0)]], device bfloat* direct_out [[buffer(1)]],            \
    device float* partial_out [[buffer(2)]], device float* partial_m [[buffer(3)]],               \
    device float* partial_l [[buffer(4)]], const device OxilAttnLaneDesc* lanes [[buffer(5)]],    \
    const device OxilAttnSplitsPlan* plan [[buffer(6)]], const device bfloat* attn_gate [[buffer(7)]], \
    uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],         \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {        \
  constexpr uint BKV = ((DV) == 128u) ? 32u : 16u;                                                \
  const uint task_id = tgp.x;                                                                     \
  if (task_id >= plan->total_splits) return;                                                      \
  const uint packed = uint(plan->task_lane_split[task_id]);                                       \
  const uint lane_id = packed >> 8u, split_id = packed & 0xFFu;                                   \
  const uint num_splits = plan->lane_split_count[lane_id];                                        \
  const OxilAttnLaneDesc ld = lanes[lane_id];                                                     \
  const uint n_q = plan->n_q, n_kv = plan->n_kv, gqa = n_q / n_kv;                                \
  const uint gqa_chunks = (gqa + 3u) >> 2u, kvh = tgp.y / gqa_chunks, h0 = (tgp.y % gqa_chunks) * 4u; \
  if (kvh >= n_kv || (h0 & 15u) != 0u) return;                                                    \
  const uint h_cnt = metal::min(16u, gqa - h0);                                                   \
  const uint k_end = ld.kv_len;                                                                   \
  const uint k_start = (ld.sliding_window > 0u && k_end > ld.sliding_window) ? (k_end - ld.sliding_window) : 0u; \
  const uint span = (k_end > k_start) ? (k_end - k_start) : 0u;                                   \
  const uint chunk = (span + num_splits - 1u) / num_splits;                                       \
  const uint s_begin = metal::min(k_end, k_start + split_id * chunk);                             \
  const uint s_end = metal::min(k_end, s_begin + chunk);                                          \
  const uint kv_hb = oxil_nax_kv_head_bytes((DV), ld.kv_mode);                                    \
  const size_t hoff = size_t(kvh) * size_t(ld.kv_cap) * size_t(kv_hb);                            \
  const device bfloat* q_lane = q_buf + (size_t(ld.q_row) * size_t(n_q) + size_t(kvh * gqa + h0)) * size_t(DV); \
  alignas(16) threadgroup bfloat kv_s[2][BKV * (DV)];                                             \
  alignas(16) threadgroup float S_s[16u * BKV], m_ref_s[16u], l_tot_s[16u], alpha_s[16u];         \
  threadgroup atomic_uint any_rescale_s;                                                          \
  univ_dec_pingpong_loop<16u, DV, true>(                                                          \
      q_lane, reinterpret_cast<const device uint8_t*>(ld.k_cache_gpu) + hoff,                     \
      reinterpret_cast<const device uint8_t*>(ld.v_cache_gpu) + hoff,                             \
      0u, h_cnt, kvh, gqa, 1u, n_q, true, false, s_begin, s_end, s_begin, s_end,                  \
      ld.kv_cap, ld.is_sliding, ld.kv_mode, plan->attn_scale * kLog2E, nullptr, tid, sg, lane,    \
      kv_s, S_s, m_ref_s, l_tot_s, alpha_s, &any_rescale_s,                                       \
      direct_out, partial_out, partial_m, partial_l, attn_gate, plan->has_attn_gate, num_splits,  \
      task_id, ld.q_row, h0);                                                                     \
}

OXIL_UNIV_DEC_IND_KERNEL(univ_flash_attn_decode_nax_indirect_d128, 128u)
OXIL_UNIV_DEC_IND_KERNEL(univ_flash_attn_decode_nax_indirect_d256, 256u)
#undef OXIL_UNIV_DEC_IND_KERNEL
)";
  return src;
}

}  // namespace oxil::metal
