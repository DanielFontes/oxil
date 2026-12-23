#pragma once

#include "attn_nax_common.hpp"

#include <string>

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP NAX Page-per-SG FlashAttention Prefill!
// - `M=32, D=128`: 4 SGs = 128 tok/step, 9.0 KiB SRAM (`P_s[4][32*32]` + `OxilChunkScratch<4>`)
// - `M=32, D=256`: 8 SGs = 256 tok/step, 18.0 KiB SRAM (`P_s[8][32*32]` + `OxilChunkScratch<8>`)
// - EXACTLY 2 unconditional `threadgroup_barrier(mem_flags::mem_threadgroup)` calls per Page-per-SG step
//   (macOS 26.5 Apple10 barrier rule!).
// - Lazy-Ref FP16 `exp2` online softmax (optimistic fast path + guarded raise), unmasked whole-page fast path,
//   4 MiB L2 multi-pass (`pass_page_begin/end`, `resumes`/`pauses`), 1D KV-head-grouped grid (`pass_flags & 4`),
//   `q_kvh_major` (`pass_flags & 8`), `kv_mode in {0, 1, 2}`, and fused `attn_gate` sigmoid epilogue!
inline std::string build_univ_attn_prefill_nax_source() {
  std::string src = build_attn_nax_common_source();
  src += R"(
struct UnivAttnParams {
  uint M, n_q, n_kv, head_dim, pos_base, kv_cap, sliding_window, is_sliding, kv_mode, num_splits;
  float attn_scale;
  uint pad0, has_attn_gate, pass_page_begin, pass_page_end, pass_flags, tree_active;
  uint depth_packed[2], tree_mask_packed[8], pad_end;
};

inline uint univ_nax_tree_depth(constant UnivAttnParams& p, uint tok) {
  return (p.tree_active != 0u && tok < 16u)
      ? ((p.depth_packed[tok >> 3u] >> ((tok & 7u) * 4u)) & 0xFu) : tok;
}
inline bool univ_nax_tree_vis(constant UnivAttnParams& p, uint tok, uint kp) {
  if (kp < p.pos_base) return true;
  const uint rel = kp - p.pos_base;
  if (rel >= p.M || rel >= 16u || tok >= 16u) return false;
  const uint mask = (p.tree_mask_packed[tok >> 1u] >> ((tok & 1u) * 16u)) & 0xFFFFu;
  return ((mask >> rel) & 1u) != 0u;
}
inline const device bfloat* univ_nax_q_row_ptr(
    const device bfloat* q_buf, uint tok, uint qh, uint kvh, uint gqa, constant UnivAttnParams& p) {
  if ((p.pass_flags & 8u) != 0u) {
    const uint gh = qh - kvh * gqa;
    return q_buf + ((size_t(kvh) * size_t(p.M) + size_t(tok)) * size_t(gqa) + size_t(gh)) * size_t(p.head_dim);
  }
  return q_buf + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.head_dim);
}

template <uint D, uint NSG, uint KV_MODE, bool WHOLE_PAGE, typename QMatOp, typename PMatOp, typename OAccCT, typename OTmpCT>
inline void univ_prefill_nax_chunk_step(
    const device bfloat* q_buf, const device uint8_t* kc_h, const device uint8_t* vc_h,
    uint step_kb, uint s_end, uint q_tile_base, uint total_q, uint kvh, uint gqa,
    bool q_contig, bool pow2_slide, uint kv_mask, uint kv_hb, float q_scale,
    uint my_tok, uint my_q_pos, uint my_k_start, bool my_q_ok, uint sg, uint lane,
    constant UnivAttnParams& p, thread const QMatOp& op_qk, thread const PMatOp& op_pv,
    thread OAccCT& o_acc, thread OTmpCT& o_tmp, thread float& m_ref_r, thread float& l_tot_r,
    threadgroup bfloat (*P_s)[32 * 32], threadgroup OxilChunkScratch<NSG>& scratch) {
  constexpr uint N_D32 = D >> 5u;
  const uint kb_sg = step_kb + sg * 32u;
  const bool sg_active = (kb_sg < s_end);
  const uint k_cnt_sg = sg_active ? metal::min(32u, s_end - kb_sg) : 0u;

  if (sg_active) {
    auto q_dummy = tensor(const_cast<device bfloat*>(q_buf), dextents<int, 2>{32, 32}, array<int, 2>{1, int(D)});
    auto k_dummy = tensor(const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(kc_h)),
                          dextents<int, 2>{32, 32}, array<int, 2>{1, int(D)});
    auto s_ct = op_qk.template get_destination_cooperative_tensor<decltype(q_dummy), decltype(k_dummy), float>();
#pragma unroll
    for (ushort e = 0; e < s_ct.get_capacity(); ++e) {
      if (s_ct.is_valid_element(ushort(e))) s_ct[ushort(e)] = 0.0f;
    }
    const uint slot0 = oxil_nax_kv_slot(kb_sg, p.kv_cap, p.is_sliding, pow2_slide, kv_mask);
    const bool k_direct = (KV_MODE == 0u) && (p.is_sliding == 0u || (slot0 + k_cnt_sg <= p.kv_cap));
    const size_t q_base = ((p.pass_flags & 8u) != 0u)
        ? ((size_t(kvh) * size_t(p.M) * size_t(gqa) + size_t(q_tile_base)) * size_t(D))
        : ((size_t(q_tile_base) + size_t((p.M == 1u) ? (kvh * gqa) : 0u)) * size_t(D));
    const int q_rows_valid = int(metal::min(32u, total_q - q_tile_base));

    for (uint db = 0u; db < N_D32; ++db) {
      const uint d_off = db * 32u;
      if (q_contig && k_direct) {
        auto q_t = tensor(const_cast<device bfloat*>(q_buf + q_base + size_t(d_off)),
                          dextents<int, 2>{32, q_rows_valid}, array<int, 2>{1, int(D)});
        auto k_t = tensor(const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(
                              kc_h + size_t(slot0) * size_t(kv_hb)) + size_t(d_off)),
                          dextents<int, 2>{32, int(k_cnt_sg)}, array<int, 2>{1, int(D)});
        op_qk.run(q_t, k_t, s_ct);
      } else if (q_contig) {
        auto q_t = tensor(const_cast<device bfloat*>(q_buf + q_base + size_t(d_off)),
                          dextents<int, 2>{32, q_rows_valid}, array<int, 2>{1, int(D)});
        auto k_ct = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        oxil_nax_fill_kv_ct<KV_MODE, WHOLE_PAGE>(
            k_ct, kc_h, kb_sg, k_cnt_sg, d_off, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask, kv_hb);
        op_qk.run(q_t, k_ct, s_ct);
      } else {
        auto q_ct = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
#pragma unroll
        for (ushort e = 0; e < q_ct.get_capacity(); ++e) {
          if (!q_ct.is_valid_element(ushort(e))) continue;
          const auto idx = q_ct.get_multidimensional_index(ushort(e));
          const uint q_idx = q_tile_base + uint(idx[1]);
          if (q_idx < total_q) {
            const uint tok = q_idx / gqa, qh = kvh * gqa + (q_idx - tok * gqa);
            q_ct[ushort(e)] = univ_nax_q_row_ptr(q_buf, tok, qh, kvh, gqa, p)[d_off + uint(idx[0])];
          } else {
            q_ct[ushort(e)] = bfloat(0.0f);
          }
        }
        if (k_direct) {
          auto k_t = tensor(const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(
                                kc_h + size_t(slot0) * size_t(kv_hb)) + size_t(d_off)),
                            dextents<int, 2>{32, int(k_cnt_sg)}, array<int, 2>{1, int(D)});
          op_qk.run(q_ct, k_t, s_ct);
        } else {
          auto k_ct = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
          oxil_nax_fill_kv_ct<KV_MODE, WHOLE_PAGE>(
              k_ct, kc_h, kb_sg, k_cnt_sg, d_off, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask, kv_hb);
          op_qk.run(q_ct, k_ct, s_ct);
        }
      }
    }
#pragma unroll
    for (ushort e = 0; e < s_ct.get_capacity(); ++e) {
      const bool valid_e = s_ct.is_valid_element(ushort(e));
      const auto idx = valid_e ? s_ct.get_multidimensional_index(ushort(e)) : array<int, 2>{0, 0};
      const uint r = uint(idx[1]), c = uint(idx[0]);
      const uint r_tok = simd_shuffle(my_tok, ushort(r));
      const uint r_qpos = simd_shuffle(my_q_pos, ushort(r));
      const uint r_kstart = simd_shuffle(my_k_start, ushort(r));
      const bool r_ok = (simd_shuffle(uint(my_q_ok), ushort(r)) != 0u);
      if (valid_e) {
        bool vis = r_ok;
        if constexpr (!WHOLE_PAGE) {
          if (vis) {
            const uint kp = kb_sg + c;
            vis = (c < k_cnt_sg) && (kp >= r_kstart) &&
                ((p.tree_active != 0u) ? univ_nax_tree_vis(p, r_tok, kp) : (kp <= r_qpos));
          }
        }
        s_ct[ushort(e)] = vis ? (s_ct[ushort(e)] * q_scale) : kNegSentinel;
      }
    }
    oxil_nax_page_softmax<32u, NSG, QMatOp, decltype(q_dummy), decltype(k_dummy)>(
        op_qk, s_ct, m_ref_r, sg, lane, P_s[sg], scratch);
  } else {
    scratch.ref[sg][lane] = kNegSentinel;
    scratch.lsum[sg][lane] = 0.0f;
  }

  // BARRIER #1 (unconditional; macOS 26.5 Apple10 barrier rule)
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bool row_raised = false;
  float new_ref = m_ref_r;
#pragma unroll
  for (uint pg = 0u; pg < NSG; ++pg) {
    const float pl = scratch.lsum[pg][lane];
    if (pl > 0.0f) {
      const float pr = scratch.ref[pg][lane];
      if ((m_ref_r <= kNegCheck) || (pr != m_ref_r)) row_raised = true;
      new_ref = metal::max(new_ref, pr);
    }
  }
  const bool any_raise = simd_any(row_raised);
  const uint d_sg = sg * 32u;

  if (!any_raise) {
#pragma unroll
    for (uint pg = 0u; pg < NSG; ++pg) {
      const uint kb_p = step_kb + pg * 32u;
      if (kb_p >= s_end) break;
      const uint kc_p = metal::min(32u, s_end - kb_p);
      auto p_t = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
          P_s[pg], dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
      const uint slot_p = oxil_nax_kv_slot(kb_p, p.kv_cap, p.is_sliding, pow2_slide, kv_mask);
      if ((KV_MODE == 0u) && (p.is_sliding == 0u || (slot_p + kc_p <= p.kv_cap))) {
        auto v_t = tensor(const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(
                              vc_h + size_t(slot_p) * size_t(kv_hb)) + size_t(d_sg)),
                          dextents<int, 2>{32, int(kc_p)}, array<int, 2>{1, int(D)});
        op_pv.run(p_t, v_t, o_acc);
      } else {
        auto v_ct = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        oxil_nax_fill_kv_ct<KV_MODE, WHOLE_PAGE>(
            v_ct, vc_h, kb_p, kc_p, d_sg, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask, kv_hb);
        op_pv.run(p_t, v_ct, o_acc);
      }
      l_tot_r += scratch.lsum[pg][lane];
    }
  } else {
    const float alpha_old = (m_ref_r > kNegCheck && new_ref > kNegCheck) ? oxil_nax_exp2_f(m_ref_r - new_ref) : 0.0f;
#pragma unroll
    for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
      const bool valid_e = o_acc.is_valid_element(ushort(e));
      const uint r = valid_e ? uint(o_acc.get_multidimensional_index(ushort(e))[1]) : 0u;
      const float alp = simd_shuffle(alpha_old, ushort(r));
      if (valid_e) o_acc[ushort(e)] *= alp;
    }
    l_tot_r *= alpha_old;
#pragma unroll
    for (uint pg = 0u; pg < NSG; ++pg) {
      const uint kb_p = step_kb + pg * 32u;
      if (kb_p >= s_end) break;
      const uint kc_p = metal::min(32u, s_end - kb_p);
      const float pl = scratch.lsum[pg][lane], pr = scratch.ref[pg][lane];
      const float beta_p = (pl > 0.0f && new_ref > kNegCheck) ? oxil_nax_exp2_f(pr - new_ref) : 0.0f;
      l_tot_r = fma(pl, beta_p, l_tot_r);
#pragma unroll
      for (ushort e = 0; e < o_tmp.get_capacity(); ++e) {
        if (o_tmp.is_valid_element(ushort(e))) o_tmp[ushort(e)] = 0.0f;
      }
      auto p_t = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
          P_s[pg], dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
      const uint slot_p = oxil_nax_kv_slot(kb_p, p.kv_cap, p.is_sliding, pow2_slide, kv_mask);
      if ((KV_MODE == 0u) && (p.is_sliding == 0u || (slot_p + kc_p <= p.kv_cap))) {
        auto v_t = tensor(const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(
                              vc_h + size_t(slot_p) * size_t(kv_hb)) + size_t(d_sg)),
                          dextents<int, 2>{32, int(kc_p)}, array<int, 2>{1, int(D)});
        op_pv.run(p_t, v_t, o_tmp);
      } else {
        auto v_ct = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        oxil_nax_fill_kv_ct<KV_MODE, WHOLE_PAGE>(
            v_ct, vc_h, kb_p, kc_p, d_sg, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask, kv_hb);
        op_pv.run(p_t, v_ct, o_tmp);
      }
#pragma unroll
      for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
        const bool valid_e = o_acc.is_valid_element(ushort(e));
        const uint r = valid_e ? uint(o_acc.get_multidimensional_index(ushort(e))[1]) : 0u;
        const float bp = simd_shuffle(beta_p, ushort(r));
        if (valid_e) o_acc[ushort(e)] = fma(o_tmp[ushort(e)], bp, o_acc[ushort(e)]);
      }
    }
    m_ref_r = new_ref;
  }

  // BARRIER #2 (unconditional; macOS 26.5 Apple10 barrier rule)
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint D, uint NSG, uint KV_MODE>
inline void univ_flash_attn_prefill_nax_impl(
    const device bfloat* q_buf, const device uint8_t* k_cache, const device uint8_t* v_cache,
    device bfloat* direct_out, device float* partial_out, device float* partial_m, device float* partial_l,
    constant UnivAttnParams& p, const device bfloat* attn_gate,
    uint3 tgp, uint sg, uint lane,
    threadgroup bfloat (*P_s)[32 * 32], threadgroup OxilChunkScratch<NSG>& scratch) {
  constexpr uint BQ = 32u, STEP_K = NSG * 32u;
  const uint gqa = p.n_q / p.n_kv, total_q = p.M * gqa;
  const uint num_q_tiles = (total_q + BQ - 1u) / BQ;
  const bool grid_1d = (p.pass_flags & 4u) != 0u;
  const uint split_id = grid_1d ? tgp.y : tgp.x;
  const uint kvh = grid_1d ? (tgp.x / num_q_tiles) : tgp.z;
  const uint q_tile_raw = grid_1d ? (tgp.x - kvh * num_q_tiles) : tgp.y;
  if (kvh >= p.n_kv || q_tile_raw >= num_q_tiles) return;
  const uint q_tile = (p.is_sliding == 0u) ? (num_q_tiles - 1u - q_tile_raw) : q_tile_raw;
  const uint q_tile_base = q_tile * BQ;
  if (q_tile_base >= total_q) return;

  const bool resumes = (p.pass_flags & 1u) != 0u, pauses = (p.pass_flags & 2u) != 0u;
  const uint q_idx_max = metal::min(total_q - 1u, q_tile_base + BQ - 1u);
  const uint tok_min = q_tile_base / gqa, tok_max = q_idx_max / gqa;
  const uint min_q_pos_tile = (p.tree_active != 0u) ? p.pos_base : (p.pos_base + tok_min);
  const uint max_k_end = (p.tree_active != 0u) ? (p.pos_base + p.M) : (p.pos_base + tok_max + 1u);
  const uint min_k_start = (p.sliding_window > 0u && (min_q_pos_tile + 1u) > p.sliding_window)
      ? (min_q_pos_tile + 1u - p.sliding_window) : 0u;
  const uint max_k_start_tile = (p.sliding_window > 0u && max_k_end > p.sliding_window)
      ? (max_k_end - p.sliding_window) : 0u;
  const uint tile_span = (max_k_end > min_k_start) ? (max_k_end - min_k_start) : 0u;
  const uint chunk = (tile_span + p.num_splits - 1u) / p.num_splits;
  uint s_begin = metal::min(max_k_end, min_k_start + split_id * chunk);
  uint s_end = metal::min(max_k_end, s_begin + chunk);
  if (p.pass_page_end > p.pass_page_begin) {
    s_begin = metal::max(s_begin, p.pass_page_begin * 32u);
    s_end = metal::min(s_end, p.pass_page_end * 32u);
  }

  // Empty-pass fast exits for 4 MiB L2 multi-pass causal upper triangle.
  if (resumes && s_begin >= s_end) {
    if (pauses) return;
    if (p.num_splits == 1u) {
      for (uint r = 0u; r < BQ; ++r) {
        const uint q_idx = q_tile_base + r;
        if (q_idx >= total_q) break;
        const uint tok = q_idx / gqa, qh = kvh * gqa + (q_idx - tok * gqa);
        const size_t base_idx = size_t(tok) * size_t(p.n_q) + size_t(qh);
        const float lv = partial_l[base_idx], inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        const size_t out_off = base_idx * size_t(D) + size_t(sg * 32u + lane);
        direct_out[out_off] = oxil_nax_out_st(partial_out[out_off] * inv_l, attn_gate, out_off, p.has_attn_gate);
      }
      return;
    }
  }

  const uint my_q_idx = q_tile_base + lane;
  const bool my_q_ok = (my_q_idx < total_q);
  const uint my_tok = my_q_ok ? (my_q_idx / gqa) : 0u;
  const uint my_qh = my_q_ok ? (kvh * gqa + (my_q_idx - my_tok * gqa)) : 0u;
  const uint my_lpos = p.pos_base + univ_nax_tree_depth(p, my_tok);
  const uint my_q_pos = p.pos_base + my_tok;
  const uint my_k_start = (p.sliding_window > 0u && (my_lpos + 1u) > p.sliding_window)
      ? (my_lpos + 1u - p.sliding_window) : 0u;

  constexpr auto desc_qk = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_pv = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroup> op_qk;
  matmul2d<desc_pv, execution_simdgroup> op_pv;

  auto p_dummy = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(P_s[0], dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  auto v_dummy = tensor(const_cast<device bfloat*>(q_buf), dextents<int, 2>{32, 32}, array<int, 2>{1, int(D)});
  auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(p_dummy), decltype(v_dummy), float>();
  auto o_tmp = op_pv.template get_destination_cooperative_tensor<decltype(p_dummy), decltype(v_dummy), float>();

  float m_ref_r = kNegSentinel, l_tot_r = 0.0f;
  if (resumes) {
    if (my_q_ok) {
      const size_t bi = (size_t(my_tok) * size_t(p.n_q) + size_t(my_qh)) * size_t(p.num_splits) + size_t(split_id);
      const float pm_v = partial_m[bi];
      m_ref_r = (pm_v <= kNegCheck) ? kNegSentinel : (pm_v * kLog2E);
      l_tot_r = partial_l[bi];
    }
#pragma unroll
    for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
      if (!o_acc.is_valid_element(ushort(e))) continue;
      const auto idx = o_acc.get_multidimensional_index(ushort(e));
      const uint q_idx = q_tile_base + uint(idx[1]);
      if (q_idx < total_q) {
        const uint tok = q_idx / gqa, qh = kvh * gqa + (q_idx - tok * gqa);
        const size_t bi = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.num_splits) + size_t(split_id);
        o_acc[ushort(e)] = partial_out[bi * size_t(D) + size_t(sg * 32u + uint(idx[0]))];
      } else {
        o_acc[ushort(e)] = 0.0f;
      }
    }
  } else {
#pragma unroll
    for (ushort e = 0; e < o_acc.get_capacity(); ++e) if (o_acc.is_valid_element(ushort(e))) o_acc[ushort(e)] = 0.0f;
  }

  const uint kv_hb = oxil_nax_kv_head_bytes(D, KV_MODE);
  const device uint8_t* kc_h = k_cache + size_t(kvh) * size_t(p.kv_cap) * size_t(kv_hb);
  const device uint8_t* vc_h = v_cache + size_t(kvh) * size_t(p.kv_cap) * size_t(kv_hb);
  const bool pow2_slide = (p.is_sliding != 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
  const uint kv_mask = p.kv_cap - 1u;
  const bool q_contig = ((p.pass_flags & 8u) != 0u) || (p.n_kv == 1u) || (p.M == 1u);
  const float q_scale = p.attn_scale * kLog2E;

  if (s_begin < s_end) {
    const uint unmasked_lo = metal::max(s_begin, max_k_start_tile);
    uint unmasked_hi = metal::min(s_end, min_q_pos_tile + 1u);
    if (p.tree_active != 0u) unmasked_hi = metal::min(unmasked_hi, p.pos_base);
    const uint lo_off = (unmasked_lo > s_begin) ? (unmasked_lo - s_begin) : 0u;
    uint whole_begin = s_begin + (((lo_off + STEP_K - 1u) / STEP_K) * STEP_K);
    uint whole_end = (unmasked_hi > s_begin) ? (s_begin + (((unmasked_hi - s_begin) / STEP_K) * STEP_K)) : s_begin;
    if (whole_end < whole_begin) whole_begin = whole_end;

    for (uint kb = s_begin; kb < whole_begin; kb += STEP_K) {
      univ_prefill_nax_chunk_step<D, NSG, KV_MODE, false>(
          q_buf, kc_h, vc_h, kb, s_end, q_tile_base, total_q, kvh, gqa, q_contig, pow2_slide, kv_mask,
          kv_hb, q_scale, my_tok, my_q_pos, my_k_start, my_q_ok, sg, lane, p, op_qk, op_pv, o_acc, o_tmp,
          m_ref_r, l_tot_r, P_s, scratch);
    }
    for (uint kb = whole_begin; kb < whole_end; kb += STEP_K) {
      univ_prefill_nax_chunk_step<D, NSG, KV_MODE, true>(
          q_buf, kc_h, vc_h, kb, s_end, q_tile_base, total_q, kvh, gqa, q_contig, pow2_slide, kv_mask,
          kv_hb, q_scale, my_tok, my_q_pos, my_k_start, my_q_ok, sg, lane, p, op_qk, op_pv, o_acc, o_tmp,
          m_ref_r, l_tot_r, P_s, scratch);
    }
    for (uint kb = whole_end; kb < s_end; kb += STEP_K) {
      univ_prefill_nax_chunk_step<D, NSG, KV_MODE, false>(
          q_buf, kc_h, vc_h, kb, s_end, q_tile_base, total_q, kvh, gqa, q_contig, pow2_slide, kv_mask,
          kv_hb, q_scale, my_tok, my_q_pos, my_k_start, my_q_ok, sg, lane, p, op_qk, op_pv, o_acc, o_tmp,
          m_ref_r, l_tot_r, P_s, scratch);
    }
  }

  const bool write_partial = pauses || (p.num_splits > 1u);
  const float inv_l_r = (l_tot_r > 0.0f) ? (1.0f / l_tot_r) : 0.0f;
#pragma unroll
  for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
    const bool valid_e = o_acc.is_valid_element(ushort(e));
    const auto idx = valid_e ? o_acc.get_multidimensional_index(ushort(e)) : array<int, 2>{0, 0};
    const uint r = uint(idx[1]), c = uint(idx[0]);
    const float inv_l = simd_shuffle(inv_l_r, ushort(r));
    if (valid_e && (q_tile_base + r < total_q)) {
      const uint q_idx = q_tile_base + r, tok = q_idx / gqa, qh = kvh * gqa + (q_idx - tok * gqa);
      const uint d = sg * 32u + c;
      if (!write_partial) {
        const size_t out_off = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D) + size_t(d);
        direct_out[out_off] = oxil_nax_out_st(o_acc[ushort(e)] * inv_l, attn_gate, out_off, p.has_attn_gate);
      } else {
        const size_t bi = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.num_splits) + size_t(split_id);
        partial_out[bi * size_t(D) + size_t(d)] = o_acc[ushort(e)];
      }
    }
  }
  if (write_partial && sg == 0u && my_q_ok) {
    const size_t bi = (size_t(my_tok) * size_t(p.n_q) + size_t(my_qh)) * size_t(p.num_splits) + size_t(split_id);
    partial_m[bi] = (m_ref_r <= kNegCheck) ? kNegSentinel : (m_ref_r * kLn2);
    partial_l[bi] = l_tot_r;
  }
}

#define OXIL_UNIV_PREFILL_NAX_KERNEL(NAME, D_VAL, NSG_VAL, KV_M)                     \
kernel void NAME(                                                                    \
    const device bfloat* q_buf [[buffer(0)]],                                        \
    const device uint8_t* k_cache [[buffer(1)]],                                     \
    const device uint8_t* v_cache [[buffer(2)]],                                     \
    device bfloat* direct_out [[buffer(3)]],                                         \
    device float* partial_out [[buffer(4)]],                                         \
    device float* partial_m [[buffer(5)]],                                           \
    device float* partial_l [[buffer(6)]],                                           \
    constant UnivAttnParams& p [[buffer(7)]],                                        \
    const device bfloat* attn_gate [[buffer(8)]],                                    \
    uint3 tgp [[threadgroup_position_in_grid]],                                      \
    uint sg [[simdgroup_index_in_threadgroup]],                                      \
    uint lane [[thread_index_in_simdgroup]]) {                                       \
  alignas(16) threadgroup bfloat P_s[NSG_VAL][32 * 32];                              \
  alignas(16) threadgroup OxilChunkScratch<NSG_VAL> scratch;                         \
  univ_flash_attn_prefill_nax_impl<D_VAL, NSG_VAL, KV_M>(                            \
      q_buf, k_cache, v_cache, direct_out, partial_out, partial_m, partial_l,        \
      p, attn_gate, tgp, sg, lane, P_s, scratch);                                    \
}

OXIL_UNIV_PREFILL_NAX_KERNEL(univ_flash_attn_prefill_nax_d128_bf16, 128u, 4u, 0u)
OXIL_UNIV_PREFILL_NAX_KERNEL(univ_flash_attn_prefill_nax_d128_tq4,  128u, 4u, 1u)
OXIL_UNIV_PREFILL_NAX_KERNEL(univ_flash_attn_prefill_nax_d128_q4a,  128u, 4u, 2u)
OXIL_UNIV_PREFILL_NAX_KERNEL(univ_flash_attn_prefill_nax_d256_bf16, 256u, 8u, 0u)
OXIL_UNIV_PREFILL_NAX_KERNEL(univ_flash_attn_prefill_nax_d256_tq4,  256u, 8u, 1u)
OXIL_UNIV_PREFILL_NAX_KERNEL(univ_flash_attn_prefill_nax_d256_q4a,  256u, 8u, 2u)
#undef OXIL_UNIV_PREFILL_NAX_KERNEL
)";
  return src;
}

}  // namespace oxil::metal
