#pragma once

#include "attn_nax_common.hpp"

#include <string>

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP NAX Attention for:
// 1. Qwen4 QSA NAX (`D=256, 8 SGs`, BF16/F16 & Hadamard TQ4 LUT):
//    `M=32` dense (256 tok/step), `M=16` sparse (512 blocks = 8 steps), fused inv FWHT-64 + `sigmoid(gate)`.
// 2. Mistral 5 DSA NAX (`D=256, 8 SGs, MQA-16`, FP8 E4M3+UE8M0 & TQ4):
//    `M=32` dense (256 tok/step), `M=16` sparse (2048 keys = 8 steps), `M in {16,32,64}` decode Split-K!
inline std::string build_qwen4_m5_attn_nax_source(bool q4_act_is_f16 = false) {
  std::string src = build_attn_nax_common_source();
  src += q4_act_is_f16
      ? "using Q4ActT = half;\ninline float q4_ld(half v){return float(v);}\ninline half q4_st(float v){return half(metal::clamp(v,-65504.0f,65504.0f));}\n"
      : "using Q4ActT = bfloat;\ninline float q4_ld(bfloat v){return float(v);}\ninline bfloat q4_st(float v){return bfloat(v);}\n";
  src += R"(
constant half kQ4NaxTq4Lut[16] = {
    -2.7325896h, -2.0690172h, -1.6180464h, -1.2562312h, -0.9423405h, -0.6567591h, -0.3880483h, -0.1283950h,
     0.1283950h,  0.3880483h,  0.6567591h,  0.9423405h,  1.2562312h,  1.6180464h,  2.0690172h,  2.7325896h,
};
inline float q4_nax_sign(uint idx) {
  uint h = idx * 0x9E3779B9u + 0x7F4A7C15u; h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13;
  return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}
inline void q4_nax_fwht64(thread float& a, thread float& b, uint lane) {
  const float t0 = a + b, t1 = a - b; a = t0; b = t1;
#pragma unroll
  for (ushort s = 1u; s <= 16u; s <<= 1u) {
    const float oa = simd_shuffle_xor(a, s), ob = simd_shuffle_xor(b, s);
    const bool hi = (lane & uint(s)) != 0u;
    a = hi ? (oa - a) : (a + oa); b = hi ? (ob - b) : (b + ob);
  }
  a *= 0.125f; b *= 0.125f;
}

struct Q4QsaAttnParams {
  uint L, NQ, NKV, D, kv_cap; int past_len; uint is_tree; int compress, k_sel, has_sparse, splits;
  float scale; uint is_tq4, fused_w, pad0, pad1, ancestor_mask_packed[8];
};
struct M5DsaParams {
  uint T, pos_start, total_kv, n_heads, head_dim, idx_heads, idx_dim, topk, kv_mode, use_sparse;
  float attn_scale, idx_w_scale, ln_eps; uint split_k, t_off, t_sub;
};

inline bool q4_nax_tree_vis(constant Q4QsaAttnParams& p, uint q_idx, int tpos) {
  if (tpos < p.past_len) return true;
  const uint rel = uint(tpos - p.past_len);
  return (rel < p.L && rel < 16u && q_idx < 16u) &&
      ((((p.ancestor_mask_packed[q_idx >> 1u] >> ((q_idx & 1u) * 16u)) >> rel) & 1u) != 0u);
}
inline half m5_nax_fp8_h(uint8_t q) {
  const ushort u = ushort(q), s = (u & 0x80u) << 8u, em = u & 0x7Fu;
  const half fn = as_type<half>(ushort(s | ((em + 64u) << 7u)));
  const half fs = as_type<half>(ushort(s | as_type<ushort>(as_type<half>(ushort(0x2400u | (em << 7u))) - 0.015625h)));
  return (em == 0x7Fu) ? 0.0h : ((em < 8u) ? fs : fn);
}
inline half4 m5_nax_fp8_h4(uchar4 q) {
  const ushort4 u = ushort4(q), s = (u & 0x80u) << 8u, em = u & 0x7Fu;
  const half4 fn = as_type<half4>(s | ushort4((em + 64u) << 7u));
  const half4 fs = as_type<half4>(s | as_type<ushort4>(as_type<half4>(ushort4(0x2400u | (em << 7u))) - half4(0.015625h)));
  return select(select(fn, fs, em < 8u), half4(0.0h), em == 0x7Fu);
}

// Unified normal-range register-direct K/V loader (`KIND`: 0=Q4 BF16, 1=Q4 TQ4, 2=M5 FP8, 3=M5 TQ4).
template <uint KIND>
inline bfloat qm5_ld_kv(const device uint8_t* kv_main, const device half* kv_sc, int pos, uint is_v, uint d) {
  if (pos < 0) return bfloat(0.0f);
  if constexpr (KIND == 0u) return bfloat(q4_ld(reinterpret_cast<const device Q4ActT*>(kv_main)[size_t(pos) * 256u + size_t(d)]));
  else if constexpr (KIND == 1u) {
    const uint bv = uint(kv_main[size_t(pos) * 128u + size_t(d >> 1u)]);
    return bfloat(kQ4NaxTq4Lut[((d & 1u) == 0u) ? (bv & 0xFu) : (bv >> 4u)] * kv_sc[size_t(pos) * 4u + size_t(d >> 6u)]);
  } else if constexpr (KIND == 2u) {
    const device uint8_t* row = kv_main + size_t(pos) * 528u;
    return bfloat(float(m5_nax_fp8_h(row[is_v * 256u + d])) * reinterpret_cast<const device float*>(row + 512u)[is_v * 2u + (d >> 7u)]);
  } else {
    const device uint8_t* row = kv_main + size_t(pos) * 288u;
    const half2 sp = reinterpret_cast<const device half2*>(row + 256u)[is_v * 4u + (d >> 6u)];
    const uint bv = uint(row[is_v * 128u + (d >> 1u)]), nib = ((d & 1u) == 0u) ? (bv & 0xFu) : (bv >> 4u);
    return bfloat(fma(float(as_type<bfloat>(ushort(nib | 0x4300u)) - 128.0bf), float(sp.x), float(sp.y)));
  }
}

template <uint KIND, typename CT>
inline void qm5_fill_kv_ct(thread CT& ct, const device uint8_t* kv_main, const device half* kv_sc,
                           const threadgroup int* pos32, uint is_v, uint d_base) {
#pragma unroll
  for (ushort e = 0; e < ct.get_capacity(); ++e) {
    if (!ct.is_valid_element(ushort(e))) continue;
    const auto idx = ct.get_multidimensional_index(ushort(e));
    ct[ushort(e)] = qm5_ld_kv<KIND>(kv_main, kv_sc, pos32[uint(idx[1])], is_v, d_base + uint(idx[0]));
  }
}

// Shared Phase-2 optimistic/guarded-raise PV accumulation for BOTH Qwen4 QSA & Mistral 5 DSA (8 SGs, D=256).
template <uint M_TILE, uint KIND, typename PMatOp, typename VCT, typename OAccCT>
inline void qm5_phase2_pv_step(
    const device uint8_t* vc_h, const device half* vs_h, uint step_base, uint step_end, uint sg, uint lane,
    thread const PMatOp& op_pv, thread VCT& v_ct, thread OAccCT& o_acc, thread OAccCT& o_tmp,
    thread float& m_ref_r, thread float& l_tot_r,
    threadgroup bfloat (*P_s)[M_TILE * 32], threadgroup OxilChunkScratch<8u>& scratch, threadgroup int (*pg_pos)[32]) {
  bool row_raised = false;
  float new_ref = m_ref_r;
  if (lane < M_TILE) {
#pragma unroll
    for (uint pg = 0u; pg < 8u; ++pg) {
      const float pl = scratch.lsum[pg][lane];
      if (pl > 0.0f) {
        const float pr = scratch.ref[pg][lane];
        if ((m_ref_r <= kNegCheck) || (pr != m_ref_r)) row_raised = true;
        new_ref = metal::max(new_ref, pr);
      }
    }
  }
  const bool any_raise = simd_any(row_raised);
  const uint d_sg = sg * 32u;
  if (!any_raise) {
#pragma unroll
    for (uint pg = 0u; pg < 8u; ++pg) {
      if (step_base + pg * 32u >= step_end) break;
      auto p_t = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(P_s[pg], dextents<int, 2>{32, int(M_TILE)}, array<int, 2>{1, 32});
      qm5_fill_kv_ct<KIND>(v_ct, vc_h, vs_h, pg_pos[pg], 1u, d_sg);
      op_pv.run(p_t, v_ct, o_acc);
      if (lane < M_TILE) l_tot_r += scratch.lsum[pg][lane];
    }
  } else {
    const float alpha_old = (lane < M_TILE && m_ref_r > kNegCheck && new_ref > kNegCheck) ? oxil_nax_exp2_f(m_ref_r - new_ref) : 0.0f;
#pragma unroll
    for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
      const bool ve = o_acc.is_valid_element(ushort(e));
      const float alp = simd_shuffle(alpha_old, ushort(ve ? uint(o_acc.get_multidimensional_index(ushort(e))[1]) : 0u));
      if (ve) o_acc[ushort(e)] *= alp;
    }
    if (lane < M_TILE) l_tot_r *= alpha_old;
#pragma unroll
    for (uint pg = 0u; pg < 8u; ++pg) {
      if (step_base + pg * 32u >= step_end) break;
      const float pl = (lane < M_TILE) ? scratch.lsum[pg][lane] : 0.0f;
      const float pr = (lane < M_TILE) ? scratch.ref[pg][lane] : kNegSentinel;
      const float beta_p = (pl > 0.0f && new_ref > kNegCheck) ? oxil_nax_exp2_f(pr - new_ref) : 0.0f;
      if (lane < M_TILE) l_tot_r = fma(pl, beta_p, l_tot_r);
#pragma unroll
      for (ushort e = 0; e < o_tmp.get_capacity(); ++e) if (o_tmp.is_valid_element(ushort(e))) o_tmp[ushort(e)] = 0.0f;
      auto p_t = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(P_s[pg], dextents<int, 2>{32, int(M_TILE)}, array<int, 2>{1, 32});
      qm5_fill_kv_ct<KIND>(v_ct, vc_h, vs_h, pg_pos[pg], 1u, d_sg);
      op_pv.run(p_t, v_ct, o_tmp);
#pragma unroll
      for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
        const bool ve = o_acc.is_valid_element(ushort(e));
        const float bp = simd_shuffle(beta_p, ushort(ve ? uint(o_acc.get_multidimensional_index(ushort(e))[1]) : 0u));
        if (ve) o_acc[ushort(e)] = fma(o_tmp[ushort(e)], bp, o_acc[ushort(e)]);
      }
    }
    if (lane < M_TILE) m_ref_r = new_ref;
  }
}

// === Part 1: Qwen4 QSA NAX (`D=256, 8 SGs`, M=32 dense 256 tok/step, M=16 sparse 512 blks = 8 steps) ===
template <uint M_TILE, bool IS_SPARSE, bool IS_TQ4>
inline void q4_qsa_attn_nax_impl(
    const device Q4ActT* q_buf, const device uint8_t* k_main, const device half* k_sc,
    const device uint8_t* v_main, const device half* v_sc, const device int* top_blocks,
    device Q4ActT* out_direct, device float* part_o, device float* part_m, device float* part_l,
    constant Q4QsaAttnParams& p, const device Q4ActT* fused, uint3 tgp, uint sg, uint lane,
    threadgroup bfloat (*P_s)[M_TILE * 32], threadgroup OxilChunkScratch<8u>& scratch,
    threadgroup bfloat (*q_tmp)[64], threadgroup int (*pg_pos)[32]) {
  constexpr uint KIND = IS_TQ4 ? 1u : 0u;
  const uint kv_h = tgp.y, gqa = p.NQ / p.NKV, splits_u = uint(metal::max(p.splits, 1));
  const bool has_fork = (p.is_tree != 0u);
  const uint sp = tgp.z % splits_u, z_blk = tgp.z / splits_u, total_q = IS_SPARSE ? gqa : (p.L * gqa);
  if (kv_h >= p.NKV || (IS_SPARSE ? (z_blk >= p.L) : (z_blk * M_TILE >= total_q))) return;
  const uint q_tile_base = IS_SPARSE ? 0u : (z_blk * M_TILE), sp_q_idx = IS_SPARSE ? z_blk : 0u;

  const size_t kv_stride = size_t(p.kv_cap) * (IS_TQ4 ? 128u : 512u);
  const device uint8_t* kc_h = k_main + size_t(kv_h) * kv_stride, *vc_h = v_main + size_t(kv_h) * kv_stride;
  const device half* ks_h = IS_TQ4 ? (k_sc + size_t(kv_h) * size_t(p.kv_cap) * 4u) : nullptr;
  const device half* vs_h = IS_TQ4 ? (v_sc + size_t(kv_h) * size_t(p.kv_cap) * 4u) : nullptr;

  constexpr auto d_qk = matmul2d_descriptor(int(M_TILE), 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d_pv = matmul2d_descriptor(int(M_TILE), 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_qk, execution_simdgroup> op_qk; matmul2d<d_pv, execution_simdgroup> op_pv;
  auto p_dummy = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(P_s[0], dextents<int, 2>{32, int(M_TILE)}, array<int, 2>{1, 32});
  auto v_ct = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(p_dummy), decltype(v_ct), float>();
  auto o_tmp = op_pv.template get_destination_cooperative_tensor<decltype(p_dummy), decltype(v_ct), float>();
#pragma unroll
  for (ushort e = 0; e < o_acc.get_capacity(); ++e) if (o_acc.is_valid_element(ushort(e))) o_acc[ushort(e)] = 0.0f;

  const bool my_ok = (lane < M_TILE) && (q_tile_base + lane < total_q);
  const uint my_q_idx = IS_SPARSE ? sp_q_idx : (my_ok ? ((q_tile_base + lane) / gqa) : 0u);
  const uint my_qh = kv_h * gqa + (IS_SPARSE ? lane : (my_ok ? ((q_tile_base + lane) % gqa) : 0u));
  const int my_q_end = p.past_len + int(my_q_idx) + 1;
  const int max_q_end = IS_SPARSE ? (p.past_len + int(sp_q_idx) + 1) : (p.past_len + int(metal::min(total_q - 1u, q_tile_base + M_TILE - 1u) / gqa) + 1);
  const int complete_blks = (IS_SPARSE && has_fork) ? (p.past_len / 4) : (max_q_end / 4);
  const int n_blks_tot = IS_SPARSE ? p.k_sel : complete_blks;
  const int b_start = (int(sp) * n_blks_tot) / int(splits_u), b_end = ((int(sp) + 1) * n_blks_tot) / int(splits_u);
  const int blk_toks = metal::max(0, (b_end - b_start) * 4), tail_start = complete_blks * 4;
  const uint total_step_toks = uint(blk_toks + ((int(sp) == int(splits_u) - 1) ? metal::max(0, max_q_end - tail_start) : 0));
  const size_t blk_base = size_t(sp_q_idx) * size_t(p.k_sel);
  const float q_scale = p.scale * kLog2E;

  float m_ref_r = kNegSentinel, l_tot_r = 0.0f;
  auto q_ct0 = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto k_ct0 = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  uint my_q_rmask = 0u;
#pragma unroll
  for (ushort e = 0; e < q_ct0.get_capacity(); ++e)
    if (q_ct0.is_valid_element(ushort(e))) my_q_rmask |= (1u << uint(q_ct0.get_multidimensional_index(ushort(e))[1]));

  for (uint step_t = 0u; step_t < total_step_toks; step_t += 256u) {
    const uint sg_t0 = step_t + sg * 32u;
    const bool sg_act = (sg_t0 < total_step_toks);
    int tpos_l = -1;
    if (sg_act) {
      const uint idx_t = sg_t0 + lane;
      if (idx_t < uint(blk_toks)) {
        const int bi = b_start + int(idx_t >> 2u), blk = IS_SPARSE ? top_blocks[blk_base + size_t(bi)] : bi;
        if (blk >= 0 && blk < complete_blks) {
          const int cand = blk * 4 + int(idx_t & 3u);
          if (!IS_SPARSE || !has_fork || q4_nax_tree_vis(p, sp_q_idx, cand)) tpos_l = cand;
        }
      } else if (idx_t < total_step_toks) {
        const int cand = tail_start + int(idx_t - uint(blk_toks));
        if (cand < max_q_end && (!IS_SPARSE || !has_fork || q4_nax_tree_vis(p, sp_q_idx, cand))) tpos_l = cand;
      }
    }
    pg_pos[sg][lane] = tpos_l;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_act) {
      auto s_ct = op_qk.template get_destination_cooperative_tensor<decltype(q_ct0), decltype(k_ct0), float>();
#pragma unroll
      for (ushort e = 0; e < s_ct.get_capacity(); ++e) if (s_ct.is_valid_element(ushort(e))) s_ct[ushort(e)] = 0.0f;
      if constexpr (!IS_TQ4) {
        for (uint db = 0u; db < 8u; ++db) {
          const uint d_off = db * 32u;
#pragma unroll
          for (ushort e = 0; e < q_ct0.get_capacity(); ++e) {
            if (!q_ct0.is_valid_element(ushort(e))) continue;
            const auto idx = q_ct0.get_multidimensional_index(ushort(e));
            const uint r = uint(idx[1]);
            if (q_tile_base + r < total_q) {
              const uint qi = IS_SPARSE ? sp_q_idx : ((q_tile_base + r) / gqa), qh = kv_h * gqa + (IS_SPARSE ? r : ((q_tile_base + r) % gqa));
              q_ct0[ushort(e)] = bfloat(q4_ld(q_buf[(size_t(qh) * size_t(p.L) + size_t(qi)) * 256u + d_off + uint(idx[0])]));
            } else { q_ct0[ushort(e)] = bfloat(0.0f); }
          }
          qm5_fill_kv_ct<0u>(k_ct0, kc_h, ks_h, pg_pos[sg], 0u, d_off);
          op_qk.run(q_ct0, k_ct0, s_ct);
        }
      } else {
        auto q_ct1 = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        for (uint b64 = 0u; b64 < 4u; ++b64) {
          const uint d64 = b64 * 64u;
          for (uint r = 0u; r < M_TILE; ++r) {
            float qa = 0.0f, qb = 0.0f;
            if (q_tile_base + r < total_q) {
              const uint qi = IS_SPARSE ? sp_q_idx : ((q_tile_base + r) / gqa), qh = kv_h * gqa + (IS_SPARSE ? r : ((q_tile_base + r) % gqa));
              const device Q4ActT* qp = q_buf + (size_t(qh) * size_t(p.L) + size_t(qi)) * 256u;
              const uint g0 = d64 + lane * 2u;
              qa = q4_ld(qp[g0]) * q4_nax_sign(g0); qb = q4_ld(qp[g0 + 1u]) * q4_nax_sign(g0 + 1u);
              q4_nax_fwht64(qa, qb, lane);
            }
            q_tmp[sg][lane * 2u] = bfloat(qa); q_tmp[sg][lane * 2u + 1u] = bfloat(qb);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((my_q_rmask & (1u << r)) != 0u) {
#pragma unroll
              for (ushort e = 0; e < q_ct0.get_capacity(); ++e) {
                if (!q_ct0.is_valid_element(ushort(e))) continue;
                const auto idx = q_ct0.get_multidimensional_index(ushort(e));
                if (uint(idx[1]) == r) { q_ct0[ushort(e)] = q_tmp[sg][uint(idx[0])]; q_ct1[ushort(e)] = q_tmp[sg][32u + uint(idx[0])]; }
              }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
          qm5_fill_kv_ct<1u>(k_ct0, kc_h, ks_h, pg_pos[sg], 0u, d64);       op_qk.run(q_ct0, k_ct0, s_ct);
          qm5_fill_kv_ct<1u>(k_ct0, kc_h, ks_h, pg_pos[sg], 0u, d64 + 32u); op_qk.run(q_ct1, k_ct0, s_ct);
        }
      }
#pragma unroll
      for (ushort e = 0; e < s_ct.get_capacity(); ++e) {
        const bool ve = s_ct.is_valid_element(ushort(e));
        const auto idx = ve ? s_ct.get_multidimensional_index(ushort(e)) : array<int, 2>{0, 0};
        const uint r = uint(idx[1]), r_qi = simd_shuffle(my_q_idx, ushort(r));
        const bool r_ok = (simd_shuffle(uint(my_ok), ushort(r)) != 0u);
        const int r_qend = int(simd_shuffle(uint(my_q_end), ushort(r)));
        if (ve) {
          const int tp = pg_pos[sg][uint(idx[0])];
          bool vis = r_ok && (tp >= 0) && (tp < r_qend);
          if (!IS_SPARSE && has_fork && vis) vis = q4_nax_tree_vis(p, r_qi, tp);
          s_ct[ushort(e)] = vis ? (s_ct[ushort(e)] * q_scale) : kNegSentinel;
        }
      }
      oxil_nax_page_softmax<M_TILE, 8u, decltype(op_qk), decltype(q_ct0), decltype(k_ct0)>(op_qk, s_ct, m_ref_r, sg, lane, P_s[sg], scratch);
    } else if (lane < M_TILE) { scratch.ref[sg][lane] = kNegSentinel; scratch.lsum[sg][lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier #1
    qm5_phase2_pv_step<M_TILE, KIND>(vc_h, vs_h, step_t, total_step_toks, sg, lane, op_pv, v_ct,
                                     o_acc, o_tmp, m_ref_r, l_tot_r, P_s, scratch, pg_pos);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier #2
  }

  if (splits_u > 1u) {
#pragma unroll
    for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
      if (!o_acc.is_valid_element(ushort(e))) continue;
      const auto idx = o_acc.get_multidimensional_index(ushort(e));
      const uint r = uint(idx[1]);
      if (q_tile_base + r >= total_q) continue;
      const uint qi = IS_SPARSE ? sp_q_idx : ((q_tile_base + r) / gqa), qh = kv_h * gqa + (IS_SPARSE ? r : ((q_tile_base + r) % gqa));
      part_o[((size_t(qh) * size_t(p.L) + size_t(qi)) * size_t(splits_u) + size_t(sp)) * 256u + size_t(sg * 32u + uint(idx[0]))] = o_acc[ushort(e)];
    }
    if (sg == 0u && my_ok) {
      const size_t slot = (size_t(my_qh) * size_t(p.L) + size_t(my_q_idx)) * size_t(splits_u) + size_t(sp);
      part_m[slot] = (m_ref_r <= kNegCheck) ? kNegSentinel : (m_ref_r * kLn2); part_l[slot] = l_tot_r;
    }
    return;
  }
  if constexpr (!IS_TQ4) {
    const float inv_l_r = (lane < M_TILE && l_tot_r > 0.0f) ? (1.0f / l_tot_r) : 0.0f;
#pragma unroll
    for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
      const bool ve = o_acc.is_valid_element(ushort(e));
      const auto idx = ve ? o_acc.get_multidimensional_index(ushort(e)) : array<int, 2>{0, 0};
      const uint r = uint(idx[1]), d = sg * 32u + uint(idx[0]);
      const float inv_l = simd_shuffle(inv_l_r, ushort(r));
      if (ve && (q_tile_base + r < total_q)) {
        const uint qi = IS_SPARSE ? sp_q_idx : ((q_tile_base + r) / gqa), qh = kv_h * gqa + (IS_SPARSE ? r : ((q_tile_base + r) % gqa));
        const float rv = q4_ld(q4_st(o_acc[ushort(e)] * inv_l));
        if (p.fused_w > 0u) {
          const device Q4ActT* gp = fused + size_t(qi) * size_t(p.fused_w) + size_t(qh) * 512u + 256u;
          out_direct[(size_t(qi) * size_t(p.NQ) + size_t(qh)) * 256u + d] = q4_st(rv * q4_ld(q4_st(oxil_nax_sigmoid(q4_ld(gp[d])))));
        } else { out_direct[(size_t(qh) * size_t(p.L) + size_t(qi)) * 256u + d] = q4_st(rv); }
      }
    }
  } else {
    constexpr uint SLAB_R = M_TILE >> 1u;
    threadgroup float* out_s = reinterpret_cast<threadgroup float*>(P_s);
    if (sg == 0u && lane < M_TILE) scratch.lsum[0][lane] = (l_tot_r > 0.0f) ? (1.0f / l_tot_r) : 0.0f;
    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint r0 = pass * SLAB_R;
#pragma unroll
      for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
        if (!o_acc.is_valid_element(ushort(e))) continue;
        const auto idx = o_acc.get_multidimensional_index(ushort(e));
        const uint r = uint(idx[1]);
        if (r >= r0 && r < r0 + SLAB_R) out_s[(r - r0) * 256u + sg * 32u + uint(idx[0])] = o_acc[ushort(e)];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint g0 = (sg & 3u) * 64u + lane * 2u;
      for (uint lr = (sg >> 2u); lr < SLAB_R; lr += 2u) {
        const uint r = r0 + lr;
        if (q_tile_base + r >= total_q) continue;
        const float inv_l = scratch.lsum[0][r];
        float a = out_s[lr * 256u + g0] * inv_l, b = out_s[lr * 256u + g0 + 1u] * inv_l;
        q4_nax_fwht64(a, b, lane);
        const float r_0 = q4_ld(q4_st(a * q4_nax_sign(g0))), r_1 = q4_ld(q4_st(b * q4_nax_sign(g0 + 1u)));
        const uint qi = IS_SPARSE ? sp_q_idx : ((q_tile_base + r) / gqa), qh = kv_h * gqa + (IS_SPARSE ? r : ((q_tile_base + r) % gqa));
        if (p.fused_w > 0u) {
          const device Q4ActT* gp = fused + size_t(qi) * size_t(p.fused_w) + size_t(qh) * 512u + 256u;
          device Q4ActT* op = out_direct + (size_t(qi) * size_t(p.NQ) + size_t(qh)) * 256u;
          op[g0] = q4_st(r_0 * q4_ld(q4_st(oxil_nax_sigmoid(q4_ld(gp[g0])))));
          op[g0 + 1u] = q4_st(r_1 * q4_ld(q4_st(oxil_nax_sigmoid(q4_ld(gp[g0 + 1u])))));
        } else {
          device Q4ActT* op = out_direct + (size_t(qh) * size_t(p.L) + size_t(qi)) * 256u;
          op[g0] = q4_st(r_0); op[g0 + 1u] = q4_st(r_1);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

#define OXIL_Q4_QSA_NAX_KERNEL(NAME, MT, SP_B, TQ_B) \
kernel void NAME(const device Q4ActT* q [[buffer(0)]], const device uint8_t* km [[buffer(1)]], const device half* ks [[buffer(2)]], \
    const device uint8_t* vm [[buffer(3)]], const device half* vs [[buffer(4)]], const device int* tb [[buffer(5)]], \
    device Q4ActT* od [[buffer(6)]], device float* po [[buffer(7)]], device float* pm [[buffer(8)]], device float* pl [[buffer(9)]], \
    constant Q4QsaAttnParams& p [[buffer(10)]], const device Q4ActT* fu [[buffer(11)]], \
    uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  alignas(16) threadgroup bfloat P_s[8][MT * 32], q_tmp[8][64]; alignas(16) threadgroup OxilChunkScratch<8u> sc; alignas(16) threadgroup int pp[8][32]; \
  q4_qsa_attn_nax_impl<MT, SP_B, TQ_B>(q, km, ks, vm, vs, tb, od, po, pm, pl, p, fu, tgp, sg, lane, P_s, sc, q_tmp, pp); }
OXIL_Q4_QSA_NAX_KERNEL(oxil_q4_qsa_attn_nax_dense_bf16,  32u, false, false)
OXIL_Q4_QSA_NAX_KERNEL(oxil_q4_qsa_attn_nax_dense_tq4,   32u, false, true)
OXIL_Q4_QSA_NAX_KERNEL(oxil_q4_qsa_attn_nax_sparse_bf16, 16u, true,  false)
OXIL_Q4_QSA_NAX_KERNEL(oxil_q4_qsa_attn_nax_sparse_tq4,  16u, true,  true)
#undef OXIL_Q4_QSA_NAX_KERNEL

// === Part 2: Mistral 5 DSA NAX (`D=256, 8 SGs, MQA-16`, FP8 E4M3+UE8M0 & TQ4) ===
template <uint M_TILE, bool IS_SPARSE, uint KV_MODE>
inline void m5_dsa_attn_nax_page_impl(
    const device bfloat* q_in, const device uint8_t* kv_cache, const device int* topk_idx,
    device bfloat* out_bf16, device float* part_o, device float* part_m, device float* part_l,
    constant M5DsaParams& p, uint3 tgp, uint sg, uint lane,
    threadgroup bfloat (*P_s)[M_TILE * 32], threadgroup OxilChunkScratch<8u>& scratch, threadgroup int (*pg_pos)[32]) {
  constexpr uint KIND = (KV_MODE == 0u) ? 2u : 3u;
  const uint sk = tgp.x, t0 = IS_SPARSE ? tgp.y : (tgp.y * 2u);
  if (t0 >= p.T) return;
  const uint nt = IS_SPARSE ? 1u : metal::min(2u, p.T - t0), n_rows = nt * 16u;
  const uint causal_max = p.pos_start + t0 + nt, n_keys = IS_SPARSE ? p.topk : causal_max;
  const uint splits_u = metal::max(p.split_k, 1u), chunk = (n_keys + splits_u - 1u) / splits_u;
  const uint k_begin = metal::min(n_keys, sk * chunk), k_end = metal::min(n_keys, k_begin + chunk);
  const device int* t_idx = IS_SPARSE ? (topk_idx + size_t(t0) * size_t(p.topk)) : nullptr;

  constexpr auto d_qk = matmul2d_descriptor(int(M_TILE), 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d_pv = matmul2d_descriptor(int(M_TILE), 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_qk, execution_simdgroup> op_qk; matmul2d<d_pv, execution_simdgroup> op_pv;
  auto q_t_full = tensor(const_cast<device bfloat*>(q_in + size_t(t0) * 16u * 256u), dextents<int, 2>{256, int(n_rows)}, array<int, 2>{1, 256});
  auto p_dummy = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(P_s[0], dextents<int, 2>{32, int(M_TILE)}, array<int, 2>{1, 32});
  auto v_ct = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(p_dummy), decltype(v_ct), float>();
  auto o_tmp = op_pv.template get_destination_cooperative_tensor<decltype(p_dummy), decltype(v_ct), float>();
#pragma unroll
  for (ushort e = 0; e < o_acc.get_capacity(); ++e) if (o_acc.is_valid_element(ushort(e))) o_acc[ushort(e)] = 0.0f;

  float m_ref_r = kNegSentinel, l_tot_r = 0.0f;
  const float q_scale = p.attn_scale * kLog2E;
  const uint my_causal = p.pos_start + t0 + (lane >> 4u) + 1u;

  for (uint step_k = k_begin; step_k < k_end; step_k += 256u) {
    const uint sg_k0 = step_k + sg * 32u;
    const bool sg_act = (sg_k0 < k_end);
    int pos_l = -1;
    if (sg_act && (sg_k0 + lane < k_end)) { const int c = IS_SPARSE ? t_idx[sg_k0 + lane] : int(sg_k0 + lane); if (c >= 0 && uint(c) < causal_max) pos_l = c; }
    pg_pos[sg][lane] = pos_l;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_act) {
      auto q_sl0 = q_t_full.template slice<32, dynamic_extent>(0, 0);
      auto k_ct = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
      auto s_ct = op_qk.template get_destination_cooperative_tensor<decltype(q_sl0), decltype(k_ct), float>();
#pragma unroll
      for (ushort e = 0; e < s_ct.get_capacity(); ++e) if (s_ct.is_valid_element(ushort(e))) s_ct[ushort(e)] = 0.0f;
      for (uint db = 0u; db < 8u; ++db) {
        auto q_sl = q_t_full.template slice<32, dynamic_extent>(int(db * 32u), 0);
        qm5_fill_kv_ct<KIND>(k_ct, kv_cache, nullptr, pg_pos[sg], 0u, db * 32u);
        op_qk.run(q_sl, k_ct, s_ct);
      }
#pragma unroll
      for (ushort e = 0; e < s_ct.get_capacity(); ++e) {
        const bool ve = s_ct.is_valid_element(ushort(e));
        const auto idx = ve ? s_ct.get_multidimensional_index(ushort(e)) : array<int, 2>{0, 0};
        const uint r = uint(idx[1]), rc = simd_shuffle(my_causal, ushort(r));
        if (ve) { const int kp = pg_pos[sg][uint(idx[0])]; s_ct[ushort(e)] = ((r < n_rows) && (kp >= 0) && (uint(kp) < rc)) ? (s_ct[ushort(e)] * q_scale) : kNegSentinel; }
      }
      oxil_nax_page_softmax<M_TILE, 8u, decltype(op_qk), decltype(q_sl0), decltype(k_ct)>(op_qk, s_ct, m_ref_r, sg, lane, P_s[sg], scratch);
    } else if (lane < M_TILE) { scratch.ref[sg][lane] = kNegSentinel; scratch.lsum[sg][lane] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier #1
    qm5_phase2_pv_step<M_TILE, KIND>(kv_cache, nullptr, step_k, k_end, sg, lane, op_pv, v_ct,
                                     o_acc, o_tmp, m_ref_r, l_tot_r, P_s, scratch, pg_pos);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier #2
  }
  const float inv_l_r = (lane < M_TILE && l_tot_r > 0.0f) ? (1.0f / l_tot_r) : 0.0f;
#pragma unroll
  for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
    const bool ve = o_acc.is_valid_element(ushort(e));
    const auto idx = ve ? o_acc.get_multidimensional_index(ushort(e)) : array<int, 2>{0, 0};
    const uint r = uint(idx[1]), d = sg * 32u + uint(idx[0]);
    const float inv_l = simd_shuffle(inv_l_r, ushort(r));
    if (ve && r < n_rows) {
      const uint t = t0 + (r >> 4u), h = r & 15u;
      if (splits_u == 1u) out_bf16[(size_t(t) * 16u + size_t(h)) * 256u + d] = bfloat(o_acc[ushort(e)] * inv_l);
      else part_o[((size_t(t) * 16u + size_t(h)) * size_t(splits_u) + size_t(sk)) * 256u + d] = o_acc[ushort(e)];
    }
  }
  if (splits_u > 1u && sg == 0u && lane < n_rows) {
    const size_t slot = (size_t(t0 + (lane >> 4u)) * 16u + size_t(lane & 15u)) * size_t(splits_u) + size_t(sk);
    part_m[slot] = (m_ref_r <= kNegCheck) ? kNegSentinel : (m_ref_r * kLn2); part_l[slot] = l_tot_r;
  }
}

#define OXIL_M5_DSA_PAGE_KERNEL(NAME, MT, SP_B, KVM) \
kernel void NAME(const device bfloat* q [[buffer(0)]], const device uint8_t* kv [[buffer(1)]], \
    const device int* ti [[buffer(2)]], device bfloat* ob [[buffer(3)]], device float* po [[buffer(4)]], \
    device float* pm [[buffer(5)]], device float* pl [[buffer(6)]], constant M5DsaParams& p [[buffer(7)]], \
    uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  alignas(16) threadgroup bfloat P_s[8][MT * 32]; alignas(16) threadgroup OxilChunkScratch<8u> sc; alignas(16) threadgroup int pp[8][32]; \
  m5_dsa_attn_nax_page_impl<MT, SP_B, KVM>(q, kv, ti, ob, po, pm, pl, p, tgp, sg, lane, P_s, sc, pp); }
OXIL_M5_DSA_PAGE_KERNEL(oxil_m5_dsa_attn_nax_dense_fp8,  32u, false, 0u)
OXIL_M5_DSA_PAGE_KERNEL(oxil_m5_dsa_attn_nax_dense_tq4,  32u, false, 1u)
OXIL_M5_DSA_PAGE_KERNEL(oxil_m5_dsa_attn_nax_sparse_fp8, 16u, true,  0u)
OXIL_M5_DSA_PAGE_KERNEL(oxil_m5_dsa_attn_nax_sparse_tq4, 16u, true,  1u)
#undef OXIL_M5_DSA_PAGE_KERNEL

inline void m5_dsa_stage16(const device uint8_t* kv_cache, const device int* t_idx, bool sparse,
                           uint kb, uint k_cnt, uint causal_max, uint kv_mode, uint is_v, uint tid, threadgroup bfloat* dst) {
#pragma unroll
  for (uint it = 0u; it < 2u; ++it) {
    const uint idx = tid + it * 256u, kr = idx >> 5u, d0 = (idx & 31u) * 8u;
    threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(dst + kr * 256u + d0);
    int pos = -1;
    if (kr < k_cnt) { const int cand = sparse ? t_idx[kb + kr] : int(kb + kr); if (cand >= 0 && uint(cand) < causal_max) pos = cand; }
    if (pos < 0) { d4[0] = bfloat4(bfloat(0.0f)); d4[1] = bfloat4(bfloat(0.0f)); }
    else if (kv_mode == 0u) {
      const device uint8_t* row = kv_cache + size_t(pos) * 528u;
      const float sc = reinterpret_cast<const device float*>(row + 512u)[is_v * 2u + (d0 >> 7u)];
      const uint2 qb = *reinterpret_cast<const device uint2*>(row + is_v * 256u + d0);
      d4[0] = bfloat4(float4(m5_nax_fp8_h4(as_type<uchar4>(qb.x))) * sc);
      d4[1] = bfloat4(float4(m5_nax_fp8_h4(as_type<uchar4>(qb.y))) * sc);
    } else {
      const device uint8_t* row = kv_cache + size_t(pos) * 288u;
      const half2 sp = reinterpret_cast<const device half2*>(row + 256u)[is_v * 4u + (d0 >> 6u)];
      const uint32_t w4 = *reinterpret_cast<const device uint32_t*>(row + is_v * 128u + (d0 >> 1u));
      const float sc = float(sp.x), lo = float(sp.y);
      const bfloat2 n04 = as_type<bfloat2>((w4 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 n15 = as_type<bfloat2>(((w4 >> 4u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 n26 = as_type<bfloat2>(((w4 >> 8u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 n37 = as_type<bfloat2>(((w4 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      d4[0] = bfloat4(fma(float4(n04.x, n15.x, n26.x, n37.x), sc, lo));
      d4[1] = bfloat4(fma(float4(n04.y, n15.y, n26.y, n37.y), sc, lo));
    }
  }
}

template <uint M_TILE>
inline void m5_dsa_attn_nax_decode_impl(
    const device bfloat* q_in, const device uint8_t* kv_cache, const device int* topk_idx,
    device bfloat* out_bf16, device float* part_o, device float* part_m, device float* part_l,
    constant M5DsaParams& p, uint3 tgp, uint tid, uint sg, uint lane,
    threadgroup bfloat (*kv_s)[16 * 256], threadgroup float* S_s,
    threadgroup float* m_ref_s, threadgroup float* l_tot_s, threadgroup float* alpha_s, threadgroup atomic_uint* any_rescale_s) {
  constexpr uint T_TILE = M_TILE >> 4u;
  const uint sk = tgp.x, t0 = tgp.y * T_TILE;
  if (t0 >= p.T) return;
  const uint nt = metal::min(T_TILE, p.T - t0), n_rows = nt * 16u, causal_max = p.pos_start + t0 + nt;
  const bool sparse = (M_TILE == 16u) && (p.use_sparse != 0u) && (causal_max > p.topk);
  const uint n_keys = sparse ? p.topk : causal_max, splits_u = metal::max(p.split_k, 1u);
  const uint chunk = (n_keys + splits_u - 1u) / splits_u, k_begin = metal::min(n_keys, sk * chunk), k_end = metal::min(n_keys, k_begin + chunk);
  const device int* t_idx = sparse ? (topk_idx + size_t(t0) * size_t(p.topk)) : nullptr;
  if (tid < M_TILE) { m_ref_s[tid] = kNegSentinel; l_tot_s[tid] = 0.0f; alpha_s[tid] = 1.0f; }

  constexpr auto d_qk = matmul2d_descriptor(int(M_TILE), 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d_pv = matmul2d_descriptor(int(M_TILE), 64, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_qk, execution_simdgroups<8>> op_qk; matmul2d<d_pv, execution_simdgroups<8>> op_pv;
  auto q_t = tensor(const_cast<device bfloat*>(q_in + size_t(t0) * 16u * 256u), dextents<int, 2>{256, int(n_rows)}, array<int, 2>{1, 256});
  auto k_t = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(kv_s[0], dextents<int, 2>{256, 16}, array<int, 2>{1, 256});
  auto v_t = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(kv_s[1], dextents<int, 2>{256, 16}, array<int, 2>{1, 256});
  auto p_t = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(reinterpret_cast<threadgroup bfloat*>(S_s), dextents<int, 2>{16, int(M_TILE)}, array<int, 2>{1, 32});
  auto v_sl0 = v_t.template slice<64, 16>(0, 0);
  auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_sl0), float>();
  auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_sl0), float>();
  auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_sl0), float>();
  auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_sl0), float>();
#pragma unroll
  for (ushort e = 0; e < o0.get_capacity(); ++e)
    if (o0.is_valid_element(ushort(e))) { o0[ushort(e)] = 0.0f; o1[ushort(e)] = 0.0f; o2[ushort(e)] = 0.0f; o3[ushort(e)] = 0.0f; }

  const uint n_pages = (k_end > k_begin) ? ((k_end - k_begin + 15u) >> 4u) : 0u;
  const float q_scale = p.attn_scale * kLog2E;
  if (n_pages > 0u) m5_dsa_stage16(kv_cache, t_idx, sparse, k_begin, metal::min(16u, k_end - k_begin), causal_max, p.kv_mode, 0u, tid, kv_s[0]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint pg = 0u; pg < n_pages; ++pg) {
    const uint kb = k_begin + pg * 16u, k_cnt = metal::min(16u, k_end - kb);
    if (tid == 0u) atomic_store_explicit(any_rescale_s, 0u, memory_order_relaxed);
    auto qs0 = q_t.template slice<32, dynamic_extent>(0, 0); auto ks0 = k_t.template slice<32, 16>(0, 0);
    auto s_ct = op_qk.template get_destination_cooperative_tensor<decltype(qs0), decltype(ks0), float>();
#pragma unroll
    for (ushort e = 0; e < s_ct.get_capacity(); ++e) if (s_ct.is_valid_element(ushort(e))) s_ct[ushort(e)] = 0.0f;
    for (uint dk = 0u; dk < 256u; dk += 32u) {
      auto qs = q_t.template slice<32, dynamic_extent>(int(dk), 0); auto ks = k_t.template slice<32, 16>(int(dk), 0);
      op_qk.run(qs, ks, s_ct);
    }
    s_ct.store(tensor<threadgroup float, dextents<int, 2>, tensor_inline>(S_s, dextents<int, 2>{16, int(M_TILE)}, array<int, 2>{1, 16}));
    m5_dsa_stage16(kv_cache, t_idx, sparse, kb, k_cnt, causal_max, p.kv_mode, 1u, tid, kv_s[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier #1

    threadgroup bfloat* P_s = reinterpret_cast<threadgroup bfloat*>(S_s);
    const uint sub = lane >> 4u, kl = lane & 15u;
    for (uint it = 0u; it < (M_TILE >> 4u); ++it) {
      const uint r = it * 16u + sg * 2u + sub, rc = p.pos_start + t0 + (r >> 4u) + 1u;
      bool vis = (r < n_rows) && (kl < k_cnt);
      if (vis) { const int cand = sparse ? t_idx[kb + kl] : int(kb + kl); vis = (cand >= 0) && (uint(cand) < rc); }
      const float sv = vis ? (S_s[r * 16u + kl] * q_scale) : kNegSentinel;
      float rmax = sv;
      for (ushort s = 8u; s >= 1u; s >>= 1u) rmax = metal::max(rmax, simd_shuffle_xor(rmax, s));
      float m_ref = m_ref_s[r], l_tot = l_tot_s[r], alp = 1.0f;
      bool rescaled = false;
      const bool uninit = (m_ref <= kNegCheck);
      if (rmax > kNegCheck && (uninit || ((rmax - m_ref) > kEGuard))) {
        const float nr = rmax - kLazyHead; alp = uninit ? 0.0f : oxil_nax_exp2_f(m_ref - nr);
        rescaled = (!uninit) && (l_tot > 0.0f); l_tot *= alp; m_ref = nr;
      }
      const half ph = (vis && (m_ref > kNegCheck)) ? oxil_nax_exp2_h(sv - m_ref) : half(0.0h);
      float rsum = float(ph);
      for (ushort s = 8u; s >= 1u; s >>= 1u) rsum += simd_shuffle_xor(rsum, s);
      P_s[r * 32u + kl] = bfloat(ph);
      if (kl == 0u) { m_ref_s[r] = m_ref; l_tot_s[r] = l_tot + rsum; alpha_s[r] = alp; if (rescaled) atomic_store_explicit(any_rescale_s, 1u, memory_order_relaxed); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier #2

    if (atomic_load_explicit(any_rescale_s, memory_order_relaxed) != 0u) {
#pragma unroll
      for (ushort e = 0; e < o0.get_capacity(); ++e) {
        if (!o0.is_valid_element(ushort(e))) continue;
        const float alp = alpha_s[uint(o0.get_multidimensional_index(ushort(e))[1])];
        o0[ushort(e)] *= alp; o1[ushort(e)] *= alp; o2[ushort(e)] *= alp; o3[ushort(e)] *= alp;
      }
    }
    auto v0 = v_t.template slice<64, 16>(0, 0);   auto v1 = v_t.template slice<64, 16>(64, 0);
    auto v2 = v_t.template slice<64, 16>(128, 0); auto v3 = v_t.template slice<64, 16>(192, 0);
    op_pv.run(p_t, v0, o0); op_pv.run(p_t, v1, o1); op_pv.run(p_t, v2, o2); op_pv.run(p_t, v3, o3);
    if (pg + 1u < n_pages) m5_dsa_stage16(kv_cache, t_idx, sparse, kb + 16u, metal::min(16u, k_end - (kb + 16u)), causal_max, p.kv_mode, 0u, tid, kv_s[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // Barrier #3
  }
#define OXIL_M5_DEC_ST(OA, DOFF) for (ushort e = 0; e < (OA).get_capacity(); ++e) { if (!(OA).is_valid_element(ushort(e))) continue; \
  const auto idx = (OA).get_multidimensional_index(ushort(e)); const uint r = uint(idx[1]), d = (DOFF) + uint(idx[0]); if (r >= n_rows) continue; \
  const uint t = t0 + (r >> 4u), h = r & 15u; \
  if (splits_u == 1u) out_bf16[(size_t(t) * 16u + size_t(h)) * 256u + d] = bfloat((OA)[ushort(e)] * ((l_tot_s[r] > 0.0f) ? (1.0f / l_tot_s[r]) : 0.0f)); \
  else part_o[((size_t(t) * 16u + size_t(h)) * size_t(splits_u) + size_t(sk)) * 256u + d] = (OA)[ushort(e)]; }
  OXIL_M5_DEC_ST(o0, 0u) OXIL_M5_DEC_ST(o1, 64u) OXIL_M5_DEC_ST(o2, 128u) OXIL_M5_DEC_ST(o3, 192u)
#undef OXIL_M5_DEC_ST
  if (splits_u > 1u && tid < n_rows) {
    const size_t slot = (size_t(t0 + (tid >> 4u)) * 16u + size_t(tid & 15u)) * size_t(splits_u) + size_t(sk);
    part_m[slot] = (m_ref_s[tid] <= kNegCheck) ? kNegSentinel : (m_ref_s[tid] * kLn2); part_l[slot] = l_tot_s[tid];
  }
}

#define OXIL_M5_DSA_DEC_KERNEL(NAME, MT) \
kernel void NAME(const device bfloat* q [[buffer(0)]], const device uint8_t* kv [[buffer(1)]], \
    const device int* ti [[buffer(2)]], device bfloat* ob [[buffer(3)]], device float* po [[buffer(4)]], \
    device float* pm [[buffer(5)]], device float* pl [[buffer(6)]], constant M5DsaParams& p [[buffer(7)]], \
    uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  alignas(16) threadgroup bfloat kv_s[2][16 * 256]; alignas(16) threadgroup float S_s[(MT) * 16], m_ref_s[MT], l_tot_s[MT], alpha_s[MT]; \
  threadgroup atomic_uint any_r; \
  m5_dsa_attn_nax_decode_impl<MT>(q, kv, ti, ob, po, pm, pl, p, tgp, tid, sg, lane, kv_s, S_s, m_ref_s, l_tot_s, alpha_s, &any_r); }
OXIL_M5_DSA_DEC_KERNEL(oxil_m5_dsa_attn_nax_decode_m16, 16u)
OXIL_M5_DSA_DEC_KERNEL(oxil_m5_dsa_attn_nax_decode_m32, 32u)
OXIL_M5_DSA_DEC_KERNEL(oxil_m5_dsa_attn_nax_decode_m64, 64u)
#undef OXIL_M5_DSA_DEC_KERNEL
)";
  return src;
}

}  // namespace oxil::metal
