#pragma once

#include "nax_reg_common.hpp"
#include <string>

namespace oxil::metal {

// Tier 2B (Apple10/11 M5/M6): Gatherless Chained Register-Direct NAX Qwen4 MoE!
// - `oxil_q4_moe_route_pack_chained_256`: bit-exact softmax + top-K + unified worklist (<=32/unit)
//   + inline atomic state zeroing + single indirect dispatch arg.
// - `oxil_q4_moe_chained_nax`: TG = 64 (2 SGs), 2.16 KB (<= 2.44 KB) SRAM, 0 K-loop TG barriers,
//   `count <= 2` col GEMV, `3..8` TM=8 gu / TM=16 coherent-ct_a dn, `9..16` TM=16, `17..32` 2x TM=16
//   (single B decode -> 2x weight reuse!), `device coherent(device)` handoff into `ct_a`, deadlock-free
//   `PENDING/READY/GIVEN_UP` adoption!
inline std::string build_qwen4_moe_chained_nax_source(
    bool act_is_f16, int bits_gu_r, int gs_gu_r, int bits_gu_s, int gs_gu_s,
    int bits_dn_r, int gs_dn_r, int bits_dn_s, int gs_dn_s) {
  auto sg_ok = [](int b, int g) { return (b == 0 || g <= 0) ? 64 : g; };
  std::string src = kNaxRegCommonHeader;
  src += std::string("\n#define OXIL_Q4C_ACT_F16 ") + (act_is_f16 ? "1\n" : "0\n");
  src += "#define OXIL_Q4C_B_GUR " + std::to_string(bits_gu_r) + "\n#define OXIL_Q4C_G_GUR " + std::to_string(sg_ok(bits_gu_r, gs_gu_r)) + "\n";
  src += "#define OXIL_Q4C_B_GUS " + std::to_string(bits_gu_s) + "\n#define OXIL_Q4C_G_GUS " + std::to_string(sg_ok(bits_gu_s, gs_gu_s)) + "\n";
  src += "#define OXIL_Q4C_B_DNR " + std::to_string(bits_dn_r) + "\n#define OXIL_Q4C_G_DNR " + std::to_string(sg_ok(bits_dn_r, gs_dn_r)) + "\n";
  src += "#define OXIL_Q4C_B_DNS " + std::to_string(bits_dn_s) + "\n#define OXIL_Q4C_G_DNS " + std::to_string(sg_ok(bits_dn_s, gs_dn_s)) + "\n";
  src += R"(
#if OXIL_Q4C_ACT_F16
using Q4ChT = half;
inline half q4c_st(float v) { return half(metal::clamp(v, -65504.0f, 65504.0f)); }
#else
using Q4ChT = bfloat;
inline bfloat q4c_st(float v) { return bfloat(v); }
#endif
constant constexpr uint kQ4ChMaxUnits = 288u, kQ4ChSpinBudget = 256u;

struct Q4MoeChainedParams {
  uint L, H, NI, NE, TOPK, packed_sg_mode, gu_rt_f16, gu_sh_f16, dn_rt_f16, dn_sh_f16, norm_topk_prob, skip_shared;
};
union Q4ChSmem { Q4ChT xs[2][8 * 32]; float red[512]; };  // 2048 B shared across phases

inline Q4ChT q4c_swiglu(float g_s, float u_s) {
  const float gv = float(q4c_st(g_s)), uv = float(q4c_st(u_s));
  const float e = metal::precise::exp(-metal::abs(gv));
  const float sig = float(q4c_st((gv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e))));
  return q4c_st(float(q4c_st(gv * sig)) * uv);
}

template <int BITS, int GS>
inline half4 q4c_decode4(
    const device uint8_t* w_base, const device ushort* s_base, const device ushort* b_base,
    ulong row, uint k0, uint K, bool wf16) {
  if constexpr (BITS == 0) {
    const device ushort* p = reinterpret_cast<const device ushort*>(w_base + (row * ulong(K) + ulong(k0)) * 2ULL);
    const float4 fv = float4(nax_reg_ld16(p[0], wf16), nax_reg_ld16(p[1], wf16), nax_reg_ld16(p[2], wf16), nax_reg_ld16(p[3], wf16));
    return half4(metal::clamp(fv, -65504.0f, 65504.0f));
  } else {
    constexpr uint G_SHIFT = (GS == 256) ? 8u : ((GS == 128) ? 7u : ((GS == 64) ? 6u : 5u));
    const ulong rb = ulong(K) * ulong(BITS) / 8ULL, ng = ulong(K) >> G_SHIFT;
    const uint g = k0 >> G_SHIFT;
    return nax_reg_decode4_q<uint(BITS)>(
        w_base + row * rb, k0, nax_reg_ld16(s_base[row * ng + ulong(g)], wf16),
        nax_reg_ld16(b_base[row * ng + ulong(g)], wf16));
  }
}

template <typename CT>
inline void q4c_load_gu_b(
    thread CT& ct_b, MatmulLaneQuads lq, const device uint8_t* w, const device ushort* s, const device ushort* b,
    bool is_shared, bool wf16, ulong exp_row_base, uint pair_base, uint k, uint H, uint NI) {
#pragma unroll
  for (uint rb = 0u; rb < 4u; ++rb) {
    const uint r_loc = lq.y + rb * 8u, col_n = pair_base + (r_loc & 15u);
    half4 w0 = half4(0.0h), w1 = half4(0.0h);
    if (col_n < NI) {
      const ulong row = exp_row_base + ulong((r_loc >> 4u) * NI + col_n);
      w0 = is_shared ? q4c_decode4<OXIL_Q4C_B_GUS, OXIL_Q4C_G_GUS>(w, s, b, row, k + lq.x, H, wf16)
                     : q4c_decode4<OXIL_Q4C_B_GUR, OXIL_Q4C_G_GUR>(w, s, b, row, k + lq.x, H, wf16);
      w1 = is_shared ? q4c_decode4<OXIL_Q4C_B_GUS, OXIL_Q4C_G_GUS>(w, s, b, row, k + 16u + lq.x, H, wf16)
                     : q4c_decode4<OXIL_Q4C_B_GUR, OXIL_Q4C_G_GUR>(w, s, b, row, k + 16u + lq.x, H, wf16);
    }
    nax_ct_st4(ct_b, rb * 8u + 0u, w0); nax_ct_st4(ct_b, rb * 8u + 4u, w1);
  }
}

template <uint TM, typename AccT>
inline void q4c_sg2_reduce(thread AccT& acc, MatmulLaneQuads lq, uint sg, threadgroup float* sg_red) {
  constexpr uint CAP = (TM / 8u) * 8u;
  if (sg == 1u) {
#pragma unroll
    for (uint e = 0u; e < CAP; ++e) if (acc.is_valid_element(ushort(e))) { const uint2 mn = lq.offset(e, 2u); sg_red[mn.y * 32u + mn.x] = acc[ushort(e)]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
#pragma unroll
    for (uint e = 0u; e < CAP; ++e) if (acc.is_valid_element(ushort(e))) { const uint2 mn = lq.offset(e, 2u); sg_red[mn.y * 32u + mn.x] += acc[ushort(e)]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Launch 1 (1 TG x 256 threads): Router softmax + top-K + unified worklist (<=32/unit) + zero sync_buf.
kernel void oxil_q4_moe_route_pack_chained_256(
    const device Q4ChT* router_logits [[buffer(0)]], const device Q4ChT* sh_gate_in [[buffer(1)]],
    device uint* slot_info [[buffer(2)]], device float* slot_w [[buffer(3)]],
    device uint* meta_all [[buffer(4)]], device Q4ChT* sh_gate_out [[buffer(5)]],
    device uint* indirect_args [[buffer(6)]], device atomic_uint* sync_buf [[buffer(7)]],
    constant Q4MoeChainedParams& p [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint tid = sg * 32u + lane, total = p.L * p.TOPK, rl_stride = p.NE + ((p.packed_sg_mode == 1u) ? 1u : 0u);
  threadgroup uint raw_exp[256], sorted_exp[256], sorted_orig[256];
  threadgroup float raw_w[256];

  for (uint tok = sg; tok < p.L; tok += 8u) {
    const device Q4ChT* row = router_logits + ulong(tok) * ulong(rl_stride);
    float v[8]; float mx = -1e30f;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) { v[i] = (lane + i * 32u < p.NE) ? float(row[lane + i * 32u]) : -1e30f; mx = metal::max(mx, v[i]); }
    const float gmax = simd_max(mx);
    float sm = 0.0f;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) { v[i] = (lane + i * 32u < p.NE) ? metal::precise::exp(v[i] - gmax) : 0.0f; sm += v[i]; }
    const float inv_s = 1.0f / simd_sum(sm);
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) v[i] = (lane + i * 32u < p.NE) ? float(Q4ChT(v[i] * inv_s)) : -1e30f;
    float w_sum = 0.0f;
    for (uint j = 0u; j < p.TOPK; ++j) {
      float bv = -1e30f; uint bi = 0u; bool has = false;
#pragma unroll
      for (uint i = 0u; i < 8u; ++i) if (v[i] > -1e29f && (!has || v[i] >= bv)) { bv = v[i]; bi = lane + i * 32u; has = true; }
      const float gb = simd_max(bv);
      const uint gbi = simd_max((has && bv == gb) ? bi : 0u);
      if (gb > -1e29f) {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) if (lane + i * 32u == gbi) v[i] = -1e30f;
      }
      if (lane == 0u) {
        const float sp = (gb > -1e29f) ? gb : 0.0f; uint si = gbi;
        if (!(gb > -1e29f)) {
          si = j;
          for (uint c = 0u; c < p.TOPK; ++c) {
            bool used = false;
            for (uint pr = 0u; pr < j; ++pr) if (raw_exp[tok * p.TOPK + pr] == c) { used = true; break; }
            if (!used) { si = c; break; }
          }
        }
        raw_exp[tok * p.TOPK + j] = si; raw_w[tok * p.TOPK + j] = sp; w_sum += sp;
      }
    }
    if (lane == 0u) {
      const float inv_w = (p.norm_topk_prob != 0u && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
      for (uint j = 0u; j < p.TOPK; ++j) raw_w[tok * p.TOPK + j] = float(Q4ChT(raw_w[tok * p.TOPK + j] * inv_w));
      if (p.packed_sg_mode != 2u) sh_gate_out[tok] = (p.packed_sg_mode == 1u) ? row[p.NE] : sh_gate_in[tok];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < total) {
    const uint my_e = raw_exp[tid]; uint rank = 0u;
    for (uint j = 0u; j < total; ++j) { const uint ej = raw_exp[j]; if (ej < my_e || (ej == my_e && j < tid)) rank += 1u; }
    sorted_exp[rank] = my_e; sorted_orig[rank] = tid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < total) {
    const uint orig = sorted_orig[tid], tok = orig / p.TOPK, k_slot = orig % p.TOPK;
    slot_info[tid * 2u] = tok; slot_info[tid * 2u + 1u] = k_slot;
    slot_info[512u + tok * p.TOPK + k_slot] = tid; slot_info[768u + tok * p.TOPK + k_slot] = sorted_exp[tid];
    slot_w[tid] = raw_w[orig];
  }
  for (uint i = tid; i < 3u * kQ4ChMaxUnits; i += 256u) atomic_store_explicit(&sync_buf[i], 0u, memory_order_relaxed);
  if (tid == 0u) {
    uint u = 0u;
    if (p.skip_shared == 0u) {
      for (uint off = 0u; off < p.L; ) {
        const uint c = min(p.L - off, 32u);
        meta_all[u * 3u + 0u] = 0xFFFFFFFFu; meta_all[u * 3u + 1u] = 256u + off; meta_all[u * 3u + 2u] = c;
        u += 1u; off += c;
      }
    }
    for (uint s = 0u; s < total; ) {
      const uint e = sorted_exp[s]; uint cnt = 1u;
      while (s + cnt < total && sorted_exp[s + cnt] == e) cnt += 1u;
      for (uint off = 0u; off < cnt; ) {
        const uint c = min(cnt - off, 32u);
        meta_all[u * 3u + 0u] = e; meta_all[u * 3u + 1u] = s + off; meta_all[u * 3u + 2u] = c;
        u += 1u; off += c;
      }
      s += cnt;
    }
    meta_all[kQ4ChMaxUnits * 3u] = u;
    indirect_args[0] = max((p.NI + 15u) / 16u, (p.H + 31u) / 32u);
    indirect_args[1] = u; indirect_args[2] = 1u; indirect_args[3] = 0u;
  }
}

// Phase 1 (`count in 3..8`): TM=8 NAX via per-SG `smem.xs[sg]` (`tensor_inline`) x `ct_b` (0 K-loop TG barriers!).
inline void q4c_gu_nax_m8(
    const device Q4ChT* x_in, const device uint8_t* w, const device ushort* s, const device ushort* b,
    bool is_shared, bool wf16, ulong exp_row_base, uint pair_base, uint start, uint count, uint H, uint NI,
    const threadgroup uint* tg_toks, device coherent(device) Q4ChT* act_out,
    uint sg, uint lane, threadgroup Q4ChSmem& smem) {
  const MatmulLaneQuads lq(lane);
  constexpr auto desc = matmul2d_descriptor(8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  threadgroup Q4ChT* xs = smem.xs[sg];
  auto sa = tensor<threadgroup Q4ChT, dextents<int, 2>, tensor_inline>(xs, dextents<int, 2>{32, 8}, array<int, 2>{1, 32});
  auto ct_b = op.template get_right_input_cooperative_tensor<Q4ChT, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(sa), remove_addrspace_t<decltype(ct_b)>, float>();
#pragma unroll
  for (ushort e = 0; e < acc0.get_capacity(); ++e) if (acc0.is_valid_element(e)) acc0[e] = 0.0f;
  const uint xr = lane >> 2u, xc = (lane & 3u) << 3u;
  for (uint k0 = 0u; k0 < H; k0 += 64u) {
    const uint k = k0 + sg * 32u;
    const bool k_ok = (k < H);
    if (k_ok) {
      threadgroup vec<Q4ChT, 4>* dst = reinterpret_cast<threadgroup vec<Q4ChT, 4>*>(xs + xr * 32u + xc);
      if (xr < count) {
        const device Q4ChT* xp = x_in + ulong(tg_toks[xr]) * ulong(H) + ulong(k + xc);
        dst[0] = *reinterpret_cast<const device vec<Q4ChT, 4>*>(xp);
        dst[1] = *reinterpret_cast<const device vec<Q4ChT, 4>*>(xp + 4u);
      } else { dst[0] = vec<Q4ChT, 4>(Q4ChT(0.0f)); dst[1] = vec<Q4ChT, 4>(Q4ChT(0.0f)); }
      q4c_load_gu_b(ct_b, lq, w, s, b, is_shared, wf16, exp_row_base, pair_base, k, H, NI);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_ok) op.run(sa, ct_b, acc0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  q4c_sg2_reduce<8u>(acc0, lq, sg, smem.red);
  for (uint i = sg * 32u + lane; i < count * 16u; i += 64u) {
    const uint m = i >> 4u, c = i & 15u, col = pair_base + c;
    if (col < NI) act_out[ulong(start + m) * ulong(NI) + ulong(col)] = q4c_swiglu(smem.red[m * 32u + c], smem.red[m * 32u + 16u + c]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Phase 1 (`count in 9..32`): TM=16 (`M_HALVES in {1,2}`) dual-cooperative NAX (0 activation SRAM, 0 K-loop barriers!).
template <uint M_HALVES>
inline void q4c_gu_nax16(
    const device Q4ChT* x_in, const device uint8_t* w, const device ushort* s, const device ushort* b,
    bool is_shared, bool wf16, ulong exp_row_base, uint pair_base, uint start, uint count, uint H, uint NI,
    const threadgroup uint* tg_toks, device coherent(device) Q4ChT* act_out,
    uint sg, uint lane, threadgroup float* sg_red) {
  const MatmulLaneQuads lq(lane);
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<Q4ChT, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<Q4ChT, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
#pragma unroll
  for (uint e = 0u; e < 16u; ++e) if (acc0.is_valid_element(ushort(e))) { acc0[ushort(e)] = 0.0f; if constexpr (M_HALVES == 2u) acc1[ushort(e)] = 0.0f; }
  for (uint k = sg * 32u; k < H; k += 64u) {
    q4c_load_gu_b(ct_b, lq, w, s, b, is_shared, wf16, exp_row_base, pair_base, k, H, NI);
#pragma unroll
    for (uint mh = 0u; mh < M_HALVES; ++mh) {
      const uint m_off = mh * 16u;
#pragma unroll
      for (uint e = 0u; e < 16u; e += 4u) {
        const uint2 km = lq.offset(e, 2u);
        nax_ct_st4(ct_a, e, (m_off + km.y < count)
            ? *reinterpret_cast<const device vec<Q4ChT, 4>*>(x_in + ulong(tg_toks[m_off + km.y]) * ulong(H) + ulong(k + km.x))
            : vec<Q4ChT, 4>(Q4ChT(0.0f)));
      }
      if (mh == 0u) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
    }
  }
  const uint tid = sg * 32u + lane;
#pragma unroll
  for (uint mh = 0u; mh < M_HALVES; ++mh) {
    const uint m_off = mh * 16u, m_cnt = min(16u, count - m_off);
    if (mh == 0u) q4c_sg2_reduce<16u>(acc0, lq, sg, sg_red); else q4c_sg2_reduce<16u>(acc1, lq, sg, sg_red);
    for (uint i = tid; i < m_cnt * 16u; i += 64u) {
      const uint m = i >> 4u, c = i & 15u, col = pair_base + c;
      if (col < NI) act_out[ulong(start + m_off + m) * ulong(NI) + ulong(col)] = q4c_swiglu(sg_red[m * 32u + c], sg_red[m * 32u + 16u + c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Phase 2 (`down`): TM=16 (`M_HALVES in {1,2}`) reading `coherent(device) act_in` directly into `ct_a`!
template <uint M_HALVES>
inline void q4c_dn_nax16(
    const device coherent(device) Q4ChT* act_in, const device uint8_t* w, const device ushort* s, const device ushort* b,
    bool is_shared, bool wf16, ulong exp_row_base, uint col0, uint start, uint count, uint NI, uint H,
    device Q4ChT* out_slots, uint sg, uint lane, threadgroup float* sg_red) {
  const MatmulLaneQuads lq(lane);
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<Q4ChT, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<Q4ChT, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();
#pragma unroll
  for (uint e = 0u; e < 16u; ++e) if (acc0.is_valid_element(ushort(e))) { acc0[ushort(e)] = 0.0f; if constexpr (M_HALVES == 2u) acc1[ushort(e)] = 0.0f; }
  for (uint k = sg * 32u; k < NI; k += 64u) {
#pragma unroll
    for (uint rb = 0u; rb < 4u; ++rb) {
      const uint col = col0 + lq.y + rb * 8u; half4 w0 = half4(0.0h), w1 = half4(0.0h);
      if (col < H) {
        const ulong row = exp_row_base + ulong(col);
        w0 = is_shared ? q4c_decode4<OXIL_Q4C_B_DNS, OXIL_Q4C_G_DNS>(w, s, b, row, k + lq.x, NI, wf16)
                       : q4c_decode4<OXIL_Q4C_B_DNR, OXIL_Q4C_G_DNR>(w, s, b, row, k + lq.x, NI, wf16);
        w1 = is_shared ? q4c_decode4<OXIL_Q4C_B_DNS, OXIL_Q4C_G_DNS>(w, s, b, row, k + 16u + lq.x, NI, wf16)
                       : q4c_decode4<OXIL_Q4C_B_DNR, OXIL_Q4C_G_DNR>(w, s, b, row, k + 16u + lq.x, NI, wf16);
      }
      nax_ct_st4(ct_b, rb * 8u + 0u, w0); nax_ct_st4(ct_b, rb * 8u + 4u, w1);
    }
#pragma unroll
    for (uint mh = 0u; mh < M_HALVES; ++mh) {
      const uint m_off = mh * 16u;
#pragma unroll
      for (uint e = 0u; e < 16u; e += 4u) {
        const uint2 km = lq.offset(e, 2u);
        if (m_off + km.y < count) {
          const ulong base = ulong(start + m_off + km.y) * ulong(NI) + ulong(k + km.x);
          nax_ct_st4(ct_a, e, vec<Q4ChT, 4>(act_in[base], act_in[base + 1u], act_in[base + 2u], act_in[base + 3u]));
        } else { nax_ct_st4(ct_a, e, vec<Q4ChT, 4>(Q4ChT(0.0f))); }
      }
      if (mh == 0u) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
    }
  }
  const uint tid = sg * 32u + lane;
#pragma unroll
  for (uint mh = 0u; mh < M_HALVES; ++mh) {
    const uint m_off = mh * 16u, m_cnt = min(16u, count - m_off);
    if (mh == 0u) q4c_sg2_reduce<16u>(acc0, lq, sg, sg_red); else q4c_sg2_reduce<16u>(acc1, lq, sg, sg_red);
    for (uint i = tid; i < m_cnt * 32u; i += 64u) {
      const uint m = i >> 5u, c = i & 31u, col = col0 + c;
      if (col < H) out_slots[ulong(start + m_off + m) * ulong(H) + ulong(col)] = q4c_st(sg_red[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Unified Gatherless Chained Qwen4 MoE (`TG=64`, `2.16 KB <= 2.44 KB` SRAM, 0 K-loop TG barriers).
kernel void oxil_q4_moe_chained_nax(
    const device Q4ChT* x_in [[buffer(0)]],
    const device uint8_t* rt_gu_w [[buffer(1)]], const device ushort* rt_gu_s [[buffer(2)]], const device ushort* rt_gu_b [[buffer(3)]],
    const device uint8_t* sh_gu_w [[buffer(4)]], const device ushort* sh_gu_s [[buffer(5)]], const device ushort* sh_gu_b [[buffer(6)]],
    const device uint8_t* rt_dn_w [[buffer(7)]], const device ushort* rt_dn_s [[buffer(8)]], const device ushort* rt_dn_b [[buffer(9)]],
    const device uint8_t* sh_dn_w [[buffer(10)]], const device ushort* sh_dn_s [[buffer(11)]], const device ushort* sh_dn_b [[buffer(12)]],
    const device uint* slot_info [[buffer(13)]], const device uint* meta_all [[buffer(14)]],
    device coherent(device) Q4ChT* act_buf [[buffer(15)]], device Q4ChT* out_slots [[buffer(16)]],
    device atomic_uint* sync_buf [[buffer(17)]], constant Q4MoeChainedParams& p [[buffer(18)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint u = tgp.y;
  if (u >= meta_all[kQ4ChMaxUnits * 3u]) return;
  const uint expert = meta_all[u * 3u + 0u], start = meta_all[u * 3u + 1u], count = min(meta_all[u * 3u + 2u], 32u);
  if (count == 0u) return;
  const bool is_shared = (expert == 0xFFFFFFFFu);
  const uint tid = sg * 32u + lane;
  threadgroup Q4ChSmem smem;      // 2048 B
  threadgroup uint tg_toks[32];   // 128 B
  threadgroup uint tg_ctrl[8];    // 32 B -> 2208 B (<= 2.44 KB!)
  if (tid < count) tg_toks[tid] = is_shared ? ((start - 256u) + tid) : slot_info[(start + tid) * 2u];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint gu_tiles = (p.NI + 15u) / 16u, dn_tiles = (p.H + 31u) / 32u;
  const device uint8_t *gu_w = is_shared ? sh_gu_w : rt_gu_w, *dn_w = is_shared ? sh_dn_w : rt_dn_w;
  const device ushort *gu_s = is_shared ? sh_gu_s : rt_gu_s, *gu_b = is_shared ? sh_gu_b : rt_gu_b;
  const device ushort *dn_s = is_shared ? sh_dn_s : rt_dn_s, *dn_b = is_shared ? sh_dn_b : rt_dn_b;
  const bool gu_wf16 = (is_shared ? p.gu_sh_f16 : p.gu_rt_f16) != 0u, dn_wf16 = (is_shared ? p.dn_sh_f16 : p.dn_rt_f16) != 0u;
  const ulong gu_exp = is_shared ? 0ULL : ulong(expert) * ulong(2u * p.NI), dn_exp = is_shared ? 0ULL : ulong(expert) * ulong(p.H);
  device atomic_uint *st_ptr = sync_buf + u, *gu_done = sync_buf + kQ4ChMaxUnits + u, *dn_next = sync_buf + 2u * kQ4ChMaxUnits + u;

  bool adopted = false;
  if (tgp.x < gu_tiles) {
    const uint pb = tgp.x * 16u;
    if (count <= 2u) {
      const uint sub = lane & 3u, col = pb + sg * 8u + (lane >> 2u);
      float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
      if (col < p.NI) {
        const ulong rg = gu_exp + ulong(col), ru = gu_exp + ulong(p.NI + col);
        const device Q4ChT *x0 = x_in + ulong(tg_toks[0]) * ulong(p.H), *x1 = (count > 1u) ? (x_in + ulong(tg_toks[1]) * ulong(p.H)) : x0;
        for (uint k = sub * 4u; k < p.H; k += 16u) {
          const float4 xv0 = float4(*reinterpret_cast<const device vec<Q4ChT, 4>*>(x0 + ulong(k)));
          const float4 wg = float4(is_shared ? q4c_decode4<OXIL_Q4C_B_GUS, OXIL_Q4C_G_GUS>(gu_w, gu_s, gu_b, rg, k, p.H, gu_wf16) : q4c_decode4<OXIL_Q4C_B_GUR, OXIL_Q4C_G_GUR>(gu_w, gu_s, gu_b, rg, k, p.H, gu_wf16));
          const float4 wu = float4(is_shared ? q4c_decode4<OXIL_Q4C_B_GUS, OXIL_Q4C_G_GUS>(gu_w, gu_s, gu_b, ru, k, p.H, gu_wf16) : q4c_decode4<OXIL_Q4C_B_GUR, OXIL_Q4C_G_GUR>(gu_w, gu_s, gu_b, ru, k, p.H, gu_wf16));
          g0 += dot(xv0, wg); u0 += dot(xv0, wu);
          if (count > 1u) { const float4 xv1 = float4(*reinterpret_cast<const device vec<Q4ChT, 4>*>(x1 + ulong(k))); g1 += dot(xv1, wg); u1 += dot(xv1, wu); }
        }
      }
      g0 += simd_shuffle_xor(g0, 1u); g0 += simd_shuffle_xor(g0, 2u); u0 += simd_shuffle_xor(u0, 1u); u0 += simd_shuffle_xor(u0, 2u);
      g1 += simd_shuffle_xor(g1, 1u); g1 += simd_shuffle_xor(g1, 2u); u1 += simd_shuffle_xor(u1, 1u); u1 += simd_shuffle_xor(u1, 2u);
      if (sub == 0u && col < p.NI) {
        act_buf[ulong(start) * ulong(p.NI) + ulong(col)] = q4c_swiglu(g0, u0);
        if (count > 1u) act_buf[ulong(start + 1u) * ulong(p.NI) + ulong(col)] = q4c_swiglu(g1, u1);
      }
    } else if (count <= 8u) {
      q4c_gu_nax_m8(x_in, gu_w, gu_s, gu_b, is_shared, gu_wf16, gu_exp, pb, start, count, p.H, p.NI, tg_toks, act_buf, sg, lane, smem);
    } else if (count <= 16u) {
      q4c_gu_nax16<1u>(x_in, gu_w, gu_s, gu_b, is_shared, gu_wf16, gu_exp, pb, start, count, p.H, p.NI, tg_toks, act_buf, sg, lane, smem.red);
    } else {
      q4c_gu_nax16<2u>(x_in, gu_w, gu_s, gu_b, is_shared, gu_wf16, gu_exp, pb, start, count, p.H, p.NI, tg_toks, act_buf, sg, lane, smem.red);
    }
    adopted = nax_chained_p1_arrive(st_ptr, gu_done, gu_tiles, tid, tg_ctrl[0]);
  }
  if (!adopted && tgp.x >= dn_tiles) return;
  if (!adopted && !nax_chained_p2_wait(st_ptr, kQ4ChSpinBudget, tid, tg_ctrl[1])) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

  for (;;) {
    if (tid == 0u) tg_ctrl[2] = atomic_fetch_add_explicit(dn_next, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint dt = tg_ctrl[2];
    if (dt >= dn_tiles) break;
    const uint col0 = dt * 32u;
    if (count <= 2u) {
      const uint sub = lane & 3u, r_sg = sg * 16u + (lane >> 2u);
      const ulong b0 = ulong(start) * ulong(p.NI), b1 = ulong(start + 1u) * ulong(p.NI);
#pragma unroll
      for (uint pass = 0u; pass < 2u; ++pass) {
        const uint col = col0 + r_sg + pass * 8u; float a0 = 0.0f, a1 = 0.0f;
        if (col < p.H) {
          const ulong row = dn_exp + ulong(col);
          for (uint k = sub * 4u; k < p.NI; k += 16u) {
            const float4 wv = float4(is_shared ? q4c_decode4<OXIL_Q4C_B_DNS, OXIL_Q4C_G_DNS>(dn_w, dn_s, dn_b, row, k, p.NI, dn_wf16) : q4c_decode4<OXIL_Q4C_B_DNR, OXIL_Q4C_G_DNR>(dn_w, dn_s, dn_b, row, k, p.NI, dn_wf16));
            a0 += dot(float4(float(act_buf[b0 + k]), float(act_buf[b0 + k + 1u]), float(act_buf[b0 + k + 2u]), float(act_buf[b0 + k + 3u])), wv);
            if (count > 1u) a1 += dot(float4(float(act_buf[b1 + k]), float(act_buf[b1 + k + 1u]), float(act_buf[b1 + k + 2u]), float(act_buf[b1 + k + 3u])), wv);
          }
        }
        a0 += simd_shuffle_xor(a0, 1u); a0 += simd_shuffle_xor(a0, 2u); a1 += simd_shuffle_xor(a1, 1u); a1 += simd_shuffle_xor(a1, 2u);
        if (sub == 0u && col < p.H) {
          out_slots[ulong(start) * ulong(p.H) + ulong(col)] = q4c_st(a0);
          if (count > 1u) out_slots[ulong(start + 1u) * ulong(p.H) + ulong(col)] = q4c_st(a1);
        }
      }
    } else if (count <= 16u) {
      q4c_dn_nax16<1u>(act_buf, dn_w, dn_s, dn_b, is_shared, dn_wf16, dn_exp, col0, start, count, p.NI, p.H, out_slots, sg, lane, smem.red);
    } else {
      q4c_dn_nax16<2u>(act_buf, dn_w, dn_s, dn_b, is_shared, dn_wf16, dn_exp, col0, start, count, p.NI, p.H, out_slots, sg, lane, smem.red);
    }
    if (!adopted) break;
  }
}
)";
  return src;
}

inline std::string build_qwen4_moe_chained_nax_source(bool act_is_f16, int bits_r, int gs_r, int bits_s, int gs_s) {
  return build_qwen4_moe_chained_nax_source(act_is_f16, bits_r, gs_r, bits_s, gs_s, bits_r, gs_r, bits_s, gs_s);
}

}  // namespace oxil::metal
