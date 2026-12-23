#pragma once

#include "qwen4_hc_ple.hpp"
#include "qwen4_quant_helpers.hpp"

#include <string>

namespace oxil::metal {

// Shared helpers + Launch 1 (`oxil_q4_moe_route_pack`) for direct Metal MoE execution.
inline std::string build_qwen4_moe_common_source(
    bool use_bf16_hw, bool act_is_f16, int bits_r, int gs_r, int bits_s, int gs_s) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += build_qwen4_quant_helpers_source(use_bf16_hw);
  src += "#define OXIL_BITS_R " + std::to_string(bits_r) + "\n";
  src += "#define OXIL_GS_R " + std::to_string(gs_r) + "\n";
  src += "#define OXIL_BITS_S " + std::to_string(bits_s) + "\n";
  src += "#define OXIL_GS_S " + std::to_string(gs_s) + "\n";

  src += R"(
struct Q4MoeParams {
  uint L;
  uint H;
  uint NI;
  uint NE;
  uint TOPK;
  uint has_packed_sg;
  uint rt_f16;
  uint sh_f16;
  uint norm_topk_prob;
  uint gu_q4_fast;
  uint dn_q4_fast;
  uint skip_shared;
};

inline OxilActT q4_moe_swiglu_val(float g_s, float u_s) {
  const float gv = act_ld(act_st(g_s));
  const float uv = act_ld(act_st(u_s));
  const float sig = act_ld(act_st(oxil_sigmoid(gv)));
  return act_st(act_ld(act_st(gv * sig)) * uv);
}

// Register-only Launch 1 for `NE <= 256` (1 TG = 256 threads = 8 SGs, ZERO `tg_vals` SRAM -> 8x occupancy!).
// Bit-exact softmax + top-K tie-breaking (highest index wins) + bucket partition + indirect args (`L <= 16`).
kernel void oxil_q4_moe_route_pack_256(
    const device OxilActT* router_logits [[buffer(0)]],
    const device OxilActT* sh_gate_in [[buffer(1)]],
    device uint* slot_info [[buffer(2)]],
    device float* slot_w [[buffer(3)]],
    device uint* meta_small [[buffer(4)]],
    device uint* meta_big [[buffer(5)]],
    device OxilActT* sh_gate_out [[buffer(6)]],
    device uint* indirect_args [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    device uint* meta_big16 [[buffer(9)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tid = sg * 32u + lane;
  const uint total = p.L * p.TOPK;
  const uint rl_stride = p.NE + ((p.has_packed_sg == 1u) ? 1u : 0u);

  threadgroup uint raw_exp[256];
  threadgroup float raw_w[256];
  threadgroup uint sorted_exp[256];
  threadgroup uint sorted_orig[256];

  for (uint tok = sg; tok < p.L; tok += 8u) {
    const device OxilActT* row = router_logits + size_t(tok) * size_t(rl_stride);
    float v0 = (lane +   0u < p.NE) ? act_ld(row[lane +   0u]) : -1e30f;
    float v1 = (lane +  32u < p.NE) ? act_ld(row[lane +  32u]) : -1e30f;
    float v2 = (lane +  64u < p.NE) ? act_ld(row[lane +  64u]) : -1e30f;
    float v3 = (lane +  96u < p.NE) ? act_ld(row[lane +  96u]) : -1e30f;
    float v4 = (lane + 128u < p.NE) ? act_ld(row[lane + 128u]) : -1e30f;
    float v5 = (lane + 160u < p.NE) ? act_ld(row[lane + 160u]) : -1e30f;
    float v6 = (lane + 192u < p.NE) ? act_ld(row[lane + 192u]) : -1e30f;
    float v7 = (lane + 224u < p.NE) ? act_ld(row[lane + 224u]) : -1e30f;
    const float mx = metal::max(
        metal::max(metal::max(v0, v1), metal::max(v2, v3)),
        metal::max(metal::max(v4, v5), metal::max(v6, v7)));
    const float gmax = simd_max(mx);
    v0 = (lane +   0u < p.NE) ? metal::precise::exp(v0 - gmax) : 0.0f;
    v1 = (lane +  32u < p.NE) ? metal::precise::exp(v1 - gmax) : 0.0f;
    v2 = (lane +  64u < p.NE) ? metal::precise::exp(v2 - gmax) : 0.0f;
    v3 = (lane +  96u < p.NE) ? metal::precise::exp(v3 - gmax) : 0.0f;
    v4 = (lane + 128u < p.NE) ? metal::precise::exp(v4 - gmax) : 0.0f;
    v5 = (lane + 160u < p.NE) ? metal::precise::exp(v5 - gmax) : 0.0f;
    v6 = (lane + 192u < p.NE) ? metal::precise::exp(v6 - gmax) : 0.0f;
    v7 = (lane + 224u < p.NE) ? metal::precise::exp(v7 - gmax) : 0.0f;
    const float inv_s = 1.0f / simd_sum(((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7)));
    v0 = (lane +   0u < p.NE) ? act_ld(act_st(v0 * inv_s)) : -1e30f;
    v1 = (lane +  32u < p.NE) ? act_ld(act_st(v1 * inv_s)) : -1e30f;
    v2 = (lane +  64u < p.NE) ? act_ld(act_st(v2 * inv_s)) : -1e30f;
    v3 = (lane +  96u < p.NE) ? act_ld(act_st(v3 * inv_s)) : -1e30f;
    v4 = (lane + 128u < p.NE) ? act_ld(act_st(v4 * inv_s)) : -1e30f;
    v5 = (lane + 160u < p.NE) ? act_ld(act_st(v5 * inv_s)) : -1e30f;
    v6 = (lane + 192u < p.NE) ? act_ld(act_st(v6 * inv_s)) : -1e30f;
    v7 = (lane + 224u < p.NE) ? act_ld(act_st(v7 * inv_s)) : -1e30f;

    float w_sum = 0.0f;
    for (uint j = 0u; j < p.TOPK; ++j) {
      float bv = -1e30f;
      uint bi = 0u;
      bool has = false;
      #define CHK_E(VK, OFF) if ((VK) > -1e29f && (!has || (VK) >= bv)) { bv = (VK); bi = lane + (OFF); has = true; }
      CHK_E(v0,   0u); CHK_E(v1,  32u); CHK_E(v2,  64u); CHK_E(v3,  96u);
      CHK_E(v4, 128u); CHK_E(v5, 160u); CHK_E(v6, 192u); CHK_E(v7, 224u);
      #undef CHK_E
      const float gb = simd_max(bv);
      const uint gbi = simd_max((has && bv == gb) ? bi : 0u);
      if (gb > -1e29f) {
        if (lane +   0u == gbi) v0 = -1e30f;
        if (lane +  32u == gbi) v1 = -1e30f;
        if (lane +  64u == gbi) v2 = -1e30f;
        if (lane +  96u == gbi) v3 = -1e30f;
        if (lane + 128u == gbi) v4 = -1e30f;
        if (lane + 160u == gbi) v5 = -1e30f;
        if (lane + 192u == gbi) v6 = -1e30f;
        if (lane + 224u == gbi) v7 = -1e30f;
      }
      if (lane == 0u) {
        const float sp = (gb > -1e29f) ? gb : 0.0f;
        uint si = gbi;
        if (!(gb > -1e29f)) {
          si = j;
          for (uint cand = 0u; cand < p.TOPK; ++cand) {
            bool used = false;
            for (uint prev = 0u; prev < j; ++prev) {
              if (raw_exp[tok * p.TOPK + prev] == cand) { used = true; break; }
            }
            if (!used) { si = cand; break; }
          }
        }
        raw_exp[tok * p.TOPK + j] = si;
        raw_w[tok * p.TOPK + j] = sp;
        w_sum += sp;
      }
    }
    if (lane == 0u) {
      const float inv_w = (p.norm_topk_prob != 0u && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
      for (uint j = 0u; j < p.TOPK; ++j) {
        raw_w[tok * p.TOPK + j] = act_ld(act_st(raw_w[tok * p.TOPK + j] * inv_w));
      }
      if (p.has_packed_sg != 2u) sh_gate_out[tok] = (p.has_packed_sg == 1u) ? row[p.NE] : sh_gate_in[tok];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < total) {
    const uint my_e = raw_exp[tid];
    uint rank = 0u;
    for (uint j = 0u; j < total; ++j) {
      const uint ej = raw_exp[j];
      if (ej < my_e || (ej == my_e && j < tid)) rank += 1u;
    }
    sorted_exp[rank] = my_e;
    sorted_orig[rank] = tid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < total) {
    const uint orig = sorted_orig[tid];
    const uint tok = orig / p.TOPK;
    const uint k_slot = orig % p.TOPK;
    slot_info[tid * 2u] = tok;
    slot_info[tid * 2u + 1u] = k_slot;
    slot_info[512u + tok * p.TOPK + k_slot] = tid;
    slot_info[768u + tok * p.TOPK + k_slot] = sorted_exp[tid];
    slot_w[tid] = raw_w[orig];
  }
  if (tid == 0u) {
    constexpr uint MAX_BIG = OXIL_Q4_BF16_MMA ? 16u : 8u;
    uint u_s = 0u, u_b = 0u, u_b16 = 0u, s = 0u;
    if (p.skip_shared == 0u) {
      for (uint off = 0u; off < p.L; ) {
        const uint c = min(p.L - off, MAX_BIG);
        if (c <= 2u) {
          meta_small[u_s * 3u + 0u] = 0xFFFFFFFFu; meta_small[u_s * 3u + 1u] = 256u + off; meta_small[u_s * 3u + 2u] = c; u_s += 1u;
        } else if (c <= 8u) {
          meta_big[u_b * 3u + 0u] = 0xFFFFFFFFu; meta_big[u_b * 3u + 1u] = 256u + off; meta_big[u_b * 3u + 2u] = c; u_b += 1u;
        } else {
          meta_big16[u_b16 * 3u + 0u] = 0xFFFFFFFFu; meta_big16[u_b16 * 3u + 1u] = 256u + off; meta_big16[u_b16 * 3u + 2u] = c; u_b16 += 1u;
        }
        off += c;
      }
    }
    while (s < total) {
      const uint e = sorted_exp[s];
      uint cnt = 1u;
      while (s + cnt < total && sorted_exp[s + cnt] == e) cnt += 1u;
      for (uint off = 0u; off < cnt; ) {
        const uint c = min(cnt - off, MAX_BIG);
        if (c <= 2u) {
          meta_small[u_s * 3u + 0u] = e; meta_small[u_s * 3u + 1u] = s + off; meta_small[u_s * 3u + 2u] = c; u_s += 1u;
        } else if (c <= 8u) {
          meta_big[u_b * 3u + 0u] = e; meta_big[u_b * 3u + 1u] = s + off; meta_big[u_b * 3u + 2u] = c; u_b += 1u;
        } else {
          meta_big16[u_b16 * 3u + 0u] = e; meta_big16[u_b16 * 3u + 1u] = s + off; meta_big16[u_b16 * 3u + 2u] = c; u_b16 += 1u;
        }
        off += c;
      }
      s += cnt;
    }
    meta_small[257u * 3u] = u_s;
    meta_big[95u * 3u] = u_b;
    meta_big16[35u * 3u] = u_b16;
    indirect_args[0] = 1u; indirect_args[1] = (p.gu_q4_fast != 0u) ? ((p.NI + 7u) / 8u) : ((p.NI + 3u) / 4u); indirect_args[2] = u_s;
    indirect_args[3] = 1u; indirect_args[4] = (p.NI + 15u) / 16u; indirect_args[5] = u_b;
    indirect_args[6] = 1u; indirect_args[7] = (p.dn_q4_fast != 0u && p.NI == 512u) ? ((p.H + 31u) / 32u) : ((p.dn_q4_fast != 0u) ? ((p.H + 7u) / 8u) : ((p.H + 3u) / 4u)); indirect_args[8] = u_s;
    indirect_args[9] = 1u; indirect_args[10] = (p.H + 31u) / 32u; indirect_args[11] = u_b;
    indirect_args[12] = 1u; indirect_args[13] = (p.NI + 15u) / 16u; indirect_args[14] = u_b16;
    indirect_args[15] = 1u; indirect_args[16] = (p.H + 31u) / 32u; indirect_args[17] = u_b16;
  }
}

// Launch 1 fallback for `NE > 256` (1 TG = 256 threads = 8 SGs).
// `slot_info[0..256)`: `(tok, k_slot)` per sorted slot; `[256..384)`: `tok_slots`; `[384..512)`: `tok_exps`.
kernel void oxil_q4_moe_route_pack(
    const device OxilActT* router_logits [[buffer(0)]],
    const device OxilActT* sh_gate_in [[buffer(1)]],
    device uint* slot_info [[buffer(2)]],
    device float* slot_w [[buffer(3)]],
    device uint* meta_small [[buffer(4)]],
    device uint* meta_big [[buffer(5)]],
    device OxilActT* sh_gate_out [[buffer(6)]],
    device uint* indirect_args [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    device uint* meta_big16 [[buffer(9)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tid = sg * 32u + lane;
  const uint total = p.L * p.TOPK;
  const uint rl_stride = p.NE + ((p.has_packed_sg == 1u) ? 1u : 0u);

  threadgroup float tg_vals[8 * 512];
  threadgroup uint raw_exp[256];
  threadgroup float raw_w[256];
  threadgroup uint sorted_exp[256];
  threadgroup uint sorted_orig[256];

  for (uint tok = sg; tok < p.L; tok += 8u) {
    const device OxilActT* row = router_logits + size_t(tok) * size_t(rl_stride);
    threadgroup float* sv = tg_vals + sg * 512u;
    float mx = -1e30f;
    for (uint idx = lane; idx < p.NE; idx += 32u) {
      const float v = act_ld(row[idx]);
      sv[idx] = v;
      mx = metal::max(mx, v);
    }
    const float gmax = simd_max(mx);
    float sm = 0.0f;
    for (uint idx = lane; idx < p.NE; idx += 32u) {
      const float e = metal::precise::exp(sv[idx] - gmax);
      sv[idx] = e;
      sm += e;
    }
    const float inv_s = 1.0f / simd_sum(sm);
    for (uint idx = lane; idx < p.NE; idx += 32u) {
      sv[idx] = act_ld(act_st(sv[idx] * inv_s));
    }

    float w_sum = 0.0f;
    for (uint j = 0u; j < p.TOPK; ++j) {
      float bv = -1e30f;
      uint bi = 0u;
      bool has = false;
      for (uint idx = lane; idx < p.NE; idx += 32u) {
        const float v = sv[idx];
        if (v > -1e29f && (!has || v >= bv)) {
          bv = v; bi = idx; has = true;
        }
      }
      const float gb = simd_max(bv);
      const uint gbi = simd_max((has && bv == gb) ? bi : 0u);
      if (lane == 0u) {
        const float sp = (gb > -1e29f) ? gb : 0.0f;
        uint si = gbi;
        if (!(gb > -1e29f)) {
          si = j;
          for (uint cand = 0u; cand < p.TOPK; ++cand) {
            bool used = false;
            for (uint prev = 0u; prev < j; ++prev) {
              if (raw_exp[tok * p.TOPK + prev] == cand) { used = true; break; }
            }
            if (!used) { si = cand; break; }
          }
        }
        if (gb > -1e29f) sv[gbi] = -1e30f;
        raw_exp[tok * p.TOPK + j] = si;
        raw_w[tok * p.TOPK + j] = sp;
        w_sum += sp;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
      const float inv_w = (p.norm_topk_prob != 0u && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
      for (uint j = 0u; j < p.TOPK; ++j) {
        raw_w[tok * p.TOPK + j] = act_ld(act_st(raw_w[tok * p.TOPK + j] * inv_w));
      }
      if (p.has_packed_sg != 2u) sh_gate_out[tok] = (p.has_packed_sg == 1u) ? row[p.NE] : sh_gate_in[tok];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < total) {
    const uint my_e = raw_exp[tid];
    uint rank = 0u;
    for (uint j = 0u; j < total; ++j) {
      const uint ej = raw_exp[j];
      if (ej < my_e || (ej == my_e && j < tid)) rank += 1u;
    }
    sorted_exp[rank] = my_e;
    sorted_orig[rank] = tid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < total) {
    const uint orig = sorted_orig[tid];
    const uint tok = orig / p.TOPK;
    const uint k_slot = orig % p.TOPK;
    slot_info[tid * 2u] = tok;
    slot_info[tid * 2u + 1u] = k_slot;
    slot_info[512u + tok * p.TOPK + k_slot] = tid;
    slot_info[768u + tok * p.TOPK + k_slot] = sorted_exp[tid];
    slot_w[tid] = raw_w[orig];
  }
  if (tid == 0u) {
    constexpr uint MAX_BIG = OXIL_Q4_BF16_MMA ? 16u : 8u;
    uint u_s = 0u, u_b = 0u, u_b16 = 0u, s = 0u;
    if (p.skip_shared == 0u) {
      for (uint off = 0u; off < p.L; ) {
        const uint c = min(p.L - off, MAX_BIG);
        if (c <= 2u) {
          meta_small[u_s * 3u + 0u] = 0xFFFFFFFFu; meta_small[u_s * 3u + 1u] = 256u + off; meta_small[u_s * 3u + 2u] = c; u_s += 1u;
        } else if (c <= 8u) {
          meta_big[u_b * 3u + 0u] = 0xFFFFFFFFu; meta_big[u_b * 3u + 1u] = 256u + off; meta_big[u_b * 3u + 2u] = c; u_b += 1u;
        } else {
          meta_big16[u_b16 * 3u + 0u] = 0xFFFFFFFFu; meta_big16[u_b16 * 3u + 1u] = 256u + off; meta_big16[u_b16 * 3u + 2u] = c; u_b16 += 1u;
        }
        off += c;
      }
    }
    while (s < total) {
      const uint e = sorted_exp[s];
      uint cnt = 1u;
      while (s + cnt < total && sorted_exp[s + cnt] == e) cnt += 1u;
      for (uint off = 0u; off < cnt; ) {
        const uint c = min(cnt - off, MAX_BIG);
        if (c <= 2u) {
          meta_small[u_s * 3u + 0u] = e; meta_small[u_s * 3u + 1u] = s + off; meta_small[u_s * 3u + 2u] = c; u_s += 1u;
        } else if (c <= 8u) {
          meta_big[u_b * 3u + 0u] = e; meta_big[u_b * 3u + 1u] = s + off; meta_big[u_b * 3u + 2u] = c; u_b += 1u;
        } else {
          meta_big16[u_b16 * 3u + 0u] = e; meta_big16[u_b16 * 3u + 1u] = s + off; meta_big16[u_b16 * 3u + 2u] = c; u_b16 += 1u;
        }
        off += c;
      }
      s += cnt;
    }
    meta_small[257u * 3u] = u_s;
    meta_big[95u * 3u] = u_b;
    meta_big16[35u * 3u] = u_b16;
    indirect_args[0] = 1u; indirect_args[1] = (p.gu_q4_fast != 0u) ? ((p.NI + 7u) / 8u) : ((p.NI + 3u) / 4u); indirect_args[2] = u_s;
    indirect_args[3] = 1u; indirect_args[4] = (p.NI + 15u) / 16u; indirect_args[5] = u_b;
    indirect_args[6] = 1u; indirect_args[7] = (p.dn_q4_fast != 0u && p.NI == 512u) ? ((p.H + 31u) / 32u) : ((p.dn_q4_fast != 0u) ? ((p.H + 7u) / 8u) : ((p.H + 3u) / 4u)); indirect_args[8] = u_s;
    indirect_args[9] = 1u; indirect_args[10] = (p.H + 31u) / 32u; indirect_args[11] = u_b;
    indirect_args[12] = 1u; indirect_args[13] = (p.NI + 15u) / 16u; indirect_args[14] = u_b16;
    indirect_args[15] = 1u; indirect_args[16] = (p.H + 31u) / 32u; indirect_args[17] = u_b16;
  }
}

// Launch 3b (Indirect, L >= 3): High-occupancy WN=4 1-acc/SG BM=8 BN=32 MMA down_proj (`cnt = 3..=8`).
// 6.9 KB SRAM, cooperative 128-thread `act` max-scan, double-buffered shared `x_s`, ZERO Apple7 2-acc spill!
// Grid: {1, ceil(H/32), u_b}, TG: {128, 1, 1}.
kernel void oxil_q4_moe_down_big(
    const device OxilActT* act [[buffer(0)]],
    const device uint8_t* rt_w [[buffer(1)]],
    const device ushort* rt_s [[buffer(2)]],
    const device ushort* rt_b [[buffer(3)]],
    const device uint8_t* sh_w [[buffer(4)]],
    const device ushort* sh_s [[buffer(5)]],
    const device ushort* sh_b [[buffer(6)]],
    const device uint* meta_big [[buffer(7)]],
    device OxilActT* out_slots [[buffer(8)]],
    constant Q4MoeParams& p [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u, X_STRIDE = 72u, W_STRIDE = 72u;
  const uint u = tgp.z;
  if (u >= meta_big[95u * 3u]) return;
  const uint expert = meta_big[u * 3u + 0u];
  const bool is_shared = (expert == 0xFFFFFFFFu);
  const uint start = meta_big[u * 3u + 1u];
  const uint count = meta_big[u * 3u + 2u];
  const uint tid = sg * 32u + lane;
  const uint h_sg = tgp.y * 32u + sg * 8u;
  const uint wr_loc = lane >> 2u, wc16 = lane & 3u;
  const uint out_col = h_sg + wr_loc;
  const bool col_ok = (out_col < p.H);
  const size_t e_base = is_shared ? 0u : size_t(expert) * size_t(p.H);
  const size_t row = e_base + size_t(col_ok ? out_col : 0u);
  const uint xr = tid >> 4u, xc4 = (tid & 15u) * 4u;

  alignas(16) threadgroup OxilQ4MmaT x_s[2 * 8 * X_STRIDE];
  alignas(16) threadgroup OxilQ4MmaT w_s[4 * 8 * W_STRIDE];
  threadgroup OxilQ4MmaT* my_ws = w_s + sg * (8u * W_STRIDE);

#if !OXIL_Q4_BF16_MMA
  threadgroup float x_inv[8], x_unscale[8];
  {
    float mx = 0.0f;
    if (xr < count) {
      const device OxilActT* ap = act + size_t(start + xr) * size_t(p.NI) + size_t(xc4);
      for (uint k_base = 0u; k_base < p.NI; k_base += BK) {
        const float4 fv = metal::abs(q4_act_ld4(ap + size_t(k_base)));
        mx = metal::max(mx, metal::max(metal::max(fv.x, fv.y), metal::max(fv.z, fv.w)));
      }
    }
    mx = q4_half_simd_max(mx);
    if ((tid & 15u) == 0u) {
      x_inv[xr] = (xr < count && mx > 1e-30f) ? (1024.0f / mx) : 0.0f;
      x_unscale[xr] = (xr < count && mx > 1e-30f) ? (mx / (1024.0f * 64.0f)) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

  const bool wf16 = (is_shared ? p.sh_f16 : p.rt_f16) != 0u;
  threadgroup vec<OxilQ4MmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(my_ws + wr_loc * W_STRIDE + wc16 * 16u);
  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  uint buf = 0u;
#if OXIL_BITS_R == 4 && OXIL_BITS_S == 4
  if ((p.NI & 127u) == 0u) {
    const uint col_sub = ((wc16 & 1u) * 2u + (wc16 >> 1u)) * 16u;
    threadgroup vec<OxilQ4MmaT, 4>* wd_sub =
        reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(my_ws + wr_loc * W_STRIDE + col_sub);
    const size_t rb = size_t(p.NI) / 2u;
    const uint gs_cur = is_shared ? uint(OXIL_GS_S) : uint(OXIL_GS_R);
    const size_t ng = size_t(p.NI / gs_cur);
    const device uint8_t* wp128 = (is_shared ? sh_w : rt_w) + row * rb + size_t(wc16 * 16u);
    const device ushort* sp = (is_shared ? sh_s : rt_s) + row * ng;
    const device ushort* bp = (is_shared ? sh_b : rt_b) + row * ng;
    for (uint k_base = 0u; k_base < p.NI; k_base += 128u) {
      const uint4 wv = col_ok ? ((const device uint4*)wp128)[0] : uint4(0u);
      const uint2 sh_hi = uint2(simd_shuffle_xor(wv.z, 2), simd_shuffle_xor(wv.w, 2));
      const uint2 sh_lo = uint2(simd_shuffle_xor(wv.x, 2), simd_shuffle_xor(wv.y, 2));
      const uint2 w_c[2] = {
          ((wc16 & 2u) == 0u) ? wv.xy : sh_hi,
          ((wc16 & 2u) == 0u) ? sh_lo : wv.zw};
      wp128 += 64u;
#pragma unroll
      for (uint h = 0u; h < 2u; ++h) {
        const uint k_cur = k_base + h * 64u;
        threadgroup OxilQ4MmaT* cur_xs = x_s + buf * (8u * X_STRIDE);
        threadgroup vec<OxilQ4MmaT, 4>* xd =
            reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(cur_xs + xr * X_STRIDE + xc4);
        if (xr < count) {
          const device OxilActT* ap = act + size_t(start + xr) * size_t(p.NI) + size_t(k_cur + xc4);
#if !OXIL_Q4_BF16_MMA
          xd[0] = half4(q4_act_ld4(ap) * x_inv[xr]);
#elif !OXIL_ACT_F16
          xd[0] = reinterpret_cast<const device bfloat4*>(ap)[0];
#else
          xd[0] = bfloat4(q4_act_ld4(ap));
#endif
        } else {
          xd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
        }
        if (col_ok) {
          const uint g = (k_cur + col_sub) / gs_cur;
          q4_dequant16_q4_u2(w_c[h], w16_ld(sp[g], wf16), w16_ld(bp[g], wf16), wd_sub);
        } else {
          wd_sub[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd_sub[1] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
          wd_sub[2] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd_sub[3] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          OxilQ4Sgm xm, wm;
          simdgroup_load(xm, cur_xs + uint(c) * 8u, X_STRIDE);
          simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc, xm, wm, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
      }
    }
  } else
#endif
  for (uint k_base = 0u; k_base < p.NI; k_base += BK) {
    threadgroup OxilQ4MmaT* cur_xs = x_s + buf * (8u * X_STRIDE);
    threadgroup vec<OxilQ4MmaT, 4>* xd =
        reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(cur_xs + xr * X_STRIDE + xc4);
    if (xr < count) {
      const device OxilActT* ap = act + size_t(start + xr) * size_t(p.NI) + size_t(k_base + xc4);
#if !OXIL_Q4_BF16_MMA
      xd[0] = half4(q4_act_ld4(ap) * x_inv[xr]);
#elif !OXIL_ACT_F16
      xd[0] = reinterpret_cast<const device bfloat4*>(ap)[0];
#else
      xd[0] = bfloat4(q4_act_ld4(ap));
#endif
    } else {
      xd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
    }
    if (col_ok) {
      const uint k0 = k_base + wc16 * 16u;
      if (is_shared) {
        const size_t rb = size_t(p.NI) * size_t(OXIL_BITS_S) / 8u, ng = size_t(p.NI / uint(OXIL_GS_S));
        const uint g = k0 / uint(OXIL_GS_S);
        q4_dequant16_sram<OXIL_BITS_S>(
            sh_w + row * rb + size_t(k0) * size_t(OXIL_BITS_S) / 8u,
            w16_ld(sh_s[row * ng + size_t(g)], wf16), w16_ld(sh_b[row * ng + size_t(g)], wf16), wd);
      } else {
#if OXIL_BITS_R == 0
        q4_dequant16_sram<0>(
            rt_w + (row * size_t(p.NI) + size_t(k0)) * 2u, 0.0f, 0.0f, wd, wf16);
#else
        const size_t rb = size_t(p.NI) * size_t(OXIL_BITS_R) / 8u, ng = size_t(p.NI / uint(OXIL_GS_R));
        const uint g = k0 / uint(OXIL_GS_R);
        q4_dequant16_sram<OXIL_BITS_R>(
            rt_w + row * rb + size_t(k0) * size_t(OXIL_BITS_R) / 8u,
            w16_ld(rt_s[row * ng + size_t(g)], wf16), w16_ld(rt_b[row * ng + size_t(g)], wf16), wd);
#endif
      }
    } else {
      wd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[1] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      wd[2] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[3] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilQ4Sgm xm, wm;
      simdgroup_load(xm, cur_xs + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, xm, wm, acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup float* my_o = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc, my_o, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint m = e >> 3u;
    const uint col = h_sg + (e & 7u);
    if (m < count && col < p.H) {
#if !OXIL_Q4_BF16_MMA
      out_slots[size_t(start + m) * size_t(p.H) + size_t(col)] = act_st(my_o[e] * x_unscale[m]);
#else
      out_slots[size_t(start + m) * size_t(p.H) + size_t(col)] = act_st(my_o[e]);
#endif
    }
  }
}

// Launch 4: Branchless TOPK-loop weighted routed sum + `sigmoid(sh_gate) * shared_out` -> `mlp_out [L, H]`.
// Grid: {ceil(H / 256), L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_moe_combine(
    const device OxilActT* out_slots [[buffer(0)]],
    const device uint* slot_info [[buffer(1)]],
    const device float* slot_w [[buffer(2)]],
    const device OxilActT* sh_gate [[buffer(3)]],
    device OxilActT* mlp_out [[buffer(4)]],
    constant Q4MoeParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y, h = tgp.x * 256u + tid;
  if (tok >= p.L || h >= p.H) return;
  const device uint* my_slots = slot_info + 512u + tok * p.TOPK;
  float acc = 0.0f;
  for (uint k = 0u; k < p.TOPK; ++k) {
    const uint s = my_slots[k];
    acc += act_ld(act_st(act_ld(out_slots[size_t(s) * size_t(p.H) + size_t(h)]) * slot_w[s]));
  }
  const float sh_v = act_ld(out_slots[size_t(256u + tok) * size_t(p.H) + size_t(h)]);
  const float g = act_ld(sh_gate[tok]);
  const float gate = act_ld(act_st(oxil_sigmoid(g)));
  mlp_out[size_t(tok) * size_t(p.H) + size_t(h)] = act_st(act_ld(act_st(acc)) + act_ld(act_st(gate * sh_v)));
}
)";
  return src;
}

}  // namespace oxil::metal
