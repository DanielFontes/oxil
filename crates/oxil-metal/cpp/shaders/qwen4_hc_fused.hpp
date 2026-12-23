#pragma once

#include "qwen4_hc_ple.hpp"
#include "qwen4_quant_helpers.hpp"

#include <string>

namespace oxil::metal {

// Clean-room 2-Launch (L=1..2) & 3-Launch (L=3..8) Fused Direct Metal Hyper-Connections:
//  - Eliminates 243-324 barriers/step, 162 prescale launches, and ALL 81 `[L, 8192]` `hc_up` DRAM trips!
//  - L=1..2: `oxil_q4_hc_norm_down_l12` (Split-K=4 over 4 HC streams + fused inject/RMSNorm)
//          + `oxil_q4_hc_up_mix_l12` (SRAM silu + 16-lane half-SIMD up_proj + sigmoid*normed + tap).
//  - L=3..8: `oxil_q4_hc_inject_norm`
//          + `oxil_q4_hc_down_splitk_mma` (Split-K=8 double-buffered SRAM-X BM=8 BN=32 MMA)
//          + `oxil_q4_hc_up_mix_mma` (fused Split-K reduce + silu/inj + 0-TG-barrier MMA up_proj + mix + tap).
inline std::string build_qwen4_hc_fused_source(
    bool use_bf16_hw, bool act_is_f16, int bits_d, int gs_d, int bits_u, int gs_u,
    bool is_l16 = false) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += build_qwen4_quant_helpers_source(use_bf16_hw);
  src += "#define OXIL_HC_BD " + std::to_string(bits_d) + "\n";
  src += "#define OXIL_HC_GD " + std::to_string(gs_d) + "\n";
  src += "#define OXIL_HC_BU " + std::to_string(bits_u) + "\n";
  src += "#define OXIL_HC_GU " + std::to_string(gs_u) + "\n";
  src += "#define OXIL_HC_L16 " + std::to_string(is_l16 ? 1 : 0) + "\n";

  src += R"(
struct Q4HcFusedParams {
  uint L, H, norm_groups, has_pending, emit_updated, has_inj, d_f16, u_f16;
  int tap_slot; uint total_taps, tap_mode; float eps;
};

// ============================================================================
// L = 1..2 Launch 1: Fused optional pending inject + RMSNorm + Split-K=4 down_proj (`H == 2048, HC == 4, R == 256`).
// Grid: {1, 4 * ((L == 1 ? 8 : 16) + has_inj), 1}, TG: {256, 1, 1}.
// ============================================================================
kernel void oxil_q4_hc_norm_down_l12(
    const device OxilActT* hyper_in [[buffer(0)]],
    const device OxilActT* pending_branch [[buffer(1)]],
    const device OxilActT* pending_inj [[buffer(2)]],
    const device OxilActT* hc_norm [[buffer(3)]],
    const device uint8_t* down_w [[buffer(4)]],
    const device ushort* down_s [[buffer(5)]],
    const device ushort* down_b [[buffer(6)]],
    device OxilActT* hyper_out [[buffer(7)]],
    device OxilActT* hc_normed [[buffer(8)]],
    device float* hc_parts [[buffer(9)]],
    constant Q4HcFusedParams& p [[buffer(10)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint H = 2048u, HC = 4u, K = 8192u, PER = 8u;
  const uint s = tgp.y & 3u;
  const uint g = tgp.y >> 2u;
  const uint pr = (p.has_inj != 0u) ? 260u : 256u;
  const bool df16 = (p.d_f16 != 0u);

  threadgroup OxilActT xs[2 * H];
  threadgroup float npart[8];

  const size_t s_base = size_t(s) * size_t(H);
  const device OxilActT* wp = hc_norm + size_t(s % p.norm_groups) * size_t(H);
  float wv[PER];
  for (uint i = 0u; i < PER; ++i) wv[i] = act_ld(wp[tid + i * 256u]);

  for (uint tk = 0u; tk < p.L; ++tk) {
    const device OxilActT* x_tok = hyper_in + size_t(tk) * size_t(K) + s_base;
    float v[PER], ss = 0.0f;
    OxilActT y_mine = act_st(0.0f), n_mine = act_st(0.0f);
    if (p.has_pending != 0u) {
      const device OxilActT* pb = pending_branch + size_t(tk) * size_t(H);
      const float gs = act_ld(pending_inj[size_t(tk) * HC + size_t(s)]);
      for (uint i = 0u; i < PER; ++i) {
        const uint c = tid + i * 256u;
        const float prod = act_ld(act_st(act_ld(pb[c]) * gs));
        const OxilActT u = act_st(act_ld(x_tok[c]) + prod);
        if (i == g) y_mine = u;
        v[i] = act_ld(u);
        ss = fma(v[i], v[i], ss);
      }
    } else {
      for (uint i = 0u; i < PER; ++i) {
        const uint c = tid + i * 256u;
        const OxilActT u = x_tok[c];
        if (i == g) y_mine = u;
        v[i] = act_ld(u);
        ss = fma(v[i], v[i], ss);
      }
    }
    ss = simd_sum(ss);
    if (lane == 0u) npart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += npart[i];
    const float inv = metal::rsqrt(tot / float(H) + p.eps);
    for (uint i = 0u; i < PER; ++i) {
      const uint c = tid + i * 256u;
      const OxilActT yn = act_st(v[i] * inv * (1.0f + wv[i]));
      xs[tk * H + c] = yn;
      if (i == g) n_mine = yn;
    }
    if (g < PER) {
      const size_t at = size_t(tk) * size_t(K) + s_base + size_t(g) * 256u + size_t(tid);
      hc_normed[at] = n_mine;
      if (p.emit_updated != 0u) hyper_out[at] = y_mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const size_t rb = size_t(K) * size_t(OXIL_HC_BD) / 8u;
  const size_t ng = size_t(K / uint(OXIL_HC_GD));
  const uint rps = (p.L == 2u) ? 2u : 4u;
  const uint ndg = (p.L == 2u) ? 16u : 8u;
  device float* pp0 = hc_parts + size_t(s) * size_t(pr);
  device float* pp1 = hc_parts + size_t(HC + s) * size_t(pr);

  if (g < ndg) {
    const size_t r0 = size_t(g) * size_t(8u * rps) + size_t(sg) * size_t(rps);
#if OXIL_HC_BD == 2 || OXIL_HC_BD == 3 || OXIL_HC_BD == 4 || OXIL_HC_BD == 6 || OXIL_HC_BD == 8
    constexpr size_t B256 = size_t(OXIL_HC_BD) * 32u;
    constexpr size_t B512 = size_t(OXIL_HC_BD) * 64u;
    if (p.L == 1u) {
      // Full-occupancy 36-TG quarter-SIMD (`4 rows/SG = 32 rows/TG -> ndg=8`, saturates 32/40-core Max!).
      const uint q_id = lane >> 3u;
      const uint q_lane = lane & 7u;
      const size_t ra = r0 + size_t(q_id);
      const size_t k_byte = size_t(s * H + q_lane * 32u) * size_t(OXIL_HC_BD) / 8u;
      const device uint8_t* wpa = down_w + ra * rb + k_byte;
      const device ushort* spa = down_s + ra * ng;
      const device ushort* bpa = down_b + ra * ng;
      float acc0 = 0.0f;
      for (uint k_base = 0u; k_base < H; k_base += 256u) {
        const uint kl = k_base + q_lane * 32u;
        const size_t gg = size_t((s * H + kl) / uint(OXIL_HC_GD));
        acc0 += q4_dot32_tg_1x1<OXIL_HC_BD>(wpa, xs + kl, w16_ld(spa[gg], df16), w16_ld(bpa[gg], df16));
        wpa += B256;
      }
      acc0 += simd_shuffle_down(acc0, 4); acc0 += simd_shuffle_down(acc0, 2); acc0 += simd_shuffle_down(acc0, 1);
      if (q_lane == 0u) pp0[ra] = acc0;
    } else {
      // Half-SIMD across ALL 2/3/4/6/8-bit (`16 lanes/row x 32 elems`, 1 weight load reused across L=2!).
      const uint h_id = lane >> 4u;
      const uint h_lane = lane & 15u;
      const size_t r = r0 + size_t(h_id);
      const size_t k_byte = size_t(s * H + h_lane * 32u) * size_t(OXIL_HC_BD) / 8u;
      const device uint8_t* wp = down_w + r * rb + k_byte;
      const device ushort* sp = down_s + r * ng;
      const device ushort* bp = down_b + r * ng;
      float acc0 = 0.0f, acc1 = 0.0f;
      for (uint k_base = 0u; k_base < H; k_base += 512u) {
        const uint kl = k_base + h_lane * 32u;
        const size_t gg = size_t((s * H + kl) / uint(OXIL_HC_GD));
        q4_dot32_tg_1x2<OXIL_HC_BD>(wp, xs + kl, xs + H + kl, w16_ld(sp[gg], df16), w16_ld(bp[gg], df16), acc0, acc1);
        wp += B512;
      }
      acc0 += simd_shuffle_down(acc0, 8); acc0 += simd_shuffle_down(acc0, 4);
      acc0 += simd_shuffle_down(acc0, 2); acc0 += simd_shuffle_down(acc0, 1);
      acc1 += simd_shuffle_down(acc1, 8); acc1 += simd_shuffle_down(acc1, 4);
      acc1 += simd_shuffle_down(acc1, 2); acc1 += simd_shuffle_down(acc1, 1);
      if (h_lane == 0u) { pp0[r] = acc0; pp1[r] = acc1; }
    }
#else
    if (p.L == 1u) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (uint k_base = 0u; k_base < H; k_base += 512u) {
        const uint kl = k_base + lane * 16u;
        float xt[16];
        const float sx = q4_load_tg_xt16<OXIL_HC_BD>(xs + kl, xt);
        const uint k_glob = s * H + kl;
        const size_t ko = size_t(k_glob) * size_t(OXIL_HC_BD) / 8u;
        const size_t gg = size_t(k_glob / uint(OXIL_HC_GD));
        a0 += q4_qdot16<OXIL_HC_BD>(down_w + r0 * rb + ko, xt, w16_ld(down_s[r0 * ng + gg], df16), w16_ld(down_b[r0 * ng + gg], df16), sx);
        a1 += q4_qdot16<OXIL_HC_BD>(down_w + (r0 + 1u) * rb + ko, xt, w16_ld(down_s[(r0 + 1u) * ng + gg], df16), w16_ld(down_b[(r0 + 1u) * ng + gg], df16), sx);
        a2 += q4_qdot16<OXIL_HC_BD>(down_w + (r0 + 2u) * rb + ko, xt, w16_ld(down_s[(r0 + 2u) * ng + gg], df16), w16_ld(down_b[(r0 + 2u) * ng + gg], df16), sx);
        a3 += q4_qdot16<OXIL_HC_BD>(down_w + (r0 + 3u) * rb + ko, xt, w16_ld(down_s[(r0 + 3u) * ng + gg], df16), w16_ld(down_b[(r0 + 3u) * ng + gg], df16), sx);
      }
      a0 = simd_sum(a0); if (lane == 0u) pp0[r0] = a0;
      a1 = simd_sum(a1); if (lane == 0u) pp0[r0 + 1u] = a1;
      a2 = simd_sum(a2); if (lane == 0u) pp0[r0 + 2u] = a2;
      a3 = simd_sum(a3); if (lane == 0u) pp0[r0 + 3u] = a3;
    } else {
      float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
      for (uint k_base = 0u; k_base < H; k_base += 512u) {
        const uint kl = k_base + lane * 16u;
        float xt0[16], xt1[16];
        const float sx0 = q4_load_tg_xt16<OXIL_HC_BD>(xs + kl, xt0);
        const float sx1 = q4_load_tg_xt16<OXIL_HC_BD>(xs + H + kl, xt1);
        const uint k_glob = s * H + kl;
        const size_t ko = size_t(k_glob) * size_t(OXIL_HC_BD) / 8u;
        const size_t gg = size_t(k_glob / uint(OXIL_HC_GD));
        const float sc0 = w16_ld(down_s[r0 * ng + gg], df16), bi0 = w16_ld(down_b[r0 * ng + gg], df16);
        a0 += q4_qdot16<OXIL_HC_BD>(down_w + r0 * rb + ko, xt0, sc0, bi0, sx0);
        a1 += q4_qdot16<OXIL_HC_BD>(down_w + r0 * rb + ko, xt1, sc0, bi0, sx1);
        const float sc1 = w16_ld(down_s[(r0 + 1u) * ng + gg], df16), bi1 = w16_ld(down_b[(r0 + 1u) * ng + gg], df16);
        b0 += q4_qdot16<OXIL_HC_BD>(down_w + (r0 + 1u) * rb + ko, xt0, sc1, bi1, sx0);
        b1 += q4_qdot16<OXIL_HC_BD>(down_w + (r0 + 1u) * rb + ko, xt1, sc1, bi1, sx1);
      }
      a0 = simd_sum(a0); if (lane == 0u) pp0[r0] = a0;
      a1 = simd_sum(a1); if (lane == 0u) pp1[r0] = a1;
      b0 = simd_sum(b0); if (lane == 0u) pp0[r0 + 1u] = b0;
      b1 = simd_sum(b1); if (lane == 0u) pp1[r0 + 1u] = b1;
    }
#endif
  } else if (p.has_inj != 0u && sg < HC) {
    const size_t r = 256u + size_t(sg);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint k_base = 0u; k_base < H; k_base += 512u) {
      const uint kl = k_base + lane * 16u;
      float xt0[16];
      const float sx0 = q4_load_tg_xt16<OXIL_HC_BD>(xs + kl, xt0);
      const uint k_glob = s * H + kl;
      const size_t ko = size_t(k_glob) * size_t(OXIL_HC_BD) / 8u;
      const size_t gg = size_t(k_glob / uint(OXIL_HC_GD));
      const float sc = w16_ld(down_s[r * ng + gg], df16), bi = w16_ld(down_b[r * ng + gg], df16);
      a0 += q4_qdot16<OXIL_HC_BD>(down_w + r * rb + ko, xt0, sc, bi, sx0);
      if (p.L == 2u) {
        float xt1[16];
        const float sx1 = q4_load_tg_xt16<OXIL_HC_BD>(xs + H + kl, xt1);
        a1 += q4_qdot16<OXIL_HC_BD>(down_w + r * rb + ko, xt1, sc, bi, sx1);
      }
    }
    a0 = simd_sum(a0); if (lane == 0u) pp0[r] = a0;
    if (p.L == 2u) { a1 = simd_sum(a1); if (lane == 0u) pp1[r] = a1; }
  }
}

// ============================================================================
// L = 1..2 Launch 2: Reduces Split-K=4 parts -> silu/inj in SRAM -> half-SIMD up_proj + mix + tap!
// Grid: {1, H / 8, 1}, TG: {64, 1, 1}.
// ============================================================================
kernel void oxil_q4_hc_up_mix_l12(
    const device float* hc_parts [[buffer(0)]],
    const device uint8_t* up_w [[buffer(1)]],
    const device ushort* up_s [[buffer(2)]],
    const device ushort* up_b [[buffer(3)]],
    const device OxilActT* hc_normed [[buffer(4)]],
    const device OxilActT* hyper [[buffer(5)]],
    device OxilActT* inj_out [[buffer(6)]],
    device OxilActT* mixed_out [[buffer(7)]],
    device OxilActT* taps_out [[buffer(8)]],
    constant Q4HcFusedParams& p [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint HC = 4u, R = 256u;
  const uint tid = sg * 32u + lane;
  const uint pr = (p.has_inj != 0u) ? 260u : 256u;
  const bool uf16 = (p.u_f16 != 0u);
  const float inv_hc = act_ld(act_st(0.25f));

  threadgroup OxilActT acts[2 * R];
  for (uint tk = 0u; tk < p.L; ++tk) {
    const device float* pt = hc_parts + size_t(tk * HC) * size_t(pr);
    for (uint i = tid; i < R; i += 64u) {
      const float raw = pt[i] + pt[pr + i] + pt[2u * pr + i] + pt[3u * pr + i];
      const float v = act_ld(act_st(act_ld(act_st(raw)) * inv_hc));
      const float sig = act_ld(act_st(oxil_sigmoid(v)));
      acts[tk * R + i] = act_st(v * sig);
    }
    if (p.has_inj != 0u && tgp.y == 0u && tid < HC) {
      const uint i = R + tid;
      const float raw = pt[i] + pt[pr + i] + pt[2u * pr + i] + pt[3u * pr + i];
      const float v = act_ld(act_st(act_ld(act_st(raw)) * inv_hc));
      const float sig = act_ld(act_st(oxil_sigmoid(v)));
      inj_out[size_t(tk) * HC + size_t(tid)] = act_st(2.0f * sig);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

#if OXIL_HC_BU == 2 || OXIL_HC_BU == 3 || OXIL_HC_BU == 4 || OXIL_HC_BU == 6 || OXIL_HC_BU == 8
  if (p.L == 1u) {
    // 4-stream parallel dual-row quarter-SIMD across ALL 2/3/4/6/8-bit (`q_id = 0..3` = HC streams s=0..3!).
    const uint q_id = lane >> 3u, q_lane = lane & 7u;
    const uint h_sg = tgp.y * 8u + sg * 4u;
    const size_t rb = size_t(R) * size_t(OXIL_HC_BU) / 8u, ng = size_t(R / uint(OXIL_HC_GU));
    const size_t gg = size_t((q_lane * 32u) / uint(OXIL_HC_GU));
    const size_t w_off = size_t(q_lane) * size_t(OXIL_HC_BU) * 4u;
    const threadgroup OxilActT* ap = acts + q_lane * 32u;
    for (uint pair = 0u; pair < 2u; ++pair) {
      const uint col0 = h_sg + pair * 2u, col1 = col0 + 1u;
      const size_t r0 = size_t(q_id) * size_t(p.H) + size_t(col0);
      const size_t r1 = r0 + 1u;
      float d0 = 0.0f, d1 = 0.0f;
      q4_dot32_tg_2x1<OXIL_HC_BU>(
          up_w + r0 * rb + w_off, up_w + r1 * rb + w_off, ap,
          w16_ld(up_s[r0 * ng + gg], uf16), w16_ld(up_b[r0 * ng + gg], uf16),
          w16_ld(up_s[r1 * ng + gg], uf16), w16_ld(up_b[r1 * ng + gg], uf16), d0, d1);
      d0 += simd_shuffle_down(d0, 4); d0 += simd_shuffle_down(d0, 2); d0 += simd_shuffle_down(d0, 1);
      d1 += simd_shuffle_down(d1, 4); d1 += simd_shuffle_down(d1, 2); d1 += simd_shuffle_down(d1, 1);
      float m0 = 0.0f, m1 = 0.0f;
      if (q_lane == 0u) {
        const float u0 = act_ld(act_st(d0)), u1 = act_ld(act_st(d1));
        const float g0 = act_ld(act_st(oxil_sigmoid(u0)));
        const float g1 = act_ld(act_st(oxil_sigmoid(u1)));
        m0 = act_ld(act_st(g0 * act_ld(hc_normed[r0])));
        m1 = act_ld(act_st(g1 * act_ld(hc_normed[r1])));
      }
      m0 += simd_shuffle_down(m0, 16); m0 += simd_shuffle_down(m0, 8);
      m1 += simd_shuffle_down(m1, 16); m1 += simd_shuffle_down(m1, 8);
      if (lane == 0u) {
        const OxilActT mv0 = act_st(m0 * 0.25f), mv1 = act_st(m1 * 0.25f);
        mixed_out[col0] = mv0; mixed_out[col1] = mv1;
        if (p.tap_slot >= 0) {
          for (uint i = 0u; i < 2u; ++i) {
            const uint c = col0 + i;
            OxilActT tv = (i == 0u) ? mv0 : mv1;
            if (p.tap_mode == 1u) {
              float hs = act_ld(hyper[c]) + act_ld(hyper[size_t(p.H) + c])
                       + act_ld(hyper[size_t(2u * p.H) + c]) + act_ld(hyper[size_t(3u * p.H) + c]);
              tv = act_st(hs * 0.25f);
            }
            taps_out[size_t(p.tap_slot) * size_t(p.H) + size_t(c)] = tv;
          }
        }
      }
    }
    return;
  } else {
    // Single-weight-read L=2 4-stream parallel quarter-SIMD (`q_id = 0..3` = streams s=0..3, 2x less DRAM!).
    const uint q_id = lane >> 3u, q_lane = lane & 7u;
    const uint h_sg = tgp.y * 8u + sg * 4u;
    const size_t rb = size_t(R) * size_t(OXIL_HC_BU) / 8u, ng = size_t(R / uint(OXIL_HC_GU));
    const size_t gg = size_t((q_lane * 32u) / uint(OXIL_HC_GU));
    const size_t w_off = size_t(q_lane) * size_t(OXIL_HC_BU) * 4u;
    const threadgroup OxilActT* ap0 = acts + q_lane * 32u;
    const threadgroup OxilActT* ap1 = acts + R + q_lane * 32u;
    for (uint ci = 0u; ci < 4u; ++ci) {
      const uint col = h_sg + ci;
      const size_t r = size_t(q_id) * size_t(p.H) + size_t(col);
      float d0 = 0.0f, d1 = 0.0f;
      q4_dot32_tg_1x2<OXIL_HC_BU>(
          up_w + r * rb + w_off, ap0, ap1, w16_ld(up_s[r * ng + gg], uf16), w16_ld(up_b[r * ng + gg], uf16), d0, d1);
      d0 += simd_shuffle_down(d0, 4); d0 += simd_shuffle_down(d0, 2); d0 += simd_shuffle_down(d0, 1);
      d1 += simd_shuffle_down(d1, 4); d1 += simd_shuffle_down(d1, 2); d1 += simd_shuffle_down(d1, 1);
      float m0 = 0.0f, m1 = 0.0f;
      if (q_lane == 0u) {
        const float g0 = act_ld(act_st(oxil_sigmoid(act_ld(act_st(d0)))));
        const float g1 = act_ld(act_st(oxil_sigmoid(act_ld(act_st(d1)))));
        m0 = act_ld(act_st(g0 * act_ld(hc_normed[r])));
        m1 = act_ld(act_st(g1 * act_ld(hc_normed[size_t(HC * p.H) + r])));
      }
      m0 += simd_shuffle_down(m0, 16); m0 += simd_shuffle_down(m0, 8);
      m1 += simd_shuffle_down(m1, 16); m1 += simd_shuffle_down(m1, 8);
      if (lane == 0u) {
        const OxilActT mv0 = act_st(m0 * 0.25f), mv1 = act_st(m1 * 0.25f);
        mixed_out[col] = mv0;
        mixed_out[size_t(p.H) + size_t(col)] = mv1;
        if (p.tap_slot >= 0) {
          for (uint tk = 0u; tk < 2u; ++tk) {
            OxilActT tv = (tk == 0u) ? mv0 : mv1;
            if (p.tap_mode == 1u) {
              const size_t hb = size_t(tk) * size_t(HC * p.H) + size_t(col);
              float hs = act_ld(hyper[hb]) + act_ld(hyper[hb + size_t(p.H)])
                       + act_ld(hyper[hb + size_t(2u * p.H)]) + act_ld(hyper[hb + size_t(3u * p.H)]);
              tv = act_st(hs * 0.25f);
            }
            taps_out[(size_t(tk) * size_t(p.total_taps) + size_t(p.tap_slot)) * size_t(p.H) + size_t(col)] = tv;
          }
        }
      }
    }
    return;
  }
#endif

  const uint half_id = lane >> 4u;
  const uint hl = lane & 15u;
  const uint h_base = tgp.y * 8u + sg * 4u + half_id * 2u;

  float xt0[16], xt1[16];
  const float sx0 = q4_load_tg_xt16<OXIL_HC_BU>(acts + hl * 16u, xt0);
  const float sx1 = (p.L == 2u) ? q4_load_tg_xt16<OXIL_HC_BU>(acts + R + hl * 16u, xt1) : 0.0f;
  const size_t rb = size_t(R) * size_t(OXIL_HC_BU) / 8u;
  const size_t ng = size_t(R / uint(OXIL_HC_GU));
  const size_t ko = size_t(hl * 16u) * size_t(OXIL_HC_BU) / 8u;
  const size_t gg = size_t((hl * 16u) / uint(OXIL_HC_GU));

  float mix0_0 = 0.0f, mix0_1 = 0.0f, mix1_0 = 0.0f, mix1_1 = 0.0f;
  for (uint s = 0u; s < HC; ++s) {
    const size_t r0 = size_t(s) * size_t(p.H) + size_t(h_base);
    const size_t r1 = r0 + 1u;
    const float sc0 = w16_ld(up_s[r0 * ng + gg], uf16), bi0 = w16_ld(up_b[r0 * ng + gg], uf16);
    float d0 = q4_qdot16<OXIL_HC_BU>(up_w + r0 * rb + ko, xt0, sc0, bi0, sx0);
    d0 += simd_shuffle_down(d0, 8); d0 += simd_shuffle_down(d0, 4);
    d0 += simd_shuffle_down(d0, 2); d0 += simd_shuffle_down(d0, 1);
    if (hl == 0u) {
      const float u0 = act_ld(act_st(d0));
      const float g0 = act_ld(act_st(oxil_sigmoid(u0)));
      mix0_0 += act_ld(act_st(g0 * act_ld(hc_normed[r0])));
    }
    if (p.L == 2u) {
      float d1 = q4_qdot16<OXIL_HC_BU>(up_w + r0 * rb + ko, xt1, sc0, bi0, sx1);
      d1 += simd_shuffle_down(d1, 8); d1 += simd_shuffle_down(d1, 4);
      d1 += simd_shuffle_down(d1, 2); d1 += simd_shuffle_down(d1, 1);
      if (hl == 0u) {
        const float u1 = act_ld(act_st(d1));
        const float g1 = act_ld(act_st(oxil_sigmoid(u1)));
        mix1_0 += act_ld(act_st(g1 * act_ld(hc_normed[size_t(HC * p.H) + r0])));
      }
    }
    const float sc1 = w16_ld(up_s[r1 * ng + gg], uf16), bi1 = w16_ld(up_b[r1 * ng + gg], uf16);
    float e0 = q4_qdot16<OXIL_HC_BU>(up_w + r1 * rb + ko, xt0, sc1, bi1, sx0);
    e0 += simd_shuffle_down(e0, 8); e0 += simd_shuffle_down(e0, 4);
    e0 += simd_shuffle_down(e0, 2); e0 += simd_shuffle_down(e0, 1);
    if (hl == 0u) {
      const float u0 = act_ld(act_st(e0));
      const float g0 = act_ld(act_st(oxil_sigmoid(u0)));
      mix0_1 += act_ld(act_st(g0 * act_ld(hc_normed[r1])));
    }
    if (p.L == 2u) {
      float e1 = q4_qdot16<OXIL_HC_BU>(up_w + r1 * rb + ko, xt1, sc1, bi1, sx1);
      e1 += simd_shuffle_down(e1, 8); e1 += simd_shuffle_down(e1, 4);
      e1 += simd_shuffle_down(e1, 2); e1 += simd_shuffle_down(e1, 1);
      if (hl == 0u) {
        const float u1 = act_ld(act_st(e1));
        const float g1 = act_ld(act_st(oxil_sigmoid(u1)));
        mix1_1 += act_ld(act_st(g1 * act_ld(hc_normed[size_t(HC * p.H) + r1])));
      }
    }
  }

  if (hl == 0u) {
    const OxilActT m00 = act_st(mix0_0 * 0.25f), m01 = act_st(mix0_1 * 0.25f);
    mixed_out[h_base] = m00; mixed_out[h_base + 1u] = m01;
    if (p.L == 2u) {
      const OxilActT m10 = act_st(mix1_0 * 0.25f), m11 = act_st(mix1_1 * 0.25f);
      mixed_out[size_t(p.H) + size_t(h_base)] = m10;
      mixed_out[size_t(p.H) + size_t(h_base + 1u)] = m11;
    }
    if (p.tap_slot >= 0) {
      for (uint tk = 0u; tk < p.L; ++tk) {
        for (uint i = 0u; i < 2u; ++i) {
          const uint c = h_base + i;
          OxilActT tv = (tk == 0u) ? ((i == 0u) ? m00 : m01)
                                   : ((i == 0u) ? act_st(mix1_0 * 0.25f) : act_st(mix1_1 * 0.25f));
          if (p.tap_mode == 1u) {
            const size_t hb = size_t(tk) * size_t(HC * p.H) + size_t(c);
            float hs = act_ld(hyper[hb]) + act_ld(hyper[hb + size_t(p.H)])
                     + act_ld(hyper[hb + size_t(2u * p.H)]) + act_ld(hyper[hb + size_t(3u * p.H)]);
            tv = act_st(hs * 0.25f);
          }
          taps_out[(size_t(tk) * size_t(p.total_taps) + size_t(p.tap_slot)) * size_t(p.H) + size_t(c)] = tv;
        }
      }
    }
  }
}

// ============================================================================
// L = 3..32 Launch 2: Split-K=8 1-acc/SG BM=8 (or BM=16 on A9+) BN=32 MMA down_proj (72 TGs, 16 chunks/TG!).
// Zero DRAM prescan on Apple7/8: consumes exact per-half-stream `norm_max` from `oxil_q4_hc_inject_norm`.
// Grid: {m_tiles, ceil(PR / 32), 8}, TG: {128, 1, 1}. Writes `hc_parts [8, L, PR]` FP32.
// ============================================================================
kernel void oxil_q4_hc_down_splitk_mma(
    const device OxilActT* hc_normed [[buffer(0)]],
    const device uint8_t* down_w [[buffer(1)]],
    const device ushort* down_s [[buffer(2)]],
    const device ushort* down_b [[buffer(3)]],
    device float* hc_parts [[buffer(4)]],
    const device float* norm_max [[buffer(5)]],
    constant Q4HcFusedParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u, X_STRIDE = 72u, W_STRIDE = 72u, SPLIT_K = 16u;
  constexpr uint BM = OXIL_HC_L16 ? 16u : 8u;
  const uint m_base = tgp.x * BM;
  if (m_base >= p.L) return;
  const uint pr = (p.has_inj != 0u) ? 260u : 256u;
  const uint K = 4u * p.H;
  const uint n_chunks = K / BK;
  const uint sp = tgp.z;
  const uint c_start = (sp * n_chunks) / SPLIT_K;
  const uint c_end = ((sp + 1u) * n_chunks) / SPLIT_K;
  const uint tid = sg * 32u + lane;
  const uint row_base = tgp.y * 32u + sg * 8u;
  const uint wr_loc = lane >> 2u, wc16 = lane & 3u;
  const uint row = row_base + wr_loc;
  const bool row_ok = (row < pr);
  const uint xr = tid >> 4u, xc4 = (tid & 15u) * 4u;
  const bool df16 = (p.d_f16 != 0u);

  alignas(16) threadgroup OxilQ4MmaT x_s[2 * BM * X_STRIDE];
  alignas(16) threadgroup OxilQ4MmaT w_s[4 * 8 * W_STRIDE];
  threadgroup OxilQ4MmaT* my_ws = w_s + sg * (8u * W_STRIDE);

#if !OXIL_Q4_BF16_MMA
  float x_inv_r[OXIL_HC_L16 ? 2 : 1];
  for (uint mr = 0u; mr < (OXIL_HC_L16 ? 2u : 1u); ++mr) {
    const uint gr = m_base + xr + mr * 8u;
    const float mx = (gr < p.L) ? norm_max[size_t(gr) * 8u + size_t(sp >> 1u)] : 0.0f;
    x_inv_r[mr] = (gr < p.L && mx > 1e-30f) ? (1024.0f / mx) : 0.0f;
  }
#endif

  const size_t rb = size_t(K) * size_t(OXIL_HC_BD) / 8u;
  const size_t ng = size_t(K / uint(OXIL_HC_GD));
  const device uint8_t* wp = down_w + size_t(row_ok ? row : 0u) * rb;
  const device ushort* sp_p = down_s + size_t(row_ok ? row : 0u) * ng;
  const device ushort* bp_p = down_b + size_t(row_ok ? row : 0u) * ng;
  threadgroup vec<OxilQ4MmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(my_ws + wr_loc * W_STRIDE + wc16 * 16u);
  simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#if OXIL_HC_L16
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif
  uint buf = 0u;
  for (uint ch = c_start; ch < c_end; ++ch) {
    const uint k_base = ch * BK;
    threadgroup OxilQ4MmaT* cur_xs = x_s + buf * (BM * X_STRIDE);
    for (uint mr = 0u; mr < (OXIL_HC_L16 ? 2u : 1u); ++mr) {
      const uint r_ld = xr + mr * 8u, gr = m_base + r_ld;
      threadgroup vec<OxilQ4MmaT, 4>* xd =
          reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(cur_xs + r_ld * X_STRIDE + xc4);
      if (gr < p.L) {
        const float4 fv = q4_act_ld4(hc_normed + size_t(gr) * size_t(K) + size_t(k_base + xc4));
#if !OXIL_Q4_BF16_MMA
        xd[0] = half4(fv * x_inv_r[mr]);
#else
        xd[0] = bfloat4(fv);
#endif
      } else {
        xd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      }
    }
    if (row_ok) {
      const uint k0 = k_base + wc16 * 16u, gg = k0 / uint(OXIL_HC_GD);
      q4_dequant16_sram<OXIL_HC_BD>(
          wp + size_t(k0) * size_t(OXIL_HC_BD) / 8u, w16_ld(sp_p[gg], df16), w16_ld(bp_p[gg], df16), wd);
    } else {
      wd[0] = wd[1] = wd[2] = wd[3] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilQ4Sgm xm, wm;
      simdgroup_load(xm, cur_xs + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, xm, wm, acc);
#if OXIL_HC_L16
      OxilQ4Sgm xm1;
      simdgroup_load(xm1, cur_xs + 8u * X_STRIDE + uint(c) * 8u, X_STRIDE);
      simdgroup_multiply_accumulate(acc1, xm1, wm, acc1);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup float* sg_out = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc, sg_out, 8u);
#if OXIL_HC_L16
  simdgroup_store(acc1, sg_out + 64u, 8u);
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint r = e >> 3u, gr0 = m_base + r;
    const uint col = row_base + (e & 7u);
    if (gr0 < p.L && col < pr) {
#if !OXIL_Q4_BF16_MMA
      const float mx0 = norm_max[size_t(gr0) * 8u + size_t(sp >> 1u)];
      const float val = sg_out[e] * ((mx0 > 1e-30f) ? (mx0 / (1024.0f * 64.0f)) : 0.0f);
#else
      const float val = sg_out[e];
#endif
      hc_parts[(size_t(sp) * size_t(p.L) + size_t(gr0)) * size_t(pr) + size_t(col)] = val;
    }
#if OXIL_HC_L16
    const uint r1 = r + 8u, gr1 = m_base + r1;
    if (gr1 < p.L && col < pr) {
#if !OXIL_Q4_BF16_MMA
      const float mx1 = norm_max[size_t(gr1) * 8u + size_t(sp >> 1u)];
      const float val1 = sg_out[64u + e] * ((mx1 > 1e-30f) ? (mx1 / (1024.0f * 64.0f)) : 0.0f);
#else
      const float val1 = sg_out[64u + e];
#endif
      hc_parts[(size_t(sp) * size_t(p.L) + size_t(gr1)) * size_t(pr) + size_t(col)] = val1;
    }
#endif
  }
}

// ============================================================================
// L = 3..32 Launch 3a: 8-TG Split-K=8 reduce + silu/inj + prescale ONCE into `a_mma [l_pad, 256]`!
// Grid: {1, l_pad, 1}, TG: {256, 1, 1}.
// ============================================================================
kernel void oxil_q4_hc_reduce_silu_mma(
    const device float* hc_parts [[buffer(0)]], device OxilQ4MmaT* a_mma [[buffer(1)]],
    device float* a_unscale [[buffer(2)]], device OxilActT* inj_out [[buffer(3)]],
    constant Q4HcFusedParams& p [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint HC = 4u, R = 256u, SPLIT_K = 16u;
  const uint tok = tgp.y;
  const uint pr = (p.has_inj != 0u) ? 260u : 256u;
  if (tok >= p.L) {
    a_mma[size_t(tok) * size_t(R) + size_t(tid)] = OxilQ4MmaT(0.0f);
    if (tid == 0u) a_unscale[tok] = 0.0f;
    return;
  }
  const float inv_hc = act_ld(act_st(0.25f));
  float raw = 0.0f;
#pragma unroll
  for (uint sp = 0u; sp < SPLIT_K; ++sp) {
    raw += hc_parts[(size_t(sp) * size_t(p.L) + size_t(tok)) * size_t(pr) + size_t(tid)];
  }
  const float v = act_ld(act_st(act_ld(act_st(raw)) * inv_hc));
  const float sig = act_ld(act_st(oxil_sigmoid(v)));
  const float av = act_ld(act_st(v * sig));
#if !OXIL_Q4_BF16_MMA
  const float mx = simd_max(metal::abs(av));
  threadgroup float sm[8];
  if (lane == 0u) sm[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float gmax = metal::max(metal::max(metal::max(sm[0], sm[1]), metal::max(sm[2], sm[3])),
                                metal::max(metal::max(sm[4], sm[5]), metal::max(sm[6], sm[7])));
  const float inv_a = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
  if (tid == 0u) a_unscale[tok] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
  a_mma[size_t(tok) * size_t(R) + size_t(tid)] = half(av * inv_a);
#else
  if (tid == 0u) a_unscale[tok] = 1.0f;
  a_mma[size_t(tok) * size_t(R) + size_t(tid)] = bfloat(av);
#endif
  if (p.has_inj != 0u && tid < HC) {
    const uint col = R + tid;
    float iraw = 0.0f;
#pragma unroll
    for (uint sp = 0u; sp < SPLIT_K; ++sp) {
      iraw += hc_parts[(size_t(sp) * size_t(p.L) + size_t(tok)) * size_t(pr) + size_t(col)];
    }
    const float iv = act_ld(act_st(act_ld(act_st(iraw)) * inv_hc));
    const float isig = act_ld(act_st(oxil_sigmoid(iv)));
    inj_out[size_t(tok) * HC + size_t(tid)] = act_st(2.0f * isig);
  }
}

// ============================================================================
// L = 3..32 Launch 3b: Ultra-lean 2.3 KB SRAM, 0-TG-barrier, 128-TG MMA up_proj + mix + tap!
// Grid: {m_tiles, H / 16, 1} (128 TGs), TG: {64, 1, 1}.
// ============================================================================
kernel void oxil_q4_hc_up_mix_mma(
    const device OxilQ4MmaT* a_mma [[buffer(0)]], const device float* a_unscale [[buffer(1)]],
    const device uint8_t* up_w [[buffer(2)]], const device ushort* up_s [[buffer(3)]],
    const device ushort* up_b [[buffer(4)]], const device OxilActT* hc_normed [[buffer(5)]],
    const device OxilActT* hyper [[buffer(6)]], device OxilActT* mixed_out [[buffer(7)]],
    device OxilActT* taps_out [[buffer(8)]], constant Q4HcFusedParams& p [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint HC = 4u, R = 256u, W_STRIDE = 72u;
  constexpr uint BM = OXIL_HC_L16 ? 16u : 8u;
  const uint m_base = tgp.x * BM;
  if (m_base >= p.L) return;
  const bool uf16 = (p.u_f16 != 0u);

  alignas(16) threadgroup OxilQ4MmaT w_s[2 * 8 * W_STRIDE];
  threadgroup OxilQ4MmaT* my_ws = w_s + sg * (8u * W_STRIDE);
  threadgroup float* my_os = reinterpret_cast<threadgroup float*>(my_ws);

  const uint h_sg = tgp.y * 16u + sg * 8u;
  const uint wr_loc = lane >> 2u, wc16 = lane & 3u;
  const size_t rb = size_t(R) * size_t(OXIL_HC_BU) / 8u;
  const size_t ng = size_t(R / uint(OXIL_HC_GU));
  threadgroup vec<OxilQ4MmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(my_ws + wr_loc * W_STRIDE + wc16 * 16u);

  const uint e0 = lane, e1 = lane + 32u;
  const uint tk0 = m_base + (e0 >> 3u), col0 = h_sg + (e0 & 7u);
  const uint tk1 = m_base + (e1 >> 3u), col1 = h_sg + (e1 & 7u);
#if OXIL_HC_L16
  const uint tk2 = tk0 + 8u, tk3 = tk1 + 8u;
#endif
#if !OXIL_Q4_BF16_MMA
  const float u0_s = (tk0 < p.L) ? a_unscale[tk0] : 0.0f;
  const float u1_s = (tk1 < p.L) ? a_unscale[tk1] : 0.0f;
#if OXIL_HC_L16
  const float u2_s = (tk2 < p.L) ? a_unscale[tk2] : 0.0f;
  const float u3_s = (tk3 < p.L) ? a_unscale[tk3] : 0.0f;
#endif
#endif
  float mix0 = 0.0f, mix1 = 0.0f;
#if OXIL_HC_L16
  float mix2 = 0.0f, mix3 = 0.0f;
#endif

  for (uint s = 0u; s < HC; ++s) {
    const size_t row = size_t(s) * size_t(p.H) + size_t(h_sg + wr_loc);
    const device uint8_t* wp = up_w + row * rb;
    const device ushort* sp_p = up_s + row * ng;
    const device ushort* bp_p = up_b + row * ng;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#if OXIL_HC_L16
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif
    for (uint ch = 0u; ch < 4u; ++ch) {
      const uint k_base = ch * 64u;
      const uint k0 = k_base + wc16 * 16u;
      const uint gg = k0 / uint(OXIL_HC_GU);
      q4_dequant16_sram<OXIL_HC_BU>(
          wp + size_t(k0) * size_t(OXIL_HC_BU) / 8u, w16_ld(sp_p[gg], uf16), w16_ld(bp_p[gg], uf16), wd);
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        OxilQ4Sgm xm, wm;
        simdgroup_load(xm, a_mma + size_t(m_base) * size_t(R) + size_t(k_base + uint(c) * 8u), size_t(R));
        simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, xm, wm, acc);
#if OXIL_HC_L16
        OxilQ4Sgm xm1;
        simdgroup_load(xm1, a_mma + size_t(m_base + 8u) * size_t(R) + size_t(k_base + uint(c) * 8u), size_t(R));
        simdgroup_multiply_accumulate(acc1, xm1, wm, acc1);
#endif
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc, my_os, 8u);
#if OXIL_HC_L16
    simdgroup_store(acc1, my_os + 64u, 8u);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define OXIL_HC_MIX_ELEM(TK, COL, RAW_V, US, DST)                                              \
  if ((TK) < p.L && (COL) < p.H) {                                                             \
    const float u = act_ld(act_st((RAW_V) * (US)));                                            \
    const float gate = act_ld(act_st(oxil_sigmoid(u)));                                        \
    const size_t xni = size_t(TK) * size_t(HC * p.H) + size_t(s) * size_t(p.H) + size_t(COL); \
    (DST) += act_ld(act_st(gate * act_ld(hc_normed[xni])));                                    \
  }
#if !OXIL_Q4_BF16_MMA
    OXIL_HC_MIX_ELEM(tk0, col0, my_os[e0], u0_s, mix0)
    OXIL_HC_MIX_ELEM(tk1, col1, my_os[e1], u1_s, mix1)
#if OXIL_HC_L16
    OXIL_HC_MIX_ELEM(tk2, col0, my_os[64u + e0], u2_s, mix2)
    OXIL_HC_MIX_ELEM(tk3, col1, my_os[64u + e1], u3_s, mix3)
#endif
#else
    OXIL_HC_MIX_ELEM(tk0, col0, my_os[e0], 1.0f, mix0)
    OXIL_HC_MIX_ELEM(tk1, col1, my_os[e1], 1.0f, mix1)
#if OXIL_HC_L16
    OXIL_HC_MIX_ELEM(tk2, col0, my_os[64u + e0], 1.0f, mix2)
    OXIL_HC_MIX_ELEM(tk3, col1, my_os[64u + e1], 1.0f, mix3)
#endif
#endif
#undef OXIL_HC_MIX_ELEM
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  constexpr uint N_IT = OXIL_HC_L16 ? 4u : 2u;
  for (uint it = 0u; it < N_IT; ++it) {
#if OXIL_HC_L16
    const uint tk = (it == 0u) ? tk0 : ((it == 1u) ? tk1 : ((it == 2u) ? tk2 : tk3));
    const uint col = ((it & 1u) == 0u) ? col0 : col1;
    const float mv_f = (it == 0u) ? mix0 : ((it == 1u) ? mix1 : ((it == 2u) ? mix2 : mix3));
#else
    const uint tk = (it == 0u) ? tk0 : tk1;
    const uint col = (it == 0u) ? col0 : col1;
    const float mv_f = (it == 0u) ? mix0 : mix1;
#endif
    if (tk < p.L && col < p.H) {
      const OxilActT mv = act_st(mv_f * 0.25f);
      mixed_out[size_t(tk) * size_t(p.H) + size_t(col)] = mv;
      if (p.tap_slot >= 0) {
        OxilActT tv = mv;
        if (p.tap_mode == 1u) {
          const size_t hb = size_t(tk) * size_t(HC * p.H) + size_t(col);
          float hs = act_ld(hyper[hb]) + act_ld(hyper[hb + size_t(p.H)])
                   + act_ld(hyper[hb + size_t(2u * p.H)]) + act_ld(hyper[hb + size_t(3u * p.H)]);
          tv = act_st(hs * 0.25f);
        }
        taps_out[(size_t(tk) * size_t(p.total_taps) + size_t(p.tap_slot)) * size_t(p.H) + size_t(col)] = tv;
      }
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
