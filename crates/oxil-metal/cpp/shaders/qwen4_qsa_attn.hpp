#pragma once

#include "qwen4_qsa_prep.hpp"

#include <string>

namespace oxil::metal {

// Clean-room direct Metal GQA=8 QSA attention kernels:
//  - `oxil_q4_qsa_attn_tq4_p1`: Hadamard TQ4 GQA=8 with 1-cycle constant centroid LUT (zero SRAM
//    bank conflicts!), 1-block parallel 256-thread staging, 4-token block online-softmax, and fused gate.
//  - `oxil_q4_qsa_attn_dense_gqa8_p1`: Shared-KV GQA=8 BF16/F16 attention with 4-tok block softmax
//    and fused output gating.
//  - `oxil_q4_qsa_attn_dense_p1`: Generic BF16/F16 KV GQA attention fallback (any GQA, D<=256).
//  - `oxil_q4_qsa_attn_p2`: Split-K FlashAttention merge + optional inverse FWHT-64 + fused gate.
inline std::string build_qwen4_qsa_attn_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += build_qwen4_tq4_helpers();
  src += R"(
struct Q4QsaAttnParams {
  uint L;
  uint NQ;
  uint NKV;
  uint D;
  uint kv_cap;
  int past_len;
  int trunk_len;
  int fork_idx;
  int compress;
  int k_sel;
  int has_sparse;
  int splits;
  float scale;
  uint is_tq4;
  uint fused_w;
  uint pad1;
};

// Pass 1 (or single-pass when splits == 1): Hadamard-domain Block-H64 TQ4 GQA=8 attention (D=256, C=4).
// 1.1 KB SRAM (1-block `kc`/`vc` staged in parallel by all 256 threads + 1-cycle constant LUT),
// 4-token block online-softmax, and fused sigmoid output gating when `fused_w > 0`.
// Grid: {1, NKV, L * splits}, TG: {256, 1, 1}.
kernel void oxil_q4_qsa_attn_tq4_p1(
    const device OxilActT* q [[buffer(0)]],
    const device uint8_t* k_codes [[buffer(1)]],
    const device half* k_scales [[buffer(2)]],
    const device uint8_t* v_codes [[buffer(3)]],
    const device half* v_scales [[buffer(4)]],
    const device int* top_blocks [[buffer(5)]],
    device OxilActT* out_direct [[buffer(6)]],
    device float* part_o [[buffer(7)]],
    device float* part_m [[buffer(8)]],
    device float* part_l [[buffer(9)]],
    constant Q4QsaAttnParams& p [[buffer(10)]],
    const device OxilActT* fused [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int D_FIX = 256;
  constexpr int NB = 4;
  constexpr int C_TOK = 128;
  constexpr int COMPRESS = 4;
  constexpr uint U32_PER_BLK = uint(COMPRESS * C_TOK) / 4u;  // 128
  constexpr uint U32_PER_TOK = uint(C_TOK) / 4u;             // 32

  const uint kv_h = tgp.y;
  const uint q_sp = tgp.z;
  const uint q_idx = q_sp / uint(p.splits);
  const uint sp = q_sp % uint(p.splits);
  const uint tid = sg * 32u + lane;
  const uint q_h = kv_h * 8u + sg;
  const bool has_fork = (p.trunk_len < int(p.L));
  const bool is_alt_q = has_fork && (int(q_idx) >= p.trunk_len);

  alignas(16) threadgroup uint8_t kc[COMPRESS * C_TOK];
  alignas(16) threadgroup uint8_t vc[COMPRESS * C_TOK];
  threadgroup half ks[COMPRESS * NB];
  threadgroup half vs[COMPRESS * NB];

  const device OxilActT* qp = q + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(D_FIX);
  float qa[NB], qb[NB], acca[NB], accb[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const uint g0 = uint(b) * 64u + lane * 2u;
    qa[b] = act_ld(qp[g0]) * q4_tq4_sign(g0);
    qb[b] = act_ld(qp[g0 + 1u]) * q4_tq4_sign(g0 + 1u);
    q4_fwht64(qa[b], qb[b], lane);
    acca[b] = 0.0f;
    accb[b] = 0.0f;
  }
  float m = -1e30f;
  float l = 0.0f;

  const device uint8_t* kc_head = k_codes + size_t(kv_h) * size_t(p.kv_cap) * size_t(C_TOK);
  const device half* ks_head = k_scales + size_t(kv_h) * size_t(p.kv_cap) * size_t(NB);
  const device uint8_t* vc_head = v_codes + size_t(kv_h) * size_t(p.kv_cap) * size_t(C_TOK);
  const device half* vs_head = v_scales + size_t(kv_h) * size_t(p.kv_cap) * size_t(NB);
  const size_t blk_base = size_t(q_idx) * size_t(p.k_sel);

  const int q_end = p.past_len + int(q_idx) + 1;
  const int complete_blks = (p.has_sparse != 0 && has_fork) ? (p.past_len / COMPRESS) : (q_end / COMPRESS);
  const int n_iter = (p.has_sparse != 0) ? p.k_sel : complete_blks;
  const int b_start = (int(sp) * n_iter) / p.splits;
  const int b_end = ((int(sp) + 1) * n_iter) / p.splits;

  for (int bi = b_start; bi < b_end; ++bi) {
    const int blk = (p.has_sparse != 0) ? top_blocks[blk_base + size_t(bi)] : bi;
    if (blk < 0 || blk >= complete_blks) continue;
    const int base_pos = blk * COMPRESS;
    if (is_alt_q) {
      const int fl = p.past_len + p.fork_idx;
      const int tl = p.past_len + p.trunk_len;
      if (base_pos > fl && base_pos + 3 < tl) continue;
    }

    if (tid < U32_PER_BLK) {
      reinterpret_cast<threadgroup uint32_t*>(kc)[tid] =
          reinterpret_cast<const device uint32_t*>(kc_head)[size_t(blk) * size_t(U32_PER_BLK) + size_t(tid)];
    } else {
      const uint u = tid - U32_PER_BLK;
      reinterpret_cast<threadgroup uint32_t*>(vc)[u] =
          reinterpret_cast<const device uint32_t*>(vc_head)[size_t(blk) * size_t(U32_PER_BLK) + size_t(u)];
    }
    if (tid < uint(COMPRESS * NB)) {
      const size_t idx_s = size_t(blk) * 16u + size_t(tid);
      ks[tid] = ks_head[idx_s];
      vs[tid] = vs_head[idx_s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < COMPRESS; ++t) {
      const int tpos = base_pos + t;
      if (is_alt_q && tpos > p.past_len + p.fork_idx && tpos < p.past_len + p.trunk_len) continue;
      float dot = 0.0f;
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
        const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
        dot = fma(fma(qa[b], kQ4Tq4Centroids[bk & 0x0Fu], qb[b] * kQ4Tq4Centroids[bk >> 4]), sk, dot);
      }
      dot = simd_sum(dot) * p.scale;
      const float new_m = metal::max(m, dot);
      const float alpha = (l == 0.0f) ? 0.0f : metal::fast::exp(m - new_m);
      const float pv = metal::fast::exp(dot - new_m);
      l = l * alpha + pv;
      m = new_m;
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const uint8_t bv = vc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
        const float ps = pv * float(vs[size_t(t) * size_t(NB) + size_t(b)]);
        acca[b] = fma(acca[b], alpha, ps * kQ4Tq4Centroids[bv & 0x0Fu]);
        accb[b] = fma(accb[b], alpha, ps * kQ4Tq4Centroids[bv >> 4]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(sp) == p.splits - 1) {
    const int tail_start = complete_blks * COMPRESS;
    const int tail_len = q_end - tail_start;
    for (int t_off = 0; t_off < tail_len; t_off += COMPRESS) {
      const int chunk = metal::min(COMPRESS, tail_len - t_off);
      const int c_start = tail_start + t_off;
      const uint tail_u32 = uint(chunk) * U32_PER_TOK;
      if (tid < tail_u32) {
        reinterpret_cast<threadgroup uint32_t*>(kc)[tid] =
            reinterpret_cast<const device uint32_t*>(kc_head)[size_t(c_start) * size_t(U32_PER_TOK) + size_t(tid)];
      } else if (tid >= U32_PER_BLK && (tid - U32_PER_BLK) < tail_u32) {
        const uint u = tid - U32_PER_BLK;
        reinterpret_cast<threadgroup uint32_t*>(vc)[u] =
            reinterpret_cast<const device uint32_t*>(vc_head)[size_t(c_start) * size_t(U32_PER_TOK) + size_t(u)];
      }
      if (tid < uint(chunk * NB)) {
        const size_t idx_s = size_t(c_start) * size_t(NB) + size_t(tid);
        ks[tid] = ks_head[idx_s];
        vs[tid] = vs_head[idx_s];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int t = 0; t < chunk; ++t) {
        const int tpos = c_start + t;
        if (is_alt_q && tpos > p.past_len + p.fork_idx && tpos < p.past_len + p.trunk_len) continue;
        float dot = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          const uint8_t bk = kc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float sk = float(ks[size_t(t) * size_t(NB) + size_t(b)]);
          dot = fma(fma(qa[b], kQ4Tq4Centroids[bk & 0x0Fu], qb[b] * kQ4Tq4Centroids[bk >> 4]), sk, dot);
        }
        dot = simd_sum(dot) * p.scale;
        const float new_m = metal::max(m, dot);
        const float alpha = (l == 0.0f) ? 0.0f : metal::fast::exp(m - new_m);
        const float pv = metal::fast::exp(dot - new_m);
        l = l * alpha + pv;
        m = new_m;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          const uint8_t bv = vc[size_t(t) * size_t(C_TOK) + size_t(b) * 32u + size_t(lane)];
          const float ps = pv * float(vs[size_t(t) * size_t(NB) + size_t(b)]);
          acca[b] = fma(acca[b], alpha, ps * kQ4Tq4Centroids[bv & 0x0Fu]);
          accb[b] = fma(accb[b], alpha, ps * kQ4Tq4Centroids[bv >> 4]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (p.splits == 1) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device OxilActT* op = (p.fused_w > 0u)
        ? (out_direct + (size_t(q_idx) * size_t(p.NQ) + size_t(q_h)) * size_t(D_FIX))
        : (out_direct + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(D_FIX));
    const device OxilActT* gp_base = (p.fused_w > 0u)
        ? (fused + size_t(q_idx) * size_t(p.fused_w) + size_t(q_h) * size_t(2u * D_FIX) + size_t(D_FIX))
        : nullptr;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      float a = acca[b] * inv_l, bb = accb[b] * inv_l;
      q4_fwht64(a, bb, lane);
      const uint g0 = uint(b) * 64u + lane * 2u;
      const float r0 = act_ld(act_st(a * q4_tq4_sign(g0)));
      const float r1 = act_ld(act_st(bb * q4_tq4_sign(g0 + 1u)));
      if (p.fused_w > 0u) {
        const float s0 = act_ld(act_st(oxil_sigmoid(act_ld(gp_base[g0]))));
        const float s1 = act_ld(act_st(oxil_sigmoid(act_ld(gp_base[g0 + 1u]))));
        op[g0] = act_st(r0 * s0);
        op[g0 + 1u] = act_st(r1 * s1);
      } else {
        op[g0] = act_st(r0);
        op[g0 + 1u] = act_st(r1);
      }
    }
  } else {
    const size_t slot = (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(p.splits) + size_t(sp);
    device float* po = part_o + slot * size_t(D_FIX);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const uint g0 = uint(b) * 64u + lane * 2u;
      po[g0] = acca[b];
      po[g0 + 1u] = accb[b];
    }
    if (lane == 0u) { part_m[slot] = m; part_l[slot] = l; }
  }
}

// Pass 1 (or single-pass when splits == 1): Shared-KV GQA=8 BF16/F16 attention (D=256, C=4).
// 8 query heads share 1 cooperative KV load (8x less L2 traffic!) + 4-tok block online-softmax + fused gate.
// Grid: {1, NKV, L * splits}, TG: {256, 1, 1}.
kernel void oxil_q4_qsa_attn_dense_gqa8_p1(
    const device OxilActT* q [[buffer(0)]],
    const device OxilActT* k_buf [[buffer(1)]],
    const device OxilActT* v_buf [[buffer(2)]],
    const device int* top_blocks [[buffer(3)]],
    device OxilActT* out_direct [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    device float* part_m [[buffer(6)]],
    device float* part_l [[buffer(7)]],
    constant Q4QsaAttnParams& p [[buffer(8)]],
    const device OxilActT* fused [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int D_FIX = 256;
  constexpr int COMPRESS = 4;
  constexpr uint U32_PER_BLK = uint(COMPRESS * D_FIX) / 2u;  // 512 u32 (2048 B)
  constexpr uint U32_PER_TOK = uint(D_FIX) / 2u;             // 128 u32 (512 B)

  const uint kv_h = tgp.y;
  const uint q_sp = tgp.z;
  const uint q_idx = q_sp / uint(p.splits);
  const uint sp = q_sp % uint(p.splits);
  const uint tid = sg * 32u + lane;
  const uint q_h = kv_h * 8u + sg;
  const bool has_fork = (p.trunk_len < int(p.L));
  const bool is_alt_q = has_fork && (int(q_idx) >= p.trunk_len);

  alignas(16) threadgroup OxilActT ks[COMPRESS * D_FIX];
  alignas(16) threadgroup OxilActT vs[COMPRESS * D_FIX];

  const device OxilActT* qp = q + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(D_FIX);
  float qv[8], acc[8];
#pragma unroll
  for (uint c = 0u; c < 8u; ++c) {
    qv[c] = act_ld(qp[c * 32u + lane]);
    acc[c] = 0.0f;
  }
  float m = -1e30f;
  float l = 0.0f;

  const device OxilActT* kh = k_buf + size_t(kv_h) * size_t(p.kv_cap) * size_t(D_FIX);
  const device OxilActT* vh = v_buf + size_t(kv_h) * size_t(p.kv_cap) * size_t(D_FIX);
  const int q_end = p.past_len + int(q_idx) + 1;
  const int complete_blks = (p.has_sparse != 0 && has_fork) ? (p.past_len / COMPRESS) : (q_end / COMPRESS);
  const int n_iter = (p.has_sparse != 0) ? p.k_sel : complete_blks;
  const int b_start = (int(sp) * n_iter) / p.splits;
  const int b_end = ((int(sp) + 1) * n_iter) / p.splits;
  const size_t blk_base = size_t(q_idx) * size_t(p.k_sel);

  for (int bi = b_start; bi < b_end; ++bi) {
    const int blk = (p.has_sparse != 0) ? top_blocks[blk_base + size_t(bi)] : bi;
    if (blk < 0 || blk >= complete_blks) continue;
    const int base_pos = blk * COMPRESS;
    bool v0 = true, v1 = true, v2 = true, v3 = true;
    if (is_alt_q) {
      const int fl = p.past_len + p.fork_idx;
      const int tl = p.past_len + p.trunk_len;
      v0 = !(base_pos + 0 > fl && base_pos + 0 < tl);
      v1 = !(base_pos + 1 > fl && base_pos + 1 < tl);
      v2 = !(base_pos + 2 > fl && base_pos + 2 < tl);
      v3 = !(base_pos + 3 > fl && base_pos + 3 < tl);
      if (!v0 && !v1 && !v2 && !v3) continue;
    }

    for (uint u = tid; u < U32_PER_BLK; u += 256u) {
      const size_t idx_u32 = size_t(blk) * size_t(U32_PER_BLK) + size_t(u);
      reinterpret_cast<threadgroup uint32_t*>(ks)[u] = reinterpret_cast<const device uint32_t*>(kh)[idx_u32];
      reinterpret_cast<threadgroup uint32_t*>(vs)[u] = reinterpret_cast<const device uint32_t*>(vh)[idx_u32];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
      const uint col = c * 32u + lane;
      d0 = fma(qv[c], act_ld(ks[0u * uint(D_FIX) + col]), d0);
      d1 = fma(qv[c], act_ld(ks[1u * uint(D_FIX) + col]), d1);
      d2 = fma(qv[c], act_ld(ks[2u * uint(D_FIX) + col]), d2);
      d3 = fma(qv[c], act_ld(ks[3u * uint(D_FIX) + col]), d3);
    }
    d0 = v0 ? (simd_sum(d0) * p.scale) : -1e30f;
    d1 = v1 ? (simd_sum(d1) * p.scale) : -1e30f;
    d2 = v2 ? (simd_sum(d2) * p.scale) : -1e30f;
    d3 = v3 ? (simd_sum(d3) * p.scale) : -1e30f;

    const float m4 = metal::max(metal::max(d0, d1), metal::max(d2, d3));
    const float new_m = metal::max(m, m4);
    const float alpha = (l == 0.0f) ? 0.0f : metal::fast::exp(m - new_m);
    const float p0 = v0 ? metal::fast::exp(d0 - new_m) : 0.0f;
    const float p1 = v1 ? metal::fast::exp(d1 - new_m) : 0.0f;
    const float p2 = v2 ? metal::fast::exp(d2 - new_m) : 0.0f;
    const float p3 = v3 ? metal::fast::exp(d3 - new_m) : 0.0f;
    l = l * alpha + (p0 + p1 + p2 + p3);
    m = new_m;

#pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
      const uint col = c * 32u + lane;
      float vv = p0 * act_ld(vs[0u * uint(D_FIX) + col]);
      vv = fma(p1, act_ld(vs[1u * uint(D_FIX) + col]), vv);
      vv = fma(p2, act_ld(vs[2u * uint(D_FIX) + col]), vv);
      vv = fma(p3, act_ld(vs[3u * uint(D_FIX) + col]), vv);
      acc[c] = fma(acc[c], alpha, vv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(sp) == p.splits - 1) {
    const int tail_start = complete_blks * COMPRESS;
    const int tail_len = q_end - tail_start;
    for (int t_off = 0; t_off < tail_len; t_off += COMPRESS) {
      const int chunk = metal::min(COMPRESS, tail_len - t_off);
      const int c_start = tail_start + t_off;
      const uint tail_u32 = uint(chunk) * U32_PER_TOK;
      for (uint u = tid; u < tail_u32; u += 256u) {
        const size_t pos_u32 = size_t(c_start) * size_t(U32_PER_TOK) + size_t(u);
        reinterpret_cast<threadgroup uint32_t*>(ks)[u] = reinterpret_cast<const device uint32_t*>(kh)[pos_u32];
        reinterpret_cast<threadgroup uint32_t*>(vs)[u] = reinterpret_cast<const device uint32_t*>(vh)[pos_u32];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int t = 0; t < chunk; ++t) {
        const int tpos = c_start + t;
        if (is_alt_q && tpos > p.past_len + p.fork_idx && tpos < p.past_len + p.trunk_len) continue;
        float dot = 0.0f;
#pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
          dot = fma(qv[c], act_ld(ks[size_t(t) * size_t(D_FIX) + c * 32u + lane]), dot);
        }
        dot = simd_sum(dot) * p.scale;
        const float new_m = metal::max(m, dot);
        const float alpha = (l == 0.0f) ? 0.0f : metal::fast::exp(m - new_m);
        const float pv = metal::fast::exp(dot - new_m);
        l = l * alpha + pv;
        m = new_m;
#pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
          acc[c] = fma(acc[c], alpha, pv * act_ld(vs[size_t(t) * size_t(D_FIX) + c * 32u + lane]));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (p.splits == 1) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device OxilActT* op = (p.fused_w > 0u)
        ? (out_direct + (size_t(q_idx) * size_t(p.NQ) + size_t(q_h)) * size_t(D_FIX))
        : (out_direct + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(D_FIX));
    const device OxilActT* gp_base = (p.fused_w > 0u)
        ? (fused + size_t(q_idx) * size_t(p.fused_w) + size_t(q_h) * size_t(2u * D_FIX) + size_t(D_FIX))
        : nullptr;
#pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
      const uint d = c * 32u + lane;
      const float r = act_ld(act_st(acc[c] * inv_l));
      if (p.fused_w > 0u) {
        const float sig = act_ld(act_st(oxil_sigmoid(act_ld(gp_base[d]))));
        op[d] = act_st(r * sig);
      } else {
        op[d] = act_st(r);
      }
    }
  } else {
    const size_t slot = (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(p.splits) + size_t(sp);
    device float* po = part_o + slot * size_t(D_FIX);
#pragma unroll
    for (uint c = 0u; c < 8u; ++c) po[c * 32u + lane] = acc[c];
    if (lane == 0u) { part_m[slot] = m; part_l[slot] = l; }
  }
}

// Pass 1 (or single-pass when splits == 1): Generic BF16/F16 KV GQA attention (any GQA, D<=256).
// Grid: {1, NQ, L * splits}, TG: {32, 1, 1}.
kernel void oxil_q4_qsa_attn_dense_p1(
    const device OxilActT* q [[buffer(0)]],
    const device OxilActT* k_buf [[buffer(1)]],
    const device OxilActT* v_buf [[buffer(2)]],
    const device int* top_blocks [[buffer(3)]],
    device OxilActT* out_direct [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    device float* part_m [[buffer(6)]],
    device float* part_l [[buffer(7)]],
    constant Q4QsaAttnParams& p [[buffer(8)]],
    const device OxilActT* fused [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint q_h = tgp.y;
  const uint q_sp = tgp.z;
  const uint q_idx = q_sp / uint(p.splits);
  const uint sp = q_sp % uint(p.splits);
  const uint gqa = p.NQ / p.NKV;
  const uint kv_h = q_h / gqa;
  const uint nc = p.D / 32u;
  const bool has_fork = (p.trunk_len < int(p.L));
  const bool is_alt_q = has_fork && (int(q_idx) >= p.trunk_len);

  const device OxilActT* qp = q + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(p.D);
  float qv[8], acc[8];
  for (uint c = 0u; c < nc; ++c) { qv[c] = act_ld(qp[c * 32u + lane]); acc[c] = 0.0f; }
  float m = -1e30f, l = 0.0f;

  const device OxilActT* kh = k_buf + size_t(kv_h) * size_t(p.kv_cap) * size_t(p.D);
  const device OxilActT* vh = v_buf + size_t(kv_h) * size_t(p.kv_cap) * size_t(p.D);
  const int q_end = p.past_len + int(q_idx) + 1;
  const int complete_blks = (p.has_sparse != 0 && has_fork) ? (p.past_len / p.compress) : (q_end / p.compress);
  const int n_iter = (p.has_sparse != 0) ? p.k_sel : complete_blks;
  const int b_start = (int(sp) * n_iter) / p.splits;
  const int b_end = ((int(sp) + 1) * n_iter) / p.splits;
  const size_t blk_base = size_t(q_idx) * size_t(p.k_sel);

#define OXIL_STEP_DENSE_TOK(TPOS) \
  do { \
    const int _ox_tpos = (TPOS); \
    if (!(is_alt_q && _ox_tpos > p.past_len + p.fork_idx && _ox_tpos < p.past_len + p.trunk_len)) { \
      const device OxilActT* kp = kh + size_t(_ox_tpos) * size_t(p.D); \
      const device OxilActT* vp = vh + size_t(_ox_tpos) * size_t(p.D); \
      float dot = 0.0f; \
      for (uint c = 0u; c < nc; ++c) dot = fma(qv[c], act_ld(kp[c * 32u + lane]), dot); \
      dot = simd_sum(dot) * p.scale; \
      const float new_m = metal::max(m, dot); \
      const float alpha = (l == 0.0f) ? 0.0f : metal::fast::exp(m - new_m); \
      const float pv = metal::fast::exp(dot - new_m); \
      l = l * alpha + pv; \
      m = new_m; \
      for (uint c = 0u; c < nc; ++c) acc[c] = fma(acc[c], alpha, pv * act_ld(vp[c * 32u + lane])); \
    } \
  } while (false)

  for (int bi = b_start; bi < b_end; ++bi) {
    const int blk = (p.has_sparse != 0) ? top_blocks[blk_base + size_t(bi)] : bi;
    if (blk < 0 || blk >= complete_blks) continue;
    for (int t = 0; t < p.compress; ++t) OXIL_STEP_DENSE_TOK(blk * p.compress + t);
  }
  if (int(sp) == p.splits - 1) {
    for (int tpos = complete_blks * p.compress; tpos < q_end; ++tpos) OXIL_STEP_DENSE_TOK(tpos);
  }
#undef OXIL_STEP_DENSE_TOK

  if (p.splits == 1) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device OxilActT* op = (p.fused_w > 0u)
        ? (out_direct + (size_t(q_idx) * size_t(p.NQ) + size_t(q_h)) * size_t(p.D))
        : (out_direct + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(p.D));
    const device OxilActT* gp_base = (p.fused_w > 0u)
        ? (fused + size_t(q_idx) * size_t(p.fused_w) + size_t(q_h) * size_t(2u * p.D) + size_t(p.D))
        : nullptr;
    for (uint c = 0u; c < nc; ++c) {
      const uint d = c * 32u + lane;
      const float r = act_ld(act_st(acc[c] * inv_l));
      if (p.fused_w > 0u) {
        const float sig = act_ld(act_st(oxil_sigmoid(act_ld(gp_base[d]))));
        op[d] = act_st(r * sig);
      } else {
        op[d] = act_st(r);
      }
    }
  } else {
    const size_t slot = (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(p.splits) + size_t(sp);
    device float* po = part_o + slot * size_t(p.D);
    for (uint c = 0u; c < nc; ++c) po[c * 32u + lane] = acc[c];
    if (lane == 0u) { part_m[slot] = m; part_l[slot] = l; }
  }
}

// Pass 2 merge for both TQ4 (`is_tq4 == 1`: inverse FWHT-64 + signs) and BF16/F16 (`is_tq4 == 0`),
// plus fused sigmoid output gating into `[L, NQ, D]` when `p.fused_w > 0`.
// Grid: {1, NQ, L}, TG: {32, 1, 1}.
kernel void oxil_q4_qsa_attn_p2(
    const device float* part_o [[buffer(0)]],
    const device float* part_m [[buffer(1)]],
    const device float* part_l [[buffer(2)]],
    device OxilActT* out [[buffer(3)]],
    constant Q4QsaAttnParams& p [[buffer(4)]],
    const device OxilActT* fused [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint q_h = tgp.y;
  const uint q_idx = tgp.z;
  const size_t base = (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(p.splits);
  float g_max = -1e30f;
  for (int sp = 0; sp < p.splits; ++sp) {
    if (part_l[base + size_t(sp)] > 0.0f) g_max = metal::max(g_max, part_m[base + size_t(sp)]);
  }
  float g_l = 0.0f;
  float go[8];
  const uint nc = p.D / 32u;
  for (uint c = 0u; c < nc; ++c) go[c] = 0.0f;

  for (int sp = 0; sp < p.splits; ++sp) {
    const float lv = part_l[base + size_t(sp)];
    if (lv <= 0.0f) continue;
    const float w = metal::exp(part_m[base + size_t(sp)] - g_max);
    g_l += w * lv;
    const device float* po = part_o + (base + size_t(sp)) * size_t(p.D);
    if (p.is_tq4 != 0u) {
      const uint nb = p.D / 64u;
      for (uint b = 0u; b < nb; ++b) {
        const uint g0 = b * 64u + lane * 2u;
        go[b * 2u] += w * po[g0];
        go[b * 2u + 1u] += w * po[g0 + 1u];
      }
    } else {
      for (uint c = 0u; c < nc; ++c) go[c] += w * po[c * 32u + lane];
    }
  }
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  device OxilActT* op = (p.fused_w > 0u)
      ? (out + (size_t(q_idx) * size_t(p.NQ) + size_t(q_h)) * size_t(p.D))
      : (out + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(p.D));
  const device OxilActT* gp_base = (p.fused_w > 0u)
      ? (fused + size_t(q_idx) * size_t(p.fused_w) + size_t(q_h) * size_t(2u * p.D) + size_t(p.D))
      : nullptr;
  if (p.is_tq4 != 0u) {
    const uint nb = p.D / 64u;
    for (uint b = 0u; b < nb; ++b) {
      float a = go[b * 2u] * inv_l, bb = go[b * 2u + 1u] * inv_l;
      q4_fwht64(a, bb, lane);
      const uint g0 = b * 64u + lane * 2u;
      const float r0 = act_ld(act_st(a * q4_tq4_sign(g0)));
      const float r1 = act_ld(act_st(bb * q4_tq4_sign(g0 + 1u)));
      if (p.fused_w > 0u) {
        const float s0 = act_ld(act_st(oxil_sigmoid(act_ld(gp_base[g0]))));
        const float s1 = act_ld(act_st(oxil_sigmoid(act_ld(gp_base[g0 + 1u]))));
        op[g0] = act_st(r0 * s0);
        op[g0 + 1u] = act_st(r1 * s1);
      } else {
        op[g0] = act_st(r0);
        op[g0 + 1u] = act_st(r1);
      }
    }
  } else {
    for (uint c = 0u; c < nc; ++c) {
      const uint d = c * 32u + lane;
      const float r = act_ld(act_st(go[c] * inv_l));
      if (p.fused_w > 0u) {
        const float sig = act_ld(act_st(oxil_sigmoid(act_ld(gp_base[d]))));
        op[d] = act_st(r * sig);
      } else {
        op[d] = act_st(r);
      }
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
