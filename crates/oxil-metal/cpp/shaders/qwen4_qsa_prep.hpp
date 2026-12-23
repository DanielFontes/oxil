#pragma once

#include "qwen4_hc_ple.hpp"

#include <string>

namespace oxil::metal {

// Shared Block-H64 TurboQuant 4-bit KV constants & FWHT-64 helpers (arXiv:2504.19874).
inline std::string build_qwen4_tq4_helpers() {
  return R"(
constant float kQ4Tq4Centroids[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

inline uint8_t q4_tq4_quantize(float w) {
  const float a = metal::abs(w);
  const uint mag = uint(a >= 0.2582217f) + uint(a >= 0.5224037f) + uint(a >= 0.7995498f)
                 + uint(a >= 1.0992858f) + uint(a >= 1.4371388f) + uint(a >= 1.8435318f)
                 + uint(a >= 2.4008034f);
  return uint8_t((w >= 0.0f) ? (8u + mag) : (7u - mag));
}

inline float q4_tq4_sign(uint idx) {
  uint h = idx * 0x9E3779B9u + 0x7F4A7C15u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}

inline void q4_fwht64(thread float& a, thread float& b, uint lane) {
  const float t0 = a + b;
  const float t1 = a - b;
  a = t0;
  b = t1;
  for (ushort s = 1; s <= 16; s <<= 1) {
    const float oa = simd_shuffle_xor(a, s);
    const float ob = simd_shuffle_xor(b, s);
    const bool hi = (lane & s) != 0u;
    a = hi ? (oa - a) : (a + oa);
    b = hi ? (ob - b) : (b + ob);
  }
  a *= 0.125f;
  b *= 0.125f;
}
)";
}

// Clean-room direct Metal shaders for QSA decode/verify prep, fused TQ4/BF16 KV scatter,
// block pooling, output gating, and alt-branch KV compaction.
inline std::string build_qwen4_qsa_prep_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += build_qwen4_tq4_helpers();
  src += R"(
struct Q4QsaPrepParams {
  uint NQ;
  uint NKV;
  uint D;
  uint N_IDX;
  uint D_IDX;
  uint L;
  uint kv_cap;
  uint past_len;
  int rope_offset;
  uint kv_is_tq4;
  float neg_log2_step;
  float eps;
  uint depth_packed[4];
};

// 1-launch fused QSA split + Q/K/Q_idx zero-centered norm + NeoX RoPE (rot=64) +
// direct KV cache scatter (either raw BF16/F16 OR fused Block-H64 TQ4 pack!).
// Grid: {1, NQ + 2*NKV + N_IDX + 1, L}, TG: {32, 1, 1}.
kernel void oxil_q4_qsa_prep_scatter(
    const device OxilActT* fused [[buffer(0)]],
    const device OxilActT* q_norm [[buffer(1)]],
    const device OxilActT* k_norm [[buffer(2)]],
    const device OxilActT* q_idx_norm [[buffer(3)]],
    device OxilActT* q_out [[buffer(4)]],
    device OxilActT* q_idx_out [[buffer(5)]],
    device OxilActT* k_idx_out [[buffer(6)]],
    device uint8_t* k_cache_main [[buffer(7)]],
    device half* k_cache_scales [[buffer(8)]],
    device uint8_t* v_cache_main [[buffer(9)]],
    device half* v_cache_scales [[buffer(10)]],
    constant Q4QsaPrepParams& p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint tok = tgp.z;
  const size_t fused_w = size_t(2u * p.NQ + 2u * p.NKV) * size_t(p.D)
                       + size_t(p.N_IDX + 1u) * size_t(p.D_IDX);
  const device OxilActT* f_tok = fused + size_t(tok) * fused_w;
  const int tok_depth = int((p.depth_packed[tok >> 2u] >> ((tok & 3u) * 8u)) & 0xFFu);
  const float pos = float(p.rope_offset + tok_depth);
  const float angle = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
  const float cs = metal::precise::cos(angle);
  const float sn = metal::precise::sin(angle);
  const uint n_chunks = p.D / 32u;  // 8 for D=256, 4 for D=128

  threadgroup float tmp_v[256];

  if (tg < p.NQ) {
    const size_t src_off = size_t(tg) * size_t(2u * p.D);
    float v[8];
    float ss = 0.0f;
    for (uint j = 0u; j < n_chunks; ++j) {
      v[j] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      ss = fma(v[j], v[j], ss);
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(p.D) + p.eps);
    for (uint j = 0u; j < n_chunks; ++j) {
      const uint idx = j * 32u + lane;
      v[j] = act_ld(act_st(v[j] * inv * (1.0f + act_ld(q_norm[idx]))));
    }
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[0] * sn + v[1] * cs;
    v[0] = r0; v[1] = r1;
    device OxilActT* dst = q_out + (size_t(tg) * size_t(p.L) + size_t(tok)) * size_t(p.D);
    for (uint j = 0u; j < n_chunks; ++j) dst[j * 32u + lane] = act_st(v[j]);
  } else if (tg < p.NQ + p.NKV) {
    const uint kh = tg - p.NQ;
    const size_t src_off = size_t(p.NQ * 2u * p.D) + size_t(kh) * size_t(p.D);
    float v[8];
    float ss = 0.0f;
    for (uint j = 0u; j < n_chunks; ++j) {
      v[j] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      ss = fma(v[j], v[j], ss);
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(p.D) + p.eps);
    for (uint j = 0u; j < n_chunks; ++j) {
      const uint idx = j * 32u + lane;
      v[j] = act_ld(act_st(v[j] * inv * (1.0f + act_ld(k_norm[idx]))));
    }
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[0] * sn + v[1] * cs;
    v[0] = r0; v[1] = r1;
    const size_t slot = size_t(kh) * size_t(p.kv_cap) + size_t(p.past_len + tok);
    if (p.kv_is_tq4 == 0u) {
      device OxilActT* dst = reinterpret_cast<device OxilActT*>(k_cache_main) + slot * size_t(p.D);
      for (uint j = 0u; j < n_chunks; ++j) dst[j * 32u + lane] = act_st(v[j]);
    } else {
      for (uint j = 0u; j < n_chunks; ++j) tmp_v[j * 32u + lane] = act_ld(act_st(v[j]));
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint nb = p.D / 64u;
      device uint8_t* c_dst = k_cache_main + slot * size_t(p.D / 2u);
      device half* s_dst = k_cache_scales + slot * size_t(nb);
      for (uint b = 0u; b < nb; ++b) {
        const uint g0 = b * 64u + lane * 2u;
        float a = tmp_v[g0], bb = tmp_v[g0 + 1u];
        const float bss = simd_sum(a * a + bb * bb);
        const half sf = half(metal::min(metal::sqrt(bss / 64.0f) + 1e-8f, 65504.0f));
        const float inv_s = 1.0f / metal::max(float(sf), 1e-6f);
        a = a * inv_s * q4_tq4_sign(g0);
        bb = bb * inv_s * q4_tq4_sign(g0 + 1u);
        q4_fwht64(a, bb, lane);
        c_dst[b * 32u + lane] = uint8_t(q4_tq4_quantize(a) | (q4_tq4_quantize(bb) << 4u));
        if (lane == 0u) s_dst[b] = sf;
      }
    }
  } else if (tg < p.NQ + 2u * p.NKV) {
    const uint kh = tg - (p.NQ + p.NKV);
    const size_t src_off = size_t(p.NQ * 2u * p.D + p.NKV * p.D) + size_t(kh) * size_t(p.D);
    const size_t slot = size_t(kh) * size_t(p.kv_cap) + size_t(p.past_len + tok);
    if (p.kv_is_tq4 == 0u) {
      device OxilActT* dst = reinterpret_cast<device OxilActT*>(v_cache_main) + slot * size_t(p.D);
      for (uint j = 0u; j < n_chunks; ++j) dst[j * 32u + lane] = f_tok[src_off + size_t(j * 32u + lane)];
    } else {
      for (uint j = 0u; j < n_chunks; ++j) tmp_v[j * 32u + lane] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint nb = p.D / 64u;
      device uint8_t* c_dst = v_cache_main + slot * size_t(p.D / 2u);
      device half* s_dst = v_cache_scales + slot * size_t(nb);
      for (uint b = 0u; b < nb; ++b) {
        const uint g0 = b * 64u + lane * 2u;
        float a = tmp_v[g0], bb = tmp_v[g0 + 1u];
        const float bss = simd_sum(a * a + bb * bb);
        const half sf = half(metal::min(metal::sqrt(bss / 64.0f) + 1e-8f, 65504.0f));
        const float inv_s = 1.0f / metal::max(float(sf), 1e-6f);
        a = a * inv_s * q4_tq4_sign(g0);
        bb = bb * inv_s * q4_tq4_sign(g0 + 1u);
        q4_fwht64(a, bb, lane);
        c_dst[b * 32u + lane] = uint8_t(q4_tq4_quantize(a) | (q4_tq4_quantize(bb) << 4u));
        if (lane == 0u) s_dst[b] = sf;
      }
    }
  } else if (tg < p.NQ + 2u * p.NKV + p.N_IDX) {
    const uint ih = tg - (p.NQ + 2u * p.NKV);
    const size_t src_off = size_t(p.NQ * 2u * p.D + 2u * p.NKV * p.D) + size_t(ih) * size_t(p.D_IDX);
    const uint ic = p.D_IDX / 32u;
    float v[4];
    float ss = 0.0f;
    for (uint j = 0u; j < ic; ++j) {
      v[j] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      ss = fma(v[j], v[j], ss);
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(p.D_IDX) + p.eps);
    for (uint j = 0u; j < ic; ++j) {
      const uint idx = j * 32u + lane;
      v[j] = act_ld(act_st(v[j] * inv * (1.0f + act_ld(q_idx_norm[idx]))));
    }
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[0] * sn + v[1] * cs;
    v[0] = r0; v[1] = r1;
    device OxilActT* dst = q_idx_out + (size_t(ih) * size_t(p.L) + size_t(tok)) * size_t(p.D_IDX);
    for (uint j = 0u; j < ic; ++j) dst[j * 32u + lane] = act_st(v[j]);
  } else {
    const size_t src_off = size_t(p.NQ * 2u * p.D + 2u * p.NKV * p.D + p.N_IDX * p.D_IDX);
    const uint ic = p.D_IDX / 32u;
    device OxilActT* dst = k_idx_out + size_t(tok) * size_t(p.D_IDX);
    for (uint j = 0u; j < ic; ++j) dst[j * 32u + lane] = f_tok[src_off + size_t(j * 32u + lane)];
  }
}

struct Q4QsaPrepLinearParams {
  uint NQ;
  uint NKV;
  uint D;
  uint N_IDX;
  uint D_IDX;
  uint L;
  uint kv_cap;
  uint past_len;
  int rope_offset;
  uint kv_is_tq4;
  float neg_log2_step;
  float eps;
  uint flags;      // bit0: has_sparse, bit1: capture_qsa, bit2: is_linear
  uint strip_rows; // S_rows for strip-major q_idx_out layout (0 or >= L -> standard [N_IDX, L, D_IDX])
  uint pad0;
  uint pad1;
};

// Linear prefill QSA split + Q/K/Q_idx zero-centered norm + NeoX RoPE (rot=64) + KV scatter
// (BF16/F16 or Block-H64 TQ4) + optional HYPIC capture writes (`cap_pre_rope_k`, `cap_v`, `cap_raw_k_idx`).
// Skips the `N_IDX` Q-idx TGs when `!has_sparse`, and writes `q_idx_out` in `strip_rows`-major layout
// so host-side strip-mining works with ZERO edits to `qwen4_qsa_select.hpp`!
// Grid: {1, NQ + 2*NKV + (has_sparse ? N_IDX : 0) + 1, L}, TG: {32, 1, 1}.
kernel void oxil_q4_qsa_prep_scatter_linear(
    const device OxilActT* fused [[buffer(0)]],
    const device OxilActT* q_norm [[buffer(1)]],
    const device OxilActT* k_norm [[buffer(2)]],
    const device OxilActT* q_idx_norm [[buffer(3)]],
    device OxilActT* q_out [[buffer(4)]],
    device OxilActT* q_idx_out [[buffer(5)]],
    device OxilActT* k_idx_out [[buffer(6)]],
    device uint8_t* k_cache_main [[buffer(7)]],
    device half* k_cache_scales [[buffer(8)]],
    device uint8_t* v_cache_main [[buffer(9)]],
    device half* v_cache_scales [[buffer(10)]],
    constant Q4QsaPrepLinearParams& p [[buffer(11)]],
    device OxilActT* cap_pre_rope_k [[buffer(12)]],
    device OxilActT* cap_v [[buffer(13)]],
    device OxilActT* cap_raw_k_idx [[buffer(14)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint tok = tgp.z;
  if (tok >= p.L) return;
  const bool has_sparse = (p.flags & 1u) != 0u;
  const bool do_cap = (p.flags & 2u) != 0u;
  const bool do_cap_v = (p.flags & 8u) != 0u;
  const size_t fused_w = size_t(2u * p.NQ + 2u * p.NKV) * size_t(p.D)
                       + size_t(p.N_IDX + 1u) * size_t(p.D_IDX);
  const device OxilActT* f_tok = fused + size_t(tok) * fused_w;
  const float pos = float(p.rope_offset + int(tok));
  const float angle = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
  const float cs = metal::precise::cos(angle);
  const float sn = metal::precise::sin(angle);
  const uint n_chunks = p.D / 32u;

  threadgroup float tmp_v[256];

  if (tg < p.NQ) {
    const size_t src_off = size_t(tg) * size_t(2u * p.D);
    float v[8];
    float ss = 0.0f;
    for (uint j = 0u; j < n_chunks; ++j) {
      v[j] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      ss = fma(v[j], v[j], ss);
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(p.D) + p.eps);
    for (uint j = 0u; j < n_chunks; ++j) {
      const uint idx = j * 32u + lane;
      v[j] = act_ld(act_st(v[j] * inv * (1.0f + act_ld(q_norm[idx]))));
    }
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[0] * sn + v[1] * cs;
    v[0] = r0; v[1] = r1;
    device OxilActT* dst = q_out + (size_t(tg) * size_t(p.L) + size_t(tok)) * size_t(p.D);
    for (uint j = 0u; j < n_chunks; ++j) dst[j * 32u + lane] = act_st(v[j]);
  } else if (tg < p.NQ + p.NKV) {
    const uint kh = tg - p.NQ;
    const size_t src_off = size_t(p.NQ * 2u * p.D) + size_t(kh) * size_t(p.D);
    float v[8];
    float ss = 0.0f;
    for (uint j = 0u; j < n_chunks; ++j) {
      v[j] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      ss = fma(v[j], v[j], ss);
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(p.D) + p.eps);
    for (uint j = 0u; j < n_chunks; ++j) {
      const uint idx = j * 32u + lane;
      const OxilActT kn = act_st(v[j] * inv * (1.0f + act_ld(k_norm[idx])));
      if (do_cap) {
        cap_pre_rope_k[(size_t(kh) * size_t(p.L) + size_t(tok)) * size_t(p.D) + size_t(idx)] = kn;
      }
      v[j] = act_ld(kn);
    }
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[0] * sn + v[1] * cs;
    v[0] = r0; v[1] = r1;
    const size_t slot = size_t(kh) * size_t(p.kv_cap) + size_t(p.past_len + tok);
    if (p.kv_is_tq4 == 0u) {
      device OxilActT* dst = reinterpret_cast<device OxilActT*>(k_cache_main) + slot * size_t(p.D);
      for (uint j = 0u; j < n_chunks; ++j) dst[j * 32u + lane] = act_st(v[j]);
    } else {
      for (uint j = 0u; j < n_chunks; ++j) tmp_v[j * 32u + lane] = act_ld(act_st(v[j]));
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint nb = p.D / 64u;
      device uint8_t* c_dst = k_cache_main + slot * size_t(p.D / 2u);
      device half* s_dst = k_cache_scales + slot * size_t(nb);
      for (uint b = 0u; b < nb; ++b) {
        const uint g0 = b * 64u + lane * 2u;
        float a = tmp_v[g0], bb = tmp_v[g0 + 1u];
        const float bss = simd_sum(a * a + bb * bb);
        const half sf = half(metal::min(metal::sqrt(bss / 64.0f) + 1e-8f, 65504.0f));
        const float inv_s = 1.0f / metal::max(float(sf), 1e-6f);
        a = a * inv_s * q4_tq4_sign(g0);
        bb = bb * inv_s * q4_tq4_sign(g0 + 1u);
        q4_fwht64(a, bb, lane);
        c_dst[b * 32u + lane] = uint8_t(q4_tq4_quantize(a) | (q4_tq4_quantize(bb) << 4u));
        if (lane == 0u) s_dst[b] = sf;
      }
    }
  } else if (tg < p.NQ + 2u * p.NKV) {
    const uint kh = tg - (p.NQ + p.NKV);
    const size_t src_off = size_t(p.NQ * 2u * p.D + p.NKV * p.D) + size_t(kh) * size_t(p.D);
    const size_t slot = size_t(kh) * size_t(p.kv_cap) + size_t(p.past_len + tok);
    if (do_cap_v) {
      device OxilActT* cdst = cap_v + (size_t(kh) * size_t(p.L) + size_t(tok)) * size_t(p.D);
      for (uint j = 0u; j < n_chunks; ++j) {
        cdst[j * 32u + lane] = f_tok[src_off + size_t(j * 32u + lane)];
      }
    }
    if (p.kv_is_tq4 == 0u) {
      device OxilActT* dst = reinterpret_cast<device OxilActT*>(v_cache_main) + slot * size_t(p.D);
      for (uint j = 0u; j < n_chunks; ++j) dst[j * 32u + lane] = f_tok[src_off + size_t(j * 32u + lane)];
    } else {
      for (uint j = 0u; j < n_chunks; ++j) tmp_v[j * 32u + lane] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint nb = p.D / 64u;
      device uint8_t* c_dst = v_cache_main + slot * size_t(p.D / 2u);
      device half* s_dst = v_cache_scales + slot * size_t(nb);
      for (uint b = 0u; b < nb; ++b) {
        const uint g0 = b * 64u + lane * 2u;
        float a = tmp_v[g0], bb = tmp_v[g0 + 1u];
        const float bss = simd_sum(a * a + bb * bb);
        const half sf = half(metal::min(metal::sqrt(bss / 64.0f) + 1e-8f, 65504.0f));
        const float inv_s = 1.0f / metal::max(float(sf), 1e-6f);
        a = a * inv_s * q4_tq4_sign(g0);
        bb = bb * inv_s * q4_tq4_sign(g0 + 1u);
        q4_fwht64(a, bb, lane);
        c_dst[b * 32u + lane] = uint8_t(q4_tq4_quantize(a) | (q4_tq4_quantize(bb) << 4u));
        if (lane == 0u) s_dst[b] = sf;
      }
    }
  } else if (has_sparse && tg < p.NQ + 2u * p.NKV + p.N_IDX) {
    const uint ih = tg - (p.NQ + 2u * p.NKV);
    const size_t src_off = size_t(p.NQ * 2u * p.D + 2u * p.NKV * p.D) + size_t(ih) * size_t(p.D_IDX);
    const uint ic = p.D_IDX / 32u;
    float v[4];
    float ss = 0.0f;
    for (uint j = 0u; j < ic; ++j) {
      v[j] = act_ld(f_tok[src_off + size_t(j * 32u + lane)]);
      ss = fma(v[j], v[j], ss);
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(p.D_IDX) + p.eps);
    for (uint j = 0u; j < ic; ++j) {
      const uint idx = j * 32u + lane;
      v[j] = act_ld(act_st(v[j] * inv * (1.0f + act_ld(q_idx_norm[idx]))));
    }
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[0] * sn + v[1] * cs;
    v[0] = r0; v[1] = r1;
    const uint sr = (p.strip_rows > 0u && p.strip_rows < p.L) ? p.strip_rows : p.L;
    const uint strip = tok / sr;
    const uint q0 = strip * sr;
    const uint s_len = metal::min(sr, p.L - q0);
    const uint local_t = tok - q0;
    const size_t row_off = size_t(q0) * size_t(p.N_IDX) + size_t(ih) * size_t(s_len) + size_t(local_t);
    device OxilActT* dst = q_idx_out + row_off * size_t(p.D_IDX);
    for (uint j = 0u; j < ic; ++j) dst[j * 32u + lane] = act_st(v[j]);
  } else {
    const size_t src_off = size_t(p.NQ * 2u * p.D + 2u * p.NKV * p.D + p.N_IDX * p.D_IDX);
    const uint ic = p.D_IDX / 32u;
    device OxilActT* dst = k_idx_out + size_t(tok) * size_t(p.D_IDX);
    device OxilActT* cdst = do_cap ? (cap_raw_k_idx + size_t(tok) * size_t(p.D_IDX)) : nullptr;
    for (uint j = 0u; j < ic; ++j) {
      const OxilActT val = f_tok[src_off + size_t(j * 32u + lane)];
      dst[j * 32u + lane] = val;
      if (do_cap) cdst[j * 32u + lane] = val;
    }
  }
}

// 1-launch fused QSA output gating (`attn * sigmoid(q_gate)`).
// Grid: {1, NQ, L}, TG: {D, 1, 1}.
kernel void oxil_q4_qsa_gate(
    const device OxilActT* attn [[buffer(0)]],
    const device OxilActT* fused [[buffer(1)]],
    device OxilActT* out [[buffer(2)]],
    constant Q4QsaPrepParams& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
  const uint h = tgp.y;
  const uint tok = tgp.z;
  const size_t fused_w = size_t(2u * p.NQ + 2u * p.NKV) * size_t(p.D)
                       + size_t(p.N_IDX + 1u) * size_t(p.D_IDX);
  const float a = act_ld(attn[(size_t(h) * size_t(p.L) + size_t(tok)) * size_t(p.D) + size_t(d)]);
  const float g = act_ld(fused[size_t(tok) * fused_w + size_t(h) * size_t(2u * p.D) + size_t(p.D) + size_t(d)]);
  const float sig = act_ld(act_st(oxil_sigmoid(g)));
  out[(size_t(tok) * size_t(p.NQ) + size_t(h)) * size_t(p.D) + size_t(d)] = act_st(a * sig);
}

struct Q4QsaPoolParams {
  uint tail_len;
  uint add_len;
  uint compress;
  uint prev_blocks;
  int rope_blk_off;
  uint commit_mode;   // 0: verify temp pool, 1: commit pool + update tail in-place
  float neg_log2_step;
  float eps;
  uint commit_idx[16];
};

// Pools newly completed `compress`-token blocks from `[tail | raw_k_idx]` (D_IDX=128) -> `pooled_out`
// at `[prev_blocks .. prev_blocks + n_new)` AND (when commit_mode==1) updates `tail_buf`!
// Grid: {1, 1, 1}, TG: {128, 1, 1} (4 SGs: handles up to 4 newly completed blocks in 1 launch!).
kernel void oxil_q4_qsa_pool_step(
    device OxilActT* tail_buf [[buffer(0)]],
    const device OxilActT* raw_k_idx [[buffer(1)]],
    const device OxilActT* k_ln [[buffer(2)]],
    device OxilActT* pooled_out [[buffer(3)]],
    constant Q4QsaPoolParams& p [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint total = p.tail_len + p.add_len;
  const uint n_new = total / p.compress;
  const uint rem = total - n_new * p.compress;

  // Read `tail_buf[0..tail_len)` into TG SRAM before updating it in-place when commit_mode==1!
  threadgroup float tail_s[4 * 128];
  const uint tid = sg * 32u + lane;
  for (uint t = 0u; t < p.tail_len; ++t) {
    tail_s[t * 128u + tid] = act_ld(tail_buf[size_t(t) * 128u + size_t(tid)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint blk_i = sg; blk_i < n_new; blk_i += 4u) {
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    for (uint j = 0u; j < p.compress; ++j) {
      const uint pos = blk_i * p.compress + j;
      if (pos < p.tail_len) {
        m0 += tail_s[pos * 128u + lane];
        m1 += tail_s[pos * 128u + lane + 32u];
        m2 += tail_s[pos * 128u + lane + 64u];
        m3 += tail_s[pos * 128u + lane + 96u];
      } else {
        const uint k_i = pos - p.tail_len;
        const uint src = (p.commit_mode != 0u) ? p.commit_idx[k_i] : k_i;
        const device OxilActT* rk = raw_k_idx + size_t(src) * 128u;
        m0 += act_ld(rk[lane]);
        m1 += act_ld(rk[lane + 32u]);
        m2 += act_ld(rk[lane + 64u]);
        m3 += act_ld(rk[lane + 96u]);
      }
    }
    const float inv_c = 1.0f / float(p.compress);
    float y0 = act_ld(act_st(m0 * inv_c));
    float y1 = act_ld(act_st(m1 * inv_c));
    float y2 = act_ld(act_st(m2 * inv_c));
    float y3 = act_ld(act_st(m3 * inv_c));
    const float ss = simd_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
    const float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + p.eps);
    y0 = act_ld(act_st(y0 * inv_rms * (1.0f + act_ld(k_ln[lane]))));
    y1 = act_ld(act_st(y1 * inv_rms * (1.0f + act_ld(k_ln[lane + 32u]))));
    y2 = act_ld(act_st(y2 * inv_rms * (1.0f + act_ld(k_ln[lane + 64u]))));
    y3 = act_ld(act_st(y3 * inv_rms * (1.0f + act_ld(k_ln[lane + 96u]))));

    const float pos = float(p.rope_blk_off + int(blk_i)) * float(p.compress);
    const float angle = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
    const float cs = metal::precise::cos(angle);
    const float sn = metal::precise::sin(angle);
    device OxilActT* dst = pooled_out + size_t(p.prev_blocks + blk_i) * 128u;
    dst[lane] = act_st(y0 * cs - y1 * sn);
    dst[lane + 32u] = act_st(y0 * sn + y1 * cs);
    dst[lane + 64u] = act_st(y2);
    dst[lane + 96u] = act_st(y3);
  }

  if (p.commit_mode != 0u) {
    const uint base = n_new * p.compress;
    for (uint r = 0u; r < rem; ++r) {
      const uint pos = base + r;
      OxilActT val;
      if (pos < p.tail_len) {
        val = act_st(tail_s[pos * 128u + tid]);
      } else {
        const uint src = p.commit_idx[pos - p.tail_len];
        val = raw_k_idx[size_t(src) * 128u + size_t(tid)];
      }
      tail_buf[size_t(r) * 128u + size_t(tid)] = val;
    }
  }
}

struct Q4KvCompactParams {
  uint NKV;
  uint D;
  uint kv_cap;
  uint past_len;
  uint keep;
  uint kv_is_tq4;
  uint pad0;
  uint pad1;
  uint commit_idx[16];
};

// Compacts accepted arbitrary tree path KV slots `past_len + commit_idx[i]` -> `past_len + i` in-place.
// Strictly ascending `0 == commit_idx[0] < commit_idx[1] < ...` implies `i <= commit_idx[i]`, so
// looping ascending `i` inside 1 TG/head is 100% overlap-race-free for ANY tree topology!
// Grid: {1, NKV, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_qsa_compact_alt(
    device uint8_t* k_main [[buffer(0)]],
    device half* k_sc [[buffer(1)]],
    device uint8_t* v_main [[buffer(2)]],
    device half* v_sc [[buffer(3)]],
    constant Q4KvCompactParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint kh = tgp.y;
  for (uint i = 0u; i < p.keep; ++i) {
    const uint src_i = p.commit_idx[i];
    if (src_i == i) continue;
    const size_t s_slot = size_t(kh) * size_t(p.kv_cap) + size_t(p.past_len + src_i);
    const size_t d_slot = size_t(kh) * size_t(p.kv_cap) + size_t(p.past_len + i);
    if (p.kv_is_tq4 == 0u) {
      if (tid < p.D) {
        reinterpret_cast<device OxilActT*>(k_main)[d_slot * size_t(p.D) + size_t(tid)] =
            reinterpret_cast<device OxilActT*>(k_main)[s_slot * size_t(p.D) + size_t(tid)];
        reinterpret_cast<device OxilActT*>(v_main)[d_slot * size_t(p.D) + size_t(tid)] =
            reinterpret_cast<device OxilActT*>(v_main)[s_slot * size_t(p.D) + size_t(tid)];
      }
    } else {
      const uint c_tok = p.D / 2u;
      const uint nb = p.D / 64u;
      if (tid < c_tok) {
        k_main[d_slot * size_t(c_tok) + size_t(tid)] = k_main[s_slot * size_t(c_tok) + size_t(tid)];
        v_main[d_slot * size_t(c_tok) + size_t(tid)] = v_main[s_slot * size_t(c_tok) + size_t(tid)];
      }
      if (tid < nb) {
        k_sc[d_slot * size_t(nb) + size_t(tid)] = k_sc[s_slot * size_t(nb) + size_t(tid)];
        v_sc[d_slot * size_t(nb) + size_t(tid)] = v_sc[s_slot * size_t(nb) + size_t(tid)];
      }
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
