#pragma once

#include "univ_attn_prefill.hpp"
#include "univ_ops.hpp"

#include <string>

namespace oxil::metal {

// Pure Metal 3.1/3.2/4.0 Split-K FlashAttention supporting:
// - Arbitrary GQA (`n_q % n_kv == 0`), `head_dim in {64, 128, 256}`
// - Sliding window ring buffer (`is_sliding=1`, constant O(window) RAM) AND full causal attention
// - Both BF16 KV (`kv_mode=0`) and 4-bit symmetric TQ4 KV (`kv_mode=1`, 3.56x smaller!)
// - Zero-overhead single-pass for short contexts and multi-split parallel reduction for 128K-1M!
inline std::string build_univ_attn_source(bool use_bf16_hw) {
  std::string src = "#include <metal_simdgroup_matrix>\n" + build_univ_common_header(use_bf16_hw);
  src += use_bf16_hw
      ? "using OxilAttnMmaT = bfloat;\nusing OxilAttnSgm = simdgroup_bfloat8x8;\n"
      : "using OxilAttnMmaT = half;\nusing OxilAttnSgm = simdgroup_half8x8;\n";
  src += R"(
struct UnivAttnParams {
  uint M;
  uint n_q;
  uint n_kv;
  uint head_dim;
  uint pos_base;
  uint kv_cap;
  uint sliding_window; // 0 = full causal attention
  uint is_sliding;
  uint kv_mode;        // 0 = BF16, 1 = TQ4
  uint num_splits;     // >= 1
  float attn_scale;    // 1.0f / sqrt(head_dim)
  uint pad0;
};

inline float load_kv_elem(
    const device uint8_t* head_ptr,
    uint d,
    uint head_dim,
    uint kv_mode) {
  if (kv_mode == 0u) {
    const device OxilBfT* p = reinterpret_cast<const device OxilBfT*>(head_ptr);
    return bf_ld(p[d]);
  }
  const uint blk = d >> 5u;
  const uint off = d & 31u;
  const uint byte_v = uint(head_ptr[blk * 16u + (off >> 1u)]);
  const int nib = int((off & 1u) == 0u ? (byte_v & 0xFu) : (byte_v >> 4u)) - 8;
  const device half* sc = reinterpret_cast<const device half*>(head_ptr + (head_dim >> 1u));
  return float(nib) * float(sc[blk]);
}

// Stage 1: Split-K online-softmax FlashAttention.
// Grid: {num_splits, n_q, M}, TG: {128, 1, 1} (4 simdgroups of 32 lanes).
// Each simdgroup processes keys strided by 4; lanes 0..31 split `head_dim` (`n_blks = head_dim / 32`).
kernel void univ_flash_attn_split(
    const device OxilBfT* q_buf [[buffer(0)]],
    const device uint8_t* k_cache [[buffer(1)]],
    const device uint8_t* v_cache [[buffer(2)]],
    device OxilBfT* direct_out [[buffer(3)]],  // written directly when num_splits == 1
    device float* partial_out [[buffer(4)]],   // [M, n_q, num_splits, head_dim] when num_splits > 1
    device float* partial_m [[buffer(5)]],     // [M, n_q, num_splits]
    device float* partial_l [[buffer(6)]],     // [M, n_q, num_splits]
    constant UnivAttnParams& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint split_id = tgp.x;
  const uint qh = tgp.y;
  const uint tok = tgp.z;
  const uint D = p.head_dim;
  const uint n_blks = D >> 5u;
  const uint gqa = p.n_q / p.n_kv;
  const uint kvh = qh / gqa;
  const uint q_pos = p.pos_base + tok;
  const uint k_end = q_pos + 1u;
  const uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window)
      ? (k_end - p.sliding_window) : 0u;
  const uint span = k_end - k_start;

  const uint chunk = (span + p.num_splits - 1u) / p.num_splits;
  const uint s_begin = k_start + split_id * chunk;
  const uint s_end = metal::min(k_end, s_begin + chunk);

  const device OxilBfT* q_ptr = q_buf + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D);
  float qv[8];
  for (uint b = 0u; b < n_blks; ++b) qv[b] = bf_ld(q_ptr[b * 32u + lane]) * p.attn_scale;

  const size_t kv_head_bytes = (p.kv_mode == 0u) ? size_t(D * 2u) : size_t((D >> 1u) + n_blks * 2u);
  const device uint8_t* kc_h = k_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const device uint8_t* vc_h = v_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;

  float m_i = -1e30f;
  float l_i = 0.0f;
  float acc[8];
  for (uint b = 0u; b < n_blks; ++b) acc[b] = 0.0f;

  for (uint kp = s_begin + sg; kp < s_end; kp += 4u) {
    const uint slot = (p.is_sliding != 0u) ? (kp % p.kv_cap) : kp;
    const device uint8_t* kp_ptr = kc_h + size_t(slot) * kv_head_bytes;
    const device uint8_t* vp_ptr = vc_h + size_t(slot) * kv_head_bytes;

    float dot = 0.0f;
    for (uint b = 0u; b < n_blks; ++b) {
      const float kv = load_kv_elem(kp_ptr, b * 32u + lane, D, p.kv_mode);
      dot = fma(qv[b], kv, dot);
    }
    const float score = simd_sum(dot);
    const float new_m = metal::max(m_i, score);
    const float alpha = (m_i <= -1e29f) ? 0.0f : metal::precise::exp(m_i - new_m);
    const float beta = metal::precise::exp(score - new_m);
    l_i = l_i * alpha + beta;
    for (uint b = 0u; b < n_blks; ++b) {
      const float vv = load_kv_elem(vp_ptr, b * 32u + lane, D, p.kv_mode);
      acc[b] = fma(acc[b], alpha, beta * vv);
    }
    m_i = new_m;
  }

  // Merge the 4 simdgroups in threadgroup memory.
  threadgroup float tg_m[4];
  threadgroup float tg_l[4];
  threadgroup float tg_o[4 * 256];
  if (lane == 0u) {
    tg_m[sg] = m_i;
    tg_l[sg] = l_i;
  }
  for (uint b = 0u; b < n_blks; ++b) {
    tg_o[sg * 256u + b * 32u + lane] = acc[b];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float gm = metal::max(metal::max(tg_m[0], tg_m[1]), metal::max(tg_m[2], tg_m[3]));
    float gl = 0.0f;
    float w[4];
    for (uint s = 0u; s < 4u; ++s) {
      if (tg_l[s] > 0.0f && gm > -1e29f) {
        w[s] = metal::precise::exp(tg_m[s] - gm);
        gl += tg_l[s] * w[s];
      } else {
        w[s] = 0.0f;
      }
    }
    if (p.num_splits == 1u) {
      const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
      device OxilBfT* dst = direct_out + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D);
      for (uint b = 0u; b < n_blks; ++b) {
        const uint d = b * 32u + lane;
        const float sum_v = w[0] * tg_o[0u * 256u + d] + w[1] * tg_o[1u * 256u + d]
                          + w[2] * tg_o[2u * 256u + d] + w[3] * tg_o[3u * 256u + d];
        dst[d] = bf_st(sum_v * inv_l);
      }
    } else {
      const size_t base_idx = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.num_splits) + size_t(split_id);
      if (lane == 0u) {
        partial_m[base_idx] = gm;
        partial_l[base_idx] = gl;
      }
      device float* dst = partial_out + base_idx * size_t(D);
      for (uint b = 0u; b < n_blks; ++b) {
        const uint d = b * 32u + lane;
        dst[d] = w[0] * tg_o[0u * 256u + d] + w[1] * tg_o[1u * 256u + d]
               + w[2] * tg_o[2u * 256u + d] + w[3] * tg_o[3u * 256u + d];
      }
    }
  }
}

// Stage 2: Exact log-sum-exp reduction across `num_splits > 1` (4-SG parallel over splits!).
// Grid: {1, n_q, M}, TG: {128, 1, 1}.
kernel void univ_flash_attn_reduce(
    const device float* partial_out [[buffer(0)]],
    const device float* partial_m [[buffer(1)]],
    const device float* partial_l [[buffer(2)]],
    device OxilBfT* direct_out [[buffer(3)]],
    constant UnivAttnParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint qh = tgp.y;
  const uint tok = tgp.z;
  const uint D = p.head_dim;
  const uint n_blks = D >> 5u;
  const size_t head_base = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.num_splits);

  float sm = -1e30f;
  for (uint s = sg; s < p.num_splits; s += 4u) {
    if (partial_l[head_base + s] > 0.0f) sm = metal::max(sm, partial_m[head_base + s]);
  }
  float sl = 0.0f;
  float acc[8];
  for (uint b = 0u; b < n_blks; ++b) acc[b] = 0.0f;
  if (sm > -1e29f) {
    for (uint s = sg; s < p.num_splits; s += 4u) {
      const float ls = partial_l[head_base + s];
      if (ls <= 0.0f) continue;
      const float w = metal::precise::exp(partial_m[head_base + s] - sm);
      sl += ls * w;
      const device float* po = partial_out + (head_base + s) * size_t(D);
      for (uint b = 0u; b < n_blks; ++b) acc[b] = fma(po[b * 32u + lane], w, acc[b]);
    }
  }
  threadgroup float tg_m[4], tg_l[4];
  threadgroup float tg_o[4 * 256];
  if (lane == 0u) { tg_m[sg] = sm; tg_l[sg] = sl; }
  for (uint b = 0u; b < n_blks; ++b) tg_o[sg * 256u + b * 32u + lane] = acc[b];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float gm = metal::max(metal::max(tg_m[0], tg_m[1]), metal::max(tg_m[2], tg_m[3]));
    float gl = 0.0f, w[4];
    for (uint i = 0u; i < 4u; ++i) {
      w[i] = (tg_l[i] > 0.0f && gm > -1e29f) ? metal::precise::exp(tg_m[i] - gm) : 0.0f;
      gl += tg_l[i] * w[i];
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device OxilBfT* dst = direct_out + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D);
    for (uint b = 0u; b < n_blks; ++b) {
      const uint d = b * 32u + lane;
      const float sv = w[0] * tg_o[0u * 256u + d] + w[1] * tg_o[1u * 256u + d]
                     + w[2] * tg_o[2u * 256u + d] + w[3] * tg_o[3u * 256u + d];
      dst[d] = bf_st(sv * inv_l);
    }
  }
}

inline void load_kv_tile_8(
    const device uint8_t* cache_h,
    uint kb, uint k_cnt, uint dh, uint D, uint kv_cap, uint is_sliding, bool pow2_slide,
    uint kv_mask, uint kv_mode, size_t kv_head_bytes, uint kr, uint kc8, threadgroup OxilAttnMmaT* dst) {
  using Mma4 = vec<OxilAttnMmaT, 4>;
  if (kr >= k_cnt) {
    reinterpret_cast<threadgroup Mma4*>(dst)[0] = Mma4(OxilAttnMmaT(0.0f));
    reinterpret_cast<threadgroup Mma4*>(dst)[1] = Mma4(OxilAttnMmaT(0.0f));
    return;
  }
  const uint kp = kb + kr;
  const uint slot = pow2_slide ? (kp & kv_mask) : ((is_sliding != 0u) ? (kp % kv_cap) : kp);
  const device uint8_t* ptr = cache_h + size_t(slot) * kv_head_bytes;
  const uint d0 = dh * 64u + kc8;
  if (kv_mode == 0u) {
#if OXIL_USE_BF16_HW
    const device bfloat4* sp = reinterpret_cast<const device bfloat4*>(ptr) + (d0 >> 2u);
    reinterpret_cast<threadgroup bfloat4*>(dst)[0] = sp[0];
    reinterpret_cast<threadgroup bfloat4*>(dst)[1] = sp[1];
#else
    const device ushort4* sp = reinterpret_cast<const device ushort4*>(ptr) + (d0 >> 2u);
    const ushort4 u0 = sp[0], u1 = sp[1];
    reinterpret_cast<threadgroup half4*>(dst)[0] = half4(metal::clamp(float4(
        bf_or_f16_ld(u0.x, false), bf_or_f16_ld(u0.y, false),
        bf_or_f16_ld(u0.z, false), bf_or_f16_ld(u0.w, false)), -65504.0f, 65504.0f));
    reinterpret_cast<threadgroup half4*>(dst)[1] = half4(metal::clamp(float4(
        bf_or_f16_ld(u1.x, false), bf_or_f16_ld(u1.y, false),
        bf_or_f16_ld(u1.z, false), bf_or_f16_ld(u1.w, false)), -65504.0f, 65504.0f));
#endif
  } else {
    const uint blk = d0 >> 5u;
    const uint off = d0 & 31u;
    const uint32_t w4 = reinterpret_cast<const device uint32_t*>(ptr + blk * 16u + (off >> 1u))[0];
    const half sc = reinterpret_cast<const device half*>(ptr + (D >> 1u))[blk];
    const half2 n04 = as_type<half2>((w4 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 n15 = as_type<half2>(((w4 >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 n26 = as_type<half2>(((w4 >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 n37 = as_type<half2>(((w4 >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    reinterpret_cast<threadgroup Mma4*>(dst)[0] = Mma4(half4(n04.x, n15.x, n26.x, n37.x) * sc);
    reinterpret_cast<threadgroup Mma4*>(dst)[1] = Mma4(half4(n04.y, n15.y, n26.y, n37.y) * sc);
  }
}

inline void univ_load_kv16_d128_reg(
    const device uint8_t* ptr, uint d_lane, uint kv_mode, uint tq_blk,
    thread half4& r0, thread half4& r1, thread half4& r2, thread half4& r3) {
  if (kv_mode == 0u) {
    const device ushort4* sp = reinterpret_cast<const device ushort4*>(ptr) + d_lane * 4u;
    const ushort4 u0 = sp[0], u1 = sp[1], u2 = sp[2], u3 = sp[3];
    r0 = half4(
        metal::clamp(bf_or_f16_ld(u0.x, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u0.y, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u0.z, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u0.w, false), -65504.0f, 65504.0f));
    r1 = half4(
        metal::clamp(bf_or_f16_ld(u1.x, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u1.y, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u1.z, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u1.w, false), -65504.0f, 65504.0f));
    r2 = half4(
        metal::clamp(bf_or_f16_ld(u2.x, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u2.y, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u2.z, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u2.w, false), -65504.0f, 65504.0f));
    r3 = half4(
        metal::clamp(bf_or_f16_ld(u3.x, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u3.y, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u3.z, false), -65504.0f, 65504.0f),
        metal::clamp(bf_or_f16_ld(u3.w, false), -65504.0f, 65504.0f));
  } else {
    const uint2 wv = reinterpret_cast<const device uint2*>(ptr)[d_lane];
    const half sc = reinterpret_cast<const device half*>(ptr + 64u)[tq_blk];
    const uint32_t w0 = wv.x, w1 = wv.y;
    const half2 a04 = as_type<half2>((w0 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 a15 = as_type<half2>(((w0 >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 a26 = as_type<half2>(((w0 >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 a37 = as_type<half2>(((w0 >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    r0 = half4(a04.x, a15.x, a26.x, a37.x) * sc;
    r1 = half4(a04.y, a15.y, a26.y, a37.y) * sc;
    const half2 b04 = as_type<half2>((w1 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 b15 = as_type<half2>(((w1 >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 b26 = as_type<half2>(((w1 >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 b37 = as_type<half2>(((w1 >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    r2 = half4(b04.x, b15.x, b26.x, b37.x) * sc;
    r3 = half4(b04.y, b15.y, b26.y, b37.y) * sc;
  }
}

inline void univ_load_q16_d128(
    const device OxilBfT* q_buf, uint tok, uint n_q, uint kvh, uint gqa, uint h0, uint h,
    uint h_cnt, uint d_lane, float q_scale,
    thread float4& q0, thread float4& q1, thread float4& q2, thread float4& q3) {
  if (h >= h_cnt) { q0 = q1 = q2 = q3 = float4(0.0f); return; }
  const uint qh = kvh * gqa + h0 + h;
  const device ushort4* qp = reinterpret_cast<const device ushort4*>(
      q_buf + (size_t(tok) * size_t(n_q) + size_t(qh)) * 128u) + d_lane * 4u;
  const ushort4 u0 = qp[0], u1 = qp[1], u2 = qp[2], u3 = qp[3];
  q0 = float4(bf_or_f16_ld(u0.x, false), bf_or_f16_ld(u0.y, false), bf_or_f16_ld(u0.z, false), bf_or_f16_ld(u0.w, false)) * q_scale;
  q1 = float4(bf_or_f16_ld(u1.x, false), bf_or_f16_ld(u1.y, false), bf_or_f16_ld(u1.z, false), bf_or_f16_ld(u1.w, false)) * q_scale;
  q2 = float4(bf_or_f16_ld(u2.x, false), bf_or_f16_ld(u2.y, false), bf_or_f16_ld(u2.z, false), bf_or_f16_ld(u2.w, false)) * q_scale;
  q3 = float4(bf_or_f16_ld(u3.x, false), bf_or_f16_ld(u3.y, false), bf_or_f16_ld(u3.z, false), bf_or_f16_ld(u3.w, false)) * q_scale;
}

// Stage 1b: Bank-Conflict-Free BKV=32 GQA-4 FlashDecoding (`D == 128`, 8.5 KB SRAM, 3 TGs/core!)
// - Padded `KV_STRIDE = 136` eliminates 4-way SRAM bank conflicts on every K/V load!
// - BKV=32 with 2 barriers/tile (vs 4 barriers/16 tok before = 4x fewer barriers at 16K-256K!).
// Grid: {num_splits, ((gqa + 3) / 4) * n_kv, M}, TG: {128, 1, 1}.
kernel void univ_flash_attn_gqa_m1(
    const device OxilBfT* q_buf [[buffer(0)]],
    const device uint8_t* k_cache [[buffer(1)]],
    const device uint8_t* v_cache [[buffer(2)]],
    device OxilBfT* direct_out [[buffer(3)]],
    device float* partial_out [[buffer(4)]],
    device float* partial_m [[buffer(5)]],
    device float* partial_l [[buffer(6)]],
    constant UnivAttnParams& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2   = 0.6931471805599453f;
  constexpr uint KV_STRIDE = 136u;
  const uint split_id = tgp.x;
  const uint tok = tgp.z;
  const uint gqa = p.n_q / p.n_kv;
  const uint gqa_chunks = (gqa + 3u) >> 2u;
  const uint kvh = tgp.y / gqa_chunks;
  const uint h0 = (tgp.y % gqa_chunks) * 4u;
  const uint h_cnt = metal::min(4u, gqa - h0);
  const bool my_h_ok = (sg < h_cnt);
  const uint q_pos = p.pos_base + tok;
  const uint k_end = q_pos + 1u;
  const uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window)
      ? (k_end - p.sliding_window) : 0u;
  const uint span = k_end - k_start;
  const uint chunk = (span + p.num_splits - 1u) / p.num_splits;
  const uint s_begin = k_start + split_id * chunk;
  const uint s_end = metal::min(k_end, s_begin + chunk);
  const uint tid = sg * 32u + lane;
  const uint k_sub = lane >> 3u;
  const uint d_lane = lane & 7u;
  const uint ld_kr0 = tid >> 3u;
  const uint ld_dl = tid & 7u;
  const uint ld_tqb = ld_dl >> 1u;

  float4 q0, q1, q2, q3;
  univ_load_q16_d128(q_buf, tok, p.n_q, kvh, gqa, h0, sg, h_cnt, d_lane, p.attn_scale * kLog2E, q0, q1, q2, q3);
  float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
  float mi = -1e30f, li = 0.0f;

  alignas(16) threadgroup half KV_s[32 * KV_STRIDE];
  const size_t kv_head_bytes = (p.kv_mode == 0u) ? size_t(256u) : size_t(72u);
  const device uint8_t* kc_h = k_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const device uint8_t* vc_h = v_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const bool pow2_slide = (p.is_sliding != 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
  const uint kv_mask = p.kv_cap - 1u;

  for (uint kb = s_begin; kb < s_end; kb += 32u) {
    const uint k_cnt = metal::min(32u, s_end - kb);
    uint slot0 = 0u, slot1 = 0u;
    const bool ok0 = (ld_kr0 < k_cnt);
    const bool ok1 = (ld_kr0 + 16u < k_cnt);
    if (ok0) {
      const uint kp0 = kb + ld_kr0;
      slot0 = pow2_slide ? (kp0 & kv_mask) : ((p.is_sliding != 0u) ? (kp0 % p.kv_cap) : kp0);
      half4 kv0, kv1, kv2, kv3;
      univ_load_kv16_d128_reg(kc_h + size_t(slot0) * kv_head_bytes, ld_dl, p.kv_mode, ld_tqb, kv0, kv1, kv2, kv3);
      threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(KV_s + ld_kr0 * KV_STRIDE) + ld_dl * 4u;
      kd[0] = kv0; kd[1] = kv1; kd[2] = kv2; kd[3] = kv3;
    }
    if (ok1) {
      const uint kp1 = kb + ld_kr0 + 16u;
      slot1 = pow2_slide ? (kp1 & kv_mask) : ((p.is_sliding != 0u) ? (kp1 % p.kv_cap) : kp1);
      half4 kv0, kv1, kv2, kv3;
      univ_load_kv16_d128_reg(kc_h + size_t(slot1) * kv_head_bytes, ld_dl, p.kv_mode, ld_tqb, kv0, kv1, kv2, kv3);
      threadgroup half4* kd = reinterpret_cast<threadgroup half4*>(KV_s + (ld_kr0 + 16u) * KV_STRIDE) + ld_dl * 4u;
      kd[0] = kv0; kd[1] = kv1; kd[2] = kv2; kd[3] = kv3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc[8];
    if (my_h_ok) {
      float t_max = -1e30f;
#pragma unroll
      for (uint g4 = 0u; g4 < 8u; ++g4) {
        const uint kr = g4 * 4u + k_sub;
        float d = -1e30f;
        if (kr < k_cnt) {
          const threadgroup half4* ks = reinterpret_cast<const threadgroup half4*>(KV_s + kr * KV_STRIDE) + d_lane * 4u;
          d = (dot(q0, float4(ks[0])) + dot(q1, float4(ks[1])))
            + (dot(q2, float4(ks[2])) + dot(q3, float4(ks[3])));
          d += simd_shuffle_xor(d, 4u); d += simd_shuffle_xor(d, 2u); d += simd_shuffle_xor(d, 1u);
          t_max = metal::max(t_max, d);
        }
        sc[g4] = d;
      }
      const float tile_max = simd_max(t_max);
      const float nm = metal::max(mi, tile_max);
      const float alp = (mi <= -1e29f || nm <= -1e29f)
          ? 0.0f : ((nm > mi) ? metal::exp2(mi - nm) : 1.0f);
      if (alp != 1.0f) { a0 *= alp; a1 *= alp; a2 *= alp; a3 *= alp; }
      float ps = 0.0f;
      if (nm > -1e29f) {
#pragma unroll
        for (uint g4 = 0u; g4 < 8u; ++g4) {
          const float w = (g4 * 4u + k_sub < k_cnt) ? metal::exp2(sc[g4] - nm) : 0.0f;
          sc[g4] = w;
          ps += w;
        }
      } else {
#pragma unroll
        for (uint g4 = 0u; g4 < 8u; ++g4) sc[g4] = 0.0f;
      }
      li = li * alp + simd_sum((d_lane == 0u) ? ps : 0.0f);
      mi = nm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ok0) {
      half4 vv0, vv1, vv2, vv3;
      univ_load_kv16_d128_reg(vc_h + size_t(slot0) * kv_head_bytes, ld_dl, p.kv_mode, ld_tqb, vv0, vv1, vv2, vv3);
      threadgroup half4* vd = reinterpret_cast<threadgroup half4*>(KV_s + ld_kr0 * KV_STRIDE) + ld_dl * 4u;
      vd[0] = vv0; vd[1] = vv1; vd[2] = vv2; vd[3] = vv3;
    }
    if (ok1) {
      half4 vv0, vv1, vv2, vv3;
      univ_load_kv16_d128_reg(vc_h + size_t(slot1) * kv_head_bytes, ld_dl, p.kv_mode, ld_tqb, vv0, vv1, vv2, vv3);
      threadgroup half4* vd = reinterpret_cast<threadgroup half4*>(KV_s + (ld_kr0 + 16u) * KV_STRIDE) + ld_dl * 4u;
      vd[0] = vv0; vd[1] = vv1; vd[2] = vv2; vd[3] = vv3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (my_h_ok) {
#pragma unroll
      for (uint g4 = 0u; g4 < 8u; ++g4) {
        const float w = sc[g4];
        if (w > 1e-12f) {
          const uint kr = g4 * 4u + k_sub;
          const threadgroup half4* vs = reinterpret_cast<const threadgroup half4*>(KV_s + kr * KV_STRIDE) + d_lane * 4u;
          a0 = fma(w, float4(vs[0]), a0); a1 = fma(w, float4(vs[1]), a1);
          a2 = fma(w, float4(vs[2]), a2); a3 = fma(w, float4(vs[3]), a3);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!my_h_ok) return;
  a0 += simd_shuffle_xor(a0, 8u); a0 += simd_shuffle_xor(a0, 16u);
  a1 += simd_shuffle_xor(a1, 8u); a1 += simd_shuffle_xor(a1, 16u);
  a2 += simd_shuffle_xor(a2, 8u); a2 += simd_shuffle_xor(a2, 16u);
  a3 += simd_shuffle_xor(a3, 8u); a3 += simd_shuffle_xor(a3, 16u);
  if (k_sub == 0u) {
    const uint qh = kvh * gqa + h0 + sg;
    if (p.num_splits == 1u) {
      const float inv_l = (li > 0.0f) ? (1.0f / li) : 0.0f;
      device OxilBfT* dst = direct_out + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * 128u + size_t(d_lane * 16u);
      const float4 o0 = a0 * inv_l, o1 = a1 * inv_l, o2 = a2 * inv_l, o3 = a3 * inv_l;
      dst[0] = bf_st(o0.x); dst[1] = bf_st(o0.y); dst[2] = bf_st(o0.z); dst[3] = bf_st(o0.w);
      dst[4] = bf_st(o1.x); dst[5] = bf_st(o1.y); dst[6] = bf_st(o1.z); dst[7] = bf_st(o1.w);
      dst[8] = bf_st(o2.x); dst[9] = bf_st(o2.y); dst[10] = bf_st(o2.z); dst[11] = bf_st(o2.w);
      dst[12] = bf_st(o3.x); dst[13] = bf_st(o3.y); dst[14] = bf_st(o3.z); dst[15] = bf_st(o3.w);
    } else {
      const size_t base_idx = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.num_splits) + size_t(split_id);
      if (d_lane == 0u) {
        partial_m[base_idx] = (mi <= -1e29f) ? -1e30f : (mi * kLn2);
        partial_l[base_idx] = li;
      }
      device float4* dst = reinterpret_cast<device float4*>(partial_out + base_idx * 128u) + d_lane * 4u;
      dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
    }
  }
}

// 2x2 zero-spill GQA+M simdgroup_matrix FlashAttention-2 (`BQ=16, BKV=32`, `D in {64, 128}`).
// Each SG owns `8 x (D/2)` (`o_acc[8]` + `q_mat_t[8]` -> ZERO register spill, 14.9 KB SRAM = 2 TG/core!),
// computes `S^T = K * Q^T` with `transpose=false` on K, rescales `o_acc` via hardware `simdgroup_multiply`,
// and uses 32-lane parallel `metal::precise::exp()` + unmasked interior fast-path!
// Grid: {num_splits, (M * gqa + 15) / 16, n_kv}, TG: {128, 1, 1}.
kernel void univ_flash_attn_mma(
    const device OxilBfT* q_buf [[buffer(0)]],
    const device uint8_t* k_cache [[buffer(1)]],
    const device uint8_t* v_cache [[buffer(2)]],
    device OxilBfT* direct_out [[buffer(3)]],
    device float* partial_out [[buffer(4)]],
    device float* partial_m [[buffer(5)]],
    device float* partial_l [[buffer(6)]],
    constant UnivAttnParams& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint KV_STRIDE = 136u;
  constexpr uint S_STRIDE = 8u;
  constexpr uint S_SG = 256u;
  constexpr uint OUT_STRIDE = 132u;
  const uint split_id = tgp.x;
  const uint kvh = tgp.z;
  const uint D = p.head_dim;
  const uint n_blks = D >> 5u;
  const uint n_halves = D >> 6u;
  const uint n_d8 = D >> 4u;
  const uint d_half = D >> 1u;
  const uint gqa = p.n_q / p.n_kv;
  const uint total_q = p.M * gqa;
  const uint num_q_tiles = (total_q + 15u) >> 4u;
  const uint q_tile = (p.is_sliding == 0u && tgp.y < num_q_tiles) ? (num_q_tiles - 1u - tgp.y) : tgp.y;
  const uint q_tile_base = q_tile * 16u;
  if (q_tile_base >= total_q) return;

  const uint q_idx_max = metal::min(total_q - 1u, q_tile_base + 15u);
  const uint tok_min = q_tile_base / gqa;
  const uint tok_max = q_idx_max / gqa;
  const uint min_q_pos_tile = p.pos_base + tok_min;
  const uint max_k_end = p.pos_base + tok_max + 1u;
  const uint min_k_start = (p.sliding_window > 0u && (p.pos_base + tok_min + 1u) > p.sliding_window)
      ? (p.pos_base + tok_min + 1u - p.sliding_window) : 0u;
  const uint max_k_start_tile = (p.sliding_window > 0u && max_k_end > p.sliding_window)
      ? (max_k_end - p.sliding_window) : 0u;
  const uint tile_span = (max_k_end > min_k_start) ? (max_k_end - min_k_start) : 0u;
  const uint chunk = (tile_span + p.num_splits - 1u) / p.num_splits;
  const uint s_begin = min_k_start + split_id * chunk;
  const uint s_end = metal::min(max_k_end, s_begin + chunk);

  alignas(16) threadgroup OxilAttnMmaT KV_s[32 * KV_STRIDE];
  alignas(16) threadgroup float S_s[4 * S_SG];
  alignas(16) threadgroup OxilAttnMmaT P_s[16 * 32];
  alignas(16) threadgroup float diag_m[2 * 64];
  threadgroup atomic_uint need_rescale_s[2];

  const uint tid = sg * 32u + lane;
  const uint sg_q = sg >> 1u;
  const uint sg_d = sg & 1u;
  diag_m[tid] = 0.0f;

  // Each SG loads 4 Q rows (total 16 Q rows) into KV_s[0..15] + saves per-row metadata in registers.
  float q_unscale[4], m_i[4], l_i[4];
  uint q_pos_r[4], k_start_r[4];
  bool q_ok_r[4];
  for (uint rr = 0u; rr < 4u; ++rr) {
    const uint local_q = sg * 4u + rr;
    const uint q_idx = q_tile_base + local_q;
    q_ok_r[rr] = (q_idx < total_q);
    m_i[rr] = -1e30f;
    l_i[rr] = 0.0f;
    if (q_ok_r[rr]) {
      const uint tok = q_idx / gqa;
      const uint qh = kvh * gqa + (q_idx % gqa);
      q_pos_r[rr] = p.pos_base + tok;
      k_start_r[rr] = (p.sliding_window > 0u && (q_pos_r[rr] + 1u) > p.sliding_window)
          ? (q_pos_r[rr] + 1u - p.sliding_window) : 0u;
      const device OxilBfT* qp = q_buf + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D);
      const float q_scale = p.attn_scale * 1.4426950408889634f;
#if OXIL_USE_BF16_HW
      q_unscale[rr] = 1.0f;
      for (uint b = 0u; b < n_blks; ++b) {
        KV_s[local_q * KV_STRIDE + b * 32u + lane] = bfloat(bf_ld(qp[b * 32u + lane]) * q_scale);
      }
#else
      float qv[4];
      float qmx = 0.0f;
      for (uint b = 0u; b < n_blks; ++b) {
        qv[b] = bf_ld(qp[b * 32u + lane]) * q_scale;
        qmx = metal::max(qmx, metal::abs(qv[b]));
      }
      qmx = simd_max(qmx);
      const float qs = (qmx > 16.0f) ? (16.0f / qmx) : 1.0f;
      q_unscale[rr] = (qmx > 16.0f) ? (qmx / 16.0f) : 1.0f;
      for (uint b = 0u; b < n_blks; ++b) {
        KV_s[local_q * KV_STRIDE + b * 32u + lane] = half(qv[b] * qs);
      }
#endif
    } else {
      q_pos_r[rr] = 0u;
      k_start_r[rr] = 0u;
      q_unscale[rr] = 1.0f;
      for (uint b = 0u; b < n_blks; ++b) {
        KV_s[local_q * KV_STRIDE + b * 32u + lane] = OxilAttnMmaT(0.0f);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pre-load Q^T into registers ONCE (compile-time unrolled -> ZERO simdgroup_matrix stack spill!).
  OxilAttnSgm q_mat_t[8];
  simdgroup_float8x8 o_acc[8];
#pragma unroll
  for (uint c = 0u; c < 8u; ++c) {
    if (c < n_d8) {
      simdgroup_load(q_mat_t[c], KV_s + (sg_q * 8u) * KV_STRIDE + sg_d * d_half + c * 8u,
                     KV_STRIDE, ulong2(0, 0), true);
    }
    o_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t kv_head_bytes = (p.kv_mode == 0u) ? size_t(D * 2u) : size_t((D >> 1u) + n_blks * 2u);
  const device uint8_t* kc_h = k_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const device uint8_t* vc_h = v_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const bool pow2_slide = (p.is_sliding != 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
  const uint kv_mask = p.kv_cap - 1u;
  const uint kr0 = tid >> 3u;
  const uint kc8 = (tid & 7u) * 8u;
  const uint sg_q_r = sg >> 1u;
  const uint r_sg_off = (sg & 1u) * 4u;
  const uint s_pair0 = (sg_q_r * 2u) * S_SG;
  const uint s_pair1 = s_pair0 + S_SG;

  for (uint kb = s_begin; kb < s_end; kb += 32u) {
    const uint k_cnt = metal::min(32u, s_end - kb);
    if (tid < 2u) atomic_store_explicit(&need_rescale_s[tid], 0u, memory_order_relaxed);
    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint kr = pass * 16u + kr0;
      for (uint dh = 0u; dh < n_halves; ++dh) {
        load_kv_tile_8(kc_h, kb, k_cnt, dh, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask,
                       p.kv_mode, kv_head_bytes, kr, kc8, KV_s + kr * KV_STRIDE + dh * 64u + kc8);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S^T = K * Q^T: 100% transpose=false loads inside hot loop!
    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
      if (c >= n_d8) break;
      const uint d_off = sg_d * d_half + c * 8u;
      OxilAttnSgm k0, k1, k2, k3;
      simdgroup_load(k0, KV_s +  0u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_load(k1, KV_s +  8u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_load(k2, KV_s + 16u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_load(k3, KV_s + 24u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_multiply_accumulate(s0, k0, q_mat_t[c], s0);
      simdgroup_multiply_accumulate(s1, k1, q_mat_t[c], s1);
      simdgroup_multiply_accumulate(s2, k2, q_mat_t[c], s2);
      simdgroup_multiply_accumulate(s3, k3, q_mat_t[c], s3);
    }
    simdgroup_store(s0, S_s + sg * S_SG +   0u, S_STRIDE);
    simdgroup_store(s1, S_s + sg * S_SG +  64u, S_STRIDE);
    simdgroup_store(s2, S_s + sg * S_SG + 128u, S_STRIDE);
    simdgroup_store(s3, S_s + sg * S_SG + 192u, S_STRIDE);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 32-lane parallel online softmax (4 Q rows/SG) + overlapped V tile load into KV_s!
    const uint kp = kb + lane;
    const bool full_interior = (k_cnt == 32u) && (kb + 31u <= min_q_pos_tile) && (kb >= max_k_start_tile);
    const uint k_s_off = lane * S_STRIDE;
    for (uint rr = 0u; rr < 4u; ++rr) {
      const uint local_q = sg * 4u + rr;
      const uint r_loc = r_sg_off + rr;
      const bool valid = q_ok_r[rr] && (full_interior || ((lane < k_cnt) && (kp <= q_pos_r[rr]) && (kp >= k_start_r[rr])));
      const float sv = valid
          ? ((S_s[s_pair0 + k_s_off + r_loc] + S_s[s_pair1 + k_s_off + r_loc]) * q_unscale[rr])
          : -1e30f;
      const float rmax = simd_max(sv);
      const float new_m = metal::max(m_i[rr], rmax);
      const float alp = (m_i[rr] <= -1e29f || new_m <= -1e29f) ? 0.0f
          : ((new_m > m_i[rr]) ? metal::fast::exp2(m_i[rr] - new_m) : 1.0f);
      const float pv = (valid && new_m > -1e29f) ? metal::fast::exp2(sv - new_m) : 0.0f;
      const float rsum = simd_sum(pv);
      const bool had_prev = (l_i[rr] > 0.0f);
      l_i[rr] = l_i[rr] * alp + rsum;
      m_i[rr] = new_m;
#if OXIL_USE_BF16_HW
      P_s[local_q * 32u + lane] = bfloat(pv);
#else
      P_s[local_q * 32u + lane] = half(pv * 1024.0f);
#endif
      if (lane == 0u) {
        diag_m[sg_q_r * 64u + r_loc * 8u + r_loc] = alp;
        if (had_prev && alp != 1.0f) {
          atomic_store_explicit(&need_rescale_s[sg_q_r], 1u, memory_order_relaxed);
        }
      }
    }
    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint kr = pass * 16u + kr0;
      for (uint dh = 0u; dh < n_halves; ++dh) {
        load_kv_tile_8(vc_h, kb, k_cnt, dh, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask,
                       p.kv_mode, kv_head_bytes, kr, kc8, KV_s + kr * KV_STRIDE + dh * 64u + kc8);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hardware diagonal MMA rescale (0 SRAM round-trips!) + P * V accumulate!
    if (atomic_load_explicit(&need_rescale_s[sg_q], memory_order_relaxed) != 0u) {
      simdgroup_float8x8 a_diag;
      simdgroup_load(a_diag, diag_m + sg_q * 64u, 8u);
#pragma unroll
      for (uint c = 0u; c < 8u; ++c) {
        if (c >= n_d8) break;
        simdgroup_float8x8 scaled;
        simdgroup_multiply(scaled, a_diag, o_acc[c]);
        o_acc[c] = scaled;
      }
    }
    OxilAttnSgm pm0, pm1, pm2, pm3;
    simdgroup_load(pm0, P_s + (sg_q * 8u) * 32u +  0u, 32u);
    simdgroup_load(pm1, P_s + (sg_q * 8u) * 32u +  8u, 32u);
    simdgroup_load(pm2, P_s + (sg_q * 8u) * 32u + 16u, 32u);
    simdgroup_load(pm3, P_s + (sg_q * 8u) * 32u + 24u, 32u);
#pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
      if (c >= n_d8) break;
      const uint d_off = sg_d * d_half + c * 8u;
      OxilAttnSgm v0, v1, v2, v3;
      simdgroup_load(v0, KV_s +  0u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_load(v1, KV_s +  8u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_load(v2, KV_s + 16u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_load(v3, KV_s + 24u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_multiply_accumulate(o_acc[c], pm0, v0, o_acc[c]);
      simdgroup_multiply_accumulate(o_acc[c], pm1, v1, o_acc[c]);
      simdgroup_multiply_accumulate(o_acc[c], pm2, v2, o_acc[c]);
      simdgroup_multiply_accumulate(o_acc[c], pm3, v3, o_acc[c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: reuse KV_s (8,704 B) as `out_s[16 * 132]` float (8,448 B)!
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(KV_s);
#pragma unroll
  for (uint c = 0u; c < 8u; ++c) {
    if (c >= n_d8) break;
    simdgroup_store(o_acc[c], out_s + (sg_q * 8u) * OUT_STRIDE + sg_d * d_half + c * 8u, OUT_STRIDE);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint rr = 0u; rr < 4u; ++rr) {
    if (!q_ok_r[rr]) continue;
    const uint local_q = sg * 4u + rr;
    const uint q_idx = q_tile_base + local_q;
    const uint tok = q_idx / gqa;
    const uint qh = kvh * gqa + (q_idx % gqa);
#if OXIL_USE_BF16_HW
    constexpr float kPUnscale = 1.0f;
#else
    constexpr float kPUnscale = 1.0f / 1024.0f;
#endif
    if (p.num_splits == 1u) {
      const float inv_l = (l_i[rr] > 0.0f) ? (kPUnscale / l_i[rr]) : 0.0f;
      device OxilBfT* dst = direct_out + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D);
      for (uint b = 0u; b < n_blks; ++b) {
        const uint d = b * 32u + lane;
        dst[d] = bf_st(out_s[local_q * OUT_STRIDE + d] * inv_l);
      }
    } else {
      const size_t base_idx = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.num_splits) + size_t(split_id);
      if (lane == 0u) {
        partial_m[base_idx] = (m_i[rr] <= -1e29f) ? -1e30f : (m_i[rr] * 0.6931471805599453f);
        partial_l[base_idx] = l_i[rr];
      }
      device float* dst = partial_out + base_idx * size_t(D);
      for (uint b = 0u; b < n_blks; ++b) {
        const uint d = b * 32u + lane;
        dst[d] = out_s[local_q * OUT_STRIDE + d] * kPUnscale;
      }
    }
  }
}
)";
  src += build_univ_attn_prefill_source();
  return src;
}

}  // namespace oxil::metal
