#pragma once

#include "univ_ops.hpp"

#include <string>

namespace oxil::metal {

// Pure Metal 3.1/3.2/4.0 Split-K FlashAttention supporting:
// - Arbitrary GQA (`n_q % n_kv == 0`), `head_dim in {64, 128, 256}`
// - Sliding window ring buffer (`is_sliding=1`, constant O(window) RAM) AND full causal attention
// - Both BF16 KV (`kv_mode=0`) and 4-bit symmetric TQ4 KV (`kv_mode=1`, 3.56x smaller!)
// - Zero-overhead single-pass for short contexts and multi-split parallel reduction for 128K-1M!
inline std::string build_univ_attn_source(bool use_bf16_hw) {
  std::string src = build_univ_common_header(use_bf16_hw);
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

  float m_i = -INFINITY;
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
    const float alpha = (m_i == -INFINITY) ? 0.0f : metal::precise::exp(m_i - new_m);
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
      if (tg_l[s] > 0.0f && gm != -INFINITY) {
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

// Stage 2: Exact log-sum-exp reduction across `num_splits > 1`.
// Grid: {1, n_q, M}, TG: {32, 1, 1}.
kernel void univ_flash_attn_reduce(
    const device float* partial_out [[buffer(0)]],
    const device float* partial_m [[buffer(1)]],
    const device float* partial_l [[buffer(2)]],
    device OxilBfT* direct_out [[buffer(3)]],
    constant UnivAttnParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint qh = tgp.y;
  const uint tok = tgp.z;
  const uint D = p.head_dim;
  const uint n_blks = D >> 5u;
  const size_t head_base = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.num_splits);

  float gm = -INFINITY;
  for (uint s = 0u; s < p.num_splits; ++s) {
    if (partial_l[head_base + s] > 0.0f) gm = metal::max(gm, partial_m[head_base + s]);
  }
  float gl = 0.0f;
  float acc[8];
  for (uint b = 0u; b < n_blks; ++b) acc[b] = 0.0f;

  for (uint s = 0u; s < p.num_splits; ++s) {
    const float ls = partial_l[head_base + s];
    if (ls <= 0.0f) continue;
    const float w = metal::precise::exp(partial_m[head_base + s] - gm);
    gl += ls * w;
    const device float* po = partial_out + (head_base + s) * size_t(D);
    for (uint b = 0u; b < n_blks; ++b) acc[b] = fma(po[b * 32u + lane], w, acc[b]);
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  device OxilBfT* dst = direct_out + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D);
  for (uint b = 0u; b < n_blks; ++b) dst[b * 32u + lane] = bf_st(acc[b] * inv_l);
}
)";
  return src;
}

}  // namespace oxil::metal
