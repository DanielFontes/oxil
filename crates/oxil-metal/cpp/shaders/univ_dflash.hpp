#pragma once

#include "dflash_1cb_ops.hpp"
#include "univ_ops.hpp"

#include <string>

namespace oxil::metal {

// Pure Metal 3.1/3.2/4.0 shaders for generalized DFlash-2 (`block_size <= 32`, arbitrary GQA,
// `head_dim = 128`, `sliding_window = 2048`), reusing `dflash_1cb_ops.hpp` directly!
inline std::string build_univ_dflash_source(bool use_bf16_hw) {
  std::string src = build_univ_common_header(use_bf16_hw);
  src += build_dflash_1cb_ops_source();
  src += R"(
struct UnivDfCtxScatterParams {
  uint n_kv;
  uint n_tok;
  uint max_ctx;
  uint write_head;
  int start_pos;
  float neg_log2_step;
  float eps;
  uint norms_is_f16;
};

// Scatters `n_tok` context hidden states' K (with K-RMSNorm + split-half RoPE) and V into the
// DFlash-2 circular ring buffer `[n_kv, max_ctx, 128]`.
// Grid: {1, 2 * n_kv, n_tok}, TG: {32, 1, 1}.
kernel void univ_df_ctx_kv_scatter(
    const device OxilBfT* k_in [[buffer(0)]],
    const device OxilBfT* v_in [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]],
    device OxilBfT* ring_k [[buffer(3)]],
    device OxilBfT* ring_v [[buffer(4)]],
    constant UnivDfCtxScatterParams& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint tok = tgp.z;
  const uint slot = (p.write_head + tok) % p.max_ctx;
  const bool nf16 = (p.norms_is_f16 != 0u);

  if (tg < p.n_kv) {
    const uint h = tg;
    const device OxilBfT* src = k_in + (size_t(tok) * size_t(p.n_kv) + size_t(h)) * 128u;
    float v0 = bf_ld(src[lane]);
    float v1 = bf_ld(src[lane + 32u]);
    float v2 = bf_ld(src[lane + 64u]);
    float v3 = bf_ld(src[lane + 96u]);
    const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float inv = metal::rsqrt(ss / 128.0f + p.eps);
    v0 = bf_ld(bf_st(v0 * inv * bf_or_f16_ld(k_norm[lane], nf16)));
    v1 = bf_ld(bf_st(v1 * inv * bf_or_f16_ld(k_norm[lane + 32u], nf16)));
    v2 = bf_ld(bf_st(v2 * inv * bf_or_f16_ld(k_norm[lane + 64u], nf16)));
    v3 = bf_ld(bf_st(v3 * inv * bf_or_f16_ld(k_norm[lane + 96u], nf16)));

    const float pos = float(p.start_pos + int(tok));
    const float a0 = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
    const float c0 = metal::precise::cos(a0), s0 = metal::precise::sin(a0);
    const float a1 = pos * metal::precise::exp2(float(lane + 32u) * p.neg_log2_step);
    const float c1 = metal::precise::cos(a1), s1 = metal::precise::sin(a1);

    device OxilBfT* dst = ring_k + (size_t(h) * size_t(p.max_ctx) + size_t(slot)) * 128u;
    dst[lane]       = bf_st(v0 * c0 - v2 * s0);
    dst[lane + 32u] = bf_st(v1 * c1 - v3 * s1);
    dst[lane + 64u] = bf_st(v0 * s0 + v2 * c0);
    dst[lane + 96u] = bf_st(v1 * s1 + v3 * c1);
  } else {
    const uint h = tg - p.n_kv;
    const device OxilBfT* src = v_in + (size_t(tok) * size_t(p.n_kv) + size_t(h)) * 128u;
    device OxilBfT* dst = ring_v + (size_t(h) * size_t(p.max_ctx) + size_t(slot)) * 128u;
    dst[lane]       = src[lane];
    dst[lane + 32u] = src[lane + 32u];
    dst[lane + 64u] = src[lane + 64u];
    dst[lane + 96u] = src[lane + 96u];
  }
}

struct UnivDfQkvPrepParams {
  uint n_q;
  uint n_kv;
  uint blk_len;
  int offset;
  float neg_log2_step;
  float eps;
  uint norms_is_f16;
  uint pad0;
};

// In-place Q-norm + K-norm + split-half RoPE on DFlash-2 draft block `[blk_len, n_q/n_kv, 128]`.
// Grid: {1, n_q + n_kv, blk_len}, TG: {32, 1, 1}.
kernel void univ_df_qk_prep(
    device OxilBfT* q_buf [[buffer(0)]],
    device OxilBfT* k_buf [[buffer(1)]],
    const device ushort* q_norm [[buffer(2)]],
    const device ushort* k_norm [[buffer(3)]],
    constant UnivDfQkvPrepParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint tok = tgp.z;
  const bool nf16 = (p.norms_is_f16 != 0u);
  const float pos = float(p.offset + int(tok));
  const float a0 = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
  const float c0 = metal::precise::cos(a0), s0 = metal::precise::sin(a0);
  const float a1 = pos * metal::precise::exp2(float(lane + 32u) * p.neg_log2_step);
  const float c1 = metal::precise::cos(a1), s1 = metal::precise::sin(a1);

  const bool is_q = (tg < p.n_q);
  const uint h = is_q ? tg : (tg - p.n_q);
  device OxilBfT* ptr = is_q
      ? (q_buf + (size_t(tok) * size_t(p.n_q) + size_t(h)) * 128u)
      : (k_buf + (size_t(tok) * size_t(p.n_kv) + size_t(h)) * 128u);
  const device ushort* nw = is_q ? q_norm : k_norm;

  float v0 = bf_ld(ptr[lane]);
  float v1 = bf_ld(ptr[lane + 32u]);
  float v2 = bf_ld(ptr[lane + 64u]);
  float v3 = bf_ld(ptr[lane + 96u]);
  const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  const float inv = metal::rsqrt(ss / 128.0f + p.eps);
  v0 = bf_ld(bf_st(v0 * inv * bf_or_f16_ld(nw[lane], nf16)));
  v1 = bf_ld(bf_st(v1 * inv * bf_or_f16_ld(nw[lane + 32u], nf16)));
  v2 = bf_ld(bf_st(v2 * inv * bf_or_f16_ld(nw[lane + 64u], nf16)));
  v3 = bf_ld(bf_st(v3 * inv * bf_or_f16_ld(nw[lane + 96u], nf16)));

  ptr[lane]       = bf_st(v0 * c0 - v2 * s0);
  ptr[lane + 32u] = bf_st(v1 * c1 - v3 * s1);
  ptr[lane + 64u] = bf_st(v0 * s0 + v2 * c0);
  ptr[lane + 96u] = bf_st(v1 * s1 + v3 * c1);
}

struct UnivDfAttnParams {
  uint n_q;
  uint n_kv;
  uint blk_len;
  uint ctx_len;
  uint max_ctx;
  uint write_head;
  float attn_scale;
  uint pad0;
};

// Non-causal DFlash-2 attention: each draft block token attends to ALL `ctx_len` ring tokens
// PLUS all `blk_len` draft block tokens!
// Grid: {1, n_q, blk_len}, TG: {128, 1, 1} (4 simdgroups x 32 lanes).
kernel void univ_df_ring_attn(
    const device OxilBfT* q_buf [[buffer(0)]],
    const device OxilBfT* ring_k [[buffer(1)]],
    const device OxilBfT* ring_v [[buffer(2)]],
    const device OxilBfT* blk_k [[buffer(3)]],
    const device OxilBfT* blk_v [[buffer(4)]],
    device OxilBfT* out [[buffer(5)]],
    constant UnivDfAttnParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint qh = tgp.y;
  const uint tok = tgp.z;
  const uint gqa = p.n_q / p.n_kv;
  const uint kvh = qh / gqa;

  const device OxilBfT* q_ptr = q_buf + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * 128u;
  const float q0 = bf_ld(q_ptr[lane]) * p.attn_scale;
  const float q1 = bf_ld(q_ptr[lane + 32u]) * p.attn_scale;
  const float q2 = bf_ld(q_ptr[lane + 64u]) * p.attn_scale;
  const float q3 = bf_ld(q_ptr[lane + 96u]) * p.attn_scale;

  const device OxilBfT* rk_h = ring_k + size_t(kvh) * size_t(p.max_ctx) * 128u;
  const device OxilBfT* rv_h = ring_v + size_t(kvh) * size_t(p.max_ctx) * 128u;

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  const uint start_ring = (p.write_head + p.max_ctx - p.ctx_len) % p.max_ctx;
  const uint total_k = p.ctx_len + p.blk_len;
  for (uint idx = sg; idx < total_k; idx += 4u) {
    const device OxilBfT* kp = nullptr;
    const device OxilBfT* vp = nullptr;
    if (idx < p.ctx_len) {
      const uint slot = (start_ring + idx) % p.max_ctx;
      kp = rk_h + size_t(slot) * 128u;
      vp = rv_h + size_t(slot) * 128u;
    } else {
      const uint bi = idx - p.ctx_len;
      kp = blk_k + (size_t(bi) * size_t(p.n_kv) + size_t(kvh)) * 128u;
      vp = blk_v + (size_t(bi) * size_t(p.n_kv) + size_t(kvh)) * 128u;
    }
    const float dot = fma(q0, bf_ld(kp[lane]),
                      fma(q1, bf_ld(kp[lane + 32u]),
                      fma(q2, bf_ld(kp[lane + 64u]), q3 * bf_ld(kp[lane + 96u]))));
    const float sc = simd_sum(dot);
    const float nm = metal::max(m_i, sc);
    const float al = (m_i == -INFINITY) ? 0.0f : metal::precise::exp(m_i - nm);
    const float bt = metal::precise::exp(sc - nm);
    l_i = l_i * al + bt;
    a0 = fma(a0, al, bt * bf_ld(vp[lane]));
    a1 = fma(a1, al, bt * bf_ld(vp[lane + 32u]));
    a2 = fma(a2, al, bt * bf_ld(vp[lane + 64u]));
    a3 = fma(a3, al, bt * bf_ld(vp[lane + 96u]));
    m_i = nm;
  }

  threadgroup float tg_m[4];
  threadgroup float tg_l[4];
  threadgroup float tg_o[4 * 128];
  if (lane == 0u) { tg_m[sg] = m_i; tg_l[sg] = l_i; }
  tg_o[sg * 128u + lane]       = a0;
  tg_o[sg * 128u + lane + 32u] = a1;
  tg_o[sg * 128u + lane + 64u] = a2;
  tg_o[sg * 128u + lane + 96u] = a3;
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
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device OxilBfT* dst = out + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * 128u;
    for (uint b = 0u; b < 4u; ++b) {
      const uint d = b * 32u + lane;
      const float sv = w[0] * tg_o[0u * 128u + d] + w[1] * tg_o[1u * 128u + d]
                     + w[2] * tg_o[2u * 128u + d] + w[3] * tg_o[3u * 128u + d];
      dst[d] = bf_st(sv * inv_l);
    }
  }
}

struct UnivDfSelectParams {
  uint S;
  uint V;
  uint R;
  uint anchor_id;
  float out_mult;
  float softcap;
  uint cb_is_f16;
  uint pad0;
};

// Stage 1 GPU Top-16 across V <= 262,144 split into 64 tiles/row.
// Grid: {1, S, 64}, TG: {256, 1, 1}.
kernel void univ_df_topk16_s1(
    const device OxilBfT* logits [[buffer(0)]],
    device float* tile_vals [[buffer(1)]],
    device uint* tile_ids [[buffer(2)]],
    constant UnivDfSelectParams& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  const uint tile = tgp.z;
  const uint chunk = (p.V + 63u) / 64u;
  const uint start = tile * chunk;
  const uint end = min(start + chunk, p.V);
  const device OxilBfT* x_row = logits + size_t(row) * size_t(p.V);

  float vals[16];
  uint ids[16];
#pragma unroll
  for (uint i = 0u; i < 16u; ++i) {
    const uint j = start + tid + i * 256u;
    if (j < end) {
      vals[i] = bf_ld(x_row[j]);
      ids[i] = j;
    } else {
      vals[i] = -1e30f;
      ids[i] = 0xffffffffu;
    }
  }

  threadgroup float tg_v[8];
  threadgroup uint tg_id[8];
  threadgroup float win_v_tg;
  threadgroup uint win_id_tg;
  uint taken = 0u;

  for (uint rank = 0u; rank < 16u; ++rank) {
    float bv = -1e30f;
    uint bi = 0xffffffffu;
    uint bslot = 16u;
#pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      if ((taken & (1u << i)) == 0u) {
        if (vals[i] > bv || (vals[i] == bv && ids[i] < bi)) {
          bv = vals[i]; bi = ids[i]; bslot = i;
        }
      }
    }
    const float sg_best = simd_max(bv);
    const uint sg_id = simd_min((bv == sg_best) ? bi : 0xffffffffu);
    if (lane == 0u) { tg_v[sg] = sg_best; tg_id[sg] = sg_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float lv = (lane < 8u) ? tg_v[lane] : -1e30f;
      const uint lid = (lane < 8u) ? tg_id[lane] : 0xffffffffu;
      const float gv = simd_max(lv);
      const uint gid = simd_min((lv == gv) ? lid : 0xffffffffu);
      if (lane == 0u) { win_v_tg = gv; win_id_tg = gid; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint win_id = win_id_tg;
    if (bslot < 16u && bi == win_id) taken |= (1u << bslot);
    if (tid == 0u) {
      const size_t dst = (size_t(row) * 64u + size_t(tile)) * 16u + size_t(rank);
      tile_vals[dst] = win_v_tg;
      tile_ids[dst] = win_id;
    }
  }
}

// Stage 2 merge -> sorted `out_ids [S, 16]` & scaled/softcapped `out_vals [S, 16]` in shared RAM!
// Grid: {1, S, 1}, TG: {256, 1, 1}.
kernel void univ_df_topk16_s2(
    const device float* tile_vals [[buffer(0)]],
    const device uint* tile_ids [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    device float* out_vals [[buffer(3)]],
    constant UnivDfSelectParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  const size_t base = size_t(row) * 1024u;
  float vals[4];
  uint ids[4];
#pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    vals[i] = tile_vals[base + size_t(tid) + size_t(i) * 256u];
    ids[i] = tile_ids[base + size_t(tid) + size_t(i) * 256u];
  }
  threadgroup float tg_v[8];
  threadgroup uint tg_id[8];
  threadgroup float win_v_tg;
  threadgroup uint win_id_tg;
  uint taken = 0u;

  for (uint rank = 0u; rank < 16u; ++rank) {
    float bv = -1e30f;
    uint bi = 0xffffffffu;
    uint bslot = 4u;
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      if ((taken & (1u << i)) == 0u) {
        if (vals[i] > bv || (vals[i] == bv && ids[i] < bi)) {
          bv = vals[i]; bi = ids[i]; bslot = i;
        }
      }
    }
    const float sg_best = simd_max(bv);
    const uint sg_id = simd_min((bv == sg_best) ? bi : 0xffffffffu);
    if (lane == 0u) { tg_v[sg] = sg_best; tg_id[sg] = sg_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float lv = (lane < 8u) ? tg_v[lane] : -1e30f;
      const uint lid = (lane < 8u) ? tg_id[lane] : 0xffffffffu;
      const float gv = simd_max(lv);
      const uint gid = simd_min((lv == gv) ? lid : 0xffffffffu);
      if (lane == 0u) { win_v_tg = gv; win_id_tg = gid; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint win_id = win_id_tg;
    if (bslot < 4u && bi == win_id) taken |= (1u << bslot);
    if (tid == 0u) {
      const size_t dst = size_t(row) * 16u + size_t(rank);
      if (win_id == 0xffffffffu) {
        out_ids[dst] = 0u;
        out_vals[dst] = -1e30f;
      } else {
        float scaled = win_v_tg * p.out_mult;
        if (p.softcap > 0.0f) scaled = metal::precise::tanh(scaled / p.softcap) * p.softcap;
        out_ids[dst] = win_id;
        out_vals[dst] = scaled;
      }
    }
  }
}

// Bilinear transition scorer -> `pair_scores [S, 16, 16]` directly in shared RAM!
// Grid: {1, ceil(S*256 / 8), 1}, TG: {256, 1, 1}.
kernel void univ_df_pair_scores(
    const device uint* cand_ids [[buffer(0)]],
    const device OxilBfT* h_proj [[buffer(1)]],
    const device ushort* pred_cb [[buffer(2)]],
    const device ushort* succ_cb [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant UnivDfSelectParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint idx = tgp.y * 8u + sg;
  const uint total = p.S * 256u;
  if (idx >= total) return;
  const uint c = idx & 15u;
  const uint pv = (idx >> 4u) & 15u;
  const uint s = idx >> 8u;
  const bool nf16 = (p.cb_is_f16 != 0u);

  const size_t pid = (s == 0u) ? size_t(p.anchor_id) : size_t(cand_ids[size_t(s - 1u) * 16u + size_t(pv)]);
  const size_t sid = size_t(cand_ids[size_t(s) * 16u + size_t(c)]);
  const device ushort* pr = pred_cb + pid * size_t(p.R);
  const device ushort* sr = succ_cb + sid * size_t(p.R);
  const device OxilBfT* hp = h_proj + size_t(s) * size_t(p.R);

  float acc = 0.0f;
  for (uint r = lane; r < p.R; r += 32u) {
    const float scaled = bf_ld(bf_st(bf_or_f16_ld(pr[r], nf16) * bf_ld(hp[r])));
    acc += scaled * bf_or_f16_ld(sr[r], nf16);
  }
  acc = simd_sum(acc);
  if (lane == 0u) out[idx] = acc;
}
)";
  return src;
}

}  // namespace oxil::metal
