#pragma once

#include "dflash_1cb_ops.hpp"
#include "univ_dflash_async.hpp"
#include "univ_ops.hpp"

#include <string>

namespace oxil::metal {

// Pure Metal 3.1/3.2/4.0 shaders for generalized DFlash-2 (`block_size <= 32`, arbitrary GQA,
// `head_dim = 128`, `sliding_window = 2048`), reusing `dflash_1cb_ops.hpp` directly!
inline std::string build_univ_dflash_source(bool use_bf16_hw) {
  std::string src = "#include <metal_simdgroup_matrix>\n" + build_univ_common_header(use_bf16_hw);
  src += use_bf16_hw
      ? "using OxilAttnMmaT = bfloat;\nusing OxilAttnSgm = simdgroup_bfloat8x8;\n"
      : "using OxilAttnMmaT = half;\nusing OxilAttnSgm = simdgroup_half8x8;\n";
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

// Shared impl for direct & indirect DFlash-2 context KV ring scatter.
inline void univ_df_ctx_kv_scatter_impl(
    const device OxilBfT* k_in,
    const device OxilBfT* v_in,
    const device ushort* k_norm,
    device OxilBfT* ring_k,
    device OxilBfT* ring_v,
    constant UnivDfCtxScatterParams& p,
    uint write_head,
    int start_pos,
    uint3 tgp,
    uint lane) {
  const uint tg = tgp.y;
  const uint tok = tgp.z;
  const uint slot = (write_head + tok) % p.max_ctx;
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

    const float pos = float(start_pos + int(tok));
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

// Grid: {1, 2 * n_kv, n_tok}, TG: {32, 1, 1}.
kernel void univ_df_ctx_kv_scatter(
    const device OxilBfT* k_in [[buffer(0)]], const device OxilBfT* v_in [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]], device OxilBfT* ring_k [[buffer(3)]],
    device OxilBfT* ring_v [[buffer(4)]], constant UnivDfCtxScatterParams& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  univ_df_ctx_kv_scatter_impl(k_in, v_in, k_norm, ring_k, ring_v, p, p.write_head, p.start_pos, tgp, lane);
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

// Shared impl for direct & indirect DFlash-2 Q/K RMSNorm + split-half RoPE.
inline void univ_df_qk_prep_impl(
    device OxilBfT* q_buf, device OxilBfT* k_buf,
    const device ushort* q_norm, const device ushort* k_norm,
    constant UnivDfQkvPrepParams& p, int offset, uint3 tgp, uint lane) {
  const uint tg = tgp.y;
  const uint tok = tgp.z;
  const bool nf16 = (p.norms_is_f16 != 0u);
  const float pos = float(offset + int(tok));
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

// Grid: {1, n_q + n_kv, blk_len}, TG: {32, 1, 1}.
kernel void univ_df_qk_prep(
    device OxilBfT* q_buf [[buffer(0)]], device OxilBfT* k_buf [[buffer(1)]],
    const device ushort* q_norm [[buffer(2)]], const device ushort* k_norm [[buffer(3)]],
    constant UnivDfQkvPrepParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  univ_df_qk_prep_impl(q_buf, k_buf, q_norm, k_norm, p, p.offset, tgp, lane);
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

  float m_i = -1e30f;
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
    const float al = (m_i <= -1e29f) ? 0.0f : metal::precise::exp(m_i - nm);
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
      if (tg_l[s] > 0.0f && gm > -1e29f) {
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

// 2x2 zero-spill MMA Non-causal DFlash-2 Ring + Block Attention (`BQ=16, BKV=32, D=128`):
// Groups 16 `(tok, qh)` queries sharing 1 KV head -> 16x less ring K/V DRAM traffic per layer!
inline void univ_df_ring_attn_mma_impl(
    const device OxilBfT* q_buf,
    const device OxilBfT* ring_k,
    const device OxilBfT* ring_v,
    const device OxilBfT* blk_k,
    const device OxilBfT* blk_v,
    device OxilBfT* out,
    constant UnivDfAttnParams& p,
    uint ctx_len,
    uint write_head,
    uint3 tgp,
    uint sg,
    uint lane,
    threadgroup OxilAttnMmaT* KV_s,
    threadgroup float* S_s,
    threadgroup OxilAttnMmaT* P_s,
    threadgroup float* diag_m,
    threadgroup atomic_uint* need_rescale_s) {
  constexpr uint KV_STRIDE = 136u;
  constexpr uint S_STRIDE = 8u;
  constexpr uint S_SG = 256u;
  constexpr uint OUT_STRIDE = 132u;
  const uint q_tile = tgp.y;
  const uint kvh = tgp.z;
  const uint gqa = p.n_q / p.n_kv;
  const uint total_q = p.blk_len * gqa;
  const uint q_tile_base = q_tile * 16u;
  if (q_tile_base >= total_q) return;

  const uint tid = sg * 32u + lane;
  const uint sg_q = sg >> 1u;
  const uint sg_d = sg & 1u;
  diag_m[tid] = 0.0f;

  const float q_scale = p.attn_scale * 1.4426950408889634f;
  float q_unscale[4], m_i[4], l_i[4];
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
      const device OxilBfT* qp = q_buf + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * 128u;
#if OXIL_USE_BF16_HW
      q_unscale[rr] = 1.0f;
      for (uint b = 0u; b < 4u; ++b) {
        KV_s[local_q * KV_STRIDE + b * 32u + lane] = bfloat(bf_ld(qp[b * 32u + lane]) * q_scale);
      }
#else
      float qv[4];
      float qmx = 0.0f;
      for (uint b = 0u; b < 4u; ++b) {
        qv[b] = bf_ld(qp[b * 32u + lane]) * q_scale;
        qmx = metal::max(qmx, metal::abs(qv[b]));
      }
      qmx = simd_max(qmx);
      const float qs = (qmx > 16.0f) ? (16.0f / qmx) : 1.0f;
      q_unscale[rr] = (qmx > 16.0f) ? (qmx / 16.0f) : 1.0f;
      for (uint b = 0u; b < 4u; ++b) KV_s[local_q * KV_STRIDE + b * 32u + lane] = half(qv[b] * qs);
#endif
    } else {
      q_unscale[rr] = 1.0f;
      for (uint b = 0u; b < 4u; ++b) KV_s[local_q * KV_STRIDE + b * 32u + lane] = OxilAttnMmaT(0.0f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  OxilAttnSgm q_mat_t[8];
  simdgroup_float8x8 o_acc[8];
  for (uint c = 0u; c < 8u; ++c) {
    simdgroup_load(q_mat_t[c], KV_s + (sg_q * 8u) * KV_STRIDE + sg_d * 64u + c * 8u,
                   KV_STRIDE, ulong2(0, 0), true);
    o_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device OxilBfT* rk_h = ring_k + size_t(kvh) * size_t(p.max_ctx) * 128u;
  const device OxilBfT* rv_h = ring_v + size_t(kvh) * size_t(p.max_ctx) * 128u;
  const uint start_ring = (write_head + p.max_ctx - ctx_len) % p.max_ctx;
  const bool pow2_ring = ((p.max_ctx & (p.max_ctx - 1u)) == 0u);
  const uint ring_mask = p.max_ctx - 1u;
  const uint total_k = ctx_len + p.blk_len;
  const uint kr0 = tid >> 3u;
  const uint kc8 = (tid & 7u) * 8u;
  const uint sg_q_r = sg >> 1u;
  const uint r_sg_off = (sg & 1u) * 4u;
  const uint s_pair0 = (sg_q_r * 2u) * S_SG;
  const uint s_pair1 = s_pair0 + S_SG;

#if OXIL_USE_BF16_HW
#define OXIL_DF_LOAD_KV(RING_BUF, BLK_BUF) \
  for (uint pass = 0u; pass < 2u; ++pass) { \
    const uint kr = pass * 16u + kr0; \
    for (uint dh = 0u; dh < 2u; ++dh) { \
      threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(KV_s + kr * KV_STRIDE + dh * 64u + kc8); \
      if (kr < k_cnt) { \
        const uint kidx = kb + kr; \
        const device OxilBfT* src = (kidx < ctx_len) \
            ? ((RING_BUF) + size_t(pow2_ring ? ((start_ring + kidx) & ring_mask) : ((start_ring + kidx) % p.max_ctx)) * 128u) \
            : ((BLK_BUF) + (size_t(kidx - ctx_len) * size_t(p.n_kv) + size_t(kvh)) * 128u); \
        const device bfloat4* sp = reinterpret_cast<const device bfloat4*>(src) + ((dh * 64u + kc8) >> 2u); \
        dst[0] = sp[0]; dst[1] = sp[1]; \
      } else { \
        dst[0] = bfloat4(0.0bf); dst[1] = bfloat4(0.0bf); \
      } \
    } \
  }
#else
#define OXIL_DF_LOAD_KV(RING_BUF, BLK_BUF) \
  for (uint pass = 0u; pass < 2u; ++pass) { \
    const uint kr = pass * 16u + kr0; \
    for (uint dh = 0u; dh < 2u; ++dh) { \
      threadgroup half* dst = KV_s + kr * KV_STRIDE + dh * 64u + kc8; \
      if (kr < k_cnt) { \
        const uint kidx = kb + kr; \
        const device OxilBfT* src = (kidx < ctx_len) \
            ? ((RING_BUF) + size_t(pow2_ring ? ((start_ring + kidx) & ring_mask) : ((start_ring + kidx) % p.max_ctx)) * 128u) \
            : ((BLK_BUF) + (size_t(kidx - ctx_len) * size_t(p.n_kv) + size_t(kvh)) * 128u); \
        const device ushort4* sp = reinterpret_cast<const device ushort4*>(src) + ((dh * 64u + kc8) >> 2u); \
        const ushort4 u0 = sp[0], u1 = sp[1]; \
        reinterpret_cast<threadgroup half4*>(dst)[0] = half4(metal::clamp(float4( \
            bf_or_f16_ld(u0.x, false), bf_or_f16_ld(u0.y, false), \
            bf_or_f16_ld(u0.z, false), bf_or_f16_ld(u0.w, false)), -65504.0f, 65504.0f)); \
        reinterpret_cast<threadgroup half4*>(dst)[1] = half4(metal::clamp(float4( \
            bf_or_f16_ld(u1.x, false), bf_or_f16_ld(u1.y, false), \
            bf_or_f16_ld(u1.z, false), bf_or_f16_ld(u1.w, false)), -65504.0f, 65504.0f)); \
      } else { \
        reinterpret_cast<threadgroup half4*>(dst)[0] = half4(0.0h); \
        reinterpret_cast<threadgroup half4*>(dst)[1] = half4(0.0h); \
      } \
    } \
  }
#endif

  for (uint kb = 0u; kb < total_k; kb += 32u) {
    const uint k_cnt = metal::min(32u, total_k - kb);
    if (tid < 2u) atomic_store_explicit(&need_rescale_s[tid], 0u, memory_order_relaxed);
    OXIL_DF_LOAD_KV(rk_h, blk_k)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint c = 0u; c < 8u; ++c) {
      const uint d_off = sg_d * 64u + c * 8u;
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

    const uint k_s_off = lane * S_STRIDE;
    for (uint rr = 0u; rr < 4u; ++rr) {
      const uint local_q = sg * 4u + rr;
      const uint r_loc = r_sg_off + rr;
      const bool valid = q_ok_r[rr] && (lane < k_cnt);
      const float sv = valid
          ? ((S_s[s_pair0 + k_s_off + r_loc] + S_s[s_pair1 + k_s_off + r_loc]) * q_unscale[rr])
          : -1e30f;
      const float rmax = simd_max(sv);
      const float new_m = metal::max(m_i[rr], rmax);
      const float alp = (m_i[rr] <= -1e29f || new_m <= -1e29f) ? 0.0f
          : ((new_m > m_i[rr]) ? metal::fast::exp2(m_i[rr] - new_m) : 1.0f);
      const float pv = (valid && new_m > -1e29f) ? metal::fast::exp2(sv - new_m) : 0.0f;
#if OXIL_USE_BF16_HW
      const float rsum = simd_sum(pv);
      P_s[local_q * 32u + lane] = bfloat(pv);
#else
      const half ph = half(pv * 1024.0f);
      const float rsum = simd_sum(float(ph));
      P_s[local_q * 32u + lane] = ph;
#endif
      const bool had_prev = (l_i[rr] > 0.0f);
      l_i[rr] = l_i[rr] * alp + rsum;
      m_i[rr] = new_m;
      if (lane == 0u) {
        diag_m[sg_q_r * 64u + r_loc * 8u + r_loc] = alp;
        if (had_prev && alp != 1.0f) {
          atomic_store_explicit(&need_rescale_s[sg_q_r], 1u, memory_order_relaxed);
        }
      }
    }
    OXIL_DF_LOAD_KV(rv_h, blk_v)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&need_rescale_s[sg_q], memory_order_relaxed) != 0u) {
      simdgroup_float8x8 a_diag;
      simdgroup_load(a_diag, diag_m + sg_q * 64u, 8u);
      for (uint c = 0u; c < 8u; ++c) {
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
    for (uint c = 0u; c < 8u; ++c) {
      const uint d_off = sg_d * 64u + c * 8u;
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
#undef OXIL_DF_LOAD_KV

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(KV_s);
  for (uint c = 0u; c < 8u; ++c) {
    simdgroup_store(o_acc[c], out_s + (sg_q * 8u) * OUT_STRIDE + sg_d * 64u + c * 8u, OUT_STRIDE);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint rr = 0u; rr < 4u; ++rr) {
    if (!q_ok_r[rr]) continue;
    const uint local_q = sg * 4u + rr;
    const uint q_idx = q_tile_base + local_q;
    const uint tok = q_idx / gqa;
    const uint qh = kvh * gqa + (q_idx % gqa);
    const float inv_l = (l_i[rr] > 0.0f) ? (1.0f / l_i[rr]) : 0.0f;
    device OxilBfT* dst = out + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * 128u;
    for (uint b = 0u; b < 4u; ++b) {
      const uint d = b * 32u + lane;
      dst[d] = bf_st(out_s[local_q * OUT_STRIDE + d] * inv_l);
    }
  }
}

// Grid: {1, (blk_len * gqa + 15) / 16, n_kv}, TG: {128, 1, 1}.
kernel void univ_df_ring_attn_mma(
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
  alignas(16) threadgroup OxilAttnMmaT KV_s[32 * 136];
  alignas(16) threadgroup float S_s[4 * 256];
  alignas(16) threadgroup OxilAttnMmaT P_s[16 * 32];
  alignas(16) threadgroup float diag_m[2 * 64];
  threadgroup atomic_uint need_rescale_s[2];
  univ_df_ring_attn_mma_impl(
      q_buf, ring_k, ring_v, blk_k, blk_v, out, p,
      p.ctx_len, p.write_head, tgp, sg, lane,
      KV_s, S_s, P_s, diag_m, need_rescale_s);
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
  uint vocab_prefix;
  uint vocab_tail_start;
  uint pad1;
  uint pad2;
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
  for (uint i = 0u; i < 16u; ++i) { vals[i] = -1e30f; ids[i] = 0xffffffffu; }
  uint fill = 0u;
  float min_v = -1e30f;
  uint min_k = 0u;
  for (uint j = start + tid; j < end; j += 256u) {
    const float v = bf_ld(x_row[j]);
    if (fill < 16u) {
      vals[fill] = v; ids[fill] = j; ++fill;
      if (fill == 16u) {
        min_v = vals[0]; min_k = 0u;
#pragma unroll
        for (uint k = 1u; k < 16u; ++k) { if (vals[k] < min_v) { min_v = vals[k]; min_k = k; } }
      }
    } else if (v > min_v) {
      vals[min_k] = v; ids[min_k] = j;
      min_v = vals[0]; min_k = 0u;
#pragma unroll
      for (uint k = 1u; k < 16u; ++k) { if (vals[k] < min_v) { min_v = vals[k]; min_k = k; } }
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
        const uint global_id = (p.vocab_prefix > 0u && win_id >= p.vocab_prefix)
            ? (p.vocab_tail_start + (win_id - p.vocab_prefix))
            : win_id;
        out_ids[dst] = global_id;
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
  src += build_univ_dflash_async_source();
  return src;
}

}  // namespace oxil::metal
