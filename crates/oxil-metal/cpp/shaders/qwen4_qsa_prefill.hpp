#pragma once

#include "qwen4_qsa_prep.hpp"

#include <string>

namespace oxil::metal {

// Pure Direct Metal prefill kernels for Embedding, PLE linear conv/commit, QSA multi-block pooling,
// Quest super-page bounds builder, and tiled dense/TQ4 FlashAttention prefill (BQ_tok=4 -> 32 Q rows,
// BKV=16, D=256, GQA=8, fused sigmoid(q_gate), 4x less KV DRAM & TQ4 dequant!).
inline std::string build_qwen4_qsa_prefill_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += build_qwen4_tq4_helpers();
  src += R"(
constant half kQ4PreTq4CentroidsH[16] = {
    -2.7325896h, -2.0690172h, -1.6180464h, -1.2562312h,
    -0.9423405h, -0.6567591h, -0.3880483h, -0.1283950h,
     0.1283950h,  0.3880483h,  0.6567591h,  0.9423405h,
     1.2562312h,  1.6180464h,  2.0690172h,  2.7325896h,
};
)";
  if (!act_is_f16 && use_bf16_hw) {
    src += R"(
#define OXIL_QSA_PRE_BF16 1
#define OXIL_QSA_PRE_MATCH 1
using OxilQsaPreMmaT = bfloat;
using OxilQsaPreSgm = simdgroup_bfloat8x8;
inline bfloat qsa_pre_st(float v) { return bfloat(v); }
)";
  } else {
    src += std::string("#define OXIL_QSA_PRE_BF16 0\n#define OXIL_QSA_PRE_MATCH ")
        + (act_is_f16 ? "1\n" : "0\n");
    src += R"(
using OxilQsaPreMmaT = half;
using OxilQsaPreSgm = simdgroup_half8x8;
inline half qsa_pre_st(float v) { return half(metal::clamp(v, -65504.0f, 65504.0f)); }
)";
  }
  src += R"(
struct Q4EmbedBufParams {
  uint L;
  uint H;
  uint HC;
  uint bits;
  uint gs;
  uint is_f16;
  uint pad0;
  uint pad1;
};

inline uint q4_pre_unpack_elem(const device uint8_t* row, uint k, uint bits) {
  const uint bit_pos = k * bits;
  const uint byte_pos = bit_pos >> 3u;
  const uint shift = bit_pos & 7u;
  const uint mask = (1u << bits) - 1u;
  uint w = uint(row[byte_pos]);
  if (shift + bits > 8u) w |= uint(row[byte_pos + 1u]) << 8u;
  return (w >> shift) & mask;
}

// Arbitrary-M token embedding lookup from device `tok_ids [L]` tiled across `HC` streams.
// Grid: {1, L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_embed_tile_buf(
    const device uint8_t* w [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    device OxilActT* hyper_out [[buffer(3)]],
    const device uint* tok_ids [[buffer(4)]],
    constant Q4EmbedBufParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  if (tok >= p.L) return;
  const uint tok_id = tok_ids[tok];
  const bool f16 = (p.is_f16 != 0u);
  const size_t dst_base = size_t(tok) * size_t(p.HC * p.H);
  if (p.bits == 0u) {
    const device ushort* src = reinterpret_cast<const device ushort*>(w) + size_t(tok_id) * size_t(p.H);
    for (uint c = tid; c < p.H; c += 256u) {
      const OxilActT val = act_st(w16_ld(src[c], f16));
      for (uint s = 0u; s < p.HC; ++s) {
        hyper_out[dst_base + size_t(s) * size_t(p.H) + size_t(c)] = val;
      }
    }
  } else {
    const size_t row_bytes = size_t(p.H) * size_t(p.bits) / 8u;
    const size_t n_groups = size_t(p.H / p.gs);
    const device uint8_t* wr = w + size_t(tok_id) * row_bytes;
    const device ushort* sr = scales + size_t(tok_id) * n_groups;
    const device ushort* br = biases + size_t(tok_id) * n_groups;
    for (uint c = tid; c < p.H; c += 256u) {
      const uint g = c / p.gs;
      const float q = float(q4_pre_unpack_elem(wr, c, p.bits));
      const OxilActT val = act_st(fma(q, w16_ld(sr[g], f16), w16_ld(br[g], f16)));
      for (uint s = 0u; s < p.HC; ++s) {
        hyper_out[dst_base + size_t(s) * size_t(p.H) + size_t(c)] = val;
      }
    }
  }
}

struct Q4PlePrefillParams {
  uint L;
  uint H;
  uint HC;
  uint state_len;
  uint kernel_size;
  uint dilation;
  uint pad0;
  uint pad1;
};

// Arbitrary-M linear PLE dilated depthwise conv1d + SiLU + residual add to `hyper`.
// Grid: {ceil(HC*H / 256), L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_ple_conv_add_prefill(
    const device OxilActT* prev_state [[buffer(0)]],
    const device OxilActT* normed [[buffer(1)]],
    const device OxilActT* gated_vals [[buffer(2)]],
    const device OxilActT* conv_w [[buffer(3)]],
    const device OxilActT* hyper_in [[buffer(4)]],
    device OxilActT* hyper_out [[buffer(5)]],
    constant Q4PlePrefillParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  const uint c = tgp.x * 256u + tid;
  const uint width = p.HC * p.H;
  if (tok >= p.L || c >= width) return;
  float acc = 0.0f;
  for (uint j = 0u; j < p.kernel_size; ++j) {
    const uint pos = tok + j * p.dilation;
    const float x_val = (pos < p.state_len)
        ? act_ld(prev_state[size_t(pos) * size_t(width) + size_t(c)])
        : act_ld(normed[size_t(pos - p.state_len) * size_t(width) + size_t(c)]);
    acc = fma(x_val, act_ld(conv_w[size_t(c) * size_t(p.kernel_size) + size_t(j)]), acc);
  }
  const float cv = act_ld(act_st(acc));
  const float silu_v = act_ld(act_st(cv * oxil_sigmoid(cv)));
  const size_t dst = size_t(tok) * size_t(width) + size_t(c);
  const float delta = act_ld(act_st(act_ld(gated_vals[dst]) + silu_v));
  hyper_out[dst] = act_st(act_ld(hyper_in[dst]) + delta);
}

// Arbitrary-M in-place linear PLE conv state commit (`state_len <= 16`).
// Grid: {ceil(HC*H / 256), 1, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_ple_commit_prefill(
    device OxilActT* ple_state [[buffer(0)]],
    const device OxilActT* normed [[buffer(1)]],
    constant Q4PlePrefillParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint width = p.HC * p.H;
  const uint c = tgp.x * 256u + tid;
  if (c >= width || p.state_len == 0u) return;
  const uint sl = p.state_len;
  OxilActT buf[16];
  for (uint i = 0u; i < sl; ++i) {
    const uint pos = p.L + i;
    buf[i] = (pos < sl)
        ? ple_state[size_t(pos) * size_t(width) + size_t(c)]
        : normed[size_t(pos - sl) * size_t(width) + size_t(c)];
  }
  for (uint i = 0u; i < sl; ++i) {
    ple_state[size_t(i) * size_t(width) + size_t(c)] = buf[i];
  }
}

struct Q4QsaPoolPrefillParams {
  uint tail_len;
  uint add_len;
  uint compress;
  uint prev_blocks;
  int rope_blk_off;
  uint start_page;
  uint n_pages;
  uint page_blk;
  float neg_log2_step;
  float eps;
  uint pad0;
  uint pad1;
};

// Multi-TG parallel QSA block pooling (arbitrary `n_new = (tail_len + add_len) / compress`, D_IDX=128).
// Leaves `tail_buf` read-only so concurrent TGs never race; call `oxil_q4_qsa_tail_commit_prefill` after barrier.
// Grid: {ceil(n_new / 4), 1, 1}, TG: {128, 1, 1} (4 SGs, 1 block per SG).
kernel void oxil_q4_qsa_pool_prefill(
    const device OxilActT* tail_buf [[buffer(0)]],
    const device OxilActT* raw_k_idx [[buffer(1)]],
    const device OxilActT* k_ln [[buffer(2)]],
    device OxilActT* pooled_out [[buffer(3)]],
    constant Q4QsaPoolPrefillParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n_new = (p.tail_len + p.add_len) / p.compress;
  const uint blk_i = tgp.x * 4u + sg;
  if (blk_i >= n_new) return;

  float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
  for (uint j = 0u; j < p.compress; ++j) {
    const uint pos = blk_i * p.compress + j;
    const device OxilActT* rk = (pos < p.tail_len)
        ? (tail_buf + size_t(pos) * 128u)
        : (raw_k_idx + size_t(pos - p.tail_len) * 128u);
    m0 += act_ld(rk[lane]);
    m1 += act_ld(rk[lane + 32u]);
    m2 += act_ld(rk[lane + 64u]);
    m3 += act_ld(rk[lane + 96u]);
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

// Updates `tail_buf [0..rem)` in-place after `oxil_q4_qsa_pool_prefill` (arbitrary `add_len`).
// Grid: {1, 1, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_qsa_tail_commit_prefill(
    device OxilActT* tail_buf [[buffer(0)]],
    const device OxilActT* raw_k_idx [[buffer(1)]],
    constant Q4QsaPoolPrefillParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tid >= 128u) return;
  const uint total = p.tail_len + p.add_len;
  const uint n_new = total / p.compress;
  const uint rem = total - n_new * p.compress;
  if (rem == 0u) return;
  OxilActT prev[4];
  for (uint t = 0u; t < p.tail_len; ++t) {
    prev[t] = tail_buf[size_t(t) * 128u + size_t(tid)];
  }
  const uint base = n_new * p.compress;
  for (uint r = 0u; r < rem; ++r) {
    const uint pos = base + r;
    tail_buf[size_t(r) * 128u + size_t(tid)] = (pos < p.tail_len)
        ? prev[pos]
        : raw_k_idx[size_t(pos - p.tail_len) * 128u + size_t(tid)];
  }
}

// 1-launch direct Quest super-page builder matching `kernels_qsa_pool.cpp:58`:
// `[k_min(128) | k_max(128) | r_max_rope(32) * 1.004f]` over `page_blk` (16) pooled blocks.
// Zero `INFINITY` / `-INFINITY` (initializes directly from `b == 0`!).
// Grid: {ceil(n_pages / 4), 1, 1}, TG: {128, 1, 1} (4 SGs, 1 page per SG).
kernel void oxil_q4_qsa_build_quest_pages(
    const device OxilActT* k_pool [[buffer(0)]],
    device OxilActT* quest_out [[buffer(1)]],
    constant Q4QsaPoolPrefillParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint lp = tgp.x * 4u + sg;
  if (lp >= p.n_pages || p.page_blk == 0u) return;
  const uint page = p.start_page + lp;
  const size_t blk0 = size_t(page) * size_t(p.page_blk);

  const device OxilActT* kp0 = k_pool + blk0 * 128u;
  float mn0 = act_ld(kp0[lane]), mn1 = act_ld(kp0[lane + 32u]);
  float mn2 = act_ld(kp0[lane + 64u]), mn3 = act_ld(kp0[lane + 96u]);
  float mx0 = mn0, mx1 = mn1, mx2 = mn2, mx3 = mn3;
  float rmax = metal::sqrt(mn0 * mn0 + mn1 * mn1);

  for (uint b = 1u; b < p.page_blk; ++b) {
    const device OxilActT* kp = k_pool + (blk0 + size_t(b)) * 128u;
    const float v0 = act_ld(kp[lane]);
    const float v1 = act_ld(kp[lane + 32u]);
    const float v2 = act_ld(kp[lane + 64u]);
    const float v3 = act_ld(kp[lane + 96u]);
    mn0 = metal::min(mn0, v0); mx0 = metal::max(mx0, v0);
    mn1 = metal::min(mn1, v1); mx1 = metal::max(mx1, v1);
    mn2 = metal::min(mn2, v2); mx2 = metal::max(mx2, v2);
    mn3 = metal::min(mn3, v3); mx3 = metal::max(mx3, v3);
    const float rad = metal::sqrt(v0 * v0 + v1 * v1);
    if (rad > rmax) rmax = rad;
  }

  device OxilActT* dst = quest_out + size_t(page) * 288u;
  dst[lane] = act_st(mn0);
  dst[lane + 32u] = act_st(mn1);
  dst[lane + 64u] = act_st(mn2);
  dst[lane + 96u] = act_st(mn3);
  dst[128u + lane] = act_st(mx0);
  dst[128u + lane + 32u] = act_st(mx1);
  dst[128u + lane + 64u] = act_st(mx2);
  dst[128u + lane + 96u] = act_st(mx3);
  dst[256u + lane] = act_st(rmax * 1.004f);
}

struct Q4QsaPrefillAttnParams {
  uint L;
  uint NQ;
  uint NKV;
  uint D;
  uint kv_cap;
  int past_len;
  float scale;
  uint fused_w;
};

inline void qsa_pre_stage_dense16(
    const device OxilActT* kv_head, int k0, int max_end,
    threadgroup OxilQsaPreMmaT* kv_s, uint tid) {
  constexpr uint KV_STRIDE = 264u;
  // 512 threads load 16 tokens x 32 chunks of 8 elements (8 elems/thread)!
  const uint tok = tid >> 5u;
  const uint sub8 = (tid & 31u) * 8u;
  const int tpos = k0 + int(tok);
  threadgroup OxilQsaPreMmaT* dst = kv_s + tok * KV_STRIDE + sub8;
  if (tpos < max_end) {
    const device OxilActT* src = kv_head + size_t(tpos) * 256u + size_t(sub8);
#if OXIL_QSA_PRE_MATCH
    *reinterpret_cast<threadgroup uint4*>(dst) = *reinterpret_cast<const device uint4*>(src);
#else
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) dst[i] = qsa_pre_st(act_ld(src[i]));
#endif
  } else {
    threadgroup vec<OxilQsaPreMmaT, 4>* d4 = reinterpret_cast<threadgroup vec<OxilQsaPreMmaT, 4>*>(dst);
    d4[0] = vec<OxilQsaPreMmaT, 4>(OxilQsaPreMmaT(0.0f));
    d4[1] = vec<OxilQsaPreMmaT, 4>(OxilQsaPreMmaT(0.0f));
  }
}

inline void qsa_pre_stage_tq4_16(
    const device uint8_t* codes_head, const device half* scales_head,
    int k0, int max_end, threadgroup OxilQsaPreMmaT* kv_s, uint tid, half my_c) {
  constexpr uint KV_STRIDE = 264u;
  // First 4 SGs (tid < 128, all 32 lanes of each SG live!) dequant 16 tokens x 8 sub-blocks of 32 dims!
  if (tid >= 128u) return;
  const uint tok = tid >> 3u;
  const uint sub = tid & 7u;
  const int tpos = k0 + int(tok);
  const bool valid = (tpos < max_end);
  const uint4 packed = valid
      ? *reinterpret_cast<const device uint4*>(codes_head + size_t(tpos) * 128u + size_t(sub) * 16u)
      : uint4(0u);
  const half2 sc2 = valid ? half2(scales_head[size_t(tpos) * 4u + size_t(sub >> 1u)]) : half2(0.0h);
  threadgroup OxilQsaPreMmaT* dst = kv_s + tok * KV_STRIDE + sub * 32u;
  const uint words[4] = {packed.x, packed.y, packed.z, packed.w};
#if !OXIL_QSA_PRE_BF16
  threadgroup half2* d2 = reinterpret_cast<threadgroup half2*>(dst);
#pragma unroll
  for (uint w = 0u; w < 4u; ++w) {
    const uint u = words[w];
    const uint b0 = u & 0xFFu, b1 = (u >> 8u) & 0xFFu, b2 = (u >> 16u) & 0xFFu, b3 = u >> 24u;
    d2[w * 4u + 0u] = half2(simd_shuffle(my_c, b0 & 0x0Fu), simd_shuffle(my_c, b0 >> 4u)) * sc2;
    d2[w * 4u + 1u] = half2(simd_shuffle(my_c, b1 & 0x0Fu), simd_shuffle(my_c, b1 >> 4u)) * sc2;
    d2[w * 4u + 2u] = half2(simd_shuffle(my_c, b2 & 0x0Fu), simd_shuffle(my_c, b2 >> 4u)) * sc2;
    d2[w * 4u + 3u] = half2(simd_shuffle(my_c, b3 & 0x0Fu), simd_shuffle(my_c, b3 >> 4u)) * sc2;
  }
#else
  threadgroup bfloat2* d2 = reinterpret_cast<threadgroup bfloat2*>(dst);
#pragma unroll
  for (uint w = 0u; w < 4u; ++w) {
    const uint u = words[w];
    const uint b0 = u & 0xFFu, b1 = (u >> 8u) & 0xFFu, b2 = (u >> 16u) & 0xFFu, b3 = u >> 24u;
    d2[w * 4u + 0u] = bfloat2(half2(simd_shuffle(my_c, b0 & 0x0Fu), simd_shuffle(my_c, b0 >> 4u)) * sc2);
    d2[w * 4u + 1u] = bfloat2(half2(simd_shuffle(my_c, b1 & 0x0Fu), simd_shuffle(my_c, b1 >> 4u)) * sc2);
    d2[w * 4u + 2u] = bfloat2(half2(simd_shuffle(my_c, b2 & 0x0Fu), simd_shuffle(my_c, b2 >> 4u)) * sc2);
    d2[w * 4u + 3u] = bfloat2(half2(simd_shuffle(my_c, b3 & 0x0Fu), simd_shuffle(my_c, b3 >> 4u)) * sc2);
  }
#endif
}

template <bool IS_TQ4>
inline void qsa_attn_prefill_impl(
    const device OxilActT* q,
    const device uint8_t* k_main,
    const device half* k_sc,
    const device uint8_t* v_main,
    const device half* v_sc,
    const device OxilActT* fused,
    device OxilActT* out_gated,
    constant Q4QsaPrefillAttnParams& p,
    threadgroup OxilQsaPreMmaT* kv_s,
    threadgroup float* s_sg,
    threadgroup OxilQsaPreMmaT* p_s,
    threadgroup float* diag_m,
    threadgroup float* row_m,
    threadgroup float* row_l,
    threadgroup atomic_uint* need_rescale,
    uint3 tgp, uint sg, uint lane) {
  constexpr uint D_FIX = 256u;
  constexpr uint KV_STRIDE = 264u;
  constexpr uint BK = 16u;

  const uint kv_h = tgp.y;
  const uint tok0 = tgp.z * 4u;
  if (kv_h >= p.NKV || tok0 >= p.L) return;
  const uint tid = sg * 32u + lane;
  const uint sg_q = sg >> 2u;    // 0..3 (which of the 4 Q-tokens)
  const uint sg_d = sg & 3u;     // 0..3 (which 64-dim quarter of D=256)
  const uint q_idx = tok0 + sg_q;
  const bool q_ok = (q_idx < p.L);
  const int q_end = p.past_len + int(q_idx) + 1;
  const int max_q_end = p.past_len + int(metal::min(tok0 + 4u, p.L));

  const half my_c = kQ4PreTq4CentroidsH[lane & 15u];
  if (tid < 256u) diag_m[tid] = 0.0f;
  if (tid < 32u) { row_m[tid] = -1e30f; row_l[tid] = 0.0f; }

  // Stage 2 Q-tokens at a time into kv_s (16 x 264) and load into q_mat[8] registers.
  OxilQsaPreSgm q_mat[8];
  simdgroup_float8x8 o_mat[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint g0 = sg_d * 64u + lane * 2u;
  for (uint grp = 0u; grp < 2u; ++grp) {
    const uint q_lo = grp * 2u;
    const bool in_grp = (sg_q >= q_lo && sg_q < q_lo + 2u);
    if (in_grp) {
      const uint loc = sg_q - q_lo;
      for (uint r = 0u; r < 8u; ++r) {
        if (q_ok) {
          const uint q_h = kv_h * 8u + r;
          const device OxilActT* qp = q + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * D_FIX;
          float qa = act_ld(qp[g0]);
          float qb = act_ld(qp[g0 + 1u]);
          if (IS_TQ4) {
            qa *= q4_tq4_sign(g0);
            qb *= q4_tq4_sign(g0 + 1u);
            q4_fwht64(qa, qb, lane);
          }
          kv_s[(loc * 8u + r) * KV_STRIDE + g0] = qsa_pre_st(qa);
          kv_s[(loc * 8u + r) * KV_STRIDE + g0 + 1u] = qsa_pre_st(qb);
        } else {
          kv_s[(loc * 8u + r) * KV_STRIDE + g0] = OxilQsaPreMmaT(0.0f);
          kv_s[(loc * 8u + r) * KV_STRIDE + g0 + 1u] = OxilQsaPreMmaT(0.0f);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (in_grp) {
      const uint loc = sg_q - q_lo;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        simdgroup_load(q_mat[c], kv_s + (loc * 8u) * KV_STRIDE + sg_d * 64u + uint(c) * 8u, KV_STRIDE);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const device OxilActT* kd_h = reinterpret_cast<const device OxilActT*>(k_main) + size_t(kv_h) * size_t(p.kv_cap) * D_FIX;
  const device OxilActT* vd_h = reinterpret_cast<const device OxilActT*>(v_main) + size_t(kv_h) * size_t(p.kv_cap) * D_FIX;
  const device uint8_t* kc_h = k_main + size_t(kv_h) * size_t(p.kv_cap) * 128u;
  const device half* ks_h = k_sc + size_t(kv_h) * size_t(p.kv_cap) * 4u;
  const device uint8_t* vc_h = v_main + size_t(kv_h) * size_t(p.kv_cap) * 128u;
  const device half* vs_h = v_sc + size_t(kv_h) * size_t(p.kv_cap) * 4u;

  const uint local_tid = sg_d * 32u + lane;
  const uint sm_r = local_tid >> 4u;
  const uint sm_t = local_tid & 15u;

  for (int k0 = 0; k0 < max_q_end; k0 += 16) {
    if (tid < 4u) atomic_store_explicit(&need_rescale[tid], 0u, memory_order_relaxed);
    if (IS_TQ4) {
      qsa_pre_stage_tq4_16(kc_h, ks_h, k0, max_q_end, kv_s, tid, my_c);
    } else {
      qsa_pre_stage_dense16(kd_h, k0, max_q_end, kv_s, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilQsaPreSgm k_lo, k_hi;
      simdgroup_load(k_lo, kv_s + sg_d * 64u + uint(c) * 8u, KV_STRIDE, ulong2(0, 0), true);
      simdgroup_load(k_hi, kv_s + 8u * KV_STRIDE + sg_d * 64u + uint(c) * 8u, KV_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s0, q_mat[c], k_lo, s0);
      simdgroup_multiply_accumulate(s1, q_mat[c], k_hi, s1);
    }
    threadgroup float* my_ssg = s_sg + (sg_q * 4u + sg_d) * 128u;
    simdgroup_store(s0, my_ssg, BK);
    simdgroup_store(s1, my_ssg + 8u, BK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel softmax across all 4 Q-tokens (128 threads/Q-token = 8 heads x 16 KV positions!).
    const bool valid = q_ok && (k0 + int(sm_t) < q_end);
    float sc = -1e30f;
    if (valid) {
      const uint base_s = sg_q * 512u + sm_r * BK + sm_t;
      sc = (s_sg[base_s] + s_sg[base_s + 128u] + s_sg[base_s + 256u] + s_sg[base_s + 384u]) * p.scale;
    }
    float tmax = sc;
    tmax = metal::max(tmax, simd_shuffle_xor(tmax, 8));
    tmax = metal::max(tmax, simd_shuffle_xor(tmax, 4));
    tmax = metal::max(tmax, simd_shuffle_xor(tmax, 2));
    tmax = metal::max(tmax, simd_shuffle_xor(tmax, 1));
    const uint rm_idx = sg_q * 8u + sm_r;
    const float old_m = row_m[rm_idx];
    const bool had_prev = (old_m > -1e29f);
    const bool any_valid = (tmax > -1e29f);
    const float new_m = any_valid ? (had_prev ? metal::max(old_m, tmax) : tmax) : old_m;
    const float alpha = (!any_valid)
        ? 1.0f
        : (had_prev ? ((new_m > old_m) ? metal::fast::exp(old_m - new_m) : 1.0f) : 0.0f);
    const float pv = valid ? metal::fast::exp(sc - new_m) : 0.0f;
#if !OXIL_QSA_PRE_BF16
    const OxilQsaPreMmaT ph = OxilQsaPreMmaT(pv * 1024.0f);
#else
    const OxilQsaPreMmaT ph = OxilQsaPreMmaT(pv);
#endif
    float tsum = float(ph);
    tsum += simd_shuffle_xor(tsum, 8);
    tsum += simd_shuffle_xor(tsum, 4);
    tsum += simd_shuffle_xor(tsum, 2);
    tsum += simd_shuffle_xor(tsum, 1);
    p_s[sg_q * 128u + sm_r * BK + sm_t] = ph;
    if (sm_t == 0u) {
      if (any_valid && had_prev && new_m > old_m) {
        atomic_store_explicit(&need_rescale[sg_q], 1u, memory_order_relaxed);
      }
      diag_m[sg_q * 64u + sm_r * 8u + sm_r] = alpha;
      row_m[rm_idx] = new_m;
      row_l[rm_idx] = row_l[rm_idx] * alpha + tsum;
    }

    if (IS_TQ4) {
      qsa_pre_stage_tq4_16(vc_h, vs_h, k0, max_q_end, kv_s, tid, my_c);
    } else {
      qsa_pre_stage_dense16(vd_h, k0, max_q_end, kv_s, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&need_rescale[sg_q], memory_order_relaxed) != 0u) {
      simdgroup_float8x8 a_diag;
      simdgroup_load(a_diag, diag_m + sg_q * 64u, 8u);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        simdgroup_float8x8 scaled;
        simdgroup_multiply(scaled, a_diag, o_mat[c]);
        o_mat[c] = scaled;
      }
    }
    OxilQsaPreSgm p0, p1;
    simdgroup_load(p0, p_s + sg_q * 128u, BK);
    simdgroup_load(p1, p_s + sg_q * 128u + 8u, BK);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilQsaPreSgm v0, v1;
      simdgroup_load(v0, kv_s + sg_d * 64u + uint(c) * 8u, KV_STRIDE);
      simdgroup_load(v1, kv_s + 8u * KV_STRIDE + sg_d * 64u + uint(c) * 8u, KV_STRIDE);
      simdgroup_multiply_accumulate(o_mat[c], p0, v0, o_mat[c]);
      simdgroup_multiply_accumulate(o_mat[c], p1, v1, o_mat[c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 4-pass epilogue reusing `s_sg` (8192 B = 8 heads x 256 floats exact!) + fused sigmoid(q_gate).
  threadgroup float* out_s = s_sg;
  for (uint ep = 0u; ep < 4u; ++ep) {
    if (sg_q == ep && q_ok) {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        simdgroup_store(o_mat[c], out_s + sg_d * 64u + uint(c) * 8u, D_FIX);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_q == ep && q_ok) {
      for (uint r = 0u; r < 8u; ++r) {
        const uint q_h = kv_h * 8u + r;
        const float lv = row_l[ep * 8u + r];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        device OxilActT* op = out_gated + (size_t(q_idx) * size_t(p.NQ) + size_t(q_h)) * D_FIX;
        const device OxilActT* gp = fused + size_t(q_idx) * size_t(p.fused_w) + size_t(q_h) * (2u * D_FIX) + D_FIX;
        float a = out_s[r * D_FIX + g0] * inv_l;
        float bb = out_s[r * D_FIX + g0 + 1u] * inv_l;
        if (IS_TQ4) {
          q4_fwht64(a, bb, lane);
          a *= q4_tq4_sign(g0);
          bb *= q4_tq4_sign(g0 + 1u);
        }
        const float r0 = act_ld(act_st(a));
        const float r1 = act_ld(act_st(bb));
        const float s0 = act_ld(act_st(oxil_sigmoid(act_ld(gp[g0]))));
        const float s1 = act_ld(act_st(oxil_sigmoid(act_ld(gp[g0 + 1u]))));
        op[g0] = act_st(r0 * s0);
        op[g0 + 1u] = act_st(r1 * s1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Tiled dense BF16/F16 QSA FlashAttention prefill (BQ_tok=4 -> 32 Q rows, BKV=16, D=256, GQA=8).
// Grid: {1, NKV, ceil(L / 4)}, TG: {512, 1, 1}.
kernel void oxil_q4_qsa_attn_prefill_dense(
    const device OxilActT* q [[buffer(0)]],
    const device uint8_t* k_main [[buffer(1)]],
    const device uint8_t* v_main [[buffer(2)]],
    const device OxilActT* fused [[buffer(3)]],
    device OxilActT* out_gated [[buffer(4)]],
    constant Q4QsaPrefillAttnParams& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup OxilQsaPreMmaT kv_s[16u * 264u];
  alignas(16) threadgroup float s_sg[4u * 4u * 8u * 16u];
  alignas(16) threadgroup OxilQsaPreMmaT p_s[4u * 8u * 16u];
  alignas(16) threadgroup float diag_m[4u * 64u];
  threadgroup float row_m[32u];
  threadgroup float row_l[32u];
  threadgroup atomic_uint need_rescale[4u];
  qsa_attn_prefill_impl<false>(
      q, k_main, nullptr, v_main, nullptr, fused, out_gated, p,
      kv_s, s_sg, p_s, diag_m, row_m, row_l, need_rescale, tgp, sg, lane);
}

// Tiled Hadamard Block-H64 TQ4 QSA FlashAttention prefill (BQ_tok=4 -> 32 Q rows, BKV=16, D=256, GQA=8).
// Grid: {1, NKV, ceil(L / 4)}, TG: {512, 1, 1}.
kernel void oxil_q4_qsa_attn_prefill_tq4(
    const device OxilActT* q [[buffer(0)]],
    const device uint8_t* k_codes [[buffer(1)]],
    const device half* k_scales [[buffer(2)]],
    const device uint8_t* v_codes [[buffer(3)]],
    const device half* v_scales [[buffer(4)]],
    const device OxilActT* fused [[buffer(5)]],
    device OxilActT* out_gated [[buffer(6)]],
    constant Q4QsaPrefillAttnParams& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup OxilQsaPreMmaT kv_s[16u * 264u];
  alignas(16) threadgroup float s_sg[4u * 4u * 8u * 16u];
  alignas(16) threadgroup OxilQsaPreMmaT p_s[4u * 8u * 16u];
  alignas(16) threadgroup float diag_m[4u * 64u];
  threadgroup float row_m[32u];
  threadgroup float row_l[32u];
  threadgroup atomic_uint need_rescale[4u];
  qsa_attn_prefill_impl<true>(
      q, k_codes, k_scales, v_codes, v_scales, fused, out_gated, p,
      kv_s, s_sg, p_s, diag_m, row_m, row_l, need_rescale, tgp, sg, lane);
}
)";
  return src;
}

}  // namespace oxil::metal
