#pragma once

#include "qwen4_qsa_prep.hpp"

#include <string>

namespace oxil::metal {

// Clean-room direct Metal GQA=8 QSA attention kernels:
//  - `oxil_q4_qsa_attn_tq4_p1`: 16-token (4-block) MMA FlashAttention for Hadamard TQ4 GQA=8
//    (TG=128, 4 SGs, cooperative 1x uint4 LUT dequant shared across all 8 Q heads, 16-tok block softmax).
//  - `oxil_q4_qsa_attn_dense_gqa8_p1`: 16-token (4-block) MMA FlashAttention for BF16/F16 GQA=8.
//  - `oxil_q4_qsa_attn_dense_p1`: Generic BF16/F16 KV GQA attention fallback (any GQA, D<=256).
//  - `oxil_q4_qsa_attn_p2`: Split-K FlashAttention merge + optional inverse FWHT-64 + fused gate.
inline std::string build_qwen4_qsa_attn_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += build_qwen4_tq4_helpers();
  src += R"(
constant half kQ4Tq4CentroidsH[16] = {
    -2.7325896h, -2.0690172h, -1.6180464h, -1.2562312h,
    -0.9423405h, -0.6567591h, -0.3880483h, -0.1283950h,
     0.1283950h,  0.3880483h,  0.6567591h,  0.9423405h,
     1.2562312h,  1.6180464h,  2.0690172h,  2.7325896h,
};
)";
  if (!act_is_f16 && use_bf16_hw) {
    src += R"(
#define OXIL_QSA_MMA_BF16 1
#define OXIL_QSA_ACT_MATCHES_MMA 1
using OxilQsaMmaT = bfloat;
using OxilQsaSgm = simdgroup_bfloat8x8;
inline bfloat qsa_mma_st(float v) { return bfloat(v); }
)";
  } else {
    src += std::string("#define OXIL_QSA_MMA_BF16 0\n#define OXIL_QSA_ACT_MATCHES_MMA ")
        + (act_is_f16 ? "1\n" : "0\n");
    src += R"(
using OxilQsaMmaT = half;
using OxilQsaSgm = simdgroup_half8x8;
inline half qsa_mma_st(float v) { return half(metal::clamp(v, -65504.0f, 65504.0f)); }
)";
  }
  src += R"(
struct Q4QsaAttnParams {
  uint L;
  uint NQ;
  uint NKV;
  uint D;
  uint kv_cap;
  int past_len;
  uint is_tree;
  int compress;
  int k_sel;
  int has_sparse;
  int splits;
  float scale;
  uint is_tq4;
  uint fused_w;
  uint pad0;
  uint pad1;
  uint ancestor_mask_packed[8];
};

inline bool qsa_tree_vis(constant Q4QsaAttnParams& p, uint q_idx, int tpos) {
  if (tpos < p.past_len) return true;
  const uint rel = uint(tpos - p.past_len);
  if (rel >= p.L) return false;
  const uint mask = (p.ancestor_mask_packed[q_idx >> 1u] >> ((q_idx & 1u) * 16u)) & 0xFFFFu;
  return ((mask >> rel) & 1u) != 0u;
}

inline void qsa_mma_tq4_stage_kv_pos(
    const device uint8_t* codes_head,
    const device half* scales_head,
    int tpos,
    threadgroup OxilQsaMmaT* kv_s,
    uint tid,
    half my_c) {
  constexpr uint KV_STRIDE = 264u;
  const uint tok = tid >> 3u;
  const uint sub = tid & 7u;
  threadgroup OxilQsaMmaT* dst = kv_s + tok * KV_STRIDE + sub * 32u;
  // Keep ALL 32 lanes active during `simd_shuffle(my_c, ...)` so tail `tpos < 0` lanes stay live!
  const uint4 packed = (tpos >= 0)
      ? *reinterpret_cast<const device uint4*>(codes_head + size_t(tpos) * 128u + size_t(sub) * 16u)
      : uint4(0u);
  const half2 sc2 = (tpos >= 0)
      ? half2(scales_head[size_t(tpos) * 4u + size_t(sub >> 1u)])
      : half2(0.0h);
  const uint words[4] = {packed.x, packed.y, packed.z, packed.w};
#if !OXIL_QSA_MMA_BF16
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

inline void qsa_mma_dense_stage_kv_pos(
    const device OxilActT* kv_head,
    int tpos,
    threadgroup OxilQsaMmaT* kv_s,
    uint tid) {
  constexpr uint KV_STRIDE = 264u;
  const uint tok = tid >> 3u;
  const uint sub = tid & 7u;
  threadgroup OxilQsaMmaT* dst = kv_s + tok * KV_STRIDE + sub * 32u;
  if (tpos >= 0) {
    const device OxilActT* src = kv_head + size_t(tpos) * 256u + size_t(sub) * 32u;
#if OXIL_QSA_ACT_MATCHES_MMA
    const device uint4* s4 = reinterpret_cast<const device uint4*>(src);
    threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
    d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
#else
#pragma unroll
    for (uint i = 0u; i < 32u; ++i) dst[i] = qsa_mma_st(act_ld(src[i]));
#endif
  } else {
    threadgroup vec<OxilQsaMmaT, 4>* d4 = reinterpret_cast<threadgroup vec<OxilQsaMmaT, 4>*>(dst);
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) d4[i] = vec<OxilQsaMmaT, 4>(OxilQsaMmaT(0.0f));
  }
}

inline void qsa_mma_qk_softmax(
    thread const OxilQsaSgm (&q_mat)[8],
    const threadgroup OxilQsaMmaT* kv_s,
    const threadgroup int* tile_pos,
    threadgroup float* s_sg,
    threadgroup OxilQsaMmaT* p_s,
    threadgroup float* diag_m,
    threadgroup float* row_m,
    threadgroup float* row_l,
    threadgroup atomic_uint* need_rescale,
    float scale,
    uint sg,
    uint tid) {
  constexpr uint KV_STRIDE = 264u;
  constexpr uint BK = 16u;
  simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    OxilQsaSgm k0, k1;
    simdgroup_load(k0, kv_s + sg * 64u + uint(c) * 8u, KV_STRIDE, ulong2(0, 0), true);
    simdgroup_load(k1, kv_s + 8u * KV_STRIDE + sg * 64u + uint(c) * 8u, KV_STRIDE, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(s0, q_mat[c], k0, s0);
    simdgroup_multiply_accumulate(s1, q_mat[c], k1, s1);
  }
  simdgroup_store(s0, s_sg + sg * 128u, BK);
  simdgroup_store(s1, s_sg + sg * 128u + 8u, BK);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint r = tid >> 4u;
  const uint t = tid & 15u;
  const bool valid = (tile_pos[t] >= 0);
  float sc = -1e30f;
  if (valid) {
    const uint idx = r * BK + t;
    sc = (s_sg[idx] + s_sg[128u + idx] + s_sg[256u + idx] + s_sg[384u + idx]) * scale;
  }
  float tmax = sc;
  tmax = metal::max(tmax, simd_shuffle_xor(tmax, 8));
  tmax = metal::max(tmax, simd_shuffle_xor(tmax, 4));
  tmax = metal::max(tmax, simd_shuffle_xor(tmax, 2));
  tmax = metal::max(tmax, simd_shuffle_xor(tmax, 1));
  const float old_m = row_m[r];
  const bool had_prev = (old_m > -1e29f);
  const bool any_valid = (tmax > -1e29f);
  const float new_m = any_valid ? (had_prev ? metal::max(old_m, tmax) : tmax) : old_m;
  const float alpha = (!any_valid)
      ? 1.0f
      : (had_prev ? ((new_m > old_m) ? metal::fast::exp(old_m - new_m) : 1.0f) : 0.0f);
  const float pv = valid ? metal::fast::exp(sc - new_m) : 0.0f;
#if !OXIL_QSA_MMA_BF16
  // Scale softmax weights by exact 2^10 before half cast so Apple7/8 FTZ never zeroes [6e-8, 6e-5]
  // long-context attention tails (exact 1024x cancels identically in both `o_mat/row_l` and `p2`).
  const OxilQsaMmaT ph = OxilQsaMmaT(pv * 1024.0f);
#else
  const OxilQsaMmaT ph = OxilQsaMmaT(pv);
#endif
  float tsum = float(ph);
  tsum += simd_shuffle_xor(tsum, 8);
  tsum += simd_shuffle_xor(tsum, 4);
  tsum += simd_shuffle_xor(tsum, 2);
  tsum += simd_shuffle_xor(tsum, 1);
  p_s[r * BK + t] = ph;
  if (t == 0u) {
    if (any_valid && had_prev && new_m > old_m) {
      atomic_store_explicit(need_rescale, 1u, memory_order_relaxed);
    }
    diag_m[r * 8u + r] = alpha;
    row_m[r] = new_m;
    row_l[r] = row_l[r] * alpha + tsum;
  }
}

inline void qsa_mma_pv_accum(
    thread simdgroup_float8x8 (&o_mat)[8],
    const threadgroup OxilQsaMmaT* p_s,
    const threadgroup OxilQsaMmaT* kv_s,
    const threadgroup float* diag_m,
    const threadgroup atomic_uint* need_rescale,
    uint sg) {
  constexpr uint KV_STRIDE = 264u;
  constexpr uint BK = 16u;
  OxilQsaSgm p0, p1;
  simdgroup_load(p0, p_s, BK);
  simdgroup_load(p1, p_s + 8u, BK);
  if (atomic_load_explicit(need_rescale, memory_order_relaxed) != 0u) {
    simdgroup_float8x8 a_diag;
    simdgroup_load(a_diag, diag_m, 8);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      simdgroup_float8x8 scaled;
      simdgroup_multiply(scaled, a_diag, o_mat[c]);
      o_mat[c] = scaled;
    }
  }
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    OxilQsaSgm v0, v1;
    simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, KV_STRIDE);
    simdgroup_load(v1, kv_s + 8u * KV_STRIDE + sg * 64u + uint(c) * 8u, KV_STRIDE);
    simdgroup_multiply_accumulate(o_mat[c], p0, v0, o_mat[c]);
    simdgroup_multiply_accumulate(o_mat[c], p1, v1, o_mat[c]);
  }
}

// Pass 1 (or single-pass when splits == 1): 16-token MMA Hadamard-domain TQ4 GQA=8 (D=256, C=4).
// Grid: {1, NKV, L * splits}, TG: {128, 1, 1} (4 SGs, 10.6 KB SRAM).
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
  constexpr int C_TOK = 128;
  constexpr int NB = 4;
  constexpr int COMPRESS = 4;

  const uint kv_h = tgp.y;
  const uint q_sp = tgp.z;
  const uint q_idx = q_sp / uint(p.splits);
  const uint sp = q_sp % uint(p.splits);
  const uint tid = sg * 32u + lane;
  const bool has_fork = (p.is_tree != 0u);

  constexpr uint KV_STRIDE = 264u;
  alignas(16) threadgroup OxilQsaMmaT kv_s[2u][16u * KV_STRIDE];
  alignas(16) threadgroup float s_sg[4u * 8u * 16u];
  alignas(16) threadgroup OxilQsaMmaT p_s[2u][8u * 16u];
  alignas(16) threadgroup float diag_m[2u][64];
  threadgroup float row_m[8];
  threadgroup float row_l[8];
  threadgroup int tile_pos[2u][16];
  threadgroup atomic_uint need_rescale[2u];

  const half my_c = kQ4Tq4CentroidsH[lane & 15u];
  if (tid < 64u) { diag_m[0][tid] = 0.0f; diag_m[1][tid] = 0.0f; }
  if (tid < 8u) { row_m[tid] = -1e30f; row_l[tid] = 0.0f; }
  for (uint r = 0u; r < 8u; ++r) {
    const uint q_h = kv_h * 8u + r;
    const device OxilActT* qp = q + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(D_FIX);
    const uint g0 = sg * 64u + lane * 2u;
    float qa = act_ld(qp[g0]) * q4_tq4_sign(g0);
    float qb = act_ld(qp[g0 + 1u]) * q4_tq4_sign(g0 + 1u);
    q4_fwht64(qa, qb, lane);
    kv_s[0][r * KV_STRIDE + g0] = qsa_mma_st(qa);
    kv_s[0][r * KV_STRIDE + g0 + 1u] = qsa_mma_st(qb);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  OxilQsaSgm q_mat[8];
  simdgroup_float8x8 o_mat[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    simdgroup_load(q_mat[c], kv_s[0] + sg * 64u + uint(c) * 8u, KV_STRIDE);
    o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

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

  const uint my_tok = tid >> 3u;
  const uint my_sub = tid & 7u;
  uint slot_i = 0u;
  for (int bi0 = b_start; bi0 < b_end; bi0 += 4) {
    const int bi = bi0 + int(my_tok >> 2u);
    int my_tpos = -1;
    if (bi < b_end) {
      const int blk = (p.has_sparse != 0) ? top_blocks[blk_base + size_t(bi)] : bi;
      if (blk >= 0 && blk < complete_blks) {
        const int cand = blk * COMPRESS + int(my_tok & 3u);
        if (!has_fork || qsa_tree_vis(p, q_idx, cand)) my_tpos = cand;
      }
    }
    if (my_sub == 0u) tile_pos[slot_i][my_tok] = my_tpos;
    if (tid == 0u) atomic_store_explicit(&need_rescale[slot_i], 0u, memory_order_relaxed);
    qsa_mma_tq4_stage_kv_pos(kc_head, ks_head, my_tpos, kv_s[0], tid, my_c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_mma_qk_softmax(q_mat, kv_s[0], tile_pos[slot_i], s_sg, p_s[slot_i], diag_m[slot_i], row_m, row_l, &need_rescale[slot_i], p.scale, sg, tid);
    qsa_mma_tq4_stage_kv_pos(vc_head, vs_head, my_tpos, kv_s[1], tid, my_c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_mma_pv_accum(o_mat, p_s[slot_i], kv_s[1], diag_m[slot_i], &need_rescale[slot_i], sg);
    slot_i ^= 1u;
  }

  if (int(sp) == p.splits - 1) {
    const int tail_start = complete_blks * COMPRESS;
    const int tail_len = q_end - tail_start;
    for (int t_off = 0; t_off < tail_len; t_off += 16) {
      const int cand = tail_start + t_off + int(my_tok);
      const int my_tpos = (cand < q_end && (!has_fork || qsa_tree_vis(p, q_idx, cand))) ? cand : -1;
      if (my_sub == 0u) tile_pos[slot_i][my_tok] = my_tpos;
      if (tid == 0u) atomic_store_explicit(&need_rescale[slot_i], 0u, memory_order_relaxed);
      qsa_mma_tq4_stage_kv_pos(kc_head, ks_head, my_tpos, kv_s[0], tid, my_c);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      qsa_mma_qk_softmax(q_mat, kv_s[0], tile_pos[slot_i], s_sg, p_s[slot_i], diag_m[slot_i], row_m, row_l, &need_rescale[slot_i], p.scale, sg, tid);
      qsa_mma_tq4_stage_kv_pos(vc_head, vs_head, my_tpos, kv_s[1], tid, my_c);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      qsa_mma_pv_accum(o_mat, p_s[slot_i], kv_s[1], diag_m[slot_i], &need_rescale[slot_i], sg);
      slot_i ^= 1u;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(kv_s[0]);
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    simdgroup_store(o_mat[c], out_s + sg * 64u + uint(c) * 8u, 256u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint g0 = sg * 64u + lane * 2u;
  for (uint r = 0u; r < 8u; ++r) {
    const uint q_h = kv_h * 8u + r;
    if (p.splits == 1) {
      const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
      device OxilActT* op = (p.fused_w > 0u)
          ? (out_direct + (size_t(q_idx) * size_t(p.NQ) + size_t(q_h)) * size_t(D_FIX))
          : (out_direct + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(D_FIX));
      const device OxilActT* gp_base = (p.fused_w > 0u)
          ? (fused + size_t(q_idx) * size_t(p.fused_w) + size_t(q_h) * size_t(2u * D_FIX) + size_t(D_FIX))
          : nullptr;
      float a = out_s[r * 256u + g0] * inv_l;
      float bb = out_s[r * 256u + g0 + 1u] * inv_l;
      q4_fwht64(a, bb, lane);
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
    } else {
      const size_t slot = (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(p.splits) + size_t(sp);
      device float* po = part_o + slot * size_t(D_FIX);
      po[g0] = out_s[r * 256u + g0];
      po[g0 + 1u] = out_s[r * 256u + g0 + 1u];
      if (tid == 0u) { part_m[slot] = row_m[r]; part_l[slot] = row_l[r]; }
    }
  }
}

// Pass 1 (or single-pass when splits == 1): 16-token MMA BF16/F16 GQA=8 attention (D=256, C=4).
// Grid: {1, NKV, L * splits}, TG: {128, 1, 1} (4 SGs, 10.6 KB SRAM).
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

  const uint kv_h = tgp.y;
  const uint q_sp = tgp.z;
  const uint q_idx = q_sp / uint(p.splits);
  const uint sp = q_sp % uint(p.splits);
  const uint tid = sg * 32u + lane;
  const bool has_fork = (p.is_tree != 0u);

  constexpr uint KV_STRIDE = 264u;
  alignas(16) threadgroup OxilQsaMmaT kv_s[2u][16u * KV_STRIDE];
  alignas(16) threadgroup float s_sg[4u * 8u * 16u];
  alignas(16) threadgroup OxilQsaMmaT p_s[2u][8u * 16u];
  alignas(16) threadgroup float diag_m[2u][64];
  threadgroup float row_m[8];
  threadgroup float row_l[8];
  threadgroup int tile_pos[2u][16];
  threadgroup atomic_uint need_rescale[2u];

  if (tid < 64u) { diag_m[0][tid] = 0.0f; diag_m[1][tid] = 0.0f; }
  if (tid < 8u) { row_m[tid] = -1e30f; row_l[tid] = 0.0f; }
  const uint g0 = sg * 64u + lane * 2u;
  for (uint r = 0u; r < 8u; ++r) {
    const uint q_h = kv_h * 8u + r;
    const device OxilActT* qp = q + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(D_FIX);
    kv_s[0][r * KV_STRIDE + g0] = qsa_mma_st(act_ld(qp[g0]));
    kv_s[0][r * KV_STRIDE + g0 + 1u] = qsa_mma_st(act_ld(qp[g0 + 1u]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  OxilQsaSgm q_mat[8];
  simdgroup_float8x8 o_mat[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    simdgroup_load(q_mat[c], kv_s[0] + sg * 64u + uint(c) * 8u, KV_STRIDE);
    o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device OxilActT* kh = k_buf + size_t(kv_h) * size_t(p.kv_cap) * size_t(D_FIX);
  const device OxilActT* vh = v_buf + size_t(kv_h) * size_t(p.kv_cap) * size_t(D_FIX);
  const size_t blk_base = size_t(q_idx) * size_t(p.k_sel);
  const int q_end = p.past_len + int(q_idx) + 1;
  const int complete_blks = (p.has_sparse != 0 && has_fork) ? (p.past_len / COMPRESS) : (q_end / COMPRESS);
  const int n_iter = (p.has_sparse != 0) ? p.k_sel : complete_blks;
  const int b_start = (int(sp) * n_iter) / p.splits;
  const int b_end = ((int(sp) + 1) * n_iter) / p.splits;

  const uint my_tok = tid >> 3u;
  const uint my_sub = tid & 7u;
  uint slot_i = 0u;
  for (int bi0 = b_start; bi0 < b_end; bi0 += 4) {
    const int bi = bi0 + int(my_tok >> 2u);
    int my_tpos = -1;
    if (bi < b_end) {
      const int blk = (p.has_sparse != 0) ? top_blocks[blk_base + size_t(bi)] : bi;
      if (blk >= 0 && blk < complete_blks) {
        const int cand = blk * COMPRESS + int(my_tok & 3u);
        if (!has_fork || qsa_tree_vis(p, q_idx, cand)) my_tpos = cand;
      }
    }
    if (my_sub == 0u) tile_pos[slot_i][my_tok] = my_tpos;
    if (tid == 0u) atomic_store_explicit(&need_rescale[slot_i], 0u, memory_order_relaxed);
    qsa_mma_dense_stage_kv_pos(kh, my_tpos, kv_s[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_mma_qk_softmax(q_mat, kv_s[0], tile_pos[slot_i], s_sg, p_s[slot_i], diag_m[slot_i], row_m, row_l, &need_rescale[slot_i], p.scale, sg, tid);
    qsa_mma_dense_stage_kv_pos(vh, my_tpos, kv_s[1], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qsa_mma_pv_accum(o_mat, p_s[slot_i], kv_s[1], diag_m[slot_i], &need_rescale[slot_i], sg);
    slot_i ^= 1u;
  }

  if (int(sp) == p.splits - 1) {
    const int tail_start = complete_blks * COMPRESS;
    const int tail_len = q_end - tail_start;
    for (int t_off = 0; t_off < tail_len; t_off += 16) {
      const int cand = tail_start + t_off + int(my_tok);
      const int my_tpos = (cand < q_end && (!has_fork || qsa_tree_vis(p, q_idx, cand))) ? cand : -1;
      if (my_sub == 0u) tile_pos[slot_i][my_tok] = my_tpos;
      if (tid == 0u) atomic_store_explicit(&need_rescale[slot_i], 0u, memory_order_relaxed);
      qsa_mma_dense_stage_kv_pos(kh, my_tpos, kv_s[0], tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      qsa_mma_qk_softmax(q_mat, kv_s[0], tile_pos[slot_i], s_sg, p_s[slot_i], diag_m[slot_i], row_m, row_l, &need_rescale[slot_i], p.scale, sg, tid);
      qsa_mma_dense_stage_kv_pos(vh, my_tpos, kv_s[1], tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      qsa_mma_pv_accum(o_mat, p_s[slot_i], kv_s[1], diag_m[slot_i], &need_rescale[slot_i], sg);
      slot_i ^= 1u;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(kv_s[0]);
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    simdgroup_store(o_mat[c], out_s + sg * 64u + uint(c) * 8u, 256u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = 0u; r < 8u; ++r) {
    const uint q_h = kv_h * 8u + r;
    if (p.splits == 1) {
      const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
      device OxilActT* op = (p.fused_w > 0u)
          ? (out_direct + (size_t(q_idx) * size_t(p.NQ) + size_t(q_h)) * size_t(D_FIX))
          : (out_direct + (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(D_FIX));
      const device OxilActT* gp_base = (p.fused_w > 0u)
          ? (fused + size_t(q_idx) * size_t(p.fused_w) + size_t(q_h) * size_t(2u * D_FIX) + size_t(D_FIX))
          : nullptr;
      const float r0 = act_ld(act_st(out_s[r * 256u + g0] * inv_l));
      const float r1 = act_ld(act_st(out_s[r * 256u + g0 + 1u] * inv_l));
      if (p.fused_w > 0u) {
        const float s0 = act_ld(act_st(oxil_sigmoid(act_ld(gp_base[g0]))));
        const float s1 = act_ld(act_st(oxil_sigmoid(act_ld(gp_base[g0 + 1u]))));
        op[g0] = act_st(r0 * s0);
        op[g0 + 1u] = act_st(r1 * s1);
      } else {
        op[g0] = act_st(r0);
        op[g0 + 1u] = act_st(r1);
      }
    } else {
      const size_t slot = (size_t(q_h) * size_t(p.L) + size_t(q_idx)) * size_t(p.splits) + size_t(sp);
      device float* po = part_o + slot * size_t(D_FIX);
      po[g0] = out_s[r * 256u + g0];
      po[g0 + 1u] = out_s[r * 256u + g0 + 1u];
      if (tid == 0u) { part_m[slot] = row_m[r]; part_l[slot] = row_l[r]; }
    }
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
  const bool has_fork = (p.is_tree != 0u);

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
    if (!has_fork || qsa_tree_vis(p, q_idx, _ox_tpos)) { \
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
