#pragma once

#include "attn_splits_plan.hpp"
#include "univ_attn_decode_m3.hpp"
#include "univ_attn_prefill.hpp"
#include "univ_kv_q4.hpp"
#include "univ_ops.hpp"

#include <cstdint>
#include <string>

namespace oxil::metal {

// UnivAttnParams::pass_flags bitmask (shared between host Wave 2D and MSL shaders).
inline constexpr std::uint32_t kUnivAttnPassResumes   = 1u << 0u; // Resume (o_acc, m, l) from partial_out/m/l
inline constexpr std::uint32_t kUnivAttnPassPauses    = 1u << 1u; // Pause (o_acc, m, l) into partial_out/m/l
inline constexpr std::uint32_t kUnivAttnFlagGrid1DKvh = 1u << 2u; // 1D KV-head-grouped grid {q_tiles*n_kv, splits, 1}
inline constexpr std::uint32_t kUnivAttnFlagQKvhMajor = 1u << 3u; // q_buf layout is [n_kv, M, gqa, D]

// Pure Metal 3.1/3.2/4.0 Split-K FlashAttention supporting:
// - Arbitrary GQA (`n_q % n_kv == 0`), `head_dim in {64, 128, 256}`
// - Sliding window ring buffer (`is_sliding=1`) AND full causal attention AND tree-mask verify
// - BF16 (`kv_mode=0`), symmetric TQ4 (`kv_mode=1`), and asymmetric `q4_gs32_zpf16` (`kv_mode=2`)
// - Track C1 zero-re-run Lazy-Ref FP16 `exp2` softmax + whole-page fast path + fused `attn_gate`
// - 4 MiB L2 multi-pass prefill + 1-dispatch GPU dynamic Split-K ragged batch decode (`B=1..32`)
inline std::string build_univ_attn_source(bool use_bf16_hw) {
  std::string src = "#include <metal_simdgroup_matrix>\n" + build_univ_common_header(use_bf16_hw);
  src += use_bf16_hw
      ? "using OxilAttnMmaT = bfloat;\nusing OxilAttnSgm = simdgroup_bfloat8x8;\n"
        "constant float kLazyH = 6.0f;\n"
      : "using OxilAttnMmaT = half;\nusing OxilAttnSgm = simdgroup_half8x8;\n"
        "constant float kLazyH = 8.0f;\n";
  src += "constant float kLazyGuard = 14.5f;\n";
  src += build_univ_kv_q4_common();
  src += build_attn_splits_plan_structs();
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
  uint kv_mode;        // 0 = BF16, 1 = TQ4 sym, 2 = q4_gs32_zpf16 asym
  uint num_splits;     // >= 1
  float attn_scale;    // 1.0f / sqrt(head_dim)
  uint pad0;
  // Wave 2A trailing fields (offsets 48..111, total 112 B, 16B aligned):
  uint has_attn_gate;        // 1 = bit-exact sigmoid epilogue from buffer(8) (reduce: buffer(5))
  uint pass_page_begin;      // L2 multi-pass start page (in 32-key pages)
  uint pass_page_end;        // L2 multi-pass end page exclusive (0 = full range)
  uint pass_flags;           // bit0=RESUMES, bit1=PAUSES, bit2=GRID_1D_KVH, bit3=Q_KVH_MAJOR
  uint tree_active;          // 1 = ancestor mask, 2 = gather ancestors in linear order
  uint depth_packed[2];      // 16 x 4-bit tree depths for tok 0..15
  uint tree_mask_packed[8];  // 16 x 16-bit ancestor bitmasks for tok 0..15
  uint pad_end;
};

inline uint univ_tree_depth(constant UnivAttnParams& p, uint tok) {
  return (p.tree_active != 0u && tok < 16u)
      ? ((p.depth_packed[tok >> 3u] >> ((tok & 7u) * 4u)) & 0xFu) : tok;
}

inline bool univ_tree_vis(constant UnivAttnParams& p, uint tok, uint kp) {
  if (kp < p.pos_base) return true;
  const uint rel = kp - p.pos_base;
  if (rel >= p.M || rel >= 16u || tok >= 16u) return false;
  const uint mask = (p.tree_mask_packed[tok >> 1u] >> ((tok & 1u) * 16u)) & 0xFFFFu;
  return ((mask >> rel) & 1u) != 0u;
}

// Keep the same split boundaries, SIMD lanes and reduction order as a linear
// replay. Topological node order makes the nth set bit the nth ancestor.
inline uint univ_path_offset(constant UnivAttnParams& p, uint tok, uint kp) {
  if (p.tree_active != 2u || kp < p.pos_base) return 0u;
  uint mask = (p.tree_mask_packed[tok >> 1u] >> ((tok & 1u) * 16u)) & 0xFFFFu;
  const uint depth = kp - p.pos_base;
  for (uint i = 0u; i < depth && mask; ++i) mask &= mask - 1u;
  return mask ? ctz(mask) - depth : 0u;
}

inline const device OxilBfT* univ_q_row_ptr(
    const device OxilBfT* q_buf, uint tok, uint qh, uint kvh, uint gqa, constant UnivAttnParams& p) {
  if ((p.pass_flags & 8u) != 0u) {
    const uint gh = qh - kvh * gqa;
    return q_buf + ((size_t(kvh) * size_t(p.M) + size_t(tok)) * size_t(gqa) + size_t(gh)) * size_t(p.head_dim);
  }
  return q_buf + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.head_dim);
}

// Zero-re-run Lazy-Ref FP16 exp2 softmax step for 1 Q row across 32 keys (Apple7/8 H=8, Apple9+ H=6).
inline void univ_lazy_softmax_row(
    float sv, bool valid, uint local_q, uint r_loc, uint sg_q_r, uint lane,
    thread float& m_ref, thread float& l_i,
    threadgroup OxilAttnMmaT* P_s, threadgroup float* diag_m,
    threadgroup atomic_uint* need_rescale_s) {
  float alp = 1.0f;
  bool rescaled = false;
  float d = valid ? (sv - m_ref) : -1e30f;
  const bool uninit = (m_ref <= -1e29f);
  if (uninit || simd_any(valid && (d > kLazyGuard))) {
    const float rmax = simd_max(valid ? sv : -1e30f);
    if (rmax > -1e29f) {
      const float new_ref = rmax - kLazyH;
      if (uninit) {
        alp = 0.0f;
      } else {
        const float dm = m_ref - new_ref;
        alp = (dm < -126.0f) ? 0.0f : metal::fast::exp2(dm);
        rescaled = (l_i > 0.0f);
      }
      l_i *= alp;
      m_ref = new_ref;
      d = valid ? (sv - m_ref) : -1e30f;
    }
  }
  const half pv_h = (valid && (m_ref > -1e29f) && (d >= -14.0f))
      ? metal::fast::exp2(half(d)) : half(0.0h);
  l_i += simd_sum(float(pv_h));
  P_s[local_q * 32u + lane] = OxilAttnMmaT(pv_h);
  if (lane == 0u) {
    diag_m[sg_q_r * 64u + r_loc * 8u + r_loc] = alp;
    if (rescaled) {
      atomic_store_explicit(&need_rescale_s[sg_q_r], 1u, memory_order_relaxed);
    }
  }
}

template <bool WHOLE_PAGE>
inline void load_kv_tile_8(
    const device uint8_t* cache_h,
    uint kb, uint k_cnt, uint dh, uint D, uint kv_cap, uint is_sliding, bool pow2_slide,
    uint kv_mask, uint kv_mode, size_t kv_head_bytes, uint kr, uint kc8, threadgroup OxilAttnMmaT* dst) {
  using Mma4 = vec<OxilAttnMmaT, 4>;
  if (!WHOLE_PAGE && kr >= k_cnt) {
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
  } else if (kv_mode == 1u) {
    const uint blk = d0 >> 5u;
    const uint off = d0 & 31u;
    const uint32_t w4 = reinterpret_cast<const device uint32_t*>(ptr + blk * 16u + (off >> 1u))[0];
    const half sc = reinterpret_cast<const device half*>(ptr + (D >> 1u))[blk];
    half4 h0, h1;
    unpack_tq4_w4(w4, sc, h0, h1);
    reinterpret_cast<threadgroup Mma4*>(dst)[0] = Mma4(h0);
    reinterpret_cast<threadgroup Mma4*>(dst)[1] = Mma4(h1);
  } else {
    const uint blk = d0 >> 5u;
    const uint off = d0 & 31u;
    const uint32_t w4 = reinterpret_cast<const device uint32_t*>(ptr + blk * 16u + (off >> 1u))[0];
    const half2 sp = reinterpret_cast<const device half2*>(ptr + (D >> 1u))[blk];
    const float sc = float(sp.x), bias = float(sp.y) * sc;
    float4 f0, f1;
    unpack_q4_asym_w4(w4, sc, bias, f0, f1);
#if OXIL_USE_BF16_HW
    reinterpret_cast<threadgroup bfloat4*>(dst)[0] = bfloat4(f0);
    reinterpret_cast<threadgroup bfloat4*>(dst)[1] = bfloat4(f1);
#else
    reinterpret_cast<threadgroup half4*>(dst)[0] = half4(metal::clamp(f0, -65504.0f, 65504.0f));
    reinterpret_cast<threadgroup half4*>(dst)[1] = half4(metal::clamp(f1, -65504.0f, 65504.0f));
#endif
  }
}

// Stage 1: Scalar Split-K FlashAttention (any D in {64, 128, 256}, BF16/TQ4/q4_asym, tree + gate).
// Grid: {num_splits, n_q, M}, TG: {128, 1, 1}.
kernel void univ_flash_attn_split(
    const device OxilBfT* q_buf [[buffer(0)]],
    const device uint8_t* k_cache [[buffer(1)]],
    const device uint8_t* v_cache [[buffer(2)]],
    device OxilBfT* direct_out [[buffer(3)]],
    device float* partial_out [[buffer(4)]],
    device float* partial_m [[buffer(5)]],
    device float* partial_l [[buffer(6)]],
    constant UnivAttnParams& p [[buffer(7)]],
    const device OxilBfT* attn_gate [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2   = 0.6931471805599453f;
  const uint split_id = tgp.x;
  const uint qh = tgp.y;
  const uint tok = tgp.z;
  const uint D = p.head_dim;
  const uint n_blks = D >> 5u;
  const uint gqa = p.n_q / p.n_kv;
  const uint kvh = qh / gqa;
  const uint logical_pos = p.pos_base + univ_tree_depth(p, tok);
  const uint k_end = (p.tree_active != 0u) ? (p.pos_base + p.M) : (p.pos_base + tok + 1u);
  const uint k_start = (p.sliding_window > 0u && (logical_pos + 1u) > p.sliding_window)
      ? (logical_pos + 1u - p.sliding_window) : 0u;
  const uint span = (k_end > k_start) ? (k_end - k_start) : 0u;
  const uint chunk = (span + p.num_splits - 1u) / p.num_splits;
  const uint s_begin = metal::min(k_end, k_start + split_id * chunk);
  const uint s_end = metal::min(k_end, s_begin + chunk);

  const device OxilBfT* q_ptr = univ_q_row_ptr(q_buf, tok, qh, kvh, gqa, p);
  const float q_scale = p.attn_scale * kLog2E;
  float qv[8];
  for (uint b = 0u; b < n_blks; ++b) qv[b] = bf_ld(q_ptr[b * 32u + lane]) * q_scale;

  const size_t kv_head_bytes = size_t(univ_kv_head_bytes(D, p.kv_mode));
  const device uint8_t* kc_h = k_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const device uint8_t* vc_h = v_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const bool pow2_slide = (p.is_sliding != 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
  const uint kv_mask = p.kv_cap - 1u;

  float m_ref = -1e30f;
  float l_i = 0.0f;
  float acc[8];
  for (uint b = 0u; b < n_blks; ++b) acc[b] = 0.0f;

  const uint fast_end = (p.tree_active != 0u) ? metal::min(s_end, p.pos_base) : s_end;
  for (uint kp = s_begin + sg; kp < s_end; kp += 4u) {
    if (kp >= fast_end && !univ_tree_vis(p, tok, kp)) continue;
    const uint slot = pow2_slide ? (kp & kv_mask) : ((p.is_sliding != 0u) ? (kp % p.kv_cap) : kp);
    const device uint8_t* kp_ptr = kc_h + size_t(slot) * kv_head_bytes;
    const device uint8_t* vp_ptr = vc_h + size_t(slot) * kv_head_bytes;
    float dot = 0.0f;
    for (uint b = 0u; b < n_blks; ++b) dot = fma(qv[b], load_kv_elem(kp_ptr, b * 32u + lane, D, p.kv_mode), dot);
    const float score = simd_sum(dot);
    float diff = score - m_ref;
    if (m_ref <= -1e29f || diff > kLazyGuard) {
      const float new_ref = score - kLazyH;
      if (m_ref > -1e29f) {
        const float dm = m_ref - new_ref;
        const float alp = (dm < -126.0f) ? 0.0f : metal::fast::exp2(dm);
        l_i *= alp;
        for (uint b = 0u; b < n_blks; ++b) acc[b] *= alp;
      }
      m_ref = new_ref;
      diff = kLazyH;
    }
    const half bh = (diff >= -14.0f) ? metal::fast::exp2(half(diff)) : half(0.0h);
    const float beta = float(bh);
    if (beta > 0.0f) {
      l_i += beta;
      for (uint b = 0u; b < n_blks; ++b) {
        acc[b] = fma(beta, load_kv_elem(vp_ptr, b * 32u + lane, D, p.kv_mode), acc[b]);
      }
    }
  }

  threadgroup float tg_m[4], tg_l[4];
  threadgroup float tg_o[4 * 256];
  if (lane == 0u) { tg_m[sg] = (m_ref <= -1e29f) ? -1e30f : (m_ref * kLn2); tg_l[sg] = l_i; }
  for (uint b = 0u; b < n_blks; ++b) tg_o[sg * 256u + b * 32u + lane] = acc[b];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float gm = metal::max(metal::max(tg_m[0], tg_m[1]), metal::max(tg_m[2], tg_m[3]));
    float gl = 0.0f, w[4];
    for (uint s = 0u; s < 4u; ++s) {
      const float dm = tg_m[s] - gm;
      w[s] = (tg_l[s] > 0.0f && gm > -1e29f && dm >= -88.0f) ? metal::precise::exp(dm) : 0.0f;
      gl += tg_l[s] * w[s];
    }
    if (p.num_splits == 1u) {
      const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
      const size_t out_off = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D);
      device OxilBfT* dst = direct_out + out_off;
      for (uint b = 0u; b < n_blks; ++b) {
        const uint d = b * 32u + lane;
        const float sv = w[0] * tg_o[0u * 256u + d] + w[1] * tg_o[1u * 256u + d]
                       + w[2] * tg_o[2u * 256u + d] + w[3] * tg_o[3u * 256u + d];
        dst[d] = oxil_attn_out_st(sv * inv_l, attn_gate, out_off + size_t(d), p.has_attn_gate);
      }
    } else {
      const size_t base_idx = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.num_splits) + size_t(split_id);
      if (lane == 0u) { partial_m[base_idx] = gm; partial_l[base_idx] = gl; }
      device float* dst = partial_out + base_idx * size_t(D);
      for (uint b = 0u; b < n_blks; ++b) {
        const uint d = b * 32u + lane;
        dst[d] = w[0] * tg_o[0u * 256u + d] + w[1] * tg_o[1u * 256u + d]
               + w[2] * tg_o[2u * 256u + d] + w[3] * tg_o[3u * 256u + d];
      }
    }
  }
}

// Stage 2: Exact log-sum-exp reduction across `num_splits > 1` + optional fused `attn_gate` epilogue.
// Grid: {1, n_q, M}, TG: {128, 1, 1}.
kernel void univ_flash_attn_reduce(
    const device float* partial_out [[buffer(0)]],
    const device float* partial_m [[buffer(1)]],
    const device float* partial_l [[buffer(2)]],
    device OxilBfT* direct_out [[buffer(3)]],
    constant UnivAttnParams& p [[buffer(4)]],
    const device OxilBfT* attn_gate [[buffer(5)]],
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
      const float dm = partial_m[head_base + s] - sm;
      const float w = (dm < -88.0f) ? 0.0f : metal::precise::exp(dm);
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
      const float dm = tg_m[i] - gm;
      w[i] = (tg_l[i] > 0.0f && gm > -1e29f && dm >= -88.0f) ? metal::precise::exp(dm) : 0.0f;
      gl += tg_l[i] * w[i];
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    const size_t out_off = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D);
    device OxilBfT* dst = direct_out + out_off;
    for (uint b = 0u; b < n_blks; ++b) {
      const uint d = b * 32u + lane;
      const float sv = w[0] * tg_o[0u * 256u + d] + w[1] * tg_o[1u * 256u + d]
                     + w[2] * tg_o[2u * 256u + d] + w[3] * tg_o[3u * 256u + d];
      dst[d] = oxil_attn_out_st(sv * inv_l, attn_gate, out_off + size_t(d), p.has_attn_gate);
    }
  }
}

template <bool WHOLE_PAGE>
inline void univ_mma_page_step(
    const device uint8_t* kc_h, const device uint8_t* vc_h,
    uint kb, uint k_cnt, uint n_halves, uint n_d8, uint d_half, uint D,
    bool pow2_slide, uint kv_mask, size_t kv_head_bytes,
    uint kr0, uint kc8, uint tid, uint sg, uint lane,
    uint sg_q, uint sg_d, uint sg_q_r, uint r_sg_off, uint s_pair0, uint s_pair1,
    constant UnivAttnParams& p,
    const thread OxilAttnSgm (&q_mat_t)[8], thread simdgroup_float8x8 (&o_acc)[8],
    const thread float (&q_unscale)[4], const thread uint (&tok_r)[4],
    const thread uint (&q_pos_r)[4], const thread uint (&k_start_r)[4], const thread bool (&q_ok_r)[4],
    thread float (&m_i)[4], thread float (&l_i)[4],
    threadgroup OxilAttnMmaT* KV_s, threadgroup float* S_s, threadgroup OxilAttnMmaT* P_s,
    threadgroup float* diag_m, threadgroup atomic_uint* need_rescale_s) {
  constexpr uint KV_STRIDE = 136u;
  constexpr uint S_STRIDE = 8u;
  constexpr uint S_SG = 256u;
  if (tid < 2u) atomic_store_explicit(&need_rescale_s[tid], 0u, memory_order_relaxed);
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint kr = pass * 16u + kr0;
    for (uint dh = 0u; dh < n_halves; ++dh) {
      const uint base = WHOLE_PAGE ? kb : kb + univ_path_offset(p, tok_r[0], kb + kr);
      load_kv_tile_8<WHOLE_PAGE>(kc_h, base, k_cnt, dh, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask,
                                 p.kv_mode, kv_head_bytes, kr, kc8, KV_s + kr * KV_STRIDE + dh * 64u + kc8);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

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

  const uint kp = kb + lane;
  const uint k_s_off = lane * S_STRIDE;
  for (uint rr = 0u; rr < 4u; ++rr) {
    const uint local_q = sg * 4u + rr;
    const uint r_loc = r_sg_off + rr;
    bool valid = q_ok_r[rr];
    if (!WHOLE_PAGE && valid) {
      valid = (lane < k_cnt) && (kp >= k_start_r[rr]) &&
          ((p.tree_active == 1u) ? univ_tree_vis(p, tok_r[rr], kp) : (kp <= q_pos_r[rr]));
    }
    const float sv = valid
        ? ((S_s[s_pair0 + k_s_off + r_loc] + S_s[s_pair1 + k_s_off + r_loc]) * q_unscale[rr])
        : -1e30f;
    univ_lazy_softmax_row(sv, valid, local_q, r_loc, sg_q_r, lane,
                          m_i[rr], l_i[rr], P_s, diag_m, need_rescale_s);
  }
  for (uint pass = 0u; pass < 2u; ++pass) {
    const uint kr = pass * 16u + kr0;
    for (uint dh = 0u; dh < n_halves; ++dh) {
      const uint base = WHOLE_PAGE ? kb : kb + univ_path_offset(p, tok_r[0], kb + kr);
      load_kv_tile_8<WHOLE_PAGE>(vc_h, base, k_cnt, dh, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask,
                                 p.kv_mode, kv_head_bytes, kr, kc8, KV_s + kr * KV_STRIDE + dh * 64u + kc8);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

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

// 2x2 zero-spill GQA+M simdgroup_matrix FlashAttention-2 (`BQ=16, BKV=32`, `D in {64, 128}`).
// Supports BF16/TQ4/q4_asym, Lazy-Ref FP16 exp2, whole-page fast path, tree-mask, and fused attn_gate!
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
    const device OxilBfT* attn_gate [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint KV_STRIDE = 136u;
  constexpr uint S_SG = 256u;
  constexpr uint OUT_STRIDE = 132u;
  const uint split_id = tgp.x;
  const uint kvh = tgp.z;
  const uint D = p.head_dim;
  const uint n_blks = D >> 5u, n_halves = D >> 6u, n_d8 = D >> 4u, d_half = D >> 1u;
  const uint gqa = p.n_q / p.n_kv;
  const uint total_q = p.M * gqa;
  const uint num_q_tiles = (total_q + 15u) >> 4u;
  const uint q_tile = (p.is_sliding == 0u && tgp.y < num_q_tiles) ? (num_q_tiles - 1u - tgp.y) : tgp.y;
  const uint q_tile_base = q_tile * 16u;
  if (q_tile_base >= total_q) return;

  const uint q_idx_max = metal::min(total_q - 1u, q_tile_base + 15u);
  const uint tok_min = q_tile_base / gqa;
  const uint tok_max = q_idx_max / gqa;
  const uint min_q_pos_tile = p.pos_base + (p.tree_active == 1u ? 0u : univ_tree_depth(p, tok_min));
  const uint max_k_end = p.pos_base + (p.tree_active == 1u ? p.M : univ_tree_depth(p, tok_max) + 1u);
  const uint min_k_start = (p.sliding_window > 0u && (min_q_pos_tile + 1u) > p.sliding_window)
      ? (min_q_pos_tile + 1u - p.sliding_window) : 0u;
  const uint max_k_start_tile = (p.sliding_window > 0u && max_k_end > p.sliding_window)
      ? (max_k_end - p.sliding_window) : 0u;
  const uint tile_span = (max_k_end > min_k_start) ? (max_k_end - min_k_start) : 0u;
  const uint chunk = (tile_span + p.num_splits - 1u) / p.num_splits;
  const uint s_begin = metal::min(max_k_end, min_k_start + split_id * chunk);
  const uint s_end = metal::min(max_k_end, s_begin + chunk);

  alignas(16) threadgroup OxilAttnMmaT KV_s[32 * KV_STRIDE];
  alignas(16) threadgroup float S_s[4 * S_SG];
  alignas(16) threadgroup OxilAttnMmaT P_s[16 * 32];
  alignas(16) threadgroup float diag_m[2 * 64];
  threadgroup atomic_uint need_rescale_s[2];

  const uint tid = sg * 32u + lane;
  const uint sg_q = sg >> 1u, sg_d = sg & 1u;
  diag_m[tid] = 0.0f;

  float q_unscale[4], m_i[4], l_i[4];
  uint tok_r[4], q_pos_r[4], k_start_r[4];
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
      tok_r[rr] = tok;
      const uint lpos = p.pos_base + univ_tree_depth(p, tok);
      q_pos_r[rr] = lpos;
      k_start_r[rr] = (p.sliding_window > 0u && (lpos + 1u) > p.sliding_window)
          ? (lpos + 1u - p.sliding_window) : 0u;
      const device OxilBfT* qp = univ_q_row_ptr(q_buf, tok, qh, kvh, gqa, p);
      const float q_scale = p.attn_scale * 1.4426950408889634f;
#if OXIL_USE_BF16_HW
      q_unscale[rr] = 1.0f;
      for (uint b = 0u; b < n_blks; ++b) {
        KV_s[local_q * KV_STRIDE + b * 32u + lane] = bfloat(bf_ld(qp[b * 32u + lane]) * q_scale);
      }
#else
      float qv[4]; float qmx = 0.0f;
      for (uint b = 0u; b < n_blks; ++b) {
        qv[b] = bf_ld(qp[b * 32u + lane]) * q_scale;
        qmx = metal::max(qmx, metal::abs(qv[b]));
      }
      qmx = simd_max(qmx);
      const float qs = (qmx > 16.0f) ? (16.0f / qmx) : 1.0f;
      q_unscale[rr] = (qmx > 16.0f) ? (qmx / 16.0f) : 1.0f;
      for (uint b = 0u; b < n_blks; ++b) KV_s[local_q * KV_STRIDE + b * 32u + lane] = half(qv[b] * qs);
#endif
    } else {
      tok_r[rr] = 0u; q_pos_r[rr] = 0u; k_start_r[rr] = 0u; q_unscale[rr] = 1.0f;
      for (uint b = 0u; b < n_blks; ++b) KV_s[local_q * KV_STRIDE + b * 32u + lane] = OxilAttnMmaT(0.0f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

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

  const size_t kv_head_bytes = size_t(univ_kv_head_bytes(D, p.kv_mode));
  const device uint8_t* kc_h = k_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const device uint8_t* vc_h = v_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const bool pow2_slide = (p.is_sliding != 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
  const uint kv_mask = p.kv_cap - 1u;
  const uint kr0 = tid >> 3u, kc8 = (tid & 7u) * 8u;
  const uint sg_q_r = sg >> 1u, r_sg_off = (sg & 1u) * 4u;
  const uint s_pair0 = (sg_q_r * 2u) * S_SG, s_pair1 = s_pair0 + S_SG;

  // Partition [s_begin, s_end) into prologue masked, branchless whole-page [whole_begin, whole_end), epilogue masked.
  const uint unmasked_lo = metal::max(s_begin, max_k_start_tile);
  uint unmasked_hi = metal::min(s_end, min_q_pos_tile + 1u);
  if (p.tree_active != 0u) unmasked_hi = metal::min(unmasked_hi, p.pos_base);
  const uint lo_off = (unmasked_lo > s_begin) ? (unmasked_lo - s_begin) : 0u;
  uint whole_begin = s_begin + ((lo_off + 31u) & ~31u);
  uint whole_end = (unmasked_hi > s_begin) ? (s_begin + ((unmasked_hi - s_begin) & ~31u)) : s_begin;
  if (whole_end < whole_begin) whole_begin = whole_end;

  for (uint kb = s_begin; kb < whole_begin; kb += 32u) {
    univ_mma_page_step<false>(kc_h, vc_h, kb, metal::min(32u, s_end - kb), n_halves, n_d8, d_half, D,
        pow2_slide, kv_mask, kv_head_bytes, kr0, kc8, tid, sg, lane, sg_q, sg_d, sg_q_r, r_sg_off,
        s_pair0, s_pair1, p, q_mat_t, o_acc, q_unscale, tok_r, q_pos_r, k_start_r, q_ok_r,
        m_i, l_i, KV_s, S_s, P_s, diag_m, need_rescale_s);
  }
  for (uint kb = whole_begin; kb < whole_end; kb += 32u) {
    univ_mma_page_step<true>(kc_h, vc_h, kb, 32u, n_halves, n_d8, d_half, D,
        pow2_slide, kv_mask, kv_head_bytes, kr0, kc8, tid, sg, lane, sg_q, sg_d, sg_q_r, r_sg_off,
        s_pair0, s_pair1, p, q_mat_t, o_acc, q_unscale, tok_r, q_pos_r, k_start_r, q_ok_r,
        m_i, l_i, KV_s, S_s, P_s, diag_m, need_rescale_s);
  }
  for (uint kb = whole_end; kb < s_end; kb += 32u) {
    univ_mma_page_step<false>(kc_h, vc_h, kb, metal::min(32u, s_end - kb), n_halves, n_d8, d_half, D,
        pow2_slide, kv_mask, kv_head_bytes, kr0, kc8, tid, sg, lane, sg_q, sg_d, sg_q_r, r_sg_off,
        s_pair0, s_pair1, p, q_mat_t, o_acc, q_unscale, tok_r, q_pos_r, k_start_r, q_ok_r,
        m_i, l_i, KV_s, S_s, P_s, diag_m, need_rescale_s);
  }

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
    if (p.num_splits == 1u) {
      const float inv_l = (l_i[rr] > 0.0f) ? (1.0f / l_i[rr]) : 0.0f;
      const size_t out_off = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D);
      device OxilBfT* dst = direct_out + out_off;
      for (uint b = 0u; b < n_blks; ++b) {
        const uint d = b * 32u + lane;
        dst[d] = oxil_attn_out_st(out_s[local_q * OUT_STRIDE + d] * inv_l, attn_gate, out_off + size_t(d), p.has_attn_gate);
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
        dst[d] = out_s[local_q * OUT_STRIDE + d];
      }
    }
  }
}
)";
  src += build_univ_attn_decode_m3_source();
  src += build_univ_attn_prefill_source();
  src += build_attn_splits_plan_kernels();
  return src;
}

}  // namespace oxil::metal
