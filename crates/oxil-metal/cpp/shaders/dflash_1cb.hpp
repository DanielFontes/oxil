#pragma once

#include "dflash_1cb_ops.hpp"
#include "dflash_1cb_ring_q4.hpp"

#include <string>

namespace oxil::metal {

// Clean-room 1-CB Metal shaders for `DFlash2` draft execution (embed, RMSNorm, conv, ring attn, Top-16).
inline std::string build_dflash_1cb_source(bool use_bf16_hw) {
  std::string hdr = "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n";
  if (use_bf16_hw) {
    hdr += R"(
#define OXIL_USE_BF16_HW 1
using OxilBfT = bfloat;
using OxilAttnMmaT = bfloat;
using OxilAttnSgm = simdgroup_bfloat8x8;
inline float bf_ld(bfloat v) { return float(v); }
inline bfloat bf_st(float v) { return bfloat(v); }
inline bfloat attn_mma_st(float v) { return bfloat(v); }
)";
  } else {
    hdr += R"(
#define OXIL_USE_BF16_HW 0
using OxilBfT = ushort;
using OxilAttnMmaT = half;
using OxilAttnSgm = simdgroup_half8x8;
inline float bf_ld(ushort v) { return as_type<float>(uint32_t(v) << 16u); }
inline ushort bf_st(float v) {
  if ((as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  uint32_t u = as_type<uint32_t>(v);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return ushort(u >> 16u);
}
inline half attn_mma_st(float v) { return half(metal::clamp(v, -65504.0f, 65504.0f)); }
)";
  }

  hdr += R"(
inline float oxil_sigmoid(float x) {
  const float e = metal::precise::exp(-metal::abs(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}
inline float bf_or_f16_ld(ushort bits, bool is_f16) {
#if OXIL_USE_BF16_HW
  return is_f16 ? float(as_type<half>(bits)) : float(as_type<bfloat>(bits));
#else
  return is_f16 ? float(as_type<half>(bits)) : bf_ld(bits);
#endif
}
inline ushort bf_or_f16_st(float v, bool is_f16) {
#if OXIL_USE_BF16_HW
  return is_f16 ? as_type<ushort>(half(v)) : as_type<ushort>(bfloat(v));
#else
  return is_f16 ? as_type<ushort>(half(v)) : bf_st(v);
#endif
}
inline vec<OxilAttnMmaT, 4> ring_to_mma4(ushort4 v, bool rf16) {
#if OXIL_USE_BF16_HW
  return rf16 ? bfloat4(as_type<half4>(v)) : as_type<bfloat4>(v);
#else
  return rf16 ? as_type<half4>(v) : half4(metal::clamp(as_type<float4>(uint4(v) << 16u), -65504.0f, 65504.0f));
#endif
}
inline vec<OxilAttnMmaT, 4> blk_to_mma4(vec<OxilBfT, 4> v) {
#if OXIL_USE_BF16_HW
  return v;
#else
  return half4(metal::clamp(as_type<float4>(uint4(v) << 16u), -65504.0f, 65504.0f));
#endif
}
)";
  hdr += build_dflash_1cb_ops_source();
  hdr += R"(
struct CtxKvScatterParams {
  uint n_kv;
  uint n_tok;
  uint max_ctx;
  uint write_head;
  int start_pos;
  float neg_log2_step;
  float eps;
  uint ring_is_f16;
  uint norms_is_f16;
  uint pad0;
};

// Fused K-norm + NeoX RoPE + circular ring scatter (ZERO 2-slice wraparound, D=128!).
// Grid: {1, 2 * n_kv, n_tok}, TG: {32, 1, 1}.
kernel void oxil_dflash_ctx_kv_scatter(
    const device OxilBfT* kv [[buffer(0)]],
    const device ushort* k_norm [[buffer(1)]],
    device ushort* ring_k [[buffer(2)]],
    device ushort* ring_v [[buffer(3)]],
    constant CtxKvScatterParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint tok = tgp.z;
  const uint slot = (p.write_head + tok) % p.max_ctx;
  const bool rf16 = (p.ring_is_f16 != 0u);
  const bool nf16 = (p.norms_is_f16 != 0u);
  const size_t kv_w = size_t(2u * p.n_kv) * 128u;
  const device OxilBfT* src_tok = kv + size_t(tok) * kv_w;

  if (tg < p.n_kv) {
    const uint h = tg;
    const size_t src_off = size_t(h) * 128u;
    float v0 = bf_ld(src_tok[src_off + lane]);
    float v1 = bf_ld(src_tok[src_off + lane + 32u]);
    float v2 = bf_ld(src_tok[src_off + lane + 64u]);
    float v3 = bf_ld(src_tok[src_off + lane + 96u]);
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

    device ushort* dst = ring_k + (size_t(h) * size_t(p.max_ctx) + size_t(slot)) * 128u;
    dst[lane] = bf_or_f16_st(v0 * c0 - v2 * s0, rf16);
    dst[lane + 32u] = bf_or_f16_st(v1 * c1 - v3 * s1, rf16);
    dst[lane + 64u] = bf_or_f16_st(v0 * s0 + v2 * c0, rf16);
    dst[lane + 96u] = bf_or_f16_st(v1 * s1 + v3 * c1, rf16);
  } else {
    const uint h = tg - p.n_kv;
    const size_t src_off = size_t(p.n_kv + h) * 128u;
    device ushort* dst = ring_v + (size_t(h) * size_t(p.max_ctx) + size_t(slot)) * 128u;
    dst[lane] = bf_or_f16_st(bf_ld(src_tok[src_off + lane]), rf16);
    dst[lane + 32u] = bf_or_f16_st(bf_ld(src_tok[src_off + lane + 32u]), rf16);
    dst[lane + 64u] = bf_or_f16_st(bf_ld(src_tok[src_off + lane + 64u]), rf16);
    dst[lane + 96u] = bf_or_f16_st(bf_ld(src_tok[src_off + lane + 96u]), rf16);
  }
}

struct QkvPrepParams {
  uint n_q;
  uint n_kv;
  uint blk_len;
  int offset;
  float neg_log2_step;
  float eps;
  uint norms_is_f16;
  uint pad0;
};

// Grid: {1, n_q + 2*n_kv, blk_len}, TG: {32, 1, 1}.
kernel void oxil_dflash_qkv_prep(
    const device OxilBfT* qkv [[buffer(0)]],
    const device ushort* q_norm [[buffer(1)]],
    const device ushort* k_norm [[buffer(2)]],
    device OxilBfT* q_out [[buffer(3)]],
    device OxilBfT* k_out [[buffer(4)]],
    device OxilBfT* v_out [[buffer(5)]],
    constant QkvPrepParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint tok = tgp.z;
  const bool nf16 = (p.norms_is_f16 != 0u);
  const size_t qkv_w = size_t(p.n_q + 2u * p.n_kv) * 128u;
  const device OxilBfT* src_tok = qkv + size_t(tok) * qkv_w;

  if (tg < p.n_q + p.n_kv) {
    const bool is_q = (tg < p.n_q);
    const uint h = is_q ? tg : (tg - p.n_q);
    const size_t src_off = size_t(tg) * 128u;
    const device ushort* nw = is_q ? q_norm : k_norm;
    float v0 = bf_ld(src_tok[src_off + lane]);
    float v1 = bf_ld(src_tok[src_off + lane + 32u]);
    float v2 = bf_ld(src_tok[src_off + lane + 64u]);
    float v3 = bf_ld(src_tok[src_off + lane + 96u]);
    const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float inv = metal::rsqrt(ss / 128.0f + p.eps);
    v0 = bf_ld(bf_st(v0 * inv * bf_or_f16_ld(nw[lane], nf16)));
    v1 = bf_ld(bf_st(v1 * inv * bf_or_f16_ld(nw[lane + 32u], nf16)));
    v2 = bf_ld(bf_st(v2 * inv * bf_or_f16_ld(nw[lane + 64u], nf16)));
    v3 = bf_ld(bf_st(v3 * inv * bf_or_f16_ld(nw[lane + 96u], nf16)));

    const float pos = float(p.offset + int(tok));
    const float a0 = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
    const float c0 = metal::precise::cos(a0), s0 = metal::precise::sin(a0);
    const float a1 = pos * metal::precise::exp2(float(lane + 32u) * p.neg_log2_step);
    const float c1 = metal::precise::cos(a1), s1 = metal::precise::sin(a1);

    device OxilBfT* dst = (is_q ? q_out : k_out) + (size_t(h) * size_t(p.blk_len) + size_t(tok)) * 128u;
    dst[lane] = bf_st(v0 * c0 - v2 * s0);
    dst[lane + 32u] = bf_st(v1 * c1 - v3 * s1);
    dst[lane + 64u] = bf_st(v0 * s0 + v2 * c0);
    dst[lane + 96u] = bf_st(v1 * s1 + v3 * c1);
  } else {
    const uint h = tg - (p.n_q + p.n_kv);
    const size_t src_off = size_t(tg) * 128u;
    device OxilBfT* dst = v_out + (size_t(h) * size_t(p.blk_len) + size_t(tok)) * 128u;
    dst[lane] = src_tok[src_off + lane];
    dst[lane + 32u] = src_tok[src_off + lane + 32u];
    dst[lane + 64u] = src_tok[src_off + lane + 64u];
    dst[lane + 96u] = src_tok[src_off + lane + 96u];
  }
}

struct RingAttnParams {
  int ctx_len;
  int cap;
  int blk_len;
  int is_causal;
  int splits;
  uint n_q;
  float scale;
  uint ring_is_f16;
};

// Grid: {1, n_kv, blk_len * splits}, TG: {64, 1, 1} (2 SGs: sg0=dims 0..63, sg1=dims 64..127).
kernel void oxil_dflash_ring_attn_p1(
    const device OxilBfT* q [[buffer(0)]],
    const device ushort* ring_k [[buffer(1)]],
    const device ushort* ring_v [[buffer(2)]],
    const device OxilBfT* blk_k [[buffer(3)]],
    const device OxilBfT* blk_v [[buffer(4)]],
    device OxilBfT* out_direct [[buffer(5)]],
    device float* part_o [[buffer(6)]],
    device float* part_m [[buffer(7)]],
    device float* part_l [[buffer(8)]],
    constant RingAttnParams& p [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  constexpr uint BK = 16u;
  constexpr uint KV_STRIDE = 136u;
  constexpr uint OUT_STRIDE = 132u;
  const uint kv_h = tgp.y;
  const uint q_sp = tgp.z;
  const uint q_idx = q_sp / uint(p.splits);
  const uint sp = q_sp % uint(p.splits);
  const uint tid = sg * 32u + lane;
  const bool rf16 = (p.ring_is_f16 != 0u);

  alignas(16) threadgroup OxilAttnMmaT kv_s[BK * KV_STRIDE];
  threadgroup float s_sg[2 * 8 * BK];
  threadgroup OxilAttnMmaT p_s[8 * BK];
  threadgroup float diag_m[64];
  alignas(16) threadgroup float out_s[8 * OUT_STRIDE];
  threadgroup float row_m[8];
  threadgroup float row_l[8];
  threadgroup atomic_uint need_rescale;

  if (tid < 64u) diag_m[tid] = 0.0f;
  if (tid < 8u) { row_m[tid] = -1e30f; row_l[tid] = 0.0f; }

  for (uint r = 0u; r < 8u; ++r) {
    const uint q_h = kv_h * 8u + r;
    const device OxilBfT* qp = q + (size_t(q_h) * size_t(p.blk_len) + size_t(q_idx)) * size_t(D);
    const uint g0 = sg * 64u + lane * 2u;
    kv_s[r * KV_STRIDE + g0] = attn_mma_st(bf_ld(qp[g0]));
    kv_s[r * KV_STRIDE + g0 + 1u] = attn_mma_st(bf_ld(qp[g0 + 1u]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  OxilAttnSgm q_mat[8];
  simdgroup_float8x8 o_mat[8];
  for (int c = 0; c < 8; ++c) {
    simdgroup_load(q_mat[c], kv_s + sg * 64u + uint(c) * 8u, KV_STRIDE);
    o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const device ushort* rk_head = ring_k + size_t(kv_h) * size_t(p.cap) * size_t(D);
  const device ushort* rv_head = ring_v + size_t(kv_h) * size_t(p.cap) * size_t(D);
  const device OxilBfT* bk_head = blk_k + size_t(kv_h) * size_t(p.blk_len) * size_t(D);
  const device OxilBfT* bv_head = blk_v + size_t(kv_h) * size_t(p.blk_len) * size_t(D);

  const int k_start = (int(sp) * p.ctx_len) / p.splits;
  const int k_end = ((int(sp) + 1) * p.ctx_len) / p.splits;
  const int n_ring_tiles = (k_end - k_start + 15) / 16;
  const int has_blk = (int(sp) == p.splits - 1) ? 1 : 0;
  const int total_tiles = n_ring_tiles + has_blk;
  const uint col4 = lane * 4u;

  for (int ti = 0; ti < total_tiles; ++ti) {
    const bool is_blk = (ti == n_ring_tiles);
    const int t0 = is_blk ? 0 : (k_start + ti * 16);
    const int n_valid = is_blk
        ? (p.is_causal != 0 ? int(q_idx) + 1 : p.blk_len)
        : min(16, k_end - t0);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) atomic_store_explicit(&need_rescale, 0u, memory_order_relaxed);
#pragma unroll
    for (uint dr = 0u; dr < 8u; ++dr) {
      const uint r_tok = sg * 8u + dr;
      threadgroup vec<OxilAttnMmaT, 4>* dst4 =
          reinterpret_cast<threadgroup vec<OxilAttnMmaT, 4>*>(kv_s + r_tok * KV_STRIDE + col4);
      if (int(r_tok) < n_valid) {
        if (is_blk) {
          const auto v = reinterpret_cast<const device vec<OxilBfT, 4>*>(
              bk_head + size_t(t0 + int(r_tok)) * size_t(D) + size_t(col4))[0];
          dst4[0] = blk_to_mma4(v);
        } else {
          const ushort4 v = reinterpret_cast<const device ushort4*>(
              rk_head + size_t(t0 + int(r_tok)) * size_t(D) + size_t(col4))[0];
          dst4[0] = ring_to_mma4(v, rf16);
        }
      } else {
        dst4[0] = vec<OxilAttnMmaT, 4>(OxilAttnMmaT(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilAttnSgm k0, k1;
      simdgroup_load(k0, kv_s + sg * 64u + uint(c) * 8u, KV_STRIDE, ulong2(0, 0), true);
      simdgroup_load(k1, kv_s + 8u * KV_STRIDE + sg * 64u + uint(c) * 8u, KV_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s0, q_mat[c], k0, s0);
      simdgroup_multiply_accumulate(s1, q_mat[c], k1, s1);
    }
    simdgroup_store(s0, s_sg + sg * 128u, BK);
    simdgroup_store(s1, s_sg + sg * 128u + 8u, BK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint r = pass * 4u + (tid >> 4u);
      const uint t = tid & 15u;
      const bool valid = int(t) < n_valid;
      float sc = -1e30f;
      if (valid) {
        const uint idx = r * BK + t;
        sc = (s_sg[idx] + s_sg[128u + idx]) * p.scale;
      }
      float tmax = sc;
      tmax = metal::max(tmax, simd_shuffle_xor(tmax, 8));
      tmax = metal::max(tmax, simd_shuffle_xor(tmax, 4));
      tmax = metal::max(tmax, simd_shuffle_xor(tmax, 2));
      tmax = metal::max(tmax, simd_shuffle_xor(tmax, 1));
      const float old_m = row_m[r];
      const float new_m = metal::max(old_m, tmax);
      const bool had_prev = (old_m > -1e29f);
      const float alpha = had_prev ? metal::exp(old_m - new_m) : 0.0f;
      const float pv = valid ? metal::exp(sc - new_m) : 0.0f;
#if OXIL_USE_BF16_HW
      const OxilAttnMmaT ph = OxilAttnMmaT(pv);
#else
      // Prescale by 1024.0f so Apple7/8 FP16 MMA preserves subnormal softmax tail weights (cancels in O/l).
      const OxilAttnMmaT ph = OxilAttnMmaT(pv * 1024.0f);
#endif
      float tsum = float(ph);
      tsum += simd_shuffle_xor(tsum, 8);
      tsum += simd_shuffle_xor(tsum, 4);
      tsum += simd_shuffle_xor(tsum, 2);
      tsum += simd_shuffle_xor(tsum, 1);
      p_s[r * BK + t] = ph;
      if (t == 0u) {
        if (had_prev && new_m > old_m) {
          atomic_store_explicit(&need_rescale, 1u, memory_order_relaxed);
        }
        diag_m[r * 8u + r] = alpha;
        row_m[r] = new_m;
        row_l[r] = row_l[r] * alpha + tsum;
      }
    }
#pragma unroll
    for (uint dr = 0u; dr < 8u; ++dr) {
      const uint r_tok = sg * 8u + dr;
      threadgroup vec<OxilAttnMmaT, 4>* dst4 =
          reinterpret_cast<threadgroup vec<OxilAttnMmaT, 4>*>(kv_s + r_tok * KV_STRIDE + col4);
      if (int(r_tok) < n_valid) {
        if (is_blk) {
          const auto v = reinterpret_cast<const device vec<OxilBfT, 4>*>(
              bv_head + size_t(t0 + int(r_tok)) * size_t(D) + size_t(col4))[0];
          dst4[0] = blk_to_mma4(v);
        } else {
          const ushort4 v = reinterpret_cast<const device ushort4*>(
              rv_head + size_t(t0 + int(r_tok)) * size_t(D) + size_t(col4))[0];
          dst4[0] = ring_to_mma4(v, rf16);
        }
      } else {
        dst4[0] = vec<OxilAttnMmaT, 4>(OxilAttnMmaT(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    OxilAttnSgm p0, p1;
    simdgroup_load(p0, p_s, BK);
    simdgroup_load(p1, p_s + 8u, BK);
    if (atomic_load_explicit(&need_rescale, memory_order_relaxed) != 0u) {
      simdgroup_float8x8 a_diag;
      simdgroup_load(a_diag, diag_m, 8);
      for (int c = 0; c < 8; ++c) {
        simdgroup_float8x8 scaled;
        simdgroup_multiply(scaled, a_diag, o_mat[c]);
        o_mat[c] = scaled;
      }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilAttnSgm v0, v1;
      simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, KV_STRIDE);
      simdgroup_load(v1, kv_s + 8u * KV_STRIDE + sg * 64u + uint(c) * 8u, KV_STRIDE);
      simdgroup_multiply_accumulate(o_mat[c], p0, v0, o_mat[c]);
      simdgroup_multiply_accumulate(o_mat[c], p1, v1, o_mat[c]);
    }
  }

  for (int c = 0; c < 8; ++c) {
    simdgroup_store(o_mat[c], out_s + sg * 64u + uint(c) * 8u, OUT_STRIDE);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = 0u; r < 8u; ++r) {
    const uint q_h = kv_h * 8u + r;
    const uint g0 = sg * 64u + lane * 2u;
    if (p.splits == 1) {
      const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
      device OxilBfT* op = out_direct + (size_t(q_idx) * size_t(p.n_q) + size_t(q_h)) * size_t(D);
      op[g0] = bf_st(out_s[r * OUT_STRIDE + g0] * inv_l);
      op[g0 + 1u] = bf_st(out_s[r * OUT_STRIDE + g0 + 1u] * inv_l);
    } else {
      const size_t slot =
          (size_t(q_h) * size_t(p.blk_len) + size_t(q_idx)) * size_t(p.splits) + size_t(sp);
      device float* po = part_o + slot * size_t(D);
      po[g0] = out_s[r * OUT_STRIDE + g0];
      po[g0 + 1u] = out_s[r * OUT_STRIDE + g0 + 1u];
      if (tid == 0u) {
        part_m[slot] = row_m[r];
        part_l[slot] = row_l[r];
      }
    }
  }
}

// Grid: {1, n_q, blk_len}, TG: {32, 1, 1}.
kernel void oxil_dflash_ring_attn_p2(
    const device float* part_o [[buffer(0)]],
    const device float* part_m [[buffer(1)]],
    const device float* part_l [[buffer(2)]],
    device OxilBfT* out [[buffer(3)]],
    constant RingAttnParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  const uint q_h = tgp.y;
  const uint q_idx = tgp.z;
  const size_t base = (size_t(q_h) * size_t(p.blk_len) + size_t(q_idx)) * size_t(p.splits);
  float g_max = -1e30f;
  for (int sp = 0; sp < p.splits; ++sp) {
    if (part_l[base + size_t(sp)] > 0.0f) {
      g_max = metal::max(g_max, part_m[base + size_t(sp)]);
    }
  }
  float g_l = 0.0f;
  float4 go = float4(0.0f);
  for (int sp = 0; sp < p.splits; ++sp) {
    const float lv = part_l[base + size_t(sp)];
    if (lv <= 0.0f) continue;
    const float w = metal::exp(part_m[base + size_t(sp)] - g_max);
    g_l += w * lv;
    const device float* po = part_o + (base + size_t(sp)) * size_t(D) + size_t(lane) * 4u;
    go += w * float4(po[0], po[1], po[2], po[3]);
  }
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  const float4 ov = go * inv_l;
  device OxilBfT* op = out + (size_t(q_idx) * size_t(p.n_q) + size_t(q_h)) * size_t(D) + size_t(lane) * 4u;
  op[0] = bf_st(ov.x); op[1] = bf_st(ov.y); op[2] = bf_st(ov.z); op[3] = bf_st(ov.w);
}

struct SelectParams {
  uint S;
  uint V;
  uint R;
  uint anchor_id;
  uint vocab_prefix;
  uint vocab_tail_start;
  float out_mult;
  float softcap;
  uint norms_is_f16;
  uint pad0;
};

// Stage 1 exact GPU Top-16 across V <= 262,144 split into 64 tiles/row.
// Grid: {1, S, 64}, TG: {256, 1, 1}.
kernel void oxil_dflash_topk16_s1(
    const device OxilBfT* logits [[buffer(0)]],
    device float* tile_vals [[buffer(1)]],
    device uint* tile_ids [[buffer(2)]],
    constant SelectParams& p [[buffer(3)]],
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
      const float v = bf_ld(x_row[j]);
      vals[i] = v;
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

// Stage 2 merge -> writes final sorted `out_ids [S, 16]` & `out_vals [S, 16]` directly to shared RAM!
// Grid: {1, S, 1}, TG: {256, 1, 1}.
kernel void oxil_dflash_topk16_s2(
    const device float* tile_vals [[buffer(0)]],
    const device uint* tile_ids [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    device float* out_vals [[buffer(3)]],
    constant SelectParams& p [[buffer(4)]],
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
        if (p.softcap > 0.0f) scaled = metal::tanh(scaled / p.softcap) * p.softcap;
        const uint real_id = (p.vocab_prefix > 0u && win_id >= p.vocab_prefix)
            ? (p.vocab_tail_start + (win_id - p.vocab_prefix))
            : win_id;
        out_ids[dst] = real_id;
        out_vals[dst] = scaled;
      }
    }
  }
}

// Bilinear transition scorer -> writes `pair_scores [S, 16, 16]` directly to shared RAM!
// Grid: {1, ceil(S*256 / 8), 1}, TG: {256, 1, 1} (8 SGs/TG).
kernel void oxil_dflash_pair_scores(
    const device uint* cand_ids [[buffer(0)]],
    const device OxilBfT* h_proj [[buffer(1)]],
    const device ushort* pred_cb [[buffer(2)]],
    const device ushort* succ_cb [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant SelectParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint idx = tgp.y * 8u + sg;
  const uint total = p.S * 256u;
  if (idx >= total) return;
  const uint c = idx & 15u;
  const uint pv = (idx >> 4u) & 15u;
  const uint s = idx >> 8u;
  const bool nf16 = (p.norms_is_f16 != 0u);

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
  hdr += build_dflash_1cb_ring_q4_source();
  return hdr;
}

}  // namespace oxil::metal
