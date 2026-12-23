#pragma once

#include <string>

namespace oxil::metal {

// 4-Query Shared-KV Ring Attention (`BQ=32` = 4 queries x 8 GQA heads, `BK=32`, TG=256 = 8 SGs):
// 4x less ring KV DRAM traffic, 8x fewer barriers, zero FP16 subnormals, Track C1 Lazy-Ref FP16 `exp2`!
// Grid: {1, n_kv, ceil(blk_len / 4) * splits}, TG: {256, 1, 1}.
inline std::string build_dflash_1cb_ring_q4_source() {
  return R"(
kernel void oxil_dflash_ring_attn_q4_p1(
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
  constexpr uint BK = 32u;
  constexpr uint KV_STRIDE = 136u;
#if OXIL_USE_BF16_HW
  constexpr float kRingLazyH = 6.0f;
#else
  constexpr float kRingLazyH = 8.0f;
#endif
  constexpr float kRingLazyGuard = 14.5f;
  const uint kv_h = tgp.y;
  const uint q_sp = tgp.z;
  const uint q_tile = q_sp / uint(p.splits);
  const uint sp = q_sp % uint(p.splits);
  const uint q_base = q_tile * 4u;
  const uint tid = sg * 32u + lane;
  const uint sg_q = sg >> 1u;
  const uint sg_d = sg & 1u;
  const uint my_q = q_base + sg_q;
  const bool my_q_ok = (my_q < uint(p.blk_len));
  const bool rf16 = (p.ring_is_f16 != 0u);
  const float q_scale = p.scale * 1.4426950408889634f;

  alignas(16) threadgroup OxilAttnMmaT kv_s[BK * KV_STRIDE];
  alignas(16) threadgroup float s_sg[8u * 256u];
  alignas(16) threadgroup OxilAttnMmaT p_s[32u * BK];
  alignas(16) threadgroup float diag_m[4u * 64u];
  threadgroup float row_m[32u];
  threadgroup float row_l[32u];
  threadgroup atomic_uint need_rescale[4u];

  diag_m[tid] = 0.0f;
  if (tid < 32u) { row_m[tid] = -1e30f; row_l[tid] = 0.0f; }

  for (uint r = 0u; r < 8u; ++r) {
    const uint g0 = sg_d * 64u + lane * 2u;
    const uint row32 = sg_q * 8u + r;
    if (my_q_ok) {
      const uint q_h = kv_h * 8u + r;
      const device OxilBfT* qp = q + (size_t(q_h) * size_t(p.blk_len) + size_t(my_q)) * size_t(D);
      kv_s[row32 * KV_STRIDE + g0] = attn_mma_st(bf_ld(qp[g0]) * q_scale);
      kv_s[row32 * KV_STRIDE + g0 + 1u] = attn_mma_st(bf_ld(qp[g0 + 1u]) * q_scale);
    } else {
      kv_s[row32 * KV_STRIDE + g0] = OxilAttnMmaT(0.0f);
      kv_s[row32 * KV_STRIDE + g0 + 1u] = OxilAttnMmaT(0.0f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  OxilAttnSgm q_mat[8];
  simdgroup_float8x8 o_mat[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    simdgroup_load(q_mat[c], kv_s + (sg_q * 8u) * KV_STRIDE + sg_d * 64u + uint(c) * 8u, KV_STRIDE);
    o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const device ushort* rk_head = ring_k + size_t(kv_h) * size_t(p.cap) * size_t(D);
  const device ushort* rv_head = ring_v + size_t(kv_h) * size_t(p.cap) * size_t(D);
  const device OxilBfT* bk_head = blk_k + size_t(kv_h) * size_t(p.blk_len) * size_t(D);
  const device OxilBfT* bv_head = blk_v + size_t(kv_h) * size_t(p.blk_len) * size_t(D);
  const int k_start = (int(sp) * p.ctx_len) / p.splits;
  const int k_end = ((int(sp) + 1) * p.ctx_len) / p.splits;
  const int n_ring_tiles = (k_end - k_start + 31) / 32;
  const int has_blk = (int(sp) == p.splits - 1) ? 1 : 0;
  const int total_tiles = n_ring_tiles + has_blk;
  const uint col4 = (tid & 31u) * 4u;
  const uint row0 = tid >> 5u;

  for (int ti = 0; ti < total_tiles; ++ti) {
    const bool is_blk = (ti == n_ring_tiles);
    const int t0 = is_blk ? 0 : (k_start + ti * 32);
    const int n_valid_tile = is_blk ? p.blk_len : min(32, k_end - t0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) atomic_store_explicit(&need_rescale[tid], 0u, memory_order_relaxed);
#pragma unroll
    for (uint pass = 0u; pass < 4u; ++pass) {
      const uint r_tok = pass * 8u + row0;
      threadgroup vec<OxilAttnMmaT, 4>* dst4 =
          reinterpret_cast<threadgroup vec<OxilAttnMmaT, 4>*>(kv_s + r_tok * KV_STRIDE + col4);
      if (int(r_tok) < n_valid_tile) {
        if (is_blk) {
          dst4[0] = blk_to_mma4(reinterpret_cast<const device vec<OxilBfT, 4>*>(
              bk_head + size_t(t0 + int(r_tok)) * size_t(D) + size_t(col4))[0]);
        } else {
          dst4[0] = ring_to_mma4(reinterpret_cast<const device ushort4*>(
              rk_head + size_t(t0 + int(r_tok)) * size_t(D) + size_t(col4))[0], rf16);
        }
      } else {
        dst4[0] = vec<OxilAttnMmaT, 4>(OxilAttnMmaT(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint d_off = sg_d * 64u + uint(c) * 8u;
      OxilAttnSgm k0, k1, k2, k3;
      simdgroup_load(k0, kv_s +  0u * KV_STRIDE + d_off, KV_STRIDE, ulong2(0, 0), true);
      simdgroup_load(k1, kv_s +  8u * KV_STRIDE + d_off, KV_STRIDE, ulong2(0, 0), true);
      simdgroup_load(k2, kv_s + 16u * KV_STRIDE + d_off, KV_STRIDE, ulong2(0, 0), true);
      simdgroup_load(k3, kv_s + 24u * KV_STRIDE + d_off, KV_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s0, q_mat[c], k0, s0);
      simdgroup_multiply_accumulate(s1, q_mat[c], k1, s1);
      simdgroup_multiply_accumulate(s2, q_mat[c], k2, s2);
      simdgroup_multiply_accumulate(s3, q_mat[c], k3, s3);
    }
    simdgroup_store(s0, s_sg + sg * 256u +  0u, BK);
    simdgroup_store(s1, s_sg + sg * 256u +  8u, BK);
    simdgroup_store(s2, s_sg + sg * 256u + 16u, BK);
    simdgroup_store(s3, s_sg + sg * 256u + 24u, BK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rr = 0u; rr < 4u; ++rr) {
      const uint row32 = sg * 4u + rr;
      const uint ql = row32 >> 3u;
      const uint r = row32 & 7u;
      const uint qi = q_base + ql;
      const int n_val_q = (is_blk && p.is_causal != 0) ? (int(qi) + 1) : n_valid_tile;
      const bool valid = (qi < uint(p.blk_len)) && (int(lane) < n_val_q);
      const uint off = r * BK + lane;
      const float sc = valid ? (s_sg[(ql * 2u) * 256u + off] + s_sg[(ql * 2u + 1u) * 256u + off]) : -1e30f;

      // Zero-re-run Lazy-Ref FP16 exp2 (zero FP16 subnormals, skips simd_max + MMA rescale on >95% of tiles!).
      float m_ref = row_m[row32];
      float alpha = 1.0f;
      bool rescaled = false;
      const bool uninit = (m_ref <= -1e29f);
      float diff = valid ? (sc - m_ref) : -1e30f;
      if (uninit || simd_any(valid && (diff > kRingLazyGuard))) {
        const float tmax = simd_max(sc);
        if (tmax > -1e29f) {
          const float new_ref = tmax - kRingLazyH;
          if (uninit) {
            alpha = 0.0f;
          } else {
            const float dm = m_ref - new_ref;
            alpha = (dm < -126.0f) ? 0.0f : metal::fast::exp2(dm);
            rescaled = (row_l[row32] > 0.0f);
          }
          m_ref = new_ref;
          diff = valid ? (sc - m_ref) : -1e30f;
        }
      }
      const half pv_h = (valid && (m_ref > -1e29f) && (diff >= -14.0f))
          ? metal::fast::exp2(half(diff)) : half(0.0h);
      const float tsum = simd_sum(float(pv_h));
      p_s[row32 * BK + lane] = OxilAttnMmaT(pv_h);
      if (lane == 0u) {
        if (rescaled) atomic_store_explicit(&need_rescale[ql], 1u, memory_order_relaxed);
        diag_m[ql * 64u + r * 8u + r] = alpha;
        row_m[row32] = m_ref;
        row_l[row32] = row_l[row32] * alpha + tsum;
      }
    }
#pragma unroll
    for (uint pass = 0u; pass < 4u; ++pass) {
      const uint r_tok = pass * 8u + row0;
      threadgroup vec<OxilAttnMmaT, 4>* dst4 =
          reinterpret_cast<threadgroup vec<OxilAttnMmaT, 4>*>(kv_s + r_tok * KV_STRIDE + col4);
      if (int(r_tok) < n_valid_tile) {
        if (is_blk) {
          dst4[0] = blk_to_mma4(reinterpret_cast<const device vec<OxilBfT, 4>*>(
              bv_head + size_t(t0 + int(r_tok)) * size_t(D) + size_t(col4))[0]);
        } else {
          dst4[0] = ring_to_mma4(reinterpret_cast<const device ushort4*>(
              rv_head + size_t(t0 + int(r_tok)) * size_t(D) + size_t(col4))[0], rf16);
        }
      } else {
        dst4[0] = vec<OxilAttnMmaT, 4>(OxilAttnMmaT(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&need_rescale[sg_q], memory_order_relaxed) != 0u) {
      simdgroup_float8x8 a_diag;
      simdgroup_load(a_diag, diag_m + sg_q * 64u, 8u);
      for (int c = 0; c < 8; ++c) {
        simdgroup_float8x8 scaled;
        simdgroup_multiply(scaled, a_diag, o_mat[c]);
        o_mat[c] = scaled;
      }
    }
    OxilAttnSgm pm0, pm1, pm2, pm3;
    simdgroup_load(pm0, p_s + (sg_q * 8u) * BK +  0u, BK);
    simdgroup_load(pm1, p_s + (sg_q * 8u) * BK +  8u, BK);
    simdgroup_load(pm2, p_s + (sg_q * 8u) * BK + 16u, BK);
    simdgroup_load(pm3, p_s + (sg_q * 8u) * BK + 24u, BK);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint d_off = sg_d * 64u + uint(c) * 8u;
      OxilAttnSgm v0, v1, v2, v3;
      simdgroup_load(v0, kv_s +  0u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_load(v1, kv_s +  8u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_load(v2, kv_s + 16u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_load(v3, kv_s + 24u * KV_STRIDE + d_off, KV_STRIDE);
      simdgroup_multiply_accumulate(o_mat[c], pm0, v0, o_mat[c]);
      simdgroup_multiply_accumulate(o_mat[c], pm1, v1, o_mat[c]);
      simdgroup_multiply_accumulate(o_mat[c], pm2, v2, o_mat[c]);
      simdgroup_multiply_accumulate(o_mat[c], pm3, v3, o_mat[c]);
    }
  }

  for (uint ep = 0u; ep < 2u; ++ep) {
    const bool in_ep = (sg_q >= ep * 2u) && (sg_q < ep * 2u + 2u);
    if (in_ep) {
      const uint loc_q = sg_q - ep * 2u;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        simdgroup_store(o_mat[c], s_sg + (loc_q * 8u) * D + sg_d * 64u + uint(c) * 8u, D);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (in_ep && my_q_ok) {
      const uint loc_q = sg_q - ep * 2u;
      const uint g0 = sg_d * 64u + lane * 2u;
      for (uint r = 0u; r < 8u; ++r) {
        const uint q_h = kv_h * 8u + r;
        const uint row32 = sg_q * 8u + r;
        const uint so = (loc_q * 8u + r) * D;
        if (p.splits == 1) {
          const float inv_l = (row_l[row32] > 0.0f) ? (1.0f / row_l[row32]) : 0.0f;
          device OxilBfT* op = out_direct + (size_t(my_q) * size_t(p.n_q) + size_t(q_h)) * size_t(D);
          op[g0] = bf_st(s_sg[so + g0] * inv_l);
          op[g0 + 1u] = bf_st(s_sg[so + g0 + 1u] * inv_l);
        } else {
          const size_t slot = (size_t(q_h) * size_t(p.blk_len) + size_t(my_q)) * size_t(p.splits) + size_t(sp);
          device float* po = part_o + slot * size_t(D);
          po[g0] = s_sg[so + g0];
          po[g0 + 1u] = s_sg[so + g0 + 1u];
          if (sg_d == 0u && lane == 0u) {
            part_m[slot] = (row_m[row32] <= -1e29f) ? -1e30f : (row_m[row32] * 0.6931471805599453f);
            part_l[slot] = row_l[row32];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)";
}

}  // namespace oxil::metal
