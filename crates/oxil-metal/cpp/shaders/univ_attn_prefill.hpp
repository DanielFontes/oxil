#pragma once

#include <string>

namespace oxil::metal {

// High-occupancy 4x-fewer-KV-reads FlashAttention-2 prefill kernel (`BQ=64, BKV=32, TG=512`).
// 16 simdgroups arranged as `8 (Q) x 2 (D)`:
// - Each SG keeps the exact zero-spill `8 x (D/2)` register tile (`o_acc[8]`, `q_mat_t[8]`).
// - All 512 threads load the entire `32 x D` K/V tile in ONE single coalesced pass (`0` loops!).
// - `S_s` (16,384 B) is triple-reused as `Q_init[64*128]` half, `S_s[16*256]` float, and 2-pass
//   epilogue `out_s[32*128]` float -> total SRAM = 31,264 B (<= 32 KB limit -> 16 SGs/core!).
// - Cuts KV cache bandwidth and TQ4 dequantization by 4x on Qwen3 (16 tok/TG) and Glimmer (4 tok/TG).
// Grid: {num_splits, (M * gqa + 63) / 64, n_kv}, TG: {512, 1, 1}.
inline std::string build_univ_attn_prefill_source() {
  return R"(
template <uint BQ, uint NSG>
inline void univ_flash_attn_prefill_impl(
    const device OxilBfT* q_buf,
    const device uint8_t* k_cache,
    const device uint8_t* v_cache,
    device OxilBfT* direct_out,
    device float* partial_out,
    device float* partial_m,
    device float* partial_l,
    constant UnivAttnParams& p,
    constant uint* ancestors,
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
  constexpr uint Q_STRIDE = 128u;
  constexpr uint NQ_SG = NSG >> 1u;
  constexpr uint LD_PASSES = (NSG == 16u) ? 1u : 2u;
  const uint split_id = tgp.x;
  const uint kvh = tgp.z;
  const uint D = p.head_dim;
  const uint n_blks = D >> 5u;
  const uint n_halves = D >> 6u;
  const uint n_d8 = D >> 4u;
  const uint d_half = D >> 1u;
  const uint gqa = p.n_q / p.n_kv;
  const uint total_q = p.M * gqa;
  const uint num_q_tiles = (total_q + BQ - 1u) / BQ;
  const uint q_tile = (p.is_sliding == 0u && tgp.y < num_q_tiles) ? (num_q_tiles - 1u - tgp.y) : tgp.y;
  const uint q_tile_base = q_tile * BQ;
  if (q_tile_base >= total_q) return;

  const uint q_idx_max = metal::min(total_q - 1u, q_tile_base + BQ - 1u);
  const uint tok_min = q_tile_base / gqa;
  const uint tok_max = q_idx_max / gqa;
  // Full prefix tiles share contiguous KV across queries. Only the last
  // <=16 physical positions require a per-query ancestor bit test.
  const bool tree = p.pad0 != 0u;
  const uint min_q_pos_tile = p.pos_base + (tree ? 0u : tok_min);
  const uint max_k_end = p.pos_base + tok_max + 1u;
  const uint min_k_start = (p.sliding_window > 0u && min_q_pos_tile + 1u > p.sliding_window)
      ? (min_q_pos_tile + 1u - p.sliding_window) : 0u;
  const uint max_k_start_tile = (p.sliding_window > 0u && max_k_end > p.sliding_window)
      ? (max_k_end - p.sliding_window) : 0u;
  const uint tile_span = (max_k_end > min_k_start) ? (max_k_end - min_k_start) : 0u;
  const uint chunk = (tile_span + p.num_splits - 1u) / p.num_splits;
  const uint s_begin = min_k_start + split_id * chunk;
  const uint s_end = metal::min(max_k_end, s_begin + chunk);

  const uint tid = sg * 32u + lane;
  const uint sg_q = sg >> 1u;
  const uint sg_d = sg & 1u;
  diag_m[tid] = 0.0f;

  // Stage Q (BQ rows x D) into S_s (BQ * 128 mma_t == NSG * 256 float exact!).
  threadgroup OxilAttnMmaT* Q_init = reinterpret_cast<threadgroup OxilAttnMmaT*>(S_s);
  float q_unscale[4], m_i[4], l_i[4];
  uint q_pos_r[4], k_start_r[4], mask[4];
  bool q_ok_r[4];
  for (uint rr = 0u; rr < 4u; ++rr) {
    const uint local_q = sg * 4u + rr;
    const uint q_idx = q_tile_base + local_q;
    q_ok_r[rr] = (q_idx < total_q);
    mask[rr] = 0u;
    m_i[rr] = -1e30f;
    l_i[rr] = 0.0f;
    if (q_ok_r[rr]) {
      const uint tok = q_idx / gqa;
      const uint qh = kvh * gqa + (q_idx % gqa);
      mask[rr] = tree ? ancestors[tok] : 0u;
      q_pos_r[rr] = p.pos_base + (tree ? popcount(mask[rr]) - 1u : tok);
      k_start_r[rr] = (p.sliding_window > 0u && (q_pos_r[rr] + 1u) > p.sliding_window)
          ? (q_pos_r[rr] + 1u - p.sliding_window) : 0u;
      const device OxilBfT* qp = q_buf + (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D);
      const float q_scale = p.attn_scale * 1.4426950408889634f;
#if OXIL_USE_BF16_HW
      q_unscale[rr] = 1.0f;
      for (uint b = 0u; b < n_blks; ++b) {
        Q_init[local_q * Q_STRIDE + b * 32u + lane] = bfloat(bf_ld(qp[b * 32u + lane]) * q_scale);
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
        Q_init[local_q * Q_STRIDE + b * 32u + lane] = half(qv[b] * qs);
      }
#endif
    } else {
      q_pos_r[rr] = 0u;
      k_start_r[rr] = 0u;
      q_unscale[rr] = 1.0f;
      for (uint b = 0u; b < n_blks; ++b) {
        Q_init[local_q * Q_STRIDE + b * 32u + lane] = OxilAttnMmaT(0.0f);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  OxilAttnSgm q_mat_t[8];
  simdgroup_float8x8 o_acc[8];
#pragma unroll
  for (uint c = 0u; c < 8u; ++c) {
    if (c < n_d8) {
      simdgroup_load(q_mat_t[c], Q_init + (sg_q * 8u) * Q_STRIDE + sg_d * d_half + c * 8u,
                     Q_STRIDE, ulong2(0, 0), true);
    }
    o_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t kv_head_bytes = (p.kv_mode == 0u) ? size_t(D * 2u) : size_t((D >> 1u) + n_blks * 2u);
  const device uint8_t* kc_h = k_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const device uint8_t* vc_h = v_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const bool pow2_slide = (p.is_sliding != 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
  const uint kv_mask = p.kv_cap - 1u;
  const uint kr = tid >> 4u;
  const uint dh = (tid >> 3u) & 1u;
  const uint kc8 = (tid & 7u) * 8u;
  const uint sg_q_r = sg >> 1u;
  const uint r_sg_off = (sg & 1u) * 4u;
  const uint s_pair0 = (sg_q_r * 2u) * S_SG;
  const uint s_pair1 = s_pair0 + S_SG;

  for (uint kb = s_begin; kb < s_end; kb += 32u) {
    const uint k_cnt = metal::min(32u, s_end - kb);
    if (tid < NQ_SG) atomic_store_explicit(&need_rescale_s[tid], 0u, memory_order_relaxed);
    if (dh < n_halves) {
#pragma unroll
      for (uint pass = 0u; pass < LD_PASSES; ++pass) {
        const uint r = pass * 16u + kr;
        load_kv_tile_8(kc_h, kb, k_cnt, dh, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask,
                       p.kv_mode, kv_head_bytes, r, kc8, KV_s + r * KV_STRIDE + dh * 64u + kc8);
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
    const bool full_interior = (k_cnt == 32u) && (kb + 31u <= min_q_pos_tile) && (kb >= max_k_start_tile);
    const uint k_s_off = lane * S_STRIDE;
    for (uint rr = 0u; rr < 4u; ++rr) {
      const uint local_q = sg * 4u + rr;
      const uint r_loc = r_sg_off + rr;
      const bool valid = q_ok_r[rr] && (full_interior || (lane < k_cnt &&
          (tree && kp >= p.pos_base ? ((mask[rr] >> ((kp - p.pos_base) & 15u)) & 1u) != 0u
                                     : kp <= q_pos_r[rr] && kp >= k_start_r[rr])));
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
    if (dh < n_halves) {
#pragma unroll
      for (uint pass = 0u; pass < LD_PASSES; ++pass) {
        const uint r = pass * 16u + kr;
        load_kv_tile_8(vc_h, kb, k_cnt, dh, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask,
                       p.kv_mode, kv_head_bytes, r, kc8, KV_s + r * KV_STRIDE + dh * 64u + kc8);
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

  // 2-pass epilogue reusing S_s (BQ/2 rows x 128 floats): pass 0 = first half sg_q, pass 1 = second half.
  constexpr uint HALF_SG_Q = NQ_SG >> 1u;
  constexpr uint HALF_BQ = BQ >> 1u;
  for (uint ep = 0u; ep < 2u; ++ep) {
    const uint q_base_ep = ep * HALF_SG_Q;
    const bool in_ep = (sg_q >= q_base_ep) && (sg_q < q_base_ep + HALF_SG_Q);
    if (in_ep) {
#pragma unroll
      for (uint c = 0u; c < 8u; ++c) {
        if (c >= n_d8) break;
        simdgroup_store(o_acc[c], S_s + ((sg_q - q_base_ep) * 8u) * Q_STRIDE + sg_d * d_half + c * 8u, Q_STRIDE);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (in_ep) {
      for (uint rr = 0u; rr < 4u; ++rr) {
        if (!q_ok_r[rr]) continue;
        const uint local_q = sg * 4u + rr;
        const uint ep_q = local_q - ep * HALF_BQ;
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
            dst[d] = bf_st(S_s[ep_q * Q_STRIDE + d] * inv_l);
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
            dst[d] = S_s[ep_q * Q_STRIDE + d] * kPUnscale;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void univ_flash_attn_prefill_bq64(
    const device OxilBfT* q_buf [[buffer(0)]],
    const device uint8_t* k_cache [[buffer(1)]],
    const device uint8_t* v_cache [[buffer(2)]],
    device OxilBfT* direct_out [[buffer(3)]],
    device float* partial_out [[buffer(4)]],
    device float* partial_m [[buffer(5)]],
    device float* partial_l [[buffer(6)]],
    constant UnivAttnParams& p [[buffer(7)]],
    constant uint* ancestors [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup OxilAttnMmaT KV_s[32 * 136];
  alignas(16) threadgroup float S_s[16 * 256];
  alignas(16) threadgroup OxilAttnMmaT P_s[64 * 32];
  alignas(16) threadgroup float diag_m[8 * 64];
  threadgroup atomic_uint need_rescale_s[8];
  univ_flash_attn_prefill_impl<64u, 16u>(
      q_buf, k_cache, v_cache, direct_out, partial_out, partial_m, partial_l, p, ancestors, tgp, sg, lane,
      KV_s, S_s, P_s, diag_m, need_rescale_s);
}

// Spill-safe M1/M2 (Apple7/8) prefill variant: BQ=32, BKV=32, TG=256 (19.5 KB SRAM!).
kernel void univ_flash_attn_prefill_bq32(
    const device OxilBfT* q_buf [[buffer(0)]],
    const device uint8_t* k_cache [[buffer(1)]],
    const device uint8_t* v_cache [[buffer(2)]],
    device OxilBfT* direct_out [[buffer(3)]],
    device float* partial_out [[buffer(4)]],
    device float* partial_m [[buffer(5)]],
    device float* partial_l [[buffer(6)]],
    constant UnivAttnParams& p [[buffer(7)]],
    constant uint* ancestors [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup OxilAttnMmaT KV_s[32 * 136];
  alignas(16) threadgroup float S_s[8 * 256];
  alignas(16) threadgroup OxilAttnMmaT P_s[32 * 32];
  alignas(16) threadgroup float diag_m[4 * 64];
  threadgroup atomic_uint need_rescale_s[4];
  univ_flash_attn_prefill_impl<32u, 8u>(
      q_buf, k_cache, v_cache, direct_out, partial_out, partial_m, partial_l, p, ancestors, tgp, sg, lane,
      KV_s, S_s, P_s, diag_m, need_rescale_s);
}
)";
}

}  // namespace oxil::metal
