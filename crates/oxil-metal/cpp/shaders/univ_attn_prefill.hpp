#pragma once

#include <string>

namespace oxil::metal {

// High-occupancy 4x-fewer-KV-reads FlashAttention-2 prefill kernel (`BQ=64/32, BKV=32, TG=512/256`):
// - Zero-re-run Track C1 Lazy-Ref FP16 `exp2` (`H=8` Apple7/8, `H=6` Apple9+, `E_guard=14.5`)
// - Unmasked whole-page fast path `[whole_begin, whole_end)`
// - 4 MiB L2 multi-pass (`pass_page_begin/end`, `resumes`/`pauses` via `partial_out/m/l` reusing `S_s`!)
// - 1D KV-head-grouped grid (`pass_flags & 4`: `{q_tiles * n_kv, splits, 1}`) + legacy 3D grid compat
// - Supports BF16 (`0`), TQ4 sym (`1`), `q4_gs32_zpf16` asym (`2`), `q_kvh_major`, and fused `attn_gate`!
// Total SRAM stays 31,264 B on bq64 (<= 32 KB -> 16 SGs/core) and 19.5 KB on bq32!
inline std::string build_univ_attn_prefill_source() {
  return R"(
template <uint NSG, bool WHOLE_PAGE>
inline void univ_prefill_page_step(
    const device uint8_t* kc_h, const device uint8_t* vc_h,
    uint kb, uint k_cnt, uint n_halves, uint n_d8, uint d_half, uint D,
    bool pow2_slide, uint kv_mask, size_t kv_head_bytes,
    uint kr, uint dh, uint kc8, uint tid, uint sg, uint lane,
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
  constexpr uint NQ_SG = NSG >> 1u;
  constexpr uint LD_PASSES = (NSG == 16u) ? 1u : 2u;
  if (tid < NQ_SG) atomic_store_explicit(&need_rescale_s[tid], 0u, memory_order_relaxed);
  if (dh < n_halves) {
#pragma unroll
    for (uint pass = 0u; pass < LD_PASSES; ++pass) {
      const uint r = pass * 16u + kr;
      load_kv_tile_8<WHOLE_PAGE>(kc_h, kb, k_cnt, dh, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask,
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
  const uint k_s_off = lane * S_STRIDE;
  for (uint rr = 0u; rr < 4u; ++rr) {
    const uint local_q = sg * 4u + rr;
    const uint r_loc = r_sg_off + rr;
    bool valid = q_ok_r[rr];
    if (!WHOLE_PAGE && valid) {
      valid = (lane < k_cnt) && (kp >= k_start_r[rr]) &&
          ((p.tree_active != 0u) ? univ_tree_vis(p, tok_r[rr], kp) : (kp <= q_pos_r[rr]));
    }
    const float sv = valid
        ? ((S_s[s_pair0 + k_s_off + r_loc] + S_s[s_pair1 + k_s_off + r_loc]) * q_unscale[rr])
        : -1e30f;
    univ_lazy_softmax_row(sv, valid, local_q, r_loc, sg_q_r, lane,
                          m_i[rr], l_i[rr], P_s, diag_m, need_rescale_s);
  }
  if (dh < n_halves) {
#pragma unroll
    for (uint pass = 0u; pass < LD_PASSES; ++pass) {
      const uint r = pass * 16u + kr;
      load_kv_tile_8<WHOLE_PAGE>(vc_h, kb, k_cnt, dh, D, p.kv_cap, p.is_sliding, pow2_slide, kv_mask,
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
    const device OxilBfT* attn_gate,
    uint3 tgp,
    uint sg,
    uint lane,
    threadgroup OxilAttnMmaT* KV_s,
    threadgroup float* S_s,
    threadgroup OxilAttnMmaT* P_s,
    threadgroup float* diag_m,
    threadgroup atomic_uint* need_rescale_s) {
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2   = 0.6931471805599453f;
  constexpr uint S_SG = 256u;
  constexpr uint Q_STRIDE = 128u;
  constexpr uint NQ_SG = NSG >> 1u;
  constexpr uint HALF_SG_Q = NQ_SG >> 1u;
  constexpr uint HALF_BQ = BQ >> 1u;

  const uint D = p.head_dim;
  const uint n_blks = D >> 5u, n_halves = D >> 6u, n_d8 = D >> 4u, d_half = D >> 1u;
  const uint gqa = p.n_q / p.n_kv;
  const uint total_q = p.M * gqa;
  const uint num_q_tiles = (total_q + BQ - 1u) / BQ;

  // Support both 1D KV-head-grouped grid (`pass_flags & 4`: {q_tiles*n_kv, splits, 1}) and legacy 3D grid.
  const bool grid_1d = (p.pass_flags & 4u) != 0u;
  const uint split_id = grid_1d ? tgp.y : tgp.x;
  const uint kvh = grid_1d ? (tgp.x / num_q_tiles) : tgp.z;
  const uint q_tile_raw = grid_1d ? (tgp.x - kvh * num_q_tiles) : tgp.y;
  if (kvh >= p.n_kv || q_tile_raw >= num_q_tiles) return;
  const uint q_tile = (p.is_sliding == 0u) ? (num_q_tiles - 1u - q_tile_raw) : q_tile_raw;
  const uint q_tile_base = q_tile * BQ;
  if (q_tile_base >= total_q) return;

  const bool resumes = (p.pass_flags & 1u) != 0u;
  const bool pauses  = (p.pass_flags & 2u) != 0u;
  const uint q_idx_max = metal::min(total_q - 1u, q_tile_base + BQ - 1u);
  const uint tok_min = q_tile_base / gqa;
  const uint tok_max = q_idx_max / gqa;
  const uint min_q_pos_tile = (p.tree_active != 0u) ? p.pos_base : (p.pos_base + tok_min);
  const uint max_k_end = (p.tree_active != 0u) ? (p.pos_base + p.M) : (p.pos_base + tok_max + 1u);
  const uint min_k_start = (p.sliding_window > 0u && (min_q_pos_tile + 1u) > p.sliding_window)
      ? (min_q_pos_tile + 1u - p.sliding_window) : 0u;
  const uint max_k_start_tile = (p.sliding_window > 0u && max_k_end > p.sliding_window)
      ? (max_k_end - p.sliding_window) : 0u;
  const uint tile_span = (max_k_end > min_k_start) ? (max_k_end - min_k_start) : 0u;
  const uint chunk = (tile_span + p.num_splits - 1u) / p.num_splits;
  uint s_begin = metal::min(max_k_end, min_k_start + split_id * chunk);
  uint s_end = metal::min(max_k_end, s_begin + chunk);
  if (p.pass_page_end > p.pass_page_begin) {
    s_begin = metal::max(s_begin, p.pass_page_begin * 32u);
    s_end = metal::min(s_end, p.pass_page_end * 32u);
  }

  // Empty-pass fast exits for 4 MiB L2 multi-pass causal upper triangle!
  if (resumes && s_begin >= s_end) {
    if (pauses) return;
    if (p.num_splits == 1u) {
      for (uint rr = 0u; rr < 4u; ++rr) {
        const uint q_idx = q_tile_base + sg * 4u + rr;
        if (q_idx >= total_q) continue;
        const uint tok = q_idx / gqa;
        const uint qh = kvh * gqa + (q_idx % gqa);
        const size_t base_idx = size_t(tok) * size_t(p.n_q) + size_t(qh);
        const float lv = partial_l[base_idx];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        const size_t out_off = base_idx * size_t(D);
        const device float* po = partial_out + out_off;
        device OxilBfT* dst = direct_out + out_off;
        for (uint b = 0u; b < n_blks; ++b) {
          const uint d = b * 32u + lane;
          dst[d] = oxil_attn_out_st(po[d] * inv_l, attn_gate, out_off + size_t(d), p.has_attn_gate);
        }
      }
      return;
    }
  }

  const uint tid = sg * 32u + lane;
  const uint sg_q = sg >> 1u, sg_d = sg & 1u;
  diag_m[tid] = 0.0f;

  // Stage Q (BQ rows x D) into S_s (BQ * 128 mma_t == NSG * 256 float exact!).
  threadgroup OxilAttnMmaT* Q_init = reinterpret_cast<threadgroup OxilAttnMmaT*>(S_s);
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
      q_pos_r[rr] = p.pos_base + tok;
      k_start_r[rr] = (p.sliding_window > 0u && (lpos + 1u) > p.sliding_window)
          ? (lpos + 1u - p.sliding_window) : 0u;
      const device OxilBfT* qp = univ_q_row_ptr(q_buf, tok, qh, kvh, gqa, p);
      const float q_scale = p.attn_scale * kLog2E;
#if OXIL_USE_BF16_HW
      q_unscale[rr] = 1.0f;
      for (uint b = 0u; b < n_blks; ++b) {
        Q_init[local_q * Q_STRIDE + b * 32u + lane] = bfloat(bf_ld(qp[b * 32u + lane]) * q_scale);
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
      for (uint b = 0u; b < n_blks; ++b) Q_init[local_q * Q_STRIDE + b * 32u + lane] = half(qv[b] * qs);
#endif
    } else {
      tok_r[rr] = 0u; q_pos_r[rr] = 0u; k_start_r[rr] = 0u; q_unscale[rr] = 1.0f;
      for (uint b = 0u; b < n_blks; ++b) Q_init[local_q * Q_STRIDE + b * 32u + lane] = OxilAttnMmaT(0.0f);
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

  // 2-pass L2 multi-pass RESUME reusing S_s (0 extra SRAM!): reload (o_acc, m_i, l_i) from partials.
  if (resumes) {
    for (uint ep = 0u; ep < 2u; ++ep) {
      const uint q_base_ep = ep * HALF_SG_Q;
      const bool in_ep = (sg_q >= q_base_ep) && (sg_q < q_base_ep + HALF_SG_Q);
      if (in_ep) {
        for (uint rr = 0u; rr < 4u; ++rr) {
          const uint local_q = sg * 4u + rr;
          const uint ep_q = local_q - ep * HALF_BQ;
          if (q_ok_r[rr]) {
            const uint q_idx = q_tile_base + local_q;
            const uint tok = q_idx / gqa;
            const uint qh = kvh * gqa + (q_idx % gqa);
            const size_t base_idx = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.num_splits) + size_t(split_id);
            const float pm_v = partial_m[base_idx];
            m_i[rr] = (pm_v <= -1e29f) ? -1e30f : (pm_v * kLog2E);
            l_i[rr] = partial_l[base_idx];
            const device float* po = partial_out + base_idx * size_t(D);
            for (uint b = 0u; b < n_blks; ++b) {
              const uint d = b * 32u + lane;
              S_s[ep_q * Q_STRIDE + d] = po[d];
            }
          } else {
            for (uint b = 0u; b < n_blks; ++b) S_s[ep_q * Q_STRIDE + b * 32u + lane] = 0.0f;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (in_ep) {
#pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
          if (c >= n_d8) break;
          simdgroup_load(o_acc[c], S_s + ((sg_q - q_base_ep) * 8u) * Q_STRIDE + sg_d * d_half + c * 8u, Q_STRIDE);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const size_t kv_head_bytes = size_t(univ_kv_head_bytes(D, p.kv_mode));
  const device uint8_t* kc_h = k_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const device uint8_t* vc_h = v_cache + size_t(kvh) * size_t(p.kv_cap) * kv_head_bytes;
  const bool pow2_slide = (p.is_sliding != 0u) && ((p.kv_cap & (p.kv_cap - 1u)) == 0u);
  const uint kv_mask = p.kv_cap - 1u;
  const uint kr = tid >> 4u, dh = (tid >> 3u) & 1u, kc8 = (tid & 7u) * 8u;
  const uint sg_q_r = sg >> 1u, r_sg_off = (sg & 1u) * 4u;
  const uint s_pair0 = (sg_q_r * 2u) * S_SG, s_pair1 = s_pair0 + S_SG;

  if (s_begin < s_end) {
    const uint unmasked_lo = metal::max(s_begin, max_k_start_tile);
    uint unmasked_hi = metal::min(s_end, min_q_pos_tile + 1u);
    if (p.tree_active != 0u) unmasked_hi = metal::min(unmasked_hi, p.pos_base);
    const uint lo_off = (unmasked_lo > s_begin) ? (unmasked_lo - s_begin) : 0u;
    uint whole_begin = s_begin + ((lo_off + 31u) & ~31u);
    uint whole_end = (unmasked_hi > s_begin) ? (s_begin + ((unmasked_hi - s_begin) & ~31u)) : s_begin;
    if (whole_end < whole_begin) whole_begin = whole_end;

    for (uint kb = s_begin; kb < whole_begin; kb += 32u) {
      univ_prefill_page_step<NSG, false>(kc_h, vc_h, kb, metal::min(32u, s_end - kb), n_halves, n_d8, d_half, D,
          pow2_slide, kv_mask, kv_head_bytes, kr, dh, kc8, tid, sg, lane, sg_q, sg_d, sg_q_r, r_sg_off,
          s_pair0, s_pair1, p, q_mat_t, o_acc, q_unscale, tok_r, q_pos_r, k_start_r, q_ok_r,
          m_i, l_i, KV_s, S_s, P_s, diag_m, need_rescale_s);
    }
    for (uint kb = whole_begin; kb < whole_end; kb += 32u) {
      univ_prefill_page_step<NSG, true>(kc_h, vc_h, kb, 32u, n_halves, n_d8, d_half, D,
          pow2_slide, kv_mask, kv_head_bytes, kr, dh, kc8, tid, sg, lane, sg_q, sg_d, sg_q_r, r_sg_off,
          s_pair0, s_pair1, p, q_mat_t, o_acc, q_unscale, tok_r, q_pos_r, k_start_r, q_ok_r,
          m_i, l_i, KV_s, S_s, P_s, diag_m, need_rescale_s);
    }
    for (uint kb = whole_end; kb < s_end; kb += 32u) {
      univ_prefill_page_step<NSG, false>(kc_h, vc_h, kb, metal::min(32u, s_end - kb), n_halves, n_d8, d_half, D,
          pow2_slide, kv_mask, kv_head_bytes, kr, dh, kc8, tid, sg, lane, sg_q, sg_d, sg_q_r, r_sg_off,
          s_pair0, s_pair1, p, q_mat_t, o_acc, q_unscale, tok_r, q_pos_r, k_start_r, q_ok_r,
          m_i, l_i, KV_s, S_s, P_s, diag_m, need_rescale_s);
    }
  }

  // 2-pass epilogue reusing S_s (BQ/2 rows x 128 floats): write partials if pausing/splitting, else final gated BF16!
  const bool write_partial = pauses || (p.num_splits > 1u);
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
        if (!write_partial) {
          const float inv_l = (l_i[rr] > 0.0f) ? (1.0f / l_i[rr]) : 0.0f;
          const size_t out_off = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(D);
          device OxilBfT* dst = direct_out + out_off;
          for (uint b = 0u; b < n_blks; ++b) {
            const uint d = b * 32u + lane;
            dst[d] = oxil_attn_out_st(S_s[ep_q * Q_STRIDE + d] * inv_l, attn_gate, out_off + size_t(d), p.has_attn_gate);
          }
        } else {
          const size_t base_idx = (size_t(tok) * size_t(p.n_q) + size_t(qh)) * size_t(p.num_splits) + size_t(split_id);
          if (lane == 0u) {
            partial_m[base_idx] = (m_i[rr] <= -1e29f) ? -1e30f : (m_i[rr] * kLn2);
            partial_l[base_idx] = l_i[rr];
          }
          device float* dst = partial_out + base_idx * size_t(D);
          for (uint b = 0u; b < n_blks; ++b) {
            const uint d = b * 32u + lane;
            dst[d] = S_s[ep_q * Q_STRIDE + d];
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
    const device OxilBfT* attn_gate [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup OxilAttnMmaT KV_s[32 * 136];
  alignas(16) threadgroup float S_s[16 * 256];
  alignas(16) threadgroup OxilAttnMmaT P_s[64 * 32];
  alignas(16) threadgroup float diag_m[8 * 64];
  threadgroup atomic_uint need_rescale_s[8];
  univ_flash_attn_prefill_impl<64u, 16u>(
      q_buf, k_cache, v_cache, direct_out, partial_out, partial_m, partial_l, p, attn_gate, tgp, sg, lane,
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
    const device OxilBfT* attn_gate [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup OxilAttnMmaT KV_s[32 * 136];
  alignas(16) threadgroup float S_s[8 * 256];
  alignas(16) threadgroup OxilAttnMmaT P_s[32 * 32];
  alignas(16) threadgroup float diag_m[4 * 64];
  threadgroup atomic_uint need_rescale_s[4];
  univ_flash_attn_prefill_impl<32u, 8u>(
      q_buf, k_cache, v_cache, direct_out, partial_out, partial_m, partial_l, p, attn_gate, tgp, sg, lane,
      KV_s, S_s, P_s, diag_m, need_rescale_s);
}
)";
}

}  // namespace oxil::metal
