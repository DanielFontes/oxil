#pragma once

#include "qwen4_hc_ple.hpp"

#include <string>

namespace oxil::metal {

// Clean-room direct Metal QSA indexer scoring (1-stage & 2-level Quest) and parallel radix Top-K.
inline std::string build_qwen4_qsa_select_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += R"(
struct Q4QsaSelectParams {
  uint L;
  uint n_blk;
  uint past_len;
  uint compress;
  uint k_sel;
  uint h_idx;
  uint d_idx;
  uint n_pages_total;
  uint valid_pages;
  uint page_blk;
  uint k_pages;
  float inv_sqrt_d;
};

// Exact FP32 QSA block scoring (`D_IDX = 128`): 16 blocks/TG (4/SG), SRAM-cached `q_rot` in strips of 8 for L<=16, H<=4.
// Grid: {ceil(n_blk / 16), 1, 1}, TG: {128, 1, 1} (4 SGs/TG).
kernel void oxil_q4_qsa_score_blocks(
    const device OxilActT* q_rot [[buffer(0)]],
    const device OxilActT* k_pool [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant Q4QsaSelectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const bool cache_q = (p.h_idx <= 4u);
  threadgroup vec<OxilActT, 4> q_s[4u * 8u * 32u];

  const uint b0 = tgp.x * 16u + sg * 4u;
  const uint complete_max = (p.past_len + p.L) / p.compress;

  bool v[4] = {false, false, false, false};
  float4 kv[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  bool any_v = false;
  if (b0 < p.n_blk) {
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const uint blk = b0 + j;
      v[j] = (blk < p.n_blk && blk < complete_max);
      if (v[j]) {
        const device OxilActT* kp = k_pool + size_t(blk) * 128u + size_t(lane) * 4u;
        kv[j] = float4(act_ld(kp[0]), act_ld(kp[1]), act_ld(kp[2]), act_ld(kp[3]));
        any_v = true;
      } else if (blk < p.n_blk && lane == 0u) {
        for (uint qi = 0u; qi < p.L; ++qi) {
          scores[size_t(qi) * size_t(p.n_blk) + size_t(blk)] = -1.0f;
        }
      }
    }
  }

  for (uint q0 = 0u; q0 < p.L; q0 += 8u) {
    const uint q_cnt = metal::min(8u, p.L - q0);
    if (cache_q) {
      const uint stride_h = q_cnt * 32u;
      const uint total_v4 = p.h_idx * stride_h;
      for (uint idx = tid; idx < total_v4; idx += 128u) {
        const uint h_ld = idx / stride_h;
        const uint rem = idx - h_ld * stride_h;
        const uint qi_loc = rem >> 5u;
        const uint l_ld = rem & 31u;
        const device OxilActT* qp =
            q_rot + (size_t(h_ld) * size_t(p.L) + size_t(q0 + qi_loc)) * 128u + size_t(l_ld) * 4u;
        q_s[idx] = vec<OxilActT, 4>(qp[0], qp[1], qp[2], qp[3]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (any_v) {
      for (uint qi_loc = 0u; qi_loc < q_cnt; ++qi_loc) {
        const uint qi = q0 + qi_loc;
        const uint complete = metal::min((p.past_len + qi + 1u) / p.compress, p.n_blk);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (uint h = 0u; h < p.h_idx; ++h) {
          float4 qf;
          if (cache_q) {
            const vec<OxilActT, 4> qr = q_s[(h * q_cnt + qi_loc) * 32u + lane];
            qf = float4(act_ld(qr[0]), act_ld(qr[1]), act_ld(qr[2]), act_ld(qr[3]));
          } else {
            const device OxilActT* qp =
                q_rot + (size_t(h) * size_t(p.L) + size_t(qi)) * 128u + size_t(lane) * 4u;
            qf = float4(act_ld(qp[0]), act_ld(qp[1]), act_ld(qp[2]), act_ld(qp[3]));
          }
          const float d0 = simd_sum(metal::dot(qf, kv[0]));
          const float d1 = simd_sum(metal::dot(qf, kv[1]));
          const float d2 = simd_sum(metal::dot(qf, kv[2]));
          const float d3 = simd_sum(metal::dot(qf, kv[3]));
          if (d0 > 0.0f) t0 += d0;
          if (d1 > 0.0f) t1 += d1;
          if (d2 > 0.0f) t2 += d2;
          if (d3 > 0.0f) t3 += d3;
        }
        if (lane == 0u) {
          const float ts[4] = {t0, t1, t2, t3};
#pragma unroll
          for (uint j = 0u; j < 4u; ++j) {
            if (v[j]) {
              const uint blk = b0 + j;
              scores[size_t(qi) * size_t(p.n_blk) + size_t(blk)] =
                  (blk < complete) ? (ts[j] * p.inv_sqrt_d) : -1.0f;
            }
          }
        }
      }
    }
    if (cache_q && q0 + 8u < p.L) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// RoPE-aware 2-level Quest super-page scoring (`L <= 16`, `D_IDX = 128`).
// Grid: {ceil(n_pages_total / 4), 1, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_qsa_score_pages(
    const device OxilActT* q_rot [[buffer(0)]],
    const device OxilActT* page_bounds [[buffer(1)]],
    device float* page_scores [[buffer(2)]],
    constant Q4QsaSelectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint page = tgp.x * 4u + sg;
  if (page >= p.n_pages_total) return;
  const uint complete_max = (p.past_len + p.L) / p.compress;
  const uint active_max = (complete_max + p.page_blk - 1u) / p.page_blk;
  if (page >= active_max) {
    if (lane == 0u) {
      for (uint qi = 0u; qi < p.L; ++qi) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = -1.0f;
    }
    return;
  }
  const bool has_b = page < p.valid_pages;
  float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;
  float mx0 = 0.0f, mx1 = 0.0f, mx2 = 0.0f, mx3 = 0.0f, rmax = 0.0f;
  if (has_b) {
    const device OxilActT* bp = page_bounds + size_t(page) * 288u;
    mn0 = act_ld(bp[lane]); mn1 = act_ld(bp[lane + 32u]);
    mn2 = act_ld(bp[lane + 64u]); mn3 = act_ld(bp[lane + 96u]);
    mx0 = act_ld(bp[128u + lane]); mx1 = act_ld(bp[160u + lane]);
    mx2 = act_ld(bp[192u + lane]); mx3 = act_ld(bp[224u + lane]);
    rmax = act_ld(bp[256u + lane]);
  }
  for (uint qi = 0u; qi < p.L; ++qi) {
    const uint complete = (p.past_len + qi + 1u) / p.compress;
    const uint active_p = (complete + p.page_blk - 1u) / p.page_blk;
    const uint full_p = complete / p.page_blk;
    if (page >= active_p) {
      if (lane == 0u) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = -1.0f;
      continue;
    }
    if (page >= full_p || !has_b) {
      if (lane == 0u) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = as_type<float>(0x7F7FFFFFu);
      continue;
    }
    float total = 0.0f;
    for (uint h = 0u; h < p.h_idx; ++h) {
      const device OxilActT* qp = q_rot + (size_t(h) * size_t(p.L) + size_t(qi)) * 128u;
      const float q0 = act_ld(qp[lane]), q1 = act_ld(qp[lane + 32u]);
      const float q2 = act_ld(qp[lane + 64u]), q3 = act_ld(qp[lane + 96u]);
      const float box_r = metal::max(q0 * mn0, q0 * mx0) + metal::max(q1 * mn1, q1 * mx1);
      const float cs_r = metal::sqrt(q0 * q0 + q1 * q1) * rmax;
      const float dot = simd_sum(metal::min(box_r, cs_r)
          + metal::max(q2 * mn2, q2 * mx2) + metal::max(q3 * mn3, q3 * mx3));
      if (dot > 0.0f) total += dot;
    }
    if (lane == 0u) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = total * p.inv_sqrt_d;
  }
}

// Scores candidate blocks inside top Quest pages -> writes `cand_scores [L, n_cand]`.
// 16 candidates/TG (4/SG), SRAM-cached `q_rot[0..h_idx)[qi]` (<= 2 KB).
// Grid: {ceil(n_cand / 16), L, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_qsa_score_cand(
    const device OxilActT* q_rot [[buffer(0)]],
    const device OxilActT* k_pool [[buffer(1)]],
    const device int* page_ids [[buffer(2)]],
    device float* cand_scores [[buffer(3)]],
    constant Q4QsaSelectParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint qi = tgp.y;
  threadgroup vec<OxilActT, 4> q_s[8u * 32u];
  if (qi < p.L) {
    const uint total_v4 = p.h_idx * 32u;
    for (uint idx = tid; idx < total_v4; idx += 128u) {
      const uint h = idx >> 5u;
      const uint lv = idx & 31u;
      const device OxilActT* qp =
          q_rot + (size_t(h) * size_t(p.L) + size_t(qi)) * 128u + size_t(lv) * 4u;
      q_s[idx] = vec<OxilActT, 4>(qp[0], qp[1], qp[2], qp[3]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (qi >= p.L) return;

  const uint n_cand = p.k_pages * p.page_blk;
  const uint c0 = tgp.x * 16u + sg * 4u;
  if (c0 >= n_cand) return;
  const uint complete = metal::min((p.past_len + qi + 1u) / p.compress, p.n_blk);

  bool v[4];
  float4 kv[4];
  bool any_v = false;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const uint cand = c0 + j;
    v[j] = false;
    kv[j] = float4(0.0f);
    if (cand < n_cand) {
      const int pid = page_ids[size_t(qi) * size_t(p.k_pages) + size_t(cand / p.page_blk)];
      if (pid >= 0) {
        const uint blk = uint(pid) * p.page_blk + (cand % p.page_blk);
        if (blk < complete) {
          const device OxilActT* kp = k_pool + size_t(blk) * 128u + size_t(lane) * 4u;
          kv[j] = float4(act_ld(kp[0]), act_ld(kp[1]), act_ld(kp[2]), act_ld(kp[3]));
          v[j] = true;
          any_v = true;
        }
      }
      if (!v[j] && lane == 0u) {
        cand_scores[size_t(qi) * size_t(n_cand) + size_t(cand)] = -1.0f;
      }
    }
  }
  if (!any_v) return;

  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (uint h = 0u; h < p.h_idx; ++h) {
    const vec<OxilActT, 4> qr = q_s[h * 32u + lane];
    const float4 qf = float4(act_ld(qr[0]), act_ld(qr[1]), act_ld(qr[2]), act_ld(qr[3]));
    const float d0 = simd_sum(metal::dot(qf, kv[0]));
    const float d1 = simd_sum(metal::dot(qf, kv[1]));
    const float d2 = simd_sum(metal::dot(qf, kv[2]));
    const float d3 = simd_sum(metal::dot(qf, kv[3]));
    if (d0 > 0.0f) t0 += d0;
    if (d1 > 0.0f) t1 += d1;
    if (d2 > 0.0f) t2 += d2;
    if (d3 > 0.0f) t3 += d3;
  }
  if (lane == 0u) {
    const float ts[4] = {t0, t1, t2, t3};
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      if (v[j]) {
        cand_scores[size_t(qi) * size_t(n_cand) + size_t(c0 + j)] = ts[j] * p.inv_sqrt_d;
      }
    }
  }
}

// 11-bit parallel-scan radix Top-K (`k_sel <= 1024`), emitting strictly ascending int32 indices.
// Uses parallel 16-SG `simd_prefix_inclusive_sum` + register-shuffle bitonic sort (14 vs 55 barriers!).
// Grid: {1, L, 1}, TG: {512, 1, 1}.
kernel void oxil_q4_qsa_select_topk(
    const device float* scores [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    const device int* page_ids [[buffer(2)]],
    constant Q4QsaSelectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TG = 512u;
  const uint qi = tgp.y;
  const uint n_items = p.n_blk;
  const uint k_sel = p.k_sel;
  const bool do_remap = (p.k_pages > 0u);
  const uint active = do_remap ? n_items : metal::min((p.past_len + qi + 1u) / p.compress, n_items);
  device int* out_row = out_ids + size_t(qi) * size_t(k_sel);

  const device float* row_s = scores + size_t(qi) * size_t(n_items);
  if (active <= k_sel) {
    for (uint i = tid; i < k_sel; i += TG) {
      int id = (i < active && row_s[i] >= 0.0f) ? int(i) : -1;
      if (do_remap && id >= 0) {
        const int pid = page_ids[size_t(qi) * size_t(p.k_pages) + size_t(i / p.page_blk)];
        id = (pid >= 0) ? (pid * int(p.page_blk) + int(i % p.page_blk)) : -1;
      }
      out_row[i] = id;
    }
    return;
  }

  threadgroup atomic_uint hist2k[2048];
  threadgroup uint sg_tot[16];
  threadgroup uint sg_base[16];
  threadgroup uint st[4];
  threadgroup uint gt_idx[1024];
  threadgroup uint eq_idx[2048];
  threadgroup uint eq_key[2048];

  for (uint i = tid; i < 2048u; i += TG) atomic_store_explicit(&hist2k[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < active; e += TG) {
    const float sc = row_s[e];
    const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
    if (k != 0u) atomic_fetch_add_explicit(&hist2k[k >> 21u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel descending prefix sum over 2048 bins (4 bins/thread across 512 threads).
  {
    const uint b0 = 2047u - tid * 4u;
    const uint c0 = atomic_load_explicit(&hist2k[b0], memory_order_relaxed);
    const uint c1 = atomic_load_explicit(&hist2k[b0 - 1u], memory_order_relaxed);
    const uint c2 = atomic_load_explicit(&hist2k[b0 - 2u], memory_order_relaxed);
    const uint c3 = atomic_load_explicit(&hist2k[b0 - 3u], memory_order_relaxed);
    const uint s = c0 + c1 + c2 + c3;
    const uint sg_pref = simd_prefix_inclusive_sum(s);
    if (lane == 31u) sg_tot[sg] = sg_pref;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
      const uint ex = simd_prefix_exclusive_sum(v);
      if (lane < 16u) sg_base[lane] = ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint before = sg_base[sg] + (sg_pref - s);
    if (before < k_sel && before + s >= k_sel) {
      const uint cs[4] = {c0, c1, c2, c3};
      uint acc = before;
      for (uint j = 0u; j < 4u; ++j) {
        if (acc + cs[j] >= k_sel) {
          st[0] = b0 - j;
          st[1] = acc;
          st[2] = cs[j];
          break;
        }
        acc += cs[j];
      }
    } else if (tid == 511u && before + s < k_sel) {
      st[0] = 0u;
      st[1] = before + s;
      st[2] = 0u;
    }
    if (tid == 0u) {
      atomic_store_explicit(&hist2k[0], 0u, memory_order_relaxed);
      atomic_store_explicit(&hist2k[1], 0u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint hi_bin = st[0];
  const uint raw_eq_cnt = st[2];
  for (uint e = tid; e < active; e += TG) {
    const float sc = row_s[e];
    const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
    if (k == 0u) continue;
    const uint b = k >> 21u;
    if (b > hi_bin) {
      const uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
      if (pos < k_sel && pos < 1024u) gt_idx[pos] = e;
    } else if (b == hi_bin && raw_eq_cnt <= 2048u) {
      const uint pos = atomic_fetch_add_explicit(&hist2k[1], 1u, memory_order_relaxed);
      if (pos < 2048u) { eq_idx[pos] = e; eq_key[pos] = k; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint real_gt = metal::min(atomic_load_explicit(&hist2k[0], memory_order_relaxed), k_sel);
  const uint need = k_sel - real_gt;
  if (need > 0u && raw_eq_cnt <= 2048u) {
    const uint real_eq = metal::min(atomic_load_explicit(&hist2k[1], memory_order_relaxed), 2048u);
    if (tid == 0u) { st[0] = hi_bin << 21u; st[1] = need; st[2] = real_eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pass = 0; pass < 2; ++pass) {
      const uint sh = (pass == 0) ? 14u : 8u;
      const uint nbins = (pass == 0) ? 128u : 64u;
      const uint bmask = nbins - 1u;
      const uint pmask = ~0u << (sh + ((pass == 0) ? 7u : 6u));
      const uint pref = st[0];
      const uint rem = st[1];
      if (tid < nbins) atomic_store_explicit(&hist2k[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < real_eq; i += TG) {
        const uint kv = eq_key[i];
        if ((kv & pmask) == pref) atomic_fetch_add_explicit(&hist2k[(kv >> sh) & bmask], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint c = (tid < nbins) ? atomic_load_explicit(&hist2k[nbins - 1u - tid], memory_order_relaxed) : 0u;
      const uint sg_pref = simd_prefix_inclusive_sum(c);
      if (lane == 31u) sg_tot[sg] = sg_pref;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
        const uint ex = simd_prefix_exclusive_sum(v);
        if (lane < 16u) sg_base[lane] = ex;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint before = sg_base[sg] + (sg_pref - c);
      if (tid < nbins && before < rem && before + c >= rem) {
        st[0] = pref | ((nbins - 1u - tid) << sh);
        st[1] = rem - before;
        st[2] = c;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thresh24 = st[0];
    const uint tie_keep = st[1];
    if (tid == 0u) atomic_store_explicit(&hist2k[0], real_gt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < real_eq; i += TG) {
      const uint kv = eq_key[i];
      const uint kv24 = kv & 0xFFFFFF00u;
      bool pick = (kv24 > thresh24);
      if (kv24 == thresh24) {
        const uint my_e = eq_idx[i];
        uint larger = 0u;
        for (uint j = 0u; j < real_eq; ++j) {
          const uint kj = eq_key[j];
          if ((kj & 0xFFFFFF00u) == thresh24 && (kj > kv || (kj == kv && eq_idx[j] > my_e))) ++larger;
        }
        pick = (larger < tie_keep);
      }
      if (pick) {
        const uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
        if (pos < k_sel && pos < 1024u) gt_idx[pos] = eq_idx[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else if (need > 0u) {
    // Exact global 3-pass radix refinement when >2048 items share the boundary 11-bit bin (131K..1M ctx).
    if (tid == 0u) { st[0] = hi_bin << 21u; st[1] = need; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint shifts[3] = {14u, 8u, 0u};
    const uint widths[3] = {7u, 6u, 8u};
    for (int pass = 0; pass < 3; ++pass) {
      const uint sh = shifts[pass], nbins = 1u << widths[pass], bmask = nbins - 1u;
      const uint pmask = ~0u << (sh + widths[pass]);
      const uint pref = st[0];
      const uint rem = st[1];
      if (tid < nbins) atomic_store_explicit(&hist2k[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint e = tid; e < active; e += TG) {
        const float sc = row_s[e];
        const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
        if (k != 0u && (k & pmask) == pref) {
          atomic_fetch_add_explicit(&hist2k[(k >> sh) & bmask], 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint c = (tid < nbins) ? atomic_load_explicit(&hist2k[nbins - 1u - tid], memory_order_relaxed) : 0u;
      const uint sg_pref = simd_prefix_inclusive_sum(c);
      if (lane == 31u) sg_tot[sg] = sg_pref;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
        const uint ex = simd_prefix_exclusive_sum(v);
        if (lane < 16u) sg_base[lane] = ex;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint before = sg_base[sg] + (sg_pref - c);
      if (tid < nbins && before < rem && before + c >= rem) {
        st[0] = pref | ((nbins - 1u - tid) << sh);
        st[1] = rem - before;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thresh32 = st[0];
    if (tid == 0u) atomic_store_explicit(&hist2k[0], real_gt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < active; e += TG) {
      const float sc = row_s[e];
      const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
      if (k != 0u && (k >> 21u) == hi_bin && k > thresh32) {
        const uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
        if (pos < k_sel && pos < 1024u) gt_idx[pos] = e;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur_cnt = metal::min(atomic_load_explicit(&hist2k[0], memory_order_relaxed), k_sel);
    if (cur_cnt < k_sel) {
      uint chunk_end = active;
      while (cur_cnt < k_sel && chunk_end > 0u) {
        const uint rem = k_sel - cur_cnt;
        const uint chunk_lo = (chunk_end > TG) ? (chunk_end - TG) : 0u;
        const uint e = chunk_end - 1u - tid;
        uint hit = 0u;
        if (tid < (chunk_end - chunk_lo)) {
          const float sc = row_s[e];
          const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
          if (k != 0u && k == thresh32) hit = 1u;
        }
        const uint sg_pref = simd_prefix_inclusive_sum(hit);
        if (lane == 31u) sg_tot[sg] = sg_pref;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
          const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
          const uint ex = simd_prefix_exclusive_sum(v);
          if (lane < 16u) sg_base[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rank = sg_base[sg] + (sg_pref - hit);
        if (hit != 0u && rank < rem && cur_cnt + rank < 1024u) {
          gt_idx[cur_cnt + rank] = e;
        }
        const uint chunk_hits = sg_base[15] + sg_tot[15];
        cur_cnt += metal::min(chunk_hits, rem);
        chunk_end = chunk_lo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (tid == 0u) atomic_store_explicit(&hist2k[0], cur_cnt, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint picked = metal::min(atomic_load_explicit(&hist2k[0], memory_order_relaxed), k_sel);
  if (picked <= 512u) {
    // Fast 512-element register-shuffle + SRAM bitonic sort (14 barriers vs 55!).
    uint val = (tid < picked) ? gt_idx[tid] : 0xFFFFFFFFu;
    for (uint size = 2u; size <= 32u; size <<= 1u) {
      const bool dir = ((tid & size) == 0u);
      for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
        const uint other = simd_shuffle_xor(val, ushort(stride));
        const bool want_min = (dir == ((lane & stride) == 0u));
        val = want_min ? metal::min(val, other) : metal::max(val, other);
      }
    }
    gt_idx[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint size = 64u; size <= 512u; size <<= 1u) {
      const bool dir = ((tid & size) == 0u);
      for (uint stride = size >> 1u; stride >= 32u; stride >>= 1u) {
        const uint partner = tid ^ stride;
        if (partner > tid) {
          const uint a = gt_idx[tid], b = gt_idx[partner];
          if ((a > b) == dir) { gt_idx[tid] = b; gt_idx[partner] = a; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      val = gt_idx[tid];
      for (uint stride = 16u; stride > 0u; stride >>= 1u) {
        const uint other = simd_shuffle_xor(val, ushort(stride));
        const bool want_min = (dir == ((lane & stride) == 0u));
        val = want_min ? metal::min(val, other) : metal::max(val, other);
      }
      if (size < 512u) {
        gt_idx[tid] = val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (tid < k_sel) {
      if (tid < picked) {
        int out_id = int(val);
        if (do_remap) {
          const int pid = page_ids[size_t(qi) * size_t(p.k_pages) + size_t(uint(out_id) / p.page_blk)];
          out_id = (pid >= 0) ? (pid * int(p.page_blk) + int(uint(out_id) % p.page_blk)) : -1;
        }
        out_row[tid] = out_id;
      } else {
        out_row[tid] = -1;
      }
    }
    if (tid + 512u < k_sel) out_row[tid + 512u] = -1;
  } else {
    // 1024-element fallback (when quest_page_topk > 512).
    if (tid + 512u >= picked) gt_idx[tid + 512u] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint size = 2u; size <= 1024u; size <<= 1u) {
      for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
        for (uint pass = 0u; pass < 2u; ++pass) {
          const uint idx = tid + pass * 512u;
          const uint partner = idx ^ stride;
          if (partner > idx) {
            const bool dir = ((idx & size) == 0u);
            const uint a = gt_idx[idx], b = gt_idx[partner];
            if ((a > b) == dir) { gt_idx[idx] = b; gt_idx[partner] = a; }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint idx = tid + pass * 512u;
      if (idx < k_sel) {
        if (idx < picked) {
          int out_id = int(gt_idx[idx]);
          if (do_remap) {
            const int pid = page_ids[size_t(qi) * size_t(p.k_pages) + size_t(uint(out_id) / p.page_blk)];
            out_id = (pid >= 0) ? (pid * int(p.page_blk) + int(uint(out_id) % p.page_blk)) : -1;
          }
          out_row[idx] = out_id;
        } else {
          out_row[idx] = -1;
        }
      }
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
