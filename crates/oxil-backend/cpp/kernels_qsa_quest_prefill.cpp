#include "kernels_pillar_c.hpp"

#include <cmath>
#include <string>
#include <utility>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Stage 1 (G=8 Admissible Quest-MMA): BQ=16 (2 groups) x BP=32 pages, 12 KB SRAM (max occupancy).
// Holds all 4 head accumulators (s0[4], s1[4]) in registers so each half of page_bounds is read
// ONCE across all 16 queries & 4 heads, computing exact <q+, mx> + <q-, mn> on Apple tensor units.
const std::string kQsaScorePagesMmaG8Src = R"(
  const uint p0 = threadgroup_position_in_grid.x * 32u;
  const uint g0 = threadgroup_position_in_grid.y * 2u;
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint l_q = uint(params[0]), n_pages_total = uint(params[1]);
  const uint valid_pages = uint(params[2]), past_len = uint(params[3]);
  const uint compress = uint(params[4]), page_blk = uint(params[5]);
  const uint q0 = g0 * 8u;
  if (q0 >= l_q || p0 >= n_pages_total) return;

  constexpr uint B_STRIDE = uint(D_IDX) * 2u + 32u;
  threadgroup uint32_t smem[2048];
  threadgroup half* p_s = reinterpret_cast<threadgroup half*>(smem);
  threadgroup half q_s[16 * 128];

  simdgroup_float8x8 s0[H_IDX], s1[H_IDX];
  for (int h = 0; h < H_IDX; ++h) {
    s0[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    s1[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const uint sg_r = (sg >> 1u) * 8u, sg_c = (sg & 1u) * 16u;
  const uint pl = tid >> 2u, l4 = tid & 3u, page_ld = p0 + pl;
  const uint rl = tid >> 3u, l8 = tid & 7u, qi = q0 + rl;
  for (uint half_i = 0u; half_i < 2u; ++half_i) {
    threadgroup half* pd = p_s + pl * 128u;
    if (page_ld < valid_pages) {
      const device T* bp = page_bounds + size_t(page_ld) * size_t(B_STRIDE) + half_i * 64u;
      for (uint j = l4; j < 64u; j += 4u) {
        pd[j] = half(bp[128u + j]);
        pd[64u + j] = half(bp[j]);
      }
    } else {
      for (uint j = l4; j < 128u; j += 4u) pd[j] = half(0.0f);
    }
    for (int h = 0; h < H_IDX; ++h) {
      threadgroup half* qd = q_s + rl * 128u;
      if (qi < l_q) {
        const device T* qh = q_rot + (size_t(h) * size_t(l_q) + size_t(qi)) * 128u + half_i * 64u;
        for (uint j = l8; j < 64u; j += 8u) {
          const float qv = float(qh[j]);
          qd[j] = half(metal::max(qv, 0.0f));
          qd[64u + j] = half(metal::min(qv, 0.0f));
        }
      } else {
        for (uint j = l8; j < 128u; j += 8u) qd[j] = half(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint c = 0u; c < 16u; ++c) {
        simdgroup_half8x8 qm, pm0, pm1;
        simdgroup_load(qm, q_s + sg_r * 128u + c * 8u, 128u);
        simdgroup_load(pm0, p_s + sg_c * 128u + c * 8u, 128u, ulong2(0, 0), true);
        simdgroup_load(pm1, p_s + (sg_c + 8u) * 128u + c * 8u, 128u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0[h], qm, pm0, s0[h]);
        simdgroup_multiply_accumulate(s1[h], qm, pm1, s1[h]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup float* tmp = reinterpret_cast<threadgroup float*>(smem);
  threadgroup float* tot = tmp + 512u;
  for (uint i = 0u; i < 4u; ++i) tot[tid + i * 128u] = 0.0f;
  for (int h = 0; h < H_IDX; ++h) {
    simdgroup_store(s0[h], tmp + sg_r * 32u + sg_c, 32u);
    simdgroup_store(s1[h], tmp + sg_r * 32u + sg_c + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 4u; ++i) {
      const uint idx = tid + i * 128u;
      const float v = tmp[idx];
      if (v > 0.0f) tot[idx] += v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid < 64u) {
    const uint sub_g = tid >> 5u, pl_o = tid & 31u;
    const uint g_idx = g0 + sub_g, page = p0 + pl_o, g_q0 = g_idx * 8u;
    if (g_q0 < l_q && page < n_pages_total) {
      const uint q_cnt = metal::min(8u, l_q - g_q0);
      const uint complete_max = (past_len + g_q0 + q_cnt) / compress;
      const uint active_pages = (complete_max + page_blk - 1u) / page_blk;
      const uint full_pages = complete_max / page_blk;
      float out_v;
      if (page >= active_pages) {
        out_v = -1.0f;
      } else if (page >= full_pages || page >= valid_pages) {
        out_v = as_type<float>(0x7F7FFFFFu);
      } else {
        float best = 0.0f;
        for (uint r = 0u; r < q_cnt; ++r) best = metal::max(best, tot[(sub_g * 8u + r) * 32u + pl_o]);
        out_v = best * inv_sqrt_d;
      }
      page_scores[size_t(g_idx) * size_t(n_pages_total) + size_t(page)] = out_v;
    }
  }
)";

// Stage 3 (G=8 MMA prefill): Exact per-query FP32 block scoring over the group's top pages.
// 4 simdgroups (128 threads), BQ=8 x BK=32 (2 pages of 16 blocks), 12 KB SRAM, 1 MMA/SG.
const std::string kQsaScoreCandMmaG8Src = R"(
  const uint cand_tile = threadgroup_position_in_grid.x, g_idx = threadgroup_position_in_grid.y;
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint l_q = uint(params[0]), k_pages = uint(params[1]), valid_blocks = uint(params[2]);
  const uint past_len = uint(params[3]), compress = uint(params[4]), n_cand = uint(params[5]);
  const uint q0 = g_idx * 8u;
  if (q0 >= l_q) return;

  threadgroup half k_s[32 * 128], q_s[8 * 128];
  threadgroup float tmp[8 * 32], tot[8 * 32];

  // Cooperative K_pool load for 2 selected pages (32 contiguous blocks x 128 dims).
  {
    const uint r = tid >> 2u;
    const uint c0 = (tid & 3u) * 32u;
    const uint p_slot = cand_tile * 2u + (r >> 4u);
    const int pid = (p_slot < k_pages)
        ? page_ids[size_t(g_idx) * size_t(k_pages) + size_t(p_slot)]
        : -1;
    const uint blk = (pid >= 0) ? (uint(pid) * 16u + (r & 15u)) : 0xFFFFFFFFu;
    threadgroup half* dst = k_s + r * 128u + c0;
    if (pid >= 0 && blk < valid_blocks) {
      const device T* src = k_pool + size_t(blk) * 128u + c0;
      for (uint i = 0u; i < 32u; ++i) dst[i] = half(src[i]);
    } else {
      for (uint i = 0u; i < 32u; ++i) dst[i] = half(0.0f);
    }
  }
  tot[tid] = 0.0f;
  tot[tid + 128u] = 0.0f;

  for (int h = 0; h < H_IDX; ++h) {
    {
      const uint r = tid >> 4u;
      const uint c0 = (tid & 15u) * 8u;
      const uint qi = q0 + r;
      threadgroup half* dst = q_s + r * 128u + c0;
      if (qi < l_q) {
        const device T* src = q_rot + (size_t(h) * size_t(l_q) + size_t(qi)) * 128u + c0;
        for (uint i = 0u; i < 8u; ++i) dst[i] = half(src[i]);
      } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_c = sg * 8u;
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_half8x8 qm, km;
      simdgroup_load(qm, q_s + c * 8u, 128u);
      simdgroup_load(km, k_s + sg_c * 128u + c * 8u, 128u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s, qm, km, s);
    }
    simdgroup_store(s, tmp + sg_c, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 2u; ++i) {
      const uint idx = tid + i * 128u;
      const float v = tmp[idx];
      if (v > 0.0f) tot[idx] += v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 2u; ++i) {
    const uint idx = tid + i * 128u;
    const uint lr = idx >> 5u, lc = idx & 31u, qi = q0 + lr, cand = cand_tile * 32u + lc;
    if (qi < l_q && cand < n_cand) {
      const int pid = page_ids[size_t(g_idx) * size_t(k_pages) + size_t(cand >> 4u)];
      const uint complete = (past_len + qi + 1u) / compress;
      const uint blk = (pid >= 0) ? (uint(pid) * 16u + (cand & 15u)) : 0xFFFFFFFFu;
      cand_scores[size_t(qi) * size_t(n_cand) + size_t(cand)] =
          (pid >= 0 && blk < complete) ? (tot[idx] * inv_sqrt_d) : -1.0f;
    }
  }
)";

// Shared 3-pass 8-bit shifted radix (24-bit precision: full 8-bit exp + 16-bit mantissa) for
// grouped Stage 2 (pages) and per-query Stage 4 (mapped blocks).
std::string make_radix_g8_src(bool mapped) {
  std::string hdr = mapped
      ? R"(
  constexpr uint TG = 512;
  const uint q_idx = threadgroup_position_in_grid.y;
  const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint n_cols = uint(params[0]), k_pages = uint(params[1]), page_blk = uint(params[2]);
  const uint past_len = uint(params[3]), compress = uint(params[4]), k_sel = uint(params[5]);
  const uint complete = (past_len + q_idx + 1u) / compress;
  device int* out_row = top_out + size_t(q_idx) * size_t(k_sel);
  if (complete <= k_sel) {
    for (uint i = tid; i < k_sel; i += TG) out_row[i] = (i < complete) ? int(i) : -1;
    return;
  }
  const uint limit = n_cols;
  const device int* row_pages = page_ids + size_t(q_idx / 8u) * size_t(k_pages);
)"
      : R"(
  constexpr uint TG = 512;
  const uint g_idx = threadgroup_position_in_grid.y, q_idx = g_idx;
  const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
  const uint n_cols = uint(params[0]), past_len = uint(params[1]), compress = uint(params[2]);
  const uint page_blk = uint(params[3]), k_sel = uint(params[4]), l_q = uint(params[5]);
  const uint complete = (past_len + metal::min((g_idx + 1u) * 8u, l_q)) / compress;
  const uint limit = metal::min((complete + page_blk - 1u) / page_blk, n_cols);
  device int* out_row = top_out + size_t(g_idx) * size_t(k_sel);
  if (limit <= k_sel) {
    for (uint i = tid; i < k_sel; i += TG) out_row[i] = (i < limit) ? int(i) : -1;
    return;
  }
)";

  std::string body = R"(
  threadgroup atomic_uint hist2k[2048];
  threadgroup uint shared_state[3], sg_cnt[16];
  const device float* row_s = scores + size_t(q_idx) * size_t(n_cols);
  if (tid == 0u) { shared_state[0] = 0u; shared_state[1] = k_sel; shared_state[2] = 0u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 11-bit 2-pass SRAM radix (22-bit precision, TG=512 = 16 SGs safe across Apple7..Apple11+!).
  uint thresh_mask = 0xFFFFFC00u;
  for (int pass = 0; pass < 2; ++pass) {
    const uint shift = (pass == 0) ? 21u : 10u;
    const uint mask = (pass == 0) ? 0u : 0xFFE00000u;
    const uint pref = shared_state[0];
    const uint rem = shared_state[1];
    atomic_store_explicit(&hist2k[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist2k[tid + 512u], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist2k[tid + 1024u], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist2k[tid + 1536u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < limit; e += TG) {
      const uint k = oxil_skey(row_s[e]);
      if (k != 0u && (k & mask) == pref) {
        atomic_fetch_add_explicit(&hist2k[(k >> shift) & 0x7FFu], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b0 = 2047u - tid * 4u;
    const uint c0 = atomic_load_explicit(&hist2k[b0], memory_order_relaxed);
    const uint c1 = atomic_load_explicit(&hist2k[b0 - 1u], memory_order_relaxed);
    const uint c2 = atomic_load_explicit(&hist2k[b0 - 2u], memory_order_relaxed);
    const uint c3 = atomic_load_explicit(&hist2k[b0 - 3u], memory_order_relaxed);
    const uint s = c0 + c1 + c2 + c3;
    const uint sg_pref = simd_prefix_inclusive_sum(s);
    if (lane == 31u) sg_cnt[sg] = sg_pref;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint v = (lane < 16u) ? sg_cnt[lane] : 0u;
      const uint ex = simd_prefix_exclusive_sum(v);
      if (lane < 16u) sg_cnt[lane] = ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint before = sg_cnt[sg] + (sg_pref - s);
    if (before < rem && before + s >= rem) {
      if (before + c0 >= rem) {
        shared_state[0] = pref | (b0 << shift);
        shared_state[1] = rem - before;
        shared_state[2] = c0;
      } else if (before + c0 + c1 >= rem) {
        shared_state[0] = pref | ((b0 - 1u) << shift);
        shared_state[1] = rem - (before + c0);
        shared_state[2] = c1;
      } else if (before + c0 + c1 + c2 >= rem) {
        shared_state[0] = pref | ((b0 - 2u) << shift);
        shared_state[1] = rem - (before + c0 + c1);
        shared_state[2] = c2;
      } else {
        shared_state[0] = pref | ((b0 - 3u) << shift);
        shared_state[1] = rem - (before + c0 + c1 + c2);
        shared_state[2] = c3;
      }
    } else if (tid == 511u && before + s < rem) {
      shared_state[0] = 0u;
      shared_state[1] = 0u;
      shared_state[2] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shared_state[2] == 0u) break;
    if (shared_state[2] == 1u) { thresh_mask = ~0u << shift; break; }
  }

  const uint thresh = shared_state[0] & thresh_mask;
  const uint tie_skip = shared_state[2] - shared_state[1];
  uint tie_base = 0u, out_base = 0u;
  for (uint base = 0u; base < limit; base += TG) {
    const uint e = base + tid;
    const uint k = (e < limit) ? oxil_skey(row_s[e]) : 0u;
    const uint k24 = k & thresh_mask;
    const bool is_gt = (e < limit) && (k != 0u) && (k24 > thresh);
    const bool is_eq = (e < limit) && (k != 0u) && (k24 == thresh);

    uint t_local = simd_prefix_exclusive_sum(uint(is_eq));
    if (lane == 31u) sg_cnt[sg] = t_local + uint(is_eq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint v = (lane < 16u) ? sg_cnt[lane] : 0u;
      const uint ex = simd_prefix_exclusive_sum(v);
      if (lane < 16u) sg_cnt[lane] = ex;
      if (lane == 15u) shared_state[0] = ex + v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tie_rank = tie_base + sg_cnt[sg] + t_local;
    tie_base += shared_state[0];

    const bool pick = is_gt || (is_eq && tie_rank >= tie_skip);
    uint p_local = simd_prefix_exclusive_sum(uint(pick));
    if (lane == 31u) sg_cnt[sg] = p_local + uint(pick);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint v = (lane < 16u) ? sg_cnt[lane] : 0u;
      const uint ex = simd_prefix_exclusive_sum(v);
      if (lane < 16u) sg_cnt[lane] = ex;
      if (lane == 15u) shared_state[1] = ex + v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pick) {
      const uint pos = out_base + sg_cnt[sg] + p_local;
      if (pos < k_sel) {
)";

  std::string emit = mapped
      ? "        const int pid = row_pages[e / page_blk];\n"
        "        out_row[pos] = (pid >= 0) ? (pid * int(page_blk) + int(e % page_blk)) : -1;\n"
      : "        out_row[pos] = int(e);\n";

  return hdr + body + emit
      + "      }\n    }\n    out_base += shared_state[1];\n  }\n"
      + "  for (uint pos = out_base + tid; pos < k_sel; pos += TG) out_row[pos] = -1;\n";
}

const std::string kRadixHelperHdr = R"(
inline uint oxil_skey(float sc) {
  const uint u = as_type<uint>(sc);
  return ((u & 0x7FFFFFFFu) > 0x7F800000u) ? 0xFFFFFFFFu
      : ((sc < 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((u << 1u) | 1u)));
}
)";

}  // namespace

std::unique_ptr<MlxArray> op_qsa_select_topk_quest_prefill(
    const MlxArray& q_rot, const MlxArray& pooled_keys_buf, const MlxArray& page_bounds_buf,
    std::int32_t valid_blocks, std::int32_t valid_pages, std::int32_t past_len,
    std::int32_t compress_ratio, std::int32_t block_topk, std::int32_t page_blocks,
    std::int32_t page_topk) {
  static const auto k_pages_g8 = mx::fast::metal_kernel(
      "oxil_qsa_score_pages_mma_g8", {"q_rot", "page_bounds", "params", "inv_sqrt_d"},
      {"page_scores"}, kQsaScorePagesMmaG8Src, "#include <metal_simdgroup_matrix>\n");
  static const auto k_sel_pages_g8 = mx::fast::metal_kernel(
      "oxil_qsa_sel_pages_g8", {"scores", "params"}, {"top_out"}, make_radix_g8_src(false),
      kRadixHelperHdr);
  static const auto k_cand_mma = mx::fast::metal_kernel(
      "oxil_qsa_score_cand_mma_g8", {"q_rot", "k_pool", "page_ids", "params", "inv_sqrt_d"},
      {"cand_scores"}, kQsaScoreCandMmaG8Src, "#include <metal_simdgroup_matrix>\n");
  static const auto k_sel_mapped_g8 = mx::fast::metal_kernel(
      "oxil_qsa_sel_mapped_g8", {"scores", "page_ids", "params"}, {"top_out"},
      make_radix_g8_src(true), kRadixHelperHdr);

  mx::array q_c = (q_rot.inner.is_available() && q_rot.inner.flags().row_contiguous)
      ? q_rot.inner : mx::contiguous(q_rot.inner);
  mx::array k_c = (pooled_keys_buf.inner.is_available() && pooled_keys_buf.inner.flags().row_contiguous)
      ? pooled_keys_buf.inner : mx::contiguous(pooled_keys_buf.inner);
  mx::array b_c = (page_bounds_buf.inner.is_available() && page_bounds_buf.inner.flags().row_contiguous)
      ? page_bounds_buf.inner : mx::contiguous(page_bounds_buf.inner);

  mx::Dtype dt = q_c.dtype();
  int h_idx = q_c.shape(1), l_q = q_c.shape(2), d_idx = q_c.shape(3);
  int n_groups = (l_q + 7) / 8;
  int n_pages_total = (valid_blocks + page_blocks - 1) / page_blocks;
  int n_cand = page_topk * page_blocks;
  mx::array inv_arr(1.0f / std::sqrt(static_cast<float>(d_idx)), mx::float32);

  std::int32_t p1[6] = {l_q, n_pages_total, valid_pages, past_len, compress_ratio, page_blocks};
  int page_tgs = (n_pages_total + 31) / 32;
  int group_tiles = (n_groups + 1) / 2;
  auto page_scores = k_pages_g8(
      {q_c, b_c, mx::array(p1, mx::Shape{6}, mx::int32), inv_arr},
      {mx::Shape{n_groups, n_pages_total}}, {mx::float32},
      {32 * page_tgs, 4 * group_tiles, 1}, {32, 4, 1},
      {{"T", dt}, {"H_IDX", h_idx}, {"D_IDX", d_idx}}, std::nullopt, false, {});

  std::int32_t p2[6] = {n_pages_total, past_len, compress_ratio, page_blocks, page_topk, l_q};
  auto page_ids = k_sel_pages_g8(
      {page_scores.at(0), mx::array(p2, mx::Shape{6}, mx::int32)},
      {mx::Shape{n_groups, page_topk}}, {mx::int32},
      {512, n_groups, 1}, {512, 1, 1}, {}, std::nullopt, false, {});

  std::int32_t p3[6] = {l_q, page_topk, valid_blocks, past_len, compress_ratio, n_cand};
  int cand_tiles = (n_cand + 31) / 32;
  auto cand_scores = k_cand_mma(
      {q_c, k_c, page_ids.at(0), mx::array(p3, mx::Shape{6}, mx::int32), inv_arr},
      {mx::Shape{l_q, n_cand}}, {mx::float32},
      {32 * cand_tiles, 4 * n_groups, 1}, {32, 4, 1}, {{"T", dt}, {"H_IDX", h_idx}},
      std::nullopt, false, {});

  std::int32_t p4[6] = {n_cand, page_topk, page_blocks, past_len, compress_ratio, block_topk};
  auto top_blocks = k_sel_mapped_g8(
      {cand_scores.at(0), page_ids.at(0), mx::array(p4, mx::Shape{6}, mx::int32)},
      {mx::Shape{l_q, block_topk}}, {mx::int32},
      {512, l_q, 1}, {512, 1, 1}, {}, std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(top_blocks.at(0)));
}

}  // namespace oxil::bridge
