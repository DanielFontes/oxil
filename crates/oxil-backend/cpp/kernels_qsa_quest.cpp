#include "kernels_pillar_c.hpp"
#include "kernels.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Kernel 1 (Decode / Verify L_q <= 15): RoPE-aware Quest upper bound sharing page_bounds across
// ALL L_q queries (cuts page_bounds DRAM reads by 2x for MTP L=2: saves 45 MB/step at 500K!).
const std::string kQsaScorePagesSrc = R"(
  const uint page = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint l_q = uint(params[0]);
  const uint n_pages_total = uint(params[1]);
  const uint valid_pages = uint(params[2]);
  const uint past_len = uint(params[3]);
  const uint compress = uint(params[4]);
  const uint page_blk = uint(params[5]);
  if (page >= n_pages_total) return;

  const uint complete_max = (past_len + l_q) / compress;
  const uint active_max = (complete_max + page_blk - 1u) / page_blk;
  if (page >= active_max) {
    if (lane == 0u) {
      for (uint q_idx = 0u; q_idx < l_q; ++q_idx) {
        page_scores[size_t(q_idx) * size_t(n_pages_total) + size_t(page)] = -1.0f;
      }
    }
    return;
  }

  constexpr uint B_STRIDE = uint(D_IDX) * 2u + 32u;
  const bool has_bounds = page < valid_pages;
  float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;
  float mx0 = 0.0f, mx1 = 0.0f, mx2 = 0.0f, mx3 = 0.0f, rmax = 0.0f;
  if (has_bounds) {
    const device T* bp = page_bounds + size_t(page) * size_t(B_STRIDE);
    mn0 = float(bp[lane]); mn1 = float(bp[lane + 32u]);
    mn2 = float(bp[lane + 64u]); mn3 = float(bp[lane + 96u]);
    mx0 = float(bp[uint(D_IDX) + lane]); mx1 = float(bp[uint(D_IDX) + lane + 32u]);
    mx2 = float(bp[uint(D_IDX) + lane + 64u]); mx3 = float(bp[uint(D_IDX) + lane + 96u]);
    rmax = float(bp[uint(D_IDX) * 2u + lane]);
  }

  for (uint q_idx = 0u; q_idx < l_q; ++q_idx) {
    const uint complete = (past_len + q_idx + 1u) / compress;
    const uint active_pages = (complete + page_blk - 1u) / page_blk;
    const uint full_pages = complete / page_blk;
    if (page >= active_pages) {
      if (lane == 0u) page_scores[size_t(q_idx) * size_t(n_pages_total) + size_t(page)] = -1.0f;
      continue;
    }
    if (page >= full_pages || !has_bounds) {
      if (lane == 0u) {
        page_scores[size_t(q_idx) * size_t(n_pages_total) + size_t(page)] =
            as_type<float>(0x7F7FFFFFu);
      }
      continue;
    }
    float total = 0.0f;
    for (int h = 0; h < H_IDX; ++h) {
      const device T* qp = q_rot + (size_t(h) * size_t(l_q) + size_t(q_idx)) * size_t(D_IDX);
      const float q0 = float(qp[lane]);
      const float q1 = float(qp[lane + 32u]);
      const float q2 = float(qp[lane + 64u]);
      const float q3 = float(qp[lane + 96u]);
      const float box_rope = metal::max(q0 * mn0, q0 * mx0) + metal::max(q1 * mn1, q1 * mx1);
      const float cs_rope = metal::sqrt(q0 * q0 + q1 * q1) * rmax;
      float dot = metal::min(box_rope, cs_rope)
          + metal::max(q2 * mn2, q2 * mx2)
          + metal::max(q3 * mn3, q3 * mx3);
      dot = simd_sum(dot);
      if (dot > 0.0f) total += dot;
    }
    if (lane == 0u) {
      page_scores[size_t(q_idx) * size_t(n_pages_total) + size_t(page)] = total * inv_sqrt_d;
    }
  }
)";

// Kernel 3: Exact FP32 QSA block scoring restricted to blocks inside the selected top pages.
const std::string kQsaScoreCandBlocksSrc = R"(
  const uint cand = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
  const uint q_idx = threadgroup_position_in_grid.y;
  const uint lane = thread_index_in_simdgroup;
  const uint l_q = uint(params[0]);
  const uint k_pages = uint(params[1]);
  const uint page_blk = uint(params[2]);
  const uint past_len = uint(params[3]);
  const uint compress = uint(params[4]);
  const uint n_cand = uint(params[5]);
  const uint valid_blks = uint(params[6]);
  if (cand >= n_cand) return;

  const int pid = page_ids[size_t(q_idx) * size_t(k_pages) + size_t(cand / page_blk)];
  const uint complete = metal::min((past_len + q_idx + 1u) / compress, valid_blks);
  if (pid < 0) {
    if (lane == 0) cand_scores[size_t(q_idx) * size_t(n_cand) + size_t(cand)] = -1.0f;
    return;
  }
  const uint blk = uint(pid) * page_blk + (cand % page_blk);
  if (blk >= complete) {
    if (lane == 0) cand_scores[size_t(q_idx) * size_t(n_cand) + size_t(cand)] = -1.0f;
    return;
  }

  constexpr int EPT = D_IDX / 32;
  const device T* kp = k_pool + size_t(blk) * size_t(D_IDX) + size_t(lane) * size_t(EPT);
  float kv[EPT];
  for (int i = 0; i < EPT; ++i) kv[i] = float(kp[i]);

  float total = 0.0f;
  for (int h = 0; h < H_IDX; ++h) {
    const device T* qp = q_rot
        + (size_t(h) * size_t(l_q) + size_t(q_idx)) * size_t(D_IDX)
        + size_t(lane) * size_t(EPT);
    float dot = 0.0f;
    for (int i = 0; i < EPT; ++i) dot += float(qp[i]) * kv[i];
    dot = simd_sum(dot);
    if (dot > 0.0f) total += dot;
  }
  if (lane == 0) {
    cand_scores[size_t(q_idx) * size_t(n_cand) + size_t(cand)] = total * inv_sqrt_d;
  }
)";

// Shared O(1)-register streaming 4-pass 8-bit radix top-K selector (Stage 1 pages & Stage 2 blocks).
std::string make_radix_topk_src(bool mapped) {
  std::string hdr = mapped
      ? R"(
  constexpr uint TG = 512;
  const uint q_idx = threadgroup_position_in_grid.y;
  const uint tid = thread_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint n_cols = uint(params[0]);
  const uint k_pages = uint(params[1]);
  const uint page_blk = uint(params[2]);
  const uint past_len = uint(params[3]);
  const uint compress = uint(params[4]);
  const uint k_sel = uint(params[5]);
  const uint valid_blks = uint(params[6]);
  const uint complete = metal::min((past_len + q_idx + 1u) / compress, valid_blks);
  device int* out_row = top_out + size_t(q_idx) * size_t(k_sel);
  if (complete <= k_sel) {
    for (uint i = tid; i < k_sel; i += TG) out_row[i] = (i < complete) ? int(i) : -1;
    return;
  }
  const uint limit = n_cols;
  const device int* row_pages = page_ids + size_t(q_idx) * size_t(k_pages);
)"
      : R"(
  constexpr uint TG = 512;
  const uint q_idx = threadgroup_position_in_grid.y;
  const uint tid = thread_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint n_cols = uint(params[0]);
  const uint past_len = uint(params[1]);
  const uint compress = uint(params[2]);
  const uint page_blk = uint(params[3]);
  const uint k_sel = uint(params[4]);
  const uint complete = (past_len + q_idx + 1u) / compress;
  const uint limit = metal::min((complete + page_blk - 1u) / page_blk, n_cols);
  device int* out_row = top_out + size_t(q_idx) * size_t(k_sel);
  if (limit <= k_sel) {
    for (uint i = tid; i < k_sel; i += TG) out_row[i] = (i < limit) ? int(i) : -1;
    return;
  }
)";

  std::string body = R"(
  threadgroup atomic_uint hist2k[2048];
  threadgroup uint shared_state[3], sg_cnt[32];

  const device float* row_s = scores + size_t(q_idx) * size_t(n_cols);
  if (tid == 0u) { shared_state[0] = 0u; shared_state[1] = k_sel; shared_state[2] = 0u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint thresh_mask = 0xFFFFFC00u;
  for (int pass = 0; pass < 2; ++pass) {
    const uint shift = (pass == 0) ? 21u : 10u;
    const uint mask = (pass == 0) ? 0u : 0xFFE00000u;
    const uint pref = shared_state[0];
    const uint rem = shared_state[1];
    for (uint i = tid; i < 2048u; i += TG) {
      atomic_store_explicit(&hist2k[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < limit; e += TG) {
      float sc = row_s[e];
      const uint sb = as_type<uint>(sc);
      const bool is_nan = ((sb & 0x7FFFFFFFu) > 0x7F800000u);
      uint k = is_nan ? 0xFFFFFFFFu : ((sc < 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((sb << 1u) | 1u)));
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
    const uint s = (c0 + c1) + (c2 + c3);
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
    uint k = 0u;
    if (e < limit) {
      float sc = row_s[e];
      const uint sb = as_type<uint>(sc);
      const bool is_nan = ((sb & 0x7FFFFFFFu) > 0x7F800000u);
      k = is_nan ? 0xFFFFFFFFu : ((sc < 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((sb << 1u) | 1u)));
    }
    const uint k24 = k & thresh_mask;
    const bool is_gt = (e < limit) && (k != 0u) && (k24 > thresh);
    const bool is_eq = (e < limit) && (k != 0u) && (k24 == thresh);

    uint t_local = simd_prefix_exclusive_sum(uint(is_eq));
    if (lane == 31) sg_cnt[sg] = t_local + uint(is_eq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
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
    if (lane == 31) sg_cnt[sg] = p_local + uint(pick);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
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

}  // namespace

std::unique_ptr<MlxArray> op_qsa_build_quest_pages(
    const MlxArray& pooled_keys_buf,
    std::int32_t start_page,
    std::int32_t end_page,
    std::int32_t page_blocks) {
  int b = pooled_keys_buf.inner.shape(0);
  int d = pooled_keys_buf.inner.shape(3);
  if (d != 128 || page_blocks <= 0 || start_page < 0 || end_page < start_page) {
    throw std::invalid_argument("invalid Quest page range, page_blocks, or head_dim != 128");
  }
  int n_pages = end_page - start_page;
  int out_dim = d * 2 + 32;  // [k_min(128) | k_max(128) | r_max_rope(32)]
  if (n_pages == 0) {
    return std::make_unique<MlxArray>(
        mx::zeros(mx::Shape{b, 1, 0, out_dim}, pooled_keys_buf.inner.dtype()));
  }
  int start_blk = start_page * page_blocks;
  int end_blk = end_page * page_blocks;
  if (end_blk > pooled_keys_buf.inner.shape(2)) {
    throw std::invalid_argument("Quest page range exceeds pooled_keys_buf capacity");
  }
  if (b == 1 && d == 128) {
    return std::make_unique<MlxArray>(qsa_build_quest_pages_metal_fast(
        pooled_keys_buf.inner, start_page, end_page, page_blocks));
  }
  mx::array sub = mx::slice(pooled_keys_buf.inner, {0, 0, start_blk, 0}, {b, 1, end_blk, d});
  mx::array grouped = mx::reshape(sub, {b, 1, n_pages, page_blocks, d});
  mx::array k_min = mx::min(grouped, 3, false);
  mx::array k_max = mx::max(grouped, 3, false);

  // NeoX RoPE pairs (j, j+32) for j in 0..32: r_max = max_b sqrt(k_j^2 + k_{j+32}^2) * 1.004.
  mx::array g_f32 = mx::astype(grouped, mx::float32);
  mx::array k0 = mx::slice(g_f32, {0, 0, 0, 0, 0}, {b, 1, n_pages, page_blocks, 32});
  mx::array k1 = mx::slice(g_f32, {0, 0, 0, 0, 32}, {b, 1, n_pages, page_blocks, 64});
  mx::array radii = mx::sqrt(mx::add(mx::square(k0), mx::square(k1)));
  mx::array r_max = mx::astype(
      mx::multiply(mx::max(radii, 3, false), mx::array(1.004f)), pooled_keys_buf.inner.dtype());
  return std::make_unique<MlxArray>(mx::concatenate({k_min, k_max, r_max}, 3));
}

std::unique_ptr<MlxArray> op_qsa_select_topk_quest(
    const MlxArray& q_rot,
    const MlxArray& pooled_keys_buf,
    const MlxArray& page_bounds_buf,
    std::int32_t valid_blocks,
    std::int32_t valid_pages,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    std::int32_t block_topk,
    std::int32_t page_blocks,
    std::int32_t page_topk) {
  if (page_blocks <= 0 || page_topk <= 0 || page_topk * page_blocks < block_topk) {
    throw std::invalid_argument("invalid Quest page_blocks/page_topk for block_topk");
  }
  if (valid_blocks <= page_topk * page_blocks) {
    return op_qsa_select_topk_blocks(
        q_rot, pooled_keys_buf, valid_blocks, past_len, compress_ratio, block_topk);
  }
  if (q_rot.inner.shape(2) >= 16 && q_rot.inner.shape(3) == 128 && page_blocks == 16) {
    return op_qsa_select_topk_quest_prefill(
        q_rot, pooled_keys_buf, page_bounds_buf, valid_blocks, valid_pages, past_len,
        compress_ratio, block_topk, page_blocks, page_topk);
  }

  static const auto k_score_pages = mx::fast::metal_kernel(
      "oxil_qsa_score_pages_rope", {"q_rot", "page_bounds", "params", "inv_sqrt_d"},
      {"page_scores"}, kQsaScorePagesSrc);
  static const auto k_sel_pages = mx::fast::metal_kernel(
      "oxil_qsa_select_topk_pages", {"scores", "params"}, {"top_out"}, make_radix_topk_src(false));
  static const auto k_score_cands = mx::fast::metal_kernel(
      "oxil_qsa_score_cand_blocks", {"q_rot", "k_pool", "page_ids", "params", "inv_sqrt_d"},
      {"cand_scores"}, kQsaScoreCandBlocksSrc);
  static const auto k_sel_mapped = mx::fast::metal_kernel(
      "oxil_qsa_select_topk_mapped", {"scores", "page_ids", "params"}, {"top_out"},
      make_radix_topk_src(true));

  mx::array q_c = mx::contiguous(q_rot.inner);
  mx::array k_c = mx::contiguous(pooled_keys_buf.inner);
  mx::array b_c = mx::contiguous(page_bounds_buf.inner);

  mx::Dtype dt = q_c.dtype();
  int h_idx = q_c.shape(1);
  int l_q = q_c.shape(2);
  int d_idx = q_c.shape(3);
  int n_pages_total = (valid_blocks + page_blocks - 1) / page_blocks;
  int n_cand = page_topk * page_blocks;
  mx::array inv_arr(1.0f / std::sqrt(static_cast<float>(d_idx)), mx::float32);

  std::int32_t p1[6] = {l_q, n_pages_total, valid_pages, past_len, compress_ratio, page_blocks};
  mx::array p1_arr(p1, mx::Shape{6}, mx::int32);
  int page_tgs = (n_pages_total + 3) / 4;
  auto page_scores = k_score_pages(
      {q_c, b_c, p1_arr, inv_arr}, {mx::Shape{l_q, n_pages_total}}, {mx::float32},
      {32 * page_tgs, 4, 1}, {32, 4, 1}, {{"T", dt}, {"H_IDX", h_idx}, {"D_IDX", d_idx}},
      std::nullopt, false, {});

  std::int32_t p2[5] = {n_pages_total, past_len, compress_ratio, page_blocks, page_topk};
  mx::array p2_arr(p2, mx::Shape{5}, mx::int32);
  auto page_ids = k_sel_pages(
      {page_scores.at(0), p2_arr}, {mx::Shape{l_q, page_topk}}, {mx::int32}, {512, l_q, 1},
      {512, 1, 1}, {}, std::nullopt, false, {});

  std::int32_t p3[7] = {
      l_q, page_topk, page_blocks, past_len, compress_ratio, n_cand, valid_blocks};
  mx::array p3_arr(p3, mx::Shape{7}, mx::int32);
  int cand_tgs = (n_cand + 3) / 4;
  auto cand_scores = k_score_cands(
      {q_c, k_c, page_ids.at(0), p3_arr, inv_arr}, {mx::Shape{l_q, n_cand}}, {mx::float32},
      {32 * cand_tgs, 4 * l_q, 1}, {32, 4, 1}, {{"T", dt}, {"H_IDX", h_idx}, {"D_IDX", d_idx}},
      std::nullopt, false, {});

  std::int32_t p4[7] = {
      n_cand, page_topk, page_blocks, past_len, compress_ratio, block_topk, valid_blocks};
  mx::array p4_arr(p4, mx::Shape{7}, mx::int32);
  auto top_blocks = k_sel_mapped(
      {cand_scores.at(0), page_ids.at(0), p4_arr}, {mx::Shape{l_q, block_topk}}, {mx::int32},
      {512, l_q, 1}, {512, 1, 1}, {}, std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(top_blocks.at(0)));
}

}  // namespace oxil::bridge
