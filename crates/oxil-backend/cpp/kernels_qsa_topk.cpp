#include "kernels.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Kernel 1 (Decode / Verify L_q <= 15): Fused FP32 QSA block scoring sharing k_pool across ALL
// L_q queries (cuts k_pool DRAM reads by 2x for MTP L=2: saves 83.9 MB/step at 131K!).
const std::string kQsaScoreBlocksSrc = R"(
  const uint blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint l_q = uint(params[0]);
  const uint n_blk = uint(params[1]);
  const uint past_len = uint(params[2]);
  const uint compress = uint(params[3]);
  if (blk >= n_blk) return;

  const uint complete_max = (past_len + l_q) / compress;
  if (blk >= complete_max) {
    if (lane == 0u) {
      for (uint q_idx = 0u; q_idx < l_q; ++q_idx) {
        scores[size_t(q_idx) * size_t(n_blk) + size_t(blk)] = -INFINITY;
      }
    }
    return;
  }

  constexpr int EPT = D_IDX / 32;
  const device T* kp = k_pool + size_t(blk) * size_t(D_IDX) + size_t(lane) * size_t(EPT);
  float kv[EPT];
  for (int i = 0; i < EPT; ++i) kv[i] = float(kp[i]);

  for (uint q_idx = 0u; q_idx < l_q; ++q_idx) {
    const uint complete = (past_len + q_idx + 1u) / compress;
    if (blk >= complete) {
      if (lane == 0u) scores[size_t(q_idx) * size_t(n_blk) + size_t(blk)] = -INFINITY;
      continue;
    }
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
    if (lane == 0u) {
      scores[size_t(q_idx) * size_t(n_blk) + size_t(blk)] = total * inv_sqrt_d;
    }
  }
)";

// Kernel 1b (Prefill MMA, L_q >= 16, D_IDX = 128): BQ=16 x BK=32 tiled simdgroup_matrix scoring.
// Loads each K_pool block ONCE per 16 queries (16x DRAM reduction) and runs on Apple tensor units.
const std::string kQsaScoreBlocksMmaSrc = R"(
  const uint blk0 = threadgroup_position_in_grid.x * 32u;
  const uint q0 = threadgroup_position_in_grid.y * 16u;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint l_q = uint(params[0]);
  const uint n_blk = uint(params[1]);
  const uint past_len = uint(params[2]);
  const uint compress = uint(params[3]);
  if (q0 >= l_q || blk0 >= n_blk) return;

  const uint q_max = metal::min(q0 + 15u, l_q - 1u);
  const uint complete_max = (past_len + q_max + 1u) / compress;
  if (blk0 >= complete_max) {
    for (uint i = 0u; i < 4u; ++i) {
      const uint idx = tid + i * 128u;
      const uint qi = q0 + (idx >> 5u);
      const uint bi = blk0 + (idx & 31u);
      if (qi < l_q && bi < n_blk) scores[size_t(qi) * size_t(n_blk) + size_t(bi)] = -INFINITY;
    }
    return;
  }

  threadgroup half k_s[32 * 128];
  threadgroup half q_s[16 * 128];
  threadgroup float tmp[16 * 32];
  threadgroup float tot[16 * 32];

  {
    const uint r = tid >> 2u;
    const uint c0 = (tid & 3u) * 32u;
    const uint bi = blk0 + r;
    threadgroup half* dst = k_s + r * 128u + c0;
    if (bi < n_blk) {
      const device T* src = k_pool + size_t(bi) * 128u + c0;
      for (uint i = 0u; i < 32u; ++i) dst[i] = half(src[i]);
    } else {
      for (uint i = 0u; i < 32u; ++i) dst[i] = half(0.0f);
    }
  }
  for (uint i = 0u; i < 4u; ++i) tot[tid + i * 128u] = 0.0f;

  const uint sg_r = (sg >> 1u) * 8u;
  const uint sg_c = (sg & 1u) * 16u;
  for (int h = 0; h < H_IDX; ++h) {
    {
      const uint r = tid >> 3u;
      const uint c0 = (tid & 7u) * 16u;
      const uint qi = q0 + r;
      threadgroup half* dst = q_s + r * 128u + c0;
      if (qi < l_q) {
        const device T* src = q_rot + (size_t(h) * size_t(l_q) + size_t(qi)) * 128u + c0;
        for (uint i = 0u; i < 16u; ++i) dst[i] = half(src[i]);
      } else {
        for (uint i = 0u; i < 16u; ++i) dst[i] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_half8x8 qm, k0, k1;
      simdgroup_load(qm, q_s + sg_r * 128u + c * 8u, 128u);
      simdgroup_load(k0, k_s + sg_c * 128u + c * 8u, 128u, ulong2(0, 0), true);
      simdgroup_load(k1, k_s + (sg_c + 8u) * 128u + c * 8u, 128u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s0, qm, k0, s0);
      simdgroup_multiply_accumulate(s1, qm, k1, s1);
    }
    simdgroup_store(s0, tmp + sg_r * 32u + sg_c, 32u);
    simdgroup_store(s1, tmp + sg_r * 32u + sg_c + 8u, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < 4u; ++i) {
      const uint idx = tid + i * 128u;
      const float v = tmp[idx];
      if (v > 0.0f) tot[idx] += v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 4u; ++i) {
    const uint idx = tid + i * 128u;
    const uint qi = q0 + (idx >> 5u);
    const uint bi = blk0 + (idx & 31u);
    if (qi < l_q && bi < n_blk) {
      const uint complete = (past_len + qi + 1u) / compress;
      scores[size_t(qi) * size_t(n_blk) + size_t(bi)] =
          (bi < complete) ? (tot[idx] * inv_sqrt_d) : -INFINITY;
    }
  }
)";

// Kernel 2: 3-pass shifted 8-bit radix (24-bit precision) with 8-bank histogram (8x less contention).
// Runtime params = [n_blk, past_len, compress, k_sel]. Emits strictly ascending int32[L_q, k_sel].
const std::string kQsaSelectTopkSrc = R"(
  constexpr uint TG = 1024;
  const uint q_idx = threadgroup_position_in_grid.y;
  const uint tid = thread_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint n_blk = uint(params[0]);
  const uint past_len = uint(params[1]);
  const uint compress = uint(params[2]);
  const uint k_sel = uint(params[3]);
  const uint complete = (past_len + q_idx + 1u) / compress;
  device int* out_row = top_blocks + size_t(q_idx) * size_t(k_sel);

  if (complete <= k_sel) {
    for (uint i = tid; i < k_sel; i += TG) {
      out_row[i] = (i < complete) ? int(i) : -1;
    }
    return;
  }

  threadgroup atomic_uint hist[8][256];
  threadgroup uint hist_sum[256];
  threadgroup uint shared_state[3];
  threadgroup uint sg_cnt[32];

  const device float* row_s = scores + size_t(q_idx) * size_t(n_blk);

  if (tid == 0u) {
    shared_state[0] = 0u;
    shared_state[1] = k_sel;
    shared_state[2] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint bank = sg & 7u;
  for (int pass = 0; pass < 3; ++pass) {
    const uint shift = uint(24 - pass * 8);
    const uint mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
    const uint pref = shared_state[0];
    for (uint i = tid; i < 2048u; i += TG) {
      atomic_store_explicit(&hist[i >> 8u][i & 255u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < complete; e += TG) {
      float sc = row_s[e];
      uint k = (sc < 0.0f) ? 0u : ((sc == 0.0f) ? 1u : (metal::isnan(sc) ? 0xFFFFFFFFu : ((as_type<uint>(sc) << 1u) | 1u)));
      if (k != 0u && (k & mask) == pref) {
        atomic_fetch_add_explicit(&hist[bank][(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 256u) {
      uint s = 0u;
      for (uint b = 0u; b < 8u; ++b) s += atomic_load_explicit(&hist[b][tid], memory_order_relaxed);
      hist_sum[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      uint rem = shared_state[1];
      uint acc = 0u;
      for (int b = 255; b >= 0; --b) {
        uint c = hist_sum[b];
        if (acc + c >= rem) {
          shared_state[0] = pref | (uint(b) << shift);
          shared_state[1] = rem - acc;
          shared_state[2] = c;
          break;
        }
        acc += c;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint thresh = shared_state[0] & 0xFFFFFF00u;
  const uint tie_skip = shared_state[2] - shared_state[1];

  uint tie_base = 0u;
  uint out_base = 0u;
  for (uint base = 0u; base < complete; base += TG) {
    const uint e = base + tid;
    uint k = 0u;
    if (e < complete) {
      float sc = row_s[e];
      k = (sc < 0.0f) ? 0u : ((sc == 0.0f) ? 1u : (metal::isnan(sc) ? 0xFFFFFFFFu : ((as_type<uint>(sc) << 1u) | 1u)));
    }
    const uint k24 = k & 0xFFFFFF00u;
    const bool is_gt = (e < complete) && (k != 0u) && (k24 > thresh);
    const bool is_eq = (e < complete) && (k != 0u) && (k24 == thresh);

    uint t_local = simd_prefix_exclusive_sum(uint(is_eq));
    if (lane == 31) sg_cnt[sg] = t_local + uint(is_eq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      uint v = sg_cnt[lane];
      sg_cnt[lane] = simd_prefix_exclusive_sum(v);
      if (lane == 31) shared_state[0] = sg_cnt[31] + v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tie_rank = tie_base + sg_cnt[sg] + t_local;
    tie_base += shared_state[0];

    const bool pick = is_gt || (is_eq && tie_rank >= tie_skip);
    uint p_local = simd_prefix_exclusive_sum(uint(pick));
    if (lane == 31) sg_cnt[sg] = p_local + uint(pick);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      uint v = sg_cnt[lane];
      sg_cnt[lane] = simd_prefix_exclusive_sum(v);
      if (lane == 31) shared_state[1] = sg_cnt[31] + v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pick) {
      const uint pos = out_base + sg_cnt[sg] + p_local;
      if (pos < k_sel) out_row[pos] = int(e);
    }
    out_base += shared_state[1];
  }
)";

}  // namespace

std::unique_ptr<MlxArray> op_qsa_select_topk_blocks(
    const MlxArray& q_rot,
    const MlxArray& pooled_keys_buf,
    std::int32_t valid_blocks,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    std::int32_t block_topk) {
  static const auto k_score = mx::fast::metal_kernel(
      "oxil_qsa_score_blocks", {"q_rot", "k_pool", "params", "inv_sqrt_d"}, {"scores"},
      kQsaScoreBlocksSrc);
  static const auto k_score_mma = mx::fast::metal_kernel(
      "oxil_qsa_score_blocks_mma", {"q_rot", "k_pool", "params", "inv_sqrt_d"}, {"scores"},
      kQsaScoreBlocksMmaSrc, "#include <metal_simdgroup_matrix>\n");
  static const auto k_select = mx::fast::metal_kernel(
      "oxil_qsa_select_topk", {"scores", "params"}, {"top_blocks"}, kQsaSelectTopkSrc);

  mx::Dtype dt = q_rot.inner.dtype();
  int h_idx = q_rot.inner.shape(1);
  int l_q = q_rot.inner.shape(2);
  int d_idx = q_rot.inner.shape(3);
  int n_blk = static_cast<int>(valid_blocks);
  int k_sel = static_cast<int>(block_topk);
  float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_idx));

  std::int32_t score_p[4] = {l_q, n_blk, past_len, compress_ratio};
  mx::array score_params(score_p, mx::Shape{4}, mx::int32);
  mx::array inv_arr(inv_sqrt_d, mx::float32);
  mx::array scores_arr = (l_q >= 16 && d_idx == 128)
      ? k_score_mma(
            {q_rot.inner, pooled_keys_buf.inner, score_params, inv_arr},
            {mx::Shape{l_q, n_blk}},
            {mx::float32},
            {32 * ((n_blk + 31) / 32), 4 * ((l_q + 15) / 16), 1},
            {32, 4, 1},
            {{"T", dt}, {"H_IDX", h_idx}},
            std::nullopt, false, {})
            .at(0)
      : k_score(
            {q_rot.inner, pooled_keys_buf.inner, score_params, inv_arr},
            {mx::Shape{l_q, n_blk}},
            {mx::float32},
            {32 * ((n_blk + 3) / 4), 4, 1},
            {32, 4, 1},
            {{"T", dt}, {"H_IDX", h_idx}, {"D_IDX", d_idx}},
            std::nullopt, false, {})
            .at(0);

  std::int32_t sel_p[4] = {n_blk, past_len, compress_ratio, k_sel};
  mx::array sel_params(sel_p, mx::Shape{4}, mx::int32);
  auto sel = k_select(
      {scores_arr, sel_params},
      {mx::Shape{l_q, k_sel}},
      {mx::int32},
      {1024, l_q, 1},
      {1024, 1, 1},
      {},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(sel.at(0)));
}

}  // namespace oxil::bridge
