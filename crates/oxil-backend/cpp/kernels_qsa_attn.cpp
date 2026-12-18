#include "kernels.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Unified GQA-shared TG-staged direct-indexed sparse attention (Pass 1 / single-pass).
// Runtime params = [l_q, k_cap, k_sel, past_len]. Zero recompilation across sequence lengths.
const std::string kQsaSparseP1Src = R"(
  constexpr int GQA = 8;
  constexpr int EPT = D / 32;
  const uint l_q = uint(params[0]);
  const uint k_cap = uint(params[1]);
  const int k_sel = params[2];
  const int past_len = params[3];
  const uint kv_h = threadgroup_position_in_grid.y;
  const uint q_sp = threadgroup_position_in_grid.z;
  const uint q_idx = q_sp / uint(SPLITS);
  const uint sp = q_sp % uint(SPLITS);
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint q_h = kv_h * uint(GQA) + sg;

  threadgroup T ks[COMPRESS * D];
  threadgroup T vs[COMPRESS * D];

  const device T* qp = q
      + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D)
      + size_t(lane) * size_t(EPT);
  float qv[EPT];
  float acc[EPT];
  for (int i = 0; i < EPT; ++i) {
    qv[i] = float(qp[i]);
    acc[i] = 0.0f;
  }
  float m = -INFINITY;
  float l = 0.0f;

  const device T* k_head = k_buf + size_t(kv_h) * size_t(k_cap) * size_t(D);
  const device T* v_head = v_buf + size_t(kv_h) * size_t(k_cap) * size_t(D);
  const device int* blk_row = top_blocks + size_t(q_idx) * size_t(k_sel);

  const int b_start = (int(sp) * k_sel) / SPLITS;
  const int b_end = ((int(sp) + 1) * k_sel) / SPLITS;
  constexpr int LOAD_ELEMS = (COMPRESS * D) / 256;
  const uint ld_tok = tid / uint(D / LOAD_ELEMS);
  const uint ld_off = (tid % uint(D / LOAD_ELEMS)) * uint(LOAD_ELEMS);

  const int complete_blks = (past_len + int(q_idx) + 1) / COMPRESS;
  for (int bi = b_start; bi < b_end; ++bi) {
    const int blk = blk_row[bi];
    if (blk < 0 || blk >= complete_blks) continue;
    const size_t tok_pos = size_t(blk) * size_t(COMPRESS) + size_t(ld_tok);
    const device T* kg = k_head + tok_pos * size_t(D) + size_t(ld_off);
    const device T* vg = v_head + tok_pos * size_t(D) + size_t(ld_off);
    threadgroup T* ks_dst = ks + size_t(ld_tok) * size_t(D) + size_t(ld_off);
    threadgroup T* vs_dst = vs + size_t(ld_tok) * size_t(D) + size_t(ld_off);
    for (int i = 0; i < LOAD_ELEMS; ++i) {
      ks_dst[i] = kg[i];
      vs_dst[i] = vg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < COMPRESS; ++t) {
      const threadgroup T* kt = ks + size_t(t) * size_t(D) + size_t(lane) * size_t(EPT);
      const threadgroup T* vt = vs + size_t(t) * size_t(D) + size_t(lane) * size_t(EPT);
      float dot = 0.0f;
      for (int i = 0; i < EPT; ++i) dot += qv[i] * float(kt[i]);
      dot = simd_sum(dot) * scale;
      const float new_m = metal::max(m, dot);
      const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - new_m);
      const float p = metal::exp(dot - new_m);
      l = l * alpha + p;
      m = new_m;
      for (int i = 0; i < EPT; ++i) acc[i] = acc[i] * alpha + p * float(vt[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(sp) == SPLITS - 1) {
    const int q_end = past_len + int(q_idx) + 1;
    const int tail_start = (q_end / COMPRESS) * COMPRESS;
    const int tail_len = q_end - tail_start;
    if (tail_len > 0) {
      if (int(ld_tok) < tail_len) {
        const size_t tok_pos = size_t(tail_start) + size_t(ld_tok);
        const device T* kg = k_head + tok_pos * size_t(D) + size_t(ld_off);
        const device T* vg = v_head + tok_pos * size_t(D) + size_t(ld_off);
        threadgroup T* ks_dst = ks + size_t(ld_tok) * size_t(D) + size_t(ld_off);
        threadgroup T* vs_dst = vs + size_t(ld_tok) * size_t(D) + size_t(ld_off);
        for (int i = 0; i < LOAD_ELEMS; ++i) {
          ks_dst[i] = kg[i];
          vs_dst[i] = vg[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int t = 0; t < tail_len; ++t) {
        const threadgroup T* kt = ks + size_t(t) * size_t(D) + size_t(lane) * size_t(EPT);
        const threadgroup T* vt = vs + size_t(t) * size_t(D) + size_t(lane) * size_t(EPT);
        float dot = 0.0f;
        for (int i = 0; i < EPT; ++i) dot += qv[i] * float(kt[i]);
        dot = simd_sum(dot) * scale;
        const float new_m = metal::max(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : metal::exp(m - new_m);
        const float p = metal::exp(dot - new_m);
        l = l * alpha + p;
        m = new_m;
        for (int i = 0; i < EPT; ++i) acc[i] = acc[i] * alpha + p * float(vt[i]);
      }
    }
  }

  if constexpr (SPLITS == 1) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device T* op = out_direct
        + (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D)
        + size_t(lane) * size_t(EPT);
    for (int i = 0; i < EPT; ++i) op[i] = T(acc[i] * inv_l);
  } else {
    const size_t slot = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS) + size_t(sp);
    device float* po = part_o + slot * size_t(D) + size_t(lane) * size_t(EPT);
    for (int i = 0; i < EPT; ++i) po[i] = acc[i];
    if (lane == 0) {
      part_m[slot] = m;
      part_l[slot] = l;
    }
  }
)";

// Pass 2 split-K log-sum-exp combine (runtime l_q, zero recompilation).
const std::string kQsaSparseP2Src = R"(
  const uint q_h = threadgroup_position_in_grid.y;
  const uint q_idx = threadgroup_position_in_grid.z;
  const uint d = thread_index_in_threadgroup;
  const uint l_q = uint(l_q_in);
  const size_t base = (size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(SPLITS);

  float g_max = -INFINITY;
  for (int sp = 0; sp < SPLITS; ++sp) {
    float mv = part_m[base + size_t(sp)];
    if (mv > g_max) g_max = mv;
  }
  float g_l = 0.0f;
  float g_o = 0.0f;
  for (int sp = 0; sp < SPLITS; ++sp) {
    float lv = part_l[base + size_t(sp)];
    if (lv <= 0.0f) continue;
    float w = metal::exp(part_m[base + size_t(sp)] - g_max);
    g_l += w * lv;
    g_o += w * part_o[(base + size_t(sp)) * size_t(D) + size_t(d)];
  }
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  out[(size_t(q_h) * size_t(l_q) + size_t(q_idx)) * size_t(D) + size_t(d)] = T(g_o * inv_l);
)";

}  // namespace

std::unique_ptr<MlxArray> op_qsa_sparse_attention(
    const MlxArray& queries,
    const MlxArray& keys_buf,
    const MlxArray& values_buf,
    const MlxArray& top_blocks,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    float scale) {
  static const auto k_p1 = mx::fast::metal_kernel(
      "oxil_qsa_sparse_p1",
      {"q", "k_buf", "v_buf", "top_blocks", "params", "scale"},
      {"out_direct", "part_o", "part_m", "part_l"},
      kQsaSparseP1Src);
  static const auto k_p2 = mx::fast::metal_kernel(
      "oxil_qsa_sparse_p2",
      {"part_o", "part_m", "part_l", "l_q_in"},
      {"out"},
      kQsaSparseP2Src);

  mx::Dtype dt = queries.inner.dtype();
  int h_q = queries.inner.shape(1);
  int l_q = queries.inner.shape(2);
  int d = queries.inner.shape(3);
  int h_kv = keys_buf.inner.shape(1);
  int k_cap = keys_buf.inner.shape(2);
  int k_sel = top_blocks.inner.shape(1);
  int splits = (l_q <= 4) ? 32 : ((l_q <= 8) ? 8 : 1);

  std::int32_t p1_vals[4] = {l_q, k_cap, k_sel, past_len};
  mx::array p1_params(p1_vals, mx::Shape{4}, mx::int32);
  mx::array scale_arr(scale, mx::float32);

  mx::Shape direct_shape = (splits == 1) ? mx::Shape{1, h_q, l_q, d} : mx::Shape{1};
  mx::Shape po_shape = (splits > 1) ? mx::Shape{h_q, l_q, splits, d} : mx::Shape{1};
  mx::Shape pm_shape = (splits > 1) ? mx::Shape{h_q, l_q, splits} : mx::Shape{1};

  auto p1 = k_p1(
      {queries.inner, keys_buf.inner, values_buf.inner, top_blocks.inner, p1_params, scale_arr},
      {direct_shape, po_shape, pm_shape, pm_shape},
      {dt, mx::float32, mx::float32, mx::float32},
      {32, 8 * h_kv, l_q * splits},
      {32, 8, 1},
      {{"T", dt}, {"D", d}, {"SPLITS", splits}, {"COMPRESS", static_cast<int>(compress_ratio)}},
      std::nullopt, false, {});
  if (splits == 1) {
    return std::make_unique<MlxArray>(std::move(p1.at(0)));
  }

  mx::array lq_arr(static_cast<std::int32_t>(l_q), mx::int32);
  auto p2 = k_p2(
      {p1.at(1), p1.at(2), p1.at(3), lq_arr},
      {mx::Shape{1, h_q, l_q, d}},
      {dt},
      {d, h_q, l_q},
      {d, 1, 1},
      {{"T", dt}, {"D", d}, {"SPLITS", splits}},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(p2.at(0)));
}

}  // namespace oxil::bridge
