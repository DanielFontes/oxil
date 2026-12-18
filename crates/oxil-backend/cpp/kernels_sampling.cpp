#include "bridge.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

constexpr int kMaxLogitCands = 4096;
constexpr int kLogitSplits = 8;

// Multi-TG 3-stage parallel Metal logit pruner (SPLITS = 8 TGs/row -> 8x wider GPU utilization
// for L=1/2 MTP and 64 TGs saturating M1-M5 GPUs for L=8 DFlash2!).
// Stage 1: Each split computes partial row max over V / SPLITS elements.
const std::string kLogitsMaxSplitSrc = R"(
  const uint sp = threadgroup_position_in_grid.x;
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint V = uint(ip[0]);
  const uint j_start = (sp * V) / uint(SPLITS);
  const uint j_end = ((sp + 1u) * V) / uint(SPLITS);
  const size_t x_base = size_t(row) * size_t(V);

  threadgroup float sg_max[8];
  float loc = -INFINITY;
  for (uint j = j_start + t; j < j_end; j += 256u) {
    float v = float(x[x_base + j]);
    if (isfinite(v) && v > loc) loc = v;
  }
  loc = simd_max(loc);
  if (lane == 0u) sg_max[sg] = loc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    float m = sg_max[lane];
    m = max(m, simd_shuffle_down(m, 4));
    m = max(m, simd_shuffle_down(m, 2));
    m = max(m, simd_shuffle_down(m, 1));
    if (lane == 0u) part_max[row * uint(SPLITS) + sp] = m;
  }
)";

// Stage 2: Each split loads the 8 partial maxes -> exact rmax, builds a local 64-bin histogram
// over its chunk, and stores into `part_hist[row, sp, 64]`.
const std::string kLogitsHistSplitSrc = R"(
  const uint sp = threadgroup_position_in_grid.x;
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const uint V = uint(ip[0]);
  const float cutoff = fp[0];
  const uint j_start = (sp * V) / uint(SPLITS);
  const uint j_end = ((sp + 1u) * V) / uint(SPLITS);
  const size_t x_base = size_t(row) * size_t(V);

  threadgroup atomic_uint hist[64];
  if (t < 64u) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float rmax = -INFINITY;
  for (uint s = 0u; s < uint(SPLITS); ++s) {
    float mv = part_max[row * uint(SPLITS) + s];
    if (mv > rmax) rmax = mv;
  }
  if (isfinite(rmax)) {
    const float bw = max(cutoff * (1.0f / 64.0f), 1e-6f);
    const float inv_bw = 1.0f / bw;
    const float coarse_thresh = rmax - cutoff;
    for (uint j = j_start + t; j < j_end; j += 256u) {
      float v = float(x[x_base + j]);
      if (isfinite(v) && v >= coarse_thresh) {
        float d = max(0.0f, rmax - v);
        uint b = min(63u, uint(d * inv_bw));
        atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 64u) {
    part_hist[(row * uint(SPLITS) + sp) * 64u + t] =
        atomic_load_explicit(&hist[t], memory_order_relaxed);
  }
)";

// Stage 3: Reduces `part_hist` across the 8 splits into exact `eff_thresh` and gathers all
// surviving candidates in parallel across `SPLITS` TGs per row using global atomic `out_counts`.
const std::string kLogitsGatherSplitSrc = R"(
  const uint sp = threadgroup_position_in_grid.x;
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const uint V = uint(ip[0]);
  const uint top_k = uint(ip[1]);
  const float cutoff = fp[0];
  const uint j_start = (sp * V) / uint(SPLITS);
  const uint j_end = ((sp + 1u) * V) / uint(SPLITS);
  const size_t x_base = size_t(row) * size_t(V);
  const size_t o_base = size_t(row) * size_t(MAX_CANDS);

  threadgroup uint hsum[64];
  threadgroup float eff_thresh;
  threadgroup float row_rmax;
  threadgroup uint row_overflow;
  if (t < 64u) {
    uint s = 0u;
    for (uint k = 0u; k < uint(SPLITS); ++k) {
      s += part_hist[(row * uint(SPLITS) + k) * 64u + t];
    }
    hsum[t] = s;
  }
  if (t == 0u) {
    float rm = -INFINITY;
    for (uint k = 0u; k < uint(SPLITS); ++k) {
      float mv = part_max[row * uint(SPLITS) + k];
      if (mv > rm) rm = mv;
    }
    row_rmax = rm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float rmax = row_rmax;
  if (!isfinite(rmax)) return;

  if (t == 0u) {
    const float bw = max(cutoff * (1.0f / 64.0f), 1e-6f);
    const float eps = max(1e-4f, 1e-4f * fabs(rmax));
    const float coarse_thresh = rmax - cutoff;
    uint cum = 0u;
    float chosen = coarse_thresh;
    uint ovf = 0u;
    if (top_k > 0u) {
      for (uint b = 0u; b < 64u; ++b) {
        cum += hsum[b];
        if (cum >= top_k) {
          chosen = (b == 63u) ? coarse_thresh : (rmax - float(b + 1u) * bw - eps);
          break;
        }
      }
    } else {
      for (uint b = 0u; b < 64u; ++b) {
        cum += hsum[b];
      }
      if (cum > uint(MAX_CANDS)) {
        ovf = 1u;
        if (sp == 0u) {
          out_counts[row] = uint(MAX_CANDS) + 1u;
        }
      }
    }
    eff_thresh = chosen;
    row_overflow = ovf;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (row_overflow != 0u) return;

  const float thresh = eff_thresh;
  device atomic_uint* row_cnt = (device atomic_uint*)(out_counts + row);
  for (uint j = j_start + t; j < j_end; j += 256u) {
    float v = float(x[x_base + j]);
    if (isfinite(v) && v >= thresh) {
      uint pos = atomic_fetch_add_explicit(row_cnt, 1u, memory_order_relaxed);
      if (pos < uint(MAX_CANDS)) {
        out_ids[o_base + pos] = j;
        out_vals[o_base + pos] = v;
      }
    }
  }
)";

inline std::uint64_t pack_logit_cand(std::uint32_t id, float val) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &val, sizeof(bits));
  return (static_cast<std::uint64_t>(id) << 32) | static_cast<std::uint64_t>(bits);
}

rust::Vec<std::uint64_t> op_logits_topk_gpu(const mx::array& flat, int rows, int vocab, int top_k) {
  int eff_k = std::min(top_k, vocab);
  mx::array neg_inf = mx::array(-std::numeric_limits<float>::infinity(), flat.dtype());
  mx::array finite_flat = mx::where(mx::isfinite(flat), flat, neg_inf);
  mx::array neg = mx::negative(finite_flat);
  mx::array part = mx::argpartition(neg, eff_k - 1, -1);
  mx::array top_idx = mx::slice(part, {0, 0}, {rows, eff_k});
  mx::array top_vals = mx::astype(mx::take_along_axis(finite_flat, top_idx, -1), mx::float32);
  mx::array top_u32 = mx::astype(top_idx, mx::uint32);
  mx::eval(std::vector<mx::array>{top_u32, top_vals});
  const auto* ids_ptr = top_u32.data<std::uint32_t>();
  const auto* vals_ptr = top_vals.data<float>();
  rust::Vec<std::uint64_t> out;
  out.reserve(static_cast<std::size_t>(rows) * (static_cast<std::size_t>(eff_k) + 1));
  for (int r = 0; r < rows; ++r) {
    out.push_back(static_cast<std::uint64_t>(eff_k));
    std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(eff_k);
    for (int i = 0; i < eff_k; ++i) {
      out.push_back(pack_logit_cand(ids_ptr[base + i], vals_ptr[base + i]));
    }
  }
  return out;
}

const std::string kLogitsHistPerRowSrc = R"(
  const uint sp = threadgroup_position_in_grid.x;
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const float cutoff = row_cutoffs[row];
  if (!(cutoff >= 0.0f)) return;
  const uint V = uint(ip[0]);
  const uint j_start = (sp * V) / uint(SPLITS);
  const uint j_end = ((sp + 1u) * V) / uint(SPLITS);
  const size_t x_base = size_t(row) * size_t(V);

  threadgroup atomic_uint hist[64];
  if (t < 64u) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float rmax = -INFINITY;
  for (uint s = 0u; s < uint(SPLITS); ++s) {
    float mv = part_max[row * uint(SPLITS) + s];
    if (mv > rmax) rmax = mv;
  }
  if (isfinite(rmax)) {
    const float bw = max(cutoff * (1.0f / 64.0f), 1e-6f);
    const float inv_bw = 1.0f / bw;
    const float coarse_thresh = rmax - cutoff;
    for (uint j = j_start + t; j < j_end; j += 256u) {
      float v = float(x[x_base + j]);
      if (isfinite(v) && v >= coarse_thresh) {
        float d = max(0.0f, rmax - v);
        uint b = min(63u, uint(d * inv_bw));
        atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 64u) {
    part_hist[(row * uint(SPLITS) + sp) * 64u + t] =
        atomic_load_explicit(&hist[t], memory_order_relaxed);
  }
)";

const std::string kLogitsGatherPerRowSrc = R"(
  const uint sp = threadgroup_position_in_grid.x;
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const float cutoff = row_cutoffs[row];
  if (!(cutoff >= 0.0f)) return;
  const uint V = uint(ip[0]);
  const uint top_k = uint(row_top_ks[row]);
  const uint j_start = (sp * V) / uint(SPLITS);
  const uint j_end = ((sp + 1u) * V) / uint(SPLITS);
  const size_t x_base = size_t(row) * size_t(V);
  const size_t o_base = size_t(row) * size_t(MAX_CANDS);

  threadgroup uint hsum[64];
  threadgroup float eff_thresh;
  threadgroup float row_rmax;
  threadgroup uint row_overflow;
  if (t < 64u) {
    uint s = 0u;
    for (uint k = 0u; k < uint(SPLITS); ++k) {
      s += part_hist[(row * uint(SPLITS) + k) * 64u + t];
    }
    hsum[t] = s;
  }
  if (t == 0u) {
    float rm = -INFINITY;
    for (uint k = 0u; k < uint(SPLITS); ++k) {
      float mv = part_max[row * uint(SPLITS) + k];
      if (mv > rm) rm = mv;
    }
    row_rmax = rm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float rmax = row_rmax;
  if (!isfinite(rmax)) return;

  if (t == 0u) {
    const float bw = max(cutoff * (1.0f / 64.0f), 1e-6f);
    const float eps = max(1e-4f, 1e-4f * fabs(rmax));
    const float coarse_thresh = rmax - cutoff;
    uint cum = 0u;
    float chosen = coarse_thresh;
    uint ovf = 0u;
    if (top_k > 0u) {
      for (uint b = 0u; b < 64u; ++b) {
        cum += hsum[b];
        if (cum >= top_k) {
          chosen = (b == 63u) ? coarse_thresh : (rmax - float(b + 1u) * bw - eps);
          break;
        }
      }
    } else {
      for (uint b = 0u; b < 64u; ++b) {
        cum += hsum[b];
      }
      if (cum > uint(MAX_CANDS)) {
        ovf = 1u;
        if (sp == 0u) {
          out_counts[row] = uint(MAX_CANDS) + 1u;
        }
      }
    }
    eff_thresh = chosen;
    row_overflow = ovf;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (row_overflow != 0u) return;

  const float thresh = eff_thresh;
  device atomic_uint* row_cnt = (device atomic_uint*)(out_counts + row);
  for (uint j = j_start + t; j < j_end; j += 256u) {
    float v = float(x[x_base + j]);
    if (isfinite(v) && v >= thresh) {
      uint pos = atomic_fetch_add_explicit(row_cnt, 1u, memory_order_relaxed);
      if (pos < uint(MAX_CANDS)) {
        out_ids[o_base + pos] = j;
        out_vals[o_base + pos] = v;
      }
    }
  }
)";

}  // namespace

rust::Vec<std::uint64_t> op_logits_tail_pruned(
    const MlxArray& logits, float cutoff_delta, std::int32_t top_k) {
  static const auto k_max = mx::fast::metal_kernel(
      "oxil_logits_max_split", {"x", "ip"}, {"part_max"}, kLogitsMaxSplitSrc);
  static const auto k_hist = mx::fast::metal_kernel(
      "oxil_logits_hist_split", {"x", "part_max", "ip", "fp"}, {"part_hist"}, kLogitsHistSplitSrc);
  static const auto k_gather = mx::fast::metal_kernel(
      "oxil_logits_gather_split",
      {"x", "part_max", "part_hist", "ip", "fp"},
      {"out_ids", "out_vals", "out_counts"},
      kLogitsGatherSplitSrc);

  mx::array arr = logits.inner;
  if (arr.ndim() < 1) return {};
  int vocab = arr.shape().back();
  if (vocab <= 0) return {};
  int rows = static_cast<int>(arr.size() / static_cast<std::size_t>(vocab));
  if (rows <= 0) return {};

  mx::array flat = mx::contiguous(mx::reshape(arr, {rows, vocab}));
  int safe_top_k = top_k > 0 ? std::min(static_cast<int>(top_k), vocab) : 0;
  std::int32_t ip_vals[2] = {static_cast<std::int32_t>(vocab), static_cast<std::int32_t>(safe_top_k)};
  mx::array ip = mx::array(ip_vals, mx::Shape{2}, mx::int32);
  mx::array fp = mx::array(&cutoff_delta, mx::Shape{1}, mx::float32);

  auto pmax = k_max(
      {flat, ip},
      {mx::Shape{rows, kLogitSplits}},
      {mx::float32},
      {256 * kLogitSplits, rows, 1},
      {256, 1, 1},
      {{"T", flat.dtype()}, {"SPLITS", kLogitSplits}},
      std::nullopt, false, {});
  auto phist = k_hist(
      {flat, pmax.at(0), ip, fp},
      {mx::Shape{rows, kLogitSplits, 64}},
      {mx::uint32},
      {256 * kLogitSplits, rows, 1},
      {256, 1, 1},
      {{"T", flat.dtype()}, {"SPLITS", kLogitSplits}},
      std::nullopt, false, {});
  auto outs = k_gather(
      {flat, pmax.at(0), phist.at(0), ip, fp},
      {mx::Shape{rows, kMaxLogitCands}, mx::Shape{rows, kMaxLogitCands}, mx::Shape{rows}},
      {mx::uint32, mx::float32, mx::uint32},
      {256 * kLogitSplits, rows, 1},
      {256, 1, 1},
      {{"T", flat.dtype()}, {"SPLITS", kLogitSplits}, {"MAX_CANDS", kMaxLogitCands}},
      std::optional<double>(0.0), false, {});
  mx::eval(outs);

  const auto* ids_ptr = outs.at(0).data<std::uint32_t>();
  const auto* vals_ptr = outs.at(1).data<float>();
  const auto* cnt_ptr = outs.at(2).data<std::uint32_t>();
  rust::Vec<std::uint64_t> out;
  out.reserve(static_cast<std::size_t>(rows) * 128);
  for (int r = 0; r < rows; ++r) {
    std::uint32_t cnt = cnt_ptr[r];
    if (cnt > static_cast<std::uint32_t>(kMaxLogitCands)) {
      if (safe_top_k > 0) return op_logits_topk_gpu(flat, rows, vocab, safe_top_k);
      return {};
    }
    out.push_back(static_cast<std::uint64_t>(cnt));
    std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(kMaxLogitCands);
    for (std::uint32_t i = 0; i < cnt; ++i) {
      out.push_back(pack_logit_cand(ids_ptr[base + i], vals_ptr[base + i]));
    }
  }
  return out;
}

rust::Vec<std::uint64_t> op_logits_tail_pruned_per_row(
    const MlxArray& logits,
    rust::Slice<const float> cutoffs,
    rust::Slice<const std::int32_t> top_ks) {
  static const auto k_max = mx::fast::metal_kernel(
      "oxil_logits_max_split", {"x", "ip"}, {"part_max"}, kLogitsMaxSplitSrc);
  static const auto k_hist = mx::fast::metal_kernel(
      "oxil_logits_hist_split_per_row",
      {"x", "part_max", "ip", "row_cutoffs"},
      {"part_hist"},
      kLogitsHistPerRowSrc);
  static const auto k_gather = mx::fast::metal_kernel(
      "oxil_logits_gather_split_per_row",
      {"x", "part_max", "part_hist", "ip", "row_cutoffs", "row_top_ks"},
      {"out_ids", "out_vals", "out_counts"},
      kLogitsGatherPerRowSrc);

  mx::array arr = logits.inner;
  if (cutoffs.size() != top_ks.size()) {
    throw std::invalid_argument("op_logits_tail_pruned_per_row: cutoffs/top_ks length mismatch");
  }
  if (arr.ndim() < 1) {
    throw std::invalid_argument("op_logits_tail_pruned_per_row: logits must be >= 1D");
  }
  int vocab = arr.shape().back();
  if (vocab <= 0) {
    throw std::invalid_argument("op_logits_tail_pruned_per_row: vocab must be > 0");
  }
  int rows = static_cast<int>(arr.size() / static_cast<std::size_t>(vocab));
  if (rows == 0 && cutoffs.empty()) {
    return {};
  }
  if (rows <= 0 || static_cast<std::size_t>(rows) != cutoffs.size()) {
    throw std::invalid_argument("op_logits_tail_pruned_per_row: logits row count mismatch");
  }

  std::vector<std::int32_t> safe_ks(static_cast<std::size_t>(rows), 0);
  for (int r = 0; r < rows; ++r) {
    const std::int32_t k = top_ks[static_cast<std::size_t>(r)];
    safe_ks[static_cast<std::size_t>(r)] =
        (k > 0) ? std::min(k, static_cast<std::int32_t>(vocab)) : 0;
  }
  mx::array flat = mx::contiguous(mx::reshape(arr, {rows, vocab}));
  std::int32_t ip_vals[2] = {static_cast<std::int32_t>(vocab), 0};
  mx::array ip = mx::array(ip_vals, mx::Shape{2}, mx::int32);
  mx::array row_cut = mx::array(cutoffs.data(), mx::Shape{rows}, mx::float32);
  mx::array row_k = mx::array(safe_ks.data(), mx::Shape{rows}, mx::int32);

  auto pmax = k_max(
      {flat, ip},
      {mx::Shape{rows, kLogitSplits}},
      {mx::float32},
      {256 * kLogitSplits, rows, 1},
      {256, 1, 1},
      {{"T", flat.dtype()}, {"SPLITS", kLogitSplits}},
      std::nullopt, false, {});
  auto phist = k_hist(
      {flat, pmax.at(0), ip, row_cut},
      {mx::Shape{rows, kLogitSplits, 64}},
      {mx::uint32},
      {256 * kLogitSplits, rows, 1},
      {256, 1, 1},
      {{"T", flat.dtype()}, {"SPLITS", kLogitSplits}},
      std::nullopt, false, {});
  auto outs = k_gather(
      {flat, pmax.at(0), phist.at(0), ip, row_cut, row_k},
      {mx::Shape{rows, kMaxLogitCands}, mx::Shape{rows, kMaxLogitCands}, mx::Shape{rows}},
      {mx::uint32, mx::float32, mx::uint32},
      {256 * kLogitSplits, rows, 1},
      {256, 1, 1},
      {{"T", flat.dtype()}, {"SPLITS", kLogitSplits}, {"MAX_CANDS", kMaxLogitCands}},
      std::optional<double>(0.0), false, {});
  mx::eval(outs);

  const auto* ids_ptr = outs.at(0).data<std::uint32_t>();
  const auto* vals_ptr = outs.at(1).data<float>();
  const auto* cnt_ptr = outs.at(2).data<std::uint32_t>();
  rust::Vec<std::uint64_t> out;
  out.reserve(static_cast<std::size_t>(rows) * 128);
  for (int r = 0; r < rows; ++r) {
    if (!(cutoffs[static_cast<std::size_t>(r)] >= 0.0f)) {
      out.push_back(0ULL);
      continue;
    }
    const std::uint32_t cnt = cnt_ptr[r];
    if (cnt > static_cast<std::uint32_t>(kMaxLogitCands)) {
      out.push_back(0xFFFFFFFFFFFFFFFFULL);
      continue;
    }
    out.push_back(static_cast<std::uint64_t>(cnt));
    const std::size_t base = static_cast<std::size_t>(r) * static_cast<std::size_t>(kMaxLogitCands);
    for (std::uint32_t i = 0; i < cnt; ++i) {
      out.push_back(pack_logit_cand(ids_ptr[base + i], vals_ptr[base + i]));
    }
  }
  return out;
}

}  // namespace oxil::bridge
