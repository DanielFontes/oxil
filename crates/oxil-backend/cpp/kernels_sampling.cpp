#include "bridge.hpp"

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

constexpr int kMaxLogitCands = 4096;

// Single-launch 3-pass Metal logit pruner with 64-bin adaptive threshold tightening.
// Pass 1 computes row max (`rmax`); Pass 2 builds a 64-bin histogram over `[rmax - cutoff, rmax]`
// so `top_k > 0` tightens the cutoff to the exact bin enclosing the top-K tokens (typically 20-80
// candidates even at `temp = 1.0` on a 248K vocab), and `top_k == 0` picks the widest bin `<= MAX_CANDS`.
const std::string kLogitsTailPrunedSrc = R"(
  const uint row = threadgroup_position_in_grid.y;
  const uint t = thread_index_in_threadgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint V = uint(ip[0]);
  const uint top_k = uint(ip[1]);
  const float cutoff = fp[0];
  const size_t x_base = size_t(row) * size_t(V);
  const size_t o_base = size_t(row) * size_t(MAX_CANDS);

  threadgroup float sg_max[32];
  threadgroup atomic_uint hist[64];
  threadgroup atomic_uint row_cnt;
  threadgroup float eff_thresh;
  if (t == 0) atomic_store_explicit(&row_cnt, 0u, memory_order_relaxed);
  if (t < 64u) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float loc = -INFINITY;
  for (uint j = t; j < V; j += 1024u) {
    float v = float(x[x_base + j]);
    if (isfinite(v) && v > loc) loc = v;
  }
  loc = simd_max(loc);
  if (lane == 0) sg_max[sg] = loc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float m = simd_max(sg_max[lane]);
    if (lane == 0) sg_max[0] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float rmax = sg_max[0];
  if (isfinite(rmax)) {
    const float bw = max(cutoff * (1.0f / 64.0f), 1e-6f);
    const float inv_bw = 1.0f / bw;
    const float coarse_thresh = rmax - cutoff;
    for (uint j = t; j < V; j += 1024u) {
      float v = float(x[x_base + j]);
      if (isfinite(v) && v >= coarse_thresh) {
        float d = max(0.0f, rmax - v);
        uint b = min(63u, uint(d * inv_bw));
        atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t == 0) {
      uint cum = 0u;
      float chosen = coarse_thresh;
      if (top_k > 0u) {
        for (uint b = 0u; b < 64u; ++b) {
          cum += atomic_load_explicit(&hist[b], memory_order_relaxed);
          if (cum >= top_k) {
            chosen = (b == 63u) ? coarse_thresh : (rmax - float(b + 1u) * bw - 1e-4f);
            break;
          }
        }
      } else {
        uint prev_cum = 0u;
        for (uint b = 0u; b < 64u; ++b) {
          uint next_cum = prev_cum + atomic_load_explicit(&hist[b], memory_order_relaxed);
          if (next_cum > uint(MAX_CANDS)) {
            chosen = (b == 0u) ? (rmax - bw - 1e-4f) : (rmax - float(b) * bw - 1e-4f);
            break;
          }
          prev_cum = next_cum;
        }
      }
      eff_thresh = chosen;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float thresh = eff_thresh;
    for (uint j = t; j < V; j += 1024u) {
      float v = float(x[x_base + j]);
      if (isfinite(v) && v >= thresh) {
        uint pos = atomic_fetch_add_explicit(&row_cnt, 1u, memory_order_relaxed);
        if (pos < uint(MAX_CANDS)) {
          out_ids[o_base + pos] = j;
          out_vals[o_base + pos] = v;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) out_counts[row] = atomic_load_explicit(&row_cnt, memory_order_relaxed);
)";

inline std::uint64_t pack_logit_cand(std::uint32_t id, float val) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &val, sizeof(bits));
  return (static_cast<std::uint64_t>(id) << 32) | static_cast<std::uint64_t>(bits);
}

rust::Vec<std::uint64_t> op_logits_topk_gpu(const mx::array& flat, int rows, int vocab, int top_k) {
  int eff_k = std::min(top_k, vocab);
  mx::array neg = mx::negative(flat);
  mx::array part = mx::argpartition(neg, eff_k - 1, -1);
  mx::array top_idx = mx::slice(part, {0, 0}, {rows, eff_k});
  mx::array top_vals = mx::astype(mx::take_along_axis(flat, top_idx, -1), mx::float32);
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

}  // namespace

rust::Vec<std::uint64_t> op_logits_tail_pruned(
    const MlxArray& logits, float cutoff_delta, std::int32_t top_k) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_logits_tail_pruned_v2",
      {"x", "ip", "fp"},
      {"out_ids", "out_vals", "out_counts"},
      kLogitsTailPrunedSrc);
  mx::array arr = logits.inner;
  if (arr.ndim() < 1) return {};
  int vocab = arr.shape().back();
  if (vocab <= 0) return {};
  int rows = static_cast<int>(arr.size() / static_cast<std::size_t>(vocab));
  if (rows <= 0) return {};

  mx::array flat = mx::reshape(arr, {rows, vocab});
  int safe_top_k = top_k > 0 ? std::min(static_cast<int>(top_k), vocab) : 0;
  std::int32_t ip_vals[2] = {static_cast<std::int32_t>(vocab), static_cast<std::int32_t>(safe_top_k)};
  mx::array ip = mx::array(ip_vals, mx::Shape{2}, mx::int32);
  mx::array fp = mx::array(&cutoff_delta, mx::Shape{1}, mx::float32);
  auto outs = kernel(
      {flat, ip, fp},
      {mx::Shape{rows, kMaxLogitCands}, mx::Shape{rows, kMaxLogitCands}, mx::Shape{rows}},
      {mx::uint32, mx::float32, mx::uint32},
      {1024, rows, 1},
      {1024, 1, 1},
      {{"T", flat.dtype()}, {"MAX_CANDS", kMaxLogitCands}},
      std::nullopt,
      false,
      {});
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

}  // namespace oxil::bridge
