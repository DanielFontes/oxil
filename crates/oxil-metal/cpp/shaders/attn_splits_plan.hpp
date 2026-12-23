#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace oxil::metal {

inline constexpr std::uint32_t kOxilAttnMaxLanes = 32u;
inline constexpr std::uint32_t kOxilAttnMaxTotalSplits = 512u;

// Per-lane descriptor for 1-dispatch ragged batch FlashDecoding (`B = 1..32`, 48 B, 16B aligned).
struct alignas(16) OxilAttnLaneDesc {
  std::uint64_t k_cache_gpu = 0u;    // offset 0:  MTLBuffer.gpuAddress of lane's K cache
  std::uint64_t v_cache_gpu = 0u;    // offset 8:  MTLBuffer.gpuAddress of lane's V cache
  std::uint32_t q_row = 0u;          // offset 16: row index in q_buf / direct_out / attn_gate
  std::uint32_t kv_len = 0u;         // offset 20: total valid tokens (q_pos + 1)
  std::uint32_t kv_cap = 0u;         // offset 24: allocated capacity of lane's KV cache
  std::uint32_t sliding_window = 0u; // offset 28: 0 = full causal, else SWA window
  std::uint32_t is_sliding = 0u;     // offset 32: 1 = ring buffer (pos % kv_cap)
  std::uint32_t kv_mode = 0u;        // offset 36: 0 = BF16, 1 = TQ4, 2 = q4_gs32_zpf16
  std::uint32_t partial_offset = 0u; // offset 40: reserved
  std::uint32_t flags = 0u;          // offset 44: reserved
};
static_assert(sizeof(OxilAttnLaneDesc) == 48u, "OxilAttnLaneDesc must be 48B");

// Planner cost model & batch geometry input (48 B, 16B aligned).
struct alignas(16) OxilAttnSplitCost {
  std::uint32_t num_lanes = 0u, n_q = 0u, n_kv = 0u, head_dim = 128u;
  std::uint32_t gpu_cores = 16u, target_waves = 4u, max_total_splits = 256u, max_splits_lane = 64u;
  std::uint32_t min_keys_split = 256u, has_attn_gate = 0u;
  float attn_scale = 0.08838835f, reduce_cost_keys = 128.0f;
};
static_assert(sizeof(OxilAttnSplitCost) == 48u, "OxilAttnSplitCost must be 48B");

// GPU dynamic Split-K plan + 16B-aligned indirect dispatch args (1,472 B = 1.44 KiB <= 2.4 KiB!).
struct alignas(16) OxilAttnSplitsPlan {
  std::uint32_t split_indirect[4] = {};    // offset 0  (16B): {total_splits, head_tgs, 1, 0}
  std::uint32_t reduce_indirect[4] = {};   // offset 16 (16B): {num_reduce_lanes, n_q, 1, 0} or {0,0,0,0}
  std::uint32_t num_lanes = 0u, total_splits = 0u, num_reduce_lanes = 0u, has_attn_gate = 0u;
  std::uint32_t n_q = 0u, n_kv = 0u, head_dim = 0u;
  float attn_scale = 0.0f;
  std::uint32_t lane_split_count[32] = {}; // offset 64..191:  per-lane split count (1..255)
  std::uint32_t lane_split_base[32] = {};  // offset 192..319: per-lane starting slot in flat partials
  std::uint32_t reduce_lane_idx[32] = {};  // offset 320..447: compacted lane ids with split_count > 1
  std::uint16_t task_lane_split[512] = {}; // offset 448..1471: O(1) map (lane_idx << 8) | local_split_id
};
static_assert(sizeof(OxilAttnSplitsPlan) == 1472u, "OxilAttnSplitsPlan must be 1472B (<= 2.4 KiB)");
static_assert(offsetof(OxilAttnSplitsPlan, split_indirect) == 0u);
static_assert(offsetof(OxilAttnSplitsPlan, reduce_indirect) == 16u);

inline std::string build_attn_splits_plan_structs() {
  return R"(
struct OxilAttnLaneDesc {
  uint64_t k_cache_gpu, v_cache_gpu;
  uint q_row, kv_len, kv_cap, sliding_window, is_sliding, kv_mode, partial_offset, flags;
};
struct OxilAttnSplitCost {
  uint num_lanes, n_q, n_kv, head_dim, gpu_cores, target_waves, max_total_splits, max_splits_lane;
  uint min_keys_split, has_attn_gate;
  float attn_scale, reduce_cost_keys;
};
struct OxilAttnSplitsPlan {
  uint split_indirect[4], reduce_indirect[4];
  uint num_lanes, total_splits, num_reduce_lanes, has_attn_gate;
  uint n_q, n_kv, head_dim;
  float attn_scale;
  uint lane_split_count[32], lane_split_base[32], reduce_lane_idx[32];
  ushort task_lane_split[512];
};
)";
}

// Metal 3.1/3.2/4.0 dynamic Split-K planner + indirect multi-split reducer kernels (MTLMathModeFast safe).
inline std::string build_attn_splits_plan_kernels() {
  return R"(
// Dynamic Split-K water-filling planner across ragged batch lanes (B = 1..32).
// Grid: {1, 1, 1}, TG: {64, 1, 1}. Sets reduce_indirect = {0, 0, 0} when all lanes have split_count == 1!
kernel void oxil_attn_plan_splits(
    const device OxilAttnLaneDesc* lanes [[buffer(0)]],
    device OxilAttnSplitsPlan* plan [[buffer(1)]],
    constant OxilAttnSplitCost& cost [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tid >= 32u) return;
  const uint B = metal::min(cost.num_lanes, 32u);
  const uint n_kv = metal::max(cost.n_kv, 1u);
  const uint gqa = metal::max(cost.n_q / n_kv, 1u);
  const uint head_tgs = ((gqa + 3u) >> 2u) * n_kv;
  const uint min_k = (cost.min_keys_split > 0u) ? cost.min_keys_split : 256u;
  const uint max_lane_sp = metal::clamp((cost.max_splits_lane > 0u) ? cost.max_splits_lane : 64u, 1u, 255u);
  const uint cap_total = metal::clamp((cost.max_total_splits > 0u) ? cost.max_total_splits : 512u, 1u, 512u);
  const uint cores = metal::max(cost.gpu_cores, 8u);
  const uint waves = metal::clamp((cost.target_waves > 0u) ? cost.target_waves : 4u, 1u, 16u);
  const uint target_tgs = metal::clamp(cores * waves, 32u, 320u);
  const uint budget = metal::min(cap_total, metal::max(B, (target_tgs + head_tgs - 1u) / head_tgs));
  const float red_k = metal::max(cost.reduce_cost_keys, 0.0f);

  uint span_r = 0u, cap_r = 1u, sp_r = 0u;
  if (tid < B) {
    const OxilAttnLaneDesc ld = lanes[tid];
    const uint k_end = ld.kv_len;
    const uint k_start = (ld.sliding_window > 0u && k_end > ld.sliding_window) ? (k_end - ld.sliding_window) : 0u;
    span_r = (k_end > k_start) ? (k_end - k_start) : 0u;
    cap_r = (span_r > min_k) ? metal::clamp(span_r / min_k, 1u, max_lane_sp) : 1u;
    sp_r = 1u;
  }

  // Register-only SIMD0 greedy makespan water-filling (0 TG barriers).
  uint total_sp = B;
  while (total_sp < budget) {
    float eff = 0.0f;
    if (tid < B && sp_r < cap_r) {
      const float cur_k = float(span_r) / float(sp_r);
      const float nxt_k = float(span_r) / float(sp_r + 1u) + ((sp_r == 1u) ? red_k : 0.0f);
      if (nxt_k < cur_k) eff = cur_k;
    }
    const float max_eff = simd_max(eff);
    if (max_eff <= float(min_k)) break;
    const uint winner = simd_min((tid < B && eff == max_eff) ? tid : 32u);
    if (winner >= B) break;
    if (tid == winner) sp_r += 1u;
    total_sp += 1u;
  }

  const uint base_r = simd_prefix_exclusive_sum(sp_r);
  const uint final_total = simd_sum(sp_r);
  const uint is_red = (tid < B && sp_r > 1u) ? 1u : 0u;
  const uint red_pos = simd_prefix_exclusive_sum(is_red);
  const uint n_red = simd_sum(is_red);

  plan->lane_split_count[tid] = sp_r;
  plan->lane_split_base[tid] = base_r;
  if (is_red != 0u) plan->reduce_lane_idx[red_pos] = tid;
  for (uint k = 0u; k < sp_r; ++k) plan->task_lane_split[base_r + k] = ushort((tid << 8u) | k);
  if (tid == 0u) {
    plan->split_indirect[0] = final_total;
    plan->split_indirect[1] = (final_total > 0u) ? head_tgs : 0u;
    plan->split_indirect[2] = (final_total > 0u) ? 1u : 0u;
    plan->split_indirect[3] = 0u;
    plan->reduce_indirect[0] = n_red;
    plan->reduce_indirect[1] = (n_red > 0u) ? cost.n_q : 0u;
    plan->reduce_indirect[2] = (n_red > 0u) ? 1u : 0u;
    plan->reduce_indirect[3] = 0u;
    plan->num_lanes = B; plan->total_splits = final_total;
    plan->num_reduce_lanes = n_red; plan->has_attn_gate = cost.has_attn_gate;
    plan->n_q = cost.n_q; plan->n_kv = cost.n_kv;
    plan->head_dim = cost.head_dim; plan->attn_scale = cost.attn_scale;
  }
}

// Indirect Split-K reducer: runs ONLY for multi-split lanes + optional fused attn_gate epilogue.
// Grid: plan->reduce_indirect = {num_reduce_lanes, n_q, 1}, TG: {128, 1, 1}.
kernel void oxil_attn_reduce_indirect(
    const device float* partial_out [[buffer(0)]],
    const device float* partial_m [[buffer(1)]],
    const device float* partial_l [[buffer(2)]],
    device OxilBfT* direct_out [[buffer(3)]],
    const device OxilAttnLaneDesc* lanes [[buffer(4)]],
    const device OxilAttnSplitsPlan* plan [[buffer(5)]],
    const device OxilBfT* attn_gate [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r_idx = tgp.x, qh = tgp.y;
  if (r_idx >= plan->num_reduce_lanes || qh >= plan->n_q) return;
  const uint lane_id = plan->reduce_lane_idx[r_idx];
  const uint s_base = plan->lane_split_base[lane_id];
  const uint n_sp = plan->lane_split_count[lane_id];
  const uint D = plan->head_dim, n_blks = D >> 5u, n_q = plan->n_q;

  float sm = -1e30f;
  for (uint k = sg; k < n_sp; k += 4u) {
    const size_t idx = size_t(s_base + k) * size_t(n_q) + size_t(qh);
    if (partial_l[idx] > 0.0f) sm = metal::max(sm, partial_m[idx]);
  }
  float sl = 0.0f, acc[8];
  for (uint b = 0u; b < n_blks; ++b) acc[b] = 0.0f;
  if (sm > -1e29f) {
    for (uint k = sg; k < n_sp; k += 4u) {
      const size_t idx = size_t(s_base + k) * size_t(n_q) + size_t(qh);
      const float ls = partial_l[idx];
      if (ls <= 0.0f) continue;
      const float dm = partial_m[idx] - sm;
      const float w = (dm < -88.0f) ? 0.0f : metal::precise::exp(dm);
      sl += ls * w;
      const device float* po = partial_out + idx * size_t(D);
      for (uint b = 0u; b < n_blks; ++b) acc[b] = fma(po[b * 32u + lane], w, acc[b]);
    }
  }
  threadgroup float tg_m[4], tg_l[4], tg_o[4 * 256];
  if (lane == 0u) { tg_m[sg] = sm; tg_l[sg] = sl; }
  for (uint b = 0u; b < n_blks; ++b) tg_o[sg * 256u + b * 32u + lane] = acc[b];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float gm = metal::max(metal::max(tg_m[0], tg_m[1]), metal::max(tg_m[2], tg_m[3]));
    float gl = 0.0f, w[4];
    for (uint i = 0u; i < 4u; ++i) {
      const float dm = tg_m[i] - gm;
      w[i] = (tg_l[i] > 0.0f && gm > -1e29f && dm >= -88.0f) ? metal::precise::exp(dm) : 0.0f;
      gl += tg_l[i] * w[i];
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    const size_t out_off = (size_t(lanes[lane_id].q_row) * size_t(n_q) + size_t(qh)) * size_t(D);
    device OxilBfT* dst = direct_out + out_off;
    for (uint b = 0u; b < n_blks; ++b) {
      const uint d = b * 32u + lane;
      const float sv = w[0] * tg_o[0u * 256u + d] + w[1] * tg_o[1u * 256u + d]
                     + w[2] * tg_o[2u * 256u + d] + w[3] * tg_o[3u * 256u + d];
      dst[d] = oxil_attn_out_st(sv * inv_l, attn_gate, out_off + size_t(d), plan->has_attn_gate);
    }
  }
}
)";
}

}  // namespace oxil::metal
