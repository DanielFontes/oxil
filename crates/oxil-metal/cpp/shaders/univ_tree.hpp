#pragma once

namespace oxil::metal {
inline constexpr const char* kUnivTreeSource = R"(
#include <metal_stdlib>
using namespace metal;

// One SIMD group: lanes 0..15 score the current parent's selector candidates.
// Each pair of lanes retains the two still reachable children of one node.
kernel void univ_tree_build(
    device const uint* ids [[buffer(0)]], device const float* unary [[buffer(1)]],
    device const float* pairs [[buffer(2)]], device uint* output [[buffer(3)]],
    constant uint4& p [[buffer(4)]], uint lane [[thread_index_in_simdgroup]]) {
  const uint width = p.x, min_chain = p.y;
  device ulong* paths = reinterpret_cast<device ulong*>(output + 48);
  if (!lane) {
    output[0] = p.z;
    output[16] = 0u;
    output[32] = 1u;
    paths[0] = 0ul;
    output[80] = output[81] = 0u;
  }
  float pending = -1e30f, log_mass = 0.0f;
  uint child = 0u, child_depth = 0u;
  uint depth = 0u, prev = 0u;
  for (uint node = 0; node + 1u < width; ++node) {
    const uint base = depth * 16u;
    const uint c = lane & 15u;
    const float raw = unary[base + c] + pairs[(base + prev) * 16u + c];
    if (simd_any(ids[base + c] >= p.w || (as_type<uint>(raw) & 0x7f800000u) == 0x7f800000u)) {
      if (!lane) output[0] = 0xffffffffu;
      return;
    }
    const float score = lane < 16u ? clamp(raw, -1e20f, 1e20f) : -1e30f;
    const float best = simd_max(score);
    const uint a = simd_min(score == best ? lane : 32u);
    const float other = ids[base + c] == ids[base + a] ? -1e30f : score;
    const float second = simd_max(other);
    const uint b = simd_min(other == second ? lane : 32u);
    const float norm = log(simd_sum(exp(score - best)));
    if (lane / 2u == node) {
      child = (lane & 1u) ? b : a;
      child_depth = depth + 1u;
      pending = log_mass + (((lane & 1u) ? second : best) - best) - norm;
    }
    // Reserve a primary chain, then expand the highest joint log probability.
    const float peak = simd_max(pending);
    const uint ranked = simd_min(pending == peak ? lane : 32u);
    const uint winner = node < min_chain ? node * 2u : ranked;
    depth = simd_shuffle(child_depth, winner);
    prev = simd_shuffle(child, winner);
    log_mass = simd_shuffle(pending, winner);
    if (lane == winner) pending = -1e30f;
    if (!lane) {
      const uint row = node + 1u, parent = winner / 2u;
      output[row] = ids[(depth - 1u) * 16u + prev];
      output[16u + row] = parent;
      output[32u + row] = output[32u + parent] | (1u << row);
      paths[row] = paths[parent] | (ulong(row) << (4u * depth));
      output[80u + row / 8u] |= depth << (4u * (row & 7u));
    }
  }
}

// Each thread owns one word column for all rows. Parent-before-child storage
// guarantees increasing source rows >= destinations, even across ring wrap.
kernel void univ_tree_compact(device uint* k [[buffer(0)]], device uint* v [[buffer(1)]],
    constant uint4& p [[buffer(2)]], constant ulong& path [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.x) return;
  const size_t col = size_t(gid.y) * p.y * p.x + gid.x;
  for (uint depth = 1u; depth < p.w; ++depth) {
    const uint row = uint(path >> (4u * depth)) & 15u;
    if (row == depth) continue;
    const size_t src = col + size_t((p.z + row) % p.y) * p.x;
    const size_t dst = col + size_t((p.z + depth) % p.y) * p.x;
    k[dst] = k[src];
    v[dst] = v[src];
  }
}

kernel void univ_tree_taps(device uint* taps [[buffer(0)]], constant uint2& p [[buffer(1)]],
    constant ulong& path [[buffer(2)]], uint col [[thread_position_in_grid]]) {
  if (col >= p.x) return;
  for (uint depth = 1u; depth < p.y; ++depth) {
    const uint row = uint(path >> (4u * depth)) & 15u;
    if (row != depth) taps[depth * p.x + col] = taps[row * p.x + col];
  }
}
)";
}  // namespace oxil::metal
