#pragma once

#include "kernels_qmv.hpp"

#include <string>

namespace oxil::bridge {

// Shared Metal helpers for fused MoE decode/verify (router softmax/top-K, SwiGLU, row combine).
inline const std::string kMoeHeader = kQmvHeader + R"(
template <typename U>
inline U oxil_mlx_sigmoid(U x) {
  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}

template <typename T, int RPS>
METAL_FUNC void oxil_swiglu_store(thread const float* result, device T* yp, uint lane) {
  if (lane == 0) {
    for (int r = 0; r < RPS; ++r) {
      T g = static_cast<T>(result[r]);
      T u = static_cast<T>(result[r + RPS]);
      yp[r] = (g * oxil_mlx_sigmoid<T>(g)) * u;
    }
  }
}

template <typename T, int NE>
METAL_FUNC void oxil_router_softmax_row(const device T* logits, uint lane, thread float* vals) {
  constexpr int S = NE / 128;
  float ld[S][4];
  for (int s = 0; s < S; ++s) {
    for (int i = 0; i < 4; ++i) ld[s][i] = float(logits[(s * 32 + int(lane)) * 4 + i]);
  }
  float lane_max = -metal::numeric_limits<float>::infinity();
  for (int s = 0; s < S; ++s) {
    float m = -metal::numeric_limits<float>::max();
    for (int i = 0; i < 4; ++i) m = (m < ld[s][i]) ? ld[s][i] : m;
    m = simd_max(m);
    lane_max = (int(lane) == s) ? m : lane_max;
  }
  const float maxval = simd_max(lane_max);
  float lane_sum = 0.0f;
  for (int s = 0; s < S; ++s) {
    float n = 0.0f;
    for (int i = 0; i < 4; ++i) {
      const float e = metal::fast::exp(ld[s][i] - maxval);
      ld[s][i] = e;
      n += e;
    }
    n = simd_sum(n);
    lane_sum = (int(lane) == s) ? n : lane_sum;
  }
  const float inv = 1.0f / simd_sum(lane_sum);
  for (int s = 0; s < S; ++s) {
    for (int i = 0; i < 4; ++i) vals[s * 4 + i] = float(static_cast<T>(ld[s][i] * inv));
  }
}

template <typename T, int NE>
METAL_FUNC void oxil_router_select_one(
    thread const float* vals, thread bool* taken, uint lane, thread float& p, thread uint& idx) {
  constexpr uint PER = uint(NE) / 32;
  float best = -INFINITY;
  uint best_i = uint(NE), best_k = 0;
  for (uint k = 0; k < PER; ++k) {
    if (!taken[k] && vals[k] >= best) {
      best = vals[k];
      best_i = ((k / 4) * 32 + lane) * 4 + (k % 4);
      best_k = k;
    }
  }
  float gbest = simd_max(best);
  uint gbest_i = simd_max((best == gbest) ? best_i : 0u);
  if (best == gbest && best_i == gbest_i && best_i < uint(NE)) taken[best_k] = true;
  p = (gbest_i < uint(NE)) ? gbest : 0.0f;
  idx = (gbest_i < uint(NE)) ? gbest_i : 0u;
}

template <typename T, int NE, int TOPK>
METAL_FUNC void oxil_router_topk_write(
    const device T* logits, uint lane, device uint32_t* indices, device T* scores,
    threadgroup uint* tg_idx) {
  constexpr uint PER = uint(NE) / 32;
  float vals[PER];
  oxil_router_softmax_row<T, NE>(logits, lane, vals);
  bool taken[PER];
  for (uint k = 0; k < PER; ++k) taken[k] = false;
  float sel_p[TOPK], total = 0.0f;
  uint sel_i[TOPK];
  for (int j = 0; j < TOPK; ++j) {
    oxil_router_select_one<T, NE>(vals, taken, lane, sel_p[j], sel_i[j]);
    total += sel_p[j];
  }
  if (lane == 0) {
    const float inv_tot = (total > 0.0f) ? (1.0f / total) : 0.0f;
    for (int j = 0; j < TOPK; ++j) {
      indices[j] = sel_i[j];
      scores[j] = static_cast<T>(sel_p[j] * inv_tot);
      tg_idx[j] = sel_i[j];
    }
  }
}

template <typename T, int NE, int TOPK>
METAL_FUNC void oxil_router_topk_tg(
    const device T* logits, uint lane, threadgroup uint32_t* tg_idx,
    device T* scores_out, bool write_scores) {
  constexpr uint PER = uint(NE) / 32;
  float vals[PER];
  oxil_router_softmax_row<T, NE>(logits, lane, vals);
  bool taken[PER];
  for (uint k = 0; k < PER; ++k) taken[k] = false;
  float sel_p[TOPK], total = 0.0f;
  uint sel_i[TOPK];
  for (int j = 0; j < TOPK; ++j) {
    oxil_router_select_one<T, NE>(vals, taken, lane, sel_p[j], sel_i[j]);
    total += sel_p[j];
  }
  if (lane == 0) {
    const float inv_tot = (total > 0.0f) ? (1.0f / total) : 0.0f;
    for (int j = 0; j < TOPK; ++j) {
      tg_idx[j] = sel_i[j];
      if (write_scores) scores_out[j] = static_cast<T>(sel_p[j] * inv_tot);
    }
  }
}

template <typename T, int TOPK, int RPS, int SH_SPLIT>
METAL_FUNC void oxil_moe_combine_row(
    const threadgroup float* part, const device T* sc_tok, T sh_gate_raw,
    device T* out_tok, int out_row, uint lane) {
  const int h = out_row + int(lane);
  float acc = 0.0f;
  for (int j = 0; j < TOPK; ++j) {
    acc += float(T(float(T(part[j * RPS + int(lane)])) * float(sc_tok[j])));
  }
  float sh_sum = part[TOPK * RPS + int(lane)];
  if constexpr (SH_SPLIT == 2) sh_sum += part[(TOPK + 1) * RPS + int(lane)];
  const float g = float(sh_gate_raw);
  const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
  const T sy = T(metal::precise::divide(1.0f, float(e)));
  const T gate = (g < 0.0f) ? sy : T(1.0f - float(sy));
  const T sh = T(float(gate) * float(T(sh_sum)));
  out_tok[h] = T(float(T(acc)) + float(sh));
}
)";

}  // namespace oxil::bridge
