#pragma once

#include "mistral5_affine_linear.hpp"
#include "mistral5_moe_affine.hpp"

#include <string>

namespace oxil::metal {

// Any-layout affine trunk kernels for what `encode_qgemm_auto` does not cover: FP32 output
// (router gate, lm_head), full-vocab argmax, and GPUs without Metal 3.2 bfloat. Binding layout
// matches the Q8/Q4 kernels, with the matrix `meta` code carried in `scale_is_f32`.
inline std::string build_mistral5_affine_generic_source() {
  std::string src = build_mistral5_affine_linear_source();
  src += kMistral5AffineUnpackSource;
  src += R"(
// Grid {ceil(N / 4), T, 1}, TG 128 (4 SGs x 1 row).
kernel void oxil_m5_aff_gen_gemm(
    const device ushort* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
    device uint8_t* y_raw [[buffer(4)]], constant M5LinearParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tgp.x * 4u + sg;
  const uint t = tgp.y;
  if (r >= p.N || t >= p.T) return;
  const M5AffMat m = m5_aff_mat(w, scales, biases, p.scale_is_f32, p.K);
  const float v = m5_aff_dot_row(m, r, x + size_t(t) * size_t(p.K), p.K, lane);
  if (lane == 0u) m5_aff_store(y_raw, t, r, v, p);
}

// In-place fused `clamped_relu2` over `T * N` BF16 values written by the shared QGEMM.
kernel void oxil_m5_aff_relu2(
    device ushort* y [[buffer(0)]], constant M5LinearParams& p [[buffer(1)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= p.T * p.N) return;
  y[i] = m5_bf16_st(m5_clamped_relu2(m5_bf16_ld(y[i]), p.clamp_scale, p.inv_clamp_scale));
}

// Grid {n_blocks, 1, 1}, TG 128: per-block top-1 for up to 4 tokens (stage 1 of argmax).
kernel void oxil_m5_aff_gen_lm_head_argmax(
    const device ushort* x [[buffer(0)]], const device uchar* w [[buffer(1)]],
    const device uchar* scales [[buffer(2)]], const device uchar* biases [[buffer(3)]],
    device float* block_vals [[buffer(4)]], device uint* block_idxs [[buffer(5)]],
    constant M5LmHeadArgmaxParams& p [[buffer(6)]],
    constant uint& meta [[buffer(7)]],
    uint tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sv[4][4];
  threadgroup uint si[4][4];
  const uint rows_per_tg = (p.V + p.n_blocks - 1u) / p.n_blocks;
  const uint r_begin = tgp * rows_per_tg;
  const uint r_end = metal::min(p.V, r_begin + rows_per_tg);
  const M5AffMat m = m5_aff_mat(w, scales, biases, meta, p.K);
  float bv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
  uint bi[4] = {0u, 0u, 0u, 0u};
  for (uint r = r_begin + sg; r < r_end; r += 4u) {
    for (uint t = 0u; t < p.T; ++t) {
      const float v = m5_aff_dot_row(m, r, x + size_t(t) * size_t(p.K), p.K, lane);
      if (v > bv[t]) { bv[t] = v; bi[t] = r; }
    }
  }
  if (lane == 0u) {
    for (uint t = 0u; t < p.T; ++t) { sv[t][sg] = bv[t]; si[t][sg] = bi[t]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < p.T) {
    float fv = sv[lane][0]; uint fi = si[lane][0];
    for (uint k = 1u; k < 4u; ++k) {
      if (sv[lane][k] > fv || (sv[lane][k] == fv && si[lane][k] < fi)) {
        fv = sv[lane][k]; fi = si[lane][k];
      }
    }
    block_vals[size_t(lane) * size_t(p.n_blocks) + size_t(tgp)] = fv;
    block_idxs[size_t(lane) * size_t(p.n_blocks) + size_t(tgp)] = fi;
  }
}
)";
  return src;
}

}  // namespace oxil::metal
