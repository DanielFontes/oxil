#pragma once

#include "qwen4_fitq_common.hpp"

#include <string>

namespace oxil::metal {

// Clean-room direct Metal FITQ input rotation (`ROT_IN` in {1,16,32,64,128,256,512,1024,2048,4096}).
inline std::string build_qwen4_fitq_rot_source(
    bool use_bf16_hw, bool x_is_f16, int rot_in, bool has_isign) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, x_is_f16);
  src += build_qwen4_fitq_common_header();
  src += "#define FITQ_ROT_IN " + std::to_string(rot_in) + "\n";
  src += "#define FITQ_HAS_ISIGN " + std::string(has_isign ? "1" : "0") + "\n";
  src += R"(
struct Q4FitqRotParams {
  uint M;
  uint K;
  uint top_k_div;
  uint pad;
};

// Rotates `x [M, K] OxilActT` -> `x_rot [M, K] half` (1 TG of 256 threads per row).
// Grid: {1, M, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_fitq_rotate_in(
    const device OxilActT* x [[buffer(0)]],
    const device uint32_t* isign [[buffer(1)]],
    device half* x_rot [[buffer(2)]],
    constant Q4FitqRotParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint m = tgp.y;
  if (m >= p.M) return;
  const uint K = p.K;
  const device OxilActT* x_row = x + size_t(m) * size_t(K);
  device half* out_row = x_rot + size_t(m) * size_t(K);

  constexpr int G = (FITQ_ROT_IN > 128) ? (FITQ_ROT_IN / 128) : 1;
  threadgroup float smem[G * 129];

  if constexpr (FITQ_ROT_IN == 1) {
    for (uint c = tid; c < K; c += 256u) out_row[c] = half(act_ld(x_row[c]));
  } else if constexpr (FITQ_ROT_IN <= 128) {
    for (uint chunk = sg * 128u; chunk < K; chunk += 1024u) {
      const uint c_base = chunk + lane * 4u;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (c_base < K) {
        v0 = act_ld(x_row[c_base]);
        v1 = act_ld(x_row[c_base + 1u]);
        v2 = act_ld(x_row[c_base + 2u]);
        v3 = act_ld(x_row[c_base + 3u]);
        if constexpr (FITQ_HAS_ISIGN != 0) fitq_apply_sign4(isign, size_t(c_base), v0, v1, v2, v3);
      }
      fitq_fwht_simd_v4<FITQ_ROT_IN, true>(v0, v1, v2, v3, lane);
      if (c_base < K) {
        out_row[c_base] = half(v0);
        out_row[c_base + 1u] = half(v1);
        out_row[c_base + 2u] = half(v2);
        out_row[c_base + 3u] = half(v3);
      }
    }
  } else {
    constexpr float INV_SQRT = (FITQ_ROT_IN == 256) ? 0.0625f :
                               ((FITQ_ROT_IN == 512) ? 0.04419417382415922f :
                               ((FITQ_ROT_IN == 1024) ? 0.03125f :
                               ((FITQ_ROT_IN == 2048) ? 0.02209708691207961f : 0.015625f)));
    constexpr uint SUBS_PER_SG = 32u / uint(G);
    const uint n_blocks = K / uint(FITQ_ROT_IN);
    for (uint blk = 0u; blk < n_blocks; ++blk) {
      const uint blk_off = blk * uint(FITQ_ROT_IN);
      for (uint g_idx = sg; g_idx < uint(G); g_idx += 8u) {
        const uint col_base = blk_off + g_idx * 128u + lane * 4u;
        float v0 = act_ld(x_row[col_base]);
        float v1 = act_ld(x_row[col_base + 1u]);
        float v2 = act_ld(x_row[col_base + 2u]);
        float v3 = act_ld(x_row[col_base + 3u]);
        if constexpr (FITQ_HAS_ISIGN != 0) fitq_apply_sign4(isign, size_t(col_base), v0, v1, v2, v3);
        fitq_fwht_simd_v4<128, false>(v0, v1, v2, v3, lane);
        const uint s_off = g_idx * 129u + lane * 4u;
        smem[s_off] = v0; smem[s_off + 1u] = v1; smem[s_off + 2u] = v2; smem[s_off + 3u] = v3;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint sub_in_sg = lane / uint(G);
      const uint k_idx = lane & (uint(G) - 1u);
      for (uint sub_base = sg * SUBS_PER_SG; sub_base < 128u; sub_base += 8u * SUBS_PER_SG) {
        const uint sub = sub_base + sub_in_sg;
        smem[k_idx * 129u + sub] = fitq_fwht_simd_g(smem[k_idx * 129u + sub], uint(G), lane) * INV_SQRT;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid * 4u; i < uint(FITQ_ROT_IN); i += 1024u) {
        const uint s_off = (i >> 7u) * 129u + (i & 127u);
        reinterpret_cast<device half4*>(out_row + blk_off + i)[0] =
            half4(half(smem[s_off]), half(smem[s_off + 1u]), half(smem[s_off + 2u]), half(smem[s_off + 3u]));
      }
      if (blk + 1u < n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Per-expert input rotation for routed MoE (`[P, K] half` using `isign[pair_experts[p]]`).
// Grid: {1, P, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_fitq_rotate_pairs(
    const device OxilActT* src [[buffer(0)]],
    const device uint32_t* pair_experts [[buffer(1)]],
    const device uint32_t* isign [[buffer(2)]],
    device half* x_rot [[buffer(3)]],
    constant Q4FitqRotParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pid = tgp.y;
  if (pid >= p.M) return;
  const uint K = p.K;
  const uint src_row = (p.top_k_div > 0u) ? (pid / p.top_k_div) : pid;
  const uint expert = pair_experts[pid];
  const device uint32_t* sig_exp = isign + size_t(expert) * size_t((K + 31u) >> 5u);
  const device OxilActT* x_row = src + size_t(src_row) * size_t(K);
  device half* out_row = x_rot + size_t(pid) * size_t(K);

  constexpr int G = (FITQ_ROT_IN > 128) ? (FITQ_ROT_IN / 128) : 1;
  threadgroup float smem[G * 129];

  if constexpr (FITQ_ROT_IN == 1) {
    for (uint c = tid; c < K; c += 256u) out_row[c] = half(act_ld(x_row[c]));
  } else if constexpr (FITQ_ROT_IN <= 128) {
    for (uint chunk = sg * 128u; chunk < K; chunk += 1024u) {
      const uint c_base = chunk + lane * 4u;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (c_base < K) {
        v0 = act_ld(x_row[c_base]);
        v1 = act_ld(x_row[c_base + 1u]);
        v2 = act_ld(x_row[c_base + 2u]);
        v3 = act_ld(x_row[c_base + 3u]);
        if constexpr (FITQ_HAS_ISIGN != 0) fitq_apply_sign4(sig_exp, size_t(c_base), v0, v1, v2, v3);
      }
      fitq_fwht_simd_v4<FITQ_ROT_IN, true>(v0, v1, v2, v3, lane);
      if (c_base < K) {
        out_row[c_base] = half(v0);
        out_row[c_base + 1u] = half(v1);
        out_row[c_base + 2u] = half(v2);
        out_row[c_base + 3u] = half(v3);
      }
    }
  } else {
    constexpr float INV_SQRT = (FITQ_ROT_IN == 256) ? 0.0625f :
                               ((FITQ_ROT_IN == 512) ? 0.04419417382415922f :
                               ((FITQ_ROT_IN == 1024) ? 0.03125f :
                               ((FITQ_ROT_IN == 2048) ? 0.02209708691207961f : 0.015625f)));
    constexpr uint SUBS_PER_SG = 32u / uint(G);
    const uint n_blocks = K / uint(FITQ_ROT_IN);
    for (uint blk = 0u; blk < n_blocks; ++blk) {
      const uint blk_off = blk * uint(FITQ_ROT_IN);
      for (uint g_idx = sg; g_idx < uint(G); g_idx += 8u) {
        const uint col_base = blk_off + g_idx * 128u + lane * 4u;
        float v0 = act_ld(x_row[col_base]);
        float v1 = act_ld(x_row[col_base + 1u]);
        float v2 = act_ld(x_row[col_base + 2u]);
        float v3 = act_ld(x_row[col_base + 3u]);
        if constexpr (FITQ_HAS_ISIGN != 0) fitq_apply_sign4(sig_exp, size_t(col_base), v0, v1, v2, v3);
        fitq_fwht_simd_v4<128, false>(v0, v1, v2, v3, lane);
        const uint s_off = g_idx * 129u + lane * 4u;
        smem[s_off] = v0; smem[s_off + 1u] = v1; smem[s_off + 2u] = v2; smem[s_off + 3u] = v3;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint sub_in_sg = lane / uint(G);
      const uint k_idx = lane & (uint(G) - 1u);
      for (uint sub_base = sg * SUBS_PER_SG; sub_base < 128u; sub_base += 8u * SUBS_PER_SG) {
        const uint sub = sub_base + sub_in_sg;
        smem[k_idx * 129u + sub] = fitq_fwht_simd_g(smem[k_idx * 129u + sub], uint(G), lane) * INV_SQRT;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid * 4u; i < uint(FITQ_ROT_IN); i += 1024u) {
        const uint s_off = (i >> 7u) * 129u + (i & 127u);
        reinterpret_cast<device half4*>(out_row + blk_off + i)[0] =
            half4(half(smem[s_off]), half(smem[s_off + 1u]), half(smem[s_off + 2u]), half(smem[s_off + 3u]));
      }
      if (blk + 1u < n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
)";
  return src;
}

// Clean-room direct Metal FITQ Trellis QMV (`CODE` in 0..=6, `L_TILE` in 1..=4, `DIRECT_OUT` in 0..1).
// Supports optional narrow-vocab subsetting (`prefix_rows > 0`: rows >= prefix_rows map to `tail_start + ...`).
inline std::string build_qwen4_fitq_qmv_source(
    bool use_bf16_hw, bool out_is_f16, int code, int l_tile, bool direct_out) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, out_is_f16);
  src += build_qwen4_fitq_common_header();
  src += "#define FITQ_CODE " + std::to_string(code) + "\n";
  src += "#define FITQ_LTILE " + std::to_string(l_tile) + "\n";
  src += "#define FITQ_DIRECT " + std::string(direct_out ? "1" : "0") + "\n";
  src += R"(
struct Q4FitqQmvParams {
  uint N;
  uint K;
  uint S;
  uint M;
  uint prefix_rows;
  uint tail_start;
  int rot_out;
  uint pad;
};

// Grid: {1, N / 16, S * ceil(M / L_TILE)}, TG: {128, 1, 1} (4 SGs = 16 rows).
kernel void oxil_q4_fitq_trellis_qmv(
    const device half* x_rot [[buffer(0)]],
    const device uint32_t* words [[buffer(1)]],
    const device float* rscale [[buffer(2)]],
    device uint8_t* out_raw [[buffer(3)]],
    constant Q4FitqQmvParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tr = tgp.y;
  const uint z_id = tgp.z;
  const uint split_id = z_id % p.S;
  const uint l_base = (z_id / p.S) * uint(FITQ_LTILE);
  if (tr >= (p.N >> 4u) || split_id >= p.S || l_base >= p.M) return;

  const uint out_row0 = tr << 4u;
  const uint src_row0 = (p.prefix_rows > 0u && out_row0 >= p.prefix_rows)
      ? (p.tail_start + (out_row0 - p.prefix_rows)) : out_row0;
  const uint src_tr = src_row0 >> 4u;

  constexpr uint W = uint(fitq_tile_words<FITQ_CODE>());
  constexpr float CENTRE = fitq_centre_f32<FITQ_CODE>();
  const uint k_tiles = p.K >> 4u;
  const uint n_col_groups = (k_tiles + 31u) >> 5u;
  const uint grp_start = (split_id * n_col_groups) / p.S;
  const uint grp_end = ((split_id + 1u) * n_col_groups) / p.S;

  const device half4* x_h4 = reinterpret_cast<const device half4*>(x_rot);
  const size_t x_stride_v4 = size_t(p.K >> 2u);
  const size_t tr_word_base = size_t(src_tr) * size_t(k_tiles) * size_t(W);

  float acc[4][FITQ_LTILE];
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
#pragma unroll
    for (uint l = 0u; l < uint(FITQ_LTILE); ++l) acc[r][l] = 0.0f;
  }

  for (uint cg = grp_start; cg < grp_end; ++cg) {
    const uint tile_off = cg << 5u;
    const uint gw = min(32u, k_tiles - tile_off);
    if (lane < gw) {
      const device uint4* grp_u4 =
          reinterpret_cast<const device uint4*>(words + tr_word_base + size_t(tile_off) * size_t(W));
      FitqGroupWords fw;
      fitq_load_group_words<FITQ_CODE>(grp_u4, gw, lane, sg, fw);
      const size_t x_tile_v4 = size_t(tile_off + lane) * 4u;
#pragma unroll
      for (uint cq = 0u; cq < 4u; ++cq) {
        const size_t col_v4 = x_tile_v4 + size_t(cq);
        const float4 w0 = float4(as_type<uchar4>(fitq_step_d<FITQ_CODE>(fw, cq))) - float4(CENTRE);
        const float4 w1 = float4(as_type<uchar4>(fitq_step_d<FITQ_CODE>(fw, 4u + cq))) - float4(CENTRE);
        const float4 w2 = float4(as_type<uchar4>(fitq_step_d<FITQ_CODE>(fw, 8u + cq))) - float4(CENTRE);
        const float4 w3 = float4(as_type<uchar4>(fitq_step_d<FITQ_CODE>(fw, 12u + cq))) - float4(CENTRE);
#pragma unroll
        for (uint l = 0u; l < uint(FITQ_LTILE); ++l) {
          const uint tok = l_base + l;
          if (tok < p.M) {
            const float4 xv = float4(x_h4[size_t(tok) * x_stride_v4 + col_v4]);
            acc[0][l] += dot(w0, xv);
            acc[1][l] += dot(w1, xv);
            acc[2][l] += dot(w2, xv);
            acc[3][l] += dot(w3, xv);
          }
        }
      }
    }
  }

#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint out_row = out_row0 + (sg << 2u) + r;
    const uint src_row = src_row0 + (sg << 2u) + r;
    const float sc = (FITQ_DIRECT != 0) ? rscale[src_row] : 1.0f;
#pragma unroll
    for (uint l = 0u; l < uint(FITQ_LTILE); ++l) {
      const uint tok = l_base + l;
      if (tok < p.M) {
        const float sum_v = simd_sum(acc[r][l]);
        if (lane == 0u) {
          if constexpr (FITQ_DIRECT != 0) {
            reinterpret_cast<device OxilActT*>(out_raw)[size_t(tok) * size_t(p.N) + size_t(out_row)] =
                act_st(sum_v * sc);
          } else {
            reinterpret_cast<device float*>(out_raw)[(size_t(tok) * size_t(p.S) + size_t(split_id)) * size_t(p.N) + size_t(out_row)] = sum_v;
          }
        }
      }
    }
  }
}
)";
  return src;
}

// Clean-room direct Metal FITQ epilogue (`split-K + rscale + FWHT + osign`), `Plain8` QMV,
// and `Int8Row` / `PackedRow` embedding lookup kernels (supports `HC = 1` or `HC = 4`).
inline std::string build_qwen4_fitq_aux_source(bool use_bf16_hw, bool out_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, out_is_f16);
  src += build_qwen4_fitq_common_header();
  src += R"(
struct Q4FitqQmvParams {
  uint N;
  uint K;
  uint S;
  uint M;
  uint prefix_rows;
  uint tail_start;
  int rot_out;
  uint has_osign;
};

// Deterministic split-K reduction + rscale + register-only FWHT + osign.
// Grid: {1, ceil(N / 128), M}, TG: {32, 1, 1}.
kernel void oxil_q4_fitq_epilogue_fwht(
    const device float* partial [[buffer(0)]],
    const device float* rscale [[buffer(1)]],
    const device uint32_t* osign [[buffer(2)]],
    device OxilActT* out [[buffer(3)]],
    constant Q4FitqQmvParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tgp.y;
  const uint m = tgp.z;
  if (m >= p.M) return;
  const uint col_base = blk * 128u + lane * 4u;
  const uint src_base = (p.prefix_rows > 0u && col_base >= p.prefix_rows)
      ? (p.tail_start + (col_base - p.prefix_rows)) : col_base;
  const size_t tok_off = size_t(m) * size_t(p.S) * size_t(p.N);

  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  if (col_base + 3u < p.N) {
    for (uint s = 0u; s < p.S; ++s) {
      const device float* pp = partial + tok_off + size_t(s) * size_t(p.N) + size_t(col_base);
      v0 += pp[0]; v1 += pp[1]; v2 += pp[2]; v3 += pp[3];
    }
    v0 *= rscale[src_base]; v1 *= rscale[src_base + 1u];
    v2 *= rscale[src_base + 2u]; v3 *= rscale[src_base + 3u];
  } else {
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = col_base + j;
      if (col < p.N) {
        const uint scol = (p.prefix_rows > 0u && col >= p.prefix_rows)
            ? (p.tail_start + (col - p.prefix_rows)) : col;
        float acc = 0.0f;
        for (uint s = 0u; s < p.S; ++s) acc += partial[tok_off + size_t(s) * size_t(p.N) + size_t(col)];
        acc *= rscale[scol];
        if (j == 0u) v0 = acc; else if (j == 1u) v1 = acc; else if (j == 2u) v2 = acc; else v3 = acc;
      }
    }
  }
  fitq_fwht_simd_v4_dyn(p.rot_out, v0, v1, v2, v3, lane);
  if (p.has_osign != 0u && p.rot_out > 1 && col_base < p.N) {
    fitq_apply_sign4(osign, size_t(src_base), v0, v1, v2, v3);
  }
  device OxilActT* dst = out + size_t(m) * size_t(p.N);
  if (col_base + 3u < p.N) {
    dst[col_base] = act_st(v0); dst[col_base + 1u] = act_st(v1);
    dst[col_base + 2u] = act_st(v2); dst[col_base + 3u] = act_st(v3);
  } else {
    if (col_base < p.N) dst[col_base] = act_st(v0);
    if (col_base + 1u < p.N) dst[col_base + 1u] = act_st(v1);
    if (col_base + 2u < p.N) dst[col_base + 2u] = act_st(v2);
  }
}

// Single-pass Weight-Outer FITQ `plain8` QMV (handles M = 1..=16 via L_TILE=4 chunks in grid.z).
// `p.has_osign` here carries `direct_out` (1 -> write `OxilActT*`, 0 -> write `float*` for FWHT).
// Grid: {1, ceil(N / 4), ceil(M / 4)}, TG: {128, 1, 1} (4 SGs = 4 rows).
kernel void oxil_q4_fitq_plain8_qmv(
    const device half* x_rot [[buffer(0)]],
    const device uint8_t* q [[buffer(1)]],
    const device float* rscale [[buffer(2)]],
    device uint8_t* out_raw [[buffer(3)]],
    constant Q4FitqQmvParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y * 4u + sg;
  const uint l_base = tgp.z * 4u;
  if (row >= p.N || l_base >= p.M) return;
  const uint src_row = (p.prefix_rows > 0u && row >= p.prefix_rows)
      ? (p.tail_start + (row - p.prefix_rows)) : row;
  const device uint8_t* q_row = q + size_t(src_row) * size_t(p.K);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  const uint n_valid = min(4u, p.M - l_base);
  if ((p.K & 3u) == 0u) {
    const uint n_v4 = p.K >> 2u;
    const size_t x_s4 = size_t(n_v4);
    const device uint32_t* q4 = reinterpret_cast<const device uint32_t*>(q_row);
    const device half4* x4 = reinterpret_cast<const device half4*>(x_rot) + size_t(l_base) * x_s4;
    for (uint c4 = lane; c4 < n_v4; c4 += 32u) {
      const float4 wf = float4(as_type<uchar4>(q4[c4])) - float4(128.0f);
      a0 += dot(wf, float4(x4[c4]));
      if (n_valid > 1u) a1 += dot(wf, float4(x4[x_s4 + c4]));
      if (n_valid > 2u) a2 += dot(wf, float4(x4[2u * x_s4 + c4]));
      if (n_valid > 3u) a3 += dot(wf, float4(x4[3u * x_s4 + c4]));
    }
  } else {
    for (uint c = lane; c < p.K; c += 32u) {
      const float wf = float(q_row[c]) - 128.0f;
      a0 += wf * float(x_rot[size_t(l_base) * size_t(p.K) + size_t(c)]);
      if (n_valid > 1u) a1 += wf * float(x_rot[size_t(l_base + 1u) * size_t(p.K) + size_t(c)]);
      if (n_valid > 2u) a2 += wf * float(x_rot[size_t(l_base + 2u) * size_t(p.K) + size_t(c)]);
      if (n_valid > 3u) a3 += wf * float(x_rot[size_t(l_base + 3u) * size_t(p.K) + size_t(c)]);
    }
  }
  const float sc = (p.has_osign != 0u) ? rscale[src_row] : 1.0f;
  float sums[4] = {simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3)};
  if (lane == 0u) {
    for (uint l = 0u; l < n_valid; ++l) {
      const size_t idx = size_t(l_base + l) * size_t(p.N) + size_t(row);
      if (p.has_osign != 0u) {
        reinterpret_cast<device OxilActT*>(out_raw)[idx] = act_st(sums[l] * sc);
      } else {
        reinterpret_cast<device float*>(out_raw)[idx] = sums[l];
      }
    }
  }
}

struct Q4FitqEmbedParams {
  uint tok_ids[32];
  uint L;
  uint H;
  uint HC;
  uint rows;
  uint row_words;
  uint code_id;
  uint pad0;
  uint pad1;
};

// FITQ `int8row` embedding lookup tiled across `HC` streams (`HC = 4` Qwen4, `HC = 1` DFlash2).
// Grid: {1, L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_fitq_embed_int8row(
    const device uint8_t* q [[buffer(0)]],
    const device float* rscale [[buffer(1)]],
    device OxilActT* out [[buffer(2)]],
    constant Q4FitqEmbedParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  if (tok >= p.L) return;
  const uint row = p.tok_ids[tok];
  const size_t dst_base = size_t(tok) * size_t(p.HC * p.H);
  const bool valid = (row < p.rows);
  const float sc = valid ? rscale[row] : 0.0f;
  const device uint8_t* qr = valid ? (q + size_t(row) * size_t(p.H)) : q;
  for (uint c = tid; c < p.H; c += 256u) {
    const OxilActT v = valid ? act_st((float(qr[c]) - 128.0f) * sc) : act_st(0.0f);
    for (uint s = 0u; s < p.HC; ++s) out[dst_base + size_t(s) * size_t(p.H) + size_t(c)] = v;
  }
}

// FITQ `packedrow` trellis embedding lookup tiled across `HC` streams (`H % 32 == 0`).
// Grid: {1, L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_fitq_embed_packedrow(
    const device uint32_t* words [[buffer(0)]],
    const device float* rscale [[buffer(1)]],
    device OxilActT* out [[buffer(2)]],
    constant Q4FitqEmbedParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  if (tok >= p.L) return;
  const uint row = p.tok_ids[tok];
  const size_t dst_base = size_t(tok) * size_t(p.HC * p.H);
  const bool valid = (row < p.rows);
  const float sc = valid ? rscale[row] : 0.0f;
  const uint n_steps = p.H >> 2u;
  const uint full_rings = p.H >> 8u;
  const uint w_full = uint(fitq_tile_words_dyn(int(p.code_id)));
  const device uint32_t* row_ptr = valid ? (words + size_t(row) * size_t(p.row_words)) : words;
  for (uint step = tid; step < n_steps; step += 256u) {
    float4 qf = float4(0.0f);
    if (valid) {
      const uint ring_idx = step >> 6u;
      const uint t_in_ring = step & 63u;
      const uint n_vals = (ring_idx < full_rings) ? 256u : (p.H & 255u);
      const device uint32_t* rp = row_ptr + size_t(ring_idx) * size_t(w_full);
      uint32_t d = 0u;
      float cen = 126.35546875f;
      switch (p.code_id) {
        case 0u: d = fitq_ring_step_d<0>(rp, n_vals, t_in_ring); cen = fitq_centre_f32<0>(); break;
        case 1u: d = fitq_ring_step_d<1>(rp, n_vals, t_in_ring); cen = fitq_centre_f32<1>(); break;
        case 2u: d = fitq_ring_step_d<2>(rp, n_vals, t_in_ring); cen = fitq_centre_f32<2>(); break;
        case 3u: d = fitq_ring_step_d<3>(rp, n_vals, t_in_ring); cen = fitq_centre_f32<3>(); break;
        case 4u: d = fitq_ring_step_d<4>(rp, n_vals, t_in_ring); cen = fitq_centre_f32<4>(); break;
        case 5u: d = fitq_ring_step_d<5>(rp, n_vals, t_in_ring); cen = fitq_centre_f32<5>(); break;
        case 6u: d = fitq_ring_step_d<6>(rp, n_vals, t_in_ring); cen = fitq_centre_f32<6>(); break;
        default: d = fitq_ring_step_d<7>(rp, n_vals, t_in_ring); cen = fitq_centre_f32<7>(); break;
      }
      qf = (float4(as_type<uchar4>(d)) - float4(cen)) * sc;
    }
    const OxilActT v0 = act_st(qf.x), v1 = act_st(qf.y), v2 = act_st(qf.z), v3 = act_st(qf.w);
    const uint c0 = step * 4u;
    for (uint s = 0u; s < p.HC; ++s) {
      const size_t base = dst_base + size_t(s) * size_t(p.H) + size_t(c0);
      out[base] = v0; out[base + 1u] = v1; out[base + 2u] = v2; out[base + 3u] = v3;
    }
  }
}

// Elementwise SwiGLU split `[L, 2*NI] -> [L, NI]` for FITQ shared expert MLP.
// Grid: {ceil(NI / 256), L, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_fitq_swiglu_split(
    const device OxilActT* gu [[buffer(0)]],
    device OxilActT* out [[buffer(1)]],
    constant uint& ni [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint c = tgp.x * 256u + tid;
  if (c >= ni) return;
  const device OxilActT* g = gu + size_t(tgp.y) * size_t(2u * ni);
  const float gv = act_ld(g[c]);
  const float uv = act_ld(g[size_t(ni) + size_t(c)]);
  out[size_t(tgp.y) * size_t(ni) + size_t(c)] = act_st((gv * oxil_sigmoid(gv)) * uv);
}
)";
  return src;
}

}  // namespace oxil::metal
