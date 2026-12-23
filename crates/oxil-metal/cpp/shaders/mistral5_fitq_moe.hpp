#pragma once

#include "mistral5_common.hpp"
#include "qwen4_fitq_common.hpp"

#include <string>

namespace oxil::metal {

// Clean-room Apache-2.0 Direct Metal 4 FITQ / `oQh` v2 (`t1p5..t6`) Shortcut Latent MoE decode shaders:
// - Specialized 1 KB (`rot_in <= 256`, w1) and 16 KB (`rot_in <= 4096`, w2) XOR-swizzled FWHT rotations.
// - Dedicated lean `MAX_CHUNK = 1` (`single` experts & T=1, SRAM-cached `Xs` for BOTH w1 & w2!)
//   and `MAX_CHUNK = 4` (`multi` experts `c = 2..4`, 1 weight load & 1 trellis decode across up to 4 slots!).
// - Hoisted `CENTRE` bias subtraction outside K-loop + 16-lane half-warp w1 (`K=768 = 48 = 3x16` tiles).
inline std::string build_mistral5_fitq_rot_source() {
  std::string src = build_mistral5_preamble();
  src += build_qwen4_fitq_common_header();
  src += R"(
struct M5FitqExpertPtrs {
  uint64_t w1_words, w1_rscale, w1_isign, w1_osign;
  uint64_t w2_words, w2_rscale, w2_isign, w2_osign;
  uint32_t w1_code, w1_rot_in, w2_code, w2_rot_in;
};

struct M5FitqRotParams {
  uint M, K, top_k_div, is_w2, out_is_f32, shared_isign;
};

inline half4 m5_fitq_pack_h4(float v0, float v1, float v2, float v3) {
  return half4(
      metal::clamp(v0, -65504.0f, 65504.0f), metal::clamp(v1, -65504.0f, 65504.0f),
      metal::clamp(v2, -65504.0f, 65504.0f), metal::clamp(v3, -65504.0f, 65504.0f));
}

template <uint SMEM_CAP>
inline void m5_fitq_rot_pairs_impl(
    const device ushort* src, const device uint* topk_ids, const device M5FitqExpertPtrs* eptrs,
    device half* dst_h, constant M5FitqRotParams& p,
    uint2 tgp, uint tid, uint sg, uint lane, threadgroup float* smem) {
  const uint pid = tgp.y;
  if (pid >= p.M) return;
  const uint K = p.K;
  const uint src_row = (p.top_k_div > 0u) ? (pid / p.top_k_div) : pid;
  const uint eid = (p.shared_isign != 0u) ? 0u : topk_ids[pid];
  const M5FitqExpertPtrs ep = eptrs[eid];
  const uint rot_in = (p.is_w2 != 0u) ? ep.w2_rot_in : ep.w1_rot_in;
  const device uint32_t* isign = reinterpret_cast<const device uint32_t*>(
      (p.is_w2 != 0u) ? ep.w2_isign : ep.w1_isign);
  const device ushort* x_row = src + size_t(src_row) * size_t(K);
  device half* out_h = dst_h + size_t(pid) * size_t(K);

  if (rot_in <= 128u) {
    for (uint chunk = sg * 128u; chunk < K; chunk += 1024u) {
      const uint c_base = chunk + lane * 4u;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (c_base < K) {
        const float4 xv = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x_row + c_base));
        v0 = xv.x; v1 = xv.y; v2 = xv.z; v3 = xv.w;
        if (rot_in > 1u) fitq_apply_sign4(isign, size_t(c_base), v0, v1, v2, v3);
      }
      fitq_fwht_simd_v4_dyn(int(rot_in), v0, v1, v2, v3, lane);
      if (c_base < K) *reinterpret_cast<device half4*>(out_h + c_base) = m5_fitq_pack_h4(v0, v1, v2, v3);
    }
    return;
  }

  const uint G = metal::min(rot_in, SMEM_CAP) >> 7u;
  const float inv_sqrt = metal::rsqrt(float(G << 7u));
  const uint subs_per_sg = 32u / G;
  const uint eff_rot = G << 7u;
  const uint n_blocks = K / eff_rot;
  const uint sub_in_sg = lane / G;
  const uint k_idx = lane & (G - 1u);

  for (uint blk = 0u; blk < n_blocks; ++blk) {
    const uint blk_off = blk * eff_rot;
    for (uint g_idx = sg; g_idx < G; g_idx += 8u) {
      const uint col_base = blk_off + g_idx * 128u + lane * 4u;
      const float4 xv = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x_row + col_base));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      fitq_apply_sign4(isign, size_t(col_base), v0, v1, v2, v3);
      fitq_fwht_simd_v4<128, false>(v0, v1, v2, v3, lane);
      const uint sw = g_idx & 31u, base_s = g_idx << 7u, sub0 = lane * 4u;
      smem[base_s | ((sub0 + 0u) ^ sw)] = v0;
      smem[base_s | ((sub0 + 1u) ^ sw)] = v1;
      smem[base_s | ((sub0 + 2u) ^ sw)] = v2;
      smem[base_s | ((sub0 + 3u) ^ sw)] = v3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint sub_base = sg * subs_per_sg; sub_base < 128u; sub_base += 8u * subs_per_sg) {
      const uint sub = sub_base + sub_in_sg;
      const uint s_idx = (k_idx << 7u) | (sub ^ (k_idx & 31u));
      smem[s_idx] = fitq_fwht_simd_g(smem[s_idx], G, lane) * inv_sqrt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid * 4u; i < eff_rot; i += 1024u) {
      const uint g_idx = i >> 7u, sub = i & 127u, sw = g_idx & 31u, base_s = g_idx << 7u;
      *reinterpret_cast<device half4*>(out_h + blk_off + i) = m5_fitq_pack_h4(
          smem[base_s | ((sub + 0u) ^ sw)], smem[base_s | ((sub + 1u) ^ sw)],
          smem[base_s | ((sub + 2u) ^ sw)], smem[base_s | ((sub + 3u) ^ sw)]);
    }
    if (blk + 1u < n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void oxil_m5_fitq_rot_pairs(
    const device ushort* src [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(2)]], device half* dst_h [[buffer(3)]],
    constant M5FitqRotParams& p [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float smem[4096];
  m5_fitq_rot_pairs_impl<4096u>(src, topk_ids, eptrs, dst_h, p, tgp, tid, sg, lane, smem);
}

// High-occupancy 1 KB SRAM specialization for `rot_in <= 256` (Mistral 5 `w1`).
kernel void oxil_m5_fitq_rot_pairs_sm(
    const device ushort* src [[buffer(0)]], const device uint* topk_ids [[buffer(1)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(2)]], device half* dst_h [[buffer(3)]],
    constant M5FitqRotParams& p [[buffer(4)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float smem[256];
  m5_fitq_rot_pairs_impl<256u>(src, topk_ids, eptrs, dst_h, p, tgp, tid, sg, lane, smem);
}
)";
  return src;
}

inline std::string build_mistral5_fitq_moe_exec_source(
    bool is_mixed, int code, int max_chunk, int use_hw = -1) {
  std::string src = build_mistral5_preamble();
  src += build_qwen4_fitq_common_header();
  src += "#define M5_FITQ_MIXED " + std::string(is_mixed ? "1" : "0") + "\n";
  src += "#define M5_FITQ_CODE " + std::to_string(code) + "\n";
  src += "#define M5_FITQ_MAX_CHUNK " + std::to_string(max_chunk) + "\n";
  src += "#define M5_FITQ_USE_HW " + std::to_string(use_hw) + "\n";
  src += R"(
struct M5FitqExpertPtrs {
  uint64_t w1_words, w1_rscale, w1_isign, w1_osign;
  uint64_t w2_words, w2_rscale, w2_isign, w2_osign;
  uint32_t w1_code, w1_rot_in, w2_code, w2_rot_in;
};

struct M5FitqExecParams {
  uint K, N, split_k, x_is_f32;
  float clamp_scale, inv_clamp;
  uint x_slot_div, pad0;
};

inline void m5_fitq_hw_reduce4(thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
  a0 += simd_shuffle_xor(a0, 8u); a1 += simd_shuffle_xor(a1, 8u);
  a2 += simd_shuffle_xor(a2, 8u); a3 += simd_shuffle_xor(a3, 8u);
  a0 += simd_shuffle_xor(a0, 4u); a1 += simd_shuffle_xor(a1, 4u);
  a2 += simd_shuffle_xor(a2, 4u); a3 += simd_shuffle_xor(a3, 4u);
  a0 += simd_shuffle_xor(a0, 2u); a1 += simd_shuffle_xor(a1, 2u);
  a2 += simd_shuffle_xor(a2, 2u); a3 += simd_shuffle_xor(a3, 2u);
  a0 += simd_shuffle_xor(a0, 1u); a1 += simd_shuffle_xor(a1, 1u);
  a2 += simd_shuffle_xor(a2, 1u); a3 += simd_shuffle_xor(a3, 1u);
}

inline void m5_fitq_store_sm4(
    threadgroup float* sm, uint loc_base, const device float* rs_row,
    float a0, float a1, float a2, float a3) {
  sm[loc_base + 0u] = a0 * rs_row[0];
  sm[loc_base + 1u] = a1 * rs_row[1];
  sm[loc_base + 2u] = a2 * rs_row[2];
  sm[loc_base + 3u] = a3 * rs_row[3];
}

// Unified 32-lane full-warp FITQ dot for NB in {1, 2, 4} (2x-rate FP16 dot, centered exact kSub!).
template <int C, int NB, bool USE_SRAM>
inline void m5_fitq_qg_full(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint cg0, uint cg1,
    const device half4* x_dev, const threadgroup half4* x_sram, size_t x_stride_v4,
    uint r0, uint r1, uint r2, uint r3, uint lane,
    const device float* rs_row, threadgroup float* sm, uint loc_base) {
  constexpr uint W = uint(fitq_tile_words<C>());
  constexpr bool HAS_BCORR = (C <= 2 || C == 7);
  constexpr half kSub = HAS_BCORR ? half(128.0h) : half(fitq_centre_f32<C>());
  constexpr float kBcorr = HAS_BCORR ? (128.0f - 126.35546875f) : 0.0f;
  const half4 ch = half4(kSub);
  const size_t tr_base = size_t(tr) * size_t(k_tiles) * size_t(W);
  const size_t xb0 = size_t(r0) * x_stride_v4;
  const size_t xb1 = (NB >= 2) ? (size_t(r1) * x_stride_v4) : 0u;
  const size_t xb2 = (NB >= 3) ? (size_t(r2) * x_stride_v4) : 0u;
  const size_t xb3 = (NB >= 4) ? (size_t(r3) * x_stride_v4) : 0u;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, xs0 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, xs1 = 0.0f;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, xs2 = 0.0f;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, xs3 = 0.0f;

  for (uint cg = cg0; cg < cg1; ++cg) {
    const uint tile_off = cg << 5u;
    const uint gw = metal::min(32u, k_tiles - tile_off);
    if (lane < gw) {
      const device uint4* grp_u4 =
          reinterpret_cast<const device uint4*>(w_exp + tr_base + size_t(tile_off) * size_t(W));
      FitqGroupWords fw;
      fitq_load_group_words<C>(grp_u4, gw, lane, g, fw);
      const uint t_v4 = (tile_off + lane) * 4u;
#pragma unroll
      for (uint cq = 0u; cq < 4u; ++cq) {
        const half4 x0 = USE_SRAM ? x_sram[t_v4 + cq] : x_dev[xb0 + size_t(t_v4 + cq)];
        const half4 x1 = (NB >= 2) ? (USE_SRAM ? x_sram[x_stride_v4 + t_v4 + cq] : x_dev[xb1 + size_t(t_v4 + cq)]) : half4(0.0h);
        const half4 x2 = (NB >= 3) ? (USE_SRAM ? x_sram[2u * x_stride_v4 + t_v4 + cq] : x_dev[xb2 + size_t(t_v4 + cq)]) : half4(0.0h);
        const half4 x3 = (NB >= 4) ? (USE_SRAM ? x_sram[3u * x_stride_v4 + t_v4 + cq] : x_dev[xb3 + size_t(t_v4 + cq)]) : half4(0.0h);
        if constexpr (HAS_BCORR) {
          xs0 += (float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w));
          if constexpr (NB >= 2) xs1 += (float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w));
          if constexpr (NB >= 3) xs2 += (float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w));
          if constexpr (NB >= 4) xs3 += (float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w));
        }
#define M5_FITQ_DOT_ROW(STEP_OFF, A, B, CACC, D) { \
          const float4 wf = float4(half4(as_type<uchar4>(fitq_step_d<C>(fw, (STEP_OFF) + cq))) - ch); \
          (A) += metal::dot(wf, float4(x0)); \
          if constexpr (NB >= 2) (B) += metal::dot(wf, float4(x1)); \
          if constexpr (NB >= 3) (CACC) += metal::dot(wf, float4(x2)); \
          if constexpr (NB >= 4) (D) += metal::dot(wf, float4(x3)); \
        }
        M5_FITQ_DOT_ROW(0u,  a0, b0, c0, d0)
        M5_FITQ_DOT_ROW(4u,  a1, b1, c1, d1)
        M5_FITQ_DOT_ROW(8u,  a2, b2, c2, d2)
        M5_FITQ_DOT_ROW(12u, a3, b3, c3, d3)
#undef M5_FITQ_DOT_ROW
      }
    }
  }
  if constexpr (HAS_BCORR) { const float bi = xs0 * kBcorr; a0 += bi; a1 += bi; a2 += bi; a3 += bi; }
  const float sa0 = simd_sum(a0), sa1 = simd_sum(a1), sa2 = simd_sum(a2), sa3 = simd_sum(a3);
  if (lane == 0u) m5_fitq_store_sm4(sm, loc_base, rs_row, sa0, sa1, sa2, sa3);
  if constexpr (NB >= 2) {
    if constexpr (HAS_BCORR) { const float bi = xs1 * kBcorr; b0 += bi; b1 += bi; b2 += bi; b3 += bi; }
    const float sb0 = simd_sum(b0), sb1 = simd_sum(b1), sb2 = simd_sum(b2), sb3 = simd_sum(b3);
    if (lane == 0u) m5_fitq_store_sm4(sm + 128u, loc_base, rs_row, sb0, sb1, sb2, sb3);
  }
  if constexpr (NB >= 3) {
    if constexpr (HAS_BCORR) { const float bi = xs2 * kBcorr; c0 += bi; c1 += bi; c2 += bi; c3 += bi; }
    const float sc0 = simd_sum(c0), sc1 = simd_sum(c1), sc2 = simd_sum(c2), sc3 = simd_sum(c3);
    if (lane == 0u) m5_fitq_store_sm4(sm + 256u, loc_base, rs_row, sc0, sc1, sc2, sc3);
  }
  if constexpr (NB >= 4) {
    if constexpr (HAS_BCORR) { const float bi = xs3 * kBcorr; d0 += bi; d1 += bi; d2 += bi; d3 += bi; }
    const float sd0 = simd_sum(d0), sd1 = simd_sum(d1), sd2 = simd_sum(d2), sd3 = simd_sum(d3);
    if (lane == 0u) m5_fitq_store_sm4(sm + 384u, loc_base, rs_row, sd0, sd1, sd2, sd3);
  }
}

// Unified 16-lane half-warp FITQ dot for NB in {1, 2, 4} (`w1` K=768 = 48 = 3x16 tiles, 2x-rate FP16!).
template <int C, int NB, bool USE_SRAM>
inline void m5_fitq_qg_hw(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles,
    const device half4* x_dev, const threadgroup half4* x_sram, size_t x_stride_v4,
    uint r0, uint r1, uint r2, uint r3, uint h_lane,
    const device float* rs_row, threadgroup float* sm, uint loc_base) {
  constexpr uint W = uint(fitq_tile_words<C>());
  constexpr bool HAS_BCORR = (C <= 2 || C == 7);
  constexpr half kSub = HAS_BCORR ? half(128.0h) : half(fitq_centre_f32<C>());
  constexpr float kBcorr = HAS_BCORR ? (128.0f - 126.35546875f) : 0.0f;
  const half4 ch = half4(kSub);
  const size_t tr_base = size_t(tr) * size_t(k_tiles) * size_t(W);
  const size_t xb0 = size_t(r0) * x_stride_v4;
  const size_t xb1 = (NB >= 2) ? (size_t(r1) * x_stride_v4) : 0u;
  const size_t xb2 = (NB >= 3) ? (size_t(r2) * x_stride_v4) : 0u;
  const size_t xb3 = (NB >= 4) ? (size_t(r3) * x_stride_v4) : 0u;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, xs0 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, xs1 = 0.0f;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, xs2 = 0.0f;
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, xs3 = 0.0f;

  for (uint kt = 0u; kt < k_tiles; kt += 16u) {
    const uint cg = kt >> 5u;
    const uint tile_off = cg << 5u;
    const uint gw = metal::min(32u, k_tiles - tile_off);
    const uint tc = (kt & 31u) + h_lane;
    const device uint4* grp_u4 =
        reinterpret_cast<const device uint4*>(w_exp + tr_base + size_t(tile_off) * size_t(W));
    FitqGroupWords fw;
    fitq_load_group_words<C>(grp_u4, gw, tc, g, fw);
    const uint t_v4 = (kt + h_lane) * 4u;
#pragma unroll
    for (uint cq = 0u; cq < 4u; ++cq) {
      const half4 x0 = USE_SRAM ? x_sram[t_v4 + cq] : x_dev[xb0 + size_t(t_v4 + cq)];
      const half4 x1 = (NB >= 2) ? (USE_SRAM ? x_sram[x_stride_v4 + t_v4 + cq] : x_dev[xb1 + size_t(t_v4 + cq)]) : half4(0.0h);
      const half4 x2 = (NB >= 3) ? (USE_SRAM ? x_sram[2u * x_stride_v4 + t_v4 + cq] : x_dev[xb2 + size_t(t_v4 + cq)]) : half4(0.0h);
      const half4 x3 = (NB >= 4) ? (USE_SRAM ? x_sram[3u * x_stride_v4 + t_v4 + cq] : x_dev[xb3 + size_t(t_v4 + cq)]) : half4(0.0h);
      if constexpr (HAS_BCORR) {
        xs0 += (float(x0.x) + float(x0.y)) + (float(x0.z) + float(x0.w));
        if constexpr (NB >= 2) xs1 += (float(x1.x) + float(x1.y)) + (float(x1.z) + float(x1.w));
        if constexpr (NB >= 3) xs2 += (float(x2.x) + float(x2.y)) + (float(x2.z) + float(x2.w));
        if constexpr (NB >= 4) xs3 += (float(x3.x) + float(x3.y)) + (float(x3.z) + float(x3.w));
      }
#define M5_FITQ_DOT_ROW_HW(STEP_OFF, A, B, CACC, D) { \
        const float4 wf = float4(half4(as_type<uchar4>(fitq_step_d<C>(fw, (STEP_OFF) + cq))) - ch); \
        (A) += metal::dot(wf, float4(x0)); \
        if constexpr (NB >= 2) (B) += metal::dot(wf, float4(x1)); \
        if constexpr (NB >= 3) (CACC) += metal::dot(wf, float4(x2)); \
        if constexpr (NB >= 4) (D) += metal::dot(wf, float4(x3)); \
      }
      M5_FITQ_DOT_ROW_HW(0u,  a0, b0, c0, d0)
      M5_FITQ_DOT_ROW_HW(4u,  a1, b1, c1, d1)
      M5_FITQ_DOT_ROW_HW(8u,  a2, b2, c2, d2)
      M5_FITQ_DOT_ROW_HW(12u, a3, b3, c3, d3)
#undef M5_FITQ_DOT_ROW_HW
    }
  }
  if constexpr (HAS_BCORR) { const float bi = xs0 * kBcorr; a0 += bi; a1 += bi; a2 += bi; a3 += bi; }
  m5_fitq_hw_reduce4(a0, a1, a2, a3);
  if (h_lane == 0u) m5_fitq_store_sm4(sm, loc_base, rs_row, a0, a1, a2, a3);
  if constexpr (NB >= 2) {
    if constexpr (HAS_BCORR) { const float bi = xs1 * kBcorr; b0 += bi; b1 += bi; b2 += bi; b3 += bi; }
    m5_fitq_hw_reduce4(b0, b1, b2, b3);
    if (h_lane == 0u) m5_fitq_store_sm4(sm + 128u, loc_base, rs_row, b0, b1, b2, b3);
  }
  if constexpr (NB >= 3) {
    if constexpr (HAS_BCORR) { const float bi = xs2 * kBcorr; c0 += bi; c1 += bi; c2 += bi; c3 += bi; }
    m5_fitq_hw_reduce4(c0, c1, c2, c3);
    if (h_lane == 0u) m5_fitq_store_sm4(sm + 256u, loc_base, rs_row, c0, c1, c2, c3);
  }
  if constexpr (NB >= 4) {
    if constexpr (HAS_BCORR) { const float bi = xs3 * kBcorr; d0 += bi; d1 += bi; d2 += bi; d3 += bi; }
    m5_fitq_hw_reduce4(d0, d1, d2, d3);
    if (h_lane == 0u) m5_fitq_store_sm4(sm + 384u, loc_base, rs_row, d0, d1, d2, d3);
  }
}

template <int C, bool USE_SRAM>
inline void m5_fitq_qg_chunk(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint cg0, uint cg1,
    const device half4* x_dev, const threadgroup half4* x_sram, size_t x_stride_v4,
    uint nb, uint r0, uint r1, uint r2, uint r3, uint lane,
    const device float* rs_row, threadgroup float* sm, uint loc_base) {
  if constexpr (M5_FITQ_MAX_CHUNK >= 4) {
    if (nb >= 3u) { m5_fitq_qg_full<C, 4, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, r0, r1, r2, r3, lane, rs_row, sm, loc_base); return; }
    if (nb == 2u) { m5_fitq_qg_full<C, 2, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, r0, r1, r2, r3, lane, rs_row, sm, loc_base); return; }
  } else if constexpr (M5_FITQ_MAX_CHUNK >= 2) {
    if (nb >= 2u) { m5_fitq_qg_full<C, 2, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, r0, r1, r2, r3, lane, rs_row, sm, loc_base); return; }
  }
  m5_fitq_qg_full<C, 1, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, r0, r1, r2, r3, lane, rs_row, sm, loc_base);
}

template <int C, bool USE_SRAM>
inline void m5_fitq_qg_chunk_hw(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles,
    const device half4* x_dev, const threadgroup half4* x_sram, size_t x_stride_v4,
    uint nb, uint r0, uint r1, uint r2, uint r3, uint h_lane,
    const device float* rs_row, threadgroup float* sm, uint loc_base) {
  if constexpr (M5_FITQ_MAX_CHUNK >= 4) {
    if (nb >= 3u) { m5_fitq_qg_hw<C, 4, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base); return; }
    if (nb == 2u) { m5_fitq_qg_hw<C, 2, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base); return; }
  } else if constexpr (M5_FITQ_MAX_CHUNK >= 2) {
    if (nb >= 2u) { m5_fitq_qg_hw<C, 2, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base); return; }
  }
  m5_fitq_qg_hw<C, 1, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base);
}

template <bool USE_SRAM>
inline void m5_fitq_qg_dispatch(
    uint code, const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint cg0, uint cg1,
    const device half4* x_dev, const threadgroup half4* x_sram, size_t x_stride_v4,
    uint nb, uint r0, uint r1, uint r2, uint r3, uint lane,
    const device float* rs_row, threadgroup float* sm, uint loc_base) {
#if M5_FITQ_MIXED == 0
  m5_fitq_qg_chunk<M5_FITQ_CODE, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, lane, rs_row, sm, loc_base);
#else
  switch (code) {
    case 0u: m5_fitq_qg_chunk<0, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, lane, rs_row, sm, loc_base); break;
    case 1u: m5_fitq_qg_chunk<1, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, lane, rs_row, sm, loc_base); break;
    case 2u: m5_fitq_qg_chunk<2, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, lane, rs_row, sm, loc_base); break;
    case 3u: m5_fitq_qg_chunk<3, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, lane, rs_row, sm, loc_base); break;
    case 4u: m5_fitq_qg_chunk<4, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, lane, rs_row, sm, loc_base); break;
    case 5u: m5_fitq_qg_chunk<5, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, lane, rs_row, sm, loc_base); break;
    case 6u: m5_fitq_qg_chunk<6, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, lane, rs_row, sm, loc_base); break;
    default: m5_fitq_qg_chunk<7, USE_SRAM>(w_exp, tr, g, k_tiles, cg0, cg1, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, lane, rs_row, sm, loc_base); break;
  }
#endif
}

template <bool USE_SRAM>
inline void m5_fitq_qg_dispatch_hw(
    uint code, const device uint32_t* w_exp, uint tr, uint g, uint k_tiles,
    const device half4* x_dev, const threadgroup half4* x_sram, size_t x_stride_v4,
    uint nb, uint r0, uint r1, uint r2, uint r3, uint h_lane,
    const device float* rs_row, threadgroup float* sm, uint loc_base) {
#if M5_FITQ_MIXED == 0
  m5_fitq_qg_chunk_hw<M5_FITQ_CODE, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base);
#else
  switch (code) {
    case 0u: m5_fitq_qg_chunk_hw<0, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base); break;
    case 1u: m5_fitq_qg_chunk_hw<1, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base); break;
    case 2u: m5_fitq_qg_chunk_hw<2, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base); break;
    case 3u: m5_fitq_qg_chunk_hw<3, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base); break;
    case 4u: m5_fitq_qg_chunk_hw<4, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base); break;
    case 5u: m5_fitq_qg_chunk_hw<5, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base); break;
    case 6u: m5_fitq_qg_chunk_hw<6, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base); break;
    default: m5_fitq_qg_chunk_hw<7, USE_SRAM>(w_exp, tr, g, k_tiles, x_dev, x_sram, x_stride_v4, nb, r0, r1, r2, r3, h_lane, rs_row, sm, loc_base); break;
  }
#endif
}

// FITQ Dedup W1 (`768 -> 4096`) + SRAM Xs cache + FWHT-128 + osign + clamped_relu2(16.0).
kernel void oxil_m5_fitq_moe_w1(
    const device half4* x_rot [[buffer(0)]],
    const device uint* active_eids [[buffer(1)]],
    const device uint* active_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(4)]],
    device ushort* mid_out [[buffer(5)]],
    constant M5FitqExecParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk_row0 = tgp.x * 128u;
  if (blk_row0 >= p.N) return;
  const uint uidx = tgp.y;
  const uint eid = active_eids[uidx];
  const uint s0 = active_offsets[uidx], s1 = active_offsets[uidx + 1u];
  const M5FitqExpertPtrs ep = eptrs[eid];
  const device uint32_t* w_exp = reinterpret_cast<const device uint32_t*>(ep.w1_words);
  const device float* rs_exp = reinterpret_cast<const device float*>(ep.w1_rscale) + size_t(blk_row0);
  const device uint32_t* os_exp = reinterpret_cast<const device uint32_t*>(ep.w1_osign);
  const uint k_tiles = p.K >> 4u;
  const uint n_cgs = (k_tiles + 31u) >> 5u;
  const uint x_stride_v4 = p.K >> 2u;
  const uint tr_base = blk_row0 >> 4u;
  const bool use_hw = ((k_tiles & 31u) == 16u);
  const uint h_id = lane >> 4u, h_lane = lane & 15u;

  threadgroup float sm[M5_FITQ_MAX_CHUNK * 128];
  threadgroup half4 Xs[M5_FITQ_MAX_CHUNK * 192];
  const bool use_sram = (x_stride_v4 <= 192u);
  const uint c_loc = lane * 4u;

  for (uint b = s0; b < s1; b += uint(M5_FITQ_MAX_CHUNK)) {
    const uint nb = metal::min(uint(M5_FITQ_MAX_CHUNK), s1 - b);
    const uint sl0 = sorted_slots[b];
    const uint sl1 = (nb > 1u) ? sorted_slots[b + 1u] : sl0;
    const uint sl2 = (nb > 2u) ? sorted_slots[b + 2u] : sl0;
    const uint sl3 = (nb > 3u) ? sorted_slots[b + 3u] : sl0;
    const uint xr0 = (p.x_slot_div > 1u) ? (sl0 / p.x_slot_div) : sl0;
    const uint xr1 = (p.x_slot_div > 1u) ? (sl1 / p.x_slot_div) : sl1;
    const uint xr2 = (p.x_slot_div > 1u) ? (sl2 / p.x_slot_div) : sl2;
    const uint xr3 = (p.x_slot_div > 1u) ? (sl3 / p.x_slot_div) : sl3;

    if (use_sram) {
      const uint xrs[4] = {xr0, xr1, xr2, xr3};
      for (uint k = tid; k < nb * x_stride_v4; k += 256u) {
        const uint s = k / x_stride_v4;
        const uint c = k - s * x_stride_v4;
        Xs[s * x_stride_v4 + c] = x_rot[size_t(xrs[s]) * size_t(x_stride_v4) + size_t(c)];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if M5_FITQ_USE_HW == 1
    for (uint qg_pair = sg * 2u; qg_pair < 32u; qg_pair += 16u) {
      const uint qg = qg_pair + h_id;
      if (use_sram) {
        m5_fitq_qg_dispatch_hw<true>(ep.w1_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles,
            x_rot, Xs, x_stride_v4, nb, xr0, xr1, xr2, xr3, h_lane, rs_exp + size_t(qg * 4u), sm, qg * 4u);
      } else {
        m5_fitq_qg_dispatch_hw<false>(ep.w1_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles,
            x_rot, Xs, x_stride_v4, nb, xr0, xr1, xr2, xr3, h_lane, rs_exp + size_t(qg * 4u), sm, qg * 4u);
      }
    }
#elif M5_FITQ_USE_HW == 0
    for (uint qg = sg; qg < 32u; qg += 8u) {
      m5_fitq_qg_dispatch<false>(ep.w1_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles, 0u, n_cgs,
          x_rot, Xs, x_stride_v4, nb, xr0, xr1, xr2, xr3, lane, rs_exp + size_t(qg * 4u), sm, qg * 4u);
    }
#else
    if (use_hw) {
      for (uint qg_pair = sg * 2u; qg_pair < 32u; qg_pair += 16u) {
        const uint qg = qg_pair + h_id;
        m5_fitq_qg_dispatch_hw<false>(ep.w1_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles,
            x_rot, Xs, x_stride_v4, nb, xr0, xr1, xr2, xr3, h_lane, rs_exp + size_t(qg * 4u), sm, qg * 4u);
      }
    } else {
      for (uint qg = sg; qg < 32u; qg += 8u) {
        m5_fitq_qg_dispatch<false>(ep.w1_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles, 0u, n_cgs,
            x_rot, Xs, x_stride_v4, nb, xr0, xr1, xr2, xr3, lane, rs_exp + size_t(qg * 4u), sm, qg * 4u);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < nb) {
      const uint sl = (sg == 0u) ? sl0 : ((sg == 1u) ? sl1 : ((sg == 2u) ? sl2 : sl3));
      const uint soff = sg * 128u + c_loc;
      float v0 = sm[soff], v1 = sm[soff + 1u], v2 = sm[soff + 2u], v3 = sm[soff + 3u];
      fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
      fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
      device ushort* dst = mid_out + size_t(sl) * size_t(p.N) + size_t(blk_row0 + c_loc);
      dst[0] = m5_bf16_st(m5_clamped_relu2(v0, p.clamp_scale, p.inv_clamp));
      dst[1] = m5_bf16_st(m5_clamped_relu2(v1, p.clamp_scale, p.inv_clamp));
      dst[2] = m5_bf16_st(m5_clamped_relu2(v2, p.clamp_scale, p.inv_clamp));
      dst[3] = m5_bf16_st(m5_clamped_relu2(v3, p.clamp_scale, p.inv_clamp));
    }
    if (b + uint(M5_FITQ_MAX_CHUNK) < s1) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// FITQ Dedup W2 (`4096 -> 768`): SRAM Xs on single-slot (`8 KB`), 1-weight-load `NB=2..4` on multi!
kernel void oxil_m5_fitq_moe_w2(
    const device half4* x_rot [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* active_eids [[buffer(2)]],
    const device uint* active_offsets [[buffer(3)]],
    const device uint* sorted_slots [[buffer(4)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(5)]],
    device uint8_t* out_raw [[buffer(6)]],
    constant M5FitqExecParams& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk_row0 = tgp.x * 128u;
  if (blk_row0 >= p.N) return;
  const uint uidx = tgp.y, s_idx = tgp.z;
  const uint eid = active_eids[uidx];
  const uint s0 = active_offsets[uidx], s1 = active_offsets[uidx + 1u];
  const M5FitqExpertPtrs ep = eptrs[eid];
  const device uint32_t* w_exp = reinterpret_cast<const device uint32_t*>(ep.w2_words);
  const device float* rs_exp = reinterpret_cast<const device float*>(ep.w2_rscale) + size_t(blk_row0);
  const device uint32_t* os_exp = reinterpret_cast<const device uint32_t*>(ep.w2_osign);
  const uint k_tiles = p.K >> 4u;
  const uint n_cgs = (k_tiles + 31u) >> 5u;
  const uint cgs_per_s = (n_cgs + p.split_k - 1u) / p.split_k;
  const uint cg0 = s_idx * cgs_per_s;
  const uint cg1 = metal::min(n_cgs, cg0 + cgs_per_s);
  const uint x_stride_v4 = p.K >> 2u;
  const uint tr_base = blk_row0 >> 4u;
  const bool use_hw = (p.split_k == 1u && (k_tiles & 31u) == 16u);
  const uint h_id = lane >> 4u, h_lane = lane & 15u;

  threadgroup float sm[M5_FITQ_MAX_CHUNK * 128];
  threadgroup half4 Xs[(M5_FITQ_MAX_CHUNK == 1) ? 1024 : 1];
  const bool use_sram = (M5_FITQ_MAX_CHUNK == 1) && (x_stride_v4 <= 1024u);
  const uint c_loc = lane * 4u;

  for (uint b = s0; b < s1; b += uint(M5_FITQ_MAX_CHUNK)) {
    const uint nb = metal::min(uint(M5_FITQ_MAX_CHUNK), s1 - b);
    const uint sl0 = sorted_slots[b];
    const uint sl1 = (nb > 1u) ? sorted_slots[b + 1u] : sl0;
    const uint sl2 = (nb > 2u) ? sorted_slots[b + 2u] : sl0;
    const uint sl3 = (nb > 3u) ? sorted_slots[b + 3u] : sl0;

    if (use_sram) {
      const size_t x_off0 = size_t(sl0) * size_t(x_stride_v4);
      for (uint k = tid; k < x_stride_v4; k += 256u) Xs[k] = x_rot[x_off0 + size_t(k)];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if M5_FITQ_USE_HW == 1
    for (uint qg_pair = sg * 2u; qg_pair < 32u; qg_pair += 16u) {
      const uint qg = qg_pair + h_id;
      m5_fitq_qg_dispatch_hw<false>(ep.w2_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles,
          x_rot, Xs, x_stride_v4, nb, sl0, sl1, sl2, sl3, h_lane, rs_exp + size_t(qg * 4u), sm, qg * 4u);
    }
#elif M5_FITQ_USE_HW == 0
    for (uint qg = sg; qg < 32u; qg += 8u) {
      if (use_sram) {
        m5_fitq_qg_dispatch<true>(ep.w2_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles, cg0, cg1,
            x_rot, Xs, x_stride_v4, nb, sl0, sl1, sl2, sl3, lane, rs_exp + size_t(qg * 4u), sm, qg * 4u);
      } else {
        m5_fitq_qg_dispatch<false>(ep.w2_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles, cg0, cg1,
            x_rot, Xs, x_stride_v4, nb, sl0, sl1, sl2, sl3, lane, rs_exp + size_t(qg * 4u), sm, qg * 4u);
      }
    }
#else
    if (use_hw) {
      for (uint qg_pair = sg * 2u; qg_pair < 32u; qg_pair += 16u) {
        const uint qg = qg_pair + h_id;
        m5_fitq_qg_dispatch_hw<false>(ep.w2_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles,
            x_rot, Xs, x_stride_v4, nb, sl0, sl1, sl2, sl3, h_lane, rs_exp + size_t(qg * 4u), sm, qg * 4u);
      }
    } else {
      for (uint qg = sg; qg < 32u; qg += 8u) {
        m5_fitq_qg_dispatch<false>(ep.w2_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles, cg0, cg1,
            x_rot, Xs, x_stride_v4, nb, sl0, sl1, sl2, sl3, lane, rs_exp + size_t(qg * 4u), sm, qg * 4u);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < nb) {
      const uint sl = (sg == 0u) ? sl0 : ((sg == 1u) ? sl1 : ((sg == 2u) ? sl2 : sl3));
      const uint soff = sg * 128u + c_loc;
      float v0 = sm[soff], v1 = sm[soff + 1u], v2 = sm[soff + 2u], v3 = sm[soff + 3u];
      if (p.split_k > 1u) {
        device float* dst = reinterpret_cast<device float*>(out_raw) +
            (size_t(sl) * size_t(p.split_k) + size_t(s_idx)) * size_t(p.N) + size_t(blk_row0 + c_loc);
        *reinterpret_cast<device float4*>(dst) = float4(v0, v1, v2, v3);
      } else {
        fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
        fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
        const float rw = topk_weights[sl];
        device ushort* dst = reinterpret_cast<device ushort*>(out_raw) +
            size_t(sl) * size_t(p.N) + size_t(blk_row0 + c_loc);
        dst[0] = m5_bf16_st(v0 * rw); dst[1] = m5_bf16_st(v1 * rw);
        dst[2] = m5_bf16_st(v2 * rw); dst[3] = m5_bf16_st(v3 * rw);
      }
    }
    if (b + uint(M5_FITQ_MAX_CHUNK) < s1) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)";
  return src;
}

}  // namespace oxil::metal
