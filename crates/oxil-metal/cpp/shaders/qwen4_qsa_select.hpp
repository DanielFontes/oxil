#pragma once

#include "qwen4_hc_ple.hpp"

#include <string>

namespace oxil::metal {

// Clean-room direct Metal QSA indexer scoring (1-stage & 2-level Quest) and parallel radix Top-K.
inline std::string build_qwen4_qsa_select_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  if (!act_is_f16 && use_bf16_hw) {
    src += R"(
#define OXIL_QSA_SEL_MATCH 1
using OxilQsaSelMmaT = bfloat;
using OxilQsaSelSgm = simdgroup_bfloat8x8;
inline bfloat qsa_sel_st(float v) { return bfloat(v); }
)";
  } else {
    src += std::string("#define OXIL_QSA_SEL_MATCH ") + (act_is_f16 ? "1\n" : "0\n");
    src += R"(
using OxilQsaSelMmaT = half;
using OxilQsaSelSgm = simdgroup_half8x8;
inline half qsa_sel_st(float v) { return half(metal::clamp(v, -65504.0f, 65504.0f)); }
)";
  }
  src += R"(
struct Q4QsaSelectParams {
  uint L;
  uint n_blk;
  uint past_len;
  uint compress;
  uint k_sel;
  uint h_idx;
  uint d_idx;
  uint n_pages_total;
  uint valid_pages;
  uint page_blk;
  uint k_pages;
  float inv_sqrt_d;
};

// Exact FP32 QSA block scoring (`D_IDX = 128`): 16 blocks/TG (4/SG), SRAM-cached `q_rot` in strips of 8 for L<=16, H<=4.
// Grid: {ceil(n_blk / 16), 1, 1}, TG: {128, 1, 1} (4 SGs/TG).
kernel void oxil_q4_qsa_score_blocks(
    const device OxilActT* q_rot [[buffer(0)]],
    const device OxilActT* k_pool [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant Q4QsaSelectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const bool cache_q = (p.h_idx <= 4u);
  threadgroup vec<OxilActT, 4> q_s[4u * 8u * 32u];

  const uint b0 = tgp.x * 16u + sg * 4u;
  const uint complete_max = (p.past_len + p.L) / p.compress;

  bool v[4] = {false, false, false, false};
  float4 kv[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  bool any_v = false;
  if (b0 < p.n_blk) {
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const uint blk = b0 + j;
      v[j] = (blk < p.n_blk && blk < complete_max);
      if (v[j]) {
        const device OxilActT* kp = k_pool + size_t(blk) * 128u + size_t(lane) * 4u;
        kv[j] = float4(act_ld(kp[0]), act_ld(kp[1]), act_ld(kp[2]), act_ld(kp[3]));
        any_v = true;
      } else if (blk < p.n_blk && lane == 0u) {
        for (uint qi = 0u; qi < p.L; ++qi) {
          scores[size_t(qi) * size_t(p.n_blk) + size_t(blk)] = -1.0f;
        }
      }
    }
  }

  for (uint q0 = 0u; q0 < p.L; q0 += 8u) {
    const uint q_cnt = metal::min(8u, p.L - q0);
    if (cache_q) {
      const uint stride_h = q_cnt * 32u;
      const uint total_v4 = p.h_idx * stride_h;
      for (uint idx = tid; idx < total_v4; idx += 128u) {
        const uint h_ld = idx / stride_h;
        const uint rem = idx - h_ld * stride_h;
        const uint qi_loc = rem >> 5u;
        const uint l_ld = rem & 31u;
        const device OxilActT* qp =
            q_rot + (size_t(h_ld) * size_t(p.L) + size_t(q0 + qi_loc)) * 128u + size_t(l_ld) * 4u;
        q_s[idx] = vec<OxilActT, 4>(qp[0], qp[1], qp[2], qp[3]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (any_v) {
      for (uint qi_loc = 0u; qi_loc < q_cnt; ++qi_loc) {
        const uint qi = q0 + qi_loc;
        const uint complete = metal::min((p.past_len + qi + 1u) / p.compress, p.n_blk);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (uint h = 0u; h < p.h_idx; ++h) {
          float4 qf;
          if (cache_q) {
            const vec<OxilActT, 4> qr = q_s[(h * q_cnt + qi_loc) * 32u + lane];
            qf = float4(act_ld(qr[0]), act_ld(qr[1]), act_ld(qr[2]), act_ld(qr[3]));
          } else {
            const device OxilActT* qp =
                q_rot + (size_t(h) * size_t(p.L) + size_t(qi)) * 128u + size_t(lane) * 4u;
            qf = float4(act_ld(qp[0]), act_ld(qp[1]), act_ld(qp[2]), act_ld(qp[3]));
          }
          const float d0 = simd_sum(metal::dot(qf, kv[0]));
          const float d1 = simd_sum(metal::dot(qf, kv[1]));
          const float d2 = simd_sum(metal::dot(qf, kv[2]));
          const float d3 = simd_sum(metal::dot(qf, kv[3]));
          if (d0 > 0.0f) t0 += d0;
          if (d1 > 0.0f) t1 += d1;
          if (d2 > 0.0f) t2 += d2;
          if (d3 > 0.0f) t3 += d3;
        }
        if (lane == 0u) {
          const float ts[4] = {t0, t1, t2, t3};
#pragma unroll
          for (uint j = 0u; j < 4u; ++j) {
            if (v[j]) {
              const uint blk = b0 + j;
              scores[size_t(qi) * size_t(p.n_blk) + size_t(blk)] =
                  (blk < complete) ? (ts[j] * p.inv_sqrt_d) : -1.0f;
            }
          }
        }
      }
    }
    if (cache_q && q0 + 8u < p.L) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// MMA 8x8 QSA block scoring (`D_IDX = 128`, `L >= 3`, `H <= 4`): 32 blocks/TG (8/SG), zero simd_sum!
// Grid: {ceil(n_blk / 32), 1, 1}, TG: {128, 1, 1} (4 SGs, 12 KB SRAM).
kernel void oxil_q4_qsa_score_blocks_mma(
    const device OxilActT* q_rot [[buffer(0)]],
    const device OxilActT* k_pool [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant Q4QsaSelectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D = 128u;
  alignas(16) threadgroup OxilQsaSelMmaT k_s[4u * 8u * D];
  alignas(16) threadgroup OxilQsaSelMmaT q_s[8u * D];
  alignas(16) threadgroup float tmp_s[4u * 64u];
  alignas(16) threadgroup float acc_s[4u * 64u];

  const uint complete_max = (p.past_len + p.L) / p.compress;
  const uint b_sg = tgp.x * 32u + sg * 8u;
  threadgroup OxilQsaSelMmaT* my_ks = k_s + sg * (8u * D);
  threadgroup float* my_tmp = tmp_s + sg * 64u;
  threadgroup float* my_acc = acc_s + sg * 64u;

  bool any_v = false;
  for (uint j = 0u; j < 8u; ++j) {
    const uint blk = b_sg + j;
    const bool valid = (blk < p.n_blk && blk < complete_max);
    if (valid) {
      any_v = true;
      const device OxilActT* kp = k_pool + size_t(blk) * D + size_t(lane) * 4u;
      threadgroup OxilQsaSelMmaT* dst = my_ks + j * D + lane * 4u;
#if OXIL_QSA_SEL_MATCH
      *reinterpret_cast<threadgroup uint2*>(dst) = *reinterpret_cast<const device uint2*>(kp);
#else
      dst[0] = qsa_sel_st(act_ld(kp[0])); dst[1] = qsa_sel_st(act_ld(kp[1]));
      dst[2] = qsa_sel_st(act_ld(kp[2])); dst[3] = qsa_sel_st(act_ld(kp[3]));
#endif
    } else {
      threadgroup vec<OxilQsaSelMmaT, 4>* d4 =
          reinterpret_cast<threadgroup vec<OxilQsaSelMmaT, 4>*>(my_ks + j * D + lane * 4u);
      *d4 = vec<OxilQsaSelMmaT, 4>(OxilQsaSelMmaT(0.0f));
      if (blk < p.n_blk && lane == 0u) {
        for (uint qi = 0u; qi < p.L; ++qi) {
          scores[size_t(qi) * size_t(p.n_blk) + size_t(blk)] = -1.0f;
        }
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint q0 = 0u; q0 < p.L; q0 += 8u) {
    const uint q_cnt = metal::min(8u, p.L - q0);
    my_acc[lane] = 0.0f;
    my_acc[lane + 32u] = 0.0f;
    for (uint h = 0u; h < p.h_idx; ++h) {
      // Cooperatively stage q_rot[h, q0..q0+7, 0..127] (256 vec4s -> 2 per thread).
      for (uint idx = tid; idx < 256u; idx += 128u) {
        const uint qi_loc = idx >> 5u;
        const uint l_ld = idx & 31u;
        threadgroup OxilQsaSelMmaT* dst = q_s + qi_loc * D + l_ld * 4u;
        if (qi_loc < q_cnt) {
          const device OxilActT* qp =
              q_rot + (size_t(h) * size_t(p.L) + size_t(q0 + qi_loc)) * D + size_t(l_ld) * 4u;
#if OXIL_QSA_SEL_MATCH
          *reinterpret_cast<threadgroup uint2*>(dst) = *reinterpret_cast<const device uint2*>(qp);
#else
          dst[0] = qsa_sel_st(act_ld(qp[0])); dst[1] = qsa_sel_st(act_ld(qp[1]));
          dst[2] = qsa_sel_st(act_ld(qp[2])); dst[3] = qsa_sel_st(act_ld(qp[3]));
#endif
        } else {
          *reinterpret_cast<threadgroup vec<OxilQsaSelMmaT, 4>*>(dst) =
              vec<OxilQsaSelMmaT, 4>(OxilQsaSelMmaT(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (any_v) {
        simdgroup_float8x8 dmat = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
          OxilQsaSelSgm qm, km;
          simdgroup_load(qm, q_s + c * 8u, D);
          simdgroup_load(km, my_ks + c * 8u, D, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(dmat, qm, km, dmat);
        }
        simdgroup_store(dmat, my_tmp, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float v0 = my_tmp[lane];
        const float v1 = my_tmp[lane + 32u];
        if (v0 > 0.0f) my_acc[lane] += v0;
        if (v1 > 0.0f) my_acc[lane + 32u] += v1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (any_v) {
      for (uint pass = 0u; pass < 2u; ++pass) {
        const uint e = lane + pass * 32u;
        const uint qi_loc = e >> 3u;
        const uint j = e & 7u;
        const uint blk = b_sg + j;
        if (qi_loc < q_cnt && blk < p.n_blk && blk < complete_max) {
          const uint qi = q0 + qi_loc;
          const uint complete = metal::min((p.past_len + qi + 1u) / p.compress, p.n_blk);
          scores[size_t(qi) * size_t(p.n_blk) + size_t(blk)] =
              (blk < complete) ? (my_acc[e] * p.inv_sqrt_d) : -1.0f;
        }
      }
    }
  }
}

// RoPE-aware 2-level Quest super-page scoring (`L <= 16`, `D_IDX = 128`), SRAM-cached `q_rot` + `sqrt(q0^2+q1^2)`.
// Grid: {ceil(n_pages_total / 4), 1, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_qsa_score_pages(
    const device OxilActT* q_rot [[buffer(0)]],
    const device OxilActT* page_bounds [[buffer(1)]],
    device float* page_scores [[buffer(2)]],
    constant Q4QsaSelectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const bool cache_q = (p.h_idx <= 4u);
  threadgroup OxilActT q_s[4u * 4u * 128u];
  threadgroup float qr_s[4u * 4u * 32u];

  const uint page = tgp.x * 4u + sg;
  const uint complete_max = (p.past_len + p.L) / p.compress;
  const uint active_max = (complete_max + p.page_blk - 1u) / p.page_blk;
  const bool valid_p = (page < p.n_pages_total);
  const bool active_p_any = valid_p && (page < active_max);
  if (valid_p && !active_p_any && lane == 0u) {
    for (uint qi = 0u; qi < p.L; ++qi) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = -1.0f;
  }
  const bool has_b = active_p_any && (page < p.valid_pages);
  float mn0 = 0.0f, mn1 = 0.0f, mn2 = 0.0f, mn3 = 0.0f;
  float mx0 = 0.0f, mx1 = 0.0f, mx2 = 0.0f, mx3 = 0.0f, rmax = 0.0f;
  if (has_b) {
    const device OxilActT* bp = page_bounds + size_t(page) * 288u;
    mn0 = act_ld(bp[lane]); mn1 = act_ld(bp[lane + 32u]);
    mn2 = act_ld(bp[lane + 64u]); mn3 = act_ld(bp[lane + 96u]);
    mx0 = act_ld(bp[128u + lane]); mx1 = act_ld(bp[160u + lane]);
    mx2 = act_ld(bp[192u + lane]); mx3 = act_ld(bp[224u + lane]);
    rmax = act_ld(bp[256u + lane]);
  }
  for (uint q0_b = 0u; q0_b < p.L; q0_b += 4u) {
    const uint q_cnt = metal::min(4u, p.L - q0_b);
    if (cache_q) {
      const uint stride_h = q_cnt * 32u;
      const uint tot = p.h_idx * stride_h;
      for (uint idx = tid; idx < tot; idx += 128u) {
        const uint h_ld = idx / stride_h, rem = idx - h_ld * stride_h;
        const uint ql = rem >> 5u, dl = rem & 31u;
        const device OxilActT* qp = q_rot + (size_t(h_ld) * size_t(p.L) + size_t(q0_b + ql)) * 128u;
        const OxilActT a0 = qp[dl], a1 = qp[dl + 32u], a2 = qp[dl + 64u], a3 = qp[dl + 96u];
        q_s[idx * 4u + 0u] = a0; q_s[idx * 4u + 1u] = a1; q_s[idx * 4u + 2u] = a2; q_s[idx * 4u + 3u] = a3;
        const float f0 = act_ld(a0), f1 = act_ld(a1);
        qr_s[idx] = metal::sqrt(f0 * f0 + f1 * f1);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active_p_any) {
      for (uint ql = 0u; ql < q_cnt; ++ql) {
        const uint qi = q0_b + ql;
        const uint complete = (p.past_len + qi + 1u) / p.compress;
        const uint active_p = (complete + p.page_blk - 1u) / p.page_blk;
        const uint full_p = complete / p.page_blk;
        if (page >= active_p) {
          if (lane == 0u) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = -1.0f;
          continue;
        }
        if (page >= full_p || !has_b) {
          if (lane == 0u) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = as_type<float>(0x7F7FFFFFu);
          continue;
        }
        float total = 0.0f;
        for (uint h = 0u; h < p.h_idx; ++h) {
          float q0, q1, q2, q3, qr;
          if (cache_q) {
            const uint si = (h * q_cnt + ql) * 32u + lane;
            q0 = act_ld(q_s[si * 4u + 0u]); q1 = act_ld(q_s[si * 4u + 1u]);
            q2 = act_ld(q_s[si * 4u + 2u]); q3 = act_ld(q_s[si * 4u + 3u]);
            qr = qr_s[si];
          } else {
            const device OxilActT* qp = q_rot + (size_t(h) * size_t(p.L) + size_t(qi)) * 128u;
            q0 = act_ld(qp[lane]); q1 = act_ld(qp[lane + 32u]);
            q2 = act_ld(qp[lane + 64u]); q3 = act_ld(qp[lane + 96u]);
            qr = metal::sqrt(q0 * q0 + q1 * q1);
          }
          const float box_r = metal::max(q0 * mn0, q0 * mx0) + metal::max(q1 * mn1, q1 * mx1);
          const float dot = simd_sum(metal::min(box_r, qr * rmax)
              + metal::max(q2 * mn2, q2 * mx2) + metal::max(q3 * mn3, q3 * mx3));
          if (dot > 0.0f) total += dot;
        }
        if (lane == 0u) page_scores[size_t(qi) * size_t(p.n_pages_total) + size_t(page)] = total * p.inv_sqrt_d;
      }
    }
    if (cache_q && q0_b + 4u < p.L) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Scores candidate blocks inside top Quest pages -> writes `cand_scores [L, n_cand]`.
// 16 candidates/TG (4/SG), SRAM-cached `q_rot[0..h_idx)[qi]` (<= 2 KB).
// Grid: {ceil(n_cand / 16), L, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_qsa_score_cand(
    const device OxilActT* q_rot [[buffer(0)]],
    const device OxilActT* k_pool [[buffer(1)]],
    const device int* page_ids [[buffer(2)]],
    device float* cand_scores [[buffer(3)]],
    constant Q4QsaSelectParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint qi = tgp.y;
  threadgroup vec<OxilActT, 4> q_s[8u * 32u];
  if (qi < p.L) {
    const uint total_v4 = p.h_idx * 32u;
    for (uint idx = tid; idx < total_v4; idx += 128u) {
      const uint h = idx >> 5u;
      const uint lv = idx & 31u;
      const device OxilActT* qp =
          q_rot + (size_t(h) * size_t(p.L) + size_t(qi)) * 128u + size_t(lv) * 4u;
      q_s[idx] = vec<OxilActT, 4>(qp[0], qp[1], qp[2], qp[3]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (qi >= p.L) return;

  const uint n_cand = p.k_pages * p.page_blk;
  const uint c0 = tgp.x * 16u + sg * 4u;
  if (c0 >= n_cand) return;
  const uint complete = metal::min((p.past_len + qi + 1u) / p.compress, p.n_blk);

  bool v[4];
  float4 kv[4];
  bool any_v = false;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const uint cand = c0 + j;
    v[j] = false;
    kv[j] = float4(0.0f);
    if (cand < n_cand) {
      const int pid = page_ids[size_t(qi) * size_t(p.k_pages) + size_t(cand / p.page_blk)];
      if (pid >= 0) {
        const uint blk = uint(pid) * p.page_blk + (cand % p.page_blk);
        if (blk < complete) {
          const device OxilActT* kp = k_pool + size_t(blk) * 128u + size_t(lane) * 4u;
          kv[j] = float4(act_ld(kp[0]), act_ld(kp[1]), act_ld(kp[2]), act_ld(kp[3]));
          v[j] = true;
          any_v = true;
        }
      }
      if (!v[j] && lane == 0u) {
        cand_scores[size_t(qi) * size_t(n_cand) + size_t(cand)] = -1.0f;
      }
    }
  }
  if (!any_v) return;

  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (uint h = 0u; h < p.h_idx; ++h) {
    const vec<OxilActT, 4> qr = q_s[h * 32u + lane];
    const float4 qf = float4(act_ld(qr[0]), act_ld(qr[1]), act_ld(qr[2]), act_ld(qr[3]));
    const float d0 = simd_sum(metal::dot(qf, kv[0]));
    const float d1 = simd_sum(metal::dot(qf, kv[1]));
    const float d2 = simd_sum(metal::dot(qf, kv[2]));
    const float d3 = simd_sum(metal::dot(qf, kv[3]));
    if (d0 > 0.0f) t0 += d0;
    if (d1 > 0.0f) t1 += d1;
    if (d2 > 0.0f) t2 += d2;
    if (d3 > 0.0f) t3 += d3;
  }
  if (lane == 0u) {
    const float ts[4] = {t0, t1, t2, t3};
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      if (v[j]) {
        cand_scores[size_t(qi) * size_t(n_cand) + size_t(c0 + j)] = ts[j] * p.inv_sqrt_d;
      }
    }
  }
}

// 11-bit parallel-scan radix Top-K (`k_sel <= 1024`), emitting strictly ascending int32 indices.
// Uses parallel 16-SG `simd_prefix_inclusive_sum` + register-shuffle bitonic sort (14 vs 55 barriers!).
// Grid: {1, L, 1}, TG: {512, 1, 1}.
kernel void oxil_q4_qsa_select_topk(
    const device float* scores [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    const device int* page_ids [[buffer(2)]],
    constant Q4QsaSelectParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint TG = 512u;
  const uint qi = tgp.y;
  const uint n_items = p.n_blk;
  const uint k_sel = p.k_sel;
  const bool do_remap = (p.k_pages > 0u);
  const uint active = do_remap ? n_items : metal::min((p.past_len + qi + 1u) / p.compress, n_items);
  device int* out_row = out_ids + size_t(qi) * size_t(k_sel);

  const device float* row_s = scores + size_t(qi) * size_t(n_items);
  if (active <= k_sel) {
    for (uint i = tid; i < k_sel; i += TG) {
      int id = (i < active && row_s[i] >= 0.0f) ? int(i) : -1;
      if (do_remap && id >= 0) {
        const int pid = page_ids[size_t(qi) * size_t(p.k_pages) + size_t(i / p.page_blk)];
        id = (pid >= 0) ? (pid * int(p.page_blk) + int(i % p.page_blk)) : -1;
      }
      out_row[i] = id;
    }
    return;
  }

  threadgroup atomic_uint hist2k[2048];
  threadgroup uint sg_tot[16];
  threadgroup uint sg_base[16];
  threadgroup uint st[4];
  threadgroup uint gt_idx[1024];
  threadgroup uint eq_idx[512];
  threadgroup uint eq_key[512];

  for (uint i = tid; i < 2048u; i += TG) atomic_store_explicit(&hist2k[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < active; e += TG) {
    const float sc = row_s[e];
    const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
    if (k != 0u) atomic_fetch_add_explicit(&hist2k[k >> 21u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel descending prefix sum over 2048 bins (4 bins/thread across 512 threads).
  {
    const uint b0 = 2047u - tid * 4u;
    const uint c0 = atomic_load_explicit(&hist2k[b0], memory_order_relaxed);
    const uint c1 = atomic_load_explicit(&hist2k[b0 - 1u], memory_order_relaxed);
    const uint c2 = atomic_load_explicit(&hist2k[b0 - 2u], memory_order_relaxed);
    const uint c3 = atomic_load_explicit(&hist2k[b0 - 3u], memory_order_relaxed);
    const uint s = c0 + c1 + c2 + c3;
    const uint sg_pref = simd_prefix_inclusive_sum(s);
    if (lane == 31u) sg_tot[sg] = sg_pref;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
      const uint ex = simd_prefix_exclusive_sum(v);
      if (lane < 16u) sg_base[lane] = ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint before = sg_base[sg] + (sg_pref - s);
    if (before < k_sel && before + s >= k_sel) {
      const uint cs[4] = {c0, c1, c2, c3};
      uint acc = before;
      for (uint j = 0u; j < 4u; ++j) {
        if (acc + cs[j] >= k_sel) {
          st[0] = b0 - j;
          st[1] = acc;
          st[2] = cs[j];
          break;
        }
        acc += cs[j];
      }
    } else if (tid == 511u && before + s < k_sel) {
      st[0] = 0u;
      st[1] = before + s;
      st[2] = c3;
    }
    if (tid == 0u) {
      atomic_store_explicit(&hist2k[0], 0u, memory_order_relaxed);
      atomic_store_explicit(&hist2k[1], 0u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint hi_bin = st[0];
  const uint raw_eq_cnt = st[2];
  for (uint e = tid; e < active; e += TG) {
    const float sc = row_s[e];
    const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
    if (k == 0u) continue;
    const uint b = k >> 21u;
    if (b > hi_bin) {
      const uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
      if (pos < k_sel && pos < 1024u) gt_idx[pos] = e;
    } else if (b == hi_bin && raw_eq_cnt <= 512u) {
      const uint pos = atomic_fetch_add_explicit(&hist2k[1], 1u, memory_order_relaxed);
      if (pos < 512u) { eq_idx[pos] = e; eq_key[pos] = k; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint real_gt = metal::min(atomic_load_explicit(&hist2k[0], memory_order_relaxed), k_sel);
  const uint need = k_sel - real_gt;
  if (need > 0u && raw_eq_cnt <= 512u) {
    const uint real_eq = metal::min(atomic_load_explicit(&hist2k[1], memory_order_relaxed), 512u);
    if (tid == 0u) { st[0] = hi_bin << 21u; st[1] = need; st[2] = real_eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint shifts[3] = {14u, 8u, 0u};
    const uint widths[3] = {7u, 6u, 8u};
    for (int pass = 0; pass < 3; ++pass) {
      const uint sh = shifts[pass];
      const uint nbins = 1u << widths[pass];
      const uint bmask = nbins - 1u;
      const uint pmask = ~0u << (sh + widths[pass]);
      const uint pref = st[0];
      const uint rem = st[1];
      if (tid < nbins) atomic_store_explicit(&hist2k[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < real_eq) {
        const uint kv = eq_key[tid];
        if ((kv & pmask) == pref) atomic_fetch_add_explicit(&hist2k[(kv >> sh) & bmask], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint c = (tid < nbins) ? atomic_load_explicit(&hist2k[nbins - 1u - tid], memory_order_relaxed) : 0u;
      const uint sg_pref = simd_prefix_inclusive_sum(c);
      if (lane == 31u) sg_tot[sg] = sg_pref;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
        const uint ex = simd_prefix_exclusive_sum(v);
        if (lane < 16u) sg_base[lane] = ex;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint before = sg_base[sg] + (sg_pref - c);
      if (tid < nbins && before < rem && before + c >= rem) {
        st[0] = pref | ((nbins - 1u - tid) << sh);
        st[1] = rem - before;
        st[2] = c;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thresh32 = st[0];
    const uint tie_keep = st[1];
    const uint tie_cnt = st[2];
    const bool take_all_ties = (tie_cnt <= tie_keep);
    if (tid == 0u) atomic_store_explicit(&hist2k[0], real_gt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint my_kv = (tid < real_eq) ? eq_key[tid] : 0u;
    const uint my_ei = (tid < real_eq) ? eq_idx[tid] : 0u;
    if (tid < real_eq && (my_kv > thresh32 || (take_all_ties && my_kv == thresh32))) {
      const uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
      if (pos < k_sel && pos < 1024u) gt_idx[pos] = my_ei;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!take_all_ties && tie_keep > 0u) {
      // Exact O(log^2(512)) descending tie-break (larger index wins, zero O(n^2) loop!).
      const uint cur_gt = metal::min(atomic_load_explicit(&hist2k[0], memory_order_relaxed), k_sel);
      uint val = (tid < real_eq && my_kv == thresh32) ? (0xFFFFFFFEu - my_ei) : 0xFFFFFFFFu;
      for (uint size = 2u; size <= 32u; size <<= 1u) {
        const bool dir = ((tid & size) == 0u);
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
          const uint other = simd_shuffle_xor(val, ushort(stride));
          const bool want_min = (dir == ((lane & stride) == 0u));
          val = want_min ? metal::min(val, other) : metal::max(val, other);
        }
      }
      eq_key[tid] = val;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint size = 64u; size <= 512u; size <<= 1u) {
        const bool dir = ((tid & size) == 0u);
        for (uint stride = size >> 1u; stride >= 32u; stride >>= 1u) {
          const uint partner = tid ^ stride;
          if (partner > tid) {
            const uint a = eq_key[tid], b = eq_key[partner];
            if ((a > b) == dir) { eq_key[tid] = b; eq_key[partner] = a; }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        val = eq_key[tid];
        for (uint stride = 16u; stride > 0u; stride >>= 1u) {
          const uint other = simd_shuffle_xor(val, ushort(stride));
          const bool want_min = (dir == ((lane & stride) == 0u));
          val = want_min ? metal::min(val, other) : metal::max(val, other);
        }
        if (size < 512u) {
          eq_key[tid] = val;
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      const uint rem_ties = metal::min(tie_keep, k_sel - cur_gt);
      if (tid < rem_ties && val != 0xFFFFFFFFu && cur_gt + tid < 1024u) {
        gt_idx[cur_gt + tid] = 0xFFFFFFFEu - val;
      }
      if (tid == 0u) atomic_store_explicit(&hist2k[0], cur_gt + rem_ties, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else if (need > 0u) {
    // Exact global 3-pass radix refinement when >2048 items share the boundary 11-bit bin (131K..1M ctx).
    if (tid == 0u) { st[0] = hi_bin << 21u; st[1] = need; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint shifts[3] = {14u, 8u, 0u};
    const uint widths[3] = {7u, 6u, 8u};
    for (int pass = 0; pass < 3; ++pass) {
      const uint sh = shifts[pass], nbins = 1u << widths[pass], bmask = nbins - 1u;
      const uint pmask = ~0u << (sh + widths[pass]);
      const uint pref = st[0];
      const uint rem = st[1];
      if (tid < nbins) atomic_store_explicit(&hist2k[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint e = tid; e < active; e += TG) {
        const float sc = row_s[e];
        const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
        if (k != 0u && (k & pmask) == pref) {
          atomic_fetch_add_explicit(&hist2k[(k >> sh) & bmask], 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint c = (tid < nbins) ? atomic_load_explicit(&hist2k[nbins - 1u - tid], memory_order_relaxed) : 0u;
      const uint sg_pref = simd_prefix_inclusive_sum(c);
      if (lane == 31u) sg_tot[sg] = sg_pref;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
        const uint ex = simd_prefix_exclusive_sum(v);
        if (lane < 16u) sg_base[lane] = ex;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint before = sg_base[sg] + (sg_pref - c);
      if (tid < nbins && before < rem && before + c >= rem) {
        st[0] = pref | ((nbins - 1u - tid) << sh);
        st[1] = rem - before;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint thresh32 = st[0];
    if (tid == 0u) atomic_store_explicit(&hist2k[0], real_gt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < active; e += TG) {
      const float sc = row_s[e];
      const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
      if (k != 0u && (k >> 21u) == hi_bin && k > thresh32) {
        const uint pos = atomic_fetch_add_explicit(&hist2k[0], 1u, memory_order_relaxed);
        if (pos < k_sel && pos < 1024u) gt_idx[pos] = e;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cur_cnt = metal::min(atomic_load_explicit(&hist2k[0], memory_order_relaxed), k_sel);
    if (cur_cnt < k_sel) {
      uint chunk_end = active;
      while (cur_cnt < k_sel && chunk_end > 0u) {
        const uint rem = k_sel - cur_cnt;
        const uint chunk_lo = (chunk_end > TG) ? (chunk_end - TG) : 0u;
        const uint e = chunk_end - 1u - tid;
        uint hit = 0u;
        if (tid < (chunk_end - chunk_lo)) {
          const float sc = row_s[e];
          const uint k = !(sc >= 0.0f) ? 0u : ((sc == 0.0f) ? 1u : ((as_type<uint>(sc) << 1u) | 1u));
          if (k != 0u && k == thresh32) hit = 1u;
        }
        const uint sg_pref = simd_prefix_inclusive_sum(hit);
        if (lane == 31u) sg_tot[sg] = sg_pref;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
          const uint v = (lane < 16u) ? sg_tot[lane] : 0u;
          const uint ex = simd_prefix_exclusive_sum(v);
          if (lane < 16u) sg_base[lane] = ex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint rank = sg_base[sg] + (sg_pref - hit);
        if (hit != 0u && rank < rem && cur_cnt + rank < 1024u) {
          gt_idx[cur_cnt + rank] = e;
        }
        const uint chunk_hits = sg_base[15] + sg_tot[15];
        cur_cnt += metal::min(chunk_hits, rem);
        chunk_end = chunk_lo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (tid == 0u) atomic_store_explicit(&hist2k[0], cur_cnt, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint picked = metal::min(atomic_load_explicit(&hist2k[0], memory_order_relaxed), k_sel);
  if (picked <= 512u) {
    // Fast 512-element register-shuffle + SRAM bitonic sort (14 barriers vs 55!).
    uint val = (tid < picked) ? gt_idx[tid] : 0xFFFFFFFFu;
    for (uint size = 2u; size <= 32u; size <<= 1u) {
      const bool dir = ((tid & size) == 0u);
      for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
        const uint other = simd_shuffle_xor(val, ushort(stride));
        const bool want_min = (dir == ((lane & stride) == 0u));
        val = want_min ? metal::min(val, other) : metal::max(val, other);
      }
    }
    gt_idx[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint size = 64u; size <= 512u; size <<= 1u) {
      const bool dir = ((tid & size) == 0u);
      for (uint stride = size >> 1u; stride >= 32u; stride >>= 1u) {
        const uint partner = tid ^ stride;
        if (partner > tid) {
          const uint a = gt_idx[tid], b = gt_idx[partner];
          if ((a > b) == dir) { gt_idx[tid] = b; gt_idx[partner] = a; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      val = gt_idx[tid];
      for (uint stride = 16u; stride > 0u; stride >>= 1u) {
        const uint other = simd_shuffle_xor(val, ushort(stride));
        const bool want_min = (dir == ((lane & stride) == 0u));
        val = want_min ? metal::min(val, other) : metal::max(val, other);
      }
      if (size < 512u) {
        gt_idx[tid] = val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (tid < k_sel) {
      if (tid < picked) {
        int out_id = int(val);
        if (do_remap) {
          const int pid = page_ids[size_t(qi) * size_t(p.k_pages) + size_t(uint(out_id) / p.page_blk)];
          out_id = (pid >= 0) ? (pid * int(p.page_blk) + int(uint(out_id) % p.page_blk)) : -1;
        }
        out_row[tid] = out_id;
      } else {
        out_row[tid] = -1;
      }
    }
    if (tid + 512u < k_sel) out_row[tid + 512u] = -1;
  } else {
    // 1024-element fallback (when quest_page_topk > 512).
    if (tid + 512u >= picked) gt_idx[tid + 512u] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint size = 2u; size <= 1024u; size <<= 1u) {
      for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
        for (uint pass = 0u; pass < 2u; ++pass) {
          const uint idx = tid + pass * 512u;
          const uint partner = idx ^ stride;
          if (partner > idx) {
            const bool dir = ((idx & size) == 0u);
            const uint a = gt_idx[idx], b = gt_idx[partner];
            if ((a > b) == dir) { gt_idx[idx] = b; gt_idx[partner] = a; }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    for (uint pass = 0u; pass < 2u; ++pass) {
      const uint idx = tid + pass * 512u;
      if (idx < k_sel) {
        if (idx < picked) {
          int out_id = int(gt_idx[idx]);
          if (do_remap) {
            const int pid = page_ids[size_t(qi) * size_t(p.k_pages) + size_t(uint(out_id) / p.page_blk)];
            out_id = (pid >= 0) ? (pid * int(p.page_blk) + int(uint(out_id) % p.page_blk)) : -1;
          }
          out_row[idx] = out_id;
        } else {
          out_row[idx] = -1;
        }
      }
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
