#include "kernels_fitq.hpp"
#include "kernels_fitq_common.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Stage 1: Exact FP32 softmax + FITQ §9.4 deterministic lowest-index top-k + SRAM deduplication
// of all `P = L * top_k <= 128` `(tok, slot, expert)` pairs in 1 TG with zero GPU-to-CPU sync.
const std::string kMoeTopkDedupSrc = R"(
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint L = uint(meta[0]);
  const uint NE = uint(meta[1]);
  const uint TOPK = uint(meta[2]);
  const uint NORM = uint(meta[3]);
  const uint P = L * TOPK;

  threadgroup uint tg_idx[128];
  threadgroup uint tg_uexp[128];
  threadgroup uint tg_ucnt[128];

  if (sg < L) {
    auto row = router_logits + size_t(sg) * size_t(NE);
    float lmax = -INFINITY;
    for (uint e = lane; e < NE; e += 32u) {
      lmax = metal::max(lmax, float(row[e]));
    }
    const float maxval = simd_max(lmax);

    float lsum = 0.0f;
    for (uint e = lane; e < NE; e += 32u) {
      lsum += metal::precise::exp(float(row[e]) - maxval);
    }
    const float inv_denom = 1.0f / simd_sum(lsum);

    uint sel_i[16];
    float sel_p[16];
    float total = 0.0f;
    for (uint j = 0u; j < TOPK; ++j) {
      float best = -INFINITY;
      uint best_i = 0xFFFFFFFFu;
      uint first_untaken = 0xFFFFFFFFu;
      for (uint e = lane; e < NE; e += 32u) {
        bool taken = false;
        for (uint k = 0u; k < j; ++k) {
          if (sel_i[k] == e) { taken = true; break; }
        }
        if (!taken) {
          if (e < first_untaken) first_untaken = e;
          const float prob = metal::precise::exp(float(row[e]) - maxval) * inv_denom;
          if (prob > best || (prob == best && e < best_i)) {
            best = prob;
            best_i = e;
          }
        }
      }
      const float gbest = simd_max(best);
      const uint gbest_i = simd_min((best == gbest) ? best_i : 0xFFFFFFFFu);
      const uint fallback_i = simd_min(first_untaken);
      sel_i[j] = (gbest_i < NE) ? gbest_i : ((fallback_i < NE) ? fallback_i : j);
      sel_p[j] = (gbest_i < NE) ? gbest : 0.0f;
      total += sel_p[j];
    }

    if (lane == 0u) {
      const float norm_inv = (NORM != 0u && total > 0.0f) ? (1.0f / total) : 1.0f;
      for (uint j = 0u; j < TOPK; ++j) {
        const uint p = sg * TOPK + j;
        indices[p] = sel_i[j];
        scores[p] = sel_p[j] * norm_inv;
        tg_idx[p] = sel_i[j];
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint u_total = 0u;
    for (uint p = 0u; p < P; ++p) {
      const uint tok = p / TOPK;
      const uint slot = p % TOPK;
      const uint exp_id = tg_idx[p];
      const uint packed_pair = (tok << 8u) | slot;
      bool found = false;
      for (uint u = 0u; u < u_total; ++u) {
        if (tg_uexp[u] == exp_id) {
          const uint c = tg_ucnt[u];
          uniq_pairs[u * 8u + c] = packed_pair;
          tg_ucnt[u] = c + 1u;
          found = true;
          break;
        }
      }
      if (!found) {
        tg_uexp[u_total] = exp_id;
        tg_ucnt[u_total] = 1u;
        uniq_pairs[u_total * 8u] = packed_pair;
        ++u_total;
      }
    }
    for (uint u = 0u; u < P; ++u) {
      uniq_exp[u] = (u < u_total) ? tg_uexp[u] : 0u;
      uniq_cnt[u] = (u < u_total) ? tg_ucnt[u] : 0u;
    }
  }
)";

// Register-resident, zero-spill quad-group MoE dot helpers compiled with `#pragma unroll`
// so `FitqGroupWords` stays 100% in scalar registers and `x_rot` is loaded once per tile.
// Dispatching `code` outside the tile loop eliminates mixed-code inner-loop branching while
// preserving the exact `(cg, cq)` accumulation order for 0-ULP `L=8 == L=1` parity.
const std::string kMoeHelpersHeader = fitq::kFitqCommonHeader + R"(
template <int C>
inline void fitq_moe_qg_1(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint n_col_groups,
    const device half4* x_h4, size_t x_row_v4, uint lane,
    const device float* rs_row, threadgroup float* smem_tok, uint loc_base) {
  constexpr uint W = uint(fitq_tile_words<C>());
  constexpr float CENTRE = fitq_centre_f32<C>();
  const size_t tr_base = size_t(tr) * size_t(k_tiles) * size_t(W);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint cg = 0u; cg < n_col_groups; ++cg) {
    const uint tile_off = cg << 5u;
    const uint gw = min(32u, k_tiles - tile_off);
    if (lane < gw) {
      const device uint4* grp_u4 =
          (const device uint4*)(w_exp + tr_base + size_t(tile_off) * size_t(W));
      FitqGroupWords fw;
      fitq_load_group_words<C>(grp_u4, gw, lane, g, fw);
      const size_t base_v4 = x_row_v4 + size_t(tile_off + lane) * 4u;
      #pragma unroll
      for (uint cq = 0u; cq < 4u; ++cq) {
        const float4 xv = float4(x_h4[base_v4 + size_t(cq)]);
        a0 += dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, cq))) - float4(CENTRE), xv);
        a1 += dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 4u + cq))) - float4(CENTRE), xv);
        a2 += dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 8u + cq))) - float4(CENTRE), xv);
        a3 += dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 12u + cq))) - float4(CENTRE), xv);
      }
    }
  }
  const float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
  if (lane == 0u) {
    smem_tok[loc_base] = s0 * rs_row[0];
    smem_tok[loc_base + 1u] = s1 * rs_row[1];
    smem_tok[loc_base + 2u] = s2 * rs_row[2];
    smem_tok[loc_base + 3u] = s3 * rs_row[3];
  }
}

template <int C>
inline void fitq_moe_qg_2(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint n_col_groups,
    const device half4* x_h4, size_t x_row0_v4, size_t x_row1_v4, uint lane,
    const device float* rs_row, threadgroup float* smem_tok0, threadgroup float* smem_tok1, uint loc_base) {
  constexpr uint W = uint(fitq_tile_words<C>());
  constexpr float CENTRE = fitq_centre_f32<C>();
  const size_t tr_base = size_t(tr) * size_t(k_tiles) * size_t(W);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  for (uint cg = 0u; cg < n_col_groups; ++cg) {
    const uint tile_off = cg << 5u;
    const uint gw = min(32u, k_tiles - tile_off);
    if (lane < gw) {
      const device uint4* grp_u4 =
          (const device uint4*)(w_exp + tr_base + size_t(tile_off) * size_t(W));
      FitqGroupWords fw;
      fitq_load_group_words<C>(grp_u4, gw, lane, g, fw);
      const size_t t_v4 = size_t(tile_off + lane) * 4u;
      #pragma unroll
      for (uint cq = 0u; cq < 4u; ++cq) {
        const float4 xv0 = float4(x_h4[x_row0_v4 + t_v4 + size_t(cq)]);
        const float4 xv1 = float4(x_h4[x_row1_v4 + t_v4 + size_t(cq)]);
        float4 wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, cq))) - float4(CENTRE);
        a0 += dot(wv, xv0); b0 += dot(wv, xv1);
        wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 4u + cq))) - float4(CENTRE);
        a1 += dot(wv, xv0); b1 += dot(wv, xv1);
        wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 8u + cq))) - float4(CENTRE);
        a2 += dot(wv, xv0); b2 += dot(wv, xv1);
        wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 12u + cq))) - float4(CENTRE);
        a3 += dot(wv, xv0); b3 += dot(wv, xv1);
      }
    }
  }
  const float sa0 = simd_sum(a0), sa1 = simd_sum(a1), sa2 = simd_sum(a2), sa3 = simd_sum(a3);
  const float sb0 = simd_sum(b0), sb1 = simd_sum(b1), sb2 = simd_sum(b2), sb3 = simd_sum(b3);
  if (lane == 0u) {
    const float r0 = rs_row[0], r1 = rs_row[1], r2 = rs_row[2], r3 = rs_row[3];
    smem_tok0[loc_base] = sa0 * r0;
    smem_tok0[loc_base + 1u] = sa1 * r1;
    smem_tok0[loc_base + 2u] = sa2 * r2;
    smem_tok0[loc_base + 3u] = sa3 * r3;
    smem_tok1[loc_base] = sb0 * r0;
    smem_tok1[loc_base + 1u] = sb1 * r1;
    smem_tok1[loc_base + 2u] = sb2 * r2;
    smem_tok1[loc_base + 3u] = sb3 * r3;
  }
}

template <int C, int MAX_CNT>
inline void fitq_moe_qg_run(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint n_col_groups,
    const device half4* x_h4, size_t x_stride_v4, thread const uint* x_rows, uint cnt, uint lane,
    const device float* rs_row, threadgroup float* smem, uint loc_base) {
  if constexpr (MAX_CNT == 1) {
    fitq_moe_qg_1<C>(
        w_exp, tr, g, k_tiles, n_col_groups, x_h4, size_t(x_rows[0]) * x_stride_v4,
        lane, rs_row, smem, loc_base);
  } else if (cnt == 1u) {
    fitq_moe_qg_1<C>(
        w_exp, tr, g, k_tiles, n_col_groups, x_h4, size_t(x_rows[0]) * x_stride_v4,
        lane, rs_row, smem, loc_base);
  } else {
    for (uint j = 0u; j < cnt; j += 2u) {
      if (j + 1u < cnt) {
        fitq_moe_qg_2<C>(
            w_exp, tr, g, k_tiles, n_col_groups, x_h4,
            size_t(x_rows[j]) * x_stride_v4, size_t(x_rows[j + 1u]) * x_stride_v4,
            lane, rs_row, smem + j * 128u, smem + (j + 1u) * 128u, loc_base);
      } else {
        fitq_moe_qg_1<C>(
            w_exp, tr, g, k_tiles, n_col_groups, x_h4,
            size_t(x_rows[j]) * x_stride_v4,
            lane, rs_row, smem + j * 128u, loc_base);
      }
    }
  }
}

template <int IS_MIXED, int CODE, int MAX_CNT>
inline void fitq_moe_qg_dispatch(
    int code, const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint n_col_groups,
    const device half4* x_h4, size_t x_stride_v4, thread const uint* x_rows, uint cnt, uint lane,
    const device float* rs_row, threadgroup float* smem, uint loc_base) {
  if constexpr (IS_MIXED == 0) {
    fitq_moe_qg_run<CODE, MAX_CNT>(
        w_exp, tr, g, k_tiles, n_col_groups, x_h4, x_stride_v4, x_rows, cnt, lane, rs_row, smem, loc_base);
  } else {
    switch (code) {
      case 0: fitq_moe_qg_run<0, MAX_CNT>(w_exp, tr, g, k_tiles, n_col_groups, x_h4, x_stride_v4, x_rows, cnt, lane, rs_row, smem, loc_base); break;
      case 1: fitq_moe_qg_run<1, MAX_CNT>(w_exp, tr, g, k_tiles, n_col_groups, x_h4, x_stride_v4, x_rows, cnt, lane, rs_row, smem, loc_base); break;
      case 2: fitq_moe_qg_run<2, MAX_CNT>(w_exp, tr, g, k_tiles, n_col_groups, x_h4, x_stride_v4, x_rows, cnt, lane, rs_row, smem, loc_base); break;
      case 3: fitq_moe_qg_run<3, MAX_CNT>(w_exp, tr, g, k_tiles, n_col_groups, x_h4, x_stride_v4, x_rows, cnt, lane, rs_row, smem, loc_base); break;
      case 4: fitq_moe_qg_run<4, MAX_CNT>(w_exp, tr, g, k_tiles, n_col_groups, x_h4, x_stride_v4, x_rows, cnt, lane, rs_row, smem, loc_base); break;
      case 5: fitq_moe_qg_run<5, MAX_CNT>(w_exp, tr, g, k_tiles, n_col_groups, x_h4, x_stride_v4, x_rows, cnt, lane, rs_row, smem, loc_base); break;
      case 6: fitq_moe_qg_run<6, MAX_CNT>(w_exp, tr, g, k_tiles, n_col_groups, x_h4, x_stride_v4, x_rows, cnt, lane, rs_row, smem, loc_base); break;
      default: fitq_moe_qg_run<7, MAX_CNT>(w_exp, tr, g, k_tiles, n_col_groups, x_h4, x_stride_v4, x_rows, cnt, lane, rs_row, smem, loc_base); break;
    }
  }
}
)";

// Stage 3: Deduplicated routed `gate_up + FWHT + osign + SwiGLU` reading each unique expert ONCE
// across all `cnt` (1..8) matching tokens. 8 SGs/TG (256 threads): SGs 0..3 compute `gate` while
// SGs 4..7 compute `up` in parallel, with `MAX_CNT = 1` (1 KB SRAM) for `L = 1` and 0-ULP `L=8 == L=1`.
const std::string kMoeGateUpSwigluSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint blk = threadgroup_position_in_grid.y;
  const uint u = threadgroup_position_in_grid.z;

  const uint raw_cnt = uniq_cnt[u];
  if (raw_cnt == 0u) return;
  const uint cnt = (MAX_CNT == 1) ? 1u : min(raw_cnt, uint(MAX_CNT));

  const uint K = uint(meta[0]);
  const uint NI = uint(meta[1]);
  const uint TOPK = uint(meta[2]);
  const int rot_out = meta[3];
  const uint BLK = uint(meta[4]);
  const uint blk_row0 = blk * BLK;
  if (blk_row0 >= NI) return;

  const uint e = uniq_exp[u];
  uint x_rows[MAX_CNT];
  uint pair_idxs[MAX_CNT];
  for (uint j = 0u; j < cnt; ++j) {
    const uint packed = uniq_pairs[u * 8u + j];
    const uint tok = packed >> 8u;
    const uint slot = packed & 0xFFu;
    const uint pidx = tok * TOPK + slot;
    pair_idxs[j] = pidx;
    x_rows[j] = (SHARED_ISIGN != 0) ? tok : pidx;
  }

  const uint k_tiles = K >> 4u;
  const uint n_col_groups = (k_tiles + 31u) >> 5u;
  const int code = (IS_MIXED != 0) ? int(expert_codes[e]) : CODE;
  const uint W = (IS_MIXED != 0) ? uint(fitq_tile_words_dyn(code)) : uint(fitq_tile_words<CODE>());

  const size_t exp_word_base = (IS_MIXED != 0)
      ? size_t(word_offsets[e])
      : (size_t(e) * size_t((2u * NI) >> 4u) * size_t(k_tiles) * size_t(W));
  const device uint32_t* w_exp = words + exp_word_base;
  const device float* rs_exp = rscale + size_t(e) * size_t(2u * NI);
  auto os_exp = osign + size_t(e) * size_t((2u * NI + 31u) >> 5u);

  const device half4* x_h4 = (const device half4*)x_rot;
  const size_t x_stride_v4 = size_t(K >> 2u);

  threadgroup float smem_g[MAX_CNT * 128];
  threadgroup float smem_u[MAX_CNT * 128];

  const uint n_qgs = BLK >> 2u;
  const bool is_up = (sg >= 4u);
  const uint sub_sg = sg & 3u;
  const uint tr_base = is_up ? ((NI + blk_row0) >> 4u) : (blk_row0 >> 4u);
  const device float* rs_half = is_up ? (rs_exp + size_t(NI + blk_row0)) : (rs_exp + size_t(blk_row0));
  threadgroup float* smem_dst = is_up ? smem_u : smem_g;

  for (uint qg = sub_sg; qg < n_qgs; qg += 4u) {
    const uint tr = tr_base + (qg >> 2u);
    const uint g = qg & 3u;
    const uint loc = qg * 4u;
    fitq_moe_qg_dispatch<IS_MIXED, CODE, MAX_CNT>(
        code, w_exp, tr, g, k_tiles, n_col_groups, x_h4, x_stride_v4,
        x_rows, cnt, lane, rs_half + size_t(loc), smem_dst, loc);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Epilogue: register-only FWHT + osign + SwiGLU directly into `act[pair_idx, blk_row0..+BLK]`.
  const uint c_loc = lane * 4u;
  for (uint j = sg; j < cnt; j += 8u) {
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    if (c_loc < BLK) {
      const uint soff = j * 128u + c_loc;
      g0 = smem_g[soff]; g1 = smem_g[soff + 1u];
      g2 = smem_g[soff + 2u]; g3 = smem_g[soff + 3u];
      u0 = smem_u[soff]; u1 = smem_u[soff + 1u];
      u2 = smem_u[soff + 2u]; u3 = smem_u[soff + 3u];
    }
    fitq_fwht_simd_v4_dyn(rot_out, g0, g1, g2, g3, lane);
    fitq_fwht_simd_v4_dyn(rot_out, u0, u1, u2, u3, lane);
    if (c_loc < BLK) {
      if constexpr (HAS_OSIGN != 0) {
        if (rot_out > 1) {
          fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), g0, g1, g2, g3);
          fitq_apply_sign4(os_exp, size_t(NI + blk_row0 + c_loc), u0, u1, u2, u3);
        }
      }
      device T* dst = act + size_t(pair_idxs[j]) * size_t(NI) + size_t(blk_row0 + c_loc);
      const float g0_r = float(T(g0)), g1_r = float(T(g1)), g2_r = float(T(g2)), g3_r = float(T(g3));
      const float u0_r = float(T(u0)), u1_r = float(T(u1)), u2_r = float(T(u2)), u3_r = float(T(u3));
      dst[0] = T((g0_r * fitq_mlx_sigmoid<float>(g0_r)) * u0_r);
      dst[1] = T((g1_r * fitq_mlx_sigmoid<float>(g1_r)) * u1_r);
      dst[2] = T((g2_r * fitq_mlx_sigmoid<float>(g2_r)) * u2_r);
      dst[3] = T((g3_r * fitq_mlx_sigmoid<float>(g3_r)) * u3_r);
    }
  }
)";

// Stage 5: Deduplicated routed `down + FWHT + osign` reading each unique expert ONCE across `cnt`.
// 8 SGs/TG (256 threads), `MAX_CNT = 1` (0.5 KB SRAM) for `L = 1`, 0-ULP `L=8 == L=1` parity.
const std::string kMoeDownSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint blk = threadgroup_position_in_grid.y;
  const uint u = threadgroup_position_in_grid.z;

  const uint raw_cnt = uniq_cnt[u];
  if (raw_cnt == 0u) return;
  const uint cnt = (MAX_CNT == 1) ? 1u : min(raw_cnt, uint(MAX_CNT));

  const uint NI = uint(meta[0]);
  const uint N = uint(meta[1]);
  const uint TOPK = uint(meta[2]);
  const int rot_out = meta[3];
  const uint BLK = uint(meta[4]);
  const uint blk_row0 = blk * BLK;
  if (blk_row0 >= N) return;

  const uint e = uniq_exp[u];
  uint pair_idxs[MAX_CNT];
  for (uint j = 0u; j < cnt; ++j) {
    const uint packed = uniq_pairs[u * 8u + j];
    pair_idxs[j] = (packed >> 8u) * TOPK + (packed & 0xFFu);
  }

  const uint k_tiles = NI >> 4u;
  const uint n_col_groups = (k_tiles + 31u) >> 5u;
  const int code = (IS_MIXED != 0) ? int(expert_codes[e]) : CODE;
  const uint W = (IS_MIXED != 0) ? uint(fitq_tile_words_dyn(code)) : uint(fitq_tile_words<CODE>());

  const size_t exp_word_base = (IS_MIXED != 0)
      ? size_t(word_offsets[e])
      : (size_t(e) * size_t(N >> 4u) * size_t(k_tiles) * size_t(W));
  const device uint32_t* w_exp = words + exp_word_base;
  const device float* rs_exp = rscale + size_t(e) * size_t(N);
  auto os_exp = osign + size_t(e) * size_t((N + 31u) >> 5u);

  const device half4* a_h4 = (const device half4*)act_rot;
  const size_t a_stride_v4 = size_t(NI >> 2u);

  threadgroup float smem[MAX_CNT * 128];

  const uint n_qgs = BLK >> 2u;
  const uint tr_base_row = blk_row0 >> 4u;

  for (uint qg = sg; qg < n_qgs; qg += 8u) {
    const uint tr = tr_base_row + (qg >> 2u);
    const uint g = qg & 3u;
    const uint loc = qg * 4u;
    fitq_moe_qg_dispatch<IS_MIXED, CODE, MAX_CNT>(
        code, w_exp, tr, g, k_tiles, n_col_groups, a_h4, a_stride_v4,
        pair_idxs, cnt, lane, rs_exp + size_t(blk_row0 + loc), smem, loc);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint c_loc = lane * 4u;
  for (uint j = sg; j < cnt; j += 8u) {
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (c_loc < BLK) {
      const uint soff = j * 128u + c_loc;
      v0 = smem[soff]; v1 = smem[soff + 1u];
      v2 = smem[soff + 2u]; v3 = smem[soff + 3u];
    }
    fitq_fwht_simd_v4_dyn(rot_out, v0, v1, v2, v3, lane);
    if (c_loc < BLK) {
      if constexpr (HAS_OSIGN != 0) {
        if (rot_out > 1) {
          fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
        }
      }
      device float* dst = down_out + size_t(pair_idxs[j]) * size_t(N) + size_t(blk_row0 + c_loc);
      dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
    }
  }
)";

// Stage 6: Deterministic fixed-slot-order weighted combine + sigmoid-gated shared expert merge.
const std::string kMoeCombineSrc = R"(
  const uint h4 = thread_position_in_grid.x;
  const uint l = thread_position_in_grid.y;
  const uint N = uint(meta[0]);
  const uint TOPK = uint(meta[1]);
  const uint L = uint(meta[2]);
  const uint h = h4 * 4u;
  if (h >= N || l >= L) return;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint slot = 0u; slot < TOPK; ++slot) {
    const uint p = l * TOPK + slot;
    const float sc = scores[p];
    const device float* dp = down_out + size_t(p) * size_t(N) + size_t(h);
    a0 += dp[0] * sc;
    a1 += dp[1] * sc;
    a2 += dp[2] * sc;
    a3 += dp[3] * sc;
  }

  const float gate_raw = float(shared_gate_logit[l]);
  const float gate = fitq_mlx_sigmoid<float>(gate_raw);
  const device T* sh = shared_out + size_t(l) * size_t(N) + size_t(h);
  device T* dst = out + size_t(l) * size_t(N) + size_t(h);
  dst[0] = T(a0 + gate * float(sh[0]));
  dst[1] = T(a1 + gate * float(sh[1]));
  dst[2] = T(a2 + gate * float(sh[2]));
  dst[3] = T(a3 + gate * float(sh[3]));
)";

}  // namespace

std::unique_ptr<MlxArray> op_trellis_moe_routed_decode(
    const MlxArray& x,
    const MlxArray& router_logits,
    const MlxArray& shared_out,
    const MlxArray& shared_gate_logit,
    const MlxArray& gu_words,
    const MlxArray& gu_rscale,
    const MlxArray& gu_isign,
    const MlxArray& gu_osign,
    const MlxArray& gu_expert_codes,
    const MlxArray& gu_word_offsets,
    const MlxArray& dn_words,
    const MlxArray& dn_rscale,
    const MlxArray& dn_isign,
    const MlxArray& dn_osign,
    const MlxArray& dn_expert_codes,
    const MlxArray& dn_word_offsets,
    rust::Slice<const std::int32_t> spec) {
  static const auto k_topk = mx::fast::metal_kernel(
      "oxil_fitq_moe_topk_dedup",
      {"router_logits", "meta"},
      {"indices", "scores", "uniq_exp", "uniq_cnt", "uniq_pairs"},
      kMoeTopkDedupSrc,
      "using namespace metal;\n");
  static const auto k_gu = mx::fast::metal_kernel(
      "oxil_fitq_moe_gate_up_swiglu",
      {"x_rot", "uniq_exp", "uniq_cnt", "uniq_pairs", "words", "rscale", "osign",
       "expert_codes", "word_offsets", "meta"},
      {"act"},
      kMoeGateUpSwigluSrc,
      kMoeHelpersHeader);
  static const auto k_dn = mx::fast::metal_kernel(
      "oxil_fitq_moe_down",
      {"act_rot", "uniq_exp", "uniq_cnt", "uniq_pairs", "words", "rscale", "osign",
       "expert_codes", "word_offsets", "meta"},
      {"down_out"},
      kMoeDownSrc,
      kMoeHelpersHeader);
  static const auto k_comb = mx::fast::metal_kernel(
      "oxil_fitq_moe_combine",
      {"down_out", "scores", "shared_out", "shared_gate_logit", "meta"},
      {"out"},
      kMoeCombineSrc,
      fitq::kFitqCommonHeader);

  if (spec.size() < 20) {
    throw std::invalid_argument("op_trellis_moe_routed_decode expects 20 spec entries");
  }
  const int ne = int(spec[0]);
  const int top_k = int(spec[1]);
  const int norm_topk = int(spec[2]);
  const int k_dim = int(spec[3]);
  const int ni_dim = int(spec[4]);
  const int n_dim = int(spec[5]);
  const int gu_cid = int(spec[6]);
  const int gu_rot_in = int(spec[7]);
  const int gu_rot_out = int(spec[8]);
  const bool gu_has_isign = spec[9] != 0;
  const bool gu_shared_isign = spec[10] != 0;
  const bool gu_has_osign = spec[11] != 0;
  const int dn_cid = int(spec[12]);
  const int dn_rot_in = int(spec[13]);
  const int dn_rot_out = int(spec[14]);
  const bool dn_has_isign = spec[15] != 0;
  const bool dn_shared_isign = spec[16] != 0;
  const bool dn_has_osign = spec[17] != 0;
  const bool is_mixed_gu = spec[18] != 0;
  const bool is_mixed_dn = spec[19] != 0;

  if (!is_mixed_gu) (void)fitq::code_tile_words(gu_cid);
  if (!is_mixed_dn) (void)fitq::code_tile_words(dn_cid);

  if (x.inner.ndim() != 3 || x.inner.shape(0) != 1 || !fitq::is_float_dtype(x.inner.dtype())) {
    throw std::invalid_argument("op_trellis_moe_routed_decode expects x shape [1, 1..=8, K]");
  }
  const int seq_len = x.inner.shape(1);
  const mx::Dtype dt = x.inner.dtype();
  const int p_pairs = seq_len * top_k;
  if (seq_len < 1 || seq_len > 8 || top_k < 1 || top_k > 16 || top_k > ne || p_pairs > 128 ||
      x.inner.shape(2) != k_dim || ne <= 0 || k_dim <= 0 || ni_dim <= 0 || n_dim <= 0 ||
      (k_dim % 16) != 0 || (ni_dim % 16) != 0 || (n_dim % 16) != 0 ||
      !fitq::is_valid_rot_in(gu_rot_in) || !fitq::is_valid_rot_out(gu_rot_out) ||
      !fitq::is_valid_rot_in(dn_rot_in) || !fitq::is_valid_rot_out(dn_rot_out) ||
      (k_dim % gu_rot_in) != 0 || (ni_dim % gu_rot_out) != 0 ||
      (ni_dim % dn_rot_in) != 0 || (n_dim % dn_rot_out) != 0) {
    throw std::invalid_argument("op_trellis_moe_routed_decode: invalid shapes or rotation dims");
  }
  if (!fitq::is_float_dtype(router_logits.inner.dtype()) ||
      !fitq::is_float_dtype(shared_out.inner.dtype()) ||
      !fitq::is_float_dtype(shared_gate_logit.inner.dtype()) ||
      router_logits.inner.size() != static_cast<size_t>(seq_len) * static_cast<size_t>(ne) ||
      shared_out.inner.size() != static_cast<size_t>(seq_len) * static_cast<size_t>(n_dim) ||
      shared_gate_logit.inner.size() != static_cast<size_t>(seq_len)) {
    throw std::invalid_argument("op_trellis_moe_routed_decode: router/shared tensor dtype or size mismatch");
  }
  if (gu_rscale.inner.dtype() != mx::float32 ||
      gu_rscale.inner.size() != static_cast<size_t>(ne) * static_cast<size_t>(2 * ni_dim) ||
      dn_rscale.inner.dtype() != mx::float32 ||
      dn_rscale.inner.size() != static_cast<size_t>(ne) * static_cast<size_t>(n_dim)) {
    throw std::invalid_argument("op_trellis_moe_routed_decode: rscale shape/dtype mismatch");
  }
  const bool use_gu_is = gu_has_isign && (gu_rot_in > 1);
  const bool use_gu_os = gu_has_osign && (gu_rot_out > 1);
  const bool use_dn_is = dn_has_isign && (dn_rot_in > 1);
  const bool use_dn_os = dn_has_osign && (dn_rot_out > 1);

  if (use_gu_is) {
    const size_t exp_sz = (gu_shared_isign ? 1u : static_cast<size_t>(ne)) *
                          ((static_cast<size_t>(k_dim) + 31u) / 32u);
    if (gu_isign.inner.dtype() != mx::uint32 || gu_isign.inner.size() != exp_sz) {
      throw std::invalid_argument("op_trellis_moe_routed_decode: gu_isign mismatch");
    }
  }
  if (use_gu_os &&
      (gu_osign.inner.dtype() != mx::uint32 ||
       gu_osign.inner.size() != static_cast<size_t>(ne) * ((static_cast<size_t>(2 * ni_dim) + 31u) / 32u))) {
    throw std::invalid_argument("op_trellis_moe_routed_decode: gu_osign mismatch");
  }
  if (use_dn_is) {
    const size_t exp_sz = (dn_shared_isign ? 1u : static_cast<size_t>(ne)) *
                          ((static_cast<size_t>(ni_dim) + 31u) / 32u);
    if (dn_isign.inner.dtype() != mx::uint32 || dn_isign.inner.size() != exp_sz) {
      throw std::invalid_argument("op_trellis_moe_routed_decode: dn_isign mismatch");
    }
  }
  if (use_dn_os &&
      (dn_osign.inner.dtype() != mx::uint32 ||
       dn_osign.inner.size() != static_cast<size_t>(ne) * ((static_cast<size_t>(n_dim) + 31u) / 32u))) {
    throw std::invalid_argument("op_trellis_moe_routed_decode: dn_osign mismatch");
  }
  if (is_mixed_gu) {
    if (gu_words.inner.dtype() != mx::uint32) {
      throw std::invalid_argument("op_trellis_moe_routed_decode: gu_words must be uint32");
    }
    fitq::validate_mixed_experts(
        gu_expert_codes.inner,
        gu_word_offsets.inner,
        ne,
        static_cast<size_t>((2 * ni_dim) / 16),
        static_cast<size_t>(k_dim / 16),
        gu_words.inner.size(),
        "op_trellis_moe_routed_decode(gate_up)");
  } else {
    const size_t exp_w = static_cast<size_t>(ne) * static_cast<size_t>((2 * ni_dim) / 16) *
                         static_cast<size_t>(k_dim / 16) *
                         static_cast<size_t>(fitq::code_tile_words(gu_cid));
    if (gu_words.inner.dtype() != mx::uint32 || gu_words.inner.size() != exp_w) {
      throw std::invalid_argument("op_trellis_moe_routed_decode: gu_words mismatch");
    }
  }
  if (is_mixed_dn) {
    if (dn_words.inner.dtype() != mx::uint32) {
      throw std::invalid_argument("op_trellis_moe_routed_decode: dn_words must be uint32");
    }
    fitq::validate_mixed_experts(
        dn_expert_codes.inner,
        dn_word_offsets.inner,
        ne,
        static_cast<size_t>(n_dim / 16),
        static_cast<size_t>(ni_dim / 16),
        dn_words.inner.size(),
        "op_trellis_moe_routed_decode(down)");
  } else {
    const size_t exp_w = static_cast<size_t>(ne) * static_cast<size_t>(n_dim / 16) *
                         static_cast<size_t>(ni_dim / 16) *
                         static_cast<size_t>(fitq::code_tile_words(dn_cid));
    if (dn_words.inner.dtype() != mx::uint32 || dn_words.inner.size() != exp_w) {
      throw std::invalid_argument("op_trellis_moe_routed_decode: dn_words mismatch");
    }
  }

  // Stage 1: Router softmax + FITQ §9.4 top-k + SRAM unique-expert schedule.
  mx::array rl_2d = mx::contiguous(mx::reshape(router_logits.inner, {seq_len, ne}));
  mx::array topk_meta = mx::array({seq_len, ne, top_k, norm_topk}, mx::int32);
  auto l1 = k_topk(
      {rl_2d, topk_meta},
      {mx::Shape{p_pairs}, mx::Shape{p_pairs}, mx::Shape{p_pairs},
       mx::Shape{p_pairs}, mx::Shape{p_pairs * 8}},
      {mx::uint32, mx::float32, mx::uint32, mx::uint32, mx::uint32},
      {256, 1, 1},
      {256, 1, 1},
      {{"T", rl_2d.dtype()}},
      std::nullopt,
      false,
      {});

  // Stage 2: Input rotation for gate_up (shared across all experts in oQh v2, or per-expert in .fitq).
  mx::array x_2d = mx::contiguous(mx::reshape(x.inner, {seq_len, k_dim}));
  mx::array x_rot =
      gu_shared_isign
          ? fitq::fitq_rotate_in_arrays(x_2d, gu_isign.inner, use_gu_is, gu_rot_in).first
          : fitq::fitq_rotate_pairs_arrays(
                x_2d,
                l1.at(0),
                use_gu_is ? fitq::one_expert_view_nd(gu_isign.inner, "moe_gu_isign")
                          : mx::zeros({1}, mx::uint32),
                use_gu_is,
                gu_rot_in,
                top_k)
                .first;

  // Stage 3: Deduplicated gate_up + FWHT + osign + SwiGLU ([:1] views!).
  const int gu_blk = std::max(gu_rot_out, 16);
  const int gu_n_blks = ni_dim / gu_blk;
  mx::array gu_w_v = fitq::one_expert_view_nd(gu_words.inner, "moe_gu_words");
  mx::array gu_rs_v = fitq::one_expert_view_nd(gu_rscale.inner, "moe_gu_rscale");
  mx::array gu_os_v = use_gu_os ? fitq::one_expert_view_nd(gu_osign.inner, "moe_gu_osign")
                                : mx::zeros({1}, mx::uint32);
  mx::array gu_ec_c = is_mixed_gu ? mx::contiguous(gu_expert_codes.inner) : mx::zeros({1}, mx::uint8);
  mx::array gu_wo_c = is_mixed_gu ? mx::contiguous(gu_word_offsets.inner) : mx::zeros({1}, mx::int64);
  mx::array gu_meta = mx::array({k_dim, ni_dim, top_k, gu_rot_out, gu_blk}, mx::int32);

  const int max_cnt = (seq_len == 1) ? 1 : 8;
  auto l3 = k_gu(
      {x_rot, l1.at(2), l1.at(3), l1.at(4), gu_w_v, gu_rs_v, gu_os_v, gu_ec_c, gu_wo_c, gu_meta},
      {mx::Shape{p_pairs, ni_dim}},
      {dt},
      {32, gu_n_blks * 8, p_pairs},
      {32, 8, 1},
      {{"CODE", is_mixed_gu ? 0 : gu_cid},
       {"IS_MIXED", is_mixed_gu ? 1 : 0},
       {"MAX_CNT", max_cnt},
       {"SHARED_ISIGN", gu_shared_isign ? 1 : 0},
       {"HAS_OSIGN", use_gu_os ? 1 : 0},
       {"T", dt}},
      std::nullopt,
      false,
      {});

  // Stage 4: Input rotation for down_proj (per-expert `down_isign` in oQh v2 and .fitq).
  mx::array act_rot =
      dn_shared_isign
          ? fitq::fitq_rotate_in_arrays(l3.at(0), dn_isign.inner, use_dn_is, dn_rot_in).first
          : fitq::fitq_rotate_pairs_arrays(
                l3.at(0),
                l1.at(0),
                use_dn_is ? fitq::one_expert_view_nd(dn_isign.inner, "moe_dn_isign")
                          : mx::zeros({1}, mx::uint32),
                use_dn_is,
                dn_rot_in,
                0)
                .first;

  // Stage 5: Deduplicated routed down + FWHT + osign ([:1] views!).
  const int dn_blk = std::max(dn_rot_out, 16);
  const int dn_n_blks = n_dim / dn_blk;
  mx::array dn_w_v = fitq::one_expert_view_nd(dn_words.inner, "moe_dn_words");
  mx::array dn_rs_v = fitq::one_expert_view_nd(dn_rscale.inner, "moe_dn_rscale");
  mx::array dn_os_v = use_dn_os ? fitq::one_expert_view_nd(dn_osign.inner, "moe_dn_osign")
                                : mx::zeros({1}, mx::uint32);
  mx::array dn_ec_c = is_mixed_dn ? mx::contiguous(dn_expert_codes.inner) : mx::zeros({1}, mx::uint8);
  mx::array dn_wo_c = is_mixed_dn ? mx::contiguous(dn_word_offsets.inner) : mx::zeros({1}, mx::int64);
  mx::array dn_meta = mx::array({ni_dim, n_dim, top_k, dn_rot_out, dn_blk}, mx::int32);

  auto l5 = k_dn(
      {act_rot, l1.at(2), l1.at(3), l1.at(4), dn_w_v, dn_rs_v, dn_os_v, dn_ec_c, dn_wo_c, dn_meta},
      {mx::Shape{p_pairs, n_dim}},
      {mx::float32},
      {32, dn_n_blks * 8, p_pairs},
      {32, 8, 1},
      {{"CODE", is_mixed_dn ? 0 : dn_cid},
       {"IS_MIXED", is_mixed_dn ? 1 : 0},
       {"MAX_CNT", max_cnt},
       {"HAS_OSIGN", use_dn_os ? 1 : 0}},
      std::nullopt,
      false,
      {});

  // Stage 6: Deterministic fixed-slot-order combine + shared expert merge.
  mx::array sh_2d = mx::contiguous(mx::reshape(mx::astype(shared_out.inner, dt), {seq_len, n_dim}));
  mx::array sg_1d = mx::contiguous(mx::reshape(mx::astype(shared_gate_logit.inner, mx::float32), {seq_len}));
  mx::array comb_meta = mx::array({n_dim, top_k, seq_len}, mx::int32);
  const int n_vec4 = n_dim / 4;
  const int gx = ((n_vec4 + 127) / 128) * 128;

  auto l6 = k_comb(
      {l5.at(0), l1.at(1), sh_2d, sg_1d, comb_meta},
      {mx::Shape{1, seq_len, n_dim}},
      {dt},
      {gx, seq_len, 1},
      {128, 1, 1},
      {{"T", dt}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(l6.at(0)));
}

}  // namespace oxil::bridge
