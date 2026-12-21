#pragma once

#include "qwen4_fitq_common.hpp"

#include <string>

namespace oxil::metal {

// Clean-room direct Metal FITQ routed MoE shaders (supports `oQh` v2 homogeneous AND native `.fitq`
// mixed-code per-expert MoE, `L = 1..=16`, `NE <= 512`, `TOPK <= 8`, 0-ULP deterministic parity).
inline std::string build_qwen4_fitq_moe_route_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += R"(
struct Q4FitqMoeRouteParams {
  uint L;
  uint NE;
  uint TOPK;
  uint norm_topk;
  uint has_packed_sg;
  uint H;
  uint pad0;
  uint pad1;
};

// Stage 1: Exact FP32 softmax + FITQ §9.4 deterministic lowest-index top-k + SRAM deduplication
// of all `P = L * TOPK <= 128` pairs in 1 TG (`16 SGs` supports up to `L = 16`!).
// Grid: {1, 1, 1}, TG: {512, 1, 1}.
kernel void oxil_q4_fitq_moe_topk_dedup(
    const device OxilActT* router_logits [[buffer(0)]],
    const device OxilActT* sh_in [[buffer(1)]],
    device uint32_t* indices [[buffer(2)]],
    device float* scores [[buffer(3)]],
    device uint32_t* uniq_exp [[buffer(4)]],
    device uint32_t* uniq_cnt [[buffer(5)]],
    device uint32_t* uniq_pairs [[buffer(6)]],
    device float* sh_gate_out [[buffer(7)]],
    constant Q4FitqMoeRouteParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint L = p.L, NE = p.NE, TOPK = p.TOPK;
  const uint P = L * TOPK;
  const uint r_stride = NE + ((p.has_packed_sg != 0u) ? 1u : 0u);

  threadgroup uint tg_idx[256];
  threadgroup uint tg_uexp[256];
  threadgroup uint tg_ucnt[256];

  for (uint tok = sg; tok < L; tok += 16u) {
    const device OxilActT* row = router_logits + size_t(tok) * size_t(r_stride);
    float lmax = -FLT_MAX;
    for (uint e = lane; e < NE; e += 32u) lmax = metal::max(lmax, act_ld(row[e]));
    const float maxval = simd_max(lmax);

    float lsum = 0.0f;
    for (uint e = lane; e < NE; e += 32u) lsum += metal::precise::exp(act_ld(row[e]) - maxval);
    const float inv_denom = 1.0f / simd_sum(lsum);

    uint sel_i[16];
    float sel_p[16];
    float total = 0.0f;
    for (uint j = 0u; j < TOPK; ++j) {
      float best = -FLT_MAX;
      uint best_i = 0xFFFFFFFFu;
      uint first_untaken = 0xFFFFFFFFu;
      for (uint e = lane; e < NE; e += 32u) {
        bool taken = false;
        for (uint k = 0u; k < j; ++k) if (sel_i[k] == e) { taken = true; break; }
        if (!taken) {
          if (e < first_untaken) first_untaken = e;
          const float prob = metal::precise::exp(act_ld(row[e]) - maxval) * inv_denom;
          if (prob > best || (prob == best && e < best_i)) { best = prob; best_i = e; }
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
      const float norm_inv = (p.norm_topk != 0u && total > 0.0f) ? (1.0f / total) : 1.0f;
      for (uint j = 0u; j < TOPK; ++j) {
        const uint pi = tok * TOPK + j;
        indices[pi] = sel_i[j];
        scores[pi] = sel_p[j] * norm_inv;
        tg_idx[pi] = sel_i[j];
      }
      const float sg_raw = (p.has_packed_sg != 0u) ? act_ld(row[NE]) : act_ld(sh_in[tok]);
      sh_gate_out[tok] = oxil_sigmoid(sg_raw);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint u_total = 0u;
    for (uint pi = 0u; pi < P; ++pi) {
      const uint tok = pi / TOPK;
      const uint slot = pi % TOPK;
      const uint exp_id = tg_idx[pi];
      const uint packed_pair = (tok << 8u) | slot;
      bool found = false;
      for (uint u = 0u; u < u_total; ++u) {
        if (tg_uexp[u] == exp_id && tg_ucnt[u] < 16u) {
          const uint c = tg_ucnt[u];
          uniq_pairs[u * 16u + c] = packed_pair;
          tg_ucnt[u] = c + 1u;
          found = true;
          break;
        }
      }
      if (!found) {
        tg_uexp[u_total] = exp_id;
        tg_ucnt[u_total] = 1u;
        uniq_pairs[u_total * 16u] = packed_pair;
        ++u_total;
      }
    }
    for (uint u = 0u; u < P; ++u) {
      uniq_exp[u] = (u < u_total) ? tg_uexp[u] : 0u;
      uniq_cnt[u] = (u < u_total) ? tg_ucnt[u] : 0u;
    }
  }
}

// Stage 6: Deterministic fixed-slot-order weighted combine + sigmoid-gated shared expert merge.
// Grid: {ceil(H / 1024), L, 1}, TG: {256, 1, 1} (4 elems/thread).
kernel void oxil_q4_fitq_moe_combine(
    const device float* down_out [[buffer(0)]],
    const device float* scores [[buffer(1)]],
    const device OxilActT* shared_out [[buffer(2)]],
    const device float* sh_gate [[buffer(3)]],
    device OxilActT* out [[buffer(4)]],
    constant Q4FitqMoeRouteParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint l = tgp.y;
  const uint h = (tgp.x * 256u + tid) * 4u;
  if (l >= p.L || h >= p.H) return;

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint slot = 0u; slot < p.TOPK; ++slot) {
    const uint pi = l * p.TOPK + slot;
    const float sc = scores[pi];
    const device float* dp = down_out + size_t(pi) * size_t(p.H) + size_t(h);
    a0 += dp[0] * sc; a1 += dp[1] * sc; a2 += dp[2] * sc; a3 += dp[3] * sc;
  }
  const float g = sh_gate[l];
  const device OxilActT* sh = shared_out + size_t(l) * size_t(p.H) + size_t(h);
  device OxilActT* dst = out + size_t(l) * size_t(p.H) + size_t(h);
  dst[0] = act_st(a0 + g * act_ld(sh[0]));
  dst[1] = act_st(a1 + g * act_ld(sh[1]));
  dst[2] = act_st(a2 + g * act_ld(sh[2]));
  dst[3] = act_st(a3 + g * act_ld(sh[3]));
}
)";
  return src;
}

// Clean-room direct Metal FITQ routed `gate_up + SwiGLU` and `down` expert kernels.
inline std::string build_qwen4_fitq_moe_exec_source(
    bool use_bf16_hw, bool act_is_f16, bool is_mixed, int code,
    bool shared_isign, bool has_osign, int max_cnt) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += build_qwen4_fitq_common_header();
  src += "#define FITQ_IS_MIXED " + std::string(is_mixed ? "1" : "0") + "\n";
  src += "#define FITQ_CODE " + std::to_string(code) + "\n";
  src += "#define FITQ_SHARED_ISIGN " + std::string(shared_isign ? "1" : "0") + "\n";
  src += "#define FITQ_HAS_OSIGN " + std::string(has_osign ? "1" : "0") + "\n";
  src += "#define FITQ_MAX_CNT " + std::to_string(max_cnt) + "\n";
  src += R"(
struct Q4FitqMoeExecParams {
  uint K;
  uint N_OUT; // NI for gate_up, H for down
  uint TOPK;
  int rot_out;
  uint BLK;
  uint pad0;
  uint pad1;
  uint pad2;
};

template <int C>
inline void fitq_moe_qg_1(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint n_col_groups,
    const device half4* x_h4, size_t x_row_v4, uint lane,
    const device float* rs_row, threadgroup float* smem_tok, uint loc_base) {
  constexpr uint W = uint(fitq_tile_words<C>());
  constexpr float CENTRE = fitq_centre_f32<C>();
  const size_t tr_base = size_t(tr) * size_t(k_tiles) * size_t(W);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, xs = 0.0f;
  for (uint cg = 0u; cg < n_col_groups; ++cg) {
    const uint tile_off = cg << 5u;
    const uint gw = min(32u, k_tiles - tile_off);
    if (lane < gw) {
      const device uint4* grp_u4 =
          reinterpret_cast<const device uint4*>(w_exp + tr_base + size_t(tile_off) * size_t(W));
      FitqGroupWords fw;
      fitq_load_group_words<C>(grp_u4, gw, lane, g, fw);
      const size_t base_v4 = x_row_v4 + size_t(tile_off + lane) * 4u;
#pragma unroll
      for (uint cq = 0u; cq < 4u; ++cq) {
        const float4 xv = float4(x_h4[base_v4 + size_t(cq)]);
        xs += (xv.x + xv.y) + (xv.z + xv.w);
        a0 += dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, cq))), xv);
        a1 += dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 4u + cq))), xv);
        a2 += dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 8u + cq))), xv);
        a3 += dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 12u + cq))), xv);
      }
    }
  }
  const float cx = CENTRE * xs;
  const float s0 = simd_sum(a0 - cx), s1 = simd_sum(a1 - cx), s2 = simd_sum(a2 - cx), s3 = simd_sum(a3 - cx);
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
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, xs0 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, xs1 = 0.0f;
  for (uint cg = 0u; cg < n_col_groups; ++cg) {
    const uint tile_off = cg << 5u;
    const uint gw = min(32u, k_tiles - tile_off);
    if (lane < gw) {
      const device uint4* grp_u4 =
          reinterpret_cast<const device uint4*>(w_exp + tr_base + size_t(tile_off) * size_t(W));
      FitqGroupWords fw;
      fitq_load_group_words<C>(grp_u4, gw, lane, g, fw);
      const size_t t_v4 = size_t(tile_off + lane) * 4u;
#pragma unroll
      for (uint cq = 0u; cq < 4u; ++cq) {
        const float4 xv0 = float4(x_h4[x_row0_v4 + t_v4 + size_t(cq)]);
        const float4 xv1 = float4(x_h4[x_row1_v4 + t_v4 + size_t(cq)]);
        xs0 += (xv0.x + xv0.y) + (xv0.z + xv0.w);
        xs1 += (xv1.x + xv1.y) + (xv1.z + xv1.w);
        float4 wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, cq)));
        a0 += dot(wv, xv0); b0 += dot(wv, xv1);
        wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 4u + cq)));
        a1 += dot(wv, xv0); b1 += dot(wv, xv1);
        wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 8u + cq)));
        a2 += dot(wv, xv0); b2 += dot(wv, xv1);
        wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 12u + cq)));
        a3 += dot(wv, xv0); b3 += dot(wv, xv1);
      }
    }
  }
  const float cx0 = CENTRE * xs0, cx1 = CENTRE * xs1;
  const float sa0 = simd_sum(a0 - cx0), sa1 = simd_sum(a1 - cx0), sa2 = simd_sum(a2 - cx0), sa3 = simd_sum(a3 - cx0);
  const float sb0 = simd_sum(b0 - cx1), sb1 = simd_sum(b1 - cx1), sb2 = simd_sum(b2 - cx1), sb3 = simd_sum(b3 - cx1);
  if (lane == 0u) {
    const float r0 = rs_row[0], r1 = rs_row[1], r2 = rs_row[2], r3 = rs_row[3];
    smem_tok0[loc_base] = sa0 * r0; smem_tok0[loc_base + 1u] = sa1 * r1;
    smem_tok0[loc_base + 2u] = sa2 * r2; smem_tok0[loc_base + 3u] = sa3 * r3;
    smem_tok1[loc_base] = sb0 * r0; smem_tok1[loc_base + 1u] = sb1 * r1;
    smem_tok1[loc_base + 2u] = sb2 * r2; smem_tok1[loc_base + 3u] = sb3 * r3;
  }
}

template <int C, int MAX_CNT>
inline void fitq_moe_qg_run(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint n_col_groups,
    const device half4* x_h4, size_t x_stride_v4, thread const uint* x_rows, uint cnt, uint lane,
    const device float* rs_row, threadgroup float* smem, uint loc_base) {
  if constexpr (MAX_CNT == 1) {
    fitq_moe_qg_1<C>(w_exp, tr, g, k_tiles, n_col_groups, x_h4, size_t(x_rows[0]) * x_stride_v4,
                     lane, rs_row, smem, loc_base);
  } else if (cnt == 1u) {
    fitq_moe_qg_1<C>(w_exp, tr, g, k_tiles, n_col_groups, x_h4, size_t(x_rows[0]) * x_stride_v4,
                     lane, rs_row, smem, loc_base);
  } else {
    for (uint j = 0u; j < cnt; j += 2u) {
      if (j + 1u < cnt) {
        fitq_moe_qg_2<C>(w_exp, tr, g, k_tiles, n_col_groups, x_h4,
                         size_t(x_rows[j]) * x_stride_v4, size_t(x_rows[j + 1u]) * x_stride_v4,
                         lane, rs_row, smem + j * 128u, smem + (j + 1u) * 128u, loc_base);
      } else {
        fitq_moe_qg_1<C>(w_exp, tr, g, k_tiles, n_col_groups, x_h4,
                         size_t(x_rows[j]) * x_stride_v4, lane, rs_row, smem + j * 128u, loc_base);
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

// Deduplicated routed `gate_up + FWHT + osign + SwiGLU`.
// Grid: {1, ceil(NI / BLK), P}, TG: {256, 1, 1} (8 SGs: 0..3 gate, 4..7 up).
kernel void oxil_q4_fitq_moe_gu_swiglu(
    const device half* x_rot [[buffer(0)]],
    const device uint32_t* uniq_exp [[buffer(1)]],
    const device uint32_t* uniq_cnt [[buffer(2)]],
    const device uint32_t* uniq_pairs [[buffer(3)]],
    const device uint32_t* words [[buffer(4)]],
    const device float* rscale [[buffer(5)]],
    const device uint32_t* osign [[buffer(6)]],
    const device uint8_t* expert_codes [[buffer(7)]],
    const device int64_t* word_offsets [[buffer(8)]],
    device OxilActT* act [[buffer(9)]],
    constant Q4FitqMoeExecParams& p [[buffer(10)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tgp.y;
  const uint u = tgp.z;
  const uint raw_cnt = uniq_cnt[u];
  if (raw_cnt == 0u) return;
  const uint cnt = (FITQ_MAX_CNT == 1) ? 1u : min(raw_cnt, uint(FITQ_MAX_CNT));
  const uint NI = p.N_OUT;
  const uint blk_row0 = blk * p.BLK;
  if (blk_row0 >= NI) return;

  const uint e = uniq_exp[u];
  uint x_rows[FITQ_MAX_CNT];
  uint pair_idxs[FITQ_MAX_CNT];
  for (uint j = 0u; j < cnt; ++j) {
    const uint packed = uniq_pairs[u * 16u + j];
    const uint tok = packed >> 8u;
    const uint slot = packed & 0xFFu;
    const uint pidx = tok * p.TOPK + slot;
    pair_idxs[j] = pidx;
    x_rows[j] = (FITQ_SHARED_ISIGN != 0) ? tok : pidx;
  }

  const uint k_tiles = p.K >> 4u;
  const uint n_col_groups = (k_tiles + 31u) >> 5u;
  const int code = (FITQ_IS_MIXED != 0) ? int(expert_codes[e]) : FITQ_CODE;
  const uint W = (FITQ_IS_MIXED != 0) ? uint(fitq_tile_words_dyn(code)) : uint(fitq_tile_words<FITQ_CODE>());
  const size_t exp_word_base = (FITQ_IS_MIXED != 0)
      ? size_t(word_offsets[e])
      : (size_t(e) * size_t((2u * NI) >> 4u) * size_t(k_tiles) * size_t(W));
  const device uint32_t* w_exp = words + exp_word_base;
  const device float* rs_exp = rscale + size_t(e) * size_t(2u * NI);
  const device uint32_t* os_exp = osign + size_t(e) * size_t((2u * NI + 31u) >> 5u);

  const device half4* x_h4 = reinterpret_cast<const device half4*>(x_rot);
  const size_t x_stride_v4 = size_t(p.K >> 2u);

  threadgroup float smem_g[FITQ_MAX_CNT * 128];
  threadgroup float smem_u[FITQ_MAX_CNT * 128];
  const uint n_qgs = p.BLK >> 2u;
  const bool is_up = (sg >= 4u);
  const uint sub_sg = sg & 3u;
  const uint tr_base = is_up ? ((NI + blk_row0) >> 4u) : (blk_row0 >> 4u);
  const device float* rs_half = is_up ? (rs_exp + size_t(NI + blk_row0)) : (rs_exp + size_t(blk_row0));
  threadgroup float* smem_dst = is_up ? smem_u : smem_g;

  for (uint qg = sub_sg; qg < n_qgs; qg += 4u) {
    fitq_moe_qg_dispatch<FITQ_IS_MIXED, FITQ_CODE, FITQ_MAX_CNT>(
        code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles, n_col_groups,
        x_h4, x_stride_v4, x_rows, cnt, lane, rs_half + size_t(qg * 4u), smem_dst, qg * 4u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint c_loc = lane * 4u;
  for (uint j = sg; j < cnt; j += 8u) {
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    if (c_loc < p.BLK) {
      const uint soff = j * 128u + c_loc;
      g0 = smem_g[soff]; g1 = smem_g[soff + 1u]; g2 = smem_g[soff + 2u]; g3 = smem_g[soff + 3u];
      u0 = smem_u[soff]; u1 = smem_u[soff + 1u]; u2 = smem_u[soff + 2u]; u3 = smem_u[soff + 3u];
    }
    fitq_fwht_simd_v4_dyn(p.rot_out, g0, g1, g2, g3, lane);
    fitq_fwht_simd_v4_dyn(p.rot_out, u0, u1, u2, u3, lane);
    if (c_loc < p.BLK) {
      if constexpr (FITQ_HAS_OSIGN != 0) {
        if (p.rot_out > 1) {
          fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), g0, g1, g2, g3);
          fitq_apply_sign4(os_exp, size_t(NI + blk_row0 + c_loc), u0, u1, u2, u3);
        }
      }
      device OxilActT* dst = act + size_t(pair_idxs[j]) * size_t(NI) + size_t(blk_row0 + c_loc);
      const float g0r = act_ld(act_st(g0)), g1r = act_ld(act_st(g1)), g2r = act_ld(act_st(g2)), g3r = act_ld(act_st(g3));
      const float u0r = act_ld(act_st(u0)), u1r = act_ld(act_st(u1)), u2r = act_ld(act_st(u2)), u3r = act_ld(act_st(u3));
      dst[0] = act_st((g0r * oxil_sigmoid(g0r)) * u0r);
      dst[1] = act_st((g1r * oxil_sigmoid(g1r)) * u1r);
      dst[2] = act_st((g2r * oxil_sigmoid(g2r)) * u2r);
      dst[3] = act_st((g3r * oxil_sigmoid(g3r)) * u3r);
    }
  }
}

// Deduplicated routed `down + FWHT + osign` -> FP32 `down_out [P, H]`.
// Grid: {1, ceil(H / BLK), P}, TG: {256, 1, 1}.
kernel void oxil_q4_fitq_moe_down(
    const device half* act_rot [[buffer(0)]],
    const device uint32_t* uniq_exp [[buffer(1)]],
    const device uint32_t* uniq_cnt [[buffer(2)]],
    const device uint32_t* uniq_pairs [[buffer(3)]],
    const device uint32_t* words [[buffer(4)]],
    const device float* rscale [[buffer(5)]],
    const device uint32_t* osign [[buffer(6)]],
    const device uint8_t* expert_codes [[buffer(7)]],
    const device int64_t* word_offsets [[buffer(8)]],
    device float* down_out [[buffer(9)]],
    constant Q4FitqMoeExecParams& p [[buffer(10)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tgp.y;
  const uint u = tgp.z;
  const uint raw_cnt = uniq_cnt[u];
  if (raw_cnt == 0u) return;
  const uint cnt = (FITQ_MAX_CNT == 1) ? 1u : min(raw_cnt, uint(FITQ_MAX_CNT));
  const uint N = p.N_OUT;
  const uint blk_row0 = blk * p.BLK;
  if (blk_row0 >= N) return;

  const uint e = uniq_exp[u];
  uint pair_idxs[FITQ_MAX_CNT];
  for (uint j = 0u; j < cnt; ++j) {
    const uint packed = uniq_pairs[u * 16u + j];
    pair_idxs[j] = (packed >> 8u) * p.TOPK + (packed & 0xFFu);
  }

  const uint k_tiles = p.K >> 4u;
  const uint n_col_groups = (k_tiles + 31u) >> 5u;
  const int code = (FITQ_IS_MIXED != 0) ? int(expert_codes[e]) : FITQ_CODE;
  const uint W = (FITQ_IS_MIXED != 0) ? uint(fitq_tile_words_dyn(code)) : uint(fitq_tile_words<FITQ_CODE>());
  const size_t exp_word_base = (FITQ_IS_MIXED != 0)
      ? size_t(word_offsets[e])
      : (size_t(e) * size_t(N >> 4u) * size_t(k_tiles) * size_t(W));
  const device uint32_t* w_exp = words + exp_word_base;
  const device float* rs_exp = rscale + size_t(e) * size_t(N);
  const device uint32_t* os_exp = osign + size_t(e) * size_t((N + 31u) >> 5u);

  const device half4* a_h4 = reinterpret_cast<const device half4*>(act_rot);
  const size_t a_stride_v4 = size_t(p.K >> 2u);

  threadgroup float smem[FITQ_MAX_CNT * 128];
  const uint n_qgs = p.BLK >> 2u;
  const uint tr_base = blk_row0 >> 4u;
  for (uint qg = sg; qg < n_qgs; qg += 8u) {
    fitq_moe_qg_dispatch<FITQ_IS_MIXED, FITQ_CODE, FITQ_MAX_CNT>(
        code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles, n_col_groups,
        a_h4, a_stride_v4, pair_idxs, cnt, lane, rs_exp + size_t(blk_row0 + qg * 4u), smem, qg * 4u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint c_loc = lane * 4u;
  for (uint j = sg; j < cnt; j += 8u) {
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (c_loc < p.BLK) {
      const uint soff = j * 128u + c_loc;
      v0 = smem[soff]; v1 = smem[soff + 1u]; v2 = smem[soff + 2u]; v3 = smem[soff + 3u];
    }
    fitq_fwht_simd_v4_dyn(p.rot_out, v0, v1, v2, v3, lane);
    if (c_loc < p.BLK) {
      if constexpr (FITQ_HAS_OSIGN != 0) {
        if (p.rot_out > 1) fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
      }
      device float* dst = down_out + size_t(pair_idxs[j]) * size_t(N) + size_t(blk_row0 + c_loc);
      dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
