#pragma once

#include "qwen4_hc_ple.hpp"

#include <string>

namespace oxil::metal {

// Pure Direct Metal GDN prefill kernels (`M = 1..512`, `D = 128`):
//  - `oxil_q4_gdn_commit_conv_linear`: arbitrary-M in-place conv_state update (zero prep race)
//  - `oxil_q4_gdn_solve_blk16`: 16-row lower-triangular WY solver (`C_end`, `Y`, `d`, `d_blk`)
//  - `oxil_q4_gdn_scan_blk16_alu`: Apple7-9 FP32 `simdgroup_float8x8` block scan (12.1 KB SRAM!)
//  - `oxil_q4_gdn_scan_linear`: short-tail (`M < 32`) 8-step SRAM-staged linear FP32 recurrence
//  - `oxil_q4_gdn_scan_blk16_nax`: Apple10/11 Metal 4.0 two-part half `matmul2d` block scan
inline std::string build_qwen4_gdn_prefill_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += R"(
struct Q4GdnPrefillParams {
  uint L, HK, HV, D, has_state, probe_at_t, start_tok, total_L;
};

constant constexpr uint kQ4GdnSolFloats = 544u;  // 256 (C_end) + 256 (Y) + 16 (d) + 16 (meta)

inline float4 gdn_p_ld4(const device OxilActT* p) {
  const vec<OxilActT, 4> v = reinterpret_cast<const device vec<OxilActT, 4>*>(p)[0];
  return float4(act_ld(v.x), act_ld(v.y), act_ld(v.z), act_ld(v.w));
}
inline float4 gdn_p_tg_ld4(vec<OxilActT, 4> v) { return float4(act_ld(v.x), act_ld(v.y), act_ld(v.z), act_ld(v.w)); }

kernel void oxil_q4_gdn_commit_conv_linear(
    device OxilActT* conv_state [[buffer(0)]], const device OxilActT* fused_qkv [[buffer(1)]],
    constant Q4GdnPrefillParams& p [[buffer(2)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint conv_dim = (2u * p.HK + p.HV) * p.D, c = tgp.x * 256u + tid;
  if (c >= conv_dim) return;
  const size_t f_stride = size_t(conv_dim) + size_t(p.HV) * size_t(p.D) + size_t(2u * p.HV);
  OxilActT s[3];
  for (uint i = 0u; i < 3u; ++i) {
    const uint pos = p.L + i;
    s[i] = (pos < 3u) ? conv_state[size_t(pos) * size_t(conv_dim) + size_t(c)]
                      : fused_qkv[size_t(pos - 3u) * f_stride + size_t(c)];
  }
  conv_state[c] = s[0]; conv_state[size_t(conv_dim) + size_t(c)] = s[1]; conv_state[2u * size_t(conv_dim) + size_t(c)] = s[2];
}

// Pass 1: 16-row WY lower-triangular block solver per `(kh, blk)`.
// Computes `K K^T` and `Q K^T` once per K-head (10 KB SRAM), then solves exact lower-triangular
// `C_end[16][16]`, `Y[16][16]`, `d[16]`, and `d_blk` for all `HV / HK` V-heads in parallel registers!
// Zero divisions (`gamma(i, t)` recurrence stays in `(0, 1]`), zero Inf/NaN!
// Grid: {HK, ceil(L / 16), 1}, TG: {128, 1, 1} (4 SGs).
kernel void oxil_q4_gdn_solve_blk16(
    const device OxilActT* q [[buffer(0)]],
    const device OxilActT* k [[buffer(1)]],
    const device float* g [[buffer(2)]],
    const device OxilActT* beta [[buffer(3)]],
    device float* sol_out [[buffer(4)]],
    constant Q4GdnPrefillParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D_FIX = 128u;
  const uint kh = tgp.x;
  const uint blk = tgp.y;
  const uint t0_loc = blk * 16u;
  if (kh >= p.HK || t0_loc >= p.L) return;
  const uint B = metal::min(16u, p.L - t0_loc);
  const uint t0 = p.start_tok + t0_loc;
  const uint tid = sg * 32u + lane;
  const uint n_blks = (p.L + 15u) / 16u;

  alignas(16) threadgroup vec<OxilActT, 4> k_s[16u * 32u];
  alignas(16) threadgroup vec<OxilActT, 4> q_s[16u * 32u];
  threadgroup float kk_s[16u][16u];
  threadgroup float kq_s[16u][16u];

  for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
    const uint r = idx >> 5u;
    const uint l = idx & 31u;
    if (r < B) {
      const size_t qk_off = (size_t(t0 + r) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(l) * 4u;
      k_s[idx] = reinterpret_cast<const device vec<OxilActT, 4>*>(k + qk_off)[0];
      q_s[idx] = reinterpret_cast<const device vec<OxilActT, 4>*>(q + qk_off)[0];
    } else {
      k_s[idx] = vec<OxilActT, 4>(act_st(0.0f));
      q_s[idx] = vec<OxilActT, 4>(act_st(0.0f));
    }
  }
  if (tid < 256u) {
    const uint r = tid >> 4u, c = tid & 15u;
    kk_s[r][c] = 0.0f;
    kq_s[r][c] = 0.0f;
    if (tid + 128u < 256u) {
      const uint r2 = (tid + 128u) >> 4u, c2 = (tid + 128u) & 15u;
      kk_s[r2][c2] = 0.0f;
      kq_s[r2][c2] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint t = sg; t < B; t += 4u) {
    const float4 kt = gdn_p_tg_ld4(k_s[t * 32u + lane]);
    const float4 qt = gdn_p_tg_ld4(q_s[t * 32u + lane]);
    for (uint i = 0u; i <= t; ++i) {
      const float4 ki = gdn_p_tg_ld4(k_s[i * 32u + lane]);
      const float dq = simd_sum(metal::dot(qt, ki));
      const float dk = (i < t) ? simd_sum(metal::dot(kt, ki)) : 0.0f;
      if (lane == 0u) {
        kq_s[t][i] = dq;
        if (i < t) kk_s[t][i] = dk;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint hv_per_hk = p.HV / p.HK;
  for (uint vo = sg; vo < hv_per_hk; vo += 4u) {
    const uint hv = kh * hv_per_hk + vo;
    const float g_lane = (lane < B) ? g[size_t(t0 + lane) * size_t(p.HV) + size_t(hv)] : 1.0f;
    const float b_lane = (lane < B) ? act_ld(beta[size_t(t0 + lane) * size_t(p.HV) + size_t(hv)]) : 0.0f;

    float d_arr[16];
    float d_run = 1.0f;
    for (uint t = 0u; t < 16u; ++t) {
      const float gt = simd_shuffle(g_lane, ushort(t));
      d_run = (t < B) ? (d_run * gt) : 0.0f;
      d_arr[t] = d_run;
    }

    float c_row[16];
    float y_row[16];
    for (uint t = 0u; t < 16u; ++t) { c_row[t] = 0.0f; y_row[t] = 0.0f; }

    float gam_i = 1.0f;  // lane i tracks gamma(i, t) = prod_{j=i+1..t} g_j
    for (uint t = 0u; t < B; ++t) {
      const float gt = simd_shuffle(g_lane, ushort(t));
      const float bt = simd_shuffle(b_lane, ushort(t));
      if (lane < t) gam_i *= gt;
      const float a_val = (lane < t) ? (bt * gam_i * kk_s[t][lane]) : 0.0f;
      const float w_val = (lane <= t) ? (gam_i * kq_s[t][lane]) : 0.0f;

      float acc_c = 0.0f;
      for (uint i = 0u; i < t; ++i) {
        const float a_ti = simd_shuffle(a_val, ushort(i));
        acc_c = fma(-a_ti, c_row[i], acc_c);
      }
      c_row[t] = (lane < t) ? acc_c : ((lane == t) ? bt : 0.0f);

      float acc_y = 0.0f;
      for (uint i = 0u; i <= t; ++i) {
        const float w_ti = simd_shuffle(w_val, ushort(i));
        acc_y = fma(w_ti, c_row[i], acc_y);
      }
      y_row[t] = (lane <= t) ? acc_y : 0.0f;
    }

    device float* dst = sol_out + (size_t(hv) * size_t(n_blks) + size_t(blk)) * size_t(kQ4GdnSolFloats);
    device float* dst_c = dst;
    device float* dst_y = dst + 256u;
    device float* dst_d = dst + 512u;
    device float* dst_meta = dst + 528u;
    for (uint i = 0u; i < 16u; ++i) {
      const float e_i = (i < B) ? simd_shuffle(gam_i, ushort(i)) : 0.0f;
      if (lane < 16u) {
        dst_c[i * 16u + lane] = (i < B && lane < B) ? (e_i * c_row[i]) : 0.0f;
        dst_y[i * 16u + lane] = (i < B && lane < B) ? y_row[i] : 0.0f;
      }
    }
    if (lane < 16u) {
      dst_d[lane] = (lane < B) ? d_arr[lane] : 0.0f;
      dst_meta[lane] = (lane == 0u) ? d_arr[B - 1u] : 0.0f;
    }
  }
}

union Q4GdnScanSmem {
  float q_half[16u][64u];
  struct {
    float c_s[16u][16u];
    float y_s[16u][16u];
    float work_s[4u][8u * 16u];
  } cyw;
};

// Pass 2 (Apple7-9 M1-M4): 12.1 KB SRAM FP32 `simdgroup_float8x8` block scan!
// Each SG owns `8 x 128` FP32 state `S` completely in registers across ALL `ceil(L / 16)` blocks!
// Grid: {4, HV, 1}, TG: {128, 1, 1} (4 SGs x 8 rows = 32 rows/TG, 2 TGs/core occupancy).
kernel void oxil_q4_gdn_scan_blk16_alu(
    const device OxilActT* q [[buffer(0)]],
    const device OxilActT* k [[buffer(1)]],
    const device OxilActT* v [[buffer(2)]],
    const device float* sol_in [[buffer(3)]],
    const device float* state_in [[buffer(4)]],
    device OxilActT* out [[buffer(5)]],
    device float* state_out [[buffer(6)]],
    device float* s_seam_out [[buffer(7)]],
    constant Q4GdnPrefillParams& p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D_FIX = 128u;
  const uint tile = tgp.x;
  const uint hv = tgp.y;
  if (tile >= 4u || hv >= p.HV || p.L == 0u) return;
  const uint tid = sg * 32u + lane;
  const uint dv_sg = tile * 32u + sg * 8u;
  const uint kh = hv / (p.HV / p.HK);
  const uint n_blks = (p.L + 15u) / 16u;

  alignas(16) threadgroup float k_s[16u][128u];
  alignas(16) threadgroup Q4GdnScanSmem smem;
  threadgroup float d_s[17u];
  threadgroup float* my_work = smem.cyw.work_s[sg];

  // Load initial FP32 state `S[hv, dv_sg..dv_sg+8, 0..128]` into 16 `simdgroup_float8x8` regs.
  const size_t s_head = size_t(hv) * D_FIX * D_FIX;
  const device float* st_in = state_in + s_head + size_t(dv_sg) * D_FIX;
  simdgroup_float8x8 s_mat[16];
  if (p.has_state != 0u) {
#pragma unroll
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_load(s_mat[c], st_in + size_t(c) * 8u, D_FIX);
    }
  } else {
#pragma unroll
    for (uint c = 0u; c < 16u; ++c) {
      s_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  for (uint blk = 0u; blk < n_blks; ++blk) {
    const uint t0_loc = blk * 16u;
    const uint B = metal::min(16u, p.L - t0_loc);
    const uint t0 = p.start_tok + t0_loc;
    const device float* sol = sol_in + (size_t(hv) * size_t(n_blks) + size_t(blk)) * size_t(kQ4GdnSolFloats);

    // 1. Stage K[0..16, 0..128], Q[0..16, 0..64], and d[0..16] + d_blk.
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
      const uint r = idx >> 5u;
      const uint l = idx & 31u;
      float4 kv = float4(0.0f);
      if (r < B) {
        const size_t ko = (size_t(t0 + r) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(l) * 4u;
        kv = gdn_p_ld4(k + ko);
      }
      *reinterpret_cast<threadgroup float4*>(&k_s[r][l * 4u]) = kv;
    }
    for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
      const uint r = idx >> 4u;
      const uint l = idx & 15u;
      float4 qv = float4(0.0f);
      if (r < B) {
        const size_t qo = (size_t(t0 + r) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(l) * 4u;
        qv = gdn_p_ld4(q + qo);
      }
      *reinterpret_cast<threadgroup float4*>(&smem.q_half[r][l * 4u]) = qv;
    }
    if (tid < 16u) d_s[tid] = sol[512u + tid];
    if (tid == 16u) d_s[16u] = sol[528u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. O_prev half 0 = S[:, 0..64] * Q[:, 0..64]^T
    simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
      simdgroup_float8x8 q0, q1;
      simdgroup_load(q0, &smem.q_half[0][c * 8u], 64u, ulong2(0, 0), true);
      simdgroup_load(q1, &smem.q_half[8][c * 8u], 64u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(o0, s_mat[c], q0, o0);
      simdgroup_multiply_accumulate(o1, s_mat[c], q1, o1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Stage Q[0..16, 64..128] into smem.q_half.
    for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
      const uint r = idx >> 4u;
      const uint l = idx & 15u;
      float4 qv = float4(0.0f);
      if (r < B) {
        const size_t qo = (size_t(t0 + r) * size_t(p.HK) + size_t(kh)) * D_FIX + 64u + size_t(l) * 4u;
        qv = gdn_p_ld4(q + qo);
      }
      *reinterpret_cast<threadgroup float4*>(&smem.q_half[r][l * 4u]) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. O_prev half 1 + M = S * K^T.
    simdgroup_float8x8 m0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 m1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
      simdgroup_float8x8 q0, q1;
      simdgroup_load(q0, &smem.q_half[0][c * 8u], 64u, ulong2(0, 0), true);
      simdgroup_load(q1, &smem.q_half[8][c * 8u], 64u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(o0, s_mat[8u + c], q0, o0);
      simdgroup_multiply_accumulate(o1, s_mat[8u + c], q1, o1);
    }
#pragma unroll
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_float8x8 k0, k1;
      simdgroup_load(k0, &k_s[0][c * 8u], 128u, ulong2(0, 0), true);
      simdgroup_load(k1, &k_s[8][c * 8u], 128u, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(m0, s_mat[c], k0, m0);
      simdgroup_multiply_accumulate(m1, s_mat[c], k1, m1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Materialize `op_reg = d * O_prev` into scalar regs immediately (`o0, o1` die here -> -4 regs, zero spill!),
    //    while loading `C_end` & `Y` into `smem.cyw`!
    for (uint idx = tid; idx < 256u; idx += 128u) {
      const uint r = idx >> 4u, c = idx & 15u;
      smem.cyw.c_s[r][c] = sol[idx];
      smem.cyw.y_s[r][c] = sol[256u + idx];
    }
    simdgroup_store(o0, my_work, 16u);
    simdgroup_store(o1, my_work + 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float op_reg[4];
    for (uint p4 = 0u; p4 < 4u; ++p4) {
      const uint idx = p4 * 32u + lane;
      op_reg[p4] = my_work[idx] * d_s[idx & 15u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Store M into per-SG `my_work`, compute `R = V - d * M` in-place, wait for `c_s/y_s` load.
    simdgroup_store(m0, my_work, 16u);
    simdgroup_store(m1, my_work + 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p4 = 0u; p4 < 4u; ++p4) {
      const uint idx = p4 * 32u + lane;
      const uint r = idx >> 4u;
      const uint t = idx & 15u;
      if (t < B) {
        const float vv = act_ld(v[(size_t(t0 + t) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(dv_sg + r)]);
        my_work[idx] = vv - d_s[t] * my_work[idx];
      } else {
        my_work[idx] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 7. Load `R` once, compute `O1 = R * Y^T` first and write `out = d * O_prev + O1`,
    //    then compute `U_dec = R * C_end^T` (reusing matrix regs -> peak live drops 29 -> 20!).
    simdgroup_float8x8 r0, r1, t00, t10, t11;
    simdgroup_load(r0, my_work, 16u);
    simdgroup_load(r1, my_work + 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_load(t00, &smem.cyw.y_s[0][0], 16u, ulong2(0, 0), true);
    simdgroup_load(t10, &smem.cyw.y_s[8][0], 16u, ulong2(0, 0), true);
    simdgroup_load(t11, &smem.cyw.y_s[8][8], 16u, ulong2(0, 0), true);
    simdgroup_float8x8 oa0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 oa1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_multiply_accumulate(oa0, r0, t00, oa0);
    simdgroup_multiply_accumulate(oa1, r0, t10, oa1);
    simdgroup_multiply_accumulate(oa1, r1, t11, oa1);
    simdgroup_store(oa0, my_work, 16u);
    simdgroup_store(oa1, my_work + 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p4 = 0u; p4 < 4u; ++p4) {
      const uint idx = p4 * 32u + lane;
      const uint r = idx >> 4u;
      const uint t = idx & 15u;
      if (t < B) {
        out[(size_t(t0 + t) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(dv_sg + r)] =
            act_st(op_reg[p4] + my_work[idx]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_load(t00, &smem.cyw.c_s[0][0], 16u, ulong2(0, 0), true);
    simdgroup_load(t10, &smem.cyw.c_s[8][0], 16u, ulong2(0, 0), true);
    simdgroup_load(t11, &smem.cyw.c_s[8][8], 16u, ulong2(0, 0), true);
    simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_multiply_accumulate(u0, r0, t00, u0);
    simdgroup_multiply_accumulate(u1, r0, t10, u1);
    simdgroup_multiply_accumulate(u1, r1, t11, u1);

    // 9. Update S = d_blk * S + U_dec * K entirely in registers!
    const float d_blk = d_s[16u];
    for (uint idx = lane; idx < 64u; idx += 32u) {
      my_work[idx] = ((idx >> 3u) == (idx & 7u)) ? d_blk : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 d_mat;
    simdgroup_load(d_mat, my_work, 8u);
#pragma unroll
    for (uint c = 0u; c < 16u; ++c) {
      simdgroup_float8x8 s_sc, k0, k1;
      simdgroup_multiply(s_sc, d_mat, s_mat[c]);
      simdgroup_load(k0, &k_s[0][c * 8u], 128u);
      simdgroup_load(k1, &k_s[8][c * 8u], 128u);
      simdgroup_multiply_accumulate(s_sc, u0, k0, s_sc);
      simdgroup_multiply_accumulate(s_mat[c], u1, k1, s_sc);
    }

    // Optional HYPIC seam state snapshot (FP32) at exact `probe_at_t`.
    if (p.probe_at_t > 0u && (t0 + B) == p.probe_at_t) {
      device float* seam_dst = s_seam_out + s_head + size_t(dv_sg) * D_FIX;
#pragma unroll
      for (uint c = 0u; c < 16u; ++c) {
        simdgroup_store(s_mat[c], seam_dst + size_t(c) * 8u, D_FIX);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float* st_out = state_out + s_head + size_t(dv_sg) * D_FIX;
#pragma unroll
  for (uint c = 0u; c < 16u; ++c) {
    simdgroup_store(s_mat[c], st_out + size_t(c) * 8u, D_FIX);
  }
}

// Short-tail (`M < 32` or arbitrary linear L) 8-step SRAM-staged FP32 GDN recurrence.
// Zero `L <= 16` cap, supports optional `probe_at_t` FP32 `s_seam_out` snapshot!
// Grid: {8, HV, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_gdn_scan_linear(
    const device OxilActT* q [[buffer(0)]],
    const device OxilActT* k [[buffer(1)]],
    const device OxilActT* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device OxilActT* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device OxilActT* out [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    device float* s_seam_out [[buffer(8)]],
    constant Q4GdnPrefillParams& p [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D_FIX = 128u;
  constexpr uint DK4 = 32u;
  const uint tile = tgp.x;
  const uint hv = tgp.y;
  if (tile >= 8u || hv >= p.HV || p.L == 0u) return;
  const uint tid = sg * 32u + lane;
  const uint dv_base = tile * 16u + sg * 4u;
  const uint kh = hv / (p.HV / p.HK);

  alignas(16) threadgroup vec<OxilActT, 4> tg_q[8u * 32u];
  alignas(16) threadgroup vec<OxilActT, 4> tg_k[8u * 32u];
  threadgroup OxilActT tg_v[8u * 16u];
  threadgroup float tg_g[8u];
  threadgroup float tg_b[8u];

  const size_t s_head = size_t(hv) * D_FIX * DK4;
  const device float4* st_in4 = reinterpret_cast<const device float4*>(state_in) + s_head;
  const size_t r0 = size_t(dv_base + 0u) * DK4 + size_t(lane);
  const size_t r1 = size_t(dv_base + 1u) * DK4 + size_t(lane);
  const size_t r2 = size_t(dv_base + 2u) * DK4 + size_t(lane);
  const size_t r3 = size_t(dv_base + 3u) * DK4 + size_t(lane);
  float4 s0 = (p.has_state != 0u) ? st_in4[r0] : float4(0.0f);
  float4 s1 = (p.has_state != 0u) ? st_in4[r1] : float4(0.0f);
  float4 s2 = (p.has_state != 0u) ? st_in4[r2] : float4(0.0f);
  float4 s3 = (p.has_state != 0u) ? st_in4[r3] : float4(0.0f);
  const uint dv_loc0 = sg * 4u;

  for (uint t0_loc = 0u; t0_loc < p.L; t0_loc += 8u) {
    const uint steps = metal::min(8u, p.L - t0_loc);
    const uint t0 = p.start_tok + t0_loc;
    if (sg == 0u) {
      for (uint t = 0u; t < steps; ++t) {
        const size_t qk = (size_t(t0 + t) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(lane) * 4u;
        tg_q[t * 32u + lane] = reinterpret_cast<const device vec<OxilActT, 4>*>(q + qk)[0];
      }
    } else if (sg == 1u) {
      for (uint t = 0u; t < steps; ++t) {
        const size_t qk = (size_t(t0 + t) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(lane) * 4u;
        tg_k[t * 32u + lane] = reinterpret_cast<const device vec<OxilActT, 4>*>(k + qk)[0];
      }
    } else if (sg == 2u && lane < steps) {
      const size_t gb = size_t(t0 + lane) * size_t(p.HV) + size_t(hv);
      tg_g[lane] = g[gb];
      tg_b[lane] = act_ld(beta[gb]);
    }
    for (uint idx = tid; idx < steps * 16u; idx += 128u) {
      const uint vt_idx = idx >> 4u;
      const uint dv_loc = idx & 15u;
      tg_v[idx] = v[(size_t(t0 + vt_idx) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(tile * 16u + dv_loc)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0u; t < steps; ++t) {
      const float4 kt = gdn_p_tg_ld4(tg_k[t * 32u + lane]);
      const float4 qt = gdn_p_tg_ld4(tg_q[t * 32u + lane]);
      const float gt = tg_g[t];
      const float bt = tg_b[t];
      s0 *= gt; s1 *= gt; s2 *= gt; s3 *= gt;
      const float kv0 = simd_sum(metal::dot(s0, kt));
      const float kv1 = simd_sum(metal::dot(s1, kt));
      const float kv2 = simd_sum(metal::dot(s2, kt));
      const float kv3 = simd_sum(metal::dot(s3, kt));
      s0 += ((act_ld(tg_v[t * 16u + dv_loc0 + 0u]) - kv0) * bt) * kt;
      s1 += ((act_ld(tg_v[t * 16u + dv_loc0 + 1u]) - kv1) * bt) * kt;
      s2 += ((act_ld(tg_v[t * 16u + dv_loc0 + 2u]) - kv2) * bt) * kt;
      s3 += ((act_ld(tg_v[t * 16u + dv_loc0 + 3u]) - kv3) * bt) * kt;
      const float o0 = simd_sum(metal::dot(s0, qt));
      const float o1 = simd_sum(metal::dot(s1, qt));
      const float o2 = simd_sum(metal::dot(s2, qt));
      const float o3 = simd_sum(metal::dot(s3, qt));
      if (lane == 0u) {
        device OxilActT* op = out + (size_t(t0 + t) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(dv_base);
        op[0] = act_st(o0); op[1] = act_st(o1); op[2] = act_st(o2); op[3] = act_st(o3);
      }
      if (p.probe_at_t > 0u && (t0 + t + 1u) == p.probe_at_t) {
        device float4* seam4 = reinterpret_cast<device float4*>(s_seam_out) + s_head;
        seam4[r0] = s0; seam4[r1] = s1; seam4[r2] = s2; seam4[r3] = s3;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float4* st_out4 = reinterpret_cast<device float4*>(state_out) + s_head;
  st_out4[r0] = s0; st_out4[r1] = s1; st_out4[r2] = s2; st_out4[r3] = s3;
}
)";
  return src;
}

// Tier 2 (Apple10/Apple11 M5/M6, MSL 4.0): Two-part half `matmul2d(16, 32, 16)` GDN block scan.
// Grid: {2, HV, 1}, TG: {128, 1, 1} (4 SGs x 16 rows = 64 rows/TG, ~22-bit FP32-equivalent accuracy).
inline std::string build_qwen4_gdn_prefill_nax_source(bool act_is_f16) {
  std::string src = "#include <metal_stdlib>\n";
  src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
  src += "using namespace metal;\nusing namespace mpp::tensor_ops;\n";
  src += std::string("#define OXIL_GDN_NAX_F16 ") + (act_is_f16 ? "1\n" : "0\n");
  src += R"(
#if OXIL_GDN_NAX_F16
using GdnNaxActT = half;
inline half gdn_nax_st(float v) { return half(metal::clamp(v, -65504.0f, 65504.0f)); }
#else
using GdnNaxActT = bfloat;
inline bfloat gdn_nax_st(float v) { return bfloat(v); }
#endif

struct Q4GdnPrefillParams { uint L, HK, HV, D, has_state, probe_at_t, start_tok, total_L; };
constant constexpr uint kQ4GdnSolFloats = 544u;
inline void gdn_split_half(float x, thread half& hi, thread half& lo) {
  const float xc = metal::clamp(x, -65504.0f, 65504.0f);
  hi = half(xc); lo = half(metal::clamp(xc - float(hi), -65504.0f, 65504.0f));
}
kernel void oxil_q4_gdn_scan_blk16_nax(
    const device GdnNaxActT* q [[buffer(0)]], const device GdnNaxActT* k [[buffer(1)]],
    const device GdnNaxActT* v [[buffer(2)]], const device float* sol_in [[buffer(3)]],
    const device float* state_in [[buffer(4)]], device GdnNaxActT* out [[buffer(5)]],
    device float* state_out [[buffer(6)]], device float* s_seam_out [[buffer(7)]],
    constant Q4GdnPrefillParams& p [[buffer(8)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D_FIX = 128u;
  const uint tile = tgp.x, hv = tgp.y;
  if (tile >= 2u || hv >= p.HV || p.L == 0u) return;
  const uint tid = sg * 32u + lane, dv_sg = tile * 64u + sg * 16u, kh = hv / (p.HV / p.HK), n_blks = (p.L + 15u) / 16u;
  alignas(16) threadgroup half kq_s[32u * 128u], cy_hi_s[32u * 16u], cy_lo_s[32u * 16u];
  alignas(16) threadgroup half s_hi_s[4u * 16u * 16u], s_lo_s[4u * 16u * 16u];
  alignas(16) threadgroup float work_s[4u * 16u * 32u];
  threadgroup float d_s[17u];
  threadgroup half* my_hi = s_hi_s + sg * 256u;
  threadgroup half* my_lo = s_lo_s + sg * 256u;
  threadgroup float* my_w = work_s + sg * 512u;
  const uint r_ln = lane & 15u, kh_ln = lane >> 4u;
  const size_t s_head = size_t(hv) * D_FIX * D_FIX;
  const device float* st_in = state_in + s_head + size_t(dv_sg + r_ln) * D_FIX;
  float s_reg[8][8];
  for (uint c = 0u; c < 8u; ++c) {
    const uint base_d = c * 16u + kh_ln * 8u;
    for (uint j = 0u; j < 8u; ++j) s_reg[c][j] = (p.has_state != 0u) ? st_in[base_d + j] : 0.0f;
  }
  auto ta_hi = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(my_hi, dextents<int, 2>{16, 16}, array<int, 2>{1, 16});
  auto ta_lo = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(my_lo, dextents<int, 2>{16, 16}, array<int, 2>{1, 16});
  auto tb_cy_hi = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(cy_hi_s, dextents<int, 2>{16, 32}, array<int, 2>{1, 16});
  auto tb_cy_lo = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(cy_lo_s, dextents<int, 2>{16, 32}, array<int, 2>{1, 16});
  constexpr auto desc_mo = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mo, execution_simdgroups<1>> op_mo;
  constexpr auto desc_uk = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_uk, execution_simdgroups<1>> op_uk;

  for (uint blk = 0u; blk < n_blks; ++blk) {
    const uint t0_loc = blk * 16u;
    const uint B = metal::min(16u, p.L - t0_loc);
    const uint t0 = p.start_tok + t0_loc;
    const device float* sol = sol_in + (size_t(hv) * size_t(n_blks) + size_t(blk)) * size_t(kQ4GdnSolFloats);

    for (uint idx = tid; idx < 16u * 128u; idx += 128u) {
      const uint r = idx >> 7u;
      const uint d = idx & 127u;
      if (r < B) {
        const size_t qko = (size_t(t0 + r) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(d);
        kq_s[r * 128u + d] = half(metal::clamp(float(k[qko]), -65504.0f, 65504.0f));
        kq_s[(16u + r) * 128u + d] = half(metal::clamp(float(q[qko]), -65504.0f, 65504.0f));
      } else {
        kq_s[r * 128u + d] = half(0.0h);
        kq_s[(16u + r) * 128u + d] = half(0.0h);
      }
    }
    for (uint idx = tid; idx < 512u; idx += 128u) {
      half hi, lo;
      gdn_split_half(sol[idx], hi, lo);
      cy_hi_s[idx] = hi;
      cy_lo_s[idx] = lo;
    }
    if (tid < 16u) d_s[tid] = sol[512u + tid];
    if (tid == 16u) d_s[16u] = sol[528u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. [M | O_prev] = (S_hi + S_lo) * [K | Q]^T
    auto tb_kq0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        kq_s, dextents<int, 2>{16, 32}, array<int, 2>{1, 128});
    auto acc_mo = op_mo.template get_destination_cooperative_tensor<decltype(ta_hi), decltype(tb_kq0), float>();
#pragma unroll
    for (ushort i = 0; i < acc_mo.get_capacity(); ++i) {
      if (acc_mo.is_valid_element(i)) acc_mo[i] = 0.0f;
    }
    for (uint c = 0u; c < 8u; ++c) {
      for (uint j = 0u; j < 8u; ++j) {
        half hi, lo;
        gdn_split_half(s_reg[c][j], hi, lo);
        my_hi[r_ln * 16u + kh_ln * 8u + j] = hi;
        my_lo[r_ln * 16u + kh_ln * 8u + j] = lo;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto tb_c = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
          kq_s + c * 16u, dextents<int, 2>{16, 32}, array<int, 2>{1, 128});
      op_mo.run(ta_hi, tb_c, acc_mo);
      op_mo.run(ta_lo, tb_c, acc_mo);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (ushort i = 0; i < acc_mo.get_capacity(); ++i) {
      if (!acc_mo.is_valid_element(i)) continue;
      auto idx = acc_mo.get_multidimensional_index(i);
      my_w[uint(idx[1]) * 32u + uint(idx[0])] = acc_mo[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. R = V - d * M -> split into (my_hi, my_lo); keep scaled O_prev in registers.
    float op_reg[8];
    for (uint j = 0u; j < 8u; ++j) {
      const uint t = kh_ln * 8u + j;
      float r_val = 0.0f;
      if (t < B) {
        const float vv = float(v[(size_t(t0 + t) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(dv_sg + r_ln)]);
        r_val = vv - d_s[t] * my_w[r_ln * 32u + t];
        op_reg[j] = d_s[t] * my_w[r_ln * 32u + 16u + t];
      } else {
        op_reg[j] = 0.0f;
      }
      half hi, lo;
      gdn_split_half(r_val, hi, lo);
      my_hi[r_ln * 16u + t] = hi;
      my_lo[r_ln * 16u + t] = lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. [U_dec | O1] = (R_hi + R_lo) * (CY_hi + CY_lo)^T
    auto acc_uo = op_mo.template get_destination_cooperative_tensor<decltype(ta_hi), decltype(tb_cy_hi), float>();
#pragma unroll
    for (ushort i = 0; i < acc_uo.get_capacity(); ++i) {
      if (acc_uo.is_valid_element(i)) acc_uo[i] = 0.0f;
    }
    op_mo.run(ta_hi, tb_cy_hi, acc_uo);
    op_mo.run(ta_lo, tb_cy_hi, acc_uo);
    op_mo.run(ta_hi, tb_cy_lo, acc_uo);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort i = 0; i < acc_uo.get_capacity(); ++i) {
      if (!acc_uo.is_valid_element(i)) continue;
      auto idx = acc_uo.get_multidimensional_index(i);
      my_w[uint(idx[1]) * 32u + uint(idx[0])] = acc_uo[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Write out = d * O_prev + O1 and split U_dec into (my_hi, my_lo).
    for (uint j = 0u; j < 8u; ++j) {
      const uint t = kh_ln * 8u + j;
      if (t < B) {
        out[(size_t(t0 + t) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(dv_sg + r_ln)] =
            gdn_nax_st(op_reg[j] + my_w[r_ln * 32u + 16u + t]);
      }
      half hi, lo;
      gdn_split_half(my_w[r_ln * 32u + t], hi, lo);
      my_hi[r_ln * 16u + t] = hi;
      my_lo[r_ln * 16u + t] = lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Update S = d_blk * S + (U_hi + U_lo) * K
    const float d_blk = d_s[16u];
    for (uint c = 0u; c < 8u; ++c) {
      auto tk_c = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
          kq_s + c * 16u, dextents<int, 2>{16, 16}, array<int, 2>{1, 128});
      auto acc_uk = op_uk.template get_destination_cooperative_tensor<decltype(ta_hi), decltype(tk_c), float>();
#pragma unroll
      for (ushort i = 0; i < acc_uk.get_capacity(); ++i) {
        if (acc_uk.is_valid_element(i)) acc_uk[i] = 0.0f;
      }
      op_uk.run(ta_hi, tk_c, acc_uk);
      op_uk.run(ta_lo, tk_c, acc_uk);
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort i = 0; i < acc_uk.get_capacity(); ++i) {
        if (!acc_uk.is_valid_element(i)) continue;
        auto idx = acc_uk.get_multidimensional_index(i);
        my_w[uint(idx[1]) * 16u + uint(idx[0])] = acc_uk[i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint j = 0u; j < 8u; ++j) {
        s_reg[c][j] = fma(s_reg[c][j], d_blk, my_w[r_ln * 16u + kh_ln * 8u + j]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.probe_at_t > 0u && (t0 + B) == p.probe_at_t) {
      device float* seam_dst = s_seam_out + s_head + size_t(dv_sg + r_ln) * D_FIX;
      for (uint c = 0u; c < 8u; ++c) {
        const uint base_d = c * 16u + kh_ln * 8u;
        for (uint j = 0u; j < 8u; ++j) seam_dst[base_d + j] = s_reg[c][j];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  device float* st_out = state_out + s_head + size_t(dv_sg + r_ln) * D_FIX;
  for (uint c = 0u; c < 8u; ++c) {
    const uint base_d = c * 16u + kh_ln * 8u;
    for (uint j = 0u; j < 8u; ++j) st_out[base_d + j] = s_reg[c][j];
  }
}
)";
  return src;
}

}  // namespace oxil::metal
