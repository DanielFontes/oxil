#pragma once

#include "qwen4_hc_ple.hpp"

#include <string>

namespace oxil::metal {

// Clean-room direct Metal shaders for Qwen4 `GatedDeltaNet` (GDN) decode/verify + GPU commit/rollback.
inline std::string build_qwen4_gdn_source(bool use_bf16_hw, bool act_is_f16) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += R"(
struct Q4GdnParams {
  uint L;
  uint HK;
  uint HV;
  uint D;
  uint is_tree;
  uint has_state;
  uint use_sigmoid_gate;
  float eps;
  uint a_log_dtype; // 0 = BF16, 1 = F16, 2 = F32
  uint write_state; // 1 = commit in-place (linear only), 0 = skip dead writes!
  uint step_chunk;  // 0 = full [0..L), >0 = parallel tgp.z step chunk size (write_state == 0 only)
  uint pad1;
  uint parent_packed[4];
  uint load_packed[4];
  uint save_packed[4];
};

inline int gdn_parent_of(constant Q4GdnParams& p, uint step) {
  return int(int8_t((p.parent_packed[step >> 2u] >> ((step & 3u) * 8u)) & 0xFFu));
}

inline float4 gdn_ld4(const device OxilActT* p) {
  const vec<OxilActT, 4> v = ((const device vec<OxilActT, 4>*)p)[0];
  return float4(act_ld(v.x), act_ld(v.y), act_ld(v.z), act_ld(v.w));
}
inline float4 gdn_tg_ld4(vec<OxilActT, 4> v) {
  return float4(act_ld(v.x), act_ld(v.y), act_ld(v.z), act_ld(v.w));
}
inline void gdn_st4(device OxilActT* p, float4 f) {
  ((device vec<OxilActT, 4>*)p)[0] = vec<OxilActT, 4>(act_st(f.x), act_st(f.y), act_st(f.z), act_st(f.w));
}
inline float4 gdn_round4(float4 f) {
  return float4(act_ld(act_st(f.x)), act_ld(act_st(f.y)), act_ld(act_st(f.z)), act_ld(act_st(f.w)));
}

// Zero-barrier 1-SG (`TG=32`, `float4`) GDN conv1d(K=4) + SiLU + L2-norm Q/K + dedicated beta/g TG (`D == 128`).
// Grid: {1, 2*HK + HV + 1, z_chunks}, TG: {32, 1, 1}. ZERO `threadgroup_barrier`s!
kernel void oxil_q4_gdn_prep_d128(
    const device OxilActT* conv_state [[buffer(0)]],
    const device OxilActT* fused [[buffer(1)]],
    const device OxilActT* conv_w [[buffer(2)]],
    const device uint8_t* a_log_raw [[buffer(3)]],
    const device OxilActT* dt_bias [[buffer(4)]],
    device OxilActT* q_out [[buffer(5)]],
    device OxilActT* k_out [[buffer(6)]],
    device OxilActT* v_out [[buffer(7)]],
    device float* g_out [[buffer(8)]],
    device OxilActT* beta_out [[buffer(9)]],
    device OxilActT* next_conv_out [[buffer(10)]],
    constant Q4GdnParams& p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D_FIX = 128u;
  const uint step_start = (p.step_chunk > 0u) ? (tgp.z * p.step_chunk) : 0u;
  const uint step_end = (p.step_chunk > 0u) ? metal::min(p.L, step_start + p.step_chunk) : p.L;
  if (step_start >= p.L) return;
  const uint tg = tgp.y;
  const size_t conv_dim = size_t(2u * p.HK + p.HV) * D_FIX;
  const size_t z_dim = size_t(p.HV) * D_FIX;
  const size_t f_stride = conv_dim + z_dim + size_t(2u * p.HV);

  if (tg == 2u * p.HK + p.HV) {
    for (uint h = lane; h < p.HV; h += 32u) {
      const float dtb = act_ld(dt_bias[h]);
      const float a_val = (p.a_log_dtype == 2u)
          ? reinterpret_cast<const device float*>(a_log_raw)[h]
          : w16_ld(reinterpret_cast<const device ushort*>(a_log_raw)[h], p.a_log_dtype == 1u);
      const float neg_exp_a = -metal::precise::exp(a_val);
      for (uint step = step_start; step < step_end; ++step) {
        const device OxilActT* f_tok = fused + size_t(step) * f_stride + conv_dim + z_dim;
        const float b_raw = act_ld(f_tok[h]);
        const float a_raw = act_ld(f_tok[size_t(p.HV) + size_t(h)]);
        beta_out[size_t(step) * size_t(p.HV) + size_t(h)] = act_st(oxil_sigmoid(b_raw));
        const float sum_t = act_ld(act_st(a_raw + dtb));
        const float sp_f = (sum_t > 0.0f)
            ? (sum_t + metal::precise::log(1.0f + metal::precise::exp(-sum_t)))
            : metal::precise::log(1.0f + metal::precise::exp(sum_t));
        g_out[size_t(step) * size_t(p.HV) + size_t(h)] = metal::precise::exp(neg_exp_a * act_ld(act_st(sp_f)));
      }
    }
    return;
  }

  const uint c = tg * D_FIX + lane * 4u;
  float4 s0, s1, s2;
  if (step_start == 0u) {
    s0 = gdn_ld4(conv_state + c);
    s1 = gdn_ld4(conv_state + conv_dim + c);
    s2 = gdn_ld4(conv_state + 2u * conv_dim + c);
  } else {
    const int p1 = (p.is_tree != 0u) ? gdn_parent_of(p, step_start) : (int(step_start) - 1);
    const int p2 = (p1 >= 0) ? ((p.is_tree != 0u) ? gdn_parent_of(p, uint(p1)) : (p1 - 1)) : -1;
    const int p3 = (p2 >= 0) ? ((p.is_tree != 0u) ? gdn_parent_of(p, uint(p2)) : (p2 - 1)) : -1;
    s2 = (p1 >= 0) ? gdn_ld4(fused + size_t(p1) * f_stride + c) : gdn_ld4(conv_state + 2u * conv_dim + c);
    s1 = (p2 >= 0) ? gdn_ld4(fused + size_t(p2) * f_stride + c)
                   : gdn_ld4(conv_state + (p1 >= 0 ? 2u : 1u) * conv_dim + c);
    s0 = (p3 >= 0) ? gdn_ld4(fused + size_t(p3) * f_stride + c)
                   : gdn_ld4(conv_state + (p2 >= 0 ? 2u : (p1 >= 0 ? 1u : 0u)) * conv_dim + c);
  }

  const device OxilActT* cw = conv_w + size_t(c) * 4u;
  const float4 w0 = float4(act_ld(cw[0]), act_ld(cw[4]), act_ld(cw[8]),  act_ld(cw[12]));
  const float4 w1 = float4(act_ld(cw[1]), act_ld(cw[5]), act_ld(cw[9]),  act_ld(cw[13]));
  const float4 w2 = float4(act_ld(cw[2]), act_ld(cw[6]), act_ld(cw[10]), act_ld(cw[14]));
  const float4 w3 = float4(act_ld(cw[3]), act_ld(cw[7]), act_ld(cw[11]), act_ld(cw[15]));
  const float inv_sqrt_d = act_ld(act_st(metal::rsqrt(float(D_FIX))));

  for (uint step = step_start; step < step_end; ++step) {
    if (p.is_tree != 0u && step > step_start) {
      const int p1 = gdn_parent_of(p, step);
      if (p1 != int(step) - 1) {
        const int p2 = (p1 >= 0) ? gdn_parent_of(p, uint(p1)) : -1;
        const int p3 = (p2 >= 0) ? gdn_parent_of(p, uint(p2)) : -1;
        s2 = (p1 >= 0) ? gdn_ld4(fused + size_t(p1) * f_stride + c) : gdn_ld4(conv_state + 2u * conv_dim + c);
        s1 = (p2 >= 0) ? gdn_ld4(fused + size_t(p2) * f_stride + c)
                       : gdn_ld4(conv_state + (p1 >= 0 ? 2u : 1u) * conv_dim + c);
        s0 = (p3 >= 0) ? gdn_ld4(fused + size_t(p3) * f_stride + c)
                       : gdn_ld4(conv_state + (p2 >= 0 ? 2u : (p1 >= 0 ? 1u : 0u)) * conv_dim + c);
      }
    }
    const float4 x3 = gdn_ld4(fused + size_t(step) * f_stride + c);
    const float4 y = gdn_round4(s0 * w0 + s1 * w1 + s2 * w2 + x3 * w3);
    const float4 yt = gdn_round4(float4(
        y.x * oxil_sigmoid(y.x), y.y * oxil_sigmoid(y.y),
        y.z * oxil_sigmoid(y.z), y.w * oxil_sigmoid(y.w)));
    s0 = s1; s1 = s2; s2 = x3;

    if (tg < p.HK) {
      const float inv = metal::rsqrt(simd_sum(metal::dot(yt, yt)) + 1e-6f);
      const float4 q_unit = gdn_round4(yt * inv);
      gdn_st4(q_out + (size_t(step) * size_t(p.HK) + size_t(tg)) * D_FIX + lane * 4u, q_unit * inv_sqrt_d);
    } else if (tg < 2u * p.HK) {
      const float inv = metal::rsqrt(simd_sum(metal::dot(yt, yt)) + 1e-6f);
      gdn_st4(k_out + (size_t(step) * size_t(p.HK) + size_t(tg - p.HK)) * D_FIX + lane * 4u, yt * inv);
    } else {
      gdn_st4(v_out + (size_t(step) * size_t(p.HV) + size_t(tg - 2u * p.HK)) * D_FIX + lane * 4u, yt);
    }
  }

  if (p.write_state != 0u && step_end == p.L) {
    gdn_st4(next_conv_out + c, s0);
    gdn_st4(next_conv_out + conv_dim + c, s1);
    gdn_st4(next_conv_out + 2u * conv_dim + c, s2);
  }
}

// 1-launch GDN conv1d(K=4) + SiLU + L2-norm Q/K + decay + beta (linear OR 2-branch tree!).
// Reads `conv_state [3, conv_dim]` WITHOUT mutating it; writes `next_conv_out [3, conv_dim]`.
// Grid: {1, 2*HK + HV, 1}, TG: {D, 1, 1} (D = 128 -> 4 SGs).
kernel void oxil_q4_gdn_prep(
    const device OxilActT* conv_state [[buffer(0)]],
    const device OxilActT* fused [[buffer(1)]],
    const device OxilActT* conv_w [[buffer(2)]],
    const device uint8_t* a_log_raw [[buffer(3)]],
    const device OxilActT* dt_bias [[buffer(4)]],
    device OxilActT* q_out [[buffer(5)]],
    device OxilActT* k_out [[buffer(6)]],
    device OxilActT* v_out [[buffer(7)]],
    device float* g_out [[buffer(8)]],
    device OxilActT* beta_out [[buffer(9)]],
    device OxilActT* next_conv_out [[buffer(10)]],
    constant Q4GdnParams& p [[buffer(11)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint c = tg * p.D + tid;
  const size_t conv_dim = size_t(2u * p.HK + p.HV) * size_t(p.D);
  const size_t z_dim = size_t(p.HV) * size_t(p.D);
  const size_t f_stride = conv_dim + z_dim + size_t(2u * p.HV);

  float s0 = act_ld(conv_state[c]);
  float s1 = act_ld(conv_state[conv_dim + c]);
  float s2 = act_ld(conv_state[2u * conv_dim + c]);

  const size_t w_off = size_t(c) * 4u;
  const float w0 = act_ld(conv_w[w_off]);
  const float w1 = act_ld(conv_w[w_off + 1u]);
  const float w2 = act_ld(conv_w[w_off + 2u]);
  const float w3 = act_ld(conv_w[w_off + 3u]);

  threadgroup float part[4];
  const uint n_sgs = p.D / 32u;

  for (uint step = 0u; step < p.L; ++step) {
    if (p.is_tree != 0u && step > 0u) {
      const int p1 = gdn_parent_of(p, step);
      if (p1 != int(step) - 1) {
        const int p2 = (p1 >= 0) ? gdn_parent_of(p, uint(p1)) : -1;
        const int p3 = (p2 >= 0) ? gdn_parent_of(p, uint(p2)) : -1;
        s2 = (p1 >= 0) ? act_ld(fused[size_t(p1) * f_stride + c]) : act_ld(conv_state[2u * conv_dim + c]);
        s1 = (p2 >= 0) ? act_ld(fused[size_t(p2) * f_stride + c])
                       : act_ld(conv_state[(p1 >= 0 ? 2u : 1u) * conv_dim + c]);
        s0 = (p3 >= 0) ? act_ld(fused[size_t(p3) * f_stride + c])
                       : act_ld(conv_state[(p2 >= 0 ? 2u : (p1 >= 0 ? 1u : 0u)) * conv_dim + c]);
      }
    }
    const device OxilActT* f_tok = fused + size_t(step) * f_stride;
    const float x3 = act_ld(f_tok[c]);
    const float y = act_ld(act_st(s0 * w0 + s1 * w1 + s2 * w2 + x3 * w3));
    const float yt = act_ld(act_st(y * oxil_sigmoid(y)));
    s0 = s1; s1 = s2; s2 = x3;

    if (tg < p.HK) {
      float ss = simd_sum(yt * yt);
      if (lane == 0u) part[sg] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float tot = 0.0f;
      for (uint i = 0u; i < n_sgs; ++i) tot += part[i];
      const float inv = metal::rsqrt(tot + 1e-6f);
      const float q_unit = act_ld(act_st(yt * inv));
      q_out[(size_t(step) * size_t(p.HK) + size_t(tg)) * size_t(p.D) + size_t(tid)] =
          act_st(q_unit * act_ld(act_st(metal::rsqrt(float(p.D)))));
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (tg < 2u * p.HK) {
      float ss = simd_sum(yt * yt);
      if (lane == 0u) part[sg] = ss;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float tot = 0.0f;
      for (uint i = 0u; i < n_sgs; ++i) tot += part[i];
      const float inv = metal::rsqrt(tot + 1e-6f);
      k_out[(size_t(step) * size_t(p.HK) + size_t(tg - p.HK)) * size_t(p.D) + size_t(tid)] =
          act_st(yt * inv);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      v_out[(size_t(step) * size_t(p.HV) + size_t(tg - 2u * p.HK)) * size_t(p.D) + size_t(tid)] =
          act_st(yt);
    }

    if (tg == 0u) {
      for (uint h = tid; h < p.HV; h += p.D) {
        const float b_raw = act_ld(f_tok[conv_dim + z_dim + size_t(h)]);
        const float a_raw = act_ld(f_tok[conv_dim + z_dim + size_t(p.HV) + size_t(h)]);
        beta_out[size_t(step) * size_t(p.HV) + size_t(h)] = act_st(oxil_sigmoid(b_raw));
        const float sum_t = act_ld(act_st(a_raw + act_ld(dt_bias[h])));
        const float sp_f = (sum_t > 0.0f)
            ? (sum_t + metal::precise::log(1.0f + metal::precise::exp(-sum_t)))
            : metal::precise::log(1.0f + metal::precise::exp(sum_t));
        const float a_val = (p.a_log_dtype == 2u)
            ? reinterpret_cast<const device float*>(a_log_raw)[h]
            : w16_ld(reinterpret_cast<const device ushort*>(a_log_raw)[h], p.a_log_dtype == 1u);
        g_out[size_t(step) * size_t(p.HV) + size_t(h)] =
            metal::precise::exp(-metal::precise::exp(a_val) * act_ld(act_st(sp_f)));
      }
    }
  }

  if (p.write_state != 0u) {
    next_conv_out[c] = act_st(s0);
    next_conv_out[conv_dim + c] = act_st(s1);
    next_conv_out[2u * conv_dim + c] = act_st(s2);
  }
}

// Shared 4-row interleaved register-resident GDN verify core (linear OR 1-fork-slot tree, zero `tg_saved`).
template <bool TREE_S1>
inline void gdn_verify_4row_impl(
    const device OxilActT* q,
    const device OxilActT* k,
    const device OxilActT* v,
    const device float* g,
    const device OxilActT* beta,
    const device float* state_in,
    device OxilActT* out,
    device float* state_out,
    constant Q4GdnParams& p,
    uint2 tgp,
    uint sg,
    uint lane,
    threadgroup vec<OxilActT, 4>* tg_q,
    threadgroup vec<OxilActT, 4>* tg_k,
    threadgroup OxilActT* tg_v,
    threadgroup float* tg_g,
    threadgroup float* tg_b) {
  constexpr uint D_FIX = 128u;
  constexpr uint DK4 = 32u;
  const uint tile = tgp.x;
  const uint hv = tgp.y;
  const uint tid = sg * 32u + lane;
  const uint steps = p.L;
  const uint dv_base = tile * 16u + sg * 4u;
  const uint kh = hv / (p.HV / p.HK);

  if (sg == 0u) {
    for (uint t = 0u; t < steps; ++t) {
      const size_t qk = (size_t(t) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(lane) * 4u;
      tg_q[t * 32u + lane] = ((const device vec<OxilActT, 4>*)(q + qk))[0];
    }
  } else if (sg == 1u) {
    for (uint t = 0u; t < steps; ++t) {
      const size_t qk = (size_t(t) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(lane) * 4u;
      tg_k[t * 32u + lane] = ((const device vec<OxilActT, 4>*)(k + qk))[0];
    }
  } else if (sg == 2u && lane < steps) {
    const size_t gb = size_t(lane) * size_t(p.HV) + size_t(hv);
    tg_g[lane] = g[gb];
    tg_b[lane] = act_ld(beta[gb]);
  }
  for (uint idx = tid; idx < steps * 16u; idx += 128u) {
    const uint vt_idx = idx >> 4u;
    const uint dv_loc = idx & 15u;
    tg_v[idx] = v[(size_t(vt_idx) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(tile * 16u + dv_loc)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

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
  float4 sv0 = float4(0.0f), sv1 = float4(0.0f), sv2 = float4(0.0f), sv3 = float4(0.0f);
  const uint dv_loc0 = sg * 4u;

  for (uint t = 0u; t < steps; ++t) {
    if (TREE_S1) {
      const uint ls = (p.load_packed[t >> 2u] >> ((t & 3u) * 8u)) & 0xFFu;
      if (ls == 0u) {
        s0 = sv0; s1 = sv1; s2 = sv2; s3 = sv3;
      } else if (ls == 0xFEu) {
        s0 = (p.has_state != 0u) ? st_in4[r0] : float4(0.0f);
        s1 = (p.has_state != 0u) ? st_in4[r1] : float4(0.0f);
        s2 = (p.has_state != 0u) ? st_in4[r2] : float4(0.0f);
        s3 = (p.has_state != 0u) ? st_in4[r3] : float4(0.0f);
      }
    }
    const float4 kt = gdn_tg_ld4(tg_k[t * 32u + lane]);
    const float4 qt = gdn_tg_ld4(tg_q[t * 32u + lane]);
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
      device OxilActT* op = out + (size_t(t) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(dv_base);
      op[0] = act_st(o0); op[1] = act_st(o1); op[2] = act_st(o2); op[3] = act_st(o3);
    }
    if (TREE_S1) {
      const uint ss = (p.save_packed[t >> 2u] >> ((t & 3u) * 8u)) & 0xFFu;
      if (ss == 0u) { sv0 = s0; sv1 = s1; sv2 = s2; sv3 = s3; }
    }
  }
  if (p.write_state != 0u) {
    device float4* st_out4 = reinterpret_cast<device float4*>(state_out) + s_head;
    st_out4[r0] = s0; st_out4[r1] = s1; st_out4[r2] = s2; st_out4[r3] = s3;
  }
}

// High-occupancy 4.4 KB SRAM (6x occupancy!), 4-row interleaved linear GDN verify (`L <= 8`).
kernel void oxil_q4_gdn_verify_l8(
    const device OxilActT* q [[buffer(0)]], const device OxilActT* k [[buffer(1)]],
    const device OxilActT* v [[buffer(2)]], const device float* g [[buffer(3)]],
    const device OxilActT* beta [[buffer(4)]], const device float* state_in [[buffer(5)]],
    device OxilActT* out [[buffer(6)]], device float* state_out [[buffer(7)]],
    constant Q4GdnParams& p [[buffer(8)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup vec<OxilActT, 4> tg_q[8 * 32];
  alignas(16) threadgroup vec<OxilActT, 4> tg_k[8 * 32];
  threadgroup OxilActT tg_v[8 * 16]; threadgroup float tg_g[8]; threadgroup float tg_b[8];
  gdn_verify_4row_impl<false>(q, k, v, g, beta, state_in, out, state_out, p, tgp, sg, lane, tg_q, tg_k, tg_v, tg_g, tg_b);
}

// High-occupancy 8.8 KB SRAM (3x occupancy!), 4-row interleaved linear GDN verify (`L <= 16`).
kernel void oxil_q4_gdn_verify_l16_lin(
    const device OxilActT* q [[buffer(0)]], const device OxilActT* k [[buffer(1)]],
    const device OxilActT* v [[buffer(2)]], const device float* g [[buffer(3)]],
    const device OxilActT* beta [[buffer(4)]], const device float* state_in [[buffer(5)]],
    device OxilActT* out [[buffer(6)]], device float* state_out [[buffer(7)]],
    constant Q4GdnParams& p [[buffer(8)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup vec<OxilActT, 4> tg_q[16 * 32];
  alignas(16) threadgroup vec<OxilActT, 4> tg_k[16 * 32];
  threadgroup OxilActT tg_v[16 * 16]; threadgroup float tg_g[16]; threadgroup float tg_b[16];
  gdn_verify_4row_impl<false>(q, k, v, g, beta, state_in, out, state_out, p, tgp, sg, lane, tg_q, tg_k, tg_v, tg_g, tg_b);
}

// High-occupancy 4.4 KB SRAM 4-row + register fork-slot GDN verify (`L <= 8, max_fork_slots == 1`).
kernel void oxil_q4_gdn_verify_tree_s1_l8(
    const device OxilActT* q [[buffer(0)]], const device OxilActT* k [[buffer(1)]],
    const device OxilActT* v [[buffer(2)]], const device float* g [[buffer(3)]],
    const device OxilActT* beta [[buffer(4)]], const device float* state_in [[buffer(5)]],
    device OxilActT* out [[buffer(6)]], device float* state_out [[buffer(7)]],
    constant Q4GdnParams& p [[buffer(8)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup vec<OxilActT, 4> tg_q[8 * 32];
  alignas(16) threadgroup vec<OxilActT, 4> tg_k[8 * 32];
  threadgroup OxilActT tg_v[8 * 16]; threadgroup float tg_g[8]; threadgroup float tg_b[8];
  gdn_verify_4row_impl<true>(q, k, v, g, beta, state_in, out, state_out, p, tgp, sg, lane, tg_q, tg_k, tg_v, tg_g, tg_b);
}

// High-occupancy 8.8 KB SRAM 4-row + register fork-slot GDN verify (`L <= 16, max_fork_slots == 1`).
kernel void oxil_q4_gdn_verify_tree_s1_l16(
    const device OxilActT* q [[buffer(0)]], const device OxilActT* k [[buffer(1)]],
    const device OxilActT* v [[buffer(2)]], const device float* g [[buffer(3)]],
    const device OxilActT* beta [[buffer(4)]], const device float* state_in [[buffer(5)]],
    device OxilActT* out [[buffer(6)]], device float* state_out [[buffer(7)]],
    constant Q4GdnParams& p [[buffer(8)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup vec<OxilActT, 4> tg_q[16 * 32];
  alignas(16) threadgroup vec<OxilActT, 4> tg_k[16 * 32];
  threadgroup OxilActT tg_v[16 * 16]; threadgroup float tg_g[16]; threadgroup float tg_b[16];
  gdn_verify_4row_impl<true>(q, k, v, g, beta, state_in, out, state_out, p, tgp, sg, lane, tg_q, tg_k, tg_v, tg_g, tg_b);
}

// Multi-fork-slot GDN verify core (`SLOTS == 3` -> 14,976 B <= 16 KB = 2 TGs/core; `SLOTS == 4` fallback).
template <uint SLOTS>
inline void gdn_verify_saved_impl(
    const device OxilActT* q, const device OxilActT* k,
    const device OxilActT* v, const device float* g,
    const device OxilActT* beta, const device float* state_in,
    device OxilActT* out, device float* state_out,
    constant Q4GdnParams& p, uint2 tgp, uint sg, uint lane,
    threadgroup vec<OxilActT, 4>* tg_q, threadgroup vec<OxilActT, 4>* tg_k,
    threadgroup OxilActT* tg_v, threadgroup float* tg_g, threadgroup float* tg_b,
    threadgroup float4* tg_saved) {
  constexpr uint ROWS_SG = 4u, D_FIX = 128u, DK4 = 32u;
  const uint tile = tgp.x, hv = tgp.y, tid = sg * 32u + lane, steps = p.L;
  const uint dv_base = tile * 16u + sg * ROWS_SG;
  const uint kh = hv / (p.HV / p.HK);
  if (sg == 0u) {
    for (uint t = 0u; t < steps; ++t) {
      const size_t qk = (size_t(t) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(lane) * 4u;
      tg_q[t * 32u + lane] = ((const device vec<OxilActT, 4>*)(q + qk))[0];
    }
  } else if (sg == 1u) {
    for (uint t = 0u; t < steps; ++t) {
      const size_t qk = (size_t(t) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(lane) * 4u;
      tg_k[t * 32u + lane] = ((const device vec<OxilActT, 4>*)(k + qk))[0];
    }
  } else if (sg == 2u && lane < steps) {
    const size_t gb = size_t(lane) * size_t(p.HV) + size_t(hv);
    tg_g[lane] = g[gb];
    tg_b[lane] = act_ld(beta[gb]);
  }
  for (uint idx = tid; idx < steps * 16u; idx += 128u) {
    const uint vt_idx = idx >> 4u, dv_loc = idx & 15u;
    tg_v[idx] = v[(size_t(vt_idx) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(tile * 16u + dv_loc)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t s_head = size_t(hv) * D_FIX * DK4;
  const device float4* st_in4 = reinterpret_cast<const device float4*>(state_in) + s_head;
  device float4* st_out4 = reinterpret_cast<device float4*>(state_out) + s_head;
  for (uint r = 0u; r < ROWS_SG; ++r) {
    const uint dv = dv_base + r, dv_loc = sg * ROWS_SG + r;
    const size_t row_off = size_t(dv) * DK4 + size_t(lane);
    float4 s = (p.has_state != 0u) ? st_in4[row_off] : float4(0.0f);
    for (uint t = 0u; t < steps; ++t) {
      if (p.is_tree != 0u) {
        const uint ls = (p.load_packed[t >> 2u] >> ((t & 3u) * 8u)) & 0xFFu;
        if (ls < SLOTS) s = tg_saved[(ls * 4u + sg) * 32u + lane];
        else if (ls == 0xFEu) s = (p.has_state != 0u) ? st_in4[row_off] : float4(0.0f);
      }
      const float4 kt = gdn_tg_ld4(tg_k[t * 32u + lane]);
      s *= tg_g[t];
      const float kv = simd_sum(metal::dot(s, kt));
      s += ((act_ld(tg_v[t * 16u + dv_loc]) - kv) * tg_b[t]) * kt;
      const float o = simd_sum(metal::dot(s, gdn_tg_ld4(tg_q[t * 32u + lane])));
      if (lane == 0u) out[(size_t(t) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(dv)] = act_st(o);
      if (p.is_tree != 0u) {
        const uint ss = (p.save_packed[t >> 2u] >> ((t & 3u) * 8u)) & 0xFFu;
        if (ss < SLOTS) tg_saved[(ss * 4u + sg) * 32u + lane] = s;
      }
    }
    if (p.write_state != 0u) st_out4[row_off] = s;
  }
}

// 14,976 B (<= 16 KB -> 2 TGs/core!) FP32 GDN verify covering ALL light-first DFS trees (`max_fork_slots <= 3`).
kernel void oxil_q4_gdn_verify_s3(
    const device OxilActT* q [[buffer(0)]], const device OxilActT* k [[buffer(1)]],
    const device OxilActT* v [[buffer(2)]], const device float* g [[buffer(3)]],
    const device OxilActT* beta [[buffer(4)]], const device float* state_in [[buffer(5)]],
    device OxilActT* out [[buffer(6)]], device float* state_out [[buffer(7)]],
    constant Q4GdnParams& p [[buffer(8)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup vec<OxilActT, 4> tg_q[16 * 32];
  alignas(16) threadgroup vec<OxilActT, 4> tg_k[16 * 32];
  threadgroup OxilActT tg_v[16 * 16]; threadgroup float tg_g[16]; threadgroup float tg_b[16];
  alignas(16) threadgroup float4 tg_saved[3 * 4 * 32];
  gdn_verify_saved_impl<3u>(q, k, v, g, beta, state_in, out, state_out, p, tgp, sg, lane,
                            tg_q, tg_k, tg_v, tg_g, tg_b, tg_saved);
}

// 4-slot fallback FP32 GDN verify for arbitrary non-light-first trees (`max_fork_slots == 4`).
kernel void oxil_q4_gdn_verify(
    const device OxilActT* q [[buffer(0)]], const device OxilActT* k [[buffer(1)]],
    const device OxilActT* v [[buffer(2)]], const device float* g [[buffer(3)]],
    const device OxilActT* beta [[buffer(4)]], const device float* state_in [[buffer(5)]],
    device OxilActT* out [[buffer(6)]], device float* state_out [[buffer(7)]],
    constant Q4GdnParams& p [[buffer(8)]], uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup vec<OxilActT, 4> tg_q[16 * 32];
  alignas(16) threadgroup vec<OxilActT, 4> tg_k[16 * 32];
  threadgroup OxilActT tg_v[16 * 16]; threadgroup float tg_g[16]; threadgroup float tg_b[16];
  alignas(16) threadgroup float4 tg_saved[4 * 4 * 32];
  gdn_verify_saved_impl<4u>(q, k, v, g, beta, state_in, out, state_out, p, tgp, sg, lane,
                            tg_q, tg_k, tg_v, tg_g, tg_b, tg_saved);
}

// Zero-barrier 1-SG (`TG=32`, `float4`) fused RMSNorm + SiLU/sigmoid gate (`D == 128`).
// Keeps `xv` in registers across norm -> gate -> store (2x less DRAM, ZERO `threadgroup_barrier`!).
// Grid: {1, L * HV, 1}, TG: {32, 1, 1}.
kernel void oxil_q4_gdn_norm_gate_d128(
    const device OxilActT* x [[buffer(0)]],
    const device OxilActT* w [[buffer(1)]],
    const device OxilActT* fused [[buffer(2)]],
    device OxilActT* out [[buffer(3)]],
    constant Q4GdnParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint D_FIX = 128u;
  const uint row = tgp.y;
  const uint seq_t = row / p.HV;
  const uint head_h = row % p.HV;
  if (seq_t >= p.L) return;
  const size_t conv_dim = size_t(2u * p.HK + p.HV) * D_FIX;
  const size_t f_stride = conv_dim + size_t(p.HV) * D_FIX + size_t(2u * p.HV);
  const uint k0 = lane * 4u;
  const float4 xv = gdn_ld4(x + size_t(row) * D_FIX + k0);
  const float inv = metal::rsqrt(simd_sum(metal::dot(xv, xv)) * (1.0f / 128.0f) + p.eps);
  const float4 wv = gdn_ld4(w + k0);
  const float4 y = gdn_round4(xv * inv * wv);
  const float4 gv = gdn_ld4(fused + size_t(seq_t) * f_stride + conv_dim + size_t(head_h) * D_FIX + k0);
  const float4 sgv = float4(oxil_sigmoid(gv.x), oxil_sigmoid(gv.y), oxil_sigmoid(gv.z), oxil_sigmoid(gv.w));
  const float4 act = (p.use_sigmoid_gate != 0u) ? sgv : (gv * sgv);
  gdn_st4(out + size_t(row) * D_FIX + k0, y * act);
}

// Fused RMSNorm (`norm_weight`, standard NOT zero-centered!) + SiLU/sigmoid gate reading z directly
// from `fused [L, conv_dim + z_dim + 2*HV]`.
// Grid: {1, L * HV, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_gdn_norm_gate(
    const device OxilActT* x [[buffer(0)]],
    const device OxilActT* w [[buffer(1)]],
    const device OxilActT* fused [[buffer(2)]],
    device OxilActT* out [[buffer(3)]],
    constant Q4GdnParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  const uint seq_t = row / p.HV;
  const uint head_h = row % p.HV;
  if (seq_t >= p.L) return;
  const size_t conv_dim = size_t(2u * p.HK + p.HV) * size_t(p.D);
  const size_t f_stride = conv_dim + size_t(p.HV) * size_t(p.D) + size_t(2u * p.HV);
  const device OxilActT* xp = x + size_t(row) * size_t(p.D);
  const device OxilActT* gp = fused + size_t(seq_t) * f_stride + conv_dim + size_t(head_h) * size_t(p.D);
  device OxilActT* op = out + size_t(row) * size_t(p.D);

  float ss = 0.0f;
  for (uint k = tid; k < p.D; k += 128u) {
    const float v = act_ld(xp[k]);
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  threadgroup float part[4];
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = part[0] + part[1] + part[2] + part[3];
  const float inv = metal::rsqrt(tot / float(p.D) + p.eps);

  for (uint k = tid; k < p.D; k += 128u) {
    const float y = act_ld(act_st(act_ld(xp[k]) * inv * act_ld(w[k])));
    const float gv = act_ld(gp[k]);
    const float s = oxil_sigmoid(gv);
    const float act = (p.use_sigmoid_gate != 0u) ? s : (gv * s);
    op[k] = act_st(y * act);
  }
}

struct Q4GdnCommitParams {
  uint HK;
  uint HV;
  uint D;
  uint keep;
  uint has_state;
  uint pad0;
  uint pad1;
  uint pad2;
  uint commit_idx[16];
};

// State-only GDN commit/rollback: replays ONLY `commit_idx[0..keep)` in-place into `state`!
// Grid: {8, HV, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_gdn_commit_state(
    const device OxilActT* k [[buffer(0)]],
    const device OxilActT* v [[buffer(1)]],
    const device float* g [[buffer(2)]],
    const device OxilActT* beta [[buffer(3)]],
    device float* state [[buffer(4)]],
    constant Q4GdnCommitParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint ROWS_SG = 4u;
  constexpr uint D_FIX = 128u;
  constexpr uint DK4 = 32u;
  const uint tile = tgp.x;
  const uint hv = tgp.y;
  const uint tid = sg * 32u + lane;
  const uint keep = p.keep;
  const uint dv_base = tile * 16u + sg * ROWS_SG;
  const uint kh = hv / (p.HV / p.HK);

  alignas(16) threadgroup vec<OxilActT, 4> tg_k[16 * 32];
  threadgroup OxilActT tg_v[16 * 16];
  threadgroup float tg_g[16];
  threadgroup float tg_b[16];

  if (sg == 0u) {
    for (uint i = 0u; i < keep; ++i) {
      const uint src = p.commit_idx[i];
      const size_t qk = (size_t(src) * size_t(p.HK) + size_t(kh)) * D_FIX + size_t(lane) * 4u;
      tg_k[i * 32u + lane] = ((const device vec<OxilActT, 4>*)(k + qk))[0];
    }
  } else if (sg == 1u && lane < keep) {
    const uint src = p.commit_idx[lane];
    const size_t gb = size_t(src) * size_t(p.HV) + size_t(hv);
    tg_g[lane] = g[gb];
    tg_b[lane] = act_ld(beta[gb]);
  }
  for (uint idx = tid; idx < keep * 16u; idx += 128u) {
    const uint i = idx >> 4u;
    const uint dv_loc = idx & 15u;
    const uint src = p.commit_idx[i];
    tg_v[idx] = v[(size_t(src) * size_t(p.HV) + size_t(hv)) * D_FIX + size_t(tile * 16u + dv_loc)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t s_head = size_t(hv) * D_FIX * DK4;
  device float4* st4 = reinterpret_cast<device float4*>(state) + s_head;
  const size_t r0 = size_t(dv_base + 0u) * DK4 + size_t(lane);
  const size_t r1 = size_t(dv_base + 1u) * DK4 + size_t(lane);
  const size_t r2 = size_t(dv_base + 2u) * DK4 + size_t(lane);
  const size_t r3 = size_t(dv_base + 3u) * DK4 + size_t(lane);
  float4 s0 = (p.has_state != 0u) ? st4[r0] : float4(0.0f);
  float4 s1 = (p.has_state != 0u) ? st4[r1] : float4(0.0f);
  float4 s2 = (p.has_state != 0u) ? st4[r2] : float4(0.0f);
  float4 s3 = (p.has_state != 0u) ? st4[r3] : float4(0.0f);
  const uint dv_loc0 = sg * 4u;
  for (uint i = 0u; i < keep; ++i) {
    const float4 kt = gdn_tg_ld4(tg_k[i * 32u + lane]);
    const float gi = tg_g[i];
    const float bi = tg_b[i];
    s0 *= gi; s1 *= gi; s2 *= gi; s3 *= gi;
    const float kv0 = simd_sum(metal::dot(s0, kt));
    const float kv1 = simd_sum(metal::dot(s1, kt));
    const float kv2 = simd_sum(metal::dot(s2, kt));
    const float kv3 = simd_sum(metal::dot(s3, kt));
    s0 += ((act_ld(tg_v[i * 16u + dv_loc0 + 0u]) - kv0) * bi) * kt;
    s1 += ((act_ld(tg_v[i * 16u + dv_loc0 + 1u]) - kv1) * bi) * kt;
    s2 += ((act_ld(tg_v[i * 16u + dv_loc0 + 2u]) - kv2) * bi) * kt;
    s3 += ((act_ld(tg_v[i * 16u + dv_loc0 + 3u]) - kv3) * bi) * kt;
  }
  st4[r0] = s0; st4[r1] = s1; st4[r2] = s2; st4[r3] = s3;
}

// Updates `conv_state [3, conv_dim]` in-place from `[prev_conv | fused_qkv[commit_idx[0..keep)]]`.
// Grid: {ceil(conv_dim / 256), 1, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_gdn_commit_conv(
    device OxilActT* conv_state [[buffer(0)]],
    const device OxilActT* fused_qkv [[buffer(1)]],
    constant Q4GdnCommitParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint conv_dim = (2u * p.HK + p.HV) * p.D;
  const uint c = tgp.x * 256u + tid;
  if (c >= conv_dim) return;
  const size_t f_stride = size_t(conv_dim) + size_t(p.HV) * size_t(p.D) + size_t(2u * p.HV);
  OxilActT s[3];
  for (uint i = 0u; i < 3u; ++i) {
    const uint pos = p.keep + i;
    if (pos < 3u) {
      s[i] = conv_state[size_t(pos) * size_t(conv_dim) + size_t(c)];
    } else {
      const uint src = p.commit_idx[pos - 3u];
      s[i] = fused_qkv[size_t(src) * f_stride + size_t(c)];
    }
  }
  conv_state[c] = s[0];
  conv_state[size_t(conv_dim) + size_t(c)] = s[1];
  conv_state[2u * size_t(conv_dim) + size_t(c)] = s[2];
}
)";
  return src;
}

}  // namespace oxil::metal
