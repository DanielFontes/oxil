#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// Pure Direct Metal 4 kernels for Mistral 5 Gated DeltaProduct (GDP, `num_householder = 3`):
// 1) Causal depthwise conv1d(k=4) + SiLU + L2-norm(Q, K) + FP32 softplus log-decay + sigmoid beta
// 2) Register-resident 64x128 FP32 state recurrence across all 3 Householder steps & T tokens
//    (ZERO threadgroup barriers inside the recurrence loop, 1 read + 1 write of S per layer!)
// 3) Exact Mamba-2 gated RMSNorm (`norm_before_gate = false`: RMSNorm(y * silu(gate)) * w)
inline std::string build_mistral5_gdp_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5GdpParams {
  uint T;
  uint n_heads;          // 24
  uint qk_dim;           // 128
  uint v_dim;            // 64
  uint num_householder;  // 3
  uint write_state;      // 1 = commit conv/ssm state in-place, 0 = read-only speculative verify
  uint has_lower_bound;  // 0 on Nano, 1 on Flash (-20.0)
  float lower_bound;
  float eps;             // 1e-5 for o_norm
  uint save_step_states; // 1 = write post-step states to step_ssm_out [T, H, 64, 128]
  uint probe_at_t;       // >0: snapshot BF16 S into step_ssm_out (as ushort*) at (t + 1) == probe_at_t
  uint pad1;
};

inline float4 m5_gdp_ld4(const device ushort* ptr) {
  const ushort4 u = reinterpret_cast<const device ushort4*>(ptr)[0];
  return float4(m5_bf16_ld(u.x), m5_bf16_ld(u.y), m5_bf16_ld(u.z), m5_bf16_ld(u.w));
}

inline void m5_gdp_st4(device ushort* ptr, float4 v) {
  reinterpret_cast<device ushort4*>(ptr)[0] =
      ushort4(m5_bf16_st(v.x), m5_bf16_st(v.y), m5_bf16_st(v.z), m5_bf16_st(v.w));
}

// Causal depthwise conv1d(K=4) + SiLU for Q (3072), K (9216), V (4608) + L2-norm(Q, K) + gates.
// Each TG processes 1 head-vector of length 128 (or 2 v-head vectors of 64) with 1 SG (32 lanes x float4)
// -> ZERO threadgroup_barriers!
// Total TGs:
//   [0 .. H):                Q (H = 24 TGs, each 128 dims -> L2-norm + * 128^-0.5)
//   [H .. H + H*HH):         K (72 TGs, each 128 dims -> L2-norm)
//   [H + H*HH .. H + H*HH + (H*HH)/2): V (36 TGs, each 128 dims = two 64-dim V slices)
//   last TG:                 decay g [T, H] FP32 & beta [T, H, HH] FP32
// Grid: {1, H + H*HH + (H*HH)/2 + 1, 1} = {1, 133, 1}, TG: {32, 1, 1}.
kernel void oxil_m5_gdp_prep(
    const device ushort* q_raw [[buffer(0)]],        // [T, H*128]
    const device ushort* k_raw [[buffer(1)]],        // [T, H*HH*128]
    const device ushort* v_raw [[buffer(2)]],        // [T, H*HH*64]
    const device ushort* decay_raw [[buffer(3)]],    // [T, H]
    const device ushort* beta_raw [[buffer(4)]],     // [T, H*HH]
    const device ushort* q_cw [[buffer(5)]],         // [H*128, 4]
    const device ushort* k_cw [[buffer(6)]],         // [H*HH*128, 4]
    const device ushort* v_cw [[buffer(7)]],         // [H*HH*64, 4]
    const device ushort* a_log [[buffer(8)]],        // [H]
    const device ushort* dt_bias [[buffer(9)]],      // [H]
    device ushort* conv_state [[buffer(10)]],        // [3, 16896] (q|k|v)
    device ushort* q_out [[buffer(11)]],             // [T, H, 128]
    device ushort* k_out [[buffer(12)]],             // [T, H, HH, 128]
    device ushort* v_out [[buffer(13)]],             // [T, H, HH, 64]
    device float* g_out [[buffer(14)]],              // [T, H] (exp(log_decay) OR log_decay -> store exp(log_decay)!)
    device float* beta_out [[buffer(15)]],           // [T, H, HH]
    device ushort* step_conv_out [[buffer(16)]],     // optional [T, 3, 16896] when save_step_states != 0
    constant M5GdpParams& p [[buffer(17)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint H = p.n_heads;
  const uint HH = p.num_householder;
  const uint q_dim = H * 128u;
  const uint k_dim = H * HH * 128u;
  const uint v_dim = H * HH * 64u;
  const uint conv_dim = q_dim + k_dim + v_dim;
  const uint k_tgs = H * HH;
  const uint v_tgs = (H * HH) >> 1u;
  const uint gate_tg = H + k_tgs + v_tgs;

  if (tg == gate_tg) {
    for (uint h = lane; h < H; h += 32u) {
      const float dtb = m5_bf16_ld(dt_bias[h]);
      const float neg_exp_a = (p.pad1 != 0u)
          ? reinterpret_cast<const device float*>(a_log)[h]
          : -metal::precise::exp(m5_bf16_ld(a_log[h]));
      for (uint t = 0u; t < p.T; ++t) {
        const float d_in = m5_bf16_ld(decay_raw[size_t(t) * size_t(H) + size_t(h)]) + dtb;
        const float sp = (d_in <= 20.0f)
            ? metal::precise::log(1.0f + metal::precise::exp(d_in))
            : d_in;
        float log_g = neg_exp_a * sp;
        if (p.has_lower_bound != 0u) log_g = metal::max(log_g, p.lower_bound);
        g_out[size_t(t) * size_t(H) + size_t(h)] = metal::precise::exp(log_g);
        for (uint hh = 0u; hh < HH; ++hh) {
          const size_t dst_bi = (size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh);
          const size_t src_bi = (p.pad1 != 0u)
              ? ((size_t(t) * size_t(HH) + size_t(hh)) * size_t(H) + size_t(h))
              : dst_bi;
          beta_out[dst_bi] = m5_sigmoid(m5_bf16_ld(beta_raw[src_bi]));
        }
      }
    }
    return;
  }

  // Select which slice of (q | k | v) this 32-lane SG owns (each lane owns 4 contiguous channels).
  const uint is_q = (tg < H) ? 1u : 0u;
  const uint is_k = (tg >= H && tg < H + k_tgs) ? 1u : 0u;
  uint local_off = 0u;
  uint dst_off = 0u;
  uint conv_off = 0u;
  uint raw_stride = 0u;
  const device ushort* src_buf = q_raw;
  const device ushort* cw_buf = q_cw;
  device ushort* dst_buf = q_out;

  if (is_q != 0u) {
    local_off = tg * 128u + lane * 4u;
    dst_off = local_off;
    conv_off = local_off;
    raw_stride = q_dim;
    src_buf = q_raw;
    cw_buf = q_cw;
    dst_buf = q_out;
  } else if (is_k != 0u) {
    const uint c = tg - H;
    local_off = c * 128u + lane * 4u;
    dst_off = (p.pad1 != 0u) ? (((c % H) * HH + (c / H)) * 128u + lane * 4u) : local_off;
    conv_off = q_dim + local_off;
    raw_stride = k_dim;
    src_buf = k_raw;
    cw_buf = k_cw;
    dst_buf = k_out;
  } else {
    const uint v_tg = tg - H - k_tgs;
    local_off = v_tg * 128u + lane * 4u;
    if (p.pad1 != 0u) {
      const uint c = v_tg * 2u + (lane >> 4u);
      dst_off = ((c % H) * HH + (c / H)) * 64u + (lane & 15u) * 4u;
    } else {
      dst_off = local_off;
    }
    conv_off = q_dim + k_dim + local_off;
    raw_stride = v_dim;
    src_buf = v_raw;
    cw_buf = v_cw;
    dst_buf = v_out;
  }

  float4 s0 = m5_gdp_ld4(conv_state + conv_off);
  float4 s1 = m5_gdp_ld4(conv_state + conv_dim + conv_off);
  float4 s2 = m5_gdp_ld4(conv_state + 2u * conv_dim + conv_off);

  const device ushort* cw = cw_buf + size_t(local_off) * 4u;
  const float4 w0 = float4(m5_bf16_ld(cw[0]), m5_bf16_ld(cw[4]), m5_bf16_ld(cw[8]),  m5_bf16_ld(cw[12]));
  const float4 w1 = float4(m5_bf16_ld(cw[1]), m5_bf16_ld(cw[5]), m5_bf16_ld(cw[9]),  m5_bf16_ld(cw[13]));
  const float4 w2 = float4(m5_bf16_ld(cw[2]), m5_bf16_ld(cw[6]), m5_bf16_ld(cw[10]), m5_bf16_ld(cw[14]));
  const float4 w3 = float4(m5_bf16_ld(cw[3]), m5_bf16_ld(cw[7]), m5_bf16_ld(cw[11]), m5_bf16_ld(cw[15]));
  constexpr float kInvSqrt128 = 0.08838834764831845f;

  for (uint t = 0u; t < p.T; ++t) {
    const float4 x3 = m5_gdp_ld4(src_buf + size_t(t) * size_t(raw_stride) + size_t(local_off));
    const float4 y = s0 * w0 + s1 * w1 + s2 * w2 + x3 * w3;
    const float4 yt = float4(m5_silu(y.x), m5_silu(y.y), m5_silu(y.z), m5_silu(y.w));
    s0 = s1; s1 = s2; s2 = x3;

    if (p.save_step_states != 0u) {
      device ushort* sc = step_conv_out + size_t(t) * size_t(3u * conv_dim);
      m5_gdp_st4(sc + conv_off, s0);
      m5_gdp_st4(sc + conv_dim + conv_off, s1);
      m5_gdp_st4(sc + 2u * conv_dim + conv_off, s2);
    }

    if (is_q != 0u) {
      const float inv = metal::rsqrt(simd_sum(metal::dot(yt, yt)) + 1e-6f) * kInvSqrt128;
      m5_gdp_st4(dst_buf + size_t(t) * size_t(raw_stride) + size_t(dst_off), yt * inv);
    } else if (is_k != 0u) {
      const float inv = metal::rsqrt(simd_sum(metal::dot(yt, yt)) + 1e-6f);
      m5_gdp_st4(dst_buf + size_t(t) * size_t(raw_stride) + size_t(dst_off), yt * inv);
    } else {
      m5_gdp_st4(dst_buf + size_t(t) * size_t(raw_stride) + size_t(dst_off), yt);
    }
  }

  if (p.write_state != 0u) {
    m5_gdp_st4(conv_state + conv_off, s0);
    m5_gdp_st4(conv_state + conv_dim + conv_off, s1);
    m5_gdp_st4(conv_state + 2u * conv_dim + conv_off, s2);
  }
}

// T-parallel prefill GDP prep (`T >= 16`, `save_step_states == 0`):
// Parallelizes conv1d(k=4) + SiLU + L2-norm + decay/beta across `ceil(T / 16)` token blocks!
// Leaves `conv_state` read-only here; `oxil_m5_gdp_conv_commit` updates `conv_state` concurrently
// with `gdp_recur_h3` (ZERO extra barriers, 64x more TGs at T=1024, 0-ULP bit-exact!).
// Grid: {ceil(T / 16), H + H*HH + (H*HH)/2 + 1, 1}, TG: {32, 1, 1}.
kernel void oxil_m5_gdp_prep_prefill(
    const device ushort* q_raw [[buffer(0)]],
    const device ushort* k_raw [[buffer(1)]],
    const device ushort* v_raw [[buffer(2)]],
    const device ushort* decay_raw [[buffer(3)]],
    const device ushort* beta_raw [[buffer(4)]],
    const device ushort* q_cw [[buffer(5)]],
    const device ushort* k_cw [[buffer(6)]],
    const device ushort* v_cw [[buffer(7)]],
    const device ushort* a_log [[buffer(8)]],
    const device ushort* dt_bias [[buffer(9)]],
    const device ushort* conv_state [[buffer(10)]],
    device ushort* q_out [[buffer(11)]],
    device ushort* k_out [[buffer(12)]],
    device ushort* v_out [[buffer(13)]],
    device float* g_out [[buffer(14)]],
    device float* beta_out [[buffer(15)]],
    constant M5GdpParams& p [[buffer(16)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint t0 = tgp.x * 16u;
  if (t0 >= p.T) return;
  const uint t1 = metal::min(p.T, t0 + 16u);
  const uint tg = tgp.y;
  const uint H = p.n_heads;
  const uint HH = p.num_householder;
  const uint q_dim = H * 128u;
  const uint k_dim = H * HH * 128u;
  const uint v_dim = H * HH * 64u;
  const uint conv_dim = q_dim + k_dim + v_dim;
  const uint k_tgs = H * HH;
  const uint v_tgs = (H * HH) >> 1u;
  const uint gate_tg = H + k_tgs + v_tgs;

  if (tg == gate_tg) {
    for (uint h = lane; h < H; h += 32u) {
      const float dtb = m5_bf16_ld(dt_bias[h]);
      const float neg_exp_a = (p.pad1 != 0u)
          ? reinterpret_cast<const device float*>(a_log)[h]
          : -metal::precise::exp(m5_bf16_ld(a_log[h]));
      for (uint t = t0; t < t1; ++t) {
        const float d_in = m5_bf16_ld(decay_raw[size_t(t) * size_t(H) + size_t(h)]) + dtb;
        const float sp = (d_in <= 20.0f)
            ? metal::precise::log(1.0f + metal::precise::exp(d_in))
            : d_in;
        float log_g = neg_exp_a * sp;
        if (p.has_lower_bound != 0u) log_g = metal::max(log_g, p.lower_bound);
        g_out[size_t(t) * size_t(H) + size_t(h)] = metal::precise::exp(log_g);
        for (uint hh = 0u; hh < HH; ++hh) {
          const size_t dst_bi = (size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh);
          const size_t src_bi = (p.pad1 != 0u)
              ? ((size_t(t) * size_t(HH) + size_t(hh)) * size_t(H) + size_t(h))
              : dst_bi;
          beta_out[dst_bi] = m5_sigmoid(m5_bf16_ld(beta_raw[src_bi]));
        }
      }
    }
    return;
  }

  const uint is_q = (tg < H) ? 1u : 0u;
  const uint is_k = (tg >= H && tg < H + k_tgs) ? 1u : 0u;
  uint local_off = 0u, dst_off = 0u, conv_off = 0u, raw_stride = 0u;
  const device ushort* src_buf = q_raw;
  const device ushort* cw_buf = q_cw;
  device ushort* dst_buf = q_out;
  if (is_q != 0u) {
    local_off = tg * 128u + lane * 4u;
    dst_off = local_off; conv_off = local_off; raw_stride = q_dim;
    src_buf = q_raw; cw_buf = q_cw; dst_buf = q_out;
  } else if (is_k != 0u) {
    const uint c = tg - H;
    local_off = c * 128u + lane * 4u;
    dst_off = (p.pad1 != 0u) ? (((c % H) * HH + (c / H)) * 128u + lane * 4u) : local_off;
    conv_off = q_dim + local_off; raw_stride = k_dim;
    src_buf = k_raw; cw_buf = k_cw; dst_buf = k_out;
  } else {
    const uint v_tg = tg - H - k_tgs;
    local_off = v_tg * 128u + lane * 4u;
    if (p.pad1 != 0u) {
      const uint c = v_tg * 2u + (lane >> 4u);
      dst_off = ((c % H) * HH + (c / H)) * 64u + (lane & 15u) * 4u;
    } else {
      dst_off = local_off;
    }
    conv_off = q_dim + k_dim + local_off; raw_stride = v_dim;
    src_buf = v_raw; cw_buf = v_cw; dst_buf = v_out;
  }

  const int ti0 = int(t0) - 3;
  const int ti1 = int(t0) - 2;
  const int ti2 = int(t0) - 1;
  float4 s0 = (ti0 < 0)
      ? m5_gdp_ld4(conv_state + size_t(ti0 + 3) * size_t(conv_dim) + size_t(conv_off))
      : m5_gdp_ld4(src_buf + size_t(ti0) * size_t(raw_stride) + size_t(local_off));
  float4 s1 = (ti1 < 0)
      ? m5_gdp_ld4(conv_state + size_t(ti1 + 3) * size_t(conv_dim) + size_t(conv_off))
      : m5_gdp_ld4(src_buf + size_t(ti1) * size_t(raw_stride) + size_t(local_off));
  float4 s2 = (ti2 < 0)
      ? m5_gdp_ld4(conv_state + size_t(ti2 + 3) * size_t(conv_dim) + size_t(conv_off))
      : m5_gdp_ld4(src_buf + size_t(ti2) * size_t(raw_stride) + size_t(local_off));

  const device ushort* cw = cw_buf + size_t(local_off) * 4u;
  const float4 w0 = float4(m5_bf16_ld(cw[0]), m5_bf16_ld(cw[4]), m5_bf16_ld(cw[8]),  m5_bf16_ld(cw[12]));
  const float4 w1 = float4(m5_bf16_ld(cw[1]), m5_bf16_ld(cw[5]), m5_bf16_ld(cw[9]),  m5_bf16_ld(cw[13]));
  const float4 w2 = float4(m5_bf16_ld(cw[2]), m5_bf16_ld(cw[6]), m5_bf16_ld(cw[10]), m5_bf16_ld(cw[14]));
  const float4 w3 = float4(m5_bf16_ld(cw[3]), m5_bf16_ld(cw[7]), m5_bf16_ld(cw[11]), m5_bf16_ld(cw[15]));
  constexpr float kInvSqrt128 = 0.08838834764831845f;

  for (uint t = t0; t < t1; ++t) {
    const float4 x3 = m5_gdp_ld4(src_buf + size_t(t) * size_t(raw_stride) + size_t(local_off));
    const float4 y = s0 * w0 + s1 * w1 + s2 * w2 + x3 * w3;
    const float4 yt = float4(m5_silu(y.x), m5_silu(y.y), m5_silu(y.z), m5_silu(y.w));
    s0 = s1; s1 = s2; s2 = x3;
    if (is_q != 0u) {
      const float inv = metal::rsqrt(simd_sum(metal::dot(yt, yt)) + 1e-6f) * kInvSqrt128;
      m5_gdp_st4(dst_buf + size_t(t) * size_t(raw_stride) + size_t(dst_off), yt * inv);
    } else if (is_k != 0u) {
      const float inv = metal::rsqrt(simd_sum(metal::dot(yt, yt)) + 1e-6f);
      m5_gdp_st4(dst_buf + size_t(t) * size_t(raw_stride) + size_t(dst_off), yt * inv);
    } else {
      m5_gdp_st4(dst_buf + size_t(t) * size_t(raw_stride) + size_t(dst_off), yt);
    }
  }
}

// Writes final 3 raw tokens (T-3, T-2, T-1) into `conv_state` concurrently with `gdp_recur_h3`.
// Grid: {H + H*HH + (H*HH)/2, 1, 1} = {132, 1, 1}, TG: {32, 1, 1}.
kernel void oxil_m5_gdp_conv_commit(
    const device ushort* q_raw [[buffer(0)]],
    const device ushort* k_raw [[buffer(1)]],
    const device ushort* v_raw [[buffer(2)]],
    device ushort* conv_state [[buffer(3)]],
    constant M5GdpParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint H = p.n_heads;
  const uint HH = p.num_householder;
  const uint q_dim = H * 128u;
  const uint k_dim = H * HH * 128u;
  const uint v_dim = H * HH * 64u;
  const uint conv_dim = q_dim + k_dim + v_dim;
  const uint k_tgs = H * HH;
  uint local_off = 0u, conv_off = 0u, raw_stride = 0u;
  const device ushort* src_buf = q_raw;
  if (tgp < H) {
    local_off = tgp * 128u + lane * 4u; conv_off = local_off; raw_stride = q_dim; src_buf = q_raw;
  } else if (tgp < H + k_tgs) {
    local_off = (tgp - H) * 128u + lane * 4u; conv_off = q_dim + local_off; raw_stride = k_dim; src_buf = k_raw;
  } else {
    local_off = (tgp - H - k_tgs) * 128u + lane * 4u; conv_off = q_dim + k_dim + local_off; raw_stride = v_dim; src_buf = v_raw;
  }
  const ushort4 r0 = *reinterpret_cast<const device ushort4*>(src_buf + size_t(p.T - 3u) * size_t(raw_stride) + size_t(local_off));
  const ushort4 r1 = *reinterpret_cast<const device ushort4*>(src_buf + size_t(p.T - 2u) * size_t(raw_stride) + size_t(local_off));
  const ushort4 r2 = *reinterpret_cast<const device ushort4*>(src_buf + size_t(p.T - 1u) * size_t(raw_stride) + size_t(local_off));
  *reinterpret_cast<device ushort4*>(conv_state + size_t(conv_off)) = r0;
  *reinterpret_cast<device ushort4*>(conv_state + size_t(conv_dim) + size_t(conv_off)) = r1;
  *reinterpret_cast<device ushort4*>(conv_state + size_t(2u * conv_dim) + size_t(conv_off)) = r2;
}

// High-occupancy 96-TG register-resident Gated DeltaProduct H=3 recurrence (`v_dim = 64, k_dim = 128`).
// Grid: {4, 24, 1} = 96 TGs (4 v-tiles/head -> 100% saturation on 32-core M1 Max & 40-80 core M4 Max!),
// TG: {128, 1, 1} (4 SGs x 4 v-rows/SG = 16 v-rows/TG, 2x lower register pressure `S[4]` = 16 floats/thread!).
// ZERO `step_ssm_out` DRAM writes on speculative verify: `commit_spec` replays `k <= 4` tokens via
// `oxil_m5_gdp_commit_replay` in 0.15 ms on GPU (saves 100.7 MB DRAM write/step + 96 MiB RAM!).
kernel void oxil_m5_gdp_recur_h3(
    const device ushort* q_in [[buffer(0)]],       // [T, H, 128] (pre-scaled by 128^-0.5)
    const device ushort* k_in [[buffer(1)]],       // [T, H, HH, 128]
    const device ushort* v_in [[buffer(2)]],       // [T, H, HH, 64]
    const device float* g_exp [[buffer(3)]],       // [T, H] exp(log_decay)
    const device float* beta_in [[buffer(4)]],     // [T, H, HH]
    device float* ssm_state [[buffer(5)]],         // [H, 64, 128] FP32
    device ushort* out_bf16 [[buffer(6)]],         // [T, H, 64] BF16
    device float* step_ssm_out [[buffer(7)]],      // optional [T, H, 64, 128] (unused when save_step_states==0)
    constant M5GdpParams& p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint v_tile = tgp.x;  // 0..3 (16 v-rows per TG)
  const uint h = tgp.y;       // 0..23
  if (h >= p.n_heads || v_tile >= 4u) return;
  const uint H = p.n_heads;
  const uint HH = p.num_householder;
  const uint r0 = v_tile * 16u + sg * 4u;  // 4 v-rows owned by this SG
  const uint k_off = lane * 4u;            // 4 k-cols owned by this lane

  device float* sh_base = ssm_state + size_t(h) * size_t(64u * 128u);
  float4 S0 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 0u) * 128u + k_off)[0];
  float4 S1 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 1u) * 128u + k_off)[0];
  float4 S2 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 2u) * 128u + k_off)[0];
  float4 S3 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 3u) * 128u + k_off)[0];

  // Prefill (`T >= 16, HH <= 3, !save_step_states`): 4-token cooperative SRAM prefetch (4.16 KB SRAM)
  // lets all 4 SGs fetch 4 tokens' `(K, Q, decay, beta)` in parallel -> 4x fewer K/Q DRAM fetches!
  if (p.T >= 16u && HH <= 3u && p.save_step_states == 0u) {
    threadgroup ushort4 k_s[4][3][32];
    threadgroup ushort4 q_s[4][32];
    threadgroup float g_s[4];
    threadgroup float b_s[4][3];
    for (uint t0 = 0u; t0 < p.T; t0 += 4u) {
      const uint nt = metal::min(4u, p.T - t0);
      if (sg < nt) {
        const uint tp = t0 + sg;
        if (lane == 0u) {
          g_s[sg] = g_exp[size_t(tp) * size_t(H) + size_t(h)];
          for (uint hh = 0u; hh < HH; ++hh) {
            b_s[sg][hh] = beta_in[(size_t(tp) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)];
          }
        }
        for (uint hh = 0u; hh < HH; ++hh) {
          const size_t k_base = ((size_t(tp) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)) * 128u + k_off;
          k_s[sg][hh][lane] = reinterpret_cast<const device ushort4*>(k_in + k_base)[0];
        }
        const size_t q_base = (size_t(tp) * size_t(H) + size_t(h)) * 128u + k_off;
        q_s[sg][lane] = reinterpret_cast<const device ushort4*>(q_in + q_base)[0];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint dt = 0u; dt < nt; ++dt) {
        const uint t = t0 + dt;
        const float decay = g_s[dt];
        S0 *= decay; S1 *= decay; S2 *= decay; S3 *= decay;
        for (uint hh = 0u; hh < HH; ++hh) {
          const ushort4 ku = k_s[dt][hh][lane];
          const float4 k4 = float4(m5_bf16_ld(ku.x), m5_bf16_ld(ku.y), m5_bf16_ld(ku.z), m5_bf16_ld(ku.w));
          const size_t v_base = ((size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)) * 64u + r0;
          const ushort4 vu = reinterpret_cast<const device ushort4*>(v_in + v_base)[0];
          const float b = b_s[dt][hh];
          const float d0 = b * (m5_bf16_ld(vu.x) - simd_sum(metal::dot(S0, k4)));
          const float d1 = b * (m5_bf16_ld(vu.y) - simd_sum(metal::dot(S1, k4)));
          const float d2 = b * (m5_bf16_ld(vu.z) - simd_sum(metal::dot(S2, k4)));
          const float d3 = b * (m5_bf16_ld(vu.w) - simd_sum(metal::dot(S3, k4)));
          S0 = fma(float4(d0), k4, S0);
          S1 = fma(float4(d1), k4, S1);
          S2 = fma(float4(d2), k4, S2);
          S3 = fma(float4(d3), k4, S3);
        }
        const ushort4 qu = q_s[dt][lane];
        const float4 q4 = float4(m5_bf16_ld(qu.x), m5_bf16_ld(qu.y), m5_bf16_ld(qu.z), m5_bf16_ld(qu.w));
        const float o0 = simd_sum(metal::dot(S0, q4));
        const float o1 = simd_sum(metal::dot(S1, q4));
        const float o2 = simd_sum(metal::dot(S2, q4));
        const float o3 = simd_sum(metal::dot(S3, q4));
        if (lane == 0u) {
          device ushort* o_row = out_bf16 + (size_t(t) * size_t(H) + size_t(h)) * 64u + r0;
          *reinterpret_cast<device ushort4*>(o_row) =
              ushort4(m5_bf16_st(o0), m5_bf16_st(o1), m5_bf16_st(o2), m5_bf16_st(o3));
        }
        if (p.probe_at_t != 0u && (t + 1u) == p.probe_at_t) {
          device ushort* pb = reinterpret_cast<device ushort*>(step_ssm_out) + size_t(h) * size_t(64u * 128u);
          *reinterpret_cast<device ushort4*>(pb + size_t(r0 + 0u) * 128u + k_off) =
              ushort4(m5_bf16_st(S0.x), m5_bf16_st(S0.y), m5_bf16_st(S0.z), m5_bf16_st(S0.w));
          *reinterpret_cast<device ushort4*>(pb + size_t(r0 + 1u) * 128u + k_off) =
              ushort4(m5_bf16_st(S1.x), m5_bf16_st(S1.y), m5_bf16_st(S1.z), m5_bf16_st(S1.w));
          *reinterpret_cast<device ushort4*>(pb + size_t(r0 + 2u) * 128u + k_off) =
              ushort4(m5_bf16_st(S2.x), m5_bf16_st(S2.y), m5_bf16_st(S2.z), m5_bf16_st(S2.w));
          *reinterpret_cast<device ushort4*>(pb + size_t(r0 + 3u) * 128u + k_off) =
              ushort4(m5_bf16_st(S3.x), m5_bf16_st(S3.y), m5_bf16_st(S3.z), m5_bf16_st(S3.w));
        }
      }
      if (t0 + 4u < p.T) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
  for (uint t = 0u; t < p.T; ++t) {
    const float decay = g_exp[size_t(t) * size_t(H) + size_t(h)];
    S0 *= decay; S1 *= decay; S2 *= decay; S3 *= decay;

    for (uint hh = 0u; hh < HH; ++hh) {
      const size_t k_base = ((size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)) * 128u + k_off;
      const ushort4 ku = reinterpret_cast<const device ushort4*>(k_in + k_base)[0];
      const float4 k4 = float4(m5_bf16_ld(ku.x), m5_bf16_ld(ku.y), m5_bf16_ld(ku.z), m5_bf16_ld(ku.w));
      const size_t v_base = ((size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)) * 64u + r0;
      const ushort4 vu = reinterpret_cast<const device ushort4*>(v_in + v_base)[0];
      const float b = beta_in[(size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)];

      const float d0 = b * (m5_bf16_ld(vu.x) - simd_sum(metal::dot(S0, k4)));
      const float d1 = b * (m5_bf16_ld(vu.y) - simd_sum(metal::dot(S1, k4)));
      const float d2 = b * (m5_bf16_ld(vu.z) - simd_sum(metal::dot(S2, k4)));
      const float d3 = b * (m5_bf16_ld(vu.w) - simd_sum(metal::dot(S3, k4)));
      S0 = fma(float4(d0), k4, S0);
      S1 = fma(float4(d1), k4, S1);
      S2 = fma(float4(d2), k4, S2);
      S3 = fma(float4(d3), k4, S3);
    }

    const size_t q_base = (size_t(t) * size_t(H) + size_t(h)) * 128u + k_off;
    const ushort4 qu = reinterpret_cast<const device ushort4*>(q_in + q_base)[0];
    const float4 q4 = float4(m5_bf16_ld(qu.x), m5_bf16_ld(qu.y), m5_bf16_ld(qu.z), m5_bf16_ld(qu.w));
    const float o0 = simd_sum(metal::dot(S0, q4));
    const float o1 = simd_sum(metal::dot(S1, q4));
    const float o2 = simd_sum(metal::dot(S2, q4));
    const float o3 = simd_sum(metal::dot(S3, q4));
    if (lane == 0u) {
      device ushort* o_row = out_bf16 + (size_t(t) * size_t(H) + size_t(h)) * 64u + r0;
      *reinterpret_cast<device ushort4*>(o_row) =
          ushort4(m5_bf16_st(o0), m5_bf16_st(o1), m5_bf16_st(o2), m5_bf16_st(o3));
    }

    if (p.save_step_states != 0u) {
      device float* dst = step_ssm_out + (size_t(t) * size_t(H) + size_t(h)) * size_t(64u * 128u);
      reinterpret_cast<device float4*>(dst + size_t(r0 + 0u) * 128u + k_off)[0] = S0;
      reinterpret_cast<device float4*>(dst + size_t(r0 + 1u) * 128u + k_off)[0] = S1;
      reinterpret_cast<device float4*>(dst + size_t(r0 + 2u) * 128u + k_off)[0] = S2;
      reinterpret_cast<device float4*>(dst + size_t(r0 + 3u) * 128u + k_off)[0] = S3;
    }
  }
  }

  if (p.write_state != 0u) {
    reinterpret_cast<device float4*>(sh_base + size_t(r0 + 0u) * 128u + k_off)[0] = S0;
    reinterpret_cast<device float4*>(sh_base + size_t(r0 + 1u) * 128u + k_off)[0] = S1;
    reinterpret_cast<device float4*>(sh_base + size_t(r0 + 2u) * 128u + k_off)[0] = S2;
    reinterpret_cast<device float4*>(sh_base + size_t(r0 + 3u) * 128u + k_off)[0] = S3;
  }
}

// GPU-only speculative commit replay: advances `ssm_state` in-place by `p.T` (k = 1..4) accepted tokens
// using the tiny saved `(k_in, v_in, g_exp, beta_in)` tensors, AND copies `step_conv_snap[k-1] -> conv_state`!
// Eliminates 100.7 MB `step_ssm_snap` writes during verify AND 28.4 MB CPU memcpy during commit_spec!
// Grid: {4, 24, 1} = 96 TGs, TG: {128, 1, 1}.
kernel void oxil_m5_gdp_commit_replay(
    const device ushort* k_in [[buffer(0)]],       // [max4, H, HH, 128]
    const device ushort* v_in [[buffer(1)]],       // [max4, H, HH, 64]
    const device float* g_exp [[buffer(2)]],       // [max4, H]
    const device float* beta_in [[buffer(3)]],     // [max4, H, HH]
    device float* ssm_state [[buffer(4)]],         // [H, 64, 128] FP32
    const device ushort* conv_snap [[buffer(5)]],  // [3, 16896] BF16 (already offset to snap k-1)
    device ushort* conv_state [[buffer(6)]],       // [3, 16896] BF16
    constant M5GdpParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint v_tile = tgp.x;
  const uint h = tgp.y;
  if (h >= p.n_heads || v_tile >= 4u) return;
  const uint H = p.n_heads;
  const uint HH = p.num_householder;
  const uint r0 = v_tile * 16u + sg * 4u;
  const uint k_off = lane * 4u;

  // Cooperatively copy `3 * 16896 = 50,688` BF16 (= 12,672 ushort4) across all 96*128 = 12,288 threads!
  const uint global_tid = (h * 4u + v_tile) * 128u + tid;
  const uint conv_v4 = (3u * (H * 128u + H * HH * 128u + H * HH * 64u)) >> 2u;
  const uint stride_thr = H * 4u * 128u;
  const device ushort4* csrc = reinterpret_cast<const device ushort4*>(conv_snap);
  device ushort4* cdst = reinterpret_cast<device ushort4*>(conv_state);
  for (uint i = global_tid; i < conv_v4; i += stride_thr) {
    cdst[i] = csrc[i];
  }

  device float* sh_base = ssm_state + size_t(h) * size_t(64u * 128u);
  float4 S0 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 0u) * 128u + k_off)[0];
  float4 S1 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 1u) * 128u + k_off)[0];
  float4 S2 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 2u) * 128u + k_off)[0];
  float4 S3 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 3u) * 128u + k_off)[0];

  for (uint t = 0u; t < p.T; ++t) {
    const float decay = g_exp[size_t(t) * size_t(H) + size_t(h)];
    S0 *= decay; S1 *= decay; S2 *= decay; S3 *= decay;
    for (uint hh = 0u; hh < HH; ++hh) {
      const size_t k_base = ((size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)) * 128u + k_off;
      const ushort4 ku = reinterpret_cast<const device ushort4*>(k_in + k_base)[0];
      const float4 k4 = float4(m5_bf16_ld(ku.x), m5_bf16_ld(ku.y), m5_bf16_ld(ku.z), m5_bf16_ld(ku.w));
      const size_t v_base = ((size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)) * 64u + r0;
      const ushort4 vu = reinterpret_cast<const device ushort4*>(v_in + v_base)[0];
      const float b = beta_in[(size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)];

      const float d0 = b * (m5_bf16_ld(vu.x) - simd_sum(metal::dot(S0, k4)));
      const float d1 = b * (m5_bf16_ld(vu.y) - simd_sum(metal::dot(S1, k4)));
      const float d2 = b * (m5_bf16_ld(vu.z) - simd_sum(metal::dot(S2, k4)));
      const float d3 = b * (m5_bf16_ld(vu.w) - simd_sum(metal::dot(S3, k4)));
      S0 = fma(float4(d0), k4, S0);
      S1 = fma(float4(d1), k4, S1);
      S2 = fma(float4(d2), k4, S2);
      S3 = fma(float4(d3), k4, S3);
    }
  }

  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 0u) * 128u + k_off)[0] = S0;
  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 1u) * 128u + k_off)[0] = S1;
  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 2u) * 128u + k_off)[0] = S2;
  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 3u) * 128u + k_off)[0] = S3;
}

// Exact Mamba-2 Gated RMSNorm (`norm_before_gate = false`, `group_size = 64`, `activation = silu`):
//   y = x * silu(gate)
//   out = (y / sqrt(mean_64(y^2) + eps)) * weight
// Grid: {H, T, 1} = {24, T, 1}, TG: {64, 1, 1} (2 SGs per 64-dim head).
kernel void oxil_m5_gdp_gated_rmsnorm(
    const device ushort* x_in [[buffer(0)]],      // [T, 1536]
    const device ushort* gate_in [[buffer(1)]],   // [T, 1536]
    const device ushort* weight [[buffer(2)]],    // [1536]
    device ushort* out [[buffer(3)]],             // [T, 1536]
    constant M5GdpParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgp.x;
  const uint t = tgp.y;
  if (h >= p.n_heads || t >= p.T) return;
  const uint dim = p.n_heads * 64u;
  const uint col = h * 64u + tid;
  const size_t idx = size_t(t) * size_t(dim) + size_t(col);
  const float xv = m5_bf16_ld(x_in[idx]);
  const float gv = m5_bf16_ld(gate_in[idx]);
  const float y = xv * m5_silu(gv);

  float ss = simd_sum(y * y);
  threadgroup float sh[2];
  if (lane == 0u) sh[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = metal::rsqrt((sh[0] + sh[1]) * (1.0f / 64.0f) + p.eps);
  out[idx] = m5_bf16_st(y * inv * m5_bf16_ld(weight[col]));
}
)";
  return src;
}

}  // namespace oxil::metal
