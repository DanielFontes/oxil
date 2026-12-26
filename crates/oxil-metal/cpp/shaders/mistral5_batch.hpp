#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// Pure Direct Metal 4 continuous-batching (`B = 1..32`) kernels for Mistral 5 (`NemoChonk`):
// 1) `oxil_m5_gdp_prep_batch`: pointer-table batched causal conv1d(k=4) + SiLU + L2-norm + gates
//    (1 dispatch across all B streams, 100% bit-exact vs `oxil_m5_gdp_prep(T=1)`!)
// 2) `oxil_m5_gdp_recur_h3_batch`: pointer-table batched H=3 Householder recurrence
//    (grid {4, 24, B} = 96*B TGs, 100% bit-exact vs `oxil_m5_gdp_recur_h3(T=1)`!)
// 3) `oxil_m5_bf16_gemm_m8` & `oxil_m5_fp8_gemm_m8`: skinny `BM=8, BN=64, BK=64` MMA for
//    `T = 5..15` (all 4 SGs active along BN=64, 4x smaller As, 2x lower register pressure!).
inline std::string build_mistral5_batch_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5BatchGdpParams {
  uint B;
  uint n_heads;          // 24
  uint qk_dim;           // 128
  uint v_dim;            // 64
  uint num_householder;  // 3
  uint has_lower_bound;
  float lower_bound;
  float eps;
};

struct M5BatchLinParams {
  uint T;
  uint N;
  uint K;
  uint apply_relu2;
  uint out_f32;
  uint scale_is_f32;
  float clamp_scale;
  float inv_clamp_scale;
};

inline float4 m5_bgdp_ld4(const device ushort* ptr) {
  const ushort4 u = reinterpret_cast<const device ushort4*>(ptr)[0];
  return float4(m5_bf16_ld(u.x), m5_bf16_ld(u.y), m5_bf16_ld(u.z), m5_bf16_ld(u.w));
}

inline void m5_bgdp_st4(device ushort* ptr, float4 v) {
  reinterpret_cast<device ushort4*>(ptr)[0] =
      ushort4(m5_bf16_st(v.x), m5_bf16_st(v.y), m5_bf16_st(v.z), m5_bf16_st(v.w));
}

// Batched GDP prep across B independent streams (`T = 1` per stream, pointer-table conv_state).
// Grid: {B, H + H*HH + (H*HH)/2 + 1, 1} = {B, 133, 1}, TG: {32, 1, 1}.
kernel void oxil_m5_gdp_prep_batch(
    const device ushort* q_raw [[buffer(0)]],        // [B, H*128]
    const device ushort* k_raw [[buffer(1)]],        // [B, H*HH*128]
    const device ushort* v_raw [[buffer(2)]],        // [B, H*HH*64]
    const device ushort* decay_raw [[buffer(3)]],    // [B, H]
    const device ushort* beta_raw [[buffer(4)]],     // [B, H*HH]
    const device ushort* q_cw [[buffer(5)]],         // [H*128, 4]
    const device ushort* k_cw [[buffer(6)]],         // [H*HH*128, 4]
    const device ushort* v_cw [[buffer(7)]],         // [H*HH*64, 4]
    const device ushort* a_log [[buffer(8)]],        // [H]
    const device ushort* dt_bias [[buffer(9)]],      // [H]
    const device uint64_t* conv_ptrs [[buffer(10)]], // [B] -> each [3, 16896] BF16
    device ushort* q_out [[buffer(11)]],             // [B, H, 128]
    device ushort* k_out [[buffer(12)]],             // [B, H, HH, 128]
    device ushort* v_out [[buffer(13)]],             // [B, H, HH, 64]
    device float* g_out [[buffer(14)]],              // [B, H]
    device float* beta_out [[buffer(15)]],           // [B, H, HH]
    constant M5BatchGdpParams& p [[buffer(16)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint b = tgp.x;
  const uint tg = tgp.y;
  if (b >= p.B) return;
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
      const float neg_exp_a = ((p.has_lower_bound & 2u) != 0u)
          ? reinterpret_cast<const device float*>(a_log)[h]
          : -metal::precise::exp(m5_bf16_ld(a_log[h]));
      const float d_in = m5_bf16_ld(decay_raw[size_t(b) * size_t(H) + size_t(h)]) + dtb;
      const float sp = (d_in <= 20.0f)
          ? metal::precise::log(1.0f + metal::precise::exp(d_in))
          : d_in;
      float log_g = neg_exp_a * sp;
      if ((p.has_lower_bound & 1u) != 0u) log_g = metal::max(log_g, p.lower_bound);
      g_out[size_t(b) * size_t(H) + size_t(h)] = metal::precise::exp(log_g);
      const bool is_gguf = (p.has_lower_bound & 2u) != 0u;
      for (uint hh = 0u; hh < HH; ++hh) {
        const size_t dst_bi = (size_t(b) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh);
        const size_t src_bi = is_gguf
            ? ((size_t(b) * size_t(HH) + size_t(hh)) * size_t(H) + size_t(h))
            : dst_bi;
        beta_out[dst_bi] = m5_sigmoid(m5_bf16_ld(beta_raw[src_bi]));
      }
    }
    return;
  }

  const uint is_q = (tg < H) ? 1u : 0u;
  const uint is_k = (tg >= H && tg < H + k_tgs) ? 1u : 0u;
  const bool is_gguf = (p.has_lower_bound & 2u) != 0u;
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
    dst_off = is_gguf ? (((c % H) * HH + (c / H)) * 128u + lane * 4u) : local_off;
    conv_off = q_dim + local_off;
    raw_stride = k_dim;
    src_buf = k_raw;
    cw_buf = k_cw;
    dst_buf = k_out;
  } else {
    const uint v_tg = tg - H - k_tgs;
    local_off = v_tg * 128u + lane * 4u;
    if (is_gguf) {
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

  device ushort* conv_state = reinterpret_cast<device ushort*>(conv_ptrs[b]);
  const float4 s0 = m5_bgdp_ld4(conv_state + conv_off);
  const float4 s1 = m5_bgdp_ld4(conv_state + conv_dim + conv_off);
  const float4 s2 = m5_bgdp_ld4(conv_state + 2u * conv_dim + conv_off);

  const device ushort* cw = cw_buf + size_t(local_off) * 4u;
  const float4 w0 = float4(m5_bf16_ld(cw[0]), m5_bf16_ld(cw[4]), m5_bf16_ld(cw[8]),  m5_bf16_ld(cw[12]));
  const float4 w1 = float4(m5_bf16_ld(cw[1]), m5_bf16_ld(cw[5]), m5_bf16_ld(cw[9]),  m5_bf16_ld(cw[13]));
  const float4 w2 = float4(m5_bf16_ld(cw[2]), m5_bf16_ld(cw[6]), m5_bf16_ld(cw[10]), m5_bf16_ld(cw[14]));
  const float4 w3 = float4(m5_bf16_ld(cw[3]), m5_bf16_ld(cw[7]), m5_bf16_ld(cw[11]), m5_bf16_ld(cw[15]));
  constexpr float kInvSqrt128 = 0.08838834764831845f;

  const float4 x3 = m5_bgdp_ld4(src_buf + size_t(b) * size_t(raw_stride) + size_t(local_off));
  const float4 y = s0 * w0 + s1 * w1 + s2 * w2 + x3 * w3;
  const float4 yt = float4(m5_silu(y.x), m5_silu(y.y), m5_silu(y.z), m5_silu(y.w));

  m5_bgdp_st4(conv_state + conv_off, s1);
  m5_bgdp_st4(conv_state + conv_dim + conv_off, s2);
  m5_bgdp_st4(conv_state + 2u * conv_dim + conv_off, x3);

  if (is_q != 0u) {
    const float inv = metal::rsqrt(simd_sum(metal::dot(yt, yt)) + 1e-6f) * kInvSqrt128;
    m5_bgdp_st4(dst_buf + size_t(b) * size_t(raw_stride) + size_t(dst_off), yt * inv);
  } else if (is_k != 0u) {
    const float inv = metal::rsqrt(simd_sum(metal::dot(yt, yt)) + 1e-6f);
    m5_bgdp_st4(dst_buf + size_t(b) * size_t(raw_stride) + size_t(dst_off), yt * inv);
  } else {
    m5_bgdp_st4(dst_buf + size_t(b) * size_t(raw_stride) + size_t(dst_off), yt);
  }
}

// Batched GDP H=3 recurrence across B independent streams (`T = 1` per stream, pointer-table ssm_state).
// Grid: {4, 24, B}, TG: {128, 1, 1}.
kernel void oxil_m5_gdp_recur_h3_batch(
    const device ushort* q_in [[buffer(0)]],        // [B, H, 128]
    const device ushort* k_in [[buffer(1)]],        // [B, H, HH, 128]
    const device ushort* v_in [[buffer(2)]],        // [B, H, HH, 64]
    const device float* g_exp [[buffer(3)]],        // [B, H]
    const device float* beta_in [[buffer(4)]],      // [B, H, HH]
    const device uint64_t* ssm_ptrs [[buffer(5)]],  // [B] -> each [H, 64, 128] FP32
    device ushort* out_bf16 [[buffer(6)]],          // [B, H, 64] BF16
    constant M5BatchGdpParams& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint v_tile = tgp.x;
  const uint h = tgp.y;
  const uint b = tgp.z;
  if (b >= p.B || h >= p.n_heads || v_tile >= 4u) return;
  const uint H = p.n_heads;
  const uint HH = p.num_householder;
  const uint r0 = v_tile * 16u + sg * 4u;
  const uint k_off = lane * 4u;

  device float* ssm_state = reinterpret_cast<device float*>(ssm_ptrs[b]);
  device float* sh_base = ssm_state + size_t(h) * size_t(64u * 128u);
  float4 S0 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 0u) * 128u + k_off)[0];
  float4 S1 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 1u) * 128u + k_off)[0];
  float4 S2 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 2u) * 128u + k_off)[0];
  float4 S3 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 3u) * 128u + k_off)[0];

  const float decay = g_exp[size_t(b) * size_t(H) + size_t(h)];
  S0 *= decay; S1 *= decay; S2 *= decay; S3 *= decay;

  for (uint hh = 0u; hh < HH; ++hh) {
    const size_t k_base = ((size_t(b) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)) * 128u + k_off;
    const ushort4 ku = reinterpret_cast<const device ushort4*>(k_in + k_base)[0];
    const float4 k4 = float4(m5_bf16_ld(ku.x), m5_bf16_ld(ku.y), m5_bf16_ld(ku.z), m5_bf16_ld(ku.w));
    const size_t v_base = ((size_t(b) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)) * 64u + r0;
    const ushort4 vu = reinterpret_cast<const device ushort4*>(v_in + v_base)[0];
    const float bt = beta_in[(size_t(b) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)];

    const float d0 = bt * (m5_bf16_ld(vu.x) - simd_sum(metal::dot(S0, k4)));
    const float d1 = bt * (m5_bf16_ld(vu.y) - simd_sum(metal::dot(S1, k4)));
    const float d2 = bt * (m5_bf16_ld(vu.z) - simd_sum(metal::dot(S2, k4)));
    const float d3 = bt * (m5_bf16_ld(vu.w) - simd_sum(metal::dot(S3, k4)));
    S0 = fma(float4(d0), k4, S0);
    S1 = fma(float4(d1), k4, S1);
    S2 = fma(float4(d2), k4, S2);
    S3 = fma(float4(d3), k4, S3);
  }

  const size_t q_base = (size_t(b) * size_t(H) + size_t(h)) * 128u + k_off;
  const ushort4 qu = reinterpret_cast<const device ushort4*>(q_in + q_base)[0];
  const float4 q4 = float4(m5_bf16_ld(qu.x), m5_bf16_ld(qu.y), m5_bf16_ld(qu.z), m5_bf16_ld(qu.w));
  const float o0 = simd_sum(metal::dot(S0, q4));
  const float o1 = simd_sum(metal::dot(S1, q4));
  const float o2 = simd_sum(metal::dot(S2, q4));
  const float o3 = simd_sum(metal::dot(S3, q4));

  if (lane == 0u) {
    const size_t o_base = (size_t(b) * size_t(H) + size_t(h)) * 64u + r0;
    out_bf16[o_base + 0u] = m5_bf16_st(o0);
    out_bf16[o_base + 1u] = m5_bf16_st(o1);
    out_bf16[o_base + 2u] = m5_bf16_st(o2);
    out_bf16[o_base + 3u] = m5_bf16_st(o3);
  }

  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 0u) * 128u + k_off)[0] = S0;
  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 1u) * 128u + k_off)[0] = S1;
  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 2u) * 128u + k_off)[0] = S2;
  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 3u) * 128u + k_off)[0] = S3;
}

// Skinny `BM=8, BN=64, BK=64` MMA for BF16 linear projections (`T = 5..15`).
// Grid: {ceil(N/64), ceil(T/8), 1}, TG: {128, 1, 1} (all 4 SGs split BN=64 -> 0 wasted SGs!).
kernel void oxil_m5_bf16_gemm_m8(
    const device ushort* x [[buffer(0)]],
    const device ushort* w [[buffer(1)]],
    device uint8_t* y_raw [[buffer(2)]],
    constant M5BatchLinParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 8u, BN = 64u, BK = 64u;
  const uint n0 = tgp.x * BN;
  const uint m0 = tgp.y * BM;
  if (n0 >= p.N || m0 >= p.T) return;

  union M5SkinnySmem {
    struct {
      half As[BM][BK + 8u];
      half Bs[BN][BK + 8u];
    } ab;
    float Cs[BM][BN];
  };
  threadgroup M5SkinnySmem smem;

  const uint sg_n = sg * 16u;
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint kb = 0u; kb < p.K; kb += BK) {
    {
      const uint r = tid >> 4u;
      const uint c = (tid & 15u) << 2u;
      const uint gm = m0 + r;
      const uint gk = kb + c;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smem.ab.As[r][c]);
      if (gm < p.T && (gk + 3u) < p.K) {
        const ushort4 v = *reinterpret_cast<const device ushort4*>(x + size_t(gm) * size_t(p.K) + size_t(gk));
        *dst = half4(
            metal::clamp(m5_bf16_ld(v.x), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.y), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.z), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.w), -65504.0f, 65504.0f));
      } else {
        *dst = half4(0.0h);
      }
    }
    for (uint idx = tid; idx < (BN * (BK >> 2u)); idx += 128u) {
      const uint r = idx >> 4u;
      const uint c = (idx & 15u) << 2u;
      const uint gn = n0 + r;
      const uint gk = kb + c;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smem.ab.Bs[r][c]);
      if (gn < p.N && (gk + 3u) < p.K) {
        const ushort4 v = m5_ld_ushort4_safe(w + size_t(gn) * size_t(p.K) + size_t(gk));
        *dst = half4(
            metal::clamp(m5_bf16_ld(v.x), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.y), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.z), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.w), -65504.0f, 65504.0f));
      } else {
        *dst = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_half8x8 ma, mb0, mb1;
      simdgroup_load(ma, &smem.ab.As[0][kk], BK + 8u);
      simdgroup_load(mb0, &smem.ab.Bs[sg_n][kk], BK + 8u, ulong2(0), true);
      simdgroup_load(mb1, &smem.ab.Bs[sg_n + 8u][kk], BK + 8u, ulong2(0), true);
      simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
      simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, &smem.Cs[0][sg_n], BN);
  simdgroup_store(acc1, &smem.Cs[0][sg_n + 8u], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < BM * BN; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gm = m0 + r;
    const uint gn = n0 + c;
    if (gm < p.T && gn < p.N) {
      float v = smem.Cs[r][c];
      if (p.apply_relu2 != 0u) v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
      if (p.out_f32 != 0u) {
        reinterpret_cast<device float*>(y_raw)[size_t(gm) * size_t(p.N) + size_t(gn)] = v;
      } else {
        reinterpret_cast<device ushort*>(y_raw)[size_t(gm) * size_t(p.N) + size_t(gn)] = m5_bf16_st(v);
      }
    }
  }
}

// Skinny `BM=8, BN=64, BK=64` MMA for FP8 E4M3 + UE8M0 linear projections (`T = 5..15`).
// Grid: {ceil(N/64), ceil(T/8), 1}, TG: {128, 1, 1}.
kernel void oxil_m5_fp8_gemm_m8(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    device uint8_t* y_raw [[buffer(3)]],
    constant M5BatchLinParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 8u, BN = 64u, BK = 64u;
  const uint n0 = tgp.x * BN;
  const uint m0 = tgp.y * BM;
  if (n0 >= p.N || m0 >= p.T) return;
  const uint n_blocks = p.K >> 5u;

  union M5Fp8SkinnySmem {
    struct {
      half As[BM][BK + 8u];
      half Bs[BN][BK + 8u];
    } ab;
    float Cs[BM][BN];
  };
  threadgroup M5Fp8SkinnySmem smem;

  const uint sg_n = sg * 16u;
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint kb = 0u; kb < p.K; kb += BK) {
    {
      const uint r = tid >> 4u;
      const uint c = (tid & 15u) << 2u;
      const uint gm = m0 + r;
      const uint gk = kb + c;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smem.ab.As[r][c]);
      if (gm < p.T && (gk + 3u) < p.K) {
        const ushort4 v = *reinterpret_cast<const device ushort4*>(x + size_t(gm) * size_t(p.K) + size_t(gk));
        *dst = half4(
            metal::clamp(m5_bf16_ld(v.x), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.y), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.z), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(v.w), -65504.0f, 65504.0f));
      } else {
        *dst = half4(0.0h);
      }
    }
    // 256 coalesced uint4 loads (16 FP8 weights/load) for B [64, 64] -> only 2 iters/thread!
    for (uint idx = tid; idx < (BN * (BK >> 4u)); idx += 128u) {
      const uint r = idx >> 2u;
      const uint c = (idx & 3u) << 4u;
      const uint gn = n0 + r;
      const uint gk = kb + c;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&smem.ab.Bs[r][c]);
      if (gn < p.N && (gk + 15u) < p.K) {
        const uint blk = gk >> 5u;
        const float sc = m5_ue8m0(scales[size_t(gn) * size_t(n_blocks) + size_t(blk)]);
        const uint4 q = m5_ld_uint4_safe(w + size_t(gn) * size_t(p.K) + size_t(gk));
        dst[0] = half4(metal::clamp(float4(m5_fp8_e4m3_h4(as_type<uchar4>(q.x))) * sc, -65504.0f, 65504.0f));
        dst[1] = half4(metal::clamp(float4(m5_fp8_e4m3_h4(as_type<uchar4>(q.y))) * sc, -65504.0f, 65504.0f));
        dst[2] = half4(metal::clamp(float4(m5_fp8_e4m3_h4(as_type<uchar4>(q.z))) * sc, -65504.0f, 65504.0f));
        dst[3] = half4(metal::clamp(float4(m5_fp8_e4m3_h4(as_type<uchar4>(q.w))) * sc, -65504.0f, 65504.0f));
      } else {
        dst[0] = half4(0.0h); dst[1] = half4(0.0h);
        dst[2] = half4(0.0h); dst[3] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_half8x8 ma, mb0, mb1;
      simdgroup_load(ma, &smem.ab.As[0][kk], BK + 8u);
      simdgroup_load(mb0, &smem.ab.Bs[sg_n][kk], BK + 8u, ulong2(0), true);
      simdgroup_load(mb1, &smem.ab.Bs[sg_n + 8u][kk], BK + 8u, ulong2(0), true);
      simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
      simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, &smem.Cs[0][sg_n], BN);
  simdgroup_store(acc1, &smem.Cs[0][sg_n + 8u], BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < BM * BN; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gm = m0 + r;
    const uint gn = n0 + c;
    if (gm < p.T && gn < p.N) {
      float v = smem.Cs[r][c];
      if (p.apply_relu2 != 0u) v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
      if (p.out_f32 != 0u) {
        reinterpret_cast<device float*>(y_raw)[size_t(gm) * size_t(p.N) + size_t(gn)] = v;
      } else {
        reinterpret_cast<device ushort*>(y_raw)[size_t(gm) * size_t(p.N) + size_t(gn)] = m5_bf16_st(v);
      }
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
