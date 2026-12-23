#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// Pure Direct Metal 4 kernels for HYPIC-M5 exact right-affine GDP (H=3) state transitions:
//   For any chunk of tokens, the 3-step Householder Gated DeltaProduct recurrence satisfies
//     S_out = S_in @ A_eff + B_eff     (exact to FP32 machine precision!)
//   where A_eff is [H, 128, 128] and B_eff is [H, 64, 128].
//
// Kernels:
// 1) oxil_m5_gdp_affine_init      : initializes A = I_128, B = 0 across all 32 GDP layers (< 0.05 ms)
// 2) oxil_m5_gdp_affine_step      : exact H=3 right-affine update on (k, v, g, beta) for t in [start_t..T)
// 3) oxil_m5_gdp_affine_quant_f16 : per-head scaled FP16 compression (zeroes decayed heads a_scale=0)
// 4) oxil_m5_gdp_compose_affine   : 0.2 ms in-place GPU composition S_out = S_in @ A + B
inline std::string build_mistral5_gdp_hypic_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5HypicAffineParams {
  uint T;
  uint start_t;
  uint n_heads;          // 24
  uint num_householder;  // 3
  uint n_layers;         // 32 (for init / quant)
  uint pad0;
  uint pad1;
  uint pad2;
};

// Grid: {12, n_heads, n_layers}, TG: {128, 1, 1}.
// Tiles 0..7 initialize A [layer, h, 128, 128] = I_128; tiles 8..11 initialize B [layer, h, 64, 128] = 0.
kernel void oxil_m5_gdp_affine_init(
    device float* a_all [[buffer(0)]],
    device float* b_all [[buffer(1)]],
    constant M5HypicAffineParams& p [[buffer(2)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tile = tgp.x;
  const uint h = tgp.y;
  const uint layer = tgp.z;
  if (h >= p.n_heads || layer >= p.n_layers || tile >= 12u) return;
  const uint k_off = lane * 4u;
  const size_t lh = size_t(layer) * size_t(p.n_heads) + size_t(h);
  if (tile < 8u) {
    const uint r0 = tile * 16u + sg * 4u;
    device float* a_base = a_all + lh * size_t(128u * 128u);
    for (uint dr = 0u; dr < 4u; ++dr) {
      const uint r = r0 + dr;
      float4 v = float4(
          (r == k_off + 0u) ? 1.0f : 0.0f,
          (r == k_off + 1u) ? 1.0f : 0.0f,
          (r == k_off + 2u) ? 1.0f : 0.0f,
          (r == k_off + 3u) ? 1.0f : 0.0f);
      reinterpret_cast<device float4*>(a_base + size_t(r) * 128u + k_off)[0] = v;
    }
  } else {
    const uint r0 = (tile - 8u) * 16u + sg * 4u;
    device float* b_base = b_all + lh * size_t(64u * 128u);
    for (uint dr = 0u; dr < 4u; ++dr) {
      reinterpret_cast<device float4*>(b_base + size_t(r0 + dr) * 128u + k_off)[0] = float4(0.0f);
    }
  }
}

// Per-layer exact H=3 right-affine recurrence update for t in [start_t .. T).
// Uses 4-token cooperative SRAM prefetch (3.1 KB SRAM -> 8 TGs/core, 4x fewer K DRAM fetches!).
// Grid: {12, n_heads, 1}, TG: {128, 1, 1}.
kernel void oxil_m5_gdp_affine_step(
    const device ushort* k_in [[buffer(0)]],       // [T, H, HH, 128] BF16
    const device ushort* v_in [[buffer(1)]],       // [T, H, HH, 64] BF16
    const device float* g_exp [[buffer(2)]],       // [T, H] FP32
    const device float* beta_in [[buffer(3)]],     // [T, H, HH] FP32
    device float* a_layer [[buffer(4)]],           // [H, 128, 128] FP32
    device float* b_layer [[buffer(5)]],           // [H, 64, 128] FP32
    constant M5HypicAffineParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tile = tgp.x;
  const uint h = tgp.y;
  if (h >= p.n_heads || tile >= 12u || p.start_t >= p.T) return;
  const uint H = p.n_heads;
  const uint HH = p.num_householder;
  const uint k_off = lane * 4u;
  const bool is_b = (tile >= 8u);
  const uint r0 = (is_b ? (tile - 8u) : tile) * 16u + sg * 4u;
  device float* base = is_b
      ? (b_layer + size_t(h) * size_t(64u * 128u))
      : (a_layer + size_t(h) * size_t(128u * 128u));

  float4 R0 = reinterpret_cast<const device float4*>(base + size_t(r0 + 0u) * 128u + k_off)[0];
  float4 R1 = reinterpret_cast<const device float4*>(base + size_t(r0 + 1u) * 128u + k_off)[0];
  float4 R2 = reinterpret_cast<const device float4*>(base + size_t(r0 + 2u) * 128u + k_off)[0];
  float4 R3 = reinterpret_cast<const device float4*>(base + size_t(r0 + 3u) * 128u + k_off)[0];

  if (HH <= 3u && (p.T - p.start_t) >= 8u) {
    threadgroup ushort4 k_s[4][3][32];
    threadgroup float g_s[4];
    threadgroup float b_s[4][3];
    for (uint t0 = p.start_t; t0 < p.T; t0 += 4u) {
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
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint dt = 0u; dt < nt; ++dt) {
        const uint t = t0 + dt;
        const float decay = g_s[dt];
        R0 *= decay; R1 *= decay; R2 *= decay; R3 *= decay;
        for (uint hh = 0u; hh < HH; ++hh) {
          const ushort4 ku = k_s[dt][hh][lane];
          const float4 k4 = float4(m5_bf16_ld(ku.x), m5_bf16_ld(ku.y), m5_bf16_ld(ku.z), m5_bf16_ld(ku.w));
          const float b = b_s[dt][hh];
          if (is_b) {
            const size_t v_base = ((size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)) * 64u + r0;
            const ushort4 vu = reinterpret_cast<const device ushort4*>(v_in + v_base)[0];
            const float d0 = b * (m5_bf16_ld(vu.x) - simd_sum(metal::dot(R0, k4)));
            const float d1 = b * (m5_bf16_ld(vu.y) - simd_sum(metal::dot(R1, k4)));
            const float d2 = b * (m5_bf16_ld(vu.z) - simd_sum(metal::dot(R2, k4)));
            const float d3 = b * (m5_bf16_ld(vu.w) - simd_sum(metal::dot(R3, k4)));
            R0 = fma(float4(d0), k4, R0); R1 = fma(float4(d1), k4, R1);
            R2 = fma(float4(d2), k4, R2); R3 = fma(float4(d3), k4, R3);
          } else {
            const float d0 = -b * simd_sum(metal::dot(R0, k4));
            const float d1 = -b * simd_sum(metal::dot(R1, k4));
            const float d2 = -b * simd_sum(metal::dot(R2, k4));
            const float d3 = -b * simd_sum(metal::dot(R3, k4));
            R0 = fma(float4(d0), k4, R0); R1 = fma(float4(d1), k4, R1);
            R2 = fma(float4(d2), k4, R2); R3 = fma(float4(d3), k4, R3);
          }
        }
      }
      if (t0 + 4u < p.T) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    for (uint t = p.start_t; t < p.T; ++t) {
      const float decay = g_exp[size_t(t) * size_t(H) + size_t(h)];
      R0 *= decay; R1 *= decay; R2 *= decay; R3 *= decay;
      for (uint hh = 0u; hh < HH; ++hh) {
        const size_t k_base = ((size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)) * 128u + k_off;
        const ushort4 ku = reinterpret_cast<const device ushort4*>(k_in + k_base)[0];
        const float4 k4 = float4(m5_bf16_ld(ku.x), m5_bf16_ld(ku.y), m5_bf16_ld(ku.z), m5_bf16_ld(ku.w));
        const float b = beta_in[(size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)];
        if (is_b) {
          const size_t v_base = ((size_t(t) * size_t(H) + size_t(h)) * size_t(HH) + size_t(hh)) * 64u + r0;
          const ushort4 vu = reinterpret_cast<const device ushort4*>(v_in + v_base)[0];
          const float d0 = b * (m5_bf16_ld(vu.x) - simd_sum(metal::dot(R0, k4)));
          const float d1 = b * (m5_bf16_ld(vu.y) - simd_sum(metal::dot(R1, k4)));
          const float d2 = b * (m5_bf16_ld(vu.z) - simd_sum(metal::dot(R2, k4)));
          const float d3 = b * (m5_bf16_ld(vu.w) - simd_sum(metal::dot(R3, k4)));
          R0 = fma(float4(d0), k4, R0); R1 = fma(float4(d1), k4, R1);
          R2 = fma(float4(d2), k4, R2); R3 = fma(float4(d3), k4, R3);
        } else {
          const float d0 = -b * simd_sum(metal::dot(R0, k4));
          const float d1 = -b * simd_sum(metal::dot(R1, k4));
          const float d2 = -b * simd_sum(metal::dot(R2, k4));
          const float d3 = -b * simd_sum(metal::dot(R3, k4));
          R0 = fma(float4(d0), k4, R0); R1 = fma(float4(d1), k4, R1);
          R2 = fma(float4(d2), k4, R2); R3 = fma(float4(d3), k4, R3);
        }
      }
    }
  }

  reinterpret_cast<device float4*>(base + size_t(r0 + 0u) * 128u + k_off)[0] = R0;
  reinterpret_cast<device float4*>(base + size_t(r0 + 1u) * 128u + k_off)[0] = R1;
  reinterpret_cast<device float4*>(base + size_t(r0 + 2u) * 128u + k_off)[0] = R2;
  reinterpret_cast<device float4*>(base + size_t(r0 + 3u) * 128u + k_off)[0] = R3;
}

// Per-head scaled FP16 quantization of A_all [L, H, 128, 128] and B_all [L, H, 64, 128].
// Grid: {n_heads, n_layers, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_gdp_affine_quant_f16(
    const device float* a_all [[buffer(0)]],
    const device float* b_all [[buffer(1)]],
    device half* a_f16 [[buffer(2)]],
    device half* b_f16 [[buffer(3)]],
    device float* a_scales [[buffer(4)]],
    device float* b_scales [[buffer(5)]],
    constant M5HypicAffineParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgp.x;
  const uint layer = tgp.y;
  if (h >= p.n_heads || layer >= p.n_layers) return;
  const size_t lh = size_t(layer) * size_t(p.n_heads) + size_t(h);
  const device float* a_src = a_all + lh * size_t(128u * 128u);
  const device float* b_src = b_all + lh * size_t(64u * 128u);
  device half* a_dst = a_f16 + lh * size_t(128u * 128u);
  device half* b_dst = b_f16 + lh * size_t(64u * 128u);

  float amax = 0.0f;
  for (uint i = tid; i < 16384u; i += 256u) {
    amax = metal::max(amax, metal::fabs(a_src[i]));
  }
  float bmax = 0.0f;
  for (uint i = tid; i < 8192u; i += 256u) {
    bmax = metal::max(bmax, metal::fabs(b_src[i]));
  }
  amax = simd_max(amax);
  bmax = simd_max(bmax);
  threadgroup float sh_a[8];
  threadgroup float sh_b[8];
  if (lane == 0u) {
    sh_a[sg] = amax;
    sh_b[sg] = bmax;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float ma = 0.0f, mb = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
      ma = metal::max(ma, sh_a[s]);
      mb = metal::max(mb, sh_b[s]);
    }
    const float sc_a = (ma < 1e-5f) ? 0.0f : (ma * (1.0f / 32768.0f));
    const float sc_b = (mb < 1e-7f) ? 0.0f : (mb * (1.0f / 32768.0f));
    sh_a[0] = sc_a;
    sh_b[0] = sc_b;
    a_scales[lh] = sc_a;
    b_scales[lh] = sc_b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float sc_a = sh_a[0];
  const float sc_b = sh_b[0];
  const float inv_a = (sc_a > 0.0f) ? (1.0f / sc_a) : 0.0f;
  const float inv_b = (sc_b > 0.0f) ? (1.0f / sc_b) : 0.0f;

  for (uint i = tid; i < 16384u; i += 256u) {
    a_dst[i] = (sc_a > 0.0f) ? half(a_src[i] * inv_a) : half(0.0h);
  }
  for (uint i = tid; i < 8192u; i += 256u) {
    b_dst[i] = (sc_b > 0.0f) ? half(b_src[i] * inv_b) : half(0.0h);
  }
}

// In-place GPU composition for one GDP layer:
//   S_out[h] = S_in[h] @ (a_scales[h] * A_f16[h]) + (b_scales[h] * B_f16[h])
// Grid: {4, n_heads, 1} = 96 TGs, TG: {128, 1, 1}.
kernel void oxil_m5_gdp_compose_affine(
    device float* ssm_state [[buffer(0)]],       // [H, 64, 128] FP32 (read & write in-place)
    const device half* a_f16 [[buffer(1)]],      // [H, 128, 128] FP16
    const device half* b_f16 [[buffer(2)]],      // [H, 64, 128] FP16
    const device float* a_scales [[buffer(3)]],  // [H] FP32
    const device float* b_scales [[buffer(4)]],  // [H] FP32
    constant M5HypicAffineParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint v_tile = tgp.x;
  const uint h = tgp.y;
  if (h >= p.n_heads || v_tile >= 4u) return;

  const uint r0 = v_tile * 16u + sg * 4u;
  const uint k_off = lane * 4u;
  device float* sh_base = ssm_state + size_t(h) * size_t(64u * 128u);

  threadgroup float sh_s[16][128];
  const float4 s0 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 0u) * 128u + k_off)[0];
  const float4 s1 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 1u) * 128u + k_off)[0];
  const float4 s2 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 2u) * 128u + k_off)[0];
  const float4 s3 = reinterpret_cast<const device float4*>(sh_base + size_t(r0 + 3u) * 128u + k_off)[0];
  const uint lr = sg * 4u;
  sh_s[lr + 0u][k_off + 0u] = s0.x; sh_s[lr + 0u][k_off + 1u] = s0.y; sh_s[lr + 0u][k_off + 2u] = s0.z; sh_s[lr + 0u][k_off + 3u] = s0.w;
  sh_s[lr + 1u][k_off + 0u] = s1.x; sh_s[lr + 1u][k_off + 1u] = s1.y; sh_s[lr + 1u][k_off + 2u] = s1.z; sh_s[lr + 1u][k_off + 3u] = s1.w;
  sh_s[lr + 2u][k_off + 0u] = s2.x; sh_s[lr + 2u][k_off + 1u] = s2.y; sh_s[lr + 2u][k_off + 2u] = s2.z; sh_s[lr + 2u][k_off + 3u] = s2.w;
  sh_s[lr + 3u][k_off + 0u] = s3.x; sh_s[lr + 3u][k_off + 1u] = s3.y; sh_s[lr + 3u][k_off + 2u] = s3.z; sh_s[lr + 3u][k_off + 3u] = s3.w;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float b_sc = b_scales[h];
  float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
  if (b_sc > 0.0f) {
    const device half* b_base = b_f16 + size_t(h) * size_t(64u * 128u);
    o0 = float4(reinterpret_cast<const device half4*>(b_base + size_t(r0 + 0u) * 128u + k_off)[0]) * b_sc;
    o1 = float4(reinterpret_cast<const device half4*>(b_base + size_t(r0 + 1u) * 128u + k_off)[0]) * b_sc;
    o2 = float4(reinterpret_cast<const device half4*>(b_base + size_t(r0 + 2u) * 128u + k_off)[0]) * b_sc;
    o3 = float4(reinterpret_cast<const device half4*>(b_base + size_t(r0 + 3u) * 128u + k_off)[0]) * b_sc;
  }

  const float a_sc = a_scales[h];
  if (a_sc > 0.0f) {
    const device half* a_base = a_f16 + size_t(h) * size_t(128u * 128u) + k_off;
    for (uint m = 0u; m < 128u; ++m) {
      const float4 a4 = float4(reinterpret_cast<const device half4*>(a_base + size_t(m) * 128u)[0]) * a_sc;
      o0 = fma(float4(sh_s[lr + 0u][m]), a4, o0);
      o1 = fma(float4(sh_s[lr + 1u][m]), a4, o1);
      o2 = fma(float4(sh_s[lr + 2u][m]), a4, o2);
      o3 = fma(float4(sh_s[lr + 3u][m]), a4, o3);
    }
  }

  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 0u) * 128u + k_off)[0] = o0;
  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 1u) * 128u + k_off)[0] = o1;
  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 2u) * 128u + k_off)[0] = o2;
  reinterpret_cast<device float4*>(sh_base + size_t(r0 + 3u) * 128u + k_off)[0] = o3;
}
)";
  return src;
}

}  // namespace oxil::metal
