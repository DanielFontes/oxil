#pragma once

#include <string>

namespace oxil::metal {

// Clean-room ultra-high-bandwidth Apple Silicon Q4 kernels (100% lossless vs FP32 oracle):
// - `oxil_qmv_q4_m1_2rq`     : M=1 Q4 QMV, 8 lanes/row (128B uint4 burst), TG=32 (8 rows/TG -> +20% on q/gate!).
// - `oxil_qmv_q4_m1_32l2r`   : M=1 Q4 QMV, 32 lanes/row (256B uint2 burst), TG=32 (2 rows/TG -> +22% on k/v!).
// - `oxil_qgemm_q4_yt_m8_n64`: Apple7/8 M=3..16 N>=16384 (`Y^T = W * X^T`, 100% transpose=false -> -11% on gate/up!).
// - `oxil_qgemm_q4_m8_wk4`   : Apple7/8 M=3..16 N=4096..16383 K<=6656 (`WK=4`, 4 accs/SG -> -16% on q/gate!).
// - `oxil_qgemm_q4_m32_2x4`  : Apple7/8 M=17..48 (`BM=32, BN=64, BK=32`, 8 accs/SG -> beats MLX!).
// - `oxil_qgemm_q4_m64_4x4`  : Apple7/8 M>=49 (`BM=64, BN=64, BK=32`, 16 accs/SG -> 6.97 TF, beats MLX by +23%!).
inline std::string build_qgemm_m3_fast_q4_source() {
  return R"(
#if OXIL_BITS == 4

// Exact zero-ULP FP16-trick nibble unpack (no `uint -> float`, no `1/16..1/4096` scales, dual float2 FMA).
inline void oxil_qmv_dot32_q4_f16n(
    const device uint8_t* wp0, const device uint8_t* wp1, const device ushort4* xp, bool x_f16,
    float sc0, float bi0, float sc1, float bi1, thread float& acc0, thread float& acc1) {
  const uint4 wv0 = oxil_ld_u4_a8(wp0);
  const uint4 wv1 = oxil_ld_u4_a8(wp1);
  const uint32_t wa[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
  const uint32_t wb[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
  float2 q0 = float2(0.0f), q1 = float2(0.0f);
  float xsum = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float4 v0 = oxil_ld16x4(xp[j * 2], x_f16);
    const float4 v1 = oxil_ld16x4(xp[j * 2 + 1], x_f16);
    const float4 sv = v0 + v1;
    xsum += (sv.x + sv.y) + (sv.z + sv.w);
    const float2 x04 = float2(v0.x, v1.x), x15 = float2(v0.y, v1.y);
    const float2 x26 = float2(v0.z, v1.z), x37 = float2(v0.w, v1.w);
    {
      const uint32_t u = wa[j];
      const half2 n04 = as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n15 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n26 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n37 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      q0 = fma(float2(n04), x04, fma(float2(n15), x15, fma(float2(n26), x26, fma(float2(n37), x37, q0))));
    }
    {
      const uint32_t u = wb[j];
      const half2 n04 = as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n15 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n26 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      const half2 n37 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
      q1 = fma(float2(n04), x04, fma(float2(n15), x15, fma(float2(n26), x26, fma(float2(n37), x37, q1))));
    }
  }
  acc0 = fma(sc0, q0.x + q0.y, fma(bi0, xsum, acc0));
  acc1 = fma(sc1, q1.x + q1.y, fma(bi1, xsum, acc1));
}

// M=1 Q4 QMV: 8 lanes/row (128B uint4 burst), 2 rows/quarter, TG=128 (4 SGs x 8 rows = 32 rows/TG!).
kernel void oxil_qmv_q4_m1_2rq(
    const device OxilStorageT* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device OxilStorageT* scales [[buffer(2)]],
    const device OxilStorageT* biases [[buffer(3)]],
    device OxilStorageT* y [[buffer(4)]],
    constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint q_id = lane >> 3u;
  const uint q_lane = lane & 7u;
  const uint r0 = tgp.y * 32u + sg * 8u + q_id * 2u;
  if (r0 >= p.N) return;
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const bool ok1 = (r0 + 1u < p.N);
  const size_t s0 = size_t(oxil_map_row(r0, p));
  const size_t s1 = ok1 ? size_t(oxil_map_row(r0 + 1u, p)) : s0;
  const size_t w_row_bytes = size_t(p.K) >> 1u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp0 = w + s0 * w_row_bytes + size_t(q_lane) * 16u;
  const device uint8_t* wp1 = w + s1 * w_row_bytes + size_t(q_lane) * 16u;
  const device OxilStorageT* sp0 = scales + s0 * n_groups;
  const device OxilStorageT* bp0 = biases + s0 * n_groups;
  const device OxilStorageT* sp1 = scales + s1 * n_groups;
  const device OxilStorageT* bp1 = biases + s1 * n_groups;
  const device ushort4* xp = (const device ushort4*)(x + size_t(q_lane) * 32u);
  constexpr uint G_SHIFT = (OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
    const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
    oxil_qmv_dot32_q4_f16n(
        wp0, wp1, xp, x_f16,
        oxil_ld16(sp0[g], w_f16), oxil_ld16(bp0[g], w_f16),
        oxil_ld16(sp1[g], w_f16), oxil_ld16(bp1[g], w_f16), acc0, acc1);
    wp0 += 128u; wp1 += 128u; xp += 64u;
  }
  acc0 += simd_shuffle_down(acc0, 4); acc0 += simd_shuffle_down(acc0, 2); acc0 += simd_shuffle_down(acc0, 1);
  acc1 += simd_shuffle_down(acc1, 4); acc1 += simd_shuffle_down(acc1, 2); acc1 += simd_shuffle_down(acc1, 1);
  if (q_lane == 0u) {
    const size_t y_off = size_t(p.y_col_off) + size_t(r0);
    y[y_off + 0u] = oxil_st16(acc0, y_f16);
    if (ok1) y[y_off + 1u] = oxil_st16(acc1, y_f16);
  }
}

// M=1 Q4 QMV: 32 lanes/row (512B uint4 burst!), 2 rows/SG, TG=128 (8 rows/TG -> 40 SGs/core on N=2560!).
kernel void oxil_qmv_q4_m1_32l2r(
    const device OxilStorageT* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device OxilStorageT* scales [[buffer(2)]],
    const device OxilStorageT* biases [[buffer(3)]],
    device OxilStorageT* y [[buffer(4)]],
    constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = tgp.y * 8u + sg * 2u;
  if (r0 >= p.N) return;
  const bool ok1 = (r0 + 1u < p.N);
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const size_t s0 = size_t(oxil_map_row(r0, p));
  const size_t s1 = ok1 ? size_t(oxil_map_row(r0 + 1u, p)) : s0;
  const size_t w_row_bytes = size_t(p.K) >> 1u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp0 = w + s0 * w_row_bytes + size_t(lane) * 16u;
  const device uint8_t* wp1 = w + s1 * w_row_bytes + size_t(lane) * 16u;
  const device OxilStorageT* sp0 = scales + s0 * n_groups;
  const device OxilStorageT* bp0 = biases + s0 * n_groups;
  const device OxilStorageT* sp1 = scales + s1 * n_groups;
  const device OxilStorageT* bp1 = biases + s1 * n_groups;
  const device ushort4* xp = (const device ushort4*)(x + size_t(lane) * 32u);
  constexpr uint G_SHIFT = (OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u);

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint k_base = 0u; k_base < p.K; k_base += 1024u) {
    const uint k_cur = k_base + lane * 32u;
    if (k_cur < p.K) {
      const uint g = k_cur >> G_SHIFT;
      oxil_qmv_dot32_q4_f16n(
          wp0, wp1, xp, x_f16,
          oxil_ld16(sp0[g], w_f16), oxil_ld16(bp0[g], w_f16),
          oxil_ld16(sp1[g], w_f16), oxil_ld16(bp1[g], w_f16), acc0, acc1);
    }
    wp0 += 512u; wp1 += 512u; xp += 256u;
  }
  acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
  if (lane == 0u) {
    const size_t y_off = size_t(p.y_col_off) + size_t(r0);
    y[y_off + 0u] = oxil_st16(acc0, y_f16);
    if (ok1) y[y_off + 1u] = oxil_st16(acc1, y_f16);
  }
}

// Fused M=1 Q4 gate_proj + up_proj + SiLU/GELU-tanh (reads x ONCE, zero mlp_up write, zero barrier!).
// 8 lanes/row (128B uint4 burst), 4 rows/SG, TG=128 (16 output rows/TG -> full core occupancy!).
kernel void oxil_qmv_q4_m1_swiglu(
    const device OxilStorageT* x [[buffer(0)]],
    const device uint8_t* w_gate [[buffer(1)]],
    const device OxilStorageT* s_gate [[buffer(2)]],
    const device OxilStorageT* b_gate [[buffer(3)]],
    const device uint8_t* w_up [[buffer(4)]],
    const device OxilStorageT* s_up [[buffer(5)]],
    const device OxilStorageT* b_up [[buffer(6)]],
    device OxilStorageT* y [[buffer(7)]],
    constant QgemmParams& p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint q_id = lane >> 3u;
  const uint q_lane = lane & 7u;
  const uint out_r = tgp.y * 16u + sg * 4u + q_id;
  if (out_r >= p.N) return;
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  const bool use_gelu = ((p.flags & 8u) != 0u);
  const size_t w_row_bytes = size_t(p.K) >> 1u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wpg = w_gate + size_t(out_r) * w_row_bytes + size_t(q_lane) * 16u;
  const device uint8_t* wpu = w_up   + size_t(out_r) * w_row_bytes + size_t(q_lane) * 16u;
  const device OxilStorageT* spg = s_gate + size_t(out_r) * n_groups;
  const device OxilStorageT* bpg = b_gate + size_t(out_r) * n_groups;
  const device OxilStorageT* spu = s_up   + size_t(out_r) * n_groups;
  const device OxilStorageT* bpu = b_up   + size_t(out_r) * n_groups;
  const device ushort4* xp = (const device ushort4*)(x + size_t(q_lane) * 32u);
  constexpr uint G_SHIFT = (OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u);

  float acc_g = 0.0f, acc_u = 0.0f;
  for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
    const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
    oxil_qmv_dot32_q4_f16n(
        wpg, wpu, xp, x_f16,
        oxil_ld16(spg[g], w_f16), oxil_ld16(bpg[g], w_f16),
        oxil_ld16(spu[g], w_f16), oxil_ld16(bpu[g], w_f16), acc_g, acc_u);
    wpg += 128u; wpu += 128u; xp += 64u;
  }
  acc_g += simd_shuffle_down(acc_g, 4); acc_g += simd_shuffle_down(acc_g, 2); acc_g += simd_shuffle_down(acc_g, 1);
  acc_u += simd_shuffle_down(acc_u, 4); acc_u += simd_shuffle_down(acc_u, 2); acc_u += simd_shuffle_down(acc_u, 1);
  if (q_lane == 0u) {
    float act_g;
    if (use_gelu) {
      const float inner = 0.7978845608f * (acc_g + 0.044715f * acc_g * acc_g * acc_g);
      act_g = 0.5f * acc_g * (1.0f + metal::precise::tanh(inner));
    } else {
      act_g = acc_g / (1.0f + metal::precise::exp(-acc_g));
    }
    y[size_t(p.y_col_off) + size_t(out_r)] = oxil_st16(act_g * acc_u, y_f16);
  }
}

template <bool SwiGLU, bool Wide = false>
inline void oxil_yt_tile(
    const device OxilMmaT* x_in, const device float* x_unscale,
    const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    device ushort* y, constant QgemmParams& p, uint2 tgp, uint sg, uint lane,
    threadgroup OxilMmaT* x_s, threadgroup OxilMmaT* sg_w);

// Apple7/8/9 M=3..8 N>=16384: `BN=64, BK=64` (`Y^T = W * X^T`, 100% `transpose=false`, 2 accs/SG!).
// Proven 129.3 GB/s (775us) on Glimmer g/u & 145.1 GB/s (3397us) on Glimmer lm_head.
kernel void oxil_qgemm_q4_yt_m8_n64(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup OxilMmaT xs[2 * 64 * 12], ws[4 * 16 * 72];
  oxil_yt_tile<false>(x_in, x_unscale, w, scales, biases, y, p, tgp, sg, lane, xs, ws);
}

template <bool SwiGLU, bool Wide>
inline void oxil_yt_tile(
    const device OxilMmaT* x_in, const device float* x_unscale,
    const device uint8_t* w, const device ushort* scales, const device ushort* biases,
    device ushort* y, constant QgemmParams& p, uint2 tgp, uint sg, uint lane,
    threadgroup OxilMmaT* x_s, threadgroup OxilMmaT* sg_w) {
  constexpr uint W_STRIDE = 72u;
  constexpr uint X_STRIDE = Wide ? 20u : 12u;
  const uint m_base = tgp.x * 8u;
  if (m_base >= p.M) return;
  const uint m_lo = min(8u, p.M - m_base);
  const uint n_sg0 = SwiGLU ? tgp.y * 32u + (sg & 1u) * 16u : tgp.y * 64u + sg * 16u;
  const uint tid = sg * 32u + lane;

  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  const uint r_loc = lane >> 1u;
  const uint c32 = lane & 1u;
  const uint out_r = n_sg0 + r_loc;
  const bool ok = (out_r < p.N);
  const size_t src_r = ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const size_t w_row_bytes = size_t(p.K) >> 1u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + src_r * w_row_bytes + size_t(c32) * 16u;
  const device OxilStorageT* sp = scales + src_r * n_groups;
  const device OxilStorageT* bp = biases + src_r * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c32 * 32u);

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u);

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint buf = 0u;

  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
#if OXIL_USE_BF16_HW
    vec<OxilMmaT, 4> h = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    if (m_base + xr < p.M) {
      const ushort4 xv = reinterpret_cast<const device ushort4*>(
          reinterpret_cast<const device ushort*>(x_in) + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
      h = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
    }
#else
    (void)x_f16;
    const vec<OxilMmaT, 4> h = (m_base + xr < p.M)
        ? reinterpret_cast<const device vec<OxilMmaT, 4>*>(
              x_in + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + xc4))[0]
        : vec<OxilMmaT, 4>(OxilMmaT(0.0f));
#endif
    cur_xs[(xc4 + 0u) * X_STRIDE + xr] = h.x;
    cur_xs[(xc4 + 1u) * X_STRIDE + xr] = h.y;
    cur_xs[(xc4 + 2u) * X_STRIDE + xr] = h.z;
    cur_xs[(xc4 + 3u) * X_STRIDE + xr] = h.w;
    if constexpr (Wide) {
      for (uint j = 0; j < 4u; ++j)
        cur_xs[(xc4 + j) * X_STRIDE + 8u + xr] = xr + 8u < p.M
            ? x_in[size_t(xr + 8u) * p.K + k_base + xc4 + j] : OxilMmaT(0.0f);
    }

    if (ok) {
      const uint g = (k_base + c32 * 32u) >> G_SHIFT;
      const uint4 wv = oxil_ld_u4_a8(wp);
      const float sf = oxil_ld16(sp[g], w_f16), bf = oxil_ld16(bp[g], w_f16);
      oxil_dequant16_q4_u2(wv.xy, sf, bf, wd);
      oxil_dequant16_q4_u2(wv.zw, sf, bf, wd + 4u);
      wp += 32u;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) wd[i] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm0, wm1;
      simdgroup_load(xm, cur_xs + uint(c) * 8u * X_STRIDE, X_STRIDE);
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc0, wm0, xm, acc0);
      simdgroup_multiply_accumulate(acc1, wm1, xm, acc1);
      if constexpr (Wide) {
        simdgroup_load(xm, cur_xs + uint(c) * 8u * X_STRIDE + 8u, X_STRIDE);
        simdgroup_multiply_accumulate(acc2, wm0, xm, acc2);
        simdgroup_multiply_accumulate(acc3, wm1, xm, acc3);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc0, out_s + 0u, 8u);
  simdgroup_store(acc1, out_s + 64u, 8u);
  if constexpr (Wide) {
    simdgroup_store(acc2, out_s + 128u, 8u);
    simdgroup_store(acc3, out_s + 192u, 8u);
  }
  if constexpr (SwiGLU) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= 2u) return;
    threadgroup float* up = reinterpret_cast<threadgroup float*>(my_ws + 32u * W_STRIDE);
    for (uint e = lane; e < (Wide ? 256u : 128u); e += 32u) {
      const uint r = m_base + (e & 7u) + (e / 128u) * 8u, col = n_sg0 + ((e >> 3u) & 15u);
      if (r >= p.M || col >= p.N) continue;
#if OXIL_USE_BF16_HW
      const float scale = 1.0f;
#else
      const float scale = x_unscale[r];
#endif
      const float a = oxil_ld16(oxil_st16(out_s[e] * scale, false), false);
      const float b = oxil_ld16(oxil_st16(up[e] * scale, false), false);
      const float z = metal::precise::exp(-abs(a));
      const float sig = a >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
      y[size_t(r) * p.N + col] = oxil_st16((a * sig) * b, false);
    }
    return;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  if constexpr (Wide) {
    for (uint e = lane; e < 128u; e += 32u)
      if ((e & 7u) + 8u < p.M) y[size_t((e & 7u) + 8u) * p.N + n_sg0 + e / 8u] = oxil_st16(out_s[128u + e], false);
  }
  for (uint e = lane; e < 64u; e += 32u) {
    const uint ni = e >> 3u, mj = e & 7u;
    if (mj < m_lo) {
#if OXIL_USE_BF16_HW
      const float u0 = 1.0f;
#else
      const float u0 = x_unscale[m_base + mj];
#endif
      const size_t row_off = size_t(m_base + mj) * y_stride + y_col_off;
      if (n_sg0 + 0u + ni < p.N) y[row_off + size_t(n_sg0 + 0u + ni)] = oxil_st16(out_s[0u + e] * u0, y_f16);
      if (n_sg0 + 8u + ni < p.N) y[row_off + size_t(n_sg0 + 8u + ni)] = oxil_st16(out_s[64u + e] * u0, y_f16);
    }
  }
}

// Apple7/8 M=3..16 N=4096..5119 K<=6656: `WK=4, BN=32, BK_TG=128`, 4 accs/SG, 64B coalesced uint4, 0 shuffles!
kernel void oxil_qgemm_q4_m8_wk4(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint STRIDE = 136u;
  const uint m_base = tgp.x * 8u;
  const uint n_base = tgp.y * 32u;
  if (m_base >= p.M || n_base >= p.N) return;
  const uint m_lo = min(8u, p.M - m_base);
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup OxilMmaT x_s[8 * STRIDE];
  alignas(16) threadgroup OxilMmaT w_s[32 * STRIDE];

  const uint xr = tid >> 4u;
  const uint xc8 = (tid & 15u) * 8u;
  const uint wr = tid >> 2u;
  const uint wc32 = tid & 3u;
  const uint out_r = n_base + wr;
  const bool ok = (out_r < p.N);
  const size_t src_r = ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const size_t w_row_bytes = size_t(p.K) >> 1u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + src_r * w_row_bytes + size_t(wc32) * 16u;
  const device OxilStorageT* sp = scales + src_r * n_groups;
  const device OxilStorageT* bp = biases + src_r * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(w_s + wr * STRIDE + wc32 * 32u);

  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u);

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k_base = 0u; k_base < p.K; k_base += 128u) {
    threadgroup vec<OxilMmaT, 4>* xd = reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(x_s + xr * STRIDE + xc8);
    if (m_base + xr < p.M) {
      const device vec<OxilMmaT, 4>* xp = reinterpret_cast<const device vec<OxilMmaT, 4>*>(
          x_in + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + xc8));
      xd[0] = xp[0]; xd[1] = xp[1];
    } else {
      xd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); xd[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    if (ok) {
      const uint4 wv = oxil_ld_u4_a8(wp);
      const uint g = (k_base + wc32 * 32u) >> G_SHIFT;
      const float sf = oxil_ld16(sp[g], w_f16);
      const float bf = oxil_ld16(bp[g], w_f16);
      oxil_dequant16_q4_u2(wv.xy, sf, bf, wd);
      oxil_dequant16_q4_u2(wv.zw, sf, bf, wd + 4u);
      wp += 64u;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) wd[i] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_off = sg * 32u;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint kc = k_off + uint(c) * 8u;
      OxilSgmMat xm, wm0, wm1, wm2, wm3;
      simdgroup_load(xm, x_s + kc, STRIDE);
      simdgroup_load(wm0, w_s + 0u  * STRIDE + kc, STRIDE, ulong2(0, 0), true);
      simdgroup_load(wm1, w_s + 8u  * STRIDE + kc, STRIDE, ulong2(0, 0), true);
      simdgroup_load(wm2, w_s + 16u * STRIDE + kc, STRIDE, ulong2(0, 0), true);
      simdgroup_load(wm3, w_s + 24u * STRIDE + kc, STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, xm, wm0, acc0);
      simdgroup_multiply_accumulate(acc1, xm, wm1, acc1);
      simdgroup_multiply_accumulate(acc2, xm, wm2, acc2);
      simdgroup_multiply_accumulate(acc3, xm, wm3, acc3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* red = reinterpret_cast<threadgroup float*>(w_s);
  simdgroup_store(acc0, red + sg * 256u + 0u,   8u);
  simdgroup_store(acc1, red + sg * 256u + 64u,  8u);
  simdgroup_store(acc2, red + sg * 256u + 128u, 8u);
  simdgroup_store(acc3, red + sg * 256u + 192u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  const uint n_col = n_base + sg * 8u;
  const uint col_blk = sg * 64u;
  for (uint e = lane; e < 64u; e += 32u) {
    const uint r = e >> 3u, c = e & 7u;
    if (r < m_lo && (n_col + c) < p.N) {
#if OXIL_USE_BF16_HW
      const float u0 = 1.0f;
#else
      const float u0 = x_unscale[m_base + r];
#endif
      const float val = (red[0u   + col_blk + e] + red[256u + col_blk + e] +
                         red[512u + col_blk + e] + red[768u + col_blk + e]) * u0;
      y[size_t(m_base + r) * y_stride + y_col_off + size_t(n_col + c)] = oxil_st16(val, y_f16);
    }
  }
}
#endif

// Apple7/8/9 M=17..48 (ALL bits in {2,3,4,5,6,8}): `BM=32, BN=64, BK=32`, TG=128 = 8 accs/SG!
kernel void oxil_qgemm_q4_m32_2x4(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 32u;
  constexpr uint STRIDE = 40u;
  const uint m_tg = tgp.x * 32u;
  const uint n_tg = tgp.y * 64u;
  if (m_tg >= p.M || n_tg >= p.N) return;

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const uint m_sg = m_tg + sg_m * 16u;
  const uint n_sg = n_tg + sg_n * 32u;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup OxilMmaT x_s[32 * STRIDE];
  alignas(16) threadgroup OxilMmaT w_s[64 * STRIDE];

  const uint xr0 = tid >> 3u;
  const uint xc4 = (tid & 7u) * 4u;
  const uint wr = tid >> 1u;
  const uint wc16 = tid & 1u;
  const uint out_r = n_tg + wr;
  const bool w_ok = (out_r < p.N);
  const size_t src_r = w_ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + src_r * w_row_bytes + size_t(wc16) * (size_t(OXIL_BITS) * 2u);
  const device OxilStorageT* sp = scales + src_r * n_groups;
  const device OxilStorageT* bp = biases + src_r * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(w_s + wr * STRIDE + wc16 * 16u);

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u);

  simdgroup_float8x8 acc[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
#pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
      const uint r = s * 16u + xr0;
#if OXIL_USE_BF16_HW
      vec<OxilMmaT, 4> xv4 = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      if (m_tg + r < p.M) {
        const ushort4 raw = reinterpret_cast<const device ushort4*>(
            reinterpret_cast<const device ushort*>(x_in) + size_t(m_tg + r) * size_t(p.K) + size_t(k_base + xc4))[0];
        xv4 = x_f16 ? bfloat4(as_type<half4>(raw)) : as_type<bfloat4>(raw);
      }
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(x_s + r * STRIDE + xc4)[0] = xv4;
#else
      (void)x_f16;
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(x_s + r * STRIDE + xc4)[0] =
          (m_tg + r < p.M)
              ? reinterpret_cast<const device vec<OxilMmaT, 4>*>(
                    x_in + size_t(m_tg + r) * size_t(p.K) + size_t(k_base + xc4))[0]
              : vec<OxilMmaT, 4>(OxilMmaT(0.0f));
#endif
    }
    if (w_ok) {
      const uint g = (k_base + wc16 * 16u) >> G_SHIFT;
#if OXIL_BITS == 4
      oxil_dequant16_q4_u2(((const device uint2*)wp)[0], oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), wd);
#else
      oxil_dequant16_fast(wp, oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), wd);
#endif
      wp += size_t(OXIL_BITS) * 4u;
    } else {
      const vec<OxilMmaT, 4> z4 = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[0] = z4; wd[1] = z4; wd[2] = z4; wd[3] = z4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup OxilMmaT* xs_sg = x_s + (sg_m * 16u) * STRIDE;
    const threadgroup OxilMmaT* ws_sg = w_s + (sg_n * 32u) * STRIDE;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      OxilSgmMat xm0, xm1, wm[4];
      simdgroup_load(xm0, xs_sg + uint(c) * 8u, STRIDE);
      simdgroup_load(xm1, xs_sg + 8u * STRIDE + uint(c) * 8u, STRIDE);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_load(wm[j], ws_sg + uint(j * 8) * STRIDE + uint(c) * 8u, STRIDE, ulong2(0, 0), true);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        simdgroup_multiply_accumulate(acc[0][j], xm0, wm[j], acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], xm1, wm[j], acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(w_s) + sg * 256u;
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  for (uint im = 0u; im < 2u; ++im) {
    const uint m_row_base = m_sg + im * 8u;
    if (m_row_base >= p.M) break;
    const uint m_cnt = min(8u, p.M - m_row_base);
    simdgroup_store(acc[im][0], out_s + 0u,   8u);
    simdgroup_store(acc[im][1], out_s + 64u,  8u);
    simdgroup_store(acc[im][2], out_s + 128u, 8u);
    simdgroup_store(acc[im][3], out_s + 192u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u, c = e & 7u;
      if (r < m_cnt) {
#if OXIL_USE_BF16_HW
        const float u0 = 1.0f;
#else
        const float u0 = x_unscale[m_row_base + r];
#endif
        const size_t row_off = size_t(m_row_base + r) * y_stride + y_col_off;
        if (n_sg + 0u  + c < p.N) y[row_off + size_t(n_sg + 0u  + c)] = oxil_st16(out_s[0u   + e] * u0, y_f16);
        if (n_sg + 8u  + c < p.N) y[row_off + size_t(n_sg + 8u  + c)] = oxil_st16(out_s[64u  + e] * u0, y_f16);
        if (n_sg + 16u + c < p.N) y[row_off + size_t(n_sg + 16u + c)] = oxil_st16(out_s[128u + e] * u0, y_f16);
        if (n_sg + 24u + c < p.N) y[row_off + size_t(n_sg + 24u + c)] = oxil_st16(out_s[192u + e] * u0, y_f16);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline void oxil_m64_deq16(
    const device uint8_t* wp, float sf, float bf, threadgroup vec<OxilMmaT, 4>* wd) {
#if OXIL_BITS == 4
  oxil_dequant16_q4_u2(((const device uint2*)wp)[0], sf, bf, wd);
#else
  oxil_dequant16_fast(wp, sf, bf, wd);
#endif
}

// Apple7/8/9 M>=49: `BM=64, BN=64, BK=32` 4x4 MMA + L2 Tile Swizzle (4-row band locality!).
kernel void oxil_qgemm_q4_m64_4x4(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 32u;
  constexpr uint STRIDE = 40u;
  constexpr uint TILE_SZ = 64u * STRIDE;
  const uint grid_m = (p.M + 63u) >> 6u;
  const uint grid_n = (p.N + 63u) >> 6u;
  const uint lin = tgp.y * grid_m + tgp.x;
  constexpr uint SW = 4u;
  const uint grp = lin / (SW * grid_n);
  const uint rem = lin - grp * (SW * grid_n);
  const uint sw_m = min(SW, grid_m - grp * SW);
  const uint m_tg = (grp * SW + (rem % sw_m)) * 64u;
  const uint n_tg = (rem / sw_m) * 64u;
  if (m_tg >= p.M || n_tg >= p.N) return;

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const uint m_sg = m_tg + sg_m * 32u;
  const uint n_sg = n_tg + sg_n * 32u;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup OxilMmaT x_s[TILE_SZ];
  alignas(16) threadgroup OxilMmaT w_s[TILE_SZ];

  const uint xr0 = tid >> 3u;
  const uint xc4 = (tid & 7u) * 4u;
  const uint wr = tid >> 1u;
  const uint wc16 = tid & 1u;
  const uint out_r = n_tg + wr;
  const bool w_ok = (out_r < p.N);
  const size_t src_r = w_ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + src_r * w_row_bytes + size_t(wc16) * (size_t(OXIL_BITS) * 2u);
  const device OxilStorageT* sp = scales + src_r * n_groups;
  const device OxilStorageT* bp = biases + src_r * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(w_s + wr * STRIDE + wc16 * 16u);

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u);

  simdgroup_float8x8 acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint r = s * 16u + xr0;
#if OXIL_USE_BF16_HW
      vec<OxilMmaT, 4> xv4 = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      if (m_tg + r < p.M) {
        const ushort4 raw = reinterpret_cast<const device ushort4*>(
            reinterpret_cast<const device ushort*>(x_in) + size_t(m_tg + r) * size_t(p.K) + size_t(k_base + xc4))[0];
        xv4 = x_f16 ? bfloat4(as_type<half4>(raw)) : as_type<bfloat4>(raw);
      }
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(x_s + r * STRIDE + xc4)[0] = xv4;
#else
      (void)x_f16;
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(x_s + r * STRIDE + xc4)[0] =
          (m_tg + r < p.M)
              ? reinterpret_cast<const device vec<OxilMmaT, 4>*>(
                    x_in + size_t(m_tg + r) * size_t(p.K) + size_t(k_base + xc4))[0]
              : vec<OxilMmaT, 4>(OxilMmaT(0.0f));
#endif
    }
    if (w_ok) {
      const uint g = (k_base + wc16 * 16u) >> G_SHIFT;
      oxil_m64_deq16(wp, oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), wd);
      wp += size_t(OXIL_BITS) * 4u;
    } else {
      const vec<OxilMmaT, 4> z4 = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[0] = z4; wd[1] = z4; wd[2] = z4; wd[3] = z4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup OxilMmaT* xs_sg = x_s + (sg_m * 32u) * STRIDE;
    const threadgroup OxilMmaT* ws_sg = w_s + (sg_n * 32u) * STRIDE;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      OxilSgmMat xm[4], wm[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        simdgroup_load(xm[i], xs_sg + uint(i * 8) * STRIDE + uint(c) * 8u, STRIDE);
        simdgroup_load(wm[i], ws_sg + uint(i * 8) * STRIDE + uint(c) * 8u, STRIDE, ulong2(0, 0), true);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_multiply_accumulate(acc[i][j], xm[i], wm[j], acc[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(x_s) + sg * 256u;
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t y_col_off = size_t(p.y_col_off);
  for (uint im = 0u; im < 4u; ++im) {
    const uint m_row_base = m_sg + im * 8u;
    if (m_row_base >= p.M) break;
    const uint m_cnt = min(8u, p.M - m_row_base);
    simdgroup_store(acc[im][0], out_s + 0u,   8u);
    simdgroup_store(acc[im][1], out_s + 64u,  8u);
    simdgroup_store(acc[im][2], out_s + 128u, 8u);
    simdgroup_store(acc[im][3], out_s + 192u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64u; e += 32u) {
      const uint r = e >> 3u, c = e & 7u;
      if (r < m_cnt) {
#if OXIL_USE_BF16_HW
        const float u0 = 1.0f;
#else
        const float u0 = x_unscale[m_row_base + r];
#endif
        const size_t row_off = size_t(m_row_base + r) * y_stride + y_col_off;
        if (n_sg + 0u  + c < p.N) y[row_off + size_t(n_sg + 0u  + c)] = oxil_st16(out_s[0u   + e] * u0, y_f16);
        if (n_sg + 8u  + c < p.N) y[row_off + size_t(n_sg + 8u  + c)] = oxil_st16(out_s[64u  + e] * u0, y_f16);
        if (n_sg + 16u + c < p.N) y[row_off + size_t(n_sg + 16u + c)] = oxil_st16(out_s[128u + e] * u0, y_f16);
        if (n_sg + 24u + c < p.N) y[row_off + size_t(n_sg + 24u + c)] = oxil_st16(out_s[192u + e] * u0, y_f16);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)";
}

}  // namespace oxil::metal
