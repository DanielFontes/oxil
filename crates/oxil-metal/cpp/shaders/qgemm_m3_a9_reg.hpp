#pragma once

#include "oxil_table16_common.hpp"

#include <string>

namespace oxil::metal {

// 1-TG 32-thread Apple9 Metal 3.2 probe verifying 0.0 ULP `simdgroup_bfloat8x8` `thread_elements()`
// bijection and transient register-level `oxil_mma_bf16_acc` accumulation.
inline const std::string kA9LaneProbeSource = std::string(R"(
#pragma clang fp reassociate(off)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
)") + kOxilTable16CommonMsl + R"(
__attribute__((always_inline))
inline void oxil_mma_bf16_acc(thread float2& c, bfloat2 a, bfloat2 b) {
  simdgroup_bfloat8x8 ma, mb;
  simdgroup_float8x8 mc;
  ma.thread_elements()[0] = a.x; ma.thread_elements()[1] = a.y;
  mb.thread_elements()[0] = b.x; mb.thread_elements()[1] = b.y;
  mc.thread_elements()[0] = c.x; mc.thread_elements()[1] = c.y;
  simdgroup_multiply_accumulate(mc, ma, mb, mc);
  c = float2(mc.thread_elements()[0], mc.thread_elements()[1]);
}
kernel void oxil_a9_lane_probe(
    const device bfloat* a_in [[buffer(0)]], const device bfloat* b_in [[buffer(1)]],
    device float* c_out [[buffer(2)]], device ushort2* a_chk [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]) {
  simdgroup_bfloat8x8 ma;
  simdgroup_load(ma, a_in, 8);
  a_chk[lane] = as_type<ushort2>(bfloat2(ma.thread_elements()[0], ma.thread_elements()[1]));
  const uint r = oxil_a9_lane_row(lane), c0 = oxil_a9_lane_col0(lane);
  const bfloat2 av = bfloat2(a_in[r * 8u + c0], a_in[r * 8u + c0 + 1u]);
  const bfloat2 bv = bfloat2(b_in[r * 8u + c0], b_in[r * 8u + c0 + 1u]);
  float2 acc = float2(0.0f);
  oxil_mma_bf16_acc(acc, av, bv);
  c_out[r * 8u + c0] = acc.x; c_out[r * 8u + c0 + 1u] = acc.y;
}
)";

// Pre-swizzle X [M, K] (BF16/F16) into `table[16*L*K]` + `sums32[L*K]` bytes, zeroing padding rows.
// Grid: `{K/32, L, 1}`, TG: `{128, 1, 1}` (0 B SRAM, 0 barriers).
inline const std::string kA9Table16PrepSource = std::string(R"(
#pragma clang fp reassociate(off)
#include <metal_stdlib>
using namespace metal;
)") + kOxilTable16CommonMsl + R"(
kernel void oxil_table16_x(
    const device ushort* x_in [[buffer(0)]], device bfloat* table [[buffer(1)]],
    device float* sums32 [[buffer(2)]], constant uint4& mkf [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint M = mkf.x, K = mkf.y, kb = tgp.x, l = tgp.y, n_blk = K >> 5u;
  const bool x_f16 = (mkf.z != 0u);
  const uint m0 = sg * 2u, m1 = m0 + 1u, row0 = l * 8u + m0, row1 = l * 8u + m1;
  const uint k = kb * 32u + lane;
  bfloat b0 = bfloat(0.0bf), b1 = bfloat(0.0bf);
  if (row0 < M) {
    const ushort r0 = x_in[size_t(row0) * size_t(K) + size_t(k)];
    b0 = x_f16 ? bfloat(as_type<half>(r0)) : as_type<bfloat>(r0);
  }
  if (row1 < M) {
    const ushort r1 = x_in[size_t(row1) * size_t(K) + size_t(k)];
    b1 = x_f16 ? bfloat(as_type<half>(r1)) : as_type<bfloat>(r1);
  }
  const size_t blk = size_t(l) * size_t(n_blk) + size_t(kb);
  const uint off0 = oxil_t16_offset(lane & 3u, lane >> 3u, (lane >> 2u) & 1u, m0);
  reinterpret_cast<device bfloat2*>(table + blk * 256u + off0)[0] = bfloat2(b0, b1);
  // Sum the exact bfloat values written to `table` so `128 * sum32` cancels to 0 ULP even for F16.
  const float s0 = simd_sum(float(b0)), s1 = simd_sum(float(b1));
  if (lane == 0u) { sums32[blk * 8u + m0] = s0; sums32[blk * 8u + m1] = s1; }
}
)";

// Apple9 (M3/M4) Register-Code BF16 MMA (`bits in {2,3,4,5,6,8}`, `gs in {32,64,128,256}`):
// zero-repack stride-4 pairing (`0x43004300u | code` normal BF16 `128+c`; exact `bfloat2` Q8),
// strictly transient `simdgroup_bfloat8x8`/`simdgroup_float8x8`, 0 B SRAM on `n64`/`swiglu`,
// 2 KB SRAM epilogue on `n32_wk2`/`n16_wk4`, 3x xor `{16,4,2}` on `lm_head_argmax`.
inline std::string build_qgemm_a9_reg_source(int bits, int gs) {
  std::string src = "#pragma clang fp reassociate(off)\n"
                    "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\n"
                    "using namespace metal;\n"
                    "#define OXIL_BITS " + std::to_string(bits) + "\n"
                    "#define OXIL_GS " + std::to_string(gs) + "\n";
  src += kOxilTable16CommonMsl;
  src += R"(
struct QgemmParams {
  uint M, N, K, group_size, bits, prefix_rows, tail_start, flags, y_stride, y_col_off, pad0, pad1;
};
inline uint oxil_map_row(uint r, constant QgemmParams& p) {
  return (p.prefix_rows == 0u || r < p.prefix_rows) ? r : (p.tail_start + (r - p.prefix_rows));
}
inline float oxil_ld16(ushort v, bool f16) {
  return f16 ? float(as_type<half>(v)) : float(as_type<bfloat>(v));
}
inline ushort oxil_st16(float v, bool f16) {
  return f16 ? as_type<ushort>(half(metal::clamp(v, -65504.0f, 65504.0f))) : as_type<ushort>(bfloat(v));
}
inline float oxil_a9_swiglu_act(float g, float u, bool use_gelu) {
  if (use_gelu) {
    if (g > 10.0f) return g * u;
    if (g < -10.0f) return 0.0f;
    const float gc = metal::clamp(g, -10.0f, 10.0f);
    const float inner = metal::clamp(0.7978845608f * (gc + 0.044715f * gc * gc * gc), -20.0f, 20.0f);
    return 0.5f * g * (1.0f + metal::precise::tanh(inner)) * u;
  }
  const float e = metal::precise::exp(-metal::abs(g));
  const float sig = (g >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
  return g * sig * u;
}

__attribute__((always_inline))
inline void oxil_mma_bf16_acc(thread float2& c, bfloat2 a, bfloat2 b) {
  simdgroup_bfloat8x8 ma, mb;
  simdgroup_float8x8 mc;
  ma.thread_elements()[0] = a.x; ma.thread_elements()[1] = a.y;
  mb.thread_elements()[0] = b.x; mb.thread_elements()[1] = b.y;
  mc.thread_elements()[0] = c.x; mc.thread_elements()[1] = c.y;
  simdgroup_multiply_accumulate(mc, ma, mb, mc);
  c = float2(mc.thread_elements()[0], mc.thread_elements()[1]);
}

__attribute__((always_inline))
inline void oxil_a9_unpack8(
    const device uint8_t* p, thread bfloat2& a0, thread bfloat2& a1,
    thread bfloat2& a2, thread bfloat2& a3) {
#if OXIL_BITS == 4
  const uint32_t u = reinterpret_cast<const device uint32_t*>(p)[0];
  a0 = as_type<bfloat2>((u & 0x000F000Fu) | 0x43004300u);
  a1 = as_type<bfloat2>(((u >> 4u)  & 0x000F000Fu) | 0x43004300u);
  a2 = as_type<bfloat2>(((u >> 8u)  & 0x000F000Fu) | 0x43004300u);
  a3 = as_type<bfloat2>(((u >> 12u) & 0x000F000Fu) | 0x43004300u);
#elif OXIL_BITS == 8
  const device uint32_t* up = reinterpret_cast<const device uint32_t*>(p);
  const uchar4 lo = as_type<uchar4>(up[0]), hi = as_type<uchar4>(up[1]);
  a0 = bfloat2(float2(float(lo.x), float(hi.x)));
  a1 = bfloat2(float2(float(lo.y), float(hi.y)));
  a2 = bfloat2(float2(float(lo.z), float(hi.z)));
  a3 = bfloat2(float2(float(lo.w), float(hi.w)));
#elif OXIL_BITS == 2
  const uint32_t u = uint32_t(reinterpret_cast<const device uint16_t*>(p)[0]);
  const uint32_t v = (u & 0xFFu) | ((u & 0xFF00u) << 8u);
  a0 = as_type<bfloat2>((v & 0x00030003u) | 0x43004300u);
  a1 = as_type<bfloat2>(((v >> 2u) & 0x00030003u) | 0x43004300u);
  a2 = as_type<bfloat2>(((v >> 4u) & 0x00030003u) | 0x43004300u);
  a3 = as_type<bfloat2>(((v >> 6u) & 0x00030003u) | 0x43004300u);
#elif OXIL_BITS == 3
  const uint32_t u = uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u);
  const uint32_t v = (u & 0xFFFu) | ((u & 0xFFF000u) << 4u);
  a0 = as_type<bfloat2>((v & 0x00070007u) | 0x43004300u);
  a1 = as_type<bfloat2>(((v >> 3u) & 0x00070007u) | 0x43004300u);
  a2 = as_type<bfloat2>(((v >> 6u) & 0x00070007u) | 0x43004300u);
  a3 = as_type<bfloat2>(((v >> 9u) & 0x00070007u) | 0x43004300u);
#elif OXIL_BITS == 5
  const uint32_t lo = uint32_t(p[0]) | (uint32_t(p[1]) << 8u)
                    | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u);
  const uint32_t h20 = (lo >> 20u) | (uint32_t(p[4]) << 12u);
  a0 = as_type<bfloat2>(((lo & 0x1Fu) | ((h20 & 0x1Fu) << 16u)) | 0x43004300u);
  a1 = as_type<bfloat2>((((lo >> 5u)  & 0x1Fu) | (((h20 >> 5u)  & 0x1Fu) << 16u)) | 0x43004300u);
  a2 = as_type<bfloat2>((((lo >> 10u) & 0x1Fu) | (((h20 >> 10u) & 0x1Fu) << 16u)) | 0x43004300u);
  a3 = as_type<bfloat2>((((lo >> 15u) & 0x1Fu) | (((h20 >> 15u) & 0x1Fu) << 16u)) | 0x43004300u);
#elif OXIL_BITS == 6
  const device uint16_t* u16 = reinterpret_cast<const device uint16_t*>(p);
  const uint32_t w0 = uint32_t(u16[0]), w1 = uint32_t(u16[1]), w2 = uint32_t(u16[2]);
  const uint32_t lo24 = w0 | ((w1 & 0xFFu) << 16u), hi24 = (w1 >> 8u) | (w2 << 8u);
  a0 = as_type<bfloat2>(((lo24 & 0x3Fu) | ((hi24 & 0x3Fu) << 16u)) | 0x43004300u);
  a1 = as_type<bfloat2>((((lo24 >> 6u)  & 0x3Fu) | (((hi24 >> 6u)  & 0x3Fu) << 16u)) | 0x43004300u);
  a2 = as_type<bfloat2>((((lo24 >> 12u) & 0x3Fu) | (((hi24 >> 12u) & 0x3Fu) << 16u)) | 0x43004300u);
  a3 = as_type<bfloat2>((((lo24 >> 18u) & 0x3Fu) | (((hi24 >> 18u) & 0x3Fu) << 16u)) | 0x43004300u);
#endif
}

__attribute__((always_inline))
inline float oxil_a9_eff_bias(float sf, float bf) {
#if OXIL_BITS == 8
  (void)sf; return bf;
#else
  return fma(-128.0f, sf, bf);
#endif
}

template <uint L>
__attribute__((always_inline))
inline void oxil_a9_mma32_row(
    const device uint8_t* wp, bool ok, float sf, float sb,
    const thread uint4 (&bx)[L], const thread float2 (&sm)[L], thread float2 (&acc)[L]) {
  bfloat2 a0 = bfloat2(0.0bf), a1 = bfloat2(0.0bf), a2 = bfloat2(0.0bf), a3 = bfloat2(0.0bf);
  if (ok) oxil_a9_unpack8(wp, a0, a1, a2, a3);
  float2 d[L];
#pragma unroll
  for (uint l = 0u; l < L; ++l) d[l] = float2(0.0f);
#pragma unroll
  for (uint l = 0u; l < L; ++l) oxil_mma_bf16_acc(d[l], a0, as_type<bfloat2>(bx[l].x));
#pragma unroll
  for (uint l = 0u; l < L; ++l) oxil_mma_bf16_acc(d[l], a1, as_type<bfloat2>(bx[l].y));
#pragma unroll
  for (uint l = 0u; l < L; ++l) oxil_mma_bf16_acc(d[l], a2, as_type<bfloat2>(bx[l].z));
#pragma unroll
  for (uint l = 0u; l < L; ++l) oxil_mma_bf16_acc(d[l], a3, as_type<bfloat2>(bx[l].w));
#pragma unroll
  for (uint l = 0u; l < L; ++l) acc[l] = fma(sf, d[l], fma(sb, sm[l], acc[l]));
}

template <uint L>
inline void oxil_a9_store_y(
    device ushort* y, constant QgemmParams& p, uint out_r, uint c0, bool y_f16,
    const thread float2 (&acc)[L]) {
  if (out_r >= p.N) return;
  const size_t ys = size_t((p.y_stride != 0u) ? p.y_stride : p.N);
  const size_t yo = size_t(p.y_col_off) + size_t(out_r);
#pragma unroll
  for (uint l = 0u; l < L; ++l) {
    const uint m0 = l * 8u + c0, m1 = m0 + 1u;
    if (m0 < p.M) y[size_t(m0) * ys + yo] = oxil_st16(acc[l].x, y_f16);
    if (m1 < p.M) y[size_t(m1) * ys + yo] = oxil_st16(acc[l].y, y_f16);
  }
}

template <uint L, uint BN, uint WK>
inline void oxil_a9_reg_kloop(
    const device uint4* table, const device float2* sums32, const device uint8_t* w,
    const device ushort* scales, const device ushort* biases, constant QgemmParams& p,
    uint n_sg, uint sg_k, uint lane, thread float2 (&acc0)[L], thread float2 (&acc1)[L]) {
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));
  constexpr uint GS_BLK = uint(OXIL_GS) >> 5u;
  const uint r_loc = oxil_a9_lane_row(lane), c0 = oxil_a9_lane_col0(lane), kp = c0 >> 1u;
  const uint out_r0 = n_sg + r_loc, out_r1 = n_sg + 8u + r_loc;
  const bool ok0 = (out_r0 < p.N), ok1 = (out_r1 < p.N);
  const size_t sr0 = ok0 ? size_t(oxil_map_row(out_r0, p)) : 0u;
  const size_t sr1 = ok1 ? size_t(oxil_map_row(out_r1, p)) : 0u;
  const size_t w_rb = size_t(p.K) * size_t(OXIL_BITS) / 8u, ng = size_t(p.K / uint(OXIL_GS));
  const uint n_blk = p.K >> 5u;
  const size_t kp_off = size_t(kp) * size_t(OXIL_BITS), blk_step = size_t(WK) * size_t(4u * OXIL_BITS);
  const device uint8_t* wp0 = w + sr0 * w_rb + size_t(sg_k) * size_t(4u * OXIL_BITS) + kp_off;
  const device uint8_t* wp1 = w + sr1 * w_rb + size_t(sg_k) * size_t(4u * OXIL_BITS) + kp_off;
  const device ushort* sp0 = scales + sr0 * ng; const device ushort* bp0 = biases + sr0 * ng;
  const device ushort* sp1 = scales + sr1 * ng; const device ushort* bp1 = biases + sr1 * ng;
  const bool w_f16 = ((p.flags & 2u) != 0u);

#pragma unroll
  for (uint l = 0u; l < L; ++l) { acc0[l] = float2(0.0f); acc1[l] = float2(0.0f); }
  float sf0 = 0.0f, sb0 = 0.0f, sf1 = 0.0f, sb1 = 0.0f;
  for (uint kb = sg_k; kb < n_blk; kb += WK) {
    if (WK > 1u || (kb & (GS_BLK - 1u)) == 0u) {
      const uint g = (kb << 5u) >> G_SHIFT;
      if (ok0) { sf0 = oxil_ld16(sp0[g], w_f16); sb0 = oxil_a9_eff_bias(sf0, oxil_ld16(bp0[g], w_f16)); }
      if (ok1) { sf1 = oxil_ld16(sp1[g], w_f16); sb1 = oxil_a9_eff_bias(sf1, oxil_ld16(bp1[g], w_f16)); }
    }
    uint4 bx[L]; float2 sm[L];
#pragma unroll
    for (uint l = 0u; l < L; ++l) {
      const size_t blk = size_t(l) * size_t(n_blk) + size_t(kb);
      bx[l] = table[blk * 32u + size_t(lane)];
      sm[l] = sums32[blk * 4u + size_t(kp)];
    }
    oxil_a9_mma32_row<L>(wp0, ok0, sf0, sb0, bx, sm, acc0);
    oxil_a9_mma32_row<L>(wp1, ok1, sf1, sb1, bx, sm, acc1);
    wp0 += blk_step; wp1 += blk_step;
  }
}

template <uint L, uint BN, uint WK>
inline void oxil_a9_reg_wk_epilogue(
    device ushort* y, constant QgemmParams& p, threadgroup float2* red,
    uint n_sg, uint sg, uint sg_n, uint sg_k, uint lane,
    const thread float2 (&acc0)[L], const thread float2 (&acc1)[L]) {
  const uint r_loc = oxil_a9_lane_row(lane), c0 = oxil_a9_lane_col0(lane);
  const uint out_r0 = n_sg + r_loc, out_r1 = n_sg + 8u + r_loc;
  const bool ok0 = (out_r0 < p.N), ok1 = (out_r1 < p.N), y_f16 = ((p.flags & 4u) != 0u);
  const size_t ys = size_t((p.y_stride != 0u) ? p.y_stride : p.N), y_co = size_t(p.y_col_off);
#pragma unroll
  for (uint l = 0u; l < L; ++l) {
    red[sg * 64u + lane] = acc0[l];
    red[sg * 64u + 32u + lane] = acc1[l];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_k == 0u) {
      float2 v0, v1;
      if (WK == 2u) {
        const uint b0 = sg_n * 128u, b1 = b0 + 64u;
        v0 = red[b0 + lane] + red[b1 + lane];
        v1 = red[b0 + 32u + lane] + red[b1 + 32u + lane];
      } else {
        v0 = red[lane] + red[64u + lane] + red[128u + lane] + red[192u + lane];
        v1 = red[32u + lane] + red[96u + lane] + red[160u + lane] + red[224u + lane];
      }
      const uint m0 = l * 8u + c0, m1 = m0 + 1u;
      if (ok0) {
        if (m0 < p.M) y[size_t(m0) * ys + y_co + size_t(out_r0)] = oxil_st16(v0.x, y_f16);
        if (m1 < p.M) y[size_t(m1) * ys + y_co + size_t(out_r0)] = oxil_st16(v0.y, y_f16);
      }
      if (ok1) {
        if (m0 < p.M) y[size_t(m0) * ys + y_co + size_t(out_r1)] = oxil_st16(v1.x, y_f16);
        if (m1 < p.M) y[size_t(m1) * ys + y_co + size_t(out_r1)] = oxil_st16(v1.y, y_f16);
      }
    }
    if (l + 1u < L) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <uint L>
inline void oxil_a9_reg_swiglu_impl(
    const device uint4* table, const device float2* sums32,
    const device uint8_t* wg, const device ushort* sg_p, const device ushort* bg_p,
    const device uint8_t* wu, const device ushort* su_p, const device ushort* bu_p,
    device ushort* y, constant QgemmParams& p, uint2 tgp, uint sg, uint lane) {
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));
  constexpr uint GS_BLK = uint(OXIL_GS) >> 5u;
  const uint r_loc = oxil_a9_lane_row(lane), c0 = oxil_a9_lane_col0(lane), kp = c0 >> 1u;
  const uint out_r = tgp.y * 32u + sg * 8u + r_loc;
  const bool ok = (out_r < p.N);
  const size_t sr = ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const size_t w_rb = size_t(p.K) * size_t(OXIL_BITS) / 8u, ng = size_t(p.K / uint(OXIL_GS));
  const uint n_blk = p.K >> 5u;
  const size_t kp_off = size_t(kp) * size_t(OXIL_BITS), blk_step = size_t(4u * OXIL_BITS);
  const device uint8_t* wpg = wg + sr * w_rb + kp_off; const device uint8_t* wpu = wu + sr * w_rb + kp_off;
  const device ushort* spg = sg_p + sr * ng; const device ushort* bpg = bg_p + sr * ng;
  const device ushort* spu = su_p + sr * ng; const device ushort* bpu = bu_p + sr * ng;
  const bool w_f16 = ((p.flags & 2u) != 0u), y_f16 = ((p.flags & 4u) != 0u), use_gelu = ((p.flags & 8u) != 0u);

  float2 acc_g[L], acc_u[L];
#pragma unroll
  for (uint l = 0u; l < L; ++l) { acc_g[l] = float2(0.0f); acc_u[l] = float2(0.0f); }
  float sfg = 0.0f, sbg = 0.0f, sfu = 0.0f, sbu = 0.0f;
  for (uint kb = 0u; kb < n_blk; ++kb) {
    if ((kb & (GS_BLK - 1u)) == 0u && ok) {
      const uint g = (kb << 5u) >> G_SHIFT;
      sfg = oxil_ld16(spg[g], w_f16); sbg = oxil_a9_eff_bias(sfg, oxil_ld16(bpg[g], w_f16));
      sfu = oxil_ld16(spu[g], w_f16); sbu = oxil_a9_eff_bias(sfu, oxil_ld16(bpu[g], w_f16));
    }
    uint4 bx[L]; float2 sm[L];
#pragma unroll
    for (uint l = 0u; l < L; ++l) {
      const size_t blk = size_t(l) * size_t(n_blk) + size_t(kb);
      bx[l] = table[blk * 32u + size_t(lane)];
      sm[l] = sums32[blk * 4u + size_t(kp)];
    }
    oxil_a9_mma32_row<L>(wpg, ok, sfg, sbg, bx, sm, acc_g);
    oxil_a9_mma32_row<L>(wpu, ok, sfu, sbu, bx, sm, acc_u);
    wpg += blk_step; wpu += blk_step;
  }
  if (!ok) return;
  const size_t ys = size_t((p.y_stride != 0u) ? p.y_stride : p.N), yo = size_t(p.y_col_off) + size_t(out_r);
#pragma unroll
  for (uint l = 0u; l < L; ++l) {
    const uint m0 = l * 8u + c0, m1 = m0 + 1u;
    if (m0 < p.M) y[size_t(m0) * ys + yo] = oxil_st16(oxil_a9_swiglu_act(acc_g[l].x, acc_u[l].x, use_gelu), y_f16);
    if (m1 < p.M) y[size_t(m1) * ys + yo] = oxil_st16(oxil_a9_swiglu_act(acc_g[l].y, acc_u[l].y, use_gelu), y_f16);
  }
}

template <uint L>
inline void oxil_a9_reg_argmax_epilogue(
    device float* tile_vals, device uint* tile_ids, constant QgemmParams& p,
    threadgroup float* sv, threadgroup uint* si, uint2 tgp, uint sg, uint lane,
    const thread float2 (&acc0)[L], const thread float2 (&acc1)[L]) {
  const uint n_sg = tgp.y * 64u + sg * 16u;
  const uint r_loc = oxil_a9_lane_row(lane), c0 = oxil_a9_lane_col0(lane);
  const uint out_r0 = n_sg + r_loc, out_r1 = n_sg + 8u + r_loc;
  const bool ok0 = (out_r0 < p.N), ok1 = (out_r1 < p.N);
  const uint id0 = ok0 ? oxil_map_row(out_r0, p) : 0xFFFFFFFFu;
  const uint id1 = ok1 ? oxil_map_row(out_r1, p) : 0xFFFFFFFFu;
#pragma unroll
  for (uint l = 0u; l < L; ++l) {
    float vx = ok0 ? acc0[l].x : -FLT_MAX; uint ix = id0;
    float vx1 = ok1 ? acc1[l].x : -FLT_MAX;
    if (vx1 > vx || (vx1 == vx && id1 < ix)) { vx = vx1; ix = id1; }
    float vy = ok0 ? acc0[l].y : -FLT_MAX; uint iy = id0;
    float vy1 = ok1 ? acc1[l].y : -FLT_MAX;
    if (vy1 > vy || (vy1 == vy && id1 < iy)) { vy = vy1; iy = id1; }
    // 3x simd_shuffle_xor masks {16, 4, 2}: reduces all 8 rows (`r_loc`) at fixed token pair `(c0, c0+1)`.
    const ushort masks[3] = {16, 4, 2};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const float ovx = simd_shuffle_xor(vx, masks[k]); const uint oix = simd_shuffle_xor(ix, masks[k]);
      if (ovx > vx || (ovx == vx && oix < ix)) { vx = ovx; ix = oix; }
      const float ovy = simd_shuffle_xor(vy, masks[k]); const uint oiy = simd_shuffle_xor(iy, masks[k]);
      if (ovy > vy || (ovy == vy && oiy < iy)) { vy = ovy; iy = oiy; }
    }
    if (r_loc == 0u) {
      sv[sg * 32u + l * 8u + c0] = vx;      si[sg * 32u + l * 8u + c0] = ix;
      sv[sg * 32u + l * 8u + c0 + 1u] = vy; si[sg * 32u + l * 8u + c0 + 1u] = iy;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < L * 8u && lane < p.M) {
    float bv = sv[lane]; uint bi = si[lane];
#pragma unroll
    for (uint s = 1u; s < 4u; ++s) {
      const float v = sv[s * 32u + lane]; const uint id = si[s * 32u + lane];
      if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    const uint n_tiles = (p.N + 63u) / 64u;
    tile_vals[size_t(lane) * size_t(n_tiles) + size_t(tgp.y)] = bv;
    tile_ids[size_t(lane) * size_t(n_tiles) + size_t(tgp.y)] = bi;
  }
}

#define OXIL_A9_DEF_N64(NAME, LVAL) \
kernel void NAME( \
    const device uint4* table [[buffer(0)]], const device float2* sums32 [[buffer(1)]], \
    const device uint8_t* w [[buffer(2)]], const device ushort* scales [[buffer(3)]], \
    const device ushort* biases [[buffer(4)]], device ushort* y [[buffer(5)]], \
    constant QgemmParams& p [[buffer(6)]], uint2 tgp [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  const uint n_sg = tgp.y * 64u + sg * 16u; \
  float2 acc0[LVAL], acc1[LVAL]; \
  oxil_a9_reg_kloop<LVAL, 64u, 1u>(table, sums32, w, scales, biases, p, n_sg, 0u, lane, acc0, acc1); \
  const uint r_loc = oxil_a9_lane_row(lane), c0 = oxil_a9_lane_col0(lane); \
  const bool y_f16 = ((p.flags & 4u) != 0u); \
  oxil_a9_store_y<LVAL>(y, p, n_sg + r_loc, c0, y_f16, acc0); \
  oxil_a9_store_y<LVAL>(y, p, n_sg + 8u + r_loc, c0, y_f16, acc1); \
}

#define OXIL_A9_DEF_WK(NAME, LVAL, BNVAL, WKVAL) \
kernel void NAME( \
    const device uint4* table [[buffer(0)]], const device float2* sums32 [[buffer(1)]], \
    const device uint8_t* w [[buffer(2)]], const device ushort* scales [[buffer(3)]], \
    const device ushort* biases [[buffer(4)]], device ushort* y [[buffer(5)]], \
    constant QgemmParams& p [[buffer(6)]], uint2 tgp [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float2 red[256]; \
  const uint sg_n = (WKVAL == 2u) ? (sg >> 1u) : 0u; \
  const uint sg_k = (WKVAL == 2u) ? (sg & 1u) : sg; \
  const uint n_sg = tgp.y * BNVAL + sg_n * 16u; \
  float2 acc0[LVAL], acc1[LVAL]; \
  oxil_a9_reg_kloop<LVAL, BNVAL, WKVAL>(table, sums32, w, scales, biases, p, n_sg, sg_k, lane, acc0, acc1); \
  oxil_a9_reg_wk_epilogue<LVAL, BNVAL, WKVAL>(y, p, red, n_sg, sg, sg_n, sg_k, lane, acc0, acc1); \
}

#define OXIL_A9_DEF_SWIGLU(NAME, LVAL) \
kernel void NAME( \
    const device uint4* table [[buffer(0)]], const device float2* sums32 [[buffer(1)]], \
    const device uint8_t* wg [[buffer(2)]], const device ushort* sg_p [[buffer(3)]], \
    const device ushort* bg_p [[buffer(4)]], const device uint8_t* wu [[buffer(5)]], \
    const device ushort* su_p [[buffer(6)]], const device ushort* bu_p [[buffer(7)]], \
    device ushort* y [[buffer(8)]], constant QgemmParams& p [[buffer(9)]], \
    uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  oxil_a9_reg_swiglu_impl<LVAL>(table, sums32, wg, sg_p, bg_p, wu, su_p, bu_p, y, p, tgp, sg, lane); \
}

#define OXIL_A9_DEF_ARGMAX(NAME, LVAL) \
kernel void NAME( \
    const device uint4* table [[buffer(0)]], const device float2* sums32 [[buffer(1)]], \
    const device uint8_t* w [[buffer(2)]], const device ushort* scales [[buffer(3)]], \
    const device ushort* biases [[buffer(4)]], device float* tile_vals [[buffer(5)]], \
    device uint* tile_ids [[buffer(6)]], constant QgemmParams& p [[buffer(7)]], \
    uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float sv[4 * 32]; threadgroup uint si[4 * 32]; \
  const uint n_sg = tgp.y * 64u + sg * 16u; \
  float2 acc0[LVAL], acc1[LVAL]; \
  oxil_a9_reg_kloop<LVAL, 64u, 1u>(table, sums32, w, scales, biases, p, n_sg, 0u, lane, acc0, acc1); \
  oxil_a9_reg_argmax_epilogue<LVAL>(tile_vals, tile_ids, p, sv, si, tgp, sg, lane, acc0, acc1); \
}

OXIL_A9_DEF_N64(oxil_qgemm_a9_reg_n64_l1, 1u)
OXIL_A9_DEF_N64(oxil_qgemm_a9_reg_n64_l2, 2u)
OXIL_A9_DEF_N64(oxil_qgemm_a9_reg_n64_l3, 3u)
OXIL_A9_DEF_N64(oxil_qgemm_a9_reg_n64_l4, 4u)
OXIL_A9_DEF_WK(oxil_qgemm_a9_reg_n32_wk2_l1, 1u, 32u, 2u)
OXIL_A9_DEF_WK(oxil_qgemm_a9_reg_n32_wk2_l2, 2u, 32u, 2u)
OXIL_A9_DEF_WK(oxil_qgemm_a9_reg_n32_wk2_l3, 3u, 32u, 2u)
OXIL_A9_DEF_WK(oxil_qgemm_a9_reg_n32_wk2_l4, 4u, 32u, 2u)
OXIL_A9_DEF_WK(oxil_qgemm_a9_reg_n16_wk4_l1, 1u, 16u, 4u)
OXIL_A9_DEF_WK(oxil_qgemm_a9_reg_n16_wk4_l2, 2u, 16u, 4u)
OXIL_A9_DEF_WK(oxil_qgemm_a9_reg_n16_wk4_l3, 3u, 16u, 4u)
OXIL_A9_DEF_WK(oxil_qgemm_a9_reg_n16_wk4_l4, 4u, 16u, 4u)
OXIL_A9_DEF_SWIGLU(oxil_qgemm_a9_reg_swiglu_l1, 1u)
OXIL_A9_DEF_SWIGLU(oxil_qgemm_a9_reg_swiglu_l2, 2u)
OXIL_A9_DEF_SWIGLU(oxil_qgemm_a9_reg_swiglu_l3, 3u)
OXIL_A9_DEF_SWIGLU(oxil_qgemm_a9_reg_swiglu_l4, 4u)
OXIL_A9_DEF_ARGMAX(oxil_lm_head_argmax_a9_reg_l1, 1u)
OXIL_A9_DEF_ARGMAX(oxil_lm_head_argmax_a9_reg_l2, 2u)
OXIL_A9_DEF_ARGMAX(oxil_lm_head_argmax_a9_reg_l3, 3u)
OXIL_A9_DEF_ARGMAX(oxil_lm_head_argmax_a9_reg_l4, 4u)
)";
  return src;
}

}  // namespace oxil::metal
