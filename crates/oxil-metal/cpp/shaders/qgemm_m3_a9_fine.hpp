#pragma once

#include <string>

namespace oxil::metal {

// Apple9 (M3/M4) fine 8-row staged prefill tiles (`BM in {24, 40, 48, 56}`, `BN = 64`, `BK = 32`):
// - `2x2` simdgroup layout (`TG = 128`), `<= 9.6 KB` SRAM (`(56+64)*40*2 = 9600 B`).
// - 1x weight DRAM read, raw BF16/F16 `x` directly, normal-range BF16 dequant (`| 0x43004300u - 128.0bf`).
inline std::string build_qgemm_a9_fine_source(int bits, int gs) {
  std::string src = "#pragma clang fp reassociate(off)\n"
                    "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\n"
                    "using namespace metal;\n"
                    "#define OXIL_BITS " + std::to_string(bits) + "\n"
                    "#define OXIL_GS " + std::to_string(gs) + "\n";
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

inline void oxil_a9_fine_deq16(
    const device uint8_t* p, float sf, float bf, threadgroup bfloat4* dst) {
#if OXIL_BITS == 4
  const device uint32_t* up = reinterpret_cast<const device uint32_t*>(p);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t u = up[h];
    const bfloat2 q04 = as_type<bfloat2>((u & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q15 = as_type<bfloat2>(((u >> 4u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q26 = as_type<bfloat2>(((u >> 8u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q37 = as_type<bfloat2>(((u >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
    dst[h * 2 + 0] = bfloat4(fma(float4(q04.x, q15.x, q26.x, q37.x), sf, bf));
    dst[h * 2 + 1] = bfloat4(fma(float4(q04.y, q15.y, q26.y, q37.y), sf, bf));
  }
#elif OXIL_BITS == 8
  const device uint32_t* up = reinterpret_cast<const device uint32_t*>(p);
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = bfloat4(fma(float4(as_type<uchar4>(up[i])), sf, bf));
#elif OXIL_BITS == 6
  const device uint32_t* up = reinterpret_cast<const device uint32_t*>(p);
  const uint32_t a0 = up[0], a1 = up[1], a2 = up[2];
  const uint32_t tv[4] = {a0, (a0 >> 24u) | (a1 << 8u), (a1 >> 16u) | (a2 << 16u), a2 >> 8u};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t t = tv[i];
    const bfloat2 lo = as_type<bfloat2>(((t & 0x3Fu) | (((t >> 6u) & 0x3Fu) << 16u)) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 hi = as_type<bfloat2>((((t >> 12u) & 0x3Fu) | (((t >> 18u) & 0x3Fu) << 16u)) | 0x43004300u) - bfloat2(128.0bf);
    dst[i] = bfloat4(fma(float4(bfloat4(lo, hi)), sf, bf));
  }
#elif OXIL_BITS == 3
  const device uint16_t* u = reinterpret_cast<const device uint16_t*>(p);
  const uint32_t u0 = u[0], u1 = u[1], u2 = u[2];
  const uint32_t vs[2] = {u0 | ((u1 & 0xFFu) << 16u), (u1 >> 8u) | (u2 << 8u)};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t v = (vs[h] & 0xFFFu) | ((vs[h] & 0xFFF000u) << 4u);
    const bfloat2 q04 = as_type<bfloat2>((v & 0x00070007u) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q15 = as_type<bfloat2>(((v >> 3u) & 0x00070007u) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q26 = as_type<bfloat2>(((v >> 6u) & 0x00070007u) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q37 = as_type<bfloat2>(((v >> 9u) & 0x00070007u) | 0x43004300u) - bfloat2(128.0bf);
    dst[h * 2 + 0] = bfloat4(fma(float4(q04.x, q15.x, q26.x, q37.x), sf, bf));
    dst[h * 2 + 1] = bfloat4(fma(float4(q04.y, q15.y, q26.y, q37.y), sf, bf));
  }
#elif OXIL_BITS == 2
  const uint32_t v = reinterpret_cast<const device uint32_t*>(p)[0];
  const bfloat2 q0 = as_type<bfloat2>((v & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
  const bfloat2 q1 = as_type<bfloat2>(((v >> 2u)  & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
  const bfloat2 q2 = as_type<bfloat2>(((v >> 4u)  & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
  const bfloat2 q3 = as_type<bfloat2>(((v >> 6u)  & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
  const bfloat2 q4 = as_type<bfloat2>(((v >> 8u)  & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
  const bfloat2 q5 = as_type<bfloat2>(((v >> 10u) & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
  const bfloat2 q6 = as_type<bfloat2>(((v >> 12u) & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
  const bfloat2 q7 = as_type<bfloat2>(((v >> 14u) & 0x00030003u) | 0x43004300u) - bfloat2(128.0bf);
  dst[0] = bfloat4(fma(float4(q0.x, q1.x, q2.x, q3.x), sf, bf));
  dst[1] = bfloat4(fma(float4(q4.x, q5.x, q6.x, q7.x), sf, bf));
  dst[2] = bfloat4(fma(float4(q0.y, q1.y, q2.y, q3.y), sf, bf));
  dst[3] = bfloat4(fma(float4(q4.y, q5.y, q6.y, q7.y), sf, bf));
#elif OXIL_BITS == 5
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const device uint8_t* q = p + h * 5;
    const uint32_t lo = uint32_t(q[0]) | (uint32_t(q[1]) << 8u)
                      | (uint32_t(q[2]) << 16u) | (uint32_t(q[3]) << 24u);
    const uint32_t h20 = (lo >> 20u) | (uint32_t(q[4]) << 12u);
    const bfloat2 q04 = as_type<bfloat2>(((lo & 0x1Fu) | ((h20 & 0x1Fu) << 16u)) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q15 = as_type<bfloat2>((((lo >> 5u)  & 0x1Fu) | (((h20 >> 5u)  & 0x1Fu) << 16u)) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q26 = as_type<bfloat2>((((lo >> 10u) & 0x1Fu) | (((h20 >> 10u) & 0x1Fu) << 16u)) | 0x43004300u) - bfloat2(128.0bf);
    const bfloat2 q37 = as_type<bfloat2>((((lo >> 15u) & 0x1Fu) | (((h20 >> 15u) & 0x1Fu) << 16u)) | 0x43004300u) - bfloat2(128.0bf);
    dst[h * 2 + 0] = bfloat4(fma(float4(q04.x, q15.x, q26.x, q37.x), sf, bf));
    dst[h * 2 + 1] = bfloat4(fma(float4(q04.y, q15.y, q26.y, q37.y), sf, bf));
  }
#endif
}

template <uint BM>
inline void oxil_a9_fine_impl(
    const device ushort* x_raw, const device uint8_t* w, const device ushort* scales,
    const device ushort* biases, device ushort* y, constant QgemmParams& p,
    threadgroup bfloat* x_s, threadgroup bfloat* w_s, uint2 tgp, uint sg, uint lane) {
  constexpr uint BK = 32u, STRIDE = 40u, T8 = BM >> 3u, T0 = (T8 + 1u) >> 1u, T1 = T8 - T0;
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));
  const uint m_tg = tgp.x * BM, n_tg = tgp.y * 64u;
  if (m_tg >= p.M || n_tg >= p.N) return;

  const uint sg_m = sg >> 1u, sg_n = sg & 1u;
  const uint my_t8 = (sg_m == 0u) ? T0 : T1, m_sg_off = (sg_m == 0u) ? 0u : (T0 * 8u);
  const uint m_sg = m_tg + m_sg_off, n_sg = n_tg + sg_n * 32u, tid = sg * 32u + lane;
  const uint xr0 = tid >> 3u, xc4 = (tid & 7u) * 4u, wr = tid >> 1u, wc16 = tid & 1u;
  const uint out_r = n_tg + wr;
  const bool w_ok = (out_r < p.N);
  const size_t src_r = w_ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const size_t w_rb = size_t(p.K) * size_t(OXIL_BITS) / 8u, ng = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + src_r * w_rb + size_t(wc16) * size_t(OXIL_BITS * 2u);
  const device ushort* sp = scales + src_r * ng; const device ushort* bp = biases + src_r * ng;
  threadgroup bfloat4* wd = reinterpret_cast<threadgroup bfloat4*>(w_s + wr * STRIDE + wc16 * 16u);
  const bool x_f16 = ((p.flags & 1u) != 0u), w_f16 = ((p.flags & 2u) != 0u), y_f16 = ((p.flags & 4u) != 0u);

  simdgroup_float8x8 acc[T0][4];
#pragma unroll
  for (uint i = 0u; i < T0; ++i)
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
#pragma unroll
    for (uint r = xr0; r < BM; r += 16u) {
      bfloat4 xv = bfloat4(0.0bf);
      if (m_tg + r < p.M) {
        const ushort4 raw = reinterpret_cast<const device ushort4*>(
            x_raw + size_t(m_tg + r) * size_t(p.K) + size_t(k_base + xc4))[0];
        xv = x_f16 ? bfloat4(as_type<half4>(raw)) : as_type<bfloat4>(raw);
      }
      reinterpret_cast<threadgroup bfloat4*>(x_s + r * STRIDE + xc4)[0] = xv;
    }
    if (w_ok) {
      const uint g = (k_base + wc16 * 16u) >> G_SHIFT;
      oxil_a9_fine_deq16(wp, oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), wd);
      wp += size_t(OXIL_BITS) * 4u;
    } else {
      wd[0] = bfloat4(0.0bf); wd[1] = bfloat4(0.0bf); wd[2] = bfloat4(0.0bf); wd[3] = bfloat4(0.0bf);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup bfloat* xs_sg = x_s + m_sg_off * STRIDE;
    const threadgroup bfloat* ws_sg = w_s + (sg_n * 32u) * STRIDE;
#pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      simdgroup_bfloat8x8 wm[4];
#pragma unroll
      for (uint j = 0u; j < 4u; ++j)
        simdgroup_load(wm[j], ws_sg + (j * 8u) * STRIDE + c * 8u, STRIDE, ulong2(0, 0), true);
#pragma unroll
      for (uint i = 0u; i < T0; ++i) {
        if (i < my_t8) {
          simdgroup_bfloat8x8 xm;
          simdgroup_load(xm, xs_sg + (i * 8u) * STRIDE + c * 8u, STRIDE);
#pragma unroll
          for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[i][j], xm, wm[j], acc[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(w_s) + sg * 256u;
  const size_t ys = size_t((p.y_stride != 0u) ? p.y_stride : p.N), y_co = size_t(p.y_col_off);
#pragma unroll
  for (uint im = 0u; im < T0; ++im) {
    const uint m_rb = m_sg + im * 8u;
    const bool sg_ok = (im < my_t8) && (m_rb < p.M);
    if (sg_ok) {
      simdgroup_store(acc[im][0], out_s + 0u,   8u); simdgroup_store(acc[im][1], out_s + 64u,  8u);
      simdgroup_store(acc[im][2], out_s + 128u, 8u); simdgroup_store(acc[im][3], out_s + 192u, 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_ok) {
      const uint m_cnt = min(8u, p.M - m_rb);
      for (uint e = lane; e < 64u; e += 32u) {
        const uint r = e >> 3u, c = e & 7u;
        if (r < m_cnt) {
          const size_t ro = size_t(m_rb + r) * ys + y_co;
          if (n_sg + 0u  + c < p.N) y[ro + size_t(n_sg + 0u  + c)] = oxil_st16(out_s[0u   + e], y_f16);
          if (n_sg + 8u  + c < p.N) y[ro + size_t(n_sg + 8u  + c)] = oxil_st16(out_s[64u  + e], y_f16);
          if (n_sg + 16u + c < p.N) y[ro + size_t(n_sg + 16u + c)] = oxil_st16(out_s[128u + e], y_f16);
          if (n_sg + 24u + c < p.N) y[ro + size_t(n_sg + 24u + c)] = oxil_st16(out_s[192u + e], y_f16);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define OXIL_A9_DEF_FINE(NAME, BMVAL) \
kernel void NAME( \
    const device ushort* x [[buffer(0)]], const device uint8_t* w [[buffer(1)]], \
    const device ushort* scales [[buffer(2)]], const device ushort* biases [[buffer(3)]], \
    device ushort* y [[buffer(4)]], constant QgemmParams& p [[buffer(5)]], \
    uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  alignas(16) threadgroup bfloat x_s[BMVAL * 40u]; \
  alignas(16) threadgroup bfloat w_s[64u * 40u]; \
  oxil_a9_fine_impl<BMVAL>(x, w, scales, biases, y, p, x_s, w_s, tgp, sg, lane); \
}

OXIL_A9_DEF_FINE(oxil_qgemm_a9_fine_m24, 24u)
OXIL_A9_DEF_FINE(oxil_qgemm_a9_fine_m40, 40u)
OXIL_A9_DEF_FINE(oxil_qgemm_a9_fine_m48, 48u)
OXIL_A9_DEF_FINE(oxil_qgemm_a9_fine_m56, 56u)
)";
  return src;
}

}  // namespace oxil::metal
