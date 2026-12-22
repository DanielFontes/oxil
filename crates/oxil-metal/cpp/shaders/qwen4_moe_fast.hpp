#pragma once

#include <string>

namespace oxil::metal {

// Fast zero-SRAM MoE small-bucket (`cnt <= 2`) & L=1 down+combine helpers supporting ALL bit-widths
// (`BITS == 0` dense BF16/F16 + `{2, 3, 4, 6, 8}`-bit affine) with coalesced 32-element loads.
inline std::string build_qwen4_moe_fast_source() {
  return R"(
template <int BITS, int GS>
inline void q4_moe_gu_small_fast(
    const device uint8_t* w_base, const device ushort* s_base, const device ushort* b_base,
    const device OxilActT* x0, const device OxilActT* x1,
    size_t rg, size_t ru, uint r, uint H, uint count, bool wf16,
    uint q_lane, uint start, uint NI, device OxilActT* act_out) {
  const size_t rb = (BITS == 0) ? (size_t(H) * 2u) : (size_t(H) * size_t(BITS) / 8u);
  const size_t ng = size_t(H / uint(GS));
  constexpr size_t B32 = (BITS == 0) ? 64u : (size_t(BITS) * 4u);
  constexpr size_t B256 = (BITS == 0) ? 512u : (size_t(BITS) * 32u);
  const device uint8_t* wpg = w_base + rg * rb + size_t(q_lane) * B32;
  const device uint8_t* wpu = w_base + ru * rb + size_t(q_lane) * B32;
  const device ushort* spg = s_base + rg * ng, *bpg = b_base + rg * ng;
  const device ushort* spu = s_base + ru * ng, *bpu = b_base + ru * ng;
  float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
  if (count == 1u) {
    for (uint k_base = 0u; k_base < H; k_base += 256u) {
      const uint k0 = k_base + q_lane * 32u;
      if constexpr (BITS == 0) {
        q4_dot32_2x1<0>(wpg, wpu, x0 + k0, 0.0f, 0.0f, 0.0f, 0.0f, g0, u0, wf16);
      } else {
        const uint g = k0 / uint(GS);
        q4_dot32_2x1<BITS>(wpg, wpu, x0 + k0,
            w16_ld(spg[g], wf16), w16_ld(bpg[g], wf16),
            w16_ld(spu[g], wf16), w16_ld(bpu[g], wf16), g0, u0);
      }
      wpg += B256; wpu += B256;
    }
  } else {
    for (uint k_base = 0u; k_base < H; k_base += 256u) {
      const uint k0 = k_base + q_lane * 32u;
      if constexpr (BITS == 0) {
        q4_dot32_2x2<0>(wpg, wpu, x0 + k0, x1 + k0, 0.0f, 0.0f, 0.0f, 0.0f, g0, u0, g1, u1, wf16);
      } else {
        const uint g = k0 / uint(GS);
        q4_dot32_2x2<BITS>(wpg, wpu, x0 + k0, x1 + k0,
            w16_ld(spg[g], wf16), w16_ld(bpg[g], wf16),
            w16_ld(spu[g], wf16), w16_ld(bpu[g], wf16), g0, u0, g1, u1);
      }
      wpg += B256; wpu += B256;
    }
  }
  g0 += simd_shuffle_down(g0, 4); g0 += simd_shuffle_down(g0, 2); g0 += simd_shuffle_down(g0, 1);
  u0 += simd_shuffle_down(u0, 4); u0 += simd_shuffle_down(u0, 2); u0 += simd_shuffle_down(u0, 1);
  if (q_lane == 0u) act_out[size_t(start) * size_t(NI) + size_t(r)] = q4_moe_swiglu_val(g0, u0);
  if (count == 2u) {
    g1 += simd_shuffle_down(g1, 4); g1 += simd_shuffle_down(g1, 2); g1 += simd_shuffle_down(g1, 1);
    u1 += simd_shuffle_down(u1, 4); u1 += simd_shuffle_down(u1, 2); u1 += simd_shuffle_down(u1, 1);
    if (q_lane == 0u) act_out[size_t(start + 1u) * size_t(NI) + size_t(r)] = q4_moe_swiglu_val(g1, u1);
  }
}

template <int BITS, int GS>
inline void q4_moe_down_comb_l1_fast(
    const device uint8_t* w_base, const device ushort* s_base, const device ushort* b_base,
    const device OxilActT* a0, size_t e_row, uint r0, uint base_off, uint H, uint NI,
    bool wf16, uint h_lane, thread bool* ok, thread float* acc) {
  const size_t rb = (BITS == 0) ? (size_t(NI) * 2u) : (size_t(NI) * size_t(BITS) / 8u);
  const size_t ng = size_t(NI / uint(GS));
  constexpr size_t B32 = (BITS == 0) ? 64u : (size_t(BITS) * 4u);
  constexpr size_t B512 = (BITS == 0) ? 1024u : (size_t(BITS) * 64u);
  const size_t rw0 = e_row + size_t(ok[0] ? (r0 + base_off) : r0);
  const size_t rw1 = e_row + size_t(ok[1] ? (r0 + base_off + 1u) : r0);
  const size_t rw2 = e_row + size_t(ok[2] ? (r0 + base_off + 2u) : r0);
  const size_t rw3 = e_row + size_t(ok[3] ? (r0 + base_off + 3u) : r0);
  const device uint8_t* wp0 = w_base + rw0 * rb + size_t(h_lane) * B32;
  const device uint8_t* wp1 = w_base + rw1 * rb + size_t(h_lane) * B32;
  const device uint8_t* wp2 = w_base + rw2 * rb + size_t(h_lane) * B32;
  const device uint8_t* wp3 = w_base + rw3 * rb + size_t(h_lane) * B32;
  for (uint k_base = 0u; k_base < NI; k_base += 512u) {
    const uint k0 = k_base + h_lane * 32u;
    if constexpr (BITS == 0) {
      q4_dot32_2x1<0>(wp0, wp1, a0 + k0, 0.0f, 0.0f, 0.0f, 0.0f, acc[0], acc[1], wf16);
      q4_dot32_2x1<0>(wp2, wp3, a0 + k0, 0.0f, 0.0f, 0.0f, 0.0f, acc[2], acc[3], wf16);
    } else {
      const uint g = k0 / uint(GS);
      q4_dot32_2x1<BITS>(wp0, wp1, a0 + k0,
          w16_ld(s_base[rw0 * ng + g], wf16), w16_ld(b_base[rw0 * ng + g], wf16),
          w16_ld(s_base[rw1 * ng + g], wf16), w16_ld(b_base[rw1 * ng + g], wf16), acc[0], acc[1]);
      q4_dot32_2x1<BITS>(wp2, wp3, a0 + k0,
          w16_ld(s_base[rw2 * ng + g], wf16), w16_ld(b_base[rw2 * ng + g], wf16),
          w16_ld(s_base[rw3 * ng + g], wf16), w16_ld(b_base[rw3 * ng + g], wf16), acc[2], acc[3]);
    }
    wp0 += B512; wp1 += B512; wp2 += B512; wp3 += B512;
  }
}

template <int BITS, int GS>
inline void q4_moe_down_ni512_fast(
    const device uint8_t* w_base, const device ushort* s_base, const device ushort* b_base,
    const device OxilActT* a0, const device OxilActT* a1, size_t e_row, uint h_base,
    uint H, uint count, bool wf16, uint lane, uint start, device OxilActT* out_slots) {
  constexpr size_t RB = (BITS == 0) ? (size_t(512u) * 2u) : (size_t(512u) * size_t(BITS) / 8u);
  constexpr size_t B16 = (BITS == 0) ? 32u : (size_t(BITS) * 2u);
  const size_t ng = size_t(512u / uint(GS));
  const uint g = (lane * 16u) / uint(GS);
  const size_t row0 = e_row + size_t(h_base);
  const device uint8_t* wp = w_base + row0 * RB + size_t(lane) * B16;
  const device ushort* sp = s_base + row0 * ng + size_t(g);
  const device ushort* bp = b_base + row0 * ng + size_t(g);
  const float4 u0 = q4_act_ld4(a0 + lane * 16u), u1 = q4_act_ld4(a0 + lane * 16u + 4u);
  const float4 u2 = q4_act_ld4(a0 + lane * 16u + 8u), u3 = q4_act_ld4(a0 + lane * 16u + 12u);
  const float4 us = (u0 + u1) + (u2 + u3);
  const float sx0 = (us.x + us.y) + (us.z + us.w);
  const float4 p0 = q4_prescale_v4<BITS>(u0), p1 = q4_prescale_v4<BITS>(u1);
  const float4 p2 = q4_prescale_v4<BITS>(u2), p3 = q4_prescale_v4<BITS>(u3);
  if (count == 1u) {
    device OxilActT* dst0 = out_slots + size_t(start) * size_t(H) + size_t(h_base);
    for (uint r = 0u; r < 16u; ++r) {
      if (h_base + r >= H) break;
      float d;
      if constexpr (BITS == 0) {
        d = simd_sum(q4_reg16_dot<0>(wp + size_t(r) * RB, p0, p1, p2, p3, wf16));
      } else {
        const float sc = w16_ld(sp[size_t(r) * ng], wf16), bi = w16_ld(bp[size_t(r) * ng], wf16);
        d = simd_sum(fma(sc, q4_reg16_dot<BITS>(wp + size_t(r) * RB, p0, p1, p2, p3), bi * sx0));
      }
      if (lane == 0u) dst0[r] = act_st(d);
    }
  } else {
#if OXIL_Q4_BF16_MMA
    const float4 v0 = q4_act_ld4(a1 + lane * 16u), v1 = q4_act_ld4(a1 + lane * 16u + 4u);
    const float4 v2 = q4_act_ld4(a1 + lane * 16u + 8u), v3 = q4_act_ld4(a1 + lane * 16u + 12u);
    const float4 vs = (v0 + v1) + (v2 + v3);
    const float sx1 = (vs.x + vs.y) + (vs.z + vs.w);
    const float4 q0 = q4_prescale_v4<BITS>(v0), q1 = q4_prescale_v4<BITS>(v1);
    const float4 q2 = q4_prescale_v4<BITS>(v2), q3 = q4_prescale_v4<BITS>(v3);
    device OxilActT* dst0 = out_slots + size_t(start) * size_t(H) + size_t(h_base);
    device OxilActT* dst1 = out_slots + size_t(start + 1u) * size_t(H) + size_t(h_base);
    for (uint r = 0u; r < 16u; ++r) {
      if (h_base + r >= H) break;
      const device uint8_t* wpr = wp + size_t(r) * RB;
      float d0, d1, r0, r1;
      q4_reg16_dot_m2<BITS>(wpr, p0, p1, p2, p3, q0, q1, q2, q3, r0, r1, wf16);
      if constexpr (BITS == 0) {
        d0 = simd_sum(r0);
        d1 = simd_sum(r1);
      } else {
        const float sc = w16_ld(sp[size_t(r) * ng], wf16), bi = w16_ld(bp[size_t(r) * ng], wf16);
        d0 = simd_sum(fma(sc, r0, bi * sx0));
        d1 = simd_sum(fma(sc, r1, bi * sx1));
      }
      if (lane == 0u) { dst0[r] = act_st(d0); dst1[r] = act_st(d1); }
    }
#else
    // Apple7/8 (M1/M2) static register file: keep `a1` packed in 4x `ushort4` (8 regs vs 16 floats)
    // so BOTH tokens share ONE single weight read per row (`-330 MB` DRAM/step!) with ZERO spill!
    const ushort4 a1_0 = ((const device ushort4*)(a1 + lane * 16u))[0];
    const ushort4 a1_1 = ((const device ushort4*)(a1 + lane * 16u + 4u))[0];
    const ushort4 a1_2 = ((const device ushort4*)(a1 + lane * 16u + 8u))[0];
    const ushort4 a1_3 = ((const device ushort4*)(a1 + lane * 16u + 12u))[0];
#if OXIL_ACT_F16
    const float4 vs1 = (float4(as_type<half4>(a1_0)) + float4(as_type<half4>(a1_1)))
                     + (float4(as_type<half4>(a1_2)) + float4(as_type<half4>(a1_3)));
#else
    const float4 vs1 = (as_type<float4>(uint4(a1_0) << 16u) + as_type<float4>(uint4(a1_1) << 16u))
                     + (as_type<float4>(uint4(a1_2) << 16u) + as_type<float4>(uint4(a1_3) << 16u));
#endif
    const float sx1 = (vs1.x + vs1.y) + (vs1.z + vs1.w);
    device OxilActT* dst0 = out_slots + size_t(start) * size_t(H) + size_t(h_base);
    device OxilActT* dst1 = out_slots + size_t(start + 1u) * size_t(H) + size_t(h_base);
    for (uint r = 0u; r < 16u; ++r) {
      if (h_base + r >= H) break;
      const device uint8_t* wpr = wp + size_t(r) * RB;
      float r0 = 0.0f, r1 = 0.0f;
#if OXIL_ACT_F16
#define Q4_A1_F4(U) float4(as_type<half4>(U))
#else
#define Q4_A1_F4(U) as_type<float4>(uint4(U) << 16u)
#endif
      if constexpr (BITS == 4) {
        const uint2 wv = ((const device uint2*)wpr)[0];
        float4 w0, w1;
        q4_nibble_unpack8_fp16(wv.x, w0, w1);
        r0 = dot(w0, p0) + dot(w1, p1);
        r1 = dot(w0, Q4_A1_F4(a1_0)) + dot(w1, Q4_A1_F4(a1_1));
        q4_nibble_unpack8_fp16(wv.y, w0, w1);
        r0 += dot(w0, p2) + dot(w1, p3);
        r1 += dot(w0, Q4_A1_F4(a1_2)) + dot(w1, Q4_A1_F4(a1_3));
      } else if constexpr (BITS == 8) {
        const uint4 wv = ((const device uint4*)wpr)[0];
        const float4 w0 = float4(as_type<uchar4>(wv.x)), w1 = float4(as_type<uchar4>(wv.y));
        r0 = dot(w0, p0) + dot(w1, p1);
        r1 = dot(w0, Q4_A1_F4(a1_0)) + dot(w1, Q4_A1_F4(a1_1));
        const float4 w2 = float4(as_type<uchar4>(wv.z)), w3 = float4(as_type<uchar4>(wv.w));
        r0 += dot(w2, p2) + dot(w3, p3);
        r1 += dot(w2, Q4_A1_F4(a1_2)) + dot(w3, Q4_A1_F4(a1_3));
      } else {
        q4_reg16_dot_m2<BITS>(
            wpr, p0, p1, p2, p3,
            q4_prescale_v4<BITS>(Q4_A1_F4(a1_0)), q4_prescale_v4<BITS>(Q4_A1_F4(a1_1)),
            q4_prescale_v4<BITS>(Q4_A1_F4(a1_2)), q4_prescale_v4<BITS>(Q4_A1_F4(a1_3)),
            r0, r1, wf16);
      }
#undef Q4_A1_F4
      float d0, d1;
      if constexpr (BITS == 0) {
        d0 = simd_sum(r0);
        d1 = simd_sum(r1);
      } else {
        const float sc = w16_ld(sp[size_t(r) * ng], wf16), bi = w16_ld(bp[size_t(r) * ng], wf16);
        d0 = simd_sum(fma(sc, r0, bi * sx0));
        d1 = simd_sum(fma(sc, r1, bi * sx1));
      }
      if (lane == 0u) { dst0[r] = act_st(d0); dst1[r] = act_st(d1); }
    }
#endif
  }
}

template <int BITS, int GS>
inline void q4_moe_down_gen_fast(
    const device uint8_t* w_base, const device ushort* s_base, const device ushort* b_base,
    const device OxilActT* a0, const device OxilActT* a1, size_t ra, size_t rb_row,
    uint ra_idx, bool okb, uint H, uint NI, uint count, bool wf16,
    uint h_lane, uint start, device OxilActT* out_slots) {
  const size_t rb = (BITS == 0) ? (size_t(NI) * 2u) : (size_t(NI) * size_t(BITS) / 8u);
  const size_t ng = size_t(NI / uint(GS));
  constexpr size_t B32 = (BITS == 0) ? 64u : (size_t(BITS) * 4u);
  constexpr size_t B512 = (BITS == 0) ? 1024u : (size_t(BITS) * 64u);
  const device uint8_t* wpa = w_base + ra * rb + size_t(h_lane) * B32;
  const device uint8_t* wpb = w_base + rb_row * rb + size_t(h_lane) * B32;
  const device ushort* spa = s_base + ra * ng, *bpa = b_base + ra * ng;
  const device ushort* spb = s_base + rb_row * ng, *bpb = b_base + rb_row * ng;
  float y00 = 0.0f, y10 = 0.0f, y01 = 0.0f, y11 = 0.0f;
  if (count == 1u) {
    for (uint k_base = 0u; k_base < NI; k_base += 512u) {
      const uint k0 = k_base + h_lane * 32u;
      if constexpr (BITS == 0) {
        q4_dot32_2x1<0>(wpa, wpb, a0 + k0, 0.0f, 0.0f, 0.0f, 0.0f, y00, y10, wf16);
      } else {
        const uint g = k0 / uint(GS);
        q4_dot32_2x1<BITS>(wpa, wpb, a0 + k0,
            w16_ld(spa[g], wf16), w16_ld(bpa[g], wf16),
            w16_ld(spb[g], wf16), w16_ld(bpb[g], wf16), y00, y10);
      }
      wpa += B512; wpb += B512;
    }
  } else {
    for (uint k_base = 0u; k_base < NI; k_base += 512u) {
      const uint k0 = k_base + h_lane * 32u;
      if constexpr (BITS == 0) {
        q4_dot32_2x2<0>(wpa, wpb, a0 + k0, a1 + k0, 0.0f, 0.0f, 0.0f, 0.0f, y00, y10, y01, y11, wf16);
      } else {
        const uint g = k0 / uint(GS);
        q4_dot32_2x2<BITS>(wpa, wpb, a0 + k0, a1 + k0,
            w16_ld(spa[g], wf16), w16_ld(bpa[g], wf16),
            w16_ld(spb[g], wf16), w16_ld(bpb[g], wf16), y00, y10, y01, y11);
      }
      wpa += B512; wpb += B512;
    }
  }
  y00 += simd_shuffle_down(y00, 8); y00 += simd_shuffle_down(y00, 4); y00 += simd_shuffle_down(y00, 2); y00 += simd_shuffle_down(y00, 1);
  y10 += simd_shuffle_down(y10, 8); y10 += simd_shuffle_down(y10, 4); y10 += simd_shuffle_down(y10, 2); y10 += simd_shuffle_down(y10, 1);
  if (h_lane == 0u) {
    out_slots[size_t(start) * size_t(H) + size_t(ra_idx)] = act_st(y00);
    if (okb) out_slots[size_t(start) * size_t(H) + size_t(ra_idx + 1u)] = act_st(y10);
  }
  if (count == 2u) {
    y01 += simd_shuffle_down(y01, 8); y01 += simd_shuffle_down(y01, 4); y01 += simd_shuffle_down(y01, 2); y01 += simd_shuffle_down(y01, 1);
    y11 += simd_shuffle_down(y11, 8); y11 += simd_shuffle_down(y11, 4); y11 += simd_shuffle_down(y11, 2); y11 += simd_shuffle_down(y11, 1);
    if (h_lane == 0u) {
      out_slots[size_t(start + 1u) * size_t(H) + size_t(ra_idx)] = act_st(y01);
      if (okb) out_slots[size_t(start + 1u) * size_t(H) + size_t(ra_idx + 1u)] = act_st(y11);
    }
  }
}
)";
}

}  // namespace oxil::metal
