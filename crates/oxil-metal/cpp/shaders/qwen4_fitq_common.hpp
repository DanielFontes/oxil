#pragma once

#include "qwen4_hc_ple.hpp"

#include <string>

namespace oxil::metal {

// Clean-room Apache-2.0 Metal primitives for FITQ v1.0 trellis / plain8 / packedrow decoding
// and in-register Walsh-Hadamard rotations (for direct Metal 3/4 Qwen4 & DFlash2 execution).
inline std::string build_qwen4_fitq_common_header() {
  return R"(
constant uint32_t FITQ_SYAV_K[4] = {
  0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu
};
constant uint32_t FITQ_STEP_K0[4] = {
  0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
constant uint32_t FITQ_STEP_K1[4] = {
  0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

template <int CODE>
inline constexpr int fitq_tile_words() {
  if constexpr (CODE == 0) return 16;
  else if constexpr (CODE == 1) return 20;
  else if constexpr (CODE == 2) return 24;
  else if constexpr (CODE == 3) return 28;
  else if constexpr (CODE == 4) return 32;
  else if constexpr (CODE == 5) return 40;
  else if constexpr (CODE == 6) return 48;
  else return 12;
}

template <int CODE>
inline constexpr float fitq_centre_f32() {
  if constexpr (CODE <= 2 || CODE == 7) return 126.35546875f;
  else if constexpr (CODE == 3) return 21.0f;
  else if constexpr (CODE == 4) return 28.5f;
  else if constexpr (CODE == 5) return 114.5f;
  else return 112.5f;
}

inline int fitq_tile_words_dyn(int code) {
  constexpr int tbl[8] = {16, 20, 24, 28, 32, 40, 48, 12};
  return tbl[code];
}

struct FitqGroupWords {
  uint32_t c[7];
  uint32_t f[8];
};

template <int CODE>
inline void fitq_load_group_words(
    const device uint4* grp_u4, uint gw, uint tc, uint g, thread FitqGroupWords& w) {
  if constexpr (CODE == 7) {
    // t1p5 (W=12): qg 0..2 hold coarse[0..11]; NEVER read grp_u4[3*gw+tc]!
    if (g == 0u) {
      const uint4 c0 = grp_u4[0u * size_t(gw) + size_t(tc)];
      const device uint32_t* c2p =
          reinterpret_cast<const device uint32_t*>(grp_u4 + 2u * size_t(gw) + size_t(tc));
      w.c[0] = c2p[3]; w.c[1] = c0.x; w.c[2] = c0.y; w.c[3] = c0.z;
    } else if (g == 1u) {
      const uint4 c0 = grp_u4[0u * size_t(gw) + size_t(tc)];
      const uint4 c1 = grp_u4[1u * size_t(gw) + size_t(tc)];
      w.c[0] = c0.z; w.c[1] = c0.w; w.c[2] = c1.x; w.c[3] = c1.y;
    } else if (g == 2u) {
      const uint4 c1 = grp_u4[1u * size_t(gw) + size_t(tc)];
      const uint4 c2 = grp_u4[2u * size_t(gw) + size_t(tc)];
      w.c[0] = c1.y; w.c[1] = c1.z; w.c[2] = c1.w; w.c[3] = c2.x;
    } else {
      const uint4 c2 = grp_u4[2u * size_t(gw) + size_t(tc)];
      w.c[0] = c2.x; w.c[1] = c2.y; w.c[2] = c2.z; w.c[3] = c2.w;
    }
    return;
  }
  const uint4 lead = grp_u4[size_t(g) * size_t(gw) + size_t(tc)];
  if constexpr (CODE == 0) {
    const uint prev_g = (g + 3u) & 3u;
    const device uint32_t* prev_p =
        reinterpret_cast<const device uint32_t*>(grp_u4 + size_t(prev_g) * size_t(gw) + size_t(tc));
    w.c[0] = prev_p[3];
    w.c[1] = lead.x; w.c[2] = lead.y; w.c[3] = lead.z; w.c[4] = lead.w;
  } else if constexpr (CODE == 1) {
    const uint4 e4 = grp_u4[4u * size_t(gw) + size_t(tc)];
    const uint prev = (g == 0u) ? e4.w : ((g == 1u) ? e4.x : ((g == 2u) ? e4.y : e4.z));
    const uint cur5 = (g == 0u) ? e4.x : ((g == 1u) ? e4.y : ((g == 2u) ? e4.z : e4.w));
    w.c[0] = prev;
    w.c[1] = lead.x; w.c[2] = lead.y; w.c[3] = lead.z; w.c[4] = lead.w; w.c[5] = cur5;
  } else if constexpr (CODE == 2) {
    const uint4 e_cur = grp_u4[size_t(4u + (g >> 1u)) * size_t(gw) + size_t(tc)];
    const uint4 e_prv = grp_u4[size_t(4u + (((g + 3u) & 3u) >> 1u)) * size_t(gw) + size_t(tc)];
    w.c[0] = ((g & 1u) == 0u) ? e_prv.w : e_prv.y;
    w.c[1] = lead.x; w.c[2] = lead.y; w.c[3] = lead.z; w.c[4] = lead.w;
    w.c[5] = ((g & 1u) == 0u) ? e_cur.x : e_cur.z;
    w.c[6] = ((g & 1u) == 0u) ? e_cur.y : e_cur.w;
  } else if constexpr (CODE == 3) {
    w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
    if (g == 0u) {
      const uint4 c0 = grp_u4[4u * size_t(gw) + size_t(tc)];
      const device uint32_t* c2p =
          reinterpret_cast<const device uint32_t*>(grp_u4 + 6u * size_t(gw) + size_t(tc));
      w.c[0] = c2p[3]; w.c[1] = c0.x; w.c[2] = c0.y; w.c[3] = c0.z;
    } else if (g == 1u) {
      const uint4 c0 = grp_u4[4u * size_t(gw) + size_t(tc)];
      const uint4 c1 = grp_u4[5u * size_t(gw) + size_t(tc)];
      w.c[0] = c0.z; w.c[1] = c0.w; w.c[2] = c1.x; w.c[3] = c1.y;
    } else if (g == 2u) {
      const uint4 c1 = grp_u4[5u * size_t(gw) + size_t(tc)];
      const uint4 c2 = grp_u4[6u * size_t(gw) + size_t(tc)];
      w.c[0] = c1.y; w.c[1] = c1.z; w.c[2] = c1.w; w.c[3] = c2.x;
    } else {
      const uint4 c2 = grp_u4[6u * size_t(gw) + size_t(tc)];
      w.c[0] = c2.x; w.c[1] = c2.y; w.c[2] = c2.z; w.c[3] = c2.w;
    }
  } else if constexpr (CODE == 4) {
    w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
    const uint4 cg = grp_u4[size_t(4u + g) * size_t(gw) + size_t(tc)];
    const device uint32_t* pr_p = reinterpret_cast<const device uint32_t*>(
        grp_u4 + size_t(4u + ((g + 3u) & 3u)) * size_t(gw) + size_t(tc));
    w.c[0] = pr_p[3]; w.c[1] = cg.x; w.c[2] = cg.y; w.c[3] = cg.z; w.c[4] = cg.w;
  } else if constexpr (CODE == 5) {
    w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
    if (g == 0u) {
      const uint4 a = grp_u4[4u * size_t(gw) + size_t(tc)];
      const uint4 b = grp_u4[5u * size_t(gw) + size_t(tc)];
      const device uint32_t* p9 =
          reinterpret_cast<const device uint32_t*>(grp_u4 + 9u * size_t(gw) + size_t(tc));
      w.f[4] = a.x; w.f[5] = a.y;
      w.c[0] = p9[3]; w.c[1] = a.z; w.c[2] = a.w; w.c[3] = b.x; w.c[4] = b.y;
    } else if (g == 1u) {
      const uint4 a = grp_u4[5u * size_t(gw) + size_t(tc)];
      const uint4 b = grp_u4[6u * size_t(gw) + size_t(tc)];
      w.f[4] = a.z; w.f[5] = a.w;
      w.c[0] = a.y; w.c[1] = b.x; w.c[2] = b.y; w.c[3] = b.z; w.c[4] = b.w;
    } else if (g == 2u) {
      const uint4 a = grp_u4[7u * size_t(gw) + size_t(tc)];
      const uint4 b = grp_u4[8u * size_t(gw) + size_t(tc)];
      const device uint32_t* p6 =
          reinterpret_cast<const device uint32_t*>(grp_u4 + 6u * size_t(gw) + size_t(tc));
      w.f[4] = a.x; w.f[5] = a.y;
      w.c[0] = p6[3]; w.c[1] = a.z; w.c[2] = a.w; w.c[3] = b.x; w.c[4] = b.y;
    } else {
      const uint4 a = grp_u4[8u * size_t(gw) + size_t(tc)];
      const uint4 b = grp_u4[9u * size_t(gw) + size_t(tc)];
      w.f[4] = a.z; w.f[5] = a.w;
      w.c[0] = a.y; w.c[1] = b.x; w.c[2] = b.y; w.c[3] = b.z; w.c[4] = b.w;
    }
  } else {
    const uint4 fhi = grp_u4[size_t(4u + 2u * g) * size_t(gw) + size_t(tc)];
    const uint4 cg = grp_u4[size_t(5u + 2u * g) * size_t(gw) + size_t(tc)];
    const device uint32_t* pr_p = reinterpret_cast<const device uint32_t*>(
        grp_u4 + size_t(5u + 2u * ((g + 3u) & 3u)) * size_t(gw) + size_t(tc));
    w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
    w.f[4] = fhi.x; w.f[5] = fhi.y; w.f[6] = fhi.z; w.f[7] = fhi.w;
    w.c[0] = pr_p[3]; w.c[1] = cg.x; w.c[2] = cg.y; w.c[3] = cg.z; w.c[4] = cg.w;
  }
}

template <int CODE>
inline uint32_t fitq_step_d(thread const FitqGroupWords& w, uint s) {
  const uint p = s & 3u;
  if constexpr (CODE == 0) {
    const uint wi = (s + 1u) >> 2u;
    const uint sh = ((s + 1u) & 3u) * 8u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t r1 = win * FITQ_SYAV_K[p];
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4u)) + r1;
  } else if constexpr (CODE == 1) {
    const uint bit = 10u * (s + 1u);
    const uint wi = bit >> 5u;
    const uint sh = bit & 31u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t r1 = win * FITQ_SYAV_K[p];
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4u)) + r1;
  } else if constexpr (CODE == 2) {
    const uint bit = 12u * (s + 1u);
    const uint wi = bit >> 5u;
    const uint sh = bit & 31u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t r1 = win * FITQ_SYAV_K[p];
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4u)) + r1;
  } else if constexpr (CODE == 3) {
    const uint bit = 8u + 6u * (s + 1u);
    const uint wi = bit >> 5u;
    const uint sh = bit & 31u;
    const uint32_t win = (sh <= 8u)
        ? ((w.c[wi] >> (8u - sh)) & 0x00FFFFFFu)
        : (((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh))) >> 8u);
    const uint32_t a = win * FITQ_STEP_K0[p];
    const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
    const uint32_t fv = (w.f[s >> 2u] >> (2u * p)) & 0x03030303u;
    return cv + (fv << 2u);
  } else if constexpr (CODE == 4) {
    const uint wi = (s + 1u) >> 2u;
    const uint sh = ((s + 1u) & 3u) * 8u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t a = win * FITQ_STEP_K0[p];
    const uint32_t b = win * FITQ_STEP_K1[p];
    const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
    const uint32_t fv = (w.f[s >> 2u] >> (2u * p)) & 0x03030303u;
    return cv + (fv << 2u);
  } else if constexpr (CODE == 5) {
    const uint wi = (s + 1u) >> 2u;
    const uint sh = ((s + 1u) & 3u) * 8u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t a = win * FITQ_STEP_K0[p];
    const uint32_t b = win * FITQ_STEP_K1[p];
    const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
    const uint fb = (s < 8u) ? 0u : 3u;
    const uint32_t u0 = w.f[fb], u1 = w.f[fb + 1u], u2 = w.f[fb + 2u];
    const uint m = s & 7u;
    uint32_t fv;
    if (m == 0u) fv = u0 & 0x07070707u;
    else if (m == 1u) fv = (u0 >> 3u) & 0x07070707u;
    else if (m == 2u) fv = u1 & 0x07070707u;
    else if (m == 3u) fv = (u1 >> 3u) & 0x07070707u;
    else if (m == 4u) fv = u2 & 0x07070707u;
    else if (m == 5u) fv = (u2 >> 3u) & 0x07070707u;
    else if (m == 6u) fv = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
    else fv = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
    return (cv << 2u) + ((fv << 3u) - fv);
  } else if constexpr (CODE == 7) {
    const uint bit = 8u + 6u * (s + 1u);
    const uint wi = bit >> 5u;
    const uint sh = bit & 31u;
    const uint32_t win = (sh <= 8u)
        ? ((w.c[wi] >> (8u - sh)) & 0x00FFFFFFu)
        : (((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh))) >> 8u);
    const uint32_t r1 = win * FITQ_SYAV_K[p];
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4u)) + r1;
  } else {
    const uint wi = (s + 1u) >> 2u;
    const uint sh = ((s + 1u) & 3u) * 8u;
    const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
    const uint32_t a = win * FITQ_STEP_K0[p];
    const uint32_t b = win * FITQ_STEP_K1[p];
    const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
    const uint32_t fv = (w.f[s >> 1u] >> (4u * (s & 1u))) & 0x0F0F0F0Fu;
    return (cv << 2u) + fv + (fv << 1u);
  }
}

template <int ROT, bool NORMALIZE = true>
inline void fitq_fwht_simd_v4(
    thread float& v0, thread float& v1, thread float& v2, thread float& v3, uint lane) {
  if constexpr (ROT == 1) {
    return;
  } else {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
    constexpr ushort MAX_S = (ROT == 16) ? 2u : ((ROT == 32) ? 4u : ((ROT == 64) ? 8u : 16u));
    for (ushort s = 1u; s <= MAX_S; s <<= 1u) {
      const float p0 = simd_shuffle_xor(v0, s);
      const float p1 = simd_shuffle_xor(v1, s);
      const float p2 = simd_shuffle_xor(v2, s);
      const float p3 = simd_shuffle_xor(v3, s);
      const bool hi = (lane & uint(s)) != 0u;
      v0 = hi ? (p0 - v0) : (v0 + p0);
      v1 = hi ? (p1 - v1) : (v1 + p1);
      v2 = hi ? (p2 - v2) : (v2 + p2);
      v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    if constexpr (NORMALIZE) {
      constexpr float SC = (ROT == 16) ? 0.25f :
                           ((ROT == 32) ? 0.17677669529663688f :
                           ((ROT == 64) ? 0.125f : 0.08838834764831844f));
      v0 *= SC; v1 *= SC; v2 *= SC; v3 *= SC;
    }
  }
}

inline void fitq_fwht_simd_v4_dyn(
    int rot, thread float& v0, thread float& v1, thread float& v2, thread float& v3, uint lane) {
  if (rot == 1) return;
  if (rot == 16) { fitq_fwht_simd_v4<16, true>(v0, v1, v2, v3, lane); return; }
  if (rot == 32) { fitq_fwht_simd_v4<32, true>(v0, v1, v2, v3, lane); return; }
  if (rot == 64) { fitq_fwht_simd_v4<64, true>(v0, v1, v2, v3, lane); return; }
  fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
}

inline float fitq_fwht_simd_g(float v, uint g_size, uint lane) {
  for (ushort s = 1u; uint(s) < g_size; s <<= 1u) {
    const float p = simd_shuffle_xor(v, s);
    v = ((lane & uint(s)) != 0u) ? (p - v) : (v + p);
  }
  return v;
}

inline void fitq_apply_sign4(
    const device uint32_t* signs, size_t bit_base,
    thread float& v0, thread float& v1, thread float& v2, thread float& v3) {
  const uint32_t w = signs[bit_base >> 5u];
  const uint sh = uint(bit_base & 31u);
  const uint nib = (w >> sh) & 0xFu;
  if (nib & 1u) v0 = -v0;
  if (nib & 2u) v1 = -v1;
  if (nib & 4u) v2 = -v2;
  if (nib & 8u) v3 = -v3;
}

inline uint32_t fitq_ring_window(
    const device uint32_t* cw, uint w_c, uint b_bits, uint ks_c, uint l_bits, uint t) {
  const uint end = (t + 1u) * ks_c;
  if (b_bits == 32u * w_c) {
    const uint start = (end + b_bits - l_bits) % b_bits;
    const uint wi = start >> 5u;
    const uint sh = start & 31u;
    const uint next = (wi + 1u == w_c) ? 0u : (wi + 1u);
    const uint32_t raw = (sh == 0u) ? cw[wi] : ((cw[wi] << sh) | (cw[next] >> (32u - sh)));
    return (l_bits == 32u) ? raw : (raw >> (32u - l_bits));
  }
  uint32_t x = 0u;
  for (int j = int(l_bits) - 1; j >= 0; --j) {
    const uint pos = (end + b_bits - 1u - uint(j)) % b_bits;
    const uint bit = (cw[pos >> 5u] >> (31u - (pos & 31u))) & 1u;
    x = (x << 1u) | bit;
  }
  return x;
}

template <int CODE>
inline uint32_t fitq_ring_step_d(const device uint32_t* ring, uint n_vals, uint t) {
  const uint n_steps = n_vals >> 2u;
  const uint p = t & 3u;
  constexpr uint KS_C = (CODE == 1) ? 10u : ((CODE == 2) ? 12u : ((CODE == 3 || CODE == 7) ? 6u : 8u));
  constexpr uint L_BITS = (CODE == 3 || CODE == 7) ? 24u : 32u;
  const uint b_c = n_steps * KS_C;
  const uint w_c = (b_c + 31u) >> 5u;
  const uint32_t win = fitq_ring_window(ring, w_c, b_c, KS_C, L_BITS, t);
  if constexpr (CODE <= 2 || CODE == 7) {
    const uint32_t r1 = win * FITQ_SYAV_K[p];
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4u)) + r1;
  } else {
    const device uint32_t* fw = ring + w_c;
    const uint32_t a = win * FITQ_STEP_K0[p];
    uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
    if constexpr (CODE != 3) cv += (win * FITQ_STEP_K1[p]) & 0x0F0F0F0Fu;
    if constexpr (CODE == 3 || CODE == 4) {
      const uint32_t fv = (fw[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
      return cv + (fv << 2u);
    } else if constexpr (CODE == 5) {
      const uint g = t >> 3u;
      const uint32_t u0 = fw[3u * g], u1 = fw[3u * g + 1u], u2 = fw[3u * g + 2u];
      const uint m = t & 7u;
      uint32_t fv;
      if (m == 0u) fv = u0 & 0x07070707u;
      else if (m == 1u) fv = (u0 >> 3u) & 0x07070707u;
      else if (m == 2u) fv = u1 & 0x07070707u;
      else if (m == 3u) fv = (u1 >> 3u) & 0x07070707u;
      else if (m == 4u) fv = u2 & 0x07070707u;
      else if (m == 5u) fv = (u2 >> 3u) & 0x07070707u;
      else if (m == 6u) fv = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
      else fv = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
      return (cv << 2u) + ((fv << 3u) - fv);
    } else {
      const uint32_t fv = (fw[t >> 1u] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
      return (cv << 2u) + fv + (fv << 1u);
    }
  }
}
)";
}

}  // namespace oxil::metal
