#pragma once

#include "../mistral5_common.hpp"
#include "ggml_tables_iq2.hpp"
#include "ggml_tables_iq3_iq1.hpp"

#include <string>

namespace oxil::metal {

// Shared model-agnostic Metal 3.1/3.2/4.0 GGML block dequantization library covering ALL 13
// quantized GGML formats + F32/F16/BF16 with 100% SIMD lane occupancy (32 lanes x 8 elems =
// 256-elem super-block) and cooperative 8 KB threadgroup SRAM codebook caching.
inline std::string build_ggml_dequant_source() {
  std::string src = build_mistral5_preamble();
  src += build_ggml_tables_iq2_source();
  src += build_ggml_tables_iq3_iq1_source();
  src += R"(
constant uint kGgmlTypeF32    = 0u;
constant uint kGgmlTypeF16    = 1u;
constant uint kGgmlTypeQ8_0   = 8u;
constant uint kGgmlTypeQ4_K   = 12u;
constant uint kGgmlTypeQ6_K   = 14u;
constant uint kGgmlTypeIQ2XXS = 16u;
constant uint kGgmlTypeIQ2XS  = 17u;
constant uint kGgmlTypeIQ3XXS = 18u;
constant uint kGgmlTypeIQ1S   = 19u;
constant uint kGgmlTypeIQ4NL  = 20u;
constant uint kGgmlTypeIQ3S   = 21u;
constant uint kGgmlTypeIQ2S   = 22u;
constant uint kGgmlTypeIQ4XS  = 23u;
constant uint kGgmlTypeIQ1M   = 29u;
constant uint kGgmlTypeBF16   = 30u;
constant uint kGgmlTypeMXFP4  = 39u;

inline ushort ggml_ld_u16(const device uint8_t* p) {
  return ushort(p[0]) | (ushort(p[1]) << 8u);
}

inline uint ggml_ld_u32(const device uint8_t* p) {
  return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline float ggml_ld_f16(const device uint8_t* p) {
  return float(as_type<half>(ggml_ld_u16(p)));
}

inline float ggml_e8m0_half(uint8_t e) {
  if (e < 2u) {
    return as_type<float>(0x00200000u << uint(e));
  }
  return as_type<float>(uint(e - 1u) << 23u);
}

inline ulong ggml_row_bytes(uint ggml_type, uint K) {
  switch (ggml_type) {
    case kGgmlTypeF32:    return ulong(K) * 4ULL;
    case kGgmlTypeF16:
    case kGgmlTypeBF16:   return ulong(K) * 2ULL;
    case kGgmlTypeQ8_0:   return ulong(K >> 5u) * 34ULL;
    case kGgmlTypeQ4_K:   return ulong(K >> 8u) * 144ULL;
    case kGgmlTypeQ6_K:   return ulong(K >> 8u) * 210ULL;
    case kGgmlTypeIQ2XXS: return ulong(K >> 8u) * 66ULL;
    case kGgmlTypeIQ2XS:  return ulong(K >> 8u) * 74ULL;
    case kGgmlTypeIQ3XXS: return ulong(K >> 8u) * 98ULL;
    case kGgmlTypeIQ1S:   return ulong(K >> 8u) * 50ULL;
    case kGgmlTypeIQ4NL:  return ulong(K >> 5u) * 18ULL;
    case kGgmlTypeIQ3S:   return ulong(K >> 8u) * 110ULL;
    case kGgmlTypeIQ2S:   return ulong(K >> 8u) * 82ULL;
    case kGgmlTypeIQ4XS:  return ulong(K >> 8u) * 136ULL;
    case kGgmlTypeIQ1M:   return ulong(K >> 8u) * 56ULL;
    case kGgmlTypeMXFP4:  return ulong(K >> 5u) * 17ULL;
    default:              return 0ULL;
  }
}

// Cooperatively caches the active IQ2/IQ3/IQ1 codebook into fast 8 KB threadgroup SRAM ONCE per TG.
inline void ggml_load_tg_lut(uint ggml_type, uint tid, uint tg_size, threadgroup uint* tg_lut) {
  if (ggml_type == kGgmlTypeIQ2XXS) {
    for (uint i = tid; i < 512u; i += tg_size) tg_lut[i] = kGgmlIq2xxsGrid[i];
  } else if (ggml_type == kGgmlTypeIQ2XS) {
    for (uint i = tid; i < 1024u; i += tg_size) tg_lut[i] = kGgmlIq2xsGrid[i];
  } else if (ggml_type == kGgmlTypeIQ2S) {
    for (uint i = tid; i < 2048u; i += tg_size) tg_lut[i] = kGgmlIq2sGrid[i];
  } else if (ggml_type == kGgmlTypeIQ3XXS) {
    for (uint i = tid; i < 256u; i += tg_size) tg_lut[i] = kGgmlIq3xxsGrid[i];
  } else if (ggml_type == kGgmlTypeIQ3S) {
    for (uint i = tid; i < 512u; i += tg_size) tg_lut[i] = kGgmlIq3sGrid[i];
  } else if (ggml_type == kGgmlTypeIQ1S || ggml_type == kGgmlTypeIQ1M) {
    for (uint i = tid; i < 1024u; i += tg_size) tg_lut[i] = kGgmlIq1sPacked[i];
  } else {
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void ggml_get_scale_min_k4(uint j, const device uint8_t* q, thread uint& sc, thread uint& m) {
  if (j < 4u) {
    sc = uint(q[j]) & 63u;
    m  = uint(q[j + 4u]) & 63u;
  } else {
    sc = (uint(q[j + 4u]) & 0x0Fu) | ((uint(q[j - 4u]) >> 6u) << 4u);
    m  = (uint(q[j + 4u]) >> 4u)   | ((uint(q[j])      >> 6u) << 4u);
  }
}

inline float4 ggml_unpack_grid4_signed(uint g, uint s_nibble, float scale) {
  float4 v = float4(float(g & 0xFFu), float((g >> 8u) & 0xFFu),
                    float((g >> 16u) & 0xFFu), float((g >> 24u) & 0xFFu));
  float4 sgn = float4((s_nibble & 1u) ? -scale : scale,
                      (s_nibble & 2u) ? -scale : scale,
                      (s_nibble & 4u) ? -scale : scale,
                      (s_nibble & 8u) ? -scale : scale);
  return v * sgn;
}

inline void ggml_unpack_iq1_8(uint packed16, float dl, float delta,
                              thread float4& w_lo, thread float4& w_hi) {
  w_lo = float4(
      dl * (float(int((packed16 >> 0u) & 3u) - 1) + delta),
      dl * (float(int((packed16 >> 2u) & 3u) - 1) + delta),
      dl * (float(int((packed16 >> 4u) & 3u) - 1) + delta),
      dl * (float(int((packed16 >> 6u) & 3u) - 1) + delta));
  w_hi = float4(
      dl * (float(int((packed16 >> 8u)  & 3u) - 1) + delta),
      dl * (float(int((packed16 >> 10u) & 3u) - 1) + delta),
      dl * (float(int((packed16 >> 12u) & 3u) - 1) + delta),
      dl * (float(int((packed16 >> 14u) & 3u) - 1) + delta));
}

// Decodes 8 contiguous elements at column offset `b32 * 32 + l * 8` (`l in 0..3`) of `row_ptr`
// into `(w_lo, w_hi)` with bit-exact parity against upstream `libggml-base`.
inline void ggml_decode_8(
    uint ggml_type,
    const device uint8_t* row_ptr,
    uint b32,
    uint l,
    const threadgroup uint* tg_lut,
    thread float4& w_lo,
    thread float4& w_hi) {
  const uint sb   = b32 >> 3u;
  const uint ib32 = b32 & 7u;

  switch (ggml_type) {
    case kGgmlTypeF32: {
      const device uint8_t* p = row_ptr + ulong(b32 * 32u + l * 8u) * 4ULL;
      w_lo = float4(as_type<float>(ggml_ld_u32(p + 0u)),  as_type<float>(ggml_ld_u32(p + 4u)),
                    as_type<float>(ggml_ld_u32(p + 8u)),  as_type<float>(ggml_ld_u32(p + 12u)));
      w_hi = float4(as_type<float>(ggml_ld_u32(p + 16u)), as_type<float>(ggml_ld_u32(p + 20u)),
                    as_type<float>(ggml_ld_u32(p + 24u)), as_type<float>(ggml_ld_u32(p + 28u)));
      return;
    }
    case kGgmlTypeF16: {
      const device uint8_t* p = row_ptr + ulong(b32 * 32u + l * 8u) * 2ULL;
      w_lo = float4(ggml_ld_f16(p + 0u), ggml_ld_f16(p + 2u), ggml_ld_f16(p + 4u), ggml_ld_f16(p + 6u));
      w_hi = float4(ggml_ld_f16(p + 8u), ggml_ld_f16(p + 10u), ggml_ld_f16(p + 12u), ggml_ld_f16(p + 14u));
      return;
    }
    case kGgmlTypeBF16: {
      const device uint8_t* p = row_ptr + ulong(b32 * 32u + l * 8u) * 2ULL;
      w_lo = float4(m5_bf16_ld(ggml_ld_u16(p + 0u)), m5_bf16_ld(ggml_ld_u16(p + 2u)),
                    m5_bf16_ld(ggml_ld_u16(p + 4u)), m5_bf16_ld(ggml_ld_u16(p + 6u)));
      w_hi = float4(m5_bf16_ld(ggml_ld_u16(p + 8u)), m5_bf16_ld(ggml_ld_u16(p + 10u)),
                    m5_bf16_ld(ggml_ld_u16(p + 12u)), m5_bf16_ld(ggml_ld_u16(p + 14u)));
      return;
    }
    case kGgmlTypeQ8_0: {
      const device uint8_t* blk = row_ptr + ulong(b32) * 34ULL;
      const float d = ggml_ld_f16(blk);
      const device int8_t* qs = reinterpret_cast<const device int8_t*>(blk + 2u + l * 8u);
      w_lo = float4(float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3])) * d;
      w_hi = float4(float(qs[4]), float(qs[5]), float(qs[6]), float(qs[7])) * d;
      return;
    }
    case kGgmlTypeMXFP4: {
      const device uint8_t* blk = row_ptr + ulong(b32) * 17ULL;
      const float d = ggml_e8m0_half(blk[0]);
      const uint hi = l >> 1u;
      const device uint8_t* qs = blk + 1u + (l & 1u) * 8u;
      const uint sh = hi * 4u;
      w_lo = float4(float(kGgmlValuesMxfp4[(qs[0] >> sh) & 0xFu]),
                    float(kGgmlValuesMxfp4[(qs[1] >> sh) & 0xFu]),
                    float(kGgmlValuesMxfp4[(qs[2] >> sh) & 0xFu]),
                    float(kGgmlValuesMxfp4[(qs[3] >> sh) & 0xFu])) * d;
      w_hi = float4(float(kGgmlValuesMxfp4[(qs[4] >> sh) & 0xFu]),
                    float(kGgmlValuesMxfp4[(qs[5] >> sh) & 0xFu]),
                    float(kGgmlValuesMxfp4[(qs[6] >> sh) & 0xFu]),
                    float(kGgmlValuesMxfp4[(qs[7] >> sh) & 0xFu])) * d;
      return;
    }
    case kGgmlTypeIQ4NL: {
      const device uint8_t* blk = row_ptr + ulong(b32) * 18ULL;
      const float d = ggml_ld_f16(blk);
      const uint sh = (l >> 1u) * 4u;
      const device uint8_t* qs = blk + 2u + (l & 1u) * 8u;
      w_lo = float4(float(kGgmlValuesIq4Nl[(qs[0] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[1] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[2] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[3] >> sh) & 0xFu])) * d;
      w_hi = float4(float(kGgmlValuesIq4Nl[(qs[4] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[5] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[6] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[7] >> sh) & 0xFu])) * d;
      return;
    }
    case kGgmlTypeIQ4XS: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 136ULL;
      const float d = ggml_ld_f16(blk);
      const uint scales_h = uint(ggml_ld_u16(blk + 2u));
      const uint ls = ((uint(blk[4u + (ib32 >> 1u)]) >> (4u * (ib32 & 1u))) & 0xFu)
                    | (((scales_h >> (2u * ib32)) & 3u) << 4u);
      const float dl = d * float(int(ls) - 32);
      const uint sh = (l >> 1u) * 4u;
      const device uint8_t* qs = blk + 8u + ib32 * 16u + (l & 1u) * 8u;
      w_lo = float4(float(kGgmlValuesIq4Nl[(qs[0] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[1] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[2] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[3] >> sh) & 0xFu])) * dl;
      w_hi = float4(float(kGgmlValuesIq4Nl[(qs[4] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[5] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[6] >> sh) & 0xFu]),
                    float(kGgmlValuesIq4Nl[(qs[7] >> sh) & 0xFu])) * dl;
      return;
    }
    case kGgmlTypeQ4_K: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 144ULL;
      const float d = ggml_ld_f16(blk);
      const float dmin = ggml_ld_f16(blk + 2u);
      uint sc = 0u, m = 0u;
      ggml_get_scale_min_k4(ib32, blk + 4u, sc, m);
      const float dl = d * float(sc);
      const float ml = dmin * float(m);
      const uint sh = (ib32 & 1u) * 4u;
      const device uint8_t* q = blk + 16u + (ib32 >> 1u) * 32u + l * 8u;
      w_lo = float4(float((q[0] >> sh) & 0xFu), float((q[1] >> sh) & 0xFu),
                    float((q[2] >> sh) & 0xFu), float((q[3] >> sh) & 0xFu)) * dl - ml;
      w_hi = float4(float((q[4] >> sh) & 0xFu), float((q[5] >> sh) & 0xFu),
                    float((q[6] >> sh) & 0xFu), float((q[7] >> sh) & 0xFu)) * dl - ml;
      return;
    }
    case kGgmlTypeQ6_K: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 210ULL;
      const float d = ggml_ld_f16(blk + 208u);
      const uint half_i = ib32 >> 2u;
      const uint quad = ib32 & 3u;
      const device uint8_t* ql = blk + half_i * 64u + ((quad & 1u) ? 32u : 0u) + l * 8u;
      const device uint8_t* qh = blk + 128u + half_i * 32u + l * 8u;
      const device int8_t* sc = reinterpret_cast<const device int8_t*>(blk + 192u + half_i * 8u);
      const float ds = d * float(sc[(l >> 1u) + quad * 2u]);
      const uint ql_sh = (quad >= 2u) ? 4u : 0u;
      const uint qh_sh = quad * 2u;
      float vals[8];
      for (uint j = 0u; j < 8u; ++j) {
        const uint qv = ((uint(ql[j]) >> ql_sh) & 0xFu) | (((uint(qh[j]) >> qh_sh) & 3u) << 4u);
        vals[j] = ds * float(int(qv) - 32);
      }
      w_lo = float4(vals[0], vals[1], vals[2], vals[3]);
      w_hi = float4(vals[4], vals[5], vals[6], vals[7]);
      return;
    }
    case kGgmlTypeIQ3S: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 110ULL;
      const float d = ggml_ld_f16(blk);
      const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
      const uint sc_n = ((ib32 & 1u) == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u);
      const float db = d * float(1u + 2u * sc_n);
      const uint qh_b = uint(blk[66u + ib32]);
      const device uint8_t* qs = blk + 2u + ib32 * 8u;
      const uint s = uint(blk[74u + ib32 * 4u + l]);
      const uint i1 = uint(qs[2u * l])      | ((qh_b << (8u - 2u * l)) & 256u);
      const uint i2 = uint(qs[2u * l + 1u]) | ((qh_b << (7u - 2u * l)) & 256u);
      w_lo = ggml_unpack_grid4_signed(tg_lut[i1], s & 0xFu, db);
      w_hi = ggml_unpack_grid4_signed(tg_lut[i2], s >> 4u, db);
      return;
    }
    case kGgmlTypeIQ3XXS: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 98ULL;
      const float d = ggml_ld_f16(blk);
      const uint aux32 = ggml_ld_u32(blk + 66u + ib32 * 4u);
      const float db = d * (0.5f + float(aux32 >> 28u)) * 0.5f;
      const device uint8_t* qs = blk + 2u + ib32 * 8u;
      const uint s = uint(kGgmlSignsIq2[(aux32 >> (7u * l)) & 127u]);
      w_lo = ggml_unpack_grid4_signed(tg_lut[uint(qs[2u * l])], s & 0xFu, db);
      w_hi = ggml_unpack_grid4_signed(tg_lut[uint(qs[2u * l + 1u])], s >> 4u, db);
      return;
    }
    case kGgmlTypeIQ2S: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 82ULL;
      const float d = ggml_ld_f16(blk);
      const uint sc_b = uint(blk[74u + ib32]);
      const float dl = d * (0.5f + float((l < 2u) ? (sc_b & 0xFu) : (sc_b >> 4u))) * 0.25f;
      const uint qh_b = uint(blk[66u + ib32]);
      const uint idx = uint(blk[2u + ib32 * 4u + l]) | ((qh_b << (8u - 2u * l)) & 0x300u);
      const uint s = uint(blk[34u + ib32 * 4u + l]);
      w_lo = ggml_unpack_grid4_signed(tg_lut[2u * idx], s & 0xFu, dl);
      w_hi = ggml_unpack_grid4_signed(tg_lut[2u * idx + 1u], s >> 4u, dl);
      return;
    }
    case kGgmlTypeIQ2XS: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 74ULL;
      const float d = ggml_ld_f16(blk);
      const uint sc_b = uint(blk[66u + ib32]);
      const float dl = d * (0.5f + float((l < 2u) ? (sc_b & 0xFu) : (sc_b >> 4u))) * 0.25f;
      const uint q = uint(ggml_ld_u16(blk + 2u + (ib32 * 4u + l) * 2u));
      const uint idx = q & 511u;
      const uint s = uint(kGgmlSignsIq2[q >> 9u]);
      w_lo = ggml_unpack_grid4_signed(tg_lut[2u * idx], s & 0xFu, dl);
      w_hi = ggml_unpack_grid4_signed(tg_lut[2u * idx + 1u], s >> 4u, dl);
      return;
    }
    case kGgmlTypeIQ2XXS: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 66ULL;
      const float d = ggml_ld_f16(blk);
      const uint aux1 = ggml_ld_u32(blk + 2u + ib32 * 8u + 4u);
      const float db = d * (0.5f + float(aux1 >> 28u)) * 0.25f;
      const uint idx = uint(blk[2u + ib32 * 8u + l]);
      const uint s = uint(kGgmlSignsIq2[(aux1 >> (7u * l)) & 127u]);
      w_lo = ggml_unpack_grid4_signed(tg_lut[2u * idx], s & 0xFu, db);
      w_hi = ggml_unpack_grid4_signed(tg_lut[2u * idx + 1u], s >> 4u, db);
      return;
    }
    case kGgmlTypeIQ1S: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 50ULL;
      const float d = ggml_ld_f16(blk);
      const uint qh = uint(ggml_ld_u16(blk + 34u + ib32 * 2u));
      const float dl = d * float(2u * ((qh >> 12u) & 7u) + 1u);
      const float delta = ((qh & 0x8000u) != 0u) ? -0.125f : 0.125f;
      const uint idx = uint(blk[2u + ib32 * 4u + l]) | (((qh >> (3u * l)) & 7u) << 8u);
      const uint packed = (tg_lut[idx >> 1u] >> ((idx & 1u) * 16u)) & 0xFFFFu;
      ggml_unpack_iq1_8(packed, dl, delta, w_lo, w_hi);
      return;
    }
    case kGgmlTypeIQ1M: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 56ULL;
      const uint sc0 = uint(ggml_ld_u16(blk + 48u));
      const uint sc1 = uint(ggml_ld_u16(blk + 50u));
      const uint sc2 = uint(ggml_ld_u16(blk + 52u));
      const uint sc3 = uint(ggml_ld_u16(blk + 54u));
      const ushort d_bits = ushort((sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u)
                                 | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
      const float d = float(as_type<half>(d_bits));
      const uint sc_pair = uint(ggml_ld_u16(blk + 48u + (ib32 >> 1u) * 2u));
      const uint shift = 6u * (ib32 & 1u) + ((l < 2u) ? 0u : 3u);
      const float dl = d * float(2u * ((sc_pair >> shift) & 7u) + 1u);
      const uint qh_b = uint(blk[32u + ib32 * 2u + (l >> 1u)]);
      const uint idx = uint(blk[ib32 * 4u + l])
                     | ((qh_b << (((l & 1u) == 0u) ? 8u : 4u)) & 0x700u);
      const uint dbit = ((l & 1u) == 0u) ? 0x08u : 0x80u;
      const float delta = ((qh_b & dbit) != 0u) ? -0.125f : 0.125f;
      const uint packed = (tg_lut[idx >> 1u] >> ((idx & 1u) * 16u)) & 0xFFFFu;
      ggml_unpack_iq1_8(packed, dl, delta, w_lo, w_hi);
      return;
    }
    default: {
      w_lo = float4(0.0f);
      w_hi = float4(0.0f);
      return;
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
