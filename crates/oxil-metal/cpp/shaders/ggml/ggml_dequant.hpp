#pragma once

#include "../mistral5_common.hpp"
#include "ggml_tables_iq2.hpp"
#include "ggml_tables_iq3_iq1.hpp"

#include <cstdint>
#include <string>

namespace oxil::metal {

inline std::uint32_t ggml_lut_words_for_type(int fixed_type, bool use_const_lut) {
  if (use_const_lut) return 0u;
  if (fixed_type < 0) return 2048u;
  switch (fixed_type) {
    case 16: return 512u;   // IQ2_XXS (2 KB)
    case 17: return 1024u;  // IQ2_XS  (4 KB)
    case 22: return 2048u;  // IQ2_S   (8 KB)
    case 18: return 256u;   // IQ3_XXS (1 KB)
    case 21: return 512u;   // IQ3_S   (2 KB)
    case 19:
    case 29: return 1024u;  // IQ1_S / IQ1_M (4 KB)
    default: return 0u;     // F32/F16/BF16/Q8_0/Q4_K/Q6_K/IQ4_NL/IQ4_XS/MXFP4 (0 B SRAM!)
  }
}

inline bool ggml_has_signs_for_type(int fixed_type, bool use_const_lut) {
  if (use_const_lut) return false;
  return fixed_type == 16 || fixed_type == 17 || fixed_type == 18;
}

// Shared model-agnostic Metal 3.1/3.2/4.0 GGML block dequantization & factored dot-product library:
// - Compile-time per-type dead-stripping (`fixed_type`) + exact-sized SRAM LUTs (`0 B` non-LUT)
// - 2-byte aligned hardware `half`/`ushort` loads for all even-sized GGML blocks
// - Zero-shift `as_type<uchar4>` grid unpack + factored single-multiply-per-8-element `ggml_dot8_x1`
inline std::string build_ggml_dequant_source(int fixed_type = -1, bool use_const_lut = false) {
  std::string src = build_mistral5_preamble();
  const bool need_iq2 =
      (fixed_type < 0) || fixed_type == 16 || fixed_type == 17 || fixed_type == 18 ||
      fixed_type == 20 || fixed_type == 22 || fixed_type == 23 || fixed_type == 39;
  const bool need_iq3_iq1 =
      (fixed_type < 0) || fixed_type == 18 || fixed_type == 19 || fixed_type == 21 ||
      fixed_type == 29;
  if (need_iq2) src += build_ggml_tables_iq2_source();
  if (need_iq3_iq1) src += build_ggml_tables_iq3_iq1_source();

  const std::uint32_t lut_words = ggml_lut_words_for_type(fixed_type, use_const_lut);
  const bool has_signs = ggml_has_signs_for_type(fixed_type, use_const_lut);
  if (fixed_type >= 0) {
    src += "\n#define OXIL_GGML_FIXED_TYPE " + std::to_string(fixed_type) + "\n";
  }
  if (use_const_lut) {
    src += "#define OXIL_GGML_USE_CONST_LUT 1\n";
  }
  src += "#define OXIL_GGML_LUT_WORDS " + std::to_string(lut_words) + "u\n";
  src += std::string("#define OXIL_GGML_HAS_SIGNS ") + (has_signs ? "1\n" : "0\n");

  src += R"(
constant uint kGgmlTypeF32    = 0u;
constant uint kGgmlTypeF16    = 1u;
constant uint kGgmlTypeQ8_0   = 8u;
constant uint kGgmlTypeQ4_K   = 12u;
constant uint kGgmlTypeQ5_K   = 13u;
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

// Every even-block-size GGML format (all 15 except 17B MXFP4) is strictly 2-byte aligned in GGUF.
inline ushort ggml_ld_u16(const device uint8_t* p) {
  return *reinterpret_cast<const device ushort*>(p);
}

inline uint ggml_ld_u32(const device uint8_t* p) {
  const device ushort* q = reinterpret_cast<const device ushort*>(p);
  return uint(q[0]) | (uint(q[1]) << 16u);
}

inline float ggml_ld_f16(const device uint8_t* p) {
  return float(*reinterpret_cast<const device half*>(p));
}

inline float ggml_e8m0_half(uint8_t e) {
  if (e < 2u) {
    return as_type<float>(0x00200000u << uint(e));
  }
  return as_type<float>(uint(e - 1u) << 23u);
}

// Fast 8B-aligned BF16x4 load for activation vectors `x` in OXIL's 256B-aligned scratch buffers.
inline float4 ggml_ld_x4(const device ushort* p) {
  return m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(p));
}

inline ulong ggml_row_bytes(uint ggml_type, uint K) {
#ifdef OXIL_GGML_FIXED_TYPE
  (void)ggml_type;
  constexpr uint gt = uint(OXIL_GGML_FIXED_TYPE);
#else
  const uint gt = ggml_type;
#endif
  switch (gt) {
    case kGgmlTypeF32:    return ulong(K) * 4ULL;
    case kGgmlTypeF16:
    case kGgmlTypeBF16:   return ulong(K) * 2ULL;
    case kGgmlTypeQ8_0:   return ulong(K >> 5u) * 34ULL;
    case kGgmlTypeQ4_K:   return ulong(K >> 8u) * 144ULL;
    case kGgmlTypeQ5_K:   return ulong(K >> 8u) * 176ULL;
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

#if OXIL_GGML_LUT_WORDS > 0u
inline void ggml_load_tg_lut(uint ggml_type, uint tid, uint tg_size, threadgroup uint* tg_lut) {
#ifdef OXIL_GGML_FIXED_TYPE
  (void)ggml_type;
#if OXIL_GGML_FIXED_TYPE == 16
  for (uint i = tid; i < 512u; i += tg_size) tg_lut[i] = kGgmlIq2xxsGrid[i];
#elif OXIL_GGML_FIXED_TYPE == 17
  for (uint i = tid; i < 1024u; i += tg_size) tg_lut[i] = kGgmlIq2xsGrid[i];
#elif OXIL_GGML_FIXED_TYPE == 22
  for (uint i = tid; i < 2048u; i += tg_size) tg_lut[i] = kGgmlIq2sGrid[i];
#elif OXIL_GGML_FIXED_TYPE == 18
  for (uint i = tid; i < 256u; i += tg_size) tg_lut[i] = kGgmlIq3xxsGrid[i];
#elif OXIL_GGML_FIXED_TYPE == 21
  for (uint i = tid; i < 512u; i += tg_size) tg_lut[i] = kGgmlIq3sGrid[i];
#elif OXIL_GGML_FIXED_TYPE == 19 || OXIL_GGML_FIXED_TYPE == 29
  for (uint i = tid; i < 1024u; i += tg_size) tg_lut[i] = kGgmlIq1sPacked[i];
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
#else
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
#endif
}
#endif

#if OXIL_GGML_LUT_WORDS > 0u && OXIL_GGML_HAS_SIGNS
#define OXIL_GGML_SETUP_LUT(gtype, tid, tg_sz) \
  threadgroup uint tg_lut[OXIL_GGML_LUT_WORDS]; \
  threadgroup uchar tg_signs[128]; \
  if ((tid) < 128u) tg_signs[(tid)] = kGgmlSignsIq2[(tid)]; \
  ggml_load_tg_lut((gtype), (tid), (tg_sz), tg_lut)
#elif OXIL_GGML_LUT_WORDS > 0u
#define OXIL_GGML_SETUP_LUT(gtype, tid, tg_sz) \
  threadgroup uint tg_lut[OXIL_GGML_LUT_WORDS]; \
  const threadgroup uchar* tg_signs = nullptr; \
  ggml_load_tg_lut((gtype), (tid), (tg_sz), tg_lut)
#else
#define OXIL_GGML_SETUP_LUT(gtype, tid, tg_sz) \
  const threadgroup uint* tg_lut = nullptr; \
  const threadgroup uchar* tg_signs = nullptr
#endif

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
  const float4 v = float4(as_type<uchar4>(g)) * scale;
  return select(v, -v, (uint4(s_nibble) & uint4(1u, 2u, 4u, 8u)) != uint4(0u));
}

inline float ggml_dot_grid4_signed(uint g, uint s_nibble, float4 x) {
  const float4 sx = select(x, -x, (uint4(s_nibble) & uint4(1u, 2u, 4u, 8u)) != uint4(0u));
  return dot(float4(as_type<uchar4>(g)), sx);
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

inline float ggml_dot_iq1_8(uint packed16, float dl, float delta, float4 x_lo, float4 x_hi) {
  const float4 q0 = float4(
      float(int((packed16 >> 0u) & 3u) - 1), float(int((packed16 >> 2u) & 3u) - 1),
      float(int((packed16 >> 4u) & 3u) - 1), float(int((packed16 >> 6u) & 3u) - 1)) + delta;
  const float4 q1 = float4(
      float(int((packed16 >> 8u)  & 3u) - 1), float(int((packed16 >> 10u) & 3u) - 1),
      float(int((packed16 >> 12u) & 3u) - 1), float(int((packed16 >> 14u) & 3u) - 1)) + delta;
  return dl * (dot(q0, x_lo) + dot(q1, x_hi));
}

// Decodes 8 contiguous elements at column offset `b32 * 32 + l * 8` (`l in 0..3`) of `row_ptr`.
inline void ggml_decode_8(
    uint ggml_type,
    const device uint8_t* row_ptr,
    uint b32,
    uint l,
    const threadgroup uint* tg_lut,
    const threadgroup uchar* tg_signs,
    thread float4& w_lo,
    thread float4& w_hi) {
  (void)tg_lut; (void)tg_signs;
  const uint sb   = b32 >> 3u;
  const uint ib32 = b32 & 7u;
#ifdef OXIL_GGML_FIXED_TYPE
  (void)ggml_type;
  constexpr uint gt = uint(OXIL_GGML_FIXED_TYPE);
#else
  const uint gt = ggml_type;
#endif

  switch (gt) {
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 0
    case kGgmlTypeF32: {
      const device uint8_t* p = row_ptr + ulong(b32 * 32u + l * 8u) * 4ULL;
      w_lo = float4(as_type<float>(ggml_ld_u32(p + 0u)),  as_type<float>(ggml_ld_u32(p + 4u)),
                    as_type<float>(ggml_ld_u32(p + 8u)),  as_type<float>(ggml_ld_u32(p + 12u)));
      w_hi = float4(as_type<float>(ggml_ld_u32(p + 16u)), as_type<float>(ggml_ld_u32(p + 20u)),
                    as_type<float>(ggml_ld_u32(p + 24u)), as_type<float>(ggml_ld_u32(p + 28u)));
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 1
    case kGgmlTypeF16: {
      const device half* p = reinterpret_cast<const device half*>(row_ptr + ulong(b32 * 32u + l * 8u) * 2ULL);
      w_lo = float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
      w_hi = float4(float(p[4]), float(p[5]), float(p[6]), float(p[7]));
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 30
    case kGgmlTypeBF16: {
      const device ushort* p = reinterpret_cast<const device ushort*>(row_ptr + ulong(b32 * 32u + l * 8u) * 2ULL);
      w_lo = float4(m5_bf16_ld(p[0]), m5_bf16_ld(p[1]), m5_bf16_ld(p[2]), m5_bf16_ld(p[3]));
      w_hi = float4(m5_bf16_ld(p[4]), m5_bf16_ld(p[5]), m5_bf16_ld(p[6]), m5_bf16_ld(p[7]));
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 8
    case kGgmlTypeQ8_0: {
      const device uint8_t* blk = row_ptr + ulong(b32) * 34ULL;
      const float d = ggml_ld_f16(blk);
      const device ushort* q16 = reinterpret_cast<const device ushort*>(blk + 2u + l * 8u);
      const char2 c0 = as_type<char2>(q16[0]), c1 = as_type<char2>(q16[1]);
      const char2 c2 = as_type<char2>(q16[2]), c3 = as_type<char2>(q16[3]);
      w_lo = float4(float(c0.x), float(c0.y), float(c1.x), float(c1.y)) * d;
      w_hi = float4(float(c2.x), float(c2.y), float(c3.x), float(c3.y)) * d;
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 39
    case kGgmlTypeMXFP4: {
      const device uint8_t* blk = row_ptr + ulong(b32) * 17ULL;
      const float d = ggml_e8m0_half(blk[0]);
      const uint sh = (l >> 1u) * 4u;
      const device uint8_t* qs = blk + 1u + (l & 1u) * 8u;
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
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 20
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
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 23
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
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 12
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
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 13
    case kGgmlTypeQ5_K: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 176ULL;
      const float d = ggml_ld_f16(blk);
      const float dmin = ggml_ld_f16(blk + 2u);
      uint sc = 0u, m = 0u;
      ggml_get_scale_min_k4(ib32, blk + 4u, sc, m);
      const float dl = d * float(sc);
      const float ml = dmin * float(m);
      const uint sh = (ib32 & 1u) * 4u;
      const device uint8_t* qh = blk + 16u + l * 8u;
      const device uint8_t* q = blk + 48u + (ib32 >> 1u) * 32u + l * 8u;
      const uint q0 = ((uint(q[0]) >> sh) & 0xFu) | (((uint(qh[0]) >> ib32) & 1u) << 4u);
      const uint q1 = ((uint(q[1]) >> sh) & 0xFu) | (((uint(qh[1]) >> ib32) & 1u) << 4u);
      const uint q2 = ((uint(q[2]) >> sh) & 0xFu) | (((uint(qh[2]) >> ib32) & 1u) << 4u);
      const uint q3 = ((uint(q[3]) >> sh) & 0xFu) | (((uint(qh[3]) >> ib32) & 1u) << 4u);
      const uint q4 = ((uint(q[4]) >> sh) & 0xFu) | (((uint(qh[4]) >> ib32) & 1u) << 4u);
      const uint q5 = ((uint(q[5]) >> sh) & 0xFu) | (((uint(qh[5]) >> ib32) & 1u) << 4u);
      const uint q6 = ((uint(q[6]) >> sh) & 0xFu) | (((uint(qh[6]) >> ib32) & 1u) << 4u);
      const uint q7 = ((uint(q[7]) >> sh) & 0xFu) | (((uint(qh[7]) >> ib32) & 1u) << 4u);
      w_lo = float4(float(q0), float(q1), float(q2), float(q3)) * dl - ml;
      w_hi = float4(float(q4), float(q5), float(q6), float(q7)) * dl - ml;
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 14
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
      const uint q0 = ((uint(ql[0]) >> ql_sh) & 0xFu) | (((uint(qh[0]) >> qh_sh) & 3u) << 4u);
      const uint q1 = ((uint(ql[1]) >> ql_sh) & 0xFu) | (((uint(qh[1]) >> qh_sh) & 3u) << 4u);
      const uint q2 = ((uint(ql[2]) >> ql_sh) & 0xFu) | (((uint(qh[2]) >> qh_sh) & 3u) << 4u);
      const uint q3 = ((uint(ql[3]) >> ql_sh) & 0xFu) | (((uint(qh[3]) >> qh_sh) & 3u) << 4u);
      const uint q4 = ((uint(ql[4]) >> ql_sh) & 0xFu) | (((uint(qh[4]) >> qh_sh) & 3u) << 4u);
      const uint q5 = ((uint(ql[5]) >> ql_sh) & 0xFu) | (((uint(qh[5]) >> qh_sh) & 3u) << 4u);
      const uint q6 = ((uint(ql[6]) >> ql_sh) & 0xFu) | (((uint(qh[6]) >> qh_sh) & 3u) << 4u);
      const uint q7 = ((uint(ql[7]) >> ql_sh) & 0xFu) | (((uint(qh[7]) >> qh_sh) & 3u) << 4u);
      w_lo = float4(float(int(q0) - 32), float(int(q1) - 32), float(int(q2) - 32), float(int(q3) - 32)) * ds;
      w_hi = float4(float(int(q4) - 32), float(int(q5) - 32), float(int(q6) - 32), float(int(q7) - 32)) * ds;
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 21
    case kGgmlTypeIQ3S: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 110ULL;
      const float d = ggml_ld_f16(blk);
      const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
      const uint sc_n = ((ib32 & 1u) == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u);
      const float db = d * float(1u + 2u * sc_n);
      const uint qh_b = uint(blk[66u + ib32]);
      const uint qpair = uint(ggml_ld_u16(blk + 2u + ib32 * 8u + 2u * l));
      const uint s = uint(blk[74u + ib32 * 4u + l]);
      const uint i1 = (qpair & 0xFFu) | ((qh_b << (8u - 2u * l)) & 256u);
      const uint i2 = (qpair >> 8u)   | ((qh_b << (7u - 2u * l)) & 256u);
#ifdef OXIL_GGML_USE_CONST_LUT
      const uint g1 = kGgmlIq3sGrid[i1], g2 = kGgmlIq3sGrid[i2];
#else
      const uint g1 = tg_lut[i1], g2 = tg_lut[i2];
#endif
      w_lo = ggml_unpack_grid4_signed(g1, s & 0xFu, db);
      w_hi = ggml_unpack_grid4_signed(g2, s >> 4u, db);
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 18
    case kGgmlTypeIQ3XXS: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 98ULL;
      const float d = ggml_ld_f16(blk);
      const uint aux32 = ggml_ld_u32(blk + 66u + ib32 * 4u);
      const float db = d * (0.5f + float(aux32 >> 28u)) * 0.5f;
      const uint qpair = uint(ggml_ld_u16(blk + 2u + ib32 * 8u + 2u * l));
      const uint si = (aux32 >> (7u * l)) & 127u;
#if OXIL_GGML_HAS_SIGNS
      const uint s = uint(tg_signs[si]);
#else
      const uint s = uint(kGgmlSignsIq2[si]);
#endif
#ifdef OXIL_GGML_USE_CONST_LUT
      const uint g1 = kGgmlIq3xxsGrid[qpair & 0xFFu], g2 = kGgmlIq3xxsGrid[qpair >> 8u];
#else
      const uint g1 = tg_lut[qpair & 0xFFu], g2 = tg_lut[qpair >> 8u];
#endif
      w_lo = ggml_unpack_grid4_signed(g1, s & 0xFu, db);
      w_hi = ggml_unpack_grid4_signed(g2, s >> 4u, db);
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 22
    case kGgmlTypeIQ2S: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 82ULL;
      const float d = ggml_ld_f16(blk);
      const uint sc_b = uint(blk[74u + ib32]);
      const float dl = d * (0.5f + float((l < 2u) ? (sc_b & 0xFu) : (sc_b >> 4u))) * 0.25f;
      const uint qh_b = uint(blk[66u + ib32]);
      const uint idx = uint(blk[2u + ib32 * 4u + l]) | ((qh_b << (8u - 2u * l)) & 0x300u);
      const uint s = uint(blk[34u + ib32 * 4u + l]);
#ifdef OXIL_GGML_USE_CONST_LUT
      const uint g1 = kGgmlIq2sGrid[2u * idx], g2 = kGgmlIq2sGrid[2u * idx + 1u];
#else
      const uint g1 = tg_lut[2u * idx], g2 = tg_lut[2u * idx + 1u];
#endif
      w_lo = ggml_unpack_grid4_signed(g1, s & 0xFu, dl);
      w_hi = ggml_unpack_grid4_signed(g2, s >> 4u, dl);
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 17
    case kGgmlTypeIQ2XS: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 74ULL;
      const float d = ggml_ld_f16(blk);
      const uint sc_b = uint(blk[66u + ib32]);
      const float dl = d * (0.5f + float((l < 2u) ? (sc_b & 0xFu) : (sc_b >> 4u))) * 0.25f;
      const uint q = uint(ggml_ld_u16(blk + 2u + (ib32 * 4u + l) * 2u));
      const uint idx = q & 511u;
#if OXIL_GGML_HAS_SIGNS
      const uint s = uint(tg_signs[q >> 9u]);
#else
      const uint s = uint(kGgmlSignsIq2[q >> 9u]);
#endif
#ifdef OXIL_GGML_USE_CONST_LUT
      const uint g1 = kGgmlIq2xsGrid[2u * idx], g2 = kGgmlIq2xsGrid[2u * idx + 1u];
#else
      const uint g1 = tg_lut[2u * idx], g2 = tg_lut[2u * idx + 1u];
#endif
      w_lo = ggml_unpack_grid4_signed(g1, s & 0xFu, dl);
      w_hi = ggml_unpack_grid4_signed(g2, s >> 4u, dl);
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 16
    case kGgmlTypeIQ2XXS: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 66ULL;
      const float d = ggml_ld_f16(blk);
      const uint aux1 = ggml_ld_u32(blk + 2u + ib32 * 8u + 4u);
      const float db = d * (0.5f + float(aux1 >> 28u)) * 0.25f;
      const uint idx = uint(blk[2u + ib32 * 8u + l]);
      const uint si = (aux1 >> (7u * l)) & 127u;
#if OXIL_GGML_HAS_SIGNS
      const uint s = uint(tg_signs[si]);
#else
      const uint s = uint(kGgmlSignsIq2[si]);
#endif
#ifdef OXIL_GGML_USE_CONST_LUT
      const uint g1 = kGgmlIq2xxsGrid[2u * idx], g2 = kGgmlIq2xxsGrid[2u * idx + 1u];
#else
      const uint g1 = tg_lut[2u * idx], g2 = tg_lut[2u * idx + 1u];
#endif
      w_lo = ggml_unpack_grid4_signed(g1, s & 0xFu, db);
      w_hi = ggml_unpack_grid4_signed(g2, s >> 4u, db);
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 19
    case kGgmlTypeIQ1S: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 50ULL;
      const float d = ggml_ld_f16(blk);
      const uint qh = uint(ggml_ld_u16(blk + 34u + ib32 * 2u));
      const float dl = d * float(2u * ((qh >> 12u) & 7u) + 1u);
      const float delta = ((qh & 0x8000u) != 0u) ? -0.125f : 0.125f;
      const uint idx = uint(blk[2u + ib32 * 4u + l]) | (((qh >> (3u * l)) & 7u) << 8u);
#ifdef OXIL_GGML_USE_CONST_LUT
      const uint word = kGgmlIq1sPacked[idx >> 1u];
#else
      const uint word = tg_lut[idx >> 1u];
#endif
      ggml_unpack_iq1_8((word >> ((idx & 1u) * 16u)) & 0xFFFFu, dl, delta, w_lo, w_hi);
      return;
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 29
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
#ifdef OXIL_GGML_USE_CONST_LUT
      const uint word = kGgmlIq1sPacked[idx >> 1u];
#else
      const uint word = tg_lut[idx >> 1u];
#endif
      ggml_unpack_iq1_8((word >> ((idx & 1u) * 16u)) & 0xFFFFu, dl, delta, w_lo, w_hi);
      return;
    }
#endif
    default: {
      w_lo = float4(0.0f);
      w_hi = float4(0.0f);
      return;
    }
  }
}

// Factored 8-element dot product: multiplies by block scale ONCE instead of 8 times!
inline float ggml_dot8_x1(
    uint ggml_type,
    const device uint8_t* row_ptr,
    uint b32,
    uint l,
    const threadgroup uint* tg_lut,
    const threadgroup uchar* tg_signs,
    float4 x_lo,
    float4 x_hi) {
  (void)tg_lut; (void)tg_signs;
  const uint sb   = b32 >> 3u;
  const uint ib32 = b32 & 7u;
#ifdef OXIL_GGML_FIXED_TYPE
  (void)ggml_type;
  constexpr uint gt = uint(OXIL_GGML_FIXED_TYPE);
#else
  const uint gt = ggml_type;
#endif
  switch (gt) {
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 8
    case kGgmlTypeQ8_0: {
      const device uint8_t* blk = row_ptr + ulong(b32) * 34ULL;
      const float d = ggml_ld_f16(blk);
      const device ushort* q16 = reinterpret_cast<const device ushort*>(blk + 2u + l * 8u);
      const char2 c0 = as_type<char2>(q16[0]), c1 = as_type<char2>(q16[1]);
      const char2 c2 = as_type<char2>(q16[2]), c3 = as_type<char2>(q16[3]);
      return d * (dot(float4(float(c0.x), float(c0.y), float(c1.x), float(c1.y)), x_lo)
                + dot(float4(float(c2.x), float(c2.y), float(c3.x), float(c3.y)), x_hi));
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 21
    case kGgmlTypeIQ3S: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 110ULL;
      const float d = ggml_ld_f16(blk);
      const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
      const uint sc_n = ((ib32 & 1u) == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u);
      const float db = d * float(1u + 2u * sc_n);
      const uint qh_b = uint(blk[66u + ib32]);
      const uint qpair = uint(ggml_ld_u16(blk + 2u + ib32 * 8u + 2u * l));
      const uint s = uint(blk[74u + ib32 * 4u + l]);
      const uint i1 = (qpair & 0xFFu) | ((qh_b << (8u - 2u * l)) & 256u);
      const uint i2 = (qpair >> 8u)   | ((qh_b << (7u - 2u * l)) & 256u);
      return db * (ggml_dot_grid4_signed(tg_lut[i1], s & 0xFu, x_lo)
                 + ggml_dot_grid4_signed(tg_lut[i2], s >> 4u, x_hi));
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 18
    case kGgmlTypeIQ3XXS: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 98ULL;
      const float d = ggml_ld_f16(blk);
      const uint aux32 = ggml_ld_u32(blk + 66u + ib32 * 4u);
      const float db = d * (0.5f + float(aux32 >> 28u)) * 0.5f;
      const uint qpair = uint(ggml_ld_u16(blk + 2u + ib32 * 8u + 2u * l));
      const uint si = (aux32 >> (7u * l)) & 127u;
#if OXIL_GGML_HAS_SIGNS
      const uint s = uint(tg_signs[si]);
#else
      const uint s = uint(kGgmlSignsIq2[si]);
#endif
      return db * (ggml_dot_grid4_signed(tg_lut[qpair & 0xFFu], s & 0xFu, x_lo)
                 + ggml_dot_grid4_signed(tg_lut[qpair >> 8u], s >> 4u, x_hi));
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 22
    case kGgmlTypeIQ2S: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 82ULL;
      const float d = ggml_ld_f16(blk);
      const uint sc_b = uint(blk[74u + ib32]);
      const float dl = d * (0.5f + float((l < 2u) ? (sc_b & 0xFu) : (sc_b >> 4u))) * 0.25f;
      const uint qh_b = uint(blk[66u + ib32]);
      const uint idx = uint(blk[2u + ib32 * 4u + l]) | ((qh_b << (8u - 2u * l)) & 0x300u);
      const uint s = uint(blk[34u + ib32 * 4u + l]);
      return dl * (ggml_dot_grid4_signed(tg_lut[2u * idx], s & 0xFu, x_lo)
                 + ggml_dot_grid4_signed(tg_lut[2u * idx + 1u], s >> 4u, x_hi));
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 17
    case kGgmlTypeIQ2XS: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 74ULL;
      const float d = ggml_ld_f16(blk);
      const uint sc_b = uint(blk[66u + ib32]);
      const float dl = d * (0.5f + float((l < 2u) ? (sc_b & 0xFu) : (sc_b >> 4u))) * 0.25f;
      const uint q = uint(ggml_ld_u16(blk + 2u + (ib32 * 4u + l) * 2u));
      const uint idx = q & 511u;
#if OXIL_GGML_HAS_SIGNS
      const uint s = uint(tg_signs[q >> 9u]);
#else
      const uint s = uint(kGgmlSignsIq2[q >> 9u]);
#endif
      return dl * (ggml_dot_grid4_signed(tg_lut[2u * idx], s & 0xFu, x_lo)
                 + ggml_dot_grid4_signed(tg_lut[2u * idx + 1u], s >> 4u, x_hi));
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 16
    case kGgmlTypeIQ2XXS: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 66ULL;
      const float d = ggml_ld_f16(blk);
      const uint aux1 = ggml_ld_u32(blk + 2u + ib32 * 8u + 4u);
      const float db = d * (0.5f + float(aux1 >> 28u)) * 0.25f;
      const uint idx = uint(blk[2u + ib32 * 8u + l]);
      const uint si = (aux1 >> (7u * l)) & 127u;
#if OXIL_GGML_HAS_SIGNS
      const uint s = uint(tg_signs[si]);
#else
      const uint s = uint(kGgmlSignsIq2[si]);
#endif
      return db * (ggml_dot_grid4_signed(tg_lut[2u * idx], s & 0xFu, x_lo)
                 + ggml_dot_grid4_signed(tg_lut[2u * idx + 1u], s >> 4u, x_hi));
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 19
    case kGgmlTypeIQ1S: {
      const device uint8_t* blk = row_ptr + ulong(sb) * 50ULL;
      const float d = ggml_ld_f16(blk);
      const uint qh = uint(ggml_ld_u16(blk + 34u + ib32 * 2u));
      const float dl = d * float(2u * ((qh >> 12u) & 7u) + 1u);
      const float delta = ((qh & 0x8000u) != 0u) ? -0.125f : 0.125f;
      const uint idx = uint(blk[2u + ib32 * 4u + l]) | (((qh >> (3u * l)) & 7u) << 8u);
      const uint packed = (tg_lut[idx >> 1u] >> ((idx & 1u) * 16u)) & 0xFFFFu;
      return ggml_dot_iq1_8(packed, dl, delta, x_lo, x_hi);
    }
#endif
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 29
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
      return ggml_dot_iq1_8(packed, dl, delta, x_lo, x_hi);
    }
#endif
    default: {
      float4 w_lo, w_hi;
      ggml_decode_8(ggml_type, row_ptr, b32, l, tg_lut, tg_signs, w_lo, w_hi);
      return dot(w_lo, x_lo) + dot(w_hi, x_hi);
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
