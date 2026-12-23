#pragma once

#include <string>

namespace oxil::metal {

// Shared Metal 4.0 (Apple10/Apple11 M5/M6) NAX FlashAttention primitives:
// - MTLMathModeFast (-ffinite-math-only) safe: finite sentinel `-1e30f`, zero `isinf`/`isnan`,
//   zero FP16/FP32 subnormals (`diff >= -14.0f` for FP16 exp2, `dm >= -126.0f` for FP32 exp2).
// - Explicit `ushort(e)` cooperative-tensor indexing for macOS 27.3+ MSL 4.0 compatibility.
// - Standard `automatic` cooperative-tensor layout (macOS 26.2+ compatible, no `layout::linear`).
// - `OxilMatmulLaneQuads` (32-bit `uint` offsets), `OxilChunkScratch`, and normal-range register-direct
//   K/V unpack helpers for BF16 (`0`), TQ4 sym (`1`), and `q4_gs32_zpf16` asym (`2`).
inline std::string build_attn_nax_common_source() {
  return R"(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr float kNegSentinel = -1e30f;
constant constexpr float kNegCheck    = -1e29f;
constant constexpr float kLog2E       = 1.4426950408889634f;
constant constexpr float kLn2         = 0.6931471805599453f;
constant constexpr float kLazyHead    = 4.0f;
constant constexpr float kEGuard      = 15.0f;

inline half oxil_nax_exp2_h(float d) {
  return (d >= -14.0f) ? metal::fast::exp2(half(metal::min(d, 15.5f))) : half(0.0h);
}
inline float oxil_nax_exp2_f(float dm) {
  return (dm >= -126.0f) ? metal::fast::exp2(metal::min(dm, 0.0f)) : 0.0f;
}
inline float oxil_nax_sigmoid(float x) {
  const float e = metal::precise::exp(-metal::abs(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}
inline bfloat oxil_nax_out_st(
    float raw_val, const device bfloat* attn_gate, size_t off, uint has_attn_gate) {
  const bfloat base_b = bfloat(raw_val);
  return (has_attn_gate == 0u) ? base_b : bfloat(float(base_b) * oxil_nax_sigmoid(float(attn_gate[off])));
}
// Matches `univ_kv_head_bytes`: 0=BF16 (2*D), 1=TQ4 sym (D/2 + D/16), 2=q4_gs32_zpf16 (80B@128, 160B@256).
inline uint oxil_nax_kv_head_bytes(uint head_dim, uint kv_mode) {
  if (kv_mode == 0u) return head_dim * 2u;
  if (kv_mode == 1u) return (head_dim >> 1u) + (head_dim >> 5u) * 2u;
  return (((head_dim >> 1u) + (head_dim >> 5u) * 4u) + 15u) & ~15u;
}
inline uint oxil_nax_kv_slot(uint kp, uint kv_cap, uint is_sliding, bool pow2_slide, uint kv_mask) {
  return pow2_slide ? (kp & kv_mask) : ((is_sliding != 0u) ? (kp % kv_cap) : kp);
}

// 32-bit `uint` lane-quad coordinate metadata for `automatic` cooperative tensors (zero 64-bit reg bloat).
struct OxilMatmulLaneQuads {
  uint row_mask, peer_xor, num_rows, is_leader, fast_quad;
  uint rows[8], row_off[8];
};

template <typename CT>
inline OxilMatmulLaneQuads oxil_init_lane_quads(const thread CT& ct, uint lane, uint row_stride, uint tile_m) {
  OxilMatmulLaneQuads q;
  uint rmask = 0u;
#pragma unroll
  for (ushort e = 0; e < ct.get_capacity(); ++e) {
    if (ct.is_valid_element(ushort(e))) {
      const uint r = uint(ct.get_multidimensional_index(ushort(e))[1]);
      if (r < 32u) rmask |= (1u << r);
    }
  }
  uint px = 0u;
#pragma unroll
  for (ushort b = 1u; b <= 16u; b <<= 1u) {
    if (simd_all(simd_shuffle_xor(rmask, b) == rmask)) px |= uint(b);
  }
  uint nr = 0u, m = rmask;
  for (uint i = 0u; i < 8u; ++i) {
    if (m != 0u) { const uint r = ctz(m); q.rows[i] = r; q.row_off[i] = r * row_stride; m &= (m - 1u); nr += 1u; }
    else { q.rows[i] = 0u; q.row_off[i] = 0u; }
  }
  q.row_mask = rmask; q.peer_xor = px; q.num_rows = nr;
  q.is_leader = ((lane & px) == 0u) ? 1u : 0u;
  q.fast_quad = simd_all((m == 0u) && (nr > 0u) && (nr * (32u >> popcount(px)) == tile_m)) ? 1u : 0u;
  return q;
}

inline float oxil_quad_max(float v, thread const OxilMatmulLaneQuads& q) {
#pragma unroll
  for (ushort b = 1u; b <= 16u; b <<= 1u) if ((q.peer_xor & uint(b)) != 0u) v = metal::max(v, simd_shuffle_xor(v, b));
  return v;
}
inline float oxil_quad_sum(float v, thread const OxilMatmulLaneQuads& q) {
#pragma unroll
  for (ushort b = 1u; b <= 16u; b <<= 1u) if ((q.peer_xor & uint(b)) != 0u) v += simd_shuffle_xor(v, b);
  return v;
}

// Per-SG chunk metadata scratch for Page-per-SG NAX Prefill (1.0 KiB @ NSG=4, 2.0 KiB @ NSG=8).
template <uint NSG> struct OxilChunkScratch { float ref[NSG][32]; float lsum[NSG][32]; };

// Shared Page-per-SG lazy-ref FP16 exp2 softmax finalizing `s_ct` -> `P_sg[M_TILE * 32]` + `scratch`.
// Must be called TG-uniformly across all SGs with per-SG `sg_act` so TG barriers never deadlock!
template <uint M_TILE, uint NSG, typename QMatOp, typename QLType, typename KRType, typename SCT>
inline void oxil_nax_page_softmax(
    thread const QMatOp& op_qk, thread SCT& s_ct, float m_ref_r, uint sg, uint lane,
    threadgroup bfloat* P_sg, threadgroup OxilChunkScratch<NSG>& scratch, bool sg_act = true) {
  if (sg_act) {
    auto rmax_ct = op_qk.template get_row_reduction_destination_cooperative_tensor<QLType, KRType, float>();
    reduce_rows(s_ct, rmax_ct, reduction_operation::max, kNegSentinel);
    rmax_ct.store(tensor<threadgroup float, dextents<int, 1>, tensor_inline>(scratch.ref[sg], dextents<int, 1>{int(M_TILE)}, array<int, 1>{1}));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_act) {
    if (lane < M_TILE) {
      const float pmax = scratch.ref[sg][lane];
      const bool ph = (pmax > kNegCheck);
      const bool sh = ph && ((m_ref_r <= kNegCheck) || ((pmax - m_ref_r) > kEGuard));
      scratch.ref[sg][lane] = ph ? (sh ? (pmax - kLazyHead) : m_ref_r) : kNegSentinel;
    }
  } else if (lane < M_TILE) {
    scratch.ref[sg][lane] = kNegSentinel;
    scratch.lsum[sg][lane] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg_act) {
#pragma unroll
    for (ushort e = 0; e < s_ct.get_capacity(); ++e) {
      if (!s_ct.is_valid_element(ushort(e))) continue;
      const auto idx = s_ct.get_multidimensional_index(ushort(e));
      const uint r = uint(idx[1]), c = uint(idx[0]);
      const float pref = scratch.ref[sg][r];
      const half ph = (pref > kNegCheck) ? oxil_nax_exp2_h(s_ct[ushort(e)] - pref) : half(0.0h);
      s_ct[ushort(e)] = float(ph);
      P_sg[r * 32u + c] = bfloat(ph);
    }
    auto rsum_ct = op_qk.template get_row_reduction_destination_cooperative_tensor<QLType, KRType, float>();
    reduce_rows(s_ct, rsum_ct, reduction_operation::sum, 0.0f);
    rsum_ct.store(tensor<threadgroup float, dextents<int, 1>, tensor_inline>(scratch.lsum[sg], dextents<int, 1>{int(M_TILE)}, array<int, 1>{1}));
  }
}

// Normal-range unpack of 8 signed TQ4 nibbles [-8..+7] from 1 uint32 (zero FP16 subnormals!).
inline void oxil_nax_unpack_tq4_bf8(uint32_t w4, half sc_h, thread bfloat4& o0, thread bfloat4& o1) {
  const half2 n04 = as_type<half2>((w4 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  const half2 n15 = as_type<half2>(((w4 >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  const half2 n26 = as_type<half2>(((w4 >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  const half2 n37 = as_type<half2>(((w4 >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
  o0 = bfloat4(half4(n04.x, n15.x, n26.x, n37.x) * sc_h);
  o1 = bfloat4(half4(n04.y, n15.y, n26.y, n37.y) * sc_h);
}

// Normal-range unpack of 8 unsigned q4_gs32_zpf16 nibbles [0..15] from 1 uint32 (zero subnormals!).
inline void oxil_nax_unpack_q4asym_bf8(uint32_t w4, half2 sp, thread bfloat4& o0, thread bfloat4& o1) {
  const float sc = float(sp.x), bias = float(sp.y) * sc;
  const bfloat2 n04 = as_type<bfloat2>((w4 & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
  const bfloat2 n15 = as_type<bfloat2>(((w4 >> 4u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
  const bfloat2 n26 = as_type<bfloat2>(((w4 >> 8u)  & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
  const bfloat2 n37 = as_type<bfloat2>(((w4 >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
  o0 = bfloat4(fma(float4(n04.x, n15.x, n26.x, n37.x), sc, bias));
  o1 = bfloat4(fma(float4(n04.y, n15.y, n26.y, n37.y), sc, bias));
}

template <uint KV_MODE>
inline bfloat oxil_nax_ld_kv_elem(const device uint8_t* row_ptr, uint d, uint D) {
  if constexpr (KV_MODE == 0u) return reinterpret_cast<const device bfloat*>(row_ptr)[d];
  const uint blk = d >> 5u, off = d & 31u;
  const uint bv = uint(row_ptr[blk * 16u + (off >> 1u)]);
  const uint u = ((off & 1u) == 0u) ? (bv & 0xFu) : (bv >> 4u);
  if constexpr (KV_MODE == 1u) {
    return bfloat((as_type<half>(ushort(u | 0x6400u)) - 1032.0h) *
                  reinterpret_cast<const device half*>(row_ptr + (D >> 1u))[blk]);
  }
  const bfloat qb = as_type<bfloat>(ushort(u | 0x4300u)) - 128.0bf;
  const half2 sp = reinterpret_cast<const device half2*>(row_ptr + (D >> 1u))[blk];
  const float sc = float(sp.x);
  return bfloat(fma(float(qb), sc, float(sp.y) * sc));
}

template <uint KV_MODE, bool WHOLE_PAGE, typename CT>
inline void oxil_nax_fill_kv_ct(
    thread CT& ct, const device uint8_t* cache_h, uint kb, uint k_cnt, uint d_base, uint D,
    uint kv_cap, uint is_sliding, bool pow2_slide, uint kv_mask, uint kv_hb) {
#pragma unroll
  for (ushort e = 0; e < ct.get_capacity(); ++e) {
    if (!ct.is_valid_element(ushort(e))) continue;
    const auto idx = ct.get_multidimensional_index(ushort(e));
    const uint d_loc = uint(idx[0]), k_loc = uint(idx[1]);
    if (!WHOLE_PAGE && k_loc >= k_cnt) {
      ct[ushort(e)] = bfloat(0.0f);
    } else {
      const uint slot = oxil_nax_kv_slot(kb + k_loc, kv_cap, is_sliding, pow2_slide, kv_mask);
      ct[ushort(e)] = oxil_nax_ld_kv_elem<KV_MODE>(cache_h + size_t(slot) * size_t(kv_hb), d_base + d_loc, D);
    }
  }
}

inline void oxil_nax_stage_kv8(
    const device uint8_t* cache_h, uint kb, uint k_cnt, uint kr, uint d0, uint D,
    uint kv_cap, uint is_sliding, bool pow2_slide, uint kv_mask, uint kv_mode, uint kv_hb,
    threadgroup bfloat4* dst) {
  if (kr >= k_cnt) {
    dst[0] = bfloat4(bfloat(0.0f)); dst[1] = bfloat4(bfloat(0.0f));
    return;
  }
  const uint slot = oxil_nax_kv_slot(kb + kr, kv_cap, is_sliding, pow2_slide, kv_mask);
  const device uint8_t* ptr = cache_h + size_t(slot) * size_t(kv_hb);
  if (kv_mode == 0u) {
    const device bfloat4* sp = reinterpret_cast<const device bfloat4*>(ptr) + (d0 >> 2u);
    dst[0] = sp[0]; dst[1] = sp[1];
  } else if (kv_mode == 1u) {
    const uint blk = d0 >> 5u, off = d0 & 31u;
    const uint32_t w4 = reinterpret_cast<const device uint32_t*>(ptr + blk * 16u + (off >> 1u))[0];
    bfloat4 o0, o1;
    oxil_nax_unpack_tq4_bf8(w4, reinterpret_cast<const device half*>(ptr + (D >> 1u))[blk], o0, o1);
    dst[0] = o0; dst[1] = o1;
  } else {
    const uint blk = d0 >> 5u, off = d0 & 31u;
    const uint32_t w4 = reinterpret_cast<const device uint32_t*>(ptr + blk * 16u + (off >> 1u))[0];
    bfloat4 o0, o1;
    oxil_nax_unpack_q4asym_bf8(w4, reinterpret_cast<const device half2*>(ptr + (D >> 1u))[blk], o0, o1);
    dst[0] = o0; dst[1] = o1;
  }
}
)";
}

}  // namespace oxil::metal
