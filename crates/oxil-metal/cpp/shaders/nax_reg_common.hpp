#pragma once

#include <string>

namespace oxil::metal {

// Shared Apple10/11 (M5/M6) Metal 4.0 register-direct NAX primitives:
// - `MatmulLaneQuads` (`x`, `y`, strictly 32-bit `offset(uint e, uint runs)` for macOS 27.3+)
// - Cross-TG Split-K `nax_split_release` / self-resetting `nax_split_arrive_last` / `nax_split_sum`
// - Deadlock-free chained MoE `PENDING(0)/READY(1)/GIVEN_UP(2)` adoption helpers
// - Normal-range (FTZ-safe under `MTLMathModeFast`) row-major 4-element register decoders:
//   Q2 / Q3 / Q4 / Q5 / Q6 / Q8 / INT8-centered / FP8-E4M3 / MXFP4-E2M1
// - Boot-time layout oracle `oxil_nax_verify_lane_layout` (1 TG x 32 threads).
inline constexpr const char* kNaxRegCommonHeader = R"(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct MatmulLaneQuads {
  uint x;
  uint y;
  explicit MatmulLaneQuads(uint lane) {
    const uint qid = lane >> 2u;
    x = ((qid & 2u) | (lane & 1u)) << 2u;
    y = (qid & 4u) | ((lane >> 1u) & 3u);
  }
  // Strictly 32-bit uint arithmetic (macOS 27 shader validation erratum).
  inline uint2 offset(uint e, uint runs) const {
    const uint q = e >> 2u;
    const uint r = q / runs;
    const uint c = q - r * runs;
    return uint2(x + c * 16u + (e & 3u), y + r * 8u);
  }
};

inline float nax_reg_ld16(ushort v, bool is_f16) { return is_f16 ? float(as_type<half>(v)) : float(as_type<bfloat>(v)); }
inline ushort nax_reg_st16(float v, bool is_f16) { return is_f16 ? as_type<ushort>(half(v)) : as_type<ushort>(bfloat(v)); }
inline float nax_reg_ue8m0(uint8_t e) { return (e == 0u || e == 255u) ? 0.0f : as_type<float>(uint(e) << 23u); }
inline uint32_t nax_reg_ld_u32(const device uint8_t* p) {
  return ((ulong(p) & 3ULL) == 0ULL) ? *reinterpret_cast<const device uint32_t*>(p)
      : (uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u) | (uint32_t(p[3]) << 24u));
}
inline uint16_t nax_reg_ld_u16(const device uint8_t* p) {
  return ((ulong(p) & 1ULL) == 0ULL) ? *reinterpret_cast<const device uint16_t*>(p)
      : uint16_t(uint32_t(p[0]) | (uint32_t(p[1]) << 8u));
}
template <typename CT, typename V4>
inline void nax_ct_st4(thread CT& ct, uint e, V4 v) {
  ct[ushort(e + 0u)] = v[0]; ct[ushort(e + 1u)] = v[1]; ct[ushort(e + 2u)] = v[2]; ct[ushort(e + 3u)] = v[3];
}

// Normal-range FP16 integer pair extraction (`0x6400 == 1024.0h`, zero subnormals under MTLMathModeFast!).
inline float4 nax_reg_u2_to_f4_norm(uint32_t p02, uint32_t p13) {
  const half2 q02 = as_type<half2>(p02 | 0x64006400u) - half2(1024.0h);
  const half2 q13 = as_type<half2>(p13 | 0x64006400u) - half2(1024.0h);
  return float4(float(q02.x), float(q13.x), float(q02.y), float(q13.y));
}

// Normal-range BF16 4-nibble extraction (`0x4300 == 128.0bf`, zero subnormals!).
inline float4 nax_reg_q4_bf16_norm(uint32_t u16) {
  const uint32_t p02 = (u16 & 0x000Fu) | ((u16 & 0x0F00u) << 8u);
  const uint32_t p13 = ((u16 >> 4u) & 0x000Fu) | ((u16 & 0xF000u) << 4u);
  const bfloat2 q02 = as_type<bfloat2>(p02 | 0x43004300u) - bfloat2(128.0bf);
  const bfloat2 q13 = as_type<bfloat2>(p13 | 0x43004300u) - bfloat2(128.0bf);
  return float4(float(q02.x), float(q13.x), float(q02.y), float(q13.y));
}

// Normal-range row-major 4-element affine decoder for BITS in {2,3,4,5,6,8} (k0 % 4 == 0).
template <uint BITS>
inline half4 nax_reg_decode4_q(const device uint8_t* w_row, uint k0, float sc, float bi) {
  uint32_t p02, p13;
  if constexpr (BITS == 4u) {
    const uint32_t u = uint32_t(nax_reg_ld_u16(w_row + (ulong(k0) >> 1u)));
    p02 = (u & 0x000Fu) | ((u & 0x0F00u) << 8u);
    p13 = ((u >> 4u) & 0x000Fu) | ((u & 0xF000u) << 4u);
  } else if constexpr (BITS == 8u) {
    const uint32_t u = nax_reg_ld_u32(w_row + ulong(k0));
    p02 = (u & 0x00FFu) | (u & 0x00FF0000u);
    p13 = ((u >> 8u) & 0x00FFu) | ((u >> 8u) & 0x00FF0000u);
  } else if constexpr (BITS == 6u) {
    const device uint8_t* p = w_row + (ulong(k0) * 3ULL) / 4ULL;
    const uint32_t u = uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u);
    p02 = (u & 0x3Fu) | (((u >> 12u) & 0x3Fu) << 16u);
    p13 = ((u >> 6u) & 0x3Fu) | (((u >> 18u) & 0x3Fu) << 16u);
  } else if constexpr (BITS == 3u) {
    const device uint8_t* p = w_row + ((ulong(k0) * 3ULL) >> 3u);
    const uint32_t u = ((k0 & 4u) == 0u)
        ? (uint32_t(p[0]) | (uint32_t(p[1] & 0x0Fu) << 8u))
        : ((uint32_t(p[0]) >> 4u) | (uint32_t(p[1]) << 4u));
    p02 = (u & 7u) | ((u & 0x1C0u) << 10u);
    p13 = ((u >> 3u) & 7u) | ((u & 0xE00u) << 7u);
  } else if constexpr (BITS == 2u) {
    const uint32_t u = uint32_t(w_row[ulong(k0) >> 2u]);
    p02 = (u & 3u) | ((u & 0x30u) << 12u);
    p13 = ((u >> 2u) & 3u) | ((u & 0xC0u) << 10u);
  } else {
    const device uint8_t* p = w_row + ((ulong(k0) * 5ULL) >> 3u);
    const uint32_t u = ((k0 & 4u) == 0u)
        ? (uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2] & 0x0Fu) << 16u))
        : ((uint32_t(p[0]) >> 4u) | (uint32_t(p[1]) << 4u) | (uint32_t(p[2]) << 12u));
    p02 = (u & 31u) | (((u >> 10u) & 31u) << 16u);
    p13 = ((u >> 5u) & 31u) | (((u >> 15u) & 31u) << 16u);
  }
  return half4(fma(nax_reg_u2_to_f4_norm(p02, p13), sc, bi));
}

template <uint BITS>
inline char4 nax_reg_decode4_i8(const device uint8_t* w_row, uint k0) {
  if constexpr (BITS == 4u) {
    const uint32_t u = uint32_t(nax_reg_ld_u16(w_row + (ulong(k0) >> 1u)));
    return char4(int8_t(int(u & 0xFu) - 8), int8_t(int((u >> 4u) & 0xFu) - 8),
                 int8_t(int((u >> 8u) & 0xFu) - 8), int8_t(int((u >> 12u) & 0xFu) - 8));
  } else if constexpr (BITS == 8u) {
    return as_type<char4>(nax_reg_ld_u32(w_row + ulong(k0)) ^ 0x80808080u);
  } else {
    const device uint8_t* p = w_row + (ulong(k0) * 3ULL) / 4ULL;
    const uint32_t u = uint32_t(p[0]) | (uint32_t(p[1]) << 8u) | (uint32_t(p[2]) << 16u);
    return char4(int8_t(int(u & 0x3Fu) - 32), int8_t(int((u >> 6u) & 0x3Fu) - 32),
                 int8_t(int((u >> 12u) & 0x3Fu) - 32), int8_t(int((u >> 18u) & 0x3Fu) - 32));
  }
}

// Normal-range FP8 E4M3 -> FP16 x4 decoder (`0x2400 == 0.015625h`, zero subnormals!).
inline half4 nax_reg_decode4_fp8(const device uint8_t* w_row, uint k0, float sc) {
  const ushort4 u = ushort4(as_type<uchar4>(nax_reg_ld_u32(w_row + ulong(k0))));
  const ushort4 s = (u & 0x80u) << 8u, em = u & 0x7Fu;
  const half4 f_norm = as_type<half4>(s | ushort4((em + 64u) << 7u));
  const half4 f_sub = as_type<half4>(
      s | as_type<ushort4>(as_type<half4>(ushort4(0x2400u | (em << 7u))) - half4(0.015625h)));
  return half4(float4(select(select(f_norm, f_sub, em < 8u), half4(0.0h), em == 0x7Fu)) * sc);
}

// Branchless normal-range MXFP4 E2M1 -> FP16 x4 decoder (zero LUT, zero subnormals!).
inline half4 nax_reg_decode4_mxfp4(const device uint8_t* w_row, uint k0, float sc) {
  const uint16_t pk = nax_reg_ld_u16(w_row + (ulong(k0) >> 1u));
  const ushort4 n = ushort4(pk & 15u, (pk >> 4u) & 15u, (pk >> 8u) & 15u, (pk >> 12u) & 15u);
  const ushort4 s = (n & 8u) << 12u, m = n & 7u;
  const half4 hv = as_type<half4>(s | select(ushort4(0x3800u) + (m << 9u),
                                             select(ushort4(0u), ushort4(0x3800u), m == 1u), m < 2u));
  return half4(float4(hv) * sc);
}

inline void nax_split_release() {
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

inline bool nax_split_arrive_last(
    device atomic_uint* counters, uint tile_id, uint splits, uint tid, threadgroup uint& flag_s) {
  nax_split_release();
  if (tid == 0u) {
    const uint prev = atomic_fetch_add_explicit(&counters[tile_id], 1u, memory_order_relaxed);
    const bool last = (prev + 1u == splits);
    if (last) atomic_store_explicit(&counters[tile_id], 0u, memory_order_relaxed);
    flag_s = last ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (flag_s != 0u) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  return flag_s != 0u;
}

#pragma clang fp reassociate(off)
inline float nax_split_sum(
    const device coherent(device) float* partials, ulong tile_base, uint elem_off, uint tile_elems, uint splits) {
  float s = 0.0f;
  for (uint sp = 0u; sp < splits; ++sp) s += partials[tile_base + ulong(sp) * ulong(tile_elems) + ulong(elem_off)];
  return s;
}

// Deadlock-free chained MoE arrival/adoption (`state`: 0=PENDING, 1=READY, 2=GIVEN_UP).
inline bool nax_chained_p1_arrive(
    device atomic_uint* st_ptr, device atomic_uint* p1_done, uint p1_tiles, uint tid, threadgroup uint& ctrl_s) {
  nax_split_release();
  if (tid == 0u) {
    const uint prev = atomic_fetch_add_explicit(p1_done, 1u, memory_order_relaxed);
    ctrl_s = (prev + 1u == p1_tiles)
        ? ((atomic_exchange_explicit(st_ptr, 1u, memory_order_relaxed) == 2u) ? 2u : 1u) : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return ctrl_s == 2u;
}

inline bool nax_chained_p2_wait(
    device atomic_uint* st_ptr, uint spin_budget, uint tid, threadgroup uint& ctrl_s) {
  if (tid == 0u) {
    uint st = atomic_load_explicit(st_ptr, memory_order_relaxed);
    for (uint sp = 0u; st == 0u && sp < spin_budget; ++sp) st = atomic_load_explicit(st_ptr, memory_order_relaxed);
    while (st == 0u) {
      if (atomic_compare_exchange_weak_explicit(st_ptr, &st, 2u, memory_order_relaxed, memory_order_relaxed)) {
        st = 2u; break;
      }
    }
    ctrl_s = (st == 1u) ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return ctrl_s != 0u;
}
)";

inline constexpr const char* kNaxVerifyLaneLayoutBody = R"(
template <typename CT>
inline uint nax_verify_ct(thread CT& ct, MatmulLaneQuads lq, uint runs, uint exp_cap) {
  uint err = (uint(ct.get_capacity()) != exp_cap) ? 1u : 0u;
  for (uint e = 0u; e < uint(ct.get_capacity()); ++e) {
    if (!ct.is_valid_element(ushort(e))) { err |= 2u; continue; }
    auto ix = ct.get_multidimensional_index(ushort(e));
    const uint2 ex = lq.offset(e, runs);
    if (uint(ix[0]) != ex.x || uint(ix[1]) != ex.y) err |= 4u;
  }
  return err;
}

template <typename AT, typename BT, typename DT, int TM>
inline uint nax_verify_triple_layout(uint lane) {
  constexpr auto desc = matmul2d_descriptor(
      TM, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<AT, BT, DT>();
  auto ct_b = op.template get_right_input_cooperative_tensor<AT, BT, DT>();
  auto acc = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, DT>();
  const MatmulLaneQuads lq(lane);
  const uint exp_ca = uint(TM / 8) * 8u;
  const uint err = nax_verify_ct(ct_a, lq, 2u, exp_ca) |
                   (nax_verify_ct(ct_b, lq, 2u, 32u) << 3u) |
                   (nax_verify_ct(acc, lq, 2u, exp_ca) << 6u);
  return simd_or(err);
}

// Stage 1 boot oracle (Grid: {1,1,1}, TG: {32,1,1}): out[0] == 0 iff ALL triples match MatmulLaneQuads!
kernel void oxil_nax_verify_lane_layout(
    device uint* out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
  const uint e0 = nax_verify_triple_layout<bfloat, half, float, 16>(lane);
  const uint e1 = nax_verify_triple_layout<half, half, float, 16>(lane);
  const uint e2 = nax_verify_triple_layout<int8_t, int8_t, int32_t, 16>(lane);
  const uint e3 = nax_verify_triple_layout<bfloat, bfloat, float, 16>(lane);
  const uint e4 = nax_verify_triple_layout<bfloat, half, float, 8>(lane);
  if (lane == 0u) {
    out[0] = (e0 ? 1u : 0u) | (e1 ? 2u : 0u) | (e2 ? 4u : 0u) | (e3 ? 8u : 0u) | (e4 ? 16u : 0u);
    out[1] = e0; out[2] = e1; out[3] = e2;
  }
}
)";

inline std::string build_nax_verify_lane_layout_source() {
  return std::string(kNaxRegCommonHeader) + kNaxVerifyLaneLayoutBody;
}

}  // namespace oxil::metal
