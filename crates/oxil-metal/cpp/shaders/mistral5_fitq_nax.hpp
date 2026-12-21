#pragma once

#include "mistral5_common.hpp"
#include "qwen4_fitq_common.hpp"

#include <string>

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP Neural Accelerators (`matmul2d`)
// Grouped Prefill FITQ / `oQh` v2 (`t2..t6`) Shortcut Latent MoE kernels for Mistral 5 (`T >= 16`).
// - Tile: BM=32 slots/expert (2x fewer expert DRAM passes at T=1024!), BN=128 (exact FWHT-128 match
//   via two `matmul2d_descriptor(32, 64, 64)` hardware ops on `Bs[0..63]` & `Bs[64..127]`), BK=64.
// - Union SRAM: `max(As[32*64] + Bs[128*64] = 20 KB, Cs[32][128] = 16 KB) = 20 KB < 32 KB`.
// - Indirect Grid: `{N / 128, n_act, 1}`, TG: `{128, 1, 1}` (ZERO empty-expert threadgroups!).
inline std::string build_mistral5_fitq_nax_source(bool is_mixed, int code) {
  std::string src = build_mistral5_preamble();
  src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
  src += "using namespace mpp::tensor_ops;\n";
  src += build_qwen4_fitq_common_header();
  src += "#define M5_FITQ_MIXED " + std::string(is_mixed ? "1" : "0") + "\n";
  src += "#define M5_FITQ_CODE " + std::to_string(code) + "\n";
  src += R"(
struct M5FitqExpertPtrs {
  uint64_t w1_words;
  uint64_t w1_rscale;
  uint64_t w1_isign;
  uint64_t w1_osign;
  uint64_t w2_words;
  uint64_t w2_rscale;
  uint64_t w2_isign;
  uint64_t w2_osign;
  uint32_t w1_code;
  uint32_t w1_rot_in;
  uint32_t w2_code;
  uint32_t w2_rot_in;
};

struct M5FitqExecParams {
  uint K;
  uint N;
  uint split_k;
  uint x_is_f32;
  float clamp_scale;
  float inv_clamp;
  uint x_slot_div;
  uint pad0;
};

union M5FitqNaxSmem {
  struct {
    half As[32 * 64];
    half Bs[128 * 64];
  } ab;
  float Cs[32][128];
};

template <int C>
inline void m5_fitq_nax_unpack_bs(
    const device uint32_t* w_exp, uint tr_base, uint k_tiles, uint kb, uint tid,
    threadgroup half* Bs) {
  constexpr uint W = uint(fitq_tile_words<C>());
  constexpr float CENTRE = fitq_centre_f32<C>();
  const uint kt_loc = tid & 3u;
  const uint g = (tid >> 2u) & 3u;
  const uint rt = tid >> 4u;
  const uint k_tile = (kb >> 4u) + kt_loc;
  const uint cg = k_tile >> 5u;
  const uint tile_off = cg << 5u;
  const uint gw = metal::min(32u, k_tiles - tile_off);
  const uint tc = k_tile & 31u;
  const device uint4* grp_u4 = reinterpret_cast<const device uint4*>(
      w_exp + (size_t(tr_base + rt) * size_t(k_tiles) + size_t(tile_off)) * size_t(W));
  FitqGroupWords fw;
  fitq_load_group_words<C>(grp_u4, gw, tc, g, fw);
  const uint r_base = (rt << 4u) + (g << 2u);
  const uint c_base = kt_loc << 4u;
  const float4 cv = float4(CENTRE);
#pragma unroll
  for (uint lr = 0u; lr < 4u; ++lr) {
    threadgroup half4* dst =
        reinterpret_cast<threadgroup half4*>(Bs + (r_base + lr) * 64u + c_base);
#pragma unroll
    for (uint cq = 0u; cq < 4u; ++cq) {
      dst[cq] = half4(float4(as_type<uchar4>(fitq_step_d<C>(fw, lr * 4u + cq))) - cv);
    }
  }
}

inline void m5_fitq_nax_unpack_bs_dispatch(
    uint code, const device uint32_t* w_exp, uint tr_base, uint k_tiles, uint kb, uint tid,
    threadgroup half* Bs) {
#if M5_FITQ_MIXED == 0
  m5_fitq_nax_unpack_bs<M5_FITQ_CODE>(w_exp, tr_base, k_tiles, kb, tid, Bs);
#else
  switch (code) {
    case 0u: m5_fitq_nax_unpack_bs<0>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 1u: m5_fitq_nax_unpack_bs<1>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 2u: m5_fitq_nax_unpack_bs<2>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 3u: m5_fitq_nax_unpack_bs<3>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 4u: m5_fitq_nax_unpack_bs<4>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 5u: m5_fitq_nax_unpack_bs<5>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 6u: m5_fitq_nax_unpack_bs<6>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    default: m5_fitq_nax_unpack_bs<7>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
  }
#endif
}

inline void m5_fitq_nax_load_as32(
    const device half4* x_h4, const threadgroup uint* batch_sl,
    uint nb, uint x_stride_v4, uint kb, uint x_slot_div, uint tid,
    threadgroup half* As) {
  for (uint idx = tid; idx < 512u; idx += 128u) {
    const uint a_r = idx >> 4u;
    const uint a_c = (idx & 15u) << 2u;
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(As + a_r * 64u + a_c);
    if (a_r < nb) {
      const uint sl = batch_sl[a_r];
      const uint xr = (x_slot_div > 1u) ? (sl / x_slot_div) : sl;
      *dst = x_h4[size_t(xr) * size_t(x_stride_v4) + size_t((kb + a_c) >> 2u)];
    } else {
      *dst = half4(0.0h);
    }
  }
}

// Grouped NAX FITQ W1 (`768 -> 4096`) + rscale + FWHT-128 + osign + clamped_relu2(16.0).
// Indirect Grid: `{inter_dim / 128, n_act, 1}`, TG: `{128, 1, 1}`.
kernel void oxil_m5_fitq_moe_w1_nax(
    const device half4* x_rot [[buffer(0)]],
    const device uint* active_eids [[buffer(1)]],
    const device uint* active_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(4)]],
    device ushort* mid_out [[buffer(5)]],
    constant M5FitqExecParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk_row0 = tgp.x * 128u;
  if (blk_row0 >= p.N) return;
  const uint uidx = tgp.y;
  const uint eid = active_eids[uidx];
  const uint s0 = active_offsets[uidx];
  const uint s1 = active_offsets[uidx + 1u];
  if (s0 >= s1) return;

  const M5FitqExpertPtrs ep = eptrs[eid];
  const device uint32_t* w_exp = reinterpret_cast<const device uint32_t*>(ep.w1_words);
  const device float* rs_exp = reinterpret_cast<const device float*>(ep.w1_rscale) + size_t(blk_row0);
  const device uint32_t* os_exp = reinterpret_cast<const device uint32_t*>(ep.w1_osign);
  const uint k_tiles = p.K >> 4u;
  const uint x_stride_v4 = p.K >> 2u;
  const uint tr_base = blk_row0 >> 4u;
  const uint c_loc = lane * 4u;
  const float4 rs4 = float4(
      rs_exp[c_loc + 0u], rs_exp[c_loc + 1u], rs_exp[c_loc + 2u], rs_exp[c_loc + 3u]);

  alignas(16) threadgroup M5FitqNaxSmem smem;
  threadgroup uint batch_sl[32];

  constexpr auto desc = matmul2d_descriptor(
      32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tb0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs, dextents<int, 2>{64, 64}, array<int, 2>{1, 64});
  auto tb1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs + 64u * 64u, dextents<int, 2>{64, 64}, array<int, 2>{1, 64});

  for (uint b = s0; b < s1; b += 32u) {
    const uint nb = metal::min(32u, s1 - b);
    if (tid < 32u) batch_sl[tid] = (tid < nb) ? sorted_slots[b + tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ta = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        smem.ab.As, dextents<int, 2>{64, int(nb)}, array<int, 2>{1, 64});
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb0), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb1), float>();
#pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
      if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }
#pragma unroll
    for (ushort i = 0; i < acc1.get_capacity(); ++i) {
      if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }

    for (uint kb = 0u; kb < p.K; kb += 64u) {
      m5_fitq_nax_load_as32(x_rot, batch_sl, nb, x_stride_v4, kb, p.x_slot_div, tid, smem.ab.As);
      m5_fitq_nax_unpack_bs_dispatch(ep.w1_code, w_exp, tr_base, k_tiles, kb, tid, smem.ab.Bs);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(ta, tb0, acc0);
      op.run(ta, tb1, acc1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
      if (!acc0.is_valid_element(i)) continue;
      auto idx = acc0.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < nb && c < 64u) smem.Cs[r][c] = acc0[i];
    }
#pragma unroll
    for (ushort i = 0; i < acc1.get_capacity(); ++i) {
      if (!acc1.is_valid_element(i)) continue;
      auto idx = acc1.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < nb && c < 64u) smem.Cs[r][64u + c] = acc1[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = sg; m < nb; m += 4u) {
      const uint sl = batch_sl[m];
      float v0 = smem.Cs[m][c_loc + 0u] * rs4.x;
      float v1 = smem.Cs[m][c_loc + 1u] * rs4.y;
      float v2 = smem.Cs[m][c_loc + 2u] * rs4.z;
      float v3 = smem.Cs[m][c_loc + 3u] * rs4.w;
      fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
      fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
      device ushort* dst = mid_out + size_t(sl) * size_t(p.N) + size_t(blk_row0 + c_loc);
      dst[0] = m5_bf16_st(m5_clamped_relu2(v0, p.clamp_scale, p.inv_clamp));
      dst[1] = m5_bf16_st(m5_clamped_relu2(v1, p.clamp_scale, p.inv_clamp));
      dst[2] = m5_bf16_st(m5_clamped_relu2(v2, p.clamp_scale, p.inv_clamp));
      dst[3] = m5_bf16_st(m5_clamped_relu2(v3, p.clamp_scale, p.inv_clamp));
    }
    if (b + 32u < s1) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Grouped NAX FITQ W2 (`4096 -> 768`) + rscale + FWHT-128 + osign + `* topk_weights` -> BF16 slot_out.
// Indirect Grid: `{latent_dim / 128, n_act, 1}`, TG: `{128, 1, 1}`.
kernel void oxil_m5_fitq_moe_w2_nax(
    const device half4* x_rot [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* active_eids [[buffer(2)]],
    const device uint* active_offsets [[buffer(3)]],
    const device uint* sorted_slots [[buffer(4)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(5)]],
    device ushort* slot_out [[buffer(6)]],
    constant M5FitqExecParams& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk_row0 = tgp.x * 128u;
  if (blk_row0 >= p.N || tgp.z != 0u) return;
  const uint uidx = tgp.y;
  const uint eid = active_eids[uidx];
  const uint s0 = active_offsets[uidx];
  const uint s1 = active_offsets[uidx + 1u];
  if (s0 >= s1) return;

  const M5FitqExpertPtrs ep = eptrs[eid];
  const device uint32_t* w_exp = reinterpret_cast<const device uint32_t*>(ep.w2_words);
  const device float* rs_exp = reinterpret_cast<const device float*>(ep.w2_rscale) + size_t(blk_row0);
  const device uint32_t* os_exp = reinterpret_cast<const device uint32_t*>(ep.w2_osign);
  const uint k_tiles = p.K >> 4u;
  const uint x_stride_v4 = p.K >> 2u;
  const uint tr_base = blk_row0 >> 4u;
  const uint c_loc = lane * 4u;
  const float4 rs4 = float4(
      rs_exp[c_loc + 0u], rs_exp[c_loc + 1u], rs_exp[c_loc + 2u], rs_exp[c_loc + 3u]);

  alignas(16) threadgroup M5FitqNaxSmem smem;
  threadgroup uint batch_sl[32];

  constexpr auto desc = matmul2d_descriptor(
      32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto tb0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs, dextents<int, 2>{64, 64}, array<int, 2>{1, 64});
  auto tb1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs + 64u * 64u, dextents<int, 2>{64, 64}, array<int, 2>{1, 64});

  for (uint b = s0; b < s1; b += 32u) {
    const uint nb = metal::min(32u, s1 - b);
    if (tid < 32u) batch_sl[tid] = (tid < nb) ? sorted_slots[b + tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto ta = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        smem.ab.As, dextents<int, 2>{64, int(nb)}, array<int, 2>{1, 64});
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb0), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb1), float>();
#pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
      if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
    }
#pragma unroll
    for (ushort i = 0; i < acc1.get_capacity(); ++i) {
      if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
    }

    for (uint kb = 0u; kb < p.K; kb += 64u) {
      m5_fitq_nax_load_as32(x_rot, batch_sl, nb, x_stride_v4, kb, 1u, tid, smem.ab.As);
      m5_fitq_nax_unpack_bs_dispatch(ep.w2_code, w_exp, tr_base, k_tiles, kb, tid, smem.ab.Bs);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(ta, tb0, acc0);
      op.run(ta, tb1, acc1);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
      if (!acc0.is_valid_element(i)) continue;
      auto idx = acc0.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < nb && c < 64u) smem.Cs[r][c] = acc0[i];
    }
#pragma unroll
    for (ushort i = 0; i < acc1.get_capacity(); ++i) {
      if (!acc1.is_valid_element(i)) continue;
      auto idx = acc1.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < nb && c < 64u) smem.Cs[r][64u + c] = acc1[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = sg; m < nb; m += 4u) {
      const uint sl = batch_sl[m];
      float v0 = smem.Cs[m][c_loc + 0u] * rs4.x;
      float v1 = smem.Cs[m][c_loc + 1u] * rs4.y;
      float v2 = smem.Cs[m][c_loc + 2u] * rs4.z;
      float v3 = smem.Cs[m][c_loc + 3u] * rs4.w;
      fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
      fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
      const float rw = topk_weights[sl];
      device ushort* dst = slot_out + size_t(sl) * size_t(p.N) + size_t(blk_row0 + c_loc);
      dst[0] = m5_bf16_st(v0 * rw);
      dst[1] = m5_bf16_st(v1 * rw);
      dst[2] = m5_bf16_st(v2 * rw);
      dst[3] = m5_bf16_st(v3 * rw);
    }
    if (b + 32u < s1) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)";
  return src;
}

}  // namespace oxil::metal
