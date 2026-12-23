#pragma once

#include "mistral5_common.hpp"
#include "qwen4_fitq_common.hpp"

#include <string>

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP Neural Accelerators (`matmul2d`)
// Flat Indirect `BM=64` M-Tile Grouped Prefill FITQ / `oQh` v2 (`t1p5..t6`) Shortcut Latent MoE (`T >= 16`).
// - Consumes `oxil_m5_moe_bucket_slots` `tile_descs[n_tiles]` (`BM=64`) -> ZERO hot-expert serial
//   wave-tail stalls AND 2x fewer trellis decodes / weight reads vs `BM=32`!
// - Bank-conflict-free `NAX_LD = 72` stride on BOTH `As[64*72]` and `Bs[128*72]` (27.0 KB <= 32 KB!).
// - 2x-rate exact 0-ULP FP16 `half4(uchar4) - half4(128.0h)` unpack for ALL codes (`t1p5..t3`
//   compensated in FP32 epilogue via `+ row_sum[m] * (128.0f - 126.35546875f)` -> ZERO FP32 unpack!).
// - Indirect Grid: `{N / 128, n_tiles, 1}`, TG: `{128, 1, 1}`.
inline std::string build_mistral5_fitq_nax_source(bool is_mixed, int code) {
  std::string src = build_mistral5_preamble();
  src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
  src += "using namespace mpp::tensor_ops;\n";
  src += build_qwen4_fitq_common_header();
  src += "#define M5_FITQ_MIXED " + std::string(is_mixed ? "1" : "0") + "\n";
  src += "#define M5_FITQ_CODE " + std::to_string(code) + "\n";
  src += R"(
struct M5FitqExpertPtrs {
  uint64_t w1_words, w1_rscale, w1_isign, w1_osign;
  uint64_t w2_words, w2_rscale, w2_isign, w2_osign;
  uint32_t w1_code, w1_rot_in, w2_code, w2_rot_in;
};

struct M5FitqExecParams {
  uint K, N, split_k, x_is_f32;
  float clamp_scale, inv_clamp;
  uint x_slot_div, pad0;
};

constant constexpr uint kM5NaxFitqLd = 40u;

union M5FitqNaxSmem {
  struct {
    half As[2][64 * 40];
    half Bs[2][128 * 40];
  } ab;
  float Cs[32][128];
};

inline float m5_fitq_nax_bias_corr(uint code) {
  return (code >= 3u && code <= 6u) ? 0.0f : (128.0f - 126.35546875f);
}

// Executed by `tid < 64` (8 row-tiles x 4 qgroups x 2 k-tiles = 64 threads) CONCURRENTLY with As load!
template <int C>
inline void m5_fitq_nax_unpack_bs32(
    const device uint32_t* w_exp, uint tr_base, uint k_tiles, uint kb, uint ltid,
    threadgroup half* Bs) {
  constexpr uint W = uint(fitq_tile_words<C>());
  const uint kt_loc = ltid & 1u;
  const uint g = (ltid >> 1u) & 3u;
  const uint rt = ltid >> 3u;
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
  constexpr half kSub = (C >= 3 && C <= 6) ? half(fitq_centre_f32<C>()) : half(128.0h);
  const half4 ch = half4(kSub);
#pragma unroll
  for (uint lr = 0u; lr < 4u; ++lr) {
    threadgroup half4* dst =
        reinterpret_cast<threadgroup half4*>(Bs + (r_base + lr) * kM5NaxFitqLd + c_base);
#pragma unroll
    for (uint cq = 0u; cq < 4u; ++cq) {
      dst[cq] = half4(as_type<uchar4>(fitq_step_d<C>(fw, lr * 4u + cq))) - ch;
    }
  }
}

inline void m5_fitq_nax_unpack_bs32_dispatch(
    uint code, const device uint32_t* w_exp, uint tr_base, uint k_tiles, uint kb, uint ltid,
    threadgroup half* Bs) {
#if M5_FITQ_MIXED == 0
  m5_fitq_nax_unpack_bs32<M5_FITQ_CODE>(w_exp, tr_base, k_tiles, kb, ltid, Bs);
#else
  switch (code) {
    case 0u: m5_fitq_nax_unpack_bs32<0>(w_exp, tr_base, k_tiles, kb, ltid, Bs); break;
    case 1u: m5_fitq_nax_unpack_bs32<1>(w_exp, tr_base, k_tiles, kb, ltid, Bs); break;
    case 2u: m5_fitq_nax_unpack_bs32<2>(w_exp, tr_base, k_tiles, kb, ltid, Bs); break;
    case 3u: m5_fitq_nax_unpack_bs32<3>(w_exp, tr_base, k_tiles, kb, ltid, Bs); break;
    case 4u: m5_fitq_nax_unpack_bs32<4>(w_exp, tr_base, k_tiles, kb, ltid, Bs); break;
    case 5u: m5_fitq_nax_unpack_bs32<5>(w_exp, tr_base, k_tiles, kb, ltid, Bs); break;
    case 6u: m5_fitq_nax_unpack_bs32<6>(w_exp, tr_base, k_tiles, kb, ltid, Bs); break;
    default: m5_fitq_nax_unpack_bs32<7>(w_exp, tr_base, k_tiles, kb, ltid, Bs); break;
  }
#endif
}

// Executed by `tid >= 64` (`ltid = tid - 64`, 8 x 8-lane groups) CONCURRENTLY with Bs unpack!
inline void m5_fitq_nax_load_as64_k32(
    const device half4* x_h4, const threadgroup uint* batch_row,
    uint nb, uint x_stride_v4, uint kb, uint ltid,
    threadgroup half* As, threadgroup float* row_sum) {
  const uint g_id = ltid >> 3u;   // 0..7
  const uint gl = ltid & 7u;      // 0..7 (8 x half4 = 32 halves)
  const uint r_pad = (nb + 7u) & ~7u;
  const uint kb_v4 = kb >> 2u;
  for (uint r = g_id; r < r_pad; r += 8u) {
    threadgroup half4* dst =
        reinterpret_cast<threadgroup half4*>(As + r * kM5NaxFitqLd + (gl << 2u));
    if (r < nb) {
      const half4 hv = x_h4[size_t(batch_row[r]) * size_t(x_stride_v4) + size_t(kb_v4 + gl)];
      *dst = hv;
      float s = (float(hv.x) + float(hv.y)) + (float(hv.z) + float(hv.w));
      s += simd_shuffle_xor(s, 4u);
      s += simd_shuffle_xor(s, 2u);
      s += simd_shuffle_xor(s, 1u);
      if (gl == 0u) row_sum[r] += s;
    } else {
      *dst = half4(0.0h);
    }
  }
}

// Flat Indirect BM=64 Grouped NAX FITQ W1 (`768 -> 4096`) + rscale + FWHT-128 + osign + clamped_relu2(16.0).
// Indirect Grid: `{inter_dim / 128, n_tiles, 1}` (`ind_args[2]` off 32), TG: `{128, 1, 1}`.
kernel void oxil_m5_fitq_moe_w1_nax(
    const device half4* x_rot [[buffer(0)]],
    const device uint2* tile_descs [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(3)]],
    device ushort* mid_out [[buffer(4)]],
    constant M5FitqExecParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk_row0 = tgp.x * 128u;
  if (blk_row0 >= p.N) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x;
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  if (nb == 0u) return;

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
  threadgroup uint batch_sl[64];
  threadgroup uint batch_row[64];
  threadgroup float row_sum[64];
  if (tid < 64u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_row[tid] = (tid < nb) ? ((p.x_slot_div > 1u) ? (sl / p.x_slot_div) : sl) : 0u;
    row_sum[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(
      64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto ta0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.As[0], dextents<int, 2>{32, int(nb)}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto ta1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.As[1], dextents<int, 2>{32, int(nb)}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto tb0_0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs[0], dextents<int, 2>{32, 64}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto tb1_0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs[0] + 64u * kM5NaxFitqLd, dextents<int, 2>{32, 64}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto tb0_1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs[1], dextents<int, 2>{32, 64}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto tb1_1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs[1] + 64u * kM5NaxFitqLd, dextents<int, 2>{32, 64}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb0_0), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb1_0), float>();
#pragma unroll
  for (ushort i = 0; i < acc0.get_capacity(); ++i) {
    if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
  }
#pragma unroll
  for (ushort i = 0; i < acc1.get_capacity(); ++i) {
    if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
  }

  if (p.K > 0u) {
    if (tid < 64u) m5_fitq_nax_unpack_bs32_dispatch(ep.w1_code, w_exp, tr_base, k_tiles, 0u, tid, smem.ab.Bs[0]);
    else m5_fitq_nax_load_as64_k32(x_rot, batch_row, nb, x_stride_v4, 0u, tid - 64u, smem.ab.As[0], row_sum);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint buf = 0u;
  for (uint kb = 0u; kb < p.K; kb += 32u) {
    const uint kb_next = kb + 32u;
    if (kb_next < p.K) {
      const uint nb_i = buf ^ 1u;
      if (tid < 64u) m5_fitq_nax_unpack_bs32_dispatch(ep.w1_code, w_exp, tr_base, k_tiles, kb_next, tid, smem.ab.Bs[nb_i]);
      else m5_fitq_nax_load_as64_k32(x_rot, batch_row, nb, x_stride_v4, kb_next, tid - 64u, smem.ab.As[nb_i], row_sum);
    }
    if (buf == 0u) { op.run(ta0, tb0_0, acc0); op.run(ta0, tb1_0, acc1); }
    else { op.run(ta1, tb0_1, acc0); op.run(ta1, tb1_1, acc1); }
    buf ^= 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float bcorr = m5_fitq_nax_bias_corr(ep.w1_code);
  const uint n_passes = (nb > 32u) ? 2u : 1u;
  for (uint ep_i = 0u; ep_i < n_passes; ++ep_i) {
    const uint r_lo = ep_i * 32u;
    const uint r_hi = metal::min(nb, r_lo + 32u);
#pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
      if (!acc0.is_valid_element(i)) continue;
      auto idx = acc0.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r >= r_lo && r < r_hi && c < 64u) smem.Cs[r - r_lo][c] = acc0[i];
    }
#pragma unroll
    for (ushort i = 0; i < acc1.get_capacity(); ++i) {
      if (!acc1.is_valid_element(i)) continue;
      auto idx = acc1.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r >= r_lo && r < r_hi && c < 64u) smem.Cs[r - r_lo][64u + c] = acc1[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = r_lo + sg; m < r_hi; m += 4u) {
      const uint sl = batch_sl[m];
      const uint lm = m - r_lo;
      const float corr = row_sum[m] * bcorr;
      float v0 = (smem.Cs[lm][c_loc + 0u] + corr) * rs4.x;
      float v1 = (smem.Cs[lm][c_loc + 1u] + corr) * rs4.y;
      float v2 = (smem.Cs[lm][c_loc + 2u] + corr) * rs4.z;
      float v3 = (smem.Cs[lm][c_loc + 3u] + corr) * rs4.w;
      fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
      fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
      device ushort* dst = mid_out + size_t(sl) * size_t(p.N) + size_t(blk_row0 + c_loc);
      dst[0] = m5_bf16_st(m5_clamped_relu2(v0, p.clamp_scale, p.inv_clamp));
      dst[1] = m5_bf16_st(m5_clamped_relu2(v1, p.clamp_scale, p.inv_clamp));
      dst[2] = m5_bf16_st(m5_clamped_relu2(v2, p.clamp_scale, p.inv_clamp));
      dst[3] = m5_bf16_st(m5_clamped_relu2(v3, p.clamp_scale, p.inv_clamp));
    }
    if (ep_i + 1u < n_passes) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Flat Indirect BM=64 Grouped NAX FITQ W2 (`4096 -> 768`) + rscale + FWHT-128 + osign + `* topk_weights`.
// Indirect Grid: `{latent_dim / 128, n_tiles, 1}` (`ind_args[3]` off 48), TG: `{128, 1, 1}`.
kernel void oxil_m5_fitq_moe_w2_nax(
    const device half4* x_rot [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(4)]],
    device ushort* slot_out [[buffer(5)]],
    constant M5FitqExecParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk_row0 = tgp.x * 128u;
  if (blk_row0 >= p.N) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x;
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  if (nb == 0u) return;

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
  threadgroup uint batch_sl[64];
  threadgroup float batch_w[64];
  threadgroup float row_sum[64];
  if (tid < 64u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_w[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
    row_sum[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(
      64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto ta0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.As[0], dextents<int, 2>{32, int(nb)}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto ta1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.As[1], dextents<int, 2>{32, int(nb)}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto tb0_0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs[0], dextents<int, 2>{32, 64}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto tb1_0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs[0] + 64u * kM5NaxFitqLd, dextents<int, 2>{32, 64}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto tb0_1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs[1], dextents<int, 2>{32, 64}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto tb1_1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
      smem.ab.Bs[1] + 64u * kM5NaxFitqLd, dextents<int, 2>{32, 64}, array<int, 2>{1, int(kM5NaxFitqLd)});
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb0_0), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb1_0), float>();
#pragma unroll
  for (ushort i = 0; i < acc0.get_capacity(); ++i) {
    if (acc0.is_valid_element(i)) acc0[i] = 0.0f;
  }
#pragma unroll
  for (ushort i = 0; i < acc1.get_capacity(); ++i) {
    if (acc1.is_valid_element(i)) acc1[i] = 0.0f;
  }

  if (p.K > 0u) {
    if (tid < 64u) m5_fitq_nax_unpack_bs32_dispatch(ep.w2_code, w_exp, tr_base, k_tiles, 0u, tid, smem.ab.Bs[0]);
    else m5_fitq_nax_load_as64_k32(x_rot, batch_sl, nb, x_stride_v4, 0u, tid - 64u, smem.ab.As[0], row_sum);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint buf = 0u;
  for (uint kb = 0u; kb < p.K; kb += 32u) {
    const uint kb_next = kb + 32u;
    if (kb_next < p.K) {
      const uint nb_i = buf ^ 1u;
      if (tid < 64u) m5_fitq_nax_unpack_bs32_dispatch(ep.w2_code, w_exp, tr_base, k_tiles, kb_next, tid, smem.ab.Bs[nb_i]);
      else m5_fitq_nax_load_as64_k32(x_rot, batch_sl, nb, x_stride_v4, kb_next, tid - 64u, smem.ab.As[nb_i], row_sum);
    }
    if (buf == 0u) { op.run(ta0, tb0_0, acc0); op.run(ta0, tb1_0, acc1); }
    else { op.run(ta1, tb0_1, acc0); op.run(ta1, tb1_1, acc1); }
    buf ^= 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float bcorr = m5_fitq_nax_bias_corr(ep.w2_code);
  const uint n_passes = (nb > 32u) ? 2u : 1u;
  for (uint ep_i = 0u; ep_i < n_passes; ++ep_i) {
    const uint r_lo = ep_i * 32u;
    const uint r_hi = metal::min(nb, r_lo + 32u);
#pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
      if (!acc0.is_valid_element(i)) continue;
      auto idx = acc0.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r >= r_lo && r < r_hi && c < 64u) smem.Cs[r - r_lo][c] = acc0[i];
    }
#pragma unroll
    for (ushort i = 0; i < acc1.get_capacity(); ++i) {
      if (!acc1.is_valid_element(i)) continue;
      auto idx = acc1.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r >= r_lo && r < r_hi && c < 64u) smem.Cs[r - r_lo][64u + c] = acc1[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = r_lo + sg; m < r_hi; m += 4u) {
      const uint sl = batch_sl[m];
      const uint lm = m - r_lo;
      const float corr = row_sum[m] * bcorr;
      float v0 = (smem.Cs[lm][c_loc + 0u] + corr) * rs4.x;
      float v1 = (smem.Cs[lm][c_loc + 1u] + corr) * rs4.y;
      float v2 = (smem.Cs[lm][c_loc + 2u] + corr) * rs4.z;
      float v3 = (smem.Cs[lm][c_loc + 3u] + corr) * rs4.w;
      fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
      fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
      const float rw = batch_w[m];
      device ushort* dst = slot_out + size_t(sl) * size_t(p.N) + size_t(blk_row0 + c_loc);
      dst[0] = m5_bf16_st(v0 * rw); dst[1] = m5_bf16_st(v1 * rw);
      dst[2] = m5_bf16_st(v2 * rw); dst[3] = m5_bf16_st(v3 * rw);
    }
    if (ep_i + 1u < n_passes) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)";
  return src;
}

}  // namespace oxil::metal
