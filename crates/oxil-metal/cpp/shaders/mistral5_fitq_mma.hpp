#pragma once

#include "mistral5_common.hpp"
#include "qwen4_fitq_common.hpp"

#include <string>

namespace oxil::metal {

// Flat Indirect `BM=32, BN=128, BK=64` Hardware `simdgroup_matrix` MMA Grouped Prefill FITQ / `oQh` v2
// (`t1p5..t6`) Shortcut Latent MoE kernels for Apple7..Apple9 (`T >= 16`, `K % 64 == 0`, `N % 128 == 0`):
// - Consumes `oxil_m5_moe_bucket_slots` `tile_descs[n_tiles]` (`tile_bm = 32`) -> ZERO empty-expert
//   TGs, ZERO hot-expert serial wave-tail stalls, and 2x fewer trellis weight decodes vs `BM=16`!
// - TG: `{256, 1, 1}` (`8 SGs = 2(M: 16) x 4(N: 32)`, 8 accs/SG = ZERO spill!):
//   * Threads `0..127` unpack `Bs[128][72]` via 2x-rate exact `half4(uchar4) - half4(128.0h)` (0 ULP!).
//   * Threads `128..255` load `As[32][72]` CONCURRENTLY and reduce exact FP32 `row_sum[32]` via
//     16-lane `simd_shuffle_xor` (ZERO atomics, ZERO extra barriers!) for exact `+ row_sum * (128 - CENTRE)`.
// - Union SRAM: `max(As[32][72] + Bs[128][72] = 22.5 KB, Cs[32][128] = 16 KB) = 22.5 KB < 32 KB`.
// - Indirect Grid: `{N / 128, n_tiles, 1}` (`ind_args[2]/[3]`), TG: `{256, 1, 1}`.
inline std::string build_mistral5_fitq_mma_source(bool is_mixed, int code) {
  std::string src = build_mistral5_preamble();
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

union M5FitqMmaSmem {
  struct {
    half As[32][72];
    half Bs[128][72];
  } ab;
  float Cs[32][128];
};

inline float m5_fitq_mma_bias_corr(uint code) {
  return (code >= 3u && code <= 6u) ? 0.0f : (128.0f - 126.35546875f);
}

template <int C>
inline void m5_fitq_mma_unpack_bs(
    const device uint32_t* w_exp, uint tr_base, uint k_tiles, uint kb, uint tid,
    threadgroup half (&Bs)[128][72]) {
  constexpr uint W = uint(fitq_tile_words<C>());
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
  // Exact 0-ULP FP16 subtraction: half-integers for C in 3..6, exact 128.0h for C in {0,1,2,7}
  // (compensated in FP32 epilogue by `+ row_sum[m] * (128.0f - 126.35546875f)`!).
  constexpr half kSub = (C >= 3 && C <= 6) ? half(fitq_centre_f32<C>()) : half(128.0h);
  const half4 ch = half4(kSub);
#pragma unroll
  for (uint lr = 0u; lr < 4u; ++lr) {
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&Bs[r_base + lr][c_base]);
#pragma unroll
    for (uint cq = 0u; cq < 4u; ++cq) {
      dst[cq] = half4(as_type<uchar4>(fitq_step_d<C>(fw, lr * 4u + cq))) - ch;
    }
  }
}

inline void m5_fitq_mma_unpack_bs_dispatch(
    uint code, const device uint32_t* w_exp, uint tr_base, uint k_tiles, uint kb, uint tid,
    threadgroup half (&Bs)[128][72]) {
#if M5_FITQ_MIXED == 0
  m5_fitq_mma_unpack_bs<M5_FITQ_CODE>(w_exp, tr_base, k_tiles, kb, tid, Bs);
#else
  switch (code) {
    case 0u: m5_fitq_mma_unpack_bs<0>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 1u: m5_fitq_mma_unpack_bs<1>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 2u: m5_fitq_mma_unpack_bs<2>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 3u: m5_fitq_mma_unpack_bs<3>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 4u: m5_fitq_mma_unpack_bs<4>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 5u: m5_fitq_mma_unpack_bs<5>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    case 6u: m5_fitq_mma_unpack_bs<6>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
    default: m5_fitq_mma_unpack_bs<7>(w_exp, tr_base, k_tiles, kb, tid, Bs); break;
  }
#endif
}

// Executed by threads `128..255` (`ltid = tid - 128`, 8 half-warps x 16 lanes) CONCURRENTLY with `Bs` unpack!
// Coalesced 128B row loads into `As[32][72]` + exact 16-lane `simd_shuffle_xor` `row_sum[32]` reduction.
inline void m5_fitq_mma_load_as32_sum(
    const device half4* x_h4, const threadgroup uint* batch_row,
    uint nb, uint x_stride_v4, uint kb, uint ltid,
    threadgroup half (&As)[32][72], threadgroup float* row_sum) {
  const uint hw_id = ltid >> 4u;
  const uint hl = ltid & 15u;
  const uint r_pad = (nb + 7u) & ~7u;
  const uint kb_v4 = kb >> 2u;
  for (uint r = hw_id; r < r_pad; r += 8u) {
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&As[r][hl << 2u]);
    if (r < nb) {
      const half4 hv = x_h4[size_t(batch_row[r]) * size_t(x_stride_v4) + size_t(kb_v4 + hl)];
      *dst = hv;
      float s = (float(hv.x) + float(hv.y)) + (float(hv.z) + float(hv.w));
      s += simd_shuffle_xor(s, 8u);
      s += simd_shuffle_xor(s, 4u);
      s += simd_shuffle_xor(s, 2u);
      s += simd_shuffle_xor(s, 1u);
      if (hl == 0u) row_sum[r] += s;
    } else {
      *dst = half4(0.0h);
    }
  }
}

// Flat Indirect BM=32 Grouped MMA FITQ W1 (`768 -> 4096`) + rscale + FWHT-128 + osign + clamped_relu2(16.0).
// Indirect Grid: `{inter_dim / 128, n_tiles, 1}` (`ind_args[2]` off 32), TG: `{256, 1, 1}`.
kernel void oxil_m5_fitq_moe_w1_mma(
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
  const uint sg_m = (sg >> 2u) * 16u;
  const uint sg_n = (sg & 3u) * 32u;
  const bool has_lo = (sg_m < nb);
  const bool has_hi = (sg_m + 8u < nb);
  const uint c_loc = lane * 4u;
  const float4 rs4 = float4(
      rs_exp[c_loc + 0u], rs_exp[c_loc + 1u], rs_exp[c_loc + 2u], rs_exp[c_loc + 3u]);

  alignas(16) threadgroup M5FitqMmaSmem smem;
  threadgroup uint batch_sl[32];
  threadgroup uint batch_row[32];
  threadgroup float row_sum[32];
  if (tid < 32u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_row[tid] = (tid < nb) ? ((p.x_slot_div > 1u) ? (sl / p.x_slot_div) : sl) : 0u;
    row_sum[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint kb = 0u; kb < p.K; kb += 64u) {
    if (tid < 128u) {
      m5_fitq_mma_unpack_bs_dispatch(ep.w1_code, w_exp, tr_base, k_tiles, kb, tid, smem.ab.Bs);
    } else {
      m5_fitq_mma_load_as32_sum(x_rot, batch_row, nb, x_stride_v4, kb, tid - 128u, smem.ab.As, row_sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_lo) {
#pragma unroll
      for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_half8x8 ma0, mb0, mb1, mb2, mb3;
        simdgroup_load(ma0, &smem.ab.As[sg_m][kk], 72u);
        simdgroup_load(mb0, &smem.ab.Bs[sg_n + 0u][kk], 72u, ulong2(0), true);
        simdgroup_load(mb1, &smem.ab.Bs[sg_n + 8u][kk], 72u, ulong2(0), true);
        simdgroup_load(mb2, &smem.ab.Bs[sg_n + 16u][kk], 72u, ulong2(0), true);
        simdgroup_load(mb3, &smem.ab.Bs[sg_n + 24u][kk], 72u, ulong2(0), true);
        simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
        simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
        simdgroup_multiply_accumulate(a02, ma0, mb2, a02);
        simdgroup_multiply_accumulate(a03, ma0, mb3, a03);
        if (has_hi) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &smem.ab.As[sg_m + 8u][kk], 72u);
          simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
          simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
          simdgroup_multiply_accumulate(a12, ma1, mb2, a12);
          simdgroup_multiply_accumulate(a13, ma1, mb3, a13);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (has_lo) {
    simdgroup_store(a00, &smem.Cs[sg_m][sg_n + 0u], 128u);
    simdgroup_store(a01, &smem.Cs[sg_m][sg_n + 8u], 128u);
    simdgroup_store(a02, &smem.Cs[sg_m][sg_n + 16u], 128u);
    simdgroup_store(a03, &smem.Cs[sg_m][sg_n + 24u], 128u);
    if (has_hi) {
      simdgroup_store(a10, &smem.Cs[sg_m + 8u][sg_n + 0u], 128u);
      simdgroup_store(a11, &smem.Cs[sg_m + 8u][sg_n + 8u], 128u);
      simdgroup_store(a12, &smem.Cs[sg_m + 8u][sg_n + 16u], 128u);
      simdgroup_store(a13, &smem.Cs[sg_m + 8u][sg_n + 24u], 128u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float bcorr = m5_fitq_mma_bias_corr(ep.w1_code);
  for (uint m = sg; m < nb; m += 8u) {
    const uint sl = batch_sl[m];
    const float corr = row_sum[m] * bcorr;
    float v0 = (smem.Cs[m][c_loc + 0u] + corr) * rs4.x;
    float v1 = (smem.Cs[m][c_loc + 1u] + corr) * rs4.y;
    float v2 = (smem.Cs[m][c_loc + 2u] + corr) * rs4.z;
    float v3 = (smem.Cs[m][c_loc + 3u] + corr) * rs4.w;
    fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
    fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
    device ushort* dst = mid_out + size_t(sl) * size_t(p.N) + size_t(blk_row0 + c_loc);
    dst[0] = m5_bf16_st(m5_clamped_relu2(v0, p.clamp_scale, p.inv_clamp));
    dst[1] = m5_bf16_st(m5_clamped_relu2(v1, p.clamp_scale, p.inv_clamp));
    dst[2] = m5_bf16_st(m5_clamped_relu2(v2, p.clamp_scale, p.inv_clamp));
    dst[3] = m5_bf16_st(m5_clamped_relu2(v3, p.clamp_scale, p.inv_clamp));
  }
}

// Flat Indirect BM=32 Grouped MMA FITQ W2 (`4096 -> 768`) + rscale + FWHT-128 + osign + `* topk_weights`.
// Indirect Grid: `{latent_dim / 128, n_tiles, 1}` (`ind_args[3]` off 48), TG: `{256, 1, 1}`.
kernel void oxil_m5_fitq_moe_w2_mma(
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
  const uint sg_m = (sg >> 2u) * 16u;
  const uint sg_n = (sg & 3u) * 32u;
  const bool has_lo = (sg_m < nb);
  const bool has_hi = (sg_m + 8u < nb);
  const uint c_loc = lane * 4u;
  const float4 rs4 = float4(
      rs_exp[c_loc + 0u], rs_exp[c_loc + 1u], rs_exp[c_loc + 2u], rs_exp[c_loc + 3u]);

  alignas(16) threadgroup M5FitqMmaSmem smem;
  threadgroup uint batch_sl[32];
  threadgroup float batch_w[32];
  threadgroup float row_sum[32];
  if (tid < 32u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_w[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
    row_sum[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint kb = 0u; kb < p.K; kb += 64u) {
    if (tid < 128u) {
      m5_fitq_mma_unpack_bs_dispatch(ep.w2_code, w_exp, tr_base, k_tiles, kb, tid, smem.ab.Bs);
    } else {
      m5_fitq_mma_load_as32_sum(x_rot, batch_sl, nb, x_stride_v4, kb, tid - 128u, smem.ab.As, row_sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_lo) {
#pragma unroll
      for (uint kk = 0u; kk < 64u; kk += 8u) {
        simdgroup_half8x8 ma0, mb0, mb1, mb2, mb3;
        simdgroup_load(ma0, &smem.ab.As[sg_m][kk], 72u);
        simdgroup_load(mb0, &smem.ab.Bs[sg_n + 0u][kk], 72u, ulong2(0), true);
        simdgroup_load(mb1, &smem.ab.Bs[sg_n + 8u][kk], 72u, ulong2(0), true);
        simdgroup_load(mb2, &smem.ab.Bs[sg_n + 16u][kk], 72u, ulong2(0), true);
        simdgroup_load(mb3, &smem.ab.Bs[sg_n + 24u][kk], 72u, ulong2(0), true);
        simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
        simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
        simdgroup_multiply_accumulate(a02, ma0, mb2, a02);
        simdgroup_multiply_accumulate(a03, ma0, mb3, a03);
        if (has_hi) {
          simdgroup_half8x8 ma1;
          simdgroup_load(ma1, &smem.ab.As[sg_m + 8u][kk], 72u);
          simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
          simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
          simdgroup_multiply_accumulate(a12, ma1, mb2, a12);
          simdgroup_multiply_accumulate(a13, ma1, mb3, a13);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (has_lo) {
    simdgroup_store(a00, &smem.Cs[sg_m][sg_n + 0u], 128u);
    simdgroup_store(a01, &smem.Cs[sg_m][sg_n + 8u], 128u);
    simdgroup_store(a02, &smem.Cs[sg_m][sg_n + 16u], 128u);
    simdgroup_store(a03, &smem.Cs[sg_m][sg_n + 24u], 128u);
    if (has_hi) {
      simdgroup_store(a10, &smem.Cs[sg_m + 8u][sg_n + 0u], 128u);
      simdgroup_store(a11, &smem.Cs[sg_m + 8u][sg_n + 8u], 128u);
      simdgroup_store(a12, &smem.Cs[sg_m + 8u][sg_n + 16u], 128u);
      simdgroup_store(a13, &smem.Cs[sg_m + 8u][sg_n + 24u], 128u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float bcorr = m5_fitq_mma_bias_corr(ep.w2_code);
  for (uint m = sg; m < nb; m += 8u) {
    const uint sl = batch_sl[m];
    const float corr = row_sum[m] * bcorr;
    float v0 = (smem.Cs[m][c_loc + 0u] + corr) * rs4.x;
    float v1 = (smem.Cs[m][c_loc + 1u] + corr) * rs4.y;
    float v2 = (smem.Cs[m][c_loc + 2u] + corr) * rs4.z;
    float v3 = (smem.Cs[m][c_loc + 3u] + corr) * rs4.w;
    fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
    fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
    const float rw = batch_w[m];
    device ushort* dst = slot_out + size_t(sl) * size_t(p.N) + size_t(blk_row0 + c_loc);
    dst[0] = m5_bf16_st(v0 * rw); dst[1] = m5_bf16_st(v1 * rw);
    dst[2] = m5_bf16_st(v2 * rw); dst[3] = m5_bf16_st(v3 * rw);
  }
}
)";
  return src;
}

}  // namespace oxil::metal
