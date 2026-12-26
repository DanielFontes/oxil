#pragma once

#include "ggml_dequant.hpp"

#include <string>

namespace oxil::metal {

// Tier 2 (Apple10/Apple11 M5/M6, macOS 26.2+): Metal 4.0 MPP Neural Accelerators (`matmul2d`)
// Double-Buffered Flat Indirect Grouped M-Tile GGML MoE Prefill (`BM=64, BN=64, BK=32`, 20.8 KB SRAM).
// - Compile-time dead-stripped per `fixed_type` using constant-cache grids (`0 B` LUT SRAM).
// - True 1-barrier/K-step software pipeline overlapping BF16 `As` gather + GGML block unpack
//   directly into `threadgroup bfloat` tiles (`0` FP16 clamping loss!) with M5 NAX `matmul2d`.
// - `BM=64` (via `oxil_m5_moe_bucket_slots` `tile_bm = 64`) halves weight DRAM + dequant work vs MMA.
// - Indirect Grid: `{ceil(N / 64), n_tiles, 1}`, TG: `{128, 1, 1}`.
inline std::string build_mistral5_moe_ggml_grp_nax_source(int fixed_type = -1) {
  std::string src = build_ggml_dequant_source(fixed_type, /*use_const_lut=*/true);
  src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
  src += "using namespace mpp::tensor_ops;\n";
  src += R"(
struct M5MoeGrpParams {
  uint T;
  uint top_k;          // 10
  uint latent_dim;     // 768
  uint inter_dim;      // 4096
  float clamp_scale;   // 16.0
  float inv_clamp;     // 1/16.0
  uint num_experts;    // 512
  uint tile_bm;        // 64 (M5 NAX)
};

struct M5GgmlExpertPtrs {
  uint64_t w1;
  uint64_t w2;
  uint w1_type;
  uint w2_type;
};

constant constexpr uint kM5GgmlNaxLd32 = 40u;

inline void m5_ggml_nax_gather_as64_k32(
    const device bfloat* src,
    const threadgroup uint* batch_row,
    uint nb,
    uint src_cols,
    uint kb,
    uint tid,
    threadgroup bfloat* As) {
  const uint n_loads = ((nb + 7u) >> 3u) << 6u;
  for (uint idx = tid; idx < n_loads; idx += 128u) {
    const uint a_r = idx >> 3u;
    const uint a_c = (idx & 7u) << 2u;
    threadgroup bfloat4* dst =
        reinterpret_cast<threadgroup bfloat4*>(As + a_r * kM5GgmlNaxLd32 + a_c);
    *dst = (a_r < nb)
        ? *reinterpret_cast<const device bfloat4*>(
              src + ulong(batch_row[a_r]) * ulong(src_cols) + ulong(kb + a_c))
        : bfloat4(0.0bf);
  }
}

inline void m5_ggml_nax_unpack16_k32(
    uint ggml_type,
    const device uint8_t* base,
    ulong row_b,
    uint gn,
    uint N,
    uint kb,
    uint bq,
    uint r,
    threadgroup bfloat* Bs) {
  threadgroup bfloat4* dst =
      reinterpret_cast<threadgroup bfloat4*>(Bs + r * kM5GgmlNaxLd32 + (bq << 4u));
  if (gn >= N) {
    dst[0] = bfloat4(0.0bf);
    dst[1] = bfloat4(0.0bf);
    dst[2] = bfloat4(0.0bf);
    dst[3] = bfloat4(0.0bf);
    return;
  }
  const device uint8_t* w_row = base + ulong(gn) * row_b;
  const uint b32 = kb >> 5u;
  const uint l0 = bq << 1u;
  const threadgroup uint* tg_lut = nullptr;
  const threadgroup uchar* tg_signs = nullptr;
  float4 lo, hi;
  ggml_decode_8(ggml_type, w_row, b32, l0, tg_lut, tg_signs, lo, hi);
  dst[0] = bfloat4(lo);
  dst[1] = bfloat4(hi);
  ggml_decode_8(ggml_type, w_row, b32, l0 + 1u, tg_lut, tg_signs, lo, hi);
  dst[2] = bfloat4(lo);
  dst[3] = bfloat4(hi);
}

template <bool IS_W2>
inline void m5_moe_ggml_grp_nax_impl(
    const device bfloat* x_in,
    const device float* topk_weights,
    const device uint2* tile_descs,
    const device uint* sorted_slots,
    const device M5GgmlExpertPtrs* eptrs,
    device bfloat* y_out,
    constant M5MoeGrpParams& p,
    uint2 tgp,
    uint tid,
    threadgroup bfloat* As0,
    threadgroup bfloat* As1,
    threadgroup bfloat* Bs0,
    threadgroup bfloat* Bs1,
    threadgroup uint* batch_sl,
    threadgroup uint* batch_row,
    threadgroup float* batch_w) {
  const uint N = IS_W2 ? p.latent_dim : p.inter_dim;
  const uint K = IS_W2 ? p.inter_dim : p.latent_dim;
  const uint n0 = tgp.x * 64u;
  if (n0 >= N) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x;
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  if (nb == 0u) return;

  if (tid < 64u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_row[tid] = (tid < nb) ? (IS_W2 ? sl : (sl / p.top_k)) : 0u;
    if constexpr (IS_W2) batch_w[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const M5GgmlExpertPtrs ep = eptrs[eid];
  const uint gtype = IS_W2 ? ep.w2_type : ep.w1_type;
  const ulong row_b = ggml_row_bytes(gtype, K);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(IS_W2 ? ep.w2 : ep.w1);
  const uint b_r = tid >> 1u;
  const uint b_q = tid & 1u;
  const int n_rem = int(min(64u, N - n0));

  constexpr auto desc = matmul2d_descriptor(
      64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto ta0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      As0, dextents<int, 2>{32, int(nb)}, array<int, 2>{1, int(kM5GgmlNaxLd32)});
  auto ta1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      As1, dextents<int, 2>{32, int(nb)}, array<int, 2>{1, int(kM5GgmlNaxLd32)});
  auto tb0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      Bs0, dextents<int, 2>{32, n_rem}, array<int, 2>{1, int(kM5GgmlNaxLd32)});
  auto tb1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
      Bs1, dextents<int, 2>{32, n_rem}, array<int, 2>{1, int(kM5GgmlNaxLd32)});
  auto acc = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  if (K > 0u) {
    m5_ggml_nax_gather_as64_k32(x_in, batch_row, nb, K, 0u, tid, As0);
    m5_ggml_nax_unpack16_k32(gtype, base, row_b, n0 + b_r, N, 0u, b_q, b_r, Bs0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint buf = 0u;
  for (uint kb = 0u; kb < K; kb += 32u) {
    const uint kb_next = kb + 32u;
    if (kb_next < K) {
      threadgroup bfloat* nAs = (buf == 0u) ? As1 : As0;
      threadgroup bfloat* nBs = (buf == 0u) ? Bs1 : Bs0;
      m5_ggml_nax_gather_as64_k32(x_in, batch_row, nb, K, kb_next, tid, nAs);
      m5_ggml_nax_unpack16_k32(gtype, base, row_b, n0 + b_r, N, kb_next, b_q, b_r, nBs);
    }
    if (buf == 0u) op.run(ta0, tb0, acc);
    else op.run(ta1, tb1, acc);
    buf ^= 1u;
    if (kb_next < K) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint r = uint(idx[1]);
    const uint gn = n0 + uint(idx[0]);
    if (r < nb && gn < N) {
      const float v = IS_W2
          ? (acc[i] * batch_w[r])
          : m5_clamped_relu2(acc[i], p.clamp_scale, p.inv_clamp);
      y_out[ulong(batch_sl[r]) * ulong(N) + ulong(gn)] = bfloat(v);
    }
  }
}

kernel void oxil_m5_moe_w1_ggml_grp_nax(
    const device bfloat* latent_in [[buffer(0)]],
    const device uint2* tile_descs [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(3)]],
    device bfloat* mid_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat As0[64 * 40], As1[64 * 40], Bs0[64 * 40], Bs1[64 * 40];
  threadgroup uint batch_sl[64], batch_row[64];
  threadgroup float batch_w[1];
  m5_moe_ggml_grp_nax_impl<false>(
      latent_in, nullptr, tile_descs, sorted_slots, eptrs, mid_out, p, tgp, tid,
      As0, As1, Bs0, Bs1, batch_sl, batch_row, batch_w);
}

kernel void oxil_m5_moe_w2_ggml_grp_nax(
    const device bfloat* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(4)]],
    device bfloat* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat As0[64 * 40], As1[64 * 40], Bs0[64 * 40], Bs1[64 * 40];
  threadgroup uint batch_sl[64], batch_row[64];
  threadgroup float batch_w[64];
  m5_moe_ggml_grp_nax_impl<true>(
      mid_in, topk_weights, tile_descs, sorted_slots, eptrs, slot_out, p, tgp, tid,
      As0, As1, Bs0, Bs1, batch_sl, batch_row, batch_w);
}
)";
  return src;
}

}  // namespace oxil::metal
