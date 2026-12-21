#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// Hardware `simdgroup_matrix` MMA-tiled Lightning Indexer scorer for Mistral 5 DSA prefill (`T >= 8`):
// Computes `score(t, j) = sum_{h=0..3} w[t, h] * max(0, dot(q[t, h], k_fp8[j]) * k_sc[j])`
// across `BM = 16` query tokens x `BN = 32` keys x `BK = 128` dims per TG:
// - 4x fewer DRAM loads of `idx_k_cache` than scalar `nt = 4`
// - 8x higher tensor-core FLOPS via `simdgroup_half8x8` (exact for FP8 E4M3 keys!)
// - Early causal-triangle exit skips 50% of all tiles during long-context prefill!
// - SRAM: `Ks[32][136] + Qs[16][136] + Cs[16][32] + meta` = 15.5 KB < 16 KB -> 2 TGs/core!
// Grid: {ceil(total_kv / 32), ceil(t_sub / 16), 1}, TG: {128, 1, 1}.
inline std::string build_mistral5_dsa_mma_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5DsaMmaParams {
  uint T;
  uint pos_start;
  uint total_kv;
  uint n_heads;
  uint head_dim;
  uint idx_heads;
  uint idx_dim;
  uint topk;
  uint kv_mode;
  uint use_sparse;
  float attn_scale;
  float idx_w_scale;
  float ln_eps;
  uint split_k;
  uint t_off;   // starting token index within [0, T) for sub-tiled scoring
  uint t_sub;   // number of tokens in this sub-tile (<= 64; 0 -> T)
};

kernel void oxil_m5_dsa_idx_scores_mma(
    const device ushort* q_idx [[buffer(0)]],        // [T, 4, 128] BF16
    const device float* w_idx [[buffer(1)]],         // [T, 4] FP32
    const device uint8_t* idx_k_cache [[buffer(2)]], // [cap, 132] (128B FP8 + 4B FP32 scale)
    device float* scores_out [[buffer(3)]],          // [t_sub, total_kv] FP32
    constant M5DsaMmaParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t_off = p.t_off;
  const uint t_sub = (p.t_sub != 0u) ? p.t_sub : p.T;
  const uint m0 = tgp.y * 16u;
  const uint j0 = tgp.x * 32u;
  if (m0 >= t_sub || j0 >= p.total_kv) return;
  const uint nt = metal::min(16u, t_sub - m0);
  const uint nj = metal::min(32u, p.total_kv - j0);

  // Entire 16x32 tile is strictly beyond causal horizon -> instant fill without reading Q or K!
  const uint max_causal_j = p.pos_start + t_off + m0 + nt - 1u;
  if (j0 > max_causal_j) {
    for (uint idx = tid; idx < 512u; idx += 128u) {
      const uint r = idx >> 5u;
      const uint c = idx & 31u;
      if (r < nt && c < nj) {
        scores_out[size_t(m0 + r) * size_t(p.total_kv) + size_t(j0 + c)] = -1e30f;
      }
    }
    return;
  }

  threadgroup half Ks[32][136];
  threadgroup half Qs[16][136];
  threadgroup float Cs[16][32];
  threadgroup float k_sc[32];
  threadgroup float ws[16][4];

  // Load 32 FP8 keys once into `Ks[32][128]` (exact in FP16 without pre-scaling -> zero overflow!).
  for (uint idx = tid; idx < 1024u; idx += 128u) {
    const uint c = idx >> 5u;
    const uint v4 = idx & 31u;
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&Ks[c][v4 << 2u]);
    if (c < nj) {
      const device uint8_t* krow = idx_k_cache + size_t(j0 + c) * 132u;
      const uchar4 kb = reinterpret_cast<const device uchar4*>(krow)[v4];
      *dst = m5_fp8_e4m3_h4(kb);
      if (v4 == 0u) {
        k_sc[c] = reinterpret_cast<const device float*>(krow + 128u)[0];
      }
    } else {
      *dst = half4(0.0h);
      if (v4 == 0u) k_sc[c] = 0.0f;
    }
  }
  if (tid < 64u) {
    const uint r = tid >> 2u;
    const uint h = tid & 3u;
    ws[r][h] = (r < nt) ? w_idx[size_t(t_off + m0 + r) * 4u + size_t(h)] : 0.0f;
  }

  const uint sg_m = (sg >> 1u) * 8u;
  const uint sg_n = (sg & 1u) * 16u;
  float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

  for (uint h = 0u; h < 4u; ++h) {
    for (uint idx = tid; idx < 512u; idx += 128u) {
      const uint r = idx >> 5u;
      const uint v4 = idx & 31u;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&Qs[r][v4 << 2u]);
      if (r < nt) {
        const device ushort4* qp = reinterpret_cast<const device ushort4*>(
            q_idx + (size_t(t_off + m0 + r) * 4u + size_t(h)) * 128u + size_t(v4 << 2u));
        const ushort4 u = *qp;
        *dst = half4(
            metal::clamp(m5_bf16_ld(u.x), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(u.y), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(u.z), -65504.0f, 65504.0f),
            metal::clamp(m5_bf16_ld(u.w), -65504.0f, 65504.0f));
      } else {
        *dst = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
    for (uint kk = 0u; kk < 128u; kk += 8u) {
      simdgroup_half8x8 ma, mb0, mb1;
      simdgroup_load(ma, &Qs[sg_m][kk], 136u);
      simdgroup_load(mb0, &Ks[sg_n][kk], 136u, ulong2(0), true);
      simdgroup_load(mb1, &Ks[sg_n + 8u][kk], 136u, ulong2(0), true);
      simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
      simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
    }
    simdgroup_store(acc0, &Cs[sg_m][sg_n], 32u);
    simdgroup_store(acc1, &Cs[sg_m][sg_n + 8u], 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      const uint i0 = tid;
      const uint r0 = i0 >> 5u, c0 = i0 & 31u;
      tot0 = fma(ws[r0][h], metal::max(0.0f, Cs[r0][c0] * k_sc[c0]), tot0);
      const uint i1 = tid + 128u;
      const uint r1 = i1 >> 5u, c1 = i1 & 31u;
      tot1 = fma(ws[r1][h], metal::max(0.0f, Cs[r1][c1] * k_sc[c1]), tot1);
      const uint i2 = tid + 256u;
      const uint r2 = i2 >> 5u, c2 = i2 & 31u;
      tot2 = fma(ws[r2][h], metal::max(0.0f, Cs[r2][c2] * k_sc[c2]), tot2);
      const uint i3 = tid + 384u;
      const uint r3 = i3 >> 5u, c3 = i3 & 31u;
      tot3 = fma(ws[r3][h], metal::max(0.0f, Cs[r3][c3] * k_sc[c3]), tot3);
    }
    if (h < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float vals[4] = {tot0, tot1, tot2, tot3};
#pragma unroll
  for (uint k = 0u; k < 4u; ++k) {
    const uint idx = tid + k * 128u;
    const uint r = idx >> 5u;
    const uint c = idx & 31u;
    if (r < nt && c < nj) {
      const uint j_glob = j0 + c;
      const uint causal_lim = p.pos_start + t_off + m0 + r;
      scores_out[size_t(m0 + r) * size_t(p.total_kv) + size_t(j_glob)] =
          (j_glob > causal_lim) ? -1e30f : vals[k];
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
