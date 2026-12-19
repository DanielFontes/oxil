#pragma once

#include "mistral5_common.hpp"
#include "qwen4_fitq_common.hpp"

#include <string>

namespace oxil::metal {

// Clean-room Apache-2.0 Direct Metal 4 FITQ / `oQh` v2 (`t2..t6`) Shortcut Latent MoE decode shaders
// for Mistral 5 (`w1: 768 -> 4096, rot_in=256`, `w2: 4096 -> 768, rot_in=4096`, `rot_out=128`):
// - Exact 16 KB XOR-swizzled bank-conflict-free FWHT input rotation writing native `half4`
//   (11-bit mantissa -> 8x more precise than BF16, 2x less L1/L2 traffic than FP32, safe in-place
//   on BF16 `L.ws2` for prefill, and directly feeds hardware `simdgroup_matrix` MMA prefill!).
// - Dedicated lean `MAX_CHUNK=1` (`T==1`) and `MAX_CHUNK=2` (`T=2..15`) kernels using the EXACT
//   same `split_k=1` reduction tree for `128/128` 0-ULP bit-exact MTP speculative parity!
// - 16-lane half-warp fast path for `w1` (`K=768 -> 48 tiles = 3x16` -> 100% SIMD lane utilization,
//   2x fewer loop iterations, zero idle lanes on the trailing 16-tile column group!).

inline std::string build_mistral5_fitq_rot_source() {
  std::string src = build_mistral5_preamble();
  src += build_qwen4_fitq_common_header();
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

struct M5FitqRotParams {
  uint M;            // T * top_k (or T when shared_isign != 0)
  uint K;            // 768 (w1) or 4096 (w2)
  uint top_k_div;    // top_k for per-expert w1 (src is [T, K]), 0 for w2 or shared_isign
  uint is_w2;        // 0 = use w1_isign/w1_rot_in, 1 = use w2_isign/w2_rot_in
  uint out_is_f32;   // reserved (always writes clamped FP16 half4!)
  uint shared_isign; // 1 = all experts share eptrs[0].w1_isign/w1_rot_in -> rotate T rows once!
};

inline half4 m5_fitq_pack_h4(float v0, float v1, float v2, float v3) {
  return half4(
      metal::clamp(v0, -65504.0f, 65504.0f),
      metal::clamp(v1, -65504.0f, 65504.0f),
      metal::clamp(v2, -65504.0f, 65504.0f),
      metal::clamp(v3, -65504.0f, 65504.0f));
}

// Rotates `src` BF16 -> `dst` FP16 `half4` (supports `src == dst` in-place since both are 2B/elem!).
// Exact 16,384-byte XOR-swizzled SRAM (`smem[4096]`) fits 2 TGs/core with ZERO bank conflicts!
// Grid: {1, M, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_fitq_rot_pairs(
    const device ushort* src [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(2)]],
    device half* dst_h [[buffer(3)]],
    constant M5FitqRotParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pid = tgp.y;
  if (pid >= p.M) return;
  const uint K = p.K;
  const uint src_row = (p.top_k_div > 0u) ? (pid / p.top_k_div) : pid;
  const uint eid = (p.shared_isign != 0u) ? 0u : topk_ids[pid];
  const M5FitqExpertPtrs ep = eptrs[eid];
  const uint rot_in = (p.is_w2 != 0u) ? ep.w2_rot_in : ep.w1_rot_in;
  const device uint32_t* isign = reinterpret_cast<const device uint32_t*>(
      (p.is_w2 != 0u) ? ep.w2_isign : ep.w1_isign);
  const device ushort* x_row = src + size_t(src_row) * size_t(K);
  device half* out_h = dst_h + size_t(pid) * size_t(K);

  if (rot_in <= 128u) {
    for (uint chunk = sg * 128u; chunk < K; chunk += 1024u) {
      const uint c_base = chunk + lane * 4u;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (c_base < K) {
        const float4 xv = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x_row + c_base));
        v0 = xv.x; v1 = xv.y; v2 = xv.z; v3 = xv.w;
        if (rot_in > 1u) fitq_apply_sign4(isign, size_t(c_base), v0, v1, v2, v3);
      }
      fitq_fwht_simd_v4_dyn(int(rot_in), v0, v1, v2, v3, lane);
      if (c_base < K) {
        *reinterpret_cast<device half4*>(out_h + c_base) = m5_fitq_pack_h4(v0, v1, v2, v3);
      }
    }
    return;
  }

  threadgroup float smem[4096];  // Exact 16 KB (2 TGs/core on Apple Silicon!)
  const uint G = rot_in >> 7u;   // 2, 4, 8, 16, or 32
  const float inv_sqrt = metal::rsqrt(float(rot_in));
  const uint subs_per_sg = 32u / G;
  const uint n_blocks = K / rot_in;
  const uint sub_in_sg = lane / G;
  const uint k_idx = lane & (G - 1u);

  for (uint blk = 0u; blk < n_blocks; ++blk) {
    const uint blk_off = blk * rot_in;
    for (uint g_idx = sg; g_idx < G; g_idx += 8u) {
      const uint col_base = blk_off + g_idx * 128u + lane * 4u;
      const float4 xv = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(x_row + col_base));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      fitq_apply_sign4(isign, size_t(col_base), v0, v1, v2, v3);
      fitq_fwht_simd_v4<128, false>(v0, v1, v2, v3, lane);
      const uint sw = g_idx & 31u;
      const uint base_s = g_idx << 7u;
      const uint sub0 = lane * 4u;
      smem[base_s | ((sub0 + 0u) ^ sw)] = v0;
      smem[base_s | ((sub0 + 1u) ^ sw)] = v1;
      smem[base_s | ((sub0 + 2u) ^ sw)] = v2;
      smem[base_s | ((sub0 + 3u) ^ sw)] = v3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint sub_base = sg * subs_per_sg; sub_base < 128u; sub_base += 8u * subs_per_sg) {
      const uint sub = sub_base + sub_in_sg;
      const uint s_idx = (k_idx << 7u) | (sub ^ (k_idx & 31u));
      smem[s_idx] = fitq_fwht_simd_g(smem[s_idx], G, lane) * inv_sqrt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid * 4u; i < rot_in; i += 1024u) {
      const uint g_idx = i >> 7u;
      const uint sub = i & 127u;
      const uint sw = g_idx & 31u;
      const uint base_s = g_idx << 7u;
      const float v0 = smem[base_s | ((sub + 0u) ^ sw)];
      const float v1 = smem[base_s | ((sub + 1u) ^ sw)];
      const float v2 = smem[base_s | ((sub + 2u) ^ sw)];
      const float v3 = smem[base_s | ((sub + 3u) ^ sw)];
      *reinterpret_cast<device half4*>(out_h + blk_off + i) = m5_fitq_pack_h4(v0, v1, v2, v3);
    }
    if (blk + 1u < n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct M5FitqEpilogueParams {
  uint latent_dim;
  uint top_k;
  uint split_k;
  uint pad0;
};

// Kept for backward compatibility if split_k > 1 is ever requested.
kernel void oxil_m5_fitq_w2_splitk_epilogue(
    const device float* splitk_buf [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(3)]],
    device ushort* routed_out [[buffer(4)]],
    constant M5FitqEpilogueParams& p [[buffer(5)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk_row0 = tgp * 128u;
  if (blk_row0 >= p.latent_dim) return;
  const uint c_loc = lane * 4u;
  const uint row_off = blk_row0 + c_loc;

  threadgroup float sm[16][128];
  if (sg < p.top_k) {
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (uint s = 0u; s < p.split_k; ++s) {
      const size_t base = (size_t(sg) * size_t(p.split_k) + size_t(s)) * size_t(p.latent_dim) + size_t(row_off);
      const float4 pv = *reinterpret_cast<const device float4*>(splitk_buf + base);
      v0 += pv.x; v1 += pv.y; v2 += pv.z; v3 += pv.w;
    }
    fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
    const M5FitqExpertPtrs ep = eptrs[topk_ids[sg]];
    const device uint32_t* osign = reinterpret_cast<const device uint32_t*>(ep.w2_osign);
    fitq_apply_sign4(osign, size_t(row_off), v0, v1, v2, v3);
    const float rw = topk_weights[sg];
    sm[sg][c_loc + 0u] = m5_bf16_round(v0 * rw);
    sm[sg][c_loc + 1u] = m5_bf16_round(v1 * rw);
    sm[sg][c_loc + 2u] = m5_bf16_round(v2 * rw);
    sm[sg][c_loc + 3u] = m5_bf16_round(v3 * rw);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
      a0 += sm[k][c_loc + 0u];
      a1 += sm[k][c_loc + 1u];
      a2 += sm[k][c_loc + 2u];
      a3 += sm[k][c_loc + 3u];
    }
    routed_out[row_off + 0u] = m5_bf16_st(a0);
    routed_out[row_off + 1u] = m5_bf16_st(a1);
    routed_out[row_off + 2u] = m5_bf16_st(a2);
    routed_out[row_off + 3u] = m5_bf16_st(a3);
  }
}
)";
  return src;
}

// Specialized (`IS_MIXED=0, CODE=0..6`) OR mixed-code (`IS_MIXED=1`) FITQ MoE decode `w1` & `w2`.
// `MAX_CHUNK = 1` for `T == 1` (minimum register footprint, peak occupancy) or `2` for `T = 2..15`.
inline std::string build_mistral5_fitq_moe_exec_source(bool is_mixed, int code, int max_chunk) {
  std::string src = build_mistral5_preamble();
  src += build_qwen4_fitq_common_header();
  src += "#define M5_FITQ_MIXED " + std::string(is_mixed ? "1" : "0") + "\n";
  src += "#define M5_FITQ_CODE " + std::to_string(code) + "\n";
  src += "#define M5_FITQ_MAX_CHUNK " + std::to_string(max_chunk) + "\n";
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

// 32-lane full-warp dot for `k_tiles % 32 == 0` (e.g. `w2` K=4096 -> 256 tiles = 8 full groups).
template <int C>
inline void m5_fitq_qg_1(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint cg0, uint cg1,
    const device half4* x_h4, size_t x_stride_v4, uint r0, uint lane,
    const device float* rs_row, threadgroup float* smem_tok, uint loc_base) {
  constexpr uint W = uint(fitq_tile_words<C>());
  constexpr float CENTRE = fitq_centre_f32<C>();
  const size_t tr_base = size_t(tr) * size_t(k_tiles) * size_t(W);
  const size_t x_base0 = size_t(r0) * x_stride_v4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint cg = cg0; cg < cg1; ++cg) {
    const uint tile_off = cg << 5u;
    const uint gw = metal::min(32u, k_tiles - tile_off);
    if (lane < gw) {
      const device uint4* grp_u4 =
          reinterpret_cast<const device uint4*>(w_exp + tr_base + size_t(tile_off) * size_t(W));
      FitqGroupWords fw;
      fitq_load_group_words<C>(grp_u4, gw, lane, g, fw);
      const size_t t_v4 = x_base0 + size_t(tile_off + lane) * 4u;
      float xs0 = 0.0f;
#pragma unroll
      for (uint cq = 0u; cq < 4u; ++cq) {
        const float4 xv = float4(x_h4[t_v4 + size_t(cq)]);
        xs0 += (xv.x + xv.y) + (xv.z + xv.w);
        a0 += metal::dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, cq))), xv);
        a1 += metal::dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 4u + cq))), xv);
        a2 += metal::dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 8u + cq))), xv);
        a3 += metal::dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 12u + cq))), xv);
      }
      const float bias = xs0 * CENTRE;
      a0 -= bias; a1 -= bias; a2 -= bias; a3 -= bias;
    }
  }
  const float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
  if (lane == 0u) {
    smem_tok[loc_base + 0u] = s0 * rs_row[0];
    smem_tok[loc_base + 1u] = s1 * rs_row[1];
    smem_tok[loc_base + 2u] = s2 * rs_row[2];
    smem_tok[loc_base + 3u] = s3 * rs_row[3];
  }
}

template <int C>
inline void m5_fitq_qg_2(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint cg0, uint cg1,
    const device half4* x_h4, size_t x_stride_v4, uint r0, uint r1, uint lane,
    const device float* rs_row, threadgroup float* sm0, threadgroup float* sm1, uint loc_base) {
  constexpr uint W = uint(fitq_tile_words<C>());
  constexpr float CENTRE = fitq_centre_f32<C>();
  const size_t tr_base = size_t(tr) * size_t(k_tiles) * size_t(W);
  const size_t x_base0 = size_t(r0) * x_stride_v4;
  const size_t x_base1 = size_t(r1) * x_stride_v4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  for (uint cg = cg0; cg < cg1; ++cg) {
    const uint tile_off = cg << 5u;
    const uint gw = metal::min(32u, k_tiles - tile_off);
    if (lane < gw) {
      const device uint4* grp_u4 =
          reinterpret_cast<const device uint4*>(w_exp + tr_base + size_t(tile_off) * size_t(W));
      FitqGroupWords fw;
      fitq_load_group_words<C>(grp_u4, gw, lane, g, fw);
      const size_t t_v4 = size_t(tile_off + lane) * 4u;
      float xs0 = 0.0f, xs1 = 0.0f;
#pragma unroll
      for (uint cq = 0u; cq < 4u; ++cq) {
        const float4 xv0 = float4(x_h4[x_base0 + t_v4 + size_t(cq)]);
        const float4 xv1 = float4(x_h4[x_base1 + t_v4 + size_t(cq)]);
        xs0 += (xv0.x + xv0.y) + (xv0.z + xv0.w);
        xs1 += (xv1.x + xv1.y) + (xv1.z + xv1.w);
        float4 wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, cq)));
        a0 += metal::dot(wv, xv0); b0 += metal::dot(wv, xv1);
        wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 4u + cq)));
        a1 += metal::dot(wv, xv0); b1 += metal::dot(wv, xv1);
        wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 8u + cq)));
        a2 += metal::dot(wv, xv0); b2 += metal::dot(wv, xv1);
        wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 12u + cq)));
        a3 += metal::dot(wv, xv0); b3 += metal::dot(wv, xv1);
      }
      const float bias0 = xs0 * CENTRE, bias1 = xs1 * CENTRE;
      a0 -= bias0; a1 -= bias0; a2 -= bias0; a3 -= bias0;
      b0 -= bias1; b1 -= bias1; b2 -= bias1; b3 -= bias1;
    }
  }
  const float sa0 = simd_sum(a0), sa1 = simd_sum(a1), sa2 = simd_sum(a2), sa3 = simd_sum(a3);
  const float sb0 = simd_sum(b0), sb1 = simd_sum(b1), sb2 = simd_sum(b2), sb3 = simd_sum(b3);
  if (lane == 0u) {
    const float rs0 = rs_row[0], rs1 = rs_row[1], rs2 = rs_row[2], rs3 = rs_row[3];
    sm0[loc_base + 0u] = sa0 * rs0; sm0[loc_base + 1u] = sa1 * rs1;
    sm0[loc_base + 2u] = sa2 * rs2; sm0[loc_base + 3u] = sa3 * rs3;
    sm1[loc_base + 0u] = sb0 * rs0; sm1[loc_base + 1u] = sb1 * rs1;
    sm1[loc_base + 2u] = sb2 * rs2; sm1[loc_base + 3u] = sb3 * rs3;
  }
}

// 16-lane half-warp dot for `k_tiles % 32 == 16` (`w1` K=768 -> 48 tiles = 3x16, 100% SIMD util!).
template <int C>
inline void m5_fitq_qg_1_hw(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles,
    const device half4* x_h4, size_t x_stride_v4, uint r0, uint h_lane,
    const device float* rs_row, threadgroup float* smem_tok, uint loc_base) {
  constexpr uint W = uint(fitq_tile_words<C>());
  constexpr float CENTRE = fitq_centre_f32<C>();
  const size_t tr_base = size_t(tr) * size_t(k_tiles) * size_t(W);
  const size_t x_base0 = size_t(r0) * x_stride_v4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint kt = 0u; kt < k_tiles; kt += 16u) {
    const uint cg = kt >> 5u;
    const uint tile_off = cg << 5u;
    const uint gw = metal::min(32u, k_tiles - tile_off);
    const uint tc = (kt & 31u) + h_lane;
    const device uint4* grp_u4 =
        reinterpret_cast<const device uint4*>(w_exp + tr_base + size_t(tile_off) * size_t(W));
    FitqGroupWords fw;
    fitq_load_group_words<C>(grp_u4, gw, tc, g, fw);
    const size_t t_v4 = x_base0 + size_t(kt + h_lane) * 4u;
    float xs0 = 0.0f;
#pragma unroll
    for (uint cq = 0u; cq < 4u; ++cq) {
      const float4 xv = float4(x_h4[t_v4 + size_t(cq)]);
      xs0 += (xv.x + xv.y) + (xv.z + xv.w);
      a0 += metal::dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, cq))), xv);
      a1 += metal::dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 4u + cq))), xv);
      a2 += metal::dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 8u + cq))), xv);
      a3 += metal::dot(float4(as_type<uchar4>(fitq_step_d<C>(fw, 12u + cq))), xv);
    }
    const float bias = xs0 * CENTRE;
    a0 -= bias; a1 -= bias; a2 -= bias; a3 -= bias;
  }
  a0 += simd_shuffle_xor(a0, 8u); a1 += simd_shuffle_xor(a1, 8u);
  a2 += simd_shuffle_xor(a2, 8u); a3 += simd_shuffle_xor(a3, 8u);
  a0 += simd_shuffle_xor(a0, 4u); a1 += simd_shuffle_xor(a1, 4u);
  a2 += simd_shuffle_xor(a2, 4u); a3 += simd_shuffle_xor(a3, 4u);
  a0 += simd_shuffle_xor(a0, 2u); a1 += simd_shuffle_xor(a1, 2u);
  a2 += simd_shuffle_xor(a2, 2u); a3 += simd_shuffle_xor(a3, 2u);
  a0 += simd_shuffle_xor(a0, 1u); a1 += simd_shuffle_xor(a1, 1u);
  a2 += simd_shuffle_xor(a2, 1u); a3 += simd_shuffle_xor(a3, 1u);
  if (h_lane == 0u) {
    smem_tok[loc_base + 0u] = a0 * rs_row[0];
    smem_tok[loc_base + 1u] = a1 * rs_row[1];
    smem_tok[loc_base + 2u] = a2 * rs_row[2];
    smem_tok[loc_base + 3u] = a3 * rs_row[3];
  }
}

template <int C>
inline void m5_fitq_qg_2_hw(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles,
    const device half4* x_h4, size_t x_stride_v4, uint r0, uint r1, uint h_lane,
    const device float* rs_row, threadgroup float* sm0, threadgroup float* sm1, uint loc_base) {
  constexpr uint W = uint(fitq_tile_words<C>());
  constexpr float CENTRE = fitq_centre_f32<C>();
  const size_t tr_base = size_t(tr) * size_t(k_tiles) * size_t(W);
  const size_t x_base0 = size_t(r0) * x_stride_v4;
  const size_t x_base1 = size_t(r1) * x_stride_v4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  for (uint kt = 0u; kt < k_tiles; kt += 16u) {
    const uint cg = kt >> 5u;
    const uint tile_off = cg << 5u;
    const uint gw = metal::min(32u, k_tiles - tile_off);
    const uint tc = (kt & 31u) + h_lane;
    const device uint4* grp_u4 =
        reinterpret_cast<const device uint4*>(w_exp + tr_base + size_t(tile_off) * size_t(W));
    FitqGroupWords fw;
    fitq_load_group_words<C>(grp_u4, gw, tc, g, fw);
    const size_t t_v4 = size_t(kt + h_lane) * 4u;
    float xs0 = 0.0f, xs1 = 0.0f;
#pragma unroll
    for (uint cq = 0u; cq < 4u; ++cq) {
      const float4 xv0 = float4(x_h4[x_base0 + t_v4 + size_t(cq)]);
      const float4 xv1 = float4(x_h4[x_base1 + t_v4 + size_t(cq)]);
      xs0 += (xv0.x + xv0.y) + (xv0.z + xv0.w);
      xs1 += (xv1.x + xv1.y) + (xv1.z + xv1.w);
      float4 wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, cq)));
      a0 += metal::dot(wv, xv0); b0 += metal::dot(wv, xv1);
      wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 4u + cq)));
      a1 += metal::dot(wv, xv0); b1 += metal::dot(wv, xv1);
      wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 8u + cq)));
      a2 += metal::dot(wv, xv0); b2 += metal::dot(wv, xv1);
      wv = float4(as_type<uchar4>(fitq_step_d<C>(fw, 12u + cq)));
      a3 += metal::dot(wv, xv0); b3 += metal::dot(wv, xv1);
    }
    const float bias0 = xs0 * CENTRE, bias1 = xs1 * CENTRE;
    a0 -= bias0; a1 -= bias0; a2 -= bias0; a3 -= bias0;
    b0 -= bias1; b1 -= bias1; b2 -= bias1; b3 -= bias1;
  }
  a0 += simd_shuffle_down(a0, 8u); a1 += simd_shuffle_down(a1, 8u);
  a2 += simd_shuffle_down(a2, 8u); a3 += simd_shuffle_down(a3, 8u);
  b0 += simd_shuffle_xor(b0, 8u); b1 += simd_shuffle_xor(b1, 8u);
  b2 += simd_shuffle_xor(b2, 8u); b3 += simd_shuffle_xor(b3, 8u);
  a0 += simd_shuffle_xor(a0, 4u); a1 += simd_shuffle_xor(a1, 4u);
  a2 += simd_shuffle_xor(a2, 4u); a3 += simd_shuffle_xor(a3, 4u);
  b0 += simd_shuffle_xor(b0, 4u); b1 += simd_shuffle_xor(b1, 4u);
  b2 += simd_shuffle_xor(b2, 4u); b3 += simd_shuffle_xor(b3, 4u);
  a0 += simd_shuffle_xor(a0, 2u); a1 += simd_shuffle_xor(a1, 2u);
  a2 += simd_shuffle_xor(a2, 2u); a3 += simd_shuffle_xor(a3, 2u);
  b0 += simd_shuffle_xor(b0, 2u); b1 += simd_shuffle_xor(b1, 2u);
  b2 += simd_shuffle_xor(b2, 2u); b3 += simd_shuffle_xor(b3, 2u);
  a0 += simd_shuffle_xor(a0, 1u); a1 += simd_shuffle_xor(a1, 1u);
  a2 += simd_shuffle_xor(a2, 1u); a3 += simd_shuffle_xor(a3, 1u);
  b0 += simd_shuffle_xor(b0, 1u); b1 += simd_shuffle_xor(b1, 1u);
  b2 += simd_shuffle_xor(b2, 1u); b3 += simd_shuffle_xor(b3, 1u);
  if (h_lane == 0u) {
    const float rs0 = rs_row[0], rs1 = rs_row[1], rs2 = rs_row[2], rs3 = rs_row[3];
    sm0[loc_base + 0u] = a0 * rs0; sm0[loc_base + 1u] = a1 * rs1;
    sm0[loc_base + 2u] = a2 * rs2; sm0[loc_base + 3u] = a3 * rs3;
    sm1[loc_base + 0u] = b0 * rs0; sm1[loc_base + 1u] = b1 * rs1;
    sm1[loc_base + 2u] = b2 * rs2; sm1[loc_base + 3u] = b3 * rs3;
  }
}

template <int C>
inline void m5_fitq_qg_chunk(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint cg0, uint cg1,
    const device half4* x_h4, size_t x_stride_v4,
    uint nb, uint sl0, uint sl1, uint lane,
    const device float* rs_row, threadgroup float* sm, uint loc_base) {
  if constexpr (M5_FITQ_MAX_CHUNK >= 2) {
    if (nb >= 2u) {
      m5_fitq_qg_2<C>(w_exp, tr, g, k_tiles, cg0, cg1, x_h4, x_stride_v4, sl0, sl1, lane, rs_row, sm, sm + 128u, loc_base);
      return;
    }
  }
  m5_fitq_qg_1<C>(w_exp, tr, g, k_tiles, cg0, cg1, x_h4, x_stride_v4, sl0, lane, rs_row, sm, loc_base);
}

template <int C>
inline void m5_fitq_qg_chunk_hw(
    const device uint32_t* w_exp, uint tr, uint g, uint k_tiles,
    const device half4* x_h4, size_t x_stride_v4,
    uint nb, uint sl0, uint sl1, uint h_lane,
    const device float* rs_row, threadgroup float* sm, uint loc_base) {
  if constexpr (M5_FITQ_MAX_CHUNK >= 2) {
    if (nb >= 2u) {
      m5_fitq_qg_2_hw<C>(w_exp, tr, g, k_tiles, x_h4, x_stride_v4, sl0, sl1, h_lane, rs_row, sm, sm + 128u, loc_base);
      return;
    }
  }
  m5_fitq_qg_1_hw<C>(w_exp, tr, g, k_tiles, x_h4, x_stride_v4, sl0, h_lane, rs_row, sm, loc_base);
}

inline void m5_fitq_qg_dispatch(
    uint code, const device uint32_t* w_exp, uint tr, uint g, uint k_tiles, uint cg0, uint cg1,
    const device half4* x_h4, size_t x_stride_v4,
    uint nb, uint sl0, uint sl1, uint lane,
    const device float* rs_row, threadgroup float* sm, uint loc_base) {
#if M5_FITQ_MIXED == 0
  m5_fitq_qg_chunk<M5_FITQ_CODE>(
      w_exp, tr, g, k_tiles, cg0, cg1, x_h4, x_stride_v4, nb, sl0, sl1, lane, rs_row, sm, loc_base);
#else
  switch (code) {
    case 0u: m5_fitq_qg_chunk<0>(w_exp, tr, g, k_tiles, cg0, cg1, x_h4, x_stride_v4, nb, sl0, sl1, lane, rs_row, sm, loc_base); break;
    case 1u: m5_fitq_qg_chunk<1>(w_exp, tr, g, k_tiles, cg0, cg1, x_h4, x_stride_v4, nb, sl0, sl1, lane, rs_row, sm, loc_base); break;
    case 2u: m5_fitq_qg_chunk<2>(w_exp, tr, g, k_tiles, cg0, cg1, x_h4, x_stride_v4, nb, sl0, sl1, lane, rs_row, sm, loc_base); break;
    case 3u: m5_fitq_qg_chunk<3>(w_exp, tr, g, k_tiles, cg0, cg1, x_h4, x_stride_v4, nb, sl0, sl1, lane, rs_row, sm, loc_base); break;
    case 4u: m5_fitq_qg_chunk<4>(w_exp, tr, g, k_tiles, cg0, cg1, x_h4, x_stride_v4, nb, sl0, sl1, lane, rs_row, sm, loc_base); break;
    case 5u: m5_fitq_qg_chunk<5>(w_exp, tr, g, k_tiles, cg0, cg1, x_h4, x_stride_v4, nb, sl0, sl1, lane, rs_row, sm, loc_base); break;
    default: m5_fitq_qg_chunk<6>(w_exp, tr, g, k_tiles, cg0, cg1, x_h4, x_stride_v4, nb, sl0, sl1, lane, rs_row, sm, loc_base); break;
  }
#endif
}

inline void m5_fitq_qg_dispatch_hw(
    uint code, const device uint32_t* w_exp, uint tr, uint g, uint k_tiles,
    const device half4* x_h4, size_t x_stride_v4,
    uint nb, uint sl0, uint sl1, uint h_lane,
    const device float* rs_row, threadgroup float* sm, uint loc_base) {
#if M5_FITQ_MIXED == 0
  m5_fitq_qg_chunk_hw<M5_FITQ_CODE>(
      w_exp, tr, g, k_tiles, x_h4, x_stride_v4, nb, sl0, sl1, h_lane, rs_row, sm, loc_base);
#else
  switch (code) {
    case 0u: m5_fitq_qg_chunk_hw<0>(w_exp, tr, g, k_tiles, x_h4, x_stride_v4, nb, sl0, sl1, h_lane, rs_row, sm, loc_base); break;
    case 1u: m5_fitq_qg_chunk_hw<1>(w_exp, tr, g, k_tiles, x_h4, x_stride_v4, nb, sl0, sl1, h_lane, rs_row, sm, loc_base); break;
    case 2u: m5_fitq_qg_chunk_hw<2>(w_exp, tr, g, k_tiles, x_h4, x_stride_v4, nb, sl0, sl1, h_lane, rs_row, sm, loc_base); break;
    case 3u: m5_fitq_qg_chunk_hw<3>(w_exp, tr, g, k_tiles, x_h4, x_stride_v4, nb, sl0, sl1, h_lane, rs_row, sm, loc_base); break;
    case 4u: m5_fitq_qg_chunk_hw<4>(w_exp, tr, g, k_tiles, x_h4, x_stride_v4, nb, sl0, sl1, h_lane, rs_row, sm, loc_base); break;
    case 5u: m5_fitq_qg_chunk_hw<5>(w_exp, tr, g, k_tiles, x_h4, x_stride_v4, nb, sl0, sl1, h_lane, rs_row, sm, loc_base); break;
    default: m5_fitq_qg_chunk_hw<6>(w_exp, tr, g, k_tiles, x_h4, x_stride_v4, nb, sl0, sl1, h_lane, rs_row, sm, loc_base); break;
  }
#endif
}

// FITQ Dedup W1 (`768 -> 4096`) + FWHT-128 + osign + clamped_relu2(16.0).
// Indirect Grid: `{inter_dim / 128, n_act, 1}` (ind_args[2]), TG: `{256, 1, 1}` (8 SGs).
kernel void oxil_m5_fitq_moe_w1(
    const device half4* x_rot [[buffer(0)]],
    const device uint* active_eids [[buffer(1)]],
    const device uint* active_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(4)]],
    device ushort* mid_out [[buffer(5)]],
    constant M5FitqExecParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk_row0 = tgp.x * 128u;
  if (blk_row0 >= p.N) return;
  const uint uidx = tgp.y;
  const uint eid = active_eids[uidx];
  const uint s0 = active_offsets[uidx];
  const uint s1 = active_offsets[uidx + 1u];
  const M5FitqExpertPtrs ep = eptrs[eid];
  const device uint32_t* w_exp = reinterpret_cast<const device uint32_t*>(ep.w1_words);
  const device float* rs_exp = reinterpret_cast<const device float*>(ep.w1_rscale) + size_t(blk_row0);
  const device uint32_t* os_exp = reinterpret_cast<const device uint32_t*>(ep.w1_osign);
  const uint k_tiles = p.K >> 4u;
  const uint n_cgs = (k_tiles + 31u) >> 5u;
  const size_t x_stride_v4 = size_t(p.K >> 2u);
  const uint tr_base = blk_row0 >> 4u;
  const bool use_hw = ((k_tiles & 31u) == 16u);
  const uint h_id = lane >> 4u;
  const uint h_lane = lane & 15u;

  threadgroup float sm[M5_FITQ_MAX_CHUNK * 128];
  const uint c_loc = lane * 4u;

  for (uint b = s0; b < s1; b += uint(M5_FITQ_MAX_CHUNK)) {
    const uint nb = metal::min(uint(M5_FITQ_MAX_CHUNK), s1 - b);
    const uint sl0 = sorted_slots[b];
    const uint sl1 = (nb > 1u) ? sorted_slots[b + 1u] : sl0;
    const uint xr0 = (p.x_slot_div > 1u) ? (sl0 / p.x_slot_div) : sl0;
    const uint xr1 = (p.x_slot_div > 1u) ? (sl1 / p.x_slot_div) : sl1;

    if (use_hw) {
      for (uint qg_pair = sg * 2u; qg_pair < 32u; qg_pair += 16u) {
        const uint qg = qg_pair + h_id;
        m5_fitq_qg_dispatch_hw(
            ep.w1_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles,
            x_rot, x_stride_v4, nb, xr0, xr1, h_lane,
            rs_exp + size_t(qg * 4u), sm, qg * 4u);
      }
    } else {
      for (uint qg = sg; qg < 32u; qg += 8u) {
        m5_fitq_qg_dispatch(
            ep.w1_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles, 0u, n_cgs,
            x_rot, x_stride_v4, nb, xr0, xr1, lane,
            rs_exp + size_t(qg * 4u), sm, qg * 4u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < nb) {
      const uint sl = (sg == 0u) ? sl0 : sl1;
      const uint soff = sg * 128u + c_loc;
      float v0 = sm[soff], v1 = sm[soff + 1u], v2 = sm[soff + 2u], v3 = sm[soff + 3u];
      fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
      fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
      device ushort* dst = mid_out + size_t(sl) * size_t(p.N) + size_t(blk_row0 + c_loc);
      dst[0] = m5_bf16_st(m5_clamped_relu2(v0, p.clamp_scale, p.inv_clamp));
      dst[1] = m5_bf16_st(m5_clamped_relu2(v1, p.clamp_scale, p.inv_clamp));
      dst[2] = m5_bf16_st(m5_clamped_relu2(v2, p.clamp_scale, p.inv_clamp));
      dst[3] = m5_bf16_st(m5_clamped_relu2(v3, p.clamp_scale, p.inv_clamp));
    }
    if (b + uint(M5_FITQ_MAX_CHUNK) < s1) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// FITQ Dedup W2 (`4096 -> 768`): unified `split_k = 1` across `T = 1..15` for 0-ULP bit-exact parity!
// Indirect Grid: `{latent_dim / 128, n_act, split_k}` (ind_args[3]), TG: `{256, 1, 1}`.
kernel void oxil_m5_fitq_moe_w2(
    const device half4* x_rot [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* active_eids [[buffer(2)]],
    const device uint* active_offsets [[buffer(3)]],
    const device uint* sorted_slots [[buffer(4)]],
    const device M5FitqExpertPtrs* eptrs [[buffer(5)]],
    device uint8_t* out_raw [[buffer(6)]],
    constant M5FitqExecParams& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk_row0 = tgp.x * 128u;
  if (blk_row0 >= p.N) return;
  const uint uidx = tgp.y;
  const uint s_idx = tgp.z;
  const uint eid = active_eids[uidx];
  const uint s0 = active_offsets[uidx];
  const uint s1 = active_offsets[uidx + 1u];
  const M5FitqExpertPtrs ep = eptrs[eid];
  const device uint32_t* w_exp = reinterpret_cast<const device uint32_t*>(ep.w2_words);
  const device float* rs_exp = reinterpret_cast<const device float*>(ep.w2_rscale) + size_t(blk_row0);
  const device uint32_t* os_exp = reinterpret_cast<const device uint32_t*>(ep.w2_osign);
  const uint k_tiles = p.K >> 4u;
  const uint n_cgs = (k_tiles + 31u) >> 5u;
  const uint cgs_per_s = (n_cgs + p.split_k - 1u) / p.split_k;
  const uint cg0 = s_idx * cgs_per_s;
  const uint cg1 = metal::min(n_cgs, cg0 + cgs_per_s);
  const size_t x_stride_v4 = size_t(p.K >> 2u);
  const uint tr_base = blk_row0 >> 4u;
  const bool use_hw = (p.split_k == 1u && (k_tiles & 31u) == 16u);
  const uint h_id = lane >> 4u;
  const uint h_lane = lane & 15u;

  threadgroup float sm[M5_FITQ_MAX_CHUNK * 128];
  const uint c_loc = lane * 4u;

  for (uint b = s0; b < s1; b += uint(M5_FITQ_MAX_CHUNK)) {
    const uint nb = metal::min(uint(M5_FITQ_MAX_CHUNK), s1 - b);
    const uint sl0 = sorted_slots[b];
    const uint sl1 = (nb > 1u) ? sorted_slots[b + 1u] : sl0;

    if (use_hw) {
      for (uint qg_pair = sg * 2u; qg_pair < 32u; qg_pair += 16u) {
        const uint qg = qg_pair + h_id;
        m5_fitq_qg_dispatch_hw(
            ep.w2_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles,
            x_rot, x_stride_v4, nb, sl0, sl1, h_lane,
            rs_exp + size_t(qg * 4u), sm, qg * 4u);
      }
    } else {
      for (uint qg = sg; qg < 32u; qg += 8u) {
        m5_fitq_qg_dispatch(
            ep.w2_code, w_exp, tr_base + (qg >> 2u), qg & 3u, k_tiles, cg0, cg1,
            x_rot, x_stride_v4, nb, sl0, sl1, lane,
            rs_exp + size_t(qg * 4u), sm, qg * 4u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < nb) {
      const uint sl = (sg == 0u) ? sl0 : sl1;
      const uint soff = sg * 128u + c_loc;
      float v0 = sm[soff], v1 = sm[soff + 1u], v2 = sm[soff + 2u], v3 = sm[soff + 3u];
      if (p.split_k > 1u) {
        device float* dst = reinterpret_cast<device float*>(out_raw) +
            (size_t(sl) * size_t(p.split_k) + size_t(s_idx)) * size_t(p.N) + size_t(blk_row0 + c_loc);
        *reinterpret_cast<device float4*>(dst) = float4(v0, v1, v2, v3);
      } else {
        fitq_fwht_simd_v4<128, true>(v0, v1, v2, v3, lane);
        fitq_apply_sign4(os_exp, size_t(blk_row0 + c_loc), v0, v1, v2, v3);
        const float rw = topk_weights[sl];
        device ushort* dst = reinterpret_cast<device ushort*>(out_raw) +
            size_t(sl) * size_t(p.N) + size_t(blk_row0 + c_loc);
        dst[0] = m5_bf16_st(v0 * rw);
        dst[1] = m5_bf16_st(v1 * rw);
        dst[2] = m5_bf16_st(v2 * rw);
        dst[3] = m5_bf16_st(v3 * rw);
      }
    }
    if (b + uint(M5_FITQ_MAX_CHUNK) < s1) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)";
  return src;
}

}  // namespace oxil::metal
