#pragma once

#include "qwen4_hc_ple.hpp"
#include "qwen4_quant_helpers.hpp"

#include <string>

namespace oxil::metal {

// Pure Direct Metal Flat Indirect Grouped M-Tile MoE Prefill (`M = 1..512`, `NE <= 512`, `TOPK <= 8`):
//  1. `oxil_q4_moe_prefill_route`: softmax + exact highest-index-wins top-K + sh_gate extract
//  2. `oxil_q4_moe_prefill_bucket`: histogram + prefix sum -> `tile_descs[n_tiles]`, `sorted_slots`, indirect args
//  3. `oxil_q4_moe_prefill_gu_mma`: BM=32, BN_pairs=16 (32 rows), BK=64 MMA + fused SwiGLU (9.4 KB SRAM!)
//  4. `oxil_q4_moe_prefill_down_mma`: BM=32, BN=64, BK=64 MMA (14.2 KB SRAM, outlier-safe Apple7/8 prescale!)
//  5. `oxil_q4_moe_prefill_combine`: deterministic `0..TOPK` weighted sum + `sigmoid(sh_gate) * sh_out`
//  6. `oxil_q4_moe_prefill_sh_swiglu`: split SwiGLU helper for batched shared expert GEMM
inline std::string build_qwen4_moe_prefill_source(
    bool use_bf16_hw, bool act_is_f16, int bits_r, int gs_r) {
  const int safe_gs = (bits_r == 0 || gs_r <= 0) ? 64 : gs_r;
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += build_qwen4_quant_helpers_source(use_bf16_hw);
  src += "#define OXIL_MP_BITS " + std::to_string(bits_r) + "\n";
  src += "#define OXIL_MP_GS " + std::to_string(safe_gs) + "\n";
  src += R"(
struct Q4MoePrefillParams {
  uint M, H, NI, NE, TOPK, has_packed_sg, rt_f16, norm_topk_prob, tile_bm, sh_ni, pad0, pad1;
};

inline OxilActT q4_mp_swiglu(float g_s, float u_s) {
  const float gv = act_ld(act_st(g_s));
  const float uv = act_ld(act_st(u_s));
  const float sig = act_ld(act_st(oxil_sigmoid(gv)));
  return act_st(act_ld(act_st(gv * sig)) * uv);
}

// Launch 1: Per-token router softmax + exact highest-index-wins top-K + sh_gate extract.
// 1 SG/tok (`Grid = {1, ceil(M / 8), 1}, TG = {256, 1, 1}`, supports `NE <= 512` in registers).
kernel void oxil_q4_moe_prefill_route(
    const device OxilActT* router_logits [[buffer(0)]], const device OxilActT* sh_gate_in [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]], device float* topk_w [[buffer(3)]],
    device OxilActT* sh_gate_out [[buffer(4)]], constant Q4MoePrefillParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tok = tgp.y * 8u + sg;
  if (tok >= p.M) return;
  const uint rl_stride = p.NE + ((p.has_packed_sg == 1u) ? 1u : 0u);
  const device OxilActT* row = router_logits + size_t(tok) * size_t(rl_stride);
  float v[16];
  const uint n_vec = (p.NE + 31u) >> 5u;
  float mx = -1e30f;
  for (uint c = 0u; c < 16u; ++c) {
    const uint idx = c * 32u + lane;
    v[c] = (c < n_vec && idx < p.NE) ? act_ld(row[idx]) : -1e30f;
    if (c < n_vec) mx = metal::max(mx, v[c]);
  }
  const float gmax = simd_max(mx);
  float sm = 0.0f;
  for (uint c = 0u; c < n_vec; ++c) {
    const float e = (c * 32u + lane < p.NE) ? metal::precise::exp(v[c] - gmax) : 0.0f;
    v[c] = e; sm += e;
  }
  const float inv_s = 1.0f / simd_sum(sm);
  for (uint c = 0u; c < n_vec; ++c) v[c] = (c * 32u + lane < p.NE) ? act_ld(act_st(v[c] * inv_s)) : -1e30f;
  uint sel_e[8]; float sel_w[8]; float w_sum = 0.0f;
  for (uint j = 0u; j < p.TOPK; ++j) {
    float bv = -1e30f; uint bi = 0u; bool has = false;
    for (uint c = 0u; c < n_vec; ++c) {
      const float val = v[c];
      if (val > -1e29f && (!has || val >= bv)) { bv = val; bi = c * 32u + lane; has = true; }
    }
    const float gb = simd_max(bv);
    const uint gbi = simd_max((has && bv == gb) ? bi : 0u);
    if (gb > -1e29f) { for (uint c = 0u; c < n_vec; ++c) if (c * 32u + lane == gbi) v[c] = -1e30f; }
    if (lane == 0u) {
      const float sp = (gb > -1e29f) ? gb : 0.0f;
      uint si = gbi;
      if (!(gb > -1e29f)) {
        si = j;
        for (uint cand = 0u; cand < p.TOPK; ++cand) {
          bool used = false;
          for (uint prev = 0u; prev < j; ++prev) if (sel_e[prev] == cand) { used = true; break; }
          if (!used) { si = cand; break; }
        }
      }
      sel_e[j] = si; sel_w[j] = sp; w_sum += sp;
    }
  }
  if (lane == 0u) {
    const float inv_w = (p.norm_topk_prob != 0u && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
    const size_t base = size_t(tok) * size_t(p.TOPK);
    for (uint j = 0u; j < p.TOPK; ++j) {
      topk_ids[base + size_t(j)] = sel_e[j];
      topk_w[base + size_t(j)] = act_ld(act_st(sel_w[j] * inv_w));
    }
    sh_gate_out[tok] = (p.has_packed_sg == 1u) ? row[p.NE] : sh_gate_in[tok];
  }
}

// Launch 2: Histogram + prefix sum over `M * TOPK` slots -> flat indirect M-tile descriptors!
kernel void oxil_q4_moe_prefill_bucket(
    const device uint* topk_ids [[buffer(0)]], device uint2* tile_descs [[buffer(1)]],
    device uint* sorted_slots [[buffer(2)]], device uint* ind_args [[buffer(3)]],
    constant Q4MoePrefillParams& p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint cnt[512], cur[512];
  const uint n_slots = p.M * p.TOPK;
  for (uint e = tid; e < p.NE; e += 256u) atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < n_slots; i += 256u) {
    const uint eid = topk_ids[i];
    if (eid < p.NE) atomic_fetch_add_explicit(&cnt[eid], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const uint bm = (p.tile_bm > 0u) ? p.tile_bm : 32u;
    uint run = 0u, n_tiles = 0u;
    for (uint e = 0u; e < p.NE; ++e) {
      const uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      atomic_store_explicit(&cur[e], run, memory_order_relaxed);
      for (uint off = 0u; off < c; off += bm) tile_descs[n_tiles++] = uint2(e, ((run + off) << 8u) | metal::min(bm, c - off));
      run += c;
    }
    ind_args[0] = (p.NI + 15u) / 16u; ind_args[1] = n_tiles; ind_args[2] = 1u; ind_args[3] = 0u;
    ind_args[4] = (p.H + 63u) / 64u;  ind_args[5] = n_tiles; ind_args[6] = 1u; ind_args[7] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < n_slots; i += 256u) {
    const uint eid = topk_ids[i];
    if (eid < p.NE) sorted_slots[atomic_fetch_add_explicit(&cur[eid], 1u, memory_order_relaxed)] = i;
  }
}

union Q4MpGuSmem {
  struct {
    OxilQ4MmaT As[32u][72u];
    OxilQ4MmaT Bs[32u][72u];
  } ab;
  float Cs[32u][32u];
};

// Launch 3 (Indirect MMA, Apple7-9): BM=32, BN_pairs=16 (32 rows), BK=64 gate_up + fused SwiGLU!
// Writes contiguous `moe_act[b0 + r, NI]` so `down_mma` reads sequentially (0 gather!).
// Indirect Grid: {ceil(NI / 16), n_tiles, 1}, TG: {128, 1, 1} (9.4 KB SRAM -> 3 TGs/core!).
kernel void oxil_q4_moe_prefill_gu_mma(
    const device OxilQ4MmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* rt_w [[buffer(2)]],
    const device ushort* rt_s [[buffer(3)]],
    const device ushort* rt_b [[buffer(4)]],
    const device uint2* tile_descs [[buffer(5)]],
    const device uint* sorted_slots [[buffer(6)]],
    device OxilActT* act_out [[buffer(7)]],
    constant Q4MoePrefillParams& p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u, STRIDE = 72u;
  const uint pair0 = tgp.x * 16u;
  if (pair0 >= p.NI) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x;
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup Q4MpGuSmem smem;
  threadgroup uint batch_tok[32];
  if (tid < 32u) {
    batch_tok[tid] = (tid < nb) ? (sorted_slots[b0 + tid] / p.TOPK) : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_gu = sg & 1u;  // 0 = gate (cols 0..15), 1 = up (cols 16..31)
  const bool ok_m0 = (sg_m < nb);
  const bool ok_m1 = (sg_m + 8u < nb);

  const uint b_r = tid >> 2u;   // 0..31 (0..15 = gate, 16..31 = up)
  const uint b_q = tid & 3u;    // 0..3 (x16 cols = 64)
  const uint is_up = b_r >> 4u;
  const uint col_n = pair0 + (b_r & 15u);
  const bool col_ok = (col_n < p.NI);
  const size_t row_in_mat = size_t(eid) * size_t(2u * p.NI) + size_t(is_up * p.NI + (col_ok ? col_n : 0u));
  const bool wf16 = (p.rt_f16 != 0u);
#if OXIL_Q4_BF16_MMA
  const device OxilActT* x_raw = reinterpret_cast<const device OxilActT*>(x_in);
#endif

  simdgroup_float8x8 acc[2][2];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 2u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint n_loads = (nb > 24u) ? 512u : ((nb > 16u) ? 384u : ((nb > 8u) ? 256u : 128u));
  for (uint k_base = 0u; k_base < p.H; k_base += BK) {
    for (uint idx = tid; idx < n_loads; idx += 128u) {
      const uint ar = idx >> 4u;
      const uint ac = (idx & 15u) << 2u;
      threadgroup vec<OxilQ4MmaT, 4>* xd =
          reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(&smem.ab.As[ar][ac]);
      if (ar < nb) {
        const size_t xoff = size_t(batch_tok[ar]) * size_t(p.H) + size_t(k_base + ac);
#if !OXIL_Q4_BF16_MMA
        xd[0] = reinterpret_cast<const device half4*>(x_in + xoff)[0];
#elif !OXIL_ACT_F16
        xd[0] = reinterpret_cast<const device bfloat4*>(x_raw + xoff)[0];
#else
        xd[0] = bfloat4(q4_act_ld4(x_raw + xoff));
#endif
      } else {
        xd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      }
    }
    threadgroup vec<OxilQ4MmaT, 4>* wd =
        reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(&smem.ab.Bs[b_r][b_q * 16u]);
    if (col_ok) {
      const uint k0 = k_base + b_q * 16u;
#if OXIL_MP_BITS == 0
      q4_dequant16_sram<0>(rt_w + (row_in_mat * size_t(p.H) + size_t(k0)) * 2u, 0.0f, 0.0f, wd, wf16);
#else
      const size_t rb = size_t(p.H) * size_t(OXIL_MP_BITS) / 8u;
      const size_t ng = size_t(p.H / uint(OXIL_MP_GS));
      const uint g = k0 / uint(OXIL_MP_GS);
      q4_dequant16_sram<OXIL_MP_BITS>(
          rt_w + row_in_mat * rb + size_t(k0) * size_t(OXIL_MP_BITS) / 8u,
          w16_ld(rt_s[row_in_mat * ng + size_t(g)], wf16),
          w16_ld(rt_b[row_in_mat * ng + size_t(g)], wf16), wd);
#endif
    } else {
      wd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[1] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      wd[2] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[3] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ok_m0) {
#pragma unroll
      for (uint kk = 0u; kk < 64u; kk += 8u) {
        OxilQ4Sgm ma0, mb0, mb1;
        simdgroup_load(ma0, &smem.ab.As[sg_m][kk], STRIDE);
        simdgroup_load(mb0, &smem.ab.Bs[sg_gu * 16u + 0u][kk], STRIDE, ulong2(0, 0), true);
        simdgroup_load(mb1, &smem.ab.Bs[sg_gu * 16u + 8u][kk], STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
        if (ok_m1) {
          OxilQ4Sgm ma1;
          simdgroup_load(ma1, &smem.ab.As[sg_m + 8u][kk], STRIDE);
          simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
          simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (ok_m0) {
    simdgroup_store(acc[0][0], &smem.Cs[sg_m][sg_gu * 16u + 0u], 32u);
    simdgroup_store(acc[0][1], &smem.Cs[sg_m][sg_gu * 16u + 8u], 32u);
    if (ok_m1) {
      simdgroup_store(acc[1][0], &smem.Cs[sg_m + 8u][sg_gu * 16u + 0u], 32u);
      simdgroup_store(acc[1][1], &smem.Cs[sg_m + 8u][sg_gu * 16u + 8u], 32u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < nb * 16u; idx += 128u) {
    const uint r = idx >> 4u;
    const uint c = idx & 15u;
    const uint col = pair0 + c;
    if (col < p.NI) {
#if !OXIL_Q4_BF16_MMA
      const float sc = x_unscale[batch_tok[r]];
      act_out[size_t(b0 + r) * size_t(p.NI) + size_t(col)] =
          q4_mp_swiglu(smem.Cs[r][c] * sc, smem.Cs[r][16u + c] * sc);
#else
      act_out[size_t(b0 + r) * size_t(p.NI) + size_t(col)] =
          q4_mp_swiglu(smem.Cs[r][c], smem.Cs[r][16u + c]);
#endif
    }
  }
}

union Q4MpDownSmem {
  struct {
    OxilQ4MmaT As[32u][72u];
    OxilQ4MmaT Bs[64u][72u];
  } ab;
  float Cs[32u][64u];
};

// Launch 4 (Indirect MMA, Apple7-9): BM=32, BN=64, BK=64 down_proj!
// Reads contiguous `moe_act[b0..b0+nb, NI]`, stores into `moe_slots[orig_slot, H]`!
// Indirect Grid: {ceil(H / 64), n_tiles, 1}, TG: {128, 1, 1} (14.2 KB SRAM -> 2 TGs/core!).
kernel void oxil_q4_moe_prefill_down_mma(
    const device OxilActT* act_in [[buffer(0)]],
    const device uint8_t* rt_w [[buffer(1)]],
    const device ushort* rt_s [[buffer(2)]],
    const device ushort* rt_b [[buffer(3)]],
    const device uint2* tile_descs [[buffer(4)]],
    const device uint* sorted_slots [[buffer(5)]],
    device OxilActT* out_slots [[buffer(6)]],
    constant Q4MoePrefillParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u, STRIDE = 72u;
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.H) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x;
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup Q4MpDownSmem smem;
  threadgroup uint batch_sl[32];
  if (tid < 32u) batch_sl[tid] = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
#if !OXIL_Q4_BF16_MMA
  threadgroup float x_inv[32];
  threadgroup float x_unscale[32];
  // Cooperative 4-pass row max-scan (8 rows/pass across 128 threads = 16 threads/row -> half-SIMD max!).
  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint r = pass * 8u + (tid >> 4u);
    const uint c4 = (tid & 15u) * 4u;
    float mx = 0.0f;
    if (r < nb) {
      const device OxilActT* ap = act_in + size_t(b0 + r) * size_t(p.NI) + size_t(c4);
      for (uint kb = 0u; kb < p.NI; kb += BK) {
        const float4 fv = metal::abs(q4_act_ld4(ap + size_t(kb)));
        mx = metal::max(mx, metal::max(metal::max(fv.x, fv.y), metal::max(fv.z, fv.w)));
      }
    }
    mx = q4_half_simd_max(mx);
    if ((tid & 15u) == 0u && r < 32u) {
      x_inv[r] = (r < nb && mx > 1e-30f) ? (1024.0f / mx) : 0.0f;
      x_unscale[r] = (r < nb && mx > 1e-30f) ? (mx / (1024.0f * 64.0f)) : 0.0f;
    }
  }
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 32u;
  const bool ok_m0 = (sg_m < nb);
  const bool ok_m1 = (sg_m + 8u < nb);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;
  const bool wf16 = (p.rt_f16 != 0u);
  const size_t e_base = size_t(eid) * size_t(p.H);

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint n_loads = (nb > 24u) ? 512u : ((nb > 16u) ? 384u : ((nb > 8u) ? 256u : 128u));
  for (uint k_base = 0u; k_base < p.NI; k_base += BK) {
    for (uint idx = tid; idx < n_loads; idx += 128u) {
      const uint ar = idx >> 4u;
      const uint ac = (idx & 15u) << 2u;
      threadgroup vec<OxilQ4MmaT, 4>* xd =
          reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(&smem.ab.As[ar][ac]);
      if (ar < nb) {
        const device OxilActT* ap = act_in + size_t(b0 + ar) * size_t(p.NI) + size_t(k_base + ac);
#if !OXIL_Q4_BF16_MMA
        xd[0] = half4(q4_act_ld4(ap) * x_inv[ar]);
#elif !OXIL_ACT_F16
        xd[0] = reinterpret_cast<const device bfloat4*>(ap)[0];
#else
        xd[0] = bfloat4(q4_act_ld4(ap));
#endif
      } else {
        xd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      }
    }
    for (uint h2 = 0u; h2 < 2u; ++h2) {
      const uint rr = b_r + h2 * 32u;
      const uint gn = n0 + rr;
      threadgroup vec<OxilQ4MmaT, 4>* wd =
          reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(&smem.ab.Bs[rr][b_q * 16u]);
      if (gn < p.H) {
        const size_t row = e_base + size_t(gn);
        const uint k0 = k_base + b_q * 16u;
#if OXIL_MP_BITS == 0
        q4_dequant16_sram<0>(rt_w + (row * size_t(p.NI) + size_t(k0)) * 2u, 0.0f, 0.0f, wd, wf16);
#else
        const size_t rb = size_t(p.NI) * size_t(OXIL_MP_BITS) / 8u;
        const size_t ng = size_t(p.NI / uint(OXIL_MP_GS));
        const uint g = k0 / uint(OXIL_MP_GS);
        q4_dequant16_sram<OXIL_MP_BITS>(
            rt_w + row * rb + size_t(k0) * size_t(OXIL_MP_BITS) / 8u,
            w16_ld(rt_s[row * ng + size_t(g)], wf16),
            w16_ld(rt_b[row * ng + size_t(g)], wf16), wd);
#endif
      } else {
        wd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[1] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
        wd[2] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[3] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ok_m0) {
#pragma unroll
      for (uint kk = 0u; kk < 64u; kk += 8u) {
        OxilQ4Sgm ma0, mb[4];
        simdgroup_load(ma0, &smem.ab.As[sg_m][kk], STRIDE);
#pragma unroll
        for (uint j = 0u; j < 4u; ++j)
          simdgroup_load(mb[j], &smem.ab.Bs[sg_n + j * 8u][kk], STRIDE, ulong2(0, 0), true);
#pragma unroll
        for (uint j = 0u; j < 4u; ++j)
          simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
        if (ok_m1) {
          OxilQ4Sgm ma1;
          simdgroup_load(ma1, &smem.ab.As[sg_m + 8u][kk], STRIDE);
#pragma unroll
          for (uint j = 0u; j < 4u; ++j)
            simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (ok_m0) {
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[0][j], &smem.Cs[sg_m][sg_n + j * 8u], 64u);
    if (ok_m1) {
      for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[1][j], &smem.Cs[sg_m + 8u][sg_n + j * 8u], 64u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < nb * 64u; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gn = n0 + c;
    if (gn < p.H) {
#if !OXIL_Q4_BF16_MMA
      out_slots[size_t(batch_sl[r]) * size_t(p.H) + size_t(gn)] = act_st(smem.Cs[r][c] * x_unscale[r]);
#else
      out_slots[size_t(batch_sl[r]) * size_t(p.H) + size_t(gn)] = act_st(smem.Cs[r][c]);
#endif
    }
  }
}

// Launch 5: Deterministic `0..TOPK` weighted sum + `sigmoid(sh_gate) * sh_out` -> `mlp_out [M, H]`.
// Grid: {ceil(H / 256), M, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_moe_prefill_combine(
    const device OxilActT* out_slots [[buffer(0)]],
    const device float* topk_w [[buffer(1)]],
    const device OxilActT* sh_out [[buffer(2)]],
    const device OxilActT* sh_gate [[buffer(3)]],
    device OxilActT* mlp_out [[buffer(4)]],
    constant Q4MoePrefillParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  const uint h = tgp.x * 256u + tid;
  if (tok >= p.M || h >= p.H) return;
  const size_t base = size_t(tok) * size_t(p.TOPK);
  float acc = 0.0f;
  for (uint k = 0u; k < p.TOPK; ++k) {
    const size_t sl = base + size_t(k);
    acc += act_ld(act_st(act_ld(out_slots[sl * size_t(p.H) + size_t(h)]) * topk_w[sl]));
  }
  const float sh_v = act_ld(sh_out[size_t(tok) * size_t(p.H) + size_t(h)]);
  const float gate = act_ld(act_st(oxil_sigmoid(act_ld(sh_gate[tok]))));
  mlp_out[size_t(tok) * size_t(p.H) + size_t(h)] =
      act_st(act_ld(act_st(acc)) + act_ld(act_st(gate * sh_v)));
}

// Split SwiGLU helper for batched shared expert (`sh_gu [M, 2*sh_ni]` -> `sh_act [M, sh_ni]`).
// Grid: {ceil(sh_ni / 256), M, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_moe_prefill_sh_swiglu(
    const device OxilActT* sh_gu [[buffer(0)]],
    device OxilActT* sh_act [[buffer(1)]],
    constant Q4MoePrefillParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  const uint c = tgp.x * 256u + tid;
  if (tok >= p.M || c >= p.sh_ni) return;
  const device OxilActT* row = sh_gu + size_t(tok) * size_t(2u * p.sh_ni);
  sh_act[size_t(tok) * size_t(p.sh_ni) + size_t(c)] =
      q4_mp_swiglu(act_ld(row[c]), act_ld(row[p.sh_ni + c]));
}
)";
  return src;
}

// Tier 2 (Apple10/Apple11 M5/M6, MSL 4.0): Flat indirect grouped M-tile MoE NAX (`BM=32, BK=64`).
inline std::string build_qwen4_moe_prefill_nax_source(bool act_is_f16, int bits_r, int gs_r) {
  const int safe_gs = (bits_r == 0 || gs_r <= 0) ? 64 : gs_r;
  std::string src = "#include <metal_stdlib>\n";
  src += "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n";
  src += "using namespace metal;\nusing namespace mpp::tensor_ops;\n";
  src += std::string("#define OXIL_MPN_F16 ") + (act_is_f16 ? "1\n" : "0\n");
  src += "#define OXIL_MPN_BITS " + std::to_string(bits_r) + "\n";
  src += "#define OXIL_MPN_GS " + std::to_string(safe_gs) + "\n";
  src += R"(
#if OXIL_MPN_F16
using MpNaxT = half;
inline half mpn_st(float v) { return half(metal::clamp(v, -65504.0f, 65504.0f)); }
inline half4 mpn_st4(float4 v) { return half4(metal::clamp(v, -65504.0f, 65504.0f)); }
#else
using MpNaxT = bfloat;
inline bfloat mpn_st(float v) { return bfloat(v); }
inline bfloat4 mpn_st4(float4 v) { return bfloat4(v); }
#endif

struct Q4MoePrefillParams {
  uint M, H, NI, NE, TOPK, has_packed_sg, rt_f16, norm_topk_prob, tile_bm, sh_ni, pad0, pad1;
};

inline float mpn_ld16(ushort v, bool f16) { return f16 ? float(as_type<half>(v)) : float(as_type<bfloat>(v)); }

inline MpNaxT mpn_swiglu(float g_s, float u_s) {
  const float gv = float(mpn_st(g_s));
  const float uv = float(mpn_st(u_s));
  const float e = metal::precise::exp(-metal::abs(gv));
  const float sig = float(mpn_st((gv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e))));
  return mpn_st(float(mpn_st(gv * sig)) * uv);
}

template <int BITS, int GS>
inline void mpn_dequant16(
    const device uint8_t* w_base, const device ushort* s_base, const device ushort* b_base,
    ulong row, uint k0, uint K, bool wf16, threadgroup vec<MpNaxT, 4>* dst) {
  if constexpr (BITS == 0) {
    const device ushort4* wp = reinterpret_cast<const device ushort4*>(w_base + (row * ulong(K) + ulong(k0)) * 2ULL);
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = mpn_st4(wf16 ? float4(as_type<half4>(wp[i])) : float4(as_type<bfloat4>(wp[i])));
    return;
  }
  const ulong rb = ulong(K) * ulong(BITS) / 8ULL;
  constexpr uint G_SHIFT = (GS == 256) ? 8u : ((GS == 128) ? 7u : ((GS == 64) ? 6u : 5u));
  const ulong ng = ulong(K) >> G_SHIFT;
  const uint g = k0 >> G_SHIFT;
  const float sc = mpn_ld16(s_base[row * ng + ulong(g)], wf16);
  const float bi = mpn_ld16(b_base[row * ng + ulong(g)], wf16);
  const device uint8_t* p = w_base + row * rb + ulong(k0) * ulong(BITS) / 8ULL;
  if constexpr (BITS == 8) {
    const uint4 wv = *reinterpret_cast<const device uint4*>(p);
    dst[0] = vec<MpNaxT, 4>(fma(float4(as_type<uchar4>(wv.x)), sc, bi));
    dst[1] = vec<MpNaxT, 4>(fma(float4(as_type<uchar4>(wv.y)), sc, bi));
    dst[2] = vec<MpNaxT, 4>(fma(float4(as_type<uchar4>(wv.z)), sc, bi));
    dst[3] = vec<MpNaxT, 4>(fma(float4(as_type<uchar4>(wv.w)), sc, bi));
  } else if constexpr (BITS == 4) {
    const uint2 wv = *reinterpret_cast<const device uint2*>(p);
    for (int h = 0; h < 2; ++h) {
      const uint32_t u = (h == 0) ? wv.x : wv.y;
      const bfloat2 q04 = as_type<bfloat2>((u & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 q15 = as_type<bfloat2>(((u >> 4u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 q26 = as_type<bfloat2>(((u >> 8u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      const bfloat2 q37 = as_type<bfloat2>(((u >> 12u) & 0x000F000Fu) | 0x43004300u) - bfloat2(128.0bf);
      dst[h * 2 + 0] = vec<MpNaxT, 4>(fma(float4(q04.x, q15.x, q26.x, q37.x), sc, bi));
      dst[h * 2 + 1] = vec<MpNaxT, 4>(fma(float4(q04.y, q15.y, q26.y, q37.y), sc, bi));
    }
  } else if constexpr (BITS == 6) {
    const device uint32_t* up = reinterpret_cast<const device uint32_t*>(p);
    const uint32_t a0w = up[0], a1w = up[1], a2w = up[2];
    const uint32_t tv[4] = {a0w, (a0w >> 24u) | (a1w << 8u), (a1w >> 16u) | (a2w << 16u), a2w >> 8u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t t = tv[i];
      dst[i] = vec<MpNaxT, 4>(fma(float4(float(t & 0x3Fu), float((t >> 6u) & 0x3Fu), float((t >> 12u) & 0x3Fu), float((t >> 18u) & 0x3Fu)), sc, bi));
    }
  } else if constexpr (BITS == 3) {
    for (int h = 0; h < 2; ++h) {
      const uint32_t u = uint32_t(p[h * 3]) | (uint32_t(p[h * 3 + 1]) << 8u) | (uint32_t(p[h * 3 + 2]) << 16u);
      dst[h * 2 + 0] = vec<MpNaxT, 4>(fma(float4(float(u & 7u), float((u >> 3u) & 7u), float((u >> 6u) & 7u), float((u >> 9u) & 7u)), sc, bi));
      dst[h * 2 + 1] = vec<MpNaxT, 4>(fma(float4(float((u >> 12u) & 7u), float((u >> 15u) & 7u), float((u >> 18u) & 7u), float((u >> 21u) & 7u)), sc, bi));
    }
  } else if constexpr (BITS == 2) {
    const uint32_t u = *reinterpret_cast<const device uint32_t*>(p);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t t = u >> (i * 8u);
      dst[i] = vec<MpNaxT, 4>(fma(float4(float(t & 3u), float((t >> 2u) & 3u), float((t >> 4u) & 3u), float((t >> 6u) & 3u)), sc, bi));
    }
  } else {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const device uint8_t* q = p + h * 5;
      const uint32_t lo = uint32_t(q[0]) | (uint32_t(q[1]) << 8u) | (uint32_t(q[2]) << 16u) | (uint32_t(q[3]) << 24u), hi = uint32_t(q[4]);
      dst[h * 2 + 0] = vec<MpNaxT, 4>(fma(float4(float(lo & 31u), float((lo >> 5u) & 31u), float((lo >> 10u) & 31u), float((lo >> 15u) & 31u)), sc, bi));
      dst[h * 2 + 1] = vec<MpNaxT, 4>(fma(float4(float((lo >> 20u) & 31u), float((lo >> 25u) & 31u), float((lo >> 30u) | ((hi & 7u) << 2u)), float((hi >> 3u) & 31u)), sc, bi));
    }
  }
}

union Q4MpGuNaxSmem {
  struct {
    MpNaxT xs[2u][32u * 72u];
    MpNaxT wb[2u][32u * 72u];
  } ab;
  float cs[32u * 32u];
};

// Indirect NAX GU (`BM=32, TN=32 [16 gate + 16 up], BK=64`): Grid `{ceil(NI/16), n_tiles, 1}`, TG `{128,1,1}`.
kernel void oxil_q4_moe_prefill_gu_nax(
    const device MpNaxT* x_in [[buffer(0)]], const device uint8_t* rt_w [[buffer(1)]],
    const device ushort* rt_s [[buffer(2)]], const device ushort* rt_b [[buffer(3)]],
    const device uint2* tile_descs [[buffer(4)]], const device uint* sorted_slots [[buffer(5)]],
    device MpNaxT* act_out [[buffer(6)]], constant Q4MoePrefillParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr ushort BM = 32, TN = 32, BK = 64, BK_PAD = 72;
  const uint pair0 = tgp.x * 16u;
  if (pair0 >= p.NI) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x, b0 = td.y >> 8u, nb = min(td.y & 0xFFu, uint(BM));
  if (nb == 0u) return;
  alignas(16) threadgroup Q4MpGuNaxSmem smem;
  threadgroup uint batch_tok[32];
  if (tid < 32u) batch_tok[tid] = (tid < nb) ? (sorted_slots[b0 + tid] / p.TOPK) : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint r_loc = tid >> 2u, c16 = tid & 3u, is_up = r_loc >> 4u, col_n = pair0 + (r_loc & 15u);
  const bool col_ok = (col_n < p.NI), wf16 = (p.rt_f16 != 0u);
  const ulong row_in_mat = ulong(eid) * ulong(2u * p.NI) + ulong(is_up * p.NI + (col_ok ? col_n : 0u));
  auto ta0 = tensor<threadgroup MpNaxT, dextents<int, 2>, tensor_inline>(smem.ab.xs[0], dextents<int, 2>{int(BK), int(BM)}, array<int, 2>{1, int(BK_PAD)});
  auto ta1 = tensor<threadgroup MpNaxT, dextents<int, 2>, tensor_inline>(smem.ab.xs[1], dextents<int, 2>{int(BK), int(BM)}, array<int, 2>{1, int(BK_PAD)});
  auto tb0 = tensor<threadgroup MpNaxT, dextents<int, 2>, tensor_inline>(smem.ab.wb[0], dextents<int, 2>{int(BK), int(TN)}, array<int, 2>{1, int(BK_PAD)});
  auto tb1 = tensor<threadgroup MpNaxT, dextents<int, 2>, tensor_inline>(smem.ab.wb[1], dextents<int, 2>{int(BK), int(TN)}, array<int, 2>{1, int(BK_PAD)});
  constexpr auto desc = matmul2d_descriptor(BM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(ta0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
  const uint xr = tid >> 4u, xc4 = (tid & 15u) * 4u;
  auto stage_k = [&](uint slot, uint kb) {
#pragma unroll
    for (uint mr = 0u; mr < 4u; ++mr) {
      const uint r_ld = xr + mr * 8u;
      threadgroup vec<MpNaxT, 4>* xd = reinterpret_cast<threadgroup vec<MpNaxT, 4>*>(smem.ab.xs[slot] + r_ld * uint(BK_PAD) + xc4);
      xd[0] = (r_ld < nb) ? *reinterpret_cast<const device vec<MpNaxT, 4>*>(x_in + ulong(batch_tok[r_ld]) * ulong(p.H) + ulong(kb + xc4)) : vec<MpNaxT, 4>(MpNaxT(0.0f));
    }
    threadgroup vec<MpNaxT, 4>* wd = reinterpret_cast<threadgroup vec<MpNaxT, 4>*>(smem.ab.wb[slot] + r_loc * uint(BK_PAD) + c16 * 16u);
    if (col_ok) mpn_dequant16<OXIL_MPN_BITS, OXIL_MPN_GS>(rt_w, rt_s, rt_b, row_in_mat, kb + c16 * 16u, p.H, wf16, wd);
    else { wd[0] = vec<MpNaxT, 4>(MpNaxT(0.0f)); wd[1] = vec<MpNaxT, 4>(MpNaxT(0.0f)); wd[2] = vec<MpNaxT, 4>(MpNaxT(0.0f)); wd[3] = vec<MpNaxT, 4>(MpNaxT(0.0f)); }
  };
  stage_k(0u, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint buf = 0u;
  for (uint kb = 0u; kb < p.H; kb += uint(BK)) {
    const bool has_next = (kb + uint(BK) < p.H);
    const uint nxt = buf ^ 1u;
    if (has_next) stage_k(nxt, kb + uint(BK));
    if (buf == 0u) op.run(ta0, tb0, acc); else op.run(ta1, tb1, acc);
    if (has_next) { threadgroup_barrier(mem_flags::mem_threadgroup); buf = nxt; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    smem.cs[uint(idx[1]) * 32u + uint(idx[0])] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = tid; e < nb * 16u; e += 128u) {
    const uint m = e >> 4u, c = e & 15u, col = pair0 + c;
    if (col < p.NI) act_out[ulong(b0 + m) * ulong(p.NI) + ulong(col)] = mpn_swiglu(smem.cs[m * 32u + c], smem.cs[m * 32u + 16u + c]);
  }
}

kernel void oxil_q4_moe_prefill_down_nax(
    device MpNaxT* act_in [[buffer(0)]], const device uint8_t* rt_w [[buffer(1)]],
    const device ushort* rt_s [[buffer(2)]], const device ushort* rt_b [[buffer(3)]],
    const device uint2* tile_descs [[buffer(4)]], const device uint* sorted_slots [[buffer(5)]],
    device MpNaxT* out_slots [[buffer(6)]], constant Q4MoePrefillParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr ushort BM = 32, TN = 64, BK = 64, BK_PAD = 72;
  const uint col0 = tgp.x * uint(TN);
  if (col0 >= p.H) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x, b0 = td.y >> 8u, nb = min(td.y & 0xFFu, uint(BM));
  if (nb == 0u) return;
  alignas(16) threadgroup MpNaxT wb[2u * 64u * 72u];
  threadgroup uint batch_sl[32];
  if (tid < 32u) batch_sl[tid] = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int n_rem = int(min(uint(TN), p.H - col0));
  const uint r_loc = tid >> 2u, c16 = tid & 3u;
  const bool wf16 = (p.rt_f16 != 0u);
  const ulong e_base = ulong(eid) * ulong(p.H);
  auto ta = tensor(act_in + ulong(b0) * ulong(p.NI), dextents<int, 2>{int(p.NI), int(nb)}, array<int, 2>{1, int(p.NI)});
  auto tb0 = tensor<threadgroup MpNaxT, dextents<int, 2>, tensor_inline>(wb, dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});
  auto tb1 = tensor<threadgroup MpNaxT, dextents<int, 2>, tensor_inline>(wb + 64u * uint(BK_PAD), dextents<int, 2>{int(BK), n_rem}, array<int, 2>{1, int(BK_PAD)});
  constexpr auto desc = matmul2d_descriptor(BM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto a0 = ta.template slice<BK, dynamic_extent>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(tb0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
  auto stage_w = [&](uint slot, uint kb) {
    for (uint h2 = 0u; h2 < 2u; ++h2) {
      const uint rr = r_loc + h2 * 32u, gn = col0 + rr;
      threadgroup vec<MpNaxT, 4>* wd = reinterpret_cast<threadgroup vec<MpNaxT, 4>*>(wb + slot * (64u * uint(BK_PAD)) + rr * uint(BK_PAD) + c16 * 16u);
      if (gn < p.H) mpn_dequant16<OXIL_MPN_BITS, OXIL_MPN_GS>(rt_w, rt_s, rt_b, e_base + ulong(gn), kb + c16 * 16u, p.NI, wf16, wd);
      else { wd[0] = vec<MpNaxT, 4>(MpNaxT(0.0f)); wd[1] = vec<MpNaxT, 4>(MpNaxT(0.0f)); wd[2] = vec<MpNaxT, 4>(MpNaxT(0.0f)); wd[3] = vec<MpNaxT, 4>(MpNaxT(0.0f)); }
    }
  };
  stage_w(0u, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint buf = 0u;
  for (uint kb = 0u; kb < p.NI; kb += uint(BK)) {
    const bool has_next = (kb + uint(BK) < p.NI);
    const uint nxt = buf ^ 1u;
    if (has_next) stage_w(nxt, kb + uint(BK));
    auto sa = ta.template slice<BK, dynamic_extent>(int(kb), 0);
    if (buf == 0u) op.run(sa, tb0, acc); else op.run(sa, tb1, acc);
    if (has_next) { threadgroup_barrier(mem_flags::mem_threadgroup); buf = nxt; }
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    auto idx = acc.get_multidimensional_index(i);
    const uint m = uint(idx[1]), c = col0 + uint(idx[0]);
    if (m < nb && c < p.H) out_slots[ulong(batch_sl[m]) * ulong(p.H) + ulong(c)] = mpn_st(acc[i]);
  }
}
)";
  return src;
}

}  // namespace oxil::metal
