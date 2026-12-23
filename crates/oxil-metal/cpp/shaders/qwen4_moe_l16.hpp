#pragma once

#include <string>

namespace oxil::metal {

// 3rd Concurrent MoE Bucket (`cnt = 9..=16`, e.g. Shared Expert & hot routed experts at `L = 9..=16`):
// Eliminates 2x weight DRAM reads from splitting `cnt > 8` into two `meta_big` chunks while keeping
// `gu_big` / `down_big` (`cnt = 3..=8`) strictly 1-acc/SG so Apple7 never spills!
inline std::string build_qwen4_moe_l16_source() {
  return R"(
// Launch 2c (Indirect, L > 8): 16-pair/TG BM=16 MMA gate_up + SwiGLU (`cnt = 9..=16`, 9.3 KB SRAM).
// Grid: {1, ceil(NI/16), u_b16}, TG: {128, 1, 1}.
kernel void oxil_q4_moe_gu_big16(
    const device OxilQ4MmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* rt_w [[buffer(2)]],
    const device ushort* rt_s [[buffer(3)]],
    const device ushort* rt_b [[buffer(4)]],
    const device uint8_t* sh_w [[buffer(5)]],
    const device ushort* sh_s [[buffer(6)]],
    const device ushort* sh_b [[buffer(7)]],
    const device uint* slot_info [[buffer(8)]],
    const device uint* meta_big16 [[buffer(9)]],
    device OxilActT* act_out [[buffer(10)]],
    constant Q4MoeParams& p [[buffer(11)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u, X_STRIDE = 72u, W_STRIDE = 72u;
  const uint u = tgp.z;
  if (u >= meta_big16[35u * 3u]) return;
  const uint expert = meta_big16[u * 3u + 0u];
  const bool is_shared = (expert == 0xFFFFFFFFu);
  const uint start = meta_big16[u * 3u + 1u];
  const uint count = meta_big16[u * 3u + 2u];
  const uint tid = sg * 32u + lane;
  const uint pair_base = tgp.y * 16u;

  alignas(16) threadgroup OxilQ4MmaT x_s[2 * 16 * X_STRIDE];
  alignas(16) threadgroup OxilQ4MmaT w_s[4 * 8 * W_STRIDE];
  threadgroup uint tg_toks[16];
  if (tid < metal::min(count, 16u)) tg_toks[tid] = is_shared ? ((start - 256u) + tid) : slot_info[(start + tid) * 2u];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup OxilQ4MmaT* my_ws = w_s + sg * (8u * W_STRIDE);
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const uint is_up = sg >> 1u;
  const uint half_n = sg & 1u;
  const uint wr_loc = lane >> 2u, wc16 = lane & 3u;
  const uint col_n = pair_base + half_n * 8u + wr_loc;
  const bool col_ok = (col_n < p.NI);
  const size_t row_in_mat = (is_shared ? 0u : size_t(expert) * size_t(2u * p.NI))
      + size_t(is_up * p.NI + (col_ok ? col_n : 0u));
  const uint xr = tid >> 4u, xc4 = (tid & 15u) * 4u;
  const bool wf16 = (is_shared ? p.sh_f16 : p.rt_f16) != 0u;
#if OXIL_Q4_BF16_MMA
  const device OxilActT* x_raw = reinterpret_cast<const device OxilActT*>(x_in);
#endif
  threadgroup vec<OxilQ4MmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(my_ws + wr_loc * W_STRIDE + wc16 * 16u);

  uint buf = 0u;
  for (uint ch = 0u; ch < p.H / BK; ++ch) {
    const uint k_base = ch * BK;
    threadgroup OxilQ4MmaT* cur_xs = x_s + buf * (16u * X_STRIDE);
    for (uint mr = 0u; mr < 2u; ++mr) {
      const uint r_ld = xr + mr * 8u;
      threadgroup vec<OxilQ4MmaT, 4>* xd =
          reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(cur_xs + r_ld * X_STRIDE + xc4);
      if (r_ld < count) {
#if !OXIL_Q4_BF16_MMA
        xd[0] = reinterpret_cast<const device half4*>(
            x_in + size_t(tg_toks[r_ld]) * size_t(p.H) + size_t(k_base + xc4))[0];
#elif !OXIL_ACT_F16
        xd[0] = reinterpret_cast<const device bfloat4*>(
            x_raw + size_t(tg_toks[r_ld]) * size_t(p.H) + size_t(k_base + xc4))[0];
#else
        xd[0] = bfloat4(q4_act_ld4(x_raw + size_t(tg_toks[r_ld]) * size_t(p.H) + size_t(k_base + xc4)));
#endif
      } else {
        xd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      }
    }
    if (col_ok) {
      if (is_shared) {
        const size_t rb = size_t(p.H) * size_t(OXIL_BITS_S) / 8u, ng = size_t(p.H / uint(OXIL_GS_S));
        const uint g = (k_base + wc16 * 16u) / uint(OXIL_GS_S);
        q4_dequant16_sram<OXIL_BITS_S>(
            sh_w + row_in_mat * rb + size_t(k_base + wc16 * 16u) * size_t(OXIL_BITS_S) / 8u,
            w16_ld(sh_s[row_in_mat * ng + size_t(g)], wf16),
            w16_ld(sh_b[row_in_mat * ng + size_t(g)], wf16), wd);
      } else {
#if OXIL_BITS_R == 0
        q4_dequant16_sram<0>(
            rt_w + (row_in_mat * size_t(p.H) + size_t(k_base + wc16 * 16u)) * 2u,
            0.0f, 0.0f, wd, wf16);
#else
        const size_t rb = size_t(p.H) * size_t(OXIL_BITS_R) / 8u, ng = size_t(p.H / uint(OXIL_GS_R));
        const uint g = (k_base + wc16 * 16u) / uint(OXIL_GS_R);
        q4_dequant16_sram<OXIL_BITS_R>(
            rt_w + row_in_mat * rb + size_t(k_base + wc16 * 16u) * size_t(OXIL_BITS_R) / 8u,
            w16_ld(rt_s[row_in_mat * ng + size_t(g)], wf16),
            w16_ld(rt_b[row_in_mat * ng + size_t(g)], wf16), wd);
#endif
      }
    } else {
      wd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[1] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      wd[2] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[3] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilQ4Sgm xm0, xm1, wm;
      simdgroup_load(xm0, cur_xs + uint(c) * 8u, X_STRIDE);
      simdgroup_load(xm1, cur_xs + 8u * X_STRIDE + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, xm0, wm, acc0);
      simdgroup_multiply_accumulate(acc1, xm1, wm, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* o_s = reinterpret_cast<threadgroup float*>(w_s);
  simdgroup_store(acc0, o_s + sg * 64u, 8u);
  simdgroup_store(acc1, o_s + 256u + sg * 64u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint row_off = (sg >> 1u) * 8u;
  const threadgroup float* gp = o_s + (sg >> 1u) * 256u + half_n * 64u;
  const threadgroup float* up = gp + 128u;
  for (uint e = lane; e < 64u; e += 32u) {
    const uint m = row_off + (e >> 3u);
    const uint col = pair_base + half_n * 8u + (e & 7u);
    if (m < count && col < p.NI) {
#if !OXIL_Q4_BF16_MMA
      const float sc = x_unscale[tg_toks[m]];
      act_out[size_t(start + m) * size_t(p.NI) + size_t(col)] = q4_moe_swiglu_val(gp[e] * sc, up[e] * sc);
#else
      act_out[size_t(start + m) * size_t(p.NI) + size_t(col)] = q4_moe_swiglu_val(gp[e], up[e]);
#endif
    }
  }
}

// Launch 3c (Indirect, L > 8): WN=4 BM=16 BN=32 MMA down_proj (`cnt = 9..=16`, 9.3 KB SRAM).
// Grid: {1, ceil(H/32), u_b16}, TG: {128, 1, 1}.
kernel void oxil_q4_moe_down_big16(
    const device OxilActT* act [[buffer(0)]],
    const device uint8_t* rt_w [[buffer(1)]],
    const device ushort* rt_s [[buffer(2)]],
    const device ushort* rt_b [[buffer(3)]],
    const device uint8_t* sh_w [[buffer(4)]],
    const device ushort* sh_s [[buffer(5)]],
    const device ushort* sh_b [[buffer(6)]],
    const device uint* meta_big16 [[buffer(7)]],
    device OxilActT* out_slots [[buffer(8)]],
    constant Q4MoeParams& p [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u, X_STRIDE = 72u, W_STRIDE = 72u;
  const uint u = tgp.z;
  if (u >= meta_big16[35u * 3u]) return;
  const uint expert = meta_big16[u * 3u + 0u];
  const bool is_shared = (expert == 0xFFFFFFFFu);
  const uint start = meta_big16[u * 3u + 1u];
  const uint count = meta_big16[u * 3u + 2u];
  const uint tid = sg * 32u + lane;
  const uint h_sg = tgp.y * 32u + sg * 8u;
  const uint wr_loc = lane >> 2u, wc16 = lane & 3u;
  const uint out_col = h_sg + wr_loc;
  const bool col_ok = (out_col < p.H);
  const size_t e_base = is_shared ? 0u : size_t(expert) * size_t(p.H);
  const size_t row = e_base + size_t(col_ok ? out_col : 0u);
  const uint xr = tid >> 4u, xc4 = (tid & 15u) * 4u;

  alignas(16) threadgroup OxilQ4MmaT x_s[2 * 16 * X_STRIDE];
  alignas(16) threadgroup OxilQ4MmaT w_s[4 * 8 * W_STRIDE];
  threadgroup OxilQ4MmaT* my_ws = w_s + sg * (8u * W_STRIDE);

#if !OXIL_Q4_BF16_MMA
  threadgroup float x_inv[16], x_unscale[16];
  for (uint mr = 0u; mr < 2u; ++mr) {
    const uint r_scan = xr + mr * 8u;
    float mx = 0.0f;
    if (r_scan < count) {
      const device OxilActT* ap = act + size_t(start + r_scan) * size_t(p.NI) + size_t(xc4);
      for (uint k_base = 0u; k_base < p.NI; k_base += BK) {
        const float4 fv = metal::abs(q4_act_ld4(ap + size_t(k_base)));
        mx = metal::max(mx, metal::max(metal::max(fv.x, fv.y), metal::max(fv.z, fv.w)));
      }
    }
    mx = q4_half_simd_max(mx);
    if ((tid & 15u) == 0u) {
      x_inv[r_scan] = (r_scan < count && mx > 1e-30f) ? (1024.0f / mx) : 0.0f;
      x_unscale[r_scan] = (r_scan < count && mx > 1e-30f) ? (mx / (1024.0f * 64.0f)) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

  const bool wf16 = (is_shared ? p.sh_f16 : p.rt_f16) != 0u;
  threadgroup vec<OxilQ4MmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(my_ws + wr_loc * W_STRIDE + wc16 * 16u);
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  uint buf = 0u;
  for (uint k_base = 0u; k_base < p.NI; k_base += BK) {
    threadgroup OxilQ4MmaT* cur_xs = x_s + buf * (16u * X_STRIDE);
    for (uint mr = 0u; mr < 2u; ++mr) {
      const uint r_ld = xr + mr * 8u;
      threadgroup vec<OxilQ4MmaT, 4>* xd =
          reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(cur_xs + r_ld * X_STRIDE + xc4);
      if (r_ld < count) {
        const device OxilActT* ap = act + size_t(start + r_ld) * size_t(p.NI) + size_t(k_base + xc4);
#if !OXIL_Q4_BF16_MMA
        xd[0] = half4(q4_act_ld4(ap) * x_inv[r_ld]);
#elif !OXIL_ACT_F16
        xd[0] = reinterpret_cast<const device bfloat4*>(ap)[0];
#else
        xd[0] = bfloat4(q4_act_ld4(ap));
#endif
      } else {
        xd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      }
    }
    if (col_ok) {
      const uint k0 = k_base + wc16 * 16u;
      if (is_shared) {
        const size_t rb = size_t(p.NI) * size_t(OXIL_BITS_S) / 8u, ng = size_t(p.NI / uint(OXIL_GS_S));
        const uint g = k0 / uint(OXIL_GS_S);
        q4_dequant16_sram<OXIL_BITS_S>(
            sh_w + row * rb + size_t(k0) * size_t(OXIL_BITS_S) / 8u,
            w16_ld(sh_s[row * ng + size_t(g)], wf16), w16_ld(sh_b[row * ng + size_t(g)], wf16), wd);
      } else {
#if OXIL_BITS_R == 0
        q4_dequant16_sram<0>(
            rt_w + (row * size_t(p.NI) + size_t(k0)) * 2u, 0.0f, 0.0f, wd, wf16);
#else
        const size_t rb = size_t(p.NI) * size_t(OXIL_BITS_R) / 8u, ng = size_t(p.NI / uint(OXIL_GS_R));
        const uint g = k0 / uint(OXIL_GS_R);
        q4_dequant16_sram<OXIL_BITS_R>(
            rt_w + row * rb + size_t(k0) * size_t(OXIL_BITS_R) / 8u,
            w16_ld(rt_s[row * ng + size_t(g)], wf16), w16_ld(rt_b[row * ng + size_t(g)], wf16), wd);
#endif
      }
    } else {
      wd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[1] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      wd[2] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[3] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilQ4Sgm xm0, xm1, wm;
      simdgroup_load(xm0, cur_xs + uint(c) * 8u, X_STRIDE);
      simdgroup_load(xm1, cur_xs + 8u * X_STRIDE + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, xm0, wm, acc0);
      simdgroup_multiply_accumulate(acc1, xm1, wm, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup float* my_o = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc0, my_o, 8u);
  simdgroup_store(acc1, my_o + 64u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint m0 = e >> 3u;
    const uint m1 = m0 + 8u;
    const uint col = h_sg + (e & 7u);
    if (m0 < count && col < p.H) {
#if !OXIL_Q4_BF16_MMA
      out_slots[size_t(start + m0) * size_t(p.H) + size_t(col)] = act_st(my_o[e] * x_unscale[m0]);
#else
      out_slots[size_t(start + m0) * size_t(p.H) + size_t(col)] = act_st(my_o[e]);
#endif
    }
    if (m1 < count && col < p.H) {
#if !OXIL_Q4_BF16_MMA
      out_slots[size_t(start + m1) * size_t(p.H) + size_t(col)] = act_st(my_o[64u + e] * x_unscale[m1]);
#else
      out_slots[size_t(start + m1) * size_t(p.H) + size_t(col)] = act_st(my_o[64u + e]);
#endif
    }
  }
}
)";
}

}  // namespace oxil::metal
