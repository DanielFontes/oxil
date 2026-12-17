#pragma once

#include <string>

namespace oxil::metal {

// Zero-threadgroup-barrier SG-private fused `lm_head + tile-argmax` (Stage 1 + Stage 2).
// Appended inside `build_qgemm_m3_source` (shares `OxilMmaT`, `oxil_dequant16_fast`, `QgemmParams`).
inline std::string build_qgemm_m3_argmax_source() {
  return R"(
// 1-acc/SG (`L<=8`) & 2-acc/SG (`L=9..16`) Fused lm_head + 32-col Tile-Argmax (`WN=4, TG=128, BN_TG=32`).
// - `OXIL_L16 == 0` (`M <= 8`): 1 `acc0`/SG (avoids Apple7 2-acc occupancy cliff!), 32-col tiles (2x fewer tiles!).
// - `OXIL_L16 == 1` (`M = 9..16`): `acc0 + acc1`, 32-col tiles.
// - Apple9+ (`OXIL_USE_BF16_HW=1`): reads raw `x` directly (ZERO `prescale_x`!).
// - Apple7/8 (`OXIL_USE_BF16_HW=0`): reads pre-scaled `x_mma` + `x_unscale` (1 single 5us prescale across 248K rows!).
kernel void oxil_lm_head_argmax_stage1(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device float* tile_vals [[buffer(5)]],
    device uint* tile_ids [[buffer(6)]],
    constant QgemmParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u;
  constexpr uint X_STRIDE = 72u;
  constexpr uint W_STRIDE = 72u;
  const uint tid = sg * 32u + lane;
  const uint m_lo = min(8u, p.M);
#if OXIL_L16
  const uint m_hi = (p.M > 8u) ? min(8u, p.M - 8u) : 0u;
  alignas(16) threadgroup OxilMmaT x_s[2 * 16 * X_STRIDE];
#else
  alignas(16) threadgroup OxilMmaT x_s[2 * 8 * X_STRIDE];
#endif
  const uint n_tile = tgp.y * 32u;
  const uint n_sg = n_tile + sg * 8u;
  alignas(16) threadgroup OxilMmaT sg_w[4 * 8 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (8u * W_STRIDE);

  const uint xr = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  const uint r_loc = lane >> 2u;
  const uint c16 = lane & 3u;
  const size_t w_row_bytes = size_t(p.K) * size_t(OXIL_BITS) / 8u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  constexpr size_t W_STEP = size_t(BK) * size_t(OXIL_BITS) / 8u;

  const uint out_r = n_sg + r_loc;
  const bool ok = (out_r < p.N);
  const device uint8_t* wp = w + size_t(ok ? out_r : 0u) * w_row_bytes + size_t(c16 * 16u) * size_t(OXIL_BITS) / 8u;
  const device OxilStorageT* sp = scales + size_t(ok ? out_r : 0u) * n_groups;
  const device OxilStorageT* bp = biases + size_t(ok ? out_r : 0u) * n_groups;

  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c16 * 16u);
  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#if OXIL_L16
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

#if OXIL_USE_BF16_HW
  const bool x_f16 = ((p.flags & 1u) != 0u);
  const device ushort* x_raw = reinterpret_cast<const device ushort*>(x_in);
#endif
  const bool w_f16 = ((p.flags & 2u) != 0u);
  uint buf = 0u;
  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
#if OXIL_L16
    threadgroup OxilMmaT* cur_xs = x_s + buf * (16u * X_STRIDE);
#else
    threadgroup OxilMmaT* cur_xs = x_s + buf * (8u * X_STRIDE);
#endif
    threadgroup vec<OxilMmaT, 4>* xd =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + xr * X_STRIDE + xc4);
#if OXIL_USE_BF16_HW
    if (xr < p.M) {
      const ushort4 xv = reinterpret_cast<const device ushort4*>(
          x_raw + size_t(xr) * size_t(p.K) + size_t(k_base + xc4))[0];
      xd[0] = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
    } else {
      xd[0] = bfloat4(0.0bf);
    }
#else
    xd[0] = reinterpret_cast<const device half4*>(
        x_in + size_t(xr) * size_t(p.K) + size_t(k_base + xc4))[0];
#endif
#if OXIL_L16
    threadgroup vec<OxilMmaT, 4>* xd1 =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + (8u + xr) * X_STRIDE + xc4);
#if OXIL_USE_BF16_HW
    if (8u + xr < p.M) {
      const ushort4 xv1 = reinterpret_cast<const device ushort4*>(
          x_raw + size_t(8u + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
      xd1[0] = x_f16 ? bfloat4(as_type<half4>(xv1)) : as_type<bfloat4>(xv1);
    } else {
      xd1[0] = bfloat4(0.0bf);
    }
#else
    xd1[0] = reinterpret_cast<const device half4*>(
        x_in + size_t(8u + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
#endif
#endif
    if (ok) {
      const uint g = (k_base + c16 * 16u) / uint(OXIL_GS);
      oxil_dequant16_fast(wp, oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), wd);
    } else {
      wd[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
      wd[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm;
      simdgroup_load(xm, cur_xs + uint(c) * 8u, X_STRIDE);
      simdgroup_load(wm, my_ws + uint(c) * 8u, W_STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, xm, wm, acc0);
#if OXIL_L16
      if (m_hi > 0u) {
        simdgroup_load(xm, cur_xs + 8u * X_STRIDE + uint(c) * 8u, X_STRIDE);
        simdgroup_multiply_accumulate(acc1, xm, wm, acc1);
      }
#endif
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    wp += W_STEP;
    buf ^= 1u;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc0, out_s + sg * 8u, 32u);
#if OXIL_L16
  if (m_hi > 0u) simdgroup_store(acc1, out_s + 256u + sg * 8u, 32u);
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_tiles = (p.N + 31u) / 32u;
  const uint col = n_tile + lane;
  for (uint it = 0u; it < 2u; ++it) {
    const uint tok = sg + it * 4u;
    if (tok < m_lo) {
#if OXIL_USE_BF16_HW
      float v = (col < p.N) ? out_s[tok * 32u + lane] : -FLT_MAX;
#else
      float v = (col < p.N) ? (out_s[tok * 32u + lane] * x_unscale[tok]) : -FLT_MAX;
#endif
      uint id = (col < p.N) ? col : 0xFFFFFFFFu;
      for (ushort d = 16; d >= 1; d >>= 1) {
        float ov = simd_shuffle_down(v, d);
        uint oi = simd_shuffle_down(id, d);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (lane == 0u) {
        tile_vals[size_t(tok) * size_t(n_tiles) + size_t(tgp.y)] = v;
        tile_ids[size_t(tok) * size_t(n_tiles) + size_t(tgp.y)] = id;
      }
    }
#if OXIL_L16
    if (tok < m_hi) {
      const uint gtok = 8u + tok;
#if OXIL_USE_BF16_HW
      float v = (col < p.N) ? out_s[256u + tok * 32u + lane] : -FLT_MAX;
#else
      float v = (col < p.N) ? (out_s[256u + tok * 32u + lane] * x_unscale[gtok]) : -FLT_MAX;
#endif
      uint id = (col < p.N) ? col : 0xFFFFFFFFu;
      for (ushort d = 16; d >= 1; d >>= 1) {
        float ov = simd_shuffle_down(v, d);
        uint oi = simd_shuffle_down(id, d);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (lane == 0u) {
        tile_vals[size_t(gtok) * size_t(n_tiles) + size_t(tgp.y)] = v;
        tile_ids[size_t(gtok) * size_t(n_tiles) + size_t(tgp.y)] = id;
      }
    }
#endif
  }
}

kernel void oxil_lm_head_argmax_stage2(
    const device float* tile_vals [[buffer(0)]],
    const device uint* tile_ids [[buffer(1)]],
    device uint* argmax_out [[buffer(2)]],
    constant uint& n_tiles [[buffer(3)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  float best_v = -FLT_MAX;
  uint best_id = 0xFFFFFFFFu;
  const size_t base = size_t(tok) * size_t(n_tiles);
  for (uint i = tid; i < n_tiles; i += 256u) {
    float v = tile_vals[base + i];
    uint id = tile_ids[base + i];
    if (v > best_v || (v == best_v && id < best_id)) { best_v = v; best_id = id; }
  }
  for (ushort d = 16; d >= 1; d >>= 1) {
    float ov = simd_shuffle_down(best_v, d);
    uint oi = simd_shuffle_down(best_id, d);
    if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
  }
  threadgroup float sv[8];
  threadgroup uint si[8];
  if (lane == 0u) { sv[sg] = best_v; si[sg] = best_id; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? sv[lane] : -FLT_MAX;
    uint id = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
    for (ushort d = 4; d >= 1; d >>= 1) {
      float ov = simd_shuffle_down(v, d);
      uint oi = simd_shuffle_down(id, d);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0u) argmax_out[tok] = id;
  }
}
)";
}

}  // namespace oxil::metal
