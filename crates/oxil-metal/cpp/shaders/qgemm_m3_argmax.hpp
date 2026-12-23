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
  constexpr uint BM_TILE = OXIL_L16 ? 16u : 8u;
  const uint m_base = tgp.x * BM_TILE;
  if (m_base >= p.M) return;
  const uint tid = sg * 32u + lane;
  const uint m_lo = min(8u, p.M - m_base);
#if OXIL_L16
  const uint m_hi = (p.M > m_base + 8u) ? min(8u, p.M - (m_base + 8u)) : 0u;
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
  const size_t src_r = ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const device uint8_t* wp = w + src_r * w_row_bytes + size_t(c16 * 16u) * size_t(OXIL_BITS) / 8u;
  const device OxilStorageT* sp = scales + src_r * n_groups;
  const device OxilStorageT* bp = biases + src_r * n_groups;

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
#if OXIL_BITS == 4
  if ((p.K & 127u) == 0u && (ulong(w) & 7ULL) == 0ULL) {
    const uint col_sub = ((c16 & 1u) * 2u + (c16 >> 1u)) * 16u;
    threadgroup vec<OxilMmaT, 4>* wd_sub =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + col_sub);
    const device uint8_t* wp128 = w + src_r * w_row_bytes + size_t(c16 * 16u);
    for (uint k_base = 0u; k_base < p.K; k_base += 128u) {
      const uint4 wv = ok ? oxil_ld_u4_a8(wp128) : uint4(0u);
      const uint2 sh_hi = uint2(simd_shuffle_xor(wv.z, 2), simd_shuffle_xor(wv.w, 2));
      const uint2 sh_lo = uint2(simd_shuffle_xor(wv.x, 2), simd_shuffle_xor(wv.y, 2));
      const uint2 w_c[2] = {
          ((c16 & 2u) == 0u) ? wv.xy : sh_hi,
          ((c16 & 2u) == 0u) ? sh_lo : wv.zw};
      wp128 += 64u;
#pragma unroll
      for (uint h = 0u; h < 2u; ++h) {
        const uint k_cur = k_base + h * 64u;
#if OXIL_L16
        threadgroup OxilMmaT* cur_xs = x_s + buf * (16u * X_STRIDE);
#else
        threadgroup OxilMmaT* cur_xs = x_s + buf * (8u * X_STRIDE);
#endif
        threadgroup vec<OxilMmaT, 4>* xd =
            reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + xr * X_STRIDE + xc4);
#if OXIL_USE_BF16_HW
        if (m_base + xr < p.M) {
          const ushort4 xv = reinterpret_cast<const device ushort4*>(
              x_raw + size_t(m_base + xr) * size_t(p.K) + size_t(k_cur + xc4))[0];
          xd[0] = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
        } else {
          xd[0] = bfloat4(0.0bf);
        }
#else
        xd[0] = reinterpret_cast<const device half4*>(
            x_in + size_t(m_base + xr) * size_t(p.K) + size_t(k_cur + xc4))[0];
#endif
#if OXIL_L16
        threadgroup vec<OxilMmaT, 4>* xd1 =
            reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + (8u + xr) * X_STRIDE + xc4);
#if OXIL_USE_BF16_HW
        if (m_base + 8u + xr < p.M) {
          const ushort4 xv1 = reinterpret_cast<const device ushort4*>(
              x_raw + size_t(m_base + 8u + xr) * size_t(p.K) + size_t(k_cur + xc4))[0];
          xd1[0] = x_f16 ? bfloat4(as_type<half4>(xv1)) : as_type<bfloat4>(xv1);
        } else {
          xd1[0] = bfloat4(0.0bf);
        }
#else
        xd1[0] = reinterpret_cast<const device half4*>(
            x_in + size_t(m_base + 8u + xr) * size_t(p.K) + size_t(k_cur + xc4))[0];
#endif
#endif
        if (ok) {
          const uint g = (k_cur + col_sub) / uint(OXIL_GS);
          oxil_dequant16_q4_u2(w_c[h], oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), wd_sub);
        } else {
          wd_sub[0] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd_sub[1] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
          wd_sub[2] = vec<OxilMmaT, 4>(OxilMmaT(0.0f)); wd_sub[3] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
      }
    }
  } else
#endif
  for (uint k_base = 0u; k_base < p.K; k_base += BK) {
#if OXIL_L16
    threadgroup OxilMmaT* cur_xs = x_s + buf * (16u * X_STRIDE);
#else
    threadgroup OxilMmaT* cur_xs = x_s + buf * (8u * X_STRIDE);
#endif
    threadgroup vec<OxilMmaT, 4>* xd =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + xr * X_STRIDE + xc4);
#if OXIL_USE_BF16_HW
    if (m_base + xr < p.M) {
      const ushort4 xv = reinterpret_cast<const device ushort4*>(
          x_raw + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
      xd[0] = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
    } else {
      xd[0] = bfloat4(0.0bf);
    }
#else
    xd[0] = reinterpret_cast<const device half4*>(
        x_in + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
#endif
#if OXIL_L16
    threadgroup vec<OxilMmaT, 4>* xd1 =
        reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(cur_xs + (8u + xr) * X_STRIDE + xc4);
#if OXIL_USE_BF16_HW
    if (m_base + 8u + xr < p.M) {
      const ushort4 xv1 = reinterpret_cast<const device ushort4*>(
          x_raw + size_t(m_base + 8u + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
      xd1[0] = x_f16 ? bfloat4(as_type<half4>(xv1)) : as_type<bfloat4>(xv1);
    } else {
      xd1[0] = bfloat4(0.0bf);
    }
#else
    xd1[0] = reinterpret_cast<const device half4*>(
        x_in + size_t(m_base + 8u + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
      const uint gtok0 = m_base + tok;
#if OXIL_USE_BF16_HW
      float v = (col < p.N) ? out_s[tok * 32u + lane] : -FLT_MAX;
#else
      float v = (col < p.N) ? (out_s[tok * 32u + lane] * x_unscale[gtok0]) : -FLT_MAX;
#endif
      uint id = (col < p.N) ? oxil_map_row(col, p) : 0xFFFFFFFFu;
      for (ushort d = 16; d >= 1; d >>= 1) {
        float ov = simd_shuffle_down(v, d);
        uint oi = simd_shuffle_down(id, d);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (lane == 0u) {
        tile_vals[size_t(gtok0) * size_t(n_tiles) + size_t(tgp.y)] = v;
        tile_ids[size_t(gtok0) * size_t(n_tiles) + size_t(tgp.y)] = id;
      }
    }
#if OXIL_L16
    if (tok < m_hi) {
      const uint gtok = m_base + 8u + tok;
#if OXIL_USE_BF16_HW
      float v = (col < p.N) ? out_s[256u + tok * 32u + lane] : -FLT_MAX;
#else
      float v = (col < p.N) ? (out_s[256u + tok * 32u + lane] * x_unscale[gtok]) : -FLT_MAX;
#endif
      uint id = (col < p.N) ? oxil_map_row(col, p) : 0xFFFFFFFFu;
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

#if OXIL_BITS == 4
// Apple7/8/9 M=3..8 100%-transpose=false Q4 fused lm_head + 64-col tile-argmax (`BM=8, BN=64, BK=64`).
// Matches `oxil_qgemm_q4_yt_m8_n64` speed (148 GB/s vs 133 GB/s wn4) with 2x fewer stage-2 tiles!
kernel void oxil_lm_head_argmax_q4_yt_m8_n64(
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
  constexpr uint W_STRIDE = 68u;
  constexpr uint X_STRIDE = 8u;
  const uint m_base = tgp.x * 8u;
  if (m_base >= p.M) return;
  const uint m_lo = min(8u, p.M - m_base);
  const uint n_tile = tgp.y * 64u;
  const uint n_sg = n_tile + sg * 16u;
  const uint tid = sg * 32u + lane;

  alignas(16) threadgroup OxilMmaT x_s[2 * 64 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr = tid >> 4u;
  const uint xc4 = (tid & 15u) * 4u;
  const uint r_loc = lane >> 1u;
  const uint c32 = lane & 1u;
  const uint out_r = n_sg + r_loc;
  const bool ok = (out_r < p.N);
  const size_t src_r = ok ? size_t(oxil_map_row(out_r, p)) : 0u;
  const size_t w_row_bytes = size_t(p.K) >> 1u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + src_r * w_row_bytes + size_t(c32) * 16u;
  const device OxilStorageT* sp = scales + src_r * n_groups;
  const device OxilStorageT* bp = biases + src_r * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c32 * 32u);

  const bool x_f16 = ((p.flags & 1u) != 0u);
  const bool w_f16 = ((p.flags & 2u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint buf = 0u;

  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
#if OXIL_USE_BF16_HW
    vec<OxilMmaT, 4> h = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    if (m_base + xr < p.M) {
      const ushort4 xv = reinterpret_cast<const device ushort4*>(
          reinterpret_cast<const device ushort*>(x_in) + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + xc4))[0];
      h = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
    }
#else
    (void)x_f16;
    const vec<OxilMmaT, 4> h = (m_base + xr < p.M)
        ? reinterpret_cast<const device vec<OxilMmaT, 4>*>(
            x_in + size_t(m_base + xr) * size_t(p.K) + size_t(k_base + xc4))[0]
        : vec<OxilMmaT, 4>(OxilMmaT(0.0f));
#endif
    cur_xs[(xc4 + 0u) * X_STRIDE + xr] = h.x;
    cur_xs[(xc4 + 1u) * X_STRIDE + xr] = h.y;
    cur_xs[(xc4 + 2u) * X_STRIDE + xr] = h.z;
    cur_xs[(xc4 + 3u) * X_STRIDE + xr] = h.w;

    if (ok) {
      const uint4 wv = oxil_ld_u4_a8(wp);
      const uint g = (k_base + c32 * 32u) >> G_SHIFT;
      const float sf = oxil_ld16(sp[g], w_f16);
      const float bf = oxil_ld16(bp[g], w_f16);
      oxil_dequant16_q4_u2(wv.xy, sf, bf, wd);
      oxil_dequant16_q4_u2(wv.zw, sf, bf, wd + 4u);
      wp += 32u;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) wd[i] = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm0, wm1;
      simdgroup_load(xm, cur_xs + uint(c) * 8u * X_STRIDE, X_STRIDE);
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc0, wm0, xm, acc0);
      simdgroup_multiply_accumulate(acc1, wm1, xm, acc1);
    }
    if (k_base + 64u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc0, out_s + (sg * 16u + 0u) * 8u, 8u);
  simdgroup_store(acc1, out_s + (sg * 16u + 8u) * 8u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_tiles = (p.N + 63u) / 64u;
  const uint c0 = lane;
  const uint c1 = lane + 32u;
  const uint gcol0 = n_tile + c0;
  const uint gcol1 = n_tile + c1;
  for (uint it = 0u; it < 2u; ++it) {
    const uint tok = sg + it * 4u;
    if (tok < m_lo) {
      const uint gtok = m_base + tok;
#if OXIL_USE_BF16_HW
      const float u0 = 1.0f;
#else
      const float u0 = x_unscale[gtok];
#endif
      const float v0 = (gcol0 < p.N) ? (out_s[c0 * 8u + tok] * u0) : -FLT_MAX;
      const float v1 = (gcol1 < p.N) ? (out_s[c1 * 8u + tok] * u0) : -FLT_MAX;
      const uint id0 = (gcol0 < p.N) ? oxil_map_row(gcol0, p) : 0xFFFFFFFFu;
      const uint id1 = (gcol1 < p.N) ? oxil_map_row(gcol1, p) : 0xFFFFFFFFu;
      float v = (v1 > v0) ? v1 : v0;
      uint id = (v1 > v0) ? id1 : id0;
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
  }
}
#endif
)";
}

}  // namespace oxil::metal
