#pragma once

#include <string>

namespace oxil::metal {

// Elementwise + fused-prescale ops for 1-CB `DFlash2` execution (embed, RMSNorm, add, SwiGLU, grouped conv).
inline std::string build_dflash_1cb_ops_source() {
  return R"(
struct EmbedParams {
  uint anchor_id;
  uint mask_id;
  uint block_size;
  uint H;
  uint bits;      // 0 = dense 16-bit, else {2,3,4,5,6,8} affine
  uint gs;
  uint is_f16;    // 0 = BF16 weights/scales/biases, 1 = F16
  uint pad;
};

inline uint unpack_q_elem(const device uint8_t* row, uint k, uint bits) {
  const uint bit_pos = k * bits;
  const uint byte_pos = bit_pos >> 3u;
  const uint shift = bit_pos & 7u;
  const uint mask = (1u << bits) - 1u;
  uint w = uint(row[byte_pos]);
  if (shift + bits > 8u) w |= uint(row[byte_pos + 1u]) << 8u;
  return (w >> shift) & mask;
}

// Grid: {1, block_size, 1}, TG: {256, 1, 1}.
kernel void oxil_dflash_embed_block(
    const device uint8_t* w [[buffer(0)]],
    const device ushort* scales [[buffer(1)]],
    const device ushort* biases [[buffer(2)]],
    device OxilBfT* out [[buffer(3)]],
    constant EmbedParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint slot = tgp.y;
  const uint tok_id = (slot == 0u) ? p.anchor_id : p.mask_id;
  const bool f16 = (p.is_f16 != 0u);
  device OxilBfT* dst = out + size_t(slot) * size_t(p.H);
  if (p.bits == 0u) {
    const device ushort* src = reinterpret_cast<const device ushort*>(w) + size_t(tok_id) * size_t(p.H);
    for (uint c = tid; c < p.H; c += 256u) dst[c] = bf_st(bf_or_f16_ld(src[c], f16));
  } else {
    const size_t row_bytes = size_t(p.H) * size_t(p.bits) / 8u;
    const size_t n_groups = size_t(p.H / p.gs);
    const device uint8_t* wr = w + size_t(tok_id) * row_bytes;
    const device ushort* sr = scales + size_t(tok_id) * n_groups;
    const device ushort* br = biases + size_t(tok_id) * n_groups;
    for (uint c = tid; c < p.H; c += 256u) {
      const uint g = c / p.gs;
      const float q = float(unpack_q_elem(wr, c, p.bits));
      dst[c] = bf_st(fma(q, bf_or_f16_ld(sr[g], f16), bf_or_f16_ld(br[g], f16)));
    }
  }
}

struct RmsParams {
  uint H;
  float eps;
  uint zero_centered;  // 0: w[c], 1: (1.0f + w[c])
  uint norms_is_f16;
  uint rows;
  uint skip_rows;      // rows < skip_rows are not emitted to x_mma (e.g. anchor row before proposal_hs)
  uint emit_prescale;  // Apple7/8: also write bit-exact prescaled x_mma + x_unscale (+ pad rows)
  uint pad0;
};

// Grid: {1, max(rows, skip_rows + pad_rows), 1}, TG: {256, 1, 1}.
kernel void oxil_rmsnorm_bf16(
    const device OxilBfT* x [[buffer(0)]],
    const device ushort* w [[buffer(1)]],
    device OxilBfT* y [[buffer(2)]],
    device half* x_mma [[buffer(3)]],
    device float* x_unscale [[buffer(4)]],
    constant RmsParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
#if !OXIL_USE_BF16_HW
  if (row >= p.rows) {
    if (p.emit_prescale != 0u && row >= p.skip_rows) {
      const uint dst_r = row - p.skip_rows;
      device half* xm = x_mma + size_t(dst_r) * size_t(p.H);
      for (uint c = tid; c < p.H; c += 256u) xm[c] = half(0.0h);
      if (tid == 0u) x_unscale[dst_r] = 0.0f;
    }
    return;
  }
#else
  if (row >= p.rows) return;
#endif
  const device OxilBfT* xr = x + size_t(row) * size_t(p.H);
  device OxilBfT* yr = y + size_t(row) * size_t(p.H);
  const bool nf16 = (p.norms_is_f16 != 0u);
  threadgroup float sm[8];

  if (p.H == 2048u) {
    const float v0 = bf_ld(xr[tid +    0u]), v1 = bf_ld(xr[tid +  256u]);
    const float v2 = bf_ld(xr[tid +  512u]), v3 = bf_ld(xr[tid +  768u]);
    const float v4 = bf_ld(xr[tid + 1024u]), v5 = bf_ld(xr[tid + 1280u]);
    const float v6 = bf_ld(xr[tid + 1536u]), v7 = bf_ld(xr[tid + 1792u]);
    float ss = fma(v0, v0, fma(v1, v1, fma(v2, v2, fma(v3, v3,
               fma(v4, v4, fma(v5, v5, fma(v6, v6, v7 * v7)))))));
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((sm[0] + sm[1]) + (sm[2] + sm[3])) + ((sm[4] + sm[5]) + (sm[6] + sm[7]));
    const float inv = metal::rsqrt(tot * (1.0f / 2048.0f) + p.eps);
    const float add_w = (p.zero_centered != 0u) ? 1.0f : 0.0f;
    const OxilBfT o0 = bf_st(v0 * inv * (add_w + bf_or_f16_ld(w[tid +    0u], nf16)));
    const OxilBfT o1 = bf_st(v1 * inv * (add_w + bf_or_f16_ld(w[tid +  256u], nf16)));
    const OxilBfT o2 = bf_st(v2 * inv * (add_w + bf_or_f16_ld(w[tid +  512u], nf16)));
    const OxilBfT o3 = bf_st(v3 * inv * (add_w + bf_or_f16_ld(w[tid +  768u], nf16)));
    const OxilBfT o4 = bf_st(v4 * inv * (add_w + bf_or_f16_ld(w[tid + 1024u], nf16)));
    const OxilBfT o5 = bf_st(v5 * inv * (add_w + bf_or_f16_ld(w[tid + 1280u], nf16)));
    const OxilBfT o6 = bf_st(v6 * inv * (add_w + bf_or_f16_ld(w[tid + 1536u], nf16)));
    const OxilBfT o7 = bf_st(v7 * inv * (add_w + bf_or_f16_ld(w[tid + 1792u], nf16)));
    yr[tid +    0u] = o0; yr[tid +  256u] = o1; yr[tid +  512u] = o2; yr[tid +  768u] = o3;
    yr[tid + 1024u] = o4; yr[tid + 1280u] = o5; yr[tid + 1536u] = o6; yr[tid + 1792u] = o7;
#if !OXIL_USE_BF16_HW
    if (p.emit_prescale != 0u && row >= p.skip_rows) {
      const float y0 = bf_ld(o0), y1 = bf_ld(o1), y2 = bf_ld(o2), y3 = bf_ld(o3);
      const float y4 = bf_ld(o4), y5 = bf_ld(o5), y6 = bf_ld(o6), y7 = bf_ld(o7);
      const float m0 = metal::max(metal::max(metal::abs(y0), metal::abs(y1)), metal::max(metal::abs(y2), metal::abs(y3)));
      const float m1 = metal::max(metal::max(metal::abs(y4), metal::abs(y5)), metal::max(metal::abs(y6), metal::abs(y7)));
      const float lm = simd_max(metal::max(m0, m1));
      threadgroup float smm[8];
      if (lane == 0u) smm[sg] = lm;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float gmax = metal::max(metal::max(metal::max(smm[0], smm[1]), metal::max(smm[2], smm[3])),
                                    metal::max(metal::max(smm[4], smm[5]), metal::max(smm[6], smm[7])));
      const float inv_a = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
      const uint dst_r = row - p.skip_rows;
      if (tid == 0u) x_unscale[dst_r] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
      device half* xm = x_mma + size_t(dst_r) * 2048u;
      xm[tid +    0u] = half(y0 * inv_a); xm[tid +  256u] = half(y1 * inv_a);
      xm[tid +  512u] = half(y2 * inv_a); xm[tid +  768u] = half(y3 * inv_a);
      xm[tid + 1024u] = half(y4 * inv_a); xm[tid + 1280u] = half(y5 * inv_a);
      xm[tid + 1536u] = half(y6 * inv_a); xm[tid + 1792u] = half(y7 * inv_a);
    }
#endif
    return;
  }

  float ss = 0.0f;
  for (uint c = tid; c < p.H; c += 256u) {
    const float v = bf_ld(xr[c]);
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  if (lane == 0u) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int i = 0; i < 8; ++i) total += sm[i];
  const float inv = metal::rsqrt(total / float(p.H) + p.eps);
  float lmax = 0.0f;
  for (uint c = tid; c < p.H; c += 256u) {
    const float wv = bf_or_f16_ld(w[c], nf16);
    const float wt = (p.zero_centered != 0u) ? (1.0f + wv) : wv;
    const OxilBfT o = bf_st(bf_ld(xr[c]) * inv * wt);
    yr[c] = o;
#if !OXIL_USE_BF16_HW
    lmax = metal::max(lmax, metal::abs(bf_ld(o)));
#endif
  }
#if !OXIL_USE_BF16_HW
  if (p.emit_prescale != 0u && row >= p.skip_rows) {
    const float lm = simd_max(lmax);
    threadgroup float smm[8];
    if (lane == 0u) smm[sg] = lm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = smm[0];
    for (int i = 1; i < 8; ++i) gmax = metal::max(gmax, smm[i]);
    const float inv_a = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
    const uint dst_r = row - p.skip_rows;
    if (tid == 0u) x_unscale[dst_r] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
    device half* xm = x_mma + size_t(dst_r) * size_t(p.H);
    for (uint c = tid; c < p.H; c += 256u) xm[c] = half(bf_ld(yr[c]) * inv_a);
  }
#endif
}

// Grid: {1, rows, 1}, TG: {256, 1, 1}.
kernel void oxil_add_bf16(
    const device OxilBfT* a [[buffer(0)]],
    const device OxilBfT* b [[buffer(1)]],
    device OxilBfT* y [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const size_t base = size_t(tgp.y) * size_t(width);
  for (uint c = tid; c < width; c += 256u) {
    y[base + c] = bf_st(bf_ld(a[base + c]) + bf_ld(b[base + c]));
  }
}

struct SwiGluParams {
  uint inter;
  uint rows;
  uint emit_prescale;
  uint pad0;
};

// Grid: {1, pad_rows, 1}, TG: {256, 1, 1}. `gu` is `[rows, 2*I]`, `out` is `[rows, I]`.
kernel void oxil_swiglu_split_bf16(
    const device OxilBfT* gu [[buffer(0)]],
    device OxilBfT* out [[buffer(1)]],
    device half* x_mma [[buffer(2)]],
    device float* x_unscale [[buffer(3)]],
    constant SwiGluParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
#if !OXIL_USE_BF16_HW
  if (row >= p.rows) {
    if (p.emit_prescale != 0u) {
      device half* xm = x_mma + size_t(row) * size_t(p.inter);
      for (uint c = tid; c < p.inter; c += 256u) xm[c] = half(0.0h);
      if (tid == 0u) x_unscale[row] = 0.0f;
    }
    return;
  }
#else
  if (row >= p.rows) return;
#endif
  const device OxilBfT* g = gu + size_t(row) * size_t(2u * p.inter);
  const device OxilBfT* u = g + size_t(p.inter);
  device OxilBfT* dst = out + size_t(row) * size_t(p.inter);
  float lmax = 0.0f;
  for (uint c = tid; c < p.inter; c += 256u) {
    const float gv = bf_ld(g[c]);
    const float silu = gv * oxil_sigmoid(gv);
    const OxilBfT o = bf_st(silu * bf_ld(u[c]));
    dst[c] = o;
#if !OXIL_USE_BF16_HW
    lmax = metal::max(lmax, metal::abs(bf_ld(o)));
#endif
  }
#if !OXIL_USE_BF16_HW
  if (p.emit_prescale != 0u) {
    const float lm = simd_max(lmax);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = lm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = metal::max(metal::max(metal::max(sm[0], sm[1]), metal::max(sm[2], sm[3])),
                                  metal::max(metal::max(sm[4], sm[5]), metal::max(sm[6], sm[7])));
    const float inv_a = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
    if (tid == 0u) x_unscale[row] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
    device half* xm = x_mma + size_t(row) * size_t(p.inter);
    for (uint c = tid; c < p.inter; c += 256u) xm[c] = half(bf_ld(dst[c]) * inv_a);
  }
#endif
}

struct ConvParams {
  uint H;
  uint G;
  uint GS;
  uint TAPS;
  uint SIDE;
  uint HAS_RES;
  uint rows;
  uint emit_prescale;
};

// Grid: {1, pad_rows, 1}, TG: {256, 1, 1}.
kernel void oxil_dflash_grouped_conv(
    const device OxilBfT* x [[buffer(0)]],
    const device OxilBfT* proj [[buffer(1)]],
    const device float* base_f32 [[buffer(2)]],
    const device OxilBfT* residual [[buffer(3)]],
    device OxilBfT* out [[buffer(4)]],
    device half* x_mma [[buffer(5)]],
    device float* x_unscale [[buffer(6)]],
    constant ConvParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pos = tgp.y;
#if !OXIL_USE_BF16_HW
  if (pos >= p.rows) {
    if (p.emit_prescale != 0u) {
      device half* xm = x_mma + size_t(pos) * size_t(p.H);
      for (uint c = tid; c < p.H; c += 256u) xm[c] = half(0.0h);
      if (tid == 0u) x_unscale[pos] = 0.0f;
    }
    return;
  }
#else
  if (pos >= p.rows) return;
#endif
  float lmax = 0.0f;
  for (uint c = tid; c < p.H; c += 256u) {
    const uint g = c / p.GS;
    float acc = 0.0f;
    for (uint j = 0u; j < p.TAPS; ++j) {
      if (pos >= j) {
        const size_t d_idx =
            (((size_t(pos) * 2u + size_t(p.SIDE)) * size_t(p.TAPS) + size_t(j)) * size_t(p.G) + size_t(g));
        const float coef = base_f32[size_t(j) * size_t(p.H) + size_t(c)] + bf_ld(proj[d_idx]);
        acc += coef * bf_ld(x[size_t(pos - j) * size_t(p.H) + size_t(c)]);
      }
    }
    if (p.HAS_RES != 0u) {
      acc = bf_ld(bf_st(acc)) + bf_ld(residual[size_t(pos) * size_t(p.H) + size_t(c)]);
    }
    const OxilBfT o = bf_st(acc);
    out[size_t(pos) * size_t(p.H) + size_t(c)] = o;
#if !OXIL_USE_BF16_HW
    lmax = metal::max(lmax, metal::abs(bf_ld(o)));
#endif
  }
#if !OXIL_USE_BF16_HW
  if (p.emit_prescale != 0u) {
    const float lm = simd_max(lmax);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = lm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = metal::max(metal::max(metal::max(sm[0], sm[1]), metal::max(sm[2], sm[3])),
                                  metal::max(metal::max(sm[4], sm[5]), metal::max(sm[6], sm[7])));
    const float inv_a = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
    if (tid == 0u) x_unscale[pos] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
    device half* xm = x_mma + size_t(pos) * size_t(p.H);
    const device OxilBfT* src_o = out + size_t(pos) * size_t(p.H);
    for (uint c = tid; c < p.H; c += 256u) xm[c] = half(bf_ld(src_o[c]) * inv_a);
  }
#endif
}
)";
}

}  // namespace oxil::metal
