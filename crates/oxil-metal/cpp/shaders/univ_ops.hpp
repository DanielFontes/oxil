#pragma once

#include "oxil_table16_common.hpp"
#include "univ_kv_q4.hpp"

#include <string>

namespace oxil::metal {

// Pure Metal 3.1/3.2/4.0 elementwise, RMSNorm, QK-Norm/RoPE/KV-write, SwiGLU/GeGLU, and
// softcap kernels for OXIL's Universal Direct Metal 4 Transformer engine (zero libmlx).
inline std::string build_univ_common_header(bool use_bf16_hw) {
  std::string hdr = "#include <metal_stdlib>\nusing namespace metal;\n";
  if (use_bf16_hw) {
    hdr += R"(
#define OXIL_USE_BF16_HW 1
using OxilBfT = bfloat;
inline float bf_ld(bfloat v) { return float(v); }
inline bfloat bf_st(float v) { return bfloat(v); }
)";
  } else {
    hdr += R"(
#define OXIL_USE_BF16_HW 0
using OxilBfT = ushort;
inline float bf_ld(ushort v) { return as_type<float>(uint32_t(v) << 16u); }
inline ushort bf_st(float v) {
  if (((as_type<uint32_t>(v) & 0x7FFFFFFFu) > 0x7F800000u)) return 0x7FC0u;
  uint32_t u = as_type<uint32_t>(v);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return ushort(u >> 16u);
}
)";
  }
  hdr += R"(
inline float oxil_sigmoid(float x) {
  const float e = metal::precise::exp(-metal::abs(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}
inline float bf_or_f16_ld(ushort bits, bool is_f16) {
#if OXIL_USE_BF16_HW
  return is_f16 ? float(as_type<half>(bits)) : float(as_type<bfloat>(bits));
#else
  return is_f16 ? float(as_type<half>(bits)) : bf_ld(bits);
#endif
}
)";
  return hdr;
}

inline std::string build_univ_ops_source(bool use_bf16_hw) {
  std::string src = build_univ_common_header(use_bf16_hw) + build_univ_kv_q4_common();
  if (use_bf16_hw) {
    src += kOxilTable16CommonMsl;
    src += R"(
inline void oxil_emit_t16_row(const device bfloat* yr, device bfloat* tbl, device float* s32,
                              uint K, uint row, uint sg, uint lane) {
  const uint nb = K >> 5u;
  const size_t sb = size_t(row >> 3u) * size_t(nb) * 8u + size_t(row & 7u);
  for (uint kb = sg; kb < nb; kb += 8u) {
    const bfloat v = yr[kb * 32u + lane];
    oxil_t16_write(tbl, K, row, kb * 32u + lane, v);
    const float sm = simd_sum(float(v));
    if (lane == 0u) s32[sb + size_t(kb) * 8u] = sm;
  }
}
)";
  }
  src += R"(
inline uint unpack_q_elem(const device uint8_t* row, uint k, uint bits) {
  const uint bit_pos = k * bits;
  const uint byte_pos = bit_pos >> 3u;
  const uint shift = bit_pos & 7u;
  const uint mask = (1u << bits) - 1u;
  uint w = uint(row[byte_pos]);
  if (shift + bits > 8u) w |= uint(row[byte_pos + 1u]) << 8u;
  return (w >> shift) & mask;
}
struct UnivEmbedParams {
  uint M;
  uint H;
  uint bits;            // 0 = dense 16-bit, else {2,3,4,5,6,8} affine
  uint gs;
  uint is_f16;          // 0 = BF16, 1 = F16
  uint weightless_norm; // 1 for Muse Glimmer target (MuseGlimmerTextNormedEmbedding), 0 for DFlash/others
  float eps;
  float embed_scale;    // 1.0f (or sqrt(H) for Gemma)
};

// Grid: {1, M, 1}, TG: {256, 1, 1}.
kernel void univ_embed_tokens(
    const device uint* tok_ids [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device ushort* scales [[buffer(2)]],
    const device ushort* biases [[buffer(3)]],
    device OxilBfT* out [[buffer(4)]],
    constant UnivEmbedParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  if (row >= p.M) return;
  const uint tok_id = tok_ids[row];
  const bool f16 = (p.is_f16 != 0u);
  device OxilBfT* dst = out + size_t(row) * size_t(p.H);

  float ss = 0.0f;
  if (p.bits == 0u) {
    const device ushort* src = reinterpret_cast<const device ushort*>(w) + size_t(tok_id) * size_t(p.H);
    for (uint c = tid; c < p.H; c += 256u) {
      const float v = bf_or_f16_ld(src[c], f16) * p.embed_scale;
      dst[c] = bf_st(v);
      ss = fma(v, v, ss);
    }
  } else {
    const size_t row_bytes = size_t(p.H) * size_t(p.bits) / 8u;
    const size_t n_groups = size_t(p.H / p.gs);
    const device uint8_t* wr = w + size_t(tok_id) * row_bytes;
    const device ushort* sr = scales + size_t(tok_id) * n_groups;
    const device ushort* br = biases + size_t(tok_id) * n_groups;
    for (uint c = tid; c < p.H; c += 256u) {
      const uint g = c / p.gs;
      const float q = float(unpack_q_elem(wr, c, p.bits));
      const float v = fma(q, bf_or_f16_ld(sr[g], f16), bf_or_f16_ld(br[g], f16)) * p.embed_scale;
      dst[c] = bf_st(v);
      ss = fma(v, v, ss);
    }
  }
  if (p.weightless_norm == 0u) return;

  threadgroup float sm[8];
  ss = simd_sum(ss);
  if (lane == 0u) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += sm[i];
  const float inv = metal::rsqrt(tot / float(p.H) + p.eps);
  for (uint c = tid; c < p.H; c += 256u) {
    dst[c] = bf_st(bf_ld(dst[c]) * inv);
  }
}

struct UnivRmsParams {
  uint M;
  uint H;
  float eps;
  uint zero_centered; // 0: w[c], 1: 1.0f + w[c]
  uint weightless;    // 1: ignore w
  uint is_f16;
  uint has_residual;  // 1: y = residual + rmsnorm(x)
  uint skip_norm;     // 1: y = residual + x (when no post_norm exists)
  uint emit_prescale; // 1: also write scaled half x_mma + float x_unscale (rows M..m_pad zero-filled)
  uint pad0;
  uint pad1;
  uint pad2;
};

// Grid: {1, emit_prescale ? m_pad : M, 1}, TG: {256, 1, 1}.
kernel void univ_rmsnorm_or_res(
    const device OxilBfT* x [[buffer(0)]],
    const device ushort* w [[buffer(1)]],
    const device OxilBfT* residual [[buffer(2)]],
    device OxilBfT* y [[buffer(3)]],
    device half* x_mma [[buffer(4)]],
    device float* x_unscale [[buffer(5)]],
    constant UnivRmsParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  const size_t base = size_t(row) * size_t(p.H);
  if (row >= p.M) {
#if OXIL_USE_BF16_HW
    if (p.emit_prescale == 2u) {
      oxil_t16_zero_row(reinterpret_cast<device bfloat*>(x_mma), x_unscale, p.H, row, tid, 256u);
      return;
    }
#endif
    if (p.emit_prescale != 0u) {
      if (tid == 0u) x_unscale[row] = 0.0f;
      device half* mp = x_mma + base;
      for (uint c = tid; c < p.H; c += 256u) mp[c] = half(0.0h);
    }
    return;
  }
  const device OxilBfT* xr = x + base;
  device OxilBfT* yr = y + base;

  if (p.skip_norm != 0u) {
    const device OxilBfT* rr = residual + base;
    for (uint c = tid; c < p.H; c += 256u) {
      yr[c] = bf_st(bf_ld(rr[c]) + bf_ld(xr[c]));
    }
    return;
  }

  float ss = 0.0f;
  for (uint c = tid; c < p.H; c += 256u) {
    const float v = bf_ld(xr[c]);
    ss = fma(v, v, ss);
  }
  threadgroup float sm[8];
  ss = simd_sum(ss);
  if (lane == 0u) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += sm[i];
  const float inv = metal::rsqrt(tot / float(p.H) + p.eps);
  const bool f16 = (p.is_f16 != 0u);
  const float add_w = (p.zero_centered != 0u) ? 1.0f : 0.0f;

  float mx = 0.0f;
  if (p.has_residual != 0u) {
    const device OxilBfT* rr = residual + base;
    for (uint c = tid; c < p.H; c += 256u) {
      const float wt = (p.weightless != 0u) ? 1.0f : (add_w + bf_or_f16_ld(w[c], f16));
      const float nv = bf_ld(bf_st(bf_ld(xr[c]) * inv * wt));
      const OxilBfT out_b = bf_st(bf_ld(rr[c]) + nv);
      yr[c] = out_b;
      if (p.emit_prescale != 0u) mx = metal::max(mx, metal::abs(bf_ld(out_b)));
    }
  } else {
    for (uint c = tid; c < p.H; c += 256u) {
      const float wt = (p.weightless != 0u) ? 1.0f : (add_w + bf_or_f16_ld(w[c], f16));
      const OxilBfT out_b = bf_st(bf_ld(xr[c]) * inv * wt);
      yr[c] = out_b;
      if (p.emit_prescale != 0u) mx = metal::max(mx, metal::abs(bf_ld(out_b)));
    }
  }
  if (p.emit_prescale != 0u) {
#if OXIL_USE_BF16_HW
    if (p.emit_prescale == 2u) {
      threadgroup_barrier(mem_flags::mem_device);
      oxil_emit_t16_row(yr, reinterpret_cast<device bfloat*>(x_mma), x_unscale, p.H, row, sg, lane);
      return;
    }
#endif
    mx = simd_max(mx);
    if (lane == 0u) sm[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = 0.0f;
    for (int i = 0; i < 8; ++i) gmax = metal::max(gmax, sm[i]);
    const float inv_s = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
    if (tid == 0u) x_unscale[row] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
    device half* mp = x_mma + base;
    for (uint c = tid; c < p.H; c += 256u) mp[c] = half(bf_ld(yr[c]) * inv_s);
  }
}

struct UnivPostPreParams {
  uint M;
  uint H;
  float post_eps;
  float next_eps;
  uint post_zc;
  uint post_f16;
  uint has_post_norm;
  uint next_zc;
  uint next_f16;
  uint has_next_norm;
  uint emit_prescale;
  uint pad0;
};

// Fused `res_out = res_in + post_norm(proj_out)` + `next_out = next_norm(res_out)` + optional `emit_prescale`.
// Bit-exact BF16 rounding matches separate kernels while eliminating 2 dispatches + 2 barriers per call!
// Grid: {1, emit_prescale ? m_pad : M, 1}, TG: {256, 1, 1}.
kernel void univ_post_res_and_prenorm(
    const device OxilBfT* proj_out [[buffer(0)]],
    const device ushort* post_w [[buffer(1)]],
    const device OxilBfT* res_in [[buffer(2)]],
    device OxilBfT* res_out [[buffer(3)]],
    const device ushort* next_w [[buffer(4)]],
    device OxilBfT* next_out [[buffer(5)]],
    device half* x_mma [[buffer(6)]],
    device float* x_unscale [[buffer(7)]],
    constant UnivPostPreParams& p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  const size_t base = size_t(row) * size_t(p.H);
  if (row >= p.M) {
#if OXIL_USE_BF16_HW
    if (p.emit_prescale == 2u) {
      oxil_t16_zero_row(reinterpret_cast<device bfloat*>(x_mma), x_unscale, p.H, row, tid, 256u);
      return;
    }
#endif
    if (p.emit_prescale != 0u) {
      if (tid == 0u) x_unscale[row] = 0.0f;
      device half* mp = x_mma + base;
      for (uint c = tid; c < p.H; c += 256u) mp[c] = half(0.0h);
    }
    return;
  }

  const device OxilBfT* pr = proj_out + base;
  const device OxilBfT* ri = res_in + base;
  device OxilBfT* ro = res_out + base;
  threadgroup float sm[8];

  float inv1 = 1.0f;
  if (p.has_post_norm != 0u) {
    float ss1 = 0.0f;
    for (uint c = tid; c < p.H; c += 256u) {
      const float v = bf_ld(pr[c]);
      ss1 = fma(v, v, ss1);
    }
    ss1 = simd_sum(ss1);
    if (lane == 0u) sm[sg] = ss1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot1 = 0.0f;
    for (int i = 0; i < 8; ++i) tot1 += sm[i];
    inv1 = metal::rsqrt(tot1 / float(p.H) + p.post_eps);
  }

  const bool pf16 = (p.post_f16 != 0u);
  const float p_add = (p.post_zc != 0u) ? 1.0f : 0.0f;
  const bool use_reg = (p.H <= 8192u);
  OxilBfT h_reg[32];
  float ss2 = 0.0f;
  uint it = 0u;
  if ((p.H & 3u) == 0u && p.H <= 8192u) {
    const uint H4 = p.H >> 2u;
    const device ushort4* pr4 = reinterpret_cast<const device ushort4*>(pr);
    const device ushort4* ri4 = reinterpret_cast<const device ushort4*>(ri);
    const device ushort4* pw4 = reinterpret_cast<const device ushort4*>(post_w);
    device ushort4* ro4 = reinterpret_cast<device ushort4*>(ro);
    ushort4 hr4[8];
    for (uint c4 = tid; c4 < H4; c4 += 256u, ++it) {
      const ushort4 pv = pr4[c4], rv = ri4[c4];
      float4 nv = float4(bf_or_f16_ld(pv.x, false), bf_or_f16_ld(pv.y, false),
                         bf_or_f16_ld(pv.z, false), bf_or_f16_ld(pv.w, false));
      if (p.has_post_norm != 0u) {
        const ushort4 wv = pw4[c4];
        const float4 wt = float4(
            p_add + bf_or_f16_ld(wv.x, pf16), p_add + bf_or_f16_ld(wv.y, pf16),
            p_add + bf_or_f16_ld(wv.z, pf16), p_add + bf_or_f16_ld(wv.w, pf16));
        nv = float4(
            bf_ld(bf_st(nv.x * inv1 * wt.x)), bf_ld(bf_st(nv.y * inv1 * wt.y)),
            bf_ld(bf_st(nv.z * inv1 * wt.z)), bf_ld(bf_st(nv.w * inv1 * wt.w)));
      }
      const OxilBfT h0 = bf_st(bf_or_f16_ld(rv.x, false) + nv.x);
      const OxilBfT h1 = bf_st(bf_or_f16_ld(rv.y, false) + nv.y);
      const OxilBfT h2 = bf_st(bf_or_f16_ld(rv.z, false) + nv.z);
      const OxilBfT h3 = bf_st(bf_or_f16_ld(rv.w, false) + nv.w);
      const ushort4 hb4 = ushort4(as_type<ushort>(h0), as_type<ushort>(h1), as_type<ushort>(h2), as_type<ushort>(h3));
      ro4[c4] = hb4;
      hr4[it] = hb4;
      if (p.has_next_norm != 0u) {
        const float4 hv = float4(bf_ld(h0), bf_ld(h1), bf_ld(h2), bf_ld(h3));
        ss2 += dot(hv, hv);
      }
    }
    if (p.has_next_norm == 0u) return;
    ss2 = simd_sum(ss2);
    if (lane == 0u) sm[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot2 = 0.0f;
    for (int i = 0; i < 8; ++i) tot2 += sm[i];
    const float inv2 = metal::rsqrt(tot2 / float(p.H) + p.next_eps);
    const bool nf16 = (p.next_f16 != 0u);
    const float n_add = (p.next_zc != 0u) ? 1.0f : 0.0f;
    const device ushort4* nw4 = reinterpret_cast<const device ushort4*>(next_w);
    device ushort4* no4 = reinterpret_cast<device ushort4*>(next_out + base);
    float mx = 0.0f;
    it = 0u;
    for (uint c4 = tid; c4 < H4; c4 += 256u, ++it) {
      const ushort4 wv = nw4[c4], hv4 = hr4[it];
      const OxilBfT n0 = bf_st(bf_or_f16_ld(hv4.x, false) * inv2 * (n_add + bf_or_f16_ld(wv.x, nf16)));
      const OxilBfT n1 = bf_st(bf_or_f16_ld(hv4.y, false) * inv2 * (n_add + bf_or_f16_ld(wv.y, nf16)));
      const OxilBfT n2 = bf_st(bf_or_f16_ld(hv4.z, false) * inv2 * (n_add + bf_or_f16_ld(wv.z, nf16)));
      const OxilBfT n3 = bf_st(bf_or_f16_ld(hv4.w, false) * inv2 * (n_add + bf_or_f16_ld(wv.w, nf16)));
      const ushort4 nb4 = ushort4(as_type<ushort>(n0), as_type<ushort>(n1), as_type<ushort>(n2), as_type<ushort>(n3));
      no4[c4] = nb4;
      hr4[it] = nb4;
      if (p.emit_prescale != 0u) {
        const float4 am = metal::abs(float4(bf_ld(n0), bf_ld(n1), bf_ld(n2), bf_ld(n3)));
        mx = metal::max(mx, metal::max(metal::max(am.x, am.y), metal::max(am.z, am.w)));
      }
    }
    if (p.emit_prescale != 0u) {
#if OXIL_USE_BF16_HW
      if (p.emit_prescale == 2u) {
        threadgroup_barrier(mem_flags::mem_device);
        oxil_emit_t16_row(next_out + base, reinterpret_cast<device bfloat*>(x_mma), x_unscale, p.H, row, sg, lane);
        return;
      }
#endif
      mx = simd_max(mx);
      if (lane == 0u) sm[sg] = mx;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float gmax = 0.0f;
      for (int i = 0; i < 8; ++i) gmax = metal::max(gmax, sm[i]);
      const float inv_s = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
      if (tid == 0u) x_unscale[row] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
      device half4* mp4 = reinterpret_cast<device half4*>(x_mma + base);
      it = 0u;
      for (uint c4 = tid; c4 < H4; c4 += 256u, ++it) {
        const ushort4 nb4 = hr4[it];
        mp4[c4] = half4(
            bf_or_f16_ld(nb4.x, false) * inv_s, bf_or_f16_ld(nb4.y, false) * inv_s,
            bf_or_f16_ld(nb4.z, false) * inv_s, bf_or_f16_ld(nb4.w, false) * inv_s);
      }
    }
    return;
  }
  for (uint c = tid; c < p.H; c += 256u, ++it) {
    float nv = bf_ld(pr[c]);
    if (p.has_post_norm != 0u) {
      const float wt = p_add + bf_or_f16_ld(post_w[c], pf16);
      nv = bf_ld(bf_st(nv * inv1 * wt));
    }
    const OxilBfT hb = bf_st(bf_ld(ri[c]) + nv);
    ro[c] = hb;
    if (use_reg) h_reg[it] = hb;
    if (p.has_next_norm != 0u) {
      const float hv = bf_ld(hb);
      ss2 = fma(hv, hv, ss2);
    }
  }
  if (p.has_next_norm == 0u) return;

  ss2 = simd_sum(ss2);
  if (lane == 0u) sm[sg] = ss2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot2 = 0.0f;
  for (int i = 0; i < 8; ++i) tot2 += sm[i];
  const float inv2 = metal::rsqrt(tot2 / float(p.H) + p.next_eps);

  const bool nf16 = (p.next_f16 != 0u);
  const float n_add = (p.next_zc != 0u) ? 1.0f : 0.0f;
  device OxilBfT* no = next_out + base;
  float mx = 0.0f;
  it = 0u;
  for (uint c = tid; c < p.H; c += 256u, ++it) {
    const float wt = n_add + bf_or_f16_ld(next_w[c], nf16);
    const float hv = bf_ld(use_reg ? h_reg[it] : ro[c]);
    const OxilBfT nb = bf_st(hv * inv2 * wt);
    no[c] = nb;
    if (use_reg) h_reg[it] = nb;
    if (p.emit_prescale != 0u) mx = metal::max(mx, metal::abs(bf_ld(nb)));
  }

  if (p.emit_prescale != 0u) {
#if OXIL_USE_BF16_HW
    if (p.emit_prescale == 2u) {
      threadgroup_barrier(mem_flags::mem_device);
      oxil_emit_t16_row(no, reinterpret_cast<device bfloat*>(x_mma), x_unscale, p.H, row, sg, lane);
      return;
    }
#endif
    mx = simd_max(mx);
    if (lane == 0u) sm[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = 0.0f;
    for (int i = 0; i < 8; ++i) gmax = metal::max(gmax, sm[i]);
    const float inv_s = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
    if (tid == 0u) x_unscale[row] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
    device half* mp = x_mma + base;
    it = 0u;
    for (uint c = tid; c < p.H; c += 256u, ++it) {
      mp[c] = half(bf_ld(use_reg ? h_reg[it] : no[c]) * inv_s);
    }
  }
}

struct UnivQkPrepParams {
  uint M;
  uint n_q;
  uint n_kv;
  uint head_dim;
  uint pos_base;
  uint kv_cap;          // total allocated slots in KV cache
  uint is_sliding;      // 1 -> slot = pos % kv_cap, 0 -> slot = pos
  uint has_rope;        // 1 -> split-half rotate_half RoPE, 0 -> NoPE
  float neg_log2_step;  // -2.0 * log2(rope_theta) / head_dim
  float rms_eps;
  float qk_scale_factor; // 3.87 for Muse Glimmer, 1.0 otherwise
  uint qk_norm_mode;    // 0 = none, 1 = weightless, 2 = weighted w, 3 = weighted (1+w)
  uint qk_norm_is_f16;
  uint kv_mode;         // 0 = BF16, 1 = TQ4 sym, 2 = q4_gs32_zpf16 asym
  uint interleaved_rope; // 0 = NeoX split-half, 1 = GGUF interleaved (2i, 2i+1)
  uint pad1;
  // Wave 2A trailing fields (16B aligned, total struct size = 80 B):
  uint q_kvh_major;     // 0 = [M, n_q, D] in-place, 1 = [n_kv, M, gqa, D] into buffer(8)
  uint tree_active;     // 0 = linear RoPE pos_base+tok, 1 = tree RoPE pos_base+depth[tok]
  uint depth_packed[2]; // 16 x 4-bit tree depths for tok 0..15
};

inline void univ_apply_rope(
    thread float (&vals)[8], uint n_blks, uint half_blks, uint rope_pos,
    float neg_log2_step, uint interleaved, uint lane) {
  if (interleaved != 0u) {
    for (uint b = 0u; b < n_blks; ++b) {
      const float partner = simd_shuffle_xor(vals[b], 1u);
      const uint pair_idx = (b * 32u + lane) >> 1u;
      const float ang = float(rope_pos) * metal::precise::exp2(float(pair_idx) * neg_log2_step);
      float ca = 1.0f;
      const float sa = metal::precise::sincos(ang, ca);
      vals[b] = ((lane & 1u) == 0u) ? (vals[b] * ca - partner * sa) : (vals[b] * ca + partner * sa);
    }
    return;
  }
  for (uint b = 0u; b < half_blks; ++b) {
    const uint idx = b * 32u + lane;
    const float ang = float(rope_pos) * metal::precise::exp2(float(idx) * neg_log2_step);
    float ca = 1.0f;
    const float sa = metal::precise::sincos(ang, ca);
    const float x0 = vals[b], x1 = vals[b + half_blks];
    vals[b] = x0 * ca - x1 * sa;
    vals[b + half_blks] = x1 * ca + x0 * sa;
  }
}

// Fused Q/K RMSNorm + qk_scale_factor + split-half RoPE + BF16/TQ4/q4_gs32_zpf16 KV cache write.
// Grid: {1, n_q + 2*n_kv, M}, TG: {32, 1, 1}. Supports head_dim in {64, 128, 256}.
kernel void univ_qk_prep_and_kv_write(
    device OxilBfT* q_buf [[buffer(0)]],
    const device OxilBfT* k_in [[buffer(1)]],
    const device OxilBfT* v_in [[buffer(2)]],
    const device ushort* q_norm_w [[buffer(3)]],
    const device ushort* k_norm_w [[buffer(4)]],
    device uint8_t* k_cache [[buffer(5)]],
    device uint8_t* v_cache [[buffer(6)]],
    constant UnivQkPrepParams& p [[buffer(7)]],
    device OxilBfT* q_kvh_out [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint tok = tgp.z;
  const uint D = p.head_dim;
  const uint n_blks = D >> 5u; // 2, 4, or 8
  const uint half_blks = n_blks >> 1u;
  const uint kv_pos = p.pos_base + tok;
  const uint tok_depth = (p.tree_active != 0u && tok < 16u)
      ? ((p.depth_packed[tok >> 3u] >> ((tok & 7u) * 4u)) & 0xFu) : tok;
  const uint rope_pos = p.pos_base + tok_depth;
  const uint slot = (p.is_sliding != 0u) ? (kv_pos % p.kv_cap) : kv_pos;
  const size_t kv_head_bytes = size_t(univ_kv_head_bytes(D, p.kv_mode));
  const bool nf16 = (p.qk_norm_is_f16 != 0u);

  if (tg < p.n_q) {
    const uint h = tg;
    device OxilBfT* qh = q_buf + (size_t(tok) * size_t(p.n_q) + size_t(h)) * size_t(D);
    float vals[8];
    float ss = 0.0f;
    for (uint b = 0u; b < n_blks; ++b) {
      const float v = bf_ld(qh[b * 32u + lane]);
      vals[b] = v;
      ss = fma(v, v, ss);
    }
    if (p.qk_norm_mode != 0u) {
      const float inv = metal::rsqrt(simd_sum(ss) / float(D) + p.rms_eps);
      for (uint b = 0u; b < n_blks; ++b) {
        const uint d = b * 32u + lane;
        float wt = 1.0f;
        if (p.qk_norm_mode == 2u) wt = bf_or_f16_ld(q_norm_w[d], nf16);
        else if (p.qk_norm_mode == 3u) wt = 1.0f + bf_or_f16_ld(q_norm_w[d], nf16);
        vals[b] = bf_ld(bf_st(vals[b] * inv * wt)) * p.qk_scale_factor;
      }
    } else if (p.qk_scale_factor != 1.0f) {
      for (uint b = 0u; b < n_blks; ++b) vals[b] *= p.qk_scale_factor;
    }
    if (p.has_rope != 0u) {
      univ_apply_rope(vals, n_blks, half_blks, rope_pos, p.neg_log2_step, p.interleaved_rope, lane);
    }
    device OxilBfT* qdst = qh;
    if (p.q_kvh_major != 0u) {
      const uint gqa = p.n_q / p.n_kv;
      const uint kvh = h / gqa;
      const uint gh = h - kvh * gqa;
      qdst = q_kvh_out + ((size_t(kvh) * size_t(p.M) + size_t(tok)) * size_t(gqa) + size_t(gh)) * size_t(D);
    }
    for (uint b = 0u; b < n_blks; ++b) {
      qdst[b * 32u + lane] = bf_st(vals[b]);
    }
  } else if (tg < p.n_q + p.n_kv) {
    const uint h = tg - p.n_q;
    const device OxilBfT* kh = k_in + (size_t(tok) * size_t(p.n_kv) + size_t(h)) * size_t(D);
    float vals[8];
    float ss = 0.0f;
    for (uint b = 0u; b < n_blks; ++b) {
      const float v = bf_ld(kh[b * 32u + lane]);
      vals[b] = v;
      ss = fma(v, v, ss);
    }
    if (p.qk_norm_mode != 0u) {
      const float inv = metal::rsqrt(simd_sum(ss) / float(D) + p.rms_eps);
      for (uint b = 0u; b < n_blks; ++b) {
        const uint d = b * 32u + lane;
        float wt = 1.0f;
        if (p.qk_norm_mode == 2u) wt = bf_or_f16_ld(k_norm_w[d], nf16);
        else if (p.qk_norm_mode == 3u) wt = 1.0f + bf_or_f16_ld(k_norm_w[d], nf16);
        vals[b] = bf_ld(bf_st(vals[b] * inv * wt));
      }
    }
    if (p.has_rope != 0u) {
      univ_apply_rope(vals, n_blks, half_blks, rope_pos, p.neg_log2_step, p.interleaved_rope, lane);
    }
    device uint8_t* dst = k_cache + (size_t(h) * size_t(p.kv_cap) + size_t(slot)) * kv_head_bytes;
    if (p.kv_mode == 0u) {
      device OxilBfT* dst_bf = reinterpret_cast<device OxilBfT*>(dst);
      for (uint b = 0u; b < n_blks; ++b) dst_bf[b * 32u + lane] = bf_st(vals[b]);
    } else if (p.kv_mode == 1u) {
      quantize_tq4_head(vals, dst, D, lane);
    } else {
      quantize_q4_asym_head(vals, dst, D, lane);
    }
  } else {
    const uint h = tg - p.n_q - p.n_kv;
    const device OxilBfT* vh = v_in + (size_t(tok) * size_t(p.n_kv) + size_t(h)) * size_t(D);
    float vals[8];
    for (uint b = 0u; b < n_blks; ++b) vals[b] = bf_ld(vh[b * 32u + lane]);
    device uint8_t* dst = v_cache + (size_t(h) * size_t(p.kv_cap) + size_t(slot)) * kv_head_bytes;
    if (p.kv_mode == 0u) {
      device OxilBfT* dst_bf = reinterpret_cast<device OxilBfT*>(dst);
      for (uint b = 0u; b < n_blks; ++b) dst_bf[b * 32u + lane] = bf_st(vals[b]);
    } else if (p.kv_mode == 1u) {
      quantize_tq4_head(vals, dst, D, lane);
    } else {
      quantize_q4_asym_head(vals, dst, D, lane);
    }
  }
}

struct UnivElemParams {
  uint rows;
  uint cols;
  uint mode;          // 0 = attn *= sigmoid(gate), 1 = silu(a) * b, 2 = gelu_tanh(a) * b
  uint emit_prescale; // 0 = multi-TG {(cols+255)/256, rows, 1}; 1 = fused prescale {1, m_pad, 1}
};

inline float univ_gated_val(float av, float bv, uint mode) {
  if (mode == 0u) return av * oxil_sigmoid(bv);
  if (mode == 1u) return (av * oxil_sigmoid(av)) * bv;
  const float c0 = 0.7978845608f * (av + 0.044715f * av * av * av);
  return 0.5f * av * (1.0f + metal::precise::tanh(c0)) * bv;
}

kernel void univ_gated_elem(
    device OxilBfT* a [[buffer(0)]],
    const device OxilBfT* b [[buffer(1)]],
    device OxilBfT* out [[buffer(2)]],
    device half* x_mma [[buffer(3)]],
    device float* x_unscale [[buffer(4)]],
    constant UnivElemParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  const size_t base = size_t(row) * size_t(p.cols);
  if (p.emit_prescale == 0u) {
    if (row >= p.rows) return;
    const uint c = tgp.x * 256u + tid;
    if (c < p.cols) {
      out[base + c] = bf_st(univ_gated_val(bf_ld(a[base + c]), bf_ld(b[base + c]), p.mode));
    }
    return;
  }

  if (row >= p.rows) {
#if OXIL_USE_BF16_HW
    if (p.emit_prescale == 2u) {
      oxil_t16_zero_row(reinterpret_cast<device bfloat*>(x_mma), x_unscale, p.cols, row, tid, 256u);
      return;
    }
#endif
    if (tid == 0u) x_unscale[row] = 0.0f;
    device half* mp = x_mma + base;
    for (uint c = tid; c < p.cols; c += 256u) mp[c] = half(0.0h);
    return;
  }

  if ((p.cols & 3u) == 0u && p.cols <= 32768u) {
    const uint C4 = p.cols >> 2u;
    const device ushort4* a4 = reinterpret_cast<const device ushort4*>(a + base);
    const device ushort4* b4 = reinterpret_cast<const device ushort4*>(b + base);
    device ushort4* o4 = reinterpret_cast<device ushort4*>(out + base);
    ushort4 o_reg[32];
    float mx = 0.0f;
    uint it = 0u;
    for (uint c4 = tid; c4 < C4; c4 += 256u, ++it) {
      const ushort4 av = a4[c4], bv = b4[c4];
      const OxilBfT y0 = bf_st(univ_gated_val(bf_or_f16_ld(av.x, false), bf_or_f16_ld(bv.x, false), p.mode));
      const OxilBfT y1 = bf_st(univ_gated_val(bf_or_f16_ld(av.y, false), bf_or_f16_ld(bv.y, false), p.mode));
      const OxilBfT y2 = bf_st(univ_gated_val(bf_or_f16_ld(av.z, false), bf_or_f16_ld(bv.z, false), p.mode));
      const OxilBfT y3 = bf_st(univ_gated_val(bf_or_f16_ld(av.w, false), bf_or_f16_ld(bv.w, false), p.mode));
      const ushort4 yb = ushort4(as_type<ushort>(y0), as_type<ushort>(y1), as_type<ushort>(y2), as_type<ushort>(y3));
      o4[c4] = yb;
      o_reg[it] = yb;
      const float4 am = metal::abs(float4(bf_ld(y0), bf_ld(y1), bf_ld(y2), bf_ld(y3)));
      mx = metal::max(mx, metal::max(metal::max(am.x, am.y), metal::max(am.z, am.w)));
    }
    if (p.emit_prescale == 2u) {
#if OXIL_USE_BF16_HW
      threadgroup_barrier(mem_flags::mem_device);
      oxil_emit_t16_row(out + base, reinterpret_cast<device bfloat*>(x_mma), x_unscale, p.cols, row, sg, lane);
#endif
      return;
    }
    mx = simd_max(mx);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = 0.0f;
    for (int i = 0; i < 8; ++i) gmax = metal::max(gmax, sm[i]);
    const float inv_s = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
    if (tid == 0u) x_unscale[row] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
    device half4* mp4 = reinterpret_cast<device half4*>(x_mma + base);
    it = 0u;
    for (uint c4 = tid; c4 < C4; c4 += 256u, ++it) {
      const ushort4 yb = o_reg[it];
      mp4[c4] = half4(
          bf_or_f16_ld(yb.x, false) * inv_s, bf_or_f16_ld(yb.y, false) * inv_s,
          bf_or_f16_ld(yb.z, false) * inv_s, bf_or_f16_ld(yb.w, false) * inv_s);
    }
    return;
  }

  float mx = 0.0f;
  for (uint c = tid; c < p.cols; c += 256u) {
    const OxilBfT ob = bf_st(univ_gated_val(bf_ld(a[base + c]), bf_ld(b[base + c]), p.mode));
    out[base + c] = ob;
    mx = metal::max(mx, metal::abs(bf_ld(ob)));
  }
  if (p.emit_prescale == 2u) {
#if OXIL_USE_BF16_HW
    threadgroup_barrier(mem_flags::mem_device);
    oxil_emit_t16_row(out + base, reinterpret_cast<device bfloat*>(x_mma), x_unscale, p.cols, row, sg, lane);
#endif
    return;
  }
  mx = simd_max(mx);
  threadgroup float sm[8];
  if (lane == 0u) sm[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = 0.0f;
  for (int i = 0; i < 8; ++i) gmax = metal::max(gmax, sm[i]);
  const float inv_s = (gmax > 1e-30f) ? (1024.0f / gmax) : 0.0f;
  if (tid == 0u) x_unscale[row] = (gmax > 1e-30f) ? (gmax / (1024.0f * 64.0f)) : 0.0f;
  device half* mp = x_mma + base;
  for (uint c = tid; c < p.cols; c += 256u) mp[c] = half(bf_ld(out[base + c]) * inv_s);
}

struct UnivTapCopyParams {
  uint M;
  uint H;
  uint num_taps;
  uint tap_idx;
};

// Grid: {1, M, 1}, TG: {256, 1, 1}. Copies hidden `[M, H]` into `[M, num_taps * H]` at `tap_idx * H`.
kernel void univ_tap_copy(
    const device OxilBfT* src [[buffer(0)]],
    device OxilBfT* dst [[buffer(1)]],
    constant UnivTapCopyParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tgp.y;
  if (row >= p.M) return;
  const device OxilBfT* sr = src + size_t(row) * size_t(p.H);
  device OxilBfT* dr = dst + size_t(row) * size_t(p.num_taps) * size_t(p.H) + size_t(p.tap_idx) * size_t(p.H);
  for (uint c = tid; c < p.H; c += 256u) dr[c] = sr[c];
}

struct UnivLogitsParams {
  uint count;
  float mult;
  float softcap;
  uint pad0;
};

// Converts BF16 logits `[count]` to FP32 with optional `mult` + `softcap * tanh(x * mult / softcap)`.
// Grid: {(count + 255) / 256, 1, 1}, TG: {256, 1, 1}.
kernel void univ_logits_to_f32(
    const device OxilBfT* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant UnivLogitsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= p.count) return;
  float v = bf_ld(src[gid]) * p.mult;
  if (p.softcap > 0.0f) {
    v = p.softcap * metal::precise::tanh(v / p.softcap);
  }
  dst[gid] = v;
}
)";
  src += build_univ_kv_commit_kernels();
  return src;
}

}  // namespace oxil::metal
