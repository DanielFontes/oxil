#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// Pure Direct Metal 4 kernels for Mistral 5 / Pixtral 30-block Vision Transformer (`vision_encoder`):
// 1) oxil_m5_vit_patch_conv          : [3, H, W] FP32 -> [N_p, 2048] BF16 (14x14 stride-14 conv, 0 bias)
// 2) oxil_m5_vit_rope_2d             : exact Pixtral interleaved complex 2D RoPE (freqs_h[0..63], freqs_w[64..127])
// 3) oxil_m5_vit_sdpa                : online-softmax bidirectional Flash SDPA [N_p, 16, 128] BF16 (0 N^2 alloc!)
// 4) oxil_m5_vit_swiglu_mul          : fused silu(gate) * up [N_p, 6144] BF16
// 5) oxil_m5_vit_patch_merger_unfold : exact F.unfold(2, 2) channel-major [gh, gw, 2048] -> [mh*mw, 8192] BF16
// 6) oxil_m5_vit_gelu_tanh           : exact gelu(approximate="tanh") in-place [N_m, 3072] BF16
// All linear projections (wq/wk/wv/wo, w1/w2/w3, merging_layer, w_in, w_out), RMSNorm, and residual add
// directly reuse `mistral5_psos()` (`bf16_gemm_mma`, `rmsnorm`, `add_bf16`) with zero duplicate shaders.
inline std::string build_mistral5_vision_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5VitParams {
  uint gh;            // patch grid height (H / 14, even)
  uint gw;            // patch grid width  (W / 14, even)
  uint n_patches;     // gh * gw
  uint hidden_dim;    // 2048
  uint n_heads;       // 16
  uint head_dim;      // 128
  uint patch_size;    // 14
  uint count;         // generic element count (for swiglu / gelu)
  float rope_theta;   // 10000.0
  float attn_scale;   // 1 / sqrt(128)
  uint pad0;
  uint pad1;
};

// Patch Conv2D: weight [D, 3, 14, 14] BF16, image [3, gh*14, gw*14] FP32 -> out [gh*gw, D] BF16.
// Grid: {ceil(D / 64), n_patches, 1}, TG: {64, 1, 1}.
kernel void oxil_m5_vit_patch_conv(
    const device float* img_chw [[buffer(0)]],     // [3, H, W] FP32
    const device ushort* w_conv [[buffer(1)]],     // [D, 3, P, P] BF16
    device ushort* out_bf16 [[buffer(2)]],         // [N_p, D] BF16
    constant M5VitParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint d = tgp.x * 64u + tid;
  const uint patch = tgp.y;
  if (d >= p.hidden_dim || patch >= p.n_patches) return;

  const uint P = p.patch_size;
  const uint pr = patch / p.gw;
  const uint pc = patch % p.gw;
  const uint H = p.gh * P;
  const uint W = p.gw * P;
  const uint y0 = pr * P;
  const uint x0 = pc * P;

  const device ushort* w_row = w_conv + size_t(d) * size_t(3u * P * P);
  float acc = 0.0f;
  for (uint c = 0u; c < 3u; ++c) {
    const device float* img_c = img_chw + size_t(c) * size_t(H) * size_t(W);
    const device ushort* wc = w_row + size_t(c) * size_t(P * P);
    for (uint ky = 0u; ky < P; ++ky) {
      const device float* img_r = img_c + size_t(y0 + ky) * size_t(W) + size_t(x0);
      const device ushort* wr = wc + size_t(ky) * size_t(P);
      for (uint kx = 0u; kx < P; ++kx) {
        acc = fma(img_r[kx], m5_bf16_ld(wr[kx]), acc);
      }
    }
  }
  out_bf16[size_t(patch) * size_t(p.hidden_dim) + size_t(d)] = m5_bf16_st(acc);
}

// Exact Pixtral Interleaved Complex 2D RoPE on Q & K [N_p, n_heads, head_dim] BF16 in-place:
//   freqs[k] = theta^(-2k / head_dim) for k in 0..head_dim/2
//   pair m in 0..head_dim/4      -> angle = row * freqs[2*m]       (dims 0 .. head_dim/2 - 1)
//   pair m in head_dim/4..hd/2-1 -> angle = col * freqs[2*(m-hd/4)+1] (dims head_dim/2 .. hd-1)
//   (x[2m], x[2m+1]) <- (x[2m]*cos - x[2m+1]*sin, x[2m]*sin + x[2m+1]*cos)
// Grid: {n_heads, n_patches, 1}, TG: {64, 1, 1} (1 thread per complex pair m in 0..63).
kernel void oxil_m5_vit_rope_2d(
    device ushort* q_buf [[buffer(0)]],
    device ushort* k_buf [[buffer(1)]],
    constant M5VitParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tgp.x;
  const uint patch = tgp.y;
  const uint half_hd = p.head_dim >> 1u;
  if (h >= p.n_heads || patch >= p.n_patches || tid >= half_hd) return;

  const uint quarter = half_hd >> 1u;
  const uint pr = patch / p.gw;
  const uint pc = patch % p.gw;
  const uint freq_idx = (tid < quarter) ? (2u * tid) : (2u * (tid - quarter) + 1u);
  const float pos = (tid < quarter) ? float(pr) : float(pc);
  const float inv_freq = metal::precise::pow(p.rope_theta, -float(2u * freq_idx) / float(p.head_dim));
  const float angle = pos * inv_freq;
  const float cs = metal::precise::cos(angle);
  const float sn = metal::precise::sin(angle);

  const size_t base = (size_t(patch) * size_t(p.n_heads) + size_t(h)) * size_t(p.head_dim) + size_t(2u * tid);
  const float q0 = m5_bf16_ld(q_buf[base]);
  const float q1 = m5_bf16_ld(q_buf[base + 1u]);
  q_buf[base]      = m5_bf16_st(q0 * cs - q1 * sn);
  q_buf[base + 1u] = m5_bf16_st(q0 * sn + q1 * cs);

  const float k0 = m5_bf16_ld(k_buf[base]);
  const float k1 = m5_bf16_ld(k_buf[base + 1u]);
  k_buf[base]      = m5_bf16_st(k0 * cs - k1 * sn);
  k_buf[base + 1u] = m5_bf16_st(k0 * sn + k1 * cs);
}

// Bidirectional Flash online-softmax SDPA for single image [N_p, 16, 128] BF16.
// 4 query tokens per TG (4 SGs x 32 lanes, each lane holds float4 of 128-dim head).
// Tiles K & V in threadgroup memory (`BK = 16`, 4 KiB K + 4 KiB V = 8 KiB TG mem -> 4x KV reuse!).
// Grid: {n_heads, ceil(n_patches / 4), 1}, TG: {128, 1, 1}.
kernel void oxil_m5_vit_sdpa(
    const device ushort* q_in [[buffer(0)]],   // [N_p, 16, 128] BF16
    const device ushort* k_in [[buffer(1)]],   // [N_p, 16, 128] BF16
    const device ushort* v_in [[buffer(2)]],   // [N_p, 16, 128] BF16
    device ushort* out_bf16 [[buffer(3)]],     // [N_p, 16, 128] BF16
    constant M5VitParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgp.x;
  const uint q_tok = tgp.y * 4u + sg;
  if (h >= p.n_heads) return;

  const uint stride_tok = p.n_heads * 128u;
  const uint h_off = h * 128u;
  const bool valid_q = (q_tok < p.n_patches);

  float4 q4 = float4(0.0f);
  if (valid_q) {
    const ushort4 qu = reinterpret_cast<const device ushort4*>(
        q_in + size_t(q_tok) * size_t(stride_tok) + size_t(h_off) + size_t(lane * 4u))[0];
    q4 = float4(m5_bf16_ld(qu.x), m5_bf16_ld(qu.y), m5_bf16_ld(qu.z), m5_bf16_ld(qu.w)) * p.attn_scale;
  }

  float m_i = -1e30f;
  float l_i = 0.0f;
  float4 o4 = float4(0.0f);

  // Tile 16 K/V rows into threadgroup memory per iteration (16 * 128 * 2B * 2 = 8 KiB).
  threadgroup ushort sh_k[16][128];
  threadgroup ushort sh_v[16][128];

  for (uint kb = 0u; kb < p.n_patches; kb += 16u) {
    const uint k_cnt = metal::min(16u, p.n_patches - kb);
    // 128 threads cooperatively load k_cnt * 128 ushort (each thread loads 16 ushort = 4 ushort4).
    for (uint idx = tid; idx < k_cnt * 32u; idx += 128u) {
      const uint r = idx >> 5u;
      const uint c4 = (idx & 31u) * 4u;
      const size_t src_off = size_t(kb + r) * size_t(stride_tok) + size_t(h_off) + size_t(c4);
      *reinterpret_cast<threadgroup ushort4*>(&sh_k[r][c4]) =
          *reinterpret_cast<const device ushort4*>(k_in + src_off);
      *reinterpret_cast<threadgroup ushort4*>(&sh_v[r][c4]) =
          *reinterpret_cast<const device ushort4*>(v_in + src_off);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_q) {
      for (uint r = 0u; r < k_cnt; ++r) {
        const ushort4 ku = *reinterpret_cast<const threadgroup ushort4*>(&sh_k[r][lane * 4u]);
        const float4 k4 = float4(m5_bf16_ld(ku.x), m5_bf16_ld(ku.y), m5_bf16_ld(ku.z), m5_bf16_ld(ku.w));
        const float score = simd_sum(metal::dot(q4, k4));
        const float m_new = metal::max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : metal::precise::exp(m_i - m_new);
        const float prob = metal::precise::exp(score - m_new);
        const ushort4 vu = *reinterpret_cast<const threadgroup ushort4*>(&sh_v[r][lane * 4u]);
        const float4 v4 = float4(m5_bf16_ld(vu.x), m5_bf16_ld(vu.y), m5_bf16_ld(vu.z), m5_bf16_ld(vu.w));
        o4 = o4 * alpha + v4 * prob;
        l_i = l_i * alpha + prob;
        m_i = m_new;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (valid_q) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    o4 *= inv_l;
    device ushort* dst = out_bf16 + size_t(q_tok) * size_t(stride_tok) + size_t(h_off) + size_t(lane * 4u);
    *reinterpret_cast<device ushort4*>(dst) =
        ushort4(m5_bf16_st(o4.x), m5_bf16_st(o4.y), m5_bf16_st(o4.z), m5_bf16_st(o4.w));
  }
}

// Fused SwiGLU elementwise: out[i] = silu(gate[i]) * up[i] (BF16).
// Grid: {ceil(count / 256), 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_vit_swiglu_mul(
    const device ushort* gate_in [[buffer(0)]],
    const device ushort* up_in [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    constant M5VitParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= p.count) return;
  const float g = m5_bf16_ld(gate_in[gid]);
  const float u = m5_bf16_ld(up_in[gid]);
  out_bf16[gid] = m5_bf16_st(m5_silu(g) * u);
}

// Exact Pixtral PatchMerger 2x2 F.unfold channel-major reorder:
//   in  [gh, gw, D] BF16 -> out [mh * mw, D * 4] BF16
//   out[mr*mw + mc, c*4 + dr*2 + dc] = in[(2*mr + dr)*gw + (2*mc + dc), c]
// Grid: {ceil(D / 64), mh * mw, 1}, TG: {64, 1, 1}.
kernel void oxil_m5_vit_patch_merger_unfold(
    const device ushort* x_in [[buffer(0)]],
    device ushort* out_bf16 [[buffer(1)]],
    constant M5VitParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint c = tgp.x * 64u + tid;
  const uint m_idx = tgp.y;
  const uint mh = p.gh >> 1u;
  const uint mw = p.gw >> 1u;
  if (c >= p.hidden_dim || m_idx >= mh * mw) return;

  const uint mr = m_idx / mw;
  const uint mc = m_idx % mw;
  const uint D = p.hidden_dim;
  const uint r0 = mr * 2u;
  const uint c0 = mc * 2u;
  const ushort v00 = x_in[size_t(r0 * p.gw + c0) * size_t(D) + size_t(c)];
  const ushort v01 = x_in[size_t(r0 * p.gw + c0 + 1u) * size_t(D) + size_t(c)];
  const ushort v10 = x_in[size_t((r0 + 1u) * p.gw + c0) * size_t(D) + size_t(c)];
  const ushort v11 = x_in[size_t((r0 + 1u) * p.gw + c0 + 1u) * size_t(D) + size_t(c)];

  device ushort* dst = out_bf16 + size_t(m_idx) * size_t(D * 4u) + size_t(c * 4u);
  *reinterpret_cast<device ushort4*>(dst) = ushort4(v00, v01, v10, v11);
}

// Exact GELU with tanh approximation (`projector_gelu_tanh_approximate = true`) in-place BF16.
// Grid: {ceil(count / 256), 1, 1}, TG: {256, 1, 1}.
kernel void oxil_m5_vit_gelu_tanh(
    device ushort* x [[buffer(0)]],
    constant M5VitParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= p.count) return;
  const float v = m5_bf16_ld(x[gid]);
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float inner = kSqrt2OverPi * (v + 0.044715f * v * v * v);
  const float res = 0.5f * v * (1.0f + metal::precise::tanh(inner));
  x[gid] = m5_bf16_st(res);
}
)";
  return src;
}

}  // namespace oxil::metal
