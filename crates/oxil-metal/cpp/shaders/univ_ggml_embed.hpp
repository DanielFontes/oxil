#pragma once

#include "ggml/ggml_dequant.hpp"

#include <string>

namespace oxil::metal {

// Pure Metal 3.1/3.2/4.0 GGML token embedding lookup kernels (target + DFlash2 direct & indirect).
// Reuses `ggml_decode_8` with `use_const_lut = true` (zero threadgroup LUT overhead) and
// compile-time per-type specialization across all 17 OXIL GGML types.
inline std::string build_univ_ggml_embed_source(int fixed_type) {
  std::string src = build_ggml_dequant_source(fixed_type, /*use_const_lut=*/true);
  src += R"(
struct UnivGgmlEmbedParams {
  uint M;
  uint H;
  uint ggml_type;
  uint weightless_norm;
  float eps;
  float embed_scale;
  uint pad0;
  uint pad1;
};

struct UnivDfGgmlEmbedParams {
  uint anchor_id;
  uint mask_id;
  uint block_size;
  uint H;
  uint ggml_type;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct UnivDfGgmlAheadState {
  uint anchor_id;
  uint kv_pos;
  uint df_ctx_len;
  uint df_write_head;
  uint keep;
  uint skip;
  uint pad0;
  uint pad1;
  uint commit_idx[16];
};

inline float univ_ggml_decode_embed_row(
    const device uint8_t* w,
    uint tok_id,
    uint H,
    uint ggml_type,
    float scale,
    uint tid,
    device ushort* dst) {
  const ulong row_b = ggml_row_bytes(ggml_type, H);
  const device uint8_t* row_ptr = w + ulong(tok_id) * row_b;
  const uint n_chunks8 = H >> 3u;
  float ss = 0.0f;
  for (uint c8 = tid; c8 < n_chunks8; c8 += 256u) {
    const uint b32 = c8 >> 2u;
    const uint l = c8 & 3u;
    float4 w_lo, w_hi;
    ggml_decode_8(ggml_type, row_ptr, b32, l, nullptr, nullptr, w_lo, w_hi);
    w_lo *= scale;
    w_hi *= scale;
    const uint k0 = c8 * 8u;
    reinterpret_cast<device ushort4*>(dst + k0)[0] =
        ushort4(m5_bf16_st(w_lo.x), m5_bf16_st(w_lo.y), m5_bf16_st(w_lo.z), m5_bf16_st(w_lo.w));
    reinterpret_cast<device ushort4*>(dst + k0 + 4u)[0] =
        ushort4(m5_bf16_st(w_hi.x), m5_bf16_st(w_hi.y), m5_bf16_st(w_hi.z), m5_bf16_st(w_hi.w));
    ss += dot(w_lo, w_lo) + dot(w_hi, w_hi);
  }
  return ss;
}

// Grid: {1, M, 1}, TG: {256, 1, 1}.
kernel void univ_embed_ggml_tokens(
    const device uint* tok_ids [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant UnivGgmlEmbedParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  if (row >= p.M) return;
  const uint tok_id = tok_ids[row];
  device ushort* dst = out + size_t(row) * size_t(p.H);
  float ss = univ_ggml_decode_embed_row(w, tok_id, p.H, p.ggml_type, p.embed_scale, tid, dst);
  if (p.weightless_norm != 0u) {
    threadgroup float sm[8];
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += sm[i];
    const float inv = metal::rsqrt(tot / float(p.H) + p.eps);
    for (uint c = tid; c < p.H; c += 256u) {
      dst[c] = m5_bf16_st(m5_bf16_ld(dst[c]) * inv);
    }
  }
}

// Grid: {1, B, 1}, TG: {256, 1, 1}.
kernel void univ_df_embed_ggml_block(
    const device uint8_t* w [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant UnivDfGgmlEmbedParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint slot = tgp.y;
  if (slot >= p.block_size) return;
  const uint tok_id = (slot == 0u) ? p.anchor_id : p.mask_id;
  device ushort* dst = out + size_t(slot) * size_t(p.H);
  (void)univ_ggml_decode_embed_row(w, tok_id, p.H, p.ggml_type, 1.0f, tid, dst);
}

// Grid: {1, B, 1}, TG: {256, 1, 1}.
kernel void univ_df_embed_ggml_indirect(
    const device uint8_t* w [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    const device UnivDfGgmlAheadState* ahead [[buffer(2)]],
    constant UnivDfGgmlEmbedParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (ahead->skip != 0u) return;
  const uint slot = tgp.y;
  if (slot >= p.block_size) return;
  const uint tok_id = (slot == 0u) ? ahead->anchor_id : p.mask_id;
  device ushort* dst = out + size_t(slot) * size_t(p.H);
  (void)univ_ggml_decode_embed_row(w, tok_id, p.H, p.ggml_type, 1.0f, tid, dst);
}
)";
  return src;
}

}  // namespace oxil::metal
