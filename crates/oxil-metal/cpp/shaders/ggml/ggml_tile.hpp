#pragma once

#include "ggml_dequant.hpp"

#include <string>

namespace oxil::metal {

// Shared model-agnostic GGML GPU tile dequantizer (`16 rows/TG` = 4x lower LUT copy cost +
// compile-time type specialization) and column-tile scatter helper (<= 24 MiB BF16 scratch).
inline std::string build_ggml_tile_source(int fixed_type = -1) {
  std::string src = build_ggml_dequant_source(fixed_type, false);
  src += R"(
struct GgmlDequantTileParams {
  uint row_start;
  uint n_rows;
  uint K;
  uint ggml_type;
};

// Dequantizes rows `[row_start .. row_start + n_rows)` of ANY GGML weight tensor directly into a
// contiguous `[n_rows, K]` BF16 tile buffer (`16 rows/TG` = `4` SGs x `4` rows, exact SRAM LUT).
// Grid: {ceil(n_rows / 16), 1, 1}, TG: {128, 1, 1}.
kernel void oxil_ggml_dequant_to_bf16(
    const device uint8_t* w [[buffer(0)]],
    device ushort* out_bf16 [[buffer(1)]],
    constant GgmlDequantTileParams& p [[buffer(2)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_GGML_SETUP_LUT(p.ggml_type, tid, 128u);

  const uint r_base = tgp * 16u + sg * 4u;
  if (r_base >= p.n_rows) return;
  const uint nr = min(4u, p.n_rows - r_base);
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const uint n_b32 = p.K >> 5u;
  const uint l = lane & 3u;

  for (uint i = 0u; i < nr; ++i) {
    const uint local_row = r_base + i;
    const uint src_row = p.row_start + local_row;
    const device uint8_t* w_row = w + ulong(src_row) * row_b;
    device ushort* dst = out_bf16 + ulong(local_row) * ulong(p.K);
    for (uint b32 = (lane >> 2u); b32 < n_b32; b32 += 8u) {
      float4 w_lo, w_hi;
      ggml_decode_8(p.ggml_type, w_row, b32, l, tg_lut, tg_signs, w_lo, w_hi);
      const uint k0 = b32 * 32u + l * 8u;
      reinterpret_cast<device ushort4*>(dst + k0)[0] =
          ushort4(m5_bf16_st(w_lo.x), m5_bf16_st(w_lo.y), m5_bf16_st(w_lo.z), m5_bf16_st(w_lo.w));
      reinterpret_cast<device ushort4*>(dst + k0 + 4u)[0] =
          ushort4(m5_bf16_st(w_hi.x), m5_bf16_st(w_hi.y), m5_bf16_st(w_hi.z), m5_bf16_st(w_hi.w));
    }
  }
}

struct GgmlScatterColsParams {
  uint T;
  uint n_tile;
  uint n_total;
  uint col_start;
  uint is_f32;
  uint pad0;
};

// Scatters contiguous `[T, n_tile]` output tile into `[T, n_total]` at `col_start`.
// Grid: {ceil(n_tile / 256), T, 1}, TG: {256, 1, 1}.
kernel void oxil_ggml_scatter_cols(
    const device uint8_t* src [[buffer(0)]],
    device uint8_t* dst [[buffer(1)]],
    constant GgmlScatterColsParams& p [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]]) {
  const uint c = tid.x;
  const uint t = tid.y;
  if (c >= p.n_tile || t >= p.T) return;
  const ulong s_idx = ulong(t) * ulong(p.n_tile) + ulong(c);
  const ulong d_idx = ulong(t) * ulong(p.n_total) + ulong(p.col_start + c);
  if (p.is_f32 != 0u) {
    reinterpret_cast<device float*>(dst)[d_idx] =
        reinterpret_cast<const device float*>(src)[s_idx];
  } else {
    reinterpret_cast<device ushort*>(dst)[d_idx] =
        reinterpret_cast<const device ushort*>(src)[s_idx];
  }
}
)";
  return src;
}

}  // namespace oxil::metal
