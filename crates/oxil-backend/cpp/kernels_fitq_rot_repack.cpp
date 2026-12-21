#include "kernels_fitq.hpp"
#include "kernels_fitq_common.hpp"

#include <climits>
#include <stdexcept>
#include <string>
#include <utility>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const std::string kRepackHeader = R"(
using namespace metal;

constant uchar ORDER_T1P5[12] = {
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};
constant uchar ORDER_T2[16] = {
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
};
constant uchar ORDER_T2P5[20] = {
  0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 4, 9, 14, 19
};
constant uchar ORDER_T3[24] = {
  0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21, 4, 5, 10, 11, 16, 17, 22, 23
};
constant uchar ORDER_T3P5[28] = {
  12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};
constant uchar ORDER_T4[32] = {
  16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
};
constant uchar ORDER_T5[40] = {
  16, 17, 18, 19, 22, 23, 24, 25, 28, 29, 30, 31, 34, 35, 36, 37,
  20, 21, 0, 1, 2, 3, 26, 27, 4, 5, 6, 7, 32, 33, 8, 9, 10, 11, 38, 39, 12, 13, 14, 15
};
constant uchar ORDER_T6[48] = {
  16, 17, 18, 19, 24, 25, 26, 27, 32, 33, 34, 35, 40, 41, 42, 43,
  20, 21, 22, 23, 0, 1, 2, 3, 28, 29, 30, 31, 4, 5, 6, 7,
  36, 37, 38, 39, 8, 9, 10, 11, 44, 45, 46, 47, 12, 13, 14, 15
};

template <int CODE>
inline uchar fitq_perm(uint idx) {
  if constexpr (CODE == 0) return ORDER_T2[idx];
  else if constexpr (CODE == 1) return ORDER_T2P5[idx];
  else if constexpr (CODE == 2) return ORDER_T3[idx];
  else if constexpr (CODE == 3) return ORDER_T3P5[idx];
  else if constexpr (CODE == 4) return ORDER_T4[idx];
  else if constexpr (CODE == 5) return ORDER_T5[idx];
  else if constexpr (CODE == 6) return ORDER_T6[idx];
  else return ORDER_T1P5[idx];
}
)";

// 1 thread per (tr, tile_col) tile -> repacks all `W / 4` uint4 planes into column-group order.
const std::string kRepackSrc = R"(
  const uint tc_abs = thread_position_in_grid.x;
  const uint tr = thread_position_in_grid.y;
  const uint n_tiles = uint(src_shape[0]);
  const uint k_tiles = uint(src_shape[1]);
  if (tc_abs >= k_tiles || tr >= n_tiles) return;

  constexpr uint W = (CODE == 0) ? 16u : ((CODE == 1) ? 20u : ((CODE == 2) ? 24u :
                     ((CODE == 3) ? 28u : ((CODE == 4) ? 32u : ((CODE == 5) ? 40u :
                     ((CODE == 6) ? 48u : 12u))))));
  constexpr uint QG = W / 4u;

  const uint tile_off = tc_abs & ~31u;
  const uint tc = tc_abs & 31u;
  const uint gw = min(32u, k_tiles - tile_off);

  const device uint32_t* src_tile = src + (size_t(tr) * size_t(k_tiles) + size_t(tc_abs)) * size_t(W);
  device uint4* dst_grp =
      (device uint4*)(dst + (size_t(tr) * size_t(k_tiles) + size_t(tile_off)) * size_t(W));

  for (uint qg = 0u; qg < QG; ++qg) {
    const uint base = qg * 4u;
    const uint4 packed = uint4(
        src_tile[fitq_perm<CODE>(base)],
        src_tile[fitq_perm<CODE>(base + 1u)],
        src_tile[fitq_perm<CODE>(base + 2u)],
        src_tile[fitq_perm<CODE>(base + 3u)]);
    dst_grp[size_t(qg) * size_t(gw) + size_t(tc)] = packed;
  }
)";

// Decoupled input rotation + exact stored-half row sum (`x_rot [M, K] half`, `x_sum [M] f32`).
// 1 TG (256 threads = 8 SGs) per row `m` -> 0-ULP bit-identical across M = 1..N.
const std::string kRotateInSrc = R"(
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint m = threadgroup_position_in_grid.y;
  const uint K = uint(x_shape[1]);
  auto x_row = x + size_t(m) * size_t(K);
  device half* out_row = x_rot + size_t(m) * size_t(K);

  constexpr int G = (ROT_IN > 128) ? (ROT_IN / 128) : 1;
  threadgroup float smem[G * 129];
  threadgroup float sg_sums[8];
  float local_sum = 0.0f;

  if constexpr (ROT_IN == 1) {
    for (uint c = tid; c < K; c += 256u) {
      const half h = half(float(x_row[c]));
      out_row[c] = h;
      local_sum += float(h);
    }
  } else if constexpr (ROT_IN <= 128) {
    for (uint chunk = sg * 128u; chunk < K; chunk += 1024u) {
      const uint c_base = chunk + lane * 4u;
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (c_base < K) {
        v0 = float(x_row[c_base]);
        v1 = float(x_row[c_base + 1u]);
        v2 = float(x_row[c_base + 2u]);
        v3 = float(x_row[c_base + 3u]);
        if constexpr (HAS_ISIGN != 0) {
          fitq_apply_sign4(isign, size_t(c_base), v0, v1, v2, v3);
        }
      }
      fitq_fwht_simd_v4<ROT_IN, true>(v0, v1, v2, v3, lane);
      if (c_base < K) {
        const half h0 = half(v0), h1 = half(v1), h2 = half(v2), h3 = half(v3);
        out_row[c_base] = h0;
        out_row[c_base + 1u] = h1;
        out_row[c_base + 2u] = h2;
        out_row[c_base + 3u] = h3;
        local_sum += (float(h0) + float(h1)) + (float(h2) + float(h3));
      }
    }
  } else {
    constexpr float INV_SQRT = (ROT_IN == 256) ? 0.0625f :
                               ((ROT_IN == 512) ? 0.04419417382415922f :
                               ((ROT_IN == 1024) ? 0.03125f :
                               ((ROT_IN == 2048) ? 0.02209708691207961f : 0.015625f)));
    constexpr uint SUBS_PER_SG = 32u / uint(G);
    const uint n_blocks = K / uint(ROT_IN);
    for (uint blk = 0u; blk < n_blocks; ++blk) {
      const uint blk_off = blk * uint(ROT_IN);
      // Stage 1: length-128 unnormalized FWHT inside each simdgroup -> smem[g_idx * 129 + local].
      for (uint g_idx = sg; g_idx < uint(G); g_idx += 8u) {
        const uint col_base = blk_off + g_idx * 128u + lane * 4u;
        float v0 = float(x_row[col_base]);
        float v1 = float(x_row[col_base + 1u]);
        float v2 = float(x_row[col_base + 2u]);
        float v3 = float(x_row[col_base + 3u]);
        if constexpr (HAS_ISIGN != 0) {
          fitq_apply_sign4(isign, size_t(col_base), v0, v1, v2, v3);
        }
        fitq_fwht_simd_v4<128, false>(v0, v1, v2, v3, lane);
        const uint s_off = g_idx * 129u + lane * 4u;
        smem[s_off] = v0;
        smem[s_off + 1u] = v1;
        smem[s_off + 2u] = v2;
        smem[s_off + 3u] = v3;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Stage 2: length-G FWHT across stride-128 slices (bank-conflict-free stride 129).
      const uint sub_in_sg = lane / uint(G);
      const uint k_idx = lane & (uint(G) - 1u);
      for (uint sub_base = sg * SUBS_PER_SG; sub_base < 128u; sub_base += 8u * SUBS_PER_SG) {
        const uint sub = sub_base + sub_in_sg;
        float v = smem[k_idx * 129u + sub];
        v = fitq_fwht_simd_g(v, uint(G), lane) * INV_SQRT;
        smem[k_idx * 129u + sub] = v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Stage 3: coalesced half4 writeback + exact sum of stored halfs.
      for (uint i = tid * 4u; i < uint(ROT_IN); i += 1024u) {
        const uint k_slice = i >> 7u;
        const uint sub = i & 127u;
        const uint s_off = k_slice * 129u + sub;
        const half h0 = half(smem[s_off]);
        const half h1 = half(smem[s_off + 1u]);
        const half h2 = half(smem[s_off + 2u]);
        const half h3 = half(smem[s_off + 3u]);
        ((device half4*)(out_row + blk_off + i))[0] = half4(h0, h1, h2, h3);
        local_sum += (float(h0) + float(h1)) + (float(h2) + float(h3));
      }
      if (blk + 1u < n_blocks) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  const float sg_sum = simd_sum(local_sum);
  if (lane == 0u) sg_sums[sg] = sg_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float total = 0.0f;
    for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
    x_sum[m] = total;
  }
)";

const std::string kDecodeInt8RowSrc = R"(
  const uint c = thread_position_in_grid.x;
  const uint i = thread_position_in_grid.y;
  const uint rows = uint(q_shape[0]);
  const uint cols = uint(q_shape[1]);
  const uint n_idx = uint(indices_shape[0]);
  if (c >= cols || i >= n_idx) return;

  const uint row = uint(indices[i]);
  if (row >= rows) {
    out[size_t(i) * size_t(cols) + size_t(c)] = bfloat(0.0f);
    return;
  }
  const float sc = rscale[row];
  const uint8_t qv = q[size_t(row) * size_t(cols) + size_t(c)];
  out[size_t(i) * size_t(cols) + size_t(c)] = bfloat((float(qv) - 128.0f) * sc);
)";

const std::string kDecodePackedRowHeader = fitq::kFitqCommonHeader + R"(
// Extracts an L-bit MSB-first tail-biting window from a canonical ring of `w_c` coarse words.
inline uint32_t fitq_ring_window(
    const device uint32_t* cw, uint w_c, uint b_bits, uint ks_c, uint l_bits, uint t) {
  const uint end = (t + 1u) * ks_c;
  if (b_bits == 32u * w_c) {
    const uint start = (end + b_bits - l_bits) % b_bits;
    const uint wi = start >> 5u;
    const uint sh = start & 31u;
    const uint next = (wi + 1u == w_c) ? 0u : (wi + 1u);
    const uint32_t raw = (sh == 0u) ? cw[wi] : ((cw[wi] << sh) | (cw[next] >> (32u - sh)));
    return (l_bits == 32u) ? raw : (raw >> (32u - l_bits));
  }
  uint32_t x = 0u;
  for (int j = int(l_bits) - 1; j >= 0; --j) {
    const uint pos = (end + b_bits - 1u - uint(j)) % b_bits;
    const uint bit = (cw[pos >> 5u] >> (31u - (pos & 31u))) & 1u;
    x = (x << 1u) | bit;
  }
  return x;
}

template <int CODE>
inline uint32_t fitq_ring_step_d(
    const device uint32_t* ring, uint n_vals, uint t) {
  const uint n_steps = n_vals >> 2u;
  const uint p = t & 3u;
  constexpr uint KS_C = (CODE == 1) ? 10u : ((CODE == 2) ? 12u : ((CODE == 3 || CODE == 7) ? 6u : 8u));
  constexpr uint L_BITS = (CODE == 3 || CODE == 7) ? 24u : 32u;
  const uint b_c = n_steps * KS_C;
  const uint w_c = (b_c + 31u) >> 5u;
  const uint32_t win = fitq_ring_window(ring, w_c, b_c, KS_C, L_BITS, t);
  if constexpr (CODE <= 2 || CODE == 7) {
    const uint32_t r1 = win * FITQ_SYAV_K[p];
    const uint32_t y = r1 & 0x87878787u;
    return (y + (y << 4u)) + r1;
  } else {
    const device uint32_t* fw = ring + w_c;
    const uint32_t a = win * FITQ_STEP_K0[p];
    uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
    if constexpr (CODE != 3) {
      cv += (win * FITQ_STEP_K1[p]) & 0x0F0F0F0Fu;
    }
    if constexpr (CODE == 3 || CODE == 4) {
      const uint32_t fv = (fw[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
      return cv + (fv << 2u);
    } else if constexpr (CODE == 5) {
      const uint g = t >> 3u;
      const uint32_t u0 = fw[3u * g], u1 = fw[3u * g + 1u], u2 = fw[3u * g + 2u];
      const uint m = t & 7u;
      uint32_t fv;
      if (m == 0u) fv = u0 & 0x07070707u;
      else if (m == 1u) fv = (u0 >> 3u) & 0x07070707u;
      else if (m == 2u) fv = u1 & 0x07070707u;
      else if (m == 3u) fv = (u1 >> 3u) & 0x07070707u;
      else if (m == 4u) fv = u2 & 0x07070707u;
      else if (m == 5u) fv = (u2 >> 3u) & 0x07070707u;
      else if (m == 6u) fv = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
      else fv = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
      return (cv << 2u) + ((fv << 3u) - fv);
    } else {
      const uint32_t fv = (fw[t >> 1u] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
      return (cv << 2u) + fv + (fv << 1u);
    }
  }
}
)";

const std::string kDecodePackedRowSrc = R"(
  const uint step_abs = thread_position_in_grid.x;
  const uint i = thread_position_in_grid.y;
  const uint cols = uint(meta[0]);
  const uint rows = uint(words_shape[0]);
  const uint n_idx = uint(indices_shape[0]);
  if (step_abs >= (cols >> 2u) || i >= n_idx) return;

  constexpr uint W_FULL = uint(fitq_tile_words<CODE>());
  const uint row = uint(indices[i]);
  device bfloat* dst = out + size_t(i) * size_t(cols) + size_t(step_abs) * 4u;
  if (row >= rows) {
    dst[0] = bfloat(0.0f);
    dst[1] = bfloat(0.0f);
    dst[2] = bfloat(0.0f);
    dst[3] = bfloat(0.0f);
    return;
  }
  const uint row_w = uint(words_shape[1]);
  const device uint32_t* row_ptr = words + size_t(row) * size_t(row_w);

  const uint ring_idx = step_abs >> 6u;
  const uint t_in_ring = step_abs & 63u;
  const uint full_rings = cols >> 8u;
  const uint n_vals = (ring_idx < full_rings) ? 256u : (cols & 255u);
  const device uint32_t* ring_ptr = row_ptr + size_t(ring_idx) * size_t(W_FULL);

  const uint32_t d = fitq_ring_step_d<CODE>(ring_ptr, n_vals, t_in_ring);
  const float4 qf = float4(as_type<uchar4>(d)) - float4(fitq_centre_f32<CODE>());
  const float sc = rscale[row];
  dst[0] = bfloat(qf.x * sc);
  dst[1] = bfloat(qf.y * sc);
  dst[2] = bfloat(qf.z * sc);
  dst[3] = bfloat(qf.w * sc);
)";

}  // namespace

namespace fitq {

std::pair<mx::array, mx::array> fitq_rotate_in_arrays(
    const mx::array& x_2d,
    const mx::array& isign,
    bool has_isign,
    int rot_in) {
  static const auto k_rot = mx::fast::metal_kernel(
      "oxil_fitq_rotate_in",
      {"x", "isign"},
      {"x_rot", "x_sum"},
      kRotateInSrc,
      kFitqCommonHeader);

  if (!is_valid_rot_in(rot_in)) {
    throw std::invalid_argument("op_fitq_rotate_in: invalid rot_in");
  }
  if (x_2d.ndim() != 2 || !is_float_dtype(x_2d.dtype())) {
    throw std::invalid_argument("op_fitq_rotate_in expects 2D float/f16/bf16 input [M, K]");
  }
  const int m = x_2d.shape(0);
  const int k = x_2d.shape(1);
  if (m <= 0 || k <= 0 || (k % rot_in) != 0) {
    throw std::invalid_argument("op_fitq_rotate_in: K must be a positive multiple of rot_in");
  }
  if (rot_in > 1 && (k % 16) != 0) {
    throw std::invalid_argument("op_fitq_rotate_in: rotated K must be a multiple of 16");
  }
  const bool use_isign = has_isign && (rot_in > 1);
  mx::array x_c = mx::contiguous(x_2d);
  mx::array sig_c = use_isign ? mx::contiguous(mx::reshape(isign, {static_cast<int>(isign.size())}))
                              : mx::zeros({1}, mx::uint32);
  if (use_isign) {
    const size_t min_words = (static_cast<size_t>(k) + 31u) / 32u;
    if (isign.dtype() != mx::uint32 || isign.size() < min_words) {
      throw std::invalid_argument("op_fitq_rotate_in: isign must be uint32 with >= ceil(K/32) words");
    }
  }
  auto outs = k_rot(
      {x_c, sig_c},
      {mx::Shape{m, k}, mx::Shape{m}},
      {mx::float16, mx::float32},
      {256, m, 1},
      {256, 1, 1},
      {{"T", x_c.dtype()}, {"ROT_IN", rot_in}, {"HAS_ISIGN", use_isign ? 1 : 0}},
      std::nullopt,
      false,
      {});
  return {std::move(outs.at(0)), std::move(outs.at(1))};
}

}  // namespace fitq

std::unique_ptr<MlxArray> op_fitq_repack_tiles(
    const MlxArray& canonical_words,
    std::int32_t n_rows,
    std::int32_t k_cols,
    std::int32_t code_id) {
  static const auto k_repack = mx::fast::metal_kernel(
      "oxil_fitq_repack_tiles",
      {"src"},
      {"dst"},
      kRepackSrc,
      kRepackHeader);

  const int n = static_cast<int>(n_rows);
  const int k = static_cast<int>(k_cols);
  const int cid = static_cast<int>(code_id);
  const int w = fitq::code_tile_words(cid);
  if (n <= 0 || k <= 0 || (n % 16) != 0 || (k % 16) != 0) {
    throw std::invalid_argument("op_fitq_repack_tiles requires positive multiples of 16");
  }
  const int n_tiles = n / 16;
  const int k_tiles = k / 16;
  const size_t expected = static_cast<size_t>(n_tiles) * static_cast<size_t>(k_tiles) *
                          static_cast<size_t>(w);
  if (canonical_words.inner.dtype() != mx::uint32 || canonical_words.inner.size() != expected) {
    throw std::invalid_argument("op_fitq_repack_tiles: dtype/size mismatch");
  }
  if (expected > static_cast<size_t>(INT32_MAX)) {
    throw std::invalid_argument("op_fitq_repack_tiles: tensor exceeds int32 element limit");
  }
  mx::array src_3d = mx::contiguous(mx::reshape(canonical_words.inner, {n_tiles, k_tiles, w}));
  mx::Shape out_shape =
      ((static_cast<size_t>(k) * static_cast<size_t>(w)) % 256u == 0u)
          ? mx::Shape{n, static_cast<int>((static_cast<size_t>(k) * static_cast<size_t>(w)) / 256u)}
          : mx::Shape{static_cast<int>(expected)};

  const int gx = ((k_tiles + 31) / 32) * 32;
  const int gy = ((n_tiles + 7) / 8) * 8;
  auto outs = k_repack(
      {src_3d},
      {out_shape},
      {mx::uint32},
      {gx, gy, 1},
      {32, 8, 1},
      {{"CODE", cid}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArrayPair> op_fitq_rotate_in(
    const MlxArray& x,
    const MlxArray& isign,
    bool has_isign,
    std::int32_t rot_in) {
  auto [x_rot, x_sum] = fitq::fitq_rotate_in_arrays(x.inner, isign.inner, has_isign, int(rot_in));
  auto pair = std::make_unique<MlxArrayPair>();
  pair->first = std::make_unique<MlxArray>(std::move(x_rot));
  pair->second = std::make_unique<MlxArray>(std::move(x_sum));
  return pair;
}

std::unique_ptr<MlxArray> op_fitq_decode_int8row(
    const MlxArray& q,
    const MlxArray& rscale,
    const MlxArray& indices) {
  static const auto k_int8 = mx::fast::metal_kernel(
      "oxil_fitq_decode_int8row",
      {"q", "rscale", "indices"},
      {"out"},
      kDecodeInt8RowSrc,
      "using namespace metal;\n");

  if (q.inner.ndim() != 2 || q.inner.dtype() != mx::uint8 ||
      q.inner.shape(0) <= 0 || q.inner.shape(1) <= 0 ||
      rscale.inner.ndim() != 1 || rscale.inner.dtype() != mx::float32 ||
      rscale.inner.shape(0) != q.inner.shape(0) ||
      !mx::issubdtype(indices.inner.dtype(), mx::integer)) {
    throw std::invalid_argument("op_fitq_decode_int8row: invalid q/rscale/indices shape or dtype");
  }
  const int cols = q.inner.shape(1);
  mx::Shape out_shape = indices.inner.shape();
  out_shape.push_back(cols);
  const int n_idx = static_cast<int>(indices.inner.size());
  if (n_idx == 0) {
    return std::make_unique<MlxArray>(mx::zeros(out_shape, mx::bfloat16));
  }
  mx::array idx_u32 = mx::contiguous(mx::astype(mx::reshape(indices.inner, {n_idx}), mx::uint32));
  mx::array q_c = mx::contiguous(q.inner);
  mx::array rs_c = mx::contiguous(rscale.inner);
  const int gx = ((cols + 255) / 256) * 256;
  auto outs = k_int8(
      {q_c, rs_c, idx_u32},
      {mx::Shape{n_idx, cols}},
      {mx::bfloat16},
      {gx, n_idx, 1},
      {256, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(mx::reshape(outs.at(0), out_shape));
}

std::unique_ptr<MlxArray> op_fitq_decode_packedrow(
    const MlxArray& words,
    const MlxArray& rscale,
    const MlxArray& indices,
    std::int32_t cols_i32,
    std::int32_t code_id) {
  static const auto k_pr = mx::fast::metal_kernel(
      "oxil_fitq_decode_packedrow",
      {"words", "rscale", "indices", "meta"},
      {"out"},
      kDecodePackedRowSrc,
      kDecodePackedRowHeader);

  const int cols = static_cast<int>(cols_i32);
  const int cid = static_cast<int>(code_id);
  (void)fitq::code_tile_words(cid);
  const int expected_rw = fitq::packed_row_words(cols, cid);
  if (cols <= 0 || (cols % 32) != 0 || words.inner.ndim() != 2 ||
      words.inner.shape(0) <= 0 || words.inner.shape(1) != expected_rw ||
      words.inner.dtype() != mx::uint32 || rscale.inner.ndim() != 1 ||
      rscale.inner.dtype() != mx::float32 || rscale.inner.shape(0) != words.inner.shape(0) ||
      !mx::issubdtype(indices.inner.dtype(), mx::integer)) {
    throw std::invalid_argument("op_fitq_decode_packedrow: invalid words/rscale/indices/cols");
  }
  mx::Shape out_shape = indices.inner.shape();
  out_shape.push_back(cols);
  const int n_idx = static_cast<int>(indices.inner.size());
  if (n_idx == 0) {
    return std::make_unique<MlxArray>(mx::zeros(out_shape, mx::bfloat16));
  }
  mx::array idx_u32 = mx::contiguous(mx::astype(mx::reshape(indices.inner, {n_idx}), mx::uint32));
  mx::array w_c = mx::contiguous(words.inner);
  mx::array rs_c = mx::contiguous(rscale.inner);
  mx::array meta = mx::array({cols}, mx::int32);
  const int n_steps = cols / 4;
  const int gx = ((n_steps + 127) / 128) * 128;
  auto outs = k_pr(
      {w_c, rs_c, idx_u32, meta},
      {mx::Shape{n_idx, cols}},
      {mx::bfloat16},
      {gx, n_idx, 1},
      {128, 1, 1},
      {{"CODE", cid}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(mx::reshape(outs.at(0), out_shape));
}

}  // namespace oxil::bridge
