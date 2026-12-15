#include "kernels_fitq.hpp"
#include "kernels_fitq_common.hpp"

#include <stdexcept>
#include <string>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const std::string kFitqGemmHeader =
    "#include <metal_simdgroup_matrix>\n" + fitq::kFitqCommonHeader;

// Kernel 3: Exact 16,384 B (16.0 KB) TG SRAM prefill trellis GEMM (`BM=32, BN=128, BK=32, BKP=40`).
// Fits 2 TG/core on Apple M1-M4 (zero 128-byte occupancy cliff), dynamic (M, N, K, rot_out)
// (~7 PSOs total), bounds-checked A/B loads, and fused rscale + delta_c*x_sum + FWHT + osign.
const std::string kTrellisGemmSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint tg_n = threadgroup_position_in_grid.x;
  const uint tg_m = threadgroup_position_in_grid.y;

  const uint M = uint(meta[0]);
  const uint N = uint(meta[1]);
  const uint K = uint(meta[2]);
  const int rot_out = meta[3];

  const uint n0 = tg_n * 128u;
  const uint tr0 = tg_n * 8u;
  const uint m0 = tg_m * 32u;
  if (n0 >= N || m0 >= M) return;

  constexpr uint W = uint(fitq_tile_words<CODE>());
  constexpr half C0_H = half(fitq_c0_f32<CODE>());
  constexpr float DELTA_C = fitq_delta_c_f32<CODE>();
  const uint n_tile_rows = N >> 4u;
  const uint k_tiles = K >> 4u;

  // EXACT 16,384 bytes TG SRAM shared between K-loop (sA 2,560 B + sB 10,240 B = 12,800 B)
  // and epilogue (sC 32 x 128 x 4 B = 16,384 B).
  threadgroup float smem_f[4096];
  threadgroup half* sA = (threadgroup half*)smem_f;
  threadgroup half* sB = sA + 1280u;  // 32 * 40 = 1280 halfs (16-byte aligned)

  simdgroup_float8x8 acc[4][4];
  for (uint mi = 0u; mi < 4u; ++mi) {
    for (uint ni = 0u; ni < 4u; ++ni) {
      acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  // Thread mapping for cooperative A load (128 threads -> 32 x 32 = 8 halfs/thread).
  const uint a_r = tid >> 2u;
  const uint a_c0 = (tid & 3u) * 8u;

  // Thread mapping for cooperative B decode (128 threads -> 8 tr x 2 tc x 4 g x 2 half_g).
  const uint tr_loc = tid >> 4u;
  const uint tc_loc = (tid >> 3u) & 1u;
  const uint g = (tid >> 1u) & 3u;
  const uint half_g = tid & 1u;
  const uint tr = tr0 + tr_loc;
  const uint b_row_base = tr_loc * 16u + g * 4u + half_g * 2u;
  const uint b_col_base = tc_loc * 16u;

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    // 1. Load sA[32][40] with bounds check on both M and K.
    threadgroup half4* sa_dst = (threadgroup half4*)(sA + a_r * 40u + a_c0);
    if (m0 + a_r < M) {
      const size_t row_off = size_t(m0 + a_r) * size_t(K);
      const uint c0 = k0 + a_c0;
      sa_dst[0] = (c0 < K) ? ((const device half4*)(x_rot + row_off + size_t(c0)))[0] : half4(0.0h);
      sa_dst[1] = (c0 + 4u < K) ? ((const device half4*)(x_rot + row_off + size_t(c0 + 4u)))[0]
                                : half4(0.0h);
    } else {
      sa_dst[0] = half4(0.0h);
      sa_dst[1] = half4(0.0h);
    }

    // 2. Decode sB[128][40] in native FP16 (exact 0-ULP `half(q) - half(C0)`).
    const uint tile_col = (k0 >> 4u) + tc_loc;
    if (tr < n_tile_rows && tile_col < k_tiles) {
      const uint tile_off = tile_col & ~31u;
      const uint tc = tile_col & 31u;
      const uint gw = min(32u, k_tiles - tile_off);
      const device uint4* grp_u4 = (const device uint4*)(
          words + (size_t(tr) * size_t(k_tiles) + size_t(tile_off)) * size_t(W));
      FitqGroupWords fw;
      fitq_load_group_words<CODE>(grp_u4, gw, tc, g, fw);
      for (uint dr = 0u; dr < 2u; ++dr) {
        threadgroup half4* sb_dst =
            (threadgroup half4*)(sB + (b_row_base + dr) * 40u + b_col_base);
        const uint step_row = half_g * 2u + dr;
        for (uint cq = 0u; cq < 4u; ++cq) {
          const uint32_t d = fitq_step_d<CODE>(fw, step_row * 4u + cq);
          sb_dst[cq] = half4(as_type<uchar4>(d)) - half4(C0_H);
        }
      }
    } else {
      for (uint dr = 0u; dr < 2u; ++dr) {
        threadgroup half4* sb_dst =
            (threadgroup half4*)(sB + (b_row_base + dr) * 40u + b_col_base);
        sb_dst[0] = half4(0.0h);
        sb_dst[1] = half4(0.0h);
        sb_dst[2] = half4(0.0h);
        sb_dst[3] = half4(0.0h);
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Tensor-core MMA across BK = 32 (4 steps of 8).
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_half8x8 a_frag[4];
      simdgroup_half8x8 b_frag[4];
      for (uint mi = 0u; mi < 4u; ++mi) {
        simdgroup_load(a_frag[mi], sA + (mi * 8u) * 40u + kk, 40u, ulong2(0, 0), false);
      }
      for (uint ni = 0u; ni < 4u; ++ni) {
        simdgroup_load(b_frag[ni], sB + (sg * 32u + ni * 8u) * 40u + kk, 40u, ulong2(0, 0), true);
      }
      for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint ni = 0u; ni < 4u; ++ni) {
          simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 4. Epilogue reusing the EXACT same 16,384 B SRAM buffer as sC[32][128].
  for (uint mi = 0u; mi < 4u; ++mi) {
    for (uint ni = 0u; ni < 4u; ++ni) {
      simdgroup_store(acc[mi][ni], smem_f + (mi * 8u) * 128u + sg * 32u + ni * 8u, 128u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col_local = lane * 4u;
  const uint col_abs = n0 + col_local;
  const float rs0 = (col_abs < N) ? rscale[col_abs] : 0.0f;
  const float rs1 = (col_abs + 1u < N) ? rscale[col_abs + 1u] : 0.0f;
  const float rs2 = (col_abs + 2u < N) ? rscale[col_abs + 2u] : 0.0f;
  const float rs3 = (col_abs + 3u < N) ? rscale[col_abs + 3u] : 0.0f;

  for (uint ml = sg; ml < 32u; ml += 4u) {
    const uint m_abs = m0 + ml;
    if (m_abs >= M) continue;
    const float xs = (DELTA_C != 0.0f) ? (DELTA_C * x_sum[m_abs]) : 0.0f;
    const threadgroup float* crow = smem_f + ml * 128u + col_local;
    float v0 = (col_abs < N) ? ((crow[0] + xs) * rs0) : 0.0f;
    float v1 = (col_abs + 1u < N) ? ((crow[1] + xs) * rs1) : 0.0f;
    float v2 = (col_abs + 2u < N) ? ((crow[2] + xs) * rs2) : 0.0f;
    float v3 = (col_abs + 3u < N) ? ((crow[3] + xs) * rs3) : 0.0f;

    fitq_fwht_simd_v4_dyn(rot_out, v0, v1, v2, v3, lane);
    if constexpr (HAS_OSIGN != 0) {
      if (rot_out > 1 && col_abs < N) {
        fitq_apply_sign4(osign, size_t(col_abs), v0, v1, v2, v3);
      }
    }

    device T* dst = out + size_t(m_abs) * size_t(N) + size_t(col_abs);
    if (col_abs + 3u < N) {
      dst[0] = T(v0);
      dst[1] = T(v1);
      dst[2] = T(v2);
      dst[3] = T(v3);
    } else {
      if (col_abs < N) dst[0] = T(v0);
      if (col_abs + 1u < N) dst[1] = T(v1);
      if (col_abs + 2u < N) dst[2] = T(v2);
    }
  }
)";

// Exact 16,384 B TG SRAM prefill GEMM for FITQ `plain8` (`(u8 - 128) * rscale`).
const std::string kPlain8GemmSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint tg_n = threadgroup_position_in_grid.x;
  const uint tg_m = threadgroup_position_in_grid.y;

  const uint M = uint(meta[0]);
  const uint N = uint(meta[1]);
  const uint K = uint(meta[2]);
  const int rot_out = meta[3];

  const uint n0 = tg_n * 128u;
  const uint m0 = tg_m * 32u;
  if (n0 >= N || m0 >= M) return;

  threadgroup float smem_f[4096];
  threadgroup half* sA = (threadgroup half*)smem_f;
  threadgroup half* sB = sA + 1280u;

  simdgroup_float8x8 acc[4][4];
  for (uint mi = 0u; mi < 4u; ++mi) {
    for (uint ni = 0u; ni < 4u; ++ni) {
      acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint a_r = tid >> 2u;
  const uint a_c0 = (tid & 3u) * 8u;

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    // 1. Cooperative load of sA[32][40] (handles arbitrary K).
    threadgroup half* sa_row = sA + a_r * 40u + a_c0;
    if (m0 + a_r < M) {
      const size_t row_off = size_t(m0 + a_r) * size_t(K);
      for (uint j = 0u; j < 8u; ++j) {
        const uint c = k0 + a_c0 + j;
        sa_row[j] = (c < K) ? x_rot[row_off + size_t(c)] : half(0.0h);
      }
    } else {
      for (uint j = 0u; j < 8u; ++j) sa_row[j] = half(0.0h);
    }

    // 2. Cooperative load of sB[128][40] (128 threads x 1 row each x 32 cols).
    const uint b_r = tid;
    threadgroup half* sb_row = sB + b_r * 40u;
    if (n0 + b_r < N) {
      auto qr = q + size_t(n0 + b_r) * size_t(K);
      if (k0 + 32u <= K && (K & 3u) == 0u) {
        auto qr_k0 = qr + size_t(k0);
        threadgroup half4* sb4 = (threadgroup half4*)sb_row;
        for (uint c4 = 0u; c4 < 8u; ++c4) {
          sb4[c4] = fitq_load_u8_centered_h4(qr_k0, c4);
        }
      } else {
        for (uint j = 0u; j < 32u; ++j) {
          const uint c = k0 + j;
          sb_row[j] = (c < K) ? (half(qr[c]) - half(128.0h)) : half(0.0h);
        }
      }
    } else {
      threadgroup half4* sb4 = (threadgroup half4*)sb_row;
      for (uint c4 = 0u; c4 < 8u; ++c4) sb4[c4] = half4(0.0h);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kk = 0u; kk < 32u; kk += 8u) {
      simdgroup_half8x8 a_frag[4];
      simdgroup_half8x8 b_frag[4];
      for (uint mi = 0u; mi < 4u; ++mi) {
        simdgroup_load(a_frag[mi], sA + (mi * 8u) * 40u + kk, 40u, ulong2(0, 0), false);
      }
      for (uint ni = 0u; ni < 4u; ++ni) {
        simdgroup_load(b_frag[ni], sB + (sg * 32u + ni * 8u) * 40u + kk, 40u, ulong2(0, 0), true);
      }
      for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint ni = 0u; ni < 4u; ++ni) {
          simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint mi = 0u; mi < 4u; ++mi) {
    for (uint ni = 0u; ni < 4u; ++ni) {
      simdgroup_store(acc[mi][ni], smem_f + (mi * 8u) * 128u + sg * 32u + ni * 8u, 128u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col_local = lane * 4u;
  const uint col_abs = n0 + col_local;
  const float rs0 = (col_abs < N) ? rscale[col_abs] : 0.0f;
  const float rs1 = (col_abs + 1u < N) ? rscale[col_abs + 1u] : 0.0f;
  const float rs2 = (col_abs + 2u < N) ? rscale[col_abs + 2u] : 0.0f;
  const float rs3 = (col_abs + 3u < N) ? rscale[col_abs + 3u] : 0.0f;

  for (uint ml = sg; ml < 32u; ml += 4u) {
    const uint m_abs = m0 + ml;
    if (m_abs >= M) continue;
    const threadgroup float* crow = smem_f + ml * 128u + col_local;
    float v0 = (col_abs < N) ? (crow[0] * rs0) : 0.0f;
    float v1 = (col_abs + 1u < N) ? (crow[1] * rs1) : 0.0f;
    float v2 = (col_abs + 2u < N) ? (crow[2] * rs2) : 0.0f;
    float v3 = (col_abs + 3u < N) ? (crow[3] * rs3) : 0.0f;

    fitq_fwht_simd_v4_dyn(rot_out, v0, v1, v2, v3, lane);
    if constexpr (HAS_OSIGN != 0) {
      if (rot_out > 1 && col_abs < N) {
        fitq_apply_sign4(osign, size_t(col_abs), v0, v1, v2, v3);
      }
    }

    device T* dst = out + size_t(m_abs) * size_t(N) + size_t(col_abs);
    if (col_abs + 3u < N) {
      dst[0] = T(v0);
      dst[1] = T(v1);
      dst[2] = T(v2);
      dst[3] = T(v3);
    } else {
      if (col_abs < N) dst[0] = T(v0);
      if (col_abs + 1u < N) dst[1] = T(v1);
      if (col_abs + 2u < N) dst[2] = T(v2);
    }
  }
)";

}  // namespace

std::unique_ptr<MlxArray> op_trellis_gemm(
    const MlxArray& x,
    const MlxArray& words,
    const MlxArray& rscale,
    const MlxArray& isign,
    bool has_isign,
    const MlxArray& osign,
    bool has_osign,
    std::int32_t n_rows_i32,
    std::int32_t k_cols_i32,
    std::int32_t code_id_i32,
    std::int32_t rot_in_i32,
    std::int32_t rot_out_i32) {
  static const auto k_gemm = mx::fast::metal_kernel(
      "oxil_fitq_trellis_gemm_16k",
      {"x_rot", "x_sum", "words", "rscale", "osign", "meta"},
      {"out"},
      kTrellisGemmSrc,
      kFitqGemmHeader);

  const int n_rows = int(n_rows_i32);
  const int k_cols = int(k_cols_i32);
  const int cid = int(code_id_i32);
  const int rot_in = int(rot_in_i32);
  const int rot_out = int(rot_out_i32);
  const int w = fitq::code_tile_words(cid);
  if (!fitq::is_valid_rot_in(rot_in) || !fitq::is_valid_rot_out(rot_out) ||
      x.inner.ndim() != 2 || !fitq::is_float_dtype(x.inner.dtype()) ||
      n_rows <= 0 || k_cols <= 0 || (n_rows % 16) != 0 || (k_cols % 16) != 0 ||
      x.inner.shape(1) != k_cols || (k_cols % rot_in) != 0 || (n_rows % rot_out) != 0) {
    throw std::invalid_argument("op_trellis_gemm: invalid dimensions or rotation parameters");
  }
  const size_t expected_words = static_cast<size_t>(n_rows / 16) *
                                static_cast<size_t>(k_cols / 16) * static_cast<size_t>(w);
  if (words.inner.dtype() != mx::uint32 || words.inner.size() != expected_words ||
      rscale.inner.ndim() != 1 || rscale.inner.dtype() != mx::float32 ||
      rscale.inner.shape(0) != n_rows) {
    throw std::invalid_argument("op_trellis_gemm: words or rscale mismatch");
  }
  const int m = x.inner.shape(0);
  if (m <= 0) {
    throw std::invalid_argument("op_trellis_gemm: M must be positive");
  }
  const bool use_os = has_osign && (rot_out > 1);
  if (use_os) {
    const size_t min_os = (static_cast<size_t>(n_rows) + 31u) / 32u;
    if (osign.inner.dtype() != mx::uint32 || osign.inner.size() < min_os) {
      throw std::invalid_argument("op_trellis_gemm: osign dtype/size mismatch");
    }
  }

  const mx::Dtype out_dt = x.inner.dtype();
  auto [x_rot, x_sum] = fitq::fitq_rotate_in_arrays(x.inner, isign.inner, has_isign, rot_in);
  mx::array w_c = mx::contiguous(words.inner);
  mx::array rs_c = mx::contiguous(rscale.inner);
  mx::array os_c = use_os
                       ? mx::contiguous(mx::reshape(osign.inner, {static_cast<int>(osign.inner.size())}))
                       : mx::zeros({1}, mx::uint32);
  mx::array meta = mx::array({m, n_rows, k_cols, rot_out}, mx::int32);
  const int n_tiles_n = (n_rows + 127) / 128;
  const int n_tiles_m = (m + 31) / 32;

  auto outs = k_gemm(
      {x_rot, x_sum, w_c, rs_c, os_c, meta},
      {mx::Shape{m, n_rows}},
      {out_dt},
      {n_tiles_n * 128, n_tiles_m, 1},
      {128, 1, 1},
      {{"CODE", cid}, {"T", out_dt}, {"HAS_OSIGN", use_os ? 1 : 0}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_fitq_plain8_gemm(
    const MlxArray& x,
    const MlxArray& q,
    const MlxArray& rscale,
    const MlxArray& isign,
    bool has_isign,
    const MlxArray& osign,
    bool has_osign,
    std::int32_t rot_in_i32,
    std::int32_t rot_out_i32) {
  static const auto k_p8g = mx::fast::metal_kernel(
      "oxil_fitq_plain8_gemm_16k",
      {"x_rot", "q", "rscale", "osign", "meta"},
      {"out"},
      kPlain8GemmSrc,
      kFitqGemmHeader);

  const int rot_in = int(rot_in_i32);
  const int rot_out = int(rot_out_i32);
  if (!fitq::is_valid_rot_in(rot_in) || !fitq::is_valid_rot_out(rot_out) ||
      x.inner.ndim() != 2 || !fitq::is_float_dtype(x.inner.dtype()) ||
      q.inner.ndim() != 2 || q.inner.dtype() != mx::uint8 ||
      rscale.inner.ndim() != 1 || rscale.inner.dtype() != mx::float32) {
    throw std::invalid_argument("op_fitq_plain8_gemm: invalid tensor ranks or dtypes");
  }
  const int m = x.inner.shape(0);
  const int k_cols = x.inner.shape(1);
  const int n_rows = q.inner.shape(0);
  if (m <= 0 || n_rows <= 0 || k_cols <= 0 || q.inner.shape(1) != k_cols ||
      rscale.inner.shape(0) != n_rows || (k_cols % rot_in) != 0 || (n_rows % rot_out) != 0) {
    throw std::invalid_argument("op_fitq_plain8_gemm: invalid or unaligned shapes");
  }
  const bool use_os = has_osign && (rot_out > 1);
  if (use_os) {
    const size_t min_os = (static_cast<size_t>(n_rows) + 31u) / 32u;
    if (osign.inner.dtype() != mx::uint32 || osign.inner.size() < min_os) {
      throw std::invalid_argument("op_fitq_plain8_gemm: osign dtype/size mismatch");
    }
  }

  const mx::Dtype out_dt = x.inner.dtype();
  auto [x_rot, _x_sum] = fitq::fitq_rotate_in_arrays(x.inner, isign.inner, has_isign, rot_in);
  mx::array q_c = mx::contiguous(q.inner);
  mx::array rs_c = mx::contiguous(rscale.inner);
  mx::array os_c = use_os
                       ? mx::contiguous(mx::reshape(osign.inner, {static_cast<int>(osign.inner.size())}))
                       : mx::zeros({1}, mx::uint32);
  mx::array meta = mx::array({m, n_rows, k_cols, rot_out}, mx::int32);
  const int n_tiles_n = (n_rows + 127) / 128;
  const int n_tiles_m = (m + 31) / 32;

  auto outs = k_p8g(
      {x_rot, q_c, rs_c, os_c, meta},
      {mx::Shape{m, n_rows}},
      {out_dt},
      {n_tiles_n * 128, n_tiles_m, 1},
      {128, 1, 1},
      {{"T", out_dt}, {"HAS_OSIGN", use_os ? 1 : 0}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

}  // namespace oxil::bridge
