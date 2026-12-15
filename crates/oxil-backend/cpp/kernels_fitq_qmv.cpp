#include "kernels_fitq.hpp"
#include "kernels_fitq_common.hpp"

#include <stdexcept>
#include <string>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// Kernel 1 (Stage 1): Single-pass Weight-Outer FITQ trellis QMV (`1 <= SEQ_L <= 8`).
// 4 SGs/TG = 128 threads = 1 tile-row (16 output rows); each SG owns 1 quad-group (4 rows).
// Zero TG SRAM, zero barriers, dynamic (N, K, S), deterministic S(N, K) independent of SEQ_L
// -> mathematically 0-ULP bit-exact `L=8 == L=1` parity!
// Batches `SEQ_L` into parallel `grid.z` slices (`L_TILE <= 4` for `t2..t3`, `L_TILE <= 2` for
// split codes `t3p5..t6`) so `acc[4][L_TILE]` stays register-resident with zero stack spill.
const std::string kTrellisQmvStage1Src = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tr = threadgroup_position_in_grid.y;
  const uint z_id = threadgroup_position_in_grid.z;
  const uint N = uint(meta[0]);
  const uint K = uint(meta[1]);
  const uint S = uint(meta[2]);
  const uint total_l = uint(meta[3]);
  const uint split_id = z_id % S;
  const uint l_base = (z_id / S) * uint(L_TILE);
  const uint n_tile_rows = N >> 4u;
  if (tr >= n_tile_rows || split_id >= S || l_base >= total_l) return;

  constexpr uint W = uint(fitq_tile_words<CODE>());
  constexpr float CENTRE = fitq_centre_f32<CODE>();
  const uint k_tiles = K >> 4u;
  const uint n_col_groups = (k_tiles + 31u) >> 5u;
  const uint grp_start = (split_id * n_col_groups) / S;
  const uint grp_end = ((split_id + 1u) * n_col_groups) / S;

  const device half4* x_h4 = (const device half4*)x_rot;
  const size_t x_stride_v4 = size_t(K >> 2u);
  const size_t tr_word_base = size_t(tr) * size_t(k_tiles) * size_t(W);

  float acc[4][L_TILE];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    #pragma unroll
    for (uint l = 0u; l < uint(L_TILE); ++l) {
      acc[r][l] = 0.0f;
    }
  }

  for (uint cg = grp_start; cg < grp_end; ++cg) {
    const uint tile_off = cg << 5u;
    const uint gw = min(32u, k_tiles - tile_off);
    if (lane < gw) {
      const device uint4* grp_u4 =
          (const device uint4*)(words + tr_word_base + size_t(tile_off) * size_t(W));
      FitqGroupWords fw;
      fitq_load_group_words<CODE>(grp_u4, gw, lane, sg, fw);
      const size_t x_tile_v4 = size_t(tile_off + lane) * 4u;
      #pragma unroll
      for (uint cq = 0u; cq < 4u; ++cq) {
        const size_t col_v4 = x_tile_v4 + size_t(cq);
        const float4 w0 = float4(as_type<uchar4>(fitq_step_d<CODE>(fw, cq))) - float4(CENTRE);
        const float4 w1 = float4(as_type<uchar4>(fitq_step_d<CODE>(fw, 4u + cq))) - float4(CENTRE);
        const float4 w2 = float4(as_type<uchar4>(fitq_step_d<CODE>(fw, 8u + cq))) - float4(CENTRE);
        const float4 w3 = float4(as_type<uchar4>(fitq_step_d<CODE>(fw, 12u + cq))) - float4(CENTRE);
        #pragma unroll
        for (uint l = 0u; l < uint(L_TILE); ++l) {
          const uint tok = l_base + l;
          if (tok < total_l) {
            const float4 xv = float4(x_h4[size_t(tok) * x_stride_v4 + col_v4]);
            acc[0][l] += dot(w0, xv);
            acc[1][l] += dot(w1, xv);
            acc[2][l] += dot(w2, xv);
            acc[3][l] += dot(w3, xv);
          }
        }
      }
    }
  }

  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint row = (tr << 4u) + (sg << 2u) + r;
    const float sc = (DIRECT_OUT != 0) ? rscale[row] : 1.0f;
    #pragma unroll
    for (uint l = 0u; l < uint(L_TILE); ++l) {
      const uint tok = l_base + l;
      if (tok < total_l) {
        const float sum_v = simd_sum(acc[r][l]);
        if (lane == 0u) {
          if constexpr (DIRECT_OUT != 0) {
            out[size_t(tok) * size_t(N) + size_t(row)] = T(sum_v * sc);
          } else {
            out[(size_t(tok) * size_t(S) + size_t(split_id)) * size_t(N) + size_t(row)] = T(sum_v);
          }
        }
      }
    }
  }
)";

// Kernel 1 (Stage 2): Deterministic fixed-order split-K reduction + rscale + register-only FWHT + osign.
// 1 SG (32 lanes) handles 128 output rows (4 rows/lane) with 0 B TG SRAM and 0 barriers.
const std::string kEpilogueFwhtSrc = R"(
  const uint lane = thread_index_in_simdgroup;
  const uint blk = threadgroup_position_in_grid.y;
  const uint l = threadgroup_position_in_grid.z;
  const uint N = uint(meta[0]);
  const uint S = uint(meta[1]);
  const int rot_out = meta[2];

  const uint col_base = blk * 128u + lane * 4u;
  const size_t tok_off = size_t(l) * size_t(S) * size_t(N);

  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  if (col_base + 3u < N) {
    for (uint s = 0u; s < S; ++s) {
      const device float* p = partial + tok_off + size_t(s) * size_t(N) + size_t(col_base);
      v0 += p[0]; v1 += p[1]; v2 += p[2]; v3 += p[3];
    }
    v0 *= rscale[col_base];
    v1 *= rscale[col_base + 1u];
    v2 *= rscale[col_base + 2u];
    v3 *= rscale[col_base + 3u];
  } else {
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = col_base + j;
      if (col < N) {
        float acc = 0.0f;
        for (uint s = 0u; s < S; ++s) {
          acc += partial[tok_off + size_t(s) * size_t(N) + size_t(col)];
        }
        acc *= rscale[col];
        if (j == 0u) v0 = acc;
        else if (j == 1u) v1 = acc;
        else if (j == 2u) v2 = acc;
        else v3 = acc;
      }
    }
  }

  fitq_fwht_simd_v4_dyn(rot_out, v0, v1, v2, v3, lane);
  if constexpr (HAS_OSIGN != 0) {
    if (rot_out > 1 && col_base < N) {
      fitq_apply_sign4(osign, size_t(col_base), v0, v1, v2, v3);
    }
  }

  device T* dst = out + size_t(l) * size_t(N);
  if (col_base + 3u < N) {
    dst[col_base] = T(v0);
    dst[col_base + 1u] = T(v1);
    dst[col_base + 2u] = T(v2);
    dst[col_base + 3u] = T(v3);
  } else {
    if (col_base < N) dst[col_base] = T(v0);
    if (col_base + 1u < N) dst[col_base + 1u] = T(v1);
    if (col_base + 2u < N) dst[col_base + 2u] = T(v2);
  }
)";

// Single-pass Weight-Outer FITQ `plain8` QMV (`1 <= SEQ_L <= 8`), 4 SGs/TG = 4 output rows/TG.
const std::string kPlain8QmvSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint row = threadgroup_position_in_grid.y * 4u + sg;
  const uint N = uint(meta[0]);
  const uint K = uint(meta[1]);
  if (row >= N) return;

  auto q_row = q + size_t(row) * size_t(K);
  float acc[SEQ_L];
  for (uint l = 0u; l < uint(SEQ_L); ++l) acc[l] = 0.0f;

  if ((K & 3u) == 0u) {
    const size_t x_stride_v4 = size_t(K) >> 2u;
    const uint n_v4 = K >> 2u;
    for (uint c4 = lane; c4 < n_v4; c4 += 32u) {
      const float4 wf = fitq_load_u8_centered_f4(q_row, c4);
      if constexpr (SEQ_L > 0) acc[0] += dot(wf, fitq_load_half4_f4(x_rot, c4));
      if constexpr (SEQ_L > 1) acc[1] += dot(wf, fitq_load_half4_f4(x_rot, x_stride_v4 + c4));
      if constexpr (SEQ_L > 2) acc[2] += dot(wf, fitq_load_half4_f4(x_rot, 2u * x_stride_v4 + c4));
      if constexpr (SEQ_L > 3) acc[3] += dot(wf, fitq_load_half4_f4(x_rot, 3u * x_stride_v4 + c4));
      if constexpr (SEQ_L > 4) acc[4] += dot(wf, fitq_load_half4_f4(x_rot, 4u * x_stride_v4 + c4));
      if constexpr (SEQ_L > 5) acc[5] += dot(wf, fitq_load_half4_f4(x_rot, 5u * x_stride_v4 + c4));
      if constexpr (SEQ_L > 6) acc[6] += dot(wf, fitq_load_half4_f4(x_rot, 6u * x_stride_v4 + c4));
      if constexpr (SEQ_L > 7) acc[7] += dot(wf, fitq_load_half4_f4(x_rot, 7u * x_stride_v4 + c4));
    }
  } else {
    for (uint c = lane; c < K; c += 32u) {
      const float wf = float(q_row[c]) - 128.0f;
      for (uint l = 0u; l < uint(SEQ_L); ++l) {
        acc[l] += wf * float(x_rot[size_t(l) * size_t(K) + size_t(c)]);
      }
    }
  }

  const float sc = (DIRECT_OUT != 0) ? rscale[row] : 1.0f;
  for (uint l = 0u; l < uint(SEQ_L); ++l) {
    const float sum_v = simd_sum(acc[l]);
    if (lane == 0u) {
      if constexpr (DIRECT_OUT != 0) {
        out[size_t(l) * size_t(N) + size_t(row)] = T(sum_v * sc);
      } else {
        out[size_t(l) * size_t(N) + size_t(row)] = T(sum_v);
      }
    }
  }
)";

void validate_trellis_linear_args(
    const mx::array& x,
    const mx::array& words,
    const mx::array& rscale,
    const mx::array& osign,
    bool has_osign,
    int n_rows,
    int k_cols,
    int code_id,
    int rot_in,
    int rot_out,
    const char* fn_name) {
  const int w = fitq::code_tile_words(code_id);
  if (!fitq::is_valid_rot_in(rot_in) || !fitq::is_valid_rot_out(rot_out)) {
    throw std::invalid_argument(std::string(fn_name) + ": invalid rot_in or rot_out");
  }
  if (x.ndim() != 2 || !fitq::is_float_dtype(x.dtype())) {
    throw std::invalid_argument(std::string(fn_name) + ": x must be 2D [M, K] float/f16/bf16");
  }
  if (n_rows <= 0 || k_cols <= 0 || (n_rows % 16) != 0 || (k_cols % 16) != 0 ||
      x.shape(1) != k_cols || (k_cols % rot_in) != 0 || (n_rows % rot_out) != 0) {
    throw std::invalid_argument(std::string(fn_name) + ": invalid or unaligned (N, K, rot_in, rot_out)");
  }
  const size_t expected_words = static_cast<size_t>(n_rows / 16) *
                                static_cast<size_t>(k_cols / 16) * static_cast<size_t>(w);
  if (words.dtype() != mx::uint32 || words.size() != expected_words) {
    throw std::invalid_argument(std::string(fn_name) + ": words dtype/size mismatch");
  }
  if (rscale.ndim() != 1 || rscale.dtype() != mx::float32 || rscale.shape(0) != n_rows) {
    throw std::invalid_argument(std::string(fn_name) + ": rscale must be float32 [N]");
  }
  if (has_osign && rot_out > 1) {
    const size_t min_os = (static_cast<size_t>(n_rows) + 31u) / 32u;
    if (osign.dtype() != mx::uint32 || osign.size() < min_os) {
      throw std::invalid_argument(std::string(fn_name) + ": osign dtype/size mismatch");
    }
  }
}

}  // namespace

namespace fitq {

mx::array fitq_epilogue_fwht_array(
    const mx::array& partial_f32,
    const mx::array& rscale,
    const mx::array& osign,
    bool has_osign,
    int n_rows,
    int split_k,
    int rot_out,
    mx::Dtype out_dtype) {
  static const auto k_epi = mx::fast::metal_kernel(
      "oxil_fitq_epilogue_fwht",
      {"partial", "rscale", "osign", "meta"},
      {"out"},
      kEpilogueFwhtSrc,
      kFitqCommonHeader);

  const int seq_len = partial_f32.shape(0);
  const bool use_os = has_osign && (rot_out > 1);
  mx::array os_c = use_os ? mx::contiguous(mx::reshape(osign, {static_cast<int>(osign.size())}))
                          : mx::zeros({1}, mx::uint32);
  mx::array rs_c = mx::contiguous(rscale);
  mx::array meta = mx::array({n_rows, split_k, rot_out}, mx::int32);
  const int n_blks = (n_rows + 127) / 128;
  auto outs = k_epi(
      {partial_f32, rs_c, os_c, meta},
      {mx::Shape{seq_len, n_rows}},
      {out_dtype},
      {32, n_blks, seq_len},
      {32, 1, 1},
      {{"T", out_dtype}, {"HAS_OSIGN", use_os ? 1 : 0}},
      std::nullopt,
      false,
      {});
  return std::move(outs.at(0));
}

}  // namespace fitq

std::unique_ptr<MlxArray> op_trellis_qmv(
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
  static const auto k_qmv = mx::fast::metal_kernel(
      "oxil_fitq_trellis_qmv",
      {"x_rot", "words", "rscale", "meta"},
      {"out"},
      kTrellisQmvStage1Src,
      fitq::kFitqCommonHeader);

  const int n_rows = int(n_rows_i32);
  const int k_cols = int(k_cols_i32);
  const int cid = int(code_id_i32);
  const int rot_in = int(rot_in_i32);
  const int rot_out = int(rot_out_i32);
  validate_trellis_linear_args(
      x.inner, words.inner, rscale.inner, osign.inner, has_osign,
      n_rows, k_cols, cid, rot_in, rot_out, "op_trellis_qmv");

  const int seq_len = x.inner.shape(0);
  if (seq_len < 1 || seq_len > 8) {
    throw std::invalid_argument("op_trellis_qmv expects 1 <= M <= 8");
  }
  const mx::Dtype out_dt = x.inner.dtype();
  auto [x_rot, _x_sum] = fitq::fitq_rotate_in_arrays(x.inner, isign.inner, has_isign, rot_in);

  const int split_k = fitq::trellis_qmv_split_k(n_rows, k_cols);
  const bool direct_out = (split_k == 1 && rot_out == 1);
  mx::array w_c = mx::contiguous(words.inner);
  mx::array rs_c = mx::contiguous(rscale.inner);
  mx::array meta = mx::array({n_rows, k_cols, split_k, seq_len}, mx::int32);
  const int n_tile_rows = n_rows / 16;
  // Cap per-thread token tile (`L_TILE <= 2` for split codes `t3p5..t6` with `seq_len > 2`,
  // `<= 4` for `t2..t3`) so all 7 codes stay 100% register-resident with zero stack spill.
  const int max_l_tile = (cid >= 3) ? 2 : 4;
  const int l_tile = std::min(seq_len, max_l_tile);
  const int l_blocks = (seq_len + l_tile - 1) / l_tile;

  if (direct_out) {
    auto outs = k_qmv(
        {x_rot, w_c, rs_c, meta},
        {mx::Shape{seq_len, n_rows}},
        {out_dt},
        {32, n_tile_rows * 4, l_blocks},
        {32, 4, 1},
        {{"CODE", cid}, {"L_TILE", l_tile}, {"DIRECT_OUT", 1}, {"T", out_dt}},
        std::nullopt,
        false,
        {});
    return std::make_unique<MlxArray>(std::move(outs.at(0)));
  }

  auto stage1 = k_qmv(
      {x_rot, w_c, rs_c, meta},
      {mx::Shape{seq_len, split_k, n_rows}},
      {mx::float32},
      {32, n_tile_rows * 4, split_k * l_blocks},
      {32, 4, 1},
      {{"CODE", cid}, {"L_TILE", l_tile}, {"DIRECT_OUT", 0}, {"T", mx::float32}},
      std::nullopt,
      false,
      {});
  mx::array final_out = fitq::fitq_epilogue_fwht_array(
      stage1.at(0), rs_c, osign.inner, has_osign, n_rows, split_k, rot_out, out_dt);
  return std::make_unique<MlxArray>(std::move(final_out));
}

std::unique_ptr<MlxArray> op_fitq_plain8_qmv(
    const MlxArray& x,
    const MlxArray& q,
    const MlxArray& rscale,
    const MlxArray& isign,
    bool has_isign,
    const MlxArray& osign,
    bool has_osign,
    std::int32_t rot_in_i32,
    std::int32_t rot_out_i32) {
  static const auto k_p8 = mx::fast::metal_kernel(
      "oxil_fitq_plain8_qmv",
      {"x_rot", "q", "rscale", "meta"},
      {"out"},
      kPlain8QmvSrc,
      fitq::kFitqCommonHeader);

  const int rot_in = int(rot_in_i32);
  const int rot_out = int(rot_out_i32);
  if (!fitq::is_valid_rot_in(rot_in) || !fitq::is_valid_rot_out(rot_out)) {
    throw std::invalid_argument("op_fitq_plain8_qmv: invalid rot_in or rot_out");
  }
  if (x.inner.ndim() != 2 || !fitq::is_float_dtype(x.inner.dtype()) ||
      q.inner.ndim() != 2 || q.inner.dtype() != mx::uint8 ||
      rscale.inner.ndim() != 1 || rscale.inner.dtype() != mx::float32) {
    throw std::invalid_argument("op_fitq_plain8_qmv: invalid tensor ranks or dtypes");
  }
  const int seq_len = x.inner.shape(0);
  const int k_cols = x.inner.shape(1);
  const int n_rows = q.inner.shape(0);
  if (seq_len < 1 || seq_len > 8 || q.inner.shape(1) != k_cols || rscale.inner.shape(0) != n_rows ||
      n_rows <= 0 || k_cols <= 0 || (k_cols % rot_in) != 0 || (n_rows % rot_out) != 0) {
    throw std::invalid_argument("op_fitq_plain8_qmv: invalid or unaligned shapes");
  }
  const mx::Dtype out_dt = x.inner.dtype();
  auto [x_rot, _x_sum] = fitq::fitq_rotate_in_arrays(x.inner, isign.inner, has_isign, rot_in);
  mx::array q_c = mx::contiguous(q.inner);
  mx::array rs_c = mx::contiguous(rscale.inner);
  mx::array meta = mx::array({n_rows, k_cols}, mx::int32);
  const int n_tgs = (n_rows + 3) / 4;

  if (rot_out == 1) {
    auto outs = k_p8(
        {x_rot, q_c, rs_c, meta},
        {mx::Shape{seq_len, n_rows}},
        {out_dt},
        {32, n_tgs * 4, 1},
        {32, 4, 1},
        {{"SEQ_L", seq_len}, {"DIRECT_OUT", 1}, {"T", out_dt}},
        std::nullopt,
        false,
        {});
    return std::make_unique<MlxArray>(std::move(outs.at(0)));
  }

  auto stage1 = k_p8(
      {x_rot, q_c, rs_c, meta},
      {mx::Shape{seq_len, 1, n_rows}},
      {mx::float32},
      {32, n_tgs * 4, 1},
      {32, 4, 1},
      {{"SEQ_L", seq_len}, {"DIRECT_OUT", 0}, {"T", mx::float32}},
      std::nullopt,
      false,
      {});
  mx::array final_out = fitq::fitq_epilogue_fwht_array(
      stage1.at(0), rs_c, osign.inner, has_osign, n_rows, 1, rot_out, out_dt);
  return std::make_unique<MlxArray>(std::move(final_out));
}

}  // namespace oxil::bridge
