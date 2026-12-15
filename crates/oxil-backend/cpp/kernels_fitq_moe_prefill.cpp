#include "kernels_fitq.hpp"
#include "kernels_fitq_common.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const std::string kFitqMoePrefillHeader =
    "#include <metal_simdgroup_matrix>\n" + fitq::kFitqCommonHeader;

// Per-expert input rotation (`[P, K] half` + `[P] f32 x_sum`) using `isign[expert_id]`.
// Shared by both decode (`gate_up` per-expert `isign` and `down_proj` `down_rot`) and prefill MoE.
const std::string kMoeRotatePairsSrc = R"(
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint p = threadgroup_position_in_grid.y;
  const uint P = uint(pair_experts_shape[0]);
  if (p >= P) return;

  const uint K = uint(src_shape[1]);
  const uint top_k_div = uint(meta[0]);
  const uint src_row = (top_k_div > 0u) ? (p / top_k_div) : p;
  const uint expert = pair_experts[p];
  const size_t isign_stride = size_t((K + 31u) >> 5u);
  auto sig_exp = isign + size_t(expert) * isign_stride;
  auto x_row = src + size_t(src_row) * size_t(K);
  device half* out_row = x_rot + size_t(p) * size_t(K);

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
          fitq_apply_sign4(sig_exp, size_t(c_base), v0, v1, v2, v3);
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
      for (uint g_idx = sg; g_idx < uint(G); g_idx += 8u) {
        const uint col_base = blk_off + g_idx * 128u + lane * 4u;
        float v0 = float(x_row[col_base]);
        float v1 = float(x_row[col_base + 1u]);
        float v2 = float(x_row[col_base + 2u]);
        float v3 = float(x_row[col_base + 3u]);
        if constexpr (HAS_ISIGN != 0) {
          fitq_apply_sign4(sig_exp, size_t(col_base), v0, v1, v2, v3);
        }
        fitq_fwht_simd_v4<128, false>(v0, v1, v2, v3, lane);
        const uint s_off = g_idx * 129u + lane * 4u;
        smem[s_off] = v0;
        smem[s_off + 1u] = v1;
        smem[s_off + 2u] = v2;
        smem[s_off + 3u] = v3;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint sub_in_sg = lane / uint(G);
      const uint k_idx = lane & (uint(G) - 1u);
      for (uint sub_base = sg * SUBS_PER_SG; sub_base < 128u; sub_base += 8u * SUBS_PER_SG) {
        const uint sub = sub_base + sub_in_sg;
        float v = smem[k_idx * 129u + sub];
        v = fitq_fwht_simd_g(v, uint(G), lane) * INV_SQRT;
        smem[k_idx * 129u + sub] = v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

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
    x_sum[p] = total;
  }
)";

// Builds compact BM=32 tile descriptors `tile_meta[max_tiles * 3] = {expert, m0, m_end}`
// from monotonically sorted `sorted_idx [M_tot]` in 1 TG with zero GPU-to-CPU sync.
const std::string kMoePrefillPlanSrc = R"(
  const uint tid = thread_position_in_threadgroup.x;
  const uint M_tot = uint(meta[0]);
  const uint NE = uint(meta[1]);
  const uint max_tiles = uint(meta[2]);

  for (uint e = tid; e < NE; e += 256u) {
    // Lower bound: first index where sorted_idx[i] >= e
    uint lo = 0u, hi = M_tot;
    while (lo < hi) {
      const uint mid = (lo + hi) >> 1u;
      if (sorted_idx[mid] < e) lo = mid + 1u;
      else hi = mid;
    }
    const uint start = lo;
    // Upper bound: first index where sorted_idx[i] > e
    lo = start; hi = M_tot;
    while (lo < hi) {
      const uint mid = (lo + hi) >> 1u;
      if (sorted_idx[mid] <= e) lo = mid + 1u;
      else hi = mid;
    }
    exp_bounds[2u * e] = start;
    exp_bounds[2u * e + 1u] = lo;
  }
  threadgroup_barrier(mem_flags::mem_device);

  if (tid == 0u) {
    uint t = 0u;
    for (uint e = 0u; e < NE; ++e) {
      const uint s = exp_bounds[2u * e];
      const uint en = exp_bounds[2u * e + 1u];
      for (uint r = s; r < en && t < max_tiles; r += 32u) {
        tile_meta[t * 3u] = e;
        tile_meta[t * 3u + 1u] = r;
        tile_meta[t * 3u + 2u] = min(r + 32u, en);
        ++t;
      }
    }
    while (t < max_tiles) {
      tile_meta[t * 3u] = 0u;
      tile_meta[t * 3u + 1u] = 0u;
      tile_meta[t * 3u + 2u] = 0u;
      ++t;
    }
  }
)";

// Grouped 16.0 KB TG SRAM prefill trellis GEMM (`BM=32, BN=128, BK=32, BKP=40`).
// Supports both homogeneous `oQh v2` (`IS_MIXED == 0`) and heterogeneous per-expert `.fitq`
// (`IS_MIXED == 1`), with `[:1]` one-expert views.
const std::string kMoePrefillGemmSrc = R"(
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint tg_n = threadgroup_position_in_grid.x;
  const uint tg_m = threadgroup_position_in_grid.y;

  const uint m0 = tile_meta[tg_m * 3u + 1u];
  const uint m_end = tile_meta[tg_m * 3u + 2u];
  if (m0 >= m_end) return;

  const uint e = tile_meta[tg_m * 3u];
  const uint N = uint(meta[0]);
  const uint K = uint(meta[1]);
  const int rot_out = meta[2];
  const uint n0 = tg_n * 128u;
  const uint tr0 = tg_n * 8u;
  if (n0 >= N) return;

  const uint n_tile_rows = N >> 4u;
  const uint k_tiles = K >> 4u;
  const int code = (IS_MIXED != 0) ? int(expert_codes[e]) : CODE;
  const uint W = (IS_MIXED != 0) ? uint(fitq_tile_words_dyn(code)) : uint(fitq_tile_words<CODE>());
  const half C0_H = (IS_MIXED != 0) ? half(fitq_c0_dyn(code)) : half(fitq_c0_f32<CODE>());
  const float DELTA_C = (IS_MIXED != 0) ? fitq_delta_c_dyn(code) : fitq_delta_c_f32<CODE>();

  const size_t exp_word_base = (IS_MIXED != 0)
      ? size_t(word_offsets[e])
      : (size_t(e) * size_t(n_tile_rows) * size_t(k_tiles) * size_t(W));
  const device uint32_t* w_exp = words + exp_word_base;
  const device float* rs_exp = rscale + size_t(e) * size_t(N);
  auto os_exp = osign + size_t(e) * size_t((N + 31u) >> 5u);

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
  const uint tr_loc = tid >> 4u;
  const uint tc_loc = (tid >> 3u) & 1u;
  const uint g = (tid >> 1u) & 3u;
  const uint half_g = tid & 1u;
  const uint tr = tr0 + tr_loc;
  const uint b_row_base = tr_loc * 16u + g * 4u + half_g * 2u;
  const uint b_col_base = tc_loc * 16u;

  for (uint k0 = 0u; k0 < K; k0 += 32u) {
    threadgroup half4* sa_dst = (threadgroup half4*)(sA + a_r * 40u + a_c0);
    if (m0 + a_r < m_end) {
      const size_t row_off = size_t(m0 + a_r) * size_t(K);
      const uint c0 = k0 + a_c0;
      sa_dst[0] = (c0 < K) ? ((const device half4*)(x_rot + row_off + size_t(c0)))[0] : half4(0.0h);
      sa_dst[1] = (c0 + 4u < K) ? ((const device half4*)(x_rot + row_off + size_t(c0 + 4u)))[0]
                                : half4(0.0h);
    } else {
      sa_dst[0] = half4(0.0h);
      sa_dst[1] = half4(0.0h);
    }

    const uint tile_col = (k0 >> 4u) + tc_loc;
    if (tr < n_tile_rows && tile_col < k_tiles) {
      const uint tile_off = tile_col & ~31u;
      const uint tc = tile_col & 31u;
      const uint gw = min(32u, k_tiles - tile_off);
      const device uint4* grp_u4 = (const device uint4*)(
          w_exp + (size_t(tr) * size_t(k_tiles) + size_t(tile_off)) * size_t(W));
      FitqGroupWords fw;
      if constexpr (IS_MIXED != 0) {
        fitq_load_group_words_dyn(code, grp_u4, gw, tc, g, fw);
      } else {
        fitq_load_group_words<CODE>(grp_u4, gw, tc, g, fw);
      }
      for (uint dr = 0u; dr < 2u; ++dr) {
        threadgroup half4* sb_dst =
            (threadgroup half4*)(sB + (b_row_base + dr) * 40u + b_col_base);
        const uint step_row = half_g * 2u + dr;
        for (uint cq = 0u; cq < 4u; ++cq) {
          const uint32_t d = (IS_MIXED != 0)
              ? fitq_step_d_dyn(code, fw, step_row * 4u + cq)
              : fitq_step_d<CODE>(fw, step_row * 4u + cq);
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
  const float rs0 = (col_abs < N) ? rs_exp[col_abs] : 0.0f;
  const float rs1 = (col_abs + 1u < N) ? rs_exp[col_abs + 1u] : 0.0f;
  const float rs2 = (col_abs + 2u < N) ? rs_exp[col_abs + 2u] : 0.0f;
  const float rs3 = (col_abs + 3u < N) ? rs_exp[col_abs + 3u] : 0.0f;

  for (uint ml = sg; ml < 32u; ml += 4u) {
    const uint m_abs = m0 + ml;
    if (m_abs >= m_end) continue;
    const float xs = (DELTA_C != 0.0f) ? (DELTA_C * x_sum[m_abs]) : 0.0f;
    const threadgroup float* crow = smem_f + ml * 128u + col_local;
    float v0 = (col_abs < N) ? ((crow[0] + xs) * rs0) : 0.0f;
    float v1 = (col_abs + 1u < N) ? ((crow[1] + xs) * rs1) : 0.0f;
    float v2 = (col_abs + 2u < N) ? ((crow[2] + xs) * rs2) : 0.0f;
    float v3 = (col_abs + 3u < N) ? ((crow[3] + xs) * rs3) : 0.0f;

    fitq_fwht_simd_v4_dyn(rot_out, v0, v1, v2, v3, lane);
    if constexpr (HAS_OSIGN != 0) {
      if (rot_out > 1 && col_abs < N) {
        fitq_apply_sign4(os_exp, size_t(col_abs), v0, v1, v2, v3);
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

namespace fitq {

std::pair<mx::array, mx::array> fitq_rotate_pairs_arrays(
    const mx::array& src_2d,
    const mx::array& pair_experts_u32,
    const mx::array& isign_3d_view,
    bool has_isign,
    int rot_in,
    int top_k_div) {
  static const auto k_rot_p = mx::fast::metal_kernel(
      "oxil_fitq_moe_rotate_pairs",
      {"src", "pair_experts", "isign", "meta"},
      {"x_rot", "x_sum"},
      kMoeRotatePairsSrc,
      kFitqCommonHeader);

  if (!is_valid_rot_in(rot_in) || src_2d.ndim() != 2 || !is_float_dtype(src_2d.dtype())) {
    throw std::invalid_argument("fitq_rotate_pairs_arrays: invalid src or rot_in");
  }
  const int p_count = pair_experts_u32.shape(0);
  const int k = src_2d.shape(1);
  if (p_count <= 0 || k <= 0 || (k % rot_in) != 0) {
    throw std::invalid_argument("fitq_rotate_pairs_arrays: invalid P or K");
  }
  const bool use_isign = has_isign && (rot_in > 1);
  mx::array src_c = mx::contiguous(src_2d);
  mx::array pe_c = mx::contiguous(pair_experts_u32);
  mx::array sig_c = use_isign ? isign_3d_view : mx::zeros({1}, mx::uint32);
  mx::array meta = mx::array({top_k_div}, mx::int32);
  auto outs = k_rot_p(
      {src_c, pe_c, sig_c, meta},
      {mx::Shape{p_count, k}, mx::Shape{p_count}},
      {mx::float16, mx::float32},
      {256, p_count, 1},
      {256, 1, 1},
      {{"T", src_c.dtype()}, {"ROT_IN", rot_in}, {"HAS_ISIGN", use_isign ? 1 : 0}},
      std::nullopt,
      false,
      {});
  return {std::move(outs.at(0)), std::move(outs.at(1))};
}

}  // namespace fitq

std::unique_ptr<MlxArray> op_trellis_moe_prefill(
    const MlxArray& sorted_x,
    const MlxArray& sorted_idx,
    const MlxArray& words,
    const MlxArray& rscale,
    const MlxArray& isign,
    const MlxArray& osign,
    const MlxArray& expert_codes,
    const MlxArray& word_offsets,
    rust::Slice<const std::int32_t> spec) {
  static const auto k_plan = mx::fast::metal_kernel(
      "oxil_fitq_moe_prefill_plan",
      {"sorted_idx", "meta"},
      {"exp_bounds", "tile_meta"},
      kMoePrefillPlanSrc,
      "using namespace metal;\n");
  static const auto k_gemm = mx::fast::metal_kernel(
      "oxil_fitq_moe_prefill_gemm_16k",
      {"x_rot", "x_sum", "tile_meta", "words", "rscale", "osign",
       "expert_codes", "word_offsets", "meta"},
      {"out"},
      kMoePrefillGemmSrc,
      kFitqMoePrefillHeader);

  if (spec.size() < 10) {
    throw std::invalid_argument("op_trellis_moe_prefill expects 10 spec entries");
  }
  const int ne = int(spec[0]);
  const int n_rows = int(spec[1]);
  const int k_cols = int(spec[2]);
  const int code_id = int(spec[3]);
  const int rot_in = int(spec[4]);
  const int rot_out = int(spec[5]);
  const bool has_isign = spec[6] != 0;
  const bool shared_isign = spec[7] != 0;
  const bool has_osign = spec[8] != 0;
  const bool is_mixed = spec[9] != 0;

  if (!is_mixed) {
    (void)fitq::code_tile_words(code_id);
  }
  if (ne <= 0 || n_rows <= 0 || k_cols <= 0 || (n_rows % 16) != 0 || (k_cols % 16) != 0 ||
      !fitq::is_valid_rot_in(rot_in) || !fitq::is_valid_rot_out(rot_out) ||
      (k_cols % rot_in) != 0 || (n_rows % rot_out) != 0) {
    throw std::invalid_argument("op_trellis_moe_prefill: invalid dimensions or rotation");
  }
  if (sorted_x.inner.ndim() != 2 || !fitq::is_float_dtype(sorted_x.inner.dtype()) ||
      sorted_x.inner.shape(1) != k_cols || sorted_idx.inner.ndim() != 1 ||
      sorted_idx.inner.shape(0) != sorted_x.inner.shape(0)) {
    throw std::invalid_argument("op_trellis_moe_prefill: invalid sorted_x/sorted_idx");
  }
  const int m_tot = sorted_x.inner.shape(0);
  const mx::Dtype out_dt = sorted_x.inner.dtype();
  if (m_tot == 0) {
    return std::make_unique<MlxArray>(mx::zeros({0, n_rows}, out_dt));
  }
  if (rscale.inner.ndim() != 2 || rscale.inner.dtype() != mx::float32 ||
      rscale.inner.shape(0) != ne || rscale.inner.shape(1) != n_rows) {
    throw std::invalid_argument("op_trellis_moe_prefill: rscale must be float32 [E, N]");
  }
  const size_t os_words_per_exp = (static_cast<size_t>(n_rows) + 31u) / 32u;
  const bool use_os = has_osign && (rot_out > 1);
  if (use_os && (osign.inner.dtype() != mx::uint32 ||
                 osign.inner.size() != static_cast<size_t>(ne) * os_words_per_exp)) {
    throw std::invalid_argument("op_trellis_moe_prefill: osign size mismatch");
  }
  const size_t is_words_per_exp = (static_cast<size_t>(k_cols) + 31u) / 32u;
  const bool use_is = has_isign && (rot_in > 1);
  if (use_is) {
    const size_t expected_is = shared_isign ? is_words_per_exp
                                            : static_cast<size_t>(ne) * is_words_per_exp;
    if (isign.inner.dtype() != mx::uint32 || isign.inner.size() != expected_is) {
      throw std::invalid_argument("op_trellis_moe_prefill: isign size mismatch");
    }
  }
  if (is_mixed) {
    if (words.inner.dtype() != mx::uint32) {
      throw std::invalid_argument("op_trellis_moe_prefill: words must be uint32");
    }
    fitq::validate_mixed_experts(
        expert_codes.inner,
        word_offsets.inner,
        ne,
        static_cast<size_t>(n_rows / 16),
        static_cast<size_t>(k_cols / 16),
        words.inner.size(),
        "op_trellis_moe_prefill");
  } else {
    const size_t expected_w = static_cast<size_t>(ne) * static_cast<size_t>(n_rows / 16) *
                              static_cast<size_t>(k_cols / 16) *
                              static_cast<size_t>(fitq::code_tile_words(code_id));
    if (words.inner.dtype() != mx::uint32 || words.inner.size() != expected_w) {
      throw std::invalid_argument("op_trellis_moe_prefill: words size mismatch");
    }
  }

  mx::array idx_u32 = mx::contiguous(mx::astype(sorted_idx.inner, mx::uint32));
  const int max_tiles = (m_tot + 31) / 32 + ne;
  mx::array plan_meta = mx::array({m_tot, ne, max_tiles}, mx::int32);
  auto plan = k_plan(
      {idx_u32, plan_meta},
      {mx::Shape{2 * ne}, mx::Shape{max_tiles * 3}},
      {mx::uint32, mx::uint32},
      {256, 1, 1},
      {256, 1, 1},
      {},
      std::nullopt,
      false,
      {});

  auto [x_rot, x_sum] =
      shared_isign
          ? fitq::fitq_rotate_in_arrays(sorted_x.inner, isign.inner, use_is, rot_in)
          : fitq::fitq_rotate_pairs_arrays(
                sorted_x.inner,
                idx_u32,
                use_is ? fitq::one_expert_view_nd(isign.inner, "moe_prefill_isign")
                       : mx::zeros({1}, mx::uint32),
                use_is,
                rot_in,
                0);

  mx::array w_view = fitq::one_expert_view_nd(words.inner, "moe_prefill_words");
  mx::array rs_view = fitq::one_expert_view_nd(rscale.inner, "moe_prefill_rscale");
  mx::array os_view = use_os ? fitq::one_expert_view_nd(osign.inner, "moe_prefill_osign")
                             : mx::zeros({1}, mx::uint32);
  mx::array ec_c = is_mixed ? mx::contiguous(expert_codes.inner) : mx::zeros({1}, mx::uint8);
  mx::array wo_c = is_mixed ? mx::contiguous(word_offsets.inner) : mx::zeros({1}, mx::int64);
  mx::array gemm_meta = mx::array({n_rows, k_cols, rot_out}, mx::int32);
  const int n_tiles_n = (n_rows + 127) / 128;

  auto outs = k_gemm(
      {x_rot, x_sum, plan.at(1), w_view, rs_view, os_view, ec_c, wo_c, gemm_meta},
      {mx::Shape{m_tot, n_rows}},
      {out_dt},
      {n_tiles_n * 128, max_tiles, 1},
      {128, 1, 1},
      {{"CODE", is_mixed ? 0 : code_id},
       {"IS_MIXED", is_mixed ? 1 : 0},
       {"T", out_dt},
       {"HAS_OSIGN", use_os ? 1 : 0}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

}  // namespace oxil::bridge
