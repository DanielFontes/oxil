#include "kernels_pillar_c.hpp"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

constexpr int kInt8GroupSize = 32;

std::pair<mx::array, mx::array> quantize_row_int8_impl(const mx::array& x) {
  mx::array xf = mx::astype(x, mx::float32);
  mx::Shape orig = xf.shape();
  int d = orig.back();
  int gs = (d % kInt8GroupSize == 0) ? kInt8GroupSize : d;
  mx::Shape grouped = orig;
  grouped.back() = d / gs;
  grouped.push_back(gs);
  mx::array xg = mx::reshape(xf, grouped);

  mx::array max_abs = mx::max(mx::abs(xg), -1, true);
  mx::array scale_f32 = mx::maximum(mx::divide(max_abs, mx::array(127.0f)), mx::array(1e-12f));
  // Use bfloat16 scales (full FP32 exponent range 1e-38..3e38) so small M_active/S_end rows
  // never suffer fp16 subnormal underflow!
  mx::array scale_bf16 = mx::astype(scale_f32, mx::bfloat16);
  mx::array scale_eff = mx::maximum(mx::astype(scale_bf16, mx::float32), mx::array(1e-12f));
  mx::array qg = mx::astype(
      mx::round(mx::clip(mx::divide(xg, scale_eff), mx::array(-127.0f), mx::array(127.0f))),
      mx::int8);
  mx::array q = mx::reshape(qg, orig);
  mx::Shape sc_shape = orig;
  sc_shape.back() = d / gs;
  mx::array scales = mx::reshape(scale_bf16, sc_shape);
  return {std::move(q), std::move(scales)};
}

mx::array dequantize_row_int8_impl(const mx::array& q, const mx::array& scales) {
  mx::Shape orig = q.shape();
  int d = orig.back();
  int n_groups = scales.shape().back();
  int gs = d / n_groups;
  mx::Shape grouped = orig;
  grouped.back() = n_groups;
  grouped.push_back(gs);
  mx::array qg = mx::reshape(mx::astype(q, mx::float32), grouped);
  mx::array sg = mx::expand_dims(mx::astype(scales, mx::float32), -1);
  return mx::reshape(mx::multiply(qg, sg), orig);
}

}  // namespace

std::unique_ptr<MlxArrayPair> op_quantize_per_row_int8(const MlxArray& x) {
  auto [q, s] = quantize_row_int8_impl(x.inner);
  auto pair = std::make_unique<MlxArrayPair>();
  pair->first = std::make_unique<MlxArray>(std::move(q));
  pair->second = std::make_unique<MlxArray>(std::move(s));
  return pair;
}

std::unique_ptr<MlxArray> op_dequantize_per_row_int8(const MlxArray& q, const MlxArray& scales) {
  return std::make_unique<MlxArray>(dequantize_row_int8_impl(q.inner, scales.inner));
}

std::unique_ptr<MlxArray> op_gdn_slice_heads_bf16(
    const MlxArray& tensor_4d,
    rust::Slice<const std::int32_t> active_v_heads) {
  if (active_v_heads.empty()) {
    int dv = tensor_4d.inner.shape(2);
    int dk = tensor_4d.inner.shape(3);
    return std::make_unique<MlxArray>(mx::zeros(mx::Shape{1, 0, dv, dk}, mx::bfloat16));
  }
  std::vector<std::int32_t> heads(active_v_heads.begin(), active_v_heads.end());
  mx::array idx(heads.data(), mx::Shape{static_cast<int>(heads.size())}, mx::int32);
  mx::array gathered = mx::take(tensor_4d.inner, idx, 1);
  return std::make_unique<MlxArray>(mx::astype(gathered, mx::bfloat16));
}

std::unique_ptr<MlxArray> op_gdn_compose_affine_dedup(
    const MlxArray& s_in,
    const MlxArray& s_end_bf16,
    const MlxArray& m_active_bf16,
    const MlxArray& u_active_bf16,
    rust::Slice<const std::int32_t> active_v_heads) {
  mx::array base = mx::astype(s_end_bf16.inner, mx::float32);
  if (active_v_heads.empty()) {
    return std::make_unique<MlxArray>(std::move(base));
  }

  int dv = base.shape(2);
  int dk = base.shape(3);
  std::vector<std::int32_t> heads(active_v_heads.begin(), active_v_heads.end());
  mx::array idx(heads.data(), mx::Shape{static_cast<int>(heads.size())}, mx::int32);

  mx::array s_act = mx::astype(mx::take(s_in.inner, idx, 1), mx::float32);
  mx::array m_f32 = mx::astype(m_active_bf16.inner, mx::float32);
  mx::array u_f32 = mx::astype(u_active_bf16.inner, mx::float32);
  mx::array composed = mx::add(mx::matmul(s_act, m_f32), u_f32);

  mx::array idx_4d = mx::reshape(idx, mx::Shape{1, static_cast<int>(heads.size()), 1, 1});
  mx::array idx_bcast = mx::broadcast_to(
      idx_4d, mx::Shape{1, static_cast<int>(heads.size()), dv, dk});
  mx::array result = mx::put_along_axis(base, idx_bcast, composed, 1);
  return std::make_unique<MlxArray>(std::move(result));
}

namespace {

// Active-head-only fused Metal GDN zero-V transition kernel (B=1, Dk=128, any L >= 1):
// Updates M[a] <- M_init[a] @ prod_t (g_t * (I - beta_t * k_t k_t^T)) in FP32 registers!
// Eliminates q_zero/v_zero/eye allocations, dead heads (~73%), prune_heads, and matmul!
const std::string kGdnZeroVStepSrc = R"(
  const uint a = threadgroup_position_in_grid.z;
  const uint tile = threadgroup_position_in_grid.y;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32u + lane;
  const uint l_seq = uint(params[0]);
  const uint hk = uint(params[1]);
  const uint hv = uint(params[2]);
  const uint repeat = hv / hk;
  const uint vh = uint(active_heads[a]);
  const uint kh = vh / repeat;
  const uint row0 = tile * 16u + sg * 4u;

  float m00, m01, m02, m03;
  float m10, m11, m12, m13;
  float m20, m21, m22, m23;
  float m30, m31, m32, m33;
  const uint c0 = lane;
  const uint c1 = lane + 32u;
  const uint c2 = lane + 64u;
  const uint c3 = lane + 96u;

  if (HAS_PREV == 1) {
    const size_t p_base = (size_t(uint(prev_pos[a])) * 128u + size_t(row0)) * 128u;
    m00 = m_prev[p_base + c0]; m01 = m_prev[p_base + c1];
    m02 = m_prev[p_base + c2]; m03 = m_prev[p_base + c3];
    m10 = m_prev[p_base + 128u + c0]; m11 = m_prev[p_base + 128u + c1];
    m12 = m_prev[p_base + 128u + c2]; m13 = m_prev[p_base + 128u + c3];
    m20 = m_prev[p_base + 256u + c0]; m21 = m_prev[p_base + 256u + c1];
    m22 = m_prev[p_base + 256u + c2]; m23 = m_prev[p_base + 256u + c3];
    m30 = m_prev[p_base + 384u + c0]; m31 = m_prev[p_base + 384u + c1];
    m32 = m_prev[p_base + 384u + c2]; m33 = m_prev[p_base + 384u + c3];
  } else {
    m00 = (row0 == c0) ? 1.0f : 0.0f; m01 = (row0 == c1) ? 1.0f : 0.0f;
    m02 = (row0 == c2) ? 1.0f : 0.0f; m03 = (row0 == c3) ? 1.0f : 0.0f;
    m10 = (row0 + 1u == c0) ? 1.0f : 0.0f; m11 = (row0 + 1u == c1) ? 1.0f : 0.0f;
    m12 = (row0 + 1u == c2) ? 1.0f : 0.0f; m13 = (row0 + 1u == c3) ? 1.0f : 0.0f;
    m20 = (row0 + 2u == c0) ? 1.0f : 0.0f; m21 = (row0 + 2u == c1) ? 1.0f : 0.0f;
    m22 = (row0 + 2u == c2) ? 1.0f : 0.0f; m23 = (row0 + 2u == c3) ? 1.0f : 0.0f;
    m30 = (row0 + 3u == c0) ? 1.0f : 0.0f; m31 = (row0 + 3u == c1) ? 1.0f : 0.0f;
    m32 = (row0 + 3u == c2) ? 1.0f : 0.0f; m33 = (row0 + 3u == c3) ? 1.0f : 0.0f;
  }

  threadgroup float k_s[16 * 128];
  threadgroup float g_s[16];
  threadgroup float gb_s[16];

  for (uint t0 = 0u; t0 < l_seq; t0 += 16u) {
    const uint t_cnt = metal::min(16u, l_seq - t0);
    for (uint u = 0u; u < t_cnt; ++u) {
      k_s[u * 128u + tid] = float(k[(size_t(t0 + u) * size_t(hk) + size_t(kh)) * 128u + size_t(tid)]);
    }
    if (tid < t_cnt) {
      const size_t gi = size_t(t0 + tid) * size_t(hv) + size_t(vh);
      const float gt = g[gi];
      g_s[tid] = gt;
      gb_s[tid] = -gt * float(beta[gi]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint u = 0u; u < t_cnt; ++u) {
      const float kv0 = k_s[u * 128u + c0];
      const float kv1 = k_s[u * 128u + c1];
      const float kv2 = k_s[u * 128u + c2];
      const float kv3 = k_s[u * 128u + c3];
      const float gt = g_s[u];
      const float gbt = gb_s[u];

      float sc0 = gbt * simd_sum(m00 * kv0 + m01 * kv1 + m02 * kv2 + m03 * kv3);
      m00 = metal::fma(sc0, kv0, gt * m00); m01 = metal::fma(sc0, kv1, gt * m01);
      m02 = metal::fma(sc0, kv2, gt * m02); m03 = metal::fma(sc0, kv3, gt * m03);

      float sc1 = gbt * simd_sum(m10 * kv0 + m11 * kv1 + m12 * kv2 + m13 * kv3);
      m10 = metal::fma(sc1, kv0, gt * m10); m11 = metal::fma(sc1, kv1, gt * m11);
      m12 = metal::fma(sc1, kv2, gt * m12); m13 = metal::fma(sc1, kv3, gt * m13);

      float sc2 = gbt * simd_sum(m20 * kv0 + m21 * kv1 + m22 * kv2 + m23 * kv3);
      m20 = metal::fma(sc2, kv0, gt * m20); m21 = metal::fma(sc2, kv1, gt * m21);
      m22 = metal::fma(sc2, kv2, gt * m22); m23 = metal::fma(sc2, kv3, gt * m23);

      float sc3 = gbt * simd_sum(m30 * kv0 + m31 * kv1 + m32 * kv2 + m33 * kv3);
      m30 = metal::fma(sc3, kv0, gt * m30); m31 = metal::fma(sc3, kv1, gt * m31);
      m32 = metal::fma(sc3, kv2, gt * m32); m33 = metal::fma(sc3, kv3, gt * m33);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const size_t o_base = (size_t(a) * 128u + size_t(row0)) * 128u;
  m_out[o_base + c0] = m00; m_out[o_base + c1] = m01;
  m_out[o_base + c2] = m02; m_out[o_base + c3] = m03;
  m_out[o_base + 128u + c0] = m10; m_out[o_base + 128u + c1] = m11;
  m_out[o_base + 128u + c2] = m12; m_out[o_base + 128u + c3] = m13;
  m_out[o_base + 256u + c0] = m20; m_out[o_base + 256u + c1] = m21;
  m_out[o_base + 256u + c2] = m22; m_out[o_base + 256u + c3] = m23;
  m_out[o_base + 384u + c0] = m30; m_out[o_base + 384u + c1] = m31;
  m_out[o_base + 384u + c2] = m32; m_out[o_base + 384u + c3] = m33;
)";

}  // namespace

std::unique_ptr<MlxArray> op_gdn_zero_v_transition(
    const MlxArray& k,
    const MlxArray& g,
    const MlxArray& beta,
    rust::Slice<const std::int32_t> active_v_heads,
    const MlxArray& m_prev,
    bool has_prev,
    rust::Slice<const std::int32_t> prev_pos) {
  int batch = k.inner.shape(0);
  int l_seq = k.inner.shape(1);
  int hk = k.inner.shape(2);
  int dk = k.inner.shape(3);
  int hv = g.inner.shape(2);
  int n_act = static_cast<int>(active_v_heads.size());
  if (n_act == 0) {
    return std::make_unique<MlxArray>(mx::zeros({batch, 0, dk, dk}, mx::float32));
  }

  if (batch == 1 && dk == 128 && hk > 0 && hv % hk == 0) {
    static const auto k_step = mx::fast::metal_kernel(
        "oxil_gdn_zero_v_step",
        {"k", "g", "beta", "active_heads", "m_prev", "prev_pos", "params"},
        {"m_out"},
        kGdnZeroVStepSrc);
    std::vector<std::int32_t> ah(active_v_heads.begin(), active_v_heads.end());
    mx::array ah_arr(ah.data(), mx::Shape{n_act}, mx::int32);
    std::vector<std::int32_t> pp = has_prev
        ? std::vector<std::int32_t>(prev_pos.begin(), prev_pos.end())
        : std::vector<std::int32_t>(static_cast<std::size_t>(n_act), 0);
    mx::array pp_arr(pp.data(), mx::Shape{n_act}, mx::int32);
    mx::array prev_arg = has_prev
        ? ((m_prev.inner.is_available() && m_prev.inner.dtype() == mx::float32 &&
            m_prev.inner.flags().row_contiguous)
               ? m_prev.inner
               : mx::contiguous(mx::astype(m_prev.inner, mx::float32)))
        : mx::zeros(mx::Shape{1}, mx::float32);
    std::int32_t p_vals[3] = {l_seq, hk, hv};
    mx::array p_arr(p_vals, mx::Shape{3}, mx::int32);
    mx::array k_c = (k.inner.is_available() && k.inner.flags().row_contiguous)
        ? k.inner : mx::contiguous(k.inner);
    mx::array g_c = (g.inner.is_available() && g.inner.dtype() == mx::float32 &&
                     g.inner.flags().row_contiguous)
        ? g.inner
        : mx::contiguous(mx::astype(g.inner, mx::float32));
    mx::array b_c = (beta.inner.is_available() && beta.inner.flags().row_contiguous)
        ? beta.inner : mx::contiguous(beta.inner);
    auto outs = k_step(
        {k_c, g_c, b_c, ah_arr, prev_arg, pp_arr, p_arr},
        {mx::Shape{1, n_act, 128, 128}},
        {mx::float32},
        {32, 4 * 8, n_act},
        {32, 4, 1},
        {{"TK", k_c.dtype()}, {"TB", b_c.dtype()}, {"HAS_PREV", has_prev ? 1 : 0}},
        std::nullopt, false, {});
    return std::make_unique<MlxArray>(std::move(outs.at(0)));
  }

  // Generic fallback for non-128 head_dim unit tests.
  mx::array q_zero = mx::zeros_like(k.inner);
  mx::array v_zero = mx::zeros({batch, l_seq, hv, dk}, k.inner.dtype());
  mx::array eye = mx::contiguous(mx::broadcast_to(
      mx::reshape(mx::eye(dk, mx::float32), {1, 1, dk, dk}), {batch, hv, dk, dk}));
  auto res = mx::fast::gated_delta_update(q_zero, k.inner, v_zero, g.inner, beta.inner, eye);
  std::vector<int> ah(active_v_heads.begin(), active_v_heads.end());
  mx::array ah_arr(ah.data(), mx::Shape{n_act}, mx::int32);
  mx::array m_sub = mx::take(mx::astype(res.at(1), mx::float32), ah_arr, 1);
  if (!has_prev) {
    return std::make_unique<MlxArray>(std::move(m_sub));
  }
  std::vector<int> pp(prev_pos.begin(), prev_pos.end());
  mx::array pp_arr(pp.data(), mx::Shape{n_act}, mx::int32);
  mx::array prev_pruned = mx::take(mx::astype(m_prev.inner, mx::float32), pp_arr, 1);
  return std::make_unique<MlxArray>(mx::matmul(prev_pruned, m_sub));
}

}  // namespace oxil::bridge
