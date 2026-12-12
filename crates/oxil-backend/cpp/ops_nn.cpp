#include "bridge.hpp"
#include "kernels.hpp"
#include "kernels_pillar_c.hpp"

#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

std::unique_ptr<MlxArray> op_add(const MlxArray& lhs, const MlxArray& rhs) {
  return std::make_unique<MlxArray>(mx::add(lhs.inner, rhs.inner));
}

std::unique_ptr<MlxArray> op_sub(const MlxArray& lhs, const MlxArray& rhs) {
  return std::make_unique<MlxArray>(mx::subtract(lhs.inner, rhs.inner));
}

std::unique_ptr<MlxArray> op_mul(const MlxArray& lhs, const MlxArray& rhs) {
  return std::make_unique<MlxArray>(mx::multiply(lhs.inner, rhs.inner));
}

std::unique_ptr<MlxArray> op_div(const MlxArray& lhs, const MlxArray& rhs) {
  return std::make_unique<MlxArray>(mx::divide(lhs.inner, rhs.inner));
}

std::unique_ptr<MlxArray> op_scale(const MlxArray& arr, float scalar) {
  mx::array factor = mx::astype(mx::array(scalar), arr.inner.dtype());
  return std::make_unique<MlxArray>(mx::multiply(arr.inner, factor));
}

std::unique_ptr<MlxArray> op_sigmoid(const MlxArray& arr) {
  return std::make_unique<MlxArray>(mx::sigmoid(arr.inner));
}

std::unique_ptr<MlxArray> op_silu(const MlxArray& arr) {
  return std::make_unique<MlxArray>(mx::multiply(arr.inner, mx::sigmoid(arr.inner)));
}

std::unique_ptr<MlxArray> op_sign_sqrt_clamped(const MlxArray& arr, float eps) {
  mx::Dtype dt = arr.inner.dtype();
  mx::array eps_arr = mx::astype(mx::array(eps), dt);
  mx::array out = mx::multiply(mx::sign(arr.inner), mx::sqrt(mx::maximum(mx::abs(arr.inner), eps_arr)));
  return std::make_unique<MlxArray>(std::move(out));
}

std::unique_ptr<MlxArray> op_sum_axis(const MlxArray& arr, std::int32_t axis, bool keepdims) {
  return std::make_unique<MlxArray>(mx::sum(arr.inner, axis, keepdims));
}

std::unique_ptr<MlxArray> op_mean_axis(const MlxArray& arr, std::int32_t axis, bool keepdims) {
  return std::make_unique<MlxArray>(mx::mean(arr.inner, axis, keepdims));
}

std::unique_ptr<MlxArray> op_softmax(const MlxArray& arr, std::int32_t axis, bool precise) {
  return std::make_unique<MlxArray>(mx::softmax(arr.inner, axis, precise));
}

std::unique_ptr<MlxArray> op_topk_indices(const MlxArray& arr, std::int32_t k) {
  mx::array part = mx::argpartition(arr.inner, -k, -1);
  mx::Shape start(part.ndim(), 0);
  mx::Shape stop = part.shape();
  start.back() = stop.back() - k;
  return std::make_unique<MlxArray>(mx::astype(mx::slice(part, start, stop), mx::uint32));
}

std::int32_t op_argmax_last_token(const MlxArray& logits) {
  std::size_t nd = logits.inner.ndim();
  mx::Shape start(nd, 0);
  mx::Shape stop = logits.inner.shape();
  if (nd >= 2) {
    start[nd - 2] = stop[nd - 2] - 1;
  }
  mx::array last = mx::slice(logits.inner, start, stop);
  mx::array idx = mx::argmax(last, -1);
  mx::eval(std::vector<mx::array>{idx});
  return static_cast<std::int32_t>(idx.item<std::uint32_t>());
}

std::unique_ptr<MlxArray> op_matmul(const MlxArray& lhs, const MlxArray& rhs) {
  return std::make_unique<MlxArray>(mx::matmul(lhs.inner, rhs.inner));
}

std::unique_ptr<MlxArray> op_linear_dense(const MlxArray& x, const MlxArray& weight) {
  return std::make_unique<MlxArray>(mx::matmul(x.inner, mx::swapaxes(weight.inner, -1, -2)));
}

std::unique_ptr<MlxArray> op_quantized_matmul(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode) {
  std::optional<mx::array> b = has_biases ? std::optional<mx::array>(biases.inner) : std::nullopt;
  return std::make_unique<MlxArray>(mx::quantized_matmul(
      x.inner,
      w.inner,
      scales.inner,
      b,
      true,
      group_size,
      bits,
      std::string(mode)));
}

std::unique_ptr<MlxArray> op_quantized_embedding(
    const MlxArray& indices,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode) {
  mx::array w_rows = mx::take(w.inner, indices.inner, 0);
  mx::array s_rows = mx::take(scales.inner, indices.inner, 0);
  std::optional<mx::array> b_rows = has_biases
      ? std::optional<mx::array>(mx::take(biases.inner, indices.inner, 0))
      : std::nullopt;
  return std::make_unique<MlxArray>(mx::dequantize(
      w_rows,
      s_rows,
      b_rows,
      group_size,
      bits,
      std::string(mode),
      std::nullopt,
      s_rows.dtype()));
}

std::unique_ptr<MlxArray> op_gather_qmm(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    const MlxArray& rhs_indices,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode,
    bool sorted_indices) {
  std::optional<mx::array> b = has_biases ? std::optional<mx::array>(biases.inner) : std::nullopt;
  return std::make_unique<MlxArray>(mx::gather_qmm(
      x.inner,
      w.inner,
      scales.inner,
      b,
      std::nullopt,
      rhs_indices.inner,
      true,
      group_size,
      bits,
      std::string(mode),
      std::nullopt,
      sorted_indices));
}

std::unique_ptr<MlxArray> op_gather_mm(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& rhs_indices,
    bool sorted_indices) {
  return std::make_unique<MlxArray>(mx::gather_mm(
      x.inner,
      mx::swapaxes(w.inner, -1, -2),
      std::nullopt,
      rhs_indices.inner,
      sorted_indices));
}

std::unique_ptr<MlxArray> op_rms_norm(const MlxArray& input, const MlxArray& weight, float eps) {
  return std::make_unique<MlxArray>(mx::fast::rms_norm(input.inner, weight.inner, eps));
}

std::unique_ptr<MlxArray> op_zero_centered_rms_norm(
    const MlxArray& input,
    const MlxArray& weight,
    std::int32_t group_size,
    float eps) {
  mx::Dtype dt = input.inner.dtype();
  mx::array y = mx::astype(input.inner, mx::float32);
  mx::array w = mx::astype(weight.inner, mx::float32);
  if (group_size > 0) {
    mx::Shape grouped = y.shape();
    int last = grouped.back();
    grouped.back() = last / group_size;
    grouped.push_back(group_size);
    y = mx::reshape(y, grouped);
    w = mx::reshape(w, mx::Shape{-1, group_size});
  }
  mx::array inv_rms = mx::rsqrt(mx::add(mx::mean(mx::square(y), -1, true), mx::array(eps)));
  y = mx::multiply(mx::multiply(y, inv_rms), mx::add(mx::array(1.0f), w));
  return std::make_unique<MlxArray>(mx::astype(mx::reshape(y, input.inner.shape()), dt));
}

std::unique_ptr<MlxArray> op_rms_norm_gated(
    const MlxArray& input,
    const MlxArray& weight,
    const MlxArray& gate,
    float eps,
    bool use_sigmoid) {
  mx::Dtype dt = input.inner.dtype();
  mx::array y = mx::astype(mx::fast::rms_norm(input.inner, weight.inner, eps), mx::float32);
  mx::array g = mx::astype(gate.inner, mx::float32);
  g = use_sigmoid ? mx::sigmoid(g) : mx::multiply(g, mx::sigmoid(g));
  return std::make_unique<MlxArray>(mx::astype(mx::multiply(y, g), dt));
}

std::unique_ptr<MlxArray> op_conv1d(
    const MlxArray& input,
    const MlxArray& weight,
    std::int32_t stride,
    std::int32_t padding,
    std::int32_t dilation,
    std::int32_t groups) {
  return std::make_unique<MlxArray>(
      mx::conv1d(input.inner, weight.inner, stride, padding, dilation, groups));
}

std::unique_ptr<MlxArray> op_rope(
    const MlxArray& input,
    std::int32_t dims,
    float base,
    std::int32_t offset) {
  return std::make_unique<MlxArray>(
      mx::fast::rope(input.inner, dims, false, base, 1.0f, offset));
}

std::unique_ptr<MlxArray> op_sdpa(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    bool causal) {
  std::string mode = causal ? "causal" : "";
  return std::make_unique<MlxArray>(
      mx::fast::scaled_dot_product_attention(q.inner, k.inner, v.inner, scale, -1, mode));
}

std::unique_ptr<MlxArray> op_sdpa_masked(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray& bool_mask) {
  return std::make_unique<MlxArray>(mx::fast::scaled_dot_product_attention(
      q.inner, k.inner, v.inner, scale, -1, "", bool_mask.inner));
}

std::unique_ptr<MlxArrayPair> op_gdn_normalize_qk(const MlxArray& q, const MlxArray& k) {
  float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(q.inner.shape(-1)));
  mx::Dtype q_dt = q.inner.dtype();
  mx::Dtype k_dt = k.inner.dtype();
  mx::array q_norm = mx::multiply(
      q.inner,
      mx::rsqrt(mx::add(mx::sum(mx::square(q.inner), -1, true), mx::astype(mx::array(1e-6f), q_dt))));
  mx::array k_norm = mx::multiply(
      k.inner,
      mx::rsqrt(mx::add(mx::sum(mx::square(k.inner), -1, true), mx::astype(mx::array(1e-6f), k_dt))));
  q_norm = mx::multiply(q_norm, mx::astype(mx::array(inv_sqrt_d), q_dt));
  auto pair = std::make_unique<MlxArrayPair>();
  pair->first = std::make_unique<MlxArray>(std::move(q_norm));
  pair->second = std::make_unique<MlxArray>(std::move(k_norm));
  return pair;
}

std::unique_ptr<MlxArrayPair> op_gdn_compute_g_beta(
    const MlxArray& a_log,
    const MlxArray& a,
    const MlxArray& b,
    const MlxArray& dt_bias) {
  mx::array sum = mx::add(a.inner, dt_bias.inner);
  mx::array zero = mx::astype(mx::array(0.0f), sum.dtype());
  mx::array sp = mx::logaddexp(sum, zero);
  mx::array g = mx::exp(mx::negative(mx::multiply(mx::exp(mx::astype(a_log.inner, mx::float32)), sp)));
  mx::array beta = mx::sigmoid(b.inner);
  auto pair = std::make_unique<MlxArrayPair>();
  pair->first = std::make_unique<MlxArray>(std::move(g));
  pair->second = std::make_unique<MlxArray>(std::move(beta));
  return pair;
}

std::unique_ptr<MlxArrayPair> op_gated_delta_update(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& initial_state,
    bool has_state) {
  std::optional<mx::array> st = has_state
      ? std::optional<mx::array>(mx::astype(initial_state.inner, mx::float32))
      : std::nullopt;
  auto res = mx::fast::gated_delta_update(q.inner, k.inner, v.inner, g.inner, beta.inner, st);
  auto pair = std::make_unique<MlxArrayPair>();
  pair->first = std::make_unique<MlxArray>(std::move(res.at(0)));
  pair->second = std::make_unique<MlxArray>(std::move(res.at(1)));
  return pair;
}

std::unique_ptr<QuantizedTriple> op_quantize_affine(
    const MlxArray& w,
    std::int32_t group_size,
    std::int32_t bits) {
  auto parts = mx::quantize(w.inner, static_cast<int>(group_size), static_cast<int>(bits), "affine");
  auto out = std::make_unique<QuantizedTriple>();
  out->weight = std::make_unique<MlxArray>(std::move(parts.at(0)));
  out->scales = std::make_unique<MlxArray>(std::move(parts.at(1)));
  out->biases = std::make_unique<MlxArray>(std::move(parts.at(2)));
  return out;
}

std::unique_ptr<MlxArray> qtriple_take_weight(QuantizedTriple& q) { return std::move(q.weight); }
std::unique_ptr<MlxArray> qtriple_take_scales(QuantizedTriple& q) { return std::move(q.scales); }
std::unique_ptr<MlxArray> qtriple_take_biases(QuantizedTriple& q) { return std::move(q.biases); }

std::unique_ptr<MlxArray> op_layer_norm(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray& bias,
    float eps) {
  return std::make_unique<MlxArray>(mx::fast::layer_norm(
      x.inner,
      std::optional<mx::array>(weight.inner),
      std::optional<mx::array>(bias.inner),
      eps));
}

std::unique_ptr<MlxArray> op_gelu(const MlxArray& x, bool approximate_tanh) {
  mx::Dtype dt = x.inner.dtype();
  mx::array xf = mx::astype(x.inner, mx::float32);
  mx::array half = mx::array(0.5f);
  mx::array one = mx::array(1.0f);
  mx::array out = [&]() {
    if (approximate_tanh) {
      constexpr float kSqrt2OverPi = 0.7978845608028654f;
      constexpr float kCoeff = 0.044715f;
      mx::array x3 = mx::multiply(mx::multiply(xf, xf), xf);
      mx::array inner = mx::multiply(
          mx::array(kSqrt2OverPi), mx::add(xf, mx::multiply(mx::array(kCoeff), x3)));
      return mx::multiply(mx::multiply(half, xf), mx::add(one, mx::tanh(inner)));
    }
    constexpr float kInvSqrt2 = 0.7071067811865476f;
    return mx::multiply(
        mx::multiply(half, xf), mx::add(one, mx::erf(mx::multiply(xf, mx::array(kInvSqrt2)))));
  }();
  return std::make_unique<MlxArray>(mx::astype(out, dt));
}

std::unique_ptr<MlxArray> op_apply_cos_sin_rope(
    const MlxArray& x,
    const MlxArray& cos,
    const MlxArray& sin) {
  mx::Dtype dt = x.inner.dtype();
  int nd = static_cast<int>(x.inner.ndim());
  int head_dim = x.inner.shape(nd - 1);
  int rotary_dim = cos.inner.shape(static_cast<int>(cos.inner.ndim()) - 1);
  int half = rotary_dim / 2;
  mx::Shape s0(nd, 0);
  mx::Shape e_rot = x.inner.shape();
  e_rot[nd - 1] = rotary_dim;
  mx::array x_rot = (rotary_dim == head_dim)
      ? mx::astype(x.inner, mx::float32)
      : mx::astype(mx::slice(x.inner, s0, e_rot), mx::float32);
  mx::Shape e1 = x_rot.shape();
  e1[nd - 1] = half;
  mx::Shape s2(nd, 0);
  s2[nd - 1] = half;
  mx::array x1 = mx::slice(x_rot, s0, e1);
  mx::array x2 = mx::slice(x_rot, s2, x_rot.shape());
  mx::array rot_half = mx::concatenate({mx::negative(x2), x1}, -1);
  mx::array cos_f = mx::astype(cos.inner, mx::float32);
  mx::array sin_f = mx::astype(sin.inner, mx::float32);
  mx::array y_rot = mx::astype(
      mx::add(mx::multiply(x_rot, cos_f), mx::multiply(rot_half, sin_f)), dt);
  if (rotary_dim == head_dim) {
    return std::make_unique<MlxArray>(std::move(y_rot));
  }
  mx::Shape s_pass(nd, 0);
  s_pass[nd - 1] = rotary_dim;
  mx::array x_pass = mx::slice(x.inner, s_pass, x.inner.shape());
  return std::make_unique<MlxArray>(mx::concatenate({y_rot, x_pass}, -1));
}

std::unique_ptr<MlxArray> op_concat_list(const MlxEvalList& list, std::int32_t axis) {
  if (list.items.empty()) {
    throw std::invalid_argument("op_concat_list requires at least one array");
  }
  if (list.items.size() == 1) {
    return std::make_unique<MlxArray>(list.items[0]);
  }
  return std::make_unique<MlxArray>(mx::concatenate(list.items, axis));
}

}  // namespace oxil::bridge
