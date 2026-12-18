#include "kernels_pillar_c.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

// 1-launch QSA decode/verify/prefill/capture prep (B=1, L>=1, D=256, D_IDX=128, ROT_DIM=64):
// Replaces ~21 MLX ops (~10 Metal launches) per full-attention layer.
// When `emit_pre_rope` is true, also writes post-k_norm pre-RoPE keys to `pre_rope_k_out`.
std::string make_qsa_prep_src(bool emit_pre_rope) {
  std::string head = R"(
  const uint tg = threadgroup_position_in_grid.y;
  const uint tok = threadgroup_position_in_grid.z;
  const uint lane = thread_index_in_simdgroup;
  const int offset_in = params[0];
  const uint l_seq = uint(params[1]);
  const size_t fused_w = size_t(params[2]);
  const uint trunk_len = uint(params[3]);
  const int fork_idx = params[4];
  const device T* f_tok = fused + size_t(tok) * fused_w;
  const int tok_depth = (tok < trunk_len) ? int(tok) : (fork_idx + 1 + int(tok - trunk_len));
  const float pos = float(offset_in + tok_depth);
  const float inv_freq = metal::precise::exp2(float(lane) * neg_log2_step);
  const float angle = pos * inv_freq;
  const float c = metal::precise::cos(angle);
  const float s = metal::precise::sin(angle);

  if (tg < uint(NQ)) {
    const size_t src_off = size_t(tg) * size_t(2 * D);
    float v[8];
    float ss = 0.0f;
    for (int j = 0; j < 8; ++j) {
      v[j] = float(f_tok[src_off + size_t(j * 32) + size_t(lane)]);
      ss += v[j] * v[j];
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(D) + eps);
    for (int j = 0; j < 8; ++j) {
      const uint idx = uint(j * 32) + lane;
      v[j] = float(T(v[j] * inv * (1.0f + float(q_norm[idx]))));
    }
    const float r0 = v[0] * c - v[1] * s;
    const float r1 = v[0] * s + v[1] * c;
    v[0] = r0;
    v[1] = r1;
    device T* dst = q_out + (size_t(tg) * size_t(l_seq) + size_t(tok)) * size_t(D);
    for (int j = 0; j < 8; ++j) dst[size_t(j * 32) + size_t(lane)] = T(v[j]);
  } else if (tg < uint(NQ + NKV)) {
    const uint kh = tg - uint(NQ);
    const size_t src_off = size_t(NQ * 2 * D) + size_t(kh) * size_t(D);
    float v[8];
    float ss = 0.0f;
    for (int j = 0; j < 8; ++j) {
      v[j] = float(f_tok[src_off + size_t(j * 32) + size_t(lane)]);
      ss += v[j] * v[j];
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(D) + eps);
    for (int j = 0; j < 8; ++j) {
      const uint idx = uint(j * 32) + lane;
      v[j] = float(T(v[j] * inv * (1.0f + float(k_norm[idx]))));
    }
)";
  std::string pre_emit = emit_pre_rope
      ? R"(    device T* pre_dst = pre_rope_k_out + (size_t(kh) * size_t(l_seq) + size_t(tok)) * size_t(D);
    for (int j = 0; j < 8; ++j) pre_dst[size_t(j * 32) + size_t(lane)] = T(v[j]);
)"
      : "";
  std::string tail = R"(    const float r0 = v[0] * c - v[1] * s;
    const float r1 = v[0] * s + v[1] * c;
    v[0] = r0;
    v[1] = r1;
    device T* dst = k_out + (size_t(kh) * size_t(l_seq) + size_t(tok)) * size_t(D);
    for (int j = 0; j < 8; ++j) dst[size_t(j * 32) + size_t(lane)] = T(v[j]);
  } else if (tg < uint(NQ + 2 * NKV)) {
    const uint kh = tg - uint(NQ + NKV);
    const size_t src_off = size_t(NQ * 2 * D + NKV * D) + size_t(kh) * size_t(D);
    device T* dst = v_out + (size_t(kh) * size_t(l_seq) + size_t(tok)) * size_t(D);
    for (int j = 0; j < 8; ++j) {
      dst[size_t(j * 32) + size_t(lane)] = f_tok[src_off + size_t(j * 32) + size_t(lane)];
    }
  } else if (tg < uint(NQ + 2 * NKV + N_IDX)) {
    const uint ih = tg - uint(NQ + 2 * NKV);
    const size_t src_off = size_t(NQ * 2 * D + 2 * NKV * D) + size_t(ih) * size_t(D_IDX);
    float v[4];
    float ss = 0.0f;
    for (int j = 0; j < 4; ++j) {
      v[j] = float(f_tok[src_off + size_t(j * 32) + size_t(lane)]);
      ss += v[j] * v[j];
    }
    const float inv = metal::rsqrt(simd_sum(ss) / float(D_IDX) + eps);
    for (int j = 0; j < 4; ++j) {
      const uint idx = uint(j * 32) + lane;
      v[j] = float(T(v[j] * inv * (1.0f + float(q_idx_norm[idx]))));
    }
    const float r0 = v[0] * c - v[1] * s;
    const float r1 = v[0] * s + v[1] * c;
    v[0] = r0;
    v[1] = r1;
    device T* dst = q_idx_out + (size_t(ih) * size_t(l_seq) + size_t(tok)) * size_t(D_IDX);
    for (int j = 0; j < 4; ++j) dst[size_t(j * 32) + size_t(lane)] = T(v[j]);
  } else {
    const size_t src_off = size_t(NQ * 2 * D + 2 * NKV * D + N_IDX * D_IDX);
    device T* dst = k_idx_out + size_t(tok) * size_t(D_IDX);
    for (int j = 0; j < 4; ++j) {
      dst[size_t(j * 32) + size_t(lane)] = f_tok[src_off + size_t(j * 32) + size_t(lane)];
    }
  }
)";
  return head + pre_emit + tail;
}

// 1-launch fused attention output gating reading interleaved gate directly from fused QKV.
// Supports any L >= 1 via grid.z = l_seq (runtime params = [l_seq, fused_w]).
const std::string kQsaDecodeGateSrc = R"(
  const uint h = threadgroup_position_in_grid.y;
  const uint tok = threadgroup_position_in_grid.z;
  const uint d = thread_index_in_threadgroup;
  const uint l_seq = uint(params[0]);
  const size_t fused_w = size_t(params[1]);
  const float a = float(attn[(size_t(h) * size_t(l_seq) + size_t(tok)) * size_t(D) + size_t(d)]);
  const float g = float(fused[size_t(tok) * fused_w + size_t(h) * size_t(2 * D) + size_t(D) + size_t(d)]);
  const float eg = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
  const float sig = float(T((g < 0.0f) ? eg : (1.0f - eg)));
  out[(size_t(tok) * size_t(NQ) + size_t(h)) * size_t(D) + size_t(d)] = T(a * sig);
)";

}  // namespace

std::unique_ptr<MlxArray> op_quantized_embedding_single_row(
    std::int32_t row_idx,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode) {
  mx::array w_row = mx::slice(w.inner, {row_idx, 0}, {row_idx + 1, w.inner.shape(1)});
  mx::array s_row = mx::slice(scales.inner, {row_idx, 0}, {row_idx + 1, scales.inner.shape(1)});
  std::optional<mx::array> b_row = has_biases
      ? std::optional<mx::array>(
            mx::slice(biases.inner, {row_idx, 0}, {row_idx + 1, biases.inner.shape(1)}))
      : std::nullopt;
  return std::make_unique<MlxArray>(mx::dequantize(
      w_row, s_row, b_row, group_size, bits, std::string(mode), std::nullopt, s_row.dtype()));
}

std::unique_ptr<MlxArray> op_dequantize_affine(
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode) {
  std::optional<mx::array> b = has_biases ? std::optional<mx::array>(biases.inner) : std::nullopt;
  return std::make_unique<MlxArray>(mx::dequantize(
      w.inner, scales.inner, b, group_size, bits, std::string(mode), std::nullopt,
      scales.inner.dtype()));
}

std::unique_ptr<QsaDecodePrepOut> op_qsa_decode_prep_tree(
    const MlxArray& fused,
    const MlxArray& q_norm,
    const MlxArray& k_norm,
    const MlxArray& q_idx_norm,
    std::int32_t num_heads,
    std::int32_t num_kv_heads,
    std::int32_t head_dim,
    std::int32_t idx_heads,
    std::int32_t idx_dim,
    std::int32_t offset,
    float rope_theta,
    float eps,
    bool emit_pre_rope,
    std::int32_t trunk_len,
    std::int32_t fork_idx) {
  static const auto k_plain = mx::fast::metal_kernel(
      "oxil_qsa_decode_prep",
      {"fused", "q_norm", "k_norm", "q_idx_norm", "params", "neg_log2_step", "eps"},
      {"q_out", "k_out", "v_out", "q_idx_out", "k_idx_out"},
      make_qsa_prep_src(false));
  static const auto k_cap = mx::fast::metal_kernel(
      "oxil_qsa_capture_prep",
      {"fused", "q_norm", "k_norm", "q_idx_norm", "params", "neg_log2_step", "eps"},
      {"q_out", "k_out", "v_out", "q_idx_out", "k_idx_out", "pre_rope_k_out"},
      make_qsa_prep_src(true));

  mx::Dtype dt = fused.inner.dtype();
  int l_seq = (fused.inner.ndim() >= 2) ? fused.inner.shape(1) : 1;
  int fused_w = fused.inner.shape(-1);
  int tl = static_cast<int>(trunk_len);
  int fi = static_cast<int>(fork_idx);
  if (tl < 1 || tl > l_seq || fi < 0 || fi >= tl) {
    throw std::invalid_argument("op_qsa_decode_prep_tree invalid trunk_len / fork_idx");
  }
  int nq = static_cast<int>(num_heads);
  int nkv = static_cast<int>(num_kv_heads);
  int d = static_cast<int>(head_dim);
  int ni = static_cast<int>(idx_heads);
  int di = static_cast<int>(idx_dim);
  int n_tgs = nq + 2 * nkv + ni + 1;

  std::int32_t p_vals[5] = {static_cast<std::int32_t>(offset), l_seq, fused_w, trunk_len, fork_idx};
  mx::array p_arr(p_vals, mx::Shape{5}, mx::int32);
  float neg_log2_step = static_cast<float>(-std::log2(static_cast<double>(rope_theta)) / 32.0);
  mx::array step_arr(neg_log2_step, mx::float32);
  mx::array eps_arr(eps, mx::float32);
  std::vector<mx::array> inputs = {
      mx::contiguous(fused.inner), q_norm.inner, k_norm.inner, q_idx_norm.inner, p_arr, step_arr,
      eps_arr};
  std::vector<mx::Shape> shapes = {
      mx::Shape{1, nq, l_seq, d}, mx::Shape{1, nkv, l_seq, d}, mx::Shape{1, nkv, l_seq, d},
      mx::Shape{1, ni, l_seq, di}, mx::Shape{1, l_seq, di}};
  std::vector<mx::Dtype> dtypes = {dt, dt, dt, dt, dt};
  if (emit_pre_rope) {
    shapes.push_back(mx::Shape{1, nkv, l_seq, d});
    dtypes.push_back(dt);
  }
  auto outs = (emit_pre_rope ? k_cap : k_plain)(
      inputs, shapes, dtypes, {32, n_tgs, l_seq}, {32, 1, 1},
      {{"T", dt}, {"NQ", nq}, {"NKV", nkv}, {"D", d}, {"N_IDX", ni}, {"D_IDX", di}},
      std::nullopt, false, {});

  auto out = std::make_unique<QsaDecodePrepOut>();
  out->queries = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->keys = std::make_unique<MlxArray>(std::move(outs.at(1)));
  out->values = std::make_unique<MlxArray>(std::move(outs.at(2)));
  out->q_idx_rot = std::make_unique<MlxArray>(std::move(outs.at(3)));
  out->raw_k_idx = std::make_unique<MlxArray>(std::move(outs.at(4)));
  out->pre_rope_k = emit_pre_rope
      ? std::make_unique<MlxArray>(std::move(outs.at(5)))
      : std::make_unique<MlxArray>(mx::zeros(mx::Shape{1}, dt));
  return out;
}

std::unique_ptr<QsaDecodePrepOut> op_qsa_decode_prep(
    const MlxArray& fused,
    const MlxArray& q_norm,
    const MlxArray& k_norm,
    const MlxArray& q_idx_norm,
    std::int32_t num_heads,
    std::int32_t num_kv_heads,
    std::int32_t head_dim,
    std::int32_t idx_heads,
    std::int32_t idx_dim,
    std::int32_t offset,
    float rope_theta,
    float eps,
    bool emit_pre_rope) {
  int l_seq = (fused.inner.ndim() >= 2) ? fused.inner.shape(1) : 1;
  return op_qsa_decode_prep_tree(
      fused, q_norm, k_norm, q_idx_norm, num_heads, num_kv_heads, head_dim, idx_heads, idx_dim,
      offset, rope_theta, eps, emit_pre_rope, static_cast<std::int32_t>(l_seq), 0);
}

std::unique_ptr<MlxArray> op_qsa_decode_gate(
    const MlxArray& attn,
    const MlxArray& fused,
    std::int32_t num_heads,
    std::int32_t head_dim) {
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_qsa_decode_gate", {"attn", "fused", "params"}, {"out"}, kQsaDecodeGateSrc);
  mx::Dtype dt = attn.inner.dtype();
  int nq = static_cast<int>(num_heads);
  int l_seq = attn.inner.shape(2);
  int d = static_cast<int>(head_dim);
  int fused_w = fused.inner.shape(-1);
  std::int32_t p_vals[2] = {l_seq, fused_w};
  mx::array p_arr(p_vals, mx::Shape{2}, mx::int32);
  auto outs = kernel(
      {mx::contiguous(attn.inner), mx::contiguous(fused.inner), p_arr},
      {mx::Shape{1, l_seq, nq * d}},
      {dt},
      {d, nq, l_seq},
      {d, 1, 1},
      {{"T", dt}, {"NQ", nq}, {"D", d}},
      std::nullopt, false, {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> qsa_prep_take_q(QsaDecodePrepOut& out) { return std::move(out.queries); }
std::unique_ptr<MlxArray> qsa_prep_take_k(QsaDecodePrepOut& out) { return std::move(out.keys); }
std::unique_ptr<MlxArray> qsa_prep_take_v(QsaDecodePrepOut& out) { return std::move(out.values); }
std::unique_ptr<MlxArray> qsa_prep_take_q_idx(QsaDecodePrepOut& out) { return std::move(out.q_idx_rot); }
std::unique_ptr<MlxArray> qsa_prep_take_k_idx(QsaDecodePrepOut& out) { return std::move(out.raw_k_idx); }
std::unique_ptr<MlxArray> qsa_prep_take_pre_rope_k(QsaDecodePrepOut& out) {
  return std::move(out.pre_rope_k);
}

namespace {

template <typename T>
std::unique_ptr<MlxArray> copy_bytes_to_mlx_array(
    rust::Slice<const std::uint8_t> data,
    const mx::Shape& shape,
    std::size_t elem_count,
    mx::Dtype dt) {
  static_assert(std::is_trivially_copyable_v<T>);
  if (elem_count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
    throw std::invalid_argument("raw byte size overflow");
  }
  const std::size_t nbytes = elem_count * sizeof(T);
  if (data.size() != nbytes) {
    throw std::invalid_argument("raw byte slice length does not match shape * dtype size");
  }
  constexpr std::size_t kStackBytes = 16 * 1024;
  constexpr std::size_t kStackElems = kStackBytes / sizeof(T);
  if (elem_count <= kStackElems) {
    alignas(T) T stack_buf[kStackElems];
    if (nbytes > 0) {
      std::memcpy(stack_buf, data.data(), nbytes);
    }
    return std::make_unique<MlxArray>(mx::array(stack_buf, shape, dt));
  }
  std::vector<T> heap_buf(elem_count);
  if (nbytes > 0) {
    std::memcpy(heap_buf.data(), data.data(), nbytes);
  }
  return std::make_unique<MlxArray>(mx::array(heap_buf.data(), shape, dt));
}

}  // namespace

std::unique_ptr<MlxArray> array_from_raw_bytes(
    rust::Slice<const std::uint8_t> data,
    rust::Slice<const std::int32_t> shape,
    std::int32_t dtype_code) {
  static_assert(sizeof(mx::bfloat16_t) == 2 && sizeof(mx::float16_t) == 2);
  mx::Shape mlx_shape;
  mlx_shape.reserve(shape.size());
  std::size_t elem_count = 1;
  for (std::int32_t d : shape) {
    if (d < 0) {
      throw std::invalid_argument("negative dimension in array_from_raw_bytes");
    }
    const std::size_t du = static_cast<std::size_t>(d);
    if (du != 0 && elem_count > std::numeric_limits<std::size_t>::max() / du) {
      throw std::invalid_argument("shape element count overflow");
    }
    elem_count *= du;
    mlx_shape.push_back(static_cast<int>(d));
  }
  switch (dtype_code) {
    case 0:
      return copy_bytes_to_mlx_array<float>(data, mlx_shape, elem_count, mx::float32);
    case 1:
      return copy_bytes_to_mlx_array<mx::bfloat16_t>(data, mlx_shape, elem_count, mx::bfloat16);
    case 2:
      return copy_bytes_to_mlx_array<mx::float16_t>(data, mlx_shape, elem_count, mx::float16);
    case 3:
      if (data.size() != elem_count) {
        throw std::invalid_argument("u8 byte length does not match shape product");
      }
      return std::make_unique<MlxArray>(mx::array(data.data(), mlx_shape, mx::uint8));
    case 4:
      return copy_bytes_to_mlx_array<std::uint32_t>(data, mlx_shape, elem_count, mx::uint32);
    default:
      throw std::invalid_argument("unknown dtype_code for array_from_raw_bytes");
  }
}

std::int32_t array_append_rows_raw_bytes(
    const MlxArray& table,
    rust::Slice<const std::int32_t> rows,
    rust::Vec<std::uint8_t>& out) {
  const mx::array& a = table.inner;
  if (!a.is_available() || !a.flags().row_contiguous) {
    return -1;
  }
  const std::size_t nd = a.ndim();
  if (nd != 1u && nd != 2u) {
    return -1;
  }
  std::int32_t code = -1;
  if (a.dtype() == mx::float32) {
    code = 0;
  } else if (a.dtype() == mx::bfloat16) {
    code = 1;
  } else if (a.dtype() == mx::float16) {
    code = 2;
  } else if (a.dtype() == mx::uint8) {
    code = 3;
  } else if (a.dtype() == mx::uint32) {
    code = 4;
  } else {
    return -1;
  }
  const std::size_t n_rows = static_cast<std::size_t>(a.shape(0));
  const std::size_t cols = (nd == 2u) ? static_cast<std::size_t>(a.shape(1)) : 1u;
  const std::size_t row_bytes = cols * a.itemsize();
  const auto* base = a.data<std::uint8_t>();
  if (!base && row_bytes > 0u && !rows.empty()) {
    return -1;
  }
  const std::size_t old_sz = out.size();
  const std::size_t add_bytes = rows.size() * row_bytes;
  out.reserve(old_sz + add_bytes);
  for (std::int32_t r : rows) {
    if (r < 0 || static_cast<std::size_t>(r) >= n_rows) {
      throw std::out_of_range("row index out of bounds in array_append_rows_raw_bytes");
    }
    const auto* src = base + static_cast<std::size_t>(r) * row_bytes;
    for (std::size_t i = 0; i < row_bytes; ++i) {
      out.push_back(src[i]);
    }
  }
  return code;
}

}  // namespace oxil::bridge
