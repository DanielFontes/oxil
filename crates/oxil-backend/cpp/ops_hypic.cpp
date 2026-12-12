#include "bridge.hpp"
#include "kernels_pillar_c.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

mx::array pool_aligned_impl(
    const mx::array& slice_k,
    const mx::array& k_layernorm,
    std::int32_t block_offset,
    std::int32_t compress_ratio,
    std::int32_t rope_dims,
    float rope_theta,
    float eps) {
  int batch = slice_k.shape(0);
  int aligned_len = slice_k.shape(1);
  int head_dim = slice_k.shape(2);
  int new_blocks = aligned_len / compress_ratio;
  if (new_blocks <= 0) {
    return mx::zeros(mx::Shape{batch, 1, 0, head_dim}, slice_k.dtype());
  }
  if (batch == 1 && head_dim == 128 && rope_dims == 64) {
    return qsa_pool_aligned_metal_fast(
        slice_k, k_layernorm, block_offset, compress_ratio, rope_theta, eps);
  }
  mx::array reshaped = mx::reshape(slice_k, mx::Shape{batch, new_blocks, compress_ratio, head_dim});
  mx::array pooled =
      mx::astype(mx::mean(mx::astype(reshaped, mx::float32), 2, false), slice_k.dtype());
  mx::array y = mx::astype(pooled, mx::float32);
  mx::array w = mx::astype(k_layernorm, mx::float32);
  mx::array inv_rms = mx::rsqrt(mx::add(mx::mean(mx::square(y), -1, true), mx::array(eps)));
  mx::array normed = mx::astype(
      mx::multiply(mx::multiply(y, inv_rms), mx::add(mx::array(1.0f), w)), slice_k.dtype());
  mx::array expanded = mx::expand_dims(normed, 1);
  return mx::fast::rope(
      expanded, rope_dims, false, rope_theta, static_cast<float>(compress_ratio), block_offset);
}

}  // namespace

std::unique_ptr<MlxArray> op_qsa_pool_aligned_blocks(
    const MlxArray& aligned_raw_keys,
    const MlxArray& k_layernorm,
    std::int32_t block_offset,
    std::int32_t compress_ratio,
    std::int32_t rope_dims,
    float rope_theta,
    float eps) {
  int aligned_len = aligned_raw_keys.inner.shape(1);
  if (compress_ratio <= 0 || aligned_len % compress_ratio != 0) {
    throw std::invalid_argument("aligned_raw_keys length must be a multiple of compress_ratio");
  }
  return std::make_unique<MlxArray>(pool_aligned_impl(
      aligned_raw_keys.inner, k_layernorm.inner, block_offset, compress_ratio, rope_dims,
      rope_theta, eps));
}

std::unique_ptr<MlxArray> op_qsa_pool_keys(
    const MlxArray& raw_keys,
    const MlxArray& k_layernorm,
    std::int32_t start_block,
    std::int32_t compress_ratio,
    std::int32_t rope_dims,
    float rope_theta,
    float eps) {
  const auto& shape = raw_keys.inner.shape();
  int batch = shape[0];
  int total_len = shape[1];
  int head_dim = shape[2];
  int complete_blocks = total_len / compress_ratio;
  if (complete_blocks <= start_block) {
    return std::make_unique<MlxArray>(
        mx::zeros(mx::Shape{batch, 1, 0, head_dim}, raw_keys.inner.dtype()));
  }
  int start_tok = start_block * compress_ratio;
  int end_tok = complete_blocks * compress_ratio;
  mx::array slice_k = mx::slice(
      raw_keys.inner, mx::Shape{0, start_tok, 0}, mx::Shape{batch, end_tok, head_dim});
  return std::make_unique<MlxArray>(pool_aligned_impl(
      slice_k, k_layernorm.inner, start_block, compress_ratio, rope_dims, rope_theta, eps));
}

std::unique_ptr<MlxArray> op_qsa_build_mask(
    const MlxArray& query,
    const MlxArray& pooled_keys,
    std::int32_t past_len,
    std::int32_t key_len,
    std::int32_t compress_ratio,
    std::int32_t block_topk) {
  int batch = query.inner.shape(0);
  int seq_len = query.inner.shape(2);
  int head_dim = query.inner.shape(3);
  int max_blocks = pooled_keys.inner.shape(2);

  mx::array q_f32 = mx::astype(query.inner, mx::float32);
  mx::array k_f32 = mx::transpose(mx::astype(pooled_keys.inner, mx::float32), {0, 1, 3, 2});
  mx::array raw_scores = mx::matmul(q_f32, k_f32);
  mx::array relu_sum = mx::sum(mx::maximum(raw_scores, mx::array(0.0f)), 1, false);
  mx::array scores = mx::divide(relu_sum, mx::array(std::sqrt(static_cast<float>(head_dim))));

  mx::array query_ends = mx::add(
      mx::arange(past_len, past_len + seq_len, mx::int32), mx::array(1));
  mx::array complete_counts = mx::floor_divide(query_ends, mx::array(compress_ratio));
  mx::array block_ids = mx::arange(max_blocks, mx::int32);
  mx::array valid_blocks = mx::less(
      mx::reshape(block_ids, {1, 1, max_blocks}),
      mx::reshape(complete_counts, {1, seq_len, 1}));

  float neg_inf = -std::numeric_limits<float>::infinity();
  mx::array masked_scores = mx::where(valid_blocks, scores, mx::array(neg_inf));
  if (max_blocks < block_topk) {
    mx::array pad_tail = mx::full(
        mx::Shape{batch, seq_len, block_topk - max_blocks}, neg_inf, mx::float32);
    masked_scores = mx::concatenate({masked_scores, pad_tail}, 2);
  }
  mx::array part = mx::argpartition(masked_scores, -block_topk, -1);
  int score_w = masked_scores.shape(2);
  mx::array top_blocks = mx::astype(
      mx::slice(part, {0, 0, score_w - block_topk}, {batch, seq_len, score_w}), mx::int32);
  mx::array valid_picks = mx::less(top_blocks, mx::reshape(complete_counts, {1, seq_len, 1}));
  top_blocks = mx::where(valid_picks, top_blocks, mx::array(-1));

  mx::array offsets = mx::arange(compress_ratio, mx::int32);
  mx::array tok_idx = mx::add(
      mx::multiply(mx::expand_dims(top_blocks, -1), mx::array(compress_ratio)),
      mx::reshape(offsets, {1, 1, 1, compress_ratio}));
  tok_idx = mx::reshape(tok_idx, {batch, seq_len, block_topk * compress_ratio});
  mx::array valid_tok = mx::logical_and(
      mx::greater_equal(tok_idx, mx::array(0)), mx::less(tok_idx, mx::array(key_len)));
  mx::array safe_idx = mx::where(valid_tok, tok_idx, mx::array(key_len));

  mx::array base = mx::zeros(mx::Shape{batch, seq_len, key_len + 1}, mx::bool_);
  mx::array scattered = mx::put_along_axis(base, safe_idx, valid_tok, -1);
  mx::array selected = mx::slice(scattered, {0, 0, 0}, {batch, seq_len, key_len});

  mx::array k_pos = mx::reshape(mx::arange(key_len, mx::int32), {1, 1, key_len});
  mx::array tail_start = mx::multiply(mx::reshape(complete_counts, {1, seq_len, 1}), mx::array(compress_ratio));
  mx::array q_end_3d = mx::reshape(query_ends, {1, seq_len, 1});
  mx::array tail = mx::logical_and(mx::greater_equal(k_pos, tail_start), mx::less(k_pos, q_end_3d));
  mx::array causal = mx::less(k_pos, q_end_3d);
  mx::array use_sparse = mx::greater(mx::reshape(complete_counts, {1, seq_len, 1}), mx::array(block_topk));

  mx::array final_mask = mx::where(use_sparse, mx::logical_or(selected, tail), causal);
  return std::make_unique<MlxArray>(mx::expand_dims(final_mask, 1));
}

std::unique_ptr<MlxArrayPair> op_moe_sort_tokens(const MlxArray& x, const MlxArray& indices) {
  int k = indices.inner.shape(-1);
  mx::array flat_idx = mx::reshape(indices.inner, {-1});
  mx::array order = mx::argsort(flat_idx);
  mx::array inv_order = mx::argsort(order);
  mx::array sorted_idx = mx::take(flat_idx, order, 0);

  int flat_tokens = static_cast<int>(x.inner.size() / static_cast<std::size_t>(x.inner.shape(-1)));
  mx::array x_flat = mx::reshape(x.inner, {flat_tokens, 1, x.inner.shape(-1)});
  mx::array tok_idx = mx::floor_divide(order, mx::array(k));
  mx::array sorted_x = mx::take(x_flat, tok_idx, 0);

  // Pack (sorted_x, sorted_idx) in pair; inv_order computed cheaply via argsort again or helper.
  auto pair = std::make_unique<MlxArrayPair>();
  pair->first = std::make_unique<MlxArray>(std::move(sorted_x));
  pair->second = std::make_unique<MlxArray>(std::move(sorted_idx));
  (void)inv_order;
  return pair;
}

std::unique_ptr<MlxArray> op_moe_unsort_output(
    const MlxArray& sorted_y,
    const MlxArray& original_indices,
    std::int32_t batch,
    std::int32_t seq_len) {
  int k = original_indices.inner.shape(-1);
  int hidden = sorted_y.inner.shape(-1);
  mx::array flat_idx = mx::reshape(original_indices.inner, {-1});
  mx::array order = mx::argsort(flat_idx);
  mx::array inv_order = mx::argsort(order);
  mx::array unsorted = mx::take(mx::squeeze(sorted_y.inner, -2), inv_order, 0);
  return std::make_unique<MlxArray>(mx::reshape(unsorted, {batch, seq_len, k, hidden}));
}

namespace {

mx::array run_zero_v_delta_active(
    const mx::array& k,
    const mx::array& g,
    const mx::array& beta,
    const std::vector<int>& v_idx_vec) {
  int batch = k.shape(0);
  int seq_len = k.shape(1);
  int dk = k.shape(3);
  int hv = g.shape(2);
  int n_act = static_cast<int>(v_idx_vec.size());
  // Run MLX's packed Metal fast path at native (Hk, Hv) (35x-62x faster than non-multiple-of-16
  // sliced head counts on Apple Silicon), then gather only active long-memory head transitions.
  mx::array q_zero = mx::zeros_like(k);
  mx::array v_zero = mx::zeros({batch, seq_len, hv, dk}, k.dtype());
  mx::array eye = mx::contiguous(mx::broadcast_to(
      mx::reshape(mx::eye(dk, mx::float32), {1, 1, dk, dk}), {batch, hv, dk, dk}));
  auto res = mx::fast::gated_delta_update(q_zero, k, v_zero, g, beta, eye);
  mx::array m_all = mx::astype(res.at(1), mx::float32);
  mx::array v_idx(v_idx_vec.data(), mx::Shape{n_act}, mx::int32);
  return mx::take(m_all, v_idx, 1);
}

mx::array compute_u_all_f32(
    const mx::array& s_start,
    const mx::array& s_end,
    const mx::array& m_active,
    const std::vector<int>& v_idx_vec) {
  mx::array s_start_f32 = mx::astype(s_start, mx::float32);
  mx::array s_end_f32 = mx::astype(s_end, mx::float32);
  int n_act = static_cast<int>(v_idx_vec.size());
  if (n_act == 0) {
    return s_end_f32;
  }
  mx::array v_idx(v_idx_vec.data(), mx::Shape{n_act}, mx::int32);
  mx::array s_start_act = mx::take(s_start_f32, v_idx, 1);
  mx::array propagated = mx::matmul(s_start_act, m_active);
  mx::array base_t = mx::transpose(s_end_f32, {1, 0, 2, 3});
  mx::array upd_t = mx::expand_dims(mx::transpose(mx::negative(propagated), {1, 0, 2, 3}), 1);
  return mx::transpose(mx::scatter_add(base_t, v_idx, upd_t, 0), {1, 0, 2, 3});
}

}  // namespace

std::unique_ptr<MlxArray> op_gdn_gamma_tensor(const MlxArray& g) {
  mx::array clamped = mx::maximum(mx::astype(g.inner, mx::float32), mx::array(1e-30f));
  mx::array log_sum = mx::sum(mx::log(clamped), 1, false);
  return std::make_unique<MlxArray>(mx::reshape(mx::exp(log_sum), {-1}));
}

rust::Vec<float> op_gdn_chunk_gamma(const MlxArray& g) {
  auto gamma = op_gdn_gamma_tensor(g);
  mx::eval(std::vector<mx::array>{gamma->inner});
  const float* ptr = gamma->inner.data<float>();
  rust::Vec<float> out;
  out.reserve(gamma->inner.size());
  for (std::size_t i = 0; i < gamma->inner.size(); ++i) {
    out.push_back(ptr[i]);
  }
  return out;
}

std::unique_ptr<MlxArray> op_cast_bf16(const MlxArray& x) {
  return std::make_unique<MlxArray>(mx::astype(x.inner, mx::bfloat16));
}

std::unique_ptr<MlxEvalList> eval_list_new() {
  return std::make_unique<MlxEvalList>();
}

void eval_list_push(MlxEvalList& list, const MlxArray& arr) {
  list.items.push_back(arr.inner);
}

void eval_list_run(MlxEvalList& list) {
  if (!list.items.empty()) {
    mx::eval(list.items);
    list.items.clear();
  }
}

std::unique_ptr<MlxArrayPair> op_gdn_extract_affine_active(
    const MlxArray& k,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& s_start,
    const MlxArray& s_end,
    rust::Slice<const std::int32_t> active_v_heads,
    bool store_bf16) {
  int batch = k.inner.shape(0);
  int dk = k.inner.shape(3);
  mx::Dtype out_dt = store_bf16 ? mx::bfloat16 : mx::float32;
  auto pair = std::make_unique<MlxArrayPair>();
  if (active_v_heads.empty()) {
    pair->first = std::make_unique<MlxArray>(mx::zeros({batch, 0, dk, dk}, out_dt));
    pair->second = std::make_unique<MlxArray>(mx::astype(s_end.inner, out_dt));
    return pair;
  }
  std::vector<int> v_idx_vec(active_v_heads.begin(), active_v_heads.end());
  mx::array m_f32 = run_zero_v_delta_active(k.inner, g.inner, beta.inner, v_idx_vec);
  mx::array u_f32 = compute_u_all_f32(s_start.inner, s_end.inner, m_f32, v_idx_vec);
  pair->first = std::make_unique<MlxArray>(store_bf16 ? mx::astype(m_f32, mx::bfloat16) : std::move(m_f32));
  pair->second = std::make_unique<MlxArray>(store_bf16 ? mx::astype(u_f32, mx::bfloat16) : std::move(u_f32));
  return pair;
}

std::unique_ptr<MlxArrayPair> op_gdn_extract_full_from_body(
    const MlxArray& k_seam,
    const MlxArray& g_seam,
    const MlxArray& beta_seam,
    const MlxArray& m_body,
    const MlxArray& s_start,
    const MlxArray& s_end,
    rust::Slice<const std::int32_t> active_body_heads,
    rust::Slice<const std::int32_t> active_full_heads,
    bool store_bf16) {
  int batch = k_seam.inner.shape(0);
  int dk = k_seam.inner.shape(3);
  mx::Dtype out_dt = store_bf16 ? mx::bfloat16 : mx::float32;
  auto pair = std::make_unique<MlxArrayPair>();
  if (active_full_heads.empty()) {
    pair->first = std::make_unique<MlxArray>(mx::zeros({batch, 0, dk, dk}, out_dt));
    pair->second = std::make_unique<MlxArray>(mx::astype(s_end.inner, out_dt));
    return pair;
  }
  std::vector<int> full_vec(active_full_heads.begin(), active_full_heads.end());
  std::vector<int> pos_in_body;
  pos_in_body.reserve(full_vec.size());
  for (int vh : full_vec) {
    int found = -1;
    for (std::size_t j = 0; j < active_body_heads.size(); ++j) {
      if (active_body_heads[j] == vh) {
        found = static_cast<int>(j);
        break;
      }
    }
    if (found < 0) {
      throw std::runtime_error("active_full_heads must be a subset of active_body_heads");
    }
    pos_in_body.push_back(found);
  }
  mx::array m_seam_f32 = run_zero_v_delta_active(k_seam.inner, g_seam.inner, beta_seam.inner, full_vec);
  mx::array pos_arr(pos_in_body.data(), mx::Shape{static_cast<int>(pos_in_body.size())}, mx::int32);
  mx::array m_body_sub = mx::take(mx::astype(m_body.inner, mx::float32), pos_arr, 1);
  mx::array m_full_f32 = mx::matmul(m_seam_f32, m_body_sub);
  mx::array u_full_f32 = compute_u_all_f32(s_start.inner, s_end.inner, m_full_f32, full_vec);
  pair->first = std::make_unique<MlxArray>(store_bf16 ? mx::astype(m_full_f32, mx::bfloat16) : std::move(m_full_f32));
  pair->second = std::make_unique<MlxArray>(store_bf16 ? mx::astype(u_full_f32, mx::bfloat16) : std::move(u_full_f32));
  return pair;
}

std::unique_ptr<MlxArray> op_gdn_compose_affine_active(
    const MlxArray& s_in,
    const MlxArray& m_active,
    const MlxArray& u_all,
    rust::Slice<const std::int32_t> active_v_heads) {
  int n_act = static_cast<int>(active_v_heads.size());
  mx::array u_f32 = mx::astype(u_all.inner, mx::float32);
  if (n_act == 0) {
    return std::make_unique<MlxArray>(std::move(u_f32));
  }
  std::vector<int> v_idx_vec(active_v_heads.begin(), active_v_heads.end());
  mx::array v_idx(v_idx_vec.data(), mx::Shape{n_act}, mx::int32);

  mx::array s_in_act = mx::take(mx::astype(s_in.inner, mx::float32), v_idx, 1);
  mx::array delta = mx::matmul(s_in_act, mx::astype(m_active.inner, mx::float32));
  mx::array base_t = mx::transpose(u_f32, {1, 0, 2, 3});
  mx::array upd_t = mx::expand_dims(mx::transpose(delta, {1, 0, 2, 3}), 1);
  mx::array out = mx::transpose(mx::scatter_add(base_t, v_idx, upd_t, 0), {1, 0, 2, 3});
  return std::make_unique<MlxArray>(std::move(out));
}

std::unique_ptr<MlxArray> op_rel_l2_diff_tensor(const MlxArray& approx, const MlxArray& reference) {
  mx::array a = mx::astype(approx.inner, mx::float32);
  mx::array r = mx::astype(reference.inner, mx::float32);
  mx::array num = mx::sqrt(mx::sum(mx::square(mx::subtract(a, r))));
  mx::array den = mx::add(mx::sqrt(mx::sum(mx::square(r))), mx::array(1e-8f));
  return std::make_unique<MlxArray>(mx::reshape(mx::divide(num, den), {1}));
}

float op_rel_l2_diff(const MlxArray& approx, const MlxArray& reference) {
  auto ratio = op_rel_l2_diff_tensor(approx, reference);
  mx::eval(std::vector<mx::array>{ratio->inner});
  return ratio->inner.data<float>()[0];
}

double op_kl_divergence_last_token(const MlxArray& approx_logits, const MlxArray& ref_logits) {
  std::size_t nd = ref_logits.inner.ndim();
  mx::Shape start(nd, 0);
  mx::Shape stop = ref_logits.inner.shape();
  if (nd >= 2) {
    start[nd - 2] = stop[nd - 2] - 1;
  }
  mx::array ref_v = mx::reshape(mx::astype(mx::slice(ref_logits.inner, start, stop), mx::float32), {-1});
  mx::Shape a_start(approx_logits.inner.ndim(), 0);
  mx::Shape a_stop = approx_logits.inner.shape();
  if (approx_logits.inner.ndim() >= 2) {
    a_start[approx_logits.inner.ndim() - 2] = a_stop[approx_logits.inner.ndim() - 2] - 1;
  }
  mx::array app_v = mx::reshape(mx::astype(mx::slice(approx_logits.inner, a_start, a_stop), mx::float32), {-1});

  mx::array log_p = mx::subtract(ref_v, mx::logsumexp(ref_v, 0, true));
  mx::array log_q = mx::subtract(app_v, mx::logsumexp(app_v, 0, true));
  mx::array kl = mx::sum(mx::multiply(mx::exp(log_p), mx::subtract(log_p, log_q)));
  mx::eval(std::vector<mx::array>{kl});
  return static_cast<double>(kl.item<float>());
}

}  // namespace oxil::bridge
