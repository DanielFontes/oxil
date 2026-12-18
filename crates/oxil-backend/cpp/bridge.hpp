#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

#include "mlx/mlx.h"
#include "rust/cxx.h"

namespace oxil::bridge {

struct MlxArray {
  mlx::core::array inner;
  explicit MlxArray(mlx::core::array arr) : inner(std::move(arr)) {}
};

struct MlxArrayPair {
  std::unique_ptr<MlxArray> first;
  std::unique_ptr<MlxArray> second;
};

struct SafetensorsMap {
  std::unordered_map<std::string, mlx::core::array> tensors;
};

struct MlxEvalList {
  std::vector<mlx::core::array> items;
};

// Runtime & memory
rust::String mlx_version();
rust::String mlx_compiled_version();
bool gpu_is_available();
std::uint64_t active_memory_bytes();
std::uint64_t peak_memory_bytes();
void reset_peak_memory();
std::uint64_t recommended_working_set_bytes();
void clear_gpu_cache();
void eval_array(const MlxArray& arr);
void synchronize_default_stream();

// Safetensors zero-copy loader
std::unique_ptr<SafetensorsMap> load_safetensors_file(rust::Str path);
rust::Vec<rust::String> safetensors_keys(const SafetensorsMap& map);
bool safetensors_contains(const SafetensorsMap& map, rust::Str key);
std::unique_ptr<MlxArray> safetensors_take(SafetensorsMap& map, rust::Str key);

// Pair extraction
std::unique_ptr<MlxArray> pair_take_first(MlxArrayPair& pair);
std::unique_ptr<MlxArray> pair_take_second(MlxArrayPair& pair);

// Constructors, host transfer, metadata
std::unique_ptr<MlxArray> array_from_f32(
    rust::Slice<const float> data,
    rust::Slice<const std::int32_t> shape);
std::unique_ptr<MlxArray> array_from_i32(
    rust::Slice<const std::int32_t> data,
    rust::Slice<const std::int32_t> shape);
std::unique_ptr<MlxArray> array_from_i64(
    rust::Slice<const std::int64_t> data,
    rust::Slice<const std::int32_t> shape);
std::unique_ptr<MlxArray> array_zeros_like_dtype(
    rust::Slice<const std::int32_t> shape,
    const MlxArray& dtype_ref);
std::unique_ptr<MlxArray> array_zeros_f32(rust::Slice<const std::int32_t> shape);
std::unique_ptr<MlxArray> array_zeros_dtype(
    rust::Slice<const std::int32_t> shape,
    std::int32_t dtype_code);
std::unique_ptr<MlxArray> array_clone(const MlxArray& arr);
rust::Vec<float> array_to_f32(const MlxArray& arr);
rust::Vec<std::int64_t> array_to_i64(const MlxArray& arr);
rust::Vec<std::int32_t> array_shape(const MlxArray& arr);
std::uint64_t array_nbytes(const MlxArray& arr);

// Shape, cast, indexing
std::unique_ptr<MlxArray> op_reshape(const MlxArray& arr, rust::Slice<const std::int32_t> shape);
std::unique_ptr<MlxArray> op_transpose(const MlxArray& arr, rust::Slice<const std::int32_t> axes);
std::unique_ptr<MlxArray> op_slice(
    const MlxArray& arr,
    rust::Slice<const std::int32_t> start,
    rust::Slice<const std::int32_t> stop);
std::unique_ptr<MlxArray> op_concat2(const MlxArray& a, const MlxArray& b, std::int32_t axis);
std::unique_ptr<MlxArray> op_tile(const MlxArray& arr, rust::Slice<const std::int32_t> reps);
std::unique_ptr<MlxArray> op_expand_dims(const MlxArray& arr, std::int32_t axis);
std::unique_ptr<MlxArray> op_squeeze(const MlxArray& arr, std::int32_t axis);
std::unique_ptr<MlxArray> op_take_axis(
    const MlxArray& arr,
    const MlxArray& indices,
    std::int32_t axis);
std::unique_ptr<MlxArray> op_take_along_axis(
    const MlxArray& arr,
    const MlxArray& indices,
    std::int32_t axis);
std::unique_ptr<MlxArray> op_cast_f32(const MlxArray& arr);
std::unique_ptr<MlxArray> op_cast_like(const MlxArray& arr, const MlxArray& target);
std::unique_ptr<MlxArray> op_scatter_add_rows(
    const MlxArray& base,
    const MlxArray& row_indices,
    const MlxArray& values);

// Elementwise & reductions
std::unique_ptr<MlxArray> op_add(const MlxArray& lhs, const MlxArray& rhs);
std::unique_ptr<MlxArray> op_sub(const MlxArray& lhs, const MlxArray& rhs);
std::unique_ptr<MlxArray> op_mul(const MlxArray& lhs, const MlxArray& rhs);
std::unique_ptr<MlxArray> op_div(const MlxArray& lhs, const MlxArray& rhs);
std::unique_ptr<MlxArray> op_scale(const MlxArray& arr, float scalar);
std::unique_ptr<MlxArray> op_sigmoid(const MlxArray& arr);
std::unique_ptr<MlxArray> op_silu(const MlxArray& arr);
std::unique_ptr<MlxArray> op_sign_sqrt_clamped(const MlxArray& arr, float eps);
std::unique_ptr<MlxArray> op_sum_axis(const MlxArray& arr, std::int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> op_mean_axis(const MlxArray& arr, std::int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> op_softmax(const MlxArray& arr, std::int32_t axis, bool precise);
std::unique_ptr<MlxArray> op_topk_indices(const MlxArray& arr, std::int32_t k);
std::int32_t op_argmax_last_token(const MlxArray& logits);

// Linear, quantized, MoE, Attention, GDN, Conv, RoPE
std::unique_ptr<MlxArray> op_matmul(const MlxArray& lhs, const MlxArray& rhs);
std::unique_ptr<MlxArray> op_linear_dense(const MlxArray& x, const MlxArray& weight);
std::unique_ptr<MlxArray> op_quantized_matmul(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode);
std::unique_ptr<MlxArray> op_quantized_embedding(
    const MlxArray& indices,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode);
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
    bool sorted_indices);
std::unique_ptr<MlxArray> op_gather_mm(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& rhs_indices,
    bool sorted_indices);
std::unique_ptr<MlxArray> op_rms_norm(const MlxArray& input, const MlxArray& weight, float eps);
std::unique_ptr<MlxArray> op_zero_centered_rms_norm(
    const MlxArray& input,
    const MlxArray& weight,
    std::int32_t group_size,
    float eps);
std::unique_ptr<MlxArray> op_rms_norm_gated(
    const MlxArray& input,
    const MlxArray& weight,
    const MlxArray& gate,
    float eps,
    bool use_sigmoid);
std::unique_ptr<MlxArray> op_conv1d(
    const MlxArray& input,
    const MlxArray& weight,
    std::int32_t stride,
    std::int32_t padding,
    std::int32_t dilation,
    std::int32_t groups);
std::unique_ptr<MlxArray> op_rope(
    const MlxArray& input,
    std::int32_t dims,
    float base,
    std::int32_t offset);
std::unique_ptr<MlxArray> op_sdpa(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    bool causal);
std::unique_ptr<MlxArray> op_sdpa_masked(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray& bool_mask);
std::unique_ptr<MlxArrayPair> op_gdn_normalize_qk(const MlxArray& q, const MlxArray& k);
std::unique_ptr<MlxArrayPair> op_gdn_compute_g_beta(
    const MlxArray& a_log,
    const MlxArray& a,
    const MlxArray& b,
    const MlxArray& dt_bias);
std::unique_ptr<MlxArrayPair> op_gated_delta_update(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& initial_state,
    bool has_state);

// QSA sparse indexer, MoE sorting, HYPIC-Qwen4 decay-sparse affine GDN & quality metrics
std::unique_ptr<MlxArray> op_qsa_pool_keys(
    const MlxArray& raw_keys,
    const MlxArray& k_layernorm,
    std::int32_t start_block,
    std::int32_t compress_ratio,
    std::int32_t rope_dims,
    float rope_theta,
    float eps);
std::unique_ptr<MlxArray> op_qsa_build_mask(
    const MlxArray& query,
    const MlxArray& pooled_keys,
    std::int32_t past_len,
    std::int32_t key_len,
    std::int32_t compress_ratio,
    std::int32_t block_topk);
std::unique_ptr<MlxArrayPair> op_moe_sort_tokens(const MlxArray& x, const MlxArray& indices);
std::unique_ptr<MlxArray> op_moe_unsort_output(
    const MlxArray& sorted_y,
    const MlxArray& original_indices,
    std::int32_t batch,
    std::int32_t seq_len);
rust::Vec<float> op_gdn_chunk_gamma(const MlxArray& g);
std::unique_ptr<MlxArray> op_gdn_gamma_tensor(const MlxArray& g);
std::unique_ptr<MlxArray> op_cast_bf16(const MlxArray& x);
std::unique_ptr<MlxEvalList> eval_list_new();
void eval_list_push(MlxEvalList& list, const MlxArray& arr);
void eval_list_run(MlxEvalList& list);
std::unique_ptr<MlxArrayPair> op_gdn_extract_affine_active(
    const MlxArray& k,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& s_start,
    const MlxArray& s_end,
    rust::Slice<const std::int32_t> active_v_heads,
    bool store_bf16);
std::unique_ptr<MlxArrayPair> op_gdn_extract_full_from_body(
    const MlxArray& k_seam,
    const MlxArray& g_seam,
    const MlxArray& beta_seam,
    const MlxArray& m_body,
    const MlxArray& s_start,
    const MlxArray& s_end,
    rust::Slice<const std::int32_t> active_body_heads,
    rust::Slice<const std::int32_t> active_full_heads,
    bool store_bf16);
std::unique_ptr<MlxArray> op_gdn_compose_affine_active(
    const MlxArray& s_in,
    const MlxArray& m_active,
    const MlxArray& u_all,
    rust::Slice<const std::int32_t> active_v_heads);
float op_rel_l2_diff(const MlxArray& approx, const MlxArray& reference);
std::unique_ptr<MlxArray> op_rel_l2_diff_tensor(const MlxArray& approx, const MlxArray& reference);
double op_kl_divergence_last_token(const MlxArray& approx_logits, const MlxArray& ref_logits);
rust::Vec<std::uint64_t> op_logits_tail_pruned(
    const MlxArray& logits, float cutoff_delta, std::int32_t top_k);
rust::Vec<std::uint64_t> op_logits_tail_pruned_per_row(
    const MlxArray& logits,
    rust::Slice<const float> cutoffs,
    rust::Slice<const std::int32_t> top_ks);

}  // namespace oxil::bridge
