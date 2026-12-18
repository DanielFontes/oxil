#pragma once

#include <cstdint>
#include <memory>

#include "bridge.hpp"

namespace oxil::bridge {

// Phase 3.3A: Per-row symmetric INT8 quantization (int8 + fp16 scale) and deduplicated GDN compose.
std::unique_ptr<MlxArrayPair> op_quantize_per_row_int8(const MlxArray& x);
std::unique_ptr<MlxArray> op_dequantize_per_row_int8(const MlxArray& q, const MlxArray& scales);
std::unique_ptr<MlxArray> op_gdn_slice_heads_bf16(
    const MlxArray& tensor_4d,
    rust::Slice<const std::int32_t> active_v_heads);
std::unique_ptr<MlxArray> op_gdn_compose_affine_dedup(
    const MlxArray& s_in,
    const MlxArray& s_end_bf16,
    const MlxArray& m_active_bf16,
    const MlxArray& u_active_bf16,
    rust::Slice<const std::int32_t> active_v_heads);
std::unique_ptr<MlxArray> op_gdn_zero_v_transition(
    const MlxArray& k,
    const MlxArray& g,
    const MlxArray& beta,
    rust::Slice<const std::int32_t> active_v_heads,
    const MlxArray& m_prev,
    bool has_prev,
    rust::Slice<const std::int32_t> prev_pos);

// Phase 3.3B: Block-H64 TurboQuant 4-bit KV (4.25 bits/dim) + Hadamard-domain Metal attention.
std::unique_ptr<MlxArrayPair> op_tq4_pack(const MlxArray& x, std::int32_t block_offset);
std::unique_ptr<MlxArrayPair> op_tq4_rerotate_assemble(
    const MlxArray& k_rope_i8,
    const MlxArray& k_rope_scales,
    const MlxArray& k_nope_codes,
    const MlxArray& k_nope_scales,
    std::int32_t offset,
    float rope_theta);
std::unique_ptr<MlxArray> op_tq4_unpack(
    const MlxArray& codes,
    const MlxArray& scales,
    std::int32_t block_offset,
    bool out_bf16);
std::unique_ptr<MlxArray> op_qsa_tq4_attention(
    const MlxArray& queries,
    const MlxArray& k_codes_buf,
    const MlxArray& k_scales_buf,
    const MlxArray& v_codes_buf,
    const MlxArray& v_scales_buf,
    const MlxArray& top_blocks,
    bool has_sparse,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    float scale);
std::unique_ptr<MlxArray> op_qsa_tq4_attention_tree(
    const MlxArray& queries,
    const MlxArray& k_codes_buf,
    const MlxArray& k_scales_buf,
    const MlxArray& v_codes_buf,
    const MlxArray& v_scales_buf,
    const MlxArray& top_blocks,
    bool has_sparse,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    float scale,
    std::int32_t trunk_len,
    std::int32_t fork_idx);

// Phase 3.4B/3.4C: Single-row embedding slice/dequantize & 1-launch QSA decode/capture prep/gate.
struct QsaDecodePrepOut {
  std::unique_ptr<MlxArray> queries;
  std::unique_ptr<MlxArray> keys;
  std::unique_ptr<MlxArray> values;
  std::unique_ptr<MlxArray> q_idx_rot;
  std::unique_ptr<MlxArray> raw_k_idx;
  std::unique_ptr<MlxArray> pre_rope_k;
};

std::unique_ptr<MlxArray> op_quantized_embedding_single_row(
    std::int32_t row_idx,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode);
std::unique_ptr<MlxArray> op_dequantize_affine(
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode);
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
    bool emit_pre_rope);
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
    std::int32_t fork_idx);
std::unique_ptr<MlxArray> op_qsa_decode_gate(
    const MlxArray& attn,
    const MlxArray& fused,
    std::int32_t num_heads,
    std::int32_t head_dim);
std::unique_ptr<MlxArray> qsa_prep_take_q(QsaDecodePrepOut& out);
std::unique_ptr<MlxArray> qsa_prep_take_k(QsaDecodePrepOut& out);
std::unique_ptr<MlxArray> qsa_prep_take_v(QsaDecodePrepOut& out);
std::unique_ptr<MlxArray> qsa_prep_take_q_idx(QsaDecodePrepOut& out);
std::unique_ptr<MlxArray> qsa_prep_take_k_idx(QsaDecodePrepOut& out);
std::unique_ptr<MlxArray> qsa_prep_take_pre_rope_k(QsaDecodePrepOut& out);

// Milestone 4A.1: Incremental aligned block pooling for O(1) 4-token raw_index_tail ring buffer.
std::unique_ptr<MlxArray> op_qsa_pool_aligned_blocks(
    const MlxArray& aligned_raw_keys,
    const MlxArray& k_layernorm,
    std::int32_t block_offset,
    std::int32_t compress_ratio,
    std::int32_t rope_dims,
    float rope_theta,
    float eps);

// Milestone 4A.2: 2-level GPU RoPE-aware admissible Quest-QSA top-K selector up to 1M tokens.
std::unique_ptr<MlxArray> op_qsa_build_quest_pages(
    const MlxArray& pooled_keys_buf,
    std::int32_t start_page,
    std::int32_t end_page,
    std::int32_t page_blocks);
std::unique_ptr<MlxArray> op_qsa_select_topk_quest(
    const MlxArray& q_rot,
    const MlxArray& pooled_keys_buf,
    const MlxArray& page_bounds_buf,
    std::int32_t valid_blocks,
    std::int32_t valid_pages,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    std::int32_t block_topk,
    std::int32_t page_blocks,
    std::int32_t page_topk);
std::unique_ptr<MlxArray> op_qsa_select_topk_quest_prefill(
    const MlxArray& q_rot,
    const MlxArray& pooled_keys_buf,
    const MlxArray& page_bounds_buf,
    std::int32_t valid_blocks,
    std::int32_t valid_pages,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    std::int32_t block_topk,
    std::int32_t page_blocks,
    std::int32_t page_topk);

// Milestone 4C.1: GQA=8 simdgroup_matrix MMA tiled sparse prefill for TQ4 (D=256, compress=4).
std::unique_ptr<MlxArray> op_qsa_tq4_attention_mma(
    const MlxArray& queries,
    const MlxArray& k_codes_buf,
    const MlxArray& k_scales_buf,
    const MlxArray& v_codes_buf,
    const MlxArray& v_scales_buf,
    const MlxArray& top_blocks,
    bool has_sparse,
    std::int32_t past_len,
    float scale);
std::unique_ptr<MlxArray> op_qsa_tq4_attention_mma_tree(
    const MlxArray& queries,
    const MlxArray& k_codes_buf,
    const MlxArray& k_scales_buf,
    const MlxArray& v_codes_buf,
    const MlxArray& v_scales_buf,
    const MlxArray& top_blocks,
    bool has_sparse,
    std::int32_t past_len,
    float scale,
    std::int32_t trunk_len,
    std::int32_t fork_idx);

// Milestone 4B: Zero-copy libmlx safetensors writer & streaming single-pass export for NVMe SSD.
struct SafetensorsExport {
  std::vector<mlx::core::array> arrays;
  std::vector<std::uint64_t> ptrs;
  std::vector<std::uint64_t> nbytes;
  std::string header_json;
};

std::unique_ptr<SafetensorsMap> safetensors_map_new();
void safetensors_map_insert(SafetensorsMap& map, rust::Str key, const MlxArray& arr);
void save_safetensors_file(rust::Str path, const SafetensorsMap& map);
std::unique_ptr<SafetensorsExport> safetensors_prepare_export(SafetensorsMap& map);
rust::String safetensors_export_header(const SafetensorsExport& exp);
std::size_t safetensors_export_count(const SafetensorsExport& exp);
std::uint64_t safetensors_export_ptr(const SafetensorsExport& exp, std::size_t idx);
std::uint64_t safetensors_export_nbytes(const SafetensorsExport& exp, std::size_t idx);

// Milestone 4C.2: Batched argmax across sequence positions [1, L, vocab] in one GPU sync.
rust::Vec<std::int32_t> op_argmax_tokens(const MlxArray& logits);

// Low-level cold prefill Metal fusions (100% lossless bit-exact).
struct MoeSortOut {
  std::unique_ptr<MlxArray> sorted_x;
  std::unique_ptr<MlxArray> sorted_idx;
  std::unique_ptr<MlxArray> inv_order;
  std::unique_ptr<MlxArray> scores;
};

struct GdnDecodePrepOut;

std::unique_ptr<MoeSortOut> op_moe_sort_tokens_with_inv(
    const MlxArray& x,
    const MlxArray& indices);
std::unique_ptr<MoeSortOut> op_moe_route_and_sort_small(
    const MlxArray& x,
    const MlxArray& router_logits,
    std::int32_t top_k);
std::unique_ptr<MlxArray> moe_sort_take_x(MoeSortOut& out);
std::unique_ptr<MlxArray> moe_sort_take_idx(MoeSortOut& out);
std::unique_ptr<MlxArray> moe_sort_take_inv(MoeSortOut& out);
std::unique_ptr<MlxArray> moe_sort_take_scores(MoeSortOut& out);
std::unique_ptr<MlxArray> op_moe_unsort_combine_prefill(
    const MlxArray& sorted_y,
    const MlxArray& inv_order,
    const MlxArray& scores,
    const MlxArray& shared_out,
    const MlxArray& shared_gate_logit);
std::unique_ptr<MlxArrayPair> op_hc_inject_and_norm(
    const MlxArray& hyper_in,
    const MlxArray& branch,
    const MlxArray& inj,
    const MlxArray& hc_norm,
    float eps);
std::unique_ptr<GdnDecodePrepOut> op_gdn_prefill_prep_tree(
    const MlxArray& conv_state,
    const MlxArray& fused_qkvzba,
    const MlxArray& conv_weight,
    const MlxArray& a_log,
    const MlxArray& dt_bias,
    std::int32_t num_k_heads,
    std::int32_t num_v_heads,
    std::int32_t head_dim,
    std::int32_t z_dim,
    std::int32_t trunk_len,
    std::int32_t fork_idx);
std::unique_ptr<GdnDecodePrepOut> op_gdn_prefill_prep(
    const MlxArray& conv_state,
    const MlxArray& fused_qkvzba,
    const MlxArray& conv_weight,
    const MlxArray& a_log,
    const MlxArray& dt_bias,
    std::int32_t num_k_heads,
    std::int32_t num_v_heads,
    std::int32_t head_dim,
    std::int32_t z_dim);

// Axis 3 internal fast Metal helpers (defined in kernels_qsa_pool.cpp).
mlx::core::array qsa_pool_aligned_metal_fast(
    const mlx::core::array& slice_k,
    const mlx::core::array& k_layernorm,
    std::int32_t block_offset,
    std::int32_t compress_ratio,
    float rope_theta,
    float eps);
mlx::core::array qsa_build_quest_pages_metal_fast(
    const mlx::core::array& pooled_keys_buf,
    std::int32_t start_page,
    std::int32_t end_page,
    std::int32_t page_blocks);

// Milestone 6 (Opt #4): Fused L=2 GDN verify emitting `(output, S_1, S_2)` for zero-replay rollback.
struct GdnVerifyL2Out {
  std::unique_ptr<MlxArray> output;
  std::unique_ptr<MlxArray> state_after_1;
  std::unique_ptr<MlxArray> state_after_2;
};

std::unique_ptr<GdnVerifyL2Out> op_gdn_verify_l2_with_s1(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& initial_state,
    bool has_state);
std::unique_ptr<MlxArrayPair> op_gdn_verify_multi(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& initial_state,
    bool has_state,
    std::int32_t steps);
std::unique_ptr<MlxArrayPair> op_gdn_verify_multi_tree(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& initial_state,
    bool has_state,
    std::int32_t steps,
    std::int32_t trunk_len,
    std::int32_t fork_idx);
std::unique_ptr<MlxArray> op_gdn_verify_rollback(
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& initial_state,
    bool has_state,
    std::int32_t steps);
std::unique_ptr<MlxArray> gdn_l2_take_output(GdnVerifyL2Out& out);
std::unique_ptr<MlxArray> gdn_l2_take_s1(GdnVerifyL2Out& out);
std::unique_ptr<MlxArray> gdn_l2_take_s2(GdnVerifyL2Out& out);

// Milestone 6 (Opt #1): 2-token shared-weight Q6 affine QMV for MTP k=1 lm_head verify.
std::unique_ptr<MlxArray> op_qmv_q6_l2(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases);
// Exact FP32-accumulating Weight-Outer affine QMV for small batches (`1 <= L <= 8`, `K % 256 == 0`).
std::unique_ptr<MlxArray> op_qmv_small_batch(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    std::int32_t group_size,
    std::int32_t bits);
std::unique_ptr<MlxArray> op_qmv_small_batch_narrow_vocab(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    std::int32_t group_size,
    std::int32_t bits,
    std::int32_t prefix_rows,
    std::int32_t tail_start,
    std::int32_t tail_rows);
std::unique_ptr<MlxArray> op_moe_grouped_l8(
    const MlxArray& x,
    const MlxArray& router_logits,
    const MlxArray& shared_gate_logit,
    const MlxArray& rgu_w, const MlxArray& rgu_s, const MlxArray& rgu_b,
    const MlxArray& rdn_w, const MlxArray& rdn_s, const MlxArray& rdn_b,
    const MlxArray& sgu_w, const MlxArray& sgu_s, const MlxArray& sgu_b,
    const MlxArray& sdn_w, const MlxArray& sdn_s, const MlxArray& sdn_b,
    std::int32_t top_k,
    rust::Slice<const std::int32_t> qspec);
struct HcDecodeOut;
std::unique_ptr<HcDecodeOut> op_hc_decode_fused_l8(
    const MlxArray& hyper_in, const MlxArray& prev_branch, const MlxArray& prev_inj,
    bool has_write, bool emit_updated_hyper, const MlxArray& hc_norm,
    const MlxArray& down_w, const MlxArray& down_s, const MlxArray& down_b,
    const MlxArray& up_w, const MlxArray& up_s, const MlxArray& up_b,
    std::int32_t hidden_size, std::int32_t lowrank_dim, bool has_inject, float eps,
    rust::Slice<const std::int32_t> qspec);

// Milestone 7: 1-launch Metal DFlash2 K-tap grouped causal dynamic convolution.
std::unique_ptr<MlxArray> op_dflash_grouped_conv(
    const MlxArray& x,
    const MlxArray& delta_f32,
    const MlxArray& base_f32,
    std::int32_t taps,
    std::int32_t num_groups,
    std::int32_t group_size);
std::unique_ptr<MlxArray> op_dflash_grouped_conv_packed(
    const MlxArray& x,
    const MlxArray& proj,
    const MlxArray& base_f32,
    const MlxArray& residual,
    bool has_residual,
    std::int32_t side,
    std::int32_t taps,
    std::int32_t num_groups,
    std::int32_t group_size);

// Milestone 7: 3-launch zero-flush GPU DFlash2 Top-16 + bilinear CandidateSelector scorer.
struct DFlashSelectOut {
  std::unique_ptr<MlxArray> cand_ids;
  std::unique_ptr<MlxArray> unary_logits;
  std::unique_ptr<MlxArray> pair_scores;
};

std::unique_ptr<DFlashSelectOut> op_dflash_select_gpu(
    const MlxArray& logits,
    const MlxArray& h_proj,
    const MlxArray& pred_cb,
    const MlxArray& succ_cb,
    std::int32_t anchor_id,
    float out_mult,
    float softcap,
    std::int32_t vocab_prefix,
    std::int32_t vocab_tail_start);
std::unique_ptr<MlxArray> dflash_sel_take_ids(DFlashSelectOut& out);
std::unique_ptr<MlxArray> dflash_sel_take_unary(DFlashSelectOut& out);
std::unique_ptr<MlxArray> dflash_sel_take_pair(DFlashSelectOut& out);
std::unique_ptr<MlxArray> op_dflash_ring_attn(
    const MlxArray& q,
    const MlxArray& ring_k,
    const MlxArray& ring_v,
    const MlxArray& blk_k,
    const MlxArray& blk_v,
    std::int32_t ctx_len,
    float scale,
    bool is_causal);
std::unique_ptr<DFlashSelectOut> op_dflash_qkv_prep(
    const MlxArray& qkv,
    const MlxArray& q_norm,
    const MlxArray& k_norm,
    std::int32_t num_heads,
    std::int32_t num_kv_heads,
    std::int32_t head_dim,
    std::int32_t offset,
    float rope_theta,
    float eps);

// Milestone 8: Multimodal vision primitives (LayerNorm, GELU/tanh-GELU, cos/sin M-RoPE & 2D RoPE).
std::unique_ptr<MlxArray> op_layer_norm(
    const MlxArray& x,
    const MlxArray& weight,
    const MlxArray& bias,
    float eps);
std::unique_ptr<MlxArray> op_gelu(const MlxArray& x, bool approximate_tanh);
std::unique_ptr<MlxArray> op_apply_cos_sin_rope(
    const MlxArray& x,
    const MlxArray& cos,
    const MlxArray& sin);
std::unique_ptr<MlxArray> op_concat_list(const MlxEvalList& list, std::int32_t axis);

// Zero-copy safetensors mmap row reader: constructs an MLX array from raw little-endian bytes.
std::unique_ptr<MlxArray> array_from_raw_bytes(
    rust::Slice<const std::uint8_t> data,
    rust::Slice<const std::int32_t> shape,
    std::int32_t dtype_code);

// Copies raw row bytes from an already-evaluated contiguous 1D/2D MLX array directly from unified
// memory (`data<uint8_t>()`) without submitting any Metal 3 GPU command buffer.
// Returns `RawDType` code (0..4), or -1 if the array is not evaluated/contiguous/supported.
std::int32_t array_append_rows_raw_bytes(
    const MlxArray& table,
    rust::Slice<const std::int32_t> rows,
    rust::Vec<std::uint8_t>& out);

}  // namespace oxil::bridge
