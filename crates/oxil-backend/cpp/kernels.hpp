#pragma once

#include <cstdint>
#include <memory>

#include "bridge.hpp"

namespace oxil::bridge {

// Fused Metal pointwise & decode kernels (Phase 3.0)
std::unique_ptr<MlxArray> op_zero_centered_rms_norm_metal(
    const MlxArray& input,
    const MlxArray& weight,
    std::int32_t group_size,
    float eps);
std::unique_ptr<MlxArray> op_rms_norm_gated_metal(
    const MlxArray& input,
    const MlxArray& weight,
    const MlxArray& gate,
    float eps,
    bool use_sigmoid);
std::unique_ptr<MlxArray> op_rms_norm_gated_fused_metal(
    const MlxArray& input,
    const MlxArray& weight,
    const MlxArray& fused,
    std::int32_t z_offset,
    float eps,
    bool use_sigmoid);
std::unique_ptr<MlxArray> op_hc_mix_streams(
    const MlxArray& up,
    const MlxArray& normed,
    std::int32_t hc_count);
std::unique_ptr<MlxArray> op_hc_inject(
    const MlxArray& hyper_input,
    const MlxArray& branch,
    const MlxArray& injection_weights);
std::unique_ptr<MlxArrayPair> op_hc_down_silu_inject(
    const MlxArray& raw_down_inj,
    std::int32_t down_dim,
    std::int32_t hc_count);
std::unique_ptr<MlxArray> op_swiglu_split(const MlxArray& gate_up);

// Move-consuming in-place slice update for zero-copy preallocated KV caches
std::unique_ptr<MlxArray> op_slice_update_inplace(
    MlxArray& src,
    const MlxArray& update,
    rust::Slice<const std::int32_t> start,
    rust::Slice<const std::int32_t> stop);

// Fused 1-launch GDN decode prep (conv1d_4tap + silu + split + qk_l2_norm + g_beta)
struct GdnDecodePrepOut {
  std::unique_ptr<MlxArray> conv_state;
  std::unique_ptr<MlxArray> q_norm;
  std::unique_ptr<MlxArray> k_norm;
  std::unique_ptr<MlxArray> values;
  std::unique_ptr<MlxArray> decay;
  std::unique_ptr<MlxArray> beta;
};

std::unique_ptr<GdnDecodePrepOut> op_gdn_decode_prep(
    const MlxArray& conv_state,
    const MlxArray& fused_qkvzba,
    const MlxArray& conv_weight,
    const MlxArray& a_log,
    const MlxArray& dt_bias,
    std::int32_t num_k_heads,
    std::int32_t num_v_heads,
    std::int32_t head_dim,
    std::int32_t z_dim);
std::unique_ptr<GdnDecodePrepOut> op_gdn_decode_prep_tree(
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
std::unique_ptr<MlxArray> gdn_prep_take_conv(GdnDecodePrepOut& out);
std::unique_ptr<MlxArray> gdn_prep_take_q(GdnDecodePrepOut& out);
std::unique_ptr<MlxArray> gdn_prep_take_k(GdnDecodePrepOut& out);
std::unique_ptr<MlxArray> gdn_prep_take_v(GdnDecodePrepOut& out);
std::unique_ptr<MlxArray> gdn_prep_take_g(GdnDecodePrepOut& out);
std::unique_ptr<MlxArray> gdn_prep_take_beta(GdnDecodePrepOut& out);

// Phase 3.1: 4-launch fused Metal MoE decode (with [:1] one-expert views).
// `qspec` = [top_k, bits_rt, gs_rt, bits_r_gu, gs_r_gu, bits_r_dn, gs_r_dn,
//            bits_s_gu, gs_s_gu, bits_s_dn, gs_s_dn, bits_g, gs_g]
// (`bits` in {2, 3, 4, 5, 6, 8}, or 0 for dense router; `gs` in {32, 64, 128}).
std::unique_ptr<MlxArray> op_moe_decode_fused(
    const MlxArray& x,
    const MlxArray& router_w,
    const MlxArray& router_s,
    const MlxArray& router_b,
    const MlxArray& r_gu_w,
    const MlxArray& r_gu_s,
    const MlxArray& r_gu_b,
    const MlxArray& r_d_w,
    const MlxArray& r_d_s,
    const MlxArray& r_d_b,
    const MlxArray& sh_gu_w,
    const MlxArray& sh_gu_s,
    const MlxArray& sh_gu_b,
    const MlxArray& sh_d_w,
    const MlxArray& sh_d_s,
    const MlxArray& sh_d_b,
    const MlxArray& sh_g_w,
    const MlxArray& sh_g_s,
    const MlxArray& sh_g_b,
    rust::Slice<const std::int32_t> qspec);

// Phase 3.1: 2-launch fused Metal Hyper-Connection decode (with optional folded residual write).
struct HcDecodeOut {
  std::unique_ptr<MlxArray> mixed_input;
  std::unique_ptr<MlxArray> injection_weights;
  std::unique_ptr<MlxArray> updated_hyper;
};

// `qspec` = [bits_down, gs_down, bits_up, gs_up] (`bits` in {2, 3, 4, 5, 6, 8}, `gs` in {32, 64, 128}).
std::unique_ptr<HcDecodeOut> op_hc_decode_fused(
    const MlxArray& hyper_in,
    const MlxArray& prev_branch,
    const MlxArray& prev_inj,
    bool has_write,
    bool emit_updated_hyper,
    const MlxArray& hc_norm,
    const MlxArray& down_w,
    const MlxArray& down_s,
    const MlxArray& down_b,
    const MlxArray& up_w,
    const MlxArray& up_s,
    const MlxArray& up_b,
    std::int32_t hidden_size,
    std::int32_t lowrank_dim,
    bool has_inject,
    float eps,
    rust::Slice<const std::int32_t> qspec);
std::unique_ptr<MlxArray> hc_decode_take_mixed(HcDecodeOut& out);
std::unique_ptr<MlxArray> hc_decode_take_inj(HcDecodeOut& out);
std::unique_ptr<MlxArray> hc_decode_take_hyper(HcDecodeOut& out);

// Affine quantization helper (useful for GPU tests and weight packing).
struct QuantizedTriple {
  std::unique_ptr<MlxArray> weight;
  std::unique_ptr<MlxArray> scales;
  std::unique_ptr<MlxArray> biases;
};

std::unique_ptr<QuantizedTriple> op_quantize_affine(
    const MlxArray& w,
    std::int32_t group_size,
    std::int32_t bits);
std::unique_ptr<MlxArray> qtriple_take_weight(QuantizedTriple& q);
std::unique_ptr<MlxArray> qtriple_take_scales(QuantizedTriple& q);
std::unique_ptr<MlxArray> qtriple_take_biases(QuantizedTriple& q);

// Phase 3.2: True sparse QSA Metal kernels (zero dense bool mask, direct-indexed preallocated KV).
std::unique_ptr<MlxArray> op_qsa_select_topk_blocks(
    const MlxArray& q_rot,
    const MlxArray& pooled_keys_buf,
    std::int32_t valid_blocks,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    std::int32_t block_topk);
std::unique_ptr<MlxArray> op_qsa_sparse_attention(
    const MlxArray& queries,
    const MlxArray& keys_buf,
    const MlxArray& values_buf,
    const MlxArray& top_blocks,
    std::int32_t past_len,
    std::int32_t compress_ratio,
    float scale);

}  // namespace oxil::bridge
