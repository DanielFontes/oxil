#pragma once

#include "oxil_types.hpp"

#include <cstdint>

#ifdef __OBJC__
#import "oxil_encoder.hpp"
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

// Host ABI mirror of `UnivAttnParams` (112 B, 16B aligned; matches `univ_attn.hpp` & NAX headers).
struct alignas(16) UnivAttnNaxParams {
  std::uint32_t M = 0u, n_q = 0u, n_kv = 0u, head_dim = 128u;
  std::uint32_t pos_base = 0u, kv_cap = 0u, sliding_window = 0u, is_sliding = 0u;
  std::uint32_t kv_mode = 0u, num_splits = 1u;
  float attn_scale = 0.08838835f;
  std::uint32_t pad0 = 0u;
  std::uint32_t has_attn_gate = 0u, pass_page_begin = 0u, pass_page_end = 0u, pass_flags = 0u;
  std::uint32_t tree_active = 0u;
  std::uint32_t depth_packed[2] = {};
  std::uint32_t tree_mask_packed[8] = {};
  std::uint32_t pad_end = 0u;
};
static_assert(sizeof(UnivAttnNaxParams) == 112u, "UnivAttnNaxParams must be 112B");

// Host ABI mirror of `Q4QsaAttnParams` (96 B, 16B aligned; matches `qwen4_qsa_attn.hpp`).
struct alignas(16) Q4QsaNaxParams {
  std::uint32_t L = 0u, NQ = 0u, NKV = 0u, D = 256u, kv_cap = 0u;
  std::int32_t past_len = 0;
  std::uint32_t is_tree = 0u;
  std::int32_t compress = 4, k_sel = 512, has_sparse = 0, splits = 1;
  float scale = 0.0625f;
  std::uint32_t is_tq4 = 0u, fused_w = 0u, pad0 = 0u, pad1 = 0u;
  std::uint32_t ancestor_mask_packed[8] = {};
};
static_assert(sizeof(Q4QsaNaxParams) == 96u, "Q4QsaNaxParams must be 96B");

// Host ABI mirror of `M5DsaParams` (64 B, 16B aligned; matches `mistral5_dsa.hpp`).
struct alignas(16) M5DsaNaxParams {
  std::uint32_t T = 0u, pos_start = 0u, total_kv = 0u, n_heads = 16u;
  std::uint32_t head_dim = 256u, idx_heads = 4u, idx_dim = 128u, topk = 2048u;
  std::uint32_t kv_mode = 0u, use_sparse = 0u;
  float attn_scale = 0.0625f, idx_w_scale = 0.04419417f, ln_eps = 1e-6f;
  std::uint32_t split_k = 1u, t_off = 0u, t_sub = 0u;
};
static_assert(sizeof(M5DsaNaxParams) == 64u, "M5DsaNaxParams must be 64B");

// Crash-proof < 2 ms boot-time M5+ NAX FlashAttention parity gate (override off via `OXIL_NO_ATTN_NAX=1`).
bool oxil_attn_nax_prefill_ok() noexcept;
bool oxil_attn_nax_decode_ok() noexcept;
bool oxil_attn_nax_run_selftest() noexcept;

// Full Track C2 verification suite (runs on ALL Macs including M1 Max).
bool oxil_metal_verify_track_c_attn();

#ifdef __OBJC__

id<MTLComputePipelineState> get_attn_nax_pso(const char* fn_name, bool q4_act_is_f16 = false);

bool encode_univ_attn_nax_prefill(
    OxilCommandStream& stream,
    const BufRef& q_buf, const BufRef& k_cache, const BufRef& v_cache,
    const BufRef& direct_out, const BufRef& partial_out,
    const BufRef& partial_m, const BufRef& partial_l,
    const BufRef& attn_gate, const UnivAttnNaxParams& params);

bool encode_univ_attn_nax_decode(
    OxilCommandStream& stream,
    const BufRef& q_buf, const BufRef& k_cache, const BufRef& v_cache,
    const BufRef& direct_out, const BufRef& partial_out,
    const BufRef& partial_m, const BufRef& partial_l,
    const BufRef& attn_gate, const UnivAttnNaxParams& params);

bool encode_univ_attn_nax_decode_indirect(
    OxilCommandStream& stream,
    const BufRef& q_buf, const BufRef& direct_out,
    const BufRef& partial_out, const BufRef& partial_m, const BufRef& partial_l,
    const BufRef& lanes_buf, const BufRef& plan_buf, const BufRef& attn_gate,
    std::uint32_t head_dim);

bool encode_qwen4_qsa_attn_nax(
    OxilCommandStream& stream,
    const BufRef& q_buf, const BufRef& k_main, const BufRef& k_scales,
    const BufRef& v_main, const BufRef& v_scales, const BufRef& top_blocks,
    const BufRef& out_direct, const BufRef& part_o, const BufRef& part_m, const BufRef& part_l,
    const BufRef& fused, const Q4QsaNaxParams& params, bool act_is_f16 = false);

bool encode_m5_dsa_attn_nax(
    OxilCommandStream& stream,
    const BufRef& q_in, const BufRef& kv_cache, const BufRef& topk_idx,
    const BufRef& out_bf16, const BufRef& part_o, const BufRef& part_m, const BufRef& part_l,
    const M5DsaNaxParams& params);

#endif

}  // namespace oxil::metal
