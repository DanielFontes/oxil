#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"
#include "oxil_univ_fusion.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

namespace {

struct DfEmbedParamsHost {
  std::uint32_t anchor_id;
  std::uint32_t mask_id;
  std::uint32_t block_size;
  std::uint32_t H;
  std::uint32_t bits;
  std::uint32_t gs;
  std::uint32_t is_f16;
  std::uint32_t pad;
};

struct DfRmsParamsHost {
  std::uint32_t H;
  float eps;
  std::uint32_t zero_centered;
  std::uint32_t norms_is_f16;
  std::uint32_t rows;
  std::uint32_t skip_rows;
  std::uint32_t emit_prescale;
  std::uint32_t pad0;
};

struct DfConvParamsHost {
  std::uint32_t H;
  std::uint32_t G;
  std::uint32_t GS;
  std::uint32_t TAPS;
  std::uint32_t SIDE;
  std::uint32_t HAS_RES;
  std::uint32_t rows;
  std::uint32_t emit_prescale;
};

struct DfCtxScatterParamsHost {
  std::uint32_t n_kv;
  std::uint32_t n_tok;
  std::uint32_t max_ctx;
  std::uint32_t write_head;
  std::int32_t start_pos;
  float neg_log2_step;
  float eps;
  std::uint32_t norms_is_f16;
};

struct DfQkPrepParamsHost {
  std::uint32_t n_q;
  std::uint32_t n_kv;
  std::uint32_t blk_len;
  std::int32_t offset;
  float neg_log2_step;
  float eps;
  std::uint32_t norms_is_f16;
  std::uint32_t pad0;
};

struct DfRingAttnParamsHost {
  std::uint32_t n_q;
  std::uint32_t n_kv;
  std::uint32_t blk_len;
  std::uint32_t ctx_len;
  std::uint32_t max_ctx;
  std::uint32_t write_head;
  float attn_scale;
  std::uint32_t pad0;
};

struct DfElemParamsHost {
  std::uint32_t rows;
  std::uint32_t cols;
  std::uint32_t mode;
  std::uint32_t emit_prescale;
};

struct DfSelectParamsHost {
  std::uint32_t S;
  std::uint32_t V;
  std::uint32_t R;
  std::uint32_t anchor_id;
  float out_mult;
  float softcap;
  std::uint32_t cb_is_f16;
  std::uint32_t pad0;
};

bool use_dflash_selector(const UnivEngineImpl& eng, std::uint32_t S) {
  if (!eng.dflash.has_selector || eng.vocab_size > 262144u || S == 0u || S > 16u) return false;
  static const bool kDisabled = []() {
    const char* v = std::getenv("OXIL_UNIV_DFLASH_NO_SELECTOR");
    return v != nullptr && (v[0] == '1' || v[0] == 't' || v[0] == 'T');
  }();
  return !kDisabled;
}

void encode_dflash_draft_body(
    UnivEngineImpl& eng,
    UnivSessionSlot& sl,
    std::uint32_t anchor_id,
    std::uint32_t B,
    const BufRef& argmax_shared,
    const UnivJoinedKv* joined = nullptr) {
  const std::uint32_t S = B - 1u;
  const std::uint32_t H = eng.dflash.hidden_size;
  const std::uint32_t I = eng.dflash.inter_size;
  const std::uint32_t NQ = eng.dflash.n_q;
  const std::uint32_t NKV = eng.dflash.n_kv;
  const std::uint32_t G = H / std::max(eng.dflash.conv_group_size, 1u);
  const float neg_log2_step =
      static_cast<float>(-2.0 * std::log2(static_cast<double>(eng.dflash.rope_theta)) / 128.0);
  const float df_attn_scale = 1.0f / std::sqrt(128.0f);

  const bool fuse_prescale = !OxilContext::instance().caps().has_metal32_bfloat && (B > 2u);
  const std::uint32_t b_pad = (B + 7u) & ~7u;
  const std::uint32_t dispatch_b = fuse_prescale ? b_pad : B;

  const BufRef hidden_a = eng.arena->alloc_scratch(std::uint64_t(B) * H * 2ULL);
  const BufRef hidden_b = eng.arena->alloc_scratch(std::uint64_t(B) * H * 2ULL);
  const BufRef x_norm = eng.arena->alloc_scratch(std::uint64_t(B) * H * 2ULL);
  const BufRef x_conv = eng.arena->alloc_scratch(std::uint64_t(B) * H * 2ULL);
  const BufRef conv_proj = eng.arena->alloc_scratch(
      std::uint64_t(B) * std::uint64_t(2u * eng.dflash.conv_taps * G) * 2ULL);
  const BufRef q_buf = eng.arena->alloc_scratch(std::uint64_t(B) * NQ * 128ULL * 2ULL);
  const auto tail = [B](BufRef buf, unsigned cols) {
    const auto bytes = std::uint64_t(B) * cols * 2;
    return BufRef{buf.mtl_buf, buf.offset + buf.nbytes - bytes, bytes};
  };
  const BufRef k_buf = joined ? tail(joined->k, NKV * 128u)
      : eng.arena->alloc_scratch(std::uint64_t(B) * NKV * 128ULL * 2ULL);
  const BufRef v_buf = joined ? tail(joined->v, NKV * 128u)
      : eng.arena->alloc_scratch(std::uint64_t(B) * NKV * 128ULL * 2ULL);
  const BufRef attn_out = eng.arena->alloc_scratch(std::uint64_t(B) * NQ * 128ULL * 2ULL);
  const BufRef proj_out = eng.arena->alloc_scratch(std::uint64_t(B) * H * 2ULL);
  const BufRef mlp_gate = eng.arena->alloc_scratch(std::uint64_t(B) * I * 2ULL);
  const BufRef mlp_up = eng.arena->alloc_scratch(std::uint64_t(B) * I * 2ULL);

  BufRef x_mma = x_norm;
  BufRef x_unscale = x_norm;
  if (fuse_prescale) {
    const std::uint64_t max_k = std::max(
        std::uint64_t(H), std::max(std::uint64_t(NQ) * 128ULL, std::uint64_t(I)));
    x_mma = eng.arena->alloc_scratch(static_cast<std::uint64_t>(b_pad) * max_k * 2ULL);
    x_unscale = eng.arena->alloc_scratch(static_cast<std::uint64_t>(b_pad) * 4ULL);
  }
  const BufRef* px_ptr = fuse_prescale ? &x_mma : nullptr;
  const BufRef* pu_ptr = fuse_prescale ? &x_unscale : nullptr;

  // 1. Embed `[anchor_id, mask_token_id * (B-1)]` using target's raw embed_tokens.
  {
    DfEmbedParamsHost ep{
        anchor_id, eng.dflash.mask_token_id, B, H,
        eng.embed_tokens.bits, eng.embed_tokens.gs,
        eng.embed_tokens.is_f16 ? 1u : 0u, 0u};
    eng.stream->set_pipeline(eng.psos.df_embed);
    eng.stream->set_buffer(eng.embed_tokens.w, 0);
    eng.stream->set_buffer(eng.embed_tokens.bits > 0u ? eng.embed_tokens.s : eng.embed_tokens.w, 1);
    eng.stream->set_buffer(eng.embed_tokens.bits > 0u ? eng.embed_tokens.b : eng.embed_tokens.w, 2);
    eng.stream->set_buffer(hidden_a, 3);
    eng.stream->set_bytes(&ep, sizeof(ep), 4);
    eng.stream->dispatch(MTLSizeMake(1, B, 1), MTLSizeMake(256, 1, 1));
    eng.stream->barrier();
  }

  BufRef cur_h = hidden_a;
  BufRef next_h = hidden_b;

  for (std::uint32_t li = 0u; li < eng.dflash.num_layers; ++li) {
    const auto& ly = eng.dflash.layers[li];
    const BufRef qkv_in = joined ? tail(joined->hidden, H) : (ly.has_attn_conv ? x_conv : x_norm);

    // 2a. input_layernorm (fused emit_prescale on M1/M2 -> zero extra prescale dispatch!)
    {
      DfRmsParamsHost rp{
          H, eng.dflash.rms_eps, 0u, ly.input_norm.is_f16 ? 1u : 0u, B, 0u,
          fuse_prescale ? 1u : 0u, 0u};
      eng.stream->set_pipeline(eng.psos.df_rmsnorm);
      eng.stream->set_buffer(cur_h, 0);
      eng.stream->set_buffer(ly.input_norm.buf, 1);
      eng.stream->set_buffer(ly.has_attn_conv ? x_norm : qkv_in, 2);
      eng.stream->set_buffer(x_mma, 3);
      eng.stream->set_buffer(x_unscale, 4);
      eng.stream->set_bytes(&rp, sizeof(rp), 5);
      eng.stream->dispatch(MTLSizeMake(1, dispatch_b, 1), MTLSizeMake(256, 1, 1));
      eng.stream->barrier();
    }

    if (ly.has_attn_conv) {
      encode_univ_linear(*eng.stream, *eng.arena, x_norm, ly.attn_conv_proj, conv_proj, B, px_ptr, pu_ptr);
      eng.stream->barrier();
      DfConvParamsHost cp{
          H, G, eng.dflash.conv_group_size, eng.dflash.conv_taps, 0u, 0u, B,
          fuse_prescale ? 1u : 0u};
      eng.stream->set_pipeline(eng.psos.df_conv);
      eng.stream->set_buffer(x_norm, 0);
      eng.stream->set_buffer(conv_proj, 1);
      eng.stream->set_buffer(OxilArena::wrap(ly.attn_conv_base_s0, 0, ly.attn_conv_base_s0.length), 2);
      eng.stream->set_buffer(x_norm, 3);
      eng.stream->set_buffer(qkv_in, 4);
      eng.stream->set_buffer(x_mma, 5);
      eng.stream->set_buffer(x_unscale, 6);
      eng.stream->set_bytes(&cp, sizeof(cp), 7);
      eng.stream->dispatch(MTLSizeMake(1, dispatch_b, 1), MTLSizeMake(256, 1, 1));
      eng.stream->barrier();
    }

    // 2b. Q, K, V truly concurrent using fused prescaled input!
    if (joined) {
      encode_univ_linear(*eng.stream, *eng.arena, qkv_in, ly.q_proj, q_buf, B, px_ptr, pu_ptr);
      encode_joined_kv(eng, sl, *joined, li, B, neg_log2_step);
    } else {
      encode_univ_group(eng, qkv_in, B, px_ptr, pu_ptr, {
          {ly.q_proj, q_buf}, {ly.k_proj, k_buf}, {ly.v_proj, v_buf}});
    }
    eng.stream->barrier();

    // 2c. Q/K RMSNorm + split-half RoPE at offset = sl.kv_pos
    {
      DfQkPrepParamsHost qp{
          NQ, NKV, B, static_cast<std::int32_t>(sl.kv_pos), neg_log2_step,
          eng.dflash.rms_eps, ly.q_norm.is_f16 ? 1u : 0u, 0u};
      eng.stream->set_pipeline(eng.psos.df_qk_prep);
      eng.stream->set_buffer(q_buf, 0);
      eng.stream->set_buffer(k_buf, 1);
      eng.stream->set_buffer(ly.q_norm.buf, 2);
      eng.stream->set_buffer(ly.k_norm.buf, 3);
      eng.stream->set_bytes(&qp, sizeof(qp), 4);
      eng.stream->dispatch(MTLSizeMake(1, NQ + NKV, B), MTLSizeMake(32, 1, 1));
      eng.stream->barrier();
    }

    // 2d. Non-causal DFlash-2 Ring + Block Attention (16x-less-DRAM MMA path when B*GQA >= 8!)
    {
      DfRingAttnParamsHost ap{
          NQ, NKV, B, sl.df_ctx_len, eng.dflash.max_ctx, sl.df_write_head,
          df_attn_scale, 0u};
      const std::uint32_t df_gqa = std::max(1u, NQ / std::max(1u, NKV));
      const bool use_df_mma = (B * df_gqa >= 8u) && (eng.psos.df_ring_attn_mma != nil);
      eng.stream->set_pipeline(use_df_mma ? eng.psos.df_ring_attn_mma : eng.psos.df_ring_attn);
      eng.stream->set_buffer(q_buf, 0);
      eng.stream->set_buffer(OxilArena::wrap(sl.df_ring_k[li], 0, sl.df_ring_k[li].length), 1);
      eng.stream->set_buffer(OxilArena::wrap(sl.df_ring_v[li], 0, sl.df_ring_v[li].length), 2);
      eng.stream->set_buffer(k_buf, 3);
      eng.stream->set_buffer(v_buf, 4);
      eng.stream->set_buffer(attn_out, 5);
      eng.stream->set_bytes(&ap, sizeof(ap), 6);
      if (use_df_mma) {
        eng.stream->dispatch(MTLSizeMake(1, (B * df_gqa + 15u) / 16u, NKV), MTLSizeMake(128, 1, 1));
      } else {
        eng.stream->dispatch(MTLSizeMake(1, NQ, B), MTLSizeMake(128, 1, 1));
      }
      eng.stream->barrier();
    }

    // 2e. o_proj + post-attention grouped conv (side=1 + residual) OR plain residual add
    if (fuse_prescale) {
      encode_prescale_x(*eng.stream, attn_out, x_mma, x_unscale, B, NQ * 128u, false);
      eng.stream->barrier();
    }
    encode_univ_linear(*eng.stream, *eng.arena, attn_out, ly.o_proj, proj_out, B, px_ptr, pu_ptr);
    eng.stream->barrier();
    if (ly.has_attn_conv) {
      DfConvParamsHost cp{H, G, eng.dflash.conv_group_size, eng.dflash.conv_taps, 1u, 1u, B, 0u};
      eng.stream->set_pipeline(eng.psos.df_conv);
      eng.stream->set_buffer(proj_out, 0);
      eng.stream->set_buffer(conv_proj, 1);
      eng.stream->set_buffer(OxilArena::wrap(ly.attn_conv_base_s1, 0, ly.attn_conv_base_s1.length), 2);
      eng.stream->set_buffer(cur_h, 3);
      eng.stream->set_buffer(next_h, 4);
      eng.stream->set_buffer(next_h, 5);
      eng.stream->set_buffer(next_h, 6);
      eng.stream->set_bytes(&cp, sizeof(cp), 7);
      eng.stream->dispatch(MTLSizeMake(1, B, 1), MTLSizeMake(256, 1, 1));
      eng.stream->barrier();
    } else {
      eng.stream->set_pipeline(eng.psos.df_add);
      eng.stream->set_buffer(cur_h, 0);
      eng.stream->set_buffer(proj_out, 1);
      eng.stream->set_buffer(next_h, 2);
      eng.stream->set_bytes(&H, sizeof(H), 3);
      eng.stream->dispatch(MTLSizeMake(1, B, 1), MTLSizeMake(256, 1, 1));
      eng.stream->barrier();
    }
    std::swap(cur_h, next_h);

    // 2f. post_attention_layernorm (fused prescale) + optional mlp_conv + SwiGLU MLP
    {
      DfRmsParamsHost rp{
          H, eng.dflash.rms_eps, 0u, ly.post_attn_norm.is_f16 ? 1u : 0u, B, 0u,
          fuse_prescale ? 1u : 0u, 0u};
      eng.stream->set_pipeline(eng.psos.df_rmsnorm);
      eng.stream->set_buffer(cur_h, 0);
      eng.stream->set_buffer(ly.post_attn_norm.buf, 1);
      eng.stream->set_buffer(x_norm, 2);
      eng.stream->set_buffer(x_mma, 3);
      eng.stream->set_buffer(x_unscale, 4);
      eng.stream->set_bytes(&rp, sizeof(rp), 5);
      eng.stream->dispatch(MTLSizeMake(1, dispatch_b, 1), MTLSizeMake(256, 1, 1));
      eng.stream->barrier();
    }

    BufRef mlp_in = x_norm;
    if (ly.has_mlp_conv) {
      encode_univ_linear(*eng.stream, *eng.arena, x_norm, ly.mlp_conv_proj, conv_proj, B, px_ptr, pu_ptr);
      eng.stream->barrier();
      DfConvParamsHost cp{
          H, G, eng.dflash.conv_group_size, eng.dflash.conv_taps, 0u, 0u, B,
          fuse_prescale ? 1u : 0u};
      eng.stream->set_pipeline(eng.psos.df_conv);
      eng.stream->set_buffer(x_norm, 0);
      eng.stream->set_buffer(conv_proj, 1);
      eng.stream->set_buffer(OxilArena::wrap(ly.mlp_conv_base_s0, 0, ly.mlp_conv_base_s0.length), 2);
      eng.stream->set_buffer(x_norm, 3);
      eng.stream->set_buffer(x_conv, 4);
      eng.stream->set_buffer(x_mma, 5);
      eng.stream->set_buffer(x_unscale, 6);
      eng.stream->set_bytes(&cp, sizeof(cp), 7);
      eng.stream->dispatch(MTLSizeMake(1, dispatch_b, 1), MTLSizeMake(256, 1, 1));
      eng.stream->barrier();
      mlp_in = x_conv;
    }

    if (!encode_univ_swiglu(eng, mlp_in, B, px_ptr, pu_ptr, ly.gate_proj, ly.up_proj, mlp_gate)) {
      encode_univ_linear(*eng.stream, *eng.arena, mlp_in, ly.gate_proj, mlp_gate, B, px_ptr, pu_ptr);
      encode_univ_linear(*eng.stream, *eng.arena, mlp_in, ly.up_proj, mlp_up, B, px_ptr, pu_ptr);
      eng.stream->barrier();
      DfElemParamsHost ep{B, I, 1u, fuse_prescale ? 1u : 0u};
      eng.stream->set_pipeline(eng.psos.gated_elem);
      eng.stream->set_buffer(mlp_gate, 0);
      eng.stream->set_buffer(mlp_up, 1);
      eng.stream->set_buffer(mlp_gate, 2);
      eng.stream->set_buffer(x_mma, 3);
      eng.stream->set_buffer(x_unscale, 4);
      eng.stream->set_bytes(&ep, sizeof(ep), 5);
      if (fuse_prescale) {
        eng.stream->dispatch(MTLSizeMake(1, dispatch_b, 1), MTLSizeMake(256, 1, 1));
      } else {
        eng.stream->dispatch(MTLSizeMake((I + 255u) / 256u, B, 1), MTLSizeMake(256, 1, 1));
      }
      eng.stream->barrier();
    }
    encode_univ_linear(*eng.stream, *eng.arena, mlp_gate, ly.down_proj, proj_out, B, px_ptr, pu_ptr);
    eng.stream->barrier();
    if (ly.has_mlp_conv) {
      DfConvParamsHost cp{H, G, eng.dflash.conv_group_size, eng.dflash.conv_taps, 1u, 1u, B, 0u};
      eng.stream->set_pipeline(eng.psos.df_conv);
      eng.stream->set_buffer(proj_out, 0);
      eng.stream->set_buffer(conv_proj, 1);
      eng.stream->set_buffer(OxilArena::wrap(ly.mlp_conv_base_s1, 0, ly.mlp_conv_base_s1.length), 2);
      eng.stream->set_buffer(cur_h, 3);
      eng.stream->set_buffer(next_h, 4);
      eng.stream->set_buffer(next_h, 5);
      eng.stream->set_buffer(next_h, 6);
      eng.stream->set_bytes(&cp, sizeof(cp), 7);
      eng.stream->dispatch(MTLSizeMake(1, B, 1), MTLSizeMake(256, 1, 1));
      eng.stream->barrier();
    } else {
      eng.stream->set_pipeline(eng.psos.df_add);
      eng.stream->set_buffer(cur_h, 0);
      eng.stream->set_buffer(proj_out, 1);
      eng.stream->set_buffer(next_h, 2);
      eng.stream->set_bytes(&H, sizeof(H), 3);
      eng.stream->dispatch(MTLSizeMake(1, B, 1), MTLSizeMake(256, 1, 1));
      eng.stream->barrier();
    }
    std::swap(cur_h, next_h);
  }

  // 3. Final DFlash RMSNorm on rows 1..B -> Target `lm_head` (+ optional bilinear CandidateSelector!)
  const bool run_sel = use_dflash_selector(eng, S);
  const bool head_prescale = !OxilContext::instance().caps().has_metal32_bfloat && (S > 2u) &&
                             (run_sel || eng.lm_head.bits == 0u);
  const std::uint32_t s_pad = (S + 7u) & ~7u;
  const BufRef tail_src{
      cur_h.mtl_buf, cur_h.offset + std::uint64_t(H) * 2ULL, std::uint64_t(S) * H * 2ULL};
  {
    DfRmsParamsHost rp{
        H, eng.dflash.rms_eps, 0u, eng.dflash.final_norm.is_f16 ? 1u : 0u, S, 0u,
        head_prescale ? 1u : 0u, 0u};
    eng.stream->set_pipeline(eng.psos.df_rmsnorm);
    eng.stream->set_buffer(tail_src, 0);
    eng.stream->set_buffer(eng.dflash.final_norm.buf, 1);
    eng.stream->set_buffer(x_norm, 2);
    eng.stream->set_buffer(x_mma, 3);
    eng.stream->set_buffer(x_unscale, 4);
    eng.stream->set_bytes(&rp, sizeof(rp), 5);
    eng.stream->dispatch(MTLSizeMake(1, head_prescale ? s_pad : S, 1), MTLSizeMake(256, 1, 1));
    eng.stream->barrier();
  }

  if (run_sel) {
    const std::uint32_t R = eng.dflash.selector_rank;
    const BufRef l_bf = OxilArena::wrap(
        eng.logits_bf16_buf, 0, std::uint64_t(S) * eng.vocab_size * 2ULL);
    const BufRef h_proj = eng.arena->alloc_scratch(std::uint64_t(S) * R * 2ULL);
    const BufRef tile_vals = eng.arena->alloc_scratch(std::uint64_t(S) * 1024ULL * 4ULL);
    const BufRef tile_ids = eng.arena->alloc_scratch(std::uint64_t(S) * 1024ULL * 4ULL);
    const BufRef cand_ids_sh = eng.arena->shared_ref(0u, std::uint64_t(S) * 16ULL * 4ULL);
    const BufRef unary_sh = eng.arena->shared_ref(1024u, std::uint64_t(S) * 16ULL * 4ULL);
    const BufRef pair_sh = eng.arena->shared_ref(2048u, std::uint64_t(S) * 256ULL * 4ULL);
    const BufRef* h_px = head_prescale ? &x_mma : nullptr;
    const BufRef* h_pu = head_prescale ? &x_unscale : nullptr;

    // Run `lm_head` AND `selector.hidden_projection` concurrently on shared `x_norm`!
    encode_univ_linear(*eng.stream, *eng.arena, x_norm, eng.lm_head, l_bf, S, h_px, h_pu);
    encode_univ_linear(
        *eng.stream, *eng.arena, x_norm, eng.dflash.selector_hidden_proj, h_proj, S, h_px, h_pu);
    eng.stream->barrier();

    // CandidateSelector bilinear codebooks were calibrated on raw unscaled lm_head logits!
    DfSelectParamsHost sp{
        S, eng.vocab_size, R, anchor_id,
        1.0f, 0.0f,
        eng.dflash.selector_cb_is_f16 ? 1u : 0u, 0u};
    eng.stream->set_pipeline(eng.psos.df_topk16_s1);
    eng.stream->set_buffer(l_bf, 0);
    eng.stream->set_buffer(tile_vals, 1);
    eng.stream->set_buffer(tile_ids, 2);
    eng.stream->set_bytes(&sp, sizeof(sp), 3);
    eng.stream->dispatch(MTLSizeMake(1, S, 64), MTLSizeMake(256, 1, 1));
    eng.stream->barrier();

    eng.stream->set_pipeline(eng.psos.df_topk16_s2);
    eng.stream->set_buffer(tile_vals, 0);
    eng.stream->set_buffer(tile_ids, 1);
    eng.stream->set_buffer(cand_ids_sh, 2);
    eng.stream->set_buffer(unary_sh, 3);
    eng.stream->set_bytes(&sp, sizeof(sp), 4);
    eng.stream->dispatch(MTLSizeMake(1, S, 1), MTLSizeMake(256, 1, 1));
    eng.stream->barrier();

    eng.stream->set_pipeline(eng.psos.df_pair_scores);
    eng.stream->set_buffer(cand_ids_sh, 0);
    eng.stream->set_buffer(h_proj, 1);
    eng.stream->set_buffer(eng.dflash.selector_pred_cb, 2);
    eng.stream->set_buffer(eng.dflash.selector_succ_cb, 3);
    eng.stream->set_buffer(pair_sh, 4);
    eng.stream->set_bytes(&sp, sizeof(sp), 5);
    eng.stream->dispatch(MTLSizeMake(1, (S * 256u + 7u) / 8u, 1), MTLSizeMake(256, 1, 1));
    encode_univ_tree(eng, anchor_id, B);
  } else if (eng.lm_head.bits > 0u) {
    encode_lm_head_argmax(
        *eng.stream, *eng.arena, x_norm, eng.lm_head.w, eng.lm_head.s, eng.lm_head.b,
        S, eng.vocab_size, H, eng.lm_head.bits, eng.lm_head.gs,
        argmax_shared, eng.lm_head.is_f16 ? 2u : 0u);
  } else {
    const BufRef l_bf = OxilArena::wrap(
        eng.logits_bf16_buf, 0, std::uint64_t(S) * eng.vocab_size * 2ULL);
    const BufRef l_f32 = OxilArena::wrap(
        eng.logits_f32_buf, 0, std::uint64_t(S) * eng.vocab_size * 4ULL);
    const BufRef* h_px = head_prescale ? &x_mma : nullptr;
    const BufRef* h_pu = head_prescale ? &x_unscale : nullptr;
    encode_univ_linear(*eng.stream, *eng.arena, x_norm, eng.lm_head, l_bf, S, h_px, h_pu);
    eng.stream->barrier();
    struct { std::uint32_t count; float mult, softcap; std::uint32_t pad0; } lp{
        S * eng.vocab_size, 1.0f, 0.0f, 0u};
    eng.stream->set_pipeline(eng.psos.logits_f32);
    eng.stream->set_buffer(l_bf, 0);
    eng.stream->set_buffer(l_f32, 1);
    eng.stream->set_bytes(&lp, sizeof(lp), 2);
    eng.stream->dispatch(MTLSizeMake((lp.count + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
  }
}

void read_dflash_draft_out(
    UnivEngineImpl& eng,
    std::uint32_t anchor_id,
    std::uint32_t B,
    std::uint32_t* out_ids) {
  const std::uint32_t S = B - 1u;
  out_ids[0] = anchor_id;
  eng.dflash.tree.size = 0;
  if (use_dflash_selector(eng, S)) {
    read_univ_tree(eng, anchor_id, B);
    const auto* cand_ids = static_cast<const std::uint32_t*>(eng.arena->shared_ptr(0u));
    const auto* unary = static_cast<const float*>(eng.arena->shared_ptr(1024u));
    const auto* pairs = static_cast<const float*>(eng.arena->shared_ptr(2048u));
    std::uint32_t prev_idx = 0u;
    for (std::uint32_t s = 0u; s < S; ++s) {
      const std::size_t u_base = std::size_t(s) * 16u;
      const std::size_t p_base = (std::size_t(s) * 16u + std::size_t(prev_idx)) * 16u;
      std::uint32_t best = 0u;
      float best_sc = unary[u_base] + pairs[p_base];
      for (std::uint32_t c = 1u; c < 16u; ++c) {
        const float sc = unary[u_base + c] + pairs[p_base + c];
        if (sc > best_sc) {
          best_sc = sc;
          best = c;
        }
      }
      out_ids[s + 1u] = cand_ids[u_base + best];
      prev_idx = best;
    }
  } else if (eng.lm_head.bits > 0u) {
    const auto* ids = static_cast<const std::uint32_t*>(eng.arena->shared_ptr(0u));
    for (std::uint32_t i = 0u; i < S; ++i) out_ids[i + 1u] = ids[i];
  } else {
    const float* lptr = static_cast<const float*>(eng.logits_f32_buf.contents);
    for (std::uint32_t i = 0u; i < S; ++i) {
      const float* row = lptr + std::size_t(i) * eng.vocab_size;
      std::uint32_t best = 0u;
      float best_v = row[0];
      for (std::uint32_t v = 1u; v < eng.vocab_size; ++v) {
        if (row[v] > best_v) { best_v = row[v]; best = v; }
      }
      out_ids[i + 1u] = best;
    }
  }
}

}  // namespace

void UnivEngineImpl::encode_scatter_dflash_taps(std::uint32_t n_tok, std::int32_t start_pos,
                                                UnivJoinedKv* joined, unsigned width) {
  if (!dflash.enabled || n_tok == 0u) return;
  if (n_tok > dflash.last_tap_tokens) {
    throw std::runtime_error("oxil-metal univ: scatter_dflash_taps exceeds captured taps");
  }
  const std::uint32_t H = dflash.hidden_size;
  const std::uint32_t NKV = dflash.n_kv;
  const float neg_log2_step =
      static_cast<float>(-2.0 * std::log2(static_cast<double>(dflash.rope_theta)) / 128.0);
  const bool fuse_prescale = !joined && !OxilContext::instance().caps().has_metal32_bfloat && (n_tok > 2u);
  const std::uint32_t n_pad = (n_tok + 7u) & ~7u;

  const std::uint64_t kv_bytes = std::uint64_t(n_tok) * NKV * 128ULL * 2ULL;
  const std::uint64_t kv_stride = (kv_bytes + 255ULL) & ~255ULL;
  const BufRef ctx_proj = arena->alloc_scratch(std::uint64_t(n_tok) * H * 2ULL);
  const BufRef ctx_h = arena->alloc_scratch(std::uint64_t(n_tok + (joined ? width : 0)) * H * 2ULL);
  const BufRef tap_ref = OxilArena::wrap(dflash.tap_buf, 0u, dflash.tap_buf.length);
  compact_univ_tree(*this, n_tok);
  BufRef ctx_mma = ctx_h;
  BufRef ctx_unscale = ctx_h;
  if (fuse_prescale) {
    ctx_mma = arena->alloc_scratch(static_cast<std::uint64_t>(n_pad) * H * 2ULL);
    ctx_unscale = arena->alloc_scratch(static_cast<std::uint64_t>(n_pad) * 4ULL);
  }
  const BufRef* px_ptr = fuse_prescale ? &ctx_mma : nullptr;
  const BufRef* pu_ptr = fuse_prescale ? &ctx_unscale : nullptr;

  encode_univ_linear(*stream, *arena, tap_ref, dflash.fc, ctx_proj, n_tok);
  stream->barrier();

  {
    DfRmsParamsHost rp{
        H, dflash.rms_eps, 0u, dflash.hidden_norm.is_f16 ? 1u : 0u, n_tok, 0u,
        fuse_prescale ? 1u : 0u, 0u};
    stream->set_pipeline(psos.df_rmsnorm);
    stream->set_buffer(ctx_proj, 0);
    stream->set_buffer(dflash.hidden_norm.buf, 1);
    stream->set_buffer(ctx_h, 2);
    stream->set_buffer(ctx_mma, 3);
    stream->set_buffer(ctx_unscale, 4);
    stream->set_bytes(&rp, sizeof(rp), 5);
    stream->dispatch(MTLSizeMake(1, fuse_prescale ? n_pad : n_tok, 1), MTLSizeMake(256, 1, 1));
    stream->barrier();
  }

  auto& sl = active_slot();
  ensure_slot_dflash_ring(sl);
  if (sl.df_ctx_len > 0u && sl.df_ctx_pos != start_pos) {
    sl.df_ctx_len = 0u;
    sl.df_write_head = 0u;
  }
  const auto write_head = sl.df_write_head;
  sl.df_write_head = (write_head + n_tok) % dflash.max_ctx;
  sl.df_ctx_len = std::min(dflash.max_ctx, sl.df_ctx_len + n_tok);
  sl.df_ctx_pos = start_pos + static_cast<std::int32_t>(n_tok);
  if (joined) {
    const auto rows = n_tok + width;
    const auto bytes = std::uint64_t(rows) * NKV * 256u;
    *joined = {n_tok, write_head, start_pos, ctx_h, arena->alloc_scratch(bytes),
               arena->alloc_scratch(bytes), {}, {}};
    if (!OxilContext::instance().caps().has_metal32_bfloat) {
      const auto pad = (rows + 7u) & ~7u;
      joined->prescaled = arena->alloc_scratch(std::uint64_t(pad) * H * 2u);
      joined->scale = arena->alloc_scratch(pad * 4u);
    }
    return;
  }
  const BufRef k_all = arena->alloc_scratch(kv_stride * std::uint64_t(dflash.num_layers));
  const BufRef v_all = arena->alloc_scratch(kv_stride * std::uint64_t(dflash.num_layers));
  // Wave 1: All DFlash layer k_proj + v_proj concurrently (1 barrier instead of 5, shares ctx_h in L2!).
  for (std::uint32_t li = 0u; li < dflash.num_layers; ++li) {
    const auto& ly = dflash.layers[li];
    const BufRef k_li{k_all.mtl_buf, k_all.offset + std::uint64_t(li) * kv_stride, kv_bytes};
    const BufRef v_li{v_all.mtl_buf, v_all.offset + std::uint64_t(li) * kv_stride, kv_bytes};
    encode_univ_group(*this, ctx_h, n_tok, px_ptr, pu_ptr, {{ly.k_proj, k_li}, {ly.v_proj, v_li}});
  }
  stream->barrier();
  // Wave 2: All DFlash layer ring scatters concurrently (1 barrier instead of 5!).
  stream->set_pipeline(psos.df_ctx_scatter);
  for (std::uint32_t li = 0u; li < dflash.num_layers; ++li) {
    const auto& ly = dflash.layers[li];
    const BufRef k_li{k_all.mtl_buf, k_all.offset + std::uint64_t(li) * kv_stride, kv_bytes};
    const BufRef v_li{v_all.mtl_buf, v_all.offset + std::uint64_t(li) * kv_stride, kv_bytes};
    DfCtxScatterParamsHost sp{
        NKV, n_tok, dflash.max_ctx, write_head, start_pos,
        neg_log2_step, dflash.rms_eps, ly.k_norm.is_f16 ? 1u : 0u};
    stream->set_buffer(k_li, 0);
    stream->set_buffer(v_li, 1);
    stream->set_buffer(ly.k_norm.buf, 2);
    stream->set_buffer(OxilArena::wrap(sl.df_ring_k[li], 0, sl.df_ring_k[li].length), 3);
    stream->set_buffer(OxilArena::wrap(sl.df_ring_v[li], 0, sl.df_ring_v[li].length), 4);
    stream->set_bytes(&sp, sizeof(sp), 5);
    stream->dispatch(MTLSizeMake(1, 2u * NKV, n_tok), MTLSizeMake(32, 1, 1));
  }
  stream->barrier();

}

void UnivEngineImpl::scatter_dflash_taps(std::uint32_t n_tok, std::int32_t start_pos) {
  @autoreleasepool {
    if (!dflash.enabled || n_tok == 0u) return;
    ensure_slot_dflash_ring(active_slot());
    arena->reset_scratch();
    struct StreamGuard {
      OxilCommandStream* s;
      bool armed = true;
      ~StreamGuard() { if (armed && s) s->abort(); }
    } guard{stream.get()};
    stream->begin();
    attach_residency(true);
    encode_scatter_dflash_taps(n_tok, start_pos);
    stream->commit_and_wait();
    guard.armed = false;
  }
}

void UnivEngineImpl::run_dflash_draft(
    std::uint32_t anchor_id,
    std::uint32_t block_size,
    std::uint32_t* out_ids) {
  @autoreleasepool {
    if (!dflash.enabled) {
      throw std::runtime_error("oxil-metal univ: DFlash2 is not loaded");
    }
    auto& sl = active_slot();
    ensure_slot_dflash_ring(sl);
    if (sl.df_ctx_len > 0u && sl.df_ctx_pos != static_cast<std::int32_t>(sl.kv_pos)) {
      sl.df_ctx_len = 0u;
      sl.df_write_head = 0u;
      sl.df_ctx_pos = static_cast<std::int32_t>(sl.kv_pos);
    }
    const std::uint32_t B = std::clamp(block_size, 2u, std::min(dflash.block_size, 32u));
    ensure_logits_buf(B);
    arena->reset_scratch();
    const BufRef argmax_shared = arena->shared_ref(0u, std::uint64_t(B - 1u) * 4ULL);
    struct StreamGuard {
      OxilCommandStream* s;
      bool armed = true;
      ~StreamGuard() { if (armed && s) s->abort(); }
    } guard{stream.get()};
    stream->begin();
    attach_residency(true);
    encode_dflash_draft_body(*this, sl, anchor_id, B, argmax_shared);
    stream->commit_and_wait();
    guard.armed = false;
    read_dflash_draft_out(*this, anchor_id, B, out_ids);
  }
}

void UnivEngineImpl::run_dflash_commit_and_draft(
    std::uint32_t n_accepted,
    std::uint32_t anchor_id,
    std::uint32_t block_size,
    std::uint32_t* out_ids) {
  @autoreleasepool {
    if (!dflash.enabled) {
      throw std::runtime_error("oxil-metal univ: DFlash2 is not loaded");
    }
    if (n_accepted == 0u || n_accepted > dflash.last_tap_tokens) {
      throw std::runtime_error("oxil-metal univ: invalid n_accepted for dflash_commit_and_draft");
    }
    auto& sl = active_slot();
    ensure_slot_dflash_ring(sl);
    const std::uint32_t B = std::clamp(block_size, 2u, std::min(dflash.block_size, 32u));
    ensure_logits_buf(B);
    sl.kv_pos = static_cast<std::uint32_t>(dflash.last_tap_start_pos) + n_accepted;

    arena->reset_scratch();
    const BufRef argmax_shared = arena->shared_ref(0u, std::uint64_t(B - 1u) * 4ULL);
    struct StreamGuard {
      OxilCommandStream* s;
      bool armed = true;
      ~StreamGuard() { if (armed && s) s->abort(); }
    } guard{stream.get()};
    stream->begin();
    attach_residency(true);
    // 1. Scatter accepted taps into ring K/V (updates write_head & ctx_len before draft reads them!)
    UnivJoinedKv joined{};
    auto* context = can_join_draft_kv(*this, n_accepted, B) ? &joined : nullptr;
    encode_scatter_dflash_taps(n_accepted, dflash.last_tap_start_pos, context, B);
    dflash.last_tap_tokens = 0u;
    // 2. Immediately encode next DFlash-2 draft block in the EXACT SAME command buffer!
    encode_dflash_draft_body(*this, sl, anchor_id, B, argmax_shared, context);
    stream->commit_and_wait();
    guard.armed = false;
    read_dflash_draft_out(*this, anchor_id, B, out_ids);
  }
}

rust::Vec<std::uint32_t> oxil_metal_univ_dflash_draft(
    std::uint64_t handle,
    std::uint32_t anchor_id,
    std::uint32_t block_size) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t b = std::clamp(block_size, 2u, std::min(eng.dflash.block_size, 32u));
  rust::Vec<std::uint32_t> out;
  out.reserve(b);
  for (std::uint32_t i = 0u; i < b; ++i) out.push_back(0u);
  eng.run_dflash_draft(anchor_id, b, out.data());
  return out;
}

rust::Vec<std::uint32_t> oxil_metal_univ_dflash_commit_and_draft(
    std::uint64_t handle,
    std::uint32_t n_accepted,
    std::uint32_t anchor_id,
    std::uint32_t block_size) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t b = std::clamp(block_size, 2u, std::min(eng.dflash.block_size, 32u));
  rust::Vec<std::uint32_t> out;
  out.reserve(b);
  for (std::uint32_t i = 0u; i < b; ++i) out.push_back(0u);
  eng.run_dflash_commit_and_draft(n_accepted, anchor_id, b, out.data());
  return out;
}

static std::uint32_t manual_block(std::uint32_t max_b) {
  if (const char* env_b = std::getenv("OXIL_UNIV_DFLASH_BLOCK")) {
    const int v = std::atoi(env_b);
    if (v >= 2 && v <= static_cast<int>(max_b)) return static_cast<std::uint32_t>(v);
  }
  return 0u;
}

bool oxil_metal_univ_adaptive_block(std::uint64_t handle) {
  const auto& df = require_univ_engine(handle).dflash;
  const char* flag = std::getenv("OXIL_UNIV_DFLASH_ADAPTIVE");
  return flag && flag[0] == '1' && !flag[1] && df.enabled && df.block_size >= 8u &&
         !manual_block(std::min(df.block_size, 16u));
}

std::uint32_t oxil_metal_univ_optimal_dflash_block(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle);
  if (!eng.dflash.enabled) return 1u;
  const std::uint32_t max_b = std::min(eng.dflash.block_size, 16u);
  if (const auto fixed = manual_block(max_b)) return fixed;
  const auto& caps = OxilContext::instance().caps();
  // Apple9+ (`OXIL_L16` / NAX `tm=16`) reads weights once for M=16; Apple7/8 (M1/M2) has an
  // occupancy cliff at 2 accs/SG so BM=8 single-tile `block=8` wins on wall tok/s.
  return caps.has_metal32_bfloat ? max_b : std::min(max_b, 8u);
}

void oxil_metal_univ_dflash_commit(std::uint64_t handle, std::uint32_t n_accepted) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  if (!eng.dflash.enabled) return;
  if (n_accepted == 0u || n_accepted > eng.dflash.last_tap_tokens) {
    throw std::runtime_error("oxil-metal univ: invalid n_accepted for dflash_commit");
  }
  eng.active_slot().kv_pos = static_cast<std::uint32_t>(eng.dflash.last_tap_start_pos) + n_accepted;
  eng.scatter_dflash_taps(n_accepted, eng.dflash.last_tap_start_pos);
  eng.dflash.last_tap_tokens = 0u;
}

}  // namespace oxil::metal
