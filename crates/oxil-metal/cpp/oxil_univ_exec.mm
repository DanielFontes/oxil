#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

namespace {

struct UnivEmbedParamsHost {
  std::uint32_t M;
  std::uint32_t H;
  std::uint32_t bits;
  std::uint32_t gs;
  std::uint32_t is_f16;
  std::uint32_t weightless_norm;
  float eps;
  float embed_scale;
};

struct UnivRmsParamsHost {
  std::uint32_t M;
  std::uint32_t H;
  float eps;
  std::uint32_t zero_centered;
  std::uint32_t weightless;
  std::uint32_t is_f16;
  std::uint32_t has_residual;
  std::uint32_t skip_norm;
  std::uint32_t emit_prescale;
  std::uint32_t pad0;
  std::uint32_t pad1;
  std::uint32_t pad2;
};

struct UnivPostPreParamsHost {
  std::uint32_t M;
  std::uint32_t H;
  float post_eps;
  float next_eps;
  std::uint32_t post_zc;
  std::uint32_t post_f16;
  std::uint32_t has_post_norm;
  std::uint32_t next_zc;
  std::uint32_t next_f16;
  std::uint32_t has_next_norm;
  std::uint32_t emit_prescale;
  std::uint32_t pad0;
};

struct UnivQkPrepParamsHost {
  std::uint32_t M;
  std::uint32_t n_q;
  std::uint32_t n_kv;
  std::uint32_t head_dim;
  std::uint32_t pos_base;
  std::uint32_t kv_cap;
  std::uint32_t is_sliding;
  std::uint32_t has_rope;
  float neg_log2_step;
  float rms_eps;
  float qk_scale_factor;
  std::uint32_t qk_norm_mode;
  std::uint32_t qk_norm_is_f16;
  std::uint32_t kv_mode;
  std::uint32_t pad0;
  std::uint32_t pad1;
};

struct UnivAttnParamsHost {
  std::uint32_t M;
  std::uint32_t n_q;
  std::uint32_t n_kv;
  std::uint32_t head_dim;
  std::uint32_t pos_base;
  std::uint32_t kv_cap;
  std::uint32_t sliding_window;
  std::uint32_t is_sliding;
  std::uint32_t kv_mode;
  std::uint32_t num_splits;
  float attn_scale;
  std::uint32_t pad0;
};

struct UnivElemParamsHost {
  std::uint32_t rows;
  std::uint32_t cols;
  std::uint32_t mode;
  std::uint32_t emit_prescale;
};

struct UnivTapCopyParamsHost {
  std::uint32_t M;
  std::uint32_t H;
  std::uint32_t num_taps;
  std::uint32_t tap_idx;
};

struct UnivLogitsParamsHost {
  std::uint32_t count;
  float mult;
  float softcap;
  std::uint32_t pad0;
};

}  // namespace

void encode_univ_linear(
    OxilCommandStream& stream,
    OxilArena& arena,
    const BufRef& x,
    const UnivGpuLinear& lin,
    const BufRef& y,
    std::uint32_t m,
    const BufRef* prescaled_x,
    const BufRef* prescaled_unscale) {
  const std::uint32_t flags = lin.is_f16 ? 2u : 0u;
  if (lin.bits == 0u) {
    encode_dense_bf16_auto(
        stream, arena, x, lin.w, y, m, lin.rows, lin.cols,
        prescaled_x, prescaled_unscale, flags);
  } else {
    encode_qgemm_auto(
        stream, arena, x, lin.w, lin.s, lin.b, y,
        m, lin.rows, lin.cols, lin.bits, lin.gs,
        0u, 0u, prescaled_x, prescaled_unscale, flags);
  }
}

void UnivEngineImpl::run_target_forward(
    const std::uint32_t* tokens,
    std::uint32_t m,
    bool capture_taps,
    bool only_last_head,
    bool return_logits,
    float* out_logits,
    std::uint32_t* out_argmax,
    bool inline_scatter_taps) {
  @autoreleasepool {
    if (m == 0u) return;
    auto& sl = active_slot();
    const std::uint32_t pos_base = sl.kv_pos;
    ensure_slot_kv_capacity(sl, pos_base + m);
    ensure_tok_buf(m);
    if (capture_taps && dflash.enabled) {
      ensure_tap_buf(m);
      if (inline_scatter_taps) ensure_slot_dflash_ring(sl);
    }
    const std::uint32_t head_m_pre = only_last_head ? 1u : m;
    if (return_logits || lm_head.bits == 0u) ensure_logits_buf(head_m_pre);

    const std::uint32_t gqa = std::max(1u, num_heads / std::max(1u, num_kv_heads));
    const bool d_ok = (head_dim == 64u || head_dim == 128u);
    // Mode 3 (BQ=64 TG=512 prefill MMA) for prefill chunks (`m >= 16 && m*gqa >= 64`, 4x fewer KV reads!);
    // Mode 2 (BQ=16 TG=128 MMA) for speculative verify (`m > 1 && m*gqa >= 8`);
    // Mode 1 (vectorized GQA-4) for `m == 1` decode (4x less KV traffic + coalesced loads!).
    const std::uint32_t attn_mode = !d_ok ? 0u
        : ((m >= 16u && m * gqa >= 64u)
            ? 3u
            : ((m > 1u && m * gqa >= 8u) ? 2u : ((head_dim == 128u && gqa >= 2u) ? 1u : 0u)));
    const bool compact_last_layer =
        (m > 1u) && only_last_head && !(capture_taps && dflash.enabled) && (num_layers > 0u);
    const std::uint32_t m1_attn_mode = (head_dim == 128u && gqa >= 2u) ? 1u : 0u;
    std::uint32_t max_m_splits = 0u;
    for (std::uint32_t li = 0u; li < num_layers; ++li) {
      const auto& ly = layers[li];
      const std::uint32_t span = ly.is_sliding
          ? std::min(pos_base + m, ly.sliding_window)
          : (pos_base + m);
      if (compact_last_layer && li + 1u == num_layers) {
        if (out_argmax != nullptr || return_logits) {
          const std::uint32_t sp = univ_choose_attn_splits(1u, num_heads, num_kv_heads, span, m1_attn_mode);
          if (sp > 1u) max_m_splits = std::max(max_m_splits, sp);
        }
      } else {
        const std::uint32_t sp = univ_choose_attn_splits(m, num_heads, num_kv_heads, span, attn_mode);
        if (sp > 1u) max_m_splits = std::max(max_m_splits, m * sp);
      }
    }
    if (max_m_splits > 0u) ensure_attn_partials((max_m_splits + 1u) / 2u, 2u, true);

    std::memcpy(tok_ids_buf.contents, tokens, std::size_t(m) * sizeof(std::uint32_t));

    arena->reset_scratch();
    const std::uint64_t H = hidden_size;
    const std::uint64_t I = intermediate_size;
    const std::uint64_t q_dim = std::uint64_t(num_heads) * head_dim;
    const std::uint64_t kv_dim = std::uint64_t(num_kv_heads) * head_dim;

    const BufRef hidden_a = arena->alloc_scratch(std::uint64_t(m) * H * 2ULL);
    const BufRef hidden_b = arena->alloc_scratch(std::uint64_t(m) * H * 2ULL);
    const BufRef x_norm = arena->alloc_scratch(std::uint64_t(m) * H * 2ULL);
    const BufRef q_buf = arena->alloc_scratch(std::uint64_t(m) * q_dim * 2ULL);
    const BufRef k_buf = arena->alloc_scratch(std::uint64_t(m) * kv_dim * 2ULL);
    const BufRef v_buf = arena->alloc_scratch(std::uint64_t(m) * kv_dim * 2ULL);
    const BufRef attn_out = arena->alloc_scratch(std::uint64_t(m) * q_dim * 2ULL);
    const BufRef attn_gate = arena->alloc_scratch(std::uint64_t(m) * q_dim * 2ULL);
    const BufRef proj_out = arena->alloc_scratch(std::uint64_t(m) * H * 2ULL);
    const BufRef mlp_gate = arena->alloc_scratch(std::uint64_t(m) * I * 2ULL);
    const BufRef mlp_up = arena->alloc_scratch(std::uint64_t(m) * I * 2ULL);
    const BufRef tok_ref = OxilArena::wrap(tok_ids_buf, 0u, std::uint64_t(m) * 4ULL);
    const BufRef argmax_shared = arena->shared_ref(0u, std::uint64_t(m) * 4ULL);
    const bool use_shared_prescale = !OxilContext::instance().caps().has_metal32_bfloat && (m > 2u);
    const std::uint32_t m_pad = (m + 7u) & ~7u;
    const std::uint32_t dispatch_m = use_shared_prescale ? m_pad : m;
    BufRef x_mma = x_norm;
    BufRef x_unscale = x_norm;
    if (use_shared_prescale) {
      const std::uint64_t max_k = std::max(H, std::max(q_dim, I));
      x_mma = arena->alloc_scratch(static_cast<std::uint64_t>(m_pad) * max_k * 2ULL);
      x_unscale = arena->alloc_scratch(static_cast<std::uint64_t>(m_pad) * 4ULL);
    }
    const BufRef* px_ptr = use_shared_prescale ? &x_mma : nullptr;
    const BufRef* pu_ptr = use_shared_prescale ? &x_unscale : nullptr;

    const bool use_a8_nax = stream->using_metal4() &&
        oxil_a8_nax_prefill_enabled(m, static_cast<std::uint32_t>(I), static_cast<std::uint32_t>(H),
            num_layers > 0u ? layers[0].gate_proj.bits : 0u,
            num_layers > 0u ? layers[0].gate_proj.gs : 64u,
            num_layers > 0u ? layers[0].gate_proj.w.offset : 0u);
    BufRef a8_x{}, a8_sc{}, a8_sum{};
    if (use_a8_nax) {
      const std::uint64_t max_k = std::max(H, std::max(q_dim, I));
      a8_x = arena->alloc_scratch(std::uint64_t(m) * max_k);
      a8_sc = arena->alloc_scratch(std::uint64_t(m) * (max_k >> 6u) * 4ULL);
      a8_sum = arena->alloc_scratch(std::uint64_t(m) * (max_k >> 6u) * 4ULL);
    }
    auto run_lin_a8 = [&](const BufRef& x_src, const UnivGpuLinear& lin, const BufRef& y_dst,
                          std::uint32_t rm, const BufRef* px, const BufRef* pu, bool a8_ready) {
      if (a8_ready && oxil_a8_nax_prefill_enabled(rm, lin.rows, lin.cols, lin.bits, lin.gs, lin.w.offset)) {
        QgemmParams qp{rm, lin.rows, lin.cols, lin.gs, lin.bits, 0u, 0u, lin.is_f16 ? 2u : 0u, 0u, 0u, 0u, 0u};
        encode_qgemm_a8_nax(*stream, a8_x, a8_sc, a8_sum, lin.w, lin.s, lin.b, y_dst, qp);
      } else {
        encode_univ_linear(*stream, *arena, x_src, lin, y_dst, rm, px, pu);
      }
    };

    struct StreamGuard {
      OxilCommandStream* s;
      bool armed = true;
      ~StreamGuard() { if (armed && s) s->abort(); }
    } guard{stream.get()};

    stream->begin();
    attach_residency(capture_taps && dflash.enabled);

    // 1. Token embeddings (+ optional weightless RMSNorm for Muse Glimmer!).
    {
      UnivEmbedParamsHost ep{
          m, hidden_size, embed_tokens.bits, embed_tokens.gs,
          embed_tokens.is_f16 ? 1u : 0u,
          norm_embed_weightless ? 1u : 0u,
          rms_norm_eps, embed_scale};
      stream->set_pipeline(psos.embed);
      stream->set_buffer(tok_ref, 0);
      stream->set_buffer(embed_tokens.w, 1);
      stream->set_buffer(embed_tokens.bits > 0u ? embed_tokens.s : embed_tokens.w, 2);
      stream->set_buffer(embed_tokens.bits > 0u ? embed_tokens.b : embed_tokens.w, 3);
      stream->set_buffer(hidden_a, 4);
      stream->set_bytes(&ep, sizeof(ep), 5);
      stream->dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
      stream->barrier();
    }

    BufRef cur_h = hidden_a;
    BufRef tmp_h = hidden_b;
    const std::uint32_t zc = layer_norms_zero_centered ? 1u : 0u;
    const bool need_head = (out_argmax != nullptr || return_logits);
    const bool fuse_final_norm = need_head && (!only_last_head || m == 1u || compact_last_layer) && (num_layers > 0u);
    const bool final_emit_prescale = use_shared_prescale && !compact_last_layer;

    // 1b. Layer-0 input_layernorm (+ fused prescale on M1/M2). Layers 1..N-1 & final_norm are fused
    // directly into the previous layer's `univ_post_res_and_prenorm`!
    if (num_layers > 0u) {
      const auto& ly0 = layers[0];
      UnivRmsParamsHost rp{
          m, hidden_size, rms_norm_eps, zc, 0u,
          ly0.input_norm.is_f16 ? 1u : 0u, 0u, 0u,
          use_shared_prescale ? 1u : 0u, 0u, 0u, 0u};
      stream->set_pipeline(psos.rmsnorm);
      stream->set_buffer(cur_h, 0);
      stream->set_buffer(ly0.input_norm.buf, 1);
      stream->set_buffer(cur_h, 2);
      stream->set_buffer(x_norm, 3);
      stream->set_buffer(x_mma, 4);
      stream->set_buffer(x_unscale, 5);
      stream->set_bytes(&rp, sizeof(rp), 6);
      stream->dispatch(MTLSizeMake(1, dispatch_m, 1), MTLSizeMake(256, 1, 1));
      stream->barrier();
    }

    for (std::uint32_t li = 0u; li < num_layers; ++li) {
      const auto& ly = layers[li];
      const auto& kv = sl.kv_caches[li];

      // 2a. Q, K, V (+ optional Muse Glimmer attention gate_proj) concurrently using pre-normed &
      // pre-scaled `x_norm`/`x_mma` (or shared per-64-block INT8 `a8_x` on M5/M6 prefill!).
      if (use_a8_nax) {
        encode_quantize_x_i8_blk64(*stream, x_norm, a8_x, a8_sc, a8_sum, m, hidden_size, false);
        stream->barrier();
      }
      run_lin_a8(x_norm, ly.q_proj, q_buf, m, px_ptr, pu_ptr, use_a8_nax);
      run_lin_a8(x_norm, ly.k_proj, k_buf, m, px_ptr, pu_ptr, use_a8_nax);
      run_lin_a8(x_norm, ly.v_proj, v_buf, m, px_ptr, pu_ptr, use_a8_nax);
      if (ly.attn_gate_proj.present) {
        run_lin_a8(x_norm, ly.attn_gate_proj, attn_gate, m, px_ptr, pu_ptr, use_a8_nax);
      }
      stream->barrier();

      // 2c. Fused Q/K norm + qk_scale_factor + RoPE + BF16/TQ4 KV write (SWA lossless BF16 on >=36 GB!)
      const std::uint32_t layer_kv_mode = this->layer_kv_mode(ly);
      {
        const float neg_log2_step = ly.has_rope
            ? static_cast<float>(-2.0 * std::log2(static_cast<double>(ly.rope_theta)) / double(head_dim))
            : 0.0f;
        const std::uint32_t layer_qk_mode =
            (qk_norm_mode == 1u) ? 1u : ((ly.q_norm.present && ly.k_norm.present) ? qk_norm_mode : 0u);
        UnivQkPrepParamsHost qp{
            m, num_heads, num_kv_heads, head_dim, pos_base, kv.cap,
            ly.is_sliding ? 1u : 0u, ly.has_rope ? 1u : 0u,
            neg_log2_step, rms_norm_eps, qk_scale_factor,
            layer_qk_mode, ly.q_norm.is_f16 ? 1u : 0u, layer_kv_mode, 0u, 0u};
        stream->set_pipeline(psos.qk_prep);
        stream->set_buffer(q_buf, 0);
        stream->set_buffer(k_buf, 1);
        stream->set_buffer(v_buf, 2);
        stream->set_buffer(ly.q_norm.present ? ly.q_norm.buf : q_buf, 3);
        stream->set_buffer(ly.k_norm.present ? ly.k_norm.buf : k_buf, 4);
        stream->set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 5);
        stream->set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 6);
        stream->set_bytes(&qp, sizeof(qp), 7);
        stream->dispatch(MTLSizeMake(1, num_heads + 2u * num_kv_heads, m), MTLSizeMake(32, 1, 1));
        stream->barrier();
      }

      // Final-layer last-token compaction: KV for all `m` tokens is now written; skip tokens 0..m-2!
      const bool last_only = compact_last_layer && (li + 1u == num_layers);
      if (last_only && !need_head) break;
      const std::uint32_t step_m = last_only ? 1u : m;
      const std::uint32_t step_pos = last_only ? (pos_base + m - 1u) : pos_base;
      const std::uint32_t step_attn_mode = last_only ? m1_attn_mode : attn_mode;
      const bool step_prescale = last_only ? false : use_shared_prescale;
      const std::uint32_t step_dispatch_m = step_prescale ? m_pad : step_m;
      const BufRef* step_px = step_prescale ? px_ptr : nullptr;
      const BufRef* step_pu = step_prescale ? pu_ptr : nullptr;
      const BufRef step_q = last_only
          ? BufRef{q_buf.mtl_buf, q_buf.offset + std::uint64_t(m - 1u) * q_dim * 2ULL, q_dim * 2ULL} : q_buf;
      const BufRef step_ag = last_only
          ? BufRef{attn_gate.mtl_buf, attn_gate.offset + std::uint64_t(m - 1u) * q_dim * 2ULL, q_dim * 2ULL} : attn_gate;
      const BufRef step_cur_h = last_only
          ? BufRef{cur_h.mtl_buf, cur_h.offset + std::uint64_t(m - 1u) * H * 2ULL, H * 2ULL} : cur_h;
      const BufRef step_tmp_h = last_only
          ? BufRef{tmp_h.mtl_buf, tmp_h.offset + std::uint64_t(m - 1u) * H * 2ULL, H * 2ULL} : tmp_h;

      // 2d. GQA+M simdgroup_matrix FlashAttention-2 (or Split-K fallback for D=256 / tiny M*GQA)
      {
        const std::uint32_t span = ly.is_sliding
            ? std::min(step_pos + step_m, ly.sliding_window)
            : (step_pos + step_m);
        const std::uint32_t splits = univ_choose_attn_splits(step_m, num_heads, num_kv_heads, span, step_attn_mode);
        UnivAttnParamsHost ap{
            step_m, num_heads, num_kv_heads, head_dim, step_pos, kv.cap,
            ly.is_sliding ? ly.sliding_window : 0u,
            ly.is_sliding ? 1u : 0u, layer_kv_mode, splits, attn_scale, 0u};
        const BufRef po = (splits > 1u)
            ? OxilArena::wrap(attn_partial_out, 0, attn_partial_out.length) : attn_out;
        const BufRef pm = (splits > 1u)
            ? OxilArena::wrap(attn_partial_m, 0, attn_partial_m.length) : attn_out;
        const BufRef pl = (splits > 1u)
            ? OxilArena::wrap(attn_partial_l, 0, attn_partial_l.length) : attn_out;
        const bool use_bq32 = (psos.attn_prefill.maxTotalThreadsPerThreadgroup < 512u);
        stream->set_pipeline(
            step_attn_mode == 3u ? (use_bq32 ? psos.attn_prefill_bq32 : psos.attn_prefill)
                                 : (step_attn_mode == 2u ? psos.attn_mma
                                                         : (step_attn_mode == 1u ? psos.attn_gqa_m1 : psos.attn_split)));
        stream->set_buffer(step_q, 0);
        stream->set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 1);
        stream->set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 2);
        stream->set_buffer(attn_out, 3);
        stream->set_buffer(po, 4);
        stream->set_buffer(pm, 5);
        stream->set_buffer(pl, 6);
        stream->set_bytes(&ap, sizeof(ap), 7);
        if (step_attn_mode == 3u) {
          const std::uint32_t bq = use_bq32 ? 32u : 64u;
          const std::uint32_t q_tiles = (step_m * gqa + bq - 1u) / bq;
          stream->dispatch(MTLSizeMake(splits, q_tiles, num_kv_heads), MTLSizeMake(use_bq32 ? 256 : 512, 1, 1));
        } else if (step_attn_mode == 2u) {
          const std::uint32_t q_tiles = (step_m * gqa + 15u) / 16u;
          stream->dispatch(MTLSizeMake(splits, q_tiles, num_kv_heads), MTLSizeMake(128, 1, 1));
        } else if (step_attn_mode == 1u) {
          stream->dispatch(MTLSizeMake(splits, ((gqa + 3u) / 4u) * num_kv_heads, step_m), MTLSizeMake(128, 1, 1));
        } else {
          stream->dispatch(MTLSizeMake(splits, num_heads, step_m), MTLSizeMake(128, 1, 1));
        }
        stream->barrier();
        if (splits > 1u) {
          stream->set_pipeline(psos.attn_reduce);
          stream->set_buffer(po, 0);
          stream->set_buffer(pm, 1);
          stream->set_buffer(pl, 2);
          stream->set_buffer(attn_out, 3);
          stream->set_bytes(&ap, sizeof(ap), 4);
          stream->dispatch(MTLSizeMake(1, num_heads, step_m), MTLSizeMake(128, 1, 1));
          stream->barrier();
        }
      }

      // 2e. Optional sigmoid output gate (Muse Glimmer) + fused prescale before o_proj!
      if (ly.attn_gate_proj.present) {
        const std::uint32_t q_cols = num_heads * head_dim;
        UnivElemParamsHost gp{step_m, q_cols, 0u, step_prescale ? 1u : 0u};
        stream->set_pipeline(psos.gated_elem);
        stream->set_buffer(attn_out, 0);
        stream->set_buffer(step_ag, 1);
        stream->set_buffer(attn_out, 2);
        stream->set_buffer(x_mma, 3);
        stream->set_buffer(x_unscale, 4);
        stream->set_bytes(&gp, sizeof(gp), 5);
        if (step_prescale) {
          stream->dispatch(MTLSizeMake(1, step_dispatch_m, 1), MTLSizeMake(256, 1, 1));
        } else {
          stream->dispatch(MTLSizeMake((q_cols + 255u) / 256u, step_m, 1), MTLSizeMake(256, 1, 1));
        }
        stream->barrier();
      } else if (step_prescale) {
        encode_prescale_x(
            *stream, attn_out, x_mma, x_unscale, step_m, static_cast<std::uint32_t>(q_dim), false);
        stream->barrier();
      }

      // 2f. o_proj -> FUSED (post_attention_layernorm + residual) + pre_ffn_norm + prescale!
      const bool step_a8 = use_a8_nax && !last_only;
      if (step_a8 && oxil_a8_nax_prefill_enabled(step_m, ly.o_proj.rows, ly.o_proj.cols, ly.o_proj.bits, ly.o_proj.gs, ly.o_proj.w.offset)) {
        encode_quantize_x_i8_blk64(*stream, attn_out, a8_x, a8_sc, a8_sum, step_m, static_cast<std::uint32_t>(q_dim), false);
        stream->barrier();
        run_lin_a8(attn_out, ly.o_proj, proj_out, step_m, step_px, step_pu, true);
      } else {
        encode_univ_linear(*stream, *arena, attn_out, ly.o_proj, proj_out, step_m, step_px, step_pu);
      }
      stream->barrier();
      {
        UnivPostPreParamsHost pp{
            step_m, hidden_size, post_norm_eps, rms_norm_eps,
            zc, ly.post_attn_norm.is_f16 ? 1u : 0u, ly.post_attn_norm.present ? 1u : 0u,
            zc, ly.pre_ffn_norm.is_f16 ? 1u : 0u, 1u,
            step_prescale ? 1u : 0u, 0u};
        stream->set_pipeline(psos.post_res_prenorm);
        stream->set_buffer(proj_out, 0);
        stream->set_buffer(ly.post_attn_norm.present ? ly.post_attn_norm.buf : proj_out, 1);
        stream->set_buffer(step_cur_h, 2);
        stream->set_buffer(step_tmp_h, 3);
        stream->set_buffer(ly.pre_ffn_norm.buf, 4);
        stream->set_buffer(x_norm, 5);
        stream->set_buffer(x_mma, 6);
        stream->set_buffer(x_unscale, 7);
        stream->set_bytes(&pp, sizeof(pp), 8);
        stream->dispatch(MTLSizeMake(1, step_dispatch_m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      if (!last_only) std::swap(cur_h, tmp_h);

      // 2g. MLP gate/up + activation (INT8-Act NAX prefill on M5/M6, OR 1-kernel fused SwiGLU/GELU
      // for ALL M >= 1 across M1-M6, OR 2-kernel fallback) + down_proj.
      const bool mlp_a8 = step_a8 &&
          oxil_a8_nax_prefill_enabled(step_m, ly.gate_proj.rows, ly.gate_proj.cols, ly.gate_proj.bits, ly.gate_proj.gs, ly.gate_proj.w.offset) &&
          oxil_a8_nax_prefill_enabled(step_m, ly.up_proj.rows, ly.up_proj.cols, ly.up_proj.bits, ly.up_proj.gs, ly.up_proj.w.offset);
      const std::uint32_t f_flags = (ly.gate_proj.is_f16 ? 2u : 0u) | (use_gelu_tanh ? 8u : 0u);
      const bool fused_mlp = !mlp_a8 && ly.gate_proj.bits > 0u &&
          ly.gate_proj.bits == ly.up_proj.bits && ly.gate_proj.gs == ly.up_proj.gs &&
          ly.gate_proj.is_f16 == ly.up_proj.is_f16 &&
          encode_qgemm_swiglu_auto(
              *stream, *arena, x_norm,
              ly.gate_proj.w, ly.gate_proj.s, ly.gate_proj.b,
              ly.up_proj.w, ly.up_proj.s, ly.up_proj.b,
              mlp_gate, step_m, intermediate_size, hidden_size,
              ly.gate_proj.bits, ly.gate_proj.gs, f_flags, step_px, step_pu);
      if (fused_mlp) {
        stream->barrier();
        if (step_prescale) {
          encode_prescale_x(*stream, mlp_gate, x_mma, x_unscale, step_m, intermediate_size, false);
          stream->barrier();
        }
      } else {
        if (mlp_a8) {
          encode_quantize_x_i8_blk64(*stream, x_norm, a8_x, a8_sc, a8_sum, step_m, hidden_size, false);
          stream->barrier();
        }
        run_lin_a8(x_norm, ly.gate_proj, mlp_gate, step_m, step_px, step_pu, mlp_a8);
        run_lin_a8(x_norm, ly.up_proj, mlp_up, step_m, step_px, step_pu, mlp_a8);
        stream->barrier();
        UnivElemParamsHost ap{step_m, intermediate_size, use_gelu_tanh ? 2u : 1u, step_prescale ? 1u : 0u};
        stream->set_pipeline(psos.gated_elem);
        stream->set_buffer(mlp_gate, 0); stream->set_buffer(mlp_up, 1); stream->set_buffer(mlp_gate, 2);
        stream->set_buffer(x_mma, 3); stream->set_buffer(x_unscale, 4); stream->set_bytes(&ap, sizeof(ap), 5);
        stream->dispatch(step_prescale ? MTLSizeMake(1, step_dispatch_m, 1)
                                       : MTLSizeMake((intermediate_size + 255u) / 256u, step_m, 1),
                         MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      if (step_a8 && oxil_a8_nax_prefill_enabled(step_m, ly.down_proj.rows, ly.down_proj.cols, ly.down_proj.bits, ly.down_proj.gs, ly.down_proj.w.offset)) {
        encode_quantize_x_i8_blk64(*stream, mlp_gate, a8_x, a8_sc, a8_sum, step_m, intermediate_size, false);
        stream->barrier();
        run_lin_a8(mlp_gate, ly.down_proj, proj_out, step_m, step_px, step_pu, true);
      } else {
        encode_univ_linear(*stream, *arena, mlp_gate, ly.down_proj, proj_out, step_m, step_px, step_pu);
      }
      stream->barrier();
      {
        const bool has_next_ly = (li + 1u < num_layers);
        const bool do_next = has_next_ly || fuse_final_norm;
        const bool do_pre = has_next_ly ? step_prescale : (fuse_final_norm && final_emit_prescale);
        const UnivGpuNorm& next_n = has_next_ly ? layers[li + 1u].input_norm : final_norm;
        const std::uint32_t next_zc = has_next_ly ? zc : (final_norm_zero_centered ? 1u : 0u);
        UnivPostPreParamsHost pp{
            step_m, hidden_size, post_norm_eps, rms_norm_eps,
            zc, ly.post_ffn_norm.is_f16 ? 1u : 0u, ly.post_ffn_norm.present ? 1u : 0u,
            next_zc, next_n.is_f16 ? 1u : 0u, do_next ? 1u : 0u,
            do_pre ? 1u : 0u, 0u};
        stream->set_pipeline(psos.post_res_prenorm);
        stream->set_buffer(proj_out, 0);
        stream->set_buffer(ly.post_ffn_norm.present ? ly.post_ffn_norm.buf : proj_out, 1);
        stream->set_buffer(last_only ? step_tmp_h : cur_h, 2);
        stream->set_buffer(last_only ? step_cur_h : tmp_h, 3);
        stream->set_buffer(do_next ? next_n.buf : proj_out, 4);
        stream->set_buffer(x_norm, 5);
        stream->set_buffer(x_mma, 6);
        stream->set_buffer(x_unscale, 7);
        stream->set_bytes(&pp, sizeof(pp), 8);
        stream->dispatch(MTLSizeMake(1, do_pre ? m_pad : step_m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      if (!last_only) std::swap(cur_h, tmp_h);

      // 2h. Optional DFlash-2 target hidden-state tap (runs concurrently with next layer QKV/lm_head
      // since `cur_h -> tap_buf` is disjoint from `x_norm/x_mma -> q/k/v/lm_head`!).
      if (capture_taps && dflash.enabled) {
        for (std::uint32_t ti = 0u; ti < dflash.target_layer_ids.size(); ++ti) {
          if (dflash.target_layer_ids[ti] == li) {
            UnivTapCopyParamsHost tp{m, hidden_size, static_cast<std::uint32_t>(dflash.target_layer_ids.size()), ti};
            stream->set_pipeline(psos.tap_copy);
            stream->set_buffer(cur_h, 0);
            stream->set_buffer(OxilArena::wrap(dflash.tap_buf, 0, dflash.tap_buf.length), 1);
            stream->set_bytes(&tp, sizeof(tp), 2);
            stream->dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
            break;
          }
        }
      }
      // Adaptive long-context CB splitting prevents macOS 5s GPU watchdog kills up to 500K-1M on M1-M4.
      if (m >= 64u && pos_base >= 32768u && (li + 1u) < num_layers) {
        const std::uint64_t work = static_cast<std::uint64_t>(m) * pos_base;
        const std::uint32_t split_mask = (work >= 256000000ULL)
            ? 0u
            : ((pos_base >= 262144u) ? 1u : ((pos_base >= 131072u) ? 3u : 7u));
        if (((li + 1u) & split_mask) == 0u) {
          stream->commit_and_wait();
          stream->begin();
          attach_residency(capture_taps && dflash.enabled);
        }
      }
    }

    // 3. Final RMSNorm (skipped when already fused into last layer's post_res_and_prenorm!)
    const std::uint32_t head_m = only_last_head ? 1u : m;
    if (need_head) {
      if (!fuse_final_norm) {
        const BufRef head_src = (only_last_head && m > 1u)
            ? BufRef{cur_h.mtl_buf, cur_h.offset + std::uint64_t(m - 1u) * H * 2ULL, H * 2ULL}
            : cur_h;
        UnivRmsParamsHost rp{
            head_m, hidden_size, rms_norm_eps,
            final_norm_zero_centered ? 1u : 0u, 0u,
            final_norm.is_f16 ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        stream->set_pipeline(psos.rmsnorm);
        stream->set_buffer(head_src, 0);
        stream->set_buffer(final_norm.buf, 1);
        stream->set_buffer(head_src, 2);
        stream->set_buffer(x_norm, 3);
        stream->set_buffer(x_mma, 4);
        stream->set_buffer(x_unscale, 5);
        stream->set_bytes(&rp, sizeof(rp), 6);
        stream->dispatch(MTLSizeMake(1, head_m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      if (!return_logits && lm_head.bits > 0u) {
        const BufRef* h_px = (fuse_final_norm && final_emit_prescale) ? &x_mma : nullptr;
        const BufRef* h_pu = (fuse_final_norm && final_emit_prescale) ? &x_unscale : nullptr;
        encode_lm_head_argmax(
            *stream, *arena, x_norm, lm_head.w, lm_head.s, lm_head.b,
            head_m, vocab_size, hidden_size, lm_head.bits, lm_head.gs,
            argmax_shared, lm_head.is_f16 ? 2u : 0u, h_px, h_pu);
      } else {
        const BufRef l_bf = OxilArena::wrap(logits_bf16_buf, 0, std::uint64_t(head_m) * vocab_size * 2ULL);
        const BufRef* h_px = (fuse_final_norm && final_emit_prescale) ? &x_mma : nullptr;
        const BufRef* h_pu = (fuse_final_norm && final_emit_prescale) ? &x_unscale : nullptr;
        if (!fuse_final_norm && use_shared_prescale && head_m > 2u) {
          encode_prescale_x(*stream, x_norm, x_mma, x_unscale, head_m, hidden_size, false);
          stream->barrier();
          h_px = &x_mma;
          h_pu = &x_unscale;
        }
        encode_univ_linear(*stream, *arena, x_norm, lm_head, l_bf, head_m, h_px, h_pu);
        stream->barrier();
        const BufRef l_f32 = OxilArena::wrap(logits_f32_buf, 0, std::uint64_t(head_m) * vocab_size * 4ULL);
        UnivLogitsParamsHost lp{head_m * vocab_size, output_multiplier, final_logit_softcap, 0u};
        stream->set_pipeline(psos.logits_f32);
        stream->set_buffer(l_bf, 0);
        stream->set_buffer(l_f32, 1);
        stream->set_bytes(&lp, sizeof(lp), 2);
        stream->dispatch(MTLSizeMake((lp.count + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
      }
    }

    if (inline_scatter_taps && capture_taps && dflash.enabled) {
      stream->barrier();
      arena->reset_scratch();
      dflash.last_tap_tokens = m;
      dflash.last_tap_start_pos = static_cast<std::int32_t>(pos_base);
      encode_scatter_dflash_taps(m, dflash.last_tap_start_pos);
    }

    stream->commit_and_wait();
    guard.armed = false;

    sl.kv_pos = pos_base + m;
    if (capture_taps && dflash.enabled) {
      dflash.last_tap_tokens = inline_scatter_taps ? 0u : m;
      dflash.last_tap_start_pos = static_cast<std::int32_t>(pos_base);
    }

    if (need_head) {
      if (!return_logits && lm_head.bits > 0u) {
        const auto* ids = static_cast<const std::uint32_t*>(arena->shared_ptr(0u));
        for (std::uint32_t r = 0u; r < head_m; ++r) out_argmax[r] = ids[r];
      } else {
        const float* lptr = static_cast<const float*>(logits_f32_buf.contents);
        if (return_logits && out_logits != nullptr) {
          std::memcpy(out_logits, lptr, std::size_t(head_m) * vocab_size * sizeof(float));
        }
        if (out_argmax != nullptr) {
          for (std::uint32_t r = 0u; r < head_m; ++r) {
            const float* row = lptr + std::size_t(r) * vocab_size;
            std::uint32_t best = 0u;
            float best_v = row[0];
            for (std::uint32_t v = 1u; v < vocab_size; ++v) {
              if (row[v] > best_v) { best_v = row[v]; best = v; }
            }
            out_argmax[r] = best;
          }
        }
      }
    }
  }
}

namespace {
std::uint32_t univ_prefill_chunk_cap(const UnivEngineImpl& eng) {
  const std::uint64_t q_dim = std::uint64_t(eng.num_heads) * eng.head_dim;
  const std::uint64_t prescale_row = OxilContext::instance().caps().has_metal32_bfloat
      ? 0ULL
      : std::max<std::uint64_t>(eng.hidden_size, std::max<std::uint64_t>(q_dim, eng.intermediate_size));
  const std::uint64_t row_est =
      (std::uint64_t(eng.hidden_size) * 4u + q_dim * 3u +
       std::uint64_t(eng.intermediate_size) * 3u + prescale_row + 4096u) * 2ULL;
  // Wide hidden/FFN models (e.g. Glimmer 30B: row_est ~240 KB) thrash SLC above 512 tokens.
  const std::uint64_t arena_cap = eng.arena ? eng.arena->private_capacity() : (256ULL << 20);
  const std::uint64_t scratch_budget = (arena_cap * 7ULL) / 8ULL;
  const std::uint32_t min_chunk = (arena_cap <= (128ULL << 20)) ? 128u : 256u;
  const std::uint32_t max_chunk = (row_est > (180ULL << 10)) ? 512u : 1024u;
  return std::clamp<std::uint32_t>(
      static_cast<std::uint32_t>(scratch_budget / std::max<std::uint64_t>(row_est, 1ULL)),
      min_chunk, max_chunk);
}
}  // namespace

std::uint32_t oxil_metal_univ_prefill(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> token_ids,
    bool return_logits,
    rust::Slice<float> out_logits) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  if (token_ids.empty()) throw std::runtime_error("oxil-metal univ: empty prefill token_ids");
  if (return_logits && out_logits.size() < eng.vocab_size) {
    throw std::runtime_error("oxil-metal univ: out_logits buffer too small");
  }
  const std::uint32_t total = static_cast<std::uint32_t>(token_ids.size());
  // Pre-reserve full KV capacity ONCE before chunking (eliminates 10+ full-KV reallocs at 500K!).
  eng.ensure_slot_kv_capacity(eng.active_slot(), eng.active_slot().kv_pos + total + 16u);
  const std::uint32_t kChunk = univ_prefill_chunk_cap(eng);
  std::uint32_t next_tok = 0u;

  for (std::uint32_t off = 0u; off < total; off += kChunk) {
    const std::uint32_t len = std::min(kChunk, total - off);
    const bool is_last = (off + len == total);
    // Only capture DFlash taps for the tail window that fits inside DFlash's ring buffer!
    const bool capture = eng.dflash.enabled && (total - off <= eng.dflash.max_ctx + kChunk);
    if (is_last) {
      eng.run_target_forward(
          token_ids.data() + off, len, capture, true, return_logits,
          return_logits ? out_logits.data() : nullptr, &next_tok, capture);
    } else {
      eng.run_target_forward(
          token_ids.data() + off, len, capture, true, false, nullptr, nullptr, capture);
    }
  }
  return next_tok;
}

std::uint32_t oxil_metal_univ_prefill_chunk(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> token_ids,
    bool capture_taps,
    bool return_logits,
    rust::Slice<float> out_logits) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t total = static_cast<std::uint32_t>(token_ids.size());
  if (total == 0u || total > 1024u) {
    throw std::runtime_error("oxil-metal univ: prefill_chunk requires 1 <= len <= 1024");
  }
  if (return_logits && out_logits.size() < eng.vocab_size) {
    throw std::runtime_error("oxil-metal univ: out_logits buffer too small");
  }
  const bool capture = capture_taps && eng.dflash.enabled;
  const std::uint32_t kChunk = univ_prefill_chunk_cap(eng);
  std::uint32_t next_tok = 0u;
  for (std::uint32_t off = 0u; off < total; off += kChunk) {
    const std::uint32_t len = std::min(kChunk, total - off);
    const bool is_last = (off + len == total);
    eng.run_target_forward(
        token_ids.data() + off, len, capture, true, is_last && return_logits,
        (is_last && return_logits) ? out_logits.data() : nullptr, is_last ? &next_tok : nullptr, capture);
  }
  return next_tok;
}

rust::Vec<std::uint32_t> oxil_metal_univ_decode_step(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> token_ids,
    bool return_logits,
    rust::Slice<float> out_logits) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t m = static_cast<std::uint32_t>(token_ids.size());
  if (m == 0u || m > 16u) {
    throw std::runtime_error("oxil-metal univ: decode_step requires 1 <= token_ids.len() <= 16");
  }
  if (return_logits && out_logits.size() < std::size_t(m) * eng.vocab_size) {
    throw std::runtime_error("oxil-metal univ: out_logits buffer too small for decode_step");
  }
  rust::Vec<std::uint32_t> argmax;
  argmax.reserve(m);
  for (std::uint32_t i = 0u; i < m; ++i) argmax.push_back(0u);
  eng.run_target_forward(
      token_ids.data(), m, eng.dflash.enabled, false, return_logits,
      return_logits ? out_logits.data() : nullptr, argmax.data());
  // For standard M=1 decode with DFlash enabled, caller commits via dflash_commit(n_accepted).
  return argmax;
}

}  // namespace oxil::metal
