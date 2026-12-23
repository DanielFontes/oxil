#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

namespace {

inline std::size_t align256_u(std::size_t n) {
  return (n + 255u) & ~std::size_t(255u);
}

struct UnivBatchEmbedParamsHost {
  std::uint32_t M, H, bits, gs, is_f16, weightless_norm;
  float eps, embed_scale;
};

struct UnivBatchRmsParamsHost {
  std::uint32_t M, H;
  float eps;
  std::uint32_t zero_centered, weightless, is_f16, has_residual, skip_norm, emit_prescale;
  std::uint32_t pad0, pad1, pad2;
};

struct UnivBatchPostPreParamsHost {
  std::uint32_t M, H;
  float post_eps, next_eps;
  std::uint32_t post_zc, post_f16, has_post_norm;
  std::uint32_t next_zc, next_f16, has_next_norm;
  std::uint32_t emit_prescale, pad0;
};

struct UnivBatchQkPrepParamsHost {
  std::uint32_t M, n_q, n_kv, head_dim, pos_base, kv_cap, is_sliding, has_rope;
  float neg_log2_step, rms_eps, qk_scale_factor;
  std::uint32_t qk_norm_mode, qk_norm_is_f16, kv_mode, pad0, pad1;
};

struct UnivBatchAttnParamsHost {
  std::uint32_t M, n_q, n_kv, head_dim, pos_base, kv_cap, sliding_window, is_sliding;
  std::uint32_t kv_mode, num_splits;
  float attn_scale;
  std::uint32_t pad0;
};

struct UnivBatchElemParamsHost {
  std::uint32_t rows, cols, mode, emit_prescale;
};

struct UnivBatchLogitsParamsHost {
  std::uint32_t count;
  float mult, softcap;
  std::uint32_t pad0;
};

inline BufRef slice_ref(const BufRef& base, std::uint64_t byte_off, std::uint64_t byte_len) {
  return BufRef{base.mtl_buf, base.offset + byte_off, byte_len};
}

}  // namespace

void UnivEngineImpl::run_batch_forward(
    UnivSessionSlot* const* bslots,
    const std::uint32_t* tokens,
    std::uint32_t B,
    bool return_logits,
    float* out_logits,
    std::uint32_t* out_argmax) {
  @autoreleasepool {
    if (B == 0u || B > kUnivMaxBatchSlots) {
      throw std::runtime_error("oxil-metal univ: invalid batch size");
    }
    const std::uint32_t gqa = std::max(1u, num_heads / std::max(1u, num_kv_heads));
    const std::uint32_t row_attn_mode = (head_dim == 128u && gqa >= 2u) ? 1u : 0u;
    std::uint32_t max_splits = 1u;
    for (std::uint32_t r = 0u; r < B; ++r) {
      auto& sl = *bslots[r];
      ensure_slot_kv_capacity(sl, sl.kv_pos + 1u);
      for (const auto& ly : layers) {
        const std::uint32_t span = ly.is_sliding
            ? std::min(sl.kv_pos + 1u, ly.sliding_window)
            : (sl.kv_pos + 1u);
        max_splits = std::max(
            max_splits, univ_choose_attn_splits(1u, num_heads, num_kv_heads, span, row_attn_mode));
      }
    }
    ensure_tok_buf(B);
    ensure_attn_partials(B, max_splits);
    if (return_logits || lm_head.bits == 0u) ensure_logits_buf(B);

    std::memcpy(tok_ids_buf.contents, tokens, std::size_t(B) * sizeof(std::uint32_t));

    arena->reset_scratch();
    const std::uint64_t H = hidden_size;
    const std::uint64_t I = intermediate_size;
    const std::uint64_t q_dim = std::uint64_t(num_heads) * head_dim;
    const std::uint64_t kv_dim = std::uint64_t(num_kv_heads) * head_dim;
    const std::uint64_t q_row_b = q_dim * 2ULL;
    const std::uint64_t kv_row_b = kv_dim * 2ULL;

    const BufRef hidden_a = arena->alloc_scratch(std::uint64_t(B) * H * 2ULL);
    const BufRef hidden_b = arena->alloc_scratch(std::uint64_t(B) * H * 2ULL);
    const BufRef x_norm = arena->alloc_scratch(std::uint64_t(B) * H * 2ULL);
    const BufRef q_buf = arena->alloc_scratch(std::uint64_t(B) * q_row_b);
    const BufRef k_buf = arena->alloc_scratch(std::uint64_t(B) * kv_row_b);
    const BufRef v_buf = arena->alloc_scratch(std::uint64_t(B) * kv_row_b);
    const BufRef attn_out = arena->alloc_scratch(std::uint64_t(B) * q_row_b);
    const BufRef attn_gate = arena->alloc_scratch(std::uint64_t(B) * q_row_b);
    const BufRef proj_out = arena->alloc_scratch(std::uint64_t(B) * H * 2ULL);
    const BufRef mlp_gate = arena->alloc_scratch(std::uint64_t(B) * I * 2ULL);
    const BufRef mlp_up = arena->alloc_scratch(std::uint64_t(B) * I * 2ULL);
    const BufRef tok_ref = OxilArena::wrap(tok_ids_buf, 0u, std::uint64_t(B) * 4ULL);
    const BufRef argmax_shared = arena->shared_ref(0u, std::uint64_t(B) * 4ULL);

    const bool use_shared_prescale = !OxilContext::instance().caps().has_metal32_bfloat && (B > 2u);
    const std::uint32_t m_pad = (B + 7u) & ~7u;
    const std::uint32_t dispatch_m = use_shared_prescale ? m_pad : B;
    BufRef x_mma = x_norm;
    BufRef x_unscale = x_norm;
    if (use_shared_prescale) {
      const std::uint64_t max_k = std::max(H, std::max(q_dim, I));
      x_mma = arena->alloc_scratch(static_cast<std::uint64_t>(m_pad) * max_k * 2ULL);
      x_unscale = arena->alloc_scratch(static_cast<std::uint64_t>(m_pad) * 4ULL);
    }
    const BufRef* px_ptr = use_shared_prescale ? &x_mma : nullptr;
    const BufRef* pu_ptr = use_shared_prescale ? &x_unscale : nullptr;

    const std::size_t row_po_b =
        align256_u(std::size_t(num_heads) * attn_partial_cap_splits * head_dim * 4u);
    const std::size_t row_ml_b = align256_u(std::size_t(num_heads) * attn_partial_cap_splits * 4u);

    struct StreamGuard {
      OxilCommandStream* s;
      bool armed = true;
      ~StreamGuard() {
        if (armed && s) s->abort();
      }
    } guard{stream.get()};

    stream->begin();
    attach_residency_slots(bslots, B, false);

    // 1. Batched embeddings [B, H].
    {
      UnivBatchEmbedParamsHost ep{
          B, hidden_size, embed_tokens.bits, embed_tokens.gs,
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
      stream->dispatch(MTLSizeMake(1, B, 1), MTLSizeMake(256, 1, 1));
      stream->barrier();
    }

    BufRef cur_h = hidden_a;
    BufRef tmp_h = hidden_b;
    const std::uint32_t zc = layer_norms_zero_centered ? 1u : 0u;

    if (num_layers > 0u) {
      const auto& ly0 = layers[0];
      UnivBatchRmsParamsHost rp{
          B, hidden_size, rms_norm_eps, zc, 0u,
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

    std::uint32_t max_kv_pos_batch = 0u;
    for (std::uint32_t r = 0u; r < B; ++r) max_kv_pos_batch = std::max(max_kv_pos_batch, bslots[r]->kv_pos);
    const std::uint64_t batch_kv_work = static_cast<std::uint64_t>(B) * max_kv_pos_batch;
    const std::uint32_t batch_cb_mask =
        (batch_kv_work >= 2097152ULL) ? 3u : ((batch_kv_work >= 524288ULL) ? 7u : 0xFFFFFFFFu);

    std::uint32_t row_splits[kUnivMaxBatchSlots];
    for (std::uint32_t li = 0u; li < num_layers; ++li) {
      const auto& ly = layers[li];

      // 2a. Batched Q, K, V (+ optional Muse Glimmer attn_gate) — weights read ONCE across all B!
      encode_univ_linear(*stream, *arena, x_norm, ly.q_proj, q_buf, B, px_ptr, pu_ptr);
      encode_univ_linear(*stream, *arena, x_norm, ly.k_proj, k_buf, B, px_ptr, pu_ptr);
      encode_univ_linear(*stream, *arena, x_norm, ly.v_proj, v_buf, B, px_ptr, pu_ptr);
      if (ly.attn_gate_proj.present) {
        encode_univ_linear(*stream, *arena, x_norm, ly.attn_gate_proj, attn_gate, B, px_ptr, pu_ptr);
      }
      stream->barrier();

      // 2b. Concurrent per-slot QK-norm + RoPE + KV write (0 inter-slot barriers!).
      // Sliding-window layers stay lossless BF16 (`layer_kv_mode = 0`, eliminates 75% TQ4 ALU on Glimmer).
      const std::uint32_t layer_kv_mode = this->layer_kv_mode(ly);
      {
        const float neg_log2_step = ly.has_rope
            ? static_cast<float>(-2.0 * std::log2(static_cast<double>(ly.rope_theta)) / double(head_dim))
            : 0.0f;
        const std::uint32_t layer_qk_mode =
            (qk_norm_mode == 1u) ? 1u : ((ly.q_norm.present && ly.k_norm.present) ? qk_norm_mode : 0u);
        stream->set_pipeline(psos.qk_prep);
        for (std::uint32_t r = 0u; r < B; ++r) {
          const auto& sl = *bslots[r];
          const auto& kv = sl.kv_caches[li];
          UnivBatchQkPrepParamsHost qp{
              1u, num_heads, num_kv_heads, head_dim, sl.kv_pos, kv.cap,
              ly.is_sliding ? 1u : 0u, ly.has_rope ? 1u : 0u,
              neg_log2_step, rms_norm_eps, qk_scale_factor,
              layer_qk_mode, ly.q_norm.is_f16 ? 1u : 0u, layer_kv_mode, 0u, 0u};
          const BufRef qr = slice_ref(q_buf, r * q_row_b, q_row_b);
          const BufRef kr = slice_ref(k_buf, r * kv_row_b, kv_row_b);
          const BufRef vr = slice_ref(v_buf, r * kv_row_b, kv_row_b);
          stream->set_buffer(qr, 0);
          stream->set_buffer(kr, 1);
          stream->set_buffer(vr, 2);
          stream->set_buffer(ly.q_norm.present ? ly.q_norm.buf : qr, 3);
          stream->set_buffer(ly.k_norm.present ? ly.k_norm.buf : kr, 4);
          stream->set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 5);
          stream->set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 6);
          stream->set_bytes(&qp, sizeof(qp), 7);
          stream->dispatch(MTLSizeMake(1, num_heads + 2u * num_kv_heads, 1), MTLSizeMake(32, 1, 1));
        }
        stream->barrier();
      }

      // 2c. Concurrent ragged per-slot FlashDecoding (1 barrier across all B streams!).
      {
        bool any_split = false;
        stream->set_pipeline(row_attn_mode == 1u ? psos.attn_gqa_m1 : psos.attn_split);
        for (std::uint32_t r = 0u; r < B; ++r) {
          const auto& sl = *bslots[r];
          const auto& kv = sl.kv_caches[li];
          const std::uint32_t span = ly.is_sliding
              ? std::min(sl.kv_pos + 1u, ly.sliding_window)
              : (sl.kv_pos + 1u);
          const std::uint32_t sp =
              univ_choose_attn_splits(1u, num_heads, num_kv_heads, span, row_attn_mode);
          row_splits[r] = sp;
          if (sp > 1u) any_split = true;
          UnivBatchAttnParamsHost ap{
              1u, num_heads, num_kv_heads, head_dim, sl.kv_pos, kv.cap,
              ly.is_sliding ? ly.sliding_window : 0u,
              ly.is_sliding ? 1u : 0u, layer_kv_mode, sp, attn_scale, 0u};
          const BufRef qr = slice_ref(q_buf, r * q_row_b, q_row_b);
          const BufRef aor = slice_ref(attn_out, r * q_row_b, q_row_b);
          const BufRef po = (sp > 1u) ? OxilArena::wrap(attn_partial_out, r * row_po_b, row_po_b) : aor;
          const BufRef pm = (sp > 1u) ? OxilArena::wrap(attn_partial_m, r * row_ml_b, row_ml_b) : aor;
          const BufRef pl = (sp > 1u) ? OxilArena::wrap(attn_partial_l, r * row_ml_b, row_ml_b) : aor;
          stream->set_buffer(qr, 0);
          stream->set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 1);
          stream->set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 2);
          stream->set_buffer(aor, 3);
          stream->set_buffer(po, 4);
          stream->set_buffer(pm, 5);
          stream->set_buffer(pl, 6);
          stream->set_bytes(&ap, sizeof(ap), 7);
          if (row_attn_mode == 1u) {
            stream->dispatch(
                MTLSizeMake(sp, ((gqa + 3u) / 4u) * num_kv_heads, 1), MTLSizeMake(128, 1, 1));
          } else {
            stream->dispatch(MTLSizeMake(sp, num_heads, 1), MTLSizeMake(128, 1, 1));
          }
        }
        stream->barrier();
        if (any_split) {
          stream->set_pipeline(psos.attn_reduce);
          for (std::uint32_t r = 0u; r < B; ++r) {
            const std::uint32_t sp = row_splits[r];
            if (sp <= 1u) continue;
            const auto& sl = *bslots[r];
            const auto& kv = sl.kv_caches[li];
            UnivBatchAttnParamsHost ap{
                1u, num_heads, num_kv_heads, head_dim, sl.kv_pos, kv.cap,
                ly.is_sliding ? ly.sliding_window : 0u,
                ly.is_sliding ? 1u : 0u, layer_kv_mode, sp, attn_scale, 0u};
            const BufRef aor = slice_ref(attn_out, r * q_row_b, q_row_b);
            stream->set_buffer(OxilArena::wrap(attn_partial_out, r * row_po_b, row_po_b), 0);
            stream->set_buffer(OxilArena::wrap(attn_partial_m, r * row_ml_b, row_ml_b), 1);
            stream->set_buffer(OxilArena::wrap(attn_partial_l, r * row_ml_b, row_ml_b), 2);
            stream->set_buffer(aor, 3);
            stream->set_bytes(&ap, sizeof(ap), 4);
            stream->dispatch(MTLSizeMake(1, num_heads, 1), MTLSizeMake(128, 1, 1));
          }
          stream->barrier();
        }
      }

      // 2d. Optional Muse Glimmer output gate + prescale before o_proj.
      if (ly.attn_gate_proj.present) {
        const std::uint32_t q_cols = num_heads * head_dim;
        UnivBatchElemParamsHost gp{B, q_cols, 0u, use_shared_prescale ? 1u : 0u};
        stream->set_pipeline(psos.gated_elem);
        stream->set_buffer(attn_out, 0);
        stream->set_buffer(attn_gate, 1);
        stream->set_buffer(attn_out, 2);
        stream->set_buffer(x_mma, 3);
        stream->set_buffer(x_unscale, 4);
        stream->set_bytes(&gp, sizeof(gp), 5);
        if (use_shared_prescale) {
          stream->dispatch(MTLSizeMake(1, dispatch_m, 1), MTLSizeMake(256, 1, 1));
        } else {
          stream->dispatch(MTLSizeMake((q_cols + 255u) / 256u, B, 1), MTLSizeMake(256, 1, 1));
        }
        stream->barrier();
      } else if (use_shared_prescale) {
        encode_prescale_x(
            *stream, attn_out, x_mma, x_unscale, B, static_cast<std::uint32_t>(q_dim), false);
        stream->barrier();
      }

      // 2e. Batched o_proj -> fused post_attn_norm + residual + pre_ffn_norm + prescale.
      encode_univ_linear(*stream, *arena, attn_out, ly.o_proj, proj_out, B, px_ptr, pu_ptr);
      stream->barrier();
      {
        UnivBatchPostPreParamsHost pp{
            B, hidden_size, post_norm_eps, rms_norm_eps,
            zc, ly.post_attn_norm.is_f16 ? 1u : 0u, ly.post_attn_norm.present ? 1u : 0u,
            zc, ly.pre_ffn_norm.is_f16 ? 1u : 0u, 1u,
            use_shared_prescale ? 1u : 0u, 0u};
        stream->set_pipeline(psos.post_res_prenorm);
        stream->set_buffer(proj_out, 0);
        stream->set_buffer(ly.post_attn_norm.present ? ly.post_attn_norm.buf : proj_out, 1);
        stream->set_buffer(cur_h, 2);
        stream->set_buffer(tmp_h, 3);
        stream->set_buffer(ly.pre_ffn_norm.buf, 4);
        stream->set_buffer(x_norm, 5);
        stream->set_buffer(x_mma, 6);
        stream->set_buffer(x_unscale, 7);
        stream->set_bytes(&pp, sizeof(pp), 8);
        stream->dispatch(MTLSizeMake(1, dispatch_m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      std::swap(cur_h, tmp_h);

      // 2f. Batched MLP (1-kernel fused SwiGLU/GELU for B==1 and B>=3 across M1-M6, or 2-kernel MMA).
      const std::uint32_t f_flags = (ly.gate_proj.is_f16 ? 2u : 0u) | (use_gelu_tanh ? 8u : 0u);
      const bool fused_mlp = ly.gate_proj.bits > 0u &&
          ly.gate_proj.bits == ly.up_proj.bits && ly.gate_proj.gs == ly.up_proj.gs &&
          ly.gate_proj.is_f16 == ly.up_proj.is_f16 &&
          encode_qgemm_swiglu_auto(
              *stream, *arena, x_norm,
              ly.gate_proj.w, ly.gate_proj.s, ly.gate_proj.b,
              ly.up_proj.w, ly.up_proj.s, ly.up_proj.b,
              mlp_gate, B, intermediate_size, hidden_size,
              ly.gate_proj.bits, ly.gate_proj.gs, f_flags, px_ptr, pu_ptr);
      if (fused_mlp) {
        stream->barrier();
        if (use_shared_prescale) {
          encode_prescale_x(*stream, mlp_gate, x_mma, x_unscale, B, intermediate_size, false);
          stream->barrier();
        }
      } else {
        encode_univ_linear(*stream, *arena, x_norm, ly.gate_proj, mlp_gate, B, px_ptr, pu_ptr);
        encode_univ_linear(*stream, *arena, x_norm, ly.up_proj, mlp_up, B, px_ptr, pu_ptr);
        stream->barrier();
        UnivBatchElemParamsHost ap{
            B, intermediate_size, use_gelu_tanh ? 2u : 1u, use_shared_prescale ? 1u : 0u};
        stream->set_pipeline(psos.gated_elem);
        stream->set_buffer(mlp_gate, 0);
        stream->set_buffer(mlp_up, 1);
        stream->set_buffer(mlp_gate, 2);
        stream->set_buffer(x_mma, 3);
        stream->set_buffer(x_unscale, 4);
        stream->set_bytes(&ap, sizeof(ap), 5);
        if (use_shared_prescale) {
          stream->dispatch(MTLSizeMake(1, dispatch_m, 1), MTLSizeMake(256, 1, 1));
        } else {
          stream->dispatch(MTLSizeMake((intermediate_size + 255u) / 256u, B, 1), MTLSizeMake(256, 1, 1));
        }
        stream->barrier();
      }
      encode_univ_linear(*stream, *arena, mlp_gate, ly.down_proj, proj_out, B, px_ptr, pu_ptr);
      stream->barrier();
      {
        const bool has_next_ly = (li + 1u < num_layers);
        const UnivGpuNorm& next_n = has_next_ly ? layers[li + 1u].input_norm : final_norm;
        const std::uint32_t next_zc = has_next_ly ? zc : (final_norm_zero_centered ? 1u : 0u);
        UnivBatchPostPreParamsHost pp{
            B, hidden_size, post_norm_eps, rms_norm_eps,
            zc, ly.post_ffn_norm.is_f16 ? 1u : 0u, ly.post_ffn_norm.present ? 1u : 0u,
            next_zc, next_n.is_f16 ? 1u : 0u, 1u,
            use_shared_prescale ? 1u : 0u, 0u};
        stream->set_pipeline(psos.post_res_prenorm);
        stream->set_buffer(proj_out, 0);
        stream->set_buffer(ly.post_ffn_norm.present ? ly.post_ffn_norm.buf : proj_out, 1);
        stream->set_buffer(cur_h, 2);
        stream->set_buffer(tmp_h, 3);
        stream->set_buffer(next_n.buf, 4);
        stream->set_buffer(x_norm, 5);
        stream->set_buffer(x_mma, 6);
        stream->set_buffer(x_unscale, 7);
        stream->set_bytes(&pp, sizeof(pp), 8);
        stream->dispatch(MTLSizeMake(1, dispatch_m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      std::swap(cur_h, tmp_h);
      if (batch_cb_mask != 0xFFFFFFFFu && (li + 1u) < num_layers &&
          ((li + 1u) & batch_cb_mask) == 0u) {
        stream->commit_and_wait();
        stream->begin();
        attach_residency_slots(bslots, B, false);
      }
    }

    // 3. Batched lm_head (fused GPU argmax or full [B, V] FP32 logits with softcap).
    if (!return_logits && lm_head.bits > 0u) {
      encode_lm_head_argmax(
          *stream, *arena, x_norm, lm_head.w, lm_head.s, lm_head.b,
          B, vocab_size, hidden_size, lm_head.bits, lm_head.gs,
          argmax_shared, lm_head.is_f16 ? 2u : 0u, px_ptr, pu_ptr);
    } else {
      const BufRef l_bf = OxilArena::wrap(logits_bf16_buf, 0, std::uint64_t(B) * vocab_size * 2ULL);
      const BufRef l_f32 = OxilArena::wrap(logits_f32_buf, 0, std::uint64_t(B) * vocab_size * 4ULL);
      encode_univ_linear(*stream, *arena, x_norm, lm_head, l_bf, B, px_ptr, pu_ptr);
      stream->barrier();
      UnivBatchLogitsParamsHost lp{B * vocab_size, output_multiplier, final_logit_softcap, 0u};
      stream->set_pipeline(psos.logits_f32);
      stream->set_buffer(l_bf, 0);
      stream->set_buffer(l_f32, 1);
      stream->set_bytes(&lp, sizeof(lp), 2);
      stream->dispatch(MTLSizeMake((lp.count + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
    }

    stream->commit_and_wait();
    guard.armed = false;

    for (std::uint32_t r = 0u; r < B; ++r) {
      bslots[r]->kv_pos += 1u;
    }

    if (!return_logits && lm_head.bits > 0u) {
      const auto* ids = static_cast<const std::uint32_t*>(arena->shared_ptr(0u));
      for (std::uint32_t r = 0u; r < B; ++r) out_argmax[r] = ids[r];
    } else {
      const float* lptr = static_cast<const float*>(logits_f32_buf.contents);
      if (return_logits && out_logits != nullptr) {
        std::memcpy(out_logits, lptr, std::size_t(B) * vocab_size * sizeof(float));
      }
      if (out_argmax != nullptr) {
        for (std::uint32_t r = 0u; r < B; ++r) {
          const float* row = lptr + std::size_t(r) * vocab_size;
          std::uint32_t best = 0u;
          float best_v = row[0];
          for (std::uint32_t v = 1u; v < vocab_size; ++v) {
            if (row[v] > best_v) {
              best_v = row[v];
              best = v;
            }
          }
          out_argmax[r] = best;
        }
      }
    }
  }
}

rust::Vec<std::uint32_t> oxil_metal_univ_forward_batch(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> slot_ids,
    rust::Slice<const std::uint32_t> tokens,
    bool return_logits,
    rust::Slice<float> out_logits) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t B = static_cast<std::uint32_t>(slot_ids.size());
  if (B == 0u || B > kUnivMaxBatchSlots || tokens.size() != B) {
    throw std::runtime_error(
        "oxil-metal univ: forward_batch requires 1..=32 matching slot_ids/tokens");
  }
  if (return_logits && out_logits.size() < std::size_t(B) * eng.vocab_size) {
    throw std::runtime_error("oxil-metal univ: out_logits buffer too small for forward_batch");
  }
  UnivSessionSlot* bslots[kUnivMaxBatchSlots];
  for (std::uint32_t r = 0u; r < B; ++r) {
    for (std::uint32_t p = 0u; p < r; ++p) {
      if (slot_ids[p] == slot_ids[r]) {
        throw std::runtime_error("oxil-metal univ: duplicate slot_id in forward_batch");
      }
    }
    bslots[r] = &eng.require_slot(slot_ids[r]);
  }
  rust::Vec<std::uint32_t> argmax;
  argmax.reserve(B);
  for (std::uint32_t r = 0u; r < B; ++r) argmax.push_back(0u);
  eng.run_batch_forward(
      bslots, tokens.data(), B, return_logits,
      return_logits ? out_logits.data() : nullptr, argmax.data());
  return argmax;
}

}  // namespace oxil::metal
