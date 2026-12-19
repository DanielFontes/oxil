#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <cmath>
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
  std::uint32_t pad0;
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

std::uint32_t choose_attn_splits(std::uint32_t m, std::uint32_t span) {
  if (m > 16u || span <= 512u) return 1u;
  if (span <= 2048u) return 4u;
  if (span <= 8192u) return 8u;
  if (span <= 32768u) return 16u;
  return 32u;
}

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
    bool return_logits,
    float* out_logits,
    std::uint32_t* out_argmax) {
  @autoreleasepool {
    if (m == 0u) return;
    const std::uint32_t pos_base = kv_pos;
    ensure_kv_capacity(pos_base + m);
    ensure_tok_buf(m);
    if (capture_taps && dflash.enabled) ensure_tap_buf(m);

    // Pre-determine worst-case Split-K splits so partials buffer is allocated BEFORE stream.begin().
    std::uint32_t max_splits = 1u;
    for (const auto& ly : layers) {
      const std::uint32_t span = ly.is_sliding
          ? std::min(pos_base + m, ly.sliding_window)
          : (pos_base + m);
      max_splits = std::max(max_splits, choose_attn_splits(m, span));
    }
    ensure_attn_partials(m, max_splits);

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
    BufRef x_mma{};
    BufRef x_unscale{};
    if (use_shared_prescale) {
      const std::uint64_t max_k = std::max(H, std::max(q_dim, I));
      x_mma = arena->alloc_scratch(static_cast<std::uint64_t>(m_pad) * max_k * 2ULL);
      x_unscale = arena->alloc_scratch(static_cast<std::uint64_t>(m_pad) * 4ULL);
    }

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

    for (std::uint32_t li = 0u; li < num_layers; ++li) {
      const auto& ly = layers[li];
      const auto& kv = kv_caches[li];

      // 2a. input_layernorm
      {
        UnivRmsParamsHost rp{
            m, hidden_size, rms_norm_eps, zc, 0u,
            ly.input_norm.is_f16 ? 1u : 0u, 0u, 0u};
        stream->set_pipeline(psos.rmsnorm);
        stream->set_buffer(cur_h, 0);
        stream->set_buffer(ly.input_norm.buf, 1);
        stream->set_buffer(cur_h, 2);
        stream->set_buffer(x_norm, 3);
        stream->set_bytes(&rp, sizeof(rp), 4);
        stream->dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }

      // 2b. Q, K, V (+ optional Muse Glimmer attention gate_proj) concurrently!
      // On Apple7/8 (M1/M2), prescale `x_norm` ONCE so all 4 projections run in parallel
      // with zero redundant prescales or inter-projection GPU barriers!
      const BufRef* px_ptr = nullptr;
      const BufRef* pu_ptr = nullptr;
      if (use_shared_prescale) {
        encode_prescale_x(*stream, x_norm, x_mma, x_unscale, m, hidden_size, false);
        stream->barrier();
        px_ptr = &x_mma;
        pu_ptr = &x_unscale;
      }
      encode_univ_linear(*stream, *arena, x_norm, ly.q_proj, q_buf, m, px_ptr, pu_ptr);
      encode_univ_linear(*stream, *arena, x_norm, ly.k_proj, k_buf, m, px_ptr, pu_ptr);
      encode_univ_linear(*stream, *arena, x_norm, ly.v_proj, v_buf, m, px_ptr, pu_ptr);
      if (ly.attn_gate_proj.present) {
        encode_univ_linear(*stream, *arena, x_norm, ly.attn_gate_proj, attn_gate, m, px_ptr, pu_ptr);
      }
      stream->barrier();

      // 2c. Fused Q/K norm + qk_scale_factor + RoPE + BF16/TQ4 KV write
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
            layer_qk_mode, ly.q_norm.is_f16 ? 1u : 0u, kv_mode, 0u, 0u};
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

      // 2d. Split-K FlashAttention
      {
        const std::uint32_t span = ly.is_sliding
            ? std::min(pos_base + m, ly.sliding_window)
            : (pos_base + m);
        const std::uint32_t splits = choose_attn_splits(m, span);
        UnivAttnParamsHost ap{
            m, num_heads, num_kv_heads, head_dim, pos_base, kv.cap,
            ly.is_sliding ? ly.sliding_window : 0u,
            ly.is_sliding ? 1u : 0u, kv_mode, splits, attn_scale, 0u};
        const BufRef po = (splits > 1u)
            ? OxilArena::wrap(attn_partial_out, 0, attn_partial_out.length) : attn_out;
        const BufRef pm = (splits > 1u)
            ? OxilArena::wrap(attn_partial_m, 0, attn_partial_m.length) : attn_out;
        const BufRef pl = (splits > 1u)
            ? OxilArena::wrap(attn_partial_l, 0, attn_partial_l.length) : attn_out;
        stream->set_pipeline(psos.attn_split);
        stream->set_buffer(q_buf, 0);
        stream->set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 1);
        stream->set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 2);
        stream->set_buffer(attn_out, 3);
        stream->set_buffer(po, 4);
        stream->set_buffer(pm, 5);
        stream->set_buffer(pl, 6);
        stream->set_bytes(&ap, sizeof(ap), 7);
        stream->dispatch(MTLSizeMake(splits, num_heads, m), MTLSizeMake(128, 1, 1));
        stream->barrier();
        if (splits > 1u) {
          stream->set_pipeline(psos.attn_reduce);
          stream->set_buffer(po, 0);
          stream->set_buffer(pm, 1);
          stream->set_buffer(pl, 2);
          stream->set_buffer(attn_out, 3);
          stream->set_bytes(&ap, sizeof(ap), 4);
          stream->dispatch(MTLSizeMake(1, num_heads, m), MTLSizeMake(32, 1, 1));
          stream->barrier();
        }
      }

      // 2e. Optional sigmoid output gate (Muse Glimmer): attn_out *= sigmoid(gate_proj(x_norm))
      if (ly.attn_gate_proj.present) {
        UnivElemParamsHost gp{m, num_heads * head_dim, 0u, 0u};
        stream->set_pipeline(psos.gated_elem);
        stream->set_buffer(attn_out, 0);
        stream->set_buffer(attn_gate, 1);
        stream->set_buffer(attn_out, 2);
        stream->set_bytes(&gp, sizeof(gp), 3);
        stream->dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }

      // 2f. o_proj -> optional post_attention_layernorm + residual add
      {
        const BufRef* o_px = nullptr;
        const BufRef* o_pu = nullptr;
        if (use_shared_prescale) {
          encode_prescale_x(
              *stream, attn_out, x_mma, x_unscale, m, static_cast<std::uint32_t>(q_dim), false);
          stream->barrier();
          o_px = &x_mma;
          o_pu = &x_unscale;
        }
        encode_univ_linear(*stream, *arena, attn_out, ly.o_proj, proj_out, m, o_px, o_pu);
        stream->barrier();
      }
      {
        // Note: on standard Llama/Qwen3 (no pre_ffn_norm), `post_attention_layernorm` in HF is
        // actually the pre-MLP norm (`pre_ffn_norm` is populated by loader for both cases;
        // `ly.post_attn_norm` is ONLY set for Gemma/Glimmer sandwich post-attention norm!).
        UnivRmsParamsHost rp{
            m, hidden_size, post_norm_eps, zc, 0u,
            ly.post_attn_norm.is_f16 ? 1u : 0u, 1u,
            ly.post_attn_norm.present ? 0u : 1u};
        stream->set_pipeline(psos.rmsnorm);
        stream->set_buffer(proj_out, 0);
        stream->set_buffer(ly.post_attn_norm.present ? ly.post_attn_norm.buf : proj_out, 1);
        stream->set_buffer(cur_h, 2);
        stream->set_buffer(tmp_h, 3);
        stream->set_bytes(&rp, sizeof(rp), 4);
        stream->dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      std::swap(cur_h, tmp_h);

      // 2g. pre_feedforward_layernorm + MLP gate/up + activation + down_proj
      {
        UnivRmsParamsHost rp{
            m, hidden_size, rms_norm_eps, zc, 0u,
            ly.pre_ffn_norm.is_f16 ? 1u : 0u, 0u, 0u};
        stream->set_pipeline(psos.rmsnorm);
        stream->set_buffer(cur_h, 0);
        stream->set_buffer(ly.pre_ffn_norm.buf, 1);
        stream->set_buffer(cur_h, 2);
        stream->set_buffer(x_norm, 3);
        stream->set_bytes(&rp, sizeof(rp), 4);
        stream->dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      {
        const BufRef* px_ptr = nullptr;
        const BufRef* pu_ptr = nullptr;
        if (use_shared_prescale) {
          encode_prescale_x(*stream, x_norm, x_mma, x_unscale, m, hidden_size, false);
          stream->barrier();
          px_ptr = &x_mma;
          pu_ptr = &x_unscale;
        }
        encode_univ_linear(*stream, *arena, x_norm, ly.gate_proj, mlp_gate, m, px_ptr, pu_ptr);
        encode_univ_linear(*stream, *arena, x_norm, ly.up_proj, mlp_up, m, px_ptr, pu_ptr);
        stream->barrier();
      }
      {
        UnivElemParamsHost ap{m, intermediate_size, use_gelu_tanh ? 2u : 1u, 0u};
        stream->set_pipeline(psos.gated_elem);
        stream->set_buffer(mlp_gate, 0);
        stream->set_buffer(mlp_up, 1);
        stream->set_buffer(mlp_gate, 2);
        stream->set_bytes(&ap, sizeof(ap), 3);
        stream->dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      {
        const BufRef* d_px = nullptr;
        const BufRef* d_pu = nullptr;
        if (use_shared_prescale) {
          encode_prescale_x(*stream, mlp_gate, x_mma, x_unscale, m, intermediate_size, false);
          stream->barrier();
          d_px = &x_mma;
          d_pu = &x_unscale;
        }
        encode_univ_linear(*stream, *arena, mlp_gate, ly.down_proj, proj_out, m, d_px, d_pu);
        stream->barrier();
      }
      {
        UnivRmsParamsHost rp{
            m, hidden_size, post_norm_eps, zc, 0u,
            ly.post_ffn_norm.is_f16 ? 1u : 0u, 1u,
            ly.post_ffn_norm.present ? 0u : 1u};
        stream->set_pipeline(psos.rmsnorm);
        stream->set_buffer(proj_out, 0);
        stream->set_buffer(ly.post_ffn_norm.present ? ly.post_ffn_norm.buf : proj_out, 1);
        stream->set_buffer(cur_h, 2);
        stream->set_buffer(tmp_h, 3);
        stream->set_bytes(&rp, sizeof(rp), 4);
        stream->dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      std::swap(cur_h, tmp_h);

      // 2h. Optional DFlash-2 target hidden-state tap (exact layer output post-residual!).
      if (capture_taps && dflash.enabled) {
        for (std::uint32_t ti = 0u; ti < dflash.target_layer_ids.size(); ++ti) {
          if (dflash.target_layer_ids[ti] == li) {
            UnivTapCopyParamsHost tp{m, hidden_size, static_cast<std::uint32_t>(dflash.target_layer_ids.size()), ti};
            stream->set_pipeline(psos.tap_copy);
            stream->set_buffer(cur_h, 0);
            stream->set_buffer(OxilArena::wrap(dflash.tap_buf, 0, dflash.tap_buf.length), 1);
            stream->set_bytes(&tp, sizeof(tp), 2);
            stream->dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
            stream->barrier();
            break;
          }
        }
      }
    }

    // 3. Final RMSNorm (`final_norm_zero_centered == false` for Muse Glimmer / Llama / Qwen3!)
    const bool need_head = (out_argmax != nullptr || return_logits);
    if (need_head) {
      const std::uint32_t head_m = (out_argmax != nullptr && !return_logits && m > 16u) ? 1u : m;
      const BufRef head_src = (head_m == 1u && m > 1u)
          ? BufRef{cur_h.mtl_buf, cur_h.offset + std::uint64_t(m - 1u) * H * 2ULL, H * 2ULL}
          : cur_h;
      {
        UnivRmsParamsHost rp{
            head_m, hidden_size, rms_norm_eps,
            final_norm_zero_centered ? 1u : 0u, 0u,
            final_norm.is_f16 ? 1u : 0u, 0u, 0u};
        stream->set_pipeline(psos.rmsnorm);
        stream->set_buffer(head_src, 0);
        stream->set_buffer(final_norm.buf, 1);
        stream->set_buffer(head_src, 2);
        stream->set_buffer(x_norm, 3);
        stream->set_bytes(&rp, sizeof(rp), 4);
        stream->dispatch(MTLSizeMake(1, head_m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      if (!return_logits && lm_head.bits > 0u) {
        // Ultra-fast 2-stage fused lm_head + argmax (zero 800 KB logits transfer!).
        // Note: `output_multiplier > 0` and `softcap * tanh(x / softcap)` are strictly monotone!
        encode_lm_head_argmax(
            *stream, *arena, x_norm, lm_head.w, lm_head.s, lm_head.b,
            head_m, vocab_size, hidden_size, lm_head.bits, lm_head.gs,
            argmax_shared, lm_head.is_f16 ? 2u : 0u);
      } else {
        const BufRef l_bf = OxilArena::wrap(logits_bf16_buf, 0, std::uint64_t(head_m) * vocab_size * 2ULL);
        const BufRef l_f32 = OxilArena::wrap(logits_f32_buf, 0, std::uint64_t(head_m) * vocab_size * 4ULL);
        const BufRef* h_px = nullptr;
        const BufRef* h_pu = nullptr;
        if (use_shared_prescale && head_m > 2u) {
          encode_prescale_x(*stream, x_norm, x_mma, x_unscale, head_m, hidden_size, false);
          stream->barrier();
          h_px = &x_mma;
          h_pu = &x_unscale;
        }
        encode_univ_linear(*stream, *arena, x_norm, lm_head, l_bf, head_m, h_px, h_pu);
        stream->barrier();
        UnivLogitsParamsHost lp{head_m * vocab_size, output_multiplier, final_logit_softcap, 0u};
        stream->set_pipeline(psos.logits_f32);
        stream->set_buffer(l_bf, 0);
        stream->set_buffer(l_f32, 1);
        stream->set_bytes(&lp, sizeof(lp), 2);
        stream->dispatch(MTLSizeMake((lp.count + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
      }
    }

    stream->commit_and_wait();
    guard.armed = false;

    kv_pos = pos_base + m;
    if (capture_taps && dflash.enabled) {
      dflash.last_tap_tokens = m;
      dflash.last_tap_start_pos = static_cast<std::int32_t>(pos_base);
    }

    if (need_head) {
      const std::uint32_t head_m = (out_argmax != nullptr && !return_logits && m > 16u) ? 1u : m;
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

std::uint32_t oxil_metal_univ_prefill(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> token_ids,
    bool return_logits,
    rust::Slice<float> out_logits) {
  auto& eng = require_univ_engine(handle);
  if (token_ids.empty()) throw std::runtime_error("oxil-metal univ: empty prefill token_ids");
  if (return_logits && out_logits.size() < eng.vocab_size) {
    throw std::runtime_error("oxil-metal univ: out_logits buffer too small");
  }
  constexpr std::uint32_t kChunk = 256u;
  const std::uint32_t total = static_cast<std::uint32_t>(token_ids.size());
  std::uint32_t next_tok = 0u;

  for (std::uint32_t off = 0u; off < total; off += kChunk) {
    const std::uint32_t len = std::min(kChunk, total - off);
    const bool is_last = (off + len == total);
    // Only capture DFlash taps for the tail window that fits inside DFlash's ring buffer!
    const bool capture = eng.dflash.enabled && (total - off <= eng.dflash.max_ctx + kChunk);
    if (is_last && return_logits) {
      // Run last chunk up to last-1 without logits, then last token with logits (or full last chunk if len == 1).
      if (len > 1u) {
        eng.run_target_forward(token_ids.data() + off, len - 1u, capture, false, nullptr, nullptr);
        if (capture) eng.scatter_dflash_taps(len - 1u, eng.dflash.last_tap_start_pos);
      }
      eng.run_target_forward(
          token_ids.data() + off + len - 1u, 1u, capture, true, out_logits.data(), &next_tok);
      if (capture) eng.scatter_dflash_taps(1u, eng.dflash.last_tap_start_pos);
    } else {
      eng.run_target_forward(
          token_ids.data() + off, len, capture, false, nullptr, is_last ? &next_tok : nullptr);
      if (capture) eng.scatter_dflash_taps(len, eng.dflash.last_tap_start_pos);
    }
  }
  return next_tok;
}

rust::Vec<std::uint32_t> oxil_metal_univ_decode_step(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> token_ids,
    bool return_logits,
    rust::Slice<float> out_logits) {
  auto& eng = require_univ_engine(handle);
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
      token_ids.data(), m, eng.dflash.enabled, return_logits,
      return_logits ? out_logits.data() : nullptr, argmax.data());
  // For standard M=1 decode with DFlash enabled, caller commits via dflash_commit(n_accepted).
  return argmax;
}

}  // namespace oxil::metal
