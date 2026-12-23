#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"
#include "oxil_univ_fusion.hpp"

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

// Attention kernel mode: 0 = scalar split, 1 = vectorized GQA M=1, 2 = BQ=16 MMA, 3 = BQ=64/32 prefill MMA.
std::uint32_t univ_choose_attn_splits(
    std::uint32_t m, std::uint32_t n_q, std::uint32_t n_kv, std::uint32_t span, std::uint32_t mode) {
  const auto& caps = OxilContext::instance().caps();
  const std::uint32_t gpu_cores = std::max<std::uint32_t>(caps.gpu_cores, 8u);
  const std::uint32_t gqa = std::max(1u, n_q / std::max(1u, n_kv));
  if (mode == 0u) {
    if (span <= 512u) return 1u;
    const std::uint32_t target = std::clamp(gpu_cores * 4u, 32u, 320u);
    const std::uint32_t base = std::max(1u, m * n_q);
    if (base >= target) return 1u;
    const std::uint32_t need = (target + base - 1u) / base;
    const std::uint32_t cap_sp = (m > 16u) ? 4u : 32u;
    return std::clamp(need, 1u, std::min<std::uint32_t>(cap_sp, std::max(1u, span / 256u)));
  }
  if (mode == 3u) {
    const std::uint32_t bq = 64u;
    const std::uint32_t base_tgs = ((m * gqa + bq - 1u) / bq) * n_kv;
    const std::uint32_t target = std::clamp(gpu_cores * 2u, 16u, 160u);
    if (base_tgs >= target || span <= 512u) return 1u;
    const std::uint32_t need = (target + base_tgs - 1u) / base_tgs;
    const std::uint32_t cap_sp = (span <= 4096u) ? 2u : 4u;
    return std::clamp(need, 1u, std::min(cap_sp, std::max(1u, span / 512u)));
  }
  const std::uint32_t base_tgs = (mode == 2u)
      ? (((m * gqa + 15u) / 16u) * n_kv)
      : (m * ((gqa + 3u) / 4u) * n_kv);
  const std::uint32_t target = std::clamp(gpu_cores * 4u, 32u, 320u);
  const std::uint32_t min_keys = (mode == 2u) ? 512u : 256u;
  if (base_tgs >= target || span <= min_keys) return 1u;
  const std::uint32_t need = (target + base_tgs - 1u) / base_tgs;
  const std::uint32_t max_sp = (mode == 2u) ? 16u : 32u;
  return std::clamp(need, 1u, std::min(max_sp, std::max(1u, span / min_keys)));
}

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
    std::uint32_t* out_argmax, bool tree, float sparse_temp) {
  @autoreleasepool {
    if (m == 0u) return;
    auto& sl = active_slot();
    const std::uint32_t pos_base = sl.kv_pos;
    ensure_slot_kv_capacity(sl, pos_base + m);
    ensure_tok_buf(m);
    if (capture_taps && dflash.enabled) ensure_tap_buf(m);
    const std::uint32_t head_m_pre = only_last_head ? 1u : m;
    if (return_logits || lm_head.bits == 0u) ensure_logits_buf(head_m_pre);

    const std::uint32_t gqa = std::max(1u, num_heads / std::max(1u, num_kv_heads));
    const bool d_ok = (head_dim == 64u || head_dim == 128u);
    // Mode 3 (BQ=64 TG=512 prefill MMA) for prefill chunks (`m >= 16 && m*gqa >= 64`, 4x fewer KV reads!);
    // Mode 2 (BQ=16 TG=128 MMA) for speculative verify (`m > 1 && m*gqa >= 8`);
    // Mode 1 (vectorized GQA-4) for `m == 1` decode (4x less KV traffic + coalesced loads!).
    static const bool long_enabled = [] {
      const char* flag = std::getenv("OXIL_UNIV_LONG_ATTN");
      return flag && std::strcmp(flag, "1") == 0;
    }();
    const bool wide = long_enabled && !reference_forward && !only_last_head && pos_base >= 8192u &&
                      gqa == 16u && m >= 4u && head_dim == 128u;
    const std::uint32_t attn_mode = !d_ok ? 0u
        : ((tree || wide || (m >= 16u && m * gqa >= 64u))
            ? 3u
            : ((m > 1u && m * gqa >= 8u) ? 2u : ((head_dim == 128u && gqa >= 2u) ? 1u : 0u)));
    const bool use_bq32 = psos.attn_prefill.maxTotalThreadsPerThreadgroup < 512u ||
                          (tree && m < 8u && !wide);
    const auto choose_splits = [&](unsigned span) {
      if (!wide || span < 8192u) return univ_choose_attn_splits(m, num_heads, num_kv_heads, span, attn_mode);
      const auto bq = use_bq32 ? 32u : 64u;
      const auto groups = ((m * gqa + bq - 1u) / bq) * num_kv_heads;
      const auto goal = std::max(16u, OxilContext::instance().caps().gpu_cores * 2u);
      return std::clamp((goal + groups - 1u) / groups, 1u, std::min(span / 1024u, 16u));
    };
    std::uint32_t max_splits = 1u;
    for (const auto& ly : layers) {
      const std::uint32_t span = ly.is_sliding
          ? std::min(pos_base + m, ly.sliding_window)
          : (pos_base + m);
      max_splits = std::max(max_splits, choose_splits(span));
    }
    ensure_attn_partials(m, max_splits, true);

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
    const bool fuse_final_norm = need_head && (!only_last_head || m == 1u) && (num_layers > 0u);
    const bool final_emit_prescale = use_shared_prescale;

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
      // pre-scaled `x_norm`/`x_mma` from layer-0 norm or previous layer's fused post+pre norm!
      encode_univ_group(*this, x_norm, m, px_ptr, pu_ptr, {
          {ly.q_proj, q_buf}, {ly.k_proj, k_buf}, {ly.v_proj, v_buf}, {ly.attn_gate_proj, attn_gate}});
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
            layer_qk_mode, ly.q_norm.is_f16 ? 1u : 0u, kv_mode,
            tree ? dflash.tree.depths[0] : 0u, tree ? dflash.tree.depths[1] : 0u};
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

      // 2d. GQA+M simdgroup_matrix FlashAttention-2 (or Split-K fallback for D=256 / tiny M*GQA)
      {
        const std::uint32_t span = ly.is_sliding
            ? std::min(pos_base + m, ly.sliding_window)
            : (pos_base + m);
        const std::uint32_t splits = choose_splits(span);
        UnivAttnParamsHost ap{
            m, num_heads, num_kv_heads, head_dim, pos_base, kv.cap,
            ly.is_sliding ? ly.sliding_window : 0u,
            ly.is_sliding ? 1u : 0u, kv_mode, splits, attn_scale, tree ? 1u : 0u};
        const BufRef po = (splits > 1u)
            ? OxilArena::wrap(attn_partial_out, 0, attn_partial_out.length) : attn_out;
        const BufRef pm = (splits > 1u)
            ? OxilArena::wrap(attn_partial_m, 0, attn_partial_m.length) : attn_out;
        const BufRef pl = (splits > 1u)
            ? OxilArena::wrap(attn_partial_l, 0, attn_partial_l.length) : attn_out;
        stream->set_pipeline(
            attn_mode == 3u ? (use_bq32 ? psos.attn_prefill_bq32 : psos.attn_prefill)
                            : (attn_mode == 2u ? psos.attn_mma
                                               : (attn_mode == 1u ? psos.attn_gqa_m1 : psos.attn_split)));
        stream->set_buffer(q_buf, 0);
        stream->set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 1);
        stream->set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 2);
        stream->set_buffer(attn_out, 3);
        stream->set_buffer(po, 4);
        stream->set_buffer(pm, 5);
        stream->set_buffer(pl, 6);
        stream->set_bytes(&ap, sizeof(ap), 7);
        if (attn_mode == 3u) {
          stream->set_bytes(dflash.tree.ancestors, sizeof(dflash.tree.ancestors), 8);
          const std::uint32_t bq = use_bq32 ? 32u : 64u;
          const std::uint32_t q_tiles = (m * gqa + bq - 1u) / bq;
          stream->dispatch(MTLSizeMake(splits, q_tiles, num_kv_heads), MTLSizeMake(use_bq32 ? 256 : 512, 1, 1));
        } else if (attn_mode == 2u) {
          const std::uint32_t q_tiles = (m * gqa + 15u) / 16u;
          stream->dispatch(MTLSizeMake(splits, q_tiles, num_kv_heads), MTLSizeMake(128, 1, 1));
        } else if (attn_mode == 1u) {
          stream->dispatch(MTLSizeMake(splits, ((gqa + 3u) / 4u) * num_kv_heads, m), MTLSizeMake(128, 1, 1));
        } else {
          stream->dispatch(MTLSizeMake(splits, num_heads, m), MTLSizeMake(128, 1, 1));
        }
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

      // 2e. Optional sigmoid output gate (Muse Glimmer) + fused prescale before o_proj!
      if (ly.attn_gate_proj.present) {
        const std::uint32_t q_cols = num_heads * head_dim;
        UnivElemParamsHost gp{m, q_cols, 0u, use_shared_prescale ? 1u : 0u};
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
          stream->dispatch(MTLSizeMake((q_cols + 255u) / 256u, m, 1), MTLSizeMake(256, 1, 1));
        }
        stream->barrier();
      } else if (use_shared_prescale) {
        encode_prescale_x(
            *stream, attn_out, x_mma, x_unscale, m, static_cast<std::uint32_t>(q_dim), false);
        stream->barrier();
      }

      // 2f. o_proj -> FUSED (post_attention_layernorm + residual) + pre_ffn_norm + prescale!
      encode_univ_linear(*stream, *arena, attn_out, ly.o_proj, proj_out, m, px_ptr, pu_ptr);
      stream->barrier();
      {
        UnivPostPreParamsHost pp{
            m, hidden_size, post_norm_eps, rms_norm_eps,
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

      // 2g. MLP gate/up + activation (1-kernel fused Q4 M=1 SwiGLU/GELU or 2-kernel MMA) + down_proj
      if (m == 1u && ly.gate_proj.bits == 4u && ly.up_proj.bits == 4u &&
          ly.gate_proj.gs == ly.up_proj.gs && ly.gate_proj.is_f16 == ly.up_proj.is_f16 &&
          (ly.gate_proj.w.offset % 8u) == 0u && (ly.up_proj.w.offset % 8u) == 0u &&
          (hidden_size & 255u) == 0u) {
        const std::uint32_t f_flags =
            (ly.gate_proj.is_f16 ? 2u : 0u) | (use_gelu_tanh ? 8u : 0u);
        encode_q4_m1_swiglu(
            *stream, x_norm,
            ly.gate_proj.w, ly.gate_proj.s, ly.gate_proj.b,
            ly.up_proj.w, ly.up_proj.s, ly.up_proj.b,
            mlp_gate, intermediate_size, hidden_size, ly.gate_proj.gs, f_flags);
        stream->barrier();
      } else if (use_gelu_tanh || !encode_univ_swiglu(
          *this, x_norm, m, px_ptr, pu_ptr, ly.gate_proj, ly.up_proj, mlp_gate)) {
        encode_univ_linear(*stream, *arena, x_norm, ly.gate_proj, mlp_gate, m, px_ptr, pu_ptr);
        encode_univ_linear(*stream, *arena, x_norm, ly.up_proj, mlp_up, m, px_ptr, pu_ptr);
        stream->barrier();
        {
          UnivElemParamsHost ap{
              m, intermediate_size, use_gelu_tanh ? 2u : 1u, use_shared_prescale ? 1u : 0u};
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
            stream->dispatch(MTLSizeMake((intermediate_size + 255u) / 256u, m, 1), MTLSizeMake(256, 1, 1));
          }
          stream->barrier();
        }
      }
      encode_univ_linear(*stream, *arena, mlp_gate, ly.down_proj, proj_out, m, px_ptr, pu_ptr);
      stream->barrier();
      {
        const bool has_next_ly = (li + 1u < num_layers);
        const bool do_next = has_next_ly || fuse_final_norm;
        const bool do_pre = has_next_ly ? use_shared_prescale : (fuse_final_norm && final_emit_prescale);
        const UnivGpuNorm& next_n = has_next_ly ? layers[li + 1u].input_norm : final_norm;
        const std::uint32_t next_zc = has_next_ly ? zc : (final_norm_zero_centered ? 1u : 0u);
        UnivPostPreParamsHost pp{
            m, hidden_size, post_norm_eps, rms_norm_eps,
            zc, ly.post_ffn_norm.is_f16 ? 1u : 0u, ly.post_ffn_norm.present ? 1u : 0u,
            next_zc, next_n.is_f16 ? 1u : 0u, do_next ? 1u : 0u,
            do_pre ? 1u : 0u, 0u};
        stream->set_pipeline(psos.post_res_prenorm);
        stream->set_buffer(proj_out, 0);
        stream->set_buffer(ly.post_ffn_norm.present ? ly.post_ffn_norm.buf : proj_out, 1);
        stream->set_buffer(cur_h, 2);
        stream->set_buffer(tmp_h, 3);
        stream->set_buffer(do_next ? next_n.buf : proj_out, 4);
        stream->set_buffer(x_norm, 5);
        stream->set_buffer(x_mma, 6);
        stream->set_buffer(x_unscale, 7);
        stream->set_bytes(&pp, sizeof(pp), 8);
        stream->dispatch(MTLSizeMake(1, do_pre ? m_pad : m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      std::swap(cur_h, tmp_h);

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
        const std::uint32_t split_mask = (pos_base >= 262144u || work >= 128000000ULL)
            ? 0u
            : ((pos_base >= 131072u) ? 1u : 3u);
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
        const BufRef l_f32 = OxilArena::wrap(logits_f32_buf, 0, std::uint64_t(head_m) * vocab_size * 4ULL);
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
        UnivLogitsParamsHost lp{head_m * vocab_size, output_multiplier, final_logit_softcap, 0u};
        stream->set_pipeline(psos.logits_f32);
        stream->set_buffer(l_bf, 0);
        stream->set_buffer(l_f32, 1);
        stream->set_bytes(&lp, sizeof(lp), 2);
        stream->dispatch(MTLSizeMake((lp.count + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
        if (sparse_temp > 0.0f) {
          stream->barrier();
          stream->set_pipeline(get_univ_candidates());
          stream->set_buffer(l_f32, 0);
          stream->set_buffer(arena->shared_ref(0, head_m * kCandidateStride * 4ULL), 1);
          stream->set_bytes(&vocab_size, sizeof(vocab_size), 2);
          stream->set_bytes(&sparse_temp, sizeof(sparse_temp), 3);
          stream->dispatch(MTLSizeMake(head_m, 1, 1), MTLSizeMake(256, 1, 1));
        }
      }
    }

    stream->commit_and_wait();
    guard.armed = false;

    sl.kv_pos = pos_base + m;
    if (capture_taps && dflash.enabled) {
      dflash.last_tap_tokens = m;
      if (!tree) dflash.tree.size = 0;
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

void warmup_univ_engine(UnivEngineImpl& eng) {
  @autoreleasepool {
    if (eng.num_layers == 0u) return;
    // 1. Pre-compile every unique (bits, gs) across target, lm_head, and DFlash layers.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> warmed;
    auto maybe_warm = [&](const UnivGpuLinear& lin) {
      if (!lin.present) return;
      const auto key = std::make_pair(lin.bits, lin.gs);
      if (std::find(warmed.begin(), warmed.end(), key) == warmed.end()) {
        warmed.push_back(key);
        warmup_qgemm_psos(lin.bits, lin.gs);
      }
    };
    for (const auto& ly : eng.layers) {
      maybe_warm(ly.q_proj); maybe_warm(ly.k_proj); maybe_warm(ly.v_proj); maybe_warm(ly.o_proj);
      maybe_warm(ly.gate_proj); maybe_warm(ly.up_proj); maybe_warm(ly.down_proj);
    }
    maybe_warm(eng.lm_head);
    if (eng.dflash.enabled) {
      maybe_warm(eng.dflash.fc);
      for (const auto& dly : eng.dflash.layers) {
        maybe_warm(dly.q_proj); maybe_warm(dly.k_proj); maybe_warm(dly.v_proj); maybe_warm(dly.o_proj);
        maybe_warm(dly.gate_proj); maybe_warm(dly.up_proj); maybe_warm(dly.down_proj);
      }
    }
    OxilContext::instance().flush_binary_archive();

    // 2. Execute 1-token dummy residency touch (warms Metal residency sets & page tables) and reset!
    std::uint32_t tok0 = 0u;
    std::uint32_t out0 = 0u;
    eng.run_target_forward(&tok0, 1u, eng.dflash.enabled, true, false, nullptr, &out0);
    if (eng.dflash.enabled) {
      eng.scatter_dflash_taps(1u, 0);
      std::uint32_t dummy_draft[16] = {};
      const std::uint32_t b = std::min(eng.dflash.block_size, 8u);
      eng.run_dflash_draft(0u, std::max(2u, b), dummy_draft);
    }
    eng.reset_slot_locked(eng.active_slot(), false);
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
          return_logits ? out_logits.data() : nullptr, &next_tok);
    } else {
      eng.run_target_forward(
          token_ids.data() + off, len, capture, true, false, nullptr, nullptr);
    }
    if (capture) eng.scatter_dflash_taps(len, eng.dflash.last_tap_start_pos);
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
        (is_last && return_logits) ? out_logits.data() : nullptr, is_last ? &next_tok : nullptr);
    if (capture) eng.scatter_dflash_taps(len, eng.dflash.last_tap_start_pos);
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
