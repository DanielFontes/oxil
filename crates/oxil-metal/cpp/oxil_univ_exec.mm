#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"
#include "oxil_univ_fusion.hpp"
#include "oxil_attn_nax.hpp"
#include "oxil_qgemm_a9_reg.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"
#include "shaders/univ_attn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

namespace {

struct UnivEmbedParamsHost {
  std::uint32_t M, H, bits, gs, is_f16, weightless_norm;
  float eps, embed_scale;
};
struct UnivRmsParamsHost {
  std::uint32_t M, H;
  float eps;
  std::uint32_t zero_centered, weightless, is_f16, has_residual, skip_norm, emit_prescale;
  std::uint32_t pad0, pad1, pad2;
};
struct UnivPostPreParamsHost {
  std::uint32_t M, H;
  float post_eps, next_eps;
  std::uint32_t post_zc, post_f16, has_post_norm, next_zc, next_f16, has_next_norm, emit_prescale, pad0;
};
struct UnivElemParamsHost { std::uint32_t rows, cols, mode, emit_prescale; };
struct UnivTapCopyParamsHost { std::uint32_t M, H, num_taps, tap_idx; };
struct UnivLogitsParamsHost { std::uint32_t count; float mult, softcap; std::uint32_t pad0; };

void observe_tail_vocab(UnivSessionSlot& sl, const std::uint32_t* ids, std::size_t n) {
  const std::size_t start = (n > 64u) ? (n - 64u) : 0u;
  for (std::size_t i = start; i < n; ++i) sl.vocab_win.observe(ids[i]);
}

bool compute_l2_multipass(
    const UnivEngineImpl& eng, const UnivGpuLayer& ly, std::uint32_t sm, std::uint32_t spos,
    std::uint32_t smode, std::uint32_t splits, bool tree_active, std::uint32_t gqa,
    std::uint32_t& out_pass_pages, std::uint32_t& out_total_pages) {
  if (smode != 3u || ly.is_sliding || splits != 1u || tree_active) return false;
  const bool use_bq32 = (eng.psos.attn_prefill.maxTotalThreadsPerThreadgroup < 512u);
  const std::uint32_t bq = use_bq32 ? 32u : 64u;
  const std::uint32_t q_tiles = (sm * gqa + bq - 1u) / bq;
  const std::uint32_t total_tgs = q_tiles * eng.num_kv_heads;
  const std::uint32_t resident_tgs = std::max<std::uint32_t>(OxilContext::instance().caps().gpu_cores, 8u);
  if (total_tgs < 4u * resident_tgs) return false;
  const std::uint32_t kv_hb = univ_kv_head_bytes(eng.head_dim, eng.layer_kv_mode(ly));
  const std::uint32_t page_bytes = std::max<std::uint32_t>(64u * kv_hb, 1u);
  const std::uint32_t active_kvh = std::min(
      eng.num_kv_heads, std::max(1u, (resident_tgs + q_tiles - 1u) / std::max(1u, q_tiles)));
  const std::uint32_t pass_pages =
      std::clamp<std::uint32_t>((3u << 20) / std::max(1u, page_bytes * active_kvh), 16u, 512u);
  const std::uint32_t total_pages = (spos + sm + 31u) >> 5u;
  if (total_pages < 2u * pass_pages) return false;
  out_pass_pages = pass_pages;
  out_total_pages = total_pages;
  return true;
}

std::uint32_t univ_prefill_chunk_cap(const UnivEngineImpl& eng) {
  const std::uint64_t q_dim = std::uint64_t(eng.num_heads) * eng.head_dim;
  const std::uint64_t prescale_row = OxilContext::instance().caps().has_metal32_bfloat
      ? 0ULL : std::max<std::uint64_t>(eng.hidden_size, std::max<std::uint64_t>(q_dim, eng.intermediate_size));
  const std::uint64_t row_est =
      (std::uint64_t(eng.hidden_size) * 4u + q_dim * 3u +
       std::uint64_t(eng.intermediate_size) * 3u + prescale_row + 4096u) * 2ULL;
  const std::uint64_t arena_cap = eng.arena ? eng.arena->private_capacity() : (256ULL << 20);
  const std::uint32_t min_chunk = (arena_cap <= (128ULL << 20)) ? 128u : 256u;
  const std::uint32_t max_chunk = (row_est > (180ULL << 10)) ? 512u : 1024u;
  return std::clamp<std::uint32_t>(
      static_cast<std::uint32_t>(((arena_cap * 7ULL) / 8ULL) / std::max<std::uint64_t>(row_est, 1ULL)),
      min_chunk, max_chunk);
}

void encode_post_res_prenorm(
    OxilCommandStream& s, id<MTLComputePipelineState> pso,
    const BufRef& proj, const UnivGpuNorm& post_n, const BufRef& res_in, const BufRef& res_out,
    const UnivGpuNorm& next_n, bool do_next, const BufRef& x_norm, const BufRef& x_mma, const BufRef& x_un,
    std::uint32_t sm, std::uint32_t H, float peps, float neps, std::uint32_t pzc, std::uint32_t nzc,
    std::uint32_t emit_pre, std::uint32_t m_pad) {
  UnivPostPreParamsHost pp{
      sm, H, peps, neps, pzc, post_n.is_f16 ? 1u : 0u, post_n.present ? 1u : 0u,
      nzc, next_n.is_f16 ? 1u : 0u, do_next ? 1u : 0u, emit_pre, 0u};
  s.set_pipeline(pso);
  s.set_buffer(proj, 0); s.set_buffer(post_n.present ? post_n.buf : proj, 1);
  s.set_buffer(res_in, 2); s.set_buffer(res_out, 3);
  s.set_buffer(do_next ? next_n.buf : proj, 4); s.set_buffer(x_norm, 5);
  s.set_buffer(x_mma, 6); s.set_buffer(x_un, 7); s.set_bytes(&pp, sizeof(pp), 8);
  s.dispatch(MTLSizeMake(1, emit_pre != 0u ? m_pad : sm, 1), MTLSizeMake(256, 1, 1));
  s.barrier();
}

void encode_gated_elem(
    OxilCommandStream& s, id<MTLComputePipelineState> pso,
    const BufRef& a, const BufRef& b, const BufRef& out, const BufRef& x_mma, const BufRef& x_un,
    std::uint32_t rows, std::uint32_t cols, std::uint32_t mode, std::uint32_t emit_pre, std::uint32_t disp_m) {
  UnivElemParamsHost gp{rows, cols, mode, emit_pre};
  s.set_pipeline(pso);
  s.set_buffer(a, 0); s.set_buffer(b, 1); s.set_buffer(out, 2);
  s.set_buffer(x_mma, 3); s.set_buffer(x_un, 4); s.set_bytes(&gp, sizeof(gp), 5);
  s.dispatch(emit_pre != 0u ? MTLSizeMake(1, disp_m, 1) : MTLSizeMake((cols + 255u) / 256u, rows, 1), MTLSizeMake(256, 1, 1));
  s.barrier();
}

}  // namespace

void UnivEngineImpl::run_target_forward(
    const std::uint32_t* tokens, std::uint32_t m, bool capture_taps, bool only_last_head,
    bool return_logits, float* out_logits, std::uint32_t* out_argmax,
    bool inline_scatter_taps, const std::int8_t* parents,
    const UnivTreeKickCfg* kick_cfg, const UnivSampleCfg* sample_cfg, float sparse_temp) {
  @autoreleasepool {
    if (m == 0u) return;
    drain_draft_ahead_locked();

    std::uint32_t depth_packed[2] = {}, tree_mask_packed[8] = {};
    const bool tree_active = pack_univ_tree(parents, m, depth_packed, tree_mask_packed);
    const bool want_sample =
        (sample_cfg != nullptr && sample_cfg->rows != nullptr && sample_cfg->num_rows > 0u);
    const bool want_kick =
        (kick_cfg != nullptr && kick_cfg->out != nullptr && dflash.enabled && (lm_head.bits > 0u || want_sample));
    const bool cap_taps = (capture_taps || want_kick) && dflash.enabled;
    if (cap_taps && !parents) dflash.tree.size = 0;

    auto& sl = active_slot();
    const std::uint32_t pos_base = sl.kv_pos;
    // Benchmark only blocks comparable to the short-context calibration.
    const bool monitor = splash && m == 512 && pos_base < 4096 && cap_taps && !parents;
    const auto started = monitor ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    ensure_slot_kv_capacity(sl, pos_base + m);
    ensure_tok_buf(m);
    if (cap_taps) {
      ensure_tap_buf(m);
      if (inline_scatter_taps || want_kick) ensure_slot_dflash_ring(sl);
    }
    const std::uint32_t head_m_pre = only_last_head ? 1u : m;
    if (return_logits || want_sample || lm_head.bits == 0u) ensure_logits_buf(head_m_pre);
    if (want_kick) ensure_logits_buf(std::clamp(kick_cfg->draft_block_size, 2u, std::min(dflash.block_size, 32u)));

    const std::uint32_t gqa = std::max(1u, num_heads / std::max(1u, num_kv_heads));
    const bool d_ok = (head_dim == 64u || head_dim == 128u);
    static const bool long_enabled = glimmer_enabled("OXIL_UNIV_LONG_ATTN");
    const bool wide = long_enabled && !tree_active && !reference_forward && !only_last_head && pos_base >= 8192u &&
        gqa == 16u && m >= 4u && head_dim == 128u && !layers.empty() && layers.front().attn_gate_proj.present;
    const std::uint32_t attn_mode = !d_ok ? 0u
        : ((wide || (!tree_active && m >= 16u && m * gqa >= 64u)) ? 3u
            : ((m > 1u && m * gqa >= 8u) ? 2u : ((!tree_active && head_dim == 128u && gqa >= 2u) ? 1u : 0u)));
    const bool compact_last_layer =
        (m > 1u) && only_last_head && !cap_taps && !tree_active && !want_kick && !want_sample && (num_layers > 0u);
    const std::uint32_t m1_attn_mode = (head_dim == 128u && gqa >= 2u) ? 1u : 0u;

    std::uint32_t max_m_splits = 0u;
    for (std::uint32_t li = 0u; li < num_layers; ++li) {
      const auto& ly = layers[li];
      const std::uint32_t span = ly.is_sliding ? std::min(pos_base + m, ly.sliding_window) : (pos_base + m);
      if (compact_last_layer && li + 1u == num_layers) {
        if (out_argmax != nullptr || return_logits) {
          const std::uint32_t sp = univ_choose_attn_splits(1u, num_heads, num_kv_heads, span, m1_attn_mode);
          if (sp > 1u) max_m_splits = std::max(max_m_splits, sp);
        }
      } else {
        const std::uint32_t sp = univ_choose_attn_splits(m, num_heads, num_kv_heads, span, attn_mode);
        std::uint32_t pp = 0u, tp = 0u;
        if (sp > 1u) max_m_splits = std::max(max_m_splits, m * sp);
        else if (compute_l2_multipass(*this, ly, m, pos_base, attn_mode, sp, tree_active, gqa, pp, tp)) {
          max_m_splits = std::max(max_m_splits, m);
        }
      }
    }
    if (max_m_splits > 0u) ensure_attn_partials(max_m_splits, 1u, true);

    std::memcpy(tok_ids_buf.contents, tokens, std::size_t(m) * sizeof(std::uint32_t));
    arena->reset_scratch();
    const std::uint64_t H = hidden_size, I = intermediate_size;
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

    const bool has_bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
    const bool use_nax_pre_base = stream->using_metal4() && oxil_attn_nax_prefill_ok() &&
        (head_dim == 128u || head_dim == 256u) && !tree_active && m >= 16u && m * gqa >= 32u;
    const bool use_nax_dec_base = stream->using_metal4() && oxil_attn_nax_decode_ok() &&
        (head_dim == 128u || head_dim == 256u) && !use_nax_pre_base && !tree_active && m >= 2u && m * gqa >= 8u;
    const bool use_q_kvh = use_nax_pre_base && num_kv_heads > 1u;
    const BufRef q_kvh_buf = use_q_kvh ? arena->alloc_scratch(std::uint64_t(m) * q_dim * 2ULL) : q_buf;

    const bool use_shared_prescale = !has_bf16_hw && (m > 2u);
    const bool use_a9_t16 = qgemm_wants_a9_table16(m) && (H % 64u) == 0u && (q_dim % 64u) == 0u && (I % 64u) == 0u;
    const std::uint32_t emit_pre_mode = use_a9_t16 ? 2u : (use_shared_prescale ? 1u : 0u);
    const std::uint32_t m_pad = (m + 7u) & ~7u;
    const std::uint32_t dispatch_m = (emit_pre_mode != 0u) ? m_pad : m;
    BufRef x_mma = x_norm, x_unscale = x_norm;
    if (emit_pre_mode != 0u) {
      const std::uint64_t max_k = std::max(H, std::max(q_dim, I));
      x_mma = arena->alloc_scratch(static_cast<std::uint64_t>(m_pad) * max_k * 2ULL);
      x_unscale = arena->alloc_scratch(use_a9_t16 ? oxil_sums32_bytes(m, static_cast<std::uint32_t>(max_k))
                                                  : (static_cast<std::uint64_t>(m_pad) * 4ULL));
    }
    const BufRef* px_ptr = (emit_pre_mode != 0u) ? &x_mma : nullptr;
    const BufRef* pu_ptr = (emit_pre_mode != 0u) ? &x_unscale : nullptr;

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
      OxilCommandStream* s; bool armed = true;
      ~StreamGuard() { if (armed && s) s->abort(); }
    } guard{stream.get()};

    stream->begin(/*retained=*/want_kick);
    attach_residency(cap_taps);

    {
      UnivEmbedParamsHost ep{
          m, hidden_size, embed_tokens.bits, embed_tokens.gs,
          embed_tokens.is_f16 ? 1u : 0u, norm_embed_weightless ? 1u : 0u, rms_norm_eps, embed_scale};
      stream->set_pipeline(psos.embed);
      stream->set_buffer(tok_ref, 0); stream->set_buffer(embed_tokens.w, 1);
      stream->set_buffer(embed_tokens.bits > 0u ? embed_tokens.s : embed_tokens.w, 2);
      stream->set_buffer(embed_tokens.bits > 0u ? embed_tokens.b : embed_tokens.w, 3);
      stream->set_buffer(hidden_a, 4); stream->set_bytes(&ep, sizeof(ep), 5);
      stream->dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
      stream->barrier();
    }

    BufRef cur_h = hidden_a, tmp_h = hidden_b;
    const std::uint32_t zc = layer_norms_zero_centered ? 1u : 0u;
    const bool need_head = (out_argmax != nullptr || return_logits || want_kick || want_sample);
    const bool fuse_final_norm = need_head && (!only_last_head || m == 1u || compact_last_layer) && (num_layers > 0u);
    const bool final_emit_prescale = (emit_pre_mode != 0u) && !compact_last_layer;

    if (num_layers > 0u) {
      UnivRmsParamsHost rp{
          m, hidden_size, rms_norm_eps, zc, 0u,
          layers[0].input_norm.is_f16 ? 1u : 0u, 0u, 0u, emit_pre_mode, 0u, 0u, 0u};
      stream->set_pipeline(psos.rmsnorm);
      stream->set_buffer(cur_h, 0); stream->set_buffer(layers[0].input_norm.buf, 1);
      stream->set_buffer(cur_h, 2); stream->set_buffer(x_norm, 3);
      stream->set_buffer(x_mma, 4); stream->set_buffer(x_unscale, 5);
      stream->set_bytes(&rp, sizeof(rp), 6);
      stream->dispatch(MTLSizeMake(1, dispatch_m, 1), MTLSizeMake(256, 1, 1));
      stream->barrier();
    }

    for (std::uint32_t li = 0u; li < num_layers; ++li) {
      const auto& ly = layers[li];
      const auto& kv = sl.kv_caches[li];

      if (!reference_forward && !use_a8_nax && !use_a9_t16 && m >= 3u && m <= 16u) {
        if (ly.attn_gate_proj.present && (ly.q_proj.bits != 4 || ly.q_proj.gs != 64)) {
          encode_univ_group(*this, x_norm, m, px_ptr, pu_ptr,
              {{ly.q_proj, q_buf}, {ly.k_proj, k_buf}, {ly.v_proj, v_buf}, {ly.attn_gate_proj, attn_gate}});
        } else {
          encode_univ_qkvg_multi4(*stream, *arena, x_norm, ly, q_buf, k_buf, v_buf, attn_gate, m, px_ptr, pu_ptr);
        }
      } else {
        if (use_a8_nax) { encode_quantize_x_i8_blk64(*stream, x_norm, a8_x, a8_sc, a8_sum, m, hidden_size, false); stream->barrier(); }
        run_lin_a8(x_norm, ly.q_proj, q_buf, m, px_ptr, pu_ptr, use_a8_nax);
        run_lin_a8(x_norm, ly.k_proj, k_buf, m, px_ptr, pu_ptr, use_a8_nax);
        run_lin_a8(x_norm, ly.v_proj, v_buf, m, px_ptr, pu_ptr, use_a8_nax);
        if (ly.attn_gate_proj.present) run_lin_a8(x_norm, ly.attn_gate_proj, attn_gate, m, px_ptr, pu_ptr, use_a8_nax);
      }
      stream->barrier();

      const bool last_only = compact_last_layer && (li + 1u == num_layers);
      const bool step_q_kvh = use_q_kvh && !last_only;
      const std::uint32_t lkv_mode = this->layer_kv_mode(ly);
      {
        const float neg_log2_step = ly.has_rope
            ? static_cast<float>(-2.0 * std::log2(static_cast<double>(ly.rope_theta)) / double(head_dim)) : 0.0f;
        const std::uint32_t layer_qk_mode =
            (qk_norm_mode == 1u) ? 1u : ((ly.q_norm.present && ly.k_norm.present) ? qk_norm_mode : 0u);
        UnivQkPrepParamsHost qp{
            m, num_heads, num_kv_heads, head_dim, pos_base, kv.cap,
            ly.is_sliding ? 1u : 0u, ly.has_rope ? 1u : 0u, neg_log2_step, rms_norm_eps, qk_scale_factor,
            layer_qk_mode, ly.q_norm.is_f16 ? 1u : 0u, lkv_mode, 0u, 0u,
            step_q_kvh ? 1u : 0u, tree_active ? 1u : 0u, {depth_packed[0], depth_packed[1]}};
        stream->set_pipeline(psos.qk_prep);
        stream->set_buffer(q_buf, 0); stream->set_buffer(k_buf, 1); stream->set_buffer(v_buf, 2);
        stream->set_buffer(ly.q_norm.present ? ly.q_norm.buf : q_buf, 3);
        stream->set_buffer(ly.k_norm.present ? ly.k_norm.buf : k_buf, 4);
        stream->set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 5);
        stream->set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 6);
        stream->set_bytes(&qp, sizeof(qp), 7); stream->set_buffer(step_q_kvh ? q_kvh_buf : q_buf, 8);
        stream->dispatch(MTLSizeMake(1, num_heads + 2u * num_kv_heads, m), MTLSizeMake(32, 1, 1));
        stream->barrier();
      }

      if (last_only && !need_head) break;
      const std::uint32_t step_m = last_only ? 1u : m;
      const std::uint32_t step_pos = last_only ? (pos_base + m - 1u) : pos_base;
      const std::uint32_t step_attn_mode = last_only ? m1_attn_mode : attn_mode;
      const std::uint32_t step_emit_pre = last_only ? 0u : emit_pre_mode;
      const std::uint32_t step_dispatch_m = (step_emit_pre != 0u) ? m_pad : step_m;
      const BufRef* step_px = (step_emit_pre != 0u) ? px_ptr : nullptr;
      const BufRef* step_pu = (step_emit_pre != 0u) ? pu_ptr : nullptr;
      const BufRef step_q = last_only ? BufRef{q_buf.mtl_buf, q_buf.offset + std::uint64_t(m - 1u) * q_dim * 2ULL, q_dim * 2ULL} : (step_q_kvh ? q_kvh_buf : q_buf);
      const BufRef step_ag = last_only ? BufRef{attn_gate.mtl_buf, attn_gate.offset + std::uint64_t(m - 1u) * q_dim * 2ULL, q_dim * 2ULL} : attn_gate;
      const BufRef step_cur_h = last_only ? BufRef{cur_h.mtl_buf, cur_h.offset + std::uint64_t(m - 1u) * H * 2ULL, H * 2ULL} : cur_h;
      const BufRef step_tmp_h = last_only ? BufRef{tmp_h.mtl_buf, tmp_h.offset + std::uint64_t(m - 1u) * H * 2ULL, H * 2ULL} : tmp_h;

      const bool fuse_attn_gate = ly.attn_gate_proj.present && (has_bf16_hw || step_m <= 2u) && (step_emit_pre == 0u);
      {
        const std::uint32_t span = ly.is_sliding ? std::min(step_pos + step_m, ly.sliding_window) : (step_pos + step_m);
        const std::uint32_t splits = univ_choose_attn_splits(step_m, num_heads, num_kv_heads, span, step_attn_mode);
        std::uint32_t pass_pages = 0u, total_pages = 0u;
        const bool use_l2_mp = compute_l2_multipass(
            *this, ly, step_m, step_pos, step_attn_mode, splits, tree_active, gqa, pass_pages, total_pages);
        UnivAttnParamsHost ap{};
        ap.M = step_m; ap.n_q = num_heads; ap.n_kv = num_kv_heads; ap.head_dim = head_dim;
        ap.pos_base = step_pos; ap.kv_cap = kv.cap;
        ap.sliding_window = ly.is_sliding ? ly.sliding_window : 0u;
        ap.is_sliding = ly.is_sliding ? 1u : 0u; ap.kv_mode = lkv_mode; ap.num_splits = splits;
        ap.attn_scale = attn_scale; ap.has_attn_gate = fuse_attn_gate ? 1u : 0u;
        // With one query token per MMA tile we can gather its exact linear path.
        ap.tree_active = tree_active ? (step_attn_mode == 2u && gqa == 16u ? 2u : 1u) : 0u;
        ap.depth_packed[0] = depth_packed[0]; ap.depth_packed[1] = depth_packed[1];
        for (int i = 0; i < 8; ++i) ap.tree_mask_packed[i] = tree_mask_packed[i];

        const bool need_part = (splits > 1u || use_l2_mp);
        const BufRef po = need_part ? OxilArena::wrap(attn_partial_out, 0, attn_partial_out.length) : attn_out;
        const BufRef pm = need_part ? OxilArena::wrap(attn_partial_m, 0, attn_partial_m.length) : attn_out;
        const BufRef pl = need_part ? OxilArena::wrap(attn_partial_l, 0, attn_partial_l.length) : attn_out;
        const BufRef ag_bind = ly.attn_gate_proj.present ? step_ag : attn_out;
        const BufRef k_ref = OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length);
        const BufRef v_ref = OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length);
        const bool step_nax_pre = use_nax_pre_base && !last_only;
        const bool step_nax_dec = use_nax_dec_base && !last_only;
        if (step_nax_pre || step_nax_dec) {
          UnivAttnNaxParams np{};
          std::memcpy(&np, &ap, sizeof(np));
          if (step_nax_pre && use_l2_mp) {
            for (std::uint32_t pb = 0u; pb < total_pages; pb += pass_pages) {
              const std::uint32_t pe = std::min(total_pages, pb + pass_pages);
              np.pass_page_begin = pb; np.pass_page_end = pe;
              np.pass_flags = kUnivAttnFlagGrid1DKvh | (step_q_kvh ? 8u : 0u) |
                  ((pb == 0u) ? 0u : kUnivAttnPassResumes) | ((pe >= total_pages) ? 0u : kUnivAttnPassPauses);
              encode_univ_attn_nax_prefill(*stream, step_q, k_ref, v_ref, attn_out, po, pm, pl, ag_bind, np);
              stream->barrier();
            }
          } else {
            if (step_nax_pre) {
              np.pass_flags = kUnivAttnFlagGrid1DKvh | (step_q_kvh ? 8u : 0u);
              encode_univ_attn_nax_prefill(*stream, step_q, k_ref, v_ref, attn_out, po, pm, pl, ag_bind, np);
            } else {
              encode_univ_attn_nax_decode(*stream, step_q, k_ref, v_ref, attn_out, po, pm, pl, ag_bind, np);
            }
            stream->barrier();
            if (splits > 1u) {
              stream->set_pipeline(psos.attn_reduce);
              stream->set_buffer(po, 0); stream->set_buffer(pm, 1); stream->set_buffer(pl, 2);
              stream->set_buffer(attn_out, 3); stream->set_bytes(&ap, sizeof(ap), 4); stream->set_buffer(ag_bind, 5);
              stream->dispatch(MTLSizeMake(1, num_heads, step_m), MTLSizeMake(128, 1, 1));
              stream->barrier();
            }
          }
        } else {
          const bool use_bq32 = (psos.attn_prefill.maxTotalThreadsPerThreadgroup < 512u);
          stream->set_pipeline(
              step_attn_mode == 3u ? (use_bq32 ? psos.attn_prefill_bq32 : psos.attn_prefill)
                                   : (step_attn_mode == 2u ? psos.attn_mma
                                                           : (step_attn_mode == 1u ? psos.attn_gqa_m1 : psos.attn_split)));
          stream->set_buffer(step_q, 0); stream->set_buffer(k_ref, 1); stream->set_buffer(v_ref, 2);
          stream->set_buffer(attn_out, 3); stream->set_buffer(po, 4); stream->set_buffer(pm, 5);
          stream->set_buffer(pl, 6); stream->set_buffer(ag_bind, 8);
          if (use_l2_mp) {
            const std::uint32_t bq = use_bq32 ? 32u : 64u;
            const std::uint32_t total_tgs = ((step_m * gqa + bq - 1u) / bq) * num_kv_heads;
            const MTLSize tg = MTLSizeMake(use_bq32 ? 256 : 512, 1, 1);
            for (std::uint32_t pb = 0u; pb < total_pages; pb += pass_pages) {
              const std::uint32_t pe = std::min(total_pages, pb + pass_pages);
              ap.pass_page_begin = pb; ap.pass_page_end = pe;
              ap.pass_flags = kUnivAttnFlagGrid1DKvh | ((pb == 0u) ? 0u : kUnivAttnPassResumes) |
                              ((pe >= total_pages) ? 0u : kUnivAttnPassPauses);
              stream->set_bytes(&ap, sizeof(ap), 7);
              stream->dispatch(MTLSizeMake(total_tgs, 1, 1), tg);
              stream->barrier();
            }
          } else {
            if (step_attn_mode == 3u) ap.pass_flags = kUnivAttnFlagGrid1DKvh;
            stream->set_bytes(&ap, sizeof(ap), 7);
            if (step_attn_mode == 3u) {
              const std::uint32_t bq = use_bq32 ? 32u : 64u;
              stream->dispatch(MTLSizeMake(((step_m * gqa + bq - 1u) / bq) * num_kv_heads, splits, 1),
                               MTLSizeMake(use_bq32 ? 256 : 512, 1, 1));
            } else if (step_attn_mode == 2u) {
              stream->dispatch(MTLSizeMake(splits, (step_m * gqa + 15u) / 16u, num_kv_heads), MTLSizeMake(128, 1, 1));
            } else if (step_attn_mode == 1u) {
              stream->dispatch(MTLSizeMake(splits, ((gqa + 3u) / 4u) * num_kv_heads, step_m), MTLSizeMake(128, 1, 1));
            } else {
              stream->dispatch(MTLSizeMake(splits, num_heads, step_m), MTLSizeMake(128, 1, 1));
            }
            stream->barrier();
            if (splits > 1u) {
              stream->set_pipeline(psos.attn_reduce);
              stream->set_buffer(po, 0); stream->set_buffer(pm, 1); stream->set_buffer(pl, 2);
              stream->set_buffer(attn_out, 3); stream->set_bytes(&ap, sizeof(ap), 4); stream->set_buffer(ag_bind, 5);
              stream->dispatch(MTLSizeMake(1, num_heads, step_m), MTLSizeMake(128, 1, 1));
              stream->barrier();
            }
          }
        }
      }

      if (ly.attn_gate_proj.present && !fuse_attn_gate) {
        encode_gated_elem(*stream, psos.gated_elem, attn_out, step_ag, attn_out, x_mma, x_unscale,
                          step_m, num_heads * head_dim, 0u, step_emit_pre, step_dispatch_m);
      } else if (step_emit_pre == 2u) {
        encode_table16_x(*stream, attn_out, x_mma, x_unscale, step_m, static_cast<std::uint32_t>(q_dim), false);
        stream->barrier();
      } else if (step_emit_pre == 1u) {
        encode_prescale_x(*stream, attn_out, x_mma, x_unscale, step_m, static_cast<std::uint32_t>(q_dim), false);
        stream->barrier();
      }

      const bool step_a8 = use_a8_nax && !last_only;
      if (step_a8 && oxil_a8_nax_prefill_enabled(step_m, ly.o_proj.rows, ly.o_proj.cols, ly.o_proj.bits, ly.o_proj.gs, ly.o_proj.w.offset)) {
        encode_quantize_x_i8_blk64(*stream, attn_out, a8_x, a8_sc, a8_sum, step_m, static_cast<std::uint32_t>(q_dim), false);
        stream->barrier();
        run_lin_a8(attn_out, ly.o_proj, proj_out, step_m, step_px, step_pu, true);
      } else {
        encode_univ_linear(*stream, *arena, attn_out, ly.o_proj, proj_out, step_m, step_px, step_pu);
      }
      stream->barrier();
      encode_post_res_prenorm(*stream, psos.post_res_prenorm, proj_out, ly.post_attn_norm,
          step_cur_h, step_tmp_h, ly.pre_ffn_norm, true, x_norm, x_mma, x_unscale,
          step_m, hidden_size, post_norm_eps, rms_norm_eps, zc, zc, step_emit_pre, m_pad);
      if (!last_only) std::swap(cur_h, tmp_h);

      // Keep short blocks, verification and rejected ANE work on the original path.
      if (!splash || ane_trial || reference_forward || tree_active ||
          step_m != 512 || step_emit_pre != 1u ||
          !splash_ffn(li, x_norm, *step_px, *step_pu, mlp_gate, mlp_up, proj_out)) {
        const bool mlp_a8 = step_a8 &&
            oxil_a8_nax_prefill_enabled(step_m, ly.gate_proj.rows, ly.gate_proj.cols, ly.gate_proj.bits, ly.gate_proj.gs, ly.gate_proj.w.offset) &&
            oxil_a8_nax_prefill_enabled(step_m, ly.up_proj.rows, ly.up_proj.cols, ly.up_proj.bits, ly.up_proj.gs, ly.up_proj.w.offset);
        const std::uint32_t f_flags = (ly.gate_proj.is_f16 ? 2u : 0u) | (use_gelu_tanh ? 8u : 0u);
        const bool fused_mlp = !reference_forward && !mlp_a8 && ly.gate_proj.bits > 0u &&
            ly.gate_proj.bits == ly.up_proj.bits && ly.gate_proj.gs == ly.up_proj.gs &&
            ly.gate_proj.is_f16 == ly.up_proj.is_f16 &&
            (encode_qgemm_swiglu_auto(
                *stream, *arena, x_norm, ly.gate_proj.w, ly.gate_proj.s, ly.gate_proj.b,
                ly.up_proj.w, ly.up_proj.s, ly.up_proj.b, mlp_gate, step_m, intermediate_size, hidden_size,
                ly.gate_proj.bits, ly.gate_proj.gs, f_flags, step_px, step_pu) ||
             (!use_gelu_tanh && !use_a9_t16 && encode_univ_swiglu(
                 *this, x_norm, step_m, step_px, step_pu, ly.gate_proj, ly.up_proj, mlp_gate)));
        if (fused_mlp) {
          stream->barrier();
          if (step_emit_pre == 2u) { encode_table16_x(*stream, mlp_gate, x_mma, x_unscale, step_m, intermediate_size, false); stream->barrier(); }
          else if (step_emit_pre == 1u) { encode_prescale_x(*stream, mlp_gate, x_mma, x_unscale, step_m, intermediate_size, false); stream->barrier(); }
        } else {
          if (mlp_a8) { encode_quantize_x_i8_blk64(*stream, x_norm, a8_x, a8_sc, a8_sum, step_m, hidden_size, false); stream->barrier(); }
          if (ane_trial && step_m == 512 && step_emit_pre == 1u) {
            split_up(ly, x_norm, *step_px, *step_pu, mlp_gate, mlp_up);
          } else {
            run_lin_a8(x_norm, ly.gate_proj, mlp_gate, step_m, step_px, step_pu, mlp_a8);
            run_lin_a8(x_norm, ly.up_proj, mlp_up, step_m, step_px, step_pu, mlp_a8);
          }
          stream->barrier();
          encode_gated_elem(*stream, psos.gated_elem, mlp_gate, mlp_up, mlp_gate, x_mma, x_unscale,
                            step_m, intermediate_size, use_gelu_tanh ? 2u : 1u, step_emit_pre, step_dispatch_m);
        }
        if (step_a8 && oxil_a8_nax_prefill_enabled(step_m, ly.down_proj.rows, ly.down_proj.cols, ly.down_proj.bits, ly.down_proj.gs, ly.down_proj.w.offset)) {
          encode_quantize_x_i8_blk64(*stream, mlp_gate, a8_x, a8_sc, a8_sum, step_m, intermediate_size, false);
          stream->barrier();
          run_lin_a8(mlp_gate, ly.down_proj, proj_out, step_m, step_px, step_pu, true);
        } else {
          encode_univ_linear(*stream, *arena, mlp_gate, ly.down_proj, proj_out, step_m, step_px, step_pu);
        }
      }
      stream->barrier();
      if (splash_check && splash) measure_splash(li, proj_out);
      {
        const bool has_next_ly = (li + 1u < num_layers);
        const bool do_next = has_next_ly || fuse_final_norm;
        const std::uint32_t do_pre = has_next_ly ? step_emit_pre : ((fuse_final_norm && final_emit_prescale) ? emit_pre_mode : 0u);
        const UnivGpuNorm& next_n = has_next_ly ? layers[li + 1u].input_norm : final_norm;
        const std::uint32_t next_zc = has_next_ly ? zc : (final_norm_zero_centered ? 1u : 0u);
        encode_post_res_prenorm(*stream, psos.post_res_prenorm, proj_out, ly.post_ffn_norm,
            last_only ? step_tmp_h : cur_h, last_only ? step_cur_h : tmp_h, next_n, do_next,
            x_norm, x_mma, x_unscale, step_m, hidden_size, post_norm_eps, rms_norm_eps, zc, next_zc, do_pre, m_pad);
      }
      if (!last_only) std::swap(cur_h, tmp_h);

      if (cap_taps) {
        for (std::uint32_t ti = 0u; ti < dflash.target_layer_ids.size(); ++ti) {
          if (dflash.target_layer_ids[ti] == li) {
            UnivTapCopyParamsHost tp{m, hidden_size, static_cast<std::uint32_t>(dflash.target_layer_ids.size()), ti};
            stream->set_pipeline(psos.tap_copy);
            stream->set_buffer(cur_h, 0); stream->set_buffer(OxilArena::wrap(dflash.tap_buf, 0, dflash.tap_buf.length), 1);
            stream->set_bytes(&tp, sizeof(tp), 2);
            stream->dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
            break;
          }
        }
      }
      if (m >= 64u && pos_base >= 32768u && (li + 1u) < num_layers) {
        const std::uint64_t work = static_cast<std::uint64_t>(m) * pos_base;
        const std::uint32_t split_mask = (work >= 256000000ULL)
            ? 0u : ((pos_base >= 262144u) ? 1u : ((pos_base >= 131072u) ? 3u : 7u));
        if (((li + 1u) & split_mask) == 0u) {
          stream->commit_and_wait(); stream->begin(); attach_residency(cap_taps);
        }
      }
    }

    const std::uint32_t head_m = only_last_head ? 1u : m;
    if (need_head) {
      if (!fuse_final_norm) {
        const BufRef head_src = (only_last_head && m > 1u)
            ? BufRef{cur_h.mtl_buf, cur_h.offset + std::uint64_t(m - 1u) * H * 2ULL, H * 2ULL} : cur_h;
        UnivRmsParamsHost rp{
            head_m, hidden_size, rms_norm_eps, final_norm_zero_centered ? 1u : 0u, 0u,
            final_norm.is_f16 ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        stream->set_pipeline(psos.rmsnorm);
        stream->set_buffer(head_src, 0); stream->set_buffer(final_norm.buf, 1);
        stream->set_buffer(head_src, 2); stream->set_buffer(x_norm, 3);
        stream->set_buffer(x_mma, 4); stream->set_buffer(x_unscale, 5);
        stream->set_bytes(&rp, sizeof(rp), 6);
        stream->dispatch(MTLSizeMake(1, head_m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      const BufRef* h_px = (fuse_final_norm && final_emit_prescale) ? &x_mma : nullptr;
      const BufRef* h_pu = (fuse_final_norm && final_emit_prescale) ? &x_unscale : nullptr;
      if (want_sample) {
        const BufRef l_bf = OxilArena::wrap(logits_bf16_buf, 0, std::uint64_t(head_m) * vocab_size * 2ULL);
        encode_univ_linear(*stream, *arena, x_norm, lm_head, l_bf, head_m, h_px, h_pu);
        stream->barrier();
        arena->reset_scratch();
        GpuSampleInputs gs_in{l_bf, head_m, vocab_size, vocab_size, kGpuSampleDtypeBf16,
            output_multiplier, final_logit_softcap, sample_cfg->rows, sample_cfg->penalty_words,
            sample_cfg->penalty_stride, tokens, m, sample_cfg->constraint_mask, sample_cfg->mask_words_per_row};
        GpuSampleOutputs gs_out{arena->shared_ref(0u, std::uint64_t(head_m) * 4ULL),
                                arena->shared_ref(128u, std::uint64_t(head_m) * 4ULL)};
        encode_gpu_sampling(*stream, *arena, 512u, gs_in, gs_out);
      } else if (!return_logits && lm_head.bits > 0u) {
        encode_lm_head_argmax(
            *stream, *arena, x_norm, lm_head.w, lm_head.s, lm_head.b,
            head_m, vocab_size, hidden_size, lm_head.bits, lm_head.gs,
            argmax_shared, lm_head.is_f16 ? 2u : 0u, h_px, h_pu);
      } else {
        const BufRef l_bf = OxilArena::wrap(logits_bf16_buf, 0, std::uint64_t(head_m) * vocab_size * 2ULL);
        if (!fuse_final_norm && use_shared_prescale && head_m > 2u) {
          encode_prescale_x(*stream, x_norm, x_mma, x_unscale, head_m, hidden_size, false);
          stream->barrier();
          h_px = &x_mma; h_pu = &x_unscale;
        }
        encode_univ_linear(*stream, *arena, x_norm, lm_head, l_bf, head_m, h_px, h_pu);
        stream->barrier();
        const BufRef l_f32 = OxilArena::wrap(logits_f32_buf, 0, std::uint64_t(head_m) * vocab_size * 4ULL);
        UnivLogitsParamsHost lp{head_m * vocab_size, output_multiplier, final_logit_softcap, 0u};
        stream->set_pipeline(psos.logits_f32);
        stream->set_buffer(l_bf, 0); stream->set_buffer(l_f32, 1); stream->set_bytes(&lp, sizeof(lp), 2);
        stream->dispatch(MTLSizeMake((lp.count + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
        if (sparse_temp > 0) {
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

    if (want_kick) {
      finish_kick_stage1_locked(sl, tokens, parents, m, pos_base, tok_ref, argmax_shared, *kick_cfg);
      guard.armed = false;
      return;
    }

    if (inline_scatter_taps && cap_taps) {
      stream->barrier(); arena->reset_scratch();
      dflash.last_tap_tokens = m;
      dflash.last_tap_start_pos = static_cast<std::int32_t>(pos_base);
      encode_scatter_dflash_taps(m, dflash.last_tap_start_pos);
    }

    stream->commit_and_wait();
    guard.armed = false;
    sl.kv_pos = pos_base + m;
    if (monitor) observe_splash(std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count());
    if (cap_taps) {
      dflash.last_tap_tokens = inline_scatter_taps ? 0u : m;
      dflash.last_tap_start_pos = static_cast<std::int32_t>(pos_base);
    }

    if (want_sample && sample_cfg->out != nullptr) {
      const auto* toks = static_cast<const std::uint32_t*>(arena->shared_ptr(0u));
      const auto* accs = static_cast<const std::uint32_t*>(arena->shared_ptr(128u));
      sample_cfg->out->tokens.clear(); sample_cfg->out->accepted.clear();
      sample_cfg->out->tokens.reserve(head_m); sample_cfg->out->accepted.reserve(head_m);
      for (std::uint32_t r = 0u; r < head_m; ++r) {
        sample_cfg->out->tokens.push_back(toks[r]); sample_cfg->out->accepted.push_back(accs[r]);
      }
    } else if (need_head) {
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
            std::uint32_t best = 0u; float best_v = row[0];
            for (std::uint32_t v = 1u; v < vocab_size; ++v) { if (row[v] > best_v) { best_v = row[v]; best = v; } }
            out_argmax[r] = best;
          }
        }
      }
    }
  }
}

std::uint32_t oxil_metal_univ_prefill(
    std::uint64_t handle, rust::Slice<const std::uint32_t> token_ids,
    bool return_logits, rust::Slice<float> out_logits) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  if (token_ids.empty()) throw std::runtime_error("oxil-metal univ: empty prefill token_ids");
  if (return_logits && out_logits.size() < eng.vocab_size) throw std::runtime_error("oxil-metal univ: out_logits too small");
  const std::uint32_t total = static_cast<std::uint32_t>(token_ids.size());
  eng.ensure_slot_kv_capacity(eng.active_slot(), eng.active_slot().kv_pos + total + 16u);
  const std::uint32_t kChunk = univ_prefill_chunk_cap(eng);
  std::uint32_t next_tok = 0u;
  for (std::uint32_t off = 0u; off < total; off += kChunk) {
    const std::uint32_t len = std::min(kChunk, total - off);
    const bool is_last = (off + len == total);
    const bool capture = eng.dflash.enabled && (total - off <= eng.dflash.max_ctx + kChunk);
    eng.run_target_forward(
        token_ids.data() + off, len, capture, true, is_last && return_logits,
        (is_last && return_logits) ? out_logits.data() : nullptr, is_last ? &next_tok : nullptr, capture);
  }
  observe_tail_vocab(eng.active_slot(), token_ids.data(), total);
  return next_tok;
}

std::uint32_t oxil_metal_univ_prefill_chunk(
    std::uint64_t handle, rust::Slice<const std::uint32_t> token_ids,
    bool capture_taps, bool return_logits, rust::Slice<float> out_logits) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t total = static_cast<std::uint32_t>(token_ids.size());
  if (total == 0u || total > 1024u) throw std::runtime_error("oxil-metal univ: prefill_chunk requires 1 <= len <= 1024");
  if (return_logits && out_logits.size() < eng.vocab_size) throw std::runtime_error("oxil-metal univ: out_logits too small");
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
  observe_tail_vocab(eng.active_slot(), token_ids.data(), total);
  return next_tok;
}

rust::Vec<std::uint32_t> oxil_metal_univ_decode_step(
    std::uint64_t handle, rust::Slice<const std::uint32_t> token_ids,
    bool return_logits, rust::Slice<float> out_logits) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t m = static_cast<std::uint32_t>(token_ids.size());
  if (m == 0u || m > 16u) throw std::runtime_error("oxil-metal univ: decode_step requires 1 <= token_ids.len() <= 16");
  if (return_logits && out_logits.size() < std::size_t(m) * eng.vocab_size) {
    throw std::runtime_error("oxil-metal univ: out_logits buffer too small for decode_step");
  }
  rust::Vec<std::uint32_t> argmax;
  argmax.reserve(m);
  for (std::uint32_t i = 0u; i < m; ++i) argmax.push_back(0u);
  eng.run_target_forward(
      token_ids.data(), m, eng.dflash.enabled, false, return_logits,
      return_logits ? out_logits.data() : nullptr, argmax.data());
  if (m == 1u) eng.active_slot().vocab_win.observe(token_ids[0]);
  return argmax;
}

rust::Vec<std::uint32_t> oxil_metal_univ_decode_tree_step(
    std::uint64_t handle, rust::Slice<const std::uint32_t> token_ids,
    rust::Slice<const std::int8_t> parents, bool return_logits, rust::Slice<float> out_logits) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t m = static_cast<std::uint32_t>(token_ids.size());
  if (m == 0u || m > 16u || parents.size() != m) {
    throw std::runtime_error("oxil-metal univ: decode_tree_step requires 1..=16 matching token_ids/parents");
  }
  if (return_logits && out_logits.size() < std::size_t(m) * eng.vocab_size) {
    throw std::runtime_error("oxil-metal univ: out_logits buffer too small for decode_tree_step");
  }
  rust::Vec<std::uint32_t> argmax;
  argmax.reserve(m);
  for (std::uint32_t i = 0u; i < m; ++i) argmax.push_back(0u);
  eng.run_target_forward(
      token_ids.data(), m, eng.dflash.enabled, false, return_logits,
      return_logits ? out_logits.data() : nullptr, argmax.data(), false, parents.data());
  if (m == 1u) eng.active_slot().vocab_win.observe(token_ids[0]);
  return argmax;
}

}  // namespace oxil::metal
