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

struct DfEmbedParamsHost { std::uint32_t anchor_id, mask_id, block_size, H, bits, gs, is_f16, pad; };
struct DfRmsParamsHost { std::uint32_t H; float eps; std::uint32_t zero_centered, norms_is_f16, rows, skip_rows, emit_prescale, pad0; };
struct DfConvParamsHost { std::uint32_t H, G, GS, TAPS, SIDE, HAS_RES, rows, emit_prescale; };
struct DfCtxScatterParamsHost { std::uint32_t n_kv, n_tok, max_ctx, write_head; std::int32_t start_pos; float neg_log2_step, eps; std::uint32_t norms_is_f16; };
struct DfQkPrepParamsHost { std::uint32_t n_q, n_kv, blk_len; std::int32_t offset; float neg_log2_step, eps; std::uint32_t norms_is_f16, pad0; };
struct DfRingAttnParamsHost { std::uint32_t n_q, n_kv, blk_len, ctx_len, max_ctx, write_head; float attn_scale; std::uint32_t pad0; };
struct DfElemParamsHost { std::uint32_t rows, cols, mode, emit_prescale; };

void encode_df_rms(
    OxilCommandStream& s, id<MTLComputePipelineState> pso, const BufRef& x, const UnivGpuNorm& w,
    const BufRef& y, const BufRef& x_mma, const BufRef& x_un, std::uint32_t H, float eps,
    std::uint32_t rows, bool pre, std::uint32_t disp_rows) {
  DfRmsParamsHost rp{H, eps, 0u, w.is_f16 ? 1u : 0u, rows, 0u, pre ? 1u : 0u, 0u};
  s.set_pipeline(pso);
  s.set_buffer(x, 0); s.set_buffer(w.buf, 1); s.set_buffer(y, 2);
  s.set_buffer(x_mma, 3); s.set_buffer(x_un, 4); s.set_bytes(&rp, sizeof(rp), 5);
  s.dispatch(MTLSizeMake(1, disp_rows, 1), MTLSizeMake(256, 1, 1));
  s.barrier();
}

void encode_df_conv0(
    OxilCommandStream& s, OxilArena& a, const UnivEngineImpl& eng, const UnivGpuLinear& proj_w,
    id<MTLBuffer> base_s0, const BufRef& x, const BufRef& conv_proj, const BufRef& out,
    const BufRef& x_mma, const BufRef& x_un, std::uint32_t B, std::uint32_t H, std::uint32_t G,
    bool pre, std::uint32_t disp_b, const BufRef* px, const BufRef* pu) {
  encode_univ_linear(s, a, x, proj_w, conv_proj, B, px, pu);
  s.barrier();
  DfConvParamsHost cp{H, G, eng.dflash.conv_group_size, eng.dflash.conv_taps, 0u, 0u, B, pre ? 1u : 0u};
  s.set_pipeline(eng.psos.df_conv);
  s.set_buffer(x, 0); s.set_buffer(conv_proj, 1); s.set_buffer(OxilArena::wrap(base_s0, 0, base_s0.length), 2);
  s.set_buffer(x, 3); s.set_buffer(out, 4); s.set_buffer(x_mma, 5); s.set_buffer(x_un, 6);
  s.set_bytes(&cp, sizeof(cp), 7);
  s.dispatch(MTLSizeMake(1, disp_b, 1), MTLSizeMake(256, 1, 1));
  s.barrier();
}

void encode_df_conv1_or_add(
    OxilCommandStream& s, const UnivEngineImpl& eng, bool has_conv, id<MTLBuffer> base_s1,
    const BufRef& proj_out, const BufRef& conv_proj, const BufRef& res, const BufRef& next_h,
    std::uint32_t B, std::uint32_t H, std::uint32_t G) {
  if (has_conv) {
    DfConvParamsHost cp{H, G, eng.dflash.conv_group_size, eng.dflash.conv_taps, 1u, 1u, B, 0u};
    s.set_pipeline(eng.psos.df_conv);
    s.set_buffer(proj_out, 0); s.set_buffer(conv_proj, 1); s.set_buffer(OxilArena::wrap(base_s1, 0, base_s1.length), 2);
    s.set_buffer(res, 3); s.set_buffer(next_h, 4); s.set_buffer(next_h, 5); s.set_buffer(next_h, 6);
    s.set_bytes(&cp, sizeof(cp), 7);
  } else {
    s.set_pipeline(eng.psos.df_add);
    s.set_buffer(res, 0); s.set_buffer(proj_out, 1); s.set_buffer(next_h, 2); s.set_bytes(&H, sizeof(H), 3);
  }
  s.dispatch(MTLSizeMake(1, B, 1), MTLSizeMake(256, 1, 1));
  s.barrier();
}

void read_dflash_linear_ids(
    UnivEngineImpl& eng, std::uint32_t anchor_id, std::uint32_t B, std::uint32_t* out_ids) {
  const std::uint32_t S = B - 1u;
  out_ids[0] = anchor_id;
  eng.dflash.tree.size = 0;
  if (univ_use_dflash_selector(eng, S)) {
    read_univ_tree(eng, anchor_id, B);
    const auto* cand_ids = static_cast<const std::uint32_t*>(eng.arena->shared_ptr(0u));
    const auto* unary = static_cast<const float*>(eng.arena->shared_ptr(1024u));
    const auto* pairs = static_cast<const float*>(eng.arena->shared_ptr(2048u));
    std::uint32_t prev_idx = 0u;
    for (std::uint32_t s = 0u; s < S; ++s) {
      const std::size_t ub = std::size_t(s) * 16u, pb = (std::size_t(s) * 16u + prev_idx) * 16u;
      std::uint32_t best = 0u; float best_sc = unary[ub] + pairs[pb];
      for (std::uint32_t c = 1u; c < 16u; ++c) {
        const float sc = unary[ub + c] + pairs[pb + c];
        if (sc > best_sc) { best_sc = sc; best = c; }
      }
      out_ids[s + 1u] = cand_ids[ub + best]; prev_idx = best;
    }
  } else if (eng.lm_head.bits > 0u) {
    const auto* ids = static_cast<const std::uint32_t*>(eng.arena->shared_ptr(0u));
    for (std::uint32_t i = 0u; i < S; ++i) out_ids[i + 1u] = ids[i];
  } else {
    const float* lptr = static_cast<const float*>(eng.logits_f32_buf.contents);
    for (std::uint32_t i = 0u; i < S; ++i) {
      const float* row = lptr + std::size_t(i) * eng.vocab_size;
      std::uint32_t best = 0u; float best_v = row[0];
      for (std::uint32_t v = 1u; v < eng.vocab_size; ++v) { if (row[v] > best_v) { best_v = row[v]; best = v; } }
      out_ids[i + 1u] = best;
    }
  }
}

}  // namespace

bool univ_use_dflash_selector(const UnivEngineImpl& eng, std::uint32_t S) {
  if (!eng.dflash.has_selector || eng.vocab_size > 262144u || S == 0u || S > 16u) return false;
  static const bool kDisabled = []() {
    const char* v = std::getenv("OXIL_UNIV_DFLASH_NO_SELECTOR");
    return v != nullptr && (v[0] == '1' || v[0] == 't' || v[0] == 'T');
  }();
  return !kDisabled;
}

void encode_dflash_layers(
    OxilCommandStream& stream, OxilArena& arena, UnivEngineImpl& eng, UnivSessionSlot& sl,
    std::uint32_t anchor_id, std::uint32_t B, const BufRef& out_normed_tail,
    const BufRef* ahead_state, bool fuse_head_prescale, BufRef* out_x_mma, BufRef* out_x_unscale,
    const UnivJoinedKv* joined) {
  const std::uint32_t S = B - 1u, H = eng.dflash.hidden_size, I = eng.dflash.inter_size;
  const std::uint32_t NQ = eng.dflash.n_q, NKV = eng.dflash.n_kv;
  const std::uint32_t G = H / std::max(eng.dflash.conv_group_size, 1u);
  const float neg_log2_step = static_cast<float>(-2.0 * std::log2(static_cast<double>(eng.dflash.rope_theta)) / 128.0);
  const float df_attn_scale = 1.0f / std::sqrt(128.0f);
  const bool fuse_prescale = !OxilContext::instance().caps().has_metal32_bfloat && (B > 2u);
  const std::uint32_t b_pad = (B + 7u) & ~7u, dispatch_b = fuse_prescale ? b_pad : B;

  const BufRef hidden_a = arena.alloc_scratch(std::uint64_t(B) * H * 2ULL);
  const BufRef hidden_b = arena.alloc_scratch(std::uint64_t(B) * H * 2ULL);
  const BufRef x_norm = arena.alloc_scratch(std::uint64_t(B) * H * 2ULL);
  const BufRef x_conv = arena.alloc_scratch(std::uint64_t(B) * H * 2ULL);
  const BufRef conv_proj = arena.alloc_scratch(std::uint64_t(B) * std::uint64_t(2u * eng.dflash.conv_taps * G) * 2ULL);
  const BufRef q_buf = arena.alloc_scratch(std::uint64_t(B) * NQ * 128ULL * 2ULL);
  const auto tail = [B](BufRef buf, unsigned cols) {
    const auto bytes = std::uint64_t(B) * cols * 2;
    return BufRef{buf.mtl_buf, buf.offset + buf.nbytes - bytes, bytes};
  };
  const BufRef k_buf = joined ? tail(joined->k, NKV * 128u) : arena.alloc_scratch(std::uint64_t(B) * NKV * 256u);
  const BufRef v_buf = joined ? tail(joined->v, NKV * 128u) : arena.alloc_scratch(std::uint64_t(B) * NKV * 256u);
  const BufRef attn_out = arena.alloc_scratch(std::uint64_t(B) * NQ * 128ULL * 2ULL);
  const BufRef proj_out = arena.alloc_scratch(std::uint64_t(B) * H * 2ULL);
  const BufRef mlp_gate = arena.alloc_scratch(std::uint64_t(B) * I * 2ULL);
  const BufRef mlp_up = arena.alloc_scratch(std::uint64_t(B) * I * 2ULL);

  BufRef x_mma = x_norm, x_unscale = x_norm;
  if (fuse_prescale || fuse_head_prescale) {
    const std::uint64_t max_k = std::max(std::uint64_t(H), std::max(std::uint64_t(NQ) * 128ULL, std::uint64_t(I)));
    x_mma = arena.alloc_scratch(static_cast<std::uint64_t>(b_pad) * max_k * 2ULL);
    x_unscale = arena.alloc_scratch(static_cast<std::uint64_t>(b_pad) * 4ULL);
  }
  const BufRef* px_ptr = fuse_prescale ? &x_mma : nullptr;
  const BufRef* pu_ptr = fuse_prescale ? &x_unscale : nullptr;

  {
    DfEmbedParamsHost ep{
        anchor_id, eng.dflash.mask_token_id, B, H,
        eng.embed_tokens.bits, eng.embed_tokens.gs, eng.embed_tokens.is_f16 ? 1u : 0u, 0u};
    stream.set_pipeline(ahead_state ? eng.psos.df_embed_indirect : eng.psos.df_embed);
    stream.set_buffer(eng.embed_tokens.w, 0);
    stream.set_buffer(eng.embed_tokens.bits > 0u ? eng.embed_tokens.s : eng.embed_tokens.w, 1);
    stream.set_buffer(eng.embed_tokens.bits > 0u ? eng.embed_tokens.b : eng.embed_tokens.w, 2);
    stream.set_buffer(hidden_a, 3);
    if (ahead_state) { stream.set_buffer(*ahead_state, 4); stream.set_bytes(&ep, sizeof(ep), 5); }
    else { stream.set_bytes(&ep, sizeof(ep), 4); }
    stream.dispatch(MTLSizeMake(1, B, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
  }

  BufRef cur_h = hidden_a, next_h = hidden_b;
  for (std::uint32_t li = 0u; li < eng.dflash.num_layers; ++li) {
    const auto& ly = eng.dflash.layers[li];
    const BufRef qkv_in = joined ? tail(joined->hidden, H) : (ly.has_attn_conv ? x_conv : x_norm);
    encode_df_rms(stream, eng.psos.df_rmsnorm, cur_h, ly.input_norm, ly.has_attn_conv ? x_norm : qkv_in, x_mma, x_unscale,
                  H, eng.dflash.rms_eps, B, fuse_prescale, dispatch_b);
    if (ly.has_attn_conv) {
      encode_df_conv0(stream, arena, eng, ly.attn_conv_proj, ly.attn_conv_base_s0, x_norm, conv_proj, qkv_in,
                      x_mma, x_unscale, B, H, G, fuse_prescale, dispatch_b, px_ptr, pu_ptr);
    }
    if (joined) {
      encode_univ_linear(stream, arena, qkv_in, ly.q_proj, q_buf, B, px_ptr, pu_ptr);
      encode_joined_kv(eng, sl, *joined, li, B, neg_log2_step);
    } else if (&stream == eng.stream.get()) {
      encode_univ_group(eng, qkv_in, B, px_ptr, pu_ptr, {{ly.q_proj, q_buf}, {ly.k_proj, k_buf}, {ly.v_proj, v_buf}});
    } else {
      encode_univ_linear(stream, arena, qkv_in, ly.q_proj, q_buf, B, px_ptr, pu_ptr);
      encode_univ_linear(stream, arena, qkv_in, ly.k_proj, k_buf, B, px_ptr, pu_ptr);
      encode_univ_linear(stream, arena, qkv_in, ly.v_proj, v_buf, B, px_ptr, pu_ptr);
    }
    stream.barrier();
    {
      DfQkPrepParamsHost qp{
          NQ, NKV, B, static_cast<std::int32_t>(sl.kv_pos), neg_log2_step,
          eng.dflash.rms_eps, ly.q_norm.is_f16 ? 1u : 0u, 0u};
      stream.set_pipeline(ahead_state ? eng.psos.df_qk_prep_indirect : eng.psos.df_qk_prep);
      stream.set_buffer(q_buf, 0); stream.set_buffer(k_buf, 1);
      stream.set_buffer(ly.q_norm.buf, 2); stream.set_buffer(ly.k_norm.buf, 3);
      if (ahead_state) { stream.set_buffer(*ahead_state, 4); stream.set_bytes(&qp, sizeof(qp), 5); }
      else { stream.set_bytes(&qp, sizeof(qp), 4); }
      stream.dispatch(MTLSizeMake(1, NQ + NKV, B), MTLSizeMake(32, 1, 1));
      stream.barrier();
    }
    {
      DfRingAttnParamsHost ap{NQ, NKV, B, sl.df_ctx_len, eng.dflash.max_ctx, sl.df_write_head, df_attn_scale, 0u};
      const std::uint32_t df_gqa = std::max(1u, NQ / std::max(1u, NKV));
      const bool use_df_mma = ahead_state != nullptr || ((B * df_gqa >= 8u) && (eng.psos.df_ring_attn_mma != nil));
      stream.set_pipeline(ahead_state ? eng.psos.df_ring_attn_mma_indirect
                                      : (use_df_mma ? eng.psos.df_ring_attn_mma : eng.psos.df_ring_attn));
      stream.set_buffer(q_buf, 0);
      stream.set_buffer(OxilArena::wrap(sl.df_ring_k[li], 0, sl.df_ring_k[li].length), 1);
      stream.set_buffer(OxilArena::wrap(sl.df_ring_v[li], 0, sl.df_ring_v[li].length), 2);
      stream.set_buffer(k_buf, 3); stream.set_buffer(v_buf, 4); stream.set_buffer(attn_out, 5);
      if (ahead_state) { stream.set_buffer(*ahead_state, 6); stream.set_bytes(&ap, sizeof(ap), 7); }
      else { stream.set_bytes(&ap, sizeof(ap), 6); }
      stream.dispatch(use_df_mma ? MTLSizeMake(1, (B * df_gqa + 15u) / 16u, NKV) : MTLSizeMake(1, NQ, B),
                      MTLSizeMake(128, 1, 1));
      stream.barrier();
    }
    if (fuse_prescale) { encode_prescale_x(stream, attn_out, x_mma, x_unscale, B, NQ * 128u, false); stream.barrier(); }
    encode_univ_linear(stream, arena, attn_out, ly.o_proj, proj_out, B, px_ptr, pu_ptr);
    stream.barrier();
    encode_df_conv1_or_add(stream, eng, ly.has_attn_conv, ly.attn_conv_base_s1, proj_out, conv_proj, cur_h, next_h, B, H, G);
    std::swap(cur_h, next_h);

    encode_df_rms(stream, eng.psos.df_rmsnorm, cur_h, ly.post_attn_norm, x_norm, x_mma, x_unscale,
                  H, eng.dflash.rms_eps, B, fuse_prescale, dispatch_b);
    BufRef mlp_in = x_norm;
    if (ly.has_mlp_conv) {
      encode_df_conv0(stream, arena, eng, ly.mlp_conv_proj, ly.mlp_conv_base_s0, x_norm, conv_proj, x_conv,
                      x_mma, x_unscale, B, H, G, fuse_prescale, dispatch_b, px_ptr, pu_ptr);
      mlp_in = x_conv;
    }
    const bool df_fused_mlp = (ly.gate_proj.bits > 0u && ly.gate_proj.bits == ly.up_proj.bits &&
        ly.gate_proj.gs == ly.up_proj.gs && ly.gate_proj.is_f16 == ly.up_proj.is_f16) &&
        (encode_qgemm_swiglu_auto(
            stream, arena, mlp_in, ly.gate_proj.w, ly.gate_proj.s, ly.gate_proj.b,
            ly.up_proj.w, ly.up_proj.s, ly.up_proj.b, mlp_gate, B, I, H,
            ly.gate_proj.bits, ly.gate_proj.gs, ly.gate_proj.is_f16 ? 2u : 0u, px_ptr, pu_ptr) ||
         (&stream == eng.stream.get() && encode_univ_swiglu(
             eng, mlp_in, B, px_ptr, pu_ptr, ly.gate_proj, ly.up_proj, mlp_gate)));
    if (df_fused_mlp) {
      stream.barrier();
      if (fuse_prescale) { encode_prescale_x(stream, mlp_gate, x_mma, x_unscale, B, I, false); stream.barrier(); }
    } else {
      encode_univ_linear(stream, arena, mlp_in, ly.gate_proj, mlp_gate, B, px_ptr, pu_ptr);
      encode_univ_linear(stream, arena, mlp_in, ly.up_proj, mlp_up, B, px_ptr, pu_ptr);
      stream.barrier();
      DfElemParamsHost ep{B, I, 1u, fuse_prescale ? 1u : 0u};
      stream.set_pipeline(eng.psos.gated_elem);
      stream.set_buffer(mlp_gate, 0); stream.set_buffer(mlp_up, 1); stream.set_buffer(mlp_gate, 2);
      stream.set_buffer(x_mma, 3); stream.set_buffer(x_unscale, 4); stream.set_bytes(&ep, sizeof(ep), 5);
      stream.dispatch(fuse_prescale ? MTLSizeMake(1, dispatch_b, 1) : MTLSizeMake((I + 255u) / 256u, B, 1),
                      MTLSizeMake(256, 1, 1));
      stream.barrier();
    }
    encode_univ_linear(stream, arena, mlp_gate, ly.down_proj, proj_out, B, px_ptr, pu_ptr);
    stream.barrier();
    encode_df_conv1_or_add(stream, eng, ly.has_mlp_conv, ly.mlp_conv_base_s1, proj_out, conv_proj, cur_h, next_h, B, H, G);
    std::swap(cur_h, next_h);
  }

  const BufRef tail_src{cur_h.mtl_buf, cur_h.offset + std::uint64_t(H) * 2ULL, std::uint64_t(S) * H * 2ULL};
  encode_df_rms(stream, eng.psos.df_rmsnorm, tail_src, eng.dflash.final_norm, out_normed_tail, x_mma, x_unscale,
                H, eng.dflash.rms_eps, S, fuse_head_prescale, fuse_head_prescale ? ((S + 7u) & ~7u) : S);
  if (out_x_mma) *out_x_mma = x_mma;
  if (out_x_unscale) *out_x_unscale = x_unscale;
}

void encode_dflash_head_and_select(
    OxilCommandStream& stream, OxilArena& arena, UnivEngineImpl& eng, const BufRef& normed_tail,
    std::uint32_t anchor_id, std::uint32_t B, std::uint32_t out_n, std::uint32_t prefix_rows,
    std::uint32_t tail_start, const BufRef& argmax_shared,
    const BufRef* prescaled_x, const BufRef* prescaled_unscale) {
  const std::uint32_t S = B - 1u, H = eng.dflash.hidden_size;
  const bool run_sel = univ_use_dflash_selector(eng, S);
  const bool allow_narrow = (eng.lm_head.bits > 0u) && (prefix_rows > 0u) && (out_n > 0u);
  const std::uint32_t v_sub = allow_narrow ? out_n : eng.vocab_size;
  const std::uint32_t eff_pre = allow_narrow ? prefix_rows : 0u;
  const std::uint32_t eff_tail = allow_narrow ? tail_start : 0u;

  if (run_sel) {
    const std::uint32_t R = eng.dflash.selector_rank;
    const BufRef l_bf = OxilArena::wrap(eng.logits_bf16_buf, 0, std::uint64_t(S) * v_sub * 2ULL);
    const BufRef h_proj = arena.alloc_scratch(std::uint64_t(S) * R * 2ULL);
    const BufRef tile_vals = arena.alloc_scratch(std::uint64_t(S) * 1024ULL * 4ULL);
    const BufRef tile_ids = arena.alloc_scratch(std::uint64_t(S) * 1024ULL * 4ULL);
    const BufRef cand_ids_sh = arena.shared_ref(0u, std::uint64_t(S) * 16ULL * 4ULL);
    const BufRef unary_sh = arena.shared_ref(1024u, std::uint64_t(S) * 16ULL * 4ULL);
    const BufRef pair_sh = arena.shared_ref(2048u, std::uint64_t(S) * 256ULL * 4ULL);

    encode_univ_linear(stream, arena, normed_tail, eng.lm_head, l_bf, S, prescaled_x, prescaled_unscale, v_sub, eff_pre, eff_tail);
    encode_univ_linear(stream, arena, normed_tail, eng.dflash.selector_hidden_proj, h_proj, S, prescaled_x, prescaled_unscale);
    stream.barrier();

    UnivDfSelectParamsHost sp{
        S, v_sub, R, anchor_id, 1.0f, 0.0f, eng.dflash.selector_cb_is_f16 ? 1u : 0u, 0u, eff_pre, eff_tail, 0u, 0u};
    stream.set_pipeline(eng.psos.df_topk16_s1);
    stream.set_buffer(l_bf, 0); stream.set_buffer(tile_vals, 1); stream.set_buffer(tile_ids, 2);
    stream.set_bytes(&sp, sizeof(sp), 3);
    stream.dispatch(MTLSizeMake(1, S, 64), MTLSizeMake(256, 1, 1));
    stream.barrier();

    stream.set_pipeline(eng.psos.df_topk16_s2);
    stream.set_buffer(tile_vals, 0); stream.set_buffer(tile_ids, 1);
    stream.set_buffer(cand_ids_sh, 2); stream.set_buffer(unary_sh, 3); stream.set_bytes(&sp, sizeof(sp), 4);
    stream.dispatch(MTLSizeMake(1, S, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();

    stream.set_pipeline(eng.psos.df_pair_scores);
    stream.set_buffer(cand_ids_sh, 0); stream.set_buffer(h_proj, 1);
    stream.set_buffer(eng.dflash.selector_pred_cb, 2); stream.set_buffer(eng.dflash.selector_succ_cb, 3);
    stream.set_buffer(pair_sh, 4); stream.set_bytes(&sp, sizeof(sp), 5);
    stream.dispatch(MTLSizeMake(1, (S * 256u + 7u) / 8u, 1), MTLSizeMake(256, 1, 1));
  } else if (eng.lm_head.bits > 0u) {
    encode_lm_head_argmax(
        stream, arena, normed_tail, eng.lm_head.w, eng.lm_head.s, eng.lm_head.b,
        S, v_sub, H, eng.lm_head.bits, eng.lm_head.gs,
        argmax_shared, eng.lm_head.is_f16 ? 2u : 0u, prescaled_x, prescaled_unscale, nullptr, eff_pre, eff_tail);
  } else {
    const BufRef l_bf = OxilArena::wrap(eng.logits_bf16_buf, 0, std::uint64_t(S) * eng.vocab_size * 2ULL);
    const BufRef l_f32 = OxilArena::wrap(eng.logits_f32_buf, 0, std::uint64_t(S) * eng.vocab_size * 4ULL);
    encode_univ_linear(stream, arena, normed_tail, eng.lm_head, l_bf, S, prescaled_x, prescaled_unscale);
    stream.barrier();
    struct { std::uint32_t count; float mult, softcap; std::uint32_t pad0; } lp{S * eng.vocab_size, 1.0f, 0.0f, 0u};
    stream.set_pipeline(eng.psos.logits_f32);
    stream.set_buffer(l_bf, 0); stream.set_buffer(l_f32, 1); stream.set_bytes(&lp, sizeof(lp), 2);
    stream.dispatch(MTLSizeMake((lp.count + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
  }
}

UnivDraftLatticeOut read_dflash_lattice_out(UnivEngineImpl& eng, std::uint32_t B) {
  const std::uint32_t S = B - 1u;
  UnivDraftLatticeOut out{};
  out.n_slots = S;
  if (univ_use_dflash_selector(eng, S)) {
    out.k_cand = 16u;
    const auto* ids = static_cast<const std::uint32_t*>(eng.arena->shared_ptr(0u));
    const auto* unary = static_cast<const float*>(eng.arena->shared_ptr(1024u));
    const auto* pairs = static_cast<const float*>(eng.arena->shared_ptr(2048u));
    out.cand_ids.reserve(S * 16u); out.cand_probs.reserve(S * 16u); out.pair_scores.reserve(S * 256u);
    for (std::uint32_t i = 0u; i < S * 16u; ++i) { out.cand_ids.push_back(ids[i]); out.cand_probs.push_back(unary[i]); }
    for (std::uint32_t i = 0u; i < S * 256u; ++i) out.pair_scores.push_back(pairs[i]);
  } else {
    out.k_cand = (S > 0u) ? 1u : 0u;
    out.cand_ids.reserve(S); out.cand_probs.reserve(S);
    if (eng.lm_head.bits > 0u) {
      const auto* ids = static_cast<const std::uint32_t*>(eng.arena->shared_ptr(0u));
      for (std::uint32_t i = 0u; i < S; ++i) { out.cand_ids.push_back(ids[i]); out.cand_probs.push_back(1.0986f); }
    } else {
      const float* lptr = static_cast<const float*>(eng.logits_f32_buf.contents);
      for (std::uint32_t i = 0u; i < S; ++i) {
        const float* row = lptr + std::size_t(i) * eng.vocab_size;
        std::uint32_t best = 0u; float best_v = row[0];
        for (std::uint32_t v = 1u; v < eng.vocab_size; ++v) { if (row[v] > best_v) { best_v = row[v]; best = v; } }
        out.cand_ids.push_back(best); out.cand_probs.push_back(1.0986f);
      }
    }
  }
  return out;
}

void UnivEngineImpl::encode_scatter_dflash_taps_ex(
    OxilCommandStream& st, OxilArena& ar, UnivSessionSlot& sl, const BufRef& tap_src,
    std::uint32_t n_tok, std::int32_t start_pos, const BufRef* ahead_state,
    UnivJoinedKv* joined, unsigned width) {
  if (!dflash.enabled || n_tok == 0u) return;
  const std::uint32_t H = dflash.hidden_size, NKV = dflash.n_kv;
  const float neg_log2_step = static_cast<float>(-2.0 * std::log2(static_cast<double>(dflash.rope_theta)) / 128.0);
  const bool fuse_prescale = !joined && !OxilContext::instance().caps().has_metal32_bfloat && (n_tok > 2u);
  const std::uint32_t n_pad = (n_tok + 7u) & ~7u;
  const std::uint64_t kv_bytes = std::uint64_t(n_tok) * NKV * 128ULL * 2ULL;
  const std::uint64_t kv_stride = (kv_bytes + 255ULL) & ~255ULL;
  const BufRef ctx_proj = ar.alloc_scratch(std::uint64_t(n_tok) * H * 2ULL);
  const BufRef ctx_h = ar.alloc_scratch(std::uint64_t(n_tok + width) * H * 2ULL);
  BufRef ctx_mma = ctx_h, ctx_unscale = ctx_h;
  if (fuse_prescale) {
    ctx_mma = ar.alloc_scratch(static_cast<std::uint64_t>(n_pad) * H * 2ULL);
    ctx_unscale = ar.alloc_scratch(static_cast<std::uint64_t>(n_pad) * 4ULL);
  }
  const BufRef* px_ptr = fuse_prescale ? &ctx_mma : nullptr;
  const BufRef* pu_ptr = fuse_prescale ? &ctx_unscale : nullptr;

  encode_univ_linear(st, ar, tap_src, dflash.fc, ctx_proj, n_tok);
  st.barrier();
  encode_df_rms(st, psos.df_rmsnorm, ctx_proj, dflash.hidden_norm, ctx_h, ctx_mma, ctx_unscale,
                H, dflash.rms_eps, n_tok, fuse_prescale, fuse_prescale ? n_pad : n_tok);
  if (!ahead_state && sl.df_ctx_len > 0u && sl.df_ctx_pos != start_pos) { sl.df_ctx_len = 0u; sl.df_write_head = 0u; }
  if (joined) {
    const auto rows = n_tok + width;
    const auto bytes = std::uint64_t(rows) * NKV * 256u;
    *joined = {n_tok, sl.df_write_head, start_pos, ctx_h, ar.alloc_scratch(bytes), ar.alloc_scratch(bytes), {}, {}};
    if (!OxilContext::instance().caps().has_metal32_bfloat) {
      const auto pad = (rows + 7u) & ~7u;
      joined->prescaled = ar.alloc_scratch(std::uint64_t(pad) * H * 2u);
      joined->scale = ar.alloc_scratch(pad * 4u);
    }
    sl.df_write_head = (sl.df_write_head + n_tok) % dflash.max_ctx;
    sl.df_ctx_len = std::min(dflash.max_ctx, sl.df_ctx_len + n_tok);
    sl.df_ctx_pos = start_pos + static_cast<std::int32_t>(n_tok);
    return;
  }
  const BufRef k_all = ar.alloc_scratch(kv_stride * std::uint64_t(dflash.num_layers));
  const BufRef v_all = ar.alloc_scratch(kv_stride * std::uint64_t(dflash.num_layers));
  for (std::uint32_t li = 0u; li < dflash.num_layers; ++li) {
    const auto& ly = dflash.layers[li];
    const BufRef k_li{k_all.mtl_buf, k_all.offset + std::uint64_t(li) * kv_stride, kv_bytes};
    const BufRef v_li{v_all.mtl_buf, v_all.offset + std::uint64_t(li) * kv_stride, kv_bytes};
    if (&st == stream.get()) {
      encode_univ_group(*this, ctx_h, n_tok, px_ptr, pu_ptr, {{ly.k_proj, k_li}, {ly.v_proj, v_li}});
    } else {
      encode_univ_linear(st, ar, ctx_h, ly.k_proj, k_li, n_tok, px_ptr, pu_ptr);
      encode_univ_linear(st, ar, ctx_h, ly.v_proj, v_li, n_tok, px_ptr, pu_ptr);
    }
  }
  st.barrier();
  st.set_pipeline(ahead_state ? psos.df_ctx_kv_scatter_indirect : psos.df_ctx_scatter);
  for (std::uint32_t li = 0u; li < dflash.num_layers; ++li) {
    const auto& ly = dflash.layers[li];
    const BufRef k_li{k_all.mtl_buf, k_all.offset + std::uint64_t(li) * kv_stride, kv_bytes};
    const BufRef v_li{v_all.mtl_buf, v_all.offset + std::uint64_t(li) * kv_stride, kv_bytes};
    DfCtxScatterParamsHost sp{
        NKV, n_tok, dflash.max_ctx, sl.df_write_head, start_pos, neg_log2_step, dflash.rms_eps, ly.k_norm.is_f16 ? 1u : 0u};
    st.set_buffer(k_li, 0); st.set_buffer(v_li, 1); st.set_buffer(ly.k_norm.buf, 2);
    st.set_buffer(OxilArena::wrap(sl.df_ring_k[li], 0, sl.df_ring_k[li].length), 3);
    st.set_buffer(OxilArena::wrap(sl.df_ring_v[li], 0, sl.df_ring_v[li].length), 4);
    if (ahead_state) { st.set_buffer(*ahead_state, 5); st.set_bytes(&sp, sizeof(sp), 6); }
    else { st.set_bytes(&sp, sizeof(sp), 5); }
    st.dispatch(MTLSizeMake(1, 2u * NKV, n_tok), MTLSizeMake(32, 1, 1));
  }
  st.barrier();
  if (!ahead_state) {
    sl.df_write_head = (sl.df_write_head + n_tok) % dflash.max_ctx;
    sl.df_ctx_len = std::min(dflash.max_ctx, sl.df_ctx_len + n_tok);
    sl.df_ctx_pos = start_pos + static_cast<std::int32_t>(n_tok);
  }
}

void UnivEngineImpl::encode_scatter_dflash_taps(std::uint32_t n_tok, std::int32_t start_pos) {
  if (!dflash.enabled || n_tok == 0u) return;
  if (n_tok > dflash.last_tap_tokens) throw std::runtime_error("oxil-metal univ: scatter_dflash_taps exceeds captured taps");
  compact_univ_tree(*this, n_tok);
  auto& sl = active_slot();
  ensure_slot_dflash_ring(sl);
  encode_scatter_dflash_taps_ex(*stream, *arena, sl, OxilArena::wrap(dflash.tap_buf, 0u, dflash.tap_buf.length), n_tok, start_pos);
}

void UnivEngineImpl::scatter_dflash_taps(std::uint32_t n_tok, std::int32_t start_pos) {
  @autoreleasepool {
    if (!dflash.enabled || n_tok == 0u) return;
    drain_draft_ahead_locked();
    ensure_slot_dflash_ring(active_slot());
    arena->reset_scratch();
    struct StreamGuard { OxilCommandStream* s; bool armed = true; ~StreamGuard() { if (armed && s) s->abort(); } } guard{stream.get()};
    stream->begin(); attach_residency(true);
    encode_scatter_dflash_taps(n_tok, start_pos);
    stream->commit_and_wait(); guard.armed = false;
  }
}

UnivDraftLatticeOut UnivEngineImpl::run_dflash_draft_lattice(
    std::uint32_t anchor_id, std::uint32_t block_size, bool build_tree) {
  @autoreleasepool {
    if (!dflash.enabled) throw std::runtime_error("oxil-metal univ: DFlash2 is not loaded");
    drain_draft_ahead_locked();
    auto& sl = active_slot();
    ensure_slot_dflash_ring(sl);
    if (sl.df_ctx_len > 0u && sl.df_ctx_pos != static_cast<std::int32_t>(sl.kv_pos)) {
      sl.df_ctx_len = 0u; sl.df_write_head = 0u; sl.df_ctx_pos = static_cast<std::int32_t>(sl.kv_pos);
    }
    const std::uint32_t B = std::clamp(block_size, 2u, std::min(dflash.block_size, 32u)), S = B - 1u;
    ensure_logits_buf(B);
    arena->reset_scratch();
    const BufRef argmax_shared = arena->shared_ref(0u, std::uint64_t(S) * 4ULL);
    const BufRef normed_tail = arena->alloc_scratch(std::uint64_t(S) * dflash.hidden_size * 2ULL);
    const bool head_pre = !OxilContext::instance().caps().has_metal32_bfloat && (S > 2u) &&
        (univ_use_dflash_selector(*this, S) || lm_head.bits == 0u);
    const UnivVocabTier tier = (lm_head.bits > 0u) ? sl.vocab_win.select_tier(vocab_size, anchor_id) : UnivVocabTier{0u, 0u, vocab_size};
    struct StreamGuard { OxilCommandStream* s; bool armed = true; ~StreamGuard() { if (armed && s) s->abort(); } } guard{stream.get()};
    stream->begin(); attach_residency(true);
    BufRef hx_mma{}, hx_un{};
    encode_dflash_layers(*stream, *arena, *this, sl, anchor_id, B, normed_tail, nullptr, head_pre, &hx_mma, &hx_un);
    encode_dflash_head_and_select(*stream, *arena, *this, normed_tail, anchor_id, B, tier.out_n, tier.prefix_rows,
        tier.tail_start, argmax_shared, head_pre ? &hx_mma : nullptr, head_pre ? &hx_un : nullptr);
    if (build_tree && univ_use_dflash_selector(*this, S)) encode_univ_tree(*this, anchor_id, B);
    stream->commit_and_wait(); guard.armed = false;
    return read_dflash_lattice_out(*this, B);
  }
}

void UnivEngineImpl::run_dflash_draft(std::uint32_t anchor_id, std::uint32_t block_size, std::uint32_t* out_ids) {
  (void)run_dflash_draft_lattice(anchor_id, block_size, true);
  read_dflash_linear_ids(*this, anchor_id, block_size, out_ids);
}

void UnivEngineImpl::run_dflash_commit_and_draft(
    std::uint32_t n_accepted, std::uint32_t anchor_id, std::uint32_t block_size, std::uint32_t* out_ids) {
  @autoreleasepool {
    if (!dflash.enabled) throw std::runtime_error("oxil-metal univ: DFlash2 is not loaded");
    drain_draft_ahead_locked();
    if (n_accepted == 0u || n_accepted > dflash.last_tap_tokens) {
      throw std::runtime_error("oxil-metal univ: invalid n_accepted for dflash_commit_and_draft");
    }
    auto& sl = active_slot();
    ensure_slot_dflash_ring(sl);
    const std::uint32_t B = std::clamp(block_size, 2u, std::min(dflash.block_size, 32u)), S = B - 1u;
    ensure_logits_buf(B);
    sl.kv_pos = static_cast<std::uint32_t>(dflash.last_tap_start_pos) + n_accepted;
    arena->reset_scratch();
    const BufRef argmax_shared = arena->shared_ref(0u, std::uint64_t(S) * 4ULL);
    const BufRef normed_tail = arena->alloc_scratch(std::uint64_t(S) * dflash.hidden_size * 2ULL);
    const bool head_pre = !OxilContext::instance().caps().has_metal32_bfloat && (S > 2u) &&
        (univ_use_dflash_selector(*this, S) || lm_head.bits == 0u);
    const UnivVocabTier tier = (lm_head.bits > 0u) ? sl.vocab_win.select_tier(vocab_size, anchor_id) : UnivVocabTier{0u, 0u, vocab_size};
    struct StreamGuard { OxilCommandStream* s; bool armed = true; ~StreamGuard() { if (armed && s) s->abort(); } } guard{stream.get()};
    stream->begin(); attach_residency(true);
    compact_univ_tree(*this, n_accepted);
    UnivJoinedKv joined{};
    auto* context = can_join_draft_kv(*this, n_accepted, B) ? &joined : nullptr;
    encode_scatter_dflash_taps_ex(*stream, *arena, sl, OxilArena::wrap(dflash.tap_buf, 0, dflash.tap_buf.length),
        n_accepted, dflash.last_tap_start_pos, nullptr, context, context ? B : 0u);
    dflash.last_tap_tokens = 0u;
    BufRef hx_mma{}, hx_un{};
    encode_dflash_layers(*stream, *arena, *this, sl, anchor_id, B, normed_tail, nullptr, head_pre, &hx_mma, &hx_un, context);
    encode_dflash_head_and_select(*stream, *arena, *this, normed_tail, anchor_id, B, tier.out_n, tier.prefix_rows,
        tier.tail_start, argmax_shared, head_pre ? &hx_mma : nullptr, head_pre ? &hx_un : nullptr);
    if (univ_use_dflash_selector(*this, S)) encode_univ_tree(*this, anchor_id, B);
    stream->commit_and_wait(); guard.armed = false;
    read_dflash_linear_ids(*this, anchor_id, B, out_ids);
  }
}

rust::Vec<std::uint32_t> oxil_metal_univ_dflash_draft(std::uint64_t handle, std::uint32_t anchor_id, std::uint32_t block_size) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t b = std::clamp(block_size, 2u, std::min(eng.dflash.block_size, 32u));
  rust::Vec<std::uint32_t> out; out.reserve(b);
  for (std::uint32_t i = 0u; i < b; ++i) out.push_back(0u);
  eng.run_dflash_draft(anchor_id, b, out.data());
  return out;
}

UnivDraftLatticeOut oxil_metal_univ_dflash_draft_lattice(std::uint64_t handle, std::uint32_t anchor_id, std::uint32_t block_size) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  return eng.run_dflash_draft_lattice(anchor_id, std::clamp(block_size, 2u, std::min(eng.dflash.block_size, 32u)));
}

rust::Vec<std::uint32_t> oxil_metal_univ_dflash_commit_and_draft(
    std::uint64_t handle, std::uint32_t n_accepted, std::uint32_t anchor_id, std::uint32_t block_size) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t b = std::clamp(block_size, 2u, std::min(eng.dflash.block_size, 32u));
  rust::Vec<std::uint32_t> out; out.reserve(b);
  for (std::uint32_t i = 0u; i < b; ++i) out.push_back(0u);
  eng.run_dflash_commit_and_draft(n_accepted, anchor_id, b, out.data());
  return out;
}

bool oxil_metal_univ_adaptive_block(std::uint64_t handle) {
  const auto& df = require_univ_engine(handle).dflash;
  const auto* raw = std::getenv("OXIL_UNIV_DFLASH_BLOCK");
  const int width = raw ? std::atoi(raw) : 0;
  return glimmer_enabled("OXIL_UNIV_DFLASH_ADAPTIVE") && df.enabled && df.block_size >= 8u &&
         !(width >= 2 && unsigned(width) <= std::min(df.block_size, 16u));
}

std::uint32_t oxil_metal_univ_optimal_dflash_block(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle);
  if (!eng.dflash.enabled) return 1u;
  const std::uint32_t max_b = std::min(eng.dflash.block_size, 16u);
  if (const char* env_b = std::getenv("OXIL_UNIV_DFLASH_BLOCK")) {
    const int v = std::atoi(env_b);
    if (v >= 2 && v <= static_cast<int>(max_b)) return static_cast<std::uint32_t>(v);
  }
  return OxilContext::instance().caps().has_metal32_bfloat ? max_b : std::min(max_b, 8u);
}

void oxil_metal_univ_dflash_commit(std::uint64_t handle, std::uint32_t n_accepted) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  if (!eng.dflash.enabled) return;
  eng.drain_draft_ahead_locked();
  if (n_accepted == 0u || n_accepted > eng.dflash.last_tap_tokens) {
    throw std::runtime_error("oxil-metal univ: invalid n_accepted for dflash_commit");
  }
  eng.active_slot().kv_pos = static_cast<std::uint32_t>(eng.dflash.last_tap_start_pos) + n_accepted;
  eng.scatter_dflash_taps(n_accepted, eng.dflash.last_tap_start_pos);
  eng.dflash.last_tap_tokens = 0u;
}

}  // namespace oxil::metal
