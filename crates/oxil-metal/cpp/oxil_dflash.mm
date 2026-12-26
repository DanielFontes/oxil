#import "oxil_dflash.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#import "oxil_qgemm.hpp"
#import "oxil_qgemm_a9_reg.hpp"
#import "oxil_qwen4.hpp"
#import "shaders/dflash_1cb.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace oxil::metal {

namespace {

struct EmbedParams { std::uint32_t anchor_id, mask_id, block_size, H, bits, gs, is_f16, pad; };
struct RmsParams {
  std::uint32_t H; float eps;
  std::uint32_t zero_centered, norms_is_f16, rows, skip_rows, emit_prescale, pad0;
};
struct SwiGluParams { std::uint32_t inter, rows, emit_prescale, pad0; };
struct ConvParams { std::uint32_t H, G, GS, TAPS, SIDE, HAS_RES, rows, emit_prescale; };
struct CtxKvScatterParams {
  std::uint32_t n_kv, n_tok, max_ctx, write_head;
  std::int32_t start_pos; float neg_log2_step, eps;
  std::uint32_t ring_is_f16, norms_is_f16, pad0;
};
struct QkvPrepParams {
  std::uint32_t n_q, n_kv, blk_len; std::int32_t offset;
  float neg_log2_step, eps; std::uint32_t norms_is_f16, pad0;
};
struct RingAttnParams {
  std::int32_t ctx_len, cap, blk_len, is_causal, splits;
  std::uint32_t n_q; float scale; std::uint32_t ring_is_f16;
};
struct SelectParams {
  std::uint32_t S, V, R, anchor_id, vocab_prefix, vocab_tail_start;
  float out_mult, softcap; std::uint32_t norms_is_f16, pad0;
};

id<MTLComputePipelineState> get_df_pso(const char* fn_name) {
  std::uint64_t h = 14695981039346656037ULL;
  for (const char* p = fn_name; *p; ++p) {
    h ^= static_cast<std::uint8_t>(*p);
    h *= 1099511628211ULL;
  }
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;

  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lang_ver = bf16 ? 32u : 31u;
  const std::string key = std::string("df3_") + fn_name + (bf16 ? "_a10" : "_a8");
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_dflash_1cb_source(bf16);
    pso = ctx.get_pipeline(key, src.c_str(), fn_name, lang_ver);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

void encode_linear(
    OxilCommandStream& stream, OxilArena& arena, const DFlashLinearDesc& lin,
    const BufRef& x, const BufRef& y, std::uint32_t m,
    std::uint32_t out_n_override = 0u, std::uint32_t prefix_rows = 0u, std::uint32_t tail_start = 0u,
    const BufRef* prescaled_x = nullptr, const BufRef* prescaled_unscale = nullptr,
    bool x_is_f16 = false, const BufRef* fitq_x_rot = nullptr, const BufRef* fitq_partial = nullptr) {
  if (lin.kind == 2u || lin.kind == 3u) {
    encode_q4_fitq_linear(
        stream, lin, x, y, m, *fitq_x_rot, *fitq_partial, x_is_f16, false,
        out_n_override, prefix_rows, tail_start);
    return;
  }
  const std::uint32_t n = (out_n_override > 0u) ? out_n_override : lin.out_features;
  const std::uint32_t k = lin.in_features;
  const std::uint32_t dtype_flags = (x_is_f16 ? 1u : 0u) | (lin.is_f16 ? 2u : 0u);
  const BufRef w{lin.w_buf, lin.w_off, 0};
  if (lin.bits == 0u) {
    encode_dense_bf16_auto(
        stream, arena, x, w, y, m, n, k, prescaled_x, prescaled_unscale, dtype_flags);
  } else {
    const BufRef s{lin.s_buf, lin.s_off, 0};
    const BufRef b{lin.b_buf, lin.b_off, 0};
    encode_qgemm_auto(
        stream, arena, x, w, s, b, y, m, n, k, lin.bits, lin.group_size,
        prefix_rows, tail_start, prescaled_x, prescaled_unscale, dtype_flags);
  }
}

void encode_rmsnorm(
    OxilCommandStream& stream, const BufRef& x, const BufRef& w, const BufRef& y,
    std::uint32_t rows, std::uint32_t h, float eps, bool norms_is_f16,
    const BufRef& x_mma, const BufRef& x_unscale, bool emit_prescale = false,
    std::uint32_t skip_rows = 0u, bool zero_centered = false) {
  const std::uint32_t active = (rows > skip_rows) ? (rows - skip_rows) : 0u;
  const std::uint32_t pad = emit_prescale ? ((active + 7u) & ~7u) : 0u;
  const std::uint32_t grid_y = std::max(rows, skip_rows + pad);
  RmsParams p{h, eps, zero_centered ? 1u : 0u, norms_is_f16 ? 1u : 0u, rows, skip_rows, emit_prescale ? 1u : 0u, 0u};
  stream.set_pipeline(get_df_pso("oxil_rmsnorm_bf16"));
  stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(y, 2);
  stream.set_buffer(x_mma, 3); stream.set_buffer(x_unscale, 4); stream.set_bytes(&p, sizeof(p), 5);
  stream.dispatch(MTLSizeMake(1, grid_y, 1), MTLSizeMake(256, 1, 1));
}

void encode_add(
    OxilCommandStream& stream, const BufRef& a, const BufRef& b, const BufRef& y,
    std::uint32_t rows, std::uint32_t width) {
  stream.set_pipeline(get_df_pso("oxil_add_bf16"));
  stream.set_buffer(a, 0); stream.set_buffer(b, 1); stream.set_buffer(y, 2);
  stream.set_bytes(&width, sizeof(width), 3);
  stream.dispatch(MTLSizeMake(1, rows, 1), MTLSizeMake(256, 1, 1));
}

void encode_grouped_conv(
    OxilCommandStream& stream, const DFlashConvDesc& conv, const BufRef& x,
    const BufRef& proj, const BufRef* residual, const BufRef& out,
    std::uint32_t rows, std::uint32_t h, std::uint32_t side,
    const BufRef& x_mma, const BufRef& x_unscale, bool emit_prescale = false) {
  const std::uint32_t grid_y = emit_prescale ? ((rows + 7u) & ~7u) : rows;
  ConvParams p{h, conv.num_groups, conv.group_size, conv.taps, side, residual ? 1u : 0u, rows, emit_prescale ? 1u : 0u};
  const BufRef base = (side == 0u)
      ? BufRef{conv.base_s0_buf, conv.base_s0_off, 0}
      : BufRef{conv.base_s1_buf, conv.base_s1_off, 0};
  stream.set_pipeline(get_df_pso("oxil_dflash_grouped_conv"));
  stream.set_buffer(x, 0); stream.set_buffer(proj, 1); stream.set_buffer(base, 2);
  stream.set_buffer(residual ? *residual : x, 3); stream.set_buffer(out, 4);
  stream.set_buffer(x_mma, 5); stream.set_buffer(x_unscale, 6); stream.set_bytes(&p, sizeof(p), 7);
  stream.dispatch(MTLSizeMake(1, grid_y, 1), MTLSizeMake(256, 1, 1));
}

bool df_lin_needs_prescale(OxilCommandStream& stream, const DFlashLinearDesc& lin, std::uint32_t m) {
  if (lin.kind >= 2u) return false;
  return qgemm_needs_prescale(
      stream.using_metal4(), m, lin.out_features, lin.in_features,
      lin.bits, lin.group_size, 0u, lin.is_f16 ? 2u : 0u, lin.w_off);
}

void encode_linear_reused(
    OxilCommandStream& stream, OxilArena& arena, const DFlashLinearDesc& lin,
    const BufRef& x, const BufRef& y, std::uint32_t m,
    const BufRef& x_mma, const BufRef& x_unscale,
    const BufRef& fitq_x_rot, const BufRef& fitq_partial,
    bool x_is_f16 = false, bool already_prescaled = false) {
  if (lin.kind == 2u || lin.kind == 3u) {
    encode_q4_fitq_linear(stream, lin, x, y, m, fitq_x_rot, fitq_partial, x_is_f16, false);
    return;
  }
  const std::uint32_t df = (x_is_f16 ? 1u : 0u) | (lin.is_f16 ? 2u : 0u);
  const bool need_pre = qgemm_needs_prescale(
      stream.using_metal4(), m, lin.out_features, lin.in_features,
      lin.bits, lin.group_size, 0u, df, lin.w_off);
  const bool use_t16 = !need_pre && lin.bits > 0u &&
      qgemm_wants_a9_table16(m) &&
      qgemm_a9_reg_eligible(m, lin.in_features, lin.bits, lin.group_size, lin.w_off);
  if (need_pre) {
    if (!already_prescaled) {
      encode_prescale_x(stream, x, x_mma, x_unscale, m, lin.in_features, x_is_f16);
      stream.barrier();
    }
    encode_linear(stream, arena, lin, x, y, m, 0u, 0u, 0u, &x_mma, &x_unscale, x_is_f16);
  } else if (use_t16) {
    if (!already_prescaled) {
      encode_table16_x(stream, x, x_mma, x_unscale, m, lin.in_features, x_is_f16);
      stream.barrier();
    }
    encode_linear(stream, arena, lin, x, y, m, 0u, 0u, 0u, &x_mma, &x_unscale, x_is_f16);
  } else {
    encode_linear(stream, arena, lin, x, y, m, 0u, 0u, 0u, nullptr, nullptr, x_is_f16);
  }
}

void collect_raw_buf(
    std::vector<std::uint64_t>& dst, std::unordered_set<std::uint64_t>& seen, std::uint64_t raw) {
  if (raw != 0ULL && seen.insert(raw).second) dst.push_back(raw);
}
void collect_linear(
    std::vector<std::uint64_t>& dst, std::unordered_set<std::uint64_t>& seen, const DFlashLinearDesc& lin) {
  collect_raw_buf(dst, seen, lin.w_buf);
  if (lin.kind == 1u && lin.bits > 0u) { collect_raw_buf(dst, seen, lin.s_buf); collect_raw_buf(dst, seen, lin.b_buf); }
  else if (lin.kind >= 2u) {
    collect_raw_buf(dst, seen, lin.rscale_buf); collect_raw_buf(dst, seen, lin.isign_buf);
    collect_raw_buf(dst, seen, lin.osign_buf); collect_raw_buf(dst, seen, lin.expert_codes_buf);
    collect_raw_buf(dst, seen, lin.word_offsets_buf);
  }
}
void collect_conv(
    std::vector<std::uint64_t>& dst, std::unordered_set<std::uint64_t>& seen, const DFlashConvDesc& conv) {
  if (!conv.present) return;
  collect_raw_buf(dst, seen, conv.base_s0_buf); collect_raw_buf(dst, seen, conv.base_s1_buf);
  collect_linear(dst, seen, conv.kernel_proj);
}

// Persistent reusable arena + Metal 3/4 streams + self-contained transient residency set (zero per-step alloc!).
struct DFlashRuntime {
  std::mutex mu;
  std::unique_ptr<OxilArena> arena;
  std::unique_ptr<OxilCommandStream> stream_m3;
  std::unique_ptr<OxilCommandStream> stream_m4;
  std::uint64_t pinned_embed = 0;
  std::uint64_t pinned_lm = 0;
  std::uint64_t pinned_norm = 0;
  std::uint64_t pinned_epoch = 0;
  std::uint64_t pinned_ctx_buf = 0;
  std::vector<std::uint64_t> dflash_weight_bufs;
  OxilTransientResidency transient_res;

  OxilArena& ensure_arena(std::uint64_t private_need, std::uint64_t shared_need) {
    if (!arena || arena->private_capacity() < private_need ||
        arena->shared_capacity() < shared_need) {
      const std::uint64_t cur_p = arena ? arena->private_capacity() : 0ULL;
      const std::uint64_t cur_s = arena ? arena->shared_capacity() : 0ULL;
      const std::uint64_t alloc_p =
          ((std::max(private_need, cur_p * 2ULL) + (4ULL << 20) - 1ULL) & ~((4ULL << 20) - 1ULL));
      const std::uint64_t alloc_s = std::max(shared_need, cur_s * 2ULL);
      if (arena) {
        transient_res.clear();
        pinned_ctx_buf = 0ULL;
      }
      arena = std::make_unique<OxilArena>(OxilContext::instance().device(), alloc_p, alloc_s);
    }
    arena->reset_scratch();
    return *arena;
  }

  OxilCommandStream& ensure_stream(bool prefer_metal4) {
    auto& ctx = OxilContext::instance();
    if (prefer_metal4 && ctx.caps().has_metal4_queue && ctx.caps().has_residency_set) {
      if (!stream_m4) stream_m4 = std::make_unique<OxilCommandStream>(true, false);
      return *stream_m4;
    }
    if (!stream_m3) stream_m3 = std::make_unique<OxilCommandStream>(false);
    return *stream_m3;
  }

  void ensure_plan_pinned(const DFlashPlanDesc& plan) {
    const std::uint64_t cur_epoch = OxilContext::instance().weight_residency_epoch();
    if (pinned_epoch == cur_epoch && !dflash_weight_bufs.empty() &&
        pinned_embed == plan.embed_tokens.w_buf &&
        pinned_lm == plan.lm_head.w_buf && pinned_norm == plan.norm_buf) {
      return;
    }
    dflash_weight_bufs.clear();
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(plan.layers.size() * 24u + 32u);
    collect_linear(dflash_weight_bufs, seen, plan.embed_tokens); collect_linear(dflash_weight_bufs, seen, plan.lm_head);
    collect_linear(dflash_weight_bufs, seen, plan.fc); collect_raw_buf(dflash_weight_bufs, seen, plan.hidden_norm_buf);
    collect_raw_buf(dflash_weight_bufs, seen, plan.norm_buf); collect_linear(dflash_weight_bufs, seen, plan.sel_hidden_proj);
    collect_raw_buf(dflash_weight_bufs, seen, plan.sel_pred_cb_buf); collect_raw_buf(dflash_weight_bufs, seen, plan.sel_succ_cb_buf);
    for (const auto& layer : plan.layers) {
      collect_raw_buf(dflash_weight_bufs, seen, layer.input_ln_buf); collect_raw_buf(dflash_weight_bufs, seen, layer.post_attn_ln_buf);
      collect_raw_buf(dflash_weight_bufs, seen, layer.q_norm_buf); collect_raw_buf(dflash_weight_bufs, seen, layer.k_norm_buf);
      collect_conv(dflash_weight_bufs, seen, layer.attn_conv); collect_conv(dflash_weight_bufs, seen, layer.mlp_conv);
      collect_linear(dflash_weight_bufs, seen, layer.qkv_proj); collect_linear(dflash_weight_bufs, seen, layer.kv_proj);
      collect_linear(dflash_weight_bufs, seen, layer.o_proj); collect_linear(dflash_weight_bufs, seen, layer.gate_up_proj);
      collect_linear(dflash_weight_bufs, seen, layer.down_proj);
    }
    pinned_embed = plan.embed_tokens.w_buf;
    pinned_lm = plan.lm_head.w_buf;
    pinned_norm = plan.norm_buf;
    pinned_epoch = cur_epoch;
  }

  void attach_transient_residency(
      OxilCommandStream& stream,
      std::uint64_t ctx_hidden_buf,
      rust::Slice<const std::uint64_t> ring_k_bufs,
      rust::Slice<const std::uint64_t> ring_v_bufs) {
    if (!stream.using_metal4()) return;
    std::vector<id<MTLBuffer>> stable;
    std::vector<id<MTLBuffer>> step;
    stable.reserve(dflash_weight_bufs.size() + ring_k_bufs.size() + ring_v_bufs.size() + 6u);
    auto push_raw = [](std::vector<id<MTLBuffer>>& dst, std::uint64_t raw) {
      if (raw != 0ULL) dst.push_back((__bridge id<MTLBuffer>)reinterpret_cast<void*>(raw));
    };
    if (arena) {
      if (arena->private_buf()) stable.push_back(arena->private_buf());
      if (arena->shared_buf()) stable.push_back(arena->shared_buf());
    }
    stream.collect_internal_buffers(stable);
    for (std::uint64_t raw : dflash_weight_bufs) push_raw(stable, raw);
    for (std::uint64_t raw : ring_k_bufs) push_raw(stable, raw);
    for (std::uint64_t raw : ring_v_bufs) push_raw(stable, raw);
    push_raw(stable, pinned_ctx_buf);
    if (ctx_hidden_buf != 0ULL && ctx_hidden_buf != pinned_ctx_buf) push_raw(step, ctx_hidden_buf);
    transient_res.attach(stream, nullptr, stable, step, "oxil.metal.dflash");
  }
};

DFlashRuntime& df_runtime() {
  static auto* rt = new DFlashRuntime();
  return *rt;
}

}  // namespace

DFlashStepOut oxil_metal_dflash_step(
    const DFlashPlanDesc& plan,
    std::uint64_t ctx_hidden_buf, std::uint64_t ctx_hidden_off, bool ctx_is_f16,
    std::uint32_t n_ctx, std::uint32_t write_head, std::int32_t start_pos,
    rust::Slice<const std::uint64_t> ring_k_bufs, rust::Slice<const std::uint64_t> ring_k_offs,
    rust::Slice<const std::uint64_t> ring_v_bufs, rust::Slice<const std::uint64_t> ring_v_offs,
    bool ring_is_f16, std::uint32_t max_ctx, std::uint32_t new_ctx_len,
    std::uint32_t anchor_id, std::int32_t pos_offset,
    std::uint32_t vocab_prefix, std::uint32_t vocab_tail_start, std::uint32_t vocab_sub_n,
    bool ctx_stable, bool prefer_metal4) {
  const std::uint32_t n_layers = static_cast<std::uint32_t>(plan.layers.size());
  if (n_layers == 0 || plan.head_dim != 128u || plan.block_size < 2u || plan.block_size > 8u ||
      plan.num_heads != plan.num_kv_heads * 8u || plan.selector_top_k != 16u) {
    throw std::invalid_argument("oxil_metal_dflash_step unsupported DFlash2 geometry");
  }
  if (ring_k_bufs.size() != n_layers || ring_v_bufs.size() != n_layers ||
      ring_k_offs.size() != n_layers || ring_v_offs.size() != n_layers) {
    throw std::invalid_argument("oxil_metal_dflash_step ring buffer slice count mismatch");
  }
  if (n_ctx > 8u || (n_ctx > 0u && (ctx_hidden_buf == 0ULL || max_ctx == 0u))) {
    throw std::invalid_argument("oxil_metal_dflash_step invalid n_ctx / ctx_hidden_buf / max_ctx");
  }
  const std::uint32_t V_sub_chk = (vocab_sub_n > 0u) ? vocab_sub_n : plan.vocab_size;
  if (V_sub_chk == 0u || V_sub_chk > 262144u) {
    throw std::invalid_argument("oxil_metal_dflash_step vocab_sub_n out of range (1..=262144)");
  }
  for (const auto& ly : plan.layers) {
    if ((ly.attn_conv.present && ly.attn_conv.kernel_proj.out_features > plan.hidden_size) ||
        (ly.mlp_conv.present && ly.mlp_conv.kernel_proj.out_features > plan.hidden_size)) {
      throw std::invalid_argument("oxil_metal_dflash_step conv kernel_proj exceeds hidden_size");
    }
  }

  @autoreleasepool {
    @try {
    auto& rt = df_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);

    const std::uint32_t B = plan.block_size, S = B - 1u, H = plan.hidden_size, I = plan.intermediate_size;
    const std::uint32_t NQ = plan.num_heads, NKV = plan.num_kv_heads, R = plan.selector_rank;
    const bool narrow_ok = !(plan.lm_head.kind == 0u && plan.lm_head.bits == 0u);
    const std::uint32_t V_sub = (narrow_ok && vocab_sub_n > 0u) ? vocab_sub_n : plan.vocab_size;
    const std::uint32_t eff_vocab_prefix = narrow_ok ? vocab_prefix : 0u;
    const std::uint32_t eff_vocab_tail = narrow_ok ? vocab_tail_start : 0u;
    const float neg_log2_step = static_cast<float>(-std::log2(static_cast<double>(plan.rope_theta)) / 64.0);
    const float attn_scale = 1.0f / std::sqrt(128.0f);

    // 8 MB private arena covers all intermediates + up to 248K BF16 logits cleanly (+ FITQ scratch when active).
    const bool nf16 = plan.norms_is_f16;
    const std::uint64_t logits_bytes = static_cast<std::uint64_t>(S) * V_sub * 2ULL;
    std::uint64_t max_k_df =
        std::max<std::uint64_t>(plan.fc.in_features, std::max<std::uint64_t>(NQ * 128u, std::max(H, I)));
    bool has_fitq = (plan.lm_head.kind == 2u || plan.lm_head.kind == 3u
        || plan.fc.kind >= 2u || plan.sel_hidden_proj.kind >= 2u);
    std::uint64_t fitq_part_elems = 0ULL;
    auto check_df_fitq = [&](const DFlashLinearDesc& l, std::uint32_t n_eff) {
      max_k_df = std::max<std::uint64_t>(max_k_df, l.in_features);
      if (l.kind == 2u) {
        has_fitq = true;
        const std::uint32_t sp = fitq_trellis_split_k(n_eff, l.in_features);
        if (sp > 1u || l.rot_out > 1u) fitq_part_elems = std::max(fitq_part_elems, static_cast<std::uint64_t>(sp) * n_eff);
      } else if (l.kind == 3u) {
        has_fitq = true;
        if (l.rot_out > 1u) fitq_part_elems = std::max(fitq_part_elems, static_cast<std::uint64_t>(n_eff));
      }
    };
    check_df_fitq(plan.lm_head, V_sub);
    check_df_fitq(plan.fc, plan.fc.out_features);
    check_df_fitq(plan.sel_hidden_proj, plan.sel_hidden_proj.out_features);
    for (const auto& ly : plan.layers) {
      if (ly.attn_conv.present) check_df_fitq(ly.attn_conv.kernel_proj, ly.attn_conv.kernel_proj.out_features);
      if (ly.mlp_conv.present) check_df_fitq(ly.mlp_conv.kernel_proj, ly.mlp_conv.kernel_proj.out_features);
      check_df_fitq(ly.qkv_proj, ly.qkv_proj.out_features);
      check_df_fitq(ly.kv_proj, ly.kv_proj.out_features);
      check_df_fitq(ly.o_proj, ly.o_proj.out_features);
      check_df_fitq(ly.gate_up_proj, ly.gate_up_proj.out_features);
      check_df_fitq(ly.down_proj, ly.down_proj.out_features);
    }
    const std::uint64_t fitq_xrot_bytes = has_fitq ? (8ULL * max_k_df * 2ULL) : 0ULL;
    const std::uint64_t fitq_part_bytes = has_fitq
        ? std::max<std::uint64_t>(256ULL, static_cast<std::uint64_t>(std::max(B, n_ctx)) * fitq_part_elems * 4ULL)
        : 0ULL;
    const std::int32_t splits = (new_ctx_len >= 1024u) ? 8 : ((new_ctx_len >= 256u) ? 4 : 1);
    const bool bf16_hw_arena = OxilContext::instance().caps().has_metal32_bfloat;
    const std::uint32_t max_bm = std::max(B, n_ctx);
    const std::uint32_t m_pad = (max_bm + 7u) & ~7u;
    const std::uint32_t t16_m = std::min(max_bm, 32u);
    const std::uint64_t sp_u64 = static_cast<std::uint64_t>(splits);
    const std::uint64_t ctx_kv_stride =
        (static_cast<std::uint64_t>(std::max(n_ctx, 1u)) * 2u * NKV * 128ULL * 2ULL + 255ULL) & ~255ULL;
    const std::uint64_t x_mma_bytes = std::max<std::uint64_t>(
        8ULL * max_k_df * 2ULL,
        bf16_hw_arena ? oxil_table16_bytes(t16_m, static_cast<std::uint32_t>(max_k_df))
                      : (static_cast<std::uint64_t>(m_pad) * max_k_df * 2ULL));
    const std::uint64_t x_unscale_bytes = std::max<std::uint64_t>(
        128ULL,
        bf16_hw_arena ? oxil_sums32_bytes(t16_m, static_cast<std::uint32_t>(max_k_df))
                      : (static_cast<std::uint64_t>(m_pad) * 4ULL));
    const std::uint64_t act_bytes =
        static_cast<std::uint64_t>(max_bm) * (2ULL * H) * 2ULL +
        static_cast<std::uint64_t>(B) * (5ULL * H + 3ULL * I + 4ULL * (NQ + 2u * NKV) * 128ULL) * 2ULL +
        static_cast<std::uint64_t>(NQ) * B * sp_u64 * 130ULL * 4ULL +
        static_cast<std::uint64_t>(S) * (R * 2ULL + 2ULL * 64ULL * 16ULL * 4ULL) +
        static_cast<std::uint64_t>(n_layers) * ctx_kv_stride +
        x_mma_bytes + x_unscale_bytes;
    const std::uint64_t priv_need =
        logits_bytes + fitq_xrot_bytes + fitq_part_bytes + act_bytes + 4ULL * 1024ULL * 1024ULL;
    OxilArena& arena = rt.ensure_arena(priv_need, 32ULL * 1024ULL);
    rt.ensure_plan_pinned(plan);

    // Pre-allocate shared output slices (total 8.06 KB for S=7!).
    const std::uint64_t ids_bytes = static_cast<std::uint64_t>(S) * 16ULL * 4ULL;
    const std::uint64_t unary_bytes = static_cast<std::uint64_t>(S) * 16ULL * 4ULL;
    const std::uint64_t pair_bytes = static_cast<std::uint64_t>(S) * 256ULL * 4ULL;
    const std::uint64_t off_ids = 0ULL;
    const std::uint64_t off_unary = (off_ids + ids_bytes + 255ULL) & ~255ULL;
    const std::uint64_t off_pair = (off_unary + unary_bytes + 255ULL) & ~255ULL;
    const BufRef out_ids = arena.shared_ref(off_ids, ids_bytes);
    const BufRef out_unary = arena.shared_ref(off_unary, unary_bytes);
    const BufRef out_pair = arena.shared_ref(off_pair, pair_bytes);

    // Scratch buffers in private VRAM (reused across all 5 layers; size ctx alias to max(B, n_ctx)!).
    const BufRef hidden_a = arena.alloc_scratch(static_cast<std::uint64_t>(B) * H * 2ULL);
    const BufRef hidden_b = arena.alloc_scratch(static_cast<std::uint64_t>(max_bm) * H * 2ULL);
    const BufRef x_norm = arena.alloc_scratch(static_cast<std::uint64_t>(max_bm) * H * 2ULL);
    const BufRef x_conv = arena.alloc_scratch(static_cast<std::uint64_t>(B) * H * 2ULL);
    const BufRef conv_proj = arena.alloc_scratch(static_cast<std::uint64_t>(B) * H * 2ULL);
    const BufRef qkv = arena.alloc_scratch(static_cast<std::uint64_t>(B) * (NQ + 2u * NKV) * 128ULL * 2ULL);
    const BufRef q_rot = arena.alloc_scratch(static_cast<std::uint64_t>(NQ) * B * 128ULL * 2ULL);
    const BufRef blk_k = arena.alloc_scratch(static_cast<std::uint64_t>(NKV) * B * 128ULL * 2ULL);
    const BufRef blk_v = arena.alloc_scratch(static_cast<std::uint64_t>(NKV) * B * 128ULL * 2ULL);
    const BufRef merged = arena.alloc_scratch(static_cast<std::uint64_t>(B) * NQ * 128ULL * 2ULL);
    const BufRef attn_out = arena.alloc_scratch(static_cast<std::uint64_t>(B) * H * 2ULL);
    const BufRef after_attn = arena.alloc_scratch(static_cast<std::uint64_t>(B) * H * 2ULL);
    const BufRef gu = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 2ULL * I * 2ULL);
    const BufRef act = arena.alloc_scratch(static_cast<std::uint64_t>(B) * I * 2ULL);
    const BufRef part_o = arena.alloc_scratch(static_cast<std::uint64_t>(NQ) * B * sp_u64 * 128ULL * 4ULL);
    const BufRef part_m = arena.alloc_scratch(static_cast<std::uint64_t>(NQ) * B * sp_u64 * 4ULL);
    const BufRef part_l = arena.alloc_scratch(static_cast<std::uint64_t>(NQ) * B * sp_u64 * 4ULL);
    const BufRef logits = arena.alloc_scratch(logits_bytes);
    const BufRef h_proj = arena.alloc_scratch(static_cast<std::uint64_t>(S) * R * 2ULL);
    const BufRef tile_vals = arena.alloc_scratch(static_cast<std::uint64_t>(S) * 64ULL * 16ULL * 4ULL);
    const BufRef tile_ids = arena.alloc_scratch(static_cast<std::uint64_t>(S) * 64ULL * 16ULL * 4ULL);
    const BufRef x_mma_big = arena.alloc_scratch(x_mma_bytes);
    const BufRef x_unscale = arena.alloc_scratch(x_unscale_bytes);
    const BufRef fitq_x_rot = has_fitq ? arena.alloc_scratch(fitq_xrot_bytes) : x_mma_big;
    const BufRef fitq_partial = has_fitq ? arena.alloc_scratch(fitq_part_bytes) : x_unscale;

    OxilCommandStream& stream = rt.ensure_stream(prefer_metal4);
    struct StreamGuard {
      OxilCommandStream* s;
      bool armed = true;
      ~StreamGuard() { if (armed && s) s->abort(); }
    } stream_guard{&stream};
    qwen4_begin_after_commit(stream);
    if (n_ctx > 0u) rt.pinned_ctx_buf = (stream.using_metal4() && ctx_stable) ? ctx_hidden_buf : 0ULL;
    rt.attach_transient_residency(stream, n_ctx > 0u ? ctx_hidden_buf : 0ULL, ring_k_bufs, ring_v_bufs);

    // 1. Optional Context KV Scatter + Embed block (parallelized across all 5 layers -> 3 barriers total!).
    const BufRef ctx_kv_all = arena.alloc_scratch(static_cast<std::uint64_t>(n_layers) * ctx_kv_stride);
    if (n_ctx > 0u) {
      const BufRef ctx_in{ctx_hidden_buf, ctx_hidden_off, 0};
      const BufRef ctx_proj = hidden_b;
      const BufRef ctx_h = x_norm;
      encode_linear_reused(
          stream, arena, plan.fc, ctx_in, ctx_proj, n_ctx, x_mma_big, x_unscale,
          fitq_x_rot, fitq_partial, ctx_is_f16);
      stream.barrier();
      const bool bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
      bool prescale_ctx = !bf16_hw && (n_ctx >= 3u);
      if (!bf16_hw) {
        for (const auto& ly : plan.layers) prescale_ctx = prescale_ctx || (ly.kv_proj.kind == 0u);
      }
      encode_rmsnorm(
          stream, ctx_proj, BufRef{plan.hidden_norm_buf, plan.hidden_norm_off, 0},
          ctx_h, n_ctx, H, plan.rms_norm_eps, nf16, x_mma_big, x_unscale, prescale_ctx);
      stream.barrier();
      bool any_kv_t16 = false;
      if (!prescale_ctx && qgemm_wants_a9_table16(n_ctx) && (H % 64u) == 0u) {
        for (const auto& ly : plan.layers) {
          if (ly.kv_proj.kind == 1u && ly.kv_proj.bits > 0u &&
              qgemm_a9_reg_eligible(n_ctx, ly.kv_proj.in_features, ly.kv_proj.bits,
                                    ly.kv_proj.group_size, ly.kv_proj.w_off)) {
            any_kv_t16 = true;
            break;
          }
        }
      }
      const bool t16_ctx = any_kv_t16;
      if (t16_ctx) {
        encode_table16_x(stream, ctx_h, x_mma_big, x_unscale, n_ctx, H, false);
        stream.barrier();
      }
      // Dispatch ALL 5 layer kv_proj concurrently (1 barrier instead of 5!).
      for (std::uint32_t li = 0; li < n_layers; ++li) {
        const auto& kvp = plan.layers[li].kv_proj;
        const BufRef layer_kv{ctx_kv_all.mtl_buf, ctx_kv_all.offset + li * ctx_kv_stride, ctx_kv_stride};
        const bool pass_pre = prescale_ctx || (t16_ctx && kvp.kind == 1u && kvp.bits > 0u &&
            qgemm_a9_reg_eligible(n_ctx, kvp.in_features, kvp.bits, kvp.group_size, kvp.w_off));
        encode_linear(
            stream, arena, kvp, ctx_h, layer_kv, n_ctx, 0u, 0u, 0u,
            pass_pre ? &x_mma_big : nullptr, pass_pre ? &x_unscale : nullptr,
            false, &fitq_x_rot, &fitq_partial);
        if (kvp.kind >= 2u && li + 1u < n_layers) stream.barrier();
      }
      stream.barrier();
      // Dispatch ALL 5 layer ctx_kv_scatter concurrently WITH embed_block!
      stream.set_pipeline(get_df_pso("oxil_dflash_ctx_kv_scatter"));
      for (std::uint32_t li = 0; li < n_layers; ++li) {
        const auto& layer = plan.layers[li];
        const BufRef layer_kv{ctx_kv_all.mtl_buf, ctx_kv_all.offset + li * ctx_kv_stride, ctx_kv_stride};
        CtxKvScatterParams cp{
            NKV, n_ctx, max_ctx, write_head, start_pos, neg_log2_step, plan.rms_norm_eps,
            ring_is_f16 ? 1u : 0u, nf16 ? 1u : 0u, 0u};
        stream.set_buffer(layer_kv, 0);
        stream.set_buffer(BufRef{layer.k_norm_buf, layer.k_norm_off, 0}, 1);
        stream.set_buffer(BufRef{ring_k_bufs[li], ring_k_offs[li], 0}, 2);
        stream.set_buffer(BufRef{ring_v_bufs[li], ring_v_offs[li], 0}, 3);
        stream.set_bytes(&cp, sizeof(cp), 4);
        stream.dispatch(MTLSizeMake(1, 2u * NKV, n_ctx), MTLSizeMake(32, 1, 1));
      }
    }

    if (anchor_id == 0xFFFFFFFFu) {
      qwen4_wait_before_m4_commit(stream);
      stream.commit_and_wait();
      stream_guard.armed = false;
      rt.transient_res.clear_step();
      return DFlashStepOut{};
    }

    // 2. Embed `[anchor, MASK * (B - 1)]` directly on GPU (concurrent with ctx scatter!).
    if (plan.embed_tokens.kind >= 4u) {
      std::uint32_t tids[16]{};
      tids[0] = anchor_id;
      for (std::uint32_t i = 1u; i < B; ++i) tids[i] = plan.mask_token_id;
      encode_q4_fitq_embed(stream, plan.embed_tokens, tids, B, H, 1u, hidden_a, false);
      stream.barrier();
    } else {
      EmbedParams ep{
          anchor_id, plan.mask_token_id, B, H,
          plan.embed_tokens.bits, plan.embed_tokens.group_size,
          plan.embed_tokens.is_f16 ? 1u : 0u, 0u};
      stream.set_pipeline(get_df_pso("oxil_dflash_embed_block"));
      stream.set_buffer(BufRef{plan.embed_tokens.w_buf, plan.embed_tokens.w_off, 0}, 0);
      stream.set_buffer(BufRef{plan.embed_tokens.s_buf, plan.embed_tokens.s_off, 0}, 1);
      stream.set_buffer(BufRef{plan.embed_tokens.b_buf, plan.embed_tokens.b_off, 0}, 2);
      stream.set_buffer(hidden_a, 3); stream.set_bytes(&ep, sizeof(ep), 4);
      stream.dispatch(MTLSizeMake(1, B, 1), MTLSizeMake(256, 1, 1));
      stream.barrier();
    }

    // 3. 5 Causal Sliding-Window Decoder Layers (zero CPU intervention, 1 CB!).
    BufRef cur_hidden = hidden_a;
    BufRef next_hidden = hidden_b;

    for (std::uint32_t li = 0; li < n_layers; ++li) {
      const auto& layer = plan.layers[li];

      // 3a. Input RMSNorm (fused prescale!) + optional attention grouped conv + QKV proj.
      const bool pre_in1 = df_lin_needs_prescale(
          stream, layer.attn_conv.present ? layer.attn_conv.kernel_proj : layer.qkv_proj, B);
      encode_rmsnorm(
          stream, cur_hidden, BufRef{layer.input_ln_buf, layer.input_ln_off, 0},
          x_norm, B, H, plan.rms_norm_eps, nf16, x_mma_big, x_unscale, pre_in1);
      stream.barrier();

      BufRef qkv_in = x_norm;
      bool qkv_pre = pre_in1;
      if (layer.attn_conv.present) {
        encode_linear_reused(stream, arena, layer.attn_conv.kernel_proj, x_norm, conv_proj, B, x_mma_big, x_unscale, fitq_x_rot, fitq_partial, false, pre_in1);
        stream.barrier();
        qkv_pre = df_lin_needs_prescale(stream, layer.qkv_proj, B);
        encode_grouped_conv(stream, layer.attn_conv, x_norm, conv_proj, nullptr, x_conv, B, H, 0u, x_mma_big, x_unscale, qkv_pre);
        stream.barrier();
        qkv_in = x_conv;
      }

      encode_linear_reused(stream, arena, layer.qkv_proj, qkv_in, qkv, B, x_mma_big, x_unscale, fitq_x_rot, fitq_partial, false, qkv_pre);
      stream.barrier();

      // 3b. Fused Q/K norm + NeoX RoPE + transpose.
      {
        QkvPrepParams qp{NQ, NKV, B, pos_offset, neg_log2_step, plan.rms_norm_eps, nf16 ? 1u : 0u, 0u};
        stream.set_pipeline(get_df_pso("oxil_dflash_qkv_prep"));
        stream.set_buffer(qkv, 0); stream.set_buffer(BufRef{layer.q_norm_buf, layer.q_norm_off, 0}, 1);
        stream.set_buffer(BufRef{layer.k_norm_buf, layer.k_norm_off, 0}, 2);
        stream.set_buffer(q_rot, 3); stream.set_buffer(blk_k, 4); stream.set_buffer(blk_v, 5);
        stream.set_bytes(&qp, sizeof(qp), 6);
        stream.dispatch(MTLSizeMake(1, NQ + 2u * NKV, B), MTLSizeMake(32, 1, 1));
        stream.barrier();
      }

      // 3c. MMA Circular-Ring GQA=8 Attention (handles ctx_len == 0 cleanly too!).
      {
        const BufRef rk = (new_ctx_len > 0u)
            ? BufRef{ring_k_bufs[li], ring_k_offs[li], 0} : blk_k;
        const BufRef rv = (new_ctx_len > 0u)
            ? BufRef{ring_v_bufs[li], ring_v_offs[li], 0} : blk_v;
        RingAttnParams ap{
            static_cast<std::int32_t>(new_ctx_len), static_cast<std::int32_t>(max_ctx),
            static_cast<std::int32_t>(B), plan.is_causal ? 1 : 0, splits,
            NQ, attn_scale, ring_is_f16 ? 1u : 0u};
        const bool use_q4_ring = (B >= 4u);
        stream.set_pipeline(get_df_pso(use_q4_ring ? "oxil_dflash_ring_attn_q4_p1" : "oxil_dflash_ring_attn_p1"));
        stream.set_buffer(q_rot, 0); stream.set_buffer(rk, 1); stream.set_buffer(rv, 2);
        stream.set_buffer(blk_k, 3); stream.set_buffer(blk_v, 4); stream.set_buffer(merged, 5);
        stream.set_buffer(part_o, 6); stream.set_buffer(part_m, 7); stream.set_buffer(part_l, 8);
        stream.set_bytes(&ap, sizeof(ap), 9);
        if (use_q4_ring) {
          const std::uint32_t q_tiles = (B + 3u) / 4u;
          stream.dispatch(MTLSizeMake(1, NKV, q_tiles * static_cast<std::uint32_t>(splits)), MTLSizeMake(256, 1, 1));
        } else {
          stream.dispatch(MTLSizeMake(1, NKV, B * static_cast<std::uint32_t>(splits)), MTLSizeMake(64, 1, 1));
        }
        stream.barrier();
        if (splits > 1) {
          stream.set_pipeline(get_df_pso("oxil_dflash_ring_attn_p2"));
          stream.set_buffer(part_o, 0); stream.set_buffer(part_m, 1); stream.set_buffer(part_l, 2);
          stream.set_buffer(merged, 3); stream.set_bytes(&ap, sizeof(ap), 4);
          stream.dispatch(MTLSizeMake(1, NQ, B), MTLSizeMake(32, 1, 1));
          stream.barrier();
        }
      }

      // 3d. o_proj + attention conv finish (or residual add).
      encode_linear_reused(stream, arena, layer.o_proj, merged, attn_out, B, x_mma_big, x_unscale, fitq_x_rot, fitq_partial);
      stream.barrier();
      if (layer.attn_conv.present) {
        encode_grouped_conv(
            stream, layer.attn_conv, attn_out, conv_proj, &cur_hidden, after_attn, B, H, 1u, x_mma_big, x_unscale, false);
      } else {
        encode_add(stream, cur_hidden, attn_out, after_attn, B, H);
      }
      stream.barrier();

      // 3e. Post-attention RMSNorm (fused prescale!) + optional MLP conv + SwiGLU (fused prescale!) + finish/add.
      const bool pre_mlp1 = df_lin_needs_prescale(
          stream, layer.mlp_conv.present ? layer.mlp_conv.kernel_proj : layer.gate_up_proj, B);
      encode_rmsnorm(
          stream, after_attn, BufRef{layer.post_attn_ln_buf, layer.post_attn_ln_off, 0},
          x_norm, B, H, plan.rms_norm_eps, nf16, x_mma_big, x_unscale, pre_mlp1);
      stream.barrier();

      BufRef mlp_in = x_norm;
      bool gu_pre = pre_mlp1;
      if (layer.mlp_conv.present) {
        encode_linear_reused(stream, arena, layer.mlp_conv.kernel_proj, x_norm, conv_proj, B, x_mma_big, x_unscale, fitq_x_rot, fitq_partial, false, pre_mlp1);
        stream.barrier();
        gu_pre = df_lin_needs_prescale(stream, layer.gate_up_proj, B);
        encode_grouped_conv(stream, layer.mlp_conv, x_norm, conv_proj, nullptr, x_conv, B, H, 0u, x_mma_big, x_unscale, gu_pre);
        stream.barrier();
        mlp_in = x_conv;
      }

      encode_linear_reused(stream, arena, layer.gate_up_proj, mlp_in, gu, B, x_mma_big, x_unscale, fitq_x_rot, fitq_partial, false, gu_pre);
      stream.barrier();
      const bool dn_pre = df_lin_needs_prescale(stream, layer.down_proj, B);
      const std::uint32_t sw_grid_y = dn_pre ? ((B + 7u) & ~7u) : B;
      SwiGluParams swp{I, B, dn_pre ? 1u : 0u, 0u};
      stream.set_pipeline(get_df_pso("oxil_swiglu_split_bf16"));
      stream.set_buffer(gu, 0); stream.set_buffer(act, 1);
      stream.set_buffer(x_mma_big, 2); stream.set_buffer(x_unscale, 3);
      stream.set_bytes(&swp, sizeof(swp), 4);
      stream.dispatch(MTLSizeMake(1, sw_grid_y, 1), MTLSizeMake(256, 1, 1));
      stream.barrier();

      encode_linear_reused(stream, arena, layer.down_proj, act, attn_out, B, x_mma_big, x_unscale, fitq_x_rot, fitq_partial, false, dn_pre);
      stream.barrier();
      if (layer.mlp_conv.present) {
        encode_grouped_conv(
            stream, layer.mlp_conv, attn_out, conv_proj, &after_attn, next_hidden, B, H, 1u, x_mma_big, x_unscale, false);
      } else {
        encode_add(stream, after_attn, attn_out, next_hidden, B, H);
      }
      stream.barrier();
      std::swap(cur_hidden, next_hidden);
    }

    // 4. Final RMSNorm (fused prescale for `proposal_hs = normed[1..B]`!) + lm_head + selector!
    const bool bf16_hw_prop = OxilContext::instance().caps().has_metal32_bfloat;
    const bool prescale_prop = !bf16_hw_prop && (plan.lm_head.kind <= 1u || plan.sel_hidden_proj.kind <= 1u);
    encode_rmsnorm(
        stream, cur_hidden, BufRef{plan.norm_buf, plan.norm_off, 0},
        x_norm, B, H, plan.rms_norm_eps, nf16, x_mma_big, x_unscale, prescale_prop, 1u);
    stream.barrier();

    const BufRef proposal_hs{
        x_norm.mtl_buf, x_norm.offset + static_cast<std::uint64_t>(H) * 2ULL,
        static_cast<std::uint64_t>(S) * H * 2ULL};

    const bool sel_t16 = !prescale_prop && qgemm_wants_a9_table16(S) && (H % 64u) == 0u &&
        plan.sel_hidden_proj.kind == 1u && plan.sel_hidden_proj.bits > 0u &&
        qgemm_a9_reg_eligible(S, plan.sel_hidden_proj.in_features, plan.sel_hidden_proj.bits,
                              plan.sel_hidden_proj.group_size, plan.sel_hidden_proj.w_off);
    const bool lm_t16 = !prescale_prop && qgemm_wants_a9_table16(S) && (H % 64u) == 0u &&
        plan.lm_head.kind == 1u && plan.lm_head.bits > 0u &&
        qgemm_a9_reg_eligible(S, plan.lm_head.in_features, plan.lm_head.bits,
                              plan.lm_head.group_size, plan.lm_head.w_off);
    if (sel_t16 || lm_t16) {
      encode_table16_x(stream, proposal_hs, x_mma_big, x_unscale, S, H, false);
      stream.barrier();
    }
    const bool sel_pre = prescale_prop || sel_t16;
    const bool lm_pre = prescale_prop || lm_t16;
    encode_linear(
        stream, arena, plan.sel_hidden_proj, proposal_hs, h_proj, S,
        0u, 0u, 0u, sel_pre ? &x_mma_big : nullptr, sel_pre ? &x_unscale : nullptr,
        false, &fitq_x_rot, &fitq_partial);
    if (plan.sel_hidden_proj.kind >= 2u) stream.barrier();
    encode_linear(
        stream, arena, plan.lm_head, proposal_hs, logits, S,
        V_sub, eff_vocab_prefix, eff_vocab_tail,
        lm_pre ? &x_mma_big : nullptr, lm_pre ? &x_unscale : nullptr,
        false, &fitq_x_rot, &fitq_partial);
    stream.barrier();

    SelectParams sp{
        S, V_sub, R, anchor_id, eff_vocab_prefix, eff_vocab_tail,
        plan.output_multiplier, plan.softcap, nf16 ? 1u : 0u, 0u};
    stream.set_pipeline(get_df_pso("oxil_dflash_topk16_s1"));
    stream.set_buffer(logits, 0); stream.set_buffer(tile_vals, 1); stream.set_buffer(tile_ids, 2);
    stream.set_bytes(&sp, sizeof(sp), 3);
    stream.dispatch(MTLSizeMake(1, S, 64), MTLSizeMake(256, 1, 1));
    stream.barrier();

    stream.set_pipeline(get_df_pso("oxil_dflash_topk16_s2"));
    stream.set_buffer(tile_vals, 0); stream.set_buffer(tile_ids, 1);
    stream.set_buffer(out_ids, 2); stream.set_buffer(out_unary, 3);
    stream.set_bytes(&sp, sizeof(sp), 4);
    stream.dispatch(MTLSizeMake(1, S, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();

    const std::uint32_t pair_tgs = (S * 256u + 7u) / 8u;
    stream.set_pipeline(get_df_pso("oxil_dflash_pair_scores"));
    stream.set_buffer(out_ids, 0); stream.set_buffer(h_proj, 1);
    stream.set_buffer(BufRef{plan.sel_pred_cb_buf, plan.sel_pred_cb_off, 0}, 2);
    stream.set_buffer(BufRef{plan.sel_succ_cb_buf, plan.sel_succ_cb_off, 0}, 3);
    stream.set_buffer(out_pair, 4); stream.set_bytes(&sp, sizeof(sp), 5);
    stream.dispatch(MTLSizeMake(1, pair_tgs, 1), MTLSizeMake(256, 1, 1));

    qwen4_wait_before_m4_commit(stream);
    stream.commit_and_wait();
    stream_guard.armed = false;
    rt.transient_res.clear_step();

    DFlashStepOut result;
    const auto* ids_p = static_cast<const std::uint32_t*>(arena.shared_ptr(off_ids));
    const auto* unary_p = static_cast<const float*>(arena.shared_ptr(off_unary));
    const auto* pair_p = static_cast<const float*>(arena.shared_ptr(off_pair));
    result.cand_ids.reserve(S * 16u);
    result.unary_logits.reserve(S * 16u);
    result.pair_scores.reserve(S * 256u);
    for (std::uint32_t i = 0; i < S * 16u; ++i) {
      result.cand_ids.push_back(ids_p[i]);
      result.unary_logits.push_back(unary_p[i]);
    }
    for (std::uint32_t i = 0; i < S * 256u; ++i) {
      result.pair_scores.push_back(pair_p[i]);
    }
    return result;
    } @catch (NSException* ex) {
      throw std::runtime_error(
          std::string("oxil_metal_dflash_step NSException: ") +
          (ex.reason.UTF8String ? ex.reason.UTF8String : "unknown"));
    }
  }
}

void oxil_metal_dflash_clear_residency_and_run(void (*fn)(), bool reset_pinned_epoch) {
  @autoreleasepool {
    auto& rt = df_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.pinned_ctx_buf = 0ULL;
    rt.transient_res.clear();
    if (reset_pinned_epoch) {
      rt.pinned_epoch = 0;
      rt.dflash_weight_bufs.clear();
    }
    if (fn) fn();
  }
}

void oxil_metal_dflash_warmup_long_ctx() {
  @autoreleasepool {
    (void)get_df_pso("oxil_dflash_ring_attn_p1");
    (void)get_df_pso("oxil_dflash_ring_attn_p2");
    OxilContext::instance().flush_binary_archive();
  }
}

}  // namespace oxil::metal
