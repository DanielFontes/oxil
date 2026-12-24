#import "oxil_dflash.hpp"
#import "oxil_qwen4.hpp"
#import "oxil_qwen4_batch_spec.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#import "oxil_qgemm.hpp"
#import "oxil_qgemm_a9_reg.hpp"
#import "shaders/dflash_1cb.hpp"
#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_sampling.rs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace oxil::metal {

namespace {

constexpr std::uint32_t kDfBatchMaxRows = 64u;

inline std::uint64_t align256(std::uint64_t n) noexcept {
  return (n + 255ULL) & ~255ULL;
}

inline BufRef slice_ref(const BufRef& base, std::uint64_t byte_off, std::uint64_t byte_len = 0ULL) noexcept {
  return BufRef{base.mtl_buf, base.offset + byte_off, byte_len};
}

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
struct DfBatchGatherParams {
  std::uint32_t H, S_tot;
  std::uint32_t src_row[64];
};

const char* kDfBatchGatherSrc = R"(
#include <metal_stdlib>
using namespace metal;
struct DfBatchGatherParams { uint H; uint S_tot; uint src_row[64]; };
kernel void oxil_df_batch_gather_rows(
    const device ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant DfBatchGatherParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint s = tgp.y;
  const uint c = tgp.x * 256u + tid;
  if (s >= p.S_tot || c >= p.H) return;
  dst[size_t(s) * size_t(p.H) + size_t(c)] = src[size_t(p.src_row[s]) * size_t(p.H) + size_t(c)];
}
)";

id<MTLComputePipelineState> get_df_batch_pso(const char* fn_name) {
  std::uint64_t h = 14695981039346656037ULL;
  for (const char* p = fn_name; *p; ++p) { h ^= static_cast<std::uint8_t>(*p); h *= 1099511628211ULL; }
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl;
  auto it = tl.find(h);
  if (it != tl.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::string key = std::string("df3_") + fn_name + (bf16 ? "_a10" : "_a8");
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_dflash_1cb_source(bf16);
    pso = ctx.get_pipeline(key, src.c_str(), fn_name, bf16 ? 32u : 31u);
  }
  tl.emplace(h, pso);
  return pso;
}

void encode_df_lin(
    OxilCommandStream& stream, OxilArena& arena, const DFlashLinearDesc& lin,
    const BufRef& x, const BufRef& y, std::uint32_t m,
    const BufRef& x_mma, const BufRef& x_unscale,
    const BufRef& fitq_x_rot, const BufRef& fitq_partial,
    std::uint32_t out_n = 0u, std::uint32_t prefix_rows = 0u, std::uint32_t tail_start = 0u,
    bool x_is_f16 = false, bool already_prescaled = false) {
  if (lin.kind == 2u || lin.kind == 3u) {
    encode_q4_fitq_linear(stream, lin, x, y, m, fitq_x_rot, fitq_partial, x_is_f16, false, out_n, prefix_rows, tail_start);
    return;
  }
  const std::uint32_t n = (out_n > 0u) ? out_n : lin.out_features;
  const std::uint32_t k = lin.in_features;
  const std::uint32_t df = (x_is_f16 ? 1u : 0u) | (lin.is_f16 ? 2u : 0u);
  const bool need_pre = qgemm_needs_prescale(
      stream.using_metal4(), m, n, k, lin.bits, lin.group_size, 0u, df, lin.w_off);
  const bool use_t16 = !need_pre && lin.bits > 0u &&
      qgemm_wants_a9_table16(m) &&
      qgemm_a9_reg_eligible(m, k, lin.bits, lin.group_size, lin.w_off);
  if (need_pre && !already_prescaled) {
    encode_prescale_x(stream, x, x_mma, x_unscale, m, k, x_is_f16);
    stream.barrier();
  } else if (use_t16 && !already_prescaled) {
    encode_table16_x(stream, x, x_mma, x_unscale, m, k, x_is_f16);
    stream.barrier();
  }
  const BufRef* px = (need_pre || use_t16) ? &x_mma : nullptr;
  const BufRef* pu = (need_pre || use_t16) ? &x_unscale : nullptr;
  const BufRef w{lin.w_buf, lin.w_off, 0};
  if (lin.bits == 0u) {
    encode_dense_bf16_auto(stream, arena, x, w, y, m, n, k, px, pu, df);
  } else {
    encode_qgemm_auto(stream, arena, x, w, BufRef{lin.s_buf, lin.s_off, 0}, BufRef{lin.b_buf, lin.b_off, 0},
                      y, m, n, k, lin.bits, lin.group_size, prefix_rows, tail_start, px, pu, df);
  }
}

void encode_df_rmsnorm(
    OxilCommandStream& stream, const BufRef& x, const BufRef& w, const BufRef& y,
    std::uint32_t rows, std::uint32_t h, float eps, bool norms_is_f16,
    const BufRef& x_mma, const BufRef& x_unscale, bool emit_prescale = false) {
  const std::uint32_t grid_y = emit_prescale ? ((rows + 7u) & ~7u) : rows;
  RmsParams p{h, eps, 0u, norms_is_f16 ? 1u : 0u, rows, 0u, emit_prescale ? 1u : 0u, 0u};
  stream.set_pipeline(get_df_batch_pso("oxil_rmsnorm_bf16"));
  stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(y, 2);
  stream.set_buffer(x_mma, 3); stream.set_buffer(x_unscale, 4); stream.set_bytes(&p, sizeof(p), 5);
  stream.dispatch(MTLSizeMake(1, grid_y, 1), MTLSizeMake(256, 1, 1));
}

void collect_raw_b(std::vector<std::uint64_t>& dst, std::unordered_set<std::uint64_t>& seen, std::uint64_t raw) {
  if (raw != 0ULL && seen.insert(raw).second) dst.push_back(raw);
}
void collect_lin_b(std::vector<std::uint64_t>& dst, std::unordered_set<std::uint64_t>& seen, const DFlashLinearDesc& lin) {
  collect_raw_b(dst, seen, lin.w_buf);
  if (lin.kind == 1u && lin.bits > 0u) { collect_raw_b(dst, seen, lin.s_buf); collect_raw_b(dst, seen, lin.b_buf); }
  else if (lin.kind >= 2u) {
    collect_raw_b(dst, seen, lin.rscale_buf); collect_raw_b(dst, seen, lin.isign_buf);
    collect_raw_b(dst, seen, lin.osign_buf); collect_raw_b(dst, seen, lin.expert_codes_buf);
    collect_raw_b(dst, seen, lin.word_offsets_buf);
  }
}
void collect_conv_b(std::vector<std::uint64_t>& dst, std::unordered_set<std::uint64_t>& seen, const DFlashConvDesc& conv) {
  if (!conv.present) return;
  collect_raw_b(dst, seen, conv.base_s0_buf); collect_raw_b(dst, seen, conv.base_s1_buf);
  collect_lin_b(dst, seen, conv.kernel_proj);
}

struct DFlashBatchRuntime {
  std::mutex mu;
  std::unique_ptr<OxilArena> arena;
  std::unique_ptr<OxilCommandStream> stream_m3;
  std::unique_ptr<OxilCommandStream> stream_m4;
  std::uint64_t pinned_embed = 0, pinned_lm = 0, pinned_norm = 0, pinned_epoch = 0;
  std::vector<std::uint64_t> weight_bufs;
  OxilBatchResidency batch_res;

  OxilArena& ensure_arena(std::uint64_t priv_need, std::uint64_t sh_need) {
    if (!arena || arena->private_capacity() < priv_need || arena->shared_capacity() < sh_need) {
      const std::uint64_t cur_p = arena ? arena->private_capacity() : 0ULL;
      const std::uint64_t cur_s = arena ? arena->shared_capacity() : 0ULL;
      const std::uint64_t alloc_p = ((std::max(priv_need, cur_p * 2ULL) + (4ULL << 20) - 1ULL) & ~((4ULL << 20) - 1ULL));
      const std::uint64_t alloc_s = std::max(sh_need, cur_s * 2ULL);
      if (arena) batch_res.clear();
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
    if (pinned_epoch == cur_epoch && !weight_bufs.empty() &&
        pinned_embed == plan.embed_tokens.w_buf && pinned_lm == plan.lm_head.w_buf && pinned_norm == plan.norm_buf) {
      return;
    }
    weight_bufs.clear();
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(plan.layers.size() * 24u + 32u);
    collect_lin_b(weight_bufs, seen, plan.embed_tokens);
    collect_lin_b(weight_bufs, seen, plan.lm_head);
    collect_lin_b(weight_bufs, seen, plan.fc);
    collect_raw_b(weight_bufs, seen, plan.hidden_norm_buf);
    collect_raw_b(weight_bufs, seen, plan.norm_buf);
    collect_lin_b(weight_bufs, seen, plan.sel_hidden_proj);
    collect_raw_b(weight_bufs, seen, plan.sel_pred_cb_buf);
    collect_raw_b(weight_bufs, seen, plan.sel_succ_cb_buf);
    for (const auto& ly : plan.layers) {
      collect_raw_b(weight_bufs, seen, ly.input_ln_buf); collect_raw_b(weight_bufs, seen, ly.post_attn_ln_buf);
      collect_raw_b(weight_bufs, seen, ly.q_norm_buf); collect_raw_b(weight_bufs, seen, ly.k_norm_buf);
      collect_conv_b(weight_bufs, seen, ly.attn_conv); collect_conv_b(weight_bufs, seen, ly.mlp_conv);
      collect_lin_b(weight_bufs, seen, ly.qkv_proj); collect_lin_b(weight_bufs, seen, ly.kv_proj);
      collect_lin_b(weight_bufs, seen, ly.o_proj); collect_lin_b(weight_bufs, seen, ly.gate_up_proj);
      collect_lin_b(weight_bufs, seen, ly.down_proj);
    }
    pinned_embed = plan.embed_tokens.w_buf; pinned_lm = plan.lm_head.w_buf;
    pinned_norm = plan.norm_buf; pinned_epoch = cur_epoch;
  }
};

DFlashBatchRuntime& df_batch_rt() {
  static auto* rt = new DFlashBatchRuntime();
  return *rt;
}

}  // namespace

void oxil_dflash_batch_clear_residency() noexcept {
  @autoreleasepool {
    auto& rt = df_batch_rt();
    std::lock_guard<std::mutex> lk(rt.mu);
    rt.batch_res.clear();
  }
}

DFlashBatchStepOut oxil_metal_dflash_batch_step(
    const DFlashPlanDesc& plan,
    rust::Slice<const DFlashBatchLaneDesc> lanes,
    std::uint64_t ctx_hidden_buf,
    std::uint64_t ctx_hidden_off,
    bool ctx_is_f16,
    rust::Slice<const std::uint64_t> ring_k_bufs_flat,
    rust::Slice<const std::uint64_t> ring_k_offs_flat,
    rust::Slice<const std::uint64_t> ring_v_bufs_flat,
    rust::Slice<const std::uint64_t> ring_v_offs_flat,
    bool ring_is_f16,
    std::uint32_t vocab_prefix,
    std::uint32_t vocab_tail_start,
    std::uint32_t vocab_sub_n,
    bool prefer_metal4) {
  const std::uint32_t n_layers = static_cast<std::uint32_t>(plan.layers.size());
  const std::uint32_t B = static_cast<std::uint32_t>(lanes.size());
  if (n_layers == 0u || B == 0u || B > kMaxBatchStreams ||
      plan.head_dim != 128u || plan.num_heads != plan.num_kv_heads * 8u || plan.selector_top_k != 16u ||
      ring_k_bufs_flat.size() != static_cast<std::size_t>(B) * n_layers ||
      ring_k_offs_flat.size() != static_cast<std::size_t>(B) * n_layers ||
      ring_v_bufs_flat.size() != static_cast<std::size_t>(B) * n_layers ||
      ring_v_offs_flat.size() != static_cast<std::size_t>(B) * n_layers) {
    throw std::invalid_argument("oxil_metal_dflash_batch_step invalid geometry or ring slices");
  }

  std::uint64_t stream_ids[kMaxBatchStreams] = {};
  std::uint32_t df_row_off[kMaxBatchStreams] = {};
  std::uint32_t slot_off[kMaxBatchStreams] = {};
  std::uint32_t slot_cnt[kMaxBatchStreams] = {};
  std::uint32_t M_ctx = 0u, M_df = 0u, S_tot = 0u;
  for (std::uint32_t b = 0u; b < B; ++b) {
    const auto& ln = lanes[b];
    if (ln.n_ctx > 16u || (ln.block_size != 0u && (ln.block_size < 2u || ln.block_size > 8u))) {
      throw std::invalid_argument("oxil_metal_dflash_batch_step invalid per-lane n_ctx or block_size");
    }
    if (ln.n_ctx > 0u && (ctx_hidden_buf == 0ULL || ln.max_ctx == 0u)) {
      throw std::invalid_argument("oxil_metal_dflash_batch_step missing ctx_hidden_buf or max_ctx");
    }
    stream_ids[b] = ln.stream_id;
    M_ctx = std::max(M_ctx, ln.ctx_row_off + ln.n_ctx);
    df_row_off[b] = M_df;
    slot_off[b] = S_tot;
    if (ln.block_size >= 2u) {
      M_df += ln.block_size;
      slot_cnt[b] = ln.block_size - 1u;
      S_tot += slot_cnt[b];
    }
  }
  if (M_ctx > kDfBatchMaxRows || M_df > kDfBatchMaxRows || S_tot > kDfBatchMaxRows) {
    throw std::invalid_argument("oxil_metal_dflash_batch_step packed M_ctx/M_df exceeds 64");
  }

  @autoreleasepool {
    @try {
    auto& rt = df_batch_rt();
    std::lock_guard<std::mutex> lk(rt.mu);

    const std::uint32_t H = plan.hidden_size, I = plan.intermediate_size;
    const std::uint32_t NQ = plan.num_heads, NKV = plan.num_kv_heads, R = plan.selector_rank;
    const bool nf16 = plan.norms_is_f16;
    const bool narrow_ok = !(plan.lm_head.kind == 0u && plan.lm_head.bits == 0u);
    const std::uint32_t V_sub = (narrow_ok && vocab_sub_n > 0u) ? vocab_sub_n : plan.vocab_size;
    const std::uint32_t eff_prefix = narrow_ok ? vocab_prefix : 0u;
    const std::uint32_t eff_tail = narrow_ok ? vocab_tail_start : 0u;
    const float neg_log2_step = static_cast<float>(-std::log2(static_cast<double>(plan.rope_theta)) / 64.0);
    const float attn_scale = 1.0f / std::sqrt(128.0f);

    std::uint32_t lane_splits[kMaxBatchStreams] = {};
    std::uint64_t po_off[kMaxBatchStreams] = {}, pml_off[kMaxBatchStreams] = {};
    std::uint64_t po_tot = 256ULL, pml_tot = 256ULL;
    for (std::uint32_t b = 0u; b < B; ++b) {
      if (lanes[b].block_size < 2u) continue;
      const std::uint32_t sp = (lanes[b].new_ctx_len >= 1024u) ? 8u : ((lanes[b].new_ctx_len >= 256u) ? 4u : 1u);
      lane_splits[b] = sp;
      po_off[b] = po_tot; pml_off[b] = pml_tot;
      po_tot += align256(static_cast<std::uint64_t>(NQ) * lanes[b].block_size * sp * 128ULL * 4ULL);
      pml_tot += align256(static_cast<std::uint64_t>(NQ) * lanes[b].block_size * sp * 4ULL);
    }

    const std::uint32_t max_m = std::max<std::uint32_t>(1u, std::max(M_df, M_ctx));
    const std::uint32_t m_pad = (max_m + 7u) & ~7u;
    std::uint64_t max_k_df = std::max<std::uint64_t>(plan.fc.in_features, std::max<std::uint64_t>(NQ * 128u, std::max(H, I)));
    bool has_fitq = (plan.lm_head.kind >= 2u || plan.fc.kind >= 2u || plan.sel_hidden_proj.kind >= 2u);
    std::uint64_t fitq_part_elems = 0ULL;
    auto chk_fitq = [&](const DFlashLinearDesc& l, std::uint32_t ne) {
      max_k_df = std::max<std::uint64_t>(max_k_df, l.in_features);
      if (l.kind == 2u) {
        has_fitq = true;
        const std::uint32_t sp = fitq_trellis_split_k(ne, l.in_features);
        if (sp > 1u || l.rot_out > 1u) fitq_part_elems = std::max(fitq_part_elems, static_cast<std::uint64_t>(sp) * ne);
      } else if (l.kind == 3u) {
        has_fitq = true;
        if (l.rot_out > 1u) fitq_part_elems = std::max(fitq_part_elems, static_cast<std::uint64_t>(ne));
      }
    };
    chk_fitq(plan.lm_head, V_sub); chk_fitq(plan.fc, plan.fc.out_features);
    chk_fitq(plan.sel_hidden_proj, plan.sel_hidden_proj.out_features);
    for (const auto& ly : plan.layers) {
      if (ly.attn_conv.present) chk_fitq(ly.attn_conv.kernel_proj, ly.attn_conv.kernel_proj.out_features);
      if (ly.mlp_conv.present) chk_fitq(ly.mlp_conv.kernel_proj, ly.mlp_conv.kernel_proj.out_features);
      chk_fitq(ly.qkv_proj, ly.qkv_proj.out_features); chk_fitq(ly.kv_proj, ly.kv_proj.out_features);
      chk_fitq(ly.o_proj, ly.o_proj.out_features); chk_fitq(ly.gate_up_proj, ly.gate_up_proj.out_features);
      chk_fitq(ly.down_proj, ly.down_proj.out_features);
    }

    const std::uint64_t logits_bytes = static_cast<std::uint64_t>(std::max(S_tot, 1u)) * V_sub * 2ULL;
    const std::uint64_t fitq_xrot_b = has_fitq ? (static_cast<std::uint64_t>(max_m) * max_k_df * 2ULL) : 0ULL;
    const std::uint64_t fitq_part_b = has_fitq ? std::max<std::uint64_t>(256ULL, static_cast<std::uint64_t>(max_m) * fitq_part_elems * 4ULL) : 0ULL;
    const std::uint64_t x_mma_b = std::max(
        static_cast<std::uint64_t>(m_pad) * max_k_df * 2ULL,
        oxil_table16_bytes(std::min(max_m, 32u), static_cast<std::uint32_t>(max_k_df)));
    const std::uint64_t x_un_b = std::max(
        static_cast<std::uint64_t>(m_pad) * 4ULL + 128ULL,
        oxil_sums32_bytes(std::min(max_m, 32u), static_cast<std::uint32_t>(max_k_df)));
    const std::uint64_t ctx_kv_stride = align256(static_cast<std::uint64_t>(std::max(M_ctx, 1u)) * 2u * NKV * 128ULL * 2ULL);
    const std::uint64_t priv_need = logits_bytes + po_tot + 2ULL * pml_tot + fitq_xrot_b + fitq_part_b +
        x_mma_b + x_un_b +
        static_cast<std::uint64_t>(n_layers) * ctx_kv_stride +
        static_cast<std::uint64_t>(std::max(S_tot, 1u)) * (H * 2ULL + R * 2ULL + 2ULL * 64ULL * 16ULL * 4ULL) +
        static_cast<std::uint64_t>(max_m) * (8ULL * H + 3ULL * I + 4ULL * (NQ + 2u * NKV) * 128ULL) * 2ULL +
        8ULL * 1024ULL * 1024ULL;
    const std::uint64_t ids_b = static_cast<std::uint64_t>(std::max(S_tot, 1u)) * 16ULL * 4ULL;
    const std::uint64_t unary_b = ids_b;
    const std::uint64_t pair_b = static_cast<std::uint64_t>(std::max(S_tot, 1u)) * 256ULL * 4ULL;
    const std::uint64_t off_ids = 0ULL;
    const std::uint64_t off_unary = align256(off_ids + ids_b);
    const std::uint64_t off_pair = align256(off_unary + unary_b);
    const std::uint64_t sh_need = std::max<std::uint64_t>(32ULL * 1024ULL, align256(off_pair + pair_b) + 1024ULL);

    OxilArena& arena = rt.ensure_arena(priv_need, sh_need);
    rt.ensure_plan_pinned(plan);

    const BufRef out_ids = arena.shared_ref(off_ids, ids_b);
    const BufRef out_unary = arena.shared_ref(off_unary, unary_b);
    const BufRef out_pair = arena.shared_ref(off_pair, pair_b);

    const BufRef hidden_a = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * H * 2ULL);
    const BufRef hidden_b = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * H * 2ULL);
    const BufRef x_norm = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * H * 2ULL);
    const BufRef x_conv = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * H * 2ULL);
    const BufRef conv_proj = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * H * 2ULL);
    const BufRef qkv = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * (NQ + 2u * NKV) * 128ULL * 2ULL);
    const BufRef q_rot = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * NQ * 128ULL * 2ULL);
    const BufRef blk_k = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * NKV * 128ULL * 2ULL);
    const BufRef blk_v = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * NKV * 128ULL * 2ULL);
    const BufRef merged = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * NQ * 128ULL * 2ULL);
    const BufRef attn_out = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * H * 2ULL);
    const BufRef after_attn = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * H * 2ULL);
    const BufRef gu = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * 2ULL * I * 2ULL);
    const BufRef act = arena.alloc_scratch(static_cast<std::uint64_t>(max_m) * I * 2ULL);
    const BufRef part_o = arena.alloc_scratch(po_tot);
    const BufRef part_m = arena.alloc_scratch(pml_tot);
    const BufRef part_l = arena.alloc_scratch(pml_tot);
    const BufRef proposal_hs = arena.alloc_scratch(static_cast<std::uint64_t>(std::max(S_tot, 1u)) * H * 2ULL);
    const BufRef logits = arena.alloc_scratch(logits_bytes);
    const BufRef h_proj = arena.alloc_scratch(static_cast<std::uint64_t>(std::max(S_tot, 1u)) * R * 2ULL);
    const BufRef tile_vals = arena.alloc_scratch(static_cast<std::uint64_t>(std::max(S_tot, 1u)) * 64ULL * 16ULL * 4ULL);
    const BufRef tile_ids = arena.alloc_scratch(static_cast<std::uint64_t>(std::max(S_tot, 1u)) * 64ULL * 16ULL * 4ULL);
    const BufRef x_mma_big = arena.alloc_scratch(x_mma_b);
    const BufRef x_unscale = arena.alloc_scratch(x_un_b);
    const BufRef fitq_x_rot = has_fitq ? arena.alloc_scratch(fitq_xrot_b) : x_mma_big;
    const BufRef fitq_partial = has_fitq ? arena.alloc_scratch(fitq_part_b) : x_unscale;
    const BufRef ctx_kv_all = arena.alloc_scratch(static_cast<std::uint64_t>(n_layers) * ctx_kv_stride);

    OxilCommandStream& stream = rt.ensure_stream(prefer_metal4);
    struct StreamGuard { OxilCommandStream* s; bool armed = true; ~StreamGuard() { if (armed && s) s->abort(); } }
        stream_guard{&stream};
    qwen4_begin_after_commit(stream);

    if (stream.using_metal4()) {
      std::vector<id<MTLBuffer>> engine_bufs;
      engine_bufs.reserve(rt.weight_bufs.size() + 8u);
      if (arena.private_buf()) engine_bufs.push_back(arena.private_buf());
      if (arena.shared_buf()) engine_bufs.push_back(arena.shared_buf());
      stream.collect_internal_buffers(engine_bufs);
      auto push_raw = [](std::vector<id<MTLBuffer>>& dst, std::uint64_t raw) {
        if (raw != 0ULL) dst.push_back((__bridge id<MTLBuffer>)reinterpret_cast<void*>(raw));
      };
      for (std::uint64_t raw : rt.weight_bufs) push_raw(engine_bufs, raw);
      std::vector<std::vector<id<MTLBuffer>>> per_stream_bufs(B);
      for (std::uint32_t b = 0u; b < B; ++b) {
        auto& dst = per_stream_bufs[b];
        dst.reserve(static_cast<std::size_t>(n_layers) * 2u);
        for (std::uint32_t li = 0u; li < n_layers; ++li) {
          push_raw(dst, ring_k_bufs_flat[static_cast<std::size_t>(b) * n_layers + li]);
          push_raw(dst, ring_v_bufs_flat[static_cast<std::size_t>(b) * n_layers + li]);
        }
      }
      std::vector<id<MTLBuffer>> step_bufs;
      if (M_ctx > 0u) push_raw(step_bufs, ctx_hidden_buf);
      rt.batch_res.attach(stream, nullptr, engine_bufs, stream_ids, per_stream_bufs, step_bufs, "oxil.metal.dfbatch");
    }

    // 1. Batched context KV scatter across all lanes with `n_ctx > 0`.
    const bool bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
    if (M_ctx > 0u) {
      const BufRef ctx_in{ctx_hidden_buf, ctx_hidden_off, 0};
      encode_df_lin(stream, arena, plan.fc, ctx_in, hidden_b, M_ctx, x_mma_big, x_unscale, fitq_x_rot, fitq_partial, 0u, 0u, 0u, ctx_is_f16);
      stream.barrier();
      bool pre_ctx = !bf16_hw && (M_ctx >= 3u);
      if (!bf16_hw) {
        for (const auto& ly : plan.layers) pre_ctx = pre_ctx || (ly.kv_proj.kind == 0u);
      }
      encode_df_rmsnorm(stream, hidden_b, BufRef{plan.hidden_norm_buf, plan.hidden_norm_off, 0},
                        x_norm, M_ctx, H, plan.rms_norm_eps, nf16, x_mma_big, x_unscale, pre_ctx);
      stream.barrier();
      bool t16_ctx = false;
      if (!pre_ctx && qgemm_wants_a9_table16(M_ctx) && (H % 64u) == 0u) {
        for (const auto& ly : plan.layers) {
          if (ly.kv_proj.kind == 1u && ly.kv_proj.bits > 0u &&
              qgemm_a9_reg_eligible(M_ctx, ly.kv_proj.in_features, ly.kv_proj.bits,
                                    ly.kv_proj.group_size, ly.kv_proj.w_off)) {
            t16_ctx = true;
            break;
          }
        }
      }
      if (t16_ctx) {
        encode_table16_x(stream, x_norm, x_mma_big, x_unscale, M_ctx, H, false);
        stream.barrier();
      }
      for (std::uint32_t li = 0u; li < n_layers; ++li) {
        const BufRef layer_kv = slice_ref(ctx_kv_all, li * ctx_kv_stride, ctx_kv_stride);
        encode_df_lin(stream, arena, plan.layers[li].kv_proj, x_norm, layer_kv, M_ctx, x_mma_big, x_unscale,
                      fitq_x_rot, fitq_partial, 0u, 0u, 0u, false, pre_ctx || t16_ctx);
        if (plan.layers[li].kv_proj.kind >= 2u && li + 1u < n_layers) stream.barrier();
      }
      stream.barrier();
      const std::uint64_t kv_row_b = static_cast<std::uint64_t>(2u * NKV) * 128ULL * 2ULL;
      stream.set_pipeline(get_df_batch_pso("oxil_dflash_ctx_kv_scatter"));
      for (std::uint32_t b = 0u; b < B; ++b) {
        const auto& ln = lanes[b];
        if (ln.n_ctx == 0u) continue;
        for (std::uint32_t li = 0u; li < n_layers; ++li) {
          const auto& ly = plan.layers[li];
          const std::size_t idx = static_cast<std::size_t>(b) * n_layers + li;
          const BufRef kv_b = slice_ref(ctx_kv_all, li * ctx_kv_stride + ln.ctx_row_off * kv_row_b, ln.n_ctx * kv_row_b);
          CtxKvScatterParams cp{NKV, ln.n_ctx, ln.max_ctx, ln.write_head, ln.start_pos, neg_log2_step,
                                plan.rms_norm_eps, ring_is_f16 ? 1u : 0u, nf16 ? 1u : 0u, 0u};
          stream.set_buffer(kv_b, 0); stream.set_buffer(BufRef{ly.k_norm_buf, ly.k_norm_off, 0}, 1);
          stream.set_buffer(BufRef{ring_k_bufs_flat[idx], ring_k_offs_flat[idx], 0}, 2);
          stream.set_buffer(BufRef{ring_v_bufs_flat[idx], ring_v_offs_flat[idx], 0}, 3);
          stream.set_bytes(&cp, sizeof(cp), 4);
          stream.dispatch(MTLSizeMake(1, 2u * NKV, ln.n_ctx), MTLSizeMake(32, 1, 1));
        }
      }
    }

    if (M_df == 0u) {
      qwen4_wait_before_m4_commit(stream);
      stream.commit_and_wait();
      stream_guard.armed = false;
      rt.batch_res.clear_step();
      DFlashBatchStepOut empty{};
      empty.lane_slot_off.reserve(B); empty.lane_slot_cnt.reserve(B);
      for (std::uint32_t b = 0u; b < B; ++b) { empty.lane_slot_off.push_back(0u); empty.lane_slot_cnt.push_back(0u); }
      return empty;
    }

    // 2. Concurrent per-lane embed `[anchor_b, MASK * (K_b - 1)]` (overlaps ctx scatter!).
    const std::uint64_t h_row_b = static_cast<std::uint64_t>(H) * 2ULL;
    for (std::uint32_t b = 0u; b < B; ++b) {
      const auto& ln = lanes[b];
      if (ln.block_size < 2u) continue;
      const BufRef dst_b = slice_ref(hidden_a, df_row_off[b] * h_row_b, ln.block_size * h_row_b);
      if (plan.embed_tokens.kind >= 4u) {
        std::uint32_t tids[16]{};
        tids[0] = ln.anchor_id;
        for (std::uint32_t i = 1u; i < ln.block_size; ++i) tids[i] = plan.mask_token_id;
        encode_q4_fitq_embed(stream, plan.embed_tokens, tids, ln.block_size, H, 1u, dst_b, false);
      } else {
        EmbedParams ep{ln.anchor_id, plan.mask_token_id, ln.block_size, H,
                       plan.embed_tokens.bits, plan.embed_tokens.group_size,
                       plan.embed_tokens.is_f16 ? 1u : 0u, 0u};
        stream.set_pipeline(get_df_batch_pso("oxil_dflash_embed_block"));
        stream.set_buffer(BufRef{plan.embed_tokens.w_buf, plan.embed_tokens.w_off, 0}, 0);
        stream.set_buffer(BufRef{plan.embed_tokens.s_buf, plan.embed_tokens.s_off, 0}, 1);
        stream.set_buffer(BufRef{plan.embed_tokens.b_buf, plan.embed_tokens.b_off, 0}, 2);
        stream.set_buffer(dst_b, 3); stream.set_bytes(&ep, sizeof(ep), 4);
        stream.dispatch(MTLSizeMake(1, ln.block_size, 1), MTLSizeMake(256, 1, 1));
      }
    }
    stream.barrier();

    // 3. 5 batched DFlash2 decoder layers (`M_df` shared GEMMs + concurrent per-lane conv & ring attention!).
    const std::uint64_t qkv_row_b = static_cast<std::uint64_t>(NQ + 2u * NKV) * 128ULL * 2ULL;
    const std::uint64_t q_row_b = static_cast<std::uint64_t>(NQ) * 128ULL * 2ULL;
    const std::uint64_t kv_1_row_b = static_cast<std::uint64_t>(NKV) * 128ULL * 2ULL;
    BufRef cur_h = hidden_a, next_h = hidden_b;
    auto run_per_lane_conv = [&](const DFlashConvDesc& conv, const BufRef& x, const BufRef& proj,
                                 const BufRef* res, const BufRef& out, std::uint32_t side) {
      const std::uint64_t p_row_b = static_cast<std::uint64_t>(conv.kernel_proj.out_features) * 2ULL;
      const BufRef base = (side == 0u) ? BufRef{conv.base_s0_buf, conv.base_s0_off, 0}
                                       : BufRef{conv.base_s1_buf, conv.base_s1_off, 0};
      stream.set_pipeline(get_df_batch_pso("oxil_dflash_grouped_conv"));
      for (std::uint32_t b = 0u; b < B; ++b) {
        const std::uint32_t kb = lanes[b].block_size;
        if (kb < 2u) continue;
        ConvParams cp{H, conv.num_groups, conv.group_size, conv.taps, side, res ? 1u : 0u, kb, 0u};
        const BufRef xb = slice_ref(x, df_row_off[b] * h_row_b, kb * h_row_b);
        stream.set_buffer(xb, 0);
        stream.set_buffer(slice_ref(proj, df_row_off[b] * p_row_b, kb * p_row_b), 1);
        stream.set_buffer(base, 2);
        stream.set_buffer(res ? slice_ref(*res, df_row_off[b] * h_row_b, kb * h_row_b) : xb, 3);
        stream.set_buffer(slice_ref(out, df_row_off[b] * h_row_b, kb * h_row_b), 4);
        stream.set_buffer(x_mma_big, 5); stream.set_buffer(x_unscale, 6);
        stream.set_bytes(&cp, sizeof(cp), 7);
        stream.dispatch(MTLSizeMake(1, kb, 1), MTLSizeMake(256, 1, 1));
      }
      stream.barrier();
    };

    for (std::uint32_t li = 0u; li < n_layers; ++li) {
      const auto& ly = plan.layers[li];
      encode_df_rmsnorm(stream, cur_h, BufRef{ly.input_ln_buf, ly.input_ln_off, 0},
                        x_norm, M_df, H, plan.rms_norm_eps, nf16, x_mma_big, x_unscale, false);
      stream.barrier();

      BufRef qkv_in = x_norm;
      if (ly.attn_conv.present) {
        encode_df_lin(stream, arena, ly.attn_conv.kernel_proj, x_norm, conv_proj, M_df, x_mma_big, x_unscale, fitq_x_rot, fitq_partial);
        stream.barrier();
        run_per_lane_conv(ly.attn_conv, x_norm, conv_proj, nullptr, x_conv, 0u);
        qkv_in = x_conv;
      }
      encode_df_lin(stream, arena, ly.qkv_proj, qkv_in, qkv, M_df, x_mma_big, x_unscale, fitq_x_rot, fitq_partial);
      stream.barrier();

      // Concurrent per-lane Q/K norm + RoPE + transpose.
      stream.set_pipeline(get_df_batch_pso("oxil_dflash_qkv_prep"));
      for (std::uint32_t b = 0u; b < B; ++b) {
        const auto& ln = lanes[b];
        if (ln.block_size < 2u) continue;
        QkvPrepParams qp{NQ, NKV, ln.block_size, ln.pos_offset, neg_log2_step, plan.rms_norm_eps, nf16 ? 1u : 0u, 0u};
        stream.set_buffer(slice_ref(qkv, df_row_off[b] * qkv_row_b, ln.block_size * qkv_row_b), 0);
        stream.set_buffer(BufRef{ly.q_norm_buf, ly.q_norm_off, 0}, 1);
        stream.set_buffer(BufRef{ly.k_norm_buf, ly.k_norm_off, 0}, 2);
        stream.set_buffer(slice_ref(q_rot, df_row_off[b] * q_row_b, ln.block_size * q_row_b), 3);
        stream.set_buffer(slice_ref(blk_k, df_row_off[b] * kv_1_row_b, ln.block_size * kv_1_row_b), 4);
        stream.set_buffer(slice_ref(blk_v, df_row_off[b] * kv_1_row_b, ln.block_size * kv_1_row_b), 5);
        stream.set_bytes(&qp, sizeof(qp), 6);
        stream.dispatch(MTLSizeMake(1, NQ + 2u * NKV, ln.block_size), MTLSizeMake(32, 1, 1));
      }
      stream.barrier();

      // Concurrent per-lane circular-ring GQA=8 attention (p1 + optional p2).
      bool any_sp = false;
      for (std::uint32_t b = 0u; b < B; ++b) {
        const auto& ln = lanes[b];
        if (ln.block_size < 2u) continue;
        const std::uint32_t sp = lane_splits[b];
        if (sp > 1u) any_sp = true;
        const std::size_t ridx = static_cast<std::size_t>(b) * n_layers + li;
        const BufRef bk = slice_ref(blk_k, df_row_off[b] * kv_1_row_b, ln.block_size * kv_1_row_b);
        const BufRef bv = slice_ref(blk_v, df_row_off[b] * kv_1_row_b, ln.block_size * kv_1_row_b);
        const BufRef rk = (ln.new_ctx_len > 0u) ? BufRef{ring_k_bufs_flat[ridx], ring_k_offs_flat[ridx], 0} : bk;
        const BufRef rv = (ln.new_ctx_len > 0u) ? BufRef{ring_v_bufs_flat[ridx], ring_v_offs_flat[ridx], 0} : bv;
        RingAttnParams ap{static_cast<std::int32_t>(ln.new_ctx_len), static_cast<std::int32_t>(ln.max_ctx),
                          static_cast<std::int32_t>(ln.block_size), plan.is_causal ? 1 : 0,
                          static_cast<std::int32_t>(sp), NQ, attn_scale, ring_is_f16 ? 1u : 0u};
        const bool use_q4 = (ln.block_size >= 4u);
        stream.set_pipeline(get_df_batch_pso(use_q4 ? "oxil_dflash_ring_attn_q4_p1" : "oxil_dflash_ring_attn_p1"));
        stream.set_buffer(slice_ref(q_rot, df_row_off[b] * q_row_b, ln.block_size * q_row_b), 0);
        stream.set_buffer(rk, 1); stream.set_buffer(rv, 2); stream.set_buffer(bk, 3); stream.set_buffer(bv, 4);
        stream.set_buffer(slice_ref(merged, df_row_off[b] * q_row_b, ln.block_size * q_row_b), 5);
        stream.set_buffer(slice_ref(part_o, po_off[b]), 6);
        stream.set_buffer(slice_ref(part_m, pml_off[b]), 7);
        stream.set_buffer(slice_ref(part_l, pml_off[b]), 8);
        stream.set_bytes(&ap, sizeof(ap), 9);
        if (use_q4) stream.dispatch(MTLSizeMake(1, NKV, ((ln.block_size + 3u) / 4u) * sp), MTLSizeMake(256, 1, 1));
        else stream.dispatch(MTLSizeMake(1, NKV, ln.block_size * sp), MTLSizeMake(64, 1, 1));
      }
      stream.barrier();
      if (any_sp) {
        stream.set_pipeline(get_df_batch_pso("oxil_dflash_ring_attn_p2"));
        for (std::uint32_t b = 0u; b < B; ++b) {
          const auto& ln = lanes[b];
          if (ln.block_size < 2u || lane_splits[b] <= 1u) continue;
          RingAttnParams ap{static_cast<std::int32_t>(ln.new_ctx_len), static_cast<std::int32_t>(ln.max_ctx),
                            static_cast<std::int32_t>(ln.block_size), plan.is_causal ? 1 : 0,
                            static_cast<std::int32_t>(lane_splits[b]), NQ, attn_scale, ring_is_f16 ? 1u : 0u};
          stream.set_buffer(slice_ref(part_o, po_off[b]), 0);
          stream.set_buffer(slice_ref(part_m, pml_off[b]), 1);
          stream.set_buffer(slice_ref(part_l, pml_off[b]), 2);
          stream.set_buffer(slice_ref(merged, df_row_off[b] * q_row_b, ln.block_size * q_row_b), 3);
          stream.set_bytes(&ap, sizeof(ap), 4);
          stream.dispatch(MTLSizeMake(1, NQ, ln.block_size), MTLSizeMake(32, 1, 1));
        }
        stream.barrier();
      }

      encode_df_lin(stream, arena, ly.o_proj, merged, attn_out, M_df, x_mma_big, x_unscale, fitq_x_rot, fitq_partial);
      stream.barrier();
      if (ly.attn_conv.present) {
        run_per_lane_conv(ly.attn_conv, attn_out, conv_proj, &cur_h, after_attn, 1u);
      } else {
        stream.set_pipeline(get_df_batch_pso("oxil_add_bf16"));
        stream.set_buffer(cur_h, 0); stream.set_buffer(attn_out, 1); stream.set_buffer(after_attn, 2);
        stream.set_bytes(&H, sizeof(H), 3);
        stream.dispatch(MTLSizeMake(1, M_df, 1), MTLSizeMake(256, 1, 1));
        stream.barrier();
      }

      encode_df_rmsnorm(stream, after_attn, BufRef{ly.post_attn_ln_buf, ly.post_attn_ln_off, 0},
                        x_norm, M_df, H, plan.rms_norm_eps, nf16, x_mma_big, x_unscale, false);
      stream.barrier();

      BufRef mlp_in = x_norm;
      if (ly.mlp_conv.present) {
        encode_df_lin(stream, arena, ly.mlp_conv.kernel_proj, x_norm, conv_proj, M_df, x_mma_big, x_unscale, fitq_x_rot, fitq_partial);
        stream.barrier();
        run_per_lane_conv(ly.mlp_conv, x_norm, conv_proj, nullptr, x_conv, 0u);
        mlp_in = x_conv;
      }
      encode_df_lin(stream, arena, ly.gate_up_proj, mlp_in, gu, M_df, x_mma_big, x_unscale, fitq_x_rot, fitq_partial);
      stream.barrier();
      {
        SwiGluParams swp{I, M_df, 0u, 0u};
        stream.set_pipeline(get_df_batch_pso("oxil_swiglu_split_bf16"));
        stream.set_buffer(gu, 0); stream.set_buffer(act, 1);
        stream.set_buffer(x_mma_big, 2); stream.set_buffer(x_unscale, 3); stream.set_bytes(&swp, sizeof(swp), 4);
        stream.dispatch(MTLSizeMake(1, M_df, 1), MTLSizeMake(256, 1, 1));
        stream.barrier();
      }
      encode_df_lin(stream, arena, ly.down_proj, act, attn_out, M_df, x_mma_big, x_unscale, fitq_x_rot, fitq_partial);
      stream.barrier();
      if (ly.mlp_conv.present) {
        run_per_lane_conv(ly.mlp_conv, attn_out, conv_proj, &after_attn, next_h, 1u);
      } else {
        stream.set_pipeline(get_df_batch_pso("oxil_add_bf16"));
        stream.set_buffer(after_attn, 0); stream.set_buffer(attn_out, 1); stream.set_buffer(next_h, 2);
        stream.set_bytes(&H, sizeof(H), 3);
        stream.dispatch(MTLSizeMake(1, M_df, 1), MTLSizeMake(256, 1, 1));
        stream.barrier();
      }
      std::swap(cur_h, next_h);
    }

    // 4. Final RMSNorm -> gather S_tot proposal rows -> shared sel_hidden_proj + lm_head + topk16 -> per-lane pair_scores!
    encode_df_rmsnorm(stream, cur_h, BufRef{plan.norm_buf, plan.norm_off, 0},
                      x_norm, M_df, H, plan.rms_norm_eps, nf16, x_mma_big, x_unscale, false);
    stream.barrier();
    {
      DfBatchGatherParams gp{H, S_tot, {}};
      std::uint32_t s = 0u;
      for (std::uint32_t b = 0u; b < B; ++b) {
        for (std::uint32_t k = 1u; k < lanes[b].block_size; ++k) gp.src_row[s++] = df_row_off[b] + k;
      }
      id<MTLComputePipelineState> gpso = OxilContext::instance().get_pipeline(
          "oxil_df_batch_gather_rows_v1", kDfBatchGatherSrc, "oxil_df_batch_gather_rows", 31u);
      stream.set_pipeline(gpso);
      stream.set_buffer(x_norm, 0); stream.set_buffer(proposal_hs, 1); stream.set_bytes(&gp, sizeof(gp), 2);
      stream.dispatch(MTLSizeMake((H + 255u) / 256u, S_tot, 1), MTLSizeMake(256, 1, 1));
      stream.barrier();
    }

    const bool pre_prop = !bf16_hw && (S_tot >= 3u) &&
        (plan.sel_hidden_proj.kind <= 1u || plan.lm_head.kind <= 1u);
    const bool t16_prop = !pre_prop && qgemm_wants_a9_table16(S_tot) && (H % 64u) == 0u &&
        ((plan.sel_hidden_proj.kind == 1u && plan.sel_hidden_proj.bits > 0u &&
          qgemm_a9_reg_eligible(S_tot, plan.sel_hidden_proj.in_features, plan.sel_hidden_proj.bits,
                                plan.sel_hidden_proj.group_size, plan.sel_hidden_proj.w_off)) ||
         (plan.lm_head.kind == 1u && plan.lm_head.bits > 0u &&
          qgemm_a9_reg_eligible(S_tot, plan.lm_head.in_features, plan.lm_head.bits,
                                plan.lm_head.group_size, plan.lm_head.w_off)));
    if (pre_prop) {
      encode_prescale_x(stream, proposal_hs, x_mma_big, x_unscale, S_tot, H, false);
      stream.barrier();
    } else if (t16_prop) {
      encode_table16_x(stream, proposal_hs, x_mma_big, x_unscale, S_tot, H, false);
      stream.barrier();
    }
    encode_df_lin(stream, arena, plan.sel_hidden_proj, proposal_hs, h_proj, S_tot, x_mma_big, x_unscale,
                  fitq_x_rot, fitq_partial, 0u, 0u, 0u, false, pre_prop || t16_prop);
    if (plan.sel_hidden_proj.kind >= 2u) stream.barrier();
    encode_df_lin(stream, arena, plan.lm_head, proposal_hs, logits, S_tot, x_mma_big, x_unscale,
                  fitq_x_rot, fitq_partial, V_sub, eff_prefix, eff_tail, false, pre_prop || t16_prop);
    stream.barrier();

    SelectParams sp_all{S_tot, V_sub, R, 0u, eff_prefix, eff_tail, plan.output_multiplier, plan.softcap, nf16 ? 1u : 0u, 0u};
    stream.set_pipeline(get_df_batch_pso("oxil_dflash_topk16_s1"));
    stream.set_buffer(logits, 0); stream.set_buffer(tile_vals, 1); stream.set_buffer(tile_ids, 2);
    stream.set_bytes(&sp_all, sizeof(sp_all), 3);
    stream.dispatch(MTLSizeMake(1, S_tot, 64), MTLSizeMake(256, 1, 1));
    stream.barrier();

    stream.set_pipeline(get_df_batch_pso("oxil_dflash_topk16_s2"));
    stream.set_buffer(tile_vals, 0); stream.set_buffer(tile_ids, 1);
    stream.set_buffer(out_ids, 2); stream.set_buffer(out_unary, 3);
    stream.set_bytes(&sp_all, sizeof(sp_all), 4);
    stream.dispatch(MTLSizeMake(1, S_tot, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();

    stream.set_pipeline(get_df_batch_pso("oxil_dflash_pair_scores"));
    const BufRef pred_cb{plan.sel_pred_cb_buf, plan.sel_pred_cb_off, 0};
    const BufRef succ_cb{plan.sel_succ_cb_buf, plan.sel_succ_cb_off, 0};
    for (std::uint32_t b = 0u; b < B; ++b) {
      const std::uint32_t sb = slot_cnt[b];
      if (sb == 0u) continue;
      SelectParams sp_b{sb, V_sub, R, lanes[b].anchor_id, eff_prefix, eff_tail,
                        plan.output_multiplier, plan.softcap, nf16 ? 1u : 0u, 0u};
      stream.set_buffer(slice_ref(out_ids, static_cast<std::uint64_t>(slot_off[b]) * 16ULL * 4ULL), 0);
      stream.set_buffer(slice_ref(h_proj, static_cast<std::uint64_t>(slot_off[b]) * R * 2ULL), 1);
      stream.set_buffer(pred_cb, 2); stream.set_buffer(succ_cb, 3);
      stream.set_buffer(slice_ref(out_pair, static_cast<std::uint64_t>(slot_off[b]) * 256ULL * 4ULL), 4);
      stream.set_bytes(&sp_b, sizeof(sp_b), 5);
      stream.dispatch(MTLSizeMake(1, (sb * 256u + 7u) / 8u, 1), MTLSizeMake(256, 1, 1));
    }

    qwen4_wait_before_m4_commit(stream);
    stream.commit_and_wait();
    stream_guard.armed = false;
    rt.batch_res.clear_step();

    DFlashBatchStepOut out{};
    const auto* ids_p = static_cast<const std::uint32_t*>(arena.shared_ptr(off_ids));
    const auto* unary_p = static_cast<const float*>(arena.shared_ptr(off_unary));
    const auto* pair_p = static_cast<const float*>(arena.shared_ptr(off_pair));
    out.cand_ids.reserve(S_tot * 16u); out.unary_logits.reserve(S_tot * 16u); out.pair_scores.reserve(S_tot * 256u);
    for (std::uint32_t i = 0u; i < S_tot * 16u; ++i) {
      out.cand_ids.push_back(ids_p[i]); out.unary_logits.push_back(unary_p[i]);
    }
    for (std::uint32_t i = 0u; i < S_tot * 256u; ++i) out.pair_scores.push_back(pair_p[i]);
    out.lane_slot_off.reserve(B); out.lane_slot_cnt.reserve(B);
    for (std::uint32_t b = 0u; b < B; ++b) {
      out.lane_slot_off.push_back(slot_off[b]); out.lane_slot_cnt.push_back(slot_cnt[b]);
    }
    return out;
    } @catch (NSException* ex) {
      throw std::runtime_error(
          std::string("oxil_metal_dflash_batch_step NSException: ") +
          (ex.reason.UTF8String ? ex.reason.UTF8String : "unknown"));
    }
  }
}

}  // namespace oxil::metal
