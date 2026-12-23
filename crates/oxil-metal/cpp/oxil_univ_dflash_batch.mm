#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

namespace {

constexpr std::uint32_t kUnivMaxBatchDfRows = 64u;

inline std::size_t align256_u(std::size_t n) noexcept { return (n + 255u) & ~std::size_t(255u); }
inline BufRef slice_ref(const BufRef& base, std::uint64_t byte_off, std::uint64_t byte_len) noexcept {
  return BufRef{base.mtl_buf, base.offset + byte_off, byte_len};
}

struct DfBEmbedP { std::uint32_t anchor_id, mask_id, block_size, H, bits, gs, is_f16, pad; };
struct DfBRmsP { std::uint32_t H; float eps; std::uint32_t zero_centered, norms_is_f16, rows, skip_rows, emit_prescale, pad0; };
struct DfBConvP { std::uint32_t H, G, GS, TAPS, SIDE, HAS_RES, rows, emit_prescale; };
struct DfBCtxScatterP { std::uint32_t n_kv, n_tok, max_ctx, write_head; std::int32_t start_pos; float neg_log2_step, eps; std::uint32_t norms_is_f16; };
struct DfBQkPrepP { std::uint32_t n_q, n_kv, blk_len; std::int32_t offset; float neg_log2_step, eps; std::uint32_t norms_is_f16, pad0; };
struct DfBRingAttnP { std::uint32_t n_q, n_kv, blk_len, ctx_len, max_ctx, write_head; float attn_scale; std::uint32_t pad0; };
struct DfBElemP { std::uint32_t rows, cols, mode, emit_prescale; };
struct DfBLogitsP { std::uint32_t count; float mult, softcap; std::uint32_t pad0; };
struct DfBGatherPropP { std::uint32_t H, S_tot; std::uint32_t src_row[64]; };

const char* kUnivDfBatchGatherPropSrc = R"(
#include <metal_stdlib>
using namespace metal;
struct DfBGatherPropP { uint H; uint S_tot; uint src_row[64]; };
kernel void oxil_univ_df_batch_gather_prop(
    const device ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]],
    constant DfBGatherPropP& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint s = tgp.y;
  const uint c = tgp.x * 256u + tid;
  if (s >= p.S_tot || c >= p.H) return;
  dst[size_t(s) * size_t(p.H) + size_t(c)] = src[size_t(p.src_row[s]) * size_t(p.H) + size_t(c)];
}
)";

void encode_dfb_rms(
    OxilCommandStream& s, id<MTLComputePipelineState> pso, const BufRef& x, const UnivGpuNorm& w,
    const BufRef& y, const BufRef& x_mma, const BufRef& x_un, std::uint32_t H, float eps,
    std::uint32_t rows, bool pre, std::uint32_t disp_rows) {
  DfBRmsP rp{H, eps, 0u, w.is_f16 ? 1u : 0u, rows, 0u, pre ? 1u : 0u, 0u};
  s.set_pipeline(pso);
  s.set_buffer(x, 0); s.set_buffer(w.buf, 1); s.set_buffer(y, 2);
  s.set_buffer(x_mma, 3); s.set_buffer(x_un, 4); s.set_bytes(&rp, sizeof(rp), 5);
  s.dispatch(MTLSizeMake(1, disp_rows, 1), MTLSizeMake(256, 1, 1));
  s.barrier();
}

}  // namespace

UnivBatchDFlashOut UnivEngineImpl::run_batch_dflash_commit_and_draft(
    const UnivBatchDFlashLaneDesc* lanes, std::uint32_t B) {
  @autoreleasepool {
    if (!dflash.enabled) throw std::runtime_error("oxil-metal univ: DFlash2 not enabled");
    if (B == 0u || B > kUnivMaxBatchSlots || !dflash.batch_taps_valid || dflash.batch_tap_B != B) {
      throw std::runtime_error("oxil-metal univ: dflash_batch_commit_draft stale or mismatched verify state");
    }
    drain_draft_ahead_locked();
    dflash.batch_taps_valid = false;

    UnivSessionSlot* bslots[kUnivMaxBatchSlots];
    std::uint32_t ctx_off[kUnivMaxBatchSlots] = {}, df_row_off[kUnivMaxBatchSlots] = {};
    std::uint32_t slot_off[kUnivMaxBatchSlots] = {}, slot_cnt[kUnivMaxBatchSlots] = {};
    std::uint32_t eff_kb[kUnivMaxBatchSlots] = {};
    bool needs_compact[kUnivMaxBatchSlots] = {};
    std::uint32_t M_ctx = 0u, M_df = 0u, S_tot = 0u;
    const std::uint32_t max_blk = std::min(dflash.block_size, 16u);

    for (std::uint32_t r = 0u; r < B; ++r) {
      const auto& ln = lanes[r];
      if (ln.slot_id != dflash.batch_tap_slot_id[r] || ln.keep == 0u || ln.keep > dflash.batch_tap_lens[r]) {
        throw std::runtime_error("oxil-metal univ: dflash_batch_commit_draft lane slot/keep mismatch");
      }
      bslots[r] = &require_slot(ln.slot_id);
      for (std::uint32_t i = 0u; i < ln.keep; ++i) {
        if (ln.commit_idx[i] >= dflash.batch_tap_lens[r]) {
          throw std::runtime_error("oxil-metal univ: dflash_batch_commit_draft commit_idx out of bounds");
        }
        if (ln.commit_idx[i] != i) needs_compact[r] = true;
      }
      ctx_off[r] = M_ctx;
      if (ln.scatter_taps && bslots[r]->has_df_ring) M_ctx += ln.keep;
      df_row_off[r] = M_df;
      slot_off[r] = S_tot;
      if (ln.draft_block_size >= 2u && bslots[r]->has_df_ring) {
        const std::uint32_t kb = std::clamp(ln.draft_block_size, 2u, max_blk);
        eff_kb[r] = kb;
        M_df += kb;
        slot_cnt[r] = kb - 1u;
        S_tot += kb - 1u;
      }
    }
    if (M_ctx > kUnivMaxBatchDfRows || M_df > kUnivMaxBatchDfRows || S_tot > kUnivMaxBatchDfRows) {
      throw std::runtime_error("oxil-metal univ: dflash_batch_commit_draft exceeds 64 rows");
    }

    const std::uint32_t H = dflash.hidden_size, I = dflash.inter_size;
    const std::uint32_t NQ = dflash.n_q, NKV = dflash.n_kv;
    const std::uint32_t G = H / std::max(dflash.conv_group_size, 1u);
    const std::uint32_t tap_w = static_cast<std::uint32_t>(dflash.target_layer_ids.size()) * hidden_size;
    const float neg_log2_step = static_cast<float>(-2.0 * std::log2(static_cast<double>(dflash.rope_theta)) / 128.0);
    const float df_attn_scale = 1.0f / std::sqrt(128.0f);
    const bool run_sel = (S_tot > 0u) && dflash.has_selector && (vocab_size <= 262144u);
    if (S_tot > 0u && (run_sel || lm_head.bits == 0u)) ensure_logits_buf(S_tot);

    arena->reset_scratch();
    struct StreamGuard { OxilCommandStream* s; bool armed = true; ~StreamGuard() { if (armed && s) s->abort(); } }
        guard{stream.get()};
    stream->begin();
    attach_residency_slots(bslots, B, true);

    // 1. Batched KV path compaction (ONLY for non-contiguous tree paths) + update `kv_pos`.
    bool any_compact = false;
    for (std::uint32_t r = 0u; r < B; ++r) {
      if (needs_compact[r]) {
        encode_kv_path_commit(*stream, *this, *bslots[r], dflash.batch_tap_pos_base[r], lanes[r].commit_idx.data(), lanes[r].keep);
        any_compact = true;
      }
      bslots[r]->kv_pos = dflash.batch_tap_pos_base[r] + lanes[r].keep;
      bslots[r]->vocab_win.observe(lanes[r].anchor_id);
    }
    if (any_compact) stream->barrier();

    // 2. Batched tap gather + fc + hidden_norm + 5-layer kv_proj + concurrent per-lane ctx scatter!
    if (M_ctx > 0u) {
      const BufRef gathered = arena->alloc_scratch(std::uint64_t(M_ctx) * tap_w * 2ULL);
      const BufRef tap_src = OxilArena::wrap(dflash.tap_buf, 0u, dflash.tap_buf.length);
      const std::uint64_t tap_row_b = std::uint64_t(tap_w) * 2ULL;
      stream->set_pipeline(psos.df_gather_taps);
      for (std::uint32_t r = 0u; r < B; ++r) {
        if (!lanes[r].scatter_taps || !bslots[r]->has_df_ring) continue;
        UnivDfGatherTapsParamsHost gp{};
        gp.width = tap_w; gp.keep = lanes[r].keep; gp.max_keep = lanes[r].keep;
        for (std::uint32_t i = 0u; i < lanes[r].keep; ++i) gp.commit_idx[i] = lanes[r].commit_idx[i];
        stream->set_buffer(slice_ref(tap_src, dflash.batch_tap_row_off[r] * tap_row_b, dflash.batch_tap_lens[r] * tap_row_b), 0);
        stream->set_buffer(slice_ref(gathered, ctx_off[r] * tap_row_b, lanes[r].keep * tap_row_b), 1);
        stream->set_bytes(&gp, sizeof(gp), 2);
        stream->dispatch(MTLSizeMake((tap_w + 255u) / 256u, lanes[r].keep, 1), MTLSizeMake(256, 1, 1));
      }
      stream->barrier();

      const bool pre_ctx = !OxilContext::instance().caps().has_metal32_bfloat && (M_ctx > 2u);
      const std::uint32_t ctx_pad = (M_ctx + 7u) & ~7u;
      const BufRef ctx_proj = arena->alloc_scratch(std::uint64_t(M_ctx) * H * 2ULL);
      const BufRef ctx_h = arena->alloc_scratch(std::uint64_t(M_ctx) * H * 2ULL);
      const std::uint64_t kv_bytes = std::uint64_t(M_ctx) * NKV * 128ULL * 2ULL;
      const std::uint64_t kv_stride = align256_u(static_cast<std::size_t>(kv_bytes));
      const BufRef k_all = arena->alloc_scratch(kv_stride * std::uint64_t(dflash.num_layers));
      const BufRef v_all = arena->alloc_scratch(kv_stride * std::uint64_t(dflash.num_layers));
      BufRef cx_mma = ctx_h, cx_un = ctx_h;
      if (pre_ctx) {
        cx_mma = arena->alloc_scratch(static_cast<std::uint64_t>(ctx_pad) * H * 2ULL);
        cx_un = arena->alloc_scratch(static_cast<std::uint64_t>(ctx_pad) * 4ULL);
      }
      const BufRef* cpx = pre_ctx ? &cx_mma : nullptr;
      const BufRef* cpu = pre_ctx ? &cx_un : nullptr;

      encode_univ_linear(*stream, *arena, gathered, dflash.fc, ctx_proj, M_ctx);
      stream->barrier();
      encode_dfb_rms(*stream, psos.df_rmsnorm, ctx_proj, dflash.hidden_norm, ctx_h, cx_mma, cx_un,
                     H, dflash.rms_eps, M_ctx, pre_ctx, pre_ctx ? ctx_pad : M_ctx);
      for (std::uint32_t li = 0u; li < dflash.num_layers; ++li) {
        const auto& dly = dflash.layers[li];
        const BufRef kli = slice_ref(k_all, li * kv_stride, kv_bytes);
        const BufRef vli = slice_ref(v_all, li * kv_stride, kv_bytes);
        encode_univ_linear(*stream, *arena, ctx_h, dly.k_proj, kli, M_ctx, cpx, cpu);
        encode_univ_linear(*stream, *arena, ctx_h, dly.v_proj, vli, M_ctx, cpx, cpu);
      }
      stream->barrier();

      const std::uint64_t kv_row_b = std::uint64_t(NKV) * 128ULL * 2ULL;
      stream->set_pipeline(psos.df_ctx_scatter);
      for (std::uint32_t r = 0u; r < B; ++r) {
        if (!lanes[r].scatter_taps || !bslots[r]->has_df_ring) continue;
        auto& sl = *bslots[r];
        const std::int32_t start_pos = static_cast<std::int32_t>(dflash.batch_tap_pos_base[r]);
        if (sl.df_ctx_len > 0u && sl.df_ctx_pos != start_pos) { sl.df_ctx_len = 0u; sl.df_write_head = 0u; }
        for (std::uint32_t li = 0u; li < dflash.num_layers; ++li) {
          const auto& dly = dflash.layers[li];
          DfBCtxScatterP sp{NKV, lanes[r].keep, dflash.max_ctx, sl.df_write_head, start_pos,
                            neg_log2_step, dflash.rms_eps, dly.k_norm.is_f16 ? 1u : 0u};
          stream->set_buffer(slice_ref(k_all, li * kv_stride + ctx_off[r] * kv_row_b, lanes[r].keep * kv_row_b), 0);
          stream->set_buffer(slice_ref(v_all, li * kv_stride + ctx_off[r] * kv_row_b, lanes[r].keep * kv_row_b), 1);
          stream->set_buffer(dly.k_norm.buf, 2);
          stream->set_buffer(OxilArena::wrap(sl.df_ring_k[li], 0, sl.df_ring_k[li].length), 3);
          stream->set_buffer(OxilArena::wrap(sl.df_ring_v[li], 0, sl.df_ring_v[li].length), 4);
          stream->set_bytes(&sp, sizeof(sp), 5);
          stream->dispatch(MTLSizeMake(1, 2u * NKV, lanes[r].keep), MTLSizeMake(32, 1, 1));
        }
        sl.df_write_head = (sl.df_write_head + lanes[r].keep) % dflash.max_ctx;
        sl.df_ctx_len = std::min(dflash.max_ctx, sl.df_ctx_len + lanes[r].keep);
        sl.df_ctx_pos = start_pos + static_cast<std::int32_t>(lanes[r].keep);
      }
      stream->barrier();
    }

    for (std::uint32_t r = 0u; r < B; ++r) {
      auto& sl = *bslots[r];
      if (eff_kb[r] >= 2u && sl.df_ctx_len > 0u && sl.df_ctx_pos != static_cast<std::int32_t>(sl.kv_pos)) {
        sl.df_ctx_len = 0u; sl.df_write_head = 0u; sl.df_ctx_pos = static_cast<std::int32_t>(sl.kv_pos);
      }
    }

    UnivBatchDFlashOut out{};
    out.lane_off.reserve(B); out.lane_len.reserve(B);
    if (M_df == 0u) {
      stream->commit_and_wait(); guard.armed = false;
      for (std::uint32_t r = 0u; r < B; ++r) { out.lane_off.push_back(0u); out.lane_len.push_back(0u); }
      return out;
    }

    // 3. Batched 5-layer DFlash2 forward across all active drafting lanes (`M_df <= 64`)!
    const bool pre_df = !OxilContext::instance().caps().has_metal32_bfloat && (M_df > 2u);
    const std::uint32_t df_pad = (M_df + 7u) & ~7u, disp_df = pre_df ? df_pad : M_df;
    const BufRef hidden_a = arena->alloc_scratch(std::uint64_t(M_df) * H * 2ULL);
    const BufRef hidden_b = arena->alloc_scratch(std::uint64_t(M_df) * H * 2ULL);
    const BufRef x_norm = arena->alloc_scratch(std::uint64_t(M_df) * H * 2ULL);
    const BufRef x_conv = arena->alloc_scratch(std::uint64_t(M_df) * H * 2ULL);
    const BufRef conv_proj = arena->alloc_scratch(std::uint64_t(M_df) * std::uint64_t(2u * dflash.conv_taps * G) * 2ULL);
    const BufRef q_buf = arena->alloc_scratch(std::uint64_t(M_df) * NQ * 128ULL * 2ULL);
    const BufRef k_buf = arena->alloc_scratch(std::uint64_t(M_df) * NKV * 128ULL * 2ULL);
    const BufRef v_buf = arena->alloc_scratch(std::uint64_t(M_df) * NKV * 128ULL * 2ULL);
    const BufRef attn_out = arena->alloc_scratch(std::uint64_t(M_df) * NQ * 128ULL * 2ULL);
    const BufRef proj_out = arena->alloc_scratch(std::uint64_t(M_df) * H * 2ULL);
    const BufRef mlp_gate = arena->alloc_scratch(std::uint64_t(M_df) * I * 2ULL);
    const BufRef mlp_up = arena->alloc_scratch(std::uint64_t(M_df) * I * 2ULL);
    const BufRef prop_hs = arena->alloc_scratch(std::uint64_t(S_tot) * H * 2ULL);
    BufRef x_mma = x_norm, x_un = x_norm;
    const std::uint64_t max_k_df = std::max(std::uint64_t(H), std::max(std::uint64_t(NQ) * 128ULL, std::uint64_t(I)));
    if (pre_df || (!OxilContext::instance().caps().has_metal32_bfloat && S_tot > 2u)) {
      x_mma = arena->alloc_scratch(static_cast<std::uint64_t>(df_pad) * max_k_df * 2ULL);
      x_un = arena->alloc_scratch(static_cast<std::uint64_t>(df_pad) * 4ULL);
    }
    const BufRef* dpx = pre_df ? &x_mma : nullptr;
    const BufRef* dpu = pre_df ? &x_un : nullptr;

    const std::uint64_t h_row_b = std::uint64_t(H) * 2ULL;
    const std::uint64_t q_row_b = std::uint64_t(NQ) * 128ULL * 2ULL;
    const std::uint64_t kv_row_b = std::uint64_t(NKV) * 128ULL * 2ULL;
    const std::uint64_t cp_row_b = std::uint64_t(2u * dflash.conv_taps * G) * 2ULL;
    const std::uint32_t df_gqa = std::max(1u, NQ / std::max(1u, NKV));

    stream->set_pipeline(psos.df_embed);
    for (std::uint32_t r = 0u; r < B; ++r) {
      if (eff_kb[r] < 2u) continue;
      DfBEmbedP ep{lanes[r].anchor_id, dflash.mask_token_id, eff_kb[r], H,
                   embed_tokens.bits, embed_tokens.gs, embed_tokens.is_f16 ? 1u : 0u, 0u};
      stream->set_buffer(embed_tokens.w, 0);
      stream->set_buffer(embed_tokens.bits > 0u ? embed_tokens.s : embed_tokens.w, 1);
      stream->set_buffer(embed_tokens.bits > 0u ? embed_tokens.b : embed_tokens.w, 2);
      stream->set_buffer(slice_ref(hidden_a, df_row_off[r] * h_row_b, eff_kb[r] * h_row_b), 3);
      stream->set_bytes(&ep, sizeof(ep), 4);
      stream->dispatch(MTLSizeMake(1, eff_kb[r], 1), MTLSizeMake(256, 1, 1));
    }
    stream->barrier();

    auto run_lane_conv = [&](id<MTLBuffer> base_b, const BufRef& x, const BufRef* res, const BufRef& dst, std::uint32_t side) {
      stream->set_pipeline(psos.df_conv);
      const BufRef base_ref = OxilArena::wrap(base_b, 0, base_b.length);
      for (std::uint32_t r = 0u; r < B; ++r) {
        if (eff_kb[r] < 2u) continue;
        DfBConvP cp{H, G, dflash.conv_group_size, dflash.conv_taps, side, res ? 1u : 0u, eff_kb[r], 0u};
        const BufRef xb = slice_ref(x, df_row_off[r] * h_row_b, eff_kb[r] * h_row_b);
        stream->set_buffer(xb, 0);
        stream->set_buffer(slice_ref(conv_proj, df_row_off[r] * cp_row_b, eff_kb[r] * cp_row_b), 1);
        stream->set_buffer(base_ref, 2);
        stream->set_buffer(res ? slice_ref(*res, df_row_off[r] * h_row_b, eff_kb[r] * h_row_b) : xb, 3);
        stream->set_buffer(slice_ref(dst, df_row_off[r] * h_row_b, eff_kb[r] * h_row_b), 4);
        stream->set_buffer(x_mma, 5); stream->set_buffer(x_un, 6); stream->set_bytes(&cp, sizeof(cp), 7);
        stream->dispatch(MTLSizeMake(1, eff_kb[r], 1), MTLSizeMake(256, 1, 1));
      }
      stream->barrier();
    };

    BufRef cur_h = hidden_a, next_h = hidden_b;
    for (std::uint32_t li = 0u; li < dflash.num_layers; ++li) {
      const auto& dly = dflash.layers[li];
      encode_dfb_rms(*stream, psos.df_rmsnorm, cur_h, dly.input_norm, x_norm, x_mma, x_un, H, dflash.rms_eps, M_df, pre_df, disp_df);
      BufRef qkv_in = x_norm;
      if (dly.has_attn_conv) {
        encode_univ_linear(*stream, *arena, x_norm, dly.attn_conv_proj, conv_proj, M_df, dpx, dpu);
        stream->barrier();
        run_lane_conv(dly.attn_conv_base_s0, x_norm, nullptr, x_conv, 0u);
        if (pre_df) { encode_prescale_x(*stream, x_conv, x_mma, x_un, M_df, H, false); stream->barrier(); }
        qkv_in = x_conv;
      }
      encode_univ_linear(*stream, *arena, qkv_in, dly.q_proj, q_buf, M_df, dpx, dpu);
      encode_univ_linear(*stream, *arena, qkv_in, dly.k_proj, k_buf, M_df, dpx, dpu);
      encode_univ_linear(*stream, *arena, qkv_in, dly.v_proj, v_buf, M_df, dpx, dpu);
      stream->barrier();

      stream->set_pipeline(psos.df_qk_prep);
      for (std::uint32_t r = 0u; r < B; ++r) {
        if (eff_kb[r] < 2u) continue;
        DfBQkPrepP qp{NQ, NKV, eff_kb[r], static_cast<std::int32_t>(bslots[r]->kv_pos),
                      neg_log2_step, dflash.rms_eps, dly.q_norm.is_f16 ? 1u : 0u, 0u};
        stream->set_buffer(slice_ref(q_buf, df_row_off[r] * q_row_b, eff_kb[r] * q_row_b), 0);
        stream->set_buffer(slice_ref(k_buf, df_row_off[r] * kv_row_b, eff_kb[r] * kv_row_b), 1);
        stream->set_buffer(dly.q_norm.buf, 2); stream->set_buffer(dly.k_norm.buf, 3);
        stream->set_bytes(&qp, sizeof(qp), 4);
        stream->dispatch(MTLSizeMake(1, NQ + NKV, eff_kb[r]), MTLSizeMake(32, 1, 1));
      }
      stream->barrier();

      for (std::uint32_t r = 0u; r < B; ++r) {
        if (eff_kb[r] < 2u) continue;
        const auto& sl = *bslots[r];
        DfBRingAttnP ap{NQ, NKV, eff_kb[r], sl.df_ctx_len, dflash.max_ctx, sl.df_write_head, df_attn_scale, 0u};
        const bool use_mma = (eff_kb[r] * df_gqa >= 8u) && (psos.df_ring_attn_mma != nil);
        stream->set_pipeline(use_mma ? psos.df_ring_attn_mma : psos.df_ring_attn);
        stream->set_buffer(slice_ref(q_buf, df_row_off[r] * q_row_b, eff_kb[r] * q_row_b), 0);
        stream->set_buffer(OxilArena::wrap(sl.df_ring_k[li], 0, sl.df_ring_k[li].length), 1);
        stream->set_buffer(OxilArena::wrap(sl.df_ring_v[li], 0, sl.df_ring_v[li].length), 2);
        stream->set_buffer(slice_ref(k_buf, df_row_off[r] * kv_row_b, eff_kb[r] * kv_row_b), 3);
        stream->set_buffer(slice_ref(v_buf, df_row_off[r] * kv_row_b, eff_kb[r] * kv_row_b), 4);
        stream->set_buffer(slice_ref(attn_out, df_row_off[r] * q_row_b, eff_kb[r] * q_row_b), 5);
        stream->set_bytes(&ap, sizeof(ap), 6);
        stream->dispatch(use_mma ? MTLSizeMake(1, (eff_kb[r] * df_gqa + 15u) / 16u, NKV) : MTLSizeMake(1, NQ, eff_kb[r]),
                         MTLSizeMake(128, 1, 1));
      }
      stream->barrier();

      if (pre_df) { encode_prescale_x(*stream, attn_out, x_mma, x_un, M_df, NQ * 128u, false); stream->barrier(); }
      encode_univ_linear(*stream, *arena, attn_out, dly.o_proj, proj_out, M_df, dpx, dpu);
      stream->barrier();
      if (dly.has_attn_conv) {
        run_lane_conv(dly.attn_conv_base_s1, proj_out, &cur_h, next_h, 1u);
      } else {
        stream->set_pipeline(psos.df_add);
        stream->set_buffer(cur_h, 0); stream->set_buffer(proj_out, 1); stream->set_buffer(next_h, 2);
        stream->set_bytes(&H, sizeof(H), 3);
        stream->dispatch(MTLSizeMake(1, M_df, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      std::swap(cur_h, next_h);

      encode_dfb_rms(*stream, psos.df_rmsnorm, cur_h, dly.post_attn_norm, x_norm, x_mma, x_un, H, dflash.rms_eps, M_df, pre_df, disp_df);
      BufRef mlp_in = x_norm;
      if (dly.has_mlp_conv) {
        encode_univ_linear(*stream, *arena, x_norm, dly.mlp_conv_proj, conv_proj, M_df, dpx, dpu);
        stream->barrier();
        run_lane_conv(dly.mlp_conv_base_s0, x_norm, nullptr, x_conv, 0u);
        if (pre_df) { encode_prescale_x(*stream, x_conv, x_mma, x_un, M_df, H, false); stream->barrier(); }
        mlp_in = x_conv;
      }
      const bool fused_mlp = (dly.gate_proj.bits > 0u && dly.gate_proj.bits == dly.up_proj.bits &&
          dly.gate_proj.gs == dly.up_proj.gs && dly.gate_proj.is_f16 == dly.up_proj.is_f16) &&
          encode_qgemm_swiglu_auto(
              *stream, *arena, mlp_in, dly.gate_proj.w, dly.gate_proj.s, dly.gate_proj.b,
              dly.up_proj.w, dly.up_proj.s, dly.up_proj.b, mlp_gate, M_df, I, H,
              dly.gate_proj.bits, dly.gate_proj.gs, dly.gate_proj.is_f16 ? 2u : 0u, dpx, dpu);
      if (fused_mlp) {
        stream->barrier();
        if (pre_df) { encode_prescale_x(*stream, mlp_gate, x_mma, x_un, M_df, I, false); stream->barrier(); }
      } else {
        encode_univ_linear(*stream, *arena, mlp_in, dly.gate_proj, mlp_gate, M_df, dpx, dpu);
        encode_univ_linear(*stream, *arena, mlp_in, dly.up_proj, mlp_up, M_df, dpx, dpu);
        stream->barrier();
        DfBElemP ep{M_df, I, 1u, pre_df ? 1u : 0u};
        stream->set_pipeline(psos.gated_elem);
        stream->set_buffer(mlp_gate, 0); stream->set_buffer(mlp_up, 1); stream->set_buffer(mlp_gate, 2);
        stream->set_buffer(x_mma, 3); stream->set_buffer(x_un, 4); stream->set_bytes(&ep, sizeof(ep), 5);
        stream->dispatch(pre_df ? MTLSizeMake(1, disp_df, 1) : MTLSizeMake((I + 255u) / 256u, M_df, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      encode_univ_linear(*stream, *arena, mlp_gate, dly.down_proj, proj_out, M_df, dpx, dpu);
      stream->barrier();
      if (dly.has_mlp_conv) {
        run_lane_conv(dly.mlp_conv_base_s1, proj_out, &cur_h, next_h, 1u);
      } else {
        stream->set_pipeline(psos.df_add);
        stream->set_buffer(cur_h, 0); stream->set_buffer(proj_out, 1); stream->set_buffer(next_h, 2);
        stream->set_bytes(&H, sizeof(H), 3);
        stream->dispatch(MTLSizeMake(1, M_df, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      std::swap(cur_h, next_h);
    }

    // 4. Final RMSNorm -> gather S_tot proposal rows -> shared lm_head (+ selector or GPU argmax)!
    encode_dfb_rms(*stream, psos.df_rmsnorm, cur_h, dflash.final_norm, x_norm, x_mma, x_un, H, dflash.rms_eps, M_df, false, M_df);
    {
      DfBGatherPropP gp{H, S_tot, {}};
      std::uint32_t s = 0u;
      for (std::uint32_t r = 0u; r < B; ++r) {
        for (std::uint32_t k = 1u; k < eff_kb[r]; ++k) gp.src_row[s++] = df_row_off[r] + k;
      }
      id<MTLComputePipelineState> gpso = OxilContext::instance().get_pipeline(
          "oxil_univ_df_batch_gather_prop_v1", kUnivDfBatchGatherPropSrc, "oxil_univ_df_batch_gather_prop", 31u);
      stream->set_pipeline(gpso);
      stream->set_buffer(x_norm, 0); stream->set_buffer(prop_hs, 1); stream->set_bytes(&gp, sizeof(gp), 2);
      stream->dispatch(MTLSizeMake((H + 255u) / 256u, S_tot, 1), MTLSizeMake(256, 1, 1));
      stream->barrier();
    }

    const bool head_pre = !OxilContext::instance().caps().has_metal32_bfloat && (S_tot > 2u);
    if (head_pre) { encode_prescale_x(*stream, prop_hs, x_mma, x_un, S_tot, H, false); stream->barrier(); }
    const BufRef* hpx = head_pre ? &x_mma : nullptr;
    const BufRef* hpu = head_pre ? &x_un : nullptr;

    const std::uint64_t sel_ids_off = 0ULL;
    const std::uint64_t sel_unary_off = align256_u(std::size_t(S_tot) * 16u * 4u);
    const std::uint64_t sel_pair_off = align256_u(sel_unary_off + std::size_t(S_tot) * 16u * 4u);

    if (run_sel) {
      const std::uint32_t R = dflash.selector_rank;
      const BufRef l_bf = OxilArena::wrap(logits_bf16_buf, 0, std::uint64_t(S_tot) * vocab_size * 2ULL);
      const BufRef h_proj = arena->alloc_scratch(std::uint64_t(S_tot) * R * 2ULL);
      const BufRef tile_vals = arena->alloc_scratch(std::uint64_t(S_tot) * 1024ULL * 4ULL);
      const BufRef tile_ids = arena->alloc_scratch(std::uint64_t(S_tot) * 1024ULL * 4ULL);
      const BufRef cand_ids_sh = OxilArena::wrap(logits_f32_buf, sel_ids_off, std::uint64_t(S_tot) * 16ULL * 4ULL);
      const BufRef unary_sh = OxilArena::wrap(logits_f32_buf, sel_unary_off, std::uint64_t(S_tot) * 16ULL * 4ULL);
      const BufRef pair_sh = OxilArena::wrap(logits_f32_buf, sel_pair_off, std::uint64_t(S_tot) * 256ULL * 4ULL);

      encode_univ_linear(*stream, *arena, prop_hs, lm_head, l_bf, S_tot, hpx, hpu);
      encode_univ_linear(*stream, *arena, prop_hs, dflash.selector_hidden_proj, h_proj, S_tot, hpx, hpu);
      stream->barrier();

      UnivDfSelectParamsHost sp_all{S_tot, vocab_size, R, 0u, 1.0f, 0.0f, dflash.selector_cb_is_f16 ? 1u : 0u, 0u, 0u, 0u, 0u, 0u};
      stream->set_pipeline(psos.df_topk16_s1);
      stream->set_buffer(l_bf, 0); stream->set_buffer(tile_vals, 1); stream->set_buffer(tile_ids, 2);
      stream->set_bytes(&sp_all, sizeof(sp_all), 3);
      stream->dispatch(MTLSizeMake(1, S_tot, 64), MTLSizeMake(256, 1, 1));
      stream->barrier();

      stream->set_pipeline(psos.df_topk16_s2);
      stream->set_buffer(tile_vals, 0); stream->set_buffer(tile_ids, 1);
      stream->set_buffer(cand_ids_sh, 2); stream->set_buffer(unary_sh, 3); stream->set_bytes(&sp_all, sizeof(sp_all), 4);
      stream->dispatch(MTLSizeMake(1, S_tot, 1), MTLSizeMake(256, 1, 1));
      stream->barrier();

      stream->set_pipeline(psos.df_pair_scores);
      for (std::uint32_t r = 0u; r < B; ++r) {
        const std::uint32_t sb = slot_cnt[r];
        if (sb == 0u) continue;
        UnivDfSelectParamsHost sp_r{sb, vocab_size, R, lanes[r].anchor_id, 1.0f, 0.0f,
                                    dflash.selector_cb_is_f16 ? 1u : 0u, 0u, 0u, 0u, 0u, 0u};
        stream->set_buffer(slice_ref(cand_ids_sh, std::uint64_t(slot_off[r]) * 16ULL * 4ULL, sb * 16ULL * 4ULL), 0);
        stream->set_buffer(slice_ref(h_proj, std::uint64_t(slot_off[r]) * R * 2ULL, sb * R * 2ULL), 1);
        stream->set_buffer(dflash.selector_pred_cb, 2); stream->set_buffer(dflash.selector_succ_cb, 3);
        stream->set_buffer(slice_ref(pair_sh, std::uint64_t(slot_off[r]) * 256ULL * 4ULL, sb * 256ULL * 4ULL), 4);
        stream->set_bytes(&sp_r, sizeof(sp_r), 5);
        stream->dispatch(MTLSizeMake(1, (sb * 256u + 7u) / 8u, 1), MTLSizeMake(256, 1, 1));
      }
    } else if (lm_head.bits > 0u) {
      encode_lm_head_argmax(
          *stream, *arena, prop_hs, lm_head.w, lm_head.s, lm_head.b,
          S_tot, vocab_size, H, lm_head.bits, lm_head.gs,
          arena->shared_ref(0u, std::uint64_t(S_tot) * 4ULL), lm_head.is_f16 ? 2u : 0u, hpx, hpu);
    } else {
      const BufRef l_bf = OxilArena::wrap(logits_bf16_buf, 0, std::uint64_t(S_tot) * vocab_size * 2ULL);
      const BufRef l_f32 = OxilArena::wrap(logits_f32_buf, 0, std::uint64_t(S_tot) * vocab_size * 4ULL);
      encode_univ_linear(*stream, *arena, prop_hs, lm_head, l_bf, S_tot, hpx, hpu);
      stream->barrier();
      DfBLogitsP lp{S_tot * vocab_size, 1.0f, 0.0f, 0u};
      stream->set_pipeline(psos.logits_f32);
      stream->set_buffer(l_bf, 0); stream->set_buffer(l_f32, 1); stream->set_bytes(&lp, sizeof(lp), 2);
      stream->dispatch(MTLSizeMake((lp.count + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
    }

    stream->commit_and_wait();
    guard.armed = false;

    out.draft_ids.reserve(M_df);
    std::uint32_t out_cursor = 0u;
    for (std::uint32_t r = 0u; r < B; ++r) {
      out.lane_off.push_back(out_cursor);
      const std::uint32_t kb = eff_kb[r];
      out.lane_len.push_back(kb);
      if (kb < 2u) continue;
      out.draft_ids.push_back(lanes[r].anchor_id);
      const std::uint32_t sb = slot_cnt[r], so = slot_off[r];
      if (run_sel) {
        const auto* base_c = static_cast<const char*>(logits_f32_buf.contents);
        const auto* cand_ids = reinterpret_cast<const std::uint32_t*>(base_c + sel_ids_off);
        const auto* unary = reinterpret_cast<const float*>(base_c + sel_unary_off);
        const auto* pairs = reinterpret_cast<const float*>(base_c + sel_pair_off);
        std::uint32_t prev_idx = 0u;
        for (std::uint32_t s = 0u; s < sb; ++s) {
          const std::size_t ub = std::size_t(so + s) * 16u;
          const std::size_t pb = (std::size_t(so + s) * 16u + prev_idx) * 16u;
          std::uint32_t best = 0u; float best_sc = unary[ub] + pairs[pb];
          for (std::uint32_t c = 1u; c < 16u; ++c) {
            const float sc = unary[ub + c] + pairs[pb + c];
            if (sc > best_sc) { best_sc = sc; best = c; }
          }
          out.draft_ids.push_back(cand_ids[ub + best]);
          prev_idx = best;
        }
      } else if (lm_head.bits > 0u) {
        const auto* ids = static_cast<const std::uint32_t*>(arena->shared_ptr(0u));
        for (std::uint32_t s = 0u; s < sb; ++s) out.draft_ids.push_back(ids[so + s]);
      } else {
        const float* lptr = static_cast<const float*>(logits_f32_buf.contents);
        for (std::uint32_t s = 0u; s < sb; ++s) {
          const float* row = lptr + std::size_t(so + s) * vocab_size;
          std::uint32_t best = 0u; float best_v = row[0];
          for (std::uint32_t v = 1u; v < vocab_size; ++v) if (row[v] > best_v) { best_v = row[v]; best = v; }
          out.draft_ids.push_back(best);
        }
      }
      out_cursor += kb;
    }
    return out;
  }
}

}  // namespace oxil::metal
