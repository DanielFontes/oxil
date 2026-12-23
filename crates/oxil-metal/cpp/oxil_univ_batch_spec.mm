#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"
#include "oxil_qgemm_a9_reg.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace oxil::metal {

namespace {

constexpr std::uint32_t kUnivMaxBatchSpecRows = 64u;

inline BufRef slice_ref(const BufRef& base, std::uint64_t byte_off, std::uint64_t byte_len) noexcept {
  return BufRef{base.mtl_buf, base.offset + byte_off, byte_len};
}

struct UnivSpecEmbedP { std::uint32_t M, H, bits, gs, is_f16, weightless_norm; float eps, embed_scale; };
struct UnivSpecRmsP {
  std::uint32_t M, H; float eps;
  std::uint32_t zero_centered, weightless, is_f16, has_residual, skip_norm, emit_prescale, pad0, pad1, pad2;
};
struct UnivSpecPostPreP {
  std::uint32_t M, H; float post_eps, next_eps;
  std::uint32_t post_zc, post_f16, has_post_norm, next_zc, next_f16, has_next_norm, emit_prescale, pad0;
};
struct UnivSpecElemP { std::uint32_t rows, cols, mode, emit_prescale; };
struct UnivSpecTapCopyP { std::uint32_t M, H, n_taps, tap_idx; };

id<MTLBuffer> ensure_spec_u32_buf(__strong id<MTLBuffer>& slot, const std::uint32_t* data, std::size_t n, bool& grew) {
  if (n == 0u || data == nullptr) return nil;
  const std::size_t bytes = n * sizeof(std::uint32_t);
  if (slot == nil || slot.length < bytes) {
    slot = [OxilContext::instance().device()
        newBufferWithLength:((bytes + 4095u) & ~std::size_t(4095u))
                    options:MTLResourceStorageModeShared];
    if (slot == nil) throw std::runtime_error("oxil-metal univ: failed to alloc batch_spec upload buffer");
    grew = true;
  }
  std::memcpy(slot.contents, data, bytes);
  return slot;
}

}  // namespace

void UnivEngineImpl::run_batch_spec_verify(
    UnivSessionSlot* const* bslots,
    const UnivBatchSpecLaneDesc* lanes,
    std::uint32_t B,
    const std::uint32_t* tokens,
    const std::int8_t* parents,
    std::uint32_t M_tot,
    bool capture_taps,
    const UnivSampleCfg& sample_cfg) {
  @autoreleasepool {
    if (B == 0u || B > kUnivMaxBatchSlots || M_tot == 0u || M_tot > kUnivMaxBatchSpecRows) {
      throw std::runtime_error("oxil-metal univ: invalid run_batch_spec_verify dimensions");
    }
    drain_draft_ahead_locked();
    dflash.batch_taps_valid = false;

    const std::uint32_t gqa = std::max(1u, num_heads / std::max(1u, num_kv_heads));
    const bool cap_taps = capture_taps && dflash.enabled;

    bool lane_tree[kUnivMaxBatchSlots] = {};
    std::uint32_t lane_depth[kUnivMaxBatchSlots][2] = {};
    std::uint32_t lane_mask[kUnivMaxBatchSlots][8] = {};
    std::uint32_t lane_pos_base[kUnivMaxBatchSlots] = {};
    std::uint32_t max_splits = 1u;

    for (std::uint32_t r = 0u; r < B; ++r) {
      auto& sl = *bslots[r];
      const std::uint32_t lb = lanes[r].len;
      lane_pos_base[r] = sl.kv_pos;
      ensure_slot_kv_capacity(sl, sl.kv_pos + lb);
      if (parents != nullptr && lb > 1u) {
        lane_tree[r] = pack_univ_tree(parents + lanes[r].row_off, lb, lane_depth[r], lane_mask[r]);
      }
      const bool use_mma = (head_dim <= 128u && lb * gqa >= 8u && psos.attn_mma != nil);
      for (const auto& ly : layers) {
        const std::uint32_t span = ly.is_sliding
            ? std::min(sl.kv_pos + lb, ly.sliding_window) : (sl.kv_pos + lb);
        max_splits = std::max(max_splits, univ_choose_attn_splits(lb, num_heads, num_kv_heads, span, use_mma ? 2u : 0u));
      }
    }
    if (max_splits > 1u) max_splits = std::max(max_splits, 4u);

    ensure_tok_buf(M_tot);
    ensure_attn_partials(M_tot, max_splits);
    ensure_logits_buf(M_tot);
    if (cap_taps) ensure_tap_buf(M_tot);
    std::memcpy(tok_ids_buf.contents, tokens, std::size_t(M_tot) * sizeof(std::uint32_t));

    arena->reset_scratch();
    const std::uint64_t H = hidden_size, I = intermediate_size;
    const std::uint64_t q_dim = std::uint64_t(num_heads) * head_dim;
    const std::uint64_t kv_dim = std::uint64_t(num_kv_heads) * head_dim;
    const std::uint64_t q_row_b = q_dim * 2ULL, kv_row_b = kv_dim * 2ULL;

    const BufRef hidden_a = arena->alloc_scratch(std::uint64_t(M_tot) * H * 2ULL);
    const BufRef hidden_b = arena->alloc_scratch(std::uint64_t(M_tot) * H * 2ULL);
    const BufRef x_norm = arena->alloc_scratch(std::uint64_t(M_tot) * H * 2ULL);
    const BufRef q_buf = arena->alloc_scratch(std::uint64_t(M_tot) * q_row_b);
    const BufRef k_buf = arena->alloc_scratch(std::uint64_t(M_tot) * kv_row_b);
    const BufRef v_buf = arena->alloc_scratch(std::uint64_t(M_tot) * kv_row_b);
    const BufRef attn_out = arena->alloc_scratch(std::uint64_t(M_tot) * q_row_b);
    const BufRef attn_gate = arena->alloc_scratch(std::uint64_t(M_tot) * q_row_b);
    const BufRef proj_out = arena->alloc_scratch(std::uint64_t(M_tot) * H * 2ULL);
    const BufRef mlp_gate = arena->alloc_scratch(std::uint64_t(M_tot) * I * 2ULL);
    const BufRef mlp_up = arena->alloc_scratch(std::uint64_t(M_tot) * I * 2ULL);
    const BufRef tok_ref = OxilArena::wrap(tok_ids_buf, 0u, std::uint64_t(M_tot) * 4ULL);

    const bool has_bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
    const bool use_shared_prescale = !has_bf16_hw && (M_tot > 2u);
    const bool use_a9_t16 = qgemm_wants_a9_table16(M_tot) && (H % 64u) == 0u && (q_dim % 64u) == 0u && (I % 64u) == 0u;
    const std::uint32_t emit_pre_mode = use_a9_t16 ? 2u : (use_shared_prescale ? 1u : 0u);
    const std::uint32_t m_pad = (M_tot + 7u) & ~7u;
    const std::uint32_t dispatch_m = (emit_pre_mode != 0u) ? m_pad : M_tot;
    BufRef x_mma = x_norm, x_unscale = x_norm;
    if (emit_pre_mode != 0u) {
      const std::uint64_t max_k = std::max(H, std::max(q_dim, I));
      x_mma = arena->alloc_scratch(static_cast<std::uint64_t>(m_pad) * max_k * 2ULL);
      x_unscale = arena->alloc_scratch(use_a9_t16 ? oxil_sums32_bytes(M_tot, static_cast<std::uint32_t>(max_k))
                                                  : (static_cast<std::uint64_t>(m_pad) * 4ULL));
    }
    const BufRef* px_ptr = (emit_pre_mode != 0u) ? &x_mma : nullptr;
    const BufRef* pu_ptr = (emit_pre_mode != 0u) ? &x_unscale : nullptr;

    const std::size_t row_po_b = std::size_t(num_heads) * attn_partial_cap_splits * head_dim * 4u;
    const std::size_t row_ml_b = std::size_t(num_heads) * attn_partial_cap_splits * 4u;

    struct StreamGuard { OxilCommandStream* s; bool armed = true; ~StreamGuard() { if (armed && s) s->abort(); } }
        guard{stream.get()};
    stream->begin();
    attach_residency_slots(bslots, B, cap_taps);

    // 1. Batched embeddings [M_tot, H] + layer 0 input norm.
    {
      UnivSpecEmbedP ep{M_tot, hidden_size, embed_tokens.bits, embed_tokens.gs,
                        embed_tokens.is_f16 ? 1u : 0u, norm_embed_weightless ? 1u : 0u, rms_norm_eps, embed_scale};
      stream->set_pipeline(psos.embed);
      stream->set_buffer(tok_ref, 0); stream->set_buffer(embed_tokens.w, 1);
      stream->set_buffer(embed_tokens.bits > 0u ? embed_tokens.s : embed_tokens.w, 2);
      stream->set_buffer(embed_tokens.bits > 0u ? embed_tokens.b : embed_tokens.w, 3);
      stream->set_buffer(hidden_a, 4); stream->set_bytes(&ep, sizeof(ep), 5);
      stream->dispatch(MTLSizeMake(1, M_tot, 1), MTLSizeMake(256, 1, 1));
      stream->barrier();
    }

    BufRef cur_h = hidden_a, tmp_h = hidden_b;
    const std::uint32_t zc = layer_norms_zero_centered ? 1u : 0u;
    if (num_layers > 0u) {
      const auto& ly0 = layers[0];
      UnivSpecRmsP rp{M_tot, hidden_size, rms_norm_eps, zc, 0u, ly0.input_norm.is_f16 ? 1u : 0u,
                      0u, 0u, emit_pre_mode, 0u, 0u, 0u};
      stream->set_pipeline(psos.rmsnorm);
      stream->set_buffer(cur_h, 0); stream->set_buffer(ly0.input_norm.buf, 1);
      stream->set_buffer(cur_h, 2); stream->set_buffer(x_norm, 3);
      stream->set_buffer(x_mma, 4); stream->set_buffer(x_unscale, 5); stream->set_bytes(&rp, sizeof(rp), 6);
      stream->dispatch(MTLSizeMake(1, dispatch_m, 1), MTLSizeMake(256, 1, 1));
      stream->barrier();
    }

    std::uint32_t row_splits[kUnivMaxBatchSlots];
    for (std::uint32_t li = 0u; li < num_layers; ++li) {
      const auto& ly = layers[li];
      const std::uint32_t lkv_mode = this->layer_kv_mode(ly);

      if (!use_a9_t16 && M_tot >= 3u && M_tot <= 16u) {
        encode_univ_qkvg_multi4(*stream, *arena, x_norm, ly, q_buf, k_buf, v_buf, attn_gate, M_tot, px_ptr, pu_ptr);
      } else {
        encode_univ_linear(*stream, *arena, x_norm, ly.q_proj, q_buf, M_tot, px_ptr, pu_ptr);
        encode_univ_linear(*stream, *arena, x_norm, ly.k_proj, k_buf, M_tot, px_ptr, pu_ptr);
        encode_univ_linear(*stream, *arena, x_norm, ly.v_proj, v_buf, M_tot, px_ptr, pu_ptr);
        if (ly.attn_gate_proj.present) encode_univ_linear(*stream, *arena, x_norm, ly.attn_gate_proj, attn_gate, M_tot, px_ptr, pu_ptr);
      }
      stream->barrier();

      // Wave 1: concurrent per-lane QK-norm + RoPE + KV write (reusing `univ_qk_prep_and_kv_write` tree support!).
      {
        const float neg_log2_step = ly.has_rope
            ? static_cast<float>(-2.0 * std::log2(static_cast<double>(ly.rope_theta)) / double(head_dim)) : 0.0f;
        const std::uint32_t layer_qk_mode =
            (qk_norm_mode == 1u) ? 1u : ((ly.q_norm.present && ly.k_norm.present) ? qk_norm_mode : 0u);
        stream->set_pipeline(psos.qk_prep);
        for (std::uint32_t r = 0u; r < B; ++r) {
          const auto& sl = *bslots[r]; const auto& kv = sl.kv_caches[li];
          const std::uint32_t lb = lanes[r].len, ro = lanes[r].row_off;
          UnivQkPrepParamsHost qp{
              lb, num_heads, num_kv_heads, head_dim, lane_pos_base[r], kv.cap,
              ly.is_sliding ? 1u : 0u, ly.has_rope ? 1u : 0u, neg_log2_step, rms_norm_eps, qk_scale_factor,
              layer_qk_mode, ly.q_norm.is_f16 ? 1u : 0u, lkv_mode, 0u, 0u,
              0u, lane_tree[r] ? 1u : 0u, {lane_depth[r][0], lane_depth[r][1]}};
          const BufRef qr = slice_ref(q_buf, ro * q_row_b, lb * q_row_b);
          const BufRef kr = slice_ref(k_buf, ro * kv_row_b, lb * kv_row_b);
          const BufRef vr = slice_ref(v_buf, ro * kv_row_b, lb * kv_row_b);
          stream->set_buffer(qr, 0); stream->set_buffer(kr, 1); stream->set_buffer(vr, 2);
          stream->set_buffer(ly.q_norm.present ? ly.q_norm.buf : qr, 3);
          stream->set_buffer(ly.k_norm.present ? ly.k_norm.buf : kr, 4);
          stream->set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 5);
          stream->set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 6);
          stream->set_bytes(&qp, sizeof(qp), 7); stream->set_buffer(qr, 8);
          stream->dispatch(MTLSizeMake(1, num_heads + 2u * num_kv_heads, lb), MTLSizeMake(32, 1, 1));
        }
        stream->barrier();
      }

      // Wave 2: concurrent per-lane FlashAttention (`univ_flash_attn_mma` or `univ_flash_attn_split` + tree mask!).
      const bool fuse_attn_gate = ly.attn_gate_proj.present && (has_bf16_hw || M_tot <= 2u) && (emit_pre_mode == 0u);
      {
        bool any_split = false;
        for (std::uint32_t r = 0u; r < B; ++r) {
          const auto& sl = *bslots[r]; const auto& kv = sl.kv_caches[li];
          const std::uint32_t lb = lanes[r].len, ro = lanes[r].row_off;
          const std::uint32_t span = ly.is_sliding
              ? std::min(lane_pos_base[r] + lb, ly.sliding_window) : (lane_pos_base[r] + lb);
          const bool use_mma = (head_dim <= 128u && lb * gqa >= 8u && psos.attn_mma != nil);
          const std::uint32_t sp = univ_choose_attn_splits(lb, num_heads, num_kv_heads, span, use_mma ? 2u : 0u);
          row_splits[r] = sp;
          if (sp > 1u) any_split = true;
          UnivAttnParamsHost ap{};
          ap.M = lb; ap.n_q = num_heads; ap.n_kv = num_kv_heads; ap.head_dim = head_dim;
          ap.pos_base = lane_pos_base[r]; ap.kv_cap = kv.cap;
          ap.sliding_window = ly.is_sliding ? ly.sliding_window : 0u;
          ap.is_sliding = ly.is_sliding ? 1u : 0u; ap.kv_mode = lkv_mode;
          ap.num_splits = sp; ap.attn_scale = attn_scale; ap.has_attn_gate = fuse_attn_gate ? 1u : 0u;
          ap.tree_active = lane_tree[r] ? 1u : 0u;
          ap.depth_packed[0] = lane_depth[r][0]; ap.depth_packed[1] = lane_depth[r][1];
          for (int i = 0; i < 8; ++i) ap.tree_mask_packed[i] = lane_mask[r][i];
          const BufRef qr = slice_ref(q_buf, ro * q_row_b, lb * q_row_b);
          const BufRef aor = slice_ref(attn_out, ro * q_row_b, lb * q_row_b);
          const BufRef agr = ly.attn_gate_proj.present ? slice_ref(attn_gate, ro * q_row_b, lb * q_row_b) : aor;
          const BufRef po = (sp > 1u) ? OxilArena::wrap(attn_partial_out, ro * row_po_b, lb * row_po_b) : aor;
          const BufRef pm = (sp > 1u) ? OxilArena::wrap(attn_partial_m, ro * row_ml_b, lb * row_ml_b) : aor;
          const BufRef pl = (sp > 1u) ? OxilArena::wrap(attn_partial_l, ro * row_ml_b, lb * row_ml_b) : aor;
          stream->set_pipeline(use_mma ? psos.attn_mma : psos.attn_split);
          stream->set_buffer(qr, 0);
          stream->set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 1);
          stream->set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 2);
          stream->set_buffer(aor, 3); stream->set_buffer(po, 4); stream->set_buffer(pm, 5); stream->set_buffer(pl, 6);
          stream->set_bytes(&ap, sizeof(ap), 7); stream->set_buffer(agr, 8);
          if (use_mma) stream->dispatch(MTLSizeMake(sp, (lb * gqa + 15u) / 16u, num_kv_heads), MTLSizeMake(128, 1, 1));
          else stream->dispatch(MTLSizeMake(sp, num_heads, lb), MTLSizeMake(128, 1, 1));
        }
        stream->barrier();
        if (any_split) {
          stream->set_pipeline(psos.attn_reduce);
          for (std::uint32_t r = 0u; r < B; ++r) {
            const std::uint32_t sp = row_splits[r];
            if (sp <= 1u) continue;
            const auto& sl = *bslots[r]; const auto& kv = sl.kv_caches[li];
            const std::uint32_t lb = lanes[r].len, ro = lanes[r].row_off;
            UnivAttnParamsHost ap{};
            ap.M = lb; ap.n_q = num_heads; ap.n_kv = num_kv_heads; ap.head_dim = head_dim;
            ap.pos_base = lane_pos_base[r]; ap.kv_cap = kv.cap;
            ap.sliding_window = ly.is_sliding ? ly.sliding_window : 0u;
            ap.is_sliding = ly.is_sliding ? 1u : 0u; ap.kv_mode = lkv_mode;
            ap.num_splits = sp; ap.attn_scale = attn_scale; ap.has_attn_gate = fuse_attn_gate ? 1u : 0u;
            const BufRef aor = slice_ref(attn_out, ro * q_row_b, lb * q_row_b);
            const BufRef agr = ly.attn_gate_proj.present ? slice_ref(attn_gate, ro * q_row_b, lb * q_row_b) : aor;
            stream->set_buffer(OxilArena::wrap(attn_partial_out, ro * row_po_b, lb * row_po_b), 0);
            stream->set_buffer(OxilArena::wrap(attn_partial_m, ro * row_ml_b, lb * row_ml_b), 1);
            stream->set_buffer(OxilArena::wrap(attn_partial_l, ro * row_ml_b, lb * row_ml_b), 2);
            stream->set_buffer(aor, 3); stream->set_bytes(&ap, sizeof(ap), 4); stream->set_buffer(agr, 5);
            stream->dispatch(MTLSizeMake(1, num_heads, lb), MTLSizeMake(128, 1, 1));
          }
          stream->barrier();
        }
      }

      if (ly.attn_gate_proj.present && !fuse_attn_gate) {
        const std::uint32_t q_cols = num_heads * head_dim;
        UnivSpecElemP gp{M_tot, q_cols, 0u, emit_pre_mode};
        stream->set_pipeline(psos.gated_elem);
        stream->set_buffer(attn_out, 0); stream->set_buffer(attn_gate, 1); stream->set_buffer(attn_out, 2);
        stream->set_buffer(x_mma, 3); stream->set_buffer(x_unscale, 4); stream->set_bytes(&gp, sizeof(gp), 5);
        stream->dispatch(emit_pre_mode != 0u ? MTLSizeMake(1, dispatch_m, 1) : MTLSizeMake((q_cols + 255u) / 256u, M_tot, 1),
                         MTLSizeMake(256, 1, 1));
        stream->barrier();
      } else if (emit_pre_mode == 2u) {
        encode_table16_x(*stream, attn_out, x_mma, x_unscale, M_tot, static_cast<std::uint32_t>(q_dim), false);
        stream->barrier();
      } else if (emit_pre_mode == 1u) {
        encode_prescale_x(*stream, attn_out, x_mma, x_unscale, M_tot, static_cast<std::uint32_t>(q_dim), false);
        stream->barrier();
      }

      encode_univ_linear(*stream, *arena, attn_out, ly.o_proj, proj_out, M_tot, px_ptr, pu_ptr);
      stream->barrier();
      {
        UnivSpecPostPreP pp{M_tot, hidden_size, post_norm_eps, rms_norm_eps,
                            zc, ly.post_attn_norm.is_f16 ? 1u : 0u, ly.post_attn_norm.present ? 1u : 0u,
                            zc, ly.pre_ffn_norm.is_f16 ? 1u : 0u, 1u, emit_pre_mode, 0u};
        stream->set_pipeline(psos.post_res_prenorm);
        stream->set_buffer(proj_out, 0); stream->set_buffer(ly.post_attn_norm.present ? ly.post_attn_norm.buf : proj_out, 1);
        stream->set_buffer(cur_h, 2); stream->set_buffer(tmp_h, 3);
        stream->set_buffer(ly.pre_ffn_norm.buf, 4); stream->set_buffer(x_norm, 5);
        stream->set_buffer(x_mma, 6); stream->set_buffer(x_unscale, 7); stream->set_bytes(&pp, sizeof(pp), 8);
        stream->dispatch(MTLSizeMake(1, dispatch_m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      std::swap(cur_h, tmp_h);

      const std::uint32_t f_flags = (ly.gate_proj.is_f16 ? 2u : 0u) | (use_gelu_tanh ? 8u : 0u);
      const bool fused_mlp = ly.gate_proj.bits > 0u &&
          ly.gate_proj.bits == ly.up_proj.bits && ly.gate_proj.gs == ly.up_proj.gs &&
          ly.gate_proj.is_f16 == ly.up_proj.is_f16 &&
          encode_qgemm_swiglu_auto(
              *stream, *arena, x_norm, ly.gate_proj.w, ly.gate_proj.s, ly.gate_proj.b,
              ly.up_proj.w, ly.up_proj.s, ly.up_proj.b, mlp_gate, M_tot, intermediate_size, hidden_size,
              ly.gate_proj.bits, ly.gate_proj.gs, f_flags, px_ptr, pu_ptr);
      if (fused_mlp) {
        stream->barrier();
        if (emit_pre_mode == 2u) { encode_table16_x(*stream, mlp_gate, x_mma, x_unscale, M_tot, intermediate_size, false); stream->barrier(); }
        else if (emit_pre_mode == 1u) { encode_prescale_x(*stream, mlp_gate, x_mma, x_unscale, M_tot, intermediate_size, false); stream->barrier(); }
      } else {
        encode_univ_linear(*stream, *arena, x_norm, ly.gate_proj, mlp_gate, M_tot, px_ptr, pu_ptr);
        encode_univ_linear(*stream, *arena, x_norm, ly.up_proj, mlp_up, M_tot, px_ptr, pu_ptr);
        stream->barrier();
        UnivSpecElemP ap{M_tot, intermediate_size, use_gelu_tanh ? 2u : 1u, emit_pre_mode};
        stream->set_pipeline(psos.gated_elem);
        stream->set_buffer(mlp_gate, 0); stream->set_buffer(mlp_up, 1); stream->set_buffer(mlp_gate, 2);
        stream->set_buffer(x_mma, 3); stream->set_buffer(x_unscale, 4); stream->set_bytes(&ap, sizeof(ap), 5);
        stream->dispatch(emit_pre_mode != 0u ? MTLSizeMake(1, dispatch_m, 1) : MTLSizeMake((intermediate_size + 255u) / 256u, M_tot, 1),
                         MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      encode_univ_linear(*stream, *arena, mlp_gate, ly.down_proj, proj_out, M_tot, px_ptr, pu_ptr);
      stream->barrier();
      {
        const bool has_next_ly = (li + 1u < num_layers);
        const UnivGpuNorm& next_n = has_next_ly ? layers[li + 1u].input_norm : final_norm;
        const std::uint32_t next_zc = has_next_ly ? zc : (final_norm_zero_centered ? 1u : 0u);
        UnivSpecPostPreP pp{M_tot, hidden_size, post_norm_eps, rms_norm_eps,
                            zc, ly.post_ffn_norm.is_f16 ? 1u : 0u, ly.post_ffn_norm.present ? 1u : 0u,
                            next_zc, next_n.is_f16 ? 1u : 0u, 1u, emit_pre_mode, 0u};
        stream->set_pipeline(psos.post_res_prenorm);
        stream->set_buffer(proj_out, 0); stream->set_buffer(ly.post_ffn_norm.present ? ly.post_ffn_norm.buf : proj_out, 1);
        stream->set_buffer(cur_h, 2); stream->set_buffer(tmp_h, 3);
        stream->set_buffer(next_n.buf, 4); stream->set_buffer(x_norm, 5);
        stream->set_buffer(x_mma, 6); stream->set_buffer(x_unscale, 7); stream->set_bytes(&pp, sizeof(pp), 8);
        stream->dispatch(MTLSizeMake(1, dispatch_m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      std::swap(cur_h, tmp_h);

      if (cap_taps) {
        for (std::uint32_t ti = 0u; ti < dflash.target_layer_ids.size(); ++ti) {
          if (dflash.target_layer_ids[ti] == li) {
            UnivSpecTapCopyP tp{M_tot, hidden_size, static_cast<std::uint32_t>(dflash.target_layer_ids.size()), ti};
            stream->set_pipeline(psos.tap_copy);
            stream->set_buffer(cur_h, 0); stream->set_buffer(OxilArena::wrap(dflash.tap_buf, 0, dflash.tap_buf.length), 1);
            stream->set_bytes(&tp, sizeof(tp), 2);
            stream->dispatch(MTLSizeMake(1, M_tot, 1), MTLSizeMake(256, 1, 1));
            break;
          }
        }
      }
    }

    // 3. Shared lm_head -> zero-readback GPU exact sampling + Leviathan verify!
    const BufRef l_bf = OxilArena::wrap(logits_bf16_buf, 0, std::uint64_t(M_tot) * vocab_size * 2ULL);
    encode_univ_linear(*stream, *arena, x_norm, lm_head, l_bf, M_tot, px_ptr, pu_ptr);
    stream->barrier();
    arena->reset_scratch();
    GpuSampleInputs gs_in{
        l_bf, M_tot, vocab_size, vocab_size, kGpuSampleDtypeBf16, output_multiplier, final_logit_softcap,
        sample_cfg.rows, sample_cfg.penalty_words, sample_cfg.penalty_stride,
        tokens, M_tot, sample_cfg.constraint_mask, sample_cfg.mask_words_per_row};
    GpuSampleOutputs gs_out{
        arena->shared_ref(0u, std::uint64_t(M_tot) * 4ULL),
        arena->shared_ref(256u, std::uint64_t(M_tot) * 4ULL)};
    (void)encode_gpu_sampling(*stream, *arena, 512u, gs_in, gs_out);

    stream->commit_and_wait();
    guard.armed = false;

    dflash.batch_taps_valid = true;
    dflash.batch_tap_B = B;
    for (std::uint32_t r = 0u; r < B; ++r) {
      dflash.batch_tap_slot_id[r] = lanes[r].slot_id;
      dflash.batch_tap_row_off[r] = lanes[r].row_off;
      dflash.batch_tap_lens[r] = lanes[r].len;
      dflash.batch_tap_pos_base[r] = lane_pos_base[r];
      if (lanes[r].len == 1u) {
        bslots[r]->kv_pos = lane_pos_base[r] + 1u;
        bslots[r]->vocab_win.observe(tokens[lanes[r].row_off]);
      }
    }

    const auto* toks = static_cast<const std::uint32_t*>(arena->shared_ptr(0u));
    const auto* accs = static_cast<const std::uint32_t*>(arena->shared_ptr(256u));
    sample_cfg.out->tokens.clear(); sample_cfg.out->accepted.clear();
    sample_cfg.out->tokens.reserve(M_tot); sample_cfg.out->accepted.reserve(M_tot);
    for (std::uint32_t i = 0u; i < M_tot; ++i) {
      sample_cfg.out->tokens.push_back(toks[i]); sample_cfg.out->accepted.push_back(accs[i]);
    }
  }
}

UnivSampleOut oxil_metal_univ_forward_batch_spec(
    std::uint64_t handle, rust::Slice<const UnivBatchSpecLaneDesc> lanes,
    rust::Slice<const std::uint32_t> tokens, rust::Slice<const std::int8_t> parents,
    rust::Slice<const UnivSampleRowDesc> rows, rust::Slice<const std::uint32_t> penalty_words,
    std::uint32_t penalty_stride, rust::Slice<const std::uint32_t> constraint_mask,
    std::uint32_t mask_words_per_row, bool capture_taps) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t B = static_cast<std::uint32_t>(lanes.size());
  const std::uint32_t M_tot = static_cast<std::uint32_t>(tokens.size());
  if (B == 0u || B > kUnivMaxBatchSlots || M_tot == 0u || M_tot > kUnivMaxBatchSpecRows ||
      rows.size() != M_tot || (!parents.empty() && parents.size() != M_tot)) {
    throw std::runtime_error("oxil-metal univ: forward_batch_spec invalid dimensions");
  }
  UnivSessionSlot* bslots[kUnivMaxBatchSlots];
  std::uint32_t cursor = 0u;
  for (std::uint32_t r = 0u; r < B; ++r) {
    if (lanes[r].len == 0u || lanes[r].len > 16u || lanes[r].row_off != cursor || cursor + lanes[r].len > M_tot) {
      throw std::runtime_error("oxil-metal univ: forward_batch_spec invalid lane offsets");
    }
    for (std::uint32_t p = 0u; p < r; ++p) {
      if (lanes[p].slot_id == lanes[r].slot_id) throw std::runtime_error("oxil-metal univ: duplicate slot_id");
    }
    bslots[r] = &eng.require_slot(lanes[r].slot_id);
    cursor += lanes[r].len;
  }
  if (cursor != M_tot) throw std::runtime_error("oxil-metal univ: forward_batch_spec lane sum mismatch");

  GpuSampleRowDesc host_rows[kUnivMaxBatchSpecRows] = {};
  for (std::uint32_t i = 0u; i < M_tot; ++i) {
    const auto& s = rows[i]; auto& d = host_rows[i];
    d.temperature = s.temperature; d.top_p = s.top_p; d.min_p = s.min_p; d.top_k = s.top_k;
    d.repetition_penalty = s.repetition_penalty; d.frequency_penalty = s.frequency_penalty;
    d.presence_penalty = s.presence_penalty; d.u_draw = s.u_draw; d.u_accept = s.u_accept;
    d.draft_child_id = s.draft_child_id; d.row_flags = s.row_flags; d.lane_id = s.lane_id;
    d.lane_row_first = s.lane_row_first; d.ancestors_mask = s.ancestors_mask; d.mask_row_idx = s.mask_row_idx;
    for (int e = 0; e < 4; ++e) d.exclude_eos[e] = s.exclude_eos[e];
  }
  bool grew = false;
  id<MTLBuffer> pen_b = ensure_spec_u32_buf(eng.sample_pen_buf, penalty_words.data(), penalty_words.size(), grew);
  id<MTLBuffer> msk_b = ensure_spec_u32_buf(eng.sample_mask_buf, constraint_mask.data(), constraint_mask.size(), grew);
  if (grew) eng.res_cache.clear();
  UnivSampleOut out{};
  UnivSampleCfg cfg{
      host_rows, M_tot,
      pen_b ? OxilArena::wrap(pen_b, 0u, pen_b.length) : BufRef{}, pen_b ? penalty_stride : 0u,
      msk_b ? OxilArena::wrap(msk_b, 0u, msk_b.length) : BufRef{}, msk_b ? mask_words_per_row : 0u,
      &out};
  eng.run_batch_spec_verify(
      bslots, lanes.data(), B, tokens.data(), parents.empty() ? nullptr : parents.data(), M_tot, capture_taps, cfg);
  return out;
}

UnivBatchDFlashOut oxil_metal_univ_dflash_batch_commit_draft(
    std::uint64_t handle, rust::Slice<const UnivBatchDFlashLaneDesc> lanes) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  return eng.run_batch_dflash_commit_and_draft(lanes.data(), static_cast<std::uint32_t>(lanes.size()));
}

}  // namespace oxil::metal
