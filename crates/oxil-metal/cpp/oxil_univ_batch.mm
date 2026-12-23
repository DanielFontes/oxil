#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"
#include "oxil_univ_fusion.hpp"
#include "oxil_attn_nax.hpp"
#include "oxil_qgemm_a9_reg.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace oxil::metal {

namespace {

inline std::size_t align256_u(std::size_t n) { return (n + 255u) & ~std::size_t(255u); }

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
  std::uint32_t next_zc, next_f16, has_next_norm, emit_prescale, pad0;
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

id<MTLBuffer> ensure_batch_u32_buf(
    __strong id<MTLBuffer>& slot, const std::uint32_t* data, std::size_t n, bool& grew) {
  if (n == 0u || data == nullptr) return nil;
  const std::size_t bytes = n * sizeof(std::uint32_t);
  if (slot == nil || slot.length < bytes) {
    slot = [OxilContext::instance().device()
        newBufferWithLength:((bytes + 4095u) & ~std::size_t(4095u))
                    options:MTLResourceStorageModeShared];
    if (slot == nil) throw std::runtime_error("oxil-metal univ: failed to alloc batch sample buffer");
    grew = true;
  }
  std::memcpy(slot.contents, data, bytes);
  return slot;
}

}  // namespace

void UnivEngineImpl::run_batch_forward(
    UnivSessionSlot* const* bslots,
    const std::uint32_t* tokens,
    std::uint32_t B,
    bool return_logits,
    float* out_logits,
    std::uint32_t* out_argmax,
    const UnivSampleCfg* sample_cfg) {
  @autoreleasepool {
    if (B == 0u || B > kUnivMaxBatchSlots) {
      throw std::runtime_error("oxil-metal univ: invalid batch size");
    }
    const bool want_sample = (sample_cfg != nullptr);
    drain_draft_ahead_locked();
    dflash.batch_taps_valid = false;

    const std::uint32_t gqa = std::max(1u, num_heads / std::max(1u, num_kv_heads));
    const bool use_indirect_attn = (head_dim == 128u && gqa >= 2u);
    const std::uint32_t gpu_cores =
        std::max<std::uint32_t>(OxilContext::instance().caps().gpu_cores, 8u);
    const std::uint32_t ind_cap_total = std::min<std::uint32_t>(
        kOxilAttnMaxTotalSplits, std::max<std::uint32_t>(B * 8u, 256u));

    std::uint32_t max_splits = 1u;
    for (std::uint32_t r = 0u; r < B; ++r) {
      auto& sl = *bslots[r];
      ensure_slot_kv_capacity(sl, sl.kv_pos + 1u);
      if (!use_indirect_attn) {
        for (const auto& ly : layers) {
          const std::uint32_t span = ly.is_sliding
              ? std::min(sl.kv_pos + 1u, ly.sliding_window) : (sl.kv_pos + 1u);
          max_splits = std::max(max_splits, univ_choose_attn_splits(1u, num_heads, num_kv_heads, span, 0u));
        }
      }
    }
    ensure_tok_buf(B);
    const std::size_t lane_layer_stride = align256_u(std::size_t(B) * sizeof(OxilAttnLaneDesc));
    if (use_indirect_attn) {
      ensure_attn_partials(1u, ind_cap_total, /*flat_target=*/true);
      ensure_batch_lanes_buf(std::size_t(num_layers) * lane_layer_stride);
    } else {
      ensure_attn_partials(B, max_splits);
    }
    if (want_sample || return_logits || lm_head.bits == 0u) ensure_logits_buf(B);

    std::memcpy(tok_ids_buf.contents, tokens, std::size_t(B) * sizeof(std::uint32_t));

    // Pre-populate per-layer ragged lane descriptors into shared `batch_lanes_buf`!
    if (use_indirect_attn) {
      auto* base_p = static_cast<char*>(batch_lanes_buf.contents);
      for (std::uint32_t li = 0u; li < num_layers; ++li) {
        const auto& ly = layers[li];
        const std::uint32_t lkv_mode = this->layer_kv_mode(ly);
        auto* lds = reinterpret_cast<OxilAttnLaneDesc*>(base_p + std::size_t(li) * lane_layer_stride);
        for (std::uint32_t r = 0u; r < B; ++r) {
          const auto& sl = *bslots[r];
          const auto& kv = sl.kv_caches[li];
          OxilAttnLaneDesc ld{};
          ld.k_cache_gpu = static_cast<std::uint64_t>(kv.k_buf.gpuAddress);
          ld.v_cache_gpu = static_cast<std::uint64_t>(kv.v_buf.gpuAddress);
          ld.q_row = r;
          ld.kv_len = sl.kv_pos + 1u;
          ld.kv_cap = kv.cap;
          ld.sliding_window = ly.is_sliding ? ly.sliding_window : 0u;
          ld.is_sliding = ly.is_sliding ? 1u : 0u;
          ld.kv_mode = lkv_mode;
          lds[r] = ld;
        }
      }
    }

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
    const BufRef plan_buf = use_indirect_attn
        ? arena->alloc_scratch(sizeof(OxilAttnSplitsPlan)) : BufRef{};
    const BufRef tok_ref = OxilArena::wrap(tok_ids_buf, 0u, std::uint64_t(B) * 4ULL);
    const BufRef argmax_shared = arena->shared_ref(0u, std::uint64_t(B) * 4ULL);

    const bool has_bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
    const bool use_shared_prescale = !has_bf16_hw && (B > 2u);
    const bool use_a9_t16 = qgemm_wants_a9_table16(B) && (H % 64u) == 0u && (q_dim % 64u) == 0u && (I % 64u) == 0u;
    const std::uint32_t emit_pre_mode = use_a9_t16 ? 2u : (use_shared_prescale ? 1u : 0u);
    const std::uint32_t m_pad = (B + 7u) & ~7u;
    const std::uint32_t dispatch_m = (emit_pre_mode != 0u) ? m_pad : B;
    BufRef x_mma = x_norm, x_unscale = x_norm;
    if (emit_pre_mode != 0u) {
      const std::uint64_t max_k = std::max(H, std::max(q_dim, I));
      x_mma = arena->alloc_scratch(static_cast<std::uint64_t>(m_pad) * max_k * 2ULL);
      x_unscale = arena->alloc_scratch(use_a9_t16 ? oxil_sums32_bytes(B, static_cast<std::uint32_t>(max_k))
                                                  : (static_cast<std::uint64_t>(m_pad) * 4ULL));
    }
    const BufRef* px_ptr = (emit_pre_mode != 0u) ? &x_mma : nullptr;
    const BufRef* pu_ptr = (emit_pre_mode != 0u) ? &x_unscale : nullptr;

    const std::size_t row_po_b =
        align256_u(std::size_t(num_heads) * attn_partial_cap_splits * head_dim * 4u);
    const std::size_t row_ml_b = align256_u(std::size_t(num_heads) * attn_partial_cap_splits * 4u);

    struct StreamGuard {
      OxilCommandStream* s; bool armed = true;
      ~StreamGuard() { if (armed && s) s->abort(); }
    } guard{stream.get()};

    stream->begin();
    attach_residency_slots(bslots, B, false);

    // 1. Batched embeddings [B, H].
    {
      UnivBatchEmbedParamsHost ep{
          B, hidden_size, embed_tokens.bits, embed_tokens.gs,
          embed_tokens.is_f16 ? 1u : 0u, norm_embed_weightless ? 1u : 0u, rms_norm_eps, embed_scale};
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

    BufRef cur_h = hidden_a, tmp_h = hidden_b;
    const std::uint32_t zc = layer_norms_zero_centered ? 1u : 0u;
    if (num_layers > 0u) {
      const auto& ly0 = layers[0];
      UnivBatchRmsParamsHost rp{
          B, hidden_size, rms_norm_eps, zc, 0u,
          ly0.input_norm.is_f16 ? 1u : 0u, 0u, 0u, emit_pre_mode, 0u, 0u, 0u};
      stream->set_pipeline(psos.rmsnorm);
      stream->set_buffer(cur_h, 0); stream->set_buffer(ly0.input_norm.buf, 1);
      stream->set_buffer(cur_h, 2); stream->set_buffer(x_norm, 3);
      stream->set_buffer(x_mma, 4); stream->set_buffer(x_unscale, 5);
      stream->set_bytes(&rp, sizeof(rp), 6);
      stream->dispatch(MTLSizeMake(1, dispatch_m, 1), MTLSizeMake(256, 1, 1));
      stream->barrier();
    }

    std::uint32_t max_kv_pos_batch = 0u;
    for (std::uint32_t r = 0u; r < B; ++r) max_kv_pos_batch = std::max(max_kv_pos_batch, bslots[r]->kv_pos);
    const std::uint64_t batch_kv_work = static_cast<std::uint64_t>(B) * max_kv_pos_batch;
    const std::uint32_t batch_cb_mask =
        (batch_kv_work >= 2097152ULL) ? 3u : ((batch_kv_work >= 524288ULL) ? 7u : 0xFFFFFFFFu);

    std::vector<id<MTLBuffer>> m3_kv_refs;
    if (use_indirect_attn && !stream->using_metal4()) m3_kv_refs.reserve(std::size_t(B) * 2u);

    std::uint32_t row_splits[kUnivMaxBatchSlots];
    for (std::uint32_t li = 0u; li < num_layers; ++li) {
      const auto& ly = layers[li];

      // 2a. Batched Q, K, V (+ optional attn_gate): 1-dispatch multi4 when B in 3..16!
      if (!use_a9_t16 && B >= 3u && B <= 16u) {
        if (ly.attn_gate_proj.present && (ly.q_proj.bits != 4 || ly.q_proj.gs != 64)) {
          encode_univ_group(*this, x_norm, B, px_ptr, pu_ptr,
              {{ly.q_proj, q_buf}, {ly.k_proj, k_buf}, {ly.v_proj, v_buf}, {ly.attn_gate_proj, attn_gate}});
        } else {
          encode_univ_qkvg_multi4(*stream, *arena, x_norm, ly, q_buf, k_buf, v_buf, attn_gate, B, px_ptr, pu_ptr);
        }
      } else {
        encode_univ_linear(*stream, *arena, x_norm, ly.q_proj, q_buf, B, px_ptr, pu_ptr);
        encode_univ_linear(*stream, *arena, x_norm, ly.k_proj, k_buf, B, px_ptr, pu_ptr);
        encode_univ_linear(*stream, *arena, x_norm, ly.v_proj, v_buf, B, px_ptr, pu_ptr);
        if (ly.attn_gate_proj.present) {
          encode_univ_linear(*stream, *arena, x_norm, ly.attn_gate_proj, attn_gate, B, px_ptr, pu_ptr);
        }
      }
      stream->barrier();

      // 2b. Concurrent per-slot QK-norm + RoPE + BF16/TQ4/q4_asym KV write (80B params + buffer(8)).
      const std::uint32_t lkv_mode = this->layer_kv_mode(ly);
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
          UnivQkPrepParamsHost qp{
              1u, num_heads, num_kv_heads, head_dim, sl.kv_pos, kv.cap,
              ly.is_sliding ? 1u : 0u, ly.has_rope ? 1u : 0u,
              neg_log2_step, rms_norm_eps, qk_scale_factor,
              layer_qk_mode, ly.q_norm.is_f16 ? 1u : 0u, lkv_mode, 0u, 0u,
              0u, 0u, {0u, 0u}};
          const BufRef qr = slice_ref(q_buf, r * q_row_b, q_row_b);
          const BufRef kr = slice_ref(k_buf, r * kv_row_b, kv_row_b);
          const BufRef vr = slice_ref(v_buf, r * kv_row_b, kv_row_b);
          stream->set_buffer(qr, 0); stream->set_buffer(kr, 1); stream->set_buffer(vr, 2);
          stream->set_buffer(ly.q_norm.present ? ly.q_norm.buf : qr, 3);
          stream->set_buffer(ly.k_norm.present ? ly.k_norm.buf : kr, 4);
          stream->set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 5);
          stream->set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 6);
          stream->set_bytes(&qp, sizeof(qp), 7);
          stream->set_buffer(qr, 8);
          stream->dispatch(MTLSizeMake(1, num_heads + 2u * num_kv_heads, 1), MTLSizeMake(32, 1, 1));
        }
        stream->barrier();
      }

      // 2c. Track C1 1-dispatch GPU dynamic Split-K indirect batch FlashDecoding (`D==128 && gqa>=2`),
      // with fused `attn_gate` epilogue + Metal 3 `use_resources` / Metal 4 residency!
      const bool fuse_attn_gate = ly.attn_gate_proj.present && (has_bf16_hw || B <= 2u) && (emit_pre_mode == 0u);
      const BufRef ag_bind = ly.attn_gate_proj.present ? attn_gate : attn_out;
      if (use_indirect_attn) {
        const BufRef lanes_li = OxilArena::wrap(
            batch_lanes_buf, std::uint64_t(li) * lane_layer_stride, lane_layer_stride);
        const BufRef po = OxilArena::wrap(attn_partial_out, 0u, attn_partial_out.length);
        const BufRef pm = OxilArena::wrap(attn_partial_m, 0u, attn_partial_m.length);
        const BufRef pl = OxilArena::wrap(attn_partial_l, 0u, attn_partial_l.length);
        OxilAttnSplitCost cost{
            B, num_heads, num_kv_heads, head_dim, gpu_cores, 4u, ind_cap_total, 64u,
            256u, fuse_attn_gate ? 1u : 0u, attn_scale, 128.0f};
        stream->set_pipeline(psos.attn_plan_splits);
        stream->set_buffer(lanes_li, 0); stream->set_buffer(plan_buf, 1);
        stream->set_bytes(&cost, sizeof(cost), 2);
        stream->dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1));
        stream->barrier();

        if (!stream->using_metal4()) {
          m3_kv_refs.clear();
          for (std::uint32_t r = 0u; r < B; ++r) {
            m3_kv_refs.push_back(bslots[r]->kv_caches[li].k_buf);
            m3_kv_refs.push_back(bslots[r]->kv_caches[li].v_buf);
          }
          stream->use_resources(m3_kv_refs, MTLResourceUsageRead);
        }
        if (!(stream->using_metal4() && oxil_attn_nax_decode_ok() &&
              encode_univ_attn_nax_decode_indirect(*stream, q_buf, attn_out, po, pm, pl, lanes_li, plan_buf, ag_bind, head_dim))) {
          stream->set_pipeline(psos.attn_gqa_m1_indirect);
          stream->set_buffer(q_buf, 0); stream->set_buffer(attn_out, 1);
          stream->set_buffer(po, 2); stream->set_buffer(pm, 3); stream->set_buffer(pl, 4);
          stream->set_buffer(lanes_li, 5); stream->set_buffer(plan_buf, 6);
          stream->set_buffer(ag_bind, 7);
          stream->dispatch_indirect(plan_buf, MTLSizeMake(128, 1, 1));
        }
        stream->barrier();

        stream->set_pipeline(psos.attn_reduce_indirect);
        stream->set_buffer(po, 0); stream->set_buffer(pm, 1); stream->set_buffer(pl, 2);
        stream->set_buffer(attn_out, 3); stream->set_buffer(lanes_li, 4);
        stream->set_buffer(plan_buf, 5); stream->set_buffer(ag_bind, 6);
        stream->dispatch_indirect(
            BufRef{plan_buf.mtl_buf, plan_buf.offset + 16ULL, 16ULL}, MTLSizeMake(128, 1, 1));
        stream->barrier();
      } else {
        bool any_split = false;
        stream->set_pipeline(psos.attn_split);
        for (std::uint32_t r = 0u; r < B; ++r) {
          const auto& sl = *bslots[r];
          const auto& kv = sl.kv_caches[li];
          const std::uint32_t span = ly.is_sliding
              ? std::min(sl.kv_pos + 1u, ly.sliding_window) : (sl.kv_pos + 1u);
          const std::uint32_t sp = univ_choose_attn_splits(1u, num_heads, num_kv_heads, span, 0u);
          row_splits[r] = sp;
          if (sp > 1u) any_split = true;
          UnivAttnParamsHost ap{};
          ap.M = 1u; ap.n_q = num_heads; ap.n_kv = num_kv_heads; ap.head_dim = head_dim;
          ap.pos_base = sl.kv_pos; ap.kv_cap = kv.cap;
          ap.sliding_window = ly.is_sliding ? ly.sliding_window : 0u;
          ap.is_sliding = ly.is_sliding ? 1u : 0u; ap.kv_mode = lkv_mode;
          ap.num_splits = sp; ap.attn_scale = attn_scale;
          ap.has_attn_gate = fuse_attn_gate ? 1u : 0u;
          const BufRef qr = slice_ref(q_buf, r * q_row_b, q_row_b);
          const BufRef aor = slice_ref(attn_out, r * q_row_b, q_row_b);
          const BufRef agr = ly.attn_gate_proj.present ? slice_ref(attn_gate, r * q_row_b, q_row_b) : aor;
          const BufRef po = (sp > 1u) ? OxilArena::wrap(attn_partial_out, r * row_po_b, row_po_b) : aor;
          const BufRef pm = (sp > 1u) ? OxilArena::wrap(attn_partial_m, r * row_ml_b, row_ml_b) : aor;
          const BufRef pl = (sp > 1u) ? OxilArena::wrap(attn_partial_l, r * row_ml_b, row_ml_b) : aor;
          stream->set_buffer(qr, 0);
          stream->set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 1);
          stream->set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 2);
          stream->set_buffer(aor, 3); stream->set_buffer(po, 4);
          stream->set_buffer(pm, 5); stream->set_buffer(pl, 6);
          stream->set_bytes(&ap, sizeof(ap), 7); stream->set_buffer(agr, 8);
          stream->dispatch(MTLSizeMake(sp, num_heads, 1), MTLSizeMake(128, 1, 1));
        }
        stream->barrier();
        if (any_split) {
          stream->set_pipeline(psos.attn_reduce);
          for (std::uint32_t r = 0u; r < B; ++r) {
            const std::uint32_t sp = row_splits[r];
            if (sp <= 1u) continue;
            const auto& sl = *bslots[r];
            const auto& kv = sl.kv_caches[li];
            UnivAttnParamsHost ap{};
            ap.M = 1u; ap.n_q = num_heads; ap.n_kv = num_kv_heads; ap.head_dim = head_dim;
            ap.pos_base = sl.kv_pos; ap.kv_cap = kv.cap;
            ap.sliding_window = ly.is_sliding ? ly.sliding_window : 0u;
            ap.is_sliding = ly.is_sliding ? 1u : 0u; ap.kv_mode = lkv_mode;
            ap.num_splits = sp; ap.attn_scale = attn_scale;
            ap.has_attn_gate = fuse_attn_gate ? 1u : 0u;
            const BufRef aor = slice_ref(attn_out, r * q_row_b, q_row_b);
            const BufRef agr = ly.attn_gate_proj.present ? slice_ref(attn_gate, r * q_row_b, q_row_b) : aor;
            stream->set_buffer(OxilArena::wrap(attn_partial_out, r * row_po_b, row_po_b), 0);
            stream->set_buffer(OxilArena::wrap(attn_partial_m, r * row_ml_b, row_ml_b), 1);
            stream->set_buffer(OxilArena::wrap(attn_partial_l, r * row_ml_b, row_ml_b), 2);
            stream->set_buffer(aor, 3); stream->set_bytes(&ap, sizeof(ap), 4);
            stream->set_buffer(agr, 5);
            stream->dispatch(MTLSizeMake(1, num_heads, 1), MTLSizeMake(128, 1, 1));
          }
          stream->barrier();
        }
      }

      // 2d. Unfused output gate ONLY on M1/M2 B > 2 (fuses prescale!); eliminated on M3-M6 & B<=2!
      if (ly.attn_gate_proj.present && !fuse_attn_gate) {
        const std::uint32_t q_cols = num_heads * head_dim;
        UnivBatchElemParamsHost gp{B, q_cols, 0u, emit_pre_mode};
        stream->set_pipeline(psos.gated_elem);
        stream->set_buffer(attn_out, 0); stream->set_buffer(attn_gate, 1); stream->set_buffer(attn_out, 2);
        stream->set_buffer(x_mma, 3); stream->set_buffer(x_unscale, 4); stream->set_bytes(&gp, sizeof(gp), 5);
        stream->dispatch(emit_pre_mode != 0u ? MTLSizeMake(1, dispatch_m, 1)
                                             : MTLSizeMake((q_cols + 255u) / 256u, B, 1),
                         MTLSizeMake(256, 1, 1));
        stream->barrier();
      } else if (emit_pre_mode == 2u) {
        encode_table16_x(*stream, attn_out, x_mma, x_unscale, B, static_cast<std::uint32_t>(q_dim), false);
        stream->barrier();
      } else if (emit_pre_mode == 1u) {
        encode_prescale_x(*stream, attn_out, x_mma, x_unscale, B, static_cast<std::uint32_t>(q_dim), false);
        stream->barrier();
      }

      // 2e. Batched o_proj -> fused post_attn_norm + residual + pre_ffn_norm + prescale.
      encode_univ_linear(*stream, *arena, attn_out, ly.o_proj, proj_out, B, px_ptr, pu_ptr);
      stream->barrier();
      {
        UnivBatchPostPreParamsHost pp{
            B, hidden_size, post_norm_eps, rms_norm_eps,
            zc, ly.post_attn_norm.is_f16 ? 1u : 0u, ly.post_attn_norm.present ? 1u : 0u,
            zc, ly.pre_ffn_norm.is_f16 ? 1u : 0u, 1u, emit_pre_mode, 0u};
        stream->set_pipeline(psos.post_res_prenorm);
        stream->set_buffer(proj_out, 0);
        stream->set_buffer(ly.post_attn_norm.present ? ly.post_attn_norm.buf : proj_out, 1);
        stream->set_buffer(cur_h, 2); stream->set_buffer(tmp_h, 3);
        stream->set_buffer(ly.pre_ffn_norm.buf, 4); stream->set_buffer(x_norm, 5);
        stream->set_buffer(x_mma, 6); stream->set_buffer(x_unscale, 7);
        stream->set_bytes(&pp, sizeof(pp), 8);
        stream->dispatch(MTLSizeMake(1, dispatch_m, 1), MTLSizeMake(256, 1, 1));
        stream->barrier();
      }
      std::swap(cur_h, tmp_h);

      // 2f. Batched MLP + residual + next layer input_norm.
      const std::uint32_t f_flags = (ly.gate_proj.is_f16 ? 2u : 0u) | (use_gelu_tanh ? 8u : 0u);
      const bool fused_mlp = ly.gate_proj.bits > 0u &&
          ly.gate_proj.bits == ly.up_proj.bits && ly.gate_proj.gs == ly.up_proj.gs &&
          ly.gate_proj.is_f16 == ly.up_proj.is_f16 &&
          (encode_qgemm_swiglu_auto(
              *stream, *arena, x_norm, ly.gate_proj.w, ly.gate_proj.s, ly.gate_proj.b,
              ly.up_proj.w, ly.up_proj.s, ly.up_proj.b, mlp_gate, B, intermediate_size, hidden_size,
              ly.gate_proj.bits, ly.gate_proj.gs, f_flags, px_ptr, pu_ptr) ||
           (!use_gelu_tanh && !use_a9_t16 && encode_univ_swiglu(
               *this, x_norm, B, px_ptr, pu_ptr, ly.gate_proj, ly.up_proj, mlp_gate)));
      if (fused_mlp) {
        stream->barrier();
        if (emit_pre_mode == 2u) {
          encode_table16_x(*stream, mlp_gate, x_mma, x_unscale, B, intermediate_size, false);
          stream->barrier();
        } else if (emit_pre_mode == 1u) {
          encode_prescale_x(*stream, mlp_gate, x_mma, x_unscale, B, intermediate_size, false);
          stream->barrier();
        }
      } else {
        encode_univ_linear(*stream, *arena, x_norm, ly.gate_proj, mlp_gate, B, px_ptr, pu_ptr);
        encode_univ_linear(*stream, *arena, x_norm, ly.up_proj, mlp_up, B, px_ptr, pu_ptr);
        stream->barrier();
        UnivBatchElemParamsHost ap{B, intermediate_size, use_gelu_tanh ? 2u : 1u, emit_pre_mode};
        stream->set_pipeline(psos.gated_elem);
        stream->set_buffer(mlp_gate, 0); stream->set_buffer(mlp_up, 1); stream->set_buffer(mlp_gate, 2);
        stream->set_buffer(x_mma, 3); stream->set_buffer(x_unscale, 4); stream->set_bytes(&ap, sizeof(ap), 5);
        stream->dispatch(emit_pre_mode != 0u ? MTLSizeMake(1, dispatch_m, 1)
                                             : MTLSizeMake((intermediate_size + 255u) / 256u, B, 1),
                         MTLSizeMake(256, 1, 1));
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
            next_zc, next_n.is_f16 ? 1u : 0u, 1u, emit_pre_mode, 0u};
        stream->set_pipeline(psos.post_res_prenorm);
        stream->set_buffer(proj_out, 0);
        stream->set_buffer(ly.post_ffn_norm.present ? ly.post_ffn_norm.buf : proj_out, 1);
        stream->set_buffer(cur_h, 2); stream->set_buffer(tmp_h, 3);
        stream->set_buffer(next_n.buf, 4); stream->set_buffer(x_norm, 5);
        stream->set_buffer(x_mma, 6); stream->set_buffer(x_unscale, 7);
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

    // 3. Batched lm_head (zero-readback GPU exact sampling, fused GPU argmax, or FP32 logits).
    if (want_sample) {
      const BufRef l_bf = OxilArena::wrap(logits_bf16_buf, 0, std::uint64_t(B) * vocab_size * 2ULL);
      encode_univ_linear(*stream, *arena, x_norm, lm_head, l_bf, B, px_ptr, pu_ptr);
      stream->barrier();
      arena->reset_scratch();
      GpuSampleInputs gs_in{
          l_bf, B, vocab_size, vocab_size, kGpuSampleDtypeBf16, output_multiplier, final_logit_softcap,
          sample_cfg->rows, sample_cfg->penalty_words, sample_cfg->penalty_stride,
          tokens, B, sample_cfg->constraint_mask, sample_cfg->mask_words_per_row};
      GpuSampleOutputs gs_out{
          arena->shared_ref(0u, std::uint64_t(B) * 4ULL),
          arena->shared_ref(256u, std::uint64_t(B) * 4ULL)};
      (void)encode_gpu_sampling(*stream, *arena, 512u, gs_in, gs_out);
    } else if (!return_logits && lm_head.bits > 0u) {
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
      stream->set_buffer(l_bf, 0); stream->set_buffer(l_f32, 1); stream->set_bytes(&lp, sizeof(lp), 2);
      stream->dispatch(MTLSizeMake((lp.count + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
    }

    stream->commit_and_wait();
    guard.armed = false;

    for (std::uint32_t r = 0u; r < B; ++r) {
      bslots[r]->kv_pos += 1u;
      bslots[r]->vocab_win.observe(tokens[r]);
    }

    if (want_sample) {
      const auto* toks = static_cast<const std::uint32_t*>(arena->shared_ptr(0u));
      const auto* accs = static_cast<const std::uint32_t*>(arena->shared_ptr(256u));
      sample_cfg->out->tokens.clear(); sample_cfg->out->accepted.clear();
      sample_cfg->out->tokens.reserve(B); sample_cfg->out->accepted.reserve(B);
      for (std::uint32_t r = 0u; r < B; ++r) {
        sample_cfg->out->tokens.push_back(toks[r]); sample_cfg->out->accepted.push_back(accs[r]);
      }
    } else if (!return_logits && lm_head.bits > 0u) {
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
          std::uint32_t best = 0u; float best_v = row[0];
          for (std::uint32_t v = 1u; v < vocab_size; ++v) {
            if (row[v] > best_v) { best_v = row[v]; best = v; }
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

UnivSampleOut oxil_metal_univ_decode_batch_sampled(
    std::uint64_t handle, rust::Slice<const std::uint32_t> slot_ids,
    rust::Slice<const std::uint32_t> tokens, rust::Slice<const UnivSampleRowDesc> rows,
    rust::Slice<const std::uint32_t> penalty_words, std::uint32_t penalty_stride,
    rust::Slice<const std::uint32_t> constraint_mask, std::uint32_t mask_words_per_row) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  const std::uint32_t B = static_cast<std::uint32_t>(slot_ids.size());
  if (B == 0u || B > kUnivMaxBatchSlots || tokens.size() != B || rows.size() != B) {
    throw std::runtime_error("oxil-metal univ: decode_batch_sampled invalid dimensions");
  }
  UnivSessionSlot* bslots[kUnivMaxBatchSlots];
  GpuSampleRowDesc host_rows[kUnivMaxBatchSlots] = {};
  for (std::uint32_t r = 0u; r < B; ++r) {
    for (std::uint32_t p = 0u; p < r; ++p) {
      if (slot_ids[p] == slot_ids[r]) throw std::runtime_error("oxil-metal univ: duplicate slot_id");
    }
    bslots[r] = &eng.require_slot(slot_ids[r]);
    const auto& s = rows[r]; auto& d = host_rows[r];
    d.temperature = s.temperature; d.top_p = s.top_p; d.min_p = s.min_p; d.top_k = s.top_k;
    d.repetition_penalty = s.repetition_penalty; d.frequency_penalty = s.frequency_penalty;
    d.presence_penalty = s.presence_penalty; d.u_draw = s.u_draw; d.u_accept = s.u_accept;
    d.draft_child_id = s.draft_child_id; d.row_flags = s.row_flags; d.lane_id = s.lane_id;
    d.lane_row_first = s.lane_row_first; d.ancestors_mask = s.ancestors_mask; d.mask_row_idx = s.mask_row_idx;
    for (int e = 0; e < 4; ++e) d.exclude_eos[e] = s.exclude_eos[e];
  }
  bool grew = false;
  id<MTLBuffer> pen_b = ensure_batch_u32_buf(eng.sample_pen_buf, penalty_words.data(), penalty_words.size(), grew);
  id<MTLBuffer> msk_b = ensure_batch_u32_buf(eng.sample_mask_buf, constraint_mask.data(), constraint_mask.size(), grew);
  if (grew) eng.res_cache.clear();
  UnivSampleOut out{};
  UnivSampleCfg cfg{
      host_rows, B,
      pen_b ? OxilArena::wrap(pen_b, 0u, pen_b.length) : BufRef{}, pen_b ? penalty_stride : 0u,
      msk_b ? OxilArena::wrap(msk_b, 0u, msk_b.length) : BufRef{}, msk_b ? mask_words_per_row : 0u,
      &out};
  eng.run_batch_forward(bslots, tokens.data(), B, false, nullptr, nullptr, &cfg);
  return out;
}

}  // namespace oxil::metal
