#include "oxil_mistral5_runtime.hpp"
#include "oxil_mistral5_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace oxil::metal {

namespace {

constexpr std::uint32_t kMaxBatchSlots = 32u;

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

inline BufRef mk_ref(const M5BufRef& r) {
  return mk_buf(r.buf, r.off);
}

inline std::size_t align64_b(std::size_t n) {
  return (n + 63u) & ~std::size_t(63u);
}

struct M5WideReadParamsHost {
  std::uint32_t T, D, num_streams, has_read2;
  float eps, pad0;
};

struct M5WideFusedParamsHost {
  std::uint32_t T, D, num_streams, has_extra, has_read2, pad0;
  float max_forget, eps;
};

struct M5BatchGdpParamsHost {
  std::uint32_t B, n_heads, qk_dim, v_dim, num_householder, has_lower_bound;
  float lower_bound, eps;
};

struct M5GdpNormParamsHost {
  std::uint32_t T, n_heads, qk_dim, v_dim, num_householder, write_state, has_lower_bound;
  float lower_bound, eps;
  std::uint32_t save_step_states, pad0, pad1;
};

struct M5DsaParamsHost {
  std::uint32_t T, pos_start, total_kv, n_heads, head_dim, idx_heads, idx_dim, topk, kv_mode, use_sparse;
  float attn_scale, idx_w_scale, ln_eps;
  std::uint32_t split_k, pad0, pad1;
};

void ensure_batch_buffers(Mistral5EngineImpl& eng, std::uint32_t B, bool need_logits_buf) {
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::size_t ptr_tbl_bytes =
      std::max<std::size_t>(1u, eng.num_gdp_layers) * kMaxBatchSlots * sizeof(std::uint64_t);
  if (!eng.batch_gdp_conv_ptrs_buf || eng.batch_gdp_conv_ptrs_buf.length < ptr_tbl_bytes ||
      !eng.batch_gdp_ssm_ptrs_buf || eng.batch_gdp_ssm_ptrs_buf.length < ptr_tbl_bytes) {
    id<MTLBuffer> conv_nb =
        [dev newBufferWithLength:ptr_tbl_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> ssm_nb =
        [dev newBufferWithLength:ptr_tbl_bytes options:MTLResourceStorageModeShared];
    if (!conv_nb || !ssm_nb) {
      throw std::runtime_error("oxil-metal m5: batch GDP ptr table alloc failed");
    }
    eng.batch_gdp_conv_ptrs_buf = conv_nb;
    eng.batch_gdp_ssm_ptrs_buf = ssm_nb;
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  const std::size_t argmax_blocks =
      std::max<std::size_t>(256u, (std::size_t(eng.vocab_size) + 1023u) / 1024u);
  const std::size_t need_av = std::size_t(B) * argmax_blocks * sizeof(float);
  const std::size_t need_ai = std::size_t(B) * argmax_blocks * sizeof(std::uint32_t);
  if (!eng.argmax_v_buf || eng.argmax_v_buf.length < need_av ||
      !eng.argmax_i_buf || eng.argmax_i_buf.length < need_ai) {
    id<MTLBuffer> av_nb = [dev newBufferWithLength:need_av options:MTLResourceStorageModeShared];
    id<MTLBuffer> ai_nb = [dev newBufferWithLength:need_ai options:MTLResourceStorageModeShared];
    if (!av_nb || !ai_nb) {
      throw std::runtime_error("oxil-metal m5: batch argmax scratch alloc failed");
    }
    eng.argmax_v_buf = av_nb;
    eng.argmax_i_buf = ai_nb;
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  const std::size_t need_ao = std::size_t(B) * sizeof(std::uint32_t);
  if (!eng.argmax_out_buf || eng.argmax_out_buf.length < need_ao) {
    id<MTLBuffer> ao_nb = [dev newBufferWithLength:need_ao options:MTLResourceStorageModeShared];
    if (!ao_nb) {
      throw std::runtime_error("oxil-metal m5: batch argmax_out alloc failed");
    }
    eng.argmax_out_buf = ao_nb;
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  if (need_logits_buf || B >= 5u) {
    const std::size_t need_lg = std::size_t(B) * eng.vocab_size * sizeof(float);
    if (!eng.logits_buf || eng.logits_buf.length < need_lg) {
      id<MTLBuffer> lg_nb = [dev newBufferWithLength:need_lg options:MTLResourceStorageModeShared];
      if (!lg_nb) {
        throw std::runtime_error("oxil-metal m5: batch logits_buf alloc failed");
      }
      eng.logits_buf = lg_nb;
#if OXIL_HAS_METAL32_SDK
      eng.engine_res_dirty = true;
#endif
    }
  }
}

void encode_gdp_batch_block(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& b,
    const M5ScratchLayout& L,
    std::uint32_t B) {
  id<MTLBuffer> sc = e.scratch_buf;
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wq, sc, L.ws0, B, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wk, sc, L.ws1, B, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wv, sc, L.ws2, B, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wo_gate, sc, L.ws3, B, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_w_decay, sc, L.ws4, B, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_w_beta, sc, L.ws5, B, false, false, e.relu2_clamp);
  s.barrier();

  const std::size_t ptr_off = std::size_t(b.gdp_idx) * kMaxBatchSlots * sizeof(std::uint64_t);
  const M5BatchGdpParamsHost bp{
      B, e.gdp_heads, 128u, 64u, e.gdp_hh,
      (e.has_gdp_lower_bound ? 1u : 0u) | ((e.wide_max_forget < 0.0f) ? 2u : 0u),
      e.gdp_lower_bound, e.norm_eps};
  const std::uint32_t prep_tgs =
      e.gdp_heads + e.gdp_heads * e.gdp_hh + (e.gdp_heads * e.gdp_hh) / 2u + 1u;

  s.set_pipeline(psos.gdp_prep_batch);
  s.set_buffer(mk_buf(sc, L.ws0), 0u);
  s.set_buffer(mk_buf(sc, L.ws1), 1u);
  s.set_buffer(mk_buf(sc, L.ws2), 2u);
  s.set_buffer(mk_buf(sc, L.ws4), 3u);
  s.set_buffer(mk_buf(sc, L.ws5), 4u);
  s.set_buffer(mk_ref(b.gdp_q_conv), 5u);
  s.set_buffer(mk_ref(b.gdp_k_conv), 6u);
  s.set_buffer(mk_ref(b.gdp_v_conv), 7u);
  s.set_buffer(mk_ref(b.gdp_a_log), 8u);
  s.set_buffer(mk_ref(b.gdp_dt_bias), 9u);
  s.set_buffer(mk_buf(e.batch_gdp_conv_ptrs_buf, ptr_off), 10u);
  s.set_buffer(mk_buf(sc, L.ws6), 11u);
  s.set_buffer(mk_buf(sc, L.ws7), 12u);
  s.set_buffer(mk_buf(sc, L.ws8), 13u);
  s.set_buffer(mk_buf(sc, L.ws9), 14u);
  s.set_buffer(mk_buf(sc, L.ws10), 15u);
  s.set_bytes(&bp, sizeof(bp), 16u);
  s.dispatch(MTLSizeMake(B, prep_tgs, 1u), MTLSizeMake(32u, 1u, 1u));
  s.barrier();

  s.set_pipeline(psos.gdp_recur_h3_batch);
  s.set_buffer(mk_buf(sc, L.ws6), 0u);
  s.set_buffer(mk_buf(sc, L.ws7), 1u);
  s.set_buffer(mk_buf(sc, L.ws8), 2u);
  s.set_buffer(mk_buf(sc, L.ws9), 3u);
  s.set_buffer(mk_buf(sc, L.ws10), 4u);
  s.set_buffer(mk_buf(e.batch_gdp_ssm_ptrs_buf, ptr_off), 5u);
  s.set_buffer(mk_buf(sc, L.ws11), 6u);
  s.set_bytes(&bp, sizeof(bp), 7u);
  s.dispatch(MTLSizeMake(4u, e.gdp_heads, B), MTLSizeMake(128u, 1u, 1u));
  s.barrier();

  const M5GdpNormParamsHost np{
      B, e.gdp_heads, 128u, 64u, e.gdp_hh, 1u,
      e.has_gdp_lower_bound ? 1u : 0u, e.gdp_lower_bound, e.norm_eps, 0u, 0u, 0u};
  s.set_pipeline(psos.gdp_gated_rmsnorm);
  s.set_buffer(mk_buf(sc, L.ws11), 0u);
  s.set_buffer(mk_buf(sc, L.ws3), 1u);
  s.set_buffer(mk_ref(b.gdp_o_norm), 2u);
  s.set_buffer(mk_buf(sc, L.ws12), 3u);
  s.set_bytes(&np, sizeof(np), 4u);
  s.dispatch(MTLSizeMake(e.gdp_heads, B, 1u), MTLSizeMake(64u, 1u, 1u));
  s.barrier();

  m5_encode_linear(s, psos, sc, L.ws12, b.gdp_wo, sc, L.upd1, B, false, false, e.relu2_clamp);
  s.barrier();
}

void encode_dsa_batch_block(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& blk,
    M5SessionSlot* const* bslots,
    const M5ScratchLayout& L,
    std::uint32_t B,
    std::uint32_t max_total_kv) {
  id<MTLBuffer> sc = e.scratch_buf;
  bool any_sparse = false;
  M5DsaParamsHost dp_row[kMaxBatchSlots];
  const float attn_sc = 1.0f / std::sqrt(static_cast<float>(e.head_dim));
  const float idx_w_sc = 1.0f / std::sqrt(static_cast<float>(e.dsa_idx_dim * e.dsa_idx_heads));
  for (std::uint32_t r = 0u; r < B; ++r) {
    const std::uint32_t pstart = bslots[r]->kv_pos;
    const std::uint32_t tkv = pstart + 1u;
    const bool sp = blk.has_indexer && blk.use_sparse && (tkv > e.dsa_topk);
    if (sp) any_sparse = true;
    const std::uint32_t n_keys = sp ? e.dsa_topk : tkv;
    const std::uint32_t sk = std::clamp<std::uint32_t>((n_keys + 127u) / 128u, 1u, 16u);
    dp_row[r] = M5DsaParamsHost{
        1u, pstart, tkv, e.n_heads, e.head_dim, e.dsa_idx_heads, e.dsa_idx_dim,
        e.dsa_topk, e.kv_mode, sp ? 1u : 0u, attn_sc, idx_w_sc, e.dsa_ln_eps, sk, 0u, 0u};
  }

  // Batched linear projections across all B concurrent streams in ONE weight pass!
  m5_encode_linear(s, psos, sc, L.norm1, blk.dsa_wq, sc, L.ws0, B, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, blk.dsa_wk, sc, L.ws1, B, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, blk.dsa_wv, sc, L.ws2, B, false, false, e.relu2_clamp);
  if (blk.has_indexer) {
    m5_encode_linear(s, psos, sc, L.norm1, blk.idx_wk, sc, L.ws6, B, false, false, e.relu2_clamp);
    m5_encode_linear(s, psos, sc, L.norm1, blk.idx_w_proj, sc, L.ws7, B, false, false, e.relu2_clamp);
    if (any_sparse) {
      const std::uint32_t D = e.dim;
      const float eps = e.dsa_ln_eps;
      s.set_pipeline(psos.layernorm);
      s.set_buffer(mk_buf(sc, L.norm1), 0u);
      s.set_buffer(mk_ref(blk.idx_q_ln_w), 1u);
      s.set_buffer(mk_ref(blk.idx_q_ln_b), 2u);
      s.set_buffer(mk_buf(sc, L.ws3), 3u);
      s.set_bytes(&B, sizeof(B), 4u);
      s.set_bytes(&D, sizeof(D), 5u);
      s.set_bytes(&eps, sizeof(eps), 6u);
      s.dispatch(MTLSizeMake(B, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    }
  }
  s.barrier();

  // Wave 1: concurrent KV + indexer K writes across all B slots + batched idx_wq_b!
  const std::size_t q_row_b = std::size_t(e.n_heads) * e.head_dim * 2u;
  const std::size_t kv_in_b = std::size_t(e.head_dim) * 2u;
  const std::size_t ik_in_b = std::size_t(e.dsa_idx_dim) * 2u;
  const std::size_t iw_in_b = std::size_t(e.dsa_idx_heads) * 2u;
  const std::size_t iw_sc_b = std::size_t(e.dsa_idx_heads) * 4u;
  const std::size_t iq_row_b = std::size_t(e.dsa_idx_heads) * e.dsa_idx_dim * 2u;
  const std::size_t topk_row_b = std::size_t(e.dsa_topk) * 4u;
  const std::size_t score_row_b = std::size_t(max_total_kv) * 4u;
  const std::size_t p_o_row_b = std::size_t(e.n_heads) * 16u * e.head_dim * 4u;
  const std::size_t p_ml_row_b = std::size_t(e.n_heads) * 16u * 4u;

  s.set_pipeline(psos.dsa_kv_write);
  for (std::uint32_t r = 0u; r < B; ++r) {
    const auto& cache = bslots[r]->dsa_caches[blk.dsa_idx];
    s.set_buffer(mk_buf(sc, L.ws1 + r * kv_in_b), 0u);
    s.set_buffer(mk_buf(sc, L.ws2 + r * kv_in_b), 1u);
    s.set_buffer(mk_buf(cache.kv_buf), 2u);
    s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 3u);
    s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  if (blk.has_indexer) {
    s.set_pipeline(psos.dsa_idx_k_write);
    for (std::uint32_t r = 0u; r < B; ++r) {
      const auto& cache = bslots[r]->dsa_caches[blk.dsa_idx];
      s.set_buffer(mk_buf(sc, L.ws6 + r * ik_in_b), 0u);
      s.set_buffer(mk_ref(blk.idx_k_ln_w), 1u);
      s.set_buffer(mk_ref(blk.idx_k_ln_b), 2u);
      s.set_buffer(mk_buf(sc, L.ws7 + r * iw_in_b), 3u);
      s.set_buffer(mk_buf(cache.idx_k_buf), 4u);
      s.set_buffer(mk_buf(sc, L.ws8 + r * iw_sc_b), 5u);
      s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 6u);
      s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    }
    if (any_sparse) {
      m5_encode_linear(s, psos, sc, L.ws3, blk.idx_wq_b, sc, L.ws4, B, false, false, e.relu2_clamp);
    }
  }
  s.barrier();

  // Wave 2: sparse indexer scores + deterministic top-k selection for any slot with kv > 2048.
  if (any_sparse) {
    s.set_pipeline(psos.dsa_idx_scores);
    for (std::uint32_t r = 0u; r < B; ++r) {
      if (dp_row[r].use_sparse == 0u) continue;
      const auto& cache = bslots[r]->dsa_caches[blk.dsa_idx];
      s.set_buffer(mk_buf(sc, L.ws4 + r * iq_row_b), 0u);
      s.set_buffer(mk_buf(sc, L.ws8 + r * iw_sc_b), 1u);
      s.set_buffer(mk_buf(cache.idx_k_buf), 2u);
      s.set_buffer(mk_buf(e.dsa_scores_buf, r * score_row_b), 3u);
      s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 4u);
      s.dispatch(MTLSizeMake((dp_row[r].total_kv + 63u) / 64u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    }
    s.barrier();

    s.set_pipeline(psos.dsa_topk_select);
    for (std::uint32_t r = 0u; r < B; ++r) {
      if (dp_row[r].use_sparse == 0u) continue;
      s.set_buffer(mk_buf(e.dsa_scores_buf, r * score_row_b), 0u);
      s.set_buffer(mk_buf(sc, L.ws9 + r * topk_row_b), 1u);
      s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 2u);
      s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    }
    s.barrier();
  }

  // Wave 3: concurrent Split-K attention across all B ragged slots -> single barrier -> reduce!
  s.set_pipeline(psos.dsa_attn_splitk);
  for (std::uint32_t r = 0u; r < B; ++r) {
    const auto& cache = bslots[r]->dsa_caches[blk.dsa_idx];
    s.set_buffer(mk_buf(sc, L.ws0 + r * q_row_b), 0u);
    s.set_buffer(mk_buf(cache.kv_buf), 1u);
    s.set_buffer(mk_buf(sc, L.ws9 + r * topk_row_b), 2u);
    s.set_buffer(mk_buf(sc, L.ws10 + r * p_o_row_b), 3u);
    s.set_buffer(mk_buf(sc, L.ws11 + r * p_ml_row_b), 4u);
    s.set_buffer(mk_buf(sc, L.ws12 + r * p_ml_row_b), 5u);
    s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 6u);
    s.dispatch(MTLSizeMake(dp_row[r].split_k, (e.n_heads + 7u) / 8u, 1u), MTLSizeMake(128u, 1u, 1u));
  }
  s.barrier();

  s.set_pipeline(psos.dsa_attn_reduce);
  for (std::uint32_t r = 0u; r < B; ++r) {
    s.set_buffer(mk_buf(sc, L.ws10 + r * p_o_row_b), 0u);
    s.set_buffer(mk_buf(sc, L.ws11 + r * p_ml_row_b), 1u);
    s.set_buffer(mk_buf(sc, L.ws12 + r * p_ml_row_b), 2u);
    s.set_buffer(mk_buf(sc, L.ws1 + r * q_row_b), 3u);
    s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 4u);
    s.dispatch(MTLSizeMake(e.n_heads, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  s.barrier();

  m5_encode_linear(s, psos, sc, L.ws1, blk.dsa_wo, sc, L.upd1, B, false, false, e.relu2_clamp);
  s.barrier();
}

}  // namespace

rust::Vec<std::uint32_t> oxil_metal_m5_forward_batch(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> slot_ids,
    rust::Slice<const std::uint32_t> tokens,
    bool copy_logits,
    rust::Slice<float> out_logits) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    const std::uint32_t B = static_cast<std::uint32_t>(slot_ids.size());
    if (B == 0u || B > kMaxBatchSlots || tokens.size() != B) {
      throw std::runtime_error("oxil-metal m5: forward_batch requires 1..=32 matching slot_ids/tokens");
    }

    M5SessionSlot* bslots[kMaxBatchSlots];
    std::uint32_t max_total_kv = 1u;
    for (std::uint32_t r = 0u; r < B; ++r) {
      for (std::uint32_t prev = 0u; prev < r; ++prev) {
        if (slot_ids[prev] == slot_ids[r]) {
          throw std::runtime_error("oxil-metal m5: duplicate slot_id in forward_batch");
        }
      }
      auto& sl = eng->require_slot(slot_ids[r]);
      eng->ensure_slot_kv_capacity(sl, sl.kv_pos + 4u, false);
      bslots[r] = &sl;
      max_total_kv = std::max<std::uint32_t>(max_total_kv, sl.kv_pos + 1u);
    }

    const bool need_logits_buf = copy_logits && !out_logits.empty();
    M5ScratchLayout L{};
    m5_ensure_exact_scratch(*eng, B, max_total_kv, L, true);
    ensure_batch_buffers(*eng, B, need_logits_buf);

    // Populate per-layer GPU address tables for batched GDP conv_state & ssm_state ONCE on CPU.
    auto* conv_tbl = static_cast<std::uint64_t*>(eng->batch_gdp_conv_ptrs_buf.contents);
    auto* ssm_tbl = static_cast<std::uint64_t*>(eng->batch_gdp_ssm_ptrs_buf.contents);
    for (std::uint32_t gi = 0u; gi < eng->num_gdp_layers; ++gi) {
      const std::size_t row_off = std::size_t(gi) * kMaxBatchSlots;
      for (std::uint32_t r = 0u; r < B; ++r) {
        conv_tbl[row_off + r] = bslots[r]->gdp_states[gi].conv_state.gpuAddress;
        ssm_tbl[row_off + r] = bslots[r]->gdp_states[gi].ssm_state.gpuAddress;
      }
    }

    // Zero-copy CPU embedding fill directly from mmap_ptr -> L.streams [B, 3, D] BF16.
    m5_fill_cpu_embeds(
        *eng, tokens.data(), B, 0u, nullptr, nullptr, 0u, eng->num_residuals,
        static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.streams);

    auto& s = *eng->stream;
    const auto& psos = mistral5_psos();
    id<MTLBuffer> sc = eng->scratch_buf;

    for (std::size_t si = 0u; si < eng->stages.size(); ++si) {
      const auto& st = eng->stages[si];
      s.begin();
      eng->sync_residency_and_attach_stage_slots(s, si, slot_ids.data(), B);

      if (st.block_begin < st.block_end) {
        const auto& b0 = eng->blocks[st.block_begin];
        const bool has_sc0 = (b0.ffn_kind == 2u);
        const M5WideReadParamsHost wrp0{
            B, eng->dim, eng->num_residuals, has_sc0 ? 1u : 0u, eng->norm_eps,
            (eng->wide_max_forget < 0.0f) ? 1.0f : 0.0f};
        s.set_pipeline(psos.wide_read_norm);
        s.set_buffer(mk_buf(sc, L.streams), 0u);
        s.set_buffer(mk_ref(b0.attn_read_logit), 1u);
        s.set_buffer(mk_ref(b0.attn_norm), 2u);
        s.set_buffer(mk_buf(sc, L.norm1), 3u);
        s.set_buffer(has_sc0 ? mk_ref(b0.shortcut_read_logit) : mk_ref(b0.attn_read_logit), 4u);
        s.set_buffer(has_sc0 ? mk_ref(b0.shortcut_norm) : mk_ref(b0.attn_norm), 5u);
        s.set_buffer(mk_buf(sc, L.norm2), 6u);
        s.set_bytes(&wrp0, sizeof(wrp0), 7u);
        s.dispatch(MTLSizeMake(B, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
        s.barrier();
      }

      for (std::uint32_t bi = st.block_begin; bi < st.block_end; ++bi) {
        const auto& b = eng->blocks[bi];
        if (!b.is_dsa && b.ffn_kind == 2u && !b.stream_experts_ondemand && B >= 2u && B <= 4u) {
          m5_encode_gdp_and_moe_batch_concurrent(s, psos, *eng, b, bslots, L, B, 1u, false);
          m5_encode_wide_write_read_next(
              s, psos, *eng, sc, L, b.ffn_write_logit, b.ffn_ret_logit, true, B, bi, st);
          continue;
        }
        if (!b.is_dsa) {
          encode_gdp_batch_block(s, psos, *eng, b, L, B);
        } else {
          encode_dsa_batch_block(s, psos, *eng, b, bslots, L, B, max_total_kv);
        }

        if (b.ffn_kind == 0u) {
          m5_encode_wide_write_read_next(
              s, psos, *eng, sc, L, b.attn_write_logit, b.attn_ret_logit, false, B, bi, st);
          continue;
        }

        {
          const M5WideFusedParamsHost wfp{
              B, eng->dim, eng->num_residuals, 0u, 0u, 0u, eng->wide_max_forget, eng->norm_eps};
          s.set_pipeline(psos.wide_write_read_norm);
          s.set_buffer(mk_buf(sc, L.streams), 0u);
          s.set_buffer(mk_buf(sc, L.upd1), 1u);
          s.set_buffer(mk_buf(sc, L.upd1), 2u);
          s.set_buffer(mk_ref(b.attn_write_logit), 3u);
          s.set_buffer(mk_ref(b.attn_ret_logit), 4u);
          s.set_buffer(mk_ref(b.ffn_read_logit), 5u);
          s.set_buffer(mk_ref(b.ffn_norm), 6u);
          s.set_buffer(mk_buf(sc, L.norm1), 7u);
          s.set_buffer(mk_ref(b.ffn_read_logit), 8u);
          s.set_buffer(mk_ref(b.ffn_norm), 9u);
          s.set_buffer(mk_buf(sc, L.upd2), 10u);
          s.set_bytes(&wfp, sizeof(wfp), 11u);
          s.dispatch(MTLSizeMake(B, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
          s.barrier();
        }

        if (b.ffn_kind == 1u) {
          m5_encode_linear(s, psos, sc, L.norm1, b.dense_w1, sc, L.ws1, B, true, false, eng->relu2_clamp);
          s.barrier();
          m5_encode_linear(s, psos, sc, L.ws1, b.dense_w2, sc, L.upd1, B, false, false, eng->relu2_clamp);
          s.barrier();
        } else if (!b.stream_experts_ondemand) {
          m5_encode_moe_core(
              s, psos, *eng,
              b.moe_gate, b.moe_router_bias_f32,
              b.moe_down, b.moe_up, b.moe_latent_norm,
              b.shared_w1, b.shared_w2,
              b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
              b.fitq_shared_w1_isign,
              sc, L.norm1, sc, L.norm2, sc, L.upd1, sc, L.upd2, L, B);
        } else {
          m5_encode_moe_router_and_shared(
              s, psos, *eng,
              b.moe_gate, b.moe_router_bias_f32, b.moe_down, b.shared_w1, b.shared_w2,
              sc, L.norm1, sc, L.norm2, sc, L.upd2, L, B);
          s.commit_and_wait();

          const auto* topk_ids = reinterpret_cast<const std::uint32_t*>(
              static_cast<const std::uint8_t*>(sc.contents) + L.ws9);
          const std::size_t total_slots = std::size_t(B) * eng->moe_top_k;
          std::uint8_t seen[512] = {};
          std::uint32_t uniq[512];
          std::size_t u_cnt = 0u;
          for (std::size_t i = 0u; i < total_slots; ++i) {
            const std::uint32_t eid = topk_ids[i];
            if (eid < eng->moe_num_experts && !seen[eid]) {
              seen[eid] = 1u;
              uniq[u_cnt++] = eid;
            }
          }
          m5_ensure_staged_experts(*eng, u_cnt);

          struct GpuMxfp4 { std::uint64_t w1, s1, w2, s2; };
          const std::size_t w1_b = std::size_t(eng->moe_inter_dim) * (eng->moe_latent_dim / 2u);
          const std::size_t s1_b = std::size_t(eng->moe_inter_dim) * (eng->moe_latent_dim / 32u);
          const std::size_t w2_b = std::size_t(eng->moe_latent_dim) * (eng->moe_inter_dim / 2u);
          const std::size_t s2_b = std::size_t(eng->moe_latent_dim) * (eng->moe_inter_dim / 32u);
          const std::size_t o_s1 = align64_b(w1_b);
          const std::size_t o_w2 = o_s1 + align64_b(s1_b);
          const std::size_t o_s2 = o_w2 + align64_b(w2_b);
          const std::size_t stride = o_s2 + align64_b(s2_b);
          auto* dst_base = static_cast<std::uint8_t*>(eng->staged_experts_buf.contents);
          const std::uint64_t gpu_base = eng->staged_experts_buf.gpuAddress;
          auto* eptrs = static_cast<GpuMxfp4*>(eng->staged_eptrs_buf.contents);
          for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
            const std::uint32_t eid = uniq[ui];
            const auto& hloc = b.host_mxfp4_experts[eid];
            const std::size_t off = ui * stride;
            auto* dp = dst_base + off;
            std::memcpy(dp, hloc.w1, w1_b);
            std::memcpy(dp + o_s1, hloc.s1, s1_b);
            std::memcpy(dp + o_w2, hloc.w2, w2_b);
            std::memcpy(dp + o_s2, hloc.s2, s2_b);
            eptrs[eid] = GpuMxfp4{
                gpu_base + off, gpu_base + off + o_s1,
                gpu_base + off + o_w2, gpu_base + off + o_s2};
          }

          s.begin();
          eng->sync_residency_and_attach_stage_slots(s, si, slot_ids.data(), B);
          m5_encode_moe_routed_tail(
              s, psos, *eng, b.moe_up, b.moe_latent_norm,
              eng->staged_eptrs_buf, 0u, -1, -1, false, sc, L.upd1, L, B);
        }

        m5_encode_wide_write_read_next(
            s, psos, *eng, sc, L, b.ffn_write_logit, b.ffn_ret_logit, (b.ffn_kind == 2u), B, bi, st);
      }

      if (st.includes_head) {
        if (st.block_begin == st.block_end) {
          const M5WideReadParamsHost wrp_out{
              B, eng->dim, eng->num_residuals, 0u, eng->norm_eps,
              (eng->wide_max_forget < 0.0f) ? 1.0f : 0.0f};
          s.set_pipeline(psos.wide_read_norm);
          s.set_buffer(mk_buf(sc, L.streams), 0u);
          s.set_buffer(mk_ref(eng->wide_readout_logit), 1u);
          s.set_buffer(mk_ref(eng->final_norm), 2u);
          s.set_buffer(mk_buf(sc, L.final_h), 3u);
          s.set_buffer(mk_ref(eng->wide_readout_logit), 4u);
          s.set_buffer(mk_ref(eng->final_norm), 5u);
          s.set_buffer(mk_buf(sc, L.upd2), 6u);
          s.set_bytes(&wrp_out, sizeof(wrp_out), 7u);
          s.dispatch(MTLSizeMake(B, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
          s.barrier();
        }
        if (B <= 4u && !need_logits_buf) {
          m5_encode_lm_head_argmax(
              s, psos, sc, L.final_h, eng->lm_head,
              eng->argmax_v_buf, eng->argmax_i_buf, eng->argmax_out_buf, 0u,
              B, eng->vocab_size);
        } else {
          m5_encode_linear(
              s, psos, sc, L.final_h, eng->lm_head, eng->logits_buf, 0u,
              B, false, true, eng->relu2_clamp);
          s.barrier();
          m5_encode_argmax(
              s, psos, eng->logits_buf, eng->argmax_v_buf, eng->argmax_i_buf,
              eng->argmax_out_buf, 0u, B, eng->vocab_size);
        }
      }

      s.commit_and_wait();
    }

    const auto* fh_ptr = static_cast<const std::uint8_t*>(sc.contents) + L.final_h;
    const std::size_t row_bytes = std::size_t(eng->dim) * 2u;
    for (std::uint32_t r = 0u; r < B; ++r) {
      std::memcpy(bslots[r]->last_hidden_buf.contents, fh_ptr + std::size_t(r) * row_bytes, row_bytes);
      std::memcpy(bslots[r]->saved_hidden_buf.contents, fh_ptr + std::size_t(r) * row_bytes, row_bytes);
      bslots[r]->kv_pos += 1u;
      bslots[r]->last_spec_len = 0u;
      bslots[r]->mtp_step0_synced = false;
    }

    rust::Vec<std::uint32_t> argmax_out;
    argmax_out.reserve(B);
    const auto* am = static_cast<const std::uint32_t*>(eng->argmax_out_buf.contents);
    for (std::uint32_t r = 0u; r < B; ++r) {
      argmax_out.push_back(am[r]);
    }
    if (need_logits_buf && out_logits.size() >= std::size_t(B) * eng->vocab_size) {
      std::memcpy(
          out_logits.data(),
          eng->logits_buf.contents,
          std::size_t(B) * eng->vocab_size * sizeof(float));
    }
    return argmax_out;
  }
}

float oxil_metal_m5_verify_batch_kernels() {
  @autoreleasepool {
    const auto& psos = mistral5_psos();
    if (!psos.gdp_prep_batch || !psos.gdp_recur_h3_batch || !psos.bf16_gemm_m8 || !psos.fp8_gemm_m8) {
      return 1e9f;
    }
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    const std::uint32_t B = 8u, N = 128u, K = 256u;
    auto f2bf = [](float f) -> std::uint16_t {
      std::uint32_t u = 0u;
      std::memcpy(&u, &f, 4u);
      return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
    };
    auto bf2f = [](std::uint16_t h) -> float {
      std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
      float f = 0.0f;
      std::memcpy(&f, &u, 4u);
      return f;
    };

    id<MTLBuffer> x_buf = [dev newBufferWithLength:B * K * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_buf = [dev newBufferWithLength:N * K * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> y_m8 = [dev newBufferWithLength:B * N * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> y_m32 = [dev newBufferWithLength:B * N * 4u options:MTLResourceStorageModeShared];
    auto* xp = static_cast<std::uint16_t*>(x_buf.contents);
    auto* wp = static_cast<std::uint16_t*>(w_buf.contents);
    for (std::uint32_t i = 0u; i < B * K; ++i) {
      xp[i] = f2bf(std::sin(0.031f * float(i + 1u)) * 0.5f);
    }
    for (std::uint32_t i = 0u; i < N * K; ++i) {
      wp[i] = f2bf(std::cos(0.017f * float(i + 3u)) * 0.4f);
    }

    const bool prefer_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
    OxilCommandStream stream(prefer_m4, false);
    stream.begin();
#if OXIL_HAS_METAL32_SDK
    id<MTLResidencySet> rset = nil;
    if (@available(macOS 15.0, *)) {
      if (ctx.caps().has_residency_set) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = 16;
        NSError* err = nil;
        rset = [dev newResidencySetWithDescriptor:desc error:&err];
        if (rset) {
          [rset addAllocation:x_buf]; [rset addAllocation:w_buf];
          [rset addAllocation:y_m8]; [rset addAllocation:y_m32];
          stream.add_internal_residency(rset);
          [rset commit];
          stream.use_residency_set(rset);
        }
      }
    }
#endif
    struct LinP {
      std::uint32_t T, N, K, apply_relu2, out_f32, scale_is_f32;
      float clamp_scale, inv_clamp_scale;
    };
    const LinP lp{B, N, K, 0u, 1u, 0u, 16.0f, 1.0f / 16.0f};
    stream.set_pipeline(psos.bf16_gemm_m8);
    stream.set_buffer(mk_buf(x_buf), 0u);
    stream.set_buffer(mk_buf(w_buf), 1u);
    stream.set_buffer(mk_buf(y_m8), 2u);
    stream.set_bytes(&lp, sizeof(lp), 3u);
    stream.dispatch(MTLSizeMake((N + 63u) / 64u, (B + 7u) / 8u, 1u), MTLSizeMake(128u, 1u, 1u));

    stream.set_pipeline(psos.bf16_gemm_mma);
    stream.set_buffer(mk_buf(x_buf), 0u);
    stream.set_buffer(mk_buf(w_buf), 1u);
    stream.set_buffer(mk_buf(y_m32), 2u);
    stream.set_bytes(&lp, sizeof(lp), 3u);
    stream.dispatch(MTLSizeMake((N + 63u) / 64u, (B + 31u) / 32u, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      if (rset) { [rset removeAllAllocations]; [rset commit]; }
    }
#endif

    const auto* a = static_cast<const float*>(y_m8.contents);
    const auto* b = static_cast<const float*>(y_m32.contents);
    double err2 = 0.0, ref2 = 0.0;
    for (std::uint32_t i = 0u; i < B * N; ++i) {
      const double d = double(a[i]) - double(b[i]);
      err2 += d * d;
      ref2 += double(b[i]) * double(b[i]);
    }
    (void)bf2f;
    return static_cast<float>(std::sqrt(err2 / std::max(ref2, 1e-12)));
  }
}

}  // namespace oxil::metal
