#include "oxil_mistral5_runtime.hpp"
#include "oxil_mistral5_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {

namespace {

constexpr std::uint32_t kMaxBatchMtpSlots = 4u;
constexpr std::uint32_t kMaxBatchMtpLen = 4u;

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

inline BufRef mk_ref(const M5BufRef& r) {
  return mk_buf(r.buf, r.off);
}

inline std::size_t align64_bm(std::size_t n) {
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

struct M5GdpParamsHost {
  std::uint32_t T, n_heads, qk_dim, v_dim, num_householder, write_state, has_lower_bound;
  float lower_bound, eps;
  std::uint32_t save_step_states, pad0, pad1;
};

struct M5DsaParamsHost {
  std::uint32_t T, pos_start, total_kv, n_heads, head_dim, idx_heads, idx_dim, topk, kv_mode, use_sparse;
  float attn_scale, idx_w_scale, ln_eps;
  std::uint32_t split_k, pad0, pad1;
};

void ensure_batch_mtp_buffers(Mistral5EngineImpl& eng, std::uint32_t total_T, bool need_logits_buf) {
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::size_t argmax_blocks =
      std::max<std::size_t>(256u, (std::size_t(eng.vocab_size) + 1023u) / 1024u);
  const std::size_t need_av = std::size_t(total_T) * argmax_blocks * sizeof(float);
  const std::size_t need_ai = std::size_t(total_T) * argmax_blocks * sizeof(std::uint32_t);
  if (!eng.argmax_v_buf || eng.argmax_v_buf.length < need_av ||
      !eng.argmax_i_buf || eng.argmax_i_buf.length < need_ai) {
    id<MTLBuffer> av_nb = [dev newBufferWithLength:need_av options:MTLResourceStorageModeShared];
    id<MTLBuffer> ai_nb = [dev newBufferWithLength:need_ai options:MTLResourceStorageModeShared];
    if (!av_nb || !ai_nb) {
      throw std::runtime_error("oxil-metal m5: batch_mtp argmax scratch alloc failed");
    }
    eng.argmax_v_buf = av_nb;
    eng.argmax_i_buf = ai_nb;
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  const std::size_t need_ao = std::size_t(total_T) * sizeof(std::uint32_t);
  if (!eng.argmax_out_buf || eng.argmax_out_buf.length < need_ao) {
    id<MTLBuffer> ao_nb = [dev newBufferWithLength:need_ao options:MTLResourceStorageModeShared];
    if (!ao_nb) {
      throw std::runtime_error("oxil-metal m5: batch_mtp argmax_out alloc failed");
    }
    eng.argmax_out_buf = ao_nb;
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  if (need_logits_buf || total_T >= 5u) {
    const std::size_t need_lg = std::size_t(total_T) * eng.vocab_size * sizeof(float);
    if (!eng.logits_buf || eng.logits_buf.length < need_lg) {
      id<MTLBuffer> lg_nb = [dev newBufferWithLength:need_lg options:MTLResourceStorageModeShared];
      if (!lg_nb) {
        throw std::runtime_error("oxil-metal m5: batch_mtp logits_buf alloc failed");
      }
      eng.logits_buf = lg_nb;
#if OXIL_HAS_METAL32_SDK
      eng.engine_res_dirty = true;
#endif
    }
  }
}

void encode_gdp_batch_mtp_block(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& b,
    M5SessionSlot* const* bslots,
    const M5ScratchLayout& L_sc,
    std::uint32_t B,
    std::uint32_t L,
    std::uint32_t total_T) {
  id<MTLBuffer> sc = e.scratch_buf;
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_wq, sc, L_sc.ws0, total_T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_wk, sc, L_sc.ws1, total_T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_wv, sc, L_sc.ws2, total_T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_wo_gate, sc, L_sc.ws3, total_T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_w_decay, sc, L_sc.ws4, total_T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_w_beta, sc, L_sc.ws5, total_T, false, false, e.relu2_clamp);
  s.barrier();

  const std::uint32_t H = e.gdp_heads;
  const std::uint32_t HH = e.gdp_hh;
  const std::uint32_t prep_tgs = H + H * HH + (H * HH) / 2u + 1u;
  const std::size_t q_slot_b = std::size_t(L) * H * 128u * 2u;
  const std::size_t k_slot_b = std::size_t(L) * H * HH * 128u * 2u;
  const std::size_t v_slot_b = std::size_t(L) * H * HH * 64u * 2u;
  const std::size_t dec_slot_b = std::size_t(L) * H * 2u;
  const std::size_t bet_slot_b = std::size_t(L) * H * HH * 2u;
  const std::size_t out_slot_b = std::size_t(L) * H * 64u * 2u;

  const M5GdpParamsHost gp_prep{
      L, H, 128u, 64u, HH, 0u,
      e.has_gdp_lower_bound ? 1u : 0u, e.gdp_lower_bound, e.norm_eps, 1u, 0u,
      (e.wide_max_forget < 0.0f) ? 1u : 0u};
  s.set_pipeline(psos.gdp_prep);
  for (std::uint32_t r = 0u; r < B; ++r) {
    const auto& st = bslots[r]->gdp_states[b.gdp_idx];
    s.set_buffer(mk_buf(sc, L_sc.ws0 + r * q_slot_b), 0u);
    s.set_buffer(mk_buf(sc, L_sc.ws1 + r * k_slot_b), 1u);
    s.set_buffer(mk_buf(sc, L_sc.ws2 + r * v_slot_b), 2u);
    s.set_buffer(mk_buf(sc, L_sc.ws4 + r * dec_slot_b), 3u);
    s.set_buffer(mk_buf(sc, L_sc.ws5 + r * bet_slot_b), 4u);
    s.set_buffer(mk_ref(b.gdp_q_conv), 5u);
    s.set_buffer(mk_ref(b.gdp_k_conv), 6u);
    s.set_buffer(mk_ref(b.gdp_v_conv), 7u);
    s.set_buffer(mk_ref(b.gdp_a_log), 8u);
    s.set_buffer(mk_ref(b.gdp_dt_bias), 9u);
    s.set_buffer(mk_buf(st.conv_state), 10u);
    s.set_buffer(mk_buf(sc, L_sc.ws6 + r * q_slot_b), 11u);
    s.set_buffer(mk_buf(st.spec_k_buf), 12u);
    s.set_buffer(mk_buf(st.spec_v_buf), 13u);
    s.set_buffer(mk_buf(st.spec_g_buf), 14u);
    s.set_buffer(mk_buf(st.spec_beta_buf), 15u);
    s.set_buffer(mk_buf(st.step_conv_snap), 16u);
    s.set_bytes(&gp_prep, sizeof(gp_prep), 17u);
    s.dispatch(MTLSizeMake(1u, prep_tgs, 1u), MTLSizeMake(32u, 1u, 1u));
  }
  s.barrier();

  M5GdpParamsHost gp_rec = gp_prep;
  gp_rec.save_step_states = 0u;
  s.set_pipeline(psos.gdp_recur_h3);
  for (std::uint32_t r = 0u; r < B; ++r) {
    const auto& st = bslots[r]->gdp_states[b.gdp_idx];
    s.set_buffer(mk_buf(sc, L_sc.ws6 + r * q_slot_b), 0u);
    s.set_buffer(mk_buf(st.spec_k_buf), 1u);
    s.set_buffer(mk_buf(st.spec_v_buf), 2u);
    s.set_buffer(mk_buf(st.spec_g_buf), 3u);
    s.set_buffer(mk_buf(st.spec_beta_buf), 4u);
    s.set_buffer(mk_buf(st.ssm_state), 5u);
    s.set_buffer(mk_buf(sc, L_sc.ws11 + r * out_slot_b), 6u);
    s.set_buffer(mk_buf(st.ssm_state), 7u);
    s.set_bytes(&gp_rec, sizeof(gp_rec), 8u);
    s.dispatch(MTLSizeMake(4u, H, 1u), MTLSizeMake(128u, 1u, 1u));
  }
  s.barrier();

  M5GdpParamsHost gp_norm = gp_rec;
  gp_norm.T = total_T;
  s.set_pipeline(psos.gdp_gated_rmsnorm);
  s.set_buffer(mk_buf(sc, L_sc.ws11), 0u);
  s.set_buffer(mk_buf(sc, L_sc.ws3), 1u);
  s.set_buffer(mk_ref(b.gdp_o_norm), 2u);
  s.set_buffer(mk_buf(sc, L_sc.ws12), 3u);
  s.set_bytes(&gp_norm, sizeof(gp_norm), 4u);
  s.dispatch(MTLSizeMake(H, total_T, 1u), MTLSizeMake(64u, 1u, 1u));
  s.barrier();

  m5_encode_linear(s, psos, sc, L_sc.ws12, b.gdp_wo, sc, L_sc.upd1, total_T, false, false, e.relu2_clamp);
  s.barrier();
}

void encode_dsa_batch_mtp_block(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& blk,
    M5SessionSlot* const* bslots,
    const M5ScratchLayout& L_sc,
    std::uint32_t B,
    std::uint32_t L,
    std::uint32_t total_T,
    std::uint32_t max_total_kv) {
  id<MTLBuffer> sc = e.scratch_buf;
  bool any_sparse = false;
  M5DsaParamsHost dp_row[kMaxBatchMtpSlots];
  const float attn_sc = 1.0f / std::sqrt(static_cast<float>(e.head_dim));
  const float idx_w_sc = 1.0f / std::sqrt(static_cast<float>(e.dsa_idx_dim * e.dsa_idx_heads));
  for (std::uint32_t r = 0u; r < B; ++r) {
    const std::uint32_t pstart = bslots[r]->kv_pos;
    const std::uint32_t tkv = pstart + L;
    const bool sp = blk.has_indexer && blk.use_sparse && (tkv > e.dsa_topk);
    if (sp) any_sparse = true;
    const std::uint32_t n_keys = sp ? e.dsa_topk : tkv;
    const std::uint32_t sk = std::clamp<std::uint32_t>((n_keys + 127u) / 128u, 1u, 16u);
    dp_row[r] = M5DsaParamsHost{
        L, pstart, tkv, e.n_heads, e.head_dim, e.dsa_idx_heads, e.dsa_idx_dim,
        e.dsa_topk, e.kv_mode, sp ? 1u : 0u, attn_sc, idx_w_sc, e.dsa_ln_eps, sk, 0u, L};
  }

  m5_encode_linear(s, psos, sc, L_sc.norm1, blk.dsa_wq, sc, L_sc.ws0, total_T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, blk.dsa_wk, sc, L_sc.ws1, total_T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, blk.dsa_wv, sc, L_sc.ws2, total_T, false, false, e.relu2_clamp);
  if (blk.has_indexer) {
    m5_encode_linear(s, psos, sc, L_sc.norm1, blk.idx_wk, sc, L_sc.ws6, total_T, false, false, e.relu2_clamp);
    m5_encode_linear(s, psos, sc, L_sc.norm1, blk.idx_w_proj, sc, L_sc.ws7, total_T, false, false, e.relu2_clamp);
    if (any_sparse) {
      const std::uint32_t D = e.dim;
      const float eps = e.dsa_ln_eps;
      s.set_pipeline(psos.layernorm);
      s.set_buffer(mk_buf(sc, L_sc.norm1), 0u);
      s.set_buffer(mk_ref(blk.idx_q_ln_w), 1u);
      s.set_buffer(mk_ref(blk.idx_q_ln_b), 2u);
      s.set_buffer(mk_buf(sc, L_sc.ws3), 3u);
      s.set_bytes(&total_T, sizeof(total_T), 4u);
      s.set_bytes(&D, sizeof(D), 5u);
      s.set_bytes(&eps, sizeof(eps), 6u);
      s.dispatch(MTLSizeMake(total_T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    }
  }
  s.barrier();

  const std::size_t q_slot_b = std::size_t(L) * e.n_heads * e.head_dim * 2u;
  const std::size_t kv_slot_b = std::size_t(L) * e.head_dim * 2u;
  const std::size_t ik_slot_b = std::size_t(L) * e.dsa_idx_dim * 2u;
  const std::size_t iw_slot_b = std::size_t(L) * e.dsa_idx_heads * 2u;
  const std::size_t iws_slot_b = std::size_t(L) * e.dsa_idx_heads * 4u;
  const std::size_t iq_slot_b = std::size_t(L) * e.dsa_idx_heads * e.dsa_idx_dim * 2u;
  const std::size_t topk_slot_b = std::size_t(L) * e.dsa_topk * 4u;
  const std::size_t p_o_slot_b = std::size_t(L) * e.n_heads * 16u * e.head_dim * 4u;
  const std::size_t p_ml_slot_b = std::size_t(L) * e.n_heads * 16u * 4u;

  s.set_pipeline(psos.dsa_kv_write);
  for (std::uint32_t r = 0u; r < B; ++r) {
    const auto& cache = bslots[r]->dsa_caches[blk.dsa_idx];
    s.set_buffer(mk_buf(sc, L_sc.ws1 + r * kv_slot_b), 0u);
    s.set_buffer(mk_buf(sc, L_sc.ws2 + r * kv_slot_b), 1u);
    s.set_buffer(mk_buf(cache.kv_buf), 2u);
    s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 3u);
    s.dispatch(MTLSizeMake(L, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  if (blk.has_indexer) {
    s.set_pipeline(psos.dsa_idx_k_write);
    for (std::uint32_t r = 0u; r < B; ++r) {
      const auto& cache = bslots[r]->dsa_caches[blk.dsa_idx];
      s.set_buffer(mk_buf(sc, L_sc.ws6 + r * ik_slot_b), 0u);
      s.set_buffer(mk_ref(blk.idx_k_ln_w), 1u);
      s.set_buffer(mk_ref(blk.idx_k_ln_b), 2u);
      s.set_buffer(mk_buf(sc, L_sc.ws7 + r * iw_slot_b), 3u);
      s.set_buffer(mk_buf(cache.idx_k_buf), 4u);
      s.set_buffer(mk_buf(sc, L_sc.ws8 + r * iws_slot_b), 5u);
      s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 6u);
      s.dispatch(MTLSizeMake(L, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    }
    if (any_sparse) {
      m5_encode_linear(s, psos, sc, L_sc.ws3, blk.idx_wq_b, sc, L_sc.ws4, total_T, false, false, e.relu2_clamp);
    }
  }
  s.barrier();

  if (any_sparse) {
    const std::size_t score_slot_b = std::size_t(L) * std::size_t(max_total_kv) * sizeof(float);
    const bool par_scores = (std::size_t(B) * score_slot_b <= e.dsa_scores_cap);
    if (par_scores) {
      s.set_pipeline(psos.dsa_idx_scores);
      for (std::uint32_t r = 0u; r < B; ++r) {
        if (dp_row[r].use_sparse == 0u) continue;
        const auto& cache = bslots[r]->dsa_caches[blk.dsa_idx];
        s.set_buffer(mk_buf(sc, L_sc.ws4 + r * iq_slot_b), 0u);
        s.set_buffer(mk_buf(sc, L_sc.ws8 + r * iws_slot_b), 1u);
        s.set_buffer(mk_buf(cache.idx_k_buf), 2u);
        s.set_buffer(mk_buf(e.dsa_scores_buf, r * score_slot_b), 3u);
        s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 4u);
        s.dispatch(MTLSizeMake((dp_row[r].total_kv + 63u) / 64u, (L + 3u) / 4u, 1u), MTLSizeMake(128u, 1u, 1u));
      }
      s.barrier();
      s.set_pipeline(psos.dsa_topk_select);
      for (std::uint32_t r = 0u; r < B; ++r) {
        if (dp_row[r].use_sparse == 0u) continue;
        s.set_buffer(mk_buf(e.dsa_scores_buf, r * score_slot_b), 0u);
        s.set_buffer(mk_buf(sc, L_sc.ws9 + r * topk_slot_b), 1u);
        s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 2u);
        s.dispatch(MTLSizeMake(L, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
      }
      s.barrier();
    } else {
      for (std::uint32_t r = 0u; r < B; ++r) {
        if (dp_row[r].use_sparse == 0u) continue;
        const auto& cache = bslots[r]->dsa_caches[blk.dsa_idx];
        s.set_pipeline(psos.dsa_idx_scores);
        s.set_buffer(mk_buf(sc, L_sc.ws4 + r * iq_slot_b), 0u);
        s.set_buffer(mk_buf(sc, L_sc.ws8 + r * iws_slot_b), 1u);
        s.set_buffer(mk_buf(cache.idx_k_buf), 2u);
        s.set_buffer(mk_buf(e.dsa_scores_buf), 3u);
        s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 4u);
        s.dispatch(MTLSizeMake((dp_row[r].total_kv + 63u) / 64u, (L + 3u) / 4u, 1u), MTLSizeMake(128u, 1u, 1u));
        s.barrier();
        s.set_pipeline(psos.dsa_topk_select);
        s.set_buffer(mk_buf(e.dsa_scores_buf), 0u);
        s.set_buffer(mk_buf(sc, L_sc.ws9 + r * topk_slot_b), 1u);
        s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 2u);
        s.dispatch(MTLSizeMake(L, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
        s.barrier();
      }
    }
  }

  s.set_pipeline(psos.dsa_attn_splitk);
  for (std::uint32_t r = 0u; r < B; ++r) {
    const auto& cache = bslots[r]->dsa_caches[blk.dsa_idx];
    s.set_buffer(mk_buf(sc, L_sc.ws0 + r * q_slot_b), 0u);
    s.set_buffer(mk_buf(cache.kv_buf), 1u);
    s.set_buffer(mk_buf(sc, L_sc.ws9 + r * topk_slot_b), 2u);
    s.set_buffer(mk_buf(sc, L_sc.ws10 + r * p_o_slot_b), 3u);
    s.set_buffer(mk_buf(sc, L_sc.ws11 + r * p_ml_slot_b), 4u);
    s.set_buffer(mk_buf(sc, L_sc.ws12 + r * p_ml_slot_b), 5u);
    s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 6u);
    s.dispatch(MTLSizeMake(dp_row[r].split_k, (e.n_heads + 7u) / 8u, L), MTLSizeMake(128u, 1u, 1u));
  }
  s.barrier();

  s.set_pipeline(psos.dsa_attn_reduce);
  for (std::uint32_t r = 0u; r < B; ++r) {
    s.set_buffer(mk_buf(sc, L_sc.ws10 + r * p_o_slot_b), 0u);
    s.set_buffer(mk_buf(sc, L_sc.ws11 + r * p_ml_slot_b), 1u);
    s.set_buffer(mk_buf(sc, L_sc.ws12 + r * p_ml_slot_b), 2u);
    s.set_buffer(mk_buf(sc, L_sc.ws1 + r * q_slot_b), 3u);
    s.set_bytes(&dp_row[r], sizeof(M5DsaParamsHost), 4u);
    s.dispatch(MTLSizeMake(e.n_heads, L, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  s.barrier();

  m5_encode_linear(s, psos, sc, L_sc.ws1, blk.dsa_wo, sc, L_sc.upd1, total_T, false, false, e.relu2_clamp);
  s.barrier();
}

}  // namespace

rust::Vec<std::uint32_t> oxil_metal_m5_forward_batch_mtp(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> slot_ids,
    rust::Slice<const std::uint32_t> tokens,
    std::uint32_t verify_len,
    bool copy_logits,
    rust::Slice<float> out_logits) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    const std::uint32_t B = static_cast<std::uint32_t>(slot_ids.size());
    const std::uint32_t L = verify_len;
    const std::uint32_t total_T = B * L;
    if (B == 0u || B > kMaxBatchMtpSlots || L < 2u || L > kMaxBatchMtpLen ||
        tokens.size() != std::size_t(total_T)) {
      throw std::runtime_error(
          "oxil-metal m5: forward_batch_mtp requires B in 1..=4, L in 2..=4, tokens.len == B*L");
    }

    M5SessionSlot* bslots[kMaxBatchMtpSlots];
    std::uint32_t max_total_kv = L;
    for (std::uint32_t r = 0u; r < B; ++r) {
      for (std::uint32_t prev = 0u; prev < r; ++prev) {
        if (slot_ids[prev] == slot_ids[r]) {
          throw std::runtime_error("oxil-metal m5: duplicate slot_id in forward_batch_mtp");
        }
      }
      auto& sl = eng->require_slot(slot_ids[r]);
      eng->ensure_slot_kv_capacity(sl, sl.kv_pos + L + 4u, eng->mtp.enabled);
      bslots[r] = &sl;
      max_total_kv = std::max<std::uint32_t>(max_total_kv, sl.kv_pos + L);
    }

    const bool need_logits_buf = copy_logits && !out_logits.empty();
    M5ScratchLayout L_sc{};
    m5_ensure_exact_scratch(*eng, total_T, max_total_kv, L_sc, true);
    ensure_batch_mtp_buffers(*eng, total_T, need_logits_buf);

    m5_fill_cpu_embeds(
        *eng, tokens.data(), total_T, 0u, nullptr, nullptr, 0u, eng->num_residuals,
        static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L_sc.streams);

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
            total_T, eng->dim, eng->num_residuals, has_sc0 ? 1u : 0u, eng->norm_eps,
            (eng->wide_max_forget < 0.0f) ? 1.0f : 0.0f};
        s.set_pipeline(psos.wide_read_norm);
        s.set_buffer(mk_buf(sc, L_sc.streams), 0u);
        s.set_buffer(mk_ref(b0.attn_read_logit), 1u);
        s.set_buffer(mk_ref(b0.attn_norm), 2u);
        s.set_buffer(mk_buf(sc, L_sc.norm1), 3u);
        s.set_buffer(has_sc0 ? mk_ref(b0.shortcut_read_logit) : mk_ref(b0.attn_read_logit), 4u);
        s.set_buffer(has_sc0 ? mk_ref(b0.shortcut_norm) : mk_ref(b0.attn_norm), 5u);
        s.set_buffer(mk_buf(sc, L_sc.norm2), 6u);
        s.set_bytes(&wrp0, sizeof(wrp0), 7u);
        s.dispatch(MTLSizeMake(total_T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
        s.barrier();
      }

      for (std::uint32_t bi = st.block_begin; bi < st.block_end; ++bi) {
        const auto& b = eng->blocks[bi];
        if (!b.is_dsa && b.ffn_kind == 2u && !b.stream_experts_ondemand && total_T <= 4u) {
          m5_encode_gdp_and_moe_batch_concurrent(s, psos, *eng, b, bslots, L_sc, B, L, true);
          m5_encode_wide_write_read_next(
              s, psos, *eng, sc, L_sc, b.ffn_write_logit, b.ffn_ret_logit, true, total_T, bi, st);
          continue;
        }
        if (!b.is_dsa) {
          encode_gdp_batch_mtp_block(s, psos, *eng, b, bslots, L_sc, B, L, total_T);
        } else {
          encode_dsa_batch_mtp_block(s, psos, *eng, b, bslots, L_sc, B, L, total_T, max_total_kv);
        }

        if (b.ffn_kind == 0u) {
          m5_encode_wide_write_read_next(
              s, psos, *eng, sc, L_sc, b.attn_write_logit, b.attn_ret_logit, false, total_T, bi, st);
          continue;
        }

        {
          const M5WideFusedParamsHost wfp{
              total_T, eng->dim, eng->num_residuals, 0u, 0u, 0u, eng->wide_max_forget, eng->norm_eps};
          s.set_pipeline(psos.wide_write_read_norm);
          s.set_buffer(mk_buf(sc, L_sc.streams), 0u);
          s.set_buffer(mk_buf(sc, L_sc.upd1), 1u);
          s.set_buffer(mk_buf(sc, L_sc.upd1), 2u);
          s.set_buffer(mk_ref(b.attn_write_logit), 3u);
          s.set_buffer(mk_ref(b.attn_ret_logit), 4u);
          s.set_buffer(mk_ref(b.ffn_read_logit), 5u);
          s.set_buffer(mk_ref(b.ffn_norm), 6u);
          s.set_buffer(mk_buf(sc, L_sc.norm1), 7u);
          s.set_buffer(mk_ref(b.ffn_read_logit), 8u);
          s.set_buffer(mk_ref(b.ffn_norm), 9u);
          s.set_buffer(mk_buf(sc, L_sc.upd2), 10u);
          s.set_bytes(&wfp, sizeof(wfp), 11u);
          s.dispatch(MTLSizeMake(total_T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
          s.barrier();
        }

        if (b.ffn_kind == 1u) {
          m5_encode_linear(s, psos, sc, L_sc.norm1, b.dense_w1, sc, L_sc.ws1, total_T, true, false, eng->relu2_clamp);
          s.barrier();
          m5_encode_linear(s, psos, sc, L_sc.ws1, b.dense_w2, sc, L_sc.upd1, total_T, false, false, eng->relu2_clamp);
          s.barrier();
        } else if (!b.stream_experts_ondemand) {
          m5_encode_moe_core(
              s, psos, *eng,
              b.moe_gate, b.moe_router_bias_f32,
              b.moe_down, b.moe_up, b.moe_latent_norm,
              b.shared_w1, b.shared_w2,
              b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
              b.fitq_shared_w1_isign,
              sc, L_sc.norm1, sc, L_sc.norm2, sc, L_sc.upd1, sc, L_sc.upd2, L_sc, total_T);
        } else {
          m5_encode_moe_router_and_shared(
              s, psos, *eng,
              b.moe_gate, b.moe_router_bias_f32, b.moe_down, b.shared_w1, b.shared_w2,
              sc, L_sc.norm1, sc, L_sc.norm2, sc, L_sc.upd2, L_sc, total_T);
          s.commit_and_wait();

          const auto* topk_ids = reinterpret_cast<const std::uint32_t*>(
              static_cast<const std::uint8_t*>(sc.contents) + L_sc.ws9);
          const std::size_t total_slots = std::size_t(total_T) * eng->moe_top_k;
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
          const std::size_t o_s1 = align64_bm(w1_b);
          const std::size_t o_w2 = o_s1 + align64_bm(s1_b);
          const std::size_t o_s2 = o_w2 + align64_bm(w2_b);
          const std::size_t stride = o_s2 + align64_bm(s2_b);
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
              eng->staged_eptrs_buf, 0u, -1, -1, false, sc, L_sc.upd1, L_sc, total_T);
        }

        m5_encode_wide_write_read_next(
            s, psos, *eng, sc, L_sc, b.ffn_write_logit, b.ffn_ret_logit, (b.ffn_kind == 2u), total_T, bi, st);
      }

      if (st.includes_head) {
        if (st.block_begin == st.block_end) {
          const M5WideReadParamsHost wrp_out{
              total_T, eng->dim, eng->num_residuals, 0u, eng->norm_eps,
              (eng->wide_max_forget < 0.0f) ? 1.0f : 0.0f};
          s.set_pipeline(psos.wide_read_norm);
          s.set_buffer(mk_buf(sc, L_sc.streams), 0u);
          s.set_buffer(mk_ref(eng->wide_readout_logit), 1u);
          s.set_buffer(mk_ref(eng->final_norm), 2u);
          s.set_buffer(mk_buf(sc, L_sc.final_h), 3u);
          s.set_buffer(mk_ref(eng->wide_readout_logit), 4u);
          s.set_buffer(mk_ref(eng->final_norm), 5u);
          s.set_buffer(mk_buf(sc, L_sc.upd2), 6u);
          s.set_bytes(&wrp_out, sizeof(wrp_out), 7u);
          s.dispatch(MTLSizeMake(total_T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
          s.barrier();
        }
        if (total_T <= 4u && !need_logits_buf) {
          m5_encode_lm_head_argmax(
              s, psos, sc, L_sc.final_h, eng->lm_head,
              eng->argmax_v_buf, eng->argmax_i_buf, eng->argmax_out_buf, 0u,
              total_T, eng->vocab_size);
        } else {
          m5_encode_linear(
              s, psos, sc, L_sc.final_h, eng->lm_head, eng->logits_buf, 0u,
              total_T, false, true, eng->relu2_clamp);
          s.barrier();
          m5_encode_argmax(
              s, psos, eng->logits_buf, eng->argmax_v_buf, eng->argmax_i_buf,
              eng->argmax_out_buf, 0u, total_T, eng->vocab_size);
        }
      }

      s.commit_and_wait();
    }

    const auto* fh_ptr = static_cast<const std::uint8_t*>(sc.contents) + L_sc.final_h;
    const std::size_t slot_h_bytes = std::size_t(L) * eng->dim * 2u;
    for (std::uint32_t r = 0u; r < B; ++r) {
      std::memcpy(
          bslots[r]->last_hidden_buf.contents,
          fh_ptr + std::size_t(r) * slot_h_bytes,
          slot_h_bytes);
      bslots[r]->last_spec_len = L;
    }

    rust::Vec<std::uint32_t> argmax_out;
    argmax_out.reserve(total_T);
    const auto* am = static_cast<const std::uint32_t*>(eng->argmax_out_buf.contents);
    for (std::uint32_t i = 0u; i < total_T; ++i) {
      argmax_out.push_back(am[i]);
    }
    if (need_logits_buf && out_logits.size() >= std::size_t(total_T) * eng->vocab_size) {
      std::memcpy(
          out_logits.data(),
          eng->logits_buf.contents,
          std::size_t(total_T) * eng->vocab_size * sizeof(float));
    }
    return argmax_out;
  }
}

}  // namespace oxil::metal
