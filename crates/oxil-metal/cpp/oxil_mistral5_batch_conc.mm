#include "oxil_mistral5_runtime.hpp"

#include <cstdint>

namespace oxil::metal {

namespace {

constexpr std::uint32_t kMaxBatchPtrSlots = 32u;

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

inline BufRef mk_ref(const M5BufRef& r) {
  return mk_buf(r.buf, r.off);
}

struct M5WideFusedParamsHost {
  std::uint32_t T, D, num_streams, has_extra, has_read2, pad0;
  float max_forget, eps;
};

struct M5GdpParamsHost {
  std::uint32_t T, n_heads, qk_dim, v_dim, num_householder, write_state, has_lower_bound;
  float lower_bound, eps;
  std::uint32_t save_step_states, pad0, pad1;
};

struct M5BatchGdpConcParamsHost {
  std::uint32_t B, n_heads, qk_dim, v_dim, num_householder, has_lower_bound;
  float lower_bound, eps;
};

struct M5ConcRouterParamsHost {
  std::uint32_t T, num_experts, top_k, bias_on_score;
  float routed_scale, pad0;
};

struct M5ConcDedupParamsHost {
  std::uint32_t T, top_k, latent_dim, inter_dim;
  float clamp_scale, inv_clamp;
  std::uint32_t num_experts, fitq_w2_splitk;
};

struct M5ConcFitqRotParamsHost {
  std::uint32_t M, K, top_k_div, is_w2, out_is_f32, shared_isign;
};

struct M5ConcFitqExecParamsHost {
  std::uint32_t K, N, split_k, x_is_f32;
  float clamp_scale, inv_clamp;
  std::uint32_t x_slot_div, pad0;
};

inline void enc_batch_fitq_w1(
    OxilCommandStream& s, id<MTLComputePipelineState> pso,
    id<MTLBuffer> x, std::size_t x_off, id<MTLBuffer> eids, std::size_t eids_off,
    id<MTLBuffer> offs, std::size_t offs_off, id<MTLBuffer> slots, std::size_t slots_off,
    id<MTLBuffer> eptrs, id<MTLBuffer> mid, std::size_t mid_off,
    const M5ConcFitqExecParamsHost& ep, id<MTLBuffer> ind, std::size_t ind_off) {
  s.set_pipeline(pso);
  s.set_buffer(mk_buf(x, x_off), 0u); s.set_buffer(mk_buf(eids, eids_off), 1u);
  s.set_buffer(mk_buf(offs, offs_off), 2u); s.set_buffer(mk_buf(slots, slots_off), 3u);
  s.set_buffer(mk_buf(eptrs), 4u); s.set_buffer(mk_buf(mid, mid_off), 5u);
  s.set_bytes(&ep, sizeof(ep), 6u);
  s.dispatch_indirect(mk_buf(ind, ind_off), MTLSizeMake(256u, 1u, 1u));
}

inline void enc_batch_fitq_w2(
    OxilCommandStream& s, id<MTLComputePipelineState> pso,
    id<MTLBuffer> x, std::size_t x_off, id<MTLBuffer> w, std::size_t w_off,
    id<MTLBuffer> eids, std::size_t eids_off, id<MTLBuffer> offs, std::size_t offs_off,
    id<MTLBuffer> slots, std::size_t slots_off, id<MTLBuffer> eptrs,
    id<MTLBuffer> out, std::size_t out_off,
    const M5ConcFitqExecParamsHost& ep, id<MTLBuffer> ind, std::size_t ind_off) {
  s.set_pipeline(pso);
  s.set_buffer(mk_buf(x, x_off), 0u); s.set_buffer(mk_buf(w, w_off), 1u);
  s.set_buffer(mk_buf(eids, eids_off), 2u); s.set_buffer(mk_buf(offs, offs_off), 3u);
  s.set_buffer(mk_buf(slots, slots_off), 4u); s.set_buffer(mk_buf(eptrs), 5u);
  s.set_buffer(mk_buf(out, out_off), 6u); s.set_bytes(&ep, sizeof(ep), 7u);
  s.dispatch_indirect(mk_buf(ind, ind_off), MTLSizeMake(256u, 1u, 1u));
}

}  // namespace

void m5_encode_gdp_and_moe_batch_concurrent(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& b,
    M5SessionSlot* const* bslots,
    const M5ScratchLayout& L_sc,
    std::uint32_t B,
    std::uint32_t L,
    bool save_snaps) {
  id<MTLBuffer> sc = e.scratch_buf;
  const std::uint32_t T = B * L;
  const bool use_batch_ptrs = (L == 1u && !save_snaps);
  const bool is_fitq = (b.expert_format == 2u);
  const M5MoePsos mps = m5_moe_psos(psos, b.expert_format, b.fitq_w1_code, b.fitq_w2_code);
  const std::uint32_t H = e.gdp_heads;
  const std::uint32_t HH = e.gdp_hh;
  const std::uint32_t prep_tgs = H + H * HH + (H * HH) / 2u + 1u;
  const std::size_t q_slot_b = std::size_t(L) * H * 128u * 2u;
  const std::size_t k_slot_b = std::size_t(L) * H * HH * 128u * 2u;
  const std::size_t v_slot_b = std::size_t(L) * H * HH * 64u * 2u;
  const std::size_t dec_slot_b = std::size_t(L) * H * 2u;
  const std::size_t bet_slot_b = std::size_t(L) * H * HH * 2u;
  const std::size_t out_slot_b = std::size_t(L) * H * 64u * 2u;
  const std::size_t ptr_off = std::size_t(b.gdp_idx) * kMaxBatchPtrSlots * sizeof(std::uint64_t);

  const std::uint32_t M = T * e.moe_top_k;
  const bool shared_w1 = b.fitq_shared_w1_isign;
  const std::uint32_t w1_rot_m = shared_w1 ? T : M;
  const std::uint32_t w1_slot_div = shared_w1 ? e.moe_top_k : 1u;
  const bool std_hw =
      (((e.moe_latent_dim >> 4u) & 31u) == 16u) && (((e.moe_inter_dim >> 4u) & 31u) == 0u);
  const bool use_dual = (is_fitq && std_hw && T >= 2u);
  const bool small_rot1 = ((e.moe_latent_dim % 512u) != 0u);
  const int exec_mode = !std_hw ? 3 : ((T >= 2u) ? 2 : 0);

  // Wave 1: 6 GDP projections + MoE gate + MoE down over all `T` rows!
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_wq, sc, L_sc.ws0, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_wk, sc, L_sc.ws1, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_wv, sc, L_sc.ws2, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_wo_gate, sc, L_sc.ws3, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_w_decay, sc, L_sc.ws4, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.gdp_w_beta, sc, L_sc.ws5, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm2, b.moe_gate, sc, L_sc.mws_gate, T, false, true, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.norm2, b.moe_down, sc, L_sc.mws_lat, T, false, false, e.relu2_clamp);
  s.barrier();

  // Wave 2: Batched GDP prep || MoE router!
  const M5BatchGdpConcParamsHost bp{
      B, H, 128u, 64u, HH,
      (e.has_gdp_lower_bound ? 1u : 0u) | ((e.wide_max_forget < 0.0f) ? 2u : 0u),
      e.gdp_lower_bound, e.norm_eps};
  const M5GdpParamsHost gp_prep{
      L, H, 128u, 64u, HH, save_snaps ? 0u : 1u,
      e.has_gdp_lower_bound ? 1u : 0u, e.gdp_lower_bound, e.norm_eps,
      save_snaps ? 1u : 0u, 0u, (e.wide_max_forget < 0.0f) ? 1u : 0u};
  if (use_batch_ptrs) {
    s.set_pipeline(psos.gdp_prep_batch);
    s.set_buffer(mk_buf(sc, L_sc.ws0), 0u); s.set_buffer(mk_buf(sc, L_sc.ws1), 1u);
    s.set_buffer(mk_buf(sc, L_sc.ws2), 2u); s.set_buffer(mk_buf(sc, L_sc.ws4), 3u);
    s.set_buffer(mk_buf(sc, L_sc.ws5), 4u); s.set_buffer(mk_ref(b.gdp_q_conv), 5u);
    s.set_buffer(mk_ref(b.gdp_k_conv), 6u); s.set_buffer(mk_ref(b.gdp_v_conv), 7u);
    s.set_buffer(mk_ref(b.gdp_a_log), 8u); s.set_buffer(mk_ref(b.gdp_dt_bias), 9u);
    s.set_buffer(mk_buf(e.batch_gdp_conv_ptrs_buf, ptr_off), 10u);
    s.set_buffer(mk_buf(sc, L_sc.ws6), 11u); s.set_buffer(mk_buf(sc, L_sc.ws7), 12u);
    s.set_buffer(mk_buf(sc, L_sc.ws8), 13u); s.set_buffer(mk_buf(sc, L_sc.ws9), 14u);
    s.set_buffer(mk_buf(sc, L_sc.ws10), 15u); s.set_bytes(&bp, sizeof(bp), 16u);
    s.dispatch(MTLSizeMake(B, prep_tgs, 1u), MTLSizeMake(32u, 1u, 1u));
  } else {
    s.set_pipeline(psos.gdp_prep);
    for (std::uint32_t r = 0u; r < B; ++r) {
      const auto& st = bslots[r]->gdp_states[b.gdp_idx];
      s.set_buffer(mk_buf(sc, L_sc.ws0 + r * q_slot_b), 0u);
      s.set_buffer(mk_buf(sc, L_sc.ws1 + r * k_slot_b), 1u);
      s.set_buffer(mk_buf(sc, L_sc.ws2 + r * v_slot_b), 2u);
      s.set_buffer(mk_buf(sc, L_sc.ws4 + r * dec_slot_b), 3u);
      s.set_buffer(mk_buf(sc, L_sc.ws5 + r * bet_slot_b), 4u);
      s.set_buffer(mk_ref(b.gdp_q_conv), 5u); s.set_buffer(mk_ref(b.gdp_k_conv), 6u);
      s.set_buffer(mk_ref(b.gdp_v_conv), 7u); s.set_buffer(mk_ref(b.gdp_a_log), 8u);
      s.set_buffer(mk_ref(b.gdp_dt_bias), 9u); s.set_buffer(mk_buf(st.conv_state), 10u);
      s.set_buffer(mk_buf(sc, L_sc.ws6 + r * q_slot_b), 11u);
      s.set_buffer(mk_buf(st.spec_k_buf), 12u); s.set_buffer(mk_buf(st.spec_v_buf), 13u);
      s.set_buffer(mk_buf(st.spec_g_buf), 14u); s.set_buffer(mk_buf(st.spec_beta_buf), 15u);
      s.set_buffer(mk_buf(st.step_conv_snap), 16u); s.set_bytes(&gp_prep, sizeof(gp_prep), 17u);
      s.dispatch(MTLSizeMake(1u, prep_tgs, 1u), MTLSizeMake(32u, 1u, 1u));
    }
  }
  const M5ConcRouterParamsHost rp{
      T, e.moe_num_experts, e.moe_top_k, e.moe_bias_on_score ? 1u : 0u, e.moe_routed_scale, 0u};
  s.set_pipeline(psos.moe_router);
  s.set_buffer(mk_buf(sc, L_sc.mws_gate), 0u); s.set_buffer(mk_ref(b.moe_router_bias_f32), 1u);
  s.set_buffer(mk_buf(sc, L_sc.mws_ids), 2u); s.set_buffer(mk_buf(sc, L_sc.mws_w), 3u);
  s.set_bytes(&rp, sizeof(rp), 4u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  // Wave 3: Batched GDP H=3 recurrence || MoE bucket_compact (+ FITQ W1 input rotation)!
  if (use_batch_ptrs) {
    s.set_pipeline(psos.gdp_recur_h3_batch);
    s.set_buffer(mk_buf(sc, L_sc.ws6), 0u); s.set_buffer(mk_buf(sc, L_sc.ws7), 1u);
    s.set_buffer(mk_buf(sc, L_sc.ws8), 2u); s.set_buffer(mk_buf(sc, L_sc.ws9), 3u);
    s.set_buffer(mk_buf(sc, L_sc.ws10), 4u);
    s.set_buffer(mk_buf(e.batch_gdp_ssm_ptrs_buf, ptr_off), 5u);
    s.set_buffer(mk_buf(sc, L_sc.ws11), 6u); s.set_bytes(&bp, sizeof(bp), 7u);
    s.dispatch(MTLSizeMake(4u, H, B), MTLSizeMake(128u, 1u, 1u));
  } else {
    M5GdpParamsHost gp_rec = gp_prep;
    gp_rec.save_step_states = 0u;
    s.set_pipeline(psos.gdp_recur_h3);
    for (std::uint32_t r = 0u; r < B; ++r) {
      const auto& st = bslots[r]->gdp_states[b.gdp_idx];
      s.set_buffer(mk_buf(sc, L_sc.ws6 + r * q_slot_b), 0u);
      s.set_buffer(mk_buf(st.spec_k_buf), 1u); s.set_buffer(mk_buf(st.spec_v_buf), 2u);
      s.set_buffer(mk_buf(st.spec_g_buf), 3u); s.set_buffer(mk_buf(st.spec_beta_buf), 4u);
      s.set_buffer(mk_buf(st.ssm_state), 5u);
      s.set_buffer(mk_buf(sc, L_sc.ws11 + r * out_slot_b), 6u);
      s.set_buffer(mk_buf(st.ssm_state), 7u); s.set_bytes(&gp_rec, sizeof(gp_rec), 8u);
      s.dispatch(MTLSizeMake(4u, H, 1u), MTLSizeMake(128u, 1u, 1u));
    }
  }
  const M5ConcDedupParamsHost dp{
      T, e.moe_top_k, e.moe_latent_dim, e.moe_inter_dim,
      e.relu2_clamp, 1.0f / e.relu2_clamp, e.moe_num_experts, 1u};
  s.set_pipeline(psos.moe_bucket_compact);
  s.set_buffer(mk_buf(sc, L_sc.mws_ids), 0u); s.set_buffer(mk_buf(sc, L_sc.dedup_eids), 1u);
  s.set_buffer(mk_buf(sc, L_sc.dedup_offs), 2u); s.set_buffer(mk_buf(sc, L_sc.dedup_slots), 3u);
  s.set_buffer(mk_buf(sc, L_sc.dedup_ind), 4u); s.set_bytes(&dp, sizeof(dp), 5u);
  s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  if (is_fitq) {
    const auto& base = m5_fitq_base_psos();
    const M5ConcFitqRotParamsHost rp1{
        w1_rot_m, e.moe_latent_dim, shared_w1 ? 0u : e.moe_top_k, 0u, 0u, shared_w1 ? 1u : 0u};
    s.set_pipeline(small_rot1 ? base.rot_pairs_sm : base.rot_pairs);
    s.set_buffer(mk_buf(sc, L_sc.mws_lat), 0u); s.set_buffer(mk_buf(sc, L_sc.mws_ids), 1u);
    s.set_buffer(mk_buf(b.expert_ptrs_buf), 2u); s.set_buffer(mk_buf(sc, L_sc.fitq_rot), 3u);
    s.set_bytes(&rp1, sizeof(rp1), 4u);
    s.dispatch(MTLSizeMake(1u, rp1.M, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  s.barrier();

  // Wave 4: GDP gated RMSNorm || MoE W1 dedup!
  M5GdpParamsHost gp_norm = gp_prep;
  gp_norm.T = T;
  gp_norm.save_step_states = 0u;
  s.set_pipeline(psos.gdp_gated_rmsnorm);
  s.set_buffer(mk_buf(sc, L_sc.ws11), 0u); s.set_buffer(mk_buf(sc, L_sc.ws3), 1u);
  s.set_buffer(mk_ref(b.gdp_o_norm), 2u); s.set_buffer(mk_buf(sc, L_sc.ws12), 3u);
  s.set_bytes(&gp_norm, sizeof(gp_norm), 4u);
  s.dispatch(MTLSizeMake(H, T, 1u), MTLSizeMake(64u, 1u, 1u));
  if (is_fitq) {
    const auto& w1_m = m5_fitq_exec_psos(b.fitq_w1_code, exec_mode);
    const M5ConcFitqExecParamsHost ep1{
        e.moe_latent_dim, e.moe_inter_dim, 1u, 0u, e.relu2_clamp, 1.0f / e.relu2_clamp, w1_slot_div, 0u};
    if (use_dual) {
      const auto& w1_s = m5_fitq_exec_psos(b.fitq_w1_code, 0);
      enc_batch_fitq_w1(s, w1_s.w1, sc, L_sc.fitq_rot, sc, L_sc.dedup_eids, sc, L_sc.dedup_offs,
                        sc, L_sc.dedup_slots, b.expert_ptrs_buf, sc, L_sc.mws_mid, ep1, sc, L_sc.dedup_ind + 64u);
      enc_batch_fitq_w1(s, w1_m.w1, sc, L_sc.fitq_rot, sc, L_sc.dedup_eids + 2048u, sc, L_sc.dedup_offs + 2304u,
                        sc, L_sc.dedup_slots, b.expert_ptrs_buf, sc, L_sc.mws_mid, ep1, sc, L_sc.dedup_ind + 80u);
    } else {
      enc_batch_fitq_w1(s, w1_m.w1, sc, L_sc.fitq_rot, sc, L_sc.dedup_eids, sc, L_sc.dedup_offs,
                        sc, L_sc.dedup_slots, b.expert_ptrs_buf, sc, L_sc.mws_mid, ep1, sc, L_sc.dedup_ind + 32u);
    }
  } else {
    s.set_pipeline(mps.w1_dedup);
    s.set_buffer(mk_buf(sc, L_sc.mws_lat), 0u); s.set_buffer(mk_buf(sc, L_sc.dedup_eids), 1u);
    s.set_buffer(mk_buf(sc, L_sc.dedup_offs), 2u); s.set_buffer(mk_buf(sc, L_sc.dedup_slots), 3u);
    s.set_buffer(mk_buf(b.expert_ptrs_buf), 4u); s.set_buffer(mk_buf(sc, L_sc.mws_mid), 5u);
    s.set_bytes(&dp, sizeof(dp), 6u);
    s.dispatch_indirect(mk_buf(sc, L_sc.dedup_ind), MTLSizeMake(128u, 1u, 1u));
  }
  s.barrier();

  // Wave 5: GDP output projection || FITQ W2 input rotation!
  m5_encode_linear(s, psos, sc, L_sc.ws12, b.gdp_wo, sc, L_sc.upd1, T, false, false, e.relu2_clamp);
  if (is_fitq) {
    const auto& base = m5_fitq_base_psos();
    const M5ConcFitqRotParamsHost rp2{M, e.moe_inter_dim, 0u, 1u, 0u, 0u};
    s.set_pipeline(base.rot_pairs);
    s.set_buffer(mk_buf(sc, L_sc.mws_mid), 0u); s.set_buffer(mk_buf(sc, L_sc.mws_ids), 1u);
    s.set_buffer(mk_buf(b.expert_ptrs_buf), 2u); s.set_buffer(mk_buf(sc, L_sc.fitq_rot), 3u);
    s.set_bytes(&rp2, sizeof(rp2), 4u);
    s.dispatch(MTLSizeMake(1u, rp2.M, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  s.barrier();

  // Wave 6: Mixer wide_write_read_norm || MoE W2 dedup!
  const M5WideFusedParamsHost wfp{
      T, e.dim, e.num_residuals, 0u, 0u, 0u, e.wide_max_forget, e.norm_eps};
  s.set_pipeline(psos.wide_write_read_norm);
  s.set_buffer(mk_buf(sc, L_sc.streams), 0u); s.set_buffer(mk_buf(sc, L_sc.upd1), 1u);
  s.set_buffer(mk_buf(sc, L_sc.upd1), 2u); s.set_buffer(mk_ref(b.attn_write_logit), 3u);
  s.set_buffer(mk_ref(b.attn_ret_logit), 4u); s.set_buffer(mk_ref(b.ffn_read_logit), 5u);
  s.set_buffer(mk_ref(b.ffn_norm), 6u); s.set_buffer(mk_buf(sc, L_sc.norm1), 7u);
  s.set_buffer(mk_ref(b.ffn_read_logit), 8u); s.set_buffer(mk_ref(b.ffn_norm), 9u);
  s.set_buffer(mk_buf(sc, L_sc.upd2), 10u); s.set_bytes(&wfp, sizeof(wfp), 11u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  if (is_fitq) {
    const auto& w2_m = m5_fitq_exec_psos(b.fitq_w2_code, exec_mode);
    const M5ConcFitqExecParamsHost ep2{
        e.moe_inter_dim, e.moe_latent_dim, 1u, 0u, e.relu2_clamp, 1.0f / e.relu2_clamp, 1u, 0u};
    if (use_dual) {
      const auto& w2_s = m5_fitq_exec_psos(b.fitq_w2_code, 0);
      enc_batch_fitq_w2(s, w2_s.w2, sc, L_sc.fitq_rot, sc, L_sc.mws_w, sc, L_sc.dedup_eids,
                        sc, L_sc.dedup_offs, sc, L_sc.dedup_slots, b.expert_ptrs_buf,
                        sc, L_sc.mws_slot_out, ep2, sc, L_sc.dedup_ind + 96u);
      enc_batch_fitq_w2(s, w2_m.w2, sc, L_sc.fitq_rot, sc, L_sc.mws_w, sc, L_sc.dedup_eids + 2048u,
                        sc, L_sc.dedup_offs + 2304u, sc, L_sc.dedup_slots, b.expert_ptrs_buf,
                        sc, L_sc.mws_slot_out, ep2, sc, L_sc.dedup_ind + 112u);
    } else {
      enc_batch_fitq_w2(s, w2_m.w2, sc, L_sc.fitq_rot, sc, L_sc.mws_w, sc, L_sc.dedup_eids,
                        sc, L_sc.dedup_offs, sc, L_sc.dedup_slots, b.expert_ptrs_buf,
                        sc, L_sc.mws_slot_out, ep2, sc, L_sc.dedup_ind + 48u);
    }
  } else {
    s.set_pipeline(mps.w2_dedup);
    s.set_buffer(mk_buf(sc, L_sc.mws_mid), 0u); s.set_buffer(mk_buf(sc, L_sc.mws_w), 1u);
    s.set_buffer(mk_buf(sc, L_sc.dedup_eids), 2u); s.set_buffer(mk_buf(sc, L_sc.dedup_offs), 3u);
    s.set_buffer(mk_buf(sc, L_sc.dedup_slots), 4u); s.set_buffer(mk_buf(b.expert_ptrs_buf), 5u);
    s.set_buffer(mk_buf(sc, L_sc.mws_slot_out), 6u); s.set_bytes(&dp, sizeof(dp), 7u);
    s.dispatch_indirect(mk_buf(sc, L_sc.dedup_ind + 16u), MTLSizeMake(128u, 1u, 1u));
  }
  s.barrier();

  // Wave 7: shared_w1 || FUSED MoE W2 reduction + latent RMSNorm!
  m5_encode_linear(s, psos, sc, L_sc.norm1, b.shared_w1, sc, L_sc.ws1, T, true, false, e.relu2_clamp);
  struct { std::uint32_t T, top_k, latent_dim; float eps; } rnp{T, e.moe_top_k, e.moe_latent_dim, e.norm_eps};
  s.set_pipeline(psos.moe_w2_reduce_rmsnorm);
  s.set_buffer(mk_buf(sc, L_sc.mws_slot_out), 0u); s.set_buffer(mk_ref(b.moe_latent_norm), 1u);
  s.set_buffer(mk_buf(sc, L_sc.mws_routed_norm), 2u); s.set_bytes(&rnp, sizeof(rnp), 3u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  // Wave 8: shared_w2 (-> upd2) || moe_up (-> upd1) CONCURRENT!
  m5_encode_linear(s, psos, sc, L_sc.ws1, b.shared_w2, sc, L_sc.upd2, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L_sc.mws_routed_norm, b.moe_up, sc, L_sc.upd1, T, false, false, e.relu2_clamp);
  s.barrier();
}

}  // namespace oxil::metal
