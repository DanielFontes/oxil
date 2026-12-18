#include "oxil_mistral5_runtime.hpp"

namespace oxil::metal {

namespace {

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

inline BufRef mk_ref(const M5BufRef& r) {
  return mk_buf(r.buf, r.off);
}

struct M5WideWriteParamsHost {
  std::uint32_t T, D, num_streams, has_extra;
  float max_forget, pad0;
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

struct M5RouterParamsHost {
  std::uint32_t T, num_experts, top_k, bias_on_score;
  float routed_scale, pad0;
};

struct M5MoeParamsHost {
  std::uint32_t T, top_k, latent_dim, inter_dim;
  float clamp_scale, inv_clamp;
  std::uint32_t num_experts, fitq_w2_splitk;
};

}  // namespace

// Concurrent Shortcut MoE || GDP Mixer execution for `T <= 4` (`!b.is_dsa && b.ffn_kind == 2 &&
// !b.stream_experts_ondemand`). Exploits the zero-dependency Shortcut Latent MoE topology:
// `L.norm2` (shortcut_norm) is ready BEFORE GDP runs, so all 8 MoE stages overlap directly with
// GDP's low-occupancy kernels (`gdp_prep`, `gdp_recur_h3`, `gdp_gated_rmsnorm`, `wide_write_read_norm`)
// — cutting full-GPU drain barriers from 15 -> 8 per block with 0-ULP bit-identical math!
// On exit: `L.upd1` holds routed MoE output, `L.upd2` holds shared expert output, and `L.streams`
// has already applied the GDP mixer write. Caller performs the final FFN wide_write(+read_norm).
void m5_encode_gdp_and_moe_concurrent(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& b,
    const M5GdpLayerState& st,
    const M5ScratchLayout& L,
    std::uint32_t T,
    bool save_snaps) {
  id<MTLBuffer> sc = e.scratch_buf;
  const M5MoeParamsHost mp{
      T, e.moe_top_k, e.moe_latent_dim, e.moe_inter_dim,
      e.relu2_clamp, 1.0f / e.relu2_clamp, e.moe_num_experts, 1u};
  const M5RouterParamsHost rp{
      T, e.moe_num_experts, e.moe_top_k, e.moe_bias_on_score ? 1u : 0u, e.moe_routed_scale, 0u};

  // Wave 1: 6 GDP projections + MoE router gate + MoE down projection (all read norm1/norm2).
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wq, sc, L.ws0, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wk, sc, L.ws1, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wv, sc, L.ws2, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wo_gate, sc, L.ws3, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_w_decay, sc, L.ws4, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_w_beta, sc, L.ws5, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm2, b.moe_gate, sc, L.mws_gate, T, false, true, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm2, b.moe_down, sc, L.mws_lat, T, false, false, e.relu2_clamp);
  s.barrier();

  // Wave 2: GDP prep (133 TGs) + MoE router (T TGs).
  const M5GdpParamsHost gp_prep{
      T, e.gdp_heads, 128u, 64u, e.gdp_hh,
      save_snaps ? 0u : 1u,
      e.has_gdp_lower_bound ? 1u : 0u,
      e.gdp_lower_bound,
      e.norm_eps,
      save_snaps ? 1u : 0u,
      0u, 0u};
  const std::uint32_t prep_tgs =
      e.gdp_heads + e.gdp_heads * e.gdp_hh + (e.gdp_heads * e.gdp_hh) / 2u + 1u;
  const BufRef k_ref = save_snaps ? mk_buf(st.spec_k_buf) : mk_buf(sc, L.ws7);
  const BufRef v_ref = save_snaps ? mk_buf(st.spec_v_buf) : mk_buf(sc, L.ws8);
  const BufRef g_ref = save_snaps ? mk_buf(st.spec_g_buf) : mk_buf(sc, L.ws9);
  const BufRef b_ref = save_snaps ? mk_buf(st.spec_beta_buf) : mk_buf(sc, L.ws10);

  s.set_pipeline(psos.gdp_prep);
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
  s.set_buffer(mk_buf(st.conv_state), 10u);
  s.set_buffer(mk_buf(sc, L.ws6), 11u);
  s.set_buffer(k_ref, 12u);
  s.set_buffer(v_ref, 13u);
  s.set_buffer(g_ref, 14u);
  s.set_buffer(b_ref, 15u);
  s.set_buffer(mk_buf(st.step_conv_snap), 16u);
  s.set_bytes(&gp_prep, sizeof(gp_prep), 17u);
  s.dispatch(MTLSizeMake(1u, prep_tgs, 1u), MTLSizeMake(32u, 1u, 1u));

  s.set_pipeline(psos.moe_router);
  s.set_buffer(mk_buf(sc, L.mws_gate), 0u);
  s.set_buffer(mk_ref(b.moe_router_bias_f32), 1u);
  s.set_buffer(mk_buf(sc, L.mws_ids), 2u);
  s.set_buffer(mk_buf(sc, L.mws_w), 3u);
  s.set_bytes(&rp, sizeof(rp), 4u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  // Wave 3: GDP recurrence H=3 (96 TGs) + (T>=2 ? bucket_compact : moe_w1).
  M5GdpParamsHost gp_rec = gp_prep;
  gp_rec.save_step_states = 0u;  // Speculative commit replays tiny (k,v,g,beta) on GPU!
  s.set_pipeline(psos.gdp_recur_h3);
  s.set_buffer(mk_buf(sc, L.ws6), 0u);
  s.set_buffer(k_ref, 1u);
  s.set_buffer(v_ref, 2u);
  s.set_buffer(g_ref, 3u);
  s.set_buffer(b_ref, 4u);
  s.set_buffer(mk_buf(st.ssm_state), 5u);
  s.set_buffer(mk_buf(sc, L.ws11), 6u);
  s.set_buffer(mk_buf(st.ssm_state), 7u);
  s.set_bytes(&gp_rec, sizeof(gp_rec), 8u);
  s.dispatch(MTLSizeMake(4u, e.gdp_heads, 1u), MTLSizeMake(128u, 1u, 1u));

  if (T >= 2u) {
    s.set_pipeline(psos.moe_bucket_compact);
    s.set_buffer(mk_buf(sc, L.mws_ids), 0u);
    s.set_buffer(mk_buf(sc, L.dedup_eids), 1u);
    s.set_buffer(mk_buf(sc, L.dedup_offs), 2u);
    s.set_buffer(mk_buf(sc, L.dedup_slots), 3u);
    s.set_buffer(mk_buf(sc, L.dedup_ind), 4u);
    s.set_bytes(&mp, sizeof(mp), 5u);
    s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  } else {
    s.set_pipeline((b.expert_format == 1u) ? psos.moe_w1_q3 : psos.moe_w1_mxfp4);
    s.set_buffer(mk_buf(sc, L.mws_lat), 0u);
    s.set_buffer(mk_buf(sc, L.mws_ids), 1u);
    s.set_buffer(mk_buf(b.expert_ptrs_buf), 2u);
    s.set_buffer(mk_buf(sc, L.mws_mid), 3u);
    s.set_bytes(&mp, sizeof(mp), 4u);
    s.dispatch(MTLSizeMake((e.moe_inter_dim + 31u) / 32u, e.moe_top_k, T), MTLSizeMake(128u, 1u, 1u));
  }
  s.barrier();

  // Wave 4: GDP gated RMSNorm (24 TGs) + (T>=2 ? moe_w1_dedup : moe_w2).
  s.set_pipeline(psos.gdp_gated_rmsnorm);
  s.set_buffer(mk_buf(sc, L.ws11), 0u);
  s.set_buffer(mk_buf(sc, L.ws3), 1u);
  s.set_buffer(mk_ref(b.gdp_o_norm), 2u);
  s.set_buffer(mk_buf(sc, L.ws12), 3u);
  s.set_bytes(&gp_rec, sizeof(gp_rec), 4u);
  s.dispatch(MTLSizeMake(e.gdp_heads, T, 1u), MTLSizeMake(64u, 1u, 1u));

  if (T >= 2u) {
    s.set_pipeline((b.expert_format == 1u) ? psos.moe_w1_q3_dedup : psos.moe_w1_mxfp4_dedup);
    s.set_buffer(mk_buf(sc, L.mws_lat), 0u);
    s.set_buffer(mk_buf(sc, L.dedup_eids), 1u);
    s.set_buffer(mk_buf(sc, L.dedup_offs), 2u);
    s.set_buffer(mk_buf(sc, L.dedup_slots), 3u);
    s.set_buffer(mk_buf(b.expert_ptrs_buf), 4u);
    s.set_buffer(mk_buf(sc, L.mws_mid), 5u);
    s.set_bytes(&mp, sizeof(mp), 6u);
    s.dispatch_indirect(mk_buf(sc, L.dedup_ind), MTLSizeMake(128u, 1u, 1u));
  } else {
    s.set_pipeline((b.expert_format == 1u) ? psos.moe_w2_q3 : psos.moe_w2_mxfp4);
    s.set_buffer(mk_buf(sc, L.mws_mid), 0u);
    s.set_buffer(mk_buf(sc, L.mws_ids), 1u);
    s.set_buffer(mk_buf(sc, L.mws_w), 2u);
    s.set_buffer(mk_buf(b.expert_ptrs_buf), 3u);
    s.set_buffer(mk_buf(sc, L.mws_routed), 4u);
    s.set_bytes(&mp, sizeof(mp), 5u);
    s.dispatch(MTLSizeMake((e.moe_latent_dim + 7u) / 8u, T, 1u), MTLSizeMake(128u, 1u, 1u));
  }
  s.barrier();

  // Wave 5: GDP output projection `gdp_wo` + (T>=2 ? moe_w2_dedup : moe_latent_norm).
  m5_encode_linear(s, psos, sc, L.ws12, b.gdp_wo, sc, L.upd1, T, false, false, e.relu2_clamp);
  if (T >= 2u) {
    s.set_pipeline((b.expert_format == 1u) ? psos.moe_w2_q3_dedup : psos.moe_w2_mxfp4_dedup);
    s.set_buffer(mk_buf(sc, L.mws_mid), 0u);
    s.set_buffer(mk_buf(sc, L.mws_w), 1u);
    s.set_buffer(mk_buf(sc, L.dedup_eids), 2u);
    s.set_buffer(mk_buf(sc, L.dedup_offs), 3u);
    s.set_buffer(mk_buf(sc, L.dedup_slots), 4u);
    s.set_buffer(mk_buf(b.expert_ptrs_buf), 5u);
    s.set_buffer(mk_buf(sc, L.mws_slot_out), 6u);
    s.set_bytes(&mp, sizeof(mp), 7u);
    s.dispatch_indirect(mk_buf(sc, L.dedup_ind + 16u), MTLSizeMake(128u, 1u, 1u));
  } else {
    m5_encode_rmsnorm(
        s, psos, sc, L.mws_routed, sc, L.mws_routed, b.moe_latent_norm,
        sc, L.mws_routed_norm, T, e.moe_latent_dim, false, e.norm_eps);
  }
  s.barrier();

  // Wave 6: Fused mixer `wide_write_read_norm` (-> norm1 = ffn_norm) + (T>=2 ? w2_reduce : moe_up!).
  const M5WideFusedParamsHost wfp{
      T, e.dim, e.num_residuals, 0u, 0u, 0u, e.wide_max_forget, e.norm_eps};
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
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));

  if (T >= 2u) {
    s.set_pipeline(psos.moe_w2_reduce);
    s.set_buffer(mk_buf(sc, L.mws_slot_out), 0u);
    s.set_buffer(mk_buf(sc, L.mws_routed), 1u);
    s.set_bytes(&mp, sizeof(mp), 2u);
    s.dispatch(MTLSizeMake((e.moe_latent_dim + 255u) / 256u, T, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  s.barrier();

  // Wave 7: `shared_w1` + (T>=2 ? `moe_latent_norm` : `moe_up` directly into free `L.upd1`!).
  m5_encode_linear(s, psos, sc, L.norm1, b.shared_w1, sc, L.ws1, T, true, false, e.relu2_clamp);
  if (T >= 2u) {
    m5_encode_rmsnorm(
        s, psos, sc, L.mws_routed, sc, L.mws_routed, b.moe_latent_norm,
        sc, L.mws_routed_norm, T, e.moe_latent_dim, false, e.norm_eps);
  } else {
    m5_encode_linear(s, psos, sc, L.mws_routed_norm, b.moe_up, sc, L.upd1, T, false, false, e.relu2_clamp);
  }
  s.barrier();

  // Wave 8: `shared_w2` (-> L.upd2) + (T>=2 ? `moe_up` (-> L.upd1) : done!).
  m5_encode_linear(s, psos, sc, L.ws1, b.shared_w2, sc, L.upd2, T, false, false, e.relu2_clamp);
  if (T >= 2u) {
    m5_encode_linear(s, psos, sc, L.mws_routed_norm, b.moe_up, sc, L.upd1, T, false, false, e.relu2_clamp);
  }
  s.barrier();
}

void m5_encode_wide_write_read_next(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& eng,
    id<MTLBuffer> sc,
    const M5ScratchLayout& L,
    const M5BufRef& write_logit,
    const M5BufRef& ret_logit,
    bool has_extra,
    std::uint32_t T,
    std::uint32_t bi,
    const M5ExecStage& st) {
  const bool has_next_blk = (bi + 1u < st.block_end);
  if (has_next_blk || st.includes_head) {
    const bool next_sc_moe = has_next_blk && (eng.blocks[bi + 1u].ffn_kind == 2u);
    const M5WideFusedParamsHost wfp{
        T, eng.dim, eng.num_residuals, has_extra ? 1u : 0u, next_sc_moe ? 1u : 0u, 0u,
        eng.wide_max_forget, eng.norm_eps};
    s.set_pipeline(psos.wide_write_read_norm);
    s.set_buffer(mk_buf(sc, L.streams), 0u);
    s.set_buffer(mk_buf(sc, L.upd1), 1u);
    s.set_buffer(mk_buf(sc, has_extra ? L.upd2 : L.upd1), 2u);
    s.set_buffer(mk_ref(write_logit), 3u);
    s.set_buffer(mk_ref(ret_logit), 4u);
    if (has_next_blk) {
      const auto& nb = eng.blocks[bi + 1u];
      s.set_buffer(mk_ref(nb.attn_read_logit), 5u);
      s.set_buffer(mk_ref(nb.attn_norm), 6u);
      s.set_buffer(mk_buf(sc, L.norm1), 7u);
      s.set_buffer(next_sc_moe ? mk_ref(nb.shortcut_read_logit) : mk_ref(nb.attn_read_logit), 8u);
      s.set_buffer(next_sc_moe ? mk_ref(nb.shortcut_norm) : mk_ref(nb.attn_norm), 9u);
      s.set_buffer(mk_buf(sc, L.norm2), 10u);
    } else {
      s.set_buffer(mk_ref(eng.wide_readout_logit), 5u);
      s.set_buffer(mk_ref(eng.final_norm), 6u);
      s.set_buffer(mk_buf(sc, L.final_h), 7u);
      s.set_buffer(mk_ref(eng.wide_readout_logit), 8u);
      s.set_buffer(mk_ref(eng.final_norm), 9u);
      s.set_buffer(mk_buf(sc, L.upd2), 10u);
    }
    s.set_bytes(&wfp, sizeof(wfp), 11u);
    s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();
  } else {
    const M5WideWriteParamsHost wwp{
        T, eng.dim, eng.num_residuals, has_extra ? 1u : 0u, eng.wide_max_forget, 0.0f};
    s.set_pipeline(psos.wide_write);
    s.set_buffer(mk_buf(sc, L.streams), 0u);
    s.set_buffer(mk_buf(sc, L.upd1), 1u);
    s.set_buffer(mk_buf(sc, has_extra ? L.upd2 : L.upd1), 2u);
    s.set_buffer(mk_ref(write_logit), 3u);
    s.set_buffer(mk_ref(ret_logit), 4u);
    s.set_bytes(&wwp, sizeof(wwp), 5u);
    s.dispatch(MTLSizeMake((eng.dim + 255u) / 256u, T, 1u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();
  }
}

}  // namespace oxil::metal
