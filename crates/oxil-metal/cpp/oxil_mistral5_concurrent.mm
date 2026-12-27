#include "oxil_mistral5_runtime.hpp"
#include "oxil_mistral5_state.hpp"

#include "oxil-metal/src/ffi.rs.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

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
      e.relu2_clamp, 1.0f / e.relu2_clamp, e.moe_num_experts, 0u};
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
      0u, (e.wide_max_forget < 0.0f) ? 1u : 0u};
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
    s.set_pipeline(m5_moe_psos(psos, b.expert_format, b.fitq_w1_code, b.fitq_w2_code).w1);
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
    s.set_pipeline(m5_moe_psos(psos, b.expert_format, b.fitq_w1_code, b.fitq_w2_code).w1_dedup);
    s.set_buffer(mk_buf(sc, L.mws_lat), 0u);
    s.set_buffer(mk_buf(sc, L.dedup_eids), 1u);
    s.set_buffer(mk_buf(sc, L.dedup_offs), 2u);
    s.set_buffer(mk_buf(sc, L.dedup_slots), 3u);
    s.set_buffer(mk_buf(b.expert_ptrs_buf), 4u);
    s.set_buffer(mk_buf(sc, L.mws_mid), 5u);
    s.set_bytes(&mp, sizeof(mp), 6u);
    s.dispatch_indirect(mk_buf(sc, L.dedup_ind), MTLSizeMake(128u, 1u, 1u));
  } else {
    s.set_pipeline(m5_moe_psos(psos, b.expert_format, b.fitq_w1_code, b.fitq_w2_code).w2_par);
    s.set_buffer(mk_buf(sc, L.mws_mid), 0u);
    s.set_buffer(mk_buf(sc, L.mws_ids), 1u);
    s.set_buffer(mk_buf(sc, L.mws_w), 2u);
    s.set_buffer(mk_buf(b.expert_ptrs_buf), 3u);
    s.set_buffer(mk_buf(sc, L.mws_slot_out), 4u);
    s.set_bytes(&mp, sizeof(mp), 5u);
    s.dispatch(MTLSizeMake((e.moe_latent_dim + 7u) / 8u, e.moe_top_k, T), MTLSizeMake(128u, 1u, 1u));
  }
  s.barrier();

  // Wave 5: GDP output projection `gdp_wo` + (T>=2 ? moe_w2_dedup : moe_w2_reduce_rmsnorm).
  m5_encode_linear(s, psos, sc, L.ws12, b.gdp_wo, sc, L.upd1, T, false, false, e.relu2_clamp);
  if (T >= 2u) {
    s.set_pipeline(m5_moe_psos(psos, b.expert_format, b.fitq_w1_code, b.fitq_w2_code).w2_dedup);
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
    struct { std::uint32_t T, top_k, latent_dim; float eps; } rnp{T, e.moe_top_k, e.moe_latent_dim, e.norm_eps};
    s.set_pipeline(psos.moe_w2_reduce_rmsnorm);
    s.set_buffer(mk_buf(sc, L.mws_slot_out), 0u);
    s.set_buffer(mk_ref(b.moe_latent_norm), 1u);
    s.set_buffer(mk_buf(sc, L.mws_routed_norm), 2u);
    s.set_bytes(&rnp, sizeof(rnp), 3u);
    s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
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
    struct { std::uint32_t T, top_k, latent_dim; float eps; } rnp{T, e.moe_top_k, e.moe_latent_dim, e.norm_eps};
    s.set_pipeline(psos.moe_w2_reduce_rmsnorm);
    s.set_buffer(mk_buf(sc, L.mws_slot_out), 0u);
    s.set_buffer(mk_ref(b.moe_latent_norm), 1u);
    s.set_buffer(mk_buf(sc, L.mws_routed_norm), 2u);
    s.set_bytes(&rnp, sizeof(rnp), 3u);
    s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  s.barrier();

  // Wave 7: `shared_w1` (-> L.ws1) || `moe_up` (-> free `L.upd1`) CONCURRENT for BOTH T=1 and T>=2!
  m5_encode_linear(s, psos, sc, L.norm1, b.shared_w1, sc, L.ws1, T, true, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.mws_routed_norm, b.moe_up, sc, L.upd1, T, false, false, e.relu2_clamp);
  s.barrier();

  // Wave 8: `shared_w2` (-> L.upd2).
  m5_encode_linear(s, psos, sc, L.ws1, b.shared_w2, sc, L.upd2, T, false, false, e.relu2_clamp);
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

namespace {

inline void m5_fill_cpu_embeds_conc(
    const Mistral5EngineImpl& eng, const std::uint32_t* tokens, std::uint32_t T, void* dst_bf16) {
  m5_fill_cpu_embeds(eng, tokens, T, 0u, nullptr, nullptr, 0u, 1u, dst_bf16);
}

void m5_encode_draft_argmax(
    OxilCommandStream& s, const Mistral5PsoTable& psos, const Mistral5EngineImpl& eng,
    id<MTLBuffer> h_buf, std::size_t h_off, std::size_t out_ids_off = 0u) {
  if (eng.draft_lm_q3_ready) {
    struct M5LmHeadArgmaxHost { std::uint32_t T, V, K, n_blocks; };
    const M5LmHeadArgmaxHost lhp{1u, eng.vocab_size, eng.dim, 256u};
    s.set_pipeline(psos.q3_lm_head_argmax);
    s.set_buffer(mk_buf(h_buf, h_off), 0u);
    s.set_buffer(mk_buf(eng.draft_lm_q3_w), 1u);
    s.set_buffer(mk_buf(eng.draft_lm_q3_s), 2u);
    s.set_buffer(mk_buf(eng.draft_lm_q3_b), 3u);
    s.set_buffer(mk_buf(eng.argmax_v_buf), 4u);
    s.set_buffer(mk_buf(eng.argmax_i_buf), 5u);
    s.set_bytes(&lhp, sizeof(lhp), 6u);
    s.dispatch(MTLSizeMake(256u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    s.barrier();
    struct M5ArgmaxHost { std::uint32_t T, V, n_blocks, pad0; };
    const M5ArgmaxHost ap{1u, eng.vocab_size, 256u, 0u};
    s.set_pipeline(psos.argmax_s2);
    s.set_buffer(mk_buf(eng.argmax_v_buf), 0u);
    s.set_buffer(mk_buf(eng.argmax_i_buf), 1u);
    s.set_buffer(mk_buf(eng.argmax_out_buf, out_ids_off), 2u);
    s.set_bytes(&ap, sizeof(ap), 3u);
    s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();
  } else {
    m5_encode_lm_head_argmax(
        s, psos, h_buf, h_off, eng.lm_head,
        eng.argmax_v_buf, eng.argmax_i_buf, eng.argmax_out_buf, out_ids_off,
        1u, eng.vocab_size);
  }
}

void m5_encode_embed_from_id(
    OxilCommandStream& s, const Mistral5PsoTable& psos, const Mistral5EngineImpl& eng,
    id<MTLBuffer> tok_id_buf, std::size_t tok_id_off,
    id<MTLBuffer> dst_buf, std::size_t dst_off) {
  struct { std::uint32_t D, vocab_size, bits, gs, sb_is_f16, pad0; } ep{
      eng.dim, eng.vocab_size, eng.tok_emb_bits, eng.tok_emb_gs, eng.tok_emb_sb_f16 ? 1u : 0u, 0u};
  s.set_pipeline(psos.embed_from_id);
  s.set_buffer(mk_ref(eng.tok_embeddings), 0u);
  s.set_buffer(mk_ref(eng.tok_emb_s_ref), 1u);
  s.set_buffer(mk_ref(eng.tok_emb_b_ref), 2u);
  s.set_buffer(mk_buf(tok_id_buf, tok_id_off), 3u);
  s.set_buffer(mk_buf(dst_buf, dst_off), 4u);
  s.set_bytes(&ep, sizeof(ep), 5u);
  s.dispatch(MTLSizeMake((eng.dim + 255u) / 256u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();
}

void m5_encode_gdp_commit_replay(
    OxilCommandStream& s, const Mistral5PsoTable& psos, const Mistral5EngineImpl& eng,
    M5SessionSlot& slot, std::uint32_t k, std::size_t snap_idx) {
  if (slot.gdp_states.empty()) return;
  const M5GdpParamsHost gp{
      k, eng.gdp_heads, 128u, 64u, eng.gdp_hh, 1u, 0u, 0.0f, eng.norm_eps, 0u, 0u, 0u};
  s.set_pipeline(psos.gdp_commit_replay);
  for (auto& g : slot.gdp_states) {
    const std::size_t conv_off = snap_idx * g.conv_state.length;
    s.set_buffer(mk_buf(g.spec_k_buf), 0u);
    s.set_buffer(mk_buf(g.spec_v_buf), 1u);
    s.set_buffer(mk_buf(g.spec_g_buf), 2u);
    s.set_buffer(mk_buf(g.spec_beta_buf), 3u);
    s.set_buffer(mk_buf(g.ssm_state), 4u);
    s.set_buffer(mk_buf(g.step_conv_snap, conv_off), 5u);
    s.set_buffer(mk_buf(g.conv_state), 6u);
    s.set_bytes(&gp, sizeof(gp), 7u);
    s.dispatch(MTLSizeMake(4u, eng.gdp_heads, 1u), MTLSizeMake(128u, 1u, 1u));
  }
}

}  // namespace

M5DraftOut oxil_metal_m5_mtp_draft(
    std::uint64_t handle,
    std::uint32_t first_token,
    std::uint32_t depth) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (!eng->mtp.enabled || depth == 0u) {
      return M5DraftOut{.draft_tokens = {}, .gpu_ms = 0.0};
    }
    auto& slot = eng->active_slot();
    const std::uint32_t d_clamped = std::min<std::uint32_t>(depth, eng->mtp.depth);
    eng->ensure_slot_kv_capacity(slot, slot.mtp_kv_pos + d_clamped + 4u, true);

    M5ScratchLayout L{};
    m5_ensure_exact_scratch(*eng, 1u, slot.mtp_kv_pos + d_clamped, L);
    const auto t0 = std::chrono::steady_clock::now();
    auto& s = *eng->stream;
    const auto& psos = mistral5_psos();
    id<MTLBuffer> sc = eng->scratch_buf;
    auto* ws3_ptr = static_cast<std::uint8_t*>(sc.contents) + L.ws3;

    rust::Vec<std::uint32_t> drafts;
    drafts.reserve(d_clamped);
    if (eng->tok_emb_gpu_ready && d_clamped <= 16u) {
      // Single-CB GPU-driven multi-step drafting (0 CPU<->GPU round-trips between steps!).
      m5_fill_cpu_embeds_conc(*eng, &first_token, 1u, ws3_ptr);
      s.begin();
      eng->sync_residency_and_attach_mtp(s);
      for (std::uint32_t step = 0u; step < d_clamped; ++step) {
        if (step > 0u) {
          m5_encode_embed_from_id(
              s, psos, *eng, eng->argmax_out_buf, std::size_t(step - 1u) * sizeof(std::uint32_t),
              sc, L.ws3);
        }
        id<MTLBuffer> h_src = (step == 0u) ? slot.saved_hidden_buf : slot.mtp_work_hidden;
        m5_encode_mtp_layer(
            s, psos, *eng, sc, L.ws3, h_src, 0u, slot.mtp_work_hidden, 0u,
            L, 1u, slot.mtp_kv_pos + step);
        m5_encode_draft_argmax(
            s, psos, *eng, slot.mtp_work_hidden, 0u, std::size_t(step) * sizeof(std::uint32_t));
      }
      s.commit_and_wait();
      const auto* am = static_cast<const std::uint32_t*>(eng->argmax_out_buf.contents);
      for (std::uint32_t step = 0u; step < d_clamped; ++step) drafts.push_back(am[step]);
    } else {
      std::uint32_t cur_tok = first_token;
      for (std::uint32_t step = 0u; step < d_clamped; ++step) {
        m5_fill_cpu_embeds_conc(*eng, &cur_tok, 1u, ws3_ptr);
        id<MTLBuffer> h_src = (step == 0u) ? slot.saved_hidden_buf : slot.mtp_work_hidden;
        s.begin();
        eng->sync_residency_and_attach_mtp(s);
        m5_encode_mtp_layer(
            s, psos, *eng, sc, L.ws3, h_src, 0u, slot.mtp_work_hidden, 0u,
            L, 1u, slot.mtp_kv_pos + step);
        m5_encode_draft_argmax(s, psos, *eng, slot.mtp_work_hidden, 0u, 0u);
        s.commit_and_wait();
        cur_tok = static_cast<const std::uint32_t*>(eng->argmax_out_buf.contents)[0];
        drafts.push_back(cur_tok);
      }
    }

    slot.mtp_step0_synced = (d_clamped >= 1u);
    const double wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return M5DraftOut{.draft_tokens = std::move(drafts), .gpu_ms = wall_ms};
  }
}

void oxil_metal_m5_commit_spec(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> accepted_tokens) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    auto& slot = eng->active_slot();
    const std::uint32_t k = static_cast<std::uint32_t>(accepted_tokens.size());
    if (k == 0u || k > slot.last_spec_len) {
      throw std::runtime_error("oxil-metal m5: invalid accepted_tokens count in commit_spec");
    }

    const std::size_t snap_idx = static_cast<std::size_t>(k - 1u);
    const std::size_t row_bytes = std::size_t(eng->dim) * 2u;
    const std::uint32_t start_i = (eng->mtp.enabled && slot.mtp_step0_synced) ? 1u : 0u;
    const std::uint32_t rem = (eng->mtp.enabled && k > start_i) ? (k - start_i) : 0u;

    if (eng->mtp.enabled) {
      eng->ensure_slot_kv_capacity(slot, slot.mtp_kv_pos + k + 4u, true);
    }

    M5ScratchLayout L{};
    if (rem > 0u) {
      m5_ensure_exact_scratch(*eng, rem, slot.mtp_kv_pos + k, L);
      m5_fill_cpu_embeds_conc(
          *eng, accepted_tokens.data() + start_i, rem,
          static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.ws3);
      auto* h_dst = static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.final_h;
      if (start_i == 0u) {
        std::memcpy(h_dst, slot.saved_hidden_buf.contents, row_bytes);
        if (rem > 1u) {
          std::memcpy(h_dst + row_bytes, slot.last_hidden_buf.contents, std::size_t(rem - 1u) * row_bytes);
        }
      } else {
        std::memcpy(h_dst, slot.last_hidden_buf.contents, std::size_t(rem) * row_bytes);
      }
    }

    if (!slot.gdp_states.empty() || rem > 0u) {
      auto& s = *eng->stream;
      const auto& psos = mistral5_psos();
      s.begin();
      if (eng->mtp.enabled) eng->sync_residency_and_attach_mtp(s);
      else if (!eng->stages.empty()) eng->sync_residency_and_attach_stage(s, 0u);
      m5_encode_gdp_commit_replay(s, psos, *eng, slot, k, snap_idx);
      if (rem > 0u) {
        m5_encode_mtp_layer(
            s, psos, *eng, eng->scratch_buf, L.ws3, eng->scratch_buf, L.final_h,
            slot.mtp_work_hidden, 0u, L, rem, slot.mtp_kv_pos + start_i);
      }
      s.commit_and_wait();
    }

    if (eng->mtp.enabled) {
      slot.mtp_kv_pos += k;
      slot.mtp_step0_synced = false;
    }
    slot.kv_pos += k;
    std::memcpy(
        slot.saved_hidden_buf.contents,
        static_cast<const std::uint8_t*>(slot.last_hidden_buf.contents) + snap_idx * row_bytes,
        row_bytes);
    slot.last_spec_len = 0u;
  }
}

M5DraftOut oxil_metal_m5_commit_spec_and_mtp_draft(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> accepted_tokens,
    std::uint32_t first_token,
    std::uint32_t depth) {
  @autoreleasepool {
    auto* eng = lookup_m5_engine(handle);
    if (!eng->mtp.enabled || depth == 0u) {
      oxil_metal_m5_commit_spec(handle, accepted_tokens);
      return M5DraftOut{.draft_tokens = {}, .gpu_ms = 0.0};
    }
    std::lock_guard<std::mutex> lk(eng->mu);
    auto& slot = eng->active_slot();
    const std::uint32_t k = static_cast<std::uint32_t>(accepted_tokens.size());
    if (k == 0u || k > slot.last_spec_len) {
      throw std::runtime_error("oxil-metal m5: invalid accepted_tokens count in commit_spec_and_mtp_draft");
    }

    const std::uint32_t d_clamped = std::min<std::uint32_t>(depth, eng->mtp.depth);
    const std::size_t snap_idx = static_cast<std::size_t>(k - 1u);
    const std::size_t row_bytes = std::size_t(eng->dim) * 2u;
    const std::uint32_t start_i = slot.mtp_step0_synced ? 1u : 0u;
    const std::uint32_t rem = (k > start_i) ? (k - start_i) : 0u;
    const std::uint32_t t_sync = rem + 1u;

    eng->ensure_slot_kv_capacity(slot, slot.mtp_kv_pos + k + d_clamped + 4u, true);
    M5ScratchLayout L{};
    m5_ensure_exact_scratch(*eng, t_sync, slot.mtp_kv_pos + k + d_clamped, L);
    const auto t0 = std::chrono::steady_clock::now();

    std::uint32_t sync_toks[8];
    for (std::uint32_t i = 0u; i < rem; ++i) sync_toks[i] = accepted_tokens[start_i + i];
    sync_toks[rem] = first_token;
    m5_fill_cpu_embeds_conc(
        *eng, sync_toks, t_sync,
        static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.ws3);

    auto* h_dst = static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L.final_h;
    const auto* lh_ptr = static_cast<const std::uint8_t*>(slot.last_hidden_buf.contents);
    if (rem > 0u) {
      if (start_i == 0u) {
        std::memcpy(h_dst, slot.saved_hidden_buf.contents, row_bytes);
        if (rem > 1u) std::memcpy(h_dst + row_bytes, lh_ptr, std::size_t(rem - 1u) * row_bytes);
      } else {
        std::memcpy(h_dst, lh_ptr, std::size_t(rem) * row_bytes);
      }
    }
    std::memcpy(h_dst + std::size_t(rem) * row_bytes, lh_ptr + snap_idx * row_bytes, row_bytes);

    auto& s = *eng->stream;
    const auto& psos = mistral5_psos();
    const bool fused_gpu_draft = eng->tok_emb_gpu_ready && d_clamped <= 16u;
    s.begin();
    eng->sync_residency_and_attach_mtp(s);
    m5_encode_gdp_commit_replay(s, psos, *eng, slot, k, snap_idx);
    m5_encode_mtp_layer(
        s, psos, *eng, eng->scratch_buf, L.ws3, eng->scratch_buf, L.final_h,
        slot.mtp_work_hidden, 0u, L, t_sync, slot.mtp_kv_pos + start_i);
    m5_encode_draft_argmax(s, psos, *eng, slot.mtp_work_hidden, std::size_t(rem) * row_bytes, 0u);
    if (fused_gpu_draft && d_clamped > 1u) {
      // Steps 1..d-1 chained inside the SAME command buffer via GPU `oxil_m5_embed_from_id`!
      for (std::uint32_t step = 1u; step < d_clamped; ++step) {
        m5_encode_embed_from_id(
            s, psos, *eng, eng->argmax_out_buf, std::size_t(step - 1u) * sizeof(std::uint32_t),
            eng->scratch_buf, L.ws3);
        const std::size_t h_off = (step == 1u) ? (std::size_t(rem) * row_bytes) : 0u;
        m5_encode_mtp_layer(
            s, psos, *eng, eng->scratch_buf, L.ws3, slot.mtp_work_hidden, h_off,
            slot.mtp_work_hidden, 0u, L, 1u, slot.mtp_kv_pos + k + step);
        m5_encode_draft_argmax(
            s, psos, *eng, slot.mtp_work_hidden, 0u, std::size_t(step) * sizeof(std::uint32_t));
      }
    }
    s.commit_and_wait();

    slot.kv_pos += k;
    slot.mtp_kv_pos += k;
    std::memcpy(slot.saved_hidden_buf.contents, lh_ptr + snap_idx * row_bytes, row_bytes);
    slot.last_spec_len = 0u;

    rust::Vec<std::uint32_t> drafts;
    drafts.reserve(d_clamped);
    if (fused_gpu_draft) {
      const auto* am = static_cast<const std::uint32_t*>(eng->argmax_out_buf.contents);
      for (std::uint32_t step = 0u; step < d_clamped; ++step) drafts.push_back(am[step]);
    } else {
      std::uint32_t cur_tok = static_cast<const std::uint32_t*>(eng->argmax_out_buf.contents)[0];
      drafts.push_back(cur_tok);
      if (d_clamped > 1u) {
        M5ScratchLayout L1{};
        m5_ensure_exact_scratch(*eng, 1u, slot.mtp_kv_pos + d_clamped, L1);
        auto* ws3_ptr = static_cast<std::uint8_t*>(eng->scratch_buf.contents) + L1.ws3;
        for (std::uint32_t step = 1u; step < d_clamped; ++step) {
          m5_fill_cpu_embeds_conc(*eng, &cur_tok, 1u, ws3_ptr);
          const std::size_t h_off = (step == 1u) ? (std::size_t(rem) * row_bytes) : 0u;
          s.begin();
          eng->sync_residency_and_attach_mtp(s);
          m5_encode_mtp_layer(
              s, psos, *eng, eng->scratch_buf, L1.ws3, slot.mtp_work_hidden, h_off,
              slot.mtp_work_hidden, 0u, L1, 1u, slot.mtp_kv_pos + step);
          m5_encode_draft_argmax(s, psos, *eng, slot.mtp_work_hidden, 0u, 0u);
          s.commit_and_wait();
          cur_tok = static_cast<const std::uint32_t*>(eng->argmax_out_buf.contents)[0];
          drafts.push_back(cur_tok);
        }
      }
    }

    slot.mtp_step0_synced = true;
    const double wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return M5DraftOut{.draft_tokens = std::move(drafts), .gpu_ms = wall_ms};
  }
}

void oxil_metal_m5_copy_last_hidden(std::uint64_t handle, rust::Slice<float> out_hidden) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  const auto& slot = eng->active_slot();
  const std::size_t n = std::min<std::size_t>(out_hidden.size(), eng->dim);
  const auto* src = static_cast<const std::uint16_t*>(slot.saved_hidden_buf.contents);
  for (std::size_t i = 0u; i < n; ++i) {
    const std::uint32_t u = static_cast<std::uint32_t>(src[i]) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    out_hidden[i] = f;
  }
}

}  // namespace oxil::metal
