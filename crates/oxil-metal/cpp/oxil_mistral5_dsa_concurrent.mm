#include "oxil_mistral5_runtime.hpp"
#include "oxil_mistral5_state.hpp"

#include <algorithm>
#include <cmath>

namespace oxil::metal {

namespace {

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

inline BufRef mk_ref(const M5BufRef& r) {
  return mk_buf(r.buf, r.off);
}

struct M5DsaConcParamsHost {
  std::uint32_t T, pos_start, total_kv, n_heads, head_dim, idx_heads, idx_dim, topk, kv_mode, use_sparse;
  float attn_scale, idx_w_scale, ln_eps;
  std::uint32_t split_k, pad0, pad1;
};

struct M5DsaWideFusedHost {
  std::uint32_t T, D, num_streams, has_extra, has_read2, pad0;
  float max_forget, eps;
};

struct M5DsaRouterHost {
  std::uint32_t T, num_experts, top_k, bias_on_score;
  float routed_scale, pad0;
};

struct M5DsaMoeHost {
  std::uint32_t T, top_k, latent_dim, inter_dim;
  float clamp_scale, inv_clamp;
  std::uint32_t num_experts, fitq_w2_splitk;
};

struct M5DsaFitqRotHost {
  std::uint32_t M, K, top_k_div, is_w2, out_is_f32, shared_isign;
};

struct M5DsaFitqExecHost {
  std::uint32_t K, N, split_k, x_is_f32;
  float clamp_scale, inv_clamp;
  std::uint32_t x_slot_div, pad0;
};

void encode_post_dsa_norm(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5DsaMoeConcDesc& d,
    id<MTLBuffer> sc,
    const M5ScratchLayout& L,
    std::uint32_t T) {
  if (d.is_mtp) {
    m5_encode_rmsnorm(
        s, psos, sc, L.upd1, sc, L.streams, d.ffn_norm, sc, L.norm1, T, e.dim, true, e.norm_eps);
    return;
  }
  const M5DsaWideFusedHost wfp{
      T, e.dim, e.num_residuals, 0u, 0u, 0u, e.wide_max_forget, e.norm_eps};
  s.set_pipeline(psos.wide_write_read_norm);
  s.set_buffer(mk_buf(sc, L.streams), 0u);
  s.set_buffer(mk_buf(sc, L.upd1), 1u);
  s.set_buffer(mk_buf(sc, L.upd1), 2u);
  s.set_buffer(mk_ref(d.attn_write_logit), 3u);
  s.set_buffer(mk_ref(d.attn_ret_logit), 4u);
  s.set_buffer(mk_ref(d.ffn_read_logit), 5u);
  s.set_buffer(mk_ref(d.ffn_norm), 6u);
  s.set_buffer(mk_buf(sc, L.norm1), 7u);
  s.set_buffer(mk_ref(d.ffn_read_logit), 8u);
  s.set_buffer(mk_ref(d.ffn_norm), 9u);
  s.set_buffer(mk_buf(sc, L.upd2), 10u);
  s.set_bytes(&wfp, sizeof(wfp), 11u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
}

void encode_moe_reduce_rmsnorm(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5BufRef& latent_norm,
    id<MTLBuffer> sc,
    const M5ScratchLayout& L,
    std::uint32_t T) {
  struct { std::uint32_t T, top_k, latent_dim; float eps; } rnp{
      T, e.moe_top_k, e.moe_latent_dim, e.norm_eps};
  s.set_pipeline(psos.moe_w2_reduce_rmsnorm);
  s.set_buffer(mk_buf(sc, L.mws_slot_out), 0u);
  s.set_buffer(mk_ref(latent_norm), 1u);
  s.set_buffer(mk_buf(sc, L.mws_routed_norm), 2u);
  s.set_bytes(&rnp, sizeof(rnp), 3u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
}

}  // namespace

// Concurrent DSA || Shortcut Latent MoE execution for `T <= 4` across BOTH trunk DSA+MoE blocks
// AND the MTP draft layer (supporting Q3, MXFP4, and FITQ `oQh v2`!).
// Overlaps ALL low-occupancy DSA stages (`kv_write`, `idx_k_write`, `idx_scores`, `topk_select`,
// `attn_splitk`, `attn_reduce`, `wo`) with Shortcut MoE (`gate/down`, `router`, `w1`, `w2`,
// `w2_reduce_rmsnorm`) using 100% disjoint `L.mws_*` / `L.dedup_*` / `L.fitq_rot` scratch!
// On exit: `L.upd1` holds routed MoE output, `L.upd2` holds shared expert output, and `L.streams`
// has already applied the DSA residual write.
void m5_encode_dsa_and_moe_concurrent(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5DsaMoeConcDesc& d,
    const M5ScratchLayout& L,
    std::uint32_t T,
    std::uint32_t pos_start) {
  id<MTLBuffer> sc = e.scratch_buf;
  const std::uint32_t total_kv = pos_start + T;
  const bool run_sparse = d.has_indexer && d.use_sparse && (total_kv > e.dsa_topk);
  const std::uint32_t n_keys = run_sparse ? e.dsa_topk : total_kv;
  const std::uint32_t split_k = std::clamp<std::uint32_t>((n_keys + 127u) / 128u, 1u, 16u);
  const M5DsaConcParamsHost dp{
      T, pos_start, total_kv, e.n_heads, e.head_dim, e.dsa_idx_heads, e.dsa_idx_dim,
      e.dsa_topk, e.kv_mode, run_sparse ? 1u : 0u,
      1.0f / std::sqrt(static_cast<float>(e.head_dim)),
      1.0f / std::sqrt(static_cast<float>(e.dsa_idx_dim * e.dsa_idx_heads)),
      e.dsa_ln_eps, split_k, 0u, 0u};

  const bool is_fitq = (d.expert_format == 2u);
  const bool is_q3 = (d.expert_format == 1u);
  const std::uint32_t M = T * e.moe_top_k;
  const std::uint32_t w1_rot_m = d.fitq_shared_w1_isign ? T : M;
  const std::uint32_t w1_slot_div = d.fitq_shared_w1_isign ? e.moe_top_k : 1u;
  const M5DsaMoeHost mp{
      T, e.moe_top_k, e.moe_latent_dim, e.moe_inter_dim,
      e.relu2_clamp, 1.0f / e.relu2_clamp, e.moe_num_experts, is_fitq ? 1u : 0u};
  const M5DsaRouterHost rp{
      T, e.moe_num_experts, e.moe_top_k, e.moe_bias_on_score ? 1u : 0u, e.moe_routed_scale, 0u};

  const M5FitqBasePsos* fbase = nullptr;
  const M5FitqExecPsos* fw1 = nullptr;
  const M5FitqExecPsos* fw2 = nullptr;
  const M5FitqExecPsos* fw1_s = nullptr;
  const M5FitqExecPsos* fw2_s = nullptr;
  bool fitq_dual = false;
  const bool fitq_small_rot1 = ((e.moe_latent_dim % 512u) != 0u);
  if (is_fitq) {
    const bool std_hw = (((e.moe_latent_dim >> 4u) & 31u) == 16u) && (((e.moe_inter_dim >> 4u) & 31u) == 0u);
    fitq_dual = (std_hw && T >= 2u);
    const int exec_mode = !std_hw ? 3 : ((T >= 2u) ? 2 : 0);
    fbase = &m5_fitq_base_psos();
    fw1 = &m5_fitq_exec_psos(d.fitq_w1_code, exec_mode);
    fw2 = (d.fitq_w2_code == d.fitq_w1_code) ? fw1 : &m5_fitq_exec_psos(d.fitq_w2_code, exec_mode);
    fw1_s = fitq_dual ? &m5_fitq_exec_psos(d.fitq_w1_code, 0) : fw1;
    fw2_s = fitq_dual ? ((d.fitq_w2_code == d.fitq_w1_code) ? fw1_s : &m5_fitq_exec_psos(d.fitq_w2_code, 0)) : fw2;
  }

  auto enc_moe_a = [&]() {
    if (is_fitq) {
      s.set_pipeline(psos.moe_bucket_compact);
      s.set_buffer(mk_buf(sc, L.mws_ids), 0u); s.set_buffer(mk_buf(sc, L.dedup_eids), 1u);
      s.set_buffer(mk_buf(sc, L.dedup_offs), 2u); s.set_buffer(mk_buf(sc, L.dedup_slots), 3u);
      s.set_buffer(mk_buf(sc, L.dedup_ind), 4u); s.set_bytes(&mp, sizeof(mp), 5u);
      s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
      const M5DsaFitqRotHost rp1{
          w1_rot_m, e.moe_latent_dim, d.fitq_shared_w1_isign ? 0u : e.moe_top_k, 0u, 0u,
          d.fitq_shared_w1_isign ? 1u : 0u};
      s.set_pipeline(fitq_small_rot1 ? fbase->rot_pairs_sm : fbase->rot_pairs);
      s.set_buffer(mk_buf(sc, L.mws_lat), 0u); s.set_buffer(mk_buf(sc, L.mws_ids), 1u);
      s.set_buffer(mk_buf(d.expert_ptrs_buf), 2u); s.set_buffer(mk_buf(sc, L.fitq_rot), 3u);
      s.set_bytes(&rp1, sizeof(rp1), 4u);
      s.dispatch(MTLSizeMake(1u, w1_rot_m, 1u), MTLSizeMake(256u, 1u, 1u));
    } else if (T >= 2u) {
      s.set_pipeline(psos.moe_bucket_compact);
      s.set_buffer(mk_buf(sc, L.mws_ids), 0u); s.set_buffer(mk_buf(sc, L.dedup_eids), 1u);
      s.set_buffer(mk_buf(sc, L.dedup_offs), 2u); s.set_buffer(mk_buf(sc, L.dedup_slots), 3u);
      s.set_buffer(mk_buf(sc, L.dedup_ind), 4u); s.set_bytes(&mp, sizeof(mp), 5u);
      s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    } else {
      s.set_pipeline(is_q3 ? psos.moe_w1_q3 : psos.moe_w1_mxfp4);
      s.set_buffer(mk_buf(sc, L.mws_lat), 0u); s.set_buffer(mk_buf(sc, L.mws_ids), 1u);
      s.set_buffer(mk_buf(d.expert_ptrs_buf), 2u); s.set_buffer(mk_buf(sc, L.mws_mid), 3u);
      s.set_bytes(&mp, sizeof(mp), 4u);
      s.dispatch(MTLSizeMake((e.moe_inter_dim + 31u) / 32u, e.moe_top_k, T), MTLSizeMake(128u, 1u, 1u));
    }
  };
  auto enc_moe_b = [&]() {
    if (is_fitq) {
      const M5DsaFitqExecHost ep1{
          e.moe_latent_dim, e.moe_inter_dim, 1u, 0u, e.relu2_clamp, 1.0f / e.relu2_clamp, w1_slot_div, 0u};
      auto run_w1 = [&](id<MTLComputePipelineState> pso, std::size_t eo, std::size_t oo, std::size_t io) {
        s.set_pipeline(pso);
        s.set_buffer(mk_buf(sc, L.fitq_rot), 0u); s.set_buffer(mk_buf(sc, L.dedup_eids + eo), 1u);
        s.set_buffer(mk_buf(sc, L.dedup_offs + oo), 2u); s.set_buffer(mk_buf(sc, L.dedup_slots), 3u);
        s.set_buffer(mk_buf(d.expert_ptrs_buf), 4u); s.set_buffer(mk_buf(sc, L.mws_mid), 5u);
        s.set_bytes(&ep1, sizeof(ep1), 6u);
        s.dispatch_indirect(mk_buf(sc, L.dedup_ind + io), MTLSizeMake(256u, 1u, 1u));
      };
      if (fitq_dual) {
        run_w1(fw1_s->w1, 0u, 0u, 64u);
        run_w1(fw1->w1, 2048u, 2304u, 80u);
      } else {
        run_w1(fw1->w1, 0u, 0u, 32u);
      }
    } else if (T >= 2u) {
      s.set_pipeline(is_q3 ? psos.moe_w1_q3_dedup : psos.moe_w1_mxfp4_dedup);
      s.set_buffer(mk_buf(sc, L.mws_lat), 0u); s.set_buffer(mk_buf(sc, L.dedup_eids), 1u);
      s.set_buffer(mk_buf(sc, L.dedup_offs), 2u); s.set_buffer(mk_buf(sc, L.dedup_slots), 3u);
      s.set_buffer(mk_buf(d.expert_ptrs_buf), 4u); s.set_buffer(mk_buf(sc, L.mws_mid), 5u);
      s.set_bytes(&mp, sizeof(mp), 6u);
      s.dispatch_indirect(mk_buf(sc, L.dedup_ind), MTLSizeMake(128u, 1u, 1u));
    } else {
      s.set_pipeline(is_q3 ? psos.moe_w2_q3_par : psos.moe_w2_mxfp4_par);
      s.set_buffer(mk_buf(sc, L.mws_mid), 0u); s.set_buffer(mk_buf(sc, L.mws_ids), 1u);
      s.set_buffer(mk_buf(sc, L.mws_w), 2u); s.set_buffer(mk_buf(d.expert_ptrs_buf), 3u);
      s.set_buffer(mk_buf(sc, L.mws_slot_out), 4u); s.set_bytes(&mp, sizeof(mp), 5u);
      s.dispatch(MTLSizeMake((e.moe_latent_dim + 7u) / 8u, e.moe_top_k, T), MTLSizeMake(128u, 1u, 1u));
    }
  };
  auto enc_moe_c = [&]() {
    if (is_fitq) {
      const M5DsaFitqRotHost rp2{M, e.moe_inter_dim, 0u, 1u, 0u, 0u};
      s.set_pipeline(fbase->rot_pairs);
      s.set_buffer(mk_buf(sc, L.mws_mid), 0u); s.set_buffer(mk_buf(sc, L.mws_ids), 1u);
      s.set_buffer(mk_buf(d.expert_ptrs_buf), 2u); s.set_buffer(mk_buf(sc, L.fitq_rot), 3u);
      s.set_bytes(&rp2, sizeof(rp2), 4u);
      s.dispatch(MTLSizeMake(1u, M, 1u), MTLSizeMake(256u, 1u, 1u));
    } else if (T >= 2u) {
      s.set_pipeline(is_q3 ? psos.moe_w2_q3_dedup : psos.moe_w2_mxfp4_dedup);
      s.set_buffer(mk_buf(sc, L.mws_mid), 0u); s.set_buffer(mk_buf(sc, L.mws_w), 1u);
      s.set_buffer(mk_buf(sc, L.dedup_eids), 2u); s.set_buffer(mk_buf(sc, L.dedup_offs), 3u);
      s.set_buffer(mk_buf(sc, L.dedup_slots), 4u); s.set_buffer(mk_buf(d.expert_ptrs_buf), 5u);
      s.set_buffer(mk_buf(sc, L.mws_slot_out), 6u); s.set_bytes(&mp, sizeof(mp), 7u);
      s.dispatch_indirect(mk_buf(sc, L.dedup_ind + 16u), MTLSizeMake(128u, 1u, 1u));
    } else {
      encode_moe_reduce_rmsnorm(s, psos, e, d.moe_latent_norm, sc, L, T);
    }
  };
  auto enc_moe_d = [&]() {
    if (is_fitq) {
      const M5DsaFitqExecHost ep2{
          e.moe_inter_dim, e.moe_latent_dim, 1u, 0u, e.relu2_clamp, 1.0f / e.relu2_clamp, 1u, 0u};
      auto run_w2 = [&](id<MTLComputePipelineState> pso, std::size_t eo, std::size_t oo, std::size_t io) {
        s.set_pipeline(pso);
        s.set_buffer(mk_buf(sc, L.fitq_rot), 0u); s.set_buffer(mk_buf(sc, L.mws_w), 1u);
        s.set_buffer(mk_buf(sc, L.dedup_eids + eo), 2u); s.set_buffer(mk_buf(sc, L.dedup_offs + oo), 3u);
        s.set_buffer(mk_buf(sc, L.dedup_slots), 4u); s.set_buffer(mk_buf(d.expert_ptrs_buf), 5u);
        s.set_buffer(mk_buf(sc, L.mws_slot_out), 6u); s.set_bytes(&ep2, sizeof(ep2), 7u);
        s.dispatch_indirect(mk_buf(sc, L.dedup_ind + io), MTLSizeMake(256u, 1u, 1u));
      };
      if (fitq_dual) {
        run_w2(fw2_s->w2, 0u, 0u, 96u);
        run_w2(fw2->w2, 2048u, 2304u, 112u);
      } else {
        run_w2(fw2->w2, 0u, 0u, 48u);
      }
    } else if (T >= 2u) {
      encode_moe_reduce_rmsnorm(s, psos, e, d.moe_latent_norm, sc, L, T);
    }
  };
  auto enc_dsa_attn = [&]() {
    if (split_k == 1u) {
      s.set_pipeline(psos.dsa_attn_mqa_prefill);
      s.set_buffer(mk_buf(sc, L.ws0), 0u);
      s.set_buffer(mk_buf(d.cache.kv_buf), 1u);
      s.set_buffer(mk_buf(sc, L.ws9), 2u);
      s.set_buffer(mk_buf(sc, L.ws1), 3u);
      s.set_bytes(&dp, sizeof(dp), 4u);
      s.dispatch(MTLSizeMake((e.n_heads + 15u) / 16u, T, 1u), MTLSizeMake(256u, 1u, 1u));
    } else {
      s.set_pipeline(psos.dsa_attn_splitk);
      s.set_buffer(mk_buf(sc, L.ws0), 0u);
      s.set_buffer(mk_buf(d.cache.kv_buf), 1u);
      s.set_buffer(mk_buf(sc, L.ws9), 2u);
      s.set_buffer(mk_buf(sc, L.ws10), 3u);
      s.set_buffer(mk_buf(sc, L.ws11), 4u);
      s.set_buffer(mk_buf(sc, L.ws12), 5u);
      s.set_bytes(&dp, sizeof(dp), 6u);
      s.dispatch(MTLSizeMake(split_k, (e.n_heads + 7u) / 8u, T), MTLSizeMake(128u, 1u, 1u));
    }
  };
  auto enc_dsa_reduce = [&]() {
    if (split_k > 1u) {
      s.set_pipeline(psos.dsa_attn_reduce);
      s.set_buffer(mk_buf(sc, L.ws10), 0u);
      s.set_buffer(mk_buf(sc, L.ws11), 1u);
      s.set_buffer(mk_buf(sc, L.ws12), 2u);
      s.set_buffer(mk_buf(sc, L.ws1), 3u);
      s.set_bytes(&dp, sizeof(dp), 4u);
      s.dispatch(MTLSizeMake(e.n_heads, T, 1u), MTLSizeMake(256u, 1u, 1u));
    }
  };

  // Wave 1: DSA Q/K/V (+ indexer wk/wproj/layernorm) || MoE gate + down.
  m5_encode_linear(s, psos, sc, L.norm1, d.dsa_wq, sc, L.ws0, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, d.dsa_wk, sc, L.ws1, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, d.dsa_wv, sc, L.ws2, T, false, false, e.relu2_clamp);
  if (d.has_indexer) {
    m5_encode_linear(s, psos, sc, L.norm1, d.idx_wk, sc, L.ws6, T, false, false, e.relu2_clamp);
    m5_encode_linear(s, psos, sc, L.norm1, d.idx_w_proj, sc, L.ws7, T, false, false, e.relu2_clamp);
    if (run_sparse) {
      const std::uint32_t D = e.dim;
      const float eps = e.dsa_ln_eps;
      s.set_pipeline(psos.layernorm);
      s.set_buffer(mk_buf(sc, L.norm1), 0u); s.set_buffer(mk_ref(d.idx_q_ln_w), 1u);
      s.set_buffer(mk_ref(d.idx_q_ln_b), 2u); s.set_buffer(mk_buf(sc, L.ws3), 3u);
      s.set_bytes(&T, sizeof(T), 4u); s.set_bytes(&D, sizeof(D), 5u);
      s.set_bytes(&eps, sizeof(eps), 6u);
      s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    }
  }
  m5_encode_linear(s, psos, sc, L.norm2, d.moe_gate, sc, L.mws_gate, T, false, true, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm2, d.moe_down, sc, L.mws_lat, T, false, false, e.relu2_clamp);
  s.barrier();

  // Wave 2: DSA kv_write (+ idx_k_write + idx_wq_b) || MoE router.
  s.set_pipeline(psos.dsa_kv_write);
  s.set_buffer(mk_buf(sc, L.ws1), 0u); s.set_buffer(mk_buf(sc, L.ws2), 1u);
  s.set_buffer(mk_buf(d.cache.kv_buf), 2u); s.set_bytes(&dp, sizeof(dp), 3u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  if (d.has_indexer) {
    s.set_pipeline(psos.dsa_idx_k_write);
    s.set_buffer(mk_buf(sc, L.ws6), 0u); s.set_buffer(mk_ref(d.idx_k_ln_w), 1u);
    s.set_buffer(mk_ref(d.idx_k_ln_b), 2u); s.set_buffer(mk_buf(sc, L.ws7), 3u);
    s.set_buffer(mk_buf(d.cache.idx_k_buf), 4u); s.set_buffer(mk_buf(sc, L.ws8), 5u);
    s.set_bytes(&dp, sizeof(dp), 6u);
    s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    if (run_sparse) {
      m5_encode_linear(s, psos, sc, L.ws3, d.idx_wq_b, sc, L.ws4, T, false, false, e.relu2_clamp);
    }
  }
  s.set_pipeline(psos.moe_router);
  s.set_buffer(mk_buf(sc, L.mws_gate), 0u); s.set_buffer(mk_ref(d.moe_router_bias_f32), 1u);
  s.set_buffer(mk_buf(sc, L.mws_ids), 2u); s.set_buffer(mk_buf(sc, L.mws_w), 3u);
  s.set_bytes(&rp, sizeof(rp), 4u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  if (run_sparse) {
    M5DsaConcParamsHost dp_sub = dp;
    dp_sub.pad0 = 0u;
    dp_sub.pad1 = T;
    // Wave 3: DSA idx_scores || MoE A.
    s.set_pipeline(psos.dsa_idx_scores);
    s.set_buffer(mk_buf(sc, L.ws4), 0u); s.set_buffer(mk_buf(sc, L.ws8), 1u);
    s.set_buffer(mk_buf(d.cache.idx_k_buf), 2u); s.set_buffer(mk_buf(e.dsa_scores_buf), 3u);
    s.set_bytes(&dp_sub, sizeof(dp_sub), 4u);
    s.dispatch(MTLSizeMake((total_kv + 63u) / 64u, (T + 3u) / 4u, 1u), MTLSizeMake(128u, 1u, 1u));
    enc_moe_a();
    s.barrier();

    // Wave 4: DSA topk_select || MoE B.
    s.set_pipeline(psos.dsa_topk_select);
    s.set_buffer(mk_buf(e.dsa_scores_buf), 0u); s.set_buffer(mk_buf(sc, L.ws9), 1u);
    s.set_bytes(&dp_sub, sizeof(dp_sub), 2u);
    s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    enc_moe_b();
    s.barrier();

    // Wave 5: DSA attn || MoE C.
    enc_dsa_attn();
    enc_moe_c();
    s.barrier();

    // Wave 6: DSA reduce || MoE D.
    enc_dsa_reduce();
    enc_moe_d();
    s.barrier();

    // Wave 7: DSA wo (-> L.upd1) || FITQ reduce_rmsnorm.
    m5_encode_linear(s, psos, sc, L.ws1, d.dsa_wo, sc, L.upd1, T, false, false, e.relu2_clamp);
    if (is_fitq) encode_moe_reduce_rmsnorm(s, psos, e, d.moe_latent_norm, sc, L, T);
    s.barrier();

    // Wave 8: Post-DSA residual write + ffn_norm (-> L.norm1).
    encode_post_dsa_norm(s, psos, e, d, sc, L, T);
    s.barrier();

    // Wave 9: shared_w1 (-> L.ws1) || moe_up (-> L.upd1).
    m5_encode_linear(s, psos, sc, L.norm1, d.shared_w1, sc, L.ws1, T, true, false, e.relu2_clamp);
    m5_encode_linear(s, psos, sc, L.mws_routed_norm, d.moe_up, sc, L.upd1, T, false, false, e.relu2_clamp);
    s.barrier();

    // Wave 10: shared_w2 (-> L.upd2).
    m5_encode_linear(s, psos, sc, L.ws1, d.shared_w2, sc, L.upd2, T, false, false, e.relu2_clamp);
    s.barrier();
  } else {
    // Dense short-context path (`total_kv <= dsa_topk`): only 8 barriers total!
    // Wave 3: DSA attn || MoE A.
    enc_dsa_attn();
    enc_moe_a();
    s.barrier();

    // Wave 4: DSA reduce || MoE B.
    enc_dsa_reduce();
    enc_moe_b();
    s.barrier();

    // Wave 5: DSA wo (-> L.upd1) || MoE C.
    m5_encode_linear(s, psos, sc, L.ws1, d.dsa_wo, sc, L.upd1, T, false, false, e.relu2_clamp);
    enc_moe_c();
    s.barrier();

    // Wave 6: Post-DSA norm (-> L.norm1) || MoE D.
    encode_post_dsa_norm(s, psos, e, d, sc, L, T);
    enc_moe_d();
    s.barrier();

    if (is_fitq) {
      // Wave 7: shared_w1 || FITQ reduce_rmsnorm.
      m5_encode_linear(s, psos, sc, L.norm1, d.shared_w1, sc, L.ws1, T, true, false, e.relu2_clamp);
      encode_moe_reduce_rmsnorm(s, psos, e, d.moe_latent_norm, sc, L, T);
      s.barrier();
      // Wave 8: shared_w2 || moe_up.
      m5_encode_linear(s, psos, sc, L.ws1, d.shared_w2, sc, L.upd2, T, false, false, e.relu2_clamp);
      m5_encode_linear(s, psos, sc, L.mws_routed_norm, d.moe_up, sc, L.upd1, T, false, false, e.relu2_clamp);
      s.barrier();
    } else {
      // Wave 7: shared_w1 || moe_up.
      m5_encode_linear(s, psos, sc, L.norm1, d.shared_w1, sc, L.ws1, T, true, false, e.relu2_clamp);
      m5_encode_linear(s, psos, sc, L.mws_routed_norm, d.moe_up, sc, L.upd1, T, false, false, e.relu2_clamp);
      s.barrier();
      // Wave 8: shared_w2.
      m5_encode_linear(s, psos, sc, L.ws1, d.shared_w2, sc, L.upd2, T, false, false, e.relu2_clamp);
      s.barrier();
    }
  }
}

}  // namespace oxil::metal
