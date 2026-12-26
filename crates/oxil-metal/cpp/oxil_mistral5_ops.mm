#include "oxil_mistral5_runtime.hpp"
#include "oxil_attn_nax.hpp"
#include "oxil_nax_reg.hpp"

#include <algorithm>
#include <cmath>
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

inline std::size_t align256(std::size_t n) {
  return (n + 255u) & ~std::size_t(255u);
}

struct M5EmbedParamsHost {
  std::uint32_t T, D, num_streams, pad0;
};

struct M5NormParamsHost {
  std::uint32_t T, D, add_residual, pad0;
  float eps, pad1;
};

struct M5ArgmaxParamsHost {
  std::uint32_t T, V, n_blocks, pad0;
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

struct M5RouterParamsHost {
  std::uint32_t T, num_experts, top_k, bias_on_score;
  float routed_scale, pad0;
};

struct M5MoeParamsHost {
  std::uint32_t T, top_k, latent_dim, inter_dim;
  float clamp_scale, inv_clamp;
  std::uint32_t pad0, pad1;
};

M5ScratchLayout compute_scratch_layout(
    const Mistral5EngineImpl& e, std::uint32_t T, bool is_batch_decode) {
  M5ScratchLayout L{};
  const std::size_t D = e.dim;
  const std::size_t H = e.gdp_heads;
  const std::size_t HH = e.gdp_hh;
  std::size_t cur = 0u;
  auto alloc = [&](std::size_t bytes) {
    const std::size_t off = cur;
    cur = align256(cur + bytes);
    return off;
  };
  L.streams = alloc(std::size_t(T) * e.num_residuals * D * 2u);
  L.norm1 = alloc(std::size_t(T) * D * 2u);
  L.norm2 = alloc(std::size_t(T) * D * 2u);
  L.upd1 = alloc(std::size_t(T) * D * 2u);
  L.upd2 = alloc(std::size_t(T) * D * 2u);
  L.final_h_prev = cur;
  L.final_h = cur + D * 2u;
  cur = align256(L.final_h + std::size_t(T) * D * 2u);

  const std::size_t sk = (is_batch_decode || T < 16u) ? 16u : 1u;
  const std::size_t dsa_q_dim = std::size_t(e.n_heads) * e.head_dim;
  const std::size_t moe_lat_all = std::size_t(e.moe_top_k) * e.moe_latent_dim;
  L.ws0 = alloc(std::max<std::size_t>(std::size_t(T) * H * 128u * 2u, std::size_t(T) * dsa_q_dim * 2u));
  L.ws1 = alloc(std::max<std::size_t>(
      std::max<std::size_t>(std::size_t(T) * H * HH * 128u * 2u, std::size_t(T) * e.hidden_dim * 2u),
      std::max<std::size_t>(std::size_t(T) * moe_lat_all * 2u, std::size_t(T) * dsa_q_dim * 2u)));
  L.ws2 = alloc(std::max<std::size_t>(std::size_t(T) * H * HH * 64u * 2u, std::size_t(T) * e.moe_top_k * e.moe_inter_dim * 2u));
  L.ws3 = alloc(std::max<std::size_t>(std::size_t(T) * H * 64u * 2u, std::size_t(T) * D * 2u));
  L.ws4 = alloc(std::max<std::size_t>(std::size_t(T) * H * 2u, std::size_t(T) * 2u * D * 2u));
  L.ws5 = alloc(std::max<std::size_t>(std::size_t(T) * H * HH * 2u, std::size_t(T) * e.moe_num_experts * 4u));
  L.ws6 = alloc(std::size_t(T) * H * 128u * 2u);
  L.ws7 = alloc(std::size_t(T) * H * HH * 128u * 2u);
  L.ws8 = alloc(std::size_t(T) * H * HH * 64u * 2u);
  L.ws9 = alloc(std::max<std::size_t>(std::size_t(T) * e.dsa_topk * 4u, std::size_t(T) * H * 4u));
  L.ws10 = alloc(std::max<std::size_t>(std::size_t(T) * e.n_heads * sk * e.head_dim * 4u, std::size_t(T) * H * HH * 4u));
  L.ws11 = alloc(std::max<std::size_t>(std::size_t(T) * e.n_heads * sk * 4u, std::size_t(T) * 4096u * 2u));
  L.ws12 = alloc(std::max<std::size_t>(std::size_t(T) * e.n_heads * sk * 4u, std::size_t(T) * 4096u * 2u));
  // Compact active-expert dedup tables (used for T = 2..15 & FITQ single||multi / Batching).
  // `dedup_eids` holds `[0..512)` combined/single + `[512..1024)` multi; `dedup_offs` holds
  // `[0..513)` + `[576..1089)`; `dedup_ind` holds 8 x 16-byte aligned indirect dispatch args.
  L.dedup_eids = alloc(std::max<std::size_t>(1024u, std::size_t(e.moe_num_experts) * 2u) * sizeof(std::uint32_t));
  L.dedup_offs = alloc(std::max<std::size_t>(1152u, std::size_t(e.moe_num_experts) * 2u + 128u) * sizeof(std::uint32_t));
  L.dedup_slots = alloc(std::size_t(T) * e.moe_top_k * sizeof(std::uint32_t));
  L.dedup_ind = alloc(128u);  // 8 x 16-byte aligned indirect dispatch args
  // FITQ decode FP16 (`half4`) x_rot scratch (T <= 15, plus T == 16 when sync_mtp_prefill runs T-1=15).
  const std::size_t t_fitq_rot =
      (T <= 15u) ? std::size_t(T) : ((T == 16u && e.mtp.enabled) ? 15u : 0u);
  const std::size_t fitq_rot_bytes =
      (t_fitq_rot > 0u)
          ? (t_fitq_rot * e.moe_top_k * std::max<std::size_t>(e.moe_inter_dim, e.moe_latent_dim) * 2u)
          : 256u;
  L.fitq_rot = alloc(fitq_rot_bytes);
  L.fitq_splitk = alloc(256u);
  // Dedicated non-aliasing Shortcut MoE scratch for concurrent MoE || Mixer execution (`T <= 4`).
  const std::size_t t_conc = std::min<std::size_t>(T, 4u);
  L.mws_gate = alloc(t_conc * e.moe_num_experts * sizeof(float));
  L.mws_lat = alloc(t_conc * e.moe_latent_dim * 2u);
  L.mws_ids = alloc(t_conc * e.moe_top_k * sizeof(std::uint32_t));
  L.mws_w = alloc(t_conc * e.moe_top_k * sizeof(float));
  L.mws_mid = alloc(t_conc * e.moe_top_k * e.moe_inter_dim * 2u);
  L.mws_slot_out = alloc(t_conc * e.moe_top_k * e.moe_latent_dim * 2u);
  L.mws_routed = alloc(t_conc * e.moe_latent_dim * 2u);
  L.mws_routed_norm = alloc(t_conc * e.moe_latent_dim * 2u);
  L.total_bytes = cur;
  return L;
}

}  // namespace

void m5_ensure_exact_scratch(
    Mistral5EngineImpl& e, std::uint32_t T, std::uint32_t total_kv, M5ScratchLayout& L,
    bool is_batch_decode) {
  L = compute_scratch_layout(e, T, is_batch_decode);
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::size_t need = (L.total_bytes + 16383u) & ~std::size_t(16383u);
  if (e.scratch_cap < need) {
    id<MTLBuffer> nb = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    if (!nb) throw std::runtime_error("oxil-metal m5: scratch alloc failed");
    e.scratch_buf = nb;
    e.scratch_cap = need;
#if OXIL_HAS_METAL32_SDK
    e.engine_res_dirty = true;
#endif
  }
  constexpr std::size_t kDsaShrinkMin = 32ULL * 1024ULL * 1024ULL;
  constexpr std::size_t kDsaMaxScoresBytes = 128ULL * 1024ULL * 1024ULL;
  if (total_kv > e.dsa_topk) {
    // Dynamic sub-tile: 1 single pass for `total_kv <= 32K` (zero extra barriers or idx_k reloads!),
    // scaling down to `T_sub = 64` at 500K so `dsa_scores_buf` stays strictly `<= 128 MiB`!
    const std::size_t max_t = kDsaMaxScoresBytes / (std::size_t(total_kv) * sizeof(float));
    const std::size_t t_cap = (max_t >= T)
        ? std::size_t(T)
        : std::max<std::size_t>(16u, std::min<std::size_t>(T, max_t & ~std::size_t(15u)));
    const std::size_t sc_need =
        ((t_cap * std::size_t(total_kv) * sizeof(float)) + 16383u) & ~std::size_t(16383u);
    const bool shrink = (T <= 8u && e.dsa_scores_cap > kDsaShrinkMin && sc_need * 4u <= e.dsa_scores_cap);
    if (e.dsa_scores_cap < sc_need || shrink) {
      std::size_t alloc_sz = sc_need;
      if (!shrink && e.dsa_scores_cap > 0u) {
        alloc_sz = std::max<std::size_t>(
            sc_need, std::min<std::size_t>(e.dsa_scores_cap * 2u, 256ULL << 20));
      }
      e.dsa_scores_buf = nil;
      e.dsa_scores_cap = 0;
#if OXIL_HAS_METAL32_SDK
      e.engine_res_dirty = true;
#endif
      id<MTLBuffer> nb = [dev newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
      if (!nb) throw std::runtime_error("oxil-metal m5: dsa_scores alloc failed");
      e.dsa_scores_buf = nb;
      e.dsa_scores_cap = alloc_sz;
    }
  } else if (T <= 8u && e.dsa_scores_cap > kDsaShrinkMin) {
    e.dsa_scores_buf = nil;
    e.dsa_scores_cap = 0;
#if OXIL_HAS_METAL32_SDK
    e.engine_res_dirty = true;
#endif
  }
}

void m5_encode_rmsnorm(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    id<MTLBuffer> x_buf, std::size_t x_off,
    id<MTLBuffer> res_buf, std::size_t res_off,
    const M5BufRef& w,
    id<MTLBuffer> out_buf, std::size_t out_off,
    std::uint32_t T, std::uint32_t D, bool add_res, float eps) {
  const M5NormParamsHost np{T, D, add_res ? 1u : 0u, 0u, eps, 0.0f};
  s.set_pipeline(psos.rmsnorm);
  s.set_buffer(mk_buf(x_buf, x_off), 0u);
  s.set_buffer(mk_buf(res_buf, res_off), 1u);
  s.set_buffer(mk_ref(w), 2u);
  s.set_buffer(mk_buf(out_buf, out_off), 3u);
  s.set_bytes(&np, sizeof(np), 4u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
}

void m5_encode_argmax(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    id<MTLBuffer> logits,
    id<MTLBuffer> blk_v,
    id<MTLBuffer> blk_i,
    id<MTLBuffer> out_ids,
    std::size_t out_ids_off,
    std::uint32_t T,
    std::uint32_t V) {
  const std::uint32_t n_blocks = (V + 1023u) / 1024u;
  const M5ArgmaxParamsHost ap{T, V, n_blocks, 0u};
  s.set_pipeline(psos.argmax_s1);
  s.set_buffer(mk_buf(logits), 0u);
  s.set_buffer(mk_buf(blk_v), 1u);
  s.set_buffer(mk_buf(blk_i), 2u);
  s.set_bytes(&ap, sizeof(ap), 3u);
  s.dispatch(MTLSizeMake(n_blocks, T, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  s.set_pipeline(psos.argmax_s2);
  s.set_buffer(mk_buf(blk_v), 0u);
  s.set_buffer(mk_buf(blk_i), 1u);
  s.set_buffer(mk_buf(out_ids, out_ids_off), 2u);
  s.set_bytes(&ap, sizeof(ap), 3u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();
}

void m5_encode_gdp_core(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& b,
    const M5GdpLayerState& st,
    id<MTLBuffer> x_buf, std::size_t x_off,
    id<MTLBuffer> out_buf, std::size_t out_off,
    const M5ScratchLayout& L,
    std::uint32_t T,
    bool save_snaps) {
  id<MTLBuffer> sc = e.scratch_buf;
  m5_encode_linear(s, psos, x_buf, x_off, b.gdp_wq, sc, L.ws0, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, x_buf, x_off, b.gdp_wk, sc, L.ws1, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, x_buf, x_off, b.gdp_wv, sc, L.ws2, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, x_buf, x_off, b.gdp_wo_gate, sc, L.ws3, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, x_buf, x_off, b.gdp_w_decay, sc, L.ws4, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, x_buf, x_off, b.gdp_w_beta, sc, L.ws5, T, false, false, e.relu2_clamp);
  s.barrier();

  const M5GdpParamsHost gp{
      T, e.gdp_heads, 128u, 64u, e.gdp_hh,
      save_snaps ? 0u : 1u,
      e.has_gdp_lower_bound ? 1u : 0u,
      e.gdp_lower_bound,
      e.norm_eps,
      save_snaps ? 1u : 0u,
      0u, (e.wide_max_forget < 0.0f) ? 1u : 0u,
  };
  const std::uint32_t prep_tgs =
      e.gdp_heads + e.gdp_heads * e.gdp_hh + (e.gdp_heads * e.gdp_hh) / 2u + 1u;
  const BufRef k_ref = save_snaps ? mk_buf(st.spec_k_buf) : mk_buf(sc, L.ws7);
  const BufRef v_ref = save_snaps ? mk_buf(st.spec_v_buf) : mk_buf(sc, L.ws8);
  const BufRef g_ref = save_snaps ? mk_buf(st.spec_g_buf) : mk_buf(sc, L.ws9);
  const BufRef b_ref = save_snaps ? mk_buf(st.spec_beta_buf) : mk_buf(sc, L.ws10);

  const bool use_parallel_prep = (T >= 16u && !save_snaps && psos.gdp_prep_prefill != nil);
  if (use_parallel_prep) {
    s.set_pipeline(psos.gdp_prep_prefill);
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
    s.set_bytes(&gp, sizeof(gp), 16u);
    s.dispatch(MTLSizeMake((T + 15u) / 16u, prep_tgs, 1u), MTLSizeMake(32u, 1u, 1u));
  } else {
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
    s.set_bytes(&gp, sizeof(gp), 17u);
    s.dispatch(MTLSizeMake(1u, prep_tgs, 1u), MTLSizeMake(32u, 1u, 1u));
  }
  s.barrier();

  M5GdpParamsHost gp_rec = gp;
  gp_rec.save_step_states = 0u;  // Speculative commit replays tiny (k,v,g,beta) on GPU!
  BufRef probe_ref = mk_buf(st.ssm_state);
  if (T >= 16u && e.gdp_hh <= 3u && !save_snaps &&
      e.hypic_recording && e.active_slot_id == e.hypic_slot_id &&
      e.hypic_seam_probe_buf && e.hypic_skip_remaining > 0u &&
      e.hypic_skip_remaining <= T) {
    const std::uint32_t nl = e.num_gdp_layers;
    std::uint32_t plist[4] = {0u, 10u, 20u, 31u};
    std::uint32_t pcnt = 4u;
    if (nl != 32u) {
      const std::uint32_t last = (nl > 0u) ? (nl - 1u) : 0u;
      const std::uint32_t raw[4] = {0u, last / 3u, (last * 2u) / 3u, last};
      pcnt = 0u;
      for (std::uint32_t i = 0u; i < 4u; ++i) {
        if (pcnt == 0u || raw[i] != plist[pcnt - 1u]) plist[pcnt++] = raw[i];
      }
    }
    for (std::uint32_t pi = 0u; pi < pcnt; ++pi) {
      if (plist[pi] == b.gdp_idx) {
        gp_rec.pad0 = e.hypic_skip_remaining;
        probe_ref = mk_buf(e.hypic_seam_probe_buf, std::size_t(pi) * e.gdp_heads * 64u * 128u * 2u);
        break;
      }
    }
  }
  s.set_pipeline(psos.gdp_recur_h3);
  s.set_buffer(mk_buf(sc, L.ws6), 0u);
  s.set_buffer(k_ref, 1u);
  s.set_buffer(v_ref, 2u);
  s.set_buffer(g_ref, 3u);
  s.set_buffer(b_ref, 4u);
  s.set_buffer(mk_buf(st.ssm_state), 5u);
  s.set_buffer(mk_buf(sc, L.ws11), 6u);
  s.set_buffer(probe_ref, 7u);
  s.set_bytes(&gp_rec, sizeof(gp_rec), 8u);
  s.dispatch(MTLSizeMake(4u, e.gdp_heads, 1u), MTLSizeMake(128u, 1u, 1u));
  if (use_parallel_prep) {
    s.set_pipeline(psos.gdp_conv_commit);
    s.set_buffer(mk_buf(sc, L.ws0), 0u);
    s.set_buffer(mk_buf(sc, L.ws1), 1u);
    s.set_buffer(mk_buf(sc, L.ws2), 2u);
    s.set_buffer(mk_buf(st.conv_state), 3u);
    s.set_bytes(&gp, sizeof(gp), 4u);
    s.dispatch(MTLSizeMake(prep_tgs - 1u, 1u, 1u), MTLSizeMake(32u, 1u, 1u));
  }
  if (e.hypic_recording && e.active_slot_id == e.hypic_slot_id && !save_snaps &&
      T > e.hypic_skip_remaining) {
    m5_encode_hypic_affine_step(
        s, e, b.gdp_idx, k_ref, v_ref, g_ref, b_ref, T, e.hypic_skip_remaining);
  }
  s.barrier();

  s.set_pipeline(psos.gdp_gated_rmsnorm);
  s.set_buffer(mk_buf(sc, L.ws11), 0u);
  s.set_buffer(mk_buf(sc, L.ws3), 1u);
  s.set_buffer(mk_ref(b.gdp_o_norm), 2u);
  s.set_buffer(mk_buf(sc, L.ws12), 3u);
  s.set_bytes(&gp, sizeof(gp), 4u);
  s.dispatch(MTLSizeMake(e.gdp_heads, T, 1u), MTLSizeMake(64u, 1u, 1u));
  s.barrier();

  m5_encode_linear(s, psos, sc, L.ws12, b.gdp_wo, out_buf, out_off, T, false, false, e.relu2_clamp);
  s.barrier();
}

void m5_encode_dsa_core(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuLinear& wq, const M5GpuLinear& wk, const M5GpuLinear& wv, const M5GpuLinear& wo,
    bool has_indexer, bool use_sparse,
    const M5BufRef& iq_ln_w, const M5BufRef& iq_ln_b,
    const M5BufRef& ik_ln_w, const M5BufRef& ik_ln_b,
    const M5GpuLinear& i_wqb, const M5GpuLinear& i_wk, const M5GpuLinear& i_wproj,
    const M5DsaLayerCache& cache,
    id<MTLBuffer> x_buf, std::size_t x_off,
    id<MTLBuffer> out_buf, std::size_t out_off,
    const M5ScratchLayout& L,
    std::uint32_t T,
    std::uint32_t pos_start) {
  id<MTLBuffer> sc = e.scratch_buf;
  const std::uint32_t total_kv = pos_start + T;
  const bool run_sparse = has_indexer && use_sparse && (total_kv > e.dsa_topk);
  const std::uint32_t n_keys = run_sparse ? e.dsa_topk : total_kv;
  const std::uint32_t split_k = (T >= 16u)
      ? 1u
      : std::clamp<std::uint32_t>((n_keys + 127u) / 128u, 1u, 16u);
  const M5DsaParamsHost dp{
      T, pos_start, total_kv, e.n_heads, e.head_dim, e.dsa_idx_heads, e.dsa_idx_dim,
      e.dsa_topk, e.kv_mode, run_sparse ? 1u : 0u,
      1.0f / std::sqrt(static_cast<float>(e.head_dim)),
      1.0f / std::sqrt(static_cast<float>(e.dsa_idx_dim * e.dsa_idx_heads)),
      e.dsa_ln_eps,
      split_k, 0u, 0u,
  };

  m5_encode_linear(s, psos, x_buf, x_off, wq, sc, L.ws0, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, x_buf, x_off, wk, sc, L.ws1, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, x_buf, x_off, wv, sc, L.ws2, T, false, false, e.relu2_clamp);
  if (has_indexer) {
    m5_encode_linear(s, psos, x_buf, x_off, i_wk, sc, L.ws6, T, false, false, e.relu2_clamp);
    m5_encode_linear(s, psos, x_buf, x_off, i_wproj, sc, L.ws7, T, false, false, e.relu2_clamp);
    if (run_sparse) {
      const std::uint32_t D = e.dim;
      const float eps = e.dsa_ln_eps;
      s.set_pipeline(psos.layernorm);
      s.set_buffer(mk_buf(x_buf, x_off), 0u);
      s.set_buffer(mk_ref(iq_ln_w), 1u);
      s.set_buffer(mk_ref(iq_ln_b), 2u);
      s.set_buffer(mk_buf(sc, L.ws3), 3u);
      s.set_bytes(&T, sizeof(T), 4u);
      s.set_bytes(&D, sizeof(D), 5u);
      s.set_bytes(&eps, sizeof(eps), 6u);
      s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    }
  }
  s.barrier();

  s.set_pipeline(psos.dsa_kv_write);
  s.set_buffer(mk_buf(sc, L.ws1), 0u);
  s.set_buffer(mk_buf(sc, L.ws2), 1u);
  s.set_buffer(mk_buf(cache.kv_buf), 2u);
  s.set_bytes(&dp, sizeof(dp), 3u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));

  if (has_indexer) {
    s.set_pipeline(psos.dsa_idx_k_write);
    s.set_buffer(mk_buf(sc, L.ws6), 0u);
    s.set_buffer(mk_ref(ik_ln_w), 1u);
    s.set_buffer(mk_ref(ik_ln_b), 2u);
    s.set_buffer(mk_buf(sc, L.ws7), 3u);
    s.set_buffer(mk_buf(cache.idx_k_buf), 4u);
    s.set_buffer(mk_buf(sc, L.ws8), 5u);
    s.set_bytes(&dp, sizeof(dp), 6u);
    s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    if (run_sparse) {
      m5_encode_linear(s, psos, sc, L.ws3, i_wqb, sc, L.ws4, T, false, false, e.relu2_clamp);
    }
  }
  s.barrier();

  if (run_sparse) {
    constexpr std::size_t kDsaMaxScoresBytes = 128ULL * 1024ULL * 1024ULL;
    const std::size_t max_t = kDsaMaxScoresBytes / (std::size_t(total_kv) * sizeof(float));
    const std::uint32_t t_step = (max_t >= T)
        ? T
        : static_cast<std::uint32_t>(std::max<std::size_t>(16u, std::min<std::size_t>(T, max_t & ~std::size_t(15u))));
    for (std::uint32_t t0 = 0u; t0 < T; t0 += t_step) {
      const std::uint32_t t_sub = std::min<std::uint32_t>(t_step, T - t0);
      M5DsaParamsHost dp_sub = dp;
      dp_sub.pad0 = t0;
      dp_sub.pad1 = t_sub;
      if (t_sub >= 8u && psos.dsa_idx_scores_mma != nil) {
        s.set_pipeline(psos.dsa_idx_scores_mma);
        s.set_buffer(mk_buf(sc, L.ws4), 0u);
        s.set_buffer(mk_buf(sc, L.ws8), 1u);
        s.set_buffer(mk_buf(cache.idx_k_buf), 2u);
        s.set_buffer(mk_buf(e.dsa_scores_buf), 3u);
        s.set_bytes(&dp_sub, sizeof(dp_sub), 4u);
        s.dispatch(MTLSizeMake((total_kv + 31u) / 32u, (t_sub + 15u) / 16u, 1u), MTLSizeMake(128u, 1u, 1u));
      } else {
        s.set_pipeline(psos.dsa_idx_scores);
        s.set_buffer(mk_buf(sc, L.ws4), 0u);
        s.set_buffer(mk_buf(sc, L.ws8), 1u);
        s.set_buffer(mk_buf(cache.idx_k_buf), 2u);
        s.set_buffer(mk_buf(e.dsa_scores_buf), 3u);
        s.set_bytes(&dp_sub, sizeof(dp_sub), 4u);
        s.dispatch(MTLSizeMake((total_kv + 63u) / 64u, (t_sub + 3u) / 4u, 1u), MTLSizeMake(128u, 1u, 1u));
      }
      s.barrier();

      s.set_pipeline(psos.dsa_topk_select);
      s.set_buffer(mk_buf(e.dsa_scores_buf), 0u);
      s.set_buffer(mk_buf(sc, L.ws9), 1u);
      s.set_bytes(&dp_sub, sizeof(dp_sub), 2u);
      s.dispatch(MTLSizeMake(t_sub, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
      s.barrier();
    }
  }

  const bool use_dsa_nax = s.using_metal4() && e.head_dim == 256u && e.n_heads == 16u &&
      ((split_k == 1u) ? oxil_attn_nax_prefill_ok() : oxil_attn_nax_decode_ok());
  if (use_dsa_nax) {
    M5DsaNaxParams ndp{}; std::memcpy(&ndp, &dp, sizeof(ndp));
    encode_m5_dsa_attn_nax(s, mk_buf(sc, L.ws0), mk_buf(cache.kv_buf), mk_buf(sc, L.ws9), mk_buf(sc, L.ws1),
                           mk_buf(sc, L.ws10), mk_buf(sc, L.ws11), mk_buf(sc, L.ws12), ndp);
    s.barrier();
    if (split_k > 1u) {
      s.set_pipeline(psos.dsa_attn_reduce);
      s.set_buffer(mk_buf(sc, L.ws10), 0u); s.set_buffer(mk_buf(sc, L.ws11), 1u);
      s.set_buffer(mk_buf(sc, L.ws12), 2u); s.set_buffer(mk_buf(sc, L.ws1), 3u); s.set_bytes(&dp, sizeof(dp), 4u);
      s.dispatch(MTLSizeMake(e.n_heads, T, 1u), MTLSizeMake(256u, 1u, 1u));
      s.barrier();
    }
  } else if (split_k == 1u) {
    s.set_pipeline(psos.dsa_attn_mqa_prefill);
    s.set_buffer(mk_buf(sc, L.ws0), 0u); s.set_buffer(mk_buf(cache.kv_buf), 1u);
    s.set_buffer(mk_buf(sc, L.ws9), 2u); s.set_buffer(mk_buf(sc, L.ws1), 3u); s.set_bytes(&dp, sizeof(dp), 4u);
    s.dispatch(MTLSizeMake((e.n_heads + 15u) / 16u, T, 1u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();
  } else {
    s.set_pipeline(psos.dsa_attn_splitk);
    s.set_buffer(mk_buf(sc, L.ws0), 0u); s.set_buffer(mk_buf(cache.kv_buf), 1u); s.set_buffer(mk_buf(sc, L.ws9), 2u);
    s.set_buffer(mk_buf(sc, L.ws10), 3u); s.set_buffer(mk_buf(sc, L.ws11), 4u); s.set_buffer(mk_buf(sc, L.ws12), 5u);
    s.set_bytes(&dp, sizeof(dp), 6u);
    s.dispatch(MTLSizeMake(split_k, (e.n_heads + 7u) / 8u, T), MTLSizeMake(128u, 1u, 1u));
    s.barrier();
    s.set_pipeline(psos.dsa_attn_reduce);
    s.set_buffer(mk_buf(sc, L.ws10), 0u); s.set_buffer(mk_buf(sc, L.ws11), 1u);
    s.set_buffer(mk_buf(sc, L.ws12), 2u); s.set_buffer(mk_buf(sc, L.ws1), 3u); s.set_bytes(&dp, sizeof(dp), 4u);
    s.dispatch(MTLSizeMake(e.n_heads, T, 1u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();
  }

  m5_encode_linear(s, psos, sc, L.ws1, wo, out_buf, out_off, T, false, false, e.relu2_clamp);
  s.barrier();
}

void m5_encode_moe_router_and_shared(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuLinear& gate, const M5BufRef& router_bias_f32,
    const M5GpuLinear& down,
    const M5GpuLinear& shared_w1, const M5GpuLinear& shared_w2,
    id<MTLBuffer> ffn_in_buf, std::size_t ffn_in_off,
    id<MTLBuffer> shortcut_in_buf, std::size_t shortcut_in_off,
    id<MTLBuffer> shared_out_buf, std::size_t shared_out_off,
    const M5ScratchLayout& L,
    std::uint32_t T) {
  id<MTLBuffer> sc = e.scratch_buf;
  m5_encode_linear(s, psos, shortcut_in_buf, shortcut_in_off, gate, sc, L.ws5, T, false, true, e.relu2_clamp);
  m5_encode_linear(s, psos, shortcut_in_buf, shortcut_in_off, down, sc, L.ws0, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, ffn_in_buf, ffn_in_off, shared_w1, sc, L.ws1, T, true, false, e.relu2_clamp);
  s.barrier();

  const M5RouterParamsHost rp{
      T, e.moe_num_experts, e.moe_top_k, e.moe_bias_on_score ? 1u : 0u, e.moe_routed_scale, 0u};
  s.set_pipeline(psos.moe_router);
  s.set_buffer(mk_buf(sc, L.ws5), 0u);
  s.set_buffer(mk_ref(router_bias_f32), 1u);
  s.set_buffer(mk_buf(sc, L.ws9), 2u);
  s.set_buffer(mk_buf(sc, L.ws10), 3u);
  s.set_bytes(&rp, sizeof(rp), 4u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));

  m5_encode_linear(s, psos, sc, L.ws1, shared_w2, shared_out_buf, shared_out_off, T, false, false, e.relu2_clamp);
  s.barrier();
}

void m5_encode_moe_routed_tail(
    OxilCommandStream& s, const Mistral5PsoTable& psos, const Mistral5EngineImpl& e,
    const M5GpuLinear& up, const M5BufRef& latent_norm,
    id<MTLBuffer> expert_ptrs_buf, std::uint8_t expert_format, int fitq_w1_code, int fitq_w2_code, bool fitq_shared_w1_isign,
    id<MTLBuffer> routed_out_buf, std::size_t routed_out_off, const M5ScratchLayout& L, std::uint32_t T) {
  if (expert_format == 2u) {
    m5_encode_fitq_moe_routed_tail(
        s, psos, e, up, latent_norm, expert_ptrs_buf, fitq_w1_code, fitq_w2_code, fitq_shared_w1_isign,
        routed_out_buf, routed_out_off, L, T);
    return;
  }
  const M5MoePsos mps = m5_moe_psos(psos, expert_format, fitq_w1_code, fitq_w2_code);
  const bool experts_is_q3 = (expert_format == 1u);
  id<MTLBuffer> sc = e.scratch_buf;
  const M5MoeParamsHost mp{
      T, e.moe_top_k, e.moe_latent_dim, e.moe_inter_dim,
      e.relu2_clamp, 1.0f / e.relu2_clamp, e.moe_num_experts, 0u};
  if (s.using_metal4() && oxil_nax_reg_available() && T >= 3u && T <= 256u &&
      (expert_format == 0u || expert_format == 1u) && (e.moe_latent_dim % 64u) == 0u && (e.moe_inter_dim % 64u) == 0u) {
    M5MoeChainedArgs ca{T, e.moe_top_k, e.moe_latent_dim, e.moe_inter_dim, e.moe_num_experts,
        e.relu2_clamp, experts_is_q3, true, mk_buf(sc, L.ws0), mk_buf(sc, L.ws9), mk_buf(sc, L.ws10),
        mk_buf(expert_ptrs_buf), mk_buf(sc, L.ws1), mk_buf(sc, L.ws11), mk_buf(sc, L.dedup_slots),
        mk_buf(sc, L.dedup_ind), mk_buf(sc, L.ws12), mk_buf(sc, L.ws2)};
    encode_m5_moe_chained_nax(s, nullptr, ca);
    s.barrier();
  } else if (T >= 16u) {
    const bool use_moe_nax =
        s.using_metal4() && OxilContext::instance().caps().has_metal4_nax &&
        expert_format != kM5ExpertAffine && expert_format != kM5ExpertGgml &&
        (e.moe_latent_dim % 64u) == 0u && (e.moe_inter_dim % 64u) == 0u &&
        psos.moe_w1_mxfp4_grp_nax != nil;
    M5MoeParamsHost mp_grp = mp; mp_grp.pad1 = use_moe_nax ? 64u : 32u;
    s.set_pipeline(psos.moe_bucket_slots);
    s.set_buffer(mk_buf(sc, L.ws9), 0u); s.set_buffer(mk_buf(sc, L.ws11), 1u);
    s.set_buffer(mk_buf(sc, L.ws12), 2u); s.set_buffer(mk_buf(sc, L.dedup_ind), 3u); s.set_bytes(&mp_grp, sizeof(mp_grp), 4u);
    s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();
    s.set_pipeline(use_moe_nax ? (experts_is_q3 ? psos.moe_w1_q3_grp_nax : psos.moe_w1_mxfp4_grp_nax) : mps.w1_grp);
    s.set_buffer(mk_buf(sc, L.ws0), 0u); s.set_buffer(mk_buf(sc, L.ws11), 1u); s.set_buffer(mk_buf(sc, L.ws12), 2u);
    s.set_buffer(mk_buf(expert_ptrs_buf), 3u); s.set_buffer(mk_buf(sc, L.ws2), 4u); s.set_bytes(&mp_grp, sizeof(mp_grp), 5u);
    s.dispatch_indirect(mk_buf(sc, L.dedup_ind), MTLSizeMake(128u, 1u, 1u));
    s.barrier();
    s.set_pipeline(use_moe_nax ? (experts_is_q3 ? psos.moe_w2_q3_grp_nax : psos.moe_w2_mxfp4_grp_nax) : mps.w2_grp);
    s.set_buffer(mk_buf(sc, L.ws2), 0u); s.set_buffer(mk_buf(sc, L.ws10), 1u); s.set_buffer(mk_buf(sc, L.ws11), 2u);
    s.set_buffer(mk_buf(sc, L.ws12), 3u); s.set_buffer(mk_buf(expert_ptrs_buf), 4u); s.set_buffer(mk_buf(sc, L.ws1), 5u);
    s.set_bytes(&mp_grp, sizeof(mp_grp), 6u);
    s.dispatch_indirect(mk_buf(sc, L.dedup_ind + 16u), MTLSizeMake(128u, 1u, 1u));
    s.barrier();
  } else if (T >= 2u) {
    s.set_pipeline(psos.moe_bucket_compact);
    s.set_buffer(mk_buf(sc, L.ws9), 0u); s.set_buffer(mk_buf(sc, L.dedup_eids), 1u); s.set_buffer(mk_buf(sc, L.dedup_offs), 2u);
    s.set_buffer(mk_buf(sc, L.dedup_slots), 3u); s.set_buffer(mk_buf(sc, L.dedup_ind), 4u); s.set_bytes(&mp, sizeof(mp), 5u);
    s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();
    s.set_pipeline(mps.w1_dedup);
    s.set_buffer(mk_buf(sc, L.ws0), 0u); s.set_buffer(mk_buf(sc, L.dedup_eids), 1u); s.set_buffer(mk_buf(sc, L.dedup_offs), 2u);
    s.set_buffer(mk_buf(sc, L.dedup_slots), 3u); s.set_buffer(mk_buf(expert_ptrs_buf), 4u); s.set_buffer(mk_buf(sc, L.ws2), 5u);
    s.set_bytes(&mp, sizeof(mp), 6u);
    s.dispatch_indirect(mk_buf(sc, L.dedup_ind), MTLSizeMake(128u, 1u, 1u));
    s.barrier();
    s.set_pipeline(mps.w2_dedup);
    s.set_buffer(mk_buf(sc, L.ws2), 0u); s.set_buffer(mk_buf(sc, L.ws10), 1u); s.set_buffer(mk_buf(sc, L.dedup_eids), 2u);
    s.set_buffer(mk_buf(sc, L.dedup_offs), 3u); s.set_buffer(mk_buf(sc, L.dedup_slots), 4u); s.set_buffer(mk_buf(expert_ptrs_buf), 5u);
    s.set_buffer(mk_buf(sc, L.ws1), 6u); s.set_bytes(&mp, sizeof(mp), 7u);
    s.dispatch_indirect(mk_buf(sc, L.dedup_ind + 16u), MTLSizeMake(128u, 1u, 1u));
    s.barrier();
  } else {
    s.set_pipeline(mps.w1);
    s.set_buffer(mk_buf(sc, L.ws0), 0u); s.set_buffer(mk_buf(sc, L.ws9), 1u);
    s.set_buffer(mk_buf(expert_ptrs_buf), 2u); s.set_buffer(mk_buf(sc, L.ws2), 3u); s.set_bytes(&mp, sizeof(mp), 4u);
    s.dispatch(MTLSizeMake((e.moe_inter_dim + 31u) / 32u, e.moe_top_k, T), MTLSizeMake(128u, 1u, 1u));
    s.barrier();
    s.set_pipeline(mps.w2_par);
    s.set_buffer(mk_buf(sc, L.ws2), 0u); s.set_buffer(mk_buf(sc, L.ws9), 1u); s.set_buffer(mk_buf(sc, L.ws10), 2u);
    s.set_buffer(mk_buf(expert_ptrs_buf), 3u); s.set_buffer(mk_buf(sc, L.ws1), 4u); s.set_bytes(&mp, sizeof(mp), 5u);
    s.dispatch(MTLSizeMake((e.moe_latent_dim + 7u) / 8u, e.moe_top_k, T), MTLSizeMake(128u, 1u, 1u));
    s.barrier();
  }

  {
    struct { std::uint32_t T, top_k, latent_dim; float eps; } rnp{T, e.moe_top_k, e.moe_latent_dim, e.norm_eps};
    s.set_pipeline(psos.moe_w2_reduce_rmsnorm);
    s.set_buffer(mk_buf(sc, L.ws1), 0u);
    s.set_buffer(mk_ref(latent_norm), 1u);
    s.set_buffer(mk_buf(sc, L.ws7), 2u);
    s.set_bytes(&rnp, sizeof(rnp), 3u);
    s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  s.barrier();

  m5_encode_linear(s, psos, sc, L.ws7, up, routed_out_buf, routed_out_off, T, false, false, e.relu2_clamp);
  s.barrier();
}

void m5_encode_moe_core(
    OxilCommandStream& s, const Mistral5PsoTable& psos, const Mistral5EngineImpl& e,
    const M5GpuLinear& gate, const M5BufRef& router_bias_f32,
    const M5GpuLinear& down, const M5GpuLinear& up, const M5BufRef& latent_norm,
    const M5GpuLinear& shared_w1, const M5GpuLinear& shared_w2,
    id<MTLBuffer> expert_ptrs_buf, std::uint8_t expert_format, int fitq_w1_code, int fitq_w2_code, bool fitq_shared_w1_isign,
    id<MTLBuffer> ffn_in_buf, std::size_t ffn_in_off, id<MTLBuffer> shortcut_in_buf, std::size_t shortcut_in_off,
    id<MTLBuffer> routed_out_buf, std::size_t routed_out_off, id<MTLBuffer> shared_out_buf, std::size_t shared_out_off,
    const M5ScratchLayout& L, std::uint32_t T) {
  m5_encode_moe_router_and_shared(
      s, psos, e, gate, router_bias_f32, down, shared_w1, shared_w2,
      ffn_in_buf, ffn_in_off, shortcut_in_buf, shortcut_in_off, shared_out_buf, shared_out_off, L, T);
  m5_encode_moe_routed_tail(
      s, psos, e, up, latent_norm, expert_ptrs_buf, expert_format, fitq_w1_code, fitq_w2_code,
      fitq_shared_w1_isign, routed_out_buf, routed_out_off, L, T);
}

void m5_encode_mtp_layer(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    id<MTLBuffer> embed_buf, std::size_t embed_off,
    id<MTLBuffer> h_buf, std::size_t h_off,
    id<MTLBuffer> out_h_buf, std::size_t out_h_off,
    const M5ScratchLayout& L,
    std::uint32_t T,
    std::uint32_t mtp_pos_start) {
  id<MTLBuffer> sc = e.scratch_buf;
  const auto& m = e.mtp;
  const M5NormParamsHost np{T, e.dim, 0u, 0u, e.norm_eps, 0.0f};
  s.set_pipeline(psos.mtp_concat_norm);
  s.set_buffer(mk_buf(embed_buf, embed_off), 0u);
  s.set_buffer(mk_buf(h_buf, h_off), 1u);
  s.set_buffer(mk_ref(m.norm_e), 2u);
  s.set_buffer(mk_ref(m.norm_h), 3u);
  s.set_buffer(mk_buf(sc, L.ws4), 4u);
  s.set_bytes(&np, sizeof(np), 5u);
  s.dispatch(MTLSizeMake(T, 2u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  m5_encode_linear(s, psos, sc, L.ws4, m.input_proj, sc, L.streams, T, false, false, e.relu2_clamp);
  s.barrier();

  m5_encode_rmsnorm(s, psos, sc, L.streams, sc, L.streams, m.attn_norm, sc, L.norm1, T, e.dim, false, e.norm_eps);
  if (m.is_moe && m.shortcut_moe) {
    m5_encode_rmsnorm(s, psos, sc, L.streams, sc, L.streams, m.shortcut_norm, sc, L.norm2, T, e.dim, false, e.norm_eps);
  }
  s.barrier();

  if (T <= 4u && m.is_moe && m.shortcut_moe) {
    const M5BufRef dummy{};
    const M5DsaMoeConcDesc desc{
        true, true, true,
        m.dsa_wq, m.dsa_wk, m.dsa_wv, m.dsa_wo,
        m.idx_q_ln_w, m.idx_q_ln_b, m.idx_k_ln_w, m.idx_k_ln_b,
        m.idx_wq_b, m.idx_wk, m.idx_w_proj,
        e.active_slot().mtp_dsa_cache,
        dummy, dummy, dummy, m.ffn_norm,
        m.moe_gate, m.moe_router_bias_f32, m.moe_down, m.moe_up, m.moe_latent_norm,
        m.shared_w1, m.shared_w2, m.expert_ptrs_buf, m.expert_format,
        m.fitq_w1_code, m.fitq_w2_code, m.fitq_shared_w1_isign};
    m5_encode_dsa_and_moe_concurrent(s, psos, e, desc, L, T, mtp_pos_start);
  } else {
    m5_encode_dsa_core(
        s, psos, e,
        m.dsa_wq, m.dsa_wk, m.dsa_wv, m.dsa_wo,
        true, true,
        m.idx_q_ln_w, m.idx_q_ln_b, m.idx_k_ln_w, m.idx_k_ln_b,
        m.idx_wq_b, m.idx_wk, m.idx_w_proj,
        e.active_slot().mtp_dsa_cache,
        sc, L.norm1, sc, L.upd1, L, T, mtp_pos_start);

    m5_encode_rmsnorm(s, psos, sc, L.upd1, sc, L.streams, m.ffn_norm, sc, L.norm1, T, e.dim, true, e.norm_eps);
    s.barrier();

    const std::size_t sc_in_off = m.shortcut_moe ? L.norm2 : L.norm1;
    m5_encode_moe_core(
        s, psos, e,
        m.moe_gate, m.moe_router_bias_f32,
        m.moe_down, m.moe_up, m.moe_latent_norm,
        m.shared_w1, m.shared_w2,
        m.expert_ptrs_buf, m.expert_format, m.fitq_w1_code, m.fitq_w2_code, m.fitq_shared_w1_isign,
        sc, L.norm1, sc, sc_in_off,
        sc, L.upd1, sc, L.upd2,
        L, T);
  }

  const std::uint32_t count = T * e.dim;
  s.set_pipeline(psos.add_bf16);
  s.set_buffer(mk_buf(sc, L.upd1), 0u);
  s.set_buffer(mk_buf(sc, L.upd2), 1u);
  s.set_buffer(mk_buf(sc, L.upd1), 2u);
  s.set_bytes(&count, sizeof(count), 3u);
  s.dispatch(MTLSizeMake((count + 255u) / 256u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  m5_encode_rmsnorm(s, psos, sc, L.upd1, sc, L.streams, m.final_norm, out_h_buf, out_h_off, T, e.dim, true, e.norm_eps);
  s.barrier();
}

}  // namespace oxil::metal
