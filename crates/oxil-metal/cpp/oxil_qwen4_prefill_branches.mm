#import "oxil_qwen4_prefill.hpp"
#import "oxil_attn_nax.hpp"
#import "oxil_qgemm.hpp"
#import "oxil_qgemm_a9_reg.hpp"
#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_qwen4_prefill.rs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace oxil::metal {

namespace {

struct Q4EmbedBufParams { std::uint32_t L, H, HC, bits, gs, is_f16, pad0, pad1; };
struct Q4HcNormParamsBr { std::uint32_t L, H, HC, norm_groups, has_pending, emit_updated; float eps; std::uint32_t capture_slot; };
struct Q4PleGateParamsBr {
  std::uint32_t L, H, HC, state_len, kernel_size, dilation;
  float eps, inv_sqrt_h;
  std::uint32_t nk_groups, nq_groups, nc_groups, pad;
  std::uint32_t parent_packed[4], depth_packed[4];
};
struct Q4PlePrefillParamsBr { std::uint32_t L, H, HC, state_len, kernel_size, dilation, pad0, pad1; };
struct Q4GdnPrepParamsBr {
  std::uint32_t L, HK, HV, D, is_tree, has_state, use_sigmoid_gate;
  float eps;
  std::uint32_t a_log_dtype, write_state, step_chunk, pad1;
  std::uint32_t parent_packed[4], load_packed[4], save_packed[4];
};
struct Q4GdnPrefillParamsBr { std::uint32_t L, HK, HV, D, has_state, probe_at_t, start_tok, total_L; };
struct Q4QsaPrepLinearParamsBr {
  std::uint32_t NQ, NKV, D, N_IDX, D_IDX, L, kv_cap, past_len;
  std::int32_t rope_offset;
  std::uint32_t kv_is_tq4;
  float neg_log2_step, eps;
  std::uint32_t flags, strip_rows, pad0, pad1;
};
struct Q4QsaPrefillPoolParamsBr {
  std::uint32_t tail_len, add_len, compress, prev_blocks;
  std::int32_t rope_blk_off;
  std::uint32_t start_page, n_pages, page_blk;
  float neg_log2_step, eps;
  std::uint32_t pad0, pad1;
};
struct Q4QsaSelectParamsBr {
  std::uint32_t L, n_blk, past_len, compress, k_sel, h_idx, d_idx;
  std::uint32_t n_pages_total, valid_pages, page_blk, k_pages;
  float inv_sqrt_d;
};
struct Q4QsaPrefillAttnParamsBr { std::uint32_t L, NQ, NKV, D, kv_cap; std::int32_t past_len; float scale; std::uint32_t fused_w; };
struct Q4QsaAttnParamsBr {
  std::uint32_t L, NQ, NKV, D, kv_cap;
  std::int32_t past_len;
  std::uint32_t is_tree;
  std::int32_t compress, k_sel, has_sparse, splits;
  float scale;
  std::uint32_t is_tq4, fused_w, pad0, pad1;
  std::uint32_t ancestor_mask_packed[8];
};
struct Q4MoePrefillParamsBr {
  std::uint32_t M, H, NI, NE, TOPK, has_packed_sg, rt_f16, norm_topk_prob, tile_bm, sh_ni, pad0, pad1;
};

}  // namespace

void encode_q4_embed_prefill(
    OxilCommandStream& stream, const Qwen4PlanDesc& plan,
    const BufRef& tok_ids_shared, std::uint32_t M, const BufRef& hyper_out) {
  const bool f16 = plan.act_is_f16;
  Q4EmbedBufParams ep{M, plan.hidden_size, plan.hc_count, plan.embed_tokens.bits,
      plan.embed_tokens.group_size, plan.embed_tokens.is_f16 ? 1u : 0u, 0u, 0u};
  const BufRef w{plan.embed_tokens.w_buf, plan.embed_tokens.w_off, 0};
  const BufRef s = (plan.embed_tokens.bits > 0u) ? BufRef{plan.embed_tokens.s_buf, plan.embed_tokens.s_off, 0} : w;
  const BufRef b = (plan.embed_tokens.bits > 0u) ? BufRef{plan.embed_tokens.b_buf, plan.embed_tokens.b_off, 0} : w;
  stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_embed_tile_buf", f16));
  stream.set_buffer(w, 0); stream.set_buffer(s, 1); stream.set_buffer(b, 2);
  stream.set_buffer(hyper_out, 3); stream.set_buffer(tok_ids_shared, 4); stream.set_bytes(&ep, sizeof(ep), 5);
  stream.dispatch(MTLSizeMake(1, M, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
}

void encode_q4_ple_prefill(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly, const Qwen4LayerCacheDesc& lc, const Qwen4PrefillScratch& psc,
    BufRef& cur_hyper, BufRef& alt_hyper, bool& has_pending, std::uint32_t M,
    std::uint64_t ple_emb_buf, std::uint64_t ple_emb_off, bool ple_emb_is_f16) {
  const std::uint32_t H = plan.hidden_size, HC = plan.hc_count;
  const bool f16 = plan.act_is_f16;
  if (has_pending) {
    Q4HcNormParamsBr ip{M, H, HC, 1u, 1u, 1u, plan.rms_norm_eps, 0xFFFFFFFFu};
    stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_inject_only", f16));
    stream.set_buffer(cur_hyper, 0); stream.set_buffer(psc.mlp_out, 1); stream.set_buffer(psc.inj_b, 2);
    stream.set_buffer(alt_hyper, 3); stream.set_buffer(psc.oracle_ref, 4); stream.set_bytes(&ip, sizeof(ip), 5);
    stream.dispatch(MTLSizeMake((HC * H + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
    std::swap(cur_hyper, alt_hyper);
    has_pending = false;
  }
  encode_q4_linear_parts_prefill(stream, arena, ly.ple.kv_proj,
      BufRef{ple_emb_buf, ple_emb_off, 0}, psc.ple_kv, M, psc.tmp_aux, ple_emb_is_f16, f16);
  stream.barrier();

  Q4PleGateParamsBr gp{M, H, HC, ly.ple.state_len, ly.ple.kernel_size, ly.ple.dilation,
      plan.rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(H)),
      ly.ple.norm_key_groups, ly.ple.norm_query_groups, ly.ple.norm_conv_groups, 0u, {}, {}};
  stream.set_pipeline(get_q4_hc_pso("oxil_q4_ple_gate_norm", f16));
  stream.set_buffer(psc.ple_kv, 0); stream.set_buffer(cur_hyper, 1);
  stream.set_buffer(BufRef{ly.ple.norm_key_buf, ly.ple.norm_key_off, 0}, 2);
  stream.set_buffer(BufRef{ly.ple.norm_query_buf, ly.ple.norm_query_off, 0}, 3);
  stream.set_buffer(BufRef{ly.ple.norm_conv_buf, ly.ple.norm_conv_off, 0}, 4);
  stream.set_buffer(psc.ple_gated, 5); stream.set_buffer(psc.ple_normed, 6); stream.set_bytes(&gp, sizeof(gp), 7);
  stream.dispatch(MTLSizeMake(1, M * HC, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();

  const BufRef ple_st{lc.ple_conv_buf, lc.ple_conv_off, 0};
  Q4PlePrefillParamsBr pp{M, H, HC, ly.ple.state_len, ly.ple.kernel_size, ly.ple.dilation, 0u, 0u};
  stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_ple_conv_add_prefill", f16));
  stream.set_buffer(ple_st, 0); stream.set_buffer(psc.ple_normed, 1); stream.set_buffer(psc.ple_gated, 2);
  stream.set_buffer(BufRef{ly.ple.conv1d_w_buf, ly.ple.conv1d_w_off, 0}, 3);
  stream.set_buffer(cur_hyper, 4); stream.set_buffer(alt_hyper, 5); stream.set_bytes(&pp, sizeof(pp), 6);
  stream.dispatch(MTLSizeMake((HC * H + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
  std::swap(cur_hyper, alt_hyper);

  stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_ple_commit_prefill", f16));
  stream.set_buffer(ple_st, 0); stream.set_buffer(psc.ple_normed, 1); stream.set_bytes(&pp, sizeof(pp), 2);
  stream.dispatch(MTLSizeMake((HC * H + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
}

void encode_q4_gdn_prefill(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly, const Qwen4LayerCacheDesc& lc, const Qwen4PrefillCapDesc* cap,
    const Qwen4PrefillScratch& psc, std::uint32_t M, std::uint32_t seam_tokens) {
  const auto& g = ly.gdn;
  const bool f16 = plan.act_is_f16;
  const std::uint32_t HK = g.num_k_heads, HV = g.num_v_heads, D = g.head_dim;

  encode_q4_linear_parts_prefill(stream, arena, g.in_proj_all, psc.mixed_in, psc.gdn_fused, M, psc.tmp_aux, f16, f16);
  stream.barrier();

  const BufRef conv_in{lc.gdn_conv_buf, lc.gdn_conv_off, 0};
  const BufRef state_in{lc.gdn_state_buf, lc.gdn_state_off, 0};
  const BufRef k_dst = (cap && cap->k_norm_buf != 0ULL) ? BufRef{cap->k_norm_buf, cap->k_norm_off, 0} : psc.gdn_k;
  const BufRef g_dst = (cap && cap->g_decay_buf != 0ULL) ? BufRef{cap->g_decay_buf, cap->g_decay_off, 0} : psc.gdn_g;
  const BufRef b_dst = (cap && cap->beta_buf != 0ULL) ? BufRef{cap->beta_buf, cap->beta_off, 0} : psc.gdn_beta;
  const bool d128 = (D == 128u && (HV & 1u) == 0u);
  const std::uint32_t step_chunk = d128 ? 16u : 0u;
  const std::uint32_t prep_z = d128 ? ((M + step_chunk - 1u) / step_chunk) : 1u;
  Q4GdnPrepParamsBr gp{M, HK, HV, D, 0u, lc.gdn_has_state ? 1u : 0u, g.use_sigmoid_gate ? 1u : 0u,
      plan.rms_norm_eps, g.a_log_dtype, 0u, step_chunk, 0u, {}, {}, {}};
  stream.set_pipeline(get_q4_gdn_pso(d128 ? "oxil_q4_gdn_prep_d128" : "oxil_q4_gdn_prep", f16));
  stream.set_buffer(conv_in, 0); stream.set_buffer(psc.gdn_fused, 1);
  stream.set_buffer(BufRef{g.conv1d_w_buf, g.conv1d_w_off, 0}, 2);
  stream.set_buffer(BufRef{g.a_log_buf, g.a_log_off, 0}, 3);
  stream.set_buffer(BufRef{g.dt_bias_buf, g.dt_bias_off, 0}, 4);
  stream.set_buffer(psc.gdn_q, 5); stream.set_buffer(k_dst, 6); stream.set_buffer(psc.gdn_v, 7);
  stream.set_buffer(g_dst, 8); stream.set_buffer(b_dst, 9); stream.set_buffer(conv_in, 10);
  stream.set_bytes(&gp, sizeof(gp), 11);
  stream.dispatch(d128 ? MTLSizeMake(1, 2u * HK + HV + 1u, prep_z) : MTLSizeMake(1, 2u * HK + HV, 1),
      MTLSizeMake(d128 ? 32u : D, 1, 1));
  stream.barrier();

  // In-place conv_state commit runs concurrently with WY solve or linear scan.
  const std::uint32_t conv_dim = (2u * HK + HV) * D;
  Q4GdnPrefillParamsBr ccp{M, HK, HV, D, lc.gdn_has_state ? 1u : 0u, 0u, 0u, M};
  stream.set_pipeline(get_q4_gdn_prefill_pso("oxil_q4_gdn_commit_conv_linear", f16));
  stream.set_buffer(conv_in, 0); stream.set_buffer(psc.gdn_fused, 1); stream.set_bytes(&ccp, sizeof(ccp), 2);
  stream.dispatch(MTLSizeMake((conv_dim + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));

  const bool use_nax_gdn = stream.using_metal4() && oxil_q4_prefill_nax_gdn_ok();
  const bool want_seam = (cap && cap->s_seam_buf != 0ULL && seam_tokens > 0u && seam_tokens < M);
  const BufRef seam_ref = want_seam ? BufRef{cap->s_seam_buf, cap->s_seam_off, 0} : state_in;

  auto run_segment = [&](std::uint32_t start_tok, std::uint32_t seg_len, bool has_st, std::uint32_t probe_t) {
    Q4GdnPrefillParamsBr sp{seg_len, HK, HV, D, has_st ? 1u : 0u, probe_t, start_tok, M};
    if (seg_len >= 32u) {
      const std::uint32_t n_blks = (seg_len + 15u) / 16u;
      stream.set_pipeline(get_q4_gdn_prefill_pso("oxil_q4_gdn_solve_blk16", f16));
      stream.set_buffer(psc.gdn_q, 0); stream.set_buffer(k_dst, 1); stream.set_buffer(g_dst, 2);
      stream.set_buffer(b_dst, 3); stream.set_buffer(psc.gdn_sol, 4); stream.set_bytes(&sp, sizeof(sp), 5);
      stream.dispatch(MTLSizeMake(HK, n_blks, 1), MTLSizeMake(128, 1, 1));
      stream.barrier();

      stream.set_pipeline(use_nax_gdn
          ? get_q4_gdn_prefill_nax_pso("oxil_q4_gdn_scan_blk16_nax", f16)
          : get_q4_gdn_prefill_pso("oxil_q4_gdn_scan_blk16_alu", f16));
      stream.set_buffer(psc.gdn_q, 0); stream.set_buffer(k_dst, 1); stream.set_buffer(psc.gdn_v, 2);
      stream.set_buffer(psc.gdn_sol, 3); stream.set_buffer(state_in, 4); stream.set_buffer(psc.gdn_out, 5);
      stream.set_buffer(state_in, 6); stream.set_buffer(seam_ref, 7); stream.set_bytes(&sp, sizeof(sp), 8);
      stream.dispatch(MTLSizeMake(use_nax_gdn ? 2u : 4u, HV, 1), MTLSizeMake(128, 1, 1));
    } else {
      stream.set_pipeline(get_q4_gdn_prefill_pso("oxil_q4_gdn_scan_linear", f16));
      stream.set_buffer(psc.gdn_q, 0); stream.set_buffer(k_dst, 1); stream.set_buffer(psc.gdn_v, 2);
      stream.set_buffer(g_dst, 3); stream.set_buffer(b_dst, 4); stream.set_buffer(state_in, 5);
      stream.set_buffer(psc.gdn_out, 6); stream.set_buffer(state_in, 7); stream.set_buffer(seam_ref, 8);
      stream.set_bytes(&sp, sizeof(sp), 9);
      stream.dispatch(MTLSizeMake(8, HV, 1), MTLSizeMake(128, 1, 1));
    }
  };

  if (want_seam && M >= 32u && (seam_tokens % 16u) != 0u) {
    run_segment(0u, seam_tokens, lc.gdn_has_state, seam_tokens);
    stream.barrier();
    run_segment(seam_tokens, M - seam_tokens, true, 0u);
  } else {
    run_segment(0u, M, lc.gdn_has_state, want_seam ? seam_tokens : 0u);
  }
  stream.barrier();

  stream.set_pipeline(get_q4_gdn_pso(d128 ? "oxil_q4_gdn_norm_gate_d128" : "oxil_q4_gdn_norm_gate", f16));
  stream.set_buffer(psc.gdn_out, 0); stream.set_buffer(BufRef{g.norm_w_buf, g.norm_w_off, 0}, 1);
  stream.set_buffer(psc.gdn_fused, 2); stream.set_buffer(psc.gdn_gated, 3); stream.set_bytes(&gp, sizeof(gp), 4);
  stream.dispatch(MTLSizeMake(1, M * HV, 1), MTLSizeMake(d128 ? 32u : 128u, 1, 1));
  stream.barrier();

  encode_q4_linear_prefill(stream, arena, g.out_proj, psc.gdn_gated, psc.branch_out, M, psc.tmp_union, f16, f16);
  stream.barrier();
}

void encode_q4_qsa_prefill(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly, const Qwen4LayerCacheDesc& lc, const Qwen4PrefillCapDesc* cap,
    const Qwen4PrefillScratch& psc, std::uint32_t M, bool capture_qsa) {
  const auto& qa = ly.qsa;
  const bool f16 = plan.act_is_f16;

  encode_q4_linear_parts_prefill(stream, arena, qa.qkv_idx_proj, psc.mixed_in, psc.qsa_fused, M, psc.tmp_union, f16, f16);
  stream.barrier();

  const std::uint32_t new_blks = (lc.raw_tail_len + M) / qa.compress_ratio;
  const std::uint32_t eff_blks = lc.pooled_blocks + new_blks;
  const bool has_sparse = (eff_blks > qa.block_topk);
  const std::uint32_t pb = (lc.quest_page_blocks > 0u) ? lc.quest_page_blocks : 16u;
  const std::uint32_t prev_pages = lc.quest_pages, total_full_pages = eff_blks / pb;
  const std::uint32_t new_pages = (lc.quest_buf != 0ULL && total_full_pages > prev_pages) ? (total_full_pages - prev_pages) : 0u;
  const std::uint32_t eff_valid_pages = prev_pages + new_pages;
  const bool use_quest = has_sparse && (lc.quest_page_topk > 0u && lc.quest_buf != 0ULL && eff_blks > lc.quest_page_topk * pb);
  const std::uint32_t n_pages_tot = (eff_blks + pb - 1u) / pb;
  const std::uint32_t cols_per_row = use_quest ? std::max(n_pages_tot, lc.quest_page_topk * pb) : std::max<std::uint32_t>(1u, eff_blks);
  const std::uint32_t s_rows = has_sparse
      ? std::clamp<std::uint32_t>(
            static_cast<std::uint32_t>(psc.qsa_scores_cap / (static_cast<std::uint64_t>(cols_per_row) * 4ULL)),
            1u, std::min<std::uint32_t>(M, 256u))
      : M;

  const float neg_log2_step = static_cast<float>(-std::log2(static_cast<double>(qa.rope_theta)) / 32.0);
  const BufRef k_main{lc.k_main_buf, lc.k_main_off, 0};
  const BufRef k_sc = lc.kv_is_tq4 ? BufRef{lc.k_sc_buf, lc.k_sc_off, 0} : k_main;
  const BufRef v_main{lc.v_main_buf, lc.v_main_off, 0};
  const BufRef v_sc = lc.kv_is_tq4 ? BufRef{lc.v_sc_buf, lc.v_sc_off, 0} : v_main;
  const bool do_cap = capture_qsa && cap && cap->pre_rope_k_buf != 0ULL && cap->raw_k_idx_buf != 0ULL;
  const bool do_cap_v = do_cap && cap->v_buf != 0ULL;
  const std::uint32_t prep_flags = (has_sparse ? 1u : 0u) | (do_cap ? 2u : 0u) | 4u | (do_cap_v ? 8u : 0u);
  Q4QsaPrepLinearParamsBr qpp{qa.num_heads, qa.num_kv_heads, qa.head_dim, qa.idx_heads, qa.idx_dim, M,
      lc.kv_cap, lc.kv_offset, lc.rope_offset, lc.kv_is_tq4 ? 1u : 0u, neg_log2_step, plan.rms_norm_eps,
      prep_flags, s_rows, 0u, 0u};
  stream.set_pipeline(get_q4_qsa_prep_pso("oxil_q4_qsa_prep_scatter_linear", f16));
  stream.set_buffer(psc.qsa_fused, 0);
  stream.set_buffer(BufRef{qa.q_norm_buf, qa.q_norm_off, 0}, 1);
  stream.set_buffer(BufRef{qa.k_norm_buf, qa.k_norm_off, 0}, 2);
  stream.set_buffer(BufRef{qa.q_idx_ln_buf, qa.q_idx_ln_off, 0}, 3);
  stream.set_buffer(psc.qsa_q, 4); stream.set_buffer(psc.qsa_q_idx, 5); stream.set_buffer(psc.qsa_raw_k_idx, 6);
  stream.set_buffer(k_main, 7); stream.set_buffer(k_sc, 8); stream.set_buffer(v_main, 9); stream.set_buffer(v_sc, 10);
  stream.set_bytes(&qpp, sizeof(qpp), 11);
  stream.set_buffer(do_cap ? BufRef{cap->pre_rope_k_buf, cap->pre_rope_k_off, 0} : psc.qsa_raw_k_idx, 12);
  stream.set_buffer(do_cap_v ? BufRef{cap->v_buf, cap->v_off, 0} : psc.qsa_raw_k_idx, 13);
  stream.set_buffer(do_cap ? BufRef{cap->raw_k_idx_buf, cap->raw_k_idx_off, 0} : psc.qsa_raw_k_idx, 14);
  stream.dispatch(MTLSizeMake(1, qa.num_heads + 2u * qa.num_kv_heads + (has_sparse ? qa.idx_heads : 0u) + 1u, M), MTLSizeMake(32, 1, 1));
  stream.barrier();

  Q4QsaPrefillPoolParamsBr pp{lc.raw_tail_len, M, qa.compress_ratio, lc.pooled_blocks,
      static_cast<std::int32_t>(lc.pooled_blocks), prev_pages, new_pages, pb, neg_log2_step, plan.rms_norm_eps, 0u, 0u};
  const BufRef raw_tail{lc.raw_tail_buf, lc.raw_tail_off, 0}, pooled{lc.pooled_buf, lc.pooled_off, 0};
  if (new_blks > 0u) {
    stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_qsa_pool_prefill", f16));
    stream.set_buffer(raw_tail, 0); stream.set_buffer(psc.qsa_raw_k_idx, 1);
    stream.set_buffer(BufRef{qa.k_idx_ln_buf, qa.k_idx_ln_off, 0}, 2); stream.set_buffer(pooled, 3);
    stream.set_bytes(&pp, sizeof(pp), 4);
    stream.dispatch(MTLSizeMake((new_blks + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
    stream.barrier();
  }
  stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_qsa_tail_commit_prefill", f16));
  stream.set_buffer(raw_tail, 0); stream.set_buffer(psc.qsa_raw_k_idx, 1); stream.set_bytes(&pp, sizeof(pp), 2);
  stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
  if (new_pages > 0u) {
    stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_qsa_build_quest_pages", f16));
    stream.set_buffer(pooled, 0); stream.set_buffer(BufRef{lc.quest_buf, lc.quest_off, 0}, 1); stream.set_bytes(&pp, sizeof(pp), 2);
    stream.dispatch(MTLSizeMake((new_pages + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
  }
  stream.barrier();

  if (has_sparse) {
    const float inv_sq = 1.0f / std::sqrt(static_cast<float>(qa.idx_dim));
    for (std::uint32_t q0 = 0u; q0 < M; q0 += s_rows) {
      const std::uint32_t s_len = std::min(s_rows, M - q0), past_q0 = lc.kv_offset + q0;
      const BufRef q_idx_s{psc.qsa_q_idx.mtl_buf, psc.qsa_q_idx.offset + std::uint64_t(q0) * qa.idx_heads * 128ULL * 2ULL, 0};
      const BufRef top_s{psc.qsa_top_blks.mtl_buf, psc.qsa_top_blks.offset + std::uint64_t(q0) * qa.block_topk * 4ULL, 0};
      if (use_quest) {
        const std::uint32_t kp = lc.quest_page_topk, n_cand = kp * pb;
        Q4QsaSelectParamsBr sp1{s_len, n_pages_tot, past_q0, qa.compress_ratio, kp, qa.idx_heads, qa.idx_dim, n_pages_tot, eff_valid_pages, pb, 0u, inv_sq};
        stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_score_pages", f16));
        stream.set_buffer(q_idx_s, 0); stream.set_buffer(BufRef{lc.quest_buf, lc.quest_off, 0}, 1);
        stream.set_buffer(psc.qsa_scores, 2); stream.set_bytes(&sp1, sizeof(sp1), 3);
        stream.dispatch(MTLSizeMake((n_pages_tot + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1)); stream.barrier();

        Q4QsaSelectParamsBr sp_p{s_len, n_pages_tot, n_pages_tot, 1u, kp, qa.idx_heads, qa.idx_dim, n_pages_tot, eff_valid_pages, pb, 0u, inv_sq};
        stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", f16));
        stream.set_buffer(psc.qsa_scores, 0); stream.set_buffer(psc.qsa_page_ids, 1);
        stream.set_buffer(psc.qsa_page_ids, 2); stream.set_bytes(&sp_p, sizeof(sp_p), 3);
        stream.dispatch(MTLSizeMake(1, s_len, 1), MTLSizeMake(512, 1, 1)); stream.barrier();

        Q4QsaSelectParamsBr sp2{s_len, eff_blks, past_q0, qa.compress_ratio, qa.block_topk, qa.idx_heads, qa.idx_dim, n_pages_tot, eff_valid_pages, pb, kp, inv_sq};
        stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_score_cand", f16));
        stream.set_buffer(q_idx_s, 0); stream.set_buffer(pooled, 1); stream.set_buffer(psc.qsa_page_ids, 2);
        stream.set_buffer(psc.qsa_scores, 3); stream.set_bytes(&sp2, sizeof(sp2), 4);
        stream.dispatch(MTLSizeMake((n_cand + 15u) / 16u, s_len, 1), MTLSizeMake(128, 1, 1)); stream.barrier();

        Q4QsaSelectParamsBr sp3{s_len, n_cand, past_q0, qa.compress_ratio, qa.block_topk, qa.idx_heads, qa.idx_dim, n_pages_tot, eff_valid_pages, pb, kp, inv_sq};
        stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", f16));
        stream.set_buffer(psc.qsa_scores, 0); stream.set_buffer(top_s, 1);
        stream.set_buffer(psc.qsa_page_ids, 2); stream.set_bytes(&sp3, sizeof(sp3), 3);
        stream.dispatch(MTLSizeMake(1, s_len, 1), MTLSizeMake(512, 1, 1)); stream.barrier();
      } else {
        Q4QsaSelectParamsBr sp{s_len, eff_blks, past_q0, qa.compress_ratio, qa.block_topk, qa.idx_heads, qa.idx_dim, 0u, 0u, 16u, 0u, inv_sq};
        const bool use_mma = (s_len >= 3u && qa.idx_heads <= 4u && qa.idx_dim == 128u);
        stream.set_pipeline(get_q4_qsa_select_pso(use_mma ? "oxil_q4_qsa_score_blocks_mma" : "oxil_q4_qsa_score_blocks", f16));
        stream.set_buffer(q_idx_s, 0); stream.set_buffer(pooled, 1); stream.set_buffer(psc.qsa_scores, 2); stream.set_bytes(&sp, sizeof(sp), 3);
        stream.dispatch(MTLSizeMake(use_mma ? ((eff_blks + 31u) / 32u) : ((eff_blks + 15u) / 16u), 1, 1), MTLSizeMake(128, 1, 1)); stream.barrier();

        stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", f16));
        stream.set_buffer(psc.qsa_scores, 0); stream.set_buffer(top_s, 1); stream.set_buffer(top_s, 2); stream.set_bytes(&sp, sizeof(sp), 3);
        stream.dispatch(MTLSizeMake(1, s_len, 1), MTLSizeMake(512, 1, 1)); stream.barrier();
      }
    }
  }

  const std::uint32_t fused_w = (2u * qa.num_heads + 2u * qa.num_kv_heads) * qa.head_dim + (qa.idx_heads + 1u) * qa.idx_dim;
  Q4QsaAttnParamsBr ap{M, qa.num_heads, qa.num_kv_heads, qa.head_dim, lc.kv_cap, std::int32_t(lc.kv_offset), 0u,
      std::int32_t(qa.compress_ratio), std::int32_t(qa.block_topk), has_sparse ? 1 : 0, 1, qa.scale,
      lc.kv_is_tq4 ? 1u : 0u, fused_w, 0u, 0u, {}};
  Q4QsaNaxParams nax_ap{};
  std::memcpy(&nax_ap, &ap, sizeof(nax_ap));
  const bool used_nax = stream.using_metal4() && oxil_attn_nax_prefill_ok() &&
      qa.head_dim == 256u && qa.compress_ratio == 4u && (M >= 2u || !has_sparse) &&
      encode_qwen4_qsa_attn_nax(stream, psc.qsa_q, k_main, k_sc, v_main, v_sc, psc.qsa_top_blks,
          psc.qsa_gated, psc.qsa_q, psc.qsa_q, psc.qsa_q, psc.qsa_fused, nax_ap, f16);
  if (used_nax) {
  } else if (!has_sparse && qa.head_dim == 256u && qa.num_heads == qa.num_kv_heads * 8u && M >= 4u) {
    Q4QsaPrefillAttnParamsBr pap{M, qa.num_heads, qa.num_kv_heads, qa.head_dim, lc.kv_cap, std::int32_t(lc.kv_offset), qa.scale, fused_w};
    if (lc.kv_is_tq4) {
      stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_qsa_attn_prefill_tq4", f16));
      stream.set_buffer(psc.qsa_q, 0); stream.set_buffer(k_main, 1); stream.set_buffer(k_sc, 2);
      stream.set_buffer(v_main, 3); stream.set_buffer(v_sc, 4); stream.set_buffer(psc.qsa_fused, 5);
      stream.set_buffer(psc.qsa_gated, 6); stream.set_bytes(&pap, sizeof(pap), 7);
    } else {
      stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_qsa_attn_prefill_dense", f16));
      stream.set_buffer(psc.qsa_q, 0); stream.set_buffer(k_main, 1); stream.set_buffer(v_main, 2);
      stream.set_buffer(psc.qsa_fused, 3); stream.set_buffer(psc.qsa_gated, 4); stream.set_bytes(&pap, sizeof(pap), 5);
    }
    stream.dispatch(MTLSizeMake(1, qa.num_kv_heads, (M + 3u) / 4u), MTLSizeMake(512, 1, 1));
  } else if (lc.kv_is_tq4) {
    stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_tq4_p1", f16));
    stream.set_buffer(psc.qsa_q, 0); stream.set_buffer(k_main, 1); stream.set_buffer(k_sc, 2);
    stream.set_buffer(v_main, 3); stream.set_buffer(v_sc, 4); stream.set_buffer(psc.qsa_top_blks, 5);
    stream.set_buffer(psc.qsa_gated, 6); stream.set_buffer(psc.qsa_q, 7); stream.set_buffer(psc.qsa_q, 8);
    stream.set_buffer(psc.qsa_q, 9); stream.set_bytes(&ap, sizeof(ap), 10); stream.set_buffer(psc.qsa_fused, 11);
    stream.dispatch(MTLSizeMake(1, qa.num_kv_heads, M), MTLSizeMake(128, 1, 1));
  } else if (qa.head_dim == 256u && qa.num_heads == qa.num_kv_heads * 8u && qa.compress_ratio == 4u) {
    stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_dense_gqa8_p1", f16));
    stream.set_buffer(psc.qsa_q, 0); stream.set_buffer(k_main, 1); stream.set_buffer(v_main, 2);
    stream.set_buffer(psc.qsa_top_blks, 3); stream.set_buffer(psc.qsa_gated, 4); stream.set_buffer(psc.qsa_q, 5);
    stream.set_buffer(psc.qsa_q, 6); stream.set_buffer(psc.qsa_q, 7); stream.set_bytes(&ap, sizeof(ap), 8);
    stream.set_buffer(psc.qsa_fused, 9);
    stream.dispatch(MTLSizeMake(1, qa.num_kv_heads, M), MTLSizeMake(128, 1, 1));
  } else {
    stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_dense_p1", f16));
    stream.set_buffer(psc.qsa_q, 0); stream.set_buffer(k_main, 1); stream.set_buffer(v_main, 2);
    stream.set_buffer(psc.qsa_top_blks, 3); stream.set_buffer(psc.qsa_gated, 4); stream.set_buffer(psc.qsa_q, 5);
    stream.set_buffer(psc.qsa_q, 6); stream.set_buffer(psc.qsa_q, 7); stream.set_bytes(&ap, sizeof(ap), 8);
    stream.set_buffer(psc.qsa_fused, 9);
    stream.dispatch(MTLSizeMake(1, qa.num_heads, M), MTLSizeMake(32, 1, 1));
  }
  stream.barrier();

  encode_q4_linear_prefill(stream, arena, qa.o_proj, psc.qsa_gated, psc.branch_out, M, psc.tmp_union, f16, f16);
  stream.barrier();
}

void encode_q4_moe_prefill(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly, const Qwen4PrefillScratch& psc, std::uint32_t M) {
  if (M == 1u) { encode_q4_moe_block(stream, arena, plan, ly, psc.l1_sc, 1u); return; }
  const auto& m = ly.moe;
  const std::uint32_t H = plan.hidden_size, NI = m.intermediate_size, sh_ni = m.sh_gate_up.out_features / 2u;
  const bool f16 = plan.act_is_f16;
  const bool bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
  const bool nax_hw = stream.using_metal4() && oxil_q4_prefill_nax_moe_ok();

  const bool pre_x = !bf16_hw;
  const auto lin_wants_t16 = [&](const DFlashLinearDesc& lin) noexcept {
    return lin.kind == 1u && lin.bits > 0u &&
        qgemm_a9_reg_eligible(M, lin.in_features, lin.bits, lin.group_size, lin.w_off);
  };
  const bool t16_x = !pre_x && qgemm_wants_a9_table16(M) && (H % 64u) == 0u &&
      (lin_wants_t16(m.router) ||
       (!m.has_packed_sg && lin_wants_t16(m.sh_gate)) ||
       lin_wants_t16(m.sh_gate_up));
  if (pre_x) {
    encode_prescale_x(stream, psc.mixed_in, psc.tmp_aux.x_mma, psc.tmp_aux.x_unscale, M, H, f16);
    stream.barrier();
  } else if (t16_x) {
    encode_table16_x(stream, psc.mixed_in, psc.tmp_aux.x_mma, psc.tmp_aux.x_unscale, M, H, f16);
    stream.barrier();
  }
  const bool reuse_x = pre_x || t16_x;
  encode_q4_linear_prefill(stream, arena, m.router, psc.mixed_in, psc.moe_rlogits, M, psc.tmp_aux, f16, f16, reuse_x);
  if (!m.has_packed_sg) {
    encode_q4_linear_prefill(stream, arena, m.sh_gate, psc.mixed_in, psc.moe_sh_in, M, psc.tmp_aux, f16, f16, reuse_x);
  }
  encode_q4_linear_prefill(stream, arena, m.sh_gate_up, psc.mixed_in, psc.moe_sh_gu, M, psc.tmp_aux, f16, f16, reuse_x);
  stream.barrier();

  const std::uint32_t br = m.rt_gate_up.bits, gr = m.rt_gate_up.group_size;
  const std::uint32_t dbr = m.rt_down.bits, dgr = m.rt_down.group_size;
  Q4MoePrefillParamsBr mp{M, H, NI, m.num_experts, m.top_k, m.has_packed_sg ? 1u : 0u,
      m.rt_gate_up.is_f16 ? 1u : 0u, m.norm_topk_prob ? 1u : 0u, 32u, sh_ni, 0u, 0u};

  stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_route", f16, br, gr));
  stream.set_buffer(psc.moe_rlogits, 0); stream.set_buffer(psc.moe_sh_in, 1); stream.set_buffer(psc.moe_topk_ids, 2);
  stream.set_buffer(psc.moe_topk_w, 3); stream.set_buffer(psc.moe_sh_gate, 4); stream.set_bytes(&mp, sizeof(mp), 5);
  stream.dispatch(MTLSizeMake(1, (M + 7u) / 8u, 1), MTLSizeMake(256, 1, 1));

  stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_sh_swiglu", f16, br, gr));
  stream.set_buffer(psc.moe_sh_gu, 0); stream.set_buffer(psc.moe_sh_act, 1); stream.set_bytes(&mp, sizeof(mp), 2);
  stream.dispatch(MTLSizeMake((sh_ni + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();

  stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_bucket", f16, br, gr));
  stream.set_buffer(psc.moe_topk_ids, 0); stream.set_buffer(psc.moe_tile_descs, 1);
  stream.set_buffer(psc.moe_sorted_slots, 2); stream.set_buffer(psc.moe_indirect, 3); stream.set_bytes(&mp, sizeof(mp), 4);
  stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
  if (bf16_hw) {
    encode_q4_linear_prefill(stream, arena, m.sh_down, psc.moe_sh_act, psc.moe_sh_out, M, psc.tmp_aux, f16, f16);
  }
  stream.barrier();

  const auto nax_bits_ok = [](std::uint32_t b) noexcept {
    return b == 0u || b == 2u || b == 3u || b == 4u || b == 5u || b == 6u || b == 8u;
  };
  const BufRef rt_gu_w{m.rt_gate_up.w_buf, m.rt_gate_up.w_off, 0};
  const BufRef rt_gu_s = (br > 0u) ? BufRef{m.rt_gate_up.s_buf, m.rt_gate_up.s_off, 0} : rt_gu_w;
  const BufRef rt_gu_b = (br > 0u) ? BufRef{m.rt_gate_up.b_buf, m.rt_gate_up.b_off, 0} : rt_gu_w;
  const bool gu_nax = nax_hw && ((H % 64u) == 0u) && nax_bits_ok(br) && ((rt_gu_w.offset % 16u) == 0u);
  if (gu_nax) {
    stream.set_pipeline(get_q4_moe_prefill_nax_pso("oxil_q4_moe_prefill_gu_nax", f16, br, gr));
    stream.set_buffer(psc.mixed_in, 0); stream.set_buffer(rt_gu_w, 1); stream.set_buffer(rt_gu_s, 2);
    stream.set_buffer(rt_gu_b, 3); stream.set_buffer(psc.moe_tile_descs, 4); stream.set_buffer(psc.moe_sorted_slots, 5);
    stream.set_buffer(psc.moe_act, 6); stream.set_bytes(&mp, sizeof(mp), 7);
  } else {
    stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_gu_mma", f16, br, gr));
    stream.set_buffer(bf16_hw ? psc.mixed_in : psc.tmp_aux.x_mma, 0);
    stream.set_buffer(bf16_hw ? psc.mixed_in : psc.tmp_aux.x_unscale, 1);
    stream.set_buffer(rt_gu_w, 2); stream.set_buffer(rt_gu_s, 3); stream.set_buffer(rt_gu_b, 4);
    stream.set_buffer(psc.moe_tile_descs, 5); stream.set_buffer(psc.moe_sorted_slots, 6);
    stream.set_buffer(psc.moe_act, 7); stream.set_bytes(&mp, sizeof(mp), 8);
  }
  stream.dispatch_indirect(BufRef{psc.moe_indirect.mtl_buf, psc.moe_indirect.offset + 0ULL, 12}, MTLSizeMake(128, 1, 1));
  stream.barrier();

  mp.rt_f16 = m.rt_down.is_f16 ? 1u : 0u;
  const BufRef rt_dn_w{m.rt_down.w_buf, m.rt_down.w_off, 0};
  const BufRef rt_dn_s = (dbr > 0u) ? BufRef{m.rt_down.s_buf, m.rt_down.s_off, 0} : rt_dn_w;
  const BufRef rt_dn_b = (dbr > 0u) ? BufRef{m.rt_down.b_buf, m.rt_down.b_off, 0} : rt_dn_w;
  const bool dn_nax = nax_hw && ((NI % 64u) == 0u) && nax_bits_ok(dbr) && ((rt_dn_w.offset % 16u) == 0u);
  stream.set_pipeline(dn_nax
      ? get_q4_moe_prefill_nax_pso("oxil_q4_moe_prefill_down_nax", f16, dbr, dgr)
      : get_q4_moe_prefill_pso("oxil_q4_moe_prefill_down_mma", f16, dbr, dgr));
  stream.set_buffer(psc.moe_act, 0); stream.set_buffer(rt_dn_w, 1); stream.set_buffer(rt_dn_s, 2);
  stream.set_buffer(rt_dn_b, 3); stream.set_buffer(psc.moe_tile_descs, 4); stream.set_buffer(psc.moe_sorted_slots, 5);
  stream.set_buffer(psc.moe_slots, 6); stream.set_bytes(&mp, sizeof(mp), 7);
  stream.dispatch_indirect(BufRef{psc.moe_indirect.mtl_buf, psc.moe_indirect.offset + 16ULL, 12}, MTLSizeMake(128, 1, 1));
  if (!bf16_hw) {
    encode_q4_linear_prefill(stream, arena, m.sh_down, psc.moe_sh_act, psc.moe_sh_out, M, psc.tmp_aux, f16, f16);
  }
  stream.barrier();

  stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_combine", f16, dbr, dgr));
  stream.set_buffer(psc.moe_slots, 0); stream.set_buffer(psc.moe_topk_w, 1); stream.set_buffer(psc.moe_sh_out, 2);
  stream.set_buffer(psc.moe_sh_gate, 3); stream.set_buffer(psc.mlp_out, 4); stream.set_bytes(&mp, sizeof(mp), 5);
  stream.dispatch(MTLSizeMake((H + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
}

}  // namespace oxil::metal
