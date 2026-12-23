#import "oxil_qwen4.hpp"
#import "oxil_attn_nax.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <cmath>
#include <cstring>

namespace oxil::metal {

namespace {

struct Q4GdnParams {
  std::uint32_t L;
  std::uint32_t HK;
  std::uint32_t HV;
  std::uint32_t D;
  std::uint32_t is_tree;
  std::uint32_t has_state;
  std::uint32_t use_sigmoid_gate;
  float eps;
  std::uint32_t a_log_dtype;
  std::uint32_t write_state;
  std::uint32_t step_chunk;
  std::uint32_t pad1;
  std::uint32_t parent_packed[4];
  std::uint32_t load_packed[4];
  std::uint32_t save_packed[4];
};

struct Q4QsaPrepParams {
  std::uint32_t NQ;
  std::uint32_t NKV;
  std::uint32_t D;
  std::uint32_t N_IDX;
  std::uint32_t D_IDX;
  std::uint32_t L;
  std::uint32_t kv_cap;
  std::uint32_t past_len;
  std::int32_t rope_offset;
  std::uint32_t kv_is_tq4;
  float neg_log2_step;
  float eps;
  std::uint32_t depth_packed[4];
};

struct Q4QsaPoolParams {
  std::uint32_t tail_len;
  std::uint32_t add_len;
  std::uint32_t compress;
  std::uint32_t prev_blocks;
  std::int32_t rope_blk_off;
  std::uint32_t commit_mode;
  float neg_log2_step;
  float eps;
  std::uint32_t commit_idx[16];
};

struct Q4QsaSelectParams {
  std::uint32_t L;
  std::uint32_t n_blk;
  std::uint32_t past_len;
  std::uint32_t compress;
  std::uint32_t k_sel;
  std::uint32_t h_idx;
  std::uint32_t d_idx;
  std::uint32_t n_pages_total;
  std::uint32_t valid_pages;
  std::uint32_t page_blk;
  std::uint32_t k_pages;
  float inv_sqrt_d;
};

struct Q4QsaAttnParams {
  std::uint32_t L;
  std::uint32_t NQ;
  std::uint32_t NKV;
  std::uint32_t D;
  std::uint32_t kv_cap;
  std::int32_t past_len;
  std::uint32_t is_tree;
  std::int32_t compress;
  std::int32_t k_sel;
  std::int32_t has_sparse;
  std::int32_t splits;
  float scale;
  std::uint32_t is_tq4;
  std::uint32_t fused_w;
  std::uint32_t pad0;
  std::uint32_t pad1;
  std::uint32_t ancestor_mask_packed[8];
};

}  // namespace

void encode_q4_gdn_branch(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4LayerCacheDesc& lc,
    const Qwen4GdnSnapRef& gs,
    const Qwen4ScratchRefs& sc,
    const Qwen4TreeMeta& tree,
    bool in_place_commit) {
  const std::uint32_t L = tree.L;
  const auto& g = ly.gdn;
  const bool f16 = plan.act_is_f16;
  encode_q4_linear_parts(stream, arena, g.in_proj_all, sc.mixed_in, gs.fused, L, sc, f16, f16);
  stream.barrier();
  oxil_stage_prof_mark(stream, kProfGdnIn);

  const BufRef conv_in{lc.gdn_conv_buf, lc.gdn_conv_off, 0};
  const BufRef state_in{lc.gdn_state_buf, lc.gdn_state_off, 0};
  const bool d128 = (g.head_dim == 128u && (g.num_v_heads & 1u) == 0u);
  const std::uint32_t prep_chunk = (d128 && !in_place_commit && L >= 4u) ? 2u : 0u;
  const std::uint32_t prep_z = (prep_chunk > 0u) ? ((L + prep_chunk - 1u) / prep_chunk) : 1u;
  Q4GdnParams gp{
      L, g.num_k_heads, g.num_v_heads, g.head_dim, tree.is_tree ? 1u : 0u,
      lc.gdn_has_state ? 1u : 0u, g.use_sigmoid_gate ? 1u : 0u, plan.rms_norm_eps,
      g.a_log_dtype, in_place_commit ? 1u : 0u, prep_chunk, 0u,
      {tree.parent_packed[0], tree.parent_packed[1], tree.parent_packed[2], tree.parent_packed[3]},
      {tree.load_packed[0], tree.load_packed[1], tree.load_packed[2], tree.load_packed[3]},
      {tree.save_packed[0], tree.save_packed[1], tree.save_packed[2], tree.save_packed[3]}};
  stream.set_pipeline(get_q4_gdn_pso(d128 ? "oxil_q4_gdn_prep_d128" : "oxil_q4_gdn_prep", f16));
  stream.set_buffer(conv_in, 0);
  stream.set_buffer(gs.fused, 1);
  stream.set_buffer(BufRef{g.conv1d_w_buf, g.conv1d_w_off, 0}, 2);
  stream.set_buffer(BufRef{g.a_log_buf, g.a_log_off, 0}, 3);
  stream.set_buffer(BufRef{g.dt_bias_buf, g.dt_bias_off, 0}, 4);
  stream.set_buffer(sc.gdn_q, 5);
  stream.set_buffer(gs.k, 6);
  stream.set_buffer(gs.v, 7);
  stream.set_buffer(gs.g, 8);
  stream.set_buffer(gs.beta, 9);
  stream.set_buffer(in_place_commit ? conv_in : sc.gdn_conv_tmp, 10);
  stream.set_bytes(&gp, sizeof(gp), 11);
  if (d128) {
    stream.dispatch(MTLSizeMake(1, 2u * g.num_k_heads + g.num_v_heads + 1u, prep_z), MTLSizeMake(32, 1, 1));
  } else {
    stream.dispatch(MTLSizeMake(1, 2u * g.num_k_heads + g.num_v_heads, 1), MTLSizeMake(g.head_dim, 1, 1));
  }
  stream.barrier();

  const char* verify_fn = "oxil_q4_gdn_verify";
  if (d128) {
    if (!tree.is_tree) {
      verify_fn = (L <= 8u) ? "oxil_q4_gdn_verify_l8" : "oxil_q4_gdn_verify_l16_lin";
    } else if (tree.max_fork_slots <= 1u) {
      verify_fn = (L <= 8u) ? "oxil_q4_gdn_verify_tree_s1_l8" : "oxil_q4_gdn_verify_tree_s1_l16";
    } else if (tree.max_fork_slots <= 3u) {
      verify_fn = "oxil_q4_gdn_verify_s3";
    }
  }
  stream.set_pipeline(get_q4_gdn_pso(verify_fn, f16));
  stream.set_buffer(sc.gdn_q, 0);
  stream.set_buffer(gs.k, 1);
  stream.set_buffer(gs.v, 2);
  stream.set_buffer(gs.g, 3);
  stream.set_buffer(gs.beta, 4);
  stream.set_buffer(state_in, 5);
  stream.set_buffer(sc.gdn_out, 6);
  stream.set_buffer(in_place_commit ? state_in : sc.gdn_state_tmp, 7);
  stream.set_bytes(&gp, sizeof(gp), 8);
  stream.dispatch(MTLSizeMake(8, g.num_v_heads, 1), MTLSizeMake(128, 1, 1));
  stream.barrier();

  stream.set_pipeline(get_q4_gdn_pso(d128 ? "oxil_q4_gdn_norm_gate_d128" : "oxil_q4_gdn_norm_gate", f16));
  stream.set_buffer(sc.gdn_out, 0);
  stream.set_buffer(BufRef{g.norm_w_buf, g.norm_w_off, 0}, 1);
  stream.set_buffer(gs.fused, 2);
  stream.set_buffer(sc.gdn_gated, 3);
  stream.set_bytes(&gp, sizeof(gp), 4);
  stream.dispatch(MTLSizeMake(1, L * g.num_v_heads, 1), MTLSizeMake(d128 ? 32u : 128u, 1, 1));
  stream.barrier();
  oxil_stage_prof_mark(stream, kProfGdnRec);

  encode_q4_linear(stream, arena, g.out_proj, sc.gdn_gated, sc.branch_out, L, sc, f16, f16);
  stream.barrier();
  oxil_stage_prof_mark(stream, kProfGdnOut);
}

void encode_q4_qsa_branch(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4LayerCacheDesc& lc,
    const BufRef& raw_k_idx,
    const Qwen4ScratchRefs& sc,
    const Qwen4TreeMeta& tree,
    bool in_place_commit) {
  const std::uint32_t L = tree.L;
  const auto& qa = ly.qsa;
  const bool f16 = plan.act_is_f16;
  encode_q4_linear_parts(stream, arena, qa.qkv_idx_proj, sc.mixed_in, sc.qsa_fused, L, sc, f16, f16);
  stream.barrier();
  oxil_stage_prof_mark(stream, kProfQsaQkv);

  const float neg_log2_step = static_cast<float>(-std::log2(static_cast<double>(qa.rope_theta)) / 32.0);
  const BufRef k_main{lc.k_main_buf, lc.k_main_off, 0};
  const BufRef k_sc{lc.k_sc_buf, lc.k_sc_off, 0};
  const BufRef v_main{lc.v_main_buf, lc.v_main_off, 0};
  const BufRef v_sc{lc.v_sc_buf, lc.v_sc_off, 0};
  Q4QsaPrepParams qpp{
      qa.num_heads, qa.num_kv_heads, qa.head_dim, qa.idx_heads, qa.idx_dim, L,
      lc.kv_cap, lc.kv_offset, lc.rope_offset,
      lc.kv_is_tq4 ? 1u : 0u, neg_log2_step, plan.rms_norm_eps,
      {tree.depth_packed[0], tree.depth_packed[1], tree.depth_packed[2], tree.depth_packed[3]}};
  stream.set_pipeline(get_q4_qsa_prep_pso("oxil_q4_qsa_prep_scatter", f16));
  stream.set_buffer(sc.qsa_fused, 0);
  stream.set_buffer(BufRef{qa.q_norm_buf, qa.q_norm_off, 0}, 1);
  stream.set_buffer(BufRef{qa.k_norm_buf, qa.k_norm_off, 0}, 2);
  stream.set_buffer(BufRef{qa.q_idx_ln_buf, qa.q_idx_ln_off, 0}, 3);
  stream.set_buffer(sc.qsa_q, 4);
  stream.set_buffer(sc.qsa_q_idx, 5);
  stream.set_buffer(raw_k_idx, 6);
  stream.set_buffer(k_main, 7);
  stream.set_buffer(lc.kv_is_tq4 ? k_sc : k_main, 8);
  stream.set_buffer(v_main, 9);
  stream.set_buffer(lc.kv_is_tq4 ? v_sc : v_main, 10);
  stream.set_bytes(&qpp, sizeof(qpp), 11);
  stream.dispatch(MTLSizeMake(1, qa.num_heads + 2u * qa.num_kv_heads + qa.idx_heads + 1u, L), MTLSizeMake(32, 1, 1));
  stream.barrier();

  const bool has_fork = tree.is_tree;
  const std::uint32_t new_blks = (!has_fork) ? ((lc.raw_tail_len + L) / qa.compress_ratio) : 0u;
  const std::uint32_t eff_blks = lc.pooled_blocks + new_blks;
  const bool has_sparse = (eff_blks > qa.block_topk);
  if ((has_sparse && !has_fork && new_blks > 0u) || in_place_commit) {
    Q4QsaPoolParams pool_p{
        lc.raw_tail_len, L, qa.compress_ratio, lc.pooled_blocks,
        static_cast<std::int32_t>(lc.pooled_blocks), in_place_commit ? 1u : 0u,
        neg_log2_step, plan.rms_norm_eps,
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}};
    stream.set_pipeline(get_q4_qsa_prep_pso("oxil_q4_qsa_pool_step", f16));
    stream.set_buffer(BufRef{lc.raw_tail_buf, lc.raw_tail_off, 0}, 0);
    stream.set_buffer(raw_k_idx, 1);
    stream.set_buffer(BufRef{qa.k_idx_ln_buf, qa.k_idx_ln_off, 0}, 2);
    stream.set_buffer(BufRef{lc.pooled_buf, lc.pooled_off, 0}, 3);
    stream.set_bytes(&pool_p, sizeof(pool_p), 4);
    stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
    stream.barrier();
  }

  if (has_sparse) {
    const float inv_sq = 1.0f / std::sqrt(static_cast<float>(qa.idx_dim));
    const bool use_quest = (lc.quest_page_topk > 0u && lc.quest_buf != 0ULL &&
        eff_blks > lc.quest_page_topk * lc.quest_page_blocks);
    if (use_quest) {
      const std::uint32_t pb = lc.quest_page_blocks;
      const std::uint32_t n_pt = (eff_blks + pb - 1u) / pb;
      const std::uint32_t kp = lc.quest_page_topk;
      Q4QsaSelectParams sp1{
          L, n_pt, lc.kv_offset, qa.compress_ratio, kp, qa.idx_heads, qa.idx_dim,
          n_pt, lc.quest_pages, pb, 0u, inv_sq};
      stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_score_pages", f16));
      stream.set_buffer(sc.qsa_q_idx, 0);
      stream.set_buffer(BufRef{lc.quest_buf, lc.quest_off, 0}, 1);
      stream.set_buffer(sc.qsa_scores, 2);
      stream.set_bytes(&sp1, sizeof(sp1), 3);
      stream.dispatch(MTLSizeMake((n_pt + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
      stream.barrier();

      Q4QsaSelectParams sp_p{
          L, n_pt, n_pt, 1u, kp, qa.idx_heads, qa.idx_dim, n_pt, lc.quest_pages, pb, 0u, inv_sq};
      stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", f16));
      stream.set_buffer(sc.qsa_scores, 0);
      stream.set_buffer(sc.qsa_page_ids, 1);
      stream.set_buffer(sc.qsa_page_ids, 2);
      stream.set_bytes(&sp_p, sizeof(sp_p), 3);
      stream.dispatch(MTLSizeMake(1, L, 1), MTLSizeMake(512, 1, 1));
      stream.barrier();

      const std::uint32_t n_cand = kp * pb;
      Q4QsaSelectParams sp2{
          L, eff_blks, lc.kv_offset, qa.compress_ratio, qa.block_topk, qa.idx_heads, qa.idx_dim,
          n_pt, lc.quest_pages, pb, kp, inv_sq};
      stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_score_cand", f16));
      stream.set_buffer(sc.qsa_q_idx, 0);
      stream.set_buffer(BufRef{lc.pooled_buf, lc.pooled_off, 0}, 1);
      stream.set_buffer(sc.qsa_page_ids, 2);
      stream.set_buffer(sc.qsa_scores, 3);
      stream.set_bytes(&sp2, sizeof(sp2), 4);
      stream.dispatch(MTLSizeMake((n_cand + 15u) / 16u, L, 1), MTLSizeMake(128, 1, 1));
      stream.barrier();

      Q4QsaSelectParams sp3{
          L, n_cand, lc.kv_offset, qa.compress_ratio, qa.block_topk, qa.idx_heads, qa.idx_dim,
          n_pt, lc.quest_pages, pb, kp, inv_sq};
      stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", f16));
      stream.set_buffer(sc.qsa_scores, 0);
      stream.set_buffer(sc.qsa_top_blks, 1);
      stream.set_buffer(sc.qsa_page_ids, 2);
      stream.set_bytes(&sp3, sizeof(sp3), 3);
      stream.dispatch(MTLSizeMake(1, L, 1), MTLSizeMake(512, 1, 1));
      stream.barrier();
    } else {
      Q4QsaSelectParams sp{
          L, eff_blks, lc.kv_offset, qa.compress_ratio, qa.block_topk, qa.idx_heads, qa.idx_dim,
          0u, 0u, 16u, 0u, inv_sq};
      const bool use_score_mma = (L >= 3u && qa.idx_heads <= 4u && qa.idx_dim == 128u);
      stream.set_pipeline(get_q4_qsa_select_pso(
          use_score_mma ? "oxil_q4_qsa_score_blocks_mma" : "oxil_q4_qsa_score_blocks", f16));
      stream.set_buffer(sc.qsa_q_idx, 0);
      stream.set_buffer(BufRef{lc.pooled_buf, lc.pooled_off, 0}, 1);
      stream.set_buffer(sc.qsa_scores, 2);
      stream.set_bytes(&sp, sizeof(sp), 3);
      stream.dispatch(
          MTLSizeMake(use_score_mma ? ((eff_blks + 31u) / 32u) : ((eff_blks + 15u) / 16u), 1, 1),
          MTLSizeMake(128, 1, 1));
      stream.barrier();

      stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", f16));
      stream.set_buffer(sc.qsa_scores, 0);
      stream.set_buffer(sc.qsa_top_blks, 1);
      stream.set_buffer(sc.qsa_top_blks, 2);
      stream.set_bytes(&sp, sizeof(sp), 3);
      stream.dispatch(MTLSizeMake(1, L, 1), MTLSizeMake(512, 1, 1));
      stream.barrier();
    }
  }

  const std::uint32_t eff_kv = has_sparse ? (qa.block_topk * qa.compress_ratio) : (lc.kv_offset + L);
  const std::uint32_t gpu_cores = std::max<std::uint32_t>(OxilContext::instance().caps().gpu_cores, 8u);
  const std::uint32_t base_tgs = std::max(1u, qa.num_kv_heads * L);
  const std::uint32_t max_sp = (eff_kv >= 512u) ? 8u : ((eff_kv >= 128u) ? 4u : 1u);
  const std::uint32_t target_tgs = std::clamp(gpu_cores * 2u, 32u, 160u);
  const std::int32_t splits = (eff_kv < 128u)
      ? 1
      : static_cast<std::int32_t>(std::clamp((target_tgs + base_tgs - 1u) / base_tgs, 1u, max_sp));
  const std::uint32_t fused_w =
      (2u * qa.num_heads + 2u * qa.num_kv_heads) * qa.head_dim + (qa.idx_heads + 1u) * qa.idx_dim;
  Q4QsaAttnParams ap{
      L, qa.num_heads, qa.num_kv_heads, qa.head_dim, lc.kv_cap,
      static_cast<std::int32_t>(lc.kv_offset), tree.is_tree ? 1u : 0u,
      static_cast<std::int32_t>(qa.compress_ratio),
      static_cast<std::int32_t>(qa.block_topk), has_sparse ? 1 : 0, splits, qa.scale,
      lc.kv_is_tq4 ? 1u : 0u, fused_w, 0u, 0u,
      {tree.mask_packed[0], tree.mask_packed[1], tree.mask_packed[2], tree.mask_packed[3],
       tree.mask_packed[4], tree.mask_packed[5], tree.mask_packed[6], tree.mask_packed[7]}};
  Q4QsaNaxParams nax_ap{};
  std::memcpy(&nax_ap, &ap, sizeof(nax_ap));
  const bool used_qsa_nax = stream.using_metal4() && oxil_attn_nax_prefill_ok() &&
      qa.head_dim == 256u && qa.compress_ratio == 4u && (L >= 2u || !has_sparse) &&
      encode_qwen4_qsa_attn_nax(
          stream, sc.qsa_q, k_main, lc.kv_is_tq4 ? k_sc : k_main,
          v_main, lc.kv_is_tq4 ? v_sc : v_main, sc.qsa_top_blks, sc.qsa_gated,
          sc.qsa_part_o, sc.qsa_part_m, sc.qsa_part_l, sc.qsa_fused, nax_ap, f16);
  if (used_qsa_nax) {
  } else if (lc.kv_is_tq4) {
    stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_tq4_p1", f16));
    stream.set_buffer(sc.qsa_q, 0);
    stream.set_buffer(k_main, 1);
    stream.set_buffer(k_sc, 2);
    stream.set_buffer(v_main, 3);
    stream.set_buffer(v_sc, 4);
    stream.set_buffer(sc.qsa_top_blks, 5);
    stream.set_buffer(sc.qsa_gated, 6);
    stream.set_buffer(sc.qsa_part_o, 7);
    stream.set_buffer(sc.qsa_part_m, 8);
    stream.set_buffer(sc.qsa_part_l, 9);
    stream.set_bytes(&ap, sizeof(ap), 10);
    stream.set_buffer(sc.qsa_fused, 11);
    stream.dispatch(MTLSizeMake(1, qa.num_kv_heads, L * static_cast<std::uint32_t>(splits)), MTLSizeMake(128, 1, 1));
  } else if (qa.head_dim == 256u && qa.num_heads == qa.num_kv_heads * 8u && qa.compress_ratio == 4u) {
    stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_dense_gqa8_p1", f16));
    stream.set_buffer(sc.qsa_q, 0);
    stream.set_buffer(k_main, 1);
    stream.set_buffer(v_main, 2);
    stream.set_buffer(sc.qsa_top_blks, 3);
    stream.set_buffer(sc.qsa_gated, 4);
    stream.set_buffer(sc.qsa_part_o, 5);
    stream.set_buffer(sc.qsa_part_m, 6);
    stream.set_buffer(sc.qsa_part_l, 7);
    stream.set_bytes(&ap, sizeof(ap), 8);
    stream.set_buffer(sc.qsa_fused, 9);
    stream.dispatch(MTLSizeMake(1, qa.num_kv_heads, L * static_cast<std::uint32_t>(splits)), MTLSizeMake(128, 1, 1));
  } else {
    stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_dense_p1", f16));
    stream.set_buffer(sc.qsa_q, 0);
    stream.set_buffer(k_main, 1);
    stream.set_buffer(v_main, 2);
    stream.set_buffer(sc.qsa_top_blks, 3);
    stream.set_buffer(sc.qsa_gated, 4);
    stream.set_buffer(sc.qsa_part_o, 5);
    stream.set_buffer(sc.qsa_part_m, 6);
    stream.set_buffer(sc.qsa_part_l, 7);
    stream.set_bytes(&ap, sizeof(ap), 8);
    stream.set_buffer(sc.qsa_fused, 9);
    stream.dispatch(MTLSizeMake(1, qa.num_heads, L * static_cast<std::uint32_t>(splits)), MTLSizeMake(32, 1, 1));
  }
  stream.barrier();
  if (splits > 1) {
    stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_p2", f16));
    stream.set_buffer(sc.qsa_part_o, 0);
    stream.set_buffer(sc.qsa_part_m, 1);
    stream.set_buffer(sc.qsa_part_l, 2);
    stream.set_buffer(sc.qsa_gated, 3);
    stream.set_bytes(&ap, sizeof(ap), 4);
    stream.set_buffer(sc.qsa_fused, 5);
    stream.dispatch(MTLSizeMake(1, qa.num_heads, L), MTLSizeMake(32, 1, 1));
    stream.barrier();
  }
  oxil_stage_prof_mark(stream, kProfQsaAttn);

  encode_q4_linear(stream, arena, qa.o_proj, sc.qsa_gated, sc.branch_out, L, sc, f16, f16);
  stream.barrier();
  oxil_stage_prof_mark(stream, kProfQsaOut);
}

}  // namespace oxil::metal
