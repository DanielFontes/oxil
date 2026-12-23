#import "oxil_qwen4.hpp"
#import "oxil_qwen4_batch_spec.hpp"
#import "oxil_qgemm.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace oxil::metal {

namespace {

inline std::uint64_t align256(std::uint64_t n) noexcept { return (n + 255ULL) & ~255ULL; }

inline BufRef slice_ref(const BufRef& base, std::uint64_t byte_off, std::uint64_t byte_len = 0ULL) noexcept {
  return BufRef{base.mtl_buf, base.offset + byte_off, byte_len};
}

struct Q4HcNormParams {
  std::uint32_t L, H, HC, norm_groups, has_pending, emit_updated;
  float eps;
  std::uint32_t capture_slot;
};
struct Q4PleParams {
  std::uint32_t L, H, HC, state_len, kernel_size, dilation;
  float eps, inv_sqrt_h;
  std::uint32_t nk_groups, nq_groups, nc_groups, pad;
  std::uint32_t parent_packed[4], depth_packed[4];
};
struct Q4PleCommitParams {
  std::uint32_t width, state_len, keep, pad;
  std::uint32_t commit_idx[16];
};
struct Q4GdnParams {
  std::uint32_t L, HK, HV, D, is_tree, has_state, use_sigmoid_gate;
  float eps;
  std::uint32_t a_log_dtype, write_state, step_chunk, pad1;
  std::uint32_t parent_packed[4], load_packed[4], save_packed[4];
};
struct Q4QsaPrepParams {
  std::uint32_t NQ, NKV, D, N_IDX, D_IDX, L, kv_cap, past_len;
  std::int32_t rope_offset;
  std::uint32_t kv_is_tq4;
  float neg_log2_step, eps;
  std::uint32_t depth_packed[4];
};
struct Q4QsaPoolParams {
  std::uint32_t tail_len, add_len, compress, prev_blocks;
  std::int32_t rope_blk_off;
  std::uint32_t commit_mode;
  float neg_log2_step, eps;
  std::uint32_t commit_idx[16];
};
struct Q4QsaSelectParams {
  std::uint32_t L, n_blk, past_len, compress, k_sel, h_idx, d_idx;
  std::uint32_t n_pages_total, valid_pages, page_blk, k_pages;
  float inv_sqrt_d;
};
struct Q4QsaAttnParams {
  std::uint32_t L, NQ, NKV, D, kv_cap;
  std::int32_t past_len;
  std::uint32_t is_tree;
  std::int32_t compress, k_sel, has_sparse, splits;
  float scale;
  std::uint32_t is_tq4, fused_w, pad0, pad1;
  std::uint32_t ancestor_mask_packed[8];
};

}  // namespace

std::uint64_t qsa_lane_score_bytes(
    const Qwen4QsaDesc& qa, const Qwen4LayerCacheDesc& lc, std::uint32_t lb, bool is_tree) noexcept {
  const std::uint32_t new_blks = (!is_tree) ? ((lc.raw_tail_len + lb) / qa.compress_ratio) : 0u;
  const std::uint32_t eff_blks = lc.pooled_blocks + new_blks;
  if (eff_blks <= qa.block_topk) return 0ULL;
  const bool use_quest = (lc.quest_page_topk > 0u && lc.quest_buf != 0ULL &&
      static_cast<std::uint64_t>(eff_blks) >
          static_cast<std::uint64_t>(lc.quest_page_topk) * lc.quest_page_blocks);
  if (use_quest) {
    const std::uint64_t pb = lc.quest_page_blocks;
    const std::uint64_t n_pt = (eff_blks + pb - 1ULL) / pb;
    const std::uint64_t n_cand = static_cast<std::uint64_t>(lc.quest_page_topk) * pb;
    return align256(static_cast<std::uint64_t>(lb) * std::max(n_pt, n_cand) * 4ULL);
  }
  return align256(static_cast<std::uint64_t>(lb) * static_cast<std::uint64_t>(eff_blks) * 4ULL);
}

void encode_q4_ple_batch_spec(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly, rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    const Qwen4TreeMeta* trees, const std::uint32_t* row_off, std::uint32_t B, std::uint32_t M_tot,
    std::uint32_t n_layers, std::uint32_t li, const Qwen4ScratchRefs& sc,
    BufRef& cur_hyper, BufRef& alt_hyper, bool& has_pending,
    std::uint64_t ple_emb_buf, std::uint64_t ple_emb_off, bool ple_emb_is_f16) {
  const std::uint32_t H = plan.hidden_size, HC = plan.hc_count;
  const bool f16 = plan.act_is_f16;
  const std::uint64_t row_bytes = static_cast<std::uint64_t>(HC) * H * 2ULL;

  if (has_pending) {
    Q4HcNormParams ip{M_tot, H, HC, 1u, 1u, 1u, plan.rms_norm_eps, 0xFFFFFFFFu};
    stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_inject_only", f16));
    stream.set_buffer(cur_hyper, 0); stream.set_buffer(sc.mlp_out, 1);
    stream.set_buffer(sc.inj_b, 2); stream.set_buffer(alt_hyper, 3);
    stream.set_buffer(sc.oracle_ref, 4); stream.set_bytes(&ip, sizeof(ip), 5);
    stream.dispatch(MTLSizeMake((HC * H + 255u) / 256u, M_tot, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
    std::swap(cur_hyper, alt_hyper);
    has_pending = false;
  }

  encode_q4_linear_parts(
      stream, arena, ly.ple.kv_proj, BufRef{ple_emb_buf, ple_emb_off, 0}, sc.ple_kv,
      M_tot, sc, ple_emb_is_f16, f16);
  stream.barrier();

  Q4PleParams pp{
      M_tot, H, HC, ly.ple.state_len, ly.ple.kernel_size, ly.ple.dilation,
      plan.rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(H)),
      ly.ple.norm_key_groups, ly.ple.norm_query_groups, ly.ple.norm_conv_groups, 0u,
      {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}, {0u, 0u, 0u, 0u}};
  stream.set_pipeline(get_q4_hc_pso("oxil_q4_ple_gate_norm", f16));
  stream.set_buffer(sc.ple_kv, 0); stream.set_buffer(cur_hyper, 1);
  stream.set_buffer(BufRef{ly.ple.norm_key_buf, ly.ple.norm_key_off, 0}, 2);
  stream.set_buffer(BufRef{ly.ple.norm_query_buf, ly.ple.norm_query_off, 0}, 3);
  stream.set_buffer(BufRef{ly.ple.norm_conv_buf, ly.ple.norm_conv_off, 0}, 4);
  stream.set_buffer(sc.ple_gated, 5); stream.set_buffer(sc.ple_normed, 6);
  stream.set_bytes(&pp, sizeof(pp), 7);
  stream.dispatch(MTLSizeMake(1, M_tot * HC, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();

  stream.set_pipeline(get_q4_hc_pso("oxil_q4_ple_conv_add", f16));
  const BufRef conv_w{ly.ple.conv1d_w_buf, ly.ple.conv1d_w_off, 0};
  const std::uint32_t gx = (HC * H + 255u) / 256u;
  bool any_in_place = false;
  for (std::uint32_t b = 0u; b < B; ++b) {
    const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
    const auto& tr = trees[b];
    if (tr.L == 1u) any_in_place = true;
    pp.L = tr.L;
    for (int i = 0; i < 4; ++i) { pp.parent_packed[i] = tr.parent_packed[i]; pp.depth_packed[i] = tr.depth_packed[i]; }
    const std::uint64_t off = static_cast<std::uint64_t>(row_off[b]) * row_bytes;
    const std::uint64_t len_b = static_cast<std::uint64_t>(tr.L) * row_bytes;
    stream.set_buffer(BufRef{lc.ple_conv_buf, lc.ple_conv_off, 0}, 0);
    stream.set_buffer(slice_ref(sc.ple_normed, off, len_b), 1);
    stream.set_buffer(slice_ref(sc.ple_gated, off, len_b), 2);
    stream.set_buffer(conv_w, 3);
    stream.set_buffer(slice_ref(cur_hyper, off, len_b), 4);
    stream.set_buffer(slice_ref(alt_hyper, off, len_b), 5);
    stream.set_bytes(&pp, sizeof(pp), 6);
    stream.dispatch(MTLSizeMake(gx, tr.L, 1), MTLSizeMake(256, 1, 1));
  }
  stream.barrier();
  std::swap(cur_hyper, alt_hyper);

  if (any_in_place) {
    Q4PleCommitParams pcp{HC * H, ly.ple.state_len, 1u, 0u, {0}};
    stream.set_pipeline(get_q4_hc_pso("oxil_q4_ple_commit_state", f16));
    for (std::uint32_t b = 0u; b < B; ++b) {
      if (trees[b].L != 1u) continue;
      const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
      const std::uint64_t off = static_cast<std::uint64_t>(row_off[b]) * row_bytes;
      stream.set_buffer(BufRef{lc.ple_conv_buf, lc.ple_conv_off, 0}, 0);
      stream.set_buffer(slice_ref(sc.ple_normed, off, row_bytes), 1);
      stream.set_bytes(&pcp, sizeof(pcp), 2);
      stream.dispatch(MTLSizeMake(gx, 1, 1), MTLSizeMake(256, 1, 1));
    }
    stream.barrier();
  }
}

void encode_q4_gdn_batch_spec(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly, rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    const Qwen4TreeMeta* trees, const std::uint32_t* row_off,
    const std::uint64_t* g_lane_off, const std::uint64_t* beta_lane_off,
    std::uint32_t B, std::uint32_t M_tot, std::uint32_t n_layers, std::uint32_t li,
    const Qwen4GdnSnapRef& gs, const Qwen4ScratchRefs& sc) {
  const auto& g = ly.gdn;
  const bool f16 = plan.act_is_f16;
  encode_q4_linear_parts(stream, arena, g.in_proj_all, sc.mixed_in, gs.fused, M_tot, sc, f16, f16);
  stream.barrier();

  const bool d128 = (g.head_dim == 128u && (g.num_v_heads & 1u) == 0u);
  const std::uint64_t conv_dim = static_cast<std::uint64_t>(2u * g.num_k_heads + g.num_v_heads) * g.head_dim;
  const std::uint64_t z_dim = static_cast<std::uint64_t>(g.num_v_heads) * g.head_dim;
  const std::uint64_t fused_row_b = (conv_dim + z_dim + 2ULL * g.num_v_heads) * 2ULL;
  const std::uint64_t qk_row_b = static_cast<std::uint64_t>(g.num_k_heads) * g.head_dim * 2ULL;
  const std::uint64_t v_row_b = static_cast<std::uint64_t>(g.num_v_heads) * g.head_dim * 2ULL;
  const BufRef cw{g.conv1d_w_buf, g.conv1d_w_off, 0};
  const BufRef al{g.a_log_buf, g.a_log_off, 0};
  const BufRef dtb{g.dt_bias_buf, g.dt_bias_off, 0};
  const MTLSize prep_tg = MTLSizeMake(d128 ? 32u : g.head_dim, 1, 1);

  stream.set_pipeline(get_q4_gdn_pso(d128 ? "oxil_q4_gdn_prep_d128" : "oxil_q4_gdn_prep", f16));
  for (std::uint32_t b = 0u; b < B; ++b) {
    const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
    const auto& tr = trees[b];
    const bool in_place = (tr.L == 1u);
    const std::uint32_t prep_chunk = (d128 && !in_place && tr.L >= 4u) ? 2u : 0u;
    const std::uint32_t prep_z = (prep_chunk > 0u) ? ((tr.L + prep_chunk - 1u) / prep_chunk) : 1u;
    Q4GdnParams gp{
        tr.L, g.num_k_heads, g.num_v_heads, g.head_dim, tr.is_tree ? 1u : 0u,
        lc.gdn_has_state ? 1u : 0u, g.use_sigmoid_gate ? 1u : 0u, plan.rms_norm_eps,
        g.a_log_dtype, in_place ? 1u : 0u, prep_chunk, 0u,
        {tr.parent_packed[0], tr.parent_packed[1], tr.parent_packed[2], tr.parent_packed[3]},
        {tr.load_packed[0], tr.load_packed[1], tr.load_packed[2], tr.load_packed[3]},
        {tr.save_packed[0], tr.save_packed[1], tr.save_packed[2], tr.save_packed[3]}};
    const BufRef conv_b{lc.gdn_conv_buf, lc.gdn_conv_off, 0};
    stream.set_buffer(conv_b, 0);
    stream.set_buffer(slice_ref(gs.fused, row_off[b] * fused_row_b, tr.L * fused_row_b), 1);
    stream.set_buffer(cw, 2); stream.set_buffer(al, 3); stream.set_buffer(dtb, 4);
    stream.set_buffer(slice_ref(sc.gdn_q, row_off[b] * qk_row_b, tr.L * qk_row_b), 5);
    stream.set_buffer(slice_ref(gs.k, row_off[b] * qk_row_b, tr.L * qk_row_b), 6);
    stream.set_buffer(slice_ref(gs.v, row_off[b] * v_row_b, tr.L * v_row_b), 7);
    stream.set_buffer(slice_ref(gs.g, g_lane_off[b]), 8);
    stream.set_buffer(slice_ref(gs.beta, beta_lane_off[b]), 9);
    stream.set_buffer(in_place ? conv_b : sc.gdn_conv_tmp, 10);
    stream.set_bytes(&gp, sizeof(gp), 11);
    stream.dispatch(
        d128 ? MTLSizeMake(1, 2u * g.num_k_heads + g.num_v_heads + 1u, prep_z)
             : MTLSizeMake(1, 2u * g.num_k_heads + g.num_v_heads, 1),
        prep_tg);
  }
  stream.barrier();

  const MTLSize ver_grid = MTLSizeMake(8, g.num_v_heads, 1);
  for (std::uint32_t b = 0u; b < B; ++b) {
    const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
    const auto& tr = trees[b];
    const bool in_place = (tr.L == 1u);
    const char* verify_fn = "oxil_q4_gdn_verify";
    if (d128) {
      if (!tr.is_tree) verify_fn = (tr.L <= 8u) ? "oxil_q4_gdn_verify_l8" : "oxil_q4_gdn_verify_l16_lin";
      else if (tr.max_fork_slots <= 1u) verify_fn = (tr.L <= 8u) ? "oxil_q4_gdn_verify_tree_s1_l8" : "oxil_q4_gdn_verify_tree_s1_l16";
      else if (tr.max_fork_slots <= 3u) verify_fn = "oxil_q4_gdn_verify_s3";
    }
    Q4GdnParams gp{
        tr.L, g.num_k_heads, g.num_v_heads, g.head_dim, tr.is_tree ? 1u : 0u,
        lc.gdn_has_state ? 1u : 0u, g.use_sigmoid_gate ? 1u : 0u, plan.rms_norm_eps,
        g.a_log_dtype, in_place ? 1u : 0u, 0u, 0u,
        {tr.parent_packed[0], tr.parent_packed[1], tr.parent_packed[2], tr.parent_packed[3]},
        {tr.load_packed[0], tr.load_packed[1], tr.load_packed[2], tr.load_packed[3]},
        {tr.save_packed[0], tr.save_packed[1], tr.save_packed[2], tr.save_packed[3]}};
    const BufRef state_b{lc.gdn_state_buf, lc.gdn_state_off, 0};
    stream.set_pipeline(get_q4_gdn_pso(verify_fn, f16));
    stream.set_buffer(slice_ref(sc.gdn_q, row_off[b] * qk_row_b, tr.L * qk_row_b), 0);
    stream.set_buffer(slice_ref(gs.k, row_off[b] * qk_row_b, tr.L * qk_row_b), 1);
    stream.set_buffer(slice_ref(gs.v, row_off[b] * v_row_b, tr.L * v_row_b), 2);
    stream.set_buffer(slice_ref(gs.g, g_lane_off[b]), 3);
    stream.set_buffer(slice_ref(gs.beta, beta_lane_off[b]), 4);
    stream.set_buffer(state_b, 5);
    stream.set_buffer(slice_ref(sc.gdn_out, row_off[b] * v_row_b, tr.L * v_row_b), 6);
    stream.set_buffer(in_place ? state_b : sc.gdn_state_tmp, 7);
    stream.set_bytes(&gp, sizeof(gp), 8);
    stream.dispatch(ver_grid, MTLSizeMake(128, 1, 1));
  }
  stream.barrier();

  Q4GdnParams ngp{
      M_tot, g.num_k_heads, g.num_v_heads, g.head_dim, 0u, 1u,
      g.use_sigmoid_gate ? 1u : 0u, plan.rms_norm_eps, g.a_log_dtype, 0u, 0u, 0u, {}, {}, {}};
  stream.set_pipeline(get_q4_gdn_pso(d128 ? "oxil_q4_gdn_norm_gate_d128" : "oxil_q4_gdn_norm_gate", f16));
  stream.set_buffer(sc.gdn_out, 0);
  stream.set_buffer(BufRef{g.norm_w_buf, g.norm_w_off, 0}, 1);
  stream.set_buffer(gs.fused, 2);
  stream.set_buffer(sc.gdn_gated, 3);
  stream.set_bytes(&ngp, sizeof(ngp), 4);
  stream.dispatch(MTLSizeMake(1, M_tot * g.num_v_heads, 1), MTLSizeMake(d128 ? 32u : 128u, 1, 1));
  stream.barrier();

  encode_q4_linear(stream, arena, g.out_proj, sc.gdn_gated, sc.branch_out, M_tot, sc, f16, f16);
  stream.barrier();
}

void encode_q4_qsa_batch_spec(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly, rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    const Qwen4TreeMeta* trees, const std::uint32_t* row_off, std::uint32_t B, std::uint32_t M_tot,
    std::uint32_t n_layers, std::uint32_t li, const BufRef& raw_k_idx_all, const Qwen4ScratchRefs& sc) {
  const auto& qa = ly.qsa;
  const bool f16 = plan.act_is_f16;
  encode_q4_linear_parts(stream, arena, qa.qkv_idx_proj, sc.mixed_in, sc.qsa_fused, M_tot, sc, f16, f16);
  stream.barrier();

  const float neg_log2_step = static_cast<float>(-std::log2(static_cast<double>(qa.rope_theta)) / 32.0);
  const std::uint32_t fused_w =
      (2u * qa.num_heads + 2u * qa.num_kv_heads) * qa.head_dim + (qa.idx_heads + 1u) * qa.idx_dim;
  const std::uint64_t fused_row_b = static_cast<std::uint64_t>(fused_w) * 2ULL;
  const std::uint64_t q_row_b = static_cast<std::uint64_t>(qa.num_heads) * qa.head_dim * 2ULL;
  const std::uint64_t qidx_row_b = static_cast<std::uint64_t>(qa.idx_heads) * qa.idx_dim * 2ULL;
  const std::uint64_t kidx_row_b = static_cast<std::uint64_t>(qa.idx_dim) * 2ULL;

  const BufRef qn{qa.q_norm_buf, qa.q_norm_off, 0};
  const BufRef kn{qa.k_norm_buf, qa.k_norm_off, 0};
  const BufRef qiln{qa.q_idx_ln_buf, qa.q_idx_ln_off, 0};
  const std::uint32_t prep_y = qa.num_heads + 2u * qa.num_kv_heads + qa.idx_heads + 1u;
  stream.set_pipeline(get_q4_qsa_prep_pso("oxil_q4_qsa_prep_scatter", f16));
  for (std::uint32_t b = 0u; b < B; ++b) {
    const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
    const auto& tr = trees[b];
    const BufRef km{lc.k_main_buf, lc.k_main_off, 0}, ks{lc.k_sc_buf, lc.k_sc_off, 0};
    const BufRef vm{lc.v_main_buf, lc.v_main_off, 0}, vs{lc.v_sc_buf, lc.v_sc_off, 0};
    Q4QsaPrepParams qpp{
        qa.num_heads, qa.num_kv_heads, qa.head_dim, qa.idx_heads, qa.idx_dim, tr.L,
        lc.kv_cap, lc.kv_offset, lc.rope_offset, lc.kv_is_tq4 ? 1u : 0u,
        neg_log2_step, plan.rms_norm_eps,
        {tr.depth_packed[0], tr.depth_packed[1], tr.depth_packed[2], tr.depth_packed[3]}};
    stream.set_buffer(slice_ref(sc.qsa_fused, row_off[b] * fused_row_b, tr.L * fused_row_b), 0);
    stream.set_buffer(qn, 1); stream.set_buffer(kn, 2); stream.set_buffer(qiln, 3);
    stream.set_buffer(slice_ref(sc.qsa_q, row_off[b] * q_row_b, tr.L * q_row_b), 4);
    stream.set_buffer(slice_ref(sc.qsa_q_idx, row_off[b] * qidx_row_b, tr.L * qidx_row_b), 5);
    stream.set_buffer(slice_ref(raw_k_idx_all, row_off[b] * kidx_row_b, tr.L * kidx_row_b), 6);
    stream.set_buffer(km, 7); stream.set_buffer(lc.kv_is_tq4 ? ks : km, 8);
    stream.set_buffer(vm, 9); stream.set_buffer(lc.kv_is_tq4 ? vs : vm, 10);
    stream.set_bytes(&qpp, sizeof(qpp), 11);
    stream.dispatch(MTLSizeMake(1, prep_y, tr.L), MTLSizeMake(32, 1, 1));
  }
  stream.barrier();

  std::uint32_t eff_blks[kMaxBatchStreams] = {};
  bool has_sparse[kMaxBatchStreams] = {}, use_quest[kMaxBatchStreams] = {};
  std::uint64_t score_off[kMaxBatchStreams] = {};
  bool any_pool = false, any_sparse = false, any_quest = false;
  std::uint64_t score_cursor = 0ULL;
  for (std::uint32_t b = 0u; b < B; ++b) {
    const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
    const auto& tr = trees[b];
    const std::uint32_t new_blks = (!tr.is_tree) ? ((lc.raw_tail_len + tr.L) / qa.compress_ratio) : 0u;
    eff_blks[b] = lc.pooled_blocks + new_blks;
    has_sparse[b] = (eff_blks[b] > qa.block_topk);
    use_quest[b] = has_sparse[b] && lc.quest_page_topk > 0u && lc.quest_buf != 0ULL &&
        static_cast<std::uint64_t>(eff_blks[b]) >
            static_cast<std::uint64_t>(lc.quest_page_topk) * lc.quest_page_blocks;
    score_off[b] = score_cursor;
    score_cursor += qsa_lane_score_bytes(qa, lc, tr.L, tr.is_tree);
    if ((has_sparse[b] && !tr.is_tree && new_blks > 0u) || tr.L == 1u) any_pool = true;
    any_sparse |= has_sparse[b];
    any_quest |= use_quest[b];
  }

  if (any_pool) {
    const BufRef kiln{qa.k_idx_ln_buf, qa.k_idx_ln_off, 0};
    stream.set_pipeline(get_q4_qsa_prep_pso("oxil_q4_qsa_pool_step", f16));
    for (std::uint32_t b = 0u; b < B; ++b) {
      const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
      const auto& tr = trees[b];
      const std::uint32_t new_blks = (!tr.is_tree) ? ((lc.raw_tail_len + tr.L) / qa.compress_ratio) : 0u;
      const bool in_place = (tr.L == 1u);
      if (!in_place && !(has_sparse[b] && !tr.is_tree && new_blks > 0u)) continue;
      Q4QsaPoolParams pool_p{
          lc.raw_tail_len, tr.L, qa.compress_ratio, lc.pooled_blocks,
          static_cast<std::int32_t>(lc.pooled_blocks), in_place ? 1u : 0u,
          neg_log2_step, plan.rms_norm_eps,
          {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}};
      stream.set_buffer(BufRef{lc.raw_tail_buf, lc.raw_tail_off, 0}, 0);
      stream.set_buffer(slice_ref(raw_k_idx_all, row_off[b] * kidx_row_b, tr.L * kidx_row_b), 1);
      stream.set_buffer(kiln, 2);
      stream.set_buffer(BufRef{lc.pooled_buf, lc.pooled_off, 0}, 3);
      stream.set_bytes(&pool_p, sizeof(pool_p), 4);
      stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
    }
    stream.barrier();
  }

  if (any_sparse) {
    const float inv_sq = 1.0f / std::sqrt(static_cast<float>(qa.idx_dim));
    for (std::uint32_t b = 0u; b < B; ++b) {
      if (!has_sparse[b]) continue;
      const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
      const auto& tr = trees[b];
      const BufRef qi_b = slice_ref(sc.qsa_q_idx, row_off[b] * qidx_row_b, tr.L * qidx_row_b);
      const BufRef sc_b = slice_ref(sc.qsa_scores, score_off[b]);
      if (use_quest[b]) {
        const std::uint32_t pb = lc.quest_page_blocks, n_pt = (eff_blks[b] + pb - 1u) / pb;
        Q4QsaSelectParams sp1{tr.L, n_pt, lc.kv_offset, qa.compress_ratio, lc.quest_page_topk,
                              qa.idx_heads, qa.idx_dim, n_pt, lc.quest_pages, pb, 0u, inv_sq};
        stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_score_pages", f16));
        stream.set_buffer(qi_b, 0); stream.set_buffer(BufRef{lc.quest_buf, lc.quest_off, 0}, 1);
        stream.set_buffer(sc_b, 2); stream.set_bytes(&sp1, sizeof(sp1), 3);
        stream.dispatch(MTLSizeMake((n_pt + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
      } else {
        const bool mma_sc = (tr.L >= 3u && qa.idx_heads <= 4u && qa.idx_dim == 128u);
        Q4QsaSelectParams sp{tr.L, eff_blks[b], lc.kv_offset, qa.compress_ratio, qa.block_topk,
                             qa.idx_heads, qa.idx_dim, 0u, 0u, 16u, 0u, inv_sq};
        stream.set_pipeline(get_q4_qsa_select_pso(
            mma_sc ? "oxil_q4_qsa_score_blocks_mma" : "oxil_q4_qsa_score_blocks", f16));
        stream.set_buffer(qi_b, 0); stream.set_buffer(BufRef{lc.pooled_buf, lc.pooled_off, 0}, 1);
        stream.set_buffer(sc_b, 2); stream.set_bytes(&sp, sizeof(sp), 3);
        stream.dispatch(MTLSizeMake(mma_sc ? ((eff_blks[b] + 31u) / 32u) : ((eff_blks[b] + 15u) / 16u), 1, 1),
                        MTLSizeMake(128, 1, 1));
      }
    }
    stream.barrier();

    stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", f16));
    for (std::uint32_t b = 0u; b < B; ++b) {
      if (!has_sparse[b]) continue;
      const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
      const auto& tr = trees[b];
      const BufRef sc_b = slice_ref(sc.qsa_scores, score_off[b]);
      if (use_quest[b]) {
        const std::uint32_t pb = lc.quest_page_blocks, n_pt = (eff_blks[b] + pb - 1u) / pb;
        const BufRef pid_b = slice_ref(sc.qsa_page_ids, static_cast<std::uint64_t>(row_off[b]) * 1024ULL * 4ULL);
        Q4QsaSelectParams sp_p{tr.L, n_pt, n_pt, 1u, lc.quest_page_topk, qa.idx_heads, qa.idx_dim,
                               n_pt, lc.quest_pages, pb, 0u, inv_sq};
        stream.set_buffer(sc_b, 0); stream.set_buffer(pid_b, 1); stream.set_buffer(pid_b, 2);
        stream.set_bytes(&sp_p, sizeof(sp_p), 3);
        stream.dispatch(MTLSizeMake(1, tr.L, 1), MTLSizeMake(512, 1, 1));
      } else {
        const BufRef tb_b = slice_ref(sc.qsa_top_blks, static_cast<std::uint64_t>(row_off[b]) * 512ULL * 4ULL);
        Q4QsaSelectParams sp{tr.L, eff_blks[b], lc.kv_offset, qa.compress_ratio, qa.block_topk,
                             qa.idx_heads, qa.idx_dim, 0u, 0u, 16u, 0u, inv_sq};
        stream.set_buffer(sc_b, 0); stream.set_buffer(tb_b, 1); stream.set_buffer(tb_b, 2);
        stream.set_bytes(&sp, sizeof(sp), 3);
        stream.dispatch(MTLSizeMake(1, tr.L, 1), MTLSizeMake(512, 1, 1));
      }
    }
    stream.barrier();

    if (any_quest) {
      stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_score_cand", f16));
      for (std::uint32_t b = 0u; b < B; ++b) {
        if (!use_quest[b]) continue;
        const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
        const auto& tr = trees[b];
        const std::uint32_t pb = lc.quest_page_blocks, n_pt = (eff_blks[b] + pb - 1u) / pb;
        const std::uint32_t kp = lc.quest_page_topk, n_cand = kp * pb;
        const BufRef qi_b = slice_ref(sc.qsa_q_idx, row_off[b] * qidx_row_b, tr.L * qidx_row_b);
        const BufRef pid_b = slice_ref(sc.qsa_page_ids, static_cast<std::uint64_t>(row_off[b]) * 1024ULL * 4ULL);
        const BufRef sc_b = slice_ref(sc.qsa_scores, score_off[b]);
        Q4QsaSelectParams sp2{tr.L, eff_blks[b], lc.kv_offset, qa.compress_ratio, qa.block_topk,
                              qa.idx_heads, qa.idx_dim, n_pt, lc.quest_pages, pb, kp, inv_sq};
        stream.set_buffer(qi_b, 0); stream.set_buffer(BufRef{lc.pooled_buf, lc.pooled_off, 0}, 1);
        stream.set_buffer(pid_b, 2); stream.set_buffer(sc_b, 3); stream.set_bytes(&sp2, sizeof(sp2), 4);
        stream.dispatch(MTLSizeMake((n_cand + 15u) / 16u, tr.L, 1), MTLSizeMake(128, 1, 1));
      }
      stream.barrier();

      stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", f16));
      for (std::uint32_t b = 0u; b < B; ++b) {
        if (!use_quest[b]) continue;
        const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
        const auto& tr = trees[b];
        const std::uint32_t pb = lc.quest_page_blocks, n_pt = (eff_blks[b] + pb - 1u) / pb;
        const std::uint32_t kp = lc.quest_page_topk, n_cand = kp * pb;
        const BufRef pid_b = slice_ref(sc.qsa_page_ids, static_cast<std::uint64_t>(row_off[b]) * 1024ULL * 4ULL);
        const BufRef tb_b = slice_ref(sc.qsa_top_blks, static_cast<std::uint64_t>(row_off[b]) * 512ULL * 4ULL);
        const BufRef sc_b = slice_ref(sc.qsa_scores, score_off[b]);
        Q4QsaSelectParams sp3{tr.L, n_cand, lc.kv_offset, qa.compress_ratio, qa.block_topk,
                              qa.idx_heads, qa.idx_dim, n_pt, lc.quest_pages, pb, kp, inv_sq};
        stream.set_buffer(sc_b, 0); stream.set_buffer(tb_b, 1); stream.set_buffer(pid_b, 2);
        stream.set_bytes(&sp3, sizeof(sp3), 3);
        stream.dispatch(MTLSizeMake(1, tr.L, 1), MTLSizeMake(512, 1, 1));
      }
      stream.barrier();
    }
  }

  const std::uint64_t part_o_row_b = static_cast<std::uint64_t>(qa.num_heads) * 8ULL * qa.head_dim * 4ULL;
  const std::uint64_t part_ml_row_b = align256(static_cast<std::uint64_t>(qa.num_heads) * 8ULL * 4ULL);
  const bool gqa8_dense = (qa.head_dim == 256u && qa.num_heads == qa.num_kv_heads * 8u && qa.compress_ratio == 4u);
  std::int32_t splits[kMaxBatchStreams] = {};
  bool any_split = false;

  for (std::uint32_t b = 0u; b < B; ++b) {
    const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
    const auto& tr = trees[b];
    const std::uint32_t eff_kv = has_sparse[b] ? (qa.block_topk * qa.compress_ratio) : (lc.kv_offset + tr.L);
    splits[b] = (eff_kv >= 512u) ? 8 : ((eff_kv >= 128u) ? 4 : 1);
    any_split |= (splits[b] > 1);
    const BufRef q_b = slice_ref(sc.qsa_q, row_off[b] * q_row_b, tr.L * q_row_b);
    const BufRef gated_b = slice_ref(sc.qsa_gated, row_off[b] * q_row_b, tr.L * q_row_b);
    const BufRef fused_b = slice_ref(sc.qsa_fused, row_off[b] * fused_row_b, tr.L * fused_row_b);
    const BufRef tb_b = slice_ref(sc.qsa_top_blks, static_cast<std::uint64_t>(row_off[b]) * 512ULL * 4ULL);
    const BufRef po_b = slice_ref(sc.qsa_part_o, row_off[b] * part_o_row_b, tr.L * part_o_row_b);
    const BufRef pm_b = slice_ref(sc.qsa_part_m, row_off[b] * part_ml_row_b, tr.L * part_ml_row_b);
    const BufRef pl_b = slice_ref(sc.qsa_part_l, row_off[b] * part_ml_row_b, tr.L * part_ml_row_b);
    const BufRef km{lc.k_main_buf, lc.k_main_off, 0}, vm{lc.v_main_buf, lc.v_main_off, 0};
    Q4QsaAttnParams ap{
        tr.L, qa.num_heads, qa.num_kv_heads, qa.head_dim, lc.kv_cap,
        static_cast<std::int32_t>(lc.kv_offset), tr.is_tree ? 1u : 0u,
        static_cast<std::int32_t>(qa.compress_ratio), static_cast<std::int32_t>(qa.block_topk),
        has_sparse[b] ? 1 : 0, splits[b], qa.scale, lc.kv_is_tq4 ? 1u : 0u, fused_w, 0u, 0u,
        {tr.mask_packed[0], tr.mask_packed[1], tr.mask_packed[2], tr.mask_packed[3],
         tr.mask_packed[4], tr.mask_packed[5], tr.mask_packed[6], tr.mask_packed[7]}};
    if (lc.kv_is_tq4) {
      stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_tq4_p1", f16));
      stream.set_buffer(q_b, 0); stream.set_buffer(km, 1);
      stream.set_buffer(BufRef{lc.k_sc_buf, lc.k_sc_off, 0}, 2);
      stream.set_buffer(vm, 3); stream.set_buffer(BufRef{lc.v_sc_buf, lc.v_sc_off, 0}, 4);
      stream.set_buffer(tb_b, 5); stream.set_buffer(gated_b, 6);
      stream.set_buffer(po_b, 7); stream.set_buffer(pm_b, 8); stream.set_buffer(pl_b, 9);
      stream.set_bytes(&ap, sizeof(ap), 10); stream.set_buffer(fused_b, 11);
      stream.dispatch(MTLSizeMake(1, qa.num_kv_heads, tr.L * static_cast<std::uint32_t>(splits[b])), MTLSizeMake(128, 1, 1));
    } else if (gqa8_dense) {
      stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_dense_gqa8_p1", f16));
      stream.set_buffer(q_b, 0); stream.set_buffer(km, 1); stream.set_buffer(vm, 2);
      stream.set_buffer(tb_b, 3); stream.set_buffer(gated_b, 4);
      stream.set_buffer(po_b, 5); stream.set_buffer(pm_b, 6); stream.set_buffer(pl_b, 7);
      stream.set_bytes(&ap, sizeof(ap), 8); stream.set_buffer(fused_b, 9);
      stream.dispatch(MTLSizeMake(1, qa.num_kv_heads, tr.L * static_cast<std::uint32_t>(splits[b])), MTLSizeMake(128, 1, 1));
    } else {
      stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_dense_p1", f16));
      stream.set_buffer(q_b, 0); stream.set_buffer(km, 1); stream.set_buffer(vm, 2);
      stream.set_buffer(tb_b, 3); stream.set_buffer(gated_b, 4);
      stream.set_buffer(po_b, 5); stream.set_buffer(pm_b, 6); stream.set_buffer(pl_b, 7);
      stream.set_bytes(&ap, sizeof(ap), 8); stream.set_buffer(fused_b, 9);
      stream.dispatch(MTLSizeMake(1, qa.num_heads, tr.L * static_cast<std::uint32_t>(splits[b])), MTLSizeMake(32, 1, 1));
    }
  }
  stream.barrier();

  if (any_split) {
    stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_p2", f16));
    for (std::uint32_t b = 0u; b < B; ++b) {
      if (splits[b] <= 1) continue;
      const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
      const auto& tr = trees[b];
      Q4QsaAttnParams ap{
          tr.L, qa.num_heads, qa.num_kv_heads, qa.head_dim, lc.kv_cap,
          static_cast<std::int32_t>(lc.kv_offset), tr.is_tree ? 1u : 0u,
          static_cast<std::int32_t>(qa.compress_ratio), static_cast<std::int32_t>(qa.block_topk),
          has_sparse[b] ? 1 : 0, splits[b], qa.scale, lc.kv_is_tq4 ? 1u : 0u, fused_w, 0u, 0u,
          {tr.mask_packed[0], tr.mask_packed[1], tr.mask_packed[2], tr.mask_packed[3],
           tr.mask_packed[4], tr.mask_packed[5], tr.mask_packed[6], tr.mask_packed[7]}};
      stream.set_buffer(slice_ref(sc.qsa_part_o, row_off[b] * part_o_row_b, tr.L * part_o_row_b), 0);
      stream.set_buffer(slice_ref(sc.qsa_part_m, row_off[b] * part_ml_row_b, tr.L * part_ml_row_b), 1);
      stream.set_buffer(slice_ref(sc.qsa_part_l, row_off[b] * part_ml_row_b, tr.L * part_ml_row_b), 2);
      stream.set_buffer(slice_ref(sc.qsa_gated, row_off[b] * q_row_b, tr.L * q_row_b), 3);
      stream.set_bytes(&ap, sizeof(ap), 4);
      stream.set_buffer(slice_ref(sc.qsa_fused, row_off[b] * fused_row_b, tr.L * fused_row_b), 5);
      stream.dispatch(MTLSizeMake(1, qa.num_heads, tr.L), MTLSizeMake(32, 1, 1));
    }
    stream.barrier();
  }

  encode_q4_linear(stream, arena, qa.o_proj, sc.qsa_gated, sc.branch_out, M_tot, sc, f16, f16);
  stream.barrier();
}

}  // namespace oxil::metal
