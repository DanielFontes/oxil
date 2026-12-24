#import "oxil_qwen4.hpp"
#import "oxil_nax_reg.hpp"
#import "oxil_qgemm.hpp"
#import "oxil_qgemm_a9_reg.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <cmath>
#include <utility>

namespace oxil::metal {

namespace {

struct Q4HcNormParams {
  std::uint32_t L;
  std::uint32_t H;
  std::uint32_t HC;
  std::uint32_t norm_groups;
  std::uint32_t has_pending;
  std::uint32_t emit_updated;
  float eps;
  std::uint32_t capture_slot;
};

struct Q4HcDownParams {
  std::uint32_t L;
  std::uint32_t down_dim;
  std::uint32_t HC;
  std::uint32_t has_inject;
};

struct Q4HcMixParams {
  std::uint32_t L;
  std::uint32_t H;
  std::uint32_t HC;
  std::int32_t tap_slot;
  std::uint32_t total_taps;
  std::uint32_t tap_mode;
  std::uint32_t pad0;
  std::uint32_t pad1;
};

struct Q4HcFusedParams {
  std::uint32_t L;
  std::uint32_t H;
  std::uint32_t norm_groups;
  std::uint32_t has_pending;
  std::uint32_t emit_updated;
  std::uint32_t has_inj;
  std::uint32_t d_f16;
  std::uint32_t u_f16;
  std::int32_t tap_slot;
  std::uint32_t total_taps;
  std::uint32_t tap_mode;
  float eps;
};

struct Q4PleParams {
  std::uint32_t L;
  std::uint32_t H;
  std::uint32_t HC;
  std::uint32_t state_len;
  std::uint32_t kernel_size;
  std::uint32_t dilation;
  float eps;
  float inv_sqrt_h;
  std::uint32_t nk_groups;
  std::uint32_t nq_groups;
  std::uint32_t nc_groups;
  std::uint32_t pad;
  std::uint32_t parent_packed[4];
  std::uint32_t depth_packed[4];
};

struct Q4CopySliceParams {
  std::uint32_t L;
  std::uint32_t part_n;
  std::uint32_t total_n;
  std::uint32_t col_off;
};

struct Q4PleCommitParams {
  std::uint32_t width;
  std::uint32_t state_len;
  std::uint32_t keep;
  std::uint32_t pad;
  std::uint32_t commit_idx[16];
};

struct Q4MoeParams {
  std::uint32_t L;
  std::uint32_t H;
  std::uint32_t NI;
  std::uint32_t NE;
  std::uint32_t TOPK;
  std::uint32_t has_packed_sg;
  std::uint32_t rt_f16;
  std::uint32_t sh_f16;
  std::uint32_t norm_topk_prob;
  std::uint32_t gu_q4_fast;
  std::uint32_t dn_q4_fast;
  std::uint32_t skip_shared;
};

}  // namespace

void encode_q4_linear(
    OxilCommandStream& stream,
    OxilArena& arena,
    const DFlashLinearDesc& lin,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    const Qwen4ScratchRefs& sc,
    bool x_is_f16,
    bool y_is_f16,
    bool reuse_prescaled,
    std::uint32_t y_stride,
    std::uint32_t y_col_off) {
  if (lin.kind == 2u || lin.kind == 3u) {
    encode_q4_fitq_linear(stream, lin, x, y, m, sc.fitq_x_rot, sc.fitq_partial, x_is_f16, y_is_f16);
    return;
  }
  const std::uint32_t n = lin.out_features;
  const std::uint32_t k = lin.in_features;
  const std::uint32_t flags = (x_is_f16 ? 1u : 0u) | (lin.is_f16 ? 2u : 0u) | (y_is_f16 ? 4u : 0u);
  const BufRef w{lin.w_buf, lin.w_off, 0};
  const bool need_pre = qgemm_needs_prescale(
      stream.using_metal4(), m, n, k, lin.bits, lin.group_size, 0u, flags, lin.w_off);
  const bool use_t16 = !need_pre && lin.bits > 0u &&
      qgemm_wants_a9_table16(m) &&
      qgemm_a9_reg_eligible(m, k, lin.bits, lin.group_size, lin.w_off);
  if (need_pre && !reuse_prescaled) {
    encode_prescale_x(stream, x, sc.x_mma, sc.x_unscale, m, k, x_is_f16);
    stream.barrier();
  } else if (use_t16 && !reuse_prescaled) {
    encode_table16_x(stream, x, sc.x_mma, sc.x_unscale, m, k, x_is_f16);
    stream.barrier();
  }
  const BufRef* px = (need_pre || use_t16) ? &sc.x_mma : nullptr;
  const BufRef* pu = (need_pre || use_t16) ? &sc.x_unscale : nullptr;
  if (lin.bits == 0u) {
    encode_dense_bf16_auto(stream, arena, x, w, y, m, n, k, px, pu, flags, y_stride, y_col_off);
  } else {
    const BufRef s{lin.s_buf, lin.s_off, 0};
    const BufRef b{lin.b_buf, lin.b_off, 0};
    encode_qgemm_auto(
        stream, arena, x, w, s, b, y, m, n, k, lin.bits, lin.group_size,
        0u, 0u, px, pu, flags, y_stride, y_col_off);
  }
}

void encode_q4_linear_parts(
    OxilCommandStream& stream,
    OxilArena& arena,
    const rust::Vec<DFlashLinearDesc>& parts,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    const Qwen4ScratchRefs& sc,
    bool x_is_f16,
    bool y_is_f16) {
  if (parts.empty()) return;
  if (parts.size() == 1) {
    encode_q4_linear(stream, arena, parts[0], x, y, m, sc, x_is_f16, y_is_f16);
    return;
  }
  bool any_pre = false;
  bool any_fitq = false;
  bool any_a9_t16 = false;
  const bool wants_t16 = qgemm_wants_a9_table16(m);
  std::uint32_t total_n = 0u;
  for (const auto& p : parts) {
    if (p.kind >= 2u) {
      any_fitq = true;
    } else {
      const std::uint32_t pf = (x_is_f16 ? 1u : 0u) | (p.is_f16 ? 2u : 0u) | (y_is_f16 ? 4u : 0u);
      if (qgemm_needs_prescale(
              stream.using_metal4(), m, p.out_features, p.in_features, p.bits, p.group_size, 0u, pf, p.w_off)) {
        any_pre = true;
      } else if (wants_t16 && p.bits > 0u &&
                 qgemm_a9_reg_eligible(m, p.in_features, p.bits, p.group_size, p.w_off)) {
        any_a9_t16 = true;
      }
    }
    total_n += p.out_features;
  }
  const bool do_a9_t16 = !any_pre && any_a9_t16 && parts.size() > 1u &&
      (parts[0].in_features % 64u) == 0u;
  if (any_pre) {
    encode_prescale_x(stream, x, sc.x_mma, sc.x_unscale, m, parts[0].in_features, x_is_f16);
    stream.barrier();
  } else if (do_a9_t16) {
    encode_table16_x(stream, x, sc.x_mma, sc.x_unscale, m, parts[0].in_features, x_is_f16);
    stream.barrier();
  }
  // Zero-copy strided direct write whenever all parts are affine/dense (eliminates `concat_tmp` + copy + barrier!).
  if (!any_fitq) {
    std::uint32_t col_off = 0u;
    for (const auto& p : parts) {
      encode_q4_linear(stream, arena, p, x, y, m, sc, x_is_f16, y_is_f16, any_pre || do_a9_t16, total_n, col_off);
      col_off += p.out_features;
    }
    return;
  }
  if (m == 1u) {
    std::uint64_t col_bytes = 0ULL;
    for (std::size_t idx = 0; idx < parts.size(); ++idx) {
      const auto& p = parts[idx];
      const std::uint64_t pb = static_cast<std::uint64_t>(p.out_features) * 2ULL;
      const BufRef dst{y.mtl_buf, y.offset + col_bytes, pb};
      encode_q4_linear(stream, arena, p, x, dst, 1u, sc, x_is_f16, y_is_f16, any_pre || do_a9_t16);
      if (p.kind >= 2u && idx + 1u < parts.size()) stream.barrier();
      col_bytes += pb;
    }
    return;
  }
  std::uint64_t tmp_off = 0ULL;
  for (std::size_t idx = 0; idx < parts.size(); ++idx) {
    const auto& p = parts[idx];
    const std::uint64_t pb = static_cast<std::uint64_t>(m) * p.out_features * 2ULL;
    const std::uint64_t aligned = (pb + 255ULL) & ~255ULL;
    const BufRef dst{sc.concat_tmp.mtl_buf, sc.concat_tmp.offset + tmp_off, pb};
    encode_q4_linear(stream, arena, p, x, dst, m, sc, x_is_f16, y_is_f16, any_pre || do_a9_t16);
    if (p.kind >= 2u && idx + 1u < parts.size()) stream.barrier();
    tmp_off += aligned;
  }
  stream.barrier();
  id<MTLComputePipelineState> cpso = get_q4_hc_pso("oxil_q4_copy_col_slice", y_is_f16);
  stream.set_pipeline(cpso);
  tmp_off = 0ULL;
  std::uint32_t col_off = 0u;
  for (const auto& p : parts) {
    const std::uint64_t pb = static_cast<std::uint64_t>(m) * p.out_features * 2ULL;
    const std::uint64_t aligned = (pb + 255ULL) & ~255ULL;
    const BufRef src{sc.concat_tmp.mtl_buf, sc.concat_tmp.offset + tmp_off, pb};
    Q4CopySliceParams cp{m, p.out_features, total_n, col_off};
    stream.set_buffer(src, 0);
    stream.set_buffer(y, 1);
    stream.set_bytes(&cp, sizeof(cp), 2);
    stream.dispatch(MTLSizeMake((p.out_features + 255u) / 256u, m, 1), MTLSizeMake(256, 1, 1));
    tmp_off += aligned;
    col_off += p.out_features;
  }
}

void encode_q4_hc_block(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4HcDesc& hc,
    const Qwen4ScratchRefs& sc,
    const BufRef& hyper_in,
    const BufRef* pending_branch,
    const BufRef* pending_inj,
    const BufRef& hyper_out,
    const BufRef& inj_out,
    std::uint32_t L,
    std::uint32_t H,
    std::uint32_t HC,
    float eps,
    bool act_f16,
    bool emit_updated,
    std::int32_t tap_slot,
    std::uint32_t total_taps,
    std::uint32_t tap_mode,
    std::uint32_t capture_slot) {
  const bool can_fuse = (L <= 32u && HC == 4u && H == 2048u && hc.hc_lowrank == 256u
      && hc.down_proj.size() == 1 && hc.down_proj[0].kind == 1u && hc.up_proj.kind == 1u
      && hc.down_proj[0].bits > 0u && hc.up_proj.bits > 0u
      && capture_slot == 0xFFFFFFFFu);

  if (can_fuse) {
    const auto& dp0 = hc.down_proj[0];
    const auto& up0 = hc.up_proj;
    const std::uint32_t bd = dp0.bits, gd = dp0.group_size, bu = up0.bits, gu = up0.group_size;
    Q4HcFusedParams fp{
        L, H, hc.norm_groups, pending_branch ? 1u : 0u, emit_updated ? 1u : 0u,
        hc.has_fused_inject ? 1u : 0u, dp0.is_f16 ? 1u : 0u, up0.is_f16 ? 1u : 0u,
        tap_slot, total_taps, tap_mode, eps};

    if (L <= 2u) {
      const std::uint32_t ndg = (L == 2u) ? 16u : 8u;
      const std::uint32_t ny = 4u * (ndg + (hc.has_fused_inject ? 1u : 0u));
      stream.set_pipeline(get_q4_hc_fused_pso("oxil_q4_hc_norm_down_l12", act_f16, bd, gd, bu, gu));
      stream.set_buffer(hyper_in, 0);
      stream.set_buffer(pending_branch ? *pending_branch : hyper_in, 1);
      stream.set_buffer(pending_inj ? *pending_inj : hyper_in, 2);
      stream.set_buffer(BufRef{hc.hc_norm_buf, hc.hc_norm_off, 0}, 3);
      stream.set_buffer(BufRef{dp0.w_buf, dp0.w_off, 0}, 4);
      stream.set_buffer(BufRef{dp0.s_buf, dp0.s_off, 0}, 5);
      stream.set_buffer(BufRef{dp0.b_buf, dp0.b_off, 0}, 6);
      stream.set_buffer(hyper_out, 7);
      stream.set_buffer(sc.hc_normed, 8);
      stream.set_buffer(sc.hc_parts, 9);
      stream.set_bytes(&fp, sizeof(fp), 10);
      stream.dispatch(MTLSizeMake(1, ny, 1), MTLSizeMake(256, 1, 1));
      stream.barrier();

      stream.set_pipeline(get_q4_hc_fused_pso("oxil_q4_hc_up_mix_l12", act_f16, bd, gd, bu, gu));
      stream.set_buffer(sc.hc_parts, 0);
      stream.set_buffer(BufRef{up0.w_buf, up0.w_off, 0}, 1);
      stream.set_buffer(BufRef{up0.s_buf, up0.s_off, 0}, 2);
      stream.set_buffer(BufRef{up0.b_buf, up0.b_off, 0}, 3);
      stream.set_buffer(sc.hc_normed, 4);
      stream.set_buffer(emit_updated ? hyper_out : hyper_in, 5);
      stream.set_buffer(inj_out, 6);
      stream.set_buffer(sc.mixed_in, 7);
      stream.set_buffer(sc.taps_out, 8);
      stream.set_bytes(&fp, sizeof(fp), 9);
      stream.dispatch(MTLSizeMake(1, H / 8u, 1), MTLSizeMake(64, 1, 1));
      stream.barrier();
      return;
    }

    // L = 3..32: inject_norm (+ norm_max on A7/8) -> Split-K=8 MMA down (0 prescan!) -> reduce_silu -> 2.3KB up_mix!
    // Apple9/10+ uses BM=16 (2-acc); Apple7/8 stays BM=8 (1-acc + tgp.x tiling) to avoid register spill!
    const bool bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
    const bool is_l16 = (L > 8u) && bf16_hw;
    const std::uint32_t hc_bm = is_l16 ? 16u : 8u;
    const std::uint32_t m_tiles = (L + hc_bm - 1u) / hc_bm;
    const std::uint32_t l_pad = m_tiles * hc_bm;
    const std::uint32_t emit_flags = (emit_updated ? 1u : 0u) | (bf16_hw ? 0u : 2u);
    Q4HcNormParams np{L, H, HC, hc.norm_groups, pending_branch ? 1u : 0u, emit_flags, eps, capture_slot};
    stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_inject_norm", act_f16));
    stream.set_buffer(hyper_in, 0); stream.set_buffer(pending_branch ? *pending_branch : hyper_in, 1);
    stream.set_buffer(pending_inj ? *pending_inj : hyper_in, 2);
    stream.set_buffer(BufRef{hc.hc_norm_buf, hc.hc_norm_off, 0}, 3);
    stream.set_buffer(hyper_out, 4); stream.set_buffer(sc.hc_normed, 5);
    stream.set_buffer(sc.oracle_ref, 6); stream.set_buffer(sc.x_unscale, 7);
    stream.set_bytes(&np, sizeof(np), 8);
    stream.dispatch(MTLSizeMake(1, L * HC, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();

    const std::uint32_t pr = hc.has_fused_inject ? 260u : 256u;
    stream.set_pipeline(get_q4_hc_fused_pso("oxil_q4_hc_down_splitk_mma", act_f16, bd, gd, bu, gu, is_l16));
    stream.set_buffer(sc.hc_normed, 0);
    stream.set_buffer(BufRef{dp0.w_buf, dp0.w_off, 0}, 1); stream.set_buffer(BufRef{dp0.s_buf, dp0.s_off, 0}, 2);
    stream.set_buffer(BufRef{dp0.b_buf, dp0.b_off, 0}, 3); stream.set_buffer(sc.hc_parts, 4);
    stream.set_buffer(sc.x_unscale, 5); stream.set_bytes(&fp, sizeof(fp), 6);
    stream.dispatch(MTLSizeMake(m_tiles, (pr + 31u) / 32u, 16), MTLSizeMake(128, 1, 1));
    stream.barrier();

    stream.set_pipeline(get_q4_hc_fused_pso("oxil_q4_hc_reduce_silu_mma", act_f16, bd, gd, bu, gu, false));
    stream.set_buffer(sc.hc_parts, 0); stream.set_buffer(sc.x_mma, 1);
    stream.set_buffer(sc.x_unscale, 2); stream.set_buffer(inj_out, 3); stream.set_bytes(&fp, sizeof(fp), 4);
    stream.dispatch(MTLSizeMake(1, l_pad, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();

    stream.set_pipeline(get_q4_hc_fused_pso("oxil_q4_hc_up_mix_mma", act_f16, bd, gd, bu, gu, is_l16));
    stream.set_buffer(sc.x_mma, 0); stream.set_buffer(sc.x_unscale, 1);
    stream.set_buffer(BufRef{up0.w_buf, up0.w_off, 0}, 2); stream.set_buffer(BufRef{up0.s_buf, up0.s_off, 0}, 3);
    stream.set_buffer(BufRef{up0.b_buf, up0.b_off, 0}, 4); stream.set_buffer(sc.hc_normed, 5);
    stream.set_buffer(emit_updated ? hyper_out : hyper_in, 6); stream.set_buffer(sc.mixed_in, 7);
    stream.set_buffer(sc.taps_out, 8); stream.set_bytes(&fp, sizeof(fp), 9);
    stream.dispatch(MTLSizeMake(m_tiles, H / 16u, 1), MTLSizeMake(64, 1, 1));
    stream.barrier();
    return;
  }

  Q4HcNormParams np{
      L, H, HC, hc.norm_groups, pending_branch ? 1u : 0u, emit_updated ? 1u : 0u, eps, capture_slot};
  stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_inject_norm", act_f16));
  stream.set_buffer(hyper_in, 0);
  stream.set_buffer(pending_branch ? *pending_branch : hyper_in, 1);
  stream.set_buffer(pending_inj ? *pending_inj : hyper_in, 2);
  stream.set_buffer(BufRef{hc.hc_norm_buf, hc.hc_norm_off, 0}, 3);
  stream.set_buffer(hyper_out, 4);
  stream.set_buffer(sc.hc_normed, 5);
  stream.set_buffer(sc.oracle_ref, 6);
  stream.set_buffer(sc.x_unscale, 7);
  stream.set_bytes(&np, sizeof(np), 8);
  stream.dispatch(MTLSizeMake(1, L * HC, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();

  encode_q4_linear_parts(stream, arena, hc.down_proj, sc.hc_normed, sc.hc_raw_down, L, sc, act_f16, act_f16);
  stream.barrier();

  Q4HcDownParams dp{L, hc.hc_lowrank, HC, hc.has_fused_inject ? 1u : 0u};
  const std::uint32_t stride = hc.hc_lowrank + (hc.has_fused_inject ? HC : 0u);
  stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_down_silu_inject", act_f16));
  stream.set_buffer(sc.hc_raw_down, 0);
  stream.set_buffer(sc.hc_mix, 1);
  stream.set_buffer(inj_out, 2);
  stream.set_bytes(&dp, sizeof(dp), 3);
  stream.dispatch(MTLSizeMake((stride + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();

  encode_q4_linear(stream, arena, hc.up_proj, sc.hc_mix, sc.hc_up, L, sc, act_f16, act_f16);
  stream.barrier();

  Q4HcMixParams mp{L, H, HC, tap_slot, total_taps, tap_mode, 0u, 0u};
  stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_mix_streams", act_f16));
  stream.set_buffer(sc.hc_up, 0);
  stream.set_buffer(sc.hc_normed, 1);
  stream.set_buffer(emit_updated ? hyper_out : hyper_in, 2);
  stream.set_buffer(sc.mixed_in, 3);
  stream.set_buffer(sc.taps_out, 4);
  stream.set_bytes(&mp, sizeof(mp), 5);
  stream.dispatch(MTLSizeMake((H + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
}

void encode_q4_ple_block(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4LayerCacheDesc& lc,
    const Qwen4ScratchRefs& sc,
    BufRef& cur_hyper,
    BufRef& alt_hyper,
    bool& has_pending,
    const Qwen4TreeMeta& tree,
    std::uint64_t ple_emb_buf,
    std::uint64_t ple_emb_off,
    bool ple_emb_is_f16,
    std::uint32_t capture_slot,
    bool in_place_commit) {
  const std::uint32_t L = tree.L;
  const std::uint32_t H = plan.hidden_size;
  const std::uint32_t HC = plan.hc_count;
  const bool f16 = plan.act_is_f16;
  if (has_pending) {
    Q4HcNormParams ip{L, H, HC, 1u, 1u, 1u, plan.rms_norm_eps, capture_slot};
    stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_inject_only", f16));
    stream.set_buffer(cur_hyper, 0);
    stream.set_buffer(sc.mlp_out, 1);
    stream.set_buffer(sc.inj_b, 2);
    stream.set_buffer(alt_hyper, 3);
    stream.set_buffer(sc.oracle_ref, 4);
    stream.set_bytes(&ip, sizeof(ip), 5);
    stream.dispatch(MTLSizeMake((HC * H + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
    std::swap(cur_hyper, alt_hyper);
    has_pending = false;
  }
  encode_q4_linear_parts(
      stream, arena, ly.ple.kv_proj, BufRef{ple_emb_buf, ple_emb_off, 0}, sc.ple_kv,
      L, sc, ple_emb_is_f16, f16);
  stream.barrier();
  Q4PleParams pp{
      L, H, HC, ly.ple.state_len, ly.ple.kernel_size, ly.ple.dilation,
      plan.rms_norm_eps, 1.0f / std::sqrt(static_cast<float>(H)),
      ly.ple.norm_key_groups, ly.ple.norm_query_groups, ly.ple.norm_conv_groups, 0u,
      {tree.parent_packed[0], tree.parent_packed[1], tree.parent_packed[2], tree.parent_packed[3]},
      {tree.depth_packed[0], tree.depth_packed[1], tree.depth_packed[2], tree.depth_packed[3]}};
  stream.set_pipeline(get_q4_hc_pso("oxil_q4_ple_gate_norm", f16));
  stream.set_buffer(sc.ple_kv, 0);
  stream.set_buffer(cur_hyper, 1);
  stream.set_buffer(BufRef{ly.ple.norm_key_buf, ly.ple.norm_key_off, 0}, 2);
  stream.set_buffer(BufRef{ly.ple.norm_query_buf, ly.ple.norm_query_off, 0}, 3);
  stream.set_buffer(BufRef{ly.ple.norm_conv_buf, ly.ple.norm_conv_off, 0}, 4);
  stream.set_buffer(sc.ple_gated, 5);
  stream.set_buffer(sc.ple_normed, 6);
  stream.set_bytes(&pp, sizeof(pp), 7);
  stream.dispatch(MTLSizeMake(1, L * HC, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();

  const BufRef ple_st{lc.ple_conv_buf, lc.ple_conv_off, 0};
  stream.set_pipeline(get_q4_hc_pso("oxil_q4_ple_conv_add", f16));
  stream.set_buffer(ple_st, 0);
  stream.set_buffer(sc.ple_normed, 1);
  stream.set_buffer(sc.ple_gated, 2);
  stream.set_buffer(BufRef{ly.ple.conv1d_w_buf, ly.ple.conv1d_w_off, 0}, 3);
  stream.set_buffer(cur_hyper, 4);
  stream.set_buffer(alt_hyper, 5);
  stream.set_bytes(&pp, sizeof(pp), 6);
  stream.dispatch(MTLSizeMake((HC * H + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
  std::swap(cur_hyper, alt_hyper);

  if (in_place_commit) {
    Q4PleCommitParams pcp{
        HC * H, ly.ple.state_len, L, 0u,
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}};
    stream.set_pipeline(get_q4_hc_pso("oxil_q4_ple_commit_state", f16));
    stream.set_buffer(ple_st, 0);
    stream.set_buffer(sc.ple_normed, 1);
    stream.set_bytes(&pcp, sizeof(pcp), 2);
    stream.dispatch(MTLSizeMake((HC * H + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
  }
}

void encode_q4_moe_block(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L) {
  const auto& m = ly.moe;
  if (m.rt_gate_up.kind == 2u || m.rt_down.kind == 2u) {
    encode_q4_fitq_moe_block(stream, arena, plan, ly, sc, L);
    return;
  }
  const std::uint32_t H = plan.hidden_size;
  const bool f16 = plan.act_is_f16;
  const bool bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
  const bool r_non_fitq = (m.router.kind <= 1u);
  const bool sg_non_fitq = m.has_packed_sg || (m.sh_gate.kind <= 1u);
  const std::uint32_t r_flags = (f16 ? 5u : 0u) | (m.router.is_f16 ? 2u : 0u);
  const std::uint32_t sg_flags = (f16 ? 5u : 0u) | (m.sh_gate.is_f16 ? 2u : 0u);
  const bool r_need_pre = r_non_fitq && qgemm_needs_prescale(
      stream.using_metal4(), L, m.router.out_features, m.router.in_features,
      m.router.bits, m.router.group_size, 0u, r_flags, m.router.w_off);
  const bool sg_need_pre = !m.has_packed_sg && sg_non_fitq && qgemm_needs_prescale(
      stream.using_metal4(), L, m.sh_gate.out_features, m.sh_gate.in_features,
      m.sh_gate.bits, m.sh_gate.group_size, 0u, sg_flags, m.sh_gate.w_off);
  const std::uint32_t sh_ni = m.sh_gate_up.out_features / 2u;
  const bool separate_shared =
      (m.rt_gate_up.kind != 1u || m.rt_down.kind != 1u) ||
      (m.sh_gate_up.kind != 1u || m.sh_down.kind != 1u) ||
      (m.sh_gate_up.bits == 0u || m.sh_down.bits == 0u) ||
      (sh_ni != m.intermediate_size);
  const bool overlap_sep_sh = separate_shared && m.sh_gate_up.kind <= 1u && m.sh_down.kind <= 1u;
  const std::uint32_t sh_gu_flags = (f16 ? 5u : 0u) | (m.sh_gate_up.is_f16 ? 2u : 0u);
  const std::uint32_t sh_dn_flags = (f16 ? 5u : 0u) | (m.sh_down.is_f16 ? 2u : 0u);
  const bool sh_gu_need_pre = overlap_sep_sh && qgemm_needs_prescale(
      stream.using_metal4(), L, m.sh_gate_up.out_features, m.sh_gate_up.in_features,
      m.sh_gate_up.bits, m.sh_gate_up.group_size, 0u, sh_gu_flags, m.sh_gate_up.w_off);
  const bool sh_dn_need_pre = overlap_sep_sh && (qgemm_needs_prescale(
      stream.using_metal4(), L, m.sh_down.out_features, m.sh_down.in_features,
      m.sh_down.bits, m.sh_down.group_size, 0u, sh_dn_flags, m.sh_down.w_off) ||
      (m.sh_down.bits > 0u && qgemm_wants_a9_table16(L) &&
       qgemm_a9_reg_eligible(L, m.sh_down.in_features, m.sh_down.bits, m.sh_down.group_size, m.sh_down.w_off)));
  const bool gu_need_pre = (L >= 3u) && !bf16_hw;
  const bool prescale_moe = gu_need_pre || r_need_pre || sg_need_pre || sh_gu_need_pre;
  const auto lin_wants_t16 = [&](const DFlashLinearDesc& lin) noexcept {
    return lin.kind == 1u && lin.bits > 0u &&
        qgemm_a9_reg_eligible(L, lin.in_features, lin.bits, lin.group_size, lin.w_off);
  };
  const bool t16_moe = !prescale_moe && qgemm_wants_a9_table16(L) && (H % 64u) == 0u &&
      ((r_non_fitq && lin_wants_t16(m.router)) ||
       (!m.has_packed_sg && sg_non_fitq && lin_wants_t16(m.sh_gate)) ||
       (overlap_sep_sh && lin_wants_t16(m.sh_gate_up)));
  if (prescale_moe) {
    encode_prescale_x(stream, sc.mixed_in, sc.x_mma, sc.x_unscale, L, H, f16);
    stream.barrier();
  } else if (t16_moe) {
    encode_table16_x(stream, sc.mixed_in, sc.x_mma, sc.x_unscale, L, H, f16);
    stream.barrier();
  }
  const bool reuse_moe_x = prescale_moe || t16_moe;
  const auto nax_bits_ok = [](std::uint32_t b) noexcept {
    return b == 0u || b == 2u || b == 3u || b == 4u || b == 5u || b == 6u || b == 8u;
  };
  const bool use_chained_nax = stream.using_metal4() && oxil_nax_reg_available() &&
      !separate_shared && L >= 3u && L <= 32u && H <= 4096u && m.num_experts <= 256u &&
      (H % 64u) == 0u && (m.intermediate_size % 64u) == 0u &&
      nax_bits_ok(m.rt_gate_up.bits) && nax_bits_ok(m.sh_gate_up.bits) &&
      nax_bits_ok(m.rt_down.bits) && nax_bits_ok(m.sh_down.bits);
  const bool split_packed_sg = !use_chained_nax && m.has_packed_sg && r_non_fitq && L >= 3u
      && (m.num_experts == 256u) && (m.router.out_features == 257u)
      && ((m.router.bits == 0u) || (m.router.group_size > 0u && (H % m.router.group_size) == 0u));
  if (split_packed_sg) {
    DFlashLinearDesc router_only = m.router;
    router_only.out_features = m.num_experts;
    encode_q4_linear(stream, arena, router_only, sc.mixed_in, sc.moe_rlogits, L, sc, f16, f16, reuse_moe_x);
  } else {
    encode_q4_linear(stream, arena, m.router, sc.mixed_in, sc.moe_rlogits, L, sc, f16, f16, reuse_moe_x && r_non_fitq);
  }
  if (!m.has_packed_sg) {
    if (!r_non_fitq) stream.barrier();
    encode_q4_linear(stream, arena, m.sh_gate, sc.mixed_in, sc.moe_sh_in, L, sc, f16, f16, reuse_moe_x && sg_non_fitq);
  }
  stream.barrier();

  const std::uint32_t br = m.rt_gate_up.bits, gr = m.rt_gate_up.group_size;
  const std::uint32_t bs = separate_shared ? 4u : m.sh_gate_up.bits;
  const std::uint32_t gs = separate_shared ? 64u : m.sh_gate_up.group_size;
  const std::uint32_t dbr = m.rt_down.bits, dgr = m.rt_down.group_size;
  const std::uint32_t dbs = separate_shared ? 4u : m.sh_down.bits;
  const std::uint32_t dgs = separate_shared ? 64u : m.sh_down.group_size;
  auto fast_bits = [](std::uint32_t b) noexcept {
    return b == 0u || b == 2u || b == 3u || b == 4u || b == 6u || b == 8u;
  };
  const std::uint32_t gu_q4 = (fast_bits(br) && fast_bits(bs) && (H & 255u) == 0u) ? 1u : 0u;
  const std::uint32_t dn_q4 = (fast_bits(dbr) && fast_bits(dbs) && (m.intermediate_size & 511u) == 0u) ? 1u : 0u;
  const std::uint32_t packed_sg_mode = split_packed_sg ? 2u : (m.has_packed_sg ? 1u : 0u);
  Q4MoeParams mp{
      L, H, m.intermediate_size, m.num_experts, m.top_k, packed_sg_mode,
      m.rt_gate_up.is_f16 ? 1u : 0u, m.sh_gate_up.is_f16 ? 1u : 0u,
      m.norm_topk_prob ? 1u : 0u, gu_q4, dn_q4, separate_shared ? 1u : 0u};
  const BufRef rt_gu_w{m.rt_gate_up.w_buf, m.rt_gate_up.w_off, 0};
  const BufRef rt_gu_s = (br > 0u) ? BufRef{m.rt_gate_up.s_buf, m.rt_gate_up.s_off, 0} : rt_gu_w;
  const BufRef rt_gu_b = (br > 0u) ? BufRef{m.rt_gate_up.b_buf, m.rt_gate_up.b_off, 0} : rt_gu_w;
  const BufRef sh_gu_w = separate_shared ? rt_gu_w : BufRef{m.sh_gate_up.w_buf, m.sh_gate_up.w_off, 0};
  const BufRef sh_gu_s = separate_shared ? rt_gu_w : BufRef{m.sh_gate_up.s_buf, m.sh_gate_up.s_off, 0};
  const BufRef sh_gu_b = separate_shared ? rt_gu_w : BufRef{m.sh_gate_up.b_buf, m.sh_gate_up.b_off, 0};
  if (use_chained_nax) {
    const BufRef rt_dn_w{m.rt_down.w_buf, m.rt_down.w_off, 0};
    const BufRef rt_dn_s = (dbr > 0u) ? BufRef{m.rt_down.s_buf, m.rt_down.s_off, 0} : rt_dn_w;
    const BufRef rt_dn_b = (dbr > 0u) ? BufRef{m.rt_down.b_buf, m.rt_down.b_off, 0} : rt_dn_w;
    const BufRef sh_dn_w{m.sh_down.w_buf, m.sh_down.w_off, 0};
    const BufRef sh_dn_s{m.sh_down.s_buf, m.sh_down.s_off, 0}, sh_dn_b{m.sh_down.b_buf, m.sh_down.b_off, 0};
    Q4MoeChainedArgs ch{
        L, H, m.intermediate_size, m.num_experts, m.top_k, packed_sg_mode,
        br, gr, bs, gs, dbr, dgr, dbs, dgs, f16, m.rt_gate_up.is_f16, m.sh_gate_up.is_f16,
        m.rt_down.is_f16, m.sh_down.is_f16, m.norm_topk_prob, false,
        sc.mixed_in, sc.moe_rlogits, sc.moe_sh_in, rt_gu_w, rt_gu_s, rt_gu_b, sh_gu_w, sh_gu_s, sh_gu_b,
        rt_dn_w, rt_dn_s, rt_dn_b, sh_dn_w, sh_dn_s, sh_dn_b, sc.moe_slot_info, sc.moe_slot_w, sc.moe_sh_out,
        sc.moe_slots, sc.moe_meta_s, sc.moe_indirect, sc.moe_meta_b, sc.moe_act};
    encode_q4_moe_chained_nax(stream, &arena, ch);
    stream.barrier();
    mp.rt_f16 = m.rt_down.is_f16 ? 1u : 0u; mp.sh_f16 = m.sh_down.is_f16 ? 1u : 0u;
    stream.set_pipeline(get_q4_moe_pso("oxil_q4_moe_combine", f16, dbr, dgr, dbs, dgs));
    stream.set_buffer(sc.moe_slots, 0); stream.set_buffer(sc.moe_slot_info, 1); stream.set_buffer(sc.moe_slot_w, 2);
    stream.set_buffer(sc.moe_sh_out, 3); stream.set_buffer(sc.mlp_out, 4); stream.set_bytes(&mp, sizeof(mp), 5);
    stream.dispatch(MTLSizeMake((H + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
    oxil_stage_prof_mark(stream, kProfMoeComb);
    return;
  }
  const char* route_fn = (m.num_experts <= 256u) ? "oxil_q4_moe_route_pack_256" : "oxil_q4_moe_route_pack";
  stream.set_pipeline(get_q4_moe_pso(route_fn, f16, br, gr, bs, gs));
  stream.set_buffer(sc.moe_rlogits, 0); stream.set_buffer(sc.moe_sh_in, 1); stream.set_buffer(sc.moe_slot_info, 2);
  stream.set_buffer(sc.moe_slot_w, 3); stream.set_buffer(sc.moe_meta_s, 4); stream.set_buffer(sc.moe_meta_b, 5);
  stream.set_buffer(sc.moe_sh_out, 6); stream.set_buffer(sc.moe_indirect, 7); stream.set_bytes(&mp, sizeof(mp), 8);
  stream.set_buffer(sc.moe_meta_b16, 9);
  stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
  if (split_packed_sg) {
    // Run the 257th row (`shared_expert_gate`) in 1 TG CONCURRENTLY with `route_pack_256` (1 TG):
    // cuts `m.router` from 33 TGs (2 waves on 32-core Max) to 32 TGs exact (1 wave) across all 40 layers!
    DFlashLinearDesc sh_row = m.router;
    sh_row.out_features = 1u;
    const std::uint64_t w_row_b = (m.router.bits == 0u)
        ? (static_cast<std::uint64_t>(H) * 2ULL)
        : (static_cast<std::uint64_t>(H) * static_cast<std::uint64_t>(m.router.bits) / 8ULL);
    sh_row.w_off += static_cast<std::uint64_t>(m.num_experts) * w_row_b;
    if (m.router.bits > 0u) {
      const std::uint64_t sb_row_b = static_cast<std::uint64_t>(H / m.router.group_size) * 2ULL;
      sh_row.s_off += static_cast<std::uint64_t>(m.num_experts) * sb_row_b;
      sh_row.b_off += static_cast<std::uint64_t>(m.num_experts) * sb_row_b;
    }
    encode_q4_linear(stream, arena, sh_row, sc.mixed_in, sc.moe_sh_out, L, sc, f16, f16, reuse_moe_x);
  }
  if (overlap_sep_sh) {
    encode_q4_linear(stream, arena, m.sh_gate_up, sc.mixed_in, sc.fitq_moe_sh_gu, L, sc, f16, f16, reuse_moe_x);
  }
  stream.barrier();
  oxil_stage_prof_mark(stream, kProfMoeRoute);

  stream.set_pipeline(get_q4_moe_pso("oxil_q4_moe_gu_small", f16, br, gr, bs, gs));
  stream.set_buffer(sc.mixed_in, 0); stream.set_buffer(rt_gu_w, 1); stream.set_buffer(rt_gu_s, 2); stream.set_buffer(rt_gu_b, 3);
  stream.set_buffer(sh_gu_w, 4); stream.set_buffer(sh_gu_s, 5); stream.set_buffer(sh_gu_b, 6);
  stream.set_buffer(sc.moe_slot_info, 7); stream.set_buffer(sc.moe_meta_s, 8); stream.set_buffer(sc.moe_act, 9);
  stream.set_bytes(&mp, sizeof(mp), 10);
  if (L == 1u) {
    const std::uint32_t gu_ny = (gu_q4 != 0u) ? ((m.intermediate_size + 7u) / 8u) : ((m.intermediate_size + 3u) / 4u);
    stream.dispatch(MTLSizeMake(1, gu_ny, m.top_k + (separate_shared ? 0u : 1u)), MTLSizeMake(64, 1, 1));
  } else {
    stream.dispatch_indirect(BufRef{sc.moe_indirect.mtl_buf, sc.moe_indirect.offset + 0ULL, 12}, MTLSizeMake(64, 1, 1));
  }
  oxil_stage_prof_mark(stream, kProfMoeGuS, 2);

  const bool nax_hw = stream.using_metal4() && OxilContext::instance().caps().has_metal4_nax;
  const auto nax_bits = [](std::uint32_t b) noexcept {
    return b == 0u || b == 2u || b == 3u || b == 4u || b == 5u || b == 6u || b == 8u;
  };
  const bool gu_nax = nax_hw && ((H % 64u) == 0u) && nax_bits(br) && nax_bits(bs) &&
      (rt_gu_w.offset % 16u) == 0u && (sh_gu_w.offset % 16u) == 0u;
  if (L >= 3u) {
    stream.set_pipeline(gu_nax
        ? get_q4_moe_nax_pso("oxil_q4_moe_gu_big_nax", f16, br, gr, bs, gs)
        : get_q4_moe_pso("oxil_q4_moe_gu_big", f16, br, gr, bs, gs));
    stream.set_buffer(bf16_hw ? sc.mixed_in : sc.x_mma, 0);
    stream.set_buffer(bf16_hw ? sc.mixed_in : sc.x_unscale, 1);
    stream.set_buffer(rt_gu_w, 2);
    stream.set_buffer(rt_gu_s, 3);
    stream.set_buffer(rt_gu_b, 4);
    stream.set_buffer(sh_gu_w, 5);
    stream.set_buffer(sh_gu_s, 6);
    stream.set_buffer(sh_gu_b, 7);
    stream.set_buffer(sc.moe_slot_info, 8);
    stream.set_buffer(sc.moe_meta_b, 9);
    stream.set_buffer(sc.moe_act, 10);
    stream.set_bytes(&mp, sizeof(mp), 11);
    stream.dispatch_indirect(BufRef{sc.moe_indirect.mtl_buf, sc.moe_indirect.offset + 12ULL, 12}, MTLSizeMake(128, 1, 1));
  }
  if (L > 8u && bf16_hw) {
    stream.set_pipeline(gu_nax
        ? get_q4_moe_nax_pso("oxil_q4_moe_gu_big16_nax", f16, br, gr, bs, gs)
        : get_q4_moe_pso("oxil_q4_moe_gu_big16", f16, br, gr, bs, gs));
    stream.set_buffer(bf16_hw ? sc.mixed_in : sc.x_mma, 0);
    stream.set_buffer(bf16_hw ? sc.mixed_in : sc.x_unscale, 1);
    stream.set_buffer(rt_gu_w, 2);
    stream.set_buffer(rt_gu_s, 3);
    stream.set_buffer(rt_gu_b, 4);
    stream.set_buffer(sh_gu_w, 5);
    stream.set_buffer(sh_gu_s, 6);
    stream.set_buffer(sh_gu_b, 7);
    stream.set_buffer(sc.moe_slot_info, 8);
    stream.set_buffer(sc.moe_meta_b16, 9);
    stream.set_buffer(sc.moe_act, 10);
    stream.set_bytes(&mp, sizeof(mp), 11);
    stream.dispatch_indirect(BufRef{sc.moe_indirect.mtl_buf, sc.moe_indirect.offset + 48ULL, 12}, MTLSizeMake(128, 1, 1));
  }
  if (overlap_sep_sh) {
    stream.set_pipeline(get_fitq_aux_pso("oxil_q4_fitq_swiglu_split", f16));
    stream.set_buffer(sc.fitq_moe_sh_gu, 0);
    stream.set_buffer(sc.fitq_moe_sh_act, 1);
    stream.set_bytes(&sh_ni, sizeof(sh_ni), 2);
    stream.dispatch(MTLSizeMake((sh_ni + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
  }
  stream.barrier();
  oxil_stage_prof_mark(stream, kProfMoeGuB);

  mp.rt_f16 = m.rt_down.is_f16 ? 1u : 0u;
  mp.sh_f16 = m.sh_down.is_f16 ? 1u : 0u;
  const BufRef rt_dn_w{m.rt_down.w_buf, m.rt_down.w_off, 0};
  const BufRef rt_dn_s = (dbr > 0u) ? BufRef{m.rt_down.s_buf, m.rt_down.s_off, 0} : rt_dn_w;
  const BufRef rt_dn_b = (dbr > 0u) ? BufRef{m.rt_down.b_buf, m.rt_down.b_off, 0} : rt_dn_w;
  const BufRef sh_dn_w = separate_shared ? rt_dn_w : BufRef{m.sh_down.w_buf, m.sh_down.w_off, 0};
  const BufRef sh_dn_s = separate_shared ? rt_dn_w : BufRef{m.sh_down.s_buf, m.sh_down.s_off, 0};
  const BufRef sh_dn_b = separate_shared ? rt_dn_w : BufRef{m.sh_down.b_buf, m.sh_down.b_off, 0};
  if (!separate_shared && L == 1u && m.top_k >= 1u && m.top_k <= 8u) {
    stream.set_pipeline(get_q4_moe_pso("oxil_q4_moe_down_combine_l1", f16, dbr, dgr, dbs, dgs));
    stream.set_buffer(sc.moe_act, 0);
    stream.set_buffer(rt_dn_w, 1);
    stream.set_buffer(rt_dn_s, 2);
    stream.set_buffer(rt_dn_b, 3);
    stream.set_buffer(sh_dn_w, 4);
    stream.set_buffer(sh_dn_s, 5);
    stream.set_buffer(sh_dn_b, 6);
    stream.set_buffer(sc.moe_slot_info, 7);
    stream.set_buffer(sc.moe_slot_w, 8);
    stream.set_buffer(sc.moe_sh_out, 9);
    stream.set_buffer(sc.mlp_out, 10);
    stream.set_bytes(&mp, sizeof(mp), 11);
    const std::uint32_t rows_tg = (dn_q4 != 0u) ? 8u : 4u;
    stream.dispatch(MTLSizeMake(1, (H + rows_tg - 1u) / rows_tg, 1), MTLSizeMake(32u * (m.top_k + 1u), 1, 1));
    stream.barrier();
    oxil_stage_prof_mark(stream, kProfMoeDnS);
    return;
  }

  stream.set_pipeline(get_q4_moe_pso("oxil_q4_moe_down_small", f16, dbr, dgr, dbs, dgs));
  stream.set_buffer(sc.moe_act, 0); stream.set_buffer(rt_dn_w, 1); stream.set_buffer(rt_dn_s, 2); stream.set_buffer(rt_dn_b, 3);
  stream.set_buffer(sh_dn_w, 4); stream.set_buffer(sh_dn_s, 5); stream.set_buffer(sh_dn_b, 6);
  stream.set_buffer(sc.moe_meta_s, 7); stream.set_buffer(sc.moe_slots, 8); stream.set_bytes(&mp, sizeof(mp), 9);
  stream.dispatch_indirect(BufRef{sc.moe_indirect.mtl_buf, sc.moe_indirect.offset + 24ULL, 12}, MTLSizeMake(64, 1, 1));
  oxil_stage_prof_mark(stream, kProfMoeDnS, 2);

  const bool dn_nax = nax_hw && ((m.intermediate_size % 64u) == 0u) && nax_bits(dbr) && nax_bits(dbs) &&
      (rt_dn_w.offset % 16u) == 0u && (sh_dn_w.offset % 16u) == 0u;
  if (L >= 3u) {
    stream.set_pipeline(dn_nax
        ? get_q4_moe_nax_pso("oxil_q4_moe_down_big_nax", f16, dbr, dgr, dbs, dgs)
        : get_q4_moe_pso("oxil_q4_moe_down_big", f16, dbr, dgr, dbs, dgs));
    stream.set_buffer(sc.moe_act, 0);
    stream.set_buffer(rt_dn_w, 1);
    stream.set_buffer(rt_dn_s, 2);
    stream.set_buffer(rt_dn_b, 3);
    stream.set_buffer(sh_dn_w, 4);
    stream.set_buffer(sh_dn_s, 5);
    stream.set_buffer(sh_dn_b, 6);
    stream.set_buffer(sc.moe_meta_b, 7);
    stream.set_buffer(sc.moe_slots, 8);
    stream.set_bytes(&mp, sizeof(mp), 9);
    stream.dispatch_indirect(BufRef{sc.moe_indirect.mtl_buf, sc.moe_indirect.offset + 36ULL, 12}, MTLSizeMake(128, 1, 1));
  }
  if (L > 8u && bf16_hw) {
    stream.set_pipeline(dn_nax
        ? get_q4_moe_nax_pso("oxil_q4_moe_down_big16_nax", f16, dbr, dgr, dbs, dgs)
        : get_q4_moe_pso("oxil_q4_moe_down_big16", f16, dbr, dgr, dbs, dgs));
    stream.set_buffer(sc.moe_act, 0);
    stream.set_buffer(rt_dn_w, 1);
    stream.set_buffer(rt_dn_s, 2);
    stream.set_buffer(rt_dn_b, 3);
    stream.set_buffer(sh_dn_w, 4);
    stream.set_buffer(sh_dn_s, 5);
    stream.set_buffer(sh_dn_b, 6);
    stream.set_buffer(sc.moe_meta_b16, 7);
    stream.set_buffer(sc.moe_slots, 8);
    stream.set_bytes(&mp, sizeof(mp), 9);
    stream.dispatch_indirect(BufRef{sc.moe_indirect.mtl_buf, sc.moe_indirect.offset + 60ULL, 12}, MTLSizeMake(128, 1, 1));
  }
  const BufRef sh_slot_dst{
      sc.moe_slots.mtl_buf,
      sc.moe_slots.offset + 256ULL * static_cast<std::uint64_t>(H) * 2ULL,
      static_cast<std::uint64_t>(L) * static_cast<std::uint64_t>(H) * 2ULL};
  if (overlap_sep_sh && !sh_dn_need_pre) {
    encode_q4_linear(stream, arena, m.sh_down, sc.fitq_moe_sh_act, sh_slot_dst, L, sc, f16, f16, false);
  }
  stream.barrier();
  oxil_stage_prof_mark(stream, kProfMoeDnB);

  if (separate_shared && (!overlap_sep_sh || sh_dn_need_pre)) {
    if (!overlap_sep_sh) {
      encode_q4_linear(
          stream, arena, m.sh_gate_up, sc.mixed_in, sc.fitq_moe_sh_gu, L, sc,
          f16, f16, reuse_moe_x && (m.sh_gate_up.kind <= 1u));
      stream.barrier();
      stream.set_pipeline(get_fitq_aux_pso("oxil_q4_fitq_swiglu_split", f16));
      stream.set_buffer(sc.fitq_moe_sh_gu, 0);
      stream.set_buffer(sc.fitq_moe_sh_act, 1);
      stream.set_bytes(&sh_ni, sizeof(sh_ni), 2);
      stream.dispatch(MTLSizeMake((sh_ni + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
      stream.barrier();
    }
    encode_q4_linear(
        stream, arena, m.sh_down, sc.fitq_moe_sh_act, sh_slot_dst, L, sc, f16, f16, false);
    stream.barrier();
  }

  stream.set_pipeline(get_q4_moe_pso("oxil_q4_moe_combine", f16, dbr, dgr, dbs, dgs));
  stream.set_buffer(sc.moe_slots, 0);
  stream.set_buffer(sc.moe_slot_info, 1);
  stream.set_buffer(sc.moe_slot_w, 2);
  stream.set_buffer(sc.moe_sh_out, 3);
  stream.set_buffer(sc.mlp_out, 4);
  stream.set_bytes(&mp, sizeof(mp), 5);
  stream.dispatch(MTLSizeMake((H + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
  oxil_stage_prof_mark(stream, kProfMoeComb);
}

}  // namespace oxil::metal
