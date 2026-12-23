#import "oxil_qwen4.hpp"
#import "oxil_qwen4_batch_spec.hpp"
#import "oxil_gpu_sampling.hpp"
#import "oxil_qgemm.hpp"
#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_sampling.rs.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::metal {

namespace {

inline std::uint64_t align256(std::uint64_t n) noexcept {
  return (n + 255ULL) & ~255ULL;
}

inline bool same_mut_ref(std::uint64_t ba, std::uint64_t oa, std::uint64_t bb, std::uint64_t ob) noexcept {
  return ba != 0ULL && ba == bb && oa == ob;
}

id<MTLBuffer> g_q4_batch_pen_buf = nil;
id<MTLBuffer> g_q4_batch_mask_buf = nil;

BufRef upload_shared_u32(
    __strong id<MTLBuffer>& cache,
    rust::Slice<const std::uint32_t> data,
    std::vector<id<MTLBuffer>>& step_bufs) {
  if (data.empty()) return BufRef{};
  const std::size_t need = data.size() * sizeof(std::uint32_t);
  if (cache == nil || cache.length < need) {
    const std::size_t alloc_len = (need + 4095u) & ~std::size_t(4095u);
    cache = [OxilContext::instance().device()
        newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
    if (cache == nil) throw std::runtime_error("oxil-metal: failed to allocate qwen4 sample upload buffer");
  }
  std::memcpy(cache.contents, data.data(), need);
  step_bufs.push_back(cache);
  return OxilArena::wrap(cache, 0u, static_cast<std::uint64_t>(need));
}

struct Q4BatchSampleArgs {
  const GpuSampleRowDesc* rows = nullptr;
  rust::Slice<const std::uint32_t> penalty_words;
  std::uint32_t penalty_stride = 0u;
  rust::Slice<const std::uint32_t> constraint_mask;
  std::uint32_t mask_words_per_row = 0u;
  GpuSampleEvalOut* out = nullptr;
};

}  // namespace

void oxil_metal_qwen4_clear_batch_residency() {
  @autoreleasepool {
    auto& rt = qwen4_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.wait_commit();
    oxil_qwen4_batch_spec_invalidate();
    rt.batch_res.clear();
  }
  oxil_dflash_batch_clear_residency();
}

void oxil_metal_qwen4_clear_transient_residency() {
  @autoreleasepool {
    auto& rt = qwen4_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.wait_commit();
    rt.pinned_scratch_bufs[0] = 0ULL;
    rt.pinned_scratch_bufs[1] = 0ULL;
    rt.transient_res.clear();
  }
}

void oxil_metal_qwen4_clear_all_residency() {
  @autoreleasepool {
    auto& rt = qwen4_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.wait_commit();
    oxil_qwen4_batch_spec_invalidate();
    g_q4_batch_pen_buf = nil;
    g_q4_batch_mask_buf = nil;
    rt.pinned_scratch_bufs[0] = 0ULL;
    rt.pinned_scratch_bufs[1] = 0ULL;
    rt.transient_res.clear();
    rt.batch_res.clear();
    OxilContext::instance().clear_weight_residency();
  }
  oxil_dflash_batch_clear_residency();
}

namespace {

Qwen4StepOut run_qwen4_batch_impl(
    const Qwen4PlanDesc& plan,
    rust::Slice<const std::uint64_t> stream_ids,
    rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    rust::Slice<const std::uint32_t> tok_ids,
    std::uint64_t ple_emb_buf,
    std::uint64_t ple_emb_off,
    bool ple_emb_is_f16,
    rust::Slice<const std::uint16_t> ple_emb_inline,
    std::uint64_t logits_out_buf,
    std::uint64_t logits_out_off,
    bool compute_argmax,
    bool prefer_metal4,
    const Q4BatchSampleArgs* sample_args) {
  const bool want_sample = (sample_args != nullptr);
  const std::uint32_t n_layers = static_cast<std::uint32_t>(plan.layers.size());
  const std::uint32_t B = static_cast<std::uint32_t>(tok_ids.size());
  if (n_layers == 0u || B == 0u || B > kMaxBatchStreams ||
      stream_ids.size() != B ||
      caches_flat.size() != static_cast<std::size_t>(B) * n_layers ||
      (!want_sample && logits_out_buf == 0ULL && !compute_argmax) ||
      plan.hc_count == 0u || plan.hc_count > 8u ||
      plan.final_hc.hc_lowrank + plan.hc_count > 1024u) {
    throw std::invalid_argument("oxil_metal_qwen4_forward_batch_step invalid batch/plan dimensions");
  }
  for (std::uint32_t a = 0u; a < B; ++a) {
    for (std::uint32_t b = a + 1u; b < B; ++b) {
      if (stream_ids[a] == stream_ids[b]) {
        throw std::invalid_argument("oxil_metal_qwen4_forward_batch_step duplicate stream_id");
      }
    }
  }

  @autoreleasepool {
    @try {
    auto& rt = qwen4_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.wait_commit();
    rt.snap.gen = 0ULL;
    oxil_qwen4_batch_spec_invalidate();

    const std::uint32_t H = plan.hidden_size;
    const std::uint32_t HC = plan.hc_count;
    const std::uint32_t V = plan.vocab_size;
    const bool f16 = plan.act_is_f16;

    auto parts_out = [](const rust::Vec<DFlashLinearDesc>& ps) -> std::uint32_t {
      std::uint32_t s = 0u;
      for (const auto& p : ps) s += p.out_features;
      return s;
    };

    std::uint32_t max_gdn_hk = 16u, max_gdn_hv = 32u, max_gdn_fs = 12352u;
    std::uint32_t max_ni = 512u, max_sh_ni = 512u, max_topk = 8u;
    std::uint32_t max_nq = 16u, max_hd = 256u, max_k = HC * H;
    std::uint64_t max_qsa_scores_bytes = 4096ULL;
    bool has_fitq = false, has_fitq_moe = false, has_sep_shared = false;
    std::uint64_t max_fitq_partial = 0ULL;
    auto scan_lin = [&](const DFlashLinearDesc& l) {
      max_k = std::max(max_k, l.in_features);
      if (l.kind == 2u) {
        has_fitq = true;
        const std::uint32_t S = fitq_trellis_split_k(l.out_features, l.in_features);
        if (S > 1u || l.rot_out > 1u) {
          max_fitq_partial = std::max(max_fitq_partial, static_cast<std::uint64_t>(S) * l.out_features);
        }
      } else if (l.kind == 3u) {
        has_fitq = true;
        if (l.rot_out > 1u) {
          max_fitq_partial = std::max(max_fitq_partial, static_cast<std::uint64_t>(l.out_features));
        }
      }
    };
    auto scan_parts = [&](const rust::Vec<DFlashLinearDesc>& ps) {
      for (const auto& p : ps) scan_lin(p);
    };
    scan_lin(plan.lm_head);
    scan_parts(plan.final_hc.down_proj);
    scan_lin(plan.final_hc.up_proj);

    const bool has_ple_input = (ple_emb_buf != 0ULL) || !ple_emb_inline.empty();
    for (std::uint32_t li = 0u; li < n_layers; ++li) {
      const auto& ly = plan.layers[li];
      scan_parts(ly.attn_hc.down_proj); scan_lin(ly.attn_hc.up_proj);
      scan_parts(ly.mlp_hc.down_proj); scan_lin(ly.mlp_hc.up_proj);
      if (ly.moe.top_k == 0u || ly.moe.top_k > 8u || ly.moe.num_experts < ly.moe.top_k ||
          ly.moe.num_experts > 512u || ly.attn_hc.hc_lowrank + HC > 1024u ||
          ly.mlp_hc.hc_lowrank + HC > 1024u) {
        throw std::invalid_argument("oxil_metal_qwen4_forward_batch_step layer bounds exceeded");
      }
      if (ly.ple.present) {
        if (ly.ple.state_len > 16u ||
            (ly.ple.kernel_size > 0u &&
             static_cast<std::uint64_t>(ly.ple.kernel_size - 1u) * ly.ple.dilation != ly.ple.state_len)) {
          throw std::invalid_argument("oxil_metal_qwen4_forward_batch_step invalid PLE geometry");
        }
        scan_parts(ly.ple.kv_proj);
        if (!ly.ple.kv_proj.empty()) {
          max_k = std::max(max_k, ly.ple.kv_proj[0].in_features);
          max_k = std::max(max_k, parts_out(ly.ple.kv_proj));
        }
      }
      const std::uint32_t sh_ni = ly.moe.sh_gate_up.out_features / 2u;
      max_ni = std::max(max_ni, ly.moe.intermediate_size);
      max_sh_ni = std::max(max_sh_ni, sh_ni);
      max_topk = std::max(max_topk, ly.moe.top_k);
      scan_lin(ly.moe.router);
      if (!ly.moe.has_packed_sg) scan_lin(ly.moe.sh_gate);
      scan_lin(ly.moe.sh_gate_up);
      scan_lin(ly.moe.sh_down);
      if (ly.moe.rt_gate_up.kind == 2u || ly.moe.rt_down.kind == 2u) {
        has_fitq = true;
        has_fitq_moe = true;
      } else if (ly.moe.rt_gate_up.kind != 1u || ly.moe.rt_down.kind != 1u ||
                 ly.moe.sh_gate_up.kind != 1u || ly.moe.sh_down.kind != 1u ||
                 ly.moe.sh_gate_up.bits == 0u || ly.moe.sh_down.bits == 0u ||
                 sh_ni != ly.moe.intermediate_size) {
        has_sep_shared = true;
      }

      std::uint64_t layer_scores = 0ULL;
      for (std::uint32_t b = 0u; b < B; ++b) {
        const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
        if (ly.ple.present && has_ple_input && lc.ple_conv_buf == 0ULL) {
          throw std::invalid_argument("oxil_metal_qwen4_forward_batch_step missing PLE conv cache");
        }
        if (ly.is_full_attn) {
          if (ly.qsa.idx_heads > 8u || ly.qsa.idx_dim != 128u || ly.qsa.compress_ratio != 4u ||
              ly.qsa.head_dim == 0u || ly.qsa.head_dim > 256u || ly.qsa.block_topk == 0u ||
              ly.qsa.block_topk > 512u || lc.quest_page_topk > 1024u || lc.raw_tail_len >= 4u ||
              lc.kv_offset + 1u > lc.kv_cap ||
              lc.k_main_buf == 0ULL || lc.v_main_buf == 0ULL ||
              lc.raw_tail_buf == 0ULL || lc.pooled_buf == 0ULL ||
              (lc.kv_is_tq4 && (lc.k_sc_buf == 0ULL || lc.v_sc_buf == 0ULL ||
                                ly.qsa.head_dim != 256u || ly.qsa.num_heads != ly.qsa.num_kv_heads * 8u)) ||
              (lc.quest_page_topk > 0u && lc.quest_buf != 0ULL &&
               (lc.quest_page_blocks == 0u || lc.quest_page_blocks > 64u)) ||
              static_cast<std::uint64_t>(lc.pooled_blocks) * ly.qsa.compress_ratio + lc.raw_tail_len != lc.kv_offset) {
            throw std::invalid_argument("oxil_metal_qwen4_forward_batch_step QSA/Quest bounds exceeded");
          }
          layer_scores += qsa_stream_score_bytes(ly.qsa, lc);
        } else {
          if (ly.gdn.head_dim != 128u || lc.gdn_state_buf == 0ULL || lc.gdn_conv_buf == 0ULL) {
            throw std::invalid_argument("oxil_metal_qwen4_forward_batch_step invalid GDN cache");
          }
        }
        for (std::uint32_t a = 0u; a < b; ++a) {
          const auto& la = caches_flat[static_cast<std::size_t>(a) * n_layers + li];
          bool alias = (ly.ple.present && has_ple_input &&
                        same_mut_ref(la.ple_conv_buf, la.ple_conv_off, lc.ple_conv_buf, lc.ple_conv_off));
          if (!ly.is_full_attn) {
            alias = alias ||
                    same_mut_ref(la.gdn_state_buf, la.gdn_state_off, lc.gdn_state_buf, lc.gdn_state_off) ||
                    same_mut_ref(la.gdn_conv_buf, la.gdn_conv_off, lc.gdn_conv_buf, lc.gdn_conv_off);
          } else {
            alias = alias ||
                    same_mut_ref(la.k_main_buf, la.k_main_off, lc.k_main_buf, lc.k_main_off) ||
                    same_mut_ref(la.v_main_buf, la.v_main_off, lc.v_main_buf, lc.v_main_off) ||
                    same_mut_ref(la.raw_tail_buf, la.raw_tail_off, lc.raw_tail_buf, lc.raw_tail_off) ||
                    same_mut_ref(la.pooled_buf, la.pooled_off, lc.pooled_buf, lc.pooled_off) ||
                    (la.kv_is_tq4 && lc.kv_is_tq4 &&
                     (same_mut_ref(la.k_sc_buf, la.k_sc_off, lc.k_sc_buf, lc.k_sc_off) ||
                      same_mut_ref(la.v_sc_buf, la.v_sc_off, lc.v_sc_buf, lc.v_sc_off)));
          }
          if (alias) {
            throw std::invalid_argument("oxil_metal_qwen4_forward_batch_step mutable cache aliasing detected");
          }
        }
      }
      if (ly.is_full_attn) {
        scan_parts(ly.qsa.qkv_idx_proj);
        scan_lin(ly.qsa.o_proj);
        max_nq = std::max(max_nq, ly.qsa.num_heads);
        max_hd = std::max(max_hd, ly.qsa.head_dim);
        max_k = std::max(max_k, parts_out(ly.qsa.qkv_idx_proj));
        max_qsa_scores_bytes = std::max(max_qsa_scores_bytes, layer_scores);
      } else {
        scan_parts(ly.gdn.in_proj_all);
        scan_lin(ly.gdn.out_proj);
        max_gdn_hk = std::max(max_gdn_hk, ly.gdn.num_k_heads);
        max_gdn_hv = std::max(max_gdn_hv, ly.gdn.num_v_heads);
        max_gdn_fs = std::max(max_gdn_fs, parts_out(ly.gdn.in_proj_all));
        max_k = std::max(max_k, ly.gdn.out_proj.in_features);
      }
    }

    const std::uint64_t dense_lm_bytes =
        (want_sample || (logits_out_buf == 0ULL && !(plan.lm_head.kind == 1u && plan.lm_head.bits > 0u)))
            ? static_cast<std::uint64_t>(B) * V * 2ULL
            : 0ULL;
    const std::uint64_t sample_scratch_bytes =
        want_sample ? (gpu_sampling_scratch_bytes(B, V) + 4096ULL) : 0ULL;
    const std::uint64_t max_p = static_cast<std::uint64_t>(B) * max_topk;
    const std::uint64_t fitq_xrot_bytes = has_fitq
        ? std::max(static_cast<std::uint64_t>(B) * std::max<std::uint64_t>(max_k, HC * H),
                   max_p * H) * 2ULL
        : 0ULL;
    const std::uint64_t fitq_part_bytes = has_fitq
        ? std::max<std::uint64_t>(256ULL, static_cast<std::uint64_t>(B) * max_fitq_partial * 4ULL)
        : 0ULL;
    const std::uint64_t fitq_moe_bytes = has_fitq_moe
        ? (max_p * max_ni * 2ULL + max_p * H * 4ULL
           + static_cast<std::uint64_t>(B) * (3ULL * max_sh_ni + H) * 2ULL + 65536ULL)
        : (has_sep_shared
               ? (static_cast<std::uint64_t>(B) * 3ULL * max_sh_ni * 2ULL + 4096ULL)
               : 0ULL);
    const std::uint64_t lm_tile_bytes =
        static_cast<std::uint64_t>(B) * static_cast<std::uint64_t>((V + 15u) / 16u) * 8ULL;
    const std::uint64_t qsa_part_bytes =
        static_cast<std::uint64_t>(B) * max_nq * 8ULL * (static_cast<std::uint64_t>(max_hd) + 2ULL) * 4ULL;
    const std::uint64_t batch_act_bytes =
        static_cast<std::uint64_t>(B) *
            (8ULL * HC * H + 4ULL * max_k + 4ULL * max_nq * max_hd +
             2ULL * max_gdn_fs + (2ULL * max_gdn_hk + 3ULL * max_gdn_hv) * 128ULL) * 2ULL +
        288ULL * (static_cast<std::uint64_t>(max_ni) + H) * 2ULL +
        32ULL * std::max<std::uint64_t>(max_k, HC * H) * 2ULL;
    const std::uint64_t priv_need =
        max_qsa_scores_bytes + dense_lm_bytes + sample_scratch_bytes + lm_tile_bytes +
        fitq_xrot_bytes + fitq_part_bytes + fitq_moe_bytes +
        qsa_part_bytes + batch_act_bytes + 16ULL * 1024ULL * 1024ULL;
    const std::uint64_t inline_ple_bytes = static_cast<std::uint64_t>(ple_emb_inline.size()) * 2ULL;
    const std::uint64_t sample_upload_off = align256(256ULL + inline_ple_bytes);
    const std::uint64_t sample_shared_tail = want_sample
        ? (align256(static_cast<std::uint64_t>(B) * sizeof(GpuSampleRowDesc)) +
           align256(static_cast<std::uint64_t>(B) * 4ULL) + 1024ULL)
        : 0ULL;
    const std::uint64_t shared_need =
        std::max<std::uint64_t>(64ULL * 1024ULL, sample_upload_off + sample_shared_tail);
    OxilArena& arena = rt.ensure_arena(priv_need, shared_need);
    rt.ensure_plan_pinned(plan);

    const BufRef argmax_shared = arena.shared_ref(0ULL, 256ULL);
    std::uint64_t eff_ple_buf = ple_emb_buf;
    std::uint64_t eff_ple_off = ple_emb_off;
    std::uint64_t step_ple_buf = ple_emb_buf;
    if (eff_ple_buf == 0ULL && inline_ple_bytes > 0ULL) {
      std::memcpy(arena.shared_ptr(256ULL), ple_emb_inline.data(), static_cast<std::size_t>(inline_ple_bytes));
      const BufRef ple_sh = arena.shared_ref(256ULL, inline_ple_bytes);
      eff_ple_buf = ple_sh.mtl_buf;
      eff_ple_off = ple_sh.offset;
      step_ple_buf = 0ULL;
    }
    const BufRef hyper_a = arena.alloc_scratch(static_cast<std::uint64_t>(B) * HC * H * 2ULL);
    const BufRef hyper_b = arena.alloc_scratch(static_cast<std::uint64_t>(B) * HC * H * 2ULL);

    Qwen4ScratchRefs sc{};
    sc.hc_normed = arena.alloc_scratch(static_cast<std::uint64_t>(B) * HC * H * 2ULL);
    sc.hc_raw_down = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 1024ULL * 2ULL);
    sc.hc_mix = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 1024ULL * 2ULL);
    sc.hc_up = arena.alloc_scratch(static_cast<std::uint64_t>(B) * HC * H * 2ULL);
    sc.hc_parts = arena.alloc_scratch(16ULL * 32ULL * 260ULL * 4ULL);
    sc.inj_a = arena.alloc_scratch(static_cast<std::uint64_t>(B) * HC * 2ULL);
    sc.inj_b = arena.alloc_scratch(static_cast<std::uint64_t>(B) * HC * 2ULL);
    sc.mixed_in = arena.alloc_scratch(static_cast<std::uint64_t>(B) * H * 2ULL);
    sc.branch_out = arena.alloc_scratch(static_cast<std::uint64_t>(B) * H * 2ULL);
    sc.mlp_out = arena.alloc_scratch(static_cast<std::uint64_t>(B) * H * 2ULL);
    sc.ple_kv = arena.alloc_scratch(static_cast<std::uint64_t>(B) * (HC + 1u) * H * 2ULL);
    sc.ple_gated = arena.alloc_scratch(static_cast<std::uint64_t>(B) * HC * H * 2ULL);
    sc.ple_normed = arena.alloc_scratch(static_cast<std::uint64_t>(B) * HC * H * 2ULL);
    sc.gdn_q = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_gdn_hk * 128ULL * 2ULL);
    sc.gdn_out = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_gdn_hv * 128ULL * 2ULL);
    sc.gdn_gated = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_gdn_hv * 128ULL * 2ULL);
    sc.qsa_fused = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_k * 2ULL);
    sc.qsa_q = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_nq * max_hd * 2ULL);
    sc.qsa_q_idx = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 8ULL * 128ULL * 2ULL);
    sc.qsa_gated = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_nq * max_hd * 2ULL);
    sc.qsa_part_o = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_nq * 8ULL * max_hd * 4ULL);
    sc.qsa_part_m = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_nq * 8ULL * 4ULL);
    sc.qsa_part_l = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_nq * 8ULL * 4ULL);
    sc.qsa_scores = arena.alloc_scratch(max_qsa_scores_bytes);
    sc.qsa_page_ids = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 1024ULL * 4ULL);
    sc.qsa_top_blks = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 512ULL * 4ULL);
    sc.moe_rlogits = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 520ULL * 2ULL);
    sc.moe_sh_in = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 16ULL * 2ULL);
    sc.moe_sh_out = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 16ULL * 2ULL);
    sc.moe_slot_info = arena.alloc_scratch(1024ULL * 4ULL);
    sc.moe_slot_w = arena.alloc_scratch(256ULL * 4ULL);
    sc.moe_meta_s = arena.alloc_scratch(292ULL * 3ULL * 4ULL);
    sc.moe_meta_b = arena.alloc_scratch(292ULL * 3ULL * 4ULL);
    sc.moe_meta_b16 = arena.alloc_scratch(36ULL * 3ULL * 4ULL);
    sc.moe_indirect = arena.alloc_scratch(18ULL * 4ULL);
    sc.moe_act = arena.alloc_scratch(288ULL * max_ni * 2ULL);
    sc.moe_slots = arena.alloc_scratch(288ULL * H * 2ULL);
    sc.x_mma = arena.alloc_scratch(32ULL * std::max<std::uint64_t>(max_k, HC * H) * 2ULL);
    sc.x_unscale = arena.alloc_scratch(4ULL * std::max<std::uint64_t>(max_k, HC * H));
    sc.concat_tmp = arena.alloc_scratch(static_cast<std::uint64_t>(B) * std::max<std::uint64_t>(max_gdn_fs, max_k) * 2ULL + 4096ULL);
    sc.taps_out = argmax_shared;
    sc.oracle_ref = argmax_shared;
    if (has_fitq) {
      sc.fitq_x_rot = arena.alloc_scratch(fitq_xrot_bytes);
      sc.fitq_partial = arena.alloc_scratch(fitq_part_bytes);
    }
    if (has_fitq_moe) {
      sc.fitq_moe_idx = arena.alloc_scratch(max_p * 4ULL);
      sc.fitq_moe_scores = arena.alloc_scratch(max_p * 4ULL);
      sc.fitq_moe_uexp = arena.alloc_scratch(max_p * 4ULL);
      sc.fitq_moe_ucnt = arena.alloc_scratch(max_p * 4ULL);
      sc.fitq_moe_upairs = arena.alloc_scratch(max_p * 16ULL * 4ULL);
      sc.fitq_moe_act_rot = arena.alloc_scratch(max_p * max_ni * 2ULL);
      sc.fitq_moe_down = arena.alloc_scratch(max_p * H * 4ULL);
      sc.fitq_moe_sh_gu = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 2ULL * max_sh_ni * 2ULL);
      sc.fitq_moe_sh_act = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_sh_ni * 2ULL);
      sc.fitq_moe_sh_out = arena.alloc_scratch(static_cast<std::uint64_t>(B) * H * 2ULL);
      sc.fitq_moe_sh_gate = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 4ULL);
    } else if (has_sep_shared) {
      sc.fitq_moe_sh_gu = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 2ULL * max_sh_ni * 2ULL);
      sc.fitq_moe_sh_act = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_sh_ni * 2ULL);
    }

    BatchSharedBufs sb{};
    sb.gdn_fused = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_gdn_fs * 2ULL);
    sb.gdn_k = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_gdn_hk * 128ULL * 2ULL);
    sb.gdn_v = arena.alloc_scratch(static_cast<std::uint64_t>(B) * max_gdn_hv * 128ULL * 2ULL);
    sb.gdn_g = arena.alloc_scratch(static_cast<std::uint64_t>(B) * align256(static_cast<std::uint64_t>(max_gdn_hv) * 4ULL));
    sb.gdn_beta = arena.alloc_scratch(static_cast<std::uint64_t>(B) * align256(static_cast<std::uint64_t>(max_gdn_hv) * 2ULL));
    sb.qsa_raw_k_idx = arena.alloc_scratch(static_cast<std::uint64_t>(B) * 128ULL * 2ULL);

    OxilCommandStream& kick_ref = rt.ensure_kick(prefer_metal4);
    OxilCommandStream& body_ref = rt.ensure_body(prefer_metal4);
    const bool both_m4 = kick_ref.using_metal4() && body_ref.using_metal4();
    const int prof_mode = oxil_stage_prof_mode();
    static std::uint64_t s_batch_prof_step = 0;
    const std::uint64_t prof_idx = (prof_mode > 0) ? (s_batch_prof_step++) : 0ULL;
    const bool prof_split = (prof_mode > 0 && !both_m4 && (prof_idx % 8ULL) == 7ULL);
    const std::uint32_t kick_end = (n_layers >= 8u && !prof_split) ? 4u : 0u;
    OxilCommandStream& kick_stream = both_m4 ? kick_ref : rt.ensure_kick(false);
    OxilCommandStream& body_stream = both_m4 ? body_ref : rt.ensure_body(false);
    OxilStageProf stage_prof{};
    stage_prof.mode = prof_split ? prof_mode : 0;
    struct ProfScope {
      explicit ProfScope(OxilStageProf* p) { oxil_stage_prof_set(p); }
      ~ProfScope() { oxil_stage_prof_set(nullptr); }
    } prof_scope(prof_split ? &stage_prof : nullptr);
    struct DualStreamGuard {
      OxilCommandStream* k;
      OxilCommandStream* b;
      bool armed = true;
      ~DualStreamGuard() {
        if (!armed) return;
        if (b) b->abort();
        if (k) k->abort();
      }
    } stream_guard{(kick_end > 0u) ? &kick_stream : nullptr, &body_stream};

    if (kick_end > 0u) {
      kick_stream.begin();
      body_stream.begin();
      if (both_m4) body_stream.barrier_queue_dispatch();
    } else {
      body_stream.begin();
    }
    BufRef pen_ref{}, mask_ref{};
    std::vector<id<MTLBuffer>> sample_step_bufs;
    if (want_sample) {
      sample_step_bufs.reserve(2u);
      pen_ref = upload_shared_u32(g_q4_batch_pen_buf, sample_args->penalty_words, sample_step_bufs);
      mask_ref = upload_shared_u32(g_q4_batch_mask_buf, sample_args->constraint_mask, sample_step_bufs);
    }
    if (both_m4) {
      std::vector<id<MTLBuffer>> engine_bufs;
      engine_bufs.reserve(10u);
      if (arena.private_buf()) engine_bufs.push_back(arena.private_buf());
      if (arena.shared_buf()) engine_bufs.push_back(arena.shared_buf());
      if (rt.kick_m4) rt.kick_m4->collect_internal_buffers(engine_bufs);
      if (rt.body_m4) rt.body_m4->collect_internal_buffers(engine_bufs);
      if (rt.commit_m4) rt.commit_m4->collect_internal_buffers(engine_bufs);

      auto push_raw = [](std::vector<id<MTLBuffer>>& dst, std::uint64_t raw) {
        if (raw != 0ULL) dst.push_back((__bridge id<MTLBuffer>)reinterpret_cast<void*>(raw));
      };
      std::vector<std::vector<id<MTLBuffer>>> per_stream_bufs(B);
      for (std::uint32_t b = 0u; b < B; ++b) {
        auto& dst = per_stream_bufs[b];
        dst.reserve(static_cast<std::size_t>(n_layers) * 6u);
        for (std::uint32_t li = 0u; li < n_layers; ++li) {
          const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
          push_raw(dst, lc.gdn_state_buf);
          push_raw(dst, lc.gdn_conv_buf);
          push_raw(dst, lc.ple_conv_buf);
          push_raw(dst, lc.k_main_buf);
          push_raw(dst, lc.k_sc_buf);
          push_raw(dst, lc.v_main_buf);
          push_raw(dst, lc.v_sc_buf);
          push_raw(dst, lc.raw_tail_buf);
          push_raw(dst, lc.pooled_buf);
          push_raw(dst, lc.quest_buf);
        }
      }
      std::vector<id<MTLBuffer>> step_bufs;
      step_bufs.reserve(4u);
      push_raw(step_bufs, step_ple_buf);
      push_raw(step_bufs, logits_out_buf);
      for (id<MTLBuffer> sb_buf : sample_step_bufs) step_bufs.push_back(sb_buf);
      rt.batch_res.attach(
          (kick_end > 0u) ? kick_stream : body_stream,
          (kick_end > 0u) ? &body_stream : nullptr,
          engine_bufs, stream_ids.data(), per_stream_bufs, step_bufs, "oxil.metal.q4batch");
    }

    OxilCommandStream* cur_s = (kick_end > 0u) ? &kick_stream : &body_stream;
    encode_q4_embed_tokens(*cur_s, plan, tok_ids.data(), B, hyper_a);
    oxil_stage_prof_mark(*cur_s, kProfEmbed);

    BufRef cur_hyper = hyper_a;
    BufRef alt_hyper = hyper_b;
    bool has_pending = false;

    for (std::uint32_t li = 0u; li < n_layers; ++li) {
      if (kick_end > 0u && li == kick_end) {
        kick_stream.commit();
        cur_s = &body_stream;
      }
      const auto& ly = plan.layers[li];

      if (ly.ple.present && eff_ple_buf != 0ULL) {
        encode_q4_ple_block_batch(
            *cur_s, arena, plan, ly, caches_flat, B, n_layers, li, sc,
            cur_hyper, alt_hyper, has_pending, eff_ple_buf, eff_ple_off, ple_emb_is_f16);
      }

      encode_q4_hc_block(
          *cur_s, arena, ly.attn_hc, sc, cur_hyper,
          has_pending ? &sc.mlp_out : nullptr, has_pending ? &sc.inj_b : nullptr,
          alt_hyper, sc.inj_a, B, H, HC, plan.rms_norm_eps,
          f16, true, -1, 0u, 0u, 0xFFFFFFFFu);
      oxil_stage_prof_mark(*cur_s, kProfHcAttn);
      std::swap(cur_hyper, alt_hyper);

      if (!ly.is_full_attn) {
        encode_q4_gdn_branch_batch(*cur_s, arena, plan, ly, caches_flat, B, n_layers, li, sb, sc);
      } else {
        encode_q4_qsa_branch_batch(*cur_s, arena, plan, ly, caches_flat, B, n_layers, li, sb, sc);
      }

      encode_q4_hc_block(
          *cur_s, arena, ly.mlp_hc, sc, cur_hyper, &sc.branch_out, &sc.inj_a,
          alt_hyper, sc.inj_b, B, H, HC, plan.rms_norm_eps,
          f16, true, -1, 0u, 0u, 0xFFFFFFFFu);
      oxil_stage_prof_mark(*cur_s, kProfHcMlp);
      std::swap(cur_hyper, alt_hyper);

      encode_q4_moe_block(*cur_s, arena, plan, ly, sc, B);
      has_pending = true;
    }

    encode_q4_hc_block(
        *cur_s, arena, plan.final_hc, sc, cur_hyper,
        has_pending ? &sc.mlp_out : nullptr, has_pending ? &sc.inj_b : nullptr,
        alt_hyper, sc.inj_a, B, H, HC, plan.rms_norm_eps,
        f16, false, -1, 0u, 0u, 0xFFFFFFFFu);
    oxil_stage_prof_mark(*cur_s, kProfFinalHc);

    bool skipped_large = false;
    if (want_sample) {
      const BufRef lg_dst = arena.alloc_scratch(static_cast<std::uint64_t>(B) * V * 2ULL);
      encode_q4_lm_head_for_gpu_sample(*cur_s, arena, plan, sc, B, lg_dst);
      cur_s->barrier();
      GpuSampleInputs gs_in{
          lg_dst, B, V, V, f16 ? kGpuSampleDtypeF16 : kGpuSampleDtypeBf16,
          1.0f, 0.0f, sample_args->rows, pen_ref, sample_args->penalty_stride,
          tok_ids.data(), B, mask_ref, sample_args->mask_words_per_row};
      GpuSampleOutputs gs_out{
          arena.shared_ref(0ULL, static_cast<std::uint64_t>(B) * 4ULL),
          arena.shared_ref(128ULL, static_cast<std::uint64_t>(B) * 4ULL)};
      skipped_large = encode_gpu_sampling(*cur_s, arena, sample_upload_off, gs_in, gs_out);
    } else {
      encode_q4_lm_head_and_argmax(
          *cur_s, arena, plan, sc, B, logits_out_buf, logits_out_off, argmax_shared, compute_argmax);
    }

    if (kick_end > 0u && !both_m4) body_stream.wait_for(kick_stream);
    body_stream.commit_and_wait();
    if (kick_end > 0u) kick_stream.wait_and_check_committed();
    stream_guard.armed = false;
    rt.batch_res.clear_step();
    if (prof_split) {
      stage_prof.ms[kProfLmHead] += body_stream.last_gpu_ms();
      stage_prof.calls[kProfLmHead] += 1u;
      oxil_stage_prof_dump(stage_prof, B, prof_mode);
    }

    Qwen4StepOut out;
    if (want_sample) {
      const auto* ids_p = static_cast<const std::uint32_t*>(arena.shared_ptr(0ULL));
      const auto* acc_p = static_cast<const std::uint32_t*>(arena.shared_ptr(128ULL));
      sample_args->out->tokens.clear(); sample_args->out->accepted.clear();
      sample_args->out->tokens.reserve(B); sample_args->out->accepted.reserve(B);
      for (std::uint32_t b = 0u; b < B; ++b) {
        sample_args->out->tokens.push_back(ids_p[b]); sample_args->out->accepted.push_back(acc_p[b]);
      }
      sample_args->out->used_metal4 = both_m4; sample_args->out->skipped_large_passes = skipped_large;
    } else if (compute_argmax) {
      out.argmax_tokens.reserve(B);
      const auto* ids_p = static_cast<const std::uint32_t*>(arena.shared_ptr(0ULL));
      for (std::uint32_t b = 0u; b < B; ++b) out.argmax_tokens.push_back(ids_p[b]);
    }
    out.taps_mtl_buf = 0ULL; out.taps_offset = 0ULL; out.taps_is_f16 = f16; out.snap_gen = 0ULL;
    return out;
    } @catch (NSException* ex) {
      throw std::runtime_error(std::string("oxil_metal_qwen4_forward_batch_step NSException: ") +
          (ex.reason.UTF8String ? ex.reason.UTF8String : "unknown"));
    }
  }
}

}  // namespace

Qwen4StepOut oxil_metal_qwen4_forward_batch_step(
    const Qwen4PlanDesc& plan, rust::Slice<const std::uint64_t> stream_ids,
    rust::Slice<const Qwen4LayerCacheDesc> caches_flat, rust::Slice<const std::uint32_t> tok_ids,
    std::uint64_t ple_emb_buf, std::uint64_t ple_emb_off, bool ple_emb_is_f16,
    rust::Slice<const std::uint16_t> ple_emb_inline, std::uint64_t logits_out_buf,
    std::uint64_t logits_out_off, bool compute_argmax, bool prefer_metal4) {
  return run_qwen4_batch_impl(
      plan, stream_ids, caches_flat, tok_ids, ple_emb_buf, ple_emb_off, ple_emb_is_f16,
      ple_emb_inline, logits_out_buf, logits_out_off, compute_argmax, prefer_metal4, nullptr);
}

GpuSampleEvalOut oxil_metal_qwen4_forward_batch_sampled(
    const Qwen4PlanDesc& plan, rust::Slice<const std::uint64_t> stream_ids,
    rust::Slice<const Qwen4LayerCacheDesc> caches_flat, rust::Slice<const std::uint32_t> tok_ids,
    std::uint64_t ple_emb_buf, std::uint64_t ple_emb_off, bool ple_emb_is_f16,
    rust::Slice<const std::uint16_t> ple_emb_inline,
    rust::Slice<const GpuSampleRowDescFfi> sample_rows,
    rust::Slice<const std::uint32_t> penalty_words, std::uint32_t penalty_stride,
    rust::Slice<const std::uint32_t> constraint_mask, std::uint32_t mask_words_per_row,
    bool prefer_metal4) {
  if (sample_rows.size() != tok_ids.size()) {
    throw std::invalid_argument("oxil_metal_qwen4_forward_batch_sampled sample_rows.size() != tok_ids.size()");
  }
  std::vector<GpuSampleRowDesc> rows_host(sample_rows.size());
  for (std::size_t i = 0; i < sample_rows.size(); ++i) {
    const auto& s = sample_rows[i]; auto& d = rows_host[i];
    d.temperature = s.temperature; d.top_p = s.top_p; d.min_p = s.min_p; d.top_k = s.top_k;
    d.repetition_penalty = s.repetition_penalty; d.frequency_penalty = s.frequency_penalty;
    d.presence_penalty = s.presence_penalty; d.u_draw = s.u_draw; d.u_accept = s.u_accept;
    d.draft_child_id = s.draft_child_id; d.row_flags = s.row_flags; d.lane_id = s.lane_id;
    d.lane_row_first = s.lane_row_first; d.ancestors_mask = s.ancestors_mask; d.mask_row_idx = s.mask_row_idx;
    for (int e = 0; e < 4; ++e) d.exclude_eos[e] = s.exclude_eos[e];
  }
  GpuSampleEvalOut out{};
  Q4BatchSampleArgs args{rows_host.data(), penalty_words, penalty_stride, constraint_mask, mask_words_per_row, &out};
  (void)run_qwen4_batch_impl(
      plan, stream_ids, caches_flat, tok_ids, ple_emb_buf, ple_emb_off, ple_emb_is_f16,
      ple_emb_inline, 0ULL, 0ULL, false, prefer_metal4, &args);
  return out;
}

}  // namespace oxil::metal
