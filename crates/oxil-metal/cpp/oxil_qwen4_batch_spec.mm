#import "oxil_qwen4.hpp"
#import "oxil_qwen4_batch_spec.hpp"
#import "oxil_gpu_sampling.hpp"
#import "oxil_qgemm.hpp"
#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_sampling.rs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::metal {

namespace {

constexpr std::uint32_t kQ4MaxBatchSpecRows = 32u;

inline std::uint64_t align256(std::uint64_t n) noexcept { return (n + 255ULL) & ~255ULL; }
inline BufRef slice_ref(const BufRef& base, std::uint64_t byte_off, std::uint64_t byte_len = 0ULL) noexcept {
  return BufRef{base.mtl_buf, base.offset + byte_off, byte_len};
}
inline bool same_mut_ref(std::uint64_t ba, std::uint64_t oa, std::uint64_t bb, std::uint64_t ob) noexcept {
  return ba != 0ULL && ba == bb && oa == ob;
}

struct Q4PleCommitParams { std::uint32_t width, state_len, keep, pad; std::uint32_t commit_idx[16]; };
struct Q4GdnCommitParams { std::uint32_t HK, HV, D, keep, has_state, pad0, pad1, pad2; std::uint32_t commit_idx[16]; };
struct Q4QsaPoolParams {
  std::uint32_t tail_len, add_len, compress, prev_blocks;
  std::int32_t rope_blk_off;
  std::uint32_t commit_mode;
  float neg_log2_step, eps;
  std::uint32_t commit_idx[16];
};
struct Q4KvCompactParams { std::uint32_t NKV, D, kv_cap, past_len, keep, kv_is_tq4, pad0, pad1; std::uint32_t commit_idx[16]; };
struct Q4GatherTapsParams { std::uint32_t width, keep; std::uint32_t commit_idx[16]; };

const char* kQ4BatchGatherTapsSrc = R"(
#include <metal_stdlib>
using namespace metal;
struct Q4GatherTapsParams { uint width; uint keep; uint commit_idx[16]; };
kernel void oxil_q4_gather_taps(
    const device ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]],
    constant Q4GatherTapsParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tgp.y;
  const uint c = tgp.x * 256u + tid;
  if (row >= p.keep || c >= p.width) return;
  dst[size_t(row) * size_t(p.width) + size_t(c)] = src[size_t(p.commit_idx[row]) * size_t(p.width) + size_t(c)];
}
)";

struct Qwen4BatchSpecSnap {
  std::uint64_t gen = 0ULL;
  std::uint32_t B = 0u, M_tot = 0u, n_layers = 0u, total_taps = 0u, H = 0u, HC = 0u;
  bool act_is_f16 = false, has_ple = false;
  std::uint64_t lane_stream_id[kMaxBatchStreams] = {};
  std::uint32_t lane_row_off[kMaxBatchStreams] = {}, lane_len[kMaxBatchStreams] = {};
  std::uint64_t g_lane_off[kMaxBatchStreams] = {}, beta_lane_off[kMaxBatchStreams] = {};
  std::int8_t lane_parents[kMaxBatchStreams][16] = {};
  BufRef ple_normed{}, taps_out{}, taps_kept{};
  std::vector<Qwen4GdnSnapRef> gdn;
  std::vector<BufRef> qsa_raw_k_idx;
};

// Guarded exclusively by `qwen4_runtime().mu`.
Qwen4BatchSpecSnap g_batch_snap;
id<MTLBuffer> g_spec_pen_buf = nil;
id<MTLBuffer> g_spec_mask_buf = nil;

BufRef upload_spec_u32(__strong id<MTLBuffer>& cache, rust::Slice<const std::uint32_t> data, std::vector<id<MTLBuffer>>& step_bufs) {
  if (data.empty()) return BufRef{};
  const std::size_t need = data.size() * sizeof(std::uint32_t);
  if (cache == nil || cache.length < need) {
    const std::size_t alloc_len = (need + 4095u) & ~std::size_t(4095u);
    cache = [OxilContext::instance().device() newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
    if (cache == nil) throw std::runtime_error("oxil-metal: failed to allocate q4 batch_spec upload buffer");
  }
  std::memcpy(cache.contents, data.data(), need);
  step_bufs.push_back(cache);
  return OxilArena::wrap(cache, 0u, static_cast<std::uint64_t>(need));
}

void collect_lane_cache_bufs(
    std::vector<std::vector<id<MTLBuffer>>>& per_stream_bufs,
    rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    std::uint32_t B, std::uint32_t n_layers) {
  auto push_raw = [](std::vector<id<MTLBuffer>>& dst, std::uint64_t raw) {
    if (raw != 0ULL) dst.push_back((__bridge id<MTLBuffer>)reinterpret_cast<void*>(raw));
  };
  per_stream_bufs.assign(B, {});
  for (std::uint32_t b = 0u; b < B; ++b) {
    auto& dst = per_stream_bufs[b];
    dst.reserve(static_cast<std::size_t>(n_layers) * 6u);
    for (std::uint32_t li = 0u; li < n_layers; ++li) {
      const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
      push_raw(dst, lc.gdn_state_buf); push_raw(dst, lc.gdn_conv_buf); push_raw(dst, lc.ple_conv_buf);
      push_raw(dst, lc.k_main_buf); push_raw(dst, lc.k_sc_buf); push_raw(dst, lc.v_main_buf);
      push_raw(dst, lc.v_sc_buf); push_raw(dst, lc.raw_tail_buf); push_raw(dst, lc.pooled_buf);
      push_raw(dst, lc.quest_buf);
    }
  }
}

}  // namespace

void oxil_qwen4_batch_spec_invalidate() noexcept {
  g_batch_snap.gen = 0ULL;
}

Qwen4BatchSpecOut oxil_metal_qwen4_forward_batch_spec(
    const Qwen4PlanDesc& plan,
    rust::Slice<const Qwen4BatchSpecLaneDesc> lanes,
    rust::Slice<const Qwen4LayerCacheDesc> caches_flat,
    rust::Slice<const std::uint32_t> tok_ids,
    rust::Slice<const std::int8_t> parents,
    std::uint64_t ple_emb_buf, std::uint64_t ple_emb_off, bool ple_emb_is_f16,
    rust::Slice<const std::uint16_t> ple_emb_inline,
    rust::Slice<const std::uint32_t> tap_layers, std::uint32_t tap_mode,
    rust::Slice<const GpuSampleRowDescFfi> sample_rows,
    rust::Slice<const std::uint32_t> penalty_words, std::uint32_t penalty_stride,
    rust::Slice<const std::uint32_t> constraint_mask, std::uint32_t mask_words_per_row,
    bool prefer_metal4) {
  const std::uint32_t n_layers = static_cast<std::uint32_t>(plan.layers.size());
  const std::uint32_t B = static_cast<std::uint32_t>(lanes.size());
  const std::uint32_t M_tot = static_cast<std::uint32_t>(tok_ids.size());
  if (n_layers == 0u || B == 0u || B > kMaxBatchStreams || M_tot == 0u || M_tot > kQ4MaxBatchSpecRows ||
      parents.size() != M_tot || sample_rows.size() != M_tot ||
      caches_flat.size() != static_cast<std::size_t>(B) * n_layers ||
      plan.hc_count == 0u || plan.hc_count > 8u || plan.final_hc.hc_lowrank + plan.hc_count > 1024u) {
    throw std::invalid_argument("oxil_metal_qwen4_forward_batch_spec invalid batch/plan dimensions");
  }

  Qwen4TreeMeta trees[kMaxBatchStreams];
  std::uint64_t stream_ids[kMaxBatchStreams] = {};
  std::uint32_t row_off[kMaxBatchStreams] = {}, row_cursor = 0u;
  for (std::uint32_t b = 0u; b < B; ++b) {
    const auto& ln = lanes[b];
    if (ln.len == 0u || ln.len > 16u || ln.row_off != row_cursor || row_cursor + ln.len > M_tot) {
      throw std::invalid_argument("oxil_metal_qwen4_forward_batch_spec invalid ragged lane bounds");
    }
    for (std::uint32_t a = 0u; a < b; ++a) {
      if (stream_ids[a] == ln.stream_id) throw std::invalid_argument("oxil_metal_qwen4_forward_batch_spec duplicate stream_id");
    }
    stream_ids[b] = ln.stream_id; row_off[b] = ln.row_off;
    trees[b] = build_qwen4_tree_meta(rust::Slice<const std::int8_t>(parents.data() + ln.row_off, ln.len));
    row_cursor += ln.len;
  }
  if (row_cursor != M_tot) throw std::invalid_argument("oxil_metal_qwen4_forward_batch_spec lane sum mismatch");

  std::vector<GpuSampleRowDesc> rows_host(M_tot);
  for (std::uint32_t i = 0u; i < M_tot; ++i) {
    const auto& s = sample_rows[i]; auto& d = rows_host[i];
    d.temperature = s.temperature; d.top_p = s.top_p; d.min_p = s.min_p; d.top_k = s.top_k;
    d.repetition_penalty = s.repetition_penalty; d.frequency_penalty = s.frequency_penalty;
    d.presence_penalty = s.presence_penalty; d.u_draw = s.u_draw; d.u_accept = s.u_accept;
    d.draft_child_id = s.draft_child_id; d.row_flags = s.row_flags; d.lane_id = s.lane_id;
    d.lane_row_first = s.lane_row_first; d.ancestors_mask = s.ancestors_mask; d.mask_row_idx = s.mask_row_idx;
    for (int e = 0; e < 4; ++e) d.exclude_eos[e] = s.exclude_eos[e];
  }

  @autoreleasepool {
    @try {
    auto& rt = qwen4_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.wait_commit();
    rt.snap.gen = 0ULL; g_batch_snap.gen = 0ULL;

    const std::uint32_t H = plan.hidden_size, HC = plan.hc_count, V = plan.vocab_size;
    const bool f16 = plan.act_is_f16;
    const std::uint32_t total_taps = static_cast<std::uint32_t>(tap_layers.size());
    auto parts_out = [](const rust::Vec<DFlashLinearDesc>& ps) -> std::uint32_t {
      std::uint32_t s = 0u; for (const auto& p : ps) s += p.out_features; return s;
    };

    std::uint32_t max_gdn_hk = 16u, max_gdn_hv = 32u, max_gdn_fs = 12352u;
    std::uint32_t max_ni = 512u, max_sh_ni = 512u, max_topk = 8u, max_nq = 16u, max_hd = 256u, max_k = HC * H, n_gdn = 0u;
    std::uint64_t max_qsa_scores_bytes = 4096ULL, max_fitq_partial = 0ULL;
    bool has_fitq = false, has_fitq_moe = false, has_sep_shared = false;
    auto scan_lin = [&](const DFlashLinearDesc& l) {
      max_k = std::max(max_k, l.in_features);
      if (l.kind == 2u) {
        has_fitq = true;
        const std::uint32_t S = fitq_trellis_split_k(l.out_features, l.in_features);
        if (S > 1u || l.rot_out > 1u) max_fitq_partial = std::max(max_fitq_partial, static_cast<std::uint64_t>(S) * l.out_features);
      } else if (l.kind == 3u) {
        has_fitq = true;
        if (l.rot_out > 1u) max_fitq_partial = std::max(max_fitq_partial, static_cast<std::uint64_t>(l.out_features));
      }
    };
    auto scan_parts = [&](const rust::Vec<DFlashLinearDesc>& ps) { for (const auto& p : ps) scan_lin(p); };
    scan_lin(plan.lm_head); scan_parts(plan.final_hc.down_proj); scan_lin(plan.final_hc.up_proj);

    const bool has_ple_input = (ple_emb_buf != 0ULL) || !ple_emb_inline.empty();
    for (std::uint32_t li = 0u; li < n_layers; ++li) {
      const auto& ly = plan.layers[li];
      scan_parts(ly.attn_hc.down_proj); scan_lin(ly.attn_hc.up_proj);
      scan_parts(ly.mlp_hc.down_proj); scan_lin(ly.mlp_hc.up_proj);
      if (ly.moe.top_k == 0u || ly.moe.top_k > 8u || ly.moe.num_experts < ly.moe.top_k ||
          ly.moe.num_experts > 512u || ly.attn_hc.hc_lowrank + HC > 1024u || ly.mlp_hc.hc_lowrank + HC > 1024u) {
        throw std::invalid_argument("oxil_metal_qwen4_forward_batch_spec layer bounds exceeded");
      }
      if (ly.ple.present) {
        scan_parts(ly.ple.kv_proj);
        if (!ly.ple.kv_proj.empty()) {
          max_k = std::max(max_k, std::max(ly.ple.kv_proj[0].in_features, parts_out(ly.ple.kv_proj)));
        }
      }
      const std::uint32_t sh_ni = ly.moe.sh_gate_up.out_features / 2u;
      max_ni = std::max(max_ni, ly.moe.intermediate_size); max_sh_ni = std::max(max_sh_ni, sh_ni);
      max_topk = std::max(max_topk, ly.moe.top_k);
      scan_lin(ly.moe.router); if (!ly.moe.has_packed_sg) scan_lin(ly.moe.sh_gate);
      scan_lin(ly.moe.sh_gate_up); scan_lin(ly.moe.sh_down);
      if (ly.moe.rt_gate_up.kind == 2u || ly.moe.rt_down.kind == 2u) { has_fitq = true; has_fitq_moe = true; }
      else if (ly.moe.rt_gate_up.kind != 1u || ly.moe.rt_down.kind != 1u ||
               ly.moe.sh_gate_up.kind != 1u || ly.moe.sh_down.kind != 1u ||
               ly.moe.sh_gate_up.bits == 0u || ly.moe.sh_down.bits == 0u || sh_ni != ly.moe.intermediate_size) {
        has_sep_shared = true;
      }

      std::uint64_t layer_scores = 0ULL;
      for (std::uint32_t b = 0u; b < B; ++b) {
        const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
        const std::uint32_t lb = trees[b].L;
        if (ly.ple.present && has_ple_input && lc.ple_conv_buf == 0ULL) throw std::invalid_argument("q4 batch_spec missing PLE conv");
        if (ly.is_full_attn) {
          if (ly.qsa.idx_heads > 8u || ly.qsa.idx_dim != 128u || ly.qsa.compress_ratio != 4u ||
              ly.qsa.head_dim == 0u || ly.qsa.head_dim > 256u || ly.qsa.block_topk == 0u || ly.qsa.block_topk > 512u ||
              lc.raw_tail_len >= 4u || lc.kv_offset + lb > lc.kv_cap || lc.k_main_buf == 0ULL || lc.v_main_buf == 0ULL ||
              lc.raw_tail_buf == 0ULL || lc.pooled_buf == 0ULL ||
              static_cast<std::uint64_t>(lc.pooled_blocks) * ly.qsa.compress_ratio + lc.raw_tail_len != lc.kv_offset) {
            throw std::invalid_argument("oxil_metal_qwen4_forward_batch_spec QSA bounds exceeded");
          }
          layer_scores += qsa_lane_score_bytes(ly.qsa, lc, lb, trees[b].is_tree);
        } else if (ly.gdn.head_dim != 128u || lc.gdn_state_buf == 0ULL || lc.gdn_conv_buf == 0ULL) {
          throw std::invalid_argument("oxil_metal_qwen4_forward_batch_spec invalid GDN cache");
        }
        for (std::uint32_t a = 0u; a < b; ++a) {
          const auto& la = caches_flat[static_cast<std::size_t>(a) * n_layers + li];
          bool alias = (ly.ple.present && has_ple_input && same_mut_ref(la.ple_conv_buf, la.ple_conv_off, lc.ple_conv_buf, lc.ple_conv_off));
          if (!ly.is_full_attn) {
            alias = alias || same_mut_ref(la.gdn_state_buf, la.gdn_state_off, lc.gdn_state_buf, lc.gdn_state_off) ||
                             same_mut_ref(la.gdn_conv_buf, la.gdn_conv_off, lc.gdn_conv_buf, lc.gdn_conv_off);
          } else {
            alias = alias || same_mut_ref(la.k_main_buf, la.k_main_off, lc.k_main_buf, lc.k_main_off) ||
                             same_mut_ref(la.v_main_buf, la.v_main_off, lc.v_main_buf, lc.v_main_off) ||
                             same_mut_ref(la.raw_tail_buf, la.raw_tail_off, lc.raw_tail_buf, lc.raw_tail_off) ||
                             same_mut_ref(la.pooled_buf, la.pooled_off, lc.pooled_buf, lc.pooled_off);
          }
          if (alias) throw std::invalid_argument("oxil_metal_qwen4_forward_batch_spec cache aliasing");
        }
      }
      if (ly.is_full_attn) {
        scan_parts(ly.qsa.qkv_idx_proj); scan_lin(ly.qsa.o_proj);
        max_nq = std::max(max_nq, ly.qsa.num_heads); max_hd = std::max(max_hd, ly.qsa.head_dim);
        max_k = std::max(max_k, parts_out(ly.qsa.qkv_idx_proj));
        max_qsa_scores_bytes = std::max(max_qsa_scores_bytes, layer_scores);
      } else {
        ++n_gdn; scan_parts(ly.gdn.in_proj_all); scan_lin(ly.gdn.out_proj);
        max_gdn_hk = std::max(max_gdn_hk, ly.gdn.num_k_heads); max_gdn_hv = std::max(max_gdn_hv, ly.gdn.num_v_heads);
        max_gdn_fs = std::max(max_gdn_fs, parts_out(ly.gdn.in_proj_all)); max_k = std::max(max_k, ly.gdn.out_proj.in_features);
      }
    }

    std::uint64_t g_lane_off[kMaxBatchStreams] = {}, beta_lane_off[kMaxBatchStreams] = {};
    std::uint64_t g_tot_bytes = 0ULL, beta_tot_bytes = 0ULL;
    for (std::uint32_t b = 0u; b < B; ++b) {
      g_lane_off[b] = g_tot_bytes; beta_lane_off[b] = beta_tot_bytes;
      g_tot_bytes += align256(static_cast<std::uint64_t>(trees[b].L) * max_gdn_hv * 4ULL);
      beta_tot_bytes += align256(static_cast<std::uint64_t>(trees[b].L) * max_gdn_hv * 2ULL);
    }

    const std::uint64_t gdn_snap_layer_b =
        align256(static_cast<std::uint64_t>(M_tot) * max_gdn_hk * 128ULL * 2ULL) +
        align256(static_cast<std::uint64_t>(M_tot) * max_gdn_hv * 128ULL * 2ULL) +
        g_tot_bytes + beta_tot_bytes + align256(static_cast<std::uint64_t>(M_tot) * max_gdn_fs * 2ULL);
    const std::uint64_t snap_bytes = static_cast<std::uint64_t>(n_gdn) * gdn_snap_layer_b +
        static_cast<std::uint64_t>(n_layers - n_gdn) * align256(static_cast<std::uint64_t>(M_tot) * 128ULL * 2ULL) +
        2ULL * align256(std::max<std::uint64_t>(1ULL, static_cast<std::uint64_t>(M_tot) * total_taps * H * 2ULL));
    const std::uint64_t lm_logits_bytes = static_cast<std::uint64_t>(M_tot) * V * 2ULL;
    const std::uint64_t sample_bytes = gpu_sampling_scratch_bytes(M_tot, V) + 4096ULL;
    const std::uint64_t max_p = static_cast<std::uint64_t>(M_tot) * max_topk;
    const std::uint64_t fitq_xrot_b = has_fitq ? std::max(static_cast<std::uint64_t>(M_tot) * std::max<std::uint64_t>(max_k, HC * H), max_p * H) * 2ULL : 0ULL;
    const std::uint64_t fitq_part_b = has_fitq ? std::max<std::uint64_t>(256ULL, static_cast<std::uint64_t>(M_tot) * max_fitq_partial * 4ULL) : 0ULL;
    const std::uint64_t fitq_moe_b = has_fitq_moe
        ? (max_p * max_ni * 2ULL + max_p * H * 4ULL + static_cast<std::uint64_t>(M_tot) * (3ULL * max_sh_ni + H) * 2ULL + 65536ULL)
        : (has_sep_shared ? (static_cast<std::uint64_t>(M_tot) * 3ULL * max_sh_ni * 2ULL + 4096ULL) : 0ULL);
    const std::uint64_t qsa_part_b = static_cast<std::uint64_t>(M_tot) * (
        static_cast<std::uint64_t>(max_nq) * 8ULL * max_hd * 4ULL + 2ULL * align256(static_cast<std::uint64_t>(max_nq) * 8ULL * 4ULL));
    const std::uint64_t act_b = static_cast<std::uint64_t>(M_tot) *
        (8ULL * HC * H + 4ULL * max_k + 4ULL * max_nq * max_hd + (max_gdn_hk + 2ULL * max_gdn_hv) * 128ULL) * 2ULL +
        288ULL * (static_cast<std::uint64_t>(max_ni) + H) * 2ULL + 32ULL * std::max<std::uint64_t>(max_k, HC * H) * 2ULL;
    const std::uint64_t priv_need = snap_bytes + max_qsa_scores_bytes + lm_logits_bytes + sample_bytes +
        fitq_xrot_b + fitq_part_b + fitq_moe_b + qsa_part_b + act_b + 16ULL * 1024ULL * 1024ULL;
    const std::uint64_t inline_ple_bytes = static_cast<std::uint64_t>(ple_emb_inline.size()) * 2ULL;
    const std::uint64_t sample_upload_off = align256(256ULL + inline_ple_bytes);
    const std::uint64_t shared_need = std::max<std::uint64_t>(64ULL * 1024ULL,
        sample_upload_off + align256(static_cast<std::uint64_t>(M_tot) * sizeof(GpuSampleRowDesc)) +
            align256(static_cast<std::uint64_t>(M_tot) * 4ULL) + 1024ULL);

    OxilArena& arena = rt.ensure_arena(priv_need, shared_need);
    rt.ensure_plan_pinned(plan);

    std::uint64_t eff_ple_buf = ple_emb_buf, eff_ple_off = ple_emb_off, step_ple_buf = ple_emb_buf;
    if (eff_ple_buf == 0ULL && inline_ple_bytes > 0ULL) {
      std::memcpy(arena.shared_ptr(256ULL), ple_emb_inline.data(), static_cast<std::size_t>(inline_ple_bytes));
      const BufRef ple_sh = arena.shared_ref(256ULL, inline_ple_bytes);
      eff_ple_buf = ple_sh.mtl_buf; eff_ple_off = ple_sh.offset; step_ple_buf = 0ULL;
    }

    const BufRef hyper_a = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * HC * H * 2ULL);
    const BufRef hyper_b = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * HC * H * 2ULL);
    Qwen4ScratchRefs sc{};
    sc.hc_normed = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * HC * H * 2ULL);
    sc.hc_raw_down = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * 1024ULL * 2ULL);
    sc.hc_mix = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * 1024ULL * 2ULL);
    sc.hc_up = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * HC * H * 2ULL);
    sc.hc_parts = arena.alloc_scratch(16ULL * 32ULL * 260ULL * 4ULL);
    sc.inj_a = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * HC * 2ULL);
    sc.inj_b = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * HC * 2ULL);
    sc.mixed_in = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * H * 2ULL);
    sc.branch_out = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * H * 2ULL);
    sc.mlp_out = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * H * 2ULL);
    sc.ple_kv = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * (HC + 1u) * H * 2ULL);
    sc.ple_gated = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * HC * H * 2ULL);
    sc.ple_normed = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * HC * H * 2ULL);
    sc.gdn_state_tmp = arena.alloc_scratch(256ULL); sc.gdn_conv_tmp = arena.alloc_scratch(256ULL);
    sc.gdn_q = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * max_gdn_hk * 128ULL * 2ULL);
    sc.gdn_out = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * max_gdn_hv * 128ULL * 2ULL);
    sc.gdn_gated = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * max_gdn_hv * 128ULL * 2ULL);
    sc.qsa_fused = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * max_k * 2ULL);
    sc.qsa_q = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * max_nq * max_hd * 2ULL);
    sc.qsa_q_idx = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * 8ULL * 128ULL * 2ULL);
    sc.qsa_gated = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * max_nq * max_hd * 2ULL);
    sc.qsa_part_o = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * max_nq * 8ULL * max_hd * 4ULL);
    const std::uint64_t pml_max = align256(static_cast<std::uint64_t>(max_nq) * 8ULL * 4ULL);
    sc.qsa_part_m = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * pml_max);
    sc.qsa_part_l = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * pml_max);
    sc.qsa_scores = arena.alloc_scratch(max_qsa_scores_bytes);
    sc.qsa_page_ids = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * 1024ULL * 4ULL);
    sc.qsa_top_blks = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * 512ULL * 4ULL);
    sc.moe_rlogits = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * 520ULL * 2ULL);
    sc.moe_sh_in = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * 16ULL * 2ULL);
    sc.moe_sh_out = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * 16ULL * 2ULL);
    sc.moe_slot_info = arena.alloc_scratch(1024ULL * 4ULL); sc.moe_slot_w = arena.alloc_scratch(256ULL * 4ULL);
    sc.moe_meta_s = arena.alloc_scratch(292ULL * 3ULL * 4ULL); sc.moe_meta_b = arena.alloc_scratch(292ULL * 3ULL * 4ULL);
    sc.moe_meta_b16 = arena.alloc_scratch(36ULL * 3ULL * 4ULL); sc.moe_indirect = arena.alloc_scratch(18ULL * 4ULL);
    sc.moe_act = arena.alloc_scratch(288ULL * max_ni * 2ULL); sc.moe_slots = arena.alloc_scratch(288ULL * H * 2ULL);
    sc.x_mma = arena.alloc_scratch(32ULL * std::max<std::uint64_t>(max_k, HC * H) * 2ULL);
    sc.x_unscale = arena.alloc_scratch(4ULL * std::max<std::uint64_t>(max_k, HC * H));
    sc.concat_tmp = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * std::max<std::uint64_t>(max_gdn_fs, max_k) * 2ULL + 4096ULL);
    sc.taps_out = arena.alloc_scratch(std::max<std::uint64_t>(256ULL, static_cast<std::uint64_t>(M_tot) * total_taps * H * 2ULL));
    const BufRef taps_kept = arena.alloc_scratch(std::max<std::uint64_t>(256ULL, static_cast<std::uint64_t>(M_tot) * total_taps * H * 2ULL));
    sc.oracle_ref = arena.shared_ref(0ULL, 256ULL);
    if (has_fitq) { sc.fitq_x_rot = arena.alloc_scratch(fitq_xrot_b); sc.fitq_partial = arena.alloc_scratch(fitq_part_b); }
    if (has_fitq_moe) {
      sc.fitq_moe_idx = arena.alloc_scratch(max_p * 4ULL); sc.fitq_moe_scores = arena.alloc_scratch(max_p * 4ULL);
      sc.fitq_moe_uexp = arena.alloc_scratch(max_p * 4ULL); sc.fitq_moe_ucnt = arena.alloc_scratch(max_p * 4ULL);
      sc.fitq_moe_upairs = arena.alloc_scratch(max_p * 16ULL * 4ULL); sc.fitq_moe_act_rot = arena.alloc_scratch(max_p * max_ni * 2ULL);
      sc.fitq_moe_down = arena.alloc_scratch(max_p * H * 4ULL);
      sc.fitq_moe_sh_gu = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * 2ULL * max_sh_ni * 2ULL);
      sc.fitq_moe_sh_act = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * max_sh_ni * 2ULL);
      sc.fitq_moe_sh_out = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * H * 2ULL);
      sc.fitq_moe_sh_gate = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * 4ULL);
    } else if (has_sep_shared) {
      sc.fitq_moe_sh_gu = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * 2ULL * max_sh_ni * 2ULL);
      sc.fitq_moe_sh_act = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * max_sh_ni * 2ULL);
    }

    g_batch_snap.B = B; g_batch_snap.M_tot = M_tot; g_batch_snap.n_layers = n_layers;
    g_batch_snap.total_taps = total_taps; g_batch_snap.H = H; g_batch_snap.HC = HC;
    g_batch_snap.act_is_f16 = f16; g_batch_snap.has_ple = false;
    g_batch_snap.ple_normed = sc.ple_normed; g_batch_snap.taps_out = sc.taps_out; g_batch_snap.taps_kept = taps_kept;
    for (std::uint32_t b = 0u; b < B; ++b) {
      g_batch_snap.lane_stream_id[b] = stream_ids[b]; g_batch_snap.lane_row_off[b] = row_off[b];
      g_batch_snap.lane_len[b] = trees[b].L; g_batch_snap.g_lane_off[b] = g_lane_off[b]; g_batch_snap.beta_lane_off[b] = beta_lane_off[b];
      for (std::uint32_t i = 0u; i < 16u; ++i) g_batch_snap.lane_parents[b][i] = (i < trees[b].L) ? parents[row_off[b] + i] : std::int8_t{-1};
    }
    g_batch_snap.gdn.assign(n_layers, Qwen4GdnSnapRef{});
    g_batch_snap.qsa_raw_k_idx.assign(n_layers, BufRef{});
    for (std::uint32_t li = 0u; li < n_layers; ++li) {
      const auto& ly = plan.layers[li];
      if (!ly.is_full_attn) {
        auto& gs = g_batch_snap.gdn[li];
        gs.k = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * ly.gdn.num_k_heads * 128ULL * 2ULL);
        gs.v = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * ly.gdn.num_v_heads * 128ULL * 2ULL);
        gs.g = arena.alloc_scratch(g_tot_bytes); gs.beta = arena.alloc_scratch(beta_tot_bytes);
        gs.fused = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * parts_out(ly.gdn.in_proj_all) * 2ULL);
      } else {
        g_batch_snap.qsa_raw_k_idx[li] = arena.alloc_scratch(static_cast<std::uint64_t>(M_tot) * ly.qsa.idx_dim * 2ULL);
      }
    }

    OxilCommandStream& kick_ref = rt.ensure_kick(prefer_metal4);
    OxilCommandStream& body_ref = rt.ensure_body(prefer_metal4);
    const bool both_m4 = kick_ref.using_metal4() && body_ref.using_metal4();
    const std::uint32_t kick_end = (n_layers >= 8u) ? 4u : 0u;
    OxilCommandStream& kick_stream = both_m4 ? kick_ref : rt.ensure_kick(false);
    OxilCommandStream& body_stream = both_m4 ? body_ref : rt.ensure_body(false);
    struct DualStreamGuard {
      OxilCommandStream* k; OxilCommandStream* b; bool armed = true;
      ~DualStreamGuard() { if (!armed) return; if (b) b->abort(); if (k) k->abort(); }
    } stream_guard{(kick_end > 0u) ? &kick_stream : nullptr, &body_stream};

    if (kick_end > 0u) { kick_stream.begin(); body_stream.begin(); if (both_m4) body_stream.barrier_queue_dispatch(); }
    else { body_stream.begin(); }

    std::vector<id<MTLBuffer>> sample_step_bufs; sample_step_bufs.reserve(2u);
    const BufRef pen_ref = upload_spec_u32(g_spec_pen_buf, penalty_words, sample_step_bufs);
    const BufRef mask_ref = upload_spec_u32(g_spec_mask_buf, constraint_mask, sample_step_bufs);
    if (both_m4) {
      std::vector<id<MTLBuffer>> engine_bufs; engine_bufs.reserve(16u);
      if (arena.private_buf()) engine_bufs.push_back(arena.private_buf());
      if (arena.shared_buf()) engine_bufs.push_back(arena.shared_buf());
      if (rt.kick_m4) rt.kick_m4->collect_internal_buffers(engine_bufs);
      if (rt.body_m4) rt.body_m4->collect_internal_buffers(engine_bufs);
      if (rt.commit_m4) rt.commit_m4->collect_internal_buffers(engine_bufs);
      if (rt.taps_m4) rt.taps_m4->collect_internal_buffers(engine_bufs);
      std::vector<std::vector<id<MTLBuffer>>> per_stream_bufs;
      collect_lane_cache_bufs(per_stream_bufs, caches_flat, B, n_layers);
      std::vector<id<MTLBuffer>> step_bufs; step_bufs.reserve(4u);
      if (step_ple_buf != 0ULL) step_bufs.push_back((__bridge id<MTLBuffer>)reinterpret_cast<void*>(step_ple_buf));
      for (id<MTLBuffer> sb_buf : sample_step_bufs) step_bufs.push_back(sb_buf);
      rt.batch_res.attach((kick_end > 0u) ? kick_stream : body_stream, (kick_end > 0u) ? &body_stream : nullptr,
                          engine_bufs, stream_ids, per_stream_bufs, step_bufs, "oxil.metal.q4bspec");
    }

    OxilCommandStream* cur_s = (kick_end > 0u) ? &kick_stream : &body_stream;
    encode_q4_embed_tokens(*cur_s, plan, tok_ids.data(), M_tot, hyper_a);
    auto find_tap_slot = [&](std::uint32_t target_layer) -> std::int32_t {
      for (std::uint32_t i = 0u; i < total_taps; ++i) if (tap_layers[i] == target_layer) return static_cast<std::int32_t>(i);
      return -1;
    };

    BufRef cur_hyper = hyper_a, alt_hyper = hyper_b;
    bool has_pending = false;
    for (std::uint32_t li = 0u; li < n_layers; ++li) {
      if (kick_end > 0u && li == kick_end) { kick_stream.commit(); cur_s = &body_stream; }
      const auto& ly = plan.layers[li];
      if (ly.ple.present && eff_ple_buf != 0ULL) {
        g_batch_snap.has_ple = true;
        encode_q4_ple_batch_spec(*cur_s, arena, plan, ly, caches_flat, trees, row_off, B, M_tot, n_layers, li, sc,
                                 cur_hyper, alt_hyper, has_pending, eff_ple_buf, eff_ple_off, ple_emb_is_f16);
      }
      const std::int32_t tap_slot = (li > 0u) ? find_tap_slot(li - 1u) : -1;
      encode_q4_hc_block(*cur_s, arena, ly.attn_hc, sc, cur_hyper,
                         has_pending ? &sc.mlp_out : nullptr, has_pending ? &sc.inj_b : nullptr,
                         alt_hyper, sc.inj_a, M_tot, H, HC, plan.rms_norm_eps,
                         f16, true, tap_slot, total_taps, tap_mode, 0xFFFFFFFFu);
      std::swap(cur_hyper, alt_hyper);
      if (!ly.is_full_attn) {
        encode_q4_gdn_batch_spec(*cur_s, arena, plan, ly, caches_flat, trees, row_off, g_lane_off, beta_lane_off,
                                 B, M_tot, n_layers, li, g_batch_snap.gdn[li], sc);
      } else {
        encode_q4_qsa_batch_spec(*cur_s, arena, plan, ly, caches_flat, trees, row_off, B, M_tot, n_layers, li,
                                 g_batch_snap.qsa_raw_k_idx[li], sc);
      }
      encode_q4_hc_block(*cur_s, arena, ly.mlp_hc, sc, cur_hyper, &sc.branch_out, &sc.inj_a,
                         alt_hyper, sc.inj_b, M_tot, H, HC, plan.rms_norm_eps,
                         f16, true, -1, total_taps, tap_mode, 0xFFFFFFFFu);
      std::swap(cur_hyper, alt_hyper);
      encode_q4_moe_block(*cur_s, arena, plan, ly, sc, M_tot);
      has_pending = true;
    }

    const std::int32_t last_tap = find_tap_slot(n_layers - 1u);
    encode_q4_hc_block(*cur_s, arena, plan.final_hc, sc, cur_hyper,
                       has_pending ? &sc.mlp_out : nullptr, has_pending ? &sc.inj_b : nullptr,
                       alt_hyper, sc.inj_a, M_tot, H, HC, plan.rms_norm_eps,
                       f16, (last_tap >= 0 && tap_mode == 1u), last_tap, total_taps, tap_mode, 0xFFFFFFFFu);

    const BufRef lg_dst = arena.alloc_scratch(lm_logits_bytes);
    encode_q4_lm_head_for_gpu_sample(*cur_s, arena, plan, sc, M_tot, lg_dst);
    cur_s->barrier();
    GpuSampleInputs gs_in{lg_dst, M_tot, V, V, f16 ? kGpuSampleDtypeF16 : kGpuSampleDtypeBf16,
                          1.0f, 0.0f, rows_host.data(), pen_ref, penalty_stride,
                          tok_ids.data(), M_tot, mask_ref, mask_words_per_row};
    GpuSampleOutputs gs_out{arena.shared_ref(0ULL, static_cast<std::uint64_t>(M_tot) * 4ULL),
                            arena.shared_ref(128ULL, static_cast<std::uint64_t>(M_tot) * 4ULL)};
    (void)encode_gpu_sampling(*cur_s, arena, sample_upload_off, gs_in, gs_out);

    if (kick_end > 0u && !both_m4) body_stream.wait_for(kick_stream);
    body_stream.commit_and_wait();
    if (kick_end > 0u) kick_stream.wait_and_check_committed();
    stream_guard.armed = false;
    rt.batch_res.clear_step();

    g_batch_snap.gen = rt.next_snap_gen++;
    Qwen4BatchSpecOut out{};
    out.tokens.reserve(M_tot); out.accepted.reserve(M_tot);
    const auto* ids_p = static_cast<const std::uint32_t*>(arena.shared_ptr(0ULL));
    const auto* acc_p = static_cast<const std::uint32_t*>(arena.shared_ptr(128ULL));
    for (std::uint32_t i = 0u; i < M_tot; ++i) { out.tokens.push_back(ids_p[i]); out.accepted.push_back(acc_p[i]); }
    out.taps_mtl_buf = (total_taps > 0u) ? sc.taps_out.mtl_buf : 0ULL;
    out.taps_offset = (total_taps > 0u) ? sc.taps_out.offset : 0ULL;
    out.taps_is_f16 = f16; out.snap_gen = g_batch_snap.gen; out.used_metal4 = both_m4;
    return out;
    } @catch (NSException* ex) {
      throw std::runtime_error(std::string("oxil_metal_qwen4_forward_batch_spec NSException: ") +
          (ex.reason.UTF8String ? ex.reason.UTF8String : "unknown"));
    }
  }
}

Qwen4BatchCommitOut oxil_metal_qwen4_commit_batch_step(
    const Qwen4PlanDesc& plan, rust::Slice<const Qwen4BatchCommitLaneDesc> lanes,
    rust::Slice<const Qwen4LayerCacheDesc> caches_flat, std::uint64_t expected_snap_gen,
    std::uint64_t taps_out_buf, std::uint64_t taps_out_off, bool prefer_metal4, bool sync_wait) {
  const std::uint32_t n_layers = static_cast<std::uint32_t>(plan.layers.size());
  const std::uint32_t B = static_cast<std::uint32_t>(lanes.size());
  if (n_layers == 0u || B == 0u || B > kMaxBatchStreams || caches_flat.size() != static_cast<std::size_t>(B) * n_layers) {
    throw std::invalid_argument("oxil_metal_qwen4_commit_batch_step invalid arguments");
  }

  @autoreleasepool {
    @try {
    auto& rt = qwen4_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.wait_commit();
    if (!rt.arena || expected_snap_gen == 0ULL || g_batch_snap.gen != expected_snap_gen ||
        g_batch_snap.B != B || g_batch_snap.n_layers != n_layers) {
      throw std::runtime_error("oxil_metal_qwen4_commit_batch_step stale or missing snapshot generation");
    }

    std::uint64_t stream_ids[kMaxBatchStreams] = {};
    bool lane_used_alt[kMaxBatchStreams] = {};
    std::uint32_t lane_tap_off[kMaxBatchStreams] = {}, total_tap_rows = 0u;
    bool any_state_commit = false;
    for (std::uint32_t b = 0u; b < B; ++b) {
      const auto& ln = lanes[b];
      if (ln.stream_id != g_batch_snap.lane_stream_id[b] || ln.keep == 0u || ln.keep > g_batch_snap.lane_len[b]) {
        throw std::invalid_argument("oxil_metal_qwen4_commit_batch_step lane stream_id/keep mismatch");
      }
      stream_ids[b] = ln.stream_id;
      for (std::uint32_t i = 0u; i < ln.keep; ++i) {
        const std::uint32_t idx = ln.commit_idx[i];
        if (idx >= g_batch_snap.lane_len[b] || (i == 0u && idx != 0u) ||
            (i > 0u && (idx <= ln.commit_idx[i - 1u] ||
                        g_batch_snap.lane_parents[b][idx] != static_cast<std::int8_t>(ln.commit_idx[i - 1u])))) {
          throw std::invalid_argument("oxil_metal_qwen4_commit_batch_step invalid commit_idx path");
        }
        if (idx != i) lane_used_alt[b] = true;
      }
      if (!ln.in_place_already_committed) any_state_commit = true;
      lane_tap_off[b] = total_tap_rows;
      if (ln.gather_taps && g_batch_snap.total_taps > 0u) total_tap_rows += ln.keep;
    }
    g_batch_snap.gen = 0ULL;

    const bool f16 = g_batch_snap.act_is_f16;
    const bool do_taps = (g_batch_snap.total_taps > 0u && total_tap_rows > 0u);
    const auto& ctx = OxilContext::instance();
    const bool use_m4 = prefer_metal4 && ctx.caps().has_metal4_queue && ctx.caps().has_residency_set && !ctx.weight_residency_capped();
    const bool async_commit = !sync_wait;
    OxilCommandStream& stream = async_commit ? (use_m4 ? rt.ensure_commit_m4() : rt.ensure_commit_m3()) : rt.ensure_body(use_m4);
    const bool split_taps_m4 = async_commit && stream.using_metal4() && do_taps;
    OxilCommandStream* taps_s = split_taps_m4 ? &rt.ensure_taps_m4() : nullptr;
    struct StreamGuard { OxilCommandStream* s; bool armed = true; ~StreamGuard() { if (armed && s) s->abort(); } }
        stream_guard{&stream}, taps_guard{taps_s};

    if (taps_s) taps_s->begin(false);
    const bool run_commit_stream = !split_taps_m4 || any_state_commit;
    if (run_commit_stream) stream.begin(async_commit && !stream.using_metal4());
    else stream_guard.armed = false;

    if (stream.using_metal4()) {
      std::vector<id<MTLBuffer>> engine_bufs; engine_bufs.reserve(n_layers + 16u);
      if (rt.arena->private_buf()) engine_bufs.push_back(rt.arena->private_buf());
      if (rt.arena->shared_buf()) engine_bufs.push_back(rt.arena->shared_buf());
      if (rt.kick_m4) rt.kick_m4->collect_internal_buffers(engine_bufs);
      if (rt.body_m4) rt.body_m4->collect_internal_buffers(engine_bufs);
      if (rt.commit_m4) rt.commit_m4->collect_internal_buffers(engine_bufs);
      if (rt.taps_m4) rt.taps_m4->collect_internal_buffers(engine_bufs);
      for (const auto& ly : plan.layers) {
        if (ly.is_full_attn && ly.qsa.k_idx_ln_buf != 0ULL) {
          engine_bufs.push_back((__bridge id<MTLBuffer>)reinterpret_cast<void*>(ly.qsa.k_idx_ln_buf));
        }
      }
      std::vector<std::vector<id<MTLBuffer>>> per_stream_bufs;
      collect_lane_cache_bufs(per_stream_bufs, caches_flat, B, n_layers);
      std::vector<id<MTLBuffer>> step_bufs;
      if (taps_out_buf != 0ULL) step_bufs.push_back((__bridge id<MTLBuffer>)reinterpret_cast<void*>(taps_out_buf));
      rt.batch_res.attach(taps_s ? *taps_s : stream, (taps_s && run_commit_stream) ? &stream : nullptr,
                          engine_bufs, stream_ids, per_stream_bufs, step_bufs, "oxil.metal.q4bspec");
    }

    const BufRef dst_taps = (taps_out_buf != 0ULL) ? BufRef{taps_out_buf, taps_out_off, 0} : g_batch_snap.taps_kept;
    if (do_taps) {
      OxilCommandStream& gs_stream = taps_s ? *taps_s : stream;
      id<MTLComputePipelineState> gather_pso = OxilContext::instance().get_pipeline(
          "oxil_q4_gather_taps_l16", kQ4BatchGatherTapsSrc, "oxil_q4_gather_taps", 31u);
      const std::uint32_t w = g_batch_snap.total_taps * g_batch_snap.H;
      const std::uint64_t row_b = static_cast<std::uint64_t>(w) * 2ULL;
      gs_stream.set_pipeline(gather_pso);
      for (std::uint32_t b = 0u; b < B; ++b) {
        if (!lanes[b].gather_taps) continue;
        Q4GatherTapsParams gtp{w, lanes[b].keep, {}};
        for (std::uint32_t i = 0u; i < lanes[b].keep; ++i) gtp.commit_idx[i] = lanes[b].commit_idx[i];
        gs_stream.set_buffer(slice_ref(g_batch_snap.taps_out, g_batch_snap.lane_row_off[b] * row_b), 0);
        gs_stream.set_buffer(slice_ref(dst_taps, lane_tap_off[b] * row_b), 1);
        gs_stream.set_bytes(&gtp, sizeof(gtp), 2);
        gs_stream.dispatch(MTLSizeMake((w + 255u) / 256u, lanes[b].keep, 1), MTLSizeMake(256, 1, 1));
      }
      if (taps_s) { taps_s->commit(); taps_guard.armed = false; }
    }

    if (any_state_commit) {
      const std::uint64_t ple_row_b = static_cast<std::uint64_t>(g_batch_snap.HC) * g_batch_snap.H * 2ULL;
      for (std::uint32_t li = 0u; li < n_layers; ++li) {
        const auto& ly = plan.layers[li];
        if (ly.ple.present && g_batch_snap.has_ple) {
          stream.set_pipeline(get_q4_hc_pso("oxil_q4_ple_commit_state", f16));
          const std::uint32_t pw = g_batch_snap.HC * g_batch_snap.H;
          for (std::uint32_t b = 0u; b < B; ++b) {
            if (lanes[b].in_place_already_committed) continue;
            const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
            if (lc.ple_conv_buf == 0ULL) continue;
            Q4PleCommitParams pcp{pw, ly.ple.state_len, lanes[b].keep, 0u, {}};
            for (std::uint32_t i = 0u; i < lanes[b].keep; ++i) pcp.commit_idx[i] = lanes[b].commit_idx[i];
            stream.set_buffer(BufRef{lc.ple_conv_buf, lc.ple_conv_off, 0}, 0);
            stream.set_buffer(slice_ref(g_batch_snap.ple_normed, g_batch_snap.lane_row_off[b] * ple_row_b), 1);
            stream.set_bytes(&pcp, sizeof(pcp), 2);
            stream.dispatch(MTLSizeMake((pw + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
          }
        }
        if (!ly.is_full_attn) {
          const auto& g = ly.gdn; const auto& gs = g_batch_snap.gdn[li];
          const std::uint32_t conv_dim = (2u * g.num_k_heads + g.num_v_heads) * g.head_dim;
          const std::uint64_t fused_row_b =
              (static_cast<std::uint64_t>(conv_dim) + static_cast<std::uint64_t>(g.num_v_heads) * g.head_dim + 2ULL * g.num_v_heads) * 2ULL;
          const std::uint64_t qk_row_b = static_cast<std::uint64_t>(g.num_k_heads) * g.head_dim * 2ULL;
          const std::uint64_t v_row_b = static_cast<std::uint64_t>(g.num_v_heads) * g.head_dim * 2ULL;
          for (std::uint32_t b = 0u; b < B; ++b) {
            if (lanes[b].in_place_already_committed) continue;
            const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
            Q4GdnCommitParams gcp{g.num_k_heads, g.num_v_heads, g.head_dim, lanes[b].keep, lc.gdn_has_state ? 1u : 0u, 0u, 0u, 0u, {}};
            for (std::uint32_t i = 0u; i < lanes[b].keep; ++i) gcp.commit_idx[i] = lanes[b].commit_idx[i];
            stream.set_pipeline(get_q4_gdn_pso("oxil_q4_gdn_commit_state", f16));
            stream.set_buffer(slice_ref(gs.k, g_batch_snap.lane_row_off[b] * qk_row_b), 0);
            stream.set_buffer(slice_ref(gs.v, g_batch_snap.lane_row_off[b] * v_row_b), 1);
            stream.set_buffer(slice_ref(gs.g, g_batch_snap.g_lane_off[b]), 2);
            stream.set_buffer(slice_ref(gs.beta, g_batch_snap.beta_lane_off[b]), 3);
            stream.set_buffer(BufRef{lc.gdn_state_buf, lc.gdn_state_off, 0}, 4);
            stream.set_bytes(&gcp, sizeof(gcp), 5);
            stream.dispatch(MTLSizeMake(8, g.num_v_heads, 1), MTLSizeMake(128, 1, 1));

            stream.set_pipeline(get_q4_gdn_pso("oxil_q4_gdn_commit_conv", f16));
            stream.set_buffer(BufRef{lc.gdn_conv_buf, lc.gdn_conv_off, 0}, 0);
            stream.set_buffer(slice_ref(gs.fused, g_batch_snap.lane_row_off[b] * fused_row_b), 1);
            stream.set_bytes(&gcp, sizeof(gcp), 2);
            stream.dispatch(MTLSizeMake((conv_dim + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
          }
        } else {
          const auto& qa = ly.qsa;
          const float neg_log2_step = static_cast<float>(-std::log2(static_cast<double>(qa.rope_theta)) / 32.0);
          const std::uint64_t kidx_row_b = static_cast<std::uint64_t>(qa.idx_dim) * 2ULL;
          for (std::uint32_t b = 0u; b < B; ++b) {
            if (lanes[b].in_place_already_committed) continue;
            const auto& lc = caches_flat[static_cast<std::size_t>(b) * n_layers + li];
            if (lane_used_alt[b]) {
              Q4KvCompactParams cp{qa.num_kv_heads, qa.head_dim, lc.kv_cap, lc.kv_offset, lanes[b].keep, lc.kv_is_tq4 ? 1u : 0u, 0u, 0u, {}};
              for (std::uint32_t i = 0u; i < lanes[b].keep; ++i) cp.commit_idx[i] = lanes[b].commit_idx[i];
              stream.set_pipeline(get_q4_qsa_prep_pso("oxil_q4_qsa_compact_alt", f16));
              stream.set_buffer(BufRef{lc.k_main_buf, lc.k_main_off, 0}, 0);
              stream.set_buffer(BufRef{lc.kv_is_tq4 ? lc.k_sc_buf : lc.k_main_buf, lc.kv_is_tq4 ? lc.k_sc_off : lc.k_main_off, 0}, 1);
              stream.set_buffer(BufRef{lc.v_main_buf, lc.v_main_off, 0}, 2);
              stream.set_buffer(BufRef{lc.kv_is_tq4 ? lc.v_sc_buf : lc.v_main_buf, lc.kv_is_tq4 ? lc.v_sc_off : lc.v_main_off, 0}, 3);
              stream.set_bytes(&cp, sizeof(cp), 4);
              stream.dispatch(MTLSizeMake(1, qa.num_kv_heads, 1), MTLSizeMake(256, 1, 1));
            }
            Q4QsaPoolParams pool_p{lc.raw_tail_len, lanes[b].keep, qa.compress_ratio, lc.pooled_blocks,
                                   static_cast<std::int32_t>(lc.pooled_blocks), 1u, neg_log2_step, plan.rms_norm_eps, {}};
            for (std::uint32_t i = 0u; i < lanes[b].keep; ++i) pool_p.commit_idx[i] = lanes[b].commit_idx[i];
            stream.set_pipeline(get_q4_qsa_prep_pso("oxil_q4_qsa_pool_step", f16));
            stream.set_buffer(BufRef{lc.raw_tail_buf, lc.raw_tail_off, 0}, 0);
            stream.set_buffer(slice_ref(g_batch_snap.qsa_raw_k_idx[li], g_batch_snap.lane_row_off[b] * kidx_row_b), 1);
            stream.set_buffer(BufRef{qa.k_idx_ln_buf, qa.k_idx_ln_off, 0}, 2);
            stream.set_buffer(BufRef{lc.pooled_buf, lc.pooled_off, 0}, 3);
            stream.set_bytes(&pool_p, sizeof(pool_p), 4);
            stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
          }
        }
      }
    }

    if (run_commit_stream) {
      if (async_commit) { if (stream.using_metal4()) stream.commit(); else stream.commit_signal_m3(); }
      else { stream.commit_and_wait(); rt.batch_res.clear_step(); }
      stream_guard.armed = false;
    }

    Qwen4BatchCommitOut out{};
    out.taps_mtl_buf = do_taps ? dst_taps.mtl_buf : 0ULL;
    out.taps_offset = do_taps ? dst_taps.offset : 0ULL;
    out.taps_is_f16 = f16; out.total_taps_rows = total_tap_rows;
    out.lane_taps_row_off.reserve(B);
    for (std::uint32_t b = 0u; b < B; ++b) out.lane_taps_row_off.push_back(lane_tap_off[b]);
    return out;
    } @catch (NSException* ex) {
      throw std::runtime_error(std::string("oxil_metal_qwen4_commit_batch_step NSException: ") +
          (ex.reason.UTF8String ? ex.reason.UTF8String : "unknown"));
    }
  }
}

}  // namespace oxil::metal
