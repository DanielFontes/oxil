#import "oxil_qwen4.hpp"
#import "oxil_qgemm.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace oxil::metal {

namespace {

thread_local OxilStageProf* g_stage_prof = nullptr;

int oxil_profile_stages_mode() noexcept {
  static const int mode = []() {
    const char* v = std::getenv("OXIL_PROFILE_STAGES");
    if (!v || !*v || v[0] == '0') return 0;
    return (v[0] == '2') ? 2 : 1;
  }();
  return mode;
}

const char* kProfNames[kProfCount] = {
    "embed", "ple", "hc_attn", "gdn_in", "gdn_rec", "gdn_out",
    "qsa_qkv", "qsa_attn", "qsa_out", "hc_mlp", "moe_route",
    "moe_gu_s", "moe_gu_b", "moe_dn_s", "moe_dn_b", "moe_comb",
    "final_hc", "lm_head",
};

struct Q4EmbedParams {
  std::uint32_t tok_ids[16];
  std::uint32_t L;
  std::uint32_t H;
  std::uint32_t HC;
  std::uint32_t bits;
  std::uint32_t gs;
  std::uint32_t is_f16;
  std::uint32_t pad0;
  std::uint32_t pad1;
};

const char* kQ4ArgmaxRowsSrc = R"(
#include <metal_stdlib>
using namespace metal;
struct ArgmaxRowParams { uint V; uint is_f16; };
inline float ld16(ushort v, bool f16) {
  return f16 ? float(as_type<half>(v)) : as_type<float>(uint32_t(v) << 16u);
}
kernel void oxil_q4_argmax_rows(
    const device ushort* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    constant ArgmaxRowParams& p [[buffer(2)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const device ushort* row = logits + size_t(tok) * size_t(p.V);
  const bool f16 = (p.is_f16 != 0u);
  float bv = -FLT_MAX;
  uint bi = 0xFFFFFFFFu;
  for (uint i = tid; i < p.V; i += 256u) {
    const float v = ld16(row[i], f16);
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  for (ushort d = 16; d >= 1; d >>= 1) {
    const float ov = simd_shuffle_down(bv, d);
    const uint oi = simd_shuffle_down(bi, d);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float sv[8];
  threadgroup uint si[8];
  if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? sv[lane] : -FLT_MAX;
    uint id = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
    for (ushort d = 4; d >= 1; d >>= 1) {
      const float ov = simd_shuffle_down(v, d);
      const uint oi = simd_shuffle_down(id, d);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0u) out_ids[tok] = id;
  }
}
)";

}  // namespace

void oxil_stage_prof_mark(OxilCommandStream& s, OxilProfStage st, int min_mode) {
  if (!g_stage_prof || g_stage_prof->mode < min_mode) return;
  s.commit_and_wait();
  g_stage_prof->ms[st] += s.last_gpu_ms();
  g_stage_prof->calls[st] += 1u;
  s.begin();
}

bool oxil_metal_qwen4_selftest() {
  try {
    @autoreleasepool {
      @try {
        if (!OxilContext::instance().device()) return false;
        for (bool f16 : {false, true}) {
          if (!get_q4_hc_pso("oxil_q4_embed_tile", f16)) return false;
          if (!get_q4_hc_pso("oxil_q4_hc_inject_norm", f16)) return false;
          if (!get_q4_hc_pso("oxil_q4_hc_inject_only", f16)) return false;
          if (!get_q4_hc_pso("oxil_q4_hc_down_silu_inject", f16)) return false;
          if (!get_q4_hc_pso("oxil_q4_hc_mix_streams", f16)) return false;
          if (!get_q4_hc_pso("oxil_q4_ple_gate_norm", f16)) return false;
          if (!get_q4_hc_pso("oxil_q4_ple_conv_add", f16)) return false;
          if (!get_q4_hc_pso("oxil_q4_ple_commit_state", f16)) return false;
          if (!get_q4_hc_pso("oxil_q4_copy_col_slice", f16)) return false;
          if (!get_q4_hc_fused_pso("oxil_q4_hc_norm_down_l12", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_hc_fused_pso("oxil_q4_hc_up_mix_l12", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_hc_fused_pso("oxil_q4_hc_down_splitk_mma", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_hc_fused_pso("oxil_q4_hc_reduce_silu_mma", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_hc_fused_pso("oxil_q4_hc_up_mix_mma", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_prep", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_prep_d128", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_verify", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_verify_l8", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_norm_gate", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_norm_gate_d128", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_commit_state", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_commit_conv", f16)) return false;
          if (!get_q4_qsa_prep_pso("oxil_q4_qsa_prep_scatter", f16)) return false;
          if (!get_q4_qsa_prep_pso("oxil_q4_qsa_gate", f16)) return false;
          if (!get_q4_qsa_prep_pso("oxil_q4_qsa_pool_step", f16)) return false;
          if (!get_q4_qsa_prep_pso("oxil_q4_qsa_compact_alt", f16)) return false;
          if (!get_q4_qsa_select_pso("oxil_q4_qsa_score_blocks", f16)) return false;
          if (!get_q4_qsa_select_pso("oxil_q4_qsa_score_pages", f16)) return false;
          if (!get_q4_qsa_select_pso("oxil_q4_qsa_score_cand", f16)) return false;
          if (!get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", f16)) return false;
          if (!get_q4_qsa_attn_pso("oxil_q4_qsa_attn_tq4_p1", f16)) return false;
          if (!get_q4_qsa_attn_pso("oxil_q4_qsa_attn_dense_gqa8_p1", f16)) return false;
          if (!get_q4_qsa_attn_pso("oxil_q4_qsa_attn_dense_p1", f16)) return false;
          if (!get_q4_qsa_attn_pso("oxil_q4_qsa_attn_p2", f16)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_route_pack", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_route_pack_256", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_gu_small", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_gu_big", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_down_small", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_down_big", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_down_combine_l1", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_combine", f16, 4u, 64u, 4u, 64u)) return false;
        }
        if (!oxil_metal_fitq_selftest()) return false;
        OxilContext::instance().flush_binary_archive();
        return true;
      } @catch (...) {
        return false;
      }
    }
  } catch (...) {
    return false;
  }
}

Qwen4StepOut oxil_metal_qwen4_forward_step(
    const Qwen4PlanDesc& plan,
    rust::Slice<const Qwen4LayerCacheDesc> caches,
    rust::Slice<const std::uint32_t> tok_ids,
    std::uint32_t trunk_len,
    std::uint32_t fork_idx,
    std::uint64_t ple_emb_buf,
    std::uint64_t ple_emb_off,
    bool ple_emb_is_f16,
    rust::Slice<const std::uint32_t> tap_layers,
    std::uint32_t tap_mode,
    std::uint64_t logits_out_buf,
    std::uint64_t logits_out_off,
    std::uint64_t oracle_out_buf,
    std::uint64_t oracle_out_off,
    std::uint64_t hidden_out_buf,
    std::uint64_t hidden_out_off,
    bool in_place_commit,
    bool prefer_metal4) {
  const std::uint32_t n_layers = static_cast<std::uint32_t>(plan.layers.size());
  const std::uint32_t L = static_cast<std::uint32_t>(tok_ids.size());
  if (n_layers == 0 || caches.size() != n_layers || L == 0 || L > 16u ||
      trunk_len == 0 || trunk_len > L || (trunk_len < L && fork_idx >= trunk_len) ||
      (in_place_commit && trunk_len < L) ||
      plan.hc_count == 0 || plan.hc_count > 8u ||
      plan.final_hc.hc_lowrank + plan.hc_count > 1024u) {
    throw std::invalid_argument("oxil_metal_qwen4_forward_step invalid layer/batch/tree dimensions");
  }

  @autoreleasepool {
    @try {
    auto& rt = qwen4_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.wait_commit();

    const std::uint32_t H = plan.hidden_size;
    const std::uint32_t HC = plan.hc_count;
    const std::uint32_t V = plan.vocab_size;
    const bool f16 = plan.act_is_f16;
    const std::uint32_t total_taps = static_cast<std::uint32_t>(tap_layers.size());

    auto parts_out = [](const rust::Vec<DFlashLinearDesc>& ps) -> std::uint32_t {
      std::uint32_t s = 0u;
      for (const auto& p : ps) s += p.out_features;
      return s;
    };
    std::uint32_t max_qsa_blks = 4096u;
    std::uint32_t max_gdn_hv = 32u, max_gdn_cd = 8192u, max_gdn_fs = 12352u;
    std::uint32_t max_ni = 512u, max_sh_ni = 512u, max_topk = 8u;
    std::uint32_t max_nq = 16u, max_hd = 256u, max_k = HC * H;
    std::uint32_t n_gdn = 0u;
    bool has_fitq = false, has_fitq_moe = false;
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
    for (std::uint32_t li = 0; li < n_layers; ++li) {
      const auto& ly = plan.layers[li];
      const auto& lc = caches[li];
      scan_parts(ly.attn_hc.down_proj); scan_lin(ly.attn_hc.up_proj);
      scan_parts(ly.mlp_hc.down_proj); scan_lin(ly.mlp_hc.up_proj);
      if (ly.moe.top_k == 0u || ly.moe.top_k > 8u || ly.moe.num_experts < ly.moe.top_k ||
          ly.moe.num_experts > 512u) {
        throw std::invalid_argument("oxil_metal_qwen4_forward_step MoE geometry out of bounds");
      }
      if (ly.attn_hc.hc_lowrank + HC > 1024u || ly.mlp_hc.hc_lowrank + HC > 1024u) {
        throw std::invalid_argument("oxil_metal_qwen4_forward_step HC lowrank exceeds 1024");
      }
      if (ly.ple.present) {
        if (ly.ple.state_len > 16u) {
          throw std::invalid_argument("oxil_metal_qwen4_forward_step PLE state_len > 16");
        }
        scan_parts(ly.ple.kv_proj);
        if (!ly.ple.kv_proj.empty()) {
          max_k = std::max(max_k, ly.ple.kv_proj[0].in_features);
          max_k = std::max(max_k, parts_out(ly.ple.kv_proj));
        }
      }
      max_ni = std::max(max_ni, ly.moe.intermediate_size);
      max_sh_ni = std::max(max_sh_ni, ly.moe.sh_gate_up.out_features / 2u);
      max_topk = std::max(max_topk, ly.moe.top_k);
      scan_lin(ly.moe.router);
      if (!ly.moe.has_packed_sg) scan_lin(ly.moe.sh_gate);
      scan_lin(ly.moe.sh_gate_up);
      scan_lin(ly.moe.sh_down);
      if (ly.moe.rt_gate_up.kind == 2u || ly.moe.rt_down.kind == 2u) {
        has_fitq = true;
        has_fitq_moe = true;
      }
      if (ly.is_full_attn) {
        if (ly.qsa.idx_heads > 8u || ly.qsa.idx_dim != 128u || ly.qsa.compress_ratio != 4u ||
            ly.qsa.head_dim == 0u || ly.qsa.head_dim > 256u || ly.qsa.block_topk == 0u ||
            ly.qsa.block_topk > 512u || lc.quest_page_topk > 1024u || lc.raw_tail_len >= 4u ||
            lc.kv_offset + L > lc.kv_cap ||
            (lc.kv_is_tq4 && (ly.qsa.head_dim != 256u || ly.qsa.num_heads != ly.qsa.num_kv_heads * 8u))) {
          throw std::invalid_argument("oxil_metal_qwen4_forward_step QSA/Quest bounds exceeded");
        }
        scan_parts(ly.qsa.qkv_idx_proj);
        scan_lin(ly.qsa.o_proj);
        max_nq = std::max(max_nq, ly.qsa.num_heads);
        max_hd = std::max(max_hd, ly.qsa.head_dim);
        max_k = std::max(max_k, parts_out(ly.qsa.qkv_idx_proj));
        max_qsa_blks = std::max(max_qsa_blks, lc.pooled_blocks + 16u);
      } else {
        if (ly.gdn.head_dim != 128u) {
          throw std::invalid_argument("oxil_metal_qwen4_forward_step GDN head_dim != 128");
        }
        scan_parts(ly.gdn.in_proj_all);
        scan_lin(ly.gdn.out_proj);
        n_gdn++;
        max_gdn_hv = std::max(max_gdn_hv, ly.gdn.num_v_heads);
        const std::uint32_t cd = (2u * ly.gdn.num_k_heads + ly.gdn.num_v_heads) * ly.gdn.head_dim;
        max_gdn_cd = std::max(max_gdn_cd, cd);
        max_gdn_fs = std::max(max_gdn_fs, parts_out(ly.gdn.in_proj_all));
        max_k = std::max(max_k, ly.gdn.out_proj.in_features);
      }
    }

    const std::uint64_t gdn_snap_each =
        static_cast<std::uint64_t>(L) * (max_gdn_fs + max_gdn_cd + max_gdn_hv * 3u) * 2ULL + 4096ULL;
    const std::uint64_t qsa_scores_bytes = static_cast<std::uint64_t>(L) * max_qsa_blks * 4ULL;
    const std::uint64_t dense_lm_bytes =
        (logits_out_buf == 0ULL && !(plan.lm_head.kind == 1u && plan.lm_head.bits > 0u))
            ? static_cast<std::uint64_t>(L) * V * 2ULL
            : 0ULL;
    const std::uint64_t max_p = static_cast<std::uint64_t>(L) * max_topk;
    const std::uint64_t fitq_xrot_bytes = has_fitq
        ? std::max(static_cast<std::uint64_t>(L) * std::max<std::uint64_t>(max_k, HC * H),
                   max_p * H) * 2ULL
        : 0ULL;
    const std::uint64_t fitq_part_bytes = has_fitq
        ? std::max<std::uint64_t>(256ULL, static_cast<std::uint64_t>(L) * max_fitq_partial * 4ULL)
        : 0ULL;
    const std::uint64_t fitq_moe_bytes = has_fitq_moe
        ? (max_p * max_ni * 2ULL + max_p * H * 4ULL
           + static_cast<std::uint64_t>(L) * (3ULL * max_sh_ni + H) * 2ULL + 65536ULL)
        : 0ULL;
    const std::uint64_t lm_tile_bytes =
        static_cast<std::uint64_t>(L) * static_cast<std::uint64_t>((V + 15u) / 16u) * 8ULL;
    const std::uint64_t priv_need =
        static_cast<std::uint64_t>(n_gdn) * gdn_snap_each
        + qsa_scores_bytes
        + dense_lm_bytes
        + lm_tile_bytes
        + fitq_xrot_bytes + fitq_part_bytes + fitq_moe_bytes
        + static_cast<std::uint64_t>(max_gdn_hv) * 128ULL * 128ULL * 4ULL
        + 24ULL * 1024ULL * 1024ULL;
    OxilArena& arena = rt.ensure_arena(priv_need, 64ULL * 1024ULL);
    rt.ensure_plan_pinned(plan);

    const BufRef argmax_shared = arena.shared_ref(0ULL, 128ULL);
    const BufRef hyper_a = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * H * 2ULL);
    const BufRef hyper_b = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * H * 2ULL);

    Qwen4ScratchRefs sc{};
    sc.hc_normed = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * H * 2ULL);
    sc.hc_raw_down = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 1024ULL * 2ULL);
    sc.hc_mix = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 1024ULL * 2ULL);
    sc.hc_up = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * H * 2ULL);
    sc.hc_parts = arena.alloc_scratch(16ULL * 8ULL * 260ULL * 4ULL);
    sc.inj_a = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * 2ULL);
    sc.inj_b = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * 2ULL);
    sc.mixed_in = arena.alloc_scratch(static_cast<std::uint64_t>(L) * H * 2ULL);
    sc.branch_out = arena.alloc_scratch(static_cast<std::uint64_t>(L) * H * 2ULL);
    sc.mlp_out = arena.alloc_scratch(static_cast<std::uint64_t>(L) * H * 2ULL);
    sc.ple_kv = arena.alloc_scratch(static_cast<std::uint64_t>(L) * (HC + 1u) * H * 2ULL);
    sc.ple_gated = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * H * 2ULL);
    sc.ple_normed = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * H * 2ULL);
    sc.gdn_state_tmp = arena.alloc_scratch(static_cast<std::uint64_t>(max_gdn_hv) * 128ULL * 128ULL * 4ULL);
    sc.gdn_conv_tmp = arena.alloc_scratch(3ULL * max_gdn_cd * 2ULL);
    sc.gdn_q = arena.alloc_scratch(static_cast<std::uint64_t>(L) * max_gdn_hv * 128ULL * 2ULL);
    sc.gdn_out = arena.alloc_scratch(static_cast<std::uint64_t>(L) * max_gdn_hv * 128ULL * 2ULL);
    sc.gdn_gated = arena.alloc_scratch(static_cast<std::uint64_t>(L) * max_gdn_hv * 128ULL * 2ULL);
    sc.qsa_fused = arena.alloc_scratch(static_cast<std::uint64_t>(L) * max_k * 2ULL);
    sc.qsa_q = arena.alloc_scratch(static_cast<std::uint64_t>(max_nq) * L * max_hd * 2ULL);
    sc.qsa_q_idx = arena.alloc_scratch(8ULL * L * 128ULL * 2ULL);
    sc.qsa_attn = arena.alloc_scratch(static_cast<std::uint64_t>(max_nq) * L * max_hd * 2ULL);
    sc.qsa_gated = arena.alloc_scratch(static_cast<std::uint64_t>(L) * max_nq * max_hd * 2ULL);
    sc.qsa_part_o = arena.alloc_scratch(static_cast<std::uint64_t>(max_nq) * L * 8ULL * max_hd * 4ULL);
    sc.qsa_part_m = arena.alloc_scratch(static_cast<std::uint64_t>(max_nq) * L * 8ULL * 4ULL);
    sc.qsa_part_l = arena.alloc_scratch(static_cast<std::uint64_t>(max_nq) * L * 8ULL * 4ULL);
    sc.qsa_scores = arena.alloc_scratch(qsa_scores_bytes);
    sc.qsa_page_ids = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 1024ULL * 4ULL);
    sc.qsa_top_blks = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 512ULL * 4ULL);
    sc.moe_rlogits = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 520ULL * 2ULL);
    sc.moe_sh_in = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 16ULL * 2ULL);
    sc.moe_sh_out = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 16ULL * 2ULL);
    sc.moe_slot_info = arena.alloc_scratch(512ULL * 4ULL);
    sc.moe_slot_w = arena.alloc_scratch(128ULL * 4ULL);
    sc.moe_meta_s = arena.alloc_scratch(129ULL * 3ULL * 4ULL);
    sc.moe_meta_b = arena.alloc_scratch(48ULL * 3ULL * 4ULL);
    sc.moe_indirect = arena.alloc_scratch(12ULL * 4ULL);
    sc.moe_act = arena.alloc_scratch(144ULL * max_ni * 2ULL);
    sc.moe_slots = arena.alloc_scratch(144ULL * H * 2ULL);
    sc.x_mma = arena.alloc_scratch(16ULL * std::max<std::uint64_t>(max_k, HC * H) * 2ULL);
    sc.x_unscale = arena.alloc_scratch(64ULL);
    sc.concat_tmp = arena.alloc_scratch(static_cast<std::uint64_t>(L) * std::max<std::uint64_t>(max_gdn_fs, max_k) * 2ULL + 4096ULL);
    sc.taps_out = arena.alloc_scratch(std::max<std::uint64_t>(1ULL, static_cast<std::uint64_t>(L) * total_taps * H * 2ULL));
    const BufRef taps_kept = arena.alloc_scratch(std::max<std::uint64_t>(1ULL, static_cast<std::uint64_t>(L) * total_taps * H * 2ULL));
    sc.oracle_ref = (oracle_out_buf != 0ULL) ? BufRef{oracle_out_buf, oracle_out_off, 0} : argmax_shared;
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
      sc.fitq_moe_sh_gu = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 2ULL * max_sh_ni * 2ULL);
      sc.fitq_moe_sh_act = arena.alloc_scratch(static_cast<std::uint64_t>(L) * max_sh_ni * 2ULL);
      sc.fitq_moe_sh_out = arena.alloc_scratch(static_cast<std::uint64_t>(L) * H * 2ULL);
      sc.fitq_moe_sh_gate = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 4ULL);
    }

    rt.snap.gen = 0ULL;
    rt.snap.L = L;
    rt.snap.total_taps = total_taps;
    rt.snap.H = H;
    rt.snap.act_is_f16 = f16;
    rt.snap.has_ple = false;
    rt.snap.ple_normed = sc.ple_normed;
    rt.snap.taps_out = sc.taps_out;
    rt.snap.taps_kept = taps_kept;
    rt.snap.gdn.clear();
    rt.snap.gdn.resize(n_layers);
    rt.snap.qsa_raw_k_idx.clear();
    rt.snap.qsa_raw_k_idx.resize(n_layers);

    for (std::uint32_t li = 0; li < n_layers; ++li) {
      const auto& ly = plan.layers[li];
      if (!ly.is_full_attn) {
        auto& gs = rt.snap.gdn[li];
        gs.k = arena.alloc_scratch(static_cast<std::uint64_t>(L) * ly.gdn.num_k_heads * ly.gdn.head_dim * 2ULL);
        gs.v = arena.alloc_scratch(static_cast<std::uint64_t>(L) * ly.gdn.num_v_heads * ly.gdn.head_dim * 2ULL);
        gs.g = arena.alloc_scratch(static_cast<std::uint64_t>(L) * ly.gdn.num_v_heads * 4ULL);
        gs.beta = arena.alloc_scratch(static_cast<std::uint64_t>(L) * ly.gdn.num_v_heads * 2ULL);
        gs.fused = arena.alloc_scratch(static_cast<std::uint64_t>(L) * parts_out(ly.gdn.in_proj_all) * 2ULL);
      } else {
        rt.snap.qsa_raw_k_idx[li] = arena.alloc_scratch(static_cast<std::uint64_t>(L) * ly.qsa.idx_dim * 2ULL);
      }
    }

    OxilCommandStream& kick_ref = rt.ensure_kick(prefer_metal4);
    OxilCommandStream& body_ref = rt.ensure_body(prefer_metal4);
    const bool both_m4 = kick_ref.using_metal4() && body_ref.using_metal4();
    const int prof_mode = oxil_profile_stages_mode();
    static std::uint64_t s_prof_step = 0;
    const std::uint64_t prof_step_idx = (prof_mode > 0) ? (s_prof_step++) : 0ULL;
    const bool prof_split = (prof_mode > 0 && !both_m4 && (prof_step_idx % 4ULL) == 3ULL);
    const std::uint32_t kick_end = (n_layers >= 8u && !prof_split) ? 4u : 0u;
    OxilCommandStream& kick_stream = both_m4 ? kick_ref : rt.ensure_kick(false);
    OxilCommandStream& body_stream = both_m4 ? body_ref : rt.ensure_body(false);
    OxilStageProf stage_prof{};
    stage_prof.mode = prof_split ? prof_mode : 0;
    struct ProfScope {
      explicit ProfScope(OxilStageProf* p) { g_stage_prof = p; }
      ~ProfScope() { g_stage_prof = nullptr; }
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
      rt.attach_transient_residency(
          kick_stream, &body_stream, caches, ple_emb_buf, logits_out_buf, oracle_out_buf, hidden_out_buf);
    } else {
      body_stream.begin();
      rt.attach_transient_residency(
          body_stream, nullptr, caches, ple_emb_buf, logits_out_buf, oracle_out_buf, hidden_out_buf);
    }
    OxilCommandStream* cur_s = (kick_end > 0u) ? &kick_stream : &body_stream;

    // 1. Embed `tok_ids[0..L)` and tile across `HC` streams -> `hyper_a`.
    if (plan.embed_tokens.kind >= 4u) {
      encode_q4_fitq_embed(*cur_s, plan.embed_tokens, tok_ids.data(), L, H, HC, hyper_a, f16);
      cur_s->barrier();
    } else {
      Q4EmbedParams ep{};
      for (std::uint32_t i = 0; i < L; ++i) ep.tok_ids[i] = tok_ids[i];
      ep.L = L; ep.H = H; ep.HC = HC;
      ep.bits = plan.embed_tokens.bits;
      ep.gs = plan.embed_tokens.group_size;
      ep.is_f16 = plan.embed_tokens.is_f16 ? 1u : 0u;
      cur_s->set_pipeline(get_q4_hc_pso("oxil_q4_embed_tile", f16));
      cur_s->set_buffer(BufRef{plan.embed_tokens.w_buf, plan.embed_tokens.w_off, 0}, 0);
      cur_s->set_buffer(BufRef{plan.embed_tokens.s_buf, plan.embed_tokens.s_off, 0}, 1);
      cur_s->set_buffer(BufRef{plan.embed_tokens.b_buf, plan.embed_tokens.b_off, 0}, 2);
      cur_s->set_buffer(hyper_a, 3);
      cur_s->set_bytes(&ep, sizeof(ep), 4);
      cur_s->dispatch(MTLSizeMake(1, L, 1), MTLSizeMake(256, 1, 1));
      cur_s->barrier();
    }
    oxil_stage_prof_mark(*cur_s, kProfEmbed);

    auto find_tap_slot = [&](std::uint32_t target_layer) -> std::int32_t {
      for (std::uint32_t i = 0; i < total_taps; ++i) {
        if (tap_layers[i] == target_layer) return static_cast<std::int32_t>(i);
      }
      return -1;
    };

    BufRef cur_hyper = hyper_a;
    BufRef alt_hyper = hyper_b;
    bool has_pending = false;

    for (std::uint32_t li = 0; li < n_layers; ++li) {
      if (kick_end > 0u && li == kick_end) {
        kick_stream.commit();
        cur_s = &body_stream;
      }
      const auto& ly = plan.layers[li];
      const auto& lc = caches[li];
      const std::uint32_t prev_cap = (oracle_out_buf != 0ULL && li > 0u) ? (li - 1u) : 0xFFFFFFFFu;
      bool cap_done = false;

      if (ly.ple.present && ple_emb_buf != 0ULL) {
        rt.snap.has_ple = true;
        if (has_pending) cap_done = true;
        encode_q4_ple_block(
            *cur_s, arena, plan, ly, lc, sc, cur_hyper, alt_hyper, has_pending,
            L, trunk_len, fork_idx, ple_emb_buf, ple_emb_off, ple_emb_is_f16,
            prev_cap, in_place_commit);
        oxil_stage_prof_mark(*cur_s, kProfPle);
      }

      const std::int32_t tap_slot = (li > 0u) ? find_tap_slot(li - 1u) : -1;
      encode_q4_hc_block(
          *cur_s, arena, ly.attn_hc, sc, cur_hyper,
          has_pending ? &sc.mlp_out : nullptr, has_pending ? &sc.inj_b : nullptr,
          alt_hyper, sc.inj_a, L, H, HC, plan.rms_norm_eps,
          f16, true, tap_slot, total_taps, tap_mode, cap_done ? 0xFFFFFFFFu : prev_cap);
      oxil_stage_prof_mark(*cur_s, kProfHcAttn);
      std::swap(cur_hyper, alt_hyper);

      if (!ly.is_full_attn) {
        encode_q4_gdn_branch(
            *cur_s, arena, plan, ly, lc, rt.snap.gdn[li], sc, L, trunk_len, fork_idx, in_place_commit);
      } else {
        encode_q4_qsa_branch(
            *cur_s, arena, plan, ly, lc, rt.snap.qsa_raw_k_idx[li], sc, L, trunk_len, fork_idx, in_place_commit);
      }

      encode_q4_hc_block(
          *cur_s, arena, ly.mlp_hc, sc, cur_hyper, &sc.branch_out, &sc.inj_a,
          alt_hyper, sc.inj_b, L, H, HC, plan.rms_norm_eps,
          f16, true, -1, total_taps, tap_mode, 0xFFFFFFFFu);
      oxil_stage_prof_mark(*cur_s, kProfHcMlp);
      std::swap(cur_hyper, alt_hyper);

      encode_q4_moe_block(*cur_s, arena, plan, ly, sc, L);
      has_pending = true;
    }

    // 3. Final Hyper-Connection mixer (folds last layer's pending MLP inject!).
    const std::int32_t last_tap = find_tap_slot(n_layers - 1u);
    const std::uint32_t last_cap = (oracle_out_buf != 0ULL) ? (n_layers - 1u) : 0xFFFFFFFFu;
    const BufRef final_hyper_dst =
        (hidden_out_buf != 0ULL) ? BufRef{hidden_out_buf, hidden_out_off, 0} : alt_hyper;
    const bool emit_final_hyper = (hidden_out_buf != 0ULL) || (last_tap >= 0 && tap_mode == 1u);
    encode_q4_hc_block(
        *cur_s, arena, plan.final_hc, sc, cur_hyper,
        has_pending ? &sc.mlp_out : nullptr, has_pending ? &sc.inj_b : nullptr,
        final_hyper_dst, sc.inj_a, L, H, HC, plan.rms_norm_eps,
        f16, emit_final_hyper, last_tap, total_taps, tap_mode, last_cap);
    oxil_stage_prof_mark(*cur_s, kProfFinalHc);

    // 4. Fused lm_head + tile-argmax (32 B shared!) OR full logits when requested.
    const std::uint32_t lm_flags = (f16 ? 1u : 0u) | (plan.lm_head.is_f16 ? 2u : 0u) | (f16 ? 4u : 0u);
    const bool wrote_argmax = !(in_place_commit && logits_out_buf != 0ULL);
    if (logits_out_buf == 0ULL && plan.lm_head.kind == 1u && plan.lm_head.bits > 0u) {
      encode_lm_head_argmax(
          *cur_s, arena, sc.mixed_in,
          BufRef{plan.lm_head.w_buf, plan.lm_head.w_off, 0},
          BufRef{plan.lm_head.s_buf, plan.lm_head.s_off, 0},
          BufRef{plan.lm_head.b_buf, plan.lm_head.b_off, 0},
          L, V, H, plan.lm_head.bits, plan.lm_head.group_size, argmax_shared, lm_flags);
    } else {
      const BufRef lg_dst = (logits_out_buf != 0ULL)
          ? BufRef{logits_out_buf, logits_out_off, 0}
          : arena.alloc_scratch(static_cast<std::uint64_t>(L) * V * 2ULL);
      encode_q4_linear(*cur_s, arena, plan.lm_head, sc.mixed_in, lg_dst, L, sc, f16, f16);
      if (wrote_argmax) {
        cur_s->barrier();
        struct { std::uint32_t V; std::uint32_t is_f16; } ap{V, f16 ? 1u : 0u};
        id<MTLComputePipelineState> apso = OxilContext::instance().get_pipeline(
            "oxil_q4_argmax_rows_v2", kQ4ArgmaxRowsSrc, "oxil_q4_argmax_rows", 31u);
        cur_s->set_pipeline(apso);
        cur_s->set_buffer(lg_dst, 0);
        cur_s->set_buffer(argmax_shared, 1);
        cur_s->set_bytes(&ap, sizeof(ap), 2);
        cur_s->dispatch(MTLSizeMake(L, 1, 1), MTLSizeMake(256, 1, 1));
      }
    }

    if (kick_end > 0u) {
      body_stream.wait_for(kick_stream);
    }
    body_stream.commit_and_wait();
    if (kick_end > 0u) {
      kick_stream.wait_and_check_committed();
    }
    stream_guard.armed = false;
    if (prof_split) {
      stage_prof.ms[kProfLmHead] += body_stream.last_gpu_ms();
      stage_prof.calls[kProfLmHead] += 1u;
      double sum_ms = 0.0;
      for (std::uint32_t i = 0; i < kProfCount; ++i) sum_ms += stage_prof.ms[i];
      std::fprintf(stderr, "[oxil-prof] L=%u SPLIT(m=%d) sum=%.2fms |", L, prof_mode, sum_ms);
      for (std::uint32_t i = 0; i < kProfCount; ++i) {
        if (stage_prof.calls[i] > 0u) {
          std::fprintf(stderr, " %s=%.2f(%.1f%%)", kProfNames[i], stage_prof.ms[i],
                       sum_ms > 0.0 ? (100.0 * stage_prof.ms[i] / sum_ms) : 0.0);
        }
      }
      std::fprintf(stderr, "\n");
    } else if (prof_mode > 0 && !both_m4) {
      const double km = (kick_end > 0u) ? kick_stream.last_gpu_ms() : 0.0;
      const double bm = body_stream.last_gpu_ms();
      std::fprintf(stderr, "[oxil-prof] L=%u UNSPLIT gpu=%.2fms (kick=%.2f body=%.2f)\n",
                   L, km + bm, km, bm);
    }

    if (!in_place_commit) {
      rt.snap.gen = rt.next_snap_gen++;
    }

    Qwen4StepOut out;
    if (wrote_argmax) {
      out.argmax_tokens.reserve(L);
      const auto* ids_p = static_cast<const std::uint32_t*>(arena.shared_ptr(0ULL));
      for (std::uint32_t i = 0; i < L; ++i) out.argmax_tokens.push_back(ids_p[i]);
    }
    out.taps_mtl_buf = (total_taps > 0u) ? sc.taps_out.mtl_buf : 0ULL;
    out.taps_offset = (total_taps > 0u) ? sc.taps_out.offset : 0ULL;
    out.taps_is_f16 = f16;
    out.snap_gen = rt.snap.gen;
    return out;
    } @catch (NSException* ex) {
      throw std::runtime_error(
          std::string("oxil_metal_qwen4_forward_step NSException: ") +
          (ex.reason.UTF8String ? ex.reason.UTF8String : "unknown"));
    }
  }
}

}  // namespace oxil::metal
