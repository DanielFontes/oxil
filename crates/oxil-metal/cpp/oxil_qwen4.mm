#import "oxil_qwen4.hpp"
#import "oxil_qwen4_batch_spec.hpp"
#import "oxil_qgemm.hpp"
#import "oxil_qgemm_a9_reg.hpp"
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
  std::uint32_t tok_ids[32];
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

int oxil_stage_prof_mode() noexcept {
  return oxil_profile_stages_mode();
}

void oxil_stage_prof_set(OxilStageProf* prof) noexcept {
  g_stage_prof = prof;
}

void oxil_stage_prof_dump(const OxilStageProf& prof, std::uint32_t L, int mode) {
  double sum_ms = 0.0;
  for (std::uint32_t i = 0; i < kProfCount; ++i) sum_ms += prof.ms[i];
  std::fprintf(stderr, "[oxil-prof] L=%u SPLIT(m=%d) sum=%.2fms |", L, mode, sum_ms);
  for (std::uint32_t i = 0; i < kProfCount; ++i) {
    if (prof.calls[i] > 0u) {
      std::fprintf(stderr, " %s=%.2f(%.1f%%)", kProfNames[i], prof.ms[i],
                   sum_ms > 0.0 ? (100.0 * prof.ms[i] / sum_ms) : 0.0);
    }
  }
  std::fprintf(stderr, "\n");
}

void encode_q4_embed_tokens(
    OxilCommandStream& stream,
    const Qwen4PlanDesc& plan,
    const std::uint32_t* tok_ids,
    std::uint32_t L,
    const BufRef& hyper_out) {
  const std::uint32_t H = plan.hidden_size;
  const std::uint32_t HC = plan.hc_count;
  const bool f16 = plan.act_is_f16;
  if (plan.embed_tokens.kind >= 4u) {
    encode_q4_fitq_embed(stream, plan.embed_tokens, tok_ids, L, H, HC, hyper_out, f16);
    stream.barrier();
    return;
  }
  Q4EmbedParams ep{};
  for (std::uint32_t i = 0; i < L; ++i) {
    if (tok_ids[i] >= plan.vocab_size) {
      throw std::invalid_argument("oxil-metal: embed token id out of vocab_size bounds");
    }
    ep.tok_ids[i] = tok_ids[i];
  }
  ep.L = L; ep.H = H; ep.HC = HC;
  ep.bits = plan.embed_tokens.bits;
  ep.gs = plan.embed_tokens.group_size;
  ep.is_f16 = plan.embed_tokens.is_f16 ? 1u : 0u;
  stream.set_pipeline(get_q4_hc_pso("oxil_q4_embed_tile", f16));
  stream.set_buffer(BufRef{plan.embed_tokens.w_buf, plan.embed_tokens.w_off, 0}, 0);
  stream.set_buffer(BufRef{plan.embed_tokens.s_buf, plan.embed_tokens.s_off, 0}, 1);
  stream.set_buffer(BufRef{plan.embed_tokens.b_buf, plan.embed_tokens.b_off, 0}, 2);
  stream.set_buffer(hyper_out, 3);
  stream.set_bytes(&ep, sizeof(ep), 4);
  stream.dispatch(MTLSizeMake(1, L, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
}

void encode_q4_lm_head_for_gpu_sample(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L,
    const BufRef& logits_dst) {
  const bool f16 = plan.act_is_f16;
  encode_q4_linear(stream, arena, plan.lm_head, sc.mixed_in, logits_dst, L, sc, f16, f16);
}

void encode_q4_lm_head_and_argmax(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L,
    std::uint64_t logits_out_buf,
    std::uint64_t logits_out_off,
    const BufRef& argmax_shared,
    bool compute_argmax) {
  const std::uint32_t H = plan.hidden_size;
  const std::uint32_t V = plan.vocab_size;
  const bool f16 = plan.act_is_f16;
  const std::uint32_t lm_flags = (f16 ? 1u : 0u) | (plan.lm_head.is_f16 ? 2u : 0u) | (f16 ? 4u : 0u);
  if (logits_out_buf == 0ULL && plan.lm_head.kind == 1u && plan.lm_head.bits > 0u) {
    const bool t16_lm = qgemm_wants_a9_table16(L) &&
        qgemm_a9_reg_eligible(L, H, plan.lm_head.bits, plan.lm_head.group_size, plan.lm_head.w_off);
    if (t16_lm) {
      encode_table16_x(stream, sc.mixed_in, sc.x_mma, sc.x_unscale, L, H, f16);
      stream.barrier();
    }
    encode_lm_head_argmax(
        stream, arena, sc.mixed_in,
        BufRef{plan.lm_head.w_buf, plan.lm_head.w_off, 0},
        BufRef{plan.lm_head.s_buf, plan.lm_head.s_off, 0},
        BufRef{plan.lm_head.b_buf, plan.lm_head.b_off, 0},
        L, V, H, plan.lm_head.bits, plan.lm_head.group_size, argmax_shared, lm_flags,
        t16_lm ? &sc.x_mma : nullptr, t16_lm ? &sc.x_unscale : nullptr);
    return;
  }
  const BufRef lg_dst = (logits_out_buf != 0ULL)
      ? BufRef{logits_out_buf, logits_out_off, 0}
      : arena.alloc_scratch(static_cast<std::uint64_t>(L) * V * 2ULL);
  encode_q4_linear(stream, arena, plan.lm_head, sc.mixed_in, lg_dst, L, sc, f16, f16);
  if (compute_argmax) {
    stream.barrier();
    struct { std::uint32_t V; std::uint32_t is_f16; } ap{V, f16 ? 1u : 0u};
    id<MTLComputePipelineState> apso = OxilContext::instance().get_pipeline(
        "oxil_q4_argmax_rows_v2", kQ4ArgmaxRowsSrc, "oxil_q4_argmax_rows", 31u);
    stream.set_pipeline(apso);
    stream.set_buffer(lg_dst, 0);
    stream.set_buffer(argmax_shared, 1);
    stream.set_bytes(&ap, sizeof(ap), 2);
    stream.dispatch(MTLSizeMake(L, 1, 1), MTLSizeMake(256, 1, 1));
  }
}

Qwen4TreeMeta build_qwen4_tree_meta(rust::Slice<const std::int8_t> parents) {
  const std::uint32_t L = static_cast<std::uint32_t>(parents.size());
  if (L == 0u || L > 16u || parents[0] != -1) {
    throw std::invalid_argument("oxil_metal_qwen4_forward_step invalid tree parent root");
  }
  Qwen4TreeMeta m{};
  m.L = L;
  std::uint8_t depth[16] = {};
  std::uint16_t mask[16] = {};
  std::uint8_t load_s[16], save_s[16], rem_ch[16] = {};
  std::int8_t slot_of[16];
  bool slot_busy[4] = {};
  std::fill(std::begin(load_s), std::end(load_s), std::uint8_t{0xFFu});
  std::fill(std::begin(save_s), std::end(save_s), std::uint8_t{0xFFu});
  std::fill(std::begin(slot_of), std::end(slot_of), std::int8_t{-1});

  mask[0] = 1u;
  for (std::uint32_t i = 1u; i < L; ++i) {
    const std::int8_t p = parents[i];
    if (p < 0 || static_cast<std::uint32_t>(p) >= i) {
      throw std::invalid_argument("oxil_metal_qwen4_forward_step parent must satisfy 0 <= p < i");
    }
    const std::uint32_t pu = static_cast<std::uint32_t>(p);
    if (pu != i - 1u) m.is_tree = true;
    depth[i] = static_cast<std::uint8_t>(depth[pu] + 1u);
    mask[i] = static_cast<std::uint16_t>(mask[pu] | (1u << i));
    ++rem_ch[pu];
  }
  for (std::uint32_t i = 0u; i < L; ++i) {
    if (i > 0u) {
      const std::uint32_t pu = static_cast<std::uint32_t>(parents[i]);
      if (pu != i - 1u) {
        if (slot_of[pu] < 0) {
          throw std::invalid_argument("oxil_metal_qwen4_forward_step missing fork slot for parent");
        }
        load_s[i] = static_cast<std::uint8_t>(slot_of[pu]);
      }
      --rem_ch[pu];
      if (rem_ch[pu] == 0u && slot_of[pu] >= 0) {
        slot_busy[slot_of[pu]] = false;
        slot_of[pu] = -1;
      }
    }
    const bool need_save = (rem_ch[i] >= 2u) ||
        (rem_ch[i] == 1u && (i + 1u >= L || static_cast<std::uint32_t>(parents[i + 1u]) != i));
    if (need_save) {
      int chosen = -1;
      for (int s = 0; s < 4; ++s) {
        if (!slot_busy[s]) { chosen = s; break; }
      }
      if (chosen < 0) {
        throw std::invalid_argument("oxil_metal_qwen4_forward_step tree exceeds 4 live fork slots");
      }
      slot_busy[chosen] = true;
      slot_of[i] = static_cast<std::int8_t>(chosen);
      save_s[i] = static_cast<std::uint8_t>(chosen);
      if (static_cast<std::uint32_t>(chosen + 1) > m.max_fork_slots) {
        m.max_fork_slots = static_cast<std::uint32_t>(chosen + 1);
      }
    }
  }
  for (std::uint32_t i = 0u; i < 16u; ++i) {
    const std::uint32_t pv = (i < L) ? static_cast<std::uint8_t>(parents[i]) : 0xFFu;
    const std::uint32_t sh = (i & 3u) * 8u;
    m.parent_packed[i >> 2u] |= pv << sh;
    m.depth_packed[i >> 2u] |= static_cast<std::uint32_t>(depth[i]) << sh;
    m.load_packed[i >> 2u] |= static_cast<std::uint32_t>(load_s[i]) << sh;
    m.save_packed[i >> 2u] |= static_cast<std::uint32_t>(save_s[i]) << sh;
    m.mask_packed[i >> 1u] |= static_cast<std::uint32_t>(mask[i]) << ((i & 1u) * 16u);
  }
  return m;
}

Qwen4StepOut oxil_metal_qwen4_forward_step(
    const Qwen4PlanDesc& plan,
    rust::Slice<const Qwen4LayerCacheDesc> caches,
    rust::Slice<const std::uint32_t> tok_ids,
    rust::Slice<const std::int8_t> parents,
    std::uint64_t ple_emb_buf,
    std::uint64_t ple_emb_off,
    bool ple_emb_is_f16,
    rust::Slice<const std::uint16_t> ple_emb_inline,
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
      parents.size() != L ||
      plan.hc_count == 0 || plan.hc_count > 8u ||
      plan.final_hc.hc_lowrank + plan.hc_count > 1024u) {
    throw std::invalid_argument("oxil_metal_qwen4_forward_step invalid layer/batch/tree dimensions");
  }
  const Qwen4TreeMeta tree = build_qwen4_tree_meta(parents);
  if (in_place_commit && tree.is_tree) {
    throw std::invalid_argument("oxil_metal_qwen4_forward_step in_place_commit requires linear chain");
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
    std::uint32_t max_qsa_blks = 16384u;
    std::uint32_t max_gdn_hv = 32u, max_gdn_cd = 8192u, max_gdn_fs = 12352u;
    std::uint32_t max_ni = 512u, max_sh_ni = 512u, max_topk = 8u;
    std::uint32_t max_nq = 16u, max_hd = 256u, max_k = HC * H;
    std::uint32_t n_gdn = 0u;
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
        if (ly.ple.state_len > 16u ||
            (ly.ple.kernel_size > 0u &&
             static_cast<std::uint64_t>(ly.ple.kernel_size - 1u) * ly.ple.dilation !=
                 ly.ple.state_len)) {
          throw std::invalid_argument("oxil_metal_qwen4_forward_step invalid PLE conv geometry");
        }
        scan_parts(ly.ple.kv_proj);
        if (!ly.ple.kv_proj.empty()) {
          if (ple_emb_buf == 0ULL && !ple_emb_inline.empty() &&
              ple_emb_inline.size() < static_cast<std::size_t>(L) * ly.ple.kv_proj[0].in_features) {
            throw std::invalid_argument("oxil_metal_qwen4_forward_step ple_emb_inline too short");
          }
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
      if (ly.is_full_attn) {
        if (ly.qsa.idx_heads > 8u || ly.qsa.idx_dim != 128u || ly.qsa.compress_ratio != 4u ||
            ly.qsa.head_dim == 0u || ly.qsa.head_dim > 256u || ly.qsa.block_topk == 0u ||
            ly.qsa.block_topk > 512u || lc.quest_page_topk > 1024u || lc.raw_tail_len >= 4u ||
            lc.kv_offset + L > lc.kv_cap ||
            (lc.quest_page_topk > 0u && lc.quest_buf != 0ULL && lc.quest_page_blocks == 0u) ||
            static_cast<std::uint64_t>(lc.pooled_blocks) * ly.qsa.compress_ratio + lc.raw_tail_len !=
                lc.kv_offset ||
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

    // Pre-size private scratch arena for `L_alloc = max(L, 16)` + `>= 16K` QSA blocks (65K ctx)
    // so hot-turn transitions (`L=1 -> 8 -> 16` or `16K -> 18K`) NEVER trigger arena reallocation
    // or Metal 4 `MTLResidencySet` rebuilds mid-decode!
    const std::uint32_t L_alloc = std::max<std::uint32_t>(L, 16u);
    const std::uint64_t gdn_snap_each =
        static_cast<std::uint64_t>(L_alloc) * (max_gdn_fs + max_gdn_cd + max_gdn_hv * 3u) * 2ULL + 4096ULL;
    const std::uint64_t qsa_scores_bytes = static_cast<std::uint64_t>(L_alloc) * max_qsa_blks * 4ULL;
    const std::uint64_t dense_lm_bytes =
        (logits_out_buf == 0ULL && !(plan.lm_head.kind == 1u && plan.lm_head.bits > 0u))
            ? static_cast<std::uint64_t>(L_alloc) * V * 2ULL
            : 0ULL;
    const std::uint64_t max_p = static_cast<std::uint64_t>(L_alloc) * max_topk;
    const std::uint64_t fitq_xrot_bytes = has_fitq
        ? std::max(static_cast<std::uint64_t>(L_alloc) * std::max<std::uint64_t>(max_k, HC * H),
                   max_p * H) * 2ULL
        : 0ULL;
    const std::uint64_t fitq_part_bytes = has_fitq
        ? std::max<std::uint64_t>(256ULL, static_cast<std::uint64_t>(L_alloc) * max_fitq_partial * 4ULL)
        : 0ULL;
    const std::uint64_t fitq_moe_bytes = has_fitq_moe
        ? (max_p * max_ni * 2ULL + max_p * H * 4ULL
           + static_cast<std::uint64_t>(L_alloc) * (3ULL * max_sh_ni + H) * 2ULL + 65536ULL)
        : (has_sep_shared
               ? (static_cast<std::uint64_t>(L_alloc) * 3ULL * max_sh_ni * 2ULL + 4096ULL)
               : 0ULL);
    const std::uint64_t lm_tile_bytes =
        static_cast<std::uint64_t>(L_alloc) * static_cast<std::uint64_t>((V + 15u) / 16u) * 8ULL;
    const std::uint64_t priv_need =
        static_cast<std::uint64_t>(n_gdn) * gdn_snap_each
        + qsa_scores_bytes
        + dense_lm_bytes
        + lm_tile_bytes
        + fitq_xrot_bytes + fitq_part_bytes + fitq_moe_bytes
        + static_cast<std::uint64_t>(max_gdn_hv) * 128ULL * 128ULL * 4ULL
        + 24ULL * 1024ULL * 1024ULL;
    const std::uint64_t inline_ple_bytes = static_cast<std::uint64_t>(ple_emb_inline.size()) * 2ULL;
    const std::uint64_t shared_need =
        std::max<std::uint64_t>(64ULL * 1024ULL, 256ULL + ((inline_ple_bytes + 255ULL) & ~255ULL));
    OxilArena& arena = rt.ensure_arena(priv_need, shared_need);
    rt.ensure_plan_pinned(plan);

    const BufRef argmax_shared = arena.shared_ref(0ULL, 128ULL);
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
    const BufRef hyper_a = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * H * 2ULL);
    const BufRef hyper_b = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * H * 2ULL);

    Qwen4ScratchRefs sc{};
    sc.hc_normed = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * H * 2ULL);
    sc.hc_raw_down = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 1024ULL * 2ULL);
    sc.hc_mix = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 1024ULL * 2ULL);
    sc.hc_up = arena.alloc_scratch(static_cast<std::uint64_t>(L) * HC * H * 2ULL);
    sc.hc_parts = arena.alloc_scratch(16ULL * 32ULL * 260ULL * 4ULL);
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
    } else if (has_sep_shared) {
      sc.fitq_moe_sh_gu = arena.alloc_scratch(static_cast<std::uint64_t>(L) * 2ULL * max_sh_ni * 2ULL);
      sc.fitq_moe_sh_act = arena.alloc_scratch(static_cast<std::uint64_t>(L) * max_sh_ni * 2ULL);
    }

    rt.snap.gen = 0ULL;
    oxil_qwen4_batch_spec_invalidate();
    rt.snap.L = L;
    for (std::uint32_t i = 0; i < 16u; ++i) {
      rt.snap.parents[i] = (i < L) ? parents[i] : std::int8_t{-1};
    }
    rt.snap.total_taps = total_taps;
    rt.snap.H = H;
    rt.snap.HC = HC;
    rt.snap.act_is_f16 = f16;
    rt.snap.has_ple = false;
    rt.snap.ple_normed = sc.ple_normed;
    rt.snap.taps_out = sc.taps_out;
    rt.snap.taps_kept = taps_kept;
    rt.snap.final_hyper = BufRef{};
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
      if (both_m4) {
        // Pure GPU-side cross-CB barrier on the shared MTL4CommandQueue (zero MTLSharedEvent round-trip!).
        body_stream.barrier_queue_dispatch();
      }
      rt.attach_transient_residency(
          kick_stream, &body_stream, caches, step_ple_buf, logits_out_buf, oracle_out_buf, hidden_out_buf);
    } else {
      body_stream.begin();
      rt.attach_transient_residency(
          body_stream, nullptr, caches, step_ple_buf, logits_out_buf, oracle_out_buf, hidden_out_buf);
    }
    OxilCommandStream* cur_s = (kick_end > 0u) ? &kick_stream : &body_stream;

    // 1. Embed `tok_ids[0..L)` and tile across `HC` streams -> `hyper_a`.
    encode_q4_embed_tokens(*cur_s, plan, tok_ids.data(), L, hyper_a);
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

      if (ly.ple.present && eff_ple_buf != 0ULL) {
        rt.snap.has_ple = true;
        if (has_pending) cap_done = true;
        encode_q4_ple_block(
            *cur_s, arena, plan, ly, lc, sc, cur_hyper, alt_hyper, has_pending,
            tree, eff_ple_buf, eff_ple_off, ple_emb_is_f16,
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
            *cur_s, arena, plan, ly, lc, rt.snap.gdn[li], sc, tree, in_place_commit);
      } else {
        encode_q4_qsa_branch(
            *cur_s, arena, plan, ly, lc, rt.snap.qsa_raw_k_idx[li], sc, tree, in_place_commit);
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
    const bool emit_final_hyper =
        !in_place_commit || (hidden_out_buf != 0ULL) || (last_tap >= 0 && tap_mode == 1u);
    rt.snap.final_hyper = (!in_place_commit && hidden_out_buf == 0ULL) ? alt_hyper : BufRef{};
    encode_q4_hc_block(
        *cur_s, arena, plan.final_hc, sc, cur_hyper,
        has_pending ? &sc.mlp_out : nullptr, has_pending ? &sc.inj_b : nullptr,
        final_hyper_dst, sc.inj_a, L, H, HC, plan.rms_norm_eps,
        f16, emit_final_hyper, last_tap, total_taps, tap_mode, last_cap);
    oxil_stage_prof_mark(*cur_s, kProfFinalHc);

    // 4. Fused lm_head + tile-argmax (32 B shared!) OR full logits when requested.
    const bool wrote_argmax = !(in_place_commit && logits_out_buf != 0ULL);
    encode_q4_lm_head_and_argmax(
        *cur_s, arena, plan, sc, L, logits_out_buf, logits_out_off, argmax_shared, wrote_argmax);

    if (kick_end > 0u && !both_m4) {
      body_stream.wait_for(kick_stream);
    }
    body_stream.commit_and_wait();
    if (kick_end > 0u) {
      kick_stream.wait_and_check_committed();
    }
    stream_guard.armed = false;
    rt.transient_res.clear_step();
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
