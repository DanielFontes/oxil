#import "oxil_qwen4_prefill.hpp"
#import "oxil_qgemm.hpp"
#import "oxil_qgemm_a9_reg.hpp"
#import "oxil_qwen4_batch_spec.hpp"
#import "shaders/qwen4_gdn_prefill.hpp"
#import "shaders/qwen4_moe_prefill.hpp"
#import "shaders/qwen4_qsa_prefill.hpp"
#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_qwen4_prefill.rs.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace oxil::metal {

namespace {

inline std::uint64_t align256(std::uint64_t n) noexcept { return (n + 255ULL) & ~255ULL; }

inline BufRef sub_ref(const BufRef& base, std::uint64_t& cursor, std::uint64_t nbytes) {
  const std::uint64_t sz = std::max<std::uint64_t>(256ULL, align256(nbytes));
  const BufRef r{base.mtl_buf, base.offset + cursor, nbytes};
  cursor += sz;
  return r;
}

inline std::uint64_t hash_pre_pso(const char* fn, std::uint64_t salt) noexcept {
  std::uint64_t h = 14695981039346656037ULL ^ salt;
  for (const char* p = fn; *p; ++p) { h ^= static_cast<std::uint8_t>(*p); h *= 1099511628211ULL; }
  return h;
}

template <typename BuildSrc>
id<MTLComputePipelineState> cached_pre_pso(
    const char* fn, std::uint64_t salt, const std::string& key, std::uint32_t lv, BuildSrc&& build) {
  const std::uint64_t h = hash_pre_pso(fn, salt);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  if (auto it = tl_cache.find(h); it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build();
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

struct Q4HcNormParamsPre {
  std::uint32_t L, H, HC, norm_groups, has_pending, emit_updated;
  float eps;
  std::uint32_t capture_slot;
};
struct Q4HcDownParamsPre { std::uint32_t L, down_dim, HC, has_inject; };
struct Q4HcMixParamsPre { std::uint32_t L, H, HC; std::int32_t tap_slot; std::uint32_t total_taps, tap_mode, pad0, pad1; };

const char* kQ4PreArgmaxRowsSrc = R"(
#include <metal_stdlib>
using namespace metal;
struct ArgmaxRowParams { uint V; uint is_f16; };
inline float ld16(ushort v, bool f16) { return f16 ? float(as_type<half>(v)) : as_type<float>(uint32_t(v) << 16u); }
kernel void oxil_q4_pre_argmax_rows(
    const device ushort* logits [[buffer(0)]], device uint* out_ids [[buffer(1)]],
    constant ArgmaxRowParams& p [[buffer(2)]], uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const device ushort* row = logits + size_t(tok) * size_t(p.V);
  const bool f16 = (p.is_f16 != 0u);
  float bv = -FLT_MAX; uint bi = 0xFFFFFFFFu;
  for (uint i = tid; i < p.V; i += 256u) {
    const float v = ld16(row[i], f16);
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  for (ushort d = 16; d >= 1; d >>= 1) {
    const float ov = simd_shuffle_down(bv, d); const uint oi = simd_shuffle_down(bi, d);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float sv[8]; threadgroup uint si[8];
  if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? sv[lane] : -FLT_MAX; uint id = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
    for (ushort d = 4; d >= 1; d >>= 1) {
      const float ov = simd_shuffle_down(v, d); const uint oi = simd_shuffle_down(id, d);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0u) out_ids[tok] = id;
  }
}
)";

std::uint64_t linear_tmp_bytes(std::uint32_t M, std::uint32_t max_k) noexcept {
  const std::uint64_t m_pad = static_cast<std::uint64_t>((M + 7u) & ~7u);
  const std::uint64_t x_mma_b = std::max(m_pad * max_k * 2ULL, (M <= 32u) ? oxil_table16_bytes(M, max_k) : 0ULL);
  const std::uint64_t x_un_b = std::max(
      std::max<std::uint64_t>(m_pad * 4ULL, static_cast<std::uint64_t>(max_k) * 4ULL),
      (M <= 32u) ? oxil_sums32_bytes(M, max_k) : 0ULL);
  const std::uint64_t k_blk = static_cast<std::uint64_t>((max_k + 63u) / 64u);
  const std::uint64_t a8_tot = align256(static_cast<std::uint64_t>(M) * max_k)
      + 2ULL * align256(static_cast<std::uint64_t>(M) * k_blk * 4ULL);
  return std::max(align256(x_mma_b) + align256(x_un_b), a8_tot);
}

Qwen4LinearTmp bind_linear_tmp(const BufRef& slab, std::uint32_t M, std::uint32_t max_k) {
  Qwen4LinearTmp t{};
  const std::uint64_t m_pad = static_cast<std::uint64_t>((M + 7u) & ~7u);
  const std::uint64_t x_mma_b = std::max(m_pad * max_k * 2ULL, (M <= 32u) ? oxil_table16_bytes(M, max_k) : 0ULL);
  const std::uint64_t x_un_b = std::max(
      std::max<std::uint64_t>(m_pad * 4ULL, static_cast<std::uint64_t>(max_k) * 4ULL),
      (M <= 32u) ? oxil_sums32_bytes(M, max_k) : 0ULL);
  std::uint64_t c0 = 0ULL, c1 = 0ULL;
  t.x_mma = sub_ref(slab, c0, x_mma_b);
  t.x_unscale = sub_ref(slab, c0, x_un_b);
  const std::uint64_t k_blk = static_cast<std::uint64_t>((max_k + 63u) / 64u);
  t.a8_x = sub_ref(slab, c1, static_cast<std::uint64_t>(M) * max_k);
  t.a8_sc = sub_ref(slab, c1, static_cast<std::uint64_t>(M) * k_blk * 4ULL);
  t.a8_sum = sub_ref(slab, c1, static_cast<std::uint64_t>(M) * k_blk * 4ULL);
  return t;
}

void attach_prefill_residency(
    Qwen4Runtime& rt, OxilCommandStream& s0, OxilCommandStream* s1,
    rust::Slice<const Qwen4LayerCacheDesc> caches, rust::Slice<const Qwen4PrefillCapDesc> caps,
    std::uint64_t extra0, std::uint64_t extra1, std::uint64_t extra2, std::uint64_t extra3) {
  if (!s0.using_metal4()) return;
  std::vector<id<MTLBuffer>> stable, step;
  stable.reserve(caches.size() * 10u + 16u);
  step.reserve(caps.size() * 7u + 8u);
  auto push_raw = [](std::vector<id<MTLBuffer>>& dst, std::uint64_t raw) {
    if (raw != 0ULL) dst.push_back((__bridge id<MTLBuffer>)reinterpret_cast<void*>(raw));
  };
  if (rt.arena) {
    if (rt.arena->private_buf()) stable.push_back(rt.arena->private_buf());
    if (rt.arena->shared_buf()) stable.push_back(rt.arena->shared_buf());
  }
  if (rt.kick_m4) rt.kick_m4->collect_internal_buffers(stable);
  if (rt.body_m4) rt.body_m4->collect_internal_buffers(stable);
  if (rt.commit_m4) rt.commit_m4->collect_internal_buffers(stable);
  if (rt.taps_m4) rt.taps_m4->collect_internal_buffers(stable);
  for (const auto& lc : caches) {
    push_raw(stable, lc.gdn_state_buf); push_raw(stable, lc.gdn_conv_buf); push_raw(stable, lc.ple_conv_buf);
    push_raw(stable, lc.k_main_buf);    push_raw(stable, lc.k_sc_buf);     push_raw(stable, lc.v_main_buf);
    push_raw(stable, lc.v_sc_buf);      push_raw(stable, lc.raw_tail_buf); push_raw(stable, lc.pooled_buf);
    push_raw(stable, lc.quest_buf);
  }
  push_raw(step, extra0); push_raw(step, extra1); push_raw(step, extra2); push_raw(step, extra3);
  for (const auto& c : caps) {
    push_raw(step, c.pre_rope_k_buf); push_raw(step, c.v_buf);       push_raw(step, c.raw_k_idx_buf);
    push_raw(step, c.k_norm_buf);     push_raw(step, c.g_decay_buf); push_raw(step, c.beta_buf);
    push_raw(step, c.s_seam_buf);
  }
  rt.transient_res.attach(s0, s1, stable, step, "oxil.metal.qwen4");
}

void encode_q4_lm_head_prefill(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4PlanDesc& plan,
    const Qwen4PrefillScratch& psc, const BufRef& x_in, std::uint32_t L_head,
    std::uint64_t logits_out_buf, std::uint64_t logits_out_off,
    const BufRef& argmax_shared, bool compute_argmax) {
  const std::uint32_t H = plan.hidden_size, V = plan.vocab_size;
  const bool f16 = plan.act_is_f16;
  const std::uint32_t lm_flags = (f16 ? 1u : 0u) | (plan.lm_head.is_f16 ? 2u : 0u) | (f16 ? 4u : 0u);
  if (logits_out_buf == 0ULL && plan.lm_head.kind == 1u && plan.lm_head.bits > 0u) {
    const bool t16_lm = qgemm_wants_a9_table16(L_head) &&
        qgemm_a9_reg_eligible(L_head, H, plan.lm_head.bits, plan.lm_head.group_size, plan.lm_head.w_off);
    if (t16_lm) {
      encode_table16_x(stream, x_in, psc.tmp_aux.x_mma, psc.tmp_aux.x_unscale, L_head, H, f16);
      stream.barrier();
    }
    encode_lm_head_argmax(
        stream, arena, x_in, BufRef{plan.lm_head.w_buf, plan.lm_head.w_off, 0},
        BufRef{plan.lm_head.s_buf, plan.lm_head.s_off, 0}, BufRef{plan.lm_head.b_buf, plan.lm_head.b_off, 0},
        L_head, V, H, plan.lm_head.bits, plan.lm_head.group_size, argmax_shared, lm_flags,
        t16_lm ? &psc.tmp_aux.x_mma : nullptr, t16_lm ? &psc.tmp_aux.x_unscale : nullptr);
    return;
  }
  const BufRef lg_dst = (logits_out_buf != 0ULL)
      ? BufRef{logits_out_buf, logits_out_off, 0}
      : arena.alloc_scratch(static_cast<std::uint64_t>(L_head) * V * 2ULL);
  encode_q4_linear_prefill(stream, arena, plan.lm_head, x_in, lg_dst, L_head, psc.tmp_aux, f16, f16);
  if (compute_argmax) {
    stream.barrier();
    struct { std::uint32_t V; std::uint32_t is_f16; } ap{V, f16 ? 1u : 0u};
    id<MTLComputePipelineState> apso = OxilContext::instance().get_pipeline(
        "oxil_q4_pre_argmax_rows_v1", kQ4PreArgmaxRowsSrc, "oxil_q4_pre_argmax_rows", 31u);
    stream.set_pipeline(apso);
    stream.set_buffer(lg_dst, 0); stream.set_buffer(argmax_shared, 1); stream.set_bytes(&ap, sizeof(ap), 2);
    stream.dispatch(MTLSizeMake(L_head, 1, 1), MTLSizeMake(256, 1, 1));
  }
}

struct PrefillDims {
  std::uint32_t max_k, max_gdn_hk, max_gdn_hv, max_gdn_fs, max_qsa_fs;
  std::uint32_t max_nq, max_hd, max_idx_h, max_btopk, max_ni, max_sh_ni, max_topk, max_ne;
};

PrefillDims validate_and_scan_prefill(
    const Qwen4PlanDesc& plan, rust::Slice<const Qwen4LayerCacheDesc> caches,
    rust::Slice<const std::uint32_t> tok_ids, std::uint64_t ple_emb_buf,
    rust::Slice<const std::uint16_t> ple_emb_inline) {
  const std::uint32_t n_layers = static_cast<std::uint32_t>(plan.layers.size());
  const std::uint32_t M = static_cast<std::uint32_t>(tok_ids.size());
  auto parts_out = [](const rust::Vec<DFlashLinearDesc>& ps) {
    std::uint32_t s = 0u; for (const auto& p : ps) s += p.out_features; return s;
  };
  auto chk = [](const DFlashLinearDesc& l) {
    if (l.kind >= 2u) throw std::invalid_argument("oxil_metal_qwen4_prefill_chunk FITQ unsupported in Phase 1");
  };
  chk(plan.embed_tokens); chk(plan.lm_head); chk(plan.final_hc.up_proj);
  PrefillDims d{plan.hc_count * plan.hidden_size, 16u, 32u, 12352u, 9856u, 16u, 256u, 4u, 512u, 512u, 512u, 8u, 256u};
  d.max_k = std::max(d.max_k, plan.final_hc.up_proj.in_features);
  for (const auto& p : plan.final_hc.down_proj) { chk(p); d.max_k = std::max(d.max_k, p.in_features); }
  for (std::uint32_t li = 0u; li < n_layers; ++li) {
    const auto& ly = plan.layers[li]; const auto& lc = caches[li];
    for (const auto& p : ly.attn_hc.down_proj) { chk(p); d.max_k = std::max(d.max_k, p.in_features); }
    for (const auto& p : ly.mlp_hc.down_proj)  { chk(p); d.max_k = std::max(d.max_k, p.in_features); }
    chk(ly.attn_hc.up_proj); chk(ly.mlp_hc.up_proj);
    d.max_k = std::max({d.max_k, ly.attn_hc.up_proj.in_features, ly.mlp_hc.up_proj.in_features});
    if (ly.ple.present) {
      if (ly.ple.state_len > 16u ||
          (ly.ple.kernel_size > 0u && static_cast<std::uint64_t>(ly.ple.kernel_size - 1u) * ly.ple.dilation != ly.ple.state_len)) {
        throw std::invalid_argument("oxil_metal_qwen4_prefill_chunk invalid PLE conv geometry");
      }
      for (const auto& p : ly.ple.kv_proj) { chk(p); d.max_k = std::max(d.max_k, p.in_features); }
      if (!ly.ple.kv_proj.empty() && ple_emb_buf == 0ULL && !ple_emb_inline.empty() &&
          ple_emb_inline.size() < static_cast<std::size_t>(M) * ly.ple.kv_proj[0].in_features) {
        throw std::invalid_argument("oxil_metal_qwen4_prefill_chunk ple_emb_inline too short");
      }
    }
    chk(ly.moe.router); if (!ly.moe.has_packed_sg) chk(ly.moe.sh_gate);
    chk(ly.moe.rt_gate_up); chk(ly.moe.rt_down); chk(ly.moe.sh_gate_up); chk(ly.moe.sh_down);
    if (ly.moe.top_k == 0u || ly.moe.top_k > 8u || ly.moe.num_experts < ly.moe.top_k || ly.moe.num_experts > 512u) {
      throw std::invalid_argument("oxil_metal_qwen4_prefill_chunk MoE bounds exceeded");
    }
    d.max_ni = std::max(d.max_ni, ly.moe.intermediate_size);
    d.max_sh_ni = std::max(d.max_sh_ni, ly.moe.sh_gate_up.out_features / 2u);
    d.max_topk = std::max(d.max_topk, ly.moe.top_k);
    d.max_ne = std::max(d.max_ne, ly.moe.num_experts);
    d.max_k = std::max(d.max_k, ly.moe.sh_down.in_features);
    if (ly.is_full_attn) {
      if (ly.qsa.idx_heads > 8u || ly.qsa.idx_dim != 128u || ly.qsa.compress_ratio != 4u ||
          ly.qsa.head_dim == 0u || ly.qsa.head_dim > 256u || ly.qsa.block_topk == 0u ||
          ly.qsa.block_topk > 512u || lc.raw_tail_len >= 4u || lc.kv_offset + M > lc.kv_cap ||
          static_cast<std::uint64_t>(lc.pooled_blocks) * ly.qsa.compress_ratio + lc.raw_tail_len != lc.kv_offset ||
          (lc.kv_is_tq4 && (ly.qsa.head_dim != 256u || ly.qsa.num_heads != ly.qsa.num_kv_heads * 8u))) {
        throw std::invalid_argument("oxil_metal_qwen4_prefill_chunk QSA bounds exceeded");
      }
      for (const auto& p : ly.qsa.qkv_idx_proj) { chk(p); d.max_k = std::max(d.max_k, p.in_features); }
      chk(ly.qsa.o_proj); d.max_k = std::max(d.max_k, ly.qsa.o_proj.in_features);
      d.max_qsa_fs = std::max(d.max_qsa_fs, parts_out(ly.qsa.qkv_idx_proj));
      d.max_nq = std::max(d.max_nq, ly.qsa.num_heads); d.max_hd = std::max(d.max_hd, ly.qsa.head_dim);
      d.max_idx_h = std::max(d.max_idx_h, ly.qsa.idx_heads); d.max_btopk = std::max(d.max_btopk, ly.qsa.block_topk);
    } else {
      if (ly.gdn.head_dim != 128u) throw std::invalid_argument("oxil_metal_qwen4_prefill_chunk GDN head_dim != 128");
      for (const auto& p : ly.gdn.in_proj_all) { chk(p); d.max_k = std::max(d.max_k, p.in_features); }
      chk(ly.gdn.out_proj); d.max_k = std::max(d.max_k, ly.gdn.out_proj.in_features);
      d.max_gdn_hk = std::max(d.max_gdn_hk, ly.gdn.num_k_heads);
      d.max_gdn_hv = std::max(d.max_gdn_hv, ly.gdn.num_v_heads);
      d.max_gdn_fs = std::max(d.max_gdn_fs, parts_out(ly.gdn.in_proj_all));
    }
  }
  for (std::uint32_t i = 0u; i < M; ++i) {
    if (tok_ids[i] >= plan.vocab_size) throw std::invalid_argument("oxil_metal_qwen4_prefill_chunk token id >= vocab_size");
  }
  return d;
}

Qwen4PrefillScratch bind_prefill_scratch(
    OxilArena& arena, const PrefillDims& d, std::uint32_t M, std::uint32_t H, std::uint32_t HC,
    std::uint32_t total_taps, std::uint64_t taps_out_buf, std::uint64_t taps_out_off,
    const BufRef& argmax_shared, std::uint64_t union_bytes, std::uint64_t aux_bytes) {
  const std::uint64_t M64 = M, H64 = H, HC64 = HC, n_blks_gdn = (M64 + 15ULL) / 16ULL;
  const std::uint64_t moe_max_tiles = (M64 * d.max_topk) + d.max_ne;
  Qwen4PrefillScratch psc{};
  psc.hyper_a = arena.alloc_scratch(M64 * HC64 * H64 * 2ULL);
  psc.hyper_b = arena.alloc_scratch(M64 * HC64 * H64 * 2ULL);
  psc.inj_a = arena.alloc_scratch(M64 * HC64 * 2ULL);
  psc.inj_b = arena.alloc_scratch(M64 * HC64 * 2ULL);
  psc.mixed_in = arena.alloc_scratch(M64 * H64 * 2ULL);
  psc.branch_out = arena.alloc_scratch(M64 * H64 * 2ULL);
  psc.mlp_out = arena.alloc_scratch(M64 * H64 * 2ULL);
  psc.hc_parts = arena.alloc_scratch(16ULL * 32ULL * 260ULL * 4ULL);
  psc.taps_out = (taps_out_buf != 0ULL)
      ? BufRef{taps_out_buf, taps_out_off, M64 * total_taps * H64 * 2ULL}
      : arena.alloc_scratch(std::max<std::uint64_t>(256ULL, M64 * total_taps * H64 * 2ULL));
  psc.oracle_ref = argmax_shared;
  psc.union_slab = arena.alloc_scratch(union_bytes);
  psc.aux_slab = arena.alloc_scratch(aux_bytes);
  psc.tmp_aux = bind_linear_tmp(psc.aux_slab, M, d.max_k);
  psc.tmp_union = bind_linear_tmp(psc.union_slab, M, d.max_k);

  { std::uint64_t c = 0ULL;
    psc.ple_kv = sub_ref(psc.union_slab, c, M64 * (HC64 + 1ULL) * H64 * 2ULL);
    psc.ple_gated = sub_ref(psc.union_slab, c, M64 * HC64 * H64 * 2ULL);
    psc.ple_normed = sub_ref(psc.union_slab, c, M64 * HC64 * H64 * 2ULL); }
  { std::uint64_t c = 0ULL;
    psc.hc_normed = sub_ref(psc.union_slab, c, M64 * HC64 * H64 * 2ULL);
    psc.hc_raw_down = sub_ref(psc.union_slab, c, M64 * 1024ULL * 2ULL);
    psc.hc_mix = sub_ref(psc.union_slab, c, M64 * 1024ULL * 2ULL);
    psc.hc_up = sub_ref(psc.union_slab, c, M64 * HC64 * H64 * 2ULL); }
  { std::uint64_t c = 0ULL, ca = 0ULL;
    psc.gdn_fused = sub_ref(psc.union_slab, c, M64 * d.max_gdn_fs * 2ULL);
    psc.gdn_q = sub_ref(psc.union_slab, c, M64 * d.max_gdn_hk * 128ULL * 2ULL);
    psc.gdn_k = sub_ref(psc.union_slab, c, M64 * d.max_gdn_hk * 128ULL * 2ULL);
    psc.gdn_v = sub_ref(psc.union_slab, c, M64 * d.max_gdn_hv * 128ULL * 2ULL);
    psc.gdn_out = sub_ref(psc.union_slab, c, M64 * d.max_gdn_hv * 128ULL * 2ULL);
    psc.gdn_g = sub_ref(psc.union_slab, c, M64 * d.max_gdn_hv * 4ULL);
    psc.gdn_beta = sub_ref(psc.union_slab, c, M64 * d.max_gdn_hv * 2ULL);
    psc.gdn_sol = sub_ref(psc.union_slab, c, static_cast<std::uint64_t>(d.max_gdn_hv) * n_blks_gdn * 544ULL * 4ULL);
    psc.gdn_gated = sub_ref(psc.aux_slab, ca, M64 * d.max_gdn_hv * 128ULL * 2ULL); }
  { std::uint64_t ca = 0ULL, cu = 0ULL;
    psc.qsa_fused = sub_ref(psc.aux_slab, ca, M64 * d.max_qsa_fs * 2ULL);
    psc.qsa_q = sub_ref(psc.aux_slab, ca, static_cast<std::uint64_t>(d.max_nq) * M64 * d.max_hd * 2ULL);
    psc.qsa_q_idx = sub_ref(psc.aux_slab, ca, static_cast<std::uint64_t>(d.max_idx_h) * M64 * 128ULL * 2ULL);
    psc.qsa_raw_k_idx = sub_ref(psc.aux_slab, ca, M64 * 128ULL * 2ULL);
    psc.qsa_gated = sub_ref(psc.aux_slab, ca, M64 * static_cast<std::uint64_t>(d.max_nq) * d.max_hd * 2ULL);
    psc.qsa_top_blks = sub_ref(psc.union_slab, cu, M64 * d.max_btopk * 4ULL);
    psc.qsa_page_ids = sub_ref(psc.union_slab, cu, M64 * 1024ULL * 4ULL);
    psc.qsa_scores_cap = (union_bytes > cu) ? (union_bytes - cu) : 0ULL;
    psc.qsa_scores = BufRef{psc.union_slab.mtl_buf, psc.union_slab.offset + cu, psc.qsa_scores_cap}; }
  { std::uint64_t c = 0ULL;
    psc.moe_slots = sub_ref(psc.union_slab, c, M64 * d.max_topk * H64 * 2ULL);
    psc.moe_act = sub_ref(psc.union_slab, c, M64 * d.max_topk * d.max_ni * 2ULL);
    psc.moe_sh_gu = sub_ref(psc.union_slab, c, M64 * 2ULL * d.max_sh_ni * 2ULL);
    psc.moe_sh_act = sub_ref(psc.union_slab, c, M64 * d.max_sh_ni * 2ULL);
    psc.moe_sh_out = sub_ref(psc.union_slab, c, M64 * H64 * 2ULL);
    psc.moe_rlogits = sub_ref(psc.union_slab, c, M64 * 520ULL * 2ULL);
    psc.moe_sh_in = sub_ref(psc.union_slab, c, M64 * 16ULL * 2ULL);
    psc.moe_sh_gate = sub_ref(psc.union_slab, c, M64 * 2ULL);
    psc.moe_topk_ids = sub_ref(psc.union_slab, c, M64 * d.max_topk * 4ULL);
    psc.moe_topk_w = sub_ref(psc.union_slab, c, M64 * d.max_topk * 4ULL);
    psc.moe_tile_descs = sub_ref(psc.union_slab, c, moe_max_tiles * 8ULL);
    psc.moe_sorted_slots = sub_ref(psc.union_slab, c, M64 * d.max_topk * 4ULL);
    psc.moe_indirect = sub_ref(psc.union_slab, c, 256ULL); }
  { std::uint64_t c = 0ULL; auto& l1 = psc.l1_sc;
    l1.hc_normed = sub_ref(psc.union_slab, c, HC64 * H64 * 2ULL);
    l1.hc_raw_down = sub_ref(psc.union_slab, c, 1024ULL * 2ULL);
    l1.hc_mix = sub_ref(psc.union_slab, c, 1024ULL * 2ULL);
    l1.hc_up = sub_ref(psc.union_slab, c, HC64 * H64 * 2ULL);
    l1.hc_parts = psc.hc_parts; l1.inj_a = psc.inj_a; l1.inj_b = psc.inj_b;
    l1.mixed_in = psc.mixed_in; l1.branch_out = psc.branch_out; l1.mlp_out = psc.mlp_out;
    l1.moe_rlogits = sub_ref(psc.union_slab, c, 520ULL * 2ULL);
    l1.moe_sh_in = sub_ref(psc.union_slab, c, 16ULL * 2ULL);
    l1.moe_sh_out = sub_ref(psc.union_slab, c, 16ULL * 2ULL);
    l1.moe_slot_info = sub_ref(psc.union_slab, c, 1024ULL * 4ULL);
    l1.moe_slot_w = sub_ref(psc.union_slab, c, 256ULL * 4ULL);
    l1.moe_meta_s = sub_ref(psc.union_slab, c, 292ULL * 3ULL * 4ULL);
    l1.moe_meta_b = sub_ref(psc.union_slab, c, 292ULL * 3ULL * 4ULL);
    l1.moe_meta_b16 = sub_ref(psc.union_slab, c, 36ULL * 3ULL * 4ULL);
    l1.moe_indirect = sub_ref(psc.union_slab, c, 18ULL * 4ULL);
    l1.moe_act = sub_ref(psc.union_slab, c, 288ULL * d.max_ni * 2ULL);
    l1.moe_slots = sub_ref(psc.union_slab, c, 288ULL * H64 * 2ULL);
    l1.fitq_moe_sh_gu = sub_ref(psc.union_slab, c, 2ULL * d.max_sh_ni * 2ULL);
    l1.fitq_moe_sh_act = sub_ref(psc.union_slab, c, d.max_sh_ni * 2ULL);
    l1.x_mma = psc.tmp_aux.x_mma; l1.x_unscale = psc.tmp_aux.x_unscale;
    l1.taps_out = psc.taps_out; l1.oracle_ref = psc.oracle_ref; }
  return psc;
}

}  // namespace

id<MTLComputePipelineState> get_q4_gdn_prefill_pso(const char* fn, bool act_is_f16) {
  const bool bf16 = OxilContext::instance().caps().has_metal32_bfloat;
  return cached_pre_pso(fn, act_is_f16 ? 0xA1ULL : 0xA0ULL,
      std::string("q4gdnpre1_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7")),
      bf16 ? 32u : 31u, [=]() { return build_qwen4_gdn_prefill_source(bf16, act_is_f16); });
}

id<MTLComputePipelineState> get_q4_gdn_prefill_nax_pso(const char* fn, bool act_is_f16) {
  return cached_pre_pso(fn, act_is_f16 ? 0xA3ULL : 0xA2ULL,
      std::string("q4gdnpre_nax1_") + fn + (act_is_f16 ? "_f16" : "_bf16"),
      40u, [=]() { return build_qwen4_gdn_prefill_nax_source(act_is_f16); });
}

id<MTLComputePipelineState> get_q4_qsa_prefill_pso(const char* fn, bool act_is_f16) {
  const bool bf16 = OxilContext::instance().caps().has_metal32_bfloat;
  return cached_pre_pso(fn, act_is_f16 ? 0xB1ULL : 0xB0ULL,
      std::string("q4qsapre1_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7")),
      bf16 ? 32u : 31u, [=]() { return build_qwen4_qsa_prefill_source(bf16, act_is_f16); });
}

id<MTLComputePipelineState> get_q4_moe_prefill_pso(
    const char* fn, bool act_is_f16, std::uint32_t bits_r, std::uint32_t gs_r) {
  const bool bf16 = OxilContext::instance().caps().has_metal32_bfloat;
  const std::uint64_t salt = (act_is_f16 ? 1ULL : 0ULL) | (std::uint64_t(bits_r) << 4u)
      | (std::uint64_t(gs_r) << 12u) | 0xC000000000000000ULL;
  return cached_pre_pso(fn, salt,
      std::string("q4moepre1_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"))
          + "_r" + std::to_string(bits_r) + "_" + std::to_string(gs_r),
      bf16 ? 32u : 31u, [=]() { return build_qwen4_moe_prefill_source(bf16, act_is_f16, int(bits_r), int(gs_r)); });
}

id<MTLComputePipelineState> get_q4_moe_prefill_nax_pso(
    const char* fn, bool act_is_f16, std::uint32_t bits_r, std::uint32_t gs_r) {
  const std::uint64_t salt = (act_is_f16 ? 1ULL : 0ULL) | (std::uint64_t(bits_r) << 4u)
      | (std::uint64_t(gs_r) << 12u) | 0xD000000000000000ULL;
  return cached_pre_pso(fn, salt,
      std::string("q4moepre_nax1_") + fn + (act_is_f16 ? "_f16" : "_bf16")
          + "_r" + std::to_string(bits_r) + "_" + std::to_string(gs_r),
      40u, [=]() { return build_qwen4_moe_prefill_nax_source(act_is_f16, int(bits_r), int(gs_r)); });
}

void encode_q4_linear_prefill(
    OxilCommandStream& stream, OxilArena& arena, const DFlashLinearDesc& lin,
    const BufRef& x, const BufRef& y, std::uint32_t m, const Qwen4LinearTmp& tmp,
    bool x_is_f16, bool y_is_f16, bool reuse_prescaled, bool reuse_a8,
    std::uint32_t y_stride, std::uint32_t y_col_off) {
  const std::uint32_t n = lin.out_features, k = lin.in_features;
  const std::uint32_t flags = (x_is_f16 ? 1u : 0u) | (lin.is_f16 ? 2u : 0u) | (y_is_f16 ? 4u : 0u);
  const BufRef w{lin.w_buf, lin.w_off, 0};
  if (stream.using_metal4() && lin.bits > 0u &&
      oxil_a8_nax_prefill_enabled(m, n, k, lin.bits, lin.group_size, lin.w_off)) {
    if (!reuse_a8) {
      encode_quantize_x_i8_blk64(stream, x, tmp.a8_x, tmp.a8_sc, tmp.a8_sum, m, k, x_is_f16);
      stream.barrier();
    }
    const BufRef s{lin.s_buf, lin.s_off, 0}, b{lin.b_buf, lin.b_off, 0};
    QgemmParams qp{m, n, k, lin.group_size, lin.bits, 0u, 0u, flags, y_stride, y_col_off, 0u, 0u};
    encode_qgemm_a8_nax(stream, tmp.a8_x, tmp.a8_sc, tmp.a8_sum, w, s, b, y, qp);
    return;
  }
  const bool need_pre = qgemm_needs_prescale(
      stream.using_metal4(), m, n, k, lin.bits, lin.group_size, 0u, flags, lin.w_off);
  const bool use_t16 = !need_pre && lin.bits > 0u &&
      qgemm_wants_a9_table16(m) &&
      qgemm_a9_reg_eligible(m, k, lin.bits, lin.group_size, lin.w_off);
  if (need_pre && !reuse_prescaled) {
    encode_prescale_x(stream, x, tmp.x_mma, tmp.x_unscale, m, k, x_is_f16);
    stream.barrier();
  } else if (use_t16 && !reuse_prescaled) {
    encode_table16_x(stream, x, tmp.x_mma, tmp.x_unscale, m, k, x_is_f16);
    stream.barrier();
  }
  const BufRef* px = (need_pre || use_t16) ? &tmp.x_mma : nullptr;
  const BufRef* pu = (need_pre || use_t16) ? &tmp.x_unscale : nullptr;
  if (lin.bits == 0u) {
    encode_dense_bf16_auto(stream, arena, x, w, y, m, n, k, px, pu, flags, y_stride, y_col_off);
  } else {
    encode_qgemm_auto(stream, arena, x, w, BufRef{lin.s_buf, lin.s_off, 0}, BufRef{lin.b_buf, lin.b_off, 0},
        y, m, n, k, lin.bits, lin.group_size, 0u, 0u, px, pu, flags, y_stride, y_col_off);
  }
}

void encode_q4_linear_parts_prefill(
    OxilCommandStream& stream, OxilArena& arena, const rust::Vec<DFlashLinearDesc>& parts,
    const BufRef& x, const BufRef& y, std::uint32_t m, const Qwen4LinearTmp& tmp,
    bool x_is_f16, bool y_is_f16) {
  if (parts.empty()) return;
  if (parts.size() == 1u) {
    encode_q4_linear_prefill(stream, arena, parts[0], x, y, m, tmp, x_is_f16, y_is_f16);
    return;
  }
  std::uint32_t total_n = 0u;
  bool any_a8 = false, any_pre = false, any_a9_t16 = false;
  const bool wants_t16 = qgemm_wants_a9_table16(m);
  for (const auto& p : parts) {
    total_n += p.out_features;
    if (stream.using_metal4() && p.bits > 0u &&
        oxil_a8_nax_prefill_enabled(m, p.out_features, p.in_features, p.bits, p.group_size, p.w_off)) {
      any_a8 = true;
    } else {
      const std::uint32_t pf = (x_is_f16 ? 1u : 0u) | (p.is_f16 ? 2u : 0u) | (y_is_f16 ? 4u : 0u);
      if (qgemm_needs_prescale(stream.using_metal4(), m, p.out_features, p.in_features, p.bits, p.group_size, 0u, pf, p.w_off)) {
        any_pre = true;
      } else if (wants_t16 && p.bits > 0u &&
                 qgemm_a9_reg_eligible(m, p.in_features, p.bits, p.group_size, p.w_off)) {
        any_a9_t16 = true;
      }
    }
  }
  const bool reuse_a8 = any_a8 && !any_pre;
  const bool do_a9_t16 = !any_pre && !any_a8 && any_a9_t16 && (parts[0].in_features % 64u) == 0u;
  if (reuse_a8) {
    encode_quantize_x_i8_blk64(stream, x, tmp.a8_x, tmp.a8_sc, tmp.a8_sum, m, parts[0].in_features, x_is_f16);
    stream.barrier();
  } else if (any_pre) {
    encode_prescale_x(stream, x, tmp.x_mma, tmp.x_unscale, m, parts[0].in_features, x_is_f16);
    stream.barrier();
  } else if (do_a9_t16) {
    encode_table16_x(stream, x, tmp.x_mma, tmp.x_unscale, m, parts[0].in_features, x_is_f16);
    stream.barrier();
  }
  std::uint32_t col_off = 0u;
  for (const auto& p : parts) {
    encode_q4_linear_prefill(stream, arena, p, x, y, m, tmp, x_is_f16, y_is_f16,
        any_pre || do_a9_t16, reuse_a8, total_n, col_off);
    col_off += p.out_features;
  }
}

void encode_q4_hc_prefill(
    OxilCommandStream& stream, OxilArena& arena, const Qwen4HcDesc& hc,
    const Qwen4PrefillScratch& psc, const BufRef& hyper_in,
    const BufRef* pending_branch, const BufRef* pending_inj,
    const BufRef& hyper_out, const BufRef& inj_out,
    std::uint32_t M, std::uint32_t H, std::uint32_t HC, float eps, bool act_f16,
    bool emit_updated, std::int32_t tap_slot, std::uint32_t total_taps, std::uint32_t tap_mode) {
  if (M == 1u) {
    encode_q4_hc_block(stream, arena, hc, psc.l1_sc, hyper_in, pending_branch, pending_inj,
        hyper_out, inj_out, 1u, H, HC, eps, act_f16, emit_updated, tap_slot, total_taps, tap_mode, 0xFFFFFFFFu);
    return;
  }
  Q4HcNormParamsPre np{M, H, HC, hc.norm_groups, pending_branch ? 1u : 0u, emit_updated ? 1u : 0u, eps, 0xFFFFFFFFu};
  stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_inject_norm", act_f16));
  stream.set_buffer(hyper_in, 0);
  stream.set_buffer(pending_branch ? *pending_branch : hyper_in, 1);
  stream.set_buffer(pending_inj ? *pending_inj : hyper_in, 2);
  stream.set_buffer(BufRef{hc.hc_norm_buf, hc.hc_norm_off, 0}, 3);
  stream.set_buffer(hyper_out, 4); stream.set_buffer(psc.hc_normed, 5);
  stream.set_buffer(psc.oracle_ref, 6); stream.set_buffer(psc.tmp_aux.x_unscale, 7);
  stream.set_bytes(&np, sizeof(np), 8);
  stream.dispatch(MTLSizeMake(1, M * HC, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();

  encode_q4_linear_parts_prefill(stream, arena, hc.down_proj, psc.hc_normed, psc.hc_raw_down, M, psc.tmp_aux, act_f16, act_f16);
  stream.barrier();

  Q4HcDownParamsPre dp{M, hc.hc_lowrank, HC, hc.has_fused_inject ? 1u : 0u};
  const std::uint32_t stride = hc.hc_lowrank + (hc.has_fused_inject ? HC : 0u);
  stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_down_silu_inject", act_f16));
  stream.set_buffer(psc.hc_raw_down, 0); stream.set_buffer(psc.hc_mix, 1);
  stream.set_buffer(inj_out, 2); stream.set_bytes(&dp, sizeof(dp), 3);
  stream.dispatch(MTLSizeMake((stride + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();

  encode_q4_linear_prefill(stream, arena, hc.up_proj, psc.hc_mix, psc.hc_up, M, psc.tmp_aux, act_f16, act_f16);
  stream.barrier();

  Q4HcMixParamsPre mp{M, H, HC, tap_slot, total_taps, tap_mode, 0u, 0u};
  stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_mix_streams", act_f16));
  stream.set_buffer(psc.hc_up, 0); stream.set_buffer(psc.hc_normed, 1);
  stream.set_buffer(emit_updated ? hyper_out : hyper_in, 2);
  stream.set_buffer(psc.mixed_in, 3); stream.set_buffer(psc.taps_out, 4); stream.set_bytes(&mp, sizeof(mp), 5);
  stream.dispatch(MTLSizeMake((H + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
}

Qwen4StepOut oxil_metal_qwen4_prefill_chunk(
    const Qwen4PlanDesc& plan, rust::Slice<const Qwen4LayerCacheDesc> caches,
    rust::Slice<const Qwen4PrefillCapDesc> caps, rust::Slice<const std::uint32_t> tok_ids,
    std::uint64_t ple_emb_buf, std::uint64_t ple_emb_off, bool ple_emb_is_f16,
    rust::Slice<const std::uint16_t> ple_emb_inline, rust::Slice<const std::uint32_t> tap_layers,
    std::uint64_t taps_out_buf, std::uint64_t taps_out_off,
    std::uint64_t logits_out_buf, std::uint64_t logits_out_off,
    std::uint64_t hidden_out_buf, std::uint64_t hidden_out_off, const Qwen4PrefillOpts& opts) {
  const std::uint32_t n_layers = static_cast<std::uint32_t>(plan.layers.size());
  const std::uint32_t M = static_cast<std::uint32_t>(tok_ids.size());
  if (n_layers == 0u || caches.size() != n_layers || M == 0u || M > 512u ||
      (!caps.empty() && caps.size() != n_layers) ||
      plan.hc_count == 0u || plan.hc_count > 8u || plan.final_hc.hc_lowrank + plan.hc_count > 1024u) {
    throw std::invalid_argument("oxil_metal_qwen4_prefill_chunk invalid geometry");
  }

  @autoreleasepool {
    @try {
    auto& rt = qwen4_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.wait_commit();

    const std::uint32_t H = plan.hidden_size, HC = plan.hc_count, V = plan.vocab_size;
    const bool f16 = plan.act_is_f16, has_caps = !caps.empty();
    const std::uint32_t total_taps = static_cast<std::uint32_t>(tap_layers.size());
    const PrefillDims d = validate_and_scan_prefill(plan, caches, tok_ids, ple_emb_buf, ple_emb_inline);

    const std::uint64_t M64 = M, H64 = H, HC64 = HC, n_blks_gdn = (M64 + 15ULL) / 16ULL;
    const std::uint64_t lin_tmp_b = linear_tmp_bytes(M, d.max_k);
    const std::uint64_t ple_u_b = align256(M64 * (HC64 + 1ULL) * H64 * 2ULL) + 2ULL * align256(M64 * HC64 * H64 * 2ULL);
    const std::uint64_t hc_u_b = 2ULL * align256(M64 * HC64 * H64 * 2ULL) + 2ULL * align256(M64 * 1024ULL * 2ULL);
    const std::uint64_t gdn_u_b = align256(M64 * d.max_gdn_fs * 2ULL) + 2ULL * align256(M64 * d.max_gdn_hk * 128ULL * 2ULL)
        + 2ULL * align256(M64 * d.max_gdn_hv * 128ULL * 2ULL) + align256(M64 * d.max_gdn_hv * 4ULL)
        + align256(M64 * d.max_gdn_hv * 2ULL) + align256(std::uint64_t(d.max_gdn_hv) * n_blks_gdn * 544ULL * 4ULL);
    const std::uint64_t moe_u_b = align256(M64 * d.max_topk * H64 * 2ULL) + align256(M64 * d.max_topk * d.max_ni * 2ULL)
        + align256(M64 * 2ULL * d.max_sh_ni * 2ULL) + align256(M64 * d.max_sh_ni * 2ULL) + align256(M64 * H64 * 2ULL)
        + align256(M64 * 520ULL * 2ULL) + align256(M64 * 16ULL * 2ULL) + align256(M64 * 2ULL)
        + 3ULL * align256(M64 * d.max_topk * 4ULL) + align256((M64 * d.max_topk + d.max_ne) * 8ULL) + 256ULL;
    const std::uint64_t l1_sc_min_b = 2ULL * align256(HC64 * H64 * 2ULL) + align256(288ULL * d.max_ni * 2ULL)
        + align256(288ULL * H64 * 2ULL) + align256(3ULL * d.max_sh_ni * 2ULL) + (256ULL << 10);
    const std::uint64_t qsa_min_u_b = align256(M64 * d.max_btopk * 4ULL) + align256(M64 * 1024ULL * 4ULL) + (8ULL << 20);
    const std::uint64_t union_bytes = std::max({
        ple_u_b, hc_u_b, gdn_u_b, moe_u_b, lin_tmp_b, l1_sc_min_b, qsa_min_u_b, 32ULL << 20});
    const std::uint64_t qsa_aux_b = align256(M64 * d.max_qsa_fs * 2ULL)
        + 2ULL * align256(std::uint64_t(d.max_nq) * M64 * d.max_hd * 2ULL)
        + align256(std::uint64_t(d.max_idx_h) * M64 * 128ULL * 2ULL) + align256(M64 * 128ULL * 2ULL);
    const std::uint64_t aux_bytes = std::max({qsa_aux_b, align256(M64 * d.max_gdn_hv * 128ULL * 2ULL), lin_tmp_b});
    const std::uint64_t persist_bytes = 2ULL * align256(M64 * HC64 * H64 * 2ULL) + 2ULL * align256(M64 * HC64 * 2ULL)
        + 3ULL * align256(M64 * H64 * 2ULL) + align256(16ULL * 32ULL * 260ULL * 4ULL)
        + ((taps_out_buf == 0ULL && total_taps > 0u) ? align256(M64 * total_taps * H64 * 2ULL) : 256ULL);
    const std::uint32_t L_head_max = opts.only_last_head ? 1u : M;
    const std::uint64_t lm_extra_b = std::uint64_t(L_head_max) * ((V + 15u) / 16u) * 8ULL
        + ((logits_out_buf == 0ULL && opts.is_final_chunk && !(plan.lm_head.kind == 1u && plan.lm_head.bits > 0u))
               ? std::uint64_t(L_head_max) * V * 2ULL : 0ULL);
    const std::uint64_t priv_need = persist_bytes + union_bytes + aux_bytes + lm_extra_b + (2ULL << 20);
    const std::uint64_t argmax_b = align256(M64 * 4ULL + 128ULL), tok_b = align256(M64 * 4ULL);
    const std::uint64_t inline_ple_b = static_cast<std::uint64_t>(ple_emb_inline.size()) * 2ULL;
    const std::uint64_t shared_need = std::max<std::uint64_t>(64ULL << 10, argmax_b + tok_b + align256(inline_ple_b));

    OxilArena& arena = rt.ensure_arena(priv_need, shared_need);
    rt.ensure_plan_pinned(plan);

    const BufRef argmax_shared = arena.shared_ref(0ULL, argmax_b);
    std::memcpy(arena.shared_ptr(argmax_b), tok_ids.data(), static_cast<std::size_t>(M) * sizeof(std::uint32_t));
    const BufRef tok_ids_shared = arena.shared_ref(argmax_b, M64 * 4ULL);
    std::uint64_t eff_ple_buf = ple_emb_buf, eff_ple_off = ple_emb_off, step_ple_buf = ple_emb_buf;
    if (eff_ple_buf == 0ULL && inline_ple_b > 0ULL) {
      std::memcpy(arena.shared_ptr(argmax_b + tok_b), ple_emb_inline.data(), static_cast<std::size_t>(inline_ple_b));
      const BufRef ple_sh = arena.shared_ref(argmax_b + tok_b, inline_ple_b);
      eff_ple_buf = ple_sh.mtl_buf; eff_ple_off = ple_sh.offset; step_ple_buf = 0ULL;
    }

    const Qwen4PrefillScratch psc = bind_prefill_scratch(
        arena, d, M, H, HC, total_taps, taps_out_buf, taps_out_off, argmax_shared, union_bytes, aux_bytes);
    rt.snap.gen = 0ULL;
    oxil_qwen4_batch_spec_invalidate();

    OxilCommandStream& kick_ref = rt.ensure_kick(opts.prefer_metal4);
    OxilCommandStream& body_ref = rt.ensure_body(opts.prefer_metal4);
    const bool both_m4 = kick_ref.using_metal4() && body_ref.using_metal4();
    const std::uint32_t kick_end = (n_layers >= 8u) ? 4u : 0u;
    OxilCommandStream& kick_stream = both_m4 ? kick_ref : rt.ensure_kick(false);
    OxilCommandStream& body_stream = both_m4 ? body_ref : rt.ensure_body(false);
    struct DualStreamGuard {
      OxilCommandStream *k, *b; bool armed = true;
      ~DualStreamGuard() { if (!armed) return; if (b) b->abort(); if (k) k->abort(); }
    } stream_guard{(kick_end > 0u) ? &kick_stream : nullptr, &body_stream};

    if (kick_end > 0u) {
      kick_stream.begin(); body_stream.begin();
      if (both_m4) body_stream.barrier_queue_dispatch();
      attach_prefill_residency(rt, kick_stream, &body_stream, caches, caps, step_ple_buf, logits_out_buf, hidden_out_buf, taps_out_buf);
    } else {
      body_stream.begin();
      attach_prefill_residency(rt, body_stream, nullptr, caches, caps, step_ple_buf, logits_out_buf, hidden_out_buf, taps_out_buf);
    }
    OxilCommandStream* cur_s = (kick_end > 0u) ? &kick_stream : &body_stream;

    encode_q4_embed_prefill(*cur_s, plan, tok_ids_shared, M, psc.hyper_a);
    auto find_tap_slot = [&](std::uint32_t target_layer) -> std::int32_t {
      for (std::uint32_t i = 0u; i < total_taps; ++i) if (tap_layers[i] == target_layer) return std::int32_t(i);
      return -1;
    };

    BufRef cur_hyper = psc.hyper_a, alt_hyper = psc.hyper_b;
    bool has_pending = false, did_tail_head = false;
    std::uint32_t argmax_count = 0u;
    const std::uint64_t row_hyper_off = std::uint64_t(M - 1u) * HC64 * H64 * 2ULL;
    const std::uint64_t row_h_off = std::uint64_t(M - 1u) * H64 * 2ULL;
    const std::uint64_t row_inj_off = std::uint64_t(M - 1u) * HC64 * 2ULL;

    for (std::uint32_t li = 0u; li < n_layers; ++li) {
      if (kick_end > 0u && li == kick_end) { kick_stream.commit(); cur_s = &body_stream; }
      const auto& ly = plan.layers[li]; const auto& lc = caches[li];
      const Qwen4PrefillCapDesc* cap = has_caps ? &caps[li] : nullptr;

      if (ly.ple.present && eff_ple_buf != 0ULL) {
        encode_q4_ple_prefill(*cur_s, arena, plan, ly, lc, psc, cur_hyper, alt_hyper, has_pending,
            M, eff_ple_buf, eff_ple_off, ple_emb_is_f16);
      }
      const std::int32_t tap_slot = (li > 0u) ? find_tap_slot(li - 1u) : -1;
      encode_q4_hc_prefill(*cur_s, arena, ly.attn_hc, psc, cur_hyper,
          has_pending ? &psc.mlp_out : nullptr, has_pending ? &psc.inj_b : nullptr,
          alt_hyper, psc.inj_a, M, H, HC, plan.rms_norm_eps, f16, true, tap_slot, total_taps, opts.tap_mode);
      std::swap(cur_hyper, alt_hyper);

      if (!ly.is_full_attn) {
        encode_q4_gdn_prefill(*cur_s, arena, plan, ly, lc, opts.capture_gdn ? cap : nullptr, psc, M, opts.seam_tokens);
      } else {
        encode_q4_qsa_prefill(*cur_s, arena, plan, ly, lc, opts.capture_qsa ? cap : nullptr, psc, M, opts.capture_qsa);
      }

      // Final-Layer Last-Token MoE Skip (bit-identical: all layers' KV/GDN/PLE caches are committed!).
      const bool can_skip_final_mlp = (li == n_layers - 1u) && opts.only_last_head
          && !opts.disable_final_skip && (find_tap_slot(li) < 0);
      if (can_skip_final_mlp) {
        if (!opts.is_final_chunk) { did_tail_head = true; break; }
        const BufRef h_in_1{cur_hyper.mtl_buf, cur_hyper.offset + row_hyper_off, HC64 * H64 * 2ULL};
        const BufRef h_alt_1{alt_hyper.mtl_buf, alt_hyper.offset + row_hyper_off, HC64 * H64 * 2ULL};
        const BufRef br_1{psc.branch_out.mtl_buf, psc.branch_out.offset + row_h_off, H64 * 2ULL};
        const BufRef inj_a_1{psc.inj_a.mtl_buf, psc.inj_a.offset + row_inj_off, HC64 * 2ULL};
        const BufRef inj_b_1{psc.inj_b.mtl_buf, psc.inj_b.offset, HC64 * 2ULL};
        encode_q4_hc_block(*cur_s, arena, ly.mlp_hc, psc.l1_sc, h_in_1, &br_1, &inj_a_1,
            h_alt_1, inj_b_1, 1u, H, HC, plan.rms_norm_eps, f16, true, -1, total_taps, opts.tap_mode, 0xFFFFFFFFu);
        encode_q4_moe_block(*cur_s, arena, plan, ly, psc.l1_sc, 1u);
        const BufRef final_dst_1 = (hidden_out_buf != 0ULL) ? BufRef{hidden_out_buf, hidden_out_off, HC64 * H64 * 2ULL} : h_in_1;
        encode_q4_hc_block(*cur_s, arena, plan.final_hc, psc.l1_sc, h_alt_1, &psc.mlp_out, &inj_b_1,
            final_dst_1, psc.inj_a, 1u, H, HC, plan.rms_norm_eps, f16, hidden_out_buf != 0ULL, -1, total_taps, opts.tap_mode, 0xFFFFFFFFu);
        if (logits_out_buf != 0ULL || opts.compute_argmax) {
          encode_q4_lm_head_prefill(*cur_s, arena, plan, psc, psc.mixed_in, 1u, logits_out_buf, logits_out_off, argmax_shared, opts.compute_argmax);
          if (opts.compute_argmax) argmax_count = 1u;
        }
        did_tail_head = true;
        break;
      }

      encode_q4_hc_prefill(*cur_s, arena, ly.mlp_hc, psc, cur_hyper, &psc.branch_out, &psc.inj_a,
          alt_hyper, psc.inj_b, M, H, HC, plan.rms_norm_eps, f16, true, -1, total_taps, opts.tap_mode);
      std::swap(cur_hyper, alt_hyper);
      encode_q4_moe_prefill(*cur_s, arena, plan, ly, psc, M);
      has_pending = true;
    }

    if (!did_tail_head) {
      const std::int32_t last_tap = find_tap_slot(n_layers - 1u);
      const bool need_head = opts.is_final_chunk && (logits_out_buf != 0ULL || opts.compute_argmax);
      const bool need_full_final = (hidden_out_buf != 0ULL && !opts.only_last_head) || (last_tap >= 0)
          || (need_head && !opts.only_last_head);
      if (need_full_final) {
        const bool write_full_hidden = (hidden_out_buf != 0ULL) && !opts.only_last_head;
        const BufRef final_dst = write_full_hidden
            ? BufRef{hidden_out_buf, hidden_out_off, M64 * HC64 * H64 * 2ULL} : alt_hyper;
        const bool emit_final = write_full_hidden || (last_tap >= 0 && opts.tap_mode == 1u);
        encode_q4_hc_prefill(*cur_s, arena, plan.final_hc, psc, cur_hyper,
            has_pending ? &psc.mlp_out : nullptr, has_pending ? &psc.inj_b : nullptr,
            final_dst, psc.inj_a, M, H, HC, plan.rms_norm_eps, f16, emit_final, last_tap, total_taps, opts.tap_mode);
        if (hidden_out_buf != 0ULL && opts.only_last_head) {
          const BufRef h_in_1{cur_hyper.mtl_buf, cur_hyper.offset + row_hyper_off, HC64 * H64 * 2ULL};
          const BufRef m_1{psc.mlp_out.mtl_buf, psc.mlp_out.offset + row_h_off, H64 * 2ULL};
          const BufRef inj_1{psc.inj_b.mtl_buf, psc.inj_b.offset + row_inj_off, HC64 * 2ULL};
          const BufRef final_dst_1{hidden_out_buf, hidden_out_off, HC64 * H64 * 2ULL};
          encode_q4_hc_block(*cur_s, arena, plan.final_hc, psc.l1_sc, h_in_1,
              has_pending ? &m_1 : nullptr, has_pending ? &inj_1 : nullptr,
              final_dst_1, psc.inj_a, 1u, H, HC, plan.rms_norm_eps, f16, true, -1, total_taps, opts.tap_mode, 0xFFFFFFFFu);
        }
        if (need_head) {
          const std::uint32_t L_h = opts.only_last_head ? 1u : M;
          const BufRef x_h = opts.only_last_head
              ? BufRef{psc.mixed_in.mtl_buf, psc.mixed_in.offset + row_h_off, H64 * 2ULL} : psc.mixed_in;
          encode_q4_lm_head_prefill(*cur_s, arena, plan, psc, x_h, L_h, logits_out_buf, logits_out_off, argmax_shared, opts.compute_argmax);
          if (opts.compute_argmax) argmax_count = L_h;
        }
      } else if (need_head || hidden_out_buf != 0ULL) {
        const BufRef h_in_1{cur_hyper.mtl_buf, cur_hyper.offset + row_hyper_off, HC64 * H64 * 2ULL};
        const BufRef h_alt_1{alt_hyper.mtl_buf, alt_hyper.offset + row_hyper_off, HC64 * H64 * 2ULL};
        const BufRef m_1{psc.mlp_out.mtl_buf, psc.mlp_out.offset + row_h_off, H64 * 2ULL};
        const BufRef inj_1{psc.inj_b.mtl_buf, psc.inj_b.offset + row_inj_off, HC64 * 2ULL};
        const BufRef final_dst_1 = (hidden_out_buf != 0ULL)
            ? BufRef{hidden_out_buf, hidden_out_off, HC64 * H64 * 2ULL} : h_alt_1;
        encode_q4_hc_block(*cur_s, arena, plan.final_hc, psc.l1_sc, h_in_1,
            has_pending ? &m_1 : nullptr, has_pending ? &inj_1 : nullptr,
            final_dst_1, psc.inj_a, 1u, H, HC, plan.rms_norm_eps, f16, hidden_out_buf != 0ULL, -1, total_taps, opts.tap_mode, 0xFFFFFFFFu);
        if (need_head) {
          encode_q4_lm_head_prefill(*cur_s, arena, plan, psc, psc.mixed_in, 1u, logits_out_buf, logits_out_off, argmax_shared, opts.compute_argmax);
          if (opts.compute_argmax) argmax_count = 1u;
        }
      }
    }

    if (kick_end > 0u && !both_m4) body_stream.wait_for(kick_stream);
    body_stream.commit_and_wait();
    if (kick_end > 0u) kick_stream.wait_and_check_committed();
    stream_guard.armed = false;
    rt.transient_res.clear_step();

    Qwen4StepOut out;
    if (argmax_count > 0u) {
      out.argmax_tokens.reserve(argmax_count);
      const auto* ids_p = static_cast<const std::uint32_t*>(arena.shared_ptr(0ULL));
      for (std::uint32_t i = 0u; i < argmax_count; ++i) out.argmax_tokens.push_back(ids_p[i]);
    }
    out.taps_mtl_buf = (total_taps > 0u) ? psc.taps_out.mtl_buf : 0ULL;
    out.taps_offset = (total_taps > 0u) ? psc.taps_out.offset : 0ULL;
    out.taps_is_f16 = f16;
    out.snap_gen = 0ULL;
    return out;
    } @catch (NSException* ex) {
      throw std::runtime_error(
          std::string("oxil_metal_qwen4_prefill_chunk NSException: ") +
          (ex.reason.UTF8String ? ex.reason.UTF8String : "unknown"));
    }
  }
}

}  // namespace oxil::metal
