#import "oxil_qwen4.hpp"
#import "shaders/qwen4_gdn.hpp"
#import "shaders/qwen4_hc_fused.hpp"
#import "shaders/qwen4_hc_ple.hpp"
#import "shaders/qwen4_moe.hpp"
#import "shaders/qwen4_moe_nax.hpp"
#import "shaders/qwen4_qsa_attn.hpp"
#import "shaders/qwen4_qsa_prep.hpp"
#import "shaders/qwen4_qsa_select.hpp"

#include <string>
#include <unordered_map>

namespace oxil::metal {

namespace {

inline std::uint64_t hash_pso_tag(const char* fn, std::uint64_t salt) noexcept {
  std::uint64_t h = 14695981039346656037ULL ^ salt;
  for (const char* p = fn; *p; ++p) {
    h ^= static_cast<std::uint8_t>(*p);
    h *= 1099511628211ULL;
  }
  return h;
}

}  // namespace

id<MTLComputePipelineState> get_q4_hc_pso(const char* fn, bool act_is_f16) {
  const std::uint64_t h = hash_pso_tag(fn, act_is_f16 ? 0x11ULL : 0x10ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4hc19_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_hc_ple_source(bf16, act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_hc_fused_pso(
    const char* fn, bool act_is_f16, std::uint32_t bd, std::uint32_t gd,
    std::uint32_t bu, std::uint32_t gu, bool is_l16) {
  const std::uint64_t salt = (act_is_f16 ? 1ULL : 0ULL)
      | (is_l16 ? 2ULL : 0ULL)
      | (static_cast<std::uint64_t>(bd) << 4u)
      | (static_cast<std::uint64_t>(gd) << 12u)
      | (static_cast<std::uint64_t>(bu) << 24u)
      | (static_cast<std::uint64_t>(gu) << 32u)
      | 0x6000000000000000ULL;
  const std::uint64_t h = hash_pso_tag(fn, salt);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4hcf25_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"))
      + (is_l16 ? "_l16" : "")
      + "_d" + std::to_string(bd) + "_" + std::to_string(gd)
      + "_u" + std::to_string(bu) + "_" + std::to_string(gu);
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_hc_fused_source(
        bf16, act_is_f16, static_cast<int>(bd), static_cast<int>(gd),
        static_cast<int>(bu), static_cast<int>(gu), is_l16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_gdn_pso(const char* fn, bool act_is_f16) {
  const std::uint64_t h = hash_pso_tag(fn, act_is_f16 ? 0x21ULL : 0x20ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4gdn19_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_gdn_source(bf16, act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_qsa_prep_pso(const char* fn, bool act_is_f16) {
  const std::uint64_t h = hash_pso_tag(fn, act_is_f16 ? 0x31ULL : 0x30ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4qp17_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_qsa_prep_source(bf16, act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_qsa_select_pso(const char* fn, bool act_is_f16) {
  const std::uint64_t h = hash_pso_tag(fn, act_is_f16 ? 0x33ULL : 0x32ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4qs22_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_qsa_select_source(bf16, act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_qsa_attn_pso(const char* fn, bool act_is_f16) {
  const std::uint64_t h = hash_pso_tag(fn, act_is_f16 ? 0x41ULL : 0x40ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4qa24_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"));
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_qsa_attn_source(bf16, act_is_f16);
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_moe_pso(
    const char* fn, bool act_is_f16, std::uint32_t br, std::uint32_t gr,
    std::uint32_t bs, std::uint32_t gs) {
  const std::uint64_t salt = (act_is_f16 ? 1ULL : 0ULL)
      | (static_cast<std::uint64_t>(br) << 4u)
      | (static_cast<std::uint64_t>(gr) << 12u)
      | (static_cast<std::uint64_t>(bs) << 24u)
      | (static_cast<std::uint64_t>(gs) << 32u)
      | 0x5000000000000000ULL;
  const std::uint64_t h = hash_pso_tag(fn, salt);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("q4moe27_") + fn + (act_is_f16 ? "_f16" : (bf16 ? "_bf9" : "_bf7"))
      + "_r" + std::to_string(br) + "_" + std::to_string(gr)
      + "_s" + std::to_string(bs) + "_" + std::to_string(gs);
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_moe_source(
        bf16, act_is_f16, static_cast<int>(br), static_cast<int>(gr),
        static_cast<int>(bs), static_cast<int>(gs));
    pso = ctx.get_pipeline(key, src.c_str(), fn, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_q4_moe_nax_pso(
    const char* fn, bool act_is_f16, std::uint32_t br, std::uint32_t gr,
    std::uint32_t bs, std::uint32_t gs) {
  const std::uint64_t salt = (act_is_f16 ? 1ULL : 0ULL)
      | (static_cast<std::uint64_t>(br) << 4u)
      | (static_cast<std::uint64_t>(gr) << 12u)
      | (static_cast<std::uint64_t>(bs) << 24u)
      | (static_cast<std::uint64_t>(gs) << 32u)
      | 0x7000000000000000ULL;
  const std::uint64_t h = hash_pso_tag(fn, salt);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;
  auto& ctx = OxilContext::instance();
  const std::string key = std::string("q4moenax1_") + fn + (act_is_f16 ? "_f16" : "_bf16")
      + "_r" + std::to_string(br) + "_" + std::to_string(gr)
      + "_s" + std::to_string(bs) + "_" + std::to_string(gs);
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qwen4_moe_nax_source(
        act_is_f16, static_cast<int>(br), static_cast<int>(gr),
        static_cast<int>(bs), static_cast<int>(gs));
    pso = ctx.get_pipeline(key, src.c_str(), fn, 40u);
  }
  tl_cache.emplace(h, pso);
  return pso;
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
          if (!get_q4_hc_fused_pso("oxil_q4_hc_down_splitk_mma", f16, 4u, 64u, 4u, 64u, false)) return false;
          if (!get_q4_hc_fused_pso("oxil_q4_hc_down_splitk_mma", f16, 4u, 64u, 4u, 64u, true)) return false;
          if (!get_q4_hc_fused_pso("oxil_q4_hc_reduce_silu_mma", f16, 4u, 64u, 4u, 64u, false)) return false;
          if (!get_q4_hc_fused_pso("oxil_q4_hc_up_mix_mma", f16, 4u, 64u, 4u, 64u, false)) return false;
          if (!get_q4_hc_fused_pso("oxil_q4_hc_up_mix_mma", f16, 4u, 64u, 4u, 64u, true)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_prep", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_prep_d128", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_verify", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_verify_s3", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_verify_l8", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_verify_l16_lin", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_verify_tree_s1_l8", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_verify_tree_s1_l16", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_norm_gate", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_norm_gate_d128", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_commit_state", f16)) return false;
          if (!get_q4_gdn_pso("oxil_q4_gdn_commit_conv", f16)) return false;
          if (!get_q4_qsa_prep_pso("oxil_q4_qsa_prep_scatter", f16)) return false;
          if (!get_q4_qsa_prep_pso("oxil_q4_qsa_gate", f16)) return false;
          if (!get_q4_qsa_prep_pso("oxil_q4_qsa_pool_step", f16)) return false;
          if (!get_q4_qsa_prep_pso("oxil_q4_qsa_compact_alt", f16)) return false;
          if (!get_q4_qsa_select_pso("oxil_q4_qsa_score_blocks", f16)) return false;
          if (!get_q4_qsa_select_pso("oxil_q4_qsa_score_blocks_mma", f16)) return false;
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
          if (!get_q4_moe_pso("oxil_q4_moe_gu_big16", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_down_small", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_down_big", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_down_big16", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_down_combine_l1", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_combine", f16, 4u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_gu_small", f16, 0u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_gu_big", f16, 0u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_gu_big16", f16, 0u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_down_small", f16, 0u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_down_big", f16, 0u, 64u, 4u, 64u)) return false;
          if (!get_q4_moe_pso("oxil_q4_moe_down_big16", f16, 0u, 64u, 4u, 64u)) return false;
          if (OxilContext::instance().caps().has_metal4_nax) {
            for (const char* fn : {"oxil_q4_moe_gu_big_nax", "oxil_q4_moe_gu_big16_nax",
                                   "oxil_q4_moe_down_big_nax", "oxil_q4_moe_down_big16_nax"}) {
              if (!get_q4_moe_nax_pso(fn, f16, 4u, 64u, 4u, 64u)) return false;
            }
          }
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

void oxil_metal_qwen4_warmup_sparse(bool act_is_f16) {
  @autoreleasepool {
    (void)get_q4_qsa_select_pso("oxil_q4_qsa_score_blocks", act_is_f16);
    (void)get_q4_qsa_select_pso("oxil_q4_qsa_score_blocks_mma", act_is_f16);
    (void)get_q4_qsa_select_pso("oxil_q4_qsa_score_pages", act_is_f16);
    (void)get_q4_qsa_select_pso("oxil_q4_qsa_score_cand", act_is_f16);
    (void)get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", act_is_f16);
    (void)get_q4_qsa_attn_pso("oxil_q4_qsa_attn_tq4_p1", act_is_f16);
    (void)get_q4_qsa_attn_pso("oxil_q4_qsa_attn_dense_gqa8_p1", act_is_f16);
    (void)get_q4_qsa_attn_pso("oxil_q4_qsa_attn_dense_p1", act_is_f16);
    (void)get_q4_qsa_attn_pso("oxil_q4_qsa_attn_p2", act_is_f16);
    OxilContext::instance().flush_binary_archive();
  }
}

}  // namespace oxil::metal
