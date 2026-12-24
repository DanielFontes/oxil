#pragma once

#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace oxil::metal::dflash {

inline void collect_raw_buf(
    std::vector<std::uint64_t>& dst, std::unordered_set<std::uint64_t>& seen, std::uint64_t raw) {
  if (raw != 0ULL && seen.insert(raw).second) dst.push_back(raw);
}
inline void collect_linear(
    std::vector<std::uint64_t>& dst, std::unordered_set<std::uint64_t>& seen, const DFlashLinearDesc& lin) {
  collect_raw_buf(dst, seen, lin.w_buf);
  if (lin.kind == 1u && lin.bits > 0u) { collect_raw_buf(dst, seen, lin.s_buf); collect_raw_buf(dst, seen, lin.b_buf); }
  else if (lin.kind >= 2u) {
    collect_raw_buf(dst, seen, lin.rscale_buf); collect_raw_buf(dst, seen, lin.isign_buf);
    collect_raw_buf(dst, seen, lin.osign_buf); collect_raw_buf(dst, seen, lin.expert_codes_buf);
    collect_raw_buf(dst, seen, lin.word_offsets_buf);
  }
}
inline void collect_conv(
    std::vector<std::uint64_t>& dst, std::unordered_set<std::uint64_t>& seen, const DFlashConvDesc& conv) {
  if (!conv.present) return;
  collect_raw_buf(dst, seen, conv.base_s0_buf); collect_raw_buf(dst, seen, conv.base_s1_buf);
  collect_linear(dst, seen, conv.kernel_proj);
}

// Persistent reusable arena + Metal 3/4 streams + self-contained transient residency set (zero per-step alloc!).
struct DFlashRuntime {
  std::mutex mu;
  std::unique_ptr<OxilArena> arena;
  std::unique_ptr<OxilCommandStream> stream_m3;
  std::unique_ptr<OxilCommandStream> stream_m4;
  std::uint64_t pinned_embed = 0;
  std::uint64_t pinned_lm = 0;
  std::uint64_t pinned_norm = 0;
  std::uint64_t pinned_epoch = 0;
  std::uint64_t pinned_ctx_buf = 0;
  std::vector<std::uint64_t> dflash_weight_bufs;
  OxilTransientResidency transient_res;

  OxilArena& ensure_arena(std::uint64_t private_need, std::uint64_t shared_need) {
    if (!arena || arena->private_capacity() < private_need ||
        arena->shared_capacity() < shared_need) {
      const std::uint64_t cur_p = arena ? arena->private_capacity() : 0ULL;
      const std::uint64_t cur_s = arena ? arena->shared_capacity() : 0ULL;
      const std::uint64_t alloc_p =
          ((std::max(private_need, cur_p * 2ULL) + (4ULL << 20) - 1ULL) & ~((4ULL << 20) - 1ULL));
      const std::uint64_t alloc_s = std::max(shared_need, cur_s * 2ULL);
      if (arena) {
        transient_res.clear();
        pinned_ctx_buf = 0ULL;
      }
      arena = std::make_unique<OxilArena>(OxilContext::instance().device(), alloc_p, alloc_s);
    }
    arena->reset_scratch();
    return *arena;
  }

  OxilCommandStream& ensure_stream(bool prefer_metal4) {
    auto& ctx = OxilContext::instance();
    if (prefer_metal4 && ctx.caps().has_metal4_queue && ctx.caps().has_residency_set) {
      if (!stream_m4) stream_m4 = std::make_unique<OxilCommandStream>(true, false);
      return *stream_m4;
    }
    if (!stream_m3) stream_m3 = std::make_unique<OxilCommandStream>(false);
    return *stream_m3;
  }

  void ensure_plan_pinned(const DFlashPlanDesc& plan) {
    const std::uint64_t cur_epoch = OxilContext::instance().weight_residency_epoch();
    if (pinned_epoch == cur_epoch && !dflash_weight_bufs.empty() &&
        pinned_embed == plan.embed_tokens.w_buf &&
        pinned_lm == plan.lm_head.w_buf && pinned_norm == plan.norm_buf) {
      return;
    }
    dflash_weight_bufs.clear();
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(plan.layers.size() * 24u + 32u);
    collect_linear(dflash_weight_bufs, seen, plan.embed_tokens);
    collect_linear(dflash_weight_bufs, seen, plan.lm_head);
    collect_linear(dflash_weight_bufs, seen, plan.fc);
    collect_raw_buf(dflash_weight_bufs, seen, plan.hidden_norm_buf);
    collect_raw_buf(dflash_weight_bufs, seen, plan.norm_buf);
    collect_linear(dflash_weight_bufs, seen, plan.sel_hidden_proj);
    collect_raw_buf(dflash_weight_bufs, seen, plan.sel_pred_cb_buf);
    collect_raw_buf(dflash_weight_bufs, seen, plan.sel_succ_cb_buf);
    for (const auto& layer : plan.layers) {
      collect_raw_buf(dflash_weight_bufs, seen, layer.input_ln_buf); collect_raw_buf(dflash_weight_bufs, seen, layer.post_attn_ln_buf);
      collect_raw_buf(dflash_weight_bufs, seen, layer.q_norm_buf); collect_raw_buf(dflash_weight_bufs, seen, layer.k_norm_buf);
      collect_conv(dflash_weight_bufs, seen, layer.attn_conv); collect_conv(dflash_weight_bufs, seen, layer.mlp_conv);
      collect_linear(dflash_weight_bufs, seen, layer.qkv_proj); collect_linear(dflash_weight_bufs, seen, layer.kv_proj);
      collect_linear(dflash_weight_bufs, seen, layer.o_proj); collect_linear(dflash_weight_bufs, seen, layer.gate_up_proj);
      collect_linear(dflash_weight_bufs, seen, layer.down_proj);
    }
    pinned_embed = plan.embed_tokens.w_buf;
    pinned_lm = plan.lm_head.w_buf;
    pinned_norm = plan.norm_buf;
    pinned_epoch = cur_epoch;
  }

  void attach_transient_residency(
      OxilCommandStream& stream,
      std::uint64_t ctx_hidden_buf,
      rust::Slice<const std::uint64_t> ring_k_bufs,
      rust::Slice<const std::uint64_t> ring_v_bufs) {
    if (!stream.using_metal4()) return;
    std::vector<id<MTLBuffer>> stable;
    std::vector<id<MTLBuffer>> step;
    stable.reserve(dflash_weight_bufs.size() + ring_k_bufs.size() + ring_v_bufs.size() + 6u);
    auto push_raw = [](std::vector<id<MTLBuffer>>& dst, std::uint64_t raw) {
      if (raw != 0ULL) dst.push_back((__bridge id<MTLBuffer>)reinterpret_cast<void*>(raw));
    };
    if (arena) {
      if (arena->private_buf()) stable.push_back(arena->private_buf());
      if (arena->shared_buf()) stable.push_back(arena->shared_buf());
    }
    stream.collect_internal_buffers(stable);
    for (std::uint64_t raw : dflash_weight_bufs) push_raw(stable, raw);
    for (std::uint64_t raw : ring_k_bufs) push_raw(stable, raw);
    for (std::uint64_t raw : ring_v_bufs) push_raw(stable, raw);
    push_raw(stable, pinned_ctx_buf);
    if (ctx_hidden_buf != 0ULL && ctx_hidden_buf != pinned_ctx_buf) push_raw(step, ctx_hidden_buf);
    transient_res.attach(stream, nullptr, stable, step, "oxil.metal.dflash");
  }
};

inline DFlashRuntime& df_runtime() {
  static auto* rt = new DFlashRuntime();
  return *rt;
}

}  // namespace oxil::metal::dflash
