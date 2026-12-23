#import "oxil_qwen4.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace oxil::metal {

namespace {

struct Q4PleCommitParams {
  std::uint32_t width;
  std::uint32_t state_len;
  std::uint32_t keep;
  std::uint32_t pad;
  std::uint32_t commit_idx[16];
};

struct Q4GdnCommitParams {
  std::uint32_t HK;
  std::uint32_t HV;
  std::uint32_t D;
  std::uint32_t keep;
  std::uint32_t has_state;
  std::uint32_t pad0;
  std::uint32_t pad1;
  std::uint32_t pad2;
  std::uint32_t commit_idx[16];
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

struct Q4KvCompactParams {
  std::uint32_t NKV;
  std::uint32_t D;
  std::uint32_t kv_cap;
  std::uint32_t past_len;
  std::uint32_t keep;
  std::uint32_t kv_is_tq4;
  std::uint32_t pad0;
  std::uint32_t pad1;
  std::uint32_t commit_idx[16];
};

struct Q4GatherTapsParams {
  std::uint32_t width;
  std::uint32_t keep;
  std::uint32_t commit_idx[16];
};

const char* kQ4GatherTapsSrc = R"(
#include <metal_stdlib>
using namespace metal;
struct Q4GatherTapsParams { uint width; uint keep; uint commit_idx[16]; };
kernel void oxil_q4_gather_taps(
    const device ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant Q4GatherTapsParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tgp.y;
  const uint c = tgp.x * 256u + tid;
  if (row >= p.keep || c >= p.width) return;
  dst[size_t(row) * size_t(p.width) + size_t(c)] =
      src[size_t(p.commit_idx[row]) * size_t(p.width) + size_t(c)];
}
)";

void pin_raw(std::uint64_t raw) {
  if (raw == 0) return;
  id<MTLBuffer> buf = (__bridge id<MTLBuffer>)reinterpret_cast<void*>(raw);
  OxilContext::instance().pin_weight_buffer(buf);
}

void pin_lin(const DFlashLinearDesc& l) {
  pin_raw(l.w_buf);
  if (l.kind == 1u && l.bits > 0u) {
    pin_raw(l.s_buf);
    pin_raw(l.b_buf);
  } else if (l.kind >= 2u) {
    pin_raw(l.rscale_buf);
    pin_raw(l.isign_buf);
    pin_raw(l.osign_buf);
    pin_raw(l.expert_codes_buf);
    pin_raw(l.word_offsets_buf);
  }
}

void pin_parts(const rust::Vec<DFlashLinearDesc>& ps) {
  for (const auto& l : ps) pin_lin(l);
}

void pin_hc(const Qwen4HcDesc& hc) {
  pin_raw(hc.hc_norm_buf);
  pin_parts(hc.down_proj);
  pin_lin(hc.up_proj);
}

// Guarded by Qwen4Runtime::mu: <= 10 QSA `k_idx_ln_buf` pointers (~2.5 KiB) needed by `commit_m4`
// so `commit_m4` / `taps_m4` never need the 35 GB global target weight residency sets.
std::vector<std::uint64_t> g_qsa_k_idx_ln_bufs;
std::uint64_t g_qsa_k_idx_epoch = 0ULL;

}  // namespace

Qwen4Runtime& qwen4_runtime() {
  static auto* rt = new Qwen4Runtime();
  return *rt;
}

OxilArena& Qwen4Runtime::ensure_arena(std::uint64_t private_need, std::uint64_t shared_need) {
  if (!arena || arena->private_capacity() < private_need ||
      arena->shared_capacity() < shared_need) {
    const std::uint64_t cur_p = arena ? arena->private_capacity() : 0ULL;
    const std::uint64_t cur_s = arena ? arena->shared_capacity() : 0ULL;
    const std::uint64_t alloc_p =
        ((std::max(private_need, cur_p * 2ULL) + (4ULL << 20) - 1ULL) & ~((4ULL << 20) - 1ULL));
    const std::uint64_t alloc_s = std::max(shared_need, cur_s * 2ULL);
    if (arena) {
      transient_res.clear();
      batch_res.clear();
      pinned_scratch_bufs[0] = 0ULL;
      pinned_scratch_bufs[1] = 0ULL;
    }
    arena = std::make_unique<OxilArena>(OxilContext::instance().device(), alloc_p, alloc_s);
  }
  arena->reset_scratch();
  return *arena;
}

OxilCommandStream& Qwen4Runtime::ensure_kick(bool prefer_metal4) {
  auto& ctx = OxilContext::instance();
  if (prefer_metal4 && ctx.caps().has_metal4_queue && ctx.caps().has_residency_set
      && !ctx.weight_residency_capped()) {
    if (!kick_m4) kick_m4 = std::make_unique<OxilCommandStream>(true);
    return *kick_m4;
  }
  if (!kick_m3) kick_m3 = std::make_unique<OxilCommandStream>(false);
  return *kick_m3;
}

OxilCommandStream& Qwen4Runtime::ensure_body(bool prefer_metal4) {
  auto& ctx = OxilContext::instance();
  if (prefer_metal4 && ctx.caps().has_metal4_queue && ctx.caps().has_residency_set
      && !ctx.weight_residency_capped()) {
    if (!body_m4) body_m4 = std::make_unique<OxilCommandStream>(true);
    return *body_m4;
  }
  if (!body_m3) body_m3 = std::make_unique<OxilCommandStream>(false);
  return *body_m3;
}

OxilCommandStream& Qwen4Runtime::ensure_commit_m3() {
  if (!commit_m3) commit_m3 = std::make_unique<OxilCommandStream>(false, false);
  return *commit_m3;
}

OxilCommandStream& Qwen4Runtime::ensure_commit_m4() {
  if (!commit_m4) commit_m4 = std::make_unique<OxilCommandStream>(true, false);
  return *commit_m4;
}

OxilCommandStream& Qwen4Runtime::ensure_taps_m4() {
  if (!taps_m4) taps_m4 = std::make_unique<OxilCommandStream>(true, false);
  return *taps_m4;
}

void Qwen4Runtime::wait_commit() {
  if (taps_m4) taps_m4->wait_and_check_committed();
  if (commit_m3) commit_m3->wait_and_check_committed();
  if (commit_m4) commit_m4->wait_and_check_committed();
  transient_res.clear_step();
}

void oxil_metal_qwen4_sync() {
  @autoreleasepool {
    auto& rt = qwen4_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.wait_commit();
  }
}

void qwen4_begin_after_commit(OxilCommandStream& stream) {
  auto& rt = qwen4_runtime();
  std::lock_guard<std::mutex> lock(rt.mu);
  id<MTLEvent> m3_ev = nil;
  std::uint64_t m3_val = 0ULL;
  if (!stream.using_metal4()) {
    if (rt.taps_m4) rt.taps_m4->wait_and_check_committed();
    if (rt.commit_m4) rt.commit_m4->wait_and_check_committed();
    if (rt.commit_m3) rt.commit_m3->pending_m3_event(&m3_ev, &m3_val);
  } else if (rt.commit_m3) {
    rt.commit_m3->wait_and_check_committed();
  }
  stream.begin(false, m3_ev, m3_val);
}

void qwen4_wait_before_m4_commit(OxilCommandStream& stream) {
#if OXIL_HAS_METAL4_SDK
  if (!stream.using_metal4()) return;
  if (@available(macOS 26.0, *)) {
    auto& rt = qwen4_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    id<MTLSharedEvent> ev = nil;
    std::uint64_t val = 0ULL;
    // Wait ONLY on `taps_m4` (tiny ~15us gather) so `dflash_step` overlaps `commit_m4` (30 GDN + 10 QSA) on GPU!
    if (rt.taps_m4 && rt.taps_m4->pending_m4_event(&ev, &val)) {
      stream.wait_for_m4_event(ev, val);
    } else if (rt.commit_m4 && rt.commit_m4->pending_m4_event(&ev, &val)) {
      // Fallback if commit_m4 did not split taps_m4 (no taps gather was needed, or taps stayed in commit_m4).
      (void)ev; (void)val;
    }
  }
#else
  (void)stream;
#endif
}

void Qwen4Runtime::ensure_plan_pinned(const Qwen4PlanDesc& plan) {
  const std::uint64_t cur_epoch = OxilContext::instance().weight_residency_epoch();
  if (pinned_epoch == cur_epoch && pinned_embed == plan.embed_tokens.w_buf &&
      pinned_lm == plan.lm_head.w_buf && pinned_n_layers == plan.layers.size()) {
    return;
  }
  g_qsa_k_idx_ln_bufs.clear();
  pin_lin(plan.embed_tokens);
  pin_hc(plan.final_hc);
  pin_lin(plan.lm_head);
  for (const auto& ly : plan.layers) {
    pin_hc(ly.attn_hc);
    pin_hc(ly.mlp_hc);
    if (ly.ple.present) {
      pin_parts(ly.ple.kv_proj);
      pin_raw(ly.ple.norm_key_buf);
      pin_raw(ly.ple.norm_query_buf);
      pin_raw(ly.ple.norm_conv_buf);
      pin_raw(ly.ple.conv1d_w_buf);
    }
    if (!ly.is_full_attn) {
      pin_parts(ly.gdn.in_proj_all);
      pin_raw(ly.gdn.conv1d_w_buf);
      pin_raw(ly.gdn.a_log_buf);
      pin_raw(ly.gdn.dt_bias_buf);
      pin_raw(ly.gdn.norm_w_buf);
      pin_lin(ly.gdn.out_proj);
    } else {
      pin_parts(ly.qsa.qkv_idx_proj);
      pin_raw(ly.qsa.q_norm_buf);
      pin_raw(ly.qsa.k_norm_buf);
      pin_raw(ly.qsa.q_idx_ln_buf);
      pin_raw(ly.qsa.k_idx_ln_buf);
      if (ly.qsa.k_idx_ln_buf != 0ULL) g_qsa_k_idx_ln_bufs.push_back(ly.qsa.k_idx_ln_buf);
      pin_lin(ly.qsa.o_proj);
    }
    pin_lin(ly.moe.router);
    if (!ly.moe.has_packed_sg) pin_lin(ly.moe.sh_gate);
    pin_lin(ly.moe.rt_gate_up);
    pin_lin(ly.moe.rt_down);
    pin_lin(ly.moe.sh_gate_up);
    pin_lin(ly.moe.sh_down);
  }
  OxilContext::instance().commit_weight_residency();
  pinned_embed = plan.embed_tokens.w_buf;
  pinned_lm = plan.lm_head.w_buf;
  pinned_n_layers = plan.layers.size();
  pinned_epoch = cur_epoch;
  g_qsa_k_idx_epoch = cur_epoch;
}

void Qwen4Runtime::attach_transient_residency(
    OxilCommandStream& s0,
    OxilCommandStream* s1,
    rust::Slice<const Qwen4LayerCacheDesc> caches,
    std::uint64_t extra0,
    std::uint64_t extra1,
    std::uint64_t extra2,
    std::uint64_t extra3) {
  if (!s0.using_metal4()) return;
  std::vector<id<MTLBuffer>> stable;
  std::vector<id<MTLBuffer>> step;
  stable.reserve(caches.size() * 10u + g_qsa_k_idx_ln_bufs.size() + 10u);
  step.reserve(4u);
  auto push_raw = [](std::vector<id<MTLBuffer>>& dst, std::uint64_t raw) {
    if (raw != 0ULL) dst.push_back((__bridge id<MTLBuffer>)reinterpret_cast<void*>(raw));
  };
  if (arena) {
    if (arena->private_buf()) stable.push_back(arena->private_buf());
    if (arena->shared_buf()) stable.push_back(arena->shared_buf());
  }
  // Collect internal uniform rings from all Metal 4 Qwen4 streams so `stable_res` never churns
  // between `verify_step` (kick/body) and `commit_step` (commit_m4).
  if (kick_m4) kick_m4->collect_internal_buffers(stable);
  if (body_m4) body_m4->collect_internal_buffers(stable);
  if (commit_m4) commit_m4->collect_internal_buffers(stable);
  if (taps_m4) taps_m4->collect_internal_buffers(stable);
  if (g_qsa_k_idx_epoch == OxilContext::instance().weight_residency_epoch()) {
    for (std::uint64_t raw : g_qsa_k_idx_ln_bufs) push_raw(stable, raw);
  }
  for (const auto& lc : caches) {
    push_raw(stable, lc.gdn_state_buf);
    push_raw(stable, lc.gdn_conv_buf);
    push_raw(stable, lc.ple_conv_buf);
    push_raw(stable, lc.k_main_buf);
    push_raw(stable, lc.k_sc_buf);
    push_raw(stable, lc.v_main_buf);
    push_raw(stable, lc.v_sc_buf);
    push_raw(stable, lc.raw_tail_buf);
    push_raw(stable, lc.pooled_buf);
    push_raw(stable, lc.quest_buf);
  }
  push_raw(stable, pinned_scratch_bufs[0]);
  push_raw(stable, pinned_scratch_bufs[1]);
  auto push_step = [&](std::uint64_t raw) {
    if (raw != 0ULL && raw != pinned_scratch_bufs[0] && raw != pinned_scratch_bufs[1]) {
      push_raw(step, raw);
    }
  };
  push_step(extra0);
  push_step(extra1);
  push_step(extra2);
  push_step(extra3);
  transient_res.attach(s0, s1, stable, step, "oxil.metal.qwen4");
}

Qwen4CommitOut oxil_metal_qwen4_commit_step(
    const Qwen4PlanDesc& plan,
    rust::Slice<const Qwen4LayerCacheDesc> caches,
    rust::Slice<const std::uint32_t> commit_indices,
    std::uint64_t expected_snap_gen,
    std::uint64_t taps_out_buf,
    std::uint64_t taps_out_off,
    std::uint64_t hidden_out_buf,
    std::uint64_t hidden_out_off,
    bool scratch_stable,
    bool prefer_metal4,
    bool sync_wait) {
  const std::uint32_t n_layers = static_cast<std::uint32_t>(plan.layers.size());
  const std::uint32_t keep = static_cast<std::uint32_t>(commit_indices.size());
  if (n_layers == 0 || caches.size() != n_layers || keep == 0 || keep > 16u) {
    throw std::invalid_argument("oxil_metal_qwen4_commit_step invalid arguments");
  }

  @autoreleasepool {
    @try {
    auto& rt = qwen4_runtime();
    std::lock_guard<std::mutex> lock(rt.mu);
    rt.wait_commit();
    if (!rt.arena || rt.snap.gdn.size() != n_layers
        || expected_snap_gen == 0ULL || rt.snap.gen != expected_snap_gen) {
      throw std::runtime_error(
          "oxil_metal_qwen4_commit_step called with stale or missing forward snapshot generation");
    }
    bool needs_compact = false;
    for (std::uint32_t i = 0; i < keep; ++i) {
      const std::uint32_t idx = commit_indices[i];
      if (idx >= rt.snap.L ||
          (i == 0u && idx != 0u) ||
          (i > 0u && (idx <= commit_indices[i - 1u] ||
                      rt.snap.parents[idx] != static_cast<std::int8_t>(commit_indices[i - 1u])))) {
        throw std::invalid_argument("oxil_metal_qwen4_commit_step invalid or non-path commit_indices");
      }
      if (idx != i) needs_compact = true;
    }
    if (hidden_out_buf != 0ULL && (rt.snap.final_hyper.mtl_buf == 0ULL || rt.snap.HC == 0u)) {
      throw std::invalid_argument(
          "oxil_metal_qwen4_commit_step hidden_out_buf requires arena-owned final_hyper");
    }
    // Consume the snapshot generation up front so double-commit or partial failure cannot reuse it.
    rt.snap.gen = 0ULL;
    rt.ensure_plan_pinned(plan);

    const bool f16 = rt.snap.act_is_f16;
    const bool used_alt = needs_compact;
    const bool do_taps_gather = (rt.snap.total_taps > 0u) && (taps_out_buf != 0ULL || used_alt);
    const bool do_hidden_gather = (hidden_out_buf != 0ULL);

    const auto& ctx = OxilContext::instance();
    const bool use_m4 = prefer_metal4 && ctx.caps().has_metal4_queue && ctx.caps().has_residency_set
        && !ctx.weight_residency_capped();
    const bool async_commit = !sync_wait;
    OxilCommandStream& stream = async_commit
        ? (use_m4 ? rt.ensure_commit_m4() : rt.ensure_commit_m3())
        : rt.ensure_body(use_m4);
    const bool split_taps_m4 = async_commit && stream.using_metal4() && (do_taps_gather || do_hidden_gather);
    OxilCommandStream* taps_s = split_taps_m4 ? &rt.ensure_taps_m4() : nullptr;
    struct StreamGuard {
      OxilCommandStream* s;
      bool armed = true;
      ~StreamGuard() { if (armed && s) s->abort(); }
    } stream_guard{&stream}, taps_guard{taps_s};
    if (stream.using_metal4() && scratch_stable) {
      rt.pinned_scratch_bufs[0] = taps_out_buf;
      rt.pinned_scratch_bufs[1] = hidden_out_buf;
    } else {
      rt.pinned_scratch_bufs[0] = 0ULL;
      rt.pinned_scratch_bufs[1] = 0ULL;
    }
    if (taps_s) taps_s->begin(false);
    stream.begin(async_commit && !stream.using_metal4());
    rt.attach_transient_residency(
        taps_s ? *taps_s : stream, taps_s ? &stream : nullptr,
        caches, taps_out_buf, hidden_out_buf, 0ULL, 0ULL);

    // Gather kept taps + MTP hiddens FIRST into `taps_m4` (if async M4) so `dflash_step` can start in ~15us
    // while ALL 30 GDN + 10 QSA + PLE commits execute concurrently in `commit_m4`!
    id<MTLComputePipelineState> gather_pso = nil;
    auto get_gather_pso = [&]() -> id<MTLComputePipelineState> {
      if (!gather_pso) {
        gather_pso = OxilContext::instance().get_pipeline(
            "oxil_q4_gather_taps_l16", kQ4GatherTapsSrc, "oxil_q4_gather_taps", 31u);
      }
      return gather_pso;
    };
    OxilCommandStream& gather_stream = taps_s ? *taps_s : stream;
    BufRef final_taps = rt.snap.taps_out;
    if (do_taps_gather) {
      const BufRef dst_taps = (taps_out_buf != 0ULL)
          ? BufRef{taps_out_buf, taps_out_off, 0}
          : rt.snap.taps_kept;
      const std::uint32_t w = rt.snap.total_taps * rt.snap.H;
      Q4GatherTapsParams gtp{w, keep, {}};
      for (std::uint32_t i = 0; i < keep; ++i) gtp.commit_idx[i] = commit_indices[i];
      gather_stream.set_pipeline(get_gather_pso());
      gather_stream.set_buffer(rt.snap.taps_out, 0);
      gather_stream.set_buffer(dst_taps, 1);
      gather_stream.set_bytes(&gtp, sizeof(gtp), 2);
      gather_stream.dispatch(MTLSizeMake((w + 255u) / 256u, keep, 1), MTLSizeMake(256, 1, 1));
      final_taps = dst_taps;
    }
    if (do_hidden_gather) {
      const std::uint32_t hw = rt.snap.HC * rt.snap.H;
      Q4GatherTapsParams ghp{hw, keep, {}};
      for (std::uint32_t i = 0; i < keep; ++i) ghp.commit_idx[i] = commit_indices[i];
      gather_stream.set_pipeline(get_gather_pso());
      gather_stream.set_buffer(rt.snap.final_hyper, 0);
      gather_stream.set_buffer(BufRef{hidden_out_buf, hidden_out_off, 0}, 1);
      gather_stream.set_bytes(&ghp, sizeof(ghp), 2);
      gather_stream.dispatch(MTLSizeMake((hw + 255u) / 256u, keep, 1), MTLSizeMake(256, 1, 1));
    }
    if (taps_s) {
      taps_s->commit();
      taps_guard.armed = false;
    }

    // Dispatch ALL 30 GDN state/conv commits + PLE commit + 10 QSA compact/pool CONCURRENTLY in 1 CB!
    for (std::uint32_t li = 0; li < n_layers; ++li) {
      const auto& ly = plan.layers[li];
      const auto& lc = caches[li];

      if (ly.ple.present && rt.snap.has_ple && lc.ple_conv_buf != 0ULL) {
        Q4PleCommitParams pcp{plan.hc_count * plan.hidden_size, ly.ple.state_len, keep, 0u, {}};
        for (std::uint32_t i = 0; i < keep; ++i) pcp.commit_idx[i] = commit_indices[i];
        stream.set_pipeline(get_q4_hc_pso("oxil_q4_ple_commit_state", f16));
        stream.set_buffer(BufRef{lc.ple_conv_buf, lc.ple_conv_off, 0}, 0);
        stream.set_buffer(rt.snap.ple_normed, 1);
        stream.set_bytes(&pcp, sizeof(pcp), 2);
        stream.dispatch(MTLSizeMake((pcp.width + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
      }

      if (!ly.is_full_attn) {
        const auto& g = ly.gdn;
        const auto& gs = rt.snap.gdn[li];
        Q4GdnCommitParams gcp{
            g.num_k_heads, g.num_v_heads, g.head_dim, keep, lc.gdn_has_state ? 1u : 0u, 0u, 0u, 0u, {}};
        for (std::uint32_t i = 0; i < keep; ++i) gcp.commit_idx[i] = commit_indices[i];

        stream.set_pipeline(get_q4_gdn_pso("oxil_q4_gdn_commit_state", f16));
        stream.set_buffer(gs.k, 0);
        stream.set_buffer(gs.v, 1);
        stream.set_buffer(gs.g, 2);
        stream.set_buffer(gs.beta, 3);
        stream.set_buffer(BufRef{lc.gdn_state_buf, lc.gdn_state_off, 0}, 4);
        stream.set_bytes(&gcp, sizeof(gcp), 5);
        stream.dispatch(MTLSizeMake(8, g.num_v_heads, 1), MTLSizeMake(128, 1, 1));

        const std::uint32_t conv_dim = (2u * g.num_k_heads + g.num_v_heads) * g.head_dim;
        stream.set_pipeline(get_q4_gdn_pso("oxil_q4_gdn_commit_conv", f16));
        stream.set_buffer(BufRef{lc.gdn_conv_buf, lc.gdn_conv_off, 0}, 0);
        stream.set_buffer(gs.fused, 1);
        stream.set_bytes(&gcp, sizeof(gcp), 2);
        stream.dispatch(MTLSizeMake((conv_dim + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
      } else {
        const auto& qa = ly.qsa;
        if (used_alt) {
          Q4KvCompactParams cp{
              qa.num_kv_heads, qa.head_dim, lc.kv_cap, lc.kv_offset, keep,
              lc.kv_is_tq4 ? 1u : 0u, 0u, 0u, {}};
          for (std::uint32_t i = 0u; i < keep; ++i) cp.commit_idx[i] = commit_indices[i];
          stream.set_pipeline(get_q4_qsa_prep_pso("oxil_q4_qsa_compact_alt", f16));
          stream.set_buffer(BufRef{lc.k_main_buf, lc.k_main_off, 0}, 0);
          stream.set_buffer(BufRef{lc.kv_is_tq4 ? lc.k_sc_buf : lc.k_main_buf, lc.kv_is_tq4 ? lc.k_sc_off : lc.k_main_off, 0}, 1);
          stream.set_buffer(BufRef{lc.v_main_buf, lc.v_main_off, 0}, 2);
          stream.set_buffer(BufRef{lc.kv_is_tq4 ? lc.v_sc_buf : lc.v_main_buf, lc.kv_is_tq4 ? lc.v_sc_off : lc.v_main_off, 0}, 3);
          stream.set_bytes(&cp, sizeof(cp), 4);
          stream.dispatch(MTLSizeMake(1, qa.num_kv_heads, 1), MTLSizeMake(256, 1, 1));
        }

        const float neg_log2_step = static_cast<float>(-std::log2(static_cast<double>(qa.rope_theta)) / 32.0);
        Q4QsaPoolParams pool_p{
            lc.raw_tail_len, keep, qa.compress_ratio, lc.pooled_blocks,
            static_cast<std::int32_t>(lc.pooled_blocks), 1u, neg_log2_step, plan.rms_norm_eps, {}};
        for (std::uint32_t i = 0; i < keep; ++i) pool_p.commit_idx[i] = commit_indices[i];
        stream.set_pipeline(get_q4_qsa_prep_pso("oxil_q4_qsa_pool_step", f16));
        stream.set_buffer(BufRef{lc.raw_tail_buf, lc.raw_tail_off, 0}, 0);
        stream.set_buffer(rt.snap.qsa_raw_k_idx[li], 1);
        stream.set_buffer(BufRef{qa.k_idx_ln_buf, qa.k_idx_ln_off, 0}, 2);
        stream.set_buffer(BufRef{lc.pooled_buf, lc.pooled_off, 0}, 3);
        stream.set_bytes(&pool_p, sizeof(pool_p), 4);
        stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
      }
    }

    if (async_commit) {
      if (stream.using_metal4()) {
        stream.commit();
      } else {
        stream.commit_signal_m3();
      }
    } else {
      stream.commit_and_wait();
      rt.transient_res.clear_step();
    }
    stream_guard.armed = false;

    return Qwen4CommitOut{
        .taps_mtl_buf = (rt.snap.total_taps > 0u) ? final_taps.mtl_buf : 0ULL,
        .taps_offset = (rt.snap.total_taps > 0u) ? final_taps.offset : 0ULL,
        .taps_is_f16 = f16,
    };
    } @catch (NSException* ex) {
      throw std::runtime_error(
          std::string("oxil_metal_qwen4_commit_step NSException: ") +
          (ex.reason.UTF8String ? ex.reason.UTF8String : "unknown"));
    }
  }
}

}  // namespace oxil::metal
