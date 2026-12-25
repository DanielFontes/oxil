#include "oxil_mistral5_runtime.hpp"

#include "oxil-metal/src/ffi.rs.h"
#include "shaders/mistral5_fitq_mma.hpp"
#include "shaders/mistral5_fitq_moe.hpp"
#include "shaders/mistral5_fitq_nax.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace oxil::metal {

namespace {

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

struct M5FitqExpertPtrsHost {
  std::uint64_t w1_words, w1_rscale, w1_isign, w1_osign;
  std::uint64_t w2_words, w2_rscale, w2_isign, w2_osign;
  std::uint32_t w1_code, w1_rot_in, w2_code, w2_rot_in;
};

struct M5MoeDedupParamsHost {
  std::uint32_t T, top_k, latent_dim, inter_dim;
  float clamp_scale, inv_clamp;
  std::uint32_t num_experts, fitq_w2_splitk;
};

struct M5FitqRotParamsHost {
  std::uint32_t M, K, top_k_div, is_w2, out_is_f32, shared_isign;
};

struct M5FitqExecParamsHost {
  std::uint32_t K, N, split_k, x_is_f32;
  float clamp_scale, inv_clamp;
  std::uint32_t x_slot_div, pad0;
};

struct M5FitqEpilogueParamsHost {
  std::uint32_t latent_dim, top_k, split_k, pad0;
};

struct M5FitqGdpParamsHost {
  std::uint32_t T, n_heads, qk_dim, v_dim, num_householder, write_state, has_lower_bound;
  float lower_bound, eps;
  std::uint32_t save_step_states, pad0, pad1;
};

struct M5FitqRouterParamsHost {
  std::uint32_t T, num_experts, top_k, bias_on_score;
  float routed_scale, pad0;
};

struct M5FitqWideFusedParamsHost {
  std::uint32_t T, D, num_streams, has_extra, has_read2, pad0;
  float max_forget, eps;
};

inline std::size_t fitq_tile_words_host(std::uint32_t code) {
  static constexpr std::size_t kWords[8] = {16u, 20u, 24u, 28u, 32u, 40u, 48u, 12u};
  if (code >= 8u) throw std::runtime_error("oxil-metal m5 fitq: invalid trellis code");
  return kWords[code];
}

inline void validate_fitq_rot_in(std::uint32_t rot_in, std::size_t dim) {
  if (rot_in == 1u) return;
  const bool pow2 = (rot_in >= 16u && rot_in <= 4096u && (rot_in & (rot_in - 1u)) == 0u);
  if (!pow2 || (dim % rot_in) != 0u) {
    throw std::runtime_error("oxil-metal m5 fitq: invalid rot_in (must be 1 or power-of-2 in 16..=4096 dividing K)");
  }
}

std::mutex& g_m5_fitq_pso_mu = *new std::mutex();
M5FitqBasePsos g_m5_fitq_base;
// Index [0..7] = homogeneous codes t2..t6, t1p5; [8] = mixed;
// mode 0 = T==1 decode, mode 1 = T>=16 MMA prefill, mode 2 = T=2..15 decode/batch,
// mode 3 = generic fallback, mode 4 = Apple10/M5 Metal 4.0 NAX prefill (`BM=32, BN=128, BK=64`).
M5FitqExecPsos g_m5_fitq_exec[9][5];

const M5FitqBasePsos& get_fitq_base_psos() {
  std::lock_guard<std::mutex> lk(g_m5_fitq_pso_mu);
  if (!g_m5_fitq_base.rot_pairs || !g_m5_fitq_base.rot_pairs_sm) {
    auto& ctx = OxilContext::instance();
    const std::string src = build_mistral5_fitq_rot_source();
    g_m5_fitq_base.rot_pairs =
        ctx.get_pipeline("m5_fitq_rot_pairs_v6", src.c_str(), "oxil_m5_fitq_rot_pairs", 31u);
    g_m5_fitq_base.rot_pairs_sm =
        ctx.get_pipeline("m5_fitq_rot_pairs_sm_v1", src.c_str(), "oxil_m5_fitq_rot_pairs_sm", 31u);
  }
  return g_m5_fitq_base;
}

const M5FitqExecPsos& get_fitq_exec_psos(int code_or_mixed, int mode) {
  const int slot = (code_or_mixed >= 0 && code_or_mixed < 8) ? code_or_mixed : 8;
  const int m = (mode >= 0 && mode < 5) ? mode : 0;
  std::lock_guard<std::mutex> lk(g_m5_fitq_pso_mu);
  auto& entry = g_m5_fitq_exec[slot][m];
  if (!entry.w1 || !entry.w2) {
    auto& ctx = OxilContext::instance();
    const bool is_mixed = (slot == 8);
    const int code = is_mixed ? 0 : slot;
    id<MTLComputePipelineState> p1 = nil, p2 = nil;
    const std::size_t req_tg = (m == 4) ? 128u : 256u;
    const std::string ctag = is_mixed ? "mix" : ("c" + std::to_string(code));
    if (m == 4) {
      const std::string src = build_mistral5_fitq_nax_source(is_mixed, code);
      const std::string tag = ctag + "_nax_v5";
      p1 = ctx.get_pipeline(("m5_fitq_w1_" + tag).c_str(), src.c_str(), "oxil_m5_fitq_moe_w1_nax", 40u);
      p2 = ctx.get_pipeline(("m5_fitq_w2_" + tag).c_str(), src.c_str(), "oxil_m5_fitq_moe_w2_nax", 40u);
    } else if (m == 1) {
      const std::string src = build_mistral5_fitq_mma_source(is_mixed, code);
      const std::string tag = ctag + "_mma_v8";
      p1 = ctx.get_pipeline(("m5_fitq_w1_" + tag).c_str(), src.c_str(), "oxil_m5_fitq_moe_w1_mma", 31u);
      p2 = ctx.get_pipeline(("m5_fitq_w2_" + tag).c_str(), src.c_str(), "oxil_m5_fitq_moe_w2_mma", 31u);
    } else if (m == 0 || m == 2) {
      // Try ch=4 on ALL chips (half4 dual-issue dots cut reg pressure ~18 regs -> 2x less weight DRAM
      // on L=4 MTP verify!), falling back to ch=2 only if Apple7/8 compiler reports <512 maxTG.
      int ch = (m == 2) ? 4 : 1;
      auto build_d = [&](int c_try) {
        const std::string s1 = build_mistral5_fitq_moe_exec_source(is_mixed, code, c_try, 1);
        const std::string s2 = build_mistral5_fitq_moe_exec_source(is_mixed, code, c_try, 0);
        const std::string tag = ctag + "_d" + std::to_string(c_try) + "_v13";
        p1 = ctx.get_pipeline(("m5_fitq_w1_" + tag + "_hw1").c_str(), s1.c_str(), "oxil_m5_fitq_moe_w1", 31u);
        p2 = ctx.get_pipeline(("m5_fitq_w2_" + tag + "_hw0").c_str(), s2.c_str(), "oxil_m5_fitq_moe_w2", 31u);
      };
      build_d(ch);
      if (ch == 4 && !ctx.caps().has_metal32_bfloat &&
          (p1.maxTotalThreadsPerThreadgroup < 512u || p2.maxTotalThreadsPerThreadgroup < 512u)) {
        build_d(2);
      }
    } else {
      const std::string src = build_mistral5_fitq_moe_exec_source(is_mixed, code, 4, -1);
      const std::string tag = ctag + "_d4_gen_v9";
      p1 = ctx.get_pipeline(("m5_fitq_w1_" + tag).c_str(), src.c_str(), "oxil_m5_fitq_moe_w1", 31u);
      p2 = ctx.get_pipeline(("m5_fitq_w2_" + tag).c_str(), src.c_str(), "oxil_m5_fitq_moe_w2", 31u);
    }
    if (p1.maxTotalThreadsPerThreadgroup < req_tg || p2.maxTotalThreadsPerThreadgroup < req_tg) {
      throw std::runtime_error("oxil-metal m5 fitq: PSO maxTotalThreadsPerThreadgroup below dispatch TG size");
    }
    if (const char* dbg = std::getenv("OXIL_M5_DEBUG"); dbg && dbg[0] == '1') {
      std::fprintf(stderr, "[M5_FITQ_PSO] slot=%d mma=%d w1_maxT=%lu w2_maxT=%lu\n",
                   slot, m, (unsigned long)p1.maxTotalThreadsPerThreadgroup,
                   (unsigned long)p2.maxTotalThreadsPerThreadgroup);
    }
    entry.w1 = p1;
    entry.w2 = p2;
  }
  return entry;
}

inline void enc_fitq_rot(
    OxilCommandStream& s, const M5FitqBasePsos& base, bool use_sm,
    id<MTLBuffer> src, std::size_t src_off, id<MTLBuffer> ids, std::size_t ids_off,
    id<MTLBuffer> eptrs, id<MTLBuffer> dst, std::size_t dst_off, const M5FitqRotParamsHost& rp) {
  s.set_pipeline(use_sm ? base.rot_pairs_sm : base.rot_pairs);
  s.set_buffer(mk_buf(src, src_off), 0u); s.set_buffer(mk_buf(ids, ids_off), 1u);
  s.set_buffer(mk_buf(eptrs), 2u); s.set_buffer(mk_buf(dst, dst_off), 3u);
  s.set_bytes(&rp, sizeof(rp), 4u);
  s.dispatch(MTLSizeMake(1u, rp.M, 1u), MTLSizeMake(256u, 1u, 1u));
}

inline void enc_fitq_w1_d(
    OxilCommandStream& s, id<MTLComputePipelineState> pso,
    id<MTLBuffer> x, std::size_t x_off, id<MTLBuffer> eids, std::size_t eids_off,
    id<MTLBuffer> offs, std::size_t offs_off, id<MTLBuffer> slots, std::size_t slots_off,
    id<MTLBuffer> eptrs, id<MTLBuffer> mid, std::size_t mid_off,
    const M5FitqExecParamsHost& ep, id<MTLBuffer> ind, std::size_t ind_off, std::uint32_t tg) {
  s.set_pipeline(pso);
  s.set_buffer(mk_buf(x, x_off), 0u); s.set_buffer(mk_buf(eids, eids_off), 1u);
  s.set_buffer(mk_buf(offs, offs_off), 2u); s.set_buffer(mk_buf(slots, slots_off), 3u);
  s.set_buffer(mk_buf(eptrs), 4u); s.set_buffer(mk_buf(mid, mid_off), 5u);
  s.set_bytes(&ep, sizeof(ep), 6u);
  s.dispatch_indirect(mk_buf(ind, ind_off), MTLSizeMake(tg, 1u, 1u));
}

inline void enc_fitq_w2_d(
    OxilCommandStream& s, id<MTLComputePipelineState> pso,
    id<MTLBuffer> x, std::size_t x_off, id<MTLBuffer> w, std::size_t w_off,
    id<MTLBuffer> eids, std::size_t eids_off, id<MTLBuffer> offs, std::size_t offs_off,
    id<MTLBuffer> slots, std::size_t slots_off, id<MTLBuffer> eptrs,
    id<MTLBuffer> out, std::size_t out_off,
    const M5FitqExecParamsHost& ep, id<MTLBuffer> ind, std::size_t ind_off, std::uint32_t tg) {
  s.set_pipeline(pso);
  s.set_buffer(mk_buf(x, x_off), 0u); s.set_buffer(mk_buf(w, w_off), 1u);
  s.set_buffer(mk_buf(eids, eids_off), 2u); s.set_buffer(mk_buf(offs, offs_off), 3u);
  s.set_buffer(mk_buf(slots, slots_off), 4u); s.set_buffer(mk_buf(eptrs), 5u);
  s.set_buffer(mk_buf(out, out_off), 6u); s.set_bytes(&ep, sizeof(ep), 7u);
  s.dispatch_indirect(mk_buf(ind, ind_off), MTLSizeMake(tg, 1u, 1u));
}

inline void enc_fitq_w1_all(
    OxilCommandStream& s, bool use_flat, bool use_dual,
    const M5FitqExecPsos& w1_s, const M5FitqExecPsos& w1_m,
    id<MTLBuffer> x, std::size_t x_off, id<MTLBuffer> eids, std::size_t eids_off,
    id<MTLBuffer> offs, std::size_t offs_off, id<MTLBuffer> slots, std::size_t slots_off,
    id<MTLBuffer> tdesc, std::size_t tdesc_off, id<MTLBuffer> tslots, std::size_t tslots_off,
    id<MTLBuffer> eptrs, id<MTLBuffer> mid, std::size_t mid_off,
    const M5FitqExecParamsHost& ep, id<MTLBuffer> ind, std::size_t ind_off, std::uint32_t tg) {
  if (use_flat) {
    s.set_pipeline(w1_m.w1);
    s.set_buffer(mk_buf(x, x_off), 0u); s.set_buffer(mk_buf(tdesc, tdesc_off), 1u);
    s.set_buffer(mk_buf(tslots, tslots_off), 2u); s.set_buffer(mk_buf(eptrs), 3u);
    s.set_buffer(mk_buf(mid, mid_off), 4u); s.set_bytes(&ep, sizeof(ep), 5u);
    s.dispatch_indirect(mk_buf(ind, ind_off + 32u), MTLSizeMake(tg, 1u, 1u));
  } else if (use_dual) {
    enc_fitq_w1_d(s, w1_s.w1, x, x_off, eids, eids_off, offs, offs_off, slots, slots_off, eptrs, mid, mid_off, ep, ind, ind_off + 64u, 256u);
    enc_fitq_w1_d(s, w1_m.w1, x, x_off, eids, eids_off + 2048u, offs, offs_off + 2304u, slots, slots_off, eptrs, mid, mid_off, ep, ind, ind_off + 80u, 256u);
  } else {
    enc_fitq_w1_d(s, w1_m.w1, x, x_off, eids, eids_off, offs, offs_off, slots, slots_off, eptrs, mid, mid_off, ep, ind, ind_off + 32u, tg);
  }
}

inline void enc_fitq_w2_all(
    OxilCommandStream& s, bool use_flat, bool use_dual,
    const M5FitqExecPsos& w2_s, const M5FitqExecPsos& w2_m,
    id<MTLBuffer> x, std::size_t x_off, id<MTLBuffer> w, std::size_t w_off,
    id<MTLBuffer> eids, std::size_t eids_off, id<MTLBuffer> offs, std::size_t offs_off,
    id<MTLBuffer> slots, std::size_t slots_off, id<MTLBuffer> tdesc, std::size_t tdesc_off,
    id<MTLBuffer> tslots, std::size_t tslots_off, id<MTLBuffer> eptrs,
    id<MTLBuffer> out, std::size_t out_off,
    const M5FitqExecParamsHost& ep, id<MTLBuffer> ind, std::size_t ind_off, std::uint32_t tg) {
  if (use_flat) {
    s.set_pipeline(w2_m.w2);
    s.set_buffer(mk_buf(x, x_off), 0u); s.set_buffer(mk_buf(w, w_off), 1u);
    s.set_buffer(mk_buf(tdesc, tdesc_off), 2u); s.set_buffer(mk_buf(tslots, tslots_off), 3u);
    s.set_buffer(mk_buf(eptrs), 4u); s.set_buffer(mk_buf(out, out_off), 5u);
    s.set_bytes(&ep, sizeof(ep), 6u);
    s.dispatch_indirect(mk_buf(ind, ind_off + 48u), MTLSizeMake(tg, 1u, 1u));
  } else if (use_dual) {
    enc_fitq_w2_d(s, w2_s.w2, x, x_off, w, w_off, eids, eids_off, offs, offs_off, slots, slots_off, eptrs, out, out_off, ep, ind, ind_off + 96u, 256u);
    enc_fitq_w2_d(s, w2_m.w2, x, x_off, w, w_off, eids, eids_off + 2048u, offs, offs_off + 2304u, slots, slots_off, eptrs, out, out_off, ep, ind, ind_off + 112u, 256u);
  } else {
    enc_fitq_w2_d(s, w2_m.w2, x, x_off, w, w_off, eids, eids_off, offs, offs_off, slots, slots_off, eptrs, out, out_off, ep, ind, ind_off + 48u, tg);
  }
}

}  // namespace

const M5FitqBasePsos& m5_fitq_base_psos() {
  return get_fitq_base_psos();
}

const M5FitqExecPsos& m5_fitq_exec_psos(int code_or_mixed, int mode) {
  return get_fitq_exec_psos(code_or_mixed, mode);
}

id<MTLBuffer> m5_build_fitq_expert_ptrs_buf(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const rust::Vec<M5FitqExpertDesc>& experts,
    std::vector<id<MTLBuffer>>& used_bufs,
    int& out_w1_code,
    int& out_w2_code,
    bool& out_shared_w1_isign) {
  const std::size_t n = experts.size();
  const std::size_t lat = eng.moe_latent_dim;
  const std::size_t inter = eng.moe_inter_dim;
  if (n == 0u || n != eng.moe_num_experts || eng.moe_top_k == 0u || eng.moe_top_k > 16u ||
      lat == 0u || inter == 0u || (lat % 128u) != 0u || (inter % 128u) != 0u) {
    throw std::runtime_error("oxil-metal m5 fitq: invalid MoE dimensions or expert count mismatch");
  }
  const std::size_t w1_tiles = (inter / 16u) * (lat / 16u);
  const std::size_t w2_tiles = (lat / 16u) * (inter / 16u);
  const std::size_t w1_isign_b = (lat / 32u) * 4u;
  const std::size_t bytes = n * sizeof(M5FitqExpertPtrsHost);
  id<MTLBuffer> tbl = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!tbl) throw std::runtime_error("oxil-metal m5 fitq: expert ptrs alloc failed");
  eng.owned_weight_bytes += bytes;
  used_bufs.push_back(tbl);

  auto* dst = static_cast<M5FitqExpertPtrsHost*>(tbl.contents);
  int c1_homog = static_cast<int>(experts[0].w1_code);
  int c2_homog = static_cast<int>(experts[0].w2_code);
  const std::uint32_t rot0 = experts[0].w1_rot_in;
  const std::uint8_t* isign0_ptr = nullptr;
  bool shared_w1_isign = (rot0 == 1u);
  if (!shared_w1_isign && experts[0].w1_isign_shard < eng.shards.size()) {
    const auto& sh0 = eng.shards[experts[0].w1_isign_shard];
    if (experts[0].w1_isign_off <= sh0.mmap_len && w1_isign_b <= sh0.mmap_len - experts[0].w1_isign_off) {
      isign0_ptr = static_cast<const std::uint8_t*>(sh0.mmap_ptr) + experts[0].w1_isign_off;
      shared_w1_isign = true;
    }
  }

  for (std::size_t i = 0u; i < n; ++i) {
    const auto& ex = experts[i];
    validate_fitq_rot_in(ex.w1_rot_in, lat);
    validate_fitq_rot_in(ex.w2_rot_in, inter);
    const std::size_t w1_wb = w1_tiles * fitq_tile_words_host(ex.w1_code) * sizeof(std::uint32_t);
    const std::size_t w2_wb = w2_tiles * fitq_tile_words_host(ex.w2_code) * sizeof(std::uint32_t);
    if (static_cast<int>(ex.w1_code) != c1_homog) c1_homog = -1;
    if (static_cast<int>(ex.w2_code) != c2_homog) c2_homog = -1;
    if (shared_w1_isign && i > 0u) {
      if (ex.w1_rot_in != rot0) {
        shared_w1_isign = false;
      } else if (rot0 > 1u) {
        if (ex.w1_isign_shard >= eng.shards.size()) {
          shared_w1_isign = false;
        } else {
          const auto& shi = eng.shards[ex.w1_isign_shard];
          if (ex.w1_isign_off > shi.mmap_len || w1_isign_b > shi.mmap_len - ex.w1_isign_off) {
            shared_w1_isign = false;
          } else {
            const auto* pi = static_cast<const std::uint8_t*>(shi.mmap_ptr) + ex.w1_isign_off;
            if (std::memcmp(isign0_ptr, pi, w1_isign_b) != 0) shared_w1_isign = false;
          }
        }
      }
    }

    const std::uint64_t w1_w_addr =
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w1_words_shard, ex.w1_words_off, w1_wb, used_bufs);
    const std::uint64_t w2_w_addr =
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w2_words_shard, ex.w2_words_off, w2_wb, used_bufs);
    if ((w1_w_addr & 15ULL) != 0ULL || (w2_w_addr & 15ULL) != 0ULL) {
      throw std::runtime_error("oxil-metal m5 fitq: tq_words GPU address must be 16-byte aligned");
    }
    dst[i] = M5FitqExpertPtrsHost{
        w1_w_addr,
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w1_rscale_shard, ex.w1_rscale_off, inter * 4u, used_bufs),
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w1_isign_shard, ex.w1_isign_off, w1_isign_b, used_bufs),
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w1_osign_shard, ex.w1_osign_off, (inter / 32u) * 4u, used_bufs),
        w2_w_addr,
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w2_rscale_shard, ex.w2_rscale_off, lat * 4u, used_bufs),
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w2_isign_shard, ex.w2_isign_off, (inter / 32u) * 4u, used_bufs),
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w2_osign_shard, ex.w2_osign_off, (lat / 32u) * 4u, used_bufs),
        static_cast<std::uint32_t>(ex.w1_code),
        static_cast<std::uint32_t>(ex.w1_rot_in),
        static_cast<std::uint32_t>(ex.w2_code),
        static_cast<std::uint32_t>(ex.w2_rot_in),
    };
  }
  out_w1_code = c1_homog;
  out_w2_code = c2_homog;
  out_shared_w1_isign = shared_w1_isign;
  // Pre-warm ALL used decode & MMA/NAX prefill PSOs during model load (binary-archive cached!).
  (void)get_fitq_base_psos();
  const int prefill_m = OxilContext::instance().caps().has_metal4_nax ? 4 : 1;
  for (int m : {0, prefill_m, 2}) {
    (void)get_fitq_exec_psos(c1_homog, m);
    if (c2_homog != c1_homog) (void)get_fitq_exec_psos(c2_homog, m);
  }
  OxilContext::instance().flush_binary_archive();
  return tbl;
}

void m5_encode_fitq_moe_routed_tail(
    OxilCommandStream& s, const Mistral5PsoTable& psos, const Mistral5EngineImpl& e,
    const M5GpuLinear& up, const M5BufRef& latent_norm,
    id<MTLBuffer> expert_ptrs_buf, int w1_code, int w2_code, bool shared_w1_isign,
    id<MTLBuffer> routed_out_buf, std::size_t routed_out_off,
    const M5ScratchLayout& L, std::uint32_t T) {
  id<MTLBuffer> sc = e.scratch_buf;
  const bool use_scratch_rot = (T <= 15u);
  const bool use_mma = (T >= 16u && (e.moe_latent_dim % 64u) == 0u && (e.moe_inter_dim % 64u) == 0u);
  const std::uint32_t M = T * e.moe_top_k;
  const std::uint32_t w1_rot_m = shared_w1_isign ? T : M;
  const std::uint32_t w1_slot_div = shared_w1_isign ? e.moe_top_k : 1u;
  const bool small_rot1 = ((e.moe_latent_dim % 512u) != 0u);

  const bool std_hw = (((e.moe_latent_dim >> 4u) & 31u) == 16u) && (((e.moe_inter_dim >> 4u) & 31u) == 0u);
  const bool use_nax = use_mma && s.using_metal4() && OxilContext::instance().caps().has_metal4_nax;
  const bool use_flat = use_nax || use_mma;
  const std::uint32_t exec_tg = use_nax ? 128u : 256u;
  const bool use_dual = (!use_mma && std_hw && T >= 2u);
  const int exec_mode = use_nax ? 4 : (use_mma ? 1 : (!std_hw ? 3 : ((T >= 2u) ? 2 : 0)));
  const auto& base_psos = get_fitq_base_psos();
  const auto& w1_psos = get_fitq_exec_psos(w1_code, exec_mode);
  const auto& w2_psos = (w2_code == w1_code) ? w1_psos : get_fitq_exec_psos(w2_code, exec_mode);
  const auto& w1_s_psos = use_dual ? get_fitq_exec_psos(w1_code, 0) : w1_psos;
  const auto& w2_s_psos = use_dual ? ((w2_code == w1_code) ? w1_s_psos : get_fitq_exec_psos(w2_code, 0)) : w2_psos;

  // Wave 1: Bucket active experts (BM=64 NAX / BM=32 MMA flat tiles, single||multi decode) || w1 rot!
  const M5MoeDedupParamsHost dp{
      T, e.moe_top_k, e.moe_latent_dim, e.moe_inter_dim,
      e.relu2_clamp, 1.0f / e.relu2_clamp, e.moe_num_experts, use_nax ? 64u : (use_mma ? 32u : 1u)};
  if (use_flat) {
    s.set_pipeline(psos.moe_bucket_slots);
    s.set_buffer(mk_buf(sc, L.ws9), 0u); s.set_buffer(mk_buf(sc, L.ws11), 1u);
    s.set_buffer(mk_buf(sc, L.ws12), 2u); s.set_buffer(mk_buf(sc, L.dedup_ind), 3u);
    s.set_bytes(&dp, sizeof(dp), 4u);
    s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  } else {
    s.set_pipeline(psos.moe_bucket_compact);
    s.set_buffer(mk_buf(sc, L.ws9), 0u); s.set_buffer(mk_buf(sc, L.dedup_eids), 1u);
    s.set_buffer(mk_buf(sc, L.dedup_offs), 2u); s.set_buffer(mk_buf(sc, L.dedup_slots), 3u);
    s.set_buffer(mk_buf(sc, L.dedup_ind), 4u); s.set_bytes(&dp, sizeof(dp), 5u);
    s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  const std::size_t w1_rot_off = use_scratch_rot ? L.fitq_rot : L.ws1;
  const M5FitqRotParamsHost rp1{
      w1_rot_m, e.moe_latent_dim, shared_w1_isign ? 0u : e.moe_top_k, 0u, 0u, shared_w1_isign ? 1u : 0u};
  enc_fitq_rot(s, base_psos, small_rot1, sc, L.ws0, sc, L.ws9, expert_ptrs_buf, sc, w1_rot_off, rp1);
  s.barrier();

  // Wave 2: FITQ W1 (`768 -> 4096`) -> `L.ws2`.
  const M5FitqExecParamsHost ep1{
      e.moe_latent_dim, e.moe_inter_dim, 1u, 0u, e.relu2_clamp, 1.0f / e.relu2_clamp, w1_slot_div, 0u};
  enc_fitq_w1_all(s, use_flat, use_dual, w1_s_psos, w1_psos, sc, w1_rot_off, sc, L.dedup_eids,
                  sc, L.dedup_offs, sc, L.dedup_slots, sc, L.ws11, sc, L.ws12, expert_ptrs_buf,
                  sc, L.ws2, ep1, sc, L.dedup_ind, exec_tg);
  s.barrier();

  // Wave 3: Rotate W2 inputs (`4096`).
  const std::size_t w2_rot_off = use_scratch_rot ? L.fitq_rot : L.ws2;
  const M5FitqRotParamsHost rp2{M, e.moe_inter_dim, 0u, 1u, 0u, 0u};
  enc_fitq_rot(s, base_psos, false, sc, L.ws2, sc, L.ws9, expert_ptrs_buf, sc, w2_rot_off, rp2);
  s.barrier();

  // Wave 4: FITQ W2 (`4096 -> 768`) -> weighted BF16 `L.ws1`.
  const M5FitqExecParamsHost ep2{
      e.moe_inter_dim, e.moe_latent_dim, 1u, 0u, e.relu2_clamp, 1.0f / e.relu2_clamp, 1u, 0u};
  enc_fitq_w2_all(s, use_flat, use_dual, w2_s_psos, w2_psos, sc, w2_rot_off, sc, L.ws10,
                  sc, L.dedup_eids, sc, L.dedup_offs, sc, L.dedup_slots, sc, L.ws11, sc, L.ws12,
                  expert_ptrs_buf, sc, L.ws1, ep2, sc, L.dedup_ind, exec_tg);
  s.barrier();

  // Wave 5: Fused deterministic 0..9 reduction + latent RMSNorm -> `L.ws0`, then `moe_up`!
  struct { std::uint32_t T, top_k, latent_dim; float eps; } rnp{T, e.moe_top_k, e.moe_latent_dim, e.norm_eps};
  s.set_pipeline(psos.moe_w2_reduce_rmsnorm);
  s.set_buffer(mk_buf(sc, L.ws1), 0u); s.set_buffer(mk_buf(latent_norm.buf, latent_norm.off), 1u);
  s.set_buffer(mk_buf(sc, L.ws0), 2u); s.set_bytes(&rnp, sizeof(rnp), 3u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();
  m5_encode_linear(s, psos, sc, L.ws0, up, routed_out_buf, routed_out_off, T, false, false, e.relu2_clamp);
  s.barrier();
}

// Concurrent GDP || FITQ Shortcut MoE execution for `T <= 4` (`!b.is_dsa && b.ffn_kind == 2 &&
// b.expert_format == 2 && !b.stream_experts_ondemand`). Overlaps ALL GDP mixer stages with FITQ
// MoE stages (cutting barriers from 15 -> 9 per block with 0-ULP bit-identical math!).
void m5_encode_gdp_and_fitq_moe_concurrent(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& b,
    const M5GdpLayerState& st,
    const M5ScratchLayout& L,
    std::uint32_t T,
    bool save_snaps) {
  id<MTLBuffer> sc = e.scratch_buf;
  const std::uint32_t split_k = 1u;
  const std::uint32_t M = T * e.moe_top_k;
  const bool shared_w1 = b.fitq_shared_w1_isign;
  const std::uint32_t w1_rot_m = shared_w1 ? T : M;
  const std::uint32_t w1_slot_div = shared_w1 ? e.moe_top_k : 1u;

  const bool std_hw = (((e.moe_latent_dim >> 4u) & 31u) == 16u) && (((e.moe_inter_dim >> 4u) & 31u) == 0u);
  const bool use_dual = (std_hw && T >= 2u);
  const bool small_rot1 = ((e.moe_latent_dim % 512u) != 0u);
  const int exec_mode = !std_hw ? 3 : ((T >= 2u) ? 2 : 0);
  const auto& base_psos = get_fitq_base_psos();
  const auto& w1_psos = get_fitq_exec_psos(b.fitq_w1_code, exec_mode);
  const auto& w2_psos = (b.fitq_w2_code == b.fitq_w1_code) ? w1_psos : get_fitq_exec_psos(b.fitq_w2_code, exec_mode);
  const auto& w1_s_psos = use_dual ? get_fitq_exec_psos(b.fitq_w1_code, 0) : w1_psos;
  const auto& w2_s_psos = use_dual ? ((b.fitq_w2_code == b.fitq_w1_code) ? w1_s_psos : get_fitq_exec_psos(b.fitq_w2_code, 0)) : w2_psos;
  const M5MoeDedupParamsHost dp{
      T, e.moe_top_k, e.moe_latent_dim, e.moe_inter_dim,
      e.relu2_clamp, 1.0f / e.relu2_clamp, e.moe_num_experts, split_k};
  const M5FitqRouterParamsHost rp{
      T, e.moe_num_experts, e.moe_top_k, e.moe_bias_on_score ? 1u : 0u, e.moe_routed_scale, 0u};

  // Wave 1: 6 GDP projections + MoE gate + MoE down.
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wq, sc, L.ws0, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wk, sc, L.ws1, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wv, sc, L.ws2, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_wo_gate, sc, L.ws3, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_w_decay, sc, L.ws4, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm1, b.gdp_w_beta, sc, L.ws5, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm2, b.moe_gate, sc, L.mws_gate, T, false, true, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm2, b.moe_down, sc, L.mws_lat, T, false, false, e.relu2_clamp);
  s.barrier();

  // Wave 2: GDP prep + MoE router.
  const M5FitqGdpParamsHost gp_prep{
      T, e.gdp_heads, 128u, 64u, e.gdp_hh, save_snaps ? 0u : 1u,
      e.has_gdp_lower_bound ? 1u : 0u, e.gdp_lower_bound, e.norm_eps,
      save_snaps ? 1u : 0u, 0u, 0u};
  const std::uint32_t prep_tgs =
      e.gdp_heads + e.gdp_heads * e.gdp_hh + (e.gdp_heads * e.gdp_hh) / 2u + 1u;
  const BufRef k_ref = save_snaps ? mk_buf(st.spec_k_buf) : mk_buf(sc, L.ws7);
  const BufRef v_ref = save_snaps ? mk_buf(st.spec_v_buf) : mk_buf(sc, L.ws8);
  const BufRef g_ref = save_snaps ? mk_buf(st.spec_g_buf) : mk_buf(sc, L.ws9);
  const BufRef b_ref = save_snaps ? mk_buf(st.spec_beta_buf) : mk_buf(sc, L.ws10);
  auto mk_ref = [](const M5BufRef& r) { return mk_buf(r.buf, r.off); };

  s.set_pipeline(psos.gdp_prep);
  s.set_buffer(mk_buf(sc, L.ws0), 0u); s.set_buffer(mk_buf(sc, L.ws1), 1u);
  s.set_buffer(mk_buf(sc, L.ws2), 2u); s.set_buffer(mk_buf(sc, L.ws4), 3u);
  s.set_buffer(mk_buf(sc, L.ws5), 4u); s.set_buffer(mk_ref(b.gdp_q_conv), 5u);
  s.set_buffer(mk_ref(b.gdp_k_conv), 6u); s.set_buffer(mk_ref(b.gdp_v_conv), 7u);
  s.set_buffer(mk_ref(b.gdp_a_log), 8u); s.set_buffer(mk_ref(b.gdp_dt_bias), 9u);
  s.set_buffer(mk_buf(st.conv_state), 10u); s.set_buffer(mk_buf(sc, L.ws6), 11u);
  s.set_buffer(k_ref, 12u); s.set_buffer(v_ref, 13u); s.set_buffer(g_ref, 14u);
  s.set_buffer(b_ref, 15u); s.set_buffer(mk_buf(st.step_conv_snap), 16u);
  s.set_bytes(&gp_prep, sizeof(gp_prep), 17u);
  s.dispatch(MTLSizeMake(1u, prep_tgs, 1u), MTLSizeMake(32u, 1u, 1u));

  s.set_pipeline(psos.moe_router);
  s.set_buffer(mk_buf(sc, L.mws_gate), 0u); s.set_buffer(mk_ref(b.moe_router_bias_f32), 1u);
  s.set_buffer(mk_buf(sc, L.mws_ids), 2u); s.set_buffer(mk_buf(sc, L.mws_w), 3u);
  s.set_bytes(&rp, sizeof(rp), 4u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  // Wave 3: GDP recurrence H=3 + MoE bucket_compact + FITQ w1 input rotation!
  M5FitqGdpParamsHost gp_rec = gp_prep;
  gp_rec.save_step_states = 0u;
  s.set_pipeline(psos.gdp_recur_h3);
  s.set_buffer(mk_buf(sc, L.ws6), 0u); s.set_buffer(k_ref, 1u); s.set_buffer(v_ref, 2u);
  s.set_buffer(g_ref, 3u); s.set_buffer(b_ref, 4u); s.set_buffer(mk_buf(st.ssm_state), 5u);
  s.set_buffer(mk_buf(sc, L.ws11), 6u); s.set_buffer(mk_buf(st.ssm_state), 7u);
  s.set_bytes(&gp_rec, sizeof(gp_rec), 8u);
  s.dispatch(MTLSizeMake(4u, e.gdp_heads, 1u), MTLSizeMake(128u, 1u, 1u));

  s.set_pipeline(psos.moe_bucket_compact);
  s.set_buffer(mk_buf(sc, L.mws_ids), 0u); s.set_buffer(mk_buf(sc, L.dedup_eids), 1u);
  s.set_buffer(mk_buf(sc, L.dedup_offs), 2u); s.set_buffer(mk_buf(sc, L.dedup_slots), 3u);
  s.set_buffer(mk_buf(sc, L.dedup_ind), 4u); s.set_bytes(&dp, sizeof(dp), 5u);
  s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));

  const M5FitqRotParamsHost rp1{
      w1_rot_m, e.moe_latent_dim, shared_w1 ? 0u : e.moe_top_k, 0u, 0u, shared_w1 ? 1u : 0u};
  enc_fitq_rot(s, base_psos, small_rot1, sc, L.mws_lat, sc, L.mws_ids, b.expert_ptrs_buf, sc, L.fitq_rot, rp1);
  s.barrier();

  // Wave 4: GDP gated RMSNorm + FITQ W1 dedup (concurrent single||multi on T>=2)!
  s.set_pipeline(psos.gdp_gated_rmsnorm);
  s.set_buffer(mk_buf(sc, L.ws11), 0u); s.set_buffer(mk_buf(sc, L.ws3), 1u);
  s.set_buffer(mk_ref(b.gdp_o_norm), 2u); s.set_buffer(mk_buf(sc, L.ws12), 3u);
  s.set_bytes(&gp_rec, sizeof(gp_rec), 4u);
  s.dispatch(MTLSizeMake(e.gdp_heads, T, 1u), MTLSizeMake(64u, 1u, 1u));

  const M5FitqExecParamsHost ep1{
      e.moe_latent_dim, e.moe_inter_dim, 1u, 0u, e.relu2_clamp, 1.0f / e.relu2_clamp, w1_slot_div, 0u};
  enc_fitq_w1_all(s, false, use_dual, w1_s_psos, w1_psos, sc, L.fitq_rot, sc, L.dedup_eids,
                  sc, L.dedup_offs, sc, L.dedup_slots, sc, 0u, sc, 0u, b.expert_ptrs_buf,
                  sc, L.mws_mid, ep1, sc, L.dedup_ind, 256u);
  s.barrier();

  // Wave 5: GDP output projection + FITQ w2 input rotation (`half4`)!
  m5_encode_linear(s, psos, sc, L.ws12, b.gdp_wo, sc, L.upd1, T, false, false, e.relu2_clamp);
  const M5FitqRotParamsHost rp2{M, e.moe_inter_dim, 0u, 1u, 0u, 0u};
  enc_fitq_rot(s, base_psos, false, sc, L.mws_mid, sc, L.mws_ids, b.expert_ptrs_buf, sc, L.fitq_rot, rp2);
  s.barrier();

  // Wave 6: Mixer wide_write_read_norm + FITQ W2 dedup (concurrent single||multi on T>=2)!
  const M5FitqWideFusedParamsHost wfp{
      T, e.dim, e.num_residuals, 0u, 0u, 0u, e.wide_max_forget, e.norm_eps};
  s.set_pipeline(psos.wide_write_read_norm);
  s.set_buffer(mk_buf(sc, L.streams), 0u); s.set_buffer(mk_buf(sc, L.upd1), 1u);
  s.set_buffer(mk_buf(sc, L.upd1), 2u); s.set_buffer(mk_ref(b.attn_write_logit), 3u);
  s.set_buffer(mk_ref(b.attn_ret_logit), 4u); s.set_buffer(mk_ref(b.ffn_read_logit), 5u);
  s.set_buffer(mk_ref(b.ffn_norm), 6u); s.set_buffer(mk_buf(sc, L.norm1), 7u);
  s.set_buffer(mk_ref(b.ffn_read_logit), 8u); s.set_buffer(mk_ref(b.ffn_norm), 9u);
  s.set_buffer(mk_buf(sc, L.upd2), 10u); s.set_bytes(&wfp, sizeof(wfp), 11u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));

  const M5FitqExecParamsHost ep2{
      e.moe_inter_dim, e.moe_latent_dim, split_k, 0u, e.relu2_clamp, 1.0f / e.relu2_clamp, 1u, 0u};
  enc_fitq_w2_all(s, false, use_dual, w2_s_psos, w2_psos, sc, L.fitq_rot, sc, L.mws_w,
                  sc, L.dedup_eids, sc, L.dedup_offs, sc, L.dedup_slots, sc, 0u, sc, 0u,
                  b.expert_ptrs_buf, sc, L.mws_slot_out, ep2, sc, L.dedup_ind, 256u);
  s.barrier();

  // Wave 7: shared_w1 || FUSED deterministic 0..9 FITQ W2 reduction + latent RMSNorm!
  m5_encode_linear(s, psos, sc, L.norm1, b.shared_w1, sc, L.ws1, T, true, false, e.relu2_clamp);
  struct { std::uint32_t T, top_k, latent_dim; float eps; } rnp{T, e.moe_top_k, e.moe_latent_dim, e.norm_eps};
  s.set_pipeline(psos.moe_w2_reduce_rmsnorm);
  s.set_buffer(mk_buf(sc, L.mws_slot_out), 0u); s.set_buffer(mk_ref(b.moe_latent_norm), 1u);
  s.set_buffer(mk_buf(sc, L.mws_routed_norm), 2u); s.set_bytes(&rnp, sizeof(rnp), 3u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  // Wave 8: shared_w2 (-> L.upd2) || moe_up (-> L.upd1) CONCURRENT (Wave 9 eliminated!)
  m5_encode_linear(s, psos, sc, L.ws1, b.shared_w2, sc, L.upd2, T, false, false, e.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.mws_routed_norm, b.moe_up, sc, L.upd1, T, false, false, e.relu2_clamp);
  s.barrier();
}

void oxil_metal_m5_verify_fitq_moe(
    std::uint32_t t,
    std::uint32_t num_experts,
    std::uint32_t top_k,
    std::uint32_t latent_dim,
    std::uint32_t inter_dim,
    std::uint32_t w1_code,
    std::uint32_t w2_code,
    std::uint32_t w1_rot_in,
    std::uint32_t w2_rot_in,
    bool force_mixed,
    float clamp_scale,
    rust::Slice<const std::uint16_t> x_bf16,
    rust::Slice<const std::uint32_t> topk_ids,
    rust::Slice<const float> topk_weights,
    rust::Slice<const std::uint32_t> w1_words,
    rust::Slice<const float> w1_rscale,
    rust::Slice<const std::uint32_t> w1_isign,
    rust::Slice<const std::uint32_t> w1_osign,
    rust::Slice<const std::uint32_t> w2_words,
    rust::Slice<const float> w2_rscale,
    rust::Slice<const std::uint32_t> w2_isign,
    rust::Slice<const std::uint32_t> w2_osign,
    rust::Slice<std::uint16_t> out_bf16) {
  @autoreleasepool {
    if (t == 0u || num_experts == 0u || num_experts > 512u || top_k == 0u || top_k > 16u ||
        latent_dim == 0u || inter_dim == 0u || (latent_dim % 128u) != 0u || (inter_dim % 128u) != 0u ||
        !(clamp_scale > 0.0f && std::isfinite(clamp_scale)) ||
        out_bf16.size() < std::size_t(t) * latent_dim) {
      throw std::runtime_error("oxil-metal m5 fitq verify: invalid dimensions or output slice");
    }
    validate_fitq_rot_in(w1_rot_in, latent_dim);
    validate_fitq_rot_in(w2_rot_in, inter_dim);
    const std::size_t M_sz = std::size_t(t) * std::size_t(top_k);
    const std::size_t tiles_e = std::size_t(inter_dim / 16u) * std::size_t(latent_dim / 16u);
    const std::size_t w1_wu = tiles_e * fitq_tile_words_host(w1_code), w2_wu = tiles_e * fitq_tile_words_host(w2_code);
    if (x_bf16.size() < std::size_t(t) * latent_dim || topk_ids.size() < M_sz || topk_weights.size() < M_sz ||
        w1_words.size() < std::size_t(num_experts) * w1_wu || w1_rscale.size() < std::size_t(num_experts) * inter_dim ||
        w1_isign.size() < std::size_t(num_experts) * (latent_dim / 32u) || w1_osign.size() < std::size_t(num_experts) * (inter_dim / 32u) ||
        w2_words.size() < std::size_t(num_experts) * w2_wu || w2_rscale.size() < std::size_t(num_experts) * latent_dim ||
        w2_isign.size() < std::size_t(num_experts) * (inter_dim / 32u) || w2_osign.size() < std::size_t(num_experts) * (latent_dim / 32u)) {
      throw std::runtime_error("oxil-metal m5 fitq verify: input weight/activation slice too short");
    }
    for (std::size_t i = 0u; i < M_sz; ++i) {
      if (topk_ids[i] >= num_experts) throw std::runtime_error("oxil-metal m5 fitq verify: topk_ids out of range");
    }
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    auto mk_shared = [&](const void* src, std::size_t bytes) -> id<MTLBuffer> {
      id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(bytes, 16u)
                                         options:MTLResourceStorageModeShared];
      if (!b) throw std::runtime_error("oxil-metal m5 fitq verify: alloc failed");
      if (src && bytes > 0u) std::memcpy(b.contents, src, bytes);
      return b;
    };

    const std::uint32_t M = t * top_k;
    const bool use_scratch_rot = (t <= 15u), use_mma = (t >= 16u && (latent_dim % 64u) == 0u && (inter_dim % 64u) == 0u);
    const std::uint32_t split_k = 1u;
    id<MTLBuffer> x_buf = mk_shared(x_bf16.data(), x_bf16.size() * 2u);
    id<MTLBuffer> ids_buf = mk_shared(topk_ids.data(), topk_ids.size() * 4u);
    id<MTLBuffer> w_buf = mk_shared(topk_weights.data(), topk_weights.size() * 4u);
    id<MTLBuffer> w1w_buf = mk_shared(w1_words.data(), w1_words.size() * 4u);
    id<MTLBuffer> w1r_buf = mk_shared(w1_rscale.data(), w1_rscale.size() * 4u);
    id<MTLBuffer> w1i_buf = mk_shared(w1_isign.data(), w1_isign.size() * 4u);
    id<MTLBuffer> w1o_buf = mk_shared(w1_osign.data(), w1_osign.size() * 4u);
    id<MTLBuffer> w2w_buf = mk_shared(w2_words.data(), w2_words.size() * 4u);
    id<MTLBuffer> w2r_buf = mk_shared(w2_rscale.data(), w2_rscale.size() * 4u);
    id<MTLBuffer> w2i_buf = mk_shared(w2_isign.data(), w2_isign.size() * 4u);
    id<MTLBuffer> w2o_buf = mk_shared(w2_osign.data(), w2_osign.size() * 4u);
    const std::size_t w1_we = w1_wu * 4u, w2_we = w2_wu * 4u;
    id<MTLBuffer> eptrs_buf = mk_shared(nullptr, std::size_t(num_experts) * sizeof(M5FitqExpertPtrsHost));
    auto* ep = static_cast<M5FitqExpertPtrsHost*>(eptrs_buf.contents);
    for (std::uint32_t e = 0u; e < num_experts; ++e) {
      ep[e] = M5FitqExpertPtrsHost{
          w1w_buf.gpuAddress + std::size_t(e) * w1_we, w1r_buf.gpuAddress + std::size_t(e) * inter_dim * 4u,
          w1i_buf.gpuAddress + std::size_t(e) * (latent_dim / 32u) * 4u, w1o_buf.gpuAddress + std::size_t(e) * (inter_dim / 32u) * 4u,
          w2w_buf.gpuAddress + std::size_t(e) * w2_we, w2r_buf.gpuAddress + std::size_t(e) * latent_dim * 4u,
          w2i_buf.gpuAddress + std::size_t(e) * (inter_dim / 32u) * 4u, w2o_buf.gpuAddress + std::size_t(e) * (latent_dim / 32u) * 4u,
          w1_code, w1_rot_in, w2_code, w2_rot_in,
      };
    }
    id<MTLBuffer> eids_buf = mk_shared(nullptr, std::max<std::size_t>(1024u, std::size_t(num_experts) * 2u) * 4u);
    id<MTLBuffer> offs_buf = mk_shared(nullptr, std::max<std::size_t>(1152u, std::size_t(num_experts) * 2u + 128u) * 4u);
    id<MTLBuffer> slots_buf = mk_shared(nullptr, std::size_t(M) * 4u);
    id<MTLBuffer> tdesc_buf = mk_shared(nullptr, (std::size_t(num_experts) + std::size_t(M) / 32u + 16u) * 8u);
    id<MTLBuffer> ind_buf = mk_shared(nullptr, 128u);
    id<MTLBuffer> rot1_buf = mk_shared(nullptr, std::size_t(M) * latent_dim * 2u);
    id<MTLBuffer> mid_buf = mk_shared(nullptr, std::size_t(M) * inter_dim * 2u);
    id<MTLBuffer> rot2_buf = mk_shared(nullptr, use_scratch_rot ? (std::size_t(M) * inter_dim * 2u) : 16u);
    id<MTLBuffer> w2out_buf = mk_shared(nullptr, std::size_t(M) * latent_dim * 2u);
    id<MTLBuffer> out_buf = mk_shared(nullptr, std::size_t(t) * latent_dim * 2u);

    const bool std_hw = (((latent_dim >> 4u) & 31u) == 16u) && (((inter_dim >> 4u) & 31u) == 0u);
    const bool prefer_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
    const bool use_nax = use_mma && prefer_m4 && ctx.caps().has_metal4_nax;
    const bool use_flat = use_nax || use_mma;
    const std::uint32_t exec_tg = use_nax ? 128u : 256u;
    const bool use_dual = (!use_mma && std_hw && t >= 2u);
    const int exec_mode = use_nax ? 4 : (use_mma ? 1 : (!std_hw ? 3 : ((t >= 2u) ? 2 : 0)));
    const auto& psos = mistral5_psos();
    const auto& base_psos = get_fitq_base_psos();
    const auto& w1_psos = get_fitq_exec_psos(force_mixed ? -1 : int(w1_code), exec_mode);
    const auto& w2_psos = get_fitq_exec_psos(force_mixed ? -1 : int(w2_code), exec_mode);
    const auto& w1_s_psos = use_dual ? get_fitq_exec_psos(force_mixed ? -1 : int(w1_code), 0) : w1_psos;
    const auto& w2_s_psos = use_dual ? get_fitq_exec_psos(force_mixed ? -1 : int(w2_code), 0) : w2_psos;

    OxilCommandStream s(prefer_m4, false);
    s.begin();
#if OXIL_HAS_METAL32_SDK
    id<MTLResidencySet> rset = nil;
    if (@available(macOS 15.0, *)) {
      if (ctx.caps().has_residency_set) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = 32;
        NSError* err = nil;
        rset = [dev newResidencySetWithDescriptor:desc error:&err];
        if (rset) {
          id<MTLBuffer> all[] = {
              x_buf, ids_buf, w_buf, w1w_buf, w1r_buf, w1i_buf, w1o_buf,
              w2w_buf, w2r_buf, w2i_buf, w2o_buf, eptrs_buf,
              eids_buf, offs_buf, slots_buf, tdesc_buf, ind_buf, rot1_buf, mid_buf, rot2_buf, w2out_buf, out_buf};
          for (id<MTLBuffer> b : all) [rset addAllocation:b];
          s.add_internal_residency(rset);
          [rset commit];
          s.use_residency_set(rset);
        }
      }
    }
    if (!rset) {
      s.use_resources({w1w_buf, w1r_buf, w1i_buf, w1o_buf, w2w_buf, w2r_buf, w2i_buf, w2o_buf},
                      MTLResourceUsageRead);
    }
#else
    s.use_resources({w1w_buf, w1r_buf, w1i_buf, w1o_buf, w2w_buf, w2r_buf, w2i_buf, w2o_buf},
                    MTLResourceUsageRead);
#endif
    const M5MoeDedupParamsHost dp{
        t, top_k, latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale, num_experts,
        use_nax ? 64u : (use_mma ? 32u : split_k)};
    if (use_flat) {
      s.set_pipeline(psos.moe_bucket_slots);
      s.set_buffer(mk_buf(ids_buf), 0u); s.set_buffer(mk_buf(tdesc_buf), 1u);
      s.set_buffer(mk_buf(slots_buf), 2u); s.set_buffer(mk_buf(ind_buf), 3u);
      s.set_bytes(&dp, sizeof(dp), 4u);
      s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    } else {
      s.set_pipeline(psos.moe_bucket_compact);
      s.set_buffer(mk_buf(ids_buf), 0u); s.set_buffer(mk_buf(eids_buf), 1u);
      s.set_buffer(mk_buf(offs_buf), 2u); s.set_buffer(mk_buf(slots_buf), 3u);
      s.set_buffer(mk_buf(ind_buf), 4u); s.set_bytes(&dp, sizeof(dp), 5u);
      s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    }

    const std::size_t w1_iw = latent_dim / 32u;
    bool shared_w1_isign = (num_experts >= 1u && w1_isign.size() >= std::size_t(num_experts) * w1_iw);
    for (std::uint32_t e = 1u; shared_w1_isign && e < num_experts; ++e) {
      if (std::memcmp(w1_isign.data(), w1_isign.data() + std::size_t(e) * w1_iw, w1_iw * 4u) != 0) {
        shared_w1_isign = false;
      }
    }
    const std::uint32_t w1_rot_m = shared_w1_isign ? t : M;
    const std::uint32_t w1_slot_div = shared_w1_isign ? top_k : 1u;

    const M5FitqRotParamsHost rp1{
        w1_rot_m, latent_dim, shared_w1_isign ? 0u : top_k, 0u, 0u, shared_w1_isign ? 1u : 0u};
    enc_fitq_rot(s, base_psos, w1_rot_in <= 256u, x_buf, 0u, ids_buf, 0u, eptrs_buf, rot1_buf, 0u, rp1);
    s.barrier();

    const M5FitqExecParamsHost ep1{
        latent_dim, inter_dim, 1u, 0u, clamp_scale, 1.0f / clamp_scale, w1_slot_div, 0u};
    enc_fitq_w1_all(s, use_flat, use_dual, w1_s_psos, w1_psos, rot1_buf, 0u, eids_buf, 0u,
                    offs_buf, 0u, slots_buf, 0u, tdesc_buf, 0u, slots_buf, 0u, eptrs_buf,
                    mid_buf, 0u, ep1, ind_buf, 0u, exec_tg);
    s.barrier();

    id<MTLBuffer> w2_in_buf = use_scratch_rot ? rot2_buf : mid_buf;
    const M5FitqRotParamsHost rp2{M, inter_dim, 0u, 1u, 0u, 0u};
    enc_fitq_rot(s, base_psos, w2_rot_in <= 256u, mid_buf, 0u, ids_buf, 0u, eptrs_buf, w2_in_buf, 0u, rp2);
    s.barrier();

    const M5FitqExecParamsHost ep2{
        inter_dim, latent_dim, split_k, 0u, clamp_scale, 1.0f / clamp_scale, 1u, 0u};
    enc_fitq_w2_all(s, use_flat, use_dual, w2_s_psos, w2_psos, w2_in_buf, 0u, w_buf, 0u, eids_buf, 0u,
                    offs_buf, 0u, slots_buf, 0u, tdesc_buf, 0u, slots_buf, 0u, eptrs_buf,
                    w2out_buf, 0u, ep2, ind_buf, 0u, exec_tg);
    s.barrier();

    s.set_pipeline(psos.moe_w2_reduce);
    s.set_buffer(mk_buf(w2out_buf), 0u);
    s.set_buffer(mk_buf(out_buf), 1u);
    s.set_bytes(&dp, sizeof(dp), 2u);
    s.dispatch(MTLSizeMake((latent_dim + 255u) / 256u, t, 1u), MTLSizeMake(256u, 1u, 1u));
    s.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      if (rset) { [rset removeAllAllocations]; [rset commit]; }
    }
#endif
    std::memcpy(out_bf16.data(), out_buf.contents, std::size_t(t) * latent_dim * sizeof(std::uint16_t));
  }
}

}  // namespace oxil::metal
