#include "oxil_mistral5_runtime.hpp"

#include "oxil-metal/src/ffi.rs.h"
#include "shaders/mistral5_fitq_moe.hpp"

#include <algorithm>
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
  std::uint64_t w1_words;
  std::uint64_t w1_rscale;
  std::uint64_t w1_isign;
  std::uint64_t w1_osign;
  std::uint64_t w2_words;
  std::uint64_t w2_rscale;
  std::uint64_t w2_isign;
  std::uint64_t w2_osign;
  std::uint32_t w1_code;
  std::uint32_t w1_rot_in;
  std::uint32_t w2_code;
  std::uint32_t w2_rot_in;
};

struct M5MoeDedupParamsHost {
  std::uint32_t T, top_k, latent_dim, inter_dim;
  float clamp_scale, inv_clamp;
  std::uint32_t num_experts, fitq_w2_splitk;
};

struct M5FitqRotParamsHost {
  std::uint32_t M, K, top_k_div, is_w2, out_is_f32, pad0;
};

struct M5FitqExecParamsHost {
  std::uint32_t K, N, split_k, x_is_f32;
  float clamp_scale, inv_clamp;
};

struct M5FitqEpilogueParamsHost {
  std::uint32_t latent_dim, top_k, split_k, pad0;
};

inline std::size_t fitq_tile_words_host(std::uint32_t code) {
  static constexpr std::size_t kWords[7] = {16u, 20u, 24u, 28u, 32u, 40u, 48u};
  if (code >= 7u) throw std::runtime_error("oxil-metal m5 fitq: invalid trellis code");
  return kWords[code];
}

inline void validate_fitq_rot_in(std::uint32_t rot_in, std::size_t dim) {
  if (rot_in == 1u) return;
  const bool pow2 = (rot_in >= 16u && rot_in <= 4096u && (rot_in & (rot_in - 1u)) == 0u);
  if (!pow2 || (dim % rot_in) != 0u) {
    throw std::runtime_error("oxil-metal m5 fitq: invalid rot_in (must be 1 or power-of-2 in 16..=4096 dividing K)");
  }
}

struct M5FitqBasePsos {
  id<MTLComputePipelineState> rot_pairs = nil;
  id<MTLComputePipelineState> w2_splitk_epilogue = nil;
};

struct M5FitqExecPsos {
  id<MTLComputePipelineState> w1 = nil;
  id<MTLComputePipelineState> w2 = nil;
};

std::mutex g_m5_fitq_pso_mu;
M5FitqBasePsos g_m5_fitq_base;
// Index [0..6] = homogeneous codes t2..t6, [7] = mixed; [0] = decode (chunk=2), [1] = prefill (chunk=4).
M5FitqExecPsos g_m5_fitq_exec[8][2];

const M5FitqBasePsos& get_fitq_base_psos() {
  std::lock_guard<std::mutex> lk(g_m5_fitq_pso_mu);
  if (!g_m5_fitq_base.rot_pairs) {
    auto& ctx = OxilContext::instance();
    const std::string src = build_mistral5_fitq_rot_source();
    g_m5_fitq_base.rot_pairs =
        ctx.get_pipeline("m5_fitq_rot_pairs_v1", src.c_str(), "oxil_m5_fitq_rot_pairs", 31u);
    g_m5_fitq_base.w2_splitk_epilogue = ctx.get_pipeline(
        "m5_fitq_w2_splitk_epilogue_v2", src.c_str(), "oxil_m5_fitq_w2_splitk_epilogue", 31u);
    ctx.flush_binary_archive();
  }
  return g_m5_fitq_base;
}

const M5FitqExecPsos& get_fitq_exec_psos(int code_or_mixed, bool prefill) {
  const int slot = (code_or_mixed >= 0 && code_or_mixed < 7) ? code_or_mixed : 7;
  const int mode = prefill ? 1 : 0;
  std::lock_guard<std::mutex> lk(g_m5_fitq_pso_mu);
  auto& entry = g_m5_fitq_exec[slot][mode];
  if (!entry.w1) {
    auto& ctx = OxilContext::instance();
    const bool is_mixed = (slot == 7);
    const int code = is_mixed ? 0 : slot;
    const int max_chunk = prefill ? 4 : 2;
    const std::string src = build_mistral5_fitq_moe_exec_source(is_mixed, code, max_chunk);
    const std::string tag = (is_mixed ? "mix" : ("c" + std::to_string(code))) +
                            (prefill ? "_p4_v1" : "_d2_v1");
    entry.w1 = ctx.get_pipeline(("m5_fitq_w1_" + tag).c_str(), src.c_str(), "oxil_m5_fitq_moe_w1", 31u);
    entry.w2 = ctx.get_pipeline(("m5_fitq_w2_" + tag).c_str(), src.c_str(), "oxil_m5_fitq_moe_w2", 31u);
    ctx.flush_binary_archive();
  }
  return entry;
}

}  // namespace

id<MTLBuffer> m5_build_fitq_expert_ptrs_buf(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const rust::Vec<M5FitqExpertDesc>& experts,
    std::vector<id<MTLBuffer>>& used_bufs,
    int& out_w1_code,
    int& out_w2_code) {
  const std::size_t n = experts.size();
  const std::size_t lat = eng.moe_latent_dim;
  const std::size_t inter = eng.moe_inter_dim;
  if (n == 0u || eng.moe_top_k == 0u || eng.moe_top_k > 16u ||
      (lat % 128u) != 0u || (inter % 128u) != 0u) {
    throw std::runtime_error("oxil-metal m5 fitq: invalid MoE dimensions or empty expert list");
  }
  const std::size_t w1_tiles = (inter / 16u) * (lat / 16u);
  const std::size_t w2_tiles = (lat / 16u) * (inter / 16u);
  const std::size_t bytes = n * sizeof(M5FitqExpertPtrsHost);
  id<MTLBuffer> tbl = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!tbl) throw std::runtime_error("oxil-metal m5 fitq: expert ptrs alloc failed");
  eng.owned_weight_bytes += bytes;
  used_bufs.push_back(tbl);

  auto* dst = static_cast<M5FitqExpertPtrsHost*>(tbl.contents);
  int c1_homog = (n > 0u) ? static_cast<int>(experts[0].w1_code) : -1;
  int c2_homog = (n > 0u) ? static_cast<int>(experts[0].w2_code) : -1;

  for (std::size_t i = 0u; i < n; ++i) {
    const auto& ex = experts[i];
    validate_fitq_rot_in(ex.w1_rot_in, lat);
    validate_fitq_rot_in(ex.w2_rot_in, inter);
    const std::size_t w1_wb = w1_tiles * fitq_tile_words_host(ex.w1_code) * sizeof(std::uint32_t);
    const std::size_t w2_wb = w2_tiles * fitq_tile_words_host(ex.w2_code) * sizeof(std::uint32_t);
    if (static_cast<int>(ex.w1_code) != c1_homog) c1_homog = -1;
    if (static_cast<int>(ex.w2_code) != c2_homog) c2_homog = -1;

    dst[i] = M5FitqExpertPtrsHost{
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w1_words_shard, ex.w1_words_off, w1_wb, used_bufs),
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w1_rscale_shard, ex.w1_rscale_off, inter * 4u, used_bufs),
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w1_isign_shard, ex.w1_isign_off, (lat / 32u) * 4u, used_bufs),
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w1_osign_shard, ex.w1_osign_off, (inter / 32u) * 4u, used_bufs),
        m5_resolve_nocopy_gpu_addr(eng, dev, ex.w2_words_shard, ex.w2_words_off, w2_wb, used_bufs),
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
  return tbl;
}

void m5_encode_fitq_moe_routed_tail(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuLinear& up, const M5BufRef& latent_norm,
    id<MTLBuffer> expert_ptrs_buf, int w1_code, int w2_code,
    id<MTLBuffer> routed_out_buf, std::size_t routed_out_off,
    const M5ScratchLayout& L,
    std::uint32_t T) {
  id<MTLBuffer> sc = e.scratch_buf;
  const bool use_f32_rot = (T <= 15u);
  const bool prefill_chunk = (T >= 5u);
  const std::uint32_t split_k = (T == 1u) ? 4u : 1u;
  const std::uint32_t M = T * e.moe_top_k;

  const auto& base_psos = get_fitq_base_psos();
  const auto& w1_psos = get_fitq_exec_psos(w1_code, prefill_chunk);
  const auto& w2_psos = (w2_code == w1_code) ? w1_psos : get_fitq_exec_psos(w2_code, prefill_chunk);

  // Wave 1: Bucket unique active experts + rotate w1 inputs in parallel!
  const M5MoeDedupParamsHost dp{
      T, e.moe_top_k, e.moe_latent_dim, e.moe_inter_dim,
      e.relu2_clamp, 1.0f / e.relu2_clamp, e.moe_num_experts, split_k};
  s.set_pipeline(psos.moe_bucket_compact);
  s.set_buffer(mk_buf(sc, L.ws9), 0u);
  s.set_buffer(mk_buf(sc, L.dedup_eids), 1u);
  s.set_buffer(mk_buf(sc, L.dedup_offs), 2u);
  s.set_buffer(mk_buf(sc, L.dedup_slots), 3u);
  s.set_buffer(mk_buf(sc, L.dedup_ind), 4u);
  s.set_bytes(&dp, sizeof(dp), 5u);
  s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));

  const std::size_t w1_rot_off = use_f32_rot ? L.fitq_rot : L.ws1;
  const M5FitqRotParamsHost rp1{M, e.moe_latent_dim, e.moe_top_k, 0u, use_f32_rot ? 1u : 0u, 0u};
  s.set_pipeline(base_psos.rot_pairs);
  s.set_buffer(mk_buf(sc, L.ws0), 0u);
  s.set_buffer(mk_buf(sc, L.ws9), 1u);
  s.set_buffer(mk_buf(expert_ptrs_buf), 2u);
  s.set_buffer(mk_buf(sc, w1_rot_off), 3u);
  s.set_bytes(&rp1, sizeof(rp1), 4u);
  s.dispatch(MTLSizeMake(1u, M, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  // Wave 2: FITQ Dedup W1 (`768 -> 4096`) + FWHT-128 + osign + clamped_relu2(16.0) -> `L.ws2`.
  const M5FitqExecParamsHost ep1{
      e.moe_latent_dim, e.moe_inter_dim, 1u, use_f32_rot ? 1u : 0u,
      e.relu2_clamp, 1.0f / e.relu2_clamp};
  s.set_pipeline(w1_psos.w1);
  s.set_buffer(mk_buf(sc, w1_rot_off), 0u);
  s.set_buffer(mk_buf(sc, L.dedup_eids), 1u);
  s.set_buffer(mk_buf(sc, L.dedup_offs), 2u);
  s.set_buffer(mk_buf(sc, L.dedup_slots), 3u);
  s.set_buffer(mk_buf(expert_ptrs_buf), 4u);
  s.set_buffer(mk_buf(sc, L.ws2), 5u);
  s.set_bytes(&ep1, sizeof(ep1), 6u);
  s.dispatch_indirect(mk_buf(sc, L.dedup_ind + 32u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  // Wave 3: Rotate W2 inputs (`4096`, FP32 into `L.fitq_rot` for T<=15, IN-PLACE BF16 `L.ws2` for T>=16!).
  const std::size_t w2_rot_off = use_f32_rot ? L.fitq_rot : L.ws2;
  const M5FitqRotParamsHost rp2{M, e.moe_inter_dim, 0u, 1u, use_f32_rot ? 1u : 0u, 0u};
  s.set_pipeline(base_psos.rot_pairs);
  s.set_buffer(mk_buf(sc, L.ws2), 0u);
  s.set_buffer(mk_buf(sc, L.ws9), 1u);
  s.set_buffer(mk_buf(expert_ptrs_buf), 2u);
  s.set_buffer(mk_buf(sc, w2_rot_off), 3u);
  s.set_bytes(&rp2, sizeof(rp2), 4u);
  s.dispatch(MTLSizeMake(1u, M, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  // Wave 4: FITQ Dedup W2 (`4096 -> 768`) with split-K=4 at T=1 or direct weighted slot_out at T>=2.
  const std::size_t w2_out_off = (split_k > 1u) ? L.fitq_splitk : L.ws1;
  const M5FitqExecParamsHost ep2{
      e.moe_inter_dim, e.moe_latent_dim, split_k, use_f32_rot ? 1u : 0u,
      e.relu2_clamp, 1.0f / e.relu2_clamp};
  s.set_pipeline(w2_psos.w2);
  s.set_buffer(mk_buf(sc, w2_rot_off), 0u);
  s.set_buffer(mk_buf(sc, L.ws10), 1u);
  s.set_buffer(mk_buf(sc, L.dedup_eids), 2u);
  s.set_buffer(mk_buf(sc, L.dedup_offs), 3u);
  s.set_buffer(mk_buf(sc, L.dedup_slots), 4u);
  s.set_buffer(mk_buf(expert_ptrs_buf), 5u);
  s.set_buffer(mk_buf(sc, w2_out_off), 6u);
  s.set_bytes(&ep2, sizeof(ep2), 7u);
  s.dispatch_indirect(mk_buf(sc, L.dedup_ind + 48u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  // Wave 5: Deterministic 0..9 reduction into `L.ws6 [T, 768]`.
  if (split_k > 1u) {
    const M5FitqEpilogueParamsHost epp{e.moe_latent_dim, e.moe_top_k, split_k, 0u};
    s.set_pipeline(base_psos.w2_splitk_epilogue);
    s.set_buffer(mk_buf(sc, L.fitq_splitk), 0u);
    s.set_buffer(mk_buf(sc, L.ws9), 1u);
    s.set_buffer(mk_buf(sc, L.ws10), 2u);
    s.set_buffer(mk_buf(expert_ptrs_buf), 3u);
    s.set_buffer(mk_buf(sc, L.ws6), 4u);
    s.set_bytes(&epp, sizeof(epp), 5u);
    s.dispatch(MTLSizeMake(e.moe_latent_dim / 128u, 1u, 1u), MTLSizeMake(e.moe_top_k * 32u, 1u, 1u));
  } else {
    s.set_pipeline(psos.moe_w2_reduce);
    s.set_buffer(mk_buf(sc, L.ws1), 0u);
    s.set_buffer(mk_buf(sc, L.ws6), 1u);
    s.set_bytes(&dp, sizeof(dp), 2u);
    s.dispatch(MTLSizeMake((e.moe_latent_dim + 255u) / 256u, T, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  s.barrier();

  m5_encode_rmsnorm(s, psos, sc, L.ws6, sc, L.ws6, latent_norm, sc, L.ws0, T, e.moe_latent_dim, false, e.norm_eps);
  s.barrier();
  m5_encode_linear(s, psos, sc, L.ws0, up, routed_out_buf, routed_out_off, T, false, false, e.relu2_clamp);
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
    if (t == 0u || num_experts == 0u || top_k == 0u || top_k > 16u ||
        (latent_dim % 128u) != 0u || (inter_dim % 128u) != 0u ||
        out_bf16.size() < std::size_t(t) * latent_dim) {
      throw std::runtime_error("oxil-metal m5 fitq verify: invalid dimensions or output slice");
    }
    validate_fitq_rot_in(w1_rot_in, latent_dim);
    validate_fitq_rot_in(w2_rot_in, inter_dim);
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
    const bool use_f32_rot = (t <= 15u);
    const bool prefill_chunk = (t >= 5u);
    const std::uint32_t split_k = (t == 1u) ? 4u : 1u;

    id<MTLBuffer> x_buf = mk_shared(x_bf16.data(), x_bf16.size() * sizeof(std::uint16_t));
    id<MTLBuffer> ids_buf = mk_shared(topk_ids.data(), topk_ids.size() * sizeof(std::uint32_t));
    id<MTLBuffer> w_buf = mk_shared(topk_weights.data(), topk_weights.size() * sizeof(float));
    id<MTLBuffer> w1w_buf = mk_shared(w1_words.data(), w1_words.size() * sizeof(std::uint32_t));
    id<MTLBuffer> w1r_buf = mk_shared(w1_rscale.data(), w1_rscale.size() * sizeof(float));
    id<MTLBuffer> w1i_buf = mk_shared(w1_isign.data(), w1_isign.size() * sizeof(std::uint32_t));
    id<MTLBuffer> w1o_buf = mk_shared(w1_osign.data(), w1_osign.size() * sizeof(std::uint32_t));
    id<MTLBuffer> w2w_buf = mk_shared(w2_words.data(), w2_words.size() * sizeof(std::uint32_t));
    id<MTLBuffer> w2r_buf = mk_shared(w2_rscale.data(), w2_rscale.size() * sizeof(float));
    id<MTLBuffer> w2i_buf = mk_shared(w2_isign.data(), w2_isign.size() * sizeof(std::uint32_t));
    id<MTLBuffer> w2o_buf = mk_shared(w2_osign.data(), w2_osign.size() * sizeof(std::uint32_t));

    const std::size_t w1_we = (inter_dim / 16u) * (latent_dim / 16u) * fitq_tile_words_host(w1_code) * 4u;
    const std::size_t w2_we = (latent_dim / 16u) * (inter_dim / 16u) * fitq_tile_words_host(w2_code) * 4u;
    id<MTLBuffer> eptrs_buf = mk_shared(nullptr, std::size_t(num_experts) * sizeof(M5FitqExpertPtrsHost));
    auto* ep = static_cast<M5FitqExpertPtrsHost*>(eptrs_buf.contents);
    for (std::uint32_t e = 0u; e < num_experts; ++e) {
      ep[e] = M5FitqExpertPtrsHost{
          w1w_buf.gpuAddress + std::size_t(e) * w1_we,
          w1r_buf.gpuAddress + std::size_t(e) * inter_dim * 4u,
          w1i_buf.gpuAddress + std::size_t(e) * (latent_dim / 32u) * 4u,
          w1o_buf.gpuAddress + std::size_t(e) * (inter_dim / 32u) * 4u,
          w2w_buf.gpuAddress + std::size_t(e) * w2_we,
          w2r_buf.gpuAddress + std::size_t(e) * latent_dim * 4u,
          w2i_buf.gpuAddress + std::size_t(e) * (inter_dim / 32u) * 4u,
          w2o_buf.gpuAddress + std::size_t(e) * (latent_dim / 32u) * 4u,
          w1_code, w1_rot_in, w2_code, w2_rot_in,
      };
    }

    id<MTLBuffer> eids_buf = mk_shared(nullptr, std::size_t(num_experts) * 4u);
    id<MTLBuffer> offs_buf = mk_shared(nullptr, (std::size_t(num_experts) + 1u) * 4u);
    id<MTLBuffer> slots_buf = mk_shared(nullptr, std::size_t(M) * 4u);
    id<MTLBuffer> ind_buf = mk_shared(nullptr, 64u);
    const std::size_t rot1_bytes = std::size_t(M) * latent_dim * (use_f32_rot ? 4u : 2u);
    const std::size_t mid_bytes = std::size_t(M) * inter_dim * 2u;
    const std::size_t rot2_bytes = use_f32_rot ? (std::size_t(M) * inter_dim * 4u) : 16u;
    id<MTLBuffer> rot1_buf = mk_shared(nullptr, rot1_bytes);
    id<MTLBuffer> mid_buf = mk_shared(nullptr, mid_bytes);
    id<MTLBuffer> rot2_buf = mk_shared(nullptr, rot2_bytes);
    id<MTLBuffer> w2out_buf = mk_shared(
        nullptr, (split_k > 1u) ? (std::size_t(M) * split_k * latent_dim * 4u) : (std::size_t(M) * latent_dim * 2u));
    id<MTLBuffer> out_buf = mk_shared(nullptr, std::size_t(t) * latent_dim * 2u);

    const auto& psos = mistral5_psos();
    const auto& base_psos = get_fitq_base_psos();
    const auto& w1_psos = get_fitq_exec_psos(force_mixed ? -1 : int(w1_code), prefill_chunk);
    const auto& w2_psos = get_fitq_exec_psos(force_mixed ? -1 : int(w2_code), prefill_chunk);

    const bool prefer_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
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
              eids_buf, offs_buf, slots_buf, ind_buf, rot1_buf, mid_buf, rot2_buf, w2out_buf, out_buf};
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
        t, top_k, latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale, num_experts, split_k};
    s.set_pipeline(psos.moe_bucket_compact);
    s.set_buffer(mk_buf(ids_buf), 0u);
    s.set_buffer(mk_buf(eids_buf), 1u);
    s.set_buffer(mk_buf(offs_buf), 2u);
    s.set_buffer(mk_buf(slots_buf), 3u);
    s.set_buffer(mk_buf(ind_buf), 4u);
    s.set_bytes(&dp, sizeof(dp), 5u);
    s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));

    const M5FitqRotParamsHost rp1{M, latent_dim, top_k, 0u, use_f32_rot ? 1u : 0u, 0u};
    s.set_pipeline(base_psos.rot_pairs);
    s.set_buffer(mk_buf(x_buf), 0u);
    s.set_buffer(mk_buf(ids_buf), 1u);
    s.set_buffer(mk_buf(eptrs_buf), 2u);
    s.set_buffer(mk_buf(rot1_buf), 3u);
    s.set_bytes(&rp1, sizeof(rp1), 4u);
    s.dispatch(MTLSizeMake(1u, M, 1u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();

    const M5FitqExecParamsHost ep1{latent_dim, inter_dim, 1u, use_f32_rot ? 1u : 0u, clamp_scale, 1.0f / clamp_scale};
    s.set_pipeline(w1_psos.w1);
    s.set_buffer(mk_buf(rot1_buf), 0u);
    s.set_buffer(mk_buf(eids_buf), 1u);
    s.set_buffer(mk_buf(offs_buf), 2u);
    s.set_buffer(mk_buf(slots_buf), 3u);
    s.set_buffer(mk_buf(eptrs_buf), 4u);
    s.set_buffer(mk_buf(mid_buf), 5u);
    s.set_bytes(&ep1, sizeof(ep1), 6u);
    s.dispatch_indirect(mk_buf(ind_buf, 32u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();

    id<MTLBuffer> w2_in_buf = use_f32_rot ? rot2_buf : mid_buf;
    const M5FitqRotParamsHost rp2{M, inter_dim, 0u, 1u, use_f32_rot ? 1u : 0u, 0u};
    s.set_pipeline(base_psos.rot_pairs);
    s.set_buffer(mk_buf(mid_buf), 0u);
    s.set_buffer(mk_buf(ids_buf), 1u);
    s.set_buffer(mk_buf(eptrs_buf), 2u);
    s.set_buffer(mk_buf(w2_in_buf), 3u);
    s.set_bytes(&rp2, sizeof(rp2), 4u);
    s.dispatch(MTLSizeMake(1u, M, 1u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();

    const M5FitqExecParamsHost ep2{inter_dim, latent_dim, split_k, use_f32_rot ? 1u : 0u, clamp_scale, 1.0f / clamp_scale};
    s.set_pipeline(w2_psos.w2);
    s.set_buffer(mk_buf(w2_in_buf), 0u);
    s.set_buffer(mk_buf(w_buf), 1u);
    s.set_buffer(mk_buf(eids_buf), 2u);
    s.set_buffer(mk_buf(offs_buf), 3u);
    s.set_buffer(mk_buf(slots_buf), 4u);
    s.set_buffer(mk_buf(eptrs_buf), 5u);
    s.set_buffer(mk_buf(w2out_buf), 6u);
    s.set_bytes(&ep2, sizeof(ep2), 7u);
    s.dispatch_indirect(mk_buf(ind_buf, 48u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();

    if (split_k > 1u) {
      const M5FitqEpilogueParamsHost epp{latent_dim, top_k, split_k, 0u};
      s.set_pipeline(base_psos.w2_splitk_epilogue);
      s.set_buffer(mk_buf(w2out_buf), 0u);
      s.set_buffer(mk_buf(ids_buf), 1u);
      s.set_buffer(mk_buf(w_buf), 2u);
      s.set_buffer(mk_buf(eptrs_buf), 3u);
      s.set_buffer(mk_buf(out_buf), 4u);
      s.set_bytes(&epp, sizeof(epp), 5u);
      s.dispatch(MTLSizeMake(latent_dim / 128u, 1u, 1u), MTLSizeMake(top_k * 32u, 1u, 1u));
    } else {
      s.set_pipeline(psos.moe_w2_reduce);
      s.set_buffer(mk_buf(w2out_buf), 0u);
      s.set_buffer(mk_buf(out_buf), 1u);
      s.set_bytes(&dp, sizeof(dp), 2u);
      s.dispatch(MTLSizeMake((latent_dim + 255u) / 256u, t, 1u), MTLSizeMake(256u, 1u, 1u));
    }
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
