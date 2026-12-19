#include "oxil_mistral5_runtime.hpp"

#include "oxil-metal/src/ffi.rs.h"
#include "shaders/mistral5_batch.hpp"
#include "shaders/mistral5_common.hpp"
#include "shaders/mistral5_dsa.hpp"
#include "shaders/mistral5_gdp.hpp"
#include "shaders/mistral5_linear.hpp"
#include "shaders/mistral5_lm_head.hpp"
#include "shaders/mistral5_moe.hpp"
#include "shaders/mistral5_moe_dedup.hpp"
#include "shaders/mistral5_moe_grouped.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

namespace oxil::metal {

namespace {

constexpr std::size_t kWinBytes = 128ULL << 20;         // 128 MiB zero-copy NoCopy windows
constexpr std::size_t kSmallCopyLimit = 1ULL << 20;     // <= 1 MiB tensors packed into compact slabs
constexpr std::size_t kSmallSlabBytes = 32ULL << 20;    // 32 MiB slab for norms/convs/biases/logits

inline std::size_t align_page(std::size_t n) {
  constexpr std::size_t kPage = 16384u;
  return (n + kPage - 1u) & ~(kPage - 1u);
}

inline std::size_t align64(std::size_t n) {
  return (n + 63u) & ~std::size_t(63u);
}

inline float bf16_to_f32_cpu(std::uint16_t h) {
  std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline std::uint8_t f32_to_fp8_e4m3_cpu(float v) {
  if (!std::isfinite(v)) return 0u;
  if (v > 448.0f) v = 448.0f;
  if (v < -448.0f) v = -448.0f;
  std::uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  const std::uint8_t sign = static_cast<std::uint8_t>((bits >> 24u) & 0x80u);
  const float av = std::fabs(v);
  if (av == 0.0f) return sign;
  if (av < (1.0f / 64.0f)) {
    std::uint32_t m = static_cast<std::uint32_t>(std::nearbyintf(av * 512.0f));
    if (m > 7u) m = 7u;
    return static_cast<std::uint8_t>(sign | m);
  }
  std::uint32_t ab = 0u;
  std::memcpy(&ab, &av, sizeof(ab));
  int exp = static_cast<int>((ab >> 23u) & 0xFFu) - 120;
  const std::uint32_t frac = ab & 0x7FFFFFu;
  const std::uint32_t lsb = (frac >> 20u) & 1u;
  std::uint32_t m = (frac + 0x7FFFFu + lsb) >> 20u;
  if (m >= 8u) { m = 0u; exp += 1; }
  if (exp > 15 || (exp == 15 && m >= 7u)) { exp = 15; m = 6u; }
  if (exp <= 0) return sign;
  return static_cast<std::uint8_t>(sign | (static_cast<std::uint32_t>(exp) << 3u) | (m & 7u));
}

inline std::uint8_t f32_pow2_to_ue8m0(float s) {
  if (!(s > 0.0f)) return 0u;
  std::uint32_t bits = 0u;
  std::memcpy(&bits, &s, sizeof(bits));
  std::uint32_t exp = (bits >> 23u) & 0xFFu;
  if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
  return static_cast<std::uint8_t>(std::min<std::uint32_t>(exp, 254u));
}

struct ResolvedSlice {
  id<MTLBuffer> buf = nil;
  std::size_t off = 0;
  std::uint64_t gpu_addr = 0;
};

ResolvedSlice alloc_small_copy(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const void* src,
    std::size_t byte_len,
    std::vector<id<MTLBuffer>>& used_bufs) {
  const std::size_t need = align64(std::max<std::size_t>(byte_len, 16u));
  if (!eng.active_small_slab || eng.small_slab_cursor + need > kSmallSlabBytes) {
    const std::size_t slab_sz = std::max<std::size_t>(kSmallSlabBytes, align_page(need));
    eng.active_small_slab = [dev newBufferWithLength:slab_sz options:MTLResourceStorageModeShared];
    if (!eng.active_small_slab) {
      throw std::runtime_error("oxil-metal m5: small slab alloc failed");
    }
    eng.owned_weight_bufs.push_back(eng.active_small_slab);
    eng.owned_weight_bytes += slab_sz;
    eng.small_slab_cursor = 0u;
  }
  const std::size_t off = eng.small_slab_cursor;
  std::memcpy(static_cast<std::uint8_t*>(eng.active_small_slab.contents) + off, src, byte_len);
  eng.small_slab_cursor += need;
  used_bufs.push_back(eng.active_small_slab);
  return ResolvedSlice{eng.active_small_slab, off, eng.active_small_slab.gpuAddress + off};
}

ResolvedSlice resolve_slice(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    std::uint32_t shard_idx,
    std::uint64_t byte_offset,
    std::size_t byte_len,
    std::vector<id<MTLBuffer>>& used_bufs,
    bool allow_small_pack = true) {
  if (shard_idx >= eng.shards.size()) {
    throw std::runtime_error("oxil-metal m5: shard_idx out of range");
  }
  auto& sh = eng.shards[shard_idx];
  const std::size_t off = static_cast<std::size_t>(byte_offset);
  if (off > sh.mmap_len || byte_len > sh.mmap_len - off) {
    throw std::runtime_error("oxil-metal m5: tensor slice out of shard bounds");
  }
  // Consolidate tiny non-expert tensors (<= 1 MiB) into a compact slab so reading a 6 KB norm
  // never drags a 128 MiB expert window from another layer into this stage's residency set!
  if (allow_small_pack && byte_len <= kSmallCopyLimit) {
    const void* src = static_cast<const std::uint8_t*>(sh.mmap_ptr) + off;
    return alloc_small_copy(eng, dev, src, byte_len, used_bufs);
  }
  const std::size_t end = off + std::max<std::size_t>(byte_len, 1u);
  const std::size_t wi = off / kWinBytes;
  if (wi < sh.windows.size() && end <= sh.windows[wi].file_end) {
    const auto& win = sh.windows[wi];
    const std::size_t local = off - win.file_start;
    used_bufs.push_back(win.buf);
    return ResolvedSlice{win.buf, local, win.gpu_addr + local};
  }
  const std::size_t p_start = off & ~std::size_t(16383u);
  const std::size_t p_end = std::min<std::size_t>(sh.mmap_len, align_page(end));
  const std::size_t p_len = p_end - p_start;
  auto* ptr = static_cast<std::uint8_t*>(sh.mmap_ptr) + p_start;
  id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                             length:p_len
                                            options:MTLResourceStorageModeShared
                                        deallocator:nil];
  if (!buf) {
    throw std::runtime_error("oxil-metal m5: straddle newBufferWithBytesNoCopy failed");
  }
  sh.straddle_bufs.push_back(buf);
  used_bufs.push_back(buf);
  const std::size_t local = off - p_start;
  return ResolvedSlice{buf, local, buf.gpuAddress + local};
}

std::uint64_t sum_buf_bytes(const std::vector<id<MTLBuffer>>& v) {
  std::uint64_t total = 0u;
  for (id<MTLBuffer> b : v) total += static_cast<std::uint64_t>(b.length);
  return total;
}

void populate_weights_residency(
    const std::vector<id<MTLBuffer>>& weight_bufs,
    id<MTLResidencySet> set) API_AVAILABLE(macos(15.0)) {
#if OXIL_HAS_METAL32_SDK
  [set removeAllAllocations];
  for (id<MTLBuffer> b : weight_bufs) {
    if (b) [set addAllocation:b];
  }
  [set commit];
#else
  (void)weight_bufs; (void)set;
#endif
}

void populate_scratch_residency(
    const Mistral5EngineImpl& eng,
    const OxilCommandStream& s,
    id<MTLResidencySet> set) API_AVAILABLE(macos(15.0)) {
#if OXIL_HAS_METAL32_SDK
  [set removeAllAllocations];
  auto add = [&](id<MTLBuffer> b) { if (b) [set addAllocation:b]; };
  add(eng.tok_id_buf); add(eng.logits_buf);
  add(eng.argmax_v_buf); add(eng.argmax_i_buf); add(eng.argmax_out_buf);
  add(eng.scratch_buf); add(eng.dsa_scores_buf);
  add(eng.staged_experts_buf); add(eng.staged_eptrs_buf);
  add(eng.hypic_a_buf); add(eng.hypic_b_buf);
  add(eng.hypic_a_f16_buf); add(eng.hypic_b_f16_buf);
  add(eng.hypic_a_scales_buf); add(eng.hypic_b_scales_buf);
  add(eng.batch_gdp_conv_ptrs_buf); add(eng.batch_gdp_ssm_ptrs_buf);
  s.add_internal_residency(set);
  [set commit];
#else
  (void)eng; (void)s; (void)set;
#endif
}

void populate_slot_bucket_residency(
    const Mistral5EngineImpl& eng,
    std::size_t bucket,
    id<MTLResidencySet> set) API_AVAILABLE(macos(15.0)) {
#if OXIL_HAS_METAL32_SDK
  [set removeAllAllocations];
  auto add = [&](id<MTLBuffer> b) { if (b) [set addAllocation:b]; };
  for (const auto& kv : eng.slots) {
    if ((kv.first & (Mistral5EngineImpl::kSlotResBuckets - 1u)) != bucket) continue;
    const auto& sl = *kv.second;
    for (const auto& g : sl.gdp_states) {
      add(g.conv_state); add(g.ssm_state); add(g.step_conv_snap);
      add(g.spec_k_buf); add(g.spec_v_buf); add(g.spec_g_buf); add(g.spec_beta_buf);
    }
    for (const auto& c : sl.dsa_caches) { add(c.kv_buf); add(c.idx_k_buf); }
    add(sl.mtp_dsa_cache.kv_buf); add(sl.mtp_dsa_cache.idx_k_buf);
    add(sl.last_hidden_buf); add(sl.saved_hidden_buf); add(sl.mtp_work_hidden);
  }
  [set commit];
#else
  (void)eng; (void)bucket; (void)set;
#endif
}

}  // namespace

void m5_dedup_bufs(std::vector<id<MTLBuffer>>& v) {
  std::unordered_set<std::uintptr_t> seen;
  std::vector<id<MTLBuffer>> out;
  out.reserve(v.size());
  for (id<MTLBuffer> b : v) {
    if (!b) continue;
    const auto key = reinterpret_cast<std::uintptr_t>((__bridge const void*)b);
    if (seen.insert(key).second) out.push_back(b);
  }
  v = std::move(out);
}

M5BufRef m5_resolve_buf_ref(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5TensorRef& r,
    std::size_t byte_len,
    std::vector<id<MTLBuffer>>& used_bufs) {
  auto sl = resolve_slice(eng, dev, r.shard_idx, r.byte_offset, byte_len, used_bufs, true);
  return M5BufRef{sl.buf, sl.off};
}

std::uint64_t m5_resolve_nocopy_gpu_addr(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    std::uint32_t shard_idx,
    std::uint64_t byte_offset,
    std::size_t byte_len,
    std::vector<id<MTLBuffer>>& used_bufs) {
  return resolve_slice(eng, dev, shard_idx, byte_offset, byte_len, used_bufs, false).gpu_addr;
}

M5GpuLinear m5_resolve_linear(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5LinearDesc& d,
    bool quantize_bf16_to_fp8,
    std::vector<id<MTLBuffer>>& used_bufs) {
  M5GpuLinear out;
  out.out_dim = d.out_dim;
  out.in_dim = d.in_dim;
  if (d.out_dim == 0u || d.in_dim == 0u) return out;
  if (d.w_shard >= eng.shards.size()) {
    throw std::runtime_error("oxil-metal m5: linear weight shard out of range");
  }
  const std::size_t N = d.out_dim;
  const std::size_t K = d.in_dim;
  if (d.format == 1u) {
    auto ws = resolve_slice(eng, dev, d.w_shard, d.w_offset, N * K, used_bufs, true);
    auto ss = resolve_slice(eng, dev, d.s_shard, d.s_offset, N * (K / 32u), used_bufs, true);
    out.w_buf = ws.buf;
    out.w_off = ws.off;
    out.s_buf = ss.buf;
    out.s_off = ss.off;
    out.is_fp8 = 1u;
    return out;
  }
  if (d.format == 2u && quantize_bf16_to_fp8 && (d.in_dim % 32u) == 0u) {
    if (d.s_shard >= eng.shards.size()) {
      throw std::runtime_error("oxil-metal m5: linear scale shard out of range");
    }
    const std::size_t n_blk = K / 32u;
    const auto& w_sh = eng.shards[d.w_shard];
    const auto& s_sh = eng.shards[d.s_shard];
    if (d.w_offset > w_sh.mmap_len || N * K * 2u > w_sh.mmap_len - d.w_offset ||
        d.s_offset > s_sh.mmap_len || N * n_blk * sizeof(float) > s_sh.mmap_len - d.s_offset) {
      throw std::runtime_error("oxil-metal m5: FP8 quantization source out of shard bounds");
    }
    const auto* w_bf16 = reinterpret_cast<const std::uint16_t*>(
        static_cast<const std::uint8_t*>(w_sh.mmap_ptr) + d.w_offset);
    const auto* sc_f32 = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(s_sh.mmap_ptr) + d.s_offset);
    const std::size_t w_bytes = N * K;
    const std::size_t s_bytes = N * n_blk;
    const std::size_t s_off = (w_bytes + 15u) & ~std::size_t(15u);
    const std::size_t total = s_off + s_bytes;
    id<MTLBuffer> packed = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    if (!packed) throw std::runtime_error("oxil-metal m5: FP8 buffer alloc failed");
    auto* dst_w = static_cast<std::uint8_t*>(packed.contents);
    auto* dst_s = dst_w + s_off;

    for (std::size_t r = 0; r < N; ++r) {
      const std::uint16_t* wr = w_bf16 + r * K;
      const float* sr = sc_f32 + r * n_blk;
      std::uint8_t* ow = dst_w + r * K;
      std::uint8_t* os = dst_s + r * n_blk;
      for (std::size_t b = 0; b < n_blk; ++b) {
        const std::uint8_t e8 = f32_pow2_to_ue8m0(sr[b]);
        os[b] = e8;
        std::uint32_t sb = static_cast<std::uint32_t>(e8) << 23u;
        float sc = 0.0f;
        std::memcpy(&sc, &sb, sizeof(sc));
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (std::size_t c = 0; c < 32u; ++c) {
          ow[b * 32u + c] = f32_to_fp8_e4m3_cpu(bf16_to_f32_cpu(wr[b * 32u + c]) * inv);
        }
      }
    }
    eng.owned_weight_bufs.push_back(packed);
    eng.owned_weight_bytes += total;
    used_bufs.push_back(packed);
    out.w_buf = packed;
    out.w_off = 0u;
    out.s_buf = packed;
    out.s_off = s_off;
    out.is_fp8 = 1u;
    return out;
  }
  auto ws = resolve_slice(eng, dev, d.w_shard, d.w_offset, N * K * 2u, used_bufs, true);
  out.w_buf = ws.buf;
  out.w_off = ws.off;
  out.is_fp8 = 0u;
  return out;
}

id<MTLBuffer> m5_build_expert_ptrs_buf(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const rust::Vec<M5ExpertDesc>& experts,
    bool is_q3,
    std::vector<id<MTLBuffer>>& used_bufs) {
  if (experts.empty()) {
    throw std::runtime_error("oxil-metal m5: expert descriptor list must not be empty");
  }
  const std::size_t inter = eng.moe_inter_dim;
  const std::size_t lat = eng.moe_latent_dim;
  if (!is_q3) {
    struct GpuMxfp4 { std::uint64_t w1, s1, w2, s2; };
    const std::size_t bytes = experts.size() * sizeof(GpuMxfp4);
    id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("oxil-metal m5: MXFP4 expert ptrs alloc failed");
    auto* dst = static_cast<GpuMxfp4*>(buf.contents);
    for (std::size_t i = 0; i < experts.size(); ++i) {
      const auto& e = experts[i];
      // Do NOT copy experts (keep zero-copy in 128 MiB mmap windows!)
      auto w1 = resolve_slice(eng, dev, e.w1_shard, e.w1_off, inter * (lat / 2u), used_bufs, false);
      auto s1 = resolve_slice(eng, dev, e.s1_shard, e.s1_off, inter * (lat / 32u), used_bufs, false);
      auto w2 = resolve_slice(eng, dev, e.w2_shard, e.w2_off, lat * (inter / 2u), used_bufs, false);
      auto s2 = resolve_slice(eng, dev, e.s2_shard, e.s2_off, lat * (inter / 32u), used_bufs, false);
      dst[i] = GpuMxfp4{w1.gpu_addr, s1.gpu_addr, w2.gpu_addr, s2.gpu_addr};
    }
    eng.owned_weight_bytes += bytes;
    used_bufs.push_back(buf);
    return buf;
  } else {
    struct GpuQ3 { std::uint64_t w1_q, w1_s, w1_b, w2_q, w2_s, w2_b; };
    const std::size_t bytes = experts.size() * sizeof(GpuQ3);
    id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("oxil-metal m5: Q3 expert ptrs alloc failed");
    auto* dst = static_cast<GpuQ3*>(buf.contents);
    for (std::size_t i = 0; i < experts.size(); ++i) {
      const auto& e = experts[i];
      auto w1q = resolve_slice(eng, dev, e.w1_shard, e.w1_off, inter * (lat / 64u) * 24u, used_bufs, false);
      auto w1s = resolve_slice(eng, dev, e.s1_shard, e.s1_off, inter * (lat / 64u) * 2u, used_bufs, false);
      auto w1b = resolve_slice(eng, dev, e.b1_shard, e.b1_off, inter * (lat / 64u) * 2u, used_bufs, false);
      auto w2q = resolve_slice(eng, dev, e.w2_shard, e.w2_off, lat * (inter / 64u) * 24u, used_bufs, false);
      auto w2s = resolve_slice(eng, dev, e.s2_shard, e.s2_off, lat * (inter / 64u) * 2u, used_bufs, false);
      auto w2b = resolve_slice(eng, dev, e.b2_shard, e.b2_off, lat * (inter / 64u) * 2u, used_bufs, false);
      dst[i] = GpuQ3{w1q.gpu_addr, w1s.gpu_addr, w1b.gpu_addr, w2q.gpu_addr, w2s.gpu_addr, w2b.gpu_addr};
    }
    eng.owned_weight_bytes += bytes;
    used_bufs.push_back(buf);
    return buf;
  }
}

M5BufRef m5_build_router_bias_f32(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5TensorRef& r,
    std::uint32_t num_experts,
    std::vector<id<MTLBuffer>>& used_bufs) {
  if (r.dtype == 2u) {
    return m5_resolve_buf_ref(eng, dev, r, num_experts * sizeof(float), used_bufs);
  }
  if (r.shard_idx >= eng.shards.size() ||
      r.byte_offset + std::size_t(num_experts) * 2u > eng.shards[r.shard_idx].mmap_len) {
    throw std::runtime_error("oxil-metal m5: router bias tensor out of range");
  }
  std::vector<float> tmp(num_experts);
  const auto* src = reinterpret_cast<const std::uint16_t*>(
      static_cast<const std::uint8_t*>(eng.shards[r.shard_idx].mmap_ptr) + r.byte_offset);
  for (std::uint32_t i = 0; i < num_experts; ++i) tmp[i] = bf16_to_f32_cpu(src[i]);
  auto sl = alloc_small_copy(eng, dev, tmp.data(), tmp.size() * sizeof(float), used_bufs);
  return M5BufRef{sl.buf, sl.off};
}

void m5_ensure_staged_experts(Mistral5EngineImpl& eng, std::size_t n_experts) {
  id<MTLDevice> dev = OxilContext::instance().device();
  if (!eng.staged_eptrs_buf) {
    eng.staged_eptrs_buf = [dev newBufferWithLength:std::size_t(eng.moe_num_experts) * 32u
                                            options:MTLResourceStorageModeShared];
    if (!eng.staged_eptrs_buf) {
      throw std::runtime_error("oxil-metal m5: staged_eptrs_buf alloc failed");
    }
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  if (eng.staged_experts_cap >= n_experts) return;
  const std::size_t new_cap = std::min<std::size_t>(
      eng.moe_num_experts, std::max<std::size_t>(n_experts, std::max<std::size_t>(64u, eng.staged_experts_cap * 2u)));
  const std::size_t w1_b = std::size_t(eng.moe_inter_dim) * (eng.moe_latent_dim / 2u);
  const std::size_t s1_b = std::size_t(eng.moe_inter_dim) * (eng.moe_latent_dim / 32u);
  const std::size_t w2_b = std::size_t(eng.moe_latent_dim) * (eng.moe_inter_dim / 2u);
  const std::size_t s2_b = std::size_t(eng.moe_latent_dim) * (eng.moe_inter_dim / 32u);
  const std::size_t stride = align64(w1_b) + align64(s1_b) + align64(w2_b) + align64(s2_b);
  id<MTLBuffer> nb = [dev newBufferWithLength:new_cap * stride
                                      options:MTLResourceStorageModeShared];
  if (!nb) {
    throw std::runtime_error("oxil-metal m5: staged_experts_buf alloc failed");
  }
  eng.staged_experts_buf = nb;
  eng.staged_experts_cap = new_cap;
#if OXIL_HAS_METAL32_SDK
  eng.engine_res_dirty = true;
#endif
}

void m5_build_stages(
    Mistral5EngineImpl& eng,
    const std::vector<std::vector<id<MTLBuffer>>>& dense_block_bufs,
    const std::vector<std::vector<id<MTLBuffer>>>& expert_block_bufs,
    const std::vector<id<MTLBuffer>>& head_bufs) {
  const std::uint64_t ws = OxilContext::instance().caps().recommended_working_set_bytes;
  // Single-CB budget = 92% of recommended working set (~33.12 GiB on 48 GB Mac -> 32.75 GiB FITQ
  // pack runs in 1 single CB with 14.8 GiB OS headroom; ~44.2 GiB on 64 GB Mac -> Q3-Mixed is 1 CB!).
  // Stream budget = 72% (~34.6 GiB -> leaves ~14.5 GiB free for OS + warm RAM file cache for overflow MXFP4!).
  const std::uint64_t single_budget = static_cast<std::uint64_t>(double(ws) * 0.92);
  const std::uint64_t stream_budget = static_cast<std::uint64_t>(double(ws) * 0.72);
  const std::uint64_t stage_budget = static_cast<std::uint64_t>(double(ws) * 0.55);
  const std::uint32_t n_blocks = static_cast<std::uint32_t>(dense_block_bufs.size());

  std::vector<id<MTLBuffer>> all_bufs;
  bool any_compact_experts = false;
  for (std::uint32_t bi = 0u; bi < n_blocks; ++bi) {
    all_bufs.insert(all_bufs.end(), dense_block_bufs[bi].begin(), dense_block_bufs[bi].end());
    all_bufs.insert(all_bufs.end(), expert_block_bufs[bi].begin(), expert_block_bufs[bi].end());
    if (eng.blocks[bi].ffn_kind == 2u && eng.blocks[bi].expert_format != 0u) {
      any_compact_experts = true;
    }
  }
  all_bufs.insert(all_bufs.end(), head_bufs.begin(), head_bufs.end());
  m5_dedup_bufs(all_bufs);

  if (sum_buf_bytes(all_bufs) <= single_budget) {
    M5ExecStage st;
    st.block_begin = 0u;
    st.block_end = n_blocks;
    st.includes_embed = true;
    st.includes_head = true;
    st.weight_bufs = std::move(all_bufs);
    eng.stages.push_back(std::move(st));
    return;
  }

  // Zero-thrash on-demand expert staging for native MXFP4 when full 63 GB exceeds working set (e.g. 64 GB Mac):
  // Keep 100% of dense layers + lm_head + as many full MoE layers as fit in `stream_budget` (~37 GiB)
  // permanently resident, and stream ONLY the active top-10 experts (~33 MB/layer) for the ~8-10 tail blocks!
  if (!any_compact_experts) {
    std::vector<id<MTLBuffer>> cur = head_bufs;
    for (std::uint32_t bi = 0u; bi < n_blocks; ++bi) {
      cur.insert(cur.end(), dense_block_bufs[bi].begin(), dense_block_bufs[bi].end());
    }
    m5_dedup_bufs(cur);

    bool any_streamed = false;
    for (std::uint32_t bi = 0u; bi < n_blocks; ++bi) {
      if (eng.blocks[bi].ffn_kind != 2u || expert_block_bufs[bi].empty()) continue;
      std::vector<id<MTLBuffer>> trial = cur;
      trial.insert(trial.end(), expert_block_bufs[bi].begin(), expert_block_bufs[bi].end());
      m5_dedup_bufs(trial);
      if (sum_buf_bytes(trial) <= stream_budget) {
        cur = std::move(trial);
      } else {
        eng.blocks[bi].stream_experts_ondemand = true;
        any_streamed = true;
      }
    }
    if (any_streamed) {
      m5_ensure_staged_experts(eng, 64u);
    }
    M5ExecStage st;
    st.block_begin = 0u;
    st.block_end = n_blocks;
    st.includes_embed = true;
    st.includes_head = true;
    st.weight_bufs = std::move(cur);
    eng.stages.push_back(std::move(st));
    return;
  }

  std::uint32_t b_start = 0u;
  while (b_start < n_blocks) {
    M5ExecStage st;
    st.block_begin = b_start;
    st.includes_embed = (b_start == 0u);
    std::vector<id<MTLBuffer>> cur;
    std::uint32_t b_end = b_start;
    while (b_end < n_blocks) {
      std::vector<id<MTLBuffer>> trial = cur;
      trial.insert(trial.end(), dense_block_bufs[b_end].begin(), dense_block_bufs[b_end].end());
      trial.insert(trial.end(), expert_block_bufs[b_end].begin(), expert_block_bufs[b_end].end());
      m5_dedup_bufs(trial);
      if (b_end > b_start && sum_buf_bytes(trial) > stage_budget) break;
      cur = std::move(trial);
      ++b_end;
    }
    st.block_end = b_end;
    if (b_end == n_blocks) {
      std::vector<id<MTLBuffer>> with_head = cur;
      with_head.insert(with_head.end(), head_bufs.begin(), head_bufs.end());
      m5_dedup_bufs(with_head);
      if (sum_buf_bytes(with_head) <= single_budget) {
        cur = std::move(with_head);
        st.includes_head = true;
      }
    }
    m5_dedup_bufs(cur);
    st.weight_bufs = std::move(cur);
    eng.stages.push_back(std::move(st));
    b_start = b_end;
  }
  if (!eng.stages.empty() && !eng.stages.back().includes_head) {
    M5ExecStage head_st;
    head_st.block_begin = n_blocks;
    head_st.block_end = n_blocks;
    head_st.includes_head = true;
    head_st.weight_bufs = head_bufs;
    m5_dedup_bufs(head_st.weight_bufs);
    eng.stages.push_back(std::move(head_st));
  }
}

Mistral5PsoTable& mistral5_psos() {
  static Mistral5PsoTable tbl;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (tbl.initialized) return tbl;
  auto& ctx = OxilContext::instance();
  const std::string c_src = build_mistral5_common_source();
  const std::string l_src = build_mistral5_linear_source();
  const std::string lh_src = build_mistral5_lm_head_source();
  const std::string g_src = build_mistral5_gdp_source();
  const std::string d_src = build_mistral5_dsa_source();
  const std::string m_src = build_mistral5_moe_source();
  const std::string md_src = build_mistral5_moe_dedup_source();
  const std::string mg_src = build_mistral5_moe_grouped_source();
  const std::string bt_src = build_mistral5_batch_source();

  auto get = [&](const char* key, const std::string& src, const char* fn) {
    return ctx.get_pipeline(key, src.c_str(), fn, 31u);
  };
  tbl.embed_init = get("m5_embed_init", c_src, "oxil_m5_embed_init");
  tbl.wide_read_norm = get("m5_wide_read_norm", c_src, "oxil_m5_wide_read_norm");
  tbl.wide_write = get("m5_wide_write", c_src, "oxil_m5_wide_write");
  tbl.wide_write_read_norm = get("m5_wide_write_read_norm", c_src, "oxil_m5_wide_write_read_norm");
  tbl.rmsnorm = get("m5_rmsnorm", c_src, "oxil_m5_rmsnorm");
  tbl.mtp_concat_norm = get("m5_mtp_concat_norm", c_src, "oxil_m5_mtp_concat_norm");
  tbl.add_bf16 = get("m5_add_bf16", c_src, "oxil_m5_add_bf16");
  tbl.bf16_gemv = get("m5_bf16_gemv", l_src, "oxil_m5_bf16_gemv");
  tbl.bf16_gemv_t4 = get("m5_bf16_gemv_t4", l_src, "oxil_m5_bf16_gemv_t4");
  tbl.fp8_gemv = get("m5_fp8_gemv_v2", l_src, "oxil_m5_fp8_gemv");
  tbl.fp8_gemv_t4 = get("m5_fp8_gemv_t4_v3", l_src, "oxil_m5_fp8_gemv_t4");
  tbl.bf16_gemm_mma = get("m5_bf16_gemm_mma", l_src, "oxil_m5_bf16_gemm_mma");
  tbl.fp8_gemm_mma = get("m5_fp8_gemm_mma_v2", l_src, "oxil_m5_fp8_gemm_mma");
  tbl.fp8_lm_head_argmax = get("m5_fp8_lm_head_argmax_v3", lh_src, "oxil_m5_fp8_lm_head_argmax");
  tbl.bf16_lm_head_argmax = get("m5_bf16_lm_head_argmax_v3", lh_src, "oxil_m5_bf16_lm_head_argmax");
  tbl.quant_lm_head_q3 = get("m5_quant_lm_head_q3", lh_src, "oxil_m5_quant_lm_head_q3");
  tbl.q3_lm_head_argmax = get("m5_q3_lm_head_argmax", lh_src, "oxil_m5_q3_lm_head_argmax");
  tbl.argmax_s1 = get("m5_argmax_s1", l_src, "oxil_m5_argmax_s1");
  tbl.argmax_s2 = get("m5_argmax_s2", l_src, "oxil_m5_argmax_s2");
  tbl.gdp_prep = get("m5_gdp_prep", g_src, "oxil_m5_gdp_prep");
  tbl.gdp_recur_h3 = get("m5_gdp_recur_h3_v2", g_src, "oxil_m5_gdp_recur_h3");
  tbl.gdp_commit_replay = get("m5_gdp_commit_replay", g_src, "oxil_m5_gdp_commit_replay");
  tbl.gdp_gated_rmsnorm = get("m5_gdp_gated_rmsnorm", g_src, "oxil_m5_gdp_gated_rmsnorm");
  tbl.layernorm = get("m5_layernorm", d_src, "oxil_m5_layernorm");
  tbl.dsa_idx_k_write = get("m5_dsa_idx_k_write", d_src, "oxil_m5_dsa_idx_k_write");
  tbl.dsa_kv_write = get("m5_dsa_kv_write", d_src, "oxil_m5_dsa_kv_write");
  tbl.dsa_idx_scores = get("m5_dsa_idx_scores_v3", d_src, "oxil_m5_dsa_idx_scores");
  tbl.dsa_topk_select = get("m5_dsa_topk_select", d_src, "oxil_m5_dsa_topk_select");
  tbl.dsa_attn_splitk = get("m5_dsa_attn_splitk_v2", d_src, "oxil_m5_dsa_attn_splitk");
  tbl.dsa_attn_reduce = get("m5_dsa_attn_reduce", d_src, "oxil_m5_dsa_attn_reduce");
  tbl.dsa_attn_mqa_prefill = get("m5_dsa_attn_mqa_prefill", d_src, "oxil_m5_dsa_attn_mqa_prefill");
  tbl.moe_router = get("m5_moe_router", m_src, "oxil_m5_moe_router");
  tbl.moe_w1_mxfp4 = get("m5_moe_w1_mxfp4", m_src, "oxil_m5_moe_w1_mxfp4");
  tbl.moe_w2_mxfp4 = get("m5_moe_w2_mxfp4", m_src, "oxil_m5_moe_w2_mxfp4");
  tbl.moe_w1_q3 = get("m5_moe_w1_q3", m_src, "oxil_m5_moe_w1_q3");
  tbl.moe_w2_q3 = get("m5_moe_w2_q3", m_src, "oxil_m5_moe_w2_q3");
  tbl.moe_bucket_compact = get("m5_moe_bucket_compact", md_src, "oxil_m5_moe_bucket_compact");
  tbl.moe_w1_q3_dedup = get("m5_moe_w1_q3_dedup_v3", md_src, "oxil_m5_moe_w1_q3_dedup");
  tbl.moe_w2_q3_dedup = get("m5_moe_w2_q3_dedup_v3", md_src, "oxil_m5_moe_w2_q3_dedup");
  tbl.moe_w1_mxfp4_dedup = get("m5_moe_w1_mxfp4_dedup_v3", md_src, "oxil_m5_moe_w1_mxfp4_dedup");
  tbl.moe_w2_mxfp4_dedup = get("m5_moe_w2_mxfp4_dedup_v3", md_src, "oxil_m5_moe_w2_mxfp4_dedup");
  tbl.moe_bucket_slots = get("m5_moe_bucket_slots", mg_src, "oxil_m5_moe_bucket_slots");
  tbl.moe_w1_mxfp4_grp = get("m5_moe_w1_mxfp4_grp_v2", mg_src, "oxil_m5_moe_w1_mxfp4_grp");
  tbl.moe_w2_mxfp4_grp = get("m5_moe_w2_mxfp4_grp_v2", mg_src, "oxil_m5_moe_w2_mxfp4_grp");
  tbl.moe_w1_q3_grp = get("m5_moe_w1_q3_grp_v2", mg_src, "oxil_m5_moe_w1_q3_grp");
  tbl.moe_w2_q3_grp = get("m5_moe_w2_q3_grp_v2", mg_src, "oxil_m5_moe_w2_q3_grp");
  tbl.moe_w2_reduce = get("m5_moe_w2_reduce", mg_src, "oxil_m5_moe_w2_reduce");
  tbl.gdp_prep_batch = get("m5_gdp_prep_batch", bt_src, "oxil_m5_gdp_prep_batch");
  tbl.gdp_recur_h3_batch = get("m5_gdp_recur_h3_batch", bt_src, "oxil_m5_gdp_recur_h3_batch");
  tbl.bf16_gemm_m8 = get("m5_bf16_gemm_m8", bt_src, "oxil_m5_bf16_gemm_m8");
  tbl.fp8_gemm_m8 = get("m5_fp8_gemm_m8", bt_src, "oxil_m5_fp8_gemm_m8");
  ctx.flush_binary_archive();
  tbl.initialized = true;
  return tbl;
}

void Mistral5EngineImpl::mark_slot_bucket_dirty(std::uint32_t slot_id) {
#if OXIL_HAS_METAL32_SDK
  slot_bucket_dirty[slot_id & (kSlotResBuckets - 1u)] = true;
#else
  (void)slot_id;
#endif
}

void Mistral5EngineImpl::clear_slot_bucket(std::uint32_t slot_id) {
#if OXIL_HAS_METAL32_SDK
  const std::size_t b = slot_id & (kSlotResBuckets - 1u);
  if (@available(macOS 15.0, *)) {
    if (slot_bucket_res_set[b]) {
      [slot_bucket_res_set[b] removeAllAllocations];
      [slot_bucket_res_set[b] commit];
    }
  }
  slot_bucket_dirty[b] = true;
#else
  (void)slot_id;
#endif
}

void Mistral5EngineImpl::sync_residency_and_attach_stage_slots(
    OxilCommandStream& s,
    std::size_t stage_idx,
    const std::uint32_t* slot_ids,
    std::size_t n_slots) {
  auto attach_m3_indirect = [&]() {
    if (stage_idx < stages.size()) s.use_resources(stages[stage_idx].weight_bufs, MTLResourceUsageRead);
    else if (stage_idx == stages.size()) s.use_resources(mtp_weight_bufs, MTLResourceUsageRead);
    if (staged_experts_buf) s.use_resource(staged_experts_buf, MTLResourceUsageRead);
    for (std::size_t k = 0u; k < n_slots; ++k) {
      auto it = slots.find(slot_ids[k]);
      if (it == slots.end() || !it->second) continue;
      for (const auto& g : it->second->gdp_states) {
        s.use_resource(g.conv_state, MTLResourceUsageRead | MTLResourceUsageWrite);
        s.use_resource(g.ssm_state, MTLResourceUsageRead | MTLResourceUsageWrite);
      }
    }
  };
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) {
    if (!OxilContext::instance().caps().has_residency_set) { attach_m3_indirect(); return; }
    id<MTLDevice> dev = OxilContext::instance().device();
    // Tier 1: immutable model weights (committed ONCE at boot!)
    if (weights_res_dirty) {
      for (std::size_t i = 0; i < stages.size(); ++i) {
        if (!stages[i].res_set) {
          MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
          desc.label = [NSString stringWithFormat:@"oxil.m5.weights.%zu", i];
          desc.initialCapacity = 512;
          NSError* err = nil;
          stages[i].res_set = [dev newResidencySetWithDescriptor:desc error:&err];
          if (!stages[i].res_set) {
            throw std::runtime_error("oxil-metal m5: stage MTLResidencySet creation failed");
          }
        }
        populate_weights_residency(stages[i].weight_bufs, stages[i].res_set);
      }
      if (mtp.enabled) {
        if (!mtp_res_set) {
          MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
          desc.label = @"oxil.m5.mtp_weights";
          desc.initialCapacity = 256;
          NSError* err = nil;
          mtp_res_set = [dev newResidencySetWithDescriptor:desc error:&err];
          if (!mtp_res_set) {
            throw std::runtime_error("oxil-metal m5: MTP MTLResidencySet creation failed");
          }
        }
        populate_weights_residency(mtp_weight_bufs, mtp_res_set);
      }
      // Keep single-stage weights (+ MTP when deduplicated union leaves >= 2 GiB headroom for
      // scratch + KV under recommendedMaxWorkingSetSize) resident across CB transitions.
      if (stages.size() == 1u) {
        const std::uint64_t ws_lim = OxilContext::instance().caps().recommended_working_set_bytes;
        const std::uint64_t kv_scratch_reserve = (ws_lim >= (16ULL << 30)) ? (2ULL << 30) : (ws_lim / 10ULL);
        const std::uint64_t pin_budget = (ws_lim > kv_scratch_reserve) ? (ws_lim - kv_scratch_reserve) : ws_lim;
        const std::uint64_t st0_sz =
            stages[0].res_set ? static_cast<std::uint64_t>(stages[0].res_set.allocatedSize) : 0ULL;
        if (stages[0].res_set && !stage0_res_requested && st0_sz <= pin_budget) {
          [stages[0].res_set requestResidency];
          stage0_res_requested = true;
        }
        if (mtp_res_set && !mtp_res_requested) {
          std::vector<id<MTLBuffer>> union_bufs = stages[0].weight_bufs;
          union_bufs.insert(union_bufs.end(), mtp_weight_bufs.begin(), mtp_weight_bufs.end());
          m5_dedup_bufs(union_bufs);
          const std::uint64_t union_sz = sum_buf_bytes(union_bufs);
          if (union_sz <= pin_budget) {
            [mtp_res_set requestResidency];
            mtp_res_requested = true;
          }
        }
      }
      weights_res_dirty = false;
    }
    // Tier 2: shared engine scratch / logits / argmax / uniform ring
    if (engine_res_dirty || !scratch_res_set) {
      if (!scratch_res_set) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.label = @"oxil.m5.scratch";
        desc.initialCapacity = 32;
        NSError* err = nil;
        scratch_res_set = [dev newResidencySetWithDescriptor:desc error:&err];
        if (!scratch_res_set) {
          throw std::runtime_error("oxil-metal m5: scratch MTLResidencySet creation failed");
        }
      }
      populate_scratch_residency(*this, s, scratch_res_set);
      if (!scratch_res_requested) {
        [scratch_res_set requestResidency];
        scratch_res_requested = true;
      }
      engine_res_dirty = false;
    }
    // Tier 3: <= 8 slot residency buckets (max 10 sets total per CB even at B=32!)
    id<MTLResidencySet> sets[2 + kSlotResBuckets];
    std::size_t n_sets = 0u;
    if (stage_idx < stages.size() && stages[stage_idx].res_set) {
      sets[n_sets++] = stages[stage_idx].res_set;
    } else if (stage_idx == stages.size() && mtp_res_set) {
      sets[n_sets++] = mtp_res_set;
    }
    if (scratch_res_set) sets[n_sets++] = scratch_res_set;
    std::uint8_t seen_b = 0u;
    for (std::size_t k = 0u; k < n_slots; ++k) {
      const std::size_t b = slot_ids[k] & (kSlotResBuckets - 1u);
      const std::uint8_t mask = static_cast<std::uint8_t>(1u << b);
      if (seen_b & mask) continue;
      seen_b |= mask;
      if (slot_bucket_dirty[b] || !slot_bucket_res_set[b]) {
        if (!slot_bucket_res_set[b]) {
          MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
          desc.label = [NSString stringWithFormat:@"oxil.m5.slot_b%zu", b];
          desc.initialCapacity = 256;
          NSError* err = nil;
          slot_bucket_res_set[b] = [dev newResidencySetWithDescriptor:desc error:&err];
          if (!slot_bucket_res_set[b]) {
            throw std::runtime_error("oxil-metal m5: slot bucket MTLResidencySet creation failed");
          }
        }
        populate_slot_bucket_residency(*this, b, slot_bucket_res_set[b]);
        slot_bucket_dirty[b] = false;
      }
      sets[n_sets++] = slot_bucket_res_set[b];
    }
    if (n_sets > 0u) s.use_residency_sets(sets, n_sets);
    return;
  }
#endif
  attach_m3_indirect();
}

void Mistral5EngineImpl::sync_residency_and_attach_stage(OxilCommandStream& s, std::size_t stage_idx) {
  sync_residency_and_attach_stage_slots(s, stage_idx, &active_slot_id, 1u);
}

void Mistral5EngineImpl::sync_residency_and_attach_mtp(OxilCommandStream& s) {
  sync_residency_and_attach_stage_slots(s, stages.size(), &active_slot_id, 1u);
}

}  // namespace oxil::metal
