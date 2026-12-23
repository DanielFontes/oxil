#import "oxil_mistral5_vision.hpp"
#import "oxil_mistral5_runtime.hpp"
#import "shaders/mistral5_vision.hpp"
#include "oxil-metal/src/ffi_m5.rs.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace oxil::metal {

namespace {

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

inline std::size_t align256(std::size_t n) {
  return (n + 255u) & ~std::size_t(255u);
}

inline std::uint16_t f32_to_bf16(float f) {
  std::uint32_t u = 0u;
  std::memcpy(&u, &f, 4u);
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

inline float bf16_to_f32(std::uint16_t h) {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, 4u);
  return f;
}

struct M5VitParamsHost {
  std::uint32_t gh, gw, n_patches, hidden_dim, n_heads, head_dim, patch_size, count;
  float rope_theta, attn_scale;
  std::uint32_t pad0, pad1;
};

struct M5VitLinearParamsHost {
  std::uint32_t T, N, K, apply_relu2, out_f32, scale_is_f32;
  float clamp_scale, inv_clamp_scale;
};

struct M5VitNormParamsHost {
  std::uint32_t T, D, add_res, pad0;
  float eps, pad1;
};

struct M5VitPsoTable {
  bool initialized = false;
  id<MTLComputePipelineState> patch_conv = nil;
  id<MTLComputePipelineState> rope_2d = nil;
  id<MTLComputePipelineState> sdpa = nil;
  id<MTLComputePipelineState> swiglu_mul = nil;
  id<MTLComputePipelineState> patch_merger_unfold = nil;
  id<MTLComputePipelineState> gelu_tanh = nil;
};

M5VitPsoTable& mistral5_vit_psos() {
  static M5VitPsoTable tbl;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (tbl.initialized) return tbl;
  auto& ctx = OxilContext::instance();
  const std::string src = build_mistral5_vision_source();
  auto get = [&](const char* key, const char* fn) {
    return ctx.get_pipeline(key, src.c_str(), fn, 31u);
  };
  tbl.patch_conv = get("m5_vit_patch_conv", "oxil_m5_vit_patch_conv");
  tbl.rope_2d = get("m5_vit_rope_2d", "oxil_m5_vit_rope_2d");
  tbl.sdpa = get("m5_vit_sdpa", "oxil_m5_vit_sdpa");
  tbl.swiglu_mul = get("m5_vit_swiglu_mul", "oxil_m5_vit_swiglu_mul");
  tbl.patch_merger_unfold = get("m5_vit_patch_merger_unfold", "oxil_m5_vit_patch_merger_unfold");
  tbl.gelu_tanh = get("m5_vit_gelu_tanh", "oxil_m5_vit_gelu_tanh");
  ctx.flush_binary_archive();
  tbl.initialized = true;
  return tbl;
}

struct VitTensorLoc {
  std::uint64_t off = 0u;
  std::uint64_t len = 0u;
};

struct VitLinearLoc {
  VitTensorLoc w;
  VitTensorLoc scale;  // scale.len == 0 => BF16 [N, K]; scale.len > 0 => FP8 E4M3 [N, K] + UE8M0 [N, K/32]
};

inline VitLinearLoc make_linear_loc(
    std::uint64_t w_off,
    std::uint64_t s_off,
    std::size_t N,
    std::size_t K) {
  if (s_off != 0u) {
    if ((K % 32u) != 0u) {
      throw std::runtime_error("oxil-metal m5 vision: FP8 linear K must be a multiple of 32");
    }
    return VitLinearLoc{
        VitTensorLoc{w_off, N * K},
        VitTensorLoc{s_off, N * (K / 32u)},
    };
  }
  return VitLinearLoc{
      VitTensorLoc{w_off, N * K * 2u},
      VitTensorLoc{0u, 0u},
  };
}

struct VitLayerOffsets {
  VitTensorLoc attn_norm;
  VitLinearLoc wq, wk, wv, wo;
  VitTensorLoc ffn_norm;
  VitLinearLoc w1, w2, w3;
};

struct MappedSpan {
  void* ptr = nullptr;
  std::size_t file_start = 0u;
  std::size_t map_len = 0u;
  id<MTLBuffer> buf = nil;

  void release() {
    buf = nil;
    if (ptr && ptr != MAP_FAILED) {
      madvise(ptr, map_len, MADV_DONTNEED);
      munmap(ptr, map_len);
    }
    ptr = nullptr;
    map_len = 0u;
  }
};

struct Mistral5VisionImpl {
  std::mutex mu;
  std::string shard_path;
  std::uint32_t hidden_dim = 2048u;
  std::uint32_t intermediate_dim = 6144u;
  std::uint32_t num_layers = 30u;
  std::uint32_t num_heads = 16u;
  std::uint32_t head_dim = 128u;
  std::uint32_t patch_size = 14u;
  std::uint32_t out_dim = 3072u;
  float rope_theta = 10000.0f;
  float norm_eps = 1e-5f;

  VitTensorLoc patch_conv, ln_pre, pre_mm_norm;
  VitLinearLoc patch_merger_w, adapter_w_in, adapter_w_out;
  std::vector<VitLayerOffsets> layers;

  // Resident state (empty when lazy/evicted -> 0 B unified RAM!)
  bool resident = false;
  std::vector<MappedSpan> spans;
  id<MTLBuffer> scratch_buf = nil;
  std::size_t scratch_cap = 0u;
  std::unique_ptr<OxilCommandStream> stream;
#if OXIL_HAS_METAL32_SDK
  id<MTLResidencySet> res_set API_AVAILABLE(macos(15.0)) = nil;
#endif

  ~Mistral5VisionImpl() {
    stream.reset();
    evict_locked();
  }

  BufRef resolve_loc(const VitTensorLoc& loc) const {
    for (const auto& sp : spans) {
      if (loc.off >= sp.file_start && loc.off + loc.len <= sp.file_start + sp.map_len) {
        return mk_buf(sp.buf, static_cast<std::size_t>(loc.off - sp.file_start));
      }
    }
    throw std::runtime_error("oxil-metal m5 vision: tensor offset not covered by mapped spans");
  }

  void ensure_resident_locked(std::size_t needed_scratch) {
    id<MTLDevice> dev = OxilContext::instance().device();
    bool res_dirty = false;
    if (!resident) {
      struct stat st{};
      if (stat(shard_path.c_str(), &st) != 0) {
        throw std::runtime_error("oxil-metal m5 vision: failed to stat shard " + shard_path);
      }
      const std::size_t file_sz = static_cast<std::size_t>(st.st_size);

      std::vector<std::pair<std::size_t, std::size_t>> intervals;
      auto push_loc = [&](const VitTensorLoc& l) {
        if (l.len == 0u) return;
        if (l.off > file_sz || l.len > file_sz - l.off) {
          throw std::runtime_error("oxil-metal m5 vision: tensor offset exceeds shard bounds");
        }
        intervals.emplace_back(static_cast<std::size_t>(l.off), static_cast<std::size_t>(l.off + l.len));
      };
      auto push_lin = [&](const VitLinearLoc& l) {
        push_loc(l.w);
        push_loc(l.scale);
      };
      push_loc(patch_conv); push_loc(ln_pre); push_loc(pre_mm_norm);
      push_lin(patch_merger_w); push_lin(adapter_w_in); push_lin(adapter_w_out);
      for (const auto& ly : layers) {
        push_loc(ly.attn_norm); push_lin(ly.wq); push_lin(ly.wk); push_lin(ly.wv); push_lin(ly.wo);
        push_loc(ly.ffn_norm); push_lin(ly.w1); push_lin(ly.w2); push_lin(ly.w3);
      }
      std::sort(intervals.begin(), intervals.end());

      // Merge spans separated by < 64 MiB (maps shard 3 in exactly 2 ranges, skipping 1.61 GiB tok_embeddings!).
      const std::size_t page = static_cast<std::size_t>(getpagesize());
      std::vector<std::pair<std::size_t, std::size_t>> merged;
      for (const auto& iv : intervals) {
        const std::size_t s = iv.first & ~(page - 1u);
        const std::size_t e = (iv.second + page - 1u) & ~(page - 1u);
        if (!merged.empty() && s <= merged.back().second + (64u << 20u)) {
          merged.back().second = std::max(merged.back().second, e);
        } else {
          merged.emplace_back(s, e);
        }
      }

      for (const auto& m : merged) {
        const int fd = open(shard_path.c_str(), O_RDONLY);
        if (fd < 0) {
          evict_locked();
          throw std::runtime_error("oxil-metal m5 vision: open failed");
        }
        MappedSpan sp;
        sp.file_start = m.first;
        const std::size_t clamped_end = std::min(m.second, file_sz);
        sp.map_len = (clamped_end - sp.file_start + page - 1u) & ~(page - 1u);
        sp.ptr = mmap(nullptr, sp.map_len, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(sp.file_start));
        close(fd);
        if (sp.ptr == MAP_FAILED) {
          sp.ptr = nullptr;
          evict_locked();
          throw std::runtime_error("oxil-metal m5 vision: mmap failed");
        }
        sp.buf = [dev newBufferWithBytesNoCopy:sp.ptr
                                       length:sp.map_len
                                      options:MTLResourceStorageModeShared
                                  deallocator:nil];
        if (!sp.buf) {
          sp.release();
          evict_locked();
          throw std::runtime_error("oxil-metal m5 vision: NoCopy MTLBuffer creation failed");
        }
        spans.push_back(std::move(sp));
      }
      if (!stream) {
        const auto& caps = OxilContext::instance().caps();
        stream = std::make_unique<OxilCommandStream>(caps.has_metal4_queue && caps.has_residency_set, false);
      }
      resident = true;
      res_dirty = true;
    }

    if (needed_scratch > scratch_cap) {
      id<MTLBuffer> nb = [dev newBufferWithLength:needed_scratch options:MTLResourceStorageModeShared];
      if (!nb) {
        throw std::runtime_error("oxil-metal m5 vision: scratch buffer allocation failed");
      }
      scratch_buf = nb;
      scratch_cap = needed_scratch;
      res_dirty = true;
    }

#if OXIL_HAS_METAL32_SDK
    if (res_dirty && OxilContext::instance().caps().has_residency_set) {
      if (@available(macOS 15.0, *)) {
        if (!res_set) {
          MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
          desc.label = @"oxil.m5.vision";
          desc.initialCapacity = 16;
          NSError* err = nil;
          res_set = [dev newResidencySetWithDescriptor:desc error:&err];
          if (!res_set) {
            throw std::runtime_error("oxil-metal m5 vision: MTLResidencySet creation failed");
          }
        }
        [res_set removeAllAllocations];
        for (const auto& sp : spans) {
          if (sp.buf) [res_set addAllocation:sp.buf];
        }
        if (scratch_buf) [res_set addAllocation:scratch_buf];
        if (stream) stream->add_internal_residency(res_set);
        [res_set commit];
      }
    }
#endif
  }

  void evict_locked() {
    if (stream) stream->abort();
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      if (res_set) {
        [res_set removeAllAllocations];
        [res_set commit];
        res_set = nil;
      }
    }
#endif
    scratch_buf = nil;
    scratch_cap = 0u;
    for (auto& sp : spans) sp.release();
    spans.clear();
    resident = false;
  }
};

std::mutex g_vit_mu;
std::uint64_t g_vit_next = 1u;
std::unordered_map<std::uint64_t, std::unique_ptr<Mistral5VisionImpl>> g_vit_engines;

Mistral5VisionImpl* lookup_vit(std::uint64_t h) {
  std::lock_guard<std::mutex> lk(g_vit_mu);
  auto it = g_vit_engines.find(h);
  if (it == g_vit_engines.end()) {
    throw std::runtime_error("oxil-metal m5 vision: invalid handle");
  }
  return it->second.get();
}

void encode_vit_gemm_raw(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const BufRef& x,
    const BufRef& w,
    bool is_fp8,
    const BufRef& scale,
    const BufRef& y,
    std::uint32_t T,
    std::uint32_t N,
    std::uint32_t K) {
  const M5VitLinearParamsHost lp{T, N, K, 0u, 0u, 0u, 16.0f, 1.0f / 16.0f};
  auto bind_and_dispatch = [&](id<MTLComputePipelineState> pso, std::uint32_t bm) {
    s.set_pipeline(pso);
    s.set_buffer(x, 0u);
    s.set_buffer(w, 1u);
    if (is_fp8) {
      s.set_buffer(scale, 2u);
      s.set_buffer(y, 3u);
      s.set_bytes(&lp, sizeof(lp), 4u);
    } else {
      s.set_buffer(y, 2u);
      s.set_bytes(&lp, sizeof(lp), 3u);
    }
    s.dispatch(
        MTLSizeMake((N + 63u) / 64u, (T + bm - 1u) / bm, 1u),
        MTLSizeMake(128u, 1u, 1u));
  };

  const bool use_nax =
      s.using_metal4() && OxilContext::instance().caps().has_metal4_nax &&
      T >= 5u && (K % 64u) == 0u &&
      (is_fp8 ? (psos.fp8_gemm_nax != nil)
              : (psos.bf16_gemm_nax != nil && (w.offset % 16u) == 0u));
  if (use_nax) {
    const std::uint32_t tm = (T <= 8u) ? 8u : ((T <= 16u) ? 16u : ((T <= 32u) ? 32u : 64u));
    auto pick = [&](id<MTLComputePipelineState> p8, id<MTLComputePipelineState> p16,
                    id<MTLComputePipelineState> p32, id<MTLComputePipelineState> p64) {
      return (tm == 8u) ? p8 : ((tm == 16u) ? p16 : ((tm == 32u) ? p32 : p64));
    };
    id<MTLComputePipelineState> pso = is_fp8
        ? pick(psos.fp8_gemm_m8_nax, psos.fp8_gemm_m16_nax, psos.fp8_gemm_m32_nax, psos.fp8_gemm_nax)
        : pick(psos.bf16_gemm_m8_nax, psos.bf16_gemm_m16_nax, psos.bf16_gemm_m32_nax, psos.bf16_gemm_nax);
    if (pso != nil) {
      bind_and_dispatch(pso, tm);
      return;
    }
  }

  const bool skinny = (T <= 24u) && ((K % 64u) == 0u);
  id<MTLComputePipelineState> pso = is_fp8
      ? ((skinny && psos.fp8_gemm_m8 != nil) ? psos.fp8_gemm_m8 : psos.fp8_gemm_mma)
      : ((skinny && psos.bf16_gemm_m8 != nil) ? psos.bf16_gemm_m8 : psos.bf16_gemm_mma);
  const std::uint32_t bm = (pso == psos.fp8_gemm_m8 || pso == psos.bf16_gemm_m8) ? 8u : 64u;
  bind_and_dispatch(pso, bm);
}

void encode_vit_gemm(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const BufRef& x,
    const Mistral5VisionImpl& eng,
    const VitLinearLoc& lin,
    const BufRef& y,
    std::uint32_t T,
    std::uint32_t N,
    std::uint32_t K) {
  const bool is_fp8 = (lin.scale.len > 0u);
  const BufRef w_ref = eng.resolve_loc(lin.w);
  const BufRef s_ref = is_fp8 ? eng.resolve_loc(lin.scale) : BufRef{0u, 0u};
  encode_vit_gemm_raw(s, psos, x, w_ref, is_fp8, s_ref, y, T, N, K);
}

void encode_rmsnorm(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const BufRef& x,
    const BufRef& w,
    const BufRef& y,
    std::uint32_t T,
    std::uint32_t D,
    float eps) {
  const M5VitNormParamsHost np{T, D, 0u, 0u, eps, 0.0f};
  s.set_pipeline(psos.rmsnorm);
  s.set_buffer(x, 0u);
  s.set_buffer(x, 1u);
  s.set_buffer(w, 2u);
  s.set_buffer(y, 3u);
  s.set_bytes(&np, sizeof(np), 4u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
}

void encode_add_inplace(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const BufRef& dst_a,
    const BufRef& b,
    std::uint32_t count) {
  s.set_pipeline(psos.add_bf16);
  s.set_buffer(dst_a, 0u);
  s.set_buffer(b, 1u);
  s.set_buffer(dst_a, 2u);
  s.set_bytes(&count, sizeof(count), 3u);
  s.dispatch(MTLSizeMake((count + 255u) / 256u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
}

}  // namespace

std::uint64_t oxil_metal_m5_vision_create(const M5VisionInitDesc& desc) {
  if (desc.num_heads == 0u || desc.hidden_dim != desc.num_heads * 128u ||
      desc.intermediate_dim == 0u || (desc.intermediate_dim % 4u) != 0u ||
      desc.out_dim == 0u || (desc.out_dim % 4u) != 0u || desc.patch_size == 0u) {
    throw std::runtime_error("oxil-metal m5 vision: unsupported ViT geometry");
  }
  auto impl = std::make_unique<Mistral5VisionImpl>();
  impl->shard_path = std::string(desc.shard_path.data(), desc.shard_path.size());
  impl->hidden_dim = desc.hidden_dim;
  impl->intermediate_dim = desc.intermediate_dim;
  impl->num_layers = static_cast<std::uint32_t>(desc.layers.size());
  impl->num_heads = desc.num_heads;
  impl->head_dim = desc.hidden_dim / std::max<std::uint32_t>(desc.num_heads, 1u);
  impl->patch_size = desc.patch_size;
  impl->out_dim = desc.out_dim;
  impl->rope_theta = desc.rope_theta;
  impl->norm_eps = desc.norm_eps;

  const std::size_t D = impl->hidden_dim;
  const std::size_t I = impl->intermediate_dim;
  const std::size_t P = impl->patch_size;
  const std::size_t O = impl->out_dim;
  impl->patch_conv = {desc.patch_conv_off, D * 3u * P * P * 2u};
  impl->ln_pre = {desc.ln_pre_off, D * 2u};
  impl->pre_mm_norm = {desc.pre_mm_norm_off, D * 2u};
  impl->patch_merger_w = make_linear_loc(desc.patch_merger_off, desc.patch_merger_scale_off, D, D * 4u);
  impl->adapter_w_in = make_linear_loc(desc.adapter_w_in_off, desc.adapter_w_in_scale_off, O, D);
  impl->adapter_w_out = make_linear_loc(desc.adapter_w_out_off, desc.adapter_w_out_scale_off, O, O);

  impl->layers.reserve(desc.layers.size());
  for (const auto& ly : desc.layers) {
    VitLayerOffsets lo;
    lo.attn_norm = {ly.attn_norm_off, D * 2u};
    lo.wq = make_linear_loc(ly.wq_off, ly.wq_scale_off, D, D);
    lo.wk = make_linear_loc(ly.wk_off, ly.wk_scale_off, D, D);
    lo.wv = make_linear_loc(ly.wv_off, ly.wv_scale_off, D, D);
    lo.wo = make_linear_loc(ly.wo_off, ly.wo_scale_off, D, D);
    lo.ffn_norm = {ly.ffn_norm_off, D * 2u};
    lo.w1 = make_linear_loc(ly.w1_off, ly.w1_scale_off, I, D);
    lo.w2 = make_linear_loc(ly.w2_off, ly.w2_scale_off, D, I);
    lo.w3 = make_linear_loc(ly.w3_off, ly.w3_scale_off, I, D);
    impl->layers.push_back(lo);
  }

  std::lock_guard<std::mutex> lk(g_vit_mu);
  const std::uint64_t id = g_vit_next++;
  g_vit_engines.emplace(id, std::move(impl));
  return id;
}

void oxil_metal_m5_vision_destroy(std::uint64_t handle) {
  std::unique_ptr<Mistral5VisionImpl> victim;
  {
    std::lock_guard<std::mutex> lk(g_vit_mu);
    auto it = g_vit_engines.find(handle);
    if (it != g_vit_engines.end()) {
      victim = std::move(it->second);
      g_vit_engines.erase(it);
    }
  }
  @autoreleasepool { victim.reset(); }
}

void oxil_metal_m5_vision_warmup(std::uint64_t handle) {
  @autoreleasepool {
    auto* eng = lookup_vit(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    (void)mistral5_psos();
    (void)mistral5_vit_psos();
    eng->ensure_resident_locked(16u << 20u);
  }
}

void oxil_metal_m5_vision_evict(std::uint64_t handle) {
  @autoreleasepool {
    auto* eng = lookup_vit(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    eng->evict_locked();
  }
}

bool oxil_metal_m5_vision_is_resident(std::uint64_t handle) {
  auto* eng = lookup_vit(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  return eng->resident;
}

rust::Vec<std::uint16_t> oxil_metal_m5_vision_encode(
    std::uint64_t handle,
    rust::Slice<const float> img_chw_f32,
    std::uint32_t gh,
    std::uint32_t gw) {
  @autoreleasepool {
    auto* eng = lookup_vit(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (gh == 0u || gw == 0u || (gh & 1u) != 0u || (gw & 1u) != 0u) {
      throw std::runtime_error("oxil-metal m5 vision: gh and gw must be positive even integers");
    }
    const std::size_t P = eng->patch_size;
    const std::size_t n_pix = std::size_t(3u) * (std::size_t(gh) * P) * (std::size_t(gw) * P);
    if (img_chw_f32.size() != n_pix) {
      throw std::runtime_error("oxil-metal m5 vision: img_chw_f32 length mismatch");
    }

    const std::uint32_t n_p = gh * gw;
    const std::uint32_t n_m = (gh >> 1u) * (gw >> 1u);
    const std::size_t D = eng->hidden_dim;
    const std::size_t I = eng->intermediate_dim;
    const std::size_t O = eng->out_dim;

    // Scratch layout (single reusable shared buffer):
    //   img_in [n_pix f32] | x [n_p, D bf16] | norm_x [n_p, D bf16] |
    //   q/gate [n_p, max(D, I) bf16] | k/up [n_p, max(D, I) bf16] |
    //   v/merge [max(n_p*D, n_m*4*D) bf16] | attn_out/proj [max(n_p*D, n_m*O) bf16]
    std::size_t cur = 0u;
    auto alloc = [&](std::size_t bytes) -> std::size_t {
      const std::size_t off = cur;
      cur = align256(cur + bytes);
      return off;
    };
    const std::size_t o_img = alloc(n_pix * sizeof(float));
    const std::size_t o_x = alloc(std::size_t(n_p) * D * 2u);
    const std::size_t o_norm = alloc(std::size_t(n_p) * D * 2u);
    const std::size_t o_qg = alloc(std::size_t(n_p) * std::max(D, I) * 2u);
    const std::size_t o_ku = alloc(std::size_t(n_p) * std::max(D, I) * 2u);
    const std::size_t o_vm = alloc(std::max(std::size_t(n_p) * D, std::size_t(n_m) * 4u * D) * 2u);
    const std::size_t o_ao = alloc(std::max(std::size_t(n_p) * D, std::size_t(n_m) * O) * 2u);
    const std::size_t o_out = alloc(std::size_t(n_m) * O * 2u);

    const auto& psos = mistral5_psos();
    const auto& vpsos = mistral5_vit_psos();
    eng->ensure_resident_locked(cur);

    auto* base = static_cast<std::uint8_t*>(eng->scratch_buf.contents);
    std::memcpy(base + o_img, img_chw_f32.data(), n_pix * sizeof(float));

    id<MTLBuffer> sc = eng->scratch_buf;
    auto& s = *eng->stream;
    s.begin();
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      if (eng->res_set) s.use_residency_set(eng->res_set);
    }
#endif

    const M5VitParamsHost vp{
        gh, gw, n_p, eng->hidden_dim, eng->num_heads, eng->head_dim, eng->patch_size,
        n_p * eng->intermediate_dim, eng->rope_theta,
        1.0f / std::sqrt(static_cast<float>(eng->head_dim)), 0u, 0u};

    // 1. Patch Conv2D + ln_pre RMSNorm
    s.set_pipeline(vpsos.patch_conv);
    s.set_buffer(mk_buf(sc, o_img), 0u);
    s.set_buffer(eng->resolve_loc(eng->patch_conv), 1u);
    s.set_buffer(mk_buf(sc, o_norm), 2u);
    s.set_bytes(&vp, sizeof(vp), 3u);
    s.dispatch(MTLSizeMake((eng->hidden_dim + 63u) / 64u, n_p, 1u), MTLSizeMake(64u, 1u, 1u));
    s.barrier();

    encode_rmsnorm(s, psos, mk_buf(sc, o_norm), eng->resolve_loc(eng->ln_pre), mk_buf(sc, o_x), n_p, eng->hidden_dim, eng->norm_eps);
    s.barrier();

    // 2. 30-block Pixtral Vision Transformer (2D RoPE bidirectional SDPA + SwiGLU MLP)
    const std::uint32_t x_cnt = n_p * eng->hidden_dim;
    for (std::uint32_t li = 0u; li < eng->num_layers; ++li) {
      const auto& ly = eng->layers[li];
      encode_rmsnorm(s, psos, mk_buf(sc, o_x), eng->resolve_loc(ly.attn_norm), mk_buf(sc, o_norm), n_p, eng->hidden_dim, eng->norm_eps);
      s.barrier();

      encode_vit_gemm(s, psos, mk_buf(sc, o_norm), *eng, ly.wq, mk_buf(sc, o_qg), n_p, eng->hidden_dim, eng->hidden_dim);
      encode_vit_gemm(s, psos, mk_buf(sc, o_norm), *eng, ly.wk, mk_buf(sc, o_ku), n_p, eng->hidden_dim, eng->hidden_dim);
      encode_vit_gemm(s, psos, mk_buf(sc, o_norm), *eng, ly.wv, mk_buf(sc, o_vm), n_p, eng->hidden_dim, eng->hidden_dim);
      s.barrier();

      s.set_pipeline(vpsos.rope_2d);
      s.set_buffer(mk_buf(sc, o_qg), 0u);
      s.set_buffer(mk_buf(sc, o_ku), 1u);
      s.set_bytes(&vp, sizeof(vp), 2u);
      s.dispatch(MTLSizeMake(eng->num_heads, n_p, 1u), MTLSizeMake(eng->head_dim / 2u, 1u, 1u));
      s.barrier();

      s.set_pipeline(vpsos.sdpa);
      s.set_buffer(mk_buf(sc, o_qg), 0u);
      s.set_buffer(mk_buf(sc, o_ku), 1u);
      s.set_buffer(mk_buf(sc, o_vm), 2u);
      s.set_buffer(mk_buf(sc, o_ao), 3u);
      s.set_bytes(&vp, sizeof(vp), 4u);
      s.dispatch(MTLSizeMake(eng->num_heads, (n_p + 3u) / 4u, 1u), MTLSizeMake(128u, 1u, 1u));
      s.barrier();

      encode_vit_gemm(s, psos, mk_buf(sc, o_ao), *eng, ly.wo, mk_buf(sc, o_norm), n_p, eng->hidden_dim, eng->hidden_dim);
      s.barrier();
      encode_add_inplace(s, psos, mk_buf(sc, o_x), mk_buf(sc, o_norm), x_cnt);
      s.barrier();

      encode_rmsnorm(s, psos, mk_buf(sc, o_x), eng->resolve_loc(ly.ffn_norm), mk_buf(sc, o_norm), n_p, eng->hidden_dim, eng->norm_eps);
      s.barrier();

      encode_vit_gemm(s, psos, mk_buf(sc, o_norm), *eng, ly.w1, mk_buf(sc, o_qg), n_p, eng->intermediate_dim, eng->hidden_dim);
      encode_vit_gemm(s, psos, mk_buf(sc, o_norm), *eng, ly.w3, mk_buf(sc, o_ku), n_p, eng->intermediate_dim, eng->hidden_dim);
      s.barrier();

      s.set_pipeline(vpsos.swiglu_mul);
      s.set_buffer(mk_buf(sc, o_qg), 0u);
      s.set_buffer(mk_buf(sc, o_ku), 1u);
      s.set_buffer(mk_buf(sc, o_qg), 2u);
      s.set_bytes(&vp, sizeof(vp), 3u);
      s.dispatch(MTLSizeMake((vp.count + 255u) / 256u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
      s.barrier();

      encode_vit_gemm(s, psos, mk_buf(sc, o_qg), *eng, ly.w2, mk_buf(sc, o_norm), n_p, eng->hidden_dim, eng->intermediate_dim);
      s.barrier();
      encode_add_inplace(s, psos, mk_buf(sc, o_x), mk_buf(sc, o_norm), x_cnt);
      s.barrier();
    }

    // 3. pre_mm_projector_norm -> 2x2 PatchMerger unfold -> merging_layer -> w_in -> gelu_tanh -> w_out
    encode_rmsnorm(s, psos, mk_buf(sc, o_x), eng->resolve_loc(eng->pre_mm_norm), mk_buf(sc, o_norm), n_p, eng->hidden_dim, eng->norm_eps);
    s.barrier();

    s.set_pipeline(vpsos.patch_merger_unfold);
    s.set_buffer(mk_buf(sc, o_norm), 0u);
    s.set_buffer(mk_buf(sc, o_vm), 1u);
    s.set_bytes(&vp, sizeof(vp), 2u);
    s.dispatch(MTLSizeMake((eng->hidden_dim + 63u) / 64u, n_m, 1u), MTLSizeMake(64u, 1u, 1u));
    s.barrier();

    encode_vit_gemm(s, psos, mk_buf(sc, o_vm), *eng, eng->patch_merger_w, mk_buf(sc, o_x), n_m, eng->hidden_dim, eng->hidden_dim * 4u);
    s.barrier();

    encode_vit_gemm(s, psos, mk_buf(sc, o_x), *eng, eng->adapter_w_in, mk_buf(sc, o_ao), n_m, eng->out_dim, eng->hidden_dim);
    s.barrier();

    M5VitParamsHost vp_gelu = vp;
    vp_gelu.count = n_m * eng->out_dim;
    s.set_pipeline(vpsos.gelu_tanh);
    s.set_buffer(mk_buf(sc, o_ao), 0u);
    s.set_bytes(&vp_gelu, sizeof(vp_gelu), 1u);
    s.dispatch(MTLSizeMake((vp_gelu.count + 255u) / 256u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();

    encode_vit_gemm(s, psos, mk_buf(sc, o_ao), *eng, eng->adapter_w_out, mk_buf(sc, o_out), n_m, eng->out_dim, eng->out_dim);
    s.commit_and_wait();

    const std::size_t out_elems = std::size_t(n_m) * O;
    rust::Vec<std::uint16_t> out;
    out.reserve(out_elems);
    const auto* out_ptr = reinterpret_cast<const std::uint16_t*>(base + o_out);
    for (std::size_t i = 0u; i < out_elems; ++i) out.push_back(out_ptr[i]);
    return out;
  }
}

float oxil_metal_m5_verify_vision_vit() {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    const auto& vpsos = mistral5_vit_psos();

    constexpr std::uint32_t gh = 4u, gw = 4u, n_p = 16u, n_m = 4u;
    constexpr std::uint32_t D = 128u, H = 1u, HD = 128u, P = 14u;
    const std::size_t n_pix = 3u * (gh * P) * (gw * P);

    id<MTLBuffer> img_buf = [dev newBufferWithLength:n_pix * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> wconv_buf = [dev newBufferWithLength:D * 3u * P * P * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> x_buf = [dev newBufferWithLength:n_p * D * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> q_buf = [dev newBufferWithLength:n_p * D * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_buf = [dev newBufferWithLength:n_p * D * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_buf = [dev newBufferWithLength:n_p * D * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> o_buf = [dev newBufferWithLength:n_p * D * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> m_buf = [dev newBufferWithLength:n_m * 4u * D * 2u options:MTLResourceStorageModeShared];

    std::uint64_t rng = 0x123456789ABCDEF0ULL;
    auto next_f = [&]() -> float {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      return (static_cast<float>((rng >> 40u) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
    };

    auto* ip = static_cast<float*>(img_buf.contents);
    for (std::size_t i = 0u; i < n_pix; ++i) ip[i] = next_f() * 0.5f;
    auto* wp = static_cast<std::uint16_t*>(wconv_buf.contents);
    for (std::size_t i = 0u; i < D * 3u * P * P; ++i) wp[i] = f32_to_bf16(next_f() * 0.05f);
    auto* vp_in = static_cast<std::uint16_t*>(v_buf.contents);
    for (std::size_t i = 0u; i < n_p * D; ++i) vp_in[i] = f32_to_bf16(next_f() * 0.4f);

    const bool prefer_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
    OxilCommandStream stream(prefer_m4, false);
    stream.begin();
#if OXIL_HAS_METAL32_SDK
    id<MTLResidencySet> rset = nil;
    if (@available(macOS 15.0, *)) {
      if (ctx.caps().has_residency_set) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = 16;
        NSError* err = nil;
        rset = [dev newResidencySetWithDescriptor:desc error:&err];
        if (rset) {
          for (id<MTLBuffer> b : {img_buf, wconv_buf, x_buf, q_buf, k_buf, v_buf, o_buf, m_buf}) {
            [rset addAllocation:b];
          }
          stream.add_internal_residency(rset);
          [rset commit];
          stream.use_residency_set(rset);
        }
      }
    }
#endif

    const M5VitParamsHost vp{
        gh, gw, n_p, D, H, HD, P, n_m * 4u * D, 10000.0f,
        1.0f / std::sqrt(static_cast<float>(HD)), 0u, 0u};

    stream.set_pipeline(vpsos.patch_conv);
    stream.set_buffer(mk_buf(img_buf), 0u);
    stream.set_buffer(mk_buf(wconv_buf), 1u);
    stream.set_buffer(mk_buf(x_buf), 2u);
    stream.set_bytes(&vp, sizeof(vp), 3u);
    stream.dispatch(MTLSizeMake((D + 63u) / 64u, n_p, 1u), MTLSizeMake(64u, 1u, 1u));
    stream.commit_and_wait();

    std::memcpy(q_buf.contents, x_buf.contents, n_p * D * 2u);
    std::memcpy(k_buf.contents, x_buf.contents, n_p * D * 2u);

    stream.begin();
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) { if (rset) stream.use_residency_set(rset); }
#endif
    stream.set_pipeline(vpsos.rope_2d);
    stream.set_buffer(mk_buf(q_buf), 0u);
    stream.set_buffer(mk_buf(k_buf), 1u);
    stream.set_bytes(&vp, sizeof(vp), 2u);
    stream.dispatch(MTLSizeMake(H, n_p, 1u), MTLSizeMake(HD / 2u, 1u, 1u));
    stream.barrier();

    stream.set_pipeline(vpsos.sdpa);
    stream.set_buffer(mk_buf(q_buf), 0u);
    stream.set_buffer(mk_buf(k_buf), 1u);
    stream.set_buffer(mk_buf(v_buf), 2u);
    stream.set_buffer(mk_buf(o_buf), 3u);
    stream.set_bytes(&vp, sizeof(vp), 4u);
    stream.dispatch(MTLSizeMake(H, (n_p + 3u) / 4u, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.barrier();

    stream.set_pipeline(vpsos.patch_merger_unfold);
    stream.set_buffer(mk_buf(o_buf), 0u);
    stream.set_buffer(mk_buf(m_buf), 1u);
    stream.set_bytes(&vp, sizeof(vp), 2u);
    stream.dispatch(MTLSizeMake((D + 63u) / 64u, n_m, 1u), MTLSizeMake(64u, 1u, 1u));
    stream.barrier();

    stream.set_pipeline(vpsos.gelu_tanh);
    stream.set_buffer(mk_buf(m_buf), 0u);
    stream.set_bytes(&vp, sizeof(vp), 1u);
    stream.dispatch(MTLSizeMake((vp.count + 255u) / 256u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    stream.commit_and_wait();

#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) { if (rset) { [rset removeAllAllocations]; [rset commit]; } }
#endif

    // CPU FP32 reference oracle for PatchConv -> 2D RoPE -> SDPA -> 2x2 F.unfold -> gelu_tanh!
    std::vector<float> ref_x(n_p * D, 0.0f);
    for (std::uint32_t patch = 0u; patch < n_p; ++patch) {
      const std::uint32_t pr = patch / gw, pc = patch % gw;
      for (std::uint32_t d = 0u; d < D; ++d) {
        float acc = 0.0f;
        for (std::uint32_t c = 0u; c < 3u; ++c) {
          for (std::uint32_t ky = 0u; ky < P; ++ky) {
            for (std::uint32_t kx = 0u; kx < P; ++kx) {
              const float iv = ip[(c * gh * P + pr * P + ky) * (gw * P) + (pc * P + kx)];
              const float wv = bf16_to_f32(wp[((d * 3u + c) * P + ky) * P + kx]);
              acc += iv * wv;
            }
          }
        }
        ref_x[patch * D + d] = acc;
      }
    }
    std::vector<float> ref_q = ref_x, ref_k = ref_x;
    for (std::uint32_t patch = 0u; patch < n_p; ++patch) {
      const std::uint32_t pr = patch / gw, pc = patch % gw;
      for (std::uint32_t m = 0u; m < HD / 2u; ++m) {
        const std::uint32_t fi = (m < HD / 4u) ? (2u * m) : (2u * (m - HD / 4u) + 1u);
        const float pos = (m < HD / 4u) ? float(pr) : float(pc);
        const float ang = pos * std::pow(10000.0f, -float(2u * fi) / float(HD));
        const float cs = std::cos(ang), sn = std::sin(ang);
        const float q0 = ref_q[patch * D + 2u * m], q1 = ref_q[patch * D + 2u * m + 1u];
        ref_q[patch * D + 2u * m] = q0 * cs - q1 * sn;
        ref_q[patch * D + 2u * m + 1u] = q0 * sn + q1 * cs;
        ref_k[patch * D + 2u * m] = q0 * cs - q1 * sn;
        ref_k[patch * D + 2u * m + 1u] = q0 * sn + q1 * cs;
      }
    }
    std::vector<float> ref_o(n_p * D, 0.0f);
    const float sc = 1.0f / std::sqrt(float(HD));
    for (std::uint32_t qi = 0u; qi < n_p; ++qi) {
      float scores[n_p];
      float mx = -1e30f;
      for (std::uint32_t ki = 0u; ki < n_p; ++ki) {
        float dot = 0.0f;
        for (std::uint32_t d = 0u; d < D; ++d) dot += ref_q[qi * D + d] * ref_k[ki * D + d];
        scores[ki] = dot * sc;
        mx = std::max(mx, scores[ki]);
      }
      float l = 0.0f;
      for (std::uint32_t ki = 0u; ki < n_p; ++ki) {
        scores[ki] = std::exp(scores[ki] - mx);
        l += scores[ki];
      }
      for (std::uint32_t ki = 0u; ki < n_p; ++ki) {
        const float w = scores[ki] / l;
        for (std::uint32_t d = 0u; d < D; ++d) {
          ref_o[qi * D + d] += w * bf16_to_f32(vp_in[ki * D + d]);
        }
      }
    }
    std::vector<float> ref_m(n_m * 4u * D, 0.0f);
    const std::uint32_t mh = gh / 2u, mw = gw / 2u;
    for (std::uint32_t mr = 0u; mr < mh; ++mr) {
      for (std::uint32_t mc = 0u; mc < mw; ++mc) {
        const std::uint32_t mi = mr * mw + mc;
        for (std::uint32_t c = 0u; c < D; ++c) {
          for (std::uint32_t dr = 0u; dr < 2u; ++dr) {
            for (std::uint32_t dc = 0u; dc < 2u; ++dc) {
              const float v = ref_o[((mr * 2u + dr) * gw + (mc * 2u + dc)) * D + c];
              const float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
              ref_m[mi * 4u * D + c * 4u + dr * 2u + dc] = 0.5f * v * (1.0f + std::tanh(inner));
            }
          }
        }
      }
    }

    const auto* gpu_m = static_cast<const std::uint16_t*>(m_buf.contents);
    double err2 = 0.0, ref2 = 0.0;
    for (std::size_t i = 0u; i < ref_m.size(); ++i) {
      const double g = bf16_to_f32(gpu_m[i]);
      const double r = ref_m[i];
      err2 += (g - r) * (g - r);
      ref2 += r * r;
    }
    return static_cast<float>(std::sqrt(err2 / std::max(ref2, 1e-12)));
  }
}

float oxil_metal_m5_verify_vision_vit_fp8() {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    const auto& psos = mistral5_psos();

    auto f32_to_ue8m0_cpu = [](float s) -> std::uint8_t {
      if (!std::isfinite(s) || s <= 0.0f) return 0u;
      std::uint32_t bits = 0u;
      std::memcpy(&bits, &s, 4u);
      std::uint32_t exp = (bits >> 23u) & 0xFFu;
      if ((bits & 0x007FFFFFu) != 0u && exp < 254u) exp += 1u;
      return static_cast<std::uint8_t>(std::min<std::uint32_t>(exp, 254u));
    };
    auto ue8m0_to_f32_cpu = [](std::uint8_t e) -> float {
      if (e == 0u || e == 255u) return 0.0f;
      const std::uint32_t bits = static_cast<std::uint32_t>(e) << 23u;
      float f = 0.0f;
      std::memcpy(&f, &bits, 4u);
      return f;
    };
    auto f32_to_fp8_e4m3_cpu = [](float v) -> std::uint8_t {
      if (!std::isfinite(v)) return 0u;
      v = std::clamp(v, -448.0f, 448.0f);
      std::uint32_t bits = 0u;
      std::memcpy(&bits, &v, 4u);
      const std::uint8_t sign = static_cast<std::uint8_t>((bits >> 24u) & 0x80u);
      const float av = std::fabs(v);
      if (av == 0.0f) return sign;
      if (av < (1.0f / 64.0f)) {
        const auto m = static_cast<std::uint8_t>(
            std::clamp<int>(static_cast<int>(std::nearbyint(av * 512.0f)), 0, 7));
        return static_cast<std::uint8_t>(sign | m);
      }
      std::uint32_t ab = 0u;
      std::memcpy(&ab, &av, 4u);
      int exp = static_cast<int>((ab >> 23u) & 0xFFu) - 120;
      const std::uint32_t frac = ab & 0x007FFFFFu;
      const std::uint32_t lsb = (frac >> 20u) & 1u;
      std::uint32_t m = (frac + 0x7FFFFu + lsb) >> 20u;
      if (m >= 8u) { m = 0u; exp += 1; }
      if (exp > 15 || (exp == 15 && m >= 7u)) { exp = 15; m = 6u; }
      if (exp <= 0) return sign;
      return static_cast<std::uint8_t>(sign | (static_cast<std::uint8_t>(exp) << 3u) | (m & 7u));
    };

    constexpr std::uint32_t N = 128u, K = 128u, NB = K / 32u;
    const std::uint32_t test_ts[2] = {16u, 64u};  // Covers both skinny `fp8_gemm_m8` and tiled `fp8_gemm_mma` (+ NAX)

    std::uint64_t rng = 0xCAFEBABE1337C0DEULL;
    auto next_f = [&]() -> float {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      return (static_cast<float>((rng >> 40u) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
    };

    std::vector<float> w_f32(N * K);
    for (float& v : w_f32) v = next_f() * 0.35f;

    id<MTLBuffer> w_fp8_buf = [dev newBufferWithLength:N * K options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_ue8_buf = [dev newBufferWithLength:N * NB options:MTLResourceStorageModeShared];
    auto* w_q = static_cast<std::uint8_t*>(w_fp8_buf.contents);
    auto* s_q = static_cast<std::uint8_t*>(s_ue8_buf.contents);
    std::vector<float> w_deq(N * K, 0.0f);
    auto fp8_e4m3_to_f32_cpu = [](std::uint8_t b) -> float {
      const std::uint32_t u = b;
      const std::uint32_t s = (u & 0x80u) << 24u;
      const std::uint32_t em = u & 0x7Fu;
      if (em == 0x7Fu) return 0.0f;
      if (em < 8u) {
        const float mag = static_cast<float>(em) * (1.0f / 512.0f);
        return (s != 0u) ? -mag : mag;
      }
      const std::uint32_t bits = s | ((em + 960u) << 20u);
      float f = 0.0f;
      std::memcpy(&f, &bits, 4u);
      return f;
    };
    for (std::uint32_t r = 0u; r < N; ++r) {
      for (std::uint32_t b = 0u; b < NB; ++b) {
        float amax = 0.0f;
        for (std::uint32_t c = 0u; c < 32u; ++c) {
          amax = std::max(amax, std::fabs(w_f32[r * K + b * 32u + c]));
        }
        const std::uint8_t e8 = f32_to_ue8m0_cpu(amax * (1.0f / 448.0f));
        s_q[r * NB + b] = e8;
        const float sc = ue8m0_to_f32_cpu(e8);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (std::uint32_t c = 0u; c < 32u; ++c) {
          const std::uint8_t qb = f32_to_fp8_e4m3_cpu(w_f32[r * K + b * 32u + c] * inv);
          w_q[r * K + b * 32u + c] = qb;
          w_deq[r * K + b * 32u + c] = fp8_e4m3_to_f32_cpu(qb) * sc;
        }
      }
    }

    float max_rel_l2 = 0.0f;
    const bool prefer_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
    OxilCommandStream stream(prefer_m4, false);

    for (std::uint32_t T : test_ts) {
      id<MTLBuffer> x_buf = [dev newBufferWithLength:T * K * 2u options:MTLResourceStorageModeShared];
      id<MTLBuffer> y_buf = [dev newBufferWithLength:T * N * 2u options:MTLResourceStorageModeShared];
      auto* x_h = static_cast<std::uint16_t*>(x_buf.contents);
      std::vector<float> x_f32(T * K);
      for (std::size_t i = 0u; i < T * K; ++i) {
        const std::uint16_t h = f32_to_bf16(next_f() * 0.5f);
        x_h[i] = h;
        x_f32[i] = bf16_to_f32(h);
      }

      stream.begin();
#if OXIL_HAS_METAL32_SDK
      id<MTLResidencySet> rset = nil;
      if (@available(macOS 15.0, *)) {
        if (ctx.caps().has_residency_set) {
          MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
          desc.initialCapacity = 8;
          NSError* err = nil;
          rset = [dev newResidencySetWithDescriptor:desc error:&err];
          if (rset) {
            for (id<MTLBuffer> b : {x_buf, w_fp8_buf, s_ue8_buf, y_buf}) [rset addAllocation:b];
            stream.add_internal_residency(rset);
            [rset commit];
            stream.use_residency_set(rset);
          }
        }
      }
#endif
      encode_vit_gemm_raw(
          stream, psos, mk_buf(x_buf), mk_buf(w_fp8_buf), true, mk_buf(s_ue8_buf), mk_buf(y_buf), T, N, K);
      stream.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
      if (@available(macOS 15.0, *)) { if (rset) { [rset removeAllAllocations]; [rset commit]; } }
#endif

      const auto* y_h = static_cast<const std::uint16_t*>(y_buf.contents);
      double deq_err2 = 0.0, deq_ref2 = 0.0;
      double raw_err2 = 0.0, raw_ref2 = 0.0;
      for (std::uint32_t t = 0u; t < T; ++t) {
        for (std::uint32_t n = 0u; n < N; ++n) {
          double acc_deq = 0.0;
          double acc_raw = 0.0;
          for (std::uint32_t k = 0u; k < K; ++k) {
            const double xv = static_cast<double>(x_f32[t * K + k]);
            acc_deq += xv * static_cast<double>(w_deq[n * K + k]);
            acc_raw += xv * static_cast<double>(w_f32[n * K + k]);
          }
          const double g = static_cast<double>(bf16_to_f32(y_h[t * N + n]));
          deq_err2 += (g - acc_deq) * (g - acc_deq);
          deq_ref2 += acc_deq * acc_deq;
          raw_err2 += (g - acc_raw) * (g - acc_raw);
          raw_ref2 += acc_raw * acc_raw;
        }
      }
      const float deq_rel_l2 = static_cast<float>(std::sqrt(deq_err2 / std::max(deq_ref2, 1e-12)));
      const float raw_rel_l2 = static_cast<float>(std::sqrt(raw_err2 / std::max(raw_ref2, 1e-12)));
      // Fail loudly if quantization fidelity vs unquantized FP32 ever exceeds 4.0%.
      const float metric = (raw_rel_l2 > 0.04f) ? raw_rel_l2 : deq_rel_l2;
      max_rel_l2 = std::max(max_rel_l2, metric);
    }
    return max_rel_l2;
  }
}

}  // namespace oxil::metal
