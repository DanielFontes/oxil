// GPU-vs-CPU parity verification harness for the shared model-agnostic Metal GGML kernels:
// tests `oxil_ggml_dequant_to_bf16`, `oxil_ggml_gemv`, `oxil_ggml_gemv_t4`, `m5_encode_ggml_linear`
// (prefill tile -> BF16 MMA/NAX), `oxil_ggml_lm_head_argmax`, and all 6 GGML MoE kernels
// (`w1`, `w2_par`, `w1_dedup`, `w2_dedup`, `w1_grp`, `w2_grp`).

#include "oxil_ggml.hpp"
#include "oxil_mistral5_runtime.hpp"
#include "shaders/ggml/mistral5_moe_ggml_nax.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

inline BufRef mk_vbuf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

struct GgmlDequantTileParamsV {
  std::uint32_t row_start, n_rows, K, ggml_type;
};

struct M5MoeParamsV {
  std::uint32_t T, top_k, latent_dim, inter_dim;
  float clamp_scale, inv_clamp;
  std::uint32_t num_experts, pad1;
};

void verify_ggml_moe_nax_compile_once(id<MTLDevice> dev) {
  static std::once_flag once;
  std::call_once(once, [dev]() {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.2, *)) {
      constexpr int kTypes[] = {0, 1, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39};
      MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
      opts.languageVersion = static_cast<MTLLanguageVersion>(4 << 16);
#if OXIL_HAS_METAL32_SDK
      if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
#endif
      for (int gt : kTypes) {
        const std::string src = build_mistral5_moe_ggml_grp_nax_source(gt);
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                               options:opts
                                                 error:&err];
        if (!lib) {
          std::string msg = err ? std::string(err.localizedDescription.UTF8String) : "unknown";
          throw std::runtime_error(
              "oxil-metal ggml NAX MSL 4.0 compile failed (type=" + std::to_string(gt) + "): " + msg);
        }
        if (![lib newFunctionWithName:@"oxil_m5_moe_w1_ggml_grp_nax"] ||
            ![lib newFunctionWithName:@"oxil_m5_moe_w2_ggml_grp_nax"]) {
          throw std::runtime_error(
              "oxil-metal ggml NAX missing kernel entrypoint for type=" + std::to_string(gt));
        }
      }
    }
#else
    (void)dev;
#endif
  });
}

}  // namespace

void oxil_metal_ggml_eval_dequant(
    std::uint32_t ggml_type,
    std::uint32_t rows,
    std::uint32_t cols,
    rust::Slice<const std::uint8_t> w_raw,
    rust::Slice<std::uint16_t> out_bf16) {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    const std::size_t rb = oxil_ggml_row_bytes_cpu(ggml_type, cols);
    if (rb == 0u || w_raw.size() < std::size_t(rows) * rb ||
        out_bf16.size() < std::size_t(rows) * cols) {
      throw std::runtime_error("oxil-metal ggml verify: invalid dequant dimensions");
    }
    id<MTLBuffer> bw = [dev newBufferWithBytes:w_raw.data()
                                        length:std::max<std::size_t>(w_raw.size(), 16u)
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [dev newBufferWithLength:std::size_t(rows) * cols * 2u
                                        options:MTLResourceStorageModeShared];
    OxilCommandStream s(/*prefer_metal4=*/false, /*attach_weights=*/false);
    s.begin();
    const auto& tp = m5_ggml_type_psos(ggml_type);
    const GgmlDequantTileParamsV dp{0u, rows, cols, ggml_type};
    s.set_pipeline(tp.dequant_to_bf16);
    s.set_buffer(mk_vbuf(bw), 0u);
    s.set_buffer(mk_vbuf(bo), 1u);
    s.set_bytes(&dp, sizeof(dp), 2u);
    s.dispatch(MTLSizeMake((rows + 15u) / 16u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    s.commit_and_wait();
    std::memcpy(out_bf16.data(), bo.contents, std::size_t(rows) * cols * 2u);
  }
}

void oxil_metal_ggml_eval_linear(
    std::uint32_t ggml_type,
    std::uint32_t t,
    std::uint32_t n,
    std::uint32_t k,
    bool apply_relu2,
    float clamp_scale,
    rust::Slice<const std::uint16_t> x_bf16,
    rust::Slice<const std::uint8_t> w_raw,
    rust::Slice<float> out_f32,
    rust::Slice<std::uint32_t> out_argmax) {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    const auto& psos = mistral5_psos();
    const std::size_t rb = oxil_ggml_row_bytes_cpu(ggml_type, k);
    if (rb == 0u || w_raw.size() < std::size_t(n) * rb ||
        x_bf16.size() < std::size_t(t) * k || out_f32.size() < std::size_t(t) * n) {
      throw std::runtime_error("oxil-metal ggml verify: invalid linear dimensions");
    }
    id<MTLBuffer> bx = [dev newBufferWithBytes:x_bf16.data()
                                        length:std::max<std::size_t>(x_bf16.size() * 2u, 16u)
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithBytes:w_raw.data()
                                        length:std::max<std::size_t>(w_raw.size(), 16u)
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:std::size_t(t) * n * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> btw = [dev newBufferWithLength:(24ULL << 20)
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bty = [dev newBufferWithLength:(16ULL << 20)
                                         options:MTLResourceStorageModeShared];
    M5GpuLinear lin{};
    lin.w_buf = bw;
    lin.s_buf = btw;
    lin.b_buf = bty;
    lin.out_dim = n;
    lin.in_dim = k;
    lin.format = kM5GpuLinearGgml;
    lin.meta = ggml_type;

    OxilCommandStream s(/*prefer_metal4=*/false, /*attach_weights=*/false);
    s.begin();
    m5_encode_ggml_linear(s, psos, bx, 0u, lin, by, 0u, t, apply_relu2, true, clamp_scale);
    if (!out_argmax.empty() && t <= 4u) {
      const std::uint32_t nb = 64u;
      id<MTLBuffer> bv = [dev newBufferWithLength:std::size_t(t) * nb * sizeof(float)
                                          options:MTLResourceStorageModeShared];
      id<MTLBuffer> bi = [dev newBufferWithLength:std::size_t(t) * nb * sizeof(std::uint32_t)
                                          options:MTLResourceStorageModeShared];
      id<MTLBuffer> bo = [dev newBufferWithLength:std::size_t(t) * sizeof(std::uint32_t)
                                          options:MTLResourceStorageModeShared];
      s.barrier();
      m5_encode_ggml_lm_head_argmax(s, psos, bx, 0u, lin, bv, bi, t, n, nb);
      s.dispatch(MTLSizeMake(nb, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
      s.barrier();
      struct ArgP { std::uint32_t T, V, n_blocks, pad0; };
      const ArgP ap{t, n, nb, 0u};
      s.set_pipeline(psos.argmax_s2);
      s.set_buffer(mk_vbuf(bv), 0u);
      s.set_buffer(mk_vbuf(bi), 1u);
      s.set_buffer(mk_vbuf(bo), 2u);
      s.set_bytes(&ap, sizeof(ap), 3u);
      s.dispatch(MTLSizeMake(t, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
      s.commit_and_wait();
      const std::size_t copy_n = std::min<std::size_t>(out_argmax.size(), t);
      std::memcpy(out_argmax.data(), bo.contents, copy_n * sizeof(std::uint32_t));
    } else {
      s.commit_and_wait();
    }
    std::memcpy(out_f32.data(), by.contents, std::size_t(t) * n * sizeof(float));
  }
}

void oxil_metal_ggml_eval_moe(
    std::uint32_t t,
    std::uint32_t num_experts,
    std::uint32_t top_k,
    std::uint32_t latent_dim,
    std::uint32_t inter_dim,
    std::uint32_t w1_type,
    std::uint32_t w2_type,
    float clamp_scale,
    rust::Slice<const std::uint16_t> x_bf16,
    rust::Slice<const std::uint32_t> topk_ids,
    rust::Slice<const float> topk_weights,
    rust::Slice<const std::uint8_t> w1_raw,
    rust::Slice<const std::uint8_t> w2_raw,
    rust::Slice<std::uint16_t> out_bf16) {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    const auto& psos = mistral5_psos();
    const std::size_t w1_rb = oxil_ggml_row_bytes_cpu(w1_type, latent_dim);
    const std::size_t w2_rb = oxil_ggml_row_bytes_cpu(w2_type, inter_dim);
    const std::size_t w1_eb = std::size_t(inter_dim) * w1_rb;
    const std::size_t w2_eb = std::size_t(latent_dim) * w2_rb;
    if (w1_rb == 0u || w2_rb == 0u ||
        w1_raw.size() < std::size_t(num_experts) * w1_eb ||
        w2_raw.size() < std::size_t(num_experts) * w2_eb ||
        out_bf16.size() < std::size_t(t) * latent_dim) {
      throw std::runtime_error("oxil-metal ggml verify: invalid MoE dimensions");
    }
    id<MTLBuffer> bx = [dev newBufferWithBytes:x_bf16.data()
                                        length:std::size_t(t) * latent_dim * 2u
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> bids = [dev newBufferWithBytes:topk_ids.data()
                                          length:std::size_t(t) * top_k * sizeof(std::uint32_t)
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bwts = [dev newBufferWithBytes:topk_weights.data()
                                          length:std::size_t(t) * top_k * sizeof(float)
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw1 = [dev newBufferWithBytes:w1_raw.data()
                                         length:w1_raw.size()
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw2 = [dev newBufferWithBytes:w2_raw.data()
                                         length:w2_raw.size()
                                        options:MTLResourceStorageModeShared];
    struct GpuGgmlExpertV { std::uint64_t w1, w2; std::uint32_t t1, t2; };
    id<MTLBuffer> beptrs = [dev newBufferWithLength:std::size_t(num_experts) * sizeof(GpuGgmlExpertV)
                                            options:MTLResourceStorageModeShared];
    auto* ep = static_cast<GpuGgmlExpertV*>(beptrs.contents);
    for (std::uint32_t e = 0u; e < num_experts; ++e) {
      ep[e] = GpuGgmlExpertV{
          bw1.gpuAddress + std::size_t(e) * w1_eb,
          bw2.gpuAddress + std::size_t(e) * w2_eb,
          w1_type, w2_type};
    }

    const std::size_t n_slots = std::size_t(t) * top_k;
    id<MTLBuffer> bmid = [dev newBufferWithLength:n_slots * inter_dim * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bslot = [dev newBufferWithLength:n_slots * latent_dim * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bout = [dev newBufferWithLength:std::size_t(t) * latent_dim * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> beids = [dev newBufferWithLength:1024u * sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> boffs = [dev newBufferWithLength:1152u * sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bss = [dev newBufferWithLength:std::max<std::size_t>(n_slots, 64u) * sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bind = [dev newBufferWithLength:128u options:MTLResourceStorageModeShared];
    id<MTLBuffer> btd = [dev newBufferWithLength:4096u * sizeof(std::uint32_t) * 2u options:MTLResourceStorageModeShared];

    OxilCommandStream s(/*prefer_metal4=*/false, /*attach_weights=*/false);
    s.begin();
    s.use_resources({bw1, bw2}, MTLResourceUsageRead);
    const M5MoeParamsV mp{t, top_k, latent_dim, inter_dim, clamp_scale, 1.0f / clamp_scale, num_experts, 32u};
    const auto& tp1 = m5_ggml_type_psos(w1_type);
    const auto& tp2 = m5_ggml_type_psos(w2_type);
    if (t == 1u) {
      s.set_pipeline(tp1.moe_w1);
      s.set_buffer(mk_vbuf(bx), 0u); s.set_buffer(mk_vbuf(bids), 1u);
      s.set_buffer(mk_vbuf(beptrs), 2u); s.set_buffer(mk_vbuf(bmid), 3u);
      s.set_bytes(&mp, sizeof(mp), 4u);
      s.dispatch(MTLSizeMake((inter_dim + 31u) / 32u, top_k, 1u), MTLSizeMake(128u, 1u, 1u));
      s.barrier();
      s.set_pipeline(tp2.moe_w2_par);
      s.set_buffer(mk_vbuf(bmid), 0u); s.set_buffer(mk_vbuf(bids), 1u);
      s.set_buffer(mk_vbuf(bwts), 2u); s.set_buffer(mk_vbuf(beptrs), 3u);
      s.set_buffer(mk_vbuf(bslot), 4u); s.set_bytes(&mp, sizeof(mp), 5u);
      s.dispatch(MTLSizeMake((latent_dim + 7u) / 8u, top_k, 1u), MTLSizeMake(128u, 1u, 1u));
      s.barrier();
    } else if (t < 16u) {
      s.set_pipeline(psos.moe_bucket_compact);
      s.set_buffer(mk_vbuf(bids), 0u); s.set_buffer(mk_vbuf(beids), 1u);
      s.set_buffer(mk_vbuf(boffs), 2u); s.set_buffer(mk_vbuf(bss), 3u);
      s.set_buffer(mk_vbuf(bind), 4u); s.set_bytes(&mp, sizeof(mp), 5u);
      s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
      s.barrier();
      s.set_pipeline(tp1.moe_w1_dedup);
      s.set_buffer(mk_vbuf(bx), 0u); s.set_buffer(mk_vbuf(beids), 1u);
      s.set_buffer(mk_vbuf(boffs), 2u); s.set_buffer(mk_vbuf(bss), 3u);
      s.set_buffer(mk_vbuf(beptrs), 4u); s.set_buffer(mk_vbuf(bmid), 5u);
      s.set_bytes(&mp, sizeof(mp), 6u);
      s.dispatch_indirect(mk_vbuf(bind), MTLSizeMake(128u, 1u, 1u));
      s.barrier();
      s.set_pipeline(tp2.moe_w2_dedup);
      s.set_buffer(mk_vbuf(bmid), 0u); s.set_buffer(mk_vbuf(bwts), 1u);
      s.set_buffer(mk_vbuf(beids), 2u); s.set_buffer(mk_vbuf(boffs), 3u);
      s.set_buffer(mk_vbuf(bss), 4u); s.set_buffer(mk_vbuf(beptrs), 5u);
      s.set_buffer(mk_vbuf(bslot), 6u); s.set_bytes(&mp, sizeof(mp), 7u);
      s.dispatch_indirect(mk_vbuf(bind, 16u), MTLSizeMake(128u, 1u, 1u));
      s.barrier();
    } else {
      s.set_pipeline(psos.moe_bucket_slots);
      s.set_buffer(mk_vbuf(bids), 0u); s.set_buffer(mk_vbuf(btd), 1u);
      s.set_buffer(mk_vbuf(bss), 2u); s.set_buffer(mk_vbuf(bind), 3u);
      s.set_bytes(&mp, sizeof(mp), 4u);
      s.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
      s.barrier();
      s.set_pipeline(tp1.moe_w1_grp);
      s.set_buffer(mk_vbuf(bx), 0u); s.set_buffer(mk_vbuf(btd), 1u);
      s.set_buffer(mk_vbuf(bss), 2u); s.set_buffer(mk_vbuf(beptrs), 3u);
      s.set_buffer(mk_vbuf(bmid), 4u); s.set_bytes(&mp, sizeof(mp), 5u);
      s.dispatch_indirect(mk_vbuf(bind), MTLSizeMake(128u, 1u, 1u));
      s.barrier();
      s.set_pipeline(tp2.moe_w2_grp);
      s.set_buffer(mk_vbuf(bmid), 0u); s.set_buffer(mk_vbuf(bwts), 1u);
      s.set_buffer(mk_vbuf(btd), 2u); s.set_buffer(mk_vbuf(bss), 3u);
      s.set_buffer(mk_vbuf(beptrs), 4u); s.set_buffer(mk_vbuf(bslot), 5u);
      s.set_bytes(&mp, sizeof(mp), 6u);
      s.dispatch_indirect(mk_vbuf(bind, 16u), MTLSizeMake(128u, 1u, 1u));
      s.barrier();
    }
    s.set_pipeline(psos.moe_w2_reduce);
    s.set_buffer(mk_vbuf(bslot), 0u);
    s.set_buffer(mk_vbuf(bout), 1u);
    s.set_bytes(&mp, sizeof(mp), 2u);
    s.dispatch(MTLSizeMake((latent_dim + 255u) / 256u, t, 1u), MTLSizeMake(256u, 1u, 1u));
    s.commit_and_wait();
    std::memcpy(out_bf16.data(), bout.contents, std::size_t(t) * latent_dim * 2u);

    if (t >= 16u) {
      verify_ggml_moe_nax_compile_once(dev);
      if (ctx.caps().has_metal4_nax && tp1.moe_w1_grp_nax != nil && tp2.moe_w2_grp_nax != nil &&
          (latent_dim % 64u) == 0u && (inter_dim % 64u) == 0u) {
        id<MTLBuffer> bout_nax = [dev newBufferWithLength:std::size_t(t) * latent_dim * 2u
                                                  options:MTLResourceStorageModeShared];
        M5MoeParamsV mp_nax = mp;
        mp_nax.pad1 = 64u;
        OxilCommandStream sn(/*prefer_metal4=*/true, /*attach_weights=*/false);
        sn.begin();
#if OXIL_HAS_METAL4_SDK
        __attribute__((objc_precise_lifetime)) id<MTLResidencySet> nax_rset = nil;
        if (sn.using_metal4()) {
          if (@available(macOS 26.0, *)) {
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.initialCapacity = 16;
            NSError* rerr = nil;
            nax_rset = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (nax_rset) {
              for (id<MTLBuffer> b : {bx, bids, bwts, bw1, bw2, beptrs, bmid, bslot, bout_nax, btd, bss, bind}) {
                if (b) [nax_rset addAllocation:b];
              }
              sn.add_internal_residency(nax_rset);
              [nax_rset commit];
              sn.use_residency_set(nax_rset);
            }
          }
        }
#endif
        sn.use_resources({bw1, bw2}, MTLResourceUsageRead);
        sn.set_pipeline(psos.moe_bucket_slots);
        sn.set_buffer(mk_vbuf(bids), 0u); sn.set_buffer(mk_vbuf(btd), 1u);
        sn.set_buffer(mk_vbuf(bss), 2u); sn.set_buffer(mk_vbuf(bind), 3u);
        sn.set_bytes(&mp_nax, sizeof(mp_nax), 4u);
        sn.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
        sn.barrier();
        sn.set_pipeline(tp1.moe_w1_grp_nax);
        sn.set_buffer(mk_vbuf(bx), 0u); sn.set_buffer(mk_vbuf(btd), 1u);
        sn.set_buffer(mk_vbuf(bss), 2u); sn.set_buffer(mk_vbuf(beptrs), 3u);
        sn.set_buffer(mk_vbuf(bmid), 4u); sn.set_bytes(&mp_nax, sizeof(mp_nax), 5u);
        sn.dispatch_indirect(mk_vbuf(bind), MTLSizeMake(128u, 1u, 1u));
        sn.barrier();
        sn.set_pipeline(tp2.moe_w2_grp_nax);
        sn.set_buffer(mk_vbuf(bmid), 0u); sn.set_buffer(mk_vbuf(bwts), 1u);
        sn.set_buffer(mk_vbuf(btd), 2u); sn.set_buffer(mk_vbuf(bss), 3u);
        sn.set_buffer(mk_vbuf(beptrs), 4u); sn.set_buffer(mk_vbuf(bslot), 5u);
        sn.set_bytes(&mp_nax, sizeof(mp_nax), 6u);
        sn.dispatch_indirect(mk_vbuf(bind, 16u), MTLSizeMake(128u, 1u, 1u));
        sn.barrier();
        sn.set_pipeline(psos.moe_w2_reduce);
        sn.set_buffer(mk_vbuf(bslot), 0u);
        sn.set_buffer(mk_vbuf(bout_nax), 1u);
        sn.set_bytes(&mp_nax, sizeof(mp_nax), 2u);
        sn.dispatch(MTLSizeMake((latent_dim + 255u) / 256u, t, 1u), MTLSizeMake(256u, 1u, 1u));
        sn.commit_and_wait();
        const auto* ref = static_cast<const std::uint16_t*>(bout.contents);
        const auto* got = static_cast<const std::uint16_t*>(bout_nax.contents);
        double dot_v = 0.0, na = 0.0, nb_v = 0.0;
        const std::size_t n_el = std::size_t(t) * latent_dim;
        for (std::size_t i = 0u; i < n_el; ++i) {
          std::uint32_t ua = std::uint32_t(ref[i]) << 16u;
          std::uint32_t ub = std::uint32_t(got[i]) << 16u;
          float fa = 0.0f, fb = 0.0f;
          std::memcpy(&fa, &ua, 4u);
          std::memcpy(&fb, &ub, 4u);
          dot_v += double(fa) * double(fb);
          na += double(fa) * double(fa);
          nb_v += double(fb) * double(fb);
        }
        const double cos = dot_v / std::max(std::sqrt(na * nb_v), 1e-12);
        if (!(cos > 0.999)) {
          throw std::runtime_error(
              "oxil-metal ggml NAX MoE parity mismatch: cosine=" + std::to_string(cos));
        }
      }
    }
  }
}

}  // namespace oxil::metal
