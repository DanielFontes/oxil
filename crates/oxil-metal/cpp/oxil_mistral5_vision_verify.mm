#import "oxil_mistral5_vision.hpp"
#import "oxil_mistral5_vision_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace oxil::metal {

namespace {

inline BufRef mk_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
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

}  // namespace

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
    const std::uint32_t test_ts[2] = {16u, 64u};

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
      const float metric = (raw_rel_l2 > 0.04f) ? raw_rel_l2 : deq_rel_l2;
      max_rel_l2 = std::max(max_rel_l2, metric);
    }
    return max_rel_l2;
  }
}

}  // namespace oxil::metal
