#include "oxil_arena.hpp"
#include "oxil_attn_nax.hpp"
#include "oxil_mistral5.hpp"
#include "oxil_mistral5_runtime.hpp"
#include "oxil_nax_reg.hpp"
#include "oxil_qgemm.hpp"
#include "oxil_qwen4_prefill.hpp"

#include "shaders/mistral5_affine_linear.hpp"
#include "shaders/mistral5_fitq_nax.hpp"
#include "shaders/mistral5_nax.hpp"
#include "shaders/qgemm_m4_direct.hpp"
#include "shaders/qgemm_m4_nax.hpp"
#include "shaders/qgemm_m4_nax_ext.hpp"
#include "shaders/qwen4_moe_nax.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

inline BufRef mk_buf_v21(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

inline std::uint16_t f32_to_bf16_v21(float v) noexcept {
  std::uint32_t u = 0u;
  std::memcpy(&u, &v, 4u);
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

inline float bf16_to_f32_v21(std::uint16_t h) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
  float v = 0.0f;
  std::memcpy(&v, &u, 4u);
  return v;
}

inline std::uint16_t f32_to_f16_v21(float f) noexcept {
  __fp16 h = static_cast<__fp16>(f);
  std::uint16_t bits = 0u;
  std::memcpy(&bits, &h, 2u);
  return bits;
}

inline float f16_to_f32_v21(std::uint16_t bits) noexcept {
  __fp16 h = 0;
  std::memcpy(&h, &bits, 2u);
  return static_cast<float>(h);
}

struct RngV21 {
  std::uint64_t s = 0x021A5E7C31415926ULL;
  std::uint64_t next() noexcept {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s;
  }
  float next_f() noexcept {
    return (static_cast<float>((next() >> 40) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f;
  }
  std::uint8_t next_u8() noexcept { return static_cast<std::uint8_t>(next() >> 56); }
};

void compile_and_check_v21(
    id<MTLDevice> dev, const std::string& src, const char* tag, std::uint32_t lv,
    const std::vector<const char*>& fns) {
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  if (lv >= 40u) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.2, *)) {
      opts.languageVersion = static_cast<MTLLanguageVersion>(4 << 16);
    } else {
      return;
    }
#else
    return;
#endif
  } else {
    opts.languageVersion = static_cast<MTLLanguageVersion>((3 << 16) + (lv >= 32u ? 2 : 1));
  }
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
#endif
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                         options:opts
                                           error:&err];
  if (!lib) {
    std::string msg = err ? std::string(err.localizedDescription.UTF8String) : "unknown";
    throw std::runtime_error(std::string("v0.2.1 MSL compile failed (") + tag + "): " + msg);
  }
  for (const char* fn : fns) {
    if (![lib newFunctionWithName:[NSString stringWithUTF8String:fn]]) {
      throw std::runtime_error(std::string("v0.2.1 missing MSL function ") + fn + " in " + tag);
    }
  }
}

void verify_m5_nax_compile(id<MTLDevice> dev) {
  compile_and_check_v21(dev, kNaxProbeSource, "oxil_nax_probe_m4", 40u, {"oxil_nax_probe"});
  compile_and_check_v21(
      dev, kMistral5NaxSource, "mistral5_nax_m4", 40u,
      {"oxil_m5_bf16_gemm_nax", "oxil_m5_bf16_gemm_m8_nax", "oxil_m5_bf16_gemm_tn128_nax",
       "oxil_m5_fp8_gemm_nax", "oxil_m5_fp8_gemm_m8_nax", "oxil_m5_fp8_gemm_tn128_nax",
       "oxil_m5_q8_gemm_nax", "oxil_m5_q8_gemm_m8_nax", "oxil_m5_q8_gemm_tn128_nax",
       "oxil_m5_q4_gemm_nax", "oxil_m5_q4_gemm_m8_nax", "oxil_m5_q4_gemm_tn128_nax",
       "oxil_m5_moe_w1_mxfp4_grp_nax", "oxil_m5_moe_w2_mxfp4_grp_nax",
       "oxil_m5_moe_w1_q3_grp_nax", "oxil_m5_moe_w2_q3_grp_nax"});
  compile_and_check_v21(
      dev, build_mistral5_fitq_nax_source(false, 1), "mistral5_fitq_nax_c1", 40u,
      {"oxil_m5_fitq_moe_w1_nax", "oxil_m5_fitq_moe_w2_nax"});
  compile_and_check_v21(
      dev, build_mistral5_fitq_nax_source(true, 0), "mistral5_fitq_nax_mix", 40u,
      {"oxil_m5_fitq_moe_w1_nax", "oxil_m5_fitq_moe_w2_nax"});
  compile_and_check_v21(
      dev, kQgemmM4NaxSource, "qgemm_m4_nax", 40u,
      {"oxil_qgemm_q4_nax_m4_l64", "oxil_qgemm_q8_nax_m4_l64", "oxil_dense_bf16_nax_m4_l64"});
  compile_and_check_v21(
      dev, kQgemmM4NaxExtSource, "qgemm_m4_nax_ext", 40u,
      {"oxil_quantize_x_i8_blk64",
       "oxil_qgemm_q4_nax_m4_l64_tn128", "oxil_qgemm_q8_nax_m4_l64_tn128",
       "oxil_qgemm_q4_nax_m4_tn32_l16", "oxil_qgemm_q4_nax_m4_tn32_l64",
       "oxil_qgemm_q4_nax_m4_swiglu_l16", "oxil_qgemm_q4_nax_m4_swiglu_l64",
       "oxil_qgemm_q4_a8_nax_m4_l64", "oxil_qgemm_q6_a8_nax_m4_l64", "oxil_qgemm_q8_a8_nax_m4_l64"});
  compile_and_check_v21(
      dev, build_qgemm_row_sums_source(64u, false), "qgemm_m4_row_sums", 40u,
      {"oxil_qgemm_row_sums"});
  for (unsigned bits : {4u, 8u}) {
    if (bits == 4u) {
      // `uint4b_format` packed tensors were introduced in macOS 26.4; older macOS 26.2/26.3
      // hosts gracefully disable `has_direct_qgemm` via `probe_direct_qgemm()`.
      if (!@available(macOS 26.4, *)) continue;
    }
    for (bool am : {false, true}) {
      DirectConfig dc{};
      dc.bits = bits; dc.gs = 64u; dc.tm = 16u; dc.tn = 64u; dc.argmax = am; dc.tg_slots = true;
      const std::string tag = "qgemm_m4_direct_b" + std::to_string(bits) + (am ? "_am" : "");
      compile_and_check_v21(dev, build_qgemm_direct_source(dc), tag.c_str(), 40u, {"oxil_qgemm_direct"});
    }
  }
}

void verify_q4_moe_nax_compile(id<MTLDevice> dev) {
  const int pairs[5][2] = {{4, 4}, {4, 8}, {6, 6}, {8, 8}, {0, 4}};
  for (bool f16 : {false, true}) {
    for (const auto& pr : pairs) {
      const std::string tag = std::string("q4_moe_nax_") + (f16 ? "f16_" : "bf16_")
          + std::to_string(pr[0]) + "_" + std::to_string(pr[1]);
      compile_and_check_v21(
          dev, build_qwen4_moe_nax_source(f16, pr[0], 64, pr[1], 64), tag.c_str(), 40u,
          {"oxil_q4_moe_gu_big_nax", "oxil_q4_moe_gu_big16_nax",
           "oxil_q4_moe_down_big_nax", "oxil_q4_moe_down_big16_nax"});
    }
  }
}

void verify_qmv_m2_parity(id<MTLDevice> dev) {
  auto& ctx = OxilContext::instance();
  const bool prefer_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
  OxilArena arena(dev, 1ULL << 20, 1ULL << 20);
  RngV21 rng;
  constexpr std::uint32_t M = 2u, N = 136u, K = 256u, W_ROWS = 200u;

  struct CaseCfg { std::uint32_t bits, gs, prefix_rows, tail_start; bool is_f16; };
  const CaseCfg cases[] = {
      {2u, 64u, 0u, 0u, false}, {3u, 64u, 0u, 0u, false},
      {4u, 32u, 0u, 0u, false}, {4u, 64u, 0u, 0u, false}, {4u, 128u, 0u, 0u, false},
      {4u, 64u, 32u, 64u, false}, {4u, 64u, 0u, 0u, true},
      {6u, 64u, 0u, 0u, false}, {8u, 64u, 0u, 0u, false}, {8u, 64u, 0u, 0u, true},
  };

  for (const CaseCfg& c : cases) {
    const std::size_t row_bytes = std::size_t(K) * c.bits / 8u;
    const std::size_t ng = std::size_t(K / c.gs);
    id<MTLBuffer> x_buf = [dev newBufferWithLength:M * K * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> w_buf = [dev newBufferWithLength:W_ROWS * row_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> s_buf = [dev newBufferWithLength:W_ROWS * ng * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_buf = [dev newBufferWithLength:W_ROWS * ng * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> y_buf = [dev newBufferWithLength:M * N * 2u options:MTLResourceStorageModeShared];
    auto* xp = static_cast<std::uint16_t*>(x_buf.contents);
    auto* wp = static_cast<std::uint8_t*>(w_buf.contents);
    auto* sp = static_cast<std::uint16_t*>(s_buf.contents);
    auto* bp = static_cast<std::uint16_t*>(b_buf.contents);
    std::memset(wp, 0, W_ROWS * row_bytes);
    for (std::size_t i = 0u; i < M * K; ++i) {
      const float v = rng.next_f() * 0.5f;
      xp[i] = c.is_f16 ? f32_to_f16_v21(v) : f32_to_bf16_v21(v);
    }
    const std::uint32_t mask = (1u << c.bits) - 1u;
    const float sc_base = 0.25f / float(mask);
    std::vector<std::uint8_t> qvals(W_ROWS * K, 0u);
    for (std::uint32_t r = 0u; r < W_ROWS; ++r) {
      std::uint8_t* rp = wp + std::size_t(r) * row_bytes;
      for (std::uint32_t k = 0u; k < K; ++k) {
        const std::uint32_t q = rng.next_u8() & mask;
        qvals[std::size_t(r) * K + k] = static_cast<std::uint8_t>(q);
        const std::uint32_t bit = k * c.bits;
        const std::uint32_t bi = bit >> 3u, sh = bit & 7u;
        rp[bi] |= static_cast<std::uint8_t>(q << sh);
        if (sh + c.bits > 8u) rp[bi + 1u] |= static_cast<std::uint8_t>(q >> (8u - sh));
      }
      for (std::size_t g = 0u; g < ng; ++g) {
        const float sv = (0.3f + std::fabs(rng.next_f())) * sc_base;
        const float bv = rng.next_f() * 0.1f;
        sp[r * ng + g] = c.is_f16 ? f32_to_f16_v21(sv) : f32_to_bf16_v21(sv);
        bp[r * ng + g] = c.is_f16 ? f32_to_f16_v21(bv) : f32_to_bf16_v21(bv);
      }
    }

    arena.reset_scratch();
    const BufRef argmax_out = arena.shared_ref(0u, M * 4u);
    OxilCommandStream stream(prefer_m4, false);
    stream.begin();
#if OXIL_HAS_METAL32_SDK
    id<MTLResidencySet> rset = nil;
    if (@available(macOS 15.0, *)) {
      if (ctx.caps().has_residency_set) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = 16;
        NSError* rerr = nil;
        rset = [dev newResidencySetWithDescriptor:desc error:&rerr];
        if (rset) {
          id<MTLBuffer> all[] = {x_buf, w_buf, s_buf, b_buf, y_buf, arena.private_buf(), arena.shared_buf()};
          for (id<MTLBuffer> b : all) [rset addAllocation:b];
          stream.add_internal_residency(rset);
          [rset commit];
          stream.use_residency_set(rset);
        }
      }
    }
#endif
    const std::uint32_t flags = c.is_f16 ? 7u : 0u;
    encode_qgemm_auto(
        stream, arena, mk_buf_v21(x_buf), mk_buf_v21(w_buf), mk_buf_v21(s_buf), mk_buf_v21(b_buf),
        mk_buf_v21(y_buf), M, N, K, c.bits, c.gs, c.prefix_rows, c.tail_start, nullptr, nullptr, flags);
    if (c.prefix_rows == 0u) {
      stream.barrier();
      encode_lm_head_argmax(
          stream, arena, mk_buf_v21(x_buf), mk_buf_v21(w_buf), mk_buf_v21(s_buf), mk_buf_v21(b_buf),
          M, N, K, c.bits, c.gs, argmax_out, flags);
    }
    stream.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      if (rset) { [rset removeAllAllocations]; [rset commit]; }
    }
#endif
    const auto* yp = static_cast<const std::uint16_t*>(y_buf.contents);
    const auto* aop = static_cast<const std::uint32_t*>(arena.shared_ptr(0u));
    float max_abs = 0.0f;
    for (std::uint32_t m = 0u; m < M; ++m) {
      float best_v = -1e38f;
      std::uint32_t best_i = 0u;
      for (std::uint32_t r = 0u; r < N; ++r) {
        const std::uint32_t sr = (c.prefix_rows == 0u || r < c.prefix_rows) ? r : (c.tail_start + (r - c.prefix_rows));
        double acc = 0.0;
        for (std::uint32_t k = 0u; k < K; ++k) {
          const std::size_t g = k / c.gs;
          const float sc = c.is_f16 ? f16_to_f32_v21(sp[sr * ng + g]) : bf16_to_f32_v21(sp[sr * ng + g]);
          const float bi = c.is_f16 ? f16_to_f32_v21(bp[sr * ng + g]) : bf16_to_f32_v21(bp[sr * ng + g]);
          const float xv = c.is_f16 ? f16_to_f32_v21(xp[m * K + k]) : bf16_to_f32_v21(xp[m * K + k]);
          acc += double(xv) * (double(qvals[std::size_t(sr) * K + k]) * double(sc) + double(bi));
        }
        const float ref = static_cast<float>(acc);
        const float got = c.is_f16 ? f16_to_f32_v21(yp[m * N + r]) : bf16_to_f32_v21(yp[m * N + r]);
        max_abs = std::max(max_abs, std::fabs(got - ref));
        if (ref > best_v) { best_v = ref; best_i = r; }
      }
      if (c.prefix_rows == 0u && aop[m] != best_i) {
        throw std::runtime_error(
            "v0.2.1 qmv_m2 lm_head_argmax mismatch: bits=" + std::to_string(c.bits) +
            " m=" + std::to_string(m) + " got=" + std::to_string(aop[m]) +
            " expected=" + std::to_string(best_i));
      }
    }
    if (!(max_abs < 3e-2f)) {
      throw std::runtime_error(
          "v0.2.1 qmv_m2 parity failed: bits=" + std::to_string(c.bits) +
          " gs=" + std::to_string(c.gs) + " f16=" + std::to_string(int(c.is_f16)) +
          " max_abs=" + std::to_string(max_abs));
    }
  }
}

void verify_m5_affine_parity(id<MTLDevice> dev) {
  const auto& psos = mistral5_psos();
  if (!psos.q8_gemv || !psos.q8_gemv_t4 || !psos.q8_gemm_m8 || !psos.q8_gemm_mma ||
      !psos.q8_lm_head_argmax || !psos.q4_gemv || !psos.q4_gemv_t4 ||
      !psos.q4_gemm_m8 || !psos.q4_gemm_mma || !psos.q4_lm_head_argmax) {
    throw std::runtime_error("v0.2.1 missing Mistral 5 affine Q8/Q4 PSO");
  }
  auto& ctx = OxilContext::instance();
  const bool prefer_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
  RngV21 rng;
  constexpr std::uint32_t N = 136u, K = 256u;
  constexpr std::uint32_t NG = K / 64u;
  const std::uint32_t ts[5] = {1u, 3u, 8u, 32u, 73u};

  for (int bits : {8, 4}) {
    for (bool sb_f16 : {false, true}) {
      const std::size_t row_bytes = (bits == 8) ? K : (K / 2u);
      id<MTLBuffer> w_buf = [dev newBufferWithLength:N * row_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> s_buf = [dev newBufferWithLength:N * NG * 2u options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_buf = [dev newBufferWithLength:N * NG * 2u options:MTLResourceStorageModeShared];
      auto* wp = static_cast<std::uint8_t*>(w_buf.contents);
      auto* sp = static_cast<std::uint16_t*>(s_buf.contents);
      auto* bp = static_cast<std::uint16_t*>(b_buf.contents);
      for (std::size_t i = 0u; i < N * row_bytes; ++i) wp[i] = rng.next_u8();
      const float sc_scale = (bits == 8) ? 0.002f : 0.025f;
      for (std::size_t i = 0u; i < N * NG; ++i) {
        const float sv = (0.25f + std::fabs(rng.next_f())) * sc_scale;
        const float bv = rng.next_f() * 0.15f;
        sp[i] = sb_f16 ? f32_to_f16_v21(sv) : f32_to_bf16_v21(sv);
        bp[i] = sb_f16 ? f32_to_f16_v21(bv) : f32_to_bf16_v21(bv);
      }

      M5GpuLinear lin;
      lin.w_buf = w_buf;
      lin.s_buf = s_buf;
      lin.b_buf = b_buf;
      lin.out_dim = N;
      lin.in_dim = K;
      lin.format = (bits == 8) ? 2u : 3u;
      lin.sb_is_f16 = sb_f16;

      for (std::uint32_t T : ts) {
        id<MTLBuffer> x_buf = [dev newBufferWithLength:T * K * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> y_buf = [dev newBufferWithLength:T * N * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> av_buf = [dev newBufferWithLength:4u * 256u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> ai_buf = [dev newBufferWithLength:4u * 256u * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> ao_buf = [dev newBufferWithLength:4u * 4u options:MTLResourceStorageModeShared];
        auto* xp = static_cast<std::uint16_t*>(x_buf.contents);
        for (std::size_t i = 0u; i < std::size_t(T) * K; ++i) {
          xp[i] = f32_to_bf16_v21(rng.next_f() * 0.6f);
        }

        OxilCommandStream stream(prefer_m4, false);
        stream.begin();
#if OXIL_HAS_METAL32_SDK
        id<MTLResidencySet> rset = nil;
        if (@available(macOS 15.0, *)) {
          if (ctx.caps().has_residency_set) {
            MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
            desc.initialCapacity = 16;
            NSError* rerr = nil;
            rset = [dev newResidencySetWithDescriptor:desc error:&rerr];
            if (rset) {
              id<MTLBuffer> all[] = {x_buf, w_buf, s_buf, b_buf, y_buf, av_buf, ai_buf, ao_buf};
              for (id<MTLBuffer> b : all) [rset addAllocation:b];
              stream.add_internal_residency(rset);
              [rset commit];
              stream.use_residency_set(rset);
            }
          }
        }
#endif
        m5_encode_linear(stream, psos, x_buf, 0u, lin, y_buf, 0u, T, false, true, 16.0f);
        if (T <= 4u) {
          stream.barrier();
          m5_encode_lm_head_argmax(stream, psos, x_buf, 0u, lin, av_buf, ai_buf, ao_buf, 0u, T, N);
        }
        stream.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
        if (@available(macOS 15.0, *)) {
          if (rset) { [rset removeAllAllocations]; [rset commit]; }
        }
#endif
        const auto* yp = static_cast<const float*>(y_buf.contents);
        const auto* aop = static_cast<const std::uint32_t*>(ao_buf.contents);
        float max_abs = 0.0f;
        for (std::uint32_t t = 0u; t < T; ++t) {
          float best_v = -1e38f;
          std::uint32_t best_i = 0u;
          for (std::uint32_t r = 0u; r < N; ++r) {
            double acc = 0.0;
            const std::uint8_t* wr = wp + std::size_t(r) * row_bytes;
            for (std::uint32_t k = 0u; k < K; ++k) {
              const std::uint32_t g = k >> 6u;
              const float sc = sb_f16 ? f16_to_f32_v21(sp[r * NG + g]) : bf16_to_f32_v21(sp[r * NG + g]);
              const float bi = sb_f16 ? f16_to_f32_v21(bp[r * NG + g]) : bf16_to_f32_v21(bp[r * NG + g]);
              const std::uint32_t q =
                  (bits == 8) ? std::uint32_t(wr[k])
                              : ((std::uint32_t(wr[k >> 1u]) >> ((k & 1u) << 2u)) & 0xFu);
              const double wv = double(q) * double(sc) + double(bi);
              acc += double(bf16_to_f32_v21(xp[t * K + k])) * wv;
            }
            const float ref = static_cast<float>(acc);
            const float got = yp[t * N + r];
            max_abs = std::max(max_abs, std::fabs(got - ref));
            if (ref > best_v) { best_v = ref; best_i = r; }
          }
          if (T <= 4u && aop[t] != best_i) {
            throw std::runtime_error(
                "v0.2.1 affine lm_head_argmax mismatch: bits=" + std::to_string(bits) +
                " T=" + std::to_string(T) + " got=" + std::to_string(aop[t]) +
                " expected=" + std::to_string(best_i));
          }
        }
        if (!(max_abs < 2e-2f)) {
          throw std::runtime_error(
              "v0.2.1 affine linear parity failed: bits=" + std::to_string(bits) +
              " f16=" + std::to_string(int(sb_f16)) + " T=" + std::to_string(T) +
              " max_abs=" + std::to_string(max_abs));
        }
      }

      // Also verify `oxil_m5_quant_lm_head_q3` handles Affine Q8 & Q4 cleanly.
      const std::size_t n_halves = K / 32u;
      id<MTLBuffer> wq = [dev newBufferWithLength:N * n_halves * 3u * 4u options:MTLResourceStorageModeShared];
      id<MTLBuffer> ws = [dev newBufferWithLength:N * NG * 2u options:MTLResourceStorageModeShared];
      id<MTLBuffer> wb = [dev newBufferWithLength:N * NG * 2u options:MTLResourceStorageModeShared];
      OxilCommandStream stream(prefer_m4, false);
      stream.begin();
#if OXIL_HAS_METAL32_SDK
      id<MTLResidencySet> rset = nil;
      if (@available(macOS 15.0, *)) {
        if (ctx.caps().has_residency_set) {
          MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
          desc.initialCapacity = 16;
          NSError* rerr = nil;
          rset = [dev newResidencySetWithDescriptor:desc error:&rerr];
          if (rset) {
            id<MTLBuffer> all[] = {w_buf, s_buf, b_buf, wq, ws, wb};
            for (id<MTLBuffer> b : all) [rset addAllocation:b];
            stream.add_internal_residency(rset);
            [rset commit];
            stream.use_residency_set(rset);
          }
        }
      }
#endif
      struct QpHost { std::uint32_t V, K, fmt, sb_is_f16; };
      const QpHost qp{N, K, std::uint32_t(lin.format), sb_f16 ? 1u : 0u};
      stream.set_pipeline(psos.quant_lm_head_q3);
      stream.set_buffer(mk_buf_v21(w_buf), 0u);
      stream.set_buffer(mk_buf_v21(s_buf), 1u);
      stream.set_buffer(mk_buf_v21(wq), 2u);
      stream.set_buffer(mk_buf_v21(ws), 3u);
      stream.set_buffer(mk_buf_v21(wb), 4u);
      stream.set_bytes(&qp, sizeof(qp), 5u);
      stream.set_buffer(mk_buf_v21(b_buf), 6u);
      stream.dispatch(MTLSizeMake((N + 3u) / 4u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
      stream.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
      if (@available(macOS 15.0, *)) {
        if (rset) { [rset removeAllAllocations]; [rset commit]; }
      }
#endif
      const auto* q3s = static_cast<const std::uint16_t*>(ws.contents);
      const auto* q3b = static_cast<const std::uint16_t*>(wb.contents);
      for (std::size_t i = 0u; i < N * NG; ++i) {
        if (!std::isfinite(bf16_to_f32_v21(q3s[i])) || !std::isfinite(bf16_to_f32_v21(q3b[i]))) {
          throw std::runtime_error("v0.2.1 quant_lm_head_q3 produced non-finite scale/bias");
        }
      }
    }
  }

  // Also verify BF16 (`format=0`) & FP8 E4M3+UE8M0 (`format=1`) `gemv_t4` (multi-1024-chunk SRAM)
  // + `BM=64, BN=64, BK=32` 4x4 L2-swizzled `gemm_mma` + `fp8_lm_head_argmax`!
  constexpr std::uint32_t FK = 1088u;  // 1024 + 64 tail -> exercises 2 SRAM chunks & partial tail!
  constexpr std::uint32_t FNB = FK / 32u;
  auto decode_fp8_cpu = [](std::uint8_t b) -> float {
    const std::uint32_t u = b;
    const std::uint32_t s = (u & 0x80u) << 24u;
    const std::uint32_t em = u & 0x7Fu;
    if (em == 0x7Fu) return 0.0f;
    if (em < 8u) {
      float f = float(em) * (1.0f / 512.0f);
      std::uint32_t bits = 0u;
      std::memcpy(&bits, &f, 4u);
      bits |= s;
      std::memcpy(&f, &bits, 4u);
      return f;
    }
    const std::uint32_t bits = s | ((em + 960u) << 20u);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
  };
  auto decode_ue8m0_cpu = [](std::uint8_t e) -> float {
    if (e == 0u || e == 255u) return 0.0f;
    const std::uint32_t bits = std::uint32_t(e) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
  };
  for (std::uint8_t fmt : {std::uint8_t(0), std::uint8_t(1)}) {
    const std::size_t w_bytes = (fmt == 0u) ? (N * FK * 2u) : (N * FK);
    id<MTLBuffer> fw_buf = [dev newBufferWithLength:w_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> fs_buf = (fmt == 1u)
        ? [dev newBufferWithLength:N * FNB options:MTLResourceStorageModeShared]
        : nil;
    if (fmt == 0u) {
      auto* wp0 = static_cast<std::uint16_t*>(fw_buf.contents);
      for (std::size_t i = 0u; i < N * FK; ++i) wp0[i] = f32_to_bf16_v21(rng.next_f() * 0.25f);
    } else {
      auto* wp1 = static_cast<std::uint8_t*>(fw_buf.contents);
      auto* sp1 = static_cast<std::uint8_t*>(fs_buf.contents);
      for (std::size_t i = 0u; i < N * FK; ++i) wp1[i] = rng.next_u8();
      for (std::size_t i = 0u; i < N * FNB; ++i) sp1[i] = static_cast<std::uint8_t>(120u + (rng.next_u8() & 7u));
    }
    M5GpuLinear flin;
    flin.w_buf = fw_buf;
    flin.s_buf = fs_buf;
    flin.out_dim = N;
    flin.in_dim = FK;
    flin.format = fmt;
    for (std::uint32_t T : {1u, 4u, 73u}) {
      id<MTLBuffer> x_buf = [dev newBufferWithLength:T * FK * 2u options:MTLResourceStorageModeShared];
      id<MTLBuffer> y_buf = [dev newBufferWithLength:T * N * 4u options:MTLResourceStorageModeShared];
      id<MTLBuffer> av_buf = [dev newBufferWithLength:4u * 256u * 4u options:MTLResourceStorageModeShared];
      id<MTLBuffer> ai_buf = [dev newBufferWithLength:4u * 256u * 4u options:MTLResourceStorageModeShared];
      id<MTLBuffer> ao_buf = [dev newBufferWithLength:4u * 4u options:MTLResourceStorageModeShared];
      auto* xp = static_cast<std::uint16_t*>(x_buf.contents);
      for (std::size_t i = 0u; i < std::size_t(T) * FK; ++i) xp[i] = f32_to_bf16_v21(rng.next_f() * 0.4f);

      OxilCommandStream stream(prefer_m4, false);
      stream.begin();
#if OXIL_HAS_METAL32_SDK
      id<MTLResidencySet> rset = nil;
      if (@available(macOS 15.0, *)) {
        if (ctx.caps().has_residency_set) {
          MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
          desc.initialCapacity = 16;
          NSError* rerr = nil;
          rset = [dev newResidencySetWithDescriptor:desc error:&rerr];
          if (rset) {
            id<MTLBuffer> all[] = {x_buf, fw_buf, y_buf, av_buf, ai_buf, ao_buf};
            for (id<MTLBuffer> b : all) [rset addAllocation:b];
            if (fs_buf) [rset addAllocation:fs_buf];
            stream.add_internal_residency(rset);
            [rset commit];
            stream.use_residency_set(rset);
          }
        }
      }
#endif
      m5_encode_linear(stream, psos, x_buf, 0u, flin, y_buf, 0u, T, false, true, 16.0f);
      if (T <= 4u) {
        stream.barrier();
        m5_encode_lm_head_argmax(stream, psos, x_buf, 0u, flin, av_buf, ai_buf, ao_buf, 0u, T, N);
      }
      stream.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
      if (@available(macOS 15.0, *)) {
        if (rset) { [rset removeAllAllocations]; [rset commit]; }
      }
#endif
      const auto* yp = static_cast<const float*>(y_buf.contents);
      const auto* aop = static_cast<const std::uint32_t*>(ao_buf.contents);
      float max_abs = 0.0f;
      for (std::uint32_t t = 0u; t < T; ++t) {
        float best_v = -1e38f;
        std::uint32_t best_i = 0u;
        for (std::uint32_t r = 0u; r < N; ++r) {
          double acc = 0.0;
          if (fmt == 0u) {
            const auto* wr = static_cast<const std::uint16_t*>(fw_buf.contents) + std::size_t(r) * FK;
            for (std::uint32_t k = 0u; k < FK; ++k) {
              acc += double(bf16_to_f32_v21(xp[t * FK + k])) * double(bf16_to_f32_v21(wr[k]));
            }
          } else {
            const auto* wr = static_cast<const std::uint8_t*>(fw_buf.contents) + std::size_t(r) * FK;
            const auto* sr = static_cast<const std::uint8_t*>(fs_buf.contents) + std::size_t(r) * FNB;
            for (std::uint32_t k = 0u; k < FK; ++k) {
              acc += double(bf16_to_f32_v21(xp[t * FK + k])) *
                     (double(decode_fp8_cpu(wr[k])) * double(decode_ue8m0_cpu(sr[k >> 5u])));
            }
          }
          const float ref = static_cast<float>(acc);
          max_abs = std::max(max_abs, std::fabs(yp[t * N + r] - ref));
          if (ref > best_v) { best_v = ref; best_i = r; }
        }
        if (T <= 4u && aop[t] != best_i) {
          throw std::runtime_error(
              "v0.2.2 fp8/bf16 lm_head_argmax mismatch: fmt=" + std::to_string(int(fmt)) +
              " T=" + std::to_string(T) + " got=" + std::to_string(aop[t]) +
              " expected=" + std::to_string(best_i));
        }
      }
      if (!(max_abs < 3e-2f)) {
        throw std::runtime_error(
            "v0.2.2 fp8/bf16 linear parity failed: fmt=" + std::to_string(int(fmt)) +
            " T=" + std::to_string(T) + " max_abs=" + std::to_string(max_abs));
      }
    }
  }
}

void verify_v024_qgemm_parity(id<MTLDevice> dev) {
  auto& ctx = OxilContext::instance();
  const bool prefer_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
  OxilArena arena(dev, 4ULL << 20, 1ULL << 20);
  RngV21 rng;
  constexpr std::uint32_t N = 256u, K = 256u;
  struct SwCfg { std::uint32_t M, bits, gs; bool is_f16, gelu; };
  const SwCfg cases[] = {
      {16u, 4u, 64u, false, false}, {16u, 4u, 128u, false, true}, {16u, 4u, 256u, false, false},
      {16u, 4u, 64u, true, false}, {32u, 4u, 64u, false, false}, {32u, 8u, 64u, false, true},
  };
  for (const SwCfg& c : cases) {
    const std::size_t rb = std::size_t(K) * c.bits / 8u, ng = std::size_t(K / c.gs);
    id<MTLBuffer> xb = [dev newBufferWithLength:c.M * K * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> wgb = [dev newBufferWithLength:N * rb options:MTLResourceStorageModeShared];
    id<MTLBuffer> sgb = [dev newBufferWithLength:N * ng * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bgb = [dev newBufferWithLength:N * ng * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> wub = [dev newBufferWithLength:N * rb options:MTLResourceStorageModeShared];
    id<MTLBuffer> sub = [dev newBufferWithLength:N * ng * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bub = [dev newBufferWithLength:N * ng * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> y1 = [dev newBufferWithLength:c.M * N * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> y2 = [dev newBufferWithLength:c.M * N * 2u options:MTLResourceStorageModeShared];
    auto fill_q = [&](id<MTLBuffer> wb, id<MTLBuffer> sb, id<MTLBuffer> bb, std::vector<std::uint8_t>& qv) {
      auto* wp = static_cast<std::uint8_t*>(wb.contents);
      auto* sp = static_cast<std::uint16_t*>(sb.contents);
      auto* bp = static_cast<std::uint16_t*>(bb.contents);
      std::memset(wp, 0, N * rb);
      const std::uint32_t mask = (1u << c.bits) - 1u;
      const float sc_b = 0.2f / float(mask);
      qv.assign(N * K, 0u);
      for (std::uint32_t r = 0u; r < N; ++r) {
        std::uint8_t* rp = wp + std::size_t(r) * rb;
        for (std::uint32_t k = 0u; k < K; ++k) {
          const std::uint32_t q = rng.next_u8() & mask;
          qv[std::size_t(r) * K + k] = static_cast<std::uint8_t>(q);
          const std::uint32_t bit = k * c.bits, bi = bit >> 3u, sh = bit & 7u;
          rp[bi] |= static_cast<std::uint8_t>(q << sh);
          if (sh + c.bits > 8u) rp[bi + 1u] |= static_cast<std::uint8_t>(q >> (8u - sh));
        }
        for (std::size_t g = 0u; g < ng; ++g) {
          const float sv = (0.3f + std::fabs(rng.next_f())) * sc_b, bv = rng.next_f() * 0.08f;
          sp[r * ng + g] = c.is_f16 ? f32_to_f16_v21(sv) : f32_to_bf16_v21(sv);
          bp[r * ng + g] = c.is_f16 ? f32_to_f16_v21(bv) : f32_to_bf16_v21(bv);
        }
      }
    };
    auto* xp = static_cast<std::uint16_t*>(xb.contents);
    for (std::size_t i = 0u; i < std::size_t(c.M) * K; ++i) {
      const float v = rng.next_f() * 0.45f;
      xp[i] = c.is_f16 ? f32_to_f16_v21(v) : f32_to_bf16_v21(v);
    }
    std::vector<std::uint8_t> qg, qu;
    fill_q(wgb, sgb, bgb, qg);
    fill_q(wub, sub, bub, qu);

    arena.reset_scratch();
    const BufRef am_out = arena.shared_ref(0u, c.M * 4u);
    OxilCommandStream stream(prefer_m4, false);
    stream.begin();
#if OXIL_HAS_METAL32_SDK
    id<MTLResidencySet> rset = nil;
    if (@available(macOS 15.0, *)) {
      if (ctx.caps().has_residency_set) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = 16;
        NSError* rerr = nil;
        rset = [dev newResidencySetWithDescriptor:desc error:&rerr];
        if (rset) {
          id<MTLBuffer> all[] = {xb, wgb, sgb, bgb, wub, sub, bub, y1, y2, arena.private_buf(), arena.shared_buf()};
          for (id<MTLBuffer> b : all) [rset addAllocation:b];
          stream.add_internal_residency(rset);
          [rset commit];
          stream.use_residency_set(rset);
        }
      }
    }
#endif
    const std::uint32_t flags = c.is_f16 ? 7u : 0u;
    encode_qgemm_auto(stream, arena, mk_buf_v21(xb), mk_buf_v21(wgb), mk_buf_v21(sgb), mk_buf_v21(bgb),
                      mk_buf_v21(y1), c.M, N, K, c.bits, c.gs, 0u, 0u, nullptr, nullptr, flags);
    stream.barrier();
    const bool sw_ok = encode_qgemm_swiglu_auto(
        stream, arena, mk_buf_v21(xb), mk_buf_v21(wgb), mk_buf_v21(sgb), mk_buf_v21(bgb),
        mk_buf_v21(wub), mk_buf_v21(sub), mk_buf_v21(bub), mk_buf_v21(y2),
        c.M, N, K, c.bits, c.gs, flags | (c.gelu ? 8u : 0u));
    if (c.M == 16u && !sw_ok) throw std::runtime_error("v0.2.4 encode_qgemm_swiglu_auto(M=16) returned false");
    stream.barrier();
    encode_lm_head_argmax(stream, arena, mk_buf_v21(xb), mk_buf_v21(wgb), mk_buf_v21(sgb), mk_buf_v21(bgb),
                          c.M, N, K, c.bits, c.gs, am_out, flags);
    stream.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) { if (rset) { [rset removeAllAllocations]; [rset commit]; } }
#endif
    const auto* y1p = static_cast<const std::uint16_t*>(y1.contents);
    const auto* y2p = static_cast<const std::uint16_t*>(y2.contents);
    const auto* aop = static_cast<const std::uint32_t*>(arena.shared_ptr(0u));
    const auto* sgp = static_cast<const std::uint16_t*>(sgb.contents);
    const auto* bgp = static_cast<const std::uint16_t*>(bgb.contents);
    const auto* sup = static_cast<const std::uint16_t*>(sub.contents);
    const auto* bup = static_cast<const std::uint16_t*>(bub.contents);
    float max_e1 = 0.0f, max_e2 = 0.0f;
    std::vector<float> ref_scores(N, 0.0f);
    for (std::uint32_t m = 0u; m < c.M; ++m) {
      float bv = -1e38f; std::uint32_t bi = 0u;
      for (std::uint32_t r = 0u; r < N; ++r) {
        double ag = 0.0, au = 0.0;
        for (std::uint32_t k = 0u; k < K; ++k) {
          const std::size_t g = k / c.gs;
          const float xv = c.is_f16 ? f16_to_f32_v21(xp[m * K + k]) : bf16_to_f32_v21(xp[m * K + k]);
          const float sgv = c.is_f16 ? f16_to_f32_v21(sgp[r * ng + g]) : bf16_to_f32_v21(sgp[r * ng + g]);
          const float bgv = c.is_f16 ? f16_to_f32_v21(bgp[r * ng + g]) : bf16_to_f32_v21(bgp[r * ng + g]);
          const float suv = c.is_f16 ? f16_to_f32_v21(sup[r * ng + g]) : bf16_to_f32_v21(sup[r * ng + g]);
          const float buv = c.is_f16 ? f16_to_f32_v21(bup[r * ng + g]) : bf16_to_f32_v21(bup[r * ng + g]);
          ag += double(xv) * (double(qg[std::size_t(r) * K + k]) * double(sgv) + double(bgv));
          au += double(xv) * (double(qu[std::size_t(r) * K + k]) * double(suv) + double(buv));
        }
        const float rg = float(ag), ru = float(au);
        ref_scores[r] = rg;
        const float g1 = c.is_f16 ? f16_to_f32_v21(y1p[m * N + r]) : bf16_to_f32_v21(y1p[m * N + r]);
        const float g2 = c.is_f16 ? f16_to_f32_v21(y2p[m * N + r]) : bf16_to_f32_v21(y2p[m * N + r]);
        const float act = c.gelu
            ? (0.5f * rg * (1.0f + std::tanh(0.7978845608f * (rg + 0.044715f * rg * rg * rg))))
            : (rg / (1.0f + std::exp(-rg)));
        max_e1 = std::max(max_e1, std::fabs(g1 - rg));
        if (sw_ok) max_e2 = std::max(max_e2, std::fabs(g2 - act * ru));
        if (rg > bv) { bv = rg; bi = r; }
      }
      const float got_v = (aop[m] < N) ? ref_scores[aop[m]] : -1e38f;
      if (aop[m] != bi && (bv - got_v) > 5e-3f * std::max(1.0f, std::fabs(bv))) {
        throw std::runtime_error("v0.2.4 lm_head_argmax m16 mismatch: M=" + std::to_string(c.M) +
                                 " gs=" + std::to_string(c.gs) + " got=" + std::to_string(aop[m]) +
                                 " exp=" + std::to_string(bi));
      }
    }
    if (!(max_e1 < 4e-2f) || !(max_e2 < 6e-2f)) {
      throw std::runtime_error("v0.2.4 qgemm/swiglu parity failed: M=" + std::to_string(c.M) +
                               " bits=" + std::to_string(c.bits) + " gs=" + std::to_string(c.gs) +
                               " e1=" + std::to_string(max_e1) + " e2=" + std::to_string(max_e2));
    }
  }
}

}  // namespace

void oxil_metal_verify_v021_kernels() {
  @autoreleasepool {
    id<MTLDevice> dev = OxilContext::instance().device();
    verify_m5_nax_compile(dev);
    verify_m5_affine_parity(dev);
    verify_q4_moe_nax_compile(dev);
    verify_qmv_m2_parity(dev);
    verify_v024_qgemm_parity(dev);
    verify_v024_nax_reg_suite(dev);
    if (!oxil_metal_verify_track_c_attn()) {
      throw std::runtime_error("v0.2.4 Track C NAX/M1-M4 attention verification failed");
    }
    oxil_metal_verify_track_e_prefill();
  }
}

}  // namespace oxil::metal
