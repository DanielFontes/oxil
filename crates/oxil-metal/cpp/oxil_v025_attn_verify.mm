#import "oxil_attn_nax.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"

#include "shaders/attn_nax_common.hpp"
#include "shaders/attn_splits_plan.hpp"
#include "shaders/qwen4_m5_attn_nax.hpp"
#include "shaders/univ_attn.hpp"
#include "shaders/univ_attn_decode_nax.hpp"
#include "shaders/univ_attn_prefill_nax.hpp"
#include "shaders/univ_kv_q4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

inline std::uint16_t f32_to_bf16_v25(float v) noexcept {
  std::uint32_t u = 0u; std::memcpy(&u, &v, 4u);
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
inline float bf16_to_f32_v25(std::uint16_t h) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
  float v = 0.0f; std::memcpy(&v, &u, 4u); return v;
}
inline std::uint16_t f32_to_f16_v25(float v) noexcept {
  __fp16 h = static_cast<__fp16>(v); std::uint16_t b = 0u; std::memcpy(&b, &h, 2u); return b;
}
inline float f16_to_f32_v25(std::uint16_t b) noexcept {
  __fp16 h = 0; std::memcpy(&h, &b, 2u); return static_cast<float>(h);
}
inline float sigmoid_v25(float x) noexcept {
  const float e = std::exp(-std::fabs(x)); return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

struct RngV25 {
  std::uint64_t s = 0x025CA771E5A9B321ULL;
  float next_f() noexcept {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<float>((s >> 40) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f;
  }
};

void compile_msl4_and_check(
    id<MTLDevice> dev, const std::string& src, const char* tag, const std::vector<const char*>& fns) {
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if OXIL_HAS_METAL4_SDK
  if (@available(macOS 26.2, *)) opts.languageVersion = static_cast<MTLLanguageVersion>(4 << 16);
  else return;
#else
  return;
#endif
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
#endif
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
  if (!lib) {
    throw std::runtime_error(std::string("v0.2.5 NAX MSL 4.0 compile failed (") + tag + "): " +
                             (err ? std::string(err.localizedDescription.UTF8String) : "unknown"));
  }
  for (const char* fn : fns) {
    if (![lib newFunctionWithName:[NSString stringWithUTF8String:fn]]) {
      throw std::runtime_error(std::string("v0.2.5 missing NAX kernel ") + fn + " in " + tag);
    }
  }
}

// Step 1: Compile EVERY MSL 4.0 NAX FlashAttention shader across all 4 headers & verify 29 symbols.
void verify_msl4_nax_attn_compile(id<MTLDevice> dev) {
  compile_msl4_and_check(dev, build_univ_attn_prefill_nax_source(), "univ_attn_prefill_nax", {
      "univ_flash_attn_prefill_nax_d128_bf16", "univ_flash_attn_prefill_nax_d128_tq4", "univ_flash_attn_prefill_nax_d128_q4a",
      "univ_flash_attn_prefill_nax_d256_bf16", "univ_flash_attn_prefill_nax_d256_tq4", "univ_flash_attn_prefill_nax_d256_q4a",
  });
  compile_msl4_and_check(dev, build_univ_attn_decode_nax_source(), "univ_attn_decode_nax", {
      "univ_flash_attn_decode_nax_m16_d128", "univ_flash_attn_decode_nax_m32_d128", "univ_flash_attn_decode_nax_m64_d128",
      "univ_flash_attn_decode_nax_m16_d256", "univ_flash_attn_decode_nax_m32_d256", "univ_flash_attn_decode_nax_m64_d256",
      "univ_flash_attn_decode_nax_indirect_d128", "univ_flash_attn_decode_nax_indirect_d256",
  });
  compile_msl4_and_check(dev, build_qwen4_m5_attn_nax_source(false), "qwen4_m5_attn_nax_bf16", {
      "oxil_q4_qsa_attn_nax_dense_bf16", "oxil_q4_qsa_attn_nax_dense_tq4",
      "oxil_q4_qsa_attn_nax_sparse_bf16", "oxil_q4_qsa_attn_nax_sparse_tq4",
      "oxil_m5_dsa_attn_nax_dense_fp8", "oxil_m5_dsa_attn_nax_dense_tq4",
      "oxil_m5_dsa_attn_nax_sparse_fp8", "oxil_m5_dsa_attn_nax_sparse_tq4",
      "oxil_m5_dsa_attn_nax_decode_m16", "oxil_m5_dsa_attn_nax_decode_m32", "oxil_m5_dsa_attn_nax_decode_m64",
  });
  compile_msl4_and_check(dev, build_qwen4_m5_attn_nax_source(true), "qwen4_m5_attn_nax_f16", {
      "oxil_q4_qsa_attn_nax_dense_bf16", "oxil_q4_qsa_attn_nax_dense_tq4",
      "oxil_q4_qsa_attn_nax_sparse_bf16", "oxil_q4_qsa_attn_nax_sparse_tq4",
  });
}

// Step 2: CPU Lazy-Ref FP16 exp2 + 2-Pass L2 Multi-Pass + Spike-Raise Exactness Oracle (< 2e-3f).
void verify_cpu_lazy_ref_multipass_oracle() {
  constexpr float kLog2E = 1.4426950408889634f, kLn2 = 0.6931471805599453f;
  constexpr float kLazyHead = 4.0f, kEGuard = 15.0f, kNeg = -1e30f, kChk = -1e29f;
  constexpr std::uint32_t N_KEYS = 384u, D = 64u, NSG = 4u, STEP_K = NSG * 32u;
  RngV25 rng;
  auto exp2_h = [](float d) -> float {
    return (d < -14.0f) ? 0.0f : f16_to_f32_v25(f32_to_f16_v25(std::exp2(std::min(d, 15.5f))));
  };
  auto exp2_f = [](float dm) -> float { return (dm >= -126.0f) ? std::exp2(std::min(dm, 0.0f)) : 0.0f; };

  for (int regime = 0; regime < 3; ++regime) {
    std::vector<float> logits(N_KEYS), V(N_KEYS * D);
    for (std::uint32_t k = 0u; k < N_KEYS; ++k) {
      logits[k] = rng.next_f() * 2.5f;
      for (std::uint32_t d = 0u; d < D; ++d) V[k * D + d] = rng.next_f() * 0.8f;
    }
    if (regime == 1) logits[260] = 18.0f;
    if (regime == 2) { logits[95] = 10.0f; logits[310] = 28.5f; }

    double emx = -1e300, el = 0.0;
    for (float s : logits) emx = std::max(emx, double(s));
    std::vector<double> eo(D, 0.0);
    for (std::uint32_t k = 0u; k < N_KEYS; ++k) {
      const double w = std::exp(double(logits[k]) - emx); el += w;
      for (std::uint32_t d = 0u; d < D; ++d) eo[d] += w * double(V[k * D + d]);
    }
    for (std::uint32_t d = 0u; d < D; ++d) eo[d] /= el;

    float m_ref = kNeg, l_tot = 0.0f, saved_m = kNeg, saved_l = 0.0f;
    std::vector<float> o_acc(D, 0.0f), saved_o(D, 0.0f);
    const std::uint32_t prng[2][2] = {{0u, 192u}, {192u, N_KEYS}};
    for (int pass = 0; pass < 2; ++pass) {
      if (pass == 1) { m_ref = (saved_m <= kChk) ? kNeg : (saved_m * kLog2E); l_tot = saved_l; o_acc = saved_o; }
      for (std::uint32_t kb = prng[pass][0]; kb < prng[pass][1]; kb += STEP_K) {
        float pg_ref[NSG], pg_l[NSG], new_ref = m_ref;
        std::vector<float> pg_p[NSG];
        bool any_raise = false;
        for (std::uint32_t pg = 0u; pg < NSG; ++pg) {
          const std::uint32_t k0 = kb + pg * 32u, k1 = std::min(prng[pass][1], k0 + 32u);
          pg_p[pg].assign(32u, 0.0f);
          if (k0 >= k1) { pg_ref[pg] = kNeg; pg_l[pg] = 0.0f; continue; }
          float pmx = kNeg, ls = 0.0f;
          for (std::uint32_t k = k0; k < k1; ++k) pmx = std::max(pmx, logits[k] * kLog2E);
          pg_ref[pg] = ((m_ref <= kChk) || ((pmx - m_ref) > kEGuard)) ? (pmx - kLazyHead) : m_ref;
          for (std::uint32_t k = k0; k < k1; ++k) { const float ph = exp2_h(logits[k] * kLog2E - pg_ref[pg]); pg_p[pg][k - k0] = ph; ls += ph; }
          pg_l[pg] = ls;
          if (ls > 0.0f) { if ((m_ref <= kChk) || (pg_ref[pg] != m_ref)) any_raise = true; new_ref = std::max(new_ref, pg_ref[pg]); }
        }
        if (!any_raise) {
          for (std::uint32_t pg = 0u; pg < NSG; ++pg) {
            const std::uint32_t k0 = kb + pg * 32u, k1 = std::min(prng[pass][1], k0 + 32u);
            for (std::uint32_t k = k0; k < k1; ++k) for (std::uint32_t d = 0u; d < D; ++d) o_acc[d] += pg_p[pg][k - k0] * V[k * D + d];
            l_tot += pg_l[pg];
          }
        } else {
          const float a_old = (m_ref > kChk && new_ref > kChk) ? exp2_f(m_ref - new_ref) : 0.0f;
          for (std::uint32_t d = 0u; d < D; ++d) o_acc[d] *= a_old;
          l_tot *= a_old;
          for (std::uint32_t pg = 0u; pg < NSG; ++pg) {
            const std::uint32_t k0 = kb + pg * 32u, k1 = std::min(prng[pass][1], k0 + 32u);
            const float bp = (pg_l[pg] > 0.0f && new_ref > kChk) ? exp2_f(pg_ref[pg] - new_ref) : 0.0f;
            l_tot += pg_l[pg] * bp;
            for (std::uint32_t k = k0; k < k1; ++k) for (std::uint32_t d = 0u; d < D; ++d) o_acc[d] += (pg_p[pg][k - k0] * V[k * D + d]) * bp;
          }
          m_ref = new_ref;
        }
      }
      if (pass == 0) { saved_m = (m_ref <= kChk) ? kNeg : (m_ref * kLn2); saved_l = l_tot; saved_o = o_acc; }
    }
    float me = 0.0f;
    for (std::uint32_t d = 0u; d < D; ++d) {
      const float got = o_acc[d] / l_tot;
      if (!std::isfinite(got)) throw std::runtime_error("v0.2.5 CPU lazy-ref oracle non-finite");
      me = std::max(me, std::fabs(got - float(eo[d])));
    }
    if (!(me < 2e-3f)) throw std::runtime_error("v0.2.5 CPU lazy-ref oracle err=" + std::to_string(me));
  }
}

void encode_kv_v25(const float* src, std::uint8_t* dst, float* deq, std::uint32_t D, std::uint32_t kvm) {
  std::memset(dst, 0, univ_kv_head_bytes(D, kvm));
  if (kvm == 0u) {
    auto* d16 = reinterpret_cast<std::uint16_t*>(dst);
    for (std::uint32_t d = 0u; d < D; ++d) { d16[d] = f32_to_bf16_v25(src[d]); deq[d] = bf16_to_f32_v25(d16[d]); }
    return;
  }
  const std::uint32_t nb = D >> 5u;
  if (kvm == 1u) {
    auto* sp = reinterpret_cast<std::uint16_t*>(dst + (D >> 1u));
    for (std::uint32_t b = 0u; b < nb; ++b) {
      float am = 0.0f;
      for (std::uint32_t i = 0u; i < 32u; ++i) am = std::max(am, std::fabs(src[b * 32u + i]));
      sp[b] = f32_to_f16_v25((am > 4.3e-4f) ? std::min(am / 7.0f, 65504.0f) : 0.0f);
      const float sc = f16_to_f32_v25(sp[b]), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      for (std::uint32_t i = 0u; i < 32u; ++i) {
        const int qi = std::clamp(static_cast<int>(std::rint(src[b * 32u + i] * inv)), -7, 7);
        const std::uint32_t nib = static_cast<std::uint32_t>(qi + 8) & 0xFu;
        dst[b * 16u + (i >> 1u)] |= static_cast<std::uint8_t>((i & 1u) ? (nib << 4u) : nib);
        deq[b * 32u + i] = float(qi) * sc;
      }
    }
  } else {
    auto* sp = reinterpret_cast<std::uint16_t*>(dst + (D >> 1u));
    for (std::uint32_t b = 0u; b < nb; ++b) {
      float lo = src[b * 32u], hi = lo;
      for (std::uint32_t i = 1u; i < 32u; ++i) { lo = std::min(lo, src[b * 32u + i]); hi = std::max(hi, src[b * 32u + i]); }
      const float smin = std::max(6.103515625e-5f, std::fabs(lo) / 60000.0f);
      sp[b * 2u] = f32_to_f16_v25(std::clamp(std::max((hi - lo) / 15.0f, smin), smin, 65504.0f));
      const float sc = f16_to_f32_v25(sp[b * 2u]);
      sp[b * 2u + 1u] = f32_to_f16_v25(std::clamp(lo / sc, -65504.0f, 65504.0f));
      const float zp = f16_to_f32_v25(sp[b * 2u + 1u]);
      for (std::uint32_t i = 0u; i < 32u; ++i) {
        const int qi = std::clamp(static_cast<int>(std::rint(src[b * 32u + i] / sc - zp)), 0, 15);
        const std::uint32_t nib = static_cast<std::uint32_t>(qi) & 0xFu;
        dst[b * 16u + (i >> 1u)] |= static_cast<std::uint8_t>((i & 1u) ? (nib << 4u) : nib);
        deq[b * 32u + i] = (float(qi) + zp) * sc;
      }
    }
  }
}

void fill_and_oracle_v25(
    RngV25& rng, id<MTLBuffer> qb, id<MTLBuffer> gb, id<MTLBuffer> kb, id<MTLBuffer> vb,
    std::vector<float>& ref, std::uint32_t M, std::uint32_t n_q, std::uint32_t n_kv, std::uint32_t D,
    std::uint32_t pos_base, std::uint32_t cap, std::uint32_t kvm, float sc,
    std::int32_t spike_pos = -1, std::uint32_t spike_tok = 0u) {
  const std::uint32_t hb = univ_kv_head_bytes(D, kvm), gqa = n_q / n_kv;
  std::vector<float> qf(M * n_q * D), gf(M * n_q * D), kd(n_kv * cap * D), vd(n_kv * cap * D), tmp(D);
  auto* q16 = static_cast<std::uint16_t*>(qb.contents), *g16 = static_cast<std::uint16_t*>(gb.contents);
  for (std::size_t i = 0u; i < qf.size(); ++i) {
    q16[i] = f32_to_bf16_v25(rng.next_f() * 0.45f); qf[i] = bf16_to_f32_v25(q16[i]);
    g16[i] = f32_to_bf16_v25(rng.next_f() * 0.6f);  gf[i] = bf16_to_f32_v25(g16[i]);
  }
  for (std::uint32_t h = 0u; h < n_kv; ++h) {
    for (std::uint32_t p = 0u; p < cap; ++p) {
      for (std::uint32_t d = 0u; d < D; ++d) tmp[d] = rng.next_f() * 0.45f;
      if (spike_pos >= 0 && p == static_cast<std::uint32_t>(spike_pos)) {
        const float* qp = qf.data() + (std::size_t(spike_tok) * n_q + h * gqa) * D;
        float n2 = 0.0f;
        for (std::uint32_t d = 0u; d < D; ++d) n2 += qp[d] * qp[d];
        const float mult = 18.0f / (sc * std::max(n2, 1e-4f));
        for (std::uint32_t d = 0u; d < D; ++d) tmp[d] = std::clamp(qp[d] * mult, -10.0f, 10.0f);
      }
      encode_kv_v25(tmp.data(), static_cast<std::uint8_t*>(kb.contents) + (h * cap + p) * hb, kd.data() + (h * cap + p) * D, D, kvm);
      for (std::uint32_t d = 0u; d < D; ++d) tmp[d] = rng.next_f() * 0.45f;
      encode_kv_v25(tmp.data(), static_cast<std::uint8_t*>(vb.contents) + (h * cap + p) * hb, vd.data() + (h * cap + p) * D, D, kvm);
    }
  }
  ref.resize(M * n_q * D);
  for (std::uint32_t tok = 0u; tok < M; ++tok) {
    const std::uint32_t k_end = pos_base + tok + 1u;
    for (std::uint32_t qh = 0u; qh < n_q; ++qh) {
      const std::uint32_t kvh = qh / gqa;
      const float* qp = qf.data() + (std::size_t(tok) * n_q + qh) * D;
      double mx = -1e300, sl = 0.0;
      std::vector<double> scores(k_end), acc(D, 0.0);
      for (std::uint32_t kp = 0u; kp < k_end; ++kp) {
        const float* kr = kd.data() + (std::size_t(kvh) * cap + kp) * D;
        double dot = 0.0;
        for (std::uint32_t d = 0u; d < D; ++d) dot += double(qp[d]) * double(kr[d]);
        scores[kp] = dot * double(sc); mx = std::max(mx, scores[kp]);
      }
      for (std::uint32_t kp = 0u; kp < k_end; ++kp) {
        const double w = std::exp(scores[kp] - mx); sl += w;
        const float* vr = vd.data() + (std::size_t(kvh) * cap + kp) * D;
        for (std::uint32_t d = 0u; d < D; ++d) acc[d] += w * double(vr[d]);
      }
      const std::size_t base = (std::size_t(tok) * n_q + qh) * D;
      for (std::uint32_t d = 0u; d < D; ++d) {
        const float b = bf16_to_f32_v25(f32_to_bf16_v25(static_cast<float>(acc[d] / sl)));
        ref[base + d] = bf16_to_f32_v25(f32_to_bf16_v25(b * sigmoid_v25(gf[base + d])));
      }
    }
  }
}

// Step 3 (M1–M4): Live GPU parity for Wave 2A lazy-ref, 2-pass L2 multi-pass, q4_asym, & indirect Split-K.
void verify_m1_m4_wave2a_gpu_parity(id<MTLDevice> dev) {
  auto& ctx = OxilContext::instance();
  const bool bf16_hw = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16_hw ? 32u : 31u;
  const std::string src = build_univ_attn_source(bf16_hw), tag = bf16_hw ? "_bf16" : "_swbf16";
  id<MTLComputePipelineState> pre_pso = ctx.get_pipeline("v25_pre32" + tag, src.c_str(), "univ_flash_attn_prefill_bq32", lv);
  id<MTLComputePipelineState> gqa_pso = ctx.get_pipeline("v25_gqa" + tag, src.c_str(), "univ_flash_attn_gqa_m1", lv);
  id<MTLComputePipelineState> red_pso = ctx.get_pipeline("v25_red" + tag, src.c_str(), "univ_flash_attn_reduce", lv);
  id<MTLComputePipelineState> plan_pso = ctx.get_pipeline("v25_plan" + tag, src.c_str(), "oxil_attn_plan_splits", lv);
  id<MTLComputePipelineState> ind_gqa = ctx.get_pipeline("v25_ind_gqa" + tag, src.c_str(), "univ_flash_attn_gqa_m1_indirect", lv);
  id<MTLComputePipelineState> ind_red = ctx.get_pipeline("v25_ind_red" + tag, src.c_str(), "oxil_attn_reduce_indirect", lv);

  RngV25 rng;
  auto mk = [&](std::size_t bytes) -> id<MTLBuffer> {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(bytes, 256u) options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("v0.2.5 GPU parity alloc failed");
    std::memset(b.contents, 0, b.length);
    return b;
  };
  auto wr = [](id<MTLBuffer> b, std::size_t off = 0u) -> BufRef { return OxilArena::wrap(b, off, b.length - off); };
  auto check = [](const std::uint16_t* got, const float* ref, std::size_t n, const char* label) {
    float me = 0.0f;
    for (std::size_t i = 0u; i < n; ++i) {
      const float g = bf16_to_f32_v25(got[i]);
      if (!std::isfinite(g)) throw std::runtime_error(std::string("v0.2.5 non-finite output in ") + label);
      me = std::max(me, std::fabs(g - ref[i]));
    }
    if (!(me < 2e-3f)) {
      throw std::runtime_error(std::string("v0.2.5 GPU parity failed in ") + label + " max_err=" + std::to_string(me));
    }
  };

  // 3A. Prefill bq32: 2-pass L2 multi-pass + 1D kvh grid + +18 spike + fused gate + kv_mode {0,1,2}.
  for (std::uint32_t kvm : {0u, 1u, 2u}) {
    constexpr std::uint32_t M = 16u, NQ = 8u, NKV = 2u, D = 128u, POS = 128u, CAP = 144u;
    const float sc = 1.0f / std::sqrt(float(D));
    id<MTLBuffer> qb = mk(M * NQ * D * 2u), gb = mk(M * NQ * D * 2u), ob = mk(M * NQ * D * 2u);
    id<MTLBuffer> kb = mk(NKV * CAP * univ_kv_head_bytes(D, kvm)), vb = mk(NKV * CAP * univ_kv_head_bytes(D, kvm));
    id<MTLBuffer> po = mk(M * NQ * D * 4u), pm = mk(M * NQ * 4u), pl = mk(M * NQ * 4u);
    std::vector<float> ref;
    fill_and_oracle_v25(rng, qb, gb, kb, vb, ref, M, NQ, NKV, D, POS, CAP, kvm, sc, 120, 8u);
    UnivAttnNaxParams p0{M, NQ, NKV, D, POS, CAP, 0u, 0u, kvm, 1u, sc, 0u, 1u, 0u, 3u, kUnivAttnPassPauses | kUnivAttnFlagGrid1DKvh};
    UnivAttnNaxParams p1 = p0; p1.pass_page_begin = 3u; p1.pass_page_end = 5u; p1.pass_flags = kUnivAttnPassResumes | kUnivAttnFlagGrid1DKvh;
    const std::uint32_t q_tiles = (M * (NQ / NKV) + 31u) / 32u;
    OxilCommandStream st(false, false); st.begin();
    st.set_pipeline(pre_pso);
    st.set_buffer(wr(qb), 0u); st.set_buffer(wr(kb), 1u); st.set_buffer(wr(vb), 2u); st.set_buffer(wr(ob), 3u);
    st.set_buffer(wr(po), 4u); st.set_buffer(wr(pm), 5u); st.set_buffer(wr(pl), 6u);
    st.set_bytes(&p0, sizeof(p0), 7u); st.set_buffer(wr(gb), 8u);
    st.dispatch(MTLSizeMake(q_tiles * NKV, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    st.barrier(); st.set_bytes(&p1, sizeof(p1), 7u);
    st.dispatch(MTLSizeMake(q_tiles * NKV, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    st.commit_and_wait();
    check(static_cast<const std::uint16_t*>(ob.contents), ref.data(), ref.size(), ("prefill_bq32_2pass_kvm" + std::to_string(kvm)).c_str());
  }

  // 3B. GQA-4 Decode Split-K (splits=2 + reduce + q4_gs32_zpf16) & Indirect Ragged Batch (B=3).
  {
    constexpr std::uint32_t NQ = 8u, NKV = 2u, D = 128u, CAP = 256u, SP = 2u;
    const float sc = 1.0f / std::sqrt(float(D));
    id<MTLBuffer> qb = mk(NQ * D * 2u), gb = mk(NQ * D * 2u), ob = mk(NQ * D * 2u);
    id<MTLBuffer> kb = mk(NKV * CAP * univ_kv_head_bytes(D, 2u)), vb = mk(NKV * CAP * univ_kv_head_bytes(D, 2u));
    id<MTLBuffer> po = mk(NQ * SP * D * 4u), pm = mk(NQ * SP * 4u), pl = mk(NQ * SP * 4u);
    std::vector<float> ref;
    fill_and_oracle_v25(rng, qb, gb, kb, vb, ref, 1u, NQ, NKV, D, CAP - 1u, CAP, 2u, sc);
    UnivAttnNaxParams ap{1u, NQ, NKV, D, CAP - 1u, CAP, 0u, 0u, 2u, SP, sc, 0u, 1u};
    OxilCommandStream st(false, false); st.begin();
    st.set_pipeline(gqa_pso);
    st.set_buffer(wr(qb), 0u); st.set_buffer(wr(kb), 1u); st.set_buffer(wr(vb), 2u); st.set_buffer(wr(ob), 3u);
    st.set_buffer(wr(po), 4u); st.set_buffer(wr(pm), 5u); st.set_buffer(wr(pl), 6u);
    st.set_bytes(&ap, sizeof(ap), 7u); st.set_buffer(wr(gb), 8u);
    st.dispatch(MTLSizeMake(SP, NKV, 1u), MTLSizeMake(128u, 1u, 1u));
    st.barrier(); st.set_pipeline(red_pso);
    st.set_buffer(wr(po), 0u); st.set_buffer(wr(pm), 1u); st.set_buffer(wr(pl), 2u);
    st.set_buffer(wr(ob), 3u); st.set_bytes(&ap, sizeof(ap), 4u); st.set_buffer(wr(gb), 5u);
    st.dispatch(MTLSizeMake(1u, NQ, 1u), MTLSizeMake(128u, 1u, 1u));
    st.commit_and_wait();
    check(static_cast<const std::uint16_t*>(ob.contents), ref.data(), ref.size(), "gqa_m1_splitk_q4a");
  }

  {
    constexpr std::uint32_t B = 3u, NQ = 8u, NKV = 2u, D = 128u;
    const std::uint32_t kv_lens[B] = {64u, 320u, 512u}, kv_modes[B] = {0u, 1u, 2u};
    const float sc = 1.0f / std::sqrt(float(D));
    id<MTLBuffer> qb = mk(B * NQ * D * 2u), gb = mk(B * NQ * D * 2u), ob = mk(B * NQ * D * 2u);
    id<MTLBuffer> lanes_b = mk(sizeof(OxilAttnLaneDesc) * B), plan_b = mk(sizeof(OxilAttnSplitsPlan));
    id<MTLBuffer> po = mk(64u * NQ * D * 4u), pm = mk(64u * NQ * 4u), pl = mk(64u * NQ * 4u);
    std::vector<id<MTLBuffer>> kbs(B), vbs(B);
    std::vector<float> ref(B * NQ * D), lref;
    auto* ld = static_cast<OxilAttnLaneDesc*>(lanes_b.contents);
    for (std::uint32_t b = 0u; b < B; ++b) {
      const std::uint32_t cap = kv_lens[b], hb = univ_kv_head_bytes(D, kv_modes[b]);
      kbs[b] = mk(NKV * cap * hb); vbs[b] = mk(NKV * cap * hb);
      id<MTLBuffer> ql = mk(NQ * D * 2u), gl = mk(NQ * D * 2u);
      fill_and_oracle_v25(rng, ql, gl, kbs[b], vbs[b], lref, 1u, NQ, NKV, D, cap - 1u, cap, kv_modes[b], sc);
      std::memcpy(static_cast<std::uint16_t*>(qb.contents) + b * NQ * D, ql.contents, NQ * D * 2u);
      std::memcpy(static_cast<std::uint16_t*>(gb.contents) + b * NQ * D, gl.contents, NQ * D * 2u);
      std::copy(lref.begin(), lref.end(), ref.begin() + b * NQ * D);
      ld[b] = OxilAttnLaneDesc{kbs[b].gpuAddress, vbs[b].gpuAddress, b, cap, cap, 0u, 0u, kv_modes[b], 0u, 0u};
    }
    OxilAttnSplitCost cost{B, NQ, NKV, D, std::max(ctx.caps().gpu_cores, 16u), 4u, 64u, 8u, 128u, 1u, sc, 64.0f};
    OxilCommandStream st(false, false); st.begin();
    st.use_resources({kbs[0], kbs[1], kbs[2], vbs[0], vbs[1], vbs[2]}, MTLResourceUsageRead);
    st.set_pipeline(plan_pso); st.set_buffer(wr(lanes_b), 0u); st.set_buffer(wr(plan_b), 1u); st.set_bytes(&cost, sizeof(cost), 2u);
    st.dispatch(MTLSizeMake(1u, 1u, 1u), MTLSizeMake(64u, 1u, 1u));
    st.barrier(); st.set_pipeline(ind_gqa);
    st.set_buffer(wr(qb), 0u); st.set_buffer(wr(ob), 1u); st.set_buffer(wr(po), 2u); st.set_buffer(wr(pm), 3u);
    st.set_buffer(wr(pl), 4u); st.set_buffer(wr(lanes_b), 5u); st.set_buffer(wr(plan_b), 6u); st.set_buffer(wr(gb), 7u);
    st.dispatch_indirect(wr(plan_b), MTLSizeMake(128u, 1u, 1u));
    st.barrier(); st.set_pipeline(ind_red);
    st.set_buffer(wr(po), 0u); st.set_buffer(wr(pm), 1u); st.set_buffer(wr(pl), 2u); st.set_buffer(wr(ob), 3u);
    st.set_buffer(wr(lanes_b), 4u); st.set_buffer(wr(plan_b), 5u); st.set_buffer(wr(gb), 6u);
    st.dispatch_indirect(wr(plan_b, offsetof(OxilAttnSplitsPlan, reduce_indirect)), MTLSizeMake(128u, 1u, 1u));
    st.commit_and_wait();

    const auto* pln = static_cast<const OxilAttnSplitsPlan*>(plan_b.contents);
    if (pln->total_splits < B || pln->num_reduce_lanes == 0u || pln->lane_split_count[0] != 1u) {
      throw std::runtime_error("v0.2.5 oxil_attn_plan_splits unexpected split layout");
    }
    check(static_cast<const std::uint16_t*>(ob.contents), ref.data(), ref.size(), "attn_splits_plan_indirect_b3");
  }
}

}  // namespace

bool oxil_metal_verify_track_c_attn() {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    verify_msl4_nax_attn_compile(dev);
    verify_cpu_lazy_ref_multipass_oracle();
    if (ctx.caps().has_metal4_nax) {
      if (!oxil_attn_nax_run_selftest()) throw std::runtime_error("v0.2.5 M5+ oxil_attn_nax_run_selftest() failed");
    } else {
      verify_m1_m4_wave2a_gpu_parity(dev);
    }
    return true;
  }
}

}  // namespace oxil::metal
