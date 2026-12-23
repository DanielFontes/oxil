#import "oxil_attn_nax.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"

#include "shaders/attn_splits_plan.hpp"
#include "shaders/qwen4_m5_attn_nax.hpp"
#include "shaders/univ_attn.hpp"
#include "shaders/univ_attn_decode_nax.hpp"
#include "shaders/univ_attn_prefill_nax.hpp"
#include "shaders/univ_kv_q4.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

std::atomic<bool> g_selftest_done{false};
std::atomic<bool> g_prefill_ok{false};
std::atomic<bool> g_decode_ok{false};
std::once_flag g_selftest_once;

bool nax_attn_env_disabled() noexcept {
  const char* v = std::getenv("OXIL_NO_ATTN_NAX");
  return (v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0);
}
const std::string& prefill_nax_src() { static const std::string s = build_univ_attn_prefill_nax_source(); return s; }
const std::string& decode_nax_src() { static const std::string s = build_univ_attn_decode_nax_source(); return s; }
const std::string& qm5_nax_src(bool f16) {
  static const std::string sb = build_qwen4_m5_attn_nax_source(false), sf = build_qwen4_m5_attn_nax_source(true);
  return f16 ? sf : sb;
}

inline std::uint16_t f32_to_bf16(float v) noexcept {
  std::uint32_t u = 0u; std::memcpy(&u, &v, 4u);
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
inline float bf16_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
  float v = 0.0f; std::memcpy(&v, &u, 4u); return v;
}
inline std::uint16_t f32_to_f16(float v) noexcept {
  __fp16 h = static_cast<__fp16>(v); std::uint16_t b = 0u; std::memcpy(&b, &h, 2u); return b;
}
inline float f16_to_f32(std::uint16_t b) noexcept {
  __fp16 h = 0; std::memcpy(&h, &b, 2u); return static_cast<float>(h);
}
inline float sigmoid_f(float x) noexcept {
  const float e = std::exp(-std::fabs(x)); return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

struct RngNax {
  std::uint64_t s = 0x25C2A7719E3779B9ULL;
  std::uint32_t next_u32() noexcept {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>(s >> 32u);
  }
  float next_f() noexcept {
    return (static_cast<float>((next_u32() >> 8u) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f;
  }
};

static constexpr float kQ4Tq4LutCpu[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f, -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,  1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f,
};

inline float q4_sign_cpu(std::uint32_t idx) noexcept {
  std::uint32_t h = idx * 0x9E3779B9u + 0x7F4A7C15u;
  h ^= h >> 16u; h *= 0x85EBCA6Bu; h ^= h >> 13u;
  return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}

void fwht64_inv_sign_cpu(float* x, std::uint32_t d_base) noexcept {
  for (std::uint32_t step = 1u; step < 64u; step <<= 1u) {
    for (std::uint32_t i = 0u; i < 64u; i += step * 2u) {
      for (std::uint32_t j = 0u; j < step; ++j) {
        const float u = x[i + j], v = x[i + j + step];
        x[i + j] = u + v; x[i + j + step] = u - v;
      }
    }
  }
  for (std::uint32_t i = 0u; i < 64u; ++i) x[i] = x[i] * 0.125f * q4_sign_cpu(d_base + i);
}

void fill_q4_tq4_kv(RngNax& rng, std::uint8_t* main_b, std::uint16_t* sc_b, float* deq, std::uint32_t cap) {
  for (std::uint32_t p = 0u; p < cap; ++p) {
    std::uint8_t* row = main_b + std::size_t(p) * 128u;
    std::uint16_t* sp = sc_b + std::size_t(p) * 4u;
    float* dp = deq + std::size_t(p) * 256u;
    for (std::uint32_t b = 0u; b < 4u; ++b) {
      sp[b] = f32_to_f16(0.14f + 0.08f * std::fabs(rng.next_f()));
      const float sc = f16_to_f32(sp[b]);
      for (std::uint32_t i = 0u; i < 64u; i += 2u) {
        const std::uint32_t n0 = rng.next_u32() & 15u, n1 = rng.next_u32() & 15u;
        row[b * 32u + (i >> 1u)] = static_cast<std::uint8_t>(n0 | (n1 << 4u));
        dp[b * 64u + i] = bf16_to_f32(f32_to_bf16(f16_to_f32(f32_to_f16(kQ4Tq4LutCpu[n0])) * sc));
        dp[b * 64u + i + 1u] = bf16_to_f32(f32_to_bf16(f16_to_f32(f32_to_f16(kQ4Tq4LutCpu[n1])) * sc));
      }
      fwht64_inv_sign_cpu(dp + b * 64u, b * 64u);
    }
  }
}

void fill_m5_kv(RngNax& rng, std::uint8_t* dst, float* kd, float* vd, std::uint32_t cap, std::uint32_t kvm) {
  for (std::uint32_t p = 0u; p < cap; ++p) {
    if (kvm == 0u) {
      std::uint8_t* row = dst + std::size_t(p) * 528u;
      auto* scs = reinterpret_cast<float*>(row + 512u);
      for (std::uint32_t iv = 0u; iv < 2u; ++iv) {
        scs[iv * 2u] = 0.0625f; scs[iv * 2u + 1u] = 0.0625f;
        float* out = (iv == 0u ? kd : vd) + std::size_t(p) * 256u;
        for (std::uint32_t d = 0u; d < 256u; ++d) {
          const std::uint32_t u = rng.next_u32(), s = u & 1u, e = 4u + ((u >> 1u) % 6u), m = (u >> 4u) & 7u;
          row[iv * 256u + d] = static_cast<std::uint8_t>((s << 7u) | (e << 3u) | m);
          out[d] = (s ? -1.0f : 1.0f) * std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7) * 0.0625f;
        }
      }
    } else {
      std::uint8_t* row = dst + std::size_t(p) * 288u;
      std::memset(row, 0, 288u);
      auto* meta = reinterpret_cast<std::uint16_t*>(row + 256u);
      for (std::uint32_t iv = 0u; iv < 2u; ++iv) {
        float* out = (iv == 0u ? kd : vd) + std::size_t(p) * 256u;
        for (std::uint32_t g = 0u; g < 4u; ++g) {
          const std::uint16_t sh = f32_to_f16(0.06f), bh = f32_to_f16(-0.45f);
          meta[(iv * 4u + g) * 2u] = sh; meta[(iv * 4u + g) * 2u + 1u] = bh;
          const float sc = f16_to_f32(sh), lo = f16_to_f32(bh);
          for (std::uint32_t i = 0u; i < 64u; ++i) {
            const std::uint32_t d = g * 64u + i, nib = rng.next_u32() & 15u;
            row[iv * 128u + (d >> 1u)] |= static_cast<std::uint8_t>((d & 1u) ? (nib << 4u) : nib);
            out[d] = float(nib) * sc + lo;
          }
        }
      }
    }
  }
}

void encode_kv_row(const float* src, std::uint8_t* dst, float* deq, std::uint32_t D, std::uint32_t kvm) {
  std::memset(dst, 0, univ_kv_head_bytes(D, kvm));
  if (kvm == 0u) {
    auto* d16 = reinterpret_cast<std::uint16_t*>(dst);
    for (std::uint32_t d = 0u; d < D; ++d) { d16[d] = f32_to_bf16(src[d]); deq[d] = bf16_to_f32(d16[d]); }
    return;
  }
  const std::uint32_t nb = D >> 5u;
  if (kvm == 1u) {
    auto* sp = reinterpret_cast<std::uint16_t*>(dst + (D >> 1u));
    for (std::uint32_t b = 0u; b < nb; ++b) {
      float am = 0.0f;
      for (std::uint32_t i = 0u; i < 32u; ++i) am = std::max(am, std::fabs(src[b * 32u + i]));
      sp[b] = f32_to_f16((am > 4.3e-4f) ? std::min(am / 7.0f, 65504.0f) : 0.0f);
      const float sc = f16_to_f32(sp[b]), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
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
      sp[b * 2u] = f32_to_f16(std::clamp(std::max((hi - lo) / 15.0f, smin), smin, 65504.0f));
      const float sc = f16_to_f32(sp[b * 2u]);
      sp[b * 2u + 1u] = f32_to_f16(std::clamp(lo / sc, -65504.0f, 65504.0f));
      const float zp = f16_to_f32(sp[b * 2u + 1u]);
      for (std::uint32_t i = 0u; i < 32u; ++i) {
        const int qi = std::clamp(static_cast<int>(std::rint(src[b * 32u + i] / sc - zp)), 0, 15);
        const std::uint32_t nib = static_cast<std::uint32_t>(qi) & 0xFu;
        dst[b * 16u + (i >> 1u)] |= static_cast<std::uint8_t>((i & 1u) ? (nib << 4u) : nib);
        deq[b * 32u + i] = (float(qi) + zp) * sc;
      }
    }
  }
}

void cpu_attn_oracle(
    const float* q, const float* kd, const float* vd, const float* gate, float* out,
    std::uint32_t M, std::uint32_t n_q, std::uint32_t n_kv, std::uint32_t D,
    std::uint32_t pos_base, std::uint32_t cap, float scale) {
  const std::uint32_t gqa = n_q / n_kv;
  for (std::uint32_t tok = 0u; tok < M; ++tok) {
    const std::uint32_t k_end = pos_base + tok + 1u;
    for (std::uint32_t qh = 0u; qh < n_q; ++qh) {
      const std::uint32_t kvh = qh / gqa;
      const float* qp = q + (std::size_t(tok) * n_q + qh) * D;
      double mx = -1e300;
      std::vector<double> sc(k_end);
      for (std::uint32_t kp = 0u; kp < k_end; ++kp) {
        const float* kr = kd + (std::size_t(kvh) * cap + kp) * D;
        double dot = 0.0;
        for (std::uint32_t d = 0u; d < D; ++d) dot += double(qp[d]) * double(kr[d]);
        sc[kp] = dot * double(scale); mx = std::max(mx, sc[kp]);
      }
      double sl = 0.0; std::vector<double> acc(D, 0.0);
      for (std::uint32_t kp = 0u; kp < k_end; ++kp) {
        const double w = std::exp(sc[kp] - mx); sl += w;
        const float* vr = vd + (std::size_t(kvh) * cap + kp) * D;
        for (std::uint32_t d = 0u; d < D; ++d) acc[d] += w * double(vr[d]);
      }
      const std::size_t base = (std::size_t(tok) * n_q + qh) * D;
      for (std::uint32_t d = 0u; d < D; ++d) {
        float v = bf16_to_f32(f32_to_bf16(static_cast<float>(acc[d] / sl)));
        if (gate) v = bf16_to_f32(f32_to_bf16(v * sigmoid_f(gate[base + d])));
        out[base + d] = v;
      }
    }
  }
}

void fill_qkv_and_oracle(
    RngNax& rng, id<MTLBuffer> qb, id<MTLBuffer> gb, id<MTLBuffer> kb, id<MTLBuffer> vb,
    std::vector<float>& ref, std::uint32_t M, std::uint32_t n_q, std::uint32_t n_kv, std::uint32_t D,
    std::uint32_t pos_base, std::uint32_t cap, std::uint32_t kvm, float sc,
    std::int32_t spike_pos = -1, std::uint32_t spike_tok = 0u) {
  const std::uint32_t hb = univ_kv_head_bytes(D, kvm), gqa = n_q / n_kv;
  std::vector<float> qf(M * n_q * D), gf(M * n_q * D), kd(n_kv * cap * D), vd(n_kv * cap * D), tmp(D);
  auto* q16 = static_cast<std::uint16_t*>(qb.contents), *g16 = static_cast<std::uint16_t*>(gb.contents);
  for (std::size_t i = 0u; i < qf.size(); ++i) {
    q16[i] = f32_to_bf16(rng.next_f() * 0.45f); qf[i] = bf16_to_f32(q16[i]);
    g16[i] = f32_to_bf16(rng.next_f() * 0.6f);  gf[i] = bf16_to_f32(g16[i]);
  }
  for (std::uint32_t h = 0u; h < n_kv; ++h) {
    for (std::uint32_t p = 0u; p < cap; ++p) {
      for (std::uint32_t d = 0u; d < D; ++d) tmp[d] = rng.next_f() * 0.45f;
      if (spike_pos >= 0 && p == static_cast<std::uint32_t>(spike_pos)) {
        const float* qp = qf.data() + (std::size_t(spike_tok) * n_q + h * gqa) * D;
        float n2 = 0.0f;
        for (std::uint32_t d = 0u; d < D; ++d) n2 += qp[d] * qp[d];
        const float mult = 18.0f / (sc * std::max(n2, 1e-4f));
        for (std::uint32_t d = 0u; d < D; ++d) tmp[d] = std::clamp(qp[d] * mult, -12.0f, 12.0f);
      }
      encode_kv_row(tmp.data(), static_cast<std::uint8_t*>(kb.contents) + (h * cap + p) * hb, kd.data() + (h * cap + p) * D, D, kvm);
      for (std::uint32_t d = 0u; d < D; ++d) tmp[d] = rng.next_f() * 0.45f;
      encode_kv_row(tmp.data(), static_cast<std::uint8_t*>(vb.contents) + (h * cap + p) * hb, vd.data() + (h * cap + p) * D, D, kvm);
    }
  }
  ref.resize(M * n_q * D);
  cpu_attn_oracle(qf.data(), kd.data(), vd.data(), gf.data(), ref.data(), M, n_q, n_kv, D, pos_base, cap, sc);
}

bool check_bf16_parity(const std::uint16_t* got, const float* ref, std::size_t n, float tol) {
  for (std::size_t i = 0u; i < n; ++i) {
    const float gv = bf16_to_f32(got[i]);
    if (!std::isfinite(gv) || !std::isfinite(ref[i]) || !(std::fabs(gv - ref[i]) < tol)) return false;
  }
  return true;
}

#if OXIL_HAS_METAL32_SDK
id<MTLResidencySet> make_temp_rset(id<MTLDevice> dev, OxilCommandStream& st, const std::vector<id<MTLBuffer>>& bufs) {
  if (@available(macOS 15.0, *)) {
    if (!OxilContext::instance().caps().has_residency_set) return nil;
    MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
    desc.initialCapacity = static_cast<NSUInteger>(bufs.size() + 8u);
    NSError* err = nil;
    id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:desc error:&err];
    if (!rs) return nil;
    for (id<MTLBuffer> b : bufs) if (b) [rs addAllocation:b];
    st.add_internal_residency(rs); [rs commit]; st.use_residency_set(rs);
    return rs;
  }
  return nil;
}
void drop_temp_rset(id<MTLResidencySet> rs) {
  if (@available(macOS 15.0, *)) { if (rs) { [rs removeAllAllocations]; [rs commit]; } }
}
#endif

// Crash-proof < 2 ms M5+ NAX self-test: Prefill D=128/256 BF16/TQ4/Q4A, QSA/M5 DSA NAX, Decode Q4/Indirect.
void run_selftest_impl() noexcept {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    if (!ctx.caps().has_metal4_nax || nax_attn_env_disabled()) {
      g_prefill_ok.store(false, std::memory_order_release);
      g_decode_ok.store(false, std::memory_order_release);
      g_selftest_done.store(true, std::memory_order_release);
      return;
    }
    @try {
    try {
      const auto t0 = std::chrono::steady_clock::now();
      id<MTLDevice> dev = ctx.device();
      const bool use_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
      RngNax rng;
      constexpr float kTol = 2e-3f;
      auto mk = [&](std::size_t bytes) -> id<MTLBuffer> {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(bytes, 256u) options:MTLResourceStorageModeShared];
        if (!b) throw std::runtime_error("nax selftest alloc failed");
        std::memset(b.contents, 0, b.length);
        return b;
      };
      auto wr = [](id<MTLBuffer> b, std::size_t off = 0u) -> BufRef { return OxilArena::wrap(b, off, b.length - off); };

      // 1. Prefill D=128 2-pass L2 multi-pass (BF16 + TQ4 + q4_asym) with +18.0 spike forcing guarded raise!
      bool pre_ok = true;
      for (std::uint32_t kvm : {0u, 1u, 2u}) {
        constexpr std::uint32_t M = 32u, NQ = 4u, NKV = 2u, D = 128u, POS = 128u, CAP = 160u;
        const float sc = 1.0f / std::sqrt(float(D));
        id<MTLBuffer> qb = mk(M * NQ * D * 2u), gb = mk(M * NQ * D * 2u), ob = mk(M * NQ * D * 2u);
        id<MTLBuffer> kb = mk(NKV * CAP * univ_kv_head_bytes(D, kvm)), vb = mk(NKV * CAP * univ_kv_head_bytes(D, kvm));
        id<MTLBuffer> po = mk(M * NQ * D * 4u), pm = mk(M * NQ * 4u), pl = mk(M * NQ * 4u);
        std::vector<float> ref;
        fill_qkv_and_oracle(rng, qb, gb, kb, vb, ref, M, NQ, NKV, D, POS, CAP, kvm, sc, 132, 16u);
        UnivAttnNaxParams p0{M, NQ, NKV, D, POS, CAP, 0u, 0u, kvm, 1u, sc, 0u, 1u, 0u, 3u, kUnivAttnPassPauses | kUnivAttnFlagGrid1DKvh};
        UnivAttnNaxParams p1 = p0; p1.pass_page_begin = 3u; p1.pass_page_end = 5u; p1.pass_flags = kUnivAttnPassResumes | kUnivAttnFlagGrid1DKvh;
        OxilCommandStream st(use_m4, false); st.begin();
#if OXIL_HAS_METAL32_SDK
        id<MTLResidencySet> rs = make_temp_rset(dev, st, {qb, gb, ob, kb, vb, po, pm, pl});
#endif
        bool ok = encode_univ_attn_nax_prefill(st, wr(qb), wr(kb), wr(vb), wr(ob), wr(po), wr(pm), wr(pl), wr(gb), p0);
        st.barrier();
        ok = ok && encode_univ_attn_nax_prefill(st, wr(qb), wr(kb), wr(vb), wr(ob), wr(po), wr(pm), wr(pl), wr(gb), p1);
        st.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
        drop_temp_rset(rs);
#endif
        if (!ok || !check_bf16_parity(static_cast<const std::uint16_t*>(ob.contents), ref.data(), ref.size(), kTol)) pre_ok = false;
      }

      // 2. Prefill D=256 (TQ4 + q4_asym + fused gate)
      for (std::uint32_t kvm : {1u, 2u}) {
        if (!pre_ok) break;
        constexpr std::uint32_t M = 16u, NQ = 4u, NKV = 2u, D = 256u, POS = 64u, CAP = 80u;
        const float sc = 1.0f / std::sqrt(float(D));
        id<MTLBuffer> qb = mk(M * NQ * D * 2u), gb = mk(M * NQ * D * 2u), ob = mk(M * NQ * D * 2u);
        id<MTLBuffer> kb = mk(NKV * CAP * univ_kv_head_bytes(D, kvm)), vb = mk(NKV * CAP * univ_kv_head_bytes(D, kvm));
        std::vector<float> ref;
        fill_qkv_and_oracle(rng, qb, gb, kb, vb, ref, M, NQ, NKV, D, POS, CAP, kvm, sc);
        UnivAttnNaxParams ap{M, NQ, NKV, D, POS, CAP, 0u, 0u, kvm, 1u, sc, 0u, 1u, 0u, 0u, kUnivAttnFlagGrid1DKvh};
        OxilCommandStream st(use_m4, false); st.begin();
#if OXIL_HAS_METAL32_SDK
        id<MTLResidencySet> rs = make_temp_rset(dev, st, {qb, gb, ob, kb, vb});
#endif
        bool ok = encode_univ_attn_nax_prefill(st, wr(qb), wr(kb), wr(vb), wr(ob), wr(ob), wr(ob), wr(ob), wr(gb), ap);
        st.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
        drop_temp_rset(rs);
#endif
        if (!ok || !check_bf16_parity(static_cast<const std::uint16_t*>(ob.contents), ref.data(), ref.size(), kTol)) pre_ok = false;
      }

      // 3. Qwen4 QSA NAX smoke (L=16, NQ=8, NKV=1, D=256, past=64, cap=80, BF16 + TQ4 + fused sigmoid gate)
      for (std::uint32_t tq : {0u, 1u}) {
        if (!pre_ok) break;
        constexpr std::uint32_t L = 16u, NQ = 8u, NKV = 1u, D = 256u, PAST = 64u, CAP = 80u, FW = NQ * 512u;
        const float sc = 1.0f / std::sqrt(float(D));
        id<MTLBuffer> qb = mk(NQ * L * D * 2u), fb = mk(L * FW * 2u), ob = mk(L * NQ * D * 2u);
        id<MTLBuffer> km = mk(CAP * (tq ? 128u : 512u)), vm = mk(CAP * (tq ? 128u : 512u));
        id<MTLBuffer> ks = mk(CAP * 4u * 2u), vs = mk(CAP * 4u * 2u);
        std::vector<float> qf(L * NQ * D), gf(L * NQ * D), kd(CAP * D), vd(CAP * D), ref(L * NQ * D);
        auto* q16 = static_cast<std::uint16_t*>(qb.contents), *f16p = static_cast<std::uint16_t*>(fb.contents);
        for (std::uint32_t t = 0u; t < L; ++t) {
          for (std::uint32_t h = 0u; h < NQ; ++h) {
            for (std::uint32_t d = 0u; d < D; ++d) {
              const std::uint16_t qv = f32_to_bf16(rng.next_f() * 0.45f), gv = f32_to_bf16(rng.next_f() * 0.6f);
              q16[(h * L + t) * D + d] = qv; qf[(t * NQ + h) * D + d] = bf16_to_f32(qv);
              f16p[t * FW + h * 512u + 256u + d] = gv; gf[(t * NQ + h) * D + d] = bf16_to_f32(gv);
            }
          }
        }
        if (tq == 0u) {
          auto* k16 = static_cast<std::uint16_t*>(km.contents), *v16 = static_cast<std::uint16_t*>(vm.contents);
          for (std::size_t i = 0u; i < CAP * D; ++i) {
            k16[i] = f32_to_bf16(rng.next_f() * 0.45f); kd[i] = bf16_to_f32(k16[i]);
            v16[i] = f32_to_bf16(rng.next_f() * 0.45f); vd[i] = bf16_to_f32(v16[i]);
          }
        } else {
          fill_q4_tq4_kv(rng, static_cast<std::uint8_t*>(km.contents), static_cast<std::uint16_t*>(ks.contents), kd.data(), CAP);
          fill_q4_tq4_kv(rng, static_cast<std::uint8_t*>(vm.contents), static_cast<std::uint16_t*>(vs.contents), vd.data(), CAP);
        }
        cpu_attn_oracle(qf.data(), kd.data(), vd.data(), gf.data(), ref.data(), L, NQ, NKV, D, PAST, CAP, sc);
        Q4QsaNaxParams qp{L, NQ, NKV, D, CAP, std::int32_t(PAST), 0u, 4, 512, 0, 1, sc, tq, FW, 0u, 0u, {}};
        OxilCommandStream st(use_m4, false); st.begin();
#if OXIL_HAS_METAL32_SDK
        id<MTLResidencySet> rs = make_temp_rset(dev, st, {qb, fb, ob, km, vm, ks, vs});
#endif
        bool ok = encode_qwen4_qsa_attn_nax(st, wr(qb), wr(km), wr(ks), wr(vm), wr(vs), wr(ob), wr(ob), wr(ob), wr(ob), wr(ob), wr(fb), qp, false);
        st.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
        drop_temp_rset(rs);
#endif
        if (!ok || !check_bf16_parity(static_cast<const std::uint16_t*>(ob.contents), ref.data(), ref.size(), tq ? 1.5e-2f : 3e-3f)) pre_ok = false;
      }

      // 4. Mistral 5 DSA NAX prefill smoke (T=16, NQ=16, D=256, kv_len=64, split_k=1, FP8 + TQ4)
      for (std::uint32_t kvm : {0u, 1u}) {
        if (!pre_ok) break;
        constexpr std::uint32_t T = 16u, NQ = 16u, D = 256u, CAP = 64u, POS = CAP - T;
        const float sc = 1.0f / std::sqrt(float(D));
        id<MTLBuffer> qb = mk(T * NQ * D * 2u), ob = mk(T * NQ * D * 2u), kvb = mk(CAP * (kvm ? 288u : 528u));
        std::vector<float> qf(T * NQ * D), kd(CAP * D), vd(CAP * D), ref(T * NQ * D);
        auto* q16 = static_cast<std::uint16_t*>(qb.contents);
        for (std::size_t i = 0u; i < qf.size(); ++i) { q16[i] = f32_to_bf16(rng.next_f() * 0.45f); qf[i] = bf16_to_f32(q16[i]); }
        fill_m5_kv(rng, static_cast<std::uint8_t*>(kvb.contents), kd.data(), vd.data(), CAP, kvm);
        cpu_attn_oracle(qf.data(), kd.data(), vd.data(), nullptr, ref.data(), T, NQ, 1u, D, POS, CAP, sc);
        M5DsaNaxParams mp{T, POS, CAP, NQ, D, 4u, 128u, 2048u, kvm, 0u, sc, 0.04419417f, 1e-6f, 1u, 0u, 0u};
        OxilCommandStream st(use_m4, false); st.begin();
#if OXIL_HAS_METAL32_SDK
        id<MTLResidencySet> rs = make_temp_rset(dev, st, {qb, ob, kvb});
#endif
        bool ok = encode_m5_dsa_attn_nax(st, wr(qb), wr(kvb), wr(ob), wr(ob), wr(ob), wr(ob), wr(ob), mp);
        st.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
        drop_temp_rset(rs);
#endif
        if (!ok || !check_bf16_parity(static_cast<const std::uint16_t*>(ob.contents), ref.data(), ref.size(), 3e-3f)) pre_ok = false;
      }

      // 5. Decode M=32 (q4_asym) & M=64 (TQ4 + splits=2) + 6. Dynamic Split-K Indirect Decode (B=3)
      bool dec_ok = true;
      const std::string univ_src = build_univ_attn_source(true);
      id<MTLComputePipelineState> red_pso = ctx.get_pipeline("univ_attn_reduce_nax_st", univ_src.c_str(), "univ_flash_attn_reduce", 32u);
      id<MTLComputePipelineState> plan_pso = ctx.get_pipeline("univ_attn_plan_nax_st", univ_src.c_str(), "oxil_attn_plan_splits", 32u);
      id<MTLComputePipelineState> ind_red = ctx.get_pipeline("univ_attn_ind_red_nax_st", univ_src.c_str(), "oxil_attn_reduce_indirect", 32u);

      for (int c = 0; c < 2 && dec_ok; ++c) {
        const std::uint32_t M = (c == 0) ? 8u : 16u, kvm = (c == 0) ? 2u : 1u, sp = (c == 0) ? 1u : 2u;
        constexpr std::uint32_t NQ = 4u, NKV = 1u, D = 128u, POS = 128u;
        const std::uint32_t CAP = POS + M; const float sc = 1.0f / std::sqrt(float(D));
        id<MTLBuffer> qb = mk(M * NQ * D * 2u), gb = mk(M * NQ * D * 2u), ob = mk(M * NQ * D * 2u);
        id<MTLBuffer> kb = mk(CAP * univ_kv_head_bytes(D, kvm)), vb = mk(CAP * univ_kv_head_bytes(D, kvm));
        id<MTLBuffer> po = mk(M * NQ * sp * D * 4u), pm = mk(M * NQ * sp * 4u), pl = mk(M * NQ * sp * 4u);
        std::vector<float> ref;
        fill_qkv_and_oracle(rng, qb, gb, kb, vb, ref, M, NQ, NKV, D, POS, CAP, kvm, sc);
        UnivAttnNaxParams ap{M, NQ, NKV, D, POS, CAP, 0u, 0u, kvm, sp, sc, 0u, 1u};
        OxilCommandStream st(use_m4, false); st.begin();
#if OXIL_HAS_METAL32_SDK
        id<MTLResidencySet> rs = make_temp_rset(dev, st, {qb, gb, ob, kb, vb, po, pm, pl});
#endif
        bool ok = encode_univ_attn_nax_decode(st, wr(qb), wr(kb), wr(vb), wr(ob), wr(po), wr(pm), wr(pl), wr(gb), ap);
        if (ok && sp > 1u) {
          st.barrier(); st.set_pipeline(red_pso);
          st.set_buffer(wr(po), 0u); st.set_buffer(wr(pm), 1u); st.set_buffer(wr(pl), 2u);
          st.set_buffer(wr(ob), 3u); st.set_bytes(&ap, sizeof(ap), 4u); st.set_buffer(wr(gb), 5u);
          st.dispatch(MTLSizeMake(1, NQ, M), MTLSizeMake(128, 1, 1));
        }
        st.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
        drop_temp_rset(rs);
#endif
        if (!ok || !check_bf16_parity(static_cast<const std::uint16_t*>(ob.contents), ref.data(), ref.size(), kTol)) dec_ok = false;
      }

      if (dec_ok) {
        constexpr std::uint32_t B = 3u, NQ = 8u, NKV = 2u, D = 128u;
        const std::uint32_t kv_lens[B] = {64u, 320u, 512u}, kv_modes[B] = {0u, 1u, 2u};
        const float sc = 1.0f / std::sqrt(float(D));
        id<MTLBuffer> qb = mk(B * NQ * D * 2u), gb = mk(B * NQ * D * 2u), ob = mk(B * NQ * D * 2u);
        id<MTLBuffer> lanes_b = mk(sizeof(OxilAttnLaneDesc) * B), plan_b = mk(sizeof(OxilAttnSplitsPlan));
        id<MTLBuffer> po = mk(64u * NQ * D * 4u), pm = mk(64u * NQ * 4u), pl = mk(64u * NQ * 4u);
        std::vector<id<MTLBuffer>> kbs(B), vbs(B);
        std::vector<float> ref(B * NQ * D), lane_ref;
        auto* ld = static_cast<OxilAttnLaneDesc*>(lanes_b.contents);
        for (std::uint32_t b = 0u; b < B; ++b) {
          const std::uint32_t cap = kv_lens[b], hb = univ_kv_head_bytes(D, kv_modes[b]);
          kbs[b] = mk(NKV * cap * hb); vbs[b] = mk(NKV * cap * hb);
          id<MTLBuffer> ql = mk(NQ * D * 2u), gl = mk(NQ * D * 2u);
          fill_qkv_and_oracle(rng, ql, gl, kbs[b], vbs[b], lane_ref, 1u, NQ, NKV, D, cap - 1u, cap, kv_modes[b], sc);
          std::memcpy(static_cast<std::uint16_t*>(qb.contents) + b * NQ * D, ql.contents, NQ * D * 2u);
          std::memcpy(static_cast<std::uint16_t*>(gb.contents) + b * NQ * D, gl.contents, NQ * D * 2u);
          std::copy(lane_ref.begin(), lane_ref.end(), ref.begin() + b * NQ * D);
          ld[b] = OxilAttnLaneDesc{kbs[b].gpuAddress, vbs[b].gpuAddress, b, cap, cap, 0u, 0u, kv_modes[b], 0u, 0u};
        }
        OxilAttnSplitCost cost{B, NQ, NKV, D, std::max(ctx.caps().gpu_cores, 16u), 4u, 64u, 8u, 128u, 1u, sc, 64.0f};
        OxilCommandStream st(use_m4, false); st.begin();
#if OXIL_HAS_METAL32_SDK
        id<MTLResidencySet> rs = make_temp_rset(dev, st, {qb, gb, ob, lanes_b, plan_b, po, pm, pl, kbs[0], kbs[1], kbs[2], vbs[0], vbs[1], vbs[2]});
#endif
        st.use_resources({kbs[0], kbs[1], kbs[2], vbs[0], vbs[1], vbs[2]}, MTLResourceUsageRead);
        st.set_pipeline(plan_pso); st.set_buffer(wr(lanes_b), 0u); st.set_buffer(wr(plan_b), 1u); st.set_bytes(&cost, sizeof(cost), 2u);
        st.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1)); st.barrier();
        bool ok = encode_univ_attn_nax_decode_indirect(st, wr(qb), wr(ob), wr(po), wr(pm), wr(pl), wr(lanes_b), wr(plan_b), wr(gb), D);
        if (ok) {
          st.barrier(); st.set_pipeline(ind_red);
          st.set_buffer(wr(po), 0u); st.set_buffer(wr(pm), 1u); st.set_buffer(wr(pl), 2u); st.set_buffer(wr(ob), 3u);
          st.set_buffer(wr(lanes_b), 4u); st.set_buffer(wr(plan_b), 5u); st.set_buffer(wr(gb), 6u);
          st.dispatch_indirect(wr(plan_b, offsetof(OxilAttnSplitsPlan, reduce_indirect)), MTLSizeMake(128, 1, 1));
        }
        st.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
        drop_temp_rset(rs);
#endif
        if (!ok || !check_bf16_parity(static_cast<const std::uint16_t*>(ob.contents), ref.data(), ref.size(), kTol)) dec_ok = false;
      }

      // 7. Mistral 5 DSA NAX decode Split-K smoke (T=1, NQ=16, D=256, kv_len=64, split_k=2, FP8 + TQ4)
      for (std::uint32_t kvm : {0u, 1u}) {
        if (!dec_ok) break;
        constexpr std::uint32_t T = 1u, NQ = 16u, D = 256u, CAP = 64u, POS = CAP - 1u, SP = 2u;
        const float sc = 1.0f / std::sqrt(float(D));
        id<MTLBuffer> qb = mk(NQ * D * 2u), ob = mk(NQ * D * 2u), kvb = mk(CAP * (kvm ? 288u : 528u));
        id<MTLBuffer> po = mk(NQ * SP * D * 4u), pm = mk(NQ * SP * 4u), pl = mk(NQ * SP * 4u);
        std::vector<float> qf(NQ * D), kd(CAP * D), vd(CAP * D), ref(NQ * D);
        auto* q16 = static_cast<std::uint16_t*>(qb.contents);
        for (std::size_t i = 0u; i < qf.size(); ++i) { q16[i] = f32_to_bf16(rng.next_f() * 0.45f); qf[i] = bf16_to_f32(q16[i]); }
        fill_m5_kv(rng, static_cast<std::uint8_t*>(kvb.contents), kd.data(), vd.data(), CAP, kvm);
        cpu_attn_oracle(qf.data(), kd.data(), vd.data(), nullptr, ref.data(), T, NQ, 1u, D, POS, CAP, sc);
        M5DsaNaxParams mp{T, POS, CAP, NQ, D, 4u, 128u, 2048u, kvm, 0u, sc, 0.04419417f, 1e-6f, SP, 0u, 0u};
        OxilCommandStream st(use_m4, false); st.begin();
#if OXIL_HAS_METAL32_SDK
        id<MTLResidencySet> rs = make_temp_rset(dev, st, {qb, ob, kvb, po, pm, pl});
#endif
        bool ok = encode_m5_dsa_attn_nax(st, wr(qb), wr(kvb), wr(ob), wr(ob), wr(po), wr(pm), wr(pl), mp);
        st.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
        drop_temp_rset(rs);
#endif
        if (!ok) { dec_ok = false; break; }
        const auto* pop = static_cast<const float*>(po.contents);
        const auto* pmp = static_cast<const float*>(pm.contents);
        const auto* plp = static_cast<const float*>(pl.contents);
        std::vector<std::uint16_t> red(NQ * D);
        for (std::uint32_t h = 0u; h < NQ; ++h) {
          float mm = -1e30f;
          for (std::uint32_t s = 0u; s < SP; ++s) if (plp[h * SP + s] > 0.0f) mm = std::max(mm, pmp[h * SP + s]);
          float lt = 0.0f;
          for (std::uint32_t s = 0u; s < SP; ++s) if (plp[h * SP + s] > 0.0f) lt += plp[h * SP + s] * std::exp(pmp[h * SP + s] - mm);
          if (!(lt > 0.0f) || !std::isfinite(lt)) { dec_ok = false; break; }
          for (std::uint32_t d = 0u; d < D; ++d) {
            float acc = 0.0f;
            for (std::uint32_t s = 0u; s < SP; ++s) {
              if (plp[h * SP + s] > 0.0f) acc += pop[(h * SP + s) * D + d] * std::exp(pmp[h * SP + s] - mm);
            }
            red[h * D + d] = f32_to_bf16(acc / lt);
          }
        }
        if (dec_ok && !check_bf16_parity(red.data(), ref.data(), ref.size(), 3e-3f)) dec_ok = false;
      }

      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      g_prefill_ok.store(pre_ok, std::memory_order_release);
      g_decode_ok.store(dec_ok, std::memory_order_release);
      if (!pre_ok || !dec_ok) {
        std::fprintf(stderr, "[oxil-metal] attn NAX selftest warning (%.2f ms): prefill=%d decode=%d\n", ms, int(pre_ok), int(dec_ok));
      }
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "[oxil-metal] attn NAX selftest disabled: %s\n", ex.what());
      g_prefill_ok.store(false, std::memory_order_release);
      g_decode_ok.store(false, std::memory_order_release);
    } catch (...) {
      g_prefill_ok.store(false, std::memory_order_release);
      g_decode_ok.store(false, std::memory_order_release);
    }
    } @catch (NSException* ex) {
      std::fprintf(stderr, "[oxil-metal] attn NAX selftest NSException: %s\n",
                   ex.reason ? ex.reason.UTF8String : "unknown");
      g_prefill_ok.store(false, std::memory_order_release);
      g_decode_ok.store(false, std::memory_order_release);
    }
    g_selftest_done.store(true, std::memory_order_release);
  }
}

}  // namespace

bool oxil_attn_nax_run_selftest() noexcept {
  std::call_once(g_selftest_once, run_selftest_impl);
  return g_prefill_ok.load(std::memory_order_acquire) && g_decode_ok.load(std::memory_order_acquire);
}
bool oxil_attn_nax_prefill_ok() noexcept {
  if (nax_attn_env_disabled()) return false;
  if (!g_selftest_done.load(std::memory_order_acquire)) std::call_once(g_selftest_once, run_selftest_impl);
  return g_prefill_ok.load(std::memory_order_acquire);
}
bool oxil_attn_nax_decode_ok() noexcept {
  if (nax_attn_env_disabled()) return false;
  if (!g_selftest_done.load(std::memory_order_acquire)) std::call_once(g_selftest_once, run_selftest_impl);
  return g_decode_ok.load(std::memory_order_acquire);
}

id<MTLComputePipelineState> get_attn_nax_pso(const char* fn_name, bool q4_act_is_f16) {
  auto& ctx = OxilContext::instance();
  if (!ctx.caps().has_metal4_nax || !fn_name) return nil;
  const std::string fn(fn_name);
  const std::string key = std::string("attn_nax_v1_") + fn + (q4_act_is_f16 ? "_f16" : "_bf16");
  if (id<MTLComputePipelineState> cached = ctx.find_pipeline(key)) return cached;
  const std::string* src = (fn.rfind("univ_flash_attn_prefill_nax_", 0) == 0) ? &prefill_nax_src()
      : ((fn.rfind("univ_flash_attn_decode_nax_", 0) == 0) ? &decode_nax_src() : &qm5_nax_src(q4_act_is_f16));
  return ctx.get_pipeline(key, src->c_str(), fn_name, 40u);
}

bool encode_univ_attn_nax_prefill(
    OxilCommandStream& stream, const BufRef& q_buf, const BufRef& k_cache, const BufRef& v_cache,
    const BufRef& direct_out, const BufRef& partial_out, const BufRef& partial_m, const BufRef& partial_l,
    const BufRef& attn_gate, const UnivAttnNaxParams& p) {
  if ((p.head_dim != 128u && p.head_dim != 256u) || p.kv_mode > 2u || p.n_kv == 0u || p.n_q == 0u) return false;
  static constexpr const char* kFns[2][3] = {
      {"univ_flash_attn_prefill_nax_d128_bf16", "univ_flash_attn_prefill_nax_d128_tq4", "univ_flash_attn_prefill_nax_d128_q4a"},
      {"univ_flash_attn_prefill_nax_d256_bf16", "univ_flash_attn_prefill_nax_d256_tq4", "univ_flash_attn_prefill_nax_d256_q4a"},
  };
  id<MTLComputePipelineState> pso = get_attn_nax_pso(kFns[p.head_dim == 256u ? 1 : 0][p.kv_mode]);
  if (!pso) return false;
  const std::uint32_t q_tiles = (p.M * (p.n_q / p.n_kv) + 31u) / 32u;
  const bool grid_1d = (p.pass_flags & kUnivAttnFlagGrid1DKvh) != 0u;
  stream.set_pipeline(pso);
  stream.set_buffer(q_buf, 0u); stream.set_buffer(k_cache, 1u); stream.set_buffer(v_cache, 2u);
  stream.set_buffer(direct_out, 3u); stream.set_buffer(partial_out, 4u); stream.set_buffer(partial_m, 5u);
  stream.set_buffer(partial_l, 6u); stream.set_bytes(&p, sizeof(p), 7u);
  stream.set_buffer(attn_gate.mtl_buf != 0u ? attn_gate : direct_out, 8u);
  stream.dispatch(grid_1d ? MTLSizeMake(q_tiles * p.n_kv, p.num_splits, 1u) : MTLSizeMake(p.num_splits, q_tiles, p.n_kv),
                  MTLSizeMake(p.head_dim == 128u ? 128u : 256u, 1u, 1u));
  return true;
}

bool encode_univ_attn_nax_decode(
    OxilCommandStream& stream, const BufRef& q_buf, const BufRef& k_cache, const BufRef& v_cache,
    const BufRef& direct_out, const BufRef& partial_out, const BufRef& partial_m, const BufRef& partial_l,
    const BufRef& attn_gate, const UnivAttnNaxParams& p) {
  if ((p.head_dim != 128u && p.head_dim != 256u) || p.kv_mode > 2u || p.n_kv == 0u) return false;
  const std::uint32_t total_q = p.M * (p.n_q / p.n_kv);
  const std::uint32_t mi = (total_q <= 16u) ? 0u : ((total_q <= 32u) ? 1u : 2u);
  const std::uint32_t m_tile = (mi == 0u) ? 16u : ((mi == 1u) ? 32u : 64u);
  static constexpr const char* kFns[2][3] = {
      {"univ_flash_attn_decode_nax_m16_d128", "univ_flash_attn_decode_nax_m32_d128", "univ_flash_attn_decode_nax_m64_d128"},
      {"univ_flash_attn_decode_nax_m16_d256", "univ_flash_attn_decode_nax_m32_d256", "univ_flash_attn_decode_nax_m64_d256"},
  };
  id<MTLComputePipelineState> pso = get_attn_nax_pso(kFns[p.head_dim == 256u ? 1 : 0][mi]);
  if (!pso) return false;
  stream.set_pipeline(pso);
  stream.set_buffer(q_buf, 0u); stream.set_buffer(k_cache, 1u); stream.set_buffer(v_cache, 2u);
  stream.set_buffer(direct_out, 3u); stream.set_buffer(partial_out, 4u); stream.set_buffer(partial_m, 5u);
  stream.set_buffer(partial_l, 6u); stream.set_bytes(&p, sizeof(p), 7u);
  stream.set_buffer(attn_gate.mtl_buf != 0u ? attn_gate : direct_out, 8u);
  stream.dispatch(MTLSizeMake(p.num_splits, (total_q + m_tile - 1u) / m_tile, p.n_kv), MTLSizeMake(256u, 1u, 1u));
  return true;
}

bool encode_univ_attn_nax_decode_indirect(
    OxilCommandStream& stream, const BufRef& q_buf, const BufRef& direct_out,
    const BufRef& partial_out, const BufRef& partial_m, const BufRef& partial_l,
    const BufRef& lanes_buf, const BufRef& plan_buf, const BufRef& attn_gate, std::uint32_t head_dim) {
  if (head_dim != 128u && head_dim != 256u) return false;
  id<MTLComputePipelineState> pso = get_attn_nax_pso(
      head_dim == 128u ? "univ_flash_attn_decode_nax_indirect_d128" : "univ_flash_attn_decode_nax_indirect_d256");
  if (!pso) return false;
  stream.set_pipeline(pso);
  stream.set_buffer(q_buf, 0u); stream.set_buffer(direct_out, 1u); stream.set_buffer(partial_out, 2u);
  stream.set_buffer(partial_m, 3u); stream.set_buffer(partial_l, 4u); stream.set_buffer(lanes_buf, 5u);
  stream.set_buffer(plan_buf, 6u); stream.set_buffer(attn_gate.mtl_buf != 0u ? attn_gate : direct_out, 7u);
  stream.dispatch_indirect(plan_buf, MTLSizeMake(256u, 1u, 1u));
  return true;
}

bool encode_qwen4_qsa_attn_nax(
    OxilCommandStream& stream, const BufRef& q_buf, const BufRef& k_main, const BufRef& k_scales,
    const BufRef& v_main, const BufRef& v_scales, const BufRef& top_blocks, const BufRef& out_direct,
    const BufRef& part_o, const BufRef& part_m, const BufRef& part_l, const BufRef& fused,
    const Q4QsaNaxParams& p, bool act_is_f16) {
  if (p.D != 256u || p.compress != 4 || p.NKV == 0u) return false;
  const bool sp_m = (p.has_sparse != 0), tq = (p.is_tq4 != 0u);
  const char* fn = sp_m ? (tq ? "oxil_q4_qsa_attn_nax_sparse_tq4" : "oxil_q4_qsa_attn_nax_sparse_bf16")
                        : (tq ? "oxil_q4_qsa_attn_nax_dense_tq4"  : "oxil_q4_qsa_attn_nax_dense_bf16");
  id<MTLComputePipelineState> pso = get_attn_nax_pso(fn, act_is_f16);
  if (!pso) return false;
  const std::uint32_t sp = static_cast<std::uint32_t>(std::max(p.splits, 1));
  const std::uint32_t z_cnt = sp_m ? (p.L * sp) : (((p.L * (p.NQ / p.NKV) + 31u) / 32u) * sp);
  stream.set_pipeline(pso);
  stream.set_buffer(q_buf, 0u); stream.set_buffer(k_main, 1u);
  stream.set_buffer(k_scales.mtl_buf != 0u ? k_scales : k_main, 2u);
  stream.set_buffer(v_main, 3u); stream.set_buffer(v_scales.mtl_buf != 0u ? v_scales : v_main, 4u);
  stream.set_buffer(top_blocks.mtl_buf != 0u ? top_blocks : out_direct, 5u);
  stream.set_buffer(out_direct, 6u);
  stream.set_buffer(part_o.mtl_buf != 0u ? part_o : out_direct, 7u);
  stream.set_buffer(part_m.mtl_buf != 0u ? part_m : out_direct, 8u);
  stream.set_buffer(part_l.mtl_buf != 0u ? part_l : out_direct, 9u);
  stream.set_bytes(&p, sizeof(p), 10u);
  stream.set_buffer(fused.mtl_buf != 0u ? fused : out_direct, 11u);
  stream.dispatch(MTLSizeMake(1u, p.NKV, z_cnt), MTLSizeMake(256u, 1u, 1u));
  return true;
}

bool encode_m5_dsa_attn_nax(
    OxilCommandStream& stream, const BufRef& q_in, const BufRef& kv_cache, const BufRef& topk_idx,
    const BufRef& out_bf16, const BufRef& part_o, const BufRef& part_m, const BufRef& part_l,
    const M5DsaNaxParams& p) {
  if (p.head_dim != 256u || p.n_heads != 16u || p.T == 0u) return false;
  const bool sparse = (p.use_sparse != 0u) && (p.total_kv > p.topk);
  const std::uint32_t sk = std::max(p.split_k, 1u);
  const char* fn = nullptr;
  std::uint32_t y_grid = 1u;
  if (sk > 1u && !sparse && p.T <= 4u) {
    fn = (p.T <= 1u) ? "oxil_m5_dsa_attn_nax_decode_m16"
       : ((p.T <= 2u) ? "oxil_m5_dsa_attn_nax_decode_m32" : "oxil_m5_dsa_attn_nax_decode_m64");
  } else if (sparse) {
    fn = (p.kv_mode == 0u) ? "oxil_m5_dsa_attn_nax_sparse_fp8" : "oxil_m5_dsa_attn_nax_sparse_tq4";
    y_grid = p.T;
  } else {
    fn = (p.kv_mode == 0u) ? "oxil_m5_dsa_attn_nax_dense_fp8" : "oxil_m5_dsa_attn_nax_dense_tq4";
    y_grid = (p.T + 1u) / 2u;
  }
  id<MTLComputePipelineState> pso = get_attn_nax_pso(fn);
  if (!pso) return false;
  stream.set_pipeline(pso);
  stream.set_buffer(q_in, 0u); stream.set_buffer(kv_cache, 1u);
  stream.set_buffer(topk_idx.mtl_buf != 0u ? topk_idx : out_bf16, 2u);
  stream.set_buffer(out_bf16, 3u);
  stream.set_buffer(part_o.mtl_buf != 0u ? part_o : out_bf16, 4u);
  stream.set_buffer(part_m.mtl_buf != 0u ? part_m : out_bf16, 5u);
  stream.set_buffer(part_l.mtl_buf != 0u ? part_l : out_bf16, 6u);
  stream.set_bytes(&p, sizeof(p), 7u);
  stream.dispatch(MTLSizeMake(sk, y_grid, 1u), MTLSizeMake(256u, 1u, 1u));
  return true;
}

}  // namespace oxil::metal
