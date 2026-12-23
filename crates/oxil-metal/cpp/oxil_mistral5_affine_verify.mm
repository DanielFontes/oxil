// GPU vs FP32 CPU reference for the Mistral 5 affine paths, driven through the production
// encoders (`m5_encode_linear`, `m5_encode_lm_head_argmax`, `m5_encode_moe_routed_tail`).

#include "oxil_mistral5_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace oxil::metal {

namespace {

std::uint16_t to_bf16(float f) {
  std::uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

float from_bf16(std::uint16_t h) {
  const std::uint32_t u = std::uint32_t(h) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::uint16_t to_f16(float f) {
  const __fp16 h = static_cast<__fp16>(f);
  std::uint16_t u = 0u;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

float from_f16(std::uint16_t u) {
  __fp16 h = 0;
  std::memcpy(&h, &u, sizeof(h));
  return static_cast<float>(h);
}

struct Rng {
  std::uint64_t s;
  std::uint32_t next() {
    s ^= s << 13u;
    s ^= s >> 7u;
    s ^= s << 17u;
    return static_cast<std::uint32_t>(s >> 24u);
  }
  float unit() { return static_cast<float>(next() & 0xFFFFu) / 65535.0f - 0.5f; }
};

// Every buffer of one case, held resident by ONE long-lived residency set (as the engine does).
struct Bufs {
  id<MTLDevice> dev;
  std::vector<id<MTLBuffer>> all;
#if OXIL_HAS_METAL32_SDK
  id<MTLResidencySet> rset API_AVAILABLE(macos(15.0)) = nil;
#endif
  ~Bufs() {
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      if (rset) { [rset removeAllAllocations]; [rset commit]; rset = nil; }
    }
#endif
  }
  id<MTLBuffer> make(std::size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(bytes, 16u)
                                       options:MTLResourceStorageModeShared];
    std::memset(b.contents, 0, b.length);
    all.push_back(b);
    return b;
  }
};

void submit(OxilCommandStream& s, Bufs& bufs, void (^encode)(void)) {
  s.begin();
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) {
    if (OxilContext::instance().caps().has_residency_set) {
      if (!bufs.rset) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = 64;
        NSError* err = nil;
        bufs.rset = [bufs.dev newResidencySetWithDescriptor:desc error:&err];
        s.add_internal_residency(bufs.rset);
      }
      for (id<MTLBuffer> b : bufs.all) [bufs.rset addAllocation:b];
      [bufs.rset commit];
      s.use_residency_set(bufs.rset);
    }
  }
#endif
  s.use_resources(bufs.all, MTLResourceUsageRead | MTLResourceUsageWrite);
  encode();
  s.commit_and_wait();
}

// Random affine `[rows, cols]` matrix: packed GPU buffers plus its FP32 dequantization.
M5GpuLinear make_affine(
    Bufs& bufs, Rng& rng, std::uint32_t rows, std::uint32_t cols, std::uint32_t bits,
    std::uint32_t log2gs, bool f16, std::vector<float>& dense) {
  const std::uint32_t gs = 1u << log2gs;
  const std::size_t row_b = std::size_t(cols) * bits / 8u;
  M5GpuLinear lin;
  lin.out_dim = rows;
  lin.in_dim = cols;
  lin.format = kM5GpuLinearAffine;
  lin.sb_is_f16 = f16;
  lin.meta = bits | (log2gs << 4u) | (f16 ? 0x100u : 0u);
  lin.w_buf = bufs.make(rows * row_b);
  lin.s_buf = bufs.make(std::size_t(rows) * (cols / gs) * 2u);
  lin.b_buf = bufs.make(std::size_t(rows) * (cols / gs) * 2u);
  auto* w = static_cast<std::uint8_t*>(lin.w_buf.contents);
  auto* sc = static_cast<std::uint16_t*>(lin.s_buf.contents);
  auto* bi = static_cast<std::uint16_t*>(lin.b_buf.contents);
  // Power-of-two scales with integer biases in scale units keep every `q * s + b` exact in BF16 and
  // FP16, so parity measures layout correctness rather than the shared QGEMM's dequant rounding.
  dense.assign(std::size_t(rows) * cols, 0.0f);
  for (std::uint32_t r = 0u; r < rows; ++r) {
    for (std::uint32_t g = 0u; g < cols / gs; ++g) {
      const std::size_t gi = std::size_t(r) * (cols / gs) + g;
      const int exp = -static_cast<int>(bits) - static_cast<int>(rng.next() % 3u);
      const float s_raw = std::ldexp(1.0f, exp);
      const float zero = static_cast<float>(1u << (bits - 1u)) + static_cast<float>(rng.next() % 2u);
      const float b_raw = -zero * s_raw;
      sc[gi] = f16 ? to_f16(s_raw) : to_bf16(s_raw);
      bi[gi] = f16 ? to_f16(b_raw) : to_bf16(b_raw);
      const float sv = f16 ? from_f16(sc[gi]) : from_bf16(sc[gi]);
      const float bv = f16 ? from_f16(bi[gi]) : from_bf16(bi[gi]);
      for (std::uint32_t c = g * gs; c < (g + 1u) * gs; ++c) {
        const std::uint32_t q = rng.next() & ((1u << bits) - 1u);
        const std::size_t bit = std::size_t(c) * bits;
        const std::size_t at = r * row_b + (bit >> 3u);
        w[at] = static_cast<std::uint8_t>(w[at] | (q << (bit & 7u)));
        if ((bit & 7u) + bits > 8u) {
          w[at + 1u] = static_cast<std::uint8_t>(w[at + 1u] | (q >> (8u - (bit & 7u))));
        }
        dense[std::size_t(r) * cols + c] = std::fma(static_cast<float>(q), sv, bv);
      }
    }
  }
  return lin;
}

double row_dot(const std::vector<float>& w, std::uint32_t r, const std::uint16_t* x,
               std::uint32_t cols) {
  double acc = 0.0;
  for (std::uint32_t c = 0u; c < cols; ++c) {
    acc += double(w[std::size_t(r) * cols + c]) * double(from_bf16(x[c]));
  }
  return acc;
}

float relu2(double v) {
  // `m5_clamped_relu2`: ReLU of the BF16-rounded `16 * tanh(x / 16)`, squared.
  const float c = from_bf16(to_bf16(16.0f * std::tanh(static_cast<float>(v) / 16.0f)));
  const float r = std::max(c, 0.0f);
  return r * r;
}

struct RelL2 {
  double err = 0.0, ref = 0.0;
  void add(float got, float want) {
    err += double(got - want) * double(got - want);
    ref += double(want) * double(want);
  }
  double value() const { return ref > 0.0 ? std::sqrt(err / ref) : 1.0; }
};

id<MTLBuffer> random_bf16(Bufs& bufs, Rng& rng, std::size_t n) {
  id<MTLBuffer> b = bufs.make(n * 2u);
  auto* p = static_cast<std::uint16_t*>(b.contents);
  for (std::size_t i = 0u; i < n; ++i) p[i] = to_bf16(2.0f * rng.unit());
  return b;
}

// Trunk linears (BF16 / relu2 / FP32 outputs, qgemm and generic kernels) plus lm_head argmax.
double verify_linear(
    OxilCommandStream& stream, std::uint32_t bits, std::uint32_t log2gs, bool f16) {
  Rng rng{0x9E3779B97F4A7C15ULL + bits * 131u + log2gs};
  Bufs bufs{OxilContext::instance().device(), {}};
  const std::uint32_t N = 160u, K = 256u;
  std::vector<float> w;
  const M5GpuLinear lin = make_affine(bufs, rng, N, K, bits, log2gs, f16, w);
  const bool two_pass = OxilContext::instance().caps().has_metal32_bfloat;
  double worst = 0.0;
  for (const std::uint32_t T : {1u, 3u, 9u, 40u}) {
    id<MTLBuffer> x = random_bf16(bufs, rng, std::size_t(T) * K);
    const auto* xp = static_cast<const std::uint16_t*>(x.contents);
    id<MTLBuffer> y[3] = {bufs.make(T * N * 2u), bufs.make(T * N * 2u), bufs.make(T * N * 4u)};
    for (std::uint32_t mode = 0u; mode < 3u; ++mode) {
      const auto& psos = mistral5_psos();
      id<MTLBuffer> out = y[mode];
      submit(stream, bufs, ^{
        m5_encode_linear(stream, psos, x, 0u, lin, out, 0u, T, mode == 1u, mode == 2u, 16.0f);
      });
      RelL2 m;
      for (std::uint32_t t = 0u; t < T; ++t) {
        for (std::uint32_t n = 0u; n < N; ++n) {
          const double d = row_dot(w, n, xp + std::size_t(t) * K, K);
          const std::size_t i = std::size_t(t) * N + n;
          if (mode == 2u) {
            m.add(static_cast<const float*>(out.contents)[i], static_cast<float>(d));
          } else {
            // M3+ applies relu2 to the BF16 linear output (as MLX does); older GPUs fuse it.
            const float lin_out = two_pass ? from_bf16(to_bf16(static_cast<float>(d)))
                                           : static_cast<float>(d);
            const float want = (mode == 1u) ? relu2(lin_out) : static_cast<float>(d);
            m.add(from_bf16(static_cast<const std::uint16_t*>(out.contents)[i]),
                  from_bf16(to_bf16(want)));
          }
        }
      }
      worst = std::max(worst, m.value());
    }
    if (T > 4u) continue;
    id<MTLBuffer> blk_v = bufs.make(4u * 256u * 4u);
    id<MTLBuffer> blk_i = bufs.make(4u * 256u * 4u);
    id<MTLBuffer> ids = bufs.make(4u * 4u);
    const auto& psos = mistral5_psos();
    submit(stream, bufs, ^{
      m5_encode_lm_head_argmax(stream, psos, x, 0u, lin, blk_v, blk_i, ids, 0u, T, N);
    });
    for (std::uint32_t t = 0u; t < T; ++t) {
      double best = -1e300;
      for (std::uint32_t n = 0u; n < N; ++n) {
        best = std::max(best, row_dot(w, n, xp + std::size_t(t) * K, K));
      }
      const std::uint32_t got = static_cast<const std::uint32_t*>(ids.contents)[t];
      if (got >= N || best - row_dot(w, got, xp + std::size_t(t) * K, K) > 1e-3) return 1.0;
    }
  }
  return worst;
}

// Stacked experts through slot-parallel (`T = 1`), dedup (`T = 3`) and grouped (`T = 20`) paths.
double verify_moe(
    OxilCommandStream& stream, std::uint32_t bits, std::uint32_t log2gs, bool f16) {
  Rng rng{0xD1B54A32D192ED03ULL + bits * 977u + log2gs};
  constexpr std::uint32_t E = 4u, TOPK = 2u, LAT = 128u, INTER = 256u, D = 64u;
  double worst = 0.0;
  for (const std::uint32_t T : {1u, 3u, 20u}) {
    Bufs bufs{OxilContext::instance().device(), {}};
    struct GpuAffine { std::uint64_t w1, s1, b1, w2, s2, b2; std::uint32_t meta1, meta2; };
    id<MTLBuffer> eptrs = bufs.make(E * sizeof(GpuAffine));
    std::vector<std::vector<float>> w1(E), w2(E);
    for (std::uint32_t e = 0u; e < E; ++e) {
      const M5GpuLinear a = make_affine(bufs, rng, INTER, LAT, bits, log2gs, f16, w1[e]);
      const M5GpuLinear b = make_affine(bufs, rng, LAT, INTER, bits, log2gs, f16, w2[e]);
      static_cast<GpuAffine*>(eptrs.contents)[e] = GpuAffine{
          a.w_buf.gpuAddress, a.s_buf.gpuAddress, a.b_buf.gpuAddress,
          b.w_buf.gpuAddress, b.s_buf.gpuAddress, b.b_buf.gpuAddress, a.meta, b.meta};
    }
    Mistral5EngineImpl eng;
    eng.moe_num_experts = E;
    eng.moe_top_k = TOPK;
    eng.moe_latent_dim = LAT;
    eng.moe_inter_dim = INTER;

    M5ScratchLayout L{};
    std::size_t cursor = 0u;
    auto take = [&](std::size_t bytes) {
      const std::size_t at = cursor;
      cursor += (bytes + 255u) & ~std::size_t(255u);
      return at;
    };
    const std::size_t slots = std::size_t(T) * TOPK;
    L.ws0 = take(std::size_t(T) * LAT * 2u);
    L.ws1 = take(slots * LAT * 2u);
    L.ws2 = take(slots * INTER * 2u);
    L.ws7 = take(std::size_t(T) * LAT * 2u);
    L.ws9 = take(slots * 4u);
    L.ws10 = take(slots * 4u);
    L.ws11 = take(slots * 8u);
    L.ws12 = take(slots * 4u);
    L.dedup_eids = take(4096u * 4u);
    L.dedup_offs = take(4096u * 4u);
    L.dedup_slots = take(4096u * 4u);
    L.dedup_ind = take(1024u);
    eng.scratch_buf = bufs.make(cursor);
    auto* base = static_cast<std::uint8_t*>(eng.scratch_buf.contents);
    auto* x = reinterpret_cast<std::uint16_t*>(base + L.ws0);
    auto* ids = reinterpret_cast<std::uint32_t*>(base + L.ws9);
    auto* wts = reinterpret_cast<float*>(base + L.ws10);
    for (std::size_t i = 0u; i < std::size_t(T) * LAT; ++i) x[i] = to_bf16(2.0f * rng.unit());
    for (std::size_t i = 0u; i < slots; ++i) {
      ids[i] = static_cast<std::uint32_t>((i / TOPK + i % TOPK) % E);
      wts[i] = 1.0f + rng.unit();
    }

    M5GpuLinear up;
    up.out_dim = D;
    up.in_dim = LAT;
    up.w_buf = bufs.make(D * LAT * 2u);
    const M5BufRef norm{random_bf16(bufs, rng, LAT), 0u};
    id<MTLBuffer> routed = bufs.make(std::size_t(T) * D * 2u);
    const auto& psos = mistral5_psos();
    const Mistral5EngineImpl& ce = eng;
    id<MTLBuffer> table = eptrs;
    const M5GpuLinear* up_p = &up;
    const M5BufRef* norm_p = &norm;
    const M5ScratchLayout* lay = &L;
    submit(stream, bufs, ^{
      m5_encode_moe_routed_tail(
          stream, psos, ce, *up_p, *norm_p, table, kM5ExpertAffine, -1, -1, false, routed, 0u,
          *lay, T);
    });

    const auto* slot_out = reinterpret_cast<const std::uint16_t*>(base + L.ws1);
    RelL2 m;
    std::vector<std::uint16_t> mid(INTER);
    for (std::size_t sl = 0u; sl < slots; ++sl) {
      const std::uint32_t e = ids[sl];
      for (std::uint32_t r = 0u; r < INTER; ++r) {
        mid[r] = to_bf16(relu2(row_dot(w1[e], r, x + (sl / TOPK) * LAT, LAT)));
      }
      for (std::uint32_t r = 0u; r < LAT; ++r) {
        const float want = static_cast<float>(row_dot(w2[e], r, mid.data(), INTER)) * wts[sl];
        m.add(from_bf16(slot_out[sl * LAT + r]), from_bf16(to_bf16(want)));
      }
    }
    worst = std::max(worst, m.value());
  }
  return worst;
}

}  // namespace

float oxil_metal_m5_verify_affine() {
  @autoreleasepool {
    try {
      auto& ctx = OxilContext::instance();
      const bool m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
      OxilCommandStream stream(m4, false);
      double worst = 0.0;
      for (const std::uint32_t bits : {2u, 3u, 4u, 5u, 6u, 8u}) {
        for (const std::uint32_t log2gs : {5u, 6u, 7u}) {
          const bool f16 = ((bits + log2gs) % 2u) != 0u;
          const double lin = verify_linear(stream, bits, log2gs, f16);
          const double moe = verify_moe(stream, bits, log2gs, f16);
          if (!(lin < 1e-3) || !(moe < 1e-3)) {
            std::fprintf(stderr, "oxil-metal m5 affine parity q%u g%u: linear=%g moe=%g\n",
                         bits, 1u << log2gs, lin, moe);
          }
          worst = std::max({worst, lin, moe});
        }
      }
      return static_cast<float>(worst);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "oxil-metal m5 affine parity: %s\n", e.what());
      return 1.0f;
    }
  }
}

}  // namespace oxil::metal
