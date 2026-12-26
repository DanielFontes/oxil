#include "oxil_ane.hpp"
#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {
namespace {
using Clock = std::chrono::steady_clock;
using A = AneProjection;
constexpr unsigned intermediate = 19968;
constexpr unsigned gpu_cols = intermediate - A::channels;
constexpr unsigned grain = 256;

double elapsed(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// Match the GPU's scaled FP16 weight FMA before multiplying. The ANE
// activation is 1/64 of the GPU input, so restore that factor at the join.
constexpr const char* source = R"(
#include <metal_stdlib>
using namespace metal;
kernel void ane_pack(device const half* x, device const uchar* w,
                     device const ushort* scales, device const ushort* biases,
                     device half* ax, device half* aw, constant uint4& p,
                     uint i [[thread_position_in_grid]]) {
  if (i < p.x) ax[i] = x[i] * (1.0h / 64.0h);
  uint j = p.y + i;
  uint bit = j * p.z;
  uint byte = bit >> 3;
  uint q = uint(w[byte]);
  if ((bit & 7) + p.z > 8) q |= uint(w[byte + 1]) << 8;
  q = (q >> (bit & 7)) & ((1u << p.z) - 1u);
  ushort s = scales[j >> 6], b = biases[j >> 6];
  half scale = half((p.w ? float(as_type<half>(s)) : as_type<float>(uint(s) << 16)) * 64.0f);
  half bias = half((p.w ? float(as_type<half>(b)) : as_type<float>(uint(b) << 16)) * 64.0f);
  aw[i] = fma(half(q), scale, bias);
}
kernel void ane_join(device const half* y, device const float* unscale,
                     device ushort* up, constant uint4& p,
                     device const ushort* ref, device atomic_uint* counts,
                     uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint row = i / p.x;
  float v = float(y[i]) * (64.0f * unscale[row]);
  uint u = as_type<uint>(v);
  ushort candidate = ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  bool invalid = (as_type<ushort>(y[i]) & 0x7c00u) == 0x7c00u;
  bool replace = p.z && (invalid || candidate != ref[i]);
  uint bad = simd_sum(uint(invalid)), fixes = simd_sum(uint(replace));
  if (!lane) {
    if (bad) atomic_fetch_add_explicit(counts + 1, bad, memory_order_relaxed);
    if (fixes) atomic_fetch_add_explicit(counts, fixes, memory_order_relaxed);
  }
  up[row * p.y + p.y - p.x + i % p.x] = replace ? ref[i] : candidate;
}
)";

id<MTLBuffer> share(IOSurfaceRef surface) {
  id owner = (__bridge id)surface;
  auto b = [OxilContext::instance().device() newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(surface)
           length:IOSurfaceGetAllocSize(surface) options:MTLResourceStorageModeShared
           deallocator:^(void*, NSUInteger) { (void)owner; }];
  if (!b) throw std::runtime_error("ANE: cannot share IOSurface with Metal");
  return b;
}

} // namespace

double logit_kl(const std::vector<float>& p, const std::vector<float>& q) {
  const double a = *std::max_element(p.begin(), p.end()), b = *std::max_element(q.begin(), q.end());
  double sp = 0, sq = 0, delta = 0;
  for (size_t i = 0; i < p.size(); ++i) {
    const double x = p[i] - a, y = q[i] - b;
    const double w = std::exp(x);
    sp += w;
    sq += std::exp(y);
    delta += w * (x - y);
  }
  return delta / sp + std::log(sq / sp);
}
struct AneTrial {
  A ane;
  id<MTLBuffer> x, w, y, reference, counts;
  id<MTLComputePipelineState> pack, join;
  unsigned calls = 0;
  double ane_ms = 0;
  bool check = false;
  AneTrial() {
    ane.open();
    x = share(ane.x);
    w = share(ane.w);
    y = share(ane.y);
    auto& ctx = OxilContext::instance();
    reference = [ctx.device() newBufferWithLength:A::rows * A::channels * 2 options:MTLResourceStorageModePrivate];
    counts = [ctx.device() newBufferWithLength:8 options:MTLResourceStorageModeShared];
    if (!reference || !counts) throw std::runtime_error("ANE: cannot allocate comparison buffers");
    pack = ctx.get_pipeline("ane_pack", source, "ane_pack", 31u);
    join = ctx.get_pipeline("ane_join", source, "ane_join", 31u);
  }
};

void UnivEngineImpl::split_up(const UnivGpuLayer& layer, const BufRef& norm, const BufRef& px,
                              const BufRef& pu, const BufRef& gate, const BufRef& up) {
  auto& t = *ane_trial;
  const auto& l = layer.up_proj;
  auto& s = *stream;
  const unsigned p[] = {A::rows * A::hidden, gpu_cols * A::hidden, l.bits, unsigned(l.is_f16)};
  s.set_pipeline(t.pack);
  s.set_buffer(px, 0); s.set_buffer(l.w, 1); s.set_buffer(l.s, 2); s.set_buffer(l.b, 3);
  s.set_buffer(OxilArena::wrap(t.x, 0, t.x.length), 4);
  s.set_buffer(OxilArena::wrap(t.w, 0, t.w.length), 5);
  s.set_bytes(p, sizeof(p), 6);
  s.dispatch(MTLSizeMake(A::channels * A::hidden / grain, 1, 1), MTLSizeMake(grain, 1, 1));
  s.commit_and_wait();

  // Both devices own disjoint outputs. Start Metal asynchronously and let
  // the synchronous ANE request overlap the gate and leading up channels.
  s.begin();
  encode_univ_linear(s, *arena, norm, layer.gate_proj, gate, A::rows, &px, &pu);
  encode_qgemm_impl(s, *arena, norm, l.w, l.s, l.b, up, A::rows, gpu_cols, A::hidden,
                    l.bits, l.gs, 0, 0, 0, &px, &pu, l.is_f16 ? 2u : 0u, intermediate, 0,
                    nullptr, 0, glimmer_enabled("OXIL_UNIV_PREFILL_VEC"));
  if (t.check) {
    // Diagnostic replay of the offloaded columns using the original packed
    // weights and the same FP32 MMA reduction as the unsplit projection.
    const auto tail = [](BufRef b, std::uint64_t stride) {
      if (b.nbytes < intermediate * stride)
        throw std::runtime_error("ANE: truncated projection buffer");
      b.offset += gpu_cols * stride;
      b.nbytes = A::channels * stride;
      return b;
    };
    auto last = l;
    last.rows = A::channels;
    last.w = tail(l.w, A::hidden * l.bits / 8);
    last.s = tail(l.s, A::hidden / l.gs * 2);
    last.b = tail(l.b, A::hidden / l.gs * 2);
    encode_univ_linear(s, *arena, norm, last, OxilArena::wrap(t.reference, 0, t.reference.length),
                       A::rows, &px, &pu);
  }
  s.commit();
  const auto start = Clock::now();
  const bool ok = t.ane.evaluate();
  t.ane_ms += elapsed(start);
  s.wait_and_check_committed();
  if (!ok) throw std::runtime_error("ANE: evaluation failed");
  ++t.calls;
  s.begin();
  const unsigned shape[] = {A::channels, intermediate, unsigned(t.check), 0};
  s.set_pipeline(t.join);
  s.set_buffer(OxilArena::wrap(t.y, 0, t.y.length), 0);
  s.set_buffer(pu, 1); s.set_buffer(up, 2); s.set_bytes(shape, sizeof(shape), 3);
  s.set_buffer(OxilArena::wrap(t.reference, 0, t.reference.length), 4);
  s.set_buffer(OxilArena::wrap(t.counts, 0, t.counts.length), 5);
  s.dispatch(MTLSizeMake(A::channels * A::rows / grain, 1, 1), MTLSizeMake(grain, 1, 1));
}

bool oxil_metal_univ_compare_ane(std::uint64_t handle, rust::Slice<const std::uint32_t> tokens) {
  @autoreleasepool {
    auto& e = require_univ_engine(handle);
    std::lock_guard<std::mutex> lock(e.mu);
    auto& sl = e.active_slot();
    if (sl.kv_pos || !e.dflash.enabled || e.stream->using_metal4() ||
        OxilContext::instance().caps().apple_family != 7 || e.hidden_size != A::hidden ||
        e.intermediate_size != intermediate || e.num_layers != 52 || tokens.size() != A::rows ||
        std::any_of(tokens.begin(), tokens.end(), [&](auto id) { return id >= e.vocab_size; }))
      throw std::invalid_argument("ANE trial requires an empty M1 Glimmer 30B DFlash engine and 512 tokens");
    for (const auto& layer : e.layers) {
      const auto& l = layer.up_proj;
      if (l.cols != A::hidden || l.rows != intermediate || l.gs != 64 ||
          (l.bits != 4 && l.bits != 6 && l.bits != 8))
        throw std::invalid_argument("ANE trial requires affine Q4/Q6/Q8 group 64");
    }
    const auto* variant = std::getenv("GLIMMER_ANE_VARIANT");
    const bool check = !variant || std::strcmp(variant, "checked") == 0;
    if (!check && std::strcmp(variant, "scaled") != 0)
      throw std::invalid_argument("GLIMMER_ANE_VARIANT must be checked or scaled");
    const auto init = Clock::now();
    AneTrial trial;
    std::fprintf(stderr, "ANE setup %.2f ms\n", elapsed(init));
    struct Reset {
      UnivEngineImpl& engine;
      ~Reset() { engine.ane_trial = nullptr; engine.reset_slot_locked(engine.active_slot(), false); }
    } reset{e};
    std::vector<float> logits(e.vocab_size), ref;
    bool passed = true;
    unsigned round = 0;
    for (const bool hybrid : {false, true, false, true, true, false}) {
      e.reset_slot_locked(sl, false);
      e.ane_trial = hybrid ? &trial : nullptr;
      trial.calls = 0;
      trial.ane_ms = 0;
      trial.check = hybrid && check;
      auto* counts = static_cast<unsigned*>(trial.counts.contents);
      counts[0] = counts[1] = 0;
      const auto start = Clock::now();
      e.run_target_forward(tokens.data(), A::rows, true, true, true, logits.data(), nullptr, true);
      const double ms = elapsed(start);
      if (hybrid && trial.calls != e.num_layers) throw std::runtime_error("ANE: incomplete split");
      if (ref.empty()) ref = logits;
      const double kl = logit_kl(ref, logits);
      const auto best = [](const auto& v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
      const bool greedy = best(ref) == best(logits);
      const bool exact = std::memcmp(ref.data(), logits.data(), ref.size() * sizeof(float)) == 0;
      std::fprintf(stderr, "%s%s %.2f ms %.2f tok/s ANE calls=%u time=%.2f ms KL=%.9g greedy=%d exact=%d corrections=%u invalid=%u\n",
                   round++ < 2 ? "warmup " : "", trial.check ? "checked" : (hybrid ? "scaled" : "GPU"), ms,
                   A::rows * 1000.0 / ms, trial.calls, trial.ane_ms, kl, greedy, exact, counts[0], counts[1]);
      passed &= greedy && std::isfinite(kl) && std::abs(kl) <= 1e-6 && !counts[1] &&
                ((hybrid && !check) || exact);
    }
    return passed;
  }
}
} // namespace oxil::metal
