#include "oxil_ane.hpp"
#include "oxil_univ_runtime.hpp"
#include "oxil_splash_profile.hpp"
#include "shaders/glimmer_splash.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace oxil::metal {
std::int32_t oxil_metal_univ_splash_channels(std::uint64_t handle) {
  return require_univ_engine(handle).splash_channels.load();
}

std::uint64_t oxil_metal_univ_splash_layers(std::uint64_t handle) {
  return require_univ_engine(handle).splash_layers.load();
}

namespace {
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

constexpr unsigned M = 512, H = 6656, I = 19968;

BufRef ref(id<MTLBuffer> b) { return OxilArena::wrap(b, 0, b.length); }

id<MTLBuffer> buffer(unsigned bytes, MTLResourceOptions mode = MTLResourceStorageModePrivate) {
  auto b = [OxilContext::instance().device() newBufferWithLength:bytes options:mode];
  if (!b) throw std::runtime_error("Splash: allocation failed");
  return b;
}

id<MTLBuffer> view(IOSurfaceRef surface) {
  id owner = (__bridge id)surface;
  auto b = [OxilContext::instance().device() newBufferWithBytesNoCopy:IOSurfaceGetBaseAddress(surface)
           length:IOSurfaceGetAllocSize(surface) options:MTLResourceStorageModeShared
           deallocator:^(void*, NSUInteger) { (void)owner; }];
  if (!b) throw std::runtime_error("Splash: cannot share surface");
  return b;
}

struct Matrix {
  AneProjection program;
  id<MTLBuffer> x, y, sx, w[2], sw[2];
  Matrix(unsigned k, unsigned n) {
    program.open(k, n);
    x = view(program.x);
    y = view(program.y);
    sx = buffer(M * 4);
    w[0] = view(program.w);
    w[1] = view(program.alternate);
    for (auto& scale : sw) scale = buffer(n * 4);
  }
};

struct Pack { unsigned mode, width, stride, start, bits, f16, offset, gelu; };
} // namespace

// Calibration only. Preserve both the leading GPU projection and the
// rounded hybrid output before running the normal FFN on the same input.
struct SplashCheck {
  static constexpr unsigned groups = M*8;
  struct Sum { float difference, contribution, full, invalid; };
  id<MTLBuffer> part = buffer(M*H*2), split = buffer(M*H*2);
  id<MTLBuffer> sums;
  id<MTLComputePipelineState> measure =
      OxilContext::instance().get_pipeline("splash_measure", splash_source, "splash_measure");
  unsigned measured = 0;

  explicit SplashCheck(unsigned count)
      : sums(buffer(count*groups*sizeof(Sum), MTLResourceStorageModeShared)) {}

  SplashError worst(unsigned count) const {
    if (measured != count) throw std::runtime_error("incomplete Splash validation");
    SplashError error;
    const auto* data = static_cast<const Sum*>(sums.contents);
    for (unsigned li = 0; li < count; ++li) {
      double difference = 0, contribution = 0, full = 0;
      for (unsigned i = 0; i < groups; ++i) {
        const auto& v = data[li*groups+i];
        if (v.invalid != 0) throw std::runtime_error("nonfinite Splash validation output");
        difference += v.difference;
        contribution += v.contribution;
        full += v.full;
      }
      error.include(difference, contribution, full);
    }
    return error;
  }
};

void UnivEngineImpl::measure_splash(unsigned li, const BufRef& full) {
  auto& check = *splash_check;
  auto& s = *stream;
  constexpr auto bytes = SplashCheck::groups*sizeof(SplashCheck::Sum);
  s.set_pipeline(check.measure);
  s.set_buffer(full, 0); s.set_buffer(ref(check.part), 1); s.set_buffer(ref(check.split), 2);
  s.set_buffer(OxilArena::wrap(check.sums, li*bytes, bytes), 3);
  s.dispatch(MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
  s.barrier();
  ++check.measured;
}

struct SplashFfn {
  const unsigned n, gpu;
  Matrix gu, down;
  OxilCommandStream work;
  id<MTLBuffer> prefix, scales, biases, mma, unscale, fault;
  id<MTLComputePipelineState> pack, copy, join;
  unsigned completed = 0;
  unsigned slow_blocks = 0;
  double gpu_seconds = 0;
  NSString* profile_path = nil;

  // Submit the independent GPU work before waiting for the producer on
  // the CPU. The event also orders untracked buffers across command buffers.
  template<class Encode>
  bool overlap(UnivEngineImpl& engine, Matrix& matrix, unsigned bank, Encode encode) {
    auto& producer = *engine.stream;
    try {
      if (producer.using_metal4()) {
        producer.commit();
        work.wait_for(producer);
        work.begin();
        auto* slot = &engine.active_slot();
        engine.attach_residency_on(work, &slot, 1, true);
      } else {
        producer.commit_signal_m3();
        id<MTLEvent> event = nil;
        std::uint64_t value = 0;
        producer.pending_m3_event(&event, &value);
        work.begin(false, event, value);
      }
      encode(work);
      work.commit();
      producer.wait_and_check_committed();
      const bool ok = matrix.program.evaluate(bank);
      work.wait_and_check_committed();
      producer.begin();
      if (producer.using_metal4()) engine.attach_residency(true);
      return ok;
    } catch (...) {
      work.abort();
      throw;
    }
  }

  SplashFfn(unsigned channels, bool metal4)
      : n(channels), gpu(I-n), gu(H, 2*n), down(n, H), work(metal4) {
    if (metal4 != work.using_metal4()) throw std::runtime_error("Splash queue unavailable");
    auto& ctx = OxilContext::instance();
    pack = ctx.get_pipeline("splash_pack", splash_source, "splash_pack");
    copy = ctx.get_pipeline("splash_copy", splash_source, "splash_copy");
    join = ctx.get_pipeline("splash_join", splash_source, "splash_join");
    if (pack.threadExecutionWidth != 32 || pack.maxTotalThreadsPerThreadgroup < 256)
      throw std::runtime_error("Splash: unsupported SIMD layout");
    prefix = buffer(H * gpu);
    scales = buffer(H * gpu / 32);
    biases = buffer(H * gpu / 32);
    mma = buffer(M * gpu * 2);
    unscale = buffer(M * 4);
    fault = buffer(4, MTLResourceStorageModeShared);
    *static_cast<unsigned*>(fault.contents) = 0;
  }

  void quantize(OxilCommandStream& s, unsigned rows, Pack p, BufRef src, BufRef a,
                BufRef b, BufRef dst, BufRef units, unsigned bank) {
    s.set_pipeline(pack);
    s.set_buffer(src, 0); s.set_buffer(a, 1); s.set_buffer(b, 2);
    s.set_buffer(dst, 3); s.set_buffer(units, 4);
    s.set_buffer(ref(gu.sx), 5); s.set_buffer(ref(gu.sw[bank]), 6);
    s.set_buffer(ref(fault), 7); s.set_bytes(&p, sizeof(p), 8);
    s.dispatch(MTLSizeMake(rows, 1, 1), MTLSizeMake(256, 1, 1));
  }

  void stage(OxilCommandStream& s, const UnivGpuLayer& l, unsigned bank) {
    auto weights = [&](Matrix& m, const UnivGpuLinear& w, unsigned rows,
                       unsigned width, unsigned start, unsigned offset) {
      quantize(s, rows, {0, width, w.cols, start, w.bits, w.is_f16, offset, 0},
               w.w, w.s, w.b, ref(m.w[bank]), ref(m.sw[bank]), bank);
    };
    weights(gu, l.gate_proj, n, H, gpu*H, 0);
    weights(gu, l.up_proj, n, H, gpu*H, n);
    weights(down, l.down_proj, H, n, gpu, 0);
  }

  UnivGpuLinear compact(OxilCommandStream& s, UnivGpuLinear w) {
    auto leading = [&](BufRef input, id<MTLBuffer> output, unsigned stride, unsigned width) {
      const unsigned pitch[] = {stride, width};
      s.set_pipeline(copy);
      s.set_buffer(input, 0); s.set_buffer(ref(output), 1); s.set_bytes(pitch, sizeof(pitch), 2);
      s.dispatch(MTLSizeMake(H*pitch[1]/256, 1, 1), MTLSizeMake(256, 1, 1));
      return ref(output);
    };
    w.w = leading(w.w, prefix, I*w.bits/128, gpu*w.bits/128);
    // One 16-bit scale and bias per 64 columns, i.e. 512 columns per uint4.
    w.s = leading(w.s, scales, I/512, gpu/512);
    w.b = leading(w.b, biases, I/512, gpu/512);
    w.cols = gpu;
    return w;
  }
};

void UnivEngineImpl::collect_splash_buffers(std::vector<id<MTLBuffer>>& out) {
  auto& t = *splash;
  t.work.collect_internal_buffers(out);
  for (auto* p : {&t.gu, &t.down})
    out.insert(out.end(), {p->x, p->y, p->sx, p->w[0], p->w[1], p->sw[0], p->sw[1]});
  out.insert(out.end(), {t.prefix, t.scales, t.biases, t.mma, t.unscale, t.fault});
  if (splash_check)
    out.insert(out.end(), {splash_check->part, splash_check->split, splash_check->sums});
}

bool UnivEngineImpl::splash_ffn(unsigned li, const BufRef& norm, const BufRef& px, const BufRef& pu,
                                const BufRef& gate, const BufRef& up, const BufRef& output) {
  auto& t = *splash;
  auto& s = *stream;
  const auto& l = layers[li];
  const unsigned bank = li % 2;
  auto& gu = t.gu;
  auto& down = t.down;
  const BufRef out = splash_check ? ref(splash_check->split) : output;
  auto failed = [&]() {
    std::fprintf(stderr, "Splash: invalid ANE result at layer %u; reverting to GPU\n", li);
    if (t.profile_path) [NSFileManager.defaultManager removeItemAtPath:t.profile_path error:nil];
    splash.reset();
    splash_channels = 0;
    return false;
  };
  // The original normalized input and prescale are read-only until join.
  // A failed layer can therefore re-enter the regular FFN before residual/KV updates.
  if (!li) t.stage(s, l, bank);
  t.quantize(s, M, {1,H,H,0,0,0,0,0}, norm, norm, norm, ref(gu.x), ref(gu.sx), bank);
  UnivGpuLinear compact;
  const bool first = t.overlap(*this, gu, bank, [&](OxilCommandStream& w) {
    compact = t.compact(w, l.down_proj);
    encode_univ_linear(w, *arena, norm, l.gate_proj, gate, M, &px, &pu, t.gpu);
    encode_univ_linear(w, *arena, norm, l.up_proj, up, M, &px, &pu, t.gpu);
    w.barrier();
    const unsigned shape[] = {M, t.gpu, use_gelu_tanh ? 2u : 1u, 1u};
    w.set_pipeline(psos.gated_elem);
    w.set_buffer(gate, 0); w.set_buffer(up, 1); w.set_buffer(gate, 2);
    w.set_buffer(ref(t.mma), 3); w.set_buffer(ref(t.unscale), 4); w.set_bytes(shape, sizeof(shape), 5);
    w.dispatch(MTLSizeMake(1, M, 1), MTLSizeMake(256, 1, 1));
  });
  if (!first) return failed();
  t.quantize(s, M, {2,t.n,2*t.n,0,0,0,0,use_gelu_tanh}, ref(gu.y), norm, norm,
             ref(down.x), ref(down.sx), bank);
  const bool second = t.overlap(*this, down, bank, [&](OxilCommandStream& w) {
    const auto mx = ref(t.mma), scale = ref(t.unscale);
    encode_univ_linear(w, *arena, gate, compact, out, M, &mx, &scale);
    // While the ANE consumes bank i, pack the next layer into the opposite bank.
    if (li+1 < num_layers) t.stage(w, layers[li+1], bank^1u);
  });
  if (!second || *static_cast<unsigned*>(t.fault.contents)) return failed();
  if (splash_check) {
    const unsigned pitch[] = {H/8, H/8};
    s.set_pipeline(t.copy);
    s.set_buffer(out, 0); s.set_buffer(ref(splash_check->part), 1); s.set_bytes(pitch, sizeof(pitch), 2);
    s.dispatch(MTLSizeMake(M*H/8/256, 1, 1), MTLSizeMake(256, 1, 1));
    s.barrier();
  }
  s.set_pipeline(t.join);
  s.set_buffer(ref(down.y), 0); s.set_buffer(ref(down.sx), 1); s.set_buffer(ref(down.sw[bank]), 2);
  s.set_buffer(out, 3); s.set_buffer(ref(t.fault), 4);
  s.dispatch(MTLSizeMake(M*H/256, 1, 1), MTLSizeMake(256, 1, 1));
  s.commit_and_wait();
  s.begin();
  if (s.using_metal4()) attach_residency(true);
  if (*static_cast<unsigned*>(t.fault.contents)) return failed();
  ++t.completed;
  if (t.gpu_seconds) ++splash_layers;
  // During validation the regular FFN provides the reference and feeds
  // the next layer so there is no accumulated upstream quantization error.
  return splash_check == nullptr;
}

void UnivEngineImpl::observe_splash(double seconds) {
  if (!splash || !splash->gpu_seconds) return;
  auto& t = *splash;
  t.slow_blocks = seconds > 1.15*t.gpu_seconds ? t.slow_blocks+1 : 0;
  if (t.slow_blocks >= 3) {
    std::fprintf(stderr, "Splash: three slow blocks; retiring split and invalidating profile\n");
    if (t.profile_path) [NSFileManager.defaultManager removeItemAtPath:t.profile_path error:nil];
    splash.reset();
    splash_channels = 0;
  }
}

void UnivEngineImpl::calibrate_splash(const UnivInitDesc& desc, const std::string& cache) {
  splash_channels = 0;
  const auto supported = [](const UnivGpuLinear& w, unsigned rows, unsigned cols) {
    return w.present && !w.is_ggml && w.rows == rows && w.cols == cols && w.gs == 64 &&
           (w.bits == 4 || w.bits == 6 || w.bits == 8) &&
           w.w.nbytes >= rows*cols*w.bits/8 && w.s.nbytes >= rows*cols/32 && w.b.nbytes >= rows*cols/32;
  };
  if (OxilContext::instance().caps().apple_family != 7 ||
      hidden_size != H || intermediate_size != I || num_layers != 52 || !dflash.enabled || vocab_size < 1100 ||
      arena->private_capacity() < (256ULL<<20) ||
      !std::all_of(layers.begin(), layers.end(), [&](const auto& l) {
        return supported(l.gate_proj,I,H) && supported(l.up_proj,I,H) && supported(l.down_proj,H,I);
      })) {
    std::fprintf(stderr, "Splash: unsupported hardware or model; using GPU\n");
    return;
  }
  // Keep calibration independent of user prompts and caches.
  @autoreleasepool {
    NSString* path = splash_path(*this, desc, cache);
    try {
      if (auto saved = load_splash(path, stream->using_metal4())) {
        if (saved->channels) {
          splash = std::make_shared<SplashFfn>(saved->channels, stream->using_metal4());
          splash->gpu_seconds = saved->gpu;
          splash->profile_path = path;
          splash_channels = saved->channels;
        }
        std::fprintf(stderr, "Splash: cached %u/%u ANE channels\n", saved->channels, I);
        return;
      }
      std::uint32_t tokens[M];
      for (unsigned i = 0; i < M; ++i) tokens[i] = 100 + i*31 % 997;
      // Keep calibration KV capacity, sliding window contents and draft ring
      // private. Resetting positions alone leaves a different first-request layout.
      auto trial = alloc_slot(active_slot_id, M, true);
      auto& slot = slots.at(active_slot_id);
      slot.swap(trial);
      struct Restore {
        UnivEngineImpl& engine;
        std::unique_ptr<UnivSessionSlot>& original;
        ~Restore() {
          engine.splash_check = nullptr;
          engine.reset_slot_locked(engine.active_slot(), false);
          engine.res_cache.clear();
          engine.slots.at(engine.active_slot_id).swap(original);
        }
      } restore{*this, trial};
      std::vector<float> gold(vocab_size), result(vocab_size);
      auto run = [&](std::vector<float>& logits) {
        reset_slot_locked(active_slot(), false);
        const auto start = std::chrono::steady_clock::now();
        run_target_forward(tokens, M, true, true, true, logits.data(), nullptr, true);
        return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
      };
      run(gold); // warm GPU pipelines
      const double base = run(gold);
      SplashProfile best{0, base, base, {}};
      std::shared_ptr<SplashFfn> selected;
      for (unsigned n : {4096u, 6144u}) {
        @autoreleasepool {
          splash = std::make_shared<SplashFfn>(n, stream->using_metal4());
          const double seconds = run(result);
          if (!splash || splash->completed != num_layers)
            throw std::runtime_error("incomplete ANE calibration");
          const double kl = logit_kl(gold, result);
          const auto top = [](const auto& v) { return std::max_element(v.begin(),v.end()) - v.begin(); };
          const bool greedy = top(gold) == top(result);
          std::fprintf(stderr, "Splash: %u/%u GPU %.2f hybrid %.2f tok/s KL %.9g greedy=%d\n",
                       n, I, M/base, M/seconds, kl, greedy);
          if (!std::isfinite(kl)) throw std::runtime_error("nonfinite Splash logits");
          SplashCheck check(num_layers);
          splash_check = &check;
          run(result);
          splash_check = nullptr;
          if (!splash || result != gold) throw std::runtime_error("Splash GPU reference mismatch");
          const auto error = check.worst(num_layers);
          std::fprintf(stderr, "Splash: %u worst RMS ANE %.4f%% FFN %.4f%% across %u layers\n",
                       n, 100*error.ane, 100*error.ffn, num_layers);
          const SplashProfile candidate{n, base, seconds, error, kl, greedy};
          if (stream->using_metal4() && !candidate.parity()) {
            std::fprintf(stderr, "Splash: %u rejected by Metal 4 KL/greedy parity check\n", n);
          } else if (candidate.acceptable() && seconds < best.hybrid) {
            selected = splash;
            best = candidate;
          }
          splash.reset();
        }
      }
      splash = std::move(selected);
      if (splash) {
        splash->gpu_seconds = base;
        splash->profile_path = path;
        splash_channels = splash->n;
      }
      save_splash(path, best);
      std::fprintf(stderr, "Splash: selected %u/%u ANE channels\n", splash ? splash->n : 0, I);
    } catch (const std::exception& e) {
      splash.reset();
      splash_channels = 0;
      if (path) [NSFileManager.defaultManager removeItemAtPath:path error:nil];
      std::fprintf(stderr, "Splash: %s; using GPU\n", e.what());
    }
  }
}
} // namespace oxil::metal
