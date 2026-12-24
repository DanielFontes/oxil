// Parity and cold-weight benchmark harness for the direct packed-weight QGEMM
// (driven by `tests/qgemm_direct.rs`).

#import "oxil_qgemm.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_qgemm.rs.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

// `QgemmCase::route`.
enum : std::uint32_t {
  kRouteAuto = 0,
  kRouteAutoSums = 1,
  kRouteLegacy = 2,
  kRouteDirectSums = 3,
  kRouteDirectInKernel = 4,
  kRouteSkinny = 5,
};
// `QgemmCase::flags` above the three dtype bits.
constexpr std::uint32_t kCaseArgmax = 8u;
constexpr std::uint32_t kCaseTightX = 16u;  // no readable rows past `M`
constexpr std::uint32_t kCaseStaleHandle = 32u;  // corrupt the handle: the dispatch must throw
constexpr std::uint32_t kCaseMetal3 = 64u;  // Metal 3 queue: the M1-M4 kernel paths

std::uint32_t route_variant(std::uint32_t route) {
  if (route == kRouteLegacy) return kQgemmVariantLegacy;
  if (route == kRouteDirectSums || route == kRouteDirectInKernel) return kQgemmVariantDirect;
  return (route == kRouteSkinny) ? 7u : 0u;
}

std::uint16_t pack16(float v, bool f16) {
  if (f16) {
    const __fp16 h = static_cast<__fp16>(v);
    std::uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
  }
  std::uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return static_cast<std::uint16_t>(u >> 16u);
}

double unpack16(std::uint16_t v, bool f16) {
  if (f16) {
    __fp16 h = 0;
    std::memcpy(&h, &v, 2);
    return static_cast<double>(h);
  }
  const std::uint32_t u = static_cast<std::uint32_t>(v) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return static_cast<double>(f);
}

// Weight row (real vocabulary id) behind output column `col`.
std::uint32_t weight_row(const QgemmCase& c, std::uint32_t col) {
  return (c.prefix_rows == 0u || col < c.prefix_rows)
      ? col : c.tail_start + (col - c.prefix_rows);
}

// Inverse of `weight_row`; `c.n` for ids outside the vocabulary.
std::uint32_t column_of(const QgemmCase& c, std::uint32_t id) {
  if (c.prefix_rows == 0u || c.prefix_rows >= c.n) return std::min(id, c.n);
  if (id < c.prefix_rows) return id;
  if (id < c.tail_start || id - c.tail_start >= c.n - c.prefix_rows) return c.n;
  return c.prefix_rows + (id - c.tail_start);
}

struct CaseBufs {
  id<MTLBuffer> x = nil, w = nil, s = nil, b = nil, y = nil;
  std::uint32_t w_rows = 0;
  std::uint64_t w_stride = 0, s_stride = 0;  // bytes per pool matrix
  std::uint32_t pool = 1;
};

CaseBufs make_case_bufs(const QgemmCase& c, std::uint32_t pool) {
  id<MTLDevice> dev = OxilContext::instance().device();
  CaseBufs bufs;
  const bool split = (c.prefix_rows != 0u && c.prefix_rows < c.n);
  bufs.w_rows = split ? std::max(c.prefix_rows, c.tail_start + (c.n - c.prefix_rows)) : c.n;
  bufs.pool = pool;
  const std::uint64_t w_bytes = static_cast<std::uint64_t>(bufs.w_rows) * c.k * c.bits / 8ULL;
  bufs.w_stride = (w_bytes + 255ULL) & ~255ULL;
  bufs.s_stride = (static_cast<std::uint64_t>(bufs.w_rows) * (c.k / c.gs) * 2ULL + 255ULL) & ~255ULL;
  const std::uint32_t x_rows =
      ((c.flags & kCaseTightX) != 0u) ? c.m : std::max(64u, (c.m + 63u) & ~63u);
  const std::uint32_t stride = (c.y_stride != 0u) ? c.y_stride : c.n;
  auto make = [&](std::uint64_t n) {
    id<MTLBuffer> buf = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("oxil-metal: qgemm harness allocation failed");
    return buf;
  };
  bufs.x = make(c.x_off + static_cast<std::uint64_t>(x_rows) * c.k * 2ULL);
  bufs.w = make(c.w_off + bufs.w_stride * pool);
  bufs.s = make(bufs.s_stride * pool);
  bufs.b = make(bufs.s_stride * pool);
  bufs.y = make(static_cast<std::uint64_t>(c.m) * stride * 2ULL * std::max(pool, 1u));

  std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
  auto next = [&]() {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>((rng >> 40) & 0xFFFFFFu) / static_cast<float>(1u << 23) - 1.0f;
  };
  auto* x = reinterpret_cast<std::uint16_t*>(static_cast<std::uint8_t*>(bufs.x.contents) + c.x_off);
  for (std::uint64_t i = 0; i < static_cast<std::uint64_t>(x_rows) * c.k; ++i) {
    x[i] = pack16(next() * 2.0f, (c.flags & 1u) != 0u);
  }
  auto* w = static_cast<std::uint8_t*>(bufs.w.contents);
  for (std::uint64_t i = 0; i < bufs.w.length; ++i) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    w[i] = static_cast<std::uint8_t>(rng >> 56);
  }
  auto* s = static_cast<std::uint16_t*>(bufs.s.contents);
  auto* b = static_cast<std::uint16_t*>(bufs.b.contents);
  const float unit = (c.bits == 8u) ? 0.001f : 0.01f;
  for (std::uint64_t i = 0; i < bufs.s.length / 2ULL; ++i) {
    s[i] = pack16(unit * (0.1f + std::fabs(next())), (c.flags & 2u) != 0u);
    b[i] = pack16(next() * 0.05f, (c.flags & 2u) != 0u);
  }
  if (c.tn != 0u && c.tn != 64u && c.tn != 128u) {
    throw std::invalid_argument("qgemm case: tile_n must be 0, 64, or 128");
  }
  if (c.peak > c.n) {
    throw std::invalid_argument("qgemm case: peak column out of bounds");
  }
  if (c.peak != 0u) {
    // Positive activations and one heavily scaled weight row make that row every row's argmax.
    for (std::uint64_t i = 0; i < static_cast<std::uint64_t>(x_rows) * c.k; ++i) {
      x[i] &= 0x7FFFu;
    }
    const std::uint64_t groups = c.k / c.gs;
    const std::uint64_t row = weight_row(c, c.peak - 1u);
    for (std::uint64_t g = 0; g < groups; ++g) {
      s[row * groups + g] = pack16(unit * 100.0f, (c.flags & 2u) != 0u);
    }
  }
  return bufs;
}

BufRef ref_of(id<MTLBuffer> buf, std::uint64_t off) {
  return OxilArena::wrap(buf, off, buf.length - off);
}

// Encodes dispatch `i` of the pool (with its own prepass when `sums` is null and wanted).
void encode_case(
    OxilCommandStream& stream, OxilArena& arena, const QgemmCase& c, const CaseBufs& bufs,
    std::uint32_t i, const QgemmRowSums* sums, const BufRef& arg_out) {
  const std::uint32_t at = i % bufs.pool;
  const std::uint32_t stride = (c.y_stride != 0u) ? c.y_stride : c.n;
  const BufRef x = ref_of(bufs.x, c.x_off);
  const BufRef w = ref_of(bufs.w, c.w_off + bufs.w_stride * at);
  const BufRef s = ref_of(bufs.s, bufs.s_stride * at);
  const BufRef b = ref_of(bufs.b, bufs.s_stride * at);
  if ((c.flags & kCaseArgmax) != 0u) {
    encode_lm_head_argmax_impl(
        stream, arena, x, w, s, b, c.m, c.n, c.k, c.bits, c.gs, arg_out, c.flags & 7u,
        (c.route == kRouteLegacy) ? kQgemmVariantLegacy : ((c.route == kRouteSkinny) ? 8u : 2u),
        nullptr, nullptr, sums,
        c.prefix_rows, c.tail_start);
    return;
  }
  const BufRef y = ref_of(bufs.y, static_cast<std::uint64_t>(at) * c.m * stride * 2ULL);
  if (c.route == kRouteDirectSums || c.route == kRouteDirectInKernel) {
    // Forced routes never fall back silently, so parity and timings really are the direct kernel.
    const QgemmParams params{c.m, c.n, c.k, c.gs, c.bits, c.prefix_rows, c.tail_start,
                             c.flags & 7u, c.y_stride, c.y_col_off, 0u, 0u};
    if (!try_encode_qgemm_direct(stream, x, w, s, b, y, params, sums, c.tn)) {
      throw std::runtime_error("qgemm case: direct route ineligible for this shape");
    }
    return;
  }
  encode_qgemm_impl(
      stream, arena, x, w, s, b, y, c.m, c.n, c.k, c.bits, c.gs, c.prefix_rows, c.tail_start,
      route_variant(c.route), nullptr, nullptr, c.flags & 7u, c.y_stride, c.y_col_off, sums, c.tn);
}

bool wants_sums(const QgemmCase& c) {
  return c.route == kRouteAutoSums || c.route == kRouteDirectSums;
}

// Allocates, encodes and runs one case; `bufs` and `arena` receive the results.
void run_case(const QgemmCase& c, const CaseBufs& bufs, OxilArena& arena) {
  OxilCommandStream stream((c.flags & kCaseMetal3) == 0u, /*attach_weights=*/false);
  stream.begin();
  auto raw = [](id<MTLBuffer> buf) {
    return reinterpret_cast<std::uint64_t>((__bridge void*)buf);
  };
  __attribute__((objc_precise_lifetime)) id res_guard = attach_ephemeral_residency_m4(
      stream, arena, nullptr,
      {raw(bufs.x), raw(bufs.w), raw(bufs.s), raw(bufs.b), raw(bufs.y)});
  (void)res_guard;
  QgemmRowSums sums{};
  if (wants_sums(c)) {
    sums = encode_qgemm_row_sums(
        stream, arena, ref_of(bufs.x, c.x_off), c.m, c.k, c.gs, (c.flags & 1u) != 0u);
    stream.barrier();
  }
  if ((c.flags & kCaseStaleHandle) != 0u) sums.gs *= 2u;
  encode_case(stream, arena, c, bufs, 0u, sums.valid ? &sums : nullptr,
              arena.shared_ref(0, static_cast<std::uint64_t>(c.m) * 4ULL));
  stream.commit_and_wait();
}

}  // namespace

rust::Vec<std::uint32_t> oxil_metal_qgemm_case_argmax_ids(const QgemmCase& c) {
  validate_qgemm_args(c.m, c.n, c.k, c.bits, c.gs);
  if ((c.flags & kCaseArgmax) == 0u) throw std::invalid_argument("qgemm case: not an argmax case");
  @autoreleasepool {
    const CaseBufs bufs = make_case_bufs(c, 1u);
    OxilArena arena(OxilContext::instance().device(), 64ULL << 20, 64ULL << 10);
    run_case(c, bufs, arena);
    rust::Vec<std::uint32_t> out;
    const auto* ids = static_cast<const std::uint32_t*>(arena.shared_ptr(0));
    for (std::uint32_t r = 0; r < c.m; ++r) out.push_back(ids[r]);
    return out;
  }
}

double oxil_metal_qgemm_case_parity(const QgemmCase& c) {
  validate_qgemm_args(c.m, c.n, c.k, c.bits, c.gs);
  @autoreleasepool {
    const bool argmax = (c.flags & kCaseArgmax) != 0u;
    const bool x_f16 = (c.flags & 1u) != 0u, w_f16 = (c.flags & 2u) != 0u,
               y_f16 = (c.flags & 4u) != 0u;
    const std::uint32_t stride = (c.y_stride != 0u) ? c.y_stride : c.n;
    if (c.y_col_off + c.n > stride) throw std::invalid_argument("qgemm case: y window overflow");
    CaseBufs bufs = make_case_bufs(c, 1u);
    constexpr std::uint16_t kSentinel = 0x7FABu;
    auto* y = static_cast<std::uint16_t*>(bufs.y.contents);
    std::fill(y, y + bufs.y.length / 2ULL, kSentinel);

    OxilArena arena(OxilContext::instance().device(), 64ULL << 20, 64ULL << 10);
    run_case(c, bufs, arena);

    // Dense FP64 reference over the dequantized weights (output-column order).
    std::vector<double> xd(static_cast<std::size_t>(c.m) * c.k), wd(static_cast<std::size_t>(c.n) * c.k),
        ref(static_cast<std::size_t>(c.m) * c.n);
    const auto* xp = reinterpret_cast<const std::uint16_t*>(
        static_cast<const std::uint8_t*>(bufs.x.contents) + c.x_off);
    for (std::size_t i = 0; i < xd.size(); ++i) xd[i] = unpack16(xp[i], x_f16);
    const auto* wp = static_cast<const std::uint8_t*>(bufs.w.contents) + c.w_off;
    const auto* sp = static_cast<const std::uint16_t*>(bufs.s.contents);
    const auto* bp = static_cast<const std::uint16_t*>(bufs.b.contents);
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(c.k) * c.bits / 8ULL;
    for (std::uint32_t col = 0; col < c.n; ++col) {
      const std::uint32_t src = weight_row(c, col);
      const std::uint8_t* row = wp + src * row_bytes;
      for (std::uint32_t j = 0; j < c.k; ++j) {
        std::uint32_t q = 0;
        for (std::uint32_t bit = 0; bit < c.bits; ++bit) {
          const std::uint64_t at = static_cast<std::uint64_t>(j) * c.bits + bit;
          q |= ((row[at >> 3] >> (at & 7u)) & 1u) << bit;
        }
        const std::size_t g = static_cast<std::size_t>(src) * (c.k / c.gs) + j / c.gs;
        wd[static_cast<std::size_t>(col) * c.k + j] =
            q * unpack16(sp[g], w_f16) + unpack16(bp[g], w_f16);
      }
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, c.m, c.n, c.k, 1.0, xd.data(), c.k,
                wd.data(), c.k, 0.0, ref.data(), c.n);

    if (argmax) {
      const auto* ids = static_cast<const std::uint32_t*>(arena.shared_ptr(0));
      double wrong = 0.0;
      for (std::uint32_t r = 0; r < c.m; ++r) {
        const double* row = ref.data() + static_cast<std::size_t>(r) * c.n;
        const double best = *std::max_element(row, row + c.n);
        const std::uint32_t col = column_of(c, ids[r]);
        if (col >= c.n || best - row[col] > 5e-3 * std::max(1.0, std::fabs(best))) wrong += 1.0;
      }
      return wrong;
    }
    double diff = 0.0, norm = 0.0;
    for (std::uint32_t r = 0; r < c.m; ++r) {
      for (std::uint32_t col = 0; col < stride; ++col) {
        const std::uint16_t got = y[static_cast<std::size_t>(r) * stride + col];
        const bool inside = col >= c.y_col_off && col < c.y_col_off + c.n;
        if (inside == (got == kSentinel)) {
          throw std::runtime_error("qgemm case: output window violated at r=" + std::to_string(r)
                                   + " c=" + std::to_string(col));
        }
        if (!inside) continue;
        const double want = ref[static_cast<std::size_t>(r) * c.n + col - c.y_col_off];
        const double d = unpack16(got, y_f16) - want;
        diff += d * d;
        norm += want * want;
      }
    }
    return std::sqrt(diff) / (std::sqrt(norm) + 1e-12);
  }
}

double oxil_metal_qgemm_case_bench(
    const QgemmCase& c, std::uint32_t concurrency, std::uint32_t iters) {
  validate_qgemm_args(c.m, c.n, c.k, c.bits, c.gs);
  if (concurrency == 0u || iters == 0u) throw std::invalid_argument("qgemm bench: zero count");
  @autoreleasepool {
    const std::uint64_t w_bytes = static_cast<std::uint64_t>(c.n) * c.k * c.bits / 8ULL;
    // Small shapes need long command buffers so submit overhead stays out of the per-dispatch time.
    const std::uint32_t kPerCb = (w_bytes <= (8ULL << 20)) ? 128u : 32u;
    const std::uint32_t pool = static_cast<std::uint32_t>(std::max<std::uint64_t>(
        concurrency, ((128ULL << 20) + w_bytes - 1ULL) / w_bytes));
    CaseBufs bufs = make_case_bufs(c, pool);
    OxilArena arena(OxilContext::instance().device(), 192ULL << 20, 64ULL << 10);
    OxilCommandStream stream(true, /*attach_weights=*/false);
    auto raw = [](id<MTLBuffer> buf) {
      return reinterpret_cast<std::uint64_t>((__bridge void*)buf);
    };
    std::vector<double> samples;
    samples.reserve(iters);
    std::uint32_t next = 0u;
    for (std::uint32_t it = 0; it < iters + 6u; ++it) {
      arena.reset_scratch();
      const auto t0 = std::chrono::steady_clock::now();
      stream.begin();
      __attribute__((objc_precise_lifetime)) id res_guard = attach_ephemeral_residency_m4(
          stream, arena, nullptr,
          {raw(bufs.x), raw(bufs.w), raw(bufs.s), raw(bufs.b), raw(bufs.y)});
      (void)res_guard;
      for (std::uint32_t d = 0; d < kPerCb; d += concurrency) {
        arena.reset_scratch();
        QgemmRowSums sums{};
        if (wants_sums(c)) {
          // One prepass per group of concurrent projections sharing `x`, then one barrier.
          sums = encode_qgemm_row_sums(
              stream, arena, ref_of(bufs.x, c.x_off), c.m, c.k, c.gs, (c.flags & 1u) != 0u);
          stream.barrier();
        }
        for (std::uint32_t j = 0; j < concurrency && d + j < kPerCb; ++j) {
          encode_case(stream, arena, c, bufs, next++, sums.valid ? &sums : nullptr,
                      arena.shared_ref(0, static_cast<std::uint64_t>(c.m) * 4ULL));
        }
        stream.barrier();
      }
      stream.commit_and_wait();
      const auto t1 = std::chrono::steady_clock::now();
      if (it >= 6u) {
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / kPerCb);
      }
    }
    std::sort(samples.begin(), samples.end());
    // Lower quartile: co-tenant GPU work only ever adds time.
    return samples[samples.size() / 4u];
  }
}

}  // namespace oxil::metal
