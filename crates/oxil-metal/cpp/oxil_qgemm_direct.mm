// Direct packed-weight NAX QGEMM: startup probe, row-sum prepass, encoders and eligibility.
// Also hosts the zero-copy raw dispatch entry points and their residency/validation helpers.

#import "oxil_qgemm.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#import "shaders/qgemm_m4_direct.hpp"
#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_qgemm.rs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace oxil::metal {

bool OxilContext::probe_direct_qgemm() {
  const char* no_dir = std::getenv("OXIL_NO_DIRECT_QGEMM");
  if (no_dir && no_dir[0] != '\0' && no_dir[0] != '0') return false;
  // `64 x 64 x 128` tile, `gs = 64` (two groups, so the ping-pong path runs), 4- and 8-bit.
  constexpr std::uint32_t kM = 64u, kN = 64u, kK = 128u, kGs = 64u, kGroups = kK / kGs;
  const auto to_bf16 = [](float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<std::uint16_t>(u >> 16u);
  };
  const auto from_bf16 = [](std::uint16_t v) {
    const std::uint32_t u = static_cast<std::uint32_t>(v) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  struct { std::uint32_t M, K, seg_n, w_row0, out_col0, y_stride, flags, tile_base, n_tiles; }
      dp{kM, kK, kN, 0u, 0u, kN, 0u, 0u, 0u};
  // Fail closed: neither a C++ nor an Objective-C exception may escape context construction.
  try {
    @autoreleasepool {
      @try {
        for (std::uint32_t bits : {4u, 8u}) {
          DirectConfig cfg;
          cfg.bits = bits;
          cfg.gs = kGs;
          cfg.tm = kM;
          cfg.tn = kN;
          cfg.sums_in_kernel = true;
          const std::string src = build_qgemm_direct_source(cfg);
          id<MTLComputePipelineState> pso = get_pipeline(
              "qdprobe1_b" + std::to_string(bits), src.c_str(), "oxil_qgemm_direct", 40u);
          const std::size_t w_bytes = std::size_t(kN) * kK * bits / 8u;
          auto make = [&](std::size_t n) {
            return [device_ newBufferWithLength:n options:MTLResourceStorageModeShared];
          };
          id<MTLBuffer> x = make(std::size_t(kM) * kK * 2u), w = make(w_bytes),
              sc = make(std::size_t(kN) * kGroups * 2u), bi = make(std::size_t(kN) * kGroups * 2u),
              y = make(std::size_t(kM) * kN * 2u);
          if (!x || !w || !sc || !bi || !y) return false;
          auto* xp = static_cast<std::uint16_t*>(x.contents);
          auto* wp = static_cast<std::uint8_t*>(w.contents);
          auto* sp = static_cast<std::uint16_t*>(sc.contents);
          auto* bp = static_cast<std::uint16_t*>(bi.contents);
          for (std::uint32_t i = 0; i < kM * kK; ++i) {
            xp[i] = to_bf16(static_cast<float>((i * 37u) % 101u) / 50.0f - 1.0f);
          }
          for (std::size_t i = 0; i < w_bytes; ++i) wp[i] = static_cast<std::uint8_t>(i * 149u + 11u);
          for (std::uint32_t i = 0; i < kN * kGroups; ++i) {
            sp[i] = to_bf16(0.001f * static_cast<float>(1u + i % 7u));
            bp[i] = to_bf16(0.01f * static_cast<float>(i % 5u) - 0.02f);
          }
          id<MTLCommandBuffer> cb = [queue_m3_ commandBuffer];
          id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
          [enc setComputePipelineState:pso];
          [enc setBuffer:x offset:0 atIndex:0];
          [enc setBuffer:w offset:0 atIndex:1];
          [enc setBuffer:sc offset:0 atIndex:2];
          [enc setBuffer:bi offset:0 atIndex:3];
          [enc setBuffer:y offset:0 atIndex:4];
          [enc setBytes:&dp length:sizeof(dp) atIndex:5];
          [enc setBuffer:x offset:0 atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32u * kDirectSimdgroups, 1, 1)];
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          if (cb.status != MTLCommandBufferStatusCompleted) return false;
          const auto* yp = static_cast<const std::uint16_t*>(y.contents);
          double diff = 0.0, norm = 0.0;
          for (std::uint32_t r = 0; r < kM; ++r) {
            for (std::uint32_t c = 0; c < kN; ++c) {
              double acc = 0.0;
              for (std::uint32_t j = 0; j < kK; ++j) {
                const std::uint32_t q = (bits == 8u) ? wp[c * kK + j]
                    : ((wp[c * (kK / 2u) + j / 2u] >> (4u * (j & 1u))) & 15u);
                const std::uint32_t g = c * kGroups + j / kGs;
                acc += double(from_bf16(xp[r * kK + j]))
                    * (double(q) * double(from_bf16(sp[g])) + double(from_bf16(bp[g])));
              }
              const double d = double(from_bf16(yp[r * kN + c])) - acc;
              diff += d * d;
              norm += acc * acc;
            }
          }
          if (!(std::sqrt(diff) <= 4e-3 * std::sqrt(norm))) {
            std::fprintf(stderr, "[oxil-metal] warn: direct %u-bit QGEMM probe mismatch; disabled\n", bits);
            return false;
          }
        }
        return true;
      } @catch (...) {
        std::fprintf(stderr, "[oxil-metal] warn: direct QGEMM probe raised; disabled\n");
        return false;
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[oxil-metal] warn: direct QGEMM unavailable: %s\n", e.what());
    return false;
  } catch (...) {
    return false;
  }
}

void validate_qgemm_args(
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits, std::uint32_t gs) {
  if (m == 0 || m > 1024 || n == 0 || k == 0 || (k % 64u) != 0) {
    throw std::invalid_argument("oxil-metal qgemm requires 1<=M<=1024, N>0, K%64==0");
  }
  if (!(bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8)) {
    throw std::invalid_argument("oxil-metal qgemm requires bits in {2,3,4,5,6,8}");
  }
  if (!(gs == 32 || gs == 64 || gs == 128 || gs == 256) || (k % gs) != 0u) {
    throw std::invalid_argument("oxil-metal qgemm requires group_size in {32,64,128,256} dividing K");
  }
}

id attach_ephemeral_residency_m4(
    OxilCommandStream& stream,
    const OxilArena& a0,
    const OxilArena* a1,
    std::initializer_list<std::uint64_t> extra_bufs) {
#if OXIL_HAS_METAL32_SDK
  if (!stream.using_metal4()) return nil;
  if (@available(macOS 15.0, *)) {
    MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
    desc.label = @"oxil.metal.qgemm.transient";
    desc.initialCapacity = 16;
    NSError* err = nil;
    id<MTLResidencySet> set = [OxilContext::instance().device()
        newResidencySetWithDescriptor:desc error:&err];
    if (!set) {
      throw std::runtime_error("oxil-metal: failed to create Metal 4 ephemeral residency set");
    }
    auto add_buf = [&](id<MTLBuffer> b) {
      if (!b) return;
      [set addAllocation:(b.heap != nil) ? static_cast<id<MTLAllocation>>(b.heap) : static_cast<id<MTLAllocation>>(b)];
    };
    add_buf(a0.private_buf()); add_buf(a0.shared_buf());
    if (a1) { add_buf(a1->private_buf()); add_buf(a1->shared_buf()); }
    stream.add_internal_residency(set);
    for (std::uint64_t raw : extra_bufs) {
      if (raw != 0ULL) add_buf((__bridge id<MTLBuffer>)reinterpret_cast<void*>(raw));
    }
    [set commit];
    stream.use_residency_set(set);
    return set;
  }
  return nil;
#else
  (void)stream; (void)a0; (void)a1; (void)extra_bufs;
  return nil;
#endif
}

void oxil_metal_qgemm_raw(
    std::uint64_t x_buf, std::uint64_t x_off,
    std::uint64_t w_buf, std::uint64_t w_off,
    std::uint64_t s_buf, std::uint64_t s_off,
    std::uint64_t b_buf, std::uint64_t b_off,
    std::uint64_t y_buf, std::uint64_t y_off,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    std::uint32_t prefix_rows, std::uint32_t tail_start,
    bool prefer_metal4) {
  validate_qgemm_args(m, n, k, bits, gs);
  if (x_buf == 0 || w_buf == 0 || s_buf == 0 || b_buf == 0 || y_buf == 0) {
    throw std::invalid_argument("oxil_metal_qgemm_raw requires non-null buffers");
  }
  if ((w_off % 16ULL) != 0ULL || (x_off % 8ULL) != 0ULL) {
    throw std::invalid_argument("oxil_metal_qgemm_raw requires 16B weight and 8B input alignment");
  }
  @autoreleasepool {
    const std::uint64_t m_pad = static_cast<std::uint64_t>((m + 7u) & ~7u);
    OxilArena arena(OxilContext::instance().device(), m_pad * k * 3ULL + m_pad * 4ULL + 4096ULL, 256ULL);
    OxilCommandStream stream(prefer_metal4, /*attach_weights=*/false);
    stream.begin();
    __attribute__((objc_precise_lifetime)) id res_guard =
        attach_ephemeral_residency_m4(stream, arena, nullptr, {x_buf, w_buf, s_buf, b_buf, y_buf});
    (void)res_guard;
    encode_qgemm_auto(
        stream, arena,
        BufRef{x_buf, x_off, 0}, BufRef{w_buf, w_off, 0},
        BufRef{s_buf, s_off, 0}, BufRef{b_buf, b_off, 0},
        BufRef{y_buf, y_off, 0},
        m, n, k, bits, gs, prefix_rows, tail_start);
    stream.commit_and_wait();
  }
}

rust::Vec<std::uint32_t> oxil_metal_lm_head_argmax_raw(
    std::uint64_t x_buf, std::uint64_t x_off,
    std::uint64_t w_buf, std::uint64_t w_off,
    std::uint64_t s_buf, std::uint64_t s_off,
    std::uint64_t b_buf, std::uint64_t b_off,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    bool prefer_metal4) {
  validate_qgemm_args(m, n, k, bits, gs);
  if (x_buf == 0 || w_buf == 0 || s_buf == 0 || b_buf == 0) {
    throw std::invalid_argument("oxil_metal_lm_head_argmax_raw requires non-null buffers");
  }
  if ((w_off % 16ULL) != 0ULL || (x_off % 8ULL) != 0ULL) {
    throw std::invalid_argument("oxil_metal_lm_head_argmax_raw requires 16B weight and 8B input alignment");
  }
  @autoreleasepool {
    const std::uint32_t n_tiles = (n + 15u) / 16u;
    const std::uint64_t row_sums_need = static_cast<std::uint64_t>(m) * (k / gs) * 4ULL;
    const std::uint64_t scratch_need =
        32ULL * k * 3ULL + row_sums_need + static_cast<std::uint64_t>(m) * n_tiles * 8ULL + 4096ULL;
    OxilArena arena(OxilContext::instance().device(), scratch_need, 4096ULL);
    OxilCommandStream stream(prefer_metal4, /*attach_weights=*/false);
    stream.begin();
    __attribute__((objc_precise_lifetime)) id res_guard =
        attach_ephemeral_residency_m4(stream, arena, nullptr, {x_buf, w_buf, s_buf, b_buf});
    (void)res_guard;
    encode_lm_head_argmax(
        stream, arena,
        BufRef{x_buf, x_off, 0}, BufRef{w_buf, w_off, 0},
        BufRef{s_buf, s_off, 0}, BufRef{b_buf, b_off, 0},
        m, n, k, bits, gs,
        arena.shared_ref(0, static_cast<std::uint64_t>(m) * 4ULL));
    stream.commit_and_wait();

    rust::Vec<std::uint32_t> out;
    out.reserve(m);
    const auto* ptr = static_cast<const std::uint32_t*>(arena.shared_ptr(0));
    for (std::uint32_t i = 0; i < m; ++i) out.push_back(ptr[i]);
    return out;
  }
}

namespace {

// From this activation width the staged-slot fold beats direct device reads at every `M`.
constexpr std::uint32_t kDirectSlotsMinK = 4096u;

id<MTLComputePipelineState> get_direct_pso(const DirectConfig& c) {
  // Lock-free per-thread lookup on the hot path (every field fits its own byte or bit).
  const std::uint64_t tag = c.bits | (std::uint64_t{c.gs} << 8u) | (std::uint64_t{c.tm} << 16u)
      | (std::uint64_t{c.tn} << 24u)
      | (std::uint64_t{c.x_f16} << 40u) | (std::uint64_t{c.w_f16} << 41u)
      | (std::uint64_t{c.sums_in_kernel} << 42u) | (std::uint64_t{c.argmax} << 43u)
      | (std::uint64_t{c.dyn_m} << 44u) | (std::uint64_t{c.tg_slots} << 45u);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  const auto it = tl_cache.find(tag);
  if (it != tl_cache.end()) return it->second;

  const std::string key = "qd2_" + std::to_string(tag);
  auto& ctx = OxilContext::instance();
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    const std::string src = build_qgemm_direct_source(c);
    pso = ctx.get_pipeline(key, src.c_str(), "oxil_qgemm_direct", 40u);
  }
  tl_cache.emplace(tag, pso);
  return pso;
}

id<MTLComputePipelineState> get_row_sums_pso(std::uint32_t gs, bool x_f16) {
  const std::string key = "qdrs1_g" + std::to_string(gs) + (x_f16 ? "_f16" : "_bf16");
  auto& ctx = OxilContext::instance();
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    const std::string src = build_qgemm_row_sums_source(gs, x_f16);
    pso = ctx.get_pipeline(key, src.c_str(), "oxil_qgemm_row_sums", 40u);
  }
  return pso;
}

// Mirrors the MSL `DirectParams`.
struct DirectParams {
  std::uint32_t M, K, seg_n, w_row0, out_col0, y_stride, flags, tile_base, n_tiles;
};

// A run of output columns backed by contiguous weight rows (split vocab yields two).
struct Segment {
  std::uint32_t w_row0, out_col0, count;
};

std::uint32_t split_segments(const QgemmParams& p, Segment (&seg)[2]) {
  if (p.prefix_rows == 0u || p.prefix_rows >= p.N) {
    seg[0] = {0u, 0u, p.N};
    return 1u;
  }
  seg[0] = {0u, 0u, p.prefix_rows};
  seg[1] = {p.tail_start, p.prefix_rows, p.N - p.prefix_rows};
  return 2u;
}

// Smallest tile covering `m`, capped at `max_tm`. Partial tiles use a dynamic extent, so this
// never depends on how much readable memory follows the activations.
std::uint32_t pick_tm(std::uint32_t m, std::uint32_t max_tm) {
  std::uint32_t tm = 8u;
  while (tm < m && tm < max_tm) tm *= 2u;
  return tm;
}

// 128-wide tiles help only the in-kernel-sum variant and the narrow-`K` fused argmax; with a
// row-sum handle, and for wide-`K` argmax (4.6 ms vs 3.7 ms at `K = 6656`), 64 is faster.
std::uint32_t pick_tn(
    std::uint32_t count, std::uint32_t tm, bool wide_tiles, std::uint32_t tn_override) {
  const std::uint32_t tn = (tn_override != 0u) ? tn_override
      : ((wide_tiles && count >= 4096u && tm <= 32u) ? 128u : 64u);
  return (count >= tn) ? tn : ((count >= 64u) ? 64u : 0u);
}

bool direct_shape_ok(
    const OxilCommandStream& stream, const BufRef& x, const BufRef& w, const QgemmParams& p) {
  return stream.using_metal4() && OxilContext::instance().caps().has_direct_qgemm
      && (p.bits == 4u || p.bits == 8u)
      && (p.group_size == 32u || p.group_size == 64u || p.group_size == 128u)
      && p.M > 0u && p.K > 0u && (p.K % 64u) == 0u && (p.K % p.group_size) == 0u
      && (w.offset % 8u) == 0u && (x.offset % 8u) == 0u;
}

void check_handle(const QgemmRowSums& h, const QgemmParams& p) {
  if (!h.valid || h.m != p.M || h.k != p.K || h.gs != p.group_size
      || h.x_is_f16 != ((p.flags & 1u) != 0u)) {
    throw std::invalid_argument("oxil-metal qgemm: row-sum handle does not match this dispatch");
  }
}

// Encodes every segment of `p` (all of which must hold >= 64 columns). `tile_vals`/`tile_ids`
// select the fused-argmax kernel. Returns argmax tile slots per row.
std::uint32_t encode_segments(
    OxilCommandStream& stream, const BufRef& x, const BufRef& w, const BufRef& s,
    const BufRef& b, const BufRef* y, const BufRef* tile_vals, const BufRef* tile_ids,
    const QgemmParams& p, std::uint32_t tm, std::uint32_t tn_override, const QgemmRowSums* sums) {
  Segment seg[2];
  const std::uint32_t n_seg = split_segments(p, seg);
  std::uint32_t tiles_total = 0u;
  const bool argmax = (tile_vals != nullptr);
  const bool wide_tiles = argmax ? p.K < kDirectSlotsMinK : sums == nullptr;
  const bool tg_slots = p.M > 16u || p.K >= kDirectSlotsMinK;
  for (std::uint32_t i = 0; i < n_seg; ++i) {
    const std::uint32_t tn = pick_tn(seg[i].count, tm, wide_tiles, tn_override);
    tiles_total += (seg[i].count + tn - 1u) / tn;
  }
  std::uint32_t tile_base = 0u;
  for (std::uint32_t i = 0; i < n_seg; ++i) {
    const std::uint32_t tn = pick_tn(seg[i].count, tm, wide_tiles, tn_override);
    const std::uint32_t n_tiles = (seg[i].count + tn - 1u) / tn;
    const DirectParams dp{
        p.M, p.K, seg[i].count, seg[i].w_row0,
        seg[i].out_col0 + (argmax ? 0u : p.y_col_off),
        (p.y_stride != 0u) ? p.y_stride : p.N,
        (p.flags & 4u) != 0u ? 1u : 0u,
        tile_base, tiles_total};
    stream.set_pipeline(get_direct_pso(DirectConfig{
        p.bits, p.group_size, tm, tn, (p.flags & 1u) != 0u, (p.flags & 2u) != 0u,
        sums == nullptr, argmax, (p.M % tm) != 0u, tg_slots || sums == nullptr}));
    stream.set_buffer(x, 0);
    stream.set_buffer(w, 1);
    stream.set_buffer(s, 2);
    stream.set_buffer(b, 3);
    if (argmax) {
      stream.set_buffer(*tile_vals, 4);
      stream.set_buffer(*tile_ids, 7);
    } else {
      stream.set_buffer(*y, 4);
    }
    stream.set_bytes(&dp, sizeof(dp), 5);
    // In-kernel sums never read buffer 6; bind `x` so the slot is always valid.
    stream.set_buffer(sums != nullptr ? sums->xs : x, 6);
    stream.dispatch(
        MTLSizeMake((p.M + tm - 1u) / tm, n_tiles, 1),
        MTLSizeMake(32u * kDirectSimdgroups, 1, 1));
    tile_base += n_tiles;
  }
  return tiles_total;
}

bool segments_fit(const QgemmParams& p) {
  Segment seg[2];
  const std::uint32_t n_seg = split_segments(p, seg);
  for (std::uint32_t i = 0; i < n_seg; ++i) {
    if (seg[i].count < 64u) return false;
  }
  return true;
}

}  // namespace

QgemmRowSums encode_qgemm_row_sums(
    OxilCommandStream& stream, OxilArena& arena, const BufRef& x,
    std::uint32_t m, std::uint32_t k, std::uint32_t gs, bool x_is_f16) {
  if (!stream.using_metal4() || !OxilContext::instance().caps().has_direct_qgemm
      || m == 0u || k == 0u || !(gs == 32u || gs == 64u || gs == 128u) || (k % gs) != 0u
      || (x.offset % 8u) != 0u) {
    return QgemmRowSums{};
  }
  const std::uint32_t groups = k / gs;
  const BufRef xs = arena.alloc_scratch(static_cast<std::uint64_t>(m) * groups * 4ULL);
  const std::uint32_t kg[2] = {k, groups};
  stream.set_pipeline(get_row_sums_pso(gs, x_is_f16));
  stream.set_buffer(x, 0);
  stream.set_buffer(xs, 1);
  stream.set_bytes(kg, sizeof(kg), 2);
  stream.dispatch(MTLSizeMake(groups, m, 1), MTLSizeMake(32, 1, 1));
  return QgemmRowSums{.xs = xs, .m = m, .k = k, .gs = gs, .valid = true, .x_is_f16 = x_is_f16};
}

bool try_encode_qgemm_direct(
    OxilCommandStream& stream, const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b,
    const BufRef& y, const QgemmParams& p, const QgemmRowSums* row_sums, std::uint32_t tn_override) {
  if (!direct_shape_ok(stream, x, w, p) || !segments_fit(p)) return false;
  if (row_sums != nullptr) check_handle(*row_sums, p);
  // In-kernel sums are recomputed by every column tile: only worth it for short row tiles.
  if (row_sums == nullptr && p.M > 16u) return false;
  const std::uint32_t tm = pick_tm(p.M, 64u);
  encode_segments(stream, x, w, s, b, &y, nullptr, nullptr, p, tm, tn_override, row_sums);
  return true;
}

std::uint32_t try_encode_lm_head_argmax_direct(
    OxilCommandStream& stream, OxilArena& arena, const BufRef& x, const BufRef& w,
    const BufRef& s, const BufRef& b, const QgemmParams& p, const QgemmRowSums* row_sums,
    BufRef& tile_vals, BufRef& tile_ids) {
  if (!direct_shape_ok(stream, x, w, p) || !segments_fit(p)) return 0u;
  if (row_sums != nullptr) check_handle(*row_sums, p);
  const std::uint32_t tm = pick_tm(p.M, 16u);
  // At most one extra (shifted) tile per segment over `N / 64`.
  const std::uint64_t slots = static_cast<std::uint64_t>(p.N / 64u + 2u);
  const std::uint64_t bytes = static_cast<std::uint64_t>(p.M) * slots * 4ULL;
  tile_vals = arena.alloc_scratch(bytes);
  tile_ids = arena.alloc_scratch(bytes);
  QgemmRowSums local{};
  if (row_sums == nullptr) {
    local = encode_qgemm_row_sums(
        stream, arena, x, p.M, p.K, p.group_size, (p.flags & 1u) != 0u);
    if (!local.valid) return 0u;
    stream.barrier();
    row_sums = &local;
  }
  return encode_segments(
      stream, x, w, s, b, nullptr, &tile_vals, &tile_ids, p, tm, 0u, row_sums);
}

bool qgemm_direct_preferred(
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits,
    bool has_sums) noexcept {
  // `M <= 2` stays on the QMV kernels and `M = 3..4` on the skinny kernel.
  if ((bits != 4u && bits != 8u) || k < kQgemmRoutedMinK || m < 5u) return false;
  // The skinny kernel also wins `M = 5..8` for 8-bit weights and for small-`N` 4-bit.
  if (m <= 8u && (bits == 8u || n <= 2048u)) return false;
  // Without a handle every column tile recomputes the sums in-kernel, which regresses on
  // Apple10 against high-occupancy 4 KB NAX (`occ16`); require a precomputed handle.
  if (!has_sums) return false;
  // Above 16 rows the shipping kernel ties or wins below `K = 4096`.
  return m <= 16u || k >= kDirectSlotsMinK;
}

void warmup_qgemm_direct_psos(std::uint32_t bits, std::uint32_t gs) {
  if (!OxilContext::instance().caps().has_direct_qgemm || (bits != 4u && bits != 8u)) return;
  if (!(gs == 32u || gs == 64u || gs == 128u)) return;
  (void)get_row_sums_pso(gs, false);
  auto warm = [&](std::uint32_t tm, std::uint32_t tn, bool ks, bool argmax, bool slots) {
    for (bool dyn_m : {false, true}) {
      (void)get_direct_pso(
          DirectConfig{bits, gs, tm, tn, false, false, ks, argmax, dyn_m, slots});
    }
  };
  for (std::uint32_t tm : {8u, 16u, 32u, 64u}) {
    warm(tm, 64u, false, false, true);  // handle, long rows or wide `K`
    if (tm > 16u) continue;
    warm(tm, 64u, false, false, false);  // handle, short rows, narrow `K`
    warm(tm, 64u, true, false, true);    // in-kernel sums
    warm(tm, 128u, true, false, true);
    warm(tm, 64u, false, true, false);  // fused argmax, narrow `K` (and short split tails)
    warm(tm, 128u, false, true, false);
    warm(tm, 64u, false, true, true);   // fused argmax, wide `K`
    warm(tm, 128u, false, true, true);  // fused argmax, M > 16 narrow `K` wide `N`
  }
}

bool oxil_metal_qgemm_direct_supported() {
  return OxilContext::instance().caps().has_direct_qgemm;
}

}  // namespace oxil::metal
