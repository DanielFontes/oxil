#import "oxil_perf_diag.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#import "oxil_qgemm.hpp"
#include "oxil-metal/src/ffi.rs.h"

#import <Foundation/Foundation.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

const char* thermal_state_label(NSProcessInfoThermalState st) noexcept {
  switch (st) {
    case NSProcessInfoThermalStateNominal: return "nominal";
    case NSProcessInfoThermalStateFair: return "fair";
    case NSProcessInfoThermalStateSerious: return "serious";
    case NSProcessInfoThermalStateCritical: return "critical";
    default: return "unknown";
  }
}

inline std::uint16_t f32_to_bf16_diag(float v) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

inline float bf16_to_f32_diag(std::uint16_t b) noexcept {
  std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float v = 0.0f;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

id attach_diag_residency_m4(OxilCommandStream& stream, OxilArena& arena) {
#if OXIL_HAS_METAL4_SDK
  if (!stream.using_metal4()) return nil;
  if (@available(macOS 26.0, *)) {
    MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
    rdesc.initialCapacity = 8;
    NSError* err = nil;
    id<MTLResidencySet> rset =
        [OxilContext::instance().device() newResidencySetWithDescriptor:rdesc error:&err];
    if (rset) {
      if (arena.private_buf()) [rset addAllocation:arena.private_buf()];
      if (arena.shared_buf()) [rset addAllocation:arena.shared_buf()];
      stream.add_internal_residency(rset);
      [rset commit];
      stream.use_residency_set(rset);
    }
    return rset;
  }
#endif
  (void)stream;
  (void)arena;
  return nil;
}

}  // namespace

PerfDiagRaw oxil_metal_perf_diag_snapshot() {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    const auto& c = ctx.caps();
    const PerfCountersSnap p = OxilPerfCounters::instance().snapshot();
    NSProcessInfo* pi = NSProcessInfo.processInfo;
    const char* therm = thermal_state_label(pi.thermalState);
    const bool lpm = pi.lowPowerModeEnabled ? true : false;
    return PerfDiagRaw{
        .apple_family = c.apple_family,
        .gpu_cores = c.gpu_cores,
        .working_set_bytes = c.recommended_working_set_bytes,
        .hw_working_set_bytes = ctx.hw_working_set_bytes(),
        .weight_residency_bytes = ctx.resident_weight_bytes(),
        .max_residency_bytes = ctx.max_residency_bytes(),
        .residency_capped = ctx.weight_residency_capped(),
        .residency_pinned = ctx.residency_pinned(),
        .m4_feedback_enabled = p.m4_feedback_enabled,
        .thermal_state = rust::String(therm),
        .low_power_mode = lpm,
        .cb_commits = p.cb_commits,
        .cb_gpu_timed_commits = p.cb_gpu_timed_commits,
        .cb_mean_wait_ms = p.cb_mean_wait_ms,
        .cb_mean_gpu_ms = p.cb_mean_gpu_ms,
        .cb_overhead_ms = p.cb_overhead_ms,
        .cb_max_wait_ms = p.cb_max_wait_ms,
    };
  }
}

// Verifies exact Metal 4 vs Metal 3 parity when `w`, `scales`, and `biases` offsets satisfy
// `offset % 16 == 8` (exact condition hit on 24 GB Macs when `min_nocopy_align == 8`, Issue #67).
double oxil_metal_verify_offset8_parity(
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits, std::uint32_t gs) {
  @autoreleasepool {
    id<MTLDevice> dev = OxilContext::instance().device();
    const std::uint64_t x_bytes = static_cast<std::uint64_t>(m) * k * 2ULL;
    const std::uint64_t w_bytes = static_cast<std::uint64_t>(n) * k * bits / 8ULL;
    const std::uint64_t sb_bytes = static_cast<std::uint64_t>(n) * (k / gs) * 2ULL;
    const std::uint64_t y_bytes = static_cast<std::uint64_t>(m) * n * 2ULL;

    // Deliberately shift `w`, `s`, and `b` by +8 bytes past 256-byte boundaries (`offset % 16 == 8`).
    const std::uint64_t off_x = 0ULL;
    const std::uint64_t off_w = ((off_x + x_bytes + 255ULL) & ~255ULL) + 8ULL;
    const std::uint64_t off_s = ((off_w + w_bytes + 255ULL) & ~255ULL) + 8ULL;
    const std::uint64_t off_b = ((off_s + sb_bytes + 255ULL) & ~255ULL) + 8ULL;
    const std::uint64_t off_y_m3 = (off_b + sb_bytes + 255ULL) & ~255ULL;
    const std::uint64_t off_y_m4 = (off_y_m3 + y_bytes + 255ULL) & ~255ULL;
    const std::uint64_t off_arg_m3 = (off_y_m4 + y_bytes + 255ULL) & ~255ULL;
    const std::uint64_t off_arg_m4 = (off_arg_m3 + 256ULL + 255ULL) & ~255ULL;
    const std::uint64_t total_shared = off_arg_m4 + 4096ULL;

    const std::uint64_t m_pad = static_cast<std::uint64_t>((m + 7u) & ~7u);
    const std::uint64_t priv_bytes =
        m_pad * k * 4ULL + static_cast<std::uint64_t>(m) * ((n + 15u) / 16u) * 8ULL + (1ULL << 20);
    OxilArena arena(dev, priv_bytes, total_shared);

    auto* x_ptr = static_cast<std::uint16_t*>(arena.shared_ptr(off_x));
    auto* w_ptr = static_cast<std::uint8_t*>(arena.shared_ptr(off_w));
    auto* s_ptr = static_cast<std::uint16_t*>(arena.shared_ptr(off_s));
    auto* b_ptr = static_cast<std::uint16_t*>(arena.shared_ptr(off_b));

    std::uint64_t rng = 0x67000008CAFEBABEULL ^ (std::uint64_t(m) << 32) ^ n;
    auto next_f = [&]() -> float {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      return (static_cast<float>((rng >> 40) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f;
    };
    for (std::uint32_t i = 0; i < m * k; ++i) x_ptr[i] = f32_to_bf16_diag(next_f() * 1.5f);
    for (std::uint64_t i = 0; i < w_bytes; ++i) {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      w_ptr[i] = static_cast<std::uint8_t>(rng >> 56);
    }
    const std::uint32_t ng = k / gs;
    for (std::uint32_t i = 0; i < n * ng; ++i) {
      s_ptr[i] = f32_to_bf16_diag(0.001f + 0.02f * std::abs(next_f()));
      b_ptr[i] = f32_to_bf16_diag(next_f() * 0.04f);
    }

    auto run_one = [&](bool use_m4, std::uint64_t y_off, std::uint64_t arg_off) {
      arena.reset_scratch();
      OxilCommandStream st(use_m4, /*attach_weights=*/false);
      st.begin();
      __attribute__((objc_precise_lifetime)) id rg = attach_diag_residency_m4(st, arena);
      (void)rg;
      encode_qgemm_auto(
          st, arena,
          arena.shared_ref(off_x, x_bytes), arena.shared_ref(off_w, w_bytes),
          arena.shared_ref(off_s, sb_bytes), arena.shared_ref(off_b, sb_bytes),
          arena.shared_ref(y_off, y_bytes),
          m, n, k, bits, gs, 0u, 0u, 0u);
      st.barrier();
      arena.reset_scratch();
      encode_lm_head_argmax(
          st, arena,
          arena.shared_ref(off_x, x_bytes), arena.shared_ref(off_w, w_bytes),
          arena.shared_ref(off_s, sb_bytes), arena.shared_ref(off_b, sb_bytes),
          m, n, k, bits, gs, arena.shared_ref(arg_off, std::uint64_t(m) * 4ULL), 0u);
      st.commit_and_wait();
    };

    run_one(false, off_y_m3, off_arg_m3);
    run_one(true, off_y_m4, off_arg_m4);

    const auto* y3 = static_cast<const std::uint16_t*>(arena.shared_ptr(off_y_m3));
    const auto* y4 = static_cast<const std::uint16_t*>(arena.shared_ptr(off_y_m4));
    double err2 = 0.0, ref2 = 0.0;
    for (std::uint32_t i = 0; i < m * n; ++i) {
      const double a = bf16_to_f32_diag(y3[i]);
      const double b = bf16_to_f32_diag(y4[i]);
      const double d = a - b;
      err2 += d * d;
      ref2 += a * a;
    }
    const auto* a3 = static_cast<const std::uint32_t*>(arena.shared_ptr(off_arg_m3));
    const auto* a4 = static_cast<const std::uint32_t*>(arena.shared_ptr(off_arg_m4));
    for (std::uint32_t r = 0; r < m; ++r) {
      if (a3[r] != a4[r]) {
        throw std::runtime_error(
            "offset%16==8 Metal 4 vs Metal 3 argmax mismatch on row " + std::to_string(r) +
            ": m3=" + std::to_string(a3[r]) + " m4=" + std::to_string(a4[r]));
      }
    }
    return std::sqrt(err2 / std::max(ref2, 1e-12));
  }
}

}  // namespace oxil::metal
