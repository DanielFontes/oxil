#include "oxil_gpu_telemetry.hpp"
#include "oxil_perf_diag.hpp"

#include "oxil-metal/src/ffi_gpu.rs.h"

#include <cstdio>

namespace oxil::metal {

M4WaitOutcome wait_m4_event_tracked(
    id<MTLSharedEvent> ev,
    std::uint64_t target,
    int max_secs,
    const std::atomic<std::uint64_t>* fail_gen) noexcept {
  const auto start = std::chrono::steady_clock::now();
  bool done = (ev.signaledValue >= target);
  bool failed = fail_gen && fail_gen->load(std::memory_order_acquire) >= target;
  bool stalled = false;
  for (int sec = 0; !done && !failed && sec < max_secs; ++sec) {
    [ev waitUntilSignaledValue:target timeoutMS:1000];
    done = (ev.signaledValue >= target);
    failed = fail_gen && fail_gen->load(std::memory_order_acquire) >= target;
    if (!done && !failed && sec == static_cast<int>(kM4StallWarnSecs) - 1) {
      stalled = true;
      gpu_queue_note_stall_begin();
      std::fprintf(stderr, "[oxil-metal] warn: Metal 4 GPU wait > 30s; waiting up to %ds\n", max_secs);
    }
  }
  const auto waited = std::chrono::duration_cast<std::chrono::seconds>(
      std::chrono::steady_clock::now() - start);
  const M4WaitOutcome outcome = failed ? M4WaitOutcome::Failed
      : (done ? M4WaitOutcome::Signaled : M4WaitOutcome::TimedOut);
  gpu_queue_note_wait_end(
      static_cast<std::uint64_t>(waited.count()),
      static_cast<std::uint64_t>(max_secs),
      stalled,
      outcome);
  return outcome;
}

GpuQueueStatsRaw oxil_metal_gpu_queue_stats() {
  auto& t = gpu_queue_telemetry();
  GpuQueueStatsRaw out{};
  out.last_wait_secs = t.last_wait_secs.load(std::memory_order_relaxed);
  out.max_wait_secs = t.max_wait_secs.load(std::memory_order_relaxed);
  out.stalls_total = t.stalls_total.load(std::memory_order_relaxed);
  out.stalls_survived = t.stalls_survived.load(std::memory_order_relaxed);
  out.wait_timeouts = t.wait_timeouts.load(std::memory_order_relaxed);
  out.recoveries = t.recoveries.load(std::memory_order_relaxed);
  out.inflight_commits = t.inflight_commits.load(std::memory_order_relaxed);
  out.timeout_cap_secs = t.timeout_cap_secs.load(std::memory_order_relaxed);
  out.stall_active = t.stall_active.load(std::memory_order_acquire);
  out.stall_secs = 0ULL;
  if (out.stall_active) {
    const std::int64_t since = t.stall_since_ns.load(std::memory_order_relaxed);
    const std::int64_t now = gpu_wait_now_ns();
    if (since > 0 && now > since) {
      out.stall_secs = static_cast<std::uint64_t>((now - since) / 1000000000LL);
    }
  }
  return out;
}

void oxil_metal_set_m4_feedback(bool enabled) {
  OxilPerfCounters::instance().set_m4_feedback_override(enabled ? 1 : -1);
}

}  // namespace oxil::metal
