#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

struct GpuQueueStatsRaw;

// Outcome of one patient Metal 4 completion wait (`OxilCommandStream::wait_and_check_committed`).
enum class M4WaitOutcome : std::uint8_t {
  Signaled,  // the stream's MTLSharedEvent reached the target value
  Failed,    // the commit feedback handler reported a GPU error for this generation
  TimedOut,  // `OXIL_M4_WAIT_TIMEOUT_SECS` elapsed without either of the above
};

// Lock-free Metal 4 GPU queue-wait / stall telemetry. Updated only at the single patient wait
// site (`OxilCommandStream::wait_and_check_committed`, `OxilCommandStream::commit`, and the
// `m4_poisoned_` recovery in `OxilCommandStream::begin`) and read lock-free by `/health` through
// `oxil_metal_gpu_queue_stats()`. Every field is an atomic store or RMW; neither path takes a
// mutex, matching the lock-light style of `OxilContext`.
struct GpuQueueTelemetry {
  std::atomic<std::uint64_t> last_wait_secs{0};
  std::atomic<std::uint64_t> max_wait_secs{0};
  std::atomic<std::uint64_t> stalls_total{0};
  std::atomic<std::uint64_t> stalls_survived{0};
  std::atomic<std::uint64_t> wait_timeouts{0};
  std::atomic<std::uint64_t> recoveries{0};
  std::atomic<std::uint64_t> inflight_commits{0};
  std::atomic<std::uint64_t> timeout_cap_secs{0};
  std::atomic<bool> stall_active{false};
  std::atomic<std::int64_t> stall_since_ns{0};
};

// C++17 inline function-local static: one instance shared by every translation unit.
inline GpuQueueTelemetry& gpu_queue_telemetry() noexcept {
  static GpuQueueTelemetry telemetry;
  return telemetry;
}

// Wait (seconds) at which the patient wait emits `[oxil-metal] warn: Metal 4 GPU wait > 30s`.
inline constexpr std::uint64_t kM4StallWarnSecs = 30ULL;

inline std::int64_t gpu_wait_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// A wait crossed the 30 s warning threshold: bump `stalls_total` and arm the live
// `stall_active` / `stall_secs` gauge that `/health` reports while the thread stays blocked.
inline void gpu_queue_note_stall_begin() noexcept {
  auto& t = gpu_queue_telemetry();
  t.stalls_total.fetch_add(1, std::memory_order_relaxed);
  t.stall_since_ns.store(gpu_wait_now_ns(), std::memory_order_relaxed);
  t.stall_active.store(true, std::memory_order_release);
}

// End of one Metal 4 completion wait (`waited_secs` is 0 for an already-signalled event).
// `cap_secs` mirrors `OXIL_M4_WAIT_TIMEOUT_SECS` so `/health` reports the effective cap.
inline void gpu_queue_note_wait_end(
    std::uint64_t waited_secs,
    std::uint64_t cap_secs,
    bool stalled,
    M4WaitOutcome outcome) noexcept {
  auto& t = gpu_queue_telemetry();
  t.timeout_cap_secs.store(cap_secs, std::memory_order_relaxed);
  t.last_wait_secs.store(waited_secs, std::memory_order_relaxed);
  std::uint64_t prev = t.max_wait_secs.load(std::memory_order_relaxed);
  while (waited_secs > prev &&
         !t.max_wait_secs.compare_exchange_weak(
             prev, waited_secs, std::memory_order_relaxed)) {
  }
  if (stalled) {
    if (outcome == M4WaitOutcome::Signaled) {
      t.stalls_survived.fetch_add(1, std::memory_order_relaxed);
    }
    t.stall_active.store(false, std::memory_order_release);
    t.stall_since_ns.store(0, std::memory_order_relaxed);
  }
  if (outcome == M4WaitOutcome::TimedOut) {
    t.wait_timeouts.fetch_add(1, std::memory_order_relaxed);
  }
}

// One Metal 4 command buffer was committed to `queue_m4_` with an unobserved completion.
inline void gpu_queue_note_commit_queued() noexcept {
  gpu_queue_telemetry().inflight_commits.fetch_add(1, std::memory_order_relaxed);
}

// The CPU stopped tracking a committed Metal 4 command buffer (signalled, failed, timed out, or
// drained by `abort()`). Clamped at 0 so a future refactor can never underflow the gauge.
inline void gpu_queue_note_commit_retired() noexcept {
  auto& t = gpu_queue_telemetry();
  std::uint64_t prev = t.inflight_commits.load(std::memory_order_relaxed);
  while (prev > 0ULL &&
         !t.inflight_commits.compare_exchange_weak(
             prev, prev - 1ULL, std::memory_order_relaxed)) {
  }
}

// A poisoned stream re-initialised fresh allocators, rings, and shared event in `begin()`.
inline void gpu_queue_note_recovery() noexcept {
  gpu_queue_telemetry().recoveries.fetch_add(1, std::memory_order_relaxed);
}

#ifdef __OBJC__
// Patient Metal 4 completion wait (1 s poll cadence, `OXIL_M4_WAIT_TIMEOUT_SECS` cap). Keeps the
// exact 30 s `[oxil-metal] warn: Metal 4 GPU wait > 30s; waiting up to %ds` log line and records
// the wait in `gpu_queue_telemetry()`.
M4WaitOutcome wait_m4_event_tracked(
    id<MTLSharedEvent> ev,
    std::uint64_t target,
    int max_secs,
    const std::atomic<std::uint64_t>* fail_gen) noexcept;
#endif

// Lock-free snapshot for `/health`; `stall_secs` is derived from the steady clock at read time.
GpuQueueStatsRaw oxil_metal_gpu_queue_stats();

// Explicit runtime override for per-commit Metal 4 GPU timing feedback (`--gpu-timing` flag).
void oxil_metal_set_m4_feedback(bool enabled);

}  // namespace oxil::metal
