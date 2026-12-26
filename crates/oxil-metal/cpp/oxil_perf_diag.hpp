#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace oxil::metal {

struct PerfCountersSnap {
  std::uint64_t cb_commits = 0;
  std::uint64_t cb_gpu_timed_commits = 0;
  double cb_mean_wait_ms = 0.0;
  double cb_mean_gpu_ms = 0.0;
  double cb_overhead_ms = 0.0;
  double cb_max_wait_ms = 0.0;
  bool m4_feedback_enabled = false;
};

// Lock-free per-CB Metal timing flight recorder (0 ObjC/Metal headers -> TSan-testable in CI).
// Updated strictly off the GPU hot path right after `wait_and_check_committed()` completes (~15 ns).
class OxilPerfCounters {
 public:
  static OxilPerfCounters& instance() noexcept {
    static auto* inst = new OxilPerfCounters();
    return *inst;
  }

  void record_cb(std::uint64_t wait_ns, double gpu_ms) noexcept {
    cb_commits_.fetch_add(1ULL, std::memory_order_relaxed);
    cb_wait_ns_total_.fetch_add(wait_ns, std::memory_order_relaxed);
    if (gpu_ms > 0.0) {
      record_gpu_ms(gpu_ms);
    }
    std::uint64_t cur = cb_max_wait_ns_.load(std::memory_order_relaxed);
    while (wait_ns > cur &&
           !cb_max_wait_ns_.compare_exchange_weak(cur, wait_ns, std::memory_order_relaxed)) {
    }
  }

  // Called directly from Metal 4's async `addFeedbackHandler:` (0 ns on inference thread) so EVERY
  // CB (both long prefill and short decode) contributes identically to `cb_gpu_ns_total_`.
  void record_gpu_ms(double gpu_ms) noexcept {
    if (gpu_ms <= 0.0) return;
    cb_gpu_ns_total_.fetch_add(static_cast<std::uint64_t>(gpu_ms * 1e6), std::memory_order_relaxed);
    cb_gpu_timed_commits_.fetch_add(1ULL, std::memory_order_relaxed);
  }

  void set_m4_feedback_enabled(bool enabled) noexcept {
    m4_feedback_enabled_.store(enabled, std::memory_order_relaxed);
  }

  // Runtime CLI override (`--gpu-timing`): `1` forces on, `-1` forces off, `0` defers to env.
  void set_m4_feedback_override(int mode) noexcept {
    m4_feedback_override_.store(mode, std::memory_order_relaxed);
    if (mode != 0) {
      m4_feedback_enabled_.store(mode > 0, std::memory_order_relaxed);
    }
  }

  int m4_feedback_override() const noexcept {
    return m4_feedback_override_.load(std::memory_order_relaxed);
  }

  PerfCountersSnap snapshot() const noexcept {
    PerfCountersSnap s{};
    const std::uint64_t n = cb_commits_.load(std::memory_order_relaxed);
    const std::uint64_t wait_ns = cb_wait_ns_total_.load(std::memory_order_relaxed);
    const std::uint64_t gpu_n = cb_gpu_timed_commits_.load(std::memory_order_relaxed);
    const std::uint64_t gpu_ns = cb_gpu_ns_total_.load(std::memory_order_relaxed);
    const std::uint64_t max_ns = cb_max_wait_ns_.load(std::memory_order_relaxed);
    s.cb_commits = n;
    s.cb_gpu_timed_commits = gpu_n;
    s.cb_mean_wait_ms = (n > 0ULL) ? (double(wait_ns) / (double(n) * 1e6)) : 0.0;
    s.cb_mean_gpu_ms = (gpu_n > 0ULL) ? (double(gpu_ns) / (double(gpu_n) * 1e6)) : 0.0;
    // Only compute overhead when >= 95% of commits have async GPU timing (prevents prefill skew!).
    const bool counts_aligned = (n > 0ULL) && (gpu_n * 20ULL >= n * 19ULL);
    s.cb_overhead_ms = counts_aligned ? std::max(0.0, s.cb_mean_wait_ms - s.cb_mean_gpu_ms) : 0.0;
    s.cb_max_wait_ms = double(max_ns) / 1e6;
    s.m4_feedback_enabled = m4_feedback_enabled_.load(std::memory_order_relaxed);
    return s;
  }

  void reset() noexcept {
    cb_commits_.store(0ULL, std::memory_order_relaxed);
    cb_wait_ns_total_.store(0ULL, std::memory_order_relaxed);
    cb_gpu_ns_total_.store(0ULL, std::memory_order_relaxed);
    cb_gpu_timed_commits_.store(0ULL, std::memory_order_relaxed);
    cb_max_wait_ns_.store(0ULL, std::memory_order_relaxed);
  }

 private:
  std::atomic<std::uint64_t> cb_commits_{0};
  std::atomic<std::uint64_t> cb_wait_ns_total_{0};
  std::atomic<std::uint64_t> cb_gpu_ns_total_{0};
  std::atomic<std::uint64_t> cb_gpu_timed_commits_{0};
  std::atomic<std::uint64_t> cb_max_wait_ns_{0};
  std::atomic<bool> m4_feedback_enabled_{false};
  std::atomic<int> m4_feedback_override_{0};
};

}  // namespace oxil::metal
