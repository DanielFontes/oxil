#pragma once

#include <atomic>
#include <cstdint>

namespace oxil::metal {

// Pure C++20 lock-free / atomic state machine for `OxilResidencyHeartbeat` (0 ObjC/Metal headers).
// Allows ThreadSanitizer (TSan) & AddressSanitizer (ASan) to hammer concurrent touch/arm/tick/disarm
// transitions across worker threads in CI without needing a GPU context.
class OxilResidencyState {
 public:
  enum class TickAction : std::uint8_t {
    None = 0,
    KeepAlive = 1,
    ReleaseIdle = 2,
  };

  explicit OxilResidencyState(std::int64_t initial_now_ns = 0) noexcept
      : last_touch_ns_(initial_now_ns) {}

  void touch(std::int64_t now_ns) noexcept {
    last_touch_ns_.store(now_ns, std::memory_order_relaxed);
  }

  std::int64_t last_touch_ns() const noexcept {
    return last_touch_ns_.load(std::memory_order_relaxed);
  }

  bool is_pinned() const noexcept { return pinned_.load(std::memory_order_acquire); }
  bool needs_rearm() const noexcept { return needs_rearm_.load(std::memory_order_acquire); }
  std::uint64_t arm_count() const noexcept { return arm_count_.load(std::memory_order_relaxed); }
  std::uint64_t release_count() const noexcept {
    return release_count_.load(std::memory_order_relaxed);
  }

  // Fast-path check before taking the serial queue: returns false if nothing needs to change.
  bool needs_arm_transition(bool want_pin) const noexcept {
    return want_pin || pinned_.load(std::memory_order_acquire) ||
           needs_rearm_.load(std::memory_order_acquire);
  }

  // Must be called serialized (inside the heartbeat dispatch queue / test mutex).
  void on_arm_locked(std::int64_t now_ns, std::int64_t keepalive_ns, bool want_pin) noexcept {
    last_touch_ns_.store(now_ns, std::memory_order_relaxed);
    keepalive_ns_.store(keepalive_ns, std::memory_order_relaxed);
    if (!want_pin) {
      if (pinned_.load(std::memory_order_relaxed)) {
        release_count_.fetch_add(1ULL, std::memory_order_relaxed);
      }
      pinned_.store(false, std::memory_order_release);
      needs_rearm_.store(false, std::memory_order_release);
      return;
    }
    pinned_.store(true, std::memory_order_release);
    needs_rearm_.store(false, std::memory_order_release);
    arm_count_.fetch_add(1ULL, std::memory_order_relaxed);
  }

  // Must be called serialized (inside the heartbeat timer callback).
  TickAction on_tick_locked(std::int64_t now_ns, bool has_armed_sets) noexcept {
    if (!has_armed_sets) return TickAction::None;
    const std::int64_t elapsed = now_ns - last_touch_ns_.load(std::memory_order_relaxed);
    if (elapsed < keepalive_ns_.load(std::memory_order_relaxed)) {
      return TickAction::KeepAlive;
    }
    pinned_.store(false, std::memory_order_release);
    needs_rearm_.store(true, std::memory_order_release);
    release_count_.fetch_add(1ULL, std::memory_order_relaxed);
    return TickAction::ReleaseIdle;
  }

  // Must be called serialized (inside `disarm_sync`).
  void on_disarm_locked() noexcept {
    if (pinned_.load(std::memory_order_relaxed)) {
      release_count_.fetch_add(1ULL, std::memory_order_relaxed);
    }
    pinned_.store(false, std::memory_order_release);
    needs_rearm_.store(false, std::memory_order_release);
  }

 private:
  std::atomic<std::int64_t> last_touch_ns_{0};
  std::atomic<std::int64_t> keepalive_ns_{30LL * 1000000000LL};
  std::atomic<bool> pinned_{false};
  std::atomic<bool> needs_rearm_{false};
  std::atomic<std::uint64_t> arm_count_{0};
  std::atomic<std::uint64_t> release_count_{0};
};

}  // namespace oxil::metal
