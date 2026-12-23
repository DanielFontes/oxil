#pragma once

#include "oxil_types.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <time.h>
#include <vector>
#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

namespace oxil::metal {

// Detached macOS 15+ weight residency heartbeat (zero queue attachment!).
// Keeps sharded weight MTLResidencySets pinned while active via `requestResidency`,
// and releases them (`endResidency` + 1-thread Metal 3.1 kick on dedicated `kick_queue_m3_`)
// after `OXIL_RESIDENCY_KEEPALIVE_SECS` (default 30s) of idle time.
class OxilResidencyHeartbeat {
 public:
  OxilResidencyHeartbeat() = default;
  ~OxilResidencyHeartbeat() { disarm_sync(true); }
  OxilResidencyHeartbeat(const OxilResidencyHeartbeat&) = delete;
  OxilResidencyHeartbeat& operator=(const OxilResidencyHeartbeat&) = delete;

  void init(id<MTLDevice> dev) {
#if OXIL_HAS_METAL32_SDK
    if (!dev || queue_ != nil) return;
    if (@available(macOS 15.0, *)) {
      device_ = dev; kick_queue_m3_ = [dev newCommandQueue];
      kick_buf_ = [dev newBufferWithLength:sizeof(std::uint32_t) options:MTLResourceStorageModePrivate];
      queue_ = dispatch_queue_create("oxil.metal.weight_heartbeat",
          dispatch_queue_attr_make_with_autorelease_frequency(
              DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM));
    }
#else
    (void)dev;
#endif
  }

  void touch() noexcept { last_touch_ns_.store(now_ns(), std::memory_order_relaxed); }
  bool needs_rearm() const noexcept { return needs_rearm_.load(std::memory_order_acquire); }
  bool is_pinned() const noexcept { return pinned_.load(std::memory_order_acquire); }

  void arm(std::vector<id> sets_snapshot, bool allow_pin) {
#if OXIL_HAS_METAL32_SDK
    if (!queue_) return;
    const std::int64_t keep_ns = read_keepalive_ns();
    const bool want_pin = allow_pin && keep_ns > 0 && !sets_snapshot.empty();
    if (!want_pin && !pinned_.load(std::memory_order_acquire) &&
        !needs_rearm_.load(std::memory_order_acquire)) return;
    std::vector<id>* snap_ptr = &sets_snapshot;
    dispatch_sync(queue_, ^{
      if (@available(macOS 15.0, *)) {
        last_touch_ns_.store(now_ns(), std::memory_order_relaxed);
        keepalive_ns_ = keep_ns;
        if (!want_pin) {
          cancel_timer_locked(); end_armed_and_kick_locked();
          pinned_.store(false, std::memory_order_release); needs_rearm_.store(false, std::memory_order_release);
          return;
        }
        for (id old_s : armed_sets_)
          if (old_s && std::find(snap_ptr->begin(), snap_ptr->end(), old_s) == snap_ptr->end())
            [static_cast<id<MTLResidencySet>>(old_s) endResidency];
        for (id s : *snap_ptr) if (s) [static_cast<id<MTLResidencySet>>(s) requestResidency];
        armed_sets_ = std::move(*snap_ptr);
        pinned_.store(true, std::memory_order_release); needs_rearm_.store(false, std::memory_order_release);
        start_timer_locked();
      }
    });
#else
    (void)sets_snapshot; (void)allow_pin;
#endif
  }

  void disarm_sync(bool end_sets) noexcept {
#if OXIL_HAS_METAL32_SDK
    if (!queue_) return;
    dispatch_sync(queue_, ^{
      cancel_timer_locked();
      if (@available(macOS 15.0, *)) { if (end_sets) end_armed_and_kick_locked(); else armed_sets_.clear(); }
      else armed_sets_.clear();
      pinned_.store(false, std::memory_order_release); needs_rearm_.store(false, std::memory_order_release);
    });
#else
    (void)end_sets;
#endif
  }

 private:
  static std::int64_t now_ns() noexcept { return static_cast<std::int64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)); }
  static std::int64_t read_keepalive_ns() noexcept {
    const char* s = std::getenv("OXIL_RESIDENCY_KEEPALIVE_SECS");
    if (!s || !s[0]) return 30LL * 1000000000LL;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    return ((end == s) ? 30LL : static_cast<std::int64_t>(std::clamp(v, 0L, 86400L))) * 1000000000LL;
  }
#if OXIL_HAS_METAL32_SDK
  void start_timer_locked() {
    if (timer_ != nil) return;
    constexpr std::uint64_t kBeatNs = 500ULL * NSEC_PER_MSEC;
    dispatch_source_t t = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue_);
    if (!t) return;
    dispatch_source_set_timer(t, dispatch_time(DISPATCH_TIME_NOW, static_cast<std::int64_t>(kBeatNs)), kBeatNs, kBeatNs / 10u);
    dispatch_source_set_event_handler(t, ^{ on_tick_locked(); });
    timer_ = t; dispatch_activate(timer_);
  }
  void cancel_timer_locked() noexcept { if (timer_ != nil) { dispatch_source_cancel(timer_); timer_ = nil; } }
  API_AVAILABLE(macos(15.0)) void end_armed_and_kick_locked() noexcept {
    if (armed_sets_.empty()) return;
    for (id s : armed_sets_) if (s) [static_cast<id<MTLResidencySet>>(s) endResidency];
    armed_sets_.clear(); dispatch_kick_locked();
  }
  void on_tick_locked() {
    if (timer_ == nil || armed_sets_.empty()) return;
    if (@available(macOS 15.0, *)) {
      if (now_ns() - last_touch_ns_.load(std::memory_order_relaxed) < keepalive_ns_) {
        for (id s : armed_sets_) if (s) [static_cast<id<MTLResidencySet>>(s) requestResidency];
        return;
      }
      cancel_timer_locked(); end_armed_and_kick_locked();
      pinned_.store(false, std::memory_order_release); needs_rearm_.store(true, std::memory_order_release);
    }
  }
  void dispatch_kick_locked() noexcept {
    if (!kick_queue_m3_ || !kick_buf_ || !device_) return;
    if (!kick_pso_) {
      MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
      opts.languageVersion = static_cast<MTLLanguageVersion>((3 << 16) + 1);
      NSError* err = nil;
      id<MTLLibrary> lib = [device_ newLibraryWithSource:
          @"#include <metal_stdlib>\nusing namespace metal;\nkernel void oxil_residency_kick(device uint* o [[buffer(0)]]) { o[0] = 1u; }\n"
          options:opts error:&err];
      id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"oxil_residency_kick"] : nil;
      kick_pso_ = fn ? [device_ newComputePipelineStateWithFunction:fn error:&err] : nil;
    }
    id<MTLCommandBuffer> cb = kick_pso_ ? [kick_queue_m3_ commandBuffer] : nil;
    id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
    if (!enc) return;
    [enc setComputePipelineState:kick_pso_]; [enc setBuffer:kick_buf_ offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding]; [cb commit];
  }
#endif
  id<MTLDevice> device_ = nil; id<MTLCommandQueue> kick_queue_m3_ = nil;
  id<MTLBuffer> kick_buf_ = nil; id<MTLComputePipelineState> kick_pso_ = nil;
  dispatch_queue_t queue_ = nil; dispatch_source_t timer_ = nil;
  std::vector<id> armed_sets_; std::int64_t keepalive_ns_ = 30LL * 1000000000LL;
  std::atomic<std::int64_t> last_touch_ns_{now_ns()};
  std::atomic<bool> pinned_{false}; std::atomic<bool> needs_rearm_{false};
};
}  // namespace oxil::metal
#endif
