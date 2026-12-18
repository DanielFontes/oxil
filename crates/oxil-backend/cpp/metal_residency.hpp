#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <unordered_set>

#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
#define OXIL_HAS_RESIDENCY_SDK 1
#else
#define OXIL_HAS_RESIDENCY_SDK 0
#endif

namespace oxil::bridge {

inline std::int64_t oxil_steady_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Detached macOS 15+ MTLResidencySet heartbeat: keeps registered weight buffers (and parent
// MTLHeaps for <=256B sub-allocations) wired without attaching to an MLX queue. All set/timer
// mutations serialize strictly on `serial_q_`, and total wired bytes cap at 85% of working set.
class OxilDetachedResidency {
 public:
  OxilDetachedResidency(id<MTLDevice> dev, id<MTLComputePipelineState> kick_pso)
      : kick_pso_(kick_pso),
        max_bytes_(dev ? (static_cast<std::uint64_t>(dev.recommendedMaxWorkingSetSize) * 85ULL) /
                             100ULL
                       : 0ULL) {
#if OXIL_HAS_RESIDENCY_SDK
    if (@available(macOS 15.0, *)) {
      if (!dev || ![dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) {
        return;
      }
      MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
      desc.label = @"oxil.detached.weights";
      desc.initialCapacity = 512;
      NSError* err = nil;
      set_ = [dev newResidencySetWithDescriptor:desc error:&err];
      if (!set_) return;
      kick_queue_ = [dev newCommandQueue];
      kick_buf_ = [dev newBufferWithLength:sizeof(std::uint32_t)
                                   options:MTLResourceStorageModePrivate];
      if (!kick_queue_ || !kick_buf_) {
        set_ = nil;
        return;
      }
      serial_q_ = dispatch_queue_create(
          "oxil.metal.residency",
          dispatch_queue_attr_make_with_autorelease_frequency(
              DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM));
      if (!serial_q_) {
        set_ = nil;
        return;
      }
      timer_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, serial_q_);
      if (!timer_) {
        set_ = nil;
        return;
      }
      dispatch_source_set_timer(timer_, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
      dispatch_source_set_event_handler(timer_, ^{
        on_heartbeat();
      });
      dispatch_activate(timer_);
      enabled_ = true;
    }
#else
    (void)dev;
#endif
  }

  bool enabled() const noexcept { return enabled_; }

  void register_buffer(id<MTLBuffer> buf) {
    if (!enabled_ || !buf) return;
    last_use_ns_.store(oxil_steady_now_ns(), std::memory_order_relaxed);
#if OXIL_HAS_RESIDENCY_SDK
    // MLX sub-allocates tensors <= 256 B from an MTLHeap; register the parent heap instead.
    id<MTLAllocation> alloc =
        (buf.heap != nil) ? static_cast<id<MTLAllocation>>(buf.heap)
                          : static_cast<id<MTLAllocation>>(buf);
    const void* key = (__bridge const void*)alloc;
    const std::uint64_t alloc_bytes = (buf.heap != nil)
                                          ? static_cast<std::uint64_t>(buf.heap.size)
                                          : static_cast<std::uint64_t>(buf.allocatedSize);
    dirty_fast_.store(true, std::memory_order_release);
    dispatch_async(serial_q_, ^{
      if (registered_.find(key) != registered_.end()) return;
      if (max_bytes_ > 0 && total_bytes_ + alloc_bytes > max_bytes_) return;
      registered_.insert(key);
      total_bytes_ += alloc_bytes;
      count_.store(static_cast<std::uint64_t>(registered_.size()), std::memory_order_relaxed);
      dirty_ = true;
      dirty_fast_.store(true, std::memory_order_release);
      if (@available(macOS 15.0, *)) {
        [set_ addAllocation:alloc];
      }
    });
#endif
  }

  void touch() {
    if (!enabled_) return;
    last_use_ns_.store(oxil_steady_now_ns(), std::memory_order_relaxed);
#if OXIL_HAS_RESIDENCY_SDK
    if (held_fast_.load(std::memory_order_acquire) &&
        !dirty_fast_.load(std::memory_order_acquire)) {
      return;
    }
    dispatch_async(serial_q_, ^{
      if (registered_.empty()) return;
      bool need_commit = dirty_;
      bool need_start = !held_;
      dirty_ = false;
      held_ = true;
      dirty_fast_.store(false, std::memory_order_release);
      held_fast_.store(true, std::memory_order_release);
      if (!need_commit && !need_start) return;
      if (@available(macOS 15.0, *)) {
        if (need_commit) {
          [set_ commit];
        }
        [set_ requestResidency];
      }
      if (need_start) {
        constexpr std::uint64_t kBeatNs = 500ULL * NSEC_PER_MSEC;
        dispatch_source_set_timer(
            timer_, dispatch_time(DISPATCH_TIME_NOW, static_cast<std::int64_t>(kBeatNs)),
            kBeatNs, kBeatNs / 10);
      }
    });
#endif
  }

  void clear() {
    if (!enabled_) return;
#if OXIL_HAS_RESIDENCY_SDK
    dispatch_sync(serial_q_, ^{
      const bool was_held = held_;
      registered_.clear();
      total_bytes_ = 0;
      dirty_ = false;
      held_ = false;
      count_.store(0, std::memory_order_relaxed);
      dirty_fast_.store(false, std::memory_order_release);
      held_fast_.store(false, std::memory_order_release);
      dispatch_source_set_timer(timer_, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
      if (@available(macOS 15.0, *)) {
        if (was_held) {
          [set_ endResidency];
        }
        [set_ removeAllAllocations];
        [set_ commit];
      }
    });
#endif
  }

  std::uint64_t buffer_count() const noexcept {
    if (!enabled_) return 0;
#if OXIL_HAS_RESIDENCY_SDK
    __block std::uint64_t snap = 0;
    dispatch_sync(serial_q_, ^{
      snap = static_cast<std::uint64_t>(registered_.size());
    });
    return snap;
#else
    return 0;
#endif
  }

 private:
  void on_heartbeat() {
#if OXIL_HAS_RESIDENCY_SDK
    if (!held_) return;
    const std::int64_t idle_ns =
        oxil_steady_now_ns() - last_use_ns_.load(std::memory_order_relaxed);
    constexpr std::int64_t kIdleTimeoutNs = 30LL * 1000LL * 1000LL * 1000LL;
    const bool expired = idle_ns >= kIdleTimeoutNs;
    if (@available(macOS 15.0, *)) {
      if (!expired) {
        [set_ requestResidency];
        return;
      }
      held_ = false;
      held_fast_.store(false, std::memory_order_relaxed);
      dispatch_source_set_timer(timer_, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
      [set_ endResidency];
      if (kick_pso_ && kick_queue_ && kick_buf_) {
        id<MTLCommandBuffer> cb = [kick_queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (cb && enc) {
          [enc setComputePipelineState:kick_pso_];
          [enc setBuffer:kick_buf_ offset:0 atIndex:0];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          [enc endEncoding];
          [cb commit];
        }
      }
    }
#endif
  }

  bool enabled_ = false;
  id<MTLComputePipelineState> kick_pso_ = nil;
  std::uint64_t max_bytes_ = 0;
#if OXIL_HAS_RESIDENCY_SDK
  id<MTLResidencySet> set_ API_AVAILABLE(macos(15.0)) = nil;
#endif
  id<MTLCommandQueue> kick_queue_ = nil;
  id<MTLBuffer> kick_buf_ = nil;
  dispatch_queue_t serial_q_ = nil;
  dispatch_source_t timer_ = nil;
  std::unordered_set<const void*> registered_;
  std::uint64_t total_bytes_ = 0;
  bool held_ = false;
  bool dirty_ = false;
  std::atomic<std::uint64_t> count_{0};
  std::atomic<std::int64_t> last_use_ns_{oxil_steady_now_ns()};
  std::atomic<bool> held_fast_{false};
  std::atomic<bool> dirty_fast_{false};
};

}  // namespace oxil::bridge
