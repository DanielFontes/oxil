#import "oxil_encoder.hpp"
#import "oxil_arena.hpp"
#import "oxil_perf_diag.hpp"
#include "oxil_gpu_telemetry.hpp"
#include <time.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace oxil::metal {

struct OxilCommandStream::M4FeedbackState {
  std::mutex mu; std::string err_msg;
  std::atomic<std::uint64_t> cb_gen{0}, fail_gen{0}, gpu_ms_gen{0};
  std::atomic<double> gpu_ms{0.0};
};

namespace {
constexpr std::uint64_t kUniformRingBytes = 1024ULL * 1024ULL;
inline int m4_wait_secs() {
  static const int secs = []() {
    const char* s = std::getenv("OXIL_M4_WAIT_TIMEOUT_SECS");
    return static_cast<int>(std::clamp((s && s[0]) ? std::strtol(s, nullptr, 10) : 180L, 30L, 600L));
  }();
  return secs;
}

bool m4_feedback_enabled() {
  const int ov = OxilPerfCounters::instance().m4_feedback_override();
  if (ov != 0) return ov > 0;
  // Opt-in by default (Issue #73): per-commit MTL4CommitOptions feedback handlers regress
  // M5 Pro macOS 26.6 decode by 29-70% and cold TTFT by 4x. Enable via `--gpu-timing` or
  // `OXIL_M4_FEEDBACK=1` when profiling per-CB GPU timing.
  const char* fb = std::getenv("OXIL_M4_FEEDBACK");
  return fb && fb[0] == '1' && fb[1] == '\0';
}
}  // namespace

OxilCommandStream::OxilCommandStream(bool prefer_metal4, bool attach_weights)
    : attach_weights_(attach_weights) {
  auto& ctx = OxilContext::instance();
  if (prefer_metal4 && ctx.caps().has_metal4_queue && ctx.caps().has_residency_set) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      use_m4_ = true;
      ensure_m4_resources();
    }
#endif
  }
}

OxilCommandStream::~OxilCommandStream() {
  abort();
}

void OxilCommandStream::ensure_m4_resources() {
#if OXIL_HAS_METAL4_SDK
  if (@available(macOS 26.0, *)) {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    for (int i = 0; i < 2; ++i) {
      alloc_m4_[i] = [dev newCommandAllocator];
      uniform_ring_[i] = [dev newBufferWithLength:kUniformRingBytes
                                          options:MTLResourceStorageModeShared];
      if (!alloc_m4_[i] || !uniform_ring_[i]) {
        use_m4_ = false;
        return;
      }
      uniform_ring_[i].label = @"oxil.metal.m4_uniform_ring";
    }
    cb_m4_ = [dev newCommandBuffer];
    MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
    atd.maxBufferBindCount = 24;
    NSError* err = nil;
    arg_table_ = [dev newArgumentTableWithDescriptor:atd error:&err];
    event_m4_ = [dev newSharedEvent];
    event_val_ = 0;
    fb_m4_.reset();
    fb_handler_m4_ = nil;
    const bool want_fb = m4_feedback_enabled();
    OxilPerfCounters::instance().set_m4_feedback_enabled(want_fb);
    if (want_fb) {
      fb_m4_ = std::make_shared<M4FeedbackState>();
      auto st = fb_m4_;
      fb_handler_m4_ = ^(id<MTL4CommitFeedback> feedback) {
        const std::uint64_t gen = st->cb_gen.fetch_add(1, std::memory_order_acq_rel) + 1;
        const CFTimeInterval gs = feedback.GPUStartTime, ge = feedback.GPUEndTime;
        if (ge > gs) {
          const double ms = (ge - gs) * 1000.0;
          st->gpu_ms.store(ms, std::memory_order_release);
          OxilPerfCounters::instance().record_gpu_ms(ms);
        }
        if (feedback.error != nil) {
          std::lock_guard<std::mutex> lk(st->mu);
          st->err_msg = feedback.error.localizedDescription.UTF8String
              ? feedback.error.localizedDescription.UTF8String
              : "unknown Metal 4 GPU error";
          st->fail_gen.store(gen, std::memory_order_release);
        }
      };
    }
    m4_poisoned_ = false;
    ++residency_gen_;
    if (!cb_m4_ || !arg_table_ || !event_m4_) {
      use_m4_ = false;
    }
  }
#endif
}

void OxilCommandStream::begin(bool retained, id<MTLEvent> wait_ev, std::uint64_t wait_val) {
  if (cb_open_ || committed_pending_) {
    abort();
  }
  auto& ctx = OxilContext::instance();
  bound_pso_ = nil;
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      if (m4_poisoned_) {
        // Recover from an earlier Metal 4 fault/timeout with fresh allocators, uniform rings,
        // shared event, and feedback handler so a hung CB can never taint future commits!
        ensure_m4_resources();
        if (!use_m4_) {
          throw std::runtime_error("oxil-metal: Metal 4 stream recovery allocation failed");
        }
        gpu_queue_note_recovery();
      }
      ring_slot_ ^= 1u;
      uniform_cursor_ = 0;
      [alloc_m4_[ring_slot_] reset];
      [cb_m4_ beginCommandBufferWithAllocator:alloc_m4_[ring_slot_]];
      cb_open_ = true;
      if (attach_weights_) ctx.attach_weight_residency_cb_m4(cb_m4_);
      enc_m4_ = [cb_m4_ computeCommandEncoder];
      if (!enc_m4_) {
        [cb_m4_ endCommandBuffer];
        cb_open_ = false;
        throw std::runtime_error("oxil-metal: failed to create MTL4ComputeCommandEncoder");
      }
      [enc_m4_ setArgumentTable:arg_table_];
      return;
    }
#endif
  }
  if (attach_weights_) ctx.touch_weight_residency_detached();
  cb_m3_ = retained
      ? [ctx.queue_m3() commandBuffer]
      : [ctx.queue_m3() commandBufferWithUnretainedReferences];
  if (!cb_m3_) {
    throw std::runtime_error("oxil-metal: failed to create MTLCommandBuffer");
  }
  if (wait_ev && wait_val > 0ULL) {
    [cb_m3_ encodeWaitForEvent:wait_ev value:wait_val];
  }
  enc_m3_ = [cb_m3_ computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
  if (!enc_m3_) {
    cb_m3_ = nil;
    throw std::runtime_error("oxil-metal: failed to create MTLComputeCommandEncoder");
  }
  cb_open_ = true;
}

#if OXIL_HAS_METAL32_SDK
void OxilCommandStream::use_residency_set(id<MTLResidencySet> set) {
  if (!set) return;
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      if (cb_m4_) [cb_m4_ useResidencySet:set];
      return;
    }
#endif
  }
  if (@available(macOS 15.0, *)) {
    if (cb_m3_) [cb_m3_ useResidencySet:set];
  }
}

void OxilCommandStream::use_residency_sets(const id<MTLResidencySet>* sets, std::size_t count) {
  if (!sets || count == 0u) return;
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      if (cb_m4_) [cb_m4_ useResidencySets:sets count:static_cast<NSUInteger>(count)];
      return;
    }
#endif
  }
  if (@available(macOS 15.0, *)) {
    if (cb_m3_) [cb_m3_ useResidencySets:sets count:static_cast<NSUInteger>(count)];
  }
}

void OxilCommandStream::add_internal_residency(id<MTLResidencySet> set) const {
  if (!set) return;
#if OXIL_HAS_METAL4_SDK
  if (use_m4_) {
    if (@available(macOS 26.0, *)) {
      for (int i = 0; i < 2; ++i) {
        if (uniform_ring_[i]) [set addAllocation:uniform_ring_[i]];
      }
    }
  }
#endif
}

void OxilCommandStream::collect_internal_buffers(std::vector<id<MTLBuffer>>& out) const {
#if OXIL_HAS_METAL4_SDK
  if (use_m4_) {
    if (@available(macOS 26.0, *)) {
      for (int i = 0; i < 2; ++i) {
        if (uniform_ring_[i]) out.push_back(uniform_ring_[i]);
      }
    }
  }
#else
  (void)out;
#endif
}
#endif

void OxilCommandStream::set_pipeline(id<MTLComputePipelineState> pso) {
  if (pso == bound_pso_) return;
  bound_pso_ = pso;
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      [enc_m4_ setComputePipelineState:pso];
      return;
    }
#endif
  }
  [enc_m3_ setComputePipelineState:pso];
}

void OxilCommandStream::set_buffer(const BufRef& ref, std::uint32_t index) {
  id<MTLBuffer> buf = OxilArena::unwrap(ref);
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      const std::uint64_t addr = buf ? (buf.gpuAddress + ref.offset) : 0ULL;
      [arg_table_ setAddress:addr atIndex:index];
      return;
    }
#endif
  }
  [enc_m3_ setBuffer:buf offset:ref.offset atIndex:index];
}

void OxilCommandStream::set_bytes(const void* data, std::size_t length, std::uint32_t index) {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      const std::uint64_t aligned = (static_cast<std::uint64_t>(length) + 15ULL) & ~15ULL;
      if (uniform_cursor_ + aligned > kUniformRingBytes) {
        throw std::runtime_error("oxil-metal: Metal 4 UniformRingBuffer overflow");
      }
      id<MTLBuffer> ub = uniform_ring_[ring_slot_];
      std::memcpy(static_cast<std::uint8_t*>(ub.contents) + uniform_cursor_, data, length);
      [arg_table_ setAddress:(ub.gpuAddress + uniform_cursor_) atIndex:index];
      uniform_cursor_ += aligned;
      return;
    }
#endif
  }
  [enc_m3_ setBytes:data length:length atIndex:index];
}

void OxilCommandStream::dispatch(MTLSize grid_tgs, MTLSize tg_threads) {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      [enc_m4_ dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_threads];
      return;
    }
#endif
  }
  [enc_m3_ dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_threads];
}

void OxilCommandStream::dispatch_indirect(const BufRef& indirect_buf, MTLSize tg_threads) {
  id<MTLBuffer> buf = OxilArena::unwrap(indirect_buf);
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      const std::uint64_t addr = buf ? (buf.gpuAddress + indirect_buf.offset) : 0ULL;
      [enc_m4_ dispatchThreadgroupsWithIndirectBuffer:addr threadsPerThreadgroup:tg_threads];
      return;
    }
#endif
  }
  [enc_m3_ dispatchThreadgroupsWithIndirectBuffer:buf
                             indirectBufferOffset:indirect_buf.offset
                            threadsPerThreadgroup:tg_threads];
}

void OxilCommandStream::barrier() {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      [enc_m4_ barrierAfterEncoderStages:MTLStageDispatch
                     beforeEncoderStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
      return;
    }
#endif
  }
  [enc_m3_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void OxilCommandStream::barrier_queue_dispatch() {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      [enc_m4_ barrierAfterQueueStages:MTLStageDispatch
                          beforeStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
      return;
    }
#endif
  }
}

void OxilCommandStream::commit() {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      if (!cb_open_ && !enc_m4_) return;
      if (enc_m4_) {
        [enc_m4_ endEncoding];
        enc_m4_ = nil;
      }
      if (cb_open_) {
        [cb_m4_ endCommandBuffer];
        cb_open_ = false;
      }
      id<MTL4CommandBuffer> cbs[1] = {cb_m4_};
      id<MTL4CommandQueue> q = OxilContext::instance().queue_m4();
      if (fb_handler_m4_) {
        // Fresh MTL4CommitOptions per commit (Issue #69): reusing one options instance across
        // commits only invokes the feedback handler for the first commit on macOS 27 Metal 4.
        MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:fb_handler_m4_];
        [q commit:cbs count:1 options:opts];
      } else {
        [q commit:cbs count:1];
      }
      const std::uint64_t target = ++event_val_;
      [q signalEvent:event_m4_ value:target];
      committed_pending_ = true;
      gpu_queue_note_commit_queued();
      return;
    }
#endif
  }
  if (enc_m3_) {
    [enc_m3_ endEncoding];
    enc_m3_ = nil;
  }
  cb_open_ = false;
  if (cb_m3_) {
    [cb_m3_ commit];
    committed_pending_ = true;
  }
}

void OxilCommandStream::commit_signal_m3() {
  if (use_m4_) {
    commit();
    return;
  }
  if (enc_m3_) {
    [enc_m3_ endEncoding];
    enc_m3_ = nil;
  }
  cb_open_ = false;
  if (cb_m3_) {
    if (!event_m3_) {
      event_m3_ = [OxilContext::instance().device() newEvent];
    }
    if (!event_m3_) {
      commit_and_wait();
      return;
    }
    const std::uint64_t sig = ++event_m3_val_;
    [cb_m3_ encodeSignalEvent:event_m3_ value:sig];
    [cb_m3_ commit];
    committed_pending_ = true;
  }
}

bool OxilCommandStream::pending_m3_event(
    id<MTLEvent>* ev_out, std::uint64_t* val_out) const noexcept {
  if (committed_pending_ && !use_m4_ && event_m3_ && event_m3_val_ > 0ULL) {
    if (ev_out) *ev_out = event_m3_;
    if (val_out) *val_out = event_m3_val_;
    return true;
  }
  return false;
}

#if OXIL_HAS_METAL4_SDK
bool OxilCommandStream::pending_m4_event(
    id<MTLSharedEvent>* ev_out, std::uint64_t* val_out) const noexcept {
  if (committed_pending_ && use_m4_ && event_m4_ && event_val_ > 0ULL) {
    if (ev_out) *ev_out = event_m4_;
    if (val_out) *val_out = event_val_;
    return true;
  }
  return false;
}

void OxilCommandStream::wait_for_m4_event(id<MTLSharedEvent> ev, std::uint64_t val) {
  if (use_m4_ && ev && val > 0ULL) {
    if (@available(macOS 26.0, *)) {
      [OxilContext::instance().queue_m4() waitForEvent:ev value:val];
    }
  }
}
#endif

void OxilCommandStream::wait_for(const OxilCommandStream& prev) {
  if (use_m4_ != prev.use_m4_) {
    throw std::runtime_error("oxil-metal: mismatched Metal 3/4 streams in wait_for()");
  }
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      if (prev.event_m4_ && prev.event_val_ > 0ULL) {
        [OxilContext::instance().queue_m4() waitForEvent:prev.event_m4_ value:prev.event_val_];
      }
    }
#endif
  }
}

void OxilCommandStream::wait_and_check_committed() {
  if (!committed_pending_) return;
  const std::uint64_t t0_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      const std::uint64_t target = event_val_;
      const int max_secs = m4_wait_secs();
      const M4WaitOutcome outcome = wait_m4_event_tracked(
          event_m4_, target, max_secs, fb_m4_ ? &fb_m4_->fail_gen : nullptr);
      const bool done = (outcome == M4WaitOutcome::Signaled);
      const bool failed = (outcome == M4WaitOutcome::Failed);
      committed_pending_ = false;
      gpu_queue_note_commit_retired();
      if (fb_m4_) {
        const double gm = fb_m4_->gpu_ms.load(std::memory_order_acquire);
        if (gm > 0.0) last_gpu_ms_ = gm;
      }
      if (failed || (fb_m4_ && fb_m4_->fail_gen.load(std::memory_order_acquire) >= target)) {
        std::string msg;
        { std::lock_guard<std::mutex> lk(fb_m4_->mu); msg = fb_m4_->err_msg; }
        m4_poisoned_ = true;
        throw std::runtime_error("oxil-metal Metal 4 command buffer failed: " + msg);
      }
      if (!done) {
        m4_poisoned_ = true;
        throw std::runtime_error("oxil-metal: Metal 4 GPU wait timed out after " + std::to_string(max_secs) + "s");
      }
      OxilPerfCounters::instance().record_cb(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0_ns, 0.0);
      return;
    }
#endif
  }
  if (cb_m3_) {
    [cb_m3_ waitUntilCompleted];
    const CFTimeInterval gs = cb_m3_.GPUStartTime, ge = cb_m3_.GPUEndTime;
    last_gpu_ms_ = (ge > gs) ? ((ge - gs) * 1000.0) : 0.0;
    const MTLCommandBufferStatus st = cb_m3_.status;
    std::string msg;
    if (st == MTLCommandBufferStatusError) {
      msg = cb_m3_.error.localizedDescription.UTF8String ? cb_m3_.error.localizedDescription.UTF8String : "unknown Metal GPU error";
    }
    cb_m3_ = nil; committed_pending_ = false;
    OxilPerfCounters::instance().record_cb(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0_ns, last_gpu_ms_);
    if (st == MTLCommandBufferStatusError) throw std::runtime_error("oxil-metal command buffer failed: " + msg);
  } else {
    committed_pending_ = false;
  }
}

void OxilCommandStream::commit_and_wait() {
  commit();
  wait_and_check_committed();
}

void OxilCommandStream::abort() noexcept {
  @try {
    if (enc_m3_) {
      [enc_m3_ endEncoding];
      enc_m3_ = nil;
    }
    if (committed_pending_ && cb_m3_) {
      [cb_m3_ waitUntilCompleted];
    }
    cb_m3_ = nil;
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      if (!cb_open_ && !enc_m4_ && !committed_pending_) return;
      if (enc_m4_) {
        [enc_m4_ endEncoding];
        enc_m4_ = nil;
      }
      if (cb_open_ && cb_m4_) {
        [cb_m4_ endCommandBuffer];
      }
      if (committed_pending_ && event_m4_) {
        if (![event_m4_ waitUntilSignaledValue:event_val_ timeoutMS:5000]) {
          m4_poisoned_ = true;
        }
      }
    }
#endif
  } @catch (...) {
  }
  cb_open_ = false;
  if (committed_pending_ && use_m4_) gpu_queue_note_commit_retired();
  committed_pending_ = false;
  bound_pso_ = nil;
}

void OxilTransientResidency::attach(
    OxilCommandStream& s0,
    OxilCommandStream* s1,
    const std::vector<id<MTLBuffer>>& stable_bufs,
    const std::vector<id<MTLBuffer>>& step_bufs,
    const char* label_prefix) {
#if OXIL_HAS_METAL32_SDK
  if (!s0.using_metal4()) return;
  if (@available(macOS 15.0, *)) {
    auto to_alloc = [](id<MTLBuffer> buf) -> id<MTLAllocation> {
      return (buf.heap != nil)
          ? static_cast<id<MTLAllocation>>(buf.heap)
          : static_cast<id<MTLAllocation>>(buf);
    };
    std::vector<std::pair<std::uintptr_t, std::uint64_t>> cur_sig;
    cur_sig.reserve(stable_bufs.size());
    for (id<MTLBuffer> buf : stable_bufs) {
      if (!buf) continue;
      id<MTLAllocation> alloc = to_alloc(buf);
      const std::uint64_t tag = (buf.heap != nil)
          ? static_cast<std::uint64_t>(buf.heap.size)
          : static_cast<std::uint64_t>(buf.gpuAddress);
      cur_sig.emplace_back(reinterpret_cast<std::uintptr_t>((__bridge const void*)alloc), tag);
    }
    if (!stable_res_ || cur_sig != stable_sig_) {
      if (!stable_res_) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.label = [NSString stringWithFormat:@"%s.stable", label_prefix];
        desc.initialCapacity = static_cast<NSUInteger>(std::max<std::size_t>(cur_sig.size(), 32u));
        NSError* err = nil;
        stable_res_ = [OxilContext::instance().device() newResidencySetWithDescriptor:desc error:&err];
      }
      if (!stable_res_) {
        throw std::runtime_error("oxil-metal: failed to create Metal 4 stable residency set");
      }
      if (stable_res_requested_) {
        [stable_res_ endResidency];
        stable_res_requested_ = false;
      }
      [stable_res_ removeAllAllocations];
      for (id<MTLBuffer> buf : stable_bufs) {
        if (buf) [stable_res_ addAllocation:to_alloc(buf)];
      }
      [stable_res_ commit];
      const auto& ctx = OxilContext::instance();
      const std::uint64_t ws_lim = ctx.caps().recommended_working_set_bytes;
      const std::uint64_t reserve = (ws_lim >= (16ULL << 30)) ? (2ULL << 30) : (ws_lim / 10ULL);
      const std::uint64_t budget = (ws_lim > reserve) ? (ws_lim - reserve) : ws_lim;
      const std::uint64_t stable_sz = static_cast<std::uint64_t>(stable_res_.allocatedSize);
      const char* pin_env = std::getenv("OXIL_PIN_RESIDENCY");
      if (pin_env != nullptr && pin_env[0] == '1' &&
          stable_sz > 0ULL && stable_sz + ctx.resident_weight_bytes() <= budget) {
        [stable_res_ requestResidency];
        stable_res_requested_ = true;
      }
      stable_sig_ = std::move(cur_sig);
    }
    s0.use_residency_set(stable_res_);
    if (s1) s1->use_residency_set(stable_res_);

    std::vector<std::pair<std::uintptr_t, std::uint64_t>> cur_step_sig;
    std::vector<id<MTLAllocation>> step_allocs;
    cur_step_sig.reserve(step_bufs.size());
    step_allocs.reserve(step_bufs.size());
    for (id<MTLBuffer> buf : step_bufs) {
      if (!buf) continue;
      id<MTLAllocation> alloc = to_alloc(buf);
      const std::uint64_t tag = (buf.heap != nil)
          ? static_cast<std::uint64_t>(buf.heap.size)
          : static_cast<std::uint64_t>(buf.gpuAddress);
      const std::pair<std::uintptr_t, std::uint64_t> key{
          reinterpret_cast<std::uintptr_t>((__bridge const void*)alloc), tag};
      if (std::find(stable_sig_.begin(), stable_sig_.end(), key) != stable_sig_.end()) continue;
      cur_step_sig.push_back(key);
      step_allocs.push_back(alloc);
    }
    if (!cur_step_sig.empty()) {
      if (!step_res_ || cur_step_sig != step_sig_) {
        if (!step_res_) {
          MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
          desc.label = [NSString stringWithFormat:@"%s.step", label_prefix];
          desc.initialCapacity = 16;
          NSError* err = nil;
          step_res_ = [OxilContext::instance().device() newResidencySetWithDescriptor:desc error:&err];
          if (!step_res_) throw std::runtime_error("oxil-metal: failed to create Metal 4 step residency set");
        }
        [step_res_ removeAllAllocations];
        for (id<MTLAllocation> alloc : step_allocs) [step_res_ addAllocation:alloc];
        [step_res_ commit];
        step_sig_ = std::move(cur_step_sig);
      }
      s0.use_residency_set(step_res_);
      if (s1) s1->use_residency_set(step_res_);
    } else if (step_res_ && !step_sig_.empty()) {
      [step_res_ removeAllAllocations];
      [step_res_ commit];
      step_sig_.clear();
    }
  }
#else
  (void)s0; (void)s1; (void)stable_bufs; (void)step_bufs; (void)label_prefix;
#endif
}

void OxilTransientResidency::clear() {
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) {
    if (stable_res_) {
      if (stable_res_requested_) {
        [stable_res_ endResidency];
        stable_res_requested_ = false;
      }
      [stable_res_ removeAllAllocations];
      [stable_res_ commit];
    }
    if (step_res_) {
      [step_res_ removeAllAllocations];
      [step_res_ commit];
    }
    stable_sig_.clear();
    step_sig_.clear();
  }
#endif
}

namespace {

#if OXIL_HAS_METAL32_SDK
API_AVAILABLE(macos(15.0))
bool sync_residency_set(
    id<MTLResidencySet> __strong& res_set,
    std::vector<std::pair<std::uintptr_t, std::uint64_t>>& cached_sig,
    const std::vector<id<MTLBuffer>>& bufs,
    const std::vector<std::pair<std::uintptr_t, std::uint64_t>>* skip_sig,
    NSString* label,
    NSUInteger min_cap) {
  std::vector<std::pair<std::uintptr_t, std::uint64_t>> cur_sig;
  std::vector<id<MTLAllocation>> allocs;
  cur_sig.reserve(bufs.size());
  allocs.reserve(bufs.size());
  std::unordered_set<std::uintptr_t> seen;
  seen.reserve(bufs.size() * 2u + 8u);
  for (id<MTLBuffer> buf : bufs) {
    if (!buf) continue;
    id<MTLAllocation> alloc = (buf.heap != nil)
        ? static_cast<id<MTLAllocation>>(buf.heap)
        : static_cast<id<MTLAllocation>>(buf);
    const std::uintptr_t ptr = reinterpret_cast<std::uintptr_t>((__bridge const void*)alloc);
    if (!seen.insert(ptr).second) continue;
    const std::uint64_t tag = (buf.heap != nil)
        ? static_cast<std::uint64_t>(buf.heap.size)
        : static_cast<std::uint64_t>(buf.gpuAddress);
    const std::pair<std::uintptr_t, std::uint64_t> key{ptr, tag};
    if (skip_sig) {
      bool skipped = false;
      for (const auto& sk : *skip_sig) {
        if (sk == key) { skipped = true; break; }
      }
      if (skipped) continue;
    }
    cur_sig.push_back(key);
    allocs.push_back(alloc);
  }
  if (cur_sig.empty()) {
    if (res_set && !cached_sig.empty()) {
      [res_set removeAllAllocations];
      [res_set commit];
      cached_sig.clear();
    }
    return false;
  }
  if (!res_set || cur_sig != cached_sig) {
    if (!res_set) {
      MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
      desc.label = label;
      desc.initialCapacity = std::max<NSUInteger>(static_cast<NSUInteger>(cur_sig.size()), min_cap);
      NSError* err = nil;
      res_set = [OxilContext::instance().device() newResidencySetWithDescriptor:desc error:&err];
    }
    if (!res_set) {
      throw std::runtime_error("oxil-metal: failed to create Metal 4 batch residency set");
    }
    [res_set removeAllAllocations];
    for (id<MTLAllocation> alloc : allocs) {
      [res_set addAllocation:alloc];
    }
    [res_set commit];
    cached_sig = std::move(cur_sig);
  }
  return true;
}
#endif

}  // namespace

void OxilBatchResidency::attach(
    OxilCommandStream& s0,
    OxilCommandStream* s1,
    const std::vector<id<MTLBuffer>>& engine_bufs,
    const std::uint64_t* stream_ids,
    const std::vector<std::vector<id<MTLBuffer>>>& per_stream_bufs,
    const std::vector<id<MTLBuffer>>& step_bufs,
    const char* label_prefix) {
#if OXIL_HAS_METAL32_SDK
  if (!s0.using_metal4()) return;
  if (@available(macOS 15.0, *)) {
    const std::size_t B = per_stream_bufs.size();
    std::vector<id<MTLBuffer>> bucket_bufs[kResBuckets];
    for (std::size_t b = 0; b < B; ++b) {
      auto& dst = bucket_bufs[stream_ids[b] & (kResBuckets - 1u)];
      const auto& src = per_stream_bufs[b];
      dst.insert(dst.end(), src.begin(), src.end());
    }

    std::vector<id<MTLResidencySet>> sets;
    sets.reserve(kResBuckets + 2u);
    if (sync_residency_set(
            engine_res_, engine_sig_, engine_bufs, nullptr,
            [NSString stringWithFormat:@"%s.engine", label_prefix], 16u)) {
      sets.push_back(engine_res_);
    }
    for (std::size_t k = 0; k < kResBuckets; ++k) {
      auto& entry = bucket_res_[k];
      if (sync_residency_set(
              entry.set, entry.sig, bucket_bufs[k], &engine_sig_,
              [NSString stringWithFormat:@"%s.b%zu", label_prefix, k], 128u)) {
        sets.push_back(entry.set);
      }
    }
    if (sync_residency_set(
            step_res_, step_sig_, step_bufs, &engine_sig_,
            [NSString stringWithFormat:@"%s.step", label_prefix], 16u)) {
      sets.push_back(step_res_);
    }
    if (!sets.empty()) {
      s0.use_residency_sets(sets.data(), sets.size());
      if (s1) s1->use_residency_sets(sets.data(), sets.size());
    }
  }
#else
  (void)s0; (void)s1; (void)engine_bufs; (void)stream_ids;
  (void)per_stream_bufs; (void)step_bufs; (void)label_prefix;
#endif
}

void OxilBatchResidency::clear() {
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) {
    auto clear_one = [](id<MTLResidencySet> s, auto& sig) {
      if (s) { [s removeAllAllocations]; [s commit]; }
      sig.clear();
    };
    clear_one(engine_res_, engine_sig_);
    for (std::size_t k = 0; k < kResBuckets; ++k) {
      clear_one(bucket_res_[k].set, bucket_res_[k].sig);
    }
    clear_one(step_res_, step_sig_);
  }
#endif
}

}  // namespace oxil::metal
