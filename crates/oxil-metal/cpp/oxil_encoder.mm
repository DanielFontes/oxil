#import "oxil_encoder.hpp"
#import "oxil_arena.hpp"

#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace oxil::metal {

namespace {
constexpr std::uint64_t kUniformRingBytes = 256ULL * 1024ULL;
constexpr int kMaxM4WaitChunks = 6; // 6 * 5000 ms = 30 s bounded GPU fault guard
}  // namespace

OxilCommandStream::OxilCommandStream(bool prefer_metal4) {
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
    atd.maxBufferBindCount = 16;
    NSError* err = nil;
    arg_table_ = [dev newArgumentTableWithDescriptor:atd error:&err];
    event_m4_ = [dev newSharedEvent];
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
      ctx.commit_weight_residency();
      ring_slot_ ^= 1u;
      uniform_cursor_ = 0;
      [alloc_m4_[ring_slot_] reset];
      [cb_m4_ beginCommandBufferWithAllocator:alloc_m4_[ring_slot_]];
      cb_open_ = true;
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
  cb_m3_ = retained
      ? [ctx.queue_m3() commandBuffer]
      : [ctx.queue_m3() commandBufferWithUnretainedReferences];
  if (!cb_m3_) {
    throw std::runtime_error("oxil-metal: failed to create MTLCommandBuffer");
  }
  ctx.attach_residency_m3(cb_m3_);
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

void OxilCommandStream::commit() {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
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
      [q commit:cbs count:1];
      const std::uint64_t target = ++event_val_;
      [q signalEvent:event_m4_ value:target];
      committed_pending_ = true;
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
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      const std::uint64_t target = event_val_;
      bool done = (event_m4_.signaledValue >= target);
      for (int attempt = 0; !done && attempt < kMaxM4WaitChunks; ++attempt) {
        [event_m4_ waitUntilSignaledValue:target timeoutMS:5000];
        done = (event_m4_.signaledValue >= target);
      }
      committed_pending_ = false;
      if (!done) {
        throw std::runtime_error("oxil-metal: Metal 4 GPU wait timed out after 30s");
      }
      return;
    }
#endif
  }
  if (cb_m3_) {
    [cb_m3_ waitUntilCompleted];
    const CFTimeInterval gs = cb_m3_.GPUStartTime;
    const CFTimeInterval ge = cb_m3_.GPUEndTime;
    last_gpu_ms_ = (ge > gs) ? ((ge - gs) * 1000.0) : 0.0;
    const MTLCommandBufferStatus st = cb_m3_.status;
    std::string msg;
    if (st == MTLCommandBufferStatusError) {
      msg = cb_m3_.error.localizedDescription.UTF8String
          ? cb_m3_.error.localizedDescription.UTF8String
          : "unknown Metal GPU error";
    }
    cb_m3_ = nil;
    committed_pending_ = false;
    if (st == MTLCommandBufferStatusError) {
      throw std::runtime_error("oxil-metal command buffer failed: " + msg);
    }
  } else {
    committed_pending_ = false;
  }
}

void OxilCommandStream::commit_and_wait() {
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      if (enc_m4_) {
        [enc_m4_ endEncoding];
        enc_m4_ = nil;
      }
      if (cb_open_) {
        [cb_m4_ endCommandBuffer];
        cb_open_ = false;
      }
      struct FeedbackState {
        std::mutex mu;
        std::string err_msg;
        std::atomic<bool> failed{false};
      };
      auto fb_state = std::make_shared<FeedbackState>();
      MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
      [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
        if (feedback.error != nil) {
          std::lock_guard<std::mutex> lk(fb_state->mu);
          fb_state->err_msg = feedback.error.localizedDescription.UTF8String
              ? feedback.error.localizedDescription.UTF8String
              : "unknown Metal 4 GPU error";
          fb_state->failed.store(true, std::memory_order_release);
        }
      }];
      id<MTL4CommandBuffer> cbs[1] = {cb_m4_};
      id<MTL4CommandQueue> q = OxilContext::instance().queue_m4();
      [q commit:cbs count:1 options:opts];
      const std::uint64_t target = ++event_val_;
      [q signalEvent:event_m4_ value:target];
      committed_pending_ = true;

      bool done = (event_m4_.signaledValue >= target);
      for (int attempt = 0; !done && attempt < kMaxM4WaitChunks; ++attempt) {
        [event_m4_ waitUntilSignaledValue:target timeoutMS:5000];
        done = (event_m4_.signaledValue >= target);
        if (fb_state->failed.load(std::memory_order_acquire)) break;
      }
      committed_pending_ = false;
      if (fb_state->failed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(fb_state->mu);
        throw std::runtime_error("oxil-metal Metal 4 command buffer failed: " + fb_state->err_msg);
      }
      if (!done) {
        throw std::runtime_error("oxil-metal: Metal 4 GPU commit timed out after 30s");
      }
      return;
    }
#endif
  }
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
      if (enc_m4_) {
        [enc_m4_ endEncoding];
        enc_m4_ = nil;
      }
      if (cb_open_ && cb_m4_) {
        [cb_m4_ endCommandBuffer];
      }
      if (committed_pending_ && event_m4_) {
        [event_m4_ waitUntilSignaledValue:event_val_ timeoutMS:5000];
      }
    }
#endif
  } @catch (...) {
  }
  cb_open_ = false;
  committed_pending_ = false;
  bound_pso_ = nil;
}

}  // namespace oxil::metal
