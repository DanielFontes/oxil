#pragma once

#include "oxil_context.hpp"
#include "oxil_types.hpp"

#include <cstddef>
#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

#ifdef __OBJC__

// Unified single-CB compute stream supporting both Metal 3 (concurrent encoder + memoryBarrier)
// and Metal 4 (MTL4CommandBuffer + MTL4ArgumentTable + 256 KiB double-buffered UniformRing).
class OxilCommandStream {
 public:
  explicit OxilCommandStream(bool prefer_metal4 = false);
  ~OxilCommandStream();

  OxilCommandStream(const OxilCommandStream&) = delete;
  OxilCommandStream& operator=(const OxilCommandStream&) = delete;

  bool using_metal4() const noexcept { return use_m4_; }

  // Begins a new command buffer + concurrent compute encoder (`retained=true` retains bound buffers for async CBs;
  // optional `wait_ev`/`wait_val` inserts a GPU-side Metal 3 MTLEvent wait for untracked MLX buffers).
  void begin(bool retained = false, id<MTLEvent> wait_ev = nil, std::uint64_t wait_val = 0);
#if OXIL_HAS_METAL32_SDK
  // Attaches a transient residency set to the active command buffer (required for dynamic buffers on Metal 4).
  void use_residency_set(id<MTLResidencySet> set) API_AVAILABLE(macos(15.0));
  // Adds stream-owned dynamic uniform rings to `set` before committing `set`.
  void add_internal_residency(id<MTLResidencySet> set) const API_AVAILABLE(macos(15.0));
#endif

  void set_pipeline(id<MTLComputePipelineState> pso);
  void set_buffer(const BufRef& ref, std::uint32_t index);
  void set_bytes(const void* data, std::size_t length, std::uint32_t index);
  void dispatch(MTLSize grid_tgs, MTLSize tg_threads);
  void dispatch_indirect(const BufRef& indirect_buf, MTLSize tg_threads);
  void barrier();

  // Commits the active command buffer asynchronously (for 2-CB Early-Kick pipelining).
  void commit();

  // Commits the active Metal 3 CB asynchronously and signals a GPU-side MTLEvent for cross-CB ordering
  // over untracked MLX buffers (zero CPU-GPU wait bubble).
  void commit_signal_m3();

  // Returns the pending Metal 3 MTLEvent + value if this stream has an in-flight signaled async CB.
  bool pending_m3_event(id<MTLEvent>* ev_out, std::uint64_t* val_out) const noexcept;

  // Enqueues a Metal 4 GPU-side queue wait so this stream executes strictly after `prev.commit()`.
  void wait_for(const OxilCommandStream& prev);

  // Ends encoding if active, commits, and waits until GPU execution completes.
  void commit_and_wait();

  // Waits for an already-committed async stream (`commit()`) and verifies zero GPU errors.
  void wait_and_check_committed();

  // Hardware GPU execution time (milliseconds) of the last completed Metal 3 CB.
  double last_gpu_ms() const noexcept { return last_gpu_ms_; }

  // Safely closes any open encoder/CB on exception unwind (and drains already-committed work).
  void abort() noexcept;

 private:
  void ensure_m4_resources();

  bool use_m4_ = false;
  bool cb_open_ = false;
  bool committed_pending_ = false;
  id<MTLCommandBuffer> cb_m3_ = nil;
  id<MTLComputeCommandEncoder> enc_m3_ = nil;
  id<MTLComputePipelineState> bound_pso_ = nil;
  id<MTLEvent> event_m3_ = nil;
  std::uint64_t event_m3_val_ = 0;
  double last_gpu_ms_ = 0.0;

#if OXIL_HAS_METAL4_SDK
  id<MTL4CommandAllocator> alloc_m4_[2] API_AVAILABLE(macos(26.0)) = {nil, nil};
  id<MTL4CommandBuffer> cb_m4_ API_AVAILABLE(macos(26.0)) = nil;
  id<MTL4ComputeCommandEncoder> enc_m4_ API_AVAILABLE(macos(26.0)) = nil;
  id<MTL4ArgumentTable> arg_table_ API_AVAILABLE(macos(26.0)) = nil;
  id<MTLSharedEvent> event_m4_ API_AVAILABLE(macos(26.0)) = nil;
  id<MTLBuffer> uniform_ring_[2] = {nil, nil};
  std::uint64_t uniform_cursor_ = 0;
  std::uint64_t event_val_ = 0;
  std::uint32_t ring_slot_ = 0;
#endif
};

#endif

}  // namespace oxil::metal
