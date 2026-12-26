#pragma once

#include "oxil_context.hpp"
#include "oxil_types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

#ifdef __OBJC__

// Unified single-CB compute stream supporting both Metal 3 (concurrent encoder + memoryBarrier)
// and Metal 4 (MTL4CommandBuffer + MTL4ArgumentTable + 256 KiB double-buffered UniformRing).
class OxilCommandStream {
 public:
  explicit OxilCommandStream(bool prefer_metal4 = false, bool attach_weights = true);
  ~OxilCommandStream();

  OxilCommandStream(const OxilCommandStream&) = delete;
  OxilCommandStream& operator=(const OxilCommandStream&) = delete;

  bool using_metal4() const noexcept { return use_m4_; }
  bool attaches_weights() const noexcept { return attach_weights_; }

  // Begins a new command buffer + concurrent compute encoder (`retained=true` retains bound buffers for async CBs;
  // optional `wait_ev`/`wait_val` inserts a GPU-side Metal 3 MTLEvent wait for untracked MLX buffers).
  void begin(bool retained = false, id<MTLEvent> wait_ev = nil, std::uint64_t wait_val = 0);
#if OXIL_HAS_METAL32_SDK
  // Attaches a transient residency set to the active command buffer (required for dynamic buffers on Metal 4).
  void use_residency_set(id<MTLResidencySet> set) API_AVAILABLE(macos(15.0));
  // Attaches multiple residency sets in a single API call (`count > 0`).
  void use_residency_sets(const id<MTLResidencySet>* sets, std::size_t count) API_AVAILABLE(macos(15.0));
  // Adds stream-owned dynamic uniform rings to `set` before committing `set`.
  void add_internal_residency(id<MTLResidencySet> set) const API_AVAILABLE(macos(15.0));
  // Appends stream-owned uniform ring buffers to `out` for cached residency set tracking.
  void collect_internal_buffers(std::vector<id<MTLBuffer>>& out) const;
#endif
  // Declares indirect `gpuAddress` resources on Metal 3 when MTLResidencySet is unavailable.
  void use_resource(id<MTLResource> res, MTLResourceUsage usage) {
    if (!use_m4_ && enc_m3_ && res) [enc_m3_ useResource:res usage:usage];
  }
  void use_resources(const std::vector<id<MTLBuffer>>& bufs, MTLResourceUsage usage) {
    if (use_m4_ || !enc_m3_ || bufs.empty()) return;
    std::vector<__unsafe_unretained id<MTLResource>> raw;
    raw.reserve(bufs.size());
    for (id<MTLBuffer> b : bufs) {
      if (b) raw.push_back(b);
    }
    if (!raw.empty()) {
      [enc_m3_ useResources:raw.data() count:static_cast<NSUInteger>(raw.size()) usage:usage];
    }
  }

  void set_pipeline(id<MTLComputePipelineState> pso);
  void set_buffer(const BufRef& ref, std::uint32_t index);
  void set_bytes(const void* data, std::size_t length, std::uint32_t index);
  void dispatch(MTLSize grid_tgs, MTLSize tg_threads);
  void dispatch_indirect(const BufRef& indirect_buf, MTLSize tg_threads);
  void barrier();
  // Cross-CB Metal 4 GPU barrier waiting on prior compute dispatches on the same queue.
  void barrier_queue_dispatch();

  // Commits the active command buffer asynchronously (for 2-CB Early-Kick pipelining).
  void commit();

  // Commits the active Metal 3 CB asynchronously and signals a GPU-side MTLEvent for cross-CB ordering
  // over untracked MLX buffers (zero CPU-GPU wait bubble).
  void commit_signal_m3();

  // Returns the pending Metal 3 MTLEvent + value if this stream has an in-flight signaled async CB.
  bool pending_m3_event(id<MTLEvent>* ev_out, std::uint64_t* val_out) const noexcept;

#if OXIL_HAS_METAL4_SDK
  // Returns the pending Metal 4 MTLSharedEvent + value if this stream has an in-flight async CB.
  bool pending_m4_event(id<MTLSharedEvent>* ev_out, std::uint64_t* val_out) const noexcept
      API_AVAILABLE(macos(26.0));
  // Enqueues a GPU-side wait on `queue_m4_` for a previously signaled Metal 4 shared event.
  void wait_for_m4_event(id<MTLSharedEvent> ev, std::uint64_t val) API_AVAILABLE(macos(26.0));
#endif

  // Enqueues a Metal 4 GPU-side queue wait so this stream executes strictly after `prev.commit()`.
  void wait_for(const OxilCommandStream& prev);

  // Ends encoding if active, commits, and waits until GPU execution completes.
  void commit_and_wait();

  // Waits for an already-committed async stream (`commit()`) and verifies zero GPU errors.
  void wait_and_check_committed();

  // Hardware GPU execution time (milliseconds) of the last completed Metal 3 CB.
  double last_gpu_ms() const noexcept { return last_gpu_ms_; }

  // Monotonically incremented whenever internal Metal 4 uniform rings are (re)allocated.
  std::uint64_t residency_gen() const noexcept { return residency_gen_; }

  // Safely closes any open encoder/CB on exception unwind (and drains already-committed work).
  void abort() noexcept;

 private:
  void ensure_m4_resources();

  bool use_m4_ = false;
  bool attach_weights_ = true;
  bool cb_open_ = false;
  bool committed_pending_ = false;
  id<MTLCommandBuffer> cb_m3_ = nil;
  id<MTLComputeCommandEncoder> enc_m3_ = nil;
  id<MTLComputePipelineState> bound_pso_ = nil;
  id<MTLEvent> event_m3_ = nil;
  std::uint64_t event_m3_val_ = 0;
  double last_gpu_ms_ = 0.0;
  std::uint64_t residency_gen_ = 0;

#if OXIL_HAS_METAL4_SDK
  id<MTL4CommandAllocator> alloc_m4_[2] API_AVAILABLE(macos(26.0)) = {nil, nil};
  id<MTL4CommandBuffer> cb_m4_ API_AVAILABLE(macos(26.0)) = nil;
  id<MTL4ComputeCommandEncoder> enc_m4_ API_AVAILABLE(macos(26.0)) = nil;
  id<MTL4ArgumentTable> arg_table_ API_AVAILABLE(macos(26.0)) = nil;
  id<MTLSharedEvent> event_m4_ API_AVAILABLE(macos(26.0)) = nil;
  MTL4CommitFeedbackHandler fb_handler_m4_ API_AVAILABLE(macos(26.0)) = nil;
  struct M4FeedbackState;
  std::shared_ptr<M4FeedbackState> fb_m4_;
  bool m4_poisoned_ = false;
  id<MTLBuffer> uniform_ring_[2] = {nil, nil};
  std::uint64_t uniform_cursor_ = 0;
  std::uint64_t event_val_ = 0;
  std::uint32_t ring_slot_ = 0;
#endif
};

// Two-tier Metal 4 transient residency cache:
// - `stable_res` caches long-lived session buffers (arena, uniform rings, 40-layer KV/GDN caches)
//   and skips `removeAllAllocations` + `commit` on consecutive steps when exact `(alloc, gpu_addr)`
//   keys are unchanged.
// - `step_res` tracks only the `<= 4` per-step ephemeral output buffers (`logits`, `ple`, `taps`),
//   rebuilt cheaply (~4 us) with zero ABA / freed-allocation risk.
class OxilTransientResidency {
 public:
  ~OxilTransientResidency() { clear(); }
  void attach(
      OxilCommandStream& s0,
      OxilCommandStream* s1,
      const std::vector<id<MTLBuffer>>& stable_bufs,
      const std::vector<id<MTLBuffer>>& step_bufs,
      const char* label_prefix);
  void clear();
  void clear_step() {
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      if (step_res_ && !step_sig_.empty()) { [step_res_ removeAllAllocations]; [step_res_ commit]; }
      step_sig_.clear();
    }
#endif
  }

 private:
#if OXIL_HAS_METAL32_SDK
  id<MTLResidencySet> stable_res_ API_AVAILABLE(macos(15.0)) = nil;
  id<MTLResidencySet> step_res_ API_AVAILABLE(macos(15.0)) = nil;
  bool stable_res_requested_ = false;
  std::vector<std::pair<std::uintptr_t, std::uint64_t>> stable_sig_;
  std::vector<std::pair<std::uintptr_t, std::uint64_t>> step_sig_;
#endif
};

// Three-tier Metal 4 continuous-batching residency cache (`[engine_res, stream_res[id_b], step_res]`):
// - `engine_res_` holds arena + uniform rings (rebuilt only on arena resize).
// - `bucket_res_[stream_id & 7]` shards live streams into <= 8 residency sets so Metal 4's
//   hard limit of 32 residency sets per command buffer is never exceeded (even at B = 32..64),
//   while joins/exits only rebuild 1 of 8 buckets.
// - `step_res_` holds ephemeral per-step output buffers (`ple_emb`, `logits`).
class OxilBatchResidency {
 public:
  void attach(
      OxilCommandStream& s0,
      OxilCommandStream* s1,
      const std::vector<id<MTLBuffer>>& engine_bufs,
      const std::uint64_t* stream_ids,
      const std::vector<std::vector<id<MTLBuffer>>>& per_stream_bufs,
      const std::vector<id<MTLBuffer>>& step_bufs,
      const char* label_prefix);
  void clear();
  void clear_step() {
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      if (step_res_ && !step_sig_.empty()) { [step_res_ removeAllAllocations]; [step_res_ commit]; }
      step_sig_.clear();
    }
#endif
  }

 private:
#if OXIL_HAS_METAL32_SDK
  static constexpr std::size_t kResBuckets = 8u;
  struct StreamEntry {
    id<MTLResidencySet> set API_AVAILABLE(macos(15.0)) = nil;
    std::vector<std::pair<std::uintptr_t, std::uint64_t>> sig;
  };
  id<MTLResidencySet> engine_res_ API_AVAILABLE(macos(15.0)) = nil;
  std::vector<std::pair<std::uintptr_t, std::uint64_t>> engine_sig_;
  StreamEntry bucket_res_[kResBuckets];
  id<MTLResidencySet> step_res_ API_AVAILABLE(macos(15.0)) = nil;
  std::vector<std::pair<std::uintptr_t, std::uint64_t>> step_sig_;
#endif
};

#endif

}  // namespace oxil::metal
