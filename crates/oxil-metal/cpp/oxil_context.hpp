#pragma once

#include "oxil_types.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import "oxil_residency_heartbeat.hpp"
#endif

namespace oxil::metal {

// Shared 7-line Metal 4.0 MPP `matmul2d` probe compiled at runtime on Apple10+ and in CI tests on
// macOS 26.2+ (`ushort(0)` disambiguates `is_valid_element(thread_index_type)` from pointer
// overload introduced in macOS 27.3 / Metal compiler 32023.928+).
inline constexpr const char* kNaxProbeSource =
    "#include <metal_stdlib>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace metal; using namespace mpp::tensor_ops;\n"
    "kernel void oxil_nax_probe(device half* a [[buffer(0)]], device half* b [[buffer(1)]], device float* c [[buffer(2)]]) {\n"
    "  auto ta = tensor(a, dextents<int,2>{16,16}, array<int,2>{1,16});\n"
    "  auto tb = tensor(b, dextents<int,2>{16,16}, array<int,2>{1,16});\n"
    "  constexpr auto d = matmul2d_descriptor(16,16,16,false,true,false,matmul2d_descriptor::mode::multiply);\n"
    "  matmul2d<d, execution_simdgroups<1>> op; auto acc = op.template get_destination_cooperative_tensor<decltype(ta),decltype(tb),float>();\n"
    "  op.run(ta, tb, acc); if (acc.is_valid_element(ushort(0))) c[0] = acc[ushort(0)];\n"
    "}\n";

struct GpuCaps {
  std::string device_name;
  std::uint32_t apple_family = 0;
  std::uint32_t gpu_cores = 0;
  std::uint32_t os_major = 0;
  std::uint32_t os_minor = 0;
  std::uint32_t os_patch = 0;
  std::uint64_t recommended_working_set_bytes = 0;
  bool has_metal32_bfloat = false;
  bool has_metal4_queue = false;
  bool has_metal4_nax = false;
  bool has_direct_qgemm = false;  // direct packed-weight NAX QGEMM passed the startup probe
  bool has_residency_set = false;
  bool binary_archive_active = false;
  GpuTier tier = GpuTier::Apple78Metal31;
};

#ifdef __OBJC__

// Clean-room singleton Metal 3.1/3.2/4.0 execution context (zero libmlx dependencies).
class OxilContext {
 public:
  static OxilContext& instance();

  id<MTLDevice> device() const noexcept { return device_; }
  id<MTLCommandQueue> queue_m3() const noexcept { return queue_m3_; }
#if OXIL_HAS_METAL4_SDK
  id<MTL4CommandQueue> queue_m4() const noexcept API_AVAILABLE(macos(26.0)) { return queue_m4_; }
#endif
  const GpuCaps& caps() const noexcept { return caps_; }
  // Live macOS available (free + inactive + purgeable + self_fp) RAM in bytes (0 if unavailable).
  static std::uint64_t avail_ram_bytes() noexcept;
  // Live macOS remaining RAM headroom EXCLUDING this process's footprint (0 if unavailable).
  static std::uint64_t free_ram_headroom_bytes() noexcept;

  // Fast lock-checked cache lookup without building shader source.
  id<MTLComputePipelineState> find_pipeline(const std::string& cache_key) const;

  // Compiles (or fetches from cache / MTLBinaryArchive) a compute pipeline state.
  // `lang_ver`: 0 = default (3.1), 32 = Metal 3.2 (bfloat), 40 = Metal 4.0 (MPP NAX).
  id<MTLComputePipelineState> get_pipeline(
      const std::string& cache_key,
      const char* source_utf8,
      const char* fn_name_utf8,
      std::uint32_t lang_ver = 31);

  // Registers an externally owned MTLBuffer (or its parent MTLHeap if sub-allocated)
  // in the static weights residency set (up to 85% working-set budget).
  void pin_weight_buffer(id<MTLBuffer> buf);
  void commit_weight_residency();
  void clear_weight_residency();
  std::uint64_t resident_weight_count() const;
  std::uint64_t resident_weight_bytes() const;
  std::uint64_t max_residency_bytes() const;
  std::uint64_t weight_residency_epoch() const;
  bool weight_residency_capped() const;
  bool residency_pinned() const noexcept { return heartbeat_.is_pinned(); }
  std::uint64_t hw_working_set_bytes() const noexcept { return hw_working_set_bytes_; }

  // Commits dirty weight shards, computes Issue #44-safe pin policy, and arms/touches
  // the detached heartbeat (zero queue attachment on Metal 3 & Metal 4).
  void touch_weight_residency_detached();
#if OXIL_HAS_METAL4_SDK
  // Attaches <= 16 non-empty static weight residency sets directly to an open Metal 4 CB.
  void attach_weight_residency_cb_m4(id<MTL4CommandBuffer> cb) API_AVAILABLE(macos(26.0));
#endif

  // Flushes any newly compiled pipelines into the atomic on-disk MTLBinaryArchive.
  // Debounced to >= 60 s unless `force == true` (atexit hook flushes once on process exit).
  void flush_binary_archive(bool force = false);

 private:
  OxilContext();
  void init_binary_archive();
  void init_residency();
  bool compute_allow_weight_pin_locked() const noexcept;
  // Compiles the direct packed-weight kernel and checks it against a CPU FP64 reference.
  bool probe_direct_qgemm();

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_m3_ = nil;
#if OXIL_HAS_METAL4_SDK
  id<MTL4CommandQueue> queue_m4_ API_AVAILABLE(macos(26.0)) = nil;
#endif
  id<MTLBinaryArchive> archive_ = nil;
  std::string archive_path_;
  bool archive_dirty_ = false;
  std::chrono::steady_clock::time_point last_archive_flush_{};

  GpuCaps caps_;

  struct LibCacheEntry {
    std::size_t len = 0;
    std::uint64_t h2 = 0;
    id<MTLLibrary> lib = nil;
  };
  mutable std::mutex pso_mu_;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pso_cache_;
  std::unordered_map<std::uint64_t, LibCacheEntry> lib_cache_;
  mutable std::mutex archive_mu_;

  struct WeightResShard {
    id set = nil;  // id<MTLResidencySet> on macOS 15+
    std::uint64_t bytes = 0;
    bool dirty = false;
  };
  mutable std::mutex res_mu_;
  std::vector<WeightResShard> weight_shards_;
  std::unordered_map<const void*, std::uint64_t> weight_allocs_;
  std::uint64_t weight_bytes_ = 0;
  std::uint64_t hw_working_set_bytes_ = 0;
  std::uint64_t max_residency_bytes_ = 0;
  std::uint64_t shard_cap_bytes_ = 0;
  std::uint64_t res_epoch_ = 1;
  bool weight_res_dirty_ = false;
  bool weight_residency_capped_ = false;
  std::atomic<bool> weight_detached_ready_{false};
  OxilResidencyHeartbeat heartbeat_;
};

#endif

}  // namespace oxil::metal
