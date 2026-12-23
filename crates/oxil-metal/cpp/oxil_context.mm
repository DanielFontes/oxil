#import "oxil_context.hpp"
#import "shaders/qgemm_m4_nax.hpp"

#include <IOKit/IOKitLib.h>
#include <libproc.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <mach/mach.h>
#include <sstream>
#include <sys/sysctl.h>
#include <stdexcept>

namespace oxil::metal {

namespace {

std::string ns_to_std(NSString* s) {
  if (!s) return {};
  const char* p = s.UTF8String;
  return p ? std::string(p) : std::string();
}

NSURL* file_url(const std::string& path) {
  if (path.empty()) return nil;
  NSString* ns = [NSFileManager.defaultManager
      stringWithFileSystemRepresentation:path.c_str()
                                  length:path.size()];
  return ns ? [NSURL fileURLWithPath:ns] : nil;
}

std::string sanitize_tag(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
      out.push_back(static_cast<char>(c));
    } else if (!out.empty() && out.back() != '_') {
      out.push_back('_');
    }
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  return out.empty() ? std::string("apple") : out;
}

std::uint64_t fnv1a_str(const std::string& s) {
  std::uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= static_cast<std::uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

std::uint32_t read_gpu_core_count(std::uint64_t reg_id) noexcept {
  std::uint32_t cores = 0;
  auto probe = [&](io_registry_entry_t entry) -> bool {
    if (!entry) return false;
    CFTypeRef prop = IORegistryEntryCreateCFProperty(
        entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    if (prop) {
      std::int64_t v = 0;
      if (CFGetTypeID(prop) == CFNumberGetTypeID() &&
          CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberSInt64Type, &v) &&
          v > 0 && v <= 4096) {
        cores = static_cast<std::uint32_t>(v);
      }
      CFRelease(prop);
    }
    return cores != 0;
  };
  io_registry_entry_t entry = IOServiceGetMatchingService(
      kIOMainPortDefault, IORegistryEntryIDMatching(reg_id));
  for (int d = 0; entry && d < 4 && !probe(entry); ++d) {
    io_registry_entry_t parent = MACH_PORT_NULL;
    if (IORegistryEntryGetParentEntry(entry, kIOServicePlane, &parent) != KERN_SUCCESS) {
      parent = MACH_PORT_NULL;
    }
    IOObjectRelease(entry);
    entry = parent;
  }
  if (entry) IOObjectRelease(entry);
  if (cores == 0) {
    io_registry_entry_t accel =
        IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
    if (accel) {
      probe(accel);
      IOObjectRelease(accel);
    }
  }
  return cores;
}

std::uint32_t detect_apple_family(id<MTLDevice> dev) noexcept {
  if (!dev) return 0;
  std::uint32_t fam = 0;
  for (std::uint32_t f = 7; f <= 9; ++f) {
    if ([dev supportsFamily:static_cast<MTLGPUFamily>(1000 + f)]) {
      fam = f;
    } else {
      return fam;
    }
  }
  if (@available(macOS 26.0, *)) {
    for (std::uint32_t f = 10; f <= 15; ++f) {
      if ([dev supportsFamily:static_cast<MTLGPUFamily>(1000 + f)]) {
        fam = f;
      } else {
        break;
      }
    }
  }
  return fam;
}

}  // namespace

OxilContext& OxilContext::instance() {
  static auto* ctx = new OxilContext();
  return *ctx;
}

std::uint64_t OxilContext::free_ram_headroom_bytes() noexcept {
  std::uint64_t total_ram = 0ULL;
  std::size_t sz = sizeof(total_ram);
  if (sysctlbyname("hw.memsize", &total_ram, &sz, nullptr, 0) != 0 || total_ram == 0ULL) {
    return 0ULL;
  }
  vm_statistics64_data_t vm{};
  mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
  vm_size_t page_sz = 16384u;
  host_page_size(mach_host_self(), &page_sz);
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                        reinterpret_cast<host_info64_t>(&vm), &cnt) != KERN_SUCCESS) {
    return 0ULL;
  }
  const std::uint64_t non_purge_anon =
      (vm.internal_page_count > vm.purgeable_count)
          ? (vm.internal_page_count - vm.purgeable_count)
          : 0ULL;
  const std::uint64_t unavail =
      (std::uint64_t(vm.wire_count) + std::uint64_t(vm.compressor_page_count) + non_purge_anon) *
      std::uint64_t(page_sz);
  return (total_ram > unavail) ? (total_ram - unavail) : 0ULL;
}

std::uint64_t OxilContext::avail_ram_bytes() noexcept {
  std::uint64_t total_ram = 0ULL;
  std::size_t sz = sizeof(total_ram);
  if (sysctlbyname("hw.memsize", &total_ram, &sz, nullptr, 0) != 0 || total_ram == 0ULL) {
    return 0ULL;
  }
  std::uint64_t avail = free_ram_headroom_bytes();
  // Add back this process's own anonymous footprint so already-loaded MLX/owned weights are
  // never double-subtracted when `OxilContext::instance()` initializes after model load!
  rusage_info_v4 ru{};
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&ru)) == 0) {
    const std::uint64_t self_fp = ru.ri_phys_footprint;
    avail = (self_fp >= total_ram - avail) ? total_ram : (avail + self_fp);
  }
  return avail;
}

OxilContext::OxilContext() {
  @autoreleasepool {
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) return;

    queue_m3_ = [device_ newCommandQueue];
    caps_.device_name = ns_to_std(device_.name);
    caps_.apple_family = detect_apple_family(device_);
    caps_.gpu_cores = read_gpu_core_count(device_.registryID);
    caps_.recommended_working_set_bytes = device_.recommendedMaxWorkingSetSize;

    const NSOperatingSystemVersion os = NSProcessInfo.processInfo.operatingSystemVersion;
    caps_.os_major = os.majorVersion > 0 ? static_cast<std::uint32_t>(os.majorVersion) : 0;
    caps_.os_minor = os.minorVersion > 0 ? static_cast<std::uint32_t>(os.minorVersion) : 0;
    caps_.os_patch = os.patchVersion > 0 ? static_cast<std::uint32_t>(os.patchVersion) : 0;

    caps_.has_metal32_bfloat = (caps_.apple_family >= 9 && caps_.os_major >= 15);
    init_binary_archive();

#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      const char* no_m4 = std::getenv("OXIL_NO_METAL4");
      const bool allow_m4 = (!no_m4 || no_m4[0] == '\0' || no_m4[0] == '0');
      queue_m4_ = allow_m4 ? [device_ newMTL4CommandQueue] : nil;
      caps_.has_metal4_queue = (queue_m4_ != nil);
      const char* no_nax = std::getenv("OXIL_NO_METAL4_NAX");
      const bool allow_nax = (!no_nax || no_nax[0] == '\0' || no_nax[0] == '0');
      if (allow_nax && caps_.apple_family >= 10 && caps_.has_metal4_queue) {
        if (@available(macOS 26.2, *)) {
          // Tiny 7-line NAX probe (~10ms vs ~400ms full qgemm compile) to verify MPP matmul2d.
          MTLCompileOptions* probe_opts = [[MTLCompileOptions alloc] init];
          probe_opts.languageVersion = static_cast<MTLLanguageVersion>(4 << 16);
          NSError* perr = nil;
          NSString* psrc = [NSString stringWithUTF8String:kNaxProbeSource];
          id<MTLLibrary> plib = [device_ newLibraryWithSource:psrc options:probe_opts error:&perr];
          id<MTLFunction> pfn = plib ? [plib newFunctionWithName:@"oxil_nax_probe"] : nil;
          id<MTLComputePipelineState> ppso = pfn ? [device_ newComputePipelineStateWithFunction:pfn error:&perr] : nil;
          caps_.has_metal4_nax = (ppso != nil);
          if (!caps_.has_metal4_nax) {
            const std::string detail = perr ? ns_to_std(perr.localizedDescription) : "unknown error";
            std::fprintf(
                stderr,
                "[oxil-metal] warn: Metal 4.0 NAX probe failed on %s (Apple%u, macOS %u.%u.%u); "
                "falling back to non-NAX Metal 4: %s\n",
                caps_.device_name.c_str(), caps_.apple_family,
                caps_.os_major, caps_.os_minor, caps_.os_patch, detail.c_str());
          }
        }
      }
    }
#endif

    if (caps_.has_metal4_nax) {
      caps_.tier = GpuTier::Apple10Metal4;
    } else if (caps_.has_metal32_bfloat) {
      caps_.tier = GpuTier::Apple9Metal32;
    } else {
      caps_.tier = GpuTier::Apple78Metal31;
    }

    init_residency();
  }
}

void OxilContext::init_binary_archive() {
  const char* home = std::getenv("HOME");
  if (!home || !home[0]) return;
  std::filesystem::path dir = std::filesystem::path(home) / "Library/Caches/oxil";
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) return;

  std::string os_build = ns_to_std(NSProcessInfo.processInfo.operatingSystemVersionString);
  std::ostringstream oss;
  oss << "oxil_metal_v024r3_" << sanitize_tag(caps_.device_name)
      << "_a" << caps_.apple_family
      << "_" << std::hex << std::setw(12) << std::setfill('0')
      << (fnv1a_str(os_build) & 0xFFFFFFFFFFFFULL)
      << ".metallib";
  const std::string cur_name = oss.str();
  archive_path_ = (dir / cur_name).string();

  // Best-effort cleanup of stale `oxil_metal_*.metallib` archives from earlier releases so user
  // cache disks never accumulate tens of MB of unused shader binaries across upgrades.
  std::error_code it_ec;
  for (const auto& entry : std::filesystem::directory_iterator(dir, it_ec)) {
    if (!entry.is_regular_file(it_ec)) continue;
    const std::string fname = entry.path().filename().string();
    if (fname != cur_name && fname.starts_with("oxil_metal_") && fname.ends_with(".metallib")) {
      std::error_code rm_ec;
      std::filesystem::remove(entry.path(), rm_ec);
    }
  }

  MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
  if (std::filesystem::is_regular_file(archive_path_, ec)) {
    desc.url = file_url(archive_path_);
  }
  NSError* err = nil;
  archive_ = [device_ newBinaryArchiveWithDescriptor:desc error:&err];
  if (!archive_ && desc.url != nil) {
    std::filesystem::remove(archive_path_, ec);
    desc.url = nil;
    err = nil;
    archive_ = [device_ newBinaryArchiveWithDescriptor:desc error:&err];
  }
  caps_.binary_archive_active = (archive_ != nil);
}

void OxilContext::init_residency() {
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) {
    // Probe whether this device actually supports MTLResidencySet (paravirtualized macOS VMs
    // expose the OS 15+ selector but return nil from newResidencySetWithDescriptor).
    MTLResidencySetDescriptor* probe_desc = [[MTLResidencySetDescriptor alloc] init];
    probe_desc.initialCapacity = 4;
    NSError* probe_err = nil;
    id<MTLResidencySet> probe_set = [device_ newResidencySetWithDescriptor:probe_desc error:&probe_err];
    if (!probe_set) {
      caps_.has_residency_set = false;
      return;
    }
    // Hard-cap weight residency shards at 16 (well below Metal's 32-set-per-queue limit,
    // leaving 16+ slots free for OxilBatchResidency's <= 10 per-CB sets on all Macs up to 512 GB).
    // Note: `requestResidency` (wired pinning) is separately gated by `pin_budget` in
    // `ensure_weight_residency_m4()`, so address-table registration only needs a generous ceiling
    // to keep Metal 4 + NAX active on tight-RAM M5/M6 Macs without forcing persistent wiring.
    constexpr std::uint64_t kMaxWeightShards = 16ULL;
    const std::uint64_t ws = caps_.recommended_working_set_bytes;
    std::uint64_t total_ram = 0ULL;
    std::size_t ram_sz = sizeof(total_ram);
    if (sysctlbyname("hw.memsize", &total_ram, &ram_sz, nullptr, 0) != 0) total_ram = ws;
    const std::uint64_t ram_floor =
        (total_ram > (3ULL << 30)) ? (total_ram - (3ULL << 30)) : ((ws * 85ULL) / 100ULL);
    max_residency_bytes_ = std::max(ws, ram_floor);
    const std::uint64_t target =
        (max_residency_bytes_ > 0ULL) ? (max_residency_bytes_ / kMaxWeightShards) : (2048ULL << 20);
    shard_cap_bytes_ = std::max<std::uint64_t>(target, 512ULL << 20);
    caps_.has_residency_set = true;
  }
#endif
}

id<MTLComputePipelineState> OxilContext::find_pipeline(const std::string& cache_key) const {
  std::lock_guard<std::mutex> lk(pso_mu_);
  auto it = pso_cache_.find(cache_key);
  return (it != pso_cache_.end()) ? it->second : nil;
}

id<MTLComputePipelineState> OxilContext::get_pipeline(
    const std::string& cache_key,
    const char* source_utf8,
    const char* fn_name_utf8,
    std::uint32_t lang_ver) {
  {
    std::lock_guard<std::mutex> lk(pso_mu_);
    auto it = pso_cache_.find(cache_key);
    if (it != pso_cache_.end()) return it->second;
  }

  id<MTLComputePipelineState> pso = nil;
  @autoreleasepool {
    if (!device_ || !source_utf8 || !fn_name_utf8) {
      throw std::runtime_error("oxil-metal: missing device or shader source");
    }
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    if (lang_ver >= 40) {
#if OXIL_HAS_METAL4_SDK
      if (@available(macOS 26.0, *)) {
        opts.languageVersion = static_cast<MTLLanguageVersion>(4 << 16);
      } else {
        throw std::runtime_error("oxil-metal: Metal 4.0 requires macOS 26+");
      }
#else
      throw std::runtime_error("oxil-metal: built without macOS 26 SDK for Metal 4.0");
#endif
    } else if (lang_ver >= 32) {
      opts.languageVersion = static_cast<MTLLanguageVersion>((3 << 16) + 2);
    } else {
      opts.languageVersion = static_cast<MTLLanguageVersion>((3 << 16) + 1);
    }
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      // All oxil-metal shaders use finite sentinels (-1e30f), enabling full Fast math FMA/BF16 throughput.
      opts.mathMode = MTLMathModeFast;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
    }
#else
    opts.fastMathEnabled = YES;
#endif

    const std::uint32_t eff_lv = (lang_ver >= 40u) ? 40u : ((lang_ver >= 32u) ? 32u : 31u);
    const std::size_t src_len = std::strlen(source_utf8);
    std::uint64_t src_h = 14695981039346656037ULL;
    std::uint64_t src_h2 = 0x9E3779B97F4A7C15ULL;
    for (std::size_t i = 0; i < src_len; ++i) {
      const std::uint64_t ch = static_cast<std::uint64_t>(static_cast<unsigned char>(source_utf8[i]));
      src_h = (src_h ^ ch) * 1099511628211ULL;
      src_h2 = (src_h2 ^ (ch + (i & 255u))) * 0xBF58476D1CE4E5B9ULL;
    }
    const std::uint64_t lib_key = src_h ^ (static_cast<std::uint64_t>(eff_lv) * 0x9E3779B97F4A7C15ULL);
    id<MTLLibrary> lib = nil;
    {
      std::lock_guard<std::mutex> lk(pso_mu_);
      auto lit = lib_cache_.find(lib_key);
      if (lit != lib_cache_.end() && lit->second.len == src_len && lit->second.h2 == src_h2) {
        lib = lit->second.lib;
      }
    }
    NSError* err = nil;
    if (!lib) {
      NSString* src = [NSString stringWithUTF8String:source_utf8];
      lib = [device_ newLibraryWithSource:src options:opts error:&err];
      if (!lib) {
        throw std::runtime_error(
            "oxil-metal shader compile failed (" + cache_key + "): " +
            ns_to_std(err.localizedDescription));
      }
      std::lock_guard<std::mutex> lk(pso_mu_);
      lib_cache_[lib_key] = LibCacheEntry{src_len, src_h2, lib};
    }
    NSString* fn_str = [NSString stringWithUTF8String:fn_name_utf8];
    id<MTLFunction> fn = [lib newFunctionWithName:fn_str];
    if (!fn) {
      throw std::runtime_error("oxil-metal: kernel function not found: " + std::string(fn_name_utf8));
    }

    MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
    pdesc.computeFunction = fn;
    pdesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    bool archive_hit = false;
    {
      std::lock_guard<std::mutex> alk(archive_mu_);
      if (archive_) {
        pdesc.binaryArchives = @[ archive_ ];
        err = nil;
        pso = [device_ newComputePipelineStateWithDescriptor:pdesc
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil
                                                       error:&err];
        archive_hit = (pso != nil);
      }
    }
    if (!pso) {
      pdesc.binaryArchives = nil;
      err = nil;
      pso = [device_ newComputePipelineStateWithDescriptor:pdesc
                                                   options:MTLPipelineOptionNone
                                                reflection:nil
                                                     error:&err];
    }
    if (!pso) {
      throw std::runtime_error(
          "oxil-metal PSO creation failed (" + cache_key + "): " +
          ns_to_std(err.localizedDescription));
    }
    if (!archive_hit) {
      std::lock_guard<std::mutex> alk(archive_mu_);
      if (archive_) {
        NSError* add_err = nil;
        if ([archive_ addComputePipelineFunctionsWithDescriptor:pdesc error:&add_err]) {
          archive_dirty_ = true;
        }
      }
    }
  }

  std::lock_guard<std::mutex> lk(pso_mu_);
  auto [it, _] = pso_cache_.emplace(cache_key, pso);
  return it->second;
}

void OxilContext::flush_binary_archive() {
  std::lock_guard<std::mutex> lk(archive_mu_);
  if (!archive_ || !archive_dirty_ || archive_path_.empty()) return;
  @autoreleasepool {
    std::string tmp = archive_path_ + ".tmp." + std::to_string(getpid());
    NSURL* tmp_url = file_url(tmp);
    NSError* err = nil;
    if (tmp_url && [archive_ serializeToURL:tmp_url error:&err]) {
      std::error_code ec;
      std::filesystem::rename(tmp, archive_path_, ec);
      if (ec) std::filesystem::remove(tmp, ec);
    } else {
      std::error_code ec;
      std::filesystem::remove(tmp, ec);
    }
    archive_dirty_ = false;
  }
}

void OxilContext::pin_weight_buffer(id<MTLBuffer> buf) {
#if OXIL_HAS_METAL32_SDK
  if (!buf || !caps_.has_residency_set) return;
  if (@available(macOS 15.0, *)) {
    // Sub-allocated MLX buffers (<= 256B) live on an MTLHeap; register the parent heap.
    id<MTLAllocation> alloc = (buf.heap != nil) ? static_cast<id<MTLAllocation>>(buf.heap)
                                                : static_cast<id<MTLAllocation>>(buf);
    const std::uint64_t bytes =
        (buf.heap != nil) ? static_cast<std::uint64_t>(buf.heap.size)
                          : static_cast<std::uint64_t>(buf.allocatedSize);
    const void* key = (__bridge const void*)alloc;
    std::lock_guard<std::mutex> lk(res_mu_);
    if (weight_allocs_.find(key) != weight_allocs_.end()) return;
    if (max_residency_bytes_ > 0 && weight_bytes_ + bytes > max_residency_bytes_) {
      weight_residency_capped_ = true;
      return;
    }
    constexpr std::size_t kMaxWeightShards = 16u;
    std::size_t target_idx = weight_shards_.size();
    const bool need_new = weight_shards_.empty() ||
        (weight_shards_.back().bytes > 0 &&
         weight_shards_.back().bytes + bytes > shard_cap_bytes_);
    if (!need_new) {
      target_idx = weight_shards_.size() - 1u;
    } else if (weight_shards_.size() < kMaxWeightShards) {
      MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
      desc.label = [NSString stringWithFormat:@"oxil.metal.weights.s%zu", weight_shards_.size()];
      desc.initialCapacity = 128;
      NSError* err = nil;
      id<MTLResidencySet> set = [device_ newResidencySetWithDescriptor:desc error:&err];
      if (!set) {
        weight_residency_capped_ = true;
        return;
      }
      weight_shards_.push_back(WeightResShard{set, 0ULL, true, false, false, false});
      target_idx = weight_shards_.size() - 1u;
    } else {
      // At kMaxWeightShards: place in the least-loaded shard to keep total sets strictly <= 16.
      auto min_it = std::min_element(
          weight_shards_.begin(), weight_shards_.end(),
          [](const WeightResShard& a, const WeightResShard& b) { return a.bytes < b.bytes; });
      target_idx = static_cast<std::size_t>(std::distance(weight_shards_.begin(), min_it));
    }
    WeightResShard& shard = weight_shards_[target_idx];
    [static_cast<id<MTLResidencySet>>(shard.set) addAllocation:alloc];
    shard.bytes += bytes;
    shard.dirty = true;
    weight_allocs_.emplace(key, bytes);
    weight_bytes_ += bytes;
    weight_res_dirty_ = true;
    weight_m3_ready_.store(false, std::memory_order_release);
    weight_m4_ready_.store(false, std::memory_order_release);
  }
#else
  (void)buf;
#endif
}

void OxilContext::commit_weight_residency() {
#if OXIL_HAS_METAL32_SDK
  if (!caps_.has_residency_set) return;
  if (@available(macOS 15.0, *)) {
    std::lock_guard<std::mutex> lk(res_mu_);
    if (!weight_res_dirty_) return;
    for (auto& shard : weight_shards_) {
      if (shard.dirty && shard.set) {
        [static_cast<id<MTLResidencySet>>(shard.set) commit];
        shard.dirty = false;
      }
    }
    weight_res_dirty_ = false;
  }
#endif
}

void OxilContext::clear_weight_residency() {
#if OXIL_HAS_METAL32_SDK
  if (!caps_.has_residency_set) return;
  if (@available(macOS 15.0, *)) {
    std::lock_guard<std::mutex> lk(res_mu_);
    weight_m3_ready_.store(false, std::memory_order_release);
    weight_m4_ready_.store(false, std::memory_order_release);
    for (auto& shard : weight_shards_) {
      id<MTLResidencySet> set = static_cast<id<MTLResidencySet>>(shard.set);
      if (!set) continue;
      if (shard.requested) {
        [set endResidency];
        shard.requested = false;
      }
      if (shard.attached_m3 && queue_m3_) {
        [queue_m3_ removeResidencySet:set];
      }
#if OXIL_HAS_METAL4_SDK
      if (@available(macOS 26.0, *)) {
        if (shard.attached_m4 && queue_m4_) {
          [queue_m4_ removeResidencySet:set];
        }
      }
#endif
      [set removeAllAllocations];
      [set commit];
    }
    weight_shards_.clear();
    weight_allocs_.clear();
    weight_bytes_ = 0;
    weight_res_dirty_ = false;
    weight_residency_capped_ = false;
    ++res_epoch_;
  }
#endif
}

std::uint64_t OxilContext::resident_weight_count() const {
  std::lock_guard<std::mutex> lk(res_mu_);
  return static_cast<std::uint64_t>(weight_allocs_.size());
}

std::uint64_t OxilContext::resident_weight_bytes() const {
  std::lock_guard<std::mutex> lk(res_mu_);
  return weight_bytes_;
}

std::uint64_t OxilContext::weight_residency_epoch() const {
  std::lock_guard<std::mutex> lk(res_mu_);
  return res_epoch_;
}

bool OxilContext::weight_residency_capped() const {
  std::lock_guard<std::mutex> lk(res_mu_);
  return weight_residency_capped_;
}

void OxilContext::ensure_weight_residency_m3() {
#if OXIL_HAS_METAL32_SDK
  if (!caps_.has_residency_set || !queue_m3_) return;
  if (weight_m3_ready_.load(std::memory_order_acquire)) return;
  if (@available(macOS 15.0, *)) {
    std::lock_guard<std::mutex> lk(res_mu_);
    weight_m4_ready_.store(false, std::memory_order_release);
    for (auto& shard : weight_shards_) {
      id<MTLResidencySet> set = static_cast<id<MTLResidencySet>>(shard.set);
      if (!set) continue;
      // Keep weight shards attached to only one active queue at a time (M3 xor M4) so both
      // queues never hold competing residency bindings simultaneously under tight RAM.
#if OXIL_HAS_METAL4_SDK
      if (@available(macOS 26.0, *)) {
        if (shard.attached_m4 && queue_m4_) {
          [queue_m4_ removeResidencySet:set];
          shard.attached_m4 = false;
        }
      }
#endif
      if (shard.dirty) {
        [set commit];
        shard.dirty = false;
      }
      if (!shard.attached_m3) {
        [queue_m3_ addResidencySet:set];
        shard.attached_m3 = true;
      }
    }
    weight_res_dirty_ = false;
    weight_m3_ready_.store(true, std::memory_order_release);
  }
#endif
}

void OxilContext::ensure_weight_residency_m4() {
#if OXIL_HAS_METAL4_SDK
  if (!caps_.has_residency_set) return;
  if (weight_m4_ready_.load(std::memory_order_acquire)) return;
  if (@available(macOS 26.0, *)) {
    if (!queue_m4_) return;
    std::lock_guard<std::mutex> lk(res_mu_);
    weight_m3_ready_.store(false, std::memory_order_release);
    const std::uint64_t ws_lim = caps_.recommended_working_set_bytes;
    const std::uint64_t reserve = (ws_lim >= (16ULL << 30)) ? (2ULL << 30) : (ws_lim / 10ULL);
    std::uint64_t pin_budget = (ws_lim > reserve) ? (ws_lim - reserve) : ws_lim;
    const std::uint64_t avail = avail_ram_bytes();
    if (avail > 0ULL) {
      const std::uint64_t os_cap = (avail > (4ULL << 30)) ? (avail - (4ULL << 30)) : 0ULL;
      pin_budget = std::min(pin_budget, os_cap);
    }
    const char* pin_env = std::getenv("OXIL_PIN_RESIDENCY");
    const bool force_off = (pin_env != nullptr && pin_env[0] == '0');
    const bool force_on = (pin_env != nullptr && pin_env[0] == '1');
    const std::uint64_t auto_budget = std::min((ws_lim * 82ULL) / 100ULL, pin_budget);
    // Avoid default requestResidency wiring on Apple7/8 (M1/M2) where macOS 27.2+ Metal 4
    // residency pinning of large file-backed NoCopy buffers can stall/hang first dispatch (#44).
    const bool auto_arch_ok = (caps_.apple_family >= 9u);
    const bool allow_pin = !force_off && weight_bytes_ > 0ULL &&
                           (force_on ? (weight_bytes_ <= pin_budget)
                                     : (auto_arch_ok && weight_bytes_ <= auto_budget));
    for (auto& shard : weight_shards_) {
      id<MTLResidencySet> set = static_cast<id<MTLResidencySet>>(shard.set);
      if (!set) continue;
      if (shard.attached_m3 && queue_m3_) {
        [queue_m3_ removeResidencySet:set];
        shard.attached_m3 = false;
      }
      if (shard.dirty) {
        [set commit];
        shard.dirty = false;
      }
      if (allow_pin && !shard.requested) {
        [set requestResidency];
        shard.requested = true;
      } else if (!allow_pin && shard.requested) {
        [set endResidency];
        shard.requested = false;
      }
      if (!shard.attached_m4) {
        [queue_m4_ addResidencySet:set];
        shard.attached_m4 = true;
      }
    }
    weight_res_dirty_ = false;
    weight_m4_ready_.store(true, std::memory_order_release);
  }
#endif
}

std::uint64_t oxil_metal_free_ram_headroom_bytes() {
  return OxilContext::free_ram_headroom_bytes();
}

}  // namespace oxil::metal
