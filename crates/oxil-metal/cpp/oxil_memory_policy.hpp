#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace oxil::metal {

// Named Mac hardware profiles used for constrained-Mac simulation & sanitizer unit tests.
struct SimulatedMacProfile {
  const char* name;
  std::uint64_t total_ram_bytes;
  std::uint64_t working_set_bytes;
  std::uint32_t apple_family;
  bool has_metal4_nax;
};

inline constexpr SimulatedMacProfile kSimulatedMacProfiles[] = {
    {"m1-16g", 16ULL << 30, (16ULL << 30) * 2ULL / 3ULL, 7u, false},
    {"m4-pro-24g", 24ULL << 30, 16ULL << 30, 9u, false},
    {"m1-max-32g", 32ULL << 30, (32ULL << 30) * 2ULL / 3ULL, 7u, false},
    {"m4-max-36g", 36ULL << 30, 27ULL << 30, 9u, false},
    {"m5-pro-48g", 48ULL << 30, 36ULL << 30, 10u, true},
    {"m1-max-64g", 64ULL << 30, 48ULL << 30, 7u, false},
    {"m3-ultra-96g", 96ULL << 30, 72ULL << 30, 9u, false},
    {"m4-max-128g", 128ULL << 30, 96ULL << 30, 9u, false},
};

inline const SimulatedMacProfile* find_simulated_mac_profile(const char* name) noexcept {
  if (!name || !name[0]) return nullptr;
  for (const auto& p : kSimulatedMacProfiles) {
    if (std::strcmp(p.name, name) == 0) return &p;
  }
  return nullptr;
}

struct OxilMemoryPolicyInput {
  std::uint64_t hw_working_set_bytes = 0;
  std::uint64_t total_ram_bytes = 0;
  std::uint64_t avail_ram_bytes = 0;
  std::uint64_t cap_working_set_mb = 0;  // from OXIL_MAX_WORKING_SET_MB / OXIL_SIMULATE_MAC_PROFILE
  std::uint32_t apple_family = 7;
  bool has_metal4_nax = false;
  bool allow_over_ws = false;  // explicit OXIL_M4_ALLOW_OVER_WS=1 opt-in
  int pin_override = 0;        // -1 = force_off, 0 = auto, +1 = force_on
};

// Parses `OXIL_MAX_WORKING_SET_MB` (or `OXIL_SIMULATE_MAC_PROFILE`) into a MiB cap (0 = uncapped).
inline std::uint64_t read_working_set_cap_mb_env() noexcept {
  if (const char* s = std::getenv("OXIL_MAX_WORKING_SET_MB"); s && s[0]) {
    char* end = nullptr;
    const unsigned long long mb = std::strtoull(s, &end, 10);
    if (end != s && mb >= 1024ULL && mb <= (512ULL * 1024ULL)) {
      return static_cast<std::uint64_t>(mb);
    }
  }
  if (const char* prof = std::getenv("OXIL_SIMULATE_MAC_PROFILE"); prof && prof[0]) {
    if (const auto* p = find_simulated_mac_profile(prof)) {
      return p->working_set_bytes >> 20;
    }
  }
  return 0ULL;
}

inline bool read_allow_over_ws_env() noexcept {
  const char* s = std::getenv("OXIL_M4_ALLOW_OVER_WS");
  return s && s[0] != '\0' && s[0] != '0';
}

inline int read_pin_override_env() noexcept {
  const char* s = std::getenv("OXIL_PIN_RESIDENCY");
  if (!s || !s[0]) return 0;
  if (s[0] == '0') return -1;
  if (s[0] == '1') return 1;
  return 0;
}

// Effective GPU working set: simulation can only constrain DOWNWARD, never exceed real hardware.
inline std::uint64_t effective_working_set_bytes(
    std::uint64_t hw_ws_bytes, std::uint64_t cap_mb) noexcept {
  if (cap_mb == 0ULL) return hw_ws_bytes;
  const std::uint64_t cap_bytes = cap_mb << 20;
  return (hw_ws_bytes > 0ULL) ? std::min(hw_ws_bytes, cap_bytes) : cap_bytes;
}

// Computes the hard ceiling for static weight `MTLResidencySet` registration (Issue #67 fix).
// - On <= 24 GiB Macs and all non-NAX Macs (Apple7/8/9, where Metal 3 runs identical shaders),
//   strictly cap at `eff_ws` (`recommendedMaxWorkingSetSize`) so Metal 4 never silently evicts.
// - On NAX-capable M5+ Macs with >= 36 GiB RAM (eff_ws >= 24 GiB), allow +5% slack (bounded by
//   `total_ram - 3 GiB`) so borderline NAX models keep Metal 4 + NAX without silent downgrade.
// - Explicit `allow_over_ws` restores the legacy `max(eff_ws, total_ram - 3 GiB)` ceiling.
inline std::uint64_t compute_residency_ceiling(const OxilMemoryPolicyInput& in) noexcept {
  const std::uint64_t eff_ws =
      effective_working_set_bytes(in.hw_working_set_bytes, in.cap_working_set_mb);
  if (eff_ws == 0ULL) return 0ULL;
  const std::uint64_t total_ram = (in.total_ram_bytes > 0ULL) ? in.total_ram_bytes : eff_ws;
  const std::uint64_t ram_floor =
      (total_ram > (3ULL << 30)) ? (total_ram - (3ULL << 30)) : ((eff_ws * 85ULL) / 100ULL);
  if (in.allow_over_ws) {
    return std::max(eff_ws, ram_floor);
  }
  const bool tight_mac = (total_ram <= (24ULL << 30)) || (eff_ws <= (18ULL << 30));
  if (!in.has_metal4_nax || tight_mac) {
    return eff_ws;
  }
  const std::uint64_t nax_slack = eff_ws + (eff_ws / 20ULL);
  return std::min(nax_slack, std::max(eff_ws, ram_floor));
}

// Computes whether `requestResidency` wired pinning is safe for static weights (#44-safe).
inline bool compute_allow_weight_pin(
    const OxilMemoryPolicyInput& in, std::uint64_t weight_bytes) noexcept {
  if (weight_bytes == 0ULL || in.pin_override < 0) return false;
  const std::uint64_t ws_lim =
      effective_working_set_bytes(in.hw_working_set_bytes, in.cap_working_set_mb);
  if (ws_lim == 0ULL) return false;
  const std::uint64_t reserve = (ws_lim >= (16ULL << 30)) ? (2ULL << 30) : (ws_lim / 10ULL);
  std::uint64_t pin_budget = (ws_lim > reserve) ? (ws_lim - reserve) : ws_lim;
  if (in.avail_ram_bytes > 0ULL) {
    const std::uint64_t os_cap =
        (in.avail_ram_bytes > (4ULL << 30)) ? (in.avail_ram_bytes - (4ULL << 30)) : 0ULL;
    pin_budget = std::min(pin_budget, os_cap);
  }
  const std::uint64_t auto_budget = std::min((ws_lim * 82ULL) / 100ULL, pin_budget);
  const bool auto_arch_ok = (in.apple_family >= 9u);
  return (in.pin_override > 0) ? (weight_bytes <= pin_budget)
                               : (auto_arch_ok && weight_bytes <= auto_budget);
}

// Minimum buffer byte alignment for zero-copy mmap weight windows (8B on tight RAM or tight
// GPU working set, 16B only when weights fit <= 80% of BOTH available RAM and working set).
// Prevents copying multi-GiB `offset%16==8` shards into anonymous GPU slabs on 24 GB Macs (#67).
inline std::uint32_t compute_min_nocopy_align(
    bool advise_willneed,
    std::uint64_t total_shard_bytes,
    std::uint64_t ram_cap,
    std::uint64_t eff_ws = 0ULL) noexcept {
  const std::uint64_t budget =
      (eff_ws > 0ULL && ram_cap > 0ULL) ? std::min(ram_cap, eff_ws)
                                        : (ram_cap > 0ULL ? ram_cap : eff_ws);
  return (!advise_willneed || budget == 0ULL || total_shard_bytes * 5ULL > budget * 4ULL)
      ? 8u
      : 16u;
}

// Aligned copy-slab thresholds for Universal weight loading (#67 follow-up):
// Large weight tensors (>= 8 MiB) receive exact page-aligned buffers without discarding the
// active small-tensor bump slab (16 MiB), eliminating multi-GiB tail fragmentation on 30B models.
inline constexpr std::size_t kUnivSmallSlabBytes = 16ULL << 20;
inline constexpr std::size_t kUnivDedicatedSlabThresholdBytes = 8ULL << 20;

inline bool should_use_dedicated_slab_buffer(std::size_t aligned_bytes) noexcept {
  return aligned_bytes >= kUnivDedicatedSlabThresholdBytes;
}

// Default lossless BF16 KV eligibility for small all-full-attention dense models (e.g. Qwen3-4B/8B).
// Keeps lossless BF16 KV on 16 GB Macs (`4 GiB` free headroom above weights) so 4B/8B models do not
// drop to quantized `q4_asym` KV and lose eval accuracy while using < 1 GiB KV total.
inline bool compute_small_dense_bf16_ok(
    bool has_sliding,
    std::uint64_t total_shard_bytes,
    std::uint64_t ram_cap) noexcept {
  return !has_sliding &&
      (total_shard_bytes >= (256ULL << 20)) &&
      (total_shard_bytes <= (8ULL << 30)) &&
      (ram_cap >= total_shard_bytes + (4ULL << 30));
}

// Estimates transient GPU residency buffers attached alongside weights & primary arena on Universal
// Metal 4 CBs (KV cache growth floor + DFlash2 tail arena, context ring, and tap buffers, Issue #74).
inline std::uint64_t estimate_universal_runtime_residency_bytes(
    bool dflash_enabled,
    std::uint64_t dflash_ring_bytes,
    std::uint64_t kv_floor_bytes) noexcept {
  const std::uint64_t kv = std::max<std::uint64_t>(kv_floor_bytes, 256ULL << 20);
  if (!dflash_enabled) {
    return kv;
  }
  constexpr std::uint64_t kTailArenaBytes = 32ULL << 20;
  constexpr std::uint64_t kDFlashTapsAndHeadBytes = 64ULL << 20;
  return kv + kTailArenaBytes + dflash_ring_bytes + kDFlashTapsAndHeadBytes;
}

// Deterministic Universal engine Metal 4 admission check including actual transient arena, KV,
// and optional DFlash2 residency footprint.
struct Metal4AdmissionResult {
  bool use_metal4 = false;
  const char* fallback_reason = "none";
  std::uint64_t required_bytes = 0;
  std::uint64_t budget_bytes = 0;
};

inline Metal4AdmissionResult decide_universal_metal4(
    bool has_m4_queue,
    bool has_residency_set,
    bool residency_capped,
    std::uint64_t weight_bytes,
    std::uint64_t arena_bytes,
    const OxilMemoryPolicyInput& in,
    std::uint64_t extra_transient_bytes = 0ULL) noexcept {
  Metal4AdmissionResult out{};
  const std::uint64_t eff_ws =
      effective_working_set_bytes(in.hw_working_set_bytes, in.cap_working_set_mb);
  out.required_bytes = weight_bytes + arena_bytes + extra_transient_bytes;
  out.budget_bytes = in.allow_over_ws ? compute_residency_ceiling(in) : eff_ws;
  if (!has_m4_queue) {
    out.use_metal4 = false;
    out.fallback_reason = "no_metal4_queue";
    return out;
  }
  if (!has_residency_set) {
    out.use_metal4 = false;
    out.fallback_reason = "no_residency_set";
    return out;
  }
  if (residency_capped) {
    out.use_metal4 = false;
    out.fallback_reason = "working_set_cap";
    return out;
  }
  if (out.budget_bytes > 0ULL && out.required_bytes > out.budget_bytes) {
    out.use_metal4 = false;
    out.fallback_reason = "working_set_transient_cap";
    return out;
  }
  out.use_metal4 = true;
  out.fallback_reason = "none";
  return out;
}

}  // namespace oxil::metal
