// Pure C++20 control-plane test suite compiled under BOTH AddressSanitizer+UBSan and ThreadSanitizer.
// Zero Metal / ObjC framework links -> fast, deterministic, runs on every PR in GitHub Actions.

#include "oxil_memory_policy.hpp"
#include "oxil_perf_diag.hpp"
#include "oxil_residency_state.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace oxil::metal;

constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kGiB = 1ULL << 30;

OxilMemoryPolicyInput from_profile(const char* name) {
  const SimulatedMacProfile* p = find_simulated_mac_profile(name);
  assert(p != nullptr);
  OxilMemoryPolicyInput in{};
  in.hw_working_set_bytes = p->working_set_bytes;
  in.total_ram_bytes = p->total_ram_bytes;
  in.avail_ram_bytes = (p->total_ram_bytes * 85ULL) / 100ULL;
  in.apple_family = p->apple_family;
  in.has_metal4_nax = p->has_metal4_nax;
  return in;
}

void test_simulated_mac_matrix() {
  // Verify all 8 named profiles exist and stay well-ordered.
  const char* names[] = {
      "m1-16g", "m4-pro-24g", "m1-max-32g", "m4-max-36g",
      "m5-pro-48g", "m1-max-64g", "m3-ultra-96g", "m4-max-128g",
  };
  std::uint64_t prev_ws = 0;
  for (const char* n : names) {
    const auto* p = find_simulated_mac_profile(n);
    assert(p != nullptr);
    assert(p->working_set_bytes > prev_ws);
    assert(p->working_set_bytes < p->total_ram_bytes);
    prev_ws = p->working_set_bytes;
  }
  assert(find_simulated_mac_profile("nonexistent") == nullptr);

  // Downward-only working-set cap: simulating 24G on a 64G Mac shrinks ws to 16 GiB,
  // while requesting 128G on a 24G Mac can never exceed hardware ws.
  assert(effective_working_set_bytes(48ULL * kGiB, 16384ULL) == 16ULL * kGiB);
  assert(effective_working_set_bytes(16ULL * kGiB, 98304ULL) == 16ULL * kGiB);
  assert(effective_working_set_bytes(48ULL * kGiB, 0ULL) == 48ULL * kGiB);

  // Issue #67 exact reproduction: M4 Pro 24 GB (ws = 16 GiB).
  {
    const auto m4_24g = from_profile("m4-pro-24g");
    assert(compute_residency_ceiling(m4_24g) == 16ULL * kGiB);

    // Case A: Muse-Glimmer alone (15.67 GiB = 16046 MiB + 256 MiB arena = 16302 MiB <= 16384 MiB) -> Metal 4.
    const auto alone = decide_universal_metal4(
        true, true, false, 16046ULL * kMiB, 256ULL * kMiB, m4_24g);
    assert(alone.use_metal4);
    assert(std::strcmp(alone.fallback_reason, "none") == 0);

    // Case B: Muse-Glimmer + DFlash2 (17.34 GiB > 16.00 GiB -> capped) -> clean Metal 3 fallback!
    const auto df2 = decide_universal_metal4(
        true, true, true, 16384ULL * kMiB, 256ULL * kMiB, m4_24g);
    assert(!df2.use_metal4);
    assert(std::strcmp(df2.fallback_reason, "working_set_cap") == 0);

    // Case C: Weights barely under ws (16200 MiB) + 256 MiB arena (16456 MiB > 16384 MiB) -> Metal 3.
    const auto tight = decide_universal_metal4(
        true, true, false, 16200ULL * kMiB, 256ULL * kMiB, m4_24g);
    assert(!tight.use_metal4);
    assert(std::strcmp(tight.fallback_reason, "working_set_transient_cap") == 0);

    // Case D: Qwen4-oQ2.5e + DFlash2 (12.8 GiB + 256 MiB) -> stays Metal 4 on 24 GB.
    const auto q25 = decide_universal_metal4(
        true, true, false, 12800ULL * kMiB, 256ULL * kMiB, m4_24g);
    assert(q25.use_metal4);

    // Case E: Explicit allow_over_ws restores legacy 21 GiB ceiling.
    auto over = m4_24g;
    over.allow_over_ws = true;
    assert(compute_residency_ceiling(over) == 21ULL * kGiB);

    // Issue #74 exact reproduction: M4 Pro 24 GB (ws = 17.76 GiB = 18186 MiB):
    // - Glimmer + DFlash2 weights = 17.231 GiB (17644 MiB), arena = 256 MiB, plus KV (256 MiB)
    //   + tail_arena (32 MiB) + DFlash2 ring (128 MiB) + taps (64 MiB) = 18380 MiB > 18186 MiB
    //   -> MUST cleanly fall back to Metal 3 (`working_set_transient_cap`) instead of overflowing!
    // - Glimmer no_dflash weights = 15.61 GiB (15985 MiB) + arena (256 MiB) + KV (256 MiB)
    //   = 16497 MiB <= 18186 MiB -> stays on direct-metal4!
    auto m4_24g_real = m4_24g;
    m4_24g_real.hw_working_set_bytes = 18186ULL * kMiB;
    const std::uint64_t df_extra =
        estimate_universal_runtime_residency_bytes(true, 128ULL * kMiB, 256ULL * kMiB);
    const auto glimmer_df = decide_universal_metal4(
        true, true, false, 17644ULL * kMiB, 256ULL * kMiB, m4_24g_real, df_extra);
    assert(!glimmer_df.use_metal4);
    assert(std::strcmp(glimmer_df.fallback_reason, "working_set_transient_cap") == 0);

    const std::uint64_t solo_extra =
        estimate_universal_runtime_residency_bytes(false, 0ULL, 256ULL * kMiB);
    const auto glimmer_solo = decide_universal_metal4(
        true, true, false, 15985ULL * kMiB, 256ULL * kMiB, m4_24g_real, solo_extra);
    assert(glimmer_solo.use_metal4);
    assert(std::strcmp(glimmer_solo.fallback_reason, "none") == 0);

    // Same Glimmer + DFlash2 on 36 GB+ Mac (ws = 27 GiB) keeps Metal 4.
    const auto m4_36g_df = decide_universal_metal4(
        true, true, false, 17644ULL * kMiB, 256ULL * kMiB, from_profile("m4-max-36g"), df_extra);
    assert(m4_36g_df.use_metal4);
  }

  // Mac 16 GB lossless BF16 KV threshold (`4 GiB` headroom): Qwen3-4B (2.3 GiB) on 16 GB Mac
  // (~11 GiB avail RAM) keeps lossless BF16 KV; sliding-window or tight RAM stays quantized.
  assert(compute_small_dense_bf16_ok(false, 2355ULL * kMiB, 11ULL * kGiB));
  assert(compute_small_dense_bf16_ok(false, 4900ULL * kMiB, 11ULL * kGiB));
  assert(!compute_small_dense_bf16_ok(false, 4900ULL * kMiB, 6ULL * kGiB));
  assert(!compute_small_dense_bf16_ok(true, 2355ULL * kMiB, 11ULL * kGiB));
  assert(!compute_small_dense_bf16_ok(false, 10ULL * kGiB, 48ULL * kGiB));

  // Simulate 24 GB cap ON a 64 GB M1 Max host (exact live-gate path).
  {
    auto sim_24g_on_64g = from_profile("m1-max-64g");
    sim_24g_on_64g.cap_working_set_mb = 16384ULL;
    assert(compute_residency_ceiling(sim_24g_on_64g) == 16ULL * kGiB);
    const auto df2 = decide_universal_metal4(
        true, true, true, 16000ULL * kMiB, 256ULL * kMiB, sim_24g_on_64g);
    assert(!df2.use_metal4);
    assert(std::strcmp(df2.fallback_reason, "working_set_cap") == 0);
  }

  // Red-team check: M5 Pro 48 GB (ws = 36 GiB, NAX=true) keeps +5% NAX slack (37.8 GiB).
  {
    const auto m5_48g = from_profile("m5-pro-48g");
    const std::uint64_t ceil_b = compute_residency_ceiling(m5_48g);
    assert(ceil_b == 36ULL * kGiB + (36ULL * kGiB) / 20ULL);
    // Still enforces strict 16 GiB cap on a tight 24 GB M5!
    auto m5_24g = m5_48g;
    m5_24g.total_ram_bytes = 24ULL * kGiB;
    m5_24g.hw_working_set_bytes = 16ULL * kGiB;
    assert(compute_residency_ceiling(m5_24g) == 16ULL * kGiB);
  }

  // M1 Max 32 GB (ws = 21.33 GiB) & M4 Max 36 GB (ws = 27 GiB) stay Metal 4 for target models.
  {
    const auto m1_32g = from_profile("m1-max-32g");
    assert(decide_universal_metal4(true, true, false, 19500ULL * kMiB, 256ULL * kMiB, m1_32g)
               .use_metal4);
    // Issue #44: Apple7 never auto-pins requestResidency.
    assert(!compute_allow_weight_pin(m1_32g, 12ULL * kGiB));

    const auto m4_36g = from_profile("m4-max-36g");
    assert(decide_universal_metal4(true, true, false, 24200ULL * kMiB, 256ULL * kMiB, m4_36g)
               .use_metal4);
    assert(compute_allow_weight_pin(m4_36g, 20ULL * kGiB));
    auto no_pin = m4_36g;
    no_pin.pin_override = -1;
    assert(!compute_allow_weight_pin(no_pin, 20ULL * kGiB));
  }

  // M3 Ultra 96 GB & M4 Max 128 GB align=16 vs constrained 24 GB align=8.
  assert(compute_min_nocopy_align(false, 16ULL * kGiB, 20ULL * kGiB) == 8u);
  assert(compute_min_nocopy_align(true, 17ULL * kGiB, 20ULL * kGiB) == 8u);
  assert(compute_min_nocopy_align(true, 17ULL * kGiB, 56ULL * kGiB) == 16u);

  // Issue #67 follow-up (M4 Pro 24 GB, Glimmer no_dflash = 14.93 GiB, avail_ram ~ 20 GiB,
  // ws = 17.76 GiB or wired_limit=18.50 GiB): MUST stay align=8 so 9.8 GiB of offset%16==8
  // shards are never copied into anonymous GPU slabs!
  const std::uint64_t glimmer_shards = 15288ULL * kMiB;  // ~14.93 GiB
  assert(compute_min_nocopy_align(true, glimmer_shards, 20ULL * kGiB, 18186ULL * kMiB) == 8u);
  assert(compute_min_nocopy_align(true, glimmer_shards, 20ULL * kGiB, 18944ULL * kMiB) == 8u);
  // 36 GB+ Mac (ws = 27 GiB, ram = 30 GiB): 14.93 GiB <= 80% of 27 GiB (21.6 GiB) -> align=16.
  assert(compute_min_nocopy_align(true, glimmer_shards, 30ULL * kGiB, 27ULL * kGiB) == 16u);

  // Slab fragmentation regression guard (#67 follow-up): simulating 150 x 52 MiB MLP weights
  // interleaved with 2 MiB scales must waste < 32 MiB total (vs > 4 GiB with a 64 MiB bump slab!).
  {
    auto align_page = [](std::size_t n) { return (n + 16383u) & ~std::size_t(16383u); };
    std::size_t payload = 0u, alloc_total = 0u, cur_used = 0u, cur_cap = 0u;
    for (int i = 0; i < 150; ++i) {
      for (std::size_t sz : {std::size_t(52ULL * kMiB), std::size_t(2ULL * kMiB)}) {
        payload += sz;
        if (should_use_dedicated_slab_buffer(sz)) {
          alloc_total += align_page(sz);
        } else {
          if (cur_used + sz > cur_cap) {
            cur_cap = std::max(kUnivSmallSlabBytes, align_page(sz));
            alloc_total += cur_cap;
            cur_used = 0u;
          }
          cur_used += sz;
        }
      }
    }
    const std::size_t waste = alloc_total - payload;
    assert(waste < 32ULL * kMiB);
  }
}

void test_residency_state_tsan_stress() {
  OxilResidencyState state(1000);
  std::mutex serial_mu;
  std::atomic<bool> has_sets{false};
  constexpr int kThreads = 8;
  constexpr int kIters = 15000;

  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      for (int i = 0; i < kIters; ++i) {
        const std::int64_t now = 1000LL + static_cast<std::int64_t>(i) * 1000LL;
        state.touch(now);
        if ((i + t) % 17 == 0) {
          std::lock_guard<std::mutex> lk(serial_mu);
          const bool want = ((i + t) % 34 == 0);
          state.on_arm_locked(now, 5000LL, want);
          has_sets.store(want, std::memory_order_relaxed);
        } else if ((i + t) % 23 == 0) {
          std::lock_guard<std::mutex> lk(serial_mu);
          const auto act = state.on_tick_locked(now + 10000LL, has_sets.load(std::memory_order_relaxed));
          if (act == OxilResidencyState::TickAction::ReleaseIdle) {
            has_sets.store(false, std::memory_order_relaxed);
          }
        } else if ((i + t) % 97 == 0) {
          std::lock_guard<std::mutex> lk(serial_mu);
          state.on_disarm_locked();
          has_sets.store(false, std::memory_order_relaxed);
        }
        (void)state.is_pinned();
        (void)state.needs_rearm();
      }
    });
  }
  for (auto& w : workers) w.join();

  {
    std::lock_guard<std::mutex> lk(serial_mu);
    state.on_disarm_locked();
  }
  assert(!state.is_pinned());
  assert(!state.needs_rearm());
  assert(state.arm_count() > 0);
}

void test_perf_counters_tsan_stress() {
  OxilPerfCounters counters;
  constexpr int kThreads = 8;
  constexpr int kIters = 20000;
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      for (int i = 0; i < kIters; ++i) {
        const std::uint64_t wait_ns = (10ULL + static_cast<std::uint64_t>(t)) * 1000000ULL;
        const double gpu_ms = 4.0;
        counters.record_cb(wait_ns, gpu_ms);
        if (i % 500 == 0) {
          const auto snap = counters.snapshot();
          assert(snap.cb_mean_wait_ms >= 0.0);
          assert(snap.cb_overhead_ms >= 0.0);
        }
      }
    });
  }
  for (auto& w : workers) w.join();

  const auto final_snap = counters.snapshot();
  assert(final_snap.cb_commits == static_cast<std::uint64_t>(kThreads) * kIters);
  assert(final_snap.cb_gpu_timed_commits == final_snap.cb_commits);
  // Mean wait across t=0..7 is 13.5 ms, GPU is 4.0 ms -> overhead ~ 9.5 ms.
  assert(std::abs(final_snap.cb_mean_wait_ms - 13.5) < 0.01);
  assert(std::abs(final_snap.cb_mean_gpu_ms - 4.0) < 0.01);
  assert(std::abs(final_snap.cb_overhead_ms - 9.5) < 0.01);
  assert(std::abs(final_snap.cb_max_wait_ms - 17.0) < 0.01);

  // Issue #73: Metal 4 commit feedback defaults to opt-in (`false`) unless explicitly enabled.
  OxilPerfCounters fb_check;
  assert(!fb_check.snapshot().m4_feedback_enabled);
  assert(fb_check.m4_feedback_override() == 0);
  fb_check.set_m4_feedback_override(1);
  assert(fb_check.snapshot().m4_feedback_enabled);
  assert(fb_check.m4_feedback_override() == 1);
  fb_check.set_m4_feedback_override(-1);
  assert(!fb_check.snapshot().m4_feedback_enabled);

  // Partial async GPU timing (<95% timed) must report 0.0 overhead instead of skewed prefill bias!
  OxilPerfCounters mixed;
  mixed.record_cb(10000ULL * 1000000ULL, 0.0);  // 10s prefill CB not yet timed
  for (int i = 0; i < 10; ++i) mixed.record_cb(20ULL * 1000000ULL, 19.5);
  assert(mixed.snapshot().cb_overhead_ms == 0.0);
  // Once async feedback completes for the prefill CB (100% aligned), true overhead appears (~0.5 ms)!
  mixed.record_gpu_ms(9999.5);
  const auto aligned = mixed.snapshot();
  assert(aligned.cb_commits == 11ULL && aligned.cb_gpu_timed_commits == 11ULL);
  assert(std::abs(aligned.cb_overhead_ms - 0.5) < 0.02);
}

void test_arena_alignment_and_overflow_math() {
  auto align256 = [](std::uint64_t n) -> std::uint64_t { return (n + 255ULL) & ~255ULL; };
  std::uint64_t cursor = 0;
  const std::uint64_t cap = 4096ULL;
  for (std::uint64_t req : {1ULL, 8ULL, 255ULL, 256ULL, 257ULL, 512ULL}) {
    const std::uint64_t step = align256(req);
    assert((cursor & 255ULL) == 0ULL);
    assert(step >= req && (step & 255ULL) == 0ULL);
    assert(cursor + step <= cap);
    cursor += step;
  }
  assert(cursor + align256(cap) > cap);
}

// Mirrors the immortal heap-allocated handle registry + slot teardown pattern used in
// oxil_mistral5_init.mm, oxil_mistral5_vision.mm, oxil_univ_init.mm, and oxil_cohere_asr.mm.
// Under ASan+UBSan and TSan this proves zero UAF, zero data race, and zero exception escape
// when slot_destroy / destroy race across threads during server shutdown.
void test_immortal_registry_shutdown_tsan_stress() {
  struct FakeEngine {
    std::mutex mu;
    std::unordered_map<std::uint32_t, std::vector<std::uint8_t>> slots;
    std::atomic<bool> drained{false};
    ~FakeEngine() { drained.store(true, std::memory_order_release); }
  };

  auto& reg_mu = *new std::mutex();
  auto& reg_map = *new std::unordered_map<std::uint64_t, std::shared_ptr<FakeEngine>>();
  std::atomic<std::uint64_t> next_id{1u};

  auto lookup = [&](std::uint64_t h) -> std::shared_ptr<FakeEngine> {
    std::lock_guard<std::mutex> lk(reg_mu);
    auto it = reg_map.find(h);
    return (it == reg_map.end()) ? nullptr : it->second;
  };
  auto slot_destroy_safe = [&](std::uint64_t h, std::uint32_t sid) noexcept {
    try {
      auto eng = lookup(h);
      if (!eng) return;
      std::lock_guard<std::mutex> elk(eng->mu);
      eng->slots.erase(sid);
    } catch (...) {
    }
  };
  auto engine_destroy_safe = [&](std::uint64_t h) noexcept {
    try {
      std::shared_ptr<FakeEngine> doomed;
      {
        std::lock_guard<std::mutex> lk(reg_mu);
        auto it = reg_map.find(h);
        if (it != reg_map.end()) {
          doomed = std::move(it->second);
          reg_map.erase(it);
        }
      }
      if (doomed) {
        std::lock_guard<std::mutex> elk(doomed->mu);
        doomed->slots.clear();
      }
    } catch (...) {
    }
  };

  constexpr int kThreads = 8;
  constexpr int kCycles = 1200;
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      for (int c = 0; c < kCycles; ++c) {
        const std::uint64_t h = next_id.fetch_add(1u, std::memory_order_relaxed);
        auto eng = std::make_shared<FakeEngine>();
        {
          std::lock_guard<std::mutex> elk(eng->mu);
          eng->slots.emplace(1u, std::vector<std::uint8_t>(64u, static_cast<std::uint8_t>(t)));
          eng->slots.emplace(2u, std::vector<std::uint8_t>(64u, static_cast<std::uint8_t>(c & 0xFF)));
        }
        {
          std::lock_guard<std::mutex> lk(reg_mu);
          reg_map.emplace(h, std::move(eng));
        }
        slot_destroy_safe(h, 1u);
        engine_destroy_safe(h);
        // Teardown after destroy (simulates late Drop ordering) must be a clean no-op.
        slot_destroy_safe(h, 2u);
        engine_destroy_safe(h);
      }
    });
  }
  for (auto& w : workers) w.join();

  {
    std::lock_guard<std::mutex> lk(reg_mu);
    assert(reg_map.empty());
  }
  // Free test-local allocations cleanly so LeakSanitizer stays spotless too.
  delete &reg_map;
  delete &reg_mu;
}

}  // namespace

int main() {
  test_simulated_mac_matrix();
  test_residency_state_tsan_stress();
  test_perf_counters_tsan_stress();
  test_arena_alignment_and_overflow_math();
  test_immortal_registry_shutdown_tsan_stress();
  std::printf("PASS: oxil-metal control-plane sanitizer suite (8 Mac profiles + TSan + shutdown registry)\n");
  return 0;
}
