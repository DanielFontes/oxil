#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"
#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>

namespace oxil::metal {

namespace {
// Diagnostic mode: replay the same prefix before verification. The final pass
// overwrites speculative KV and captures the only taps eligible for commit.
std::vector<float> reference_rows(UnivEngineImpl& eng, std::array<std::uint32_t, 16> tokens,
                                  unsigned m, bool branch) {
  auto& slot = eng.active_slot();
  const auto pos = slot.kv_pos;
  const auto vocab = eng.vocab_size;
  std::vector<float> rows(std::size_t(m) * vocab);
  struct Restore {
    UnivEngineImpl& eng;
    std::uint32_t pos;
    ~Restore() { eng.reference_forward = false; eng.active_slot().kv_pos = pos; }
  } restore{eng, pos};
  eng.reference_forward = true;
  eng.run_target_forward(tokens.data(), m, false, false, true, rows.data(), nullptr);
  if (branch) {
    std::vector<float> alt(rows.size());
    const auto& tree = eng.dflash.tree;
    for (unsigned i = 1; i < m; ++i) {
      const auto depth = (tree.depths[i / 8] >> (4 * (i % 8))) & 15u;
      if (depth == i) continue;
      slot.kv_pos = pos;
      auto chain = tokens;
      for (unsigned d = 1; d <= depth; ++d)
        chain[d] = tokens[(tree.paths[i] >> (4 * d)) & 15u];
      eng.run_target_forward(chain.data(), m, false, false, true, alt.data(), nullptr);
      std::copy_n(alt.data() + depth * vocab, vocab, rows.data() + i * vocab);
    }
  }
  return rows;
}

void check_rows(const std::vector<float>& ref, const float* actual, unsigned vocab,
                const rust::Vec<std::uint32_t>& greedy) {
  for (std::size_t off = 0; off < ref.size(); off += vocab) {
    const auto* p = ref.data() + off;
    const auto* q = actual + off;
    const auto a = std::max_element(p, p + vocab) - p;
    const auto b = std::max_element(q, q + vocab) - q;
    if (a != b || (!greedy.empty() && greedy[off / vocab] != std::uint32_t(a)))
      throw std::runtime_error("Glimmer verification: greedy drift");
    double sp = 0, sq = 0, delta = 0;
    for (unsigned i = 0; i < vocab; ++i) {
      const float x = p[i] - p[a], y = q[i] - q[b];
      const double weight = std::exp(double(x));
      sp += weight;
      sq += std::exp(double(y));
      delta += weight * (x - y);
    }
    const double kl = delta / sp + std::log(sq / sp);
    if (!std::isfinite(kl) || std::abs(kl) > 1e-6)
      throw std::runtime_error("Glimmer verification: FP32 logit KL drift");
  }
}
}  // namespace

// Keep a superset of Rust's max - 18*T filter. Overflow falls back to the
// original dense rows. Never truncate at top-k on GPU (ties and penalties).
id<MTLComputePipelineState> get_univ_candidates() {
  static_assert(kCandidateStride == 1024);
  static const char* src = R"(
#include <metal_stdlib>
using namespace metal;
kernel void univ_candidates(device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]], constant uint& vocab [[buffer(2)]],
    constant float& temp [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float maxima[8];
  threadgroup atomic_uint count;
  if (!tid) atomic_store_explicit(&count, 0u, memory_order_relaxed);
  logits += row * vocab;
  ids += row * 1024u;
  float mx = -1e30f;
  for (uint i = tid; i < vocab; i += 256u) mx = max(mx, logits[i]);
  mx = simd_max(mx);
  if (!lane) maxima[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = simd_max(maxima[lane & 7u]);
  const float cutoff = mx - 19.0f * temp - abs(mx) * 1e-6f;
  for (uint i = tid; i < vocab; i += 256u) {
    if (logits[i] >= cutoff) {
      uint n = atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed);
      if (n < 1023u) ids[n + 1u] = i;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!tid) ids[0] = atomic_load_explicit(&count, memory_order_relaxed);
}
)";
  static auto pso = OxilContext::instance().get_pipeline("univ_candidates", src, "univ_candidates", 31u);
  return pso;
}

UnivVerification oxil_metal_univ_verify(std::uint64_t handle, rust::Slice<const std::uint32_t> draft,
    rust::Slice<float> logits, bool tree, float sparse_temp) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  if (!eng.dflash.enabled || draft.size() < 2 || draft.size() > 16)
    throw std::invalid_argument("invalid verification block");
  const auto m = static_cast<std::uint32_t>(draft.size());
  const bool dense = !logits.empty();
  if (dense && logits.size() < draft.size() * eng.vocab_size)
    throw std::invalid_argument("verification logits too small");
  struct Rollback {
    UnivEngineImpl& eng;
    std::uint32_t pos;
    int exceptions = std::uncaught_exceptions();
    ~Rollback() {
      if (std::uncaught_exceptions() > exceptions) {
        eng.active_slot().kv_pos = pos;
        eng.dflash.last_tap_tokens = 0;
        eng.dflash.tree.size = 0;
      }
    }
  } rollback{eng, eng.active_slot().kv_pos};
  UnivVerification result{};
  std::array<std::uint32_t, 16> tokens{};
  std::copy(draft.begin(), draft.end(), tokens.begin());
  auto& plan = eng.dflash.tree;
  std::int8_t parents[16]{-1};
  const bool branch = tree && m == plan.size && plan.slot == eng.active_slot_id &&
                      plan.position == eng.active_slot().kv_pos && plan.tokens[0] == tokens[0];
  if (branch) {
    for (unsigned i = 0; i < m; ++i) {
      tokens[i] = result.nodes[i] = plan.tokens[i];
      result.parents[i] = plan.parents[i];
      if (i) parents[i] = static_cast<std::int8_t>(plan.parents[i]);
      result.tree_depth = std::max(result.tree_depth, (plan.depths[i / 8] >> (4 * (i % 8))) & 15u);
    }
  }
  const bool sparse = dense && eng.vocab_size >= kCandidateStride &&
                      std::isfinite(sparse_temp) && sparse_temp > 1e-5f &&
                      m * kCandidateStride * 4ULL <= eng.arena->shared_capacity();
  static const bool check = [] {
    const auto* flag = std::getenv("OXIL_UNIV_DFLASH_CHECK");
    return flag && std::strcmp(flag, "1") == 0;
  }();
  std::vector<float> reference, observed;
  if (check) {
    reference = reference_rows(eng, tokens, m, branch);
    if (!dense) {
      const auto pos = eng.active_slot().kv_pos;
      observed.resize(reference.size());
      eng.run_target_forward(tokens.data(), m, false, false, true, observed.data(), nullptr,
                             false, branch ? parents : nullptr);
      eng.active_slot().kv_pos = pos;
    }
  }
  if (!dense) for (unsigned i = 0; i < m; ++i) result.argmax.push_back(0);
  eng.run_target_forward(tokens.data(), m, true, false, dense,
      dense && !sparse ? logits.data() : nullptr, dense ? nullptr : result.argmax.data(),
       false, branch ? parents : nullptr, nullptr, nullptr, sparse ? sparse_temp : 0.0f);
  const auto* src = static_cast<const float*>(eng.logits_f32_buf.contents);
  if (check) check_rows(reference, dense ? src : observed.data(), eng.vocab_size, result.argmax);
  if (!sparse) return result;

  auto* rows = static_cast<std::uint32_t*>(eng.arena->shared_ptr(0));
  for (unsigned r = 0; r < m; ++r) {
    const auto count = rows[r * kCandidateStride];
    if (!count || count >= kCandidateStride) {
      std::memcpy(logits.data(), src, draft.size() * eng.vocab_size * sizeof(float));
      return result;
    }
    result.offsets[r + 1] = result.offsets[r] + count;
  }
  result.ids.reserve(result.offsets[m]);
  for (unsigned r = 0; r < m; ++r) {
    auto* row = rows + r * kCandidateStride;
    std::sort(row + 1, row + 1 + row[0]); // preserve vocabulary order for tied logits
    if (row[row[0]] >= eng.vocab_size)
      throw std::runtime_error("Glimmer verification: invalid sampling candidate");
    if (check) {
      const auto* values = src + std::size_t(r) * eng.vocab_size;
      const float cutoff = *std::max_element(values, values + eng.vocab_size) - 18.0f * sparse_temp;
      for (unsigned i = 0; i < eng.vocab_size; ++i)
        if (values[i] >= cutoff && !std::binary_search(row + 1, row + 1 + row[0], i))
          throw std::runtime_error("Glimmer verification: missing sampling candidate");
    }
    for (unsigned j = 1; j <= row[0]; ++j) {
      logits[result.ids.size()] = src[std::size_t(r) * eng.vocab_size + row[j]];
      result.ids.push_back(row[j]);
    }
  }
  return result;
}

}  // namespace oxil::metal
