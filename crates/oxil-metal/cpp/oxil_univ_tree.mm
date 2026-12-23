#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"
#include "shaders/univ_tree.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace oxil::metal {
namespace {
constexpr unsigned tree_offset = 20480; // after selector IDs, unary scores and pair scores
constexpr unsigned tree_bytes = 82 * sizeof(unsigned);
static_assert(offsetof(UnivTree, size) == tree_bytes);

unsigned min_chain(unsigned width) {
  const char* raw = std::getenv("OXIL_UNIV_TREE_MIN_CHAIN");
  if (raw) {
    unsigned n = 0;
    const auto* end = raw + std::strlen(raw);
    const auto parsed = std::from_chars(raw, end, n);
    if (parsed.ec == std::errc{} && parsed.ptr == end && n > 0 && n < 16)
      return std::min(n, width - 1u);
  }
  return width * 2u / 3u;
}

bool eligible(const UnivEngineImpl& eng, unsigned width) {
  static const bool enabled = [] {
    const char* flag = std::getenv("OXIL_UNIV_DFLASH_TREE");
    return flag && std::strcmp(flag, "1") == 0;
  }();
  return enabled && width >= 4 && width <= 16 && eng.head_dim == 128 &&
         eng.num_heads == 16 * eng.num_kv_heads && min_chain(width) < width - 1 &&
         eng.arena->shared_capacity() >= tree_offset + tree_bytes &&
         std::all_of(eng.layers.begin(), eng.layers.end(), [width](const auto& layer) {
           return !layer.is_sliding || layer.sliding_window >= width;
         });
}
}  // namespace

void encode_univ_tree(UnivEngineImpl& eng, unsigned anchor, unsigned width) {
  if (!eligible(eng, width)) return;
  static auto pso = OxilContext::instance().get_pipeline(
      "univ_tree_build", kUnivTreeSource, "univ_tree_build", 31u);
  const unsigned p[] = {width, min_chain(width), anchor, eng.vocab_size};
  auto& stream = *eng.stream;
  stream.barrier();
  stream.set_pipeline(pso);
  stream.set_buffer(eng.arena->shared_ref(0, 1024), 0);
  stream.set_buffer(eng.arena->shared_ref(1024, 1024), 1);
  stream.set_buffer(eng.arena->shared_ref(2048, 16384), 2);
  stream.set_buffer(eng.arena->shared_ref(tree_offset, tree_bytes), 3);
  stream.set_bytes(p, sizeof(p), 4);
  stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
}

void read_univ_tree(UnivEngineImpl& eng, unsigned anchor, unsigned width) {
  if (!eligible(eng, width)) return;
  const auto* rows = static_cast<const unsigned*>(eng.arena->shared_ptr(tree_offset));
  if (rows[0] != anchor || (eng.hidden_size * eng.dflash.target_layer_ids.size()) % 2) return;
  UnivTree tree{};
  std::memcpy(&tree, rows, tree_bytes);
  tree.size = width;
  tree.slot = eng.active_slot_id;
  tree.position = eng.active_slot().kv_pos;
  for (unsigned i = 1; i < width; ++i) {
    const unsigned parent = tree.parents[i];
    if (parent >= i || rows[i] >= eng.vocab_size) return;
    for (unsigned j = 1; j < i; ++j)
      if (tree.parents[j] == parent && tree.tokens[j] == rows[i]) return;
    const auto depth = (tree.depths[i / 8] >> (4 * (i % 8))) & 15u;
    if (tree.ancestors[i] != (tree.ancestors[parent] | (1u << i)) ||
        depth != unsigned(__builtin_popcount(tree.ancestors[parent])) ||
        tree.paths[i] != (tree.paths[parent] | (std::uint64_t(i) << (4 * depth)))) return;
  }
  eng.dflash.tree = tree;
}

void oxil_metal_univ_select_leaf(std::uint64_t handle, unsigned leaf) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  auto& tree = eng.dflash.tree;
  if (leaf >= tree.size || tree.slot != eng.active_slot_id ||
      eng.dflash.last_tap_tokens != tree.size || eng.active_slot().kv_pos != tree.position + tree.size)
    throw std::runtime_error("invalid DFlash tree selection");
  tree.selected = leaf;
}

void compact_univ_tree(UnivEngineImpl& eng, unsigned count) {
  auto& tree = eng.dflash.tree;
  if (!tree.size) return;
  const auto leaf = tree.selected;
  const auto depth = (tree.depths[leaf / 8] >> (4 * (leaf % 8))) & 15u;
  if (tree.slot != eng.active_slot_id || tree.position != unsigned(eng.dflash.last_tap_start_pos) ||
      depth + 1 != count || eng.dflash.last_tap_tokens != tree.size)
    throw std::runtime_error("DFlash commit does not match verified path");
  tree.size = 0;
  if (leaf == depth) return; // already contiguous
  const auto path = tree.paths[leaf];
  auto& stream = *eng.stream;
  static auto kv_pso = OxilContext::instance().get_pipeline(
      "univ_tree_compact", kUnivTreeSource, "univ_tree_compact", 31u);
  static auto tap_pso = OxilContext::instance().get_pipeline(
      "univ_tree_taps", kUnivTreeSource, "univ_tree_taps", 31u);
  const unsigned words = eng.kv_mode ? 18u : 64u; // D=128: 72 bytes TQ4 or 256 BF16
  stream.set_pipeline(kv_pso);
  stream.set_bytes(&path, sizeof(path), 3);
  for (const auto& kv : eng.active_slot().kv_caches) {
    const unsigned p[] = {words, kv.cap, tree.position, count};
    stream.set_buffer(OxilArena::wrap(kv.k_buf, 0, kv.k_buf.length), 0);
    stream.set_buffer(OxilArena::wrap(kv.v_buf, 0, kv.v_buf.length), 1);
    stream.set_bytes(p, sizeof(p), 2);
    stream.dispatch(MTLSizeMake(1, eng.num_kv_heads, 1), MTLSizeMake(64, 1, 1));
  }
  const auto taps = eng.dflash.tap_buf;
  const unsigned p[] = {unsigned(eng.dflash.target_layer_ids.size() * eng.hidden_size / 2), count};
  stream.set_pipeline(tap_pso);
  stream.set_buffer(OxilArena::wrap(taps, 0, taps.length), 0);
  stream.set_bytes(p, sizeof(p), 1);
  stream.set_bytes(&path, sizeof(path), 2);
  stream.dispatch(MTLSizeMake((p[0] + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
}
}  // namespace oxil::metal
