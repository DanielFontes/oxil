#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace oxil::metal {

UnivSessionSlot& UnivEngineImpl::active_slot() {
  return require_slot(active_slot_id);
}

UnivSessionSlot& UnivEngineImpl::require_slot(std::uint32_t slot_id) {
  auto it = slots.find(slot_id);
  if (it == slots.end() || !it->second) {
    throw std::runtime_error("oxil-metal univ: unknown session slot_id");
  }
  return *it->second;
}

std::unique_ptr<UnivSessionSlot> UnivEngineImpl::alloc_slot(
    std::uint32_t slot_id, std::uint32_t initial_kv_cap, bool with_dflash) {
  auto sl = std::make_unique<UnivSessionSlot>();
  sl->slot_id = slot_id;
  sl->kv_caches.resize(num_layers);
  sl->kv_pos = 0u;
  const std::uint32_t cap = std::clamp<std::uint32_t>(initial_kv_cap, 256u, 1048576u);
  ensure_slot_kv_capacity(*sl, cap);
  if (with_dflash && dflash.enabled) {
    ensure_slot_dflash_ring(*sl);
  }
  return sl;
}

inline std::uint32_t next_full_kv_cap(std::uint32_t req) {
  if (req <= 256u) return 256u;
  if (req <= 4096u) {
    std::uint32_t cap = 256u;
    while (cap < req) cap <<= 1u;
    return cap;
  }
  if (req <= 32768u) return (req + 2047u) & ~2047u;
  if (req <= 131072u) return (req + 4095u) & ~4095u;
  return (req + 16383u) & ~16383u;
}

void UnivEngineImpl::ensure_slot_kv_capacity(UnivSessionSlot& sl, std::uint32_t needed_pos) {
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::size_t n_blks = head_dim >> 5u;
  const std::size_t kv_head_bytes =
      (kv_mode == 0u) ? (std::size_t(head_dim) * 2u) : ((head_dim >> 1u) + n_blks * 2u);
  bool any_grow = false;
  for (std::uint32_t li = 0u; li < num_layers; ++li) {
    const auto& kv = sl.kv_caches[li];
    const auto& ly = layers[li];
    const std::uint32_t req = ly.is_sliding ? (ly.sliding_window + sliding_slack) : needed_pos;
    if (kv.cap < req || kv.k_buf == nil) { any_grow = true; break; }
  }
  if (!any_grow) return;
  // Drop strong residency references BEFORE growing layers so each layer's old KV buffer is
  // released immediately on swap instead of pinning 2.0x KV RAM simultaneously across all layers!
  res_cache.clear();
  for (std::uint32_t li = 0u; li < num_layers; ++li) {
    auto& kv = sl.kv_caches[li];
    const auto& ly = layers[li];
    const std::uint32_t req = ly.is_sliding ? (ly.sliding_window + sliding_slack) : needed_pos;
    if (kv.cap >= req && kv.k_buf != nil) continue;
    std::uint32_t new_cap = 0u;
    if (ly.is_sliding) {
      new_cap = 1024u;
      while (new_cap < req) new_cap <<= 1u;
    } else {
      new_cap = next_full_kv_cap(req);
    }
    const std::size_t new_bytes = std::size_t(num_kv_heads) * std::size_t(new_cap) * kv_head_bytes;
    id<MTLBuffer> nk = [dev newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> nv = [dev newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
    if (!nk || !nv) throw std::runtime_error("oxil-metal univ: KV cache allocation failed");
    if (kv.k_buf != nil && kv.cap > 0u && !ly.is_sliding && sl.kv_pos > 0u) {
      const std::size_t old_stride = std::size_t(kv.cap) * kv_head_bytes;
      const std::size_t new_stride = std::size_t(new_cap) * kv_head_bytes;
      const std::size_t copy_bytes = std::size_t(std::min(kv.cap, sl.kv_pos)) * kv_head_bytes;
      for (std::uint32_t h = 0u; h < num_kv_heads; ++h) {
        std::memcpy(
            static_cast<char*>(nk.contents) + h * new_stride,
            static_cast<const char*>(kv.k_buf.contents) + h * old_stride,
            copy_bytes);
        std::memcpy(
            static_cast<char*>(nv.contents) + h * new_stride,
            static_cast<const char*>(kv.v_buf.contents) + h * old_stride,
            copy_bytes);
      }
    }
    kv.k_buf = nk;
    kv.v_buf = nv;
    kv.cap = new_cap;
    kv.is_sliding = ly.is_sliding;
  }
}

void UnivEngineImpl::ensure_slot_dflash_ring(UnivSessionSlot& sl) {
  if (!dflash.enabled || sl.has_df_ring) return;
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::size_t ring_bytes =
      std::size_t(dflash.n_kv) * std::size_t(dflash.max_ctx) * std::size_t(dflash.head_dim) * 2u;
  sl.df_ring_k.resize(dflash.num_layers);
  sl.df_ring_v.resize(dflash.num_layers);
  for (std::uint32_t li = 0u; li < dflash.num_layers; ++li) {
    sl.df_ring_k[li] = [dev newBufferWithLength:ring_bytes options:MTLResourceStorageModePrivate];
    sl.df_ring_v[li] = [dev newBufferWithLength:ring_bytes options:MTLResourceStorageModePrivate];
    if (!sl.df_ring_k[li] || !sl.df_ring_v[li]) {
      throw std::runtime_error("oxil-metal univ: slot DFlash2 ring allocation failed");
    }
  }
  sl.has_df_ring = true;
  sl.df_ctx_len = 0u;
  sl.df_write_head = 0u;
  sl.df_ctx_pos = 0;
  res_cache.clear();
}

void UnivEngineImpl::reset_slot_locked(UnivSessionSlot& sl, bool shrink_kv) {
  sl.kv_pos = 0u;
  sl.df_ctx_len = 0u;
  sl.df_write_head = 0u;
  sl.df_ctx_pos = 0;
  if (sl.slot_id == active_slot_id) {
    dflash.last_tap_tokens = 0u;
    dflash.tree.size = 0u;
  }
  if (!shrink_kv) return;
  constexpr std::uint32_t kBaseCap = 1024u;
  const std::size_t n_blks = head_dim >> 5u;
  const std::size_t kv_head_bytes =
      (kv_mode == 0u) ? (std::size_t(head_dim) * 2u) : ((head_dim >> 1u) + n_blks * 2u);
  bool shrunk = false;
  id<MTLDevice> dev = OxilContext::instance().device();
  for (std::uint32_t li = 0u; li < num_layers; ++li) {
    auto& kv = sl.kv_caches[li];
    if (layers[li].is_sliding || kv.cap <= kBaseCap) continue;
    const std::size_t bytes = std::size_t(num_kv_heads) * std::size_t(kBaseCap) * kv_head_bytes;
    id<MTLBuffer> nk = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> nv = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!nk || !nv) continue;
    kv.k_buf = nk;
    kv.v_buf = nv;
    kv.cap = kBaseCap;
    shrunk = true;
  }
  if (shrunk) res_cache.clear();
}

void UnivEngineImpl::truncate_slot_locked(UnivSessionSlot& sl, std::uint32_t keep_pos) {
  if (keep_pos >= sl.kv_pos) return;
  const std::uint32_t dropped = sl.kv_pos - keep_pos;
  if (has_sliding_layers) {
    for (std::uint32_t li = 0u; li < num_layers; ++li) {
      const auto& ly = layers[li];
      if (!ly.is_sliding) continue;
      const std::uint32_t cap = sl.kv_caches[li].cap;
      if (sl.kv_pos > cap && dropped > (cap - ly.sliding_window)) {
        reset_slot_locked(sl, false);
        return;
      }
    }
  }
  sl.kv_pos = keep_pos;
  if (sl.slot_id == active_slot_id) {
    dflash.last_tap_tokens = 0u;
    dflash.tree.size = 0u;
  }
  if (dflash.enabled && sl.has_df_ring && sl.df_ctx_len > 0u) {
    const std::int32_t kp_i = static_cast<std::int32_t>(keep_pos);
    if (sl.df_ctx_pos > kp_i) {
      const std::uint32_t df_drop = static_cast<std::uint32_t>(sl.df_ctx_pos - kp_i);
      if (df_drop <= sl.df_ctx_len) {
        sl.df_ctx_len -= df_drop;
        sl.df_write_head =
            (sl.df_write_head + dflash.max_ctx - (df_drop % dflash.max_ctx)) % dflash.max_ctx;
        sl.df_ctx_pos = kp_i;
      } else {
        sl.df_ctx_len = 0u;
        sl.df_write_head = 0u;
        sl.df_ctx_pos = 0;
      }
    }
  }
}

std::uint64_t UnivEngineImpl::slot_mem_bytes_locked(const UnivSessionSlot& sl) const {
  std::uint64_t tot = 0u;
  for (const auto& kv : sl.kv_caches) {
    if (kv.k_buf) tot += kv.k_buf.length;
    if (kv.v_buf) tot += kv.v_buf.length;
  }
  if (sl.has_df_ring) {
    for (id<MTLBuffer> b : sl.df_ring_k) {
      if (b) tot += b.length;
    }
    for (id<MTLBuffer> b : sl.df_ring_v) {
      if (b) tot += b.length;
    }
  }
  return tot;
}

std::uint64_t UnivEngineImpl::total_kv_bytes_locked() const {
  std::uint64_t tot = 0u;
  for (const auto& entry : slots) {
    if (entry.second) tot += slot_mem_bytes_locked(*entry.second);
  }
  return tot;
}

void UnivEngineImpl::attach_residency(bool include_dflash) {
  UnivSessionSlot* sl_ptr = &active_slot();
  attach_residency_slots(&sl_ptr, 1u, include_dflash);
}

void UnivEngineImpl::attach_residency_slots(
    UnivSessionSlot* const* bslots, std::uint32_t count, bool include_dflash) {
  std::vector<id<MTLBuffer>> eng_bufs;
  eng_bufs.reserve(24u);
  eng_bufs.push_back(arena->private_buf());
  eng_bufs.push_back(arena->shared_buf());
  stream->collect_internal_buffers(eng_bufs);
  if (tok_ids_buf) eng_bufs.push_back(tok_ids_buf);
  if (logits_bf16_buf) eng_bufs.push_back(logits_bf16_buf);
  if (logits_f32_buf) eng_bufs.push_back(logits_f32_buf);
  if (attn_partial_out) eng_bufs.push_back(attn_partial_out);
  if (attn_partial_m) eng_bufs.push_back(attn_partial_m);
  if (attn_partial_l) eng_bufs.push_back(attn_partial_l);
  if (dflash.enabled && dflash.tap_buf) eng_bufs.push_back(dflash.tap_buf);

  std::vector<std::uint64_t> sids(count);
  std::vector<std::vector<id<MTLBuffer>>> per_stream(count);
  for (std::uint32_t r = 0u; r < count; ++r) {
    const auto& sl = *bslots[r];
    sids[r] = sl.slot_id;
    auto& sb = per_stream[r];
    sb.reserve(
        sl.kv_caches.size() * 2u +
        (include_dflash && sl.has_df_ring ? sl.df_ring_k.size() * 2u : 0u));
    for (const auto& kv : sl.kv_caches) {
      if (kv.k_buf) sb.push_back(kv.k_buf);
      if (kv.v_buf) sb.push_back(kv.v_buf);
    }
    if (include_dflash && sl.has_df_ring) {
      for (id<MTLBuffer> b : sl.df_ring_k) {
        if (b) sb.push_back(b);
      }
      for (id<MTLBuffer> b : sl.df_ring_v) {
        if (b) sb.push_back(b);
      }
    }
  }
  std::vector<id<MTLBuffer>> step_bufs;
  res_cache.attach(*stream, nullptr, eng_bufs, sids.data(), per_stream, step_bufs, "oxil.univ");
}

std::uint32_t oxil_metal_univ_slot_create(
    std::uint64_t handle, std::uint32_t initial_kv_cap, bool with_dflash) {
  @autoreleasepool {
    auto& eng = require_univ_engine(handle);
    std::lock_guard<std::mutex> lk(eng.mu);
    const std::uint32_t id = eng.next_slot_id++;
    auto sl = eng.alloc_slot(id, initial_kv_cap, with_dflash);
    eng.slots.emplace(id, std::move(sl));
    return id;
  }
}

void oxil_metal_univ_slot_destroy(std::uint64_t handle, std::uint32_t slot_id) {
  @autoreleasepool {
    auto& eng = require_univ_engine(handle);
    std::lock_guard<std::mutex> lk(eng.mu);
    if (slot_id == 0u) {
      throw std::runtime_error("oxil-metal univ: cannot destroy default slot 0");
    }
    auto it = eng.slots.find(slot_id);
    if (it == eng.slots.end()) return;
    if (eng.active_slot_id == slot_id) {
      eng.active_slot_id = 0u;
      eng.dflash.last_tap_tokens = 0u;
      eng.dflash.tree.size = 0u;
    }
    // Drop residency strong refs before erasing buffers so unified RAM is reclaimed immediately.
    eng.res_cache.clear();
    eng.slots.erase(it);
  }
}

void oxil_metal_univ_slot_bind(std::uint64_t handle, std::uint32_t slot_id) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  (void)eng.require_slot(slot_id);
  if (eng.active_slot_id != slot_id) {
    eng.active_slot_id = slot_id;
    eng.dflash.last_tap_tokens = 0u;
    eng.dflash.tree.size = 0u;
  }
}

std::uint32_t oxil_metal_univ_slot_active(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  return eng.active_slot_id;
}

std::uint32_t oxil_metal_univ_slot_kv_pos(std::uint64_t handle, std::uint32_t slot_id) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  return eng.require_slot(slot_id).kv_pos;
}

std::uint64_t oxil_metal_univ_slot_mem_bytes(std::uint64_t handle, std::uint32_t slot_id) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  return eng.slot_mem_bytes_locked(eng.require_slot(slot_id));
}

void oxil_metal_univ_slot_reset(std::uint64_t handle, std::uint32_t slot_id) {
  @autoreleasepool {
    auto& eng = require_univ_engine(handle);
    std::lock_guard<std::mutex> lk(eng.mu);
    eng.reset_slot_locked(eng.require_slot(slot_id), true);
  }
}

void oxil_metal_univ_slot_truncate(
    std::uint64_t handle, std::uint32_t slot_id, std::uint32_t keep_pos) {
  auto& eng = require_univ_engine(handle);
  std::lock_guard<std::mutex> lk(eng.mu);
  eng.truncate_slot_locked(eng.require_slot(slot_id), keep_pos);
}

void oxil_metal_univ_slot_reserve_kv(
    std::uint64_t handle, std::uint32_t slot_id, std::uint32_t min_cap) {
  @autoreleasepool {
    auto& eng = require_univ_engine(handle);
    std::lock_guard<std::mutex> lk(eng.mu);
    eng.ensure_slot_kv_capacity(eng.require_slot(slot_id), min_cap);
  }
}

bool oxil_metal_univ_slot_clone_prefix(
    std::uint64_t handle,
    std::uint32_t src_slot,
    std::uint32_t dst_slot,
    std::uint32_t prefix_tokens) {
  @autoreleasepool {
    auto& eng = require_univ_engine(handle);
    std::lock_guard<std::mutex> lk(eng.mu);
    if (src_slot == dst_slot) {
      throw std::runtime_error("oxil-metal univ: slot_clone_prefix requires distinct src and dst");
    }
    auto& src = eng.require_slot(src_slot);
    auto& dst = eng.require_slot(dst_slot);
    if (prefix_tokens > src.kv_pos) return false;
    // Sliding-window safety guard: reject clone cleanly if ring wraparound overwrote needed history.
    if (eng.has_sliding_layers) {
      const std::uint32_t dropped = src.kv_pos - prefix_tokens;
      for (std::uint32_t li = 0u; li < eng.num_layers; ++li) {
        const auto& ly = eng.layers[li];
        if (!ly.is_sliding) continue;
        const std::uint32_t cap = src.kv_caches[li].cap;
        if (src.kv_pos > cap && dropped > (cap - ly.sliding_window)) {
          return false;
        }
      }
    }

    eng.ensure_slot_kv_capacity(dst, std::max<std::uint32_t>(prefix_tokens + 64u, 256u));
    const std::size_t n_blks = eng.head_dim >> 5u;
    const std::size_t kv_head_bytes =
        (eng.kv_mode == 0u) ? (std::size_t(eng.head_dim) * 2u) : ((eng.head_dim >> 1u) + n_blks * 2u);

    if (prefix_tokens > 0u) {
      for (std::uint32_t li = 0u; li < eng.num_layers; ++li) {
        const auto& skv = src.kv_caches[li];
        auto& dkv = dst.kv_caches[li];
        if (eng.layers[li].is_sliding) {
          const std::size_t len = std::min<std::size_t>(skv.k_buf.length, dkv.k_buf.length);
          std::memcpy(dkv.k_buf.contents, skv.k_buf.contents, len);
          std::memcpy(dkv.v_buf.contents, skv.v_buf.contents, len);
        } else {
          const std::size_t s_stride = std::size_t(skv.cap) * kv_head_bytes;
          const std::size_t d_stride = std::size_t(dkv.cap) * kv_head_bytes;
          const std::size_t copy_b = std::size_t(prefix_tokens) * kv_head_bytes;
          for (std::uint32_t h = 0u; h < eng.num_kv_heads; ++h) {
            std::memcpy(
                static_cast<char*>(dkv.k_buf.contents) + h * d_stride,
                static_cast<const char*>(skv.k_buf.contents) + h * s_stride,
                copy_b);
            std::memcpy(
                static_cast<char*>(dkv.v_buf.contents) + h * d_stride,
                static_cast<const char*>(skv.v_buf.contents) + h * s_stride,
                copy_b);
          }
        }
      }
    }
    dst.kv_pos = prefix_tokens;
    dst.df_ctx_len = 0u;
    dst.df_write_head = 0u;
    dst.df_ctx_pos = 0;
    if (dst_slot == eng.active_slot_id) {
      eng.dflash.last_tap_tokens = 0u;
      eng.dflash.tree.size = 0u;
    }
    return true;
  }
}

}  // namespace oxil::metal
