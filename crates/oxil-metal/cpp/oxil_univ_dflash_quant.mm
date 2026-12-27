// On-the-fly parallel affine Q8 (default) / Q4 (opt-in via `OXIL_UNIV_DFLASH_BITS=4`) quantization
// of dense BF16/F16 Universal DFlash2 draft weights at load time (lossless under target
// verification: ~2.5-4.0 GB RAM saved and faster draft steps on official BF16 DFlash2 checkpoints).

#include "oxil_univ_runtime.hpp"
#include "oxil-metal/src/ffi_univ.rs.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <stdexcept>

namespace oxil::metal {

namespace {

inline std::uint16_t f32_to_bf16_q(float v) noexcept {
  std::uint32_t u = 0u;
  std::memcpy(&u, &v, 4u);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return static_cast<std::uint16_t>(u >> 16u);
}

inline float load_16_q(std::uint16_t raw, bool is_f16) noexcept {
  if (is_f16) {
    __fp16 h = 0;
    std::memcpy(&h, &raw, 2u);
    return static_cast<float>(h);
  }
  const std::uint32_t u = static_cast<std::uint32_t>(raw) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, 4u);
  return f;
}

std::uint32_t dflash_auto_quant_bits() noexcept {
  static const std::uint32_t kBits = []() -> std::uint32_t {
    const char* no = std::getenv("OXIL_UNIV_DFLASH_NO_QUANT");
    if (no != nullptr && (no[0] == '1' || no[0] == 't' || no[0] == 'T')) return 0u;
    const char* b = std::getenv("OXIL_UNIV_DFLASH_BITS");
    if (b != nullptr && b[0] == '4') return 4u;
    return 8u;
  }();
  return kBits;
}

}  // namespace

bool univ_dflash_auto_quant_enabled() noexcept {
  return dflash_auto_quant_bits() != 0u;
}

bool try_quantize_univ_dflash_linear(
    std::vector<UnivShardMap>& shards,
    id<MTLDevice> dev,
    const UnivLinearDesc& d,
    UnivGpuLinear& out) {
  const std::uint32_t bits = dflash_auto_quant_bits();
  if (bits == 0u || !d.present || d.bits != 0u) return false;
  if (d.rows == 0u || d.cols == 0u || (d.cols % 64u) != 0u || d.w_shard >= shards.size()) {
    return false;
  }
  // Only quantize large projection matrices (>= 2 MiB dense); tiny projections stay BF16.
  const std::uint64_t dense_bytes = std::uint64_t(d.rows) * std::uint64_t(d.cols) * 2ULL;
  if (dense_bytes < (2ULL << 20)) return false;

  UnivShardMap& sm = shards[d.w_shard];
  if (!sm.mmap_ptr || d.w_off > sm.mmap_len || dense_bytes > sm.mmap_len - d.w_off) {
    return false;
  }

  constexpr std::uint32_t kGs = 64u;
  const std::uint32_t rows = d.rows;
  const std::uint32_t cols = d.cols;
  const std::uint32_t ng = cols / kGs;
  const std::uint64_t row_w_bytes = (std::uint64_t(cols) * bits) / 8ULL;
  const std::uint64_t w_bytes = std::uint64_t(rows) * row_w_bytes;
  const std::uint64_t sb_bytes = std::uint64_t(rows) * std::uint64_t(ng) * 2ULL;
  const std::size_t off_s = static_cast<std::size_t>((w_bytes + 127ULL) & ~127ULL);
  const std::size_t off_b = static_cast<std::size_t>((off_s + sb_bytes + 127ULL) & ~127ULL);
  const std::size_t total = ((off_b + static_cast<std::size_t>(sb_bytes) + 16383u) & ~std::size_t(16383u));

  id<MTLBuffer> buf = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
  if (!buf) return false;

  const auto* src = reinterpret_cast<const std::uint16_t*>(
      static_cast<const char*>(sm.mmap_ptr) + d.w_off);
  auto* dst_w = static_cast<std::uint8_t*>(buf.contents);
  auto* dst_s = reinterpret_cast<std::uint16_t*>(dst_w + off_s);
  auto* dst_b = reinterpret_cast<std::uint16_t*>(dst_w + off_b);
  const bool src_f16 = d.is_f16;
  const int qmax = (bits == 4u) ? 15 : 255;
  const float qmax_f = static_cast<float>(qmax);

  dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
    const std::uint16_t* srow = src + r * std::size_t(cols);
    std::uint8_t* wrow = dst_w + r * static_cast<std::size_t>(row_w_bytes);
    std::uint16_t* sc_row = dst_s + r * std::size_t(ng);
    std::uint16_t* bi_row = dst_b + r * std::size_t(ng);
    float vals[kGs];
    for (std::uint32_t g = 0u; g < ng; ++g) {
      const std::uint32_t base = g * kGs;
      float lo = load_16_q(srow[base], src_f16);
      float hi = lo;
      vals[0] = lo;
      for (std::uint32_t i = 1u; i < kGs; ++i) {
        const float v = load_16_q(srow[base + i], src_f16);
        vals[i] = v;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      const float span = hi - lo;
      const float scale = (span > 0.0f) ? (span / qmax_f) : 0.0f;
      const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
      sc_row[g] = f32_to_bf16_q(scale);
      bi_row[g] = f32_to_bf16_q(lo);
      if (bits == 8u) {
        std::uint8_t* wp = wrow + std::size_t(g) * kGs;
        for (std::uint32_t i = 0u; i < kGs; ++i) {
          wp[i] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::rint((vals[i] - lo) * inv)), 0, 255));
        }
      } else {
        std::uint8_t* wp = wrow + std::size_t(g) * (kGs / 2u);
        for (std::uint32_t i = 0u; i < kGs; i += 2u) {
          const int q0 = std::clamp(static_cast<int>(std::rint((vals[i] - lo) * inv)), 0, 15);
          const int q1 = std::clamp(static_cast<int>(std::rint((vals[i + 1u] - lo) * inv)), 0, 15);
          wp[i >> 1u] = static_cast<std::uint8_t>(q0 | (q1 << 4u));
        }
      }
    }
  });

  OxilContext::instance().pin_weight_buffer(buf);
  sm.straddle_bufs.push_back(buf);
  out.present = true;
  out.rows = rows;
  out.cols = cols;
  out.bits = bits;
  out.gs = kGs;
  out.is_f16 = false;
  out.w = OxilArena::wrap(buf, 0u, w_bytes);
  out.s = OxilArena::wrap(buf, off_s, sb_bytes);
  out.b = OxilArena::wrap(buf, off_b, sb_bytes);
  return true;
}

}  // namespace oxil::metal
