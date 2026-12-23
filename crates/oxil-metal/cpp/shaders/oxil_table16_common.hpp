#pragma once
#include <cstddef>
#include <cstdint>

namespace oxil::metal {

// Single source of truth for Apple9 `simdgroup_bfloat8x8` lane bijection and `Table16` layout.
// 32-K x 8-M block = 256 bfloats = 512 B (16 B/lane = 1 `uint4`); 64-K (`q in 0..7`) = 512 slots.
inline constexpr std::uint32_t oxil_a9_lane_row(std::uint32_t lane) noexcept {
  return ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
}
inline constexpr std::uint32_t oxil_a9_lane_col0(std::uint32_t lane) noexcept {
  return ((lane >> 1u) & 4u) | ((lane & 1u) << 1u);
}
inline constexpr std::uint32_t oxil_t16_lane(
    std::uint32_t kp, std::uint32_t f, std::uint32_t m) noexcept {
  return ((kp & 2u) << 3u) | ((m & 4u) << 1u) | ((kp & 1u) << 2u) | ((f & 1u) << 1u) | ((m >> 1u) & 1u);
}
inline constexpr std::uint32_t oxil_t16_offset(
    std::uint32_t q, std::uint32_t kp, std::uint32_t f, std::uint32_t m) noexcept {
  return ((q >> 2u) << 8u) | (oxil_t16_lane(kp, f, m) << 3u) | ((q & 3u) << 1u) | (m & 1u);
}
inline constexpr std::size_t oxil_t16_elem_index(
    std::uint32_t K, std::uint32_t row, std::uint32_t k) noexcept {
  const std::uint32_t l = row >> 3u, m = row & 7u, kb = k >> 5u, k32 = k & 31u;
  return (static_cast<std::size_t>(l) * (K >> 5u) + kb) * 256u
       + oxil_t16_offset(k32 & 3u, k32 >> 3u, (k32 >> 2u) & 1u, m);
}
inline constexpr std::size_t oxil_t16_sum32_index(
    std::uint32_t K, std::uint32_t row, std::uint32_t kb) noexcept {
  return (static_cast<std::size_t>(row >> 3u) * (K >> 5u) + kb) * 8u + (row & 7u);
}

// Shared MSL helpers embedded by both `qgemm_m3_a9_reg.hpp` and `univ_ops.hpp`.
inline constexpr const char* kOxilTable16CommonMsl = R"(
inline uint oxil_a9_lane_row(uint lane) { return ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u); }
inline uint oxil_a9_lane_col0(uint lane) { return ((lane >> 1u) & 4u) | ((lane & 1u) << 1u); }
inline uint oxil_t16_lane(uint kp, uint f, uint m) {
  return ((kp & 2u) << 3u) | ((m & 4u) << 1u) | ((kp & 1u) << 2u) | ((f & 1u) << 1u) | ((m >> 1u) & 1u);
}
inline uint oxil_t16_offset(uint q, uint kp, uint f, uint m) {
  return ((q >> 2u) << 8u) | (oxil_t16_lane(kp, f, m) << 3u) | ((q & 3u) << 1u) | (m & 1u);
}
template <typename T>
inline void oxil_t16_write(device T* table, uint K, uint row, uint k, T val) {
  const uint l = row >> 3u, m = row & 7u, kb = k >> 5u, k32 = k & 31u;
  const size_t base = (size_t(l) * size_t(K >> 5u) + size_t(kb)) * 256u;
  table[base + oxil_t16_offset(k32 & 3u, k32 >> 3u, (k32 >> 2u) & 1u, m)] = val;
}
template <typename T>
inline void oxil_t16_zero_row(device T* table, device float* sums32, uint K, uint row, uint tid, uint stride) {
  const uint l = row >> 3u, m = row & 7u, n_blk = K >> 5u;
  const size_t tb = size_t(l) * size_t(n_blk) * 256u, sb = size_t(l) * size_t(n_blk) * 8u;
  for (uint k = tid; k < K; k += stride) {
    const uint kb = k >> 5u, k32 = k & 31u;
    table[tb + size_t(kb) * 256u + oxil_t16_offset(k32 & 3u, k32 >> 3u, (k32 >> 2u) & 1u, m)] = T(0);
  }
  for (uint kb = tid; kb < n_blk; kb += stride) sums32[sb + size_t(kb) * 8u + size_t(m)] = 0.0f;
}
)";

}  // namespace oxil::metal
