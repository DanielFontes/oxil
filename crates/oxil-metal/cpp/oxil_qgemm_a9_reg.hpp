#pragma once
#include "oxil_types.hpp"
#include <cstdint>
#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

class OxilCommandStream;

#ifdef __OBJC__
// True on Apple9+ (Metal 3.2 bfloat) when `OXIL_NO_A9_REG != 1` and the lazy `< 2 ms`
// boot self-test (`oxil_a9_lane_probe` 0.0 ULP + M=12 N=64 K=128 Q4 outlier parity) passes.
bool oxil_a9_reg_available() noexcept;

bool qgemm_a9_reg_eligible(
    std::uint32_t m, std::uint32_t k, std::uint32_t bits, std::uint32_t gs,
    std::uint64_t w_off = 0ULL) noexcept;

// Scratch sizes in bytes: `table` (`16*L*K`) and `sums32` (`L*K`), `L = ceil(m / 8)`.
inline constexpr std::uint64_t oxil_table16_bytes(std::uint32_t m, std::uint32_t k) noexcept {
  return 16ULL * ((static_cast<std::uint64_t>(m) + 7ULL) >> 3u) * static_cast<std::uint64_t>(k);
}
inline constexpr std::uint64_t oxil_sums32_bytes(std::uint32_t m, std::uint32_t k) noexcept {
  return ((static_cast<std::uint64_t>(m) + 7ULL) >> 3u) * static_cast<std::uint64_t>(k);
}

// `oxil_table16_x` (`grid={K/32, L, 1}`, `TG={128, 1, 1}`): BF16/F16 `x` -> `table` + `sums32`.
void encode_table16_x(
    OxilCommandStream& stream, const BufRef& x, const BufRef& table, const BufRef& sums32,
    std::uint32_t m, std::uint32_t k, bool x_f16 = false);

// `force_variant`: 0 = auto (`n64`/`n32_wk2`/`n16_wk4`), 1 = `n64`, 2 = `n32_wk2`, 3 = `n16_wk4`.
void encode_qgemm_a9_reg(
    OxilCommandStream& stream, const BufRef& table, const BufRef& sums32,
    const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params, std::uint32_t force_variant = 0u);

// Fused gate + up + SiLU/GELU (`BN=32, WK=1`, 0 B SRAM, 0 barriers).
void encode_qgemm_a9_reg_swiglu(
    OxilCommandStream& stream, const BufRef& table, const BufRef& sums32,
    const BufRef& wg, const BufRef& sg, const BufRef& bg,
    const BufRef& wu, const BufRef& su, const BufRef& bu,
    const BufRef& y, const QgemmParams& params);

// Fused `lm_head + 64-col tile-argmax` Stage 1; returns `n_tiles` for `oxil_lm_head_argmax_stage2`.
std::uint32_t encode_lm_head_argmax_a9_reg_stage1(
    OxilCommandStream& stream, const BufRef& table, const BufRef& sums32,
    const BufRef& w, const BufRef& s, const BufRef& b,
    const BufRef& tile_vals, const BufRef& tile_ids, const QgemmParams& params);

// Fine 8-row staged prefill tiles (`BM in {24,40,48,56}`, `BN=64, BK=32`, raw BF16/F16 `x`).
// `force_bm`: 0 = auto-select tightest `BM >= M`, or explicit {24, 40, 48, 56}.
void encode_qgemm_a9_fine_staged(
    OxilCommandStream& stream, const BufRef& x,
    const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params, std::uint32_t force_bm = 0u);

void warmup_a9_reg_psos(std::uint32_t bits, std::uint32_t gs);
#endif

// Verification suite (runs on ALL Macs including Apple7/8 M1/M2!).
bool oxil_metal_verify_a9_reg_kernels();

}  // namespace oxil::metal
