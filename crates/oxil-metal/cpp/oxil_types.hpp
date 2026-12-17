#pragma once

#include <Availability.h>
#include <cstdint>

namespace oxil::metal {

// Pure Apple Metal SDK compile-time capability flags (never require libmlx headers).
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
#define OXIL_HAS_METAL32_SDK 1
#else
#define OXIL_HAS_METAL32_SDK 0
#endif

#if defined(__MAC_26_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_26_0
#define OXIL_HAS_METAL4_SDK 1
#else
#define OXIL_HAS_METAL4_SDK 0
#endif

// Zero-copy reference to an externally pinned MTLBuffer (backed by MLX or OxilArena).
// `mtl_buf` is an unowned `(__bridge void*)id<MTLBuffer>` guaranteed alive while pinned.
struct BufRef {
  std::uint64_t mtl_buf = 0;
  std::uint64_t offset = 0;
  std::uint64_t nbytes = 0;
};

// Descriptor for a quantized affine or dense BF16 linear projection weight.
// When `bits == 0`, `weight` holds dense BF16 `[N, K]` and `scales`/`biases` are unused.
struct AffineWeightDesc {
  BufRef weight;
  BufRef scales;
  BufRef biases;
  std::uint32_t out_rows = 0;
  std::uint32_t in_cols = 0;
  std::uint32_t bits = 0;        // 0 = dense BF16, or {2, 3, 4, 5, 6, 8}
  std::uint32_t group_size = 64; // {32, 64, 128}
};

// Uniform header passed to QGEMM/QMV compute kernels (16-byte aligned).
struct alignas(16) QgemmParams {
  std::uint32_t M;
  std::uint32_t N;
  std::uint32_t K;
  std::uint32_t group_size;
  std::uint32_t bits;
  std::uint32_t prefix_rows; // 0 = full [0..N), >0 = narrow vocab split
  std::uint32_t tail_start;
  std::uint32_t flags;       // bit 0 = x_f16, bit 1 = w_f16, bit 2 = y_f16
  std::uint32_t y_stride;    // 0 -> defaults to N; >0 -> row stride of Y in elements
  std::uint32_t y_col_off;   // column offset inside each Y row
  std::uint32_t pad0;
  std::uint32_t pad1;
};

enum class GpuTier : std::uint32_t {
  Apple78Metal31 = 0, // M1 / M2
  Apple9Metal32 = 1,  // M3 / M4 (native bfloat + simdgroup_bfloat8x8)
  Apple10Metal4 = 2,  // M5 / M6 (Metal 4 + MPP NAX)
};

}  // namespace oxil::metal
