#pragma once

#include "oxil_types.hpp"
#include "rust/cxx.h"

#include <cstdint>
#include <initializer_list>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

struct MetalCapsRaw;
struct PerfDiagRaw;
struct QgemmBenchOut;
struct QgemmCase;
class OxilCommandStream;
class OxilArena;

/// Precomputed per-(row, quant-group) activation sums for direct packed-weight NAX QGEMM.
/// Always pass an explicit per-call handle; NEVER memoize by buffer address (scratch reuses offsets).
struct QgemmRowSums {
  BufRef xs{};
  std::uint32_t m = 0;
  std::uint32_t k = 0;
  std::uint32_t gs = 0;
  bool valid = false;
  bool x_is_f16 = false;  // element type of `xs`, for BF16/F16 handle parity checks
};

#ifdef __OBJC__
// Internal ObjC++ encoding helpers shared by `oxil_dflash.mm` and `oxil_qwen4.mm` inside a 1-CB stream.
id<MTLComputePipelineState> get_qgemm_pso(
    const char* fn_name, std::uint32_t bits, std::uint32_t gs, bool is_l16 = false);
void encode_prescale_x(
    OxilCommandStream& stream,
    const BufRef& x,
    const BufRef& x_mma,
    const BufRef& x_unscale,
    std::uint32_t m,
    std::uint32_t k,
    bool x_f16 = false);

/// Encodes the row-sum prepass for `x` (`[m, k]`) over quant group size `gs`.
/// Caller is responsible for a single `stream.barrier()` before consuming the handle.
/// Returns `valid = false` when the direct route is unavailable.
QgemmRowSums encode_qgemm_row_sums(
    OxilCommandStream& stream,
    OxilArena& arena,
    const BufRef& x,
    std::uint32_t m,
    std::uint32_t k,
    std::uint32_t gs,
    bool x_is_f16 = false);

void encode_qgemm_auto(
    OxilCommandStream& stream,
    OxilArena& arena,
    const BufRef& x,
    const BufRef& w,
    const BufRef& s,
    const BufRef& b,
    const BufRef& y,
    std::uint32_t m,
    std::uint32_t n,
    std::uint32_t k,
    std::uint32_t bits,
    std::uint32_t gs,
    std::uint32_t prefix_rows = 0u,
    std::uint32_t tail_start = 0u,
    const BufRef* prescaled_x = nullptr,
    const BufRef* prescaled_unscale = nullptr,
    std::uint32_t dtype_flags = 0u,
    std::uint32_t y_stride = 0u,
    std::uint32_t y_col_off = 0u,
    const QgemmRowSums* row_sums = nullptr);

/// Benchmark-only `variant` values of `encode_qgemm_impl` / `encode_lm_head_argmax_impl`.
inline constexpr std::uint32_t kQgemmVariantDirect = 9u;
inline constexpr std::uint32_t kQgemmVariantLegacy = 10u;

/// Router behind `encode_qgemm_auto`, with the kernel `variant` exposed.
void encode_qgemm_impl(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits, std::uint32_t gs,
    std::uint32_t prefix_rows, std::uint32_t tail_start, std::uint32_t variant,
    const BufRef* prescaled_x, const BufRef* prescaled_unscale,
    std::uint32_t dtype_flags, std::uint32_t y_stride, std::uint32_t y_col_off,
    const QgemmRowSums* row_sums, std::uint32_t direct_tn, bool vector_prefill = false);
void encode_lm_head_argmax_impl(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b,
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits, std::uint32_t gs,
    const BufRef& argmax_shared_out, std::uint32_t dtype_flags, std::uint32_t variant,
    const BufRef* prescaled_x, const BufRef* prescaled_unscale,
    const QgemmRowSums* row_sums, std::uint32_t prefix_rows, std::uint32_t tail_start);
/// Smallest activation width the post-`m2_fast` routes apply to (measured down to `K = 512`; their
/// rounding is more exact than the shipping kernels', so narrower shapes keep the old bits).
inline constexpr std::uint32_t kQgemmRoutedMinK = 512u;
/// Measured routing table: whether the direct kernel wins for this shape.
bool qgemm_direct_preferred(
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits,
    bool has_sums) noexcept;

void encode_dense_bf16_auto(
    OxilCommandStream& stream,
    OxilArena& arena,
    const BufRef& x,
    const BufRef& w,
    const BufRef& y,
    std::uint32_t m,
    std::uint32_t n,
    std::uint32_t k,
    const BufRef* prescaled_x = nullptr,
    const BufRef* prescaled_unscale = nullptr,
    std::uint32_t dtype_flags = 0u,
    std::uint32_t y_stride = 0u,
    std::uint32_t y_col_off = 0u);

bool qgemm_skinny_eligible(
    std::uint32_t m, std::uint32_t k, std::uint32_t bits, std::uint32_t gs) noexcept;
bool dense_router_skinny_eligible(
    std::uint32_t m, std::uint32_t n, std::uint32_t k) noexcept;
bool qgemm_needs_prescale(
    bool using_metal4, std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs, std::uint32_t prefix_rows,
    std::uint32_t dtype_flags, std::uint64_t w_off) noexcept;
bool qgemm_wants_a9_table16(std::uint32_t m) noexcept;
bool try_encode_qgemm_nax_or_a9(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params, const BufRef* prescaled_x, const BufRef* prescaled_unscale);
bool try_encode_lm_head_argmax_a9(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b,
    const BufRef& tile_vals, const BufRef& tile_ids, const QgemmParams& params,
    const BufRef* prescaled_x, const BufRef* prescaled_unscale, std::uint32_t& out_n_tiles);
void encode_qgemm_skinny(
    OxilCommandStream& stream, const BufRef& x, const BufRef& w, const BufRef& s,
    const BufRef& b, const BufRef& y, const QgemmParams& params);
std::uint32_t encode_lm_head_argmax_skinny_stage1(
    OxilCommandStream& stream, const BufRef& x, const BufRef& w, const BufRef& s,
    const BufRef& b, const BufRef& tile_vals, const BufRef& tile_ids,
    const QgemmParams& params);
std::uint32_t encode_lm_head_argmax_nax_stage1(
    OxilCommandStream& stream, const BufRef& x, const BufRef& w, const BufRef& s,
    const BufRef& b, const BufRef& tile_vals, const BufRef& tile_ids,
    const QgemmParams& params);
void encode_dense_skinny_router(
    OxilCommandStream& stream, const BufRef& x, const BufRef& w, const BufRef& y,
    const QgemmParams& params);
bool oxil_metal_skinny_selftest();

void encode_lm_head_argmax(
    OxilCommandStream& stream,
    OxilArena& arena,
    const BufRef& x,
    const BufRef& w,
    const BufRef& s,
    const BufRef& b,
    std::uint32_t m,
    std::uint32_t n,
    std::uint32_t k,
    std::uint32_t bits,
    std::uint32_t gs,
    const BufRef& argmax_shared_out,
    std::uint32_t dtype_flags = 0u,
    const BufRef* prescaled_x = nullptr,
    const BufRef* prescaled_unscale = nullptr,
    const QgemmRowSums* row_sums = nullptr,
    std::uint32_t prefix_rows = 0u,
    std::uint32_t tail_start = 0u);

/// Encodes the direct packed-weight kernel when the shape allows it. Without `row_sums` the
/// kernel sums in place (`M <= 16`) and no barrier is needed. A mismatched handle throws.
bool try_encode_qgemm_direct(
    OxilCommandStream& stream, const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b,
    const BufRef& y, const QgemmParams& p, const QgemmRowSums* row_sums,
    std::uint32_t tn_override = 0u);
/// Direct fused `lm_head` stage-1 argmax. Returns tile slots per row (0 = route unavailable).
/// Without `row_sums` it encodes the prepass and one barrier itself.
std::uint32_t try_encode_lm_head_argmax_direct(
    OxilCommandStream& stream, OxilArena& arena, const BufRef& x, const BufRef& w,
    const BufRef& s, const BufRef& b, const QgemmParams& p, const QgemmRowSums* row_sums,
    BufRef& tile_vals, BufRef& tile_ids);
void warmup_qgemm_direct_psos(std::uint32_t bits, std::uint32_t gs);
/// Shared argument bounds check for the raw, bench, and parity entry points.
void validate_qgemm_args(
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits, std::uint32_t gs);
/// Attaches a per-stream Metal 4 residency set (`nil` on the Metal 3 path); keep the result alive
/// until the stream has completed.
id attach_ephemeral_residency_m4(
    OxilCommandStream& stream,
    const OxilArena& a0,
    const OxilArena* a1,
    std::initializer_list<std::uint64_t> extra_bufs);

// Single-dispatch N-partitioned Q4 projection target (set `n = 0` for unused slots).
struct QgemmMulti4Target {
  BufRef w;
  BufRef s;
  BufRef b;
  BufRef y;
  std::uint32_t n = 0;
};

bool encode_qgemm_multi4(
    OxilCommandStream& stream,
    OxilArena& arena,
    const BufRef& x,
    const QgemmMulti4Target targets[4],
    std::uint32_t m,
    std::uint32_t k,
    std::uint32_t bits,
    std::uint32_t gs,
    std::uint32_t dtype_flags = 0u,
    const BufRef* prescaled_x = nullptr,
    const BufRef* prescaled_unscale = nullptr);

void encode_q4_m1_swiglu(
    OxilCommandStream& stream,
    const BufRef& x,
    const BufRef& wg, const BufRef& sg, const BufRef& bg,
    const BufRef& wu, const BufRef& su, const BufRef& bu,
    const BufRef& y,
    std::uint32_t n, std::uint32_t k, std::uint32_t gs,
    std::uint32_t dtype_flags = 0u);

void encode_qgemm_nax(
    OxilCommandStream& stream,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params);

bool try_encode_qgemm_nax_fast(
    OxilCommandStream& stream,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params);
bool try_encode_qgemm_swiglu_nax_fast(
    OxilCommandStream& stream,
    const BufRef& x,
    const BufRef& wg, const BufRef& sg, const BufRef& bg,
    const BufRef& wu, const BufRef& su, const BufRef& bu,
    const BufRef& y, const QgemmParams& params);
bool try_encode_qgemm_multi4_nax_fast(
    OxilCommandStream& stream, const BufRef& x, const QgemmMulti4Target targets[4],
    std::uint32_t m, std::uint32_t k, std::uint32_t bits, std::uint32_t gs,
    std::uint32_t dtype_flags);
std::uint32_t try_encode_lm_head_argmax_nax_fast(
    OxilCommandStream& stream,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b,
    const BufRef& tile_vals, const BufRef& tile_ids, const QgemmParams& params);
void warmup_qgemm_nax_fast_psos(std::uint32_t bits);

bool encode_qgemm_swiglu_auto(
    OxilCommandStream& stream,
    OxilArena& arena,
    const BufRef& x,
    const BufRef& wg, const BufRef& sg, const BufRef& bg,
    const BufRef& wu, const BufRef& su, const BufRef& bu,
    const BufRef& y,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    std::uint32_t dtype_flags,
    const BufRef* prescaled_x = nullptr,
    const BufRef* prescaled_unscale = nullptr);

bool oxil_a8_nax_prefill_enabled(
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs, std::uint64_t w_off) noexcept;
void encode_quantize_x_i8_blk64(
    OxilCommandStream& stream,
    const BufRef& x, const BufRef& x_i8, const BufRef& x_sc, const BufRef& x_sum,
    std::uint32_t m, std::uint32_t k, bool x_f16);
void encode_qgemm_a8_nax(
    OxilCommandStream& stream,
    const BufRef& x_i8, const BufRef& x_sc, const BufRef& x_sum,
    const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params);

void warmup_qgemm_psos(std::uint32_t bits, std::uint32_t gs);
#endif

/// GPU-vs-FP64 check of one routed (or forced) case; returns `rel_l2`, or the number of wrong
/// rows for the fused argmax. Throws if the kernel writes outside its output columns.
double oxil_metal_qgemm_case_parity(const QgemmCase& c);
/// Token ids the fused argmax writes for an argmax case.
rust::Vec<std::uint32_t> oxil_metal_qgemm_case_argmax_ids(const QgemmCase& c);
/// Lower-quartile microseconds per dispatch over a rotating `>= 128 MiB` weight pool.
double oxil_metal_qgemm_case_bench(
    const QgemmCase& c, std::uint32_t concurrency, std::uint32_t iters);

MetalCapsRaw oxil_metal_probe_caps();
PerfDiagRaw oxil_metal_perf_diag_snapshot();
double oxil_metal_verify_offset8_parity(
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits, std::uint32_t gs);
std::uint64_t oxil_metal_free_ram_headroom_bytes();
bool oxil_metal_selftest();
/// Whether the direct packed-weight QGEMM route passed its startup probe on this host.
bool oxil_metal_qgemm_direct_supported();

void oxil_metal_pin_weight(std::uint64_t mtl_buf);
void oxil_metal_commit_weights();
void oxil_metal_clear_transient_residency();
void oxil_metal_clear_weights();
std::uint64_t oxil_metal_resident_count();

// Zero-copy affine QGEMM over externally pinned MTLBuffers (for parity tests & direct dispatch).
void oxil_metal_qgemm_raw(
    std::uint64_t x_buf, std::uint64_t x_off,
    std::uint64_t w_buf, std::uint64_t w_off,
    std::uint64_t s_buf, std::uint64_t s_off,
    std::uint64_t b_buf, std::uint64_t b_off,
    std::uint64_t y_buf, std::uint64_t y_off,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    std::uint32_t prefix_rows, std::uint32_t tail_start,
    bool prefer_metal4);

// Zero-copy 2-stage fused lm_head + tile-argmax returning M greedy token IDs (zero 8 MB write!).
rust::Vec<std::uint32_t> oxil_metal_lm_head_argmax_raw(
    std::uint64_t x_buf, std::uint64_t x_off,
    std::uint64_t w_buf, std::uint64_t w_off,
    std::uint64_t s_buf, std::uint64_t s_off,
    std::uint64_t b_buf, std::uint64_t b_off,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    bool prefer_metal4);

// Pure-Metal bandwidth micro-benchmark measuring achieved DRAM GB/s without any MLX overhead.
// `variant`: 0 = sram_f32 / qmv_l12, 1 = mma_wk4, 2 = fused_lm_head_argmax.
QgemmBenchOut oxil_metal_bench_qgemm(
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    std::uint32_t iters, bool prefer_metal4, std::uint32_t variant);

// Verifies exact numerical parity (rel_l2 < 2e-3 + exact argmax) vs CPU FP32 reference.
double oxil_metal_verify_parity(
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    bool prefer_metal4, std::uint32_t variant);

}  // namespace oxil::metal
