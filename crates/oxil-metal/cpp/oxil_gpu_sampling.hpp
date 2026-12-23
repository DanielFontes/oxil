#pragma once

#include "oxil_types.hpp"
#include "rust/cxx.h"

#include <cstddef>
#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#include "oxil_arena.hpp"
#include "oxil_encoder.hpp"
#endif

namespace oxil::metal {

inline constexpr std::uint32_t kGpuSampleDtypeBf16 = 0u;
inline constexpr std::uint32_t kGpuSampleDtypeF16 = 1u;
inline constexpr std::uint32_t kGpuSampleDtypeF32 = 2u;

inline constexpr std::uint32_t kGpuSampleRowFlagSpecVerify = 1u << 0u;
inline constexpr std::uint32_t kGpuSampleRowFlagHasPenalty = 1u << 1u;
inline constexpr std::uint32_t kGpuSampleRowFlagHasMask = 1u << 2u;
inline constexpr std::uint32_t kGpuSampleRowFlagHasAncestors = 1u << 3u;
inline constexpr std::uint32_t kGpuSampleGlobFlagHasPenalty = 1u << 0u;
inline constexpr std::uint32_t kGpuSampleGlobFlagHasMask = 1u << 1u;
inline constexpr std::uint32_t kGpuSampleGlobFlagHasAncestors = 1u << 2u;

inline constexpr std::uint32_t kGpuSamplePromptBit = 0x80000000u;
inline constexpr std::uint32_t kGpuSampleCountMask = 0x7FFFFFFFu;
inline constexpr std::uint32_t kGpuSampleNoIndex = 0xFFFFFFFFu;

// 16B-aligned global parameters shared across all R rows in one zero-readback sampling batch.
struct alignas(16) GpuSampleGlobalParams {
  std::uint32_t R = 0u, V = 0u, logits_stride = 0u, logits_dtype = kGpuSampleDtypeBf16;
  float output_mult = 1.0f, softcap = 0.0f;
  std::uint32_t penalty_stride = 0u, mask_words_per_row = 0u, flags = 0u, pad0 = 0u, pad1 = 0u, pad2 = 0u;
};
static_assert(sizeof(GpuSampleGlobalParams) == 48u, "GpuSampleGlobalParams must be 48B");

// 16B-aligned per-row descriptor (exact ABI mirror of MSL GpuSampleRowDesc).
struct alignas(16) GpuSampleRowDesc {
  float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
  std::uint32_t top_k = 0u;
  float repetition_penalty = 1.0f, frequency_penalty = 0.0f, presence_penalty = 0.0f, u_draw = 0.0f;
  float u_accept = 0.0f;
  std::uint32_t draft_child_id = kGpuSampleNoIndex, row_flags = 0u, lane_id = kGpuSampleNoIndex;
  std::uint32_t lane_row_first = 0u, ancestors_mask = 0u, mask_row_idx = kGpuSampleNoIndex, pad0 = 0u;
  std::uint32_t exclude_eos[4] = {
      kGpuSampleNoIndex, kGpuSampleNoIndex, kGpuSampleNoIndex, kGpuSampleNoIndex};
};
static_assert(sizeof(GpuSampleRowDesc) == 80u, "GpuSampleRowDesc must be 80B");

#ifdef __OBJC__

// Lazy shared penalty word table (`[lanes, V]` uint32: bit31=PROMPT_BIT, bits0..30=gen_count).
// Allocates 0 B until a lane with penalties active is actually touched.
class GpuPenaltyTable {
 public:
  explicit GpuPenaltyTable(std::uint32_t vocab_size = 0u) noexcept : vocab_size_(vocab_size) {}
  void set_vocab_size(std::uint32_t vocab_size) noexcept;
  void ensure_lane(id<MTLDevice> dev, std::uint32_t lane);
  void reset_lane(std::uint32_t lane) noexcept;
  void mark_prompt(id<MTLDevice> dev, std::uint32_t lane, const std::uint32_t* toks, std::size_t n);
  void add_generated(id<MTLDevice> dev, std::uint32_t lane, std::uint32_t tok, std::int32_t delta = 1);
  void release() noexcept;

  id<MTLBuffer> mtl_buf() const noexcept { return buf_; }
  BufRef buf_ref() const noexcept;
  std::uint32_t* lane_ptr(std::uint32_t lane) noexcept;
  std::uint32_t vocab_size() const noexcept { return vocab_size_; }
  std::uint32_t allocated_lanes() const noexcept { return alloc_lanes_; }
  std::uint64_t allocated_bytes() const noexcept { return alloc_bytes_; }

 private:
  id<MTLBuffer> buf_ = nil;
  std::uint32_t vocab_size_ = 0u;
  std::uint32_t alloc_lanes_ = 0u;
  std::uint64_t alloc_bytes_ = 0u;
};

struct GpuSampleInputs {
  BufRef logits;
  std::uint32_t num_rows = 0u, vocab_size = 0u, logits_stride = 0u, logits_dtype = kGpuSampleDtypeBf16;
  float output_mult = 1.0f, softcap = 0.0f;
  const GpuSampleRowDesc* rows = nullptr;
  BufRef penalty_words;
  std::uint32_t penalty_stride = 0u;
  const std::uint32_t* lane_input_tokens = nullptr;
  std::uint32_t num_lane_input_tokens = 0u;
  BufRef constraint_mask;
  std::uint32_t mask_words_per_row = 0u;
};

struct GpuSampleOutputs { BufRef out_tokens, out_accepted; };

// Required private scratch bytes in `OxilArena` for `encode_gpu_sampling(R, V)`.
std::uint64_t gpu_sampling_scratch_bytes(std::uint32_t num_rows, std::uint32_t vocab_size) noexcept;

// Encodes zero-readback GPU sampling directly into an open `OxilCommandStream` + `OxilArena`.
// Returns `true` when Passes 4 & 5 were skipped (all rows greedy or `top_k in 1..=256`).
bool encode_gpu_sampling(
    OxilCommandStream& stream,
    OxilArena& arena,
    std::uint64_t shared_upload_offset,
    const GpuSampleInputs& in,
    const GpuSampleOutputs& out);

#endif

struct GpuSampleRowDescFfi;
struct GpuSampleEvalOut;

GpuSampleEvalOut oxil_metal_gpu_sample_eval(
    rust::Slice<const std::uint8_t> logits_bytes,
    std::uint32_t vocab_size,
    std::uint32_t logits_stride,
    std::uint32_t logits_dtype,
    float output_mult,
    float softcap,
    rust::Slice<const GpuSampleRowDescFfi> rows,
    rust::Slice<const std::uint32_t> penalty_words,
    std::uint32_t penalty_stride,
    rust::Slice<const std::uint32_t> lane_input_tokens,
    rust::Slice<const std::uint32_t> constraint_mask,
    std::uint32_t mask_words_per_row,
    bool prefer_metal4);

}  // namespace oxil::metal
