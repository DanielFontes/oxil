#import "oxil_gpu_sampling.hpp"
#import "oxil_context.hpp"
#import "shaders/gpu_sampling.hpp"

#include "oxil-metal/src/ffi_sampling.rs.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace oxil::metal {

namespace {

constexpr std::uint64_t align_up_256(std::uint64_t v) noexcept { return (v + 255ULL) & ~255ULL; }

struct GpuSamplingPipelines {
  id<MTLComputePipelineState> prep = nil, mass = nil, search = nil, ranges = nil, walk = nil;
};

GpuSamplingPipelines get_sampling_pipelines() {
  auto& ctx = OxilContext::instance();
  GpuSamplingPipelines p;
  p.prep = ctx.get_pipeline("gpu_sample_prep_v1", kGpuSamplingShaderSource, "oxil_gpu_sample_prep_penalize", 31u);
  p.mass = ctx.get_pipeline("gpu_sample_mass_v1", kGpuSamplingShaderSource, "oxil_gpu_sample_mass_sharded", 31u);
  p.search = ctx.get_pipeline("gpu_sample_search_v1", kGpuSamplingShaderSource, "oxil_gpu_sample_vocab_search", 31u);
  p.ranges = ctx.get_pipeline("gpu_sample_ranges_v1", kGpuSamplingShaderSource, "oxil_gpu_sample_draw_ranges", 31u);
  p.walk = ctx.get_pipeline("gpu_sample_walk_v1", kGpuSamplingShaderSource, "oxil_gpu_sample_draw_walk", 31u);
  return p;
}

std::uint32_t highest_bit_u32(std::uint32_t m) noexcept {
  return 31u - static_cast<std::uint32_t>(__builtin_clz(m));
}

}  // namespace

void GpuPenaltyTable::set_vocab_size(std::uint32_t vocab_size) noexcept {
  if (vocab_size != vocab_size_) { release(); vocab_size_ = vocab_size; }
}

void GpuPenaltyTable::ensure_lane(id<MTLDevice> dev, std::uint32_t lane) {
  if (vocab_size_ == 0u) throw std::runtime_error("oxil-metal: GpuPenaltyTable vocab_size is 0");
  if (buf_ && lane < alloc_lanes_) return;
  if (!dev) throw std::runtime_error("oxil-metal: GpuPenaltyTable requires a valid MTLDevice");
  const std::uint32_t new_lanes = std::max<std::uint32_t>(lane + 1u, alloc_lanes_ * 2u);
  const std::uint64_t new_bytes = static_cast<std::uint64_t>(new_lanes) * vocab_size_ * 4ULL;
  id<MTLBuffer> next = [dev newBufferWithLength:static_cast<NSUInteger>(new_bytes)
                                        options:MTLResourceStorageModeShared];
  if (!next) throw std::runtime_error("oxil-metal: GpuPenaltyTable buffer allocation failed");
  next.label = @"oxil.metal.gpu_penalty_table";
  auto* dst = static_cast<std::uint8_t*>(next.contents);
  if (buf_ && alloc_bytes_ > 0ULL) std::memcpy(dst, buf_.contents, static_cast<std::size_t>(alloc_bytes_));
  if (new_bytes > alloc_bytes_) {
    std::memset(dst + alloc_bytes_, 0, static_cast<std::size_t>(new_bytes - alloc_bytes_));
  }
  buf_ = next;
  alloc_lanes_ = new_lanes;
  alloc_bytes_ = new_bytes;
}

void GpuPenaltyTable::reset_lane(std::uint32_t lane) noexcept {
  if (!buf_ || lane >= alloc_lanes_ || vocab_size_ == 0u) return;
  std::memset(lane_ptr(lane), 0, static_cast<std::size_t>(vocab_size_) * sizeof(std::uint32_t));
}

void GpuPenaltyTable::mark_prompt(
    id<MTLDevice> dev, std::uint32_t lane, const std::uint32_t* toks, std::size_t n) {
  if (!toks || n == 0u || vocab_size_ == 0u) return;
  ensure_lane(dev, lane);
  std::uint32_t* row = lane_ptr(lane);
  for (std::size_t i = 0u; i < n; ++i) {
    if (toks[i] < vocab_size_) row[toks[i]] |= kGpuSamplePromptBit;
  }
}

void GpuPenaltyTable::add_generated(
    id<MTLDevice> dev, std::uint32_t lane, std::uint32_t tok, std::int32_t delta) {
  if (tok >= vocab_size_ || delta == 0) return;
  ensure_lane(dev, lane);
  std::uint32_t* row = lane_ptr(lane);
  const std::uint32_t w = row[tok];
  const std::int64_t next = std::clamp<std::int64_t>(
      static_cast<std::int64_t>(w & kGpuSampleCountMask) + delta, 0LL, kGpuSampleCountMask);
  row[tok] = (w & kGpuSamplePromptBit) | static_cast<std::uint32_t>(next);
}

void GpuPenaltyTable::release() noexcept { buf_ = nil; alloc_lanes_ = 0u; alloc_bytes_ = 0u; }

BufRef GpuPenaltyTable::buf_ref() const noexcept {
  return buf_ ? OxilArena::wrap(buf_, 0ULL, alloc_bytes_) : BufRef{};
}

std::uint32_t* GpuPenaltyTable::lane_ptr(std::uint32_t lane) noexcept {
  if (!buf_ || lane >= alloc_lanes_) return nullptr;
  return static_cast<std::uint32_t*>(buf_.contents) + static_cast<std::size_t>(lane) * vocab_size_;
}

std::uint64_t gpu_sampling_scratch_bytes(
    std::uint32_t num_rows, std::uint32_t vocab_size) noexcept {
  const std::uint64_t R = num_rows, V = vocab_size;
  return align_up_256(R * V * 4ULL) + align_up_256(R * 256ULL) +
         align_up_256(R * 32ULL) + align_up_256(R * 512ULL) + 256ULL;
}

bool encode_gpu_sampling(
    OxilCommandStream& stream,
    OxilArena& arena,
    std::uint64_t shared_upload_offset,
    const GpuSampleInputs& in,
    const GpuSampleOutputs& out) {
  if (in.num_rows == 0u || in.vocab_size == 0u || !in.rows || in.logits.mtl_buf == 0ULL) {
    throw std::runtime_error("oxil-metal: encode_gpu_sampling invalid inputs");
  }
  const std::uint32_t R = in.num_rows, V = in.vocab_size;
  const std::uint32_t stride = (in.logits_stride == 0u) ? V : in.logits_stride;
  if (in.logits_dtype > kGpuSampleDtypeF32 || stride < V) {
    throw std::runtime_error("oxil-metal: encode_gpu_sampling invalid dtype or stride");
  }

  bool need_large_passes = false;
  for (std::uint32_t r = 0u; r < R; ++r) {
    const auto& rd = in.rows[r];
    if (rd.ancestors_mask != 0u) {
      const std::uint64_t hi = static_cast<std::uint64_t>(rd.lane_row_first) + highest_bit_u32(rd.ancestors_mask);
      if (!in.lane_input_tokens || hi >= in.num_lane_input_tokens) {
        throw std::runtime_error("oxil-metal: encode_gpu_sampling ancestors_mask out of bounds");
      }
    }
    if (rd.temperature > 1e-5f && !(rd.top_k >= 1u && rd.top_k <= 256u) && V > 256u) {
      need_large_passes = true;
    }
  }

  const std::uint64_t rows_off = align_up_256(shared_upload_offset);
  const std::uint64_t rows_bytes = static_cast<std::uint64_t>(R) * sizeof(GpuSampleRowDesc);
  const std::uint64_t anc_off = align_up_256(rows_off + rows_bytes);
  const std::uint64_t anc_bytes = static_cast<std::uint64_t>(in.num_lane_input_tokens) * 4ULL;
  if (anc_off + std::max<std::uint64_t>(anc_bytes, 16ULL) > arena.shared_capacity()) {
    throw std::runtime_error("oxil-metal: encode_gpu_sampling shared I/O buffer overflow");
  }
  std::memcpy(arena.shared_ptr(rows_off), in.rows, static_cast<std::size_t>(rows_bytes));
  const BufRef rows_ref = arena.shared_ref(rows_off, rows_bytes);
  BufRef anc_ref = rows_ref;
  const bool has_anc = (in.lane_input_tokens && in.num_lane_input_tokens > 0u);
  if (has_anc) {
    std::memcpy(arena.shared_ptr(anc_off), in.lane_input_tokens, static_cast<std::size_t>(anc_bytes));
    anc_ref = arena.shared_ref(anc_off, anc_bytes);
  }

  const BufRef pen_logits = arena.alloc_scratch(static_cast<std::uint64_t>(R) * V * 4ULL);
  const BufRef shard_stats = arena.alloc_scratch(static_cast<std::uint64_t>(R) * 256ULL);
  const BufRef row_state = arena.alloc_scratch(static_cast<std::uint64_t>(R) * 32ULL);
  const BufRef range_weights = need_large_passes
      ? arena.alloc_scratch(static_cast<std::uint64_t>(R) * 512ULL) : BufRef{};

  const bool has_pen = (in.penalty_words.mtl_buf != 0ULL && in.penalty_stride > 0u);
  const bool has_mask = (in.constraint_mask.mtl_buf != 0ULL && in.mask_words_per_row > 0u);
  const BufRef pen_ref = has_pen ? in.penalty_words : row_state;
  const BufRef mask_ref = has_mask ? in.constraint_mask : row_state;

  GpuSampleGlobalParams gp{};
  gp.R = R; gp.V = V; gp.logits_stride = stride; gp.logits_dtype = in.logits_dtype;
  gp.output_mult = in.output_mult; gp.softcap = in.softcap;
  gp.penalty_stride = has_pen ? in.penalty_stride : 0u;
  gp.mask_words_per_row = has_mask ? in.mask_words_per_row : 0u;
  gp.flags = (has_pen ? kGpuSampleGlobFlagHasPenalty : 0u) |
             (has_mask ? kGpuSampleGlobFlagHasMask : 0u) |
             (has_anc ? kGpuSampleGlobFlagHasAncestors : 0u);

  const GpuSamplingPipelines pso = get_sampling_pipelines();
  const MTLSize tg256 = MTLSizeMake(256, 1, 1);

  stream.set_pipeline(pso.prep);
  stream.set_buffer(in.logits, 0u);
  stream.set_buffer(pen_logits, 1u);
  stream.set_buffer(rows_ref, 2u);
  stream.set_buffer(pen_ref, 3u);
  stream.set_buffer(anc_ref, 4u);
  stream.set_buffer(mask_ref, 5u);
  stream.set_bytes(&gp, sizeof(gp), 6u);
  stream.dispatch(MTLSizeMake((V + 255u) / 256u, R, 1), tg256);
  stream.barrier();

  stream.set_pipeline(pso.mass);
  stream.set_buffer(pen_logits, 0u);
  stream.set_buffer(rows_ref, 1u);
  stream.set_buffer(shard_stats, 2u);
  stream.set_bytes(&gp, sizeof(gp), 3u);
  stream.dispatch(MTLSizeMake(16, R, 1), tg256);
  stream.barrier();

  stream.set_pipeline(pso.search);
  stream.set_buffer(pen_logits, 0u);
  stream.set_buffer(rows_ref, 1u);
  stream.set_buffer(shard_stats, 2u);
  stream.set_buffer(row_state, 3u);
  stream.set_buffer(out.out_tokens, 4u);
  stream.set_buffer(out.out_accepted, 5u);
  stream.set_bytes(&gp, sizeof(gp), 6u);
  stream.dispatch(MTLSizeMake(1, R, 1), tg256);

  if (need_large_passes) {
    stream.barrier();
    stream.set_pipeline(pso.ranges);
    stream.set_buffer(pen_logits, 0u);
    stream.set_buffer(rows_ref, 1u);
    stream.set_buffer(row_state, 2u);
    stream.set_buffer(range_weights, 3u);
    stream.set_bytes(&gp, sizeof(gp), 4u);
    stream.dispatch(MTLSizeMake(8, R, 1), tg256);
    stream.barrier();

    stream.set_pipeline(pso.walk);
    stream.set_buffer(pen_logits, 0u);
    stream.set_buffer(rows_ref, 1u);
    stream.set_buffer(row_state, 2u);
    stream.set_buffer(range_weights, 3u);
    stream.set_buffer(out.out_tokens, 4u);
    stream.set_buffer(out.out_accepted, 5u);
    stream.set_bytes(&gp, sizeof(gp), 6u);
    stream.dispatch(MTLSizeMake(1, R, 1), tg256);
  }
  return !need_large_passes;
}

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
    bool prefer_metal4) {
  GpuSampleEvalOut res{};
  const std::uint32_t R = static_cast<std::uint32_t>(rows.size());
  if (R == 0u || vocab_size == 0u) return res;
  const std::uint32_t stride = (logits_stride == 0u) ? vocab_size : logits_stride;
  const std::size_t elem_b = (logits_dtype == kGpuSampleDtypeF32) ? 4u : 2u;
  const std::size_t need_b = static_cast<std::size_t>(R) * stride * elem_b;
  if (logits_dtype > kGpuSampleDtypeF32 || stride < vocab_size || logits_bytes.size() < need_b) {
    throw std::runtime_error("oxil_metal_gpu_sample_eval: invalid logits slice or dtype");
  }

  std::vector<GpuSampleRowDesc> host_rows(R);
  for (std::uint32_t r = 0u; r < R; ++r) {
    const auto& s = rows[r];
    auto& d = host_rows[r];
    d.temperature = s.temperature; d.top_p = s.top_p; d.min_p = s.min_p; d.top_k = s.top_k;
    d.repetition_penalty = s.repetition_penalty; d.frequency_penalty = s.frequency_penalty;
    d.presence_penalty = s.presence_penalty; d.u_draw = s.u_draw; d.u_accept = s.u_accept;
    d.draft_child_id = s.draft_child_id; d.row_flags = s.row_flags; d.lane_id = s.lane_id;
    d.lane_row_first = s.lane_row_first; d.ancestors_mask = s.ancestors_mask;
    d.mask_row_idx = s.mask_row_idx;
    for (int i = 0; i < 4; ++i) d.exclude_eos[i] = s.exclude_eos[i];
  }

  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    if (!dev) throw std::runtime_error("oxil_metal_gpu_sample_eval: Metal device unavailable");
    id<MTLBuffer> logits_buf = [dev newBufferWithBytes:logits_bytes.data()
                                                length:static_cast<NSUInteger>(need_b)
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> pen_buf = (!penalty_words.empty() && penalty_stride > 0u)
        ? [dev newBufferWithBytes:penalty_words.data()
                           length:static_cast<NSUInteger>(penalty_words.size() * 4u)
                          options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> mask_buf = (!constraint_mask.empty() && mask_words_per_row > 0u)
        ? [dev newBufferWithBytes:constraint_mask.data()
                           length:static_cast<NSUInteger>(constraint_mask.size() * 4u)
                          options:MTLResourceStorageModeShared] : nil;
    if (!logits_buf) throw std::runtime_error("oxil_metal_gpu_sample_eval: logits alloc failed");

    const std::uint64_t out_b = align_up_256(static_cast<std::uint64_t>(R) * 4ULL);
    const std::uint64_t upload_off = out_b * 2ULL;
    const std::uint64_t sh_bytes =
        upload_off + align_up_256(static_cast<std::uint64_t>(R) * sizeof(GpuSampleRowDesc)) +
        align_up_256(static_cast<std::uint64_t>(lane_input_tokens.size()) * 4ULL) + 4096ULL;
    OxilArena arena(dev, gpu_sampling_scratch_bytes(R, vocab_size), sh_bytes);
    arena.reset_scratch();

    GpuSampleInputs in{};
    in.logits = OxilArena::wrap(logits_buf, 0ULL, need_b);
    in.num_rows = R; in.vocab_size = vocab_size; in.logits_stride = stride;
    in.logits_dtype = logits_dtype; in.output_mult = output_mult; in.softcap = softcap;
    in.rows = host_rows.data();
    if (pen_buf) { in.penalty_words = OxilArena::wrap(pen_buf, 0ULL, penalty_words.size() * 4ULL); in.penalty_stride = penalty_stride; }
    if (!lane_input_tokens.empty()) { in.lane_input_tokens = lane_input_tokens.data(); in.num_lane_input_tokens = static_cast<std::uint32_t>(lane_input_tokens.size()); }
    if (mask_buf) { in.constraint_mask = OxilArena::wrap(mask_buf, 0ULL, constraint_mask.size() * 4ULL); in.mask_words_per_row = mask_words_per_row; }
    GpuSampleOutputs out{arena.shared_ref(0ULL, R * 4ULL), arena.shared_ref(out_b, R * 4ULL)};

    OxilCommandStream stream(prefer_metal4, /*attach_weights=*/false);
    res.used_metal4 = stream.using_metal4();
    stream.begin();
#if OXIL_HAS_METAL32_SDK
    id<MTLResidencySet> rset = nil;
    if (@available(macOS 15.0, *)) {
      if (stream.using_metal4() && ctx.caps().has_residency_set) {
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = 16;
        NSError* rerr = nil;
        rset = [dev newResidencySetWithDescriptor:desc error:&rerr];
        if (rset) {
          [rset addAllocation:logits_buf];
          if (pen_buf) [rset addAllocation:pen_buf];
          if (mask_buf) [rset addAllocation:mask_buf];
          if (arena.private_buf()) [rset addAllocation:arena.private_buf()];
          if (arena.shared_buf()) [rset addAllocation:arena.shared_buf()];
          stream.add_internal_residency(rset);
          [rset commit];
          stream.use_residency_set(rset);
        }
      }
    }
    auto clear_rset = [&]() {
      if (@available(macOS 15.0, *)) { if (rset) { [rset removeAllAllocations]; [rset commit]; } }
    };
#else
    auto clear_rset = [&]() {};
#endif
    try {
      res.skipped_large_passes = encode_gpu_sampling(stream, arena, upload_off, in, out);
      stream.commit_and_wait();
    } catch (...) { stream.abort(); clear_rset(); throw; }
    clear_rset();

    const auto* tp = static_cast<const std::uint32_t*>(arena.shared_ptr(0ULL));
    const auto* ap = static_cast<const std::uint32_t*>(arena.shared_ptr(out_b));
    res.tokens.reserve(R); res.accepted.reserve(R);
    for (std::uint32_t r = 0u; r < R; ++r) { res.tokens.push_back(tp[r]); res.accepted.push_back(ap[r]); }
  }
  return res;
}

}  // namespace oxil::metal
