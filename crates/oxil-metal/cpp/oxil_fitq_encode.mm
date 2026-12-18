#import "oxil_fitq_encode.hpp"
#import "oxil_context.hpp"
#import "shaders/fitq_encode.hpp"

#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace oxil::metal {

namespace {

constexpr std::size_t kMaxChunkTiles = 16384;

std::size_t tile_words_for_code(std::uint32_t code_id) {
  switch (code_id) {
    case 0: return 16;
    case 1: return 20;
    case 2: return 24;
    case 3: return 28;
    case 4: return 32;
    case 5: return 40;
    case 6: return 48;
    default:
      throw std::runtime_error("oxil_metal_fitq_encode_tiles: invalid code_id");
  }
}

struct FitqEncodeParams {
  std::uint32_t n_tiles;
  std::uint32_t code_id;
  std::uint32_t effort_id;
  std::uint32_t _pad;
};

struct FitqEncodeScratch {
  std::mutex mu;
  id<MTLBuffer> tgt_buf = nil;
  id<MTLBuffer> wgt_buf = nil;
  id<MTLBuffer> out_buf = nil;
  std::size_t cap_tiles = 0;

  void ensure(id<MTLDevice> dev, std::size_t n_tiles) {
    if (n_tiles <= cap_tiles && tgt_buf && wgt_buf && out_buf) return;
    std::size_t want = std::max<std::size_t>(n_tiles, 1024);
    want = std::min<std::size_t>(want, kMaxChunkTiles);
    tgt_buf = [dev newBufferWithLength:want * 256 * sizeof(float)
                               options:MTLResourceStorageModeShared];
    wgt_buf = [dev newBufferWithLength:want * 64 * sizeof(float)
                               options:MTLResourceStorageModeShared];
    out_buf = [dev newBufferWithLength:want * 48 * sizeof(std::uint32_t)
                               options:MTLResourceStorageModeShared];
    if (!tgt_buf || !wgt_buf || !out_buf) {
      tgt_buf = nil;
      wgt_buf = nil;
      out_buf = nil;
      cap_tiles = 0;
      throw std::runtime_error("oxil_metal_fitq_encode_tiles: MTLBuffer allocation failed");
    }
    cap_tiles = want;
  }
};

FitqEncodeScratch& scratch_state() {
  static FitqEncodeScratch* s = new FitqEncodeScratch();
  return *s;
}

}  // namespace

void oxil_metal_fitq_encode_tiles(
    std::uint32_t code_id,
    std::uint32_t effort_id,
    rust::Slice<const float> targets,
    rust::Slice<const float> weights,
    rust::Slice<std::uint32_t> out_words) {
  if (code_id > 6 || effort_id > 2) {
    throw std::runtime_error("oxil_metal_fitq_encode_tiles: invalid code_id or effort_id");
  }
  const std::size_t tw = tile_words_for_code(code_id);
  if (targets.size() % 256 != 0) {
    throw std::runtime_error("oxil_metal_fitq_encode_tiles: targets length not a multiple of 256");
  }
  const std::size_t n_tiles = targets.size() / 256;
  if (weights.size() != n_tiles * 64 || out_words.size() != n_tiles * tw) {
    throw std::runtime_error("oxil_metal_fitq_encode_tiles: slice length mismatch");
  }
  if (n_tiles == 0) return;

  for (std::size_t i = 0; i < targets.size(); ++i) {
    if (!std::isfinite(targets[i])) {
      throw std::runtime_error("oxil_metal_fitq_encode_tiles: non-finite target value");
    }
  }
  for (std::size_t i = 0; i < weights.size(); ++i) {
    if (!std::isfinite(weights[i]) || weights[i] < 0.0f) {
      throw std::runtime_error("oxil_metal_fitq_encode_tiles: non-finite or negative step weight");
    }
  }

  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    id<MTLCommandQueue> queue = ctx.queue_m3();
    if (!dev || !queue) {
      throw std::runtime_error("oxil_metal_fitq_encode_tiles: Metal device/queue unavailable");
    }

    const bool use_high = (effort_id == 2);
    const char* fn_name = use_high ? "oxil_fitq_encode_high" : "oxil_fitq_encode_std";
    const std::string key = use_high ? "fitq_encode_high_v5" : "fitq_encode_std_v5";
    id<MTLComputePipelineState> pso =
        ctx.get_pipeline(key, shaders::kFitqEncodeShader, fn_name, 31);
    if (!pso) {
      throw std::runtime_error("oxil_metal_fitq_encode_tiles: failed to compile Metal pipeline");
    }
    if (pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 128) {
      throw std::runtime_error(
          "oxil_metal_fitq_encode_tiles: unsupported GPU SIMD/threadgroup geometry");
    }
    ctx.flush_binary_archive();

    auto& sc = scratch_state();
    std::lock_guard<std::mutex> lock(sc.mu);
    const std::size_t max_cb_tiles =
        (effort_id == 2 || code_id == 2) ? 2048 : ((code_id == 1) ? 4096 : kMaxChunkTiles);
    const std::size_t chunk_cap = std::min<std::size_t>(n_tiles, max_cb_tiles);
    sc.ensure(dev, chunk_cap);

    std::size_t offset = 0;
    while (offset < n_tiles) {
      const std::size_t batch =
          std::min<std::size_t>(n_tiles - offset, std::min(sc.cap_tiles, max_cb_tiles));
      std::memcpy(
          sc.tgt_buf.contents,
          targets.data() + offset * 256,
          batch * 256 * sizeof(float));
      std::memcpy(
          sc.wgt_buf.contents,
          weights.data() + offset * 64,
          batch * 64 * sizeof(float));

      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (!cb) {
        throw std::runtime_error("oxil_metal_fitq_encode_tiles: commandBuffer creation failed");
      }
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      if (!enc) {
        throw std::runtime_error("oxil_metal_fitq_encode_tiles: computeCommandEncoder failed");
      }
      [enc setComputePipelineState:pso];
      [enc setBuffer:sc.tgt_buf offset:0 atIndex:0];
      [enc setBuffer:sc.wgt_buf offset:0 atIndex:1];
      [enc setBuffer:sc.out_buf offset:0 atIndex:2];
      FitqEncodeParams params{
          static_cast<std::uint32_t>(batch), code_id, effort_id, 0u};
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        NSString* err = cb.error ? cb.error.localizedDescription : nil;
        const char* msg = (err && err.UTF8String) ? err.UTF8String : "unknown GPU error";
        throw std::runtime_error(
            std::string("oxil_metal_fitq_encode_tiles GPU execution failed: ") + msg);
      }

      std::memcpy(
          out_words.data() + offset * tw,
          sc.out_buf.contents,
          batch * tw * sizeof(std::uint32_t));
      offset += batch;
    }
  }
}

}  // namespace oxil::metal
