#import "oxil_fitq_encode.hpp"
#import "oxil_context.hpp"
#import "shaders/fitq_encode.hpp"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <cmath>
#include <cstring>
#include <limits>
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
    case 7: return 12;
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
  id<MTLBuffer> tgt_buf[2] = {nil, nil};
  id<MTLBuffer> wgt_buf[2] = {nil, nil};
  id<MTLBuffer> out_buf[2] = {nil, nil};
  std::size_t cap_tiles = 0;

  void ensure(id<MTLDevice> dev, std::size_t n_tiles) {
    if (n_tiles <= cap_tiles && tgt_buf[0] && tgt_buf[1]) return;
    std::size_t want = std::max<std::size_t>(n_tiles, 1024);
    want = std::min<std::size_t>(want, kMaxChunkTiles);
    for (int s = 0; s < 2; ++s) {
      tgt_buf[s] = [dev newBufferWithLength:want * 256 * sizeof(float)
                                    options:MTLResourceStorageModeShared];
      wgt_buf[s] = [dev newBufferWithLength:want * 64 * sizeof(float)
                                    options:MTLResourceStorageModeShared];
      out_buf[s] = [dev newBufferWithLength:want * 48 * sizeof(std::uint32_t)
                                    options:MTLResourceStorageModeShared];
      if (!tgt_buf[s] || !wgt_buf[s] || !out_buf[s]) {
        for (int k = 0; k < 2; ++k) {
          tgt_buf[k] = nil;
          wgt_buf[k] = nil;
          out_buf[k] = nil;
        }
        cap_tiles = 0;
        throw std::runtime_error("oxil_metal_fitq_encode_tiles: MTLBuffer allocation failed");
      }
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
  if (code_id > 7 || effort_id > 2) {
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
    const std::string fn_name =
        "oxil_fitq_encode_c" + std::to_string(code_id) + (use_high ? "_high" : "_std");
    const std::string key =
        "fitq_encode_c" + std::to_string(code_id) + (use_high ? "_high_v9" : "_std_v9");
    id<MTLComputePipelineState> pso =
        ctx.get_pipeline(key, shaders::kFitqEncodeShader, fn_name.c_str(), 31);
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
        (effort_id == 2)
            ? ((code_id == 2) ? 2048 : 4096)
            : ((code_id == 2) ? 4096 : ((code_id == 1) ? 8192 : kMaxChunkTiles));
    const std::size_t chunk_cap = std::min<std::size_t>(n_tiles, max_cb_tiles);
    sc.ensure(dev, chunk_cap);

    // Double-buffered async CB submission: overlaps CPU staging & readback with GPU beam search.
    auto submit_chunk = [&](int slot, std::size_t off, std::size_t batch) -> id<MTLCommandBuffer> {
      std::memcpy(
          sc.tgt_buf[slot].contents,
          targets.data() + off * 256,
          batch * 256 * sizeof(float));
      std::memcpy(
          sc.wgt_buf[slot].contents,
          weights.data() + off * 64,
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
      [enc setBuffer:sc.tgt_buf[slot] offset:0 atIndex:0];
      [enc setBuffer:sc.wgt_buf[slot] offset:0 atIndex:1];
      [enc setBuffer:sc.out_buf[slot] offset:0 atIndex:2];
      FitqEncodeParams params{
          static_cast<std::uint32_t>(batch), code_id, effort_id, 0u};
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(batch, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [enc endEncoding];
      [cb commit];
      return cb;
    };

    auto finish_chunk = [&](int slot, id<MTLCommandBuffer> cb, std::size_t off, std::size_t batch) {
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        NSString* err = cb.error ? cb.error.localizedDescription : nil;
        const char* msg = (err && err.UTF8String) ? err.UTF8String : "unknown GPU error";
        throw std::runtime_error(
            std::string("oxil_metal_fitq_encode_tiles GPU execution failed: ") + msg);
      }
      std::memcpy(
          out_words.data() + off * tw,
          sc.out_buf[slot].contents,
          batch * tw * sizeof(std::uint32_t));
    };

    const std::size_t step_max = std::min(sc.cap_tiles, max_cb_tiles);
    std::size_t offset = 0;
    int cur_slot = 0;
    std::size_t prev_off = 0, prev_batch = 0;
    id<MTLCommandBuffer> prev_cb = nil;
    id<MTLCommandBuffer> cur_cb = nil;
    int prev_slot = 0;

    try {
      while (offset < n_tiles) {
        const std::size_t batch = std::min<std::size_t>(n_tiles - offset, step_max);
        cur_cb = submit_chunk(cur_slot, offset, batch);
        if (prev_cb) {
          id<MTLCommandBuffer> done_cb = prev_cb;
          prev_cb = nil;
          finish_chunk(prev_slot, done_cb, prev_off, prev_batch);
        }
        prev_cb = cur_cb;
        cur_cb = nil;
        prev_slot = cur_slot;
        prev_off = offset;
        prev_batch = batch;
        cur_slot ^= 1;
        offset += batch;
      }
      if (prev_cb) {
        id<MTLCommandBuffer> done_cb = prev_cb;
        prev_cb = nil;
        finish_chunk(prev_slot, done_cb, prev_off, prev_batch);
      }
    } catch (...) {
      if (prev_cb) [prev_cb waitUntilCompleted];
      if (cur_cb) [cur_cb waitUntilCompleted];
      throw;
    }
  }
}

void oxil_blas_sgemm_f32(
    bool trans_a,
    bool trans_b,
    std::uint32_t m,
    std::uint32_t n,
    std::uint32_t k,
    float alpha,
    rust::Slice<const float> a,
    std::uint32_t lda,
    rust::Slice<const float> b,
    std::uint32_t ldb,
    float beta,
    rust::Slice<float> c,
    std::uint32_t ldc) {
  if (m == 0u || n == 0u) return;
  constexpr std::uint32_t kMaxInt = static_cast<std::uint32_t>(std::numeric_limits<int>::max());
  if (m > kMaxInt || n > kMaxInt || k > kMaxInt || lda > kMaxInt || ldb > kMaxInt || ldc > kMaxInt) {
    throw std::runtime_error("oxil_blas_sgemm_f32: dimension exceeds INT_MAX");
  }
  if (ldc < n || (std::size_t(m) - 1u) * std::size_t(ldc) + n > c.size()) {
    throw std::runtime_error("oxil_blas_sgemm_f32: invalid C stride or slice bounds");
  }
  if (k == 0u) {
    for (std::uint32_t r = 0u; r < m; ++r) {
      float* row = c.data() + std::size_t(r) * std::size_t(ldc);
      if (beta == 0.0f) {
        std::memset(row, 0, std::size_t(n) * sizeof(float));
      } else if (beta != 1.0f) {
        for (std::uint32_t col = 0u; col < n; ++col) row[col] *= beta;
      }
    }
    return;
  }
  const std::size_t a_rows = trans_a ? k : m;
  const std::size_t a_cols = trans_a ? m : k;
  const std::size_t b_rows = trans_b ? n : k;
  const std::size_t b_cols = trans_b ? k : n;
  if (lda < a_cols || ldb < b_cols) {
    throw std::runtime_error("oxil_blas_sgemm_f32: invalid leading dimension");
  }
  if ((a_rows - 1u) * std::size_t(lda) + a_cols > a.size() ||
      (b_rows - 1u) * std::size_t(ldb) + b_cols > b.size()) {
    throw std::runtime_error("oxil_blas_sgemm_f32: slice out of bounds");
  }
  cblas_sgemm(
      CblasRowMajor,
      trans_a ? CblasTrans : CblasNoTrans,
      trans_b ? CblasTrans : CblasNoTrans,
      static_cast<int>(m),
      static_cast<int>(n),
      static_cast<int>(k),
      alpha,
      a.data(),
      static_cast<int>(lda),
      b.data(),
      static_cast<int>(ldb),
      beta,
      c.data(),
      static_cast<int>(ldc));
}

}  // namespace oxil::metal
