// FP8 E4M3FN safetensors load-time conversion (parallel GCD -> exact gs=64 affine Q8),
// zero-copy GGML dense linear dispatch, GGML token embedding lookup, and F32->BF16 norm
// conversion for OXIL's Universal Direct Metal 4 Transformer engine.

#include "oxil_ggml.hpp"
#include "oxil_univ_runtime.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"
#include "shaders/ggml/ggml_tile.hpp"
#include "shaders/univ_ggml_embed.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <mutex>
#include <stdexcept>
#include <string>

namespace oxil::metal {

namespace {

constexpr std::size_t kUnivGgmlTileWBytes = 24ULL << 20;  // 24 MiB reusable BF16 weight tile
constexpr std::size_t kUnivGgmlTileYBytes = 16ULL << 20;  // 16 MiB reusable tile output

struct UnivGgmlLinearParamsHost {
  std::uint32_t T, N, K, ggml_type, apply_relu2, out_f32;
  float clamp_scale, inv_clamp_scale;
};

struct UnivGgmlDequantTileParamsHost {
  std::uint32_t row_start, n_rows, K, ggml_type;
};

struct UnivGgmlScatterColsParamsHost {
  std::uint32_t T, n_tile, n_total, col_start, is_f32, pad0;
};

struct UnivGgmlEmbedParamsHost {
  std::uint32_t M, H, ggml_type, weightless_norm;
  float eps, embed_scale;
  std::uint32_t pad0, pad1;
};

struct UnivDfGgmlEmbedParamsHost {
  std::uint32_t anchor_id, mask_id, block_size, H, ggml_type, pad0, pad1, pad2;
};

struct UnivEmbedParamsCompat {
  std::uint32_t M, H, bits, gs, is_f16, weightless_norm;
  float eps, embed_scale;
};

struct UnivDfEmbedParamsCompat {
  std::uint32_t anchor_id, mask_id, block_size, H, bits, gs, is_f16, pad;
};

inline std::uint16_t f32_to_bf16_u(float v) noexcept {
  std::uint32_t u = 0u;
  std::memcpy(&u, &v, 4u);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return static_cast<std::uint16_t>(u >> 16u);
}

// Exact IEEE-like FP8 E4M3FN (`torch.float8_e4m3fn`) lookup table (`NaN -> 0.0f`).
const float* fp8_e4m3_lut() noexcept {
  static const float* kLut = []() {
    static float t[256];
    for (int i = 0; i < 256; ++i) {
      const float sign = (i & 0x80) ? -1.0f : 1.0f;
      const int exp = (i >> 3) & 0x0F;
      const int mant = i & 0x07;
      if (exp == 0) {
        t[i] = sign * std::ldexp(static_cast<float>(mant), -9);
      } else if (exp == 15 && mant == 7) {
        t[i] = 0.0f;
      } else {
        t[i] = sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
      }
    }
    return t;
  }();
  return kLut;
}

inline float load_fp8_scale(const void* base, std::size_t idx, std::uint32_t dtype) noexcept {
  if (!base) return 1.0f;
  if (dtype == 0u) {
    float f = 1.0f;
    std::memcpy(&f, static_cast<const char*>(base) + idx * 4u, 4u);
    return f;
  }
  std::uint16_t u = 0u;
  std::memcpy(&u, static_cast<const char*>(base) + idx * 2u, 2u);
  return oxil_half_to_f32_cpu(u, dtype == 1u);
}

id<MTLComputePipelineState> univ_ggml_scatter_cols_pso() {
  static std::mutex mu;
  static id<MTLComputePipelineState> cached = nil;
  std::lock_guard<std::mutex> lk(mu);
  if (cached != nil) return cached;
  const std::string tile_src = build_ggml_tile_source(8);
  cached = OxilContext::instance().get_pipeline(
      "ggml_scatter_cols_v2", tile_src.c_str(), "oxil_ggml_scatter_cols", 31u);
  return cached;
}

bool univ_ggml_fused_gemm_disabled() noexcept {
  static const bool disabled = []() {
    const char* v = std::getenv("OXIL_GGML_FUSED_GEMM");
    return v != nullptr && v[0] == '0';
  }();
  return disabled;
}

}  // namespace

void univ_ensure_ggml_tile_buffers(UnivEngineImpl& eng, id<MTLDevice> dev) {
  if (!eng.ggml_tile_w_buf) {
    eng.ggml_tile_w_buf = [dev newBufferWithLength:kUnivGgmlTileWBytes
                                           options:MTLResourceStorageModeShared];
    if (!eng.ggml_tile_w_buf) {
      throw std::runtime_error("oxil-metal univ: 24 MiB GGML BF16 tile buffer alloc failed");
    }
    eng.owned_bufs.push_back(eng.ggml_tile_w_buf);
  }
  if (!eng.ggml_tile_y_buf) {
    eng.ggml_tile_y_buf = [dev newBufferWithLength:kUnivGgmlTileYBytes
                                           options:MTLResourceStorageModeShared];
    if (!eng.ggml_tile_y_buf) {
      throw std::runtime_error("oxil-metal univ: 16 MiB GGML output tile buffer alloc failed");
    }
    eng.owned_bufs.push_back(eng.ggml_tile_y_buf);
  }
}

bool try_map_univ_fp8_linear(
    std::vector<UnivShardMap>& shards,
    id<MTLDevice> dev,
    const UnivLinearDesc& d,
    UnivGpuLinear& out) {
  if (!d.present || d.weight_format != 1u) return false;
  if (d.rows == 0u || d.cols == 0u || d.w_shard >= shards.size()) {
    throw std::runtime_error("oxil-metal univ: invalid FP8 linear descriptor");
  }
  UnivShardMap& w_sm = shards[d.w_shard];
  const std::uint64_t w_raw_bytes = std::uint64_t(d.rows) * std::uint64_t(d.cols);
  if (!w_sm.mmap_ptr || d.w_off > w_sm.mmap_len || w_raw_bytes > w_sm.mmap_len - d.w_off) {
    throw std::runtime_error("oxil-metal univ: FP8 weight slice exceeds shard length");
  }

  const bool has_scale = (d.scale_block_r > 0u && d.scale_block_c > 0u);
  const std::uint32_t br = has_scale ? d.scale_block_r : d.rows;
  const std::uint32_t bc = has_scale ? d.scale_block_c : d.cols;
  const std::uint32_t sc_rows = has_scale ? ((d.rows + br - 1u) / br) : 1u;
  const std::uint32_t sc_cols = has_scale ? ((d.cols + bc - 1u) / bc) : 1u;
  const std::size_t sc_elem_b = (d.scale_dtype == 0u) ? 4u : 2u;
  const void* scale_ptr = nullptr;
  if (has_scale) {
    if (d.s_shard >= shards.size()) {
      throw std::runtime_error("oxil-metal univ: FP8 scale shard index out of bounds");
    }
    const UnivShardMap& s_sm = shards[d.s_shard];
    const std::uint64_t s_bytes = std::uint64_t(sc_rows) * std::uint64_t(sc_cols) * sc_elem_b;
    if (!s_sm.mmap_ptr || d.s_off > s_sm.mmap_len || s_bytes > s_sm.mmap_len - d.s_off) {
      throw std::runtime_error("oxil-metal univ: FP8 scale slice exceeds shard length");
    }
    scale_ptr = static_cast<const char*>(s_sm.mmap_ptr) + d.s_off;
  }

  const auto* src = reinterpret_cast<const std::uint8_t*>(
      static_cast<const char*>(w_sm.mmap_ptr) + d.w_off);
  const float* lut = fp8_e4m3_lut();
  const std::uint32_t rows = d.rows;
  const std::uint32_t cols = d.cols;
  const std::uint32_t sc_dtype = d.scale_dtype;

  // Prefer exact gs=64 affine Q8 (30x finer mantissa than FP8 E4M3's 3-bit mantissa, ~1.06 B/w,
  // inherits all Metal 3/4 + M5 NAX Q8 kernels). Fall back to dense BF16 if cols % 64 != 0.
  if ((cols % 64u) != 0u) {
    const std::uint64_t bf_bytes = std::uint64_t(rows) * std::uint64_t(cols) * 2ULL;
    const std::size_t total = static_cast<std::size_t>((bf_bytes + 16383ULL) & ~16383ULL);
    id<MTLBuffer> buf = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("oxil-metal univ: FP8->BF16 buffer alloc failed");
    auto* dst = static_cast<std::uint16_t*>(buf.contents);
    dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
      const std::uint8_t* srow = src + r * std::size_t(cols);
      std::uint16_t* drow = dst + r * std::size_t(cols);
      const std::size_t sr = r / br;
      for (std::uint32_t c = 0u; c < cols; ++c) {
        const float sc = has_scale ? load_fp8_scale(scale_ptr, sr * sc_cols + (c / bc), sc_dtype) : 1.0f;
        drow[c] = f32_to_bf16_u(lut[srow[c]] * sc);
      }
    });
    OxilContext::instance().pin_weight_buffer(buf);
    w_sm.straddle_bufs.push_back(buf);
    out = UnivGpuLinear{};
    out.present = true;
    out.rows = rows;
    out.cols = cols;
    out.bits = 0u;
    out.gs = 0u;
    out.is_f16 = false;
    out.w = OxilArena::wrap(buf, 0u, bf_bytes);
    return true;
  }

  constexpr std::uint32_t kGs = 64u;
  const std::uint32_t ng = cols / kGs;
  const std::uint64_t w_bytes = std::uint64_t(rows) * std::uint64_t(cols);
  const std::uint64_t sb_bytes = std::uint64_t(rows) * std::uint64_t(ng) * 2ULL;
  const std::size_t off_s = static_cast<std::size_t>((w_bytes + 127ULL) & ~127ULL);
  const std::size_t off_b = static_cast<std::size_t>((off_s + sb_bytes + 127ULL) & ~127ULL);
  const std::size_t total = ((off_b + static_cast<std::size_t>(sb_bytes) + 16383u) & ~std::size_t(16383u));

  id<MTLBuffer> buf = [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
  if (!buf) throw std::runtime_error("oxil-metal univ: FP8->Q8 buffer alloc failed");
  auto* dst_w = static_cast<std::uint8_t*>(buf.contents);
  auto* dst_s = reinterpret_cast<std::uint16_t*>(dst_w + off_s);
  auto* dst_b = reinterpret_cast<std::uint16_t*>(dst_w + off_b);

  dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
    const std::uint8_t* srow = src + r * std::size_t(cols);
    std::uint8_t* wrow = dst_w + r * std::size_t(cols);
    std::uint16_t* sc_row = dst_s + r * std::size_t(ng);
    std::uint16_t* bi_row = dst_b + r * std::size_t(ng);
    const std::size_t sr = r / br;
    float vals[kGs];
    for (std::uint32_t g = 0u; g < ng; ++g) {
      const std::uint32_t base = g * kGs;
      float lo = 0.0f, hi = 0.0f;
      for (std::uint32_t i = 0u; i < kGs; ++i) {
        const std::uint32_t c = base + i;
        const float sc = has_scale ? load_fp8_scale(scale_ptr, sr * sc_cols + (c / bc), sc_dtype) : 1.0f;
        const float v = lut[srow[c]] * sc;
        vals[i] = v;
        if (i == 0u) { lo = v; hi = v; }
        else { if (v < lo) lo = v; if (v > hi) hi = v; }
      }
      const float span = hi - lo;
      const float scale = (span > 0.0f) ? (span / 255.0f) : 0.0f;
      const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
      sc_row[g] = f32_to_bf16_u(scale);
      bi_row[g] = f32_to_bf16_u(lo);
      std::uint8_t* wp = wrow + base;
      for (std::uint32_t i = 0u; i < kGs; ++i) {
        wp[i] = static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::rint((vals[i] - lo) * inv)), 0, 255));
      }
    }
  });

  OxilContext::instance().pin_weight_buffer(buf);
  w_sm.straddle_bufs.push_back(buf);
  out = UnivGpuLinear{};
  out.present = true;
  out.rows = rows;
  out.cols = cols;
  out.bits = 8u;
  out.gs = kGs;
  out.is_f16 = false;
  out.w = OxilArena::wrap(buf, 0u, w_bytes);
  out.s = OxilArena::wrap(buf, off_s, sb_bytes);
  out.b = OxilArena::wrap(buf, off_b, sb_bytes);
  return true;
}

UnivGpuLinear finish_univ_ggml_linear(
    UnivEngineImpl& eng, id<MTLDevice> dev, const UnivLinearDesc& d, const BufRef& w_ref) {
  const std::size_t row_b = oxil_ggml_row_bytes_cpu(d.ggml_type, d.cols);
  if (row_b == 0u || (d.cols % 32u) != 0u) {
    throw std::runtime_error(
        "oxil-metal univ: unsupported GGML linear type=" + std::to_string(d.ggml_type) +
        " or cols=" + std::to_string(d.cols));
  }
  (void)m5_ggml_type_psos(d.ggml_type);
  univ_ensure_ggml_tile_buffers(eng, dev);
  UnivGpuLinear out{};
  out.present = true;
  out.rows = d.rows;
  out.cols = d.cols;
  out.bits = 0u;
  out.gs = 0u;
  out.is_f16 = false;
  out.is_ggml = true;
  out.ggml_type = d.ggml_type;
  out.w = w_ref;
  out.s = OxilArena::wrap(eng.ggml_tile_w_buf, 0u, kUnivGgmlTileWBytes);
  out.b = OxilArena::wrap(eng.ggml_tile_y_buf, 0u, kUnivGgmlTileYBytes);
  return out;
}

UnivGpuNorm map_univ_f32_norm_to_bf16(
    std::vector<UnivShardMap>& shards,
    id<MTLDevice> dev,
    const UnivBufDesc& d,
    std::uint32_t elems) {
  UnivGpuNorm out{};
  out.present = d.present;
  out.is_f16 = false;
  if (!d.present) return out;
  if (d.shard >= shards.size()) {
    throw std::runtime_error("oxil-metal univ: F32 norm shard out of bounds");
  }
  UnivShardMap& sm = shards[d.shard];
  const std::uint64_t src_bytes = std::uint64_t(elems) * 4ULL;
  if (!sm.mmap_ptr || d.off > sm.mmap_len || src_bytes > sm.mmap_len - d.off) {
    throw std::runtime_error("oxil-metal univ: F32 norm slice out of bounds");
  }
  const std::size_t dst_bytes = std::size_t(elems) * 2u;
  const std::size_t alloc_sz = std::max<std::size_t>((dst_bytes + 127u) & ~std::size_t(127u), 256u);
  id<MTLBuffer> buf = [dev newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
  if (!buf) throw std::runtime_error("oxil-metal univ: F32->BF16 norm alloc failed");
  const auto* src = reinterpret_cast<const float*>(static_cast<const char*>(sm.mmap_ptr) + d.off);
  auto* dst = static_cast<std::uint16_t*>(buf.contents);
  for (std::uint32_t i = 0u; i < elems; ++i) dst[i] = f32_to_bf16_u(src[i]);
  OxilContext::instance().pin_weight_buffer(buf);
  sm.straddle_bufs.push_back(buf);
  out.buf = OxilArena::wrap(buf, 0u, dst_bytes);
  return out;
}

void univ_compile_ggml_embed_psos(UnivEngineImpl& eng) {
  if (!eng.embed_tokens.present || !eng.embed_tokens.is_ggml) return;
  auto& ctx = OxilContext::instance();
  const std::uint32_t gt = eng.embed_tokens.ggml_type;
  const std::string sfx = "_v1_t" + std::to_string(gt);
  const std::string src = build_univ_ggml_embed_source(static_cast<int>(gt));
  eng.psos.embed_ggml = ctx.get_pipeline("univ_embed_ggml" + sfx, src.c_str(), "univ_embed_ggml_tokens", 31u);
  if (eng.dflash.enabled) {
    eng.psos.df_embed_ggml =
        ctx.get_pipeline("univ_df_embed_ggml" + sfx, src.c_str(), "univ_df_embed_ggml_block", 31u);
    eng.psos.df_embed_ggml_indirect =
        ctx.get_pipeline("univ_df_embed_ggml_ind" + sfx, src.c_str(), "univ_df_embed_ggml_indirect", 31u);
  }
}

void encode_univ_ggml_linear(
    OxilCommandStream& stream,
    OxilArena& arena,
    const BufRef& x,
    const UnivGpuLinear& lin,
    const BufRef& y,
    std::uint32_t m,
    const BufRef* prescaled_x,
    const BufRef* prescaled_unscale) {
  const std::uint32_t gt = lin.ggml_type;
  const auto& tp = m5_ggml_type_psos(gt);
  const bool use_nax_tile =
      stream.using_metal4() && OxilContext::instance().caps().has_metal4_nax;
  const bool use_fused_mma =
      !use_nax_tile && !univ_ggml_fused_gemm_disabled() &&
      (m >= 8u) && (m <= 192u) && ((lin.cols % 64u) == 0u) && (tp.gemm_mma != nil);
  if (use_fused_mma) {
    const UnivGgmlLinearParamsHost gp{m, lin.rows, lin.cols, gt, 0u, 0u, 0.0f, 0.0f};
    stream.set_pipeline(tp.gemm_mma);
    stream.set_buffer(x, 0u);
    stream.set_buffer(lin.w, 1u);
    stream.set_buffer(y, 2u);
    stream.set_bytes(&gp, sizeof(gp), 3u);
    stream.dispatch(
        MTLSizeMake((lin.rows + 63u) / 64u, (m + 31u) / 32u, 1u),
        MTLSizeMake(128u, 1u, 1u));
    return;
  }

  const bool use_tile_gemm =
      (m >= 16u) && (lin.rows >= 64u) && ((lin.cols % 64u) == 0u) &&
      (lin.s.mtl_buf != 0u) && (lin.b.mtl_buf != 0u);
  if (!use_tile_gemm) {
    const UnivGgmlLinearParamsHost gp{m, lin.rows, lin.cols, gt, 0u, 0u, 0.0f, 0.0f};
    if (m == 1u) {
      if (lin.rows >= 256u) {
        stream.set_pipeline(tp.gemv);
        stream.set_buffer(x, 0u);
        stream.set_buffer(lin.w, 1u);
        stream.set_buffer(y, 2u);
        stream.set_bytes(&gp, sizeof(gp), 3u);
        stream.dispatch(MTLSizeMake((lin.rows + 15u) / 16u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
      } else {
        stream.set_pipeline(tp.gemv_r1);
        stream.set_buffer(x, 0u);
        stream.set_buffer(lin.w, 1u);
        stream.set_buffer(y, 2u);
        stream.set_bytes(&gp, sizeof(gp), 3u);
        stream.dispatch(MTLSizeMake((lin.rows + 3u) / 4u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
      }
    } else {
      stream.set_pipeline(tp.gemv_t4);
      stream.set_buffer(x, 0u);
      stream.set_buffer(lin.w, 1u);
      stream.set_buffer(y, 2u);
      stream.set_bytes(&gp, sizeof(gp), 3u);
      stream.dispatch(
          MTLSizeMake((lin.rows + 3u) / 4u, (m + 3u) / 4u, 1u),
          MTLSizeMake(128u, 1u, 1u));
    }
    return;
  }

  const std::size_t bf16_row_b = std::size_t(lin.cols) * 2u;
  const std::uint32_t max_rows_w = static_cast<std::uint32_t>(kUnivGgmlTileWBytes / bf16_row_b);
  const std::uint32_t max_rows_y =
      static_cast<std::uint32_t>(kUnivGgmlTileYBytes / (std::size_t(m) * 2u));
  const std::uint32_t max_tile_raw = std::min<std::uint32_t>(max_rows_w, max_rows_y);
  const std::uint32_t max_tile = std::max<std::uint32_t>(64u, max_tile_raw & ~63u);

  if (lin.rows <= max_rows_w) {
    const UnivGgmlDequantTileParamsHost dp{0u, lin.rows, lin.cols, gt};
    stream.set_pipeline(tp.dequant_to_bf16);
    stream.set_buffer(lin.w, 0u);
    stream.set_buffer(lin.s, 1u);
    stream.set_bytes(&dp, sizeof(dp), 2u);
    stream.dispatch(MTLSizeMake((lin.rows + 15u) / 16u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.barrier();

    encode_dense_bf16_auto(
        stream, arena, x, lin.s, y, m, lin.rows, lin.cols, prescaled_x, prescaled_unscale, 0u);
    stream.barrier();
    return;
  }

  id<MTLComputePipelineState> scatter_pso = univ_ggml_scatter_cols_pso();
  for (std::uint32_t r0 = 0u; r0 < lin.rows; r0 += max_tile) {
    const std::uint32_t n_tile = std::min<std::uint32_t>(max_tile, lin.rows - r0);
    const UnivGgmlDequantTileParamsHost dp{r0, n_tile, lin.cols, gt};
    stream.set_pipeline(tp.dequant_to_bf16);
    stream.set_buffer(lin.w, 0u);
    stream.set_buffer(lin.s, 1u);
    stream.set_bytes(&dp, sizeof(dp), 2u);
    stream.dispatch(MTLSizeMake((n_tile + 15u) / 16u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.barrier();

    encode_dense_bf16_auto(
        stream, arena, x, lin.s, lin.b, m, n_tile, lin.cols, prescaled_x, prescaled_unscale, 0u);
    stream.barrier();

    const UnivGgmlScatterColsParamsHost sp{m, n_tile, lin.rows, r0, 0u, 0u};
    stream.set_pipeline(scatter_pso);
    stream.set_buffer(lin.b, 0u);
    stream.set_buffer(y, 1u);
    stream.set_bytes(&sp, sizeof(sp), 2u);
    stream.dispatch(MTLSizeMake((n_tile + 255u) / 256u, m, 1u), MTLSizeMake(256u, 1u, 1u));
    stream.barrier();
  }
}

void encode_univ_embed(
    OxilCommandStream& stream,
    const UnivEngineImpl& eng,
    const BufRef& tok_ref,
    const BufRef& out_h,
    std::uint32_t m) {
  if (eng.embed_tokens.is_ggml) {
    const UnivGgmlEmbedParamsHost ep{
        m, eng.hidden_size, eng.embed_tokens.ggml_type,
        eng.norm_embed_weightless ? 1u : 0u, eng.rms_norm_eps, eng.embed_scale, 0u, 0u};
    stream.set_pipeline(eng.psos.embed_ggml);
    stream.set_buffer(tok_ref, 0u);
    stream.set_buffer(eng.embed_tokens.w, 1u);
    stream.set_buffer(out_h, 2u);
    stream.set_bytes(&ep, sizeof(ep), 3u);
    stream.dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
    return;
  }
  const UnivEmbedParamsCompat ep{
      m, eng.hidden_size, eng.embed_tokens.bits, eng.embed_tokens.gs,
      eng.embed_tokens.is_f16 ? 1u : 0u, eng.norm_embed_weightless ? 1u : 0u,
      eng.rms_norm_eps, eng.embed_scale};
  stream.set_pipeline(eng.psos.embed);
  stream.set_buffer(tok_ref, 0u);
  stream.set_buffer(eng.embed_tokens.w, 1u);
  stream.set_buffer(eng.embed_tokens.bits > 0u ? eng.embed_tokens.s : eng.embed_tokens.w, 2u);
  stream.set_buffer(eng.embed_tokens.bits > 0u ? eng.embed_tokens.b : eng.embed_tokens.w, 3u);
  stream.set_buffer(out_h, 4u);
  stream.set_bytes(&ep, sizeof(ep), 5u);
  stream.dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();
}

void encode_univ_df_embed(
    OxilCommandStream& stream,
    const UnivEngineImpl& eng,
    std::uint32_t anchor_id,
    std::uint32_t block_size,
    const BufRef& dst,
    const BufRef* ahead_state) {
  if (eng.embed_tokens.is_ggml) {
    const UnivDfGgmlEmbedParamsHost ep{
        anchor_id, eng.dflash.mask_token_id, block_size, eng.dflash.hidden_size,
        eng.embed_tokens.ggml_type, 0u, 0u, 0u};
    stream.set_pipeline(ahead_state ? eng.psos.df_embed_ggml_indirect : eng.psos.df_embed_ggml);
    stream.set_buffer(eng.embed_tokens.w, 0u);
    stream.set_buffer(dst, 1u);
    if (ahead_state) {
      stream.set_buffer(*ahead_state, 2u);
      stream.set_bytes(&ep, sizeof(ep), 3u);
    } else {
      stream.set_bytes(&ep, sizeof(ep), 2u);
    }
    stream.dispatch(MTLSizeMake(1, block_size, 1), MTLSizeMake(256, 1, 1));
    return;
  }
  const UnivDfEmbedParamsCompat ep{
      anchor_id, eng.dflash.mask_token_id, block_size, eng.dflash.hidden_size,
      eng.embed_tokens.bits, eng.embed_tokens.gs, eng.embed_tokens.is_f16 ? 1u : 0u, 0u};
  stream.set_pipeline(ahead_state ? eng.psos.df_embed_indirect : eng.psos.df_embed);
  stream.set_buffer(eng.embed_tokens.w, 0u);
  stream.set_buffer(eng.embed_tokens.bits > 0u ? eng.embed_tokens.s : eng.embed_tokens.w, 1u);
  stream.set_buffer(eng.embed_tokens.bits > 0u ? eng.embed_tokens.b : eng.embed_tokens.w, 2u);
  stream.set_buffer(dst, 3u);
  if (ahead_state) {
    stream.set_buffer(*ahead_state, 4u);
    stream.set_bytes(&ep, sizeof(ep), 5u);
  } else {
    stream.set_bytes(&ep, sizeof(ep), 4u);
  }
  stream.dispatch(MTLSizeMake(1, block_size, 1), MTLSizeMake(256, 1, 1));
}

}  // namespace oxil::metal
