// Shared model-agnostic GGML Metal 3/4 runtime: lazy compile-time per-type specialized PSOs,
// weight resolution, hybrid decode/prefill linear encoding, and stacked 3D GGML MoE setup.

#include "oxil_ggml.hpp"
#include "oxil_mistral5_runtime.hpp"

#include "oxil-metal/src/ffi.rs.h"
#include "shaders/ggml/ggml_gemm.hpp"
#include "shaders/ggml/ggml_gemv.hpp"
#include "shaders/ggml/ggml_tile.hpp"
#include "shaders/ggml/mistral5_moe_ggml.hpp"
#include "shaders/ggml/mistral5_moe_ggml_nax.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

float oxil_half_to_f32_cpu(std::uint16_t h, bool is_bf16) {
  float out = 0.0f;
  if (is_bf16) {
    const std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
    std::memcpy(&out, &u, sizeof(float));
    return out;
  }
  const std::uint32_t sign = (std::uint32_t(h) & 0x8000u) << 16u;
  const std::uint32_t exp = (h >> 10u) & 0x1Fu;
  const std::uint32_t mant = h & 0x3FFu;
  if (exp == 0u) {
    if (mant == 0u) {
      std::memcpy(&out, &sign, sizeof(float));
      return out;
    }
    const float f = std::ldexp(static_cast<float>(mant), -24);
    return (sign != 0u) ? -f : f;
  }
  const std::uint32_t bits =
      sign | ((exp == 31u ? 0xFFu : (exp + 112u)) << 23u) | (mant << 13u);
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

namespace {

constexpr std::size_t kGgmlTileWBytes = 24ULL << 20;  // 24 MiB reusable BF16 weight tile
constexpr std::size_t kGgmlTileYBytes = 16ULL << 20;  // 16 MiB reusable tile output (T<=512 x 4096 x 4B)
constexpr std::uint32_t kMaxGgmlTypeId = 40u;

inline BufRef mk_buf_g(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

struct GgmlLinearParamsHost {
  std::uint32_t T, N, K, ggml_type, apply_relu2, out_f32;
  float clamp_scale, inv_clamp_scale;
};

struct GgmlLmHeadArgmaxParamsHost {
  std::uint32_t T, V, K, n_blocks, ggml_type, pad0;
};

struct GgmlDequantTileParamsHost {
  std::uint32_t row_start, n_rows, K, ggml_type;
};

struct GgmlScatterColsParamsHost {
  std::uint32_t T, n_tile, n_total, col_start, is_f32, pad0;
};

void ensure_ggml_tile_buffers(Mistral5EngineImpl& eng, id<MTLDevice> dev) {
  if (!eng.ggml_tile_w_buf) {
    eng.ggml_tile_w_buf = [dev newBufferWithLength:kGgmlTileWBytes
                                           options:MTLResourceStorageModeShared];
    if (!eng.ggml_tile_w_buf) {
      throw std::runtime_error("oxil-metal ggml: 24 MiB BF16 tile buffer alloc failed");
    }
    eng.owned_weight_bufs.push_back(eng.ggml_tile_w_buf);
    eng.owned_weight_bytes += kGgmlTileWBytes;
  }
  if (!eng.ggml_tile_y_buf) {
    eng.ggml_tile_y_buf = [dev newBufferWithLength:kGgmlTileYBytes
                                           options:MTLResourceStorageModeShared];
    if (!eng.ggml_tile_y_buf) {
      throw std::runtime_error("oxil-metal ggml: 16 MiB tile output buffer alloc failed");
    }
    eng.owned_weight_bufs.push_back(eng.ggml_tile_y_buf);
    eng.owned_weight_bytes += kGgmlTileYBytes;
  }
}

struct GgmlTypePsoCache {
  std::mutex mu;
  std::atomic<bool> ready[kMaxGgmlTypeId]{};
  M5GgmlTypePsos entries[kMaxGgmlTypeId]{};
};

GgmlTypePsoCache& ggml_type_cache() {
  static auto* c = new GgmlTypePsoCache();
  return *c;
}

bool ggml_moe_nax_env_disabled() {
  const char* v = std::getenv("OXIL_GGML_MOE_NAX");
  return v != nullptr && v[0] == '0';
}

bool ggml_fused_gemm_env_disabled() {
  static const bool disabled = []() {
    const char* v = std::getenv("OXIL_GGML_FUSED_GEMM");
    return v != nullptr && v[0] == '0';
  }();
  return disabled;
}

}  // namespace

std::size_t oxil_ggml_row_bytes_cpu(std::uint32_t ggml_type, std::uint32_t cols) {
  auto div_ok = [&](std::uint32_t bs, std::size_t bsz) -> std::size_t {
    if (cols == 0u || (cols % bs) != 0u) return 0u;
    return std::size_t(cols / bs) * bsz;
  };
  switch (ggml_type) {
    case 0u:  return std::size_t(cols) * 4u;        // F32
    case 1u:  return std::size_t(cols) * 2u;        // F16
    case 30u: return std::size_t(cols) * 2u;        // BF16
    case 8u:  return div_ok(32u, 34u);              // Q8_0
    case 12u: return div_ok(256u, 144u);            // Q4_K
    case 13u: return div_ok(256u, 176u);            // Q5_K
    case 14u: return div_ok(256u, 210u);            // Q6_K
    case 16u: return div_ok(256u, 66u);             // IQ2_XXS
    case 17u: return div_ok(256u, 74u);             // IQ2_XS
    case 18u: return div_ok(256u, 98u);             // IQ3_XXS
    case 19u: return div_ok(256u, 50u);             // IQ1_S
    case 20u: return div_ok(32u, 18u);              // IQ4_NL
    case 21u: return div_ok(256u, 110u);            // IQ3_S
    case 22u: return div_ok(256u, 82u);             // IQ2_S
    case 23u: return div_ok(256u, 136u);            // IQ4_XS
    case 29u: return div_ok(256u, 56u);             // IQ1_M
    case 39u: return div_ok(32u, 17u);              // MXFP4
    default:  return 0u;
  }
}

const M5GgmlTypePsos& m5_ggml_type_psos(std::uint32_t ggml_type) {
  if (ggml_type >= kMaxGgmlTypeId || oxil_ggml_row_bytes_cpu(ggml_type, 256u) == 0u) {
    throw std::runtime_error("oxil-metal ggml: unsupported ggml_type=" + std::to_string(ggml_type));
  }
  auto& cache = ggml_type_cache();
  if (cache.ready[ggml_type].load(std::memory_order_acquire)) {
    return cache.entries[ggml_type];
  }
  std::lock_guard<std::mutex> lk(cache.mu);
  if (cache.ready[ggml_type].load(std::memory_order_relaxed)) {
    return cache.entries[ggml_type];
  }
  auto& ctx = OxilContext::instance();
  const int gt = static_cast<int>(ggml_type);
  const std::string sfx = "_v3_t" + std::to_string(ggml_type);
  const std::string gemv_src = build_ggml_gemv_source(gt);
  const std::string gemm_src = build_ggml_gemm_source(gt);
  const std::string tile_src = build_ggml_tile_source(gt);
  const std::string moe_dec_src = build_mistral5_moe_ggml_decode_source(gt);
  const std::string moe_grp_src = build_mistral5_moe_ggml_grp_source(gt);

  auto get = [&](const std::string& base, const std::string& src, const char* fn) {
    return ctx.get_pipeline(base + sfx, src.c_str(), fn, 31u);
  };
  auto& e = cache.entries[ggml_type];
  e.gemv = get("ggml_gemv", gemv_src, "oxil_ggml_gemv");
  e.gemv_r1 = get("ggml_gemv_r1", gemv_src, "oxil_ggml_gemv_r1");
  e.gemv_t4 = get("ggml_gemv_t4", gemv_src, "oxil_ggml_gemv_t4");
  e.lm_head_argmax_t1 = get("ggml_lm_head_argmax_t1", gemv_src, "oxil_ggml_lm_head_argmax_t1");
  e.lm_head_argmax_t4 = get("ggml_lm_head_argmax_t4", gemv_src, "oxil_ggml_lm_head_argmax_t4");
  e.dequant_to_bf16 = get("ggml_dequant_to_bf16", tile_src, "oxil_ggml_dequant_to_bf16");
  e.gemm_mma = get("ggml_gemm_mma_v1", gemm_src, "oxil_ggml_gemm_mma");
  e.moe_w1 = get("m5_moe_w1_ggml", moe_dec_src, "oxil_m5_moe_w1_ggml");
  e.moe_w2_par = get("m5_moe_w2_ggml_par", moe_dec_src, "oxil_m5_moe_w2_ggml_par");
  e.moe_w1_dedup = get("m5_moe_w1_ggml_dedup", moe_dec_src, "oxil_m5_moe_w1_ggml_dedup");
  e.moe_w2_dedup = get("m5_moe_w2_ggml_dedup", moe_dec_src, "oxil_m5_moe_w2_ggml_dedup");
  e.moe_w1_grp = get("m5_moe_w1_ggml_grp_c", moe_grp_src, "oxil_m5_moe_w1_ggml_grp");
  e.moe_w2_grp = get("m5_moe_w2_ggml_grp_c", moe_grp_src, "oxil_m5_moe_w2_ggml_grp");
  if (ctx.caps().has_metal4_nax && !ggml_moe_nax_env_disabled()) {
    try {
      const std::string moe_nax_src = build_mistral5_moe_ggml_grp_nax_source(gt);
      const std::string nsfx = "_v1_t" + std::to_string(ggml_type);
      e.moe_w1_grp_nax = ctx.get_pipeline(
          "m5_moe_w1_ggml_grp_nax" + nsfx, moe_nax_src.c_str(), "oxil_m5_moe_w1_ggml_grp_nax", 40u);
      e.moe_w2_grp_nax = ctx.get_pipeline(
          "m5_moe_w2_ggml_grp_nax" + nsfx, moe_nax_src.c_str(), "oxil_m5_moe_w2_ggml_grp_nax", 40u);
    } catch (const std::exception& ex) {
      std::fprintf(
          stderr,
          "[oxil-metal] ggml NAX MoE fallback to MMA for type=%u: %s\n",
          ggml_type, ex.what());
      e.moe_w1_grp_nax = nil;
      e.moe_w2_grp_nax = nil;
    }
  }
  cache.ready[ggml_type].store(true, std::memory_order_release);
  return e;
}

void m5_init_ggml_psos(Mistral5PsoTable& tbl) {
  auto& ctx = OxilContext::instance();
  // `scatter_cols` is type-agnostic; per-type specialized GGML kernels compile lazily at model load.
  const std::string tile_src = build_ggml_tile_source(8);
  tbl.ggml.scatter_cols =
      ctx.get_pipeline("ggml_scatter_cols_v2", tile_src.c_str(), "oxil_ggml_scatter_cols", 31u);
}

M5GpuLinear m5_resolve_ggml_linear(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5LinearDesc& d,
    std::vector<id<MTLBuffer>>& used_bufs) {
  const std::uint32_t ggml_type = d.format & 0xFFu;
  const std::size_t row_b = oxil_ggml_row_bytes_cpu(ggml_type, d.in_dim);
  if (row_b == 0u || (d.in_dim % 32u) != 0u) {
    throw std::runtime_error(
        "oxil-metal ggml: unsupported GGML linear type=" + std::to_string(ggml_type) +
        " or in_dim=" + std::to_string(d.in_dim));
  }
  (void)m5_ggml_type_psos(ggml_type);
  const std::size_t total_bytes = std::size_t(d.out_dim) * row_b;
  const M5BufRef w = m5_resolve_buf_ref(
      eng, dev, M5TensorRef{d.w_shard, d.w_offset, 3u}, total_bytes, used_bufs);
  ensure_ggml_tile_buffers(eng, dev);
  used_bufs.push_back(eng.ggml_tile_w_buf);
  used_bufs.push_back(eng.ggml_tile_y_buf);

  M5GpuLinear out;
  out.w_buf = w.buf;
  out.w_off = w.off;
  out.s_buf = eng.ggml_tile_w_buf;
  out.s_off = 0u;
  out.b_buf = eng.ggml_tile_y_buf;
  out.b_off = 0u;
  out.out_dim = d.out_dim;
  out.in_dim = d.in_dim;
  out.format = kM5GpuLinearGgml;
  out.sb_is_f16 = false;
  out.meta = ggml_type;
  return out;
}

id<MTLBuffer> m5_build_ggml_expert_ptrs_buf(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const rust::Vec<M5ExpertDesc>& experts,
    std::uint32_t expert_meta,
    std::vector<id<MTLBuffer>>& used_bufs,
    int& out_w1_type,
    int& out_w2_type) {
  if (experts.size() != eng.moe_num_experts) {
    throw std::runtime_error("oxil-metal ggml: expert count mismatch");
  }
  const std::uint32_t t1 = expert_meta & 0xFFFFu;
  const std::uint32_t t2 = expert_meta >> 16u;
  const std::size_t w1_rb = oxil_ggml_row_bytes_cpu(t1, eng.moe_latent_dim);
  const std::size_t w2_rb = oxil_ggml_row_bytes_cpu(t2, eng.moe_inter_dim);
  if (w1_rb == 0u || w2_rb == 0u) {
    throw std::runtime_error("oxil-metal ggml: unsupported GGML expert type in expert_meta");
  }
  (void)m5_ggml_type_psos(t1);
  (void)m5_ggml_type_psos(t2);
  out_w1_type = static_cast<int>(t1);
  out_w2_type = static_cast<int>(t2);

  const std::size_t w1_bytes = std::size_t(eng.moe_inter_dim) * w1_rb;
  const std::size_t w2_bytes = std::size_t(eng.moe_latent_dim) * w2_rb;

  struct GpuGgmlExpert { std::uint64_t w1, w2; std::uint32_t t1, t2; };
  const std::size_t bytes = experts.size() * sizeof(GpuGgmlExpert);
  id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!buf) throw std::runtime_error("oxil-metal ggml: expert ptrs alloc failed");
  auto* dst = static_cast<GpuGgmlExpert*>(buf.contents);
  for (std::size_t i = 0u; i < experts.size(); ++i) {
    const auto& e = experts[i];
    const std::uint64_t a1 = m5_resolve_nocopy_gpu_addr(eng, dev, e.w1_shard, e.w1_off, w1_bytes, used_bufs);
    const std::uint64_t a2 = m5_resolve_nocopy_gpu_addr(eng, dev, e.w2_shard, e.w2_off, w2_bytes, used_bufs);
    dst[i] = GpuGgmlExpert{a1, a2, t1, t2};
  }
  eng.owned_weight_bytes += bytes;
  used_bufs.push_back(buf);
  return buf;
}

void m5_encode_ggml_linear(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    id<MTLBuffer> x_buf,
    std::size_t x_off,
    const M5GpuLinear& lin,
    id<MTLBuffer> y_buf,
    std::size_t y_off,
    std::uint32_t T,
    bool apply_relu2,
    bool out_f32,
    float clamp_scale) {
  const std::uint32_t ggml_type = lin.meta;
  const auto& tp = m5_ggml_type_psos(ggml_type);
  const bool use_nax_tile =
      s.using_metal4() && OxilContext::instance().caps().has_metal4_nax &&
      psos.bf16_gemm_nax != nil;
  // Fused on-the-fly MMA (`BM=32, BN=64`) wins big (-22% to -27%) for `T in 8..=192` (1..6 M-tiles:
  // eliminates 24 MiB BF16 DRAM round-trip, `scatter_cols`, and shared-tile barriers so Q/K/V/Gate
  // run concurrently). For `T > 192` (e.g. T=512..1024 cold prefill), dequantizing `W` once into
  // `ggml_tile_w_buf` amortizes ALU bit-unpacking across 16..32 M-tiles and stays faster.
  const bool use_fused_mma =
      !use_nax_tile && !ggml_fused_gemm_env_disabled() &&
      (T >= 8u) && (T <= 192u) && ((lin.in_dim % 64u) == 0u) && (tp.gemm_mma != nil);
  if (use_fused_mma) {
    const GgmlLinearParamsHost gp{
        T, lin.out_dim, lin.in_dim, ggml_type,
        apply_relu2 ? 1u : 0u, out_f32 ? 1u : 0u,
        clamp_scale, (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f};
    s.set_pipeline(tp.gemm_mma);
    s.set_buffer(mk_buf_g(x_buf, x_off), 0u);
    s.set_buffer(mk_buf_g(lin.w_buf, lin.w_off), 1u);
    s.set_buffer(mk_buf_g(y_buf, y_off), 2u);
    s.set_bytes(&gp, sizeof(gp), 3u);
    s.dispatch(
        MTLSizeMake((lin.out_dim + 63u) / 64u, (T + 31u) / 32u, 1u),
        MTLSizeMake(128u, 1u, 1u));
    return;
  }

  const bool use_tile_gemm =
      (T >= 16u) && (lin.out_dim >= 64u) && ((lin.in_dim % 64u) == 0u) &&
      (lin.s_buf != nil) && (lin.b_buf != nil);

  if (!use_tile_gemm) {
    const GgmlLinearParamsHost gp{
        T, lin.out_dim, lin.in_dim, ggml_type,
        apply_relu2 ? 1u : 0u, out_f32 ? 1u : 0u,
        clamp_scale, (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f};
    if (T == 1u) {
      if (lin.out_dim >= 256u) {
        s.set_pipeline(tp.gemv);
        s.set_buffer(mk_buf_g(x_buf, x_off), 0u);
        s.set_buffer(mk_buf_g(lin.w_buf, lin.w_off), 1u);
        s.set_buffer(mk_buf_g(y_buf, y_off), 2u);
        s.set_bytes(&gp, sizeof(gp), 3u);
        s.dispatch(MTLSizeMake((lin.out_dim + 15u) / 16u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
      } else {
        s.set_pipeline(tp.gemv_r1);
        s.set_buffer(mk_buf_g(x_buf, x_off), 0u);
        s.set_buffer(mk_buf_g(lin.w_buf, lin.w_off), 1u);
        s.set_buffer(mk_buf_g(y_buf, y_off), 2u);
        s.set_bytes(&gp, sizeof(gp), 3u);
        s.dispatch(MTLSizeMake((lin.out_dim + 3u) / 4u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
      }
    } else {
      s.set_pipeline(tp.gemv_t4);
      s.set_buffer(mk_buf_g(x_buf, x_off), 0u);
      s.set_buffer(mk_buf_g(lin.w_buf, lin.w_off), 1u);
      s.set_buffer(mk_buf_g(y_buf, y_off), 2u);
      s.set_bytes(&gp, sizeof(gp), 3u);
      s.dispatch(
          MTLSizeMake((lin.out_dim + 3u) / 4u, (T + 3u) / 4u, 1u),
          MTLSizeMake(128u, 1u, 1u));
    }
    return;
  }

  const std::size_t bf16_row_b = std::size_t(lin.in_dim) * 2u;
  const std::size_t elem_y_b = out_f32 ? 4u : 2u;
  const std::uint32_t max_rows_w = static_cast<std::uint32_t>(kGgmlTileWBytes / bf16_row_b);
  const std::uint32_t max_rows_y =
      static_cast<std::uint32_t>(kGgmlTileYBytes / (std::size_t(T) * elem_y_b));
  const std::uint32_t max_tile_raw = std::min<std::uint32_t>(max_rows_w, max_rows_y);
  const std::uint32_t max_tile = std::max<std::uint32_t>(64u, max_tile_raw & ~63u);

  if (lin.out_dim <= max_rows_w) {
    const GgmlDequantTileParamsHost dp{0u, lin.out_dim, lin.in_dim, ggml_type};
    s.set_pipeline(tp.dequant_to_bf16);
    s.set_buffer(mk_buf_g(lin.w_buf, lin.w_off), 0u);
    s.set_buffer(mk_buf_g(lin.s_buf, 0u), 1u);
    s.set_bytes(&dp, sizeof(dp), 2u);
    s.dispatch(MTLSizeMake((lin.out_dim + 15u) / 16u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    s.barrier();

    M5GpuLinear bf16_lin{};
    bf16_lin.w_buf = lin.s_buf;
    bf16_lin.w_off = 0u;
    bf16_lin.out_dim = lin.out_dim;
    bf16_lin.in_dim = lin.in_dim;
    bf16_lin.format = 0u;
    m5_encode_linear(s, psos, x_buf, x_off, bf16_lin, y_buf, y_off, T, apply_relu2, out_f32, clamp_scale);
    s.barrier();
    return;
  }

  for (std::uint32_t r0 = 0u; r0 < lin.out_dim; r0 += max_tile) {
    const std::uint32_t n_tile = std::min<std::uint32_t>(max_tile, lin.out_dim - r0);
    const GgmlDequantTileParamsHost dp{r0, n_tile, lin.in_dim, ggml_type};
    s.set_pipeline(tp.dequant_to_bf16);
    s.set_buffer(mk_buf_g(lin.w_buf, lin.w_off), 0u);
    s.set_buffer(mk_buf_g(lin.s_buf, 0u), 1u);
    s.set_bytes(&dp, sizeof(dp), 2u);
    s.dispatch(MTLSizeMake((n_tile + 15u) / 16u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    s.barrier();

    M5GpuLinear bf16_lin{};
    bf16_lin.w_buf = lin.s_buf;
    bf16_lin.w_off = 0u;
    bf16_lin.out_dim = n_tile;
    bf16_lin.in_dim = lin.in_dim;
    bf16_lin.format = 0u;
    m5_encode_linear(s, psos, x_buf, x_off, bf16_lin, lin.b_buf, 0u, T, apply_relu2, out_f32, clamp_scale);
    s.barrier();

    const GgmlScatterColsParamsHost sp{T, n_tile, lin.out_dim, r0, out_f32 ? 1u : 0u, 0u};
    s.set_pipeline(psos.ggml.scatter_cols);
    s.set_buffer(mk_buf_g(lin.b_buf, 0u), 0u);
    s.set_buffer(mk_buf_g(y_buf, y_off), 1u);
    s.set_bytes(&sp, sizeof(sp), 2u);
    s.dispatch(MTLSizeMake((n_tile + 255u) / 256u, T, 1u), MTLSizeMake(256u, 1u, 1u));
    s.barrier();
  }
}

void m5_encode_ggml_lm_head_argmax(
    OxilCommandStream& s,
    const Mistral5PsoTable& /*psos*/,
    id<MTLBuffer> x_buf,
    std::size_t x_off,
    const M5GpuLinear& lm_head,
    id<MTLBuffer> blk_v,
    id<MTLBuffer> blk_i,
    std::uint32_t T,
    std::uint32_t eff_v,
    std::uint32_t n_blocks) {
  const auto& tp = m5_ggml_type_psos(lm_head.meta);
  const GgmlLmHeadArgmaxParamsHost lp{T, eff_v, lm_head.in_dim, n_blocks, lm_head.meta, 0u};
  s.set_pipeline((T <= 1u) ? tp.lm_head_argmax_t1 : tp.lm_head_argmax_t4);
  s.set_buffer(mk_buf_g(x_buf, x_off), 0u);
  s.set_buffer(mk_buf_g(lm_head.w_buf, lm_head.w_off), 1u);
  s.set_buffer(mk_buf_g(blk_v), 2u);
  s.set_buffer(mk_buf_g(blk_i), 3u);
  s.set_bytes(&lp, sizeof(lp), 4u);
}

}  // namespace oxil::metal
