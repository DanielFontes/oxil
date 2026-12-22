#import "oxil_qgemm.hpp"
#import "oxil_dflash.hpp"
#import "oxil_qwen4.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#import "shaders/qgemm_m3.hpp"
#import "shaders/qgemm_m4_nax.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

id<MTLComputePipelineState> get_qgemm_pso(
    const char* fn_name, std::uint32_t bits, std::uint32_t gs, bool is_l16) {
  std::uint64_t h = 14695981039346656037ULL;
  for (const char* p = fn_name; *p; ++p) {
    h ^= static_cast<std::uint8_t>(*p);
    h *= 1099511628211ULL;
  }
  h ^= (static_cast<std::uint64_t>(bits) << 40u) ^ (static_cast<std::uint64_t>(gs) << 48u)
       ^ (is_l16 ? (1ULL << 56u) : 0ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;

  auto& ctx = OxilContext::instance();
  const bool bf16_mma = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lang_ver = bf16_mma ? 32u : 31u;
  const std::string key = std::string(fn_name) + "_b" + std::to_string(bits) +
                          "_g" + std::to_string(gs) + (bf16_mma ? "_a29" : "_a27") +
                          (is_l16 ? "_l16" : "");
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qgemm_m3_source(
        bf16_mma, static_cast<int>(bits), static_cast<int>(gs), is_l16);
    pso = ctx.get_pipeline(key, src.c_str(), fn_name, lang_ver);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

namespace {

void validate_qgemm_args(
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits, std::uint32_t gs) {
  if (m == 0 || m > 1024 || n == 0 || k == 0 || (k % 64u) != 0) {
    throw std::invalid_argument("oxil-metal qgemm requires 1<=M<=1024, N>0, K%64==0");
  }
  if (!(bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8)) {
    throw std::invalid_argument("oxil-metal qgemm requires bits in {2,3,4,5,6,8}");
  }
  if (!(gs == 32 || gs == 64 || gs == 128) || (k % gs) != 0u) {
    throw std::invalid_argument("oxil-metal qgemm requires group_size in {32,64,128} dividing K");
  }
}

void encode_qgemm_impl(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits, std::uint32_t gs,
    std::uint32_t prefix_rows, std::uint32_t tail_start, std::uint32_t variant,
    const BufRef* prescaled_x, const BufRef* prescaled_unscale,
    std::uint32_t dtype_flags = 0u, std::uint32_t y_stride = 0u, std::uint32_t y_col_off = 0u) {
  QgemmParams params{m, n, k, gs, bits, prefix_rows, tail_start, dtype_flags, y_stride, y_col_off, 0u, 0u};
  auto& ctx = OxilContext::instance();

  const std::uint64_t nax_align = (bits == 2u || bits == 4u || bits == 8u) ? 8u : 4u;
  const bool nax_gs_ok = (gs == 32u || gs == 64u || gs == 128u);
  const bool nax_ok = ((bits == 2u || bits == 3u || bits == 4u || bits == 5u || bits == 6u || bits == 8u)
      && nax_gs_ok && (k % 64u) == 0u && (w.offset % nax_align) == 0u);
  if (stream.using_metal4() && ctx.caps().has_metal4_nax && variant == 0u && m >= 2u && nax_ok) {
    const bool x_f16 = ((dtype_flags & 1u) != 0u);
    const std::uint32_t tm_i = (m <= 8u) ? 0u : ((m <= 16u) ? 1u : ((m <= 32u) ? 2u : 3u));
    const std::uint32_t tm = (tm_i == 0u) ? 8u : ((tm_i == 1u) ? 16u : ((tm_i == 2u) ? 32u : 64u));
    const std::uint32_t b_i = (bits == 2u) ? 0u : ((bits == 3u) ? 1u : ((bits == 4u) ? 2u : ((bits == 5u) ? 3u : ((bits == 6u) ? 4u : 5u))));
    static thread_local __unsafe_unretained id<MTLComputePipelineState> s_nax_q_pso[6][2][4] = {};
    id<MTLComputePipelineState> pso = s_nax_q_pso[b_i][x_f16 ? 1 : 0][tm_i];
    if (!pso) {
      const std::string fn = std::string("oxil_qgemm_q") + std::to_string(bits) +
          (x_f16 ? "_f16_nax_m4" : "_nax_m4") +
          ((tm == 64u) ? "_l64" : ((tm == 32u) ? "_l32" : ((tm == 16u) ? "_l16" : "")));
      pso = ctx.get_pipeline(fn + "_v10", kQgemmM4NaxSource, fn.c_str(), 40u);
      s_nax_q_pso[b_i][x_f16 ? 1 : 0][tm_i] = pso;
    }
    stream.set_pipeline(pso);
    stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2);
    stream.set_buffer(b, 3); stream.set_buffer(y, 4); stream.set_bytes(&params, sizeof(params), 5);
    stream.dispatch(MTLSizeMake((m + tm - 1u) / tm, (n + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
    return;
  }

  if (m == 1u && bits == 4u && (k & 255u) == 0u && (w.offset % 8u) == 0u && (x.offset % 8u) == 0u && variant == 0u) {
    const bool wide_k = (n < 4096u);
    const char* fn = wide_k ? "oxil_qmv_q4_m1_32l2r" : "oxil_qmv_q4_m1_2rq";
    const std::uint32_t rtg = wide_k ? 8u : 32u;
    stream.set_pipeline(get_qgemm_pso(fn, bits, gs));
    stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2);
    stream.set_buffer(b, 3); stream.set_buffer(y, 4); stream.set_bytes(&params, sizeof(params), 5);
    stream.dispatch(MTLSizeMake(1, (n + rtg - 1u) / rtg, 1), MTLSizeMake(128, 1, 1));
    return;
  }

  if (m <= 2u && (variant == 0u || variant == 3u || variant == 4u)) {
    const bool fast_qmv = (bits == 2u || bits == 3u || bits == 4u || bits == 6u || bits == 8u)
        && ((k & 255u) == 0u) && ((x.offset % 8u) == 0u);
    const std::uint64_t w_al = (bits == 4u || bits == 2u) ? 8u : 4u;
    const bool use_m2 = (m == 2u) && fast_qmv && ((w.offset % w_al) == 0u);
    stream.set_pipeline(get_qgemm_pso(use_m2 ? "oxil_qmv_m2_fast" : "oxil_qmv_vec_l12", bits, gs));
    stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2);
    stream.set_buffer(b, 3); stream.set_buffer(y, 4); stream.set_bytes(&params, sizeof(params), 5);
    const std::uint32_t rows_tg = use_m2 ? 16u : ((m == 1u) ? (fast_qmv ? 16u : 8u) : 4u);
    stream.dispatch(MTLSizeMake(1, (n + rows_tg - 1u) / rows_tg, 1), MTLSizeMake(use_m2 ? 128u : 64u, 1, 1));
    return;
  }

  if ((variant == 7u ||
       (variant == 0u && !ctx.caps().has_metal32_bfloat && bits == 4u &&
        m >= 3u && m <= 4u && n >= 2048u && n < 65536u && k >= 4096u)) &&
      (w.offset % 8u) == 0u && (x.offset % 8u) == 0u &&
      qgemm_skinny_eligible(m, k, bits, gs)) {
    encode_qgemm_skinny(stream, x, w, s, b, y, params);
    return;
  }

  const bool raw_bf16 = ctx.caps().has_metal32_bfloat;
  const bool is_l16 = (m > 8u) && raw_bf16;
  const std::uint32_t bm_tg = is_l16 ? 16u : 8u;
  BufRef xm{};
  BufRef xu{};
  if (raw_bf16) {
    xm = x;
    xu = x;
  } else if (prescaled_x != nullptr && prescaled_unscale != nullptr) {
    xm = *prescaled_x;
    xu = *prescaled_unscale;
  } else {
    const std::uint32_t m_pad = (m + 7u) & ~7u;
    xm = arena.alloc_scratch(static_cast<std::uint64_t>(m_pad) * k * 2ULL);
    xu = arena.alloc_scratch(static_cast<std::uint64_t>(m_pad) * 4ULL);
    encode_prescale_x(stream, x, xm, xu, m, k, (dtype_flags & 1u) != 0u);
    stream.barrier();
  }

  const char* fn = nullptr;
  std::uint32_t bm = bm_tg;
  std::uint32_t bn = 32u;
  std::uint32_t tg_thr = 128u;
  bool use_l16 = is_l16;
  const std::uint64_t m_align = (bits == 8u || bits == 4u) ? 8u : ((bits == 2u || bits == 6u) ? 4u : 2u);
  if (variant == 0u && (k % 64u) == 0u && (gs == 32u || gs == 64u || gs == 128u)) {
    if (m >= 49u && (w.offset % m_align) == 0u && (xm.offset % 8u) == 0u) {
      fn = "oxil_qgemm_q4_m64_4x4"; bm = 64u; bn = 64u; use_l16 = false;
    } else if (m >= 17u && (w.offset % m_align) == 0u && (xm.offset % 8u) == 0u) {
      fn = "oxil_qgemm_q4_m32_2x4"; bm = 32u; bn = 64u; use_l16 = false;
    } else if (bits == 4u && !is_l16 && (w.offset % 8u) == 0u && (xm.offset % 8u) == 0u &&
               (n >= 16384u || (!raw_bf16 && n >= 8192u && k <= 4096u))) {
      fn = "oxil_qgemm_q4_yt_m8_n64"; bm = 8u; bn = 64u; tg_thr = 128u; use_l16 = false;
    } else if (bits == 4u && !raw_bf16 && (w.offset % 8u) == 0u && (xm.offset % 8u) == 0u &&
               n >= 4096u && n < 5120u && k <= 6656u && (k % 128u) == 0u) {
      fn = "oxil_qgemm_q4_m8_wk4"; bm = 8u; bn = 32u; tg_thr = 128u; use_l16 = false;
    }
  }
  if (fn == nullptr) {
    const bool use_wn4 = (variant == 1u) ||
        (variant == 0u && (raw_bf16 ? (n >= 2048u || (m >= 8u && n >= 1024u)) : (n >= 4096u)));
    fn = use_wn4 ? "oxil_qgemm_mma_wn4" : "oxil_qgemm_mma_fast";
    bn = use_wn4 ? 32u : 8u;
  }
  stream.set_pipeline(get_qgemm_pso(fn, bits, gs, use_l16));
  stream.set_buffer(xm, 0); stream.set_buffer(xu, 1); stream.set_buffer(w, 2);
  stream.set_buffer(s, 3); stream.set_buffer(b, 4); stream.set_buffer(y, 5);
  stream.set_bytes(&params, sizeof(params), 6);
  stream.dispatch(MTLSizeMake((m + bm - 1u) / bm, (n + bn - 1u) / bn, 1), MTLSizeMake(tg_thr, 1, 1));
}

}  // namespace

void encode_prescale_x(
    OxilCommandStream& stream, const BufRef& x, const BufRef& x_mma, const BufRef& x_unscale,
    std::uint32_t m, std::uint32_t k, bool x_f16) {
  const std::uint32_t mkf[4] = {m, k, x_f16 ? 1u : 0u, 0u};
  stream.set_pipeline(get_qgemm_pso("oxil_prescale_x", 4, 64));
  stream.set_buffer(x, 0); stream.set_buffer(x_mma, 1); stream.set_buffer(x_unscale, 2);
  stream.set_bytes(mkf, sizeof(mkf), 3);
  stream.dispatch(MTLSizeMake((m + 7u) & ~7u, 1, 1), MTLSizeMake(256, 1, 1));
}

void encode_qgemm_auto(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits, std::uint32_t gs,
    std::uint32_t prefix_rows, std::uint32_t tail_start,
    const BufRef* prescaled_x, const BufRef* prescaled_unscale,
    std::uint32_t dtype_flags, std::uint32_t y_stride, std::uint32_t y_col_off) {
  encode_qgemm_impl(
      stream, arena, x, w, s, b, y, m, n, k, bits, gs, prefix_rows, tail_start,
      0u, prescaled_x, prescaled_unscale, dtype_flags, y_stride, y_col_off);
}

void encode_dense_bf16_auto(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& y,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    const BufRef* prescaled_x, const BufRef* prescaled_unscale,
    std::uint32_t dtype_flags, std::uint32_t y_stride, std::uint32_t y_col_off) {
  QgemmParams params{m, n, k, 64u, 16u, 0u, 0u, dtype_flags, y_stride, y_col_off, 0u, 0u};
  auto& ctx = OxilContext::instance();
  if (dense_router_skinny_eligible(m, n, k) && (w.offset % 8u) == 0u && (x.offset % 8u) == 0u) {
    encode_dense_skinny_router(stream, x, w, y, params);
    return;
  }
  if (m <= 2u && n >= 32u && (k & 127u) == 0u && (w.offset % 8u) == 0u && (x.offset % 8u) == 0u) {
    stream.set_pipeline(get_qgemm_pso("oxil_dense_bf16_qmv_l12", 4, 64));
    stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(y, 2);
    stream.set_bytes(&params, sizeof(params), 3);
    stream.dispatch(MTLSizeMake(1, (n + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
    return;
  }
  const bool x_f16 = ((dtype_flags & 1u) != 0u);
  const bool w_f16 = ((dtype_flags & 2u) != 0u);
  if (stream.using_metal4() && ctx.caps().has_metal4_nax && m >= 3 && n >= 1024u &&
      x_f16 == w_f16 && (k % 64u) == 0u && (w.offset % 16u) == 0u) {
    const std::uint32_t d_i = (m <= 8u) ? 0u : ((m <= 16u) ? 1u : ((m <= 32u) ? 2u : 3u));
    const std::uint32_t tm = (d_i == 0u) ? 8u : ((d_i == 1u) ? 16u : ((d_i == 2u) ? 32u : 64u));
    static thread_local __unsafe_unretained id<MTLComputePipelineState> s_nax_dense_pso[2][4] = {};
    id<MTLComputePipelineState> pso = s_nax_dense_pso[x_f16 ? 1 : 0][d_i];
    if (!pso) {
      const std::string fn = std::string(x_f16 ? "oxil_dense_f16_nax_m4" : "oxil_dense_bf16_nax_m4") +
          ((tm == 8u) ? "_l8" : ((tm == 64u) ? "_l64" : ((tm == 32u) ? "_l32" : "")));
      pso = ctx.get_pipeline(fn + "_v10", kQgemmM4NaxSource, fn.c_str(), 40u);
      s_nax_dense_pso[x_f16 ? 1 : 0][d_i] = pso;
    }
    stream.set_pipeline(pso);
    stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(y, 2);
    stream.set_bytes(&params, sizeof(params), 3);
    stream.dispatch(MTLSizeMake((m + tm - 1u) / tm, (n + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
    return;
  }
  const bool raw_bf16 = ctx.caps().has_metal32_bfloat;
  const bool is_l16 = (m > 8u) && raw_bf16;
  const std::uint32_t bm_tg = is_l16 ? 16u : 8u;
  BufRef xm{};
  BufRef xu{};
  if (raw_bf16) {
    xm = x;
    xu = x;
  } else if (prescaled_x != nullptr && prescaled_unscale != nullptr) {
    xm = *prescaled_x;
    xu = *prescaled_unscale;
  } else {
    const std::uint32_t m_pad = (m + 7u) & ~7u;
    xm = arena.alloc_scratch(static_cast<std::uint64_t>(m_pad) * k * 2ULL);
    xu = arena.alloc_scratch(static_cast<std::uint64_t>(m_pad) * 4ULL);
    encode_prescale_x(stream, x, xm, xu, m, k, (dtype_flags & 1u) != 0u);
    stream.barrier();
  }
  const bool can_tile = (k % 32u) == 0u && (w.offset % 8u) == 0u && (xm.offset % 8u) == 0u;
  const char* dfn = nullptr;
  std::uint32_t bm = bm_tg, bn = 8u;
  bool use_l16 = is_l16;
  if (can_tile && m >= 49u) {
    dfn = "oxil_dense_bf16_m64_4x4"; bm = 64u; bn = 64u; use_l16 = false;
  } else if (can_tile && m >= 17u) {
    dfn = "oxil_dense_bf16_m32_2x4"; bm = 32u; bn = 64u; use_l16 = false;
  } else {
    const bool use_wn4 = (n >= 2560u || (m >= 8u && n >= 1024u)) && ((k % 64u) == 0u);
    dfn = use_wn4 ? "oxil_dense_bf16_mma_wn4" : "oxil_dense_bf16_mma_fast";
    bn = use_wn4 ? 32u : 8u;
  }
  stream.set_pipeline(get_qgemm_pso(dfn, 4, 64, use_l16));
  stream.set_buffer(xm, 0); stream.set_buffer(xu, 1); stream.set_buffer(w, 2);
  stream.set_buffer(y, 3); stream.set_bytes(&params, sizeof(params), 4);
  stream.dispatch(MTLSizeMake((m + bm - 1u) / bm, (n + bn - 1u) / bn, 1), MTLSizeMake(128, 1, 1));
}

void encode_lm_head_argmax_impl(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b,
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t bits, std::uint32_t gs,
    const BufRef& argmax_shared_out, std::uint32_t dtype_flags, std::uint32_t variant,
    const BufRef* prescaled_x = nullptr, const BufRef* prescaled_unscale = nullptr) {
  std::uint32_t n_tiles = (n + 15u) / 16u;
  const std::uint64_t tile_bytes = static_cast<std::uint64_t>(m) * n_tiles * 4ULL;
  BufRef tile_vals = arena.alloc_scratch(tile_bytes);
  BufRef tile_ids = arena.alloc_scratch(tile_bytes);
  QgemmParams params{m, n, k, gs, bits, 0u, 0u, dtype_flags, 0u, 0u, 0u, 0u};

  if (m <= 2u) {
    const bool fast_qmv = (bits == 2u || bits == 3u || bits == 4u || bits == 6u || bits == 8u)
        && ((k & 255u) == 0u) && ((x.offset % 8u) == 0u);
    const std::uint64_t w_al = (bits == 4u || bits == 2u) ? 8u : 4u;
    const bool use_m2 = (m == 2u) && fast_qmv && ((w.offset % w_al) == 0u);
    stream.set_pipeline(get_qgemm_pso(use_m2 ? "oxil_lm_head_argmax_m2_stage1" : "oxil_lm_head_argmax_f32_stage1", bits, gs));
    stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2); stream.set_buffer(b, 3);
    stream.set_buffer(tile_vals, 4); stream.set_buffer(tile_ids, 5); stream.set_bytes(&params, sizeof(params), 6);
    stream.dispatch(MTLSizeMake(1, n_tiles, 1), MTLSizeMake((fast_qmv && m == 1u) ? 64u : 128u, 1, 1));
  } else if (stream.using_metal4() && OxilContext::instance().caps().has_metal4_nax &&
             variant != 8u &&
             (bits == 2u || bits == 3u || bits == 4u || bits == 5u || bits == 6u || bits == 8u) &&
             (gs == 32u || gs == 64u || gs == 128u) && (k % 64u) == 0u &&
             (w.offset % ((bits == 8u || bits == 4u || bits == 2u) ? 8u : 4u)) == 0u) {
    n_tiles = encode_lm_head_argmax_nax_stage1(stream, x, w, s, b, tile_vals, tile_ids, params);
  } else if (variant == 8u && (w.offset % 8u) == 0u && (x.offset % 8u) == 0u &&
             qgemm_skinny_eligible(m, k, bits, gs)) {
    n_tiles = encode_lm_head_argmax_skinny_stage1(stream, x, w, s, b, tile_vals, tile_ids, params);
  } else {
    const bool raw_bf16 = OxilContext::instance().caps().has_metal32_bfloat;
    const bool use_yt64 = (bits == 4u && m <= 8u && (k % 64u) == 0u && (gs == 32u || gs == 64u || gs == 128u)
        && (w.offset % 8u) == 0u && (!raw_bf16 || (x.offset % 8u) == 0u));
    const bool is_l16 = (m > 8u) && raw_bf16;
    const std::uint32_t bm_tg = is_l16 ? 16u : 8u;
    BufRef xm = x, xu = x;
    if (!raw_bf16) {
      if (prescaled_x != nullptr && prescaled_unscale != nullptr) {
        xm = *prescaled_x;
        xu = *prescaled_unscale;
      } else {
        const std::uint32_t m_pad = (m + 7u) & ~7u;
        xm = arena.alloc_scratch(static_cast<std::uint64_t>(m_pad) * k * 2ULL);
        xu = arena.alloc_scratch(static_cast<std::uint64_t>(m_pad) * 4ULL);
        encode_prescale_x(stream, x, xm, xu, m, k, (dtype_flags & 1u) != 0u);
        stream.barrier();
      }
    }
    n_tiles = use_yt64 ? ((n + 63u) / 64u) : ((n + 31u) / 32u);
    stream.set_pipeline(get_qgemm_pso(
        use_yt64 ? "oxil_lm_head_argmax_q4_yt_m8_n64" : "oxil_lm_head_argmax_stage1", bits, gs,
        use_yt64 ? false : is_l16));
    stream.set_buffer(xm, 0); stream.set_buffer(xu, 1); stream.set_buffer(w, 2);
    stream.set_buffer(s, 3); stream.set_buffer(b, 4);
    stream.set_buffer(tile_vals, 5); stream.set_buffer(tile_ids, 6);
    stream.set_bytes(&params, sizeof(params), 7);
    stream.dispatch(MTLSizeMake((m + bm_tg - 1u) / bm_tg, n_tiles, 1), MTLSizeMake(128, 1, 1));
  }

  stream.barrier();
  stream.set_pipeline(get_qgemm_pso("oxil_lm_head_argmax_stage2", bits, gs));
  stream.set_buffer(tile_vals, 0); stream.set_buffer(tile_ids, 1);
  stream.set_buffer(argmax_shared_out, 2); stream.set_bytes(&n_tiles, sizeof(n_tiles), 3);
  stream.dispatch(MTLSizeMake(m, 1, 1), MTLSizeMake(256, 1, 1));
}

void encode_lm_head_argmax(
    OxilCommandStream& stream,
    OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    const BufRef& argmax_shared_out,
    std::uint32_t dtype_flags,
    const BufRef* prescaled_x,
    const BufRef* prescaled_unscale) {
  encode_lm_head_argmax_impl(
      stream, arena, x, w, s, b, m, n, k, bits, gs, argmax_shared_out, dtype_flags, 2u,
      prescaled_x, prescaled_unscale);
}

MetalCapsRaw oxil_metal_probe_caps() {
  const auto& c = OxilContext::instance().caps();
  return MetalCapsRaw{
      .device_name = rust::String(c.device_name),
      .apple_family = c.apple_family,
      .gpu_cores = c.gpu_cores,
      .os_major = c.os_major,
      .os_minor = c.os_minor,
      .os_patch = c.os_patch,
      .recommended_working_set_bytes = c.recommended_working_set_bytes,
      .has_metal32_bfloat = c.has_metal32_bfloat,
      .has_metal4_queue = c.has_metal4_queue,
      .has_metal4_nax = c.has_metal4_nax,
      .has_residency_set = c.has_residency_set,
      .binary_archive_active = c.binary_archive_active,
      .tier = static_cast<std::uint32_t>(c.tier),
  };
}

bool oxil_metal_selftest() {
  try {
    @autoreleasepool {
      @try {
        auto& ctx = OxilContext::instance();
        if (!ctx.device()) return false;
        // Compile core Q4/Q8 pipelines + flush binary archive; verify Metal 3.2 syntax on macOS 15+.
        auto p0 = get_qgemm_pso("oxil_prescale_x", 4, 64);
        auto p4 = get_qgemm_pso("oxil_qgemm_mma_fast", 4, 64);
        auto pw4 = get_qgemm_pso("oxil_qgemm_mma_wn4", 4, 64);
        auto p8 = get_qgemm_pso("oxil_qgemm_mma_wn4", 8, 64);
        auto pmv = get_qgemm_pso("oxil_qmv_vec_l12", 4, 64);
        auto pa1 = get_qgemm_pso("oxil_lm_head_argmax_stage1", 8, 64);
        auto pa2 = get_qgemm_pso("oxil_lm_head_argmax_stage2", 8, 64);
        auto pdn = get_qgemm_pso("oxil_dense_bf16_mma_fast", 4, 64);
        auto pdw = get_qgemm_pso("oxil_dense_bf16_mma_wn4", 4, 64);
        auto pdq = get_qgemm_pso("oxil_dense_bf16_qmv_l12", 4, 64);
        auto pm1a = get_qgemm_pso("oxil_qmv_q4_m1_2rq", 4, 64);
        auto pm1b = get_qgemm_pso("oxil_qmv_q4_m1_32l2r", 4, 64);
        auto pm1s = get_qgemm_pso("oxil_qmv_q4_m1_swiglu", 4, 64);
        auto pm2a = get_qgemm_pso("oxil_qmv_m2_fast", 4, 64);
        auto pm2b = get_qgemm_pso("oxil_lm_head_argmax_m2_stage1", 8, 64);
        if (!p0 || !p4 || !pw4 || !p8 || !pmv || !pa1 || !pa2 || !pdn || !pdw || !pdq || !pm1a || !pm1b || !pm1s || !pm2a || !pm2b) return false;
        for (const char* fn : {"oxil_qgemm_q4_yt_m8_n64",
                               "oxil_qgemm_q4_m8_wk4", "oxil_qgemm_q4_m32_2x4",
                               "oxil_qgemm_q4_m64_4x4", "oxil_lm_head_argmax_q4_yt_m8_n64"}) {
          if (!get_qgemm_pso(fn, 4, 64)) return false;
        }
        if (!oxil_metal_skinny_selftest()) return false;
        if (ctx.caps().has_metal4_nax) {
          for (const char* fn : {"oxil_qgemm_q4_nax_m4", "oxil_qgemm_q4_nax_m4_l16", "oxil_qgemm_q4_nax_m4_l32", "oxil_qgemm_q4_nax_m4_l64",
                                 "oxil_qgemm_q6_nax_m4", "oxil_qgemm_q8_nax_m4", "oxil_qgemm_q2_nax_m4", "oxil_qgemm_q3_nax_m4", "oxil_qgemm_q5_nax_m4",
                                 "oxil_lm_head_argmax_q4_nax_m4", "oxil_lm_head_argmax_q4_nax_m4_l16",
                                 "oxil_lm_head_argmax_q8_nax_m4", "oxil_lm_head_argmax_q8_nax_m4_l16",
                                 "oxil_dense_bf16_nax_m4", "oxil_dense_bf16_nax_m4_l32", "oxil_dense_bf16_nax_m4_l64"}) {
            if (!ctx.get_pipeline(std::string(fn) + "_v10", kQgemmM4NaxSource, fn, 40u)) return false;
          }
        }
        ctx.flush_binary_archive();
        return true;
      } @catch (...) {
        return false;
      }
    }
  } catch (...) {
    return false;
  }
}

void oxil_metal_pin_weight(std::uint64_t mtl_buf) {
  if (mtl_buf == 0) return;
  @autoreleasepool { OxilContext::instance().pin_weight_buffer((__bridge id<MTLBuffer>)reinterpret_cast<void*>(mtl_buf)); }
}
void oxil_metal_commit_weights() { @autoreleasepool { OxilContext::instance().commit_weight_residency(); } }
void oxil_metal_clear_transient_residency() {
  @autoreleasepool { oxil_metal_dflash_clear_residency_and_run(oxil_metal_qwen4_clear_transient_residency, false); }
}
void oxil_metal_clear_weights() {
  @autoreleasepool { oxil_metal_dflash_clear_residency_and_run(oxil_metal_qwen4_clear_all_residency, true); }
}
std::uint64_t oxil_metal_resident_count() { return OxilContext::instance().resident_weight_count(); }

namespace {

id attach_ephemeral_residency_m4(
    OxilCommandStream& stream,
    const OxilArena& a0,
    const OxilArena* a1,
    std::initializer_list<std::uint64_t> extra_bufs) {
#if OXIL_HAS_METAL32_SDK
  if (!stream.using_metal4()) return nil;
  if (@available(macOS 15.0, *)) {
    MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
    desc.label = @"oxil.metal.qgemm.transient";
    desc.initialCapacity = 16;
    NSError* err = nil;
    id<MTLResidencySet> set = [OxilContext::instance().device()
        newResidencySetWithDescriptor:desc error:&err];
    if (!set) {
      throw std::runtime_error("oxil-metal: failed to create Metal 4 ephemeral residency set");
    }
    auto add_buf = [&](id<MTLBuffer> b) {
      if (!b) return;
      [set addAllocation:(b.heap != nil) ? static_cast<id<MTLAllocation>>(b.heap) : static_cast<id<MTLAllocation>>(b)];
    };
    add_buf(a0.private_buf()); add_buf(a0.shared_buf());
    if (a1) { add_buf(a1->private_buf()); add_buf(a1->shared_buf()); }
    stream.add_internal_residency(set);
    for (std::uint64_t raw : extra_bufs) {
      if (raw != 0ULL) add_buf((__bridge id<MTLBuffer>)reinterpret_cast<void*>(raw));
    }
    [set commit];
    stream.use_residency_set(set);
    return set;
  }
  return nil;
#else
  (void)stream; (void)a0; (void)a1; (void)extra_bufs;
  return nil;
#endif
}

}  // namespace

void oxil_metal_qgemm_raw(
    std::uint64_t x_buf, std::uint64_t x_off,
    std::uint64_t w_buf, std::uint64_t w_off,
    std::uint64_t s_buf, std::uint64_t s_off,
    std::uint64_t b_buf, std::uint64_t b_off,
    std::uint64_t y_buf, std::uint64_t y_off,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    std::uint32_t prefix_rows, std::uint32_t tail_start,
    bool prefer_metal4) {
  validate_qgemm_args(m, n, k, bits, gs);
  if (x_buf == 0 || w_buf == 0 || s_buf == 0 || b_buf == 0 || y_buf == 0) {
    throw std::invalid_argument("oxil_metal_qgemm_raw requires non-null buffers");
  }
  if ((w_off % 16ULL) != 0ULL || (x_off % 8ULL) != 0ULL) {
    throw std::invalid_argument("oxil_metal_qgemm_raw requires 16B weight and 8B input alignment");
  }
  @autoreleasepool {
    const std::uint64_t m_pad = static_cast<std::uint64_t>((m + 7u) & ~7u);
    OxilArena arena(OxilContext::instance().device(), m_pad * k * 2ULL + m_pad * 4ULL + 4096ULL, 256ULL);
    OxilCommandStream stream(prefer_metal4, /*attach_weights=*/false);
    stream.begin();
    __attribute__((objc_precise_lifetime)) id res_guard =
        attach_ephemeral_residency_m4(stream, arena, nullptr, {x_buf, w_buf, s_buf, b_buf, y_buf});
    (void)res_guard;
    encode_qgemm_auto(
        stream, arena,
        BufRef{x_buf, x_off, 0}, BufRef{w_buf, w_off, 0},
        BufRef{s_buf, s_off, 0}, BufRef{b_buf, b_off, 0},
        BufRef{y_buf, y_off, 0},
        m, n, k, bits, gs, prefix_rows, tail_start);
    stream.commit_and_wait();
  }
}

rust::Vec<std::uint32_t> oxil_metal_lm_head_argmax_raw(
    std::uint64_t x_buf, std::uint64_t x_off,
    std::uint64_t w_buf, std::uint64_t w_off,
    std::uint64_t s_buf, std::uint64_t s_off,
    std::uint64_t b_buf, std::uint64_t b_off,
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    bool prefer_metal4) {
  validate_qgemm_args(m, n, k, bits, gs);
  if (x_buf == 0 || w_buf == 0 || s_buf == 0 || b_buf == 0) {
    throw std::invalid_argument("oxil_metal_lm_head_argmax_raw requires non-null buffers");
  }
  if ((w_off % 16ULL) != 0ULL || (x_off % 8ULL) != 0ULL) {
    throw std::invalid_argument("oxil_metal_lm_head_argmax_raw requires 16B weight and 8B input alignment");
  }
  @autoreleasepool {
    const std::uint32_t n_tiles = (n + 15u) / 16u;
    const std::uint64_t scratch_need =
        32ULL * k * 2ULL + static_cast<std::uint64_t>(m) * n_tiles * 8ULL + 4096ULL;
    OxilArena arena(OxilContext::instance().device(), scratch_need, 4096ULL);
    OxilCommandStream stream(prefer_metal4, /*attach_weights=*/false);
    stream.begin();
    __attribute__((objc_precise_lifetime)) id res_guard =
        attach_ephemeral_residency_m4(stream, arena, nullptr, {x_buf, w_buf, s_buf, b_buf});
    (void)res_guard;
    encode_lm_head_argmax(
        stream, arena,
        BufRef{x_buf, x_off, 0}, BufRef{w_buf, w_off, 0},
        BufRef{s_buf, s_off, 0}, BufRef{b_buf, b_off, 0},
        m, n, k, bits, gs,
        arena.shared_ref(0, static_cast<std::uint64_t>(m) * 4ULL));
    stream.commit_and_wait();

    rust::Vec<std::uint32_t> out;
    out.reserve(m);
    const auto* ptr = static_cast<const std::uint32_t*>(arena.shared_ptr(0));
    for (std::uint32_t i = 0; i < m; ++i) out.push_back(ptr[i]);
    return out;
  }
}

QgemmBenchOut oxil_metal_bench_qgemm(
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    std::uint32_t iters, bool prefer_metal4, std::uint32_t variant) {
  validate_qgemm_args(m, n, k, bits, gs);
  if (iters == 0u) {
    throw std::invalid_argument("oxil_metal_bench_qgemm requires iters > 0");
  }
  const bool fused_argmax = (variant == 2u || variant == 5u || variant == 6u || variant == 8u);
  @autoreleasepool {
    id<MTLDevice> dev = OxilContext::instance().device();
    const std::uint64_t x_bytes = static_cast<std::uint64_t>(m) * k * 2ULL;
    const std::uint64_t w_bytes = static_cast<std::uint64_t>(n) * k * bits / 8ULL;
    const std::uint64_t sb_bytes = static_cast<std::uint64_t>(n) * (k / gs) * 2ULL;
    const std::uint64_t y_bytes = static_cast<std::uint64_t>(m) * n * 2ULL;
    const std::uint32_t n_tiles = (n + 15u) / 16u;
    const std::uint64_t scratch_bytes =
        x_bytes + w_bytes + sb_bytes * 2ULL + y_bytes + 65536ULL;

    OxilArena arena(dev, scratch_bytes, 4096ULL);
    BufRef bx = arena.alloc_scratch(x_bytes), bw = arena.alloc_scratch(w_bytes);
    BufRef bs = arena.alloc_scratch(sb_bytes), bb = arena.alloc_scratch(sb_bytes);
    BufRef by = arena.alloc_scratch(y_bytes), barg = arena.shared_ref(0, static_cast<std::uint64_t>(m) * 4ULL);

    const std::uint64_t tile_need =
        static_cast<std::uint64_t>((m + 7u) & ~7u) * k * 8ULL + static_cast<std::uint64_t>(m) * n_tiles * 8ULL + 65536ULL;
    OxilArena tile_arena(dev, tile_need, 4096ULL);
    OxilCommandStream stream(prefer_metal4, /*attach_weights=*/false);
    auto run_once = [&]() {
      tile_arena.reset_scratch();
      stream.begin();
      __attribute__((objc_precise_lifetime)) id res_guard =
          attach_ephemeral_residency_m4(stream, arena, &tile_arena, {});
      (void)res_guard;
      if (fused_argmax) {
        encode_lm_head_argmax_impl(
            stream, tile_arena, bx, bw, bs, bb, m, n, k, bits, gs, barg, 0u, variant);
      } else {
        encode_qgemm_impl(
            stream, tile_arena, bx, bw, bs, bb, by, m, n, k, bits, gs, 0u, 0u, variant,
            nullptr, nullptr);
      }
      stream.commit_and_wait();
    };

    for (int i = 0; i < 3; ++i) run_once();

    const std::uint32_t batch = 8u;
    std::vector<double> samples_us;
    samples_us.reserve(iters);
    for (std::uint32_t it = 0; it < iters; ++it) {
      auto t0 = std::chrono::steady_clock::now();
      tile_arena.reset_scratch();
      stream.begin();
      __attribute__((objc_precise_lifetime)) id res_guard =
          attach_ephemeral_residency_m4(stream, arena, &tile_arena, {});
      (void)res_guard;
      BufRef xm_shared{};
      BufRef xu_shared{};
      const bool reuse_prescale =
          (!fused_argmax && (variant == 0u || variant == 1u) && m >= 3u &&
           !OxilContext::instance().caps().has_metal32_bfloat);
      if (reuse_prescale) {
        const std::uint32_t m_pad = (m + 7u) & ~7u;
        xm_shared = tile_arena.alloc_scratch(static_cast<std::uint64_t>(m_pad) * k * 2ULL);
        xu_shared = tile_arena.alloc_scratch(static_cast<std::uint64_t>(m_pad) * 4ULL);
        encode_prescale_x(stream, bx, xm_shared, xu_shared, m, k);
        stream.barrier();
      }
      for (std::uint32_t b_i = 0; b_i < batch; ++b_i) {
        if (fused_argmax) {
          tile_arena.reset_scratch();
          encode_lm_head_argmax_impl(
              stream, tile_arena, bx, bw, bs, bb, m, n, k, bits, gs, barg, 0u, variant);
        } else if (reuse_prescale) {
          encode_qgemm_impl(
              stream, tile_arena, bx, bw, bs, bb, by, m, n, k, bits, gs, 0u, 0u, variant,
              &xm_shared, &xu_shared);
        } else {
          tile_arena.reset_scratch();
          encode_qgemm_impl(
              stream, tile_arena, bx, bw, bs, bb, by, m, n, k, bits, gs, 0u, 0u, variant,
              nullptr, nullptr);
        }
        stream.barrier();
      }
      stream.commit_and_wait();
      auto t1 = std::chrono::steady_clock::now();
      double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(batch);
      samples_us.push_back(us);
    }
    std::sort(samples_us.begin(), samples_us.end());
    const double med_us = samples_us[samples_us.size() / 2];
    const double total_bytes =
        double(x_bytes + w_bytes + 2ULL * sb_bytes + (fused_argmax ? (m * 4ULL) : y_bytes));
    const double gb_s = (med_us > 0.0) ? (total_bytes / (med_us * 1e3)) : 0.0;
    return QgemmBenchOut{
        .median_us = med_us,
        .achieved_gb_s = gb_s,
        .used_metal4 = stream.using_metal4(),
    };
  }
}

namespace {

inline std::uint16_t f32_to_bf16(float v) {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return static_cast<std::uint16_t>(u >> 16u);
}

inline float bf16_to_f32(std::uint16_t v) {
  std::uint32_t u = static_cast<std::uint32_t>(v) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline std::uint32_t unpack_elem(const std::uint8_t* row, std::uint32_t k, std::uint32_t bits) {
  const std::uint64_t bit_pos = static_cast<std::uint64_t>(k) * bits;
  const std::uint64_t byte_pos = bit_pos >> 3;
  const std::uint32_t shift = static_cast<std::uint32_t>(bit_pos & 7ULL);
  const std::uint32_t mask = (1u << bits) - 1u;
  std::uint32_t w = static_cast<std::uint32_t>(row[byte_pos]);
  if (shift + bits > 8u) w |= static_cast<std::uint32_t>(row[byte_pos + 1]) << 8u;
  return (w >> shift) & mask;
}

}  // namespace

double oxil_metal_verify_parity(
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs,
    bool prefer_metal4, std::uint32_t variant) {
  validate_qgemm_args(m, n, k, bits, gs);
  @autoreleasepool {
    id<MTLDevice> dev = OxilContext::instance().device();
    const std::uint64_t x_bytes = static_cast<std::uint64_t>(m) * k * 2ULL;
    const std::uint64_t w_bytes = static_cast<std::uint64_t>(n) * k * bits / 8ULL;
    const std::uint64_t sb_bytes = static_cast<std::uint64_t>(n) * (k / gs) * 2ULL;
    const std::uint64_t y_bytes = static_cast<std::uint64_t>(m) * n * 2ULL;
    const std::uint64_t off_x = 0ULL, off_w = (off_x + x_bytes + 255ULL) & ~255ULL;
    const std::uint64_t off_s = (off_w + w_bytes + 255ULL) & ~255ULL, off_b = (off_s + sb_bytes + 255ULL) & ~255ULL;
    const std::uint64_t off_y = (off_b + sb_bytes + 255ULL) & ~255ULL, off_arg = (off_y + y_bytes + 255ULL) & ~255ULL;
    const std::uint64_t total_shared = off_arg + 4096ULL;
    const std::uint32_t n_tiles = (n + 15u) / 16u;
    const std::uint64_t m_pad = static_cast<std::uint64_t>((m + 7u) & ~7u);
    OxilArena arena(dev, m_pad * k * 4ULL + static_cast<std::uint64_t>(m) * n_tiles * 8ULL + 65536ULL, total_shared);
    auto* x_ptr = static_cast<std::uint16_t*>(arena.shared_ptr(off_x));
    auto* w_ptr = static_cast<std::uint8_t*>(arena.shared_ptr(off_w));
    auto* s_ptr = static_cast<std::uint16_t*>(arena.shared_ptr(off_s));
    auto* b_ptr = static_cast<std::uint16_t*>(arena.shared_ptr(off_b));
    auto* y_ptr = static_cast<std::uint16_t*>(arena.shared_ptr(off_y));

    std::uint64_t rng = 0x51A50018BEEFULL;
    auto next_f = [&]() -> float {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      return (static_cast<float>((rng >> 40) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f;
    };
    for (std::uint32_t i = 0; i < m * k; ++i) {
      // Include a 500x SwiGLU-style outlier on element 7 to stress dynamic scaling!
      float val = (i % k == 7) ? (next_f() * 500.0f) : (next_f() * 2.0f);
      x_ptr[i] = f32_to_bf16(val);
    }
    for (std::uint64_t i = 0; i < w_bytes; ++i) {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      w_ptr[i] = static_cast<std::uint8_t>(rng >> 56);
    }
    const std::uint32_t ng = k / gs;
    for (std::uint32_t i = 0; i < n * ng; ++i) {
      s_ptr[i] = f32_to_bf16(0.0002f + 0.02f * std::abs(next_f()));
      b_ptr[i] = f32_to_bf16(next_f() * 0.05f);
    }
    std::memset(y_ptr, 0, y_bytes);

    OxilCommandStream stream(prefer_metal4, /*attach_weights=*/false);
    stream.begin();
    __attribute__((objc_precise_lifetime)) id res_guard =
        attach_ephemeral_residency_m4(stream, arena, nullptr, {});
    (void)res_guard;
    const bool is_argmax = (variant == 2u || variant == 5u || variant == 6u || variant == 8u);
    if (is_argmax) {
      encode_lm_head_argmax_impl(
          stream, arena,
          arena.shared_ref(off_x, x_bytes), arena.shared_ref(off_w, w_bytes),
          arena.shared_ref(off_s, sb_bytes), arena.shared_ref(off_b, sb_bytes),
          m, n, k, bits, gs, arena.shared_ref(off_arg, m * 4ULL), 0u, variant);
    } else {
      encode_qgemm_impl(
          stream, arena,
          arena.shared_ref(off_x, x_bytes), arena.shared_ref(off_w, w_bytes),
          arena.shared_ref(off_s, sb_bytes), arena.shared_ref(off_b, sb_bytes),
          arena.shared_ref(off_y, y_bytes),
          m, n, k, bits, gs, 0u, 0u, variant, nullptr, nullptr);
    }
    stream.commit_and_wait();

    // CPU FP32 reference!
    const std::uint64_t w_row_bytes = static_cast<std::uint64_t>(k) * bits / 8ULL;
    double diff_sq = 0.0, ref_sq = 0.0;
    const auto* arg_ptr = static_cast<const std::uint32_t*>(arena.shared_ptr(off_arg));
    for (std::uint32_t r = 0; r < m; ++r) {
      float best_v = -1e30f; std::uint32_t best_id = 0u;
      std::vector<float> row_refs(n, 0.0f);
      for (std::uint32_t c = 0; c < n; ++c) {
        double acc = 0.0;
        const std::uint8_t* wrow = w_ptr + c * w_row_bytes;
        for (std::uint32_t j = 0; j < k; ++j) {
          const std::uint32_t g = j / gs;
          const float wv = static_cast<float>(unpack_elem(wrow, j, bits)) * bf16_to_f32(s_ptr[c * ng + g])
              + bf16_to_f32(b_ptr[c * ng + g]);
          acc += static_cast<double>(bf16_to_f32(x_ptr[r * k + j])) * static_cast<double>(wv);
        }
        const float ref = static_cast<float>(acc);
        row_refs[c] = ref;
        if (ref > best_v) { best_v = ref; best_id = c; }
        if (!is_argmax) {
          const double d = static_cast<double>(bf16_to_f32(y_ptr[r * n + c]) - ref);
          diff_sq += d * d; ref_sq += static_cast<double>(ref) * static_cast<double>(ref);
        }
      }
      if (is_argmax && arg_ptr[r] != best_id) {
        const float got_v = (arg_ptr[r] < n) ? row_refs[arg_ptr[r]] : -1e30f;
        if (best_v - got_v > 5e-3f * std::max(1.0f, std::abs(best_v))) {
          throw std::runtime_error(
              "fused lm_head_argmax mismatch r=" + std::to_string(r) + " got=" + std::to_string(arg_ptr[r])
              + " ref=" + std::to_string(best_id));
        }
      }
    }
    return is_argmax ? 0.0 : (std::sqrt(diff_sq) / (std::sqrt(ref_sq) + 1e-12));
  }
}

}  // namespace oxil::metal
