#import "oxil_qgemm.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#import "oxil_nax_reg.hpp"
#import "oxil_qgemm_a9_reg.hpp"
#import "shaders/qgemm_m3_multi.hpp"
#import "shaders/qgemm_m3_skinny.hpp"
#import "shaders/qgemm_m4_nax.hpp"
#import "shaders/qgemm_m4_nax_ext.hpp"
#import "shaders/qgemm_m4_nax_multi.hpp"

#include <cstdlib>
#include <string>
#include <unordered_map>

namespace oxil::metal {

namespace {

inline std::uint64_t hash_skinny_tag(const char* fn, std::uint64_t salt) noexcept {
  std::uint64_t h = 14695981039346656037ULL ^ salt;
  for (const char* p = fn; *p; ++p) {
    h ^= static_cast<std::uint8_t>(*p);
    h *= 1099511628211ULL;
  }
  return h;
}

id<MTLComputePipelineState> get_skinny_qgemm_pso(
    const char* fn_name, std::uint32_t bits, std::uint32_t gs,
    std::uint32_t m_cap, std::uint32_t tg, std::uint32_t nr) {
  const std::uint64_t salt = (static_cast<std::uint64_t>(bits) << 4u)
      | (static_cast<std::uint64_t>(gs) << 12u)
      | (static_cast<std::uint64_t>(m_cap) << 24u)
      | (static_cast<std::uint64_t>(tg) << 32u)
      | (static_cast<std::uint64_t>(nr) << 44u)
      | 0x8100000000000000ULL;
  const std::uint64_t h = hash_skinny_tag(fn_name, salt);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;

  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("sk5_") + fn_name
      + "_b" + std::to_string(bits) + "_g" + std::to_string(gs)
      + "_m" + std::to_string(m_cap) + "_t" + std::to_string(tg) + "_r" + std::to_string(nr)
      + (bf16 ? "_bf9" : "_bf7");
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qgemm_skinny_source(
        bf16, static_cast<int>(bits), static_cast<int>(gs),
        static_cast<int>(m_cap), static_cast<int>(tg), static_cast<int>(nr));
    pso = ctx.get_pipeline(key, src.c_str(), fn_name, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_dense_router_pso(std::uint32_t m_cap) {
  const std::uint64_t salt = (static_cast<std::uint64_t>(m_cap) << 4u) | 0x8200000000000000ULL;
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(salt);
  if (it != tl_cache.end()) return it->second;

  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("skrt3_m") + std::to_string(m_cap) + (bf16 ? "_bf9" : "_bf7");
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_dense_skinny_router_source(bf16, static_cast<int>(m_cap));
    pso = ctx.get_pipeline(key, src.c_str(), "oxil_dense_skinny_router", lv);
  }
  tl_cache.emplace(salt, pso);
  return pso;
}

struct alignas(16) QgemmMulti4ParamsHost {
  std::uint32_t M;
  std::uint32_t K;
  std::uint32_t group_size;
  std::uint32_t flags;
  std::uint32_t N[4];
  std::uint32_t tile_end[4];
};

id<MTLComputePipelineState> get_qgemm_multi_pso(const char* fn_name, std::uint32_t gs) {
  const std::uint64_t h = hash_skinny_tag(fn_name, (static_cast<std::uint64_t>(gs) << 8u) | 0x8300000000000000ULL);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl_cache;
  auto it = tl_cache.find(h);
  if (it != tl_cache.end()) return it->second;

  auto& ctx = OxilContext::instance();
  const bool bf16 = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16 ? 32u : 31u;
  const std::string key = std::string("m4q_") + fn_name + "_g" + std::to_string(gs)
      + (bf16 ? "_bf9_v1" : "_bf7_v1");
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    std::string src = build_qgemm_m3_multi_source(bf16, static_cast<int>(gs));
    pso = ctx.get_pipeline(key, src.c_str(), fn_name, lv);
  }
  tl_cache.emplace(h, pso);
  return pso;
}

id<MTLComputePipelineState> get_qgemm_nax_multi_pso(bool x_f16, bool is_l16) {
  static thread_local __unsafe_unretained id<MTLComputePipelineState> s_cache[2][2] = {};
  id<MTLComputePipelineState> pso = s_cache[x_f16 ? 1 : 0][is_l16 ? 1 : 0];
  if (!pso) {
    const std::string fn = std::string("oxil_qgemm_q4_multi4")
        + (x_f16 ? "_f16" : "") + "_nax_m4_" + (is_l16 ? "l16" : "l8");
    pso = OxilContext::instance().get_pipeline(fn + "_v1", kQgemmM4NaxMultiSource, fn.c_str(), 40u);
    s_cache[x_f16 ? 1 : 0][is_l16 ? 1 : 0] = pso;
  }
  return pso;
}

}  // namespace

bool qgemm_skinny_eligible(
    std::uint32_t m, std::uint32_t k, std::uint32_t bits, std::uint32_t gs) noexcept {
  return m >= 3u && m <= 8u && (k % 256u) == 0u
      && (bits == 3u || bits == 4u || bits == 5u || bits == 8u)
      && (gs == 32u || gs == 64u || gs == 128u || gs == 256u);
}

bool dense_router_skinny_eligible(
    std::uint32_t m, std::uint32_t n, std::uint32_t k) noexcept {
  return m >= 1u && m <= 2u && (n == 256u || n == 257u) && (k % 256u) == 0u;
}

bool qgemm_needs_prescale(
    bool using_metal4,
    std::uint32_t m,
    std::uint32_t n,
    std::uint32_t k,
    std::uint32_t bits,
    std::uint32_t gs,
    std::uint32_t prefix_rows,
    std::uint32_t dtype_flags,
    std::uint64_t w_off) noexcept {
  const auto& caps = OxilContext::instance().caps();
  // Apple9/Apple10+ (`has_metal32_bfloat`): ALL MMA/NAX kernels consume raw BF16/F16 `x` directly!
  if (caps.has_metal32_bfloat) return false;
  if (bits == 0u) {
    if (dense_router_skinny_eligible(m, n, k) ||
        (m <= 2u && n >= 32u && (k & 127u) == 0u && (w_off % 8u) == 0u)) {
      return false;
    }
    return true;
  }
  if (m <= 2u) return false;
  (void)using_metal4; (void)gs; (void)prefix_rows; (void)dtype_flags; (void)w_off;
  return true;
}

bool qgemm_wants_a9_table16(std::uint32_t m) noexcept {
  const auto& caps = OxilContext::instance().caps();
  return caps.has_metal32_bfloat && !caps.has_metal4_nax && m >= 3u && m <= 32u && oxil_a9_reg_available();
}

bool try_encode_qgemm_nax_or_a9(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params, const BufRef* prescaled_x, const BufRef* prescaled_unscale) {
  const auto& caps = OxilContext::instance().caps();
  if (stream.using_metal4() && caps.has_metal4_nax) {
    if (params.M <= 32u && nax_reg_qgemm_eligible(params, w.offset)) {
      encode_qgemm_nax_reg(stream, arena, x, w, s, b, y, params);
      return true;
    }
    encode_qgemm_nax(stream, x, w, s, b, y, params);
    return true;
  }
  if (!caps.has_metal32_bfloat || caps.has_metal4_nax) return false;
  if (qgemm_a9_reg_eligible(params.M, params.K, params.bits, params.group_size, w.offset)) {
    BufRef tbl{}, sums{};
    if (prescaled_x != nullptr && prescaled_unscale != nullptr) {
      tbl = *prescaled_x; sums = *prescaled_unscale;
    } else {
      tbl = arena.alloc_scratch(oxil_table16_bytes(params.M, params.K));
      sums = arena.alloc_scratch(oxil_sums32_bytes(params.M, params.K));
      encode_table16_x(stream, x, tbl, sums, params.M, params.K, (params.flags & 1u) != 0u);
      stream.barrier();
    }
    encode_qgemm_a9_reg(stream, tbl, sums, w, s, b, y, params);
    return true;
  }
  const std::uint64_t align = (params.bits == 4u || params.bits == 8u) ? 8u
      : ((params.bits == 2u || params.bits == 6u) ? 4u : 2u);
  if (params.M >= 17u && params.M <= 56u && (params.M <= 24u || params.M >= 33u) &&
      (params.K % 64u) == 0u && (w.offset % align) == 0u && (x.offset % 8u) == 0u &&
      oxil_a9_reg_available()) {
    encode_qgemm_a9_fine_staged(stream, x, w, s, b, y, params);
    return true;
  }
  return false;
}

bool try_encode_lm_head_argmax_a9(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b,
    const BufRef& tile_vals, const BufRef& tile_ids, const QgemmParams& params,
    const BufRef* prescaled_x, const BufRef* prescaled_unscale, std::uint32_t& out_n_tiles) {
  const auto& caps = OxilContext::instance().caps();
  if (!caps.has_metal32_bfloat || caps.has_metal4_nax) return false;
  if (!qgemm_a9_reg_eligible(params.M, params.K, params.bits, params.group_size, w.offset)) return false;
  BufRef tbl{}, sums{};
  if (prescaled_x != nullptr && prescaled_unscale != nullptr) {
    tbl = *prescaled_x; sums = *prescaled_unscale;
  } else {
    tbl = arena.alloc_scratch(oxil_table16_bytes(params.M, params.K));
    sums = arena.alloc_scratch(oxil_sums32_bytes(params.M, params.K));
    encode_table16_x(stream, x, tbl, sums, params.M, params.K, (params.flags & 1u) != 0u);
    stream.barrier();
  }
  out_n_tiles = encode_lm_head_argmax_a9_reg_stage1(stream, tbl, sums, w, s, b, tile_vals, tile_ids, params);
  return true;
}

void encode_qgemm_skinny(
    OxilCommandStream& stream,
    const BufRef& x,
    const BufRef& w,
    const BufRef& s,
    const BufRef& b,
    const BufRef& y,
    const QgemmParams& params) {
  const std::uint32_t m_cap = (params.M <= 4u) ? 4u : 8u;
  const std::uint32_t tg = (params.N >= 1024u) ? 128u : 64u;
  const std::uint32_t nr = 2u;
  const std::uint32_t rows_tg = (tg / 8u) * nr;
  id<MTLComputePipelineState> pso = get_skinny_qgemm_pso(
      "oxil_qgemm_skinny_m", params.bits, params.group_size, m_cap, tg, nr);
  stream.set_pipeline(pso);
  stream.set_buffer(x, 0);
  stream.set_buffer(w, 1);
  stream.set_buffer(s, 2);
  stream.set_buffer(b, 3);
  stream.set_buffer(y, 4);
  stream.set_bytes(&params, sizeof(params), 5);
  stream.dispatch(MTLSizeMake(1, (params.N + rows_tg - 1u) / rows_tg, 1), MTLSizeMake(tg, 1, 1));
}

std::uint32_t encode_lm_head_argmax_skinny_stage1(
    OxilCommandStream& stream,
    const BufRef& x,
    const BufRef& w,
    const BufRef& s,
    const BufRef& b,
    const BufRef& tile_vals,
    const BufRef& tile_ids,
    const QgemmParams& params) {
  const std::uint32_t m_cap = (params.M <= 4u) ? 4u : 8u;
  const std::uint32_t n_tiles = (params.N + 31u) / 32u;
  id<MTLComputePipelineState> pso = get_skinny_qgemm_pso(
      "oxil_lm_head_argmax_skinny_stage1", params.bits, params.group_size, m_cap, 128u, 2u);
  stream.set_pipeline(pso);
  stream.set_buffer(x, 0);
  stream.set_buffer(w, 1);
  stream.set_buffer(s, 2);
  stream.set_buffer(b, 3);
  stream.set_buffer(tile_vals, 4);
  stream.set_buffer(tile_ids, 5);
  stream.set_bytes(&params, sizeof(params), 6);
  stream.dispatch(MTLSizeMake(1, n_tiles, 1), MTLSizeMake(128, 1, 1));
  return n_tiles;
}

std::uint32_t encode_lm_head_argmax_nax_stage1(
    OxilCommandStream& stream,
    const BufRef& x,
    const BufRef& w,
    const BufRef& s,
    const BufRef& b,
    const BufRef& tile_vals,
    const BufRef& tile_ids,
    const QgemmParams& params) {
  if (const std::uint32_t fast_tiles = try_encode_lm_head_argmax_nax_fast(
          stream, x, w, s, b, tile_vals, tile_ids, params)) {
    return fast_tiles;
  }
  auto& ctx = OxilContext::instance();
  const bool x_f16 = ((params.flags & 1u) != 0u);
  const std::uint32_t tm_i = (params.M <= 8u) ? 0u : 1u;
  const std::uint32_t tm = (tm_i == 0u) ? 8u : 16u;
  const std::uint32_t b_i = (params.bits == 2u) ? 0u : ((params.bits == 3u) ? 1u :
      ((params.bits == 4u) ? 2u : ((params.bits == 5u) ? 3u : ((params.bits == 6u) ? 4u : 5u))));
  static thread_local __unsafe_unretained id<MTLComputePipelineState> s_nax_am_pso[6][2][2] = {};
  id<MTLComputePipelineState> pso = s_nax_am_pso[b_i][x_f16 ? 1 : 0][tm_i];
  if (!pso) {
    const std::string fn = std::string("oxil_lm_head_argmax_q") + std::to_string(params.bits)
        + (x_f16 ? "_f16_nax_m4" : "_nax_m4") + ((tm == 16u) ? "_l16" : "");
    pso = ctx.get_pipeline(fn + "_v13", kQgemmM4NaxSource, fn.c_str(), 40u);
    s_nax_am_pso[b_i][x_f16 ? 1 : 0][tm_i] = pso;
  }
  const std::uint32_t n_tiles = (params.N + 63u) / 64u;
  stream.set_pipeline(pso);
  stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2); stream.set_buffer(b, 3);
  stream.set_buffer(tile_vals, 4); stream.set_buffer(tile_ids, 5);
  stream.set_bytes(&params, sizeof(params), 6);
  stream.dispatch(MTLSizeMake((params.M + tm - 1u) / tm, n_tiles, 1), MTLSizeMake(128, 1, 1));
  return n_tiles;
}

void encode_dense_skinny_router(
    OxilCommandStream& stream,
    const BufRef& x,
    const BufRef& w,
    const BufRef& y,
    const QgemmParams& params) {
  const std::uint32_t m_cap =
      (params.M == 1u) ? 1u : ((params.M == 2u) ? 2u : ((params.M <= 4u) ? 4u : 8u));
  id<MTLComputePipelineState> pso = get_dense_router_pso(m_cap);
  stream.set_pipeline(pso);
  stream.set_buffer(x, 0);
  stream.set_buffer(w, 1);
  stream.set_buffer(y, 2);
  stream.set_bytes(&params, sizeof(params), 3);
  stream.dispatch(MTLSizeMake(1, 128, 1), MTLSizeMake(64, 1, 1));
}

bool oxil_metal_skinny_selftest() {
  if (!get_skinny_qgemm_pso("oxil_qgemm_skinny_m", 4u, 64u, 8u, 128u, 2u)) return false;
  if (!get_skinny_qgemm_pso("oxil_qgemm_skinny_m", 4u, 64u, 8u, 64u, 2u)) return false;
  if (!get_skinny_qgemm_pso("oxil_qgemm_skinny_m", 3u, 64u, 8u, 128u, 2u)) return false;
  if (!get_skinny_qgemm_pso("oxil_qgemm_skinny_m", 8u, 64u, 8u, 128u, 2u)) return false;
  if (!get_skinny_qgemm_pso("oxil_lm_head_argmax_skinny_stage1", 4u, 64u, 8u, 128u, 2u)) return false;
  if (!get_dense_router_pso(1u)) return false;
  if (!get_dense_router_pso(2u)) return false;
  if (!get_dense_router_pso(4u)) return false;
  if (!get_dense_router_pso(8u)) return false;
  if (!get_qgemm_multi_pso("oxil_qgemm_q4_multi4_yt_m8_n64", 64u)) return false;
  if (!get_qgemm_multi_pso("oxil_qgemm_q4_multi4_yt_m16_n64", 64u)) return false;
  if (!get_qgemm_multi_pso("oxil_qgemm_q4_yt_m8_n32_swiglu", 64u)) return false;
  if (OxilContext::instance().caps().has_metal4_nax) {
    if (!get_qgemm_nax_multi_pso(false, false)) return false;
    if (!get_qgemm_nax_multi_pso(false, true)) return false;
  }
  return true;
}

bool encode_qgemm_multi4(
    OxilCommandStream& stream,
    OxilArena& arena,
    const BufRef& x,
    const QgemmMulti4Target targets[4],
    std::uint32_t m,
    std::uint32_t k,
    std::uint32_t bits,
    std::uint32_t gs,
    std::uint32_t dtype_flags,
    const BufRef* prescaled_x,
    const BufRef* prescaled_unscale) {
  const bool gs_ok = (gs == 32u || gs == 64u || gs == 128u || gs == 256u);
  if (bits != 4u || !gs_ok || m < 3u || m > 16u || (k % 64u) != 0u || (k % gs) != 0u) {
    return false;
  }
  int first_active = -1;
  QgemmMulti4ParamsHost params{m, k, gs, dtype_flags, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  std::uint32_t running_tiles = 0u;
  for (int i = 0; i < 4; ++i) {
    params.N[i] = targets[i].n;
    if (targets[i].n > 0u) {
      if ((targets[i].w.offset % 8u) != 0u) return false;
      if (first_active < 0) first_active = i;
      running_tiles += (targets[i].n + 63u) / 64u;
    }
    params.tile_end[i] = running_tiles;
  }
  if (first_active < 0 || running_tiles == 0u) return false;

  auto& ctx = OxilContext::instance();
  const bool is_l16 = (m > 8u);
  const std::uint32_t bm = is_l16 ? 16u : 8u;
  auto pick = [&](int i) -> const QgemmMulti4Target& {
    return (targets[i].n > 0u) ? targets[i] : targets[first_active];
  };

  if (stream.using_metal4() && ctx.caps().has_metal4_nax) {
    if (try_encode_qgemm_multi4_nax_fast(stream, x, targets, m, k, bits, gs, dtype_flags)) {
      return true;
    }
    const bool x_f16 = ((dtype_flags & 1u) != 0u);
    stream.set_pipeline(get_qgemm_nax_multi_pso(x_f16, is_l16));
    stream.set_buffer(x, 0);
    for (int i = 0; i < 4; ++i) {
      const auto& t = pick(i);
      stream.set_buffer(t.w, static_cast<std::uint32_t>(1 + i * 3));
      stream.set_buffer(t.s, static_cast<std::uint32_t>(2 + i * 3));
      stream.set_buffer(t.b, static_cast<std::uint32_t>(3 + i * 3));
      stream.set_buffer(t.y, static_cast<std::uint32_t>(13 + i));
    }
    stream.set_bytes(&params, sizeof(params), 17);
    stream.dispatch(MTLSizeMake((m + bm - 1u) / bm, running_tiles, 1), MTLSizeMake(128, 1, 1));
    return true;
  }

  const bool raw_bf16 = ctx.caps().has_metal32_bfloat;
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
  if ((xm.offset % 8u) != 0u) return false;
  const char* fn = is_l16 ? "oxil_qgemm_q4_multi4_yt_m16_n64" : "oxil_qgemm_q4_multi4_yt_m8_n64";
  stream.set_pipeline(get_qgemm_multi_pso(fn, gs));
  stream.set_buffer(xm, 0);
  stream.set_buffer(xu, 1);
  for (int i = 0; i < 4; ++i) {
    const auto& t = pick(i);
    stream.set_buffer(t.w, static_cast<std::uint32_t>(2 + i * 3));
    stream.set_buffer(t.s, static_cast<std::uint32_t>(3 + i * 3));
    stream.set_buffer(t.b, static_cast<std::uint32_t>(4 + i * 3));
    stream.set_buffer(t.y, static_cast<std::uint32_t>(14 + i));
  }
  stream.set_bytes(&params, sizeof(params), 18);
  stream.dispatch(MTLSizeMake((m + bm - 1u) / bm, running_tiles, 1), MTLSizeMake(128, 1, 1));
  return true;
}

void encode_q4_m1_swiglu(
    OxilCommandStream& stream,
    const BufRef& x,
    const BufRef& wg, const BufRef& sg, const BufRef& bg,
    const BufRef& wu, const BufRef& su, const BufRef& bu,
    const BufRef& y,
    std::uint32_t n, std::uint32_t k, std::uint32_t gs,
    std::uint32_t dtype_flags) {
  QgemmParams params{1u, n, k, gs, 4u, 0u, 0u, dtype_flags, 0u, 0u, 0u, 0u};
  stream.set_pipeline(get_qgemm_pso("oxil_qmv_q4_m1_swiglu", 4u, gs));
  stream.set_buffer(x, 0); stream.set_buffer(wg, 1); stream.set_buffer(sg, 2); stream.set_buffer(bg, 3);
  stream.set_buffer(wu, 4); stream.set_buffer(su, 5); stream.set_buffer(bu, 6); stream.set_buffer(y, 7);
  stream.set_bytes(&params, sizeof(params), 8);
  stream.dispatch(MTLSizeMake(1, (n + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
}

void encode_qgemm_nax(
    OxilCommandStream& stream,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params) {
  auto& ctx = OxilContext::instance();
  const bool x_f16 = ((params.flags & 1u) != 0u);
  const std::uint32_t bits = params.bits;
  const std::uint32_t b_i = (bits == 2u) ? 0u : ((bits == 3u) ? 1u :
      ((bits == 4u) ? 2u : ((bits == 5u) ? 3u : ((bits == 6u) ? 4u : 5u))));

  // High-throughput prefill tile (`TM=64, TN=128, BK=32`, 8 SGs -> 2x A reuse on M5/M6!).
  if (params.M >= 49u && params.N >= 2048u && (!x_f16 || bits == 4u || bits == 8u)) {
    static thread_local __unsafe_unretained id<MTLComputePipelineState> s_tn128[6][2] = {};
    id<MTLComputePipelineState> pso = s_tn128[b_i][x_f16 ? 1 : 0];
    if (!pso) {
      const std::string fn = std::string("oxil_qgemm_q") + std::to_string(bits) +
          (x_f16 ? "_f16_nax_m4_l64_tn128" : "_nax_m4_l64_tn128");
      pso = ctx.get_pipeline(fn + "_v2", kQgemmM4NaxExtSource, fn.c_str(), 40u);
      s_tn128[b_i][x_f16 ? 1 : 0] = pso;
    }
    stream.set_pipeline(pso);
    stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2);
    stream.set_buffer(b, 3); stream.set_buffer(y, 4); stream.set_bytes(&params, sizeof(params), 5);
    stream.dispatch(MTLSizeMake((params.M + 63u) / 64u, (params.N + 127u) / 128u, 1), MTLSizeMake(256, 1, 1));
    return;
  }

  // Small-N high-occupancy tile (`TN=32, BK=64`, 4 SGs -> 2x TGs on KV/router across 40-core M5 Max!).
  if (!x_f16 && params.N <= 1024u && (bits == 4u || bits == 6u || bits == 8u) &&
      (params.M <= 16u || (bits == 4u && params.M >= 49u))) {
    const std::uint32_t ti = (params.M <= 8u) ? 0u : ((params.M <= 16u) ? 1u : 2u);
    const std::uint32_t tm = (ti == 0u) ? 8u : ((ti == 1u) ? 16u : 64u);
    const std::uint32_t sb = (bits == 4u) ? 0u : ((bits == 6u) ? 1u : 2u);
    static thread_local __unsafe_unretained id<MTLComputePipelineState> s_tn32[3][3] = {};
    id<MTLComputePipelineState> pso = s_tn32[sb][ti];
    if (!pso) {
      const std::string fn = std::string("oxil_qgemm_q") + std::to_string(bits) +
          "_nax_m4_tn32_l" + std::to_string(tm);
      pso = ctx.get_pipeline(fn + "_v2", kQgemmM4NaxExtSource, fn.c_str(), 40u);
      s_tn32[sb][ti] = pso;
    }
    stream.set_pipeline(pso);
    stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2);
    stream.set_buffer(b, 3); stream.set_buffer(y, 4); stream.set_bytes(&params, sizeof(params), 5);
    stream.dispatch(MTLSizeMake((params.M + tm - 1u) / tm, (params.N + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
    return;
  }

  const std::uint32_t tm_i = (params.M <= 8u) ? 0u : ((params.M <= 16u) ? 1u : ((params.M <= 32u) ? 2u : 3u));
  const std::uint32_t tm = (tm_i == 0u) ? 8u : ((tm_i == 1u) ? 16u : ((tm_i == 2u) ? 32u : 64u));
  static thread_local __unsafe_unretained id<MTLComputePipelineState> s_nax_q_pso[6][2][4] = {};
  id<MTLComputePipelineState> pso = s_nax_q_pso[b_i][x_f16 ? 1 : 0][tm_i];
  if (!pso) {
    const std::string fn = std::string("oxil_qgemm_q") + std::to_string(bits) +
        (x_f16 ? "_f16_nax_m4" : "_nax_m4") +
        ((tm == 64u) ? "_l64" : ((tm == 32u) ? "_l32" : ((tm == 16u) ? "_l16" : "")));
    pso = ctx.get_pipeline(fn + "_v13", kQgemmM4NaxSource, fn.c_str(), 40u);
    s_nax_q_pso[b_i][x_f16 ? 1 : 0][tm_i] = pso;
  }
  stream.set_pipeline(pso);
  stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2);
  stream.set_buffer(b, 3); stream.set_buffer(y, 4); stream.set_bytes(&params, sizeof(params), 5);
  stream.dispatch(MTLSizeMake((params.M + tm - 1u) / tm, (params.N + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
}

bool oxil_a8_nax_prefill_enabled(
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t bits, std::uint32_t gs, std::uint64_t w_off) noexcept {
  // Exact `m128_n64` NAX prefill hits ~51+ TFLOP/s on Apple10 with zero INT8 activation error,
  // so keep INT8 A8 opt-in via `OXIL_ENABLE_A8_PREFILL=1`.
  static const bool kEnabled = []() {
    const char* en = std::getenv("OXIL_ENABLE_A8_PREFILL");
    return en != nullptr && (en[0] == '1' || en[0] == 't' || en[0] == 'T');
  }();
  if (!kEnabled) return false;
  const auto& caps = OxilContext::instance().caps();
  if (!caps.has_metal4_nax) return false;
  const std::uint64_t align = (bits == 6u) ? 4u : 8u;
  return m >= 48u && n >= 2048u && (k % 64u) == 0u &&
      (bits == 4u || bits == 6u || bits == 8u) &&
      (gs == 64u || gs == 128u || gs == 256u) &&
      (w_off % align) == 0u;
}

void encode_quantize_x_i8_blk64(
    OxilCommandStream& stream,
    const BufRef& x, const BufRef& x_i8, const BufRef& x_sc, const BufRef& x_sum,
    std::uint32_t m, std::uint32_t k, bool x_f16) {
  static thread_local __unsafe_unretained id<MTLComputePipelineState> s_qx_pso = nil;
  if (!s_qx_pso) {
    s_qx_pso = OxilContext::instance().get_pipeline(
        "oxil_quantize_x_i8_blk64_v1", kQgemmM4NaxExtSource, "oxil_quantize_x_i8_blk64", 40u);
  }
  const std::uint32_t mkf[4] = {m, k, x_f16 ? 1u : 0u, 0u};
  stream.set_pipeline(s_qx_pso);
  stream.set_buffer(x, 0); stream.set_buffer(x_i8, 1); stream.set_buffer(x_sc, 2);
  stream.set_buffer(x_sum, 3); stream.set_bytes(mkf, sizeof(mkf), 4);
  stream.dispatch(MTLSizeMake(k >> 6u, m, 1), MTLSizeMake(64, 1, 1));
}

void encode_qgemm_a8_nax(
    OxilCommandStream& stream,
    const BufRef& x_i8, const BufRef& x_sc, const BufRef& x_sum,
    const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params) {
  const std::uint32_t bi = (params.bits == 4u) ? 0u : ((params.bits == 6u) ? 1u : 2u);
  static thread_local __unsafe_unretained id<MTLComputePipelineState> s_a8[3] = {};
  id<MTLComputePipelineState> pso = s_a8[bi];
  if (!pso) {
    const std::string fn = "oxil_qgemm_q" + std::to_string(params.bits) + "_a8_nax_m4_l64";
    pso = OxilContext::instance().get_pipeline(fn + "_v2", kQgemmM4NaxExtSource, fn.c_str(), 40u);
    s_a8[bi] = pso;
  }
  stream.set_pipeline(pso);
  stream.set_buffer(x_i8, 0); stream.set_buffer(x_sc, 1); stream.set_buffer(x_sum, 2);
  stream.set_buffer(w, 3); stream.set_buffer(s, 4); stream.set_buffer(b, 5);
  stream.set_buffer(y, 6); stream.set_bytes(&params, sizeof(params), 7);
  stream.dispatch(MTLSizeMake((params.M + 63u) / 64u, (params.N + 127u) / 128u, 1), MTLSizeMake(256, 1, 1));
}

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
    const BufRef* prescaled_x,
    const BufRef* prescaled_unscale) {
  auto& ctx = OxilContext::instance();
  const bool gs_ok = (gs == 32u || gs == 64u || gs == 128u || gs == 256u);
  if (!gs_ok || (k % 64u) != 0u) return false;
  if (m == 1u) {
    if (bits == 4u && (k & 255u) == 0u && (wg.offset % 8u) == 0u && (wu.offset % 8u) == 0u &&
        (x.offset % 8u) == 0u) {
      encode_q4_m1_swiglu(stream, x, wg, sg, bg, wu, su, bu, y, n, k, gs, dtype_flags);
      return true;
    }
    return false;
  }
  if (m == 2u) return false;

  const std::uint64_t w_al = (bits == 4u || bits == 8u || bits == 2u) ? 8u : 4u;
  if ((wg.offset % w_al) != 0u || (wu.offset % w_al) != 0u) return false;
  QgemmParams params{m, n, k, gs, bits, 0u, 0u, dtype_flags, 0u, 0u, 0u, 0u};

  // Tier 2 (M5/M6 Apple10+ NAX): ping-pong minimal-SRAM fused gate+up+SwiGLU/GELU for M=3..64.
  if (try_encode_qgemm_swiglu_nax_fast(
          stream, x, wg, sg, bg, wu, su, bu, y, params)) {
    return true;
  }
  if (stream.using_metal4() && ctx.caps().has_metal4_nax &&
      (dtype_flags & 1u) == 0u && (bits == 4u || bits == 6u || bits == 8u) && m <= 24u) {
    const std::uint32_t tm = 16u;
    const std::uint32_t bi = (bits == 4u) ? 0u : ((bits == 6u) ? 1u : 2u);
    static thread_local __unsafe_unretained id<MTLComputePipelineState> s_sw_nax[3] = {};
    id<MTLComputePipelineState> pso = s_sw_nax[bi];
    if (!pso) {
      const std::string fn = "oxil_qgemm_q" + std::to_string(bits) + "_nax_m4_swiglu_l16";
      pso = ctx.get_pipeline(fn + "_v2", kQgemmM4NaxExtSource, fn.c_str(), 40u);
      s_sw_nax[bi] = pso;
    }
    stream.set_pipeline(pso);
    stream.set_buffer(x, 0);
    stream.set_buffer(wg, 1); stream.set_buffer(sg, 2); stream.set_buffer(bg, 3);
    stream.set_buffer(wu, 4); stream.set_buffer(su, 5); stream.set_buffer(bu, 6);
    stream.set_buffer(y, 7); stream.set_bytes(&params, sizeof(params), 8);
    stream.dispatch(MTLSizeMake((m + tm - 1u) / tm, (n + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
    return true;
  }

  // Tier 0/1 (M1-M4 Apple7-Apple9): on Apple7/8 (`!raw_bf16`) with shared prescale active,
  // concurrent BN=64 `yt_m8_n64`/`m64_4x4` + fused `gated_elem(emit_prescale=1)` beats BN=32
  // single-buffered SwiGLU + separate prescale pass! On Apple9 (`raw_bf16`), `yt_m8_n32_swiglu`
  // (2 accs/SG -> 3 TGs/core) wins for M=3..8 and `yt_m16_n32_swiglu` wins for M=9..16.
  const bool raw_bf16 = ctx.caps().has_metal32_bfloat;
  if (raw_bf16 && !ctx.caps().has_metal4_nax &&
      qgemm_a9_reg_eligible(m, k, bits, gs, wg.offset) && (wu.offset % w_al) == 0u) {
    BufRef tbl{}, sums{};
    if (prescaled_x != nullptr && prescaled_unscale != nullptr) {
      tbl = *prescaled_x; sums = *prescaled_unscale;
    } else {
      tbl = arena.alloc_scratch(oxil_table16_bytes(m, k));
      sums = arena.alloc_scratch(oxil_sums32_bytes(m, k));
      encode_table16_x(stream, x, tbl, sums, m, k, (dtype_flags & 1u) != 0u);
      stream.barrier();
    }
    encode_qgemm_a9_reg_swiglu(stream, tbl, sums, wg, sg, bg, wu, su, bu, y, params);
    return true;
  }
  if (!raw_bf16 && prescaled_x != nullptr) return false;
  if (raw_bf16 && m >= 3u && m <= 8u && bits == 4u) {
    if ((x.offset % 8u) != 0u) return false;
    stream.set_pipeline(get_qgemm_multi_pso("oxil_qgemm_q4_yt_m8_n32_swiglu", gs));
    stream.set_buffer(x, 0); stream.set_buffer(x, 1);
    stream.set_buffer(wg, 2); stream.set_buffer(sg, 3); stream.set_buffer(bg, 4);
    stream.set_buffer(wu, 5); stream.set_buffer(su, 6); stream.set_buffer(bu, 7);
    stream.set_buffer(y, 8); stream.set_bytes(&params, sizeof(params), 9);
    stream.dispatch(MTLSizeMake((m + 7u) / 8u, (n + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
    return true;
  }
  if (raw_bf16 && (m < 9u || m > 16u)) return false;
  const bool use_yt16 = (m <= 16u && bits == 4u);
  const bool use_m64 = (m >= 17u);
  if (!use_yt16 && !use_m64) return false;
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
  if ((xm.offset % 8u) != 0u) return false;
  const char* fn = use_yt16 ? "oxil_qgemm_q4_yt_m16_n32_swiglu" : "oxil_qgemm_m64_swiglu";
  const std::uint32_t bm = use_yt16 ? 16u : 64u;
  stream.set_pipeline(get_qgemm_pso(fn, bits, gs));
  stream.set_buffer(xm, 0); stream.set_buffer(xu, 1);
  stream.set_buffer(wg, 2); stream.set_buffer(sg, 3); stream.set_buffer(bg, 4);
  stream.set_buffer(wu, 5); stream.set_buffer(su, 6); stream.set_buffer(bu, 7);
  stream.set_buffer(y, 8); stream.set_bytes(&params, sizeof(params), 9);
  stream.dispatch(MTLSizeMake((m + bm - 1u) / bm, (n + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
  return true;
}

void warmup_qgemm_psos(std::uint32_t bits, std::uint32_t gs) {
  auto& ctx = OxilContext::instance();
  (void)get_qgemm_pso("oxil_prescale_x", 4, 64);
  warmup_qgemm_direct_psos(bits, gs);
  warmup_qgemm_nax_fast_psos(bits);
  // Routed skinny shapes (`M = 3..4`; `M = 5..8` for 8-bit and small-`N` 4-bit): compile ahead of first decode.
  if (ctx.caps().has_metal4_nax && (bits == 4u || bits == 8u)) {
    for (std::uint32_t tg : {64u, 128u}) {
      (void)get_skinny_qgemm_pso("oxil_qgemm_skinny_m", bits, gs, 4u, tg, 2u);
      (void)get_skinny_qgemm_pso("oxil_qgemm_skinny_m", bits, gs, 8u, tg, 2u);
    }
  }
  if (bits == 0u) {
    (void)get_dense_router_pso(1u);
    (void)get_dense_router_pso(2u);
    (void)get_qgemm_pso("oxil_dense_bf16_qmv_l12", 4, 64);
    (void)get_qgemm_pso("oxil_dense_bf16_mma_fast", 4, 64);
    (void)get_qgemm_pso("oxil_dense_bf16_mma_wn4", 4, 64);
    (void)get_qgemm_pso("oxil_dense_bf16_m32_2x4", 4, 64);
    (void)get_qgemm_pso("oxil_dense_bf16_m64_4x4", 4, 64);
    if (ctx.caps().has_metal32_bfloat) {
      (void)get_qgemm_pso("oxil_dense_bf16_mma_fast", 4, 64, true);
      (void)get_qgemm_pso("oxil_dense_bf16_mma_wn4", 4, 64, true);
    }
    if (ctx.caps().has_metal4_nax) {
      for (const char* fn : {"oxil_dense_bf16_nax_m4_l8", "oxil_dense_bf16_nax_m4",
                             "oxil_dense_bf16_nax_m4_l32", "oxil_dense_bf16_nax_m4_l64"}) {
        (void)ctx.get_pipeline(std::string(fn) + "_v10", kQgemmM4NaxSource, fn, 40u);
      }
    }
    return;
  }
  (void)get_qgemm_pso("oxil_qmv_vec_l12", bits, gs);
  if (bits != 5u) (void)get_qgemm_pso("oxil_qmv_m2_fast", bits, gs);
  (void)get_qgemm_pso("oxil_qgemm_mma_fast", bits, gs);
  (void)get_qgemm_pso("oxil_qgemm_mma_wn4", bits, gs);
  (void)get_qgemm_pso("oxil_qgemm_q4_m32_2x4", bits, gs);
  (void)get_qgemm_pso("oxil_qgemm_q4_m64_4x4", bits, gs);
  (void)get_qgemm_pso("oxil_qgemm_m64_swiglu", bits, gs);
  (void)get_qgemm_pso("oxil_lm_head_argmax_f32_stage1", bits, gs);
  if (bits != 5u) (void)get_qgemm_pso("oxil_lm_head_argmax_m2_stage1", bits, gs);
  (void)get_qgemm_pso("oxil_lm_head_argmax_stage1", bits, gs);
  (void)get_qgemm_pso("oxil_lm_head_argmax_stage2", bits, gs);
  if (ctx.caps().has_metal32_bfloat) {
    (void)get_qgemm_pso("oxil_qgemm_mma_wn4", bits, gs, true);
    (void)get_qgemm_pso("oxil_lm_head_argmax_stage1", bits, gs, true);
    if (!ctx.caps().has_metal4_nax) warmup_a9_reg_psos(bits, gs);
  }
  if (bits == 4u) {
    for (const char* fn : {"oxil_qmv_q4_m1_2rq", "oxil_qmv_q4_m1_32l2r", "oxil_qmv_q4_m1_swiglu",
                           "oxil_qgemm_q4_yt_m8_n32_wk2",
                           "oxil_qgemm_q4_yt_m8_n64", "oxil_qgemm_q4_yt_m16_n64",
                           "oxil_qgemm_q4_yt_m16_n32_swiglu", "oxil_qgemm_q4_m8_wk4",
                           "oxil_lm_head_argmax_q4_yt_m8_n64", "oxil_lm_head_argmax_q4_yt_m16_n64"}) {
      (void)get_qgemm_pso(fn, 4, gs);
    }
    (void)get_qgemm_multi_pso("oxil_qgemm_q4_multi4_yt_m8_n64", gs);
    (void)get_qgemm_multi_pso("oxil_qgemm_q4_multi4_yt_m16_n64", gs);
    (void)get_qgemm_multi_pso("oxil_qgemm_q4_yt_m8_n32_swiglu", gs);
  }
  if (ctx.caps().has_metal4_nax &&
      (bits == 2u || bits == 3u || bits == 4u || bits == 5u || bits == 6u || bits == 8u)) {
    const std::string pfx = "oxil_qgemm_q" + std::to_string(bits) + "_nax_m4";
    for (const char* suf : {"", "_l16", "_l32", "_l64"}) {
      const std::string fn = pfx + suf;
      (void)ctx.get_pipeline(fn + "_v13", kQgemmM4NaxSource, fn.c_str(), 40u);
    }
    if (bits == 4u) {
      (void)get_qgemm_nax_multi_pso(false, false);
      (void)get_qgemm_nax_multi_pso(false, true);
    }
    const std::string fn128 = pfx + "_l64_tn128";
    (void)ctx.get_pipeline(fn128 + "_v2", kQgemmM4NaxExtSource, fn128.c_str(), 40u);
    if (bits == 4u || bits == 6u || bits == 8u) {
      for (const char* suf : {"_tn32_l8", "_tn32_l16", "_swiglu_l16", "_swiglu_l64"}) {
        const std::string fn = pfx + suf;
        (void)ctx.get_pipeline(fn + "_v2", kQgemmM4NaxExtSource, fn.c_str(), 40u);
      }
      if (bits == 4u) {
        const std::string fn32 = pfx + "_tn32_l64";
        (void)ctx.get_pipeline(fn32 + "_v2", kQgemmM4NaxExtSource, fn32.c_str(), 40u);
      }
      const std::string a8 = "oxil_qgemm_q" + std::to_string(bits) + "_a8_nax_m4_l64";
      (void)ctx.get_pipeline(a8 + "_v2", kQgemmM4NaxExtSource, a8.c_str(), 40u);
      (void)ctx.get_pipeline("oxil_quantize_x_i8_blk64_v1", kQgemmM4NaxExtSource, "oxil_quantize_x_i8_blk64", 40u);
    }
    const std::string ap = "oxil_lm_head_argmax_q" + std::to_string(bits) + "_nax_m4";
    for (const char* suf : {"", "_l16"}) {
      const std::string fn = ap + suf;
      (void)ctx.get_pipeline(fn + "_v13", kQgemmM4NaxSource, fn.c_str(), 40u);
    }
  }
}

}  // namespace oxil::metal
