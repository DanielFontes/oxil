#import "oxil_qgemm.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#import "shaders/qgemm_m3_skinny.hpp"
#import "shaders/qgemm_m4_nax.hpp"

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
  const std::string key = std::string("sk4_") + fn_name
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

}  // namespace

bool qgemm_skinny_eligible(
    std::uint32_t m, std::uint32_t k, std::uint32_t bits, std::uint32_t gs) noexcept {
  return m >= 3u && m <= 8u && (k % 256u) == 0u
      && (bits == 3u || bits == 4u || bits == 5u || bits == 8u)
      && (gs == 32u || gs == 64u || gs == 128u);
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
    pso = ctx.get_pipeline(fn + "_v10", kQgemmM4NaxSource, fn.c_str(), 40u);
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

void warmup_qgemm_psos(std::uint32_t bits, std::uint32_t gs) {
  auto& ctx = OxilContext::instance();
  (void)get_qgemm_pso("oxil_prescale_x", 4, 64);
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
  (void)get_qgemm_pso("oxil_lm_head_argmax_f32_stage1", bits, gs);
  if (bits != 5u) (void)get_qgemm_pso("oxil_lm_head_argmax_m2_stage1", bits, gs);
  (void)get_qgemm_pso("oxil_lm_head_argmax_stage1", bits, gs);
  (void)get_qgemm_pso("oxil_lm_head_argmax_stage2", bits, gs);
  if (ctx.caps().has_metal32_bfloat) {
    (void)get_qgemm_pso("oxil_qgemm_mma_wn4", bits, gs, true);
    (void)get_qgemm_pso("oxil_lm_head_argmax_stage1", bits, gs, true);
  }
  if (bits == 4u) {
    for (const char* fn : {"oxil_qmv_q4_m1_2rq", "oxil_qmv_q4_m1_32l2r", "oxil_qmv_q4_m1_swiglu",
                           "oxil_qgemm_q4_yt_m8_n64", "oxil_qgemm_q4_m8_wk4",
                           "oxil_lm_head_argmax_q4_yt_m8_n64"}) {
      (void)get_qgemm_pso(fn, 4, gs);
    }
  }
  if (ctx.caps().has_metal4_nax &&
      (bits == 2u || bits == 3u || bits == 4u || bits == 5u || bits == 6u || bits == 8u)) {
    const std::string pfx = "oxil_qgemm_q" + std::to_string(bits) + "_nax_m4";
    for (const char* suf : {"", "_l16", "_l32", "_l64"}) {
      const std::string fn = pfx + suf;
      (void)ctx.get_pipeline(fn + "_v10", kQgemmM4NaxSource, fn.c_str(), 40u);
    }
    const std::string ap = "oxil_lm_head_argmax_q" + std::to_string(bits) + "_nax_m4";
    for (const char* suf : {"", "_l16"}) {
      const std::string fn = ap + suf;
      (void)ctx.get_pipeline(fn + "_v10", kQgemmM4NaxSource, fn.c_str(), 40u);
    }
  }
}

}  // namespace oxil::metal
