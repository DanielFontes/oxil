#import "oxil_qgemm_a9_reg.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#import "shaders/oxil_table16_common.hpp"
#import "shaders/qgemm_m3_a9_fine.hpp"
#import "shaders/qgemm_m3_a9_reg.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace oxil::metal {

namespace {

inline std::uint64_t hash_a9_key(const char* fn, std::uint64_t salt) noexcept {
  std::uint64_t h = 14695981039346656037ULL ^ salt;
  for (const char* p = fn; *p; ++p) { h ^= static_cast<std::uint8_t>(*p); h *= 1099511628211ULL; }
  return h;
}

id<MTLComputePipelineState> get_a9_lane_probe_pso() {
  static thread_local __unsafe_unretained id<MTLComputePipelineState> s_pso = nil;
  if (!s_pso) {
    s_pso = OxilContext::instance().get_pipeline(
        "oxil_a9_lane_probe_v1", kA9LaneProbeSource.c_str(), "oxil_a9_lane_probe", 32u);
  }
  return s_pso;
}

id<MTLComputePipelineState> get_a9_table16_pso() {
  static thread_local __unsafe_unretained id<MTLComputePipelineState> s_pso = nil;
  if (!s_pso) {
    s_pso = OxilContext::instance().get_pipeline(
        "oxil_table16_x_v1", kA9Table16PrepSource.c_str(), "oxil_table16_x", 32u);
  }
  return s_pso;
}

id<MTLComputePipelineState> get_a9_cached_pso(
    bool is_fine, const char* fn_name, std::uint32_t bits, std::uint32_t gs) {
  const std::uint64_t salt = (static_cast<std::uint64_t>(bits) << 8u)
      | (static_cast<std::uint64_t>(gs) << 16u) | (is_fine ? 0xA902ULL : 0xA901ULL) << 48u;
  const std::uint64_t h = hash_a9_key(fn_name, salt);
  thread_local std::unordered_map<std::uint64_t, id<MTLComputePipelineState>> tl;
  auto it = tl.find(h);
  if (it != tl.end()) return it->second;

  auto& ctx = OxilContext::instance();
  const std::string key = std::string(is_fine ? "a9fine1_" : "a9reg1_") + fn_name
      + "_b" + std::to_string(bits) + "_g" + std::to_string(gs);
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  if (!pso) {
    const std::string src = is_fine
        ? build_qgemm_a9_fine_source(static_cast<int>(bits), static_cast<int>(gs))
        : build_qgemm_a9_reg_source(static_cast<int>(bits), static_cast<int>(gs));
    pso = ctx.get_pipeline(key, src.c_str(), fn_name, 32u);
  }
  tl.emplace(h, pso);
  return pso;
}

inline std::uint16_t a9_f32_to_bf16(float v) noexcept {
  std::uint32_t u = 0u; std::memcpy(&u, &v, 4u);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return static_cast<std::uint16_t>(u >> 16u);
}
inline float a9_bf16_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
  float v = 0.0f; std::memcpy(&v, &u, 4u); return v;
}
inline float a9_f16_to_f32(std::uint16_t bits) noexcept {
  __fp16 h = 0; std::memcpy(&h, &bits, 2u); return static_cast<float>(h);
}
inline std::uint32_t a9_tile_l(std::uint32_t m) {
  if (m == 0u || m > 32u) throw std::invalid_argument("oxil_qgemm_a9_reg requires 1 <= M <= 32");
  return (m + 7u) >> 3u;
}

// Lazy `< 2 ms` boot self-test on Apple9+ (1 Metal 3 CB: lane_probe + M=12 N=64 K=128 Q4 outlier parity).
bool run_a9_reg_boot_selftest() {
  auto& ctx = OxilContext::instance();
  id<MTLDevice> dev = ctx.device();
  if (!dev || !ctx.caps().has_metal32_bfloat) return false;

  constexpr std::uint32_t M = 12u, N = 64u, K = 128u, BITS = 4u, GS = 64u, L = 2u, NG = K / GS;
  constexpr std::uint64_t b_pa = 128ULL, b_pb = 128ULL, b_pc = 256ULL, b_pk = 128ULL;
  constexpr std::uint64_t b_x = std::uint64_t(M) * K * 2ULL, b_t = 16ULL * L * K, b_sm = L * K;
  constexpr std::uint64_t b_w = std::uint64_t(N) * K / 2ULL, b_sb = std::uint64_t(N) * NG * 2ULL;
  constexpr std::uint64_t b_y = std::uint64_t(M) * N * 2ULL;
  auto al = [](std::uint64_t v) { return (v + 255ULL) & ~255ULL; };
  std::uint64_t off = 0ULL;
  const auto o_pa = off; off = al(off + b_pa); const auto o_pb = off; off = al(off + b_pb);
  const auto o_pc = off; off = al(off + b_pc); const auto o_pk = off; off = al(off + b_pk);
  const auto o_x  = off; off = al(off + b_x);  const auto o_t  = off; off = al(off + b_t);
  const auto o_sm = off; off = al(off + b_sm); const auto o_w  = off; off = al(off + b_w);
  const auto o_s  = off; off = al(off + b_sb); const auto o_b  = off; off = al(off + b_sb);
  const auto o_y  = off; off = al(off + b_y);

  OxilArena arena(dev, 4096ULL, off + 256ULL);
  auto* pa = static_cast<std::uint16_t*>(arena.shared_ptr(o_pa));
  auto* pb = static_cast<std::uint16_t*>(arena.shared_ptr(o_pb));
  auto* pc = static_cast<float*>(arena.shared_ptr(o_pc));
  auto* pk = static_cast<std::uint16_t*>(arena.shared_ptr(o_pk));
  auto* px = static_cast<std::uint16_t*>(arena.shared_ptr(o_x));
  auto* pw = static_cast<std::uint8_t*>(arena.shared_ptr(o_w));
  auto* ps = static_cast<std::uint16_t*>(arena.shared_ptr(o_s));
  auto* pb_q = static_cast<std::uint16_t*>(arena.shared_ptr(o_b));
  auto* py = static_cast<std::uint16_t*>(arena.shared_ptr(o_y));

  for (std::uint32_t i = 0u; i < 64u; ++i) {
    pa[i] = static_cast<std::uint16_t>(0x4300u | (i & 63u));
    pb[i] = a9_f32_to_bf16(static_cast<float>(static_cast<int>((i * 5u + 3u) % 11u) - 5));
  }
  std::memset(pc, 0, b_pc); std::memset(pk, 0, b_pk); std::memset(py, 0, b_y);

  std::uint64_t rng = 0xA9B007C0DE123456ULL;
  auto next_f = [&]() -> float {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<float>((rng >> 40u) & 0xFFFFFFu) / float(1u << 24u)) * 2.0f - 1.0f;
  };
  for (std::uint32_t m = 0u; m < M; ++m)
    for (std::uint32_t k = 0u; k < K; ++k)
      px[m * K + k] = a9_f32_to_bf16((k == 7u) ? (next_f() * 50.0f) : (next_f() * 0.1f));
  for (std::uint64_t i = 0u; i < b_w; ++i) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    pw[i] = static_cast<std::uint8_t>(rng >> 56u);
  }
  for (std::uint32_t i = 0u; i < N * NG; ++i) {
    ps[i] = a9_f32_to_bf16(0.0005f + 0.002f * std::fabs(next_f()));
    pb_q[i] = a9_f32_to_bf16(next_f() * 0.01f);
  }

  OxilCommandStream stream(/*prefer_metal4=*/false, /*attach_weights=*/false);
  stream.begin();
  stream.set_pipeline(get_a9_lane_probe_pso());
  stream.set_buffer(arena.shared_ref(o_pa, b_pa), 0);
  stream.set_buffer(arena.shared_ref(o_pb, b_pb), 1);
  stream.set_buffer(arena.shared_ref(o_pc, b_pc), 2);
  stream.set_buffer(arena.shared_ref(o_pk, b_pk), 3);
  stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
  encode_table16_x(
      stream, arena.shared_ref(o_x, b_x), arena.shared_ref(o_t, b_t),
      arena.shared_ref(o_sm, b_sm), M, K, false);
  stream.barrier();
  // `flags = 4u` (`y_f16 = true`) avoids 7-bit BF16 output rounding floor (~1.5e-3).
  const QgemmParams params{M, N, K, GS, BITS, 0u, 0u, 4u, 0u, 0u, 0u, 0u};
  encode_qgemm_a9_reg(
      stream, arena.shared_ref(o_t, b_t), arena.shared_ref(o_sm, b_sm),
      arena.shared_ref(o_w, b_w), arena.shared_ref(o_s, b_sb), arena.shared_ref(o_b, b_sb),
      arena.shared_ref(o_y, b_y), params, /*force_variant=*/1u);
  stream.commit_and_wait();

  for (std::uint32_t lane = 0u; lane < 32u; ++lane) {
    const std::uint32_t r = oxil_a9_lane_row(lane), c0 = oxil_a9_lane_col0(lane);
    if (pk[lane * 2u] != pa[r * 8u + c0] || pk[lane * 2u + 1u] != pa[r * 8u + c0 + 1u]) {
      std::fprintf(stderr, "[oxil-metal] warn: a9 lane_probe bijection mismatch at lane=%u\n", lane);
      return false;
    }
  }
  for (std::uint32_t r = 0u; r < 8u; ++r) {
    for (std::uint32_t c = 0u; c < 8u; ++c) {
      double ref = 0.0;
      for (std::uint32_t k = 0u; k < 8u; ++k)
        ref += double(a9_bf16_to_f32(pa[r * 8u + k])) * double(a9_bf16_to_f32(pb[k * 8u + c]));
      if (pc[r * 8u + c] != static_cast<float>(ref)) {
        std::fprintf(stderr, "[oxil-metal] warn: a9 lane_probe MMA ULP error at (%u,%u)\n", r, c);
        return false;
      }
    }
  }

  double dsq = 0.0, rsq = 0.0, max_abs = 0.0;
  for (std::uint32_t m = 0u; m < M; ++m) {
    for (std::uint32_t n = 0u; n < N; ++n) {
      double acc = 0.0;
      const std::uint8_t* wrow = pw + std::size_t(n) * (K / 2u);
      for (std::uint32_t k = 0u; k < K; ++k) {
        const std::uint32_t q = (wrow[k >> 1u] >> ((k & 1u) * 4u)) & 0xFu;
        const std::uint32_t g = k / GS;
        acc += double(a9_bf16_to_f32(px[m * K + k])) *
            (double(q) * double(a9_bf16_to_f32(ps[n * NG + g])) + double(a9_bf16_to_f32(pb_q[n * NG + g])));
      }
      const double d = std::fabs(double(a9_f16_to_f32(py[m * N + n])) - acc);
      dsq += d * d; rsq += acc * acc; max_abs = std::max(max_abs, d);
    }
  }
  const double rel_l2 = std::sqrt(dsq) / (std::sqrt(rsq) + 1e-12);
  if (!(rel_l2 < 1e-3 && max_abs < 2e-2)) {
    std::fprintf(stderr, "[oxil-metal] warn: a9 reg selftest failed: rel_l2=%.6g max_abs=%.6g\n",
        rel_l2, max_abs);
    return false;
  }
  return true;
}

}  // namespace

bool oxil_a9_reg_available() noexcept {
  static std::once_flag once;
  static bool ok = false;
  std::call_once(once, []() {
    const char* no = std::getenv("OXIL_NO_A9_REG");
    if ((no && no[0] != '\0' && no[0] != '0') || !OxilContext::instance().caps().has_metal32_bfloat) {
      ok = false;
      return;
    }
    @autoreleasepool {
      @try {
        try { ok = run_a9_reg_boot_selftest(); } catch (...) { ok = false; }
      } @catch (...) { ok = false; }
    }
  });
  return ok;
}

bool qgemm_a9_reg_eligible(
    std::uint32_t m, std::uint32_t k, std::uint32_t bits, std::uint32_t gs,
    std::uint64_t w_off) noexcept {
  const bool bits_ok = (bits == 2u || bits == 3u || bits == 4u || bits == 5u || bits == 6u || bits == 8u);
  const bool gs_ok = (gs == 32u || gs == 64u || gs == 128u || gs == 256u);
  const std::uint64_t align = (bits == 4u || bits == 8u) ? 4u : ((bits == 2u || bits == 6u) ? 2u : 1u);
  return m >= 3u && m <= 32u && (k % 64u) == 0u && bits_ok && gs_ok && (k % gs) == 0u
      && (w_off % align) == 0u && oxil_a9_reg_available();
}

void encode_table16_x(
    OxilCommandStream& stream, const BufRef& x, const BufRef& table, const BufRef& sums32,
    std::uint32_t m, std::uint32_t k, bool x_f16) {
  const std::uint32_t l = a9_tile_l(m);
  const std::uint32_t mkf[4] = {m, k, x_f16 ? 1u : 0u, l};
  stream.set_pipeline(get_a9_table16_pso());
  stream.set_buffer(x, 0); stream.set_buffer(table, 1); stream.set_buffer(sums32, 2);
  stream.set_bytes(mkf, sizeof(mkf), 3);
  stream.dispatch(MTLSizeMake(k >> 5u, l, 1), MTLSizeMake(128, 1, 1));
}

void encode_qgemm_a9_reg(
    OxilCommandStream& stream, const BufRef& table, const BufRef& sums32,
    const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params, std::uint32_t force_variant) {
  const std::uint32_t l = a9_tile_l(params.M);
  std::uint32_t var = force_variant;
  if (var == 0u) var = (params.N <= 1024u && params.K >= 128u) ? 3u : ((params.N <= 4096u) ? 2u : 1u);
  const char* stem = (var == 3u) ? "oxil_qgemm_a9_reg_n16_wk4_l"
      : ((var == 2u) ? "oxil_qgemm_a9_reg_n32_wk2_l" : "oxil_qgemm_a9_reg_n64_l");
  const std::uint32_t bn = (var == 3u) ? 16u : ((var == 2u) ? 32u : 64u);
  const std::string fn = std::string(stem) + std::to_string(l);
  stream.set_pipeline(get_a9_cached_pso(false, fn.c_str(), params.bits, params.group_size));
  stream.set_buffer(table, 0); stream.set_buffer(sums32, 1); stream.set_buffer(w, 2);
  stream.set_buffer(s, 3); stream.set_buffer(b, 4); stream.set_buffer(y, 5);
  stream.set_bytes(&params, sizeof(params), 6);
  stream.dispatch(MTLSizeMake(1, (params.N + bn - 1u) / bn, 1), MTLSizeMake(128, 1, 1));
}

void encode_qgemm_a9_reg_swiglu(
    OxilCommandStream& stream, const BufRef& table, const BufRef& sums32,
    const BufRef& wg, const BufRef& sg, const BufRef& bg,
    const BufRef& wu, const BufRef& su, const BufRef& bu,
    const BufRef& y, const QgemmParams& params) {
  const std::string fn = "oxil_qgemm_a9_reg_swiglu_l" + std::to_string(a9_tile_l(params.M));
  stream.set_pipeline(get_a9_cached_pso(false, fn.c_str(), params.bits, params.group_size));
  stream.set_buffer(table, 0); stream.set_buffer(sums32, 1);
  stream.set_buffer(wg, 2); stream.set_buffer(sg, 3); stream.set_buffer(bg, 4);
  stream.set_buffer(wu, 5); stream.set_buffer(su, 6); stream.set_buffer(bu, 7);
  stream.set_buffer(y, 8); stream.set_bytes(&params, sizeof(params), 9);
  stream.dispatch(MTLSizeMake(1, (params.N + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
}

std::uint32_t encode_lm_head_argmax_a9_reg_stage1(
    OxilCommandStream& stream, const BufRef& table, const BufRef& sums32,
    const BufRef& w, const BufRef& s, const BufRef& b,
    const BufRef& tile_vals, const BufRef& tile_ids, const QgemmParams& params) {
  const std::uint32_t n_tiles = (params.N + 63u) / 64u;
  const std::string fn = "oxil_lm_head_argmax_a9_reg_l" + std::to_string(a9_tile_l(params.M));
  stream.set_pipeline(get_a9_cached_pso(false, fn.c_str(), params.bits, params.group_size));
  stream.set_buffer(table, 0); stream.set_buffer(sums32, 1); stream.set_buffer(w, 2);
  stream.set_buffer(s, 3); stream.set_buffer(b, 4);
  stream.set_buffer(tile_vals, 5); stream.set_buffer(tile_ids, 6);
  stream.set_bytes(&params, sizeof(params), 7);
  stream.dispatch(MTLSizeMake(1, n_tiles, 1), MTLSizeMake(128, 1, 1));
  return n_tiles;
}

void encode_qgemm_a9_fine_staged(
    OxilCommandStream& stream, const BufRef& x,
    const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params, std::uint32_t force_bm) {
  const std::uint32_t bm = (force_bm != 0u) ? force_bm
      : ((params.M <= 24u) ? 24u : ((params.M <= 40u) ? 40u : ((params.M <= 48u) ? 48u : 56u)));
  const std::string fn = "oxil_qgemm_a9_fine_m" + std::to_string(bm);
  stream.set_pipeline(get_a9_cached_pso(true, fn.c_str(), params.bits, params.group_size));
  stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2);
  stream.set_buffer(b, 3); stream.set_buffer(y, 4); stream.set_bytes(&params, sizeof(params), 5);
  stream.dispatch(
      MTLSizeMake((params.M + bm - 1u) / bm, (params.N + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
}

void warmup_a9_reg_psos(std::uint32_t bits, std::uint32_t gs) {
  if (!oxil_a9_reg_available()) return;
  if (!(bits == 2u || bits == 3u || bits == 4u || bits == 5u || bits == 6u || bits == 8u)) return;
  if (!(gs == 32u || gs == 64u || gs == 128u || gs == 256u)) return;
  (void)get_a9_table16_pso();
  for (const char* stem : {"oxil_qgemm_a9_reg_n64_l", "oxil_qgemm_a9_reg_n32_wk2_l",
                           "oxil_qgemm_a9_reg_n16_wk4_l", "oxil_qgemm_a9_reg_swiglu_l",
                           "oxil_lm_head_argmax_a9_reg_l"}) {
    for (int l = 1; l <= 4; ++l) {
      const std::string fn = std::string(stem) + std::to_string(l);
      (void)get_a9_cached_pso(false, fn.c_str(), bits, gs);
    }
  }
  for (const char* fn : {"oxil_qgemm_a9_fine_m24", "oxil_qgemm_a9_fine_m40",
                         "oxil_qgemm_a9_fine_m48", "oxil_qgemm_a9_fine_m56"}) {
    (void)get_a9_cached_pso(true, fn, bits, gs);
  }
}

}  // namespace oxil::metal
