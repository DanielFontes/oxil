#import "oxil_qgemm_a9_reg.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#import "oxil_qgemm.hpp"
#import "shaders/oxil_table16_common.hpp"
#import "shaders/qgemm_m3_a9_fine.hpp"
#import "shaders/qgemm_m3_a9_reg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
namespace oxil::metal {
namespace {
inline std::uint16_t f32_to_bf16_a9(float v) noexcept {
  if (std::isnan(v)) return 0x7FC0u;
  std::uint32_t u = 0u; std::memcpy(&u, &v, 4u); u += 0x7FFFu + ((u >> 16u) & 1u); return std::uint16_t(u >> 16u);
}
inline float bf16_to_f32_a9(std::uint16_t h) noexcept {
  const std::uint32_t u = std::uint32_t(h) << 16u; float v = 0.0f; std::memcpy(&v, &u, 4u); return v;
}
inline std::uint16_t f32_to_f16_a9(float v) noexcept {
  __fp16 h = static_cast<__fp16>(v); std::uint16_t b = 0u; std::memcpy(&b, &h, 2u); return b;
}
inline float f16_to_f32_a9(std::uint16_t b) noexcept {
  __fp16 h = 0; std::memcpy(&h, &b, 2u); return static_cast<float>(h);
}
struct A9Rng {
  std::uint64_t s = 0x025A9B16C0FFEE42ULL;
  std::uint64_t next() noexcept { return s = s * 6364136223846793005ULL + 1442695040888963407ULL; }
  float next_f() noexcept { return (float((next() >> 40u) & 0xFFFFFFu) / float(1u << 24u)) * 2.0f - 1.0f; }
  std::uint8_t next_u8() noexcept { return static_cast<std::uint8_t>(next() >> 56u); }
};
struct BufBump {
  std::uint64_t off = 0ULL;
  std::uint64_t take(std::uint64_t n) noexcept { const auto r = off; off = (off + n + 255ULL) & ~255ULL; return r; }
};
inline std::uint32_t unpack_ref(const std::uint8_t* row, std::uint32_t k, std::uint32_t bits) noexcept {
  const std::uint64_t bp = std::uint64_t(k) * bits, by = bp >> 3u;
  const std::uint32_t sh = std::uint32_t(bp & 7ULL);
  std::uint32_t w = row[by];
  if (sh + bits > 8u) w |= std::uint32_t(row[by + 1u]) << 8u;
  return (w >> sh) & ((1u << bits) - 1u);
}
inline double cpu_ref_dot(
    const std::uint16_t* x, const std::uint8_t* w, const std::uint16_t* sc, const std::uint16_t* bi,
    std::uint32_t m, std::uint32_t sr, std::uint32_t K, std::uint32_t bits, std::uint32_t gs, bool f16) noexcept {
  const std::uint32_t ng = K / gs;
  const std::uint8_t* wr = w + std::size_t(sr) * (std::size_t(K) * bits / 8u);
  auto ld = [&](std::uint16_t v) { return f16 ? f16_to_f32_a9(v) : bf16_to_f32_a9(v); };
  double acc = 0.0;
  for (std::uint32_t k = 0u; k < K; ++k) {
    const std::uint32_t g = k / gs;
    acc += double(ld(x[std::size_t(m) * K + k])) *
        (double(unpack_ref(wr, k, bits)) * double(ld(sc[std::size_t(sr) * ng + g])) + double(ld(bi[std::size_t(sr) * ng + g])));
  }
  return acc;
}
inline void cpu_unpack8_a9(const std::uint8_t* p, std::uint32_t bits, std::uint16_t a_bf[4][2]) noexcept {
  auto put = [&](int q, std::uint32_t c0, std::uint32_t c1) {
    a_bf[q][0] = (bits == 8u) ? f32_to_bf16_a9(float(c0)) : std::uint16_t(0x4300u | c0);
    a_bf[q][1] = (bits == 8u) ? f32_to_bf16_a9(float(c1)) : std::uint16_t(0x4300u | c1);
  };
  if (bits == 4u) {
    std::uint32_t u = 0u; std::memcpy(&u, p, 4u);
    for (int q = 0; q < 4; ++q) put(q, (u >> (q * 4)) & 0xFu, (u >> (q * 4 + 16)) & 0xFu);
  } else if (bits == 8u) {
    for (int q = 0; q < 4; ++q) put(q, p[q], p[q + 4]);
  } else if (bits == 2u) {
    std::uint16_t h = 0u; std::memcpy(&h, p, 2u);
    const std::uint32_t v = (h & 0xFFu) | ((std::uint32_t(h) & 0xFF00u) << 8u);
    for (int q = 0; q < 4; ++q) put(q, (v >> (q * 2)) & 3u, (v >> (q * 2 + 16)) & 3u);
  } else if (bits == 3u) {
    const std::uint32_t u = p[0] | (std::uint32_t(p[1]) << 8u) | (std::uint32_t(p[2]) << 16u);
    const std::uint32_t v = (u & 0xFFFu) | ((u & 0xFFF000u) << 4u);
    for (int q = 0; q < 4; ++q) put(q, (v >> (q * 3)) & 7u, (v >> (q * 3 + 16)) & 7u);
  } else if (bits == 5u) {
    const std::uint32_t lo = p[0] | (std::uint32_t(p[1]) << 8u) | (std::uint32_t(p[2]) << 16u) | (std::uint32_t(p[3]) << 24u);
    const std::uint32_t h20 = (lo >> 20u) | (std::uint32_t(p[4]) << 12u);
    for (int q = 0; q < 4; ++q) put(q, (lo >> (q * 5)) & 0x1Fu, (h20 >> (q * 5)) & 0x1Fu);
  } else {
    std::uint16_t u16[3]; std::memcpy(u16, p, 6u);
    const std::uint32_t lo24 = u16[0] | ((std::uint32_t(u16[1]) & 0xFFu) << 16u);
    const std::uint32_t hi24 = (std::uint32_t(u16[1]) >> 8u) | (std::uint32_t(u16[2]) << 8u);
    for (int q = 0; q < 4; ++q) put(q, (lo24 >> (q * 6)) & 0x3Fu, (hi24 >> (q * 6)) & 0x3Fu);
  }
}

void compile_msl32_and_check(
    id<MTLDevice> dev, const std::string& src, const char* tag, const std::vector<const char*>& fns) {
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  opts.languageVersion = static_cast<MTLLanguageVersion>((3 << 16) + 2);
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
#endif
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
  if (!lib) throw std::runtime_error(std::string("A9 MSL 3.2 compile failed (") + tag + "): "
      + (err ? std::string(err.localizedDescription.UTF8String) : "unknown"));
  for (const char* fn : fns)
    if (![lib newFunctionWithName:[NSString stringWithUTF8String:fn]])
      throw std::runtime_error(std::string("A9 MSL 3.2 missing fn ") + fn + " in " + tag);
}

void verify_all_a9_msl32_compiles(id<MTLDevice> dev) {
  const std::string t16_inst = std::string("#include <metal_stdlib>\nusing namespace metal;\n") + kOxilTable16CommonMsl
      + "kernel void oxil_t16_chk(device bfloat* tb [[buffer(0)]], device ushort* tu [[buffer(1)]], "
        "device float* sm [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "  oxil_t16_write(tb, 64u, 0u, tid, bfloat(1.0bf)); oxil_t16_write(tu, 64u, 0u, tid, ushort(0x3F80u));\n"
        "  oxil_t16_zero_row(tb, sm, 64u, 1u, tid, 32u); oxil_t16_zero_row(tu, sm, 64u, 2u, tid, 32u);\n}\n";
  compile_msl32_and_check(dev, t16_inst, "a9_t16_helpers", {"oxil_t16_chk"});
  compile_msl32_and_check(dev, kA9LaneProbeSource, "a9_lane_probe", {"oxil_a9_lane_probe"});
  compile_msl32_and_check(dev, kA9Table16PrepSource, "a9_table16_x", {"oxil_table16_x"});
  const std::vector<const char*> reg_fns = {
      "oxil_qgemm_a9_reg_n64_l1", "oxil_qgemm_a9_reg_n64_l2", "oxil_qgemm_a9_reg_n64_l3", "oxil_qgemm_a9_reg_n64_l4",
      "oxil_qgemm_a9_reg_n32_wk2_l1", "oxil_qgemm_a9_reg_n32_wk2_l2", "oxil_qgemm_a9_reg_n32_wk2_l3", "oxil_qgemm_a9_reg_n32_wk2_l4",
      "oxil_qgemm_a9_reg_n16_wk4_l1", "oxil_qgemm_a9_reg_n16_wk4_l2", "oxil_qgemm_a9_reg_n16_wk4_l3", "oxil_qgemm_a9_reg_n16_wk4_l4",
      "oxil_qgemm_a9_reg_swiglu_l1", "oxil_qgemm_a9_reg_swiglu_l2", "oxil_qgemm_a9_reg_swiglu_l3", "oxil_qgemm_a9_reg_swiglu_l4",
      "oxil_lm_head_argmax_a9_reg_l1", "oxil_lm_head_argmax_a9_reg_l2", "oxil_lm_head_argmax_a9_reg_l3", "oxil_lm_head_argmax_a9_reg_l4",
  };
  const std::vector<const char*> fine_fns = {
      "oxil_qgemm_a9_fine_m24", "oxil_qgemm_a9_fine_m40", "oxil_qgemm_a9_fine_m48", "oxil_qgemm_a9_fine_m56"};
  for (int bits : {2, 3, 4, 5, 6, 8}) for (int gs : {32, 64, 128}) {
    const std::string suf = "_b" + std::to_string(bits) + "_g" + std::to_string(gs);
    compile_msl32_and_check(dev, build_qgemm_a9_reg_source(bits, gs), ("a9_reg" + suf).c_str(), reg_fns);
    compile_msl32_and_check(dev, build_qgemm_a9_fine_source(bits, gs), ("a9_fine" + suf).c_str(), fine_fns);
  }
  compile_msl32_and_check(dev, build_qgemm_a9_reg_source(4, 256), "a9_reg_b4_g256", reg_fns);
  compile_msl32_and_check(dev, build_qgemm_a9_fine_source(4, 256), "a9_fine_b4_g256", fine_fns);
}

void verify_cpu_algebraic_oracle() {
  bool seen_rc[8][4] = {};
  for (std::uint32_t lane = 0u; lane < 32u; ++lane) {
    const std::uint32_t r = oxil_a9_lane_row(lane), c0 = oxil_a9_lane_col0(lane);
    if (r >= 8u || (c0 & 1u) != 0u || c0 >= 8u || seen_rc[r][c0 >> 1u])
      throw std::runtime_error("A9 oracle: lane_map(0..31) bijection failed");
    seen_rc[r][c0 >> 1u] = true;
    if (oxil_t16_lane(r >> 1u, r & 1u, c0) != lane || oxil_t16_lane(r >> 1u, r & 1u, c0 + 1u) != lane)
      throw std::runtime_error("A9 oracle: oxil_t16_lane inverse mismatch");
    for (std::uint32_t mask : {16u, 4u, 2u})
      if (oxil_a9_lane_col0(lane ^ mask) != c0) throw std::runtime_error("A9 oracle: xor mask broke col0");
  }
  std::array<bool, 512> seen_t16{};
  for (std::uint32_t q = 0u; q < 8u; ++q) for (std::uint32_t kp = 0u; kp < 4u; ++kp)
    for (std::uint32_t f = 0u; f < 2u; ++f) for (std::uint32_t m = 0u; m < 8u; ++m) {
      const std::uint32_t off = oxil_t16_offset(q, kp, f, m);
      if (off >= 512u || seen_t16[off] || (q < 4u && off >= 256u))
        throw std::runtime_error("A9 oracle: oxil_t16_offset 512-slot bijection failed");
      seen_t16[off] = true;
    }
  for (std::uint32_t c = 0u; c < 64u; ++c) {
    const float v = bf16_to_f32_a9(std::uint16_t(0x4300u | c));
    if (v != float(128u + c) || (v - 128.0f) != float(c)) throw std::runtime_error("A9 oracle: 0x4300+c error");
  }
  for (std::uint32_t c = 0u; c < 256u; ++c)
    if (bf16_to_f32_a9(f32_to_bf16_a9(float(c))) != float(c)) throw std::runtime_error("A9 oracle: Q8 exact error");

  A9Rng rng;
  const std::uint32_t m_vals[] = {3u, 7u, 8u, 12u, 17u, 24u, 29u, 32u};
  std::size_t ci = 0u;
  for (std::uint32_t bits : {2u, 3u, 4u, 5u, 6u, 8u}) {
    for (std::uint32_t gs : {32u, 64u, 128u, 256u}) {
      const std::uint32_t M = m_vals[ci % 8u], L = (M + 7u) >> 3u, N = 24u, K = 256u, WR = 40u;
      const std::uint32_t pr = (ci & 1u) ? 9u : 0u, ts = (pr != 0u) ? 20u : 0u;
      const std::uint32_t ys = N + 11u, yco = 5u, ng = K / gs, n_blk = K >> 5u;
      const std::size_t w_rb = std::size_t(K) * bits / 8u;
      ++ci;
      auto map_r = [&](std::uint32_t r) { return (pr == 0u || r < pr) ? r : (ts + (r - pr)); };
      std::vector<std::uint16_t> x(std::size_t(M) * K), sc(std::size_t(WR) * ng), bi(std::size_t(WR) * ng);
      std::vector<std::uint8_t> w(std::size_t(WR) * w_rb);
      for (std::uint32_t m = 0u; m < M; ++m) for (std::uint32_t k = 0u; k < K; ++k)
        x[m * K + k] = f32_to_bf16_a9((k == 7u || k == 131u) ? (rng.next_f() * 500.0f) : rng.next_f());
      for (auto& b : w) b = rng.next_u8();
      for (std::size_t i = 0u; i < sc.size(); ++i) {
        sc[i] = f32_to_bf16_a9(0.0005f + 0.01f * std::fabs(rng.next_f())); bi[i] = f32_to_bf16_a9(rng.next_f() * 0.03f);
      }
      std::vector<std::uint16_t> table(std::size_t(L) * K * 8u, 0xDEADu);
      std::vector<float> sums32(std::size_t(L) * n_blk * 8u, -999.0f);
      for (std::uint32_t l = 0u; l < L; ++l) for (std::uint32_t kb = 0u; kb < n_blk; ++kb)
        for (std::uint32_t m = 0u; m < 8u; ++m) {
          const std::uint32_t row = l * 8u + m; float s = 0.0f;
          for (std::uint32_t k32 = 0u; k32 < 32u; ++k32) {
            const std::uint16_t bv = (row < M) ? x[row * K + kb * 32u + k32] : 0u;
            table[oxil_t16_elem_index(K, row, kb * 32u + k32)] = bv; s += bf16_to_f32_a9(bv);
          }
          sums32[oxil_t16_sum32_index(K, row, kb)] = s;
        }
      constexpr float kSent = -77777.0f;
      std::vector<float> y_sim(std::size_t(M) * ys, kSent);
      for (std::uint32_t n0 = 0u; n0 < N; n0 += 8u) {
        float acc[4][8][8] = {};
        for (std::uint32_t kb = 0u; kb < n_blk; ++kb) {
          const std::uint32_t g = (kb * 32u) / gs;
          float d_blk[4][8][8] = {};
          for (std::uint32_t q = 0u; q < 4u; ++q) {
            float A[8][8] = {}, B[4][8][8] = {};
            for (std::uint32_t lane = 0u; lane < 32u; ++lane) {
              const std::uint32_t rl = oxil_a9_lane_row(lane), c0 = oxil_a9_lane_col0(lane), kp = c0 >> 1u;
              if (n0 + rl < N) {
                std::uint16_t abf[4][2];
                cpu_unpack8_a9(w.data() + map_r(n0 + rl) * w_rb + (kb * 4u + kp) * bits, bits, abf);
                A[rl][c0] = bf16_to_f32_a9(abf[q][0]); A[rl][c0 + 1u] = bf16_to_f32_a9(abf[q][1]);
              }
              for (std::uint32_t l = 0u; l < L; ++l) {
                const std::size_t base = (std::size_t(l) * n_blk + kb) * 256u + lane * 8u + q * 2u;
                B[l][rl][c0] = bf16_to_f32_a9(table[base]); B[l][rl][c0 + 1u] = bf16_to_f32_a9(table[base + 1u]);
              }
            }
            for (std::uint32_t l = 0u; l < L; ++l) for (std::uint32_t r = 0u; r < 8u; ++r)
              for (std::uint32_t m = 0u; m < 8u; ++m) for (std::uint32_t kk = 0u; kk < 8u; ++kk)
                d_blk[l][r][m] += A[r][kk] * B[l][kk][m];
          }
          for (std::uint32_t r = 0u; r < 8u && n0 + r < N; ++r) {
            const std::uint32_t sr = map_r(n0 + r);
            const float sf = bf16_to_f32_a9(sc[sr * ng + g]), bf = bf16_to_f32_a9(bi[sr * ng + g]);
            const float sb = (bits == 8u) ? bf : std::fma(-128.0f, sf, bf);
            for (std::uint32_t l = 0u; l < L; ++l) for (std::uint32_t m = 0u; m < 8u; ++m)
              acc[l][r][m] = std::fma(sf, d_blk[l][r][m],
                  std::fma(sb, sums32[(std::size_t(l) * n_blk + kb) * 8u + m], acc[l][r][m]));
          }
        }
        for (std::uint32_t l = 0u; l < L; ++l) for (std::uint32_t m = 0u; m < 8u && l * 8u + m < M; ++m)
          for (std::uint32_t r = 0u; r < 8u && n0 + r < N; ++r)
            y_sim[std::size_t(l * 8u + m) * ys + yco + n0 + r] = acc[l][r][m];
      }
      double dsq = 0.0, rsq = 0.0;
      for (std::uint32_t m = 0u; m < M; ++m) for (std::uint32_t c = 0u; c < ys; ++c) {
        if (c < yco || c >= yco + N) {
          if (y_sim[m * ys + c] != kSent) throw std::runtime_error("A9 oracle: sentinel clobbered");
          continue;
        }
        const double ref = cpu_ref_dot(x.data(), w.data(), sc.data(), bi.data(), m, map_r(c - yco), K, bits, gs, false);
        const double d = double(y_sim[m * ys + c]) - ref; dsq += d * d; rsq += ref * ref;
      }
      if (!(std::sqrt(dsq) / (std::sqrt(rsq) + 1e-12) < 5e-4))
        throw std::runtime_error("A9 CPU oracle rel_l2 failed b=" + std::to_string(bits) + " g=" + std::to_string(gs));
    }
  }
}
void verify_live_gpu_a9_parity(id<MTLDevice> dev) {
  if (!oxil_a9_reg_available()) throw std::runtime_error("A9 GPU verify: oxil_a9_reg_available() false");
  A9Rng rng;
  auto check_f16 = [](const std::uint16_t* got, const std::vector<float>& ref,
                      std::uint32_t M, std::uint32_t N, std::uint32_t ys, std::uint32_t yco, double lim, const char* tag) {
    double dsq = 0.0, rsq = 0.0;
    for (std::uint32_t m = 0u; m < M; ++m) for (std::uint32_t n = 0u; n < N; ++n) {
      const double d = double(f16_to_f32_a9(got[m * ys + yco + n])) - double(ref[m * N + n]);
      dsq += d * d; rsq += double(ref[m * N + n]) * double(ref[m * N + n]);
    }
    if (!(std::sqrt(dsq) / (std::sqrt(rsq) + 1e-12) < lim)) throw std::runtime_error(std::string("A9 GPU failed: ") + tag);
  };
  auto run_reg = [&](std::uint32_t bits, std::uint32_t gs, std::uint32_t M, std::uint32_t N,
                     std::uint32_t K, bool is_f16, std::uint32_t pr, std::uint32_t ts) {
    const std::uint32_t WR = std::max(N, (pr > 0u) ? (ts + N - pr) : N), ng = K / gs, ys = N + 8u, yco = 4u;
    const std::uint64_t bx = std::uint64_t(M) * K * 2ULL, bt = oxil_table16_bytes(M, K), bsm = oxil_sums32_bytes(M, K);
    const std::uint64_t bw = std::uint64_t(WR) * K * bits / 8ULL, bsb = std::uint64_t(WR) * ng * 2ULL;
    const std::uint64_t by = std::uint64_t(M) * ys * 2ULL, btv = std::uint64_t(M) * ((N + 63u) / 64u) * 4ULL, bao = std::uint64_t(M) * 4ULL;
    BufBump b;
    const auto ox = b.take(bx), ot = b.take(bt), osm = b.take(bsm), ow = b.take(bw), os = b.take(bsb), ob = b.take(bsb);
    const auto owu = b.take(bw), osu = b.take(bsb), obu = b.take(bsb), oy = b.take(by), oys = b.take(by), otv = b.take(btv), oti = b.take(btv), oao = b.take(bao);
    OxilArena arena(dev, 4096ULL, b.off + 256ULL);
    auto* px = static_cast<std::uint16_t*>(arena.shared_ptr(ox));
    auto* pw = static_cast<std::uint8_t*>(arena.shared_ptr(ow)); auto* pwu = static_cast<std::uint8_t*>(arena.shared_ptr(owu));
    auto* ps = static_cast<std::uint16_t*>(arena.shared_ptr(os)); auto* pb = static_cast<std::uint16_t*>(arena.shared_ptr(ob));
    auto* psu = static_cast<std::uint16_t*>(arena.shared_ptr(osu)); auto* pbu = static_cast<std::uint16_t*>(arena.shared_ptr(obu));
    auto st = [&](float v) { return is_f16 ? f32_to_f16_a9(v) : f32_to_bf16_a9(v); };
    auto map_r = [&](std::uint32_t r) { return (pr == 0u || r < pr) ? r : (ts + (r - pr)); };
    for (std::uint32_t m = 0u; m < M; ++m) for (std::uint32_t k = 0u; k < K; ++k)
      px[m * K + k] = st((k == 7u) ? (rng.next_f() * 50.0f) : (rng.next_f() * 0.15f));
    for (std::uint64_t i = 0u; i < bw; ++i) { pw[i] = rng.next_u8(); pwu[i] = rng.next_u8(); }
    for (std::uint32_t i = 0u; i < WR * ng; ++i) {
      ps[i] = st(0.0005f + 0.003f * std::fabs(rng.next_f())); pb[i] = st(rng.next_f() * 0.01f);
      psu[i] = st(0.0005f + 0.003f * std::fabs(rng.next_f())); pbu[i] = st(rng.next_f() * 0.01f);
    }
    std::vector<float> rg(std::size_t(M) * N), ru(std::size_t(M) * N), ra(std::size_t(M) * N);
    std::vector<std::uint32_t> rid(M, 0u);
    for (std::uint32_t m = 0u; m < M; ++m) {
      float bv = -1e38f; std::uint32_t bid = 0xFFFFFFFFu;
      for (std::uint32_t n = 0u; n < N; ++n) {
        const std::uint32_t sr = map_r(n);
        rg[m * N + n] = float(cpu_ref_dot(px, pw, ps, pb, m, sr, K, bits, gs, is_f16));
        ru[m * N + n] = float(cpu_ref_dot(px, pwu, psu, pbu, m, sr, K, bits, gs, is_f16));
        if (rg[m * N + n] > bv || (rg[m * N + n] == bv && sr < bid)) { bv = rg[m * N + n]; bid = sr; }
      }
      rid[m] = bid;
    }
    const std::uint32_t flags = is_f16 ? 7u : 4u;
    for (std::uint32_t var : {1u, 2u, 3u}) {
      OxilCommandStream s(false, false); s.begin();
      encode_table16_x(s, arena.shared_ref(ox, bx), arena.shared_ref(ot, bt), arena.shared_ref(osm, bsm), M, K, is_f16);
      s.barrier();
      const QgemmParams gp{M, N, K, gs, bits, pr, ts, flags, ys, yco, 0u, 0u};
      encode_qgemm_a9_reg(s, arena.shared_ref(ot, bt), arena.shared_ref(osm, bsm),
          arena.shared_ref(ow, bw), arena.shared_ref(os, bsb), arena.shared_ref(ob, bsb), arena.shared_ref(oy, by), gp, var);
      s.commit_and_wait();
      check_f16(static_cast<const std::uint16_t*>(arena.shared_ptr(oy)), rg, M, N, ys, yco, 3e-3, "reg");
    }
    for (bool gelu : {false, true}) {
      OxilCommandStream s(false, false); s.begin();
      encode_table16_x(s, arena.shared_ref(ox, bx), arena.shared_ref(ot, bt), arena.shared_ref(osm, bsm), M, K, is_f16);
      s.barrier();
      const QgemmParams sp_p{M, N, K, gs, bits, pr, ts, flags | (gelu ? 8u : 0u), ys, yco, 0u, 0u};
      encode_qgemm_a9_reg_swiglu(s, arena.shared_ref(ot, bt), arena.shared_ref(osm, bsm),
          arena.shared_ref(ow, bw), arena.shared_ref(os, bsb), arena.shared_ref(ob, bsb),
          arena.shared_ref(owu, bw), arena.shared_ref(osu, bsb), arena.shared_ref(obu, bsb), arena.shared_ref(oys, by), sp_p);
      if (!gelu) {
        const QgemmParams ap{M, N, K, gs, bits, pr, ts, flags, 0u, 0u, 0u, 0u};
        const std::uint32_t nt = encode_lm_head_argmax_a9_reg_stage1(s, arena.shared_ref(ot, bt),
            arena.shared_ref(osm, bsm), arena.shared_ref(ow, bw), arena.shared_ref(os, bsb),
            arena.shared_ref(ob, bsb), arena.shared_ref(otv, btv), arena.shared_ref(oti, btv), ap);
        s.barrier();
        s.set_pipeline(get_qgemm_pso("oxil_lm_head_argmax_stage2", bits, gs));
        s.set_buffer(arena.shared_ref(otv, btv), 0); s.set_buffer(arena.shared_ref(oti, btv), 1);
        s.set_buffer(arena.shared_ref(oao, bao), 2); s.set_bytes(&nt, sizeof(nt), 3);
        s.dispatch(MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
      }
      s.commit_and_wait();
      for (std::size_t i = 0u; i < ra.size(); ++i) {
        const float g = rg[i], u = ru[i];
        ra[i] = gelu ? (0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * u)
                     : ((g / (1.0f + std::exp(-g))) * u);
      }
      check_f16(static_cast<const std::uint16_t*>(arena.shared_ptr(oys)), ra, M, N, ys, yco, 4e-3, "swiglu");
      if (!gelu) {
        const auto* aop = static_cast<const std::uint32_t*>(arena.shared_ptr(oao));
        for (std::uint32_t m = 0u; m < M; ++m) if (aop[m] != rid[m]) {
          float best = -1e38f, got = -1e38f;
          for (std::uint32_t n = 0u; n < N; ++n) {
            best = std::max(best, rg[m * N + n]); if (map_r(n) == aop[m]) got = rg[m * N + n];
          }
          if (best - got > 5e-3f * std::max(1.0f, std::fabs(best))) throw std::runtime_error("A9 GPU argmax mismatch");
        }
      }
    }
  };
  run_reg(4u, 64u, 7u, 70u, 128u, false, 0u, 0u);  run_reg(4u, 32u, 12u, 80u, 256u, true, 24u, 48u);
  run_reg(2u, 64u, 19u, 64u, 128u, false, 0u, 0u); run_reg(3u, 64u, 27u, 64u, 128u, false, 0u, 0u);
  run_reg(5u, 128u, 15u, 64u, 256u, false, 0u, 0u); run_reg(6u, 64u, 24u, 64u, 128u, false, 0u, 0u);
  run_reg(8u, 64u, 32u, 64u, 128u, false, 0u, 0u);

  const std::uint32_t fbms[4] = {24u, 40u, 48u, 56u}, fms[4] = {21u, 37u, 45u, 53u}, fbits[4] = {4u, 8u, 6u, 3u};
  for (int i = 0; i < 4; ++i) {
    const std::uint32_t M = fms[i], BM = fbms[i], BITS = fbits[i], N = 72u, K = 128u, GS = 64u, ng = K / GS;
    const std::uint64_t bx = std::uint64_t(M) * K * 2ULL, bw = std::uint64_t(N) * K * BITS / 8ULL;
    const std::uint64_t bsb = std::uint64_t(N) * ng * 2ULL, by = std::uint64_t(M) * N * 2ULL;
    BufBump b;
    const auto ox = b.take(bx), ow = b.take(bw), os = b.take(bsb), ob = b.take(bsb), oy = b.take(by);
    OxilArena arena(dev, 4096ULL, b.off + 256ULL);
    auto* px = static_cast<std::uint16_t*>(arena.shared_ptr(ox)); auto* pw = static_cast<std::uint8_t*>(arena.shared_ptr(ow));
    auto* ps = static_cast<std::uint16_t*>(arena.shared_ptr(os)); auto* pb = static_cast<std::uint16_t*>(arena.shared_ptr(ob));
    for (std::uint32_t j = 0u; j < M * K; ++j) px[j] = f32_to_bf16_a9(rng.next_f() * 0.5f);
    for (std::uint64_t j = 0u; j < bw; ++j) pw[j] = rng.next_u8();
    for (std::uint32_t j = 0u; j < N * ng; ++j) {
      ps[j] = f32_to_bf16_a9(0.001f + 0.01f * std::fabs(rng.next_f())); pb[j] = f32_to_bf16_a9(rng.next_f() * 0.02f);
    }
    OxilCommandStream s(false, false); s.begin();
    const QgemmParams fp{M, N, K, GS, BITS, 0u, 0u, 4u, 0u, 0u, 0u, 0u};
    encode_qgemm_a9_fine_staged(s, arena.shared_ref(ox, bx), arena.shared_ref(ow, bw),
        arena.shared_ref(os, bsb), arena.shared_ref(ob, bsb), arena.shared_ref(oy, by), fp, BM);
    s.commit_and_wait();
    std::vector<float> rf(std::size_t(M) * N);
    for (std::uint32_t m = 0u; m < M; ++m) for (std::uint32_t n = 0u; n < N; ++n)
      rf[m * N + n] = float(cpu_ref_dot(px, pw, ps, pb, m, n, K, BITS, GS, false));
    check_f16(static_cast<const std::uint16_t*>(arena.shared_ptr(oy)), rf, M, N, N, 0u, 5e-3, "fine");
  }
}

}  // namespace

bool oxil_metal_verify_a9_reg_kernels() {
  @autoreleasepool {
    @try {
      try {
        auto& ctx = OxilContext::instance(); id<MTLDevice> dev = ctx.device();
        if (!dev) return false;
        verify_all_a9_msl32_compiles(dev); verify_cpu_algebraic_oracle();
        if (ctx.caps().has_metal32_bfloat) verify_live_gpu_a9_parity(dev);
        return true;
      } catch (const std::exception& e) {
        std::fprintf(stderr, "[oxil-metal] oxil_metal_verify_a9_reg_kernels failed: %s\n", e.what());
        return false;
      }
    } @catch (NSException* ex) {
      std::fprintf(stderr, "[oxil-metal] a9 verify ObjC ex: %s\n", ex.reason ? ex.reason.UTF8String : "unknown");
      return false;
    }
  }
}
}  // namespace oxil::metal
