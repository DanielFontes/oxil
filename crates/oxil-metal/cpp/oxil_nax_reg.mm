#import "oxil_nax_reg.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#import "shaders/mistral5_moe_chained_nax.hpp"
#import "shaders/nax_reg_common.hpp"
#import "shaders/qgemm_m4_nax.hpp"
#import "shaders/qgemm_m4_nax_reg.hpp"
#import "shaders/qwen4_moe_chained_nax.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {
namespace {

constexpr std::uint32_t kSplitSlots = 16u, kSplitTilesPerSlot = 16384u;
struct alignas(16) M5LinRegP { std::uint32_t T, N, K, apply_relu2, out_f32, scale_is_f32; float clamp_scale, inv_clamp_scale; std::uint32_t splits, pad0, pad1, pad2; };
struct alignas(16) Q4ChP { std::uint32_t L, H, NI, NE, TOPK, packed_sg_mode, gu_rt_f16, gu_sh_f16, dn_rt_f16, dn_sh_f16, norm_topk_prob, skip_shared; };
struct alignas(16) M5ChP { std::uint32_t T, top_k, latent_dim, inter_dim; float clamp_scale, inv_clamp; std::uint32_t num_experts, pad0; };
struct M5Mxfp4PtrsH { std::uint64_t w1, s1, w2, s2; };
struct RngNR {
  std::uint64_t s = 0x24A10F7E9B3C5129ULL;
  std::uint64_t next() noexcept { return s = s * 6364136223846793005ULL + 1442695040888963407ULL; }
  float next_f() noexcept { return (float((next() >> 40) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f; }
  std::uint8_t next_u8() noexcept { return static_cast<std::uint8_t>(next() >> 56); }
};

inline BufRef mk_buf(id<MTLBuffer> b, std::uint64_t off = 0ULL) noexcept {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off, b ? std::uint64_t(b.length) - off : 0ULL};
}
inline id<MTLBuffer> mk_sh(id<MTLDevice> d, std::size_t n) {
  id<MTLBuffer> b = [d newBufferWithLength:std::max<std::size_t>(n, 16u) options:MTLResourceStorageModeShared];
  std::memset(b.contents, 0, b.length); return b;
}
inline std::uint16_t f32_bf16(float v) noexcept { std::uint32_t u = 0u; std::memcpy(&u, &v, 4u); return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u); }
inline float bf16_f32(std::uint16_t h) noexcept { const std::uint32_t u = std::uint32_t(h) << 16u; float v = 0.0f; std::memcpy(&v, &u, 4u); return v; }
inline std::uint16_t f32_f16(float f) noexcept { __fp16 h = static_cast<__fp16>(f); std::uint16_t b = 0u; std::memcpy(&b, &h, 2u); return b; }
inline float f16_f32(std::uint16_t b) noexcept { __fp16 h = 0; std::memcpy(&h, &b, 2u); return static_cast<float>(h); }
inline void fill_u8(id<MTLBuffer> b, RngNR& r) { for (std::size_t i = 0u; i < b.length; ++i) static_cast<std::uint8_t*>(b.contents)[i] = r.next_u8(); }
inline void fill_bf16(id<MTLBuffer> b, RngNR& r, float scale) {
  auto* p = static_cast<std::uint16_t*>(b.contents);
  for (std::size_t i = 0u; i < b.length / 2u; ++i) p[i] = f32_bf16(r.next_f() * scale);
}

struct ScopedResNR {
#if OXIL_HAS_METAL32_SDK
  id<MTLResidencySet> rset = nil;
#endif
  ScopedResNR(id<MTLDevice> dev, OxilCommandStream& s, std::initializer_list<id<MTLBuffer>> bufs) {
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) if (OxilContext::instance().caps().has_residency_set) {
      MTLResidencySetDescriptor* rd = [[MTLResidencySetDescriptor alloc] init]; rd.initialCapacity = bufs.size() + 4;
      if ((rset = [dev newResidencySetWithDescriptor:rd error:nil])) {
        for (id<MTLBuffer> b : bufs) if (b) [rset addAllocation:b];
        s.add_internal_residency(rset); [rset commit]; s.use_residency_set(rset);
      }
    }
#else
    (void)dev; (void)s; (void)bufs;
#endif
  }
  ~ScopedResNR() {
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) if (rset) { [rset removeAllAllocations]; [rset commit]; }
#endif
  }
};

std::mutex& g_split_mu = *new std::mutex();
id<MTLBuffer> g_split_buf = nil;
std::uint64_t g_split_pinned_epoch = 0ULL;
std::atomic<std::uint32_t> g_split_cur{0u};

BufRef alloc_split_counter_slot(id<MTLDevice> dev, const BufRef* override_buf) {
  if (override_buf) return *override_buf;
  nax_reg_ensure_split_buf_pinned(dev);
  return mk_buf(g_split_buf, std::uint64_t(g_split_cur.fetch_add(1u, std::memory_order_relaxed) & (kSplitSlots - 1u)) * kSplitTilesPerSlot * 4ULL);
}

id<MTLComputePipelineState> get_nr_pso(const char* fn, const std::string& src, const char* tag) {
  auto& ctx = OxilContext::instance(); const std::string key = std::string("nr24_") + tag + "_" + fn;
  id<MTLComputePipelineState> pso = ctx.find_pipeline(key);
  return pso ? pso : ctx.get_pipeline(key, src.c_str(), fn, 40u);
}
const std::string& qgemm_reg_src() { static const std::string s = build_qgemm_m4_nax_reg_source(); return s; }
const std::string& m5_moe_ch_src() { static const std::string s = build_mistral5_moe_chained_nax_source(); return s; }

id<MTLComputePipelineState> get_q4_ch_pso(const Q4MoeChainedArgs& a, const char* fn) {
  const std::string key = "nr24_q4ch_" + std::to_string(int(a.act_f16)) + "_" + std::to_string(a.bits_gu_r) + "_" + std::to_string(a.gs_gu_r) + "_" +
      std::to_string(a.bits_gu_s) + "_" + std::to_string(a.gs_gu_s) + "_" + std::to_string(a.bits_dn_r) + "_" + std::to_string(a.gs_dn_r) + "_" +
      std::to_string(a.bits_dn_s) + "_" + std::to_string(a.gs_dn_s) + "_" + fn;
  auto& ctx = OxilContext::instance();
  if (id<MTLComputePipelineState> p = ctx.find_pipeline(key)) return p;
  const std::string src = build_qwen4_moe_chained_nax_source(a.act_f16, int(a.bits_gu_r), int(a.gs_gu_r), int(a.bits_gu_s), int(a.gs_gu_s), int(a.bits_dn_r), int(a.gs_dn_r), int(a.bits_dn_s), int(a.gs_dn_s));
  return ctx.get_pipeline(key, src.c_str(), fn, 40u);
}

std::mutex& g_boot_mu = *new std::mutex();
NaxRegBootStatus g_boot_status;

void compile_and_verify_m4(id<MTLDevice> dev, const std::string& src, const char* tag, const std::vector<const char*>& fns) {
#if OXIL_HAS_METAL4_SDK
  if (@available(macOS 26.2, *)) {
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = static_cast<MTLLanguageVersion>(4 << 16); opts.mathMode = MTLMathModeFast;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
    if (!lib) throw std::runtime_error(std::string("v0.2.4 MSL 4.0 compile failed (") + tag + "): " + (err ? err.localizedDescription.UTF8String : "unknown"));
    for (const char* fn : fns)
      if (![lib newFunctionWithName:[NSString stringWithUTF8String:fn]]) throw std::runtime_error(std::string("v0.2.4 missing MSL 4.0 fn ") + fn + " in " + tag);
    return;
  }
#endif
  (void)dev; (void)src; (void)tag; (void)fns;
}

double qgemm_ref_dot(const std::uint16_t* xr, const std::uint8_t* wr, const std::uint16_t* sr, const std::uint16_t* br,
                     std::uint32_t K, std::uint32_t bits, std::uint32_t gs) {
  const std::uint32_t mask = (1u << bits) - 1u; double acc = 0.0;
  for (std::uint32_t k = 0u; k < K; ++k) {
    const std::uint32_t bit = k * bits, bi = bit >> 3u, sh = bit & 7u;
    std::uint32_t q = (wr[bi] >> sh); if (sh + bits > 8u) q |= (std::uint32_t(wr[bi + 1u]) << (8u - sh));
    const std::uint32_t g = k / gs;
    acc += double(bf16_f32(xr[k])) * (double(q & mask) * double(bf16_f32(sr[g])) + double(bf16_f32(br[g])));
  }
  return acc;
}

void verify_cpu_oracles() {
  // 1. Exhaustive MatmulLaneQuads bijection + 4-elem horizontal contiguity.
  auto off = [](std::uint32_t lane, std::uint32_t e, std::uint32_t runs) -> std::pair<std::uint32_t, std::uint32_t> {
    const std::uint32_t qid = lane >> 2u, x = ((qid & 2u) | (lane & 1u)) << 2u, y = (qid & 4u) | ((lane >> 1u) & 3u);
    const std::uint32_t q = e >> 2u, r = q / runs, c = q - r * runs;
    return {x + c * 16u + (e & 3u), y + r * 8u};
  };
  for (std::uint32_t H : {8u, 16u, 32u, 64u}) for (std::uint32_t W : {16u, 32u, 64u}) {
    const std::uint32_t runs = W / 16u, cap = (H * W) / 32u; std::vector<int> hits(H * W, 0);
    for (std::uint32_t lane = 0u; lane < 32u; ++lane) for (std::uint32_t e = 0u; e < cap; ++e) {
      auto [col, row] = off(lane, e, runs);
      if (col >= W || row >= H) throw std::runtime_error("MatmulLaneQuads OOB");
      hits[row * W + col] += 1;
      if ((e & 3u) == 0u) {
        if ((col & 3u) != 0u) throw std::runtime_error("MatmulLaneQuads quad unaligned");
        for (std::uint32_t k = 1u; k < 4u; ++k) {
          auto [ck, rk] = off(lane, e + k, runs);
          if (ck != col + k || rk != row) throw std::runtime_error("MatmulLaneQuads non-contiguous");
        }
      }
    }
    for (int h : hits) if (h != 1) throw std::runtime_error("MatmulLaneQuads bijection fail");
  }
  // 2. Normal-range (ZERO FP16 subnormals!) 4-elem unpack FP64 oracle for Q2/Q3/Q4/Q5/Q6/Q8/FP8/MXFP4.
  auto norm_f16 = [](std::uint32_t p02, std::uint32_t p13) -> std::vector<double> {
    auto d2 = [](std::uint32_t p) -> std::pair<double, double> {
      const std::uint16_t h0 = std::uint16_t((p & 0xFFFFu) | 0x6400u), h1 = std::uint16_t((p >> 16u) | 0x6400u);
      if (((h0 >> 10u) & 0x1Fu) == 0u || ((h1 >> 10u) & 0x1Fu) == 0u) throw std::runtime_error("FP16 subnormal!");
      return {double(f16_f32(h0)) - 1024.0, double(f16_f32(h1)) - 1024.0};
    };
    auto [a0, a2] = d2(p02); auto [a1, a3] = d2(p13); return {a0, a1, a2, a3};
  };
  for (std::uint32_t u = 0u; u < 256u; ++u) {
    auto v = norm_f16((u & 3u) | ((u & 0x30u) << 12u), ((u >> 2u) & 3u) | ((u & 0xC0u) << 10u));
    for (int i = 0; i < 4; ++i) if (v[i] != double((u >> (i * 2)) & 3u)) throw std::runtime_error("Q2 oracle fail");
  }
  for (std::uint32_t u = 0u; u < 4096u; ++u) {
    auto v = norm_f16((u & 7u) | ((u & 0x1C0u) << 10u), ((u >> 3u) & 7u) | ((u & 0xE00u) << 7u));
    for (int i = 0; i < 4; ++i) if (v[i] != double((u >> (i * 3)) & 7u)) throw std::runtime_error("Q3 oracle fail");
  }
  for (std::uint32_t u = 0u; u < 65536u; ++u) {
    const std::uint32_t p02 = (u & 0x000Fu) | ((u & 0x0F00u) << 8u), p13 = ((u >> 4u) & 0x000Fu) | ((u & 0xF000u) << 4u);
    auto v = norm_f16(p02, p13);
    const double bv[4] = {
        double(bf16_f32(std::uint16_t((p02 & 0xFFFFu) | 0x4300u))) - 128.0, double(bf16_f32(std::uint16_t((p13 & 0xFFFFu) | 0x4300u))) - 128.0,
        double(bf16_f32(std::uint16_t((p02 >> 16u) | 0x4300u))) - 128.0, double(bf16_f32(std::uint16_t((p13 >> 16u) | 0x4300u))) - 128.0};
    for (int i = 0; i < 4; ++i) if (v[i] != double((u >> (i * 4)) & 15u) || bv[i] != v[i]) throw std::runtime_error("Q4 oracle fail");
  }
  RngNR rng;
  for (int t = 0; t < 4096; ++t) {
    const std::uint32_t u5 = std::uint32_t(rng.next() & 0xFFFFFu), u6 = std::uint32_t(rng.next() & 0xFFFFFFu);
    auto v5 = norm_f16((u5 & 31u) | (((u5 >> 10u) & 31u) << 16u), ((u5 >> 5u) & 31u) | (((u5 >> 15u) & 31u) << 16u));
    auto v6 = norm_f16((u6 & 63u) | (((u6 >> 12u) & 63u) << 16u), ((u6 >> 6u) & 63u) | (((u6 >> 18u) & 63u) << 16u));
    for (int i = 0; i < 4; ++i) if (v5[i] != double((u5 >> (i * 5)) & 31u) || v6[i] != double((u6 >> (i * 6)) & 63u)) throw std::runtime_error("Q5/Q6 oracle fail");
  }
  for (std::uint32_t b = 0u; b < 256u; ++b) {
    const std::uint32_t u8 = b | (((b * 3u) & 255u) << 8u) | (((b * 7u) & 255u) << 16u) | (((b * 11u) & 255u) << 24u);
    auto v8 = norm_f16((u8 & 0x00FFu) | (u8 & 0x00FF0000u), ((u8 >> 8u) & 0x00FFu) | ((u8 >> 8u) & 0x00FF0000u));
    for (int i = 0; i < 4; ++i) if (v8[i] != double((u8 >> (i * 8)) & 255u)) throw std::runtime_error("Q8 oracle fail");
    const std::uint32_t s = (b & 0x80u) << 8u, em = b & 0x7Fu; std::uint16_t hb = 0u;
    if (em != 0x7Fu) {
      if (em < 8u) {
        const std::uint16_t tmp = std::uint16_t(0x2400u | (em << 7u));
        if (((tmp >> 10u) & 0x1Fu) == 0u) throw std::runtime_error("FP8 subnormal!");
        hb = std::uint16_t(s | f32_f16(f16_f32(tmp) - 0.015625f));
      } else hb = std::uint16_t(s | ((em + 64u) << 7u));
    }
    const std::uint32_t e = (b >> 3u) & 0xFu, m = b & 7u; const double sign = (b & 0x80u) ? -1.0 : 1.0;
    const double ref = (em == 0x7Fu) ? 0.0 : (e == 0u ? sign * std::ldexp(double(m), -9) : sign * std::ldexp(1.0 + double(m) / 8.0, int(e) - 7));
    if (std::fabs(double(f16_f32(hb)) - ref) > 1e-7) throw std::runtime_error("FP8 oracle fail");
  }
  static constexpr double kE2M1[16] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};
  for (std::uint32_t nib = 0u; nib < 16u; ++nib) {
    const std::uint16_t s = std::uint16_t((nib & 8u) << 12u), m = std::uint16_t(nib & 7u);
    if (double(f16_f32(std::uint16_t(s | ((m < 2u) ? (m == 1u ? 0x3800u : 0u) : (0x3800u + (m << 9u)))))) != kE2M1[nib]) throw std::runtime_error("MXFP4 oracle fail");
  }
  // 3. Split-K heuristic + 4. Exhaustive Chained MoE atomic FSM interleaving oracle.
  for (std::uint32_t k : {64u, 256u, 512u, 1024u, 1536u, 2048u, 4096u, 8192u}) {
    const std::uint32_t sp = choose_nax_reg_splits(8u, 128u, k, 40u), kc = k >> 5u; std::uint32_t cov = 0u;
    if ((k < 1024u && sp != 1u) || sp == 0u || sp > 8u) throw std::runtime_error("Split-K heuristic OOB");
    for (std::uint32_t s = 0u; s < sp; ++s) {
      const std::uint32_t b = (kc * s) / sp, e = (kc * (s + 1u)) / sp;
      if (b != cov || e < b) throw std::runtime_error("Split-K partition gap");
      cov = e;
    }
    if (cov != kc) throw std::runtime_error("Split-K incomplete");
  }
  if (choose_nax_reg_splits(32u, 4096u, 4096u, 40u) != 1u) throw std::runtime_error("Split-K saturation fail");
  for (auto [p1, p2] : std::initializer_list<std::pair<std::uint32_t, std::uint32_t>>{{1u, 1u}, {4u, 8u}, {8u, 4u}, {8u, 8u}, {32u, 64u}, {64u, 12u}}) {
    const std::uint32_t W = std::max(p1, p2);
    for (int mode = 0; mode < 35; ++mode) {
      std::uint32_t st = 0u, p1_done = 0u, p2_next = 0u; std::vector<int> r1(p1, 0), r2(p2, 0); bool ord_ok = true;
      std::vector<std::uint32_t> ord(W); for (std::uint32_t i = 0u; i < W; ++i) ord[i] = i;
      if (mode == 1) std::reverse(ord.begin(), ord.end());
      else if (mode == 2) std::rotate(ord.begin(), ord.begin() + std::min(p1, W), ord.end());
      else if (mode >= 3) for (std::uint32_t i = W; i > 1u; --i) std::swap(ord[i - 1u], ord[rng.next() % i]);
      for (std::uint32_t tx : ord) {
        bool ad = false;
        if (tx < p1) { r1[tx] += 1; if (++p1_done == p1) { const std::uint32_t old = st; st = 1u; ad = (old == 2u); } }
        if (!ad && tx >= p2) continue;
        if (!ad) { if (st == 0u) { st = 2u; continue; } if (st != 1u) continue; }
        for (;;) {
          const std::uint32_t dt = p2_next++; if (dt >= p2) break;
          if (p1_done != p1) ord_ok = false;
          r2[dt] += 1; if (!ad) break;
        }
      }
      if (!ord_ok) throw std::runtime_error("Chained FSM order violated");
      for (int c : r1) if (c != 1) throw std::runtime_error("Chained FSM P1 != 1");
      for (int c : r2) if (c != 1) throw std::runtime_error("Chained FSM P2 != 1");
    }
  }
}

void verify_live_moe_gpu(id<MTLDevice> dev, OxilArena& arena) {
  RngNR rng;
  { // Qwen4 Chained MoE live parity (L=6, H=64, NI=64, NE=4, TK=2, Q4 g64).
    constexpr std::uint32_t L = 6u, H = 64u, NI = 64u, NE = 4u, TK = 2u;
    id<MTLBuffer> xb = mk_sh(dev, L * H * 2u), rl = mk_sh(dev, L * NE * 2u), sg0 = mk_sh(dev, L * 2u), gw = mk_sh(dev, NE * 2u * NI * (H / 2u)), gs = mk_sh(dev, NE * 2u * NI * 2u), gb = mk_sh(dev, NE * 2u * NI * 2u);
    id<MTLBuffer> dw = mk_sh(dev, NE * H * (NI / 2u)), ds = mk_sh(dev, NE * H * 2u), db = mk_sh(dev, NE * H * 2u), si = mk_sh(dev, 4096u), sw = mk_sh(dev, 1024u), out = mk_sh(dev, (256u + L) * H * 2u);
    fill_bf16(xb, rng, 0.25f); fill_u8(gw, rng); fill_u8(dw, rng);
    for (std::uint32_t t = 0u; t < L; ++t) for (std::uint32_t e = 0u; e < NE; ++e) static_cast<std::uint16_t*>(rl.contents)[t * NE + e] = f32_bf16(e < TK ? 2.0f - 0.1f * float(e) : -2.0f);
    for (id<MTLBuffer> s : {gs, ds}) for (std::size_t i = 0u; i < s.length / 2u; ++i) static_cast<std::uint16_t*>(s.contents)[i] = f32_bf16(0.015f);
    for (id<MTLBuffer> b : {gb, db}) for (std::size_t i = 0u; i < b.length / 2u; ++i) static_cast<std::uint16_t*>(b.contents)[i] = f32_bf16(-0.1f);
    Q4MoeChainedArgs a{}; a.L = L; a.H = H; a.NI = NI; a.NE = NE; a.TOPK = TK; a.packed_sg_mode = 2u; a.skip_shared = true;
    a.x_in = mk_buf(xb); a.router_logits = mk_buf(rl); a.sh_gate_in = a.sh_gate_out = mk_buf(sg0);
    a.rt_gu_w = a.sh_gu_w = mk_buf(gw); a.rt_gu_s = a.sh_gu_s = mk_buf(gs); a.rt_gu_b = a.sh_gu_b = mk_buf(gb);
    a.rt_dn_w = a.sh_dn_w = mk_buf(dw); a.rt_dn_s = a.sh_dn_s = mk_buf(ds); a.rt_dn_b = a.sh_dn_b = mk_buf(db);
    a.slot_info = mk_buf(si); a.slot_w = mk_buf(sw); a.out_slots = mk_buf(out);
    arena.reset_scratch(); OxilCommandStream stream(true, false); stream.begin();
    ScopedResNR res(dev, stream, {xb, rl, sg0, gw, gs, gb, dw, ds, db, si, sw, out, arena.private_buf()});
    encode_q4_moe_chained_nax(stream, &arena, a); stream.commit_and_wait();
    const auto *xp = static_cast<const std::uint16_t*>(xb.contents), *op = static_cast<const std::uint16_t*>(out.contents);
    const auto* sip = static_cast<const std::uint32_t*>(si.contents); float mx = 0.0f;
    for (std::uint32_t s = 0u; s < L * TK; ++s) {
      const std::uint32_t tok = sip[s * 2u], e = sip[768u + tok * TK + sip[s * 2u + 1u]]; std::vector<std::uint16_t> mid(NI);
      for (std::uint32_t c = 0u; c < NI; ++c) {
        const std::size_t rg = std::size_t(e) * 2u * NI + c, ru = rg + NI;
        const float g = float(qgemm_ref_dot(xp + tok * H, static_cast<const std::uint8_t*>(gw.contents) + rg * (H / 2u), static_cast<const std::uint16_t*>(gs.contents) + rg, static_cast<const std::uint16_t*>(gb.contents) + rg, H, 4u, 64u));
        const float u = float(qgemm_ref_dot(xp + tok * H, static_cast<const std::uint8_t*>(gw.contents) + ru * (H / 2u), static_cast<const std::uint16_t*>(gs.contents) + ru, static_cast<const std::uint16_t*>(gb.contents) + ru, H, 4u, 64u));
        mid[c] = f32_bf16((g / (1.0f + std::exp(-g))) * u);
      }
      for (std::uint32_t h = 0u; h < H; ++h) {
        const std::size_t rd = std::size_t(e) * H + h;
        const float ref = float(qgemm_ref_dot(mid.data(), static_cast<const std::uint8_t*>(dw.contents) + rd * (NI / 2u), static_cast<const std::uint16_t*>(ds.contents) + rd, static_cast<const std::uint16_t*>(db.contents) + rd, NI, 4u, 64u));
        mx = std::max(mx, std::fabs(bf16_f32(op[s * H + h]) - ref));
      }
    }
    if (!(mx < 5e-2f)) throw std::runtime_error("v0.2.4 live Qwen4 Chained MoE fail: " + std::to_string(mx));
  }
  { // Mistral 5 Chained vs Unchained MXFP4 MoE live parity (T=6, TK=2, D=64, NI=64, NE=4).
    constexpr std::uint32_t T = 6u, TK = 2u, D = 64u, NI = 64u, NE = 4u;
    id<MTLBuffer> xb = mk_sh(dev, T * D * 2u), ids = mk_sh(dev, T * TK * 4u), tw = mk_sh(dev, T * TK * 4u);
    id<MTLBuffer> w1 = mk_sh(dev, NE * NI * (D / 2u)), s1 = mk_sh(dev, NE * NI * (D / 32u)), w2 = mk_sh(dev, NE * D * (NI / 2u)), s2 = mk_sh(dev, NE * D * (NI / 32u));
    id<MTLBuffer> ep = mk_sh(dev, NE * sizeof(M5Mxfp4PtrsH)), oc = mk_sh(dev, T * TK * D * 2u), ou = mk_sh(dev, T * TK * D * 2u);
    fill_bf16(xb, rng, 0.25f); fill_u8(w1, rng); fill_u8(w2, rng); std::memset(s1.contents, 121, s1.length); std::memset(s2.contents, 121, s2.length);
    for (std::uint32_t i = 0u; i < T * TK; ++i) { static_cast<std::uint32_t*>(ids.contents)[i] = i % NE; static_cast<float*>(tw.contents)[i] = 0.5f; }
    auto* epp = static_cast<M5Mxfp4PtrsH*>(ep.contents);
    for (std::uint32_t e = 0u; e < NE; ++e) epp[e] = {w1.gpuAddress + e * NI * (D / 2u), s1.gpuAddress + e * NI * (D / 32u), w2.gpuAddress + e * D * (NI / 2u), s2.gpuAddress + e * D * (NI / 32u)};
    for (bool ch : {true, false}) {
      M5MoeChainedArgs a{T, TK, D, NI, NE, 16.0f, false, ch, mk_buf(xb), mk_buf(ids), mk_buf(tw), mk_buf(ep), mk_buf(ch ? oc : ou)};
      arena.reset_scratch(); OxilCommandStream stream(true, false); stream.begin();
      ScopedResNR res(dev, stream, {xb, ids, tw, w1, s1, w2, s2, ep, oc, ou, arena.private_buf()});
      encode_m5_moe_chained_nax(stream, &arena, a); stream.commit_and_wait();
    }
    const auto *p0 = static_cast<const std::uint16_t*>(oc.contents), *p1 = static_cast<const std::uint16_t*>(ou.contents);
    float mx = 0.0f; for (std::uint32_t i = 0u; i < T * TK * D; ++i) mx = std::max(mx, std::fabs(bf16_f32(p0[i]) - bf16_f32(p1[i])));
    if (!(mx < 1e-2f)) throw std::runtime_error("v0.2.4 live M5 Chained MoE fail: " + std::to_string(mx));
  }
}

}  // namespace

std::uint32_t choose_nax_reg_splits(std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t gpu_cores, std::uint32_t tm) noexcept {
  if (m == 0u || n == 0u || k < 1024u) return 1u;
  const std::uint32_t eff_tm = (tm > 0u) ? tm : ((m <= 8u) ? 8u : ((m <= 16u) ? 16u : 32u));
  const std::uint32_t base = ((m + eff_tm - 1u) / eff_tm) * ((n + 31u) / 32u);
  const std::uint32_t target = ((gpu_cores > 0u) ? gpu_cores : 32u) * 2u, max_sp = std::min<std::uint32_t>(8u, k / 256u);
  return (base >= target || max_sp <= 1u || base > kSplitTilesPerSlot) ? 1u : std::clamp<std::uint32_t>((target + base - 1u) / base, 1u, max_sp);
}
const NaxRegBootStatus& nax_reg_boot_status() noexcept { return g_boot_status; }

void nax_reg_ensure_split_buf_pinned(id<MTLDevice> dev) {
  if (!dev) return;
  auto& ctx = OxilContext::instance();
  std::lock_guard<std::mutex> lk(g_split_mu);
  if (!g_split_buf) {
    g_split_buf = mk_sh(dev, std::size_t(kSplitSlots) * kSplitTilesPerSlot * 4u);
  }
  const std::uint64_t ep = ctx.weight_residency_epoch();
  if (g_split_pinned_epoch != ep) {
    ctx.pin_weight_buffer(g_split_buf);
    g_split_pinned_epoch = ep;
  }
}

bool nax_reg_opt_in_enabled() noexcept {
  const char* en = std::getenv("OXIL_ENABLE_NAX_REG");
  return en && en[0] != '\0' && en[0] != '0';
}

bool oxil_nax_reg_available() noexcept {
  auto& ctx = OxilContext::instance();
  if (!ctx.caps().has_metal4_nax || !nax_reg_opt_in_enabled()) return false;
  static std::once_flag once;
  std::call_once(once, [&]() { (void)run_nax_reg_boot_selftest(ctx.device()); });
  return g_boot_status.stage1_layout_ok && g_boot_status.stage2_parity_ok;
}

bool oxil_nax_splitk_available() noexcept {
  return oxil_nax_reg_available() && g_boot_status.stage3_splitk_ok;
}

bool nax_reg_qgemm_eligible(const QgemmParams& p, std::uint64_t w_off) noexcept {
  if (!oxil_nax_reg_available()) return false;
  const bool b_ok = (p.bits == 2u || p.bits == 3u || p.bits == 4u || p.bits == 5u || p.bits == 6u || p.bits == 8u);
  const bool gs_ok = (p.group_size == 32u || p.group_size == 64u || p.group_size == 128u || p.group_size == 256u);
  return b_ok && gs_ok && p.M >= 3u && p.N > 0u && (p.K % 64u) == 0u && (w_off % 2u) == 0u;
}

void encode_qgemm_nax_reg(OxilCommandStream& stream, OxilArena& arena, const BufRef& x, const BufRef& w, const BufRef& s,
                          const BufRef& b, const BufRef& y, const QgemmParams& params, std::uint32_t splits, const BufRef* split_counters) {
  auto& ctx = OxilContext::instance();
  const std::uint32_t tm = (params.M <= 8u) ? 8u : ((params.M <= 16u) ? 16u : 32u), mt = (params.M + tm - 1u) / tm, nt = (params.N + 31u) / 32u;
  // Check `stream.attaches_weights()` before `oxil_nax_splitk_available()` so the boot selftest
  // (which runs inside `oxil_nax_reg_available()`'s `std::call_once` with `attach_weights=false`)
  // can never re-enter `std::call_once` and deadlock (Issue #51).
  const bool allow_sp = (split_counters != nullptr) || (splits != 1u && stream.attaches_weights() && oxil_nax_splitk_available());
  const std::uint32_t sp = allow_sp ? (splits ? splits : choose_nax_reg_splits(params.M, params.N, params.K, ctx.caps().gpu_cores, tm)) : 1u;
  const std::uint32_t eff_sp = (mt * nt <= kSplitTilesPerSlot) ? std::max(1u, sp) : 1u;
  QgemmParams lp = params; lp.pad0 = eff_sp;
  const std::string fn = "oxil_qgemm_q" + std::to_string(params.bits) + (((params.flags & 1u) != 0u) ? "_f16_nax_reg_m" : "_nax_reg_m") + std::to_string(tm);
  stream.set_pipeline(get_nr_pso(fn.c_str(), qgemm_reg_src(), "qreg"));
  stream.set_buffer(x, 0); stream.set_buffer(w, 1); stream.set_buffer(s, 2); stream.set_buffer(b, 3); stream.set_buffer(y, 4);
  stream.set_buffer((eff_sp > 1u) ? arena.alloc_scratch(std::uint64_t(mt) * nt * eff_sp * tm * 128ULL) : y, 5);
  stream.set_buffer((eff_sp > 1u) ? alloc_split_counter_slot(ctx.device(), split_counters) : y, 6);
  stream.set_bytes(&lp, sizeof(lp), 7); stream.dispatch(MTLSizeMake(mt, nt, eff_sp), MTLSizeMake(256, 1, 1));
}

void encode_qgemm_a8_nax_reg(OxilCommandStream& stream, OxilArena& arena, const BufRef& x_i8, const BufRef& x_sc, const BufRef& x_sum,
                             const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y, const QgemmParams& params,
                             std::uint32_t splits, const BufRef* split_counters) {
  if (params.group_size < 64u) throw std::runtime_error("encode_qgemm_a8_nax_reg requires group_size >= 64");
  auto& ctx = OxilContext::instance();
  const std::uint32_t tm = (params.M <= 16u) ? 16u : 32u, mt = (params.M + tm - 1u) / tm, nt = (params.N + 31u) / 32u;
  const bool allow_sp = (split_counters != nullptr) || (splits != 1u && stream.attaches_weights() && oxil_nax_splitk_available());
  const std::uint32_t sp = allow_sp ? (splits ? splits : choose_nax_reg_splits(params.M, params.N, params.K / 2u, ctx.caps().gpu_cores, tm)) : 1u;
  const std::uint32_t eff_sp = (mt * nt <= kSplitTilesPerSlot) ? std::max(1u, sp) : 1u;
  QgemmParams lp = params; lp.pad0 = eff_sp;
  const std::string fn = "oxil_qgemm_q" + std::to_string(params.bits) + "_a8_nax_reg_m" + std::to_string(tm);
  stream.set_pipeline(get_nr_pso(fn.c_str(), qgemm_reg_src(), "a8reg"));
  stream.set_buffer(x_i8, 0); stream.set_buffer(x_sc, 1); stream.set_buffer(x_sum, 2); stream.set_buffer(w, 3);
  stream.set_buffer(s, 4); stream.set_buffer(b, 5); stream.set_buffer(y, 6);
  stream.set_buffer((eff_sp > 1u) ? arena.alloc_scratch(std::uint64_t(mt) * nt * eff_sp * tm * 128ULL) : y, 7);
  stream.set_buffer((eff_sp > 1u) ? alloc_split_counter_slot(ctx.device(), split_counters) : y, 8);
  stream.set_bytes(&lp, sizeof(lp), 9); stream.dispatch(MTLSizeMake(mt, nt, eff_sp), MTLSizeMake(256, 1, 1));
}

void encode_m5_linear_nax_reg(OxilCommandStream& stream, OxilArena* arena, const BufRef& x, const M5LinearRegDesc& lin, const BufRef& y,
                              std::uint32_t T, bool apply_relu2, bool out_f32, float clamp_scale, std::uint32_t splits, const BufRef* split_counters) {
  auto& ctx = OxilContext::instance();
  const std::uint32_t tm = (T <= 8u) ? 8u : ((T <= 16u) ? 16u : 32u), mt = (T + tm - 1u) / tm, nt = (lin.out_dim + 31u) / 32u;
  const bool allow_sp = (arena != nullptr) && ((split_counters != nullptr) || (splits != 1u && stream.attaches_weights() && oxil_nax_splitk_available()));
  const std::uint32_t sp = allow_sp ? (splits ? splits : choose_nax_reg_splits(T, lin.out_dim, lin.in_dim, ctx.caps().gpu_cores, tm)) : 1u;
  const std::uint32_t eff_sp = (mt * nt <= kSplitTilesPerSlot) ? std::max(1u, sp) : 1u;
  const M5LinRegP lp{T, lin.out_dim, lin.in_dim, apply_relu2 ? 1u : 0u, out_f32 ? 1u : 0u, (lin.format >= 2u && lin.sb_is_f16) ? 2u : 0u,
                     clamp_scale, (clamp_scale > 0.0f) ? (1.0f / clamp_scale) : 0.0f, eff_sp, 0u, 0u, 0u};
  static constexpr const char* kFmt[4] = {"bf16", "fp8", "q8", "q4"};
  const std::string fn = std::string("oxil_m5_") + kFmt[lin.format & 3u] + "_nax_reg_m" + std::to_string(tm);
  stream.set_pipeline(get_nr_pso(fn.c_str(), qgemm_reg_src(), "m5reg"));
  stream.set_buffer(x, 0); stream.set_buffer(lin.w, 1); stream.set_buffer((lin.format == 0u) ? lin.w : lin.s, 2);
  stream.set_buffer((lin.format < 2u) ? lin.w : lin.b, 3); stream.set_buffer(y, 4);
  stream.set_buffer((eff_sp > 1u) ? arena->alloc_scratch(std::uint64_t(mt) * nt * eff_sp * tm * 128ULL) : y, 5);
  stream.set_buffer((eff_sp > 1u) ? alloc_split_counter_slot(ctx.device(), split_counters) : y, 6);
  stream.set_bytes(&lp, sizeof(lp), 7); stream.dispatch(MTLSizeMake(nt, mt, eff_sp), MTLSizeMake(256, 1, 1));
}

void encode_q4_moe_chained_nax(OxilCommandStream& stream, OxilArena* arena, const Q4MoeChainedArgs& a) {
  const Q4ChP mp{a.L, a.H, a.NI, a.NE, a.TOPK, a.packed_sg_mode, a.gu_rt_f16 ? 1u : 0u, a.gu_sh_f16 ? 1u : 0u, a.dn_rt_f16 ? 1u : 0u, a.dn_sh_f16 ? 1u : 0u, a.norm_topk_prob ? 1u : 0u, a.skip_shared ? 1u : 0u};
  auto pick = [&](const BufRef& r, std::uint64_t sz) { return r.mtl_buf != 0ULL ? r : arena->alloc_scratch(sz); };
  const BufRef meta_all = pick(a.meta_all, (288u * 3u + 4u) * 4ULL), ind_args = pick(a.ind_args, 64ULL);
  const BufRef sync_buf = pick(a.sync_buf, 3u * 288u * 4ULL), act_buf = pick(a.act_buf, std::uint64_t(256u + a.L) * a.NI * 2ULL);
  stream.set_pipeline(get_q4_ch_pso(a, "oxil_q4_moe_route_pack_chained_256"));
  stream.set_buffer(a.router_logits, 0); stream.set_buffer(a.sh_gate_in, 1); stream.set_buffer(a.slot_info, 2); stream.set_buffer(a.slot_w, 3);
  stream.set_buffer(meta_all, 4); stream.set_buffer(a.sh_gate_out, 5); stream.set_buffer(ind_args, 6); stream.set_buffer(sync_buf, 7);
  stream.set_bytes(&mp, sizeof(mp), 8); stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1)); stream.barrier();
  stream.set_pipeline(get_q4_ch_pso(a, "oxil_q4_moe_chained_nax"));
  stream.set_buffer(a.x_in, 0); stream.set_buffer(a.rt_gu_w, 1); stream.set_buffer(a.rt_gu_s, 2); stream.set_buffer(a.rt_gu_b, 3);
  stream.set_buffer(a.sh_gu_w, 4); stream.set_buffer(a.sh_gu_s, 5); stream.set_buffer(a.sh_gu_b, 6); stream.set_buffer(a.rt_dn_w, 7);
  stream.set_buffer(a.rt_dn_s, 8); stream.set_buffer(a.rt_dn_b, 9); stream.set_buffer(a.sh_dn_w, 10); stream.set_buffer(a.sh_dn_s, 11);
  stream.set_buffer(a.sh_dn_b, 12); stream.set_buffer(a.slot_info, 13); stream.set_buffer(meta_all, 14); stream.set_buffer(act_buf, 15);
  stream.set_buffer(a.out_slots, 16); stream.set_buffer(sync_buf, 17); stream.set_bytes(&mp, sizeof(mp), 18);
  stream.dispatch_indirect(ind_args, MTLSizeMake(64, 1, 1));
}

void encode_m5_moe_chained_nax(OxilCommandStream& stream, OxilArena* arena, const M5MoeChainedArgs& a) {
  const M5ChP mp{a.T, a.top_k, a.latent_dim, a.inter_dim, a.clamp_scale, (a.clamp_scale > 0.0f) ? (1.0f / a.clamp_scale) : 0.0f, a.num_experts, 0u};
  const std::uint64_t n_slots = std::max<std::uint64_t>(std::uint64_t(a.T) * a.top_k, 1ULL);
  auto pick = [&](const BufRef& r, std::uint64_t sz) { return r.mtl_buf != 0ULL ? r : arena->alloc_scratch(sz); };
  const BufRef td = pick(a.tile_desc, 1024ULL * 8ULL), ss = pick(a.sorted_slots, n_slots * 4ULL), ia = pick(a.ind_args, 64ULL);
  const BufRef sb = pick(a.sync_buf, 3ULL * 1024ULL * 4ULL), mb = pick(a.mid_buf, n_slots * a.inter_dim * 2ULL);
  stream.set_pipeline(get_nr_pso("oxil_m5_moe_bucket_chained", m5_moe_ch_src(), "m5ch"));
  stream.set_buffer(a.topk_ids, 0); stream.set_buffer(td, 1); stream.set_buffer(ss, 2); stream.set_buffer(ia, 3); stream.set_buffer(sb, 4);
  stream.set_bytes(&mp, sizeof(mp), 5); stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1)); stream.barrier();
  if (a.chained) {
    stream.set_pipeline(get_nr_pso(a.is_q3 ? "oxil_m5_moe_q3_chained_nax" : "oxil_m5_moe_mxfp4_chained_nax", m5_moe_ch_src(), "m5ch"));
    stream.set_buffer(a.latent_in, 0); stream.set_buffer(a.topk_weights, 1); stream.set_buffer(td, 2); stream.set_buffer(ss, 3);
    stream.set_buffer(a.expert_ptrs, 4); stream.set_buffer(mb, 5); stream.set_buffer(a.slot_out, 6); stream.set_buffer(sb, 7);
    stream.set_bytes(&mp, sizeof(mp), 8); stream.dispatch_indirect(ia, MTLSizeMake(64, 1, 1));
  } else {
    stream.set_pipeline(get_nr_pso(a.is_q3 ? "oxil_m5_moe_w1_q3_chained_nax" : "oxil_m5_moe_w1_mxfp4_chained_nax", m5_moe_ch_src(), "m5ch"));
    stream.set_buffer(a.latent_in, 0); stream.set_buffer(td, 1); stream.set_buffer(ss, 2); stream.set_buffer(a.expert_ptrs, 3); stream.set_buffer(mb, 4);
    stream.set_bytes(&mp, sizeof(mp), 5); stream.dispatch_indirect(BufRef{ia.mtl_buf, ia.offset + 16ULL, 16ULL}, MTLSizeMake(64, 1, 1)); stream.barrier();
    stream.set_pipeline(get_nr_pso(a.is_q3 ? "oxil_m5_moe_w2_q3_chained_nax" : "oxil_m5_moe_w2_mxfp4_chained_nax", m5_moe_ch_src(), "m5ch"));
    stream.set_buffer(mb, 0); stream.set_buffer(a.topk_weights, 1); stream.set_buffer(td, 2); stream.set_buffer(ss, 3); stream.set_buffer(a.expert_ptrs, 4); stream.set_buffer(a.slot_out, 5);
    stream.set_bytes(&mp, sizeof(mp), 6); stream.dispatch_indirect(BufRef{ia.mtl_buf, ia.offset + 32ULL, 16ULL}, MTLSizeMake(64, 1, 1));
  }
}

NaxRegBootStatus run_nax_reg_boot_selftest(id<MTLDevice> dev) {
  std::lock_guard<std::mutex> lk(g_boot_mu);
  if (g_boot_status.attempted) return g_boot_status;
  NaxRegBootStatus st{}; auto& ctx = OxilContext::instance(); const char* no_reg = std::getenv("OXIL_NO_NAX_REG");
  if (!dev || !ctx.caps().has_metal4_nax || (no_reg && no_reg[0] == '1')) {
    st.detail = "skipped (non-NAX device or OXIL_NO_NAX_REG=1)"; return g_boot_status = st;
  }
  st.attempted = true; const auto t0 = std::chrono::steady_clock::now();
  try {
    @try {
      @autoreleasepool {
        constexpr std::uint32_t M = 16u, N = 64u, K2 = 64u, K3 = 1024u;
        id<MTLBuffer> out1 = mk_sh(dev, 64u), x3 = mk_sh(dev, M * K3 * 2u), w3 = mk_sh(dev, N * (K3 / 2u));
        id<MTLBuffer> s3 = mk_sh(dev, N * (K3 / 64u) * 2u), b3 = mk_sh(dev, N * (K3 / 64u) * 2u);
        id<MTLBuffer> yr2 = mk_sh(dev, M * N * 2u), yf2 = mk_sh(dev, M * N * 2u), ys3 = mk_sh(dev, M * N * 2u), ctr3 = mk_sh(dev, 64u);
        std::memset(out1.contents, 0xFF, 64u); RngNR rng; fill_bf16(x3, rng, 0.25f); fill_u8(w3, rng);
        auto *sp = static_cast<std::uint16_t*>(s3.contents), *bp = static_cast<std::uint16_t*>(b3.contents);
        for (std::uint32_t i = 0u; i < N * (K3 / 64u); ++i) { sp[i] = f32_bf16(0.01f + std::fabs(rng.next_f()) * 0.02f); bp[i] = f32_bf16(rng.next_f() * 0.05f); }
        OxilArena arena(dev, 512ULL * 1024ULL, 4096ULL); OxilCommandStream stream(true, false); stream.begin();
        ScopedResNR res(dev, stream, {out1, x3, w3, s3, b3, yr2, yf2, ys3, ctr3, arena.private_buf()});
        stream.set_pipeline(get_nr_pso("oxil_nax_verify_lane_layout", build_nax_verify_lane_layout_source(), "vlay"));
        stream.set_buffer(mk_buf(out1), 0); stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
        QgemmParams p2{M, N, K2, 64u, 4u, 0u, 0u, 0u, 0u, 0u, 1u, 0u};
        encode_qgemm_nax_reg(stream, arena, mk_buf(x3), mk_buf(w3), mk_buf(s3), mk_buf(b3), mk_buf(yr2), p2, 1u);
        stream.set_pipeline(ctx.get_pipeline("oxil_qgemm_q4_nax_m4_l16_boot", kQgemmM4NaxSource, "oxil_qgemm_q4_nax_m4_l16", 40u));
        stream.set_buffer(mk_buf(x3), 0); stream.set_buffer(mk_buf(w3), 1); stream.set_buffer(mk_buf(s3), 2); stream.set_buffer(mk_buf(b3), 3);
        stream.set_buffer(mk_buf(yf2), 4); stream.set_bytes(&p2, sizeof(p2), 5); stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
        QgemmParams p3{M, N, K3, 64u, 4u, 0u, 0u, 0u, 0u, 0u, 2u, 0u}; const BufRef cref = mk_buf(ctr3);
        encode_qgemm_nax_reg(stream, arena, mk_buf(x3), mk_buf(w3), mk_buf(s3), mk_buf(b3), mk_buf(ys3), p3, 2u, &cref);
        stream.commit_and_wait();
        const auto *o1 = static_cast<const std::uint32_t*>(out1.contents), *c3 = static_cast<const std::uint32_t*>(ctr3.contents);
        st.layout_err_mask = o1[0]; st.stage1_layout_ok = (o1[0] == 0u);
        const auto *r2 = static_cast<const std::uint16_t*>(yr2.contents), *f2 = static_cast<const std::uint16_t*>(yf2.contents), *r3 = static_cast<const std::uint16_t*>(ys3.contents);
        for (std::uint32_t i = 0u; i < M * N; ++i) st.stage2_max_abs = std::max(st.stage2_max_abs, std::fabs(bf16_f32(r2[i]) - bf16_f32(f2[i])));
        st.stage2_parity_ok = (st.stage2_max_abs < 1e-2f);
        const auto* xp = static_cast<const std::uint16_t*>(x3.contents); const auto* wp = static_cast<const std::uint8_t*>(w3.contents);
        for (std::uint32_t m = 0u; m < M; ++m) for (std::uint32_t n = 0u; n < N; ++n)
          st.stage3_max_abs = std::max(st.stage3_max_abs, std::fabs(bf16_f32(r3[m * N + n]) - float(qgemm_ref_dot(xp + m * K3, wp + n * (K3 / 2u), sp + n * (K3 / 64u), bp + n * (K3 / 64u), K3, 4u, 64u))));
        st.stage3_splitk_ok = (st.stage3_max_abs < 1e-2f && c3[0] == 0u && c3[1] == 0u);
        st.passed = st.stage1_layout_ok && st.stage2_parity_ok && st.stage3_splitk_ok;
        st.detail = st.passed ? "ok" : "selftest mismatch (disabled register-direct NAX)";
      }
    } @catch (NSException* ex) { st.passed = false; st.detail = std::string("NSException: ") + (ex.reason ? ex.reason.UTF8String : "unknown"); }
  } catch (const std::exception& e) { st.passed = false; st.detail = std::string("exception: ") + e.what(); }
  st.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return g_boot_status = st;
}

void verify_v024_nax_reg_suite(id<MTLDevice> dev) {
  if (!dev) throw std::runtime_error("verify_v024_nax_reg_suite: null MTLDevice");
  compile_and_verify_m4(dev, build_nax_verify_lane_layout_source(), "nax_reg_common", {"oxil_nax_verify_lane_layout"});
  {
    std::vector<std::string> owned;
    for (int b : {2, 3, 4, 5, 6, 8}) for (const char* dt : {"", "_f16"}) for (int tm : {8, 16, 32}) owned.push_back("oxil_qgemm_q" + std::to_string(b) + dt + "_nax_reg_m" + std::to_string(tm));
    for (int b : {4, 6, 8}) for (int tm : {16, 32}) owned.push_back("oxil_qgemm_q" + std::to_string(b) + "_a8_nax_reg_m" + std::to_string(tm));
    for (const char* f : {"bf16", "fp8", "q8", "q4"}) for (int tm : {8, 16, 32}) owned.push_back(std::string("oxil_m5_") + f + "_nax_reg_m" + std::to_string(tm));
    std::vector<const char*> ptrs; ptrs.reserve(owned.size()); for (const auto& s : owned) ptrs.push_back(s.c_str());
    compile_and_verify_m4(dev, qgemm_reg_src(), "qgemm_m4_nax_reg", ptrs);
  }
  const int q4_cfgs[5][3] = {{0, 4, 4}, {1, 4, 8}, {0, 6, 6}, {0, 0, 4}, {0, 2, 3}};
  for (const auto& c : q4_cfgs) {
    const std::string tag = "q4_moe_ch_" + std::to_string(c[0]) + "_" + std::to_string(c[1]) + "_" + std::to_string(c[2]);
    compile_and_verify_m4(dev, build_qwen4_moe_chained_nax_source(c[0] != 0, c[1], 64, c[2], 64), tag.c_str(), {"oxil_q4_moe_route_pack_chained_256", "oxil_q4_moe_chained_nax"});
  }
  compile_and_verify_m4(dev, m5_moe_ch_src(), "mistral5_moe_chained_nax",
                        {"oxil_m5_moe_bucket_chained", "oxil_m5_moe_mxfp4_chained_nax", "oxil_m5_moe_q3_chained_nax", "oxil_m5_moe_w1_mxfp4_chained_nax", "oxil_m5_moe_w2_mxfp4_chained_nax", "oxil_m5_moe_w1_q3_chained_nax", "oxil_m5_moe_w2_q3_chained_nax"});
  verify_cpu_oracles();
  if (!OxilContext::instance().caps().has_metal4_nax) return;
  // Experimental `MatmulLaneQuads` register-direct NAX stays opt-in (`OXIL_ENABLE_NAX_REG=1`)
  // because Apple10 uses official MPP `uint4b_format` direct packed QGEMM (`oxil_qgemm_direct`).
  if (!nax_reg_opt_in_enabled()) return;
  const NaxRegBootStatus bs = run_nax_reg_boot_selftest(dev);
  if (!bs.passed) throw std::runtime_error("v0.2.4 NAX reg boot selftest failed: " + bs.detail);
  OxilArena arena(dev, 8ULL << 20, 4096ULL); RngNR rng;
  for (std::uint32_t bits : {2u, 3u, 4u, 5u, 6u, 8u}) for (std::uint32_t M : {4u, 13u, 25u}) {
    constexpr std::uint32_t N = 96u, K = 512u, GS = 64u; const std::size_t rb = std::size_t(K) * bits / 8u, ng = K / GS;
    id<MTLBuffer> xb = mk_sh(dev, M * K * 2u), wb = mk_sh(dev, N * rb), sb = mk_sh(dev, N * ng * 2u), bb = mk_sh(dev, N * ng * 2u), yb = mk_sh(dev, M * N * 2u), cb = mk_sh(dev, 64u);
    fill_bf16(xb, rng, 0.25f); fill_u8(wb, rng); const float sc0 = 0.12f / float((1u << bits) - 1u);
    auto *sp = static_cast<std::uint16_t*>(sb.contents), *bp = static_cast<std::uint16_t*>(bb.contents);
    for (std::size_t i = 0u; i < N * ng; ++i) { sp[i] = f32_bf16((0.3f + std::fabs(rng.next_f())) * sc0); bp[i] = f32_bf16(rng.next_f() * 0.05f); }
    for (std::uint32_t splits : {1u, 2u}) {
      arena.reset_scratch(); OxilCommandStream stream(true, false); stream.begin();
      ScopedResNR res(dev, stream, {xb, wb, sb, bb, yb, cb, arena.private_buf()});
      const BufRef cref = mk_buf(cb); QgemmParams gp{M, N, K, GS, bits, 0u, 0u, 0u, 0u, 0u, splits, 0u};
      encode_qgemm_nax_reg(stream, arena, mk_buf(xb), mk_buf(wb), mk_buf(sb), mk_buf(bb), mk_buf(yb), gp, splits, &cref);
      stream.commit_and_wait();
      const auto *xp = static_cast<const std::uint16_t*>(xb.contents), *yp = static_cast<const std::uint16_t*>(yb.contents);
      const auto *wp = static_cast<const std::uint8_t*>(wb.contents); const auto* cp = static_cast<const std::uint32_t*>(cb.contents);
      float mx = 0.0f;
      for (std::uint32_t m = 0u; m < M; ++m) for (std::uint32_t n = 0u; n < N; ++n)
        mx = std::max(mx, std::fabs(bf16_f32(yp[m * N + n]) - float(qgemm_ref_dot(xp + m * K, wp + n * rb, sp + n * ng, bp + n * ng, K, bits, GS))));
      if (!(mx < 3e-2f) || cp[0] != 0u || cp[1] != 0u || cp[2] != 0u)
        throw std::runtime_error("v0.2.4 live NAX reg parity fail: bits=" + std::to_string(bits) + " M=" + std::to_string(M) + " sp=" + std::to_string(splits));
    }
  }
  verify_live_moe_gpu(dev, arena);
}

}  // namespace oxil::metal
