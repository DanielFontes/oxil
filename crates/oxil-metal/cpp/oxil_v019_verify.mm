#import "oxil_qwen4.hpp"
#import "oxil_context.hpp"
#import "oxil_qgemm.hpp"
#import "shaders/dflash_1cb.hpp"
#import "shaders/qgemm_m3.hpp"
#import "shaders/qgemm_m4_nax.hpp"
#import "shaders/qwen4_gdn.hpp"
#import "shaders/qwen4_hc_fused.hpp"
#import "shaders/qwen4_moe.hpp"
#import "shaders/qwen4_qsa_select.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

inline std::uint16_t f32_to_bf16_v(float v) noexcept {
  if (std::isnan(v)) return 0x7FC0u;
  std::uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return static_cast<std::uint16_t>(u >> 16u);
}
inline float bf16_to_f32_v(std::uint16_t h) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
  float v = 0.0f;
  std::memcpy(&v, &u, 4);
  return v;
}
inline float sigmoid_f32(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_f32(float x) noexcept { return x / (1.0f + std::exp(-x)); }

struct VerifyRng19 {
  std::uint64_t s = 0x019C00B2A55E7001ULL;
  float next_f() noexcept {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<float>((s >> 40) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f;
  }
  std::uint8_t next_u8() noexcept {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint8_t>(s >> 56);
  }
  void fill_bf(OxilArena& arena, std::uint64_t off, std::size_t n, float sc) noexcept {
    auto* p = static_cast<std::uint16_t*>(arena.shared_ptr(off));
    for (std::size_t i = 0; i < n; ++i) p[i] = f32_to_bf16_v(next_f() * sc);
  }
  void fill_u8(OxilArena& arena, std::uint64_t off, std::size_t n) noexcept {
    auto* p = static_cast<std::uint8_t*>(arena.shared_ptr(off));
    for (std::size_t i = 0; i < n; ++i) p[i] = next_u8();
  }
};

struct SharedBump {
  std::uint64_t cur = 0;
  std::uint64_t alloc(std::uint64_t n) noexcept {
    const std::uint64_t o = cur;
    cur = (cur + n + 255ULL) & ~255ULL;
    return o;
  }
};

inline std::uint32_t unpack_affine_q(const std::uint8_t* row, std::uint32_t k, std::uint32_t bits) noexcept {
  const std::uint32_t bit = k * bits;
  const std::uint32_t b = bit >> 3u, sh = bit & 7u;
  std::uint32_t w = static_cast<std::uint32_t>(row[b]);
  if (sh + bits > 8u) w |= static_cast<std::uint32_t>(row[b + 1u]) << 8u;
  return (w >> sh) & ((1u << bits) - 1u);
}

inline float dot_q_bf16(
    const std::uint8_t* w, const std::uint16_t* s, const std::uint16_t* b,
    const std::uint16_t* xv, std::uint32_t row, std::uint32_t k_dim, std::uint32_t bits, std::uint32_t gs) noexcept {
  const std::uint8_t* wr = w + std::size_t(row) * (k_dim * bits / 8u);
  const std::uint32_t ng = k_dim / gs;
  double acc = 0.0;
  for (std::uint32_t k = 0; k < k_dim; ++k) {
    const std::uint32_t g = k / gs;
    const double wv = double(unpack_affine_q(wr, k, bits)) * bf16_to_f32_v(s[row * ng + g])
        + bf16_to_f32_v(b[row * ng + g]);
    acc += double(bf16_to_f32_v(xv[k])) * wv;
  }
  return static_cast<float>(acc);
}

inline float dot_q_f32(
    const std::uint8_t* w, const std::uint16_t* s, const std::uint16_t* b,
    const float* xv, std::uint32_t row, std::uint32_t k_dim, std::uint32_t bits, std::uint32_t gs) noexcept {
  const std::uint8_t* wr = w + std::size_t(row) * (k_dim * bits / 8u);
  const std::uint32_t ng = k_dim / gs;
  double acc = 0.0;
  for (std::uint32_t k = 0; k < k_dim; ++k) {
    const std::uint32_t g = k / gs;
    const double wv = double(unpack_affine_q(wr, k, bits)) * bf16_to_f32_v(s[row * ng + g])
        + bf16_to_f32_v(b[row * ng + g]);
    acc += double(xv[k]) * wv;
  }
  return static_cast<float>(acc);
}

void compile_and_check_fns(
    id<MTLDevice> dev, const std::string& src, const char* tag, std::uint32_t lv,
    const std::vector<const char*>& fns) {
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  if (lv >= 40u) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      opts.languageVersion = static_cast<MTLLanguageVersion>(4 << 16);
    } else {
      return;
    }
#else
    return;
#endif
  } else {
    opts.languageVersion = static_cast<MTLLanguageVersion>((3 << 16) + (lv >= 32u ? 2 : 1));
  }
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) opts.mathMode = MTLMathModeFast;
#endif
  NSError* err = nil;
  id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                         options:opts
                                           error:&err];
  if (!lib) {
    std::string msg = err ? std::string(err.localizedDescription.UTF8String) : "unknown";
    throw std::runtime_error(std::string("Coup2 MSL compile failed (") + tag + "): " + msg);
  }
  for (const char* fn : fns) {
    if (![lib newFunctionWithName:[NSString stringWithUTF8String:fn]]) {
      throw std::runtime_error(std::string("Coup2 missing MSL function ") + fn + " in " + tag);
    }
  }
}

void verify_coup2_apple9_apple10_compile(id<MTLDevice> dev) {
  for (bool f16 : {false, true}) {
    for (int bits : {2, 3, 4, 6, 8}) {
      compile_and_check_fns(
          dev, build_qwen4_hc_fused_source(true, f16, bits, 64, bits, 64, true), "hc_fused_l16_a9", 32u,
          {"oxil_q4_hc_down_splitk_mma", "oxil_q4_hc_reduce_silu_mma", "oxil_q4_hc_up_mix_mma"});
      compile_and_check_fns(
          dev, build_qwen4_moe_source(true, f16, bits, 64, 8, 64), "moe_3bucket_a9", 32u,
          {"oxil_q4_moe_route_pack_256", "oxil_q4_moe_gu_big", "oxil_q4_moe_down_big",
           "oxil_q4_moe_gu_big16", "oxil_q4_moe_down_big16"});
    }
    for (bool bf16_hw : {false, true}) {
      compile_and_check_fns(
          dev, build_qwen4_moe_source(bf16_hw, f16, 0, 64, 4, 64),
          bf16_hw ? "moe_dense_a9" : "moe_dense_a7", bf16_hw ? 32u : 31u,
          {"oxil_q4_moe_route_pack_256", "oxil_q4_moe_route_pack",
           "oxil_q4_moe_gu_small", "oxil_q4_moe_gu_big", "oxil_q4_moe_gu_big16",
           "oxil_q4_moe_down_combine_l1", "oxil_q4_moe_down_small",
           "oxil_q4_moe_down_big", "oxil_q4_moe_down_big16", "oxil_q4_moe_combine"});
    }
    compile_and_check_fns(
        dev, build_qwen4_gdn_source(true, f16), "gdn_v019_a9", 32u,
        {"oxil_q4_gdn_prep_d128", "oxil_q4_gdn_verify_l8", "oxil_q4_gdn_verify_l16_lin",
         "oxil_q4_gdn_verify_tree_s1_l8", "oxil_q4_gdn_verify_tree_s1_l16",
         "oxil_q4_gdn_verify_s3", "oxil_q4_gdn_verify"});
    compile_and_check_fns(
        dev, build_qwen4_qsa_select_source(true, f16), "qsa_select_v019_a9", 32u,
        {"oxil_q4_qsa_score_blocks", "oxil_q4_qsa_select_topk"});
  }
  for (int bits : {2, 3, 4, 5, 6, 8}) {
    for (bool l16 : {false, true}) {
      compile_and_check_fns(
          dev, build_qgemm_m3_source(true, bits, 64, l16), "qgemm_m3_a9", 32u,
          {"oxil_qgemm_mma_fast", "oxil_qgemm_mma_wn4",
           "oxil_dense_bf16_mma_fast", "oxil_dense_bf16_mma_wn4", "oxil_lm_head_argmax_stage1"});
    }
  }
  compile_and_check_fns(
      dev, build_dflash_1cb_source(true), "dflash_1cb_a9", 32u,
      {"oxil_dflash_embed_block", "oxil_rmsnorm_bf16", "oxil_add_bf16",
       "oxil_swiglu_split_bf16", "oxil_dflash_grouped_conv", "oxil_dflash_ctx_kv_scatter",
       "oxil_dflash_qkv_prep", "oxil_dflash_ring_attn_p1", "oxil_dflash_ring_attn_p2",
       "oxil_dflash_topk16_s1", "oxil_dflash_topk16_s2", "oxil_dflash_pair_scores"});
  compile_and_check_fns(
      dev, kQgemmM4NaxSource, "qgemm_m4_nax_all22", 40u,
      {"oxil_qgemm_q4_nax_m4", "oxil_qgemm_q4_nax_m4_l16", "oxil_qgemm_q4_nax_m4_l32",
       "oxil_qgemm_q4_f16_nax_m4", "oxil_qgemm_q4_f16_nax_m4_l16", "oxil_qgemm_q4_f16_nax_m4_l32",
       "oxil_qgemm_q6_nax_m4", "oxil_qgemm_q6_nax_m4_l16", "oxil_qgemm_q6_nax_m4_l32",
       "oxil_qgemm_q6_f16_nax_m4", "oxil_qgemm_q6_f16_nax_m4_l16", "oxil_qgemm_q6_f16_nax_m4_l32",
       "oxil_qgemm_q8_nax_m4", "oxil_qgemm_q8_nax_m4_l16", "oxil_qgemm_q8_nax_m4_l32",
       "oxil_qgemm_q8_f16_nax_m4", "oxil_qgemm_q8_f16_nax_m4_l16", "oxil_qgemm_q8_f16_nax_m4_l32",
       "oxil_dense_bf16_nax_m4", "oxil_dense_bf16_nax_m4_l32",
       "oxil_dense_f16_nax_m4", "oxil_dense_f16_nax_m4_l32"});
}

void verify_hc_fused_l16_parity(id<MTLDevice> dev) {
  constexpr std::uint32_t H = 2048u, HC = 4u, K = 8192u, R = 256u, GS = 64u, PR = 260u;
  struct Q4HcNormP { std::uint32_t L, H, HC, ng, hp, eu; float eps; std::uint32_t cap; };
  struct Q4HcFusedP { std::uint32_t L, H, ng, hp, eu, hi, df, uf; std::int32_t ts; std::uint32_t tt, tm; float eps; };
  for (std::uint32_t bits : {4u, 6u}) {
    for (std::uint32_t L : {12u, 16u, 24u, 32u}) {
      const bool use_l16 = (L == 12u || L == 16u);
      const std::uint32_t bm = use_l16 ? 16u : 8u;
      const std::uint32_t m_tiles = (L + bm - 1u) / bm;
      const std::uint32_t l_pad = m_tiles * bm;
      OxilArena arena(dev, 64ULL << 10, 24ULL << 20);
      OxilCommandStream stream(false, /*attach_weights=*/false);
      SharedBump shb;
      const std::uint64_t b_hy = std::uint64_t(L) * K * 2u, b_nm = std::uint64_t(K) * 2u;
      const std::uint64_t b_dw = std::uint64_t(PR) * (K * bits / 8u), b_ds = std::uint64_t(PR) * (K / GS) * 2u;
      const std::uint64_t b_uw = std::uint64_t(K) * (R * bits / 8u), b_us = std::uint64_t(K) * (R / GS) * 2u;
      const std::uint64_t b_parts = 16ULL * 32ULL * PR * 4ULL;
      const auto o_hin = shb.alloc(b_hy), o_hout = shb.alloc(b_hy), o_hnm = shb.alloc(b_hy);
      const auto o_nw = shb.alloc(b_nm), o_dw = shb.alloc(b_dw), o_ds = shb.alloc(b_ds);
      const auto o_db = shb.alloc(b_ds), o_uw = shb.alloc(b_uw), o_us = shb.alloc(b_us);
      const auto o_ub = shb.alloc(b_us), o_parts = shb.alloc(b_parts);
      const auto o_xmma = shb.alloc(32ULL * 1024ULL * 2u), o_xun = shb.alloc(1024u);
      const auto o_ij = shb.alloc(std::uint64_t(L) * HC * 2u);
      const auto o_mx = shb.alloc(std::uint64_t(L) * H * 2u);
      const auto o_tap = shb.alloc(std::uint64_t(L) * H * 2u), o_or = shb.alloc(64u);

      VerifyRng19 rng;
      rng.fill_bf(arena, o_hin, std::size_t(L) * K, 1.5f); rng.fill_bf(arena, o_nw, K, 0.25f);
      rng.fill_u8(arena, o_dw, b_dw); rng.fill_bf(arena, o_ds, b_ds / 2u, 0.04f); rng.fill_bf(arena, o_db, b_ds / 2u, 0.05f);
      rng.fill_u8(arena, o_uw, b_uw); rng.fill_bf(arena, o_us, b_us / 2u, 0.04f); rng.fill_bf(arena, o_ub, b_us / 2u, 0.05f);

      Q4HcNormP np{L, H, HC, HC, 0u, 3u, 1e-6f, 0xFFFFFFFFu};
      Q4HcFusedP fp{L, H, HC, 0u, 1u, 1u, 0u, 0u, -1, 0u, 0u, 1e-6f};
      stream.begin();
      stream.set_pipeline(get_q4_hc_pso("oxil_q4_hc_inject_norm", false));
      stream.set_buffer(arena.shared_ref(o_hin, b_hy), 0); stream.set_buffer(arena.shared_ref(o_hin, b_hy), 1);
      stream.set_buffer(arena.shared_ref(o_hin, b_hy), 2); stream.set_buffer(arena.shared_ref(o_nw, b_nm), 3);
      stream.set_buffer(arena.shared_ref(o_hout, b_hy), 4); stream.set_buffer(arena.shared_ref(o_hnm, b_hy), 5);
      stream.set_buffer(arena.shared_ref(o_or, 64u), 6); stream.set_buffer(arena.shared_ref(o_xun, 1024u), 7);
      stream.set_bytes(&np, sizeof(np), 8);
      stream.dispatch(MTLSizeMake(1, L * HC, 1), MTLSizeMake(256, 1, 1)); stream.barrier();

      stream.set_pipeline(get_q4_hc_fused_pso("oxil_q4_hc_down_splitk_mma", false, bits, GS, bits, GS, use_l16));
      stream.set_buffer(arena.shared_ref(o_hnm, b_hy), 0); stream.set_buffer(arena.shared_ref(o_dw, b_dw), 1);
      stream.set_buffer(arena.shared_ref(o_ds, b_ds), 2); stream.set_buffer(arena.shared_ref(o_db, b_ds), 3);
      stream.set_buffer(arena.shared_ref(o_parts, b_parts), 4); stream.set_buffer(arena.shared_ref(o_xun, 1024u), 5);
      stream.set_bytes(&fp, sizeof(fp), 6);
      stream.dispatch(MTLSizeMake(m_tiles, 9u, 16u), MTLSizeMake(128, 1, 1)); stream.barrier();

      stream.set_pipeline(get_q4_hc_fused_pso("oxil_q4_hc_reduce_silu_mma", false, bits, GS, bits, GS, false));
      stream.set_buffer(arena.shared_ref(o_parts, b_parts), 0);
      stream.set_buffer(arena.shared_ref(o_xmma, 32ULL * 1024ULL * 2u), 1);
      stream.set_buffer(arena.shared_ref(o_xun, 1024u), 2);
      stream.set_buffer(arena.shared_ref(o_ij, std::uint64_t(L) * HC * 2u), 3);
      stream.set_bytes(&fp, sizeof(fp), 4);
      stream.dispatch(MTLSizeMake(1u, l_pad, 1u), MTLSizeMake(256, 1, 1)); stream.barrier();

      stream.set_pipeline(get_q4_hc_fused_pso("oxil_q4_hc_up_mix_mma", false, bits, GS, bits, GS, use_l16));
      stream.set_buffer(arena.shared_ref(o_xmma, 32ULL * 1024ULL * 2u), 0);
      stream.set_buffer(arena.shared_ref(o_xun, 1024u), 1); stream.set_buffer(arena.shared_ref(o_uw, b_uw), 2);
      stream.set_buffer(arena.shared_ref(o_us, b_us), 3); stream.set_buffer(arena.shared_ref(o_ub, b_us), 4);
      stream.set_buffer(arena.shared_ref(o_hnm, b_hy), 5); stream.set_buffer(arena.shared_ref(o_hout, b_hy), 6);
      stream.set_buffer(arena.shared_ref(o_mx, std::uint64_t(L) * H * 2u), 7);
      stream.set_buffer(arena.shared_ref(o_tap, std::uint64_t(L) * H * 2u), 8);
      stream.set_bytes(&fp, sizeof(fp), 9);
      stream.dispatch(MTLSizeMake(m_tiles, H / 16u, 1u), MTLSizeMake(64, 1, 1));
      stream.commit_and_wait();

      const auto* hnm = static_cast<const std::uint16_t*>(arena.shared_ptr(o_hnm));
      const auto* dw = static_cast<const std::uint8_t*>(arena.shared_ptr(o_dw));
      const auto* ds = static_cast<const std::uint16_t*>(arena.shared_ptr(o_ds));
      const auto* db = static_cast<const std::uint16_t*>(arena.shared_ptr(o_db));
      const auto* uw = static_cast<const std::uint8_t*>(arena.shared_ptr(o_uw));
      const auto* us = static_cast<const std::uint16_t*>(arena.shared_ptr(o_us));
      const auto* ub = static_cast<const std::uint16_t*>(arena.shared_ptr(o_ub));
      const auto* ij_got = static_cast<const std::uint16_t*>(arena.shared_ptr(o_ij));
      const auto* mx_got = static_cast<const std::uint16_t*>(arena.shared_ptr(o_mx));
      double d_ij = 0.0, r_ij = 0.0, d_mx = 0.0, r_mx = 0.0;
      for (std::uint32_t tk = 0; tk < L; ++tk) {
        std::vector<float> xv(K), mid(R);
        for (std::uint32_t k = 0; k < K; ++k) xv[k] = bf16_to_f32_v(hnm[tk * K + k]);
        for (std::uint32_t r = 0; r < R; ++r) mid[r] = silu_f32(dot_q_f32(dw, ds, db, xv.data(), r, K, bits, GS) * 0.25f);
        for (std::uint32_t s = 0; s < HC; ++s) {
          const float ref = 2.0f * sigmoid_f32(dot_q_f32(dw, ds, db, xv.data(), R + s, K, bits, GS) * 0.25f);
          const double e = double(bf16_to_f32_v(ij_got[tk * HC + s]) - ref);
          d_ij += e * e; r_ij += double(ref) * ref;
        }
        for (std::uint32_t c = 0; c < H; c += 17u) {
          float acc = 0.0f;
          for (std::uint32_t s = 0; s < HC; ++s) {
            acc += sigmoid_f32(dot_q_f32(uw, us, ub, mid.data(), s * H + c, R, bits, GS)) * xv[s * H + c];
          }
          acc *= 0.25f;
          const double e = double(bf16_to_f32_v(mx_got[tk * H + c]) - acc);
          d_mx += e * e; r_mx += double(acc) * acc;
        }
      }
      const double rel_ij = std::sqrt(d_ij) / (std::sqrt(r_ij) + 1e-12);
      const double rel_mx = std::sqrt(d_mx) / (std::sqrt(r_mx) + 1e-12);
      if (rel_ij >= 8e-3 || rel_mx >= 8e-3) {
        throw std::runtime_error(
            "Coup2 HC L16 parity failed (Q" + std::to_string(bits) + " L=" + std::to_string(L)
            + "): ij=" + std::to_string(rel_ij) + " mx=" + std::to_string(rel_mx));
      }
    }
  }
}

void verify_moe_3bucket_l16_parity(id<MTLDevice> dev) {
  constexpr std::uint32_t L = 16u, H = 256u, NI = 512u, E = 8u, TOPK = 2u;
  struct Q4MoeP { std::uint32_t L, H, NI, E, topk, has_packed_sg, rt_f16, sh_f16, norm_topk_prob, gu_q4_fast, dn_q4_fast, pad0; };
  struct MoeSpec { std::uint32_t br, gr, bs, gs; };
  for (MoeSpec sp : std::array<MoeSpec, 4>{{{4u, 64u, 4u, 64u}, {8u, 64u, 8u, 64u}, {2u, 64u, 8u, 128u}, {3u, 64u, 8u, 128u}}}) {
    const std::uint32_t br = sp.br, gr = sp.gr, bs = sp.bs, gs = sp.gs;
    OxilArena arena(dev, 64ULL << 10, 16ULL << 20);
    OxilCommandStream stream(false, /*attach_weights=*/false);
    SharedBump shb;
    const std::uint64_t b_x = std::uint64_t(L) * H * 2u;
    const std::uint64_t b_gur = std::uint64_t(E) * 2u * NI * (H * br / 8u), b_gurs = std::uint64_t(E) * 2u * NI * (H / gr) * 2u;
    const std::uint64_t b_gus = std::uint64_t(2u * NI) * (H * bs / 8u), b_guss = std::uint64_t(2u * NI) * (H / gs) * 2u;
    const std::uint64_t b_dnr = std::uint64_t(E) * H * (NI * br / 8u), b_dnrs = std::uint64_t(E) * H * (NI / gr) * 2u;
    const std::uint64_t b_dns = std::uint64_t(H) * (NI * bs / 8u), b_dnss = std::uint64_t(H) * (NI / gs) * 2u;
    const std::uint64_t b_act = 288ULL * NI * 2u, b_sl = 288ULL * H * 2u;

    const auto o_x = shb.alloc(b_x), o_xmma = shb.alloc(b_x), o_xun = shb.alloc(128u);
    const auto o_gur = shb.alloc(b_gur), o_gurs = shb.alloc(b_gurs), o_gurb = shb.alloc(b_gurs);
    const auto o_gus = shb.alloc(b_gus), o_guss = shb.alloc(b_guss), o_gusb = shb.alloc(b_guss);
    const auto o_dnr = shb.alloc(b_dnr), o_dnrs = shb.alloc(b_dnrs), o_dnrb = shb.alloc(b_dnrs);
    const auto o_dns = shb.alloc(b_dns), o_dnss = shb.alloc(b_dnss), o_dnsb = shb.alloc(b_dnss);
    const auto o_si = shb.alloc(4096u), o_mb = shb.alloc(96u * 3u * 4u), o_mb16 = shb.alloc(36u * 3u * 4u);
    const auto o_act = shb.alloc(b_act), o_sl = shb.alloc(b_sl);

    VerifyRng19 rng;
    rng.fill_bf(arena, o_x, std::size_t(L) * H, 1.0f);
    rng.fill_u8(arena, o_gur, b_gur); rng.fill_bf(arena, o_gurs, b_gurs / 2u, 0.05f); rng.fill_bf(arena, o_gurb, b_gurs / 2u, 0.05f);
    rng.fill_u8(arena, o_gus, b_gus); rng.fill_bf(arena, o_guss, b_guss / 2u, 0.05f); rng.fill_bf(arena, o_gusb, b_guss / 2u, 0.05f);
    rng.fill_u8(arena, o_dnr, b_dnr); rng.fill_bf(arena, o_dnrs, b_dnrs / 2u, 0.05f); rng.fill_bf(arena, o_dnrb, b_dnrs / 2u, 0.05f);
    rng.fill_u8(arena, o_dns, b_dns); rng.fill_bf(arena, o_dnss, b_dnss / 2u, 0.05f); rng.fill_bf(arena, o_dnsb, b_dnss / 2u, 0.05f);

    auto* si = static_cast<std::uint32_t*>(arena.shared_ptr(o_si));
    for (std::uint32_t i = 0; i < 5u; ++i) { si[i * 2u] = i * 3u; si[i * 2u + 1u] = 0u; }
    for (std::uint32_t i = 0; i < 12u; ++i) { si[(5u + i) * 2u] = (i + 2u) % L; si[(5u + i) * 2u + 1u] = 1u; }
    auto* mb = static_cast<std::uint32_t*>(arena.shared_ptr(o_mb));
    mb[0] = 2u; mb[1] = 0u; mb[2] = 5u; mb[95u * 3u] = 1u;
    auto* mb16 = static_cast<std::uint32_t*>(arena.shared_ptr(o_mb16));
    mb16[0] = 5u; mb16[1] = 5u; mb16[2] = 12u; mb16[3] = 0xFFFFFFFFu; mb16[4] = 256u; mb16[5] = 16u; mb16[35u * 3u] = 2u;

    const bool bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;
    Q4MoeP mp{L, H, NI, E, TOPK, 0u, 0u, 0u, 1u, 0u, 0u, 0u};
    stream.begin();
    if (!bf16_hw) {
      encode_prescale_x(stream, arena.shared_ref(o_x, b_x), arena.shared_ref(o_xmma, b_x),
                        arena.shared_ref(o_xun, 128u), L, H, false);
      stream.barrier();
    }
    const BufRef x_src = bf16_hw ? arena.shared_ref(o_x, b_x) : arena.shared_ref(o_xmma, b_x);
    const BufRef x_un = bf16_hw ? arena.shared_ref(o_x, b_x) : arena.shared_ref(o_xun, 128u);
    auto enc_gu = [&](const char* fn, std::uint64_t om, std::uint64_t bm, std::uint32_t gz) {
      stream.set_pipeline(get_q4_moe_pso(fn, false, br, gr, bs, gs));
      stream.set_buffer(x_src, 0); stream.set_buffer(x_un, 1);
      stream.set_buffer(arena.shared_ref(o_gur, b_gur), 2); stream.set_buffer(arena.shared_ref(o_gurs, b_gurs), 3);
      stream.set_buffer(arena.shared_ref(o_gurb, b_gurs), 4); stream.set_buffer(arena.shared_ref(o_gus, b_gus), 5);
      stream.set_buffer(arena.shared_ref(o_guss, b_guss), 6); stream.set_buffer(arena.shared_ref(o_gusb, b_guss), 7);
      stream.set_buffer(arena.shared_ref(o_si, 4096u), 8); stream.set_buffer(arena.shared_ref(om, bm), 9);
      stream.set_buffer(arena.shared_ref(o_act, b_act), 10); stream.set_bytes(&mp, sizeof(mp), 11);
      stream.dispatch(MTLSizeMake(1, (NI + 15u) / 16u, gz), MTLSizeMake(128, 1, 1));
    };
    auto enc_dn = [&](const char* fn, std::uint64_t om, std::uint64_t bm, std::uint32_t gz) {
      stream.set_pipeline(get_q4_moe_pso(fn, false, br, gr, bs, gs));
      stream.set_buffer(arena.shared_ref(o_act, b_act), 0); stream.set_buffer(arena.shared_ref(o_dnr, b_dnr), 1);
      stream.set_buffer(arena.shared_ref(o_dnrs, b_dnrs), 2); stream.set_buffer(arena.shared_ref(o_dnrb, b_dnrs), 3);
      stream.set_buffer(arena.shared_ref(o_dns, b_dns), 4); stream.set_buffer(arena.shared_ref(o_dnss, b_dnss), 5);
      stream.set_buffer(arena.shared_ref(o_dnsb, b_dnss), 6); stream.set_buffer(arena.shared_ref(om, bm), 7);
      stream.set_buffer(arena.shared_ref(o_sl, b_sl), 8); stream.set_bytes(&mp, sizeof(mp), 9);
      stream.dispatch(MTLSizeMake(1, (H + 31u) / 32u, gz), MTLSizeMake(128, 1, 1));
    };
    enc_gu("oxil_q4_moe_gu_big", o_mb, 96u * 3u * 4u, 1u);
    enc_gu("oxil_q4_moe_gu_big16", o_mb16, 36u * 3u * 4u, 2u);
    stream.barrier();
    enc_dn("oxil_q4_moe_down_big", o_mb, 96u * 3u * 4u, 1u);
    enc_dn("oxil_q4_moe_down_big16", o_mb16, 36u * 3u * 4u, 2u);
    stream.commit_and_wait();

    const auto* xp = static_cast<const std::uint16_t*>(arena.shared_ptr(o_x));
    const auto* act_got = static_cast<const std::uint16_t*>(arena.shared_ptr(o_act));
    const auto* sl_got = static_cast<const std::uint16_t*>(arena.shared_ptr(o_sl));
    const auto* gur = static_cast<const std::uint8_t*>(arena.shared_ptr(o_gur));
    const auto* gurs = static_cast<const std::uint16_t*>(arena.shared_ptr(o_gurs));
    const auto* gurb = static_cast<const std::uint16_t*>(arena.shared_ptr(o_gurb));
    const auto* gus = static_cast<const std::uint8_t*>(arena.shared_ptr(o_gus));
    const auto* guss = static_cast<const std::uint16_t*>(arena.shared_ptr(o_guss));
    const auto* gusb = static_cast<const std::uint16_t*>(arena.shared_ptr(o_gusb));
    const auto* dnr = static_cast<const std::uint8_t*>(arena.shared_ptr(o_dnr));
    const auto* dnrs = static_cast<const std::uint16_t*>(arena.shared_ptr(o_dnrs));
    const auto* dnrb = static_cast<const std::uint16_t*>(arena.shared_ptr(o_dnrb));
    const auto* dns = static_cast<const std::uint8_t*>(arena.shared_ptr(o_dns));
    const auto* dnss = static_cast<const std::uint16_t*>(arena.shared_ptr(o_dnss));
    const auto* dnsb = static_cast<const std::uint16_t*>(arena.shared_ptr(o_dnsb));

    double d_gu = 0.0, r_gu = 0.0, d_dn = 0.0, r_dn = 0.0;
    struct GC { std::uint32_t exp, start, cnt; };
    for (auto gc : std::array<GC, 3>{{{2u, 0u, 5u}, {5u, 5u, 12u}, {0xFFFFFFFFu, 256u, 16u}}}) {
      const bool sh = (gc.exp == 0xFFFFFFFFu);
      const std::uint32_t bw = sh ? bs : br, gw = sh ? gs : gr;
      for (std::uint32_t m = 0; m < gc.cnt; ++m) {
        const std::uint32_t slot = gc.start + m, tk = sh ? m : si[slot * 2u];
        for (std::uint32_t r = 0; r < NI; r += 7u) {
          const std::uint32_t rb = sh ? 0u : (gc.exp * 2u * NI);
          const float g = dot_q_bf16(sh ? gus : gur, sh ? guss : gurs, sh ? gusb : gurb, xp + tk * H, rb + r, H, bw, gw);
          const float u = dot_q_bf16(sh ? gus : gur, sh ? guss : gurs, sh ? gusb : gurb, xp + tk * H, rb + NI + r, H, bw, gw);
          const float ref = silu_f32(g) * u;
          const double e = double(bf16_to_f32_v(act_got[slot * NI + r]) - ref);
          d_gu += e * e; r_gu += double(ref) * ref;
        }
        for (std::uint32_t c = 0; c < H; c += 5u) {
          const std::uint32_t rb = sh ? 0u : (gc.exp * H);
          const float ref = dot_q_bf16(sh ? dns : dnr, sh ? dnss : dnrs, sh ? dnsb : dnrb, act_got + slot * NI, rb + c, NI, bw, gw);
          const double e = double(bf16_to_f32_v(sl_got[slot * H + c]) - ref);
          d_dn += e * e; r_dn += double(ref) * ref;
        }
      }
    }
    const double rel_gu = std::sqrt(d_gu) / (std::sqrt(r_gu) + 1e-12);
    const double rel_dn = std::sqrt(d_dn) / (std::sqrt(r_dn) + 1e-12);
    if (rel_gu >= 6e-3 || rel_dn >= 6e-3) {
      throw std::runtime_error(
          "Coup2 MoE 3-bucket parity failed (rQ" + std::to_string(br) + "g" + std::to_string(gr)
          + "/sQ" + std::to_string(bs) + "g" + std::to_string(gs)
          + "): gu=" + std::to_string(rel_gu) + " dn=" + std::to_string(rel_dn));
    }
  }
}

void pack_tree_arrays(
    const std::vector<std::int8_t>& parents, std::uint32_t parent_packed[4],
    std::uint32_t load_packed[4], std::uint32_t save_packed[4], std::uint32_t& max_slots) {
  const std::uint32_t L = static_cast<std::uint32_t>(parents.size());
  for (int i = 0; i < 4; ++i) { parent_packed[i] = load_packed[i] = save_packed[i] = 0u; }
  std::vector<std::uint32_t> child_cnt(L, 0u);
  for (std::uint32_t i = 0; i < L; ++i) {
    parent_packed[i >> 2u] |= (static_cast<std::uint32_t>(static_cast<std::uint8_t>(parents[i])) << ((i & 3u) * 8u));
    if (parents[i] >= 0) child_cnt[static_cast<std::uint32_t>(parents[i])] += 1u;
  }
  std::array<std::int8_t, 4> owner = {-1, -1, -1, -1};
  std::array<std::uint32_t, 4> rem = {0, 0, 0, 0};
  max_slots = 0u;
  for (std::uint32_t i = 0; i < L; ++i) {
    std::uint8_t ld = 0xFFu, sv = 0xFFu;
    if (i > 0u && parents[i] != static_cast<std::int8_t>(i - 1u)) {
      if (parents[i] < 0) {
        ld = 0xFEu;
      } else {
        for (std::uint8_t s = 0; s < 4u; ++s) {
          if (owner[s] == parents[i]) { ld = s; if (--rem[s] == 0u) owner[s] = -1; break; }
        }
      }
    }
    const bool next_child = (i + 1u < L && parents[i + 1u] == static_cast<std::int8_t>(i));
    const std::uint32_t need = child_cnt[i] - (next_child ? 1u : 0u);
    if (need > 0u) {
      for (std::uint8_t s = 0; s < 4u; ++s) {
        if (owner[s] < 0) {
          sv = s; owner[s] = static_cast<std::int8_t>(i); rem[s] = need;
          max_slots = std::max(max_slots, static_cast<std::uint32_t>(s + 1u));
          break;
        }
      }
    }
    load_packed[i >> 2u] |= (static_cast<std::uint32_t>(ld) << ((i & 3u) * 8u));
    save_packed[i >> 2u] |= (static_cast<std::uint32_t>(sv) << ((i & 3u) * 8u));
  }
}

void verify_gdn_specialized_and_parallel_prep(id<MTLDevice> dev) {
  constexpr std::uint32_t HK = 2u, HV = 4u, D = 128u, CD = (2u * HK + HV) * D, FS = CD + HV * D + 2u * HV;
  struct Q4GdnP {
    std::uint32_t L, HK, HV, D, is_tree, has_state, use_sig; float eps;
    std::uint32_t a_log_dtype, write_state, step_chunk, pad1;
    std::uint32_t parent_packed[4], load_packed[4], save_packed[4];
  };
  struct Case { const char* fn; std::vector<std::int8_t> parents; bool is_tree; std::uint32_t exp_slots; };
  const std::vector<Case> cases = {
      {"oxil_q4_gdn_verify_l16_lin", {-1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14}, false, 0u},
      {"oxil_q4_gdn_verify_tree_s1_l8", {-1,0,1,2,1,4,5,6}, true, 1u},
      {"oxil_q4_gdn_verify_tree_s1_l16", {-1,0,1,2,3,4,5,2,7,8,9,10,11,12}, true, 1u},
      {"oxil_q4_gdn_verify_s3", {-1,0,1,2,3,2,5,6,1,8,9,0,11,12}, true, 3u},
  };
  for (const auto& c : cases) {
    const std::uint32_t L = static_cast<std::uint32_t>(c.parents.size());
    OxilArena arena(dev, 64ULL << 10, 8ULL << 20);
    OxilCommandStream stream(false, /*attach_weights=*/false);
    SharedBump shb;
    const std::uint64_t b_q = std::uint64_t(L) * HK * D * 2u, b_v = std::uint64_t(L) * HV * D * 2u;
    const std::uint64_t b_g = std::uint64_t(L) * HV * 4u, b_b = std::uint64_t(L) * HV * 2u;
    const std::uint64_t b_st = std::uint64_t(HV) * D * D * 4u;
    const auto o_cs = shb.alloc(3ULL * CD * 2u), o_fs = shb.alloc(std::uint64_t(L) * FS * 2u);
    const auto o_cw = shb.alloc(std::uint64_t(CD) * 8u), o_al = shb.alloc(HV * 4u);
    const auto o_dt = shb.alloc(HV * 2u), o_st = shb.alloc(b_st), o_nc = shb.alloc(3ULL * CD * 2u);
    const auto o_q0 = shb.alloc(b_q), o_k0 = shb.alloc(b_q), o_v0 = shb.alloc(b_v);
    const auto o_g0 = shb.alloc(b_g), o_b0 = shb.alloc(b_b);
    const auto o_q1 = shb.alloc(b_q), o_k1 = shb.alloc(b_q), o_v1 = shb.alloc(b_v);
    const auto o_g1 = shb.alloc(b_g), o_b1 = shb.alloc(b_b);
    const auto o_out0 = shb.alloc(b_v), o_out1 = shb.alloc(b_v), o_stt = shb.alloc(b_st);

    VerifyRng19 rng;
    rng.fill_bf(arena, o_cs, 3u * CD, 0.5f); rng.fill_bf(arena, o_fs, std::size_t(L) * FS, 0.5f);
    rng.fill_bf(arena, o_cw, std::size_t(CD) * 4u, 0.4f); rng.fill_bf(arena, o_dt, HV, 0.2f);
    for (std::uint32_t i = 0; i < HV; ++i) static_cast<float*>(arena.shared_ptr(o_al))[i] = -0.3f + 0.1f * float(i);
    auto* stp = static_cast<float*>(arena.shared_ptr(o_st));
    for (std::size_t i = 0; i < std::size_t(HV) * D * D; ++i) stp[i] = rng.next_f() * 0.2f;

    Q4GdnP gp{L, HK, HV, D, c.is_tree ? 1u : 0u, 1u, 0u, 1e-6f, 2u, 0u, 0u, 0u, {}, {}, {}};
    std::uint32_t max_slots = 0u;
    pack_tree_arrays(c.parents, gp.parent_packed, gp.load_packed, gp.save_packed, max_slots);
    if (max_slots != c.exp_slots) throw std::runtime_error(std::string("Coup2 tree slot mismatch: ") + c.fn);

    stream.begin();
    auto enc_prep = [&](std::uint64_t oq, std::uint64_t ok, std::uint64_t ov, std::uint64_t og,
                        std::uint64_t ob, std::uint32_t chunk) {
      Q4GdnP p2 = gp; p2.step_chunk = chunk;
      const std::uint32_t z = (chunk > 0u) ? ((L + chunk - 1u) / chunk) : 1u;
      stream.set_pipeline(get_q4_gdn_pso("oxil_q4_gdn_prep_d128", false));
      stream.set_buffer(arena.shared_ref(o_cs, 3ULL * CD * 2u), 0);
      stream.set_buffer(arena.shared_ref(o_fs, std::uint64_t(L) * FS * 2u), 1);
      stream.set_buffer(arena.shared_ref(o_cw, std::uint64_t(CD) * 8u), 2);
      stream.set_buffer(arena.shared_ref(o_al, HV * 4u), 3); stream.set_buffer(arena.shared_ref(o_dt, HV * 2u), 4);
      stream.set_buffer(arena.shared_ref(oq, b_q), 5); stream.set_buffer(arena.shared_ref(ok, b_q), 6);
      stream.set_buffer(arena.shared_ref(ov, b_v), 7); stream.set_buffer(arena.shared_ref(og, b_g), 8);
      stream.set_buffer(arena.shared_ref(ob, b_b), 9); stream.set_buffer(arena.shared_ref(o_nc, 3ULL * CD * 2u), 10);
      stream.set_bytes(&p2, sizeof(p2), 11);
      stream.dispatch(MTLSizeMake(1, 2u * HK + HV + 1u, z), MTLSizeMake(32, 1, 1));
    };
    enc_prep(o_q0, o_k0, o_v0, o_g0, o_b0, 0u);
    enc_prep(o_q1, o_k1, o_v1, o_g1, o_b1, 2u);
    stream.barrier();
    auto enc_ver = [&](const char* fn, std::uint64_t oo) {
      stream.set_pipeline(get_q4_gdn_pso(fn, false));
      stream.set_buffer(arena.shared_ref(o_q0, b_q), 0); stream.set_buffer(arena.shared_ref(o_k0, b_q), 1);
      stream.set_buffer(arena.shared_ref(o_v0, b_v), 2); stream.set_buffer(arena.shared_ref(o_g0, b_g), 3);
      stream.set_buffer(arena.shared_ref(o_b0, b_b), 4); stream.set_buffer(arena.shared_ref(o_st, b_st), 5);
      stream.set_buffer(arena.shared_ref(oo, b_v), 6); stream.set_buffer(arena.shared_ref(o_stt, b_st), 7);
      stream.set_bytes(&gp, sizeof(gp), 8);
      stream.dispatch(MTLSizeMake(8, HV, 1), MTLSizeMake(128, 1, 1));
    };
    enc_ver("oxil_q4_gdn_verify", o_out0);
    enc_ver(c.fn, o_out1);
    stream.commit_and_wait();

    if (std::memcmp(arena.shared_ptr(o_q0), arena.shared_ptr(o_q1), b_q) != 0 ||
        std::memcmp(arena.shared_ptr(o_k0), arena.shared_ptr(o_k1), b_q) != 0 ||
        std::memcmp(arena.shared_ptr(o_v0), arena.shared_ptr(o_v1), b_v) != 0 ||
        std::memcmp(arena.shared_ptr(o_g0), arena.shared_ptr(o_g1), b_g) != 0 ||
        std::memcmp(arena.shared_ptr(o_b0), arena.shared_ptr(o_b1), b_b) != 0) {
      throw std::runtime_error(std::string("Coup2 parallel prep_d128 not bit-exact: ") + c.fn);
    }
    const auto* a0 = static_cast<const std::uint16_t*>(arena.shared_ptr(o_out0));
    const auto* a1 = static_cast<const std::uint16_t*>(arena.shared_ptr(o_out1));
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < std::size_t(L) * HV * D; ++i) {
      max_diff = std::max(max_diff, std::fabs(bf16_to_f32_v(a0[i]) - bf16_to_f32_v(a1[i])));
    }
    if (max_diff > 1e-5f) {
      throw std::runtime_error(std::string("Coup2 GDN verify mismatch: ") + c.fn + " diff=" + std::to_string(max_diff));
    }
  }
}

void verify_qsa_score_blocks_l16_and_select_stress(id<MTLDevice> dev) {
  struct Q4QsaSelP {
    std::uint32_t L, n_blk, past_len, compress, k_sel, h_idx, d_idx, np, vp, pb, kp;
    float inv_sqrt_d;
  };
  constexpr std::uint32_t N_BLK = 21u, H_IDX = 4u, D_IDX = 128u;
  for (std::uint32_t L : {12u, 16u}) {
    OxilArena arena(dev, 64ULL << 10, 4ULL << 20);
    OxilCommandStream stream(false, /*attach_weights=*/false);
    SharedBump shb;
    const std::uint64_t b_q = std::uint64_t(H_IDX) * L * D_IDX * 2u, b_k = std::uint64_t(N_BLK) * D_IDX * 2u;
    const std::uint64_t b_s = std::uint64_t(L) * N_BLK * 4u;
    const auto o_q = shb.alloc(b_q), o_k = shb.alloc(b_k), o_s = shb.alloc(b_s);
    VerifyRng19 rng;
    rng.fill_bf(arena, o_q, b_q / 2u, 1.0f); rng.fill_bf(arena, o_k, b_k / 2u, 1.0f);
    const std::uint32_t past_len = 66u;
    const float inv_sd = 1.0f / std::sqrt(float(D_IDX));
    Q4QsaSelP sp{L, N_BLK, past_len, 4u, 8u, H_IDX, D_IDX, 0u, 0u, 1u, 0u, inv_sd};
    stream.begin();
    stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_score_blocks", false));
    stream.set_buffer(arena.shared_ref(o_q, b_q), 0); stream.set_buffer(arena.shared_ref(o_k, b_k), 1);
    stream.set_buffer(arena.shared_ref(o_s, b_s), 2); stream.set_bytes(&sp, sizeof(sp), 3);
    stream.dispatch(MTLSizeMake((N_BLK + 15u) / 16u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.commit_and_wait();

    const auto* qp = static_cast<const std::uint16_t*>(arena.shared_ptr(o_q));
    const auto* kp = static_cast<const std::uint16_t*>(arena.shared_ptr(o_k));
    const auto* got = static_cast<const float*>(arena.shared_ptr(o_s));
    for (std::uint32_t qi = 0; qi < L; ++qi) {
      const std::uint32_t comp = std::min((past_len + qi + 1u) / 4u, N_BLK);
      for (std::uint32_t blk = 0; blk < N_BLK; ++blk) {
        float ref = -1.0f;
        if (blk < comp) {
          double tot = 0.0;
          for (std::uint32_t h = 0; h < H_IDX; ++h) {
            double d = 0.0;
            for (std::uint32_t j = 0; j < D_IDX; ++j) {
              d += double(bf16_to_f32_v(qp[(h * L + qi) * D_IDX + j])) * double(bf16_to_f32_v(kp[blk * D_IDX + j]));
            }
            if (d > 0.0) tot += d;
          }
          ref = static_cast<float>(tot * inv_sd);
        }
        if (std::fabs(got[qi * N_BLK + blk] - ref) > 5e-4f) {
          throw std::runtime_error("Coup2 QSA score_blocks L16 mismatch");
        }
      }
    }
  }
  constexpr std::uint32_t N_RADIX = 3072u, K_SEL = 256u;
  OxilArena arena(dev, 64ULL << 10, 4ULL << 20);
  OxilCommandStream stream(false, /*attach_weights=*/false);
  SharedBump shb;
  const auto o_sc = shb.alloc(N_RADIX * 4u), o_id = shb.alloc(K_SEL * 4u);
  auto* sc = static_cast<float*>(arena.shared_ptr(o_sc));
  for (std::uint32_t i = 0; i < N_RADIX; ++i) sc[i] = 1.0f + float(i) * 1e-6f;
  Q4QsaSelP sp{1u, N_RADIX, N_RADIX * 4u, 4u, K_SEL, 4u, 128u, 0u, 0u, 1u, 0u, 1.0f};
  for (int iter = 0; iter < 12; ++iter) {
    stream.begin();
    stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_select_topk", false));
    stream.set_buffer(arena.shared_ref(o_sc, N_RADIX * 4u), 0);
    stream.set_buffer(arena.shared_ref(o_id, K_SEL * 4u), 1);
    stream.set_buffer(arena.shared_ref(o_id, K_SEL * 4u), 2);
    stream.set_bytes(&sp, sizeof(sp), 3);
    stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1));
    stream.commit_and_wait();
    const auto* ids = static_cast<const std::int32_t*>(arena.shared_ptr(o_id));
    for (std::uint32_t i = 0; i < K_SEL; ++i) {
      if (ids[i] != static_cast<std::int32_t>(N_RADIX - K_SEL + i)) {
        throw std::runtime_error("Coup2 select_topk stress mismatch iter=" + std::to_string(iter));
      }
    }
  }
}

id attach_verify_residency_m4(OxilCommandStream& stream, const OxilArena& arena) {
#if OXIL_HAS_METAL32_SDK
  if (!stream.using_metal4()) return nil;
  if (@available(macOS 15.0, *)) {
    MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
    desc.label = @"oxil.metal.v019verify.transient";
    desc.initialCapacity = 16;
    NSError* err = nil;
    id<MTLResidencySet> set = [OxilContext::instance().device()
        newResidencySetWithDescriptor:desc error:&err];
    if (!set) throw std::runtime_error("oxil-metal: failed to create v019 verify residency set");
    auto add_buf = [&](id<MTLBuffer> b) {
      if (!b) return;
      id<MTLAllocation> alloc = (b.heap != nil)
          ? static_cast<id<MTLAllocation>>(b.heap)
          : static_cast<id<MTLAllocation>>(b);
      [set addAllocation:alloc];
    };
    add_buf(arena.private_buf());
    add_buf(arena.shared_buf());
    stream.add_internal_residency(set);
    [set commit];
    stream.use_residency_set(set);
    return set;
  }
  return nil;
#else
  (void)stream; (void)arena;
  return nil;
#endif
}

void verify_qgemm_uint4_unroll_and_dense_l16(id<MTLDevice> dev) {
  struct QCase { std::uint32_t m, n, k, gs; };
  std::vector<bool> m4_modes = {false};
  if (OxilContext::instance().caps().has_metal4_nax) m4_modes.push_back(true);
  for (bool use_m4 : m4_modes) {
    for (const auto& qc : std::vector<QCase>{{8u,2048u,2048u,64u},{12u,2048u,256u,32u},{16u,2048u,256u,128u},{24u,2048u,256u,64u},{32u,2048u,256u,64u},{32u,257u,64u,64u}}) {
      OxilArena arena(dev, 8ULL << 20, 8ULL << 20);
      OxilCommandStream stream(use_m4, /*attach_weights=*/false);
      SharedBump shb;
      const std::uint64_t bx = std::uint64_t(qc.m) * qc.k * 2u, bw = std::uint64_t(qc.n) * (qc.k / 2u);
      const std::uint64_t bs = std::uint64_t(qc.n) * (qc.k / qc.gs) * 2u, by = std::uint64_t(qc.m) * qc.n * 2u;
      const auto ox = shb.alloc(bx), ow = shb.alloc(bw), os = shb.alloc(bs);
      const auto ob = shb.alloc(bs), oy = shb.alloc(by), oarg = shb.alloc(std::uint64_t(qc.m) * 4u);
      VerifyRng19 rng;
      rng.fill_bf(arena, ox, bx / 2u, 1.0f); rng.fill_u8(arena, ow, bw);
      rng.fill_bf(arena, os, bs / 2u, 0.05f); rng.fill_bf(arena, ob, bs / 2u, 0.05f);
      stream.begin();
      id res_keep = attach_verify_residency_m4(stream, arena);
      encode_qgemm_auto(stream, arena, arena.shared_ref(ox, bx), arena.shared_ref(ow, bw),
                        arena.shared_ref(os, bs), arena.shared_ref(ob, bs), arena.shared_ref(oy, by),
                        qc.m, qc.n, qc.k, 4u, qc.gs);
      const bool do_arg = (qc.k >= 128u && qc.n == 2048u && qc.gs == 64u);
      if (do_arg) {
        stream.barrier();
        encode_lm_head_argmax(stream, arena, arena.shared_ref(ox, bx), arena.shared_ref(ow, bw),
                              arena.shared_ref(os, bs), arena.shared_ref(ob, bs),
                              qc.m, qc.n, qc.k, 4u, qc.gs, arena.shared_ref(oarg, std::uint64_t(qc.m) * 4u));
      }
      stream.commit_and_wait();
      (void)res_keep;
      const auto* xp = static_cast<const std::uint16_t*>(arena.shared_ptr(ox));
      const auto* wp = static_cast<const std::uint8_t*>(arena.shared_ptr(ow));
      const auto* sp = static_cast<const std::uint16_t*>(arena.shared_ptr(os));
      const auto* bp = static_cast<const std::uint16_t*>(arena.shared_ptr(ob));
      const auto* yp = static_cast<const std::uint16_t*>(arena.shared_ptr(oy));
      double err2 = 0.0, ref2 = 0.0;
      for (std::uint32_t r = 0; r < qc.m; ++r) {
        for (std::uint32_t c = 0; c < qc.n; c += (qc.k == 2048u ? 31u : 7u)) {
          const float ref = dot_q_bf16(wp, sp, bp, xp + r * qc.k, c, qc.k, 4u, qc.gs);
          const double e = double(bf16_to_f32_v(yp[r * qc.n + c])) - double(ref);
          err2 += e * e; ref2 += double(ref) * ref;
        }
        if (do_arg) {
          const auto* arg = static_cast<const std::uint32_t*>(arena.shared_ptr(oarg));
          float best_v = -1e30f;
          for (std::uint32_t c = 0; c < qc.n; ++c) best_v = std::max(best_v, bf16_to_f32_v(yp[r * qc.n + c]));
          if (std::fabs(bf16_to_f32_v(yp[r * qc.n + arg[r]]) - best_v) > 2e-2f * (std::fabs(best_v) + 1.0f)) {
            throw std::runtime_error("Coup2 lm_head_argmax uint4 unroll mismatch");
          }
        }
      }
      if (std::sqrt(err2) / (std::sqrt(ref2) + 1e-12) >= 6e-3) {
        throw std::runtime_error(use_m4 ? "Coup2 QGEMM Q4 NAX M4 parity failed" : "Coup2 QGEMM uint4 parity failed");
      }
    }
  }
  for (std::uint32_t m : {1u, 2u, 8u, 12u, 16u, 24u, 32u, 64u}) {
    for (std::uint32_t n : {1u, 4u, 8u, 128u, 257u, 2048u}) {
      constexpr std::uint32_t K = 256u;
      const bool strided = (n == 128u) && (m == 1u || m == 2u || m == 32u);
      const std::uint32_t ys = strided ? (n + 32u) : n, ycol = strided ? 32u : 0u;
      OxilArena arena(dev, 4ULL << 20, 4ULL << 20);
      OxilCommandStream stream(false, /*attach_weights=*/false);
      SharedBump shb;
      const std::uint64_t bx = std::uint64_t(m) * K * 2u, bw = std::uint64_t(n) * K * 2u, by = std::uint64_t(m) * ys * 2u;
      const auto ox = shb.alloc(bx), ow = shb.alloc(bw), oy = shb.alloc(by);
      VerifyRng19 rng;
      rng.fill_bf(arena, ox, bx / 2u, 1.0f); rng.fill_bf(arena, ow, bw / 2u, 0.2f);
      if (strided) std::memset(arena.shared_ptr(oy), 0, by);
      stream.begin();
      encode_dense_bf16_auto(stream, arena, arena.shared_ref(ox, bx), arena.shared_ref(ow, bw),
                             arena.shared_ref(oy, by), m, n, K, nullptr, nullptr, 0u, strided ? ys : 0u, ycol);
      stream.commit_and_wait();
      const auto* xp = static_cast<const std::uint16_t*>(arena.shared_ptr(ox));
      const auto* wp = static_cast<const std::uint16_t*>(arena.shared_ptr(ow));
      const auto* yp = static_cast<const std::uint16_t*>(arena.shared_ptr(oy));
      double err2 = 0.0, ref2 = 0.0;
      for (std::uint32_t r = 0; r < m; ++r) {
        for (std::uint32_t c = 0; c < ycol; ++c) {
          if (yp[r * ys + c] != 0u) throw std::runtime_error("Coup2 dense strided clobbered prefix");
        }
        for (std::uint32_t c = 0; c < n; c += (n > 512u ? 13u : 1u)) {
          double acc = 0.0;
          for (std::uint32_t k = 0; k < K; ++k) acc += double(bf16_to_f32_v(xp[r * K + k])) * double(bf16_to_f32_v(wp[c * K + k]));
          const double e = double(bf16_to_f32_v(yp[r * ys + ycol + c])) - acc;
          err2 += e * e; ref2 += acc * acc;
        }
      }
      if (std::sqrt(err2) / (std::sqrt(ref2) + 1e-12) >= 6e-3) {
        throw std::runtime_error("Coup2 dense BF16 parity failed m=" + std::to_string(m) + " n=" + std::to_string(n));
      }
    }
  }
}

}  // namespace

void verify_v019_qsa_mma_kernels(id<MTLDevice> dev);

void oxil_metal_verify_v019_kernels() {
  @autoreleasepool {
    id<MTLDevice> dev = OxilContext::instance().device();
    if (!dev) throw std::runtime_error("oxil-metal: no Metal device");
    verify_coup2_apple9_apple10_compile(dev);
    verify_hc_fused_l16_parity(dev);
    verify_moe_3bucket_l16_parity(dev);
    verify_gdn_specialized_and_parallel_prep(dev);
    verify_qsa_score_blocks_l16_and_select_stress(dev);
    verify_v019_qsa_mma_kernels(dev);
    verify_qgemm_uint4_unroll_and_dense_l16(dev);
  }
}

}  // namespace oxil::metal
